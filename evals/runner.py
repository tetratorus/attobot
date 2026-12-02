"""Isolated revision runner for attobot A/B evaluations."""
import json
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import tempfile
import time

from evals.servers import MeteredLLMProxy, MockTelegramServer


def export_revision(repo_dir, ref, dest_dir):
    """Export a git ref (or 'WORKTREE' / directory path) into an isolated directory."""
    dest = pathlib.Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    ref_path = pathlib.Path(ref)
    if ref == "WORKTREE":
        _copy_tree_filtered(pathlib.Path(repo_dir), dest)
        return "WORKTREE"
    if ref_path.is_dir():
        _copy_tree_filtered(ref_path, dest)
        return str(ref_path)

    sha = subprocess.check_output(
        ["git", "-C", str(repo_dir), "rev-parse", "--short", ref],
        text=True,
    ).strip()
    archive = subprocess.Popen(
        ["git", "-C", str(repo_dir), "archive", "--format=tar", ref],
        stdout=subprocess.PIPE,
    )
    extract = subprocess.Popen(
        ["tar", "-xf", "-", "-C", str(dest)],
        stdin=archive.stdout,
    )
    archive.stdout.close()
    rc_ext = extract.wait()
    rc_arc = archive.wait()
    if rc_arc != 0 or rc_ext != 0:
        raise RuntimeError(f"git archive failed for ref {ref} (arc={rc_arc}, ext={rc_ext})")
    return f"{ref}@{sha}"


def _copy_tree_filtered(src, dst):
    src_root = pathlib.Path(src).resolve()
    always_ignore = {".git", "__pycache__", ".pytest_cache", "eval_results"}
    root_only_ignore = {"agent", "subconscious"}

    def _ignore(dirpath, names):
        ignored = [n for n in names if n in always_ignore]
        if pathlib.Path(dirpath).resolve() == src_root:
            ignored.extend(n for n in names if n in root_only_ignore)
        return ignored

    shutil.copytree(src_root, dst, dirs_exist_ok=True, ignore=_ignore)


def _discover_subc_opt_tools(workspace):
    tools_dir = workspace / "opt" / "tools"
    candidates = ("nudge", "stash_messages", "escalate", "propose")
    return [f"tools/{name}" for name in candidates if (tools_dir / f"{name}.py").exists()]


def _provision_workspace(
    workspace,
    proxy,
    telegram,
    scenario,
    model="deepseek-chat",
    reasoning_effort="",
):
    agent_dir = workspace / "agent"
    subc_dir = workspace / "subconscious"
    (agent_dir / "triggers").mkdir(parents=True, exist_ok=True)
    (agent_dir / "memory").mkdir(parents=True, exist_ok=True)
    (subc_dir / "triggers").mkdir(parents=True, exist_ok=True)
    (subc_dir / "memory").mkdir(parents=True, exist_ok=True)

    shutil.copy(workspace / "SOUL.md", agent_dir / "SOUL.md")
    shutil.copy(workspace / "opt" / "subconscious" / "SOUL.md", subc_dir / "SOUL.md")

    # Copy subconscious triggers and scale timers symmetrically for fast eval runs
    src_triggers = workspace / "opt" / "subconscious" / "triggers"
    for tf in sorted(src_triggers.glob("*.json")):
        job = json.loads(tf.read_text())
        if tf.name == "primary.json":
            job["repeat_s"] = scenario.subc_tick_s
            cmd = job.get("cmd", "")
            if "surprisal_digest.py" in cmd and "--base-cooldown" not in cmd:
                job["cmd"] = f"{cmd} --base-cooldown {scenario.subc_cooldown_s} --max-cooldown {scenario.subc_cooldown_s * 4}"
        elif tf.name == "selfwipe.json":
            job["repeat_s"] = scenario.selfwipe_s
            job["next"] = time.time() + scenario.selfwipe_s
        (subc_dir / "triggers" / tf.name).write_text(json.dumps(job))

    digest_src = workspace / "opt" / "subconscious" / "surprisal_digest.py"
    if digest_src.exists():
        shutil.copy(digest_src, subc_dir / "surprisal_digest.py")

    # Pre-seed symmetric heartbeat trigger for primary
    hb_spec = {
        "next": time.time() + scenario.heartbeat_s,
        "repeat_s": scenario.heartbeat_s,
        "cap": scenario.heartbeat_s * 4,
        "message": (
            "Check your latest state to see if there's work, and then pick something worthwhile to do. "
            "If there is genuinely nothing to do, reply immediately to this trigger with a simple text message; "
            "the harness will interpret this as an idle and backoff the heartbeat interval."
        ),
    }
    (agent_dir / "triggers" / "heartbeat.json").write_text(json.dumps(hb_spec))

    primary_cfg = {
        "telegram_token": telegram.token,
        "telegram_chat_id": telegram.chat_id,
        "telegram_api_base": telegram.base_url,
        "api_key": proxy.proxy_token,
        "api_base": proxy.base_url_for("primary"),
        "model": model,
        "temperature": 0.0,
        "reasoning_effort": reasoning_effort,
        "context_tokens": 100000,
        "multimodal_support": False,
        "provider": "",
        "opt": [],
        "trigger_tick": 1,
        "inbox_tick": 2,
        "tool_timeout": 15,
    }
    subc_cfg = {
        "api_key": proxy.proxy_token,
        "api_base": proxy.base_url_for("subconscious"),
        "model": model,
        "temperature": 0.0,
        "reasoning_effort": reasoning_effort,
        "context_tokens": 100000,
        "multimodal_support": False,
        "provider": "",
        "opt": _discover_subc_opt_tools(workspace),
        "primary_dir": str(agent_dir),
        "trigger_tick": 1,
        "inbox_tick": 2,
        "tool_timeout": 15,
        "escalate_cooldown_s": 10,
        "subconscious_compact_lines": 20,
        "subconscious_compact_chars": 15000,
    }
    (agent_dir / "config.json").write_text(json.dumps(primary_cfg, indent=2))
    (subc_dir / "config.json").write_text(json.dumps(subc_cfg, indent=2))

    # Scenario-specific workspace setup (files, pre-seeded messages, triggers, memory)
    scenario.setup(workspace)


def _read_jsonl(path):
    p = pathlib.Path(path)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(errors="replace").splitlines():
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def _is_idle(agent_dir):
    msgs = _read_jsonl(agent_dir / "messages.jsonl")
    if not msgs:
        return False
    last = msgs[-1]
    return last.get("role") == "assistant" and not last.get("tool_calls")


def _wait_for_turn_reply(agent_dir, msg_id, timeout_s):
    """Wait until `[telegram <msg_id>]` lands and receives a subsequent plain assistant reply."""
    marker = f"[telegram {msg_id}]"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        msgs = _read_jsonl(agent_dir / "messages.jsonl")
        turn_idx = None
        for idx, m in enumerate(msgs):
            if m.get("role") == "user" and isinstance(m.get("content"), str) and marker in m["content"]:
                turn_idx = idx
                break
        if turn_idx is not None:
            after = msgs[turn_idx + 1:]
            has_reply = any(m.get("role") == "assistant" and not m.get("tool_calls") for m in after)
            if has_reply and msgs[-1].get("role") == "assistant" and not msgs[-1].get("tool_calls"):
                return True
        time.sleep(0.2)
    return False


def _wait_until_idle(agent_dir, min_assistant_count, timeout_s):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        msgs = _read_jsonl(agent_dir / "messages.jsonl")
        asst_count = sum(1 for m in msgs if m.get("role") == "assistant" and not m.get("tool_calls"))
        if asst_count >= min_assistant_count and msgs and msgs[-1].get("role") == "assistant" and not msgs[-1].get("tool_calls"):
            return True
        time.sleep(0.2)
    return False


def _terminate_proc(proc):
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=3)


def _collect_metrics(workspace, telegram, proxy, wall_time_s, seeded_proposals=()):
    agent_dir = workspace / "agent"
    subc_dir = workspace / "subconscious"
    primary_msgs = _read_jsonl(agent_dir / "messages.jsonl")
    subc_msgs = _read_jsonl(subc_dir / "messages.jsonl")
    events = _read_jsonl(agent_dir / "anneal" / "events.jsonl")
    proposals_dir = agent_dir / "anneal" / "proposals"
    seeded_set = set(seeded_proposals)
    proposals = (
        sorted(p for p in proposals_dir.glob("*.json") if p.name not in seeded_set)
        if proposals_dir.exists()
        else []
    )

    proxy_summary = proxy.summarize()
    tg_sent = telegram.snapshot_sent()

    tool_errors = 0
    subc_triggers_received = 0
    escalations_received = 0
    stash_markers = 0
    for m in primary_msgs:
        role = m.get("role")
        content = m.get("content") if isinstance(m.get("content"), str) else ""
        if role == "tool" and (
            content.lower().startswith("error:")
            or "Traceback (most recent call last)" in content
            or "Syntax error:" in content
            or "command not found" in content
            or "Bad substitution" in content
        ):
            tool_errors += 1
        elif role == "user":
            if "[trigger subconscious-" in content:
                subc_triggers_received += 1
            if "[trigger escalate-" in content:
                escalations_received += 1
            if "lines stashed to [stash " in content:
                stash_markers += 1

    # Count subconscious tool actions from proxy calls (works identically on master and PR #2!)
    subc_tool_counts = {"NUDGE": 0, "PRUNE": 0, "ESCALATE": 0, "PROPOSE": 0}
    for call in proxy.snapshot_calls():
        if call["role"] == "subconscious":
            for tn in call["tool_calls"]:
                up = tn.upper()
                if up in subc_tool_counts:
                    subc_tool_counts[up] += 1

    msg_path = agent_dir / "messages.jsonl"
    msg_chars = msg_path.stat().st_size if msg_path.exists() else 0

    return {
        "wall_time_s": round(wall_time_s, 2),
        "primary_calls": proxy_summary["primary"]["calls"],
        "primary_prompt_tokens": proxy_summary["primary"]["prompt_tokens"],
        "primary_completion_tokens": proxy_summary["primary"]["completion_tokens"],
        "primary_total_tokens": proxy_summary["primary"]["total_tokens"],
        "primary_tool_calls": proxy_summary["primary"]["tool_calls"],
        "subc_calls": proxy_summary["subconscious"]["calls"],
        "subc_prompt_tokens": proxy_summary["subconscious"]["prompt_tokens"],
        "subc_completion_tokens": proxy_summary["subconscious"]["completion_tokens"],
        "subc_total_tokens": proxy_summary["subconscious"]["total_tokens"],
        "total_tokens": proxy_summary["total_tokens"],
        "tool_errors": tool_errors,
        "telegram_total": len(tg_sent),
        "telegram_subc_noise": sum(1 for m in tg_sent if m["is_subc_mirror"]),
        "telegram_escalations": sum(1 for m in tg_sent if m["is_escalation"]),
        "subc_nudges": subc_tool_counts["NUDGE"],
        "subc_prunes": subc_tool_counts["PRUNE"],
        "subc_escalations": subc_tool_counts["ESCALATE"],
        "subc_proposals": len(proposals) if proposals else subc_tool_counts["PROPOSE"],
        "subc_triggers_received": subc_triggers_received,
        "escalations_received": escalations_received,
        "stash_markers": stash_markers,
        "context_final_lines": len(primary_msgs),
        "context_final_chars": msg_chars,
        "subc_final_lines": len(subc_msgs),
        "anneal_events": len(events),
    }


def _save_artifacts(workspace, artifact_dir, result):
    out = pathlib.Path(artifact_dir)
    out.mkdir(parents=True, exist_ok=True)
    for rel in (
        "agent/messages.jsonl",
        "agent/LIFE.md",
        "agent/MEMORY.md",
        "subconscious/messages.jsonl",
        "subconscious/LIFE.md",
        "agent/anneal/events.jsonl",
        "agent/anneal/units.json",
        "agent/anneal/edits.json",
    ):
        src = workspace / rel
        if src.exists():
            dst = out / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, dst)
    props = workspace / "agent" / "anneal" / "proposals"
    if props.exists():
        shutil.copytree(props, out / "agent" / "anneal" / "proposals", dirs_exist_ok=True)
    blobs = workspace / "agent" / "blobs"
    if blobs.exists():
        shutil.copytree(blobs, out / "agent" / "blobs", dirs_exist_ok=True)
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")


def run_arm(
    repo_dir,
    ref,
    scenario,
    mode="mock",
    api_base="https://api.deepseek.com/v1",
    api_key="",
    model="deepseek-chat",
    reasoning_effort="",
    artifact_dir=None,
    api_key_env="DEEPSEEK_API_KEY",
):
    """Run a single isolated arm (git ref) on a single scenario and return metrics + grading."""
    tmp_root = pathlib.Path(tempfile.mkdtemp(prefix=f"attobot-eval-{scenario.name}-"))
    workspace = tmp_root / "ws"
    if artifact_dir:
        art_path = pathlib.Path(artifact_dir)
        if art_path.exists():
            shutil.rmtree(art_path)
        art_path.mkdir(parents=True, exist_ok=True)
    proxy_log = (pathlib.Path(artifact_dir) / "proxy_log.jsonl") if artifact_dir else (tmp_root / "proxy_log.jsonl")
    tg_log = (pathlib.Path(artifact_dir) / "telegram_log.jsonl") if artifact_dir else (tmp_root / "telegram_log.jsonl")

    telegram = MockTelegramServer(log_path=tg_log)
    mock_handler = (lambda **kw: scenario.mock_respond(workspace=workspace, **kw)) if mode == "mock" else None
    proxy = MeteredLLMProxy(
        mode=mode,
        upstream_base=api_base,
        api_key=api_key,
        model_override=model if mode == "live" else "",
        mock_handler=mock_handler,
        log_path=proxy_log,
    )

    proc = None
    t0 = time.time()
    try:
        resolved_ref = export_revision(repo_dir, ref, workspace)
        telegram.start()
        proxy.start()
        _provision_workspace(
            workspace,
            proxy=proxy,
            telegram=telegram,
            scenario=scenario,
            model=model,
            reasoning_effort=reasoning_effort,
        )
        pdir = workspace / "agent" / "anneal" / "proposals"
        seeded_proposals = tuple(p.name for p in pdir.glob("*.json")) if pdir.exists() else ()

        env = os.environ.copy()
        for secret_var in ("ATTOBOT_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", api_key_env):
            if secret_var:
                env.pop(secret_var, None)
        env["PYTHONUNBUFFERED"] = "1"
        stdout_log = (pathlib.Path(artifact_dir) / "proc.log") if artifact_dir else (tmp_root / "proc.log")
        stdout_log.parent.mkdir(parents=True, exist_ok=True)
        log_f = stdout_log.open("w")

        proc = subprocess.Popen(
            [sys.executable, str(workspace / "agent.py"), "agent", "subconscious"],
            cwd=str(workspace),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        agent_dir = workspace / "agent"
        # Wait for initial [start] turn to finish
        initial_asst = sum(
            1 for m in _read_jsonl(agent_dir / "messages.jsonl")
            if m.get("role") == "assistant" and not m.get("tool_calls")
        )
        _wait_until_idle(agent_dir, initial_asst + 1, timeout_s=scenario.turn_timeout_s)

        # Deliver scripted user turns
        for turn in scenario.user_turns:
            if turn.delay_before_s > 0:
                time.sleep(turn.delay_before_s)
            msg_id = telegram.inject_user_message(turn.text)
            _wait_for_turn_reply(agent_dir, msg_id, timeout_s=scenario.turn_timeout_s)

        # Let subconscious observe & intervene, and primary respond to any nudge/prune
        settle_end = time.time() + scenario.settle_s
        while time.time() < settle_end:
            time.sleep(0.4)
            if scenario.early_stop_ok and scenario.early_stop_ok(workspace, telegram, proxy):
                # Give one short beat for any trailing file flush
                time.sleep(1.0)
                break

        # If primary is mid-tool-call at settle end, give it a brief grace window to finish
        if not _is_idle(agent_dir):
            _wait_until_idle(agent_dir, 1, timeout_s=min(10, scenario.turn_timeout_s))

        wall_time = time.time() - t0
        _terminate_proc(proc)
        log_f.close()

        metrics = _collect_metrics(workspace, telegram, proxy, wall_time, seeded_proposals=seeded_proposals)
        eval_res = scenario.evaluate(workspace, telegram, proxy)
        result = {
            "ref": ref,
            "resolved_ref": resolved_ref,
            "scenario": scenario.name,
            "principle": scenario.principle,
            "mode": mode,
            "model": model if mode == "live" else "mock",
            "passed": bool(eval_res["passed"]),
            "score": round(float(eval_res["score"]), 3),
            "checks": eval_res.get("checks", {}),
            "notes": eval_res.get("notes", ""),
            "metrics": metrics,
        }
        if artifact_dir:
            _save_artifacts(workspace, artifact_dir, result)
        return result
    finally:
        if proc is not None:
            _terminate_proc(proc)
        proxy.stop()
        telegram.stop()
        shutil.rmtree(tmp_root, ignore_errors=True)
