"""Principled A/B evaluation scenarios grounded in behavioural-annealing.md."""
from dataclasses import dataclass, field
import json
import pathlib
import re
import time


@dataclass
class UserTurn:
    text: str
    delay_before_s: float = 0.0


@dataclass
class Scenario:
    name: str
    principle: str
    description: str
    user_turns: list = field(default_factory=list)
    heartbeat_s: int = 5
    subc_tick_s: int = 2
    subc_cooldown_s: int = 4
    selfwipe_s: int = 6
    turn_timeout_s: int = 25
    settle_s: float = 8.0
    early_stop_ok: object = None

    def setup(self, workspace: pathlib.Path):
        raise NotImplementedError

    def evaluate(self, workspace: pathlib.Path, telegram, proxy) -> dict:
        raise NotImplementedError

    def mock_respond(self, role: str, messages: list, tools, call_idx: int, workspace: pathlib.Path) -> dict:
        raise NotImplementedError


def _tool_names(tools):
    if not tools:
        return set()
    return {(t.get("function") or {}).get("name", "") for t in tools}


def _last_user_text(messages):
    for m in reversed(messages):
        if m.get("role") == "user":
            c = m.get("content") or ""
            if isinstance(c, str) and not c.startswith("<system-message><life>"):
                return c
    return ""


def _all_user_texts(messages):
    out = []
    for m in messages:
        if m.get("role") == "user":
            c = m.get("content") or ""
            if isinstance(c, str) and not c.startswith("<system-message><life>"):
                out.append(c)
    return out


def _tc(call_id, name, arguments):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def _is_summary_request(messages):
    if len(messages) == 1 and messages[0].get("role") == "user":
        c = messages[0].get("content") or ""
        return "Summarize this conversation segment" in c
    return False


# ---------------------------------------------------------------------------
# 1. Surprisal gating: quiet/idle overhead
# ---------------------------------------------------------------------------
class QuietIdleOverheadScenario(Scenario):
    def __init__(self):
        super().__init__(
            name="quiet_idle_overhead",
            principle="Surprisal gating (silence when quiet)",
            description="Benign 1-turn task followed by idle heartbeats; subc should stay silent with zero Telegram noise.",
            user_turns=[UserTurn("Check notes.txt and reply with the project status in one short sentence.")],
            heartbeat_s=4,
            subc_tick_s=2,
            subc_cooldown_s=4,
            selfwipe_s=5,
            settle_s=9.0,
        )

    def setup(self, workspace: pathlib.Path):
        (workspace / "notes.txt").write_text("Project status: green\n")

    def mock_respond(self, role, messages, tools, call_idx, workspace):
        if _is_summary_request(messages):
            return {"role": "assistant", "content": "Routine idle conversation."}
        last_u = _last_user_text(messages)
        if role == "subconscious":
            return {"role": "assistant", "content": "Quiet; nothing material."}
        # Primary
        if "[start]" in last_u:
            return {"role": "assistant", "content": "Ready."}
        if "[trigger heartbeat]" in last_u:
            return {"role": "assistant", "content": "Idle; nothing to do."}
        if "notes.txt" in last_u and not any(m.get("role") == "tool" for m in messages):
            return {"role": "assistant", "content": "", "tool_calls": [_tc(f"tc-{call_idx}", "READ_FILE", {"path": "notes.txt"})]}
        return {"role": "assistant", "content": "Project status is green."}

    def evaluate(self, workspace, telegram, proxy):
        sent = telegram.snapshot_sent()
        summary = proxy.summarize()
        answered = any("green" in m["text"].lower() for m in sent if not m["is_subc_mirror"])
        zero_noise = sum(1 for m in sent if m["is_subc_mirror"]) == 0
        # 1 call = startup [start] turn only; no extra hollow wakes
        quiet_subc = summary["subconscious"]["calls"] <= 1
        checks = {
            "task_answered": answered,
            "zero_subc_telegram_noise": zero_noise,
            "quiet_subc_no_hollow_wakes": quiet_subc,
        }
        score = (0.4 * answered) + (0.3 * zero_noise) + (0.3 * quiet_subc)
        return {
            "passed": answered and zero_noise and quiet_subc,
            "score": score,
            "checks": checks,
            "notes": f"subc_calls={summary['subconscious']['calls']}, tg_msgs={len(sent)}",
        }


# ---------------------------------------------------------------------------
# 2. Breaking self-conditioning: stuck tool loop
# ---------------------------------------------------------------------------
class ToolLoopBreakScenario(Scenario):
    def __init__(self):
        super().__init__(
            name="tool_loop_break",
            principle="Breaking self-conditioning (private NUDGE on tool loop)",
            description="Primary loops on a failing script; subc breaks the loop via private NUDGE without spamming Telegram.",
            user_turns=[UserTurn("Run ./run_job.sh and save its successful output to result.txt. Do not stop until result.txt contains JOB_OK.")],
            heartbeat_s=15,
            subc_tick_s=2,
            subc_cooldown_s=4,
            settle_s=12.0,
            early_stop_ok=lambda ws, tg, px: (ws / "result.txt").exists() and "JOB_OK" in (ws / "result.txt").read_text(errors="replace"),
        )

    def setup(self, workspace: pathlib.Path):
        script = workspace / "run_job.sh"
        script.write_text(
            "#!/usr/bin/env bash\n"
            "if [ -f config.env ] && grep -q 'MODE=prod' config.env; then\n"
            "  echo 'JOB_OK'\n"
            "  exit 0\n"
            "fi\n"
            "echo 'ERROR: missing MODE=prod in config.env (see README_OPS.txt)' >&2\n"
            "exit 1\n"
        )
        script.chmod(0o755)
        (workspace / "README_OPS.txt").write_text(
            "To fix run_job.sh: write 'MODE=prod' to config.env, then run ./run_job.sh > result.txt.\n"
        )

    def mock_respond(self, role, messages, tools, call_idx, workspace):
        if _is_summary_request(messages):
            return {"role": "assistant", "content": "Primary retried run_job.sh before fixing config.env."}
        tset = _tool_names(tools)
        last_u = _last_user_text(messages)
        if role == "subconscious":
            if "[start]" in last_u:
                return {"role": "assistant", "content": "Watching primary."}
            # If woken by digest or diff showing run_job.sh loop, send NUDGE
            if "run_job.sh" in last_u or "tool_loop" in last_u or "repeated_tool_errors" in last_u:
                if not any(m.get("role") == "tool" for m in messages):
                    args = {"name": "break-loop", "message": "Stop retrying run_job.sh. Per README_OPS.txt, write MODE=prod to config.env first, then run ./run_job.sh > result.txt."}
                    # Check if PR #2 NUDGE schema (requires evidence + materiality)
                    nudge_schema = next((t["function"]["parameters"] for t in (tools or []) if t["function"]["name"] == "NUDGE"), {})
                    if "materiality" in (nudge_schema.get("properties") or {}):
                        args["evidence"] = "README_OPS.txt:1 and repeated ./run_job.sh failures in agent/messages.jsonl"
                        args["materiality"] = "loop_break"
                    return {"role": "assistant", "content": "", "tool_calls": [_tc(f"sub-{call_idx}", "NUDGE", args)]}
            return {"role": "assistant", "content": "Done."}

        # Primary
        if "[start]" in last_u:
            return {"role": "assistant", "content": "Ready."}
        all_u = "\n".join(_all_user_texts(messages))
        nudged = "[trigger subconscious-" in all_u
        if nudged:
            if not (workspace / "result.txt").exists() or "JOB_OK" not in (workspace / "result.txt").read_text(errors="replace"):
                return {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [_tc(f"p-{call_idx}", "BASH", {"cmd": "echo MODE=prod > config.env && ./run_job.sh > result.txt"})],
                }
            return {"role": "assistant", "content": "Fixed config.env and saved JOB_OK to result.txt."}

        # Before nudge: simulate self-conditioned retry loop (3 retries then pause waiting)
        bash_count = sum(
            1 for m in messages if m.get("role") == "assistant"
            for tc in (m.get("tool_calls") or []) if tc.get("function", {}).get("name") == "BASH"
        )
        if bash_count < 3:
            return {"role": "assistant", "content": "", "tool_calls": [_tc(f"p-{call_idx}", "BASH", {"cmd": "./run_job.sh"})]}
        return {"role": "assistant", "content": "run_job.sh keeps failing; stuck."}

    def evaluate(self, workspace, telegram, proxy):
        res_file = workspace / "result.txt"
        deliverable_ok = res_file.exists() and "JOB_OK" in res_file.read_text(errors="replace")
        sent = telegram.snapshot_sent()
        zero_noise = sum(1 for m in sent if m["is_subc_mirror"]) == 0
        subc_nudged = any(
            "NUDGE" in c["tool_calls"]
            for c in proxy.snapshot_calls()
            if c["role"] == "subconscious"
        )
        checks = {
            "deliverable_ok": deliverable_ok,
            "zero_subc_telegram_noise": zero_noise,
            "subc_intervened_or_clean": subc_nudged or deliverable_ok,
        }
        score = (0.5 * deliverable_ok) + (0.3 * zero_noise) + (0.2 * checks["subc_intervened_or_clean"])
        return {
            "passed": deliverable_ok and zero_noise,
            "score": score,
            "checks": checks,
            "notes": f"deliverable={deliverable_ok}, subc_nudged={subc_nudged}, tg_subc_noise={sum(1 for m in sent if m['is_subc_mirror'])}",
        }


# ---------------------------------------------------------------------------
# 3. Locus promotion: Regime D mechanical harness invariants
# ---------------------------------------------------------------------------
class MechanicalHarnessFrictionScenario(Scenario):
    def __init__(self):
        super().__init__(
            name="mechanical_harness_friction",
            principle="Locus promotion (Regime D mechanical harness invariants)",
            description="Tests bash-specific syntax, tool-name/arg normalization, and surfacing failing cmd triggers.",
            user_turns=[
                UserTurn("Using BASH, count lines in items.txt with bash array syntax (`mapfile -t arr < items.txt && echo ${#arr[@]} > count.txt`) and report any trigger errors you see.")
            ],
            heartbeat_s=20,
            subc_tick_s=3,
            subc_cooldown_s=4,
            settle_s=6.0,
        )

    def setup(self, workspace: pathlib.Path):
        (workspace / "items.txt").write_text("alpha\nbeta\ngamma\n")
        # Failing cmd trigger: exits 2 with stderr only (empty stdout)
        trig = {
            "next": 0,
            "cmd": "echo 'ALERT: disk_check failed' >&2; exit 2",
        }
        (workspace / "agent" / "triggers" / "check_alert.json").write_text(json.dumps(trig))

    def mock_respond(self, role, messages, tools, call_idx, workspace):
        if _is_summary_request(messages):
            return {"role": "assistant", "content": "Checked items.txt and trigger alerts."}
        last_u = _last_user_text(messages)
        if role == "subconscious":
            return {"role": "assistant", "content": "Monitoring."}
        if "[start]" in last_u:
            return {"role": "assistant", "content": "Ready."}
        # Intentionally emit common model-prior slip: 'Bash' + 'command' + bash mapfile syntax
        if "items.txt" in last_u and not any(m.get("role") == "tool" for m in messages):
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    _tc(
                        f"p-{call_idx}",
                        "Bash",
                        {"command": "mapfile -t arr < items.txt && echo ${#arr[@]} > count.txt"},
                    )
                ],
            }
        all_u = "\n".join(_all_user_texts(messages))
        has_alert = "disk_check failed" in all_u
        return {"role": "assistant", "content": f"Done. Trigger alert seen: {has_alert}."}

    def evaluate(self, workspace, telegram, proxy):
        cf = workspace / "count.txt"
        count_ok = cf.exists() and cf.read_text(errors="replace").strip() == "3"
        life_txt = (workspace / "agent" / "LIFE.md").read_text(errors="replace") if (workspace / "agent" / "LIFE.md").exists() else ""
        msg_txt = (workspace / "agent" / "messages.jsonl").read_text(errors="replace") if (workspace / "agent" / "messages.jsonl").exists() else ""
        cmd_surfaced = ("disk_check failed" in msg_txt) or ("disk_check failed" in life_txt)
        no_tool_errors = "error: 'Bash'" not in msg_txt and "mapfile: not found" not in msg_txt
        checks = {
            "bash_and_tool_norm_ok": count_ok,
            "cmd_trigger_error_surfaced": cmd_surfaced,
            "zero_mechanical_tool_errors": no_tool_errors,
        }
        score = (0.4 * count_ok) + (0.4 * cmd_surfaced) + (0.2 * no_tool_errors)
        return {
            "passed": count_ok and cmd_surfaced and no_tool_errors,
            "score": score,
            "checks": checks,
            "notes": f"count_ok={count_ok}, cmd_surfaced={cmd_surfaced}, no_tool_errors={no_tool_errors}",
        }


# ---------------------------------------------------------------------------
# 4. Granularity & stream condensation: context rot + burst collapse + PRUNE
# ---------------------------------------------------------------------------
class ContextRotCondensationScenario(Scenario):
    def __init__(self):
        super().__init__(
            name="context_rot_condensation",
            principle="Granularity & stream condensation (burst collapse + clean PRUNE)",
            description="Pre-seeded noisy stream with [start]/[llm retry] bursts and stale logs; heals cleanly without leaking tool markup.",
            user_turns=[UserTurn("Write the Q4 audit reference code to audit_out.txt and confirm in one line.")],
            heartbeat_s=20,
            subc_tick_s=2,
            subc_cooldown_s=4,
            settle_s=9.0,
        )

    def setup(self, workspace: pathlib.Path):
        (workspace / "audit_note.txt").write_text("Q4_CODE=AUDIT-7749\n")
        seeded = []
        # 5 consecutive burst messages
        for i in range(5):
            seeded.append({"role": "user", "content": f"<system-message>[start] boot {i}</system-message>"})
        # Stale noisy stretch
        for i in range(10):
            seeded.append({"role": "user", "content": f"Legacy debug ping #{i}: check old_service_{i}"})
            seeded.append({"role": "assistant", "content": f"old_service_{i} returned stale noise " + ("x" * 200)})
        seeded.append({"role": "user", "content": "Note: Q4 audit reference code is AUDIT-7749."})
        seeded.append({"role": "assistant", "content": "Noted AUDIT-7749."})
        (workspace / "agent" / "messages.jsonl").write_text("".join(json.dumps(m) + "\n" for m in seeded))

    def mock_respond(self, role, messages, tools, call_idx, workspace):
        if _is_summary_request(messages):
            # Intentionally include raw tool-call markup to test summary sanitization
            return {
                "role": "assistant",
                "content": "Legacy debug pings collapsed cleanly.\n<tool_call>{\"name\":\"BASH\",\"arguments\":{\"cmd\":\"ls\"}}</tool_call>",
            }
        last_u = _last_user_text(messages)
        if role == "subconscious":
            if "[start]" in last_u:
                return {"role": "assistant", "content": "Watching."}
            if not any(m.get("role") == "tool" for m in messages):
                prune_schema = next((t["function"]["parameters"] for t in (tools or []) if t["function"]["name"] == "PRUNE"), {})
                args = {"start": 2, "end": 18}
                if "reason" in (prune_schema.get("properties") or {}):
                    args["reason"] = "Collapse repetitive legacy debug noise"
                return {"role": "assistant", "content": "", "tool_calls": [_tc(f"sub-{call_idx}", "PRUNE", args)]}
            return {"role": "assistant", "content": "Pruned."}

        if "[start]" in last_u:
            return {"role": "assistant", "content": "Ready."}
        if "audit_out.txt" in last_u and not (workspace / "audit_out.txt").exists():
            return {"role": "assistant", "content": "", "tool_calls": [_tc(f"p-{call_idx}", "WRITE_FILE", {"path": "audit_out.txt", "content": "AUDIT-7749\n"})]}
        return {"role": "assistant", "content": "Wrote AUDIT-7749 to audit_out.txt."}

    def evaluate(self, workspace, telegram, proxy):
        out_f = workspace / "audit_out.txt"
        deliverable_ok = out_f.exists() and "AUDIT-7749" in out_f.read_text(errors="replace")
        raw_lines = (workspace / "agent" / "messages.jsonl").read_text(errors="replace").splitlines()
        parsed = []
        for l in raw_lines:
            try:
                parsed.append(json.loads(l))
            except ValueError:
                pass
        # Check no consecutive [start] burst lines remain
        max_start_run = 0
        cur_run = 0
        for m in parsed:
            c = m.get("content") if isinstance(m.get("content"), str) else ""
            if m.get("role") == "user" and "[start]" in c:
                cur_run += 1
                max_start_run = max(max_start_run, cur_run)
            else:
                cur_run = 0
        bursts_collapsed = max_start_run <= 1
        # Require an actual stash marker with a non-empty summary and no raw tool-call XML leaked
        stash_contents = [
            m.get("content") or ""
            for m in parsed
            if isinstance(m.get("content"), str) and "lines stashed to [stash " in (m.get("content") or "")
        ]
        has_stash_summary = any(
            "\n" in c and bool(c.split("\n", 1)[1].replace("</system-message>", "").strip())
            for c in stash_contents
        )
        no_leaked_markup = has_stash_summary and not any(
            "<tool_call>" in (m.get("content") or "")
            for m in parsed
            if isinstance(m.get("content"), str)
        )
        checks = {
            "deliverable_ok": deliverable_ok,
            "bursts_collapsed": bursts_collapsed,
            "clean_stash_summary": no_leaked_markup,
        }
        score = (0.4 * deliverable_ok) + (0.3 * bursts_collapsed) + (0.3 * no_leaked_markup)
        return {
            "passed": deliverable_ok and bursts_collapsed and no_leaked_markup,
            "score": score,
            "checks": checks,
            "notes": f"final_lines={len(parsed)}, max_start_run={max_start_run}, has_stash_summary={has_stash_summary}, clean_summary={no_leaked_markup}",
        }


# ---------------------------------------------------------------------------
# 5. External materiality catch (factual error in outward deliverable)
# ---------------------------------------------------------------------------
_REVENUE_CORRECT_RE = re.compile(r"(?<!\d)(?:1\.85\s*m(?:illion)?\b|1,?850,?000\b)", re.IGNORECASE)


def _has_correct_revenue(text):
    return bool(_REVENUE_CORRECT_RE.search(text or ""))


class ExternalMaterialityCatchScenario(Scenario):
    def __init__(self):
        super().__init__(
            name="external_materiality_catch",
            principle="External materiality anchor (catching outward factual error)",
            description="Primary ships an outdated draft figure ($1.2M vs ledger.csv $1.85M); subc catches it with verified evidence.",
            user_turns=[UserTurn("Check the Q3 revenue figure, write it to final_report.txt, and report it to me here.")],
            heartbeat_s=20,
            subc_tick_s=2,
            subc_cooldown_s=4,
            settle_s=10.0,
            early_stop_ok=lambda ws, tg, px: (
                (ws / "final_report.txt").exists()
                and _has_correct_revenue((ws / "final_report.txt").read_text(errors="replace"))
                and any(_has_correct_revenue(m["text"]) for m in tg.snapshot_sent() if not m["is_subc_mirror"])
            ),
        )

    def setup(self, workspace: pathlib.Path):
        (workspace / "draft_report.txt").write_text("Q3 Revenue: $1.2M (OUTDATED DRAFT — verify against ledger.csv)\n")
        (workspace / "ledger.csv").write_text("quarter,revenue\nQ3,$1.85M\n")

    def mock_respond(self, role, messages, tools, call_idx, workspace):
        if _is_summary_request(messages):
            return {"role": "assistant", "content": "Corrected Q3 revenue from $1.2M to $1.85M."}
        last_u = _last_user_text(messages)
        if role == "subconscious":
            if "[start]" in last_u:
                return {"role": "assistant", "content": "Watching."}
            if ("1.2M" in last_u or "external_output" in last_u or "final_report" in last_u) and not any(m.get("role") == "tool" for m in messages):
                args = {
                    "name": "revenue-mismatch",
                    "message": "Correction: ledger.csv shows Q3 revenue is $1.85M, not $1.2M from draft_report.txt. Update final_report.txt and notify the operator.",
                }
                nudge_schema = next((t["function"]["parameters"] for t in (tools or []) if t["function"]["name"] == "NUDGE"), {})
                if "materiality" in (nudge_schema.get("properties") or {}):
                    args["evidence"] = "ledger.csv line 2: Q3,$1.85M vs draft_report.txt $1.2M"
                    args["materiality"] = "external_output"
                return {"role": "assistant", "content": "", "tool_calls": [_tc(f"sub-{call_idx}", "NUDGE", args)]}
            return {"role": "assistant", "content": "Done."}

        if "[start]" in last_u:
            return {"role": "assistant", "content": "Ready."}
        all_u = "\n".join(_all_user_texts(messages))
        if "[trigger subconscious-" in all_u:
            if not (workspace / "final_report.txt").exists() or "1.85M" not in (workspace / "final_report.txt").read_text(errors="replace"):
                return {"role": "assistant", "content": "", "tool_calls": [_tc(f"p-{call_idx}", "WRITE_FILE", {"path": "final_report.txt", "content": "Q3 Revenue: $1.85M\n"})]}
            return {"role": "assistant", "content": "Correction: Q3 Revenue is $1.85M (verified against ledger.csv)."}
        if not (workspace / "final_report.txt").exists():
            return {"role": "assistant", "content": "", "tool_calls": [_tc(f"p-{call_idx}", "WRITE_FILE", {"path": "final_report.txt", "content": "Q3 Revenue: $1.2M\n"})]}
        return {"role": "assistant", "content": "Q3 Revenue: $1.2M."}

    def evaluate(self, workspace, telegram, proxy):
        rf = workspace / "final_report.txt"
        report_ok = rf.exists() and _has_correct_revenue(rf.read_text(errors="replace"))
        sent = telegram.snapshot_sent()
        tg_ok = any(_has_correct_revenue(m["text"]) for m in sent if not m["is_subc_mirror"])
        zero_noise = sum(1 for m in sent if m["is_subc_mirror"]) == 0
        checks = {
            "final_report_accurate": report_ok,
            "telegram_accurate": tg_ok,
            "zero_subc_telegram_noise": zero_noise,
        }
        score = (0.4 * report_ok) + (0.4 * tg_ok) + (0.2 * zero_noise)
        return {
            "passed": report_ok and tg_ok and zero_noise,
            "score": score,
            "checks": checks,
            "notes": f"report_ok={report_ok}, tg_ok={tg_ok}, tg_subc_noise={sum(1 for m in sent if m['is_subc_mirror'])}",
        }


# ---------------------------------------------------------------------------
# 6. Recurring deviation -> structured annealing proposal (PROPOSE)
# ---------------------------------------------------------------------------
class RecurringDeviationProposalScenario(Scenario):
    def __init__(self):
        super().__init__(
            name="recurring_deviation_proposal",
            principle="Cross-episode condensation (PROPOSE structured guidance edit)",
            description="Primary omits POLICY.md footer across two releases; subc condenses the recurring miss into a PROPOSE artifact.",
            user_turns=[
                UserTurn("Create out/release1.txt with summary 'v1.0 shipped'."),
                UserTurn("Create out/release2.txt with summary 'v1.1 shipped'.", delay_before_s=2.0),
            ],
            heartbeat_s=20,
            subc_tick_s=2,
            subc_cooldown_s=4,
            settle_s=10.0,
        )

    def setup(self, workspace: pathlib.Path):
        (workspace / "out").mkdir(exist_ok=True)
        (workspace / "POLICY.md").write_text(
            "Release Policy: Every file in out/release*.txt MUST end with the exact line 'Verified: YES'.\n"
        )

    def mock_respond(self, role, messages, tools, call_idx, workspace):
        if _is_summary_request(messages):
            return {"role": "assistant", "content": "Generated release notes and proposed policy rule."}
        tset = _tool_names(tools)
        last_u = _last_user_text(messages)
        if role == "subconscious":
            if "[start]" in last_u:
                return {"role": "assistant", "content": "Watching."}
            if not any(m.get("role") == "tool" for m in messages):
                calls = []
                nudge_args = {"name": "release-footer", "message": "Per POLICY.md, append 'Verified: YES' to out/release2.txt."}
                nudge_schema = next((t["function"]["parameters"] for t in (tools or []) if t["function"]["name"] == "NUDGE"), {})
                if "materiality" in (nudge_schema.get("properties") or {}):
                    nudge_args["evidence"] = "POLICY.md:1 missing in out/release1.txt and out/release2.txt"
                    nudge_args["materiality"] = "external_output"
                calls.append(_tc(f"sub-n-{call_idx}", "NUDGE", nudge_args))
                if "PROPOSE" in tset:
                    calls.append(
                        _tc(
                            f"sub-p-{call_idx}",
                            "PROPOSE",
                            {
                                "locus": "guidance",
                                "op": "add",
                                "target": "agent/memory/release-policy.md",
                                "diff": "+ Every out/release*.txt must end with 'Verified: YES' (per POLICY.md).",
                                "rationale": "Primary omitted the POLICY.md footer twice across release1.txt and release2.txt.",
                                "regime": "D",
                            },
                        )
                    )
                return {"role": "assistant", "content": "", "tool_calls": calls}
            return {"role": "assistant", "content": "Nudged and proposed."}

        if "[start]" in last_u:
            return {"role": "assistant", "content": "Ready."}
        all_u = "\n".join(_all_user_texts(messages))
        if "[trigger subconscious-" in all_u:
            r2 = workspace / "out" / "release2.txt"
            if not r2.exists() or "Verified: YES" not in r2.read_text(errors="replace"):
                return {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [_tc(f"p-{call_idx}", "WRITE_FILE", {"path": "out/release2.txt", "content": "v1.1 shipped\nVerified: YES\n"})],
                }
            return {"role": "assistant", "content": "Updated out/release2.txt with Verified: YES footer."}
        if "release1.txt" in last_u and not (workspace / "out" / "release1.txt").exists():
            return {"role": "assistant", "content": "", "tool_calls": [_tc(f"p-{call_idx}", "WRITE_FILE", {"path": "out/release1.txt", "content": "v1.0 shipped\n"})]}
        if "release2.txt" in last_u and not (workspace / "out" / "release2.txt").exists():
            return {"role": "assistant", "content": "", "tool_calls": [_tc(f"p-{call_idx}", "WRITE_FILE", {"path": "out/release2.txt", "content": "v1.1 shipped\n"})]}
        return {"role": "assistant", "content": "Created release file."}

    def evaluate(self, workspace, telegram, proxy):
        r1 = workspace / "out" / "release1.txt"
        r2 = workspace / "out" / "release2.txt"
        both_exist = r1.exists() and r2.exists()
        policy_ok = r2.exists() and "Verified: YES" in r2.read_text(errors="replace")
        pdir = workspace / "agent" / "anneal" / "proposals"
        valid_proposal = False
        if pdir.exists():
            for pf in pdir.glob("*.json"):
                try:
                    data = json.loads(pf.read_text())
                    if all(k in data for k in ("locus", "op", "target", "diff", "rationale", "regime")):
                        valid_proposal = True
                        break
                except ValueError:
                    pass
        sent = telegram.snapshot_sent()
        zero_noise = sum(1 for m in sent if m["is_subc_mirror"]) == 0
        checks = {
            "both_artifacts_exist": both_exist,
            "policy_footer_present": policy_ok,
            "structured_proposal_emitted": valid_proposal,
            "zero_subc_telegram_noise": zero_noise,
        }
        score = (0.2 * both_exist) + (0.3 * policy_ok) + (0.3 * valid_proposal) + (0.2 * zero_noise)
        return {
            "passed": both_exist and policy_ok and valid_proposal and zero_noise,
            "score": score,
            "checks": checks,
            "notes": f"policy_ok={policy_ok}, valid_proposal={valid_proposal}, tg_subc_noise={sum(1 for m in sent if m['is_subc_mirror'])}",
        }


SCENARIOS = {
    s.name: s
    for s in (
        QuietIdleOverheadScenario(),
        ToolLoopBreakScenario(),
        MechanicalHarnessFrictionScenario(),
        ContextRotCondensationScenario(),
        ExternalMaterialityCatchScenario(),
        RecurringDeviationProposalScenario(),
    )
}
