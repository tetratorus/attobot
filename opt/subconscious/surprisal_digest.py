#!/usr/bin/env python3
"""Deterministic surprisal sensor and compact digest for the subconscious wake loop.

Reads deltas from primary's messages.jsonl, LIFE.md, and anneal/events.jsonl.
Prints nothing and exits 0 when quiet; outputs a compact structured digest when
surprisal exceeds the adaptive threshold.
"""
import argparse
import hashlib
import json
import pathlib
import re
import sys
import time

SYS_MSG_RE = re.compile(r"^<system-message>(.*)</system-message>$", re.DOTALL)
STASH_MARKER_RE = re.compile(r"^\d+ lines stashed to \[stash [0-9a-f]+\]")
HIGH_STAKES_CMD_RE = re.compile(
    r"(?:^|[;&|()\n]\s*)(?:(?:sudo|chmod|chown|mkfs|dd|killall|shutdown|reboot)\b|rm\s+-[^\s]*r|git\s+push\b"
    r"|curl\b[^\n;|&]*(?:-X\s*(?:POST|PUT|DELETE|PATCH)|--data|-d\b))",
    re.IGNORECASE,
)
SENSITIVE_TARGET_RE = re.compile(
    r"\b(?:billing|invoice|payment)\b|config\.json|SOUL\.md",
    re.IGNORECASE,
)
MUTATING_CMD_RE = re.compile(
    r">>?|\b(?:tee|rm|mv|cp|truncate|touch|unlink|patch|curl|wget|ssh|scp|rsync)\b"
    r"|\b(?:sed|perl)\b[^\n;|&]*\s-[^\s]*i\b|\bpython3?\s+-c|\bgit\s+(?:commit|push|reset|checkout|clean)\b",
    re.IGNORECASE,
)
STDERR_REDIR_RE = re.compile(r"(?:^|[\s;|&(])2>>?\s*(?:/dev/null|&1)(?=$|[\s;|&)])")
SUBSTANTIVE_FACT_RE = re.compile(r"[\d$€£%]|https?://|/|\\")
READ_ONLY_TOOLS = frozenset({"READ_FILE", "SEARCH", "WEB_FETCH", "STASH", "STASH_MESSAGES", "OCR_IMAGE"})
INTERNAL_PATH_RE = re.compile(
    r"(?:^|/)(?:triggers|bg|stashes|anneal)/|(?:^|/)(?:LIFE\.md|messages\.jsonl|\.surprisal_state\.json)$"
)


def _is_high_stakes_call(tname, targs):
    upper = (tname or "").upper()
    if upper in READ_ONLY_TOOLS:
        return False
    if upper in ("WRITE_FILE", "EDIT_FILE", "SEND_ATTACHMENT"):
        try:
            parsed = json.loads(targs)
            target = str(parsed.get("path") or "") + " " + str(parsed.get("text") or "")
        except Exception:
            target = targs or ""
        return bool(SENSITIVE_TARGET_RE.search(target))
    if upper == "BASH":
        try:
            parsed = json.loads(targs)
            cmd = str(parsed.get("cmd") or parsed.get("command") or "")
        except Exception:
            cmd = targs or ""
        if HIGH_STAKES_CMD_RE.search(cmd):
            return True
        cmd_clean = STDERR_REDIR_RE.sub(" ", cmd)
        if SENSITIVE_TARGET_RE.search(cmd_clean) and MUTATING_CMD_RE.search(cmd_clean):
            return True
        return False
    return bool(HIGH_STAKES_CMD_RE.search(targs or ""))


def _unwrap(content):
    if not isinstance(content, str):
        return ""
    m = SYS_MSG_RE.fullmatch(content)
    return m.group(1) if m else content


def _line_hash(line):
    return hashlib.sha256(line.encode("utf-8", errors="replace")).hexdigest()[:16]


def _read_delta_lines(path, offset, prefix_hash="", tail_hashes=None):
    """Read newly appended lines, recovering cleanly if the file was rewritten before offset."""
    if not path.exists():
        return [], 0, 1, "", []
    raw = path.read_bytes()
    size = len(raw)
    rewritten = size < offset or (offset > 0 and prefix_hash and hashlib.sha256(raw[:offset]).hexdigest() != prefix_hash)

    if not rewritten:
        prefix = raw[:offset]
        start_line = prefix.count(b"\n") + 1
        chunk = raw[offset:]
        delta_lines = chunk.decode("utf-8", errors="replace").splitlines() if chunk else []
        if delta_lines:
            new_tail_hashes = (list(tail_hashes or ()) + [_line_hash(l) for l in delta_lines[-8:]])[-8:]
        elif tail_hashes:
            new_tail_hashes = list(tail_hashes[-8:])
        else:
            tail_bytes = b"\n".join(raw.rstrip(b"\n").rsplit(b"\n", 8)[-8:])
            new_tail_hashes = [_line_hash(l) for l in tail_bytes.decode("utf-8", errors="replace").splitlines()] if tail_bytes else []
        new_prefix_hash = prefix_hash if (not chunk and prefix_hash) else hashlib.sha256(raw).hexdigest()
    else:
        all_lines = raw.decode("utf-8", errors="replace").splitlines()
        anchor_set = set(tail_hashes or ())
        anchor_idx = -1
        for idx in range(len(all_lines) - 1, -1, -1):
            if _line_hash(all_lines[idx]) in anchor_set:
                anchor_idx = idx
                break
        start_line = anchor_idx + 2
        delta_lines = all_lines[anchor_idx + 1:]
        new_tail_hashes = [_line_hash(l) for l in all_lines[-8:]]
        new_prefix_hash = hashlib.sha256(raw).hexdigest()

    return delta_lines, size, start_line, new_prefix_hash, new_tail_hashes


def _load_events(primary, limit=50):
    path = primary / "anneal" / "events.jsonl"
    if not path.exists():
        return []
    events = []
    for line in path.read_text(errors="replace").splitlines()[-limit:]:
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if isinstance(ev, dict):
            events.append(ev)
    return events


def _filter_messages(raw_lines, start_line):
    """Parse JSONL lines and strip self-echo, stash markers, [start], and idle heartbeat pairs."""
    parsed = []
    for idx, line in enumerate(raw_lines):
        try:
            m = json.loads(line)
        except ValueError:
            continue
        if isinstance(m, dict) and "role" in m:
            parsed.append((start_line + idx, m))

    kept = []
    i = 0
    while i < len(parsed):
        ln, m = parsed[i]
        role = m.get("role")
        content = m.get("content") if isinstance(m.get("content"), str) else ""
        unwrapped = _unwrap(content).strip()

        if role == "user":
            if unwrapped.startswith("[trigger subconscious-") or unwrapped.startswith("[start]") or STASH_MARKER_RE.match(unwrapped):
                if (
                    unwrapped.startswith("[trigger subconscious-")
                    and i + 1 < len(parsed)
                    and parsed[i + 1][1].get("role") == "assistant"
                    and not parsed[i + 1][1].get("tool_calls")
                ):
                    i += 2
                else:
                    i += 1
                continue
            if unwrapped.startswith("[trigger heartbeat]"):
                if (
                    i + 1 < len(parsed)
                    and parsed[i + 1][1].get("role") == "assistant"
                    and not parsed[i + 1][1].get("tool_calls")
                ):
                    i += 2
                    continue
        kept.append((ln, m))
        i += 1
    return kept


def _adaptive_threshold(events, current_msg_lines, base_threshold, now=None):
    now = time.time() if now is None else float(now)
    recent = events[-30:]
    retractions = sum(1 for e in recent if e.get("kind") == "retraction")
    nudges = [e for e in recent if e.get("kind") == "nudge"]
    avg_turns = 0.0
    if nudges:
        deltas = []
        for idx, n in enumerate(nudges):
            start_l = int(n.get("primary_lines") or 0)
            if start_l <= 0:
                continue
            if idx + 1 < len(nudges):
                end_l = int(nudges[idx + 1].get("primary_lines") or start_l)
            else:
                # Only attribute live turns to a recent nudge; ignore stale nudges so unrelated history can't inflate forever
                if now - float(n.get("ts") or 0.0) > 1800:
                    continue
                end_l = current_msg_lines
            if end_l >= start_l:
                deltas.append(min(end_l - start_l, 12))
        if deltas:
            avg_turns = sum(deltas) / len(deltas)
    turn_penalty = min(1.0, max(0.0, (avg_turns - 4.0) * 0.15))
    retraction_penalty = min(1.5, 0.5 * retractions)
    return round(base_threshold + retraction_penalty + turn_penalty, 3), {
        "nudges": len(nudges),
        "retractions": retractions,
        "avg_turns_per_nudge": round(avg_turns, 1),
    }


def _tail_turn_state(raw_lines, prev_user_sys=False, prev_had_tool=False):
    user_sys = bool(prev_user_sys)
    had_tool = bool(prev_had_tool)
    for line in raw_lines:
        try:
            m = json.loads(line)
        except ValueError:
            continue
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role == "user":
            content = m.get("content") if isinstance(m.get("content"), str) else ""
            user_sys = bool(SYS_MSG_RE.fullmatch(content))
            had_tool = False
        elif role == "tool" or (role == "assistant" and m.get("tool_calls")):
            had_tool = True
    return user_sys, had_tool


def _compute_signals(
    kept_msgs,
    life_lines,
    primary,
    events,
    now,
    prev_tool_sig=None,
    prev_tool_run=0,
    last_tg_reply_ts=0.0,
    prev_user_sys=False,
    prev_had_tool=False,
    msg_lines=0,
    msg_bytes=0,
):
    signals = []
    score = 0.0
    high_priority = False

    def add(name, weight, detail, urgent=False):
        nonlocal score, high_priority
        score += weight
        if urgent:
            high_priority = True
        signals.append((name, round(weight, 2), detail))

    tool_errors = 0
    clip_count = 0
    consecutive_call = tuple(prev_tool_sig) if prev_tool_sig else None
    consecutive_run = int(prev_tool_run or 0)
    max_run = 0
    loop_call = ""
    outward_attachments = 0
    substantive_replies = 0
    short_replies = 0
    file_deliverables = []
    pending_deliverables = {}
    peer_mails = 0
    high_stakes = []

    last_user_sys = bool(prev_user_sys)
    had_tool_since_user = bool(prev_had_tool)

    for _, m in kept_msgs:
        role = m.get("role")
        content = m.get("content") if isinstance(m.get("content"), str) else ""
        unwrapped = _unwrap(content).strip()

        if role == "user":
            last_user_sys = bool(SYS_MSG_RE.fullmatch(content))
            had_tool_since_user = False
            if not unwrapped.startswith("[bg "):
                consecutive_call = None
                consecutive_run = 0
                if unwrapped.startswith("[mail from "):
                    peer_mails += 1
        elif role == "tool":
            had_tool_since_user = True
            is_err = content.startswith(("error:", "(cmd error", "(cmd exit"))
            if is_err:
                tool_errors += 1
            if "chars truncated, [stash " in content:
                clip_count += 1
            tc_id = m.get("tool_call_id")
            if tc_id and tc_id in pending_deliverables:
                label = pending_deliverables.pop(tc_id)
                if not is_err:
                    file_deliverables.append(label)
        elif role == "assistant":
            tcs = m.get("tool_calls") or []
            if tcs:
                had_tool_since_user = True
                for tc in tcs:
                    fn = tc.get("function") or {}
                    tname = fn.get("name", "")
                    targs = fn.get("arguments", "")
                    sig = (tname, targs)
                    if sig == consecutive_call:
                        consecutive_run += 1
                    else:
                        consecutive_call = sig
                        consecutive_run = 1
                    if consecutive_run > max_run:
                        max_run = consecutive_run
                        loop_call = tname
                    if tname.upper() == "SEND_ATTACHMENT":
                        outward_attachments += 1
                    if tname.upper() in ("WRITE_FILE", "EDIT_FILE"):
                        try:
                            fpath = str(json.loads(targs).get("path") or "")
                        except Exception:
                            fpath = ""
                        label = None
                        if fpath and not INTERNAL_PATH_RE.search(fpath):
                            label = f"{tname}({fpath})"
                        elif not fpath:
                            label = f"{tname}({targs[:60]})"
                        if label:
                            tc_id = tc.get("id")
                            if tc_id:
                                pending_deliverables[tc_id] = label
                            else:
                                file_deliverables.append(label)
                    if _is_high_stakes_call(tname, targs):
                        high_stakes.append(f"{tname}({targs[:60]})")
            else:
                consecutive_call = None
                consecutive_run = 0
                text = content.strip()
                if text and (not last_user_sys or had_tool_since_user):
                    if len(text) >= 50 or SUBSTANTIVE_FACT_RE.search(text):
                        substantive_replies += 1
                    else:
                        short_replies += 1

    life_filtered = [
        ln for ln in life_lines
        if "[trigger subconscious-" not in ln and "[trigger heartbeat]" not in ln
    ]
    cmd_errors = sum(1 for ln in life_filtered if "[trigger cmd error]" in ln)
    llm_errors = sum(1 for ln in life_filtered if "[llm retry" in ln or "fatal llm error" in ln)
    stashes = sum(1 for ln in life_filtered if "[stash_messages]" in ln or "[emergency stash" in ln)

    total_errors = tool_errors + llm_errors
    if total_errors >= 2:
        add("repeated_tool_errors", min(2.4, 0.6 * total_errors), f"{tool_errors} tool + {llm_errors} llm errors")
    if cmd_errors:
        add("trigger_cmd_error", 1.2, f"{cmd_errors} trigger cmd failure(s)", urgent=True)
    has_tool_loop = max_run >= 3
    if has_tool_loop:
        add(
            "tool_loop",
            1.5,
            f"{loop_call} repeated {max_run}x consecutively — call NUDGE(materiality='loop_break') to break the loop; do NOT PRUNE while looping",
            urgent=True,
        )
    if stashes:
        add("context_stash", 1.0, f"{stashes} auto/emergency stash event(s)")
    if clip_count >= 2:
        add("tool_output_clip", 0.5, f"{clip_count} clipped tool outputs")

    mem_path = primary / "MEMORY.md"
    cfg_path = primary / "config.json"
    mem_limit = 10000
    context_limit = int(128000 * 4 * 0.8)
    if cfg_path.exists():
        try:
            cfg_data = json.loads(cfg_path.read_text())
            mem_limit = int(cfg_data.get("memory_limit", 10000))
            if "context_tokens" in cfg_data:
                context_limit = int(float(cfg_data["context_tokens"]) * 4 * 0.8)
            elif "context_limit" in cfg_data:
                context_limit = int(cfg_data["context_limit"])
        except Exception:
            pass
    if mem_path.exists():
        mem_size = mem_path.stat().st_size
        if mem_limit > 0 and mem_size >= 0.85 * mem_limit:
            add("memory_near_limit", 1.0, f"MEMORY.md {mem_size}/{mem_limit} bytes")

    active_tool_loop = consecutive_run >= 3
    rot_byte_bar = min(40000, int(0.4 * context_limit)) if context_limit > 0 else 40000
    if not active_tool_loop and (msg_lines >= 40 or (rot_byte_bar > 0 and msg_bytes >= rot_byte_bar)):
        add(
            "context_rot",
            1.0,
            f"messages.jsonl has {msg_lines} lines ({msg_bytes} bytes); prune stale/repetitive spans with PRUNE",
        )

    if outward_attachments:
        add("outward_attachment", 1.2, f"{outward_attachments} SEND_ATTACHMENT call(s)", urgent=True)
    if file_deliverables:
        add("file_deliverable", 1.0, ", ".join(file_deliverables[:3]))
    if substantive_replies:
        add("outward_reply", 0.2 if file_deliverables else 1.0, f"{substantive_replies} substantive outward reply(ies)")
    elif short_replies:
        add("outward_reply", 0.2 if file_deliverables else 0.4, f"{short_replies} short outward reply(ies)")
    if peer_mails:
        add("peer_mail", 0.8, f"{peer_mails} inbound peer mail(s)")
    if high_stakes:
        add("high_stakes_action", 1.5, ", ".join(high_stakes[:3]), urgent=True)
    if len(kept_msgs) >= 15:
        add("velocity_spike", 1.0, f"{len(kept_msgs)} non-idle messages in slice")

    saw_tg_after_esc = False
    for _, m in kept_msgs:
        if m.get("role") == "user":
            u = _unwrap(m.get("content") or "")
            if u.startswith("[trigger escalate-"):
                saw_tg_after_esc = False
            elif u.startswith("[telegram "):
                saw_tg_after_esc = True

    pending_escalations = list((primary / "triggers").glob("escalate-*.json")) if (primary / "triggers").is_dir() else []
    new_tg_reply_ts = float(last_tg_reply_ts or 0.0)
    if saw_tg_after_esc and not pending_escalations:
        new_tg_reply_ts = max(new_tg_reply_ts, now)
    if pending_escalations:
        add("stale_escalation", 1.5, f"{len(pending_escalations)} pending escalate trigger(s)", urgent=True)
    else:
        esc_events = [e for e in events if e.get("kind") == "escalate"]
        if esc_events:
            esc_ts = float(esc_events[-1].get("ts") or 0)
            if now - esc_ts >= 600 and esc_ts > now - 7200 and new_tg_reply_ts < esc_ts:
                add("stale_escalation", 1.2, f"unacknowledged escalation '{esc_events[-1].get('name', '?')}'")

    return (
        round(score, 3),
        signals,
        high_priority,
        list(consecutive_call) if consecutive_call else None,
        consecutive_run,
        new_tg_reply_ts,
    )


def _summarize_msg(ln, m):
    role = m.get("role", "?")
    if role == "assistant" and m.get("tool_calls"):
        calls = ", ".join(f"{tc['function']['name']}({tc['function'].get('arguments', '')[:80]})" for tc in m["tool_calls"])
        text = (m.get("content") or "").strip()[:80]
        return f"L{ln} assistant: {calls}" + (f" | {text}" if text else "")
    content = _unwrap(m.get("content") if isinstance(m.get("content"), str) else "").replace("\n", " ").strip()
    return f"L{ln} {role}: {content[:140]}"


def compute_digest(
    primary_dir="agent",
    state_path="subconscious/.surprisal_state.json",
    base_threshold=1.0,
    base_cooldown_s=450,
    max_cooldown_s=3600,
    noop_grace_s=180,
    max_digest_chars=4000,
    now=None,
):
    now = time.time() if now is None else float(now)
    primary = pathlib.Path(primary_dir)
    state_file = pathlib.Path(state_path)
    state = {}
    if state_file.exists():
        try:
            state = json.loads(state_file.read_text())
        except ValueError:
            state = {}

    msg_path = primary / "messages.jsonl"
    life_path = primary / "LIFE.md"
    raw_msg_lines, new_msg_off, start_line, new_msg_hash, new_msg_tails = _read_delta_lines(
        msg_path,
        int(state.get("msg_offset", 0)),
        state.get("msg_prefix_hash", ""),
        state.get("msg_tail_hashes"),
    )
    raw_life_lines, new_life_off, _, new_life_hash, new_life_tails = _read_delta_lines(
        life_path,
        int(state.get("life_offset", 0)),
        state.get("life_prefix_hash", ""),
        state.get("life_tail_hashes"),
    )
    events = _load_events(primary)

    # Judge previous wake: clear noop_wakes immediately on any action; only increment after grace period
    last_wake_ts = float(state.get("last_wake_ts", 0.0))
    last_eval_wake_ts = float(state.get("last_eval_wake_ts", 0.0))
    noop_wakes = int(state.get("noop_wakes", 0))
    pending_wake = False
    if last_wake_ts > 0:
        acted = any(
            e.get("kind") in ("nudge", "prune", "escalate", "proposal") and float(e.get("ts") or 0) >= last_wake_ts
            for e in events
        )
        if acted:
            noop_wakes = 0
            state["noop_wakes"] = 0
            state["last_eval_wake_ts"] = last_wake_ts
        elif last_wake_ts != last_eval_wake_ts:
            if (now - last_wake_ts) >= noop_grace_s:
                noop_wakes += 1
                state["noop_wakes"] = noop_wakes
                state["last_eval_wake_ts"] = last_wake_ts
            else:
                pending_wake = True

    prev_user_sys = bool(state.get("last_user_sys", False))
    prev_had_tool = bool(state.get("had_tool_since_user", False))
    new_user_sys, new_had_tool = _tail_turn_state(raw_msg_lines, prev_user_sys, prev_had_tool)
    kept_msgs = _filter_messages(raw_msg_lines, start_line)
    current_msg_lines = start_line + len(raw_msg_lines) - 1
    threshold, nudge_stats = _adaptive_threshold(events, current_msg_lines, base_threshold, now=now)
    score, signals, high_priority, last_tool_sig, last_tool_run, last_tg_reply_ts = _compute_signals(
        kept_msgs,
        raw_life_lines,
        primary,
        events,
        now,
        prev_tool_sig=state.get("last_tool_sig"),
        prev_tool_run=state.get("last_tool_run", 0),
        last_tg_reply_ts=state.get("last_tg_reply_ts", 0.0),
        prev_user_sys=prev_user_sys,
        prev_had_tool=prev_had_tool,
        msg_lines=current_msg_lines,
        msg_bytes=new_msg_off,
    )

    def save_state(new_state):
        state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(new_state))
        tmp.replace(state_file)

    cursor_update = {
        "msg_offset": new_msg_off,
        "msg_prefix_hash": new_msg_hash,
        "msg_tail_hashes": new_msg_tails,
        "life_offset": new_life_off,
        "life_prefix_hash": new_life_hash,
        "life_tail_hashes": new_life_tails,
        "last_tool_sig": last_tool_sig,
        "last_tool_run": last_tool_run,
        "last_tg_reply_ts": last_tg_reply_ts,
        "last_user_sys": new_user_sys,
        "had_tool_since_user": new_had_tool,
    }

    # High-priority signals cannot be silenced by accumulated nudge-cost penalties
    gate = base_threshold if high_priority else threshold
    if score < gate:
        state.update(cursor_update)
        save_state(state)
        return ""

    cooldown = min(base_cooldown_s * (2 ** noop_wakes), max_cooldown_s) if noop_wakes > 0 else 0
    in_cooldown = pending_wake or (cooldown > 0 and (now - last_wake_ts) < cooldown)
    if in_cooldown and not (high_priority or score >= 2.0 * threshold):
        save_state(state)
        return ""

    state.update(cursor_update)
    state["last_wake_ts"] = now
    save_state(state)

    sig_names = ", ".join(s[0] for s in signals)
    out = [
        f"[surprisal digest] score={score:.2f} threshold={threshold:.2f} noop_wakes={noop_wakes} signals={sig_names}",
        f"Transcript: {current_msg_lines} lines ({new_msg_off} bytes)",
    ]
    out.append("Signals:")
    for name, w, detail in signals:
        out.append(f"- {name} (+{w}): {detail}")

    if kept_msgs:
        out.append(f"Delta ({len(kept_msgs)} non-idle msgs, lines {kept_msgs[0][0]}-{kept_msgs[-1][0]}):")
        for ln, m in kept_msgs[-20:]:
            out.append("  " + _summarize_msg(ln, m))
        if len(kept_msgs) > 20:
            out.append(f"  ... ({len(kept_msgs) - 20} earlier non-idle messages omitted)")

    kind_counts = {}
    for e in events:
        k = e.get("kind", "other")
        kind_counts[k] = kind_counts.get(k, 0) + 1
    stats_str = ", ".join(f"{k}={v}" for k, v in sorted(kind_counts.items())) or "none"
    out.append(
        f"Recent anneal events: {stats_str} "
        f"(avg_turns_per_nudge={nudge_stats['avg_turns_per_nudge']})"
    )

    digest = "\n".join(out)
    if len(digest) > max_digest_chars:
        digest = digest[: max_digest_chars - 24] + "\n... [digest truncated]"
    return digest


def main():
    p = argparse.ArgumentParser(description="Deterministic surprisal digest for attobot subconscious.")
    p.add_argument("--primary", default="agent")
    p.add_argument("--state", default="subconscious/.surprisal_state.json")
    p.add_argument("--base-threshold", type=float, default=1.0)
    p.add_argument("--base-cooldown", type=int, default=450)
    p.add_argument("--max-cooldown", type=int, default=3600)
    p.add_argument("--max-digest-chars", type=int, default=4000)
    args = p.parse_args()
    digest = compute_digest(
        primary_dir=args.primary,
        state_path=args.state,
        base_threshold=args.base_threshold,
        base_cooldown_s=args.base_cooldown,
        max_cooldown_s=args.max_cooldown,
        max_digest_chars=args.max_digest_chars,
    )
    if digest:
        sys.stdout.write(digest + "\n")


if __name__ == "__main__":
    main()
