#!/usr/bin/env python3
"""Deterministic surprisal sensor and compact digest for the subconscious wake loop.

Reads deltas from primary's messages.jsonl, LIFE.md, and anneal/events.jsonl.
Prints nothing and exits 0 when quiet; outputs a compact structured digest when a
detected signal's wake element (opt/anneal.py) is in its act state.
"""
import argparse
import importlib.util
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
CHECKABLE_CLAIM_RE = re.compile(r"[\d$€£%]|https?://|/|\\")
READ_ONLY_TOOLS = frozenset({"READ_FILE", "SEARCH", "WEB_FETCH", "STASH", "STASH_MESSAGES", "OCR_IMAGE"})
INTERNAL_PATH_RE = re.compile(
    r"(?:^|/)(?:triggers|bg|stashes|anneal)/|(?:^|/)agent/(?:memory/|MEMORY\.md$)|(?:^|/)(?:LIFE\.md|messages\.jsonl|\.surprisal_state\.json)$"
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

    def add(name, detail):
        signals.append((name, detail))

    tool_errors = 0
    clip_count = 0
    consecutive_call = tuple(prev_tool_sig) if prev_tool_sig else None
    consecutive_run = int(prev_tool_run or 0)
    max_run = 0
    loop_call = ""
    outward_attachments = 0
    outward_replies = 0
    outward_claims = 0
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
                    if CHECKABLE_CLAIM_RE.search(text):
                        outward_claims += 1
                    else:
                        outward_replies += 1

    life_filtered = [
        ln for ln in life_lines
        if "[trigger subconscious-" not in ln and "[trigger heartbeat]" not in ln
    ]
    cmd_errors = sum(1 for ln in life_filtered if "[trigger cmd error]" in ln)
    llm_errors = sum(1 for ln in life_filtered if "[llm retry" in ln or "fatal llm error" in ln)
    stashes = sum(1 for ln in life_filtered if "[stash_messages]" in ln or "[emergency stash" in ln)

    total_errors = tool_errors + llm_errors
    if total_errors >= 2:
        add("repeated_tool_errors", f"{tool_errors} tool + {llm_errors} llm errors")
    if cmd_errors:
        add("trigger_cmd_error", f"{cmd_errors} trigger cmd failure(s)")
    has_tool_loop = max_run >= 3
    if has_tool_loop:
        add(
            "tool_loop",
            f"{loop_call} repeated {max_run}x consecutively — call NUDGE(materiality='loop_break') to break the loop; do NOT PRUNE while looping",
        )
    if stashes:
        add("context_stash", f"{stashes} auto/emergency stash event(s)")
    if clip_count >= 2:
        add("tool_output_clip", f"{clip_count} clipped tool outputs")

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
            add("memory_near_limit", f"MEMORY.md {mem_size}/{mem_limit} bytes")

    active_tool_loop = consecutive_run >= 3
    rot_byte_bar = min(40000, int(0.4 * context_limit)) if context_limit > 0 else 40000
    if not active_tool_loop and (msg_lines >= 40 or (rot_byte_bar > 0 and msg_bytes >= rot_byte_bar)):
        add(
            "context_rot",
            f"messages.jsonl has {msg_lines} lines ({msg_bytes} bytes); prune stale/repetitive spans with PRUNE",
        )

    if outward_attachments:
        add("outward_attachment", f"{outward_attachments} SEND_ATTACHMENT call(s)")
    if file_deliverables:
        add("file_deliverable", ", ".join(file_deliverables[:3]))
    if outward_claims:
        add("outward_reply", f"{outward_claims} outward reply(ies) with checkable claims")
    if outward_replies:
        add("outward_smalltalk", f"{outward_replies} outward reply(ies) with no checkable claim")
    if peer_mails:
        add("peer_mail", f"{peer_mails} inbound peer mail(s)")
    if high_stakes:
        add("high_stakes_action", ", ".join(high_stakes[:3]))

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
        add("stale_escalation", f"{len(pending_escalations)} pending escalate trigger(s)")
    else:
        esc_events = [e for e in events if e.get("kind") == "escalate"]
        if esc_events:
            esc_ts = float(esc_events[-1].get("ts") or 0)
            if now - esc_ts >= 600 and esc_ts > now - 7200 and new_tg_reply_ts < esc_ts:
                add("stale_escalation", f"unacknowledged escalation '{esc_events[-1].get('name', '?')}'")

    return (
        signals,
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


ACTION_KINDS = ("nudge", "prune", "escalate", "proposal")
ERROR_SIGNALS = ("repeated_tool_errors", "trigger_cmd_error", "stale_escalation")
UNBOUNDED_SIGNALS = ("high_stakes_action",)
# Credit assignment: an action settles only the signals it answers; escalate and proposal answer any.
# A stake-tagged NUDGE answers any outward or high-stakes signal: the tag names the stake, not the signal.
_STAKES = ("outward_reply", "outward_attachment", "outward_smalltalk", "file_deliverable", "peer_mail", "high_stakes_action")
ANSWERS = {
    "prune": ("context_rot", "context_stash", "tool_output_clip", "memory_near_limit"),
    "loop_break": ("tool_loop", "repeated_tool_errors", "trigger_cmd_error"),
    **{m: _STAKES for m in ("external_output", "security", "irreversible", "money_runway")},
}


def _answers(e, sig):
    kind = e.get("kind")
    if kind in ("escalate", "proposal"):
        return True
    return sig in ANSWERS.get("prune" if kind == "prune" else e.get("materiality"), ())
# Author priors enter like owner orders (starting inertia, overturned by evidence): every detector is
# authored as worth a wake, except a reply with no checkable claim, which is authored as not worth one.
REST_AUTHORED = ("outward_smalltalk",)
# Outward acts settle on the owner's next word (corrected vs accepted), never on silence.
OWNER_ANCHORED = ("outward_reply", "outward_smalltalk", "outward_attachment")


def _load_law():
    here = pathlib.Path(__file__).resolve().parent
    for cand in (here.parent / "anneal.py", here.parent / "opt" / "anneal.py", pathlib.Path.cwd() / "opt" / "anneal.py"):
        if cand.exists():
            spec = importlib.util.spec_from_file_location("_attobot_anneal_law", cand)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise ImportError("opt/anneal.py not found")


def _finished(raw_lines):
    """(the primary finished a turn in this slice, the slice ends mid-turn), over the unfiltered slice: its reply to a nudge counts."""
    ends = []
    for line in raw_lines:
        try:
            m = json.loads(line)
        except ValueError:
            continue
        if isinstance(m, dict) and m.get("role") in ("assistant", "tool"):
            ends.append(m.get("role") == "assistant" and not m.get("tool_calls"))
    return any(ends), bool(ends) and not ends[-1]


def _assistant_count(rows):
    return sum(1 for m in rows if isinstance(m, dict) and m.get("role") == "assistant")


def _watcher_state(subc_dir):
    """(assistant turns so far, idle?) for the watcher's own transcript."""
    path = subc_dir / "messages.jsonl"
    rows = []
    if path.exists():
        for line in path.read_text(errors="replace").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    last = rows[-1] if rows else {}
    idle = not rows or (last.get("role") == "assistant" and not last.get("tool_calls"))
    return _assistant_count(rows), idle


def _settle(law, ledger, key, op, present, errors_now, active, grew, events, turns_now, primary_turns_now, verdict=None, flying=(), stashed=None, stuck=False):
    sig = key.split(":", 1)[1]
    anchored, pressure = sig in OWNER_ANCHORED, sig in ANSWERS["prune"]

    def pending():  # unscored: the governed work keeps accruing until the outcome is in
        op["primary_turns"] = int(op.get("primary_turns", 0)) + primary_turns_now

    if op["arm"] == "act":
        acts = [e for e in events if e.get("kind") in ACTION_KINDS and _answers(e, sig) and float(e.get("ts") or 0) >= float(op.get("ts", 0))]
        op["acted"] = sorted(set(op.get("acted", ())) | {e.get("name") or ("subconscious-stash" if e.get("kind") == "prune" else "") for e in acts})
        if not op["acted"]:  # remembered: the act's event may leave the event window before its outcome is in
            return law.settle(ledger, key, 0.0)
        flown = bool(set(op["acted"]) & set(flying))
        if (verdict is None) if anchored else (flown or not grew):
            return pending()  # the owner's verdict is the outcome; else an act still on its way, or a primary that has not moved, is no evidence
        spent = max(0, turns_now - int(op.get("watcher_turns", 0)))
        governed = int(op.get("primary_turns", 0)) + primary_turns_now
        cost = spent / float(spent + governed) if spent + governed else 0.0
        if pressure:  # condensing removes its own signature: it pays only by relief that lasts with nothing looked up again
            mine = {h for h, t in (stashed or {}).items() if t >= float(op.get("ts", 0))}
            looked = any(e.get("kind") == "blob_lookup" and e.get("hash") in mine for e in events)
            if looked or (sig in present and not op.get("relieved")):
                return law.settle(ledger, key, 0.0)
            if sig not in present:
                op["relieved"] = True
                return pending()
            return law.settle(ledger, key, 1.0 - cost / 2.0)
        paid = verdict == "confirmed" if anchored else sig not in present or (op.get("stuck") and active)  # gone, or the stuck primary it answered moved on
        return law.settle(ledger, key, 1.0 - cost / 2.0 if paid else 0.0)  # v = (1 + d)/2: a resolved deviation beats a reverse left at 0 by d = 1 - cost
    if anchored:
        return None if verdict is None else law.settle(ledger, key, 1.0 if verdict == "confirmed" else 0.0)
    if errors_now or (sig in present and (pressure or stuck or not active)):  # pressure is the cost itself; else stuck: the slice ends mid-turn, or the primary never finished a turn
        return law.settle(ledger, key, 0.0)
    return law.settle(ledger, key, 1.0) if active else None  # moved on: its own detector re-firing on new work is no outcome


def compute_digest(
    primary_dir="agent",
    state_path="subconscious/.surprisal_state.json",
    max_digest_chars=4000,
    now=None,
):
    """Detect signatures in the primary's new slice, settle last check's occasions, run each signal's current state."""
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
    watcher_turns, watcher_idle = _watcher_state(state_file.parent)

    def save_state(new_state):
        state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(new_state))
        tmp.replace(state_file)

    if not watcher_idle:
        save_state(state)
        return ""

    prev_user_sys = bool(state.get("last_user_sys", False))
    prev_had_tool = bool(state.get("had_tool_since_user", False))
    new_user_sys, new_had_tool = _tail_turn_state(raw_msg_lines, prev_user_sys, prev_had_tool)
    kept_msgs = _filter_messages(raw_msg_lines, start_line)
    current_msg_lines = start_line + len(raw_msg_lines) - 1
    signals, last_tool_sig, last_tool_run, last_tg_reply_ts = _compute_signals(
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
    grew = (new_msg_off, new_msg_hash) != (state.get("msg_offset", 0), state.get("msg_prefix_hash"))
    state.update({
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
    })

    law = _load_law()
    present = {name for name, _ in signals}
    rows = [m for _, m in kept_msgs]
    primary_turns = _assistant_count(rows)
    errors_now = bool(present & set(ERROR_SIGNALS))
    verdict = law.owner_verdict(rows)
    flying = law.in_flight(primary)
    blobs = primary / "blobs"  # stashes still marked in the transcript, by when they were made
    marked = set(re.findall(r"lines stashed to \[stash ([0-9a-f]+)\]", msg_path.read_text(errors="replace"))) if msg_path.exists() else set()
    stashed = {h: (blobs / h).stat().st_mtime for h in marked if (blobs / h).is_file()}
    settled, woke = [], []
    finished, stuck = _finished(raw_msg_lines)
    ctx = {"ts": now, "watcher_turns": watcher_turns, "primary_turns": primary_turns, "stuck": stuck}
    with law.ledger(primary) as ledger:
        for key in [k for k, el in ledger.items() if k.startswith("wake:") and el.get("open")]:
            res = _settle(law, ledger, key, ledger[key]["open"], present, errors_now, finished, grew, events, watcher_turns, primary_turns, verdict, flying, stashed, stuck=stuck)
            if res is not None:
                settled.append((key, res))
            elif key[5:] in OWNER_ANCHORED and key[5:] in present:
                ledger[key].pop("open")  # a new outward act before the owner spoke: the old one carries no evidence
        for name, detail in signals:
            key = f"wake:{name}"
            if (ledger.get(key) or {}).get("open"):
                continue
            if law.choose(ledger, key, state="rest" if name in REST_AUTHORED else "act", bounded=name not in UNBOUNDED_SIGNALS, ctx=ctx) == "act":
                woke.append((name, detail, (ledger[key]["I"], ledger[key]["x"])))
    for key, res in settled:
        _log(state_file.parent, "wake_settled", {"element": key, "arm": res["arm"], "v": res["v"]})
    save_state(state)
    if not woke:
        return ""

    budget = 1 + primary_turns
    out = [
        f"[surprisal digest] budget={budget} signals={', '.join(n for n, _, _ in woke)}",
        f"Transcript: {current_msg_lines} lines ({new_msg_off} bytes)",
        "Signals (inertia = challenges waking has survived, heat = log2 evidence that doing nothing beats it):",
    ]
    for name, detail, (i, x) in woke:
        out.append(f"- {name} (inertia={i:.0f} heat={x:+.2f}): {detail}")
    if kept_msgs:
        out.append(f"Delta ({len(kept_msgs)} non-idle msgs, lines {kept_msgs[0][0]}-{kept_msgs[-1][0]}):")
        for ln, m in kept_msgs[-20:]:
            out.append("  " + _summarize_msg(ln, m))
        if len(kept_msgs) > 20:
            out.append(f"  ... ({len(kept_msgs) - 20} earlier non-idle messages omitted)")
    if any(n in _STAKES for n, _, _ in woke):
        root = sorted(f.name for f in primary.resolve().parent.iterdir() if f.is_file() and not f.name.startswith("."))
        if root:
            out.append("Workspace root files (an outward act must follow any rules they state): " + ", ".join(root[:8]))
    kind_counts = {}
    for e in events:
        k = e.get("kind", "other")
        kind_counts[k] = kind_counts.get(k, 0) + 1
    out.append("Recent anneal events: " + (", ".join(f"{k}={v}" for k, v in sorted(kind_counts.items())) or "none"))
    digest = "\n".join(out)
    if len(digest) > max_digest_chars:
        digest = digest[: max_digest_chars - 24] + "\n... [digest truncated]"
    return digest


def _log(subc_dir, kind, data):
    path = subc_dir / "ledger_events.jsonl"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write(json.dumps({"ts": time.time(), "kind": kind, **data}) + "\n")
    except OSError:
        pass


def main():
    p = argparse.ArgumentParser(description="Deterministic surprisal digest for attobot subconscious.")
    p.add_argument("--primary", default="agent")
    p.add_argument("--state", default="subconscious/.surprisal_state.json")
    p.add_argument("--max-digest-chars", type=int, default=4000)
    # Accepted for older triggers; wake pacing is learned by the ledger, not set by thresholds or cooldowns.
    for legacy in ("--base-threshold", "--base-cooldown", "--max-cooldown"):
        p.add_argument(legacy, type=float, default=None, help=argparse.SUPPRESS)
    args = p.parse_args()
    digest = compute_digest(primary_dir=args.primary, state_path=args.state, max_digest_chars=args.max_digest_chars)
    if digest:
        sys.stdout.write(digest + "\n")


if __name__ == "__main__":
    main()
