"""Stash a line range of the primary's messages.jsonl into a blob, replacing it with a one-line
summary pointer. Used to heal context rot — toxic/repetitive stretches get collapsed out of the
active context without losing the data."""
import json
import pathlib
import time

NAME = "PRUNE"
DESCRIPTION = (
    "Collapse a 1-indexed line range [start, end] of the primary's messages.jsonl into a single "
    "stashed pointer with a sanitized summary. The original lines are archived to a blob; the primary "
    "can READ_FILE the blob to recover them. Use this to heal context rot — repetitive, stale, or "
    "toxic stretches bloating active context. Do NOT use PRUNE to break an active tool loop "
    "(erasing history makes the primary repeat the command); use NUDGE(materiality='loop_break') instead."
)
PARAMETERS = {
    "type": "object",
    "properties": {
        "start": {"type": "integer", "description": "1-indexed start line (inclusive)"},
        "end": {"type": "integer", "description": "1-indexed end line (inclusive)"},
        "reason": {"type": "string", "description": "short reason why this stretch is being pruned"},
    },
    "required": ["start", "end", "reason"],
}


def _last_prune_ts(primary):
    ev_path = primary / "anneal" / "events.jsonl"
    if not ev_path.exists():
        return 0.0
    last_ts = 0.0
    try:
        for line in ev_path.read_text(errors="replace").splitlines()[-50:]:
            try:
                ev = json.loads(line)
            except Exception:
                continue
            if isinstance(ev, dict) and ev.get("kind") == "prune":
                last_ts = max(last_ts, float(ev.get("ts") or 0.0))
    except Exception:
        return 0.0
    return last_ts


def run(args):
    import agent
    start, end = int(args["start"]), int(args["end"])
    reason = (args.get("reason") or "").strip()
    if start < 1 or end < start:
        return "error: start must be >= 1 and end >= start"
    if not reason:
        return "error: reason is required"
    primary = pathlib.Path(agent.CFG.get("primary_dir", pathlib.Path(agent.AGENT_DIR).resolve().parent / "agent"))
    tdir = primary / "triggers"
    name = "subconscious-stash"
    trigger_path = tdir / f"{name}.json"
    if trigger_path.exists():
        return (
            "error: a PRUNE trigger is already pending for the primary; do not thrash PRUNE — "
            "if the primary is stuck in a tool loop, call NUDGE(materiality='loop_break') instead"
        )
    cooldown = int(agent.CFG.get("prune_cooldown_s", 300))
    if cooldown > 0:
        last_ts = _last_prune_ts(primary)
        remaining = int(cooldown - (time.time() - last_ts))
        if last_ts > 0 and remaining > 0:
            return (
                f"error: PRUNE cooldown active ({remaining}s remaining since last prune); "
                "do not repeatedly prune a looping primary — if the primary is stuck in a loop, "
                "call NUDGE(materiality='loop_break') instead"
            )
    spec = {"message": f"STASH_MESSAGE: {start} {end}", "next": 0}
    tdir.mkdir(parents=True, exist_ok=True)
    trigger_path.write_text(json.dumps(spec))
    agent._log_anneal_event("prune", {"start": start, "end": end, "reason": reason[:500]}, agent_dir=primary)
    return f"created {trigger_path} — will stash lines {start}-{end} on next tick ({reason})"
