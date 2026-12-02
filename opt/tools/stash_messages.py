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
    law = agent._load_module("_attobot_anneal_law", pathlib.Path(agent.__file__).resolve().parent / "opt" / "anneal.py")
    if "prune" in law.in_flight(primary):  # line numbers are only valid against the file the pending stash will rewrite
        return (
            "error: a PRUNE trigger is already pending for the primary; do not thrash PRUNE — "
            "if the primary is stuck in a tool loop, call NUDGE(materiality='loop_break') instead"
        )
    spec = {"message": f"STASH_MESSAGE: {start} {end}", "next": 0}
    tdir.mkdir(parents=True, exist_ok=True)
    trigger_path.write_text(json.dumps(spec))
    agent._log_anneal_event("prune", {"start": start, "end": end, "reason": reason[:500]}, agent_dir=primary)
    return f"created {trigger_path} — will stash lines {start}-{end} on next tick ({reason})"
