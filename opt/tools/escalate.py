"""Escalate: rare, rate-limited operator alert mirrored to Telegram."""
import json
import pathlib
import time

NAME = "ESCALATE"
DESCRIPTION = (
    "Fire a rare, rate-limited `escalate-<name>` trigger into the primary's stream AND mirror it "
    "to the operator's Telegram. Reserved for high-severity, unacknowledged, or irreversible-risk issues."
)
PARAMETERS = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "description": "trigger filename (escalate- prefix added automatically)"},
        "message": {"type": "string", "description": "high-severity alert for the operator and primary"},
        "evidence": {"type": "string", "description": "verified command, file, or line supporting this alert"},
    },
    "required": ["name", "message", "evidence"],
}


def _last_escalate_ts(primary):
    events = primary / "anneal" / "events.jsonl"
    if not events.exists():
        return 0.0
    last = 0.0
    for line in events.read_text().splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get("kind") == "escalate":
            last = max(last, float(ev.get("ts") or 0.0))
    return last


def run(args):
    import agent
    name = (args.get("name") or "").strip()
    message = (args.get("message") or "").strip()
    evidence = (args.get("evidence") or "").strip()
    if not name or "/" in name or ".." in name:
        return "error: name must be non-empty and must not contain '/' or '..'"
    if not message:
        return "error: message is required"
    if not evidence:
        return "error: evidence is required"
    if not name.startswith("escalate-"):
        name = "escalate-" + name
    primary = pathlib.Path(agent.CFG.get("primary_dir", pathlib.Path(agent.AGENT_DIR).resolve().parent / "agent"))
    cooldown = float(agent.CFG.get("escalate_cooldown_s", 1800))
    now = time.time()
    elapsed = now - _last_escalate_ts(primary)
    if cooldown > 0 and elapsed < cooldown:
        return f"error: escalation rate-limited ({int(cooldown - elapsed)}s remaining)"
    tdir = primary / "triggers"
    tdir.mkdir(parents=True, exist_ok=True)
    spec = {"message": f"{message}\nEvidence: {evidence}", "next": 0}
    (tdir / f"{name}.json").write_text(json.dumps(spec))
    agent._log_anneal_event(
        "escalate",
        {"name": name, "evidence": evidence[:500]},
        agent_dir=primary,
    )
    return f"created {tdir / f'{name}.json'}"
