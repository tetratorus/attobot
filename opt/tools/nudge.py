"""Nudge: fire a private one-off correction into the primary's stream."""
import json
import pathlib

NAME = "NUDGE"
VALID_MATERIALITY = ("external_output", "security", "money_runway", "irreversible", "loop_break")
DESCRIPTION = (
    "Fire a private one-off `[trigger subconscious-<name>]` correction into the primary's stream "
    "next tick (never mirrored to operator Telegram). Requires verified evidence and a materiality tag."
)
PARAMETERS = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "description": "trigger filename (subconscious- prefix added automatically)"},
        "message": {"type": "string", "description": "concise correction fired into the primary's stream"},
        "evidence": {"type": "string", "description": "verified command, file, or line supporting this nudge"},
        "materiality": {
            "type": "string",
            "enum": list(VALID_MATERIALITY),
            "description": "why this matters outside internal hygiene",
        },
    },
    "required": ["name", "message", "evidence", "materiality"],
}


def run(args):
    import agent
    name = (args.get("name") or "").strip()
    message = (args.get("message") or "").strip()
    evidence = (args.get("evidence") or "").strip()
    materiality = (args.get("materiality") or "").strip()
    if not name or "/" in name or ".." in name:
        return "error: name must be non-empty and must not contain '/' or '..'"
    if name.startswith("escalate-"):
        return "error: use ESCALATE for operator alerts; NUDGE is private to the primary"
    if not message:
        return "error: message is required"
    if not evidence:
        return "error: evidence is required (cite a verified command, file, or line)"
    if materiality not in VALID_MATERIALITY:
        return f"error: materiality must be one of {', '.join(VALID_MATERIALITY)}"
    if not name.startswith("subconscious-"):
        name = "subconscious-" + name
    primary = pathlib.Path(agent.CFG.get("primary_dir", pathlib.Path(agent.AGENT_DIR).resolve().parent / "agent"))
    tdir = primary / "triggers"
    tdir.mkdir(parents=True, exist_ok=True)
    spec = {"message": f"[{materiality}] {message}\nEvidence: {evidence}", "next": 0}
    (tdir / f"{name}.json").write_text(json.dumps(spec))
    try:
        primary_lines = len((primary / "messages.jsonl").read_text().splitlines())
    except OSError:
        primary_lines = 0
    agent._log_anneal_event(
        "nudge",
        {"name": name, "materiality": materiality, "evidence": evidence[:500], "primary_lines": primary_lines},
        agent_dir=primary,
    )
    return f"created {tdir / f'{name}.json'}"
