"""Escalate: operator alert mirrored to Telegram; each kind is an `escalate:<kind>` element settled by the owner."""
import json
import pathlib
import re
import time

NAME = "ESCALATE"
DESCRIPTION = (
    "Fire an `escalate-<name>` trigger into the primary's stream AND mirror it to the operator's Telegram. Kinds the "
    "owner answers keep firing; ignored or rejected kinds are held. For high-severity or irreversible-risk issues only."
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


def _messages(primary):
    path, rows = primary / "messages.jsonl", []
    for line in path.read_text(errors="replace").splitlines() if path.exists() else []:
        try:
            rows.append(json.loads(line))
        except ValueError:
            rows.append({})
    return rows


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
    if (primary / "triggers" / f"{name}.json").exists():
        return f"pending: '{name}' has not been delivered yet; wait for it or use another name"
    law = agent._load_module("_attobot_anneal_law", pathlib.Path(agent.__file__).resolve().parent / "opt" / "anneal.py")
    key = "escalate:" + (re.sub(r"[-_\d]+$", "", name[len("escalate-"):].lower()) or "alert")
    with law.ledger(primary) as ledger:
        rows = _messages(primary)
        if op := (ledger.get(key) or {}).get("open"):
            verdict = law.owner_verdict(rows[int(op.get("lines", 0)):])
            if op["arm"] == "act" or verdict == "corrected":
                law.settle(ledger, key, 1.0 if verdict == "confirmed" else 0.0)
            else:
                ledger[key].pop("open")  # nobody was asked to answer a held alert: only a correction is evidence
        arm = law.choose(ledger, key, ctx={"ts": time.time(), "lines": len(rows)}, censored=True)
    if arm == "rest":
        agent._log_anneal_event("escalate_held", {"name": name, "evidence": evidence[:500]}, agent_dir=primary)
        return f"held: the owner has not been answering '{key[9:]}' escalations; NUDGE the primary or wait for the owner to speak"
    tdir = primary / "triggers"
    tdir.mkdir(parents=True, exist_ok=True)
    spec = {"message": f"{message}\nEvidence: {evidence}", "next": 0}
    (tdir / f"{name}.json").write_text(json.dumps(spec))
    agent._log_anneal_event("escalate", {"name": name, "evidence": evidence[:500]}, agent_dir=primary)
    return f"created {tdir / f'{name}.json'}"
