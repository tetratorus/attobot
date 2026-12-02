"""Propose: drop a structured Guidance or Harness annealing proposal into the drop-box."""
import hashlib
import json
import os
import pathlib
import time

NAME = "PROPOSE"
OPS_BY_LOCUS = {
    "guidance": ("add", "refine", "coarsen", "merge", "split", "delete"),
    "harness": ("tool_shim", "trigger_tune", "harness_patch"),
}
VALID_REGIMES = ("D", "F", "P", "E")
DESCRIPTION = (
    "Drop a structured behavioural annealing proposal into agent/anneal/proposals/<id>.json for "
    "either Guidance or Harness changes. Never mutates the primary's memory or harness directly."
)
PARAMETERS = {
    "type": "object",
    "properties": {
        "locus": {"type": "string", "enum": list(OPS_BY_LOCUS), "description": "target layer: guidance or harness"},
        "op": {
            "type": "string",
            "enum": [op for ops in OPS_BY_LOCUS.values() for op in ops],
            "description": "guidance: add|refine|coarsen|merge|split|delete; harness: tool_shim|trigger_tune|harness_patch",
        },
        "target": {"type": "string", "description": "target file, unit id, tool, or trigger"},
        "diff": {"type": "string", "description": "proposed change or patch"},
        "rationale": {"type": "string", "description": "evidence-backed rationale for the proposal"},
        "regime": {"type": "string", "enum": list(VALID_REGIMES), "description": "verification regime: D, F, P, or E"},
    },
    "required": ["locus", "op", "target", "diff", "rationale", "regime"],
}


def run(args):
    import agent
    locus = (args.get("locus") or "").strip()
    op = (args.get("op") or "").strip()
    target = (args.get("target") or "").strip()
    diff = (args.get("diff") or "").strip()
    rationale = (args.get("rationale") or "").strip()
    regime = (args.get("regime") or "").strip()
    if locus not in OPS_BY_LOCUS:
        return f"error: locus must be one of {', '.join(OPS_BY_LOCUS)}"
    if op not in OPS_BY_LOCUS[locus]:
        return f"error: op '{op}' invalid for locus '{locus}' (expected {', '.join(OPS_BY_LOCUS[locus])})"
    if regime not in VALID_REGIMES:
        return f"error: regime must be one of {', '.join(VALID_REGIMES)}"
    for field_name, val in (("target", target), ("diff", diff), ("rationale", rationale)):
        if not val:
            return f"error: {field_name} is required"

    now = time.time()
    digest = hashlib.sha256(f"{now}:{locus}:{op}:{target}:{diff}:{os.urandom(4).hex()}".encode()).hexdigest()[:8]
    prop_id = f"{int(now)}-{digest}"
    primary = pathlib.Path(agent.CFG.get("primary_dir", pathlib.Path(agent.AGENT_DIR).resolve().parent / "agent"))
    pdir = primary / "anneal" / "proposals"
    pdir.mkdir(parents=True, exist_ok=True)
    payload = {
        "id": prop_id,
        "ts": now,
        "locus": locus,
        "op": op,
        "target": target,
        "diff": diff,
        "rationale": rationale,
        "regime": regime,
        "status": "pending",
    }
    dest = pdir / f"{prop_id}.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(dest)
    agent._log_anneal_event(
        "proposal",
        {"id": prop_id, "locus": locus, "op": op, "target": target, "regime": regime},
        agent_dir=primary,
    )
    return f"created {dest}"
