#!/usr/bin/env python3
"""One annealing law for every adaptive element of attobot (files/memory-annealing/unified-annealing.md).

Every element (wake, escalation, guidance unit, edit, fence) is a current state, `act` or its standing
reverse `rest` (doing nothing, or the coarser form), with inertia I (bits of evidence it has survived) and
heat x >= 0 (log2 evidence since it last led that the reverse beats it), kept in agent/anneal/ledger.json.
choose runs the current state (a fence always acts; a censored rest probes its reverse); settle scores it.
Past bits + log2(1 + I) the reverse takes over holding only the x bits that carried it in (the dead
state's I is dropped); heat that would drop below 0 is survived evidence and moves into I. A trial (an edit) ends at its
first survived challenge, so its heat floors at -bits instead: Wald's SPRT. MEMORY.md renders live units' text only.
"""
import contextlib, fcntl, hashlib, json, math, pathlib, re, sys, time

REGIME_BITS = {"D": 0, "P": 3, "F": 8, "E": 8}
FREE_BITS = 1
OWNER_START_INERTIA, HIGH_INERTIA_BAR = 8.0, 4.0
KAPPA_PER_100_TOK, KAPPA_CAP = 0.02, 0.05

_STOP = frozenset({"the", "and", "for", "that", "this", "with", "from", "into", "when", "only", "are", "use"})
_NEG = frozenset({"never", "don't", "dont", "avoid", "stop", "forbid", "disable", "no", "prohibit"})
_POS = frozenset({"always", "must", "prefer", "enable", "require", "keep"})
_SELF_KINDS = frozenset({"harness_promotion", "owner_pushback", "anneal_pass"})
# Negation-only: an affirmative ("that's right", "it's correct", "you got it", "should be fine") is acceptance,
# not correction. Lumping them in made every "that's right" settle the act arm as corrected, so the anchor
# taught the law the opposite of what the owner said.
OWNER_CORRECTION_RE = re.compile(  # wrongness is asserted or negated correctness, never mere mention of it
    r"^\W*(?:no|nope|nah)\b(?![\s,!.]+(?:problem|worries|rush|need|doubt|issue|prob|mistake))"
    r"|(?<!nothing )(?<!anything )(?<!not )\b(?:wrong|incorrect|inaccurate|mistaken|typo|redo|undo|revert|retract|not now)\b"
    r"|(?<!no )(?<!not a )(?<!no )(?<!without )(?<!any )\bmistakes?\b|(?<!don't )(?<!dont )(?<!never )\bstop\b"
    r"|\b(?:not|isn't|wasn't|aren't)\s+(?:quite\s+|exactly\s+|really\s+)?(?:right|true|correct|accurate|what i)"
    r"|(?:n't|\bnot|\bnever|\bfailed to|\bforgot to)(?!(?:\s+\w+)?\s+(?:(?:have|has|had|got)\s+to|need(?:s|ed)?)\b)(?:\s+\w+){0,2}\s+fix(?:ed|es|ing)?\b"
    r"|\b(?:you (?:said|wrote)|should (?:have been|say|read)|i (?:said|meant|asked for))\b|\bnot\s+[$€£]?\d"
    r"|\bshould\s+(?:be|say)\s+[$€£]?\d",
    re.IGNORECASE)

def owner_verdict(messages):
    """External anchor: the owner's first message corrects/rejects the outward act before it, or accepts it."""
    for m in messages:
        body = re.sub(r"^<system-message>|</system-message>$", "", str(m.get("content") or "")) if isinstance(m, dict) and m.get("role") == "user" else ""
        if body.startswith("[telegram "):
            text = OWNER_PRAISED_FIX_RE.sub(r"\1", body.split("]", 1)[-1].replace("\u2019", "'"))
            return "corrected" if OWNER_CORRECTION_RE.search(text) else "confirmed"
    return None
OWNER_PRAISED_FIX_RE = re.compile(r"\b(fix(?:ed|ing))\s+(?:(?:the|those|these|that|this|my|your|our|all|both|each|every|a|some)\s+)?(?:(?:\d+|two|three|four|five|few|several|many)\s+)?(?:mistake|typo|error)s?\b", re.IGNORECASE)  # a repaired mistake is mentioned, not asserted: only the noun leaves, a negated repair still corrects

def in_flight(primary):
    """Trigger names of acts still on their way to the primary (trigger file, queue, or a stash directive not yet landed)."""
    primary, names = pathlib.Path(primary), []
    names += [t.stem for t in (primary / "triggers").glob("*.json")]
    for q in (primary / "trigger-queue").glob("*.json"):
        try:
            names += re.findall(r"\[trigger ([^\]\s]+)\]", json.loads(q.read_text()).get("content") or "")
        except (OSError, ValueError, AttributeError):
            continue
    try:
        rows = [ln for ln in (primary / "messages.jsonl").read_text(errors="replace").splitlines() if "STASH_MESSAGE:" in ln]
    except OSError:
        rows = []
    for ln in rows:  # a delivered directive, never a quote of one in a reply or tool output
        try:
            m = json.loads(ln)
            hit = m.get("role") == "user" and re.match(r"(?:<system-message>)?\s*\[trigger ([^\]\s]+)\]\s*STASH_MESSAGE:", str(m.get("content") or ""))
        except (ValueError, AttributeError):
            continue
        names += [hit.group(1)] if hit else []
    return {n for n in names if n.startswith(("subconscious-", "escalate-"))}

def _read_json(path, default):
    try:
        data = json.loads(path.read_text())
        return data if (default is None or isinstance(data, type(default))) else default
    except (OSError, ValueError):
        return default

def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    tmp.replace(path)

def load_ledger(path):
    data = _read_json(pathlib.Path(path), {})
    for el in data.values():  # an older two-armed element keeps its current arm's wins as inertia
        if isinstance(el, dict) and "state" not in el and isinstance(el.get("act"), dict):
            s = el.pop("ship", None) or "act"
            arms = {a: el.pop(a, None) or {} for a in ("act", "rest")}
            el.update(state=s, I=float(arms[s].get("w", 0.0)), x=0.0)
    return data

@contextlib.contextmanager
def ledger(agent_dir):
    d = pathlib.Path(agent_dir) / "anneal"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / ".lock", "a") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        data = load_ledger(d / "ledger.json")
        yield data
        _write_json(d / "ledger.json", data)

# ---------- the law ----------

def element(ledger, key, I=OWNER_START_INERTIA, state="act", **fields):
    el = ledger.get(key)
    if not isinstance(el, dict) or "state" not in el:
        el = ledger[key] = {"state": state, "I": float(I), "x": 0.0, **fields}
    return el

def inertia(el):
    return float(el.get("I", 0.0))

def choose(ledger, key, I=OWNER_START_INERTIA, state="act", bounded=True, ctx=None, censored=False):
    """Run the current state. A fence (unbounded downside) always acts: its reverse is never tried live.
    A censored rest (its reverse is observable only when run) runs the reverse once per 2^bits (1 + I) occasions."""
    el = element(ledger, key, I, state)
    arm = el["state"] if bounded else "act"
    if censored and arm == "rest":
        el["n"] = int(el.get("n", 0)) + 1
        if el["n"] >= 2.0 ** float(el.get("bits", FREE_BITS)) * (1.0 + el["I"]):
            arm, el["n"] = "act", 0
    el["open"] = {"arm": arm, **(ctx or {})}
    return arm

def settle(ledger, key, v, arm=None, bits=None, trial=False):
    """Score the arm that ran (default: the open occasion) at value v in [0, 1], its reverse at 1 - v.
    A trial (an edit) ends at its first survived challenge, so its heat floors at -bits (Wald) instead of 0 (Page)."""
    el = ledger.get(key) or {}
    op = el.pop("open", None) if arm is None else {"arm": arm}
    if not op or "state" not in el:
        return None
    v = max(0.0, min(1.0, float(v)))
    z = 1.0 - 2.0 * v if op["arm"] == el["state"] else 2.0 * v - 1.0
    bits, j = float(el.get("bits", FREE_BITS) if bits is None else bits), int(el.get("j", 0))
    el["x"] = float(el.get("x", 0.0)) + math.log2(1.0 + z / 2.0)
    turn = ("switch" if el["x"] > bits + math.log2((j + 1) * (j + 2) / 2.0 * (1.0 + el["I"]))
            else "survive" if el["x"] < (-bits if trial else 0.0) else None)
    if turn == "switch":
        el.update(state="rest" if el["state"] == "act" else "act", I=el["x"], x=0.0, n=0)
    elif turn:
        el["I"], el["x"] = el["I"] - el["x"], 0.0
    return {**op, "v": round(v, 3), "turn": turn}

def save_ledger(path, data):
    with ledger(pathlib.Path(path).parent.parent) as cur:  # an older digest owns only its wake: elements
        cur.update({k: v for k, v in data.items() if k.startswith("wake:")})

def ledger_choose(ledger, key, prior=(OWNER_START_INERTIA, 0.0), bounded=True, rng=None, ctx=None):
    """For digests copied before the one-element engine: the larger side of the (w, l) prior names state and inertia."""
    return choose(ledger, key, max(prior), "act" if prior[0] >= prior[1] else "rest", bounded, ctx)

def ledger_mean(ledger, key, arm="act"):
    return float((ledger.get(key) or {}).get("state", "act") == arm)

ledger_settle = settle

# ---------- guidance elements ----------

def _archive_blob(agent_dir, content):
    h = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
    dest = pathlib.Path(agent_dir) / "blobs" / h
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(content)
        tmp.replace(dest)
    return h

def _words(s):
    return set(re.findall(r"[a-z0-9_']+", (s or "").lower()))

def _jaccard(a, b):
    sa, sb = ({w for w in _words(x) if len(w) >= 3 and w not in _STOP} for x in (a, b))
    return len(sa & sb) / len(sa | sb) if sa and sb else 0.0

def _norm_text(s):
    return " ".join((s or "").split()).rstrip(".!?")

def _is_clash(a, b, same_target=False):
    if _norm_text(a) == _norm_text(b):
        return False
    pol = lambda s: -1 if ("do not" in (s or "").lower() or _words(s) & _NEG) else (1 if _words(s) & _POS else 0)
    pa, pb = pol(a), pol(b)
    return bool((pa and pb and pa != pb and (same_target or _jaccard(a, b) >= 0.2)) or (same_target and _jaccard(a, b) < 0.7))

def _coarsen_text(text, max_chars=84):
    clean = " ".join((text or "").split())
    if len(clean) <= max_chars:
        for sep in (". ", "; ", " — ", " - "):
            if sep in clean and len(clean.split(sep, 1)[0]) >= 16:
                return clean.split(sep, 1)[0].rstrip(".;, ")
        return clean
    head = clean[: max_chars - 1].rsplit(" ", 1)[0]
    return (head or clean[: max_chars - 1]).rstrip(".;, ") + "…"

def _norm_z(z, delta_chars):
    kappa = max(-KAPPA_CAP, min(KAPPA_CAP, KAPPA_PER_100_TOK * (delta_chars / 400.0)))
    return max(-0.99, min(0.99, (float(z) - kappa) / (1.0 + abs(kappa))))

def attention_weight(unit):
    return 1.0 + max(0.0, float(unit.get("surprisal", 0.0)))

def pace_layer(unit):
    return math.log2(1.0 + max(0.0, inertia(unit)))

def _slug(text):
    return re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")[:32] or hashlib.sha256((text or "").encode()).hexdigest()[:8]

def _live(L):
    return [u for k, u in L.items() if k.startswith("unit:") and u.get("granularity") != "evicted"]

def _unit(L, uid):
    u = L.get(f"unit:{uid}") if uid else None
    return u if u and u.get("granularity") != "evicted" else None

def _make_unit(L, uid, text, scope="global", inertia=0.0, granularity="fine", archive_ref=None, owner_order=False, deviation_key=None, now=None):
    ts = time.time() if now is None else float(now)
    u = L[f"unit:{uid}"] = {"state": "act" if granularity == "fine" else "rest", "I": float(inertia), "x": 0.0, "id": uid, "text": text.strip(), "scope": scope or "global",
                            "granularity": granularity, "archive_ref": archive_ref, "owner_order": bool(owner_order),
                            "deviation_key": deviation_key, "surprisal": 0.0, "mnemonic_failures": 0, "created_at": ts, "updated_at": ts}
    return u

def _reverse(u):
    rev = _coarsen_text(u["text"]) if u.get("granularity") == "fine" else ""
    return "" if rev == u["text"].strip() else rev

def _set_text(agent_dir, u, text, granularity, ship, now=None):
    u["archive_ref"] = _archive_blob(agent_dir, u["text"])
    u["state"], u["x"] = ship, 0.0
    u.update(text=text.strip(), granularity=granularity, updated_at=time.time() if now is None else float(now))
    return u["archive_ref"]

def _evict_unit(agent_dir, u, now=None):
    if u.get("granularity") != "coarse" or not u.get("archive_ref"):
        u["archive_ref"] = _archive_blob(agent_dir, u["text"])
    u["state"], u["x"] = "rest", 0.0
    u.update(granularity="evicted", updated_at=time.time() if now is None else float(now))
    return u["archive_ref"]

def _apply_guidance_op(agent_dir, L, op, target, diff, scope="global", deviation_key=None, now=None):
    ts = time.time() if now is None else float(now)
    if op == "add":
        uid = target if target and target not in ("MEMORY.md", "new") else _slug(diff)
        if _unit(L, uid):
            uid = f"{uid}-{hashlib.sha256(diff.encode()).hexdigest()[:6]}"
        _make_unit(L, uid, diff, scope=scope or target or "global", deviation_key=deviation_key, now=ts)
    elif op in ("refine", "coarsen") and (u := _unit(L, target)):
        if op == "refine":
            _set_text(agent_dir, u, diff, "fine", "act", now=ts)
        else:
            _set_text(agent_dir, u, diff or _coarsen_text(u["text"]), "coarse", "rest", now=ts)
    elif op == "delete" and (u := _unit(L, target)):
        _evict_unit(agent_dir, u, now=ts)
    elif op == "merge":
        ids = [t.strip() for t in target.split(",") if f"unit:{t.strip()}" in L] or [u["id"] for u in _live(L) if u.get("scope") == target]
        if ids:
            blob = _archive_blob(agent_dir, "\n".join(L[f"unit:{i}"]["text"] for i in ids))
            max_i = max(inertia(L[f"unit:{i}"]) for i in ids)
            for uid in ids[1:]:
                _evict_unit(agent_dir, L[f"unit:{uid}"], now=ts)
            _make_unit(L, ids[0], diff, scope=L[f"unit:{ids[0]}"]["scope"], inertia=max_i, granularity="coarse", archive_ref=blob, now=ts)["reexpandable"] = False
    elif op == "split" and (parent := _unit(L, target)):
        half, pblob = round(inertia(parent) * 0.5, 2), _evict_unit(agent_dir, parent, now=ts)
        for idx, part in enumerate((p.strip() for p in re.split(r"\|\||\n+", diff) if p.strip()), 1):
            _make_unit(L, f"{target}__{idx}", part, scope=parent["scope"], inertia=half, archive_ref=pblob, now=ts)

def _edits(L):
    return [e for k, e in L.items() if k.startswith("edit:")]

def _restart_overlapping(L, landed):
    _keys = lambda e: ({t.strip() for t in (e.get("target") or "").split(",") if t.strip()} | {e.get("scope")}) - {None, "", "global"}
    lkeys = _keys(landed)
    for e in _edits(L):
        if e is landed or e.get("status") != "testing" or e.get("locus") != "guidance":
            continue
        ekeys = _keys(e)
        if not lkeys or not ekeys or (lkeys & ekeys):
            e.update(j=int(e.get("j", 0)) + 1, I=0.0, x=0.0)

def _accept(agent_dir, L, e, stats, ts):
    _apply_guidance_op(agent_dir, L, e["op"], e["target"], e["diff"], scope=e.get("scope", "global"), deviation_key=e.get("deviation_key"), now=ts)
    e["state"] = "act"
    e["status"] = "accepted"
    _restart_overlapping(L, e)
    stats["accepted"] += 1

def _ingest_proposals(anneal_dir, L, agent_dir, stats):
    pdir = anneal_dir / "proposals"
    if not pdir.is_dir():
        return []
    loaded = [(float(p.get("ts") or 0.0), f.name, f, p) for f in pdir.glob("*.json") if isinstance((p := _read_json(f, None)), dict)]
    consumed = []
    for _, _, pfile, prop in sorted(loaded, key=lambda x: (x[0], x[1])):
        locus, op, target, diff = prop.get("locus", ""), prop.get("op", ""), prop.get("target", ""), prop.get("diff", "")
        regime, ts = prop.get("regime", "F"), float(prop.get("ts") or time.time())
        dup = next((e for e in _edits(L) if e.get("status") in ("testing", "pending_review") and e.get("locus") == locus
                    and e.get("op") == op and e.get("target") == target and not _is_clash(e.get("diff", ""), diff)
                    and (_norm_text(e.get("diff", "")) == _norm_text(diff) or _jaccard(e.get("diff", ""), diff) >= 0.75)), None)
        if dup is not None:
            dup["support_count"] = int(dup.get("support_count", 1)) + 1
            dup["rationale"] = prop.get("rationale") or dup.get("rationale", "")
        else:
            eid = prop.get("id") or f"{int(ts)}-{_slug(target)}"
            e = element(L, f"edit:{eid}", I=0.0, state="rest", bits=REGIME_BITS.get(regime, 8), j=0, bounded=locus != "harness",
                        id=eid, ts=ts, registered_at=ts, locus=locus, op=op, target=target, diff=diff, rationale=prop.get("rationale", ""),
                        regime=regime, scope=prop.get("scope") or (target if target not in ("MEMORY.md", "new") else "global"),
                        deviation_key=prop.get("deviation_key"), status="testing" if locus == "guidance" else "pending_review",
                        support_count=1, seen_occasions=[])
            if locus == "guidance" and regime == "D" and prop.get("verified") is True:
                _accept(agent_dir, L, e, stats, ts)
        stats["proposals_ingested"] += 1
        consumed.append(pfile)
    return consumed

def _handle_owner_order(agent_dir, L, ev, stats, emitted):
    text, scope = (ev.get("text") or "").strip(), (ev.get("scope") or "global").strip()
    target, res, ts = (ev.get("target") or "").strip(), (ev.get("resolution") or "").strip(), float(ev.get("ts") or time.time())
    if not text and res != "back_off":
        return
    m = _unit(L, target)
    if m is None and not target:
        best = max(((u, _jaccard(u["text"], text)) for u in _live(L) if u.get("scope") == scope or scope == "global"),
                   key=lambda x: x[1], default=(None, 0.0))
        if best[0] is not None and (best[1] >= 0.25 or _is_clash(best[0]["text"], text)):
            m = best[0]
    boost = lambda k: m.update(I=m["I"] + k)
    def _close_pb(st):
        for e in _edits(L):
            if m and e.get("kind") == "owner_pushback" and e.get("unit_id") == m["id"]:
                e["status"] = st
    if m and res == "override":
        _set_text(agent_dir, m, text, "fine", "act", now=ts)
        boost(max(0.0, OWNER_START_INERTIA - inertia(m)))
        m.update(surprisal=0.0, owner_order=True)
        _close_pb("resolved_override")
    elif m and res == "back_off":
        boost(OWNER_START_INERTIA * 0.5)
        m.update(surprisal=0.0, updated_at=ts)
        _close_pb("resolved_keep")
    elif m and res == "split":
        _make_unit(L, f"{m['id']}__{_slug(scope)}", text, scope=scope, inertia=OWNER_START_INERTIA, owner_order=True, deviation_key=ev.get("deviation_key"), now=ts)
        _close_pb("resolved_split")
    elif m and not _is_clash(m["text"], text, bool(target)) and (_norm_text(m["text"]) == _norm_text(text) or _jaccard(m["text"], text) >= 0.6 or (target and _jaccard(m["text"], text) >= 0.4)):
        boost(OWNER_START_INERTIA)
        m["updated_at"] = ts
    elif m and inertia(m) >= HIGH_INERTIA_BAR and _is_clash(m["text"], text, bool(target)):
        m.update(surprisal=float(m["surprisal"]) + OWNER_START_INERTIA, updated_at=ts)
        msg = f"Order clashes with high-inertia memory '{m['id']}' (I={inertia(m):.1f}): override, split scope, or keep?"
        element(L, f"edit:pushback-{int(ts)}-{m['id']}", I=0.0, state="rest", id=f"pushback-{int(ts)}-{m['id']}", ts=ts, kind="owner_pushback", locus="guidance",
                unit_id=m["id"], scope=scope, proposed_text=text, status="pending_pushback", message=msg)
        emitted.append({"ts": ts, "kind": "owner_pushback", "unit_id": m["id"], "message": msg})
        stats["pushbacks"] += 1
    elif m:
        _set_text(agent_dir, m, text, "fine", "act", now=ts)
        m.update(I=OWNER_START_INERTIA, owner_order=True)
    else:
        _make_unit(L, target or _slug(text), text, scope=scope, inertia=OWNER_START_INERTIA, owner_order=True, deviation_key=ev.get("deviation_key"), now=ts)

def _handle_observation(agent_dir, L, ev, stats):
    ts, z = float(ev.get("ts") or time.time()), float(ev.get("Z", 0.0))
    if ev.get("prompt_hash") and ev.get("incumbent_hash") and ev["prompt_hash"] == ev["incumbent_hash"]:
        return
    if edit_id := ev.get("edit_id"):
        e = L.get(f"edit:{edit_id}")
        if not e or e.get("status") != "testing" or ts < float(e.get("registered_at", 0.0)):
            return
        if (occ := ev.get("occasion_id")) and occ in e.get("seen_occasions", []):
            return
        if occ:
            e.setdefault("seen_occasions", []).append(occ)
        old_len = len(_unit(L, e.get("target"))["text"]) if _unit(L, e.get("target")) else 0
        zp = _norm_z(z, (0 if e["op"] == "delete" else len(e.get("diff", ""))) - (old_len if e["op"] != "add" else 0))
        turn = settle(L, f"edit:{edit_id}", (1.0 + zp) / 2.0, arm="act", trial=True)["turn"]
        if turn == "switch":
            _accept(agent_dir, L, e, stats, ts)
        elif turn == "survive":
            e["status"] = "rejected"
            stats["rejected"] += 1
    elif u := _unit(L, ev.get("unit_id")):
        rev = _reverse(u)
        zp = _norm_z(z, len(u["text"]) - len(rev))
        turn = settle(L, f"unit:{u['id']}", (1.0 + zp) / 2.0, arm=u["state"], bits=REGIME_BITS.get(ev.get("regime") or "F", 8))["turn"]
        u.update(surprisal=float(u["surprisal"]) * 0.5 if z > 0 else float(u["surprisal"]) + max(0.0, -z), updated_at=ts)
        if turn == "switch" and rev:
            _set_text(agent_dir, u, rev, "coarse", "rest", now=ts)
            stats["coarsened"] += 1
        elif turn == "switch":
            _evict_unit(agent_dir, u, now=ts)

def _handle_deviation(agent_dir, L, ev, stats, emitted):
    dev_key = ev.get("deviation_key") or ev.get("error_type") or ev.get("trigger") or ev.get("target") or ev.get("name")
    if not dev_key or ev.get("in_footprint") is False:
        return
    ts = float(ev.get("ts") or time.time())
    for u in _live(L):
        if (u.get("deviation_key") != dev_key and u.get("id") != dev_key) or ts <= float(u.get("created_at", 0.0)):
            continue
        u["mnemonic_failures"], u["surprisal"] = int(u.get("mnemonic_failures", 0)) + 1, float(u.get("surprisal", 0.0)) + 1.0
        if u["mnemonic_failures"] >= max(3, int(round(3.0 + pace_layer(u)))):
            blob = _evict_unit(agent_dir, u, now=ts)
            rat = f"Mnemonic failure: '{u['id']}' rendered through {u['mnemonic_failures']} recurrences of '{dev_key}'."
            element(L, f"edit:promote-{int(ts)}-{u['id']}", I=0.0, state="rest", bounded=False, id=f"promote-{int(ts)}-{u['id']}", ts=ts,
                    kind="harness_promotion", locus="harness", op="harness_patch", target=dev_key, source_unit_id=u["id"], archive_ref=blob,
                    regime="D", status="pending_review", rationale=rat)
            emitted.append({"ts": ts, "kind": "harness_promotion", "target": dev_key, "source_unit_id": u["id"], "archive_ref": blob})
            stats["promotions"] += 1

def _handle_blob_lookup(agent_dir, L, ev, stats):
    h, ts = (ev.get("hash") or "").strip(), float(ev.get("ts") or time.time())
    for key, u in (list(L.items()) if h else ()):
        if not key.startswith("unit:") or u.get("archive_ref") != h:
            continue
        u.update(surprisal=float(u.get("surprisal", 0.0)) + 1.0, updated_at=ts)
        p = pathlib.Path(agent_dir) / "blobs" / h
        if u.get("granularity") == "fine" or not u.get("reexpandable", True) or not p.is_file():
            continue
        # A lookup is an occasion the condensed (or absent) form lost to the fine form it replaced.
        if settle(L, key, 0.0, arm=u["state"], bits=REGIME_BITS["D"])["turn"] == "switch" or ev.get("force_reexpand"):
            u.update(state="act", x=0.0, text=p.read_text().strip(), granularity="fine", updated_at=ts)
            stats["reexpanded"] += 1

def render_memory(agent_dir, L, memory_limit=10000, stats=None):
    """Render clean MEMORY.md (no metadata) within memory_limit by coarsening/archiving under pressure."""
    def _fmt():
        active = sorted(_live(L), key=lambda u: (-inertia(u), float(u.get("created_at", 0.0)), u["id"]))
        lines = [(t if t.startswith("- ") else f"- {t}") for u in active
                 for t in (u["text"].strip() + (f" [stash {u['archive_ref']}]" if u.get("granularity") == "coarse" and u.get("archive_ref") else ""),)]
        return ("\n".join(lines) + "\n") if lines else ""

    rendered = _fmt()
    while len(rendered) > memory_limit:
        fine = sorted((u for u in _live(L) if u.get("granularity") == "fine"), key=lambda u: (inertia(u), -len(u["text"]), u["id"]))
        for u in fine:
            coarse = _coarsen_text(u["text"], max_chars=min(84, max(24, len(u["text"]) // 2)))
            if len(coarse) + 22 < len(u["text"]):
                _set_text(agent_dir, u, coarse, "coarse", "rest")
                if stats is not None:
                    stats["coarsened"] += 1
                break
        else:
            if not _live(L):
                break
            _evict_unit(agent_dir, min(_live(L), key=lambda u: (inertia(u), -len(u["text"]), u["id"])))
        rendered = _fmt()

    mem_path = pathlib.Path(agent_dir) / "MEMORY.md"
    if not mem_path.exists() or mem_path.read_text() != rendered:
        tmp = mem_path.with_suffix(".md.tmp")
        tmp.write_text(rendered)
        tmp.replace(mem_path)
    return rendered, hashlib.sha256(rendered.encode("utf-8")).hexdigest()[:16]

def _adopt_legacy(adir, L, stats):
    """Older agents kept guidance in units.json and edits.json: adopt them once, replaying counted lookups as occasions."""
    anneal_dir = adir / "anneal"
    if "_events_offset" in L or any(k.startswith(("unit:", "edit:")) for k in L):
        return
    old = _read_json(anneal_dir / "edits.json", {}) or {}
    L["_events_offset"] = int(old.get("events_offset", 0))
    for uid, u in (_read_json(anneal_dir / "units.json", {}) or {}).items():
        if isinstance(u, dict) and u.get("text"):
            _make_unit(L, uid, u["text"], u.get("scope"), u.get("inertia", 0.0), u.get("granularity", "fine"), u.get("archive_ref"),
                       u.get("owner_order"), u.get("deviation_key"), u.get("created_at")).update(
                {k: u[k] for k in ("mnemonic_failures", "reexpandable", "updated_at") if k in u})
            for _ in range(int(u.get("lookups") or 0) if u.get("archive_ref") else 0):
                _handle_blob_lookup(adir, L, {"hash": u["archive_ref"], "ts": u.get("updated_at")}, stats)
    for e in old.get("edits") or []:
        if isinstance(e, dict) and e.get("id"):
            element(L, f"edit:{e['id']}", I=0.0, state="rest", **{"bits": REGIME_BITS.get(e.get("regime"), 8),
                    **{k: v for k, v in e.items() if k not in ("act", "rest", "ship", "inertia")}})

def _write_views(anneal_dir, L):
    """Read-only views of the ledger for readers of the older files."""
    view = lambda el: {**{k: v for k, v in el.items() if k not in ("I", "x", "open")}, "inertia": inertia(el)}
    _write_json(anneal_dir / "units.json", {u["id"]: view(u) for k, u in L.items() if k.startswith("unit:")})
    _write_json(anneal_dir / "edits.json", {"edits": [view(e) for e in _edits(L)]})

def run_pass(agent_dir, memory_limit=10000):
    """Single locked writer pass over proposals and events -> ledger.json and MEMORY.md."""
    adir, anneal_dir = pathlib.Path(agent_dir), pathlib.Path(agent_dir) / "anneal"
    stats = {k: 0 for k in ("proposals_ingested", "events_processed", "accepted", "rejected",
                            "promotions", "pushbacks", "reexpanded", "coarsened", "memory_chars")}
    stats["render_hash"] = ""
    with ledger(adir) as L:
        _adopt_legacy(adir, L, stats)
        events_path, managed, emitted = anneal_dir / "events.jsonl", any(k.startswith("unit:") for k in L), []
        consumed = _ingest_proposals(anneal_dir, L, adir, stats)
        if events_path.exists():
            raw = events_path.read_bytes()
            offset = int(L.get("_events_offset", 0))
            offset = 0 if offset > len(raw) else offset
            L["_events_offset"] = len(raw)
            for line in raw[offset:].decode("utf-8", errors="replace").splitlines():
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(ev, dict) or (kind := ev.get("kind")) in _SELF_KINDS:
                    continue
                stats["events_processed"] += 1
                u = _unit(L, ev.get("unit_id"))
                if kind == "owner_order":
                    _handle_owner_order(adir, L, ev, stats, emitted)
                elif kind in ("observation", "outcome"):
                    _handle_observation(adir, L, ev, stats)
                elif kind in ("deviation", "tool_error", "trigger_cmd_error", "nudge"):
                    _handle_deviation(adir, L, ev, stats, emitted)
                elif kind == "blob_lookup":
                    _handle_blob_lookup(adir, L, ev, stats)
                elif kind == "confirm" and u:
                    u["I"] += float(ev.get("weight", 1.0))
                    u["surprisal"] = 0.0
                elif kind in ("surprisal", "residual") and u:
                    u["surprisal"] = float(u.get("surprisal", 0.0)) + float(ev.get("weight", 1.0))
        if emitted:
            with events_path.open("a") as f:
                for row in emitted:
                    f.write(json.dumps(row) + "\n")
        if managed or any(k.startswith("unit:") for k in L):
            if not managed and (mem_path := adir / "MEMORY.md").is_file():
                for idx, raw_ln in enumerate(mem_path.read_text().splitlines(), 1):
                    txt = raw_ln.strip().lstrip("-").strip() if raw_ln.strip().startswith("- ") else raw_ln.strip()
                    if txt and all(u["text"] != txt for u in _live(L)):
                        _make_unit(L, f"legacy-{idx}-{hashlib.sha256(txt.encode()).hexdigest()[:6]}", txt, now=0.0)
            rendered, rhash = render_memory(adir, L, memory_limit=memory_limit, stats=stats)
            stats["memory_chars"], stats["render_hash"] = len(rendered), rhash
        if any(k.startswith(("unit:", "edit:")) for k in L):
            _write_views(anneal_dir, L)
    for pfile in consumed:
        pfile.unlink(missing_ok=True)
    return stats

if __name__ == "__main__":
    print(json.dumps(run_pass(sys.argv[1] if len(sys.argv) > 1 else "agent",
                              memory_limit=int(sys.argv[2]) if len(sys.argv) > 2 else 10000)))
