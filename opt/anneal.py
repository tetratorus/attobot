#!/usr/bin/env python3
"""Single deterministic memory & behavioural annealing writer for attobot.

Owns agent/anneal/units.json, agent/anneal/edits.json, and clean rendered agent/MEMORY.md.
Consumes agent/anneal/proposals/*.json and agent/anneal/events.jsonl under an exclusive lock.
Pure antifragile local physics: no fixed calendar windows, quotas, cutoffs, or lifetimes.
"""
import fcntl, hashlib, json, math, pathlib, random, re, sys, time

LAMBDAS = tuple(i / 20.0 for i in range(1, 20))
REGIME_D = {"D": 1, "P": 3, "F": 8, "E": 8}
REGIME_A = {"D": 8.0, "P": 16.0, "F": 1024.0, "E": 1024.0}
OWNER_START_INERTIA, HIGH_INERTIA_BAR = 8.0, 4.0
KAPPA_PER_100_TOK, KAPPA_CAP, REEXPAND_LOOKUPS = 0.02, 0.05, 2

_STOP = frozenset({"the", "and", "for", "that", "this", "with", "from", "into", "when", "only", "are", "use"})
_NEG = frozenset({"never", "don't", "dont", "avoid", "stop", "forbid", "disable", "no", "prohibit"})
_POS = frozenset({"always", "must", "prefer", "enable", "require", "keep"})
_SELF_KINDS = frozenset({"harness_promotion", "owner_pushback", "anneal_pass"})

def _read_json(path, default):
    try:
        data = json.loads(path.read_text())
        return data if (default is None or isinstance(data, type(default))) else default
    except (OSError, ValueError):
        return default

def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)

def _archive_blob(agent_dir, content):
    h = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
    dest = pathlib.Path(agent_dir) / "blobs" / h
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(content)
        tmp.replace(dest)
    return h

def _jaccard(a, b):
    sa = {w for w in re.findall(r"[a-z0-9_']+", (a or "").lower()) if len(w) >= 3 and w not in _STOP}
    sb = {w for w in re.findall(r"[a-z0-9_']+", (b or "").lower()) if len(w) >= 3 and w not in _STOP}
    return len(sa & sb) / len(sa | sb) if sa and sb else 0.0

def _norm_text(s):
    return " ".join((s or "").split()).rstrip(".!?")

def _is_clash(a, b, same_target=False):
    if _norm_text(a) == _norm_text(b):
        return False
    pol = lambda s: -1 if ("do not" in (s or "").lower() or set(re.findall(r"[a-z0-9_']+", (s or "").lower())) & _NEG) else (1 if set(re.findall(r"[a-z0-9_']+", (s or "").lower())) & _POS else 0)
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

def _k_plus_update(log_k, zp):
    for i, lam in enumerate(LAMBDAS):
        log_k[i] += math.log(max(1e-9, 1.0 + lam * zp))
    return sum(math.exp(min(v, 700.0)) for v in log_k) / len(log_k)

def _sr_update(sr, zp):
    for i, lam in enumerate(LAMBDAS):
        sr[i] = min(1e12, (1.0 + sr[i]) * max(1e-9, 1.0 + lam * zp))
    return sum(sr) / len(sr)

def attention_weight(unit):
    return 1.0 + max(0.0, float(unit.get("surprisal", 0.0)))

def pace_layer(unit):
    return math.log2(1.0 + max(0.0, float(unit.get("inertia", 0.0))))

def _challenger(granularity, text):
    if granularity == "evicted":
        return None
    kind, ctext = ("coarsen", _coarsen_text(text)) if granularity == "fine" and _coarsen_text(text) != text.strip() else ("delete", "")
    return {"kind": kind, "text": ctext, "R": 0.0, "sr": [0.0] * len(LAMBDAS), "n_compared": 0, "n_survived": 0}

def _slug(text):
    return re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")[:32] or hashlib.sha256((text or "").encode()).hexdigest()[:8]

def _make_unit(uid, text, scope="global", inertia=0.0, granularity="fine", archive_ref=None, owner_order=False, deviation_key=None, now=None):
    ts, clean = time.time() if now is None else float(now), text.strip()
    return {
        "id": uid, "text": clean, "scope": scope or "global", "surprisal": 0.0, "inertia": float(inertia),
        "granularity": granularity, "archive_ref": archive_ref, "owner_order": bool(owner_order),
        "deviation_key": deviation_key, "lookups": 0, "mnemonic_failures": 0,
        "standing_challenger": _challenger(granularity, clean), "created_at": ts, "updated_at": ts,
    }

def _coarsen_unit(agent_dir, u, new_text=None, now=None):
    u["archive_ref"] = _archive_blob(agent_dir, u["text"])
    u.update(text=(new_text or _coarsen_text(u["text"])).strip(), granularity="coarse",
             standing_challenger=_challenger("coarse", ""), updated_at=time.time() if now is None else float(now))
    return u["archive_ref"]

def _evict_unit(agent_dir, u, now=None):
    if u.get("granularity") != "coarse" or not u.get("archive_ref"):
        u["archive_ref"] = _archive_blob(agent_dir, u["text"])
    u.update(granularity="evicted", standing_challenger=None, updated_at=time.time() if now is None else float(now))
    return u["archive_ref"]

def _apply_guidance_op(agent_dir, units, op, target, diff, scope="global", deviation_key=None, now=None):
    ts = time.time() if now is None else float(now)
    if op == "add":
        uid = target if target and target not in ("MEMORY.md", "new") else _slug(diff)
        if uid in units and units[uid].get("granularity") != "evicted":
            uid = f"{uid}-{hashlib.sha256(diff.encode()).hexdigest()[:6]}"
        units[uid] = _make_unit(uid, diff, scope=scope or target or "global", deviation_key=deviation_key, now=ts)
    elif op == "refine" and target in units:
        u = units[target]
        u["archive_ref"] = _archive_blob(agent_dir, u["text"])
        u.update(text=diff.strip(), granularity="fine", standing_challenger=_challenger("fine", diff), updated_at=ts)
    elif op == "coarsen" and target in units:
        _coarsen_unit(agent_dir, units[target], new_text=diff or None, now=ts)
    elif op == "delete" and target in units:
        _evict_unit(agent_dir, units[target], now=ts)
    elif op == "merge":
        ids = [t.strip() for t in target.split(",") if t.strip() in units] or [
            k for k, u in units.items() if u.get("scope") == target and u.get("granularity") != "evicted"]
        if ids:
            blob = _archive_blob(agent_dir, "\n".join(units[i]["text"] for i in ids))
            max_i = max(float(units[i].get("inertia", 0.0)) for i in ids)
            for uid in ids[1:]:
                _evict_unit(agent_dir, units[uid], now=ts)
            units[ids[0]] = _make_unit(ids[0], diff, scope=units[ids[0]]["scope"], inertia=max_i, granularity="coarse", archive_ref=blob, now=ts)
            units[ids[0]]["reexpandable"] = False
    elif op == "split" and target in units:
        parent, pblob = units[target], _evict_unit(agent_dir, units[target], now=ts)
        for idx, part in enumerate((p.strip() for p in re.split(r"\|\||\n+", diff) if p.strip()), 1):
            units[f"{target}__{idx}"] = _make_unit(f"{target}__{idx}", part, scope=parent["scope"],
                                                   inertia=round(parent["inertia"] * 0.5, 2), archive_ref=pblob, now=ts)

def _restart_overlapping(edits, landed):
    _keys = lambda e: ({t.strip() for t in (e.get("target") or "").split(",") if t.strip()} | {e.get("scope")}) - {None, "", "global"}
    lkeys = _keys(landed)
    for e in edits:
        if e["id"] == landed["id"] or e.get("status") != "testing" or e.get("locus") != "guidance":
            continue
        ekeys = _keys(e)
        if not lkeys or not ekeys or (lkeys & ekeys):
            e.update(j=int(e.get("j", 0)) + 1, log_k=[0.0] * len(LAMBDAS), k_plus=1.0, sr_drop=[0.0] * len(LAMBDAS), r_drop=0.0)

def _ingest_proposals(anneal_dir, edits_state, units, agent_dir, stats):
    pdir = anneal_dir / "proposals"
    if not pdir.is_dir():
        return []
    loaded = [(float(p.get("ts") or 0.0), f.name, f, p) for f in pdir.glob("*.json") if isinstance((p := _read_json(f, None)), dict)]
    edits, consumed = edits_state["edits"], []
    for _, _, pfile, prop in sorted(loaded, key=lambda x: (x[0], x[1])):
        locus, op, target, diff = prop.get("locus", ""), prop.get("op", ""), prop.get("target", ""), prop.get("diff", "")
        regime, ts = prop.get("regime", "F"), float(prop.get("ts") or time.time())
        dup = next((e for e in edits if e.get("status") in ("testing", "pending_review") and e.get("locus") == locus
                    and e.get("op") == op and e.get("target") == target and not _is_clash(e.get("diff", ""), diff)
                    and (_norm_text(e.get("diff", "")) == _norm_text(diff) or _jaccard(e.get("diff", ""), diff) >= 0.75)), None)
        if dup is not None:
            dup["support_count"] = int(dup.get("support_count", 1)) + 1
            dup["rationale"] = prop.get("rationale") or dup.get("rationale", "")
        else:
            entry = {
                "id": prop.get("id") or f"{int(ts)}-{_slug(target)}", "ts": ts, "registered_at": ts, "locus": locus,
                "op": op, "target": target, "diff": diff, "rationale": prop.get("rationale", ""), "regime": regime,
                "scope": prop.get("scope") or (target if target not in ("MEMORY.md", "new") else "global"),
                "deviation_key": prop.get("deviation_key"), "status": "testing" if locus == "guidance" else "pending_review",
                "support_count": 1, "j": 0, "log_k": [0.0] * len(LAMBDAS), "k_plus": 1.0,
                "sr_drop": [0.0] * len(LAMBDAS), "r_drop": 0.0, "n_obs": 0, "seen_occasions": [],
            }
            edits.append(entry)
            if locus == "guidance" and regime == "D" and prop.get("verified") is True:
                _apply_guidance_op(agent_dir, units, op, target, diff, scope=entry["scope"], deviation_key=entry["deviation_key"], now=ts)
                entry["status"] = "accepted"
                _restart_overlapping(edits, entry)
                stats["accepted"] += 1
        stats["proposals_ingested"] += 1
        consumed.append(pfile)
    return consumed

def _handle_owner_order(agent_dir, units, edits, ev, stats, emitted):
    text, scope = (ev.get("text") or "").strip(), (ev.get("scope") or "global").strip()
    target, res, ts = (ev.get("target") or "").strip(), (ev.get("resolution") or "").strip(), float(ev.get("ts") or time.time())
    if not text and res != "back_off":
        return
    m = units.get(target) if target in units and units[target].get("granularity") != "evicted" else None
    if m is None and not target:
        best = max(((u, _jaccard(u["text"], text)) for u in units.values()
                    if u.get("granularity") != "evicted" and (u.get("scope") == scope or scope == "global")),
                   key=lambda x: x[1], default=(None, 0.0))
        if best[0] is not None and (best[1] >= 0.25 or _is_clash(best[0]["text"], text)):
            m = best[0]
    def _close_pb(st):
        for e in edits:
            if m and e.get("kind") == "owner_pushback" and e.get("unit_id") == m["id"]:
                e["status"] = st
    if m and res == "override":
        m["archive_ref"] = _archive_blob(agent_dir, m["text"])
        m.update(text=text, inertia=max(OWNER_START_INERTIA, float(m["inertia"])), surprisal=0.0, owner_order=True,
                 granularity="fine", standing_challenger=_challenger("fine", text), updated_at=ts)
        _close_pb("resolved_override")
    elif m and res == "back_off":
        m.update(inertia=float(m["inertia"]) + OWNER_START_INERTIA * 0.5, surprisal=0.0, updated_at=ts)
        _close_pb("resolved_keep")
    elif m and res == "split":
        uid = f"{m['id']}__{_slug(scope)}"
        units[uid] = _make_unit(uid, text, scope=scope, inertia=OWNER_START_INERTIA, owner_order=True, deviation_key=ev.get("deviation_key"), now=ts)
        _close_pb("resolved_split")
    elif m and not _is_clash(m["text"], text, bool(target)) and (_norm_text(m["text"]) == _norm_text(text) or _jaccard(m["text"], text) >= 0.6 or (target and _jaccard(m["text"], text) >= 0.4)):
        m.update(inertia=float(m["inertia"]) + OWNER_START_INERTIA, updated_at=ts)
    elif m and float(m["inertia"]) >= HIGH_INERTIA_BAR and _is_clash(m["text"], text, bool(target)):
        m.update(surprisal=float(m["surprisal"]) + OWNER_START_INERTIA, updated_at=ts)
        msg = f"Order clashes with high-inertia memory '{m['id']}' (I={m['inertia']:.1f}): override, split scope, or keep?"
        edits.append({"id": f"pushback-{int(ts)}-{m['id']}", "ts": ts, "kind": "owner_pushback", "locus": "guidance",
                      "unit_id": m["id"], "scope": scope, "proposed_text": text, "status": "pending_pushback", "message": msg})
        emitted.append({"ts": ts, "kind": "owner_pushback", "unit_id": m["id"], "message": msg})
        stats["pushbacks"] += 1
    elif m:
        m["archive_ref"] = _archive_blob(agent_dir, m["text"])
        m.update(text=text, inertia=OWNER_START_INERTIA, owner_order=True, granularity="fine",
                 standing_challenger=_challenger("fine", text), updated_at=ts)
    else:
        uid = target or _slug(text)
        units[uid] = _make_unit(uid, text, scope=scope, inertia=OWNER_START_INERTIA, owner_order=True, deviation_key=ev.get("deviation_key"), now=ts)

def _handle_observation(agent_dir, units, edits, ev, stats):
    ts, z, regime = float(ev.get("ts") or time.time()), float(ev.get("Z", 0.0)), ev.get("regime") or "F"
    if ev.get("prompt_hash") and ev.get("incumbent_hash") and ev["prompt_hash"] == ev["incumbent_hash"]:
        return
    if edit_id := ev.get("edit_id"):
        edit = next((e for e in edits if e["id"] == edit_id and e.get("status") == "testing"), None)
        if edit is None or ts < float(edit.get("registered_at", 0.0)):
            return
        if (occ := ev.get("occasion_id")) and occ in edit.get("seen_occasions", []):
            return
        if occ:
            edit.setdefault("seen_occasions", []).append(occ)
        old_len = len(units[edit["target"]]["text"]) if edit.get("target") in units else 0
        zp = _norm_z(z, (0 if edit["op"] == "delete" else len(edit.get("diff", ""))) - (old_len if edit["op"] != "add" else 0))
        edit["k_plus"], edit["r_drop"], edit["n_obs"] = _k_plus_update(edit["log_k"], zp), _sr_update(edit["sr_drop"], -zp), int(edit.get("n_obs", 0)) + 1
        reg = edit.get("regime", regime)
        if edit["k_plus"] >= (2 ** (REGIME_D.get(reg, 8) - 1)) * (int(edit["j"]) + 1) * (int(edit["j"]) + 2):
            _apply_guidance_op(agent_dir, units, edit["op"], edit["target"], edit["diff"], scope=edit.get("scope", "global"), deviation_key=edit.get("deviation_key"), now=ts)
            edit["status"] = "accepted"
            _restart_overlapping(edits, edit)
            stats["accepted"] += 1
        elif edit["r_drop"] >= REGIME_A.get(reg, 1024.0):
            edit["status"] = "rejected"
            stats["rejected"] += 1
    elif (u := units.get(ev.get("unit_id"))) and u.get("granularity") != "evicted" and (ch := u.get("standing_challenger")):
        ch["R"], ch["n_compared"] = _sr_update(ch["sr"], _norm_z(-z, len(ch["text"]) - len(u["text"]))), int(ch.get("n_compared", 0)) + 1
        if z > 0:
            ch["n_survived"] = int(ch.get("n_survived", 0)) + 1
            u.update(inertia=float(u.get("inertia", 0.0)) + 1.0, surprisal=max(0.0, float(u.get("surprisal", 0.0)) * 0.5))
        elif z < 0:
            u["surprisal"] = float(u.get("surprisal", 0.0)) + abs(z)
        u["updated_at"] = ts
        if ch["R"] >= REGIME_A.get(regime, 1024.0) * (1.0 + float(u.get("inertia", 0.0))):
            if ch["kind"] == "coarsen":
                _coarsen_unit(agent_dir, u, new_text=ch["text"], now=ts)
                stats["coarsened"] += 1
            else:
                _evict_unit(agent_dir, u, now=ts)

def _handle_deviation(agent_dir, units, edits, ev, stats, emitted):
    dev_key = ev.get("deviation_key") or ev.get("error_type") or ev.get("trigger") or ev.get("target") or ev.get("name")
    if not dev_key or ev.get("in_footprint") is False:
        return
    ts = float(ev.get("ts") or time.time())
    for u in list(units.values()):
        if u.get("granularity") == "evicted" or (u.get("deviation_key") != dev_key and u.get("id") != dev_key):
            continue
        if ts <= float(u.get("created_at", 0.0)):
            continue
        u["mnemonic_failures"], u["surprisal"] = int(u.get("mnemonic_failures", 0)) + 1, float(u.get("surprisal", 0.0)) + 1.0
        if ch := u.get("standing_challenger"):
            ch["R"], ch["n_compared"] = _sr_update(ch["sr"], _norm_z(0.0, len(ch["text"]) - len(u["text"]))), int(ch.get("n_compared", 0)) + 1
        if u["mnemonic_failures"] >= max(3, int(round(3.0 + pace_layer(u)))):
            blob = _evict_unit(agent_dir, u, now=ts)
            rat = f"Mnemonic failure: rendered unit '{u['id']}' saw {u['mnemonic_failures']} in-footprint recurrences of '{dev_key}'; evicted prose and promoted to harness."
            edits.append({"id": f"promote-{int(ts)}-{u['id']}", "ts": ts, "kind": "harness_promotion", "locus": "harness", "op": "harness_patch",
                          "target": dev_key, "source_unit_id": u["id"], "archive_ref": blob, "regime": "D", "status": "pending_review", "rationale": rat})
            emitted.append({"ts": ts, "kind": "harness_promotion", "target": dev_key, "source_unit_id": u["id"], "archive_ref": blob})
            stats["promotions"] += 1

def _handle_blob_lookup(agent_dir, units, ev, stats):
    h, ts = (ev.get("hash") or "").strip(), float(ev.get("ts") or time.time())
    for u in (units.values() if h else ()):
        if u.get("archive_ref") != h:
            continue
        u.update(lookups=int(u.get("lookups", 0)) + 1, surprisal=float(u.get("surprisal", 0.0)) + 1.0, updated_at=ts)
        p = pathlib.Path(agent_dir) / "blobs" / h
        if u.get("granularity") != "fine" and u.get("reexpandable", True) and (u["lookups"] >= REEXPAND_LOOKUPS or ev.get("force_reexpand")) and p.is_file():
            fine = p.read_text().strip()
            u.update(text=fine, granularity="fine", lookups=0, inertia=float(u.get("inertia", 0.0)) + 1.0,
                     standing_challenger=_challenger("fine", fine), updated_at=ts)
            stats["reexpanded"] += 1

def render_memory(agent_dir, units, memory_limit=10000, stats=None):
    """Render clean MEMORY.md (no metadata) within memory_limit by coarsening/archiving under pressure."""
    def _fmt():
        active = sorted((u for u in units.values() if u.get("granularity") != "evicted"),
                        key=lambda u: (-float(u.get("inertia", 0.0)), float(u.get("created_at", 0.0)), u["id"]))
        lines = [(t if t.startswith("- ") else f"- {t}") for u in active
                 for t in (u["text"].strip() + (f" [stash {u['archive_ref']}]" if u.get("granularity") == "coarse" and u.get("archive_ref") else ""),)]
        return ("\n".join(lines) + "\n") if lines else ""

    rendered = _fmt()
    while len(rendered) > memory_limit:
        fine = sorted((u for u in units.values() if u.get("granularity") == "fine"),
                      key=lambda u: (float(u.get("inertia", 0.0)), -len(u["text"]), u["id"]))
        shrunk = False
        for u in fine:
            coarse = _coarsen_text(u["text"], max_chars=min(84, max(24, len(u["text"]) // 2)))
            if len(coarse) + 22 < len(u["text"]):
                _coarsen_unit(agent_dir, u, new_text=coarse)
                if stats is not None:
                    stats["coarsened"] += 1
                shrunk = True
                break
        if not shrunk:
            active = [u for u in units.values() if u.get("granularity") != "evicted"]
            if not active:
                break
            _evict_unit(agent_dir, min(active, key=lambda u: (float(u.get("inertia", 0.0)), -len(u["text"]), u["id"])))
        rendered = _fmt()

    mem_path = pathlib.Path(agent_dir) / "MEMORY.md"
    if not mem_path.exists() or mem_path.read_text() != rendered:
        tmp = mem_path.with_suffix(".md.tmp")
        tmp.write_text(rendered)
        tmp.replace(mem_path)
    return rendered, hashlib.sha256(rendered.encode("utf-8")).hexdigest()[:16]

def run_pass(agent_dir, memory_limit=10000):
    """Single locked writer pass over proposals and events -> units.json, edits.json, MEMORY.md."""
    adir, anneal_dir = pathlib.Path(agent_dir), pathlib.Path(agent_dir) / "anneal"
    anneal_dir.mkdir(parents=True, exist_ok=True)
    stats = {k: 0 for k in ("proposals_ingested", "events_processed", "accepted", "rejected",
                            "promotions", "pushbacks", "reexpanded", "coarsened", "memory_chars")}
    stats["render_hash"] = ""
    with open(anneal_dir / ".lock", "a") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        units_path, edits_path, events_path = anneal_dir / "units.json", anneal_dir / "edits.json", anneal_dir / "events.jsonl"
        managed, units = units_path.exists(), _read_json(units_path, {})
        edits_state = _read_json(edits_path, {"events_offset": 0, "edits": []})
        edits_state.setdefault("events_offset", 0)
        edits_state.setdefault("edits", [])
        emitted = []
        consumed = _ingest_proposals(anneal_dir, edits_state, units, adir, stats)
        if events_path.exists():
            raw = events_path.read_bytes()
            offset = int(edits_state.get("events_offset", 0))
            offset = 0 if offset > len(raw) else offset
            edits_state["events_offset"] = len(raw)
            for line in raw[offset:].decode("utf-8", errors="replace").splitlines():
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(ev, dict) or (kind := ev.get("kind")) in _SELF_KINDS:
                    continue
                stats["events_processed"] += 1
                if kind == "owner_order":
                    _handle_owner_order(adir, units, edits_state["edits"], ev, stats, emitted)
                elif kind in ("observation", "outcome"):
                    _handle_observation(adir, units, edits_state["edits"], ev, stats)
                elif kind in ("deviation", "tool_error", "trigger_cmd_error", "nudge"):
                    _handle_deviation(adir, units, edits_state["edits"], ev, stats, emitted)
                elif kind == "blob_lookup":
                    _handle_blob_lookup(adir, units, ev, stats)
                elif kind == "confirm" and (u := units.get(ev.get("unit_id"))) and u.get("granularity") != "evicted":
                    u.update(inertia=float(u.get("inertia", 0.0)) + float(ev.get("weight", 1.0)), surprisal=0.0)
                elif kind in ("surprisal", "residual") and (u := units.get(ev.get("unit_id"))) and u.get("granularity") != "evicted":
                    u["surprisal"] = float(u.get("surprisal", 0.0)) + float(ev.get("weight", 1.0))
        if emitted:
            events_path.parent.mkdir(parents=True, exist_ok=True)
            with events_path.open("a") as f:
                for row in emitted:
                    f.write(json.dumps(row) + "\n")
        if units or managed:
            if not managed and (mem_path := adir / "MEMORY.md").is_file():
                for idx, raw_ln in enumerate(mem_path.read_text().splitlines(), 1):
                    txt = raw_ln.strip().lstrip("-").strip() if raw_ln.strip().startswith("- ") else raw_ln.strip()
                    if txt and all(u["text"] != txt for u in units.values()):
                        uid = f"legacy-{idx}-{hashlib.sha256(txt.encode()).hexdigest()[:6]}"
                        units[uid] = _make_unit(uid, txt, now=0.0)
            rendered, rhash = render_memory(adir, units, memory_limit=memory_limit, stats=stats)
            stats["memory_chars"], stats["render_hash"] = len(rendered), rhash
            _write_json(units_path, units)
        _write_json(edits_path, edits_state)
        for pfile in consumed:
            pfile.unlink(missing_ok=True)
    return stats

if __name__ == "__main__":
    print(json.dumps(run_pass(sys.argv[1] if len(sys.argv) > 1 else "agent",
                              memory_limit=int(sys.argv[2]) if len(sys.argv) > 2 else 10000)))


# One ledger for every element against its standing do-nothing reverse (see unified-annealing law):
# run each occasion with the probability the element beats its absence (Thompson heat bath),
# settle on external outcome net of cost, reheat when a Shiryaev-Roberts detector crosses A(1 + n).

def _arm(w=0.0, l=0.0):
    return {"w": float(w), "l": float(l), "up": [0.0] * len(LAMBDAS), "down": [0.0] * len(LAMBDAS)}


def load_ledger(path):
    try:
        data = json.loads(pathlib.Path(path).read_text())
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_ledger(path, ledger):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(ledger))
    tmp.replace(path)


def _element(ledger, key, prior):
    act_prior, rest_prior = prior if isinstance(prior, (tuple, list)) else (prior, 0.0)
    return ledger.setdefault(key, {"act": _arm(w=act_prior), "rest": _arm(w=rest_prior)})


def ledger_mean(ledger, key, arm="act", prior=OWNER_START_INERTIA):
    a = _element(ledger, key, prior)[arm]
    return (1.0 + a["w"]) / (2.0 + a["w"] + a["l"])


def ledger_choose(ledger, key, prior=OWNER_START_INERTIA, bounded=True, rng=random, ctx=None):
    el = _element(ledger, key, prior)
    arm = "act"
    if bounded:
        act, rest = el["act"], el["rest"]
        if rng.betavariate(1.0 + rest["w"], 1.0 + rest["l"]) > rng.betavariate(1.0 + act["w"], 1.0 + act["l"]):
            arm = "rest"
    el["open"] = {"arm": arm, **(ctx or {})}
    return arm


def ledger_settle(ledger, key, v):
    el = ledger.get(key) or {}
    op = el.pop("open", None)
    if not op:
        return None
    a = el[op["arm"]]
    v = max(0.0, min(1.0, float(v)))
    p = (1.0 + a["w"]) / (2.0 + a["w"] + a["l"])
    heat = max(_sr_update(a["up"], v - p), _sr_update(a["down"], p - v))
    a["w"] += v
    a["l"] += 1.0 - v
    if heat >= REGIME_A["F"] * (1.0 + a["w"] + a["l"]):
        a.update(_arm(v, 1.0 - v))
    return {**op, "v": round(v, 3)}
