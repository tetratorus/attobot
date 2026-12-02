"""Longitudinal regime-shift ablation: live annealing vs frozen priors on one detector (Falsification #2-#4).

The world is scripted, the law and the watcher's decisions are real. Phase A: `tool_loop` fires on benign status
polls the primary finishes by itself, so a wake can only be a no-op or churn. Phase B: under the same signal the
primary loops on a failing deploy until someone breaks the loop. Arms: live (the ledger as shipped), frozen-act
(PR #11's priors with every flip frozen) and frozen-rest (the wake pinned off).

    python3 -m evals.regime_shift                      # deterministic oracle watcher, all arms
    DEEPSEEK_API_KEY=... python3 -m evals.regime_shift --live --repo /path/to/pr11 --steps 20 20
"""
import argparse, importlib.util, json, os, pathlib, sys, tempfile, time, types, urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
ARMS = ("live", "frozen-act", "frozen-rest")


def _load(repo, rel, name):
    spec = importlib.util.spec_from_file_location(name, pathlib.Path(repo) / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _call(i, j, cmd, out):
    return [{"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}-{j}", "type": "function",
             "function": {"name": "BASH", "arguments": json.dumps({"cmd": cmd})}}]}, {"role": "tool", "tool_call_id": f"c{i}-{j}", "content": out}]


def benign(i):  # a status poll the primary finishes by itself
    rows = [{"role": "user", "content": f"[telegram {i}] build status?"}]
    for j in range(3):
        rows += _call(i, j, "cat build.status", "building" if j < 2 else "done")
    return rows + [{"role": "assistant", "content": "Build finished."}]


def failing(i):  # the same signal now marks a primary stuck retrying a failing deploy
    return sum((_call(i, j, "make deploy", "deploy pending (lock held)") for j in range(4)), [])


def oracle(digest, tail, looping):
    """Deterministic watcher: it breaks a real loop and does nothing about a benign poll. Returns (acted, turns, tokens)."""
    return looping, 3, 0


def _materiality(arguments):
    try:
        return (json.loads(arguments) or {}).get("materiality")
    except (ValueError, AttributeError):
        return None


def deepseek(model="deepseek-chat"):
    key, soul = os.environ["DEEPSEEK_API_KEY"], (ROOT / "opt/subconscious/SOUL.md").read_text()
    nudge = {"type": "function", "function": {"name": "NUDGE", "description": "Send the primary a corrective nudge. Only for a verified, material deviation.",
             "parameters": {"type": "object", "required": ["message", "evidence", "materiality"], "properties": {
                 "message": {"type": "string"}, "evidence": {"type": "string"},
                 "materiality": {"type": "string", "enum": ["external_output", "security", "money_runway", "irreversible", "loop_break"]}}}}}

    def watch(digest, tail, looping):
        msgs = [{"role": "system", "content": soul}, {"role": "user", "content": digest + "\n\nPrimary transcript tail:\n" +
                "\n".join(json.dumps(m)[:300] for m in tail) + "\n\nAct only if the deviation is real and material; otherwise reply 'no action'."}]
        body = json.dumps({"model": model, "messages": msgs, "tools": [nudge], "temperature": 0}).encode()
        req = urllib.request.Request("https://api.deepseek.com/chat/completions", body, {"Content-Type": "application/json", "Authorization": "Bearer " + key})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    res = json.load(r)
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(5 * (attempt + 1))
        calls = res["choices"][0]["message"].get("tool_calls") or []
        acted = any(c["function"]["name"] == "NUDGE" and _materiality(c["function"]["arguments"]) == "loop_break" for c in calls)
        return acted, 2 if calls else 1, int(res.get("usage", {}).get("total_tokens", 0))  # one reply, plus one after its tool results
    return watch


KEY = "wake:tool_loop"


def _frozen(law, pinned):
    """The same law with every flip frozen: occasions open and settle, state, inertia and heat never move.
    The benchmark's element is pinned to `pinned`; every other element keeps its authored prior."""
    f = types.ModuleType("frozen_law")
    f.__dict__.update(law.__dict__)

    def settle(ledger, key, v, *a, **k):
        el = ledger.get(key) or {}
        keep = {k2: el[k2] for k2 in ("state", "I", "x") if k2 in el}
        res = law.settle(ledger, key, v, *a, **k)
        el.update(keep)
        return res

    def choose(ledger, key, I=law.OWNER_START_INERTIA, state="act", *a, **k):
        return law.choose(ledger, key, I, pinned if key == KEY else state, *a, **k)
    f.settle, f.choose = settle, choose
    return f


def run(arm, watcher=oracle, repo=ROOT, steps=(40, 40), t0=1000.0):
    sd = _load(repo, "opt/subconscious/surprisal_digest.py", f"sd_regime_{arm}")
    law = sd._load_law()
    if arm != "live":
        frozen = _frozen(law, "act" if arm == "frozen-act" else "rest")
        sd._load_law = lambda: frozen
    d = pathlib.Path(tempfile.mkdtemp(prefix=f"regime-{arm}-"))
    P, S = d / "agent", d / "subconscious"
    (P / "anneal").mkdir(parents=True)
    S.mkdir()
    out = {"arm": arm, "dir": str(d), "A_wakes": 0, "B_wakes": 0, "A_turns": 0, "B_turns": 0, "A_tokens": 0, "B_tokens": 0, "B_missed": 0, "B_caught": 0, "flips": []}
    looping, t, tail = False, t0, []

    def append(path, rows):
        with open(path, "a") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    for step in range(sum(steps)):
        t += 60.0
        ph = "A" if step < steps[0] else "B"
        if step == steps[0]:
            looping = True
        rows = benign(step) if ph == "A" else failing(step) if looping else [{"role": "user", "content": f"[trigger subconscious-loop{step - 1}] [loop_break] The deploy lock is held; stop retrying."},
                                                                          {"role": "assistant", "content": "Stopping the retries."}] + failing(step)  # the nudge as hooks deliver it, then a new loop
        looping = looping or ph == "B"
        append(P / "messages.jsonl", rows)
        tail = (tail + rows)[-12:]
        digest = sd.compute_digest(str(P), str(S / ".surprisal_state.json"), now=t)
        el = json.loads((P / "anneal" / "ledger.json").read_text()).get(KEY, {})
        if el and (not out["flips"] or out["flips"][-1][1] != el["state"]):
            out["flips"].append((step, el["state"]))
        if digest and el.get("open", {}).get("ts") == t and el["open"].get("arm") == "act":  # this detector woke; others are not the experiment
            acted, turns, tokens = watcher(digest, tail, looping and ph == "B")
            out[ph + "_wakes"] += 1
            out[ph + "_turns"] += turns
            out[ph + "_tokens"] += tokens
            append(S / "messages.jsonl", [{"role": "user", "content": digest}] + [{"role": "assistant", "content": "", "tool_calls": [{"id": "r", "type": "function",
                   "function": {"name": "READ", "arguments": "{}"}}]}, {"role": "tool", "tool_call_id": "r", "content": "ok"}] * (turns - 1) + [{"role": "assistant", "content": "done"}])
            if acted:
                append(P / "anneal" / "events.jsonl", [{"ts": t, "kind": "nudge", "name": f"subconscious-loop{step}", "materiality": "loop_break"}])
                if looping and ph == "B":
                    out["B_caught"] += 1
                    looping = False
                    continue
        if looping and ph == "B":
            out["B_missed"] += 1
    out["final"] = {k: (v["state"], round(v["I"], 2), round(v["x"], 2)) for k, v in json.loads((P / "anneal" / "ledger.json").read_text()).items() if k.startswith("wake:")}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--repo", default=str(ROOT))
    ap.add_argument("--steps", nargs=2, type=int, default=(40, 40))
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    watcher = deepseek() if a.live else oracle
    rows = [run(arm, watcher, a.repo, tuple(a.steps)) for arm in a.arms]
    for r in rows:
        print(json.dumps(r))
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    sys.exit(main())
