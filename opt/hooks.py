"""Non-core harness machinery, kept out of agent.py because every primary prompt embeds agent.py's full text.

Single-writer fences, the subconscious wake budget, silent compaction and startup idling, the annealing pass,
anneal event logging, tool-name healing and stream healing. `a` is the calling agent module, bound by agent._x().
"""
import glob, hashlib, json, os, pathlib, re, shlex, subprocess, sys, time

a = None
BASH = "/bin/bash" if os.path.exists("/bin/bash") else None


def bind(agent):
    global a
    a = agent
    agent._log_anneal_event, agent._primary_dir = log_event, primary_dir  # tool copies installed before opt/hooks.py call these


def is_subconscious():
    return pathlib.Path(a.AGENT_DIR).resolve().name == "subconscious"


def log_event(kind, data, agent_dir=None):
    try:
        path = pathlib.Path(agent_dir or a.AGENT_DIR) / "anneal" / "events.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write(json.dumps({"ts": time.time(), "kind": kind, **data}) + "\n")
    except Exception:
        pass


def note_read(path):  # a read of a stashed blob is evidence the stash lost something the agent needed
    try:
        resolved = pathlib.Path(path).resolve()
        if resolved.parent in {pathlib.Path(a.BLOB_DIR).resolve(), (pathlib.Path(a.AGENT_DIR) / "blobs").resolve()} and resolved.is_file():
            log_event("blob_lookup", {"hash": resolved.name, "path": str(path)})
    except Exception:
        pass


# Stream healing: restart/retry bursts collapse to their last line; tool names and arg aliases resolve.
BURST_PREFIXES = ("[start]", "[retry", "[llm retry")


def is_burst(m):
    content = m.get("content")
    return m.get("role") == "user" and isinstance(content, str) and a._unwrap_sys_msg(content).startswith(BURST_PREFIXES)


def collapse_bursts(msgs):
    out, i = [], 0
    while i < len(msgs):
        if not is_burst(msgs[i]):
            out.append(msgs[i])
            i += 1
            continue
        j = i + 1
        while j < len(msgs) and is_burst(msgs[j]):
            j += 1
        if j - i == 1:
            out.append(msgs[i])
        else:
            last = dict(msgs[j - 1])
            note = f"{a._unwrap_sys_msg(last['content'])} ({j - i - 1} earlier collapsed)"
            last["content"] = f"<system-message>{note}</system-message>" if a.SYS_MSG.fullmatch(last["content"]) else note
            out.append(last)
        i = j
    return out


def resolve_tool(name, args):
    canonical = name
    if canonical not in a.TOOL_FNS:
        lower_map = {k.lower(): k for k in a.TOOL_FNS}
        if name.lower() not in lower_map:
            raise KeyError(name)
        canonical = lower_map[name.lower()]
    if isinstance(args, dict) and canonical == "BASH" and "cmd" not in args and "command" in args:
        args = {**args, "cmd": args["command"]}
    return canonical, a.TOOL_FNS[canonical], args



def call_tool(name, tc):  # a failed call (unknown tool, bad JSON) becomes its own tool result
    try:
        canonical, fn, args = resolve_tool(name, json.loads(tc["function"]["arguments"]))
        return a.bg_run(canonical, args, tc["id"], fn)
    except Exception as e:
        log_event("tool_error", {"error_type": name, "error": str(e)[:300]})
        return f"error: {e}"

TOOL_MARKUP_BLOCKS = re.compile(
    r"<(?:antml:)?(?:tool_call|function_calls|invoke|tool_use)\b[^>]*>.*?</(?:antml:)?(?:tool_call|function_calls|invoke|tool_use)>"
    r"|<\|tool_calls?_section_begin\|>.*?(?:<\|tool_calls?_section_end\|>|$)"
    r"|<\|tool_call_begin\|>.*?(?:<\|tool_call_end\|>|$)"
    r"|<｜DSML｜[^>]*>.*?(?:</｜DSML｜[^>]*>|$)"
    r"|<｜tool▁calls▁begin｜>.*?(?:<｜tool▁calls▁end｜>|$)",
    re.DOTALL | re.IGNORECASE,
)
TOOL_MARKUP_TAGS = re.compile(r"</?(?:antml:)?(?:tool_call|function_calls|invoke|parameter|tool_use|｜DSML｜[^>]*)[^>]*>", re.IGNORECASE)


def sanitize_summary(text):
    raw = (text or "").strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", TOOL_MARKUP_TAGS.sub("", TOOL_MARKUP_BLOCKS.sub("", raw))).strip()
    if cleaned != raw:
        a.life("[stash summary sanitized]")
    if not cleaned:
        return "(summary unavailable)"
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict) and ("tool_calls" in parsed or ("name" in parsed and "arguments" in parsed)):
            a.life("[stash summary sanitized]")
            return "(summary unavailable)"
    except ValueError:
        pass
    return cleaned


# Single-writer fences: state with exactly one writer, which no tool call may overwrite or delete.
def primary_dir():
    if is_subconscious():
        return pathlib.Path(a.CFG.get("primary_dir") or pathlib.Path(a.AGENT_DIR).resolve().parent / "agent").resolve()
    return pathlib.Path(a.AGENT_DIR).resolve()


def memory_managed(agent_dir):  # opt/anneal.py renders MEMORY.md once its ledger (or an older units.json) holds units
    try:
        if any(k.startswith("unit:") for k in json.loads((agent_dir / "anneal" / "ledger.json").read_text())):
            return True
    except Exception:
        pass
    try:
        return bool(json.loads((agent_dir / "anneal" / "units.json").read_text()))
    except Exception:
        return False


def fenced(path):
    p, primary, own = pathlib.Path(path).resolve(), primary_dir(), pathlib.Path(a.AGENT_DIR).resolve()
    if any(p.is_relative_to(d / "anneal") for d in (primary, own)) or (p == primary / "MEMORY.md" and (is_subconscious() or memory_managed(primary))):
        return (f"error: {path} has a single writer (opt/anneal.py; proposals only through PROPOSE), so direct writes are fenced. "
                "Use PROPOSE(locus, op, target, diff, rationale, regime) instead: the annealing pass tests the change before it ships"
                + ("." if "PROPOSE" in a.TOOL_FNS else ' (enable it by adding "tools/propose" to "opt" in config.json).'))
    if is_subconscious() and (p == own / "triggers" or (p.parent == own / "triggers" and p.suffix == ".json")):
        return f"error: {path} holds your own wake triggers; the harness owns them (single-writer fence), so they cannot be overwritten or deleted."
    return None


BASH_WRITERS = ("rm", "unlink", "shred", "truncate", "touch", "tee")


def copy_targets(name, words, at):  # cp/mv/install/ln write dest and, inside it, each source's name (--parents: its path; -T: its entries)
    srcs, dest, it = [], None, iter(words[1:])
    for w in it:
        if w in ("-t", "--target-directory"):
            dest = next(it, None)
        elif w.startswith("--target-directory="):
            dest = w.split("=", 1)[1]
        elif not w.startswith("-"):
            srcs.append(w)
    if dest is None and srcs:
        dest = srcs.pop()
    into = any(w in ("-T", "--no-target-directory") for w in words)
    found = [m for s in srcs for q in at(s) for m in (glob.glob(q) or [q])]
    out = []
    for d in at(dest) if dest else []:
        out.append(d)
        if "--parents" in words:
            out += [os.path.join(d, s.lstrip("/")) for s in srcs]
            continue
        for m in found:
            names = (os.listdir(m) if os.path.isdir(m) else []) if into else [os.path.basename(m.rstrip("/"))]
            out += [glob.escape(os.path.join(d, n)) for n in names]
    links = name == "ln" or (name == "cp" and any(w in ("--link", "--symbolic-link") or (w[:1] == "-" and w[1:2] != "-" and {"l", "s"} & set(w[1:])) for w in words))
    return out + ([glob.escape(m) for m in found] if name == "mv" or links else [])  # moving or linking protected state is writing it


def bash_fenced(cmd):  # lightweight, fail-closed: redirect targets and the file operands of common writers, resolved against every dir a `cd` may have left the shell in
    targets, cwds = [], {os.getcwd()}
    at = lambda w: [os.path.join(c, os.path.expandvars(os.path.expanduser(w))) for c in cwds]
    for line in cmd.splitlines():
        try:
            lex = shlex.shlex(line, posix=True, punctuation_chars=True)
            lex.whitespace_split = True
            toks = list(lex)
        except ValueError:
            continue
        words = []
        for i, t in enumerate(toks + [";"]):
            if not set(t) <= set("();<>|&"):
                words.append(t)
                continue
            while words and ("=" in words[0] or words[0] in ("sudo", "env", "nohup", "command", "exec", "xargs")):
                words.pop(0)
            name = os.path.basename(words[0]) if words else ""
            args = [w for w in words[1:] if not w.startswith("-")]
            if name == "cd":
                cwds |= set(at(args[0] if args else "~"))
            elif name in BASH_WRITERS or (name in ("sed", "perl") and any(w.startswith("-i") or w.startswith("--in-place") for w in words)):
                targets += [q for w in args for q in at(w)]
            elif name in ("cp", "mv", "install", "ln"):
                targets += copy_targets(name, words, at)
            elif name == "dd":
                targets += [q for w in args if w.startswith("of=") for q in at(w[3:])]
            if ">" in t and i + 1 < len(toks):
                targets += at(toks[i + 1])
            words = []
    return next((err for t in targets for g in (glob.glob(t) or [t]) if (err := fenced(g))), None)


# Subconscious: idle until its first digest, spend at most the wake's budget, compact silently once idle.
def startup_state():
    """The primary takes a first turn on its [start]; the subconscious drops it and idles until its first digest."""
    if not is_subconscious():
        return ""
    path = pathlib.Path(f"{a.AGENT_DIR}/messages.jsonl")
    with a._message_file(str(path)) as f:
        content = f.read()
        lines = content.splitlines()
        if lines and is_burst(a._msg(lines[-1])) and a._unwrap_sys_msg(a._msg(lines[-1])["content"]).startswith("[start]"):
            lines.pop()
            content = "".join(l + "\n" for l in lines)
            a._rewrite_messages(f, content)
    msgs = [a._msg(l) for l in lines if l]
    if not msgs or (msgs[-1].get("role") == "assistant" and not msgs[-1].get("tool_calls")):
        return hashlib.sha256(content.encode("utf-8")).hexdigest()
    return ""


def wake_tail(messages):
    i = next((i for i, m in reversed(list(enumerate(messages)))
              if m.get("role") == "user" and not a._unwrap_sys_msg(m.get("content") or "").startswith("[bg ")), None)
    return (messages[i] if i is not None else None), (messages[i + 1:] if i is not None else messages)


def wake_tool_rounds(messages):
    return sum(1 for m in wake_tail(messages)[1] if m.get("role") == "assistant" and m.get("tool_calls"))


def wake_budget(messages):
    """Cost parity: a wake may spend as many model rounds as the primary spent in the slice that woke it."""
    found = re.search(r"\bbudget=(\d+)", a._unwrap_sys_msg((wake_tail(messages)[0] or {}).get("content") or ""))
    return max(1, int(found.group(1))) if found else 1


def round_cap_reached(messages, extra_rounds=0):
    return is_subconscious() and (wake_tool_rounds(messages) + extra_rounds) >= wake_budget(messages)


def round_cap(messages, extra_rounds=0):
    """The closing assistant line once this wake has spent its budget, else None."""
    if not round_cap_reached(messages, extra_rounds):
        return None
    cap = wake_budget(messages)
    a.life(f"[subconscious_round_cap] wake spent its budget of {cap} rounds")
    log_event("subconscious_round_cap", {"budget": cap})
    return {"role": "assistant", "content": f"[wake budget ({cap} rounds) spent; waiting for next digest]"}


def compact_subconscious():
    if not is_subconscious():
        return False
    try:
        with a._message_file(f"{a.AGENT_DIR}/messages.jsonl") as f:
            content = f.read()
    except FileNotFoundError:
        return False
    lines = content.splitlines()
    if len(lines) <= 2 or (len(lines) <= a.CFG.get("subconscious_compact_lines", 40) and len(content) <= a.CFG.get("subconscious_compact_chars", 40000)):
        return False
    last = a._msg(lines[-1])
    if last.get("role") != "assistant" or last.get("tool_calls"):
        return False
    res = a.stash_messages({"start": 1, "end": len(lines) - 1})
    if res[:1].isdigit():
        a.life(f"[silent compact] {res}")
        return True
    return False


def run_anneal():
    if is_subconscious():
        return None
    anneal_dir = pathlib.Path(a.AGENT_DIR) / "anneal"
    pdir = anneal_dir / "proposals"
    if not ((pdir.is_dir() and any(pdir.glob("*.json"))) or (anneal_dir / "events.jsonl").exists() or (anneal_dir / "ledger.json").exists()):
        return None
    anneal_path = pathlib.Path(a.__file__).resolve().parent / "opt" / "anneal.py"
    if not anneal_path.exists():
        return None
    try:
        mod = sys.modules.get("_attobot_anneal") or a._load_module("_attobot_anneal", anneal_path)
        sys.modules["_attobot_anneal"] = mod
        return mod.run_pass(a.AGENT_DIR, memory_limit=a.CFG["memory_limit"])
    except Exception as e:
        a.life(f"[anneal error] {e}")
        return None


def spent(messages):  # a wake already past its budget closes with its cap line and waits for the next digest
    if not (cap := round_cap(messages)):
        return False
    if not messages or messages[-1].get("role") != "assistant" or messages[-1].get("tool_calls"):
        a.append_msg(cap, agent_dir=a.AGENT_DIR)
    return True


def after_turn():
    """A settled turn: compact an idle subconscious, run the annealing pass; True if either left a turn owed."""
    compact_subconscious()
    run_anneal()
    after = a.load_messages()
    return bool(after) and (after[-1].get("role") != "assistant" or bool(after[-1].get("tool_calls")))


def next_trigger(queued, is_idle):  # idle takes the oldest queued trigger; mid tool loop only a loop_break nudge preempts
    for cand in queued:
        try:
            m = json.loads(cand.read_text())
        except Exception:
            continue
        body = a._unwrap_sys_msg(m.get("content") or "")
        if is_idle or (body.startswith("[trigger subconscious-") and "[loop_break]" in body):
            return cand, m
    return None, None


def trigger_cmd(name, cmd):  # computed condition: stdout fires the trigger; a failing command fires with its error
    try:
        res = subprocess.run(cmd, shell=True, executable=BASH, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
        if not res.returncode:
            return a.clip(res.stdout.strip())
        err = (res.stderr or res.stdout).strip()
        msg, data = a.clip(f"(cmd exit {res.returncode}: {err})" if err else f"(cmd exit {res.returncode})"), {"returncode": res.returncode, "stderr": err[:500]}
    except Exception as e:
        msg, data = f"(cmd error: {e})", {"error": str(e)[:500]}
    a.life(f"[trigger cmd error] {name}: {msg}")
    log_event("trigger_cmd_error", {"trigger": name, **data})
    return msg


def exec_stash_directive(arg):
    path = f"{a.AGENT_DIR}/messages.jsonl"
    with a._message_file(path) as f:
        lines = f.read().splitlines()
    n = len(lines)
    at = next((i for i, ln in enumerate(lines) if a._msg(ln).get("role") == "user" and a._stash_directive_arg(a._msg(ln).get("content") or "") is not None), None)
    p = arg.split() if arg else []
    try:  # the directive leaves in its stash's own rewrite: in flight until then, never replayed after
        if arg == "all" and n > 1:
            a.stash_messages({"start": 1, "end": n}, skip=at)
        elif len(p) == 2 and p[0].isdigit() and p[1].isdigit():
            a.stash_messages({"start": int(p[0]), "end": int(p[1])}, skip=at)
        else:
            a.stash_messages({}, skip=at)
    finally:  # a stash that did not land drops its own directive, and only it
        with a._message_file(path) as f:
            current = f.read().splitlines()
            if at is not None and current[:n] == lines:
                a._rewrite_messages(f, "".join(ln + "\n" for ln in current[:at] + current[at + 1:]))
    a.life(f"[stash directive] {arg or 'default'}")
