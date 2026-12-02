#!/usr/bin/env python3
"""Minimal agent."""
import base64, contextlib, fcntl, glob, hashlib, importlib.util, json, mimetypes, os, pathlib, pwd, re, requests, shlex, shutil, signal, subprocess, sys, threading, time
sys.modules.setdefault("agent", sys.modules[__name__])

AGENT_DIR = sys.argv[1] if len(sys.argv) > 1 else "agent"
BLOB_DIR = f"{AGENT_DIR}/blobs"

CFG = { # defaults
    "model": "deepseek-v4-pro",
    "api_base": "https://api.deepseek.com/v1",
    "telegram_api_base": "https://api.telegram.org",
    "temperature": 1.0,
    "reasoning_effort": "medium",
    "context_tokens": 100000,
    "multimodal_support": False,
    "provider": "",
    "opt": [],
    "life_tail": 50,
    "memory_limit": 10000,
    "tool_timeout": 30,
    "trigger_tick": 30,
    "inbox_tick": 2,
    "inbox_preview": 1000,
    "chat_msg_max": 4000,
    "tool_output_limit": 5000,
    "subconscious_compact_lines": 40,
    "subconscious_compact_chars": 40000,
}

_BASH = "/bin/bash" if os.path.exists("/bin/bash") else None

def _is_subconscious(agent_dir=None):
    return pathlib.Path(agent_dir or AGENT_DIR).resolve().name == "subconscious"

def _log_anneal_event(kind, data, agent_dir=None):
    try:
        path = pathlib.Path(agent_dir or AGENT_DIR) / "anneal" / "events.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write(json.dumps({"ts": time.time(), "kind": kind, **data}) + "\n")
    except Exception:
        pass

_shutdown = threading.Event()
_children = set()
_children_lock = threading.Lock()

SYS_MSG = re.compile(r"<system-message>.*</system-message>", re.DOTALL)

def _unwrap_sys_msg(content):
    if SYS_MSG.fullmatch(content):
        return content[len("<system-message>"):-len("</system-message>")]
    return content

def life(event, agent_dir=None):
    agent_dir = agent_dir or AGENT_DIR
    if not isinstance(event, str):
        event = repr(event)
    for key in ("api_key", "telegram_token"):
        if secret := CFG.get(key):
            event = event.replace(str(secret), "[redacted]")
    event = event.replace("\n", "\\n")
    if len(event) > 200:
        event = f"{event[:100]}…{event[-100:]}"
    with open(f"{agent_dir}/LIFE.md", "a") as f:
        f.write(f"[{time.strftime('%Y%m%dT%H%M%S')}] {event}\n")

def _msg(line):
    try: m = json.loads(line)
    except Exception: return {}
    return m if isinstance(m, dict) else {}

def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

def _recover_messages(file):
    journal = pathlib.Path(file.name).with_name('.' + pathlib.Path(file.name).name + '.rewrite')
    if journal.exists():
        content = journal.read_text()
        file.seek(0); file.truncate()
        file.write(content)
        file.flush()
        os.fsync(file.fileno())
        journal.unlink()
        _sync_directory(journal.parent)
        file.seek(0)

@contextlib.contextmanager
def _message_file(path, mode='r+'):
    with open(path, mode) as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        _recover_messages(file)
        yield file

def _rewrite_messages(file, content):
    journal = pathlib.Path(file.name).with_name('.' + pathlib.Path(file.name).name + '.rewrite')
    temporary = journal.with_name(journal.name + '.' + os.urandom(8).hex() + '.tmp')
    with open(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'w') as output:
        output.write(content)
        output.flush()
        os.fsync(output.fileno())
    temporary.replace(journal)
    _sync_directory(journal.parent)
    _recover_messages(file)

_BURST_PREFIXES = ("[start]", "[retry", "[llm retry")

def _is_burst_msg(m):
    if m.get("role") != "user":
        return False
    content = m.get("content")
    return isinstance(content, str) and _unwrap_sys_msg(content).startswith(_BURST_PREFIXES)

def _collapse_bursts(msgs):
    out, i = [], 0
    while i < len(msgs):
        if not _is_burst_msg(msgs[i]):
            out.append(msgs[i])
            i += 1
            continue
        j = i + 1
        while j < len(msgs) and _is_burst_msg(msgs[j]):
            j += 1
        if j - i == 1:
            out.append(msgs[i])
        else:
            last = dict(msgs[j - 1])
            body = _unwrap_sys_msg(last["content"])
            note = f"{body} ({j - i - 1} earlier collapsed)"
            last["content"] = f"<system-message>{note}</system-message>" if SYS_MSG.fullmatch(last["content"]) else note
            out.append(last)
        i = j
    return out

def load_messages(): # Loads and heals messages.jsonl by dropping malformed lines and invalid tool-call blocks.
    with _message_file(f"{AGENT_DIR}/messages.jsonl") as f:
        content = f.read()
        msgs = []
        for line in content.splitlines():
            try:
                m = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(m, dict) and "role" in m:
                msgs.append(m)
        out, i = [], 0
        while i < len(msgs):
            m = msgs[i]
            if m.get("role") != "assistant" or not m.get("tool_calls"):
                if m.get("role") != "tool":
                    out.append(m)
                i += 1
                continue
            j = i + 1
            while j < len(msgs) and msgs[j].get("role") == "tool":
                j += 1
            calls = m["tool_calls"]
            valid = isinstance(calls, list) and all(
                isinstance(tc, dict) and isinstance(tc.get("id"), str) and tc["id"]
                and isinstance(tc.get("function"), dict)
                and isinstance(tc["function"].get("name"), str)
                and isinstance(tc["function"].get("arguments"), str) for tc in calls)
            need = [tc["id"] for tc in calls] if valid else []
            got = [t.get("tool_call_id") for t in msgs[i + 1:j]]
            if need and len(set(need)) == len(need) and len(got) == len(need) and all(cid in got for cid in need):
                out.extend(msgs[i:j])
            i = j
        out = _collapse_bursts(out)
        healed = "".join(json.dumps(m) + "\n" for m in out)
        if healed != content:
            _rewrite_messages(f, healed)
        return out

def _msg_summary(m):
    role = m.get("role", "?")
    if role == "assistant" and m.get("tool_calls"):
        calls = ", ".join(
            f"{tc['function']['name']}({tc['function'].get('arguments', '')})"
            for tc in m["tool_calls"]
        )
        content = m.get("content") or ""
        return f"assistant {calls}" + (f" {content}" if content else "")
    if role == "tool":
        return f"tool {m.get('tool_call_id', '?')}: {m.get('content', '')}"
    return f"{role}: {m.get('content', '')}"

def append_msg(m, agent_dir=AGENT_DIR):
    msgs = m if isinstance(m, list) else [m]
    with _message_file(f"{agent_dir}/messages.jsonl", "a") as f:
        for msg in msgs:
            f.write(json.dumps(msg) + "\n")
        f.flush()
        os.fsync(f.fileno())
    for msg in msgs:
        life(_msg_summary(msg), agent_dir)

class GenerationLimitError(RuntimeError):
    pass


class FatalLLMError(SystemExit):
    def __init__(self, status, data):
        super().__init__(78)
        self.detail = f"fatal llm error {status}: {data}"
        text = str(data).lower()
        self.context_error = status in (400, 413, 422) and any(k in text for k in (
            "context_length_exceeded", "context window", "context length", "maximum context",
            "prompt is too long", "input is too long", "too many tokens"))

    def __str__(self):
        return self.detail


def llm_response(response):
    try:
        data = response.json()
    except ValueError:
        data = {"error": "non-JSON response"}
    status = response.status_code
    if 400 <= status < 500 and status not in (402, 408, 409, 429):
        raise FatalLLMError(status, data)
    if not 200 <= status < 300 or not isinstance(data, dict):
        raise RuntimeError(f"llm error {status}: {data}")
    return data


def _default_chat(messages, tools):
    body = {
        "model": CFG["model"],
        "messages": [{k: v for k, v in message.items() if k != "provider_state"} for message in messages],
        "temperature": CFG["temperature"],
    }
    if CFG["reasoning_effort"]:
        body["reasoning_effort"] = CFG["reasoning_effort"]
    if tools:
        body["tools"] = tools
    r = requests.post(f"{CFG['api_base']}/chat/completions",
        headers={"Authorization": f"Bearer {CFG['api_key']}"},
        json=body, timeout=600)  # long reasoning generations exceed 120s; timing out mid-generation = retry forever
    data = llm_response(r)
    if not data.get("choices"):
        raise RuntimeError(f"{r.status_code}: {data}")
    return data["choices"][0]["message"]

llm = _default_chat

def llm_w_retry(messages, tools=None):
    delay = 1
    last_err = None
    while True:
        try:
            return llm(messages, tools)
        except GenerationLimitError:
            raise
        except Exception as e:
            err = str(e)
            if err != last_err:
                life(f"[llm retry in {delay}s] {err}")
                last_err = err
            time.sleep(delay)
            delay = min(delay * 2, 900)

_TG_MEDIA = {ext: (f"send{kind}", kind.lower()) for kind, exts in {"Photo": "jpg jpeg png gif webp", "Video": "mp4 mov webm", "Voice": "ogg", "Audio": "mp3 m4a wav"}.items() for ext in exts.split()}

def _tg_send(endpoint, payload, files=None, cfg=None, quiet=False):
    cfg = cfg or CFG
    payload = {"chat_id": cfg["telegram_chat_id"], **payload}
    if cfg.get("telegram_thread_id"):
        payload["message_thread_id"] = cfg["telegram_thread_id"]
    base = cfg.get("telegram_api_base", "https://api.telegram.org")
    r = requests.post(f"{base}/bot{cfg['telegram_token']}/{endpoint}",
                      data=payload, files=files, timeout=60)
    data = r.json()
    if not data.get("ok"):
        if not quiet:
            life(f"[telegram send error] {data}")
        return f"telegram error: {data.get('description', data)}"
    return None

def _send_md(chunk):  # telegram renders legacy Markdown itself; unbalanced */_/` -> resend plain
    # md attempt is quiet: a parse rejection is expected, not an error — only the fallback's failure is real
    return _tg_send("sendMessage", {"text": chunk, "parse_mode": "Markdown"}, quiet=True) and _tg_send("sendMessage", {"text": chunk})

def send_text(text):
    if not CFG.get("telegram_token"):
        return "no chat configured"
    errors = [err for i in range(0, len(text), CFG["chat_msg_max"])
              if (err := _send_md(text[i:i+CFG['chat_msg_max']]))]
    return errors[0] if errors else "sent"

def send_attachment(args):
    if not CFG.get("telegram_token"):
        return "no chat configured"
    if not (path := args.get("path")):
        return "error: SEND_ATTACHMENT requires path; text-only chat replies are automatic"
    text = args.get("text", "")
    ext = pathlib.Path(path).suffix.lower().lstrip(".")
    endpoint, field = _TG_MEDIA.get(ext, ("sendDocument", "document"))
    with open(path, "rb") as f:
        err = _tg_send(endpoint, {"caption": text[:1024]}, files={field: f})
    return err or f"sent {field} {path}"

def stash(content):
    h = hashlib.sha256(content.encode()).hexdigest()[:12]
    pathlib.Path(f"{BLOB_DIR}/{h}").write_text(content)
    return f"[stash {h}]"

def clip(s):
    if not isinstance(s, str) or len(s) <= CFG["tool_output_limit"]:
        return s
    h = CFG["tool_output_limit"] // 2
    return f"{s[:h]}\n... {len(s) - 2*h} chars truncated, {stash(s)} ...\n{s[-h:]}"

# Single-writer fences: state with exactly one writer, which no tool call may overwrite or delete.
def _primary_dir():
    if _is_subconscious():
        return pathlib.Path(CFG.get("primary_dir") or pathlib.Path(AGENT_DIR).resolve().parent / "agent").resolve()
    return pathlib.Path(AGENT_DIR).resolve()

def _memory_managed(agent_dir):  # opt/anneal.py renders MEMORY.md once its ledger (or an older units.json) holds units
    try:
        if any(k.startswith("unit:") for k in json.loads((agent_dir / "anneal" / "ledger.json").read_text())):
            return True
    except Exception:
        pass
    try:
        return bool(json.loads((agent_dir / "anneal" / "units.json").read_text()))
    except Exception:
        return False

def _fenced(path):
    p, primary, own = pathlib.Path(path).resolve(), _primary_dir(), pathlib.Path(AGENT_DIR).resolve()
    if any(p.is_relative_to(d / "anneal") for d in (primary, own)) or (p == primary / "MEMORY.md" and (_is_subconscious() or _memory_managed(primary))):
        return (f"error: {path} has a single writer (opt/anneal.py; proposals only through PROPOSE), so direct writes are fenced. "
                "Use PROPOSE(locus, op, target, diff, rationale, regime) instead: the annealing pass tests the change before it ships"
                + ("." if "PROPOSE" in TOOL_FNS else ' (enable it by adding "tools/propose" to "opt" in config.json).'))
    if _is_subconscious() and (p == own / "triggers" or (p.parent == own / "triggers" and p.suffix == ".json")):
        return f"error: {path} holds your own wake triggers; the harness owns them (single-writer fence), so they cannot be overwritten or deleted."
    return None

_BASH_WRITERS = ("rm", "unlink", "shred", "truncate", "touch", "tee")

def _copy_targets(name, words, at):  # cp/mv/install/ln write dest and, inside it, each source's name (--parents: its path; -T: its entries)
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

def _bash_fenced(cmd):  # lightweight, fail-closed: redirect targets and the file operands of common writers, resolved against every dir a `cd` may have left the shell in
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
            elif name in _BASH_WRITERS or (name in ("sed", "perl") and any(w.startswith("-i") or w.startswith("--in-place") for w in words)):
                targets += [q for w in args for q in at(w)]
            elif name in ("cp", "mv", "install", "ln"):
                targets += _copy_targets(name, words, at)
            elif name == "dd":
                targets += [q for w in args if w.startswith("of=") for q in at(w[3:])]
            if ">" in t and i + 1 < len(toks):
                targets += at(toks[i + 1])
            words = []
    return next((err for t in targets for g in (glob.glob(t) or [t]) if (err := _fenced(g))), None)

def read_file(args):
    path = args["path"]
    try:
        resolved = pathlib.Path(path).resolve()
        blob_roots = {pathlib.Path(BLOB_DIR).resolve(), (pathlib.Path(AGENT_DIR) / "blobs").resolve()}
        if resolved.parent in blob_roots and resolved.is_file():
            _log_anneal_event("blob_lookup", {"hash": resolved.name, "path": str(path)})
    except Exception:
        pass
    if pathlib.Path(path).suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".webp"} and CFG["multimodal_support"]:
        mime = mimetypes.guess_type(path)[0] or "application/octet-stream"
        b64 = base64.b64encode(open(path, "rb").read()).decode()
        return [{"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}]
    return "\n".join(f"{i+1}\t{line}" for i, line in enumerate(open(path).read().splitlines()))

def write_file(args):
    path = args["path"]
    if err := _fenced(path):
        return err
    open(path, "w").write(args["content"])
    return f"wrote {path} ({len(args['content'])} chars)"

def edit_file(args):
    path, old, new = args["path"], args["old"], args["new"]
    if err := _fenced(path):
        return err
    text = open(path).read()
    count = text.count(old)
    if not args.get("replace_all") and count != 1:
        return f"error: OLD must appear exactly once in {path} (found {count}; pass replace_all to replace every occurrence)"
    if count == 0:
        return f"error: OLD not found in {path}"
    open(path, "w").write(text.replace(old, new))
    return f"edited {path}" + (f" ({count} replacements)" if args.get("replace_all") else "")

def bash(args):
    if err := _bash_fenced(args["cmd"]):
        return err
    return subprocess.Popen(args["cmd"], shell=True, executable=_BASH, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

def search(args):
    from ddgs import DDGS
    n = min(args.get("n", 5), 10)
    try:
        results = list(DDGS().text(args["query"], max_results=n))
        return "\n\n".join(f"{i+1}. {r['title']}\n   {r['href']}\n   {r['body']}" for i, r in enumerate(results)) or "(no results)"
    except Exception as e:
        return f"search error: {e}"

def web_fetch(args):
    from markdownify import markdownify
    url = args["url"]
    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        r.raise_for_status()
        return markdownify(r.text, heading_style="ATX", strip=["script", "style"]).strip()
    except Exception as e:
        return f"fetch error: {e}"

_TOOL_MARKUP_BLOCKS = re.compile(
    r"<(?:antml:)?(?:tool_call|function_calls|invoke|tool_use)\b[^>]*>.*?</(?:antml:)?(?:tool_call|function_calls|invoke|tool_use)>"
    r"|<\|tool_calls?_section_begin\|>.*?(?:<\|tool_calls?_section_end\|>|$)"
    r"|<\|tool_call_begin\|>.*?(?:<\|tool_call_end\|>|$)"
    r"|<｜DSML｜[^>]*>.*?(?:</｜DSML｜[^>]*>|$)"
    r"|<｜tool▁calls▁begin｜>.*?(?:<｜tool▁calls▁end｜>|$)",
    re.DOTALL | re.IGNORECASE,
)
_TOOL_MARKUP_TAGS = re.compile(r"</?(?:antml:)?(?:tool_call|function_calls|invoke|parameter|tool_use|｜DSML｜[^>]*)[^>]*>", re.IGNORECASE)

def _sanitize_summary(text):
    raw = (text or "").strip()
    cleaned = _TOOL_MARKUP_BLOCKS.sub("", raw)
    cleaned = _TOOL_MARKUP_TAGS.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if cleaned != raw:
        life("[stash summary sanitized]")
    if not cleaned:
        return "(summary unavailable)"
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict) and ("tool_calls" in parsed or ("name" in parsed and "arguments" in parsed)):
            life("[stash summary sanitized]")
            return "(summary unavailable)"
    except ValueError:
        pass
    return cleaned

def stash_messages(args, skip=None):  # skip: the row of the directive being run, which leaves in this rewrite unarchived
    path = args.get("path") or f"{AGENT_DIR}/messages.jsonl"
    with _message_file(path) as f:
        lines = f.read().splitlines()
    n = len(lines)
    at = lines.index(skip) if skip in lines else None
    keep = lambda rows, i0: [r for i, r in enumerate(rows, i0) if i != at]

    if "start" in args and "end" in args:
        s, e = int(args["start"]) - 1, int(args["end"])
        if s < 0 or e > n or s >= e:
            return f"error: invalid range start={args['start']} end={args['end']} (file has {n} lines)"
    else:
        s, e = n // 4, (3 * n) // 4

    while s < n and _msg(lines[s]).get("role") == "tool":
        s += 1
    while e < n and _msg(lines[e]).get("role") == "tool":
        e += 1
    if s >= e:
        return "nothing safe to stash"

    rows = keep(lines[s:e], s)
    target = "\n".join(rows)
    try:
        response = llm(
            [{"role": "user", "content": "Summarize this conversation segment in 1 paragraph. Be terse, factual. Plain text only; do not emit tool calls or XML/JSON markup.\n\n" + target}],
            None,
        )
        summary = _sanitize_summary(response.get("content") or "")
    except (Exception, SystemExit) as exc:  # incl. SystemExit from a fatal 4xx — a failed summary must never abort the stash
        if _shutdown.is_set():
            raise
        life(f"[stash summary failed] {exc}")
        summary = "(summary unavailable)"
    marker = stash(target)
    count = len(rows)
    placeholder = json.dumps({"role": "user", "content": f"<system-message>\n{count} lines stashed to {marker}. \nsummary: {summary}</system-message>"})
    if len(placeholder) >= len(target):
        placeholder = json.dumps({"role": "user", "content": f"<system-message>{count} lines stashed to {marker}</system-message>"})
    if len(placeholder) >= len(target):
        return "nothing safe to stash: replacement would not reduce context"

    with _message_file(path) as f:
        current = f.read().splitlines()
        if current[:n] != lines:
            return "stash failed because target range no longer in file (file was modified)"
        _rewrite_messages(f, "\n".join(keep(current[:s], 0) + [placeholder] + keep(current[e:], e)) + "\n")
    return f"{count} lines stashed to {marker}"

TOOLS = [
    ("SEND_ATTACHMENT", send_attachment, "Send a file to your Telegram topic (photo for images, voice for .ogg, video for .mp4, audio for .mp3/.m4a/.wav, document otherwise). `text` is an optional caption (capped at 1024 chars). For a plain text message, do NOT use this — just write a normal assistant reply.",
        {"type": "object", "properties": {"path": {"type": "string"}, "text": {"type": "string"}}, "required": ["path"]}),
    ("READ_FILE", read_file, "Read a file.",
        {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}),
    ("WRITE_FILE", write_file, "Overwrite a file.",
        {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}),
    ("EDIT_FILE", edit_file, "Replace OLD with NEW in a file. Default: OLD must appear exactly once. Pass replace_all=true to replace every occurrence.",
        {"type": "object", "properties": {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}, "replace_all": {"type": "boolean"}}, "required": ["path", "old", "new"]}),
    ("BASH", bash, "Run a shell command.",
        {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}),
    ("SEARCH", search, "Search the web via DuckDuckGo. Returns title, URL, and snippet for up to 10 results.",
        {"type": "object", "properties": {"query": {"type": "string"}, "n": {"type": "integer"}}, "required": ["query"]}),
    ("WEB_FETCH", web_fetch, "Fetch and extract text from a URL.",
        {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}),
    ("STASH", lambda args: stash(args["content"]), "Save text to a blob, return [stash <hash>].",
        {"type": "object", "properties": {"content": {"type": "string"}}, "required": ["content"]}),
    ("STASH_MESSAGES", stash_messages, "Collapse a line range of a messages.jsonl (default: your own, middle half) into one [stash <hash>] line with an LLM summary. 1-indexed, end inclusive, snapped to turn boundaries. Line numbers shift afterwards — re-read, or stash bottom-up.",
        {"type": "object", "properties": {"path": {"type": "string"}, "start": {"type": "integer"}, "end": {"type": "integer"}}}),
]
TOOL_FNS = {n: f for n, f, _, _ in TOOLS}
TOOL_SCHEMAS = [{"type": "function", "function": {"name": n, "description": d, "parameters": p}} for n, _, d, p in TOOLS]

def _resolve_tool(name, args):
    canonical = name
    if canonical not in TOOL_FNS:
        lower_map = {k.lower(): k for k in TOOL_FNS}
        if name.lower() not in lower_map:
            raise KeyError(name)
        canonical = lower_map[name.lower()]
    if isinstance(args, dict) and canonical == "BASH" and "cmd" not in args and "command" in args:
        args = {**args, "cmd": args["command"]}
    return canonical, TOOL_FNS[canonical], args

def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def load_agent_tools():
    for path in sorted(pathlib.Path(f"{AGENT_DIR}/tools").glob("*.py")):
        try:
            mod = _load_module(path.stem, path)
            TOOL_FNS[mod.NAME] = mod.run
            TOOL_SCHEMAS.append({"type": "function", "function": {
                "name": mod.NAME, "description": mod.DESCRIPTION, "parameters": mod.PARAMETERS}})
        except Exception as e:
            life(f"[tool load failed] {path.name}: {e}")

# ---------- background tool wrapper ----------

def bg_run(name, args, tool_call_id, tool_fn):
    bg_id = hashlib.sha256(f"{tool_call_id}{time.time()}".encode()).hexdigest()[:8]
    bg_dir = pathlib.Path(f"{AGENT_DIR}/bg")
    bg_dir.mkdir(parents=True, exist_ok=True)
    holder = {"result": None, "done": False, "pid": None}

    def work():
        try:
            r = tool_fn(args)
            if hasattr(r, "pid") and hasattr(r, "communicate"):
                holder["pid"] = r.pid
                out, _ = r.communicate()
                holder["result"] = clip(out or f"(exit {r.returncode})")
            else:
                holder["result"] = clip(r)
        except Exception as e:
            holder["result"] = f"error: {e}"
            _log_anneal_event("tool_error", {"error_type": name, "error": str(e)[:300]})
        finally:
            holder["done"] = True

    t = threading.Thread(target=work, daemon=True)
    t.start()
    t.join(CFG["tool_timeout"])
    if holder["done"]:
        return holder["result"]

    json_path = bg_dir / f"{bg_id}.json"
    json_path.write_text(json.dumps({
        "name": name, "tool_call_id": tool_call_id,
        "pid": holder.get("pid"), "started": time.time(),
    }))

    def emit():
        t.join()  # run to completion; the bg json holds the pid if the agent wants it dead sooner
        append_msg({"role": "user", "content": f"<system-message>[bg {bg_id} done, tc:{tool_call_id}] {holder['result']}</system-message>"})
        try: json_path.unlink()
        except Exception: pass

    threading.Thread(target=emit, daemon=True).start()
    pid_info = f" (pid {holder['pid']})" if holder.get("pid") else ""
    return f"[backgrounded bg/{bg_id}{pid_info} — see {AGENT_DIR}/bg/{bg_id}.json; kill the pid to stop it]"

# ---------- channels ----------

def start_chat():
    token = CFG["telegram_token"]
    base = CFG.get("telegram_api_base", "https://api.telegram.org")
    locked_cid = str(CFG["telegram_chat_id"])
    locked_tid = str(CFG["telegram_thread_id"]) if CFG.get("telegram_thread_id") is not None else None
    poll_offset = pathlib.Path(f"{AGENT_DIR}/tg_poll.offset")

    def poll_in():
        try: offset = int(poll_offset.read_text())
        except (FileNotFoundError, ValueError): offset = 0
        while True:
            try:
                r = requests.post(f"{base}/bot{token}/getUpdates",
                                  data={"offset": offset, "timeout": 25}, timeout=45)
                data = r.json()
                if not data.get("ok"):
                    raise RuntimeError(f"getUpdates failed: {data}")
                updates = data.get("result") or []
                for u in updates:
                    if u["update_id"] < offset:
                        continue
                    msg = u.get("message") or {}
                    msg_cid = str((msg.get("chat") or {}).get("id") or "")
                    tid_raw = msg.get("message_thread_id")
                    msg_tid = str(tid_raw) if tid_raw is not None else None
                    if msg_cid != locked_cid or msg_tid != locked_tid:
                        offset = u["update_id"] + 1
                        poll_offset.write_text(str(offset))
                        continue  # not our chat/topic — drop silently (no bus, no LIFE)
                    if msg.get("photo"):
                        file_id = max(msg["photo"], key=lambda p: p.get("file_size", 0))["file_id"]
                    else:
                        file_id = next((msg[k]["file_id"] for k in ("document", "voice", "video", "audio") if msg.get(k)), None)
                    body = msg.get("text") or ""
                    if file_id:
                        meta = requests.get(f"{base}/bot{token}/getFile",
                                            params={"file_id": file_id}, timeout=30).json()
                        rel = meta["result"]["file_path"]
                        download = requests.get(f"{base}/file/bot{token}/{rel}", timeout=60)
                        download.raise_for_status()
                        blob = download.content
                        inbound = pathlib.Path(f"{AGENT_DIR}/inbound")
                        inbound.mkdir(parents=True, exist_ok=True)
                        save = inbound / f"{u['update_id']}_{rel.rsplit('/', 1)[-1]}"
                        save.write_bytes(blob)
                        caption = msg.get("caption") or ""
                        body = f"(file: {save})" + (f" {caption}" if caption else "")
                    if body:
                        append_msg({"role": "user", "content": f"[telegram {u['update_id']}] {body}"})
                    offset = u["update_id"] + 1
                    poll_offset.write_text(str(offset))
                    if mid := msg.get("message_id"):
                        try:
                            requests.post(f"{base}/bot{token}/setMessageReaction",
                                json={"chat_id": locked_cid, "message_id": mid,
                                      "reaction": [{"type":"emoji","emoji":"👀"}]}, timeout=10)
                        except Exception: pass
            except Exception as e:
                life(f"[chat error] {e}")  # transient channel hiccup — log only, don't wake
                time.sleep(5)

    threading.Thread(target=poll_in, daemon=True, name="chat-poll").start()

_trigger_queue_lock = threading.Lock()

def _queue_trigger(message):
    directory = pathlib.Path(AGENT_DIR) / "trigger-queue"
    directory.mkdir(exist_ok=True)
    _sync_directory(directory.parent)
    path = directory / f"{time.time_ns():020d}-{os.urandom(8).hex()}.json"
    temporary = path.with_suffix(".tmp")
    with temporary.open("x") as file:
        json.dump(message, file)
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)
    _sync_directory(directory)

def _flush_trigger_over_idle():
    path = f"{AGENT_DIR}/messages.jsonl"
    try:
        with _message_file(path) as f:
            lines = f.read().splitlines()
            last = _msg(lines[-1]) if lines else {}
            is_idle = (not lines) or (last.get("role") == "assistant" and not last.get("tool_calls"))
            is_after_tool = bool(lines) and last.get("role") == "tool"
            if not is_idle and not is_after_tool:
                return
            with _trigger_queue_lock:
                queued = sorted((pathlib.Path(AGENT_DIR) / "trigger-queue").glob("*.json"))
                pending, m = None, None
                for cand in queued:
                    try:
                        cm = json.loads(cand.read_text())
                    except Exception:
                        continue
                    if is_idle:
                        pending, m = cand, cm
                        break
                    body = _unwrap_sys_msg(cm.get("content") or "")
                    if body.startswith("[trigger subconscious-") and "[loop_break]" in body:
                        pending, m = cand, cm
                        break
                if pending is None:
                    return
                if is_idle and len(lines) >= 2 and _unwrap_sys_msg(_msg(lines[-2]).get("content") or "").startswith("[trigger "):
                    lines = lines[:-2]
                lines.append(json.dumps(m))
                _rewrite_messages(f, "\n".join(lines) + "\n")
                pending.unlink()
                _sync_directory(pending.parent)
    except FileNotFoundError:
        return
    life(_msg_summary(m))

def start_triggers():
    triggers_dir = pathlib.Path(f"{AGENT_DIR}/triggers")
    triggers_dir.mkdir(parents=True, exist_ok=True)
    heartbeat = triggers_dir / "heartbeat.json"
    if not heartbeat.exists() and not _is_subconscious():
        heartbeat.write_text(json.dumps({"next": time.time() + 225, "repeat_s": 225, "cap": 3600, "message": "Check your latest state to see if there's work, and then pick something worthwhile to do. If there is genuinely nothing to do, reply immediately to this trigger with a simple text message; the harness will interpret this as an idle and backoff the heartbeat interval."}))

    def loop():
        while True:
            try:
                ts = time.time()
                for f in triggers_dir.glob("*.json"):
                    try: job = json.loads(f.read_text())
                    except Exception: continue
                    if job.get("next", 0 if "watch" in job or "cmd" in job else float("inf")) > ts: continue
                    if w := job.get("watch"):  # fire on file change; repeat_s = cooldown
                        try: h = hashlib.sha256(open(w, "rb").read()).hexdigest()
                        except OSError: continue
                        if h == job.get("seen"): continue
                        job["seen"] = h
                    msg = job.get("message", "")
                    if c := job.get("cmd"):  # computed condition: fire with stdout; no output = no fire
                        try:
                            res = subprocess.run(c, shell=True, executable=_BASH, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
                            if res.returncode != 0:
                                err = (res.stderr or res.stdout).strip()
                                msg = clip(f"(cmd exit {res.returncode}: {err})" if err else f"(cmd exit {res.returncode})")
                                life(f"[trigger cmd error] {f.stem}: {msg}")
                                _log_anneal_event("trigger_cmd_error", {"trigger": f.stem, "returncode": res.returncode, "stderr": err[:500]})
                            else:
                                msg = clip(res.stdout.strip())
                        except Exception as e:
                            msg = f"(cmd error: {e})"
                            life(f"[trigger cmd error] {f.stem}: {msg}")
                            _log_anneal_event("trigger_cmd_error", {"trigger": f.stem, "error": str(e)[:500]})
                        if not msg:
                            if job.get("repeat_s"): job["next"] = ts + job["repeat_s"]
                            f.write_text(json.dumps(job))
                            continue
                    one_shot = not (job.get("repeat_s") or job.get("watch"))
                    content = f"[trigger {f.stem}] {msg}"
                    with _trigger_queue_lock:
                        _queue_trigger({"role": "user", "content": f"<system-message>{content}</system-message>"})
                        if one_shot:
                            f.unlink()
                        else:
                            if job.get("repeat_s"):
                                job["next"] = ts + job["repeat_s"]
                            f.write_text(json.dumps(job))
                    if f.stem.startswith("escalate-"):  # only explicit escalations mirror to operator Telegram; subconscious-* stays private
                        send_text(content)
            except Exception as e:
                life(f"[trigger error] {e}")  # log only, don't wake
            _flush_trigger_over_idle()
            time.sleep(CFG["trigger_tick"])

    threading.Thread(target=loop, daemon=True, name="triggers").start()

def start_inbox():
    inbox = pathlib.Path(f"{AGENT_DIR}/mail_inbox")
    inbox.mkdir(parents=True, exist_ok=True)

    def deliver(drop):
        sender = pwd.getpwuid(drop.stat().st_uid).pw_name
        text = drop.read_bytes()[:CFG["inbox_preview"] * 4].decode("utf-8", errors="replace")[:CFG["inbox_preview"]]
        append_msg({"role": "user", "content": f"[mail from {sender}] {drop.name}\n{text}"})
        send_text(f"mail from {sender}\n{text}")

    def watch():
        done = inbox / "processed"
        while True:
            try:
                done.mkdir(exist_ok=True)
                for f in sorted(inbox.iterdir()):
                    if not (f.is_file() and not f.name.startswith(".")):
                        continue
                    try:
                        deliver(f)
                        f.rename(done / f.name)  # delivered exactly once; survives restarts
                    except Exception as e:
                        life(f"[inbox deliver error] {f.name}: {e}")
                        try: f.rename(done / f.name)  # move aside so a bad file can't block the rest
                        except Exception: pass
            except Exception as e:
                life(f"[inbox error] {e}")  # log only, don't wake
            time.sleep(CFG["inbox_tick"])

    threading.Thread(target=watch, daemon=True, name="inbox-poll").start()

def _stash_directive_arg(content):
    content = _unwrap_sys_msg(content)
    marker = "STASH_MESSAGE:"
    if marker not in content:
        return None
    head, _, tail = content.partition(marker)
    head = head.strip()
    if head and not (head.startswith("[trigger ") and head.endswith("]")):
        return None
    return tail.strip()

def _exec_stash_directive(arg):
    path = f"{AGENT_DIR}/messages.jsonl"
    with _message_file(path) as f:
        lines = f.read().splitlines()
    n = len(lines)
    row = next((ln for ln in lines if _msg(ln).get("role") == "user" and _stash_directive_arg(_msg(ln).get("content") or "") is not None), None)
    p = arg.split() if arg else []
    try:  # the directive leaves in its stash's own rewrite: in flight until then, never replayed after
        if arg == "all" and n > 1:
            stash_messages({"start": 1, "end": n}, skip=row)
        elif len(p) == 2 and p[0].isdigit() and p[1].isdigit():
            stash_messages({"start": int(p[0]), "end": int(p[1])}, skip=row)
        else:
            stash_messages({}, skip=row)
    finally:  # a stash that did not land drops its own directive, and only it
        with _message_file(path) as f:
            current = f.read().splitlines()
            if row is not None and current[:n] == lines:
                at = lines.index(row)
                _rewrite_messages(f, "".join(ln + "\n" for ln in current[:at] + current[at + 1:]))
    life(f"[stash directive] {arg or 'default'}")

# ---------- main loop ----------

def build_system():
    soul = pathlib.Path(f"{AGENT_DIR}/SOUL.md").read_text()
    harness = globals().get("_HARNESS_SRC") or (globals().update(_HARNESS_SRC=pathlib.Path(__file__).read_text()) or globals()["_HARNESS_SRC"])
    memory = pathlib.Path(f"{AGENT_DIR}/MEMORY.md").read_text()
    if len(memory) > CFG["memory_limit"]:
        h = CFG["memory_limit"] // 2
        memory = f"{memory[:h]}\n…\n{memory[-h:]}\n[WARNING: MEMORY.md is too large and partially omitted. Move detail into agent/memory/<name>.md files and keep one-line pointers here.]"
    sub = ""
    if not _is_subconscious() and (pathlib.Path(AGENT_DIR).resolve().parent / "subconscious").is_dir():
        sub = ("<subconscious>\nYou have a subconscious: a sibling agent in subconscious/ that reviews your stream and generates helpful system messages.</subconscious>\n\n")
    return (f"<soul>\n{soul}\n</soul>\n\n"
            f"<harness>\n{harness}\n</harness>\n\n"
            f"{sub}"
            f"<memory>\n{memory}\n</memory>")

def life_block():
    chunk = 65536
    with open(f"{AGENT_DIR}/LIFE.md", "rb") as f:
        size = f.seek(0, 2)
        f.seek(max(0, size - chunk))
        lines = f.read().decode("utf-8", errors="replace").splitlines(keepends=True)
    if size > chunk and lines:
        lines = lines[1:]
    tail = "".join(lines[-CFG["life_tail"]:])
    earlier = size - len(tail.encode())
    return (f"<life>\n[harness] the tail of your own LIFE.md, an append-only timestamped log of your history - captures context that may have been lost due to edits to your context window.\n"
            f"[{earlier} bytes earlier]\n{tail}</life>")

def _maybe_compact_subconscious():
    if not _is_subconscious():
        return False
    path = f"{AGENT_DIR}/messages.jsonl"
    try:
        with _message_file(path) as f:
            content = f.read()
    except FileNotFoundError:
        return False
    lines = content.splitlines()
    if len(lines) <= 2 or (len(lines) <= CFG["subconscious_compact_lines"] and len(content) <= CFG["subconscious_compact_chars"]):
        return False
    last = _msg(lines[-1])
    if last.get("role") != "assistant" or last.get("tool_calls"):
        return False
    res = stash_messages({"start": 1, "end": len(lines) - 1})
    if res[:1].isdigit():
        life(f"[silent compact] {res}")
        return True
    return False

def _maybe_run_anneal():
    if _is_subconscious():
        return None
    anneal_dir = pathlib.Path(AGENT_DIR) / "anneal"
    pdir = anneal_dir / "proposals"
    if not ((pdir.is_dir() and any(pdir.glob("*.json"))) or (anneal_dir / "events.jsonl").exists() or (anneal_dir / "ledger.json").exists()):
        return None
    anneal_path = pathlib.Path(__file__).resolve().parent / "opt" / "anneal.py"
    if not anneal_path.exists():
        return None
    try:
        mod = sys.modules.get("_attobot_anneal") or _load_module("_attobot_anneal", anneal_path)
        sys.modules["_attobot_anneal"] = mod
        return mod.run_pass(AGENT_DIR, memory_limit=CFG["memory_limit"])
    except Exception as e:
        life(f"[anneal error] {e}")
        return None

def fatal(message):
    life(message)
    print(message, file=sys.stderr)
    sys.exit(78)


def _wake_tail(messages):
    i = next(
        (
            i for i, m in reversed(list(enumerate(messages)))
            if m.get("role") == "user" and not _unwrap_sys_msg(m.get("content") or "").startswith("[bg ")
        ),
        None,
    )
    return (messages[i] if i is not None else None), (messages[i + 1:] if i is not None else messages)


def _wake_tool_rounds(messages):
    return sum(1 for m in _wake_tail(messages)[1] if m.get("role") == "assistant" and m.get("tool_calls"))


def _wake_budget(messages):
    """Cost parity: a wake may spend as many model rounds as the primary spent in the slice that woke it."""
    head = _wake_tail(messages)[0]
    found = re.search(r"\bbudget=(\d+)", _unwrap_sys_msg((head or {}).get("content") or ""))
    return max(1, int(found.group(1))) if found else 1


def _subconscious_round_cap_reached(messages, extra_rounds=0):
    if not _is_subconscious():
        return False
    return (_wake_tool_rounds(messages) + extra_rounds) >= _wake_budget(messages)


def _init_startup_state():
    path = pathlib.Path(f"{AGENT_DIR}/messages.jsonl")
    if _is_subconscious():
        with _message_file(str(path)) as f:
            content = f.read()
        lines = content.splitlines()
        msgs = [_msg(l) for l in lines if l]
        if not msgs or (msgs[-1].get("role") == "assistant" and not msgs[-1].get("tool_calls")):
            return hashlib.sha256(content.encode("utf-8")).hexdigest()
        return ""
    append_msg(
        {"role": "user", "content": f"<system-message>[start] multimodal_support={CFG['multimodal_support']} provider={CFG['provider'] or 'openai_compat'}</system-message>"},
        agent_dir=AGENT_DIR,
    )
    return ""  # force a first turn on startup


def main():
    config_path = pathlib.Path(f"{AGENT_DIR}/config.json")
    if not config_path.exists():
        fatal(f"missing {config_path} — provide config.json and SOUL.md before starting")
    if not pathlib.Path(f"{AGENT_DIR}/SOUL.md").exists():
        fatal(f"missing {AGENT_DIR}/SOUL.md — copy a soul template in")
    try:
        config = json.loads(config_path.read_text())
    except json.JSONDecodeError:
        fatal(f"{config_path} must contain valid JSON")
    if not isinstance(config, dict):
        fatal(f"{config_path} must contain an object")
    CFG.update(config)
    CFG["api_key"] = os.environ.get("ATTOBOT_API_KEY") or CFG.get("api_key")
    if not CFG.get("api_key"):
        fatal(f"{config_path} missing api_key; set ATTOBOT_API_KEY or configure api_key")
    if CFG.get("telegram_token") and not CFG.get("telegram_chat_id"):
        fatal(f"{config_path} has telegram_token but no telegram_chat_id")
    if not isinstance(CFG["opt"], list) or not all(isinstance(entry, str) for entry in CFG["opt"]):
        fatal(f"{config_path} opt must be a list of paths")
    if not CFG.get("telegram_token"):
        TOOL_FNS.pop("SEND_ATTACHMENT", None)
        TOOL_SCHEMAS[:] = [tool for tool in TOOL_SCHEMAS if tool["function"]["name"] != "SEND_ATTACHMENT"]
    if CFG["provider"] and f"providers/{CFG['provider']}" not in CFG["opt"]:
        CFG["opt"].append(f"providers/{CFG['provider']}")
    for entry in CFG["opt"]:
        src = pathlib.Path(__file__).resolve().parent / "opt" / f"{entry}.py"
        dst = pathlib.Path(f"{AGENT_DIR}/{entry}.py")
        if src.exists() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, dst)
    load_agent_tools()
    if CFG["provider"]:
        global llm
        try:
            llm = _load_module(f"provider_{CFG['provider']}", f"{AGENT_DIR}/providers/{CFG['provider']}.py").chat
        except Exception as e:
            life(f"[provider load failed] {e}")
            fatal("configured provider could not be loaded; check LIFE.md")
    pathlib.Path(f"{AGENT_DIR}/MEMORY.md").touch(exist_ok=True)
    pathlib.Path(f"{AGENT_DIR}/messages.jsonl").touch(exist_ok=True)
    for extra in sys.argv[2:]:  # extra agent dirs each get their own process
        threading.Thread(target=_respawn, args=(extra,), daemon=True, name=f"respawn-{extra}").start()
    if CFG.get("telegram_token"):  # no token → no chat channel; agent wakes on triggers/mail only
        start_chat()
    start_triggers()
    start_inbox()

    def file_hash():
        return hashlib.sha256(pathlib.Path(f"{AGENT_DIR}/messages.jsonl").read_bytes()).hexdigest()

    last_hash = _init_startup_state()
    owe_turn = False
    while True:
        if not owe_turn and file_hash() == last_hash:
            time.sleep(1)
            continue

        directive = None
        for m in load_messages():
            if m.get("role") != "user":
                continue
            directive = _stash_directive_arg(m.get("content") or "")
            if directive is not None:
                break
        if directive is not None:
            _exec_stash_directive(directive)
            owe_turn = True  # stash collapses partial or all messages; an assistant turn is required to re-orient
            last_hash = file_hash()
            continue

        system, life_tail, messages = build_system(), life_block(), load_messages()
        if _subconscious_round_cap_reached(messages):
            cap = _wake_budget(messages)
            if not messages or messages[-1].get("role") != "assistant" or messages[-1].get("tool_calls"):
                append_msg({"role": "assistant", "content": f"[wake budget ({cap} rounds) spent; waiting for next digest]"}, agent_dir=AGENT_DIR)
            life(f"[subconscious_round_cap] wake spent its budget of {cap} rounds")
            _log_anneal_event("subconscious_round_cap", {"budget": cap})
            owe_turn = False
            last_hash = file_hash()
            _flush_trigger_over_idle()
            continue
        if len(system) + len(life_tail) + sum(len(json.dumps(m)) for m in messages) > (CFG["context_tokens"] * 4 * 0.8): # ≈4 chars/token, 20% buffer
            life(f"[stash_messages] {stash_messages({})}")
            system, life_tail, messages = build_system(), life_block(), load_messages()

        try:
            msg = llm_w_retry(
                [{"role": "system", "content": system}] + messages + [{"role": "user", "content": f"<system-message>{life_tail}</system-message>"}],
                tools=TOOL_SCHEMAS)
        except GenerationLimitError as error:
            life(f"[generation limit; waiting for new input] {error}")
            last_hash = file_hash()
            owe_turn = load_messages() != messages
            continue
        except SystemExit as e:
            # a context-window 4xx would otherwise crash-loop forever under Restart=always
            # (the char-estimate overflow check never trips when config context_tokens > the model's real window)
            if _shutdown.is_set():
                raise
            life(str(e))
            legacy = re.match(r"fatal llm error (\d+):", str(e))
            context_error = getattr(e, "context_error", False) or bool(legacy and FatalLLMError(int(legacy[1]), str(e)).context_error)
            r = stash_messages({}) if context_error else ""
            if not r[:1].isdigit():  # "N lines stashed …" = progress; anything else, die as before
                sys.exit(78)
            life(f"[emergency stash after fatal llm error] {r}")
            last_hash = ""
            continue
        assistant = {"role": "assistant", "content": msg.get("content") or "",
                     **{k: msg[k] for k in ("reasoning_content", "tool_calls", "provider_state") if msg.get(k)}}
        owe_turn = False

        i, inbound = next(((i, m) for i, m in reversed(list(enumerate(messages))) if m.get("role") == "user"), (None, {}))
        tail = messages[i + 1:] if i is not None else messages
        did_tool_call = bool(assistant.get("tool_calls")) or any(m.get("role") == "tool" or m.get("tool_calls") for m in tail)
        tool_results = []
        cap_msg = None
        if not assistant.get("tool_calls"):
            append_msg(assistant)
            if not SYS_MSG.fullmatch(inbound.get("content") or "") or did_tool_call:
                if text := (assistant.get("content") or "").strip(): send_text(text)
        else:
            for tc in assistant["tool_calls"]:
                name = tc["function"]["name"]
                try:
                    canonical, tool_fn, tool_args = _resolve_tool(name, json.loads(tc["function"]["arguments"]))
                    result = bg_run(canonical, tool_args, tc["id"], tool_fn)
                except Exception as e:
                    result = f"error: {e}"
                    _log_anneal_event("tool_error", {"error_type": name, "error": str(e)[:300]})
                tool_results.append({"role": "tool", "tool_call_id": tc["id"], "content": result})
            if _subconscious_round_cap_reached(messages, extra_rounds=1):
                cap = _wake_budget(messages)
                cap_msg = {"role": "assistant", "content": f"[wake budget ({cap} rounds) spent; waiting for next digest]"}
                append_msg([assistant] + tool_results + [cap_msg])
                life(f"[subconscious_round_cap] wake spent its budget of {cap} rounds")
                _log_anneal_event("subconscious_round_cap", {"budget": cap})
                owe_turn = False
            else:
                append_msg([assistant] + tool_results)
                owe_turn = True

        # Tool activity resets heartbeat cadence; idle heartbeat turns back off.
        if did_tool_call or _unwrap_sys_msg(inbound.get("content", "")).startswith("[trigger heartbeat]"):
            f = pathlib.Path(f"{AGENT_DIR}/triggers/heartbeat.json")
            try:
                job = json.loads(f.read_text())
                if did_tool_call:  # real work resets cadence — even work a heartbeat prompted
                    job["idles"] = 0
                    job["next"] = time.time() + job["repeat_s"]
                else:
                    job["idles"] = job.get("idles", 0) + 1
                    job["next"] = time.time() + min(job["repeat_s"] * 2 ** job["idles"], job.get("cap", 3600))
                f.write_text(json.dumps(job))
            except Exception:
                pass

        # anything appended mid-turn (telegram/bg/mail landed during the llm call or send) is inside
        # last_hash but wasn't in this turn's input — detect it or it would never get a turn
        written = [assistant] + tool_results + ([cap_msg] if cap_msg else [])
        if not owe_turn and load_messages() != messages + written:
            owe_turn = True
        if not owe_turn:
            _maybe_compact_subconscious()
            _maybe_run_anneal()
            after = load_messages()
            if after and (after[-1].get("role") != "assistant" or after[-1].get("tool_calls")):
                owe_turn = True
        last_hash = file_hash()
        _flush_trigger_over_idle()

def _respawn(extra):  # a crashed sibling (e.g. subconscious) must not stay silently dead
    while not _shutdown.is_set():
        with _children_lock:
            if _shutdown.is_set():
                return
            p = subprocess.Popen([sys.executable, str(pathlib.Path(__file__).resolve()), extra], stdin=subprocess.DEVNULL)
            _children.add(p)
        p.wait()
        with _children_lock:
            _children.discard(p)
        if _shutdown.is_set():
            return
        if p.returncode == 78:
            life(f"[child {extra} exited 78; not restarting — fix its configuration]")
            return
        life(f"[child {extra} exited {p.returncode}; respawn in 10s]")
        _shutdown.wait(10)


def _stop_children():
    _shutdown.set()
    with _children_lock:
        children = list(_children)
    for child in children:
        if child.poll() is None:
            try: child.terminate()
            except ProcessLookupError: pass
    for child in children:
        try: child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def _handle_signal(signum, frame):
    _shutdown.set()
    raise SystemExit(128 + signum)


def run():
    pathlib.Path(AGENT_DIR).mkdir(parents=True, exist_ok=True)
    with open(f"{AGENT_DIR}/.lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"{AGENT_DIR} is already running", file=sys.stderr)
            sys.exit(78)
        os.makedirs(BLOB_DIR, exist_ok=True)
        os.makedirs(f"{AGENT_DIR}/memory", exist_ok=True)
        signal.signal(signal.SIGTERM, _handle_signal)
        signal.signal(signal.SIGINT, _handle_signal)
        try:
            main()
        finally:
            _stop_children()


if __name__ == "__main__":
    run()
