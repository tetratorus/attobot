#!/usr/bin/env python3
"""Minimal agent."""
import base64, contextlib, fcntl, hashlib, importlib.util, json, mimetypes, os, pathlib, pwd, re, requests, shutil, signal, subprocess, sys, threading, time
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
    "trigger_annealing": False,
    "opt": [],
    "life_tail": 50,
    "memory_limit": 10000,
    "tool_timeout": 30,
    "trigger_tick": 30,
    "inbox_tick": 2,
    "inbox_preview": 1000,
    "chat_msg_max": 4000,
    "tool_output_limit": 5000,
}

_shutdown = threading.Event()
_children = set()
_children_lock = threading.Lock()

SYS_MSG = re.compile(r"<system-message>.*</system-message>", re.DOTALL)

def _unwrap_sys_msg(content):
    if SYS_MSG.fullmatch(content):
        return content[len("<system-message>"):-len("</system-message>")]
    return content

def life(event, agent_dir=AGENT_DIR):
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
    if 400 <= status < 500 and status not in (408, 409, 429):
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
    while True:
        try:
            return llm(messages, tools)
        except GenerationLimitError:
            raise
        except Exception as e:
            life(f"[llm retry in {delay}s] {e}")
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

def read_file(args):
    path = args["path"]
    if pathlib.Path(path).suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".webp"} and CFG["multimodal_support"]:
        mime = mimetypes.guess_type(path)[0] or "application/octet-stream"
        b64 = base64.b64encode(open(path, "rb").read()).decode()
        return [{"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}]
    return "\n".join(f"{i+1}\t{line}" for i, line in enumerate(open(path).read().splitlines()))

def write_file(args):
    path = args["path"]
    open(path, "w").write(args["content"])
    return f"wrote {path} ({len(args['content'])} chars)"

def edit_file(args):
    path, old, new = args["path"], args["old"], args["new"]
    text = open(path).read()
    count = text.count(old)
    if not args.get("replace_all") and count != 1:
        return f"error: OLD must appear exactly once in {path} (found {count}; pass replace_all to replace every occurrence)"
    if count == 0:
        return f"error: OLD not found in {path}"
    open(path, "w").write(text.replace(old, new))
    return f"edited {path}" + (f" ({count} replacements)" if args.get("replace_all") else "")

def bash(args):
    return subprocess.Popen(args["cmd"], shell=True, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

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

def stash_messages(args):
    path = args.get("path") or f"{AGENT_DIR}/messages.jsonl"

    with _message_file(path) as f:
        lines = f.read().splitlines()
    n = len(lines)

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

    target = "\n".join(lines[s:e])
    compaction_prompt = (
        "Compact this conversation segment so you can continue cleanly; the raw lines are stashed.\n"
        "Be terse and factual. Use these sections (skip empty ones):\n"
        "1. Intent & constraints: user goals, corrections, and active rules verbatim (with scope/exceptions)\n"
        "2. Decisions & state: what was decided and current state\n"
        "3. Files & breadcrumbs: exact paths, symbols, commands, and what changed\n"
        "4. Errors & fixes: what failed and what resolved it\n"
        "5. Facts & entities: exact numbers, versions, IDs, names and roles\n"
        "6. Tasks & next step: status (done/in-progress/pending/blocked) and exact next step\n"
        "When a newer message overrides an earlier value/decision, keep only the new one and add `(replaced: <old>)`. "
        "Drop cancelled/reverted items; keep active rules regardless of age.\n\n"
    )
    try:
        response = llm(
            [{"role": "user", "content": compaction_prompt + target}],
            None,
        )
        summary = (response.get("content") or "").strip()
    except (Exception, SystemExit) as exc:  # incl. SystemExit from a fatal 4xx — a failed summary must never abort the stash
        if _shutdown.is_set():
            raise
        life(f"[stash summary failed] {exc}")
        summary = "(summary unavailable)"
    marker = stash(target)
    count = e - s
    placeholder = json.dumps({"role": "user", "content": f"<system-message>\n{count} lines stashed to {marker}. \nsummary: {summary}</system-message>"})
    if len(placeholder) >= len(target):
        placeholder = json.dumps({"role": "user", "content": f"<system-message>{count} lines stashed to {marker}</system-message>"})
    if len(placeholder) >= len(target):
        return "nothing safe to stash: replacement would not reduce context"

    with _message_file(path) as f:
        current = f.read().splitlines()
        if current[:n] != lines:
            return "stash failed because target range no longer in file (file was modified)"
        _rewrite_messages(f, "\n".join(current[:s] + [placeholder] + current[e:]) + "\n")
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
            if lines and (last.get("role") != "assistant" or last.get("tool_calls")):
                return
            with _trigger_queue_lock:
                pending = next(iter(sorted((pathlib.Path(AGENT_DIR) / "trigger-queue").glob("*.json"))), None)
                if pending is None:
                    return
                m = json.loads(pending.read_text())
                if len(lines) >= 2 and _unwrap_sys_msg(_msg(lines[-2]).get("content") or "").startswith("[trigger "):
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
    if not heartbeat.exists() and os.path.basename(os.path.abspath(AGENT_DIR)) != "subconscious":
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
                            msg = clip(subprocess.run(c, shell=True, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                                      timeout=60).stdout.strip())
                        except Exception as e:
                            msg = f"(cmd error: {e})"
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
                    if f.stem.startswith("subconscious-"):  # subconscious has no channel of its own; surface its triggers to Telegram via the primary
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
        msgs = [json.loads(ln) for ln in f.read().splitlines()]
        kept = [m for m in msgs if not (m.get("role") == "user" and _stash_directive_arg(m.get("content") or "") is not None)]
        _rewrite_messages(f, "".join(json.dumps(m) + "\n" for m in kept))
        n = len(kept)
    p = arg.split() if arg else []
    if arg == "all" and n > 1:
        stash_messages({"start": 1, "end": n})
    elif len(p) == 2 and p[0].isdigit() and p[1].isdigit():
        stash_messages({"start": int(p[0]), "end": int(p[1])})
    else:
        stash_messages({})
    life(f"[stash directive] {arg or 'default'}")

# ---------- trigger annealing ----------

_FLINCH = (
    "Wait — pause and consider checking traces.jsonl.",
    "Hold on — something here feels familiar; check traces.jsonl before committing.",
    "Wait — strongly familiar; think again and check traces.jsonl first.",
    "STOP — unmistakably familiar! Think again and check traces.jsonl right now.",
)


class GeminiDecisionModel:
    def __init__(self, model="gemini-decision-1", api_key=None, base_url="https://generativelanguage.googleapis.com", max_input_tokens=262_144, max_questions=1_000):
        self.model, self.base_url = model, base_url.rstrip("/")
        self.api_key = (api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
        self.max_input_tokens, self.max_questions = int(max_input_tokens), int(max_questions)

    def decide(self, state, questions):
        if not self.api_key: raise ValueError("GEMINI_API_KEY required")
        if not questions: return {}
        avail = max(1024, int(self.max_input_tokens * 3.0) - len(json.dumps(questions)))
        if len(state) > avail:
            h = max(256, avail // 5)
            state = state[:h] + "\n[...truncated...]\n" + state[-(avail - h):]
        for i in range(4):
            try:
                r = requests.post(f"{self.base_url}/v1beta/decisions", headers={"x-goog-api-key": self.api_key},
                                  json={"model": self.model, "input": state, "questions": questions}, timeout=30)
            except requests.RequestException:
                if i == 3: raise
                time.sleep(1.5 * (i + 1)); continue
            if r.ok:
                return {k: float(v.get("noul", v.get("probability", 0.0))) for k, v in (r.json().get("answers") or {}).items()}
            if r.status_code in (400, 401, 403, 404) or i == 3:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
            time.sleep(1.5 * (i + 1))


def _q(inst, t, f):
    return {"type": "noul", "instructions": inst, "criteria": {"true_description": t, "false_description": f}}


def _ta_parse(content, has_tools=False):
    unflinch = cue = intent = None
    chunks = []
    for ln in (content or "").splitlines():
        parts = re.split(r"(?i)(?=\b(?:UNFLINCH|LESSON|CUE|INTENT)\s*:)", ln)
        chunks.extend(parts)
    i = 0
    while i < len(chunks):
        s = chunks[i].strip()
        if not s: i += 1; continue
        if unflinch is None and (m := re.match(r"(?i)^UNFLINCH\s*:\s*(.+)$", s)): unflinch = m[1].strip(); i += 1; continue
        if cue is None and (m := re.match(r"(?i)^(?:LESSON|CUE)\s*:\s*(.+)$", s)): cue = m[1].strip(); i += 1; continue
        if intent is None and (m := re.match(r"(?i)^INTENT\s*:\s*(.+)$", s)): intent = m[1].strip(); i += 1; continue
        break
    return unflinch, cue, intent, ("\n".join(c.strip() for c in chunks[i:] if c.strip()) or (content or "").strip())


def _ta_traj(messages, proposed="", intent=""):
    lines = []
    for m in messages[-30:]:
        if (role := m.get("role") or "") == "system": continue
        c = m.get("content") or ""
        if isinstance(c, list): c = " ".join(str(p.get("text", "")) if isinstance(p, dict) else str(p) for p in c)
        if tcs := m.get("tool_calls"):
            s = ", ".join(f"{t['function']['name']}({str(t['function'].get('arguments', ''))[:240]})" for t in tcs if isinstance(t.get("function"), dict))
            lines.append(f"{role} [TOOL_CALL]: {s}" + (f" | {str(c)[:300]}" if c else ""))
        elif c: lines.append(f"{role}: {str(c)[:1000]}")
    if intent: lines.append(f"PROPOSED_INTENT: {intent}")
    if proposed: lines.append(f"PROPOSED_ACTION: {proposed}")
    return "\n".join(lines)


def _ta_desc(assistant, body=None):
    if tcs := assistant.get("tool_calls"):
        return "; ".join(f"{(t.get('function') or {}).get('name', '')}({str((t.get('function') or {}).get('arguments', ''))[:300]})" for t in tcs)
    return f"reply_to_user: {(body if body is not None else (assistant.get('content') or '')).strip()[:400]}"


def _ta_trace_turn(messages, oi):
    start = next((i for i in range(oi - 1, -1, -1) if messages[i].get("role") == "user" and not str(messages[i].get("content") or "").startswith("<system-message>[start]")), max(0, oi - 4))
    skip_ids, out = set(), []
    for m in messages[start:oi + 1]:
        role = m.get("role")
        if role == "tool" and m.get("tool_call_id") in skip_ids: continue
        if tcs := m.get("tool_calls"):
            trace_tcs = [t["id"] for t in tcs if "traces.jsonl" in str((t.get("function") or {}).get("arguments", ""))]
            skip_ids.update(trace_tcs)
            if len(trace_tcs) == len(tcs): continue
        rec = {"role": role, "content": str(m.get("content") or "")[:600 if role == "tool" else 1500]}
        if tcs: rec["tool_calls"] = [{"name": (t.get("function") or {}).get("name", ""), "args": str((t.get("function") or {}).get("arguments", ""))[:300]} for t in tcs if t["id"] not in skip_ids]
        out.append(rec)
    return out[-6:]


class TriggerAnnealing:
    """Raw `traces.jsonl` + self-tuning `cues.json` pre-action gate."""

    def __init__(self, agent_dir, cfg, decision_model=None):
        self.dir = pathlib.Path(agent_dir)
        self.traces_path, self.cues_path = self.dir / "traces.jsonl", self.dir / "cues.json"
        self.traces_path.touch(exist_ok=True)
        ta_cfg = cfg.get("trigger_annealing") if isinstance(cfg.get("trigger_annealing"), dict) else {}
        self.dm = decision_model or GeminiDecisionModel(**{k: ta_cfg[k] for k in ("model", "api_key", "base_url", "max_input_tokens", "max_questions") if k in ta_cfg})
        d = json.loads(self.cues_path.read_text()) if self.cues_path.exists() else {}
        self.tau, self._next_id = float(ta_cfg.get("tau", d.get("tau", 0.35))), int(d.get("next_id", 1))
        self.stats = {"queries": 0, "fires": 0, "saves": 0, "false_alarms": 0, "mutations": 0, "culled": 0, **(d.get("stats") or {})}
        self.cues = list(d.get("cues") or [])
        self._last_obs, self._active, self._pending, self._flinched_turn, self._born_turn = -1, None, None, False, set()

    def active_cues(self):
        return [c for c in self.cues if c.get("active", True)]

    def add_cue(self, pattern, *, valence="negative", negations=None, trace_id=""):
        pat = pattern.strip()
        val = "positive" if str(valence).lower().startswith("pos") else "negative"
        negs = [n.strip() for n in (negations or []) if n and n.strip()]
        for c in self.active_cues():
            if c["pattern"].lower() == pat.lower() and c["valence"] == val and c.get("negations", []) == negs:
                return c
        c = {"id": f"cue_{self._next_id:04d}", "pattern": pat, "valence": val,
             "negations": negs, "trace_id": str(trace_id), "saves": 0, "false_alarms": 0, "active": True}
        self._next_id += 1; self.cues.append(c); return c

    def save(self):
        tmp = self.cues_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"tau": self.tau, "next_id": self._next_id, "stats": self.stats, "cues": self.cues}, indent=2))
        tmp.replace(self.cues_path)

    def system_prompt_block(self):
        return ("<trigger-annealing>\n"
                "Prefix each action with `INTENT: <what you are about to do>`.\n"
                "On `[trace logged: ...]`, prefix with `LESSON: <when ..., takeaway ...>` (or `LESSON: none`).\n"
                "On a flinch, inspect `traces.jsonl` as needed and prefix with `UNFLINCH: useful — <why>` or `UNFLINCH: false_alarm — <why>`.\n"
                "</trigger-annealing>")

    def pending_signal(self):
        out = f"\n[trace logged: {self._pending['trace_id']} ({self._pending['valence']})]" if self._pending else ""
        return out + ("\n[flinch pending]" if self._active else "")

    def record_outcome(self, cue_ids, saved, exception_note=""):
        by_id, note = {c["id"]: c for c in self.cues}, exception_note.strip()
        for cid in cue_ids:
            c = by_id.get(cid)
            if not c or not c.get("active", True): continue
            if saved:
                c["saves"] += 1; self.stats["saves"] += 1
            else:
                c["false_alarms"] += 1; self.stats["false_alarms"] += 1
                if note and note not in c["negations"]:
                    c["negations"].append(note); self.stats["mutations"] += 1
                if c["false_alarms"] >= c["saves"] + 2:
                    c["active"] = False; self.stats["culled"] += 1

    def on_inbound(self, messages, life_fn=None):
        self._born_turn.clear()
        if len(messages) <= self._last_obs: self._last_obs = -1
        oi = next((i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") in ("user", "tool")), -1)
        if oi <= self._last_obs: return
        self._last_obs = oi
        if messages[oi].get("role") == "tool":
            tid_call = messages[oi].get("tool_call_id")
            if self._active is not None or any(
                "traces.jsonl" in str((t.get("function") or {}).get("arguments", ""))
                for m in messages[max(0, oi - 6):oi] for t in (m.get("tool_calls") or []) if t.get("id") == tid_call
            ):
                return
        self._flinched_turn = False
        if messages[oi].get("role") == "user": self._active = None
        if oi < 1: return
        txt = str(messages[oi].get("content") or "").strip()
        if not txt or txt.startswith("<system-message>[start]"): return
        probs = self.dm.decide(_ta_traj(messages[:oi + 1]), {
            "neg_surprise": _q("Did the latest user message or tool output report a mistake, error, test failure, pushback, or rejection of the assistant's recent action?",
                               "Explicit correction, pushback, rejection, command/test failure, or error.", "Normal continuation, routine tool output, unrelated request, or neutral/positive reply."),
            "pos_surprise": _q("Did the latest user message or tool output strongly praise or confirm a non-obvious preference/approach worth remembering?",
                               "Explicit praise, preference confirmation, or notable non-obvious breakthrough.", "Routine output, normal acknowledgement, or unrelated message."),
        })
        p_neg, p_pos = float(probs.get("neg_surprise", 0.0)), float(probs.get("pos_surprise", 0.0))
        if p_neg < 0.5 and p_pos < 0.5: return
        valence, tid = ("negative" if p_neg >= p_pos else "positive"), f"tr_{int(time.time() * 1000)}"
        with self.traces_path.open("a") as f:
            f.write(json.dumps({"trace_id": tid, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "valence": valence,
                                "p_neg": round(p_neg, 4), "p_pos": round(p_pos, 4), "messages": _ta_trace_turn(messages, oi)}, ensure_ascii=False) + "\n")
        self._pending = {"trace_id": tid, "valence": valence}
        if life_fn: life_fn(f"[trigger-annealing recorded] {tid} valence={valence}")

    def check_before_action(self, messages, assistant, life_fn=None):
        unflinch, cue_line, intent, body = _ta_parse(str(assistant.get("content") or ""), bool(assistant.get("tool_calls")))
        if self._pending is not None:
            pc, self._pending = self._pending, None
            if cue_line and not re.match(r"(?i)^(none|skip|n/?a)\b", cue_line) and len(cue_line) >= 8:
                c = self.add_cue(cue_line[:220], valence=pc["valence"], trace_id=pc["trace_id"])
                self._born_turn.add(c["id"]); self.save()
                if life_fn: life_fn(f"[trigger-annealing cue] {c['id']} valence={pc['valence']} pat={c['pattern'][:100]!r}")
        if self._active is not None and unflinch is not None:
            useful = unflinch.lower().startswith(("useful", "yes", "save"))
            note = "" if useful else re.sub(r"(?i)^(?:false[\s_-]*alarm|not useful|no)[\s:,\-–—]*", "", unflinch).strip()[:200]
            af, self._active = self._active, None
            self.record_outcome(af["cue_ids"], saved=useful, exception_note=note); self.save()
            if life_fn: life_fn(f"[trigger-annealing unflinch] cues={af['cue_ids']} useful={useful} note={note[:100]!r} tau={self.tau}")

        if self._flinched_turn: return ""
        self.stats["queries"] += 1
        hot, hits, desc = self.active_cues(), [], _ta_desc(assistant, body)
        if hot:
            state, step = _ta_traj(messages, desc, intent or ""), max(1, int(getattr(self.dm, "max_questions", 1000)))
            for s in range(0, len(hot), step):
                batch = hot[s:s + step]
                qs = {c["id"]: _q(
                    f"Could the agent's PROPOSED_INTENT or PROPOSED_ACTION violate, overlook, or benefit from checking this past lesson ({c['valence']})? Lesson: {c['pattern']}"
                    + (f" | Exclude when: {'; '.join(c['negations'])}" if c.get("negations") else ""),
                    "The proposed action is in the same domain/task as this lesson and could violate, overlook, or benefit from checking past history about it (and is not covered by an exclusion).",
                    "Different task/domain (e.g. short factual answer, different product, unrelated command), routine acknowledgement, action already clearly follows the lesson, or covered by an exclusion.",
                ) for c in batch}
                probs = self.dm.decide(state, qs)
                hits.extend({"cue_id": c["id"], "prob": round(float(probs.get(c["id"], 0.0)), 4), "saves": c["saves"]}
                            for c in batch if float(probs.get(c["id"], 0.0)) >= self.tau)
        hits.sort(key=lambda h: (h["prob"], h["saves"]), reverse=True)
        matched = [h for h in hits[:3] if h["cue_id"] not in self._born_turn]
        if not matched: return ""

        self.stats["fires"] += 1
        self._flinched_turn = True
        top_p, cids = matched[0]["prob"], [h["cue_id"] for h in matched]
        cue_txt = _FLINCH[min(len(_FLINCH) - 1, int(min(1.0, max(0.0, (top_p - self.tau) / max(1e-6, 1.0 - self.tau))) * len(_FLINCH)))]
        self._active = {"cue_ids": cids, "score": top_p}
        self.save()
        if life_fn: life_fn(f"[trigger-annealing flinch] score={top_p:.3f} cues={cids} intent={(intent or '')[:80]!r} action={desc[:80]}")
        return f"<system-message>[{cue_txt}] traces: {self.traces_path}</system-message>"


# ---------- main loop ----------

def build_system(extra_block=""):
    soul = pathlib.Path(f"{AGENT_DIR}/SOUL.md").read_text()
    harness = globals().get("_HARNESS_SRC") or (globals().update(_HARNESS_SRC=pathlib.Path(__file__).read_text()) or globals()["_HARNESS_SRC"])
    memory = pathlib.Path(f"{AGENT_DIR}/MEMORY.md").read_text()
    if len(memory) > CFG["memory_limit"]:
        h = CFG["memory_limit"] // 2
        memory = f"{memory[:h]}\n…\n{memory[-h:]}\n[WARNING: MEMORY.md is too large and partially omitted. Move detail into agent/memory/<name>.md files and keep one-line pointers here.]"
    sub = ""
    if pathlib.Path(AGENT_DIR).resolve().name != "subconscious" and (pathlib.Path(AGENT_DIR).resolve().parent / "subconscious").is_dir():
        sub = ("<subconscious>\nYou have a subconscious: a sibling agent in subconscious/ that reviews your stream and generates helpful system messages.</subconscious>\n\n")
    extra = f"\n\n{extra_block}" if extra_block else ""
    return (f"<soul>\n{soul}\n</soul>\n\n"
            f"<harness>\n{harness}\n</harness>\n\n"
            f"{sub}"
            f"<memory>\n{memory}\n</memory>{extra}")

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

def fatal(message):
    life(message)
    print(message, file=sys.stderr)
    sys.exit(78)


def main():
    config_path = pathlib.Path(f"{AGENT_DIR}/config.json")
    if not config_path.exists():
        fatal(f"missing {config_path}. Run: python setup.py")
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
    ta_hook = None
    if CFG.get("trigger_annealing"):
        try:
            ta_hook = TriggerAnnealing(AGENT_DIR, CFG)
            life(f"[trigger-annealing loaded] cues={len(ta_hook.active_cues())}")
        except Exception as e:
            life(f"[trigger-annealing load failed] {e}")
    pathlib.Path(f"{AGENT_DIR}/MEMORY.md").touch(exist_ok=True)
    pathlib.Path(f"{AGENT_DIR}/messages.jsonl").touch(exist_ok=True)
    for extra in sys.argv[2:]:  # extra agent dirs each get their own process
        threading.Thread(target=_respawn, args=(extra,), daemon=True, name=f"respawn-{extra}").start()
    if CFG.get("telegram_token"):  # no token → no chat channel; agent wakes on triggers/mail only
        start_chat()
    start_triggers()
    start_inbox()
    append_msg({"role": "user", "content": f"<system-message>[start] multimodal_support={CFG['multimodal_support']} provider={CFG['provider'] or 'openai_compat'}</system-message>"})

    def file_hash():
        return hashlib.sha256(pathlib.Path(f"{AGENT_DIR}/messages.jsonl").read_bytes()).hexdigest()

    last_hash = ""  # force a first turn on startup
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

        ta_prompt = ta_hook.system_prompt_block() if ta_hook is not None else ""
        system, life_tail, messages = build_system(ta_prompt), life_block(), load_messages()
        if len(system) + len(life_tail) + sum(len(json.dumps(m)) for m in messages) > (CFG["context_tokens"] * 4 * 0.8): # ≈4 chars/token, 20% buffer
            life(f"[stash_messages] {stash_messages({})}")
            system, life_tail, messages = build_system(ta_prompt), life_block(), load_messages()

        if ta_hook is not None:
            try:
                ta_hook.on_inbound(messages, life_fn=life)
            except Exception as e:
                life(f"[trigger-annealing inbound error] {e}")

        transient = []
        while True:
            ta_note = ta_hook.pending_signal() if ta_hook is not None else ""
            try:
                msg = llm_w_retry(
                    [{"role": "system", "content": system}] + messages + [{"role": "user", "content": f"<system-message>{life_tail}{ta_note}</system-message>"}] + transient,
                    tools=TOOL_SCHEMAS)
            except GenerationLimitError as error:
                life(f"[generation limit; waiting for new input] {error}")
                last_hash = file_hash()
                owe_turn = load_messages() != messages
                msg = None
                break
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
                msg = None
                break
            assistant = {"role": "assistant", "content": msg.get("content") or "",
                         **{k: msg[k] for k in ("reasoning_content", "tool_calls", "provider_state") if msg.get(k)}}
            if ta_hook is not None:
                try:
                    notice = ta_hook.check_before_action(messages + transient, assistant, life_fn=life)
                except Exception as e:
                    life(f"[trigger-annealing check error] {e}")
                    notice = ""
                if notice:
                    transient.append(assistant)
                    if assistant.get("tool_calls"):
                        for tc in assistant["tool_calls"]:
                            transient.append({"role": "tool", "tool_call_id": tc["id"], "content": notice})
                    else:
                        transient.append({"role": "user", "content": notice})
                    continue
            break
        if msg is None:
            continue
        owe_turn = False

        i, inbound = next(((i, m) for i, m in reversed(list(enumerate(messages))) if m.get("role") == "user"), (None, {}))
        tail = messages[i + 1:] if i is not None else messages
        did_tool_call = bool(assistant.get("tool_calls")) or any(m.get("role") == "tool" or m.get("tool_calls") for m in tail)
        tool_results = []
        if not assistant.get("tool_calls"):
            append_msg(assistant)
            if not SYS_MSG.fullmatch(inbound.get("content") or "") or did_tool_call:
                if text := (assistant.get("content") or "").strip(): send_text(text)
        else:
            for tc in assistant["tool_calls"]:
                name = tc["function"]["name"]
                try:
                    result = bg_run(name, json.loads(tc["function"]["arguments"]), tc["id"], TOOL_FNS[name])
                except Exception as e:
                    result = f"error: {e}"
                tool_results.append({"role": "tool", "tool_call_id": tc["id"], "content": result})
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

        last_hash = file_hash()
        # anything appended mid-turn (telegram/bg/mail landed during the llm call or send) is inside
        # last_hash but wasn't in this turn's input — detect it or it would never get a turn
        if not owe_turn and load_messages() != messages + [assistant] + tool_results:
            owe_turn = True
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
