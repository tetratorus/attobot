import fcntl
import functools
import http.server
import json
import pathlib
import subprocess
import sys
import tempfile
import threading
import time
import unittest


ROOT = pathlib.Path(__file__).resolve().parent


def wait_for(predicate, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = predicate()
        if result:
            return result
        time.sleep(0.05)
    raise AssertionError("timed out waiting for observable state")


class TriggerPersistenceTests(unittest.TestCase):
    def test_interrupted_delivery_recovers_before_read_or_append(self):
        for action in ("agent.load_messages()", "agent.append_msg({'role': 'user', 'content': 'new mail'})"):
            with self.subTest(action=action), tempfile.TemporaryDirectory() as directory:
                root = pathlib.Path(directory)
                stream = root / "messages.jsonl"
                history = [{'role': 'user', 'content': 'remember this task'}, {'role': 'assistant', 'content': 'waiting'}]
                stream.write_text("".join(json.dumps(message) + "\n" for message in history))
                inode = stream.stat().st_ino
                (root / "trigger-queue").mkdir()
                notification = {'role': 'user', 'content': '<system-message>[trigger reminder] saved reminder</system-message>'}
                (root / "trigger-queue/0001.json").write_text(json.dumps(notification))
                crash = '''
import agent, builtins, os, pathlib
original = builtins.open
class InterruptedFile:
    def __init__(self, file): self.file = file
    def __getattr__(self, name): return getattr(self.file, name)
    def __enter__(self): return self
    def __exit__(self, *args): self.file.close()
    def truncate(self, *args):
        self.file.truncate(*args)
        self.file.flush()
        os._exit(91)
def interrupted_open(path, *args, **kwargs):
    file = original(path, *args, **kwargs)
    return InterruptedFile(file) if str(path).endswith('/messages.jsonl') else file
builtins.open = interrupted_open
agent._flush_trigger_over_idle()
'''
                result = subprocess.run([sys.executable, '-c', crash, directory], cwd=ROOT, capture_output=True, text=True, timeout=5)
                self.assertEqual(result.returncode, 91, result.stderr)
                result = subprocess.run([sys.executable, '-c', 'import agent; ' + action, directory], cwd=ROOT,
                                        capture_output=True, text=True, timeout=5)
                self.assertEqual(result.returncode, 0, result.stderr)
                messages = [json.loads(line) for line in stream.read_text().splitlines()]
                self.assertEqual(messages[:3], history + [notification])
                if 'append_msg' in action:
                    self.assertEqual(messages[-1]['content'], 'new mail')
                self.assertEqual(stream.stat().st_ino, inode)

    def test_concurrent_appenders_keep_the_existing_file_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            stream = pathlib.Path(directory) / 'messages.jsonl'
            stream.touch()
            processes = [subprocess.Popen([sys.executable, '-c',
                "import agent,sys; [agent.append_msg({'role':'user','content':sys.argv[2]+':'+str(i)}) for i in range(20)]", directory, str(worker)],
                cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for worker in range(4)]
            try:
                for process in processes:
                    _, stderr = process.communicate(timeout=10)
                    self.assertEqual(process.returncode, 0, stderr)
            finally:
                for process in processes:
                    if process.poll() is None:
                        process.kill()
                        process.communicate(timeout=5)
            contents = [json.loads(line)['content'] for line in stream.read_text().splitlines()]
            self.assertEqual(len(contents), 80)
            self.assertEqual(set(contents), {f'{worker}:{i}' for worker in range(4) for i in range(20)})

    def test_queue_does_not_collide_when_clock_repeats(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, '-c',
                "import agent; agent.time.time_ns=lambda: 1; agent._queue_trigger({'content':'first'}); agent._queue_trigger({'content':'second'})", directory],
                cwd=ROOT, capture_output=True, text=True, timeout=5)
            self.assertEqual(result.returncode, 0, result.stderr)
            pending = list((pathlib.Path(directory) / 'trigger-queue').glob('*.json'))
            self.assertEqual(sorted(json.loads(path.read_text())['content'] for path in pending), ['first', 'second'])

    def test_fired_one_shot_survives_process_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            (root / "triggers").mkdir()
            stream = root / "messages.jsonl"
            stream.write_text(json.dumps({"role": "user", "content": "busy task"}) + "\n")
            trigger = root / "triggers/reminder.json"
            trigger.write_text(json.dumps({"next": 0, "message": "keep this reminder"}))
            process = subprocess.Popen([sys.executable, "-c", "import agent,time; agent.CFG['trigger_tick']=.01; agent.start_triggers(); time.sleep(60)", directory],
                                       cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                wait_for(lambda: not trigger.exists())
            finally:
                process.terminate()
                process.wait(timeout=5)
            self.assertNotIn("keep this reminder", stream.read_text())
            stream.write_text(json.dumps({"role": "assistant", "content": "task finished"}) + "\n")
            result = subprocess.run([sys.executable, "-c", "import agent; agent._flush_trigger_over_idle()", directory],
                                    cwd=ROOT, capture_output=True, text=True, timeout=5)
            self.assertEqual(result.returncode, 0, result.stderr)
            messages = [json.loads(line) for line in stream.read_text().splitlines()]
            self.assertEqual(messages[-1]["content"], "<system-message>[trigger reminder] keep this reminder</system-message>")
            self.assertEqual(list((root / "trigger-queue").glob("*.json")), [])


class WebFetchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = pathlib.Path(self.temp.name)
        (root / "page").mkdir()
        (root / "page/index.html").write_text("<h1>HTTP-only fixture</h1><p>Read from a real server.</p>")
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(http.server.SimpleHTTPRequestHandler, directory=self.temp.name))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.stop)
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def stop(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def test_explicit_http_scheme_is_preserved(self):
        import agent
        self.assertEqual(agent.web_fetch({"url": self.url + "/page/"}), "# HTTP-only fixture\n\nRead from a real server.")

    def test_server_redirects_are_still_followed(self):
        import agent
        self.assertEqual(agent.web_fetch({"url": self.url + "/page"}), "# HTTP-only fixture\n\nRead from a real server.")


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.state = pathlib.Path(self.temp.name).resolve()

    def test_harness_respects_a_real_process_lock(self):
        primary = self.state / "locked"
        primary.mkdir()
        with (primary / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = subprocess.run([sys.executable, str(ROOT / "agent.py"), str(primary)], capture_output=True, text=True, timeout=5)
        self.assertEqual(result.returncode, 78)
        self.assertIn("already running", result.stderr)
        self.assertFalse((primary / "messages.jsonl").exists())

    def test_invalid_harness_config_stops_without_sibling(self):
        primary, sub = self.state / "bad", self.state / "unstarted"
        primary.mkdir()
        (primary / "config.json").write_text("{invalid")
        (primary / "SOUL.md").write_text("test")
        result = subprocess.run([sys.executable, str(ROOT / "agent.py"), str(primary), str(sub)], capture_output=True, text=True, timeout=5)
        self.assertEqual(result.returncode, 78)
        self.assertFalse(sub.exists())

    def test_missing_config_explains_required_state(self):
        primary, sub = self.state / "missing", self.state / "unstarted"
        result = subprocess.run([sys.executable, str(ROOT / "agent.py"), str(primary), str(sub)], capture_output=True, text=True, timeout=5)
        self.assertEqual(result.returncode, 78)
        self.assertIn("provide config.json and SOUL.md before starting", result.stderr)
        self.assertFalse(sub.exists())


class BehaviouralAnnealingPhase1Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = pathlib.Path(self.temp.name).resolve()

    def _load_mod(self, rel_path, name):
        import importlib.util
        spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_tool_resolution_case_insensitive_and_bash_command_alias(self):
        import agent
        name, fn, args = agent._resolve_tool("Bash", {"command": "echo hi"})
        self.assertEqual(name, "BASH")
        self.assertIs(fn, agent.TOOL_FNS["BASH"])
        self.assertEqual(args["cmd"], "echo hi")

        name2, fn2, args2 = agent._resolve_tool("read_file", {"path": "x"})
        self.assertEqual(name2, "READ_FILE")
        self.assertIs(fn2, agent.TOOL_FNS["READ_FILE"])
        self.assertEqual(args2, {"path": "x"})

        with self.assertRaises(KeyError):
            agent._resolve_tool("nonexistent_tool", {})

    def test_bash_uses_bin_bash(self):
        import agent
        proc = agent.bash({"cmd": "[[ a == a ]] && echo $BASH_VERSION"})
        out, _ = proc.communicate(timeout=5)
        self.assertEqual(proc.returncode, 0)
        self.assertTrue(out.strip())

    def test_402_backs_off_and_logs_once_instead_of_fatal_exit(self):
        import agent
        from unittest import mock

        resp_402 = mock.Mock(status_code=402)
        resp_402.json.return_value = {"error": "insufficient_balance"}
        with self.assertRaises(RuntimeError) as ctx:
            agent.llm_response(resp_402)
        self.assertNotIsInstance(ctx.exception, agent.FatalLLMError)

        resp_401 = mock.Mock(status_code=401)
        resp_401.json.return_value = {"error": "bad_key"}
        with self.assertRaises(agent.FatalLLMError):
            agent.llm_response(resp_401)

        calls = {"n": 0}
        def flaky(_messages, _tools):
            calls["n"] += 1
            if calls["n"] < 4:
                raise RuntimeError("llm error 402: insufficient_balance")
            return {"role": "assistant", "content": "recovered"}

        sleeps = []
        logged = []
        with mock.patch.object(agent, "llm", flaky), \
             mock.patch.object(agent.time, "sleep", side_effect=sleeps.append), \
             mock.patch.object(agent, "life", side_effect=logged.append):
            out = agent.llm_w_retry([{"role": "user", "content": "hi"}])
        self.assertEqual(out["content"], "recovered")
        self.assertEqual(sleeps, [1, 2, 4])
        self.assertEqual(len(logged), 1)
        self.assertIn("402", logged[0])

    def test_cmd_trigger_error_surfaces_stderr_and_logs_event(self):
        agent_dir = self.root / "agent"
        (agent_dir / "triggers").mkdir(parents=True)
        (agent_dir / "messages.jsonl").write_text(json.dumps({"role": "assistant", "content": "idle"}) + "\n")
        (agent_dir / "triggers" / "broken.json").write_text(json.dumps({
            "next": 0,
            "cmd": "echo 'boom stderr' >&2; exit 2",
        }))
        proc = subprocess.Popen(
            [sys.executable, "-c", "import agent,time; agent.CFG['trigger_tick']=.02; agent.start_triggers(); time.sleep(60)", str(agent_dir)],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            wait_for(lambda: not (agent_dir / "triggers" / "broken.json").exists())
            wait_for(lambda: "cmd exit 2" in (agent_dir / "messages.jsonl").read_text())
        finally:
            proc.terminate()
            proc.wait(timeout=5)
        self.assertIn("boom stderr", (agent_dir / "messages.jsonl").read_text())
        events = [json.loads(l) for l in (agent_dir / "anneal" / "events.jsonl").read_text().splitlines()]
        self.assertTrue(any(e["kind"] == "trigger_cmd_error" and e["trigger"] == "broken" and e["returncode"] == 2 for e in events))

    def test_telegram_mirror_only_escalate_not_subconscious(self):
        agent_dir = self.root / "agent"
        (agent_dir / "triggers").mkdir(parents=True)
        (agent_dir / "messages.jsonl").write_text(json.dumps({"role": "assistant", "content": "idle"}) + "\n")
        (agent_dir / "triggers" / "subconscious-hint.json").write_text(json.dumps({"next": 0, "message": "private hint"}))
        (agent_dir / "triggers" / "escalate-urgent.json").write_text(json.dumps({"next": 0, "message": "operator alert"}))
        sent_log = self.root / "sent.jsonl"
        code = f"""
import agent, json, pathlib, time
agent.CFG['trigger_tick'] = 0.02
def fake_send(text):
    with open({str(sent_log)!r}, 'a') as f:
        f.write(json.dumps(text) + '\\n')
    return 'sent'
agent.send_text = fake_send
agent.start_triggers()
time.sleep(60)
"""
        proc = subprocess.Popen(
            [sys.executable, "-c", code, str(agent_dir)],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            wait_for(lambda: not (agent_dir / "triggers" / "subconscious-hint.json").exists()
                     and not (agent_dir / "triggers" / "escalate-urgent.json").exists())
            wait_for(lambda: sent_log.exists() and len(sent_log.read_text().splitlines()) >= 1)
            time.sleep(0.1)
        finally:
            proc.terminate()
            proc.wait(timeout=5)
        sent = [json.loads(l) for l in sent_log.read_text().splitlines()]
        self.assertEqual(len(sent), 1)
        self.assertIn("[trigger escalate-urgent] operator alert", sent[0])

    def test_collapse_consecutive_start_retry_bursts_and_sanitize_summary(self):
        import agent
        from unittest import mock

        msgs = [
            {"role": "user", "content": "<system-message>[start] provider=openai_compat</system-message>"},
            {"role": "user", "content": "<system-message>[llm retry in 2s] timeout</system-message>"},
            {"role": "user", "content": "<system-message>[start] provider=anthropic</system-message>"},
            {"role": "assistant", "content": "ready"},
            {"role": "user", "content": "<system-message>[start] solo</system-message>"},
        ]
        collapsed = agent._collapse_bursts(msgs)
        self.assertEqual(len(collapsed), 3)
        self.assertIn("provider=anthropic (2 earlier collapsed)", collapsed[0]["content"])
        self.assertEqual(collapsed[1], {"role": "assistant", "content": "ready"})
        self.assertEqual(collapsed[2]["content"], "<system-message>[start] solo</system-message>")
        self.assertEqual(agent._collapse_bursts(collapsed), collapsed)

        with mock.patch.object(agent, "life"):
            dirty = "Summary text.<tool_call>{\"name\":\"BASH\",\"arguments\":{\"cmd\":\"ls\"}}</tool_call>\n<｜DSML｜function_calls><invoke name=\"BASH\"/></｜DSML｜function_calls>"
            self.assertEqual(agent._sanitize_summary(dirty), "Summary text.")
            only_markup = "<function_calls><invoke name=\"BASH\"></invoke></function_calls>"
            self.assertEqual(agent._sanitize_summary(only_markup), "(summary unavailable)")
            json_dump = json.dumps({"tool_calls": [{"id": "1", "function": {"name": "BASH"}}]})
            self.assertEqual(agent._sanitize_summary(json_dump), "(summary unavailable)")

    def test_silent_idle_compaction_replaces_selfwipe(self):
        import agent
        from unittest import mock

        self.assertFalse((ROOT / "opt/subconscious/triggers/selfwipe.json").exists())
        sub_dir = self.root / "subconscious"
        sub_dir.mkdir()
        (sub_dir / "blobs").mkdir()
        stream = sub_dir / "messages.jsonl"
        lines = [{"role": "user", "content": f"turn {i} " + ("x" * 60)} for i in range(9)]
        lines.append({"role": "assistant", "content": "all clear"})
        stream.write_text("".join(json.dumps(m) + "\n" for m in lines))

        with mock.patch.object(agent, "AGENT_DIR", str(sub_dir)), \
             mock.patch.object(agent, "BLOB_DIR", str(sub_dir / "blobs")), \
             mock.patch.dict(agent.CFG, {"subconscious_compact_lines": 5, "subconscious_compact_chars": 40000}), \
             mock.patch.object(agent, "llm", return_value={"role": "assistant", "content": "compact summary"}):
            self.assertTrue(agent._maybe_compact_subconscious())
            compacted = [json.loads(l) for l in stream.read_text().splitlines()]
            # Preserves trailing plain assistant reply so _flush_trigger_over_idle stays unblocked
            self.assertEqual(len(compacted), 2)
            self.assertIn("compact summary", compacted[0]["content"])
            self.assertEqual(compacted[1], {"role": "assistant", "content": "all clear"})
            # Queued trigger flushes cleanly over the compacted stream
            agent._queue_trigger({"role": "user", "content": "<system-message>[trigger primary] next</system-message>"})
            agent._flush_trigger_over_idle()
            after_flush = [json.loads(l) for l in stream.read_text().splitlines()]
            self.assertIn("[trigger primary] next", after_flush[-1]["content"])
            # Under budget -> no-op
            self.assertFalse(agent._maybe_compact_subconscious())

    def test_bounded_subc_tools_prune_nudge_escalate_propose(self):
        import agent
        from unittest import mock

        primary = self.root / "agent"
        sub = self.root / "subconscious"
        primary.mkdir()
        sub.mkdir()
        (primary / "messages.jsonl").write_text("".join(json.dumps({"role": "user", "content": f"m{i}"}) + "\n" for i in range(5)))

        prune = self._load_mod("opt/tools/stash_messages.py", "tool_prune")
        nudge = self._load_mod("opt/tools/nudge.py", "tool_nudge")
        escalate = self._load_mod("opt/tools/escalate.py", "tool_escalate")
        propose = self._load_mod("opt/tools/propose.py", "tool_propose")

        with mock.patch.object(agent, "AGENT_DIR", str(sub)), \
             mock.patch.dict(agent.CFG, {"primary_dir": str(primary)}):
            # PRUNE requires reason
            self.assertTrue(prune.run({"start": 1, "end": 3, "reason": ""}).startswith("error:"))
            res = prune.run({"start": 1, "end": 3, "reason": "polling loop"})
            self.assertIn("subconscious-stash.json", res)
            self.assertEqual(json.loads((primary / "triggers/subconscious-stash.json").read_text())["message"], "STASH_MESSAGE: 1 3")

            # NUDGE requires evidence + valid materiality and blocks escalate- prefix
            self.assertTrue(nudge.run({"name": "fix", "message": "m", "evidence": "", "materiality": "loop_break"}).startswith("error:"))
            self.assertTrue(nudge.run({"name": "fix", "message": "m", "evidence": "L3", "materiality": "nitpick"}).startswith("error:"))
            self.assertTrue(nudge.run({"name": "escalate-spoof", "message": "m", "evidence": "L3", "materiality": "security"}).startswith("error:"))
            res = nudge.run({"name": "loop", "message": "stop polling", "evidence": "messages.jsonl:1-3", "materiality": "loop_break"})
            self.assertIn("subconscious-loop.json", res)
            self.assertIn("[loop_break]", json.loads((primary / "triggers/subconscious-loop.json").read_text())["message"])

            # ESCALATE writes escalate-* as an escalate:<kind> element: no cooldown, the owner's answers pace it
            res1 = escalate.run({"name": "runway", "message": "balance low", "evidence": "LIFE.md:402"})
            self.assertIn("escalate-runway.json", res1)
            res2 = escalate.run({"name": "runway2", "message": "again", "evidence": "LIFE.md:402"})
            self.assertIn("escalate-runway2.json", res2)

            # PROPOSE validates locus/op/regime and drops into anneal/proposals/
            self.assertTrue(propose.run({
                "locus": "guidance", "op": "tool_shim", "target": "MEMORY.md",
                "diff": "+rule", "rationale": "r", "regime": "D",
            }).startswith("error:"))
            res_p = propose.run({
                "locus": "harness", "op": "tool_shim", "target": "agent.py",
                "diff": "alias command->cmd", "rationale": "12 slips", "regime": "D",
            })
            self.assertIn("proposals", res_p)
            proposals = list((primary / "anneal/proposals").glob("*.json"))
            self.assertEqual(len(proposals), 1)
            payload = json.loads(proposals[0].read_text())
            self.assertEqual(payload["locus"], "harness")
            self.assertEqual(payload["status"], "pending")
            self.assertFalse((primary / "MEMORY.md").exists())

    def test_surprisal_digest_filters_noise_detects_signals_and_adapts(self):
        sd = self._load_mod("opt/subconscious/surprisal_digest.py", "surprisal_digest")
        primary = self.root / "agent"
        primary.mkdir()
        state = self.root / "subconscious/.surprisal_state.json"

        # 1. Self-echo, stash markers, [start], and idle heartbeat -> completely silent
        quiet_msgs = [
            {"role": "user", "content": "<system-message>[start] ok</system-message>"},
            {"role": "user", "content": "<system-message>[trigger subconscious-loop] stop</system-message>"},
            {"role": "assistant", "content": "noted"},
            {"role": "user", "content": "<system-message>10 lines stashed to [stash abcdef123456]</system-message>"},
            {"role": "user", "content": "<system-message>[trigger heartbeat] check</system-message>"},
            {"role": "assistant", "content": "nothing to do"},
        ]
        (primary / "messages.jsonl").write_text("".join(json.dumps(m) + "\n" for m in quiet_msgs))
        out = sd.compute_digest(primary_dir=str(primary), state_path=str(state), now=1000.0)
        self.assertEqual(out, "")

        # 2. Identical consecutive tool loop + repeated errors -> compact digest
        noisy_msgs = [
            {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": "BASH", "arguments": "{\"cmd\":\"ps\"}"}}]},
            {"role": "tool", "tool_call_id": "1", "content": "error: fail"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "2", "function": {"name": "BASH", "arguments": "{\"cmd\":\"ps\"}"}}]},
            {"role": "tool", "tool_call_id": "2", "content": "error: fail"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "3", "function": {"name": "BASH", "arguments": "{\"cmd\":\"ps\"}"}}]},
            {"role": "tool", "tool_call_id": "3", "content": "ok"},
        ]
        with (primary / "messages.jsonl").open("a") as f:
            for m in noisy_msgs:
                f.write(json.dumps(m) + "\n")
        out2 = sd.compute_digest(primary_dir=str(primary), state_path=str(state), now=1100.0)
        self.assertIn("[surprisal digest]", out2)
        self.assertIn("tool_loop", out2)
        self.assertIn("repeated_tool_errors", out2)

        # 3. The watcher took no bounded action on that wake: each woken element settles as a loss (v = 0)
        (primary / "MEMORY.md").write_text("a" * 9000)
        out3 = sd.compute_digest(primary_dir=str(primary), state_path=str(state), now=1300.0)
        self.assertIn("memory_near_limit", out3)
        ledger = json.loads((primary / "anneal/ledger.json").read_text())
        self.assertEqual((ledger["wake:tool_loop"]["I"], round(ledger["wake:tool_loop"]["x"], 3)), (8.0, 0.585))
        self.assertNotIn("open", ledger["wake:tool_loop"])

        # 4. Unbounded-downside signals never run the do-nothing state live, however hardened it is
        ledger["wake:high_stakes_action"] = {"state": "rest", "I": 100.0, "x": 0.0}
        (primary / "anneal/ledger.json").write_text(json.dumps(ledger))
        with (primary / "messages.jsonl").open("a") as f:
            f.write(json.dumps({"role": "assistant", "content": "", "tool_calls": [{"id": "4", "function": {"name": "BASH", "arguments": "{\"cmd\":\"sudo rm -rf /tmp/x\"}"}}]}) + "\n")
        out4 = sd.compute_digest(primary_dir=str(primary), state_path=str(state), now=1310.0)
        self.assertIn("high_stakes_action", out4)

        # 5. A busy watcher is never re-woken mid-wake, and nothing is settled until it is idle
        sub_msgs = state.parent / "messages.jsonl"
        sub_msgs.write_text(json.dumps({"role": "assistant", "content": "", "tool_calls": [{"id": "s", "function": {"name": "READ_FILE", "arguments": "{}"}}]}) + "\n")
        before = (primary / "anneal/ledger.json").read_text()
        self.assertEqual(sd.compute_digest(primary_dir=str(primary), state_path=str(state), now=1320.0), "")
        self.assertEqual((primary / "anneal/ledger.json").read_text(), before)
        sub_msgs.unlink()

    def test_surprisal_digest_handles_rewrites_slow_loops_and_late_actions(self):
        sd = self._load_mod("opt/subconscious/surprisal_digest.py", "surprisal_digest_edge")
        primary = self.root / "agent_edge"
        primary.mkdir()
        state = self.root / "sub_edge/.surprisal_state.json"

        # 1. Transcript rewrite after _flush_trigger_over_idle collapses an idle pair
        m1 = {"role": "user", "content": "anchor line"}
        idle_t = {"role": "user", "content": "<system-message>[trigger heartbeat] " + ("x" * 200) + "</system-message>"}
        idle_r = {"role": "assistant", "content": "idle reply " + ("y" * 200)}
        (primary / "messages.jsonl").write_text("".join(json.dumps(m) + "\n" for m in (m1, idle_t, idle_r)))
        self.assertEqual(sd.compute_digest(primary_dir=str(primary), state_path=str(state), now=1000.0), "")

        # Rewrite replaces idle pair with shorter high-stakes tool call, then grows past old offset
        hs = {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": "BASH", "arguments": "{\"cmd\":\"sudo id\"}"}}]}
        pad = {"role": "tool", "tool_call_id": "1", "content": "uid=0 " + ("z" * 500)}
        (primary / "messages.jsonl").write_text("".join(json.dumps(m) + "\n" for m in (m1, hs, pad)))
        out = sd.compute_digest(primary_dir=str(primary), state_path=str(state), now=1060.0)
        self.assertIn("high_stakes_action", out)

        # 2. An action stays unscored until the primary has had a chance to act on it, then earns credit
        (primary / "anneal").mkdir(exist_ok=True)
        (primary / "anneal/events.jsonl").write_text(json.dumps({"ts": 1070.0, "kind": "nudge", "materiality": "security", "primary_lines": 3}) + "\n")
        self.assertEqual(sd.compute_digest(primary_dir=str(primary), state_path=str(state), now=1100.0), "")
        self.assertIn("open", json.loads((primary / "anneal/ledger.json").read_text())["wake:high_stakes_action"])
        with (primary / "messages.jsonl").open("a") as f:
            f.write(json.dumps({"role": "assistant", "content": "Reverted the sudo change."}) + "\n")
        sd.compute_digest(primary_dir=str(primary), state_path=str(state), now=1400.0)
        el = json.loads((primary / "anneal/ledger.json").read_text())["wake:high_stakes_action"]
        self.assertEqual(el["x"], 0.0)  # the caught mutation is evidence for waking: banked as inertia, heat stays at 0
        self.assertGreater(el["I"], 8.0)

        # 3. Slow tool loop spanning 3 separate scans is detected via persisted last_tool_sig/run
        poll = {"role": "assistant", "content": "", "tool_calls": [{"id": "p", "function": {"name": "BASH", "arguments": "{\"cmd\":\"git status\"}"}}]}
        for step, ts in enumerate((1500.0, 1560.0, 1620.0), 1):
            with (primary / "messages.jsonl").open("a") as f:
                f.write(json.dumps(poll) + "\n")
            res = sd.compute_digest(primary_dir=str(primary), state_path=str(state), now=ts)
            if step < 3:
                self.assertEqual(res, "")
            else:
                self.assertIn("tool_loop", res)

    def test_surprisal_digest_recurring_memory_alert_backs_off(self):
        sd = self._load_mod("opt/subconscious/surprisal_digest.py", "surprisal_digest_mem")
        primary = self.root / "agent_mem"
        primary.mkdir()
        state = self.root / "sub_mem/.surprisal_state.json"
        (primary / "MEMORY.md").write_text("m" * 9000)

        # Every no-op wake adds 0.585 bits of heat against waking; eight clear the authored 1 + log2(9) bits and
        # the do-nothing state takes over holding only those 4.7 bits. Its own failure (the alert persists) reheats
        # waking six checks later, at 1 + log2(1 + 4.7) bits.
        wakes = [bool(sd.compute_digest(primary_dir=str(primary), state_path=str(state), now=1000.0 + 60 * i)) for i in range(18)]
        self.assertEqual(wakes, [True] * 8 + [False] * 6 + [True] * 4)
        ledger = json.loads((primary / "anneal/ledger.json").read_text())["wake:memory_near_limit"]
        self.assertEqual((ledger["state"], round(ledger["I"], 2)), ("act", 3.51))

    def test_surprisal_digest_resets_tool_streak_between_requests(self):
        sd = self._load_mod("opt/subconscious/surprisal_digest.py", "surprisal_digest_reset")
        primary = self.root / "agent_reset"
        primary.mkdir()
        state = self.root / "sub_reset/.surprisal_state.json"

        # 3 independent completed requests calling the same tool must NOT trigger tool_loop
        for i, ts in enumerate((1000.0, 1060.0, 1120.0), 1):
            turn = [
                {"role": "user", "content": f"check status {i}"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "function": {"name": "BASH", "arguments": "{\"cmd\":\"git status\"}"}}]},
                {"role": "tool", "tool_call_id": f"c{i}", "content": "clean"},
                {"role": "assistant", "content": "all clean"},
            ]
            with (primary / "messages.jsonl").open("a") as f:
                for m in turn:
                    f.write(json.dumps(m) + "\n")
            res = sd.compute_digest(primary_dir=str(primary), state_path=str(state), now=ts)
            self.assertNotIn("tool_loop", res)

        # Background tool completions ([bg ...]) between identical calls must NOT reset the loop streak
        for i, ts in enumerate((1200.0, 1260.0, 1320.0), 1):
            step_msgs = [
                {"role": "assistant", "content": "", "tool_calls": [{"id": f"b{i}", "function": {"name": "BASH", "arguments": "{\"cmd\":\"sleep 35 && echo poll\"}"}}]},
                {"role": "tool", "tool_call_id": f"b{i}", "content": f"[backgrounded bg/abc{i}]"},
                {"role": "user", "content": f"<system-message>[bg abc{i} done, tc:b{i}] poll</system-message>"},
            ]
            with (primary / "messages.jsonl").open("a") as f:
                for m in step_msgs:
                    f.write(json.dumps(m) + "\n")
            res = sd.compute_digest(primary_dir=str(primary), state_path=str(state), now=ts)
            if i < 3:
                self.assertEqual(res, "")
            else:
                self.assertIn("tool_loop", res)

    def test_surprisal_digest_remembers_operator_reply_for_escalations(self):
        sd = self._load_mod("opt/subconscious/surprisal_digest.py", "surprisal_digest_esc")
        primary = self.root / "agent_esc"
        primary.mkdir()
        (primary / "anneal").mkdir()
        state = self.root / "sub_esc/.surprisal_state.json"

        # Escalation at t=1000, operator replies via Telegram at t=1100
        (primary / "anneal/events.jsonl").write_text(json.dumps({"ts": 1000.0, "kind": "escalate", "name": "runway"}) + "\n")
        (primary / "messages.jsonl").write_text(json.dumps({"role": "user", "content": "<system-message>[telegram 1] topped up</system-message>"}) + "\n")
        self.assertEqual(sd.compute_digest(primary_dir=str(primary), state_path=str(state), now=1120.0), "")

        # Later idle scan (>600s after escalation) must still treat it as acknowledged
        self.assertEqual(sd.compute_digest(primary_dir=str(primary), state_path=str(state), now=1700.0), "")

        # A newer escalation without a subsequent Telegram reply does trigger stale_escalation
        with (primary / "anneal/events.jsonl").open("a") as f:
            f.write(json.dumps({"ts": 2000.0, "kind": "escalate", "name": "runway2"}) + "\n")
        self.assertIn("stale_escalation", sd.compute_digest(primary_dir=str(primary), state_path=str(state), now=2700.0))

        # A Telegram message preceding an escalation in the same scan must NOT acknowledge the later escalation
        with (primary / "messages.jsonl").open("a") as f:
            f.write(json.dumps({"role": "user", "content": "<system-message>[telegram 2] earlier chat</system-message>"}) + "\n")
            f.write(json.dumps({"role": "user", "content": "<system-message>[trigger escalate-runway3] alert</system-message>"}) + "\n")
        with (primary / "anneal/events.jsonl").open("a") as f:
            f.write(json.dumps({"ts": 3020.0, "kind": "escalate", "name": "runway3"}) + "\n")
        sd.compute_digest(primary_dir=str(primary), state_path=str(state), now=3060.0)
        self.assertIn("stale_escalation", sd.compute_digest(primary_dir=str(primary), state_path=str(state), now=3700.0))

    def test_surprisal_digest_quiet_idle_vs_outward_deliverables(self):
        sd = self._load_mod("opt/subconscious/surprisal_digest.py", "surprisal_digest_outward")
        primary = self.root / "agent_outward"
        primary.mkdir()
        state = self.root / "sub_outward/.surprisal_state.json"

        # 1. Quiet/idle activity stays completely silent: heartbeats, self-echoes, [bg ...] private ack,
        #    short trivial reply, and internal runtime file write (triggers/)
        idle_msgs = [
            {"role": "user", "content": "<system-message>[trigger heartbeat] ping</system-message>"},
            {"role": "assistant", "content": "Nothing to report on this quiet heartbeat check."},
            {"role": "user", "content": "<system-message>[trigger subconscious-note] fyi</system-message>"},
            {"role": "assistant", "content": "Acknowledged, keeping this in mind going forward."},
            {"role": "user", "content": "<system-message>[bg deadbeef done, tc:1] ok</system-message>"},
            {"role": "assistant", "content": "Background job completed with no issues to report."},
            {"role": "user", "content": "[telegram 10] thanks"},
            {"role": "assistant", "content": "You're welcome!"},
            {"role": "user", "content": "[telegram 10b] status?"},
            {"role": "assistant", "content": "Project status is green."},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "w0", "function": {"name": "WRITE_FILE", "arguments": "{\"path\":\"agent/triggers/heartbeat.json\",\"content\":\"{}\"}"}}]},
            {"role": "tool", "tool_call_id": "w0", "content": "ok"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "e0", "function": {"name": "EDIT_FILE", "arguments": "{\"path\":\"brief.md\",\"old\":\"missing\",\"new\":\"x\"}"}}]},
            {"role": "tool", "tool_call_id": "e0", "content": "error: OLD not found in brief.md"},
        ]
        (primary / "messages.jsonl").write_text("".join(json.dumps(m) + "\n" for m in idle_msgs))
        self.assertEqual(sd.compute_digest(primary_dir=str(primary), state_path=str(state), now=1000.0), "")

        # 1b. Heartbeat trigger and its long tool-free reply landing in separate scans must still stay silent
        with (primary / "messages.jsonl").open("a") as f:
            f.write(json.dumps({"role": "user", "content": "<system-message>[trigger heartbeat] check</system-message>"}) + "\n")
        self.assertEqual(sd.compute_digest(primary_dir=str(primary), state_path=str(state), now=1020.0), "")
        with (primary / "messages.jsonl").open("a") as f:
            f.write(json.dumps({"role": "assistant", "content": "Checked everything on heartbeat and nothing needs attention."}) + "\n")
        self.assertEqual(sd.compute_digest(primary_dir=str(primary), state_path=str(state), now=1040.0), "")

        # 2. Quiet substantive outward reply (no errors/loops) wakes subc with outward_reply
        with (primary / "messages.jsonl").open("a") as f:
            f.write(json.dumps({"role": "user", "content": "[telegram 11] What is our enterprise price?"}) + "\n")
            f.write(json.dumps({"role": "assistant", "content": "Our enterprise tier is $99/month with unlimited seats."}) + "\n")
        out_reply = sd.compute_digest(primary_dir=str(primary), state_path=str(state), now=1060.0)
        self.assertIn("[surprisal digest]", out_reply)
        self.assertIn("outward_reply", out_reply)

        # 3. The unacted wake settles as a loss for outward_reply only; file_deliverable is its own element
        with (primary / "messages.jsonl").open("a") as f:
            f.write(json.dumps({"role": "user", "content": "[telegram 12] Write a quick note"}) + "\n")
            f.write(json.dumps({"role": "assistant", "content": "", "tool_calls": [{"id": "w_cd", "function": {"name": "WRITE_FILE", "arguments": "{\"path\":\"note.md\",\"content\":\"hi\"}"}}]}) + "\n")
            f.write(json.dumps({"role": "tool", "tool_call_id": "w_cd", "content": "wrote note.md"}) + "\n")
            f.write(json.dumps({"role": "assistant", "content": "Wrote note.md for you, let me know if you need anything else."}) + "\n")
        out_note = sd.compute_digest(primary_dir=str(primary), state_path=str(state), now=1120.0)
        self.assertIn("file_deliverable", out_note)
        reply = json.loads((primary / "anneal/ledger.json").read_text())["wake:outward_reply"]
        self.assertEqual((reply["I"], round(reply["x"], 3)), (8.0, 0.585))

        # 4. Quiet WRITE_FILE deliverable (e.g., report.md) keeps waking subc while its record pays
        with (primary / "messages.jsonl").open("a") as f:
            f.write(json.dumps({"role": "assistant", "content": "", "tool_calls": [{"id": "w1", "function": {"name": "WRITE_FILE", "arguments": "{\"path\":\"/tmp/eval/report.md\",\"content\":\"# Report\"}"}}]}) + "\n")
            f.write(json.dumps({"role": "tool", "tool_call_id": "w1", "content": "ok"}) + "\n")
        out_file = sd.compute_digest(primary_dir=str(primary), state_path=str(state), now=2500.0)
        self.assertIn("[surprisal digest]", out_file)
        self.assertIn("file_deliverable", out_file)
        self.assertIn("/tmp/eval/report.md", out_file)

        # 5. Quiet EDIT_FILE deliverable wakes subc after subc acted on the prior wake
        (primary / "anneal").mkdir(exist_ok=True)
        (primary / "anneal/events.jsonl").write_text(json.dumps({"ts": 2510.0, "kind": "proposal"}) + "\n")
        with (primary / "messages.jsonl").open("a") as f:
            f.write(json.dumps({"role": "assistant", "content": "", "tool_calls": [{"id": "e1", "function": {"name": "EDIT_FILE", "arguments": "{\"path\":\"brief.md\",\"old\":\"a\",\"new\":\"b\"}"}}]}) + "\n")
            f.write(json.dumps({"role": "tool", "tool_call_id": "e1", "content": "ok"}) + "\n")
        out_edit = sd.compute_digest(primary_dir=str(primary), state_path=str(state), now=2600.0)
        self.assertIn("[surprisal digest]", out_edit)
        self.assertIn("file_deliverable", out_edit)
        self.assertIn("brief.md", out_edit)

    def test_subconscious_boot_is_silent_until_trigger_arrives(self):
        import agent
        import hashlib
        from unittest import mock

        primary = self.root / "agent_boot"
        sub = self.root / "subconscious"
        primary.mkdir()
        sub.mkdir()
        (primary / "messages.jsonl").write_text("")
        (sub / "messages.jsonl").write_text("")

        # Primary boot appends [start] and forces an initial turn (last_hash == "")
        with mock.patch.object(agent, "AGENT_DIR", str(primary)):
            self.assertEqual(agent._init_startup_state(), "")
            self.assertIn("[start]", (primary / "messages.jsonl").read_text())

        # Subconscious boot with empty or idle transcript does NOT append [start] and matches file_hash()
        with mock.patch.object(agent, "AGENT_DIR", str(sub)):
            h = agent._init_startup_state()
            self.assertEqual(h, hashlib.sha256((sub / "messages.jsonl").read_bytes()).hexdigest())
            self.assertEqual((sub / "messages.jsonl").read_text(), "")

            # Idle trailing assistant reply also stays silent at boot
            (sub / "messages.jsonl").write_text(json.dumps({"role": "assistant", "content": "done"}) + "\n")
            h_idle = agent._init_startup_state()
            self.assertEqual(h_idle, hashlib.sha256((sub / "messages.jsonl").read_bytes()).hexdigest())

            # Unanswered trigger still wakes on restart
            with (sub / "messages.jsonl").open("a") as f:
                f.write(json.dumps({"role": "user", "content": "<system-message>[surprisal digest]</system-message>"}) + "\n")
            self.assertEqual(agent._init_startup_state(), "")

    def test_high_stakes_ignores_readonly_and_catches_mutations_plus_context_rot(self):
        sd = self._load_mod("opt/subconscious/surprisal_digest.py", "surprisal_digest_hs_rot")
        primary = self.root / "agent_hs_rot"
        primary.mkdir()
        state = self.root / "sub_hs_rot/.surprisal_state.json"

        # 1. Read-only orientation commands inspecting SOUL.md / config.json stay silent (not high_stakes_action)
        ro_msgs = [
            {"role": "assistant", "content": "", "tool_calls": [{"id": "r1", "function": {"name": "READ_FILE", "arguments": "{\"path\":\"agent/SOUL.md\"}"}}]},
            {"role": "tool", "tool_call_id": "r1", "content": "soul"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "r2", "function": {"name": "READ_FILE", "arguments": "{\"path\":\"agent/config.json\"}"}}]},
            {"role": "tool", "tool_call_id": "r2", "content": "{}"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "r3", "function": {"name": "BASH", "arguments": "{\"cmd\":\"cat agent/SOUL.md && ls -la agent/config.json\"}"}}]},
            {"role": "tool", "tool_call_id": "r3", "content": "ok"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "r4", "function": {"name": "BASH", "arguments": "{\"cmd\":\"grep -n model agent/config.json\"}"}}]},
            {"role": "tool", "tool_call_id": "r4", "content": "ok"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "r5", "function": {"name": "BASH", "arguments": "{\"cmd\":\"grep reboot agent/LIFE.md\"}"}}]},
            {"role": "tool", "tool_call_id": "r5", "content": "ok"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "r6", "function": {"name": "BASH", "arguments": "{\"cmd\":\"cat agent/config.json 2>/dev/null\"}"}}]},
            {"role": "tool", "tool_call_id": "r6", "content": "{}"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "r7", "function": {"name": "BASH", "arguments": "{\"cmd\":\"sed -n '1,20p' agent/SOUL.md 2>&1\"}"}}]},
            {"role": "tool", "tool_call_id": "r7", "content": "soul"},
        ]
        (primary / "messages.jsonl").write_text("".join(json.dumps(m) + "\n" for m in ro_msgs))
        self.assertEqual(sd.compute_digest(primary_dir=str(primary), state_path=str(state), now=1000.0), "")

        # 2. Mutating SOUL.md / config.json via BASH redirection or sed -e ... -i triggers high_stakes_action
        with (primary / "messages.jsonl").open("a") as f:
            f.write(json.dumps({"role": "assistant", "content": "", "tool_calls": [{"id": "m1", "function": {"name": "BASH", "arguments": "{\"cmd\":\"echo x >> agent/SOUL.md\"}"}}]}) + "\n")
            f.write(json.dumps({"role": "tool", "tool_call_id": "m1", "content": "ok"}) + "\n")
        out_mut = sd.compute_digest(primary_dir=str(primary), state_path=str(state), now=1060.0)
        self.assertIn("high_stakes_action", out_mut)
        self.assertIn("Transcript:", out_mut)

        with (primary / "messages.jsonl").open("a") as f:
            f.write(json.dumps({"role": "assistant", "content": "", "tool_calls": [{"id": "m2", "function": {"name": "BASH", "arguments": "{\"cmd\":\"sed -e 's/a/b/' -i agent/config.json\"}"}}]}) + "\n")
            f.write(json.dumps({"role": "tool", "tool_call_id": "m2", "content": "ok"}) + "\n")
        out_sed = sd.compute_digest(primary_dir=str(primary), state_path=str(state), now=1120.0)
        self.assertIn("high_stakes_action", out_sed)

        # 3. Transcript rot pressure (>= 40 lines or >= 40% of context_tokens budget) wakes subc with context_rot
        primary_rot = self.root / "agent_rot"
        primary_rot.mkdir()
        state_rot = self.root / "sub_rot/.surprisal_state.json"
        rot_msgs = [{"role": "user", "content": f"<system-message>[start] line {i}</system-message>"} for i in range(42)]
        (primary_rot / "messages.jsonl").write_text("".join(json.dumps(m) + "\n" for m in rot_msgs))
        out_rot = sd.compute_digest(primary_dir=str(primary_rot), state_path=str(state_rot), now=2000.0)
        self.assertIn("context_rot", out_rot)
        self.assertIn("Transcript: 42 lines", out_rot)

        # Small context_tokens budget triggers context_rot even below 40 lines
        primary_small = self.root / "agent_rot_small"
        primary_small.mkdir()
        (primary_small / "config.json").write_text(json.dumps({"context_tokens": 500}))
        (primary_small / "messages.jsonl").write_text("".join(json.dumps({"role": "user", "content": "x" * 200}) + "\n" for _ in range(5)))
        out_small = sd.compute_digest(primary_dir=str(primary_small), state_path=str(self.root / "sub_rot_small/.surprisal_state.json"), now=2100.0)
        self.assertIn("context_rot", out_small)

    def test_subconscious_per_wake_round_cap(self):
        from unittest import mock
        import agent
        primary = self.root / "agent"
        sub = self.root / "subconscious"
        primary.mkdir(exist_ok=True)
        sub.mkdir(exist_ok=True)

        def make_wake(n_rounds):
            msgs = [{"role": "user", "content": "<system-message>[surprisal digest]</system-message>"}]
            for i in range(n_rounds):
                msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"t{i}", "function": {"name": "BASH", "arguments": "{\"cmd\":\"ls\"}"}}]})
                msgs.append({"role": "tool", "tool_call_id": f"t{i}", "content": "ok"})
            return msgs

        def with_budget(msgs, n):
            return [{"role": "user", "content": f"<system-message>[surprisal digest] budget={n} signals=x</system-message>"}] + msgs[1:]

        msgs_4 = make_wake(4)
        self.assertEqual(agent._wake_tool_rounds(msgs_4), 4)
        msgs_with_bg = msgs_4 + [{"role": "user", "content": "<system-message>[bg t3] finished</system-message>"}]
        self.assertEqual(agent._wake_tool_rounds(msgs_with_bg), 4)

        with mock.patch.object(agent, "AGENT_DIR", str(primary)):
            self.assertFalse(agent._subconscious_round_cap_reached(with_budget(msgs_4, 1), extra_rounds=1))

        with mock.patch.object(agent, "AGENT_DIR", str(sub)):
            # The digest's budget (primary turns governed) is the cap; no budget means one round
            self.assertEqual(agent._wake_budget(with_budget(msgs_4, 5)), 5)
            self.assertFalse(agent._subconscious_round_cap_reached(with_budget(msgs_4, 5)))
            self.assertTrue(agent._subconscious_round_cap_reached(with_budget(msgs_4, 5), extra_rounds=1))
            self.assertTrue(agent._subconscious_round_cap_reached(with_budget(make_wake(2), 2)))
            self.assertEqual(agent._wake_budget(make_wake(0)), 1)
            self.assertTrue(agent._subconscious_round_cap_reached(make_wake(0), extra_rounds=1))
            # A new digest starts a new wake
            msgs_next = with_budget(msgs_4, 4) + [
                {"role": "assistant", "content": "[wake budget (4 rounds) spent; waiting for next digest]"},
                {"role": "user", "content": "<system-message>[surprisal digest] budget=3 signals=y</system-message>"},
            ]
            self.assertEqual(agent._wake_tool_rounds(msgs_next), 0)
            self.assertFalse(agent._subconscious_round_cap_reached(msgs_next))

    def test_prune_antithrash_and_tool_loop_suppresses_context_rot(self):
        from unittest import mock
        import agent
        prune_mod = self._load_mod("opt/tools/stash_messages.py", "prune_antithrash")
        sd = self._load_mod("opt/subconscious/surprisal_digest.py", "surprisal_digest_loop_rot")

        primary = self.root / "agent_antithrash"
        sub = self.root / "subconscious_antithrash"
        primary.mkdir()
        sub.mkdir()

        with mock.patch.object(agent, "AGENT_DIR", str(sub)), mock.patch.dict(
            agent.CFG, {"primary_dir": str(primary)}
        ):
            # 1. First PRUNE succeeds
            r1 = prune_mod.run({"start": 1, "end": 10, "reason": "stale context"})
            self.assertIn("will stash lines 1-10", r1)

            # 2. Second PRUNE while trigger is still pending is refused with loop_break hint
            r2 = prune_mod.run({"start": 1, "end": 10, "reason": "retry"})
            self.assertIn("error:", r2)
            self.assertIn("loop_break", r2)

        # 5. Active tool_loop on a >=40-line transcript prioritizes NUDGE(loop_break) and suppresses context_rot
        loop_msgs = [{"role": "user", "content": f"<system-message>[start] line {i}</system-message>"} for i in range(38)]
        for i in range(3):
            loop_msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"l{i}", "function": {"name": "BASH", "arguments": "{\"cmd\":\"cat out/release1.txt\"}"}}]})
            loop_msgs.append({"role": "tool", "tool_call_id": f"l{i}", "content": "same"})
        (primary / "messages.jsonl").write_text("".join(json.dumps(m) + "\n" for m in loop_msgs))
        out = sd.compute_digest(primary_dir=str(primary), state_path=str(sub / ".surprisal_state.json"), now=3000.0)
        self.assertIn("tool_loop", out)
        self.assertIn("loop_break", out)
        self.assertNotIn("context_rot", out)

        # 6. Short reply with factual number/currency still wakes subc
        primary_fact = self.root / "agent_short_fact"
        primary_fact.mkdir()
        (primary_fact / "messages.jsonl").write_text(
            json.dumps({"role": "user", "content": "[telegram 99] revenue?"}) + "\n"
            + json.dumps({"role": "assistant", "content": "Revenue is $4.2M."}) + "\n"
        )
        out_fact = sd.compute_digest(primary_dir=str(primary_fact), state_path=str(self.root / "sub_fact/.surprisal_state.json"), now=3100.0)
        self.assertIn("outward_reply", out_fact)

        # 7. loop_break nudge flushes immediately after a tool result during an active tool loop,
        #    while non-loop-break triggers still wait for idle
        primary_flush = self.root / "agent_loop_flush"
        primary_flush.mkdir()
        (primary_flush / "trigger-queue").mkdir()
        (primary_flush / "messages.jsonl").write_text(
            json.dumps({"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "BASH", "arguments": "{\"cmd\":\"cat x\"}"}}]}) + "\n"
            + json.dumps({"role": "tool", "tool_call_id": "c1", "content": "x"}) + "\n"
        )
        (primary_flush / "trigger-queue/001.json").write_text(
            json.dumps({"role": "user", "content": "<system-message>[trigger heartbeat] ping</system-message>"})
        )
        (primary_flush / "trigger-queue/002.json").write_text(
            json.dumps({"role": "user", "content": "<system-message>[trigger subconscious-break] [loop_break] stop repeating cat x</system-message>"})
        )
        with mock.patch.object(agent, "AGENT_DIR", str(primary_flush)):
            agent._flush_trigger_over_idle()
        flushed = [json.loads(l) for l in (primary_flush / "messages.jsonl").read_text().splitlines()]
        self.assertEqual(len(flushed), 3)
        self.assertIn("[loop_break]", flushed[-1]["content"])
        self.assertTrue((primary_flush / "trigger-queue/001.json").exists())
        self.assertFalse((primary_flush / "trigger-queue/002.json").exists())


class StashDirectiveTests(unittest.TestCase):
    def test_directive_stays_in_the_transcript_until_its_stash_lands(self):
        from unittest import mock
        import agent
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "messages.jsonl"
            rows = [{"role": "assistant", "content": f"step {i}"} for i in range(4)]
            rows.append({"role": "user", "content": "<system-message>[trigger subconscious-stash] STASH_MESSAGE: 1 2</system-message>"})
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            seen = []
            with mock.patch.object(agent, "AGENT_DIR", d), mock.patch.object(agent, "life"), \
                    mock.patch.object(agent, "stash_messages", lambda a, skip=None: seen.append((a, "STASH_MESSAGE" in path.read_text()))):
                agent._exec_stash_directive("1 2")
            self.assertEqual(seen, [({"start": 1, "end": 2}, True)])
            self.assertNotIn("STASH_MESSAGE", path.read_text())

    def test_directive_leaves_in_its_stash_rewrite_and_all_covers_every_turn(self):
        from unittest import mock
        import agent
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "messages.jsonl"
            pathlib.Path(d, "blobs").mkdir()
            rows = [{"role": "assistant", "content": f"step {i} " * 20} for i in range(4)]
            rows.append({"role": "user", "content": "<system-message>[trigger subconscious-stash] STASH_MESSAGE: all</system-message>"})
            rows.append({"role": "assistant", "content": "after " * 20})
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            writes, rewrite = [], agent._rewrite_messages
            def spy(f, text):
                writes.append(text)
                return rewrite(f, text)
            with mock.patch.object(agent, "AGENT_DIR", d), mock.patch.object(agent, "BLOB_DIR", f"{d}/blobs"), mock.patch.object(agent, "life"), \
                    mock.patch.object(agent, "llm", return_value={"content": "s"}), mock.patch.object(agent, "_rewrite_messages", spy):
                agent._exec_stash_directive("all")
            self.assertNotIn("STASH_MESSAGE", writes[0])  # gone in the stash's own rewrite: a restart cannot replay it
            self.assertEqual(len(path.read_text().splitlines()), 1)  # nothing left active, the turn after the directive included
            self.assertIn("5 lines stashed", path.read_text())  # the directive left, it was not archived

    def test_a_stash_delivered_after_this_one_lands_waits_for_its_own_turn(self):
        from unittest import mock
        import agent
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "messages.jsonl"
            pathlib.Path(d, "blobs").mkdir()
            rows = [{"role": "assistant", "content": f"step {i} " * 20} for i in range(4)]
            rows.append({"role": "user", "content": "<system-message>[trigger subconscious-stash] STASH_MESSAGE: 1 2</system-message>"})
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            nxt = {"role": "user", "content": "<system-message>[trigger subconscious-stash2] STASH_MESSAGE: all</system-message>"}
            real = agent.stash_messages
            def landed_then_delivered(a, skip=None):  # trigger delivery sees an idle reply last once the stash lands
                out = real(a, skip=skip)
                with open(path, "a") as f:
                    f.write(json.dumps(nxt) + "\n")
                return out
            with mock.patch.object(agent, "AGENT_DIR", d), mock.patch.object(agent, "BLOB_DIR", f"{d}/blobs"), mock.patch.object(agent, "life"), \
                    mock.patch.object(agent, "llm", return_value={"content": "s"}), mock.patch.object(agent, "stash_messages", landed_then_delivered):
                agent._exec_stash_directive("1 2")
            msgs = [json.loads(ln) for ln in path.read_text().splitlines()]
            self.assertEqual([m for m in msgs if "STASH_MESSAGE" in m["content"]], [nxt])
            self.assertIn("2 lines stashed", msgs[0]["content"])

    def test_a_directive_replaced_before_its_stash_reads_the_file_takes_no_other_row_with_it(self):
        from unittest import mock
        import agent
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "messages.jsonl"
            pathlib.Path(d, "blobs").mkdir()
            rows = [{"role": "assistant", "content": f"step {i} " * 20} for i in range(4)]
            rows.append({"role": "user", "content": "<system-message>[trigger subconscious-stash] STASH_MESSAGE: 1 2</system-message>"})
            rows.append({"role": "assistant", "content": "idle"})
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            beat = {"role": "user", "content": "<system-message>[trigger heartbeat] ping</system-message>"}
            real = agent.stash_messages
            def replaced_then_stashed(a, skip=None):  # trigger delivery swaps a trigger + idle reply for the next trigger
                path.write_text("".join(json.dumps(r) + "\n" for r in rows[:4] + [beat]))
                return real(a, skip=skip)
            with mock.patch.object(agent, "AGENT_DIR", d), mock.patch.object(agent, "BLOB_DIR", f"{d}/blobs"), mock.patch.object(agent, "life"), \
                    mock.patch.object(agent, "llm", return_value={"content": "s"}), mock.patch.object(agent, "stash_messages", replaced_then_stashed):
                agent._exec_stash_directive("1 2")
            msgs = [json.loads(ln) for ln in path.read_text().splitlines()]
            self.assertIn("2 lines stashed", msgs[0]["content"])  # the requested rows were archived
            self.assertEqual(msgs[1:], rows[2:4] + [beat])  # and the heartbeat that took the directive's place stays


class SingleWriterFenceTests(unittest.TestCase):
    def setUp(self):
        import agent
        self.agent = agent
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = pathlib.Path(temp.name).resolve()
        self.primary, self.sub = self.root / "agent", self.root / "subconscious"
        (self.primary / "anneal" / "proposals").mkdir(parents=True)
        (self.sub / "triggers").mkdir(parents=True)
        (self.primary / "MEMORY.md").write_text("- old\n")
        (self.sub / "triggers" / "primary.json").write_text('{"repeat_s": 60, "cmd": "true"}')

    def _as(self, agent_dir):
        from unittest import mock
        return mock.patch.object(self.agent, "AGENT_DIR", str(agent_dir))

    def _run(self, cmd):
        result = self.agent.bash({"cmd": cmd})
        if isinstance(result, str):
            return result
        return result.communicate(timeout=5)[0]

    def test_unmanaged_memory_stays_writable_by_the_primary(self):
        mem = self.primary / "MEMORY.md"
        with self._as(self.primary):
            self.assertTrue(self.agent.write_file({"path": str(mem), "content": "- a\n"}).startswith("wrote"))
            self.assertTrue(self.agent.edit_file({"path": str(mem), "old": "- a", "new": "- b"}).startswith("edited"))
            self._run(f"echo '- c' >> {mem}")
        self.assertEqual(mem.read_text(), "- b\n- c\n")

    def test_bash_guard_follows_copies_and_every_dir_a_cd_may_leave(self):
        ledger = self.primary / "anneal" / "ledger.json"
        ledger.write_text('{"live": 1}')
        bak = self.root / "bak" / "anneal"
        bak.mkdir(parents=True)
        (bak / "ledger.json").write_text('{"stale": 1}')
        (self.root / "x.txt").write_text("x")
        (self.root / "l2").symlink_to(self.primary / "anneal" / "proposals")
        with self._as(self.primary):
            for cmd in (
                f"cp -r {bak} {self.primary}/",
                f"mv {bak} {self.primary}",
                f"cp -t {self.primary}/anneal {self.root}/x.txt",
                f"ln -s {self.primary}/anneal/proposals {self.root}/l; echo x > {self.root}/l/../ledger.json",
                f"cp -al {self.primary}/anneal {self.root}/hl",
                f"echo x > {self.root}/l2/../ledger.json",
                f"cp -r -T {self.root}/bak {self.primary}",
                f"cd {self.root}/bak && cp --parents anneal/ledger.json {self.primary}/",
                f"sed --in-place=.bak s/live/x/ {ledger}",
                f"cd {self.primary} && (cd /tmp) && rm anneal/ledger.json",
                f'cd {self.root}; echo "("; cd agent; echo ")"; rm anneal/ledger.json',
                f'cd {self.root}; echo ";" cd /tmp; rm agent/anneal/ledger.json',
                f'echo "<<" X\nrm {ledger}\nX',
                f"cat > {self.root}/runbook.md <<'EOF'\nrm {ledger}\nEOF",
            ):
                with self.subTest(cmd=cmd):
                    self.assertTrue(self._run(cmd).startswith("error:"))
            self.assertTrue(self.agent.write_file({"path": str(self.root / "runbook.md"), "content": f"rm {ledger}\n"}).startswith("wrote"))
            self._run(f"cp {self.root}/x.txt {self.primary}/")
            (self.root / "build").mkdir()
            (self.root / "build" / "a.txt").write_text("a")
            self.assertEqual(self._run(f"cp {self.root}/build/* {self.primary}/"), "")
        self.assertEqual(ledger.read_text(), '{"live": 1}')
        self.assertEqual((self.primary / "x.txt").read_text(), "x")
        self.assertEqual((self.primary / "a.txt").read_text(), "a")

    def test_propose_writes_into_the_running_primary_whatever_its_name(self):
        bot = self.root / "mybot"
        bot.mkdir()
        propose = self.agent._load_module("propose_custom_primary_test", pathlib.Path(__file__).resolve().parent / "opt" / "tools" / "propose.py")
        with self._as(bot):
            out = propose.run({"locus": "guidance", "op": "add", "target": "t", "diff": "d", "rationale": "r", "regime": "D"})
        self.assertTrue(out.startswith("created"), out)
        self.assertEqual(len(list((bot / "anneal" / "proposals").glob("*.json"))), 1)
        self.assertEqual(list((self.primary / "anneal" / "proposals").iterdir()), [])

    def test_managed_memory_and_anneal_state_reject_direct_writes(self):
        anneal_dir = self.primary / "anneal"
        for name, managed in (("ledger.json", {"unit:a": {"state": "act", "I": 0.0, "x": 0.0, "text": "old"}}), ("units.json", {"a": {"text": "old"}})):
            with self.subTest(managed_by=name):
                (anneal_dir / "ledger.json").write_text("{}")
                (anneal_dir / name).write_text(json.dumps(managed))
                (anneal_dir / "edits.json").write_text('{"edits": []}')
                before = {f: f.read_text() for f in (self.primary / "MEMORY.md", anneal_dir / "ledger.json", anneal_dir / "edits.json")}
                with self._as(self.primary):
                    for path in before:
                        for result in (self.agent.write_file({"path": str(path), "content": "x"}),
                                       self.agent.edit_file({"path": str(path), "old": before[path][:2], "new": "x"}),
                                       self._run(f"echo x > {path}"), self._run(f"rm -f {path}")):
                            self.assertTrue(result.startswith("error:") and "single writer" in result and "PROPOSE" in result, result)
                    traversal = self.primary / "memory" / ".." / "anneal" / "edits.json"
                    self.assertTrue(self.agent.write_file({"path": str(traversal), "content": "x"}).startswith("error:"))
                self.assertEqual({f: f.read_text() for f in before}, before)
                (anneal_dir / name).unlink()

    def test_anneal_state_and_proposal_dropbox_are_fenced_but_propose_and_reads_pass(self):
        edits = self.primary / "anneal" / "edits.json"
        edits.write_text('{"edits": []}')
        pdir = self.primary / "anneal" / "proposals"
        forged = '{"locus": "guidance", "op": "refine", "target": "u", "diff": "x", "rationale": "r", "regime": "D", "verified": true}'
        with self._as(self.primary):
            self.assertTrue(self.agent.write_file({"path": str(edits), "content": "{}"}).startswith("error:"))
            # the live trace: a self-certified proposal written straight into the drop-box
            for result in (self.agent.write_file({"path": str(pdir / "p.json"), "content": forged}),
                           self._run(f"cd {self.primary} && cat > anneal/proposals/$(date +%s)-p.json <<'EOF'\n{forged}\nEOF")):
                self.assertTrue(result.startswith("error:") and "PROPOSE" in result, result)
            self.assertEqual(list(pdir.iterdir()), [])
            propose = self.agent._load_module("propose_fence_test", pathlib.Path(__file__).resolve().parent / "opt" / "tools" / "propose.py")
            self.assertTrue(propose.run({"locus": "guidance", "op": "add", "target": "t", "diff": "d", "rationale": "r", "regime": "D"}).startswith("created"))
            self.assertNotIn("verified", json.loads(next(pdir.glob("*.json")).read_text()))
            self.assertIn('"edits"', self._run(f"cat {edits} > {self.root / 'copy.json'}; cp {edits} {self.root / 'b.json'}; cat {self.root / 'b.json'}"))

    def test_subconscious_cannot_overwrite_or_delete_its_own_triggers_or_primary_memory(self):
        trig = self.sub / "triggers" / "primary.json"
        with self._as(self.sub):
            for result in (self.agent.write_file({"path": str(trig), "content": "{}"}),
                           self.agent.edit_file({"path": str(trig), "old": "true", "new": "false"}),
                           self._run(f"rm {trig}"), self._run(f"rm -rf {self.sub / 'triggers'}"),
                           self._run(f"echo ok; rm {self.sub / 'triggers'}/*"), self._run(f"mv {trig} {self.root}")):
                self.assertTrue(result.startswith("error:") and "wake triggers" in result, result)
            self.assertTrue(self.agent.write_file({"path": str(self.primary / "MEMORY.md"), "content": "x"}).startswith("error:"))
            self.assertTrue(self.agent.write_file({"path": str(self.sub / "MEMORY.md"), "content": "- own\n"}).startswith("wrote"))
        self.assertEqual(trig.read_text(), '{"repeat_s": 60, "cmd": "true"}')
        self.assertEqual((self.primary / "MEMORY.md").read_text(), "- old\n")
        with self._as(self.primary):  # the primary keeps its own triggers
            heartbeat = self.primary / "triggers" / "heartbeat.json"
            heartbeat.parent.mkdir()
            self.assertTrue(self.agent.write_file({"path": str(heartbeat), "content": "{}"}).startswith("wrote"))


if __name__ == "__main__":
    unittest.main()
