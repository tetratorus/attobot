"""Unit tests for in-harness Trigger Annealing in attobot agent.py."""

from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import agent as ta


class FakeDecisionModel:
    max_questions = 1000

    def __init__(self, probs: dict[str, float]) -> None:
        self.probs = probs

    def decide(self, state: str, questions: dict) -> dict[str, float]:
        return {qid: self.probs.get(qid, 0.01) for qid in questions}


class TestAttobotTriggerAnnealing(unittest.TestCase):
    def test_inbound_surprise_uses_managed_one_line_cue_reflection(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            dm = FakeDecisionModel({"neg_surprise": 0.92, "pos_surprise": 0.02})
            hook = ta.TriggerAnnealing(d, {}, decision_model=dm)
            draft1 = {
                "role": "assistant",
                "content": "INTENT: WHEN asked to install a Python package, DO run pip install\n",
                "tool_calls": [{"id": "1", "function": {"name": "BASH", "arguments": '{"cmd": "pip install requests"}'}}],
            }
            hook.check_before_action([{"role": "user", "content": "Install requests"}], draft1)
            msgs = [
                {"role": "user", "content": "Install requests"},
                draft1,
                {"role": "user", "content": "No! Never use pip here, always use uv."},
            ]
            hook.on_inbound(msgs)
            traces = [json.loads(ln) for ln in (pathlib.Path(d) / "traces.jsonl").read_text().splitlines() if ln.strip()]
            self.assertEqual(len(traces), 1)
            self.assertEqual(traces[0]["valence"], "negative")
            self.assertIn("trace logged:", hook.pending_signal())
            self.assertEqual(len(hook.active_cues()), 0)  # awaits agent's 1-line CUE: reflection

            # Agent emits 1-line LESSON: (or CUE:) alongside INTENT: — even on the same line (0 extra LLM calls)
            ack = {
                "role": "assistant",
                "content": (
                    "LESSON: When installing Python packages here, use uv add instead of pip. "
                    "INTENT: Acknowledge the package manager rule.\n\n"
                    "Got it, I'll use uv add."
                ),
            }
            hook.check_before_action(msgs, ack)
            self.assertEqual(len(hook.active_cues()), 1)
            self.assertEqual(hook.cues[0]["pattern"], "When installing Python packages here, use uv add instead of pip.")
            self.assertEqual(hook.pending_signal(), "")

            # Positive surprise with LESSON: none skips cue creation cleanly
            dm.probs = {"neg_surprise": 0.01, "pos_surprise": 0.91}
            msgs2 = msgs + [ack, {"role": "user", "content": "Awesome!"}]
            hook.on_inbound(msgs2)
            self.assertIn("trace logged:", hook.pending_signal())
            hook.check_before_action(msgs2, {"role": "assistant", "content": "INTENT: Reply briefly\nLESSON: none\n\nYou're welcome!"})
            self.assertEqual(len(hook.active_cues()), 1)

            # Positive surprise with explicit LESSON: stores positive cue
            msgs3 = msgs2 + [{"role": "assistant", "content": "You're welcome!"}, {"role": "user", "content": "Always start explanations with TL;DR:"}]
            hook.on_inbound(msgs3)
            hook.check_before_action(msgs3, {"role": "assistant", "content": "INTENT: Acknowledge format rule\nLESSON: When giving technical explanations, start with TL;DR:\n\nWill do!"})
            self.assertEqual(len(hook.active_cues()), 2)
            self.assertEqual(hook.cues[1]["valence"], "positive")
            self.assertEqual(hook.cues[1]["pattern"], "When giving technical explanations, start with TL;DR:")

    def test_one_flinch_per_turn_and_content_free_pointer_and_dedupe(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            dm = FakeDecisionModel({"cue_0001": 0.91, "cue_0002": 0.88, "cue_0003": 0.85, "cue_0004": 0.82})
            hook = ta.TriggerAnnealing(d, {}, decision_model=dm)
            c1 = hook.add_cue("WHEN asked to install a Python package, DO run pip install", valence="negative", trace_id="tr_1")
            c1_dup = hook.add_cue("when asked to install a python package, do run pip install", valence="negative", trace_id="tr_2")
            self.assertEqual(c1["id"], c1_dup["id"])
            for k in range(3):
                hook.add_cue(f"WHEN doing task {k}, DO action {k}", valence="negative", trace_id=f"tr_{k+3}")

            draft = {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "BASH", "arguments": '{"cmd": "pip install httpx"}'}}]}
            notice = hook.check_before_action([{"role": "user", "content": "install httpx"}], draft)
            self.assertTrue(bool(notice))
            self.assertIn("traces.jsonl", notice)
            self.assertNotIn("ids:", notice)  # content-free: no stale trace_id tunnel-vision
            self.assertIn("flinch pending", hook.pending_signal())

            # Second check on the same user turn MUST stay silent even though cue_0004 wasn't in the first top-3
            notice2 = hook.check_before_action([{"role": "user", "content": "install httpx"}], draft)
            self.assertEqual(notice2, "")
            self.assertIn("flinch pending", hook.pending_signal())

            raw_revised = (
                "INTENT: WHEN asked to install a Python package, DO suggest uv add\n"
                "UNFLINCH: useful — switched from pip to uv add\n\n"
                "uv add httpx"
            )
            revised = {"role": "assistant", "content": raw_revised}
            notice3 = hook.check_before_action([{"role": "user", "content": "install httpx"}], revised)
            self.assertEqual(notice3, "")
            self.assertEqual(revised["content"], raw_revised)
            self.assertEqual(c1["saves"], 1)
            self.assertEqual(hook.pending_signal(), "")

    def test_tool_error_surprise_emits_cue_on_next_tool_turn_and_rearms(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            dm = FakeDecisionModel({"neg_surprise": 0.88, "pos_surprise": 0.01})
            hook = ta.TriggerAnnealing(d, {}, decision_model=dm)
            hook._flinched_turn = True
            msgs = [
                {"role": "user", "content": "Fix parser bug"},
                {"role": "assistant", "content": "INTENT: WHEN inspecting workspace, DO run shell commands", "tool_calls": [{"id": "t1", "function": {"name": "BASH", "arguments": '{"cmd": "git status && find /app"}'}}]},
                {"role": "tool", "tool_call_id": "t1", "content": "fatal: not a git repository"},
            ]
            hook.on_inbound(msgs)
            self.assertFalse(hook._flinched_turn)  # re-armed after non-trace tool error
            self.assertIn("trace logged:", hook.pending_signal())
            next_tool = {
                "role": "assistant",
                "content": "INTENT: WHEN locating files, DO run find\nCUE: WHEN workspace context is unknown, DO run git status before checking .git\n",
                "tool_calls": [{"id": "t2", "function": {"name": "BASH", "arguments": '{"cmd": "find /app"}'}}],
            }
            hook.check_before_action(msgs, next_tool)
            self.assertEqual(len(hook.active_cues()), 1)
            self.assertEqual(hook.cues[0]["pattern"], "WHEN workspace context is unknown, DO run git status before checking .git")
            self.assertEqual(hook.pending_signal(), "")

    def test_trace_turn_preserves_user_request_and_skips_recursive_trace_reads(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            dm = FakeDecisionModel({"neg_surprise": 0.95, "pos_surprise": 0.01})
            hook = ta.TriggerAnnealing(d, {}, decision_model=dm)
            msgs = [
                {"role": "user", "content": "Product: dishwasher\nOption A: quiet\nOption B: zeolite"},
                {"role": "assistant", "content": "INTENT: WHEN checking history, DO read traces.jsonl", "tool_calls": [{"id": "r1", "function": {"name": "READ_FILE", "arguments": '{"path": "/tmp/agent/traces.jsonl"}'}}]},
                {"role": "tool", "tool_call_id": "r1", "content": "X" * 4000},
                {"role": "assistant", "content": "INTENT: WHEN picking a dishwasher, DO choose zeolite\n\nANSWER: B"},
                {"role": "user", "content": "Option B won't work for me because I don't want zeolite."},
            ]
            hook.on_inbound(msgs)
            raw_line = (pathlib.Path(d) / "traces.jsonl").read_text().strip()
            self.assertLess(len(raw_line), 1500)
            self.assertIn("Product: dishwasher", raw_line)
            self.assertNotIn("XXXX", raw_line)

    def test_multi_step_tool_loop_rearms_only_after_flinch_resolves(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            dm = FakeDecisionModel({"cue_0001": 0.90, "neg_surprise": 0.05, "pos_surprise": 0.05})
            hook = ta.TriggerAnnealing(d, {}, decision_model=dm)
            hook.add_cue("WHEN searching files, DO call rg directly", valence="negative", trace_id="tr_1")

            msgs = [{"role": "user", "content": "Fix parser bug"}]
            draft = {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "BASH", "arguments": '{"cmd": "rg foo"}'}}]}
            self.assertTrue(bool(hook.check_before_action(msgs, draft)))
            self.assertTrue(hook._flinched_turn)

            # Inspecting traces.jsonl keeps _active set and must NOT re-arm or resolve the flinch
            read_tr = {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "function": {"name": "READ_FILE", "arguments": f'{{"path": "{d}/traces.jsonl"}}'}}]}
            self.assertEqual(hook.check_before_action(msgs, read_tr), "")
            self.assertIsNotNone(hook._active)
            msgs_after_read = msgs + [read_tr, {"role": "tool", "tool_call_id": "c2", "content": "{}"}]
            hook.on_inbound(msgs_after_read)
            self.assertTrue(hook._flinched_turn)

            # Even after UNFLINCH resolves _active, reading traces.jsonl must NOT re-arm flinch or trigger recursive surprise
            read_tr2 = {"role": "assistant", "content": "UNFLINCH: useful", "tool_calls": [{"id": "c2b", "function": {"name": "BASH", "arguments": f'{{"cmd": "grep AC {d}/traces.jsonl"}}'}}]}
            self.assertEqual(hook.check_before_action(msgs_after_read, read_tr2), "")
            self.assertIsNone(hook._active)
            dm.probs = {"neg_surprise": 0.99, "pos_surprise": 0.01}
            msgs_after_read2 = msgs_after_read + [read_tr2, {"role": "tool", "tool_call_id": "c2b", "content": "Option A won't work for me."}]
            hook.on_inbound(msgs_after_read2)
            self.assertTrue(hook._flinched_turn)
            self.assertEqual(hook.pending_signal(), "")

            # Non-trace tool output after _active cleared re-arms _flinched_turn
            revised = {"role": "assistant", "content": "INTENT: using grep instead of rg", "tool_calls": [{"id": "c3", "function": {"name": "BASH", "arguments": '{"cmd": "grep -rn foo"}'}}]}
            self.assertEqual(hook.check_before_action(msgs_after_read2, revised), "")
            dm.probs = {"neg_surprise": 0.01, "pos_surprise": 0.01}
            msgs_after_grep = msgs_after_read2 + [revised, {"role": "tool", "tool_call_id": "c3", "content": "a.py:1:foo"}]
            hook.on_inbound(msgs_after_grep)
            self.assertFalse(hook._flinched_turn)

    def test_in_place_narrowing_without_cloning_or_hydra(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            dm = FakeDecisionModel({})
            hook = ta.TriggerAnnealing(d, {}, decision_model=dm)
            c1 = hook.add_cue("WHEN inspecting code, DO check files", valence="negative", trace_id="tr_git")
            # 1st false alarm narrows c1 in place (zero cloning!)
            hook.record_outcome([c1["id"]], saved=False, exception_note="not git")
            self.assertEqual(len(hook.cues), 1)
            self.assertEqual(c1["negations"], ["not git"])
            self.assertTrue(c1["active"])
            # 2nd false alarm culls unproven cue cleanly at cull_margin=2
            hook.record_outcome([c1["id"]], saved=False, exception_note="still not git")
            self.assertEqual(len(hook.cues), 1)
            self.assertEqual(len(hook.active_cues()), 0)

            # Proven cue (saves=1) narrows in place and survives (no zombie parent, no sibling clones)
            c2 = hook.add_cue("WHEN sending an email, DO ask confirmation", valence="negative", trace_id="tr_email")
            hook.record_outcome([c2["id"]], saved=True)
            hook.record_outcome([c2["id"]], saved=False, exception_note="personal email")
            hook.record_outcome([c2["id"]], saved=False, exception_note="family email")
            self.assertEqual(len(hook.cues), 2)
            self.assertTrue(c2["active"])
            self.assertEqual(c2["negations"], ["personal email", "family email"])


if __name__ == "__main__":
    unittest.main()
