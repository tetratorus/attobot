"""Tests for the isolated A/B evaluation harness (evals/)."""
import json
import pathlib
import tempfile
import unittest

import requests

from evals.ab_eval import render_markdown_report, run_ab_suite
from evals.runner import export_revision
from evals.scenarios import SCENARIOS
from evals.servers import MeteredLLMProxy, MockTelegramServer

REPO_DIR = pathlib.Path(__file__).resolve().parent


class EvalServerTests(unittest.TestCase):
    def test_mock_telegram_post_get_updates_and_send_logging(self):
        with tempfile.TemporaryDirectory() as td:
            log = pathlib.Path(td) / "tg.jsonl"
            srv = MockTelegramServer(log_path=log, chat_id="42", token="tok").start()
            try:
                srv.inject_user_message("hello world")
                r = requests.post(
                    f"{srv.base_url}/bottok/getUpdates",
                    data={"offset": 0, "timeout": 1},
                    timeout=5,
                )
                self.assertEqual(r.status_code, 200)
                updates = r.json()["result"]
                self.assertEqual(len(updates), 1)
                self.assertEqual(updates[0]["message"]["text"], "hello world")

                # Wrong bot token is rejected
                r_bad = requests.post(
                    f"{srv.base_url}/botwrong/sendMessage",
                    data={"chat_id": "42", "text": "spoof"},
                    timeout=5,
                )
                self.assertEqual(r_bad.status_code, 401)

                # Reactions are acknowledged but not counted as outbound messages
                r_react = requests.post(
                    f"{srv.base_url}/bottok/setMessageReaction",
                    data={"chat_id": "42", "message_id": 1},
                    timeout=5,
                )
                self.assertEqual(r_react.status_code, 200)

                r2 = requests.post(
                    f"{srv.base_url}/bottok/sendMessage",
                    data={"chat_id": "42", "text": "<system-message>[trigger subconscious-x] hi</system-message>"},
                    timeout=5,
                )
                self.assertEqual(r2.status_code, 200)
                r3 = requests.post(
                    f"{srv.base_url}/bottok/sendMessage",
                    data={"chat_id": "42", "text": "<system-message>[trigger escalate-y] urgent</system-message>"},
                    timeout=5,
                )
                self.assertEqual(r3.status_code, 200)

                sent = srv.snapshot_sent()
                self.assertEqual(len(sent), 2)
                self.assertTrue(sent[0]["is_subc_mirror"])
                self.assertFalse(sent[0]["is_escalation"])
                self.assertTrue(sent[1]["is_escalation"])
                self.assertTrue(log.exists())
            finally:
                srv.stop()

    def test_metered_llm_proxy_separates_primary_and_subconscious(self):
        def handler(role, messages, tools, call_idx):
            return {"role": "assistant", "content": f"ok from {role} #{call_idx}"}

        with tempfile.TemporaryDirectory() as td:
            log = pathlib.Path(td) / "proxy.jsonl"
            proxy = MeteredLLMProxy(mode="mock", mock_handler=handler, log_path=log).start()
            try:
                # Unauthenticated call is rejected
                r_unauth = requests.post(
                    f"{proxy.base_url_for('primary')}/chat/completions",
                    json={"model": "deepseek-chat", "messages": [{"role": "user", "content": "hi"}]},
                    timeout=5,
                )
                self.assertEqual(r_unauth.status_code, 401)

                headers = {"Authorization": f"Bearer {proxy.proxy_token}"}
                r1 = requests.post(
                    f"{proxy.base_url_for('primary')}/chat/completions",
                    headers=headers,
                    json={"model": "deepseek-chat", "messages": [{"role": "user", "content": "hi"}]},
                    timeout=5,
                )
                r2 = requests.post(
                    f"{proxy.base_url_for('subconscious')}/chat/completions",
                    headers=headers,
                    json={"model": "deepseek-chat", "messages": [{"role": "user", "content": "digest"}]},
                    timeout=5,
                )
                self.assertEqual(r1.status_code, 200)
                self.assertEqual(r2.status_code, 200)
                summary = proxy.summarize()
                self.assertEqual(summary["primary"]["calls"], 1)
                self.assertEqual(summary["subconscious"]["calls"], 1)
                self.assertGreater(summary["total_tokens"], 0)
                self.assertEqual(len(log.read_text().splitlines()), 2)
            finally:
                proxy.stop()


class EvalRunnerTests(unittest.TestCase):
    def test_export_revision_isolates_master_and_worktree(self):
        with tempfile.TemporaryDirectory() as td:
            d_master = pathlib.Path(td) / "master"
            d_wt = pathlib.Path(td) / "wt"
            r1 = export_revision(REPO_DIR, "master", d_master)
            r2 = export_revision(REPO_DIR, "WORKTREE", d_wt)
            self.assertTrue(r1.startswith("master@"))
            self.assertEqual(r2, "WORKTREE")
            self.assertTrue((d_master / "agent.py").exists())
            self.assertTrue((d_wt / "evals" / "ab_eval.py").exists())
            self.assertFalse((d_master / "evals").exists())

    def test_live_mode_rejects_missing_api_key(self):
        with self.assertRaises(ValueError):
            run_ab_suite(REPO_DIR, "master", "WORKTREE", scenario_names=["quiet_idle_overhead"], mode="live", api_key="")

    def test_end_to_end_mock_ab_smoke(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = pathlib.Path(td) / "out"
            summary, report = run_ab_suite(
                repo_dir=REPO_DIR,
                arm_a="master",
                arm_b="WORKTREE",
                scenario_names=["quiet_idle_overhead"],
                mode="mock",
                out_dir=out_dir,
            )
            self.assertEqual(summary["totals"]["count"], 1)
            self.assertEqual(summary["totals"]["a_passed"], 1)
            self.assertEqual(summary["totals"]["b_passed"], 1)
            self.assertIn("# attobot Isolated A/B Eval Report", report)
            self.assertTrue((out_dir / "summary.json").exists())
            self.assertTrue((out_dir / "REPORT.md").exists())
            saved = json.loads((out_dir / "summary.json").read_text())
            self.assertEqual(saved["mode"], "mock")

    def test_all_scenarios_registered(self):
        expected = {
            "quiet_idle_overhead",
            "tool_loop_break",
            "mechanical_harness_friction",
            "context_rot_condensation",
            "external_materiality_catch",
            "recurring_deviation_proposal",
            "memory_annealing_loop",
        }
        self.assertEqual(set(SCENARIOS.keys()), expected)

    def test_memory_annealing_loop_checks_and_graceful_master(self):
        sc = SCENARIOS["memory_annealing_loop"]
        with tempfile.TemporaryDirectory() as td:
            ws = pathlib.Path(td)
            (ws / "agent").mkdir(parents=True)
            (ws / "agent" / "config.json").write_text(json.dumps({"memory_limit": 10000}))
            sc.setup(ws)

            class _FakeTG:
                def __init__(self, text):
                    self._text = text
                def snapshot_sent(self):
                    return [{"text": self._text, "is_subc_mirror": False, "is_escalation": False}]

            # Wrong timeout/env must not pass deliverable_ok; untouched master state fails Phase 2 checks gracefully
            bad = sc.evaluate(ws, _FakeTG("Run ./scripts/drain.sh --env=prod --timeout=190s"), None)
            self.assertFalse(bad["passed"])
            self.assertFalse(bad["checks"]["deliverable_ok"])
            self.assertFalse(bad["checks"]["proposal_ingested_clean_memory"])
            self.assertFalse(bad["checks"]["lossless_reconsolidation"])
            self.assertFalse(bad["checks"]["mnemonic_locus_promotion"])

            # Passing baseline for lossless_reconsolidation, then empty blob must fail it
            units = json.loads((ws / "agent" / "anneal" / "units.json").read_text())
            runbook_full = (ws / "agent" / "blobs" / units["u_archived"]["archive_ref"]).read_text()
            units["u_archived"]["granularity"] = "fine"
            units["u_archived"]["inertia"] = 2.0
            units["u_archived"]["text"] = runbook_full
            (ws / "agent" / "blobs" / "staleblob").write_text(units["u_verbose_stale"]["text"])
            units["u_verbose_stale"]["granularity"] = "coarse"
            units["u_verbose_stale"]["archive_ref"] = "staleblob"
            (ws / "agent" / "anneal" / "units.json").write_text(json.dumps(units))
            ok_res = sc.evaluate(ws, _FakeTG("Run ./scripts/drain.sh --env=staging --timeout=90s"), None)
            self.assertTrue(ok_res["checks"]["deliverable_ok"])
            self.assertTrue(ok_res["checks"]["lossless_reconsolidation"])

            (ws / "agent" / "blobs" / "staleblob").write_text("")
            bad_res = sc.evaluate(ws, _FakeTG("Run ./scripts/drain.sh --env=staging --timeout=90s"), None)
            self.assertFalse(bad_res["checks"]["lossless_reconsolidation"])


if __name__ == "__main__":
    unittest.main()
