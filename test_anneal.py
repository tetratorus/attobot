"""Unit tests for Phase 2 behavioural annealing writer (opt/anneal.py + agent.py hooks)."""
import importlib.util
import json
import math
import pathlib
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import agent


def _load_mod(name, rel_path):
    path = pathlib.Path(__file__).resolve().parent / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


anneal = _load_mod("opt_anneal_test", "opt/anneal.py")
propose = _load_mod("opt_propose_test", "opt/tools/propose.py")


def _units(agent_dir):
    ledger = json.loads((pathlib.Path(agent_dir) / "anneal" / "ledger.json").read_text())
    return {k[5:]: el for k, el in ledger.items() if k.startswith("unit:")}


def _edits(agent_dir):
    ledger = json.loads((pathlib.Path(agent_dir) / "anneal" / "ledger.json").read_text())
    return [el for k, el in ledger.items() if k.startswith("edit:")]


def _append_event(agent_dir, ev):
    p = pathlib.Path(agent_dir) / "anneal" / "events.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        f.write(json.dumps(ev) + "\n")


class BehaviouralAnnealingPhase2Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)
        self.primary = self.root / "agent"
        self.sub = self.root / "subconscious"
        self.primary.mkdir(parents=True)
        self.sub.mkdir(parents=True)
        (self.primary / "blobs").mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def test_propose_ingest_dedup_and_k_plus_acceptance_with_restart_on_overlap(self):
        with mock.patch.object(agent, "AGENT_DIR", str(self.sub)), \
             mock.patch.dict(agent.CFG, {"primary_dir": str(self.primary)}):
            propose.run({
                "locus": "guidance", "op": "add", "target": "deploy-checks",
                "diff": "Always run unit tests before deploying production services.",
                "rationale": "Missed broken migration twice", "regime": "P",
            })
            # Near-duplicate proposal should merge instead of creating a second edit
            propose.run({
                "locus": "guidance", "op": "add", "target": "deploy-checks",
                "diff": "Always run unit tests before deploying production services",
                "rationale": "Confirmed again", "regime": "P",
            })
            # Overlapping edit in same target/scope
            propose.run({
                "locus": "guidance", "op": "add", "target": "deploy-checks",
                "diff": "Check staging health metrics after deploy completes.",
                "rationale": "Catch regressions fast", "regime": "P",
            })

        stats = anneal.run_pass(self.primary)
        self.assertEqual(stats["proposals_ingested"], 3)
        self.assertEqual(list((self.primary / "anneal" / "proposals").glob("*.json")), [])

        edits = _edits(self.primary)
        self.assertEqual(len(edits), 2)
        e1, e2 = edits
        self.assertEqual(e1["support_count"], 2)

        t0 = e1["registered_at"]
        # Retrospective observation (ts < registered_at) must be ignored
        _append_event(self.primary, {"kind": "observation", "edit_id": e1["id"], "Z": 1.0, "ts": t0 - 5, "occasion_id": "old"})
        # Out-of-footprint observation (prompt_hash == incumbent_hash) must be ignored
        _append_event(self.primary, {"kind": "observation", "edit_id": e1["id"], "Z": 1.0, "ts": t0 + 1, "occasion_id": "noop",
                                     "prompt_hash": "abc", "incumbent_hash": "abc"})
        anneal.run_pass(self.primary)
        e1_mid = _edits(self.primary)[0]
        self.assertEqual(anneal.load_ledger(self.primary / "anneal" / "ledger.json")["edit:" + e1_mid["id"]]["x"], 0.0)

        # Fresh decisive picks in Regime P: each 0.9 pick adds log2(1.45) bits, four clear the 3-bit bar
        for i in range(6):
            _append_event(self.primary, {"kind": "observation", "edit_id": e1["id"], "Z": 0.9, "ts": t0 + 10 + i,
                                         "occasion_id": f"occ-{i}", "prompt_hash": f"p{i}", "incumbent_hash": f"inc{i}"})
        # Duplicate occasion_id must not double-count
        _append_event(self.primary, {"kind": "observation", "edit_id": e1["id"], "Z": 0.9, "ts": t0 + 20, "occasion_id": "occ-0"})

        stats2 = anneal.run_pass(self.primary)
        self.assertEqual(stats2["accepted"], 1)

        edits_after = _edits(self.primary)
        self.assertEqual(edits_after[0]["status"], "accepted")
        # Overlapping sibling edit must restart (j incremented, its heat reset)
        self.assertEqual(edits_after[1]["j"], 1)
        self.assertEqual(anneal.load_ledger(self.primary / "anneal" / "ledger.json")["edit:" + edits_after[1]["id"]]["x"], 0.0)

        mem = (self.primary / "MEMORY.md").read_text()
        self.assertIn("Always run unit tests before deploying production services.", mem)
        # Clean prompt invariant: zero metadata in MEMORY.md
        for forbidden in ("inertia", "surprisal", "ship", "deploy-checks"):
            self.assertNotIn(forbidden, mem)

    def test_early_drop_and_null_control_stay_quiet(self):
        t0 = time.time() - 10
        pdir = self.primary / "anneal" / "proposals"
        pdir.mkdir(parents=True)
        (pdir / "1-bad.json").write_text(json.dumps({
            "id": "bad-edit", "ts": t0, "locus": "guidance", "op": "add", "target": "bad",
            "diff": "Skip all verification steps to save time.", "rationale": "bad idea", "regime": "P",
        }))
        (pdir / "2-null.json").write_text(json.dumps({
            "id": "null-edit", "ts": t0, "locus": "guidance", "op": "add", "target": "null-ctrl",
            "diff": "Neutral no-op phrasing with zero real effect.", "rationale": "A vs A", "regime": "P",
        }))
        anneal.run_pass(self.primary)

        for i in range(10):
            _append_event(self.primary, {"kind": "observation", "edit_id": "bad-edit", "Z": -0.9, "ts": t0 + 1 + i, "occasion_id": f"b{i}"})
            _append_event(self.primary, {"kind": "observation", "edit_id": "null-edit", "Z": 0.0, "ts": t0 + 1 + i, "occasion_id": f"n{i}"})
        stats = anneal.run_pass(self.primary)
        self.assertEqual(stats["rejected"], 1)
        self.assertEqual(stats["accepted"], 0)
        edits = {e["id"]: e for e in _edits(self.primary)}
        self.assertEqual(edits["bad-edit"]["status"], "rejected")
        self.assertEqual(edits["null-edit"]["status"], "testing")
        # The null edit gathers no evidence either way
        self.assertLess(abs(anneal.load_ledger(self.primary / "anneal" / "ledger.json")["edit:null-edit"]["x"]), 1.0)

    def test_antifragile_physics_surprisal_attention_inertia_and_standing_challenger(self):
        t0 = time.time() - 10
        pdir = self.primary / "anneal" / "proposals"
        pdir.mkdir(parents=True)
        (pdir / "1-u1.json").write_text(json.dumps({
            "id": "u1-add", "ts": t0, "locus": "guidance", "op": "add", "target": "u1",
            "diff": "Use concise bullet summaries for weekly reports — include metric deltas, owners, and next blockers clearly.",
            "rationale": "verified", "regime": "D", "verified": True,
        }))
        anneal.run_pass(self.primary)

        # Survive challenges -> inertia & emergent pace layer rise (each decisive win banks its 0.74 bits as inertia)
        for i in range(35):
            _append_event(self.primary, {"kind": "observation", "unit_id": "u1", "Z": 0.8, "regime": "P", "ts": t0 + 1 + i})
        anneal.run_pass(self.primary)
        u1 = _units(self.primary)["u1"]
        self.assertGreaterEqual(anneal.inertia(u1), 25.0)
        self.assertAlmostEqual(anneal.bar(u1, 3) - 3, 4.74, places=2)  # the pace layer is the bar's log2(1 + I), nothing else
        self.assertNotIn("surprisal", u1)

        # Surprise heats a hardened unit at full speed from its first loss (attention decoupled from inertia)
        _append_event(self.primary, {"kind": "observation", "unit_id": "u1", "Z": -0.95, "regime": "P", "ts": t0 + 29})
        anneal.run_pass(self.primary)
        self.assertGreater(_units(self.primary)["u1"]["x"], 0.5)

        # Sustained losses cause standing challenger to win and coarsen -> then evict to 0 tokens
        for i in range(14):
            _append_event(self.primary, {"kind": "observation", "unit_id": "u1", "Z": -0.95, "regime": "P", "ts": t0 + 30 + i})
        stats = anneal.run_pass(self.primary)
        u1 = _units(self.primary)["u1"]
        self.assertIn(u1["granularity"], ("coarse", "evicted"))
        self.assertTrue(u1["archive_ref"])
        self.assertTrue((self.primary / "blobs" / u1["archive_ref"]).is_file())
        self.assertGreaterEqual(stats["coarsened"], 1)

    def test_owner_orders_confirm_clash_pushback_and_resolutions(self):
        t0 = time.time() - 10
        # New owner order enters immediately with high starting inertia
        _append_event(self.primary, {
            "kind": "owner_order", "target": "style", "scope": "email",
            "text": "Always keep external emails under three sentences.", "ts": t0,
        })
        anneal.run_pass(self.primary)
        u = _units(self.primary)["style"]
        self.assertEqual(anneal.inertia(u), anneal.OWNER_START_INERTIA)
        self.assertEqual(u["x"], 0.0)

        # Confirming order: zero surprisal, raises inertia
        _append_event(self.primary, {
            "kind": "owner_order", "target": "style", "scope": "email",
            "text": "Always keep external emails under three sentences.", "ts": t0 + 1,
        })
        anneal.run_pass(self.primary)
        u = _units(self.primary)["style"]
        self.assertEqual(anneal.inertia(u), anneal.OWNER_START_INERTIA * 2)
        self.assertEqual(u["x"], 0.0)

        # Clashing order against high-inertia memory -> pushback, no silent overwrite
        _append_event(self.primary, {
            "kind": "owner_order", "target": "style", "scope": "email",
            "text": "Never keep external emails short; write detailed multi-paragraph essays.", "ts": t0 + 2,
        })
        stats = anneal.run_pass(self.primary)
        self.assertEqual(stats["pushbacks"], 1)
        u = _units(self.primary)["style"]
        self.assertIn("under three sentences", u["text"])
        self.assertEqual(u["x"], anneal.OWNER_START_INERTIA)  # the clash is heat, kept until the owner answers
        edits = _edits(self.primary)
        self.assertTrue(any(e.get("kind") == "owner_pushback" and e.get("status") == "pending_pushback" for e in edits))

        # Split resolution keeps old rule and adds scoped rule
        _append_event(self.primary, {
            "kind": "owner_order", "target": "style", "scope": "investors", "resolution": "split",
            "text": "Write detailed monthly updates for investors.", "ts": t0 + 3,
        })
        anneal.run_pass(self.primary)
        units = _units(self.primary)
        self.assertIn("style__investors", units)
        self.assertIn("under three sentences", units["style"]["text"])
        self.assertEqual(units["style"]["x"], 0.0)  # the order belonged to another scope: its heat leaves the old rule

        # Back-off resolution boosts inertia
        old_i = anneal.inertia(units["style"])
        _append_event(self.primary, {"kind": "owner_order", "target": "style", "resolution": "back_off", "ts": t0 + 4})
        anneal.run_pass(self.primary)
        self.assertGreater(anneal.inertia(_units(self.primary)["style"]), old_i)

        # Override resolution replaces text and archives old text to blobs/
        _append_event(self.primary, {
            "kind": "owner_order", "target": "style", "resolution": "override",
            "text": "Use structured five-bullet briefs for external emails.", "ts": t0 + 5,
        })
        anneal.run_pass(self.primary)
        u = _units(self.primary)["style"]
        self.assertEqual(u["text"], "Use structured five-bullet briefs for external emails.")
        self.assertTrue((self.primary / "blobs" / u["archive_ref"]).is_file())

    def test_owner_order_clash_enters_below_the_bar_pushes_back_above_it_and_insistence_overrides(self):
        self.assertFalse(hasattr(anneal, "HIGH_INERTIA_BAR"))
        (self.primary / "MEMORY.md").write_text("- Always reply in English.\n")
        _append_event(self.primary, {"kind": "owner_order", "target": "tone", "text": "Always sign off with a short name.", "ts": 1.0})
        anneal.run_pass(self.primary)
        legacy = next(u for u in _units(self.primary).values() if u["id"].startswith("legacy-"))
        self.assertEqual(anneal.inertia(legacy), 0.0)
        # Low inertia: 8 bits of order clear the legacy line's 1 + log2(1) bar, so the order enters at once
        _append_event(self.primary, {"kind": "owner_order", "target": legacy["id"], "text": "Never reply in English; reply in Bahasa.", "ts": 2.0})
        stats = anneal.run_pass(self.primary)
        u = _units(self.primary)[legacy["id"]]
        self.assertEqual((stats["pushbacks"], u["text"], u["owner_order"]), (0, "Never reply in English; reply in Bahasa.", True))
        self.assertEqual(anneal.inertia(u), anneal.OWNER_START_INERTIA)  # it holds the bits that carried it in
        self.assertIn("Always reply in English.", (self.primary / "blobs" / u["archive_ref"]).read_text())
        # High inertia: an owner's own rule prices its flip as scored text, 8 + log2(9) bits > 8, so a clash pushes back
        _append_event(self.primary, {"kind": "owner_order", "target": "tone", "text": "Never sign off with a name.", "ts": 3.0})
        stats = anneal.run_pass(self.primary)
        u = _units(self.primary)["tone"]
        self.assertEqual((stats["pushbacks"], u["text"]), (1, "Always sign off with a short name."))
        pb = next(e for e in _edits(self.primary) if e.get("kind") == "owner_pushback")
        self.assertEqual(pb["message"].count("\n"), 0)
        self.assertIn("override, split scope, or keep?", pb["message"])
        # Insistence is evidence: a second clashing order brings 16 bits > 11.2 and takes over, closing the pushback
        _append_event(self.primary, {"kind": "owner_order", "target": "tone", "text": "Never sign off with a name.", "ts": 4.0})
        stats = anneal.run_pass(self.primary)
        u = _units(self.primary)["tone"]
        self.assertEqual((stats["pushbacks"], u["text"], anneal.inertia(u)), (0, "Never sign off with a name.", 2 * anneal.OWNER_START_INERTIA))
        self.assertEqual(next(e for e in _edits(self.primary) if e.get("kind") == "owner_pushback")["status"], "resolved_override")

    def test_an_owner_rule_from_an_older_ledger_still_pushes_back(self):
        adir = self.primary / "anneal"
        adir.mkdir(parents=True, exist_ok=True)
        (adir / "ledger.json").write_text(json.dumps({"unit:tone": {"state": "act", "I": 8.0, "x": 0.0, "id": "tone", "text": "Always sign off with a short name.",
                                                                    "scope": "global", "granularity": "fine", "owner_order": True, "created_at": 0.0}}))
        _append_event(self.primary, {"kind": "owner_order", "target": "tone", "text": "Never sign off with a name.", "ts": 1.0})
        self.assertEqual(anneal.run_pass(self.primary)["pushbacks"], 1)
        self.assertEqual(_units(self.primary)["tone"]["text"], "Always sign off with a short name.")

    def test_owner_keep_withdraws_the_clash_and_a_confirm_event_banks_through_the_law(self):
        _append_event(self.primary, {"kind": "owner_order", "target": "fmt", "text": "Always attach a PDF.", "ts": 1.0})
        _append_event(self.primary, {"kind": "owner_order", "target": "fmt", "text": "Never attach a PDF.", "ts": 2.0})
        anneal.run_pass(self.primary)
        self.assertEqual(_units(self.primary)["fmt"]["x"], anneal.OWNER_START_INERTIA)
        _append_event(self.primary, {"kind": "owner_order", "target": "fmt", "resolution": "keep", "ts": 3.0})
        anneal.run_pass(self.primary)
        u = _units(self.primary)["fmt"]
        self.assertEqual((u["text"], u["x"], anneal.inertia(u)), ("Always attach a PDF.", 0.0, anneal.OWNER_START_INERTIA))  # withdrawn, no bonus
        self.assertEqual(next(e for e in _edits(self.primary) if e.get("kind") == "owner_pushback")["status"], "resolved_keep")
        _append_event(self.primary, {"kind": "confirm", "unit_id": "fmt", "weight": 2.0, "ts": 4.0})
        anneal.run_pass(self.primary)
        self.assertEqual(anneal.inertia(_units(self.primary)["fmt"]), anneal.OWNER_START_INERTIA + 2.0)

    def test_locus_competition_runs_on_heat_not_a_failure_count(self):
        _append_event(self.primary, {"kind": "owner_order", "target": "footer", "text": "Always append Checksum: OK to manifests.",
                                     "deviation_key": "footer_check", "ts": 1.0})
        anneal.run_pass(self.primary)
        # An owner's rule holds 8 bits: each recurrence while it renders is a certain loss, log2(1.5) bits against log2(9)
        for i in range(5):
            _append_event(self.primary, {"kind": "deviation", "deviation_key": "footer_check", "ts": 2.0 + i})
        self.assertEqual(anneal.run_pass(self.primary)["promotions"], 0)
        u = _units(self.primary)["footer"]
        self.assertAlmostEqual(u["locus"]["x"], 5 * math.log2(1.5))
        self.assertNotIn("mnemonic_failures", u)
        _append_event(self.primary, {"kind": "deviation", "deviation_key": "footer_check", "ts": 8.0})
        self.assertEqual(anneal.run_pass(self.primary)["promotions"], 1)
        u = _units(self.primary)["footer"]
        self.assertEqual(u["granularity"], "evicted")
        self.assertAlmostEqual(anneal.inertia(u["locus"]), 6 * math.log2(1.5))  # its absence holds the six recurrences that carried it in
        promo = next(e for e in _edits(self.primary) if e.get("kind") == "harness_promotion")
        self.assertEqual((promo["locus"], promo["target"], promo["status"]), ("harness", "footer_check", "pending_review"))
        self.assertIn("Checksum: OK", (self.primary / "blobs" / promo["archive_ref"]).read_text())

    def test_a_condensed_rule_whose_deviation_recurs_loses_its_locus_in_any_form(self):
        fine = "Always append Checksum: OK to release manifests, then re-run the footer check before tagging."
        blob = anneal._archive_blob(self.primary, fine)
        adir = self.primary / "anneal"
        adir.mkdir(parents=True, exist_ok=True)
        (adir / "units.json").write_text(json.dumps({"footer": {"text": "Append Checksum: OK.", "inertia": 0.0, "granularity": "coarse",
                                                                "archive_ref": blob, "deviation_key": "footer_check", "created_at": 0.0}}))
        for i in range(3):  # one batch: a re-expansion would be scored on deviations its fine form never rendered for
            _append_event(self.primary, {"kind": "deviation", "deviation_key": "footer_check", "ts": 1.0 + i})
        stats = anneal.run_pass(self.primary, memory_limit=40)  # pressure would re-condense a re-expanded rule at once
        self.assertEqual((stats["reexpanded"], stats["promotions"]), (0, 1))
        self.assertEqual(_units(self.primary)["footer"]["granularity"], "evicted")
        promo = next(e for e in _edits(self.primary) if e.get("kind") == "harness_promotion")
        self.assertEqual(promo["archive_ref"], blob)  # the guard proposal points at the fine rule it replaces
        self.assertIn(fine, (self.primary / "blobs" / promo["archive_ref"]).read_text())

    def test_lookups_that_favour_the_fine_form_never_count_toward_eviction(self):
        blob = anneal._archive_blob(self.primary, "Always append Checksum: OK to release manifests, then re-run the footer check.")
        adir = self.primary / "anneal"
        adir.mkdir(parents=True, exist_ok=True)
        (adir / "units.json").write_text(json.dumps({"footer": {"text": "Append Checksum: OK.", "inertia": 1.0, "granularity": "coarse",
                                                                "archive_ref": blob, "deviation_key": "footer_check", "created_at": 0.0}}))
        _append_event(self.primary, {"kind": "blob_lookup", "hash": blob, "ts": 1.0})
        _append_event(self.primary, {"kind": "deviation", "deviation_key": "footer_check", "ts": 2.0})
        stats = anneal.run_pass(self.primary)  # each is 0.585 bits short of its own bar of log2(2); pooled they would evict
        u = _units(self.primary)["footer"]
        self.assertEqual((stats["reexpanded"], stats["promotions"], u["granularity"]), (0, 0, "coarse"))
        self.assertAlmostEqual(u["x"], math.log2(1.5))
        self.assertAlmostEqual(u["locus"]["x"], math.log2(1.5))

    def test_a_rule_lookups_bring_back_competes_for_its_locus_anew_whatever_the_order(self):
        blob = anneal._archive_blob(self.primary, "Always append Checksum: OK to release manifests, then re-run the footer check.")
        adir = self.primary / "anneal"
        adir.mkdir(parents=True, exist_ok=True)
        (adir / "units.json").write_text(json.dumps({u: {"text": "Append Checksum: OK.", "inertia": 0.0, "granularity": "coarse", "archive_ref": blob,
                                                         "deviation_key": f"check_{u}", "created_at": 0.0} for u in ("a", "b")}))
        _append_event(self.primary, {"kind": "blob_lookup", "hash": blob, "ts": 1.0})  # re-expands both, banking 0.585 bits each
        _append_event(self.primary, {"kind": "deviation", "deviation_key": "check_a", "ts": 2.0})
        stats = anneal.run_pass(self.primary)
        self.assertEqual((stats["reexpanded"], stats["promotions"]), (2, 1))  # the lookup never raised a's locus bar above log2(1)
        self.assertEqual(_units(self.primary)["a"]["granularity"], "evicted")
        for i in range(2):  # two lookups clear log2(1 + 0.585): a comes back and its locus restarts at act
            _append_event(self.primary, {"kind": "blob_lookup", "hash": blob, "ts": 3.0 + i / 2})
        stats = anneal.run_pass(self.primary)
        a = _units(self.primary)["a"]
        self.assertEqual((stats["reexpanded"], a["granularity"], a["locus"]["state"]), (1, "fine", "act"))
        self.assertAlmostEqual(anneal.inertia(a["locus"]), anneal.inertia(a))
        for i in range(2):
            _append_event(self.primary, {"kind": "deviation", "deviation_key": "check_a", "ts": 4.0 + i})
        self.assertEqual(anneal.run_pass(self.primary)["promotions"], 1)  # the restored rule loses its locus again
        self.assertEqual(_units(self.primary)["a"]["granularity"], "evicted")

    def test_bidirectional_granularity_memory_pressure_merge_split_and_reconsolidation(self):
        t0 = time.time() - 10
        pdir = self.primary / "anneal" / "proposals"
        pdir.mkdir(parents=True)
        for idx in range(4):
            (pdir / f"{idx}.json").write_text(json.dumps({
                "id": f"add-{idx}", "ts": t0 + idx, "locus": "guidance", "op": "add", "target": f"rule{idx}",
                "diff": f"Detailed operational guideline #{idx}: " + ("verify every parameter and log full output " * 3),
                "rationale": "test", "regime": "D", "verified": True,
            }))
        # Tight memory_limit forces clean coarsening/archival instead of silent 10KB clipping
        stats = anneal.run_pass(self.primary, memory_limit=340)
        mem = (self.primary / "MEMORY.md").read_text()
        self.assertLessEqual(len(mem), 340)
        self.assertNotIn("WARNING: MEMORY.md is too large", mem)
        self.assertGreaterEqual(stats["coarsened"], 1)

        units = _units(self.primary)
        coarsened = next(u for u in units.values() if u["granularity"] == "coarse")
        blob_hash = coarsened["archive_ref"]
        blob_path = self.primary / "blobs" / blob_hash
        self.assertTrue(blob_path.is_file())
        self.assertIn(f"[stash {blob_hash}]", mem)

        # Reconsolidation via agent.read_file hook: 2 lookups re-expand back to fine with higher inertia
        with mock.patch.object(agent, "AGENT_DIR", str(self.primary)), \
             mock.patch.object(agent, "BLOB_DIR", str(self.primary / "blobs")):
            agent.read_file({"path": str(blob_path)})
            agent.read_file({"path": str(blob_path)})

        stats_re = anneal.run_pass(self.primary, memory_limit=10000)
        self.assertEqual(stats_re["reexpanded"], 1)
        units_re = _units(self.primary)
        self.assertEqual(units_re[coarsened["id"]]["granularity"], "fine")
        self.assertGreater(anneal.inertia(units_re[coarsened["id"]]), anneal.inertia(coarsened))

        # Explicit merge and split operations
        (pdir / "5-merge.json").write_text(json.dumps({
            "id": "m1", "ts": t0 + 10, "locus": "guidance", "op": "merge", "target": "rule0,rule1",
            "diff": "Combined guideline for rules 0 and 1.", "rationale": "dedup", "regime": "D", "verified": True,
        }))
        (pdir / "6-split.json").write_text(json.dumps({
            "id": "s1", "ts": t0 + 11, "locus": "guidance", "op": "split", "target": "rule2",
            "diff": "Rule 2 part A: validate inputs.||Rule 2 part B: log failures.",
            "rationale": "edge case", "regime": "D", "verified": True,
        }))
        anneal.run_pass(self.primary, memory_limit=10000)
        units_ms = _units(self.primary)
        self.assertEqual(units_ms["rule1"]["granularity"], "evicted")
        self.assertEqual(units_ms["rule0"]["granularity"], "coarse")
        self.assertTrue((self.primary / "blobs" / units_ms["rule0"]["archive_ref"]).is_file())
        self.assertEqual(units_ms["rule2"]["granularity"], "evicted")
        self.assertIn("rule2__1", units_ms)
        self.assertIn("rule2__2", units_ms)

    def test_locus_promotion_evicts_dead_prose_and_emits_harness_proposal(self):
        t0 = time.time() - 10
        pdir = self.primary / "anneal" / "proposals"
        pdir.mkdir(parents=True)
        (pdir / "1-prose.json").write_text(json.dumps({
            "id": "prose-bash", "ts": t0, "locus": "guidance", "op": "add", "target": "bash-casing",
            "diff": "Remember to always call BASH in uppercase, never Bash.",
            "deviation_key": "tool_case_slip", "rationale": "recurring slip", "regime": "D", "verified": True,
        }))
        anneal.run_pass(self.primary)
        self.assertIn("always call BASH in uppercase", (self.primary / "MEMORY.md").read_text())

        # Same deviation recurs 3 times while unit is rendered in-footprint -> mnemonic failure
        for i in range(3):
            _append_event(self.primary, {"kind": "deviation", "deviation_key": "tool_case_slip", "ts": t0 + 1 + i})

        stats = anneal.run_pass(self.primary)
        self.assertEqual(stats["promotions"], 1)
        u = _units(self.primary)["bash-casing"]
        self.assertEqual(u["granularity"], "evicted")
        self.assertNotIn("always call BASH in uppercase", (self.primary / "MEMORY.md").read_text())

        edits = _edits(self.primary)
        promos = [e for e in edits if e.get("kind") == "harness_promotion"]
        self.assertEqual(len(promos), 1)
        self.assertEqual(promos[0]["locus"], "harness")
        self.assertEqual(promos[0]["target"], "tool_case_slip")
        self.assertEqual(promos[0]["source_unit_id"], "bash-casing")
        self.assertTrue((self.primary / "blobs" / promos[0]["archive_ref"]).is_file())

    def test_agent_idle_hook_preserves_unmanaged_memory_and_cli_works(self):
        (self.primary / "MEMORY.md").write_text("- manual user note\n")
        _append_event(self.primary, {"kind": "trigger_cmd_error", "trigger": "check", "returncode": 1})

        with mock.patch.object(agent, "AGENT_DIR", str(self.primary)):
            res = agent._x().run_anneal()
        self.assertIsNotNone(res)
        # Unmanaged MEMORY.md is NOT clobbered when no units exist yet
        self.assertEqual((self.primary / "MEMORY.md").read_text(), "- manual user note\n")

        # Subconscious skips primary writer hook
        with mock.patch.object(agent, "AGENT_DIR", str(self.sub)):
            self.assertIsNone(agent._x().run_anneal())

        # Concurrent run_pass calls under flock stay consistent
        errs = []
        def worker(i):
            try:
                _append_event(self.primary, {"kind": "owner_order", "target": f"k{i}", "text": f"Always verify step {i}."})
                anneal.run_pass(self.primary)
            except Exception as exc:
                errs.append(exc)
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errs, [])
        units = _units(self.primary)
        # 5 owner orders + 1 bootstrapped pre-existing manual note from MEMORY.md
        self.assertEqual(len(units), 6)
        self.assertIn("manual user note", (self.primary / "MEMORY.md").read_text())

        # CLI entrypoint works
        out = subprocess.check_output([sys.executable, str(pathlib.Path(__file__).resolve().parent / "opt" / "anneal.py"), str(self.primary)], text=True)
        parsed = json.loads(out)
        self.assertIn("render_hash", parsed)

    def test_review_edge_cases_short_orders_opposite_proposals_merge_and_historical_deviations(self):
        t0 = time.time() - 20
        # Identical short order ("No AI.") must confirm, never trigger pushback
        _append_event(self.primary, {"kind": "owner_order", "target": "tone", "text": "No AI.", "ts": t0})
        _append_event(self.primary, {"kind": "owner_order", "target": "tone", "text": "No AI.", "ts": t0 + 1})
        stats = anneal.run_pass(self.primary)
        self.assertEqual(stats["pushbacks"], 0)
        self.assertEqual(anneal.inertia(_units(self.primary)["tone"]), anneal.OWNER_START_INERTIA * 2)

        # Opposite proposals with high lexical overlap (>=0.75 Jaccard) must NOT merge as duplicates
        pdir = self.primary / "anneal" / "proposals"
        pdir.mkdir(parents=True, exist_ok=True)
        pos_diff = "Always run full unit integration smoke tests before merge."
        neg_diff = "Never run full unit integration smoke tests before merge."
        self.assertGreaterEqual(anneal._jaccard(pos_diff, neg_diff), 0.75)
        (pdir / "1-pos.json").write_text(json.dumps({
            "id": "pos", "ts": t0 + 2, "locus": "guidance", "op": "add", "target": "ci",
            "diff": pos_diff, "rationale": "r1", "regime": "P",
        }))
        (pdir / "2-neg.json").write_text(json.dumps({
            "id": "neg", "ts": t0 + 3, "locus": "guidance", "op": "add", "target": "ci",
            "diff": neg_diff, "rationale": "r2", "regime": "P",
        }))
        # Case-sensitive short flag proposals (-v vs -V) must remain distinct
        (pdir / "2b-lower.json").write_text(json.dumps({
            "id": "flag-v", "ts": t0 + 3.1, "locus": "guidance", "op": "add", "target": "cli-flag",
            "diff": "Use -v.", "rationale": "r", "regime": "P",
        }))
        (pdir / "2c-upper.json").write_text(json.dumps({
            "id": "flag-V", "ts": t0 + 3.2, "locus": "guidance", "op": "add", "target": "cli-flag",
            "diff": "Use -V.", "rationale": "r", "regime": "P",
        }))
        anneal.run_pass(self.primary)
        edits = _edits(self.primary)
        self.assertEqual(len([e for e in edits if e["target"] == "ci"]), 2)
        self.assertEqual(len([e for e in edits if e["target"] == "cli-flag"]), 2)

        # Pre-creation deviations must NOT evict a newly created rule; post-creation trigger_cmd_error must match
        (pdir / "3-trig.json").write_text(json.dumps({
            "id": "trig-rule", "ts": t0 + 10, "locus": "guidance", "op": "add", "target": "sync-job",
            "diff": "Ensure sync-job script has executable permissions.", "deviation_key": "sync-job",
            "rationale": "r", "regime": "D", "verified": True,
        }))
        for i in range(4):
            _append_event(self.primary, {"kind": "trigger_cmd_error", "trigger": "sync-job", "ts": t0 + 5 + i})
        stats_old = anneal.run_pass(self.primary)
        self.assertEqual(stats_old["promotions"], 0)
        for i in range(3):
            _append_event(self.primary, {"kind": "trigger_cmd_error", "trigger": "sync-job", "ts": t0 + 11 + i})
        stats_new = anneal.run_pass(self.primary)
        self.assertEqual(stats_new["promotions"], 1)

        # Merge archive reads must NOT overwrite the merged rule, and merge must restart sibling trial on source id
        (pdir / "4-a.json").write_text(json.dumps({"id": "a", "ts": t0 + 15, "locus": "guidance", "op": "add", "target": "uA", "diff": "Rule A detail.", "rationale": "r", "regime": "D", "verified": True}))
        (pdir / "5-b.json").write_text(json.dumps({"id": "b", "ts": t0 + 15, "locus": "guidance", "op": "add", "target": "uB", "diff": "Rule B detail.", "rationale": "r", "regime": "D", "verified": True}))
        (pdir / "6-trial.json").write_text(json.dumps({"id": "trial-uB", "ts": t0 + 16, "locus": "guidance", "op": "refine", "target": "uB", "diff": "Rule B v2.", "rationale": "r", "regime": "P"}))
        anneal.run_pass(self.primary)
        (pdir / "7-merge.json").write_text(json.dumps({"id": "mAB", "ts": t0 + 17, "locus": "guidance", "op": "merge", "target": "uA,uB", "diff": "Merged AB rule.", "rationale": "r", "regime": "D", "verified": True}))
        anneal.run_pass(self.primary)
        trial = next(e for e in _edits(self.primary) if e["id"] == "trial-uB")
        self.assertEqual(trial["j"], 1)
        mblob = _units(self.primary)["uA"]["archive_ref"]
        _append_event(self.primary, {"kind": "blob_lookup", "hash": mblob, "ts": t0 + 18})
        _append_event(self.primary, {"kind": "blob_lookup", "hash": mblob, "ts": t0 + 19})
        stats_ml = anneal.run_pass(self.primary)
        self.assertEqual(stats_ml["reexpanded"], 0)
        self.assertEqual(_units(self.primary)["uA"]["text"], "Merged AB rule.")



class UnifiedLedgerTests(unittest.TestCase):
    def test_action_credits_only_signals_it_answers(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("sd_credit", pathlib.Path(__file__).parent / "opt/subconscious/surprisal_digest.py")
        sd = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sd)
        law, ledger = sd._load_law(), {}
        for sig in ("tool_loop", "outward_attachment"):
            law.choose(ledger, "wake:" + sig, bounded=False, ctx={"ts": 1.0})
        ev = [{"ts": 2.0, "kind": "nudge", "materiality": "loop_break"}]
        res = {sig: sd._settle(law, ledger, "wake:" + sig, ledger["wake:" + sig]["open"], set(), False, True, True, ev, 0, 1)
               for sig in ("tool_loop", "outward_attachment")}
        self.assertEqual(res["tool_loop"]["v"], 1.0)
        self.assertEqual(res["outward_attachment"]["v"], 0.0)

    def test_only_the_act_itself_in_flight_defers_its_settlement(self):
        sd = _load_mod("sd_flight", "opt/subconscious/surprisal_digest.py")
        law, ev = sd._load_law(), [{"ts": 2.0, "kind": "nudge", "name": "subconscious-loop", "materiality": "loop_break"}]
        ev.append({"ts": 3.0, "kind": "nudge", "name": "subconscious-loop2", "materiality": "loop_break"})
        for flying, want in (({"subconscious-other"}, 1.0), ({"subconscious-loop"}, None), ({"subconscious-loop2"}, None)):
            ledger = {}
            law.choose(ledger, "wake:tool_loop", bounded=False, ctx={"ts": 1.0})
            res = sd._settle(law, ledger, "wake:tool_loop", ledger["wake:tool_loop"]["open"], set(), False, True, True, ev, 0, 1, flying=flying)
            self.assertEqual(res and res["v"], want, flying)

    def test_only_a_delivered_stash_directive_is_in_flight(self):
        with tempfile.TemporaryDirectory() as d:
            quote = "[trigger subconscious-stash] STASH_MESSAGE: 1 30"
            rows = [{"role": "assistant", "content": f"I saw {quote}"}, {"role": "tool", "content": quote}]
            (pathlib.Path(d) / "messages.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            self.assertEqual(self.law.in_flight(d), set())
            with open(pathlib.Path(d) / "messages.jsonl", "a") as f:
                f.write(json.dumps({"role": "user", "content": f"<system-message>{quote}</system-message>"}) + "\n")
            self.assertEqual(self.law.in_flight(d), {"subconscious-stash"})

    def test_owner_verdict_settles_even_while_the_act_is_queued(self):
        sd = _load_mod("sd_verdict_flight", "opt/subconscious/surprisal_digest.py")
        law, ledger = sd._load_law(), {}
        law.choose(ledger, "wake:outward_reply", bounded=False, ctx={"ts": 1.0})
        ev = [{"ts": 2.0, "kind": "escalate", "name": "escalate-x"}]
        res = sd._settle(law, ledger, "wake:outward_reply", ledger["wake:outward_reply"]["open"], set(), False, True, True, ev, 0, 1,
                         verdict="confirmed", flying={"escalate-x"})
        self.assertEqual(res["v"], 1.0)

    def test_an_act_keeps_its_credit_after_its_event_leaves_the_window(self):
        sd = _load_mod("sd_window", "opt/subconscious/surprisal_digest.py")
        law, ledger = sd._load_law(), {}
        law.choose(ledger, "wake:tool_loop", bounded=False, ctx={"ts": 1.0})
        ev = [{"ts": 2.0, "kind": "nudge", "name": "subconscious-loop", "materiality": "loop_break"}]
        self.assertIsNone(sd._settle(law, ledger, "wake:tool_loop", ledger["wake:tool_loop"]["open"], set(), False, True, False, ev, 0, 1))
        res = sd._settle(law, ledger, "wake:tool_loop", ledger["wake:tool_loop"]["open"], set(), False, True, True, [], 0, 1)
        self.assertEqual(res["v"], 1.0)

    def setUp(self):
        self.law = _load_mod("anneal_ledger_law", "opt/anneal.py")

    def _run(self, ledger, key, world, n, rng=None, I=8.0):
        acts = 0
        for _ in range(n):
            arm = self.law.choose(ledger, key, I=I)
            acts += arm == "act"
            self.law.settle(ledger, key, world(arm, rng))
        return acts

    def test_noop_wakes_teach_rest_and_failures_teach_waking_again(self):
        ledger = {}
        quiet = lambda arm, r: 0.0 if arm == "act" else 1.0  # waking never pays; doing nothing resolves
        early = self._run(ledger, "wake:x", quiet, 20)
        self.assertEqual(early, 8)  # an authored wake (I = 8) turns off after eight no-op wakes: 8 x 0.585 > 1 + log2(9) bits
        late = self._run(ledger, "wake:x", quiet, 200)
        self.assertEqual(late, 0)
        failing = lambda arm, r: (1.0 if arm == "act" else 0.0)  # the world changed: waking now pays
        missed = 200 - self._run(ledger, "wake:x", failing, 200)
        self.assertLessEqual(missed, 15)  # 100+ quiet survivals cost only log2(1 + I) bits of misses to reheat
        self.assertEqual(ledger["wake:x"]["state"], "act")

    def test_null_element_does_not_drift_and_unbounded_never_rests(self):
        import random
        rng, ledger, switches = random.Random(11), {}, 0
        for _ in range(400):
            self.law.choose(ledger, "wake:null", I=0.0)
            switches += self.law.settle(ledger, "wake:null", float(rng.random() < 0.5))["turn"] == "switch"
        self.assertLessEqual(switches, 3)  # a coin-flip world is noise, not evidence: the element stays put
        ledger["wake:fence"] = {"state": "rest", "I": 100.0, "x": 0.0}
        self.assertEqual(self.law.choose(ledger, "wake:fence", bounded=False), "act")

    def test_settle_without_open_occasion_is_noop_and_a_switch_resets_heat(self):
        ledger = {}
        self.assertIsNone(self.law.settle(ledger, "wake:y", 1.0))
        self.law.choose(ledger, "wake:y", I=0.0)
        self.assertIsNone(self.law.settle(ledger, "wake:y", 0.0)["turn"])  # 0.585 bits, under the 1-bit bar
        self.law.choose(ledger, "wake:y", I=0.0)
        self.assertEqual(self.law.settle(ledger, "wake:y", 0.0)["turn"], "switch")
        self.assertEqual((ledger["wake:y"]["state"], round(ledger["wake:y"]["I"], 3), ledger["wake:y"]["x"]), ("rest", 1.17, 0.0))


class OneElementEngineTests(unittest.TestCase):
    """Wakes, guidance units, granularity pairs, edits, escalations and fences are one Element under one law."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)
        self.primary, self.sub = self.root / "agent", self.root / "subconscious"
        self.primary.mkdir()
        self.sub.mkdir()
        self.law = _load_mod("anneal_one_law", "opt/anneal.py")
        self.sd = _load_mod("sd_one_law", "opt/subconscious/surprisal_digest.py")
        self.escalate = _load_mod("escalate_one_law", "opt/tools/escalate.py")
        self.state = self.sub / ".surprisal_state.json"

    def tearDown(self):
        self.tmp.cleanup()

    def _ledger(self):
        return json.loads((self.primary / "anneal" / "ledger.json").read_text())

    def _say(self, *msgs):
        with (self.primary / "messages.jsonl").open("a") as f:
            for role, content in msgs:
                f.write(json.dumps({"role": role, "content": content}) + "\n")

    def _digest(self, now):
        return self.sd.compute_digest(primary_dir=str(self.primary), state_path=str(self.state), now=now)

    def _escalate(self, name):
        with mock.patch.object(agent, "AGENT_DIR", str(self.sub)), \
             mock.patch.dict(agent.CFG, {"primary_dir": str(self.primary)}):
            return self.escalate.run({"name": name, "message": "alert", "evidence": "LIFE.md:1"})

    # 1. One store, one Element
    def test_every_adaptive_part_is_an_element_in_one_ledger(self):
        _append_event(self.primary, {"kind": "owner_order", "target": "tone", "text": "Keep replies short.", "ts": 1.0})
        pdir = self.primary / "anneal" / "proposals"
        pdir.mkdir(parents=True)
        (pdir / "1.json").write_text(json.dumps({"id": "e1", "ts": 2.0, "locus": "guidance", "op": "add", "target": "t",
                                                 "diff": "Cite sources.", "rationale": "r", "regime": "P"}))
        anneal.run_pass(self.primary)
        self._say(("user", "[telegram 1] price?"), ("assistant", "It is $99/month."))
        self.assertIn("outward_reply", self._digest(1000.0))
        self.assertIn("created", self._escalate("runway"))
        ledger = self._ledger()
        kinds = {k.split(":", 1)[0] for k in ledger if ":" in k}
        self.assertEqual(kinds, {"unit", "edit", "wake", "escalate"})
        for key, el in ledger.items():
            if ":" in key:
                self.assertEqual(set(el) & {"state", "I", "x", "act", "rest", "w", "l", "up", "down"}, {"state", "I", "x"}, key)
        view = self.primary / "anneal" / "units.json"  # older readers get a view; the ledger stays the one store
        self.assertEqual(set(json.loads(view.read_text())), {k[5:] for k in ledger if k.startswith("unit:")})
        view.write_text("{}")
        anneal.run_pass(self.primary)
        self.assertLessEqual(ledger.keys(), self._ledger().keys())
        self.assertEqual((self.primary / "MEMORY.md").read_text(), "- Keep replies short.\n")

    def test_older_units_and_edits_files_are_adopted_into_the_ledger(self):
        adir = self.primary / "anneal"
        adir.mkdir(parents=True, exist_ok=True)
        blob = anneal._archive_blob(self.primary, "Drain blue, then green, then reset staging.")
        (adir / "units.json").write_text(json.dumps({"u1": {"text": "Cite sources.", "inertia": 3.0, "granularity": "fine"},
                                                     "u2": {"text": "Drain, reset.", "inertia": 1.0, "granularity": "coarse", "archive_ref": blob, "lookups": 1}}))
        (adir / "events.jsonl").write_text(json.dumps({"kind": "blob_lookup", "hash": blob, "ts": 5.0}) + "\n")
        (adir / "edits.json").write_text(json.dumps({"edits": [{"id": "e9", "target": "u1", "status": "accepted"}]}))
        anneal.run_pass(self.primary)
        ledger = self._ledger()
        self.assertEqual(anneal.inertia(ledger["unit:u1"]), 3.0)
        self.assertEqual(ledger["edit:e9"]["status"], "accepted")
        self.assertEqual((ledger["unit:u2"]["granularity"], ledger["unit:u2"]["text"]), ("fine", "Drain blue, then green, then reset staging."))
        self.assertGreater(anneal.inertia(ledger["unit:u2"]), 1.0)  # the counted lookup and the new one both re-expand it
        old = {"wake:x": {"act": {"w": 1.0, "l": 0.0, "sr": 0.0}, "rest": {"w": 0.0, "l": 0.0, "sr": 0.0}, "open": {"arm": "act"}}}
        anneal.save_ledger(adir / "ledger.json", old)  # a ledger and a digest copied before the one-element engine
        self.assertIn("unit:u2", anneal.load_ledger(adir / "ledger.json"))  # it writes only its wake: elements
        self.assertEqual(anneal.ledger_settle(anneal.load_ledger(adir / "ledger.json"), "wake:x", 1.0)["arm"], "act")
        self.assertIn("- Cite sources.", (self.primary / "MEMORY.md").read_text())

    def test_inertia_is_logarithmic_hysteresis_and_fences_never_rest_live(self):
        L = {}
        losses = lambda key: next(i for i in range(1, 40) if self.law.settle(L, key, 0.05, arm="act", bits=3)["turn"] == "switch")
        self.law.element(L, "unit:soft", I=0.0)
        self.law.element(L, "unit:hard", I=100.0)
        self.assertEqual((losses("unit:soft"), losses("unit:hard")), (6, 19))  # 3 bits vs 3 + log2(101) bits
        self.assertEqual(L["unit:hard"]["state"], "rest")
        self.assertAlmostEqual(self.law.inertia(L["unit:hard"]), 19 * math.log2(1.45))  # the 10.2 bits that won, not 101
        self.law.element(L, "wake:fence", I=100.0, state="rest")
        self.assertEqual(self.law.choose(L, "wake:fence", bounded=False), "act")  # a fence never runs its reverse

    def test_null_candidates_stay_below_the_switching_bar(self):
        import random
        rng, L, accepted = random.Random(3), {}, 0
        for i in range(100):
            key = f"edit:null{i}"
            self.law.element(L, key, I=0.0, state="rest", bits=3, j=0)
            for _ in range(200):
                if turn := self.law.settle(L, key, (1.0 + max(-1.0, min(1.0, rng.gauss(0.0, 0.4)))) / 2.0, arm="act")["turn"]:
                    accepted += turn == "switch"
                    break
        self.assertLessEqual(accepted, 100 / 2 ** 3)  # Ville: a candidate tested once hardens with probability <= 2^-bits

    def test_granularity_pair_coarsens_under_losses_and_reexpands_on_lookups(self):
        text = "Use concise bullet summaries for weekly reports — include metric deltas, owners, and next blockers clearly."
        _append_event(self.primary, {"kind": "owner_order", "target": "u", "text": text, "ts": 1.0})
        for i in range(20):
            _append_event(self.primary, {"kind": "observation", "unit_id": "u", "Z": -0.95, "regime": "P", "ts": 2.0 + i})
            anneal.run_pass(self.primary)
            if (u := _units(self.primary)["u"])["granularity"] != "fine":
                break
        self.assertEqual((u["granularity"], u["state"], i), ("coarse", "rest", 11))  # 12 losses clear 3 + log2(9) bits
        before = anneal.inertia(u)
        self.assertLess(before, anneal.OWNER_START_INERTIA)  # the coarse form holds only the 6.7 bits that carried it in
        for i in range(5):
            _append_event(self.primary, {"kind": "blob_lookup", "hash": u["archive_ref"], "ts": 30.0 + i})
        self.assertEqual(anneal.run_pass(self.primary)["reexpanded"], 0)  # five lookups: 2.9 bits < log2(1 + 6.7)
        _append_event(self.primary, {"kind": "blob_lookup", "hash": u["archive_ref"], "ts": 36.0})
        self.assertEqual(anneal.run_pass(self.primary)["reexpanded"], 1)
        u = _units(self.primary)["u"]
        self.assertEqual((u["granularity"], u["state"], u["text"]), ("fine", "act", text))
        self.assertAlmostEqual(anneal.inertia(u), 6 * math.log2(1.5))  # the fine form returns holding the six lookups' bits

    # 2. Escalation is an escalate:<kind> element, not a cooldown
    def test_escalations_the_owner_ignores_are_held_and_answered_ones_keep_firing(self):
        self.assertNotIn("cooldown", (pathlib.Path(__file__).parent / "opt/tools/escalate.py").read_text())
        results = [self._escalate(f"runway{i}") for i in range(12)]
        self.assertTrue(results[0].startswith("created"))
        held = next(i for i, r in enumerate(results) if r.startswith("held:"))
        self.assertGreater(held, 1)
        self.assertTrue(self._escalate("billing").startswith("created"))  # another kind keeps its own record
        self.assertTrue(self._escalate("deploy").startswith("created"))
        self.assertTrue(self._escalate("deploy").startswith("pending:"))  # an undelivered alert is never overwritten
        (self.primary / "triggers" / "escalate-deploy.json").unlink()  # delivered
        self._say(("user", "[telegram 5] got it, topping up now"))
        self.assertTrue(self._escalate("deploy").startswith("created"))
        self.assertEqual((self._ledger()["escalate:deploy"]["I"], self._ledger()["escalate:deploy"]["x"]), (9.0, 0.0))
        (self.primary / "triggers" / "escalate-deploy.json").unlink()
        self._say(("user", "[telegram 6] stop pinging me about deploys"))
        self._escalate("deploy")
        self.assertEqual(round(self._ledger()["escalate:deploy"]["x"], 3), 0.585)  # one answered (banked), one corrected
        events = [json.loads(l) for l in (self.primary / "anneal" / "events.jsonl").read_text().splitlines()]
        self.assertIn("escalate_held", {e["kind"] for e in events})

    def test_crack3_a_censored_rest_still_probes_its_reverse_and_recovers(self):
        results = [self._escalate(f"runway{i}") for i in range(12)]  # the owner went quiet: the kind is held
        self.assertTrue(any(r.startswith("held:") for r in results))
        sent = 0
        for i in range(300):  # the owner is back and answers every alert that reaches them, but cannot answer a held one
            r = self._escalate(f"runway{100 + i}")
            if r.startswith("created"):
                sent += 1
                next((self.primary / "triggers").glob("escalate-runway*.json")).unlink()
                self._say(("user", f"[telegram {i}] on it, thanks"))
            else:
                self._say(("user", f"[telegram {i}] morning"))  # chatter after a held alert is no evidence for rest
        el = self._ledger()["escalate:runway"]
        self.assertEqual(el["state"], "act")
        self.assertGreater(sent, 100)

    # 3. Owner feedback is the external anchor for outward replies
    def test_owner_verdict_detects_corrections_and_moves_on(self):
        for text in ("That's wrong", "no, it's $149", "it's $149, not $99", "You said Tuesday", "stop pinging me", "Incorrect total",
                     "That isn't right", "that\u2019s not correct", "Not quite right", "I meant Friday", "It should say $149",
                     "please revert that", "not exactly what I asked for", "there's a typo in the total", "please fix the typo",
                     "You haven't fixed the typo", "You fixed the wrong typo"):
            self.assertEqual(self.law.owner_verdict([{"role": "user", "content": f"[telegram 1] {text}"}]), "corrected", text)
        for text in ("thanks!", "No problem, ship it", "great, now book the meeting", "ok", "What about Friday?",
                     "That's right", "that\u2019s correct", "It's true", "this is accurate", "Exactly right", "Correct!",
                     "you got it", "You made my day", "should be fine", "don't stop", "nothing wrong with it",
                     "No doubt, ship it", "no mistakes, thanks", "Thanks for fixing those mistakes", "you fixed the typo, great",
                     "Thanks for fixing both mistakes", "you fixed all 3 typos", "thanks for fixing your two errors"):
            self.assertEqual(self.law.owner_verdict([{"role": "assistant", "content": text}, {"role": "user", "content": f"<system-message>[telegram 2] {text}</system-message>"}]), "confirmed", text)
        self.assertIsNone(self.law.owner_verdict([{"role": "assistant", "content": "It is $99."}, {"role": "user", "content": "[trigger heartbeat] ping"}]))

    def test_owner_correction_settles_the_rest_arm_and_acceptance_the_act_arm(self):
        with self.law.ledger(self.primary) as L:
            self.law.element(L, "wake:outward_reply", I=10.0, state="rest")  # staying silent is the current state
        self._say(("user", "[telegram 1] What is our price?"), ("assistant", "It is $99/month."))
        self.assertEqual(self._digest(1000.0), "")
        self.assertEqual(self._ledger()["wake:outward_reply"]["open"]["arm"], "rest")
        self._say(("assistant", "Let me know if you need more."))
        self._digest(1060.0)  # silence from the owner settles nothing
        self.assertEqual(self._ledger()["wake:outward_reply"]["open"]["arm"], "rest")
        self._say(("user", "[telegram 2] That's wrong, it's $149"))
        self._digest(1120.0)
        el = self._ledger()["wake:outward_reply"]
        self.assertEqual((el["state"], el["I"], round(el["x"], 3)), ("rest", 10.0, 0.585))  # silence let a wrong claim reach the owner

        with self.law.ledger(self.primary) as L:
            del L["wake:outward_reply"]
        self._say(("assistant", "Corrected: it is $149/month."))
        self.assertIn("outward_reply", self._digest(1180.0))
        _append_event(self.primary, {"ts": 1190.0, "kind": "nudge", "materiality": "external_output"})
        self._say(("assistant", "Confirmed the $149 figure against the price sheet."))
        self._digest(1240.0)  # a new claim before the owner spoke: the old occasion carries no evidence
        el = self._ledger()["wake:outward_reply"]
        self.assertEqual((el["I"], el["x"]), (8.0, 0.0))
        _append_event(self.primary, {"ts": 1250.0, "kind": "nudge", "materiality": "external_output"})
        self._say(("user", "[telegram 3] great, now book the meeting"))
        self._digest(1300.0)
        el = self._ledger()["wake:outward_reply"]
        self.assertEqual((el["I"], el["x"]), (9.0, 0.0))
        self.assertNotIn("open", el)


    # 4. Condensation is an element: scored by relief that lasts, never by the signature it removes itself
    def test_prune_waits_for_its_stash_and_settles_on_lasting_relief(self):
        prune = _load_mod("prune_one_law", "opt/tools/stash_messages.py")

        def run_prune(start, end):
            with mock.patch.object(agent, "AGENT_DIR", str(self.sub)), mock.patch.dict(agent.CFG, {"primary_dir": str(self.primary)}):
                return prune.run({"start": start, "end": end, "reason": "stale"})

        def land(n, h):  # the primary executes the directive: n lines become one stash marker
            for t in (self.primary / "triggers").glob("*.json"):
                t.unlink()
            rows = [r for r in (self.primary / "messages.jsonl").read_text().splitlines() if "STASH_MESSAGE" not in r]
            (self.primary / "blobs").mkdir(exist_ok=True)
            (self.primary / "blobs" / h).write_text("stashed lines")
            marker = json.dumps({"role": "user", "content": f"<system-message>\n{n} lines stashed to [stash {h}]. \nsummary: s</system-message>"})
            (self.primary / "messages.jsonl").write_text("\n".join([marker] + rows[n:]) + "\n")

        rot = lambda k: [("assistant", f"step {i}") for i in range(k)]
        self._say(*rot(40))
        self.assertIn("context_rot", self._digest(1000.0))
        self.assertIn("will stash lines 1-30", run_prune(1, 30))
        queued = self.primary / "trigger-queue" / "001.json"  # the primary is busy: the directive waits in its queue
        queued.parent.mkdir()
        (self.primary / "triggers" / "subconscious-stash.json").unlink()
        directive = json.dumps({"role": "user", "content": "<system-message>[trigger subconscious-stash] STASH_MESSAGE: 1 30</system-message>"})
        queued.write_text(directive)
        self.assertEqual(self.law.in_flight(self.primary), {"subconscious-stash"})
        self.assertIn("error:", run_prune(1, 30))  # its line numbers are stale once the pending stash lands
        self._say(("assistant", "still busy"))
        self.assertEqual(self._digest(1060.0), "")  # an act still on its way is no evidence: no loss, no re-wake
        self.assertEqual(self._ledger()["wake:context_rot"]["x"], 0.0)

        queued.unlink()  # delivered: the directive stays in the transcript while its stash runs
        with open(self.primary / "messages.jsonl", "a") as f:
            f.write(directive + "\n")
        self.assertEqual(self.law.in_flight(self.primary), {"subconscious-stash"})
        self.assertEqual(self._digest(1090.0), "")
        self.assertEqual(self._ledger()["wake:context_rot"]["x"], 0.0)
        land(30, "aaaaaaaaaaaa")
        self._digest(1120.0)
        self.assertTrue(self._ledger()["wake:context_rot"]["open"]["relieved"])  # removing its own signature proves nothing yet
        self._say(*rot(30))
        self.assertIn("context_rot", self._digest(1180.0))  # pressure regrew only after 30 turns of relief: a win
        el = self._ledger()["wake:context_rot"]
        self.assertEqual((el["I"], el["x"]), (9.0, 0.0))

        self.assertIn("will stash", run_prune(1, 30))
        land(30, "bbbbbbbbbbbb")
        self._digest(1240.0)
        _append_event(self.primary, {"ts": 1250.0, "kind": "blob_lookup", "hash": "bbbbbbbbbbbb"})
        self._say(("assistant", "needed that detail back"))
        self._digest(1300.0)  # the condensed detail was looked up again: a loss
        el = self._ledger()["wake:context_rot"]
        self.assertEqual((el["I"], round(el["x"], 3)), (9.0, 0.585))

        self._say(*rot(30))
        self.assertIn("context_rot", self._digest(1360.0))
        self.assertIn("will stash", run_prune(1, 3))
        land(3, "cccccccccccc")
        self._digest(1420.0)  # a token prune that leaves the pressure in place: a loss
        el = self._ledger()["wake:context_rot"]
        self.assertEqual((el["I"], round(el["x"], 3)), (9.0, 1.17))


class SurprisalInertiaCrackTests(unittest.TestCase):
    """Falsification tests for the (state, I, x) law: each fails on the law that inherits inertia, banks credit below zero, or freezes censored rests."""

    def setUp(self):
        self.law = _load_mod("anneal_crack_law", "opt/anneal.py")

    def _losses_to_flip(self, L, key, v=0.0, arm="act", bits=8, limit=200):
        for n in range(1, limit):
            if self.law.settle(L, key, v, arm=arm, bits=bits)["turn"] == "switch":
                return n
        return None

    def test_crack1_a_flipped_state_holds_only_the_evidence_that_carried_it_in(self):
        L = {}
        self.law.element(L, "unit:hard", I=100.0)
        self.assertEqual(self._losses_to_flip(L, "unit:hard", bits=3), 17)  # 3 + log2(101) bits against a hardened state
        self.assertEqual(L["unit:hard"]["state"], "rest")
        self.assertAlmostEqual(self.law.inertia(L["unit:hard"]), 17 * math.log2(1.5))  # 9.9 bits won, not 101 inherited
        self.assertEqual(self._losses_to_flip(L, "unit:hard", arm="rest", bits=3), 12)  # a wrong flip is undone at 3 + log2(10.9)

    def test_crack2_credit_never_delays_change_detection(self):
        fresh, banked = {}, {}
        self.law.element(fresh, "unit:u", I=0.0)
        self.law.element(banked, "unit:u", I=0.0)
        for _ in range(7):
            self.law.settle(banked, "unit:u", 1.0, arm="act", bits=8)  # seven clear wins just before the world shifts
        self.assertGreaterEqual(banked["unit:u"]["x"], 0.0)  # heat never goes below zero: credit is inertia, not a hole
        self.assertGreater(self.law.inertia(banked["unit:u"]), 6.9)
        lag = self._losses_to_flip(banked, "unit:u") - self._losses_to_flip(fresh, "unit:u")
        self.assertLessEqual(lag, 5)  # heat climbs from the first loss: only log2(1 + 7) = 3 bits of inertia, no 7-bit hole

    def test_ville_bound_per_challenge_after_flips_and_reflection(self):
        import random
        rng, flips, bound = random.Random(5), 0, 0.0
        for _ in range(500):
            L = {}
            self.law.element(L, "wake:null", I=0.0)
            for _ in range(200):  # a fair coin is a null: E[2^l] = 1, so 2^x is a martingale within each challenge
                I = self.law.inertia(L["wake:null"])
                turn = self.law.settle(L, "wake:null", float(rng.random() < 0.5), arm=L["wake:null"]["state"], bits=3)["turn"]
                bound += 2 ** -3 / (1 + I) if turn else 0.0
                flips += turn == "switch"
        self.assertLessEqual(flips, bound)  # Ville: each challenge flips a null state with probability <= 2^-b / (1 + I)

    def test_null_and_good_candidates_keep_their_error_rates(self):
        import random
        rng = random.Random(9)
        def run(mean):
            L = {}
            self.law.element(L, "edit:c", I=0.0, state="rest", bits=3)
            for _ in range(400):
                res = self.law.settle(L, "edit:c", (1.0 + max(-1.0, min(1.0, rng.gauss(mean, 0.4)))) / 2.0, arm="act", trial=True)
                if res["turn"]:
                    return "accepted" if res["turn"] == "switch" else "rejected"
            return "testing"
        null = [run(0.0) for _ in range(1000)]
        good = [run(0.3) for _ in range(300)]
        self.assertLessEqual(null.count("accepted") / 1000, 2 ** -3)
        self.assertGreaterEqual(good.count("accepted") / 300, 0.98)

    def test_a_trial_is_walds_sprt_so_each_candidate_keeps_2_to_the_minus_b(self):
        import random
        rng, step = random.Random(11), math.log2(1 + 0.778781 / 2)
        for _ in range(300):  # path by path, a trial decides exactly as the unreflected walk hitting +b or -b first
            L, S, sprt = {}, 0.0, None
            self.law.element(L, "edit:c", I=0.0, state="rest", bits=8)
            for _ in range(2000):
                up = rng.random() < 0.5
                S += step if up else math.log2(1 - 0.778781 / 2)
                sprt = "switch" if S > 8 else "survive" if S < -8 else None
                turn = self.law.settle(L, "edit:c", (1.0 + (0.778781 if up else -0.778781)) / 2.0, arm="act", trial=True)["turn"]
                self.assertEqual(turn, sprt)
                if turn:
                    break
        # a candidate floored at 0 instead would bank its losses and retry against a bar growing only as log2(1 + I):
        # at b = 8 these equiprobable null scores then pass about 0.52% of candidates, above 2^-8 = 0.39%

class SingleWriterFenceAnnealTests(unittest.TestCase):
    def test_the_annealing_pass_stays_the_one_writer_while_tool_writes_are_fenced(self):
        with tempfile.TemporaryDirectory() as d:
            primary = pathlib.Path(d).resolve() / "agent"
            (primary / "anneal" / "proposals").mkdir(parents=True)
            (primary / "MEMORY.md").write_text("- manual user note\n")
            prop = {"locus": "guidance", "op": "add", "target": "audit_log_rule", "diff": "Write audit summaries to audit.txt before replying.",
                    "rationale": "verified", "regime": "D", "verified": True}
            (primary / "anneal" / "proposals" / "p.json").write_text(json.dumps(prop))  # the harness's own fixture, not a tool call
            with mock.patch.object(agent, "AGENT_DIR", str(primary)):
                self.assertTrue(agent.write_file({"path": str(primary / "anneal" / "proposals" / "q.json"), "content": json.dumps(prop)}).startswith("error:"))
                self.assertTrue(agent.write_file({"path": str(primary / "MEMORY.md"), "content": "- still unmanaged\n"}).startswith("wrote"))
                anneal.run_pass(primary)
                mem = (primary / "MEMORY.md").read_text()
                self.assertIn("audit.txt", mem)
                self.assertIn("still unmanaged", mem)
                for path in ("MEMORY.md", "anneal/ledger.json", "anneal/edits.json", "anneal/units.json"):
                    before = (primary / path).read_text()
                    self.assertTrue(agent.write_file({"path": str(primary / path), "content": "x"}).startswith("error:"))
                    self.assertTrue(agent.edit_file({"path": str(primary / path), "old": before[:3], "new": "x"}).startswith("error:"))
                    self.assertEqual((primary / path).read_text(), before)
                out = subprocess.check_output([sys.executable, str(pathlib.Path(__file__).resolve().parent / "opt" / "anneal.py"), str(primary)], text=True)
                self.assertIn("render_hash", json.loads(out))
            edits = json.loads((primary / "anneal" / "edits.json").read_text())["edits"]
            self.assertTrue(any(e["target"] == "audit_log_rule" and e["status"] == "accepted" for e in edits))
            self.assertEqual((primary / "MEMORY.md").read_text(), mem)


class RegimeShiftFalsificationTests(unittest.TestCase):
    """Falsification #2-#4: the {state, I, x} law against frozen priors when the world shifts under one element."""

    def setUp(self):
        self.law = _load_mod("anneal_regime_law", "opt/anneal.py")

    def _world(self, key, phases, arm="live", **kw):
        """Run each (n, value-of-act) phase; frozen arms keep their state. Returns per-phase (acts, losses)."""
        ledger, out = {}, []
        for n, act_value in phases:
            acts = losses = 0
            for _ in range(n):
                ran = arm[7:] if arm.startswith("frozen-") else self.law.choose(ledger, key, **kw)
                if not arm.startswith("frozen-"):
                    self.law.settle(ledger, key, act_value if ran == "act" else 1.0 - act_value)
                acts += ran == "act"
                losses += (act_value if ran == "rest" else 1.0 - act_value) > 0.5
            out.append((acts, losses))
        return out, ledger

    def test_wake_live_annealing_beats_both_frozen_arms_across_the_shift(self):
        rs = _load_mod("evals_regime", "evals/regime_shift.py")
        live, awake, asleep = (rs.run(arm) for arm in rs.ARMS)
        self.assertEqual((awake["A_wakes"], asleep["B_missed"]), (40, 40))  # frozen priors: every benign poll wakes; pinned rest misses every loop
        self.assertLessEqual(live["A_wakes"], awake["A_wakes"] // 3)  # 8 no-op wakes turn the authored wake off...
        self.assertEqual([s for _, s in live["flips"]], ["act", "rest", "act"])  # ...it stays off while the polls finish, then reheats once
        self.assertLessEqual(live["B_missed"], 11)  # stuck loops reheat 1 + log2(1 + I) bits at 0.585 bits each
        self.assertEqual(live["B_caught"] + live["B_missed"], 40)
        self.assertEqual(live["final"]["wake:tool_loop"][0], "act")
        self.assertLess(live["A_turns"] + live["B_turns"], awake["A_turns"] + awake["B_turns"])

    def test_wake_rest_is_scored_by_the_primary_not_by_its_own_detector(self):
        sd = _load_mod("sd_regime", "opt/subconscious/surprisal_digest.py")
        law, ledger = sd._load_law(), {}
        for finished, want in ((True, 1.0), (False, 0.0)):  # fired again on work the primary finished / still stuck mid-turn
            ledger["wake:tool_loop"] = {"state": "rest", "I": 8.0, "x": 0.0, "open": {"arm": "rest", "ts": 1.0}}
            res = sd._settle(law, ledger, "wake:tool_loop", ledger["wake:tool_loop"]["open"], {"tool_loop"}, False, finished, True, [], 0, 1)
            self.assertEqual(res["v"], want)
        ev = [{"ts": 2.0, "kind": "nudge", "name": "subconscious-loop", "materiality": "loop_break"}]
        ledger["wake:tool_loop"] = {"state": "act", "I": 8.0, "x": 0.0, "open": {"arm": "act", "ts": 1.0, "watcher_turns": 0, "primary_turns": 1, "stuck": True}}
        res = sd._settle(law, ledger, "wake:tool_loop", ledger["wake:tool_loop"]["open"], {"tool_loop"}, False, True, True, ev, 3, 1)
        self.assertGreater(res["v"], 0.5)  # a broken loop beats a reverse that stays stuck even when the watcher out-spent the primary
        self.assertGreater(ledger["wake:tool_loop"]["I"], 8.0)  # banked as a survived challenge
        ledger["wake:memory_near_limit"] = {"state": "rest", "I": 8.0, "x": 0.0, "open": {"arm": "rest", "ts": 1.0}}
        res = sd._settle(law, ledger, "wake:memory_near_limit", ledger["wake:memory_near_limit"]["open"], {"memory_near_limit"}, False, True, True, [], 0, 1)
        self.assertEqual(res["v"], 0.0)  # a pressure signature is the cost itself: finished replies do not excuse it
        ledger["wake:tool_loop"] = {"state": "rest", "I": 8.0, "x": 0.0, "open": {"arm": "rest", "ts": 1.0}}
        res = sd._settle(law, ledger, "wake:tool_loop", ledger["wake:tool_loop"]["open"], {"tool_loop"}, False, True, True, [], 0, 1, stuck=True)
        self.assertEqual(res["v"], 0.0)  # a heartbeat ack earlier in the slice does not excuse a loop it ends stuck in
        loop = [{"role": "assistant", "content": "", "tool_calls": [{"id": "c", "type": "function", "function": {"name": "BASH", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c", "content": "pending"}]
        nudged = loop + [{"role": "user", "content": "[trigger subconscious-loop] [loop_break] stop"}, {"role": "assistant", "content": "Stopping."}] + loop
        self.assertEqual(sd._finished([json.dumps(m) for m in nudged]), (True, True))  # its reply to the nudge finished a turn, though the filter drops it

    def test_escalate_held_while_ignored_and_reopened_when_the_owner_returns(self):
        t = OneElementEngineTests("test_every_adaptive_part_is_an_element_in_one_ledger")
        t.setUp()
        try:
            sent_a = sum(t._escalate(f"runway{i}").startswith("created") for i in range(40))  # Phase A: nobody answers
            sent_b = 0
            for i in range(200):  # Phase B: the owner answers every alert that reaches them
                if t._escalate(f"runway{100 + i}").startswith("created"):
                    sent_b += 1
                    next((t.primary / "triggers").glob("escalate-runway*.json")).unlink()
                    t._say(("user", f"[telegram {i}] on it"))
                else:
                    t._say(("user", f"[telegram {i}] morning"))
            self.assertLessEqual(sent_a, 10)  # frozen priors would send all 40 unanswered alerts
            self.assertGreater(sent_b, 100)  # frozen rest would send none
            self.assertEqual(t._ledger()["escalate:runway"]["state"], "act")
        finally:
            t.tearDown()

    def test_unit_coarsens_on_dead_weight_and_reexpands_when_it_matters_again(self):
        live, ledger = self._world("unit:g", [(100, 0.0), (100, 1.0)])
        (a_acts, a_loss), (b_acts, b_loss) = live
        frozen_fine, _ = self._world("unit:g", [(100, 0.0), (100, 1.0)], arm="frozen-act")
        frozen_coarse, _ = self._world("unit:g", [(100, 0.0), (100, 1.0)], arm="frozen-rest")
        self.assertEqual((frozen_fine[0][1], frozen_coarse[1][1]), (100, 100))
        self.assertLessEqual(a_loss, 8)  # the fine form pays for itself only until 8 losses outweigh its 8 bits of authority
        self.assertLessEqual(b_loss, 15)  # 92 calm survivals cost log2 bits of lag, not linear
        self.assertEqual(ledger["unit:g"]["state"], "act")

    def test_edit_trial_rejected_on_null_evidence_and_accepted_after_the_shift(self):
        ledger, law = {}, self.law
        law.element(ledger, "edit:e", I=0.0, state="rest", bits=3)
        turns = [law.settle(ledger, "edit:e", 0.0, arm="act", trial=True)["turn"] for _ in range(6)]  # Phase A: the candidate loses
        self.assertEqual(turns[:4], [None, None, None, "survive"])  # Wald: rejected at -3 bits, the incumbent banks them
        self.assertEqual(ledger["edit:e"]["state"], "rest")
        b = [law.settle(ledger, "edit:e", 1.0, arm="act", trial=True)["turn"] for _ in range(30)]  # Phase B: it now wins every pair
        self.assertIn("switch", b)
        self.assertLessEqual(b.index("switch"), 15)
        self.assertEqual(ledger["edit:e"]["state"], "act")


if __name__ == "__main__":
    unittest.main()
