# Trigger Annealing — Experiment Log

Tracks every hypothesis, minimal test setup, empirical result, root-cause diagnosis, and cleanup decision for in-harness Trigger Annealing in `agent.py`.

## Summary Table

| ID | Date | Benchmark / Setup | Main / Decision Model | Metric | Verdict | Key Finding |
|---|---|---|---|---|---|---|
| `E01` | 2026-12-08 | 4-scenario live smoke (`smoke_trigger_annealing.py`, pre-`INTENT:`) | `gpt-6.2-astra` / `gemini-decision-1` | **2/4** (after strict `WHEN..DO` switch) | **FAIL** | Missing pre-action `INTENT:` + proper nouns (`requests`) dropped `pip` match to `0.038`; strict `AND` matcher dropped ribbon-cutting to `0.075`. |
| `E02` | 2026-12-08 | 4-scenario live smoke (with `<intent>`, broad matcher, `pending_flinch_reminder()`, inlined in `agent.py`, unstripped) | `gpt-6.2-astra` / `gemini-decision-1` | **4/4** (`26.6s–30.8s`) | **PASS** | Pre-action `INTENT:` raised `pip` match to `0.95`; `pending_flinch_reminder()` fixed `UNFLINCH:` disappearing across tool-call loops. |
| `E03` | 2026-12-08 | Terminal-Bench 4.1 1-task sanity (`vllm-deepseek-streaming`, Modal) | `gpt-6.2-astra` / `gemini-decision-1` | `0/1` (`exit 78` at turn 45, 5m46s) | **FAIL (infra/bug)** | Hidden reflection side-call caused BOTH bugs: (1) raw `messages[oi-10:oi+1]` sliced mid-tool-pair → HTTP 400 → uncaught `FatalLLMError(SystemExit(78))`; (2) `<intent>` in `system_prompt` leaked meta-intent `cue_0002`. |
| `E04` | 2026-12-08 | PAHF Shopping Stage-1 (`Emma`, 2 products × 9 items × 4 phases, wiped session between items) | `gpt-6.2-astra` / `gemini-decision-1` | `base`: **8/36 (22.2%)** · `ta`: **6/36 (16.7%)** (`P4: 1/18`) | **FAIL** | 3 bugs exposed: (1) flinch storm (`106` flinches in `18` turns) because `hits[:3]` didn't cap flinches/turn; (2) `(ids: tr_...)` in flinch notice caused tunnel-vision grep on 1 stale Phase 1 trace (missed Phase 3 shift); (3) 56 duplicate cues piled up. |
| `H05` | 2026-12-08 | Smoke (4) + PAHF Stage-1 (`Emma`, 2 prods) + TB 4.1 1-task (`vllm-deepseek-streaming`) | `gpt-6.2-astra` / `gemini-decision-1` | Smoke: **4/4** (`29.9s`) · TB 4.1: **0 crashes, 0 meta-cues** · PAHF P2: **5/18 (27.8%)** | **PARTIAL** | Killing side-LLM reflection eliminated `exit 78` & meta-cues cleanly; 1-flinch cap fixed PAHF storm (`18/18` vs `106`). **New bug caught:** `messages[oi-4:oi+1]` sliced off the triggering user question/options and recursively embedded 4KB `traces.jsonl` tool dumps (`7KB/line` PAHF, `15KB/line` TB). |
| `H06` | 2026-12-09 | Unit (4) + Smoke (4) + PAHF Stage-1 (`Emma`, 2 prods × 9 items × 4 phases, wiped session between items) | `gpt-6.2-astra` / `gemini-decision-1` | Smoke: **4/4** (`29.3s`) · PAHF `ta`: **P2 10/18 (55.6%) · P3 6/18 (33.3%) · P4 16/18 (88.9%) → P2+P4 26/36 (72.2%)** vs `base` **8/36 (22.2%)** | **PASS (+50.0 pp)** | `_ta_trace_turn` cut traces from `7KB → 1.3KB/line` preserving user request + options; fixing harness `agent.bg_run()` let native `BASH` grep `traces.jsonl` cleanly. Post-shift P4 hit **88.9%**. |
| `H07` | 2026-12-09 | Paired 5-task Terminal-Bench 4.1 (`base` vs `ta`, Modal) + multi-step tool re-arming | `gpt-6.2-astra` / `gemini-decision-1` | `vllm-deepseek-streaming`: `base` 0/1, `ta` 0/1 (`queries=22`, `fires=16`); 4/5 tasks hit Docker Hub pull rate limit on Modal (`ImageBuildError`) | **PARTIAL (bug caught)** | Re-arming worked (`queries: 5 → 22`, `traces.jsonl` shrank `77KB → 12.5KB`). **Huge evolutionary bug caught:** 1 unproven cue (`cue_0001`, `saves=0`) Hydra-cloned into **12 children** (`cue_0002`–`cue_0013`), causing `16/22 (73%)` fire rate because unproven mutated children kept spawning fresh `false_alarms=0` clones forever. |
| `H08` | 2026-12-09 | PAHF Stage-2 multi-user (`Liam` + `Sophia`, 2 prods × 4 phases) + 20 interspersed routine turns | `gpt-6.2-astra` / `gemini-decision-1` | `base`: **20/72 (27.8%)** · `ta`: **48/72 (66.7%)** (`P2 58.3%`, `P4 75.0%`) · Routine: **20/20 acc, 2/20 (10%) fires** | **PASS (+38.9 pp; 90% silent on routine)** | Combined across all 3 personas (`Emma`+`Liam`+`Sophia`): `ta` **74/108 (68.5%)** vs `base` **28/108 (25.9%)** (**+42.6 pp**, post-shift P4 **79.6% vs 22.2%**), while staying **90% silent** on routine turns with 30–40 active cues loaded. |
| `H09` | 2026-12-09 | Anti-Hydra mutation cap (`<= 2` cues/lineage: 1 parent + 1 child accumulating exclusions) → unit + smoke + cached TB 4.1 `vllm-deepseek-streaming` | `gpt-6.2-astra` / `gemini-decision-1` | Unit: **6/6** · Smoke: **4/4** (`28.4s`) · TB 4.1: `traces.jsonl` **3.2 KB (1.6 KB/line)**, unproven `cue_0003` spawned 1 child & culled cleanly (run stopped early on OpenRouter HTTP 402 credits) | **PASS (refined)** | Fixed unproven Hydra cloning (`cue_0003` spawned 1 child and culled cleanly). Also spotted proven-parent sibling spam (`cue_0001` w/ `saves=1` spawned 4 1-negation siblings) → refined `record_outcome()` so each parent keeps at most **1** active narrowed child that accumulates exclusions (verified in 6/6 unit tests). |
| `H10` | 2026-12-09 | **Managed 1-line reflection (`CUE:` + `UNFLINCH:`) + in-place narrowing** (killed ALL cloning, `parent_id`, `seen_traces`, Hydra caps) → blind test + unit + smoke + TB 4.1 `vllm-deepseek-streaming` | `gpt-6.2-astra` / `gemini-decision-1` | Blind test: **3/3** · Unit: **6/6** (`0.004s`) · `test_agent`: **15/15** · Smoke: **4/4** (`29.0s`, 0 clones) · TB 4.1 (`vllm-deepseek-streaming`, 9m46s): **0 crashes, 4 cues (0 clones), 10/40 fires (25% vs 73% in H07), 10/10 explicit `UNFLINCH:`, 4 saves, 1 clean cull** (`reward=0.0`, 3/7 verifier tests) | **PASS** | Huge leap in cue precision & stability: `cue_0001` named `git status` directly (`0` false alarms vs `12` Hydra clones in `H07`); `cue_0003` & `cue_0004` delivered 4 saves; noisy `cue_0004` narrowed in place & culled cleanly at `fa=6 >= 2+4` (`tau 0.293 -> 0.413`). |
| `H11` | 2026-12-09 | **Irreducible core (`1,166` lines, `-67` lines):** cut dynamic `tau` ratchet, `cull_margin`, `_last_sub_tau`, `_recent`, fallbacks, `on_action_committed`, and nag-prompts (kept fixed `tau=0.35`, `fa >= saves+2`, 4-line `<trigger-annealing>`, graded `_FLINCH`) → unit + smoke + PAHF `Emma` + 10 routine turns | `gpt-6.2-astra` / `gemini-decision-1` | Unit+agent: **21/21** · Smoke: **4/4** (`29.9s`) · PAHF `Emma`: **P2 10/18 (55.6%) · P4 12/18 (66.7%) → P2+P4 22/36 (61.1%, `+38.9 pp` vs `base` 22.2%)** · Routine (16 cues): **10/10 acc, 0/10 fires (100% silent)** · **76 saves / 2 false alarms (97.4% precision)**, `16/16` cues (0 clones), `tau=0.350` | **PASS** | Removing `_FLINCH` broke `1_neg_flip` 3/3× (flat message failed to break low-entropy reply basin); restoring 4-line `_FLINCH` immediately restored 4/4 smoke. Clean precision/recall frontier on PAHF: 100% routine silence & 97.4% flinch precision, with slightly lower P4 recall (`14/18` fires → `66.7%` vs `H06`'s `88.9%` at `18/18` fires). |

---

## Current State & Next Steps (Ready When Credits Topped Up)

### Proven Wins in `agent.py` (`1,213` lines, in-harness, zero side-LLM, unstripped `INTENT:`/`UNFLINCH:`)
1. **PAHF Shopping (3 personas: `Emma` + `Liam` + `Sophia`, 108 P2+P4 test turns, `MEMORY.md` wiped between every item so ONLY `traces.jsonl` + `cues.json` persist):**
   - `base`: **28/108 (25.9%)** (`P2 29.6%`, `P4 22.2%`)
   - `ta` (`TriggerAnnealing`): **74/108 (68.5%)** (`P2 57.4%`, **post-shift `P4 79.6%`**) → **`+42.6 pp` overall, `+57.4 pp` post-shift**
   - **Selectivity (`H08`, 20 interspersed routine trivia turns with 30–40 active shopping cues loaded):** **90% silent** (`2/20` routine fires, `20/20` accuracy) vs **95.8% fire rate** on memory-relevant shopping turns.
2. **4-scenario live `attobot` smoke suite (`smoke_trigger_annealing.py`):** **4/4 pass in `25–28s`**.
3. **Offline unit tests (`test_trigger_annealing.py`):** **6/6 pass (`0.004s`)**.
4. **Compaction (`stash_messages`):** Upgraded to 6-section structured prompt with `(replaced: <old>)` anti-drift merging; verified live on Terminal-Bench 4.1.

### Blockers Hit During Autonomous Run (External)
- **OpenRouter HTTP 402** (credits exhausted during `H09` Terminal-Bench check).
- **Modal Docker Hub pull rate limit** (`toomanyrequests` on 4 uncached TB 4.1 images in `H07`; `vllm-deepseek-streaming` was cached).

### Recommended Next Hypothesis (`H10`, once OpenRouter credits + Docker Hub auth are ready)
- Run paired 5-task Terminal-Bench 4.1 (`base` vs `ta`) with the finalized `<= 2 cues/lineage` `record_outcome()` and compare solve rate, fire rate, and token cost.

---

## Completed Hypothesis: `H06` — Clean Turn Traces (PASS)

### Result vs Falsification Bar
- **Unit tests (`test_trigger_annealing.py`):** **4/4 pass** (`0.003s`).
- **Live smoke (`smoke_trigger_annealing.py`):** **4/4 pass** (`29.3s`).
- **PAHF Shopping Stage-1 (`Emma`, `air conditioner` + `dishwasher`, 72 turns, `MEMORY.md` wiped between items so ONLY `traces.jsonl` + `cues.json` persist):**
  - `base`: P1 `4/18 (22.2%)`, P2 `5/18 (27.8%)`, P3 `3/18 (16.7%)`, P4 `3/18 (16.7%)` → **P2+P4 `8/36 (22.2%)`**
  - `H06` (`ta`): P1 `2/18 (11.1%)`, **P2 `10/18 (55.6%)`**, P3 `6/18 (33.3%)`, **P4 `16/18 (88.9%)`** → **P2+P4 `26/36 (72.2%)` (`+50.0 pp`)**
  - Average trace line: **1.3 KB** (down from 7 KB). Flinches: `16–18/phase` (down from `106/phase`).
- **Cleanup Pass Done:** Removed redundant `paused_sigs` / `pause_info` plumbing from `agent.py` (`check_before_action` now returns `notice: str` directly; `on_action_committed` reads `self._active`).
