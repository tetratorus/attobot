# attobot — Agent Rules & Workflow

## Sculptor Loop (Default Engineering Process)
1. **Hypothesize first:** Write a concrete hypothesis, falsification bar, and minimal test setup in `EXPERIMENTS.md` before changing code.
2. **Big moves, test early:** Implement the clean structural change (no monkeypatching) and run the smallest decisive Stage-1 test first before scaling up.
3. **Refine & tighten:** Once a hypothesis passes, do a dedicated cleanup pass to trim lines, remove dead code, and keep `agent.py` minimal (remember `agent.py` is injected verbatim into `<harness>`).
4. **Log everything:** Record every experiment's exact command, numbers, failures, and verdict in `EXPERIMENTS.md`.

## Design Guardrails
- **All wordsmithing consumed by agents** (filenames, prompts, headers, cue wording) must be blind-tested on fresh subagents/children (word → concept, not concept → word).
- **No hidden side-LLMs / oversteering subconscious:** Keep Trigger Annealing native to `agent.py` using `traces.jsonl` (raw append-only) + `cues.json` + native tools (`BASH`/`READ_FILE`).
- **Keep `INTENT:` and `UNFLINCH:` unstripped** in `messages.jsonl` and replies for full transparency and auditability.

## Verification Commands
```bash
# Offline unit tests (~0.003s)
/Users/lentan/repo/ai/finetuning/.venv/bin/python -m unittest test_trigger_annealing.py -v

# 4-scenario parallel live smoke suite (~30s, gpt-6.2-astra + gemini-decision-1)
/Users/lentan/repo/ai/finetuning/.venv/bin/python smoke_trigger_annealing.py

# Syntax check
/Users/lentan/repo/ai/finetuning/.venv/bin/python -m py_compile agent.py harbor_agent.py smoke_trigger_annealing.py test_trigger_annealing.py
```
