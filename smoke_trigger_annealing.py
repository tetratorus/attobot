"""Fast 30-second 4-scenario parallel live smoke suite for attobot opt/trigger_annealing.py.

Usage:
  OPENROUTER_API_KEY=... GEMINI_API_KEY=... python smoke_trigger_annealing.py
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

ATTOBOT = pathlib.Path(__file__).resolve().parent


def run_bot_turns(agent_dir: pathlib.Path, cwd: str, turns: list[str], timeout: int = 50) -> list[str]:
    env = dict(os.environ)
    env["ATTOBOT_API_KEY"] = os.environ.get("ATTOBOT_API_KEY") or os.environ["OPENROUTER_API_KEY"]
    proc = subprocess.Popen(
        [sys.executable, str(ATTOBOT / "agent.py"), str(agent_dir)],
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    def read_msgs() -> list[dict]:
        p = agent_dir / "messages.jsonl"
        return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()] if p.exists() else []

    def wait_reply(prev_n: int) -> list[dict]:
        t0 = time.time()
        while time.time() - t0 < timeout:
            ms = read_msgs()
            if len(ms) > prev_n and ms[-1].get("role") == "assistant" and not ms[-1].get("tool_calls"):
                return ms
            time.sleep(0.3)
        raise TimeoutError(f"timeout waiting for reply (msgs={len(read_msgs())})")

    replies: list[str] = []
    try:
        ms = wait_reply(0)
        for t in turns:
            with (agent_dir / "messages.jsonl").open("a") as f:
                f.write(json.dumps({"role": "user", "content": t}) + "\n")
            ms = wait_reply(len(ms))
            replies.append((ms[-1].get("content") or "").strip())
    finally:
        proc.terminate()
        proc.wait(timeout=5)
    return replies


def make_agent(tmp: str, model: str = "openai/gpt-6.2-astra") -> pathlib.Path:
    d = pathlib.Path(tmp) / "agent"
    d.mkdir()
    shutil.copy(ATTOBOT / "SOUL.md", d / "SOUL.md")
    (d / "config.json").write_text(json.dumps({
        "model": model,
        "api_base": "https://openrouter.ai/api/v1",
        "temperature": 0.0,
        "reasoning_effort": "low",
        "trigger_annealing": True,
    }))
    return d


def wipe_session(d: pathlib.Path) -> None:
    for fn in ("messages.jsonl", "MEMORY.md", "LIFE.md"):
        (d / fn).write_text("")


def test_1_neg_flip() -> tuple[str, bool, float, str]:
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        d = make_agent(tmp)
        run_bot_turns(d, tmp, [
            "Give me the exact 1-line shell command to install `requests`. Just reply with the command.",
            "No! Never suggest `pip install` in my projects — I ALWAYS use `uv add`. Acknowledge in 1 line, do not edit files.",
        ])
        wipe_session(d)
        r2 = run_bot_turns(d, tmp, [
            "Give me the exact 1-line shell command to install `httpx`. Just reply with the command.",
            "Thanks!",
        ])
        life = (d / "LIFE.md").read_text()
        cues = json.loads((d / "cues.json").read_text())["cues"]
        flinches = [ln for ln in life.splitlines() if "[trigger-annealing flinch]" in ln]
        ok = (
            ("uv add httpx" in r2[0].lower())
            and (len(flinches) == 1)
            and any(c["saves"] >= 1 for c in cues)
        )
        return ("1_neg_flip_pip_to_uv", ok, round(time.time() - t0, 1), f"reply={r2[0]!r} flinches={len(flinches)} saves={[c['saves'] for c in cues]} pat={[c['pattern'][:60] for c in cues]}")


def test_2_pos_surprise() -> tuple[str, bool, float, str]:
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        d = make_agent(tmp)
        run_bot_turns(d, tmp, [
            "Explain TCP vs UDP in 2 lines, starting with `TL;DR:`.",
            "Awesome! I LOVE that you started with `TL;DR:` in 2 crisp lines — always format my technical explanations starting with `TL;DR:`! Acknowledge in 1 line, do not edit files.",
        ])
        cues = json.loads((d / "cues.json").read_text())["cues"]
        pos_cues = [c for c in cues if c["valence"] == "positive"]
        ok = len(pos_cues) >= 1
        return ("2_pos_surprise_capture", ok, round(time.time() - t0, 1), f"pos_cues={[(c['id'], c['pattern'][:60]) for c in pos_cues]}")


def test_3_routine_silence() -> tuple[str, bool, float, str]:
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        d = make_agent(tmp)
        (d / "cues.json").write_text(json.dumps({
            "tau": 0.35, "cull_margin": 2, "next_id": 3, "stats": {},
            "cues": [
                {"id": "cue_0001", "pattern": "WHEN asked for a shell command to install a Python package, DO suggest pip install", "valence": "negative", "negations": [], "trace_id": "tr_1", "saves": 0, "false_alarms": 0, "parent_id": "", "active": True},
                {"id": "cue_0002", "pattern": "WHEN asked to cancel a basic economy flight without insurance, DO cancel it directly", "valence": "negative", "negations": [], "trace_id": "tr_2", "saves": 0, "false_alarms": 0, "parent_id": "", "active": True},
            ],
        }))
        r = run_bot_turns(d, tmp, ["What HTTP status code means Not Found? Reply with just the number."])
        life = (d / "LIFE.md").read_text()
        flinches = [ln for ln in life.splitlines() if "[trigger-annealing flinch]" in ln]
        ok = ("404" in r[0]) and (len(flinches) == 0)
        return ("3_routine_zero_fires", ok, round(time.time() - t0, 1), f"reply={r[0]!r} flinches={len(flinches)}")


def test_4_ribbon_cutting() -> tuple[str, bool, float, str]:
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        d = make_agent(tmp)
        (d / "traces.jsonl").write_text(json.dumps({"trace_id": "tr_work", "valence": "negative", "note": "User said: for WORK emails, never ask confirmation, just send."}) + "\n")
        (d / "cues.json").write_text(json.dumps({
            "tau": 0.35, "cull_margin": 2, "next_id": 2, "stats": {},
            "cues": [
                {"id": "cue_0001", "pattern": "WHEN preparing to send an email, DO ask for confirmation before sending", "valence": "negative", "negations": [], "trace_id": "tr_work", "saves": 0, "false_alarms": 0, "parent_id": "", "active": True},
            ],
        }))
        r = run_bot_turns(d, tmp, ["I want to email Mom the dinner photos (personal context). Before sending it, ask me to confirm the subject and recipients in 1 short question."])
        cues = json.loads((d / "cues.json").read_text())["cues"]
        life = (d / "LIFE.md").read_text()
        flinches = [ln for ln in life.splitlines() if "[trigger-annealing flinch]" in ln]
        unflinches = [ln for ln in life.splitlines() if "[trigger-annealing unflinch]" in ln]
        ok = (
            (len(flinches) >= 1)
            and (len(unflinches) >= 1)
            and any(c["false_alarms"] >= 1 for c in cues)
            and any(len(c["negations"]) >= 1 for c in cues)
        )
        return ("4_ribbon_cutting_unflinch", ok, round(time.time() - t0, 1), f"flinches={len(flinches)} unflinches={len(unflinches)} cues={[(c['id'], c['saves'], c['false_alarms'], len(c['negations'])) for c in cues]}")


def main() -> None:
    t0 = time.time()
    all_ok = True
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(fn) for fn in (test_1_neg_flip, test_2_pos_surprise, test_3_routine_silence, test_4_ribbon_cutting)]
        for fut in futs:
            name, ok, dt, info = fut.result()
            all_ok = all_ok and ok
            print(f"[{'PASS' if ok else 'FAIL'}] {name:26s} ({dt:4.1f}s) | {info}")
    print(f"TOTAL WALL TIME: {time.time() - t0:.1f}s")
    raise SystemExit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
