"""Harbor BaseAgent adapter to run attobot (with or without Trigger Annealing) on Terminal-Bench.

Usage:
  PYTHONPATH=/Users/lentan/repo/ai/attobot MODAL_IMAGE_BUILDER_VERSION=2025.06 \\
    harbor run -d terminal-bench/terminal-bench@4.1.0 --env modal \\
    --agent-import-path harbor_agent:AttobotAgent \\
    -m openai/gpt-6.2-astra --ak trigger_annealing=true -l 5
"""

from __future__ import annotations

import json
import os
import pathlib
import shlex
from typing import Any

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

ATTOBOT_DIR = pathlib.Path(__file__).resolve().parent


class AttobotAgent(BaseAgent):
    """Runs attobot natively inside a Harbor task container."""

    def __init__(
        self,
        logs_dir: pathlib.Path,
        model_name: str | None = None,
        trigger_annealing: bool = True,
        api_base: str = "https://openrouter.ai/api/v1",
        reasoning_effort: str = "medium",
        **kwargs: Any,
    ) -> None:
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        self.trigger_annealing = str(trigger_annealing).lower() not in ("0", "false", "no")
        self.api_base = api_base
        self.reasoning_effort = reasoning_effort

    @staticmethod
    def name() -> str:
        return "attobot"

    def version(self) -> str:
        return "0.1.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        await environment.exec("mkdir -p /tmp/attobot_run/agent")
        for rel in ("agent.py", "SOUL.md"):
            src = ATTOBOT_DIR / rel
            await environment.upload_file(src, f"/tmp/attobot_run/{rel}")
        res = await environment.exec(
            "python3 -c 'import requests' 2>/dev/null || "
            "python3 -m pip install --break-system-packages -q requests 2>/dev/null || "
            "pip3 install --break-system-packages -q requests 2>/dev/null || "
            "uv pip install --system --break-system-packages -q requests 2>/dev/null || "
            "(apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-requests) 2>/dev/null; "
            "python3 -c 'import requests'"
        )
        if res.return_code != 0:
            raise RuntimeError(f"failed to ensure requests in container: {res.stderr or res.stdout}")

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        api_key = os.environ.get("ATTOBOT_API_KEY") or os.environ.get("OPENROUTER_API_KEY") or ""
        gemini_key = os.environ.get("GEMINI_API_KEY") or ""
        cfg = {
            "model": self.model_name or "openai/gpt-6.2-astra",
            "api_base": self.api_base,
            "temperature": 0.0,
            "reasoning_effort": self.reasoning_effort,
            "trigger_annealing": self.trigger_annealing,
        }
        cfg_json = json.dumps(cfg)
        init_msg = json.dumps({"role": "user", "content": instruction})
        driver = (
            "import json, pathlib, subprocess, time, sys\n"
            "d = pathlib.Path('/tmp/attobot_run/agent')\n"
            "d.mkdir(parents=True, exist_ok=True)\n"
            f"(d / 'config.json').write_text({cfg_json!r})\n"
            "(d / 'SOUL.md').write_text(pathlib.Path('/tmp/attobot_run/SOUL.md').read_text())\n"
            "errf = open('/tmp/attobot_run/agent/stderr.log', 'w')\n"
            "p = subprocess.Popen([sys.executable, '/tmp/attobot_run/agent.py', str(d)], stdout=errf, stderr=errf)\n"
            "def msgs():\n"
            "    f = d / 'messages.jsonl'\n"
            "    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []\n"
            "def wait_done(prev, timeout=600):\n"
            "    t0 = time.time()\n"
            "    while time.time() - t0 < timeout:\n"
            "        if p.poll() is not None:\n"
            "            print('agent exited early:', p.returncode, file=sys.stderr)\n"
            "            return msgs()\n"
            "        ms = msgs()\n"
            "        if len(ms) > prev and ms[-1].get('role') == 'assistant' and not ms[-1].get('tool_calls'):\n"
            "            return ms\n"
            "        time.sleep(0.5)\n"
            "    return msgs()\n"
            "try:\n"
            "    ms = wait_done(0, 60)\n"
            f"    with (d / 'messages.jsonl').open('a') as f: f.write({init_msg!r} + '\\n')\n"
            "    wait_done(len(ms), 1200)\n"
            "finally:\n"
            "    p.terminate()\n"
            "    try: p.wait(timeout=5)\n"
            "    except Exception: p.kill()\n"
            "    errf.close()\n"
        )
        res = await environment.exec(
            f"python3 -c {shlex.quote(driver)}",
            env={"ATTOBOT_API_KEY": api_key, "GEMINI_API_KEY": gemini_key},
        )
        (self.logs_dir / "driver.log").write_text(
            f"return_code={res.return_code}\n--- stdout ---\n{res.stdout or ''}\n--- stderr ---\n{res.stderr or ''}\n"
        )
        for fn in ("LIFE.md", "cues.json", "traces.jsonl", "messages.jsonl", "stderr.log"):
            try:
                await environment.download_file(f"/tmp/attobot_run/agent/{fn}", self.logs_dir / fn)
            except Exception:
                pass
