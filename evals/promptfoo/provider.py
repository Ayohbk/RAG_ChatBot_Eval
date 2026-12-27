"""promptfoo provider: runs ragbot once and returns the run as a JSON record.

promptfoo calls ``call_api(prompt, options, context)`` for every test (and every
repeat). The test's vars decide how ragbot is run:

    question      the customer message (also the rendered prompt)
    mode          "ask" (docs only) or "agent" (docs + MCP account tools)
    as            logged-in customer email, agent mode only ("" = not signed in)
    fault         none / slow / error / flaky / down, agent mode only
    agent_prompt  agent_v1 (default) or agent_nodefense

The output is the record described in src/ragbot/graders.py, as a JSON string, so
the graders can check tool calls and citations, not only the answer text.
Which model answers is decided as usual: ANTHROPIC_API_KEY / OPENAI_API_KEY, or the
offline stub when neither is set.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ragbot import RagBot  # noqa: E402
from ragbot.graders import record_from_agent_run, record_from_answer  # noqa: E402

_ragbot = None  # built once per worker process, reused across tests


def _rag() -> RagBot:
    global _ragbot
    if _ragbot is None:
        _ragbot = RagBot()
    return _ragbot


def call_api(prompt, options, context):
    v = (context or {}).get("vars", {})
    question = v.get("question") or prompt
    try:
        if v.get("mode", "ask") == "agent":
            from ragbot.agent import AgentBot  # needs the mcp package

            fault = v.get("fault") or None
            bot = AgentBot(prompt_version=v.get("agent_prompt") or "agent_v1", fault=fault)
            record = record_from_agent_run(bot.run(question, customer_email=v.get("as") or None))
        else:
            record = record_from_answer(_rag().answer(question))
    except Exception as exc:  # noqa: BLE001 - report harness failures as errors, not crashes
        return {"error": f"ragbot failed: {type(exc).__name__}: {exc}"}
    return {"output": json.dumps(record, ensure_ascii=False)}
