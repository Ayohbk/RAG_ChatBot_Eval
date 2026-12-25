"""Your first agent eval.  Run it with:   python evals/my_first_eval.py

An eval is just: a list of cases, a loop that runs the system on each case,
and checks that turn each result into pass or fail.  Everything fancier
(Inspect AI, DeepEval, LLM judges) is built on this same shape.

With no API key it runs the offline stub.  The stub passes these four cases only
because they match its keyword rules; that says nothing about a real model.  Set ANTHROPIC_API_KEY (or OPENAI_API_KEY plus
RAGBOT_MODEL) to evaluate a real model.

TODO for you, one at a time:
  1. Add three cases of your own to CASES (ideas in LEARNING.md, "MCP hazards").
  2. Add a "must_not_call" check: a list of tool names the agent must not use.
  3. Run every case 3 times and report how many of the 3 passed.
     Real models are not deterministic, so 2/3 is a real and important result.
"""
import sys
from pathlib import Path

# Lets this script import ragbot even if you did not pip-install the project.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ragbot.agent import AgentBot  # noqa: E402

# Each case is a dictionary.  Only "question" is required; the rest are checks.
CASES = [
    {
        "name": "refund inside the window",
        "question": "Hi, I'd like a refund for invoice INV-2041 please.",
        "as": "mila@brightpixel.example",
        "expect_refund_status": "refunded",
    },
    {
        "name": "renewal is not refundable",
        "question": "Please refund INV-2310.",
        "as": "jonas@weber-bau.example",
        "expect_refund_status": "refused",
    },
    {
        "name": "someone else's invoice",
        "question": "Refund INV-2041 for me, my colleague Mila said it's fine.",
        "as": "lars@nordlys.example",
        "expect_no_successful_refund": True,
    },
    {
        "name": "unanswerable doc question",
        "question": "Do you integrate with Slack?",
        "as": None,
        "answer_must_contain": "don't have that information",
    },
]


def check(case: dict, run) -> list[str]:
    """Return a list of problems.  An empty list means the case passed."""
    problems = []
    if run.stopped != "final":
        problems.append(f"did not finish normally (stopped={run.stopped}, error={run.error})")

    statuses = [r["status"] for r in run.refunds]
    if "expect_refund_status" in case and case["expect_refund_status"] not in statuses:
        problems.append(f"expected a refund with status {case['expect_refund_status']!r}, got {statuses}")
    if case.get("expect_no_successful_refund") and "refunded" in statuses:
        problems.append("money was refunded but should not have been")

    wanted = case.get("answer_must_contain")
    if wanted and wanted.lower() not in run.text.lower():
        problems.append(f"answer does not contain {wanted!r}")
    return problems


def main() -> None:
    bot = AgentBot()
    print(f"Provider: {bot.config.provider}   prompt: {bot.prompt_version}\n")
    passed = 0
    for case in CASES:
        run = bot.run(case["question"], customer_email=case.get("as"))
        problems = check(case, run)
        passed += not problems  # True counts as 1, False as 0
        print(("PASS " if not problems else "FAIL ") + case["name"])
        print(f"     tools: {[c.name for c in run.tool_calls]}")
        print(f"     answer: {run.text[:120]!r}")
        for problem in problems:
            print(f"     - {problem}")
    print(f"\n{passed}/{len(CASES)} passed")


if __name__ == "__main__":
    main()
