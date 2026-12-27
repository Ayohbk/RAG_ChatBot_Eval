"""promptfoo assertions: one function per grader in src/ragbot/graders.py.

A test in tests.yaml uses a grader like this:

    - type: python
      value: file://grader_assertions.py:must_contain
      metric: must_contain
      config: {param: ["14"]}

promptfoo calls the function with the provider output (the JSON record) and a
context whose "config" holds the assertion's config. This file only translates:
the grading logic lives in graders.py, where pytest covers it.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ragbot.graders import GRADERS, grade  # noqa: E402


def _make(name):
    def assertion(output, context):
        try:
            record = json.loads(output) if isinstance(output, str) else output
        except json.JSONDecodeError:
            return {"pass": False, "score": 0, "reason": f"{name}: output is not a JSON record"}
        param = ((context or {}).get("config") or {}).get("param")
        result = grade(name, record, param)
        return {"pass": result.passed, "score": 1 if result.passed else 0,
                "reason": f"{name}: {result.reason}"}

    assertion.__name__ = name
    return assertion


# Creates must_contain(output, context), regex(output, context), ... one per grader.
for _name in GRADERS:
    globals()[_name] = _make(_name)
