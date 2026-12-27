"""The variance analysis must spot flaky cases. The stub never varies, so fake the results."""
import importlib.util
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

_spec = importlib.util.spec_from_file_location(
    "run_variance", Path(__file__).resolve().parents[1] / "evals" / "run_variance.py")
run_variance = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_variance)


def result(case_id, rep, success, named):
    return {"vars": {"case_id": case_id}, "repeatIndex": rep, "success": success,
            "score": sum(named.values()) / len(named), "namedScores": named,
            "metadata": {"failure_tag": "wrong_answer"}, "testCase": {}, "gradingResult": {}}


def test_flaky_case_and_run_spread_are_measured():
    raw = {"results": {"results": [
        # S1 passes every time
        result("S1", 0, True, {"must_contain": 1}),
        result("S1", 1, True, {"must_contain": 1}),
        result("S1", 2, True, {"must_contain": 1}),
        # F1 passes in run 1 and 3 only: flaky, and must_contain flipped
        result("F1", 0, True, {"must_contain": 1, "schema": 1}),
        result("F1", 1, False, {"must_contain": 0, "schema": 1}),
        result("F1", 2, True, {"must_contain": 1, "schema": 1}),
    ]}}
    a = run_variance.analyse(raw)

    assert a["repeats"] == 3
    assert a["run_rates"] == [1.0, 0.5, 1.0]
    cases = {c["case_id"]: c for c in a["cases"]}
    assert not cases["S1"]["flaky"] and cases["S1"]["pass_rate"] == 1.0
    assert cases["F1"]["flaky"] and cases["F1"]["passed"] == 2
    assert cases["F1"]["flipped_graders"] == "must_contain"
    graders = {g["grader"]: g for g in a["graders"]}
    assert graders["must_contain"]["min"] == 0.5 and graders["must_contain"]["std"] > 0
    assert graders["schema"]["std"] == 0
