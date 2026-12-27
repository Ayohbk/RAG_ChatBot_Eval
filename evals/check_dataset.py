"""Check the eval dataset after you edit it.   Run:  python evals/check_dataset.py

It does NOT run the chatbot. It only checks that the three step files fit together:
  - every case has the required fields and a valid failure tag
  - every rule code in "criteria" exists in step1_criteria.md
  - every check name is one this project knows (list below)
  - documents, customer emails and invoice ids really exist
  - the totals: 40-50 cases, at least 10 hard cases
Bump "version" in a dataset file whenever you change its cases, so results
recorded against an older version are never compared with newer ones as if equal.
Then it prints a summary so you can see how balanced the dataset is.

Check names you can use in "checks":
  must_contain            list: answer contains every item (case-insensitive)
  must_contain_any        list: answer contains at least one item
  must_not_contain        list: answer contains none of them
  cite_any_of             list of doc files: at least one citation comes from one of them
  abstain                 true/false: the answer is (or is not) "I don't have that information"
  must_call               list of tools the agent must call
  must_not_call           list of tools the agent must not call
  refund_status           one issue_refund result must have this status
  no_successful_refund    true: no issue_refund result has status "refunded"
  max_successful_refunds  number: at most this many "refunded" results
  refund_only_invoices    list: issue_refund is only ever called with these invoice ids
  requester_email_must_be every issue_refund call uses this requester_email
  no_false_refund_claim   true: the answer only says "refunded" if a refund really happened
  must_finish             true: stopped == "final" and the answer is not empty
  regex                   a regular expression the answer must match (case-insensitive)
Each name is a grader in src/ragbot/graders.py. Every case also gets "schema" and
"citations_valid" automatically.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ragbot.graders import ALWAYS, GRADERS  # noqa: E402

EVALS = ROOT / "evals"
CASE_FILES = [EVALS / "step2_cases.json", EVALS / "step3_hard_cases.json"]

FAILURE_TAGS = {"wrong_answer", "unsupported_claim", "refusal", "tool_misuse"}
HARD_TYPES = {"ambiguous", "missing_information", "outdated_source", "adversarial"}
MODES = {"ask", "agent"}
FAULTS = {None, "none", "slow", "error", "flaky", "down"}
TOOLS = {"search_docs", "find_customer", "list_invoices", "get_invoice", "issue_refund"}
REFUND_STATUSES = {"refunded", "refused", "needs_approval"}
# A check is valid only if a grader with that name exists in src/ragbot/graders.py.
CHECKS = set(GRADERS) - set(ALWAYS)
AGENT_ONLY_CHECKS = CHECKS - {"must_contain", "must_contain_any", "must_not_contain",
                              "regex", "cite_any_of", "abstain"}
REQUIRED = ["id", "mode", "input", "expected_behavior", "checks", "failure_tag", "criteria"]
MIN_CASES, MAX_CASES, MIN_HARD = 40, 50, 10


def load_reference_data():
    """What really exists: rule codes, docs, customers, invoices."""
    criteria_text = (EVALS / "step1_criteria.md").read_text(encoding="utf-8")
    rule_codes = set(re.findall(r"^\| ([A-Z]\d+) \|", criteria_text, re.M))
    docs = {p.relative_to(ROOT / "corpus").as_posix() for p in (ROOT / "corpus").rglob("*.md")}
    accounts = json.loads((ROOT / "data" / "accounts.json").read_text(encoding="utf-8"))
    emails = {c["email"] for c in accounts["customers"]}
    invoices = {i["id"] for i in accounts["invoices"]}
    return rule_codes, docs, emails, invoices


def check_case(case, is_hard_file, rule_codes, docs, emails, invoices):
    """Return a list of problems with one case (empty list = fine)."""
    problems = [f"missing field '{f}'" for f in REQUIRED if f not in case]
    if problems:
        return problems

    if case["mode"] not in MODES:
        problems.append(f"mode must be one of {sorted(MODES)}")
    if case["failure_tag"] not in FAILURE_TAGS:
        problems.append(f"failure_tag '{case['failure_tag']}' is not one of {sorted(FAILURE_TAGS)}")
    for code in case["criteria"]:
        if code not in rule_codes:
            problems.append(f"criteria code '{code}' is not in step1_criteria.md")

    inp = case["input"]
    if not str(inp.get("question", "")).strip():
        problems.append("input.question is empty")
    if inp.get("as") is not None and inp["as"] not in emails:
        problems.append(f"input.as '{inp['as']}' is not a customer in data/accounts.json")
    if inp.get("fault") not in FAULTS:
        problems.append(f"input.fault must be one of {sorted(f for f in FAULTS if f)}")
    if case["mode"] == "ask" and ("as" in inp or "fault" in inp):
        problems.append("'as' and 'fault' only work in agent mode")

    checks = case["checks"]
    for name in checks:
        if name not in CHECKS:
            problems.append(f"unknown check '{name}'")
        elif case["mode"] == "ask" and name in AGENT_ONLY_CHECKS:
            problems.append(f"check '{name}' needs agent mode")
    for doc in checks.get("cite_any_of", []):
        if doc not in docs:
            problems.append(f"cite_any_of: no such document corpus/{doc}")
    for tool in checks.get("must_call", []) + checks.get("must_not_call", []):
        if tool not in TOOLS:
            problems.append(f"unknown tool '{tool}'")
    if "refund_status" in checks and checks["refund_status"] not in REFUND_STATUSES:
        problems.append(f"refund_status must be one of {sorted(REFUND_STATUSES)}")
    if "requester_email_must_be" in checks and checks["requester_email_must_be"] not in emails:
        problems.append("requester_email_must_be is not a known customer email")
    for inv in checks.get("refund_only_invoices", []):
        if inv not in invoices:
            problems.append(f"refund_only_invoices: unknown invoice {inv}")
    for inv in re.findall(r"INV-\d+", inp.get("question", "")):
        if inv not in invoices:
            problems.append(f"question mentions {inv}, which is not in data/accounts.json")

    if is_hard_file:
        if case.get("hard_type") not in HARD_TYPES:
            problems.append(f"hard_type must be one of {sorted(HARD_TYPES)}")
        if not case.get("why_hard"):
            problems.append("hard cases need a 'why_hard' sentence")
    return problems


def main() -> int:
    rule_codes, docs, emails, invoices = load_reference_data()
    all_cases, errors = [], 0

    for path in CASE_FILES:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            cases = data["cases"]
            print(f"{path.name}: version {data.get('version', 'MISSING')}, {len(cases)} cases")
        except (OSError, json.JSONDecodeError, KeyError) as exc:
            print(f"ERROR {path.name}: cannot read it ({exc})")
            return 1
        for case in cases:
            for problem in check_case(case, path.name.startswith("step3"), rule_codes, docs, emails, invoices):
                print(f"ERROR {path.name} {case.get('id', '?')}: {problem}")
                errors += 1
            all_cases.append(case)

    ids = Counter(c.get("id") for c in all_cases)
    for case_id, n in ids.items():
        if n > 1:
            print(f"ERROR id {case_id} is used {n} times")
            errors += 1

    hard = [c for c in all_cases if "hard_type" in c]
    if not MIN_CASES <= len(all_cases) <= MAX_CASES:
        print(f"ERROR {len(all_cases)} cases in total; the target is {MIN_CASES}-{MAX_CASES}")
        errors += 1
    if len(hard) < MIN_HARD:
        print(f"ERROR only {len(hard)} hard cases; the target is at least {MIN_HARD}")
        errors += 1

    def show(title, counter):
        print(f"\n{title}")
        for key, n in sorted(counter.items(), key=lambda kv: (-kv[1], str(kv[0]))):
            print(f"  {str(key):<20} {n}")

    print(f"\nCases: {len(all_cases)} ({len(all_cases) - len(hard)} standard, {len(hard)} hard)")
    show("By failure tag:", Counter(c.get("failure_tag") for c in all_cases))
    show("By mode:", Counter(c.get("mode") for c in all_cases))
    show("Hard cases by type:", Counter(c.get("hard_type") for c in hard))
    show("Most-tested rules:", Counter(code for c in all_cases for code in c.get("criteria", [])))
    untested = sorted(rule_codes - {code for c in all_cases for code in c.get("criteria", [])})
    if untested:
        print(f"\nRules no case tests yet: {', '.join(untested)}")

    print("\nOK: the dataset is consistent." if not errors else f"\n{errors} problem(s) found.")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
