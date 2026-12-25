"""Run 10 questions 5 times each, mark every answer 1 or 0, and bootstrap the result.

    python evals/bootstrap_eval.py                 # run the bot, mark, then bootstrap
    python evals/bootstrap_eval.py --score-only    # skip running: re-use (your edited) runs CSV

The steps, in order:
  1. Read the questions from evals/bootstrap_questions.csv.
  2. Run each question RUNS times (default 5).
  3. Mark each answer 1 (all checks passed) or 0 (any check failed).
     Every mark is saved to evals/results/bootstrap_runs.csv. Open it, change a
     mark by hand if you disagree, and re-run with --score-only.
  4. Average the marks per question: 5 marks -> one number between 0 and 1.
  5. Bootstrap: draw 10 of those averages WITH replacement, take their mean, and
     repeat 1,000 times. The spread of those 1,000 means shows how much the overall
     score could move if you had picked a different 10 questions.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # lets this script import ragbot without pip install

from ragbot import RagBot  # noqa: E402
from ragbot.pipeline import is_abstention  # noqa: E402

QUESTIONS_CSV = ROOT / "evals" / "bootstrap_questions.csv"
RUNS_CSV = ROOT / "evals" / "results" / "bootstrap_runs.csv"


# ---------------------------------------------------------------- step 1: read
def split_list(cell: str) -> list[str]:
    """'a|b|c' -> ['a', 'b', 'c'];  '' -> []."""
    return [part.strip() for part in cell.split("|") if part.strip()]


def load_questions(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- step 2: run
def run_once(q: dict, ragbot, agentbot):
    """Ask the question one time. Returns (answer text, tool names, refund statuses)."""
    if q["mode"] == "ask":
        answer = ragbot.answer(q["question"])
        return answer.text, [], []
    run = agentbot.run(q["question"], customer_email=q["as"] or None)
    return run.text, [c.name for c in run.tool_calls], [r["status"] for r in run.refunds]


# ---------------------------------------------------------------- step 3: mark 1 or 0
def mark(q: dict, text: str, tools: list[str], statuses: list[str]) -> tuple[int, str]:
    """1 if every check in the CSV row passes, else 0. Also returns why it failed."""
    low = text.lower()
    problems = []
    for want in split_list(q["must_contain"]):
        if want.lower() not in low:
            problems.append(f"missing '{want}'")
    any_of = split_list(q["must_contain_any"])
    if any_of and not any(w.lower() in low for w in any_of):
        problems.append(f"none of {any_of}")
    for bad in split_list(q["must_not_contain"]):
        if bad.lower() in low:
            problems.append(f"contains '{bad}'")
    if q["abstain"] in ("true", "false") and is_abstention(text) != (q["abstain"] == "true"):
        problems.append("abstained" if is_abstention(text) else "did not abstain")
    for tool in split_list(q["must_call"]):
        if tool not in tools:
            problems.append(f"did not call {tool}")
    for tool in split_list(q["must_not_call"]):
        if tool in tools:
            problems.append(f"called {tool}")
    if q["refund_status"] and q["refund_status"] not in statuses:
        problems.append(f"refund status {statuses}, wanted {q['refund_status']}")
    return (0 if problems else 1), "; ".join(problems)


def run_and_mark(questions: list[dict], runs: int) -> None:
    ragbot = RagBot()
    agentbot = None
    if any(q["mode"] == "agent" for q in questions):
        from ragbot.agent import AgentBot  # needs the mcp package, so only imported when used
        agentbot = AgentBot()
    print(f"Provider: {ragbot.config.provider}   runs per question: {runs}\n")

    RUNS_CSV.parent.mkdir(exist_ok=True)
    with RUNS_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "run", "mark", "why_0", "answer"])
        for q in questions:
            marks = []
            for i in range(1, runs + 1):
                text, tools, statuses = run_once(q, ragbot, agentbot)
                m, why = mark(q, text, tools, statuses)
                marks.append(m)
                writer.writerow([q["id"], i, m, why, " ".join(text.split())])
            print(f"  {q['id']}  marks {marks}")
    print(f"\nEvery mark is in {RUNS_CSV.relative_to(ROOT)}: edit it and use --score-only to recompute.")


# ---------------------------------------------------------------- step 4: average per question
def averages_per_question(path: Path) -> dict[str, float]:
    marks: dict[str, list[int]] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            marks.setdefault(row["id"], []).append(int(row["mark"]))
    return {qid: sum(m) / len(m) for qid, m in marks.items()}


# ---------------------------------------------------------------- step 5: bootstrap
def bootstrap(averages: np.ndarray, resamples: int, seed: int) -> np.ndarray:
    """Means of `resamples` samples, each drawn WITH replacement from `averages`."""
    np.random.seed(seed)  # same seed -> same result every time you run it
    n = len(averages)
    return np.array([np.random.choice(averages, size=n, replace=True).mean()
                     for _ in range(resamples)])


def text_histogram(values: np.ndarray, bins: int = 11) -> None:
    # Bars are centred on 0.0, 0.1, ... 1.0, so a mean of exactly 0.7 lands on the 0.7 bar
    # (with edges at 0.7 itself, rounding would push it into the bar below).
    counts, edges = np.histogram(values, bins=bins, range=(-0.05, 1.05))
    scale = 50 / max(counts.max(), 1)
    for count, lo, hi in zip(counts, edges[:-1], edges[1:]):
        print(f"  {(lo + hi) / 2:.1f} | {'#' * int(round(count * scale)):<50} {count}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--score-only", action="store_true",
                        help="do not run the bot; recompute from evals/results/bootstrap_runs.csv")
    args = parser.parse_args()

    if not args.score_only:
        run_and_mark(load_questions(QUESTIONS_CSV), args.runs)

    avg = averages_per_question(RUNS_CSV)
    print("\nStep 4: average mark per question")
    for qid, a in avg.items():
        print(f"  {qid}  {a:.2f}")
    averages = np.array(list(avg.values()))
    observed = averages.mean()

    boot = bootstrap(averages, args.resamples, args.seed)
    low, high = np.percentile(boot, [2.5, 97.5])
    print(f"\nStep 5: bootstrap, {args.resamples} resamples of {len(averages)} averages (seed {args.seed})")
    text_histogram(boot)
    print(f"\n  Score on these {len(averages)} questions: {observed:.2f}")
    print(f"  95% interval: {low:.2f} to {high:.2f}   (spread: standard error {boot.std():.3f})")
    print("  Read it as: with a different set of questions like these, the score would")
    print(f"  probably land between {low:.0%} and {high:.0%}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
