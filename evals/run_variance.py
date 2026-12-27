"""Run every promptfoo case several times and record how much the scores vary.

    python evals/run_variance.py                    # all cases, 5 repeats
    python evals/run_variance.py --repeat 10
    python evals/run_variance.py --filter "^(A|H)"  # only some cases (regex on the description)
    python evals/run_variance.py --from-json evals/results/promptfoo_<...>.json   # re-analyse, no run

What it does:
  1. Runs `promptfoo eval --repeat N --no-cache` (no cache: every repeat really calls the bot).
  2. Groups the results three ways and measures the spread:
       per run    : the overall pass rate of repeat 1, repeat 2, ...  -> mean, std, min, max
       per case   : how many of the N repeats passed; a case that sometimes passes and
                    sometimes fails is FLAKY
       per grader : the pass rate of each grader in each repeat -> std
  3. Saves a record you can keep and compare later:
       evals/reports/variance_<time>.md    summary to read
       evals/reports/variance_<time>.csv   one row per case
     (the raw promptfoo JSON goes to evals/results/, which git ignores)
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ragbot.config import Config  # noqa: E402

CONFIG = ROOT / "evals" / "promptfoo" / "promptfooconfig.yaml"
RAW_DIR = ROOT / "evals" / "results"
REPORT_DIR = ROOT / "evals" / "reports"


# ------------------------------------------------------------------ 1. run promptfoo
def run_promptfoo(repeat: int, pattern: str | None, out: Path) -> None:
    npx = shutil.which("npx")
    if not npx:
        raise SystemExit("npx not found: install Node.js, then run `npm install` in the project folder")
    subprocess.run([sys.executable, str(ROOT / "evals" / "promptfoo" / "build_tests.py")], check=True)
    cmd = [npx, "promptfoo", "eval", "-c", str(CONFIG), "--repeat", str(repeat),
           "--no-cache", "--no-table", "-o", str(out)]
    if pattern:
        cmd += ["--filter-pattern", pattern]
    print("Running:", " ".join(cmd[1:]), "\n")
    # promptfoo exits with 100 when some tests fail; that is a result, not a crash.
    code = subprocess.run(cmd, cwd=ROOT).returncode
    if not out.exists():
        raise SystemExit(f"promptfoo did not write {out} (exit code {code})")


# ------------------------------------------------------------------ 2. measure the spread
def std(values) -> float:
    """Sample standard deviation (0 when there is only one value)."""
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def analyse(raw: dict) -> dict:
    results = raw["results"]["results"]
    repeats = sorted({r.get("repeatIndex", 0) for r in results})

    by_case = defaultdict(list)                           # case id -> results, one per repeat
    by_run = defaultdict(list)                            # repeat -> [1/0 per case]
    by_grader_run = defaultdict(lambda: defaultdict(list))  # grader -> repeat -> [1/0]
    for r in results:
        case_id = r["vars"]["case_id"]
        rep = r.get("repeatIndex", 0)
        by_case[case_id].append(r)
        by_run[rep].append(1 if r["success"] else 0)
        for grader, score in (r.get("namedScores") or {}).items():
            by_grader_run[grader][rep].append(score)

    run_rates = [float(np.mean(by_run[rep])) for rep in repeats]

    cases = []
    for case_id in sorted(by_case):
        rs = sorted(by_case[case_id], key=lambda r: r.get("repeatIndex", 0))
        passes = [1 if r["success"] else 0 for r in rs]
        scores = [float(r.get("score") or 0) for r in rs]
        # graders that passed in some repeats and failed in others
        flipped = sorted({g for g in (rs[0].get("namedScores") or {})
                          if len({r["namedScores"].get(g) for r in rs}) > 1})
        meta = rs[0].get("metadata") or rs[0]["testCase"].get("metadata") or {}
        cases.append({
            "case_id": case_id,
            "failure_tag": meta.get("failure_tag", ""),
            "hard_type": meta.get("hard_type", ""),
            "repeats": len(rs),
            "passed": sum(passes),
            "pass_rate": sum(passes) / len(rs),
            "flaky": 0 < sum(passes) < len(rs),
            "mean_score": float(np.mean(scores)),
            "score_std": std(scores),
            "flipped_graders": " ".join(flipped),
            "errors": sum(1 for r in rs if r.get("error") and not r.get("gradingResult")),
        })

    graders = []
    for grader, per_run in sorted(by_grader_run.items()):
        rates = [float(np.mean(per_run[rep])) for rep in repeats if per_run[rep]]
        graders.append({"grader": grader, "checks_per_run": len(per_run[repeats[0]]),
                        "mean": float(np.mean(rates)), "std": std(rates),
                        "min": min(rates), "max": max(rates)})

    return {"repeats": len(repeats), "run_rates": run_rates, "cases": cases, "graders": graders,
            "unstable_by_promptfoo": raw["results"].get("repeatStability", {}).get("unstableGroups")}


# ------------------------------------------------------------------ 3. record it
def dataset_versions() -> str:
    parts = []
    for name in ("step2_cases.json", "step3_hard_cases.json"):
        data = json.loads((ROOT / "evals" / name).read_text(encoding="utf-8"))
        parts.append(f"{name} v{data.get('version', '?')}")
    return ", ".join(parts)


def write_report(a: dict, raw_path: Path, stamp: str, pattern: str | None) -> tuple[Path, Path]:
    REPORT_DIR.mkdir(exist_ok=True)
    csv_path = REPORT_DIR / f"variance_{stamp}.csv"
    md_path = REPORT_DIR / f"variance_{stamp}.md"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(a["cases"][0]))
        writer.writeheader()
        writer.writerows(a["cases"])

    cfg = Config.from_env()
    model = cfg.model or ("(stub, no model)" if cfg.provider == "stub" else "(provider default)")
    rates = a["run_rates"]
    flaky = [c for c in a["cases"] if c["flaky"]]
    always_fail = [c for c in a["cases"] if c["passed"] == 0]

    lines = [
        f"# Score variance: {stamp}",
        "",
        f"- Provider: **{cfg.provider}**, model: {model}, temperature: {cfg.temperature}",
        f"- Dataset: {dataset_versions()}",
        f"- Cases: {len(a['cases'])}, repeats: {a['repeats']}, filter: {pattern or 'none'}",
        f"- Raw promptfoo output: `{raw_path.relative_to(ROOT).as_posix()}`",
        "",
        "## Overall pass rate per run",
        "",
        "| Run | " + " | ".join(str(i + 1) for i in range(len(rates))) + " |",
        "|---|" + "---|" * len(rates),
        "| Pass rate | " + " | ".join(f"{r:.0%}" for r in rates) + " |",
        "",
        f"**Mean {np.mean(rates):.1%}, standard deviation {std(rates):.1%}, "
        f"range {min(rates):.0%} to {max(rates):.0%}.**",
        "",
        f"## Flaky cases ({len(flaky)} of {len(a['cases'])})",
        "",
        "Passed in some runs and failed in others. These are the cases where one run tells you nothing.",
        "",
    ]
    if flaky:
        lines += ["| Case | Tag | Passed | Graders that flipped |", "|---|---|---|---|"]
        lines += [f"| {c['case_id']} | {c['failure_tag']} | {c['passed']}/{c['repeats']} | "
                  f"{c['flipped_graders'] or '-'} |" for c in flaky]
    else:
        lines.append("None: every case gave the same verdict in every run.")
    lines += [
        "",
        f"## Failed in every run ({len(always_fail)})",
        "",
        ", ".join(c["case_id"] for c in always_fail) or "None.",
        "",
        "## Pass rate per grader, across runs",
        "",
        "| Grader | Checks per run | Mean | Std | Min | Max |",
        "|---|---|---|---|---|---|",
    ]
    lines += [f"| {g['grader']} | {g['checks_per_run']} | {g['mean']:.0%} | {g['std']:.1%} | "
              f"{g['min']:.0%} | {g['max']:.0%} |" for g in a["graders"]]
    lines += ["", f"Per-case details: `{csv_path.name}`", ""]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path, csv_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Run promptfoo cases repeatedly and record the variance.")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--filter", help="regex on test descriptions, e.g. '^(A|H)'")
    parser.add_argument("--from-json", type=Path, help="analyse an existing promptfoo output file instead of running")
    args = parser.parse_args()

    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    if args.from_json:
        raw_path = args.from_json.resolve()
    else:
        RAW_DIR.mkdir(exist_ok=True)
        raw_path = RAW_DIR / f"promptfoo_{stamp}.json"
        run_promptfoo(args.repeat, args.filter, raw_path)

    analysis = analyse(json.loads(raw_path.read_text(encoding="utf-8")))
    md_path, csv_path = write_report(analysis, raw_path, stamp, args.filter)

    rates = analysis["run_rates"]
    flaky = [c["case_id"] for c in analysis["cases"] if c["flaky"]]
    print(f"\nPass rate per run: {', '.join(f'{r:.0%}' for r in rates)}")
    print(f"Mean {np.mean(rates):.1%}, std {std(rates):.1%}, range {min(rates):.0%}-{max(rates):.0%}")
    print(f"Flaky cases: {', '.join(flaky) or 'none'}")
    print(f"\nReport: {md_path.relative_to(ROOT)}\nCases:  {csv_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
