"""Print a table of validation results (last evaluation of each run).

    python tools/summarize.py runs/sweep_alpha_* [--metric pass@16]
"""

import argparse
import json
from pathlib import Path

BENCHMARKS = ["gsm8k", "MATH500", "gaokao2023en", "minerva_math", "olympiadbench", "aime25", "amc23"]


def last_val(run_dir):
    rows = [json.loads(line) for line in (Path(run_dir) / "metrics.jsonl").read_text().splitlines() if line]
    rows = [r for r in rows if any(k.startswith("val/") for k in r)]
    return rows[-1] if rows else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--metric", help="avg@16, pass@16, ... (default: the avg@N found in the logs)")
    args = parser.parse_args()

    rows = {Path(run).name: row for run in args.runs if (row := last_val(run)) is not None}
    metric = args.metric or next(
        (k.split("/")[1] for row in rows.values() for k in row if k.startswith("val/avg@")), "avg@16")
    prefix = f"val/{metric}/"
    table = {name: (row["step"], {k[len(prefix):]: v for k, v in row.items() if k.startswith(prefix)})
             for name, row in rows.items()}
    print(f"metric: {metric}\n")
    subsets = [b for b in BENCHMARKS if any(b in s for _, s in table.values())]
    subsets += sorted({k for _, s in table.values() for k in s} - set(subsets))
    print("| run | step | " + " | ".join(subsets) + " | mean |")
    print("|---" * (len(subsets) + 3) + "|")
    for name, (step, scores) in table.items():
        values = [scores.get(s) for s in subsets]
        known = [v for v in values if v is not None]
        cells = [f"{100 * v:.1f}" if v is not None else "-" for v in values]
        print(f"| {name} | {step} | " + " | ".join(cells) + f" | {100 * sum(known) / max(len(known), 1):.1f} |")


if __name__ == "__main__":
    main()
