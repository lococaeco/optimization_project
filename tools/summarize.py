"""Print a table of validation results (last evaluation of each run).

    python tools/summarize.py runs/sweep_alpha_* [--metric avg@16]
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
    parser.add_argument("--metric", default="avg@16", help="avg@16 or pass@16 (avg@2 ... for quick tests)")
    args = parser.parse_args()

    table = {}
    for run in args.runs:
        row = last_val(run)
        if row is None:
            continue
        prefix = f"val/{args.metric}/"
        table[Path(run).name] = (row["step"], {k[len(prefix):]: v for k, v in row.items() if k.startswith(prefix)})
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
