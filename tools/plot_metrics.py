"""Plot training curves of one or more runs from their metrics.jsonl.

    python tools/plot_metrics.py runs/sweep_alpha_* --keys train/acc val/avg@16/MATH500 --out alpha.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load(run_dir):
    return [json.loads(line) for line in (Path(run_dir) / "metrics.jsonl").read_text().splitlines() if line]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--keys", nargs="+", default=["train/acc", "train/num_turns", "loss/flow", "optim/grad_norm"])
    parser.add_argument("--smooth", type=int, default=1, help="moving-average window")
    parser.add_argument("--out", default="curves.png")
    args = parser.parse_args()

    fig, axes = plt.subplots(1, len(args.keys), figsize=(4 * len(args.keys), 3.2), squeeze=False)
    for run in args.runs:
        rows = load(run)
        for ax, key in zip(axes[0], args.keys):
            points = [(r["step"], r[key]) for r in rows if key in r]
            if not points:
                continue
            steps, values = zip(*points)
            w = max(1, min(args.smooth, len(values)))
            smoothed = [sum(values[max(0, i - w + 1): i + 1]) / len(values[max(0, i - w + 1): i + 1])
                        for i in range(len(values))]
            ax.plot(steps, smoothed, label=Path(run).name)
            ax.set_title(key)
            ax.set_xlabel("step")
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print("saved", args.out)


if __name__ == "__main__":
    main()
