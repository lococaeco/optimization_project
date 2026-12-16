"""Binary terminal reward: 1 if the final boxed answer matches the ground truth (math-verify)."""

import torch


def _score_one(response, ground_truth):
    # Runs inside a worker process.  We switch off math-verify's own signal-based
    # timeouts and let the process pool enforce the timeout instead.
    from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig, parse
    from math_verify.grader import verify

    gold = parse("\\boxed{" + str(ground_truth) + "}", (LatexExtractionConfig(),), parsing_timeout=None)
    pred = parse(response, (ExprExtractionConfig(), LatexExtractionConfig()), parsing_timeout=None)
    if not gold or not pred:
        return 0.0
    return 1.0 if any(verify(gold, p, timeout_seconds=None) for p in pred) else 0.0


def _score_row(row):
    return _score_one(*row)


class MathReward:
    def __init__(self, num_workers=32, timeout=10.0):
        self.num_workers = num_workers
        self.timeout = timeout

    def __call__(self, batch):
        from pebble import ProcessPool

        rows = [
            (str(response), reward_model["ground_truth"])
            for response, reward_model in zip(
                batch.non_tensor_batch["response"], batch.non_tensor_batch["reward_model"], strict=True
            )
        ]
        scores, failed = [], 0
        with ProcessPool(max_workers=min(self.num_workers, len(rows))) as pool:
            results = pool.map(_score_row, rows, timeout=self.timeout).result()
            for _ in rows:
                try:
                    scores.append(float(next(results)))
                except Exception:  # timeouts or parser crashes count as wrong
                    scores.append(0.0)
                    failed += 1
        acc = torch.tensor(scores, dtype=torch.float32)
        # Malformed or unfinished trajectories get reward 0 even if the text happens to contain the answer.
        ok = torch.tensor(batch.non_tensor_batch["trajectory_ok"].tolist(), dtype=torch.bool)
        return {"acc": acc, "reward": acc * ok}, failed
