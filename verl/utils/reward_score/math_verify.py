# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import multiprocessing
import warnings

try:
    from math_verify.errors import TimeoutException
    from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig, parse
    from math_verify.grader import verify
    _GOLD_EXTRACTION = (LatexExtractionConfig(),)
    _PRED_EXTRACTION = (ExprExtractionConfig(), LatexExtractionConfig())
    _MATH_VERIFY_AVAILABLE = True
except ImportError:
    print("To use Math-Verify, please install it first by running `pip install math-verify`.")
    _MATH_VERIFY_AVAILABLE = False

_PARSE_TIMEOUT = 5  # seconds per compute_score call


def _compute_score_impl(model_output: str, ground_truth: str, result_queue):
    """Run in a subprocess to safely use signal-based timeout or no timeout."""
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
    try:
        ground_truth_boxed = "\\boxed{" + ground_truth + "}"
        extracted_golds = parse(ground_truth_boxed, _GOLD_EXTRACTION, parsing_timeout=None)
        extracted_preds = parse(model_output, _PRED_EXTRACTION, parsing_timeout=None)

        if len(extracted_golds) == 0 or len(extracted_preds) == 0:
            result_queue.put(0.0)
            return

        score = 1.0 if any(verify(extracted_golds, pred, timeout_seconds=None) for pred in extracted_preds) else 0.0
        result_queue.put(score)
    except Exception:
        result_queue.put(0.0)


def compute_score(model_output: str, ground_truth: str, timeout_score: float = 0) -> float:
    result_queue = multiprocessing.Queue()
    proc = multiprocessing.Process(
        target=_compute_score_impl,
        args=(model_output, ground_truth, result_queue),
    )
    proc.start()
    proc.join(timeout=_PARSE_TIMEOUT)

    if proc.is_alive():
        proc.kill()
        proc.join()
        return timeout_score

    if not result_queue.empty():
        return result_queue.get()
    return 0.0
