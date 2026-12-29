"""Reproducible evaluation metrics for code generation and self-repair.

Research design notes:
- Implements the unbiased Pass@k estimator from Chen et al. (2021) using exact
  integer combinations to avoid floating-point instability.
- Aggregates latency, token usage, timeout rates, and error-type counts so
  failure modes of sub-3B models can be diagnosed systematically.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Dict, Sequence


def compute_pass_at_k(n: int, c: int, k: int) -> float:
    """Compute the unbiased Pass@k estimator for a single problem.

    Args:
        n: Total number of generated samples for the problem.
        c: Number of passing samples among ``n``.
        k: Target ``k`` in Pass@k (requires ``1 <= k <= n``).

    Returns:
        Probability in ``[0.0, 1.0]`` that at least one of ``k`` samples passes.
    """
    if n <= 0:
        raise ValueError("n must be positive.")
    if k <= 0 or k > n:
        raise ValueError(f"k ({k}) must satisfy 1 <= k <= n ({n}).")
    if c < 0 or c > n:
        raise ValueError(f"c ({c}) must satisfy 0 <= c <= n ({n}).")

    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def summarize_baseline_records(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute aggregate benchmark metrics from per-task baseline records.

    Expected fields per record:
        - ``execution.passed`` (bool)
        - ``execution.timed_out`` (bool)
        - ``execution.error_type`` (Optional[str])
        - ``execution.latency_ms`` (float)
        - ``generation.total_tokens`` (int)
        - ``generation.completion_tokens`` (int)
        - ``generation.latency_ms`` (float)
    """
    total_tasks = len(records)
    if total_tasks == 0:
        return {
            "total_tasks": 0,
            "passed_tasks": 0,
            "pass_at_1": 0.0,
            "timeout_count": 0,
            "timeout_rate": 0.0,
            "error_breakdown": {},
            "mean_total_tokens": 0.0,
            "mean_completion_tokens": 0.0,
            "mean_generation_latency_ms": 0.0,
            "mean_execution_latency_ms": 0.0,
        }

    passed_tasks = 0
    timeout_count = 0
    error_counts: Counter[str] = Counter()
    total_tokens_sum = 0
    completion_tokens_sum = 0
    gen_latency_sum = 0.0
    exec_latency_sum = 0.0

    for record in records:
        execution = record["execution"]
        generation = record["generation"]

        if execution["passed"]:
            passed_tasks += 1
        else:
            err = execution.get("error_type") or "UnknownError"
            error_counts[err] += 1

        if execution.get("timed_out"):
            timeout_count += 1

        total_tokens_sum += int(generation["total_tokens"])
        completion_tokens_sum += int(generation["completion_tokens"])
        gen_latency_sum += float(generation["latency_ms"])
        exec_latency_sum += float(execution["latency_ms"])

    return {
        "total_tasks": total_tasks,
        "passed_tasks": passed_tasks,
        "pass_at_1": round(passed_tasks / total_tasks, 4),
        "timeout_count": timeout_count,
        "timeout_rate": round(timeout_count / total_tasks, 4),
        "error_breakdown": dict(error_counts.most_common()),
        "mean_total_tokens": round(total_tokens_sum / total_tasks, 2),
        "mean_completion_tokens": round(completion_tokens_sum / total_tasks, 2),
        "mean_generation_latency_ms": round(gen_latency_sum / total_tasks, 2),
        "mean_execution_latency_ms": round(exec_latency_sum / total_tasks, 2),
    }


def summarize_feedback_records(
    records: Sequence[Dict[str, Any]],
    max_retries: int,
) -> Dict[str, Any]:
    """Compute retry-curve, diminishing-returns, and loop metrics across feedback runs.

    Expected fields per task record:
        - ``passed`` (bool): True if any attempt passed.
        - ``solved_at_attempt`` (Optional[int]): 0-indexed attempt that passed, or None.
        - ``attempts`` (list[dict]): Each attempt dict contains ``generation``,
          ``execution``, and ``is_duplicate_attempt`` (bool for retry attempts).
    """
    total_tasks = len(records)
    if total_tasks == 0:
        return {
            "total_tasks": 0,
            "final_passed_tasks": 0,
            "final_pass_rate": 0.0,
            "cumulative_pass_by_attempt": {},
            "marginal_gain_by_retry": {},
            "total_retry_attempts": 0,
            "duplicate_retry_attempts": 0,
            "loop_rate": 0.0,
            "mean_attempts_used": 0.0,
            "mean_total_tokens_per_task": 0.0,
            "mean_generation_latency_ms_per_task": 0.0,
            "mean_execution_latency_ms_per_task": 0.0,
            "error_breakdown_initial": {},
            "error_breakdown_final": {},
        }

    cumulative_counts = [0] * (max_retries + 1)
    total_retry_attempts = 0
    duplicate_retry_attempts = 0
    total_attempts_used = 0
    total_tokens_sum = 0
    gen_latency_sum = 0.0
    exec_latency_sum = 0.0
    initial_errors: Counter[str] = Counter()
    final_errors: Counter[str] = Counter()

    for record in records:
        attempts = record["attempts"]
        total_attempts_used += len(attempts)

        solved_at = record.get("solved_at_attempt")
        for idx in range(max_retries + 1):
            if solved_at is not None and solved_at <= idx:
                cumulative_counts[idx] += 1

        first_exec = attempts[0]["execution"]
        if not first_exec["passed"]:
            initial_errors[first_exec.get("error_type") or "UnknownError"] += 1

        last_exec = attempts[-1]["execution"]
        if not last_exec["passed"]:
            final_errors[last_exec.get("error_type") or "UnknownError"] += 1

        for attempt_idx, attempt in enumerate(attempts):
            if attempt_idx > 0:
                total_retry_attempts += 1
                if attempt.get("is_duplicate_attempt"):
                    duplicate_retry_attempts += 1

            total_tokens_sum += int(attempt["generation"]["total_tokens"])
            gen_latency_sum += float(attempt["generation"]["latency_ms"])
            exec_latency_sum += float(attempt["execution"]["latency_ms"])

    cumulative_pass = {
        f"attempt_{idx}": round(cumulative_counts[idx] / total_tasks, 4)
        for idx in range(max_retries + 1)
    }
    marginal_gain = {
        f"retry_{idx}": round((cumulative_counts[idx] - cumulative_counts[idx - 1]) / total_tasks, 4)
        for idx in range(1, max_retries + 1)
    }

    final_passed = cumulative_counts[-1]
    return {
        "total_tasks": total_tasks,
        "final_passed_tasks": final_passed,
        "final_pass_rate": round(final_passed / total_tasks, 4),
        "cumulative_pass_by_attempt": cumulative_pass,
        "marginal_gain_by_retry": marginal_gain,
        "total_retry_attempts": total_retry_attempts,
        "duplicate_retry_attempts": duplicate_retry_attempts,
        "loop_rate": (
            round(duplicate_retry_attempts / total_retry_attempts, 4)
            if total_retry_attempts > 0
            else 0.0
        ),
        "mean_attempts_used": round(total_attempts_used / total_tasks, 2),
        "mean_total_tokens_per_task": round(total_tokens_sum / total_tasks, 2),
        "mean_generation_latency_ms_per_task": round(gen_latency_sum / total_tasks, 2),
        "mean_execution_latency_ms_per_task": round(exec_latency_sum / total_tasks, 2),
        "error_breakdown_initial": dict(initial_errors.most_common()),
        "error_breakdown_final": dict(final_errors.most_common()),
    }
