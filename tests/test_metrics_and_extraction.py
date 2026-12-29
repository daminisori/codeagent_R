"""Unit tests for code extraction and evaluation metrics."""

import unittest

from src.evaluation.metrics import compute_pass_at_k, summarize_baseline_records
from src.generation.generator import extract_python_code


class TestMetricsAndExtraction(unittest.TestCase):
    """Validate Pass@k calculations, summary stats, and fence extraction."""

    def test_extract_fenced_python_code(self) -> None:
        raw = "Here is the solution:\n```python\ndef square(x):\n    return x * x\n```\nHope this helps!"
        self.assertEqual(extract_python_code(raw), "def square(x):\n    return x * x\n")

    def test_extract_unfenced_code(self) -> None:
        raw = "def square(x):\n    return x * x"
        self.assertEqual(extract_python_code(raw), "def square(x):\n    return x * x\n")

    def test_compute_pass_at_k(self) -> None:
        self.assertAlmostEqual(compute_pass_at_k(n=10, c=0, k=1), 0.0)
        self.assertAlmostEqual(compute_pass_at_k(n=10, c=10, k=1), 1.0)
        self.assertAlmostEqual(compute_pass_at_k(n=4, c=1, k=2), 0.5)

    def test_summarize_baseline_records(self) -> None:
        records = [
            {
                "task_id": "HumanEval/0",
                "generation": {"total_tokens": 100, "completion_tokens": 40, "latency_ms": 500.0},
                "execution": {"passed": True, "timed_out": False, "error_type": None, "latency_ms": 20.0},
            },
            {
                "task_id": "HumanEval/1",
                "generation": {"total_tokens": 140, "completion_tokens": 60, "latency_ms": 700.0},
                "execution": {
                    "passed": False,
                    "timed_out": True,
                    "error_type": "TimeoutError",
                    "latency_ms": 5000.0,
                },
            },
        ]
        summary = summarize_baseline_records(records)
        self.assertEqual(summary["total_tasks"], 2)
        self.assertEqual(summary["passed_tasks"], 1)
        self.assertAlmostEqual(summary["pass_at_1"], 0.5)
        self.assertEqual(summary["timeout_count"], 1)
        self.assertEqual(summary["error_breakdown"], {"TimeoutError": 1})
        self.assertAlmostEqual(summary["mean_total_tokens"], 120.0)


if __name__ == "__main__":
    unittest.main()
