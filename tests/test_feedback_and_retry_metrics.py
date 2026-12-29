"""Unit tests for Day 2 feedback constructors and retry-curve metrics."""

import json
import unittest

from src.evaluation.metrics import summarize_feedback_records
from src.execution.sandbox import execute_code
from src.feedback.constructor import build_feedback_prompt, build_structured_feedback


class TestFeedbackConstructor(unittest.TestCase):
    """Verify raw and structured feedback prompts against real sandbox outputs."""

    def test_structured_feedback_extracts_failing_line_and_hint(self) -> None:
        code = "def div(a, b):\n    return a / b\n\ndiv(1, 0)\n"
        result = execute_code(code)
        structured = build_structured_feedback(code, result)

        self.assertEqual(structured["status"], "failed")
        self.assertEqual(structured["error_type"], "ZeroDivisionError")
        self.assertEqual(structured["line_number"], 2)
        self.assertEqual(structured["failing_line"], "return a / b")
        self.assertEqual(structured["error_message"], "division by zero")
        self.assertIn("zero", structured["concise_hint"].lower())

    def test_structured_prompt_contains_valid_json(self) -> None:
        code = "def add(a, b):\n    return a - b\n\nassert add(2, 3) == 5\n"
        result = execute_code(code)
        prompt = build_feedback_prompt(code, result, mode="structured")

        json_block = prompt.split("```json\n", 1)[1].split("\n```", 1)[0]
        parsed = json.loads(json_block)
        self.assertEqual(parsed["error_type"], "AssertionError")
        self.assertEqual(parsed["line_number"], 4)
        self.assertEqual(parsed["failing_line"], "assert add(2, 3) == 5")

    def test_raw_prompt_handles_timeout_without_stderr(self) -> None:
        code = "while True:\n    pass\n"
        result = execute_code(code, timeout_seconds=0.3)
        prompt = build_feedback_prompt(code, result, mode="raw")
        self.assertIn("timeout", prompt.lower())

    def test_feedback_raises_on_passing_result(self) -> None:
        code = "x = 1 + 1\n"
        result = execute_code(code)
        with self.assertRaises(ValueError):
            build_feedback_prompt(code, result, mode="structured")


class TestFeedbackMetrics(unittest.TestCase):
    """Verify retry curves, diminishing-return deltas, and loop-rate calculation."""

    def test_summarize_feedback_records(self) -> None:
        records = [
            {
                "task_id": "HumanEval/0",
                "passed": True,
                "solved_at_attempt": 0,
                "attempts": [
                    {
                        "attempt_index": 0,
                        "is_duplicate_attempt": False,
                        "generation": {"total_tokens": 100, "latency_ms": 400.0},
                        "execution": {"passed": True, "error_type": None, "latency_ms": 20.0},
                    }
                ],
            },
            {
                "task_id": "HumanEval/1",
                "passed": True,
                "solved_at_attempt": 1,
                "attempts": [
                    {
                        "attempt_index": 0,
                        "is_duplicate_attempt": False,
                        "generation": {"total_tokens": 100, "latency_ms": 400.0},
                        "execution": {"passed": False, "error_type": "AssertionError", "latency_ms": 20.0},
                    },
                    {
                        "attempt_index": 1,
                        "is_duplicate_attempt": False,
                        "generation": {"total_tokens": 120, "latency_ms": 450.0},
                        "execution": {"passed": True, "error_type": None, "latency_ms": 20.0},
                    },
                ],
            },
            {
                "task_id": "HumanEval/2",
                "passed": False,
                "solved_at_attempt": None,
                "attempts": [
                    {
                        "attempt_index": 0,
                        "is_duplicate_attempt": False,
                        "generation": {"total_tokens": 100, "latency_ms": 400.0},
                        "execution": {"passed": False, "error_type": "SyntaxError", "latency_ms": 15.0},
                    },
                    {
                        "attempt_index": 1,
                        "is_duplicate_attempt": True,
                        "generation": {"total_tokens": 100, "latency_ms": 400.0},
                        "execution": {"passed": False, "error_type": "SyntaxError", "latency_ms": 15.0},
                    },
                    {
                        "attempt_index": 2,
                        "is_duplicate_attempt": False,
                        "generation": {"total_tokens": 110, "latency_ms": 420.0},
                        "execution": {"passed": False, "error_type": "TypeError", "latency_ms": 15.0},
                    },
                ],
            },
        ]

        summary = summarize_feedback_records(records, max_retries=2)
        self.assertEqual(summary["total_tasks"], 3)
        self.assertEqual(summary["final_passed_tasks"], 2)
        self.assertAlmostEqual(summary["final_pass_rate"], 0.6667, places=4)
        self.assertEqual(
            summary["cumulative_pass_by_attempt"],
            {"attempt_0": 0.3333, "attempt_1": 0.6667, "attempt_2": 0.6667},
        )
        self.assertEqual(
            summary["marginal_gain_by_retry"],
            {"retry_1": 0.3333, "retry_2": 0.0},
        )
        self.assertEqual(summary["total_retry_attempts"], 3)
        self.assertEqual(summary["duplicate_retry_attempts"], 1)
        self.assertAlmostEqual(summary["loop_rate"], 0.3333, places=4)
        self.assertEqual(summary["error_breakdown_initial"], {"AssertionError": 1, "SyntaxError": 1})
        self.assertEqual(summary["error_breakdown_final"], {"TypeError": 1})


if __name__ == "__main__":
    unittest.main()
