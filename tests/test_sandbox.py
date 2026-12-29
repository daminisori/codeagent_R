"""Unit tests for the CodeAgent-R subprocess execution sandbox."""

import unittest

from src.execution.sandbox import execute_code, execute_with_tests


class TestSandboxExecution(unittest.TestCase):
    """Verify isolation, error parsing, and timeout enforcement."""

    def test_valid_code_passes(self) -> None:
        result = execute_code("print('hello sandbox')\n")
        self.assertTrue(result.passed)
        self.assertEqual(result.exit_code, 0)
        self.assertEqual(result.stdout.strip(), "hello sandbox")
        self.assertFalse(result.timed_out)
        self.assertIsNone(result.error_type)

    def test_bare_assertion_error_parsed(self) -> None:
        code = "def add(a, b):\n    return a - b\n\nassert add(2, 3) == 5\n"
        result = execute_code(code)
        self.assertFalse(result.passed)
        self.assertEqual(result.error_type, "AssertionError")
        self.assertEqual(result.line_number, 4)

    def test_syntax_error_parsed(self) -> None:
        code = "def broken(:\n    return 1\n"
        result = execute_code(code)
        self.assertFalse(result.passed)
        self.assertEqual(result.error_type, "SyntaxError")
        self.assertEqual(result.line_number, 1)

    def test_runtime_exception_with_message(self) -> None:
        code = "x = 1\ny = x / 0\n"
        result = execute_code(code)
        self.assertFalse(result.passed)
        self.assertEqual(result.error_type, "ZeroDivisionError")
        self.assertEqual(result.error_message, "division by zero")
        self.assertEqual(result.line_number, 2)

    def test_timeout_stops_infinite_loop(self) -> None:
        result = execute_code("while True:\n    pass\n", timeout_seconds=0.5)
        self.assertFalse(result.passed)
        self.assertTrue(result.timed_out)
        self.assertEqual(result.exit_code, -1)
        self.assertEqual(result.error_type, "TimeoutError")
        self.assertGreaterEqual(result.latency_ms, 400.0)

    def test_execute_with_tests_humaneval_style(self) -> None:
        solution = "def has_close_elements(numbers, threshold):\n    for i, a in enumerate(numbers):\n        for j, b in enumerate(numbers):\n            if i != j and abs(a - b) < threshold:\n                return True\n    return False\n"
        tests = "def check(candidate):\n    assert candidate([1.0, 2.0, 3.0], 0.5) is False\n    assert candidate([1.0, 2.8, 3.0], 0.3) is True\n"
        result = execute_with_tests(solution, tests, entry_point="has_close_elements")
        self.assertTrue(result.passed)

    def test_unittest_main_cannot_bypass_benchmark_tests(self) -> None:
        solution = (
            "import unittest\n\n"
            "def change_base(x, base):\n"
            "    return ''\n\n"
            "class T(unittest.TestCase):\n"
            "    def test_ok(self):\n"
            "        self.assertEqual(1, 1)\n\n"
            "if __name__ == '__main__':\n"
            "    unittest.main()\n"
        )
        tests = "def check(candidate):\n    assert candidate(0, 2) == '0'\n"
        result = execute_with_tests(solution, tests, entry_point="change_base")
        self.assertFalse(result.passed)
        self.assertEqual(result.error_type, "AssertionError")

    def test_top_level_sys_exit_cannot_bypass_tests(self) -> None:
        solution = "import sys\nsys.exit(0)\n\ndef f(x):\n    return x\n"
        tests = "def check(candidate):\n    assert candidate(1) == 2\n"
        result = execute_with_tests(solution, tests, entry_point="f")
        self.assertFalse(result.passed)
        self.assertEqual(result.error_type, "PrematureExitError")


if __name__ == "__main__":
    unittest.main()
