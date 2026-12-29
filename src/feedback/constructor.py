"""Feedback constructors converting sandbox ExecutionResult into repair prompts.

Research design notes:
- Isolates the independent variable between the two experimental arms:
  1. ``raw``: passes raw subprocess ``stderr`` (bounded only by ``max_chars``)
     to mirror standard compiler/interpreter output.
  2. ``structured``: distills ``ExecutionResult`` into a deterministic JSON object
     containing ``error_type``, ``line_number``, the exact ``failing_line``,
     ``error_message``, and a rule-based ``concise_hint``.
- Hints are strictly deterministic and rule-based so no hidden test cases or
  external model calls leak into the repair signal.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Literal, Optional

from src.execution.sandbox import ExecutionResult

FeedbackMode = Literal["raw", "structured"]

_ERROR_HINTS: Dict[str, str] = {
    "TimeoutError": (
        "Execution exceeded the time limit. Check for infinite loops, missing "
        "recursion base cases, or inefficient nested loops."
    ),
    "SyntaxError": "Fix invalid Python syntax near the indicated line.",
    "IndentationError": "Fix inconsistent indentation or unexpected block spacing.",
    "TabError": "Use consistent spaces (4 spaces per indent) instead of mixing tabs and spaces.",
    "NameError": "An identifier is undefined or misspelled; check variable names, parameters, and imports.",
    "UnboundLocalError": "A local variable is referenced before assignment; initialize it on all branches.",
    "TypeError": "Check argument counts, None values, or incompatible operand/return types.",
    "ValueError": "Validate input ranges, unpacking shapes, or type conversions before use.",
    "IndexError": "Guard against empty sequences and out-of-bounds indices.",
    "KeyError": "Check that dictionary keys exist (e.g., use .get() or membership checks) before lookup.",
    "ZeroDivisionError": "Handle zero or empty-length denominators before dividing.",
    "AttributeError": "Verify the object's type and method/attribute name before accessing it.",
    "RecursionError": "Ensure recursive calls strictly progress toward a base case, or switch to iteration.",
    "AssertionError": (
        "The implementation ran without crashing but failed a unit test assertion. "
        "Recheck edge cases, boundary conditions, and return values."
    ),
}

_DEFAULT_HINT = "Inspect the error_type and failing_line, then fix the underlying logic bug."


def _get_failing_line(code: str, line_number: Optional[int]) -> Optional[str]:
    """Return the 1-indexed source line from ``code`` if in range."""
    if line_number is None or line_number < 1:
        return None
    lines = code.splitlines()
    if line_number > len(lines):
        return None
    return lines[line_number - 1].strip() or None


def _truncate_stderr(stderr: str, max_chars: int = 2000) -> str:
    """Keep the tail of raw stderr so the final exception line is preserved."""
    cleaned = stderr.strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return "... [truncated]\n" + cleaned[-max_chars:]


def build_structured_feedback(code: str, result: ExecutionResult) -> Dict[str, Any]:
    """Distill an ExecutionResult into a compact JSON-serializable dictionary."""
    error_type = result.error_type or ("TimeoutError" if result.timed_out else "UnknownError")
    hint = _ERROR_HINTS.get(error_type, _DEFAULT_HINT)

    payload: Dict[str, Any] = {
        "status": "passed" if result.passed else "failed",
        "error_type": error_type,
        "line_number": result.line_number,
        "failing_line": _get_failing_line(code, result.line_number),
        "error_message": result.error_message,
        "concise_hint": hint,
    }
    return payload


def build_feedback_prompt(
    code: str,
    result: ExecutionResult,
    mode: FeedbackMode,
    max_raw_chars: int = 2000,
) -> str:
    """Build the repair instruction sent to the model after a failed execution.

    Args:
        code: The model's previous Python code attempt.
        result: Sandbox execution outcome for ``code``.
        mode: ``"raw"`` for raw stderr or ``"structured"`` for distilled JSON.
        max_raw_chars: Maximum characters retained from raw stderr.

    Returns:
        Formatted user prompt instructing the model to output a corrected solution.
    """
    if result.passed:
        raise ValueError("Cannot build failure feedback for a passing ExecutionResult.")

    if mode == "raw":
        raw_error = _truncate_stderr(result.stderr, max_chars=max_raw_chars)
        if not raw_error:
            raw_error = result.error_message or f"Process exited with code {result.exit_code}."
        return (
            "Your previous Python solution failed execution with the following raw error output:\n\n"
            f"```\n{raw_error}\n```\n\n"
            "Fix the bug and return the complete corrected Python function inside a single ```python code block."
        )

    if mode == "structured":
        structured = build_structured_feedback(code, result)
        structured_json = json.dumps(structured, indent=2)
        return (
            "Your previous Python solution failed execution. Use this structured error report to fix it:\n\n"
            f"```json\n{structured_json}\n```\n\n"
            "Fix the bug and return the complete corrected Python function inside a single ```python code block."
        )

    raise ValueError(f"Unsupported feedback mode: {mode!r}. Expected 'raw' or 'structured'.")
