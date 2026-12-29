"""Sandboxed Python code execution via isolated subprocesses.

Research design notes:
- Uses ``subprocess.run`` instead of ``exec()`` so generated code cannot mutate
  the benchmark runner's memory, globals, or open file handles.
- Enforces a strict timeout (default 5.0s) so infinite loops fail cleanly and
  do not skew latency or throughput measurements.
- Writes user/model code starting at line 1 of ``solution.py`` so traceback
  line numbers match the generated code directly without offset drift.
- In ``execute_with_tests``, imports ``solution.py`` from a separate harness and
  verifies a post-test sentinel file so ``if __name__ == "__main__": unittest.main()``
  or ``sys.exit(0)`` inside generated code cannot bypass unit tests.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional

_TRACEBACK_LINE_RE = re.compile(r'File ".*solution\.py", line (\d+)')
_ERROR_LINE_RE = re.compile(
    r"^([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception|Warning|Interrupt|Exit))(?::\s*(.*))?$"
)


@dataclass(frozen=True)
class ExecutionResult:
    """Structured result from executing generated Python code in a sandbox.

    Attributes:
        passed: True if the process exited with code 0, did not time out, and
            (for test-harness runs) completed all tests through the sentinel.
        exit_code: Process return code (-1 if timed out before exit).
        stdout: Captured standard output (truncated if excessively long).
        stderr: Captured standard error (truncated if excessively long).
        timed_out: True if execution exceeded ``timeout_seconds``.
        latency_ms: Wall-clock runtime of the subprocess in milliseconds.
        error_type: Parsed exception class name (e.g. ``AssertionError``), if any.
        error_message: Parsed exception message, if any.
        line_number: Line number in ``solution.py`` where the error occurred.
    """

    passed: bool
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    latency_ms: float
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    line_number: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the execution result to a JSON-compatible dictionary."""
        return asdict(self)


def _truncate_output(text: str, max_chars: int = 8000) -> str:
    """Bound captured stdout/stderr so runaway print loops stay manageable."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n... [truncated {len(text) - max_chars} chars]"


def _parse_traceback(stderr: str) -> tuple[Optional[str], Optional[str], Optional[int]]:
    """Extract exception type, message, and last solution.py line number."""
    if not stderr.strip():
        return None, None, None

    line_matches = _TRACEBACK_LINE_RE.findall(stderr)
    line_number = int(line_matches[-1]) if line_matches else None

    error_type: Optional[str] = None
    error_message: Optional[str] = None
    for raw_line in reversed(stderr.strip().splitlines()):
        stripped = raw_line.strip()
        match = _ERROR_LINE_RE.match(stripped)
        if match:
            error_type = match.group(1)
            raw_message = match.group(2)
            error_message = raw_message.strip() or None if raw_message is not None else None
            break

    return error_type, error_message, line_number


def _run_subprocess(
    entry_script: Path,
    tmp_dir: str,
    timeout_seconds: float,
    python_executable: Optional[str] = None,
    sentinel_path: Optional[Path] = None,
) -> ExecutionResult:
    """Run ``entry_script`` in an isolated subprocess and parse its result."""
    interpreter = python_executable or sys.executable
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    start_time = time.perf_counter()
    try:
        completed = subprocess.run(
            [interpreter, "-I", str(entry_script)],
            cwd=tmp_dir,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            check=False,
        )
        latency_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
        stdout = _truncate_output(completed.stdout)
        stderr = _truncate_output(completed.stderr)
        sentinel_ok = sentinel_path is None or sentinel_path.exists()
        passed = completed.returncode == 0 and sentinel_ok

        if passed:
            error_type, error_message, line_number = None, None, None
        elif completed.returncode == 0 and not sentinel_ok:
            error_type = "PrematureExitError"
            error_message = "Submitted code exited prematurely before completing unit tests."
            line_number = None
        else:
            error_type, error_message, line_number = _parse_traceback(stderr)

        return ExecutionResult(
            passed=passed,
            exit_code=completed.returncode,
            stdout=stdout,
            stderr=stderr,
            timed_out=False,
            latency_ms=latency_ms,
            error_type=error_type,
            error_message=error_message,
            line_number=line_number,
        )
    except subprocess.TimeoutExpired as exc:
        latency_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
        raw_stdout = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        raw_stderr = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return ExecutionResult(
            passed=False,
            exit_code=-1,
            stdout=_truncate_output(raw_stdout),
            stderr=_truncate_output(raw_stderr),
            timed_out=True,
            latency_ms=latency_ms,
            error_type="TimeoutError",
            error_message=f"Execution exceeded {timeout_seconds:.1f}s timeout.",
            line_number=None,
        )


def execute_code(
    code: str,
    timeout_seconds: float = 5.0,
    python_executable: Optional[str] = None,
) -> ExecutionResult:
    """Execute a Python snippet inside an isolated temporary directory."""
    with tempfile.TemporaryDirectory(prefix="codeagent_r_") as tmp_dir:
        script_path = Path(tmp_dir) / "solution.py"
        script_path.write_text(code, encoding="utf-8")
        return _run_subprocess(
            entry_script=script_path,
            tmp_dir=tmp_dir,
            timeout_seconds=timeout_seconds,
            python_executable=python_executable,
        )


def execute_with_tests(
    generated_code: str,
    test_code: str,
    entry_point: Optional[str] = None,
    timeout_seconds: float = 5.0,
    python_executable: Optional[str] = None,
) -> ExecutionResult:
    """Import ``solution.py`` inside an isolated test harness and verify sentinel.

    Placing ``generated_code`` in ``solution.py`` (imported rather than run as
    ``__main__``) prevents ``if __name__ == '__main__': unittest.main()`` blocks
    in model outputs from exiting with code 0 before benchmark tests run, while
    preserving exact 1-indexed line numbers in tracebacks.
    """
    with tempfile.TemporaryDirectory(prefix="codeagent_r_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        solution_path = tmp_path / "solution.py"
        runner_path = tmp_path / "runner.py"
        sentinel_path = tmp_path / ".tests_passed"

        solution_path.write_text(generated_code.rstrip() + "\n", encoding="utf-8")

        runner_lines = [
            "import sys",
            "from pathlib import Path",
            "sys.path.insert(0, str(Path(__file__).resolve().parent))",
            "import solution",
            "globals().update({k: v for k, v in vars(solution).items() if not k.startswith('__')})",
            "",
            test_code.rstrip(),
        ]
        if entry_point:
            runner_lines.extend(
                [
                    "",
                    f"if {entry_point!r} not in globals():",
                    f"    raise NameError(\"name '{entry_point}' is not defined\")",
                ]
            )
            if f"check({entry_point})" not in test_code:
                runner_lines.append(f"check({entry_point})")

        runner_lines.extend(
            [
                "",
                "Path('.tests_passed').write_text('ok', encoding='utf-8')",
            ]
        )
        runner_path.write_text("\n".join(runner_lines) + "\n", encoding="utf-8")

        return _run_subprocess(
            entry_script=runner_path,
            tmp_dir=tmp_dir,
            timeout_seconds=timeout_seconds,
            python_executable=python_executable,
            sentinel_path=sentinel_path,
        )
