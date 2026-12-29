# CodeAgent-R Empirical Report: Experiment E1/E2 (Pilot, N=50)

**Model:** `Qwen/Qwen2.5-Coder-1.5B-Instruct` (4-bit NF4, `float16`)  
**Dataset:** `evalplus/humanevalplus` (`test` split, first `50` tasks)  
**Decoding:** Greedy (`do_sample=false`, `temperature=0.0`, `seed=42`, `max_new_tokens=512`)  
**Hardware:** Kaggle GPU T4 x2 (`timeout_seconds=5.0`, `max_retries=3`)

---

## 1. Summary Comparison Table

| Condition | Pass Rate (Raw Log) | Audited True Pass Rate | Mean Total Tokens / Task | Mean Tokens (11 Failing Tasks) | Loop Rate (Retries) | Mean Gen Latency / Task |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline (0 retries)** | 78.0% (`39/50`) | 78.0% (`39/50`) | 276.30 | — | N/A | 7.03s |
| **Raw `stderr` Feedback** | 78.0% (`39/50`) | 78.0% (`39/50`) | 728.16 | 2393.27 | 78.79% (`26/33`) | 14.94s |
| **Structured JSON Feedback** | 80.0% (`40/50`)* | 78.0% (`39/50`)* | 692.64 | 2231.82 | 75.00% (`24/32`) | 14.85s |

*\*Audit Note: On `HumanEval/44` Attempt 2 (Structured arm), the model emitted `if __name__ == '__main__': unittest.main()`, which exited with code `0` before the benchmark's `check(change_base)` assertion ran. See Section 4.*

---

## 2. Retry Dynamics & Diminishing Returns

Tracking duplicate-code generation (`is_duplicate_attempt`, exact SHA-256 match to a prior failed attempt on the same task) reveals why greedy self-repair stalls quickly in sub-3B models:

| Retry Step | Raw `stderr` Duplicate Rate | Raw Marginal Gain | Structured JSON Duplicate Rate | Structured Marginal Gain (Raw Log) |
|---|---:|---:|---:|---:|
| `retry_1` | 54.5% (`6/11`) | `+0.0%` | **36.4% (`4/11`)** | `+0.0%` |
| `retry_2` | 81.8% (`9/11`) | `+0.0%` | 90.9% (`10/11`) | `+2.0%` (`HumanEval/44`*) |
| `retry_3` | **100.0% (`11/11`)** | `+0.0%` | **100.0% (`10/10`)** | `+0.0%` |

### Key Empirical Observations
1. **Complete Saturation by Retry 3:** Under greedy decoding (`temperature=0.0`), **100% of `retry_3` attempts** in both arms (`11/11` raw, `10/10` structured) were byte-for-byte duplicates of earlier failed code. Retries beyond 2 turns add pure token/latency overhead with zero exploration.
2. **Token Efficiency Advantage of Structured Feedback:** Structured JSON reduced mean prompt tokens per task from `506.54` (raw) to `476.12` (`-6.0%`), and reduced total tokens on the 11 failing tasks from `2393.27` to `2231.82` (`-6.75%`).
3. **Lower Initial Loop Rate (`retry_1`):** Structured JSON prompted more code diversity on `retry_1` (`36.4%` duplicates vs. `54.5%` for raw), though without `AssertionError` input/output diagnostics the model still converged back onto deterministic failure basins by `retry_2`–`retry_3`.
4. **Failure Mode Bottleneck:** Out of the `11` initial failures, **`8` (`72.7%`) were `AssertionError`**, `2` were `TimeoutError`, and `1` was `IndexError`. Standard `assert candidate(...)` tracebacks reveal no failing test inputs, leaving a 1.5B model with insufficient signal to localize logic bugs. (On `HumanEval/10`, raw feedback even caused a regression from `AssertionError` to `IndexError`.)

---

## 3. Case Study & Sandbox Hardening (`HumanEval/44`)

On `HumanEval/44` (`change_base(0, base)` edge case):
- **Attempt 0:** Failed `check(change_base)` with `AssertionError` (`x=0` returned `""`).
- **Attempt 1 (Structured):** Emitted a `unittest.TestCase` without defining `change_base`, causing `NameError` at line 5.
- **Attempt 2 (Structured):** Defined `change_base` (still returning `""` for `x=0`) *and* appended `if __name__ == '__main__': unittest.main()` with 3 self-written passing tests (`8,3`, `8,2`, `7,2`). Because `solution.py` ran as `__main__`, `unittest.main()` called `sys.exit(0)` before `check(change_base)` executed.

**Fix Applied (`src/execution/sandbox.py`):**
`execute_with_tests` now writes candidate code to `solution.py` and imports it from a separate `runner.py` (`__name__ == "solution"`, not `"__main__"`) while requiring a post-test `.tests_passed` sentinel file. Any premature `sys.exit(0)` or `unittest.main()` call is flagged as `PrematureExitError` instead of a false pass.

---

## 4. Next Experiment Iterations
1. **Re-run E2 on Hardened Sandbox:** Re-verify `02_execution_feedback.py` with the hardened `sandbox.py`.
2. **Decode & Diagnostic Ablations:**
   - Test non-greedy retry sampling (`temperature=0.4` on `retry >= 1` only) to break deterministic greedy loops.
   - Compare `Qwen/Qwen2.5-Coder-3B-Instruct` (`--model-key secondary`) to quantify scale effects (`1.5B` vs. `3B`).
   - Add an equal-compute `Pass@4` sampling baseline (`4` independent samples without feedback) to test whether feedback outperforms blind sampling at matched token budgets.
