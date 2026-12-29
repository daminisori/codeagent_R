# Research Proposal: CodeAgent-R

**Title:** CodeAgent-R: Evaluating Execution Feedback Formats and Self-Repair Limits in Sub-3B Open Coding Models  
**Author:** Damini Sori (B.Tech CSE, IIIT Naya Raipur)  
**Target Alignment:** Allen Institute for AI (Ai2) — Open Models & Agent Evaluation (OLMo / AppWorld / IFBench)

---

## 1. Problem Statement & Motivation

Small open coding models (1.5B–3B parameters, 4-bit quantized) can run on consumer or free-tier GPUs (T4/L4), making them ideal for local coding assistants. However, when their first attempt fails, standard agent loops feed raw Python `stderr` tracebacks back to the model. Under strict token and latency budgets, raw stack traces waste context and may cause small models to stall or loop.

**Core Research Question:**  
*Under a fixed inference budget, does a structured, distilled execution feedback loop yield higher code correctness and token efficiency than raw `stderr` output for sub-3B open coding models, and at what retry count do diminishing returns and looping dominate?*

## 2. Hypotheses

1. **H1 (Token Efficiency):** Distilling `stderr` into a compact JSON schema (`error_type`, `line_number`, `failing_line`, `error_message`, `concise_hint`) reduces token consumption per task compared to raw stack traces.
2. **H2 (Diminishing Returns & Looping):** Marginal repair gains plateau after 1–2 retries, with exact-duplicate output looping (`loop_rate`) approaching saturation by retry 3 under greedy decoding.
3. **H3 (Error-Type Asymmetry):** Small models recover more easily from localized runtime/syntax errors (`NameError`, `SyntaxError`, `IndexError`) than from silent `AssertionError` failures that lack failing input-output counterexamples.

## 3. Experimental Methodology

- **Models:** `Qwen/Qwen2.5-Coder-1.5B-Instruct` (primary) and `Qwen/Qwen2.5-Coder-3B-Instruct` (secondary), loaded in 4-bit NF4 (`float16`, `seed=42`).
- **Benchmark:** `evalplus/humanevalplus` (`test` split, 50-task rapid iteration subset followed by full 164-task evaluation).
- **Sandboxed Execution (`src/execution/sandbox.py`):** Isolated `subprocess.run(..., timeout=5.0)` inside a temporary directory; candidate code is placed in `solution.py` (preserving exact 1-indexed line numbers) and imported by an external `runner.py` guarded by a post-test sentinel file (`.tests_passed`) to prevent `unittest.main()` or `sys.exit(0)` bypasses.
- **Experimental Arms:**
  1. **Zero-Feedback Baseline:** Single greedy attempt (`do_sample=false`, `temperature=0.0`).
  2. **Raw `stderr` Feedback:** Up to `3` repair retries using truncated raw `stderr`.
  3. **Structured JSON Feedback:** Up to `3` repair retries using deterministic JSON hints (zero external LLM calls, zero hidden test leakage).
  4. **Planned Equal-Compute Sampling Control:** `4` independent non-greedy samples (`Pass@4`) without feedback to benchmark repair against compute-matched sampling.
- **Tracked Metrics:** `Pass@1`, cumulative pass rate by attempt (`0..3`), marginal gain per retry (`retry_1..3`), SHA-256 duplicate `loop_rate`, prompt/completion/total tokens, generation/execution latency, and initial-to-final error transitions.

## 4. Pilot Empirical Findings (E1/E2, N=50, 1.5B Greedy)

Our initial Kaggle T4 x2 run (`results/baseline_e1.json`, `results/feedback_raw.json`, `results/feedback_structured.json`) produced three concrete empirical findings:
1. **Greedy Self-Repair Wall:** Starting from `78.0%` (`39/50`) baseline Pass@1, raw feedback achieved `0/11` repairs (`78.0%` final) and structured feedback achieved `0/11` true repairs once a `unittest.main()` early-exit artifact on `HumanEval/44` was audited (`78.0%` audited, `80.0%` raw log).
2. **Loop Saturation:** Exact-duplicate retries reached **100% by `retry_3`** in both arms (`11/11` raw, `10/10` structured), while structured feedback reduced `retry_1` looping (`36.4%` vs. `54.5%` raw).
3. **Token Savings:** Structured JSON reduced total tokens per task by **4.9%** overall (`692.64` vs. `728.16`) and **6.75%** on the 11 failing tasks (`2231.82` vs. `2393.27`).

## 5. Next Milestones

1. Re-run E2 on the hardened sentinel sandbox (`src/execution/sandbox.py`).
2. Test temperature-annealed retries (`temperature=0.4` for `retry >= 1`) vs. equal-compute `Pass@4` sampling to measure whether breaking greedy determinism unlocks structured feedback gains.
3. Scale evaluation to `Qwen/Qwen2.5-Coder-3B-Instruct` and all `164` HumanEval+ tasks.
