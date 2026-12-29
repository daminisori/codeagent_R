# %% [markdown]
# # Day 2: Execution Feedback Self-Repair Experiment (`02_execution_feedback.py`)
# Compares `raw` stderr feedback vs. `structured` JSON feedback across up to
# `max_retries` (default 3) repair turns on a fixed HumanEval+ subset.

# %%
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml
from datasets import load_dataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import summarize_feedback_records
from src.execution.sandbox import execute_with_tests
from src.feedback.constructor import FeedbackMode, build_feedback_prompt
from src.generation.generator import CodeGenerator, set_deterministic_seed


def load_config(config_path: Path) -> Dict[str, Any]:
    """Load YAML experiment configuration."""
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _code_digest(code: str) -> str:
    """Compute a normalized SHA-256 digest to detect repeated identical code."""
    return hashlib.sha256(code.strip().encode("utf-8")).hexdigest()


def run_feedback_arm(
    generator: CodeGenerator,
    dataset: Any,
    config: Dict[str, Any],
    mode: FeedbackMode,
    seed: int,
    output_path: Path,
) -> Dict[str, Any]:
    """Run a single feedback arm ('raw' or 'structured') and save JSON logs."""
    set_deterministic_seed(seed)
    gen_cfg = config["generation"]
    exec_cfg = config["execution"]
    max_retries = int(exec_cfg["max_retries"])
    timeout_seconds = float(exec_cfg["timeout_seconds"])

    records: List[Dict[str, Any]] = []
    for sample in tqdm(dataset, desc=f"Feedback [{mode}]"):
        task_id = sample["task_id"]
        prompt = sample["prompt"]
        test_code = sample["test"]
        entry_point = sample["entry_point"]

        initial_user_prompt = (
            "Write the complete Python function (including any needed imports and the exact "
            f"function signature below). Return only Python code inside a single ```python block:\n\n```python\n{prompt}\n```"
        )
        base_messages = generator.build_messages(initial_user_prompt)

        attempts: List[Dict[str, Any]] = []
        seen_digests = set()
        solved_at_attempt: Optional[int] = None

        current_messages = list(base_messages)
        for attempt_idx in range(max_retries + 1):
            gen_out = generator.generate(
                messages=current_messages,
                max_new_tokens=int(gen_cfg["max_new_tokens"]),
                do_sample=bool(gen_cfg["do_sample"]),
                temperature=float(gen_cfg["temperature"]),
            )
            digest = _code_digest(gen_out.code)
            is_duplicate = attempt_idx > 0 and digest in seen_digests
            seen_digests.add(digest)

            exec_out = execute_with_tests(
                generated_code=gen_out.code,
                test_code=test_code,
                entry_point=entry_point,
                timeout_seconds=timeout_seconds,
            )

            attempts.append(
                {
                    "attempt_index": attempt_idx,
                    "is_duplicate_attempt": is_duplicate,
                    "generation": gen_out.to_dict(),
                    "execution": exec_out.to_dict(),
                }
            )

            if exec_out.passed:
                solved_at_attempt = attempt_idx
                break

            if attempt_idx < max_retries:
                feedback_prompt = build_feedback_prompt(
                    code=gen_out.code,
                    result=exec_out,
                    mode=mode,
                )
                # Bounded 1-step repair context: keeps token usage predictable and
                # avoids earlier broken code polluting a small model's context window.
                current_messages = [
                    base_messages[0],
                    base_messages[1],
                    {"role": "assistant", "content": f"```python\n{gen_out.code}```"},
                    {"role": "user", "content": feedback_prompt},
                ]

        records.append(
            {
                "task_id": task_id,
                "entry_point": entry_point,
                "passed": solved_at_attempt is not None,
                "solved_at_attempt": solved_at_attempt,
                "attempts": attempts,
            }
        )

    summary = summarize_feedback_records(records, max_retries=max_retries)
    payload = {
        "metadata": {
            "experiment": f"{config['experiment']['name']}_feedback_{mode}",
            "feedback_mode": mode,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": seed,
            "model": generator.model_name,
            "generation": gen_cfg,
            "execution": exec_cfg,
            "dataset": config["dataset"],
        },
        "summary": summary,
        "records": records,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {mode} feedback results to {output_path}")
    print(f"Summary [{mode}]:", json.dumps(summary, indent=2))
    return summary


def run_experiment(
    config_path: Path,
    model_key: str = "primary",
    modes: Sequence[FeedbackMode] = ("raw", "structured"),
) -> Dict[str, Any]:
    """Load model/dataset once and run the requested feedback arms."""
    config = load_config(config_path)
    seed = int(config["experiment"]["seed"])
    set_deterministic_seed(seed)

    model_cfg = config["models"][model_key]
    data_cfg = config["dataset"]

    dataset = load_dataset(data_cfg["name"], split=data_cfg["split"])
    limit = data_cfg.get("limit")
    if limit is not None:
        dataset = dataset.select(range(min(int(limit), len(dataset))))

    generator = CodeGenerator(
        model_name=model_cfg["name"],
        load_in_4bit=bool(model_cfg["load_in_4bit"]),
        torch_dtype=str(model_cfg["torch_dtype"]),
        device_map=str(model_cfg["device_map"]),
        seed=seed,
    )

    output_dir = PROJECT_ROOT / config["experiment"]["output_dir"]
    summaries: Dict[str, Any] = {}
    for mode in modes:
        summaries[mode] = run_feedback_arm(
            generator=generator,
            dataset=dataset,
            config=config,
            mode=mode,
            seed=seed,
            output_path=output_dir / f"feedback_{mode}.json",
        )

    if "raw" in summaries and "structured" in summaries:
        comparison = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model": model_cfg["name"],
            "raw": summaries["raw"],
            "structured": summaries["structured"],
            "structured_minus_raw_final_pass": round(
                summaries["structured"]["final_pass_rate"] - summaries["raw"]["final_pass_rate"], 4
            ),
        }
        comparison_path = output_dir / "feedback_comparison.json"
        comparison_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
        print(f"Saved comparison to {comparison_path}")

    return summaries


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Day 2 execution feedback experiments."""
    parser = argparse.ArgumentParser(description="Run CodeAgent-R Day 2 feedback loop.")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "model_config.yaml",
        help="Path to model_config.yaml",
    )
    parser.add_argument(
        "--model-key",
        choices=["primary", "secondary"],
        default="primary",
        help="Model entry from configs/model_config.yaml",
    )
    parser.add_argument(
        "--mode",
        choices=["raw", "structured", "both"],
        default="both",
        help="Feedback mode(s) to evaluate.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    selected_modes: Sequence[FeedbackMode] = ("raw", "structured") if args.mode == "both" else (args.mode,)
    run_experiment(config_path=args.config, model_key=args.model_key, modes=selected_modes)
