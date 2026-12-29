# %% [markdown]
# # Day 1: CodeAgent-R Zero-Feedback Baseline (`01_baseline.py`)
# Evaluates `Qwen/Qwen2.5-Coder-1.5B-Instruct` (4-bit) on a HumanEval+ subset
# using greedy decoding (`do_sample=False`) and isolated subprocess execution.

# %%
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import yaml
from datasets import load_dataset
from tqdm import tqdm

# Ensure workspace root is importable when executed as a standalone script
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import summarize_baseline_records
from src.execution.sandbox import execute_with_tests
from src.generation.generator import CodeGenerator, set_deterministic_seed


def load_config(config_path: Path) -> Dict[str, Any]:
    """Load YAML experiment configuration."""
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def run_baseline(config_path: Path, model_key: str = "primary", output_filename: str = "baseline_e1.json") -> Path:
    """Execute the zero-feedback baseline experiment and save structured logs."""
    config = load_config(config_path)
    seed = int(config["experiment"]["seed"])
    set_deterministic_seed(seed)

    model_cfg = config["models"][model_key]
    gen_cfg = config["generation"]
    exec_cfg = config["execution"]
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

    records: List[Dict[str, Any]] = []
    for sample in tqdm(dataset, desc=f"Baseline ({model_cfg['name']})"):
        task_id = sample["task_id"]
        prompt = sample["prompt"]
        test_code = sample["test"]
        entry_point = sample["entry_point"]

        messages = generator.build_messages(
            "Write the complete Python function (including any needed imports and the exact "
            f"function signature below). Return only Python code inside a single ```python block:\n\n```python\n{prompt}\n```"
        )
        gen_out = generator.generate(
            messages=messages,
            max_new_tokens=int(gen_cfg["max_new_tokens"]),
            do_sample=bool(gen_cfg["do_sample"]),
            temperature=float(gen_cfg["temperature"]),
        )
        exec_out = execute_with_tests(
            generated_code=gen_out.code,
            test_code=test_code,
            entry_point=entry_point,
            timeout_seconds=float(exec_cfg["timeout_seconds"]),
        )

        records.append(
            {
                "task_id": task_id,
                "entry_point": entry_point,
                "generation": gen_out.to_dict(),
                "execution": exec_out.to_dict(),
            }
        )

    summary = summarize_baseline_records(records)
    output_dir = PROJECT_ROOT / config["experiment"]["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / output_filename

    payload = {
        "metadata": {
            "experiment": config["experiment"]["name"],
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": seed,
            "model": model_cfg,
            "generation": gen_cfg,
            "execution": exec_cfg,
            "dataset": data_cfg,
        },
        "summary": summary,
        "records": records,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved baseline results to {output_path}")
    print("Summary:", json.dumps(summary, indent=2))
    return output_path


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for notebook/script execution."""
    parser = argparse.ArgumentParser(description="Run CodeAgent-R Day 1 baseline.")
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
        "--output",
        default="baseline_e1.json",
        help="Output JSON filename under results/",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_baseline(config_path=args.config, model_key=args.model_key, output_filename=args.output)
