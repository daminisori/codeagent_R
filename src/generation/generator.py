"""4-bit quantized Hugging Face code generator for CodeAgent-R.

Research design notes:
- Uses 4-bit NF4 quantization via ``bitsandbytes`` so 1.5B-3B models fit easily
  within free-tier Kaggle/Colab T4 (16GB) VRAM with room for KV cache.
- Tracks exact prompt tokens, completion tokens, and wall-clock generation
  latency so downstream feedback loops can be compared under a fixed budget.
"""

from __future__ import annotations

import random
import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class GenerationOutput:
    """Output and resource telemetry from a single model generation call."""

    raw_text: str
    code: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float

    def to_dict(self) -> Dict[str, Any]:
        """Serialize generation output to a JSON-compatible dictionary."""
        return asdict(self)


def set_deterministic_seed(seed: int = 42) -> None:
    """Fix Python and PyTorch RNG seeds for reproducible experiments."""
    random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def extract_python_code(raw_text: str) -> str:
    """Extract executable Python code from model output.

    Instruction-tuned models frequently wrap solutions in Markdown code fences.
    Extracting the fenced block prevents trivial SyntaxError failures that
    would otherwise confound execution-feedback comparisons.
    """
    stripped = raw_text.strip()
    matches = _CODE_FENCE_RE.findall(stripped)
    if matches:
        return matches[0].strip() + "\n"

    # Handle unclosed opening fence if generation hit max_new_tokens
    if stripped.startswith("```"):
        lines = stripped.splitlines()[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip() + "\n"

    return stripped + ("\n" if stripped else "")


class CodeGenerator:
    """Wrapper around 4-bit quantized Qwen2.5-Coder-Instruct models."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        load_in_4bit: bool = True,
        torch_dtype: str = "float16",
        device_map: str = "auto",
        seed: int = 42,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        set_deterministic_seed(seed)
        self.model_name = model_name
        dtype = getattr(torch, torch_dtype)

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        model_kwargs: Dict[str, Any] = {
            "device_map": device_map,
            "torch_dtype": dtype,
        }
        if load_in_4bit:
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_use_double_quant=True,
            )

        self.model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
        self.model.eval()

    def build_messages(self, prompt: str, system_prompt: Optional[str] = None) -> List[Dict[str, str]]:
        """Format a coding prompt into chat messages."""
        sys_msg = system_prompt or (
            "You are an expert Python programmer. Complete the given function "
            "accurately. Return only valid Python code inside a single ```python code block."
        )
        return [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": prompt},
        ]

    def generate(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 512,
        do_sample: bool = False,
        temperature: float = 0.0,
    ) -> GenerationOutput:
        """Run model inference and return code plus token/latency metrics."""
        import torch

        formatted = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(formatted, return_tensors="pt").to(self.model.device)
        prompt_tokens = int(inputs["input_ids"].shape[1])

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if do_sample and temperature > 0.0:
            gen_kwargs["temperature"] = temperature

        start_time = time.perf_counter()
        with torch.no_grad():
            output_ids = self.model.generate(**inputs, **gen_kwargs)
        latency_ms = round((time.perf_counter() - start_time) * 1000.0, 3)

        new_token_ids = output_ids[0][prompt_tokens:]
        completion_tokens = int(new_token_ids.shape[0])
        raw_text = self.tokenizer.decode(new_token_ids, skip_special_tokens=True)

        return GenerationOutput(
            raw_text=raw_text,
            code=extract_python_code(raw_text),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=latency_ms,
        )
