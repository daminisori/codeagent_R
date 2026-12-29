# CodeAgent-R

> CodeAgent-R is a research pipeline, not a production app. Its job is to: 1) Prompt a quantized 1.5B model to write code, 2) Run it in a subprocess sandbox, 3) If it fails, parse the stderr into a structured JSON hint (not raw text), and 4) Prompt the model to retry. The ultimate goal is to log the pass rate, token usage, and retry count to prove whether structured feedback is more token-efficient than raw feedback for small models.

## Project Structure

```text
codeagent_R/
├── configs/
│   └── model_config.yaml           # 4-bit model, greedy decoding, seed=42, timeout=5s
├── notebooks/
│   ├── 01_baseline.py              # Day 1 zero-feedback baseline
│   └── 02_execution_feedback.py    # Day 2 raw stderr vs. structured JSON feedback
├── src/
│   ├── generation/generator.py     # 4-bit Qwen2.5-Coder wrapper + token/latency logging
│   ├── execution/sandbox.py        # Isolated subprocess execution (5s timeout)
│   ├── feedback/constructor.py     # Raw stderr & structured JSON hint constructors
│   └── evaluation/metrics.py       # Pass@k, retry curves, marginal gains, loop rate
├── tests/                          # Local unit tests (no GPU required)
├── results/                        # Experiment JSON logs
└── requirements.txt
```

## Quickstart (Kaggle GPU T4 / L4)

Open a Kaggle Notebook with **GPU T4 x2** and **Internet ON**:

```python
!git clone https://github.com/daminisori/codeagent_R.git
%cd codeagent_R
!pip install -q -r requirements.txt

# Day 1: Zero-feedback baseline
!python notebooks/01_baseline.py --model-key primary

# Day 2: Raw stderr vs. structured JSON feedback
!python notebooks/02_execution_feedback.py --model-key primary --mode both
```

## Local Unit Tests

Run all sandbox, feedback, and metric tests locally without a GPU:

```powershell
python -m unittest discover -s tests -v
```

---

## Kaggle CLI Setup (Optional)

If syncing a standalone notebook (`notebook.ipynb`) via the Kaggle CLI (`kaggle`):

### 1. Configure Kaggle Credentials

- **API Access Token (recommended for Kaggle CLI 2.x):**
  1. Go to Kaggle **Settings** → **API** and create an API token (`KGAT_...`).
  2. Save the raw token string (no JSON, no quotes) to `%USERPROFILE%\.kaggle\access_token`, or set `$env:KAGGLE_API_TOKEN = "KGAT_..."`.
- **Legacy API Key (`kaggle.json`):**
  1. Download `kaggle.json` (`{"username": "...", "key": "..."}`) from Kaggle **Settings** → **API**.
  2. Place it at `%USERPROFILE%\.kaggle\kaggle.json`.

### 2. Update Kernel Metadata

Edit [`kernel-metadata.json`](kernel-metadata.json) and replace `YOUR_KAGGLE_USERNAME` in `"id"` with your Kaggle username:

```json
"id": "your-username/codeagent-r-notebook"
```

### 3. Common CLI Commands

If `kaggle` is not on your `PATH`, add `C:\Users\Damini sori\AppData\Local\Python\pythoncore-3.14-64\Scripts` to `PATH` or run `python -m kaggle`:

```powershell
python -m kaggle kernels list --mine
python -m kaggle kernels push -p .
python -m kaggle kernels status your-username/codeagent-r-notebook
python -m kaggle kernels output your-username/codeagent-r-notebook -p ./outputs
```
