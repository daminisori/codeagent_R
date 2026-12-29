# Kaggle Notebook Setup

Local workspace configured for developing and syncing a Python Kaggle notebook (`notebook.ipynb`) with the Kaggle CLI (`kaggle`).

## 1. Configure Kaggle Credentials

The installed Kaggle CLI (`2.2.6`) supports two credential methods:

- **API Access Token (recommended for Kaggle CLI 2.x):**
  1. Go to Kaggle **Settings** → **API** and create an API token (`KGAT_...`).
  2. Save the raw token string (no JSON, no quotes) to `%USERPROFILE%\.kaggle\access_token`, or set `$env:KAGGLE_API_TOKEN = "KGAT_..."`.
- **Legacy API Key (`kaggle.json`):**
  1. Download `kaggle.json` (`{"username": "...", "key": "..."}`) from Kaggle **Settings** → **API**.
  2. Place it at `%USERPROFILE%\.kaggle\kaggle.json`.

## 2. Update Kernel Metadata

Edit [`kernel-metadata.json`](kernel-metadata.json) and replace `YOUR_KAGGLE_USERNAME` in `"id"` with your Kaggle username:

```json
"id": "your-username/codeagent-r-notebook"
```

Optional settings in `kernel-metadata.json`:
- `"enable_gpu": "true"` (or pass `--accelerator NvidiaTeslaT4` to `kaggle kernels push`)
- `"dataset_sources": ["owner/dataset-slug"]`
- `"competition_sources": ["competition-slug"]`

## 3. Common Commands

If `kaggle` is not on your `PATH`, use `python -m kaggle` (or add `C:\Users\Damini sori\AppData\Local\Python\pythoncore-3.14-64\Scripts` to `PATH`):

```powershell
# Verify authentication
python -m kaggle kernels list --mine

# Push & run notebook on Kaggle
python -m kaggle kernels push -p .

# Quick save without running cells
python -m kaggle kernels push -p . --no-run

# Check run status
python -m kaggle kernels status your-username/codeagent-r-notebook

# Download notebook outputs
python -m kaggle kernels output your-username/codeagent-r-notebook -p ./outputs
```
