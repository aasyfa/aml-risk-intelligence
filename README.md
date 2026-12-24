# Multi-Cloud AML Risk Intelligence Engine — Streamlit

One project root: `1_Multi_Cloud_AML_Risk_Engine_Streamlit`.
One Streamlit application and fitted-model runtime; two prepared-data modes.

## Data Profiles

- **Full Local:** `data/processed/aml_transactions.parquet` and
  `data/processed/aml_account_risk_features.parquet`. The supplied full reference
  contains 5,078,345 transactions and 515,088 accounts.
- **Cloud Sample:** same filenames in `data/cloud_sample/`, plus the cloud
  validation report, preparation report and `cloud_sample_audit.json`.
  The supplied approved sample contains 996,203 transactions and 369,805
  accounts (54.72 MiB for the pair). Account features are rebuilt from the
  sample; histories and scores may differ from the full local mode.
- Both profiles retain all 25 prepared transaction fields and the same models.
  The sample audit documents categorical coverage, distribution drift and integrity;
  model metrics and feature importance are historical fitted-model evidence.
  The public demo is not an independent model evaluation.

## Install and Run (Windows PowerShell)

```powershell
py -3.12 -m venv multi_cloud_aml_env
$PY = Join-Path $PWD 'multi_cloud_aml_env\Scripts\python.exe'
& $PY -m pip install --upgrade pip
& $PY -m pip install -r requirements.txt
& $PY -m pip check
```

If the original prepared pair is missing, install `kagglehub` and run
`scripts/data/prepare_aml_data.py`, then
`scripts/validation/validate_prepared_aml_data.py`. Confirm validation passed.
Do not rebuild fitted models just to change the data profile.

```powershell
$env:AML_DATA_MODE = 'full'
& $PY -m streamlit run apps/streamlit_app/aml_risk_app.py --server.address 127.0.0.1
# Stop with Ctrl+C. Start again with the sample:
$env:AML_DATA_MODE = 'cloud'
& $PY -m streamlit run apps/streamlit_app/aml_risk_app.py --server.address 127.0.0.1 --server.port 8502
```

Unset `AML_DATA_MODE` or use `auto` to select the complete local pair when present,
otherwise the approved cloud pair. An incomplete full pair in auto mode or
missing files in explicit mode cause a visible configuration error. There is
no silent fallback between modes. Restart the server when changing modes or data.

## Build a New Sample (Optional)

The update ZIP supplies the validated sample. To regenerate from your full
prepared pair, back up and move the old `data/cloud_sample` away first.
Then run:

```powershell
& $PY scripts/data/prepare_cloud_sample.py --target 950000 --seed 42
Get-Content data/cloud_sample/cloud_sample_audit.json
```

The target is approximate because coverage rows are added. A failed audit is
written to `data/cloud_sample_failed_audit.json`; failed files are not promoted.
The app verifies the approved sample file hashes at startup. The raw and full
data remain local; never commit them. Do not manually replace a single sample file.

## App Navigation

Overview; Executive Risk Analytics; Transaction Pattern Analysis; Account and
Network Analysis; AML Investigation Center; Transaction Risk and Anomaly;
Account Risk Scoring; Model Explainability; Model Performance and Governance;
Streamlit Community Cloud Architecture.

## Models and Optional Services

The app reads three fitted Joblib models and registry in `models/`. It loads
historical evaluation and explanation evidence from `outputs/`. Train offline
only after intentionally changing model design; do not train during cloud startup.
For optional Gemini guidance, put GEMINI_API_KEY in private
`.streamlit/secrets.toml` locally or the Streamlit deployment Secrets interface.
Never commit secrets. For optional local FastAPI, run
`python -m uvicorn apps.api.main:app --host 127.0.0.1 --port 8000` in a second
terminal and set AML_API_URL to http://127.0.0.1:8000 before launching Streamlit.

## Community Cloud

Publish the reviewed shared source and the five approved cloud sample files only.
The updated `.gitignore` excludes raw/full data, environments and secrets.
Use explicit Git staging and `python scripts/data/verify_cloud_git.py` before
commit/push. Inspect the entire staged list and history; do not reuse history
that contains full data or secrets. If existing Git history is uncertain, back
up metadata separately and create a fresh repository before publishing.
See DATA_LICENSE_NOTICE.md and verify dataset redistribution terms before publishing.

At https://share.streamlit.io/ choose the repository/branch and
`apps/streamlit_app/aml_risk_app.py`. Select Python 3.12 and set
`AML_DATA_MODE = "cloud"` in Advanced settings → Secrets. Add a private Gemini
key only if wanted. No separate FastAPI, Docker or raw data preparation is
required for the Streamlit demo. Check logs and all 10 pages after deployment.

## Testing

```powershell
& $PY scripts/runtime/smoke_test_runtime.py
& $PY -m pytest -q
```

Source data: IBM synthetic AML data, Kaggle HI-Small_Trans.csv. This application
is a portfolio learning demonstration, not a production AML decision system.
