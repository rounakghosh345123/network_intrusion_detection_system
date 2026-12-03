# Intrushield — Network Intrusion Detection System

Intrushield is an offline network-flow classification project using CICIDS2017 and CICIDS2018-derived data. It includes a Flask web app and a Streamlit app for CSV uploads. It does not capture packets, monitor a live network, or provide a production IDS.

## Current inference status

**The checked-in model cannot currently be used safely for inference.** Its training data was standardized, but the fitted `StandardScaler` is not present in the repository. Neither app may send raw input directly to this model or invent scaler values. Both apps now require the scaler artifact and validate numeric, finite features before transforming them. Flask reports `503 Service Unavailable`; Streamlit reports the missing artifact and stops before analysis. This is intentional fail-closed behavior, not a working prediction deployment.

To enable inference, retrain the model from the original data, split before fitting preprocessing, fit the scaler on training rows only, and save that fitted scaler as `models/xgboost_attack_model_13class_scaler.joblib`. The model, scaler, feature-order artifact, and class mapping must all come from the same training run. The raw datasets and processed CSVs are not tracked, and the notebooks do not currently provide a complete reproducible training pipeline that emits this bundle.

## Model and evaluation notes

The checked-in artifacts describe a 13-class XGBoost classifier with 77 ordered features. The datasets and processed matrices used for training are not included. The notebooks contain historical outputs reporting 666,515 training rows and a 3,205,990-row held-out set, including 99.8249% accuracy, 94.7028% balanced accuracy, and 86.2216% macro F1.

**These are notebook-reported figures, not independently reproducible or reliable estimates of generalization.** The notebook standardized features before its random row-level train/test split, allowing test-set information into preprocessing; a random row split can also place related flows from the same capture sources on both sides. The scaler needed to check the app's input contract is missing. Do not present these numbers as validated real-world or production performance. Re-evaluation should use a leakage-free, source/day-separated holdout and report per-class metrics.

The original dataset contained additional categories that were excluded from the 13-class model. Its outputs cannot identify categories outside its supported labels. Even a rebuilt model would classify only supported CICFlowMeter-style flow features; it would not replace network monitoring or security controls.

## Repository contents

| Path | Purpose |
|---|---|
| `backend/app.py` | Flask API and static frontend server |
| `backend/inference.py` | Shared feature validation, scaler application, and chunked inference |
| `app/app.py` | Streamlit interface |
| `frontend/` | Flask-served HTML, CSS, and JavaScript |
| `models/` | XGBoost model, ordered feature names, and class mapping; scaler currently missing |
| `*.ipynb` | Exploratory analysis and model-training notebooks |
| `tests/` | Lightweight inference and Flask endpoint tests |

Flask accepts a multipart CSV at `POST /predict` using the `file` field; `/health` and `/model-info` expose readiness and model metadata. CSV rows are parsed and predicted in bounded chunks, and only the first 100 row-level predictions are returned. The 500 MiB request limit remains. Extra columns are ignored; required feature columns are reordered to the model's saved order. Missing, duplicate, nonnumeric, blank, NaN, or infinite feature values are rejected rather than silently coerced.

## Setup

Use Python 3.10 or 3.11 in a virtual environment:

```bash
python -m venv .venv
# Activate the environment for your shell, then:
python -m pip install -r requirements.txt
```

Run the Flask app with `python backend/app.py`, then open <http://127.0.0.1:5000>. Run the Streamlit app with `streamlit run app/app.py`. Both interfaces require the absent scaler artifact before they can analyze uploaded data.

Dependency ranges constrain supported major versions but are not an exact lockfile. The original model's training dependency versions are not recorded, so exact artifact-level reproducibility requires rebuilding and versioning the model bundle and its environment together.

## Tests and CI

Install development dependencies and run the same checks used by GitHub Actions:

```bash
python -m pip install -r requirements-dev.txt
ruff check backend app tests
pytest -q
```

The tests use small in-memory fixtures; they do not download data or train a model. CI runs on Python 3.11 for pushes and pull requests.

## Screenshots

![Intrushield dashboard](screenshots/pic1.png)
![Intrushield analysis](screenshots/pic2.png)

*The screenshots and linked hosted demos may show earlier versions and do not establish that the current checked-in model bundle is ready for inference.*

Network-flow data in the notebooks is attributed to CICIDS2017 and CICIDS2018, created by the Canadian Institute for Cybersecurity at the University of New Brunswick.
