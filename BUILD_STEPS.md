# GraduPredict – Build Steps

## Step 1 – Project Setup
- Create folder structure: `data/`, `models/`, `ml/`, `api/`, `app/`, `db/`
- Create virtual env, `requirements.txt` (pandas, numpy, scikit-learn, openpyxl, fastapi, uvicorn, streamlit, bcrypt)
- `git init`, push to GitHub

## Step 2 – Dataset
- Get / generate placement CSV with all required fields + `placement_status`
- Save to `data/placement.csv`

## Step 3 – Data Cleaning (`ml/preprocess.py`)
- Inspect shape, types, nulls
- Drop duplicates, fix/remove invalid values (out-of-range %)
- Fill missing values (median / mode)
- Encode categorical (degree type, work exp, training)
- Standardise numerical features

## Step 4 – Model Training (`ml/train.py`)
- Train/test split (80/20, stratified)
- Train Logistic Regression (primary)
- Train Decision Tree (`max_depth=3–4`)
- Evaluate: accuracy, precision, recall, F1, confusion matrix

## Step 5 – Research Analysis
- LR metrics at thresholds 0.30 → 0.70 (step 0.05) + predicted-positive rate
- LR vs DT disagreement count & rate on test set

## Step 6 – Save Artifacts
- Save models, scaler/encoders, feature order, threshold → `models/`
- Save metrics + threshold table → `models/metrics.json`

## Step 7 – Prediction Module (`ml/predict.py`)
- Load artifacts, apply same preprocessing
- Return: LR prob, DT prob, both labels (Likely placed / At risk), disagreement flag
- Risk: Low ≥ 70%, Medium 45–69%, High < 45%

## Step 8 – Database (`db/database.py`)
- SQLite tables: `users` (email, hashed password, role), `predictions` (name, degree, prob, outcome, risk, user_id, mode, date)

## Step 9 – Backend API (FastAPI, `api/`)
- `/register`, `/login` (bcrypt hashing)
- `/predict` (single), `/predict/batch` (Excel)
- `/history` (filtered by user/role), `/metrics`

## Step 10 – Input Validation
- Required fields + valid ranges (Pydantic)
- Excel: check required columns, ≥ 3 rows, report invalid rows clearly

## Step 11 – Streamlit UI (`app/`)
- Login / Register page
- **Student:** form → predict → latest result + history
- **Teacher:** single form, Excel upload → results table → download
- Role check on every page

## Step 12 – Dashboards
- **Student:** latest result, history table
- **Teacher:** totals, outcome summary, recent records, outcome chart, model accuracy, filters, CSV export
- **Research:** threshold table/chart, disagreement count/rate, comparison outcomes

## Step 13 – Model Info Page
- Algorithms, dataset description, metrics, threshold range
- Disagreement = human-review signal
- Disclaimer: advisory only, not for hiring decisions

## Step 14 – Testing
- Test preprocessing, prediction, validation, auth, batch upload
- Test role access (student sees only own records)

## Step 15 – Deployment
- Push to GitHub
- Deploy on Streamlit Community Cloud
- Write `README.md` (setup, usage, screenshots)
