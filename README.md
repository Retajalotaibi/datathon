# datathon — Gulf Bank DS kit

Task 1: credit early warning (6-month 90+ DPD per account). Task 2: fraud triage.

## Setup
1. Put the competition files in `data/` (not in git — get them from the organisers / a teammate).
2. `pip install pandas numpy pyarrow scikit-learn xgboost lightgbm`

## Credit pipeline (run in order from the repo root)
```
python3 work/credit_step1_base.py
python3 work/credit_step2_dpd.py
python3 work/credit_step3_repay_util.py
python3 work/credit_step4b_crossaccount.py   # writes work/credit_cross_account.parquet (needed by step 5+)
python3 work/credit_step8_model.py           # current best: writes work/credit_submission.csv
```
Local check (train ≤ 2025-05-31, validate 2025-11-30): step 7 = 0.6243, **step 8 = 0.6399**.

## Fraud pipeline
```
python3 work/fraud_step1_base.py
python3 work/fraud_step2_features.py
python3 work/fraud_step3_model.py            # writes work/fraud_submission.csv
```

## Before uploading
```
python3 tools/validate_submission.py --task credit work/credit_submission.csv
python3 tools/validate_submission.py --task fraud  work/fraud_submission.csv
```

## Dashboard (optional demo)
```
pip install streamlit plotly
streamlit run dashboard/app.py
```
Tabs: overview, fraud review queue (alert-budget slider, CSV export), credit risk bands, model drivers (feature
importance), analysis (normal QQ plots and least-squares regression with log10/logit transforms), validation (credit
local check + calibration) and the EDA plots. The score histograms carry a KDE overlay. It runs on the committed scores and models
alone; with `data/` present it adds amounts, merchants, products, exposure and recomputes the credit local check.
Link to a tab with `?tab=Credit+risk`.

## Still to do
- `handover/predict.py` is a placeholder: wire in the credit (v8) and fraud models.
- Fraud model improvement.
