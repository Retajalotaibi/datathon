"""Our final code. The organisers run exactly this:   python predict.py DATA_DIR OUT_DIR

Writes OUT_DIR/credit_submission.csv and OUT_DIR/fraud_submission.csv. The same code runs on the main and the new portfolio.
Nothing is trained here: it loads the saved models in work/ (credit_model_v8.pkl, fraud_model.pkl) and runs
work/new_portfolio_predict.py, which rebuilds the features from DATA_DIR with the step scripts copied into work/.
work/fraud_features.parquet holds only the ORIGINAL labelled transactions (ids, keys, is_fraud) for the fraud rates.
  Credit: step-8 features -> saved current/late XGBoost models.
  Fraud:  step 1-2 features + merchant/category/country/device fraud rates from the ORIGINAL labels only
          -> saved XGBoost model, plus the contactless tap-burst rule (work/fraud_rules.py).
Every fraud score uses only its own transaction and earlier ones; no rescaling across the file.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "work" / "new_portfolio_predict.py"

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python predict.py DATA_DIR OUT_DIR")
    data, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    sys.argv = [str(SCRIPT), str(data), str(out)]
    runpy.run_path(str(SCRIPT), run_name="__main__")
