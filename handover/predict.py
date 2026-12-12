"""Your final code. The organisers run exactly this:   python predict.py DATA_DIR OUT_DIR

It must write  OUT_DIR/credit_submission.csv  and  OUT_DIR/fraud_submission.csv  for the files in DATA_DIR, with no other input than
DATA_DIR and the files in this folder (your saved models). It is run on the main portfolio and on the new portfolio.

This starter has no model. It writes a valid answer in which every score is the same. Replace `credit_scores` and `fraud_scores`
with your own code, and keep the shape: the same command must work on both portfolios, and the new portfolio has no labels, so
train on the main data and save what you need in this folder (for example in models/), then load it here.
Fraud rule: a transaction's score may use only that transaction and earlier ones. Check with: python tools/check_handover.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def read(data: Path, name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(data / f"{name}.csv", **kw)


def credit_scores(data: Path, ids: list) -> pd.Series:
    """One number from 0 to 1 for each account in `ids`: the chance it reaches 90+ days past due in the next six month-ends."""
    return pd.Series(0.03, index=ids)                       # placeholder: replace with your model


def fraud_scores(data: Path, ids: list) -> np.ndarray:
    """One number from 0 to 1 for each transaction in `ids`, in the same order: higher means review first."""
    return np.full(len(ids), 0.5)                           # placeholder: replace with your model


def main(data: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    ids = read(data, "credit_test_accounts").account_id.tolist()
    p = credit_scores(data, ids).reindex(ids)
    pd.DataFrame({"account_id": ids, "p_default": p.fillna(p.mean()).to_numpy().round(6)}).to_csv(out / "credit_submission.csv", index=False)

    tids = read(data, "fraud_test_ids").txn_id.tolist()
    pd.DataFrame({"txn_id": tids, "p_fraud": np.round(fraud_scores(data, tids), 8)}).to_csv(out / "fraud_submission.csv", index=False)
    print("Wrote", out / "credit_submission.csv", "and", out / "fraud_submission.csv")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python predict.py DATA_DIR OUT_DIR")
    main(Path(sys.argv[1]), Path(sys.argv[2]))
