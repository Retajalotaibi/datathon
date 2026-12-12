"""Loaders for the dashboard. Everything is cached by Streamlit and read-only.

Two levels of data:
  * committed artifacts (always there): the two submissions, the validation predictions, the saved models, EDA plots;
  * the competition data in data/ (optional, not in git): adds amounts, merchants, products, exposure and the
    honest local check. Every loader that needs it returns None when data/ is missing.
"""
from __future__ import annotations

import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import ds_scoring as S  # noqa: E402
import kit  # noqa: E402

WORK = ROOT / "work"
CREDIT_TEST_SNAPSHOT = "2026-05-31"   # last month in the data; the snapshot credit_step8 scores

# Ordered risk bands for p_default. Edges are probabilities; the last band is open-ended.
CREDIT_BANDS = [(0.0, 0.01, "< 1%"), (0.01, 0.05, "1–5%"), (0.05, 0.20, "5–20%"),
                (0.20, 0.50, "20–50%"), (0.50, 1.0001, "≥ 50%")]


def data_dir() -> Path | None:
    """The competition data folder, or None when it is not on this machine."""
    d = kit.data_dir()
    return d if (d / "accounts.csv").exists() and (d / "transactions.csv").exists() else None


# ── Committed artifacts ──────────────────────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading fraud scores…")
def fraud_scores() -> pd.DataFrame:
    df = pd.read_csv(WORK / "fraud_submission.csv", dtype={"txn_id": str})
    return df.sort_values("p_fraud", ascending=False, kind="stable").reset_index(drop=True)


@st.cache_data(show_spinner="Loading credit scores…")
def credit_scores() -> pd.DataFrame:
    df = pd.read_csv(WORK / "credit_submission.csv", dtype={"account_id": str})
    df["band"] = band_of(df["p_default"])
    return df.sort_values("p_default", ascending=False, kind="stable").reset_index(drop=True)


def band_of(p: pd.Series) -> pd.Categorical:
    edges = [b[0] for b in CREDIT_BANDS] + [CREDIT_BANDS[-1][1]]
    return pd.cut(p, bins=edges, labels=[b[2] for b in CREDIT_BANDS], right=False)


def _load_pickle(path: Path):
    with warnings.catch_warnings():   # the models were saved with older sklearn/xgboost; they still load
        warnings.simplefilter("ignore")
        with open(path, "rb") as fh:
            return pickle.load(fh)


@st.cache_data(show_spinner="Reading the saved models…")
def feature_importance() -> dict[str, pd.Series]:
    """Gain-based importance per model, as a share of the total (sums to 1). Credit models average their 3 seeds."""
    out = {}
    c = _load_pickle(WORK / "credit_model_v8.pkl")
    for seg, models in c["models"].items():
        imp = np.mean([m.feature_importances_ for m in models], axis=0)
        out[f"credit_{seg}"] = pd.Series(imp, index=c["features"]).sort_values(ascending=False)
    f = _load_pickle(WORK / "fraud_model.pkl")
    out["fraud"] = pd.Series(f["model"].feature_importances_, index=f["features"]).sort_values(ascending=False)
    return {k: v / v.sum() for k, v in out.items()}


def eda_plots() -> list[Path]:
    return sorted((WORK / "eda_plots").glob("*.png"))


# ── Competition data (optional) ──────────────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Joining fraud scores to transactions… (first load only)")
def fraud_details() -> pd.DataFrame | None:
    d = data_dir()
    if d is None:
        return None
    scores = fraud_scores()
    tx = pd.read_csv(d / "transactions.csv", dtype={"txn_id": str, "account_id": str, "merchant_id": str},
                     usecols=["txn_id", "account_id", "ts", "amount_kwd", "merchant_id", "channel", "country"])
    tx = tx[tx["txn_id"].isin(scores["txn_id"])]
    merch = pd.read_csv(d / "merchants.csv", dtype={"merchant_id": str}, usecols=["merchant_id", "category"])
    tx = tx.merge(merch, on="merchant_id", how="left")
    tx["ts"] = pd.to_datetime(tx["ts"])
    out = scores.merge(tx, on="txn_id", how="left")
    return out


@st.cache_data(show_spinner="Joining credit scores to accounts… (first load only)")
def credit_details() -> pd.DataFrame | None:
    d = data_dir()
    if d is None:
        return None
    scores = credit_scores()
    acc = pd.read_csv(d / "accounts.csv", dtype={"account_id": str, "customer_id": str},
                      usecols=["account_id", "customer_id", "product", "principal_or_limit"])
    am = pd.read_csv(d / "account_months.csv", dtype={"account_id": str},
                     usecols=["account_id", "month_end", "balance", "dpd"])
    snap = am[am["month_end"] == CREDIT_TEST_SNAPSHOT][["account_id", "balance", "dpd"]]
    out = scores.merge(acc, on="account_id", how="left").merge(snap, on="account_id", how="left")
    out["exposure_kwd"] = out["balance"].clip(lower=0).fillna(0)
    out["expected_loss_kwd"] = out["p_default"] * out["exposure_kwd"]
    return out


# ── Analysis frames: numeric columns for the QQ plots and regressions ────────────────────────────────────────────────
# column -> (label, suggested transform). Transforms: "none", "log10" (needs > 0), "logit" (needs 0 < x < 1).
CREDIT_VARS = {
    "p_default": ("p_default at 2026-05-31 (submission)", "logit"),
    "p_default_val": ("p_default at 2025-11-30 (local-check predictions)", "logit"),
    "balance": ("balance at 2026-05-31 (KWD)", "log10"),
    "principal_or_limit": ("principal or limit (KWD)", "log10"),
    "dpd": ("days past due at 2026-05-31", "none"),
    "expected_loss_kwd": ("expected loss (KWD)", "log10"),
}
FRAUD_VARS = {
    "p_fraud": ("fraud score", "log10"),
    "amount_kwd": ("amount (KWD)", "log10"),
    "hour": ("hour of day", "none"),
}


@st.cache_data(show_spinner="Preparing the analysis data…")
def credit_analysis() -> pd.DataFrame:
    """One row per scored account: the submission score, the local-check score for the same account (when it was
    alive at 2025-11-30) and, with data/, balance, DPD, limit and expected loss."""
    base = credit_details() if data_dir() is not None else None
    base = credit_scores() if base is None else base
    val = pd.read_csv(WORK / "baseline_validation_credit.csv", dtype={"account_id": str})
    out = base.merge(val.rename(columns={"p_default": "p_default_val"}), on="account_id", how="left")
    return out[["account_id"] + [c for c in CREDIT_VARS if c in out.columns]]


@st.cache_data(show_spinner="Preparing the analysis data…")
def fraud_analysis() -> pd.DataFrame:
    d = fraud_details() if data_dir() is not None else None
    if d is None:
        return fraud_scores()[["txn_id", "p_fraud"]]
    d = d.assign(hour=d["ts"].dt.hour)
    return d[["txn_id"] + [c for c in FRAUD_VARS if c in d.columns]]


@st.cache_data(show_spinner="Running the credit local check… (first load only)")
def credit_validation() -> dict | None:
    """Score work/baseline_validation_credit.csv (step 8's predictions for 2025-11-30) against what really happened."""
    d = data_dir()
    path = WORK / "baseline_validation_credit.csv"
    if d is None or not path.exists():
        return None
    truth = kit.credit_validation(d)
    preds = pd.read_csv(path, dtype={"account_id": str}).set_index("account_id")["p_default"]
    metrics = S.score_credit(truth, preds.to_dict())
    frame = pd.DataFrame({"account_id": truth.ids, "default_6m": truth.y, "exposure_kwd": truth.value})
    frame["p_default"] = frame["account_id"].map(preds)
    # 10 equal-count groups by predicted probability: mean prediction vs observed default rate
    frame["decile"] = pd.qcut(frame["p_default"].rank(method="first"), 10, labels=False) + 1
    cal = frame.groupby("decile").agg(accounts=("account_id", "size"), predicted=("p_default", "mean"),
                                      observed=("default_6m", "mean")).reset_index()
    return {"metrics": metrics, "calibration": cal}
