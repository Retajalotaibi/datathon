"""Shared helpers for the kit tools and the baseline. Uses only pandas, numpy and the standard library.

Folders (relative to the kit root): data/ (read-only), tools/, baseline/, work/ (yours).
On your own computer the data is the folder gulfbank_ds_data next to the kit folder. Set DS_DATA or DS_WORK to point somewhere else.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import ds_scoring as S  # noqa: E402

# Honest local checks. Train on data that ends before these, so the check looks like the real test.
CREDIT_VALIDATION_SNAPSHOT = "2025-11-30"     # accounts at this month-end; outcomes are the next six month-ends (known)
CREDIT_VALIDATION_TRAIN_LAST = "2025-05-31"   # last snapshot whose six months of outcomes are over before the validation snapshot
FRAUD_VALIDATION_START = "2026-03-01"         # the last three labelled months; train on transactions before this date
WINDOW = 6                                    # month-ends of follow-up for the credit label

COLUMNS = {
    "customers": ["customer_id", "age", "gender", "nationality", "employer_type", "monthly_salary", "segment", "tenure_years"],
    "accounts": ["account_id", "customer_id", "product", "open_date", "principal_or_limit", "annual_rate", "tenor_months", "installment"],
    "account_months": ["account_id", "month_end", "balance", "due", "paid", "spend", "dpd"],
    "customer_months": ["customer_id", "month_end", "salary_credit", "end_balance", "debit_spend", "cash_withdrawn", "debit_count"],
    "merchants": ["merchant_id", "category", "country"],
    "transactions": ["txn_id", "account_id", "ts", "amount_kwd", "merchant_id", "channel", "country", "device_id"],
    "fraud_train_labels": ["txn_id", "is_fraud"],
    "credit_test_accounts": ["account_id"],
    "fraud_test_ids": ["txn_id"],
}


def data_dir(arg: str | None = None) -> Path:
    """Where the data is: --data, then $DS_DATA, then data/ in the kit (the workspace), then the unzipped data download
    (gulfbank_ds_data) next to the kit folder or inside it (your own computer)."""
    if arg or os.environ.get("DS_DATA"):
        return Path(arg or os.environ["DS_DATA"])
    kit_root = HERE.parent
    for p in (kit_root / "data", kit_root.parent / "gulfbank_ds_data", kit_root / "gulfbank_ds_data"):
        if p.is_dir():
            return p
    return kit_root / "data"


def work_dir() -> Path:
    p = Path(os.environ.get("DS_WORK") or HERE.parent / "work")
    p.mkdir(parents=True, exist_ok=True)
    return p


def read(data: Path, name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(Path(data) / f"{name}.csv", **kw)


def credit_labels(data: Path, snapshots, am: pd.DataFrame | None = None) -> pd.DataFrame:
    """Labels built the way the task states: for each snapshot, every account that exists and is not yet 90+ days past due,
    and whether it is 90+ at any of the next six month-ends (a closed account counts as not late).
    Columns: snapshot, account_id, default_6m, exposure_kwd (the balance at the snapshot)."""
    if am is None:
        am = read(data, "account_months", usecols=["account_id", "month_end", "balance", "dpd"])
    months = sorted(am["month_end"].unique())
    dpd = am.pivot(index="account_id", columns="month_end", values="dpd").reindex(columns=months)
    bal = am.pivot(index="account_id", columns="month_end", values="balance").reindex(columns=months)
    parts = []
    for snap in snapshots:
        t = months.index(snap)
        if t + WINDOW > len(months) - 1:
            raise ValueError(f"{snap} has fewer than {WINDOW} month-ends of follow-up: its outcomes are not known yet")
        now = dpd.iloc[:, t].to_numpy()
        alive = np.flatnonzero(~np.isnan(now) & (now < 90))
        ahead = np.nan_to_num(dpd.iloc[alive, t + 1:t + 1 + WINDOW].to_numpy(), nan=0.0)
        parts.append(pd.DataFrame({"snapshot": snap, "account_id": dpd.index.to_numpy()[alive],
                                   "default_6m": (ahead.max(axis=1) >= 90).astype(int),
                                   "exposure_kwd": bal.iloc[alive, t].to_numpy()}))
    return pd.concat(parts, ignore_index=True)


def credit_validation(data: Path) -> S.Truth:
    """The local check for Task 1: the accounts alive at CREDIT_VALIDATION_SNAPSHOT and what they really did next."""
    lab = credit_labels(data, [CREDIT_VALIDATION_SNAPSHOT])
    owner = read(data, "accounts", usecols=["account_id", "customer_id"]).set_index("account_id").customer_id
    n = len(lab)
    return S.Truth(S.CREDIT, lab.account_id.tolist(), owner.reindex(lab.account_id).tolist(), lab.default_6m.tolist(),
                   lab.exposure_kwd.tolist(), ["all"] * n)


def fraud_validation(data: Path) -> S.Truth:
    """The local check for Task 2: the labelled transactions from FRAUD_VALIDATION_START on."""
    tx = read(data, "transactions", usecols=["txn_id", "account_id", "ts", "amount_kwd"])
    lab = read(data, "fraud_train_labels")
    t = tx.merge(lab, on="txn_id")
    t = t[t.ts >= FRAUD_VALIDATION_START]
    n = len(t)
    return S.Truth(S.FRAUD, t.txn_id.tolist(), t.account_id.tolist(), t.is_fraud.astype(int).tolist(),
                   t.amount_kwd.tolist(), ["all"] * n)
