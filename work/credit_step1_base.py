"""
Credit Feature Engineering — Step 1: Labels and base table
===========================================================
Builds the training labels using the official kit function and joins
account + customer static info onto each account-snapshot row.

What is the label?
  For each account at a snapshot month-end, did it reach 90+ days past
  due at any of the next 6 month-ends? (1 = yes/default, 0 = no)
  Accounts already at 90+ DPD at the snapshot are excluded.

Output: work/credit_base.parquet

Run: python3 work/credit_step1_base.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import kit

DATA = kit.data_dir()
WORK = kit.work_dir()

# ── 1. Load tables ────────────────────────────────────────────────────────────
print("Loading tables...")
accounts  = kit.read(DATA, "accounts",        parse_dates=["open_date"])
customers = kit.read(DATA, "customers")
am        = kit.read(DATA, "account_months",  parse_dates=["month_end"])
cm        = kit.read(DATA, "customer_months", parse_dates=["month_end"])

print(f"  accounts:         {len(accounts):,}")
print(f"  customers:        {len(customers):,}")
print(f"  account_months:   {len(am):,}")
print(f"  customer_months:  {len(cm):,}")

# ── 2. Find which snapshots have full 6-month outcome windows ─────────────────
# The kit needs 6 future month-ends to exist after each snapshot.
# Training cutoff: snapshots up to 2025-05-31 (outcomes known by 2025-11-30)
# Validation snapshot: 2025-11-30 (what kit.credit_validation uses)
all_months = sorted(am["month_end"].dt.strftime("%Y-%m-%d").unique())
print(f"\nAll month-ends in data: {all_months[0]} → {all_months[-1]}  ({len(all_months)} months)")

TRAIN_CUTOFF      = kit.CREDIT_VALIDATION_TRAIN_LAST    # "2025-05-31"
VALIDATION_SNAP   = kit.CREDIT_VALIDATION_SNAPSHOT       # "2025-11-30"

# kit.credit_labels matches snapshots against am["month_end"] which are Timestamps
# so we must pass Timestamps, not strings
all_months_ts = sorted(am["month_end"].unique())
train_snapshots = [m for m in all_months_ts if m <= pd.Timestamp(TRAIN_CUTOFF)]
val_snapshot_ts = pd.Timestamp(VALIDATION_SNAP)

print(f"\nTraining snapshots (outcomes fully known): {train_snapshots[0].date()} → {train_snapshots[-1].date()}  ({len(train_snapshots)} snapshots)")
print(f"Validation snapshot: {val_snapshot_ts.date()}")

# ── 3. Build labels for all training snapshots ────────────────────────────────
print("\nBuilding training labels...")
train_labels = kit.credit_labels(
    DATA,
    train_snapshots,
    am=am[["account_id", "month_end", "balance", "dpd"]],
)
print(f"  Training rows:    {len(train_labels):,}")
print(f"  Default rate:     {train_labels['default_6m'].mean():.4%}")
print(f"\n  By snapshot (last 5):")
summary = train_labels.groupby("snapshot")["default_6m"].agg(["size", "sum", "mean"])
summary.columns = ["accounts", "defaults", "default_rate"]
print(summary.tail(5).to_string())

# ── 4. Build labels for the validation snapshot ───────────────────────────────
print("\nBuilding validation labels...")
val_labels = kit.credit_labels(
    DATA,
    [val_snapshot_ts],
    am=am[["account_id", "month_end", "balance", "dpd"]]
)
print(f"  Validation rows:  {len(val_labels):,}")
print(f"  Default rate:     {val_labels['default_6m'].mean():.4%}")

# Combine train + validation into one labelled set
labelled = pd.concat([train_labels, val_labels], ignore_index=True)
print(f"\nTotal labelled rows: {len(labelled):,}")

# ── 5. Join account static info ───────────────────────────────────────────────
# product, open_date, principal_or_limit, annual_rate, tenor_months, installment
labelled = labelled.merge(accounts, on="account_id", how="left")

# Account age in months at snapshot date
labelled["snapshot_dt"] = pd.to_datetime(labelled["snapshot"])
labelled["account_age_months"] = (
    (labelled["snapshot_dt"].dt.year  - labelled["open_date"].dt.year) * 12 +
    (labelled["snapshot_dt"].dt.month - labelled["open_date"].dt.month)
).clip(lower=0)

# Product type as dummy flags (easier for models than raw string)
labelled["is_credit_card"]      = (labelled["product"] == "credit_card").astype(int)
labelled["is_installment_loan"] = (labelled["product"] == "installment_loan").astype(int)
# consumer_loan is the reference category (both flags = 0)

# ── 6. Join customer static info ──────────────────────────────────────────────
labelled = labelled.merge(customers, on="customer_id", how="left")

# Encode categoricals as simple integers
labelled["gender_male"]          = (labelled["gender"] == "M").astype(int)
labelled["nationality_expat"]    = (labelled["nationality"] == "Expat").astype(int)
labelled["employer_govt"]        = (labelled["employer_type"] == "Government").astype(int)
labelled["employer_private"]     = (labelled["employer_type"] == "Private").astype(int)
labelled["employer_retired"]     = (labelled["employer_type"] == "Retired").astype(int)
# Self-employed = reference (all three flags = 0)
labelled["segment_preferred"]    = (labelled["segment"] == "Preferred").astype(int)
labelled["segment_priority"]     = (labelled["segment"] == "Priority").astype(int)
# Mass = reference

# ── 7. Save ───────────────────────────────────────────────────────────────────
out = WORK / "credit_base.parquet"
labelled.to_parquet(out, index=False)
print(f"\nSaved {len(labelled):,} rows → {out}")
print(f"\nColumns ({len(labelled.columns)}):")
for col in labelled.columns:
    print(f"  {col:30s}  {labelled[col].dtype}")
