"""
Fraud Feature Engineering — Step 1: Base table
===============================================
Merges transactions + merchant info + fraud labels into one flat table.
Extracts basic time features from the transaction timestamp.

Output: work/fraud_base.parquet

Run: python3 work/fraud_step1_base.py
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

# ── 1. Load raw tables ────────────────────────────────────────────────────────
print("Loading tables...")
tx       = kit.read(DATA, "transactions",      parse_dates=["ts"])
merchants = kit.read(DATA, "merchants")
labels   = kit.read(DATA, "fraud_train_labels")   # txn_id, is_fraud

print(f"  transactions:      {len(tx):,}")
print(f"  merchants:         {len(merchants):,}")
print(f"  labelled txns:     {len(labels):,}  ({labels.is_fraud.mean():.4%} fraud)")

# ── 2. Join merchant category and country onto each transaction ───────────────
# We rename merchant country to avoid clash with transaction country
merchants = merchants.rename(columns={"country": "merchant_country"})
tx = tx.merge(merchants, on="merchant_id", how="left")

# ── 3. Join fraud labels (only labelled transactions get a label; test set gets NaN) ──
tx = tx.merge(labels, on="txn_id", how="left")

print(f"\nAfter joins:")
print(f"  Labelled rows:  {tx['is_fraud'].notna().sum():,}")
print(f"  Test rows:      {tx['is_fraud'].isna().sum():,}")

# ── 4. Extract time features from timestamp ───────────────────────────────────
tx["hour"]       = tx["ts"].dt.hour               # 0–23
tx["dayofweek"]  = tx["ts"].dt.dayofweek          # 0=Monday … 6=Sunday
tx["is_weekend"] = (tx["dayofweek"] >= 5).astype(int)
tx["is_night"]   = tx["hour"].between(0, 6).astype(int)   # midnight to 6am

# ── 5. Sort by account and time — required for velocity features in Step 2 ───
tx = tx.sort_values(["account_id", "ts"]).reset_index(drop=True)

# ── 6. Save ───────────────────────────────────────────────────────────────────
out = WORK / "fraud_base.parquet"
tx.to_parquet(out, index=False)
print(f"\nSaved {len(tx):,} rows → {out}")
print("\nColumns now available:")
for col in tx.columns:
    print(f"  {col:20s}  {tx[col].dtype}")
