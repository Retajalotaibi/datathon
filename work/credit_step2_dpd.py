"""
Credit Feature Engineering — Step 2: DPD history features
==========================================================
For each account at each snapshot date, looks back at its delinquency
history (account_months) and computes features from Days Past Due (DPD).

Point-in-time rule: only uses month-ends <= snapshot date. No future data.

Features built:
  dpd_now          — DPD at the snapshot month itself
  dpd_max_3m       — worst DPD in the 3 months up to and including snapshot
  dpd_max_6m       — worst DPD in the 6 months up to and including snapshot
  dpd_months_late  — how many of the last 6 months had DPD > 0
  dpd_months_30p   — how many of the last 6 months had DPD >= 30
  dpd_months_60p   — how many of the last 6 months had DPD >= 60
  dpd_streak       — consecutive months currently late (ending at snapshot)
  dpd_months_since — months since last DPD > 0 (0 = currently late, 999 = never late)
  dpd_worsening    — 1 if DPD at snapshot > DPD 3 months ago
  history_months   — how many months of history we have

Uses a pivot approach (fast): account_id × month_end matrix, then slice
the right columns for each snapshot window. Same technique as kit.credit_labels.

Output: work/credit_features.parquet

Run: python3 work/credit_step2_dpd.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import kit

DATA = kit.data_dir()
WORK = kit.work_dir()

# ── 1. Load inputs ────────────────────────────────────────────────────────────
print("Loading inputs...")
base = pd.read_parquet(WORK / "credit_base.parquet")
am   = kit.read(DATA, "account_months", parse_dates=["month_end"],
                usecols=["account_id", "month_end", "dpd"])

months = sorted(am["month_end"].unique())
print(f"  credit_base rows:  {len(base):,}")
print(f"  account_months:    {len(am):,}")
print(f"  month-ends:        {months[0].date()} → {months[-1].date()}  ({len(months)} months)")

# ── 2. Pivot to wide: rows = accounts, columns = month-ends ──────────────────
# This is fast because it's a single reshape, not a loop.
print("\nPivoting DPD to wide format...")
dpd_wide = (am.pivot(index="account_id", columns="month_end", values="dpd")
              .reindex(columns=months))
print(f"  Shape: {dpd_wide.shape}")  # (n_accounts, n_months)

# ── 3. For each snapshot, extract the DPD window and compute features ─────────
print("Computing features per snapshot...")

all_parts = []
snapshots = base["snapshot"].unique()

for snap in sorted(snapshots):
    t = months.index(snap)          # position of this snapshot in the months list

    # Slice: up to 6 months ending at t (inclusive)
    w6 = dpd_wide.iloc[:, max(0, t - 5):t + 1]   # shape: (accounts, ≤6)
    w3 = dpd_wide.iloc[:, max(0, t - 2):t + 1]   # shape: (accounts, ≤3)

    arr6 = w6.values   # numpy arrays for speed
    arr3 = w3.values

    # Which accounts exist at this snapshot (have a row in base)
    snap_accounts = base.loc[base["snapshot"] == snap, "account_id"].values
    idx = dpd_wide.index.get_indexer(snap_accounts)   # row positions in pivot

    a6 = arr6[idx]    # shape: (n_snap_accounts, ≤6)
    a3 = arr3[idx]    # shape: (n_snap_accounts, ≤3)

    # dpd_now: last column of the 6-month window (the snapshot month)
    dpd_now = a6[:, -1]

    # dpd_max_3m / dpd_max_6m: ignore NaN (account didn't exist yet)
    dpd_max_3m = np.nanmax(a3, axis=1)
    dpd_max_6m = np.nanmax(a6, axis=1)

    # dpd_months_late: months with DPD > 0 in last 6
    dpd_months_late = np.nansum(a6 > 0,  axis=1).astype(float)
    dpd_months_30p  = np.nansum(a6 >= 30, axis=1).astype(float)
    dpd_months_60p  = np.nansum(a6 >= 60, axis=1).astype(float)

    # history_months: how many months are not NaN
    history_months = np.sum(~np.isnan(a6), axis=1).astype(float)

    # dpd_streak: consecutive months currently late going back from snapshot
    streak = np.zeros(len(snap_accounts), dtype=float)
    for col in range(a6.shape[1] - 1, -1, -1):
        col_dpd = a6[:, col]
        active = (col_dpd > 0) & ~np.isnan(col_dpd)
        # only continue streak for accounts still in the streak
        if col == a6.shape[1] - 1:
            in_streak = active
        else:
            in_streak = in_streak & active
        streak += in_streak.astype(float)

    # dpd_months_since: months since last DPD > 0
    months_since = np.full(len(snap_accounts), 999.0)
    for ago, col in enumerate(range(a6.shape[1] - 1, -1, -1)):
        col_dpd = a6[:, col]
        was_late = (col_dpd > 0) & ~np.isnan(col_dpd)
        # only update for accounts where we haven't found a late month yet
        update = was_late & (months_since == 999.0)
        months_since[update] = ago

    # dpd_worsening: DPD at snapshot > DPD 3 months ago
    if a6.shape[1] >= 4:
        dpd_3m_ago = a6[:, -4]   # 3 months before snapshot (0-indexed from left)
    else:
        dpd_3m_ago = np.full(len(snap_accounts), np.nan)
    dpd_worsening = ((dpd_now > dpd_3m_ago) & ~np.isnan(dpd_3m_ago)).astype(float)

    part = pd.DataFrame({
        "account_id":       snap_accounts,
        "snapshot":         snap,
        "dpd_now":          dpd_now,
        "dpd_max_3m":       dpd_max_3m,
        "dpd_max_6m":       dpd_max_6m,
        "dpd_months_late":  dpd_months_late,
        "dpd_months_30p":   dpd_months_30p,
        "dpd_months_60p":   dpd_months_60p,
        "dpd_streak":       streak,
        "dpd_months_since": months_since,
        "dpd_worsening":    dpd_worsening,
        "history_months":   history_months,
    })
    all_parts.append(part)

features = pd.concat(all_parts, ignore_index=True)
print(f"  Feature rows: {len(features):,}")

# ── 4. Merge features back onto base ─────────────────────────────────────────
print("Merging onto base table...")
result = base.merge(features, on=["account_id", "snapshot"], how="left")

# ── 5. Quick sanity check ─────────────────────────────────────────────────────
print("\nSanity check — correlation with default label:")
for feat in ["dpd_now", "dpd_max_6m", "dpd_months_late", "dpd_streak"]:
    corr = result[feat].corr(result["default_6m"])
    print(f"  {feat:25s}  corr = {corr:.4f}")

# ── 6. Save ───────────────────────────────────────────────────────────────────
out = WORK / "credit_features.parquet"
result.to_parquet(out, index=False)
print(f"\nSaved {len(result):,} rows, {len(result.columns)} columns → {out}")
