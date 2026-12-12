"""
Credit Feature Engineering — Steps 3+4: Repayment, Utilization, Customer
=========================================================================
Adds payment behaviour and balance/limit features to credit_features.parquet.

Repayment features (from account_months: balance, due, paid):
  pay_ratio_now      — paid / due at snapshot (1.0 = full payment)
  pay_ratio_avg_3m   — average pay_ratio over last 3 months
  pay_ratio_avg_6m   — average pay_ratio over last 6 months
  pay_ratio_min_6m   — worst month (lowest pay_ratio in last 6)
  pay_ratio_trend    — pay_ratio now minus pay_ratio 3 months ago (improving?)
  missed_payments_6m — months where paid == 0 and due > 0 in last 6
  partial_pay_6m     — months where 0 < paid < due in last 6

Utilization features (balance / principal_or_limit, credit cards only):
  util_now           — balance / limit at snapshot
  util_avg_3m        — average utilization last 3 months
  util_max_6m        — peak utilization last 6 months
  util_trend         — util now minus util 3 months ago

Customer monthly features (from customer_months):
  salary_coverage    — monthly_salary / balance (can salary cover balance?)
  cash_ratio_6m      — avg cash_withdrawn / (debit_spend + cash_withdrawn)
  income_stability   — std of salary_credit over last 6 months (volatile = risky)
  spend_growth_3m    — debit_spend now vs 3 months ago

Output: work/credit_features.parquet (adds columns in place)

Run: python3 work/credit_step3_repay_util.py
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
base = pd.read_parquet(WORK / "credit_features.parquet")
am   = kit.read(DATA, "account_months",  parse_dates=["month_end"],
                usecols=["account_id", "month_end", "balance", "due", "paid"])
cm   = kit.read(DATA, "customer_months", parse_dates=["month_end"],
                usecols=["customer_id", "month_end", "salary_credit",
                         "debit_spend", "cash_withdrawn"])

months = sorted(am["month_end"].unique())
print(f"  credit_features:  {len(base):,} rows, {base.shape[1]} cols")
print(f"  account_months:   {len(am):,}")
print(f"  customer_months:  {len(cm):,}")


# ── helper: pivot and extract window features ─────────────────────────────────
def window_features(df, id_col, val_col, snapshots, months):
    """
    For each (id, snapshot), extract values in a 6-month window.
    Returns a dict of {snapshot: array_shape_(n_ids, 6)}.
    """
    wide = (df.pivot(index=id_col, columns="month_end", values=val_col)
              .reindex(columns=months))
    return wide


# ── 2. REPAYMENT FEATURES ─────────────────────────────────────────────────────
print("\nBuilding repayment features...")

# Compute pay_ratio = paid / due (safe: 0 when due==0, treated as fully paid)
am["pay_ratio"] = np.where(am["due"] > 0, am["paid"] / am["due"], 1.0)
am["missed"]    = ((am["due"] > 0) & (am["paid"] == 0)).astype(float)
am["partial"]   = ((am["due"] > 0) & (am["paid"] > 0) & (am["paid"] < am["due"])).astype(float)

pay_wide     = window_features(am, "account_id", "pay_ratio",  None, months)
missed_wide  = window_features(am, "account_id", "missed",     None, months)
partial_wide = window_features(am, "account_id", "partial",    None, months)
bal_wide     = window_features(am, "account_id", "balance",    None, months)

repay_parts = []
for snap in sorted(base["snapshot"].unique()):
    t   = months.index(snap)
    w6  = pay_wide.iloc[:,  max(0, t-5):t+1].values
    w3  = pay_wide.iloc[:,  max(0, t-2):t+1].values
    m6  = missed_wide.iloc[:, max(0, t-5):t+1].values
    p6  = partial_wide.iloc[:, max(0, t-5):t+1].values
    b6  = bal_wide.iloc[:,  max(0, t-5):t+1].values

    snap_accts = base.loc[base["snapshot"] == snap, "account_id"].values
    idx = pay_wide.index.get_indexer(snap_accts)

    a6 = w6[idx];  a3 = w3[idx]
    am6 = m6[idx]; ap6 = p6[idx]; ab6 = b6[idx]

    pay_now        = a6[:, -1]
    pay_avg_3m     = np.nanmean(a3, axis=1)
    pay_avg_6m     = np.nanmean(a6, axis=1)
    pay_min_6m     = np.nanmin(a6, axis=1)
    pay_3m_ago     = a6[:, -4] if a6.shape[1] >= 4 else np.full(len(snap_accts), np.nan)
    pay_trend      = pay_now - np.where(np.isnan(pay_3m_ago), pay_now, pay_3m_ago)
    missed_6m      = np.nansum(am6, axis=1)
    partial_6m     = np.nansum(ap6, axis=1)
    bal_now        = ab6[:, -1]

    repay_parts.append(pd.DataFrame({
        "account_id":       snap_accts,
        "snapshot":         snap,
        "pay_ratio_now":    pay_now,
        "pay_ratio_avg_3m": pay_avg_3m,
        "pay_ratio_avg_6m": pay_avg_6m,
        "pay_ratio_min_6m": pay_min_6m,
        "pay_ratio_trend":  pay_trend,
        "missed_payments_6m": missed_6m,
        "partial_pay_6m":   partial_6m,
        "balance_now":      bal_now,
    }))

repay_df = pd.concat(repay_parts, ignore_index=True)
print(f"  Repayment feature rows: {len(repay_df):,}")


# ── 3. UTILIZATION FEATURES (credit cards only) ────────────────────────────────
print("Building utilization features...")

# Merge limit onto account_months for credit cards
limits = (kit.read(DATA, "accounts",
                   usecols=["account_id", "product", "principal_or_limit"])
          .query("product == 'credit_card'")
          .set_index("account_id")["principal_or_limit"])

bal_cc_wide = bal_wide.loc[bal_wide.index.isin(limits.index)]
lim_vals    = limits.reindex(bal_cc_wide.index).values[:, None]  # column vector

# util = balance / limit for credit card accounts
util_arr = bal_cc_wide.values / np.where(lim_vals > 0, lim_vals, np.nan)

util_wide_df = pd.DataFrame(util_arr, index=bal_cc_wide.index, columns=months)

util_parts = []
for snap in sorted(base["snapshot"].unique()):
    t   = months.index(snap)
    snap_accts = base.loc[base["snapshot"] == snap, "account_id"].values

    # Only credit card accounts get utilization; others get NaN
    cc_accts = [a for a in snap_accts if a in util_wide_df.index]
    if not cc_accts:
        util_parts.append(pd.DataFrame({
            "account_id": snap_accts, "snapshot": snap,
            "util_now": np.nan, "util_avg_3m": np.nan,
            "util_max_6m": np.nan, "util_trend": np.nan,
        }))
        continue

    idx = util_wide_df.index.get_indexer(cc_accts)
    u6  = util_wide_df.iloc[:, max(0, t-5):t+1].values[idx]
    u3  = util_wide_df.iloc[:, max(0, t-2):t+1].values[idx]

    util_now     = u6[:, -1]
    util_avg_3m  = np.nanmean(u3, axis=1)
    util_max_6m  = np.nanmax(u6, axis=1)
    u_3m_ago     = u6[:, -4] if u6.shape[1] >= 4 else np.full(len(cc_accts), np.nan)
    util_trend   = util_now - np.where(np.isnan(u_3m_ago), util_now, u_3m_ago)

    cc_df = pd.DataFrame({
        "account_id": cc_accts, "snapshot": snap,
        "util_now": util_now, "util_avg_3m": util_avg_3m,
        "util_max_6m": util_max_6m, "util_trend": util_trend,
    })

    # Non-CC accounts at this snapshot: fill with NaN
    non_cc = [a for a in snap_accts if a not in util_wide_df.index]
    if non_cc:
        nan_df = pd.DataFrame({
            "account_id": non_cc, "snapshot": snap,
            "util_now": np.nan, "util_avg_3m": np.nan,
            "util_max_6m": np.nan, "util_trend": np.nan,
        })
        cc_df = pd.concat([cc_df, nan_df], ignore_index=True)

    util_parts.append(cc_df)

util_df = pd.concat(util_parts, ignore_index=True)
print(f"  Utilization feature rows: {len(util_df):,}")


# ── 4. CUSTOMER MONTHLY FEATURES ──────────────────────────────────────────────
print("Building customer monthly features...")

cm_sal_wide   = window_features(cm, "customer_id", "salary_credit", None, months)
cm_spend_wide = window_features(cm, "customer_id", "debit_spend",   None, months)
cm_cash_wide  = window_features(cm, "customer_id", "cash_withdrawn",None, months)

# Need customer_id per account
acct_cust = (kit.read(DATA, "accounts", usecols=["account_id", "customer_id"])
             .set_index("account_id")["customer_id"])

cust_parts = []
for snap in sorted(base["snapshot"].unique()):
    t = months.index(snap)
    snap_accts = base.loc[base["snapshot"] == snap, "account_id"].values
    cust_ids   = acct_cust.reindex(snap_accts).values

    # Map customer rows
    sal_idx    = cm_sal_wide.index.get_indexer(cust_ids)
    valid      = sal_idx >= 0

    s6  = cm_sal_wide.iloc[:,   max(0, t-5):t+1].values
    sp6 = cm_spend_wide.iloc[:, max(0, t-5):t+1].values
    c6  = cm_cash_wide.iloc[:,  max(0, t-5):t+1].values

    sal_now      = np.where(valid, s6[np.where(valid, sal_idx, 0), -1], np.nan)
    sal_std_6m   = np.where(valid, np.nanstd(s6[np.where(valid, sal_idx, 0)], axis=1), np.nan)
    spend_now    = np.where(valid, sp6[np.where(valid, sal_idx, 0), -1], np.nan)
    spend_3m_ago = np.where(valid,
                            sp6[np.where(valid, sal_idx, 0), -4]
                            if sp6.shape[1] >= 4
                            else np.full(len(snap_accts), np.nan),
                            np.nan)
    spend_growth = spend_now - np.where(np.isnan(spend_3m_ago), spend_now, spend_3m_ago)

    cash_now     = np.where(valid, c6[np.where(valid, sal_idx, 0), -1], np.nan)
    total_spend  = spend_now + cash_now
    cash_ratio   = np.where(total_spend > 0, cash_now / total_spend, np.nan)

    bal_now_vals = repay_df.loc[
        repay_df["snapshot"] == snap
    ].set_index("account_id").reindex(snap_accts)["balance_now"].values

    salary_coverage = np.where(
        bal_now_vals > 0,
        np.where(valid, sal_now, np.nan) / np.where(bal_now_vals > 0, bal_now_vals, np.nan),
        np.nan
    )

    cust_parts.append(pd.DataFrame({
        "account_id":       snap_accts,
        "snapshot":         snap,
        "salary_credit_now": sal_now,
        "income_stability": sal_std_6m,
        "spend_growth_3m":  spend_growth,
        "cash_ratio":       cash_ratio,
        "salary_coverage":  salary_coverage,
    }))

cust_df = pd.concat(cust_parts, ignore_index=True)
print(f"  Customer feature rows: {len(cust_df):,}")


# ── 5. Merge everything onto base ─────────────────────────────────────────────
print("\nMerging all features onto base table...")
result = (base
          .merge(repay_df, on=["account_id", "snapshot"], how="left")
          .merge(util_df,  on=["account_id", "snapshot"], how="left")
          .merge(cust_df,  on=["account_id", "snapshot"], how="left"))

# ── 6. Sanity check ───────────────────────────────────────────────────────────
print("\nCorrelations with default_6m:")
new_feats = ["pay_ratio_now", "pay_ratio_min_6m", "missed_payments_6m",
             "util_now", "util_trend", "cash_ratio", "salary_coverage"]
for feat in new_feats:
    if feat in result.columns:
        corr = result[feat].corr(result["default_6m"])
        print(f"  {feat:30s}  corr = {corr:+.4f}")

# ── 7. Save ───────────────────────────────────────────────────────────────────
out = WORK / "credit_features.parquet"
result.to_parquet(out, index=False)
print(f"\nSaved {len(result):,} rows, {result.shape[1]} columns → {out}")
print(f"Total features ready for model: {result.shape[1] - 7} "
      f"(excluding id/label/meta columns)")
