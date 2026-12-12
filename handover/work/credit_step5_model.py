"""
Credit Model — Step 5 (v2): XGBoost + extra features + fix test accounts
=========================================================================
Improvements over v1:
  1. XGBoost (stronger than HistGBM)
  2. Extra trend features: DPD slope, balance growth, payment slope
  3. Fix test accounts — build features at the 2026-05-31 test snapshot
     so all 23,079 test accounts get real predictions, not a mean fallback

Run: python3 work/credit_step5_model.py

Outputs:
  work/credit_model.pkl              — trained XGBoost + calibrator
  work/baseline_validation_credit.csv
  work/credit_submission.csv
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb
import xgboost as xgb

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import kit
import ds_scoring as S

DATA = kit.data_dir()
WORK = kit.work_dir()

VALIDATION_SNAP = pd.Timestamp(kit.CREDIT_VALIDATION_SNAPSHOT)   # 2025-11-30
TRAIN_CUTOFF    = pd.Timestamp(kit.CREDIT_VALIDATION_TRAIN_LAST)  # 2025-05-31
TEST_SNAP       = pd.Timestamp("2026-05-31")                       # final test snapshot

# ── 1. Load raw tables ────────────────────────────────────────────────────────
print("Loading tables...")
accounts  = kit.read(DATA, "accounts",        parse_dates=["open_date"])
customers = kit.read(DATA, "customers")
am        = kit.read(DATA, "account_months",  parse_dates=["month_end"])
cm        = kit.read(DATA, "customer_months", parse_dates=["month_end"])

months    = sorted(am["month_end"].unique())
acct_cust = accounts.set_index("account_id")["customer_id"]

# cross-account features (built by credit_step4b_crossaccount.py)
cross = pd.read_parquet(WORK / "credit_cross_account.parquet")
cross["snapshot"] = pd.to_datetime(cross["snapshot"])

# pre-compute: for each (customer_id, snapshot) how many accounts opened in prior 12 months
# credit-seeking signal: opening many accounts = financial stress
_acct_cust_df = accounts[["account_id", "customer_id", "open_date"]].copy()
_acct_cust_df["open_month"] = (_acct_cust_df["open_date"]
                                .dt.to_period("M").dt.to_timestamp("M"))
_new_accts_parts = []
for snap in sorted(pd.to_datetime(am["month_end"].unique())):
    cutoff12 = snap - pd.DateOffset(months=12)
    opened = _acct_cust_df[
        (_acct_cust_df["open_month"] > cutoff12) &
        (_acct_cust_df["open_month"] <= snap)
    ].groupby("customer_id").size().rename("n_new_accounts_12m")
    opened = opened.reset_index()
    opened["snapshot"] = snap
    _new_accts_parts.append(opened)
new_accts_df = pd.concat(_new_accts_parts, ignore_index=True)
new_accts_df["snapshot"] = pd.to_datetime(new_accts_df["snapshot"])

print(f"  accounts: {len(accounts):,}  customers: {len(customers):,}")
print(f"  month-ends: {months[0].date()} → {months[-1].date()} ({len(months)})")

# Pre-compute rolling 6-month average of cust_pct_late per (account_id, snapshot)
# This captures persistent customer stress vs one bad month
_cross_sorted = cross.sort_values(["account_id", "snapshot"])
_cross_sorted["cust_pct_late_avg6m"] = (
    _cross_sorted.groupby("account_id")["cust_pct_late"]
    .transform(lambda s: s.rolling(6, min_periods=1).mean())
)
_cross_sorted["cust_n_late_avg6m"] = (
    _cross_sorted.groupby("account_id")["cust_n_late"]
    .transform(lambda s: s.rolling(6, min_periods=1).mean())
)
cross = _cross_sorted
CROSS_COLS = ["cust_n_accounts", "cust_n_late", "cust_max_dpd_other",
              "cust_total_balance", "cust_dti", "cust_pct_late",
              "cust_pct_late_avg6m", "cust_n_late_avg6m"]

# ── 2. Pivot tables (fast window lookups) ────────────────────────────────────
print("Pivoting history tables...")

def pivot(df, id_col, val_col):
    return df.pivot(index=id_col, columns="month_end", values=val_col).reindex(columns=months)

dpd_wide  = pivot(am, "account_id", "dpd")
bal_wide  = pivot(am, "account_id", "balance")
due_wide  = pivot(am, "account_id", "due")
paid_wide = pivot(am, "account_id", "paid")
sal_wide  = pivot(cm, "customer_id", "salary_credit")
spend_wide= pivot(cm, "customer_id", "debit_spend")
cash_wide = pivot(cm, "customer_id", "cash_withdrawn")

# credit card limits for utilization
cc_limits = (accounts.query("product == 'credit_card'")
             .set_index("account_id")["principal_or_limit"])

# ── 3. Feature builder: works for ANY set of (account_id, snapshot) pairs ────
def build_features(account_ids, snapshot):
    """Build the full feature matrix for a list of accounts at one snapshot."""
    t   = months.index(snapshot)
    n   = len(account_ids)

    # row indices in pivot tables
    am_idx  = dpd_wide.index.get_indexer(account_ids)
    cust_ids = acct_cust.reindex(account_ids).values
    cm_idx  = sal_wide.index.get_indexer(cust_ids)

    # window slices (6 months back including snapshot)
    def w(wide, idx, back=6):
        arr = wide.iloc[:, max(0, t - back + 1):t + 1].values
        result = np.full((n, back), np.nan)
        valid = idx >= 0
        sub = arr[np.where(valid, idx, 0)]
        result[valid, -sub.shape[1]:] = sub[valid]
        return result

    d6 = w(dpd_wide,   am_idx, 6)   # DPD last 6 months
    d3 = w(dpd_wide,   am_idx, 3)
    b6 = w(bal_wide,   am_idx, 6)
    p6 = w(paid_wide,  am_idx, 6)
    u6 = w(due_wide,   am_idx, 6)
    s6 = w(sal_wide,   cm_idx, 6)
    sp6= w(spend_wide, cm_idx, 6)
    c6 = w(cash_wide,  cm_idx, 6)

    # ── DPD features ──────────────────────────────────────────────────────────
    dpd_now       = d6[:, -1]
    dpd_max_3m    = np.nanmax(d3, axis=1)
    dpd_max_6m    = np.nanmax(d6, axis=1)
    dpd_late_6m   = np.nansum(d6 > 0,   axis=1).astype(float)
    dpd_30p_6m    = np.nansum(d6 >= 30, axis=1).astype(float)
    dpd_60p_6m    = np.nansum(d6 >= 60, axis=1).astype(float)
    history_months= np.sum(~np.isnan(d6), axis=1).astype(float)

    # streak: consecutive months currently late
    streak = np.zeros(n)
    in_str = np.ones(n, bool)
    for col in range(5, -1, -1):
        active = (~np.isnan(d6[:, col])) & (d6[:, col] > 0)
        in_str &= active
        streak += in_str.astype(float)
        if col < 5:
            in_str &= active

    # months since last late
    since = np.full(n, 999.0)
    for ago in range(6):
        col = 5 - ago
        late = (~np.isnan(d6[:, col])) & (d6[:, col] > 0)
        update = late & (since == 999.0)
        since[update] = ago

    # DPD trend: OLS slope over last 6 months (positive = worsening)
    xs = np.arange(6, dtype=float)
    xs -= xs.mean()
    denom = (xs ** 2).sum()
    dpd_slope = np.where(
        history_months >= 3,
        np.nansum((d6 - np.nanmean(d6, axis=1, keepdims=True)) * xs, axis=1) / denom,
        np.nan
    )

    # ── Repayment features ────────────────────────────────────────────────────
    pay_ratio = np.where(u6 > 0, p6 / u6, 1.0)   # paid/due; 1 when nothing due
    pay_now     = pay_ratio[:, -1]
    pay_avg_6m  = np.nanmean(pay_ratio, axis=1)
    pay_min_6m  = np.nanmin(pay_ratio,  axis=1)
    missed_6m   = np.nansum((u6 > 0) & (p6 == 0), axis=1).astype(float)
    # Payment slope: improving (positive) or worsening (negative)?
    pay_slope = np.nansum((pay_ratio - np.nanmean(pay_ratio, axis=1, keepdims=True)) * xs,
                          axis=1) / denom

    # ── Balance / utilization features ───────────────────────────────────────
    bal_now   = b6[:, -1]
    bal_6m_ago= b6[:, 0]
    bal_growth = np.where(
        (bal_6m_ago > 0) & ~np.isnan(bal_6m_ago),
        bal_now / bal_6m_ago,
        np.nan
    )

    # Utilization for credit cards
    lim_vals = cc_limits.reindex(account_ids).values
    is_cc    = ~np.isnan(lim_vals)
    lim_safe = np.where(is_cc & (lim_vals > 0), lim_vals, np.nan)
    util_now = np.where(is_cc, bal_now / lim_safe, np.nan)
    util_6m  = np.where(is_cc[:, None], b6 / np.where(lim_safe[:, None] > 0, lim_safe[:, None], np.nan), np.nan)
    util_avg_6m = np.where(is_cc, np.nanmean(util_6m, axis=1), np.nan)
    util_max_6m = np.where(is_cc, np.nanmax(np.where(np.isnan(util_6m), -np.inf, util_6m), axis=1), np.nan)
    util_max_6m = np.where(util_max_6m == -np.inf, np.nan, util_max_6m)

    # ── Customer monthly features ─────────────────────────────────────────────
    sal_now    = s6[:, -1]
    sal_std_6m = np.nanstd(s6, axis=1)
    sal_slope  = np.nansum((s6 - np.nanmean(s6, axis=1, keepdims=True)) * xs,
                           axis=1) / denom   # positive = salary rising
    spend_now  = sp6[:, -1]
    cash_now   = c6[:, -1]
    total_sp   = spend_now + cash_now
    cash_ratio = np.where(total_sp > 0, cash_now / total_sp, np.nan)
    sal_cover  = np.where(bal_now > 0, sal_now / bal_now, np.nan)

    # min pay ratio in last 3 months (catches recent payment cliff)
    pay_min_3m = np.nanmin(pay_ratio[:, -3:], axis=1)

    # ── Account static features ───────────────────────────────────────────────
    acct_df    = accounts.set_index("account_id").reindex(account_ids)
    cust_df    = customers.set_index("customer_id").reindex(cust_ids)
    age_months = ((snapshot.year  - acct_df["open_date"].dt.year) * 12 +
                  (snapshot.month - acct_df["open_date"].dt.month)).clip(lower=0).values

    # cross-account features — join from pre-built table
    cross_snap = cross[cross["snapshot"] == snapshot].set_index("account_id")
    cross_vals = cross_snap.reindex(account_ids)[CROSS_COLS].values

    # new accounts opened in last 12 months per customer
    new_snap = new_accts_df[new_accts_df["snapshot"] == snapshot].set_index("customer_id")
    n_new_accts = new_snap.reindex(cust_ids)["n_new_accounts_12m"].fillna(0).values

    feat = pd.DataFrame({
        "account_id":        account_ids,
        # DPD
        "dpd_now":           dpd_now,
        "dpd_max_3m":        dpd_max_3m,
        "dpd_max_6m":        dpd_max_6m,
        "dpd_late_6m":       dpd_late_6m,
        "dpd_30p_6m":        dpd_30p_6m,
        "dpd_60p_6m":        dpd_60p_6m,
        "dpd_streak":        streak,
        "dpd_since":         since,
        "dpd_slope":         dpd_slope,
        "history_months":    history_months,
        # Repayment
        "pay_now":           pay_now,
        "pay_avg_6m":        pay_avg_6m,
        "pay_min_6m":        pay_min_6m,
        "missed_6m":         missed_6m,
        "pay_slope":         pay_slope,
        # Balance
        "bal_now":           bal_now,
        "bal_growth_6m":     bal_growth,
        # Utilization
        "util_now":          util_now,
        "util_avg_6m":       util_avg_6m,
        "util_max_6m":       util_max_6m,
        # Customer
        "sal_now":           sal_now,
        "sal_std_6m":        sal_std_6m,
        "sal_slope":         sal_slope,
        "cash_ratio":        cash_ratio,
        "sal_cover":         sal_cover,
        "pay_min_3m":        pay_min_3m,
        "n_new_accounts_12m":n_new_accts,
        # Account static
        "account_age_months":age_months,
        "principal_or_limit":acct_df["principal_or_limit"].values,
        "annual_rate":       acct_df["annual_rate"].values,
        "is_credit_card":    (acct_df["product"] == "credit_card").astype(int).values,
        "is_install_loan":   (acct_df["product"] == "installment_loan").astype(int).values,
        # Customer static
        "age":               cust_df["age"].values,
        "monthly_salary":    cust_df["monthly_salary"].values,
        "tenure_years":      cust_df["tenure_years"].values,
        "gender_male":       (cust_df["gender"] == "M").astype(int).values,
        "nationality_expat": (cust_df["nationality"] == "Expat").astype(int).values,
        "employer_govt":     (cust_df["employer_type"] == "Government").astype(int).values,
        "employer_private":  (cust_df["employer_type"] == "Private").astype(int).values,
        "employer_retired":  (cust_df["employer_type"] == "Retired").astype(int).values,
        "seg_preferred":     (cust_df["segment"] == "Preferred").astype(int).values,
        "seg_priority":      (cust_df["segment"] == "Priority").astype(int).values,
        # cross-account
        "cust_n_accounts":    cross_vals[:, 0],
        "cust_n_late":        cross_vals[:, 1],
        "cust_max_dpd_other": cross_vals[:, 2],
        "cust_total_balance": cross_vals[:, 3],
        "cust_dti":           cross_vals[:, 4],
        "cust_pct_late":      cross_vals[:, 5],
        "cust_pct_late_avg6m":cross_vals[:, 6],
        "cust_n_late_avg6m":  cross_vals[:, 7],
    })
    return feat

FEATURE_COLS = [c for c in build_features(["dummy"], months[0]).columns if c != "account_id"]

# ── 4. Build labels + features for training snapshots ────────────────────────
print("\nBuilding training labels...")
all_months_ts = months
train_snaps   = [m for m in all_months_ts if m <= TRAIN_CUTOFF]
val_snaps     = [VALIDATION_SNAP]

labels = kit.credit_labels(DATA, train_snaps + val_snaps,
                           am=am[["account_id", "month_end", "balance", "dpd"]])
labels["snapshot"] = pd.to_datetime(labels["snapshot"])

print(f"  Labelled rows: {len(labels):,}  default rate: {labels['default_6m'].mean():.4%}")

print("Building features for all labelled snapshots...")
feat_parts = []
for snap in sorted(labels["snapshot"].unique()):
    accts = labels.loc[labels["snapshot"] == snap, "account_id"].values
    f = build_features(accts, snap)
    f["snapshot"] = snap
    feat_parts.append(f)

feats = pd.concat(feat_parts, ignore_index=True)
df = labels.merge(feats, on=["account_id", "snapshot"], how="left")

train = df[df["snapshot"] <= TRAIN_CUTOFF]
val   = df[df["snapshot"] == VALIDATION_SNAP]

X_train = train[FEATURE_COLS].astype(float).values
y_train = train["default_6m"].values
X_val   = val[FEATURE_COLS].astype(float).values
y_val   = val["default_6m"].values

print(f"\nTrain: {len(train):,} rows | Val: {len(val):,} rows")

# ── 5. Train XGBoost ──────────────────────────────────────────────────────────
neg_pos = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
SPW = min(neg_pos, 10.0)
print(f"\nTraining XGBoost (imbalance {neg_pos:.1f}:1, spw={SPW:.1f})...")

model = xgb.XGBClassifier(
    n_estimators          = 1500,
    max_depth             = 6,
    learning_rate         = 0.02,
    subsample             = 0.8,
    colsample_bytree      = 0.8,
    min_child_weight      = 20,
    scale_pos_weight      = SPW,
    reg_alpha             = 0.1,
    reg_lambda            = 1.0,
    max_delta_step        = 1,     # helps imbalanced classes
    eval_metric           = "logloss",
    early_stopping_rounds = 50,
    random_state          = 42,
    n_jobs                = -1,
    verbosity             = 0,
)
model.fit(X_train, y_train,
          eval_set=[(X_val, y_val)],
          verbose=200)

raw_val = model.predict_proba(X_val)[:, 1]

# ── 6. Calibrate ──────────────────────────────────────────────────────────────
print("\nCalibrating...")
cal = LogisticRegression(C=1.0)
cal.fit(raw_val.reshape(-1, 1), y_val)
cal_val = cal.predict_proba(raw_val.reshape(-1, 1))[:, 1]

# ── 7. Official score ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("OFFICIAL LOCAL VALIDATION SCORE")
print("=" * 60)
truth  = kit.credit_validation(DATA)
r_raw  = S.score_credit(truth, dict(zip(val["account_id"], raw_val)))
r_cal  = S.score_credit(truth, dict(zip(val["account_id"], cal_val)))

print(f"\n  {'Metric':<20}  {'Uncalibrated':>14}  {'Calibrated':>12}")
print(f"  {'-'*20}  {'-'*14}  {'-'*12}")
for k in ["score", "ap_skill", "ap", "lce"]:
    print(f"  {k:<20}  {r_raw[k]:>14.4f}  {r_cal[k]:>12.4f}")

USE_CAL = r_cal["score"] >= r_raw["score"]
best    = r_cal["score"] if USE_CAL else r_raw["score"]
print(f"\n  → Best score: {best:.4f}  (target: > 0.6500)")

# Top features
imps = pd.Series(model.feature_importances_ / model.feature_importances_.sum(),
                 index=FEATURE_COLS)
print("\nTop 10 features:")
for f, v in imps.nlargest(10).items():
    print(f"  {f:30s}  {v:.4f}")

# ── 8. Retrain on train+val combined for final submission ─────────────────────
# Val has the most recent snapshot — including it gives the model fresher
# patterns before predicting on the even-later test snapshot.
print("\nRetraining on train+val combined for final submission...")
X_all = np.vstack([X_train, X_val])
y_all = np.concatenate([y_train, y_val])

best_n = model.best_iteration + 1
final_model = xgb.XGBClassifier(
    n_estimators     = best_n,
    max_depth        = 6,
    learning_rate    = 0.02,
    subsample        = 0.8,
    colsample_bytree = 0.8,
    min_child_weight = 20,
    scale_pos_weight = SPW,
    reg_alpha        = 0.1,
    reg_lambda       = 1.0,
    max_delta_step   = 1,
    random_state     = 42,
    n_jobs           = -1,
    verbosity        = 0,
)
final_model.fit(X_all, y_all)

raw_val_final = final_model.predict_proba(X_val)[:, 1]
cal_final = LogisticRegression(C=1.0)
cal_final.fit(raw_val_final.reshape(-1, 1), y_val)

# ── 9. Build test features ────────────────────────────────────────────────────
print(f"\nBuilding test features at {TEST_SNAP.date()}...")
test_ids = S.read_id_list(DATA / "credit_test_accounts.csv", "credit")
X_test_df = build_features(test_ids, TEST_SNAP)
X_test = X_test_df[FEATURE_COLS].astype(float).values

raw_test = final_model.predict_proba(X_test)[:, 1]
cal_test = cal_final.predict_proba(raw_test.reshape(-1, 1))[:, 1]
test_probs = cal_test if USE_CAL else raw_test

print(f"  Test accounts with features: {(~np.isnan(X_test[:, 0])).sum():,} / {len(test_ids):,}")

# ── 10. Save and write submissions ────────────────────────────────────────────
with open(WORK / "credit_model.pkl", "wb") as f:
    pickle.dump((final_model, cal_final, FEATURE_COLS, USE_CAL), f)

probs_val = cal_val if USE_CAL else raw_val
pd.DataFrame({"account_id": val["account_id"], "p_default": probs_val.round(6)}) \
  .to_csv(WORK / "baseline_validation_credit.csv", index=False)

submission = pd.DataFrame({"account_id": test_ids, "p_default": test_probs.round(6)})
submission.to_csv(WORK / "credit_submission.csv", index=False)
S.read_submission_file(WORK / "credit_submission.csv", "credit", test_ids)

print(f"\nSubmission validated → {WORK / 'credit_submission.csv'}")
print(f"  Rows: {len(submission):,}  Mean p_default: {test_probs.mean():.4f}")
