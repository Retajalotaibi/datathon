"""
Credit Model — Step 6: Product-split XGBoost
=============================================
Trains separate XGBoost models for:
  - Credit cards  (revolving, utilization-driven defaults)
  - Loans         (consumer + installment, payment-schedule-driven defaults)

Motivation: same default rate (~3.2%) but completely different dynamics.
One model forcing both into the same decision tree wastes capacity.

Run: python3 work/credit_step6_product_split.py
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
import xgboost as xgb

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import kit
import ds_scoring as S

DATA = kit.data_dir()
WORK = kit.work_dir()

VALIDATION_SNAP = pd.Timestamp(kit.CREDIT_VALIDATION_SNAPSHOT)
TRAIN_CUTOFF    = pd.Timestamp(kit.CREDIT_VALIDATION_TRAIN_LAST)
TEST_SNAP       = pd.Timestamp("2026-05-31")

# ── 1. Load raw tables ────────────────────────────────────────────────────────
print("Loading tables...")
accounts  = kit.read(DATA, "accounts",        parse_dates=["open_date"])
customers = kit.read(DATA, "customers")
am        = kit.read(DATA, "account_months",  parse_dates=["month_end"])
cm        = kit.read(DATA, "customer_months", parse_dates=["month_end"])

months    = sorted(am["month_end"].unique())
acct_cust = accounts.set_index("account_id")["customer_id"]
acct_prod = accounts.set_index("account_id")["product"]

cross = pd.read_parquet(WORK / "credit_cross_account.parquet")
cross["snapshot"] = pd.to_datetime(cross["snapshot"])

# rolling 6-month customer stress averages
_cs = cross.sort_values(["account_id", "snapshot"])
_cs["cust_pct_late_avg6m"] = (_cs.groupby("account_id")["cust_pct_late"]
                               .transform(lambda s: s.rolling(6, min_periods=1).mean()))
_cs["cust_n_late_avg6m"]   = (_cs.groupby("account_id")["cust_n_late"]
                               .transform(lambda s: s.rolling(6, min_periods=1).mean()))
cross = _cs

CROSS_COLS = ["cust_n_accounts", "cust_n_late", "cust_max_dpd_other",
              "cust_total_balance", "cust_dti", "cust_pct_late",
              "cust_pct_late_avg6m", "cust_n_late_avg6m"]

# new-accounts-opened lookup
_ao = accounts[["account_id", "customer_id", "open_date"]].copy()
_ao["open_month"] = _ao["open_date"].dt.to_period("M").dt.to_timestamp("M")
_parts = []
for snap in sorted(pd.to_datetime(am["month_end"].unique())):
    cutoff12 = snap - pd.DateOffset(months=12)
    opened = (_ao[(_ao["open_month"] > cutoff12) & (_ao["open_month"] <= snap)]
              .groupby("customer_id").size().rename("n_new_accounts_12m").reset_index())
    opened["snapshot"] = snap
    _parts.append(opened)
new_accts_df = pd.concat(_parts, ignore_index=True)
new_accts_df["snapshot"] = pd.to_datetime(new_accts_df["snapshot"])

cc_limits = (accounts.query("product == 'credit_card'")
             .set_index("account_id")["principal_or_limit"])

print(f"  accounts: {len(accounts):,}  customers: {len(customers):,}")

# ── 2. Pivot tables ───────────────────────────────────────────────────────────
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

# ── 3. Feature builder ────────────────────────────────────────────────────────
def build_features(account_ids, snapshot):
    t  = months.index(snapshot)
    n  = len(account_ids)

    am_idx   = dpd_wide.index.get_indexer(account_ids)
    cust_ids = acct_cust.reindex(account_ids).values
    cm_idx   = sal_wide.index.get_indexer(cust_ids)

    def w(wide, idx, back=6):
        arr = wide.iloc[:, max(0, t - back + 1):t + 1].values
        result = np.full((n, back), np.nan)
        valid = idx >= 0
        sub = arr[np.where(valid, idx, 0)]
        result[valid, -sub.shape[1]:] = sub[valid]
        return result

    d6 = w(dpd_wide,   am_idx, 6)
    d3 = w(dpd_wide,   am_idx, 3)
    b6 = w(bal_wide,   am_idx, 6)
    p6 = w(paid_wide,  am_idx, 6)
    u6 = w(due_wide,   am_idx, 6)
    s6 = w(sal_wide,   cm_idx, 6)
    sp6= w(spend_wide, cm_idx, 6)
    c6 = w(cash_wide,  cm_idx, 6)

    xs = np.arange(6, dtype=float); xs -= xs.mean()
    denom = (xs ** 2).sum()

    # DPD
    dpd_now       = d6[:, -1]
    dpd_max_3m    = np.nanmax(d3, axis=1)
    dpd_max_6m    = np.nanmax(d6, axis=1)
    dpd_late_6m   = np.nansum(d6 > 0,   axis=1).astype(float)
    dpd_30p_6m    = np.nansum(d6 >= 30, axis=1).astype(float)
    dpd_60p_6m    = np.nansum(d6 >= 60, axis=1).astype(float)
    history_months= np.sum(~np.isnan(d6), axis=1).astype(float)

    streak = np.zeros(n)
    in_str = np.ones(n, bool)
    for col in range(5, -1, -1):
        active = (~np.isnan(d6[:, col])) & (d6[:, col] > 0)
        in_str &= active
        streak += in_str.astype(float)
        if col < 5:
            in_str &= active

    since = np.full(n, 999.0)
    for ago in range(6):
        col = 5 - ago
        late = (~np.isnan(d6[:, col])) & (d6[:, col] > 0)
        since[late & (since == 999.0)] = ago

    dpd_slope = np.where(
        history_months >= 3,
        np.nansum((d6 - np.nanmean(d6, axis=1, keepdims=True)) * xs, axis=1) / denom,
        np.nan)

    # Repayment
    pay_ratio = np.where(u6 > 0, p6 / u6, 1.0)
    pay_now     = pay_ratio[:, -1]
    pay_avg_6m  = np.nanmean(pay_ratio, axis=1)
    pay_min_6m  = np.nanmin(pay_ratio,  axis=1)
    pay_min_3m  = np.nanmin(pay_ratio[:, -3:], axis=1)
    missed_6m   = np.nansum((u6 > 0) & (p6 == 0), axis=1).astype(float)
    pay_slope   = np.nansum(
        (pay_ratio - np.nanmean(pay_ratio, axis=1, keepdims=True)) * xs, axis=1) / denom

    # Balance
    bal_now    = b6[:, -1]
    bal_6m_ago = b6[:, 0]
    bal_growth = np.where((bal_6m_ago > 0) & ~np.isnan(bal_6m_ago),
                          bal_now / bal_6m_ago, np.nan)
    bal_slope  = np.nansum(
        (b6 - np.nanmean(b6, axis=1, keepdims=True)) * xs, axis=1) / denom

    # Utilization (CC only)
    lim_vals = cc_limits.reindex(account_ids).values
    is_cc    = ~np.isnan(lim_vals)
    lim_safe = np.where(is_cc & (lim_vals > 0), lim_vals, np.nan)
    util_now    = np.where(is_cc, bal_now / lim_safe, np.nan)
    util_6m     = np.where(is_cc[:, None],
                           b6 / np.where(lim_safe[:, None] > 0, lim_safe[:, None], np.nan),
                           np.nan)
    util_avg_6m = np.where(is_cc, np.nanmean(util_6m, axis=1), np.nan)
    util_max_6m = np.where(is_cc,
                           np.nanmax(np.where(np.isnan(util_6m), -np.inf, util_6m), axis=1),
                           np.nan)
    util_max_6m = np.where(util_max_6m == -np.inf, np.nan, util_max_6m)
    util_slope  = np.where(is_cc,
                           np.nansum((util_6m - np.nanmean(util_6m, axis=1, keepdims=True)) * xs,
                                     axis=1) / denom,
                           np.nan)

    # Customer
    sal_now    = s6[:, -1]
    sal_std_6m = np.nanstd(s6, axis=1)
    sal_slope  = np.nansum(
        (s6 - np.nanmean(s6, axis=1, keepdims=True)) * xs, axis=1) / denom
    spend_now  = sp6[:, -1]
    cash_now   = c6[:, -1]
    total_sp   = spend_now + cash_now
    cash_ratio = np.where(total_sp > 0, cash_now / total_sp, np.nan)
    sal_cover  = np.where(bal_now > 0, sal_now / bal_now, np.nan)

    # Explicit interactions
    prod = acct_prod.reindex(account_ids).values
    is_cc_flag = (prod == "credit_card").astype(float)
    # CC: paying minimum only (high util + low pay ratio = warning sign)
    util_x_low_pay = np.where(is_cc,
                               util_now * (pay_min_6m < 0.05).astype(float),
                               np.nan)
    # Loan: rising balance + high rate
    acct_df  = accounts.set_index("account_id").reindex(account_ids)
    ann_rate = acct_df["annual_rate"].values
    bal_x_rate = bal_slope * ann_rate / 100.0
    # Stress combo: missed payments AND salary declining
    miss_x_sal_drop = missed_6m * (sal_slope < 0).astype(float)

    # Static
    cust_df    = customers.set_index("customer_id").reindex(cust_ids)
    age_months = ((snapshot.year  - acct_df["open_date"].dt.year) * 12 +
                  (snapshot.month - acct_df["open_date"].dt.month)).clip(lower=0).values

    # Cross-account
    cs = cross[cross["snapshot"] == snapshot].set_index("account_id")
    cv = cs.reindex(account_ids)[CROSS_COLS].values

    # New accounts
    na = new_accts_df[new_accts_df["snapshot"] == snapshot].set_index("customer_id")
    n_new = na.reindex(cust_ids)["n_new_accounts_12m"].fillna(0).values

    return pd.DataFrame({
        "account_id": account_ids,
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
        "pay_min_3m":        pay_min_3m,
        "missed_6m":         missed_6m,
        "pay_slope":         pay_slope,
        # Balance
        "bal_now":           bal_now,
        "bal_growth_6m":     bal_growth,
        "bal_slope":         bal_slope,
        # Utilization (CC-only, NaN for loans)
        "util_now":          util_now,
        "util_avg_6m":       util_avg_6m,
        "util_max_6m":       util_max_6m,
        "util_slope":        util_slope,
        # Customer
        "sal_now":           sal_now,
        "sal_std_6m":        sal_std_6m,
        "sal_slope":         sal_slope,
        "cash_ratio":        cash_ratio,
        "sal_cover":         sal_cover,
        # Interactions
        "util_x_low_pay":    util_x_low_pay,
        "bal_x_rate":        bal_x_rate,
        "miss_x_sal_drop":   miss_x_sal_drop,
        # Static
        "account_age_months":age_months,
        "principal_or_limit":acct_df["principal_or_limit"].values,
        "annual_rate":       ann_rate,
        "is_credit_card":    is_cc_flag,
        "is_install_loan":   (prod == "installment_loan").astype(float),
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
        # Cross-account
        "cust_n_accounts":    cv[:, 0],
        "cust_n_late":        cv[:, 1],
        "cust_max_dpd_other": cv[:, 2],
        "cust_total_balance": cv[:, 3],
        "cust_dti":           cv[:, 4],
        "cust_pct_late":      cv[:, 5],
        "cust_pct_late_avg6m":cv[:, 6],
        "cust_n_late_avg6m":  cv[:, 7],
        "n_new_accounts_12m": n_new,
    })

FEATURE_COLS = [c for c in build_features(
    accounts["account_id"].iloc[:2].tolist(), months[0]).columns
    if c != "account_id"]

# ── 4. Build all labelled features ────────────────────────────────────────────
print("\nBuilding training labels + features...")
train_snaps = [m for m in months if m <= TRAIN_CUTOFF]
val_snaps   = [VALIDATION_SNAP]

labels = kit.credit_labels(DATA, train_snaps + val_snaps,
                           am=am[["account_id", "month_end", "balance", "dpd"]])
labels["snapshot"] = pd.to_datetime(labels["snapshot"])
print(f"  Labelled rows: {len(labels):,}  default rate: {labels['default_6m'].mean():.4%}")

feat_parts = []
for snap in sorted(labels["snapshot"].unique()):
    accts = labels.loc[labels["snapshot"] == snap, "account_id"].values
    f = build_features(accts, snap)
    f["snapshot"] = snap
    feat_parts.append(f)

feats = pd.concat(feat_parts, ignore_index=True)
df = labels.merge(feats, on=["account_id", "snapshot"], how="left")
df["product"] = acct_prod.reindex(df["account_id"]).values

train = df[df["snapshot"] <= TRAIN_CUTOFF]
val   = df[df["snapshot"] == VALIDATION_SNAP]

X_train = train[FEATURE_COLS].astype(float).values
y_train = train["default_6m"].values
X_val   = val[FEATURE_COLS].astype(float).values
y_val   = val["default_6m"].values

# product masks
cc_train  = (train["product"] == "credit_card").values
cc_val    = (val["product"]   == "credit_card").values

print(f"\nTrain:  {cc_train.sum():,} CC rows | {(~cc_train).sum():,} Loan rows")
print(f"Val:    {cc_val.sum():,} CC rows  | {(~cc_val).sum():,} Loan rows")

# ── 5. Train two models ───────────────────────────────────────────────────────
def train_xgb(X_tr, y_tr, X_v, y_v, label):
    neg_pos = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
    spw = min(neg_pos, 10.0)
    print(f"\nTraining {label} model ({len(y_tr):,} rows, spw={spw:.1f})...")
    m = xgb.XGBClassifier(
        n_estimators          = 1500,
        max_depth             = 6,
        learning_rate         = 0.02,
        subsample             = 0.8,
        colsample_bytree      = 0.8,
        min_child_weight      = 15,
        scale_pos_weight      = spw,
        reg_alpha             = 0.1,
        reg_lambda            = 1.0,
        max_delta_step        = 1,
        eval_metric           = "logloss",
        early_stopping_rounds = 50,
        random_state          = 42,
        n_jobs                = -1,
        verbosity             = 0,
    )
    m.fit(X_tr, y_tr, eval_set=[(X_v, y_v)], verbose=300)
    print(f"  Best iteration: {m.best_iteration}")
    return m

model_cc   = train_xgb(X_train[cc_train],  y_train[cc_train],
                        X_val[cc_val],      y_val[cc_val],    "CC")
model_loan = train_xgb(X_train[~cc_train], y_train[~cc_train],
                        X_val[~cc_val],     y_val[~cc_val],   "Loan")

# ── 6. Predict on validation ──────────────────────────────────────────────────
raw_val = np.empty(len(y_val))
raw_val[cc_val]  = model_cc.predict_proba(X_val[cc_val])[:, 1]
raw_val[~cc_val] = model_loan.predict_proba(X_val[~cc_val])[:, 1]

# Calibrate on combined val
cal = LogisticRegression(C=1.0)
cal.fit(raw_val.reshape(-1, 1), y_val)
cal_val = cal.predict_proba(raw_val.reshape(-1, 1))[:, 1]

# ── 7. Official score ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("OFFICIAL LOCAL VALIDATION SCORE")
print("=" * 60)
truth = kit.credit_validation(DATA)
r_raw = S.score_credit(truth, dict(zip(val["account_id"], raw_val)))
r_cal = S.score_credit(truth, dict(zip(val["account_id"], cal_val)))

print(f"\n  {'Metric':<20}  {'Uncalibrated':>14}  {'Calibrated':>12}")
print(f"  {'-'*20}  {'-'*14}  {'-'*12}")
for k in ["score", "ap_skill", "ap", "lce"]:
    print(f"  {k:<20}  {r_raw[k]:>14.4f}  {r_cal[k]:>12.4f}")

USE_CAL = r_cal["score"] >= r_raw["score"]
best    = r_cal["score"] if USE_CAL else r_raw["score"]
print(f"\n  → Best score: {best:.4f}  (target: > 0.6500)")
print(f"  → Previous best (single model): 0.5646")
print(f"  → Improvement: {best - 0.5646:+.4f}")

# Feature importances per model
for name, m in [("CC", model_cc), ("Loan", model_loan)]:
    imps = pd.Series(m.feature_importances_ / m.feature_importances_.sum(),
                     index=FEATURE_COLS)
    print(f"\nTop 8 features — {name} model:")
    for f, v in imps.nlargest(8).items():
        print(f"  {f:30s}  {v:.4f}")

# ── 8. Retrain each model on train+val, build test predictions ────────────────
print("\nRetraining on train+val for final submission...")

X_all = np.vstack([X_train, X_val])
y_all = np.concatenate([y_train, y_val])
cc_all = np.concatenate([cc_train, cc_val])

def retrain_final(base_model, X, y, label):
    best_n = base_model.best_iteration + 1
    neg_pos = (y == 0).sum() / max((y == 1).sum(), 1)
    spw = min(neg_pos, 10.0)
    fm = xgb.XGBClassifier(
        n_estimators     = best_n,
        max_depth        = 6,
        learning_rate    = 0.02,
        subsample        = 0.8,
        colsample_bytree = 0.8,
        min_child_weight = 15,
        scale_pos_weight = spw,
        reg_alpha        = 0.1,
        reg_lambda       = 1.0,
        max_delta_step   = 1,
        random_state     = 42,
        n_jobs           = -1,
        verbosity        = 0,
    )
    fm.fit(X, y)
    return fm

final_cc   = retrain_final(model_cc,   X_all[cc_all],  y_all[cc_all],  "CC")
final_loan = retrain_final(model_loan, X_all[~cc_all], y_all[~cc_all], "Loan")

# Recalibrate on val predictions from final models
rv_cc   = final_cc.predict_proba(X_val[cc_val])[:, 1]
rv_loan = final_loan.predict_proba(X_val[~cc_val])[:, 1]
rv_all  = np.empty(len(y_val))
rv_all[cc_val]  = rv_cc
rv_all[~cc_val] = rv_loan
cal_final = LogisticRegression(C=1.0)
cal_final.fit(rv_all.reshape(-1, 1), y_val)

print("\nBuilding test features...")
test_ids  = S.read_id_list(DATA / "credit_test_accounts.csv", "credit")
X_test_df = build_features(test_ids, TEST_SNAP)
X_test    = X_test_df[FEATURE_COLS].astype(float).values
test_prod = acct_prod.reindex(test_ids).values
cc_test   = (test_prod == "credit_card")

raw_test = np.empty(len(test_ids))
raw_test[cc_test]  = final_cc.predict_proba(X_test[cc_test])[:, 1]
raw_test[~cc_test] = final_loan.predict_proba(X_test[~cc_test])[:, 1]
cal_test  = cal_final.predict_proba(raw_test.reshape(-1, 1))[:, 1]
test_probs = cal_test if USE_CAL else raw_test

# ── 9. Save ───────────────────────────────────────────────────────────────────
with open(WORK / "credit_model_split.pkl", "wb") as f:
    pickle.dump((final_cc, final_loan, cal_final, FEATURE_COLS, USE_CAL), f)

probs_val = cal_val if USE_CAL else raw_val
pd.DataFrame({"account_id": val["account_id"], "p_default": probs_val.round(6)}) \
  .to_csv(WORK / "baseline_validation_credit.csv", index=False)

submission = pd.DataFrame({"account_id": test_ids, "p_default": test_probs.round(6)})
submission.to_csv(WORK / "credit_submission.csv", index=False)
S.read_submission_file(WORK / "credit_submission.csv", "credit", test_ids)
print(f"\nSubmission validated → {WORK / 'credit_submission.csv'}")
print(f"  Rows: {len(submission):,}  Mean p_default: {test_probs.mean():.4f}")
