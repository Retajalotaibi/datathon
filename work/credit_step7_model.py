"""
Credit Model — Step 7: cash-flow features + honest validation + full-history final model
=========================================================================================
Changes vs step 5 (0.5646, and that number was optimistic):
  1. Honest local check: no early stopping on the validation set, no calibrator fit on validation labels.
  2. No scale_pos_weight: it distorted the probabilities (expected loss came out 2.8x too high). The raw
     probabilities of an unweighted model are already close to calibrated, which the score rewards.
  3. New features (all at or before the snapshot):
       customer cash flow   end balance, its 1m/3m change, 6m min, drop from 6m max, months negative,
                            balance/salary, outflow/salary (1m and 3m), salary vs 6m average, months of low
                            salary, debit-count and cash-withdrawal vs 6m average
       longer DPD history   12m max / count late, worst DPD ever, number of cures, 3m balance change
       customer level       worst DPD and lates across ALL the customer's accounts, total balance vs salary
  4. Final model trains on EVERY snapshot whose 6-month outcome is known by the test snapshot (through
     2025-11-30). Step 5 skipped June–October 2025.
  5. Average of 3 seeds for a steadier ranking.

Uses the step-5 feature builder (sections 1–3 of credit_step5_model.py) so the base features stay identical.

Run: python3 work/credit_step7_model.py
Outputs: work/credit_submission.csv, work/baseline_validation_credit.csv, work/credit_model_v7.pkl
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import kit
import ds_scoring as S

# ── 0. Reuse the step-5 feature builder (its sections 1–3 only: loading, pivots, build_features) ───────────────────
STEP5 = ROOT / "work" / "credit_step5_model.py"
_src = STEP5.read_text()
_marker = "# ── 4. Build labels"
assert _marker in _src, f"could not find '{_marker}' in {STEP5.name}; its sections were renamed"
_ns = {"__file__": str(STEP5), "__name__": "credit_step5_features"}
exec(compile(_src.split(_marker)[0], str(STEP5), "exec"), _ns)
build_features, BASE_COLS = _ns["build_features"], _ns["FEATURE_COLS"]
accounts, am, cm, months = _ns["accounts"], _ns["am"], _ns["cm"], _ns["months"]

DATA, WORK = kit.data_dir(), kit.work_dir()
VAL_SNAP = pd.Timestamp(kit.CREDIT_VALIDATION_SNAPSHOT)       # 2025-11-30
TRAIN_LAST = pd.Timestamp(kit.CREDIT_VALIDATION_TRAIN_LAST)   # 2025-05-31
TEST_SNAP = pd.Timestamp(months[-1])                          # 2026-05-31, the last month in the data
LAST_KNOWN = pd.Timestamp(months[-1 - kit.WINDOW])            # last snapshot with 6 months of known outcome
SEEDS = (1, 2, 3)
PARAMS = dict(n_estimators=700, learning_rate=0.03, max_depth=6, min_child_weight=20, subsample=0.8,
              colsample_bytree=0.7, reg_lambda=2.0, tree_method="hist", n_jobs=-1)
own = accounts.set_index("account_id")["customer_id"]


# ── 1. Extra features for every month (rolling windows end at the snapshot month) ─────────────────────────────────
def roll(df, key, s, fn, w, shift=0):
    return s.groupby(df[key]).transform(lambda v: getattr(v.shift(shift).rolling(w, min_periods=1), fn)())


print("Building cash-flow and long-history features...")
c = cm.sort_values(["customer_id", "month_end"]).reset_index(drop=True)
gc = c.groupby("customer_id")
sal = c["salary_credit"]
out = c["debit_spend"] + c["cash_withdrawn"]
sal_nz = sal.replace(0, np.nan)
cust_feats = pd.DataFrame({
    "customer_id": c["customer_id"], "snapshot": c["month_end"],
    "eb_now": c["end_balance"],
    "eb_chg1": gc["end_balance"].diff(),
    "eb_chg3": c["end_balance"] - gc["end_balance"].shift(3),
    "eb_min6": roll(c, "customer_id", c["end_balance"], "min", 6),
    "eb_vs_max6": c["end_balance"] - roll(c, "customer_id", c["end_balance"], "max", 6),
    "eb_neg_6m": roll(c, "customer_id", (c["end_balance"] < 0).astype(float), "sum", 6),
    "eb_vs_sal": c["end_balance"] / sal_nz,
    "out_vs_sal": out / sal_nz,
    "out_vs_sal_3m": roll(c, "customer_id", out, "sum", 3) / roll(c, "customer_id", sal, "sum", 3).replace(0, np.nan),
    "sal_vs6": sal / roll(c, "customer_id", sal, "mean", 6, 1),
    "sal_low_6m": roll(c, "customer_id", (sal < 0.5 * roll(c, "customer_id", sal, "max", 12)).astype(float), "sum", 6),
    "cnt_vs6": c["debit_count"] / roll(c, "customer_id", c["debit_count"], "mean", 6, 1),
    "cash_vs6": c["cash_withdrawn"] / roll(c, "customer_id", c["cash_withdrawn"], "mean", 6, 1),
})

a = am.sort_values(["account_id", "month_end"]).reset_index(drop=True)
ga = a.groupby("account_id")
acct_feats = pd.DataFrame({
    "account_id": a["account_id"], "snapshot": a["month_end"],
    "dpd_max_12m": roll(a, "account_id", a["dpd"], "max", 12),
    "dpd_late_12m": roll(a, "account_id", (a["dpd"] > 0).astype(float), "sum", 12),
    "dpd_max_ever": ga["dpd"].cummax(),
    "n_cures": ((a["dpd"] == 0) & (ga["dpd"].shift(1) > 0)).astype(float).groupby(a["account_id"]).cumsum(),
    "bal_vs_limit_chg3": a["balance"] - ga["balance"].shift(3),
})
EXTRA_COLS = [col for col in list(cust_feats.columns) + list(acct_feats.columns)
              if col not in ("customer_id", "account_id", "snapshot")]


def features_at(account_ids, snap) -> pd.DataFrame:
    f = build_features(list(account_ids), snap)
    f["snapshot"] = snap
    f["customer_id"] = own.reindex(f["account_id"]).to_numpy()
    f = f.merge(cust_feats, on=["customer_id", "snapshot"], how="left")
    f = f.merge(acct_feats, on=["account_id", "snapshot"], how="left")
    # customer-level: across all of this customer's accounts in the same scoring set at this snapshot
    g = f.groupby("customer_id")
    for col, fn in [("dpd_max_12m", "max"), ("dpd_now", "max"), ("dpd_late_12m", "sum"), ("bal_now", "sum"),
                    ("pay_min_3m", "min"), ("missed_6m", "sum")]:
        f[f"c_{col}_{fn}"] = g[col].transform(fn)
    f["c_n_accts_snap"] = g["account_id"].transform("size")
    f["bal_share_of_cust"] = f["bal_now"] / f["c_bal_now_sum"].replace(0, np.nan)
    f["c_bal_vs_sal"] = f["c_bal_now_sum"] / f["sal_now"].replace(0, np.nan)
    return f.replace([np.inf, -np.inf], np.nan)


CUST_COLS = ["c_dpd_max_12m_max", "c_dpd_now_max", "c_dpd_late_12m_sum", "c_bal_now_sum", "c_pay_min_3m_min",
             "c_missed_6m_sum", "c_n_accts_snap", "bal_share_of_cust", "c_bal_vs_sal"]
FEATS = BASE_COLS + EXTRA_COLS + CUST_COLS

# ── 2. Labels + features for every snapshot with a known outcome ─────────────────────────────────────────────────
snaps = [m for m in months if m <= LAST_KNOWN]
print(f"Labels for {len(snaps)} snapshots ({snaps[0].date()} → {snaps[-1].date()})...")
labels = kit.credit_labels(DATA, snaps, am=am[["account_id", "month_end", "balance", "dpd"]])
labels["snapshot"] = pd.to_datetime(labels["snapshot"])
parts = [features_at(grp["account_id"], snap).merge(grp, on=["account_id", "snapshot"])
         for snap, grp in labels.groupby("snapshot")]
df = pd.concat(parts, ignore_index=True)
print(f"  {len(df):,} rows, default rate {df['default_6m'].mean():.2%}, {len(FEATS)} features")


def fit_predict(train: pd.DataFrame, score: pd.DataFrame) -> tuple[np.ndarray, list]:
    models = [xgb.XGBClassifier(**PARAMS, random_state=s).fit(train[FEATS], train["default_6m"]) for s in SEEDS]
    return np.mean([m.predict_proba(score[FEATS])[:, 1] for m in models], axis=0), models


# ── 3. Honest local check: train ≤ 2025-05-31, score the 2025-11-30 snapshot ────────────────────────────────────────
train = df[df["snapshot"] <= TRAIN_LAST]
val = df[df["snapshot"] == VAL_SNAP]
print(f"\nLocal check: train {len(train):,} rows (≤ {TRAIN_LAST.date()}) | validate {len(val):,} rows ({VAL_SNAP.date()})")
p_val, _ = fit_predict(train, val)
truth = kit.credit_validation(DATA)
assert set(truth.ids) == set(val["account_id"]), "validation rows differ from kit.credit_validation()"
r = S.score_credit(truth, dict(zip(val["account_id"], p_val)))
print("=" * 60)
print(f"  score     {r['score']:.4f}   (step 5: 0.5646)")
print(f"  ap_skill  {r['ap_skill']:.4f}   ranking")
print(f"  lce       {r['lce']:.4f}   loss-calibration error (lower is better)")
print(f"  loss_ratio {r['loss_ratio']:.3f}  expected / actual loss")
print("=" * 60)
pd.DataFrame({"account_id": val["account_id"], "p_default": p_val.round(6)}).to_csv(
    WORK / "baseline_validation_credit.csv", index=False)

# ── 4. Final model: every known snapshot (≤ 2025-11-30) → test snapshot 2026-05-31 ───────────────────────────────────
print(f"\nFinal model on all {len(df):,} rows (≤ {LAST_KNOWN.date()}), scoring test at {TEST_SNAP.date()}...")
test_ids = S.read_id_list(DATA / "credit_test_accounts.csv", "credit")
test = features_at(test_ids, TEST_SNAP)
p_test, models = fit_predict(df, test)
print(f"  test accounts with history: {test['dpd_now'].notna().sum():,} / {len(test_ids):,} | mean p {p_test.mean():.4f}")
sub = pd.DataFrame({"account_id": test["account_id"], "p_default": np.clip(p_test, 0, 1).round(6)})
sub.to_csv(WORK / "credit_submission.csv", index=False)
S.read_submission_file(WORK / "credit_submission.csv", "credit", test_ids)
with open(WORK / "credit_model_v7.pkl", "wb") as fh:
    pickle.dump({"models": models, "features": FEATS, "params": PARAMS}, fh)
print(f"Wrote {WORK / 'credit_submission.csv'} ({len(sub):,} rows, validated) and credit_model_v7.pkl")
