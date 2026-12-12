"""
Credit Model — Step 8: cash-flow trend features + separate models for current and already-late accounts
=======================================================================================================
Changes vs step 7 (honest 2025-11-30 check: 0.6243, ap_skill 0.644):
  1. Customer cash-flow trends. Before a payment stop that ends in default, salary falls toward ~60% of its peak, the
     end balance drains, spending and debit count fall and cash withdrawals rise over 4–5 months. New features compare
     each of salary / end balance / spend / cash / debit count to its own 12-month max and to months t-11..t-6, plus
     1–3 month ratios, a 4-month normalised slope and the number of recent declines.
  2. Balance runway. A healthy customer's end balance sits at 3x salary; distress shows as the balance draining from
     that cap. Features: balance vs cap, months since at cap, 1/3/6-month net flow, months of runway left, drain streak,
     salary change since 12-month max, months since the salary last changed.
  3. Payment behaviour per account: paid/due now and for the last 5 months, DPD lags, share of prior balance repaid,
     3-month arrears, short payments in the last 3 months, balance and due ratios; worst of these across the customer.
  4. Two models: accounts current at the snapshot (dpd 0, where the hard half of defaults hides) and accounts already
     late (dpd 1–89). Each learns its own patterns and its own probability level, which also improved calibration.
Probabilities are left raw: scaling them toward the exposure-weighted loss helped one time fold and hurt two.

Local evidence (3 time folds, validation at 2025-05/08/11, each trained on snapshots >= 6 months earlier):
  step-7 features, one model   ap_skill 0.6645
  step 8                       ap_skill 0.6666, score 0.648 mean (LCE moves +-0.03 between seeds: lumpy large balances)

Run: python3 work/credit_step8_model.py
Outputs: work/credit_submission.csv, work/baseline_validation_credit.csv, work/credit_model_v8.pkl
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

# ── 0. Step-7 feature frame (it runs the step-5 builder): labels + 77 features for every known snapshot ──────────────
STEP7 = Path(__file__).resolve().parent / "credit_step7_model.py"
_src = STEP7.read_text()
_marker = "def fit_predict"
assert _marker in _src, f"could not find '{_marker}' in {STEP7.name}"
_ns = {"__file__": str(STEP7), "__name__": "credit_step7_features"}
exec(compile(_src.split(_marker)[0], str(STEP7), "exec"), _ns)
df, features_at, FEATS7 = _ns["df"], _ns["features_at"], _ns["FEATS"]
am, cm, kit, S = _ns["am"], _ns["cm"], _ns["kit"], _ns["S"]
DATA, WORK, VAL_SNAP, TRAIN_LAST, TEST_SNAP = (_ns[k] for k in ("DATA", "WORK", "VAL_SNAP", "TRAIN_LAST", "TEST_SNAP"))

SEEDS = (1, 2, 3)
PARAMS = dict(n_estimators=700, learning_rate=0.03, max_depth=6, min_child_weight=20, subsample=0.8,
              colsample_bytree=0.7, reg_lambda=2.0, tree_method="hist", n_jobs=-1)


def nz(s):
    return s.replace(0, np.nan)


# ── 1. Customer cash-flow trends and balance runway (every customer-month; windows end at the month) ─────────────────
print("Building step-8 trend features...")
c = cm.sort_values(["customer_id", "month_end"]).reset_index(drop=True)
cid = c["customer_id"]
gc = c.groupby("customer_id")


def croll(s, w, fn, shift=0):
    base = s.groupby(cid).shift(shift) if shift else s
    return getattr(base.groupby(cid).rolling(w, min_periods=1), fn)().reset_index(level=0, drop=True)


C = {"customer_id": cid, "snapshot": c["month_end"]}
for v in ["salary_credit", "end_balance", "debit_spend", "cash_withdrawn", "debit_count"]:
    s, n = c[v].astype(float), v[:4]
    base, mean12 = nz(croll(s, 6, "mean", 6)), nz(croll(s, 12, "mean"))
    C[f"{n}_vs_max12"] = s / nz(croll(s, 12, "max"))
    C[f"{n}_vs_base"] = s / base
    C[f"{n}_m3_vs_base"] = croll(s, 3, "mean") / base
    lags = [s] + [gc[v].shift(k) for k in (1, 2, 3)]
    for k in (1, 2, 3):
        C[f"{n}_r{k}"] = s / nz(lags[k])
    C[f"{n}_slope4"] = (1.5 * lags[0] + 0.5 * lags[1] - 0.5 * lags[2] - 1.5 * lags[3]) / 5 / mean12
    C[f"{n}_ndecl3"] = sum((gc[v].shift(k) < gc[v].shift(k + 1)).astype(float) for k in (0, 1, 2))
C["sal_zero"] = (c["salary_credit"] <= 0).astype(float)
C["cash_share"] = c["cash_withdrawn"] / nz(c["cash_withdrawn"] + c["debit_spend"])
C["cash_share_chg3"] = C["cash_share"] - gc["cash_withdrawn"].shift(3) / nz(gc["cash_withdrawn"].shift(3) + gc["debit_spend"].shift(3))

eb, sal = c["end_balance"], c["salary_credit"]
cap = nz(3 * sal)
C["eb_vs_cap"] = eb / cap
C["at_cap"] = (eb >= 0.98 * cap).astype(float)
C["at_cap_l1"] = C["at_cap"].groupby(cid).shift(1)
_n_cap = C["at_cap"].astype(bool).groupby(cid).cumsum()
C["m_since_cap"] = c.groupby([cid, _n_cap]).cumcount().where(_n_cap > 0, np.nan)
for w in (1, 3, 6):
    flow = (eb - gc["end_balance"].shift(w)) / w
    C[f"flow{w}"] = flow
    C[f"flow{w}_vs_sal"] = flow / nz(sal)
    C[f"runway{w}"] = np.where(flow < 0, eb.clip(lower=0) / -flow, 99.0)
C["n_drain_6m"] = sum((gc["end_balance"].shift(k) < gc["end_balance"].shift(k + 1) - 1).astype(float) for k in range(6))
_drain = eb < gc["end_balance"].shift(1) - 1
C["drain_streak"] = _drain.groupby([cid, (~_drain).groupby(cid).cumsum()]).cumsum().astype(float)
C["sal_chg_since_max12"] = sal - croll(sal, 12, "max")
C["sal_vs_prev_level"] = sal / nz(gc["salary_credit"].shift(1))
C["m_since_sal_change"] = c.groupby([cid, (sal != gc["salary_credit"].shift(1)).groupby(cid).cumsum()]).cumcount()
C["neg_eb"] = (eb < 0).astype(float)
cust8 = pd.DataFrame(C).replace([np.inf, -np.inf], np.nan)

# ── 2. Account payment behaviour (every account-month) ───────────────────────────────────────────────────────────────
a = am.sort_values(["account_id", "month_end"]).reset_index(drop=True)
aid = a["account_id"]
ga = a.groupby("account_id")


def aroll(s, w, fn):
    return getattr(s.groupby(aid).rolling(w, min_periods=1), fn)().reset_index(level=0, drop=True)


A = {"account_id": aid, "snapshot": a["month_end"]}
pr = a["paid"] / nz(a["due"])
A["pr_now"] = pr
for k in range(1, 6):
    A[f"pr_l{k}"] = pr.groupby(aid).shift(k)
for k in range(1, 6):
    A[f"dpd_l{k}"] = ga["dpd"].shift(k)
prev_bal = ga["balance"].shift(1)
A["pay_bal"] = a["paid"] / nz(prev_bal)
A["pay_bal_m3"] = aroll(a["paid"], 3, "sum") / nz(aroll(prev_bal, 3, "sum"))
A["pay_bal_chg"] = A["pay_bal"] - A["pay_bal"].groupby(aid).shift(3)
A["due_chg3"] = a["due"] / nz(ga["due"].shift(3))
A["bal_r1"] = a["balance"] / nz(prev_bal)
A["bal_r3"] = a["balance"] / nz(ga["balance"].shift(3))
A["spend_vs6"] = a["spend"] / nz(aroll(a["spend"].groupby(aid).shift(1), 6, "mean"))
A["arrears"] = aroll((a["due"] - a["paid"]).clip(lower=0), 3, "sum")
A["arrears_vs_due"] = A["arrears"] / nz(a["due"])
A["pay_drop"] = aroll(((a["paid"] < 0.9 * a["due"]) & (a["due"] > 0)).astype(float), 3, "sum")
acct8 = pd.DataFrame(A).replace([np.inf, -np.inf], np.nan)

NEW_COLS = ([x for x in cust8.columns if x not in ("customer_id", "snapshot")] +
            [x for x in acct8.columns if x not in ("account_id", "snapshot")] +
            ["c_pr_now_min", "c_pay_drop_max", "c_arrears_sum", "inst_vs_sal"])
FEATS = FEATS7 + NEW_COLS


def add_step8(f: pd.DataFrame) -> pd.DataFrame:
    f = f.merge(cust8, on=["customer_id", "snapshot"], how="left").merge(acct8, on=["account_id", "snapshot"], how="left")
    g = f.groupby(["customer_id", "snapshot"])
    f["c_pr_now_min"] = g["pr_now"].transform("min")
    f["c_pay_drop_max"] = g["pay_drop"].transform("max")
    f["c_arrears_sum"] = g["arrears"].transform("sum")
    f["inst_vs_sal"] = g["pay_avg_6m"].transform("sum") / nz(f["sal_now"])
    return f.replace([np.inf, -np.inf], np.nan)


df = add_step8(df)
print(f"  {len(df):,} rows, {len(FEATS)} features ({len(NEW_COLS)} new)")


# ── 3. Two models: current (dpd 0) and already late (dpd > 0) ────────────────────────────────────────────────────────
def segments(d: pd.DataFrame) -> dict:
    late = d["dpd_now"].fillna(0) > 0           # an account with no history at the snapshot counts as current
    return {"current": ~late, "late": late}


def fit_predict(train: pd.DataFrame, score: pd.DataFrame) -> tuple[np.ndarray, dict]:
    p, models = np.full(len(score), np.nan), {}
    seg_tr, seg_sc = segments(train), segments(score)
    for name in seg_tr:
        tr = train[seg_tr[name]]
        models[name] = [xgb.XGBClassifier(**PARAMS, random_state=s).fit(tr[FEATS], tr["default_6m"]) for s in SEEDS]
        m = seg_sc[name].to_numpy()
        if m.any():
            p[m] = np.mean([mod.predict_proba(score.loc[m, FEATS])[:, 1] for mod in models[name]], axis=0)
    assert not np.isnan(p).any()
    return np.clip(p, 0, 1), models


# ── 4. Honest local check: train <= 2025-05-31, score the 2025-11-30 snapshot ─────────────────────────────────────────
train, val = df[df["snapshot"] <= TRAIN_LAST], df[df["snapshot"] == VAL_SNAP]
print(f"\nLocal check: train {len(train):,} rows (<= {TRAIN_LAST.date()}) | validate {len(val):,} rows ({VAL_SNAP.date()})")
p_val, _ = fit_predict(train, val)
truth = kit.credit_validation(DATA)
assert set(truth.ids) == set(val["account_id"]), "validation rows differ from kit.credit_validation()"
r = S.score_credit(truth, dict(zip(val["account_id"], p_val)))
print("=" * 60)
print(f"  score      {r['score']:.4f}   (step 7: 0.6243)")
print(f"  ap_skill   {r['ap_skill']:.4f}   ranking (step 7: 0.6442)")
print(f"  lce        {r['lce']:.4f}   loss-calibration error (lower is better)")
print(f"  loss_ratio {r['loss_ratio']:.3f}  expected / actual loss")
print("=" * 60)
pd.DataFrame({"account_id": val["account_id"], "p_default": p_val.round(6)}).to_csv(
    WORK / "baseline_validation_credit.csv", index=False)

# ── 5. Final model: every known snapshot (<= 2025-11-30) -> test snapshot 2026-05-31 ─────────────────────────────────
print(f"\nFinal model on all {len(df):,} rows, scoring test at {TEST_SNAP.date()}...")
test_ids = S.read_id_list(DATA / "credit_test_accounts.csv", "credit")
test = add_step8(features_at(test_ids, TEST_SNAP))
p_test, models = fit_predict(df, test)
print(f"  test accounts: {len(test):,} | current {segments(test)['current'].sum():,} | mean p {p_test.mean():.4f}")
sub = pd.DataFrame({"account_id": test["account_id"], "p_default": p_test.round(6)})
sub.to_csv(WORK / "credit_submission.csv", index=False)
S.read_submission_file(WORK / "credit_submission.csv", "credit", test_ids)
with open(WORK / "credit_model_v8.pkl", "wb") as fh:
    pickle.dump({"models": models, "features": FEATS, "params": PARAMS, "segment_rule": "dpd_now > 0 -> late"}, fh)
print(f"Wrote {WORK / 'credit_submission.csv'} ({len(sub):,} rows, validated) and credit_model_v8.pkl")
