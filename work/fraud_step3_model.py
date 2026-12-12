"""
Fraud Model — Step 3: label-based features + XGBoost + official local score
============================================================================
1. Label-derived features (merchant / category / country / device fraud rates), point-in-time:
   a row at time T may only use labels of transactions before min(T - LABEL_LAG_DAYS, label_cutoff).
   label_cutoff = FRAUD_VALIDATION_START for the local check, end of labels for the final submission,
   so validation rows see exactly what test rows will see: no labels from their own period.
2. XGBoost trained on labelled transactions before FRAUD_VALIDATION_START (2026-03-01).
3. Scored with kit.fraud_validation() (net KWD saved in the top 0.5%).
   The metric pays the AMOUNT of each fraud caught, so the submitted score is p_fraud × amount (expected KWD saved).
4. Refit on all labelled transactions and write work/fraud_submission.csv.

Run: python3 work/fraud_step3_model.py   (after fraud_step2_features.py)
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

DATA = kit.data_dir()
WORK = kit.work_dir()

VAL_START = pd.Timestamp(kit.FRAUD_VALIDATION_START)   # 2026-03-01
LABEL_LAG_DAYS = 7          # assume a fraud label is confirmed within a week; earlier labels only
PRIOR_STRENGTH = 50         # smoothing alpha for target rates (pseudo-count at the global rate)
SEED = 42
USE_CLOCK_FEATURES = True   # same second-of-hour repeats at new merchants (see step 2); likely a synthetic artifact

print("Loading features...")
tx = pd.read_parquet(WORK / "fraud_features.parquet")
tx["day"] = tx["ts"].dt.floor("D")
labelled_end = tx.loc[tx["is_fraud"].notna(), "ts"].max().floor("D") + pd.Timedelta(days=1)   # 2026-06-01


# ── 1. Point-in-time target encodings ────────────────────────────────────────────────────────────────────────────────
def target_rates(df: pd.DataFrame, key: str, label_cutoff: pd.Timestamp) -> np.ndarray:
    """Smoothed fraud rate of `key`, using labels of transactions with day < min(row day - lag, label_cutoff)."""
    lab = df[df["is_fraud"].notna() & (df["ts"] < label_cutoff)]
    prior = lab["is_fraud"].mean()
    daily = lab.groupby([key, "day"])["is_fraud"].agg(["sum", "count"]).reset_index()
    daily = daily.sort_values([key, "day"])
    daily[["cf", "cn"]] = daily.groupby(key)[["sum", "count"]].cumsum()
    # cumulative counts are "as of the end of `day`"; a row may use them if day < its usable day
    daily["avail"] = daily["day"] + pd.Timedelta(days=1)
    q = pd.DataFrame({key: df[key].to_numpy(),
                      "usable": (df["day"] - pd.Timedelta(days=LABEL_LAG_DAYS)).clip(upper=label_cutoff).to_numpy(),
                      "i": np.arange(len(df))})
    q = q[q[key].notna()].sort_values("usable")
    daily = daily.sort_values("avail")
    m = pd.merge_asof(q, daily[[key, "avail", "cf", "cn"]], left_on="usable", right_on="avail", by=key,
                      direction="backward", allow_exact_matches=True)
    cf, cn = m["cf"].fillna(0).to_numpy(), m["cn"].fillna(0).to_numpy()
    out = np.full(len(df), prior)
    out[m["i"].to_numpy()] = (cf + PRIOR_STRENGTH * prior) / (cn + PRIOR_STRENGTH)
    return out


RATE_KEYS = {c: f"{c.removesuffix('_id')}_fraud_rate" for c in ["merchant_id", "category", "country", "device_id"]}


def add_label_features(df: pd.DataFrame, label_cutoff: pd.Timestamp) -> pd.DataFrame:
    df = df.copy()
    for key, name in RATE_KEYS.items():
        df[name] = target_rates(df, key, label_cutoff)
    return df


LABEL_FEATS = list(RATE_KEYS.values())
BASE_FEATS = [
    "amount_kwd", "log_amount", "hour", "dayofweek", "is_weekend", "is_night",
    "channel_c", "category_c", "country_c", "is_foreign",
    "cnt_10m", "cnt_1h", "cnt_24h", "cnt_7d", "sum_10m", "sum_1h", "sum_24h", "sum_7d",
    "is_foreign_1h", "is_foreign_24h", "is_new_country_1h", "is_new_country_24h",
    "is_new_device_1h", "is_new_device_24h", "is_new_merchant_1h", "is_new_merchant_24h",
    "is_new_merchant", "is_new_country", "is_new_channel", "is_new_category", "is_new_device",
    "amount_z_score", "amount_ratio_mean", "amount_pct_max", "is_round_amount",
    "acct_n_prev", "acct_age_days", "secs_since_prev", "acct_foreign_share",
    "dev_n_accounts", "dev_n_prev",
    "merch_n_prev", "merch_n_accounts", "merch_amt_ratio", "merch_cnt_7d", "country_n_prev",
]
CLOCK_FEATS = ["soh_match_7d", "soh_match_30d", "soh_match_diffmerch_7d", "soh_match_diffmerch_30d"]
FEATS = BASE_FEATS + LABEL_FEATS + (CLOCK_FEATS if USE_CLOCK_FEATURES else [])

PARAMS = dict(
    n_estimators=600, learning_rate=0.03, max_depth=6, min_child_weight=2,
    subsample=0.8, colsample_bytree=0.7, reg_lambda=2.0,
    tree_method="hist", eval_metric="aucpr", random_state=SEED, n_jobs=-1,
)


def fit(train: pd.DataFrame) -> xgb.XGBClassifier:
    y = train["is_fraud"].astype(int)
    m = xgb.XGBClassifier(**PARAMS, scale_pos_weight=5.0)
    m.fit(train[FEATS], y, verbose=False)
    return m


# ── 2. Local check: train < 2026-03-01, score Mar–May 2026 ───────────────────────────────────────────────────────────
print("Building label features for the local check (labels before 2026-03-01 only)...")
tv = add_label_features(tx, VAL_START)
train = tv[tv["is_fraud"].notna() & (tv["ts"] < VAL_START)]
val = tv[tv["is_fraud"].notna() & (tv["ts"] >= VAL_START)]
print(f"  train {len(train):,} rows ({int(train.is_fraud.sum())} fraud) | val {len(val):,} rows ({int(val.is_fraud.sum())} fraud)")

model = fit(train)
p_val = model.predict_proba(val[FEATS])[:, 1]

truth = kit.fraud_validation(DATA)
assert set(truth.ids) == set(val["txn_id"]), "validation rows differ from kit.fraud_validation()"
amt_val = val["amount_kwd"].to_numpy()
variants = {"p_fraud": p_val, "p_fraud x amount": p_val * amt_val}
print("\nLocal check (kit.fraud_validation, top 0.5% flagged):")
results = {}
for name, s in variants.items():
    r = S.score_fraud(truth, dict(zip(val["txn_id"], s)))
    results[name] = r
    print(f"  {name:18s} score {r['score']:.4f} | caught {r['caught']:.0f}/{r['fraud']:.0f} in top {r['alerts']} "
          f"| net {r['net_kwd']:,.0f} of perfect {r['perfect_net_kwd']:,.0f} KWD | AP {r['ap']:.3f}")
best = max(results, key=lambda k: results[k]["score"])
print(f"\n  → Best: {best} = {results[best]['score']:.4f}  (target > 0.941)")

imp = pd.Series(model.feature_importances_, index=FEATS).sort_values(ascending=False)
print("\nTop 15 features (gain-based importance):")
for f, v in imp.head(15).items():
    print(f"  {f:24s} {v:.4f}")

# ── 3. Final model: all labels (through 2026-05-31) → test Jun–Nov 2026 ─────────────────────────────────────────────
print("\nRefitting on all labelled transactions for the submission...")
tf = add_label_features(tx, labelled_end)
final = fit(tf[tf["is_fraud"].notna()])
test_ids = S.read_id_list(DATA / "fraud_test_ids.csv", "fraud")
test = tf.set_index("txn_id").loc[test_ids]
p_test = final.predict_proba(test[FEATS])[:, 1]
score_test = p_test * test["amount_kwd"].to_numpy() if best == "p_fraud x amount" else p_test
# the file must hold values in [0, 1]; the scorer only uses the ranking, so a monotone rescale changes nothing
score_test = score_test / score_test.max()
sub = pd.DataFrame({"txn_id": test_ids, "p_fraud": np.round(score_test, 8)})
sub.to_csv(WORK / "fraud_submission.csv", index=False)
S.read_submission_file(WORK / "fraud_submission.csv", "fraud", test_ids)
with open(WORK / "fraud_model.pkl", "wb") as fh:
    pickle.dump({"model": final, "features": FEATS, "ranking": best, "params": PARAMS}, fh)
print(f"Wrote {WORK / 'fraud_submission.csv'} ({len(sub):,} rows) and fraud_model.pkl")
