"""
Score the NEW portfolio with the saved models — no training on the new data.
============================================================================
    python3 work/new_portfolio_predict.py NEW_DATA_DIR OUT_DIR

Credit: runs the step-8 feature code (via steps 4b -> 5 -> 7 -> 8) on NEW_DATA_DIR and scores the test accounts with
        work/credit_model_v8.pkl (trained on the original data only).
Fraud:  runs fraud steps 1-2 on NEW_DATA_DIR, but
          - there are no labels in the new data, so every new transaction is unlabelled;
          - category codes come from the ORIGINAL training period (work/fraud_category_maps.json), not re-learned,
            so the codes mean what the saved model learned;
          - merchant / category / country / device fraud rates use ORIGINAL labels only, with the same cutoff and
            7-day lag as step 3 (all new test transactions are on or after 2026-06-01);
        then scores with work/fraud_model.pkl.
Writes OUT_DIR/credit_submission.csv and OUT_DIR/fraud_submission.csv. Intermediate files go to OUT_DIR/_work.
"""
from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MAIN_WORK = ROOT / "work"
NEW_DATA, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
NEW_WORK = OUT / "_work"
NEW_WORK.mkdir(parents=True, exist_ok=True)

# every step script reads DS_DATA / DS_WORK through kit.data_dir() / kit.work_dir()
os.environ["DS_DATA"], os.environ["DS_WORK"] = str(NEW_DATA), str(NEW_WORK)
sys.path.insert(0, str(ROOT / "tools"))
import ds_scoring as S  # noqa: E402


def run_part(script: str, start: str | None = None, stop: str | None = None, replace: dict | None = None) -> dict:
    """Execute part of a step script (from `start` up to `stop`), with exact text replacements; return its namespace."""
    path = MAIN_WORK / script
    src = path.read_text()
    for old, new in (replace or {}).items():
        assert src.count(old) == 1, f"{script}: expected exactly one '{old[:50]}...'"
        src = src.replace(old, new)
    if stop:
        assert stop in src, f"{script}: marker '{stop}' not found"
        src = src.split(stop)[0]
    ns = {"__file__": str(path), "__name__": f"newp_{path.stem}"}
    exec(compile(src, str(path), "exec"), ns)
    return ns


# ── 1. Credit ────────────────────────────────────────────────────────────────────────────────────────────────────────
print("=== Credit: building features on the new portfolio ===")
ns4b = run_part("credit_step4b_crossaccount.py", stop="# ── Correlate with default label")
ns4b["cross"].to_parquet(NEW_WORK / "credit_cross_account.parquet", index=False)

ns8 = run_part("credit_step8_model.py", stop="# ── 3. Two models")
test_ids = S.read_id_list(NEW_DATA / "credit_test_accounts.csv", "credit")
test = ns8["add_step8"](ns8["features_at"](test_ids, ns8["TEST_SNAP"]))
cm = pickle.load(open(MAIN_WORK / "credit_model_v8.pkl", "rb"))
F = cm["features"]
late = (test["dpd_now"].fillna(0) > 0).to_numpy()
p = np.full(len(test), np.nan)
for seg, mask in (("current", ~late), ("late", late)):
    if mask.any():
        p[mask] = np.mean([m.predict_proba(test.loc[mask, F])[:, 1] for m in cm["models"][seg]], axis=0)
assert np.isfinite(p).all()
credit = pd.DataFrame({"account_id": test["account_id"], "p_default": np.clip(p, 0, 1).round(6)})
credit.to_csv(OUT / "credit_submission.csv", index=False)
S.read_submission_file(OUT / "credit_submission.csv", "credit", test_ids)
print(f"  credit: {len(credit):,} accounts, mean p {p.mean():.4f}")

# ── 2. Fraud ─────────────────────────────────────────────────────────────────────────────────────────────────────────
print("\n=== Fraud: building features on the new portfolio ===")
run_part("fraud_step1_base.py", replace={
    'labels   = kit.read(DATA, "fraud_train_labels")   # txn_id, is_fraud':
    'labels   = pd.DataFrame({"txn_id": pd.Series(dtype=str), "is_fraud": pd.Series(dtype=float)})  # new data: none'})

# use the ORIGINAL category codes and home country instead of re-learning them on the new data
vocab_src = (MAIN_WORK / "fraud_category_maps.json").as_posix()
step2_src = (MAIN_WORK / "fraud_step2_features.py").read_text()
a = step2_src.index("fit_rows = tx[")
b = step2_src.index("\n", step2_src.index("VOCAB_PATH.write_text("))
run_part("fraud_step2_features.py", replace={step2_src[a:b]: (
    f"_saved = json.loads(Path({vocab_src!r}).read_text())\n"
    "vocab, home_country = _saved['codes'], _saved['home_country']\n"
    "print(f'  using original category codes; home country {home_country}')")})

print("Label-rate features from the ORIGINAL labels...")
ns3 = run_part("fraud_step3_model.py", stop="# ── 2. Local check")     # DS_WORK points at NEW_WORK here
os.environ["DS_WORK"] = str(MAIN_WORK)
keys = ["txn_id", "ts", "merchant_id", "category", "country", "device_id", "is_fraud"]
main_lab = pd.read_parquet(MAIN_WORK / "fraud_features.parquet", columns=keys)
main_lab = main_lab[main_lab["is_fraud"].notna()]
label_cutoff = main_lab["ts"].max().floor("D") + pd.Timedelta(days=1)            # 2026-06-01, as in step 3
new_tx = ns3["tx"]
both = pd.concat([main_lab.assign(_new=False), new_tx.assign(_new=True, is_fraud=np.nan)], ignore_index=True)
both["day"] = both["ts"].dt.floor("D")
for key, name in ns3["RATE_KEYS"].items():
    new_tx[name] = ns3["target_rates"](both, key, label_cutoff)[both["_new"].to_numpy()]

sys.path.insert(0, str(MAIN_WORK))
from fraud_rules import tap_count_1h, MIN_TAPS, RULE_BASE, RULE_SPAN, AMT_CAP  # noqa: E402

new_tx["tap_1h"] = tap_count_1h(new_tx)                 # on the full history (strict past), before taking test rows
fm = pickle.load(open(MAIN_WORK / "fraud_model.pkl", "rb"))
tids = S.read_id_list(NEW_DATA / "fraud_test_ids.csv", "fraud")
ft = new_tx.set_index("txn_id").loc[tids]
pf = fm["model"].predict_proba(ft[fm["features"]])[:, 1]
if fm["ranking"] == "p_fraud x amount":
    v = pf * ft["amount_kwd"].to_numpy()
    pf = v / (v + 1)                                     # row-wise map to [0, 1]; never rescale across the file
fired = (ft["channel"].to_numpy() == "contactless") & (ft["tap_1h"].to_numpy() >= MIN_TAPS)
amt = np.minimum(ft["amount_kwd"].to_numpy(dtype=float), AMT_CAP) / AMT_CAP
score = np.clip(np.maximum(pf, np.where(fired, RULE_BASE + RULE_SPAN * amt, 0.0)), 0, 1)
fraud = pd.DataFrame({"txn_id": tids, "p_fraud": np.round(score, 8)})
fraud.to_csv(OUT / "fraud_submission.csv", index=False)
S.read_submission_file(OUT / "fraud_submission.csv", "fraud", tids)
K = int(0.005 * len(score))
top = np.argsort(-score, kind="stable")[:K]
print(f"  fraud: {len(fraud):,} transactions, mean p {pf.mean():.5f} | burst rule fired on {fired.sum():,} "
      f"| alerts K={K}: {fired[top].sum():,} from the rule, {K - fired[top].sum():,} from the model")
print(f"\nWrote {OUT / 'credit_submission.csv'} and {OUT / 'fraud_submission.csv'}")
