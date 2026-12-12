"""
Fraud Feature Engineering — Step 2: label-free, point-in-time features
=======================================================================
Every feature for a transaction uses ONLY that transaction's own fields and
transactions strictly earlier in time (ts < current ts). Transactions with the
exact same timestamp are treated as "not yet seen" (strict past).

No labels are used here. Label-derived features (merchant / category / country
fraud rates) depend on which labels are known at scoring time, so they are built
in step 3 with an explicit label cutoff.

Features
  Account velocity     cnt_/sum_ in past 10m, 1h, 24h, 7d; secs_since_prev; acct_n_prev; acct_age_days
  Amount anomaly       amount_z_score, amount_ratio_mean, amount_pct_max, is_round_amount, log_amount
  Novelty (account)    is_new_merchant, is_new_country, is_new_device, is_new_channel, is_new_category
  Burst signals        foreign/new-country/new-device/new-merchant counts in past 24h
  Foreign              is_foreign (country != home country, learned from data), acct_foreign_share (prior share of foreign txns)
  Device               dev_n_accounts (distinct accounts on device so far), dev_n_prev
  Merchant             merch_n_prev, merch_n_accounts, merch_amt_ratio, merch_cnt_7d
  Country              country_n_prev (global prior volume — rarity)
  Time                 hour, dayofweek, is_weekend, is_night
  Categorical (codes)  channel_c, category_c, country_c — fixed codes from the training period,
                       saved to work/fraud_category_maps.json; unseen values → -1

Output: work/fraud_features.parquet
Run:    python3 work/fraud_step2_features.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import kit

WORK = kit.work_dir()

print("Loading base table...")
tx = pd.read_parquet(WORK / "fraud_base.parquet")
print(f"  {len(tx):,} rows  |  {tx['is_fraud'].notna().sum():,} labelled")
print(f"  date range: {tx['ts'].min().date()} → {tx['ts'].max().date()}")

tsec = tx["ts"].astype("int64").to_numpy() // 1_000_000_000
tx["tsec"] = tsec

# ── 0. Category vocabularies, learned from the training period only (nothing typed in by hand) ──────────────────────
# Each category value gets a fixed integer code, ordered by how often it appears before FRAUD_VALIDATION_START.
# Values never seen in that period map to -1, so a new dataset with extra or missing values cannot shift the codes.
CAT_COLS = ["channel", "category", "country"]
VOCAB_PATH = WORK / "fraud_category_maps.json"
fit_rows = tx[tx["ts"] < pd.Timestamp(kit.FRAUD_VALIDATION_START)]
vocab = {c: {str(v): i for i, v in enumerate(fit_rows[c].value_counts().index)} for c in CAT_COLS}
home_country = fit_rows["country"].mode()[0]          # the bank's home market = most common transaction country
VOCAB_PATH.write_text(json.dumps({"home_country": home_country, "codes": vocab}, indent=1))
print(f"  home country (most common in training period): {home_country}")
print("  vocab sizes: " + ", ".join(f"{c}={len(v)}" for c, v in vocab.items()) + f"  → {VOCAB_PATH.name}")

tx["is_foreign"] = (tx["country"] != home_country).astype(np.int8)


def group_windows(df: pd.DataFrame, key: str, windows: dict[str, int], value_cols: list[str]) -> dict[str, np.ndarray]:
    """For each row: count of rows with the same `key` in [ts - w, ts) and sums of value_cols over the same window.
    Strict past: rows at exactly the same ts are excluded. Returns arrays aligned to df's current row order."""
    order = np.lexsort((df["tsec"].to_numpy(), df[key].astype("category").cat.codes.to_numpy()))
    codes = df[key].astype("category").cat.codes.to_numpy()[order].astype(np.int64)
    t = df["tsec"].to_numpy()[order]
    # one monotone key: group code * big + time; every window is clamped to its own group's first row
    big = np.int64(t.max() - t.min() + 1)
    k = codes * big + (t - t.min())
    gstart = np.searchsorted(k, codes * big, side="left")         # first row of this group
    hi = np.searchsorted(k, k, side="left")                       # first row at this exact ts → strict past ends here
    csum = {c: np.concatenate([[0.0], np.cumsum(df[c].to_numpy(dtype=float)[order])]) for c in value_cols}
    out = {}
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    for name, w in windows.items():
        lo = np.maximum(np.searchsorted(k, k - w, side="left"), gstart)
        out[f"cnt_{name}"] = (hi - lo)[inv]
        for c in value_cols:
            out[f"{c}_{name}"] = (csum[c][hi] - csum[c][lo])[inv]
    return out


# ── 1. Novelty flags: first time this account sees X (strict past; ties count as new) ──────────────────────────────
print("Novelty flags...")
tx = tx.sort_values(["account_id", "ts", "txn_id"]).reset_index(drop=True)


def first_seen(df, cols):
    # first row of the (cols) pair in time order; rows tied with that first one are also new
    first_t = df.groupby(cols, dropna=False)["tsec"].transform("min")
    return (df["tsec"] == first_t).astype(np.int8)


tx["is_new_merchant"] = first_seen(tx, ["account_id", "merchant_id"])
tx["is_new_country"] = first_seen(tx, ["account_id", "country"])
tx["is_new_channel"] = first_seen(tx, ["account_id", "channel"])
tx["is_new_category"] = first_seen(tx, ["account_id", "category"])
tx["is_new_device"] = np.where(tx["device_id"].isna(), 0, first_seen(tx, ["account_id", "device_id"])).astype(np.int8)

# ── 2. Account velocity + burst counts ────────────────────────────────────────────────────────────────────────────
print("Account velocity...")
tx["one"] = 1.0
win = {"10m": 600, "1h": 3600, "24h": 86400, "7d": 7 * 86400}
burst_cols = ["amount_kwd", "is_foreign", "is_new_country", "is_new_device", "is_new_merchant"]
v = group_windows(tx, "account_id", win, burst_cols)
for name in win:
    tx[f"cnt_{name}"] = v[f"cnt_{name}"]
    tx[f"sum_{name}"] = v[f"amount_kwd_{name}"]
for c in ["is_foreign", "is_new_country", "is_new_device", "is_new_merchant"]:
    tx[f"{c}_1h"] = v[f"{c}_1h"]
    tx[f"{c}_24h"] = v[f"{c}_24h"]

# ── 3. Account history: expanding stats over strictly earlier txns ────────────────────────────────────────────────
print("Account history / amount anomaly...")
g = tx.groupby("account_id", sort=False)
t = tx["tsec"]
# strict past with ties: n_prev = rows of this account with ts < current ts (a row tied with earlier ones does not
# see them), so the history window is [account start, account start + n_prev).
pos = g.cumcount().to_numpy()
n_prev = pos - tx.groupby(["account_id", "tsec"], sort=False).cumcount().to_numpy()
start = (np.arange(len(tx)) - pos)                                                                # row idx of acct start
amt = tx["amount_kwd"].to_numpy(dtype=float)
c1 = np.concatenate([[0.0], np.cumsum(amt)])
c2 = np.concatenate([[0.0], np.cumsum(amt ** 2)])
cf = np.concatenate([[0.0], np.cumsum(tx["is_foreign"].to_numpy(dtype=float))])
endp = start + n_prev
s1 = c1[endp] - c1[start]
s2 = c2[endp] - c2[start]
sf = cf[endp] - cf[start]
with np.errstate(divide="ignore", invalid="ignore"):
    mean = np.where(n_prev > 0, s1 / n_prev, np.nan)
    var = np.where(n_prev > 1, (s2 - n_prev * mean ** 2) / (n_prev - 1), np.nan)
    std = np.sqrt(np.clip(var, 0, None))
    tx["amount_z_score"] = np.where(std > 0, (amt - mean) / std, np.nan)
    tx["amount_ratio_mean"] = amt / mean
    tx["acct_foreign_share"] = np.where(n_prev > 0, sf / n_prev, np.nan)
tx["acct_n_prev"] = n_prev
# running max of strictly earlier amounts
prev_max = g["amount_kwd"].transform(lambda s: s.cummax().shift(1)).to_numpy()
tx["amount_pct_max"] = amt / prev_max
prev_t = g["tsec"].shift(1)
tx["secs_since_prev"] = (t - prev_t).to_numpy()
tx["acct_age_days"] = ((t - g["tsec"].transform("min")) / 86400).to_numpy()
tx["is_round_amount"] = ((np.round(amt, 3) % 1) == 0).astype(np.int8)
tx["log_amount"] = np.log1p(amt)

# ── 3b. Clock-pattern features ───────────────────────────────────────────────────────────────────────────────────────
# Fraud runs in this data repeat the same minutes:seconds past the hour across txns days apart, each at a new
# merchant. Legit recurring payments also repeat mm:ss but at the SAME merchant. Count earlier txns on this account
# with the same second-of-hour, and how many of those were at a different merchant. (Likely a synthetic-data artifact:
# step 3 can switch these off with USE_CLOCK_FEATURES = False.)
print("Clock-pattern features...")
tx["soh"] = (tx["tsec"] % 3600).astype(np.int64)
tx["acct_soh"] = tx["account_id"] + "|" + tx["soh"].astype(str)
tx["acct_soh_m"] = tx["acct_soh"] + "|" + tx["merchant_id"].astype(str)
cw = {"7d": 7 * 86400, "30d": 30 * 86400}
same = group_windows(tx, "acct_soh", cw, [])
same_m = group_windows(tx, "acct_soh_m", cw, [])
for k in cw:
    tx[f"soh_match_{k}"] = same[f"cnt_{k}"]
    tx[f"soh_match_diffmerch_{k}"] = same[f"cnt_{k}"] - same_m[f"cnt_{k}"]
tx = tx.drop(columns=["soh", "acct_soh", "acct_soh_m"])

# ── 4. Device features: distinct accounts seen on this device so far ────────────────────────────────────────────────
print("Device features...")
d = tx[tx["device_id"].notna()][["device_id", "account_id", "tsec"]].copy()
d = d.sort_values(["device_id", "tsec"])
pair_first = d.groupby(["device_id", "account_id"])["tsec"].transform("min")
d["new_pair_t"] = np.where(d["tsec"] == pair_first, d["tsec"], np.nan)
# distinct accounts whose first use of the device is <= current ts (includes the current account)
firsts = d.dropna(subset=["new_pair_t"]).drop_duplicates(["device_id", "account_id"])[["device_id", "new_pair_t"]]
firsts = firsts.sort_values(["device_id", "new_pair_t"])
firsts["k"] = firsts.groupby("device_id").cumcount() + 1
firsts = firsts.groupby(["device_id", "new_pair_t"])["k"].max().reset_index()
firsts["new_pair_t"] = firsts["new_pair_t"].astype(np.int64)
d = d.reset_index().sort_values("tsec")
firsts = firsts.sort_values("new_pair_t")
d = pd.merge_asof(d, firsts, left_on="tsec", right_on="new_pair_t", by="device_id", direction="backward")
dev_nacc = pd.Series(d["k"].to_numpy(), index=d["index"])
tx["dev_n_accounts"] = dev_nacc.reindex(tx.index).fillna(0).to_numpy()
dv = group_windows(tx[tx["device_id"].notna()], "device_id", {"all": 10 ** 10}, [])
tx["dev_n_prev"] = 0
tx.loc[tx["device_id"].notna(), "dev_n_prev"] = dv["cnt_all"]

# ── 5. Merchant + country features (global, label-free) ─────────────────────────────────────────────────────────────
print("Merchant / country features...")
mv = group_windows(tx, "merchant_id", {"all": 10 ** 10, "7d": 7 * 86400}, ["amount_kwd"])
tx["merch_n_prev"] = mv["cnt_all"]
tx["merch_cnt_7d"] = mv["cnt_7d"]
with np.errstate(divide="ignore", invalid="ignore"):
    tx["merch_amt_ratio"] = amt / (mv["amount_kwd_all"] / mv["cnt_all"])
# distinct accounts at merchant so far
fm = tx.groupby(["merchant_id", "account_id"])["tsec"].min().reset_index().sort_values(["merchant_id", "tsec"])
fm["k"] = fm.groupby("merchant_id").cumcount() + 1
fm = fm.groupby(["merchant_id", "tsec"])["k"].max().reset_index().rename(columns={"tsec": "ft"}).sort_values("ft")
tmp = tx[["merchant_id", "tsec"]].reset_index().sort_values("tsec")
tmp = pd.merge_asof(tmp, fm, left_on="tsec", right_on="ft", by="merchant_id", direction="backward")
tx["merch_n_accounts"] = pd.Series(tmp["k"].to_numpy(), index=tmp["index"]).reindex(tx.index).to_numpy()
cv = group_windows(tx, "country", {"all": 10 ** 10}, [])
tx["country_n_prev"] = cv["cnt_all"]

# ── 6. Categorical codes from the saved vocabularies (unseen value → -1) ────────────────────────────────────────────
for c in CAT_COLS:
    tx[f"{c}_c"] = tx[c].astype(str).map(vocab[c]).fillna(-1).astype(np.int16)
    unseen = (tx[f"{c}_c"] == -1).sum()
    if unseen:
        print(f"  {c}: {unseen:,} rows with a value not seen in the training period → code -1")

tx = tx.drop(columns=["one"])

# ── 7. Sanity checks ─────────────────────────────────────────────────────────────────────────────────────────────────
assert tx["txn_id"].is_unique
first = tx.groupby("account_id").head(1)
assert (first["cnt_7d"] == 0).all() and (first["acct_n_prev"] == 0).all(), "first txn of an account must have no history"
assert (tx[[c for c in tx.columns if c.startswith("soh_match")]] >= 0).all().all(), "window counts must be >= 0"
mfirst = tx.sort_values(["merchant_id", "tsec"]).groupby("merchant_id").head(1)
assert (mfirst["merch_n_prev"] == 0).all(), "first txn of a merchant must have no merchant history"

labelled = tx[tx["is_fraud"].notna()]
feat_cols = ["cnt_1h", "cnt_24h", "amount_z_score", "amount_ratio_mean", "is_foreign", "is_new_country",
             "is_new_device", "is_new_merchant", "is_new_country_24h", "dev_n_accounts", "acct_foreign_share",
             "merch_n_accounts", "is_night", "soh_match_diffmerch_7d", "soh_match_diffmerch_30d"]
print("\nCorrelations with is_fraud (labelled rows):")
for col in feat_cols:
    print(f"  {col:24s}  {labelled[col].corr(labelled['is_fraud']):+.4f}")

out = WORK / "fraud_features.parquet"
tx.to_parquet(out, index=False)
print(f"\nSaved {len(tx):,} rows × {len(tx.columns)} cols → {out}")
