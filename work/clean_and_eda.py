"""
Data cleaning, audit, and EDA for Gulf Bank Datathon.
Run from the kit root:  python3 work/clean_and_eda.py

Outputs
-------
- Printed audit report to stdout
- Plots saved to work/eda_plots/
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import kit  # noqa: E402

DATA = kit.data_dir()
PLOTS = ROOT / "work" / "eda_plots"
PLOTS.mkdir(parents=True, exist_ok=True)

SEP = "=" * 70


def section(title: str) -> None:
    print(f"\n{SEP}\n  {title}\n{SEP}")


def save(fig, name: str) -> None:
    p = PLOTS / name
    fig.savefig(p, bbox_inches="tight", dpi=120)
    plt.close(fig)
    print(f"  → saved {p}")


# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD
# ─────────────────────────────────────────────────────────────────────────────
section("1. LOADING DATA")

customers     = kit.read(DATA, "customers")
accounts      = kit.read(DATA, "accounts",       parse_dates=["open_date"])
am            = kit.read(DATA, "account_months", parse_dates=["month_end"])
cm            = kit.read(DATA, "customer_months",parse_dates=["month_end"])
tx            = kit.read(DATA, "transactions",   parse_dates=["ts"])
merchants     = kit.read(DATA, "merchants")
fraud_labels  = kit.read(DATA, "fraud_train_labels")

for name, df in [("customers", customers), ("accounts", accounts),
                 ("account_months", am), ("customer_months", cm),
                 ("transactions", tx), ("merchants", merchants),
                 ("fraud_train_labels", fraud_labels)]:
    print(f"  {name:20s}  {len(df):>10,} rows  x  {df.shape[1]} cols")


# ─────────────────────────────────────────────────────────────────────────────
# 2. SCHEMA & DTYPES
# ─────────────────────────────────────────────────────────────────────────────
section("2. SCHEMA & DTYPES")

for name, df in [("customers", customers), ("accounts", accounts),
                 ("account_months", am), ("customer_months", cm),
                 ("transactions", tx), ("merchants", merchants),
                 ("fraud_train_labels", fraud_labels)]:
    print(f"\n  [{name}]")
    for col in df.columns:
        print(f"    {col:30s}  {str(df[col].dtype):12s}  nunique={df[col].nunique():,}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. MISSING VALUES
# ─────────────────────────────────────────────────────────────────────────────
section("3. MISSING VALUES")

for name, df in [("customers", customers), ("accounts", accounts),
                 ("account_months", am), ("customer_months", cm),
                 ("transactions", tx), ("merchants", merchants),
                 ("fraud_train_labels", fraud_labels)]:
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if missing.empty:
        print(f"  {name:20s}  → no missing values")
    else:
        print(f"\n  [{name}]")
        for col, n in missing.items():
            pct = 100 * n / len(df)
            print(f"    {col:30s}  {n:>8,}  ({pct:5.1f}%)")


# ─────────────────────────────────────────────────────────────────────────────
# 4. DUPLICATE IDS
# ─────────────────────────────────────────────────────────────────────────────
section("4. DUPLICATE KEY CHECK")

checks = [
    ("customers",      customers,  "customer_id"),
    ("accounts",       accounts,   "account_id"),
    ("transactions",   tx,         "txn_id"),
    ("merchants",      merchants,  "merchant_id"),
    ("fraud_labels",   fraud_labels, "txn_id"),
]
for name, df, key in checks:
    dupes = df[key].duplicated().sum()
    status = "OK" if dupes == 0 else f"WARNING: {dupes:,} duplicates"
    print(f"  {name:20s}  [{key}]  → {status}")

# account_months: grain = account_id x month_end
dupes_am = am.duplicated(subset=["account_id", "month_end"]).sum()
print(f"  {'account_months':20s}  [account_id x month_end]  → {'OK' if dupes_am == 0 else f'WARNING: {dupes_am:,} duplicates'}")

dupes_cm = cm.duplicated(subset=["customer_id", "month_end"]).sum()
print(f"  {'customer_months':20s}  [customer_id x month_end]  → {'OK' if dupes_cm == 0 else f'WARNING: {dupes_cm:,} duplicates'}")


# ─────────────────────────────────────────────────────────────────────────────
# 5. JOIN INTEGRITY
# ─────────────────────────────────────────────────────────────────────────────
section("5. JOIN INTEGRITY")

# accounts → customers
orphan_accounts = ~accounts["customer_id"].isin(customers["customer_id"])
print(f"  Accounts with no matching customer:   {orphan_accounts.sum():,}")

# account_months → accounts
orphan_am = ~am["account_id"].isin(accounts["account_id"])
print(f"  account_months with no matching account:  {orphan_am.sum():,}")

# customer_months → customers
orphan_cm = ~cm["customer_id"].isin(customers["customer_id"])
print(f"  customer_months with no matching customer: {orphan_cm.sum():,}")

# transactions → accounts
orphan_tx = ~tx["account_id"].isin(accounts["account_id"])
print(f"  Transactions with no matching account: {orphan_tx.sum():,}")

# transactions → merchants
orphan_merch = ~tx["merchant_id"].isin(merchants["merchant_id"])
print(f"  Transactions with unknown merchant:   {orphan_merch.sum():,}")

# fraud_labels → transactions
orphan_fl = ~fraud_labels["txn_id"].isin(tx["txn_id"])
print(f"  Fraud labels with no matching txn:    {orphan_fl.sum():,}")


# ─────────────────────────────────────────────────────────────────────────────
# 6. DATE RANGES
# ─────────────────────────────────────────────────────────────────────────────
section("6. DATE RANGES")

print(f"  account_months:   {am['month_end'].min().date()}  →  {am['month_end'].max().date()}  ({am['month_end'].nunique()} month-ends)")
print(f"  customer_months:  {cm['month_end'].min().date()}  →  {cm['month_end'].max().date()}")
print(f"  transactions:     {tx['ts'].min()}  →  {tx['ts'].max()}")
print(f"  accounts opened:  {accounts['open_date'].min().date()}  →  {accounts['open_date'].max().date()}")


# ─────────────────────────────────────────────────────────────────────────────
# 7. VALUE RANGE CHECKS
# ─────────────────────────────────────────────────────────────────────────────
section("7. VALUE RANGE CHECKS")

print("\n  [account_months — DPD]")
print(f"    min={am['dpd'].min()}, max={am['dpd'].max()}, values: {sorted(am['dpd'].dropna().unique()[:20].tolist())}")

print("\n  [account_months — balance/due/paid]")
for col in ["balance", "due", "paid"]:
    neg = (am[col] < 0).sum()
    print(f"    {col}: min={am[col].min():.2f}, max={am[col].max():.2f}, negatives={neg:,}")

print("\n  [transactions — amount_kwd]")
neg_tx = (tx["amount_kwd"] < 0).sum()
print(f"    min={tx['amount_kwd'].min():.3f}, max={tx['amount_kwd'].max():.3f}, negatives={neg_tx:,}")

print("\n  [customers — monthly_salary]")
neg_sal = (customers["monthly_salary"] < 0).sum()
print(f"    min={customers['monthly_salary'].min():.2f}, max={customers['monthly_salary'].max():.2f}, negatives={neg_sal:,}, zeros={(customers['monthly_salary'] == 0).sum():,}")

print("\n  [accounts — products]")
print(f"    {accounts['product'].value_counts().to_dict()}")

print("\n  [transactions — channels]")
print(f"    {tx['channel'].value_counts().to_dict()}")

print("\n  [customers — employer_type]")
print(f"    {customers['employer_type'].value_counts().to_dict()}")

print("\n  [customers — segment]")
print(f"    {customers['segment'].value_counts().to_dict()}")

print("\n  [merchants — category (top 15)]")
print(f"    {merchants['category'].value_counts().head(15).to_dict()}")


# ─────────────────────────────────────────────────────────────────────────────
# 8. FRAUD LABEL STATS
# ─────────────────────────────────────────────────────────────────────────────
section("8. FRAUD LABEL STATS")

fraud_rate = fraud_labels["is_fraud"].mean()
n_fraud = fraud_labels["is_fraud"].sum()
print(f"  Total labelled transactions: {len(fraud_labels):,}")
print(f"  Fraud count:                 {n_fraud:,}")
print(f"  Fraud rate:                  {fraud_rate:.4%}")
print(f"  Imbalance ratio (neg:pos):   {(1 - fraud_rate) / fraud_rate:.0f}:1")

# fraud by channel
fl_tx = fraud_labels.merge(tx[["txn_id", "channel", "country", "amount_kwd", "ts", "merchant_id"]], on="txn_id")
print("\n  Fraud rate by channel:")
print(fl_tx.groupby("channel")["is_fraud"].agg(["sum", "mean", "count"]).rename(columns={"sum": "fraud", "mean": "rate", "count": "total"}).to_string())

print("\n  Fraud rate by country (top 10 by fraud count):")
by_country = fl_tx.groupby("country")["is_fraud"].agg(["sum", "mean", "count"]).rename(columns={"sum": "fraud", "mean": "rate", "count": "total"})
print(by_country.sort_values("fraud", ascending=False).head(10).to_string())

print(f"\n  Fraud amount stats (KWD):")
print(fl_tx[fl_tx["is_fraud"] == 1]["amount_kwd"].describe().to_string())
print(f"  Legit amount stats (KWD):")
print(fl_tx[fl_tx["is_fraud"] == 0]["amount_kwd"].describe().to_string())


# ─────────────────────────────────────────────────────────────────────────────
# 9. CREDIT LABEL STATS
# ─────────────────────────────────────────────────────────────────────────────
section("9. CREDIT LABEL STATS (local validation snapshot)")

months = sorted(am["month_end"].unique())
print(f"  Using last 3 available snapshots: {[str(m.date()) for m in months[-3:]]}")

try:
    labels = kit.credit_labels(DATA, [str(m.date()) for m in months[-3:]], am=am[["account_id", "month_end", "balance", "dpd"]])
    print(f"\n  Default rates by snapshot:")
    print(labels.groupby("snapshot")["default_6m"].agg(["size", "sum", "mean"]).rename(columns={"size": "accounts", "sum": "defaults", "mean": "rate"}).to_string())
except Exception as e:
    print(f"  Could not build labels yet: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# 10. PLOTS
# ─────────────────────────────────────────────────────────────────────────────
section("10. SAVING PLOTS")

# --- Plot 1: DPD distribution ---
fig, ax = plt.subplots(figsize=(8, 4))
dpd_counts = am["dpd"].value_counts().sort_index()
dpd_counts[dpd_counts.index <= 180].plot(kind="bar", ax=ax, color="steelblue", edgecolor="white")
ax.set_title("DPD Distribution (account_months)")
ax.set_xlabel("Days Past Due")
ax.set_ylabel("Count")
ax.tick_params(axis="x", rotation=45)
fig.tight_layout()
save(fig, "01_dpd_distribution.png")

# --- Plot 2: Default rate by snapshot ---
try:
    all_snapshots = [str(m.date()) for m in months[6:-6]]  # snapshots with known outcomes
    lab_all = kit.credit_labels(DATA, all_snapshots, am=am[["account_id", "month_end", "balance", "dpd"]])
    dr = lab_all.groupby("snapshot")["default_6m"].mean()
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(dr.index, dr.values, marker="o", color="firebrick")
    ax.set_title("6-Month Default Rate by Snapshot")
    ax.set_xlabel("Snapshot Date")
    ax.set_ylabel("Default Rate")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    save(fig, "02_default_rate_by_snapshot.png")
except Exception as e:
    print(f"  Skipped default rate plot: {e}")

# --- Plot 3: Transaction amount by fraud/legit ---
fig, ax = plt.subplots(figsize=(8, 4))
legit_amt = fl_tx[fl_tx["is_fraud"] == 0]["amount_kwd"].clip(0, 500)
fraud_amt = fl_tx[fl_tx["is_fraud"] == 1]["amount_kwd"].clip(0, 500)
ax.hist(legit_amt, bins=60, alpha=0.6, label="Legitimate", color="steelblue", density=True)
ax.hist(fraud_amt, bins=60, alpha=0.6, label="Fraud", color="firebrick", density=True)
ax.set_title("Transaction Amount Distribution (clipped at 500 KWD)")
ax.set_xlabel("Amount (KWD)")
ax.set_ylabel("Density")
ax.legend()
fig.tight_layout()
save(fig, "03_amount_fraud_vs_legit.png")

# --- Plot 4: Fraud rate by hour of day ---
fl_tx["hour"] = fl_tx["ts"].dt.hour
fig, ax = plt.subplots(figsize=(8, 4))
hourly = fl_tx.groupby("hour")["is_fraud"].mean()
ax.bar(hourly.index, hourly.values, color="darkorange", edgecolor="white")
ax.set_title("Fraud Rate by Hour of Day")
ax.set_xlabel("Hour")
ax.set_ylabel("Fraud Rate")
fig.tight_layout()
save(fig, "04_fraud_rate_by_hour.png")

# --- Plot 5: Fraud rate by channel ---
fig, ax = plt.subplots(figsize=(7, 4))
ch = fl_tx.groupby("channel")["is_fraud"].mean().sort_values(ascending=True)
ch.plot(kind="barh", ax=ax, color="steelblue", edgecolor="white")
ax.set_title("Fraud Rate by Channel")
ax.set_xlabel("Fraud Rate")
fig.tight_layout()
save(fig, "05_fraud_rate_by_channel.png")

# --- Plot 6: Missing values heatmap ---
fig, ax = plt.subplots(figsize=(9, 5))
miss_data = {
    name: df.isnull().mean()
    for name, df in [("customers", customers), ("accounts", accounts),
                     ("account_months", am), ("customer_months", cm),
                     ("transactions", tx)]
}
miss_df = pd.DataFrame(miss_data).fillna(0)
miss_df = miss_df[miss_df.max(axis=1) > 0]
if not miss_df.empty:
    im = ax.imshow(miss_df.values, aspect="auto", cmap="Reds", vmin=0, vmax=1)
    ax.set_yticks(range(len(miss_df)))
    ax.set_yticklabels(miss_df.index)
    ax.set_xticks(range(len(miss_df.columns)))
    ax.set_xticklabels(miss_df.columns, rotation=30)
    plt.colorbar(im, ax=ax, label="Missing fraction")
    ax.set_title("Missing Value Rates")
    fig.tight_layout()
    save(fig, "06_missing_values.png")
else:
    print("  No missing values to plot.")
    plt.close(fig)

# --- Plot 7: Monthly transaction volume ---
fig, ax = plt.subplots(figsize=(12, 4))
tx["month"] = tx["ts"].dt.to_period("M")
vol = tx.groupby("month").size()
vol.index = vol.index.astype(str)
ax.plot(vol.index, vol.values, color="steelblue", marker="o", markersize=3)
ax.set_title("Monthly Transaction Volume")
ax.set_xlabel("Month")
ax.set_ylabel("Transaction Count")
ax.tick_params(axis="x", rotation=45)
fig.tight_layout()
save(fig, "07_monthly_txn_volume.png")

# --- Plot 8: Customer salary distribution by segment ---
fig, ax = plt.subplots(figsize=(8, 4))
for seg, grp in customers.groupby("segment"):
    ax.hist(grp["monthly_salary"].clip(0, 15000), bins=50, alpha=0.5, label=seg, density=True)
ax.set_title("Monthly Salary Distribution by Segment")
ax.set_xlabel("Monthly Salary (KWD)")
ax.set_ylabel("Density")
ax.legend()
fig.tight_layout()
save(fig, "08_salary_by_segment.png")

section("DONE")
print(f"  All plots saved to: {PLOTS}")
print(f"  Run the baseline next: python3 baseline/baseline.py")
