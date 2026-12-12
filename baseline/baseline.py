# %% [markdown]
# # Starter: the plumbing, with no model
# This notebook does not predict anything yet. It loads the data, shows how to build training labels, and writes a complete,
# valid answer for both tasks in which every score is the same, so it scores close to zero. It also shows how to check
# an answer on your own computer before you upload it.
# Your job is to replace the two functions `credit_scores` and `fraud_scores` with your own models.
# Run all cells (under a minute). Everything it writes goes to `work/`.

# %%
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

cwd = Path.cwd()
ROOT = Path(os.environ.get("DS_KIT_ROOT") or (cwd.parent if (cwd.parent / "tools").exists() else cwd))
sys.path.insert(0, str(ROOT / "tools"))
import kit                      # helpers: where the data is, the labels, the local check
import ds_scoring as S          # the same scoring code the portal uses

DATA, WORK = kit.data_dir(), kit.work_dir()
print("data:", DATA, "| work:", WORK)

# %% [markdown]
# ## The data
# Appendix D of the participant manual says what each file holds. Here are the sizes.

# %%
accounts = kit.read(DATA, "accounts")
customers = kit.read(DATA, "customers")
am = kit.read(DATA, "account_months")
cm = kit.read(DATA, "customer_months")
tx = kit.read(DATA, "transactions")
merchants = kit.read(DATA, "merchants")
months = sorted(am.month_end.unique())
for name, df in [("accounts", accounts), ("customers", customers), ("account_months", am), ("customer_months", cm),
                 ("transactions", tx), ("merchants", merchants)]:
    print(f"{name:16s} {len(df):>10,} rows")
print("month-ends:", months[0], "to", months[-1])

# %% [markdown]
# ## Task 1: credit early warning
# There is no label file for Task 1. You build your own labels from the history. `kit.credit_labels` does it the way the task
# states: for a month-end, every account that is not yet 90+ days past due, and whether it reaches 90+ at any of the next six
# month-ends. Use it, or write your own.

# %%
example = kit.credit_labels(DATA, months[-9:-7], am=am[["account_id", "month_end", "balance", "dpd"]])
print(example.groupby("snapshot").default_6m.agg(["size", "mean"]))


def credit_scores(account_ids):
    """YOUR MODEL GOES HERE. Return one number from 0 to 1 for each account: the chance that it reaches 90+ days past due
    at any month-end in the next six months. This placeholder gives every account the same number."""
    return pd.Series(0.03, index=list(account_ids))


# %% [markdown]
# Local check: when you build a real model, train it only on snapshots up to `kit.CREDIT_VALIDATION_TRAIN_LAST`, then score the
# accounts alive on 30 Nov 2025 against what they really did. This is an honest rehearsal of the real test.

# %%
truth = kit.credit_validation(DATA)
check = credit_scores(truth.ids).reindex(truth.ids)
pd.DataFrame({"account_id": truth.ids, "p_default": check.to_numpy().round(6)}).to_csv(WORK / "baseline_validation_credit.csv", index=False)
r = S.score_credit(truth, dict(zip(truth.ids, check.to_numpy())), "all")
print(f"Task 1 on the local check: score {r['score']:.3f} (skill {r['ap_skill']:.3f}, loss error {r['lce']:.3f})")

# %% [markdown]
# The real answer: score the accounts in `credit_test_accounts.csv` as they stand on 31 May 2026. Train your final model on all
# snapshots with known outcomes (up to 30 Nov 2025).

# %%
test_ids = S.read_id_list(DATA / "credit_test_accounts.csv", "credit")
pt = credit_scores(test_ids).reindex(test_ids)
pd.DataFrame({"account_id": test_ids, "p_default": pt.fillna(pt.mean()).to_numpy().round(6)}).to_csv(WORK / "credit_submission.csv", index=False)
S.read_submission_file(WORK / "credit_submission.csv", "credit", test_ids)       # raises an error with plain advice if the file is wrong
print("Wrote", WORK / "credit_submission.csv")

# %% [markdown]
# ## Task 2: fraud triage
# `fraud_train_labels.csv` says which past transactions were fraud. The rule that matters: the score of a transaction may use only
# that transaction and earlier ones. The file holds later transactions too. Do not use them, and do not rank across the whole file.

# %%
labels = kit.read(DATA, "fraud_train_labels")
print(f"{len(labels):,} labelled transactions, {labels.is_fraud.mean():.2%} are fraud")


def fraud_scores(t):
    """YOUR MODEL GOES HERE. `t` is a table of transactions. Return one number from 0 to 1 for each row: higher means review
    first. This placeholder gives every transaction the same number."""
    return np.full(len(t), 0.5)


# %% [markdown]
# Local check: when you build a real model, train it only on transactions before `kit.FRAUD_VALIDATION_START`, then score the
# labelled transactions after it.

# %%
truth = kit.fraud_validation(DATA)
tv = tx.set_index("txn_id").loc[truth.ids].reset_index()
sv = fraud_scores(tv)
pd.DataFrame({"txn_id": truth.ids, "p_fraud": np.round(sv, 8)}).to_csv(WORK / "baseline_validation_fraud.csv", index=False)
r = S.score_fraud(truth, dict(zip(truth.ids, sv)), "all")
print(f"Task 2 on the local check: score {r['score']:.3f} ({r['caught']:.0f} of {r['fraud']:.0f} frauds caught in the top {r['alerts']:,})")

# %% [markdown]
# The real answer: score the transactions in `fraud_test_ids.csv`.

# %%
ids = S.read_id_list(DATA / "fraud_test_ids.csv", "fraud")
tt = tx.set_index("txn_id").loc[ids].reset_index()
pd.DataFrame({"txn_id": ids, "p_fraud": np.round(fraud_scores(tt), 8)}).to_csv(WORK / "fraud_submission.csv", index=False)
S.read_submission_file(WORK / "fraud_submission.csv", "fraud", ids)
print("Wrote", WORK / "fraud_submission.csv")

# %% [markdown]
# ## What next
# 1. Build your models and put them in the two functions above. Appendix C of the manual has the rules.
# 2. Check both files: `python tools/validate_submission.py work/credit_submission.csv` (and the fraud file), then upload them on the portal.
# 3. Score your own improvements locally: `python tools/local_score.py ids credit`, predict for those ids, then
#    `python tools/local_score.py credit your_file.csv`.
# 4. Your final code goes in `handover/` before the freeze. It must run on the new portfolio too.
