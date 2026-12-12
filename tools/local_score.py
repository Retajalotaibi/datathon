"""Score your work on your own validation data, with the same code the portal uses.

    python tools/local_score.py ids credit        write work/validation_credit_ids.csv (the accounts to score)
    python tools/local_score.py ids fraud         write work/validation_fraud_ids.csv  (the transactions to score)
    python tools/local_score.py credit FILE       score a credit file made for those ids
    python tools/local_score.py fraud FILE        score a fraud file made for those ids

Task 1 validation: the accounts alive on 30 Nov 2025 and what they did in the next six month-ends. Train on snapshots up to 31 May 2025.
Task 2 validation: the labelled transactions from 1 Mar 2026. Train on transactions before that date.
Then the check looks like the real test. The real test is harder: it is the future."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kit  # noqa: E402
import ds_scoring as S  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=["ids", "credit", "fraud"])
    ap.add_argument("arg", help="credit or fraud (for ids), or the answer file")
    ap.add_argument("--data", default=None)
    a = ap.parse_args(argv)
    data = kit.data_dir(a.data)
    if a.what == "ids":
        if a.arg not in ("credit", "fraud"):
            raise SystemExit("Say which task: credit or fraud.")
        truth = kit.credit_validation(data) if a.arg == "credit" else kit.fraud_validation(data)
        out = kit.work_dir() / f"validation_{a.arg}_ids.csv"
        with open(out, "w", encoding="utf-8", newline="") as f:
            f.write(truth.task.id_col + "\n" + "\n".join(truth.ids) + "\n")
        print(f"Wrote {len(truth.ids):,} ids to {out}. Make your predictions for them, then score the file.")
        return 0
    truth = kit.credit_validation(data) if a.what == "credit" else kit.fraud_validation(data)
    try:
        preds = S.read_submission_file(a.arg, a.what, truth.ids)
    except S.SubmissionError as e:
        print("The file cannot be scored:")
        for p in e.problems:
            print("  -", p)
        return 1
    if a.what == "credit":
        r = S.score_credit(truth, preds, "all")
        print(f"Task 1 validation score: {r['score']:.3f}  (0 to 1, higher is better)")
        print(f"  ranking skill {r['ap_skill']:.3f}; loss error {r['lce']:.3f} (it cuts the score by up to 30%)")
        print(f"  {int(r['defaults'])} defaults among {int(r['accounts']):,} accounts; expected loss {r['expected_loss_kwd']:,.0f} KWD, real loss {r['actual_loss_kwd']:,.0f} KWD")
    else:
        r = S.score_fraud(truth, preds, "all")
        print(f"Task 2 validation score: {r['score']:.3f}  (0 to 1, higher is better)")
        print(f"  top {r['alerts']:,} transactions reviewed: {r['caught']:.0f} of {r['fraud']:.0f} frauds caught")
        print(f"  saved {r['saved_kwd']:,.0f} KWD, reviews cost {r['review_cost_kwd']:,.0f} KWD, net {r['net_kwd']:,.0f} KWD; a perfect list would net {r['perfect_net_kwd']:,.0f} KWD")
    return 0


if __name__ == "__main__":
    sys.exit(main())
