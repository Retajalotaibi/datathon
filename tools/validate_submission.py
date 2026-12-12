"""Check an answer file before you upload it.

    python tools/validate_submission.py FILE            (the task is read from the header)
    python tools/validate_submission.py FILE --task fraud --data DIR
    python tools/validate_submission.py FILE --validation   (check a file made for the local validation set instead)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kit  # noqa: E402
import ds_scoring as S  # noqa: E402


def detect_task(path: Path) -> str:
    with open(path, encoding="utf-8-sig") as f:
        first = f.readline().strip()
    if first.startswith("account_id"):
        return "credit"
    if first.startswith("txn_id"):
        return "fraud"
    raise SystemExit(f"Cannot tell the task from the header '{first}'. It must start with account_id (Task 1) or txn_id (Task 2).")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("file")
    ap.add_argument("--task", choices=["credit", "fraud"], default=None)
    ap.add_argument("--data", default=None)
    ap.add_argument("--validation", action="store_true", help="check against the local validation ids, not the test ids")
    a = ap.parse_args(argv)
    path = Path(a.file)
    task = a.task or detect_task(path)
    data = kit.data_dir(a.data)
    if a.validation:
        truth = kit.credit_validation(data) if task == "credit" else kit.fraud_validation(data)
        ids = list(truth.ids)
    else:
        ids = S.read_id_list(data / ("credit_test_accounts.csv" if task == "credit" else "fraud_test_ids.csv"), task)
    try:
        preds = S.read_submission_file(path, task, ids)
    except S.SubmissionError as e:
        print(f"Not accepted ({task}). Fix these and try again:")
        for p in e.problems:
            print("  -", p)
        return 1
    print(f"OK. {len(preds):,} rows for {task}; every ID is there exactly once and every value is a number from 0 to 1.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
