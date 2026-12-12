"""Check your handover the way the organisers will, before the freeze.

    python tools/check_handover.py --against credit.csv fraud.csv

It runs  handover/predict.py DATA_DIR OUT_DIR  and then:
  1. Replay    your code must give the same scores as the files you uploaded (--against).
  2. Later     it runs again with the later transactions removed. Earlier scores must not change.
  3. Reaction  it runs again on changed data. Your scores must follow the data.
Each step says pass, concern or fail in plain words. Fix every fail. Takes about 3 runs of your code.

    --quick     only step 1
    --handover  the folder with predict.py (default: handover)
    --data      the data folder (default: $DS_DATA, ../data, or gulfbank_ds_data next to the kit)
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import handover_checks as C  # noqa: E402


def task_of(path: Path) -> str:
    with open(path, encoding="utf-8-sig") as f:
        first = f.readline().strip()
    if first.startswith("account_id"):
        return "credit"
    if first.startswith("txn_id"):
        return "fraud"
    raise SystemExit(f"Cannot tell the task of {path} from its header '{first}'.")


def show(r: dict) -> None:
    print(f"  [{r['verdict'].upper()}] {r['message']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--handover", default=str(HERE.parent / "handover"))
    ap.add_argument("--data", default=None)
    ap.add_argument("--against", nargs="*", default=[], help="the answer files you uploaded (credit and/or fraud)")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--work", default=None, help="a folder for the runs (default: work/handover_check)")
    a = ap.parse_args(argv)

    handover = Path(a.handover)
    data = Path(a.data or os.environ.get("DS_DATA") or next(
        (p for p in (HERE.parent / "data", HERE.parent.parent / "gulfbank_ds_data", HERE.parent / "gulfbank_ds_data") if p.is_dir()), HERE.parent / "data"))
    if not (handover / "predict.py").is_file():
        print(f"No predict.py in {handover}. Put your code there: predict.py DATA_DIR OUT_DIR must write credit_submission.csv and fraud_submission.csv.")
        return 1
    if not data.is_dir():
        print(f"The data folder {data} does not exist. On your own computer unzip the data next to the kit folder, or use --data DIR.")
        return 1
    uploaded = {}
    for f in a.against:
        uploaded[task_of(Path(f))] = Path(f)
    work = Path(a.work or os.environ.get("DS_WORK") or HERE.parent / "work") / "handover_check"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)

    results = []
    print("1. Replay: running your code ...")
    rp = C.replay(handover, data, work / "out", uploaded, timeout=a.timeout)
    show(rp)
    results.append(rp)
    if rp["run"]["ok"] and not a.quick:
        exact = rp["verdict"] == "pass"
        print("2. Later transactions: running your code without them ...")
        co = C.cutoff(handover, data, work / "out", work / "cut", cut_ts=None, replay_ok=exact, timeout=a.timeout)
        show(co)
        results.append(co)
        print("3. Reaction: running your code on changed data ...")
        rx = C.reaction(handover, data, work / "out", work / "react", timeout=a.timeout)
        show(rx)
        results.append(rx)
    elif not rp["run"]["ok"]:
        print("  Last lines of your code's output:\n" + (rp["run"].get("stderr") or rp["run"].get("stdout") or "(nothing)"))
    verdict = C.worst(*[r["verdict"] for r in results])
    print({"pass": "\nAll good: nothing to fix.", "concern": "\nSome concerns: read the lines above and fix what you can.",
           "fail": "\nFail: fix the lines marked FAIL before the freeze."}[verdict])
    shutil.rmtree(work / "data", ignore_errors=True)
    return 1 if verdict == "fail" else 0


if __name__ == "__main__":
    sys.exit(main())
