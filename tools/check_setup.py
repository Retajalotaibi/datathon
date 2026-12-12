"""Run this first:  python tools/check_setup.py   (add --data DIR if your data folder is somewhere else)

It checks Python, the libraries, the data files and your work folder, and tells you in plain words what is wrong."""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kit  # noqa: E402


def count_rows(path: Path) -> int:
    with open(path, "rb") as f:
        return max(0, sum(1 for _ in f) - 1)


def check(data: Path) -> list[str]:
    problems = []
    if sys.version_info < (3, 9):
        problems.append(f"Python {sys.version_info.major}.{sys.version_info.minor} is too old; use 3.9 or newer.")
    for lib in ("numpy", "pandas", "sklearn"):
        try:
            importlib.import_module(lib)
        except ImportError:
            problems.append(f"The library '{lib}' is not installed. Try: pip install {'scikit-learn' if lib == 'sklearn' else lib}")
    if not data.is_dir():
        problems.append(f"The data folder {data} does not exist. In the workspace it is already there: open a new Terminal and type "
                        "cd ~/gulfbank_ds_kit. On your own computer: download the data from your team page and unzip it next to the "
                        "kit folder (so gulfbank_ds_kit and gulfbank_ds_data sit side by side), or pass --data DIR.")
        return problems
    for name, cols in kit.COLUMNS.items():
        path = data / f"{name}.csv"
        if not path.exists():
            problems.append(f"The file {name}.csv is missing from {data}.")
            continue
        with open(path, encoding="utf-8-sig") as f:
            header = f.readline().strip().split(",")
        if header != cols:
            problems.append(f"{name}.csv has the columns {header}, expected {cols}.")
        elif count_rows(path) == 0:
            problems.append(f"{name}.csv has no rows.")
    try:
        probe = kit.work_dir() / ".write_test"
        probe.write_text("ok")
        probe.unlink()
    except OSError as e:
        problems.append(f"Cannot write to your work folder {kit.work_dir()} ({e.__class__.__name__}).")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=None, help="the data folder (default: ../data from here)")
    a = ap.parse_args(argv)
    data = kit.data_dir(a.data)
    problems = check(data)
    if problems:
        print("Not ready yet:")
        for p in problems:
            print("  -", p)
        return 1
    n = {name: count_rows(data / f"{name}.csv") for name in ("customers", "accounts", "transactions", "credit_test_accounts", "fraud_test_ids")}
    print(f"Ready. Data found in {data}: {n['customers']:,} customers, {n['accounts']:,} accounts, {n['transactions']:,} transactions;")
    print(f"{n['credit_test_accounts']:,} accounts to score in Task 1 and {n['fraud_test_ids']:,} transactions to score in Task 2.")
    print("Libraries and your work folder are fine. Next: open baseline/baseline.ipynb (or run python baseline/baseline.py).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
