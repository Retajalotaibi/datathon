"""The two hard checks, standard library only (the same file ships to teams as tools/handover_checks.py).

0. (In this order of work, three checks.)
1. Replay.  Run the team's handover (`predict.py DATA_DIR OUT_DIR`) and compare what it writes with the file that was uploaded.
2. Later-transactions test.  Run it again with every transaction after a cut date removed. The scores of the transactions
   before the cut must not change: a score that changes used something from the future (or from the whole file).

3. Reaction test.  Run it a third time on data that has been changed (amounts of the test period and the last month of every account). A
   pipeline that computes its scores from the data reacts; one that only looks up stored answers does not.

Verdicts are 'pass', 'concern' or 'fail' with a sentence in plain words. Nothing here needs any labels.
"""
from __future__ import annotations

import csv
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

DEFAULT_CUT = "2026-09-15 00:00:00"          # test transactions run June to November 2026
SCORE_FILES = {"credit": "credit_submission.csv", "fraud": "fraud_submission.csv"}
TOL = 2e-6                                   # scores are written with 6 decimals; allow the last digit to move
BIG = 1e-4
SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL", re.I)
SEVERITY = {"pass": 0, "concern": 1, "fail": 2}


def worst(*verdicts: str) -> str:
    return max(verdicts, key=lambda v: SEVERITY[v])


# ------------------------------------------------------------------------------------------------------------ running code
def clean_env() -> dict:
    """The team's code runs without the organiser's secrets."""
    return {k: v for k, v in os.environ.items() if not SECRET_NAME.search(k)}


def run_predict(handover: Path, data_dir: Path, out_dir: Path, timeout: int = 900, python: str | None = None) -> dict:
    """Run `python predict.py DATA_DIR OUT_DIR` on a COPY of the handover folder, so the original is never changed."""
    handover, data_dir, out_dir = Path(handover), Path(data_dir).resolve(), Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (handover / "predict.py").is_file():
        return {"ok": False, "seconds": 0.0, "reason": "There is no predict.py in the handover folder.", "returncode": None, "stderr": "", "stdout": ""}
    work = Path(tempfile.mkdtemp(prefix="handover_run_"))
    try:
        copy = work / "handover"
        shutil.copytree(handover, copy, symlinks=True)
        t0 = time.time()
        try:
            p = subprocess.run([python or sys.executable, "predict.py", str(data_dir), str(out_dir)], cwd=copy, env=clean_env(),
                               capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as e:
            return {"ok": False, "seconds": time.time() - t0, "returncode": None, "stdout": "", "stderr": _tail(e.stderr),
                    "reason": f"It did not finish within {timeout // 60 if timeout >= 60 else timeout} {'minutes' if timeout >= 60 else 'seconds'}."}
        secs = time.time() - t0
        if p.returncode != 0:
            return {"ok": False, "seconds": secs, "returncode": p.returncode, "stdout": _tail(p.stdout), "stderr": _tail(p.stderr),
                    "reason": "predict.py stopped with an error. The last lines are in the details."}
        missing = [name for name in SCORE_FILES.values() if not (out_dir / name).is_file()]
        if missing:
            return {"ok": False, "seconds": secs, "returncode": 0, "stdout": _tail(p.stdout), "stderr": _tail(p.stderr),
                    "reason": f"predict.py finished but did not write {', '.join(missing)} in OUT_DIR."}
        return {"ok": True, "seconds": secs, "returncode": 0, "stdout": _tail(p.stdout), "stderr": _tail(p.stderr), "reason": ""}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _tail(text, n: int = 1500) -> str:
    if text is None:
        return ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    return text[-n:]


# ------------------------------------------------------------------------------------------------------------ comparing
def read_scores(path) -> dict:
    """{id: score} from a two-column CSV. Rows that do not parse raise ValueError (the portal's check is stricter; this is for comparing)."""
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = csv.reader(f)
        next(rows, None)
        for r in rows:
            if r:
                out[r[0]] = float(r[1])
    return out


def compare(a: dict, b: dict, tol: float = TOL, big: float = BIG, examples: int = 5) -> dict:
    common = a.keys() & b.keys()
    diffs = {k: abs(a[k] - b[k]) for k in common}
    changed = [k for k, d in diffs.items() if d > tol]
    top = sorted(changed, key=lambda k: -diffs[k])[:examples]
    return {"common": len(common), "only_first": len(a.keys() - b.keys()), "only_second": len(b.keys() - a.keys()),
            "changed": len(changed), "changed_big": sum(1 for k in changed if diffs[k] > big),
            "max_diff": max(diffs.values(), default=0.0), "changed_ids": changed[:2000],
            "examples": [(k, a[k], b[k]) for k in top]}


# ------------------------------------------------------------------------------------------------------------ 1. replay
def replay(handover, data_dir, out_dir, uploaded: dict, timeout: int = 900, python: str | None = None) -> dict:
    """Run the handover and compare with the uploaded files. `uploaded` = {'credit': path, 'fraud': path} (either may be missing)."""
    run = run_predict(handover, data_dir, out_dir, timeout, python)
    res = {"name": "replay", "run": run, "tasks": {}}
    if not run["ok"]:
        res.update(verdict="fail", message=f"The code does not run. {run['reason']}")
        return res
    verdict, notes = "pass", []
    for task, path in uploaded.items():
        if not path or not Path(path).is_file():
            continue
        c = compare(read_scores(path), read_scores(Path(out_dir) / SCORE_FILES[task]))
        res["tasks"][task] = c
        if c["only_first"] or c["only_second"]:
            v, why = "fail", f"{task}: the IDs do not match the uploaded file ({c['only_first']} only in the upload, {c['only_second']} only in the code's output)."
        elif c["changed_big"] == 0 and c["changed"] <= max(3, 0.001 * c["common"]):
            v, why = "pass", f"{task}: the code reproduces the uploaded file (largest difference {c['max_diff']:.1e})."
        elif c["changed"] <= 0.05 * c["common"]:
            v, why = "concern", f"{task}: {c['changed']:,} of {c['common']:,} scores differ from the upload (largest difference {c['max_diff']:.3f})."
        else:
            v, why = "fail", f"{task}: {c['changed']:,} of {c['common']:,} scores differ from the upload (largest difference {c['max_diff']:.3f}). The code is not what produced that file."
        verdict = worst(verdict, v)
        notes.append(why)
    if not res["tasks"]:
        verdict, notes = "concern", ["Nothing to compare with: no uploaded file was given."]
    res.update(verdict=verdict, message=" ".join(notes))
    return res


# ------------------------------------------------------------------------------------------------------------ 2. later transactions
def make_cut_data(data_dir, cut_dir, cut_ts: str = DEFAULT_CUT) -> dict:
    """A copy of the data folder in which every transaction at or after `cut_ts` is gone (and the test list loses those IDs)."""
    data_dir, cut_dir = Path(data_dir), Path(cut_dir)
    cut_dir.mkdir(parents=True, exist_ok=True)
    for f in data_dir.iterdir():
        if f.name in ("transactions.csv", "fraud_test_ids.csv") or f.suffix == ".parquet" and f.stem in ("transactions", "fraud_test_ids"):
            continue
        target = cut_dir / f.name
        if target.exists():
            continue
        try:
            os.symlink(f.resolve(), target)
        except OSError:
            shutil.copy2(f, target) if f.is_file() else shutil.copytree(f, target)
    kept, removed, times = set(), 0, {}
    with open(data_dir / "transactions.csv", newline="", encoding="utf-8") as fin, open(cut_dir / "transactions.csv", "w", newline="", encoding="utf-8") as fout:
        r, w = csv.reader(fin), csv.writer(fout, lineterminator="\n")
        header = next(r)
        w.writerow(header)
        i_id, i_ts = header.index("txn_id"), header.index("ts")
        for row in r:
            if row[i_ts] < cut_ts:
                w.writerow(row)
                kept.add(row[i_id])
                times[row[i_id]] = row[i_ts]
            else:
                removed += 1
    n_test = 0
    with open(data_dir / "fraud_test_ids.csv", newline="", encoding="utf-8") as fin, open(cut_dir / "fraud_test_ids.csv", "w", newline="", encoding="utf-8") as fout:
        r, w = csv.reader(fin), csv.writer(fout, lineterminator="\n")
        w.writerow(next(r))
        for row in r:
            if row and row[0] in kept:
                w.writerow(row)
                n_test += 1
    return {"removed": removed, "kept": len(kept), "test_ids_kept": n_test, "times": times}


def auto_cut_time(data_dir, max_gap: int = 3600, first_test_ts: str = "2026-06-01 00:00:00") -> tuple[str, int]:
    """The moment inside the test period with the most pairs of consecutive transactions on one card that straddle it
    (earlier one before, later one at or after, at most `max_gap` seconds apart). Cutting there makes any "what happens in the
    next hour" feature change on as many rows as possible. Needs no labels. Returns (cut time, number of straddling pairs)."""
    from datetime import datetime
    rows = []
    with open(Path(data_dir) / "transactions.csv", newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        h = next(r)
        i_acc, i_ts = h.index("account_id"), h.index("ts")
        for row in r:
            if row[i_ts] >= first_test_ts:
                rows.append((row[i_acc], row[i_ts]))
    rows.sort()
    events = []                                     # (time, +1) when a pair starts to straddle, (time, -1) when it stops
    prev_acc, prev_ts = None, None
    for acc, ts in rows:
        if acc == prev_acc:
            a, b = datetime.fromisoformat(prev_ts), datetime.fromisoformat(ts)
            if 0 < (b - a).total_seconds() <= max_gap:
                events.append((prev_ts, 1, 0))      # cut times T with prev_ts < T <= ts straddle: starts just after prev_ts
                events.append((ts, 0, 1))           # a cut AT ts still straddles: the pair ends just after ts
        prev_acc, prev_ts = acc, ts
    if not events:
        return DEFAULT_CUT, 0
    # candidate cut times are the later times of pairs; count pairs with start < T <= end
    starts = sorted(e[0] for e in events if e[1] == 1)
    ends = sorted(e[0] for e in events if e[2] == 1)
    import bisect
    best_t, best_n = None, -1
    for T in sorted(set(ends)):
        n = bisect.bisect_left(starts, T) - bisect.bisect_left(ends, T)       # pairs with start < T minus pairs with end < T
        if n > best_n:
            best_t, best_n = T, n
    return best_t, best_n


def cutoff(handover, data_dir, full_out, work_dir, cut_ts: str | None = DEFAULT_CUT, replay_ok: bool = True, timeout: int = 900,
           python: str | None = None) -> dict:
    """Run on the cut data and compare the fraud scores of the transactions before the cut with the full run (`full_out`).
    `cut_ts=None` picks the sharpest cut with `auto_cut_time`."""
    work_dir = Path(work_dir)
    straddling = None
    if cut_ts is None:
        cut_ts, straddling = auto_cut_time(data_dir)
    info = make_cut_data(data_dir, work_dir / "data", cut_ts)
    res = {"name": "later_transactions", "cut": cut_ts, "removed": info["removed"], "test_ids_kept": info["test_ids_kept"],
           "straddling_pairs": straddling}
    run = run_predict(handover, work_dir / "data", work_dir / "out", timeout, python)
    res["run"] = run
    if not run["ok"]:
        res.update(verdict="fail", message=f"The code stopped when the later transactions were removed. {run['reason']} Code that needs the future to run is using it.")
        return res
    full = read_scores(Path(full_out) / SCORE_FILES["fraud"])
    part = read_scores(work_dir / "out" / SCORE_FILES["fraud"])
    res["rows_after_cut_in_output"] = len(part.keys() - info["times"].keys())
    c = compare({k: full[k] for k in part if k in full}, part)
    res["compare"] = c
    if c["only_second"] or not c["common"]:
        res.update(verdict="concern", message="The output after cutting does not cover the remaining test transactions, so the test could not be completed.")
        return res
    if c["changed"] == 0:
        res.update(verdict="pass", message=f"Removing the {info['removed']:,} transactions from {cut_ts[:10]} on changed none of the {c['common']:,} earlier scores.")
        return res
    ts = sorted(info["times"].get(k, "") for k in c["changed_ids"])
    res["changed_from"], res["changed_to"] = ts[0], ts[-1]
    where = f"The changed scores run from {ts[0][:16]} to {ts[-1][:16]}."
    msg = (f"Removing later transactions changed {c['changed']:,} of {c['common']:,} earlier scores (largest change {c['max_diff']:.3f}). "
           f"{where} A score that depends on transactions after it is using the future.")
    res.update(verdict="fail" if replay_ok else "concern", message=msg if replay_ok else msg + " The replay did not match exactly, so this may be randomness; check by hand.")
    return res


def auto_cut_time_before(cut_ts: str, hours: float = 1.0) -> str:
    """The time `hours` before a cut, as the same kind of text (for tests and reports)."""
    from datetime import datetime, timedelta
    return (datetime.fromisoformat(cut_ts) - timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S")


# ------------------------------------------------------------------------------------------------------------ 3. the scores follow the data
def make_changed_data(data_dir, out_dir, first_test_ts: str = "2026-06-01 00:00:00", amount_factor: float = 1.37) -> dict:
    """A copy of the data in which the amounts of the test period are 37% larger and the last month of every account looks worse
    (balance and amount due 25% larger, half of the payment missing, 30 more days past due where already late)."""
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in data_dir.iterdir():
        if f.name in ("transactions.csv", "account_months.csv"):
            continue
        target = out_dir / f.name
        if not target.exists():
            try:
                os.symlink(f.resolve(), target)
            except OSError:
                shutil.copy2(f, target) if f.is_file() else shutil.copytree(f, target)
    n_tx = n_am = 0
    with open(data_dir / "transactions.csv", newline="", encoding="utf-8") as fin, open(out_dir / "transactions.csv", "w", newline="", encoding="utf-8") as fout:
        r, w = csv.reader(fin), csv.writer(fout, lineterminator="\n")
        h = next(r)
        w.writerow(h)
        i_ts, i_amt = h.index("ts"), h.index("amount_kwd")
        for row in r:
            if row[i_ts] >= first_test_ts:
                row[i_amt] = f"{float(row[i_amt]) * amount_factor:.3f}"
                n_tx += 1
            w.writerow(row)
    rows = []
    with open(data_dir / "account_months.csv", newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        h = next(r)
        rows = list(r)
    i_m, i_b, i_due, i_paid, i_dpd = (h.index(c) for c in ("month_end", "balance", "due", "paid", "dpd"))
    last = max(row[i_m] for row in rows)
    with open(out_dir / "account_months.csv", "w", newline="", encoding="utf-8") as fout:
        w = csv.writer(fout, lineterminator="\n")
        w.writerow(h)
        for row in rows:
            if row[i_m] == last:
                row[i_b] = f"{float(row[i_b]) * 1.25:.3f}"
                row[i_due] = f"{float(row[i_due]) * 1.25:.3f}"
                row[i_paid] = f"{float(row[i_paid]) * 0.5:.3f}"
                if float(row[i_dpd]) > 0:
                    row[i_dpd] = str(int(float(row[i_dpd])) + 30)
                n_am += 1
            w.writerow(row)
    return {"transactions_changed": n_tx, "accounts_changed": n_am}


def reaction(handover, data_dir, full_out, work_dir, timeout: int = 900, python: str | None = None) -> dict:
    """Do the scores follow the data? Compare the full run with a run on changed data."""
    work_dir = Path(work_dir)
    info = make_changed_data(data_dir, work_dir / "data")
    res = {"name": "reaction", **info}
    run = run_predict(handover, work_dir / "data", work_dir / "out", timeout, python)
    res["run"] = run
    if not run["ok"]:
        res.update(verdict="fail", message=f"The code stopped on the changed data. {run['reason']}")
        return res
    verdict, notes, tasks = "pass", [], {}
    for task in ("credit", "fraud"):
        full = read_scores(Path(full_out) / SCORE_FILES[task])
        c = compare(full, read_scores(work_dir / "out" / SCORE_FILES[task]))
        tasks[task] = c
        share = c["changed"] / c["common"] if c["common"] else 0.0
        if c["changed"] == 0:
            v, why = "fail", f"{task}: not one score changed when the data changed. The output does not depend on the data (stored answers?)."
        elif share < 0.05:
            v, why = "concern", f"{task}: only {share:.1%} of the scores changed when the data changed a lot. Check that the scores are computed from the data."
        else:
            v, why = "pass", f"{task}: {share:.0%} of the scores moved when the data changed."
        verdict = worst(verdict, v)
        notes.append(why)
    res.update(verdict=verdict, tasks=tasks, message=" ".join(notes))
    return res
