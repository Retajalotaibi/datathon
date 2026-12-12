"""Scoring and submission checks for the Data Science track.

Standard library only, so the same file runs on the organiser's scorer and on a participant's laptop (it ships in the
kit). Every function is pure: lists in, numbers out. Nothing here reads a database, the network or a hidden label file
unless you hand it one.

Two tasks, one submission file each (CSV, header row, two columns):

    credit   T1  early warning   account_id,p_default   probability that the account reaches 90+ days past due
                                                          within the next six month-ends (a number from 0 to 1)
    fraud    T2  fraud triage    txn_id,p_fraud         how likely the card transaction is fraud (0 to 1; only the
                                                          ranking matters)

Metrics
-------
Credit (T1)
    ap           average precision (area under the precision-recall curve, same definition as scikit-learn).
    ap_skill     (ap - prevalence) / (1 - prevalence): 0 = no better than guessing, 1 = perfect. Used wherever two
                 populations with different default rates are compared.
    lce          loss-calibration error. Expected loss of an account is p_default x exposure_kwd (loss given default
                 taken as 100%). Accounts are sorted by p_default and cut into 10 equal groups; in each group we take
                 |expected loss - actual loss| in KWD; lce is the sum over the groups divided by the actual loss of the
                 whole population. 0 = every group is right, 1 = off by as much as the whole portfolio loss.
    score        ap_skill x (1 - 0.3 x min(1, lce)): the ranking result, reduced by up to 30% for poorly calibrated
                 expected loss. Calibration scales the ranking result instead of adding to it, because an additive
                 score pays a model that gives everybody the same probability (right in total, no skill) about a third
                 of the points for doing nothing.

Fraud (T2)
    The scorer flags the top K transactions by p_fraud, K = floor(0.5% of the transactions scored). Every flagged
    transaction costs a review (2 KWD); a flagged fraud saves its amount.
    net_kwd      sum of amounts of fraud caught - review cost x K.
    share        net_kwd / the net_kwd of a perfect detector (flags the K largest frauds). Clipped to [0, 1] for points.
    score        share, clipped at 0 and 1.

Robustness (T1 and T2 again on a new population)
    retention    clip(score on the new population / score on the test set, 0, 1).
    robust       min(score on the new population, score on the test set) (the worse of the two results).

Ties are treated as if broken at random: a block of equal scores that straddles a cut is split pro rata. Results never
depend on row order.

Cluster bootstrap (customers for credit, cards for fraud) gives standard errors; see `bootstrap`.
"""
from __future__ import annotations

import csv
import io
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

ALERT_BUDGET = 0.005          # T2: share of transactions that may be flagged
REVIEW_COST_KWD = 2.0         # T2: cost of reviewing one alert
CAL_BINS = 10                 # T1: groups used for the loss-calibration error
CAL_WEIGHT = 0.3              # T1: largest share of the ranking result that poor calibration can remove
MAX_UPLOAD_MB = 25


@dataclass(frozen=True)
class Task:
    name: str
    id_col: str               # first column of a submission
    score_col: str            # second column of a submission
    cluster_col: str          # what the bootstrap resamples (in the label file)
    label_col: str
    value_col: str            # exposure (credit) or amount (fraud), in KWD


CREDIT = Task("credit", "account_id", "p_default", "customer_id", "default_6m", "exposure_kwd")
FRAUD = Task("fraud", "txn_id", "p_fraud", "account_id", "is_fraud", "amount_kwd")
TASKS = {"credit": CREDIT, "fraud": FRAUD}


# ---------------------------------------------------------------------------------------------------------------------
# Submission checks
# ---------------------------------------------------------------------------------------------------------------------

class SubmissionError(ValueError):
    """The file cannot be scored. `problems` lists everything that is wrong, each as a sentence a team can act on."""

    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("\n".join(self.problems))


class _Problems:
    """Collects problems by kind: a count and the first few examples, so a bad file gives a short message."""

    def __init__(self, shown: int = 3):
        self.shown, self.kinds, self.order = shown, {}, []

    def add(self, kind: str, example: str) -> None:
        if kind not in self.kinds:
            self.kinds[kind] = [0, []]
            self.order.append(kind)
        item = self.kinds[kind]
        item[0] += 1
        if len(item[1]) < self.shown:
            item[1].append(example)

    def messages(self) -> list[str]:
        return [f"{self.kinds[k][0]} {k} (for example {'; '.join(self.kinds[k][1])})." for k in self.order]


def _expected_header(task: Task) -> str:
    return f"{task.id_col},{task.score_col}"


def read_submission(data: bytes | str, task: Task | str, expected_ids, max_bytes: int | None = MAX_UPLOAD_MB * 2 ** 20) -> dict:
    """Check a submission and return {id: probability}. Raises SubmissionError listing every problem found.

    `expected_ids` is the list of IDs to be scored (credit_test_accounts.csv / fraud_test_ids.csv): every one must appear
    exactly once and nothing else may appear.
    """
    task = TASKS[task] if isinstance(task, str) else task
    raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
    if max_bytes is not None and len(raw) > max_bytes:
        raise SubmissionError([f"The file is {len(raw) / 2 ** 20:.1f} MB; the limit is {max_bytes / 2 ** 20:.0f} MB. "
                               f"Keep only the two columns and round probabilities to 6 decimals."])
    if not raw.strip():
        raise SubmissionError([f"The file is empty. It needs the header line {_expected_header(task)} and one row per ID."])
    if raw[:4] == b"PAR1":
        raise SubmissionError(["This is a Parquet file. Save the predictions as a CSV file (for example df.to_csv(path, index=False))."])
    if raw[:2] == b"PK":
        raise SubmissionError(["This looks like an Excel or zip file. Save the predictions as a plain CSV file."])
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise SubmissionError(["The file is not UTF-8 text. Save it as a plain CSV file."]) from None

    rows = csv.reader(io.StringIO(text, newline=""))
    header = [c.strip() for c in next(rows, [])]
    want = [task.id_col, task.score_col]
    if len(header) == 1 and any(sep in header[0] for sep in (";", "\t", "|")):
        raise SubmissionError([f"The columns must be separated by commas. The header should read {_expected_header(task)}."])
    problems = []
    for col in want:
        if col not in header:
            problems.append(f"The column '{col}' is missing. The header must be {_expected_header(task)} (found: {','.join(header) or 'nothing'}).")
    extra = [c for c in header if c not in want]
    if extra:
        hint = " Save with index=False." if any(c == "" or c.lower().startswith("unnamed") for c in extra) else ""
        problems.append("The file has " + ("a column that does not belong: " if len(extra) == 1 else "columns that do not belong: ")
                        + ", ".join(repr(c) for c in extra) + f". Keep only {_expected_header(task)}.{hint}")
    if len(set(header)) != len(header):
        problems.append("A column name appears twice in the header.")
    if problems:
        raise SubmissionError(problems)
    i_id, i_p = header.index(task.id_col), header.index(task.score_col)

    bad, seen, dupes = _Problems(), {}, 0
    dup_examples = []
    for line, row in enumerate(rows, start=2):
        if not row or all(not c.strip() for c in row):
            continue                                                  # blank lines (usually at the end) are ignored
        if len(row) != len(header):
            bad.add("rows do not have two values", f"line {line} has {len(row)}")
            continue
        key, cell = row[i_id].strip(), row[i_p].strip()
        if not key:
            bad.add(f"rows have an empty {task.id_col}", f"line {line}")
            continue
        try:
            value = float(cell)
        except ValueError:
            bad.add(f"rows have a {task.score_col} that is not a number", f"line {line}: '{cell[:20]}'")
            continue
        if not math.isfinite(value):
            bad.add(f"rows have a {task.score_col} that is NaN or infinite", f"line {line}: '{cell}'")
            continue
        if not 0.0 <= value <= 1.0:
            bad.add(f"rows have a {task.score_col} outside 0 to 1", f"line {line}: {cell}")
            continue
        if key in seen:
            dupes += 1
            if len(dup_examples) < 3:
                dup_examples.append(f"{key} (line {line})")
        seen[key] = value
    problems = bad.messages()
    if dupes:
        problems.append(f"{dupes} rows repeat an ID that already appeared (for example {'; '.join(dup_examples)}). Each ID must appear exactly once.")

    wanted = expected_ids if isinstance(expected_ids, (set, frozenset)) else set(expected_ids)
    missing = wanted.difference(seen)
    unknown = [k for k in seen if k not in wanted]
    if missing:
        problems.append(f"{len(missing)} of the {len(wanted)} IDs to score are missing (for example {', '.join(sorted(missing)[:3])}). "
                        "Every ID in the test list needs a row; if a row failed another check above, fix that first.")
    if unknown:
        problems.append(f"{len(unknown)} IDs are not in the test list (for example {', '.join(sorted(unknown)[:3])}). Remove them.")
    if problems:
        raise SubmissionError(problems)
    return seen


def read_submission_file(path, task, expected_ids, max_bytes: int | None = MAX_UPLOAD_MB * 2 ** 20) -> dict:
    p = Path(path)
    size = p.stat().st_size
    if max_bytes is not None and size > max_bytes:                       # do not read a huge file just to refuse it
        raise SubmissionError([f"The file is {size / 2 ** 20:.1f} MB; the limit is {max_bytes / 2 ** 20:.0f} MB."])
    return read_submission(p.read_bytes(), task, expected_ids, max_bytes)


def read_id_list(path, task: Task | str) -> list[str]:
    """The IDs to be scored, from credit_test_accounts.csv or fraud_test_ids.csv."""
    task = TASKS[task] if isinstance(task, str) else task
    with open(path, newline="", encoding="utf-8") as f:
        rows = csv.reader(f)
        header = next(rows)
        if header != [task.id_col]:
            raise ValueError(f"{path}: expected the single column {task.id_col}, found {header}")
        return [r[0] for r in rows if r]


# ---------------------------------------------------------------------------------------------------------------------
# Ground truth
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class Truth:
    """What the test set really did. `value` is the exposure (credit) or the amount (fraud) in KWD."""
    task: Task
    ids: list
    clusters: list
    y: list
    value: list
    split: list

    def __len__(self) -> int:
        return len(self.ids)

    def rows(self, which: str = "all") -> list[int]:
        if which == "all":
            return list(range(len(self.ids)))
        if which not in ("public", "private"):
            raise ValueError("split must be 'all', 'public' or 'private'")
        return [i for i, s in enumerate(self.split) if s == which]


def load_truth(path, task: Task | str) -> Truth:
    task = TASKS[task] if isinstance(task, str) else task
    cols = [task.id_col, task.cluster_col, task.label_col, task.value_col, "split"]
    ids, clusters, y, value, split = [], [], [], [], []
    with open(path, newline="", encoding="utf-8") as f:
        rows = csv.reader(f)
        header = next(rows)
        if header != cols:
            raise ValueError(f"{path}: expected columns {cols}, found {header}")
        for r in rows:
            ids.append(r[0]); clusters.append(r[1]); y.append(int(r[2])); value.append(float(r[3])); split.append(r[4])
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate IDs")
    if any(v not in (0, 1) for v in y):
        raise ValueError(f"{path}: labels must be 0 or 1")
    if any(v < 0 or not math.isfinite(v) for v in value):
        raise ValueError(f"{path}: exposure and amount must be finite and not negative")
    return Truth(task, ids, clusters, y, value, split)


# ---------------------------------------------------------------------------------------------------------------------
# Metrics (all accept row weights, which is how the bootstrap resamples)
# ---------------------------------------------------------------------------------------------------------------------

class _Ranked:
    """Row indices sorted by score, ascending, with blocks of equal scores marked."""

    def __init__(self, scores):
        n = len(scores)
        order = sorted(range(n), key=scores.__getitem__)
        starts = [0] + [k for k in range(1, n) if scores[order[k]] != scores[order[k - 1]]] + [n]
        self.n, self.order, self.starts = n, order, starts

    def blocks(self, descending: bool):
        s = self.starts
        rng = range(len(s) - 2, -1, -1) if descending else range(len(s) - 1)
        for g in rng:
            yield self.order[s[g]:s[g + 1]]


def _check(*cols):
    n = len(cols[0])
    if any(len(c) != n for c in cols) or n == 0:
        raise ValueError("inputs must be non-empty and of equal length")


def _ap(rk: _Ranked, y, w) -> float:
    pos = sum(wi for wi, yi in zip(w, y) if yi)
    if pos <= 0:
        raise ValueError("average precision is undefined: there are no positive cases")
    tp = fp = ap = 0.0
    for block in rk.blocks(True):
        gt = gf = 0.0
        for i in block:
            if y[i]:
                gt += w[i]
            else:
                gf += w[i]
        if gt + gf == 0:
            continue
        tp += gt
        fp += gf
        if gt:
            ap += gt / pos * tp / (tp + fp)
    return ap


def average_precision(y, scores, weights=None) -> float:
    """Area under the precision-recall curve; equals scikit-learn's average_precision_score (also with sample weights)."""
    _check(y, scores)
    w = [1.0] * len(y) if weights is None else weights
    return _ap(_Ranked(scores), y, w)


def _prevalence(y, w) -> float:
    total = sum(w)
    if total <= 0:
        raise ValueError("no cases to score")
    return sum(wi for wi, yi in zip(w, y) if yi) / total


def ap_skill(ap: float, prevalence: float) -> float:
    return (ap - prevalence) / (1.0 - prevalence)


def _cal(rk: _Ranked, p, y, e, w, bins: int) -> dict:
    total_w = sum(w)
    actual = sum(wi * ei for wi, ei, yi in zip(w, e, y) if yi)
    if total_w <= 0 or actual <= 0:
        raise ValueError("loss calibration is undefined: no loss in the population")
    expected = sum(wi * ei * pi for wi, ei, pi in zip(w, e, p))
    cap, filled, cur = total_w / bins, 0.0, 0
    err = [0.0] * bins
    for block in rk.blocks(False):
        gw = gerr = 0.0
        for i in block:
            wi = w[i]
            if wi:
                gw += wi
                gerr += wi * e[i] * (p[i] - y[i])
        if gw == 0:
            continue
        left = gw
        while left > 1e-12:
            take = left if cur == bins - 1 else min(left, cap - filled)
            err[cur] += gerr * take / gw
            filled += take
            left -= take
            if cur < bins - 1 and filled >= cap - 1e-12:
                cur, filled = cur + 1, 0.0
    return {"lce": sum(abs(x) for x in err) / actual, "loss_ratio": expected / actual,
            "expected_loss_kwd": expected, "actual_loss_kwd": actual}


def loss_calibration(p, y, exposure, weights=None, bins: int = CAL_BINS) -> dict:
    """Loss-calibration error (`lce`) in the groups of `bins` equal parts of the portfolio sorted by p, and the ratio of
    expected to actual loss (`loss_ratio`, 1 = right in total)."""
    _check(p, y, exposure)
    w = [1.0] * len(y) if weights is None else weights
    return _cal(_Ranked(p), p, y, exposure, w, bins)


def _alerts(total_weight: float, budget: float) -> int:
    return max(1, int(budget * total_weight + 1e-9))


def _net(rk: _Ranked, fraud, amount, w, budget: float, cost: float, fraud_by_amount) -> dict:
    total_w = sum(w)
    k = _alerts(total_w, budget)
    remaining, saved, caught = float(k), 0.0, 0.0
    for block in rk.blocks(True):
        gw = gs = gc = 0.0
        for i in block:
            wi = w[i]
            if wi:
                gw += wi
                if fraud[i]:
                    gs += wi * amount[i]
                    gc += wi
        if gw == 0:
            continue
        take = gw if gw <= remaining else remaining
        saved += gs * take / gw
        caught += gc * take / gw
        remaining -= take
        if remaining <= 1e-12:
            break
    fraud_total = sum(w[i] for i in fraud_by_amount)
    if fraud_total <= 0:
        raise ValueError("net saving is undefined: there is no fraud in the population")
    room, best = float(k), 0.0
    for i in fraud_by_amount:
        wi = w[i]
        if wi:
            t = wi if wi <= room else room
            best += t * amount[i]
            room -= t
            if room <= 1e-12:
                break
    net, perfect = saved - cost * k, best - cost * k
    return {"alerts": k, "caught": caught, "fraud": fraud_total, "saved_kwd": saved, "review_cost_kwd": cost * k,
            "net_kwd": net, "perfect_net_kwd": perfect, "share": net / perfect if perfect > 0 else float("nan")}


def net_saved(scores, is_fraud, amount, weights=None, budget: float = ALERT_BUDGET, cost: float = REVIEW_COST_KWD) -> dict:
    """Flag the top K = floor(budget x rows) transactions; each flag costs `cost`, each fraud caught saves its amount."""
    _check(scores, is_fraud, amount)
    w = [1.0] * len(scores) if weights is None else weights
    fba = sorted((i for i, f in enumerate(is_fraud) if f), key=lambda i: -amount[i])
    return _net(_Ranked(scores), is_fraud, amount, w, budget, cost, fba)


# ---------------------------------------------------------------------------------------------------------------------
# Scoring one submission
# ---------------------------------------------------------------------------------------------------------------------

class CreditEval:
    """T1 scoring of one set of predictions; sorts once so that the bootstrap can re-evaluate with new weights."""

    def __init__(self, p, y, exposure, bins: int = CAL_BINS, cal_weight: float = CAL_WEIGHT):
        _check(p, y, exposure)
        self.p, self.y, self.e, self.bins, self.cal_weight = p, y, exposure, bins, cal_weight
        self.rk = _Ranked(p)

    def metrics(self, w=None) -> dict:
        w = [1.0] * len(self.y) if w is None else w
        prevalence = _prevalence(self.y, w)
        ap = _ap(self.rk, self.y, w)
        cal = _cal(self.rk, self.p, self.y, self.e, w, self.bins)
        skill = ap_skill(ap, prevalence)
        score = max(0.0, skill) * (1.0 - self.cal_weight * min(1.0, cal["lce"]))
        return {"accounts": sum(w), "defaults": sum(wi for wi, yi in zip(w, self.y) if yi), "prevalence": prevalence,
                "ap": ap, "ap_skill": skill, **cal, "score": score}


class FraudEval:
    """T2 scoring of one set of predictions."""

    def __init__(self, p, is_fraud, amount, budget: float = ALERT_BUDGET, cost: float = REVIEW_COST_KWD):
        _check(p, is_fraud, amount)
        self.p, self.f, self.a, self.budget, self.cost = p, is_fraud, amount, budget, cost
        self.rk = _Ranked(p)
        self.by_amount = sorted((i for i, f in enumerate(is_fraud) if f), key=lambda i: -amount[i])

    def metrics(self, w=None, with_ap: bool = True) -> dict:
        w = [1.0] * len(self.f) if w is None else w
        out = _net(self.rk, self.f, self.a, w, self.budget, self.cost, self.by_amount)
        out["transactions"] = sum(w)
        out["recall_at_budget"] = out["caught"] / out["fraud"]
        if with_ap:
            out["ap"] = _ap(self.rk, self.f, w)
        out["score"] = min(1.0, max(0.0, out["share"]))
        return out


def _aligned(truth: Truth, preds: dict, which: str):
    rows = truth.rows(which)
    if not rows:
        raise ValueError(f"no rows in the '{which}' part of the test set")
    try:
        p = [preds[truth.ids[i]] for i in rows]
    except KeyError as e:
        raise ValueError(f"no prediction for {e.args[0]}") from None
    return rows, p


def score_credit(truth: Truth, preds: dict, which: str = "all", bins: int = CAL_BINS, cal_weight: float = CAL_WEIGHT) -> dict:
    """T1 result for 'all', the 'public' part or the 'private' part of the test set. `preds` is {account_id: probability}."""
    rows, p = _aligned(truth, preds, which)
    return CreditEval(p, [truth.y[i] for i in rows], [truth.value[i] for i in rows], bins, cal_weight).metrics()


def score_fraud(truth: Truth, preds: dict, which: str = "all", budget: float = ALERT_BUDGET, cost: float = REVIEW_COST_KWD) -> dict:
    """T2 result. `preds` is {txn_id: score}. The alert budget applies to the rows of the part being scored."""
    rows, p = _aligned(truth, preds, which)
    return FraudEval(p, [truth.y[i] for i in rows], [truth.value[i] for i in rows], budget, cost).metrics()


def retention(main_score: float, shift_score: float) -> float:
    """Share of the test-set result kept on the new population, between 0 and 1."""
    if main_score <= 0:
        return 0.0
    return min(1.0, max(0.0, shift_score / main_score))


def robust_score(main_score: float, shift_score: float) -> float:
    """The worse of the two results, so a weak model that is equally weak everywhere earns little."""
    return max(0.0, min(main_score, shift_score))


# ---------------------------------------------------------------------------------------------------------------------
# Cluster bootstrap
# ---------------------------------------------------------------------------------------------------------------------

def summarise(values: list[float]) -> dict:
    """Mean, standard error (standard deviation of the replicates) and a 95% percentile interval."""
    v = sorted(x for x in values if x is not None)
    if len(v) < 2:
        raise ValueError("need at least two bootstrap replicates")
    mean = sum(v) / len(v)
    se = math.sqrt(sum((x - mean) ** 2 for x in v) / (len(v) - 1))
    lo, hi = v[int(0.025 * (len(v) - 1))], v[int(math.ceil(0.975 * (len(v) - 1)))]
    return {"mean": mean, "se": se, "lo": lo, "hi": hi, "n": len(v)}


def paired_gap(a: list[float], b: list[float]) -> dict:
    """Gap between two models measured on the same resamples: mean difference, its standard error and gap in SE units."""
    d = [x - y for x, y in zip(a, b) if x is not None and y is not None]
    s = summarise(d)
    z = s["mean"] / s["se"] if s["se"] > 0 else (0.0 if s["mean"] == 0 else math.copysign(math.inf, s["mean"]))
    return {"gap": s["mean"], "se": s["se"], "z": z}


def cluster_weights(cluster_index: list[int], n_clusters: int, rng: random.Random) -> list[int]:
    """One bootstrap draw: clusters sampled with replacement; every row gets its cluster's count."""
    counts = [0] * n_clusters
    for c in rng.choices(range(n_clusters), k=n_clusters):
        counts[c] += 1
    return [counts[c] for c in cluster_index]


def bootstrap(truth: Truth, models: dict, which: str = "all", n_boot: int = 200, seed: int = 1) -> dict:
    """Evaluate every model on the same cluster-bootstrap resamples (customers for credit, cards for fraud).

    `models` maps a name to {id: probability}. Returns {name: {metric: [replicate, ...]}}, so any two models can be
    compared draw by draw with `paired_gap`. A draw that leaves a model with no positive cases is skipped for everyone.
    """
    rows = truth.rows(which)
    names = {c: k for k, c in enumerate(dict.fromkeys(truth.clusters[i] for i in rows))}
    cluster_index = [names[truth.clusters[i]] for i in rows]
    y, v = [truth.y[i] for i in rows], [truth.value[i] for i in rows]
    if truth.task is CREDIT:
        evals = {k: CreditEval(_aligned(truth, m, which)[1], y, v) for k, m in models.items()}
        run = lambda ev, w: ev.metrics(w)
    else:
        evals = {k: FraudEval(_aligned(truth, m, which)[1], y, v) for k, m in models.items()}
        run = lambda ev, w: ev.metrics(w, with_ap=False)
    rng = random.Random(seed)
    out = {k: {} for k in models}
    for _ in range(n_boot):
        w = cluster_weights(cluster_index, len(names), rng)
        try:
            res = {k: run(ev, w) for k, ev in evals.items()}
        except ValueError:                                              # a draw without any positive case
            continue
        for k, r in res.items():
            for metric, val in r.items():
                out[k].setdefault(metric, []).append(val)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Command line: python ds_scoring.py check credit my_submission.csv credit_test_accounts.csv
# ---------------------------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 4 or args[0] != "check" or args[1] not in TASKS:
        print("usage: python ds_scoring.py check {credit|fraud} SUBMISSION.csv ID_LIST.csv", file=sys.stderr)
        return 2
    task = TASKS[args[1]]
    try:
        ids = read_id_list(args[3], task)
        preds = read_submission_file(args[2], task, set(ids))
    except SubmissionError as e:
        print("Your file cannot be scored yet:")
        for problem in e.problems:
            print("  -", problem)
        return 1
    print(f"OK: {len(preds)} rows, every ID present once, all values between 0 and 1.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
