"""
Fraud rule: contactless tap bursts (added after the new portfolio was released)
===============================================================================
Pattern seen in the new portfolio: one card taps at a different shop every 3-5 minutes, each payment under ~25 KWD,
8-11 contactless payments within an hour. The main data never has more than 5 earlier contactless taps in an hour
(those rows are never fraud there), so the trained model has never seen it and scores it as safe.

Rule: a contactless payment with >= MIN_TAPS earlier contactless payments by the same card in the past hour.
  - strict past only (ts < current ts), so a score never uses later transactions;
  - on the main portfolio it fires on 1 row in total, 0 in the test period: main scores are unchanged.

Score: max(model score, RULE_BASE + RULE_SPAN x min(amount, 25) / 25). The model is left in charge of its confident
alerts (score >= 0.5); the bursts are reviewed next, bigger amounts first. The rule level is a judgement, not fitted:
there are no labels for this fraud type.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_TAPS = 5            # earlier contactless taps by the same card in the past hour
WINDOW_S = 3600
RULE_BASE, RULE_SPAN, AMT_CAP = 0.40, 0.05, 25.0


def tap_count_1h(tx: pd.DataFrame) -> np.ndarray:
    """Earlier contactless payments by the same account in [ts - 1h, ts). Aligned to tx's row order."""
    tsec = tx["ts"].astype("int64").to_numpy() // 1_000_000_000
    codes = pd.factorize(tx["account_id"])[0].astype(np.int64)
    order = np.lexsort((tsec, codes))
    c, t = codes[order], tsec[order]
    big = np.int64(t.max() - t.min() + WINDOW_S + 1)
    k = c * big + (t - t.min())
    gstart = np.searchsorted(k, c * big, side="left")
    hi = np.searchsorted(k, k, side="left")                      # rows at the same second are not "earlier"
    lo = np.maximum(np.searchsorted(k, k - WINDOW_S, side="left"), gstart)
    tap = (tx["channel"].to_numpy()[order] == "contactless").astype(float)
    cs = np.concatenate([[0.0], np.cumsum(tap)])
    out = np.empty(len(tx))
    out[order] = cs[hi] - cs[lo]
    return out


def apply_burst_rule(tx: pd.DataFrame, p_model: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (final score in [0, 1], rule-fired mask). Row-wise: each score uses only its own row's features."""
    fired = (tx["channel"].to_numpy() == "contactless") & (tap_count_1h(tx) >= MIN_TAPS)
    amt = np.minimum(tx["amount_kwd"].to_numpy(dtype=float), AMT_CAP) / AMT_CAP
    rule = np.where(fired, RULE_BASE + RULE_SPAN * amt, 0.0)
    return np.clip(np.maximum(p_model, rule), 0, 1), fired
