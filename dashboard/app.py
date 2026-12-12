"""Gulf Bank datathon dashboard.

Run from the repo root:   streamlit run dashboard/app.py

Works with the committed files alone (scores, saved models, EDA plots). Put the competition data in data/ to add
transaction details, products, exposure and the credit local check.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import theme as T  # noqa: E402

st.set_page_config(page_title="Gulf Bank datathon", layout="wide")

ALERT_BUDGET = D.S.ALERT_BUDGET          # 0.5% of transactions may be flagged (official Task 2 rule)
REVIEW_COST = D.S.REVIEW_COST_KWD        # 2 KWD per alert reviewed


def n_alerts(n: int, budget: float) -> int:
    return max(1, int(budget * n + 1e-9))   # same rule as ds_scoring._alerts


def table_view(df: pd.DataFrame, label: str = "Table view") -> None:
    with st.expander(label):
        st.dataframe(df, width="stretch", hide_index=True)


def log_hist(values: pd.Series, n_bins: int = 40) -> pd.DataFrame:
    """Counts of values on a log10 axis (scores here span several orders of magnitude)."""
    v = values[values > 0]
    edges = np.logspace(np.log10(v.min()), np.log10(v.max()), n_bins + 1)
    counts, _ = np.histogram(v, bins=edges)
    return pd.DataFrame({"from": edges[:-1], "to": edges[1:], "count": counts})


def hist_chart(h: pd.DataFrame, x_title: str, threshold: float | None = None, threshold_label: str = "") -> go.Figure:
    c = T.colors()
    mid = np.sqrt(h["from"] * h["to"])
    fig = go.Figure(go.Bar(
        x=mid, y=h["count"], width=(h["to"] - h["from"]) * 0.9, marker=dict(color=c["series"], cornerradius=4),
        customdata=np.c_[h["from"], h["to"]],
        hovertemplate="%{customdata[0]:.2g} – %{customdata[1]:.2g}<br><b>%{y:,}</b> rows<extra></extra>"))
    fig.update_xaxes(type="log")
    if threshold is not None:
        fig.add_vline(x=threshold, line_width=1.5, line_color=c["ink2"])
        fig.add_annotation(x=np.log10(threshold), y=1, yref="paper", text=threshold_label, showarrow=False,
                           xanchor="right", yanchor="top", font=dict(color=c["ink2"], size=12), xshift=-6)
    return T.style(fig, x_title=x_title, y_title="rows")


# ── Load ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
fraud = D.fraud_scores()
credit = D.credit_scores()
has_data = D.data_dir() is not None

st.title("Gulf Bank datathon")
if has_data:
    st.caption(f"Scores from work/ · competition data from {D.data_dir()}")
else:
    st.info("Showing scores and models only. Put the competition CSVs in `data/` to add amounts, merchants, "
            "products, exposure and the credit local check.", icon="ℹ️")

# bound to ?tab=… so a link can open a tab directly
tabs = st.tabs(["Overview", "Fraud review queue", "Credit risk", "Model drivers", "Validation", "EDA plots"],
               key="tab", bind="query-params")

# ── Overview ─────────────────────────────────────────────────────────────────────────────────────────────────────────
with tabs[0]:
    st.subheader("Task 2 · Fraud triage")
    k = n_alerts(len(fraud), ALERT_BUDGET)
    a, b, c = st.columns(3)
    a.metric("Transactions scored", f"{len(fraud):,}")
    b.metric(f"Alerts at the {ALERT_BUDGET:.1%} budget", f"{k:,}")
    c.metric("Review cost of those alerts", f"{k * REVIEW_COST:,.0f} KWD")

    st.subheader("Task 1 · Credit early warning")
    a, b, c = st.columns(3)
    a.metric("Accounts scored", f"{len(credit):,}")
    a.caption(f"Snapshot {D.CREDIT_TEST_SNAPSHOT}, outcome = 90+ DPD within 6 months")
    b.metric("Mean predicted default probability", f"{credit['p_default'].mean():.2%}")
    high = int((credit["p_default"] >= 0.20).sum())
    c.metric("Accounts at 20% or higher", f"{high:,}")
    c.caption(f"{high / len(credit):.1%} of the portfolio")

    st.caption("Local check reported in the README (train ≤ 2025-05-31, validate 2025-11-30): credit step 8 = 0.6399. "
               "The Validation tab recomputes it when the data is present.")

# ── Fraud review queue ───────────────────────────────────────────────────────────────────────────────────────────────
with tabs[1]:
    details = D.fraud_details() if has_data else None
    view = details if details is not None else fraud

    f1, f2, f3 = st.columns([2, 2, 2])
    budget = f1.slider("Alert budget (% of transactions)", 0.1, 2.0, ALERT_BUDGET * 100, 0.1, format="%.1f%%") / 100
    channels = categories = None
    if details is not None:
        channels = f2.multiselect("Channel", sorted(details["channel"].dropna().unique()))
        categories = f3.multiselect("Merchant category", sorted(details["category"].dropna().unique()))

    k = n_alerts(len(fraud), budget)
    queue = view.head(k)
    threshold = float(queue["p_fraud"].iloc[-1])
    if channels:
        queue = queue[queue["channel"].isin(channels)]
    if categories:
        queue = queue[queue["category"].isin(categories)]

    a, b, c, d = st.columns(4)
    a.metric("Alerts", f"{k:,}")
    b.metric("Review cost", f"{k * REVIEW_COST:,.0f} KWD")
    c.metric("Lowest score in the queue", f"{threshold:.4f}")
    if details is not None:
        d.metric("Amount in the queue", f"{queue['amount_kwd'].sum():,.0f} KWD")
    if channels or categories:
        st.caption(f"Filters show {len(queue):,} of the {k:,} alerts. The budget always counts all transactions.")

    st.markdown("**Score distribution** · all scored transactions, log scale")
    st.caption("The score ranks transactions (rescaled to 0–1 by the model step); it is not a calibrated fraud probability.")
    h = log_hist(fraud["p_fraud"])
    T.show(hist_chart(h, "fraud score", threshold, f"queue starts here ({budget:.1%})"))
    table_view(h.rename(columns={"from": "score from", "to": "score to"}))

    if details is not None and len(queue):
        st.markdown("**Alerts per day** · transactions in the queue")
        daily = queue.groupby(queue["ts"].dt.floor("D")).size().rename("alerts").reset_index()
        cc = T.colors()
        fig = go.Figure(go.Bar(x=daily["ts"], y=daily["alerts"], marker=dict(color=cc["series"], cornerradius=4),
                               hovertemplate="%{x|%d %b %Y}<br><b>%{y:,}</b> alerts<extra></extra>"))
        T.show(T.style(fig, height=260, y_title="alerts"))
        table_view(daily.rename(columns={"ts": "day"}))

    st.markdown(f"**Queue** · highest score first ({len(queue):,} rows)")
    cols = ["txn_id", "p_fraud"] + ([c for c in ["ts", "amount_kwd", "channel", "category", "country", "account_id",
                                                 "merchant_id"] if c in queue.columns])
    st.dataframe(queue[cols], width="stretch", hide_index=True, height=420,
                 column_config={"p_fraud": st.column_config.NumberColumn("score", format="%.4f"),
                                "amount_kwd": st.column_config.NumberColumn("amount (KWD)", format="%.2f"),
                                "ts": st.column_config.DatetimeColumn("time")})
    st.download_button("Download queue as CSV", queue[cols].to_csv(index=False).encode(), "fraud_queue.csv", "text/csv")

# ── Credit risk ──────────────────────────────────────────────────────────────────────────────────────────────────────
with tabs[2]:
    details = D.credit_details() if has_data else None
    view = details if details is not None else credit
    labels = [b[2] for b in D.CREDIT_BANDS]

    f1, f2, f3 = st.columns(3)
    measures = ["Accounts"] + (["Exposure (KWD)", "Expected loss (KWD)"] if details is not None else [])
    measure = f1.radio("Measure", measures, horizontal=True)
    bands = f2.multiselect("Risk band", labels)
    products = f3.multiselect("Product", sorted(details["product"].dropna().unique())) if details is not None else []
    sel = view
    if bands:
        sel = sel[sel["band"].isin(bands)]
    if products:
        sel = sel[sel["product"].isin(products)]

    a, b, c = st.columns(3)
    a.metric("Accounts", f"{len(sel):,}")
    b.metric("Mean predicted default probability", f"{sel['p_default'].mean():.2%}" if len(sel) else "–")
    if details is not None:
        c.metric("Expected loss", f"{sel['expected_loss_kwd'].sum():,.0f} KWD")
        c.caption("Σ p_default × balance at the snapshot")

    st.markdown(f"**{measure} by risk band** · predicted probability of 90+ DPD within 6 months")
    col = {"Accounts": None, "Exposure (KWD)": "exposure_kwd", "Expected loss (KWD)": "expected_loss_kwd"}[measure]
    g = sel.groupby("band", observed=False)
    by_band = (g.size() if col is None else g[col].sum()).reindex(labels).fillna(0).rename("value").reset_index()
    cc = T.colors()
    fmt = "%{y:,.0f}" + ("" if col is None else " KWD")
    fig = go.Figure(go.Bar(x=by_band["band"], y=by_band["value"], marker=dict(color=cc["ramp"], cornerradius=4),
                           text=by_band["value"].map(lambda v: f"{v:,.0f}"), textposition="outside",
                           textfont=dict(color=cc["ink"]), cliponaxis=False,
                           hovertemplate="%{x}<br><b>" + fmt + "</b><extra></extra>"))
    T.show(T.style(fig, height=300, x_title="predicted default probability", y_title=measure.lower()))
    table_view(by_band.rename(columns={"value": measure}))

    st.markdown("**Distribution of predicted default probability** · log scale")
    h = log_hist(sel["p_default"]) if (sel["p_default"] > 0).sum() > 1 else None
    if h is not None:
        T.show(hist_chart(h, "predicted default probability"))
        table_view(h.rename(columns={"from": "p from", "to": "p to"}))

    st.markdown(f"**Accounts** · highest risk first ({len(sel):,} rows)")
    cols = ["account_id", "p_default", "band"] + [c for c in ["product", "customer_id", "balance", "dpd",
                                                              "principal_or_limit", "expected_loss_kwd"] if c in sel.columns]
    st.dataframe(sel[cols], width="stretch", hide_index=True, height=420,
                 column_config={"p_default": st.column_config.NumberColumn("p_default", format="%.4f"),
                                "expected_loss_kwd": st.column_config.NumberColumn("expected loss (KWD)", format="%.0f"),
                                "balance": st.column_config.NumberColumn("balance (KWD)", format="%.0f")})
    st.download_button("Download accounts as CSV", sel[cols].to_csv(index=False).encode(), "credit_accounts.csv",
                       "text/csv")

# ── Model drivers ────────────────────────────────────────────────────────────────────────────────────────────────────
with tabs[3]:
    imp = D.feature_importance()
    names = {"fraud": "Fraud model (XGBoost)", "credit_current": "Credit model · accounts current at snapshot",
             "credit_late": "Credit model · accounts already late (DPD 1–89)"}
    f1, f2 = st.columns([3, 2])
    which = f1.selectbox("Model", list(names), format_func=names.get)
    top = f2.slider("Features shown", 5, 40, 20)
    s = imp[which].head(top)[::-1]
    cc = T.colors()
    st.markdown(f"**Top {top} features** · share of total gain importance")
    st.caption("Importance shows what the model leans on overall, not why one account or transaction scored high. "
               + ("Credit importances are averaged over the 3 seeds." if which != "fraud" else ""))
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker=dict(color=cc["series"], cornerradius=4),
                           hovertemplate="%{y}<br><b>%{x:.1%}</b> of gain<extra></extra>"))
    fig.update_xaxes(tickformat=".0%")
    T.show(T.style(fig, height=max(280, 22 * top + 60), x_title="share of gain", x_grid=True, y_grid=False))
    table_view(imp[which].rename("share of gain").rename_axis("feature").reset_index(), "Table view (all features)")

# ── Validation ───────────────────────────────────────────────────────────────────────────────────────────────────────
with tabs[4]:
    st.markdown("**Credit local check** · train ≤ 2025-05-31, score the accounts alive at 2025-11-30, "
                "compare with what they did in the next six months")
    val = D.credit_validation() if has_data else None
    if val is None:
        st.info("Needs the competition data in `data/`. The README reports step 7 = 0.6243 and step 8 = 0.6399 "
                "on this check.", icon="ℹ️")
    else:
        m = val["metrics"]
        a, b, c, d = st.columns(4)
        a.metric("Score", f"{m['score']:.4f}")
        b.metric("Ranking (AP skill)", f"{m['ap_skill']:.4f}")
        c.metric("Loss-calibration error", f"{m['lce']:.4f}")
        c.caption("lower is better")
        d.metric("Expected ÷ actual loss", f"{m['loss_ratio']:.2f}")
        st.caption(f"{m['accounts']:,.0f} accounts, {m['defaults']:,.0f} defaults "
                   f"({m['prevalence']:.2%}). Predictions from work/baseline_validation_credit.csv.")

        cal = val["calibration"]
        cc = T.colors()
        st.markdown("**Calibration** · 10 equal-size groups by predicted probability")
        lim = float(max(cal["predicted"].max(), cal["observed"].max())) * 1.08
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, lim], y=[0, lim], mode="lines", line=dict(color=cc["ref"], width=1),
                                 hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=cal["predicted"], y=cal["observed"], mode="lines+markers",
                                 line=dict(color=cc["series"], width=2),
                                 marker=dict(size=9, color=cc["series"], line=dict(width=2, color="rgba(0,0,0,0)")),
                                 customdata=np.c_[cal["decile"], cal["accounts"]],
                                 hovertemplate="group %{customdata[0]} (%{customdata[1]:,} accounts)<br>"
                                               "predicted %{x:.2%}<br>observed <b>%{y:.2%}</b><extra></extra>"))
        fig.add_annotation(x=lim * 0.55, y=lim * 0.55, text="perfect calibration", showarrow=False,
                           font=dict(color=cc["ink2"], size=12), xanchor="left", yanchor="top", xshift=8)
        fig.update_xaxes(tickformat=".0%", range=[0, lim])
        fig.update_yaxes(tickformat=".0%", range=[0, lim])
        T.show(T.style(fig, height=360, x_title="mean predicted probability", y_title="observed default rate",
                       x_grid=True))
        table_view(cal)

    st.markdown("**Fraud local check**")
    st.caption("Not shown: work/ has no saved fraud validation predictions from the step-3 model "
               "(baseline_validation_fraud.csv is the constant 0.5 baseline). Run work/fraud_step3_model.py for its check.")

# ── EDA plots ────────────────────────────────────────────────────────────────────────────────────────────────────────
with tabs[5]:
    plots = D.eda_plots()
    st.caption(f"{len(plots)} plots from work/eda_plots (made by work/clean_and_eda.py).")
    cols = st.columns(2)
    for i, p in enumerate(plots):
        with cols[i % 2]:
            st.image(str(p), caption=p.stem.split("_", 1)[-1].replace("_", " "), width="stretch")
