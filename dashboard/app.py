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


KDE_SAMPLE = 50_000   # rows used to fit the KDE (a random sample keeps it fast; the curve is visually identical)


def kde_counts(values: pd.Series, h: pd.DataFrame, n_points: int = 300) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian KDE of log10(values) (Scott bandwidth), scaled to 'rows per bin' so it sits on the log histogram."""
    from scipy.stats import gaussian_kde
    v = np.log10(values[values > 0].to_numpy())
    fit = v if len(v) <= KDE_SAMPLE else np.random.default_rng(0).choice(v, KDE_SAMPLE, replace=False)
    grid = np.linspace(v.min(), v.max(), n_points)
    bin_width = np.log10(h["to"].iloc[0]) - np.log10(h["from"].iloc[0])   # equal on the log axis
    return 10 ** grid, gaussian_kde(fit)(grid) * len(v) * bin_width


def hist_chart(h: pd.DataFrame, x_title: str, threshold: float | None = None, threshold_label: str = "",
               values: pd.Series | None = None) -> go.Figure:
    """Log-scale histogram; pass `values` to overlay a KDE curve."""
    c = T.colors()
    mid = np.sqrt(h["from"] * h["to"])
    fig = go.Figure(go.Bar(
        x=mid, y=h["count"], width=(h["to"] - h["from"]) * 0.9, marker=dict(color=c["series"], cornerradius=4),
        name="rows per bin", customdata=np.c_[h["from"], h["to"]],
        hovertemplate="%{customdata[0]:.2g} – %{customdata[1]:.2g}<br><b>%{y:,}</b> rows<extra></extra>"))
    fig.update_xaxes(type="log")
    if threshold is not None:
        fig.add_vline(x=threshold, line_width=1.5, line_color=c["ink2"])
        fig.add_annotation(x=np.log10(threshold), y=1, yref="paper", text=threshold_label, showarrow=False,
                           xanchor="right", yanchor="top", font=dict(color=c["ink2"], size=12), xshift=-6)
    if values is not None and (values > 0).sum() > 2:
        kx, ky = kde_counts(values, h)
        fig.add_trace(go.Scatter(x=kx, y=ky, mode="lines", name="KDE (smoothed density)",
                                 line=dict(color=c["series2"], width=2),
                                 hovertemplate="%{x:.2g}<br>KDE ≈ <b>%{y:,.0f}</b> rows per bin<extra></extra>"))
        peak = int(np.argmax(ky))
        fig.add_annotation(x=np.log10(kx[peak]), y=ky[peak], text="KDE", showarrow=False, yanchor="bottom",
                           xanchor="left", xshift=6, font=dict(color=c["ink"], size=12))
        T.style(fig, x_title=x_title, y_title="rows")
        return T.legend(fig)
    return T.style(fig, x_title=x_title, y_title="rows")


# ── Analysis helpers (QQ plots, regression) ──────────────────────────────────────────────────────────────────────────
TRANSFORMS = {"none": "as is", "log10": "log10", "logit": "logit  ln(p / (1 − p))"}


def transform(s: pd.Series, how: str) -> pd.Series:
    """Apply a transform; values outside its domain become NaN (log10 needs > 0, logit needs 0 < p < 1)."""
    s = s.astype(float)
    if how == "log10":
        return np.log10(s.where(s > 0))
    if how == "logit":
        p = s.where((s > 0) & (s < 1))
        return np.log(p / (1 - p))
    return s


def axis_label(label: str, how: str) -> str:
    return label if how == "none" else f"{how}({label})"


def qq_chart(v: np.ndarray, label: str, n_q: int = 400) -> tuple[go.Figure, pd.DataFrame]:
    """Normal QQ plot from n_q evenly spaced quantiles, with the line through the quartiles (as R's qqline)."""
    from scipy.stats import norm
    c = T.colors()
    probs = (np.arange(1, n_q + 1) - 0.5) / n_q
    sample, theo = np.quantile(v, probs), norm.ppf(probs)
    q1, q3 = np.quantile(v, [0.25, 0.75])
    slope = (q3 - q1) / (norm.ppf(0.75) - norm.ppf(0.25))
    icept = q1 - slope * norm.ppf(0.25)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=theo[[0, -1]], y=icept + slope * theo[[0, -1]], mode="lines", name="normal reference",
                             line=dict(color=c["ref"], width=1.5), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=theo, y=sample, mode="markers", name="sample quantiles",
                             marker=dict(size=8, color=c["series"], opacity=0.8),
                             customdata=probs * 100,
                             hovertemplate="%{customdata:.1f}th percentile<br>normal z %{x:.2f}<br>"
                                           "sample <b>%{y:.3g}</b><extra></extra>"))
    fig.add_annotation(x=theo[-1], y=icept + slope * theo[-1], text="normal", showarrow=False, xanchor="right",
                       yanchor="top", yshift=-4, font=dict(color=c["ink2"], size=12))
    T.style(fig, height=380, x_title="theoretical quantiles (standard normal)", y_title="sample quantiles", x_grid=True)
    table = pd.DataFrame({"percentile": probs * 100, "normal z": theo, "sample": sample})
    return T.legend(fig), table


def regression(x: np.ndarray, y: np.ndarray) -> dict:
    slope, icept = np.polyfit(x, y, 1)
    r = np.corrcoef(x, y)[0, 1]
    resid = y - (icept + slope * x)
    return {"slope": slope, "intercept": icept, "r": r, "r2": r * r, "n": len(x), "rmse": float(np.sqrt(np.mean(resid ** 2)))}


def regression_chart(x: np.ndarray, y: np.ndarray, fit: dict, x_title: str, y_title: str, unit: str,
                     max_points: int = 5000) -> go.Figure:
    c = T.colors()
    idx = np.arange(len(x)) if len(x) <= max_points else np.random.default_rng(0).choice(len(x), max_points, False)
    xs = np.array([x.min(), x.max()])
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=x[idx], y=y[idx], mode="markers", name=unit,
                               marker=dict(size=8, color=c["series"], opacity=0.25),
                               hovertemplate="x %{x:.3g}<br>y <b>%{y:.3g}</b><extra></extra>"))
    fig.add_trace(go.Scatter(x=xs, y=fit["intercept"] + fit["slope"] * xs, mode="lines", name="least-squares fit",
                             line=dict(color=c["series2"], width=2),
                             hovertemplate="fit: y = %{y:.3g} at x = %{x:.3g}<extra></extra>"))
    fig.add_annotation(x=xs[1], y=fit["intercept"] + fit["slope"] * xs[1], showarrow=False, xanchor="right",
                       yanchor="bottom", yshift=6, font=dict(color=c["ink"], size=12),
                       text=f"y = {fit['intercept']:.3g} + {fit['slope']:.3g}·x   (R² {fit['r2']:.3f})")
    T.style(fig, height=420, x_title=x_title, y_title=y_title, x_grid=True)
    return T.legend(fig)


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
tabs = st.tabs(["Overview", "Fraud review queue", "Credit risk", "Model drivers", "Analysis", "Validation",
                "EDA plots"], key="tab", bind="query-params")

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
    T.show(hist_chart(h, "fraud score", threshold, f"queue starts here ({budget:.1%})", values=fraud["p_fraud"]))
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
        T.show(hist_chart(h, "predicted default probability", values=sel["p_default"]))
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

# ── Analysis: QQ plots and linear regression ─────────────────────────────────────────────────────────────────────────
with tabs[4]:
    datasets = {"Credit accounts": (D.credit_analysis, D.CREDIT_VARS, "accounts"),
                "Fraud transactions": (D.fraud_analysis, D.FRAUD_VARS, "transactions")}
    f1, f2 = st.columns([2, 4])
    ds_name = f1.selectbox("Dataset", list(datasets), key="an_ds")
    loader, var_info, unit = datasets[ds_name]
    adf = loader()
    avail = [c for c in var_info if c in adf.columns]
    f2.caption(f"{len(adf):,} {unit}. Variables available: " + ", ".join(var_info[c][0] for c in avail)
               + ("" if has_data else ". Add `data/` for amounts, balances, DPD and limits."))

    def var_picker(col, label: str, default: str, key: str) -> tuple[str, str]:
        v = col.selectbox(label, avail, index=avail.index(default), format_func=lambda c: var_info[c][0], key=key)
        how_opts = list(TRANSFORMS)
        # keyed per variable: switching variable starts from that variable's suggested transform
        t = col.radio("Transform", how_opts, index=how_opts.index(var_info[v][1]), format_func=TRANSFORMS.get,
                      horizontal=True, key=f"{key}_t_{v}")
        return v, t

    # QQ plot
    st.markdown("**Normal QQ plot** · do the values follow a normal distribution?")
    st.caption("Points on the gray line mean normal. A curve bending up on the right is a heavy right tail; an S shape "
               "means heavier tails than normal on both sides.")
    q1, _ = st.columns([3, 2])
    qv, qt = var_picker(q1, "Variable", avail[0], "an_qq")
    vals = transform(adf[qv], qt).dropna().to_numpy()
    dropped = adf[qv].notna().sum() - len(vals)
    if len(vals) < 10:
        st.warning("Fewer than 10 usable values after the transform.")
    else:
        from scipy.stats import kurtosis, skew
        lab = axis_label(var_info[qv][0], qt)
        fig, qtable = qq_chart(vals, lab)
        a, b, c, d = st.columns(4)
        a.metric("Values", f"{len(vals):,}")
        b.metric("Skewness", f"{skew(vals):.2f}")
        b.caption("0 for a normal distribution")
        c.metric("Excess kurtosis", f"{kurtosis(vals):.2f}")
        c.caption("0 for a normal distribution")
        if dropped:
            d.metric("Dropped by the transform", f"{dropped:,}")
            d.caption("outside its domain (e.g. log of 0)")
        st.markdown(f"Sample: **{lab}**")
        T.show(fig)
        table_view(qtable)

    st.divider()

    # Linear regression
    st.markdown("**Linear regression** · least-squares line of Y on X")
    if len(avail) < 2:
        st.info("Needs two numeric variables. The fraud data has only the score until `data/` is added; pick "
                "*Credit accounts*, or add the data.", icon="ℹ️")
    else:
        default_y = "p_default" if "p_default" in avail else avail[0]
        default_x = "p_default_val" if "p_default_val" in avail and default_y != "p_default_val" else \
            [c for c in avail if c != default_y][0]
        r1, r2 = st.columns(2)
        xv, xt = var_picker(r1, "X (explanatory)", default_x, "an_x")
        yv, yt = var_picker(r2, "Y (response)", default_y, "an_y")
        pair = pd.DataFrame({"x": transform(adf[xv], xt), "y": transform(adf[yv], yt)}).dropna()
        if xv == yv and xt == yt:
            st.warning("X and Y are the same variable; pick two different ones.")
        elif len(pair) < 10 or pair["x"].nunique() < 2:
            st.warning("Fewer than 10 rows with both values (or X is constant) after the transforms.")
        else:
            fit = regression(pair["x"].to_numpy(), pair["y"].to_numpy())
            a, b, c, d = st.columns(4)
            a.metric("R²", f"{fit['r2']:.3f}")
            a.caption(f"Pearson r = {fit['r']:.3f}")
            b.metric("Slope", f"{fit['slope']:.3g}")
            b.caption(f"intercept {fit['intercept']:.3g}")
            c.metric("Residual spread (RMSE)", f"{fit['rmse']:.3g}")
            d.metric("Rows used", f"{fit['n']:,}")
            d.caption("with both values after the transforms")
            if {xv, yv} == {"p_default", "p_default_val"}:
                st.caption("Same accounts scored at two snapshots (2025-11-30 by the local-check model, 2026-05-31 by "
                           "the final model): how stable each account's risk is over six months.")
            st.caption(f"Plotted: {min(len(pair), 5000):,} randomly chosen points of {len(pair):,}; the fit uses all "
                       "of them. A fit shows association, not cause.")
            T.show(regression_chart(pair["x"].to_numpy(), pair["y"].to_numpy(), fit, axis_label(var_info[xv][0], xt),
                                    axis_label(var_info[yv][0], yt), unit))
            table_view(pd.DataFrame([{"x": axis_label(var_info[xv][0], xt), "y": axis_label(var_info[yv][0], yt),
                                      **{k: fit[k] for k in ("slope", "intercept", "r", "r2", "rmse", "n")}}]),
                       "Table view (fit)")

# ── Validation ───────────────────────────────────────────────────────────────────────────────────────────────────────
with tabs[5]:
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
with tabs[6]:
    plots = D.eda_plots()
    st.caption(f"{len(plots)} plots from work/eda_plots (made by work/clean_and_eda.py).")
    cols = st.columns(2)
    for i, p in enumerate(plots):
        with cols[i % 2]:
            st.image(str(p), caption=p.stem.split("_", 1)[-1].replace("_", " "), width="stretch")
