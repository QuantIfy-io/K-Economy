"""Streamlit: K-shaped economy — cap-weight vs equal-weight, breadth, sector pairs."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from massive_data_engine import (
    BENCHMARK,
    TICKER_LABELS,
    load_warehouse_metadata,
    load_warehouse_panel,
    sector_pair_table,
    slice_panel,
    study_verdict,
    summary_metrics,
)

GREEN = "#2ca02c"
RED = "#d62728"
BLUE = "#1E90FF"
AMBER = "#F7931A"
PURPLE = "#9467bd"

st.set_page_config(page_title="K-Shaped Economy", page_icon="📊", layout="wide")


def _layout(fig: go.Figure, title: str, *, height: int = 400, show_legend: bool = True) -> go.Figure:
    bottom = 90 if show_legend else 56
    fig.update_layout(
        height=height,
        hovermode="x unified",
        margin=dict(t=52, b=bottom, l=56, r=16),
        title=dict(text=title, x=0.5, xanchor="center", y=0.98, yanchor="top", font=dict(size=14)),
        showlegend=show_legend,
    )
    if show_legend:
        fig.update_layout(
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.22,
                xanchor="center",
                x=0.5,
                tracegroupgap=16,
            ),
        )
    return fig


@st.cache_data
def _load_full_panel() -> pd.DataFrame:
    return load_warehouse_panel()


st.title("K-Shaped Economy")

st.markdown(
    """
    **Question:** Is the headline index telling one story while large parts of the market tell another?

    This app charts **K-shape fingerprints** in US equities: **cap-weight vs equal-weight** paths,
    **market breadth** participation, and **sector pairs** (tech vs regional banks, premium vs discount retail)
    — all from a **bundled Massive warehouse** (no live API calls in the app).
    """
)

meta = load_warehouse_metadata()
if meta:
    st.caption(
        f"Bundled snapshot: **{meta.get('panel_start')}** → **{meta.get('panel_end')}** "
        f"(source: {meta.get('source', 'warehouse')})."
    )

try:
    full_panel = _load_full_panel()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.info("Run `python bootstrap_warehouse.py` for demo data, or `python download_data.py` with a Massive API key.")
    st.stop()

min_date = full_panel["date"].min().date()
max_date = full_panel["date"].max().date()

if "applied_window" not in st.session_state:
    st.session_state.applied_window = {"start": min_date, "end": max_date}

st.sidebar.header("Analysis window")
st.sidebar.caption(f"Available: **{min_date}** → **{max_date}**")

applied = st.session_state.applied_window

with st.sidebar.form("date_window"):
    form_start = st.date_input("Start date", value=applied["start"], min_value=min_date, max_value=max_date)
    form_end = st.date_input("End date", value=applied["end"], min_value=min_date, max_value=max_date)
    submitted = st.form_submit_button("Apply window", type="primary")

if submitted:
    if form_start > form_end:
        st.sidebar.error("Start date must be on or before end date.")
    else:
        st.session_state.applied_window = {"start": form_start, "end": form_end}

start_date = st.session_state.applied_window["start"]
end_date = st.session_state.applied_window["end"]

if start_date > end_date:
    st.error("Invalid date window. Adjust the sidebar.")
    st.stop()

try:
    panel = slice_panel(full_panel, pd.Timestamp(start_date), pd.Timestamp(end_date))
except ValueError as exc:
    st.error(str(exc))
    st.stop()

metrics = summary_metrics(panel)
verdict_title, verdict_body = study_verdict(metrics)
pairs = sector_pair_table(panel)

m1, m2, m3, m4, m5, m6 = st.columns(6)
m1.metric("SPY", f"{metrics['spy_change_pct']:+.1f}%")
m2.metric("RSP", f"{metrics['rsp_change_pct']:+.1f}%")
m3.metric("IWM", f"{metrics['iwm_change_pct']:+.1f}%")
m4.metric("Cap − equal gap", f"{metrics['cap_eq_gap']:+.1f} pp")
m5.metric("% advancing (avg)", f"{metrics['avg_pct_advancing']:.0f}%")
m6.metric("Leg spread", f"{metrics['leg_spread']:+.1f} pp")

st.caption(
    f"Window: **{metrics['start_date']}** → **{metrics['end_date']}** "
    f"({metrics['n_days']} sessions) · "
    f"A/D line change: **{metrics['ad_line_change']:+,}** · "
    f"Breadth divergence days: **{metrics['divergence_days']}**"
)

st.warning(f"**{verdict_title}**  \n{verdict_body}")

# --- Cap-weight vs equal-weight vs small cap ---
st.subheader("Index divergence — cap-weight, equal-weight, small cap")
st.markdown(
    "Normalized **% change from window start**. A rising **cap − equal gap** means megacaps are "
    "outpacing the median S&P 500 name — a common K-shape signal."
)

fig_idx = go.Figure()
fig_idx.add_trace(
    go.Scatter(x=panel["date"], y=panel["spy_norm"], name="SPY (cap-weight)", line=dict(color=AMBER, width=2.5))
)
fig_idx.add_trace(
    go.Scatter(x=panel["date"], y=panel["rsp_norm"], name="RSP (equal-weight)", line=dict(color=BLUE, width=2))
)
fig_idx.add_trace(
    go.Scatter(x=panel["date"], y=panel["iwm_norm"], name="IWM (small cap)", line=dict(color=PURPLE, width=2))
)
fig_idx.add_hline(y=0, line_color="gray", line_dash="dash")
fig_idx.update_yaxes(title_text="Return from window start (%)")
fig_idx.update_xaxes(title_text="Date")
st.plotly_chart(_layout(fig_idx, "Cap-weight vs equal-weight vs small cap"), use_container_width=True)

gap_l, gap_r = st.columns(2)
with gap_l:
    fig_cap = go.Figure()
    fig_cap.add_trace(
        go.Scatter(
            x=panel["date"],
            y=panel["cap_eq_gap"],
            name="SPY − RSP",
            line=dict(color=BLUE, width=2),
            fill="tozeroy",
        )
    )
    fig_cap.add_hline(y=0, line_color="gray", line_dash="dash")
    fig_cap.update_yaxes(title_text="Gap (pp)")
    st.plotly_chart(
        _layout(fig_cap, "Cap-weight minus equal-weight gap", show_legend=False),
        use_container_width=True,
    )

with gap_r:
    fig_ls = go.Figure()
    fig_ls.add_trace(
        go.Scatter(
            x=panel["date"],
            y=panel["large_small_gap"],
            name="SPY − IWM",
            line=dict(color=PURPLE, width=2),
            fill="tozeroy",
        )
    )
    fig_ls.add_hline(y=0, line_color="gray", line_dash="dash")
    fig_ls.update_yaxes(title_text="Gap (pp)")
    st.plotly_chart(
        _layout(fig_ls, "Large cap minus small cap gap", show_legend=False),
        use_container_width=True,
    )

# --- Breadth ---
st.subheader("Breadth participation")
st.markdown(
    "Cumulative **advance–decline line** vs **SPY**. When the index rises but the A/D line does not, "
    "participation is narrow — the upper leg of the K."
)

fig_breadth = make_subplots(specs=[[{"secondary_y": True}]])
fig_breadth.add_trace(
    go.Scatter(
        x=panel["date"],
        y=panel["ad_line_norm"],
        name="A/D line (cum. net advances)",
        line=dict(color=BLUE, width=2),
    ),
    secondary_y=False,
)
fig_breadth.add_trace(
    go.Scatter(
        x=panel["date"],
        y=panel["spy_norm"],
        name="SPY (% from start)",
        line=dict(color=AMBER, width=2),
    ),
    secondary_y=True,
)
fig_breadth.update_yaxes(title_text="Cumulative net advances", secondary_y=False)
fig_breadth.update_yaxes(title_text="SPY return (%)", secondary_y=True)
fig_breadth.update_xaxes(title_text="Date")
fig_breadth.update_layout(
    height=420,
    margin=dict(t=52, b=72, l=56, r=56),
    hovermode="x unified",
    title=dict(text="A/D line vs SPY", x=0.5, xanchor="center"),
    legend=dict(orientation="h", yanchor="top", y=-0.14, x=0.5, xanchor="center"),
)
st.plotly_chart(fig_breadth, use_container_width=True)

part_l, part_r = st.columns(2)
with part_l:
    colors = [GREEN if v >= 0 else RED for v in panel["net_advances"]]
    fig_net = go.Figure()
    fig_net.add_trace(
        go.Bar(x=panel["date"], y=panel["net_advances"], marker_color=colors, showlegend=False)
    )
    fig_net.add_hline(y=0, line_color="gray", line_dash="dash")
    fig_net.update_yaxes(title_text="Net advances")
    st.plotly_chart(
        _layout(fig_net, "Daily net advances", show_legend=False),
        use_container_width=True,
    )

with part_r:
    fig_pct = go.Figure()
    fig_pct.add_trace(
        go.Scatter(
            x=panel["date"],
            y=panel["pct_advancing"],
            name="% advancing",
            line=dict(color=BLUE, width=1.5),
        )
    )
    fig_pct.add_trace(
        go.Scatter(
            x=panel["date"],
            y=panel["pct_advancing_ma10"],
            name="10d MA",
            line=dict(color=AMBER, width=2, dash="dot"),
        )
    )
    fig_pct.add_hline(y=50, line_color="gray", line_dash="dash")
    fig_pct.update_yaxes(title_text="% advancing", range=[0, 100])
    st.plotly_chart(_layout(fig_pct, "% of stocks advancing"), use_container_width=True)

# --- Sector pairs ---
st.subheader("Sector pairs — upper leg vs lower leg proxies")
st.markdown(
    "Normalized paths for pairs that often diverge in a K-shaped split: **tech vs regional banks**, "
    "**premium vs discount retail**."
)

pair_l, pair_r = st.columns(2)
with pair_l:
    fig_tb = go.Figure()
    fig_tb.add_trace(
        go.Scatter(x=panel["date"], y=panel["xlk_norm"], name="XLK (tech)", line=dict(color=BLUE, width=2))
    )
    fig_tb.add_trace(
        go.Scatter(x=panel["date"], y=panel["kre_norm"], name="KRE (regional banks)", line=dict(color=RED, width=2))
    )
    fig_tb.add_hline(y=0, line_color="gray", line_dash="dash")
    fig_tb.update_yaxes(title_text="Return from start (%)")
    st.plotly_chart(_layout(fig_tb, "Tech vs regional banks"), use_container_width=True)

with pair_r:
    fig_pd = go.Figure()
    fig_pd.add_trace(
        go.Scatter(x=panel["date"], y=panel["lulu_norm"], name="LULU (premium)", line=dict(color=GREEN, width=2))
    )
    fig_pd.add_trace(
        go.Scatter(x=panel["date"], y=panel["dltr_norm"], name="DLTR (discount)", line=dict(color=RED, width=2))
    )
    fig_pd.add_hline(y=0, line_color="gray", line_dash="dash")
    fig_pd.update_yaxes(title_text="Return from start (%)")
    st.plotly_chart(_layout(fig_pd, "Premium vs discount retail"), use_container_width=True)

st.dataframe(
    pairs.style.format(
        {
            "SPY (%)": "{:+.1f}",
            "RSP (%)": "{:+.1f}",
            "IWM (%)": "{:+.1f}",
            "XLK (%)": "{:+.1f}",
            "KRE (%)": "{:+.1f}",
            "LULU (%)": "{:+.1f}",
            "DLTR (%)": "{:+.1f}",
            "XRT (%)": "{:+.1f}",
            "Spread (pp)": "{:+.1f}",
        }
    ),
    use_container_width=True,
    hide_index=True,
)

with st.expander("Tickers and methodology"):
    st.markdown(
        f"""
        **Bundled tickers (Massive daily bars + grouped breadth):**

        {chr(10).join(f"- **{t}** — {lbl}" for t, lbl in TICKER_LABELS.items())}

        **Breadth:** Massive `GET /v2/aggs/grouped/locale/us/market/stocks/{{date}}` — count advances vs
        declines across US equities (price ≥ $2, volume ≥ 50k, OTC excluded).

        **K-shape diagnostics:**
        1. **Cap − equal gap** = SPY normalized return − RSP normalized return
        2. **Large − small gap** = SPY − IWM
        3. **Tech − banks gap** = XLK − KRE
        4. **Premium − discount gap** = LULU − DLTR
        5. **Breadth divergence** — SPY near 63-day high while A/D line lags

        Data is downloaded once via `python download_data.py` and read from `data/` at runtime.
        """
    )
