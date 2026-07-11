"""Streamlit: K-shaped economy — cap-weight vs equal-weight, breadth, sector pairs."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from massive_data_engine import (
    DEFAULT_SECTOR_LEFT,
    DEFAULT_SECTOR_RIGHT,
    SECTOR_LABELS,
    SECTOR_TICKERS,
    TICKER_LABELS,
    load_warehouse_metadata,
    load_warehouse_panel,
    normalized_return_pct,
    pair_window_returns,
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


def _plot_explainer(title: str, body: str) -> None:
    with st.expander(title):
        st.markdown(body)


@st.cache_data
def _load_full_panel(_warehouse_version: str) -> pd.DataFrame:
    return load_warehouse_panel()


st.title("K-Shaped Economy")

st.markdown(
    """
    **Question:** Is the headline index telling one story while large parts of the market tell another?

    This app charts **K-shape fingerprints** in US equities: **cap-weight vs equal-weight** paths,
    **market breadth** participation, and a configurable **sector pair** (default: tech vs financials).
    """
)

meta = load_warehouse_metadata()
# if meta:
#     st.caption(
#         f"Bundled snapshot: **{meta.get('panel_start')}** → **{meta.get('panel_end')}** "
#         f"(source: {meta.get('source', 'warehouse')})."
#     )

try:
    warehouse_version = str(meta.get("downloaded_at_utc", ""))
    full_panel = _load_full_panel(warehouse_version)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.info("Run `python bootstrap_warehouse.py` for demo data, or `python download_data.py` with a Massive API key.")
    st.stop()

min_date = full_panel["date"].min().date()
max_date = full_panel["date"].max().date()

warehouse_sectors = [t for t in SECTOR_TICKERS if t in full_panel.columns]
if not warehouse_sectors:
    st.error("No sector tickers found in warehouse. Re-run download_data.py or bootstrap_warehouse.py.")
    st.stop()

if "applied_params" not in st.session_state:
    st.session_state.applied_params = {
        "start": min_date,
        "end": max_date,
        "sector_left": DEFAULT_SECTOR_LEFT if DEFAULT_SECTOR_LEFT in warehouse_sectors else warehouse_sectors[0],
        "sector_right": DEFAULT_SECTOR_RIGHT if DEFAULT_SECTOR_RIGHT in warehouse_sectors else warehouse_sectors[1],
    }

st.sidebar.header("Inputs")
st.sidebar.caption(
    f"Available: **{min_date}** → **{max_date}** · "
    f"**{len(warehouse_sectors)}** sector ETFs"
)

applied = st.session_state.applied_params
sector_options = {t: SECTOR_LABELS.get(t, TICKER_LABELS.get(t, t)) for t in warehouse_sectors}

with st.sidebar.form("inputs"):
    form_start = st.date_input("Start date", value=applied["start"], min_value=min_date, max_value=max_date)
    form_end = st.date_input("End date", value=applied["end"], min_value=min_date, max_value=max_date)
    st.markdown("**Sector pair**")
    form_sector_left = st.selectbox(
        "Sector A",
        options=warehouse_sectors,
        index=warehouse_sectors.index(applied["sector_left"])
        if applied["sector_left"] in warehouse_sectors
        else 0,
        format_func=lambda t: sector_options[t],
    )
    form_sector_right = st.selectbox(
        "Sector B",
        options=warehouse_sectors,
        index=warehouse_sectors.index(applied["sector_right"])
        if applied["sector_right"] in warehouse_sectors
        else min(1, len(warehouse_sectors) - 1),
        format_func=lambda t: sector_options[t],
    )
    submitted = st.form_submit_button("Submit", type="primary")

if submitted:
    if form_start > form_end:
        st.sidebar.error("Start date must be on or before end date.")
    elif form_sector_left == form_sector_right:
        st.sidebar.error("Sector pair must be two different tickers.")
    else:
        st.session_state.applied_params = {
            "start": form_start,
            "end": form_end,
            "sector_left": form_sector_left,
            "sector_right": form_sector_right,
        }

start_date = st.session_state.applied_params["start"]
end_date = st.session_state.applied_params["end"]
sector_left = st.session_state.applied_params["sector_left"]
sector_right = st.session_state.applied_params["sector_right"]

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
pairs = sector_pair_table(panel, sector_left=sector_left, sector_right=sector_right)
sector_left_lbl = TICKER_LABELS.get(sector_left, sector_left)
sector_right_lbl = TICKER_LABELS.get(sector_right, sector_right)
sector_left_ret, sector_right_ret, sector_spread = pair_window_returns(panel, sector_left, sector_right)

m1, m2, m3, m4, m5, m6 = st.columns(6)
m1.metric("SPY", f"{metrics['spy_change_pct']:+.1f}%")
m2.metric("RSP", f"{metrics['rsp_change_pct']:+.1f}%")
m3.metric("IWM", f"{metrics['iwm_change_pct']:+.1f}%")
m4.metric("Cap − equal gap", f"{metrics['cap_eq_gap']:+.1f} pp")
m5.metric("% advancing (avg)", f"{metrics['avg_pct_advancing']:.0f}%")
m6.metric("Leg spread", f"{metrics['leg_spread']:+.1f} pp")

with st.expander("How the headline metrics are calculated"):
    st.markdown(
        """
        All six tiles use the **selected date window** only. Prices are rebased so the window
        **start date = 0%** return.

        | Metric | Calculation |
        |--------|-------------|
        | **SPY** | Total % change in **SPY** (cap-weight S&P 500) from window start to end |
        | **RSP** | Total % change in **RSP** (equal-weight S&P 500) over the same window |
        | **IWM** | Total % change in **IWM** (Russell 2000 / small cap) over the same window |
        | **Cap − equal gap** | **SPY % − RSP %** (percentage points). Positive → megacaps outpacing the median S&P name |
        | **% advancing (avg)** | Mean daily **% of US stocks that closed up** vs the prior session (see breadth below) |
        | **Leg spread** | Average return of upper-leg proxies (**SPY, XLK, XLY**) minus lower-leg proxies (**IWM, XLF, XLP**), in pp |

        Formula for each ETF return over the window:

        `Return % = 100 × (price_end / price_start − 1)`

        **What is the advance–decline (A/D) line?**

        Each session, this app counts US stocks (from Massive grouped daily bars) whose close is
        **higher** than the prior close (**advances**) vs **lower** (**declines**).

        - **Net advances** = advances − declines
        - **A/D line** = running sum of net advances across sessions (starts at the first net-advances reading in the window)

        The **level** of the A/D line is arbitrary; the **slope and divergences** matter. If **SPY**
        rises but the A/D line falls, fewer stocks are participating — a narrow rally and a common
        K-shape warning sign.

        The caption below also reports **A/D line change** (net change in the cumulative line over
        your window) and **breadth divergence days** (sessions where SPY is near a 63-day high but
        the A/D line lags).
        """
    )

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
    """
    Three benchmarks, three views of the US equity market:

    - **SPY** — tracks the **S&P 500** with **cap-weighting**: larger companies count more.
      A 2% move in a megacap can move SPY even when most stocks are flat. This is the headline
      index most news and risk limits reference.
    - **RSP** — holds the **same ~500 S&P stocks** but **equal-weighted**: every name counts the
      same. RSP reflects the **median** large-cap experience better than SPY when leadership is
      narrow.
    - **IWM** — tracks the **Russell 2000**, a broad **small-cap** index. When IWM lags SPY,
      large caps are carrying the tape; when it leads, risk appetite may be broadening into
      smaller names.

    Below, all three are plotted as normalized **% change from your window start**. A rising
    **cap − equal gap** (SPY minus RSP) means megacaps are outpacing the median S&P name — a
    common K-shape signal.
    """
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
_plot_explainer(
    "What this plot shows — cap-weight vs equal-weight vs small cap",
    """
    Overlays **three rebased return paths** for your date window (0% at the start date):

    - **SPY** — cap-weighted large-cap benchmark (headline index)
    - **RSP** — equal-weight S&P 500 (typical large-cap name)
    - **IWM** — Russell 2000 small caps

    **How to read it:** Lines that diverge tell different stories. SPY above RSP → megacaps
    leading the S&P; SPY above IWM → large caps beating small caps. Parallel lines → broad,
    shared participation. Fanning out → K-shape risk (winners and laggards splitting).
    """,
)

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
    _plot_explainer(
        "What this plot shows — cap − equal gap",
        """
        Plots **SPY return % − RSP return %** day by day (percentage points).

        - **Above zero** — cap-weighted S&P is outperforming the equal-weight S&P (megacap tilt)
        - **Below zero** — the median S&P name is keeping pace or beating the cap-weight index
        - **Rising trend** — narrow leadership widening over your window

        This is one of the clearest index-level K-shape diagnostics: a strong SPY with a
        growing positive gap often means the headline index is not representative of the full market.
        """,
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
    _plot_explainer(
        "What this plot shows — large − small gap",
        """
        Plots **SPY return % − IWM return %** day by day (percentage points).

        - **Above zero** — large caps (S&P 500) outperforming small caps (Russell 2000)
        - **Below zero** — small caps leading; risk appetite may be broadening
        - **Widening gap** — bifurcation between big and small company performance

        Useful when the cap-weight index looks healthy but smaller companies are not participating
        in the rally — a lower-leg signal in K-shaped recoveries.
        """,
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
_plot_explainer(
    "What this plot shows — A/D line vs SPY",
    """
    Dual-axis chart comparing **market breadth** (left) to **SPY** (right), both rebased to
    your window start.

    - **Blue (left axis)** — cumulative **advance–decline line**: running sum of
      (advancing stocks − declining stocks) each session across US equities
    - **Orange (right axis)** — SPY % return from window start

    **How to read it:** Ideally SPY and the A/D line rise together (broad rally). **Bearish
    divergence** — SPY makes new highs while the A/D line flatlines or falls — means fewer
    stocks are participating; the index move is concentrated in fewer names (upper leg of the K).
    """,
)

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
    _plot_explainer(
        "What this plot shows — daily net advances",
        """
        **Bar chart** of net advancing issues each session:

        `Net advances = advancing stocks − declining stocks`

        - **Green bars** — more stocks closed up than down (positive breadth day)
        - **Red bars** — more decliners than advancers (negative breadth day)

        Shows day-to-day participation, not cumulative. Clusters of red bars during an SPY
        uptrend suggest the index is rising on narrow support.
        """,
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
    _plot_explainer(
        "What this plot shows — % of stocks advancing",
        """
        Daily share of US stocks that **closed higher** than the prior session's close:

        `% advancing = 100 × advances ÷ (advances + declines)`

        - **50% line** — neutral (as many advancers as decliners)
        - **Solid blue** — daily reading
        - **Dotted orange** — 10-day moving average (smoother trend)

        Sustained readings **below 50%** while SPY rises flag weak participation. Readings
        **above 60%** suggest a broadly supported rally.
        """,
    )

# --- Sector pairs ---
st.subheader("Sector pair")
st.markdown(
    f"Normalized paths for **{sector_left_lbl}** vs **{sector_right_lbl}** "
    f"(spread **{sector_spread:+.1f} pp** over the window). "
    "Change sectors in the sidebar and click **Submit**."
)

fig_sector = go.Figure()
fig_sector.add_trace(
    go.Scatter(
        x=panel["date"],
        y=normalized_return_pct(panel, sector_left),
        name=sector_left_lbl,
        line=dict(color=BLUE, width=2),
    )
)
fig_sector.add_trace(
    go.Scatter(
        x=panel["date"],
        y=normalized_return_pct(panel, sector_right),
        name=sector_right_lbl,
        line=dict(color=RED, width=2),
    )
)
fig_sector.add_hline(y=0, line_color="gray", line_dash="dash")
fig_sector.update_yaxes(title_text="Return from start (%)")
st.plotly_chart(
    _layout(fig_sector, f"{sector_left} vs {sector_right}"),
    use_container_width=True,
)
_plot_explainer(
    f"What this plot shows — {sector_left} vs {sector_right}",
    f"""
    Compares **{sector_left_lbl}** and **{sector_right_lbl}** as normalized **% returns**
    from your window start (0% at the first date).

    - **Blue** — Sector A ({sector_left})
    - **Red** — Sector B ({sector_right})

    **How to read it:** Diverging lines show sector bifurcation — one part of the economy
    outperforming another. The end-of-window spread is **{sector_spread:+.1f} pp** (Sector A minus
    Sector B). Pick different sectors in the sidebar to test K-shape pairs (e.g. tech vs
    financials, energy vs utilities).
    """,
)

st.dataframe(
    pairs.style.format(
        {
            "Left (%)": "{:+.1f}",
            "Right (%)": "{:+.1f}",
            "Spread (pp)": "{:+.1f}",
        }
    ),
    use_container_width=True,
    hide_index=True,
)
_plot_explainer(
    "What this table shows — pair comparison summary",
    f"""
    End-of-window **total returns** and **spreads** for key K-shape pairs over your selected dates.
    Each row compares two series rebased to 0% at the window start:

    | Row | Left | Right | Spread meaning |
    |-----|------|-------|----------------|
    | Cap-weight vs equal-weight | SPY | RSP | Positive → megacaps beating median S&P name |
    | Large vs small cap | SPY | IWM | Positive → large caps beating small caps |
    | Your sector pair | {sector_left} | {sector_right} | Positive → Sector A beating Sector B |

    **Left (%)** and **Right (%)** are total % changes from start to end of the window.
    **Spread (pp)** = Left % − Right % in percentage points — a single-number summary of
    bifurcation for each pair.
    """,
)
