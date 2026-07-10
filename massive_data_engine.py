"""Fetch, warehouse, and analyse K-shaped economy signals from Massive market data."""
from __future__ import annotations

import json
import os
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
RAW_DIR = DATA_DIR / "raw"
MASSIVE_BASE = "https://api.massive.com"
TRADING_DAYS = 252
LOOKBACK_YEARS = 2

# Cap-weight vs equal-weight, small cap, and sector pairs (upper vs lower leg proxies)
TICKERS = ["SPY", "RSP", "IWM", "XLK", "KRE", "XRT", "DLTR", "LULU"]
TICKER_LABELS = {
    "SPY": "SPY (cap-weight S&P 500)",
    "RSP": "RSP (equal-weight S&P 500)",
    "IWM": "IWM (Russell 2000)",
    "XLK": "XLK (technology)",
    "KRE": "KRE (regional banks)",
    "XRT": "XRT (retail)",
    "DLTR": "DLTR (discount retail)",
    "LULU": "LULU (premium discretionary)",
}

UPPER_LEG = ["SPY", "XLK", "LULU"]
LOWER_LEG = ["IWM", "KRE", "DLTR"]
BENCHMARK = "SPY"

MIN_PRICE = 2.0
MIN_VOLUME = 50_000

PRICES_PATH = DATA_DIR / "prices.csv"
CLOSE_PANEL_PATH = DATA_DIR / "close_panel.csv"
BREADTH_DAILY_PATH = DATA_DIR / "breadth_daily.csv"
PANEL_PATH = DATA_DIR / "k_economy_panel.csv"
METADATA_PATH = DATA_DIR / "warehouse_metadata.json"


def _api_key() -> str:
    key = os.environ.get("MASSIVE_API_KEY") or os.environ.get("POLYGON_API_KEY", "")
    if not key:
        raise ValueError(
            "Set MASSIVE_API_KEY (or POLYGON_API_KEY) to download data. "
            "Readers of the deployed app use bundled files in data/ only."
        )
    return key


def _date_window(years: int = LOOKBACK_YEARS) -> tuple[str, str]:
    end = date.today()
    start = end - timedelta(days=int(365.25 * years) + 30)
    return start.isoformat(), end.isoformat()


def fetch_daily_aggs(
    ticker: str,
    start: str,
    end: str,
    *,
    api_key: str | None = None,
) -> pd.DataFrame:
    """Daily OHLCV from Massive v2 aggregates endpoint."""
    import requests

    key = api_key or _api_key()
    url = f"{MASSIVE_BASE}/v2/aggs/ticker/{ticker}/range/1/day/{start}/{end}"
    params = {"apiKey": key, "adjusted": "true", "sort": "asc", "limit": 50000}
    resp = requests.get(url, params=params, timeout=60)
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("status") not in {"OK", "DELAYED"}:
        raise RuntimeError(f"Massive API error for {ticker}: {payload.get('error', payload)}")
    rows = payload.get("results") or []
    if not rows:
        raise RuntimeError(f"No data returned for {ticker} ({start} → {end}).")
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["t"], unit="ms", utc=True).dt.tz_convert(None).dt.normalize()
    out = df.rename(
        columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"}
    )[["date", "open", "high", "low", "close", "volume"]]
    out["ticker"] = ticker
    return out.drop_duplicates("date").sort_values("date").reset_index(drop=True)


def fetch_grouped_daily(
    trade_date: str | date,
    *,
    api_key: str | None = None,
    include_otc: bool = False,
) -> pd.DataFrame:
    """All US stock daily bars for one session from Massive grouped endpoint."""
    import requests

    key = api_key or _api_key()
    d = pd.Timestamp(trade_date).strftime("%Y-%m-%d")
    url = f"{MASSIVE_BASE}/v2/aggs/grouped/locale/us/market/stocks/{d}"
    params = {
        "apiKey": key,
        "adjusted": "true",
        "include_otc": "true" if include_otc else "false",
    }
    resp = requests.get(url, params=params, timeout=90)
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("status") not in {"OK", "DELAYED"}:
        raise RuntimeError(f"Massive API error for {d}: {payload.get('error', payload)}")
    rows = payload.get("results") or []
    if not rows:
        raise RuntimeError(f"No grouped daily rows for {d} (holiday or empty session).")
    df = pd.DataFrame(rows)
    df["date"] = pd.Timestamp(d)
    out = df.rename(
        columns={"T": "ticker", "c": "close", "v": "volume", "o": "open", "h": "high", "l": "low"}
    )
    keep = ["date", "ticker", "open", "high", "low", "close", "volume"]
    if "otc" in out.columns:
        out = out[~out["otc"].fillna(False)]
    out = out[keep].dropna(subset=["ticker", "close"])
    out["ticker"] = out["ticker"].astype(str)
    return out.reset_index(drop=True)


def _eligible_row(row: pd.Series) -> bool:
    return bool(row["close"] >= MIN_PRICE and row["volume"] >= MIN_VOLUME)


def compute_breadth_day(prev_day: pd.DataFrame, curr_day: pd.DataFrame) -> dict[str, float | int | str]:
    """Classify advances / declines from consecutive grouped-daily snapshots."""
    prev = prev_day.set_index("ticker")
    curr = curr_day.set_index("ticker")
    shared = prev.index.intersection(curr.index)
    advances = declines = unchanged = 0
    for ticker in shared:
        p = prev.loc[ticker]
        c = curr.loc[ticker]
        if isinstance(p, pd.DataFrame):
            p = p.iloc[-1]
        if isinstance(c, pd.DataFrame):
            c = c.iloc[-1]
        if not (_eligible_row(p) and _eligible_row(c)):
            continue
        prev_close = float(p["close"])
        curr_close = float(c["close"])
        if curr_close > prev_close:
            advances += 1
        elif curr_close < prev_close:
            declines += 1
        else:
            unchanged += 1
    net = advances - declines
    denom = advances + declines
    ad_ratio = float(advances / declines) if declines > 0 else float("nan")
    pct_advancing = 100.0 * advances / denom if denom > 0 else float("nan")
    return {
        "date": pd.Timestamp(curr_day["date"].iloc[0]).strftime("%Y-%m-%d"),
        "advances": advances,
        "declines": declines,
        "unchanged": unchanged,
        "universe": advances + declines + unchanged,
        "net_advances": net,
        "ad_ratio": ad_ratio,
        "pct_advancing": pct_advancing,
    }


def enrich_breadth_series(breadth: pd.DataFrame) -> pd.DataFrame:
    out = breadth.sort_values("date").reset_index(drop=True)
    out["ad_line"] = out["net_advances"].cumsum()
    out["pct_advancing_ma10"] = out["pct_advancing"].rolling(10).mean()
    return out


def build_close_panel(frames: dict[str, pd.DataFrame], tickers: list[str]) -> pd.DataFrame:
    series = [frames[t].set_index("date")["close"].rename(t) for t in tickers]
    panel = pd.concat(series, axis=1).sort_index().dropna(how="any")
    return panel.reset_index()


def build_analysis_panel(
    close_panel: pd.DataFrame,
    breadth: pd.DataFrame,
    *,
    benchmark: str = BENCHMARK,
) -> pd.DataFrame:
    """Merge ETF closes with breadth and add K-shape diagnostics."""
    panel = close_panel.copy()
    panel["date"] = pd.to_datetime(panel["date"])
    breadth = breadth.copy()
    breadth["date"] = pd.to_datetime(breadth["date"])

    panel = panel.merge(breadth, on="date", how="inner")

    for t in TICKERS:
        panel[f"{t}_ret_pct"] = 100.0 * panel[t].pct_change()

    spy = panel[benchmark]
    panel["spy_norm"] = 100.0 * (spy / spy.iloc[0] - 1.0)
    panel["rsp_norm"] = 100.0 * (panel["RSP"] / panel["RSP"].iloc[0] - 1.0)
    panel["iwm_norm"] = 100.0 * (panel["IWM"] / panel["IWM"].iloc[0] - 1.0)
    panel["cap_eq_gap"] = panel["spy_norm"] - panel["rsp_norm"]
    panel["large_small_gap"] = panel["spy_norm"] - panel["iwm_norm"]

    panel["xlk_norm"] = 100.0 * (panel["XLK"] / panel["XLK"].iloc[0] - 1.0)
    panel["kre_norm"] = 100.0 * (panel["KRE"] / panel["KRE"].iloc[0] - 1.0)
    panel["lulu_norm"] = 100.0 * (panel["LULU"] / panel["LULU"].iloc[0] - 1.0)
    panel["dltr_norm"] = 100.0 * (panel["DLTR"] / panel["DLTR"].iloc[0] - 1.0)
    panel["tech_bank_gap"] = panel["xlk_norm"] - panel["kre_norm"]
    panel["premium_discount_gap"] = panel["lulu_norm"] - panel["dltr_norm"]

    panel["ad_line_norm"] = panel["ad_line"] - panel["ad_line"].iloc[0]
    panel["spy_high_63"] = spy.rolling(63).max()
    panel["ad_line_high_63"] = panel["ad_line"].rolling(63).max()
    panel["breadth_divergence"] = (
        (spy >= panel["spy_high_63"] * 0.995)
        & (panel["ad_line"] < panel["ad_line_high_63"] * 0.97)
    )
    return panel.dropna(subset=[benchmark]).reset_index(drop=True)


def _iter_candidate_dates(start: str, end: str) -> list[str]:
    days = pd.bdate_range(start=start, end=end)
    return [d.strftime("%Y-%m-%d") for d in days]


def download_and_warehouse(
    *,
    years: int = LOOKBACK_YEARS,
    api_key: str | None = None,
    pause_sec: float = 0.15,
    tickers: list[str] | None = None,
) -> dict[str, object]:
    """Pull ETF prices + grouped-daily breadth from Massive and write CSV warehouse."""
    key = api_key or _api_key()
    tickers = tickers or TICKERS
    start, end = _date_window(years)

    long_rows: list[pd.DataFrame] = []
    for t in tickers:
        long_rows.append(fetch_daily_aggs(t, start, end, api_key=key))
        time.sleep(pause_sec)
    long_df = pd.concat(long_rows, ignore_index=True)
    frames = {t: long_df[long_df["ticker"] == t].copy() for t in tickers}
    close_panel = build_close_panel(frames, tickers)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    snapshots: list[pd.DataFrame] = []
    for d in _iter_candidate_dates(start, end):
        try:
            snap = fetch_grouped_daily(d, api_key=key)
        except Exception:
            continue
        snap.to_csv(RAW_DIR / f"grouped_{d}.csv", index=False)
        snapshots.append(snap)
        time.sleep(pause_sec)

    if len(snapshots) < 2:
        raise RuntimeError("Need at least two trading days of grouped daily data.")

    snapshots.sort(key=lambda df: df["date"].iloc[0])
    breadth_rows: list[dict[str, float | int | str]] = []
    for prev, curr in zip(snapshots, snapshots[1:]):
        breadth_rows.append(compute_breadth_day(prev, curr))

    breadth = enrich_breadth_series(pd.DataFrame(breadth_rows))
    breadth["date"] = pd.to_datetime(breadth["date"])
    panel = build_analysis_panel(close_panel, breadth)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    long_df.to_csv(PRICES_PATH, index=False)
    close_panel.to_csv(CLOSE_PANEL_PATH, index=False)
    breadth.to_csv(BREADTH_DAILY_PATH, index=False)
    panel.to_csv(PANEL_PATH, index=False)

    meta = {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "Massive.com",
        "lookback_years": years,
        "window_start": start,
        "window_end": end,
        "tickers": tickers,
        "ticker_labels": TICKER_LABELS,
        "benchmark": BENCHMARK,
        "upper_leg": UPPER_LEG,
        "lower_leg": LOWER_LEG,
        "filters": {"min_price_usd": MIN_PRICE, "min_volume": MIN_VOLUME, "include_otc": False},
        "breadth_rows": len(breadth),
        "panel_rows": len(panel),
        "panel_start": panel["date"].iloc[0].strftime("%Y-%m-%d"),
        "panel_end": panel["date"].iloc[-1].strftime("%Y-%m-%d"),
    }
    METADATA_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_warehouse_metadata() -> dict[str, object]:
    if not METADATA_PATH.exists():
        return {}
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def load_warehouse_panel() -> pd.DataFrame:
    if not PANEL_PATH.exists():
        raise FileNotFoundError(
            f"Missing warehouse file: {PANEL_PATH}. Run: python download_data.py"
        )
    panel = pd.read_csv(PANEL_PATH, parse_dates=["date"])
    return panel.sort_values("date").reset_index(drop=True)


def load_breadth_daily() -> pd.DataFrame:
    if not BREADTH_DAILY_PATH.exists():
        raise FileNotFoundError(
            f"Missing warehouse file: {BREADTH_DAILY_PATH}. Run: python download_data.py"
        )
    df = pd.read_csv(BREADTH_DAILY_PATH, parse_dates=["date"])
    return df.sort_values("date").reset_index(drop=True)


def slice_panel(panel: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Return analysis rows for the selected date window."""
    mask = (panel["date"] >= start) & (panel["date"] <= end)
    out = panel.loc[mask].copy()
    if out.empty:
        raise ValueError("No data in the selected date range.")
    return _rebase_window(out)


def _rebase_window(panel: pd.DataFrame) -> pd.DataFrame:
    """Re-normalize indexed series so the window starts at 0%."""
    out = panel.sort_values("date").reset_index(drop=True)
    spy = out[BENCHMARK]
    out["spy_norm"] = 100.0 * (spy / spy.iloc[0] - 1.0)
    out["rsp_norm"] = 100.0 * (out["RSP"] / out["RSP"].iloc[0] - 1.0)
    out["iwm_norm"] = 100.0 * (out["IWM"] / out["IWM"].iloc[0] - 1.0)
    out["cap_eq_gap"] = out["spy_norm"] - out["rsp_norm"]
    out["large_small_gap"] = out["spy_norm"] - out["iwm_norm"]
    out["xlk_norm"] = 100.0 * (out["XLK"] / out["XLK"].iloc[0] - 1.0)
    out["kre_norm"] = 100.0 * (out["KRE"] / out["KRE"].iloc[0] - 1.0)
    out["lulu_norm"] = 100.0 * (out["LULU"] / out["LULU"].iloc[0] - 1.0)
    out["dltr_norm"] = 100.0 * (out["DLTR"] / out["DLTR"].iloc[0] - 1.0)
    out["tech_bank_gap"] = out["xlk_norm"] - out["kre_norm"]
    out["premium_discount_gap"] = out["lulu_norm"] - out["dltr_norm"]
    out["ad_line_norm"] = out["ad_line"] - out["ad_line"].iloc[0]
    out["spy_high_63"] = spy.rolling(63, min_periods=1).max()
    out["ad_line_high_63"] = out["ad_line"].rolling(63, min_periods=1).max()
    out["breadth_divergence"] = (
        (spy >= out["spy_high_63"] * 0.995)
        & (out["ad_line"] < out["ad_line_high_63"] * 0.97)
    )
    return out


def summary_metrics(panel: pd.DataFrame) -> dict[str, float | str | int]:
    latest = panel.iloc[-1]
    upper_rets = [100.0 * (panel[t].iloc[-1] / panel[t].iloc[0] - 1.0) for t in UPPER_LEG]
    lower_rets = [100.0 * (panel[t].iloc[-1] / panel[t].iloc[0] - 1.0) for t in LOWER_LEG]
    return {
        "start_date": panel["date"].iloc[0].date().isoformat(),
        "end_date": panel["date"].iloc[-1].date().isoformat(),
        "n_days": len(panel),
        "spy_change_pct": float(latest["spy_norm"]),
        "rsp_change_pct": float(latest["rsp_norm"]),
        "iwm_change_pct": float(latest["iwm_norm"]),
        "cap_eq_gap": float(latest["cap_eq_gap"]),
        "large_small_gap": float(latest["large_small_gap"]),
        "tech_bank_gap": float(latest["tech_bank_gap"]),
        "premium_discount_gap": float(latest["premium_discount_gap"]),
        "avg_pct_advancing": float(panel["pct_advancing"].mean()),
        "latest_pct_advancing": float(latest["pct_advancing"]),
        "ad_line_change": int(latest["ad_line_norm"]),
        "divergence_days": int(panel["breadth_divergence"].sum()),
        "avg_upper_leg_pct": float(np.mean(upper_rets)),
        "avg_lower_leg_pct": float(np.mean(lower_rets)),
        "leg_spread": float(np.mean(upper_rets) - np.mean(lower_rets)),
    }


def study_verdict(metrics: dict[str, float | str | int]) -> tuple[str, str]:
    spy = float(metrics["spy_change_pct"])
    gap = float(metrics["cap_eq_gap"])
    leg_spread = float(metrics["leg_spread"])
    ad_chg = int(metrics["ad_line_change"])
    div_days = int(metrics["divergence_days"])

    if spy > 3 and gap > 2 and ad_chg < 0:
        title = "Classic K-shape — cap-weight up, breadth and equal-weight lag"
        body = (
            f"**SPY {spy:+.1f}%** vs **RSP {float(metrics['rsp_change_pct']):+.1f}%** "
            f"(gap **{gap:+.1f} pp**). A/D line fell **{ad_chg:,}** — megacaps carrying the index."
        )
    elif spy > 3 and leg_spread > 4:
        title = "Upper leg outperforming — sector bifurcation"
        body = (
            f"Upper-leg proxies averaged **{float(metrics['avg_upper_leg_pct']):+.1f}%** vs "
            f"lower-leg **{float(metrics['avg_lower_leg_pct']):+.1f}%** "
            f"(spread **{leg_spread:+.1f} pp**). Tech/banks gap: **{float(metrics['tech_bank_gap']):+.1f} pp**."
        )
    elif spy < -3 and float(metrics["iwm_change_pct"]) < spy - 2:
        title = "Lower leg taking more pain — small caps underperforming"
        body = (
            f"**SPY {spy:+.1f}%** but **IWM {float(metrics['iwm_change_pct']):+.1f}%** — "
            f"large/small gap **{float(metrics['large_small_gap']):+.1f} pp**."
        )
    elif div_days >= 3:
        title = "Breadth divergence flagged — index near highs, participation weak"
        body = (
            f"**{div_days}** session(s) with index near 63-day highs while the A/D line lagged. "
            f"Latest % advancing: **{float(metrics['latest_pct_advancing']):.0f}%**."
        )
    else:
        title = "Mixed signals — watch cap vs equal-weight and sector pairs"
        body = (
            f"SPY **{spy:+.1f}%**, cap–equal gap **{gap:+.1f} pp**, "
            f"premium–discount gap **{float(metrics['premium_discount_gap']):+.1f} pp**. "
            f"Avg % advancing: **{float(metrics['avg_pct_advancing']):.0f}%**."
        )
    return title, body


def sector_pair_table(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    pairs = [
        ("Cap-weight vs equal-weight", "SPY", "RSP"),
        ("Large vs small cap", "SPY", "IWM"),
        ("Tech vs regional banks", "XLK", "KRE"),
        ("Premium vs discount retail", "LULU", "DLTR"),
        ("Retail sector", "XRT", "SPY"),
    ]
    for label, left, right in pairs:
        l_ret = 100.0 * (panel[left].iloc[-1] / panel[left].iloc[0] - 1.0)
        r_ret = 100.0 * (panel[right].iloc[-1] / panel[right].iloc[0] - 1.0)
        rows.append(
            {
                "Pair": label,
                f"{left} (%)": l_ret,
                f"{right} (%)": r_ret,
                "Spread (pp)": l_ret - r_ret,
            }
        )
    return pd.DataFrame(rows)
