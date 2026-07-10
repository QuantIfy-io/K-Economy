#!/usr/bin/env python3
"""Local demo warehouse when MASSIVE_API_KEY is not available."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from massive_data_engine import (
    BENCHMARK,
    BREADTH_DAILY_PATH,
    CLOSE_PANEL_PATH,
    DATA_DIR,
    METADATA_PATH,
    PANEL_PATH,
    PRICES_PATH,
    TICKERS,
    TICKER_LABELS,
    UPPER_LEG,
    LOWER_LEG,
    build_analysis_panel,
    build_close_panel,
    enrich_breadth_series,
)

RNG = np.random.default_rng(42)
START = pd.Timestamp("2024-07-08")
END = pd.Timestamp("2026-07-07")
DATES = pd.bdate_range(START, END)


def _synthetic_long() -> pd.DataFrame:
    """Synthetic prices with K-shape: SPY/XLK/LULU outperform IWM/KRE/DLTR."""
    n = len(DATES)
    # Correlated shocks; upper-leg tickers get a small positive drift
    drift = {
        "SPY": 0.00035,
        "RSP": 0.00020,
        "IWM": 0.00005,
        "XLK": 0.00045,
        "KRE": -0.00010,
        "XRT": 0.00008,
        "DLTR": -0.00005,
        "LULU": 0.00030,
    }
    vol = {
        "SPY": 0.010,
        "RSP": 0.011,
        "IWM": 0.014,
        "XLK": 0.013,
        "KRE": 0.016,
        "XRT": 0.012,
        "DLTR": 0.015,
        "LULU": 0.014,
    }
    starts = {
        "SPY": 540,
        "RSP": 170,
        "IWM": 210,
        "XLK": 220,
        "KRE": 48,
        "XRT": 78,
        "DLTR": 140,
        "LULU": 320,
    }
    rows: list[pd.DataFrame] = []
    for t in TICKERS:
        shocks = RNG.standard_normal(n) * vol[t] + drift[t]
        close = starts[t] * np.exp(np.cumsum(shocks))
        rows.append(
            pd.DataFrame(
                {
                    "date": DATES,
                    "open": close * 0.998,
                    "high": close * 1.008,
                    "low": close * 0.992,
                    "close": close,
                    "volume": RNG.integers(1_000_000, 50_000_000, n),
                    "ticker": t,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def _synthetic_breadth(spy_close: pd.Series) -> pd.DataFrame:
    """Breadth that weakens when SPY rallies — narrow participation."""
    spy_ret = spy_close.pct_change().fillna(0)
    rows = []
    ad_line = 0
    for i, d in enumerate(DATES[1:], start=1):
        base_adv = 2200 + RNG.integers(-200, 200)
        if spy_ret.iloc[i] > 0.005:
            pct_adv = RNG.uniform(42, 48)
        elif spy_ret.iloc[i] < -0.005:
            pct_adv = RNG.uniform(35, 42)
        else:
            pct_adv = RNG.uniform(48, 54)
        declines = int(base_adv * (100 - pct_adv) / pct_adv)
        advances = base_adv
        net = advances - declines
        ad_line += net
        rows.append(
            {
                "date": d,
                "advances": advances,
                "declines": declines,
                "unchanged": RNG.integers(80, 200),
                "universe": advances + declines + RNG.integers(80, 200),
                "net_advances": net,
                "ad_ratio": advances / declines if declines else float("nan"),
                "pct_advancing": pct_adv,
            }
        )
    return enrich_breadth_series(pd.DataFrame(rows))


def main() -> None:
    long_df = _synthetic_long()
    frames = {t: long_df[long_df["ticker"] == t].copy() for t in TICKERS}
    close_panel = build_close_panel(frames, TICKERS)
    breadth = _synthetic_breadth(close_panel.set_index("date")["SPY"])
    panel = build_analysis_panel(close_panel, breadth)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    long_df.to_csv(PRICES_PATH, index=False)
    close_panel.to_csv(CLOSE_PANEL_PATH, index=False)
    breadth.to_csv(BREADTH_DAILY_PATH, index=False)
    panel.to_csv(PANEL_PATH, index=False)

    meta = {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "bootstrap_demo (replace via download_data.py + Massive API)",
        "lookback_years": 2,
        "window_start": START.strftime("%Y-%m-%d"),
        "window_end": END.strftime("%Y-%m-%d"),
        "tickers": TICKERS,
        "ticker_labels": TICKER_LABELS,
        "benchmark": BENCHMARK,
        "upper_leg": UPPER_LEG,
        "lower_leg": LOWER_LEG,
        "panel_rows": len(panel),
        "panel_start": panel["date"].iloc[0].strftime("%Y-%m-%d"),
        "panel_end": panel["date"].iloc[-1].strftime("%Y-%m-%d"),
    }
    METADATA_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Bootstrap warehouse written:")
    for k, v in meta.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
