"""Market data, AMFI mutual fund NAV helpers, and Gold/Silver/Platinum Jewellery pricing."""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass

import numpy as np
import pandas as pd
import yfinance as yf

METAL_PURITY = {
    "Gold": {"24K": 1.0, "22K": 22.0 / 24.0, "18K": 18.0 / 24.0, "14K": 14.0 / 24.0},
    "Silver": {"999 Fine": 0.999, "925 Sterling": 0.925, "800 Silver": 0.800},
    "Platinum": {"950 PT": 0.950, "900 PT": 0.900},
}


@dataclass(frozen=True)
class JewelleryBreakdown:
    purity_rate_per_gram: float
    base_metal_value: float
    making_charge: float
    subtotal_before_gst: float
    gst_amount: float
    total_on_road_cost: float
    estimated_melt_value: float
    upfront_friction_pct: float


def fetch_price_panel(tickers: tuple[str, ...], start: str, end: str) -> pd.DataFrame:
    """Download split/dividend-adjusted daily close prices from Yahoo Finance."""
    if not tickers:
        return pd.DataFrame()

    raw = yf.download(
        tickers=list(tickers),
        start=start,
        end=end,
        auto_adjust=True,
        actions=False,
        progress=False,
        group_by="column",
        threads=True,
    )
    if raw is None or raw.empty:
        return pd.DataFrame()

    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" in raw.columns.get_level_values(0):
            close = raw["Close"]
        elif "Close" in raw.columns.get_level_values(-1):
            close = raw.xs("Close", axis=1, level=-1)
        else:
            return pd.DataFrame()
    else:
        if "Close" not in raw.columns:
            return pd.DataFrame()
        close = raw[["Close"]].rename(columns={"Close": tickers[0]})

    if isinstance(close, pd.Series):
        close = close.to_frame(name=tickers[0])

    close.columns = [str(c).upper() for c in close.columns]
    return close.sort_index().apply(pd.to_numeric, errors="coerce")


def fetch_latest_quotes(tickers: tuple[str, ...]) -> dict[str, float]:
    """Fetch recent closing prices for holdings valuation."""
    if not tickers:
        return {}
    panel = fetch_price_panel(
        tickers=tickers,
        start=(pd.Timestamp.today() - pd.Timedelta(days=14)).strftime("%Y-%m-%d"),
        end=(pd.Timestamp.today() + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
    )
    quotes: dict[str, float] = {}
    for t in tickers:
        col = t.upper()
        if col in panel.columns:
            s = panel[col].dropna()
            if not s.empty:
                quotes[col] = float(s.iloc[-1])
    return quotes


def fetch_amfi_nav_table(timeout: int = 12) -> pd.DataFrame:
    """Fetch latest AMFI mutual fund NAV table (scheme_code, scheme_name, nav, date)."""
    url = "https://www.amfiindia.com/spages/NAVAll.txt"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        text = resp.read().decode("utf-8", errors="replace")

    rows: list[tuple[str, str, float, str]] = []
    for line in text.splitlines():
        parts = line.split(";")
        if len(parts) < 6:
            continue
        code = parts[0].strip()
        name = parts[3].strip()
        nav_raw = parts[4].strip()
        dt = parts[5].strip()
        if not code.isdigit():
            continue
        try:
            nav = float(nav_raw)
        except ValueError:
            continue
        if np.isfinite(nav) and nav > 0:
            rows.append((code, name, nav, dt))

    return pd.DataFrame(rows, columns=["scheme_code", "scheme_name", "nav", "date"])


def estimate_metal_inr_per_gram(
    metal: str = "Gold",
    import_duty_and_gst_pct: float = 9.0,
) -> tuple[float, str]:
    """Estimate pure metal rate (INR/g) from Yahoo Futures * USDINR=X."""
    ticker_map = {"Gold": "GC=F", "Silver": "SI=F", "Platinum": "PL=F"}
    fallback_map = {"Gold": 12500.0, "Silver": 115.0, "Platinum": 3200.0}
    sym = ticker_map.get(metal, "GC=F")
    fallback = fallback_map.get(metal, 12500.0)

    try:
        quotes = fetch_latest_quotes((sym, "USDINR=X"))
        if sym in quotes and "USDINR=X" in quotes:
            base_inr_per_g = (quotes[sym] * quotes["USDINR=X"]) / 31.1034768
            retail_est = base_inr_per_g * (1.0 + import_duty_and_gst_pct / 100.0)
            return round(float(retail_est), 2), f"Derived from {sym} * USDINR=X (+duty/GST est.)"
    except Exception:
        pass
    return fallback, f"Default fallback estimate for {metal} (edit manually)"


def calculate_jewellery_price(
    base_24k_per_gram: float,
    grams: float,
    metal: str = "Gold",
    purity: str = "22K",
    making_pct: float = 12.0,
    gst_pct: float = 3.0,
    buyback_haircut_pct: float = 3.0,
) -> JewelleryBreakdown:
    factor = METAL_PURITY.get(metal, METAL_PURITY["Gold"]).get(purity, 1.0)
    purity_rate = base_24k_per_gram * factor
    base_value = purity_rate * grams
    making_charge = base_value * (making_pct / 100.0)
    subtotal = base_value + making_charge
    gst_amount = subtotal * (gst_pct / 100.0)
    total_cost = subtotal + gst_amount
    melt_value = base_value * (1.0 - buyback_haircut_pct / 100.0)
    friction_pct = ((total_cost - melt_value) / total_cost * 100.0) if total_cost > 0 else 0.0

    return JewelleryBreakdown(
        purity_rate_per_gram=purity_rate,
        base_metal_value=base_value,
        making_charge=making_charge,
        subtotal_before_gst=subtotal,
        gst_amount=gst_amount,
        total_on_road_cost=total_cost,
        estimated_melt_value=melt_value,
        upfront_friction_pct=friction_pct,
    )