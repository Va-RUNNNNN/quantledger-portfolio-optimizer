"""Historical monthly SIP simulation and future corpus projections."""

from __future__ import annotations

import numpy as np
import pandas as pd


def simulate_monthly_sip(
    price_series: pd.Series,
    monthly_amount: float,
    months: int = 36,
) -> dict[str, object]:
    """Simulate recurring monthly SIP purchases on the last available price of each month."""
    s = price_series.dropna().sort_index()
    if s.empty or monthly_amount <= 0:
        return {
            "total_invested": 0.0,
            "current_value": 0.0,
            "units": 0.0,
            "pnl": 0.0,
            "return_pct": 0.0,
            "schedule": pd.DataFrame(columns=["Date", "NAV", "Units", "Invested", "Value"]),
        }

    monthly_prices = s.resample("ME").last().dropna().tail(max(1, months))
    units_total = 0.0
    invested_total = 0.0
    records = []

    for dt, px in monthly_prices.items():
        if px <= 0:
            continue
        bought = monthly_amount / float(px)
        units_total += bought
        invested_total += monthly_amount
        records.append(
            {
                "Date": dt,
                "NAV": float(px),
                "Units": units_total,
                "Invested": invested_total,
                "Value": units_total * float(px),
            }
        )

    schedule = pd.DataFrame(records)
    current_value = float(schedule["Value"].iloc[-1]) if not schedule.empty else 0.0
    pnl = current_value - invested_total
    ret_pct = (pnl / invested_total * 100.0) if invested_total > 0 else 0.0

    return {
        "total_invested": invested_total,
        "current_value": current_value,
        "units": units_total,
        "pnl": pnl,
        "return_pct": ret_pct,
        "schedule": schedule,
    }


def project_future_sip(
    monthly_amount: float,
    annual_return_pct: float,
    years: int,
    step_up_pct: float = 0.0,
    existing_corpus: float = 0.0,
) -> pd.DataFrame:
    """Year-by-year future projection with optional annual SIP step-up."""
    r = annual_return_pct / 100.0
    monthly_r = (1.0 + r) ** (1.0 / 12.0) - 1.0

    corpus = float(existing_corpus)
    invested = float(existing_corpus)
    current_sip = float(monthly_amount)
    rows = [{"Year": 0, "Invested": invested, "Projected Corpus": corpus}]

    for yr in range(1, years + 1):
        for _ in range(12):
            corpus = corpus * (1.0 + monthly_r) + current_sip
            invested += current_sip
        rows.append({"Year": yr, "Invested": invested, "Projected Corpus": corpus})
        current_sip *= 1.0 + (step_up_pct / 100.0)

    return pd.DataFrame(rows)