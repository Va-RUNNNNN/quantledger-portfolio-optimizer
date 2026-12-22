"""Unified multi-broker holdings importer (Groww, Zerodha, Generic CSV, Demo)."""

from __future__ import annotations

import io
import pandas as pd

STANDARD_COLS = ["Broker", "Asset_Class", "Ticker", "Qty", "Avg_Price"]


def get_demo_holdings() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"Broker": "Zerodha", "Asset_Class": "Equity", "Ticker": "TCS.NS", "Qty": 18, "Avg_Price": 3650.0},
            {"Broker": "Zerodha", "Asset_Class": "Equity", "Ticker": "HDFCBANK.NS", "Qty": 45, "Avg_Price": 1580.0},
            {"Broker": "Groww", "Asset_Class": "Equity", "Ticker": "INFY.NS", "Qty": 35, "Avg_Price": 1490.0},
            {"Broker": "Groww", "Asset_Class": "Equity", "Ticker": "ITC.NS", "Qty": 140, "Avg_Price": 445.0},
            {"Broker": "Groww", "Asset_Class": "Gold ETF", "Ticker": "GOLDBEES.NS", "Qty": 260, "Avg_Price": 58.0},
            {"Broker": "INDmoney", "Asset_Class": "US Equity", "Ticker": "NVDA", "Qty": 4, "Avg_Price": 115.0},
        ]
    )


def parse_broker_csv(file_bytes: bytes, broker_name: str, default_asset_class: str = "Equity") -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(file_bytes))
    lower_map = {c.lower().strip(): c for c in df.columns}

    ticker_col = next((lower_map[k] for k in ("ticker", "symbol", "stock name", "trading symbol", "instrument") if k in lower_map), None)
    qty_col = next((lower_map[k] for k in ("qty", "quantity", "shares", "units") if k in lower_map), None)
    price_col = next((lower_map[k] for k in ("avg_price", "average price", "avg buy price", "buy price", "cost price") if k in lower_map), None)

    if not all([ticker_col, qty_col, price_col]):
        raise ValueError(f"Could not detect Ticker/Qty/Avg Price columns in {broker_name} CSV.")

    out = pd.DataFrame(
        {
            "Broker": broker_name,
            "Asset_Class": default_asset_class,
            "Ticker": df[ticker_col].astype(str).str.strip().str.upper(),
            "Qty": pd.to_numeric(df[qty_col], errors="coerce"),
            "Avg_Price": pd.to_numeric(df[price_col], errors="coerce"),
        }
    )
    out = out.dropna(subset=["Ticker", "Qty", "Avg_Price"])
    out = out[out["Qty"] > 0]
    return out[STANDARD_COLS].reset_index(drop=True)