from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from broker_parser import get_demo_holdings, parse_broker_csv
from data_sources import (
    METAL_PURITY,
    calculate_jewellery_price,
    estimate_metal_inr_per_gram,
    fetch_amfi_nav_table,
    fetch_latest_quotes,
    fetch_price_panel,
)
from optimizer import efficient_frontier, optimize_weights, portfolio_stats, risk_contributions
from sip_engine import project_future_sip, simulate_monthly_sip

st.set_page_config(page_title="QuantLedger | Multi-Asset Terminal", page_icon="◈", layout="wide")

st.markdown(
    """
    <style>
      .stApp { background:radial-gradient(circle at top right, #111c2d 0%, #090d14 45%, #070a0f 100%); color:#e6edf3; }
      [data-testid="stSidebar"] { background:#0d131c; border-right:1px solid #1e293b; }
      .hero-title { font-size:2.1rem; font-weight:800; letter-spacing:-0.02em; margin-bottom:2px; background:linear-gradient(90deg, #f8fafc, #2dd4bf); -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
      .hero-sub { color:#94a3b8; font-size:0.92rem; margin-bottom:18px; }
      .kpi { background:linear-gradient(145deg, rgba(19,27,39,0.95), rgba(12,18,27,0.95)); border:1px solid #243244; border-radius:14px; padding:16px 18px; box-shadow:0 8px 24px rgba(0,0,0,0.28); }
      .kpi-lbl { color:#94a3b8; font-size:.72rem; font-weight:600; text-transform:uppercase; letter-spacing:.08em; }
      .kpi-val { color:#f8fafc; font-size:1.65rem; font-weight:700; margin-top:4px; }
      .kpi-sub { color:#2dd4bf; font-size:.80rem; margin-top:3px; font-weight:500; }
      .kpi-neg { color:#f87171; }
      div[data-baseweb="tab-list"] { gap:8px; border-bottom:1px solid #1e293b; padding-bottom:6px; }
      button[data-baseweb="tab"] { background:#111827 !important; border:1px solid #1f2937 !important; border-radius:8px !important; padding:8px 16px !important; color:#cbd5e1 !important; }
      button[data-baseweb="tab"][aria-selected="true"] { background:#0f2a2a !important; border-color:#2dd4bf !important; color:#2dd4bf !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

TRADING_DAYS = 252
COLORS = ["#2dd4bf", "#f59e0b", "#60a5fa", "#c084fc", "#f87171", "#34d399", "#fbbf24", "#94a3b8"]


def kpi_card(label: str, value: str, sub: str, negative: bool = False) -> None:
    sub_cls = "kpi-sub kpi-neg" if negative else "kpi-sub"
    st.markdown(
        f'<div class="kpi"><div class="kpi-lbl">{label}</div><div class="kpi-val">{value}</div><div class="{sub_cls}">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def main() -> None:
    with st.sidebar:
        st.markdown("## ◈ QuantLedger")
        st.caption("Unified Terminal · Trends · Optimizer · Metals")
        use_demo = st.toggle("Use Demo Holdings", value=True)

        uploaded_frames: list[pd.DataFrame] = []
        with st.expander("Import Broker CSV (Optional)", expanded=False):
            for broker in ("Groww", "Zerodha", "INDmoney", "Other CSV"):
                f = st.file_uploader(f"{broker} CSV", type=["csv"], key=f"up_{broker}")
                if f is not None:
                    try:
                        uploaded_frames.append(parse_broker_csv(f.getvalue(), broker))
                    except Exception as exc:
                        st.error(f"{broker}: {exc}")

        st.markdown("---")
        years = st.select_slider("History Window (Years)", options=[1, 2, 3, 5, 10], value=3)
        rf_pct = st.number_input("Risk-Free Rate (%)", min_value=0.0, max_value=15.0, value=6.5, step=0.25)
        cap_pct = st.slider("Max Weight per Asset (%)", min_value=15, max_value=100, value=45, step=5)
        objective = st.selectbox("Objective", ["Maximize Sharpe ratio", "Minimum volatility"])
        currency_sym = st.selectbox("Display Currency", ["₹", "$"], index=0)

    if uploaded_frames:
        holdings = pd.concat(uploaded_frames, ignore_index=True)
    elif use_demo:
        holdings = get_demo_holdings()
    else:
        st.info("Enable Demo Holdings or import a broker CSV from the sidebar.")
        return

    tickers = tuple(dict.fromkeys(holdings["Ticker"].str.upper().tolist()))
    end_dt = (date.today() + timedelta(days=1)).isoformat()
    start_dt = (date.today() - timedelta(days=round(years * 365.25))).isoformat()

    with st.spinner("Fetching live market history & quotes..."):
        prices = fetch_price_panel(tickers, start_dt, end_dt)
        quotes = fetch_latest_quotes(tickers)

    holdings = holdings.copy()
    holdings["LTP"] = holdings["Ticker"].map(lambda t: quotes.get(t, np.nan))
    holdings["Current_Value"] = holdings["Qty"] * holdings["LTP"].fillna(holdings["Avg_Price"])
    holdings["Invested"] = holdings["Qty"] * holdings["Avg_Price"]
    holdings["PnL"] = holdings["Current_Value"] - holdings["Invested"]
    holdings["PnL_%"] = np.where(holdings["Invested"] > 0, (holdings["PnL"] / holdings["Invested"]) * 100.0, 0.0)

    total_val = float(holdings["Current_Value"].sum())
    total_inv = float(holdings["Invested"].sum())
    total_pnl = total_val - total_inv
    pnl_pct = (total_pnl / total_inv * 100.0) if total_inv else 0.0

    st.markdown('<div class="hero-title">QuantLedger Investment Terminal</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Cross-broker holdings · Live trend visualizer · Markowitz rebalancing · Gold/Silver/Platinum estimator</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Portfolio Value", f"{currency_sym}{total_val:,.0f}", f"{len(tickers)} unique assets")
    with c2:
        kpi_card("Total Invested", f"{currency_sym}{total_inv:,.0f}", "Combined cost basis")
    with c3:
        sign = "+" if total_pnl >= 0 else ""
        kpi_card("Unrealized P&L", f"{sign}{currency_sym}{total_pnl:,.0f}", f"{sign}{pnl_pct:.1f}% overall", negative=(total_pnl < 0))
    with c4:
        kpi_card("Brokers Merged", f"{holdings['Broker'].nunique()}", ", ".join(sorted(holdings["Broker"].unique())))

    st.write("")
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Trend Visualizer",
        "Unified Holdings",
        "Optimizer & Rebalance",
        "SIP & Mutual Funds",
        "Jewellery (Gold/Silver/PT)",
    ])

    with tab1:
        st.subheader("Market & Asset Trend Visualizer")
        if prices.empty:
            st.warning("No historical price data available right now.")
        else:
            norm = prices.ffill().dropna(how="all")
            norm_base = (norm / norm.bfill().iloc[0]) * 100.0
            fig_norm = px.line(
                norm_base,
                title=f"Normalized Performance Comparison ({years}Y, Base = 100)",
                color_discrete_sequence=COLORS,
                template="plotly_dark",
            )
            fig_norm.update_layout(
                height=390,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15,23,42,0.45)",
                xaxis_title="Date",
                yaxis_title="Growth Index (100 = Start)",
                legend_title="Asset",
            )
            st.plotly_chart(fig_norm, use_container_width=True)

            t_left, t_right = st.columns([1.2, 0.8], gap="large")
            with t_left:
                focus = st.selectbox("Inspect Single Asset Trend (with Moving Averages)", options=list(norm.columns))
                s = norm[focus].dropna()
                trend_df = pd.DataFrame({
                    "Price": s,
                    "MA 20": s.rolling(20).mean(),
                    "MA 50": s.rolling(50).mean(),
                })
                fig_ma = px.line(trend_df, title=f"{focus} Price vs 20/50-Day MA", template="plotly_dark", color_discrete_sequence=["#f8fafc", "#2dd4bf", "#f59e0b"])
                fig_ma.update_layout(height=340, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.45)")
                st.plotly_chart(fig_ma, use_container_width=True)
            with t_right:
                peak = norm_base.cummax()
                dd = ((norm_base - peak) / peak) * 100.0
                fig_dd = px.line(dd[[focus]], title=f"{focus} Drawdown from Peak (%)", template="plotly_dark", color_discrete_sequence=["#f87171"])
                fig_dd.update_layout(height=340, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.45)", yaxis_title="Drawdown %", showlegend=False)
                st.plotly_chart(fig_dd, use_container_width=True)

    with tab2:
        left, right = st.columns([1.35, 0.65], gap="large")
        with left:
            st.subheader("All Merged Holdings")
            st.dataframe(holdings.round(2), hide_index=True, use_container_width=True)
        with right:
            by_broker = holdings.groupby("Broker", as_index=False)["Current_Value"].sum()
            fig_b = px.pie(by_broker, names="Broker", values="Current_Value", hole=0.58, color_discrete_sequence=COLORS, title="Broker Allocation")
            fig_b.update_layout(template="plotly_dark", height=330, paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=8, r=8, t=36, b=8))
            st.plotly_chart(fig_b, use_container_width=True)

            by_asset = holdings.groupby("Ticker", as_index=False)["PnL"].sum()
            fig_pnl = px.bar(by_asset, x="Ticker", y="PnL", color="PnL", color_continuous_scale=["#f87171", "#2dd4bf"], title="Asset-wise P&L", template="plotly_dark")
            fig_pnl.update_layout(height=280, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.45)", coloraxis_showscale=False)
            st.plotly_chart(fig_pnl, use_container_width=True)

    with tab3:
        valid_cols = [c for c in tickers if c in prices.columns and prices[c].notna().sum() >= 60]
        if len(valid_cols) < 2:
            st.warning("Need at least 2 tickers with 60+ overlapping history rows for Markowitz optimization.")
        else:
            aligned = prices[valid_cols].dropna(how="any")
            rets = aligned.pct_change(fill_method=None).dropna()
            mu = rets.mean().to_numpy(dtype=float) * TRADING_DAYS
            cov = rets.cov().to_numpy(dtype=float) * TRADING_DAYS
            rf = rf_pct / 100.0
            cap = max(1.0 / len(valid_cols), cap_pct / 100.0)

            opt_w = optimize_weights(mu, cov, rf, cap, objective)
            min_w = optimize_weights(mu, cov, rf, cap, "Minimum volatility")
            frontier = efficient_frontier(mu, cov, cap, min_w)
            stats = portfolio_stats(opt_w, mu, cov, rf)
            rc = risk_contributions(opt_w, cov)

            cur_by_t = holdings.groupby("Ticker")["Current_Value"].sum()
            cur_vec = np.array([float(cur_by_t.get(t, 0.0)) for t in valid_cols])
            cur_w = cur_vec / cur_vec.sum() if cur_vec.sum() > 0 else np.full(len(valid_cols), 1.0 / len(valid_cols))

            rebal = pd.DataFrame(
                {
                    "Ticker": valid_cols,
                    "Current %": cur_w * 100,
                    "Optimal %": opt_w * 100,
                    "Risk Contrib %": rc * 100,
                    f"Action ({currency_sym})": (opt_w - cur_w) * total_val,
                }
            ).sort_values("Optimal %", ascending=False)

            m1, m2, m3 = st.columns(3)
            m1.metric("Expected Return", f"{stats[0]:.1%}")
            m2.metric("Annual Volatility", f"{stats[1]:.1%}")
            m3.metric("Sharpe Ratio", f"{stats[2]:.2f}")

            f_fig = go.Figure()
            f_fig.add_trace(go.Scatter(x=frontier["Volatility"] * 100, y=frontier["Return"] * 100, mode="lines", name="Efficient Frontier", line=dict(color="#2dd4bf", width=3)))
            f_fig.add_trace(go.Scatter(x=[stats[1] * 100], y=[stats[0] * 100], mode="markers", name=objective, marker=dict(size=14, color="#f59e0b")))
            f_fig.update_layout(template="plotly_dark", height=350, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.45)", xaxis_title="Volatility (%)", yaxis_title="Expected Return (%)")
            st.plotly_chart(f_fig, use_container_width=True)
            st.dataframe(rebal.round(2), hide_index=True, use_container_width=True)

    with tab4:
        st.subheader("SIP Backtest & Future Projection")
        c_a, c_b, c_c, c_d = st.columns(4)
        sip_ticker = c_a.selectbox("Asset / Proxy", options=list(tickers))
        monthly_sip = c_b.number_input(f"Monthly SIP ({currency_sym})", min_value=500.0, value=10000.0, step=500.0)
        hist_months = c_c.slider("Backtest Months", 12, 120, 36)
        proj_years = c_d.slider("Future Years", 1, 25, 10)

        exp_ret = st.slider("Assumed Annual Return (%)", 4.0, 22.0, 12.5, step=0.5)
        step_up = st.slider("Annual SIP Step-Up (%)", 0.0, 25.0, 10.0, step=1.0)

        if sip_ticker in prices.columns:
            sim = simulate_monthly_sip(prices[sip_ticker], monthly_sip, hist_months)
            s1, s2, s3 = st.columns(3)
            s1.metric("SIP Invested", f"{currency_sym}{sim['total_invested']:,.0f}")
            s2.metric("Current Value", f"{currency_sym}{sim['current_value']:,.0f}")
            s3.metric("SIP Return", f"{sim['return_pct']:.1f}%")
            if not sim["schedule"].empty:
                fig_s = px.line(sim["schedule"], x="Date", y=["Invested", "Value"], template="plotly_dark", color_discrete_sequence=["#94a3b8", "#2dd4bf"])
                fig_s.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.45)")
                st.plotly_chart(fig_s, use_container_width=True)

        proj = project_future_sip(monthly_sip, exp_ret, proj_years, step_up_pct=step_up, existing_corpus=total_val)
        fig_p = px.area(proj, x="Year", y=["Projected Corpus", "Invested"], template="plotly_dark", color_discrete_sequence=["#2dd4bf", "#f59e0b"])
        fig_p.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.45)")
        st.plotly_chart(fig_p, use_container_width=True)

        with st.expander("Search Live AMFI Mutual Fund NAV"):
            query = st.text_input("Scheme name or code (e.g., Parag Parikh, SBI, 122639)")
            if st.button("Fetch AMFI Table"):
                try:
                    nav_df = fetch_amfi_nav_table()
                    if query.strip():
                        mask = nav_df["scheme_name"].str.contains(query, case=False, na=False) | nav_df["scheme_code"].eq(query.strip())
                        nav_df = nav_df[mask]
                    st.dataframe(nav_df.head(50), hide_index=True, use_container_width=True)
                except Exception as exc:
                    st.error(f"AMFI fetch failed: {exc}")

    with tab5:
        st.subheader("Jewellery Cost vs. Investment Value (Gold · Silver · Platinum)")
        m_col, r_col, w_col, p_col = st.columns(4)
        metal = m_col.selectbox("Metal", list(METAL_PURITY.keys()), index=0)
        est_rate, src_note = estimate_metal_inr_per_gram(metal=metal)
        base_rate = r_col.number_input(f"Pure {metal} Rate / g (₹)", min_value=10.0, value=float(est_rate), step=10.0)
        grams = w_col.number_input("Weight (grams)", min_value=1.0, value=20.0, step=1.0)
        purity = p_col.selectbox("Purity", list(METAL_PURITY[metal].keys()), index=0)

        mc_col, g_col = st.columns(2)
        making_pct = mc_col.number_input("Making Charge (%)", min_value=0.0, max_value=35.0, value=12.0, step=0.5)
        gst_pct = g_col.number_input("GST (%)", min_value=0.0, max_value=18.0, value=3.0, step=0.5)
        st.caption(src_note)

        bd = calculate_jewellery_price(base_rate, grams, metal=metal, purity=purity, making_pct=making_pct, gst_pct=gst_pct)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("On-Road Jewellery Cost", f"₹{bd.total_on_road_cost:,.0f}")
        k2.metric(f"Base {metal} Value", f"₹{bd.base_metal_value:,.0f}")
        k3.metric("Making + GST Friction", f"₹{bd.making_charge + bd.gst_amount:,.0f}")
        k4.metric("Est. Resale / Melt Value", f"₹{bd.estimated_melt_value:,.0f}")
        st.info(f"Immediate purchase spread (making + GST + buyback haircut): ~{bd.upfront_friction_pct:.1f}%.")


if __name__ == "__main__":
    main()