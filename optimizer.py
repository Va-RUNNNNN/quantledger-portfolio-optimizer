"""Long-only mean-variance portfolio optimization and risk attribution."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy.optimize import minimize

VALID_OBJECTIVES = {"Minimum volatility", "Maximize Sharpe ratio"}


def symmetrize_covariance(covariance: np.ndarray) -> np.ndarray:
    cov = np.asarray(covariance, dtype=float)
    return 0.5 * (cov + cov.T)


def normalize_weights(weights: np.ndarray, cap: float) -> np.ndarray:
    clipped = np.clip(np.asarray(weights, dtype=float), 0.0, cap)
    total = float(np.sum(clipped))
    if total <= 1e-12:
        n = len(clipped)
        return np.full(n, 1.0 / n, dtype=float)
    w = clipped / total

    for _ in range(5):
        over = w > cap + 1e-12
        if not np.any(over):
            break
        w = np.minimum(w, cap)
        deficit = 1.0 - float(np.sum(w))
        if deficit <= 1e-12:
            break
        headroom = cap - w
        slack = float(np.sum(headroom[~over]))
        if slack <= 1e-12:
            break
        w[~over] += deficit * (headroom[~over] / slack)

    w = np.clip(w, 0.0, cap)
    w /= float(np.sum(w))
    return w


def portfolio_stats(
    weights: np.ndarray,
    mean_returns: np.ndarray,
    covariance: np.ndarray,
    risk_free: float,
) -> tuple[float, float, float]:
    w = np.asarray(weights, dtype=float)
    mu = np.asarray(mean_returns, dtype=float)
    cov = symmetrize_covariance(covariance)

    annual_return = float(w @ mu)
    variance = float(w @ cov @ w)
    volatility = float(np.sqrt(max(variance, 0.0)))
    sharpe = (annual_return - risk_free) / volatility if volatility > 1e-12 else 0.0
    return annual_return, volatility, float(sharpe)


def risk_contributions(weights: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    """Percentage contribution of each asset to total portfolio variance."""
    w = np.asarray(weights, dtype=float)
    cov = symmetrize_covariance(covariance)
    port_var = float(w @ cov @ w)
    if port_var <= 1e-12:
        return np.zeros_like(w)
    marginal = cov @ w
    contrib = w * marginal
    return contrib / port_var


def extreme_return_weights(mean_returns: np.ndarray, cap: float, highest: bool) -> np.ndarray:
    mu = np.asarray(mean_returns, dtype=float)
    n = len(mu)
    if n == 0 or cap < (1.0 / n) - 1e-12 or cap > 1.0 + 1e-12:
        raise ValueError("The cap must allow a fully invested portfolio.")

    eff_cap = min(float(cap), 1.0)
    weights = np.zeros(n, dtype=float)
    order = np.argsort(mu)
    if highest:
        order = order[::-1]

    remaining = 1.0
    for idx in order:
        amt = min(eff_cap, remaining)
        weights[idx] = amt
        remaining -= amt
        if remaining <= 1e-12:
            break
    return normalize_weights(weights, eff_cap)


def optimize_weights(
    mean_returns: np.ndarray,
    covariance: np.ndarray,
    risk_free: float,
    cap: float,
    objective: str,
) -> np.ndarray:
    if objective not in VALID_OBJECTIVES:
        raise ValueError(f"Unsupported objective: {objective}")

    mu = np.asarray(mean_returns, dtype=float)
    cov = symmetrize_covariance(covariance)
    n = len(mu)

    if n == 0 or cov.shape != (n, n):
        raise ValueError("Return vector and covariance matrix shapes do not match.")
    if not np.all(np.isfinite(mu)) or not np.all(np.isfinite(cov)):
        raise ValueError("Returns and covariance must be finite.")
    if cap < (1.0 / n) - 1e-12 or cap > 1.0 + 1e-12:
        raise ValueError("Per-asset cap is infeasible.")

    eff_cap = min(float(cap), 1.0)
    bounds = [(0.0, eff_cap)] * n
    constraints = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]

    if objective == "Minimum volatility":
        score: Callable[[np.ndarray], float] = lambda w: float(w @ cov @ w)
    else:
        def score(w: np.ndarray) -> float:
            ret, vol, _ = portfolio_stats(w, mu, cov, risk_free)
            return -(ret - risk_free) / max(vol, 1e-8)

    starts = [
        normalize_weights(np.full(n, 1.0 / n), eff_cap),
        extreme_return_weights(mu, eff_cap, highest=True),
        extreme_return_weights(mu, eff_cap, highest=False),
    ]

    best_w: np.ndarray | None = None
    best_score = np.inf
    last_msg = ""

    for start in starts:
        res = minimize(
            score,
            start,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 1500, "ftol": 1e-11},
        )
        cand = normalize_weights(res.x, eff_cap)
        cand_score = score(cand)
        if np.isfinite(cand_score) and cand_score < best_score:
            best_score = cand_score
            best_w = cand
        if res.success:
            return cand
        last_msg = res.message

    if best_w is not None:
        return best_w
    raise ValueError(f"Optimization failed: {last_msg}")


def efficient_frontier(
    mean_returns: np.ndarray,
    covariance: np.ndarray,
    cap: float,
    min_vol_weights: np.ndarray,
    points: int = 32,
) -> pd.DataFrame:
    mu = np.asarray(mean_returns, dtype=float)
    cov = symmetrize_covariance(covariance)
    n = len(mu)
    eff_cap = min(float(cap), 1.0)

    min_vol = normalize_weights(min_vol_weights, eff_cap)
    low, low_vol, _ = portfolio_stats(min_vol, mu, cov, risk_free=0.0)
    high = float(extreme_return_weights(mu, eff_cap, highest=True) @ mu)

    if high - low < 1e-9 or points <= 1:
        return pd.DataFrame({"Return": [low], "Volatility": [low_vol]})

    targets = np.linspace(low, high, points)
    bounds = [(0.0, eff_cap)] * n
    rows: list[tuple[float, float]] = []
    starting = min_vol.copy()

    for target in targets:
        constraints = [
            {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
            {"type": "eq", "fun": lambda w, t=float(target): float(w @ mu) - t},
        ]
        res = minimize(
            lambda w: float(w @ cov @ w),
            starting,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 1000, "ftol": 1e-10},
        )
        if res.success:
            cand = normalize_weights(res.x, eff_cap)
            r_ret, r_vol, _ = portfolio_stats(cand, mu, cov, risk_free=0.0)
            starting = cand
            rows.append((r_ret, r_vol))

    if not rows:
        return pd.DataFrame({"Return": [low], "Volatility": [low_vol]})

    return pd.DataFrame(rows, columns=["Return", "Volatility"]).sort_values("Volatility").reset_index(drop=True)