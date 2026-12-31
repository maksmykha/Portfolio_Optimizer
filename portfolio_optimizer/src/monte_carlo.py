from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MonteCarloResult:
    weights: np.ndarray
    returns: np.ndarray
    risks: np.ndarray
    sharpes: np.ndarray


@dataclass(frozen=True)
class SimulatedPortfolio:
    weights: np.ndarray
    expected_return: float
    risk: float
    sharpe: float


def simulate_portfolios(
    mean_returns: pd.Series | np.ndarray,
    covariance: pd.DataFrame | np.ndarray,
    risk_free_rate: float = 0.02,
    simulations: int = 10000,
    seed: int | None = 42,
) -> MonteCarloResult:
    """Simulate random long-only portfolios whose weights sum to 1."""
    mean = np.asarray(mean_returns, dtype=float)
    cov = np.asarray(covariance, dtype=float)

    rng = np.random.default_rng(seed)
    weights = rng.random((simulations, mean.size))
    weights /= weights.sum(axis=1, keepdims=True)

    portfolio_returns = weights @ mean
    variances = np.einsum("ij,jk,ik->i", weights, cov, weights)
    risks = np.sqrt(np.clip(variances, 0.0, None))

    sharpes = np.divide(
        portfolio_returns - risk_free_rate,
        risks,
        out=np.full_like(portfolio_returns, np.nan),
        where=risks > 0,
    )

    return MonteCarloResult(
        weights=weights,
        returns=portfolio_returns,
        risks=risks,
        sharpes=sharpes,
    )


def max_sharpe_portfolio(
    result: MonteCarloResult,
) -> SimulatedPortfolio:
    """Return the simulated portfolio with the highest Sharpe ratio."""
    index = int(np.nanargmax(result.sharpes))

    return SimulatedPortfolio(
        weights=result.weights[index].copy(),
        expected_return=float(result.returns[index]),
        risk=float(result.risks[index]),
        sharpe=float(result.sharpes[index]),
    )
