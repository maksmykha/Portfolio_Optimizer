from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .portfolio import expected_portfolio_return, portfolio_volatility


@dataclass(frozen=True)
class OptimizedPortfolio:
    weights: np.ndarray
    expected_return: float
    risk: float


@dataclass(frozen=True)
class FrontierResult:
    returns: np.ndarray
    risks: np.ndarray
    weights: np.ndarray


def minimum_volatility_portfolio(
    mean_returns: pd.Series | np.ndarray,
    covariance: pd.DataFrame | np.ndarray,
) -> OptimizedPortfolio:
    """Find the long-only global minimum-volatility portfolio."""
    mean = np.asarray(mean_returns, dtype=float)
    n_assets = mean.size
    initial_weights = np.full(n_assets, 1.0 / n_assets)
    bounds = [(0.0, 1.0)] * n_assets

    constraints = {
        "type": "eq",
        "fun": lambda weights: np.sum(weights) - 1.0,
    }

    result = minimize(
        lambda weights: portfolio_volatility(weights, covariance),
        initial_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )

    if not result.success:
        raise RuntimeError(
            f"Minimum-volatility optimization failed: {result.message}"
        )

    weights = result.x

    return OptimizedPortfolio(
        weights=weights,
        expected_return=expected_portfolio_return(weights, mean),
        risk=portfolio_volatility(weights, covariance),
    )


def efficient_frontier(
    mean_returns: pd.Series | np.ndarray,
    covariance: pd.DataFrame | np.ndarray,
    points: int = 100,
) -> FrontierResult:
    """Calculate the long-only efficient frontier."""
    mean = np.asarray(mean_returns, dtype=float)
    n_assets = mean.size
    bounds = [(0.0, 1.0)] * n_assets

    minimum_volatility = minimum_volatility_portfolio(
        mean_returns,
        covariance,
    )

    target_returns = np.linspace(
        minimum_volatility.expected_return,
        float(np.max(mean)),
        points,
    )

    frontier_returns: list[float] = []
    frontier_risks: list[float] = []
    frontier_weights: list[np.ndarray] = []

    initial_weights = minimum_volatility.weights.copy()

    for target_return in target_returns:
        constraints = [
            {
                "type": "eq",
                "fun": lambda weights: np.sum(weights) - 1.0,
            },
            {
                "type": "eq",
                "fun": (
                    lambda weights, target=target_return:
                    expected_portfolio_return(weights, mean) - target
                ),
            },
        ]

        result = minimize(
            lambda weights: portfolio_volatility(weights, covariance),
            initial_weights,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
        )

        if result.success:
            initial_weights = result.x
            frontier_weights.append(result.x.copy())
            frontier_returns.append(
                expected_portfolio_return(result.x, mean)
            )
            frontier_risks.append(
                portfolio_volatility(result.x, covariance)
            )

    if not frontier_returns:
        raise RuntimeError("Efficient-frontier optimization failed.")

    return FrontierResult(
        returns=np.asarray(frontier_returns),
        risks=np.asarray(frontier_risks),
        weights=np.asarray(frontier_weights),
    )
