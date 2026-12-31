from __future__ import annotations

from dataclasses import dataclass


import numpy as np
import pandas as pd
from scipy.stats import norm, t

TRADING_DAYS = 252


@dataclass(frozen=True)
class RiskReport:
    historical_var_95: float
    historical_var_99: float
    parametric_var_95: float
    parametric_var_99: float
    cvar_95: float
    cvar_99: float
    monte_carlo_var_95: float
    monte_carlo_var_99: float
    student_var_95: float
    student_var_99: float
    monte_carlo_student_var_95: float
    monte_carlo_student_var_99: float
    mean: float
    volatility: float
    skewness: float
    kurtosis: float
    normal_mu: float
    normal_sigma: float
    student_df: float
    student_loc: float
    student_scale: float
    normal_simulation: np.ndarray
    student_simulation: np.ndarray


def calculate_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Calculate daily percentage returns."""
    return prices.pct_change(fill_method=None).dropna()


def annualized_statistics(
    returns: pd.DataFrame,
    trading_days: int = TRADING_DAYS,
) -> tuple[pd.Series, pd.DataFrame]:
    """Return annualized mean returns and covariance matrix."""
    mean_returns = returns.mean() * trading_days
    covariance = returns.cov() * trading_days
    return mean_returns, covariance


def expected_portfolio_return(
    weights: np.ndarray,
    mean_returns: pd.Series | np.ndarray,
) -> float:
    """Expected annualized portfolio return."""
    return float(weights @ np.asarray(mean_returns, dtype=float))


def portfolio_volatility(
    weights: np.ndarray,
    covariance: pd.DataFrame | np.ndarray,
) -> float:
    """Annualized portfolio volatility."""
    cov = np.asarray(covariance, dtype=float)
    variance = float(weights.T @ cov @ weights)
    return float(np.sqrt(max(variance, 0.0)))


def sharpe_ratio(
    expected_return: float,
    volatility: float,
    risk_free_rate: float,
) -> float:
    """Calculate the Sharpe ratio."""
    if volatility <= 0:
        return float("nan")
    return (expected_return - risk_free_rate) / volatility


def portfolio_return_series(
    returns: pd.DataFrame,
    weights: np.ndarray,
) -> pd.Series:
    """Daily historical return series for a portfolio."""
    values = returns.to_numpy() @ np.asarray(weights, dtype=float)
    return pd.Series(values, index=returns.index, name="portfolio_return")


def calculate_risk_report(
    portfolio_returns: pd.Series,
    simulations: int = 10_000,
    seed: int | None = 42,
) -> RiskReport:
    """Calculate the risk measures used in the original script."""
    clean_returns = portfolio_returns.dropna()
    if clean_returns.empty:
        raise ValueError("Portfolio return series is empty.")

    historical_var_95 = float(np.percentile(clean_returns, 5))
    historical_var_99 = float(np.percentile(clean_returns, 1))

    mean = float(clean_returns.mean())
    volatility = float(clean_returns.std())

    parametric_var_95 = float(mean + norm.ppf(0.05) * volatility)
    parametric_var_99 = float(mean + norm.ppf(0.01) * volatility)

    cvar_95 = float(clean_returns[clean_returns <= historical_var_95].mean())
    cvar_99 = float(clean_returns[clean_returns <= historical_var_99].mean())

    normal_mu, normal_sigma = norm.fit(clean_returns)
    student_df, student_loc, student_scale = t.fit(clean_returns)

    student_var_95 = float(
        t.ppf(
            0.05,
            df=student_df,
            loc=student_loc,
            scale=student_scale,
        )
    )
    student_var_99 = float(
        t.ppf(
            0.01,
            df=student_df,
            loc=student_loc,
            scale=student_scale,
        )
    )

    rng = np.random.default_rng(seed)

    normal_simulation = rng.normal(
        loc=mean,
        scale=volatility,
        size=simulations,
    )
    monte_carlo_var_95 = float(np.percentile(normal_simulation, 5))
    monte_carlo_var_99 = float(np.percentile(normal_simulation, 1))

    student_simulation = t.rvs(
        df=student_df,
        loc=student_loc,
        scale=student_scale,
        size=simulations,
        random_state=rng,
    )
    monte_carlo_student_var_95 = float(
        np.percentile(student_simulation, 5)
    )
    monte_carlo_student_var_99 = float(
        np.percentile(student_simulation, 1)
    )

    return RiskReport(
        historical_var_95=historical_var_95,
        historical_var_99=historical_var_99,
        parametric_var_95=parametric_var_95,
        parametric_var_99=parametric_var_99,
        cvar_95=cvar_95,
        cvar_99=cvar_99,
        monte_carlo_var_95=monte_carlo_var_95,
        monte_carlo_var_99=monte_carlo_var_99,
        student_var_95=student_var_95,
        student_var_99=student_var_99,
        monte_carlo_student_var_95=monte_carlo_student_var_95,
        monte_carlo_student_var_99=monte_carlo_student_var_99,
        mean=mean,
        volatility=volatility,
        skewness=float(clean_returns.skew()),
        kurtosis=float(clean_returns.kurtosis()),
        normal_mu=float(normal_mu),
        normal_sigma=float(normal_sigma),
        student_df=float(student_df),
        student_loc=float(student_loc),
        student_scale=float(student_scale),
        normal_simulation=normal_simulation,
        student_simulation=np.asarray(student_simulation),
    )
