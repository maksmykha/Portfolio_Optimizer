from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm, t

from .monte_carlo import MonteCarloResult, SimulatedPortfolio
from .optimizer import FrontierResult, OptimizedPortfolio
from .portfolio import RiskReport


def plot_simulation(
    simulation: MonteCarloResult,
    best: SimulatedPortfolio,
) -> None:
    """Plot the Monte Carlo portfolio cloud."""
    plt.figure(figsize=(10, 8))

    scatter = plt.scatter(
        simulation.risks,
        simulation.returns,
        c=simulation.sharpes,
        cmap="viridis",
        alpha=0.6,
        s=15,
    )

    plt.scatter(
        best.risk,
        best.expected_return,
        marker="*",
        s=350,
        label="Max Sharpe",
    )

    plt.xlabel("Risk (Annualized Volatility)")
    plt.ylabel("Expected Annualized Return")
    plt.title("Monte Carlo Portfolio Simulation")
    plt.colorbar(scatter, label="Sharpe Ratio")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_efficient_frontier(
    simulation: MonteCarloResult,
    frontier: FrontierResult,
    best: SimulatedPortfolio,
    minimum_volatility: OptimizedPortfolio,
) -> None:
    """Plot Monte Carlo portfolios together with the efficient frontier."""
    plt.figure(figsize=(10, 8))

    scatter = plt.scatter(
        simulation.risks,
        simulation.returns,
        c=simulation.sharpes,
        cmap="viridis",
        alpha=0.6,
        s=15,
    )

    plt.plot(
        frontier.risks,
        frontier.returns,
        linewidth=3,
        label="Efficient Frontier",
    )

    plt.scatter(
        best.risk,
        best.expected_return,
        marker="*",
        s=350,
        label="Monte Carlo Max Sharpe",
    )

    plt.scatter(
        minimum_volatility.risk,
        minimum_volatility.expected_return,
        marker="X",
        s=220,
        label="Minimum Volatility",
    )

    plt.xlabel("Risk (Annualized Volatility)")
    plt.ylabel("Expected Annualized Return")
    plt.title("Monte Carlo Simulation and Efficient Frontier")
    plt.colorbar(scatter, label="Sharpe Ratio")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    return plt.gcf()


def plot_return_distribution(
    portfolio_returns: pd.Series,
) -> None:
    """Plot the historical daily return distribution."""
    plt.figure(figsize=(10, 6))
    plt.hist(portfolio_returns, bins=50)
    plt.title("Portfolio Return Distribution")
    plt.xlabel("Daily Return")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()


def plot_monte_carlo_returns(report: RiskReport) -> None:
    """Plot normally simulated daily returns."""
    plt.figure(figsize=(10, 6))
    plt.hist(report.normal_simulation, bins=50)
    plt.title("Monte Carlo Returns")
    plt.xlabel("Daily Return")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()


def plot_fitted_distributions(
    portfolio_returns: pd.Series,
    report: RiskReport,
) -> None:
    """Compare fitted normal and Student-t distributions."""
    x = np.linspace(
        portfolio_returns.min(),
        portfolio_returns.max(),
        1000,
    )

    plt.figure(figsize=(10, 6))

    plt.plot(
        x,
        norm.pdf(x, report.normal_mu, report.normal_sigma),
        label="Normal Distribution",
        linewidth=2,
    )

    plt.plot(
        x,
        t.pdf(
            x,
            report.student_df,
            loc=report.student_loc,
            scale=report.student_scale,
        ),
        label="Student-t Distribution",
        linewidth=2,
    )

    plt.title("Fitted Return Distributions")
    plt.xlabel("Daily Return")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_correlation_matrix(returns: pd.DataFrame) -> None:
    """Plot the asset return correlation matrix without seaborn."""
    correlation = returns.corr()

    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(correlation.to_numpy(), aspect="auto")

    ax.set_xticks(range(len(correlation.columns)))
    ax.set_yticks(range(len(correlation.index)))
    ax.set_xticklabels(correlation.columns)
    ax.set_yticklabels(correlation.index)

    for row in range(correlation.shape[0]):
        for col in range(correlation.shape[1]):
            ax.text(
                col,
                row,
                f"{correlation.iloc[row, col]:.2f}",
                ha="center",
                va="center",
            )

    fig.colorbar(image, ax=ax, label="Correlation")
    ax.set_title("Asset Return Correlation")
    fig.tight_layout()
    plt.show()
