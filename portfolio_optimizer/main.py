from __future__ import annotations

import argparse

from src.assets_catalog import ASSET_CATALOG, DEFAULT_ASSETS
from src.data_loader import get_data
from src.monte_carlo import max_sharpe_portfolio, simulate_portfolios
from src.optimizer import efficient_frontier, minimum_volatility_portfolio
from src.portfolio import (
    annualized_statistics,
    calculate_returns,
    calculate_risk_report,
    portfolio_return_series,
)
from src.visualization import (
    plot_correlation_matrix,
    plot_efficient_frontier,
    plot_fitted_distributions,
    plot_monte_carlo_returns,
    plot_return_distribution,
    plot_simulation,
)

from src.black_scholes import calculate_option_prices
from src.binomial_tree import (
    one_step_call_price,
    european_call_binomial,
)


RISK_FREE_RATE = 0.02
MONTE_CARLO_SIMULATIONS = 10_000
RANDOM_SEED = 42


#Options

option_stock_price = 100
option_strike_price = 110
option_time = 1
option_volatility = 0.2

def print_weights(
    title: str,
    assets: list[str],
    weights,
) -> None:
    print(f"\n{title}")
    for asset, weight in zip(assets, weights):
        print(f"{asset}: {weight:.2%}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Portfolio optimization")
    parser.add_argument(
        "--assets",
        nargs="+",
        type=str.upper,
        choices=sorted(ASSET_CATALOG),
        default=DEFAULT_ASSETS,
        help="Ticker symbols from the asset catalog",
    )
    args = parser.parse_args()
    if len(set(args.assets)) < 2:
        parser.error("Select at least two different assets.")
    prices, assets = get_data(assets=args.assets)

    returns = calculate_returns(prices)
    mean_returns, covariance = annualized_statistics(returns)

    simulation = simulate_portfolios(
        mean_returns=mean_returns,
        covariance=covariance,
        risk_free_rate=RISK_FREE_RATE,
        simulations=MONTE_CARLO_SIMULATIONS,
        seed=RANDOM_SEED,
    )

    best = max_sharpe_portfolio(simulation)

    frontier = efficient_frontier(
        mean_returns=mean_returns,
        covariance=covariance,
        points=100,
    )

    minimum_volatility = minimum_volatility_portfolio(
        mean_returns=mean_returns,
        covariance=covariance,
    )

    daily_portfolio_returns = portfolio_return_series(
        returns,
        best.weights,
    )

    risk_report = calculate_risk_report(
        daily_portfolio_returns,
        simulations=MONTE_CARLO_SIMULATIONS,
        seed=RANDOM_SEED,
    )

    option_prices = calculate_option_prices(stock_price = option_stock_price,
                                          strike_price = option_strike_price,
                                          risk_free_rate = RISK_FREE_RATE,
                                          T = option_time,
                                          sigma = option_volatility
                        )

    binomial_price = (
        one_step_call_price(
            stock_price=100,
            strike_price=100,
            risk_free_rate=0.02,
            up_factor=1.2,
            down_factor=0.8,
            maturity=1
        )
    )

    binomial_call_price = european_call_binomial(100, 100, 0.05, 1 , 0.20, 5)





    print_weights(
        "Maximum Sharpe Portfolio",
        assets,
        best.weights,
    )
    print(f"Expected Return: {best.expected_return:.2%}")
    print(f"Risk: {best.risk:.2%}")
    print(f"Sharpe Ratio: {best.sharpe:.2f}")

    print("\nAnnualized Mean Returns")
    print(mean_returns)

    print("\nCorrelation Matrix")
    print(returns.corr())

    print("\nHistorical and Parametric VaR")
    print(f"Historical VaR (95%): {risk_report.historical_var_95:.2%}")
    print(f"Historical VaR (99%): {risk_report.historical_var_99:.2%}")
    print(f"Parametric VaR (95%): {risk_report.parametric_var_95:.2%}")
    print(f"Parametric VaR (99%): {risk_report.parametric_var_99:.2%}")

    print("\nDistribution Statistics")
    print(f"Mean: {risk_report.mean:.6f}")
    print(f"Volatility: {risk_report.volatility:.6f}")
    print(f"Skewness: {risk_report.skewness:.4f}")
    print(f"Kurtosis: {risk_report.kurtosis:.4f}")

    print("\nCVaR")
    print(f"CVaR (95%): {risk_report.cvar_95:.2%}")
    print(f"CVaR (99%): {risk_report.cvar_99:.2%}")

    print("\nMonte Carlo VaR")
    print(f"Monte Carlo VaR (95%): {risk_report.monte_carlo_var_95:.2%}")
    print(f"Monte Carlo VaR (99%): {risk_report.monte_carlo_var_99:.2%}")

    print("\nStudent-t VaR")
    print(f"Student-t VaR (95%): {risk_report.student_var_95:.2%}")
    print(f"Student-t VaR (99%): {risk_report.student_var_99:.2%}")
    print(
        "Monte Carlo Student-t VaR (95%): "
        f"{risk_report.monte_carlo_student_var_95:.2%}"
    )
    print(
        "Monte Carlo Student-t VaR (99%): "
        f"{risk_report.monte_carlo_student_var_99:.2%}"
    )

    print_weights(
        "Global Minimum Volatility Portfolio",
        assets,
        minimum_volatility.weights,
    )
    print(
        "Expected Return: "
        f"{minimum_volatility.expected_return:.2%}"
    )
    print(f"Risk: {minimum_volatility.risk:.2%}")

    print(f"Call Option price: {option_prices.call_option_price:.2f}")
    print(f"Put Option Price: {option_prices.put_option_price:.2f}")
    print(f"Call Option Delta {option_prices.call_delta:.4f}")
    print(f"Put Option Delta: {option_prices.put_delta:.4f}")
    print(f"Option Gamma: {option_prices.gamma:.4f}")
    print(f"Option Vega: {option_prices.vega:.4f}")
    print(f"Put Option Theta: {option_prices.theta_put:.4f}")
    print(f"Call Option Theta: {option_prices.theta_call:.4f}")
    print(f"Call Option Rho: {option_prices.rho_call:.4f}")
    print(f"Put Option Rho: {option_prices.rho_put:.4f}")

    print(
        f"One-Step Binomial Price: "
        f"{binomial_price:.2f}"
    )
    print(f"More Steps Binomial Tree: {binomial_call_price}")

    plot_simulation(simulation, best)
    plot_efficient_frontier(
        simulation,
        frontier,
        best,
        minimum_volatility,
    )
    plot_return_distribution(daily_portfolio_returns)
    plot_monte_carlo_returns(risk_report)
    plot_fitted_distributions(
        daily_portfolio_returns,
        risk_report,
    )
    plot_correlation_matrix(returns)


if __name__ == "__main__":
    main()
