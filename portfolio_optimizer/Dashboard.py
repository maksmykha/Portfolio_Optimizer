from __future__ import annotations

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from src.black_scholes import calculate_option_prices

from src.assets_catalog import ASSET_CATALOG, DEFAULT_ASSETS
from src.data_loader import get_data
from src.monte_carlo import (
    max_sharpe_portfolio,
    simulate_portfolios,
)
from src.optimizer import (
    efficient_frontier,
    minimum_volatility_portfolio,
)
from src.portfolio import (
    annualized_statistics,
    calculate_returns,
)
from src.visualization import (
    plot_simulation,
    plot_efficient_frontier,
    plot_monte_carlo_returns)
from src.portfolio import (portfolio_return_series,
                           calculate_risk_report)

@st.cache_data
def load_portfolio_data(
    risk_free_rate: float,
    simulations: int,
    seed: int,
    selected_assets: tuple[str, ...],
):
    prices, assets = get_data(assets=selected_assets)
    if len(prices) < 3:
        raise ValueError("At least three common price observations are required.")

    returns = calculate_returns(
        prices
    )

    mean_returns, covariance = (
        annualized_statistics(
            returns
        )
    )

    simulation = simulate_portfolios(
        mean_returns=mean_returns,
        covariance=covariance,
        risk_free_rate=risk_free_rate,
        simulations=simulations,
        seed=seed,
    )

    best_portfolio = max_sharpe_portfolio(
        simulation
    )

    minimum_volatility = (
        minimum_volatility_portfolio(
            mean_returns=mean_returns,
            covariance=covariance,
        )
    )

    frontier = efficient_frontier(
        mean_returns=mean_returns,
        covariance=covariance,
        points=100,
    )

    return (
        prices,
        assets,
        returns,
        mean_returns,
        covariance,
        simulation,
        best_portfolio,
        minimum_volatility,
        frontier,
    )



st.set_page_config(
    page_title="Quant Finance Dashboard",
    page_icon="📊",
    layout="wide",
)


st.title("Quant Finance Dashboard")

st.write(
    "Portfolio Optimization, Risk Management "
    "and Option Pricing"
)


st.sidebar.header("Navigation")

selected_page = st.sidebar.radio(
    "Select analysis",
    [
        "Portfolio",
        "Risk Management",
        "Option Pricing",
    ],
)


if selected_page in ("Portfolio", "Risk Management"):
    with st.sidebar:
        st.subheader("Portfolio Settings")

        selected_assets = st.multiselect(
            "Assets",
            options=sorted(ASSET_CATALOG),
            default=DEFAULT_ASSETS,
            format_func=lambda ticker: (
                f"{ticker} — {ASSET_CATALOG[ticker]['name']} "
                f"({ASSET_CATALOG[ticker]['sector']})"
            ),
            key="portfolio_assets",
        )

        portfolio_risk_free_rate = st.number_input(
            "Risk-Free Rate",
            min_value=0.0,
            max_value=0.20,
            value=0.02,
            step=0.005,
            format="%.3f",
        )

        number_of_simulations = st.number_input(
            "Monte Carlo Portfolios",
            min_value=1_000,
            max_value=100_000,
            value=10_000,
            step=1_000,
        )

    if len(selected_assets) < 2:
        st.info("Select at least two assets to analyze a portfolio.")
        st.stop()

    try:
        (
            prices,
            assets,
            returns,
            mean_returns,
            covariance,
            simulation,
            best_portfolio,
            minimum_volatility,
            frontier,
        ) = load_portfolio_data(
            risk_free_rate=portfolio_risk_free_rate,
            simulations=int(number_of_simulations),
            seed=42,
            selected_assets=tuple(selected_assets),
        )
    except (ValueError, KeyError, RuntimeError) as error:
        st.error(f"Portfolio analysis failed: {error}")
        st.stop()


if selected_page == "Portfolio":

    st.header("Portfolio Optimization")

    st.subheader(
        "Maximum Sharpe Portfolio"
    )

    metric_1, metric_2, metric_3 = (
        st.columns(3)
    )

    metric_1.markdown(
        "##### Expected Return",
        help="""
        Expected annualized return of the portfolio
        based on historical average returns.

        Formula:

        E(Rp) = wᵀμ
        """
    )

    metric_1.metric(
        "",
        f"{best_portfolio.expected_return:.2%}",
    )

    metric_2.markdown(
        "##### Portfolio Risk",
        help="""
        Annualized portfolio volatility.

        Formula:

        σp = √(wᵀΣw)
        """
    )

    metric_2.metric(
        "",
        f"{best_portfolio.risk:.2%}",
    )

    metric_3.markdown(
        "##### Sharpe Ratio",
        help="""
        Measures the portfolio's excess return
        per unit of risk.

        Formula:

        Sharpe = (Rp - Rf) / σp
        """
    )

    metric_3.metric(
        "",
        f"{best_portfolio.sharpe:.2f}",
    )
    maximum_sharpe_weights = pd.DataFrame(
        {
            "Asset": assets,
            "Name": [ASSET_CATALOG[asset]["name"] for asset in assets],
            "Sector": [ASSET_CATALOG[asset]["sector"] for asset in assets],
            "Weight": best_portfolio.weights,
        }
    )

    maximum_sharpe_weights[
        "Weight Percentage"
    ] = maximum_sharpe_weights[
        "Weight"
    ].map(
        lambda value: f"{value:.2%}"
    )

    left_column, right_column = (
        st.columns(2)
    )

    with left_column:
        st.markdown(
            "### Portfolio Weights"
        )

        st.dataframe(
            maximum_sharpe_weights[
                [
                    "Asset",
                    "Name",
                    "Sector",
                    "Weight Percentage",
                ]
            ],
            hide_index=True,
            use_container_width=True,
        )

        st.subheader(
            "Global Minimum Volatility Portfolio"
        )

        min_metric_1, min_metric_2 = (
            st.columns(2)
        )

        min_metric_1.markdown(
            "##### Expected Return",
            help="""
                    Expected annualized return of the portfolio
                    with the lowest possible volatility.
                    """
        )

        min_metric_1.metric(
            "",
            f"{minimum_volatility.expected_return:.2%}",
        )

        min_metric_2.markdown(
            "##### Minimum Risk",
            help="""
                    The lowest annualized volatility that can
                    be achieved using the selected assets and
                    the current portfolio constraints.
                    """
        )

        min_metric_2.metric(
            "",
            f"{minimum_volatility.risk:.2%}",
        )

        minimum_volatility_weights = pd.DataFrame(
            {
                "Asset": assets,
                "Name": [ASSET_CATALOG[asset]["name"] for asset in assets],
                "Sector": [ASSET_CATALOG[asset]["sector"] for asset in assets],
                "Weight":
                    minimum_volatility.weights,
            }
        )

        minimum_volatility_weights[
            "Weight Percentage"
        ] = minimum_volatility_weights[
            "Weight"
        ].map(
            lambda value: f"{value:.2%}"
        )

        st.dataframe(
            minimum_volatility_weights[
                [
                    "Asset",
                    "Name",
                    "Sector",
                    "Weight Percentage",
                ]
            ],
            hide_index=True,
            use_container_width=True,
        )

    with right_column:
        st.markdown(
            "### Weight Distribution"
        )

        chart_data = (
            maximum_sharpe_weights
            .set_index("Asset")[["Weight"]]
        )

        st.bar_chart(
            chart_data
        )
        st.divider()

    st.divider()
    st.subheader("Efficient Frontier")

    st.markdown(
        """
        The Efficient Frontier represents the set of portfolios
        that offer the highest expected return for a given level
        of risk.
    
        Portfolios below the frontier are considered inefficient.
        """
    )

    frontier_figure = plot_efficient_frontier(
        simulation=simulation,
        frontier=frontier,
        best=best_portfolio,
        minimum_volatility=minimum_volatility,
    )
    st.pyplot(frontier_figure, width = "stretch")







elif selected_page == "Risk Management":

    st.header("Risk Management")

    portfolio_returns = portfolio_return_series(
        returns,
        best_portfolio.weights,
    )

    risk_report = calculate_risk_report(
        portfolio_returns
    )

    st.subheader("Portfolio Risk Report")
    st.write(risk_report)



elif selected_page == "Option Pricing":

    st.header("Black-Scholes Option Pricing")

    col1, col2 = st.columns(2)

    with col1:

        stock_price = st.number_input(
            "Stock Price",
            min_value=1.0,
            value=100.0,
        )

        strike_price = st.number_input(
            "Strike Price",
            min_value=1.0,
            value=110.0,
        )

        maturity = st.number_input(
            "Time to Maturity (Years)",
            min_value=0.01,
            value=1.0,
        )

    with col2:

        risk_free_rate = st.number_input(
            "Risk Free Rate",
            min_value=0.0,
            value=0.02,
        )

        volatility = st.number_input(
            "Volatility",
            min_value=0.01,
            value=0.20,
        )

    result = calculate_option_prices(stock_price, strike_price, risk_free_rate, maturity, volatility)




    st.subheader("Option Prices")


    col1, col2 = st.columns(2)

    col1.markdown(
        "##### Call Price"
    )
    col1.metric("", f"{result.call_option_price:.2f}")



    col2.markdown(
        "##### Put Price"
    )
    col2.metric("", f"{result.put_option_price:.2f}")


    g1, g2 = st.columns(2)
    g1.markdown(
        "##### Call Delta",
        help="""
        Measures how much the call option price changes
        when the stock price changes.
    
        Formula:
    
        Δ = ∂C / ∂S
        """
    )
    g1.metric("", f"{result.call_delta:.2f}")

    g2.markdown(
        "##### Put Delta",
        help="""
        Measures how much the put option price changes
        when the stock price changes.
    
        Formula:
    
        Δ = ∂P / ∂S
        """
    )
    g2.metric("", f"{result.put_delta:.2f}")

    g3, g4 = st.columns(2)
    g3.markdown(
        "##### Gamma",
        help="""
        Measures how much Delta changes
        when the stock price changes.
    
        Formula:
    
        Γ = ∂²V / ∂S²
        """
    )
    g3.metric("", f"{result.gamma:.2f}")
    g4.markdown(
        "##### Vega",
        help="""
        Measures how much the option price changes
        when volatility changes.
    
        Formula:
    
        Vega = ∂V / ∂σ
        """
    )
    g4.metric("", f"{result.vega:.2f}")



    g5, g6 = st.columns(2)
    g5.markdown(
        "##### Call Theta",
        help="""
        Measures how much value the call option loses
        due to the passage of time.
    
        Formula:
    
        Θ = ∂C / ∂T
    
        Interpretation:
    
        If Theta = -4.52, the call option loses
        approximately 4.52 units of value per year
        as expiration approaches.
        """
    )

    g5.metric(
        "",
        f"{result.theta_call:.2f}"
    )


    g6.markdown(
        "##### Put Theta",
        help="""
        Measures how much value the put option loses
        due to the passage of time.
    
        Formula:
    
        Θ = ∂P / ∂T
    
        Interpretation:
    
        A negative Theta means the option loses value
        as time passes.
        """
    )

    g6.metric(
        "",
        f"{result.theta_put:.2f}"
    )

    g7, g8 = st.columns(2)
    g7.markdown(
        "##### Call Rho",
        help="""
        Measures how much the call option price changes
        when the risk-free interest rate changes.
    
        Formula:
    
        ρ = ∂C / ∂r
    
        Interpretation:
    
        If interest rates increase,
        call options generally become more valuable.
        """
    )

    g7.metric(
        "",
        f"{result.rho_call:.2f}"
    )


    g8.markdown(
        "##### Put Rho",
        help="""
        Measures how much the put option price changes
        when the risk-free interest rate changes.
    
        Formula:
    
        ρ = ∂P / ∂r
    
        Interpretation:
    
        If interest rates increase,
        put options generally become less valuable.
        """
    )

    g8.metric(
        "",
        f"{result.rho_put:.2f}"
    )
