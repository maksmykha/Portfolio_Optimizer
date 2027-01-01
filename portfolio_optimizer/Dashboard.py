from __future__ import annotations

from datetime import date

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from src.black_scholes import calculate_option_prices

from src.assets_catalog import ASSET_CATALOG, DEFAULT_ASSETS
from src.data_loader import get_data, get_underlying_inputs
from src.monte_carlo import (
    max_sharpe_portfolio,
    simulate_portfolios,
)
from src.optimizer import (
    efficient_frontier,
    minimum_volatility_portfolio,
)
from src.portfolio import (
    TRADING_DAYS,
    annualized_statistics,
    calculate_returns,
)
from src.visualization import (
    plot_efficient_frontier,
)
from src.portfolio import (portfolio_return_series,
                           calculate_risk_report)

def asset_label(ticker: str) -> str:
    asset = ASSET_CATALOG[ticker]
    return f"{ticker} — {asset['name']} ({asset['sector']})"


@st.cache_data(ttl=900)
def load_underlying(ticker: str, as_of: date):
    return get_underlying_inputs(ticker, as_of)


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


# Preserve shared portfolio settings when visiting the option-pricing page.
for key in ("portfolio_assets", "portfolio_rate", "portfolio_simulations"):
    if key in st.session_state:
        st.session_state[key] = st.session_state[key]

if selected_page in ("Portfolio", "Risk Management"):
    with st.sidebar:
        st.subheader("Portfolio Settings")

        selected_assets = st.multiselect(
            "Assets",
            options=sorted(ASSET_CATALOG),
            default=DEFAULT_ASSETS,
            format_func=asset_label,
            key="portfolio_assets",
        )

        portfolio_risk_free_rate = st.number_input(
            "Risk-Free Rate",
            min_value=0.0,
            max_value=0.20,
            value=0.02,
            step=0.005,
            format="%.3f",
            key="portfolio_rate",
        )

        number_of_simulations = st.number_input(
            "Monte Carlo Portfolios",
            min_value=1_000,
            max_value=100_000,
            value=10_000,
            step=1_000,
            key="portfolio_simulations",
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
    plt.close(frontier_figure)







elif selected_page == "Risk Management":
    st.header("Risk Management")

    portfolio_type = st.sidebar.selectbox(
        "Portfolio to analyze",
        ["Maximum Sharpe", "Minimum Volatility", "Equal Weight"],
    )
    weights = {
        "Maximum Sharpe": best_portfolio.weights,
        "Minimum Volatility": minimum_volatility.weights,
        "Equal Weight": np.full(len(assets), 1 / len(assets)),
    }[portfolio_type]

    portfolio_returns = portfolio_return_series(returns, weights)
    if len(portfolio_returns) < 20 or portfolio_returns.std() <= 0:
        st.warning("At least 20 non-constant daily returns are required for risk analysis.")
        st.stop()

    risk_report = calculate_risk_report(
        portfolio_returns, simulations=int(number_of_simulations), seed=42
    )

    st.caption(
        f"{portfolio_type} · {len(assets)} assets · "
        f"{len(portfolio_returns):,} daily observations · "
        f"{portfolio_returns.index[0]:%d %b %Y} – {portfolio_returns.index[-1]:%d %b %Y}"
    )

    wealth = (1 + portfolio_returns).cumprod()
    drawdown = wealth / wealth.cummax().clip(lower=1.0) - 1
    risk_metrics = st.columns(4)
    risk_metrics[0].metric("Annualized Volatility", f"{risk_report.volatility * np.sqrt(TRADING_DAYS):.2%}")
    risk_metrics[1].metric("Historical VaR (95%)", f"{-risk_report.historical_var_95:.2%}")
    risk_metrics[2].metric("Historical CVaR (95%)", f"{-risk_report.cvar_95:.2%}")
    risk_metrics[3].metric("Maximum Drawdown", f"{drawdown.min():.2%}")

    st.subheader("Value at Risk and Expected Shortfall")
    st.caption("One-day estimates in percent of portfolio value. Positive values indicate losses.")
    risk_table = pd.DataFrame([
        ("Historical VaR", -risk_report.historical_var_95, -risk_report.historical_var_99),
        ("Normal VaR", -risk_report.parametric_var_95, -risk_report.parametric_var_99),
        ("Student-t VaR", -risk_report.student_var_95, -risk_report.student_var_99),
        ("Monte Carlo Normal VaR", -risk_report.monte_carlo_var_95, -risk_report.monte_carlo_var_99),
        ("Monte Carlo Student-t VaR", -risk_report.monte_carlo_student_var_95, -risk_report.monte_carlo_student_var_99),
        ("Historical CVaR", -risk_report.cvar_95, -risk_report.cvar_99),
    ], columns=["Method", "95%", "99%"])
    st.dataframe(
        risk_table.style.format({"95%": "{:.2%}", "99%": "{:.2%}"}),
        hide_index=True,
        width="stretch",
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Daily Return Distribution")
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(portfolio_returns * 100, bins=40, color="#4676a9", alpha=0.8)
        ax.axvline(risk_report.historical_var_95 * 100, color="#e05a47", linestyle="--", label="95% VaR")
        ax.axvline(risk_report.historical_var_99 * 100, color="#8c2c39", linestyle="--", label="99% VaR")
        ax.set(xlabel="Daily return (%)", ylabel="Frequency")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.subheader("Historical Drawdown")
        st.line_chart(drawdown.mul(100).rename("Drawdown (%)"))
        st.caption("Constant-weight portfolio, rebalanced daily in the historical calculation.")

    st.subheader("Portfolio Composition")
    composition = pd.DataFrame({
        "Asset": assets,
        "Name": [ASSET_CATALOG[ticker]["name"] for ticker in assets],
        "Sector": [ASSET_CATALOG[ticker]["sector"] for ticker in assets],
        "Weight": weights,
    })
    st.dataframe(composition.style.format({"Weight": "{:.2%}"}), hide_index=True, width="stretch")

    with st.expander("Return statistics and asset correlations"):
        stats = st.columns(3)
        stats[0].metric("Mean daily return", f"{risk_report.mean:.3%}")
        stats[1].metric("Skewness", f"{risk_report.skewness:.2f}")
        stats[2].metric("Excess kurtosis", f"{risk_report.kurtosis:.2f}")
        st.dataframe(returns.corr().style.format("{:.2f}"), width="stretch")


elif selected_page == "Option Pricing":
    st.header("Black-Scholes Option Pricing")
    st.caption("European options, no dividends. Prices are theoretical model values, not market quotes.")

    with st.sidebar:
        st.subheader("Option Settings")
        input_mode = st.radio("Input source", ["Asset Catalog", "Manual"])
        if input_mode == "Asset Catalog":
            ticker = st.selectbox("Underlying", sorted(ASSET_CATALOG), format_func=asset_label)

    if input_mode == "Asset Catalog":
        try:
            snapshot = load_underlying(ticker, date.today())
        except (ValueError, KeyError, RuntimeError) as error:
            st.error(f"Market data unavailable: {error}")
            st.info("Select another underlying or switch to Manual inputs.")
            st.stop()
        st.subheader(asset_label(ticker))
        spot, vol = st.columns(2)
        spot.metric("Last available close", f"{snapshot.price:.2f}")
        vol.metric("Historical annualized volatility", f"{snapshot.annualized_volatility:.2%}")
        st.caption(
            f"Closing price from {snapshot.price_date:%d %b %Y}; "
            f"{snapshot.observations} daily log returns over the trailing year. "
            "Historical volatility (unadjusted closes) is not implied volatility. "
            "All prices are in the underlying's quote currency."
        )
        price_default = round(snapshot.price, 2)
        strike_default = price_default
        volatility_default = round(snapshot.annualized_volatility, 4)
        input_key = ticker
    else:
        price_default, strike_default, volatility_default = 100.0, 110.0, 0.20
        input_key = "manual"

    col1, col2 = st.columns(2)
    with col1:
        stock_price = st.number_input(
            "Underlying Price",
            min_value=0.0001,
            value=max(price_default, 0.0001),
            format="%.4f",
            key=f"option_spot_{input_key}",
        )
        strike_price = st.number_input(
            "Strike Price",
            min_value=0.0001,
            value=max(strike_default, 0.0001),
            format="%.4f",
            key=f"option_strike_{input_key}",
        )
        maturity = st.number_input(
            "Time to Maturity (Years)",
            min_value=0.01,
            value=1.0,
        )
    with col2:
        risk_free_rate = st.number_input("Risk Free Rate", min_value=0.0, value=0.02, format="%.3f")
        volatility = st.number_input(
            "Volatility",
            min_value=0.0001,
            value=max(volatility_default, 0.0001),
            format="%.4f",
            help="Annualized volatility in decimal form; 0.20 = 20%.",
            key=f"option_volatility_{input_key}",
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
    g4.metric("Per 1 percentage point", f"{result.vega / 100:.4f}")



    g5, g6 = st.columns(2)
    g5.markdown(
        "##### Call Theta",
        help="""
        Measures how much value the call option loses
        due to the passage of time.
    
        Formula:
    
        Θ = −∂C / ∂T
    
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
    
        Θ = −∂P / ∂T
    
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
        "Per 1 percentage point",
        f"{result.rho_call / 100:.4f}"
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
        "Per 1 percentage point",
        f"{result.rho_put / 100:.4f}"
    )


    st.subheader("Option Price Sensitivity")
    st.caption("Option values versus underlying price, with strike, maturity, rate and volatility held constant.")
    spot_grid = np.linspace(stock_price * 0.5, stock_price * 1.5, 101)
    scenario_prices = [
        calculate_option_prices(float(spot), strike_price, risk_free_rate, maturity, volatility)
        for spot in spot_grid
    ]
    sensitivity = pd.DataFrame({
        "Underlying price": spot_grid,
        "Call": [scenario.call_option_price for scenario in scenario_prices],
        "Put": [scenario.put_option_price for scenario in scenario_prices],
    })
    st.line_chart(sensitivity, x="Underlying price", y=["Call", "Put"])
