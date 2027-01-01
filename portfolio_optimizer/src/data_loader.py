from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

import pandas as pd
import yfinance as yf

from .assets_catalog import DEFAULT_ASSETS


def get_data(
    assets: Sequence[str] = DEFAULT_ASSETS,
    start: str = "2015-01-01",
    end: str = "2026-08-10",
) -> tuple[pd.DataFrame, list[str]]:
    """Download closing prices for the selected assets."""
    asset_list = list(assets)
    if not asset_list:
        raise ValueError("Select at least one asset.")
    if len(set(asset_list)) != len(asset_list):
        raise ValueError("Asset symbols must be unique.")

    data = yf.download(
        asset_list,
        start=start,
        end=end,
        auto_adjust=False,
        progress=False,
    )

    if data.empty:
        raise ValueError("No market data was downloaded.")

    prices = data["Close"]

    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=asset_list[0])

    missing_assets = [
        asset for asset in asset_list
        if asset not in prices.columns or prices[asset].dropna().empty
    ]
    if missing_assets:
        raise ValueError(
            "No closing prices available for: " + ", ".join(missing_assets)
        )

    prices = prices.loc[:, asset_list]
    prices = prices.dropna(how="all").ffill().dropna()

    if prices.empty:
        raise ValueError("Price data contains no complete observations.")

    return prices, asset_list


@dataclass(frozen=True)
class UnderlyingInputs:
    price: float
    annualized_volatility: float
    price_date: date
    observations: int


def get_underlying_inputs(ticker: str, as_of: date) -> UnderlyingInputs:
    """Estimate volatility from one year of daily closing prices."""
    prices, _ = get_data(
        assets=[ticker],
        start=(as_of - timedelta(days=365)).isoformat(),
        end=(as_of + timedelta(days=1)).isoformat(),
    )
    close = prices[ticker].sort_index().dropna()
    if len(close) < 21 or not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError(f"{ticker}: at least 21 valid positive closing prices required.")
    log_returns = np.log(close).diff().dropna()
    volatility = float(log_returns.std() * np.sqrt(252))
    if not np.isfinite(volatility) or volatility <= 0:
        raise ValueError(f"{ticker}: historical volatility could not be estimated.")
    return UnderlyingInputs(
        price=float(close.iloc[-1]),
        annualized_volatility=volatility,
        price_date=pd.Timestamp(close.index[-1]).date(),
        observations=len(log_returns),
    )
