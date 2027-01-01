from __future__ import annotations

from collections.abc import Sequence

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
