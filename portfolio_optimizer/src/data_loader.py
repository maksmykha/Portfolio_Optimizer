from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
import yfinance as yf

DEFAULT_ASSETS = ["VT", "QQQ", "BND", "GLD"]


def get_data(
    assets: Sequence[str] = DEFAULT_ASSETS,
    start: str = "2015-01-01",
    end: str = "2026-08-10",
) -> tuple[pd.DataFrame, list[str]]:
    """Download closing prices for the selected assets."""
    asset_list = list(assets)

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

    prices = prices.loc[:, asset_list]
    prices = prices.dropna(how="all").ffill().dropna()

    if prices.empty:
        raise ValueError("Price data contains no complete observations.")

    return prices, asset_list
