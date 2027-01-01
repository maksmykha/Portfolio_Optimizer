from datetime import date
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.assets_catalog import ASSET_CATALOG, DEFAULT_ASSETS
from src.data_loader import get_data, get_underlying_inputs


class AssetCatalogTests(unittest.TestCase):
    def test_default_assets_are_in_catalog(self):
        for ticker in DEFAULT_ASSETS:
            self.assertIn(ticker, ASSET_CATALOG)

    @patch("src.data_loader.yf.download")
    def test_selected_assets_keep_requested_order(self, download):
        download.return_value = pd.concat(
            {"Close": pd.DataFrame({"AAPL": [100, 101], "MSFT": [200, 202]})},
            axis=1,
        )
        prices, assets = get_data(["MSFT", "AAPL"])
        self.assertEqual(download.call_args.args[0], ["MSFT", "AAPL"])
        self.assertEqual(assets, ["MSFT", "AAPL"])
        self.assertEqual(list(prices.columns), assets)

    @patch("src.data_loader.yf.download")
    def test_missing_asset_is_reported(self, download):
        download.return_value = pd.concat(
            {"Close": pd.DataFrame({"AAPL": [100, 101], "MSFT": [None, None]})},
            axis=1,
        )
        with self.assertRaisesRegex(ValueError, "MSFT"):
            get_data(["AAPL", "MSFT"])

    @patch("src.data_loader.yf.download")
    def test_empty_and_duplicate_selections_are_rejected(self, download):
        for assets in ([], ["AAPL", "AAPL"]):
            with self.subTest(assets=assets), self.assertRaises(ValueError):
                get_data(assets)
        download.assert_not_called()


    @patch("src.data_loader.yf.download")
    def test_underlying_price_and_volatility_from_selected_ticker(self, download):
        dates = pd.bdate_range("2026-01-01", periods=30)
        prices = pd.Series(100 * np.exp(np.cumsum(np.linspace(-0.02, 0.02, 30))), index=dates)
        download.return_value = pd.concat({"Close": prices.to_frame("NVDA")}, axis=1)
        result = get_underlying_inputs("NVDA", date(2026, 3, 1))
        self.assertEqual(download.call_args.args[0], ["NVDA"])
        self.assertEqual(download.call_args.kwargs["end"], "2026-03-02")
        self.assertAlmostEqual(result.price, prices.iloc[-1])
        self.assertAlmostEqual(result.annualized_volatility, np.log(prices).diff().std() * np.sqrt(252))
        self.assertEqual(result.price_date, dates[-1].date())
        self.assertEqual(result.observations, 29)

    @patch("src.data_loader.yf.download")
    def test_underlying_with_insufficient_history(self, download):
        download.return_value = pd.concat({"Close": pd.DataFrame({"NVDA": [100, 101]})}, axis=1)
        with self.assertRaisesRegex(ValueError, "21 valid"):
            get_underlying_inputs("NVDA", date(2026, 3, 1))


if __name__ == "__main__":
    unittest.main()
