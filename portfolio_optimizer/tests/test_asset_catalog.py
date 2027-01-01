import unittest
from unittest.mock import patch

import pandas as pd

from src.assets_catalog import ASSET_CATALOG, DEFAULT_ASSETS
from src.data_loader import get_data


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


if __name__ == "__main__":
    unittest.main()
