# Portfolio_Optimizer

## Dashboard

Run from the repository root using a Python environment with the project's
dependencies installed (Streamlit, pandas, NumPy, SciPy, matplotlib and yfinance):

```bash
streamlit run portfolio_optimizer/Dashboard.py
```

Choose at least two assets in **Portfolio Settings → Assets**. The selection comes
from `portfolio_optimizer/src/assets_catalog.py` and is shared by Portfolio
Optimization and Risk Management. The original default portfolio (VT, QQQ, BND,
GLD) remains available.

**Risk Management** presents one-day VaR and CVaR, annualized volatility,
historical drawdowns and correlations for the selected portfolio. You can compare
maximum-Sharpe, minimum-volatility and equal-weight portfolios.

**Option Pricing** lets you select an underlying from the catalog or enter the
parameters manually. Catalog mode uses the latest available daily closing price
and an annualized log-return volatility estimate from the trailing year of
unadjusted closes. These values remain editable; the model prices European
options without dividends and does not retrieve live option quotes.

## Command line

```bash
python portfolio_optimizer/main.py --assets AAPL MSFT NVDA
```

Without `--assets`, the original default portfolio is used.

## Tests

```bash
cd portfolio_optimizer
python -m unittest discover -s tests -v
```
