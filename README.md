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
