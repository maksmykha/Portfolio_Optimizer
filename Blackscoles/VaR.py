import numpy as np
import yfinance as yf
from scipy.stats import norm
import pandas as pd
import datetime


def download_data(stock, start_date, end_date):
    data = {}
    ticker = yf.download(stock, start=start_date, end=end_date)
    data = ticker['Close']
    return pd.DataFrame(data)


def calculate_var(position, c, mu, )


if __name__ == "__main__":
    start = datetime.datetime(2014, 1, 1)
    end = datetime.datetime(2026, 1, 1)
    stock_data = download_data('AAPL', start, end)

    print(stock_data.head())