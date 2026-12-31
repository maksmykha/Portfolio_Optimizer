from __future__ import annotations

from dataclasses import dataclass

from scipy import stats
import numpy as np


@dataclass(frozen=True)
class BlackScholes:
    call_option_price: float
    put_option_price: float
    d1: float
    d2: float
    call_delta: float
    put_delta: float
    gamma: float
    vega: float
    theta_call: float
    theta_put: float
    rho_put: float
    rho_call: float



def calculate_option_prices(stock_price : float,
                      strike_price : float,
                      risk_free_rate : float,
                      T : float | int,
                      sigma : float) -> BlackScholes:
    d1 = (
                 np.log(stock_price / strike_price)
                 + (risk_free_rate + 0.5 * sigma ** 2) * T
         ) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)



    Call = stock_price * stats.norm.cdf(d1) - strike_price * np.exp((-risk_free_rate) * T) * stats.norm.cdf(d2)
    Put = strike_price * np.exp((-risk_free_rate) * T) * stats.norm.cdf(-d2) - stock_price * stats.norm.cdf(-d1)

    call_delta = stats.norm.cdf(d1)
    put_delta = (
            stats.norm.cdf(d1)
            - 1
    )


    gamma = stats.norm.pdf(d1) / (stock_price * sigma * np.sqrt(T))
    vega = stock_price * stats.norm.pdf(d1) * np.sqrt(T)
    theta_call = (
            -(stock_price * stats.norm.pdf(d1) * sigma)
            /
            (2 * np.sqrt(T))
            -
            risk_free_rate
            * strike_price
            * np.exp(
        -risk_free_rate
        * T
    )
            * stats.norm.cdf(d2)
    )
    theta_put = (
            -(stock_price * stats.norm.pdf(d1) * sigma)
            /
            (2 * np.sqrt(T))
            +
            risk_free_rate
            * strike_price
            * np.exp(
        -risk_free_rate
        * T
    )
            * stats.norm.cdf(-d2)
    )
    rho_call = strike_price * np.exp(-risk_free_rate * T) * stats.norm.cdf(d2)
    rho_put = -strike_price * np.exp(-risk_free_rate * T) * stats.norm.cdf(-d2)



    return BlackScholes(call_option_price=float(Call),
                        put_option_price=float(Put),
                        d1=float(d1),
                        d2=float(d2),
                        call_delta=float(call_delta),
                        put_delta=float(put_delta),
                        gamma=float(gamma),
                        vega=float(vega),
                        theta_call=float(theta_call),
                        theta_put=float(theta_put),
                        rho_call=float(rho_call),
                        rho_put=float(rho_put)
            )





