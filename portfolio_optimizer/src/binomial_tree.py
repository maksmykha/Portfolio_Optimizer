import numpy as np


def one_step_call_price(
    stock_price,
    strike_price,
    risk_free_rate,
    up_factor,
    down_factor,
    maturity
):

    payoff_up = max(
        stock_price * up_factor
        - strike_price,
        0
    )

    payoff_down = max(
        stock_price * down_factor
        - strike_price,
        0
    )

    p = (
        np.exp(
            risk_free_rate
            * maturity
        )
        - down_factor
    ) / (
        up_factor
        - down_factor
    )

    call_price = np.exp(
        -risk_free_rate
        * maturity
    ) * (
        p * payoff_up
        +
        (1 - p)
        * payoff_down
    )

    return call_price


def european_call_binomial(stock_price, strike_price, risk_free_rate, maturity, sigma, steps):
    dt=maturity/steps

    up_factor = np.exp(sigma * np.sqrt(dt))
    down_factor = np.exp(-sigma * np.sqrt(dt))

    p = (
                np.exp(
                    risk_free_rate
                    * dt
                )
                - down_factor
        ) / (
                up_factor
                - down_factor
        )
    stock_prices = np.zeros(steps+1)

    for i in range(steps+1):
        stock_prices[i] = stock_price * (up_factor ** (steps-i)) * (down_factor ** i)

    option_values = np.maximum(stock_prices - strike_price, 0)

    for i  in range(steps-1, -1, -1):
        option_values = np.exp(-risk_free_rate * dt) * (p*option_values[:-1] + (1-p)*option_values[1:])

    return option_values

