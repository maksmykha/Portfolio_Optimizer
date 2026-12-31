from scipy import stats
import numpy as np

def call_option_price(S, E, T, rf, sigma):
    #first we need to claculate d1 and d2
    d1 = (np.log(S/E) + (rf + (pow(sigma, 2)/2) * T))/(sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    print(f"d1 parameter is: {d1}")
    print(f"d2 parameter is: {d2}")

    return S * stats.norm.cdf(d1) - E * np.exp((-rf) * T) * stats.norm.cdf(d2)




def put_option_price(S, E, T, rf, sigma):
    #first we need to calculate d1 and d2
    d1 = (np.log(S / E) + (rf + (pow(sigma, 2) / 2) * T)) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    print(f"d1 parameter is: {d1}")
    print(f"d2 parameter is: {d2}")

    return E * np.exp((-rf) * T) * stats.norm.cdf(-d2) - S * stats.norm.cdf(-d1)


if __name__ == "__main__":
    S0 = 100
    E = 100
    t = 1
    rf = 0.05
    sigma = 0.2
    call = call_option_price(S0, E, t, rf, sigma)
    put = put_option_price(S0, E, t, rf, sigma)
    print(f"call: {call}")
    print(f"put: {put}")
