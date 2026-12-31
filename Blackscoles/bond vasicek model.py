import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


NUM_OF_SIMULATIONS = 100


NUM_OF_POINTS = 200


def monte_carlo_simulation(x, r0, kappa, theta, sigma, T):
    dt = T / float(NUM_OF_POINTS)
    results = []

    for _ in range(NUM_OF_SIMULATIONS):
        rates = [r0]
        for _ in range(NUM_OF_POINTS):
            dr = kappa * (theta - rates[-1]) * dt + sigma * np.sqrt(dt) * np.random.normal()
            rates.append(rates[-1] + dr)
        results.append(rates)


    simulation_data = pd.DataFrame(results)

    return simulation_data



if __name__ == '__main__':
    bond_vasicek_model = monte_carlo_simulation(100, 0.1, 0.3, 0.1, 0.03, 1)
    print(bond_vasicek_model.T)
    plt.plot(bond_vasicek_model.T)
    plt.title('Bond Vasicek Model')
    plt.show()