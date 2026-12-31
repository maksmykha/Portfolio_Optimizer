import matplotlib.pyplot as plt
import numpy as np



def vasicek_model(r0, kappa, theta, sigma, T, N):

    dt = T/float(N)
    t = np.linspace(0, T, N+1)
    rates = [r0]

    for _ in range(N):
        dr = kappa * (theta - rates[-1]) * dt + sigma * np.sqrt(dt) * np.random.normal()
        rates.append(rates[-1] + dr)

    return t, rates



def plot_model (t,r):
    plt.plot(t,r)
    plt.xlabel('Time (t)')
    plt.ylabel('Interest rates(r)')
    plt.title('Vasicek model')
    plt.show()



if __name__ == '__main__':
    time, interest_rate = vasicek_model(1.3, 5, 1.4, 0.02, 2, 1000)
    plot_model(time, interest_rate)