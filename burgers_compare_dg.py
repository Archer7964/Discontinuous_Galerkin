import numpy as np
import matplotlib.pyplot as plt
import burgers_dg
import burgers_limiter_dg
import burgers_tvb_dg


def curve(U0, U1, xc, dx):
    xs = []
    us = []
    for j, xj in enumerate(xc):
        x = np.linspace(xj - 0.5 * dx, xj + 0.5 * dx, 20)
        xs.append(x)
        us.append(U0[j] + U1[j] * (x - xj))
    return np.concatenate(xs), np.concatenate(us)


def main():
    N = 120
    T = 0.4
    U0, U1, xc, dx = burgers_dg.solve(N, T)
    V0, V1, _, _ = burgers_limiter_dg.solve(N, T)
    W0, W1, _, _ = burgers_tvb_dg.solve(N, T)
    x, u = curve(U0, U1, xc, dx)
    y, v = curve(V0, V1, xc, dx)
    z, w = curve(W0, W1, xc, dx)
    print("unlimited min/max =", np.min(u), np.max(u))
    print("minmod    min/max =", np.min(v), np.max(v))
    print("TVB       min/max =", np.min(w), np.max(w))
    plt.plot(x, u, label="DG without limiter")
    plt.plot(y, v, label="DG with minmod limiter")
    plt.plot(z, w, label="DG with TVB limiter")
    plt.title("Burgers equation after shock formation")
    plt.legend()
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    main()
