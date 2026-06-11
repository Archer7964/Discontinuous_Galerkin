import numpy as np
import matplotlib.pyplot as plt
def u0(x):
    return np.sin(2.0 * np.pi * x)
def exact(x, t, a):
    return u0((x - a * t) % 1.0)
def init(N):
    dx = 1.0 / N
    xc = (np.arange(N) + 0.5) * dx
    U0 = np.zeros(N)
    U1 = np.zeros(N)
    q, w = np.polynomial.legendre.leggauss(4)
    for j, xj in enumerate(xc):
        x = (xj + 0.5 * dx * q) % 1.0
        wt = 0.5 * dx * w
        y = u0(x)
        U0[j] = np.sum(wt * y) / dx
        U1[j] = np.sum(wt * y * (xj + 0.5 * dx * q - xj)) / (dx**3 / 12.0)
    return U0, U1, xc, dx

def rhs(U0, U1, a, dx):
    um = U0 + 0.5 * dx * U1
    up = np.roll(U0, -1) - 0.5 * dx * np.roll(U1, -1)
    f = a * um if a >= 0.0 else a * up
    fr = f
    fl = np.roll(f, 1)
    dU0 = -(fr - fl) / dx
    dU1 = (12.0 / dx**3) * (a * dx * U0 - 0.5 * dx * (fr + fl))
    return dU0, dU1

def rk3(U0, U1, dt, a, dx):
    k0, k1 = rhs(U0, U1, a, dx)
    A0 = U0 + dt * k0
    A1 = U1 + dt * k1
    k0, k1 = rhs(A0, A1, a, dx)
    B0 = 0.75 * U0 + 0.25 * (A0 + dt * k0)
    B1 = 0.75 * U1 + 0.25 * (A1 + dt * k1)
    k0, k1 = rhs(B0, B1, a, dx)
    U0 = U0 / 3.0 + 2.0 * (B0 + dt * k0) / 3.0
    U1 = U1 / 3.0 + 2.0 * (B1 + dt * k1) / 3.0
    return U0, U1

def solve(N, T, a=1.0, cfl=0.05):
    U0, U1, xc, dx = init(N)
    t = 0.0
    while t < T:
        dt = min(cfl * dx / abs(a), T - t)
        U0, U1 = rk3(U0, U1, dt, a, dx)
        t += dt
    return U0, U1, xc, dx

def error(U0, U1, xc, dx, T, a):
    q, w = np.polynomial.legendre.leggauss(6)
    e = 0.0
    for j, xj in enumerate(xc):
        x = (xj + 0.5 * dx * q) % 1.0
        xp = xj + 0.5 * dx * q
        uh = U0[j] + U1[j] * (xp - xj)
        e += np.sum(0.5 * dx * w * (uh - exact(x, T, a)) ** 2)
    return np.sqrt(e)


def plot(U0, U1, xc, dx, T, a):
    xs = []
    us = []
    for j, xj in enumerate(xc):
        x = np.linspace(xj - 0.5 * dx, xj + 0.5 * dx, 20)
        xs.append(x)
        us.append(U0[j] + U1[j] * (x - xj))
    xs = np.concatenate(xs)
    us = np.concatenate(us)
    xe = np.linspace(0.0, 1.0, 600)
    plt.plot(xs, us, label="DG")
    plt.plot(xe, exact(xe, T, a), "--", label="exact")
    plt.legend()
    plt.grid(True)
    plt.show()

def main():
    T = 0.2
    a = 1.0
    last = None
    print(f"{'N':>6} {'L2 error':>14} {'order':>10}")
    for N in [20, 40, 80, 160]:
        U0, U1, xc, dx = solve(N, T, a)
        e = error(U0, U1, xc, dx, T, a)
        o = "-" if last is None else f"{np.log(last / e) / np.log(2.0):.4f}"
        print(f"{N:6d} {e:14.6e} {o:>10}")
        last = e
    U0, U1, xc, dx = solve(40, T, a)
    plot(U0, U1, xc, dx, T, a)

if __name__ == "__main__":
    main()
