import numpy as np
import matplotlib.pyplot as plt
def u0(x):
    return 1.0 + 0.5 * np.sin(2.0 * np.pi * x)
def du0(x):
    return np.pi * np.cos(2.0 * np.pi * x)
def flux(u):
    return 0.5 * u**2
def exact(x, t):
    y = np.array(x, dtype=float)
    for _ in range(20):
        r = y + u0(y) * t - x
        r = (r + 0.5) % 1.0 - 0.5
        y = (y - r / (1.0 + du0(y) * t)) % 1.0
    return u0(y)
def init(N):
    dx = 1.0 / N
    xc = (np.arange(N) + 0.5) * dx
    U0 = np.zeros(N)
    U1 = np.zeros(N)
    q, w = np.polynomial.legendre.leggauss(4)
    for j, xj in enumerate(xc):
        xp = xj + 0.5 * dx * q
        x = xp % 1.0
        wt = 0.5 * dx * w
        y = u0(x)
        U0[j] = np.sum(wt * y) / dx
        U1[j] = np.sum(wt * y * (xp - xj)) / (dx**3 / 12.0)
    return U0, U1, xc, dx
def numflux(ul, ur):
    a = np.maximum(np.abs(ul), np.abs(ur))
    return 0.5 * (flux(ul) + flux(ur)) - 0.5 * a * (ur - ul)

def rhs(U0, U1, dx):
    ul = U0 + 0.5 * dx * U1
    ur = np.roll(U0, -1) - 0.5 * dx * np.roll(U1, -1)
    f = numflux(ul, ur)
    fr = f
    fl = np.roll(f, 1)
    vol = 0.5 * dx * U0**2 + dx**3 * U1**2 / 24.0
    dU0 = -(fr - fl) / dx
    dU1 = (12.0 / dx**3) * (vol - 0.5 * dx * (fr + fl))
    return dU0, dU1

def rk3(U0, U1, dt, dx):
    k0, k1 = rhs(U0, U1, dx)
    A0 = U0 + dt * k0
    A1 = U1 + dt * k1
    k0, k1 = rhs(A0, A1, dx)
    B0 = 0.75 * U0 + 0.25 * (A0 + dt * k0)
    B1 = 0.75 * U1 + 0.25 * (A1 + dt * k1)
    k0, k1 = rhs(B0, B1, dx)
    U0 = U0 / 3.0 + 2.0 * (B0 + dt * k0) / 3.0
    U1 = U1 / 3.0 + 2.0 * (B1 + dt * k1) / 3.0
    return U0, U1

def maxspeed(U0, U1, dx):
    ul = np.abs(U0 - 0.5 * dx * U1)
    ur = np.abs(U0 + 0.5 * dx * U1)
    return max(np.max(ul), np.max(ur), 1.0e-14)

def solve(N, T, cfl=0.05):
    U0, U1, xc, dx = init(N)
    t = 0.0
    while t < T:
        dt = min(cfl * dx / (3.0 * maxspeed(U0, U1, dx)), T - t)
        U0, U1 = rk3(U0, U1, dt, dx)
        t += dt
    return U0, U1, xc, dx

def error(U0, U1, xc, dx, T):
    q, w = np.polynomial.legendre.leggauss(6)
    e = 0.0
    for j, xj in enumerate(xc):
        xp = xj + 0.5 * dx * q
        x = xp % 1.0
        uh = U0[j] + U1[j] * (xp - xj)
        e += np.sum(0.5 * dx * w * (uh - exact(x, T)) ** 2)
    return np.sqrt(e)

def plot(U0, U1, xc, dx, T):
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
    plt.plot(xe, exact(xe, T), "--", label="exact")
    plt.legend()
    plt.grid(True)
    plt.show()

def main():
    T = 0.1
    last = None
    print(f"{'N':>6} {'L2 error':>14} {'order':>10}")
    for N in [20, 40, 80, 160]:
        U0, U1, xc, dx = solve(N, T)
        e = error(U0, U1, xc, dx, T)
        o = "-" if last is None else f"{np.log(last / e) / np.log(2.0):.4f}"
        print(f"{N:6d} {e:14.6e} {o:>10}")
        last = e
    U0, U1, xc, dx = solve(40, T)
    plot(U0, U1, xc, dx, T)
    
if __name__ == "__main__":
    main()
