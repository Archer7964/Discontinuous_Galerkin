import numpy as np
import matplotlib.pyplot as plt

def u0(x):
    return 1.0 + 0.5 * np.sin(2.0 * np.pi * x)
def flux(u):
    return 0.5 * u**2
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

def minmod(a, b, c):
    same = (np.sign(a) == np.sign(b)) & (np.sign(a) == np.sign(c))
    m = np.minimum(np.abs(a), np.minimum(np.abs(b), np.abs(c)))
    return np.where(same, np.sign(a) * m, 0.0)

def tvb(a, b, c, dx, M):
    return np.where(np.abs(a) <= M * dx**2, a, minmod(a, b, c))

def limit(U0, U1, dx, M):
    d = 0.5 * dx * U1
    left = U0 - np.roll(U0, 1)
    right = np.roll(U0, -1) - U0
    d = tvb(d, left, right, dx, M)
    return U0, 2.0 * d / dx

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

def rk3(U0, U1, dt, dx, M):
    k0, k1 = rhs(U0, U1, dx)
    A0, A1 = limit(U0 + dt * k0, U1 + dt * k1, dx, M)
    k0, k1 = rhs(A0, A1, dx)
    B0 = 0.75 * U0 + 0.25 * (A0 + dt * k0)
    B1 = 0.75 * U1 + 0.25 * (A1 + dt * k1)
    B0, B1 = limit(B0, B1, dx, M)
    k0, k1 = rhs(B0, B1, dx)
    U0 = U0 / 3.0 + 2.0 * (B0 + dt * k0) / 3.0
    U1 = U1 / 3.0 + 2.0 * (B1 + dt * k1) / 3.0
    return limit(U0, U1, dx, M)

def maxspeed(U0, U1, dx):
    ul = np.abs(U0 - 0.5 * dx * U1)
    ur = np.abs(U0 + 0.5 * dx * U1)
    return max(np.max(ul), np.max(ur), 1.0e-14)

def solve(N, T, cfl=0.05, M=50.0):
    U0, U1, xc, dx = init(N)
    t = 0.0
    while t < T:
        dt = min(cfl * dx / (3.0 * maxspeed(U0, U1, dx)), T - t)
        U0, U1 = rk3(U0, U1, dt, dx, M)
        t += dt
    return U0, U1, xc, dx

def plot(U0, U1, xc, dx):
    xs = []
    us = []
    for j, xj in enumerate(xc):
        x = np.linspace(xj - 0.5 * dx, xj + 0.5 * dx, 20)
        xs.append(x)
        us.append(U0[j] + U1[j] * (x - xj))
    plt.plot(np.concatenate(xs), np.concatenate(us), label="TVB limited DG")
    plt.legend()
    plt.grid(True)
    plt.show()

def main():
    U0, U1, xc, dx = solve(120, 0.4)
    print("mass =", np.sum(U0) * dx)
    print("min  =", np.min(U0 - 0.5 * dx * U1))
    print("max  =", np.max(U0 + 0.5 * dx * U1))
    plot(U0, U1, xc, dx)

if __name__ == "__main__":
    main()
