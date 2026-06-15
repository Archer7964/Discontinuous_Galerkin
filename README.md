# Discontinuous Galerkin Examples

This folder contains simple one-dimensional \(P^1\) Discontinuous Galerkin examples for learning purposes.

## Files

- `linear_dg.py`  
  Solves the linear advection equation
  \[
  u_t + a u_x = 0
  \]
  with periodic boundary conditions. It uses an upwind numerical flux, SSP-RK3 time stepping, and prints an \(L^2\) convergence table.

- `burgers_dg.py`  
  Solves the inviscid Burgers equation
  \[
  u_t + \left(\frac{u^2}{2}\right)_x = 0
  \]
  before shock formation. It uses a Rusanov numerical flux, SSP-RK3 time stepping, and prints an \(L^2\) convergence table.

- `burgers_limiter_dg.py`  
  Solves the inviscid Burgers equation after shock formation using the same \(P^1\)-DG structure plus a minmod slope limiter. It prints basic mass/min/max diagnostics and plots the limited solution.

- `burgers_tvb_dg.py`  
  Solves the inviscid Burgers equation after shock formation using a TVB-modified minmod slope limiter.

- `burgers_compare_dg.py`  
  Compares the inviscid Burgers solution after shock formation without a limiter, with a minmod limiter, and with a TVB limiter.

## Run

```bash
python3 linear_dg.py
python3 burgers_dg.py
python3 burgers_limiter_dg.py
python3 burgers_tvb_dg.py
python3 burgers_compare_dg.py
```

The convergence scripts print error tables. The limiter scripts plot shock-capturing results for Burgers' equation.
