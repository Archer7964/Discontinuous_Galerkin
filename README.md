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

- `Notes.py`
  Handwritten notes during the learning process of the DG method

## Run

```bash
python3 linear_dg.py
python3 burgers_dg.py
```

Each script prints a convergence table and plots the numerical solution against the exact solution.
