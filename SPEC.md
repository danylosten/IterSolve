# IterSolve specification

**Course** — Special Programming Languages

**Project topic** — Development of a Python library for studying iterative convergence, analyzing matrix conditioning, and comparing methods for solving systems of linear algebraic equations.

## Problem and scope

Given a real, finite system of linear equations $Ax=b$, IterSolve should help a user assess sensitivity to perturbations, predict convergence where a stationary iteration exists, and compare applicable solvers. A control example should demonstrate the workflow on a system derived from real observations.

## Architecture

| Module | Responsibility |
| --- | --- |
| `conditioning` | Matrix norms, condition numbers, numerical rank checks, and perturbation experiments |
| `convergence` | Iteration matrices, spectral radii, convergence reports, and residual plots |
| `solvers` | Jacobi, Gauss–Seidel, SOR, and conjugate gradient through a shared solver interface |
| `comparison` | Running applicable solvers, selecting an SOR relaxation factor, and presenting results |
| `utils`, `results` | Common input validation and the `SolverResult` contract |

Modules share validated NumPy arrays. A solver returns the solution, convergence flag, iteration count, final residual, residual history, and elapsed time in a `SolverResult`. Both the convergence and comparison modules use that history. NumPy handles numerical operations, while Matplotlib produces figures.

## Functional requirements

1. Accept dense real inputs. Validate dimensions, finite values, and method-specific options. System solvers require a nonempty square coefficient matrix and a matching one-dimensional right-hand side.
2. Compute matrix norms and condition numbers. Detect numerical rank loss and measure the effect of changes to the matrix and right-hand side, separately and jointly.
3. Construct iteration matrices for Jacobi, Gauss–Seidel, and SOR. Report the spectral radius and use $\rho(T)<1$ to determine convergence for arbitrary initial guesses. Conjugate gradient requires a symmetric positive definite matrix and uses a different convergence framework.
4. Run the four iterative solvers with a configurable initial guess, residual tolerance, and iteration limit. Record whether the method reached tolerance.
5. Compare the selected methods using iteration counts, elapsed time, final residual, and, when supplied, error against a reference solution. Search a grid of valid relaxation factors for SOR and report when no candidate converges.
6. Provide examples for each module, a combined demo, and a Jupyter notebook that builds a system from real data and interprets the results.

## Packaging and verification

- Make the package installable on Python 3.10 or later with `python -m pip install -e ".[dev]"`.
- Document public functions and result classes with English docstrings and examples. Keep shared validation in `utils` and use consistent names and signatures across modules.
- Test known solutions, invalid inputs, solver applicability, and agreement between an iteration matrix and a solver step. Run the test suite with `python -m pytest`.
- In the control notebook, cite the dataset, show how it becomes $A$ and $b$, compare iterative results against a direct reference, and plot residual histories.
