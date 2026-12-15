"""Demonstration comparing Jacobi, Gauss-Seidel, SOR, and Conjugate Gradient."""

import numpy as np

from itersolve.comparison import (
    build_comparison_table,
    compare_methods,
    find_optimal_omega,
    format_comparison_table,
    plot_comparison,
)


def create_tridiagonal_system(n: int = 30):
    main_diag = 4.0 * np.ones(n)
    off_diag = -1.0 * np.ones(n - 1)
    A = np.diag(main_diag) + np.diag(off_diag, k=1) + np.diag(off_diag, k=-1)
    x_exact = np.sin(np.linspace(0, np.pi, n))
    b = A @ x_exact
    return A, b, x_exact


def main():
    A, b, x_exact = create_tridiagonal_system(n=30)

    best_omega, _ = find_optimal_omega(A, b, tol=1e-8)
    print(f"Optimal relaxation parameter omega for SOR: {best_omega}\n")

    results = compare_methods(A, b, tol=1e-8, max_iter=2000, omega=best_omega)
    table = build_comparison_table(results, A=A, b=b, x_exact=x_exact)
    print(format_comparison_table(table))

    plot_comparison(results, show=True)


if __name__ == "__main__":
    main()