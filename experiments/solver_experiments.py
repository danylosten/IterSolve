"""Experiments studying matrix size, tolerance, and omega effects on solver performance."""

import numpy as np

from itersolve.comparison import build_comparison_table, compare_methods, find_optimal_omega


def generate_spd_system(n: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((n, n))
    A = M.T @ M + n * np.eye(n)
    x_exact = np.ones(n)
    b = A @ x_exact
    return A, b, x_exact


def experiment_matrix_size():
    print("=== Experiment 1: Matrix size n impact (tol = 1e-7) ===")
    for n in [10, 50, 100, 200]:
        A, b, x_exact = generate_spd_system(n)
        best_w, _ = find_optimal_omega(A, b, tol=1e-7, max_iter=3000)
        results = compare_methods(A, b, tol=1e-7, max_iter=3000, omega=best_w)
        rows = build_comparison_table(results, A=A, b=b, x_exact=x_exact)
        print(f"\nSize n = {n} (best omega = {best_w}):")
        for r in rows:
            print(
                f"  {r.method:<18} | iter={r.iterations:<5d} | "
                f"time={r.execution_time:.5f}s | err={r.reference_error:.2e}"
            )


def experiment_tolerance():
    print("\n=== Experiment 2: Residual tolerance impact (n = 80) ===")
    A, b, x_exact = generate_spd_system(80)
    for tol in [1e-3, 1e-6, 1e-9, 1e-12]:
        results = compare_methods(A, b, tol=tol, max_iter=5000, omega=1.15)
        rows = build_comparison_table(results, A=A, b=b, x_exact=x_exact)
        print(f"\nTolerance tol = {tol:.0e}:")
        for r in rows:
            print(
                f"  {r.method:<18} | iter={r.iterations:<5d} | "
                f"res={r.final_residual:.2e} | err={r.reference_error:.2e}"
            )


if __name__ == "__main__":
    experiment_matrix_size()
    experiment_tolerance()