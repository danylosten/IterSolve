"""Tests for solver comparison utilities and omega optimization."""

import numpy as np

from itersolve.comparison import (
    build_comparison_table,
    compare_methods,
    find_optimal_omega,
    format_comparison_table,
    plot_comparison,
)


def test_comparison_workflow():
    A = np.array(
        [
            [6.0, 1.0, 1.0],
            [1.0, 5.0, 1.0],
            [1.0, 1.0, 4.0],
        ]
    )
    x_exact = np.array([1.0, -2.0, 3.0])
    b = A @ x_exact

    results = compare_methods(A, b, tol=1e-8, max_iter=300, omega=1.1)
    assert set(results.keys()) == {"jacobi", "gauss_seidel", "sor", "conjugate_gradient"}

    table = build_comparison_table(results, A=A, b=b, x_exact=x_exact)
    assert len(table) == 4
    for row in table:
        assert row.converged is True
        assert row.reference_error is not None
        assert row.reference_error < 1e-6

    formatted = format_comparison_table(table)
    assert "jacobi" in formatted
    assert "conjugate_gradient" in formatted


def test_find_optimal_omega():
    A = np.array([[4.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 4.0]])
    b = np.array([15.0, 10.0, 10.0])

    best_w, sweep = find_optimal_omega(A, b, omegas=[0.8, 1.0, 1.1, 1.3], tol=1e-7)
    assert 0.8 <= best_w <= 1.3
    assert len(sweep) == 4


def test_plot_comparison_headless(tmp_path):
    A = np.array([[4.0, 1.0], [1.0, 3.0]])
    b = np.array([1.0, 2.0])
    results = compare_methods(A, b, tol=1e-6)
    out_file = tmp_path / "comparison.png"

    plot_comparison(results, save_path=str(out_file), show=False)
    assert out_file.exists()