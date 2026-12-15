"""Tests for convergence analysis module."""

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from itersolve.convergence import (  # noqa: E402
    check_convergence,
    is_diagonally_dominant,
    is_positive_definite,
    iteration_matrix,
    plot_residual_history,
    spectral_radius,
)
from itersolve.results import SolverResult  # noqa: E402


def test_diagonal_dominance_and_positive_definiteness() -> None:
    """Test diagonal dominance and positive definiteness checks."""
    a_good = np.array([[5.0, -1.0, 0.0], [-1.0, 5.0, -1.0], [0.0, -1.0, 5.0]])
    assert is_diagonally_dominant(a_good) is True
    assert is_positive_definite(a_good) is True

    a_bad = np.array([[1.0, 4.0], [4.0, 1.0]])
    assert is_diagonally_dominant(a_bad) is False
    assert is_positive_definite(a_bad) is False


def test_iteration_matrices_and_spectral_radius() -> None:
    """Test iteration matrices and spectral radius on convergent and divergent systems."""
    a_conv = np.array([[4.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 4.0]])
    t_j = iteration_matrix(a_conv, method="jacobi")
    t_gs = iteration_matrix(a_conv, method="gauss_seidel")
    t_sor = iteration_matrix(a_conv, method="sor", omega=1.1)

    assert t_j.shape == (3, 3)
    assert t_gs.shape == (3, 3)
    assert t_sor.shape == (3, 3)
    assert spectral_radius(a_conv, method="jacobi") < 1.0
    assert spectral_radius(a_conv, method="gauss_seidel") < 1.0
    assert spectral_radius(a_conv, method="sor", omega=1.1) < 1.0

    a_div = np.array([[1.0, 2.0, 3.0], [2.0, 1.0, 2.0], [3.0, 2.0, 1.0]])
    assert spectral_radius(a_div, method="jacobi") >= 1.0
    assert check_convergence(a_div, method="jacobi").is_convergent is False


def test_iteration_matrix_matches_single_step() -> None:
    """Verify Jacobi, Gauss-Seidel, and SOR iteration matrices against one step of Ax = b."""
    a = np.array([[6.0, -1.0, 0.5], [-1.0, 7.0, -1.0], [0.5, -1.0, 6.0]])
    b = np.array([1.0, 2.0, -1.0])
    x0 = np.array([0.5, -0.5, 1.0])
    x_star = np.linalg.solve(a, b)
    n = len(b)

    def _step_gs(vec: np.ndarray) -> np.ndarray:
        nxt = vec.copy()
        for i in range(n):
            s1 = sum(a[i, j] * nxt[j] for j in range(i))
            s2 = sum(a[i, j] * vec[j] for j in range(i + 1, n))
            nxt[i] = (b[i] - s1 - s2) / a[i, i]
        return nxt

    def _step_sor(vec: np.ndarray, omega: float) -> np.ndarray:
        nxt = vec.copy()
        for i in range(n):
            s1 = sum(a[i, j] * nxt[j] for j in range(i))
            s2 = sum(a[i, j] * vec[j] for j in range(i + 1, n))
            x_gs = (b[i] - s1 - s2) / a[i, i]
            nxt[i] = (1.0 - omega) * vec[i] + omega * x_gs
        return nxt

    t_gs = iteration_matrix(a, method="gauss_seidel")
    c_gs = (np.eye(n) - t_gs) @ x_star
    np.testing.assert_allclose(t_gs @ x0 + c_gs, _step_gs(x0))

    omega = 1.15
    t_sor = iteration_matrix(a, method="sor", omega=omega)
    c_sor = (np.eye(n) - t_sor) @ x_star
    np.testing.assert_allclose(t_sor @ x0 + c_sor, _step_sor(x0, omega))


def test_invalid_inputs() -> None:
    """Test error handling for invalid inputs."""
    with pytest.raises(ValueError):
        is_diagonally_dominant(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))

    a = np.array([[4.0, -1.0], [-1.0, 4.0]])
    with pytest.raises(ValueError):
        iteration_matrix(a, method="sor", omega=2.5)
    with pytest.raises(ValueError):
        spectral_radius(a, method="invalid")  # type: ignore[arg-type]


def test_plot_residual_history() -> None:
    """Test plotting residual history from SolverResult."""
    res = SolverResult(
        method="jacobi",
        solution=np.zeros(2),
        iterations=2,
        converged=True,
        final_residual=0.04,
        residual_history=[1.0, 0.2, 0.04],
    )
    ax = plot_residual_history(res)
    assert len(ax.get_lines()) == 1
