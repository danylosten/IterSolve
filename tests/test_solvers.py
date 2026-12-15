"""Tests for iterative linear system solvers."""

import numpy as np
import pytest

from itersolve.solvers import (
    compute_residual,
    conjugate_gradient,
    gauss_seidel,
    jacobi,
    solve,
    sor,
)


def _spd_diagonally_dominant_system():
    A = np.array(
        [
            [10.0, -1.0, 2.0, 0.0],
            [-1.0, 11.0, -1.0, 3.0],
            [2.0, -1.0, 10.0, -1.0],
            [0.0, 3.0, -1.0, 8.0],
        ]
    )
    x_true = np.array([1.0, 2.0, -1.0, 1.0])
    b = A @ x_true
    return A, b, x_true


@pytest.mark.parametrize("method", ["jacobi", "gauss_seidel", "sor", "conjugate_gradient"])
def test_solvers_known_solution(method):
    A, b, x_true = _spd_diagonally_dominant_system()
    res = solve(A, b, method=method, tol=1e-9, max_iter=500, omega=1.1)

    assert res.converged is True
    assert np.allclose(res.solution, x_true, atol=1e-7)
    assert res.final_residual <= 1e-9
    assert len(res.residual_history) == res.iterations + 1
    assert np.isclose(res.residual_history[-1], compute_residual(A, res.solution, b))


def test_max_iter_limit():
    A, b, _ = _spd_diagonally_dominant_system()
    res = jacobi(A, b, tol=1e-14, max_iter=2)

    assert res.converged is False
    assert res.iterations == 2
    assert len(res.residual_history) == 3


def test_invalid_omega_raises():
    A, b, _ = _spd_diagonally_dominant_system()
    with pytest.raises(ValueError):
        sor(A, b, omega=2.1)
    with pytest.raises(ValueError):
        sor(A, b, omega=0.0)


def test_non_symmetric_cg_raises():
    A = np.array([[5.0, 2.0], [1.0, 4.0]])
    b = np.array([1.0, 2.0])
    with pytest.raises(ValueError):
        conjugate_gradient(A, b)


def test_zero_diagonal_raises():
    A = np.array([[0.0, 1.0], [1.0, 2.0]])
    b = np.array([1.0, 2.0])
    with pytest.raises(ZeroDivisionError):
        jacobi(A, b)
    with pytest.raises(ZeroDivisionError):
        gauss_seidel(A, b)

def test_small_nonzero_diagonal_allowed():
    A = np.array([[1e-10, 0.0], [0.0, 2.0]])
    b = np.array([1e-10, 4.0])
    res = jacobi(A, b, tol=1e-12, max_iter=10)
    assert res.converged is True
    assert np.allclose(res.solution, [1.0, 2.0])


def test_negative_definite_symmetric_cg_raises():
    A = np.array([[-4.0, -1.0], [-1.0, -3.0]])
    b = np.array([0.0, 0.0])  # even with x0=0 giving zero residual, A is not PD
    with pytest.raises(ValueError, match="positive definite"):
        conjugate_gradient(A, b)