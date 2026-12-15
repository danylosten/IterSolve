"""Convergence analysis utilities for iterative linear system solvers."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np

from itersolve.results import SolverResult
from itersolve.utils import as_matrix

MethodName = Literal["jacobi", "gauss_seidel", "sor"]


@dataclass(frozen=True)
class ConvergenceReport:
    """Convergence check result for a linear system and iterative method.

    Attributes:
        method: Stationary method name.
        spectral_radius: Maximum absolute eigenvalue of its iteration matrix.
        is_convergent: Whether the spectral radius is strictly below one.
        is_diagonally_dominant: Whether A is strictly row diagonally dominant.
        is_positive_definite: Whether the symmetric part of A is positive definite.
        omega: Relaxation factor for SOR, or None.

    Examples:
        >>> import numpy as np
        >>> a = np.array([[4.0, -1.0], [-1.0, 4.0]])
        >>> report = check_convergence(a, method="jacobi")
        >>> report.is_convergent
        True
    """

    method: MethodName
    spectral_radius: float
    is_convergent: bool
    is_diagonally_dominant: bool
    is_positive_definite: bool
    omega: float | None = None


def _validate_method(method: str) -> MethodName:
    """Validate iterative method name."""
    if method not in ("jacobi", "gauss_seidel", "sor"):
        raise ValueError(f"Unsupported method: {method!r}")
    return method


def _validate_omega(omega: float | None, method: MethodName) -> float:
    """Validate relaxation factor omega for SOR."""
    if method != "sor":
        if omega is not None:
            raise ValueError("omega can only be set for 'sor'")
        return 1.0
    if omega is None or isinstance(omega, bool) or not np.isfinite(omega) or not (0.0 < omega < 2.0):
        raise ValueError("omega must be a finite number in (0, 2) for 'sor'")
    return float(omega)


def _split_matrix(a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split A = D - L - U into diagonal D, strictly lower L, and strictly upper U."""
    diag_vals = np.diag(a)
    if np.any(diag_vals == 0.0):
        raise ValueError("Matrix diagonal must not contain zeros")
    d_mat = np.diag(diag_vals)
    l_strict = -np.tril(a, k=-1)
    u_strict = -np.triu(a, k=1)
    return d_mat, l_strict, u_strict


def _get_residual_history(result: SolverResult) -> list[float]:
    """Extract non-empty residual history from SolverResult."""
    if not isinstance(result, SolverResult):
        raise TypeError("result must be a SolverResult instance")
    history = result.residual_history
    if not history:
        raise ValueError("SolverResult must contain a non-empty residual_history")
    values = [float(v) for v in history]
    if not all(np.isfinite(v) and v >= 0.0 for v in values):
        raise ValueError("residual_history must contain non-negative finite numbers")
    return values


def is_diagonally_dominant(a: np.ndarray, strict: bool = True) -> bool:
    """Check whether a square matrix is diagonally dominant by rows.

    Args:
        a: Finite real square matrix.
        strict: Use a strict inequality when true.

    Returns:
        True if each diagonal magnitude meets the row dominance criterion.

    Raises:
        ValueError: If the matrix is invalid.
        TypeError: If strict is not a bool.

    Examples:
        >>> import numpy as np
        >>> a = np.array([[4.0, -1.0], [-1.0, 4.0]])
        >>> is_diagonally_dominant(a)
        True
    """
    mat = as_matrix(a, square=True)
    if not isinstance(strict, bool):
        raise TypeError("strict must be a bool")

    abs_mat = np.abs(mat)
    diag = np.diag(abs_mat)
    off_diag_sum = np.sum(abs_mat, axis=1) - diag
    if strict:
        return bool(np.all(diag > off_diag_sum))
    return bool(np.all(diag >= off_diag_sum))


def is_positive_definite(a: np.ndarray) -> bool:
    """Check whether the symmetric part of a square matrix is positive definite.

    Args:
        a: Finite real square matrix.

    Returns:
        True if every eigenvalue of (a + a.T) / 2 is positive.

    Raises:
        ValueError: If the matrix is invalid.

    Examples:
        >>> import numpy as np
        >>> a = np.array([[2.0, -1.0], [-1.0, 2.0]])
        >>> is_positive_definite(a)
        True
    """
    mat = as_matrix(a, square=True)
    sym = 0.5 * (mat + mat.T)
    eigenvalues = np.linalg.eigvalsh(sym)
    return bool(np.all(eigenvalues > 0.0))


def iteration_matrix(
    a: np.ndarray,
    method: MethodName = "jacobi",
    omega: float | None = None,
) -> np.ndarray:
    """Compute the iteration matrix for Jacobi, Gauss-Seidel, or SOR.

    Args:
        a: Finite real square matrix with a nonzero diagonal.
        method: "jacobi", "gauss_seidel", or "sor".
        omega: Relaxation factor in (0, 2), required for SOR only.

    Returns:
        The matrix T in the affine iteration x_next = T @ x + c.

    Raises:
        ValueError: If the matrix, method, or omega is invalid.

    Examples:
        >>> import numpy as np
        >>> a = np.array([[4.0, 1.0], [1.0, 3.0]])
        >>> iteration_matrix(a, method="jacobi").shape
        (2, 2)
    """
    mat = as_matrix(a, square=True)
    valid_method = _validate_method(method)
    w = _validate_omega(omega, valid_method)
    d_mat, l_strict, u_strict = _split_matrix(mat)

    if valid_method == "jacobi":
        return np.linalg.solve(d_mat, l_strict + u_strict)
    if valid_method == "gauss_seidel":
        return np.linalg.solve(d_mat - l_strict, u_strict)
    return np.linalg.solve(d_mat - w * l_strict, (1.0 - w) * d_mat + w * u_strict)


def spectral_radius(
    a: np.ndarray,
    method: MethodName = "jacobi",
    omega: float | None = None,
) -> float:
    """Compute the spectral radius of the iteration matrix.

    Args:
        a: Finite real square coefficient matrix with a nonzero diagonal.
        method: Stationary method used to construct the iteration matrix.
        omega: Relaxation factor in (0, 2), required for SOR only.

    Returns:
        The largest absolute eigenvalue of the iteration matrix.

    Raises:
        ValueError: If the matrix, method, or omega is invalid.

    Examples:
        >>> import numpy as np
        >>> a = np.array([[4.0, -1.0], [-1.0, 4.0]])
        >>> round(spectral_radius(a, method="jacobi"), 2)
        0.25
    """
    t_mat = iteration_matrix(a=a, method=method, omega=omega)
    return float(np.max(np.abs(np.linalg.eigvals(t_mat))))


def check_convergence(
    a: np.ndarray,
    method: MethodName = "jacobi",
    omega: float | None = None,
) -> ConvergenceReport:
    """Check convergence conditions and matrix properties for an iterative method.

    Args:
        a: Finite real square coefficient matrix with a nonzero diagonal.
        method: "jacobi", "gauss_seidel", or "sor".
        omega: Relaxation factor in (0, 2), required for SOR only.

    Returns:
        A ConvergenceReport with the spectral radius and matrix properties.

    Raises:
        ValueError: If the matrix, method, or omega is invalid.

    Examples:
        >>> import numpy as np
        >>> a = np.array([[5.0, 1.0], [1.0, 5.0]])
        >>> check_convergence(a, method="gauss_seidel").is_convergent
        True
    """
    mat = as_matrix(a, square=True)
    valid_method = _validate_method(method)
    w = _validate_omega(omega, valid_method)
    rho = spectral_radius(a=mat, method=valid_method, omega=omega if valid_method == "sor" else None)

    return ConvergenceReport(
        method=valid_method,
        spectral_radius=rho,
        is_convergent=bool(rho < 1.0),
        is_diagonally_dominant=is_diagonally_dominant(mat, strict=True),
        is_positive_definite=is_positive_definite(mat),
        omega=w if valid_method == "sor" else None,
    )


def residual_progression(result: SolverResult) -> Iterator[tuple[int, float]]:
    """Yield iteration index and residual norm pairs from SolverResult.

    Args:
        result: SolverResult with a nonempty history of finite, nonnegative residuals.

    Yields:
        Pairs of iteration index and residual norm, starting at zero.

    Raises:
        TypeError: If result is not a SolverResult.
        ValueError: If the residual history is empty or invalid.

    Examples:
        >>> import numpy as np
        >>> from itersolve.results import SolverResult
        >>> res = SolverResult(method="jacobi", solution=np.array([1.0]), iterations=1, converged=True, final_residual=0.1, residual_history=[1.0, 0.1])
        >>> list(residual_progression(res))
        [(0, 1.0), (1, 0.1)]
    """
    history = _get_residual_history(result)
    for step, norm in enumerate(history):
        yield step, norm


def plot_residual_history(result: SolverResult) -> plt.Axes:
    """Plot residual norms from a SolverResult instance.

    Args:
        result: SolverResult with a nonempty history of finite, nonnegative residuals.

    Returns:
        The Matplotlib axes for a new figure on a linear scale.

    Raises:
        TypeError: If result is not a SolverResult.
        ValueError: If the residual history is empty or invalid.

    Examples:
        >>> import numpy as np
        >>> from itersolve.results import SolverResult
        >>> res = SolverResult(method="jacobi", solution=np.array([1.0]), iterations=1, converged=True, final_residual=0.1, residual_history=[1.0, 0.1])
        >>> ax = plot_residual_history(res)
        >>> ax.get_xlabel()
        'Iteration'
    """
    points = list(residual_progression(result))
    steps = [step for step, _ in points]
    norms = [norm for _, norm in points]

    _, ax = plt.subplots()
    ax.plot(steps, norms, marker="o")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Residual norm")
    ax.grid(True)
    return ax
