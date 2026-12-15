"""Iterative methods for solving systems of linear equations Ax = b."""

import time
from typing import Callable, Optional, Tuple
import numpy as np

from .results import SolverResult
from .utils import as_system, as_vector


def compute_residual(A: np.ndarray, x: np.ndarray, b: np.ndarray) -> float:
    """Compute the Euclidean norm of b - A @ x.

    Args:
        A: Finite real square coefficient matrix.
        x: Candidate solution vector.
        b: Right-hand-side vector.

    Returns:
        The residual norm as a float.

    Raises:
        ValueError: If the system or candidate vector is invalid.

    Examples:
        >>> compute_residual([[2]], [1], [3])
        1.0
    """
    A_arr, b_arr = as_system(A, b)
    x_arr = as_vector(x, name="x", size=len(A_arr))
    return float(np.linalg.norm(b_arr - A_arr @ x_arr, ord=2))


def _prepare_solver_inputs(
    A: np.ndarray,
    b: np.ndarray,
    x0: Optional[np.ndarray],
    tol: float,
    max_iter: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate system matrices, initial guess, and stopping criteria."""
    A_arr, b_arr = as_system(A, b)
    n = len(A_arr)

    if tol <= 0 or not np.isfinite(tol):
        raise ValueError("tol must be a positive finite number")
    if not isinstance(max_iter, int) or max_iter <= 0:
        raise ValueError("max_iter must be a positive integer")

    if x0 is None:
        x_init = np.zeros(n, dtype=float)
    else:
        x_init = as_vector(x0, name="x0", size=n).copy()

    return A_arr, b_arr, x_init


def _has_zero_diagonal(diag: np.ndarray) -> bool:
    """Check strictly for exact zero (or subnormal underflow) diagonal entries."""
    return bool(np.any(np.abs(diag) <= np.finfo(float).tiny))


def jacobi(
    A: np.ndarray,
    b: np.ndarray,
    x0: Optional[np.ndarray] = None,
    tol: float = 1e-6,
    max_iter: int = 1000,
) -> SolverResult:
    """Solve Ax = b using simultaneous Jacobi updates.

    Args:
        A: Finite square coefficient matrix.
        b: Right-hand-side vector.
        x0: Initial guess. Defaults to the zero vector.
        tol: Positive finite absolute residual tolerance.
        max_iter: Positive iteration limit.

    Returns:
        A SolverResult with the final iterate and residual history.

    Raises:
        ValueError: If inputs are invalid or a method precondition fails.
        ZeroDivisionError: If a stationary method rejects the diagonal.

    Examples:
        >>> jacobi([[2]], [4]).solution.tolist()
        [2.0]
    """
    A_arr, b_arr, x = _prepare_solver_inputs(A, b, x0, tol, max_iter)
    diag = np.diag(A_arr)
    if _has_zero_diagonal(diag):
        raise ZeroDivisionError("Matrix A has zero diagonal entries; Jacobi cannot proceed")

    R = A_arr - np.diagflat(diag)
    start_time = time.perf_counter()

    res = float(np.linalg.norm(b_arr - A_arr @ x, ord=2))
    history = [res]
    converged = res <= tol
    iterations = 0

    for k in range(1, max_iter + 1):
        if converged:
            break
        x = (b_arr - R @ x) / diag
        res = float(np.linalg.norm(b_arr - A_arr @ x, ord=2))
        history.append(res)
        iterations = k

        if not np.isfinite(res):
            break
        if res <= tol:
            converged = True
            break

    elapsed = time.perf_counter() - start_time
    return SolverResult(
        method="jacobi",
        solution=x,
        iterations=iterations,
        converged=converged,
        final_residual=res,
        residual_history=history,
        execution_time=elapsed,
    )


def gauss_seidel(
    A: np.ndarray,
    b: np.ndarray,
    x0: Optional[np.ndarray] = None,
    tol: float = 1e-6,
    max_iter: int = 1000,
) -> SolverResult:
    """Solve Ax = b using sequential Gauss-Seidel updates.

    Args:
        A: Finite square coefficient matrix.
        b: Right-hand-side vector.
        x0: Initial guess. Defaults to the zero vector.
        tol: Positive finite absolute residual tolerance.
        max_iter: Positive iteration limit.

    Returns:
        A SolverResult with the final iterate and residual history.

    Raises:
        ValueError: If inputs are invalid or a method precondition fails.
        ZeroDivisionError: If a stationary method rejects the diagonal.

    Examples:
        >>> gauss_seidel([[2]], [4]).solution.tolist()
        [2.0]
    """
    return sor(A, b, omega=1.0, x0=x0, tol=tol, max_iter=max_iter, _method_name="gauss_seidel")


def sor(
    A: np.ndarray,
    b: np.ndarray,
    omega: float = 1.25,
    x0: Optional[np.ndarray] = None,
    tol: float = 1e-6,
    max_iter: int = 1000,
    _method_name: str = "sor",
) -> SolverResult:
    """Solve Ax = b using successive over-relaxation.

    Args:
        A: Finite square coefficient matrix.
        b: Right-hand-side vector.
        x0: Initial guess. Defaults to the zero vector.
        tol: Positive finite absolute residual tolerance.
        max_iter: Positive iteration limit.
        omega: SOR relaxation factor strictly between zero and two.
        _method_name: Result label used internally by Gauss-Seidel.

    Returns:
        A SolverResult with the final iterate and residual history.

    Raises:
        ValueError: If inputs are invalid or a method precondition fails.
        ZeroDivisionError: If a stationary method rejects the diagonal.

    Examples:
        >>> sor([[2]], [4], omega=1.0).solution.tolist()
        [2.0]
    """
    if not (0.0 < omega < 2.0) or not np.isfinite(omega):
        raise ValueError("omega must be strictly between 0 and 2")

    A_arr, b_arr, x = _prepare_solver_inputs(A, b, x0, tol, max_iter)
    n = len(A_arr)
    if _has_zero_diagonal(np.diag(A_arr)):
        raise ZeroDivisionError("Matrix A has zero diagonal entries; SOR cannot proceed")

    start_time = time.perf_counter()
    res = float(np.linalg.norm(b_arr - A_arr @ x, ord=2))
    history = [res]
    converged = res <= tol
    iterations = 0

    for k in range(1, max_iter + 1):
        if converged:
            break
        for i in range(n):
            sigma = np.dot(A_arr[i, :i], x[:i]) + np.dot(A_arr[i, i + 1 :], x[i + 1 :])
            x_gs = (b_arr[i] - sigma) / A_arr[i, i]
            x[i] = (1.0 - omega) * x[i] + omega * x_gs

        res = float(np.linalg.norm(b_arr - A_arr @ x, ord=2))
        history.append(res)
        iterations = k

        if not np.isfinite(res):
            break
        if res <= tol:
            converged = True
            break

    elapsed = time.perf_counter() - start_time
    return SolverResult(
        method=_method_name,
        solution=x,
        iterations=iterations,
        converged=converged,
        final_residual=res,
        residual_history=history,
        execution_time=elapsed,
        omega=omega if _method_name == "sor" else None,
    )


def conjugate_gradient(
    A: np.ndarray,
    b: np.ndarray,
    x0: Optional[np.ndarray] = None,
    tol: float = 1e-6,
    max_iter: int = 1000,
) -> SolverResult:
    """Solve Ax = b with conjugate gradients on a symmetric positive definite matrix.

    Args:
        A: Finite square coefficient matrix.
        b: Right-hand-side vector.
        x0: Initial guess. Defaults to the zero vector.
        tol: Positive finite absolute residual tolerance.
        max_iter: Positive iteration limit.

    Returns:
        A SolverResult with the final iterate and residual history.

    Raises:
        ValueError: If inputs are invalid or a method precondition fails.

    Examples:
        >>> conjugate_gradient([[2]], [4]).solution.tolist()
        [2.0]
    """
    A_arr, b_arr, x = _prepare_solver_inputs(A, b, x0, tol, max_iter)
    if not np.allclose(A_arr, A_arr.T, rtol=1e-10, atol=1e-12):
        raise ValueError("Conjugate Gradient requires a symmetric matrix A")

    try:
        np.linalg.cholesky(A_arr)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Conjugate Gradient requires a positive definite matrix A") from exc

    start_time = time.perf_counter()
    r = b_arr - A_arr @ x
    p = r.copy()
    rs_old = float(np.dot(r, r))
    res = float(np.sqrt(rs_old))
    history = [res]
    converged = res <= tol
    iterations = 0

    for k in range(1, max_iter + 1):
        if converged:
            break
        Ap = A_arr @ p
        pAp = float(np.dot(p, Ap))
        if pAp <= 0.0:
            raise ValueError("Matrix A is not positive definite (p^T A p <= 0)")

        alpha = rs_old / pAp
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = float(np.dot(r, r))
        res = float(np.sqrt(rs_new))
        history.append(res)
        iterations = k

        if res <= tol:
            converged = True
            break

        p = r + (rs_new / rs_old) * p
        rs_old = rs_new

    elapsed = time.perf_counter() - start_time
    return SolverResult(
        method="conjugate_gradient",
        solution=x,
        iterations=iterations,
        converged=converged,
        final_residual=res,
        residual_history=history,
        execution_time=elapsed,
    )


_SOLVERS: dict[str, Callable[..., SolverResult]] = {
    "jacobi": jacobi,
    "gauss_seidel": gauss_seidel,
    "gs": gauss_seidel,
    "sor": sor,
    "conjugate_gradient": conjugate_gradient,
    "cg": conjugate_gradient,
}


def solve(
    A: np.ndarray,
    b: np.ndarray,
    method: str = "gauss_seidel",
    x0: Optional[np.ndarray] = None,
    tol: float = 1e-6,
    max_iter: int = 1000,
    omega: float = 1.25,
) -> SolverResult:
    """Solve Ax = b through the shared iterative solver interface.

    Args:
        A: Finite square coefficient matrix.
        b: Right-hand-side vector.
        x0: Initial guess. Defaults to the zero vector.
        tol: Positive finite absolute residual tolerance.
        max_iter: Positive iteration limit.
        method: Solver name. The aliases gs and cg are accepted.
        omega: SOR relaxation factor strictly between zero and two.

    Returns:
        A SolverResult with the final iterate and residual history.

    Raises:
        ValueError: If inputs are invalid or a method precondition fails.
        ZeroDivisionError: If a stationary method rejects the diagonal.

    Examples:
        >>> solve([[2]], [4], method="jacobi").solution.tolist()
        [2.0]
    """
    key = method.lower().strip()
    if key not in _SOLVERS:
        raise ValueError(f"Unknown method '{method}'. Available: {list(_SOLVERS.keys())}")

    if key == "sor":
        return sor(A, b, omega=omega, x0=x0, tol=tol, max_iter=max_iter)
    return _SOLVERS[key](A, b, x0=x0, tol=tol, max_iter=max_iter)
