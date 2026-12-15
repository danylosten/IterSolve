"""Comparison tools, metrics tables, plots, and omega tuning for iterative solvers."""

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence
import numpy as np
import matplotlib.pyplot as plt

from .results import SolverResult
from .solvers import _SOLVERS, solve, sor
from .utils import as_system, as_vector


@dataclass
class ComparisonRow:
    """Store summary metrics for one method in a comparison table.

    Attributes:
        method: Name used in the comparison.
        converged: Whether the solver reached the tolerance.
        iterations: Number of completed iterations.
        execution_time: Solver time in seconds.
        final_residual: Norm of the final residual.
        reference_error: Euclidean error against a reference, or None.
        omega: Relaxation factor for SOR, or None.

    Examples:
        >>> row = ComparisonRow("jacobi", True, 1, 0.001, 0.0, None)
        >>> row.iterations
        1
    """

    method: str
    converged: bool
    iterations: int
    execution_time: float
    final_residual: float
    reference_error: Optional[float]
    omega: Optional[float] = None


def compare_methods(
    A: np.ndarray,
    b: np.ndarray,
    methods: Sequence[str] = ("jacobi", "gauss_seidel", "sor", "conjugate_gradient"),
    x0: Optional[np.ndarray] = None,
    tol: float = 1e-6,
    max_iter: int = 1000,
    omega: float = 1.25,
    skip_inapplicable: bool = True,
) -> Dict[str, SolverResult]:
    """Run multiple iterative methods on the same system.

    Args:
        A: Finite square coefficient matrix.
        b: Right-hand-side vector.
        methods: Solver names understood by solve.
        x0: Initial guess shared by the methods.
        tol: Positive finite absolute residual tolerance.
        max_iter: Positive iteration limit per method.
        omega: SOR relaxation factor in (0, 2).
        skip_inapplicable: Skip methods that reject the matrix when true.

    Returns:
        A dictionary keyed by the supplied method names. If every
        method is skipped, it is empty.

    Raises:
        ValueError: If the system, initial guess, names, or options
            are invalid, or a method rejects the matrix in strict mode.
        ZeroDivisionError: If a method rejects the diagonal in strict mode.

    Examples:
        >>> list(compare_methods([[2]], [4], methods=("jacobi",)))
        ['jacobi']
    """
    A_arr, b_arr = as_system(A, b)
    n = len(A_arr)

    if x0 is not None:
        x0_arr: Optional[np.ndarray] = as_vector(x0, name="x0", size=n)
    else:
        x0_arr = None

    if tol <= 0 or not np.isfinite(tol):
        raise ValueError("tol must be a positive finite number")
    if not isinstance(max_iter, int) or max_iter <= 0:
        raise ValueError("max_iter must be a positive integer")
    if not (0.0 < omega < 2.0) or not np.isfinite(omega):
        raise ValueError("omega must be strictly between 0 and 2")

    method_list = list(methods)
    if not method_list:
        raise ValueError("methods must contain at least one solver name")

    for m in method_list:
        key = m.lower().strip()
        if key not in _SOLVERS:
            raise ValueError(f"Unknown method '{m}'. Available: {list(_SOLVERS.keys())}")

    results: Dict[str, SolverResult] = {}
    for m in method_list:
        try:
            results[m] = solve(
                A_arr, b_arr, method=m, x0=x0_arr, tol=tol, max_iter=max_iter, omega=omega
            )
        except (ValueError, ZeroDivisionError):
            if not skip_inapplicable:
                raise
    return results


def build_comparison_table(
    results: Dict[str, SolverResult],
    A: Optional[np.ndarray] = None,
    b: Optional[np.ndarray] = None,
    x_exact: Optional[np.ndarray] = None,
) -> List[ComparisonRow]:
    """Summarize solver outcomes and optional reference errors.

    Args:
        results: Dictionary returned by compare_methods.
        A: Coefficient matrix for an optional direct reference.
        b: Right-hand side for an optional direct reference.
        x_exact: Optional reference solution, taking precedence over A and b.

    Returns:
        One ComparisonRow for each entry in results. The reference
        error is omitted if no reference was provided or computed.

    Raises:
        ValueError: If supplied reference inputs are invalid.
        numpy.linalg.LinAlgError: If the direct reference system is singular.

    Examples:
        >>> results = compare_methods([[2]], [4], methods=("jacobi",))
        >>> build_comparison_table(results, x_exact=[2])[0].reference_error
        0.0
    """
    if x_exact is None and A is not None and b is not None:
        A_arr, b_arr = as_system(A, b)
        x_exact_arr = np.linalg.solve(A_arr, b_arr)
    elif x_exact is not None:
        x_exact_arr = as_vector(x_exact, name="x_exact")
    else:
        x_exact_arr = None

    rows: List[ComparisonRow] = []
    for name, res in results.items():
        err = (
            float(np.linalg.norm(res.solution - x_exact_arr, ord=2))
            if x_exact_arr is not None
            else None
        )
        rows.append(
            ComparisonRow(
                method=name,
                converged=res.converged,
                iterations=res.iterations,
                execution_time=res.execution_time,
                final_residual=res.final_residual,
                reference_error=err,
                omega=res.omega,
            )
        )
    return rows


def format_comparison_table(rows: List[ComparisonRow]) -> str:
    """Format comparison rows as a fixed-width text table.

    Args:
        rows: ComparisonRow objects to display.

    Returns:
        Text with headings, timing, residuals, and reference errors.

    Examples:
        >>> "Residual" in format_comparison_table([])
        True
    """
    header = (
        f"{'Method':<22} | {'Converged':<9} | {'Iterations':<10} | "
        f"{'Time (s)':<11} | {'Residual':<12} | {'Error (L2)':<12}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in rows:
        err_str = f"{r.reference_error:.3e}" if r.reference_error is not None else "N/A"
        conv_str = "Yes" if r.converged else "No"
        label = f"{r.method} (w={r.omega})" if r.omega is not None else r.method
        lines.append(
            f"{label:<22} | {conv_str:<9} | {r.iterations:<10d} | "
            f"{r.execution_time:<11.6f} | {r.final_residual:<12.3e} | {err_str:<12}"
        )
    return "\n".join(lines)


def find_optimal_omega(
    A: np.ndarray,
    b: np.ndarray,
    omegas: Optional[Iterable[float]] = None,
    x0: Optional[np.ndarray] = None,
    tol: float = 1e-6,
    max_iter: int = 1000,
) -> tuple[float, List[tuple[float, int, bool]]]:
    """Select the SOR candidate that converges in the fewest iterations.

    Args:
        A: Finite square coefficient matrix.
        b: Right-hand-side vector.
        omegas: Optional iterable of relaxation factors in (0, 2).
        x0: Initial guess for each candidate.
        tol: Positive finite absolute residual tolerance.
        max_iter: Positive iteration limit per candidate.

    Returns:
        The best omega and a list of (omega, iterations, converged)
        for all candidates. Ties favor the first candidate in the grid.

    Raises:
        ValueError: If inputs are invalid, the grid is empty, or
            no candidate converges within the iteration limit.
        ZeroDivisionError: If the SOR solver rejects the diagonal.

    Examples:
        >>> find_optimal_omega([[2]], [4], omegas=[1.0])[0]
        1.0
    """
    A_arr, b_arr = as_system(A, b)
    omega_list = (
        list(np.round(np.linspace(0.1, 1.9, 19), 2))
        if omegas is None
        else [float(w) for w in omegas]
    )
    if not omega_list:
        raise ValueError("omegas must contain at least one candidate value")

    sweep_results: List[tuple[float, int, bool]] = []
    best_omega: Optional[float] = None
    best_iter = max_iter + 1

    for w in omega_list:
        res = sor(A_arr, b_arr, omega=w, x0=x0, tol=tol, max_iter=max_iter)
        sweep_results.append((w, res.iterations, res.converged))
        if res.converged and res.iterations < best_iter:
            best_iter = res.iterations
            best_omega = w

    if best_omega is None:
        raise ValueError("SOR did not converge for any candidate omega in the grid")

    return best_omega, sweep_results


def plot_comparison(
    results: Dict[str, SolverResult],
    save_path: Optional[str] = None,
    show: bool = True,
) -> None:
    """Plot residual histories and iteration counts.

    Args:
        results: Dictionary returned by compare_methods.
        save_path: Optional output filename for the plot.
        show: Display the figure when true. Otherwise close it after saving.

    Returns:
        None.

    Examples:
        >>> results = compare_methods([[2]], [4], methods=("jacobi",))
        >>> plot_comparison(results, show=False)
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for name, res in results.items():
        axes[0].semilogy(range(len(res.residual_history)), res.residual_history, label=name)
    axes[0].set_title("Residual Norm Convergence")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("||b - Ax||_2 (log)")
    axes[0].grid(True, which="both", linestyle="--", alpha=0.5)
    axes[0].legend()

    names = list(results.keys())
    iters = [results[m].iterations for m in names]
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B3"]
    axes[1].bar(names, iters, color=colors[: len(names)])
    axes[1].set_title("Iterations to Convergence")
    axes[1].set_ylabel("Iterations")
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    if show:
        plt.show()
    else:
        plt.close(fig)
