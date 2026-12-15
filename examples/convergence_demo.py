"""Demo of convergence analysis and residual plot for one system."""

import matplotlib.pyplot as plt
import numpy as np

from itersolve.convergence import check_convergence, plot_residual_history
from itersolve.results import SolveResult


def _run_jacobi(a: np.ndarray, b: np.ndarray, steps: int = 20) -> SolveResult:
    """Run Jacobi iterations and record residual norms."""
    x = np.zeros_like(b, dtype=float)
    diag = np.diag(a)
    off_diag = a - np.diag(diag)
    history = [float(np.linalg.norm(b - a @ x))]

    for _ in range(steps):
        x = (b - off_diag @ x) / diag
        history.append(float(np.linalg.norm(b - a @ x)))

    return SolveResult(x=x, iterations=steps, converged=True, residual_history=history)


def main() -> None:
    """Run convergence check and plot residual history."""
    a = np.array([[6.0, -1.0, 0.0], [-1.0, 6.0, -1.0], [0.0, -1.0, 6.0]])
    b = np.array([5.0, 4.0, 5.0])

    for method in ("jacobi", "gauss_seidel"):
        print(check_convergence(a, method=method))
    print(check_convergence(a, method="sor", omega=1.1))

    result = _run_jacobi(a, b)
    plot_residual_history(result)
    plt.show()


if __name__ == "__main__":
    main()
