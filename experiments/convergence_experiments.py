"""Experiments on diagonal dominance and initial guesses."""

import numpy as np

from itersolve.convergence import check_convergence


def _jacobi_steps(a: np.ndarray, b: np.ndarray, x0: np.ndarray, tol: float = 1e-6, max_iter: int = 100) -> int:
    """Count Jacobi iterations until residual reaches tol."""
    x = x0.astype(float).copy()
    diag = np.diag(a)
    off_diag = a - np.diag(diag)

    for step in range(1, max_iter + 1):
        x = (b - off_diag @ x) / diag
        if not np.isfinite(x).all() or np.linalg.norm(b - a @ x) > 1e10:
            return -1
        if np.linalg.norm(b - a @ x) <= tol:
            return step
    return max_iter


def main() -> None:
    """Compare diagonally dominant and non-dominant matrices with different initial guesses."""
    a_dom = np.array([[6.0, -1.0, 0.0], [-1.0, 6.0, -1.0], [0.0, -1.0, 6.0]])
    a_nondom = np.array([[1.0, 3.0, 2.0], [2.0, 1.0, 3.0], [3.0, 2.0, 1.0]])
    b = np.array([1.0, 2.0, 3.0])

    guesses = {
        "zeros": np.zeros(3),
        "ones": np.ones(3),
        "large": np.full(3, 10.0),
    }

    for name, mat in [("dominant", a_dom), ("non_dominant", a_nondom)]:
        rep = check_convergence(mat, method="jacobi")
        print(name, rep)
        for g_name, x0 in guesses.items():
            steps = _jacobi_steps(mat, b, x0)
            print(f"  guess={g_name}: steps={steps}")


if __name__ == "__main__":
    main()
