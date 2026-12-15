"""Experiments on diagonal dominance and initial guesses."""

import numpy as np

from itersolve.convergence import check_convergence
from itersolve.solvers import solve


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
            res = solve(mat, b, method="jacobi", x0=x0)
            print(
                f"  guess={g_name}: converged={res.converged}, "
                f"iterations={res.iterations}, history_len={len(res.residual_history)}"
            )


if __name__ == "__main__":
    main()
