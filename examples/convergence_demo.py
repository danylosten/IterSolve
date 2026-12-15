"""Demo of convergence analysis and residual plot for one system."""

import matplotlib.pyplot as plt
import numpy as np

from itersolve.convergence import check_convergence, plot_residual_history
from itersolve.solvers import solve


def main() -> None:
    """Run convergence check and plot residual history using solve()."""
    a = np.array([[6.0, -1.0, 0.0], [-1.0, 6.0, -1.0], [0.0, -1.0, 6.0]])
    b = np.array([5.0, 4.0, 5.0])

    for method in ("jacobi", "gauss_seidel"):
        print(check_convergence(a, method=method))
    print(check_convergence(a, method="sor", omega=1.1))

    result = solve(a, b, method="jacobi")
    plot_residual_history(result)
    plt.show()


if __name__ == "__main__":
    main()
