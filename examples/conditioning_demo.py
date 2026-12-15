"""Run from the repository root with python -m examples.conditioning_demo."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from itersolve.conditioning import hilbert_matrix, plot_sensitivity, sensitivity_analysis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", type=Path, help="Save a PNG instead of showing the plot")
    args = parser.parse_args()
    A = hilbert_matrix(5)
    b = A @ np.ones(5)
    result = sensitivity_analysis(A, b, epsilon=1e-6)
    print(f"κ₂(A) = {result['condition_number']:.3e}")
    for name, case in result["cases"].items():
        print(f"{name:>3}  відносна зміна x = {case['relative_error']:.3e}")
    print(f"Верхня межа для збурення b = {result['rhs_error_bound']:.3e}")
    ax = plot_sensitivity(result)
    if args.save is None:
        plt.show()
    else:
        ax.figure.savefig(args.save, dpi=160, bbox_inches="tight")
    plt.close(ax.figure)


if __name__ == "__main__":
    main()
