"""Run all three IterSolve modules on a single system and save a residual plot."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from itersolve.comparison import (
    build_comparison_table,
    compare_methods,
    find_optimal_omega,
    format_comparison_table,
)
from itersolve.conditioning import sensitivity_analysis
from itersolve.convergence import check_convergence, plot_residual_history


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/full_demo.png"),
        help="Where to save the residual plot",
    )
    args = parser.parse_args()
    matplotlib.use("Agg")

    A = np.array([[6.0, -1.0, 0.0], [-1.0, 6.0, -1.0], [0.0, -1.0, 6.0]])
    exact = np.array([1.0, 2.0, 3.0])
    b = A @ exact
    tol = 1e-8

    sensitivity = sensitivity_analysis(A, b)
    print(f"Спектральне число обумовленості κ₂(A) = {sensitivity['condition_number']:.6f}")
    for case, change in sensitivity["cases"].items():
        print(f"Збурення {case:>3}  відносна зміна розв’язку {change['relative_error']:.3e}")

    omega, _ = find_optimal_omega(A, b, tol=tol)
    print(f"\nНайкраще omega для SOR на заданій сітці = {omega:.2f}")
    for method, options in (
        ("jacobi", {}), ("gauss_seidel", {}), ("sor", {"omega": omega}),
    ):
        report = check_convergence(A, method, **options)
        verdict = "так" if report.is_convergent else "ні"
        print(f"{method:<12}  ρ = {report.spectral_radius:.6f}  збіжність = {verdict}")

    results = compare_methods(A, b, tol=tol, omega=omega)
    rows = build_comparison_table(results, x_exact=exact)
    print()
    print(format_comparison_table(rows))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    ax = plot_residual_history(results["jacobi"])
    ax.set(title="Нев’язка методу Якобі", xlabel="Ітерація", ylabel="Норма нев’язки")
    ax.figure.savefig(args.output, dpi=160, bbox_inches="tight")
    print(f"\nГрафік збережено у {args.output}")


if __name__ == "__main__":
    main()
