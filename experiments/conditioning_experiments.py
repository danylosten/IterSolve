"""Write CSV tables and PNG plots for the conditioning experiments."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from itersolve.conditioning import classify_conditioning, condition_number
from itersolve.conditioning import hilbert_matrix, sensitivity_analysis

MATRIX_SIZES = (2, 3, 4, 5, 6, 8, 10, 12)
PERTURBATION_SIZES = (1e-9, 1e-6, 1e-3)
SEED = 42


def _save_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def _hilbert_study(output):
    rows = []
    for n in MATRIX_SIZES:
        A = hilbert_matrix(n)
        rows.append({
            "n": n, "kappa_2": condition_number(A), "classification": classify_conditioning(A),
        })
    _save_csv(output / "hilbert.csv", rows)

    finite = [row for row in rows if np.isfinite(row["kappa_2"])]
    fig, ax = plt.subplots(layout="constrained")
    ax.semilogy([row["n"] for row in finite], [row["kappa_2"] for row in finite], marker="o")
    ax.set(xlabel="Розмір матриці n", ylabel="Спектральне число обумовленості κ₂")
    ax.grid(alpha=0.25)
    fig.savefig(output / "hilbert.png", dpi=160)
    plt.close(fig)


def _sensitivity_study(output):
    matrices = {"I₅": np.eye(5), "H₅": hilbert_matrix(5)}
    rows = []
    for name, A in matrices.items():
        b = A @ np.ones(len(A))
        for epsilon in PERTURBATION_SIZES:
            result = sensitivity_analysis(A, b, epsilon, seed=SEED)
            for case, errors in result["cases"].items():
                rows.append({
                    "matrix": name, "epsilon": epsilon, "case": case,
                    "kappa_2": result["condition_number"],
                    "absolute_error": errors["absolute_error"],
                    "relative_error": errors["relative_error"],
                    "rhs_error_bound": result["rhs_error_bound"] if case == "b" else "",
                })
    _save_csv(output / "sensitivity.csv", rows)

    fig, axes = plt.subplots(1, 2, figsize=(8, 4), sharey=True, layout="constrained")
    for ax, name in zip(axes, matrices):
        for case in ("A", "b", "A+b"):
            series = [row for row in rows if row["matrix"] == name and row["case"] == case]
            ax.loglog(
                [row["epsilon"] for row in series], [row["relative_error"] for row in series],
                marker="o", label=case,
            )
        ax.set(title=name, xlabel="Відносна величина збурення ε")
        ax.grid(alpha=0.25)
        ax.legend(title="Збурені дані")
    axes[0].set_ylabel("Відносна зміна розв’язку")
    fig.savefig(output / "sensitivity.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Output directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    _hilbert_study(args.output)
    _sensitivity_study(args.output)


if __name__ == "__main__":
    main()
