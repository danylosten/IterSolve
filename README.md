# IterSolve

**Навчальна дисципліна** — Спеціальні мови програмування

**Тема РР** — Розробка Python-бібліотеки для дослідження збіжності ітераційних методів, аналізу обумовленості матриць та порівняльного розв’язання систем лінійних алгебраїчних рівнянь

**Виконавці**

- Стень Данило Володимирович
- Винарчук Вадим Сергійович
- Долинський Олександр Андрійович

---

IterSolve is an educational Python library for studying systems of linear equations $Ax=b$. It analyzes matrix conditioning, checks the convergence of stationary iterative methods, and compares iterative solvers.

- [Matrix conditioning](docs/conditioning.md) covers matrix norms, condition numbers, and the sensitivity of solutions to perturbations.
- [Convergence analysis](docs/convergence.md) covers iteration matrices, spectral radii, and residual plots.
- [Solvers and comparison](docs/solvers.md) covers the Jacobi, Gauss–Seidel, successive over-relaxation (SOR), and conjugate gradient methods.

## Installation

IterSolve requires Python 3.10 or later. Run these commands from the repository root on macOS or Linux to create a virtual environment and install the package with its test dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

In VS Code, open the Command Palette, run **Python: Select Interpreter**, and select `.venv/bin/python`.

## Full demo

The full demo uses a single system to measure conditioning and sensitivity, predict the convergence of stationary methods, and compare four solvers. The table reports iteration counts, run times, residual norms, and errors relative to the known solution. The demo also saves a residual plot as a PNG file.

```bash
python -m examples.full_demo
python -m pytest
```

The default plot path is `artifacts/full_demo.png`. Pass `--output` to save it elsewhere. To run the individual demos, use `python -m examples.conditioning_demo`, `python -m examples.convergence_demo`, or `python -m examples.comparison_demo`.

## Real-data control example

[Longley least squares](examples/longley_control.ipynb) uses historical US employment data to build a linear system, compare conditioning before and after regularization, and evaluate the four iterative methods. The dataset is included with the example. See [the project specification](SPEC.md) for the requirements and architecture.

## Repository structure

| Directory | Contents |
| --- | --- |
| `itersolve/` | Library modules and shared input validation |
| `tests/` | Automated tests |
| `examples/` | Package usage examples |
| `experiments/` | Scripts for reproducing tables and plots |
| `docs/` | Method descriptions and experiment results |

Open pull requests from your feature branch into `develop`. GitHub Actions runs the tests for pull requests and for pushes to `develop` and `main`.
