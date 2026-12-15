# Matrix conditioning

The `itersolve.conditioning` module measures how changes to a matrix or its right-hand side affect the solution of $Ax=b$. It accepts dense real arrays. System analysis requires a square matrix and a one-dimensional vector with one element per row.

## Public functions

| Function | Purpose |
| --- | --- |
| `matrix_norm(A, ord=2)` | Computes a matrix norm. Rectangular matrices are supported. |
| `condition_number(A, ord=2)` | Computes the condition number in the 1, spectral, infinity, or Frobenius norm. |
| `is_singular(A)` | Detects numerical rank deficiency using singular values. |
| `classify_conditioning(A)` | Classifies the spectrum as well, moderately, or poorly conditioned using thresholds $10^3$ and $10^8$. Rank deficiency has its own label. |
| `perturb_matrix(A, epsilon=1e-6, seed=42)` | Adds a random perturbation of the specified relative size in the spectral norm. |
| `perturb_vector(b, epsilon=1e-6, seed=42)` | Adds a random perturbation of the specified relative size in the Euclidean norm. |
| `sensitivity_analysis(A, b, epsilon=1e-6, seed=42)` | Reports input changes and solution errors for matrix-only, vector-only, and joint perturbations. |
| `hilbert_matrix(n)` | Constructs an $n\times n$ Hilbert matrix. |
| `plot_sensitivity(result, ax=None)` | Draws the measured relative solution changes and returns the axes. |

## Numerical method

The condition number is $\kappa(A)=\|A\|\|A^{-1}\|$. In the spectral norm it equals $\sigma_{\max}/\sigma_{\min}$. For a square matrix of dimension $n$, IterSolve treats $\sigma_{\min}/\sigma_{\max}\le n\varepsilon_{\mathrm{float64}}$ as numerical rank loss and reports an infinite condition number. [NumPy condition numbers](https://numpy.org/doc/stable/reference/generated/numpy.linalg.cond.html), [NumPy numerical rank](https://numpy.org/doc/stable/reference/generated/numpy.linalg.matrix_rank.html)

For fixed $A$ and nonzero $b$, the relative change due to perturbing the right-hand side satisfies

$$
\frac{\|\Delta x\|_2}{\|x\|_2}
\le \kappa_2(A)\frac{\|\Delta b\|_2}{\|b\|_2}.
$$

The module solves the original system and the three perturbed systems. The seed fixes the pseudorandom perturbation directions. An undefined relative change is reported as `nan`, while the absolute change is available when the perturbed system can be solved. A numerically singular original system raises `numpy.linalg.LinAlgError`.

## Run the example and experiments

From the repository root, install the project in a virtual environment and run

```bash
python -m pip install -e ".[dev]"
python -m pytest tests/test_conditioning.py
python -m examples.conditioning_demo
python -m experiments.conditioning_experiments --output /tmp/itersolve-conditioning
```

Pass `--save /tmp/conditioning-demo.png` to render the demo without a graphical window. The experiment writes `hilbert.csv`, `hilbert.png`, `sensitivity.csv`, and `sensitivity.png`. The logarithmic plot includes finite values, and the CSV includes all examined sizes.

## Experiment results

For Hilbert matrices, $\kappa_2$ grew from roughly $19.3$ at $n=2$ to $1.52\cdot10^{10}$ at $n=8$ and $1.60\cdot10^{13}$ at $n=10$. The matrix $H_{12}$ reached the numerical rank-loss threshold in float64.

The table shows relative solution changes for a perturbation of size $10^{-6}$ using `seed=42` and original solution $x=(1,1,1,1,1)^T$.

| Matrix | Only $A$ | Only $b$ | Both $A$ and $b$ |
| --- | ---: | ---: | ---: |
| Identity $I_5$ | $6.77\cdot10^{-7}$ | $1.00\cdot10^{-6}$ | $1.21\cdot10^{-6}$ |
| Hilbert $H_5$ | $1.55\cdot10^{-1}$ | $1.53\cdot10^{-2}$ | $1.68\cdot10^{-1}$ |

For $H_5$, the upper bound for the right-hand-side perturbation was about $0.477$, while the measured change was $0.0153$. The observed amplification depends on the perturbation direction.
