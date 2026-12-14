"""Matrix norms, numerical conditioning, and sensitivity of Ax = b."""

from numbers import Integral, Real

import numpy as np

from .utils import as_matrix, as_system, as_vector


def matrix_norm(A, ord=2):
    """Return the 1, spectral, infinity, or Frobenius norm of a real matrix."""
    _check_norm(ord)
    return float(np.linalg.norm(as_matrix(A), ord=ord))


def _check_norm(ord):
    if ord not in (1, 2, np.inf, "fro"):
        raise ValueError("ord must be 1, 2, np.inf, or 'fro'")


def _spectral_condition(A):
    scale = np.max(np.abs(A))
    if scale == 0:
        return float("inf")
    singular_values = np.linalg.svd(A / scale, compute_uv=False)
    ratio = singular_values[-1] / singular_values[0]
    if ratio <= len(A) * np.finfo(A.dtype).eps:
        return float("inf")
    return float(1 / ratio)


def condition_number(A, ord=2):
    """Return the selected condition number, or infinity at numerical rank loss."""
    _check_norm(ord)
    A = as_matrix(A, square=True)
    kappa = _spectral_condition(A)
    if ord == 2 or np.isinf(kappa):
        return kappa
    return float(np.linalg.cond(A / np.max(np.abs(A)), p=ord))


def is_singular(A):
    """Test numerical rank loss at the float64 SVD threshold."""
    return bool(np.isinf(_spectral_condition(as_matrix(A, square=True))))


def classify_conditioning(A):
    """Label spectral conditioning using thresholds 1e3 and 1e8."""
    kappa = condition_number(A)
    if np.isinf(kappa):
        return "numerically_singular"
    if kappa < 1e3:
        return "well_conditioned"
    if kappa < 1e8:
        return "moderately_conditioned"
    return "ill_conditioned"


def _perturb(value, epsilon, norm, rng):
    if not isinstance(epsilon, Real) or not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be finite and nonnegative")
    scale = np.max(np.abs(value))
    if epsilon == 0 or scale == 0:
        return value.copy()
    direction = rng.standard_normal(value.shape)
    unit_direction = direction / norm(direction)
    with np.errstate(over="ignore", invalid="ignore"):
        result = (value / scale + epsilon * norm(value / scale) * unit_direction) * scale
    if not np.isfinite(result).all():
        raise ValueError("Perturbation exceeds the floating-point range")
    return result


def _norm2(value):
    return np.linalg.norm(value, ord=2)


def perturb_matrix(A, epsilon=1e-6, *, seed=42):
    """Return A plus a random perturbation of relative spectral norm epsilon."""
    return _perturb(as_matrix(A), epsilon, _norm2, np.random.default_rng(seed))


def perturb_vector(b, epsilon=1e-6, *, seed=42):
    """Return b plus a random perturbation of relative Euclidean norm epsilon."""
    return _perturb(as_vector(b), epsilon, _norm2, np.random.default_rng(seed))


def _relative_change(original, changed):
    scale = np.max(np.abs(original))
    if scale == 0:
        return float("nan")
    return float(_norm2((changed - original) / scale) / _norm2(original / scale))


def sensitivity_analysis(A, b, epsilon=1e-6, *, seed=42):
    """Measure changes when perturbing A, b, or both, starting from a full-rank system."""
    A, b = as_system(A, b)
    kappa = condition_number(A)
    if np.isinf(kappa):
        raise np.linalg.LinAlgError("A is numerically singular")
    x = np.linalg.solve(A, b)
    rng = np.random.default_rng(seed)
    A_changed = _perturb(A, epsilon, _norm2, rng)
    b_changed = _perturb(b, epsilon, _norm2, rng)
    relative_A = _relative_change(A, A_changed)
    relative_b = _relative_change(b, b_changed)
    cases = {}
    for name, lhs, rhs in (("A", A_changed, b), ("b", A, b_changed), ("A+b", A_changed, b_changed)):
        try:
            changed = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            cases[name] = {"absolute_error": float("nan"), "relative_error": float("nan")}
        else:
            cases[name] = {
                "absolute_error": float(np.hypot.reduce(changed - x)),
                "relative_error": _relative_change(x, changed),
            }
    return {
        "condition_number": kappa,
        "relative_matrix_perturbation": relative_A,
        "relative_vector_perturbation": relative_b,
        "rhs_error_bound": kappa * relative_b,
        "cases": cases,
    }


def hilbert_matrix(n):
    """Return the n by n Hilbert matrix with entries 1/(i + j + 1), indexed from zero."""
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
        raise ValueError("n must be a positive integer")
    indices = np.arange(n, dtype=float)
    return 1 / (indices[:, None] + indices + 1)


def plot_sensitivity(result, *, ax=None):
    """Plot the measured relative solution changes and return the axes."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots()
    cases = result["cases"]
    ax.bar(list(cases), [case["relative_error"] for case in cases.values()])
    ax.set(xlabel="Збурені дані", ylabel="Відносна зміна розв’язку")
    return ax
