"""Matrix norms, numerical conditioning, and sensitivity of Ax = b."""

from numbers import Integral, Real

import numpy as np

from .utils import as_matrix, as_system, as_vector


def matrix_norm(A, ord=2):
    """Compute a norm of a nonempty real matrix.

    Args:
        A: Finite two-dimensional array, possibly rectangular.
        ord: Norm order, one of 1, 2, np.inf, or "fro".

    Returns:
        The selected matrix norm as a float.

    Raises:
        ValueError: If A or ord is invalid.

    Examples:
        >>> matrix_norm([[3, 4]], ord="fro")
        5.0
    """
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
    """Compute a condition number of a square matrix.

    Args:
        A: Finite real square matrix.
        ord: Norm order, one of 1, 2, np.inf, or "fro".

    Returns:
        The condition number in the requested norm, or infinity
        when A is numerically rank deficient in float64.

    Raises:
        ValueError: If A or ord is invalid.

    Examples:
        >>> condition_number([[4, 0], [0, 2]])
        2.0
    """
    _check_norm(ord)
    A = as_matrix(A, square=True)
    kappa = _spectral_condition(A)
    if ord == 2 or np.isinf(kappa):
        return kappa
    return float(np.linalg.cond(A / np.max(np.abs(A)), p=ord))


def is_singular(A):
    """Detect numerical rank deficiency with the float64 SVD threshold.

    Args:
        A: Finite real square matrix.

    Returns:
        True if the smallest singular value is numerically zero.

    Raises:
        ValueError: If A is invalid.

    Examples:
        >>> is_singular([[1, 2], [2, 4]])
        True
    """
    return bool(np.isinf(_spectral_condition(as_matrix(A, square=True))))


def classify_conditioning(A):
    """Classify a square matrix by its spectral condition number.

    Args:
        A: Finite real square matrix.

    Returns:
        One of "well_conditioned", "moderately_conditioned",
        "ill_conditioned", or "numerically_singular". The finite
        classes change at condition numbers of 1e3 and 1e8.

    Raises:
        ValueError: If A is invalid.

    Examples:
        >>> classify_conditioning(np.eye(2))
        'well_conditioned'
    """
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
    """Add a random perturbation scaled in the spectral norm.

    Args:
        A: Finite real matrix.
        epsilon: Nonnegative relative perturbation size.
        seed: Seed accepted by NumPy's random generator.

    Returns:
        A new matrix. For nonzero A, the perturbation has spectral
        norm epsilon times the spectral norm of A, up to rounding.

    Raises:
        ValueError: If the inputs are invalid or the perturbation overflows.

    Examples:
        >>> np.array_equal(perturb_matrix([[1, 2]], epsilon=0), [[1, 2]])
        True
    """
    return _perturb(as_matrix(A), epsilon, _norm2, np.random.default_rng(seed))


def perturb_vector(b, epsilon=1e-6, *, seed=42):
    """Add a random perturbation scaled in the Euclidean norm.

    Args:
        b: Finite nonempty real vector.
        epsilon: Nonnegative relative perturbation size.
        seed: Seed accepted by NumPy's random generator.

    Returns:
        A new vector. For nonzero b, the perturbation has Euclidean
        norm epsilon times the norm of b, up to rounding.

    Raises:
        ValueError: If the inputs are invalid or the perturbation overflows.

    Examples:
        >>> bool(np.isclose(np.linalg.norm(perturb_vector([1, 0], 0.1) - [1, 0]), 0.1))
        True
    """
    return _perturb(as_vector(b), epsilon, _norm2, np.random.default_rng(seed))


def _relative_change(original, changed):
    scale = np.max(np.abs(original))
    if scale == 0:
        return float("nan")
    return float(_norm2((changed - original) / scale) / _norm2(original / scale))


def sensitivity_analysis(A, b, epsilon=1e-6, *, seed=42):
    """Measure the sensitivity of a linear system to small input changes.

    Args:
        A: Finite real square matrix of full numerical rank.
        b: Finite real vector with one entry per row of A.
        epsilon: Nonnegative relative perturbation size.
        seed: Seed accepted by NumPy's random generator.

    Returns:
        A dictionary containing the spectral condition number, measured
        relative input changes, the right-hand-side error bound, and
        absolute and relative solution errors for cases A, b, and A+b.
        Undefined relative quantities are reported as NaN.

    Raises:
        ValueError: If an input or perturbation is invalid.
        numpy.linalg.LinAlgError: If the original system is numerically singular.

    Examples:
        >>> report = sensitivity_analysis(np.eye(2), [1, 2])
        >>> sorted(report["cases"])
        ['A', 'A+b', 'b']
    """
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
    """Construct a Hilbert matrix with zero-based entry 1/(i + j + 1).

    Args:
        n: Positive integer matrix dimension.

    Returns:
        An n-by-n floating-point array.

    Raises:
        ValueError: If n is not a positive integer.

    Examples:
        >>> hilbert_matrix(2)[0].tolist()
        [1.0, 0.5]
    """
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
        raise ValueError("n must be a positive integer")
    indices = np.arange(n, dtype=float)
    return 1 / (indices[:, None] + indices + 1)


def plot_sensitivity(result, *, ax=None):
    """Plot the relative solution change for each perturbation case.

    Args:
        result: Dictionary returned by sensitivity_analysis.
        ax: Optional Matplotlib axes to draw on.

    Returns:
        The axes holding the bar chart.

    Examples:
        >>> report = sensitivity_analysis(np.eye(2), [1, 2])
        >>> axes = plot_sensitivity(report)
        >>> len(axes.patches)
        3
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots()
    cases = result["cases"]
    ax.bar(list(cases), [case["relative_error"] for case in cases.values()])
    ax.set(xlabel="Збурені дані", ylabel="Відносна зміна розв’язку")
    return ax
