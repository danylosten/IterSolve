import numpy as np
import pytest

from itersolve.conditioning import (
    classify_conditioning,
    condition_number,
    hilbert_matrix,
    is_singular,
    matrix_norm,
    perturb_matrix,
    perturb_vector,
    plot_sensitivity,
    sensitivity_analysis,
)


@pytest.mark.parametrize("order", [1, 2, np.inf, "fro"])
def test_norm_and_condition_number(order):
    A = np.array([[3, 1], [0, 2]])
    assert matrix_norm(A, order) == pytest.approx(np.linalg.norm(A, order))
    assert condition_number(A, order) == pytest.approx(np.linalg.cond(A, order))


@pytest.mark.parametrize("factor", [1e-200, 1e200])
def test_condition_number_is_scale_invariant(factor):
    A = factor * np.diag([1., 0.25])
    assert condition_number(A) == pytest.approx(4)
    assert not is_singular(A)


@pytest.mark.parametrize(("A", "label"), [
    (np.eye(2), "well_conditioned"),
    (np.diag([1, 1e-4]), "moderately_conditioned"),
    (np.diag([1, 1e-9]), "ill_conditioned"),
    (np.diag([1, 1e-18]), "numerically_singular"),
    ([[1, 2], [2, 4]], "numerically_singular"),
])
def test_classification_and_rank(A, label):
    assert classify_conditioning(A) == label
    assert is_singular(A) == (label == "numerically_singular")
    assert np.isinf(condition_number(A)) == is_singular(A)


def test_hilbert_formula_and_growth():
    np.testing.assert_allclose(hilbert_matrix(3), [
        [1, 1 / 2, 1 / 3], [1 / 2, 1 / 3, 1 / 4], [1 / 3, 1 / 4, 1 / 5],
    ])
    assert condition_number(hilbert_matrix(6)) > condition_number(hilbert_matrix(3))


@pytest.mark.parametrize("n", [0, -1, 2.5, True])
def test_invalid_hilbert_size(n):
    with pytest.raises(ValueError):
        hilbert_matrix(n)


def test_relative_perturbations_and_repeatability():
    A = hilbert_matrix(4)
    b = A @ np.ones(4)
    epsilon = 1e-6
    A_changed = perturb_matrix(A, epsilon, seed=23)
    b_changed = perturb_vector(b, epsilon, seed=23)
    assert np.linalg.norm(A_changed - A, 2) == pytest.approx(epsilon * np.linalg.norm(A, 2))
    assert np.linalg.norm(b_changed - b) == pytest.approx(epsilon * np.linalg.norm(b))
    np.testing.assert_array_equal(A_changed, perturb_matrix(A, epsilon, seed=23))
    np.testing.assert_array_equal(b_changed, perturb_vector(b, epsilon, seed=23))
    np.testing.assert_array_equal(A, hilbert_matrix(4))


def test_sensitivity_and_rhs_bound():
    A = hilbert_matrix(4)
    b = A @ np.ones(4)
    result = sensitivity_analysis(A, b)
    assert result == sensitivity_analysis(A, b)
    assert set(result["cases"]) == {"A", "b", "A+b"}
    assert result["relative_matrix_perturbation"] == pytest.approx(1e-6)
    assert result["relative_vector_perturbation"] == pytest.approx(1e-6)
    assert 0 < result["cases"]["b"]["relative_error"] <= result["rhs_error_bound"]


def test_zero_perturbation_and_zero_rhs():
    unchanged = sensitivity_analysis(np.eye(2), [1, 2], epsilon=0)
    assert all(case["relative_error"] == 0 for case in unchanged["cases"].values())
    zero = sensitivity_analysis(np.eye(2), [0, 0])
    assert all(case["absolute_error"] == 0 for case in zero["cases"].values())
    assert np.isnan(zero["rhs_error_bound"])
    assert np.isnan(zero["cases"]["b"]["relative_error"])


@pytest.mark.parametrize("A", [[], [[1, 2]], [[np.inf]], [[1j]]])
def test_invalid_condition_number_input(A):
    with pytest.raises(ValueError):
        condition_number(A)


def test_invalid_rhs_and_singular_system():
    with pytest.raises(ValueError, match="length"):
        sensitivity_analysis(np.eye(2), [1])
    with pytest.raises(np.linalg.LinAlgError, match="singular"):
        sensitivity_analysis([[1, 2], [2, 4]], [1, 2])


@pytest.mark.parametrize("epsilon", [-1, np.inf, np.nan])
def test_bad_perturbation_size(epsilon):
    with pytest.raises(ValueError, match="epsilon"):
        perturb_vector([1, 2], epsilon)


def test_plot_sensitivity():
    import matplotlib.pyplot as plt

    result = sensitivity_analysis(np.eye(2), [1, 2])
    ax = plot_sensitivity(result)
    assert [bar.get_height() for bar in ax.patches] == pytest.approx([
        case["relative_error"] for case in result["cases"].values()
    ])
    plt.close(ax.figure)
