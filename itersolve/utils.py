"""Validation shared by IterSolve modules."""

import numpy as np


def _real_array(value, name):
    array = np.asarray(value)
    if np.iscomplexobj(array):
        raise ValueError(f"{name} must contain real numbers")
    array = np.asarray(array, dtype=float)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite numbers")
    return array


def as_matrix(value, *, square=False):
    """Validate and convert a nonempty matrix to real floating point.

    Args:
        value: Array-like matrix with finite real entries.
        square: Require equal numbers of rows and columns when true.

    Returns:
        A two-dimensional NumPy array.

    Raises:
        ValueError: If the dimensions, entries, or shape are invalid.

    Examples:
        >>> as_matrix([[1, 2]]).shape
        (1, 2)
    """
    matrix = _real_array(value, "A")
    if matrix.ndim != 2 or 0 in matrix.shape:
        raise ValueError("A must be a nonempty two-dimensional matrix")
    if square and matrix.shape[0] != matrix.shape[1]:
        raise ValueError("A must be square")
    return matrix


def as_vector(value, name="b", *, size=None):
    """Validate and convert a nonempty vector to real floating point.

    Args:
        value: One-dimensional array-like input.
        name: Input name used in validation errors.
        size: Required vector length, if supplied.

    Returns:
        A one-dimensional NumPy array.

    Raises:
        ValueError: If entries, dimensions, or length are invalid.

    Examples:
        >>> as_vector([1, 2], size=2).tolist()
        [1.0, 2.0]
    """
    vector = _real_array(value, name)
    if vector.ndim != 1 or not len(vector):
        raise ValueError(f"{name} must be a nonempty one-dimensional vector")
    if size is not None and len(vector) != size:
        raise ValueError(f"{name} must have length {size}")
    return vector


def as_system(A, b):
    """Validate a dense real square system Ax = b.

    Args:
        A: Nonempty square matrix with finite real entries.
        b: Finite real vector with one entry per row of A.

    Returns:
        The validated floating-point arrays (A, b).

    Raises:
        ValueError: If either input is invalid or the dimensions differ.

    Examples:
        >>> matrix, rhs = as_system([[2]], [4])
        >>> matrix.shape, rhs.shape
        ((1, 1), (1,))
    """
    A = as_matrix(A, square=True)
    return A, as_vector(b, size=len(A))
