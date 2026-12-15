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
    """Convert a nonempty two-dimensional array to real floating point."""
    matrix = _real_array(value, "A")
    if matrix.ndim != 2 or 0 in matrix.shape:
        raise ValueError("A must be a nonempty two-dimensional matrix")
    if square and matrix.shape[0] != matrix.shape[1]:
        raise ValueError("A must be square")
    return matrix


def as_vector(value, name="b", *, size=None):
    """Convert a nonempty vector and optionally check its length."""
    vector = _real_array(value, name)
    if vector.ndim != 1 or not len(vector):
        raise ValueError(f"{name} must be a nonempty one-dimensional vector")
    if size is not None and len(vector) != size:
        raise ValueError(f"{name} must have length {size}")
    return vector


def as_system(A, b):
    """Validate the dimensions and values of a square system Ax = b."""
    A = as_matrix(A, square=True)
    return A, as_vector(b, size=len(A))
