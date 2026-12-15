"""Shared result containers for iterative solvers."""

from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np


@dataclass
class SolverResult:
    """Store the outcome and diagnostics of an iterative solve.

    Attributes:
        method: Solver name.
        solution: Final iterate.
        iterations: Number of completed iterations.
        converged: Whether the solver reached the residual tolerance.
        final_residual: Norm of the final residual.
        residual_history: Residual norms starting with the initial guess.
        execution_time: Solver time in seconds.
        omega: Relaxation factor for SOR, or None.

    Examples:
        >>> result = SolverResult("jacobi", np.array([2.0]), 1, True, 0.0)
        >>> result.solution.tolist()
        [2.0]
    """

    method: str
    solution: np.ndarray
    iterations: int
    converged: bool
    final_residual: float
    residual_history: List[float] = field(default_factory=list)
    execution_time: float = 0.0
    omega: Optional[float] = None
