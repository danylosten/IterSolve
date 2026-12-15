"""Shared result containers for iterative solvers."""

from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np


@dataclass
class SolverResult:
    """Result returned by an iterative linear system solver."""

    method: str
    solution: np.ndarray
    iterations: int
    converged: bool
    final_residual: float
    residual_history: List[float] = field(default_factory=list)
    execution_time: float = 0.0
    omega: Optional[float] = None