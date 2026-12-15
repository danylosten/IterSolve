# Iterative solvers and comparison

## 1. Iteration formulas

Consider the system $Ax=b$, where $A=D+L+U$, with diagonal part $D$, strictly lower triangular part $L$, and strictly upper triangular part $U$.

### Jacobi
Each component of the new iterate uses values from the previous iteration.
$$x_i^{(k+1)} = \frac{1}{a_{ii}} \left( b_i - \sum_{j \neq i} a_{ij} x_j^{(k)} \right)$$

### Gauss–Seidel
Each update uses the components of $x^{(k+1)}$ already computed in the current iteration.
$$x_i^{(k+1)} = \frac{1}{a_{ii}} \left( b_i - \sum_{j < i} a_{ij} x_j^{(k+1)} - \sum_{j > i} a_{ij} x_j^{(k)} \right)$$

### Successive over-relaxation (SOR)
SOR uses a relaxation factor $\omega \in (0, 2)$. At $\omega = 1$, it gives the Gauss–Seidel iteration.
$$x_i^{(k+1)} = (1 - \omega)x_i^{(k)} + \frac{\omega}{a_{ii}} \left( b_i - \sum_{j < i} a_{ij} x_j^{(k+1)} - \sum_{j > i} a_{ij} x_j^{(k)} \right)$$

### Conjugate gradient (CG)
For symmetric positive definite $A$, CG minimizes $\Phi(x) = \frac{1}{2}x^T A x - b^T x$ along $A$-conjugate directions $p^{(k)}$.
$$\alpha_k = \frac{(r^{(k)}, r^{(k)})}{(A p^{(k)}, p^{(k)})}, \quad x^{(k+1)} = x^{(k)} + \alpha_k p^{(k)}, \quad r^{(k+1)} = r^{(k)} - \alpha_k A p^{(k)}$$
$$\beta_k = \frac{(r^{(k+1)}, r^{(k+1)})}{(r^{(k)}, r^{(k)})}, \quad p^{(k+1)} = r^{(k+1)} + \beta_k p^{(k)}$$

---

## 2. Stopping criterion

The solver stops once the Euclidean residual norm satisfies
$$\|r^{(k)}\|_2 = \|b - A x^{(k)}\|_2 \le \text{tol}$$
or the iteration limit `max_iter` is reached. If the residual tolerance was not reached, the result reports `converged=False`.

---

## 3. Interpreting the comparison

1. **Jacobi and Gauss–Seidel.** Gauss–Seidel can use fewer iterations by using the latest values. Jacobi updates are independent within an iteration and can be parallelized.
2. **Relaxation in SOR.** A suitable relaxation factor can reduce the iteration count. The best value depends on the system.
3. **Conjugate gradient.** For symmetric positive definite systems, CG terminates in at most $n$ iterations in exact arithmetic. Floating-point behavior depends on the system and tolerance.

Run the comparison with `python -m examples.comparison_demo` from the repository root. To see the same methods on a system derived from real data, open the [Longley notebook](../examples/longley_control.ipynb).
