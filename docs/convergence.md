# Convergence Analysis

## Iteration Matrices

For $A = D - L - U$ with non-zero diagonal $D$, strictly lower $-L$, and strictly upper $-U$:

- **Jacobi:** $T_J = D^{-1}(L + U)$
- **Gauss–Seidel:** $T_{GS} = (D - L)^{-1}U$
- **SOR:** $T_{\omega} = (D - \omega L)^{-1}((1 - \omega)D + \omega U)$, $0 < \omega < 2$

## Convergence Conditions

- **Spectral radius:** $\rho(T) = \max_i |\lambda_i(T)| < 1$.
- **Diagonal dominance:** $|a_{ii}| > \sum_{j \neq i} |a_{ij}|$ for all $i$.
- **Positive definiteness:** eigenvalues of $\frac{1}{2}(A + A^T)$ are positive.

## Experiment Conclusions

- Matrices with diagonal dominance have $\rho(T) < 1$ and converge; matrices without it can have $\rho(T) \ge 1$ and diverge.
- Different initial guesses change the number of iterations for convergent systems, but do not make a divergent method converge.
