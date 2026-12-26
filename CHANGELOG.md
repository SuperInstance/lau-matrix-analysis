# Changelog

## 0.2.0

- `eigen` returned Schur vectors as eigenvectors for non-symmetric matrices, so `matrix_exp`, `matrix_log`, `matrix_sqrt` and `matrix_pow` were wrong. `eigen` now returns `None` for complex or defective matrices, and `matrix_exp` works for any square matrix.
- `svd` dropped zero singular values (a singular matrix had condition number 1). Replaced by one-sided Jacobi.
- `operator_norm` could miss the largest singular value; `lu` could skip small pivots; `qr` could return a non-orthonormal Q.
- Cholesky and the PD/PSD checks require symmetry.
- Eigenvalue condition numbers were paired wrongly for non-symmetric matrices.
- Clustering no longer puts two separate blocks in one cluster.
- Breaking: `rank`, `circulant_mul` and the sparse products return `Option`; `add_entry` returns `bool`. Added `real_eigenvalues`, `is_symmetric`, `MAX_DENSE`.
