# lau-matrix-analysis

Dense real matrix analysis on `nalgebra::DMatrix<f64>`: LU/QR/Cholesky/
SVD/eigendecomposition, norms and condition numbers, perturbation
bounds, positive-definite checks, Kronecker products, matrix functions,
structured matrices (Toeplitz/circulant/Vandermonde/Hankel), COO sparse
matrices, and agent-similarity analysis. The organising convention:
**when a decomposition does not exist or cannot be verified, the
function returns `None`** — defective matrices, complex eigenvalues,
non-finite input — rather than returning a plausible wrong answer.

```toml
[dependencies]
lau-matrix-analysis = "0.2.1"
```

(An earlier README gave a git dependency and told readers to add
`nalgebra`/`serde`/`num-traits` themselves. The crate is on crates.io
and its dependencies come with it; you need `nalgebra` in your own
manifest only to name `DMatrix` in your code, at a compatible 0.33.)

## Why it exists

What are this matrix's factors, spectrum, norms, and sensitivity — and
when is the honest answer "that does not exist here"? General linear
algebra already lives in `nalgebra`; this crate is the analysis layer
above it: verified decompositions, perturbation bounds, structured
constructors, and refusal semantics. The negative space: real `f64`
only (no complex matrices — a matrix with complex eigenvalues gets
`None` from `eigen`, by design), dense-first (sparse is COO with
conversion, no iterative solvers), no automatic differentiation, no
GPU. For the underlying linear algebra use `nalgebra` directly.

## Theory

Types: `Mat = DMatrix<f64>`, `VecN = DVector<f64>`, both re-exported.
All functions are pure; result structs carry the factors.

- **LU** with partial pivoting: $PA = LU$, `LUResult { p, l, u }`.
  **QR** by modified Gram–Schmidt: $A = QR$. **Cholesky**: $A = LL^T$
  for positive-definite $A$, `None` otherwise. **SVD** by one-sided
  Jacobi: $A = U\Sigma V^T$, singular values descending.
- **Eigen**: symmetric matrices via nalgebra's symmetric eigensolver
  with residual and orthogonality checks; non-symmetric via Schur
  decomposition for eigenvalues (complex part beyond $10^{-7}\|A\|$
  refuses) and null-space eigenvectors per eigenvalue cluster, refusing
  defective/nearly-defective matrices (eigenvector matrix's smallest
  singular value ≤ $10^{-8}$, or residual > $10^{-7}\|A\|$). A returned
  `EigenResult` has been *checked*: $\|AV - V\Lambda\|$ small. A
  `None` means "not diagonalisable over the reals, or not verifiably
  so" — not "eigenvalues do not exist".
- **Norms**: Frobenius $\|A\|_F = \sqrt{\sum a_{ij}^2}$; operator
  (spectral) norm $\sigma_{max}$; nuclear norm $\sum\sigma_i$; 1-norm
  (max column sum); ∞-norm (max row sum); condition number
  $\sigma_{max}/\sigma_{min}$, infinite for rank-deficient or empty
  matrices, NaN for non-finite input. `rank(a, tol)` counts singular
  values above `tol` — rank is a tolerance decision, and the tolerance
  is the caller's.
- **Perturbation**: eigenvalue condition numbers, Bauer–Fike bound
  ($\kappa(V)\|E\|$ style bound on eigenvalue displacement for
  diagonalisable $A$), Weyl bound ($\|E\|_2$ for symmetric
  perturbations), finite-difference eigenvalue sensitivity. Bounds are
  upper bounds, often pessimistic; they are not error estimates.
- **Positive definite**: Cholesky-based PD test, eigenvalue-based PSD
  test with tolerance, nearest PSD by eigenvalue clipping (the Frobenius-
  nearest PSD matrix to a symmetric input, by Higham's theorem — for
  non-symmetric input it operates on the symmetric part's spectrum as
  implemented; symmetrise first if that is what you mean).
- **Kronecker**: $A \otimes B$, transpose and mixed-product identity
  verifiers, Kronecker sum $A \oplus B = A\otimes I + I\otimes B$.
- **Matrix functions**: `matrix_exp` by scaling-and-squaring with a
  degree-18 Taylor sum, any square matrix, `None` on non-finite
  input/result; accuracy degrades for large-norm non-normal matrices.
  `matrix_exp_pade` is the same function kept for compatibility — it no
  longer uses a Padé step, despite the name. `matrix_log`,
  `matrix_sqrt`, non-integer `matrix_pow` go through the
  eigendecomposition ($Vf(D)V^{-1}$) and therefore require a
  diagonalisable matrix with eigenvalues in $f$'s domain, verified by
  round-trip (`exp(log A) ≈ A`, `sqrt(A)² ≈ A`) before returning.
  Integer powers are repeated multiplication (inverse for negative).
- **Structured**: Toeplitz/symmetric Toeplitz/circulant (with
  structured multiply)/Vandermonde (+ determinant
  $\prod_{i<j}(x_j-x_i)$)/Hankel constructors from first row/column.
- **Sparse COO**: entry list with duplicate entries summed on use,
  sparse×dense, sparse×vector, transpose, densify. No sparse solvers.
- **Agent analysis**: Gaussian-kernel similarity matrices, spectral
  clustering helpers, diversity metrics over similarity matrices.

## Worked example

$A = \begin{pmatrix}2&1\\1&2\end{pmatrix}$ has eigenvalues 3 and 1,
$\|A\|_F = \sqrt{10}$, operator norm 3, nuclear norm 4, condition
number 3.

```rust
use lau_matrix_analysis::*;
use nalgebra::DMatrix;

let a = DMatrix::from_row_slice(2, 2, &[2.0, 1.0, 1.0, 2.0]);
let eig = eigen(&a).unwrap();
let mut vals: Vec<f64> = eig.eigenvalues.iter().copied().collect();
vals.sort_by(f64::total_cmp);
assert!((vals[0] - 1.0).abs() < 1e-10 && (vals[1] - 3.0).abs() < 1e-10);
assert!((frobenius_norm(&a) - 10.0f64.sqrt()).abs() < 1e-12);
assert!((operator_norm(&a) - 3.0).abs() < 1e-10);
assert!((nuclear_norm(&a) - 4.0).abs() < 1e-10);
assert!((condition_number(&a) - 3.0).abs() < 1e-10);

let lu_res = lu(&a).unwrap();
assert!((&lu_res.p * &a - &lu_res.l * &lu_res.u).norm() < 1e-10);

// Rotation matrix: complex eigenvalues, refused rather than faked.
let rot = DMatrix::from_row_slice(2, 2, &[0.0, -1.0, 1.0, 0.0]);
assert!(eigen(&rot).is_none());
assert!(matrix_exp(&rot).is_some()); // exp exists for any square matrix
```

## API guide

Modules: `decompositions`, `norms`, `perturbation`,
`positive_definite`, `kronecker`, `matrix_functions`, `structured`,
`sparse`, `agent_analysis`; items re-exported at the root. Decomposition
and function calls return `Option<..>` (`None` = does not exist / not
verifiable / non-finite); norms return `f64` with NaN/infinity
conventions above; constructors return `Mat` directly. Costs are the
classical dense ones: LU/QR/Cholesky/eigen/SVD $O(n^3)$, norms via SVD
$O(n^3)$ except Frobenius/1/∞ at $O(n^2)$, Kronecker $O((mn)^2)$ memory
— the product is materialised, never implicit.

## Honest limitations

- Real matrices only; complex spectra are refused, not represented.
- Dense $O(n^3)$ throughout; no blocked/cache-oblivious kernels, no
  parallelism. nalgebra underneath is the performance ceiling.
- Eigenvector accuracy for clustered eigenvalues is limited by the
  cluster-and-null-space construction; the residual check bounds the
  damage by refusing.
- `matrix_exp` is Taylor-based scaling-and-squaring, not the Padé
  algorithm of Higham (2005); large-norm non-normal inputs lose
  accuracy before they return `None`.
- Sparse support is storage and multiplication only.

## Not this? Look next

- Need the linear algebra itself (solvers, geometry, quaternions)? Use
  `nalgebra` directly — this crate builds on it.
- Need probability distributions over matrix-valued data? Start from
  [lau-probability-theory](https://github.com/SuperInstance/lau-probability-theory)
  and bring your own covariance handling.
- Need signal transforms (FFT, filters)? Use
  [lau-signal-processing](https://github.com/SuperInstance/lau-signal-processing).

## Goes with

Recipe: build a similarity matrix (`build_similarity_matrix`) →
`eigen`/`svd` for spectral structure → `condition_number` before
trusting a solve → `solve` with the residual checked by the caller.
Companions:
[lau-signal-processing](https://github.com/SuperInstance/lau-signal-processing)
(covariance/spectral work on signals) and
[lau-chaos-theory](https://github.com/SuperInstance/lau-chaos-theory)
(Jacobian products are matrix products; its Lyapunov code does its own
QR). Handoff type: `Mat` (`DMatrix<f64>`) everywhere.

## Help improve / expand

- Padé-based `matrix_exp` behind the same signature, with the Taylor
  version kept for comparison; done when both agree to $10^{-12}$ on a
  test battery including a non-normal matrix.
- Complex eigenvalue support as a new `eigen_complex` returning
  `Complex<f64>` values; `eigen` keeps refusing.
- A returned decomposition whose residual exceeds the stated tolerance
  falsifies the verification claim — submit the matrix.

## References

- Golub, G. H. & Van Loan, C. F. (2013). *Matrix Computations*, 4th ed.
  Johns Hopkins University Press.
- Higham, N. J. (2008). *Functions of Matrices.* SIAM. (Exp/log/sqrt;
  nearest PSD.)
- Trefethen, L. N. & Bau, D. (1997). *Numerical Linear Algebra.* SIAM.

MIT. Dependencies: `nalgebra`, `serde`, `num-traits`.
