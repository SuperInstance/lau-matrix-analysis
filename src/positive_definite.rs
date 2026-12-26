//! Positive definite matrices: verification, nearest PSD, Cholesky.

use crate::Mat;
use crate::decompositions::{finite, is_symmetric};
use nalgebra::SymmetricEigen;

/// Check if a symmetric matrix is positive definite via Cholesky.
pub fn is_positive_definite(a: &Mat) -> bool {
    if a.nrows() != a.ncols() {
        return false;
    }
    crate::decompositions::cholesky(a).is_some()
}

/// Eigendecomposition of the symmetric part (A + Aᵀ)/2.
fn symmetric_part(a: &Mat) -> Option<SymmetricEigen<f64, nalgebra::Dyn>> {
    if a.nrows() != a.ncols() || a.nrows() == 0 || !finite(a) {
        return None;
    }
    ((a + a.transpose()) * 0.5).try_symmetric_eigen(f64::EPSILON, 10_000)
}

/// Whether A is symmetric with every eigenvalue at least `-tol`.
pub fn is_positive_semidefinite(a: &Mat, tol: f64) -> bool {
    is_symmetric(a)
        && symmetric_part(a).is_some_and(|e| e.eigenvalues.iter().all(|&v| v >= -tol))
}

/// The nearest positive semi-definite matrix in the Frobenius norm: clip the negative
/// eigenvalues of the symmetric part (Higham 1988).
pub fn nearest_psd(a: &Mat) -> Option<Mat> {
    let e = symmetric_part(a)?;
    let d = e.eigenvalues.map(|v| v.max(0.0));
    let x = &e.eigenvectors * Mat::from_diagonal(&d) * e.eigenvectors.transpose();
    Some((&x + x.transpose()) * 0.5)
}

/// Result of positive-definiteness verification.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PDVerifyResult {
    pub is_symmetric: bool,
    /// Smallest eigenvalue of the symmetric part.
    pub min_eigenvalue: f64,
    /// Largest eigenvalue of the symmetric part.
    pub max_eigenvalue: f64,
    pub is_pd: bool,
    pub is_psd: bool,
}

/// Verify positive definiteness and return the eigenvalue range.
pub fn pd_verify(a: &Mat) -> Option<PDVerifyResult> {
    let e = symmetric_part(a)?;
    let min = e.eigenvalues.min();
    let max = e.eigenvalues.max();
    let symmetric = is_symmetric(a);
    Some(PDVerifyResult {
        is_symmetric: symmetric,
        min_eigenvalue: min,
        max_eigenvalue: max,
        is_pd: is_positive_definite(a),
        is_psd: symmetric && min >= -1e-10 * a.amax(),
    })
}
