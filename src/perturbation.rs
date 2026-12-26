//! Perturbation theory: eigenvalue sensitivity, condition number of eigenproblem.

use crate::Mat;
use crate::decompositions::{eigen, real_eigenvalues};
use crate::norms::operator_norm;

/// Eigenvalue condition number: for each eigenvalue λ_i, compute the condition number
/// κ_i = 1 / |y_i^H x_i| where x_i, y_i are right and left eigenvectors.
pub fn eigenvalue_condition_numbers(a: &Mat) -> std::vec::Vec<f64> {
    // With unit right eigenvectors V, the condition number of λᵢ is the norm of
    // row i of V⁻¹ (the matching left eigenvector).
    let inverse = eigen(a).and_then(|e| e.eigenvectors.try_inverse());
    match inverse {
        Some(w) => (0..w.nrows()).map(|i| w.row(i).norm()).collect(),
        None => std::vec![f64::NAN; a.nrows()],
    }
}

/// Bauer-Fike theorem bound.
pub fn bauer_fike_bound(a: &Mat, e: &Mat) -> Option<f64> {
    let eig = eigen(a)?;
    let ev_clone = eig.eigenvectors.clone();
    let v_inv = ev_clone.try_inverse()?;
    let cond_v = operator_norm(&eig.eigenvectors) * operator_norm(&v_inv);
    let e_norm = operator_norm(e);
    Some(cond_v * e_norm)
}

/// Weyl's inequality bound for symmetric matrices.
pub fn weyl_bound(e: &Mat) -> f64 {
    operator_norm(e)
}

/// Eigenvalue sensitivity: approximate derivative dλ/dA_{ij} via perturbation.
pub fn eigenvalue_sensitivity(a: &Mat, eigenvalue_idx: usize, eps: f64) -> Option<Mat> {
    let n = a.nrows();
    if !(eps.is_finite() && eps != 0.0) {
        return None;
    }
    let original = real_eigenvalues(a)?;
    if eigenvalue_idx >= original.len() {
        return None;
    }
    let lambda_0 = original[eigenvalue_idx];

    let mut sensitivity = Mat::zeros(n, n);

    for i in 0..n {
        for j in 0..n {
            let mut a_pert = a.clone();
            a_pert[(i, j)] += eps;
            let perturbed = real_eigenvalues(&a_pert)?;
            let mut min_dist = f64::INFINITY;
            for k in 0..perturbed.len() {
                let dist = (perturbed[k] - lambda_0).abs();
                if dist < min_dist {
                    min_dist = dist;
                }
            }
            sensitivity[(i, j)] = min_dist / eps.abs();
        }
    }

    Some(sensitivity)
}
