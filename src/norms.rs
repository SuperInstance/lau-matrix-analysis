//! Matrix norms: operator, Frobenius, nuclear, condition number.

use crate::decompositions::svd;
use crate::Mat;

/// Frobenius norm: sqrt(sum of all |a_ij|^2).
pub fn frobenius_norm(a: &Mat) -> f64 {
    a.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Operator norm (spectral norm = largest singular value).
pub fn operator_norm(a: &Mat) -> f64 {
    if a.is_empty() {
        return 0.0;
    }
    svd(a).map_or(f64::NAN, |s| s.sigma[0])
}

/// Nuclear norm (sum of singular values).
pub fn nuclear_norm(a: &Mat) -> f64 {
    if a.is_empty() {
        return 0.0;
    }
    svd(a).map_or(f64::NAN, |s| s.sigma.iter().sum())
}

/// 1-norm (max column absolute sum).
pub fn norm_1(a: &Mat) -> f64 {
    let mut max_sum = 0.0;
    for j in 0..a.ncols() {
        let col_sum: f64 = a.column(j).iter().map(|x| x.abs()).sum();
        if col_sum > max_sum {
            max_sum = col_sum;
        }
    }
    max_sum
}

/// Infinity-norm (max row absolute sum).
pub fn norm_inf(a: &Mat) -> f64 {
    let mut max_sum = 0.0;
    for i in 0..a.nrows() {
        let row_sum: f64 = a.row(i).iter().map(|x| x.abs()).sum();
        if row_sum > max_sum {
            max_sum = row_sum;
        }
    }
    max_sum
}

/// Spectral condition number σ_max / σ_min over the min(rows, cols) singular values:
/// infinite for a rank-deficient (or empty) matrix, NaN for non-finite input.
pub fn condition_number(a: &Mat) -> f64 {
    if a.is_empty() {
        return f64::INFINITY;
    }
    let Some(s) = svd(a) else {
        return f64::NAN;
    };
    let (max, min) = (s.sigma[0], s.sigma[s.sigma.len() - 1]);
    if min <= a.nrows().max(a.ncols()) as f64 * f64::EPSILON * max {
        f64::INFINITY
    } else {
        max / min
    }
}

/// Trace of a square matrix.
pub fn trace(a: &Mat) -> f64 {
    (0..a.nrows().min(a.ncols())).map(|i| a[(i, i)]).sum()
}

/// Number of singular values above `tol`; `None` for non-finite input or tolerance.
pub fn rank(a: &Mat, tol: f64) -> Option<usize> {
    if a.is_empty() {
        return Some(0);
    }
    if tol.is_nan() {
        return None;
    }
    Some(svd(a)?.sigma.iter().filter(|&&v| v > tol).count())
}
