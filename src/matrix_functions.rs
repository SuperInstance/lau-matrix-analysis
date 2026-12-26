//! Matrix functions: exponential by scaling and squaring; logarithm, square root and
//! powers for diagonalisable matrices with real eigenvalues.

use crate::decompositions::{eigen, finite};
use crate::Mat;

/// Matrix exponential (scaling and squaring of a degree-18 Taylor sum). Works for
/// any square matrix; `None` if the input or result is not finite. Accuracy drops
/// for matrices of large norm that are far from normal.
pub fn matrix_exp(a: &Mat) -> Option<Mat> {
    let n = a.nrows();
    if n != a.ncols() || n == 0 || !finite(a) {
        return None;
    }
    let mut norm = (0..n)
        .map(|j| a.column(j).iter().map(|v| v.abs()).sum::<f64>())
        .fold(0.0, f64::max);
    let mut squarings = 0;
    while norm > 0.5 {
        if squarings == 60 {
            return None;
        }
        norm /= 2.0;
        squarings += 1;
    }
    let scaled = a / 2f64.powi(squarings);
    let mut term = Mat::identity(n, n);
    let mut sum = Mat::identity(n, n);
    for k in 1..=18 {
        term = &term * &scaled / k as f64;
        sum += &term;
    }
    for _ in 0..squarings {
        sum = &sum * &sum;
    }
    finite(&sum).then_some(sum)
}

/// The same as [`matrix_exp`]; kept for compatibility (it no longer uses a Padé step).
pub fn matrix_exp_pade(a: &Mat) -> Option<Mat> {
    matrix_exp(a)
}

/// V f(D) V⁻¹; `None` unless A is diagonalisable with real eigenvalues accepted by `f`.
fn apply(a: &Mat, f: impl Fn(f64, f64) -> Option<f64>) -> Option<Mat> {
    let eig = eigen(a)?;
    let scale = a.amax();
    let d: std::vec::Vec<f64> = eig
        .eigenvalues
        .iter()
        .map(|&v| f(v, scale))
        .collect::<Option<_>>()?;
    let inverse = eig.eigenvectors.clone().try_inverse()?;
    let out = &eig.eigenvectors * Mat::from_diagonal(&d.into()) * inverse;
    finite(&out).then_some(out)
}

fn matches(got: &Mat, want: &Mat) -> bool {
    (got - want).amax() <= 1e-7 * want.amax()
}

/// Real logarithm; `None` unless A is diagonalisable with positive eigenvalues.
pub fn matrix_log(a: &Mat) -> Option<Mat> {
    let log = apply(a, |v, scale| (v > 1e-13 * scale).then(|| v.ln()))?;
    matches(&matrix_exp(&log)?, a).then_some(log)
}

/// Principal square root; `None` unless A is diagonalisable with eigenvalues ≥ 0.
pub fn matrix_sqrt(a: &Mat) -> Option<Mat> {
    let root = apply(a, |v, scale| {
        (v >= -1e-10 * scale).then(|| v.max(0.0).sqrt())
    })?;
    matches(&(&root * &root), a).then_some(root)
}

/// Aᵗ. Integer powers are repeated multiplication (negative ones of the inverse);
/// other powers need a diagonalisable A with positive eigenvalues.
pub fn matrix_pow(a: &Mat, t: f64) -> Option<Mat> {
    let n = a.nrows();
    if n != a.ncols() || n == 0 || !finite(a) || !t.is_finite() {
        return None;
    }
    if t == t.trunc() && t.abs() <= 1e9 {
        let mut base = if t < 0.0 {
            a.clone().try_inverse()?
        } else {
            a.clone()
        };
        let mut left = t.abs() as u64;
        let mut out = Mat::identity(n, n);
        while left > 0 {
            if left % 2 == 1 {
                out = &out * &base;
            }
            left /= 2;
            if left > 0 {
                base = &base * &base;
            }
        }
        return finite(&out).then_some(out);
    }
    apply(a, |v, scale| (v > 1e-13 * scale).then(|| v.powf(t)))
}
