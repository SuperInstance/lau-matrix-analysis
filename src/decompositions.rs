//! Matrix decompositions: LU, QR, Cholesky, SVD, eigendecomposition.

use crate::{Mat, VecN};

/// LU decomposition result with PA = LU.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LUResult {
    /// Permutation matrix P such that PA = LU.
    pub p: Mat,
    /// Lower triangular matrix L with unit diagonal.
    pub l: Mat,
    /// Upper triangular matrix U.
    pub u: Mat,
}

/// LU decomposition with partial pivoting. Returns P, L, U such that PA = LU.
pub fn lu(a: &Mat) -> Option<LUResult> {
    let n = a.nrows();
    if n != a.ncols() || n == 0 || !finite(a) {
        return None;
    }

    let mut u = a.clone();
    let mut p = Mat::identity(n, n);
    let mut l = Mat::zeros(n, n);

    for k in 0..n {
        // Find pivot
        let mut max_val = u[(k, k)].abs();
        let mut max_row = k;
        for i in (k + 1)..n {
            let v = u[(i, k)].abs();
            if v > max_val {
                max_val = v;
                max_row = i;
            }
        }

        if max_val == 0.0 {
            l[(k, k)] = 1.0;
            continue;
        }

        // Swap rows in u and p
        if max_row != k {
            u.swap_rows(k, max_row);
            p.swap_rows(k, max_row);
            if k > 0 {
                for j in 0..k {
                    let tmp = l[(k, j)];
                    l[(k, j)] = l[(max_row, j)];
                    l[(max_row, j)] = tmp;
                }
            }
        }

        l[(k, k)] = 1.0;

        for i in (k + 1)..n {
            let factor = u[(i, k)] / u[(k, k)];
            l[(i, k)] = factor;
            for j in k..n {
                u[(i, j)] -= factor * u[(k, j)];
            }
        }
    }

    Some(LUResult { p, l, u })
}

/// QR decomposition result: A = QR.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct QRResult {
    /// Orthogonal matrix Q.
    pub q: Mat,
    /// Upper triangular matrix R.
    pub r: Mat,
}

/// QR decomposition via modified Gram-Schmidt.
pub fn qr(a: &Mat) -> Option<QRResult> {
    let m = a.nrows();
    let n = a.ncols();
    if m < n || !finite(a) {
        return None;
    }

    let mut q = Mat::zeros(m, n);
    let mut r = Mat::zeros(n, n);
    for j in 0..n {
        let mut v = a.column(j).clone_owned();
        for _ in 0..2 {
            for i in 0..j {
                let dot = q.column(i).dot(&v);
                r[(i, j)] += dot;
                v -= q.column(i) * dot;
            }
        }
        let norm = v.norm();
        if norm > 1e-13 * a.column(j).norm() {
            r[(j, j)] = norm;
            q.set_column(j, &(v / norm));
        } else {
            let fill = orthogonal_unit(&q, j);
            q.set_column(j, &fill);
        }
    }

    Some(QRResult { q, r })
}

pub(crate) fn finite(a: &Mat) -> bool {
    a.iter().all(|v| v.is_finite())
}

/// A unit vector orthogonal to the first `used` (orthonormal) columns of `q`.
fn orthogonal_unit(q: &Mat, used: usize) -> VecN {
    let m = q.nrows();
    let mut best = VecN::zeros(m);
    let mut best_norm = 0.0;
    for axis in 0..m {
        let mut v = VecN::zeros(m);
        v[axis] = 1.0;
        for _ in 0..2 {
            for i in 0..used {
                let dot = q.column(i).dot(&v);
                v -= q.column(i) * dot;
            }
        }
        let norm = v.norm();
        if norm > best_norm {
            best_norm = norm;
            best = v / norm;
        }
    }
    best
}

pub fn is_symmetric(a: &Mat) -> bool {
    a.nrows() == a.ncols() && (a - a.transpose()).amax() <= 1e-10 * a.amax()
}

/// Cholesky decomposition result: A = L * L^T.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CholeskyResult {
    /// Lower triangular matrix L such that A = L * L^T.
    pub l: Mat,
}

/// Cholesky decomposition. Returns None if matrix is not positive definite.
pub fn cholesky(a: &Mat) -> Option<CholeskyResult> {
    let n = a.nrows();
    if n == 0 || !finite(a) || !is_symmetric(a) {
        return None;
    }

    let mut l = Mat::zeros(n, n);

    for j in 0..n {
        let mut sum = 0.0;
        for k in 0..j {
            sum += l[(j, k)] * l[(j, k)];
        }
        let diag = a[(j, j)] - sum;
        if !(diag > 0.0 && diag.is_finite()) {
            return None;
        }
        l[(j, j)] = diag.sqrt();

        for i in (j + 1)..n {
            let mut sum2 = 0.0;
            for k in 0..j {
                sum2 += l[(i, k)] * l[(j, k)];
            }
            l[(i, j)] = (a[(i, j)] - sum2) / l[(j, j)];
        }
    }

    Some(CholeskyResult { l })
}

/// SVD result: A = U * Σ * V^T.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SVDResult {
    /// Left singular vectors.
    pub u: Mat,
    /// Singular values (diagonal).
    pub sigma: VecN,
    /// Right singular vectors.
    pub v: Mat,
}

/// Compute SVD via eigendecomposition of A^T A with deflation.
pub fn svd(a: &Mat) -> Option<SVDResult> {
    let m = a.nrows();
    let n = a.ncols();
    if m == 0 || n == 0 || !finite(a) {
        return None;
    }
    if m < n {
        let t = svd(&a.transpose())?;
        return Some(SVDResult {
            u: t.v,
            sigma: t.sigma,
            v: t.u,
        });
    }

    // One-sided Jacobi: rotate columns until they are pairwise orthogonal.
    let scale = a.amax();
    let mut w = if scale > 0.0 { a / scale } else { a.clone() };
    let mut v = Mat::identity(n, n);
    // Columns this small are rounding noise: zero singular values.
    let noise = f64::EPSILON * m as f64 * w.norm();
    let mut rotated = true;
    let mut sweeps = 0;
    while rotated {
        if sweeps == 80 {
            return None;
        }
        sweeps += 1;
        rotated = false;
        for p in 0..n {
            for q in p + 1..n {
                let alpha = w.column(p).norm_squared();
                let beta = w.column(q).norm_squared();
                let gamma = w.column(p).dot(&w.column(q));
                if alpha.sqrt() <= noise
                    || beta.sqrt() <= noise
                    || gamma.abs() <= f64::EPSILON * m as f64 * alpha.sqrt() * beta.sqrt()
                {
                    continue;
                }
                rotated = true;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = zeta.signum() / (zeta.abs() + 1f64.hypot(zeta));
                let c = 1.0 / 1f64.hypot(t);
                let s = c * t;
                for mat in [&mut w, &mut v] {
                    for i in 0..mat.nrows() {
                        let (x, y) = (mat[(i, p)], mat[(i, q)]);
                        mat[(i, p)] = c * x - s * y;
                        mat[(i, q)] = s * x + c * y;
                    }
                }
            }
        }
    }

    let norms: std::vec::Vec<f64> = (0..n).map(|j| w.column(j).norm()).collect();
    let mut order: std::vec::Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| norms[j].total_cmp(&norms[i]));
    let mut u = Mat::zeros(m, n);
    let mut sigma = VecN::zeros(n);
    let mut vs = Mat::zeros(n, n);
    for (k, &j) in order.iter().enumerate() {
        vs.set_column(k, &v.column(j));
        if norms[j] > noise {
            sigma[k] = norms[j] * scale;
            u.set_column(k, &(w.column(j) / norms[j]));
        } else {
            let fill = orthogonal_unit(&u, k);
            u.set_column(k, &fill);
        }
    }

    Some(SVDResult { u, sigma, v: vs })
}

/// The eigenvalues of a square matrix, or `None` if any has an imaginary part
/// (complex eigenvalues are not supported) or the iteration does not converge.
pub fn real_eigenvalues(a: &Mat) -> Option<VecN> {
    let n = a.nrows();
    if n != a.ncols() || n == 0 || !finite(a) {
        return None;
    }
    if *a == a.transpose() {
        let eig = a.clone().try_symmetric_eigen(f64::EPSILON, 10_000)?;
        return Some(eig.eigenvalues);
    }
    let scale = a.amax();
    let schur = nalgebra::linalg::Schur::try_new(a.clone(), f64::EPSILON, 10_000)?;
    let values = schur.complex_eigenvalues();
    if values
        .iter()
        .any(|z| z.im.is_nan() || z.im.abs() > 1e-7 * scale)
    {
        return None;
    }
    Some(VecN::from_fn(n, |i, _| values[i].re))
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct EigenResult {
    /// Eigenvalues.
    pub eigenvalues: VecN,
    /// Eigenvectors as columns.
    pub eigenvectors: Mat,
}

/// Eigendecomposition via QR algorithm (simple shiftless for symmetric matrices).
pub fn eigen(a: &Mat) -> Option<EigenResult> {
    let values = real_eigenvalues(a)?;
    let n = a.nrows();
    let scale = a.amax();
    if *a == a.transpose() {
        let eig = a.clone().try_symmetric_eigen(f64::EPSILON, 10_000)?;
        let residual =
            a * &eig.eigenvectors - &eig.eigenvectors * Mat::from_diagonal(&eig.eigenvalues);
        let orthogonal =
            (eig.eigenvectors.transpose() * &eig.eigenvectors - Mat::identity(n, n)).amax() <= 1e-8;
        return (residual.amax() <= 1e-8 * scale && orthogonal).then_some(EigenResult {
            eigenvalues: eig.eigenvalues,
            eigenvectors: eig.eigenvectors,
        });
    }

    // Eigenvectors are the null vectors of A - λI, one cluster of equal λ at a time.
    let mut sorted: std::vec::Vec<f64> = values.iter().copied().collect();
    sorted.sort_by(f64::total_cmp);
    let mut eigenvalues = VecN::zeros(n);
    let mut eigenvectors = Mat::zeros(n, n);
    let mut start = 0;
    while start < n {
        let mut end = start + 1;
        while end < n && sorted[end] - sorted[end - 1] <= 1e-6 * scale {
            end += 1;
        }
        let lambda = sorted[start..end].iter().sum::<f64>() / (end - start) as f64;
        let s = svd(&(a - Mat::identity(n, n) * lambda))?;
        for (k, col) in (start..end).enumerate() {
            eigenvalues[col] = lambda;
            eigenvectors.set_column(col, &s.v.column(n - 1 - k));
        }
        start = end;
    }
    // Refuse defective (or nearly defective) matrices and inaccurate pairs.
    let residual = a * &eigenvectors - &eigenvectors * Mat::from_diagonal(&eigenvalues);
    let independent = svd(&eigenvectors)?.sigma[n - 1] > 1e-8;
    (independent && residual.amax() <= 1e-7 * scale).then_some(EigenResult {
        eigenvalues,
        eigenvectors,
    })
}

/// Solve linear system Ax = b via LU decomposition.
pub fn solve(a: &Mat, b: &VecN) -> Option<VecN> {
    if b.len() != a.nrows() || !b.iter().all(|v| v.is_finite()) {
        return None;
    }
    let lu_res = lu(a)?;
    let tiny = a.nrows() as f64 * f64::EPSILON * a.amax();
    let pb = &lu_res.p * b;

    let n = a.nrows();
    // Forward substitution: Ly = Pb
    let mut y = VecN::zeros(n);
    for i in 0..n {
        let mut sum = pb[i];
        for j in 0..i {
            sum -= lu_res.l[(i, j)] * y[j];
        }
        y[i] = sum / lu_res.l[(i, i)];
    }

    // Back substitution: Ux = y
    let mut x = VecN::zeros(n);
    for i in (0..n).rev() {
        let mut sum = y[i];
        for j in (i + 1)..n {
            sum -= lu_res.u[(i, j)] * x[j];
        }
        if lu_res.u[(i, i)].abs() <= tiny {
            return None;
        }
        x[i] = sum / lu_res.u[(i, i)];
    }

    Some(x)
}
