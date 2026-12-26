//! Regression tests. Reference numbers come from scipy 1.x (`scipy.linalg.expm`,
//! `numpy.linalg.svd`); the random cases are checked by multiplying back.
use lau_matrix_analysis::*;

fn m(r: usize, c: usize, v: &[f64]) -> Mat {
    Mat::from_row_slice(r, c, v)
}

fn close(a: &Mat, b: &Mat, tol: f64) -> bool {
    a.shape() == b.shape() && (a - b).amax() <= tol * (1.0 + b.amax())
}

struct Rng(u64);
impl Rng {
    fn small(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((self.0 >> 33) % 7) as f64 - 3.0
    }
    fn mat(&mut self, r: usize, c: usize) -> Mat {
        Mat::from_fn(r, c, |_, _| self.small())
    }
}

#[test]
fn exp_of_non_symmetric_and_defective() {
    let got = matrix_exp(&m(2, 2, &[1.0, 1.0, 0.0, 2.0])).unwrap();
    let e = std::f64::consts::E;
    assert!(close(&got, &m(2, 2, &[e, e * e - e, 0.0, e * e]), 1e-12));
    let got = matrix_exp(&m(2, 2, &[1.0, 1.0, 0.0, 1.0])).unwrap();
    assert!(close(&got, &m(2, 2, &[e, e, 0.0, e]), 1e-12));
    let rot = matrix_exp(&m(2, 2, &[0.0, -1.0, 1.0, 0.0])).unwrap();
    let (s, c) = 1f64.sin_cos();
    assert!(close(&rot, &m(2, 2, &[c, -s, s, c]), 1e-12));
}

#[test]
fn eigen_pairs_satisfy_the_definition_or_none() {
    let mut r = Rng(1);
    let mut answered = 0;
    for n in 2..=5 {
        for _ in 0..200 {
            let a = r.mat(n, n);
            if let Some(e) = eigen(&a) {
                answered += 1;
                let av = &a * &e.eigenvectors;
                let vd = &e.eigenvectors * Mat::from_diagonal(&e.eigenvalues);
                assert!(close(&av, &vd, 1e-6), "{a}");
            }
        }
    }
    assert!(answered > 100, "{answered}");
    assert!(eigen(&m(2, 2, &[0.0, -1.0, 1.0, 0.0])).is_none());
}

#[test]
fn svd_keeps_zero_singular_values() {
    assert!(condition_number(&m(2, 2, &[1.0, 0.0, 0.0, 0.0])).is_infinite());
    let s = svd(&m(3, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])).unwrap();
    let mut got: Vec<f64> = s.sigma.iter().copied().collect();
    got.sort_by(|a, b| b.total_cmp(a));
    for (g, w) in got.iter().zip([16.84810335261421, 1.0683695145547103, 0.0]) {
        assert!((g - w).abs() < 1e-12, "{got:?}");
    }
    let mut r = Rng(2);
    for _ in 0..400 {
        let (rows, cols, k) = (
            1 + r.0 as usize % 5,
            1 + (r.0 >> 8) as usize % 5,
            1 + (r.0 >> 16) as usize % 3,
        );
        let a = r.mat(rows, k) * r.mat(k, cols);
        let s = svd(&a).unwrap();
        let n = rows.min(cols);
        assert_eq!(s.sigma.len(), n);
        assert!(close(
            &(&s.u * Mat::from_diagonal(&s.sigma) * s.v.transpose()),
            &a,
            1e-12
        ));
        assert!(
            close(&(s.u.transpose() * &s.u), &Mat::identity(n, n), 1e-12),
            "{a}"
        );
        assert!(
            close(&(s.v.transpose() * &s.v), &Mat::identity(n, n), 1e-12),
            "{a}"
        );
    }
}

#[test]
fn operator_norm_with_orthogonal_start() {
    // The top singular vector is orthogonal to (1,1).
    assert!((operator_norm(&m(2, 2, &[5.0, -5.0, -5.0, 5.0])) - 10.0).abs() < 1e-12);
}

#[test]
fn lu_and_qr_multiply_back() {
    let a = m(2, 2, &[1e-16, 1.0, 1e-17, 1.0]);
    let f = lu(&a).unwrap();
    assert!((&f.p * &a - &f.l * &f.u).amax() < 1e-30);
    let a = m(3, 2, &[1.0, 2.0, 1.0, 2.0, 1.0, 2.0]);
    let f = qr(&a).unwrap();
    assert!(close(
        &(f.q.transpose() * &f.q),
        &Mat::identity(2, 2),
        1e-12
    ));
    assert!(close(&(&f.q * &f.r), &a, 1e-12));
}

#[test]
fn not_symmetric_is_not_positive_definite() {
    let a = m(2, 2, &[1.0, 9.0, 0.0, 1.0]);
    assert!(!is_positive_definite(&a));
    assert!(!is_positive_semidefinite(&a, 1e-10));
    assert!(!is_positive_definite(&m(1, 1, &[f64::NAN])));
}

#[test]
fn eigenvalue_condition_numbers_of_triangular() {
    // For [[1,c],[0,2]] both are sqrt(1 + c^2).
    let got = eigenvalue_condition_numbers(&m(2, 2, &[1.0, 3.0, 0.0, 2.0]));
    for g in got {
        assert!((g - 10f64.sqrt()).abs() < 1e-9, "{g}");
    }
}

#[test]
fn clustering_two_blocks() {
    let f = m(4, 1, &[0.0, 0.01, 50.0, 50.01]);
    let res = analyze_agent_similarity(&build_similarity_matrix(&f, 1.0), 2, 1e-10).unwrap();
    let c = res.clusters;
    assert!(c[0] == c[1] && c[2] == c[3] && c[0] != c[2], "{c:?}");
}
