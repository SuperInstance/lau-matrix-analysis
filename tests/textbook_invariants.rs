use lau_matrix_analysis::*;
use nalgebra::DMatrix;

#[test]
fn norms_and_spectrum_of_known_matrix() {
    let a = DMatrix::from_row_slice(2, 2, &[2.0, 1.0, 1.0, 2.0]);
    assert!((operator_norm(&a) - 3.0).abs() < 1e-10);
    assert!((condition_number(&a) - 3.0).abs() < 1e-10);
    let eig = eigen(&a).unwrap();
    let residual =
        &a * &eig.eigenvectors - &eig.eigenvectors * DMatrix::from_diagonal(&eig.eigenvalues);
    assert!(residual.norm() < 1e-10);
}

#[test]
fn refusals_for_complex_and_defective() {
    let rot = DMatrix::from_row_slice(2, 2, &[0.0, -1.0, 1.0, 0.0]);
    assert!(eigen(&rot).is_none());
    let defective = DMatrix::from_row_slice(2, 2, &[1.0, 1.0, 0.0, 1.0]);
    assert!(eigen(&defective).is_none());
}

#[test]
fn exp_log_round_trip() {
    let a = DMatrix::from_row_slice(2, 2, &[2.0, 0.5, 0.5, 3.0]);
    let log = matrix_log(&a).unwrap();
    let back = matrix_exp(&log).unwrap();
    assert!((back - a).norm() < 1e-8);
}
