//! Sparse matrix basics: COO format, sparse-dense multiplication.

use crate::Mat;
use crate::VecN;

/// A sparse matrix in COOrdinate format.
/// Largest dense result, in entries, that sparse operations will allocate.
pub const MAX_DENSE: usize = 100_000_000;

fn fits(rows: usize, cols: usize) -> bool {
    rows.checked_mul(cols).is_some_and(|n| n <= MAX_DENSE)
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SparseCOO {
    pub nrows: usize,
    pub ncols: usize,
    pub rows: std::vec::Vec<usize>,
    pub cols: std::vec::Vec<usize>,
    pub vals: std::vec::Vec<f64>,
}

impl SparseCOO {
    /// Create a new empty sparse matrix.
    pub fn new(nrows: usize, ncols: usize) -> Self {
        SparseCOO {
            nrows,
            ncols,
            rows: std::vec::Vec::new(),
            cols: std::vec::Vec::new(),
            vals: std::vec::Vec::new(),
        }
    }

    /// Add an entry.
    pub fn add_entry(&mut self, i: usize, j: usize, v: f64) -> bool {
        if i >= self.nrows || j >= self.ncols {
            return false;
        }
        self.rows.push(i);
        self.cols.push(j);
        self.vals.push(v);
        true
    }

    /// The fields are public and can be deserialised, so check them before use.
    fn valid(&self) -> bool {
        self.rows.len() == self.vals.len()
            && self.cols.len() == self.vals.len()
            && self.rows.iter().all(|&i| i < self.nrows)
            && self.cols.iter().all(|&j| j < self.ncols)
    }

    /// Number of stored entries.
    pub fn nnz(&self) -> usize {
        self.vals.len()
    }

    /// Multiply sparse matrix by dense matrix: self * dense.
    pub fn mul_dense(&self, b: &Mat) -> Option<Mat> {
        let p = b.ncols();
        if b.nrows() != self.ncols || !self.valid() || !fits(self.nrows, p) {
            return None;
        }

        let mut result = Mat::zeros(self.nrows, p);
        for idx in 0..self.vals.len() {
            let i = self.rows[idx];
            let j = self.cols[idx];
            let v = self.vals[idx];
            for col in 0..p {
                result[(i, col)] += v * b[(j, col)];
            }
        }
        Some(result)
    }

    /// Multiply sparse matrix by dense vector: self * v.
    pub fn mul_vec(&self, v: &VecN) -> Option<VecN> {
        if v.len() != self.ncols || !self.valid() || !fits(self.nrows, 1) {
            return None;
        }
        let mut result = nalgebra::DVector::zeros(self.nrows);
        for idx in 0..self.vals.len() {
            let i = self.rows[idx];
            let j = self.cols[idx];
            result[i] += self.vals[idx] * v[j];
        }
        Some(result)
    }

    /// Convert to dense matrix.
    /// `None` for inconsistent fields or more than `MAX_DENSE` entries.
    pub fn to_dense(&self) -> Option<Mat> {
        if !self.valid() || !fits(self.nrows, self.ncols) {
            return None;
        }
        let mut m = Mat::zeros(self.nrows, self.ncols);
        for idx in 0..self.vals.len() {
            m[(self.rows[idx], self.cols[idx])] += self.vals[idx];
        }
        Some(m)
    }

    /// Transpose.
    pub fn transpose(&self) -> SparseCOO {
        SparseCOO {
            nrows: self.ncols,
            ncols: self.nrows,
            rows: self.cols.clone(),
            cols: self.rows.clone(),
            vals: self.vals.clone(),
        }
    }
}
