//! General unsymmetric sparse matrix representations (`CscMatrix`, `CsrMatrix`, `TripletMatrix`),
//! structural helpers, norms, SpMV, backward error, and fast streaming Matrix Market (`.mtx`) I/O.

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::types::LuError;

// ||r||_inf / (||A||_inf * ||x||_inf + ||b||_inf). The two
// terms in the denominator can overflow even with finite residuals,
// for example when the largest row and solution entry do not interact.
#[inline]
pub(crate) fn backward_error_ratio(r: f64, a: f64, x: f64, b: f64) -> f64 {
    if !r.is_finite() || !a.is_finite() || !x.is_finite() || !b.is_finite() || a < 0. {
        return f64::INFINITY;
    }
    if r == 0. {
        return 0.;
    }
    let den = a * x + b;
    if den.is_infinite() {
        // At least one factor must be large. Divide by the larger
        // factor first so neither the product nor the sum can overflow.
        let scale = a.max(x);
        (r / scale) / (a.min(x) + b / scale)
    } else {
        r / den
    }
}

/// General unsymmetric `n_rows x n_cols` sparse matrix in 0-based Compressed Sparse Column (CSC)
/// format, with strictly ascending row indices within each column.
#[derive(Clone, Debug, PartialEq)]
pub struct CscMatrix {
    pub n_rows: usize,
    pub n_cols: usize,
    /// Column pointers of length `n_cols + 1`, with `col_ptr[0] == 0` and `col_ptr[n_cols] == nnz`.
    pub col_ptr: Vec<usize>,
    /// Row indices of length `nnz`, strictly ascending within each column.
    pub row_idx: Vec<usize>,
    /// Numerical values of length `nnz`.
    pub values: Vec<f64>,
}

/// General unsymmetric `n_rows x n_cols` sparse matrix in 0-based Compressed Sparse Row (CSR)
/// format, with strictly ascending column indices within each row.
#[derive(Clone, Debug, PartialEq)]
pub struct CsrMatrix {
    pub n_rows: usize,
    pub n_cols: usize,
    /// Row pointers of length `n_rows + 1`.
    pub row_ptr: Vec<usize>,
    /// Column indices of length `nnz`, strictly ascending within each row.
    pub col_idx: Vec<usize>,
    /// Numerical values of length `nnz`.
    pub values: Vec<f64>,
}

/// Unsorted coordinate (COO / triplet) sparse matrix builder.
#[derive(Clone, Debug, PartialEq)]
pub struct TripletMatrix {
    pub n_rows: usize,
    pub n_cols: usize,
    pub row_idx: Vec<usize>,
    pub col_idx: Vec<usize>,
    pub values: Vec<f64>,
}

pub use crate::complex::ComplexCscMatrix;

impl TripletMatrix {
    /// Create an empty `n_rows x n_cols` triplet matrix.
    pub fn new(n_rows: usize, n_cols: usize) -> Self {
        Self {
            n_rows,
            n_cols,
            row_idx: Vec::new(),
            col_idx: Vec::new(),
            values: Vec::new(),
        }
    }

    /// Create an empty `n_rows x n_cols` triplet matrix with preallocated capacity.
    pub fn with_capacity(n_rows: usize, n_cols: usize, capacity: usize) -> Self {
        Self {
            n_rows,
            n_cols,
            row_idx: Vec::with_capacity(capacity),
            col_idx: Vec::with_capacity(capacity),
            values: Vec::with_capacity(capacity),
        }
    }

    /// Append a single `(row, col, val)` entry.
    #[inline]
    pub fn push(&mut self, row: usize, col: usize, val: f64) {
        self.row_idx.push(row);
        self.col_idx.push(col);
        self.values.push(val);
    }

    /// Number of stored triplets (before duplicate summation).
    #[inline]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Returns `true` if no triplets are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Convert to a validated, sorted `CscMatrix`, summing duplicate `(row, col)` entries.
    pub fn to_csc(&self) -> Result<CscMatrix, LuError> {
        CscMatrix::from_triplets(
            self.n_rows,
            self.n_cols,
            &self.row_idx,
            &self.col_idx,
            &self.values,
        )
    }

    /// Convert to a validated, sorted `CsrMatrix`, summing duplicate `(row, col)` entries.
    pub fn to_csr(&self) -> Result<CsrMatrix, LuError> {
        Ok(self.to_csc()?.to_csr())
    }
}

impl CsrMatrix {
    /// Number of stored nonzeros.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Validate structural and numerical invariants of this CSR matrix.
    pub fn validate(&self) -> Result<(), LuError> {
        if self.row_ptr.len().checked_sub(1) != Some(self.n_rows) {
            return Err(LuError::DimensionMismatch(format!(
                "row_ptr.len() = {} incompatible with n_rows = {}",
                self.row_ptr.len(),
                self.n_rows
            )));
        }
        if self.row_ptr[0] != 0 {
            return Err(LuError::InvalidMatrix(format!(
                "row_ptr[0] must be 0, got {}",
                self.row_ptr[0]
            )));
        }
        for i in 0..self.n_rows {
            if self.row_ptr[i] > self.row_ptr[i + 1] {
                return Err(LuError::InvalidMatrix(format!(
                    "row_ptr not monotonic at row {i}: {} > {}",
                    self.row_ptr[i],
                    self.row_ptr[i + 1]
                )));
            }
        }
        let nnz = self.row_ptr[self.n_rows];
        if self.col_idx.len() != nnz || self.values.len() != nnz {
            return Err(LuError::DimensionMismatch(format!(
                "nnz mismatch: row_ptr[n_rows]={nnz}, col_idx.len()={}, values.len()={}",
                self.col_idx.len(),
                self.values.len()
            )));
        }
        for i in 0..self.n_rows {
            let mut prev: Option<usize> = None;
            for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                let c = self.col_idx[k];
                if c >= self.n_cols {
                    return Err(LuError::InvalidMatrix(format!(
                        "col index {c} out of bounds for n_cols={} in row {i}",
                        self.n_cols
                    )));
                }
                if let Some(pc) = prev
                    && c <= pc
                {
                    return Err(LuError::InvalidMatrix(format!(
                        "non-strictly-increasing col index in row {i}: {c} after {pc}"
                    )));
                }
                prev = Some(c);
                if !self.values[k].is_finite() {
                    return Err(LuError::InvalidMatrix(format!(
                        "non-finite value {} at ({i}, {c})",
                        self.values[k]
                    )));
                }
            }
        }
        Ok(())
    }

    /// Convert CSR to sorted CSC in `O(n_rows + n_cols + nnz)` time.
    pub fn to_csc(&self) -> CscMatrix {
        let mut col_counts = vec![0usize; self.n_cols];
        for &c in &self.col_idx {
            col_counts[c] += 1;
        }
        let mut col_ptr = vec![0usize; self.n_cols + 1];
        for j in 0..self.n_cols {
            col_ptr[j + 1] = col_ptr[j] + col_counts[j];
        }
        let nnz = self.values.len();
        let mut row_idx = vec![0usize; nnz];
        let mut values = vec![0.0f64; nnz];
        let mut cursor = col_ptr[..self.n_cols].to_vec();
        for i in 0..self.n_rows {
            for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                let c = self.col_idx[k];
                let dst = cursor[c];
                row_idx[dst] = i;
                values[dst] = self.values[k];
                cursor[c] = dst + 1;
            }
        }
        CscMatrix {
            n_rows: self.n_rows,
            n_cols: self.n_cols,
            col_ptr,
            row_idx,
            values,
        }
    }

    /// Compute `y = A * x`.
    pub fn spmv(&self, x: &[f64], y: &mut [f64]) {
        assert_eq!(x.len(), self.n_cols, "spmv: x.len() != n_cols");
        assert_eq!(y.len(), self.n_rows, "spmv: y.len() != n_rows");
        for i in 0..self.n_rows {
            let mut sum = 0.0;
            for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                sum += self.values[k] * x[self.col_idx[k]];
            }
            y[i] = sum;
        }
    }
}

impl CscMatrix {
    /// Construct a validated `CscMatrix` from already-sorted 0-based CSC arrays.
    pub fn new(
        n_rows: usize,
        n_cols: usize,
        col_ptr: Vec<usize>,
        row_idx: Vec<usize>,
        values: Vec<f64>,
    ) -> Result<Self, LuError> {
        let mat = Self {
            n_rows,
            n_cols,
            col_ptr,
            row_idx,
            values,
        };
        mat.validate()?;
        Ok(mat)
    }

    /// Construct a validated `CscMatrix` from possibly unsorted / duplicate CSC arrays,
    /// sorting row indices within each column and summing duplicates.
    pub fn from_csc_unsorted(
        n_rows: usize,
        n_cols: usize,
        col_ptr: &[usize],
        row_idx: &[usize],
        values: &[f64],
    ) -> Result<Self, LuError> {
        if col_ptr.len() != n_cols + 1 {
            return Err(LuError::DimensionMismatch(format!(
                "col_ptr.len() = {} != n_cols + 1 ({})",
                col_ptr.len(),
                n_cols + 1
            )));
        }
        if col_ptr[0] != 0 {
            return Err(LuError::InvalidMatrix(format!(
                "col_ptr[0] must be 0, got {}",
                col_ptr[0]
            )));
        }
        for j in 0..n_cols {
            if col_ptr[j] > col_ptr[j + 1] {
                return Err(LuError::InvalidMatrix(format!(
                    "col_ptr not monotonic at col {j}: {} > {}",
                    col_ptr[j],
                    col_ptr[j + 1]
                )));
            }
        }
        let nnz = col_ptr[n_cols];
        if row_idx.len() != nnz || values.len() != nnz {
            return Err(LuError::DimensionMismatch(format!(
                "nnz mismatch: col_ptr[n_cols]={nnz}, row_idx.len()={}, values.len()={}",
                row_idx.len(),
                values.len()
            )));
        }

        // Fast check if already strictly sorted and valid.
        let mut already_sorted = true;
        for j in 0..n_cols {
            let mut prev: Option<usize> = None;
            for k in col_ptr[j]..col_ptr[j + 1] {
                let r = row_idx[k];
                if r >= n_rows {
                    return Err(LuError::InvalidMatrix(format!(
                        "row index {r} out of bounds for n_rows={n_rows} in col {j}"
                    )));
                }
                if !values[k].is_finite() {
                    return Err(LuError::InvalidMatrix(format!(
                        "non-finite value {} at ({r}, {j})",
                        values[k]
                    )));
                }
                if let Some(pr) = prev
                    && r <= pr
                {
                    already_sorted = false;
                }
                prev = Some(r);
            }
        }

        if already_sorted {
            return Ok(Self {
                n_rows,
                n_cols,
                col_ptr: col_ptr.to_vec(),
                row_idx: row_idx.to_vec(),
                values: values.to_vec(),
            });
        }

        let mut out_ptr = vec![0usize; n_cols + 1];
        let mut out_row = Vec::with_capacity(nnz);
        let mut out_val = Vec::with_capacity(nnz);
        let mut col_buf: Vec<(usize, f64)> = Vec::new();

        for j in 0..n_cols {
            let start = col_ptr[j];
            let end = col_ptr[j + 1];
            col_buf.clear();
            for k in start..end {
                col_buf.push((row_idx[k], values[k]));
            }
            col_buf.sort_unstable_by_key(|&(r, _)| r);
            let mut idx = 0;
            while idx < col_buf.len() {
                let r = col_buf[idx].0;
                let mut sum = col_buf[idx].1;
                idx += 1;
                while idx < col_buf.len() && col_buf[idx].0 == r {
                    sum += col_buf[idx].1;
                    idx += 1;
                }
                if !sum.is_finite() {
                    return Err(LuError::InvalidMatrix(format!(
                        "summed duplicate entry at ({r}, {j}) overflowed to {sum}"
                    )));
                }
                out_row.push(r);
                out_val.push(sum);
            }
            out_ptr[j + 1] = out_row.len();
        }

        Ok(Self {
            n_rows,
            n_cols,
            col_ptr: out_ptr,
            row_idx: out_row,
            values: out_val,
        })
    }

    /// Construct a validated `CscMatrix` from 32-bit CSC index arrays (standard C-ABI / SciPy / KLU layout).
    pub fn from_csc_i32(
        n_rows: usize,
        n_cols: usize,
        col_ptr: &[i32],
        row_idx: &[i32],
        values: &[f64],
    ) -> Result<Self, LuError> {
        if col_ptr.len() != n_cols + 1 {
            return Err(LuError::DimensionMismatch(format!(
                "col_ptr.len() = {} != n_cols + 1 ({})",
                col_ptr.len(),
                n_cols + 1
            )));
        }
        let mut cp = Vec::with_capacity(col_ptr.len());
        for (j, &p) in col_ptr.iter().enumerate() {
            if p < 0 {
                return Err(LuError::InvalidMatrix(format!(
                    "negative col_ptr[{j}] = {p}"
                )));
            }
            cp.push(p as usize);
        }
        let mut ri = Vec::with_capacity(row_idx.len());
        for (k, &r) in row_idx.iter().enumerate() {
            if r < 0 {
                return Err(LuError::InvalidMatrix(format!(
                    "negative row_idx[{k}] = {r}"
                )));
            }
            ri.push(r as usize);
        }
        Self::from_csc_unsorted(n_rows, n_cols, &cp, &ri, values)
    }

    /// Build a validated, sorted `CscMatrix` from `(row, col, val)` triplets, summing duplicates.
    pub fn from_triplets(
        n_rows: usize,
        n_cols: usize,
        rows: &[usize],
        cols: &[usize],
        vals: &[f64],
    ) -> Result<Self, LuError> {
        let len = rows.len();
        if cols.len() != len || vals.len() != len {
            return Err(LuError::DimensionMismatch(format!(
                "triplet slice length mismatch: rows={}, cols={}, vals={}",
                rows.len(),
                cols.len(),
                vals.len()
            )));
        }
        if len == 0 {
            return Ok(Self {
                n_rows,
                n_cols,
                col_ptr: vec![0; n_cols + 1],
                row_idx: Vec::new(),
                values: Vec::new(),
            });
        }

        // Pass 1: validate and count entries per column.
        let mut counts = vec![0usize; n_cols];
        for k in 0..len {
            let r = rows[k];
            let c = cols[k];
            let v = vals[k];
            if r >= n_rows || c >= n_cols {
                return Err(LuError::InvalidMatrix(format!(
                    "triplet {k} index ({r}, {c}) out of bounds for {n_rows}x{n_cols}"
                )));
            }
            if !v.is_finite() {
                return Err(LuError::InvalidMatrix(format!(
                    "triplet {k} at ({r}, {c}) has non-finite value {v}"
                )));
            }
            counts[c] += 1;
        }

        let mut raw_ptr = vec![0usize; n_cols + 1];
        for j in 0..n_cols {
            raw_ptr[j + 1] = raw_ptr[j] + counts[j];
        }

        // Pass 2: scatter into column buckets.
        let mut cursor = raw_ptr[..n_cols].to_vec();
        let mut buckets: Vec<(usize, f64)> = vec![(0, 0.0); len];
        for k in 0..len {
            let c = cols[k];
            let dst = cursor[c];
            buckets[dst] = (rows[k], vals[k]);
            cursor[c] = dst + 1;
        }

        // Pass 3: sort each column, sum duplicates, compact.
        let mut col_ptr = vec![0usize; n_cols + 1];
        let mut row_idx = Vec::with_capacity(len);
        let mut values = Vec::with_capacity(len);
        for j in 0..n_cols {
            let slice = &mut buckets[raw_ptr[j]..raw_ptr[j + 1]];
            if slice.len() > 1 {
                slice.sort_unstable_by_key(|&(r, _)| r);
            }
            let mut idx = 0;
            while idx < slice.len() {
                let r = slice[idx].0;
                let mut sum = slice[idx].1;
                idx += 1;
                while idx < slice.len() && slice[idx].0 == r {
                    sum += slice[idx].1;
                    idx += 1;
                }
                if !sum.is_finite() {
                    return Err(LuError::InvalidMatrix(format!(
                        "summed duplicate entry at ({r}, {j}) overflowed to {sum}"
                    )));
                }
                row_idx.push(r);
                values.push(sum);
            }
            col_ptr[j + 1] = row_idx.len();
        }

        Ok(Self {
            n_rows,
            n_cols,
            col_ptr,
            row_idx,
            values,
        })
    }

    /// Number of stored nonzeros.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Returns `true` if `n_rows == n_cols`.
    #[inline]
    pub fn is_square(&self) -> bool {
        self.n_rows == self.n_cols
    }

    /// Matrix order `n` (panics in debug if non-square; prefer checking `is_square()`).
    #[inline]
    pub fn n(&self) -> usize {
        debug_assert_eq!(self.n_rows, self.n_cols);
        self.n_cols
    }

    /// Validate all structural and numerical invariants of this CSC matrix:
    /// - `col_ptr.len() == n_cols + 1`, `col_ptr[0] == 0`, monotonically non-decreasing.
    /// - `row_idx.len() == values.len() == col_ptr[n_cols]`.
    /// - Every row index is `< n_rows` and strictly ascending within its column.
    /// - Every value is finite.
    pub fn validate(&self) -> Result<(), LuError> {
        if self.col_ptr.len().checked_sub(1) != Some(self.n_cols) {
            return Err(LuError::DimensionMismatch(format!(
                "col_ptr.len() = {} incompatible with n_cols = {}",
                self.col_ptr.len(),
                self.n_cols
            )));
        }
        if self.col_ptr[0] != 0 {
            return Err(LuError::InvalidMatrix(format!(
                "col_ptr[0] must be 0, got {}",
                self.col_ptr[0]
            )));
        }
        for j in 0..self.n_cols {
            if self.col_ptr[j] > self.col_ptr[j + 1] {
                return Err(LuError::InvalidMatrix(format!(
                    "col_ptr not monotonic at col {j}: {} > {}",
                    self.col_ptr[j],
                    self.col_ptr[j + 1]
                )));
            }
        }
        let nnz = self.col_ptr[self.n_cols];
        if self.row_idx.len() != nnz || self.values.len() != nnz {
            return Err(LuError::DimensionMismatch(format!(
                "nnz mismatch: col_ptr[n_cols]={nnz}, row_idx.len()={}, values.len()={}",
                self.row_idx.len(),
                self.values.len()
            )));
        }
        for j in 0..self.n_cols {
            let mut prev: Option<usize> = None;
            for k in self.col_ptr[j]..self.col_ptr[j + 1] {
                let r = self.row_idx[k];
                if r >= self.n_rows {
                    return Err(LuError::InvalidMatrix(format!(
                        "row index {r} out of bounds for n_rows={} in col {j}",
                        self.n_rows
                    )));
                }
                if let Some(pr) = prev
                    && r <= pr
                {
                    return Err(LuError::InvalidMatrix(format!(
                        "non-strictly-increasing row index in col {j}: {r} after {pr}"
                    )));
                }
                prev = Some(r);
                let v = self.values[k];
                if !v.is_finite() {
                    return Err(LuError::InvalidMatrix(format!(
                        "non-finite value {v} at ({r}, {j})"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Return the transpose `A^T` as a sorted `CscMatrix` in `O(n_rows + n_cols + nnz)` time.
    pub fn transpose(&self) -> CscMatrix {
        let mut row_counts = vec![0usize; self.n_rows];
        for &r in &self.row_idx {
            row_counts[r] += 1;
        }
        let mut t_col_ptr = vec![0usize; self.n_rows + 1];
        for i in 0..self.n_rows {
            t_col_ptr[i + 1] = t_col_ptr[i] + row_counts[i];
        }
        let nnz = self.values.len();
        let mut t_row_idx = vec![0usize; nnz];
        let mut t_values = vec![0.0f64; nnz];
        let mut cursor = t_col_ptr[..self.n_rows].to_vec();
        for j in 0..self.n_cols {
            for k in self.col_ptr[j]..self.col_ptr[j + 1] {
                let r = self.row_idx[k];
                let dst = cursor[r];
                t_row_idx[dst] = j;
                t_values[dst] = self.values[k];
                cursor[r] = dst + 1;
            }
        }
        CscMatrix {
            n_rows: self.n_cols,
            n_cols: self.n_rows,
            col_ptr: t_col_ptr,
            row_idx: t_row_idx,
            values: t_values,
        }
    }

    /// Convert CSC to sorted CSR in `O(n_rows + n_cols + nnz)` time.
    pub fn to_csr(&self) -> CsrMatrix {
        let t = self.transpose();
        CsrMatrix {
            n_rows: self.n_rows,
            n_cols: self.n_cols,
            row_ptr: t.col_ptr,
            col_idx: t.row_idx,
            values: t.values,
        }
    }

    /// Build the symmetric adjacency pattern of `A + A^T` with diagonal entries omitted and
    /// neighbor lists strictly sorted per column.
    ///
    /// Returns `(col_ptr, row_idx)` where `col_ptr.len() == n + 1`.
    /// Panics if the matrix is not square.
    pub fn build_aat_pattern(&self) -> (Vec<usize>, Vec<usize>) {
        assert_eq!(
            self.n_rows, self.n_cols,
            "build_aat_pattern requires a square matrix, got {}x{}",
            self.n_rows, self.n_cols
        );
        let n = self.n_cols;
        if n == 0 {
            return (vec![0], Vec::new());
        }

        // First construct A^T pattern (excluding diagonal) so we can merge two sorted lists per col.
        let mut t_counts = vec![0usize; n];
        for j in 0..n {
            for &r in &self.row_idx[self.col_ptr[j]..self.col_ptr[j + 1]] {
                if r != j {
                    t_counts[r] += 1;
                }
            }
        }
        let mut t_ptr = vec![0usize; n + 1];
        for i in 0..n {
            t_ptr[i + 1] = t_ptr[i] + t_counts[i];
        }
        let mut t_row = vec![0usize; t_ptr[n]];
        let mut cursor = t_ptr[..n].to_vec();
        for j in 0..n {
            for &r in &self.row_idx[self.col_ptr[j]..self.col_ptr[j + 1]] {
                if r != j {
                    let dst = cursor[r];
                    t_row[dst] = j;
                    cursor[r] = dst + 1;
                }
            }
        }

        // Merge column j of A (skipping diagonal) and column j of A^T (already sorted, no diag).
        let mut sym_ptr = vec![0usize; n + 1];
        let mut sym_row = Vec::with_capacity(self.nnz().min(n.saturating_mul(n)) + t_row.len());
        for j in 0..n {
            let a_col = &self.row_idx[self.col_ptr[j]..self.col_ptr[j + 1]];
            let t_col = &t_row[t_ptr[j]..t_ptr[j + 1]];
            let mut ia = 0;
            let mut it = 0;
            while ia < a_col.len() && it < t_col.len() {
                let ra = a_col[ia];
                if ra == j {
                    ia += 1;
                    continue;
                }
                let rt = t_col[it];
                if ra < rt {
                    sym_row.push(ra);
                    ia += 1;
                } else if rt < ra {
                    sym_row.push(rt);
                    it += 1;
                } else {
                    sym_row.push(ra);
                    ia += 1;
                    it += 1;
                }
            }
            while ia < a_col.len() {
                let ra = a_col[ia];
                if ra != j {
                    sym_row.push(ra);
                }
                ia += 1;
            }
            while it < t_col.len() {
                sym_row.push(t_col[it]);
                it += 1;
            }
            sym_ptr[j + 1] = sym_row.len();
        }
        (sym_ptr, sym_row)
    }

    /// Build the symmetric adjacency pattern of `P_m A + (P_m A)^T` without diagonal, sorted per
    /// column, where `(P_m A)[k, j] = A[col_to_row[k], j]` (i.e. `row_to_col[old_r] = new_r`).
    pub fn build_permuted_aat_pattern(&self, row_to_col: &[usize]) -> (Vec<usize>, Vec<usize>) {
        assert_eq!(self.n_rows, self.n_cols);
        let n = self.n_cols;
        assert_eq!(row_to_col.len(), n);
        if n == 0 {
            return (vec![0], Vec::new());
        }

        // Count off-diagonal degrees in upper+lower of P_m A + (P_m A)^T using timestamp dedup.
        let mut counts = vec![0usize; n];
        for j in 0..n {
            for &old_r in &self.row_idx[self.col_ptr[j]..self.col_ptr[j + 1]] {
                let r = row_to_col[old_r];
                if r != j {
                    counts[j] += 1;
                    counts[r] += 1;
                }
            }
        }
        let mut raw_ptr = vec![0usize; n + 1];
        for j in 0..n {
            raw_ptr[j + 1] = raw_ptr[j] + counts[j];
        }
        let mut raw_idx = vec![0usize; raw_ptr[n]];
        let mut cursor = raw_ptr[..n].to_vec();
        for j in 0..n {
            for &old_r in &self.row_idx[self.col_ptr[j]..self.col_ptr[j + 1]] {
                let r = row_to_col[old_r];
                if r != j {
                    raw_idx[cursor[j]] = r;
                    cursor[j] += 1;
                    raw_idx[cursor[r]] = j;
                    cursor[r] += 1;
                }
            }
        }

        let mut sym_ptr = vec![0usize; n + 1];
        let mut sym_row = Vec::with_capacity(raw_ptr[n]);
        for j in 0..n {
            let slice = &mut raw_idx[raw_ptr[j]..raw_ptr[j + 1]];
            slice.sort_unstable();
            let mut prev = usize::MAX;
            for &r in slice.iter() {
                if r != prev {
                    sym_row.push(r);
                    prev = r;
                }
            }
            sym_ptr[j + 1] = sym_row.len();
        }
        (sym_ptr, sym_row)
    }

    /// Fraction of off-diagonal entries `(i, j)` for which `(j, i)` also exists in the pattern.
    /// Returns `1.0` for diagonal/empty matrices.
    pub fn pattern_symmetry(&self) -> f64 {
        if self.n_rows != self.n_cols || self.n_cols == 0 {
            return 0.0;
        }
        let mut off_diag = 0usize;
        let mut matched = 0usize;
        for j in 0..self.n_cols {
            for &r in &self.row_idx[self.col_ptr[j]..self.col_ptr[j + 1]] {
                if r == j {
                    continue;
                }
                off_diag += 1;
                let col_r = &self.row_idx[self.col_ptr[r]..self.col_ptr[r + 1]];
                if col_r.binary_search(&j).is_ok() {
                    matched += 1;
                }
            }
        }
        if off_diag == 0 {
            1.0
        } else {
            matched as f64 / off_diag as f64
        }
    }

    /// Form the permuted matrix `B[r_new, c_new] = A[perm_r[r_new], perm_c[c_new]]`, sorted per column.
    pub fn permute(&self, perm_r: &[usize], perm_c: &[usize]) -> Result<CscMatrix, LuError> {
        if perm_r.len() != self.n_rows || perm_c.len() != self.n_cols {
            return Err(LuError::DimensionMismatch(format!(
                "permute length mismatch: perm_r={}, perm_c={} for {}x{}",
                perm_r.len(),
                perm_c.len(),
                self.n_rows,
                self.n_cols
            )));
        }
        let mut inv_r = vec![usize::MAX; self.n_rows];
        for (new_r, &old_r) in perm_r.iter().enumerate() {
            if old_r >= self.n_rows || inv_r[old_r] != usize::MAX {
                return Err(LuError::InvalidMatrix("perm_r is not a valid bijection".into()));
            }
            inv_r[old_r] = new_r;
        }
        let mut seen_c = vec![false; self.n_cols];
        for &old_c in perm_c {
            if old_c >= self.n_cols || seen_c[old_c] {
                return Err(LuError::InvalidMatrix("perm_c is not a valid bijection".into()));
            }
            seen_c[old_c] = true;
        }

        let nnz = self.nnz();
        let mut col_ptr = vec![0usize; self.n_cols + 1];
        let mut row_idx = Vec::with_capacity(nnz);
        let mut values = Vec::with_capacity(nnz);
        let mut buf: Vec<(usize, f64)> = Vec::new();

        for (new_c, &old_c) in perm_c.iter().enumerate() {
            let start = self.col_ptr[old_c];
            let end = self.col_ptr[old_c + 1];
            buf.clear();
            for k in start..end {
                buf.push((inv_r[self.row_idx[k]], self.values[k]));
            }
            buf.sort_unstable_by_key(|&(r, _)| r);
            for &(r, v) in &buf {
                row_idx.push(r);
                values.push(v);
            }
            col_ptr[new_c + 1] = row_idx.len();
        }

        Ok(CscMatrix {
            n_rows: self.n_rows,
            n_cols: self.n_cols,
            col_ptr,
            row_idx,
            values,
        })
    }

    /// Matrix infinity norm `||A||_inf = max_i sum_j |a_ij|`.
    pub fn inf_norm(&self) -> f64 {
        let mut row_sums = vec![0.0f64; self.n_rows];
        for k in 0..self.values.len() {
            row_sums[self.row_idx[k]] += self.values[k].abs();
        }
        let mut max_sum = 0.0f64;
        for &s in &row_sums {
            if s > max_sum {
                max_sum = s;
            }
        }
        max_sum
    }

    /// Matrix 1-norm `||A||_1 = max_j sum_i |a_ij|`.
    pub fn one_norm(&self) -> f64 {
        let mut max_sum = 0.0f64;
        for j in 0..self.n_cols {
            let mut sum = 0.0;
            for k in self.col_ptr[j]..self.col_ptr[j + 1] {
                sum += self.values[k].abs();
            }
            if sum > max_sum {
                max_sum = sum;
            }
        }
        max_sum
    }

    /// Sparse matrix-vector product `y = A * x`.
    pub fn spmv(&self, x: &[f64], y: &mut [f64]) {
        assert_eq!(x.len(), self.n_cols, "spmv: x.len() != n_cols");
        assert_eq!(y.len(), self.n_rows, "spmv: y.len() != n_rows");
        y.fill(0.0);
        for j in 0..self.n_cols {
            let xj = x[j];
            if xj == 0.0 {
                continue;
            }
            let start = self.col_ptr[j];
            let end = self.col_ptr[j + 1];
            for k in start..end {
                y[self.row_idx[k]] += self.values[k] * xj;
            }
        }
    }

    /// Accumulating sparse matrix-vector product `y += alpha * A * x`.
    pub fn spmv_add(&self, alpha: f64, x: &[f64], y: &mut [f64]) {
        assert_eq!(x.len(), self.n_cols, "spmv_add: x.len() != n_cols");
        assert_eq!(y.len(), self.n_rows, "spmv_add: y.len() != n_rows");
        for j in 0..self.n_cols {
            let axj = alpha * x[j];
            if axj == 0.0 {
                continue;
            }
            for k in self.col_ptr[j]..self.col_ptr[j + 1] {
                y[self.row_idx[k]] += self.values[k] * axj;
            }
        }
    }

    /// Transpose sparse matrix-vector product `y = A^T * x`.
    pub fn spmv_t(&self, x: &[f64], y: &mut [f64]) {
        assert_eq!(x.len(), self.n_rows, "spmv_t: x.len() != n_rows");
        assert_eq!(y.len(), self.n_cols, "spmv_t: y.len() != n_cols");
        for j in 0..self.n_cols {
            let mut sum = 0.0;
            for k in self.col_ptr[j]..self.col_ptr[j + 1] {
                sum += self.values[k] * x[self.row_idx[k]];
            }
            y[j] = sum;
        }
    }

    /// Normwise scaled backward error:
    /// `||A x - b||_inf / (||A||_inf * ||x||_inf + ||b||_inf)`.
    pub fn backward_error(&self, x: &[f64], b: &[f64]) -> f64 {
        self.backward_error_with_norm(x, b, self.inf_norm())
    }

    /// Normwise scaled backward error using a precomputed `a_inf_norm = ||A||_inf`.
    pub fn backward_error_with_norm(&self, x: &[f64], b: &[f64], a_inf_norm: f64) -> f64 {
        assert_eq!(x.len(), self.n_cols, "backward_error: x.len() != n_cols");
        assert_eq!(b.len(), self.n_rows, "backward_error: b.len() != n_rows");
        let mut x_inf = 0.0f64;
        for &xi in x {
            if !xi.is_finite() {
                return f64::INFINITY;
            }
            let ax = xi.abs();
            if ax > x_inf {
                x_inf = ax;
            }
        }
        let mut r = vec![0.0f64; self.n_rows];
        self.spmv(x, &mut r);
        let mut res_inf = 0.0f64;
        let mut b_inf = 0.0f64;
        for i in 0..self.n_rows {
            let diff = (r[i] - b[i]).abs();
            if !diff.is_finite() {
                return f64::INFINITY;
            }
            if diff > res_inf {
                res_inf = diff;
            }
            let ab = b[i].abs();
            if ab > b_inf {
                b_inf = ab;
            }
        }
        backward_error_ratio(res_inf, a_inf_norm, x_inf, b_inf)
    }

    /// Read a Matrix Market (`.mtx`) file into a full unsymmetric `CscMatrix` using a streaming
    /// 1 MiB buffered reader with zero per-line heap allocations.
    ///
    /// Supports `coordinate` and `array` formats; `real`, `integer`, and `pattern` fields;
    /// `general`, `symmetric`, and `skew-symmetric` symmetry qualifiers (expanding symmetric and
    /// skew-symmetric inputs into full unsymmetric CSC).
    pub fn from_mtx_file<P: AsRef<Path>>(path: P) -> Result<Self, LuError> {
        let path_ref = path.as_ref();
        let file = File::open(path_ref)
            .map_err(|e| LuError::IoError(format!("failed to open {}: {e}", path_ref.display())))?;
        let reader = BufReader::with_capacity(1 << 20, file);
        Self::from_mtx_reader(reader)
    }

    /// Streaming Matrix Market reader accepting any `BufRead` source.
    pub fn from_mtx_reader<R: BufRead>(mut reader: R) -> Result<Self, LuError> {
        let mut buf = Vec::<u8>::with_capacity(256);

        // 1. Parse banner line.
        let nread = reader.read_until(b'\n', &mut buf)?;
        if nread == 0 {
            return Err(LuError::InvalidMatrix("empty Matrix Market file".into()));
        }
        let mut cursor = strip_utf8_bom(&buf);
        let magic = next_token(&mut cursor)
            .ok_or_else(|| LuError::InvalidMatrix("missing Matrix Market header".into()))?;
        if !magic.eq_ignore_ascii_case(b"%%MatrixMarket") {
            return Err(LuError::InvalidMatrix(
                "file does not start with %%MatrixMarket".into(),
            ));
        }
        let object = next_token(&mut cursor)
            .ok_or_else(|| LuError::InvalidMatrix("missing Matrix Market object".into()))?;
        if !object.eq_ignore_ascii_case(b"matrix") {
            return Err(LuError::InvalidMatrix(format!(
                "unsupported Matrix Market object: {}",
                String::from_utf8_lossy(object)
            )));
        }
        let format_tok = next_token(&mut cursor)
            .ok_or_else(|| LuError::InvalidMatrix("missing Matrix Market format".into()))?;
        let is_coordinate = if format_tok.eq_ignore_ascii_case(b"coordinate") {
            true
        } else if format_tok.eq_ignore_ascii_case(b"array") {
            false
        } else {
            return Err(LuError::InvalidMatrix(format!(
                "unsupported Matrix Market format: {}",
                String::from_utf8_lossy(format_tok)
            )));
        };

        let field_tok = next_token(&mut cursor)
            .ok_or_else(|| LuError::InvalidMatrix("missing Matrix Market field".into()))?;
        let field = if field_tok.eq_ignore_ascii_case(b"real") {
            MtxField::Real
        } else if field_tok.eq_ignore_ascii_case(b"integer") {
            MtxField::Integer
        } else if field_tok.eq_ignore_ascii_case(b"pattern") {
            MtxField::Pattern
        } else {
            return Err(LuError::InvalidMatrix(format!(
                "unsupported Matrix Market field: {}",
                String::from_utf8_lossy(field_tok)
            )));
        };

        let sym_tok = next_token(&mut cursor)
            .ok_or_else(|| LuError::InvalidMatrix("missing Matrix Market symmetry".into()))?;
        let symmetry = if sym_tok.eq_ignore_ascii_case(b"general") {
            MtxSymmetry::General
        } else if sym_tok.eq_ignore_ascii_case(b"symmetric") {
            MtxSymmetry::Symmetric
        } else if sym_tok.eq_ignore_ascii_case(b"skew-symmetric") {
            MtxSymmetry::SkewSymmetric
        } else {
            return Err(LuError::InvalidMatrix(format!(
                "unsupported Matrix Market symmetry: {}",
                String::from_utf8_lossy(sym_tok)
            )));
        };

        // 2. Skip comment / blank lines to reach the dimensions line.
        let (n_rows, n_cols, nnz_declared) = loop {
            buf.clear();
            let n = reader.read_until(b'\n', &mut buf)?;
            if n == 0 {
                return Err(LuError::InvalidMatrix(
                    "unexpected EOF before Matrix Market dimension line".into(),
                ));
            }
            let trimmed = skip_ws(&buf);
            if trimmed.is_empty() || trimmed[0] == b'%' {
                continue;
            }
            let mut cur = trimmed;
            let nr = parse_usize_tok(next_token(&mut cur))?;
            let nc = parse_usize_tok(next_token(&mut cur))?;
            let nz = if is_coordinate {
                parse_usize_tok(next_token(&mut cur))?
            } else {
                nr.checked_mul(nc)
                    .ok_or_else(|| LuError::AllocationFailed("array dimensions overflow".into()))?
            };
            break (nr, nc, nz);
        };

        if matches!(symmetry, MtxSymmetry::Symmetric | MtxSymmetry::SkewSymmetric)
            && n_rows != n_cols
        {
            return Err(LuError::InvalidMatrix(format!(
                "symmetric/skew-symmetric matrix must be square, got {n_rows}x{n_cols}"
            )));
        }

        if is_coordinate {
            let cap = match symmetry {
                MtxSymmetry::General => nnz_declared,
                MtxSymmetry::Symmetric | MtxSymmetry::SkewSymmetric => {
                    nnz_declared.saturating_mul(2)
                }
            };
            let mut rows = Vec::with_capacity(cap);
            let mut cols = Vec::with_capacity(cap);
            let mut vals = Vec::with_capacity(cap);

            let mut entries_read = 0usize;
            while entries_read < nnz_declared {
                buf.clear();
                let n = reader.read_until(b'\n', &mut buf)?;
                if n == 0 {
                    return Err(LuError::InvalidMatrix(format!(
                        "unexpected EOF in Matrix Market data: read {entries_read} of {nnz_declared} entries"
                    )));
                }
                let trimmed = skip_ws(&buf);
                if trimmed.is_empty() || trimmed[0] == b'%' {
                    continue;
                }
                let mut cur = trimmed;
                let r1 = parse_usize_tok(next_token(&mut cur))?;
                let c1 = parse_usize_tok(next_token(&mut cur))?;
                if r1 == 0 || r1 > n_rows || c1 == 0 || c1 > n_cols {
                    return Err(LuError::InvalidMatrix(format!(
                        "1-based Matrix Market index ({r1}, {c1}) out of bounds for {n_rows}x{n_cols}"
                    )));
                }
                let r = r1 - 1;
                let c = c1 - 1;
                let v = match field {
                    MtxField::Pattern => 1.0,
                    MtxField::Integer => parse_i64_tok(next_token(&mut cur))? as f64,
                    MtxField::Real => parse_f64_tok(next_token(&mut cur))?,
                };
                if !v.is_finite() {
                    return Err(LuError::InvalidMatrix(format!(
                        "non-finite Matrix Market value {v} at ({r1}, {c1})"
                    )));
                }
                rows.push(r);
                cols.push(c);
                vals.push(v);

                if r != c {
                    match symmetry {
                        MtxSymmetry::General => {}
                        MtxSymmetry::Symmetric => {
                            rows.push(c);
                            cols.push(r);
                            vals.push(v);
                        }
                        MtxSymmetry::SkewSymmetric => {
                            rows.push(c);
                            cols.push(r);
                            vals.push(-v);
                        }
                    }
                }
                entries_read += 1;
            }

            Self::from_triplets(n_rows, n_cols, &rows, &cols, &vals)
        } else {
            // Dense array format (column-major; symmetric/skew stores lower triangle including/excluding diag).
            let mut rows = Vec::new();
            let mut cols = Vec::new();
            let mut vals = Vec::new();

            let mut read_next_val = || -> Result<f64, LuError> {
                loop {
                    buf.clear();
                    let n = reader.read_until(b'\n', &mut buf)?;
                    if n == 0 {
                        return Err(LuError::InvalidMatrix(
                            "unexpected EOF in Matrix Market array data".into(),
                        ));
                    }
                    let trimmed = skip_ws(&buf);
                    if trimmed.is_empty() || trimmed[0] == b'%' {
                        continue;
                    }
                    let mut cur = trimmed;
                    let v = match field {
                        MtxField::Pattern => 1.0,
                        MtxField::Integer => parse_i64_tok(next_token(&mut cur))? as f64,
                        MtxField::Real => parse_f64_tok(next_token(&mut cur))?,
                    };
                    if !v.is_finite() {
                        return Err(LuError::InvalidMatrix(format!(
                            "non-finite Matrix Market array value {v}"
                        )));
                    }
                    return Ok(v);
                }
            };

            for j in 0..n_cols {
                let r_start = match symmetry {
                    MtxSymmetry::General => 0,
                    MtxSymmetry::Symmetric => j,
                    MtxSymmetry::SkewSymmetric => j + 1,
                };
                for i in r_start..n_rows {
                    let v = read_next_val()?;
                    if v != 0.0 {
                        rows.push(i);
                        cols.push(j);
                        vals.push(v);
                        if i != j {
                            match symmetry {
                                MtxSymmetry::General => {}
                                MtxSymmetry::Symmetric => {
                                    rows.push(j);
                                    cols.push(i);
                                    vals.push(v);
                                }
                                MtxSymmetry::SkewSymmetric => {
                                    rows.push(j);
                                    cols.push(i);
                                    vals.push(-v);
                                }
                            }
                        }
                    }
                }
            }

            Self::from_triplets(n_rows, n_cols, &rows, &cols, &vals)
        }
    }
}

#[derive(Clone, Copy)]
enum MtxField {
    Real,
    Integer,
    Pattern,
}

#[derive(Clone, Copy)]
enum MtxSymmetry {
    General,
    Symmetric,
    SkewSymmetric,
}

#[inline]
fn strip_utf8_bom(bytes: &[u8]) -> &[u8] {
    if bytes.len() >= 3 && bytes[0] == 0xEF && bytes[1] == 0xBB && bytes[2] == 0xBF {
        &bytes[3..]
    } else {
        bytes
    }
}

#[inline]
fn skip_ws(mut s: &[u8]) -> &[u8] {
    while let Some(&b) = s.first() {
        if b.is_ascii_whitespace() {
            s = &s[1..];
        } else {
            break;
        }
    }
    s
}

#[inline]
fn next_token<'a>(cursor: &mut &'a [u8]) -> Option<&'a [u8]> {
    let s = skip_ws(cursor);
    if s.is_empty() {
        *cursor = s;
        return None;
    }
    let mut end = 0;
    while end < s.len() && !s[end].is_ascii_whitespace() {
        end += 1;
    }
    *cursor = &s[end..];
    Some(&s[..end])
}

#[inline]
fn parse_usize_tok(tok: Option<&[u8]>) -> Result<usize, LuError> {
    let bytes = tok.ok_or_else(|| LuError::InvalidMatrix("missing integer token".into()))?;
    let mut val = 0usize;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return Err(LuError::InvalidMatrix(format!(
                "invalid unsigned integer token: {}",
                String::from_utf8_lossy(bytes)
            )));
        }
        val = val
            .checked_mul(10)
            .and_then(|v| v.checked_add((b - b'0') as usize))
            .ok_or_else(|| LuError::InvalidMatrix("integer overflow in Matrix Market".into()))?;
    }
    Ok(val)
}

#[inline]
fn parse_i64_tok(tok: Option<&[u8]>) -> Result<i64, LuError> {
    let bytes = tok.ok_or_else(|| LuError::InvalidMatrix("missing signed integer token".into()))?;
    let s = std::str::from_utf8(bytes)
        .map_err(|_| LuError::InvalidMatrix("non-UTF8 integer token".into()))?;
    s.parse::<i64>()
        .map_err(|e| LuError::InvalidMatrix(format!("invalid integer '{s}': {e}")))
}

#[inline]
fn parse_f64_tok(tok: Option<&[u8]>) -> Result<f64, LuError> {
    let bytes = tok.ok_or_else(|| LuError::InvalidMatrix("missing float token".into()))?;
    let s = std::str::from_utf8(bytes)
        .map_err(|_| LuError::InvalidMatrix("non-UTF8 float token".into()))?;
    s.parse::<f64>()
        .map_err(|e| LuError::InvalidMatrix(format!("invalid float '{s}': {e}")))
}

#[test]
fn normwise_error_preserves_large_finite_residuals() {
    let a = CscMatrix::new(2, 2, vec![0, 1, 2], vec![0, 1], vec![f64::MAX, 1.]).unwrap();
    let x = [0.5, 2.];
    let b = [f64::MAX * 0.25, 2.];
    let expected = 1. / 9.;
    let ans = a.backward_error(&x, &b);
    assert!((ans - expected).abs() < 1e-15);
    let calc = crate::numeric::solve::compute_backward_error(
        &a,
        &x,
        &b,
        &mut [0.; 2],
        a.inf_norm(),
        false,
    );
    assert_eq!(calc, ans);
    let c = crate::ComplexCscMatrix::new(
        2,
        2,
        a.col_ptr,
        a.row_idx,
        a.values.into_iter().map(crate::C64::from).collect(),
    )
    .unwrap();
    assert_eq!(
        c.backward_error(&x.map(crate::C64::from), &b.map(crate::C64::from)),
        ans
    );
    assert_eq!(backward_error_ratio(0., 0., 0., 0.), 0.);
    assert!(backward_error_ratio(1., f64::INFINITY, 1., 1.).is_infinite());
    assert!(backward_error_ratio(1., 0., 0., 0.).is_infinite());
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn test_triplets_transpose_spmv_and_berr() {
        let mut t = TripletMatrix::new(3, 3);
        t.push(0, 0, 2.0);
        t.push(0, 2, -1.0);
        t.push(1, 0, 3.0);
        t.push(1, 1, 4.0);
        t.push(2, 1, 5.0);
        t.push(2, 2, 6.0);
        t.push(0, 0, 1.0); // duplicate -> 3.0

        let a = t.to_csc().unwrap();
        assert_eq!(a.nnz(), 6);
        assert_eq!(a.inf_norm(), 11.0); // row 2: |5| + |6| = 11

        let x = [1.0, 2.0, 3.0];
        let mut b = [0.0; 3];
        a.spmv(&x, &mut b);
        assert_eq!(b, [0.0, 11.0, 28.0]);
        assert!(a.backward_error(&x, &b) < 1e-15);

        let at = a.transpose();
        let mut yt1 = [0.0; 3];
        let mut yt2 = [0.0; 3];
        a.spmv_t(&x, &mut yt1);
        at.spmv(&x, &mut yt2);
        assert_eq!(yt1, yt2);

        let csr = a.to_csr();
        csr.validate().unwrap();
        let a2 = csr.to_csc();
        assert_eq!(a, a2);
    }

    #[test]
    fn test_aat_pattern_and_mtx_formats() {
        let mtx_sym = "\
%%MatrixMarket matrix coordinate real symmetric
% test symmetric
3 3 4
1 1 2.0
2 1 -1.0
2 2 3.0
3 1 4.0
";
        let a = CscMatrix::from_mtx_reader(Cursor::new(mtx_sym.as_bytes())).unwrap();
        assert_eq!(a.nnz(), 6);
        assert!((a.pattern_symmetry() - 1.0).abs() < 1e-12);

        let mtx_skew = "\
%%MatrixMarket matrix coordinate real skew-symmetric
3 3 2
2 1 5.0
3 2 -2.0
";
        let s = CscMatrix::from_mtx_reader(Cursor::new(mtx_skew.as_bytes())).unwrap();
        assert_eq!(s.nnz(), 4);
        let (ptr, idx) = s.build_aat_pattern();
        assert_eq!(ptr, vec![0, 1, 3, 4]);
        assert_eq!(idx, vec![1, 0, 2, 1]);

        let mtx_pat = "\
%%MatrixMarket matrix coordinate pattern general
3 3 3
1 2
2 3
3 1
";
        let p = CscMatrix::from_mtx_reader(Cursor::new(mtx_pat.as_bytes())).unwrap();
        assert_eq!(p.nnz(), 3);
        assert_eq!(p.pattern_symmetry(), 0.0);
        let (pptr, pidx) = p.build_aat_pattern();
        assert_eq!(pptr, vec![0, 2, 4, 6]);
        assert_eq!(pidx, vec![1, 2, 0, 2, 0, 1]);
    }
}
