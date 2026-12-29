use super::C64;
use crate::{CscMatrix, LuError};
use std::io::{BufRead, BufReader};
use std::path::Path;

#[derive(Clone, Debug)]
pub struct ComplexCscMatrix {
    pub n_rows: usize,
    pub n_cols: usize,
    pub col_ptr: Vec<usize>,
    pub row_idx: Vec<usize>,
    pub values: Vec<C64>,
}
fn invalid() -> LuError {
    LuError::InvalidMatrix("malformed complex sparse matrix".into())
}
impl ComplexCscMatrix {
    pub fn new(
        n_rows: usize,
        n_cols: usize,
        col_ptr: Vec<usize>,
        row_idx: Vec<usize>,
        values: Vec<C64>,
    ) -> Result<Self, LuError> {
        let a = Self {
            n_rows,
            n_cols,
            col_ptr,
            row_idx,
            values,
        };
        a.validate()?;
        Ok(a)
    }
    pub fn nnz(&self) -> usize {
        self.values.len()
    }
    pub fn n(&self) -> usize {
        self.n_cols
    }
    pub fn is_square(&self) -> bool {
        self.n_rows == self.n_cols
    }
    pub fn validate(&self) -> Result<(), LuError> {
        if self.col_ptr.len().checked_sub(1) != Some(self.n_cols)
            || self.col_ptr[0] != 0
            || self.col_ptr[self.n_cols] != self.nnz()
            || self.row_idx.len() != self.nnz()
            || self.values.iter().any(|z| !z.is_finite())
        {
            return Err(invalid());
        }
        for p in self.col_ptr.windows(2) {
            let rows = self.row_idx.get(p[0]..p[1]).ok_or_else(invalid)?;
            if rows.last().is_some_and(|&i| i >= self.n_rows)
                || rows.windows(2).any(|w| w[0] >= w[1])
            {
                return Err(invalid());
            }
        }
        Ok(())
    }
    pub(crate) fn magnitudes(&self) -> CscMatrix {
        CscMatrix {
            n_rows: self.n_rows,
            n_cols: self.n_cols,
            col_ptr: self.col_ptr.clone(),
            row_idx: self.row_idx.clone(),
            values: self.values.iter().map(|z| z.norm()).collect(),
        }
    }
    pub fn from_triplets(
        m: usize,
        n: usize,
        r: &[usize],
        c: &[usize],
        v: &[C64],
    ) -> Result<Self, LuError> {
        if r.len() != v.len() || c.len() != v.len() {
            return Err(invalid());
        }
        Self::collect(
            m,
            n,
            r.iter()
                .zip(c)
                .zip(v)
                .map(|((&i, &j), &z)| (i, j, z))
                .collect(),
        )
    }
    fn collect(m: usize, n: usize, mut t: Vec<(usize, usize, C64)>) -> Result<Self, LuError> {
        if t.iter()
            .any(|&(i, j, z)| i >= m || j >= n || !z.is_finite())
        {
            return Err(invalid());
        }
        if !t.is_sorted_by_key(|&(i, j, _)| (j, i)) {
            t.sort_by_key(|&(i, j, _)| (j, i));
        }
        let mut p = Vec::new();
        p.try_reserve_exact(n.checked_add(1).ok_or_else(invalid)?)
            .map_err(|_| invalid())?;
        p.resize(n + 1, 0);
        let mut rows = Vec::with_capacity(t.len());
        let mut values: Vec<C64> = Vec::with_capacity(t.len());
        for (i, j, z) in t {
            if p[j + 1] > 0 && rows.last() == Some(&i) {
                *values.last_mut().unwrap() += z
            } else {
                rows.push(i);
                values.push(z);
                p[j + 1] += 1
            }
        }
        for j in 0..n {
            p[j + 1] += p[j]
        }
        Self::new(m, n, p, rows, values)
    }
    pub fn from_mtx_file(path: impl AsRef<Path>) -> Result<Self, LuError> {
        Self::from_mtx_reader(BufReader::with_capacity(
            1 << 20,
            std::fs::File::open(path)?,
        ))
    }
    pub fn from_mtx_reader(mut reader: impl BufRead) -> Result<Self, LuError> {
        fn next_data(reader: &mut impl BufRead, buf: &mut Vec<u8>) -> Result<bool, LuError> {
            loop {
                buf.clear();
                if reader.read_until(b'\n', buf)? == 0 {
                    return Ok(false);
                }
                if !matches!(buf.trim_ascii_start().first(), None | Some(b'%')) {
                    return Ok(true);
                }
            }
        }
        let mut buf = Vec::with_capacity(128);
        reader.read_until(b'\n', &mut buf)?;
        let header = std::str::from_utf8(&buf)
            .map_err(|_| invalid())?
            .to_ascii_lowercase();
        let tokens: Vec<_> = header
            .trim_start_matches('\u{feff}')
            .split_whitespace()
            .collect();
        let ["%%matrixmarket", "matrix", "coordinate", "complex", sym] = tokens.as_slice() else {
            return Err(invalid());
        };
        if !matches!(
            *sym,
            "general" | "symmetric" | "hermitian" | "skew-symmetric"
        ) {
            return Err(invalid());
        }
        if !next_data(&mut reader, &mut buf)? {
            return Err(invalid());
        }
        let shape = std::str::from_utf8(&buf).map_err(|_| invalid())?;
        let dims = shape
            .split_whitespace()
            .map(str::parse::<usize>)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| invalid())?;
        let &[m, n, count] = dims.as_slice() else {
            return Err(invalid());
        };
        if *sym != "general" && m != n {
            return Err(invalid());
        }
        let mut t = Vec::new();
        let mut seen = 0;
        while next_data(&mut reader, &mut buf)? {
            let line = std::str::from_utf8(&buf).map_err(|_| invalid())?;
            let mut it = line.split_whitespace();
            let mut index = || it.next()?.parse::<usize>().ok()?.checked_sub(1);
            let i = index().ok_or_else(invalid)?;
            let j = index().ok_or_else(invalid)?;
            let mut number = || it.next()?.parse::<f64>().ok();
            let z = C64::new(number().ok_or_else(invalid)?, number().ok_or_else(invalid)?);
            if it.next().is_some() || i >= m || j >= n || seen >= count || !z.is_finite() {
                return Err(invalid());
            }
            seen += 1;
            t.push((i, j, z));
            if i == j {
                if (*sym == "hermitian" && z.im != 0.)
                    || (*sym == "skew-symmetric" && z != C64::ZERO)
                {
                    return Err(invalid());
                }
            } else if *sym != "general" {
                t.push((
                    j,
                    i,
                    match *sym {
                        "hermitian" => z.conj(),
                        "skew-symmetric" => -z,
                        _ => z,
                    },
                ))
            }
        }
        if seen != count {
            return Err(invalid());
        }
        Self::collect(m, n, t)
    }
    pub fn spmv(&self, x: &[C64], y: &mut [C64]) {
        self.apply(x, y, false)
    }
    pub fn spmv_t(&self, x: &[C64], y: &mut [C64]) {
        self.apply(x, y, true)
    }
    pub(crate) fn apply(&self, x: &[C64], y: &mut [C64], trans: bool) {
        y.fill(C64::ZERO);
        for j in 0..self.n_cols {
            for p in self.col_ptr[j]..self.col_ptr[j + 1] {
                let i = self.row_idx[p];
                let (i, j) = if trans { (j, i) } else { (i, j) };
                y[i] += self.values[p] * x[j]
            }
        }
    }
    pub fn inf_norm(&self) -> f64 {
        let mut sums = vec![0.; self.n_rows];
        for (&i, z) in self.row_idx.iter().zip(&self.values) {
            sums[i] += z.norm()
        }
        sums.into_iter().fold(0., f64::max)
    }
    pub fn one_norm(&self) -> f64 {
        self.col_ptr
            .windows(2)
            .map(|w| self.values[w[0]..w[1]].iter().map(|z| z.norm()).sum())
            .fold(0., f64::max)
    }
    pub fn backward_error_with_norm(&self, x: &[C64], b: &[C64], norm: f64) -> f64 {
        super::solve::residual(self, x, b, false, norm).1
    }
    pub fn backward_error(&self, x: &[C64], b: &[C64]) -> f64 {
        self.backward_error_with_norm(x, b, self.inf_norm())
    }
}
