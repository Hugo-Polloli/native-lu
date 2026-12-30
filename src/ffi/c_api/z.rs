//! Complex entry points. Pointer lengths, ownership and aliasing are specified
//! in native_lu.h. Every handle owns its analysis and canonicalization map.
use super::*;
use crate::{Complex64 as Z, ComplexCscMatrix as Matrix, ComplexLuSolver, ComplexOp};
pub type NativeLuComplex64 = Z;
pub const NATIVE_LU_TRANS_N: i32 = 0;
pub const NATIVE_LU_TRANS_T: i32 = 1;
pub const NATIVE_LU_TRANS_H: i32 = 2;
pub struct NativeLuZHandle(Mutex<State>);
struct State {
    solver: ComplexLuSolver,
    map: Option<ValueMap>,
    raw: usize,
    pattern: Option<Matrix>,
    output: Vec<Z>,
}
fn error(e: LuError) -> (i32, String) {
    (map_lu_error(&e), e.to_string())
}
unsafe fn state<'a>(h: *const NativeLuZHandle) -> FfiResult<std::sync::MutexGuard<'a, State>> {
    checked(h, 1)?;
    unsafe { &*h }
        .0
        .lock()
        .map_err(|_| err_numeric("poisoned handle"))
}
unsafe fn canonical<'a>(
    p: *const Z,
    n: usize,
    map: &Option<ValueMap>,
) -> FfiResult<std::borrow::Cow<'a, [Z]>> {
    use std::borrow::Cow;
    if n == 0 {
        return Ok(Cow::Borrowed(&[]));
    }
    checked(p, n)?;
    let v = unsafe { std::slice::from_raw_parts(p, n) };
    if v.iter().any(|z| !z.is_finite()) {
        return Err(err_args("nonfinite matrix value"));
    }
    let Some(map) = map else {
        return Ok(Cow::Borrowed(v));
    };
    let len = match map {
        ValueMap::Permute(idx) => idx.len(),
        ValueMap::Accumulate { dst_ptr, .. } => dst_ptr.len() - 1,
    };
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|_| err_oom("complex canonical values"))?;
    match map {
        ValueMap::Permute(idx) => data.extend(idx.iter().map(|&i| v[i])),
        ValueMap::Accumulate { dst_ptr, src_idx } => data.extend(
            dst_ptr
                .windows(2)
                .map(|p| src_idx[p[0]..p[1]].iter().fold(Z::ZERO, |z, &i| z + v[i])),
        ),
    }
    if data.iter().any(|z| !z.is_finite()) {
        return Err(err_numeric("complex duplicate sum overflow"));
    }
    Ok(Cow::Owned(data))
}
macro_rules! analyze {
    ($name:ident,$ty:ty) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(
            n: $ty,
            nnz: $ty,
            cp: *const $ty,
            ri: *const $ty,
            v: *const Z,
            opts: *const NativeLuOptions,
            out: *mut *mut NativeLuZHandle,
        ) -> i32 {
            ffi_guard(|| {
                checked(out, 1)?;
                unsafe { *out = std::ptr::null_mut() }
                if n <= 0 || nnz < 0 {
                    return Err(err_args("invalid dimensions"));
                }
                if nnz > 0 && !v.is_null() {
                    checked(
                        v,
                        usize::try_from(nnz).map_err(|_| err_args("entry count overflow"))?,
                    )?;
                }
                let options = if opts.is_null() {
                    LuOptions::default()
                } else {
                    checked(opts, 1)?;
                    options_from_c(unsafe { &*opts })?
                };
                let (pat, map, raw) = unsafe { parse_csc(n, nnz, cp, ri, std::ptr::null())? };
                let mut solver = ComplexLuSolver::new(options);
                let pattern = if v.is_null() {
                    let mut values = Vec::new();
                    values
                        .try_reserve_exact(pat.nnz())
                        .map_err(|_| err_oom("complex pattern values"))?;
                    values.resize(pat.nnz(), Z::ONE);
                    let mat = Matrix {
                        n_rows: pat.n_rows,
                        n_cols: pat.n_cols,
                        values,
                        col_ptr: pat.col_ptr,
                        row_idx: pat.row_idx,
                    };
                    solver.analyze(&mat).map_err(error)?;
                    Some(mat)
                } else {
                    let values = unsafe { canonical(v, raw, &map)? };
                    solver
                        .analyze_canonical(pat, &values, std::time::Instant::now())
                        .map_err(error)?;
                    None
                };
                let s = State {
                    solver,
                    map,
                    raw,
                    pattern,
                    output: Vec::new(),
                };
                unsafe { *out = Box::into_raw(Box::new(NativeLuZHandle(Mutex::new(s)))) };
                Ok(())
            })
        }
    };
}
analyze!(native_lu_z_analyze, i32);
analyze!(native_lu_z_analyze_i64, i64);
#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_lu_z_factor(h: *mut NativeLuZHandle, p: *const Z) -> i32 {
    ffi_guard(|| {
        let mut s = unsafe { state(h)? };
        let v = unsafe { canonical(p, s.raw, &s.map)? };
        let State {
            solver, pattern, ..
        } = &mut *s;
        if let Some(a) = pattern {
            a.values.copy_from_slice(&v);
            solver.analyze(a).map_err(error)?;
            *pattern = None
        }
        solver.factor_canonical(&v, Instant::now()).map_err(error)
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_lu_z_refactor(h: *mut NativeLuZHandle, p: *const Z) -> i32 {
    unsafe { native_lu_z_factor(h, p) }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_lu_z_solve_multi(
    h: *mut NativeLuZHandle,
    nrhs: i32,
    trans: i32,
    b: *const Z,
    x: *mut Z,
) -> i32 {
    ffi_guard(|| {
        let op = match trans {
            0 => ComplexOp::N,
            1 => ComplexOp::T,
            2 => ComplexOp::H,
            _ => return Err(err_args("invalid operation")),
        };
        if nrhs < 0 {
            return Err(err_args("invalid nrhs"));
        }
        let mut s = unsafe { state(h)? };
        if !s.solver.is_factored() {
            return Err(err_not_factored("complex LU not factored"));
        }
        if nrhs == 0 {
            return Ok(());
        }
        let len = s
            .solver
            .n()
            .checked_mul(nrhs as usize)
            .ok_or_else(|| err_args("size overflow"))?;
        checked(b, len)?;
        checked(x, len)?;
        // A caller may provide uninitialized output or alias part of the
        // input. Keep the result private until the last immutable read.
        let State { solver, output, .. } = &mut *s;
        if len > output.len() {
            output
                .try_reserve_exact(len - output.len())
                .map_err(|_| err_oom("complex solve output"))?;
            output.resize(len, Z::ZERO);
        }
        let status = solver.solve_multi_rhs_op_into(
            unsafe { std::slice::from_raw_parts(b, len) },
            nrhs as usize,
            op,
            &mut output[..len],
        );
        if status.is_ok() {
            // SAFETY: checked foreign buffer, separate from private storage.
            unsafe { std::ptr::copy_nonoverlapping(output.as_ptr(), x, len) };
        }
        if output.capacity() > 64 * 1024 * 1024 / size_of::<Z>() {
            *output = Vec::new();
        }
        status.map_err(error)?;
        Ok(())
    })
}
macro_rules! solve {
    ($name:ident,$op:expr) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(h: *mut NativeLuZHandle, b: *const Z, x: *mut Z) -> i32 {
            unsafe { native_lu_z_solve_multi(h, 1, $op, b, x) }
        }
    };
}
solve!(native_lu_z_solve, 0);
solve!(native_lu_z_solve_transpose, 1);
solve!(native_lu_z_solve_adjoint, 2);
#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_lu_z_solve_in_place(h: *mut NativeLuZHandle, x: *mut Z) -> i32 {
    unsafe { native_lu_z_solve(h, x, x) }
}
/// Complex reverse-mode differentiation of `A x = b` for a real-valued loss `L(x)`.
///
/// Uses the Euclidean / PyTorch Wirtinger convention (`grad_z = dL/d(Re z) + i * dL/d(Im z)`).
/// Solves `A^H w = grad_x`, writes `grad_b = w` (if non-NULL), and writes
/// `grad_a_vals[p] = -w[row(p)] * conj(x[col(p)])` on the caller's raw CSC pattern (if non-NULL).
///
/// # Safety
/// `h` must be live; non-null buffers must be valid for `n` or `nnz` complex elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_lu_z_backward(
    h: *mut NativeLuZHandle,
    x: *const Z,
    grad_x: *const Z,
    grad_a_vals: *mut Z,
    grad_b: *mut Z,
) -> i32 {
    ffi_guard(|| {
        let mut s = unsafe { state(h)? };
        if !s.solver.is_factored() {
            return Err(err_not_factored("complex LU not factored"));
        }
        let n = s.solver.n();
        let raw_nnz = s.raw;
        let canon_nnz = s.solver.nnz();
        checked(grad_x, n)?;
        if !grad_b.is_null() {
            checked(grad_b, n)?;
        }
        let want_a = !grad_a_vals.is_null();
        if want_a {
            checked(x, n)?;
            if raw_nnz > 0 {
                checked(grad_a_vals, raw_nnz)?;
            }
        }
        let gx_copy: Vec<Z> = unsafe { std::slice::from_raw_parts(grad_x, n) }.to_vec();
        let x_copy = if want_a {
            Some(unsafe { std::slice::from_raw_parts(x, n) }.to_vec())
        } else {
            None
        };
        let mut ga_canon = if want_a {
            let mut v = Vec::new();
            v.try_reserve_exact(canon_nnz)
                .map_err(|_| err_oom("complex backward grad_a"))?;
            v.resize(canon_nnz, Z::ZERO);
            Some(v)
        } else {
            None
        };
        let mut gb_buf = Vec::new();
        gb_buf
            .try_reserve_exact(n)
            .map_err(|_| err_oom("complex backward grad_b"))?;
        gb_buf.resize(n, Z::ZERO);

        s.solver
            .backward_optional_into(
                x_copy.as_deref(),
                &gx_copy,
                ga_canon.as_deref_mut(),
                &mut gb_buf,
            )
            .map_err(error)?;

        if let Some(ga) = ga_canon
            && raw_nnz > 0
        {
            match &s.map {
                None => unsafe {
                    std::ptr::copy_nonoverlapping(ga.as_ptr(), grad_a_vals, raw_nnz);
                },
                Some(ValueMap::Permute(src_idx)) => unsafe {
                    for (canon_k, &raw_k) in src_idx.iter().enumerate() {
                        grad_a_vals.add(raw_k).write(ga[canon_k]);
                    }
                },
                Some(ValueMap::Accumulate { dst_ptr, src_idx }) => unsafe {
                    for (canon_k, w) in dst_ptr.windows(2).enumerate() {
                        let g = ga[canon_k];
                        for &raw_k in &src_idx[w[0]..w[1]] {
                            grad_a_vals.add(raw_k).write(g);
                        }
                    }
                },
            }
        }
        if !grad_b.is_null() {
            unsafe {
                std::ptr::copy_nonoverlapping(gb_buf.as_ptr(), grad_b, n);
            }
        }
        Ok(())
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_lu_z_stats(
    h: *const NativeLuZHandle,
    out: *mut NativeLuStats,
) -> i32 {
    ffi_guard(|| {
        checked(out, 1)?;
        let s = unsafe { state(h)? };
        unsafe { *out = stats_to_c(s.solver.stats(), s.solver.n(), s.solver.nnz(), 0., 0., 0.) };
        Ok(())
    })
}
/// Report the precision of the current complex factorization.
///
/// # Safety
/// A non-null handle must remain live during the call. A non-null output
/// must be valid and writable for one aligned i32 outside the handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_lu_z_factor_precision(
    h: *const NativeLuZHandle,
    out: *mut i32,
) -> i32 {
    ffi_guard(|| {
        checked(out, 1)?;
        let s = unsafe { state(h)? };
        unsafe { *out = actual_precision(s.solver.stats(), s.solver.is_factored()) };
        Ok(())
    })
}
unsafe fn extract(h: *const NativeLuZHandle) -> FfiResult<(Matrix, Matrix)> {
    let s = unsafe { state(h)? };
    if !s.solver.is_factored() {
        return Err(err_not_factored("complex LU not factored"));
    }
    s.solver.extract_lu_csc().ok_or_else(|| {
        (
            NATIVE_LU_ERR_NOT_SUPPORTED,
            "BTF extraction unsupported".into(),
        )
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_lu_z_extract_lu_dims(
    h: *const NativeLuZHandle,
    n: *mut i64,
    l: *mut i64,
    u: *mut i64,
) -> i32 {
    ffi_guard(|| {
        checked(n, 1)?;
        checked(l, 1)?;
        checked(u, 1)?;
        let (a, b) = unsafe { extract(h)? };
        unsafe {
            n.write(usize_to_i64_sat(a.n()));
            l.write(usize_to_i64_sat(a.nnz()));
            u.write(usize_to_i64_sat(b.nnz()));
        };
        Ok(())
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_lu_z_extract_lu_csc(
    h: *const NativeLuZHandle,
    lp: *mut i64,
    lr: *mut i64,
    lv: *mut Z,
    up: *mut i64,
    ur: *mut i64,
    uv: *mut Z,
) -> i32 {
    ffi_guard(|| {
        checked(lp, 1)?;
        checked(up, 1)?;
        let (l, u) = unsafe { extract(h)? };
        let outputs = [(&l, lp, lr, lv), (&u, up, ur, uv)];
        for (m, p, r, v) in outputs {
            checked(p, m.n() + 1)?;
            if m.nnz() != 0 {
                checked(r, m.nnz())?;
                checked(v, m.nnz())?;
            }
        }
        for (m, p, r, v) in outputs {
            unsafe {
                for (i, &j) in m.col_ptr.iter().enumerate() {
                    p.add(i).write(usize_to_i64_sat(j));
                }
                for (i, &j) in m.row_idx.iter().enumerate() {
                    r.add(i).write(usize_to_i64_sat(j));
                }
                if m.nnz() != 0 {
                    std::ptr::copy_nonoverlapping(m.values.as_ptr(), v, m.nnz());
                }
            }
        }
        Ok(())
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_lu_z_free(h: *mut NativeLuZHandle) {
    if !h.is_null() && h.is_aligned() {
        // Releasing an owner must not clear a preceding failure diagnostic.
        let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
            drop(Box::from_raw(h));
        }));
    }
}
