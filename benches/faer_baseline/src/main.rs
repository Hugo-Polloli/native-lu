use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::panic::{self, AssertUnwindSafe};
use std::path::Path;
use std::time::Instant;

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::lu::partial_pivoting::factor::PartialPivLuParams;
use faer::sparse::linalg::lu::{LuSymbolicParams, NumericLu, factorize_symbolic_lu};
use faer::sparse::{SparseColMat, SymbolicSparseColMat};
use faer::{Conj, Mat, Par, Spec};

struct CliConfig {
    mtx_path: String,
    threads: usize,
    repeats: usize,
    warmup: usize,
    refactor_iters: usize,
    adaptive_sec: f64,
    dump_x: Option<String>,
}

struct GeneralCsc {
    n: usize,
    col_ptr: Vec<usize>,
    row_idx: Vec<usize>,
    values: Vec<f64>,
}

impl GeneralCsc {
    fn nnz(&self) -> usize {
        self.values.len()
    }

    fn spmv(&self, x: &[f64], y: &mut [f64]) {
        y.fill(0.0);
        for j in 0..self.n {
            let xj = x[j];
            let start = self.col_ptr[j];
            let end = self.col_ptr[j + 1];
            for idx in start..end {
                y[self.row_idx[idx]] += self.values[idx] * xj;
            }
        }
    }

    fn inf_norm(&self) -> f64 {
        let mut row_sums = vec![0.0f64; self.n];
        for j in 0..self.n {
            let start = self.col_ptr[j];
            let end = self.col_ptr[j + 1];
            for idx in start..end {
                row_sums[self.row_idx[idx]] += self.values[idx].abs();
            }
        }
        row_sums.into_iter().fold(0.0f64, f64::max)
    }

    fn to_faer(&self) -> SparseColMat<usize, f64> {
        let sym = SymbolicSparseColMat::new_checked(
            self.n,
            self.n,
            self.col_ptr.clone(),
            None,
            self.row_idx.clone(),
        );
        SparseColMat::new(sym, self.values.clone())
    }
}

fn load_mtx_general(path: &Path) -> Result<GeneralCsc, String> {
    let file = File::open(path).map_err(|e| format!("failed to open {}: {}", path.display(), e))?;
    let mut reader = BufReader::with_capacity(1 << 20, file);
    let mut line = String::new();

    if reader
        .read_line(&mut line)
        .map_err(|e| format!("read header failed: {}", e))?
        == 0
    {
        return Err("empty mtx file".to_string());
    }

    let header_tokens: Vec<String> = line
        .split_whitespace()
        .map(|s| s.to_ascii_lowercase())
        .collect();
    if header_tokens.len() < 5 || header_tokens[0] != "%%matrixmarket" {
        return Err(format!("invalid MatrixMarket header: {}", line.trim()));
    }
    if header_tokens[1] != "matrix" || header_tokens[2] != "coordinate" {
        return Err(format!(
            "unsupported MatrixMarket format (only matrix coordinate supported): {}",
            line.trim()
        ));
    }

    let field = header_tokens[3].as_str();
    if field == "complex" {
        return Err("complex MatrixMarket matrices are not supported".to_string());
    }
    let is_pattern = field == "pattern";
    let symmetry = header_tokens[4].as_str();
    let is_symmetric = symmetry == "symmetric";
    let is_skew = symmetry == "skew-symmetric";
    if symmetry != "general" && !is_symmetric && !is_skew {
        return Err(format!("unsupported MatrixMarket symmetry '{}'", symmetry));
    }

    let (nrows, ncols, nnz_declared) = loop {
        line.clear();
        let nread = reader
            .read_line(&mut line)
            .map_err(|e| format!("read dimensions failed: {}", e))?;
        if nread == 0 {
            return Err("unexpected EOF before matrix dimensions".to_string());
        }
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('%') {
            continue;
        }
        let mut it = trimmed.split_whitespace();
        let r: usize = it
            .next()
            .ok_or("missing nrows")?
            .parse()
            .map_err(|e| format!("bad nrows: {}", e))?;
        let c: usize = it
            .next()
            .ok_or("missing ncols")?
            .parse()
            .map_err(|e| format!("bad ncols: {}", e))?;
        let nz: usize = it
            .next()
            .ok_or("missing nnz")?
            .parse()
            .map_err(|e| format!("bad nnz: {}", e))?;
        break (r, c, nz);
    };

    if nrows != ncols {
        return Err(format!("matrix must be square, got {}x{}", nrows, ncols));
    }
    let n = nrows;

    let cap = if is_symmetric || is_skew {
        nnz_declared.saturating_mul(2)
    } else {
        nnz_declared
    };
    let mut raw_entries: Vec<(usize, usize, f64)> = Vec::with_capacity(cap);

    loop {
        line.clear();
        let nread = reader
            .read_line(&mut line)
            .map_err(|e| format!("read entry failed: {}", e))?;
        if nread == 0 {
            break;
        }
        let bytes = line.as_bytes();
        let mut p = 0usize;
        while p < bytes.len() && bytes[p].is_ascii_whitespace() {
            p += 1;
        }
        if p == bytes.len() || bytes[p] == b'%' {
            continue;
        }

        let mut it = line[p..].split_whitespace();
        let r_1: usize = it
            .next()
            .ok_or("missing row index")?
            .parse()
            .map_err(|e| format!("bad row index: {}", e))?;
        let c_1: usize = it
            .next()
            .ok_or("missing col index")?
            .parse()
            .map_err(|e| format!("bad col index: {}", e))?;
        if r_1 == 0 || c_1 == 0 || r_1 > n || c_1 > n {
            return Err(format!("index out of bounds: ({}, {}) for n={}", r_1, c_1, n));
        }
        let r = r_1 - 1;
        let c = c_1 - 1;
        let val = if is_pattern {
            1.0
        } else {
            let v: f64 = it
                .next()
                .ok_or("missing value")?
                .parse()
                .map_err(|e| format!("bad value: {}", e))?;
            if !v.is_finite() {
                return Err(format!("non-finite entry at ({}, {}): {}", r_1, c_1, v));
            }
            v
        };

        raw_entries.push((r, c, val));
        if r != c {
            if is_symmetric {
                raw_entries.push((c, r, val));
            } else if is_skew {
                raw_entries.push((c, r, -val));
            }
        }
    }

    let mut col_counts = vec![0usize; n];
    for &(_, c, _) in &raw_entries {
        col_counts[c] += 1;
    }

    let mut col_ptr = vec![0usize; n + 1];
    for j in 0..n {
        col_ptr[j + 1] = col_ptr[j] + col_counts[j];
    }
    let total = col_ptr[n];
    let mut bucket_rows = vec![0usize; total];
    let mut bucket_vals = vec![0.0f64; total];
    let mut cursor = col_ptr[..n].to_vec();

    for &(r, c, v) in &raw_entries {
        let pos = cursor[c];
        bucket_rows[pos] = r;
        bucket_vals[pos] = v;
        cursor[c] = pos + 1;
    }

    let mut out_col_ptr = vec![0usize; n + 1];
    let mut out_row_idx = Vec::with_capacity(total);
    let mut out_values = Vec::with_capacity(total);
    let mut col_buf: Vec<(usize, f64)> = Vec::new();

    for j in 0..n {
        let start = col_ptr[j];
        let end = col_ptr[j + 1];
        col_buf.clear();
        col_buf.reserve(end - start);
        for k in start..end {
            col_buf.push((bucket_rows[k], bucket_vals[k]));
        }
        col_buf.sort_unstable_by_key(|&(row, _)| row);

        let mut i = 0;
        while i < col_buf.len() {
            let row = col_buf[i].0;
            let mut sum = col_buf[i].1;
            i += 1;
            while i < col_buf.len() && col_buf[i].0 == row {
                sum += col_buf[i].1;
                i += 1;
            }
            out_row_idx.push(row);
            out_values.push(sum);
        }
        out_col_ptr[j + 1] = out_row_idx.len();
    }

    Ok(GeneralCsc {
        n,
        col_ptr: out_col_ptr,
        row_idx: out_row_idx,
        values: out_values,
    })
}

fn median(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    let m = vals.len();
    if m == 0 {
        0.0
    } else if m % 2 == 1 {
        vals[m / 2]
    } else {
        0.5 * (vals[m / 2 - 1] + vals[m / 2])
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn fmt_opt_f64(v: Option<f64>) -> String {
    match v {
        Some(x) if x.is_finite() => format!("{:.6e}", x),
        _ => "null".to_string(),
    }
}

struct RunResult {
    matrix: String,
    threads: usize,
    n: usize,
    nnz_a: usize,
    analyze_ms: f64,
    factor_ms: f64,
    refactor_ms: Option<f64>,
    refactor_iters: usize,
    solve_ms: f64,
    total_ms: f64,
    backward_error: Option<f64>,
    rel_err: Option<f64>,
    status: &'static str,
    error: Option<String>,
}

fn print_json(r: &RunResult) {
    let err_json = match &r.error {
        Some(msg) => format!("\"{}\"", json_escape(msg)),
        None => "\"\"".to_string(),
    };
    let ref_json = match r.refactor_ms {
        Some(v) if v.is_finite() => format!("{:.3}", v),
        _ => "null".to_string(),
    };
    println!(
        "{{\"solver\":\"faer_{}t\",\"matrix\":\"{}\",\"threads\":{},\"n\":{},\"nnz_a\":{},\"analyze_ms\":{:.3},\"factor_ms\":{:.3},\"refactor_ms\":{},\"refactor_iters\":{},\"solve_ms\":{:.3},\"total_ms\":{:.3},\"backward_error\":{},\"rel_err\":{},\"status\":\"{}\",\"error\":{}}}",
        r.threads,
        json_escape(&r.matrix),
        r.threads,
        r.n,
        r.nnz_a,
        r.analyze_ms,
        r.factor_ms,
        ref_json,
        r.refactor_iters,
        r.solve_ms,
        r.total_ms,
        fmt_opt_f64(r.backward_error),
        fmt_opt_f64(r.rel_err),
        r.status,
        err_json,
    );
}

fn parse_args() -> Result<CliConfig, String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        return Err(
            "Usage: faer_baseline [--mtx] <matrix.mtx> [--threads N] [--repeats R] [--warmup W] [--refactor-iters K] [--adaptive-sec S] [--dump-x path.bin] [--json]"
                .to_string(),
        );
    }

    let mut mtx_path: Option<String> = None;
    let mut threads = 8usize;
    let mut repeats = 3usize;
    let mut warmup = 1usize;
    let mut refactor_iters = 3usize;
    let mut adaptive_sec = 5.0f64;
    let mut dump_x: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--mtx" | "--matrix" | "-m" => {
                i += 1;
                mtx_path = Some(args.get(i).ok_or("missing value for --mtx")?.clone());
            }
            "--threads" | "-t" => {
                i += 1;
                threads = args
                    .get(i)
                    .ok_or("missing value for --threads")?
                    .parse::<usize>()
                    .map_err(|e| format!("bad --threads: {}", e))?
                    .max(1);
            }
            "--repeats" | "-r" => {
                i += 1;
                repeats = args
                    .get(i)
                    .ok_or("missing value for --repeats")?
                    .parse::<usize>()
                    .map_err(|e| format!("bad --repeats: {}", e))?
                    .max(1);
            }
            "--warmup" | "-w" => {
                i += 1;
                warmup = args
                    .get(i)
                    .ok_or("missing value for --warmup")?
                    .parse::<usize>()
                    .map_err(|e| format!("bad --warmup: {}", e))?;
            }
            "--refactor-iters" => {
                i += 1;
                refactor_iters = args
                    .get(i)
                    .ok_or("missing value for --refactor-iters")?
                    .parse::<usize>()
                    .map_err(|e| format!("bad --refactor-iters: {}", e))?;
            }
            "--adaptive-sec" => {
                i += 1;
                adaptive_sec = args
                    .get(i)
                    .ok_or("missing value for --adaptive-sec")?
                    .parse::<f64>()
                    .map_err(|e| format!("bad --adaptive-sec: {}", e))?;
            }
            "--dump-x" => {
                i += 1;
                dump_x = Some(args.get(i).ok_or("missing value for --dump-x")?.clone());
            }
            "--json" => {}
            other => {
                if other.starts_with('-') {
                    return Err(format!("unknown flag '{}'", other));
                }
                if mtx_path.is_none() {
                    mtx_path = Some(other.to_string());
                } else {
                    return Err(format!("unexpected positional arg '{}'", other));
                }
            }
        }
        i += 1;
    }

    Ok(CliConfig {
        mtx_path: mtx_path.ok_or("missing matrix .mtx path")?,
        threads,
        repeats,
        warmup,
        refactor_iters,
        adaptive_sec,
        dump_x,
    })
}

fn run_benchmark(cfg: &CliConfig) -> RunResult {
    let path = Path::new(&cfg.mtx_path);
    let matrix_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string();

    let mat = match load_mtx_general(path) {
        Ok(m) => m,
        Err(msg) => {
            return RunResult {
                matrix: matrix_name,
                threads: cfg.threads,
                n: 0,
                nnz_a: 0,
                analyze_ms: 0.0,
                factor_ms: 0.0,
                refactor_ms: None,
                refactor_iters: 0,
                solve_ms: 0.0,
                total_ms: 0.0,
                backward_error: None,
                rel_err: None,
                status: "error",
                error: Some(msg),
            };
        }
    };

    let n = mat.n;
    let nnz_a = mat.nnz();
    let faer_mat = mat.to_faer();

    // Shared exact deterministic RHS: x_true[i] = sin(0.7 * i + 1.0) + 0.5 * cos(0.3 * i)
    let x_true: Vec<f64> = (0..n)
        .map(|i| {
            let fi = i as f64;
            (0.7 * fi + 1.0).sin() + 0.5 * (0.3 * fi).cos()
        })
        .collect();
    let mut b = vec![0.0f64; n];
    mat.spmv(&x_true, &mut b);

    let a_inf = mat.inf_norm();
    let b_inf = b.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
    let x_true_inf = x_true.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));

    let par = if cfg.threads <= 1 {
        Par::Seq
    } else {
        Par::rayon(cfg.threads)
    };

    let mut sym_times = Vec::with_capacity(cfg.repeats);
    let mut fac_times = Vec::with_capacity(cfg.repeats);
    let mut slv_times = Vec::with_capacity(cfg.repeats);
    let mut ref_times = Vec::new();
    let mut last_x = vec![0.0f64; n];
    let mut effective_repeats = cfg.repeats;

    let mut iter_idx = 0usize;
    while iter_idx < cfg.warmup + effective_repeats {
        let is_warmup = iter_idx < cfg.warmup;
        let is_last = !is_warmup && (iter_idx + 1 == cfg.warmup + effective_repeats);
        let do_refactor = is_last && cfg.refactor_iters > 0;

        let iter_res = panic::catch_unwind(AssertUnwindSafe(
            || -> Result<(f64, f64, f64, Vec<f64>, Vec<f64>), String> {
                let t_sym = Instant::now();
                let symbolic =
                    factorize_symbolic_lu(faer_mat.symbolic(), LuSymbolicParams::default())
                        .map_err(|e| format!("symbolic LU failed: {:?}", e))?;
                let sym_ms = t_sym.elapsed().as_secs_f64() * 1e3;

                let fac_req = symbolic
                    .factorize_numeric_lu_scratch::<f64>(par, Spec::<PartialPivLuParams, f64>::default());
                let mut fac_mem = MemBuffer::try_new(fac_req)
                    .map_err(|_| "out of memory allocating numeric LU scratch".to_string())?;
                let mut numeric = NumericLu::<usize, f64>::new();

                let t_fac = Instant::now();
                let lu = symbolic
                    .factorize_numeric_lu(
                        &mut numeric,
                        faer_mat.as_ref(),
                        par,
                        MemStack::new(&mut fac_mem),
                        Spec::<PartialPivLuParams, f64>::default(),
                    )
                    .map_err(|e| format!("numeric LU failed: {:?}", e))?;
                let fac_ms = t_fac.elapsed().as_secs_f64() * 1e3;

                let mut rhs = Mat::<f64>::from_fn(n, 1, |i, _| b[i]);
                let slv_req = symbolic.solve_in_place_scratch::<f64>(1, par);
                let mut slv_mem = MemBuffer::try_new(slv_req)
                    .map_err(|_| "out of memory allocating solve scratch".to_string())?;

                let t_slv = Instant::now();
                lu.solve_in_place_with_conj(
                    Conj::No,
                    rhs.as_mut(),
                    par,
                    MemStack::new(&mut slv_mem),
                );
                let slv_ms = t_slv.elapsed().as_secs_f64() * 1e3;

                let x_out: Vec<f64> = (0..n).map(|i| rhs[(i, 0)]).collect();
                let _ = lu;

                let mut r_times = Vec::new();
                if do_refactor {
                    let k_iters = if fac_ms > 2000.0 {
                        1
                    } else {
                        cfg.refactor_iters
                    };
                    for _ in 0..k_iters {
                        let t_ref = Instant::now();
                        let _lu_ref = symbolic
                            .factorize_numeric_lu(
                                &mut numeric,
                                faer_mat.as_ref(),
                                par,
                                MemStack::new(&mut fac_mem),
                                Spec::<PartialPivLuParams, f64>::default(),
                            )
                            .map_err(|e| format!("refactor LU failed: {:?}", e))?;
                        r_times.push(t_ref.elapsed().as_secs_f64() * 1e3);
                    }
                }

                Ok((sym_ms, fac_ms, slv_ms, r_times, x_out))
            },
        ));

        match iter_res {
            Ok(Ok((sym_ms, fac_ms, slv_ms, r_times, x_out))) => {
                if is_warmup {
                    if (sym_ms + fac_ms + slv_ms) > cfg.adaptive_sec * 1e3 {
                        effective_repeats = 1;
                    }
                } else {
                    sym_times.push(sym_ms);
                    fac_times.push(fac_ms);
                    slv_times.push(slv_ms);
                    if !r_times.is_empty() {
                        ref_times = r_times;
                    }
                    last_x = x_out;
                }
            }
            Ok(Err(msg)) => {
                return RunResult {
                    matrix: matrix_name,
                    threads: cfg.threads,
                    n,
                    nnz_a,
                    analyze_ms: 0.0,
                    factor_ms: 0.0,
                    refactor_ms: None,
                    refactor_iters: 0,
                    solve_ms: 0.0,
                    total_ms: 0.0,
                    backward_error: None,
                    rel_err: None,
                    status: "numeric_failure",
                    error: Some(msg),
                };
            }
            Err(_) => {
                return RunResult {
                    matrix: matrix_name,
                    threads: cfg.threads,
                    n,
                    nnz_a,
                    analyze_ms: 0.0,
                    factor_ms: 0.0,
                    refactor_ms: None,
                    refactor_iters: 0,
                    solve_ms: 0.0,
                    total_ms: 0.0,
                    backward_error: None,
                    rel_err: None,
                    status: "panic",
                    error: Some("faer panicked during sparse LU".to_string()),
                };
            }
        }
        iter_idx += 1;
    }

    if let Some(dump_path) = &cfg.dump_x {
        if let Ok(mut f) = File::create(dump_path) {
            let mut bytes = Vec::with_capacity(last_x.len() * 8);
            for &v in &last_x {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            let _ = f.write_all(&bytes);
        }
    }

    let analyze_ms = median(&mut sym_times);
    let factor_ms = median(&mut fac_times);
    let solve_ms = median(&mut slv_times);
    let total_ms = analyze_ms + factor_ms + solve_ms;
    let refactor_ms = if ref_times.is_empty() {
        None
    } else {
        Some(median(&mut ref_times))
    };

    if !last_x.iter().all(|v| v.is_finite()) {
        return RunResult {
            matrix: matrix_name,
            threads: cfg.threads,
            n,
            nnz_a,
            analyze_ms,
            factor_ms,
            refactor_ms,
            refactor_iters: ref_times.len(),
            solve_ms,
            total_ms,
            backward_error: None,
            rel_err: None,
            status: "non_finite",
            error: Some("non-finite entries in solution vector".to_string()),
        };
    }

    let mut ax = vec![0.0f64; n];
    mat.spmv(&last_x, &mut ax);
    let mut res_inf = 0.0f64;
    let mut x_inf = 0.0f64;
    let mut err_inf = 0.0f64;
    for i in 0..n {
        res_inf = res_inf.max((ax[i] - b[i]).abs());
        x_inf = x_inf.max(last_x[i].abs());
        err_inf = err_inf.max((last_x[i] - x_true[i]).abs());
    }
    let denom = a_inf * x_inf + b_inf;
    let berr = if denom > 0.0 {
        res_inf / denom
    } else if res_inf == 0.0 {
        0.0
    } else {
        f64::INFINITY
    };
    let rel_err = if x_true_inf > 0.0 {
        err_inf / x_true_inf
    } else {
        err_inf
    };

    RunResult {
        matrix: matrix_name,
        threads: cfg.threads,
        n,
        nnz_a,
        analyze_ms,
        factor_ms,
        refactor_ms,
        refactor_iters: ref_times.len(),
        solve_ms,
        total_ms,
        backward_error: Some(berr),
        rel_err: Some(rel_err),
        status: if berr.is_finite() { "ok" } else { "non_finite" },
        error: None,
    }
}

fn main() {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("{}", msg);
            std::process::exit(2);
        }
    };
    let res = run_benchmark(&cfg);
    print_json(&res);
}
