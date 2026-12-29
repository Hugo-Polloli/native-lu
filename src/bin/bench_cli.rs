//! Standalone benchmark and verification CLI binary (`native-lu-bench`).
//!
//! Usage:
//!   native-lu-bench --mtx <path.mtx> [--threads N] [--precision fp64|fp32]
//!                   [--ordering auto|colamd|amd|nd|natural]
//!                   [--btf auto|force|off] [--scaling auto|mc64|ruiz|mc64_ruiz|none]
//!                   [--warmup W] [--repeats R] [--refactor-iters K]
//!                   [--rhs <b.bin>] [--dump-x <x.bin>] [--json]

use std::env;
use std::fs::{self, File};
use std::io::Write;
use std::path::PathBuf;
use std::process;
use std::time::Instant;

use native_lu::ffi::c_api::{
    NATIVE_LU_SIMD_AVX2, NATIVE_LU_SIMD_AVX512, NATIVE_LU_SIMD_NEON, detect_simd_level,
};
use native_lu::{
    BtfMode, CscMatrix, LuOptions, LuSolver, OrderingStrategy, PrecisionMode, ScalingMode,
};

struct CliArgs {
    mtx_path: PathBuf,
    threads: usize,
    precision: PrecisionMode,
    ordering: OrderingStrategy,
    btf: BtfMode,
    scaling: ScalingMode,
    pivot_tol: f64,
    small_pivot_tol: f64,
    ir_max_iters: usize,
    ir_tol: f64,
    supernode_relax: usize,
    use_gmres_ir: bool,
    warmup: usize,
    repeats: usize,
    refactor_iters: usize,
    rhs_path: Option<PathBuf>,
    dump_x_path: Option<PathBuf>,
    json: bool,
}

fn print_usage() {
    eprintln!(
        "Usage: native-lu-bench [--mtx] <path.mtx> [OPTIONS]\n\
         \n\
         Options:\n\
           --mtx <path.mtx>                   Input Matrix Market file\n\
           --threads <N>                      Worker thread count (0 = auto)\n\
           --precision <fp64|fp32>            Precision mode (default: fp64)\n\
           --ordering <auto|colamd|amd|nd|natural>\n\
                                              Fill-reducing ordering (default: auto)\n\
           --btf <auto|force|off>             BTF decomposition policy (default: auto)\n\
           --scaling <auto|mc64|ruiz|mc64_ruiz|none>\n\
                                              Matching/equilibration mode (default: auto)\n\
           --pivot-tol <U>                    Threshold pivoting u in (0, 1] (default: 0.1)\n\
           --small-pivot-tol <EPS>            Small-pivot perturbation >= 0 (default: 0.0 = strict)\n\
           --ir-iters <K>                     Max iterative refinement steps (default: 5)\n\
           --ir-tol <TOL>                     IR backward error tolerance (default: 1e-12)\n\
           --relax <M>                        Supernode amalgamation threshold (default: 16)\n\
           --no-gmres-ir                      Disable GMRES-IR fallback\n\
           --warmup <W>                       Warmup iterations before timing (default: 1)\n\
           --repeats <R>                      Timed repeats for median (default: 3)\n\
           --refactor-iters <K>               Timed refactor_values iterations (default: 0)\n\
           --rhs <path.bin>                   Little-endian f64 RHS (pairs for complex)\n\
           --dump-x <path.bin>                Little-endian f64 solution (pairs for complex)\n\
           --json                             Emit single JSON object to stdout\n\
           -h, --help                         Show this help message"
    );
}

fn parse_args() -> Result<CliArgs, String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        return Err("missing required --mtx <path.mtx> argument".into());
    }

    let defaults = LuOptions::default();
    let mut mtx_path: Option<PathBuf> = None;
    let mut threads: usize = defaults.num_threads;
    let mut precision = defaults.precision;
    let mut ordering = defaults.ordering;
    let mut btf = defaults.btf;
    let mut scaling = defaults.scaling;
    let mut pivot_tol = defaults.pivot_tol;
    let mut small_pivot_tol = defaults.small_pivot_tol;
    let mut ir_max_iters = defaults.ir_max_iters;
    let mut ir_tol = defaults.ir_tol;
    let mut supernode_relax = defaults.supernode_relax;
    let mut use_gmres_ir = defaults.use_gmres_ir;
    let mut warmup: usize = 1;
    let mut repeats: usize = 3;
    let mut refactor_iters: usize = 0;
    let mut rhs_path: Option<PathBuf> = None;
    let mut dump_x_path: Option<PathBuf> = None;
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-h" | "--help" => {
                print_usage();
                process::exit(0);
            }
            "--mtx" | "--matrix" => {
                i += 1;
                let v = args.get(i).ok_or("--mtx requires a file path")?;
                mtx_path = Some(PathBuf::from(v));
            }
            "--threads" | "-t" => {
                i += 1;
                let v = args.get(i).ok_or("--threads requires an integer value")?;
                threads = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --threads value: {v}"))?;
            }
            "--precision" => {
                i += 1;
                let v = args.get(i).ok_or("--precision requires a value")?;
                precision = match v.to_ascii_lowercase().as_str() {
                    "fp64" | "f64" => PrecisionMode::Fp64,
                    "fp32" | "f32" | "fp32ir" | "fp32_ir" => PrecisionMode::Fp32Ir,
                    _ => return Err(format!("invalid --precision value: {v}")),
                };
            }
            "--ordering" => {
                i += 1;
                let v = args.get(i).ok_or("--ordering requires a value")?;
                ordering = match v.to_ascii_lowercase().as_str() {
                    "auto" => OrderingStrategy::Auto,
                    "colamd" => OrderingStrategy::Colamd,
                    "amd" | "amd_aat" | "mmd_at_plus_a" => OrderingStrategy::AmdAat,
                    "nd" | "nested_dissection" | "metis" => OrderingStrategy::NestedDissection,
                    "natural" => OrderingStrategy::Natural,
                    _ => return Err(format!("invalid --ordering value: {v}")),
                };
            }
            "--btf" => {
                i += 1;
                let v = args.get(i).ok_or("--btf requires a value")?;
                btf = match v.to_ascii_lowercase().as_str() {
                    "auto" => BtfMode::Auto,
                    "force" | "on" | "true" => BtfMode::Force,
                    "off" | "none" | "false" => BtfMode::Off,
                    _ => return Err(format!("invalid --btf value: {v}")),
                };
            }
            "--scaling" => {
                i += 1;
                let v = args.get(i).ok_or("--scaling requires a value")?;
                scaling = match v.to_ascii_lowercase().as_str() {
                    "auto" => ScalingMode::Auto,
                    "mc64" => ScalingMode::Mc64,
                    "ruiz" => ScalingMode::Ruiz,
                    "mc64_ruiz" | "mc64+ruiz" | "mc64thenruiz" => ScalingMode::Mc64ThenRuiz,
                    "none" | "off" => ScalingMode::None,
                    _ => return Err(format!("invalid --scaling value: {v}")),
                };
            }
            "--pivot-tol" | "--threshold" => {
                i += 1;
                let v = args.get(i).ok_or("--pivot-tol requires a float value")?;
                pivot_tol = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --pivot-tol value: {v}"))?;
            }
            "--small-pivot-tol" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--small-pivot-tol requires a float value")?;
                small_pivot_tol = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --small-pivot-tol value: {v}"))?;
            }
            "--ir-iters" | "--ir-steps" => {
                i += 1;
                let v = args.get(i).ok_or("--ir-iters requires an integer value")?;
                ir_max_iters = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --ir-iters value: {v}"))?;
            }
            "--ir-tol" => {
                i += 1;
                let v = args.get(i).ok_or("--ir-tol requires a float value")?;
                ir_tol = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --ir-tol value: {v}"))?;
            }
            "--relax" | "--nemin" => {
                i += 1;
                let v = args.get(i).ok_or("--relax requires an integer value")?;
                supernode_relax = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --relax value: {v}"))?;
            }
            "--no-gmres-ir" => {
                use_gmres_ir = false;
            }
            "--warmup" => {
                i += 1;
                let v = args.get(i).ok_or("--warmup requires an integer value")?;
                warmup = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --warmup value: {v}"))?;
            }
            "--repeats" => {
                i += 1;
                let v = args.get(i).ok_or("--repeats requires an integer value")?;
                repeats = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --repeats value: {v}"))?;
                if repeats == 0 {
                    return Err("--repeats must be >= 1".into());
                }
            }
            "--refactor-iters" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--refactor-iters requires an integer value")?;
                refactor_iters = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --refactor-iters value: {v}"))?;
            }
            "--rhs" => {
                i += 1;
                let v = args.get(i).ok_or("--rhs requires a file path")?;
                rhs_path = Some(PathBuf::from(v));
            }
            "--dump-x" | "--save-x" => {
                i += 1;
                let v = args.get(i).ok_or("--dump-x requires a file path")?;
                dump_x_path = Some(PathBuf::from(v));
            }
            "--json" => {
                json = true;
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option: {other}"));
            }
            path_str => {
                if mtx_path.is_some() {
                    return Err(format!("unexpected positional argument: {path_str}"));
                }
                mtx_path = Some(PathBuf::from(path_str));
            }
        }
        i += 1;
    }

    let mtx_path = mtx_path.ok_or("missing required --mtx <path.mtx> argument")?;
    Ok(CliArgs {
        mtx_path,
        threads,
        precision,
        ordering,
        btf,
        scaling,
        pivot_tol,
        small_pivot_tol,
        ir_max_iters,
        ir_tol,
        supernode_relax,
        use_gmres_ir,
        warmup,
        repeats,
        refactor_iters,
        rhs_path,
        dump_x_path,
        json,
    })
}

fn simd_name() -> &'static str {
    match detect_simd_level() {
        NATIVE_LU_SIMD_AVX512 => "avx512",
        NATIVE_LU_SIMD_AVX2 => "avx2",
        NATIVE_LU_SIMD_NEON => "neon",
        _ => "scalar",
    }
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    let len = values.len();
    if len == 0 {
        0.0
    } else if len % 2 == 1 {
        values[len / 2]
    } else {
        0.5 * (values[len / 2 - 1] + values[len / 2])
    }
}

fn json_f64(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.6e}")
    } else {
        "null".to_string()
    }
}

fn json_ms(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.3}")
    } else {
        "null".to_string()
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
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
    out.push('"');
    out
}

fn read_f64_bin(path: &PathBuf, expected_len: usize) -> Result<Vec<f64>, String> {
    let bytes = fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let expected_bytes = expected_len * 8;
    if bytes.len() != expected_bytes {
        return Err(format!(
            "RHS file {} has {} bytes, expected {} (n={expected_len} * 8)",
            path.display(),
            bytes.len(),
            expected_bytes
        ));
    }
    let mut out = Vec::with_capacity(expected_len);
    for chunk in bytes.chunks_exact(8) {
        out.push(f64::from_le_bytes(chunk.try_into().unwrap()));
    }
    Ok(out)
}

fn write_f64_bin(path: &PathBuf, values: &[f64]) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create directory {}: {e}", parent.display()))?;
    }
    let mut file =
        File::create(path).map_err(|e| format!("failed to create {}: {e}", path.display()))?;
    let mut buf = Vec::with_capacity(values.len() * 8);
    for &v in values {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    file.write_all(&buf)
        .map_err(|e| format!("failed to write {}: {e}", path.display()))?;
    Ok(())
}

fn fail_and_exit(cli: &CliArgs, n: usize, nnz_a: usize, effective_threads: usize, msg: &str) -> ! {
    if cli.json {
        let matrix_str = cli.mtx_path.to_string_lossy();
        let status = if msg.to_ascii_lowercase().contains("singular") {
            "singular"
        } else {
            "error"
        };
        println!(
            "{{\
             \"matrix\":{},\
             \"n\":{},\
             \"nnz_a\":{},\
             \"simd\":{},\
             \"threads\":{},\
             \"precision\":{},\
             \"precision_used\":{},\
             \"ordering\":{},\
             \"btf\":{},\
             \"scaling\":{},\
             \"status\":{},\
             \"error\":{}\
             }}",
            json_escape(&matrix_str),
            n,
            nnz_a,
            json_escape(simd_name()),
            effective_threads,
            json_escape(cli.precision.as_str()),
            "null",
            json_escape(cli.ordering.as_str()),
            json_escape(cli.btf.as_str()),
            json_escape(cli.scaling.as_str()),
            json_escape(status),
            json_escape(msg),
        );
    }
    eprintln!("error: {msg}");
    process::exit(1);
}

fn read_z(path: &PathBuf, n: usize) -> Result<Vec<native_lu::C64>, String> {
    let v = read_f64_bin(path, n.checked_mul(2).ok_or("complex length overflow")?)?;
    Ok(v.chunks_exact(2)
        .map(|p| native_lu::C64::new(p[0], p[1]))
        .collect())
}
fn write_z(path: &PathBuf, x: &[native_lu::C64]) -> Result<(), String> {
    write_f64_bin(
        path,
        &x.iter().flat_map(|z| [z.re, z.im]).collect::<Vec<_>>(),
    )
}

// Monomorphize the identical timing and verification protocol for both types.
macro_rules! run_case {
    ($cli:expr, $opts:expr, $threads:expr, $matrix:ident, $solver:ident, $value:ty,
     $read:ident, $write:ident, $known:expr, $abs:ident) => {{
    let cli = &$cli;
    let effective_threads = $threads;
    let opts = $opts;
    let mat = match $matrix::from_mtx_file(&cli.mtx_path) {
        Ok(m) => m,
        Err(e) => fail_and_exit(
            cli,
            0,
            0,
            effective_threads,
            &format!("failed to load {}: {e}", cli.mtx_path.display()),
        ),
    };
    if !mat.is_square() {
        fail_and_exit(
            cli,
            mat.n_rows,
            mat.nnz(),
            effective_threads,
            &format!("matrix is not square: {}x{}", mat.n_rows, mat.n_cols),
        );
    }

    let n = mat.n_cols;
    let nnz_a = mat.nnz();

    // Exact deterministic RHS matching benches/verify_and_bench.py unless overridden by --rhs.
    let (x_true, b) = if let Some(ref rhs_path) = cli.rhs_path {
        let b_ext = match $read(rhs_path, n) {
            Ok(v) => v,
            Err(e) => fail_and_exit(cli, n, nnz_a, effective_threads, &e),
        };
        (None, b_ext)
    } else {
        let x_t: Vec<$value> = (0..n)
            .map(|i| {
                let fi = i as f64;
                ($known)(fi)
            })
            .collect();
        let mut rhs = vec![<$value>::default(); n];
        mat.spmv(&x_t, &mut rhs);
        (Some(x_t), rhs)
    };

    let a_inf = mat.inf_norm();

    let mut solver = $solver::new(opts);

    // Warmup passes
    for _ in 0..cli.warmup {
        if let Err(e) = solver.analyze(&mat) {
            fail_and_exit(cli, n, nnz_a, effective_threads, &format!("warmup analyze failed: {e}"));
        }
        if let Err(e) = solver.factor(&mat) {
            fail_and_exit(cli, n, nnz_a, effective_threads, &format!("warmup factor failed: {e}"));
        }
        if let Err(e) = solver.solve(&b) {
            fail_and_exit(cli, n, nnz_a, effective_threads, &format!("warmup solve failed: {e}"));
        }
    }

    // Timed analyze / factor / solve repeats
    let mut analyze_times = Vec::with_capacity(cli.repeats);
    let mut factor_times = Vec::with_capacity(cli.repeats);
    let mut solve_times = Vec::with_capacity(cli.repeats);
    let mut x_final = vec![<$value>::default(); n];

    for _ in 0..cli.repeats {
        let t_ana = Instant::now();
        if let Err(e) = solver.analyze(&mat) {
            fail_and_exit(cli, n, nnz_a, effective_threads, &format!("analyze failed: {e}"));
        }
        analyze_times.push(t_ana.elapsed().as_secs_f64() * 1e3);

        let t_fac = Instant::now();
        if let Err(e) = solver.factor(&mat) {
            fail_and_exit(cli, n, nnz_a, effective_threads, &format!("factor failed: {e}"));
        }
        factor_times.push(t_fac.elapsed().as_secs_f64() * 1e3);

        let t_slv = Instant::now();
        if let Err(e) = solver.solve_into(&b, &mut x_final) {
            fail_and_exit(cli, n, nnz_a, effective_threads, &format!("solve failed: {e}"));
        }
        solve_times.push(t_slv.elapsed().as_secs_f64() * 1e3);
    }

    // Capture initial timed solve stats BEFORE any optional post-refactor solve mutates them.
    let stats = solver.stats().clone();

    // Optional timed refactor_values iterations (keep initial x_final distinct from post-refactor x_refactor)
    let (refactor_ms, refactor_backward_error) = if cli.refactor_iters > 0 {
        let mut ref_times = Vec::with_capacity(cli.refactor_iters);
        for _ in 0..cli.refactor_iters {
            let t_ref = Instant::now();
            if let Err(e) = solver.refactor_values(&mat.values) {
                fail_and_exit(
                    cli,
                    n,
                    nnz_a,
                    effective_threads,
                    &format!("refactor_values failed: {e}"),
                );
            }
            ref_times.push(t_ref.elapsed().as_secs_f64() * 1e3);
        }
        // Re-solve after refactor into a distinct buffer so initial x_final is never overwritten,
        // while still verifying post-refactor numerical accuracy.
        let mut x_refactor = vec![<$value>::default(); n];
        if let Err(e) = solver.solve_into(&b, &mut x_refactor) {
            fail_and_exit(
                cli,
                n,
                nnz_a,
                effective_threads,
                &format!("post-refactor solve failed: {e}"),
            );
        }
        let ref_berr = mat.backward_error_with_norm(&x_refactor, &b, a_inf);
        if !ref_berr.is_finite() || x_refactor.iter().any(|v| !v.is_finite()) {
            fail_and_exit(
                cli,
                n,
                nnz_a,
                effective_threads,
                "numerical breakdown: post-refactor solve produced non-finite solution or backward error",
            );
        }
        (Some(median(&mut ref_times)), Some(ref_berr))
    } else {
        (None, None)
    };

    if let Some(ref dump_path) = cli.dump_x_path
        && let Err(e) = $write(dump_path, &x_final)
    {
        fail_and_exit(cli, n, nnz_a, effective_threads, &e);
    }

    let backward_error = mat.backward_error_with_norm(&x_final, &b, a_inf);
    if !backward_error.is_finite() || x_final.iter().any(|v| !v.is_finite()) {
        fail_and_exit(
            cli,
            n,
            nnz_a,
            effective_threads,
            "numerical breakdown: solve produced non-finite solution or backward error",
        );
    }

    let rel_err = match &x_true {
        Some(xt) => {
            let xt_inf = xt.iter().map(|x|x.$abs()).fold(0.,f64::max);
            let mut err_inf = 0.0f64;
            for i in 0..n {
                let d = (x_final[i] - xt[i]).$abs();
                if !d.is_finite() {
                    err_inf = f64::INFINITY;
                    break;
                }
                if d > err_inf {
                    err_inf = d;
                }
            }
            if !err_inf.is_finite() {
                f64::INFINITY
            } else if xt_inf > 0.0 {
                err_inf / xt_inf
            } else if err_inf == 0.0 {
                0.0
            } else {
                f64::INFINITY
            }
        }
        None => f64::NAN,
    };

    (n,nnz_a,stats,analyze_times,factor_times,solve_times,refactor_ms,
     refactor_backward_error,backward_error,rel_err)
    }};
}

fn main() {
    let cli = match parse_args() {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("error: {msg}");
            print_usage();
            process::exit(2);
        }
    };

    let effective_threads = if cli.threads == 0 {
        std::thread::available_parallelism()
            .map(|p| p.get().min(8))
            .unwrap_or(1)
    } else {
        cli.threads
    };

    let opts = LuOptions {
        pivot_tol: cli.pivot_tol,
        small_pivot_tol: cli.small_pivot_tol,
        ordering: cli.ordering,
        scaling: cli.scaling,
        btf: cli.btf,
        precision: cli.precision,
        num_threads: cli.threads,
        ir_max_iters: cli.ir_max_iters,
        ir_tol: cli.ir_tol,
        supernode_relax: cli.supernode_relax,
        use_gmres_ir: cli.use_gmres_ir,
        ..LuOptions::default()
    };
    if let Err(e) = opts.validate() {
        fail_and_exit(&cli, 0, 0, effective_threads, &e.to_string());
    }

    use native_lu::{C64, ComplexCscMatrix, ComplexLuSolver};
    use std::io::BufRead;
    let complex = File::open(&cli.mtx_path)
        .ok()
        .and_then(|f| std::io::BufReader::new(f).lines().next()?.ok())
        .is_some_and(|s| {
            s.split_whitespace()
                .nth(3)
                .is_some_and(|t| t.eq_ignore_ascii_case("complex"))
        });
    let real = |fi: f64| (0.7 * fi + 1.0).sin() + 0.5 * (0.3 * fi).cos();
    let (
        n,
        nnz_a,
        stats,
        mut analyze_times,
        mut factor_times,
        mut solve_times,
        refactor_ms,
        refactor_backward_error,
        backward_error,
        rel_err,
    ) = if complex {
        run_case!(
            cli,
            opts,
            effective_threads,
            ComplexCscMatrix,
            ComplexLuSolver,
            C64,
            read_z,
            write_z,
            |i| C64::new(real(i), real(i + 0.5)),
            norm
        )
    } else {
        run_case!(
            cli,
            opts,
            effective_threads,
            CscMatrix,
            LuSolver,
            f64,
            read_f64_bin,
            write_f64_bin,
            real,
            abs
        )
    };
    let analyze_ms = median(&mut analyze_times);
    let factor_ms = median(&mut factor_times);
    let solve_ms = median(&mut solve_times);
    let total_ms = analyze_ms + factor_ms + solve_ms;
    let simd = simd_name();

    if cli.json {
        let matrix_str = cli.mtx_path.to_string_lossy();
        let refactor_json = match refactor_ms {
            Some(ms) => json_ms(ms),
            None => "null".to_string(),
        };
        let refactor_berr_json = match refactor_backward_error {
            Some(be) => json_f64(be),
            None => "null".to_string(),
        };
        println!(
            "{{\
             \"matrix\":{},\
             \"n\":{},\
             \"nnz_a\":{},\
             \"nnz_l\":{},\
             \"nnz_u\":{},\
             \"num_btf_blocks\":{},\
             \"max_btf_block\":{},\
             \"num_singletons\":{},\
             \"num_supernodes\":{},\
             \"delayed_pivots\":{},\
             \"tiny_pivots\":{},\
             \"simd\":{},\
             \"threads\":{},\
             \"precision\":{},\
             \"precision_used\":{},\
             \"ordering\":{},\
             \"ordering_used\":{},\
             \"btf\":{},\
             \"scaling\":{},\
             \"repeats\":{},\
             \"analyze_ms\":{},\
             \"factor_ms\":{},\
             \"refactor_ms\":{},\
             \"refactor_iters\":{},\
             \"refactor_backward_error\":{},\
             \"solve_ms\":{},\
             \"total_ms\":{},\
             \"flops_factor\":{},\
             \"ir_iters\":{},\
             \"gmres_inner_iters\":{},\
             \"backward_error\":{},\
             \"rel_err\":{},\
             \"status\":\"ok\"\
             }}",
            json_escape(&matrix_str),
            n,
            nnz_a,
            stats.nnz_l,
            stats.nnz_u,
            stats.num_btf_blocks,
            stats.max_btf_block,
            stats.num_singletons,
            stats.num_supernodes,
            stats.delayed_pivots,
            stats.tiny_pivots,
            json_escape(simd),
            effective_threads,
            json_escape(cli.precision.as_str()),
            json_escape(stats.precision_used.as_str()),
            json_escape(cli.ordering.as_str()),
            json_escape(stats.ordering_used.as_str()),
            json_escape(cli.btf.as_str()),
            json_escape(cli.scaling.as_str()),
            cli.repeats,
            json_ms(analyze_ms),
            json_ms(factor_ms),
            refactor_json,
            cli.refactor_iters,
            refactor_berr_json,
            json_ms(solve_ms),
            json_ms(total_ms),
            json_f64(stats.flops_factor),
            stats.ir_iters,
            stats.gmres_inner_iters,
            json_f64(backward_error),
            json_f64(rel_err),
        );
    } else {
        println!("Matrix:          {}", cli.mtx_path.display());
        println!("Dimension (n):   {} (nnz_a={})", n, nnz_a);
        println!(
            "Factors:         nnz_l={}  nnz_u={}",
            stats.nnz_l, stats.nnz_u
        );
        println!(
            "Structure:       btf_blocks={} (max={}, singletons={})  supernodes={}",
            stats.num_btf_blocks, stats.max_btf_block, stats.num_singletons, stats.num_supernodes
        );
        println!(
            "Config:          simd={} threads={} precision={}({}) ordering={}({}) btf={} scaling={}",
            simd,
            effective_threads,
            cli.precision.as_str(),
            stats.precision_used.as_str(),
            cli.ordering.as_str(),
            stats.ordering_used.as_str(),
            cli.btf.as_str(),
            cli.scaling.as_str()
        );
        println!(
            "Timings (med/{}): analyze={:.3} ms  factor={:.3} ms  solve={:.3} ms  total={:.3} ms",
            cli.repeats, analyze_ms, factor_ms, solve_ms, total_ms
        );
        if let Some(rms) = refactor_ms {
            println!("Refactor (med/{}): {:.3} ms", cli.refactor_iters, rms);
        }
        println!(
            "Pivots & IR:     delayed={}  tiny={}  ir_iters={}  gmres_inner={}",
            stats.delayed_pivots, stats.tiny_pivots, stats.ir_iters, stats.gmres_inner_iters
        );
        println!("Backward error:  {:.3e}", backward_error);
        if rel_err.is_finite() {
            println!("Relative error:  {:.3e}", rel_err);
        }
    }
}
