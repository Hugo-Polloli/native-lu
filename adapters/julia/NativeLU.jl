"""
    NativeLU

Idiomatic Julia `SparseArrays` / `LinearAlgebra` wrapper for the `native-lu`
general unsymmetric sparse `PAQ = LU` direct solver (`native_lu.dll` /
`libnative_lu.so` / `libnative_lu.dylib`).

# Main API
- `F = native_lu(A; kwargs...)` (or `NativeLU.factorize(A; kwargs...)`) : analyze and
  factorize a `SparseMatrixCSC{Float64, Int32}` (or `Int64`) without pirating `LinearAlgebra.lu`.
- `lu!(F, A)` / `NativeLU.refactor!(F, vals_or_A)` : numerical refactorization reusing
  the symbolic plan and numerical workspaces when the sparsity pattern is unchanged.
- `x = F \\ b`, `ldiv!(x, F, b)`, `ldiv!(F, b)` : solve `A * x = b` (vector or matrix RHS).
- `transpose(F) \\ b`, `adjoint(F) \\ b` : solve `A' * x = b`.
- `NativeLU.stats(F) -> NativeLuStats` : solver statistics and timings.
- `close(F)` : deterministic handle release (also freed safely by an atomic GC finalizer).
"""
module NativeLU

using Libdl
using LinearAlgebra
using SparseArrays

import Base: \, close, eltype, isopen, show, size
import LinearAlgebra: Adjoint, Factorization, Transpose, adjoint, issuccess, ldiv!, lu!, transpose

export NativeLuFactorization,
    NativeLuOptions,
    NativeLuStats,
    NativeLuError,
    NATIVE_LU_OK,
    NATIVE_LU_ERR_INVALID_ARGS,
    NATIVE_LU_ERR_SINGULAR,
    NATIVE_LU_ERR_STRUCTURALLY_SINGULAR,
    NATIVE_LU_ERR_NUMERIC,
    NATIVE_LU_ERR_OOM,
    NATIVE_LU_ERR_NOT_FACTORED,
    NATIVE_LU_ERR_NOT_SUPPORTED,
    NATIVE_LU_ERR_PANIC,
    NATIVE_LU_ORDERING_AUTO,
    NATIVE_LU_ORDERING_COLAMD,
    NATIVE_LU_ORDERING_AMD_AAT,
    NATIVE_LU_ORDERING_ND,
    NATIVE_LU_ORDERING_NATURAL,
    NATIVE_LU_SCALING_AUTO,
    NATIVE_LU_SCALING_MC64,
    NATIVE_LU_SCALING_RUIZ,
    NATIVE_LU_SCALING_MC64_RUIZ,
    NATIVE_LU_SCALING_NONE,
    NATIVE_LU_BTF_AUTO,
    NATIVE_LU_BTF_FORCE,
    NATIVE_LU_BTF_OFF,
    NATIVE_LU_PRECISION_FP64,
    NATIVE_LU_PRECISION_FP32_IR,
    default_options,
    version,
    simd_level,
    last_error,
    library_path,
    set_library_path!,
    analyze!,
    factor!,
    refactor!,
    stats,
    native_lu,
    lu!,
    ldiv!

# ---------------------------------------------------------------------------
# C-ABI constants (matching include/native_lu.h)
# ---------------------------------------------------------------------------

const NATIVE_LU_OK                         = Int32(0)
const NATIVE_LU_ERR_INVALID_ARGS           = Int32(-1)
const NATIVE_LU_ERR_SINGULAR               = Int32(-2)
const NATIVE_LU_ERR_STRUCTURALLY_SINGULAR  = Int32(-3)
const NATIVE_LU_ERR_NUMERIC                = Int32(-4)
const NATIVE_LU_ERR_OOM                    = Int32(-5)
const NATIVE_LU_ERR_NOT_FACTORED           = Int32(-6)
const NATIVE_LU_ERR_NOT_SUPPORTED          = Int32(-7)
const NATIVE_LU_ERR_PANIC                  = Int32(-99)

const NATIVE_LU_ORDERING_AUTO              = Int32(0)
const NATIVE_LU_ORDERING_COLAMD            = Int32(1)
const NATIVE_LU_ORDERING_AMD_AAT           = Int32(2)
const NATIVE_LU_ORDERING_ND                = Int32(3)
const NATIVE_LU_ORDERING_NATURAL           = Int32(4)

const NATIVE_LU_SCALING_AUTO               = Int32(0)
const NATIVE_LU_SCALING_MC64               = Int32(1)
const NATIVE_LU_SCALING_RUIZ               = Int32(2)
const NATIVE_LU_SCALING_MC64_RUIZ          = Int32(3)
const NATIVE_LU_SCALING_NONE               = Int32(4)

const NATIVE_LU_BTF_AUTO                   = Int32(0)
const NATIVE_LU_BTF_FORCE                  = Int32(1)
const NATIVE_LU_BTF_OFF                    = Int32(2)

const NATIVE_LU_PRECISION_FP64             = Int32(0)
const NATIVE_LU_PRECISION_FP32_IR          = Int32(1)

# ---------------------------------------------------------------------------
# C-ABI compatible structs (exact byte layout matching include/native_lu.h)
# ---------------------------------------------------------------------------

"""
    NativeLuOptions

64-byte C-ABI configuration struct matching `include/native_lu.h`.
"""
struct NativeLuOptions
    ordering::Int32
    scaling::Int32
    btf::Int32
    precision::Int32
    num_threads::Int32
    ir_max_iters::Int32
    supernode_relax::Int32
    btf_small_block_limit::Int32
    use_gmres_ir::Int32
    reserved::Int32
    pivot_tol::Float64
    small_pivot_tol::Float64
    ir_tol::Float64
end

"""
    NativeLuStats

136-byte C-ABI statistics struct matching `include/native_lu.h`.
"""
struct NativeLuStats
    n::Int64
    nnz_a::Int64
    nnz_l::Int64
    nnz_u::Int64
    num_btf_blocks::Int64
    max_btf_block::Int64
    num_singletons::Int64
    num_supernodes::Int64
    delayed_pivots::Int64
    tiny_pivots::Int64
    ir_iters::Int64
    ordering_used::Int64
    analyze_ms::Float64
    factor_ms::Float64
    solve_ms::Float64
    flops_factor::Float64
    backward_err::Float64
end

function _zero_stats()
    return NativeLuStats(
        Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0),
        Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), Int64(0),
        0.0, 0.0, 0.0, 0.0, 0.0,
    )
end

# ---------------------------------------------------------------------------
# Exception type
# ---------------------------------------------------------------------------

struct NativeLuError <: Exception
    code::Int32
    op::Symbol
    message::String
end

function Base.showerror(io::IO, err::NativeLuError)
    print(io, "NativeLuError(", err.code, ", :", err.op, "): ", err.message)
end

# ---------------------------------------------------------------------------
# Dynamic library loading & cached symbol table
# ---------------------------------------------------------------------------

const _LIB_LOCK = ReentrantLock()
const _LIB_HANDLE = Ref{Ptr{Cvoid}}(C_NULL)
const _LIB_PATH = Ref{String}("")
const _OVERRIDE_LIB_PATH = Ref{String}("")

const _FN_VERSION          = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_LAST_ERROR       = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_SIMD_LEVEL       = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_DEFAULT_OPTIONS  = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_ANALYZE          = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_ANALYZE_I64      = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_FACTOR           = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_REFACTOR         = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_SOLVE            = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_SOLVE_TRANSPOSE  = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_SOLVE_MULTI      = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_STATS            = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_FREE             = Ref{Ptr{Cvoid}}(C_NULL)

function _platform_lib_names()
    if Sys.iswindows()
        return ("native_lu.dll",)
    elseif Sys.isapple()
        return ("libnative_lu.dylib", "native_lu.dylib")
    else
        return ("libnative_lu.so", "native_lu.so")
    end
end

function _candidate_lib_paths()
    candidates = String[]
    if !isempty(_OVERRIDE_LIB_PATH[])
        push!(candidates, _OVERRIDE_LIB_PATH[])
    end
    env_path = get(ENV, "NATIVE_LU_LIB", "")
    if !isempty(env_path)
        push!(candidates, env_path)
    end

    names = _platform_lib_names()
    seen_dirs = Set{String}()
    for start_dir in (@__DIR__, pwd())
        dir = abspath(start_dir)
        for _ in 1:8
            if !(dir in seen_dirs)
                push!(seen_dirs, dir)
                for profile in ("release", "debug")
                    for name in names
                        push!(candidates, joinpath(dir, "target", profile, name))
                    end
                end
            end
            parent = dirname(dir)
            parent == dir && break
            dir = parent
        end
    end
    return candidates
end

function _resolve_lib_path()
    tried = _candidate_lib_paths()
    for p in tried
        if isfile(p)
            return abspath(p)
        end
    end
    found = Libdl.find_library(collect(_platform_lib_names()))
    if !isempty(found)
        return found
    end
    error(
        "Could not locate native-lu shared library. Set ENV[\"NATIVE_LU_LIB\"] or call " *
        "NativeLU.set_library_path!(path). Tried: " * join(tried, ", ")
    )
end

function _ensure_loaded()
    _LIB_HANDLE[] != C_NULL && return _LIB_HANDLE[]
    lock(_LIB_LOCK) do
        _LIB_HANDLE[] != C_NULL && return _LIB_HANDLE[]
        path = _resolve_lib_path()
        h = Libdl.dlopen(path)
        _FN_VERSION[]         = Libdl.dlsym(h, :native_lu_version)
        _FN_LAST_ERROR[]      = Libdl.dlsym(h, :native_lu_last_error)
        _FN_SIMD_LEVEL[]      = Libdl.dlsym(h, :native_lu_simd_level)
        _FN_DEFAULT_OPTIONS[] = Libdl.dlsym(h, :native_lu_default_options)
        _FN_ANALYZE[]         = Libdl.dlsym(h, :native_lu_analyze)
        _FN_ANALYZE_I64[]     = Libdl.dlsym(h, :native_lu_analyze_i64)
        _FN_FACTOR[]          = Libdl.dlsym(h, :native_lu_factor)
        _FN_REFACTOR[]        = Libdl.dlsym(h, :native_lu_refactor)
        _FN_SOLVE[]           = Libdl.dlsym(h, :native_lu_solve)
        _FN_SOLVE_TRANSPOSE[] = Libdl.dlsym(h, :native_lu_solve_transpose)
        _FN_SOLVE_MULTI[]     = Libdl.dlsym(h, :native_lu_solve_multi)
        _FN_STATS[]           = Libdl.dlsym(h, :native_lu_stats)
        _FN_FREE[]            = Libdl.dlsym(h, :native_lu_free)
        _LIB_PATH[] = path
        _LIB_HANDLE[] = h
        return h
    end
end

function library_path()
    _ensure_loaded()
    return _LIB_PATH[]
end

function set_library_path!(path::AbstractString)
    isfile(path) || throw(ArgumentError("native-lu library file not found: $path"))
    lock(_LIB_LOCK) do
        _OVERRIDE_LIB_PATH[] = abspath(String(path))
        _LIB_HANDLE[] = C_NULL
    end
    _ensure_loaded()
    return _LIB_PATH[]
end

function version()::String
    _ensure_loaded()
    ptr = ccall(_FN_VERSION[], Cstring, ())
    return ptr == C_NULL ? "" : unsafe_string(ptr)
end

function last_error()::String
    fn = _FN_LAST_ERROR[]
    fn == C_NULL && return ""
    ptr = ccall(fn, Cstring, ())
    return ptr == C_NULL ? "" : unsafe_string(ptr)
end

function simd_level()::Symbol
    _ensure_loaded()
    lvl = ccall(_FN_SIMD_LEVEL[], Int32, ())
    lvl == 2 && return :avx512
    lvl == 1 && return :avx2
    return :scalar
end

function _check_status(code::Int32, op::Symbol)
    code == NATIVE_LU_OK && return nothing
    detail = last_error()
    msg = isempty(detail) ? "native-lu error code $code" : detail
    throw(NativeLuError(code, op, msg))
end

# ---------------------------------------------------------------------------
# Option parsing helpers
# ---------------------------------------------------------------------------

function _parse_ordering(x)::Int32
    x isa Integer && return Int32(x)
    key = Symbol(lowercase(String(x)))
    key === :auto && return NATIVE_LU_ORDERING_AUTO
    key === :colamd && return NATIVE_LU_ORDERING_COLAMD
    (key === :amd || key === :amd_aat) && return NATIVE_LU_ORDERING_AMD_AAT
    (key === :nd || key === :nested_dissection) && return NATIVE_LU_ORDERING_ND
    key === :natural && return NATIVE_LU_ORDERING_NATURAL
    throw(ArgumentError("Unknown ordering: $(repr(x))"))
end

function _parse_scaling(x)::Int32
    x isa Integer && return Int32(x)
    key = Symbol(lowercase(String(x)))
    key === :auto && return NATIVE_LU_SCALING_AUTO
    key === :mc64 && return NATIVE_LU_SCALING_MC64
    key === :ruiz && return NATIVE_LU_SCALING_RUIZ
    (key === :mc64_ruiz || key === :mc64thenruiz) && return NATIVE_LU_SCALING_MC64_RUIZ
    (key === :none || key === :off) && return NATIVE_LU_SCALING_NONE
    throw(ArgumentError("Unknown scaling mode: $(repr(x))"))
end

function _parse_btf(x)::Int32
    x isa Bool && return x ? NATIVE_LU_BTF_FORCE : NATIVE_LU_BTF_OFF
    x isa Integer && return Int32(x)
    key = Symbol(lowercase(String(x)))
    key === :auto && return NATIVE_LU_BTF_AUTO
    (key === :force || key === :on) && return NATIVE_LU_BTF_FORCE
    (key === :off || key === :none) && return NATIVE_LU_BTF_OFF
    throw(ArgumentError("Unknown btf mode: $(repr(x))"))
end

function _parse_precision(x)::Int32
    x isa Integer && return Int32(x)
    key = Symbol(lowercase(String(x)))
    (key === :fp64 || key === :f64) && return NATIVE_LU_PRECISION_FP64
    (key === :fp32 || key === :f32 || key === :fp32ir || key === :fp32_ir) && return NATIVE_LU_PRECISION_FP32_IR
    throw(ArgumentError("Unknown precision mode: $(repr(x))"))
end

function default_options()::NativeLuOptions
    _ensure_loaded()
    opts_ref = Ref{NativeLuOptions}()
    rc = ccall(_FN_DEFAULT_OPTIONS[], Int32, (Ref{NativeLuOptions},), opts_ref)
    _check_status(rc, :native_lu_default_options)
    return opts_ref[]
end

function NativeLuOptions(;
    ordering = nothing,
    scaling = nothing,
    btf = nothing,
    precision = nothing,
    num_threads = nothing,
    ir_max_iters = nothing,
    supernode_relax = nothing,
    btf_small_block_limit = nothing,
    use_gmres_ir = nothing,
    pivot_tol = nothing,
    small_pivot_tol = nothing,
    ir_tol = nothing,
)
    d = default_options()
    return NativeLuOptions(
        ordering === nothing ? d.ordering : _parse_ordering(ordering),
        scaling === nothing ? d.scaling : _parse_scaling(scaling),
        btf === nothing ? d.btf : _parse_btf(btf),
        precision === nothing ? d.precision : _parse_precision(precision),
        num_threads === nothing ? d.num_threads : Int32(num_threads),
        ir_max_iters === nothing ? d.ir_max_iters : Int32(ir_max_iters),
        supernode_relax === nothing ? d.supernode_relax : Int32(supernode_relax),
        btf_small_block_limit === nothing ? d.btf_small_block_limit : Int32(btf_small_block_limit),
        use_gmres_ir === nothing ? d.use_gmres_ir : Int32(Bool(use_gmres_ir) ? 1 : 0),
        Int32(0),
        pivot_tol === nothing ? d.pivot_tol : Float64(pivot_tol),
        small_pivot_tol === nothing ? d.small_pivot_tol : Float64(small_pivot_tol),
        ir_tol === nothing ? d.ir_tol : Float64(ir_tol),
    )
end

# ---------------------------------------------------------------------------
# Factorization handle & GC-safe lifecycle
# ---------------------------------------------------------------------------

mutable struct NativeLuFactorization <: Factorization{Float64}
    @atomic handle::Ptr{Cvoid}
    n::Int
    nnz::Int
    options::NativeLuOptions
    factored::Bool
    colptr0::Vector{Int32}
    rowval0::Vector{Int32}
    colptr0_64::Vector{Int64}
    rowval0_64::Vector{Int64}
    use_i64::Bool

    function NativeLuFactorization(opts::NativeLuOptions = default_options())
        _ensure_loaded()
        F = new(
            C_NULL,
            0,
            0,
            opts,
            false,
            Int32[],
            Int32[],
            Int64[],
            Int64[],
            false,
        )
        finalizer(_finalize_lu, F)
        return F
    end
end

function _c_free(h::Ptr{Cvoid})
    fn = _FN_FREE[]
    if h != C_NULL && fn != C_NULL
        ccall(fn, Cvoid, (Ptr{Cvoid},), h)
    end
    return nothing
end

function _finalize_lu(F::NativeLuFactorization)
    h = @atomicswap F.handle = C_NULL
    _c_free(h)
    return nothing
end

function Base.close(F::NativeLuFactorization)
    h = @atomicswap F.handle = C_NULL
    F.factored = false
    _c_free(h)
    return nothing
end

Base.isopen(F::NativeLuFactorization) = (@atomic F.handle) != C_NULL
Base.size(F::NativeLuFactorization) = (F.n, F.n)
Base.size(F::NativeLuFactorization, d::Integer) = d <= 2 ? F.n : 1
Base.eltype(::Type{NativeLuFactorization}) = Float64
LinearAlgebra.issuccess(F::NativeLuFactorization) = isopen(F) && F.factored

function Base.show(io::IO, F::NativeLuFactorization)
    state = isopen(F) ? (F.factored ? "factored" : "analyzed") : "closed"
    print(io, "NativeLuFactorization(", F.n, "x", F.n, ", nnz=", F.nnz, ", ", state, ")")
end

function _require_handle(F::NativeLuFactorization, op::Symbol)::Ptr{Cvoid}
    h = @atomic F.handle
    h == C_NULL && throw(NativeLuError(NATIVE_LU_ERR_INVALID_ARGS, op, "handle is null or closed"))
    return h
end

function _pattern_matches_i32(F::NativeLuFactorization, A::SparseMatrixCSC{Float64, Int32})::Bool
    n = size(A, 1)
    nnz_a = nnz(A)
    (!F.use_i64 && F.n == n && F.nnz == nnz_a) || return false
    length(F.colptr0) == n + 1 && length(F.rowval0) == nnz_a || return false
    @inbounds for j in 1:(n + 1)
        F.colptr0[j] == A.colptr[j] - Int32(1) || return false
    end
    @inbounds for k in 1:nnz_a
        F.rowval0[k] == A.rowval[k] - Int32(1) || return false
    end
    return true
end

function _pattern_matches_i64(F::NativeLuFactorization, A::SparseMatrixCSC{Float64, Int64})::Bool
    n = size(A, 1)
    nnz_a = nnz(A)
    (F.use_i64 && F.n == n && F.nnz == nnz_a) || return false
    length(F.colptr0_64) == n + 1 && length(F.rowval0_64) == nnz_a || return false
    @inbounds for j in 1:(n + 1)
        F.colptr0_64[j] == A.colptr[j] - Int64(1) || return false
    end
    @inbounds for k in 1:nnz_a
        F.rowval0_64[k] == A.rowval[k] - Int64(1) || return false
    end
    return true
end

# ---------------------------------------------------------------------------
# Analyze, Factor, Refactor
# ---------------------------------------------------------------------------

function analyze!(F::NativeLuFactorization, A::SparseMatrixCSC{Float64, Int32})
    m, n = size(A)
    m == n || throw(DimensionMismatch("Expected square matrix, got $(m)x$(n)"))
    nnz_a = nnz(A)
    colptr0 = Vector{Int32}(undef, n + 1)
    rowval0 = Vector{Int32}(undef, nnz_a)
    @inbounds for j in 1:(n + 1)
        colptr0[j] = A.colptr[j] - Int32(1)
    end
    @inbounds for k in 1:nnz_a
        rowval0[k] = A.rowval[k] - Int32(1)
    end

    opts_ref = Ref(F.options)
    out_ref = Ref{Ptr{Cvoid}}(C_NULL)
    nzval = A.nzval
    GC.@preserve F colptr0 rowval0 nzval opts_ref out_ref begin
        ri_ptr = nnz_a == 0 ? Ptr{Int32}(C_NULL) : pointer(rowval0)
        v_ptr = nnz_a == 0 ? Ptr{Float64}(C_NULL) : pointer(nzval)
        rc = ccall(
            _FN_ANALYZE[],
            Int32,
            (Int32, Int32, Ptr{Int32}, Ptr{Int32}, Ptr{Float64}, Ref{NativeLuOptions}, Ref{Ptr{Cvoid}}),
            Int32(n),
            Int32(nnz_a),
            pointer(colptr0),
            ri_ptr,
            v_ptr,
            opts_ref,
            out_ref,
        )
        _check_status(rc, :native_lu_analyze)
    end

    # Swap handle and cached pattern arrays only after native analysis succeeds.
    old = @atomicswap F.handle = out_ref[]
    _c_free(old)
    F.colptr0 = colptr0
    F.rowval0 = rowval0
    F.n = n
    F.nnz = nnz_a
    F.use_i64 = false
    F.factored = false
    return F
end

function analyze!(F::NativeLuFactorization, A::SparseMatrixCSC{Float64, Int64})
    m, n = size(A)
    m == n || throw(DimensionMismatch("Expected square matrix, got $(m)x$(n)"))
    nnz_a = nnz(A)
    colptr0_64 = Vector{Int64}(undef, n + 1)
    rowval0_64 = Vector{Int64}(undef, nnz_a)
    @inbounds for j in 1:(n + 1)
        colptr0_64[j] = A.colptr[j] - Int64(1)
    end
    @inbounds for k in 1:nnz_a
        rowval0_64[k] = A.rowval[k] - Int64(1)
    end

    opts_ref = Ref(F.options)
    out_ref = Ref{Ptr{Cvoid}}(C_NULL)
    nzval = A.nzval
    GC.@preserve F colptr0_64 rowval0_64 nzval opts_ref out_ref begin
        ri_ptr = nnz_a == 0 ? Ptr{Int64}(C_NULL) : pointer(rowval0_64)
        v_ptr = nnz_a == 0 ? Ptr{Float64}(C_NULL) : pointer(nzval)
        rc = ccall(
            _FN_ANALYZE_I64[],
            Int32,
            (Int64, Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Float64}, Ref{NativeLuOptions}, Ref{Ptr{Cvoid}}),
            Int64(n),
            Int64(nnz_a),
            pointer(colptr0_64),
            ri_ptr,
            v_ptr,
            opts_ref,
            out_ref,
        )
        _check_status(rc, :native_lu_analyze_i64)
    end

    # Swap handle and cached pattern arrays only after native analysis succeeds.
    old = @atomicswap F.handle = out_ref[]
    _c_free(old)
    F.colptr0_64 = colptr0_64
    F.rowval0_64 = rowval0_64
    F.n = n
    F.nnz = nnz_a
    F.use_i64 = true
    F.factored = false
    return F
end

function factor!(F::NativeLuFactorization, vals::Vector{Float64})
    h = _require_handle(F, :native_lu_factor)
    length(vals) == F.nnz || throw(DimensionMismatch("vals length $(length(vals)) != nnz $(F.nnz)"))
    GC.@preserve F vals begin
        v_ptr = F.nnz == 0 ? Ptr{Float64}(C_NULL) : pointer(vals)
        rc = ccall(_FN_FACTOR[], Int32, (Ptr{Cvoid}, Ptr{Float64}), h, v_ptr)
        _check_status(rc, :native_lu_factor)
    end
    F.factored = true
    return F
end

function refactor!(F::NativeLuFactorization, vals::Vector{Float64})
    h = _require_handle(F, :native_lu_refactor)
    length(vals) == F.nnz || throw(DimensionMismatch("vals length $(length(vals)) != nnz $(F.nnz)"))
    GC.@preserve F vals begin
        v_ptr = F.nnz == 0 ? Ptr{Float64}(C_NULL) : pointer(vals)
        rc = ccall(_FN_REFACTOR[], Int32, (Ptr{Cvoid}, Ptr{Float64}), h, v_ptr)
        _check_status(rc, :native_lu_refactor)
    end
    F.factored = true
    return F
end

function refactor!(F::NativeLuFactorization, A::SparseMatrixCSC{Float64, Int32})
    if isopen(F) && _pattern_matches_i32(F, A)
        return refactor!(F, A.nzval)
    end
    tmp = NativeLuFactorization(F.options)
    try
        analyze!(tmp, A)
        factor!(tmp, A.nzval)
    catch
        close(tmp)
        rethrow()
    end
    new_h = @atomicswap tmp.handle = C_NULL
    old_h = @atomicswap F.handle = new_h
    _c_free(old_h)
    F.colptr0 = tmp.colptr0
    F.rowval0 = tmp.rowval0
    F.n = tmp.n
    F.nnz = tmp.nnz
    F.use_i64 = false
    F.factored = true
    return F
end

function refactor!(F::NativeLuFactorization, A::SparseMatrixCSC{Float64, Int64})
    if isopen(F) && _pattern_matches_i64(F, A)
        return refactor!(F, A.nzval)
    end
    tmp = NativeLuFactorization(F.options)
    try
        analyze!(tmp, A)
        factor!(tmp, A.nzval)
    catch
        close(tmp)
        rethrow()
    end
    new_h = @atomicswap tmp.handle = C_NULL
    old_h = @atomicswap F.handle = new_h
    _c_free(old_h)
    F.colptr0_64 = tmp.colptr0_64
    F.rowval0_64 = tmp.rowval0_64
    F.n = tmp.n
    F.nnz = tmp.nnz
    F.use_i64 = true
    F.factored = true
    return F
end

"""
    native_lu(A::SparseMatrixCSC{Float64, Ti}; kwargs...) -> NativeLuFactorization

Analyze and factorize a square real sparse CSC matrix `A` (`PAQ = LU`) using `native-lu`.
Does not pirate `LinearAlgebra.lu(::SparseMatrixCSC)`.
"""
function native_lu(
    A::SparseMatrixCSC{Float64, Ti};
    kwargs...,
) where {Ti<:Union{Int32, Int64}}
    opts = NativeLuOptions(; kwargs...)
    F = NativeLuFactorization(opts)
    try
        analyze!(F, A)
        factor!(F, A.nzval)
    catch
        close(F)
        rethrow()
    end
    return F
end

"""
    NativeLU.factorize(A::SparseMatrixCSC{Float64, Ti}; kwargs...) -> NativeLuFactorization

Module-qualified alias for [`native_lu`](@ref) (does not pirate `LinearAlgebra.factorize`).
"""
factorize(A::SparseMatrixCSC{Float64, Ti}; kwargs...) where {Ti<:Union{Int32, Int64}} =
    native_lu(A; kwargs...)

function LinearAlgebra.lu!(
    F::NativeLuFactorization,
    A::SparseMatrixCSC{Float64, Ti},
) where {Ti<:Union{Int32, Int64}}
    return refactor!(F, A)
end

# ---------------------------------------------------------------------------
# Solves (single, in-place, multi-RHS, transpose/adjoint)
# ---------------------------------------------------------------------------

function LinearAlgebra.ldiv!(x::Vector{Float64}, F::NativeLuFactorization, b::Vector{Float64})
    h = _require_handle(F, :native_lu_solve)
    length(b) == F.n && length(x) == F.n ||
        throw(DimensionMismatch("Expected vectors of length $(F.n)"))
    GC.@preserve F b x begin
        rc = ccall(
            _FN_SOLVE[],
            Int32,
            (Ptr{Cvoid}, Ptr{Float64}, Ptr{Float64}),
            h,
            pointer(b),
            pointer(x),
        )
        _check_status(rc, :native_lu_solve)
    end
    return x
end

LinearAlgebra.ldiv!(F::NativeLuFactorization, b::Vector{Float64}) = ldiv!(b, F, b)

function LinearAlgebra.ldiv!(X::Matrix{Float64}, F::NativeLuFactorization, B::Matrix{Float64})
    h = _require_handle(F, :native_lu_solve_multi)
    size(B, 1) == F.n && size(X) == size(B) ||
        throw(DimensionMismatch("Expected $(F.n)x$(size(B, 2)) matrices"))
    nrhs = size(B, 2)
    nrhs == 0 && return X
    GC.@preserve F B X begin
        rc = ccall(
            _FN_SOLVE_MULTI[],
            Int32,
            (Ptr{Cvoid}, Int32, Ptr{Float64}, Ptr{Float64}),
            h,
            Int32(nrhs),
            pointer(B),
            pointer(X),
        )
        _check_status(rc, :native_lu_solve_multi)
    end
    return X
end

LinearAlgebra.ldiv!(F::NativeLuFactorization, B::Matrix{Float64}) = ldiv!(B, F, B)

function LinearAlgebra.ldiv!(
    x::Vector{Float64},
    Ft::Union{Transpose{Float64, NativeLuFactorization}, Adjoint{Float64, NativeLuFactorization}},
    b::Vector{Float64},
)
    F = parent(Ft)
    h = _require_handle(F, :native_lu_solve_transpose)
    length(b) == F.n && length(x) == F.n ||
        throw(DimensionMismatch("Expected vectors of length $(F.n)"))
    GC.@preserve F b x begin
        rc = ccall(
            _FN_SOLVE_TRANSPOSE[],
            Int32,
            (Ptr{Cvoid}, Ptr{Float64}, Ptr{Float64}),
            h,
            pointer(b),
            pointer(x),
        )
        _check_status(rc, :native_lu_solve_transpose)
    end
    return x
end

function LinearAlgebra.ldiv!(
    X::Matrix{Float64},
    Ft::Union{Transpose{Float64, NativeLuFactorization}, Adjoint{Float64, NativeLuFactorization}},
    B::Matrix{Float64},
)
    F = parent(Ft)
    h = _require_handle(F, :native_lu_solve_transpose)
    size(B, 1) == F.n && size(X) == size(B) ||
        throw(DimensionMismatch("Expected $(F.n)x$(size(B, 2)) matrices"))
    nrhs = size(B, 2)
    n = F.n
    GC.@preserve F B X begin
        b_base = pointer(B)
        x_base = pointer(X)
        stride_bytes = n * sizeof(Float64)
        for k in 0:(nrhs - 1)
            rc = ccall(
                _FN_SOLVE_TRANSPOSE[],
                Int32,
                (Ptr{Cvoid}, Ptr{Float64}, Ptr{Float64}),
                h,
                b_base + k * stride_bytes,
                x_base + k * stride_bytes,
            )
            _check_status(rc, :native_lu_solve_transpose)
        end
    end
    return X
end

function Base.:\(F::NativeLuFactorization, b::AbstractVector{<:Real})
    b64 = b isa Vector{Float64} ? b : Vector{Float64}(b)
    x = Vector{Float64}(undef, F.n)
    return ldiv!(x, F, b64)
end

function Base.:\(F::NativeLuFactorization, B::AbstractMatrix{<:Real})
    B64 = B isa Matrix{Float64} ? B : Matrix{Float64}(B)
    X = Matrix{Float64}(undef, size(B64))
    return ldiv!(X, F, B64)
end

function Base.:\(
    Ft::Union{Transpose{Float64, NativeLuFactorization}, Adjoint{Float64, NativeLuFactorization}},
    b::AbstractVector{<:Real},
)
    F = parent(Ft)
    b64 = b isa Vector{Float64} ? b : Vector{Float64}(b)
    x = Vector{Float64}(undef, F.n)
    return ldiv!(x, Ft, b64)
end

function Base.:\(
    Ft::Union{Transpose{Float64, NativeLuFactorization}, Adjoint{Float64, NativeLuFactorization}},
    B::AbstractMatrix{<:Real},
)
    B64 = B isa Matrix{Float64} ? B : Matrix{Float64}(B)
    X = Matrix{Float64}(undef, size(B64))
    return ldiv!(X, Ft, B64)
end

# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

function stats(F::NativeLuFactorization)::NativeLuStats
    h = _require_handle(F, :native_lu_stats)
    st_ref = Ref(_zero_stats())
    GC.@preserve F st_ref begin
        rc = ccall(_FN_STATS[], Int32, (Ptr{Cvoid}, Ref{NativeLuStats}), h, st_ref)
        _check_status(rc, :native_lu_stats)
    end
    return st_ref[]
end

end # module NativeLU
