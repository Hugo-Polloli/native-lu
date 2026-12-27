# Third-Party Notices and Algorithmic Citations

## Provenance Statement

`native-lu` is an independent from-scratch Rust implementation written from published numerical linear algebra literature without copying or bundling third-party solver source repositories.

- Zero third-party source code copied: No source code, headers, lookup tables, or binary artifacts are copied, translated, or derived from SuiteSparse (UMFPACK, KLU, BTF, COLAMD, AMD, CSparse), SuperLU, MUMPS, Intel oneMKL PARDISO, PARDISO, HSL (MC64, MA48), METIS / ParMETIS, BLIS, OpenBLAS, Eigen, `faer`, NVIDIA cuDSS, or SciPy.
- Zero external Rust crate dependencies: `[dependencies]` in root `Cargo.toml` is empty. The core library (`native_lu`) and benchmark CLI (`native-lu-bench`) depend solely on the Rust standard library (`std`) and architecture intrinsics (`core::arch`).
- Language bindings and interface adapters:
  - `include/native_lu.h` defines the C-ABI v1.0 header for `native_lu` using only standard C headers (`<stddef.h>`, `<stdint.h>`).
  - `python/native_lu/_ffi.py` uses only the Python standard library `ctypes` module (with optional runtime interoperability with user-installed `numpy`). `python/native_lu/scipy_dropin.py` wraps `_ffi.py` to expose `splu`, `spsolve`, `factorized`, and `NativeSuperLU` against user-installed `numpy` and `scipy.sparse`.
  - `adapters/julia/NativeLU.jl` binds the C-ABI of `native-lu` via Julia `ccall` against standard Julia `Libdl`, `LinearAlgebra`, and `SparseArrays` interfaces.
- External benchmark baselines and data:
  - Scripts in `benches/` invoke external reference solvers (`mkl`, `scipy`, `kvxopt`, `faer` 0.24.4 in `benches/faer_baseline/`, and Julia `CUDSS.jl`) solely for independent cross-solver benchmarking and verification. None of those external libraries are linked into or distributed by `native-lu`.
  - Sparse test matrices from the SuiteSparse Matrix Collection (Davis and Hu, 2011) are not bundled in the release archive and remain subject to their respective authors' terms.
- Trademarks: Intel, oneMKL, PARDISO, NVIDIA, cuDSS, SuiteSparse, UMFPACK, KLU, SuperLU, MUMPS, SciPy, and Julia are trademarks or project names of their respective owners. `native-lu` is an independent project and is not affiliated with or endorsed by any of them.

## AI-Assisted Engineering Disclosure

No source code in `native-lu` was written by hand. Development followed a human-directed multi-agent AI engineering workflow: Hugo Polloli owned project scope, architectural decisions, acceptance criteria, referee constraints, and review, while autonomous AI coding agents implemented the Rust modules, adversarial test suites, benchmark harnesses, figure scripts, and manuscript drafts. No external solver source code was provided in prompts or workspace context, though frontier models are trained on public software corpora and this workflow is not a formal legal clean-room implementation or isolation protocol. No independent external human audit or third-party reproduction has occurred yet. Every numerical and performance claim is backed by reproducible scripts, raw CSV logs, and external float64 backward-error verification against independent solver binaries on the SuiteSparse Matrix Collection (Davis and Hu, 2011).

## Published Algorithms Implemented

Every algorithmic component in `native-lu` is an independent implementation based on the peer-reviewed literature listed below.

| Module | Algorithm | Primary Citation(s) |
|---|---|---|
| `src/preproc/mc64.rs` | Maximum-product bipartite matching (MC64 Job 5) and dual scaling with greedy initialization, Hopcroft-Karp tight-edge augmentation, and Dijkstra shortest augmenting paths | Duff, Koster (2001); Hopcroft, Karp (1973) |
| `src/preproc/equilibrate.rs` | Iterative `L_inf` row and column matrix equilibration | Ruiz (2001) |
| `src/ordering/btf.rs` | Dulmage-Mendelsohn Block Triangular Form via maximum transversal and iterative Tarjan strongly connected components | Tarjan (1972); Pothen, Fan (1990) |
| `src/ordering/colamd.rs` | Column Approximate Minimum Degree ordering on the column-row bipartite graph | Davis, Gilbert, Larimore, Ng (2004) |
| `src/ordering/amd_aat.rs` | Approximate Minimum Degree ordering on the symmetrized graph `G(P_m A + (P_m A)^T)` | Amestoy, Davis, Duff (1996, 2004) |
| `src/ordering/nd_aat.rs` | Parallel multilevel Nested Dissection with heavy-edge matching and Fiduccia-Mattheyses vertex-separator refinement | George (1973); Fiduccia, Mattheyses (1982); Karypis, Kumar (1998) |
| `src/symbolic/etree.rs`, `src/symbolic/supernode.rs` | Elimination tree, postordering, exact column counts, and relaxed supernode amalgamation | Liu (1990); Gilbert, Ng, Peyton (1994); Ashcraft, Grimes (1989) |
| `src/numeric/gp_lu.rs` | Gilbert-Peierls left-looking sparse LU with topological DFS reach and threshold partial pivoting | Gilbert, Peierls (1988); Davis (2006) |
| `src/numeric/klu_block.rs` | BTF block-upper-triangular factorization dispatching singletons, dense blocks, Gilbert-Peierls sparse blocks, and large multifrontal blocks | Davis, Palamadai Natarajan (2010) |
| `src/numeric/multifrontal.rs` | Rectangular supernodal unsymmetric multifrontal `PAQ = LU` with threshold pivoting and inter-nodal delayed-pivot propagation | Duff, Reid (1984); Amestoy, Duff, L'Excellent, Koster (2001); Davis (2004) |
| `src/kernel/gemm_avx512.rs`, `src/kernel/dense_lu.rs` | Cache-tiled and register-blocked BLAS-3 GEMM (`24x8` FP64, `48x8` FP32 AVX-512; `8x6` FP64, `16x6` FP32 AVX2) and blocked panel LU / TRSM | Goto, van de Geijn (2008); Van Zee, van de Geijn (2015) |
| `src/parallel/dag_pool.rs` | Lock-free Chase-Lev work-stealing deque and assembly-tree DAG scheduler with nested intra-front parallelism | Chase, Lev (2005) |
| `src/numeric/solve.rs`, `src/numeric/fp32.rs` | Iterative refinement, right-preconditioned GMRES-IR, mixed-precision FP32/FP64 refinement, and normwise backward error criteria | Carson, Higham (2018); Arioli, Demmel, Duff (1989); Higham (2002) |

## Full Bibliography

1. **MC64 Matching, Equilibration, and Bipartite Matching (1973, 2001)**
   - J. E. Hopcroft and R. M. Karp, "An $n^{5/2}$ Algorithm for Maximum Matchings in Bipartite Graphs," *SIAM Journal on Computing*, vol. 2, no. 4, pp. 225-231, 1973. DOI: `10.1137/0202019`.
   - I. S. Duff and J. Koster, "On Algorithms for Permuting Large Entries to the Diagonal of a Sparse Matrix," *SIAM Journal on Matrix Analysis and Applications*, vol. 22, no. 4, pp. 973-996, 2001. DOI: `10.1137/S0895479899358443`.
   - D. Ruiz, "A Scaling Algorithm to Equilibrate Both Rows and Columns Norms in Matrices," Technical Report RAL-TR-2001-034, Rutherford Appleton Laboratory, 2001.

2. **Block Triangular Form and Strongly Connected Components (1972, 1990)**
   - R. E. Tarjan, "Depth-First Search and Linear Graph Algorithms," *SIAM Journal on Computing*, vol. 1, no. 2, pp. 146-160, 1972. DOI: `10.1137/0201010`.
   - A. Pothen and C.-J. Fan, "Computing the Block Triangular Form of a Sparse Matrix," *ACM Transactions on Mathematical Software*, vol. 16, no. 4, pp. 303-324, 1990. DOI: `10.1145/98267.98287`.

3. **Fill-Reducing Orderings: COLAMD, AMD, and Multilevel Nested Dissection (1973, 1982, 1996, 1998, 2004)**
   - A. George, "Nested Dissection of a Regular Finite Element Mesh," *SIAM Journal on Numerical Analysis*, vol. 10, no. 2, pp. 345-363, 1973. DOI: `10.1137/0710032`.
   - C. M. Fiduccia and R. M. Mattheyses, "A Linear-Time Heuristic for Improving Network Partitions," *Proceedings of the 19th Design Automation Conference (DAC)*, pp. 175-181, 1982. DOI: `10.1109/DAC.1982.1585498`.
   - P. R. Amestoy, T. A. Davis, and I. S. Duff, "An Approximate Minimum Degree Ordering Algorithm," *SIAM Journal on Matrix Analysis and Applications*, vol. 17, no. 4, pp. 886-905, 1996. DOI: `10.1137/S0895479894278952`.
   - G. Karypis and V. Kumar, "A Fast and High Quality Multilevel Scheme for Partitioning Irregular Graphs," *SIAM Journal on Scientific Computing*, vol. 20, no. 1, pp. 359-392, 1998. DOI: `10.1137/S1064827595287997`.
   - P. R. Amestoy, T. A. Davis, and I. S. Duff, "Algorithm 837: AMD, an Approximate Minimum Degree Ordering Algorithm," *ACM Transactions on Mathematical Software*, vol. 30, no. 3, pp. 381-388, 2004. DOI: `10.1145/1024074.1024081`.
   - T. A. Davis, J. R. Gilbert, S. I. Larimore, and E. G. Ng, "A Column Approximate Minimum Degree Ordering Algorithm," *ACM Transactions on Mathematical Software*, vol. 30, no. 3, pp. 353-376, 2004. DOI: `10.1145/1024074.1024079`.

4. **Elimination Trees, Column Counts, and Supernode Amalgamation (1989, 1990, 1994)**
   - C. Ashcraft and R. G. Grimes, "The Influence of Relaxed Supernode Partitions on the Multifrontal Method," *ACM Transactions on Mathematical Software*, vol. 15, no. 4, pp. 291-309, 1989. DOI: `10.1145/76909.76910`.
   - J. W. H. Liu, "The Role of Elimination Trees in Sparse Factorization," *SIAM Journal on Matrix Analysis and Applications*, vol. 11, no. 1, pp. 134-172, 1990. DOI: `10.1137/0611010`.
   - J. R. Gilbert, E. G. Ng, and B. W. Peyton, "An Efficient Algorithm to Compute Row and Column Counts for Sparse Cholesky Factorization," *SIAM Journal on Matrix Analysis and Applications*, vol. 15, no. 4, pp. 1075-1091, 1994. DOI: `10.1137/S0895479892236921`.

5. **Gilbert-Peierls Sparse LU, KLU, and Unsymmetric Multifrontal LU (1984, 1988, 2001, 2004, 2006, 2010)**
   - I. S. Duff and J. K. Reid, "The Multifrontal Solution of Unsymmetric Sets of Linear Equations," *SIAM Journal on Scientific and Statistical Computing*, vol. 5, no. 3, pp. 633-641, 1984. DOI: `10.1137/0905045`.
   - J. R. Gilbert and T. Peierls, "Sparse Partial Pivoting in Time Proportional to Arithmetic Operations," *SIAM Journal on Scientific and Statistical Computing*, vol. 9, no. 5, pp. 862-874, 1988. DOI: `10.1137/0909058`.
   - P. R. Amestoy, I. S. Duff, J.-Y. L'Excellent, and J. Koster, "A Fully Asynchronous Multifrontal Solver Using Distributed Dynamic Scheduling," *SIAM Journal on Matrix Analysis and Applications*, vol. 23, no. 1, pp. 15-41, 2001. DOI: `10.1137/S0895479899358194`.
   - T. A. Davis, "Algorithm 832: UMFPACK V4.3 - An Unsymmetric-Pattern Multifrontal Method," *ACM Transactions on Mathematical Software*, vol. 30, no. 2, pp. 196-199, 2004. DOI: `10.1145/992200.992206`.
   - T. A. Davis, *Direct Methods for Sparse Linear Systems*, SIAM, Philadelphia, PA, 2006. DOI: `10.1137/1.9780898718881`.
   - T. A. Davis and E. Palamadai Natarajan, "Algorithm 907: KLU, A Direct Sparse Solver for Circuit Simulation Problems," *ACM Transactions on Mathematical Software*, vol. 37, no. 3, Article 36, pp. 1-17, 2010. DOI: `10.1145/1824801.1824814`.

6. **Dense BLAS-3 Microkernels and Lock-Free Work-Stealing (2005, 2008, 2015)**
   - D. Chase and Y. Lev, "Dynamic Circular Work-Stealing Deque," *Proceedings of the 17th Annual ACM Symposium on Parallelism in Algorithms and Architectures (SPAA)*, pp. 21-28, 2005. DOI: `10.1145/1073970.1073974`.
   - K. Goto and R. A. van de Geijn, "Anatomy of High-Performance Matrix Multiplication," *ACM Transactions on Mathematical Software*, vol. 34, no. 3, Article 12, 2008. DOI: `10.1145/1356052.1356053`.
   - F. G. Van Zee and R. A. van de Geijn, "BLIS: A Framework for Rapidly Instantiating BLAS Functionality," *ACM Transactions on Mathematical Software*, vol. 41, no. 3, Article 14, 2015. DOI: `10.1145/2764454`.

7. **Iterative Refinement, Mixed-Precision GMRES-IR, and Sparse Backward Error (1989, 2002, 2018)**
   - M. Arioli, J. W. Demmel, and I. S. Duff, "Solving Sparse Linear Systems with Sparse Backward Error," *SIAM Journal on Matrix Analysis and Applications*, vol. 10, no. 2, pp. 165-190, 1989. DOI: `10.1137/0610013`.
   - N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM, Philadelphia, PA, 2002. DOI: `10.1137/1.9780898718027`.
   - E. Carson and N. J. Higham, "Accelerating the Solution of Linear Systems by Iterative Refinement in Three Precisions," *SIAM Journal on Scientific Computing*, vol. 40, no. 2, pp. A817-A847, 2018. DOI: `10.1137/17M1140819`.

8. **Sparse Matrix Benchmarks (2011)**
   - T. A. Davis and Y. Hu, "The University of Florida Sparse Matrix Collection," *ACM Transactions on Mathematical Software*, vol. 38, no. 1, Article 1, pp. 1-25, 2011. DOI: `10.1145/2049662.2049663`.
