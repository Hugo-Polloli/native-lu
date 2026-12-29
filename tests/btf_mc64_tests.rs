//! Adversarial verification suite for Pod A:
//! - Duff-Koster MC64 maximum-product bipartite matching and dual scaling
//! - Iterative Ruiz L_inf equilibration and ScalingMode dispatch
//! - Dulmage-Mendelsohn / Tarjan BTF decomposition and block extraction
//! - Unsymmetric fill-reducing orderings: COLAMD, AMD-on-(A+A^T), ND-on-(A+A^T), Auto

use std::collections::HashMap;
use std::path::Path;

use native_lu::matrix::{CscMatrix, TripletMatrix};
use native_lu::ordering::btf::{
    btf_block_stats, btf_decompose, extract_btf_blocks, max_cardinality_matching,
    verify_btf_upper_triangular,
};
use native_lu::ordering::{compute_ordering, compute_ordering_with_matching};
use native_lu::preproc::{
    Mc64Options, RuizOptions, apply_scaling, mc64_match_and_scale,
    mc64_match_and_scale_with_options, preprocess_matrix, ruiz_equilibrate,
};
use native_lu::types::{BtfDecomposition, MatchingResult, OrderingStrategy, ScalingMode};

// Deterministic PRNG (xorshift64*) so all stress tests are 100% reproducible.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn next_signed(&mut self) -> f64 {
        let mag = 0.5 + 9.5 * self.next_f64();
        if (self.next_u64() & 1) == 0 {
            mag
        } else {
            -mag
        }
    }

    fn shuffle(&mut self, slice: &mut [usize]) {
        for i in (1..slice.len()).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }
}

fn assert_valid_bijection(perm: &[usize], inv: Option<&[usize]>, label: &str) {
    let n = perm.len();
    let mut seen = vec![false; n];
    for (new_idx, &old_idx) in perm.iter().enumerate() {
        assert!(
            old_idx < n,
            "{label}: out-of-range perm[{new_idx}] = {old_idx} (n={n})"
        );
        assert!(
            !seen[old_idx],
            "{label}: duplicate index {old_idx} in perm (n={n})"
        );
        seen[old_idx] = true;
    }
    if let Some(inv_p) = inv {
        assert_eq!(inv_p.len(), n, "{label}: inv length mismatch");
        for (new_idx, &old_idx) in perm.iter().enumerate() {
            assert_eq!(
                inv_p[old_idx], new_idx,
                "{label}: inv[perm[{new_idx}]] = {} != {new_idx}",
                inv_p[old_idx]
            );
        }
    }
}

fn verify_mc64_full_rank_invariants(a: &CscMatrix, m: &MatchingResult, tol: f64, label: &str) {
    let n = a.n_cols;
    assert_eq!(a.n_rows, n, "{label}: matrix not square");
    assert_eq!(
        m.structural_rank, n,
        "{label}: expected full structural rank {n}, got {}",
        m.structural_rank
    );
    assert!(m.is_full_rank(), "{label}: is_full_rank() returned false");
    assert_valid_bijection(&m.col_to_row, Some(&m.row_to_col), &format!("{label} mc64"));
    assert_eq!(m.row_scale.len(), n);
    assert_eq!(m.col_scale.len(), n);

    for i in 0..n {
        assert!(
            m.row_scale[i].is_finite() && m.row_scale[i] > 0.0,
            "{label}: invalid row_scale[{i}] = {}",
            m.row_scale[i]
        );
        assert!(
            m.col_scale[i].is_finite() && m.col_scale[i] > 0.0,
            "{label}: invalid col_scale[{i}] = {}",
            m.col_scale[i]
        );
    }

    let mut max_entry = 0.0_f64;
    let mut max_diag_dev = 0.0_f64;

    for j in 0..n {
        let matched_r = m.col_to_row[j];
        let mut found_matched = false;
        let cj = m.col_scale[j];
        for k in a.col_ptr[j]..a.col_ptr[j + 1] {
            let i = a.row_idx[k];
            let v = a.values[k];
            if v == 0.0 {
                continue;
            }
            // Compute |d_r[i] * a_ij * d_c[j]| safely even under extreme scaling.
            let scaled = {
                let p = (m.row_scale[i] * v.abs()) * cj;
                if p.is_finite() && p > 0.0 {
                    p
                } else {
                    (m.row_scale[i].ln() + v.abs().ln() + cj.ln()).exp()
                }
            };
            if scaled > max_entry {
                max_entry = scaled;
            }
            assert!(
                scaled <= 1.0 + tol,
                "{label}: scaled entry ({i}, {j}) = {scaled:.16e} exceeds 1 + {tol:.1e}"
            );
            if i == matched_r {
                found_matched = true;
                let dev = (scaled - 1.0).abs();
                if dev > max_diag_dev {
                    max_diag_dev = dev;
                }
                assert!(
                    dev <= tol,
                    "{label}: matched diagonal ({i}, {j}) scaled = {scaled:.16e}, dev = {dev:.3e} > {tol:.1e}"
                );
            }
        }
        assert!(
            found_matched,
            "{label}: matched entry ({matched_r}, {j}) missing or zero in A!"
        );
    }
    assert!(
        max_entry <= 1.0 + tol && max_diag_dev <= tol,
        "{label}: max_entry={max_entry:.3e}, max_diag_dev={max_diag_dev:.3e}"
    );
}

fn verify_btf_complete(a: &CscMatrix, btf: &BtfDecomposition, label: &str) {
    let n = a.n_cols;
    assert_eq!(a.n_rows, n);
    assert_valid_bijection(&btf.perm_r, None, &format!("{label} perm_r"));
    assert_valid_bijection(&btf.perm_c, None, &format!("{label} perm_c"));
    assert_eq!(btf.block_offsets.len(), btf.num_blocks + 1);
    assert_eq!(btf.block_offsets[0], 0);
    assert_eq!(btf.block_offsets[btf.num_blocks], n);

    let mut inv_r = vec![0usize; n];
    let mut inv_c = vec![0usize; n];
    for new_i in 0..n {
        inv_r[btf.perm_r[new_i]] = new_i;
        inv_c[btf.perm_c[new_i]] = new_i;
    }

    let mut block_of = vec![0usize; n];
    let mut counted_singletons = 0usize;
    let mut counted_max = 0usize;
    for b in 0..btf.num_blocks {
        let s = btf.block_offsets[b];
        let e = btf.block_offsets[b + 1];
        assert!(s < e, "{label}: empty block {b} [{s}..{e})");
        let dim = e - s;
        if dim == 1 {
            counted_singletons += 1;
        }
        if dim > counted_max {
            counted_max = dim;
        }
        for k in s..e {
            block_of[k] = b;
        }
    }
    assert_eq!(btf.singletons, counted_singletons, "{label}: singletons mismatch");
    assert_eq!(btf.max_block_size, counted_max, "{label}: max_block_size mismatch");

    // Verify EVERY entry of A maps to block_of[r_new] <= block_of[c_new] (zero strictly below diagonal blocks)
    let mut expected_entries: HashMap<(usize, usize), f64> = HashMap::with_capacity(a.nnz());
    for old_c in 0..n {
        let new_c = inv_c[old_c];
        let bc = block_of[new_c];
        for k in a.col_ptr[old_c]..a.col_ptr[old_c + 1] {
            let old_r = a.row_idx[k];
            let new_r = inv_r[old_r];
            let br = block_of[new_r];
            assert!(
                br <= bc,
                "{label}: BTF violation! entry old=({old_r},{old_c}) -> new=({new_r},{new_c}) has block {br} > {bc}"
            );
            let prev = expected_entries.insert((new_r, new_c), a.values[k]);
            assert!(prev.is_none(), "{label}: duplicate mapped entry ({new_r}, {new_c})");
        }
    }

    // Verify built-in verifier agrees
    verify_btf_upper_triangular(a, btf)
        .unwrap_or_else(|e| panic!("{label}: verify_btf_upper_triangular failed: {e}"));

    // Verify extract_btf_blocks preserves ALL nonzeros 1-to-1 and supports refresh_values()
    let mut extracted = extract_btf_blocks(a, btf)
        .unwrap_or_else(|e| panic!("{label}: extract_btf_blocks failed: {e}"));
    assert_eq!(extracted.num_blocks(), btf.num_blocks);
    assert_eq!(
        extracted.nnz_diag_blocks + extracted.nnz_upper,
        a.nnz(),
        "{label}: extracted nnz {} + {} != A.nnz() {}",
        extracted.nnz_diag_blocks,
        extracted.nnz_upper,
        a.nnz()
    );

    let mut seen_entries: HashMap<(usize, usize), (f64, usize)> = HashMap::with_capacity(a.nnz());
    for blk in &extracted.blocks {
        match blk {
            native_lu::ordering::btf::BtfBlock::Singleton {
                btf_index,
                value,
                val_idx,
                ..
            } => {
                if let Some(idx) = *val_idx {
                    assert_eq!(*value, a.values[idx], "{label}: singleton val mismatch");
                    assert!(
                        seen_entries.insert((*btf_index, *btf_index), (*value, idx)).is_none(),
                        "{label}: duplicate singleton entry"
                    );
                }
            }
            native_lu::ordering::btf::BtfBlock::Block {
                btf_offset,
                matrix,
                val_map,
                ..
            } => {
                matrix.validate().unwrap();
                assert_eq!(val_map.len(), matrix.nnz());
                for lc in 0..matrix.n_cols {
                    for p in matrix.col_ptr[lc]..matrix.col_ptr[lc + 1] {
                        let lr = matrix.row_idx[p];
                        let gr = btf_offset + lr;
                        let gc = btf_offset + lc;
                        let idx = val_map[p];
                        assert_eq!(matrix.values[p], a.values[idx], "{label}: block val_map mismatch");
                        assert!(
                            seen_entries.insert((gr, gc), (matrix.values[p], idx)).is_none(),
                            "{label}: duplicate block entry ({gr}, {gc})"
                        );
                    }
                }
            }
        }
    }
    for gc in 0..n {
        let bc = block_of[gc];
        let b_start = btf.block_offsets[bc];
        for p in extracted.upper_col_ptr[gc]..extracted.upper_col_ptr[gc + 1] {
            let gr = extracted.upper_row_idx[p];
            assert!(
                gr < b_start,
                "{label}: upper off-diag entry ({gr}, {gc}) not strictly above block start {b_start}"
            );
            let idx = extracted.upper_val_map[p];
            assert_eq!(extracted.upper_val[p], a.values[idx], "{label}: upper val_map mismatch");
            assert!(
                seen_entries.insert((gr, gc), (extracted.upper_val[p], idx)).is_none(),
                "{label}: duplicate upper entry ({gr}, {gc})"
            );
        }
    }

    assert_eq!(
        seen_entries.len(),
        expected_entries.len(),
        "{label}: 1-to-1 nonzero count mismatch"
    );
    for (coord, &val) in &expected_entries {
        let &(got_val, _) = seen_entries
            .get(coord)
            .unwrap_or_else(|| panic!("{label}: missing entry at {coord:?}"));
        assert_eq!(got_val, val, "{label}: value mismatch at {coord:?}");
    }

    // Test refresh_values() updates every block & upper entry accurately
    let scaled_vals: Vec<f64> = a.values.iter().enumerate().map(|(k, &v)| v * 2.5 + (k as f64) * 1e-6).collect();
    extracted.refresh_values(&scaled_vals).unwrap();
    for blk in &extracted.blocks {
        match blk {
            native_lu::ordering::btf::BtfBlock::Singleton { value, val_idx, .. } => {
                if let Some(idx) = *val_idx {
                    assert_eq!(*value, scaled_vals[idx]);
                }
            }
            native_lu::ordering::btf::BtfBlock::Block { matrix, val_map, .. } => {
                for (p, &idx) in val_map.iter().enumerate() {
                    assert_eq!(matrix.values[p], scaled_vals[idx]);
                }
            }
        }
    }
    for (p, &idx) in extracted.upper_val_map.iter().enumerate() {
        assert_eq!(extracted.upper_val[p], scaled_vals[idx]);
    }

    let stats = btf_block_stats(btf, 64);
    assert_eq!(stats.singletons + stats.small_blocks + stats.large_blocks, stats.num_blocks);
}

// =============================================================================
// 1. MC64 Zero-Diagonal & Extreme-Scaling Tests
// =============================================================================

#[test]
fn test_mc64_permutation_and_shifted_cycles() {
    let mut rng = Rng::new(0xA11CE_0001);
    for &n in &[1usize, 2, 7, 32, 128, 400] {
        // Pure random permutation matrix with wild magnitudes 1e-15..1e15
        let mut p: Vec<usize> = (0..n).collect();
        rng.shuffle(&mut p);
        let mut trip = TripletMatrix::new(n, n);
        for j in 0..n {
            let exp = -15.0 + 30.0 * rng.next_f64();
            let sign = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
            trip.push(p[j], j, sign * 10.0_f64.powf(exp));
        }
        let a = trip.to_csc().unwrap();
        let m = mc64_match_and_scale(&a).unwrap();
        verify_mc64_full_rank_invariants(&a, &m, 1e-11, &format!("perm_{n}"));
        for j in 0..n {
            assert_eq!(m.col_to_row[j], p[j], "perm_{n}: wrong unique match at col {j}");
        }
    }

    // Shifted multi-diagonal cycle with STRICTLY ZERO diagonal
    for &n in &[16usize, 100, 350] {
        let mut trip = TripletMatrix::new(n, n);
        for j in 0..n {
            trip.push((j + 1) % n, j, 5.0 * rng.next_signed());
            trip.push((j + 2) % n, j, 0.3 * rng.next_signed());
            trip.push((j + n - 1) % n, j, 2.0 * rng.next_signed());
            trip.push((j + 5) % n, j, 1e-6 * rng.next_signed());
        }
        let a = trip.to_csc().unwrap();
        let m = mc64_match_and_scale(&a).unwrap();
        verify_mc64_full_rank_invariants(&a, &m, 1e-11, &format!("shifted_cycle_{n}"));
    }
}

#[test]
fn test_mc64_saddle_point_kkt_unsymmetric() {
    // Unsymmetric saddle-point / KKT matrix:
    //   [ H   B^T ]
    //   [ C    0  ]   where H is p x p (even with zero diagonal entries!),
    //                 B is q x p, C is q x p (unsymmetric: C != B), bottom-right is ZERO!
    let mut rng = Rng::new(0x5ADD_1E01);
    for &(p, q) in &[(10usize, 5usize), (40, 20), (120, 50)] {
        let n = p + q;
        let mut trip = TripletMatrix::new(n, n);
        // H block: sparse unsymmetric with 50% zero diagonal
        for j in 0..p {
            if j % 2 == 0 {
                trip.push(j, j, 10.0 * rng.next_signed());
            }
            trip.push((j + 1) % p, j, 3.0 * rng.next_signed());
            if j >= 2 {
                trip.push(j - 2, j, 0.7 * rng.next_signed());
            }
        }
        // Full-rank B^T (p x q) and C (q x p) with different patterns & scales
        for r in 0..q {
            let c1 = (2 * r) % p;
            let c2 = (2 * r + 1) % p;
            let c3 = (3 * r + 7) % p;
            // C block (rows p..p+q, cols 0..p)
            trip.push(p + r, c1, 1e4 * rng.next_signed());
            trip.push(p + r, c2, 1e-2 * rng.next_signed());
            trip.push(p + r, c3, 5.0 * rng.next_signed());
            // B^T block (rows 0..p, cols p..p+q)
            trip.push(c1, p + r, 1e-4 * rng.next_signed());
            trip.push(c2, p + r, 1e3 * rng.next_signed());
        }
        let a = trip.to_csc().unwrap();
        let m = mc64_match_and_scale(&a).unwrap();
        verify_mc64_full_rank_invariants(&a, &m, 1e-11, &format!("kkt_{p}_{q}"));
    }
}

#[test]
fn test_mc64_random_bipartite_extreme_weights_and_ruiz() {
    let mut rng = Rng::new(0xB1BA_717E);
    for &(n, extra_per_col) in &[(50usize, 5usize), (200, 8), (400, 10)] {
        let mut planted: Vec<usize> = (0..n).collect();
        rng.shuffle(&mut planted);
        let mut trip = TripletMatrix::new(n, n);
        // Plant a perfect matching plus extreme random bipartite edges (1e-15..1e15)
        for j in 0..n {
            let exp_p = -10.0 + 20.0 * rng.next_f64();
            trip.push(planted[j], j, rng.next_signed() * 10.0_f64.powf(exp_p));
            for _ in 0..extra_per_col {
                let r = rng.next_usize(n);
                let exp = -15.0 + 30.0 * rng.next_f64();
                trip.push(r, j, rng.next_signed() * 10.0_f64.powf(exp));
            }
        }
        let a = trip.to_csc().unwrap();
        let m = mc64_match_and_scale(&a).unwrap();
        verify_mc64_full_rank_invariants(&a, &m, 1e-11, &format!("bipartite_{n}"));

        // Verify Mc64ThenRuiz and Ruiz produce finite positive scales and equilibrated norms
        let m_ruiz = preprocess_matrix(&a, ScalingMode::Mc64ThenRuiz).unwrap();
        assert_eq!(m_ruiz.structural_rank, n);
        let scaled = apply_scaling(&a, &m_ruiz.row_scale, &m_ruiz.col_scale).unwrap();
        let mut rmax = vec![0.0_f64; n];
        let mut cmax = vec![0.0_f64; n];
        for j in 0..n {
            for k in scaled.col_ptr[j]..scaled.col_ptr[j + 1] {
                let v = scaled.values[k].abs();
                rmax[scaled.row_idx[k]] = rmax[scaled.row_idx[k]].max(v);
                cmax[j] = cmax[j].max(v);
            }
        }
        for i in 0..n {
            assert!(
                rmax[i] >= 0.5 && rmax[i] <= 2.0,
                "bipartite_{n}: Mc64ThenRuiz row {i} norm {} out of [0.5, 2.0]",
                rmax[i]
            );
            assert!(
                cmax[i] >= 0.5 && cmax[i] <= 2.0,
                "bipartite_{n}: Mc64ThenRuiz col {i} norm {} out of [0.5, 2.0]",
                cmax[i]
            );
        }

        let (dr, dc) = ruiz_equilibrate(&a);
        assert!(dr.iter().all(|v| v.is_finite() && *v > 0.0));
        assert!(dc.iter().all(|v| v.is_finite() && *v > 0.0));
        let _ = RuizOptions::default();
    }
}

#[test]
fn test_mc64_structurally_singular_cases() {
    // Case 1: Empty column & empty row (rank = n - 1)
    {
        let n = 10;
        let mut trip = TripletMatrix::new(n, n);
        for i in 0..n {
            if i != 4 {
                trip.push(i, i, 2.0);
            }
        }
        trip.push(2, 5, 1.0);
        let a = trip.to_csc().unwrap();
        let m = mc64_match_and_scale(&a).unwrap();
        assert_eq!(m.structural_rank, n - 1);
        assert!(!m.is_full_rank());
        assert_valid_bijection(&m.col_to_row, Some(&m.row_to_col), "empty_col");
        assert!(m.row_scale.iter().all(|v| v.is_finite() && *v > 0.0));
        assert!(m.col_scale.iter().all(|v| v.is_finite() && *v > 0.0));
    }

    // Case 2: Hall's theorem violation: 4 columns only touch 2 rows (rank = n - 2)
    {
        let n = 12;
        let mut trip = TripletMatrix::new(n, n);
        // Columns 0..4 only have entries in rows 0 and 1
        for j in 0..4 {
            trip.push(0, j, (j + 1) as f64);
            trip.push(1, j, (j + 2) as f64 * 1e3);
        }
        // Remaining 8 columns form full matching on rows 4..12 (rows 2, 3 untouched!)
        for j in 4..n {
            trip.push(j, j, 5.0);
            trip.push(0, j, 0.1);
        }
        let a = trip.to_csc().unwrap();
        let m = mc64_match_and_scale(&a).unwrap();
        assert_eq!(m.structural_rank, n - 2, "Hall violation should have rank {}", n - 2);
        assert_valid_bijection(&m.col_to_row, Some(&m.row_to_col), "hall_violation");
        assert!(m.row_scale.iter().all(|v| v.is_finite() && *v > 0.0));
        assert!(m.col_scale.iter().all(|v| v.is_finite() && *v > 0.0));
    }

    // Case 3: Explicit stored 0.0 entries on diagonal (must NOT match structural zero!)
    {
        let n = 6;
        let mut trip = TripletMatrix::new(n, n);
        for i in 0..n {
            trip.push(i, i, if i == 3 { 0.0 } else { 3.0 });
        }
        let a = trip.to_csc().unwrap();
        let m = mc64_match_and_scale(&a).unwrap();
        assert_eq!(m.structural_rank, n - 1, "explicit stored 0.0 must not be matched");
        assert_valid_bijection(&m.col_to_row, Some(&m.row_to_col), "explicit_zero");
    }

    // Case 4: All-zero matrix (rank = 0)
    {
        let n = 5;
        let a = CscMatrix::new(n, n, vec![0; n + 1], vec![], vec![]).unwrap();
        let m = mc64_match_and_scale(&a).unwrap();
        assert_eq!(m.structural_rank, 0);
        assert_valid_bijection(&m.col_to_row, Some(&m.row_to_col), "all_zero");
    }

    // Case 5: Zero tol filtering
    {
        let n = 4;
        let mut trip = TripletMatrix::new(n, n);
        for i in 0..n {
            trip.push(i, i, if i == 2 { 1e-20 } else { 1.0 });
        }
        let a = trip.to_csc().unwrap();
        let opts = Mc64Options {
            zero_tol: 1e-12,
            ..Mc64Options::default()
        };
        let m = mc64_match_and_scale_with_options(&a, opts).unwrap();
        assert_eq!(m.structural_rank, n - 1);
    }
}

// =============================================================================
// 2. BTF Decomposition Tests
// =============================================================================

#[test]
fn test_btf_triangular_and_block_upper_scrambled() {
    let mut rng = Rng::new(0xB7F0_0001);

    // Lower-triangular matrix -> scrambled -> must decompose into n singletons!
    for &n in &[1usize, 10, 80] {
        let mut trip = TripletMatrix::new(n, n);
        for j in 0..n {
            trip.push(j, j, 2.0 + j as f64);
            for i in (j + 1)..n.min(j + 6) {
                trip.push(i, j, rng.next_signed());
            }
        }
        let tri = trip.to_csc().unwrap();
        let mut pr: Vec<usize> = (0..n).collect();
        let mut pc: Vec<usize> = (0..n).collect();
        rng.shuffle(&mut pr);
        rng.shuffle(&mut pc);
        let scrambled = tri.permute(&pr, &pc).unwrap();

        let mc = mc64_match_and_scale(&scrambled).unwrap();
        assert_eq!(mc.structural_rank, n);
        let btf = btf_decompose(&scrambled, Some(&mc)).unwrap();
        assert_eq!(btf.num_blocks, n, "triangular_{n}: expected {n} singletons");
        assert_eq!(btf.singletons, n);
        verify_btf_complete(&scrambled, &btf, &format!("triangular_{n}"));

        // Also test BTF with fallback Hopcroft-Karp (matching = None)
        let btf_hk = btf_decompose(&scrambled, None).unwrap();
        assert_eq!(btf_hk.num_blocks, n);
        verify_btf_complete(&scrambled, &btf_hk, &format!("triangular_hk_{n}"));
    }

    // Circuit-like DAG of SCC blocks with known sizes + random upper couplings, then scrambled
    let block_sizes = [1usize, 1, 5, 1, 12, 3, 25, 1, 1, 8, 17, 1];
    let n: usize = block_sizes.iter().sum();
    let mut trip = TripletMatrix::new(n, n);
    let mut off = 0usize;
    let mut offsets = vec![0usize];
    for &sz in &block_sizes {
        // Make each diagonal block strongly connected via directed cycle + chords
        for local in 0..sz {
            let g = off + local;
            trip.push(g, g, 4.0 + rng.next_f64());
            if sz > 1 {
                let nxt = off + (local + 1) % sz;
                trip.push(nxt, g, rng.next_signed());
                if sz >= 4 {
                    let chord = off + (local + 2) % sz;
                    trip.push(chord, g, 0.5 * rng.next_signed());
                }
            }
        }
        off += sz;
        offsets.push(off);
    }
    // Add strictly upper off-diagonal couplings between blocks (br < bc)
    for bc in 1..block_sizes.len() {
        for br in 0..bc {
            if (rng.next_u64() % 3) == 0 {
                let r = offsets[br] + rng.next_usize(block_sizes[br]);
                let c = offsets[bc] + rng.next_usize(block_sizes[bc]);
                trip.push(r, c, 0.25 * rng.next_signed());
            }
        }
    }
    let orig = trip.to_csc().unwrap();

    // Randomly scramble rows AND columns (destroying diagonal and upper-triangular layout)
    let mut pr: Vec<usize> = (0..n).collect();
    let mut pc: Vec<usize> = (0..n).collect();
    rng.shuffle(&mut pr);
    rng.shuffle(&mut pc);
    let scrambled = orig.permute(&pr, &pc).unwrap();

    let mc = mc64_match_and_scale(&scrambled).unwrap();
    verify_mc64_full_rank_invariants(&scrambled, &mc, 1e-11, "dag_scc_circuit");
    let btf = btf_decompose(&scrambled, Some(&mc)).unwrap();
    verify_btf_complete(&scrambled, &btf, "dag_scc_circuit");

    // Check multiset of block sizes matches our constructed SCCs exactly!
    let mut got_sizes: Vec<usize> = (0..btf.num_blocks)
        .map(|b| btf.block_offsets[b + 1] - btf.block_offsets[b])
        .collect();
    got_sizes.sort_unstable();
    let mut exp_sizes = block_sizes.to_vec();
    exp_sizes.sort_unstable();
    assert_eq!(got_sizes, exp_sizes, "SCC block size multiset mismatch!");
}

#[test]
fn parallel_diagonal_probe_keeps_structural_decisions_and_scales() {
    use native_lu::numeric::multifrontal::{HybridPlan, hybrid_analyze};
    use native_lu::parallel::DagPool;
    use native_lu::{LuError, LuOptions};

    let n = 65_536;
    let analyze = |a: &CscMatrix, workers: usize| {
        let options = LuOptions {
            num_threads: workers,
            ordering: OrderingStrategy::Natural,
            ..Default::default()
        };
        hybrid_analyze(a, &options, &DagPool::new(workers))
    };
    for width in [n, 8] {
        let mut triplets = TripletMatrix::new(n, n);
        for j in 0..n {
            let base = j / width * width;
            let scale = if j % 3 == 0 { 1e5 } else { 1. };
            for (shift, coefficient) in [(0, 8.), (1, -0.5), (2, 0.25)] {
                let r = base + (j + shift) % width;
                // Swap two rows in one group, leaving the underlying
                // ring nonsingular but disrupting the diagonal.
                let i = if r < 2 { 1 - r } else { r };
                triplets.push(i, j, coefficient * scale);
            }
        }
        let mut a = triplets.to_csc().unwrap();
        let serial = analyze(&a, 1).unwrap();
        let parallel = analyze(&a, 2).unwrap();
        for plan in [&serial.plan, &parallel.plan] {
            assert_eq!(matches!(plan, HybridPlan::BtfKlu { .. }), width < n);
        }
        assert_eq!(serial.matching, parallel.matching);
        // Keep the stored pattern and eliminate every usable entry
        // in one column. The structural error must take precedence.
        a.values[..a.col_ptr[1]].fill(0.);
        for workers in [1, 2] {
            assert!(matches!(
                analyze(&a, workers),
                Err(LuError::StructurallySingular { rank, .. }) if rank == n - 1
            ));
        }
    }
}

#[test]
fn test_btf_deep_chain_stack_safety() {
    // 50,000-node bidiagonal chain + one giant cycle at the end:
    // would overflow default stack if Tarjan SCC were recursive!
    let n = 50_000usize;
    let mut col_ptr = Vec::with_capacity(n + 1);
    let mut row_idx = Vec::with_capacity(2 * n);
    let mut values = Vec::with_capacity(2 * n);
    col_ptr.push(0);
    for j in 0..n {
        if j > 0 {
            row_idx.push(j - 1);
            values.push(-0.5);
        }
        row_idx.push(j);
        values.push(2.0);
        col_ptr.push(row_idx.len());
    }
    let a = CscMatrix::new(n, n, col_ptr, row_idx, values).unwrap();
    let m = max_cardinality_matching(&a).unwrap();
    assert_eq!(m.structural_rank, n);
    let btf = btf_decompose(&a, Some(&m)).unwrap();
    assert_eq!(btf.num_blocks, n);
    assert_eq!(btf.singletons, n);
    verify_btf_upper_triangular(&a, &btf).unwrap();
}

// =============================================================================
// 3. Ordering Bijection & Fill Quality Tests (COLAMD, AMD, ND, Auto)
// =============================================================================

fn build_2d_grid_unsym(nx: usize, ny: usize) -> CscMatrix {
    let n = nx * ny;
    let mut trip = TripletMatrix::new(n, n);
    for y in 0..ny {
        for x in 0..nx {
            let u = y * nx + x;
            trip.push(u, u, 4.5);
            if x + 1 < nx {
                trip.push(u, u + 1, -1.5);
                trip.push(u + 1, u, -0.5);
            }
            if y + 1 < ny {
                trip.push(u, u + nx, -1.2);
                trip.push(u + nx, u, -0.8);
            }
        }
    }
    trip.to_csc().unwrap()
}

fn build_3d_grid_unsym(nx: usize, ny: usize, nz: usize) -> CscMatrix {
    let n = nx * ny * nz;
    let mut trip = TripletMatrix::new(n, n);
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let u = (z * ny + y) * nx + x;
                trip.push(u, u, 7.0);
                if x + 1 < nx {
                    trip.push(u, u + 1, -1.4);
                    trip.push(u + 1, u, -0.6);
                }
                if y + 1 < ny {
                    trip.push(u, u + nx, -1.3);
                    trip.push(u + nx, u, -0.7);
                }
                if z + 1 < nz {
                    trip.push(u, u + nx * ny, -1.2);
                    trip.push(u + nx * ny, u, -0.8);
                }
            }
        }
    }
    trip.to_csc().unwrap()
}

fn build_arrow_unsym(n: usize) -> CscMatrix {
    let mut trip = TripletMatrix::new(n, n);
    for i in 0..n {
        trip.push(i, i, 10.0);
    }
    // Dense row 0 and dense column 0 (classic worst case if ordered first!)
    for k in 1..n {
        trip.push(0, k, 0.5);
        trip.push(k, 0, -0.25);
    }
    trip.to_csc().unwrap()
}

fn build_disconnected_unsym() -> CscMatrix {
    // 4 disconnected components: isolated singleton, 2x2 block, 5x5 cycle, 15x15 2D patch
    let n = 1 + 2 + 5 + 16;
    let mut trip = TripletMatrix::new(n, n);
    // Comp 0: isolated node 0
    trip.push(0, 0, 3.0);
    // Comp 1: 2x2 unsymmetric block [1..3)
    trip.push(1, 1, 2.0);
    trip.push(2, 2, 2.0);
    trip.push(1, 2, -1.0);
    // Comp 2: 5-cycle [3..8)
    for k in 0..5 {
        trip.push(3 + k, 3 + k, 3.0);
        trip.push(3 + (k + 1) % 5, 3 + k, -1.0);
    }
    // Comp 3: 4x4 grid [8..24)
    for y in 0..4 {
        for x in 0..4 {
            let u = 8 + y * 4 + x;
            trip.push(u, u, 4.0);
            if x + 1 < 4 {
                trip.push(u, u + 1, -1.0);
                trip.push(u + 1, u, -0.5);
            }
            if y + 1 < 4 {
                trip.push(u, u + 4, -1.0);
                trip.push(u + 4, u, -0.5);
            }
        }
    }
    trip.to_csc().unwrap()
}

fn build_random_sparse_unsym(n: usize, avg_deg: usize, seed: u64) -> CscMatrix {
    let mut rng = Rng::new(seed);
    let mut trip = TripletMatrix::new(n, n);
    for j in 0..n {
        trip.push(j, j, 5.0);
        for _ in 0..avg_deg {
            let r = rng.next_usize(n);
            trip.push(r, j, rng.next_signed());
        }
    }
    trip.to_csc().unwrap()
}

#[test]
fn test_orderings_valid_bijections_across_graph_families() {
    let cases: Vec<(&str, CscMatrix)> = vec![
        ("empty_0", CscMatrix::new(0, 0, vec![0], vec![], vec![]).unwrap()),
        ("single_1", CscMatrix::new(1, 1, vec![0, 1], vec![0], vec![1.0]).unwrap()),
        ("random_sparse_200", build_random_sparse_unsym(200, 6, 0x1234)),
        ("arrow_300", build_arrow_unsym(300)),
        ("grid_2d_20x20", build_2d_grid_unsym(20, 20)),
        ("grid_3d_8x8x8", build_3d_grid_unsym(8, 8, 8)),
        ("disconnected", build_disconnected_unsym()),
    ];

    let strategies = [
        OrderingStrategy::Natural,
        OrderingStrategy::Colamd,
        OrderingStrategy::AmdAat,
        OrderingStrategy::NestedDissection,
        OrderingStrategy::Auto,
    ];

    for (name, a) in &cases {
        for &strat in &strategies {
            let res = compute_ordering(a, strat, 4);
            assert_ne!(
                res.strategy_used,
                OrderingStrategy::Auto,
                "{name}/{strat:?}: strategy_used must be concrete"
            );
            assert_valid_bijection(
                &res.perm_c,
                Some(&res.inv_perm_c),
                &format!("{name}/{strat:?}"),
            );
        }
    }

    // Verify arrow hub (vertex 0) is ordered LAST (or near-last) by COLAMD and AMD so fill stays O(n)!
    let arrow = build_arrow_unsym(300);
    for strat in [OrderingStrategy::Colamd, OrderingStrategy::AmdAat] {
        let res = compute_ordering(&arrow, strat, 1);
        let pos_hub = res.inv_perm_c[0];
        assert!(
            pos_hub >= 295,
            "arrow/{strat:?}: dense hub vertex 0 ordered too early at pos {pos_hub} (expected near 299)"
        );
    }
}

// =============================================================================
// 4. Real SuiteSparse smoke_20 Stress Tests for MC64 + BTF + Orderings
// =============================================================================

#[test]
#[ignore = "requires downloaded SuiteSparse matrices"]
fn test_real_suitesparse_smoke_mc64_btf_orderings() {
    // Representative zero-diagonal, circuit-BTF, chemical, TCAD, and CFD matrices from smoke_20
    let smoke_files = [
        "benches/matrices/orsirr_1.mtx",
        "benches/matrices/fpga_dcop_01.mtx",
        "benches/matrices/west2021.mtx",
        "benches/matrices/sinc12.mtx",
        "benches/matrices/lhr10.mtx",
        "benches/matrices/circuit_3.mtx",
        "benches/matrices/garon2.mtx",
        "benches/matrices/bayer04.mtx",
    ];

    let mut tested = 0usize;
    for rel in &smoke_files {
        let path = Path::new(rel);
        if !path.exists() {
            continue;
        }
        tested += 1;
        let a = CscMatrix::from_mtx_file(path)
            .unwrap_or_else(|e| panic!("failed loading {rel}: {e}"));
        let mc = mc64_match_and_scale(&a)
            .unwrap_or_else(|e| panic!("mc64 failed on {rel}: {e}"));
        verify_mc64_full_rank_invariants(&a, &mc, 1e-11, rel);

        let btf = btf_decompose(&a, Some(&mc))
            .unwrap_or_else(|e| panic!("btf failed on {rel}: {e}"));
        verify_btf_complete(&a, &btf, rel);

        // Verify orderings with MC64 matching on smaller smoke matrices
        if a.n_cols <= 15_000 {
            for strat in [
                OrderingStrategy::Colamd,
                OrderingStrategy::AmdAat,
                OrderingStrategy::NestedDissection,
                OrderingStrategy::Auto,
            ] {
                let ord = compute_ordering_with_matching(&a, Some(&mc.row_to_col), strat, 4);
                assert_valid_bijection(
                    &ord.perm_c,
                    Some(&ord.inv_perm_c),
                    &format!("{rel}/{strat:?}"),
                );
            }
        }
    }
    assert!(
        tested > 0,
        "expected benches/matrices/ smoke_20 matrices to exist on disk"
    );
}
