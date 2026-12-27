//! Native pure-Rust COLAMD (Column Approximate Minimum Degree, Davis-Gilbert-Larimore-Ng
//! ACM TOMS 2004, Algorithm 836).
//!
//! Computes a fill-reducing column permutation `perm_c` (`perm_c[new] = old`) for a general
//! `m x n` sparse matrix `A` directly on the bipartite column-row graph WITHOUT explicitly
//! forming `A^T A`.
//!
//! Key features:
//! - Aggressive dense-row (`max(16, 10 * sqrt(n_cols))`) and dense-column
//!   (`max(16, 10 * sqrt(n_rows))`) stripping so circuit/arrow/KKT matrices with global
//!   ground or supply constraints never degrade to `O(n^2)`.
//! - Exact bipartite quotient-graph evolution with `O(|R \cap pivrow|)` set-difference
//!   external degree approximation and aggressive row absorption.
//! - Mass elimination of columns whose remaining rows are completely absorbed into `pivrow`.
//! - Generation-stamped zero-clear hash table for supercolumn detection (merging
//!   indistinguishable columns into supervariables).
//! - Separate in-place column workspace (`a_col`, never grows!) and `O(pfree)` linear-time
//!   garbage-collected row workspace (`a_row`).

use crate::matrix::CscMatrix;

const EMPTY: i32 = -1;
const ROW_DEAD: i32 = -1;
const HASH_MIX: u32 = 0x9E37_79B1;

const COL_ALIVE: u8 = 0;
const COL_DEAD_PRINCIPAL: u8 = 1;
const COL_DEAD_NONPRINCIPAL: u8 = 2;
const COL_DENSE: u8 = 3;
const COL_EMPTY: u8 = 4;

/// Default SuiteSparse COLAMD dense-row knob (`dense_row = max(16, floor(10 * sqrt(n_cols)))`).
pub const DEFAULT_DENSE_ROW_KNOB: f64 = 10.0;
/// Default SuiteSparse COLAMD dense-col knob (`dense_col = max(16, floor(10 * sqrt(n_rows)))`).
pub const DEFAULT_DENSE_COL_KNOB: f64 = 10.0;

#[repr(C)]
#[derive(Clone, Copy)]
struct ColamdCol {
    start: i32,
    length: i32,
    /// `> 0`: alive principal column (supercolumn width).
    /// `< 0`: alive principal column currently inside `pivrow` (negated width).
    /// `== 0`: dead column (eliminated, non-principal merged, dense, or empty).
    thickness: i32,
    /// Non-principal column's parent column ID, or `EMPTY`.
    parent: i32,
    /// Approximate external degree score when alive (`0..n_cols`).
    score: i32,
    /// Doubly-linked list links in degree bucket `head[score]`; `next` is also used for
    /// hash chains during supercolumn detection while columns are unlinked from buckets.
    prev: i32,
    next: i32,
    /// Order-independent hash of external live rows for supercolumn detection.
    hash: u32,
    state: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ColamdRow {
    start: i32,
    length: i32,
    /// Exact sum of `thickness` of live principal columns in this row.
    degree: i32,
    /// `ROW_DEAD (-1)` if killed; otherwise timestamp / set-difference accumulator.
    mark: i32,
    /// Temporary storage for `a_row[start]` during `O(pfree)` in-place garbage collection.
    first_col: i32,
}

#[repr(C, align(8))]
#[derive(Clone, Copy)]
struct HashSlot {
    stamp: u32,
    head: i32,
}

#[inline(always)]
fn unlink_bucket(c: usize, score: usize, head: &mut [i32], cols: &mut [ColamdCol]) {
    let prev = cols[c].prev;
    let next = cols[c].next;
    if prev != EMPTY {
        cols[prev as usize].next = next;
    } else {
        head[score] = next;
    }
    if next != EMPTY {
        cols[next as usize].prev = prev;
    }
    cols[c].prev = EMPTY;
    cols[c].next = EMPTY;
}

#[inline(always)]
fn push_bucket(c: usize, score: usize, head: &mut [i32], cols: &mut [ColamdCol]) {
    let old_head = head[score];
    cols[c].prev = EMPTY;
    cols[c].next = old_head;
    if old_head != EMPTY {
        cols[old_head as usize].prev = c as i32;
    }
    head[score] = c as i32;
}

#[cold]
fn clear_mark(rows: &mut [ColamdRow], tag_mark: &mut i32) {
    for r in rows.iter_mut() {
        if r.mark != ROW_DEAD {
            r.mark = 0;
        }
    }
    *tag_mark = 1;
}

/// Linear-time `O(pfree)` in-place garbage collection of `a_row`, filtering out dead columns
/// from surviving rows on the fly.
#[cold]
fn garbage_collect_rows(
    a_row: &mut [i32],
    rows: &mut [ColamdRow],
    cols: &[ColamdCol],
    pfree: &mut usize,
) {
    // Pass 1: tag the first slot of every live non-empty row with `-(r as i32) - 2 <= -2`.
    for (r_idx, r) in rows.iter_mut().enumerate() {
        if r.mark != ROW_DEAD && r.length > 0 {
            let s = r.start as usize;
            r.first_col = a_row[s];
            a_row[s] = -(r_idx as i32) - 2;
        }
    }

    // Pass 2: compact forward from `0..pfree`. Every normal entry is a column index `>= 0`.
    let old_pfree = *pfree;
    let mut psrc = 0usize;
    let mut pdst = 0usize;
    while psrc < old_pfree {
        let entry = a_row[psrc];
        if entry >= 0 {
            // Dead slot belonging to a killed or previously moved row.
            psrc += 1;
            continue;
        }
        let r_idx = (-entry - 2) as usize;
        let old_len = rows[r_idx].length as usize;
        a_row[psrc] = rows[r_idx].first_col;

        let new_start = pdst;
        let end = psrc + old_len;
        for q in psrc..end {
            let c = a_row[q] as usize;
            if cols[c].thickness != 0 {
                a_row[pdst] = c as i32;
                pdst += 1;
            }
        }
        let new_len = pdst - new_start;
        rows[r_idx].start = new_start as i32;
        rows[r_idx].length = new_len as i32;
        if new_len == 0 {
            rows[r_idx].mark = ROW_DEAD;
        }
        psrc = end;
    }

    *pfree = pdst;
}

/// Compute a COLAMD column permutation `perm_c[new] = old` for a `CscMatrix`.
pub fn compute_colamd_csc(csc: &CscMatrix) -> Vec<usize> {
    compute_colamd(csc.n_rows, csc.n_cols, &csc.col_ptr, &csc.row_idx)
}

/// Compute a COLAMD column permutation `perm_c[new] = old` for a general `n_rows x n_cols`
/// matrix in 0-based CSC format, using default dense-row/dense-column thresholds.
pub fn compute_colamd(
    n_rows: usize,
    n_cols: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
) -> Vec<usize> {
    compute_colamd_with_knobs(
        n_rows,
        n_cols,
        col_ptr,
        row_idx,
        DEFAULT_DENSE_ROW_KNOB,
        DEFAULT_DENSE_COL_KNOB,
    )
}

/// Compute a COLAMD column permutation `perm_c[new] = old` with explicit dense-row and
/// dense-column knobs (`dense_row = max(16, floor(dense_row_knob * sqrt(n_cols)))`,
/// `dense_col = max(16, floor(dense_col_knob * sqrt(n_rows)))`).
pub fn compute_colamd_with_knobs(
    n_rows: usize,
    n_cols: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    dense_row_knob: f64,
    dense_col_knob: f64,
) -> Vec<usize> {
    assert!(
        n_cols < (i32::MAX as usize) - 4 && n_rows < (i32::MAX as usize) - 4,
        "compute_colamd: dimensions ({n_rows}x{n_cols}) exceed 32-bit workspace limit"
    );
    assert_eq!(
        col_ptr.len(),
        n_cols + 1,
        "compute_colamd: col_ptr length {} != n_cols + 1 ({})",
        col_ptr.len(),
        n_cols + 1
    );
    assert_eq!(
        col_ptr[0], 0,
        "compute_colamd: col_ptr[0] ({}) != 0",
        col_ptr[0]
    );
    for j in 0..n_cols {
        assert!(
            col_ptr[j] <= col_ptr[j + 1],
            "compute_colamd: non-monotonic col_ptr at col {j}: {} > {}",
            col_ptr[j],
            col_ptr[j + 1]
        );
    }
    assert!(
        col_ptr[n_cols] <= row_idx.len(),
        "compute_colamd: col_ptr[n_cols] ({}) > row_idx.len() ({})",
        col_ptr[n_cols],
        row_idx.len()
    );

    if n_cols == 0 {
        return Vec::new();
    }
    if n_cols == 1 {
        return vec![0];
    }
    if n_rows == 0 || col_ptr[n_cols] == 0 {
        return (0..n_cols).collect();
    }

    // -------------------------------------------------------------------------
    // 1. Dense-column & dense-row thresholds (TOMS 2004 Algorithm 836)
    // -------------------------------------------------------------------------
    let dense_row = if dense_row_knob < 0.0 {
        n_cols
    } else {
        ((dense_row_knob * (n_cols as f64).sqrt()) as usize)
            .max(16)
            .min(n_cols)
    };
    let dense_col = if dense_col_knob < 0.0 {
        n_rows
    } else {
        ((dense_col_knob * (n_rows as f64).sqrt()) as usize)
            .max(16)
            .min(n_rows)
    };

    // -------------------------------------------------------------------------
    // 2. Pass 1: Clean/dedup input columns, classify dense columns, count row degrees
    // -------------------------------------------------------------------------
    let mut is_dense_col = vec![false; n_cols];
    let mut dense_cols: Vec<(usize, usize)> = Vec::new();
    let mut row_deg = vec![0usize; n_rows];
    let mut col_clean_len = vec![0usize; n_cols];
    let mut dirty = false;
    let mut last_seen: Vec<u32> = Vec::new();

    for j in 0..n_cols {
        let start = col_ptr[j];
        let end = col_ptr[j + 1];
        let cnt = end - start;
        if cnt == 0 {
            continue;
        }

        let mut ok = true;
        let first = row_idx[start];
        if first >= n_rows {
            ok = false;
        }
        let mut prev = first;
        for &r in &row_idx[(start + 1)..end] {
            if r <= prev || r >= n_rows {
                ok = false;
                break;
            }
            prev = r;
        }

        let unique_len = if ok {
            cnt
        } else {
            dirty = true;
            if last_seen.is_empty() {
                last_seen = vec![u32::MAX; n_rows];
            }
            let tag = j as u32;
            let mut ucnt = 0usize;
            for &r in &row_idx[start..end] {
                if r < n_rows && last_seen[r] != tag {
                    last_seen[r] = tag;
                    ucnt += 1;
                }
            }
            ucnt
        };

        col_clean_len[j] = unique_len;
        if unique_len > dense_col {
            is_dense_col[j] = true;
            dense_cols.push((unique_len, j));
        } else if ok {
            for &r in &row_idx[start..end] {
                row_deg[r] += 1;
            }
        } else {
            // Re-stamp with a fresh tag to count unique row occurrences.
            let tag = (j as u32).wrapping_add(n_cols as u32 + 1);
            for &r in &row_idx[start..end] {
                if r < n_rows && last_seen[r] != tag {
                    last_seen[r] = tag;
                    row_deg[r] += 1;
                }
            }
        }
    }

    // Classify live rows: kill empty (deg == 0), singleton (deg == 1), and dense (deg > dense_row).
    let mut row_alive = vec![false; n_rows];
    let mut nnz_live = 0usize;
    for i in 0..n_rows {
        let d = row_deg[i];
        if d >= 2 && d <= dense_row {
            row_alive[i] = true;
            nnz_live += d;
        }
    }

    // Fast exit if no live rows remain after dense/singleton stripping.
    if nnz_live == 0 {
        let mut perm = Vec::with_capacity(n_cols);
        for j in 0..n_cols {
            if !is_dense_col[j] {
                perm.push(j);
            }
        }
        dense_cols.sort_unstable();
        perm.extend(dense_cols.into_iter().map(|(_, c)| c));
        return perm;
    }

    // -------------------------------------------------------------------------
    // 3. Pass 2: Build flat `a_col` (never grows) and `a_row` (GC-managed)
    // -------------------------------------------------------------------------
    let mut rows: Vec<ColamdRow> = Vec::with_capacity(n_rows);
    let mut row_cursor = vec![0usize; n_rows];
    let mut pfree = 0usize;
    for i in 0..n_rows {
        if row_alive[i] {
            let d = row_deg[i];
            rows.push(ColamdRow {
                start: pfree as i32,
                length: d as i32,
                degree: d as i32,
                mark: 0,
                first_col: 0,
            });
            row_cursor[i] = pfree;
            pfree += d;
        } else {
            rows.push(ColamdRow {
                start: EMPTY,
                length: 0,
                degree: 0,
                mark: ROW_DEAD,
                first_col: 0,
            });
        }
    }

    // Allocate `a_row` with extra headroom for pivot row creation to minimize GC frequency.
    let a_row_cap = nnz_live
        .saturating_add(nnz_live / 2)
        .saturating_add(2 * n_cols)
        .saturating_add(64);
    let mut a_row = vec![0i32; a_row_cap];
    let mut a_col = Vec::with_capacity(nnz_live);

    let mut cols: Vec<ColamdCol> = Vec::with_capacity(n_cols);
    let mut empty_cols: Vec<usize> = Vec::new();
    let mut n_cols_remaining: i32 = 0;

    if dirty {
        last_seen.fill(u32::MAX);
    }

    for j in 0..n_cols {
        if is_dense_col[j] {
            cols.push(ColamdCol {
                start: EMPTY,
                length: 0,
                thickness: 0,
                parent: EMPTY,
                score: 0,
                prev: EMPTY,
                next: EMPTY,
                hash: 0,
                state: COL_DENSE,
            });
            continue;
        }

        let c_start = a_col.len();
        let start = col_ptr[j];
        let end = col_ptr[j + 1];
        if !dirty {
            for &r in &row_idx[start..end] {
                if row_alive[r] {
                    a_col.push(r as i32);
                    let pos = row_cursor[r];
                    a_row[pos] = j as i32;
                    row_cursor[r] = pos + 1;
                }
            }
        } else {
            let tag = j as u32;
            for &r in &row_idx[start..end] {
                if r < n_rows && last_seen[r] != tag {
                    last_seen[r] = tag;
                    if row_alive[r] {
                        a_col.push(r as i32);
                        let pos = row_cursor[r];
                        a_row[pos] = j as i32;
                        row_cursor[r] = pos + 1;
                    }
                }
            }
        }

        let c_len = a_col.len() - c_start;
        if c_len == 0 {
            empty_cols.push(j);
            cols.push(ColamdCol {
                start: EMPTY,
                length: 0,
                thickness: 0,
                parent: EMPTY,
                score: 0,
                prev: EMPTY,
                next: EMPTY,
                hash: 0,
                state: COL_EMPTY,
            });
        } else {
            n_cols_remaining += 1;
            cols.push(ColamdCol {
                start: c_start as i32,
                length: c_len as i32,
                thickness: 1,
                parent: EMPTY,
                score: 0,
                prev: EMPTY,
                next: EMPTY,
                hash: 0,
                state: COL_ALIVE,
            });
        }
    }

    if n_cols_remaining == 0 {
        let mut perm = Vec::with_capacity(n_cols);
        perm.extend_from_slice(&empty_cols);
        dense_cols.sort_unstable();
        perm.extend(dense_cols.into_iter().map(|(_, c)| c));
        return perm;
    }

    // -------------------------------------------------------------------------
    // 4. Initialize column scores and degree buckets
    // -------------------------------------------------------------------------
    let mut head = vec![EMPTY; n_cols + 1];
    let max_init_score = (n_cols_remaining - 1).max(0);
    let mut min_score = n_cols;

    // Insert in reverse index order so lower column IDs sit at the bucket head (deterministic).
    for j in (0..n_cols).rev() {
        if cols[j].state != COL_ALIVE {
            continue;
        }
        let s = cols[j].start as usize;
        let e = s + cols[j].length as usize;
        let mut sc: i32 = 0;
        for &r_i32 in &a_col[s..e] {
            sc = sc.saturating_add(rows[r_i32 as usize].degree - 1);
            if sc >= max_init_score {
                sc = max_init_score;
                break;
            }
        }
        cols[j].score = sc;
        let su = sc as usize;
        push_bucket(j, su, &mut head, &mut cols);
        if su < min_score {
            min_score = su;
        }
    }

    // Generation-stamped L1-hot power-of-two hash table for supercolumn detection.
    const MAX_H_SIZE: usize = 65536;
    let max_h_cap = n_cols.next_power_of_two().clamp(32, MAX_H_SIZE);
    let mut htable = vec![
        HashSlot {
            stamp: 0,
            head: EMPTY,
        };
        max_h_cap
    ];
    let mut cur_gen: u32 = 2; // always even; low bit == 1 means pushed to dup_buckets
    let mut dup_buckets: Vec<u32> = Vec::with_capacity(64);

    let mut elim_order: Vec<usize> = Vec::with_capacity(n_cols_remaining as usize);
    let mut any_merged = false;

    let mut tag_mark: i32 = 1;
    let tag_mark_limit: i32 = i32::MAX - (n_cols as i32) - 4;

    // -------------------------------------------------------------------------
    // 5. Main COLAMD Elimination Loop
    // -------------------------------------------------------------------------
    while n_cols_remaining > 0 {
        // Phase 1: Select minimum-score pivot column `pivcol`.
        while min_score <= n_cols && head[min_score] == EMPTY {
            min_score += 1;
        }
        debug_assert!(
            min_score <= n_cols,
            "COLAMD: no live column found while n_cols_remaining = {n_cols_remaining}"
        );
        let pivcol = head[min_score] as usize;
        unlink_bucket(pivcol, min_score, &mut head, &mut cols);

        let pivcol_thick = cols[pivcol].thickness;
        debug_assert!(pivcol_thick > 0);
        cols[pivcol].thickness = 0;
        cols[pivcol].state = COL_DEAD_PRINCIPAL;
        n_cols_remaining -= pivcol_thick;
        elim_order.push(pivcol);

        let pc_start = cols[pivcol].start as usize;
        let pc_len = cols[pivcol].length as usize;
        if pc_len == 0 || n_cols_remaining == 0 {
            continue;
        }

        // Phase 2: Form new pivot row `pivrow` = union of live principal columns in live rows of `pivcol`.
        let mut first_live_row: usize = usize::MAX;
        let mut upper_bound_len: usize = 0;
        for &r_i32 in &a_col[pc_start..(pc_start + pc_len)] {
            let r = r_i32 as usize;
            if rows[r].mark != ROW_DEAD {
                if first_live_row == usize::MAX {
                    first_live_row = r;
                }
                upper_bound_len += rows[r].length as usize;
            }
        }
        if first_live_row == usize::MAX {
            continue;
        }

        let needed = upper_bound_len.min(n_cols_remaining as usize);
        if pfree + needed > a_row.len() {
            garbage_collect_rows(&mut a_row, &mut rows, &cols, &mut pfree);
            if pfree + needed > a_row.len() || pfree * 4 > a_row.len() * 3 {
                let new_cap = (a_row.len() * 2)
                    .max(pfree + needed + n_cols + 64)
                    .min(i32::MAX as usize);
                a_row.resize(new_cap, 0);
            }
        }

        let pivrow = first_live_row;
        let pivrow_start = pfree;
        let mut pivrow_deg: i32 = 0;

        for q in pc_start..(pc_start + pc_len) {
            let r = a_col[q] as usize;
            if rows[r].mark == ROW_DEAD {
                continue;
            }
            // Kill `r` (including `pivrow` itself for now so Phase 3 strips it cleanly from every `col[c]`).
            rows[r].mark = ROW_DEAD;
            let rs = rows[r].start as usize;
            let re = rs + rows[r].length as usize;
            for p in rs..re {
                let c = a_row[p] as usize;
                let t = cols[c].thickness;
                if t > 0 {
                    unlink_bucket(c, cols[c].score as usize, &mut head, &mut cols);
                    cols[c].thickness = -t;
                    a_row[pfree] = c as i32;
                    pfree += 1;
                    pivrow_deg += t;
                }
            }
        }

        let pivrow_end = pfree;
        if pivrow_start == pivrow_end {
            // `pivrow` is empty -> stays dead.
            continue;
        }

        // Phase 3: Compact dead rows out of `a_col[c]` for each `c in pivrow` and compute
        // exact set differences `|R \ pivrow|` via `rows[r].mark`.
        if tag_mark > tag_mark_limit {
            clear_mark(&mut rows, &mut tag_mark);
        }

        let mut max_touched_deg: i32 = 0;
        let mut mass_elim_p3: i32 = 0;
        let mut surviving_p3: usize = 0;

        for p in pivrow_start..pivrow_end {
            let c = a_row[p] as usize;
            let c_thick = -cols[c].thickness;
            let c_start = cols[c].start as usize;
            let c_len = cols[c].length as usize;
            let mut dst = c_start;

            for q in c_start..(c_start + c_len) {
                let r = a_col[q] as usize;
                let m = rows[r].mark;
                if m == ROW_DEAD {
                    continue;
                }
                a_col[dst] = r as i32;
                dst += 1;
                if m < tag_mark {
                    let rd = rows[r].degree;
                    rows[r].mark = tag_mark + rd - c_thick;
                    if rd > max_touched_deg {
                        max_touched_deg = rd;
                    }
                } else {
                    rows[r].mark = m - c_thick;
                }
            }

            let new_len = dst - c_start;
            debug_assert!(
                new_len < c_len,
                "COLAMD invariant violated: col {c} in pivrow lost no rows (c_len={c_len})"
            );
            cols[c].length = new_len as i32;

            if new_len == 0 {
                // Mass elimination: `c` has no external rows outside `pivrow` -> zero fill.
                cols[c].thickness = 0;
                cols[c].parent = pivcol as i32;
                cols[c].state = COL_DEAD_NONPRINCIPAL;
                mass_elim_p3 += c_thick;
                any_merged = true;
            } else {
                surviving_p3 += 1;
            }
        }

        pivrow_deg -= mass_elim_p3;
        n_cols_remaining -= mass_elim_p3;

        if surviving_p3 == 0 {
            pfree = pivrow_start;
            tag_mark = tag_mark.saturating_add(max_touched_deg + 1);
            if tag_mark > tag_mark_limit {
                clear_mark(&mut rows, &mut tag_mark);
            }
            continue;
        }

        // Phase 4: Absorb completely contained rows (`mark == tag_mark`), compute approximate
        // external degree scores, append `pivrow` to `a_col[c]`, and hash for supercolumns.
        let use_hash = surviving_p3 >= 2;
        let h_size = if use_hash {
            (surviving_p3 * 2).next_power_of_two().clamp(32, max_h_cap)
        } else {
            0
        };
        let h_mask = h_size.wrapping_sub(1);
        if use_hash {
            cur_gen = cur_gen.wrapping_add(2);
            if cur_gen == 0 {
                htable.fill(HashSlot {
                    stamp: 0,
                    head: EMPTY,
                });
                cur_gen = 2;
            }
        }

        let mut mass_elim_p4: i32 = 0;

        for p in pivrow_start..pivrow_end {
            let c = a_row[p] as usize;
            if cols[c].thickness == 0 {
                continue;
            }
            let c_thick = -cols[c].thickness;
            let c_start = cols[c].start as usize;
            let c_len = cols[c].length as usize;
            let mut dst = c_start;
            let mut cur_score: i32 = pivrow_deg - c_thick;
            let mut hash: u32 = 0;

            for q in c_start..(c_start + c_len) {
                let r = a_col[q] as usize;
                let m = rows[r].mark;
                if m > tag_mark {
                    a_col[dst] = r as i32;
                    dst += 1;
                    cur_score = cur_score.saturating_add(m - tag_mark);
                    hash = hash.wrapping_add((r as u32).wrapping_mul(HASH_MIX));
                } else if m == tag_mark {
                    // Row `r` is a subset of `pivrow`: aggressive row absorption.
                    rows[r].mark = ROW_DEAD;
                }
            }

            let ext_len = dst - c_start;
            if ext_len == 0 {
                cols[c].length = 0;
                cols[c].thickness = 0;
                cols[c].parent = pivcol as i32;
                cols[c].state = COL_DEAD_NONPRINCIPAL;
                mass_elim_p4 += c_thick;
                any_merged = true;
            } else {
                // Append `pivrow` into the freed slot guaranteed by Phase 3.
                a_col[dst] = pivrow as i32;
                dst += 1;
                cols[c].length = (dst - c_start) as i32;
                cols[c].score = cur_score;
                cols[c].hash = hash;

                if use_hash {
                    let hb = ((hash.wrapping_mul(HASH_MIX) >> 16) as usize) & h_mask;
                    let slot = &mut htable[hb];
                    let sgen = slot.stamp;
                    if (sgen ^ cur_gen) > 1 {
                        cols[c].next = EMPTY;
                        slot.head = c as i32;
                        slot.stamp = cur_gen;
                    } else {
                        cols[c].next = slot.head;
                        slot.head = c as i32;
                        if sgen == cur_gen {
                            slot.stamp = cur_gen | 1;
                            dup_buckets.push(hb as u32);
                        }
                    }
                }
            }
        }

        pivrow_deg -= mass_elim_p4;
        n_cols_remaining -= mass_elim_p4;

        tag_mark = tag_mark.saturating_add(max_touched_deg + 1);
        if tag_mark > tag_mark_limit {
            clear_mark(&mut rows, &mut tag_mark);
        }

        // Revive `pivrow` with updated degree and `mark = 0 < tag_mark`.
        rows[pivrow].start = pivrow_start as i32;
        rows[pivrow].degree = pivrow_deg;
        rows[pivrow].mark = 0;

        // Phase 5: Supercolumn detection on colliding hash buckets.
        if !dup_buckets.is_empty() {
            for &hb in &dup_buckets {
                let mut cur = htable[hb as usize].head;
                while cur != EMPTY {
                    let c1 = cur as usize;
                    let nxt = cols[c1].next;
                    if nxt == EMPTY {
                        break;
                    }
                    let len1 = cols[c1].length;
                    let hash1 = cols[c1].hash;
                    let s1 = cols[c1].start as usize;
                    let e1 = s1 + len1 as usize;

                    let mut marked = false;
                    let mut super_tag = 0i32;
                    let mut prev = c1;
                    let mut cur2 = nxt;

                    while cur2 != EMPTY {
                        let c2 = cur2 as usize;
                        let next2 = cols[c2].next;
                        if cols[c2].length == len1 && cols[c2].hash == hash1 {
                            if !marked {
                                if tag_mark > tag_mark_limit {
                                    clear_mark(&mut rows, &mut tag_mark);
                                }
                                super_tag = tag_mark;
                                tag_mark += 1;
                                for &r_i32 in &a_col[s1..e1] {
                                    rows[r_i32 as usize].mark = super_tag;
                                }
                                marked = true;
                            }
                            let s2 = cols[c2].start as usize;
                            let e2 = s2 + len1 as usize;
                            let mut identical = true;
                            for &r_i32 in &a_col[s2..e2] {
                                if rows[r_i32 as usize].mark != super_tag {
                                    identical = false;
                                    break;
                                }
                            }
                            if identical {
                                let c2_thick = -cols[c2].thickness;
                                cols[c1].thickness -= c2_thick;
                                cols[c2].thickness = 0;
                                cols[c2].parent = c1 as i32;
                                cols[c2].state = COL_DEAD_NONPRINCIPAL;
                                cols[c1].score = (cols[c1].score - c2_thick).max(0);
                                cols[prev].next = next2;
                                any_merged = true;
                            } else {
                                prev = c2;
                            }
                        } else {
                            prev = c2;
                        }
                        cur2 = next2;
                    }

                    cur = cols[c1].next;
                }
            }
            dup_buckets.clear();
        }

        // Phase 6: Compact `pivrow`, restore positive thickness, and re-insert into buckets.
        let mut dst = pivrow_start;
        for p in pivrow_start..pivrow_end {
            let c = a_row[p] as usize;
            let neg_thick = cols[c].thickness;
            if neg_thick == 0 {
                continue;
            }
            let c_thick = -neg_thick;
            cols[c].thickness = c_thick;
            a_row[dst] = c as i32;
            dst += 1;

            let max_sc = (n_cols_remaining - c_thick).max(0);
            let sc = (cols[c].score - mass_elim_p4).clamp(0, max_sc);
            cols[c].score = sc;
            let su = sc as usize;
            push_bucket(c, su, &mut head, &mut cols);
            if su < min_score {
                min_score = su;
            }
        }

        let compacted_len = dst - pivrow_start;
        pfree = dst;
        if compacted_len <= 1 {
            // Empty or singleton row contributes zero edges to A^T A; kill it immediately.
            if compacted_len == 1 {
                let sole_c = a_row[pivrow_start] as usize;
                let cs = cols[sole_c].start as usize;
                let cl = cols[sole_c].length as usize;
                if cl > 0 && a_col[cs + cl - 1] == pivrow as i32 {
                    cols[sole_c].length = (cl - 1) as i32;
                }
                pfree = pivrow_start;
            }
            rows[pivrow].length = 0;
            rows[pivrow].mark = ROW_DEAD;
        } else {
            rows[pivrow].length = compacted_len as i32;
        }
    }

    // -------------------------------------------------------------------------
    // 6. Phase 7: Reconstruct full permutation (empty -> eliminated supercolumns -> dense)
    // -------------------------------------------------------------------------
    let mut merged_head = if any_merged {
        vec![EMPTY; n_cols]
    } else {
        Vec::new()
    };
    let mut merged_next = if any_merged {
        vec![EMPTY; n_cols]
    } else {
        Vec::new()
    };

    if any_merged {
        // Iterate in reverse so lower-ID merged columns sit at the head of `merged_head[p]`.
        for c in (0..n_cols).rev() {
            if cols[c].state == COL_DEAD_NONPRINCIPAL {
                let mut p = cols[c].parent as usize;
                while cols[p].state == COL_DEAD_NONPRINCIPAL {
                    p = cols[p].parent as usize;
                }
                debug_assert_eq!(cols[p].state, COL_DEAD_PRINCIPAL);
                // Path compress.
                let mut x = c;
                while x != p {
                    let nx = cols[x].parent as usize;
                    cols[x].parent = p as i32;
                    x = nx;
                }
                merged_next[c] = merged_head[p];
                merged_head[p] = c as i32;
            }
        }
    }

    let mut perm = Vec::with_capacity(n_cols);
    perm.extend_from_slice(&empty_cols);

    for &p in &elim_order {
        perm.push(p);
        if any_merged {
            let mut m = merged_head[p];
            while m != EMPTY {
                let mu = m as usize;
                perm.push(mu);
                m = merged_next[mu];
            }
        }
    }

    if !dense_cols.is_empty() {
        dense_cols.sort_unstable();
        perm.extend(dense_cols.into_iter().map(|(_, c)| c));
    }

    debug_assert_eq!(perm.len(), n_cols);
    perm
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_bijection(n: usize, perm: &[usize]) {
        assert_eq!(perm.len(), n, "perm length mismatch");
        let mut seen = vec![false; n];
        for &v in perm {
            assert!(v < n, "out of bounds col {v} >= {n}");
            assert!(!seen[v], "duplicate col {v}");
            seen[v] = true;
        }
    }

    fn build_csc_from_edges(
        n_rows: usize,
        n_cols: usize,
        entries: &[(usize, usize)],
    ) -> (Vec<usize>, Vec<usize>) {
        let mut cols = vec![Vec::new(); n_cols];
        for &(r, c) in entries {
            cols[c].push(r);
        }
        let mut col_ptr = vec![0usize; n_cols + 1];
        let mut row_idx = Vec::new();
        for j in 0..n_cols {
            cols[j].sort_unstable();
            cols[j].dedup();
            row_idx.extend_from_slice(&cols[j]);
            col_ptr[j + 1] = row_idx.len();
        }
        let _ = n_rows;
        (col_ptr, row_idx)
    }

    /// Exact symbolic Cholesky lower-triangle `nnz(L)` of `P^T (A^T A) P` for fill comparison.
    fn symbolic_ata_fill(
        n_rows: usize,
        n_cols: usize,
        col_ptr: &[usize],
        row_idx: &[usize],
        perm: &[usize],
    ) -> usize {
        let mut inv = vec![0usize; n_cols];
        for (new_c, &old_c) in perm.iter().enumerate() {
            inv[old_c] = new_c;
        }
        let mut row_cols = vec![Vec::new(); n_rows];
        for old_c in 0..n_cols {
            let new_c = inv[old_c];
            for &r in &row_idx[col_ptr[old_c]..col_ptr[old_c + 1]] {
                row_cols[r].push(new_c);
            }
        }
        let mut upper = vec![Vec::new(); n_cols];
        for cols in &mut row_cols {
            cols.sort_unstable();
            cols.dedup();
            for i in 0..cols.len() {
                for j in (i + 1)..cols.len() {
                    upper[cols[j]].push(cols[i]);
                }
            }
        }
        for u in &mut upper {
            u.sort_unstable();
            u.dedup();
        }

        let mut parent = vec![usize::MAX; n_cols];
        let mut ancestor = vec![usize::MAX; n_cols];
        for k in 0..n_cols {
            for &i in &upper[k] {
                let mut r = i;
                while r != usize::MAX && r != k {
                    let nxt = ancestor[r];
                    ancestor[r] = k;
                    if nxt == usize::MAX {
                        parent[r] = k;
                        break;
                    }
                    r = nxt;
                }
            }
        }
        let mut mark = vec![usize::MAX; n_cols];
        let mut nnz_l = n_cols;
        for k in 0..n_cols {
            mark[k] = k;
            for &i in &upper[k] {
                let mut r = i;
                while r != usize::MAX && mark[r] != k {
                    mark[r] = k;
                    nnz_l += 1;
                    r = parent[r];
                }
            }
        }
        nnz_l
    }

    #[test]
    fn test_colamd_edge_cases() {
        assert_eq!(compute_colamd(0, 0, &[0], &[]), Vec::<usize>::new());
        assert_eq!(compute_colamd(5, 0, &[0], &[]), Vec::<usize>::new());
        assert_eq!(compute_colamd(0, 4, &[0, 0, 0, 0, 0], &[]), vec![0, 1, 2, 3]);
        assert_eq!(compute_colamd(3, 1, &[0, 2], &[0, 2]), vec![0]);
    }

    #[test]
    fn test_colamd_rectangular_and_supercolumns() {
        // 10 x 12 rectangular matrix with pairs of identical columns (supercolumns) and empty col.
        let mut entries = Vec::new();
        for c in 0..5 {
            for &r in &[c, (c + 1) % 10, (c + 2) % 10] {
                entries.push((r, 2 * c));
                entries.push((r, 2 * c + 1)); // duplicate pattern -> supercolumn!
            }
        }
        // Col 10 has a single entry in singleton row 9; col 11 is empty.
        // Both have 0 neighbors in A^T A, so both must be ordered first.
        entries.push((9, 10));
        let (cp, ri) = build_csc_from_edges(10, 12, &entries);
        let perm = compute_colamd(10, 12, &cp, &ri);
        assert_bijection(12, &perm);
        assert!(perm[0..2].contains(&10) && perm[0..2].contains(&11));
    }

    #[test]
    fn test_colamd_arrow_circuit_dense_rows_and_cols() {
        // Circuit-like matrix with 3 global ground/supply dense rows and 2 dense columns.
        let n = 400;
        let mut entries = Vec::new();
        // Sparse tridiagonal + asymmetric coupling
        for j in 0..n {
            entries.push((j, j));
            if j + 1 < n {
                entries.push((j + 1, j));
            }
            if j >= 2 {
                entries.push((j - 2, j));
            }
        }
        // 3 global dense rows (rows 0, 1, 2 touch every column).
        for r in 0..3 {
            for j in 0..n {
                entries.push((r, j));
            }
        }
        // 2 dense columns (cols 10 and 20 touch every row).
        for &c in &[10usize, 20usize] {
            for r in 0..n {
                entries.push((r, c));
            }
        }

        let (cp, ri) = build_csc_from_edges(n, n, &entries);
        let perm = compute_colamd(n, n, &cp, &ri);
        assert_bijection(n, &perm);

        // Dense columns 10 and 20 must be ordered last!
        let tail = &perm[(n - 2)..n];
        assert!(
            tail.contains(&10) && tail.contains(&20),
            "expected dense cols 10 and 20 in tail, got {tail:?}"
        );
    }

    #[test]
    fn test_colamd_2d_unsymmetric_grid_reduces_fill() {
        // 40x40 unsymmetric convection-diffusion stencil (n = 1600):
        // A^T A is a 2-ring stencil; COLAMD should beat natural ordering dramatically
        // and stay competitive with exact AMD on explicit A^T A.
        let nx = 40;
        let ny = 40;
        let n = nx * ny;
        let mut entries = Vec::new();
        for y in 0..ny {
            for x in 0..nx {
                let u = y * nx + x;
                entries.push((u, u));
                if x + 1 < nx {
                    entries.push((u, u + 1));
                    entries.push((u + 1, u));
                }
                if y + 1 < ny {
                    entries.push((u, u + nx));
                    entries.push((u + nx, u));
                }
                // Extra upwind asymmetric coupling
                if x + 1 < nx && y + 1 < ny {
                    entries.push((u, u + nx + 1));
                }
            }
        }
        let (cp, ri) = build_csc_from_edges(n, n, &entries);
        let perm = compute_colamd(n, n, &cp, &ri);
        assert_bijection(n, &perm);

        let nat: Vec<usize> = (0..n).collect();
        let fill_nat = symbolic_ata_fill(n, n, &cp, &ri, &nat);
        let fill_colamd = symbolic_ata_fill(n, n, &cp, &ri, &perm);
        assert!(
            fill_colamd * 100 < fill_nat * 65,
            "expected COLAMD A^T A fill ({fill_colamd}) < 65% of natural ({fill_nat})"
        );
    }

    #[test]
    fn test_colamd_unsorted_duplicate_input_and_gc_stress() {
        // Dirty unsorted input with duplicates + random sparse graph that triggers GC.
        let n = 600;
        let mut state: u64 = 0x1234_5678_9ABC_DEF0;
        let mut next_u64 = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            state
        };

        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::new();
        col_ptr.push(0);
        for j in 0..n {
            row_idx.push(j);
            row_idx.push(j); // duplicate diagonal
            for _ in 0..5 {
                let r = (next_u64() as usize) % n;
                row_idx.push(r);
            }
            col_ptr.push(row_idx.len());
        }

        let perm = compute_colamd(n, n, &col_ptr, &row_idx);
        assert_bijection(n, &perm);
    }
}
