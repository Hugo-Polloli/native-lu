//! Geometric dissection for regularly numbered finite-difference and thin-layer
//! meshes. A few columns suggest a stride. Checking the full stencil prevents
//! wraparound, long links or a row permutation from invalidating the separators.
use crate::CscMatrix;

#[derive(Clone, Copy)]
struct Grid {
    width: usize,
    plane: usize,
    layers: usize,
    radius: usize,
}

impl Grid {
    fn emit(&self, x: usize, y: usize, w: usize, h: usize, out: &mut Vec<usize>) {
        for j in y..y + h {
            for i in x..x + w {
                let v = j * self.width + i;
                for layer in 0..self.layers {
                    out.push(v + layer * self.plane);
                }
            }
        }
    }

    fn dissect(&self, x: usize, y: usize, w: usize, h: usize, out: &mut Vec<usize>) {
        let r = self.radius;
        if w.max(h) <= 4 * r {
            self.emit(x, y, w, h, out);
        } else if w >= h {
            let b = (w - r) / 2;
            self.dissect(x, y, b, h, out);
            self.dissect(x + b + r, y, w - b - r, h, out);
            self.emit(x + b, y, r, h, out);
        } else {
            let b = (h - r) / 2;
            self.dissect(x, y, w, b, out);
            self.dissect(x, y + b + r, w, h - b - r, out);
            self.emit(x, y + b, w, r, out);
        }
    }

    fn fits(&self, a: &CscMatrix) -> bool {
        let r = self.radius;
        let width = self.width;
        let mut horizontal = 0usize;
        let mut vertical = 0usize;
        for j in 0..a.n_cols {
            let u = if self.layers == 1 { j } else { j % self.plane };
            let y = u / width;
            let x = u % width;
            let mut dx = false;
            let mut dy = false;
            for &i in &a.row_idx[a.col_ptr[j]..a.col_ptr[j + 1]] {
                let v = if self.layers == 1 { i } else { i % self.plane };
                let delta = u.abs_diff(v);
                if delta > r * (width + 1)
                    || (v % width).abs_diff(x) > r
                    || (v / width).abs_diff(y) > r
                {
                    return false;
                }
                dx |= delta == 1;
                dy |= delta == width;
            }
            horizontal += dx as usize;
            vertical += dy as usize;
        }
        horizontal.min(vertical) >= a.n_cols - a.n_cols / 8
    }
}

pub(super) fn dissection(a: &CscMatrix) -> Option<Vec<usize>> {
    let n = a.n_cols;
    if n < 4096 || !(4..=36).contains(&(a.nnz() / n)) {
        return None;
    }
    // A regular grid has two short axial links and repeated long strides.
    // Probe several interior columns before attempting a full O(nnz) check.
    let mut candidates: Vec<(usize, u8)> = Vec::new();
    for (sample, j) in [n / 3, n / 7 * 3, n / 8 * 5].into_iter().enumerate() {
        let col = &a.row_idx[a.col_ptr[j]..a.col_ptr[j + 1]];
        if col.len() > 64 {
            return None;
        }
        // A boundary column may have only diagonal edges into the next row.
        for &i in col {
            let stride = i.abs_diff(j);
            if stride >= 16 && stride <= n / 16 && n % stride == 0 {
                if let Some((_, mask)) = candidates.iter_mut().find(|c| c.0 == stride) {
                    *mask |= 1 << sample;
                } else {
                    candidates.push((stride, 1 << sample));
                }
            }
        }
    }
    candidates.sort_unstable();
    for (width, mask) in candidates {
        if mask.count_ones() < 2 {
            continue;
        }
        for layers in 1..=4 {
            if n % (width * layers) != 0 || n / (width * layers) < 16 {
                continue;
            }
            for radius in 1..=2 {
                let grid = Grid {
                    width,
                    plane: n / layers,
                    layers,
                    radius,
                };
                if grid.fits(a) {
                    let mut out = Vec::with_capacity(n);
                    grid.dissect(0, 0, width, grid.plane / width, &mut out);
                    return Some(out);
                }
            }
        }
    }
    masked_grid(a)
}

// Unsigned IDs keep the adjacency and queue small on million-node stencils.
// Border vertices repeat their own ID in unused neighbor slots.
fn masked_grid(a: &CscMatrix) -> Option<Vec<usize>> {
    let n = a.n_cols;
    if n > i32::MAX as usize / 8 || !(4 * n..=5 * n).contains(&a.nnz()) {
        return None;
    }
    let mut neighbors = Vec::with_capacity(n);
    let mut interior = 0;
    for v in 0..n {
        let col = &a.row_idx[a.col_ptr[v]..a.col_ptr[v + 1]];
        if col.len() > 5 {
            return None;
        }
        let mut edges = [v as u32; 4];
        let mut d = 0;
        for &u in col {
            if u != v {
                *edges.get_mut(d)? = u as u32;
                d += 1;
            }
        }
        interior += (d == 4) as usize;
        neighbors.push(edges);
    }
    if interior < n - n / 8 {
        return None;
    }
    let common = |v: u32, a: u32, b: u32| {
        let other = &neighbors[b as usize];
        neighbors[a as usize]
            .iter()
            .copied()
            .find(|&w| w != v && w != a && w != b && other.contains(&w))
    };
    // Orient a single square. Complete adjacent unit squares by finding
    // the other common neighbor of two perpendicular edges. The fourth
    // edge at a full-degree vertex follows from the first three.
    let seed = (0..n).find(|&i| {
        neighbors[i]
            .iter()
            .all(|&j| j != i as u32 && !neighbors[j as usize].contains(&j))
    })? as u32;
    let [east, others @ ..] = neighbors[seed as usize];
    let north = others
        .into_iter()
        .find(|&u| common(seed, east, u).is_some())?;
    const EMPTY: (i32, i32) = (i32::MIN, i32::MIN);
    let mut xy = vec![EMPTY; n];
    let mut queue = Vec::with_capacity(n);
    let put = |xy: &mut [(i32, i32)], queue: &mut Vec<u32>, v: u32, pt: (i32, i32)| {
        if pt.0.unsigned_abs() as usize > n || pt.1.unsigned_abs() as usize > n {
            return None;
        }
        let p = &mut xy[v as usize];
        if *p == EMPTY {
            *p = pt;
            queue.push(v);
        }
        (*p == pt).then_some(())
    };
    put(&mut xy, &mut queue, seed, (0, 0))?;
    put(&mut xy, &mut queue, east, (1, 0))?;
    put(&mut xy, &mut queue, north, (0, 1))?;
    let mut pos = 0;
    while pos < queue.len() {
        let v = queue[pos];
        pos += 1;
        let (x, y) = xy[v as usize];
        let edges = neighbors[v as usize];
        for i in 0..4 {
            let p = edges[i];
            if p == v {
                continue;
            }
            let (px, py) = xy[p as usize];
            if (px, py) == EMPTY {
                continue;
            }
            for &q in &edges[i + 1..] {
                if q == v {
                    continue;
                }
                let (qx, qy) = xy[q as usize];
                if (qx, qy) == EMPTY || px == qx || py == qy {
                    continue;
                }
                if let Some(w) = common(v, p, q) {
                    put(&mut xy, &mut queue, w, (px + qx - x, py + qy - y))?;
                }
                // Rotate either known direction across the other axis.
                for &u in &edges {
                    if xy[u as usize] != EMPTY {
                        continue;
                    }
                    if let Some(w) = common(v, p, u) {
                        put(&mut xy, &mut queue, u, (2 * x - qx, 2 * y - qy))?;
                        put(&mut xy, &mut queue, w, (x + px - qx, y + py - qy))?;
                    } else if let Some(w) = common(v, q, u) {
                        put(&mut xy, &mut queue, u, (2 * x - px, 2 * y - py))?;
                        put(&mut xy, &mut queue, w, (x + qx - px, y + qy - py))?;
                    }
                }
            }
        }
        if !edges.contains(&v) {
            let (mut dx, mut dy, mut missing) = (0, 0, None);
            for &u in &edges {
                let (a, b) = xy[u as usize];
                if (a, b) == EMPTY {
                    if missing.is_some() {
                        missing = None;
                        break;
                    }
                    missing = Some(u);
                } else {
                    dx += x - a;
                    dy += y - b;
                }
            }
            if let Some(u) = missing {
                put(&mut xy, &mut queue, u, (x + dx, y + dy))?;
            }
        }
    }
    if queue.len() != n {
        return None;
    }
    let (mut xmin, mut xmax, mut ymin, mut ymax) = (0, 0, 0, 0);
    for (v, &(x, y)) in xy.iter().enumerate() {
        // A 45-degree rotation keeps each edge within one row and
        // column. Every second grid point is empty on a diagonal cut.
        xmin = xmin.min(x + y);
        xmax = xmax.max(x + y);
        ymin = ymin.min(y - x);
        ymax = ymax.max(y - x);
        for &u in &neighbors[v] {
            let (a, b) = xy[u as usize];
            if u as usize != v && (x.abs_diff(a) + y.abs_diff(b) != 1) {
                return None;
            }
        }
    }
    let width = (xmax - xmin + 1) as usize;
    let height = (ymax - ymin + 1) as usize;
    let plane = width.checked_mul(height)?;
    if width.min(height) < 16 || plane > 4 * n {
        return None;
    }
    let mut ids = vec![u32::MAX; plane];
    for (v, (x, y)) in xy.into_iter().enumerate() {
        let id = &mut ids[(y - x - ymin) as usize * width + (x + y - xmin) as usize];
        if *id != u32::MAX {
            return None;
        }
        *id = v as u32;
    }
    let mut out = Vec::with_capacity(plane);
    Grid {
        width,
        plane,
        layers: 1,
        radius: 1,
    }
    .dissect(0, 0, width, height, &mut out);
    out.retain_mut(|i| {
        *i = ids[*i] as usize;
        *i != u32::MAX as usize
    });
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ordering::invert_and_validate_perm;

    #[test]
    fn masked_stencil_verifies_every_edge_after_embedding() {
        // A permuted five-point lattice missing one corner. A remote
        // connection inserted last must invalidate the geometric shortcut.
        let w = 83usize;
        let n = w * w - 1;
        let mut cp = vec![0];
        let mut ri = vec![];
        let perm = |i: usize| (i * 13) % n;
        let mut col = vec![vec![]; n];
        for i in 0..n {
            let x = i % w;
            let y = i / w;
            for j in [i, i + 1, i + w] {
                if j >= n || (j % w).abs_diff(x) + (j / w).abs_diff(y) > 1 {
                    continue;
                }
                col[perm(i)].push(perm(j));
                if i != j {
                    col[perm(j)].push(perm(i));
                }
            }
        }
        for c in &mut col {
            c.sort_unstable();
            ri.extend_from_slice(c);
            cp.push(ri.len());
        }
        let mut a = CscMatrix::new(n, n, cp, ri.clone(), vec![1.; ri.len()]).unwrap();
        let order = masked_grid(&a).unwrap();
        assert_eq!(invert_and_validate_perm(n, &order).len(), n);
        a.row_idx[2] = n / 2;
        assert!(masked_grid(&a).is_none());
    }

    #[test]
    fn rectangular_stencils_and_long_range_links() {
        for (w, h, layers, r) in [(65usize, 83usize, 1, 1), (82, 64, 1, 2), (51, 53, 2, 1)] {
            let n = w * h * layers;
            let mut cp = vec![0];
            let mut ri = vec![];
            for v in 0..n {
                let x = v % w;
                let y = v / w % h;
                for z in 0..layers {
                    for j in y.saturating_sub(r)..=(y + r).min(h - 1) {
                        for i in x.saturating_sub(r)..=(x + r).min(w - 1) {
                            ri.push((z * h + j) * w + i);
                        }
                    }
                }
                cp.push(ri.len());
            }
            let mut a = CscMatrix::new(n, n, cp, ri.clone(), vec![1.; ri.len()]).unwrap();
            let order = dissection(&a).unwrap();
            let inv = invert_and_validate_perm(n, &order);
            let cut = n - w.min(h) * r * layers;
            let split = (w.max(h) - r) / 2 * w.min(h) * layers;
            for &v in &order[..split] {
                assert!(
                    a.row_idx[a.col_ptr[v]..a.col_ptr[v + 1]]
                        .iter()
                        .all(|&u| inv[u] < split || inv[u] >= cut)
                );
            }
            let last = a.col_ptr[n - 1];
            a.row_idx[last] = 0;
            assert!(dissection(&a).is_none());
        }
    }
}
