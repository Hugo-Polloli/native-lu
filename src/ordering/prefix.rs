//! Eliminate a low-degree prefix before ordering the core of irregular
//! matched graphs. The order is heuristic. The graph on surviving columns
//! is the exact symbolic Schur complement of the prefix.
//!
//! An eliminated connected component induces a clique on its boundary.
//! Keep only that boundary until all prefix eliminations are complete.
//! This avoids inserting, sorting and later deleting each new fill edge.
use super::{EMPTY_U32, OrderingStrategy, run_nd_compressed};
use crate::parallel::{DagPool, for_chunks_mut};
use crate::symbolic::SymbolicEnvelope;

const MAX_DEGREE: usize = 32;

struct Components {
    first: usize,
    parent: Vec<u32>,
    // Boundary lists in a single arena. Each starts with its length.
    offset: Vec<usize>,
    edges: Vec<u32>,
    mark: Vec<u32>,
    adjacent: Vec<u32>,
    absorbed: Vec<u32>,
}

impl Components {
    fn new(first: usize, size: usize, n: usize, nnz: usize) -> Self {
        Self {
            first,
            parent: vec![EMPTY_U32; size],
            offset: vec![0; size],
            edges: Vec::with_capacity(nnz.min(8 * size)),
            mark: vec![0; n],
            adjacent: Vec::with_capacity(2 * MAX_DEGREE),
            absorbed: Vec::with_capacity(MAX_DEGREE),
        }
    }

    fn root(&mut self, mut v: usize) -> usize {
        while self.parent[v - self.first] as usize != v {
            let p = self.parent[v - self.first] as usize;
            let root = self.parent[p - self.first];
            self.parent[v - self.first] = root;
            v = root as usize;
        }
        v
    }

    // Visit each vertex once per pass so u doubles as a unique marker.
    // Components and live vertices use disjoint IDs in the same marks.
    fn gather<const RECORD: bool>(&mut self, u: usize, neighbors: &[usize], limit: usize) -> bool {
        self.adjacent.clear();
        self.absorbed.clear();
        let stamp = u as u32 + 1;
        self.mark[u] = stamp;
        for &v in neighbors {
            let local = v.wrapping_sub(self.first);
            if local >= self.parent.len() || self.parent[local] == EMPTY_U32 {
                if self.mark[v] != stamp {
                    self.mark[v] = stamp;
                    self.adjacent.push(v as u32);
                }
            } else {
                let r = self.root(v);
                if self.mark[r] == stamp {
                    continue;
                }
                self.mark[r] = stamp;
                if RECORD {
                    self.absorbed.push(r as u32);
                }
                let start = self.offset[r - self.first];
                let end = start + 1 + self.edges[start] as usize;
                for &w in &self.edges[start + 1..end] {
                    if self.mark[w as usize] != stamp {
                        self.mark[w as usize] = stamp;
                        self.adjacent.push(w);
                    }
                }
            }
            if self.adjacent.len() > limit {
                return false;
            }
        }
        true
    }

    fn eliminate(&mut self, u: usize) {
        for &r in &self.absorbed {
            self.parent[r as usize - self.first] = u as u32;
        }
        self.parent[u - self.first] = u as u32;
        self.offset[u - self.first] = self.edges.len();
        self.edges.push(self.adjacent.len() as u32);
        self.edges.extend_from_slice(&self.adjacent);
    }
}

struct Reduced {
    prefix: Vec<usize>,
    active: Vec<usize>,
    boundaries: Vec<u32>,
    ptr: Vec<usize>,
    idx: Vec<usize>,
}

// Place a vertex on the boundary if it loses the (degree, ID)
// comparison on any edge to a different interval. With this choice no
// two interiors are adjacent. Any fill path joining two interiors must
// pass through a boundary vertex, and those vertices remain live.
// Fixed intervals make the order independent of the worker count.
fn eliminate_interval(
    ptr: &[usize],
    idx: &[usize],
    limit: usize,
    range: std::ops::Range<usize>,
    graph: &mut Components,
    prefix: &mut Vec<usize>,
) {
    let n = ptr.len() - 1;
    let degree = |v: usize| ptr[v + 1] - ptr[v];
    let mut bucket = [0; MAX_DEGREE + 1];
    for u in range.clone() {
        let d = degree(u);
        if d <= limit {
            bucket[d] += 1;
        }
    }
    let mut next = 0;
    for b in &mut bucket {
        let count = *b;
        *b = next;
        next += count;
    }
    let mut order = vec![0u32; next];
    for u in range.clone() {
        let d = degree(u);
        if d <= limit {
            order[bucket[d]] = u as u32;
            bucket[d] += 1;
        }
    }
    for j in order {
        let u = j as usize;
        let ns = &idx[ptr[u]..ptr[u + 1]];
        if range.len() < n
            && ns
                .iter()
                .any(|&v| !range.contains(&v) && (degree(v), v) < (ns.len(), u))
        {
            continue;
        }
        if graph.gather::<true>(u, ns, limit) {
            graph.eliminate(u);
            prefix.push(u);
        }
    }
}

// The interior pass leaves one end of each cut edge active. Once the
// intervals are joined these vertices can be eliminated against the
// exact component boundaries, including boundaries from other workers.
// A large remainder benefits from recomputing the current degrees. On
// a small remainder the original degree suffices for ordering the queue.
// In both cases the live degree is checked at the time of elimination.
fn finish_boundary(
    ptr: &[usize],
    idx: &[usize],
    limit: usize,
    graph: &mut Components,
    prefix: &mut Vec<usize>,
) {
    let n = ptr.len() - 1;
    let live_degree = n - prefix.len() > n / 16;
    let mut buckets: [Vec<u32>; MAX_DEGREE + 1] = std::array::from_fn(|_| Vec::new());
    graph.mark.fill(0);
    for u in 0..n {
        if graph.parent[u] != EMPTY_U32 {
            continue;
        }
        let ns = &idx[ptr[u]..ptr[u + 1]];
        if ns.len() > MAX_DEGREE {
            continue;
        }
        let degree = if live_degree {
            if !graph.gather::<false>(u, ns, limit) {
                continue;
            }
            graph.adjacent.len()
        } else {
            ns.len()
        };
        buckets[degree].push(u as u32);
    }
    if live_degree {
        graph.mark.fill(0);
    }
    for u in buckets.into_iter().flatten() {
        let u = u as usize;
        if graph.gather::<true>(u, &idx[ptr[u]..ptr[u + 1]], limit) {
            graph.eliminate(u);
            prefix.push(u);
        }
    }
}

fn reduce(
    ptr: &[usize],
    idx: &[usize],
    limit: usize,
    pool: Option<&DagPool>,
    intervals: usize,
) -> Option<Reduced> {
    let n = ptr.len() - 1;
    if n == 0 || n >= EMPTY_U32 as usize || limit > MAX_DEGREE {
        return None;
    }
    let width = n.div_ceil(intervals);
    let count = n.div_ceil(width);
    let range = |i: usize| i * width..((i + 1) * width).min(n);
    let (mut graph, mut prefix) =
        if let Some(pool) = pool.filter(|p| count > 1 && p.num_threads() > 1) {
            let mut parts: Vec<_> = (0..count).map(|_| None).collect();
            for_chunks_mut(pool, &mut parts, 1, |i, part| {
                let span = range(i);
                let mut graph =
                    Components::new(span.start, span.len(), n, ptr[span.end] - ptr[span.start]);
                let mut order = Vec::with_capacity(span.len());
                eliminate_interval(ptr, idx, limit, span, &mut graph, &mut order);
                graph.mark = Vec::new();
                part[0] = Some((graph, order));
            });
            let mut prefix = Vec::with_capacity(n);
            let mut graph = Components::new(0, 0, n, 0);
            graph.parent.reserve_exact(n);
            graph.offset.reserve_exact(n);
            graph
                .edges
                .reserve_exact(parts.iter().flatten().map(|(p, _)| p.edges.len()).sum());
            for (mut part, order) in parts.into_iter().flatten() {
                let start = graph.edges.len();
                graph.parent.append(&mut part.parent);
                graph
                    .offset
                    .extend(part.offset.into_iter().map(|offset| start + offset));
                graph.edges.append(&mut part.edges);
                prefix.extend(order);
            }
            (graph, prefix)
        } else {
            // Interiors never touch one another. The degree/ID rule above
            // leaves both endpoints of any path between them separated by a
            // live vertex. One worker can keep a single parent array and arena
            // without changing the order, boundaries or active graph.
            let mut graph = Components::new(0, n, n, idx.len());
            let mut prefix = Vec::with_capacity(n);
            for i in 0..count {
                eliminate_interval(ptr, idx, limit, range(i), &mut graph, &mut prefix);
            }
            (graph, prefix)
        };
    if prefix.len() < n / 2 {
        return None;
    }
    if count > 1 {
        finish_boundary(ptr, idx, limit, &mut graph, &mut prefix);
    }
    let active: Vec<_> = (0..n).filter(|&u| graph.parent[u] == EMPTY_U32).collect();
    // Inactive offsets still address component boundaries. The others
    // now give the local numbers of surviving vertices.
    for (i, &u) in active.iter().enumerate() {
        graph.offset[u] = i;
    }
    graph.mark.fill(0);
    let mut cp = Vec::with_capacity(active.len() + 1);
    let mut ri = Vec::with_capacity(idx.len().min(active.len() * 64));
    cp.push(0);
    for &u in &active {
        // Decline if clique expansion would exceed the original edge budget.
        if !graph.gather::<false>(u, &idx[ptr[u]..ptr[u + 1]], idx.len() - ri.len()) {
            return None;
        }
        let first = ri.len();
        // In an undirected graph each eliminated neighbor of a live
        // vertex was absorbed when the neighbor was eliminated. All
        // boundary vertices must therefore still have local numbers.
        for &v in &graph.adjacent {
            if graph.parent[v as usize] != EMPTY_U32 {
                return None;
            }
            ri.push(graph.offset[v as usize]);
        }
        ri[first..].sort_unstable();
        cp.push(ri.len());
    }
    Some(Reduced {
        prefix,
        active,
        ptr: cp,
        idx: ri,
        boundaries: graph.edges,
    })
}

pub(super) fn try_order(
    ptr: &[usize],
    idx: &[usize],
    limit: usize,
    threads: usize,
    strategy: OrderingStrategy,
    symmetry: f64,
    pool: Option<&DagPool>,
) -> Option<(Vec<usize>, SymbolicEnvelope)> {
    // Leave dense cores to nested dissection without introducing
    // extra boundary vertices. Sparse circuits use independent pieces.
    let intervals = if strategy == OrderingStrategy::AmdAat {
        (ptr.len() - 1).div_ceil(16384).clamp(1, 16)
    } else {
        1
    };
    let Reduced {
        mut prefix,
        active,
        ptr: cp,
        idx: ri,
        boundaries,
    } = reduce(ptr, idx, limit, pool, intervals)?;
    let core_n = active.len();
    let perm = if core_n == 0 {
        Vec::new()
    } else {
        match strategy {
            OrderingStrategy::AmdAat => super::amd_aat::compute_amd(core_n, &cp, &ri),
            OrderingStrategy::NestedDissection => run_nd_compressed(core_n, &cp, &ri, threads),
            _ => return None,
        }
    };
    let core = SymbolicEnvelope::from_graph(&cp, &ri, &perm, symmetry);
    let envelope = core.join_prefix(ptr, idx, &mut prefix, &active, &boundaries);
    Some((prefix, envelope))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn component_boundaries_match_explicit_clique_elimination() {
        // Several internally connected paths end on different subsets
        // of a high-degree core. Merging their elements induces new
        // edges between the surviving columns.
        const CORE: usize = 17;
        let n = CORE + 80 * 5;
        let mut graph = vec![BTreeSet::new(); n];
        let mut link = |i: usize, j: usize| {
            graph[i].insert(j);
            graph[j].insert(i);
        };
        for i in 0..80 {
            let b = CORE + i * 5;
            for k in 0..4 {
                link(b + k, b + k + 1);
            }
            link(b, i % CORE);
            link(b + 1, (i + 3) % CORE);
            link(b + 3, (i * 7 + 6) % CORE);
            link(b + 4, (i + 7) % CORE);
        }
        let mut ptr = vec![0];
        let mut idx = Vec::new();
        for row in &graph {
            idx.extend(row.iter().copied());
            ptr.push(idx.len());
        }
        let (p, combined) =
            try_order(&ptr, &idx, 6, 2, OrderingStrategy::AmdAat, 1., None).unwrap();
        combined.check_against(&SymbolicEnvelope::from_graph(&ptr, &idx, &p, 1.));
        let reduced = reduce(&ptr, &idx, 6, None, 1).unwrap();
        assert_eq!(reduced.active, (0..CORE).collect::<Vec<_>>());
        assert_eq!(reduced.prefix.len(), n - CORE);
        for &v in &reduced.prefix {
            let row = std::mem::take(&mut graph[v]);
            assert!(row.len() <= 6);
            for &u in &row {
                assert!(graph[u].remove(&v));
                graph[u].extend(row.iter().copied().filter(|&w| w != u));
            }
        }
        for u in 0..CORE {
            let actual = &reduced.idx[reduced.ptr[u]..reduced.ptr[u + 1]];
            assert_eq!(actual, graph[u].iter().copied().collect::<Vec<_>>());
        }
    }

    #[test]
    fn released_cut_edges_can_eliminate_the_entire_core() {
        // Each edge crosses the cut. In the first pass only its lower
        // endpoint can be eliminated. Both sparse and dense remainders
        // have degree zero after the two interiors are joined.
        let pool = DagPool::new(2);
        for pairs in [4usize, 128] {
            let half = 128;
            let n = 2 * half;
            let mut p = vec![0];
            let mut rows = vec![];
            for u in 0..n {
                if u % half < pairs {
                    rows.push((u + half) % n);
                }
                p.push(rows.len());
            }
            let serial = reduce(&p, &rows, 1, None, 2).unwrap();
            let par = reduce(&p, &rows, 1, Some(&pool), 2).unwrap();
            assert_eq!(serial.prefix, par.prefix);
            assert!(par.active.is_empty());
            assert_eq!(par.ptr, [0]);
            assert!(par.idx.is_empty());
            let mut perm = par.prefix;
            let core = SymbolicEnvelope::from_graph(&par.ptr, &par.idx, &[], 1.);
            let joined = core.join_prefix(&p, &rows, &mut perm, &par.active, &par.boundaries);
            joined.check_against(&SymbolicEnvelope::from_graph(&p, &rows, &perm, 1.));
        }
    }

    #[test]
    fn independent_interiors_preserve_the_full_elimination_tree() {
        let n = 8195;
        let mut graph = vec![BTreeSet::new(); n];
        let mut link = |u: usize, v: usize| {
            graph[u].insert(v);
            graph[v].insert(u);
        };
        for u in 1..n {
            if u % 29 != 0 {
                link(u - 1, u);
            }
            if u % 97 == 0 {
                link(u, (u * 37 + 41) % n);
            }
            if u % 3 == 0 {
                link(u, 0);
            }
            if u % 7 == 0 {
                link(u, n - 1);
            }
        }
        let mut ptr = vec![0];
        let mut idx = Vec::new();
        for row in &graph {
            idx.extend(row.iter().copied());
            ptr.push(idx.len());
        }
        let pool = DagPool::new(2);
        for intervals in [2, 7, 16] {
            let serial = reduce(&ptr, &idx, 8, None, intervals).unwrap();
            let Reduced {
                mut prefix,
                active,
                boundaries,
                ptr: cp,
                idx: ri,
            } = reduce(&ptr, &idx, 8, Some(&pool), intervals).unwrap();
            assert_eq!(serial.prefix, prefix);
            assert_eq!(serial.boundaries, boundaries);
            assert_eq!(serial.ptr, cp);
            assert_eq!(serial.idx, ri);
            let mut perm: Vec<_> = (0..active.len()).collect();
            perm.reverse();
            let core = SymbolicEnvelope::from_graph(&cp, &ri, &perm, 1.);
            let joined = core.join_prefix(&ptr, &idx, &mut prefix, &active, &boundaries);
            joined.check_against(&SymbolicEnvelope::from_graph(&ptr, &idx, &prefix, 1.));
        }
    }

    #[test]
    fn rejected_fill_stays_live_and_the_order_is_a_bijection() {
        // A two-dimensional mesh starts with at most four neighbors per
        // vertex. Eliminating the first few rows raises the live degrees.
        let mut cp = vec![0];
        let mut adj = Vec::new();
        let side = 21;
        let n = side * side;
        for i in 0..n {
            if i >= side {
                adj.push(i - side);
            }
            if i % side > 0 {
                adj.push(i - 1);
            }
            if i % side + 1 < side {
                adj.push(i + 1);
            }
            if i + side < n {
                adj.push(i + side);
            }
            cp.push(adj.len());
        }
        assert!(reduce(&cp, &adj, MAX_DEGREE + 1, None, 1).is_none());
        for strategy in [OrderingStrategy::AmdAat, OrderingStrategy::NestedDissection] {
            let mut checked = 0;
            for limit in 4..=MAX_DEGREE {
                let Some((mut p, calc)) = try_order(&cp, &adj, limit, 2, strategy, 1., None) else {
                    continue;
                };
                checked += 1;
                calc.check_against(&SymbolicEnvelope::from_graph(&cp, &adj, &p, 1.));
                p.sort_unstable();
                assert_eq!(p, (0..n).collect::<Vec<_>>());
            }
            assert!(
                checked >= 3,
                "only {checked} candidate orders were admitted"
            );
        }
        assert!(reduce(&cp, &adj, 2, None, 1).is_none());
    }
}
