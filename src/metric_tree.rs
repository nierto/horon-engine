//! Generic static VP-tree over a pluggable metric (the semantic-index core).
//!
//! A build-once metric tree: no incremental insert/delete, no buffer, no lazy
//! deletion. It serves the epoch model of the semantic index
//! (`docs/SEMANTIC_INDEX.md`), where an index over a frozen snapshot is built
//! in one shot and *discarded* on invalidation, never mutated. Structural
//! spatial queries, where entries churn, go to [`crate::cell_index`] instead.
//!
//! Yianilos 1993: first-entry vantage point, median partition, tau-shrinking
//! KNN with closer-subtree-first descent and inclusive pruning bounds.
//!
//! # Correctness constraint
//!
//! VP-tree pruning relies on the triangle inequality of the metric used at
//! **build** time. A tree is only valid for queries under the *same* metric
//! (for semantic slices: the same `dim_range`). Callers own that pairing;
//! the per-slice cache in [`crate::semantic_index`] enforces it by keying
//! trees on the dimension range they were built over.
//!
//! # Proxy scoring
//!
//! A metric may offer a cheap **proxy** — a value monotone in the distance.
//! The tree then builds, searches, and prunes entirely in proxy space,
//! paying the exact kernel ONLY for the k returned winners (whose
//! distances are recomputed exactly, so results match a brute-force exact
//! scan). Motivating case: the hyperbolic metric's exact kernel costs
//! ~78 µs/pair (fixed-point sqrt + atanh); its squared-Möbius-ratio proxy
//! costs a dot product and a division — no sqrt, no atanh — and its
//! pruning runs at exact strength in ratio space (tanh subtraction
//! identity; see `HyperbolicMetric::prune_left`).
//!
//! Pruning decisions are owned by the metric (`prune_left`/`prune_right`),
//! each proving its own conservative bound — looser bounds cost extra node
//! visits, never missed neighbors. The hyperbolic pruning bound is
//! one-sided by construction (integer Newton upper bound — no floats
//! anywhere in the compute path). Honest caveat: proxy and exact kernels
//! round independently in their last ULPs, so at rounding knife edges the
//! *retained* tie among equal-distance candidates may differ from the
//! exact-path tie; output ordering is always `(distance, unique_id)`
//! with exact distances.
//!
//! # Determinism
//!
//! - Entries are sorted by `unique_id` before building, so the tree shape is
//!   independent of input (e.g. `DashMap` iteration) order.
//! - KNN candidates are totally ordered by `(score, unique_id)`; identical
//!   inputs produce byte-identical results.

use g_math::fixed_point::Q64_64 as FixedPoint;

use crate::constants;
use crate::hyperbolic_geometry::HyperbolicPoint;

/// A distance function over points of type `P`, with optional cheap proxy
/// scoring (see module docs).
///
/// Implementations must satisfy the metric axioms (in particular the
/// triangle inequality) — VP-tree pruning is unsound otherwise.
pub trait Metric<P> {
    /// Exact distance between two points. Symmetric, non-negative.
    fn distance(&self, a: &P, b: &P) -> FixedPoint;

    /// Whether this metric scores with a proxy. When `false` (default),
    /// the tree uses exact distances throughout — zero overhead.
    fn has_proxy(&self) -> bool {
        false
    }

    /// Cheap score, monotone in `distance`. Only called when
    /// [`Self::has_proxy`] is true; the default (exact distance) keeps
    /// proxy-less metrics correct if it is ever called anyway.
    fn proxy(&self, a: &P, b: &P) -> FixedPoint {
        self.distance(a, b)
    }

    /// May the LEFT subtree (entries with `d(vp,·) ≤ median`) be pruned?
    /// `s_query` is the query→vantage score, `s_worst` the k-th-best score.
    /// Must return true only when provably no left entry can beat the
    /// k-th best (a false negative costs a visit, never correctness).
    /// Default (score == distance): `d − τ > median`.
    fn prune_left(&self, s_query: FixedPoint, median: FixedPoint, s_worst: FixedPoint) -> bool {
        s_query - s_worst > median
    }

    /// May the RIGHT subtree (entries with `d(vp,·) ≥ median`) be pruned?
    /// Default (score == distance): `d + τ < median`.
    fn prune_right(&self, s_query: FixedPoint, median: FixedPoint, s_worst: FixedPoint) -> bool {
        s_query + s_worst < median
    }

    /// Which subtree to visit first (heuristic — correctness never depends
    /// on it). Default: left when the query sits inside the median ball.
    fn left_first(&self, s_query: FixedPoint, median: FixedPoint) -> bool {
        s_query < median
    }
}

/// Euclidean distance over decoded semantic coordinate slices.
///
/// Uses gMath's fused kernel: differences, squares, and the accumulator all
/// live at the compute tier, so the sum cannot wrap the way a storage-tier
/// Q64.64 accumulator would for large coordinates or many dimensions.
pub struct EuclideanMetric;

impl Metric<Vec<FixedPoint>> for EuclideanMetric {
    fn distance(&self, a: &Vec<FixedPoint>, b: &Vec<FixedPoint>) -> FixedPoint {
        g_math::fixed_point::imperative::fused::euclidean_distance(a, b)
    }

    fn has_proxy(&self) -> bool {
        true
    }

    /// Squared distance — the fused kernel minus its final sqrt. The sqrt is
    /// ~99% of the exact kernel's cost (measured ~23 us vs ~150 ns) and
    /// squaring is strictly monotone, so ranking and even tie behaviour are
    /// identical; the k winners get exact distances in `knn`'s finish step.
    fn proxy(&self, a: &Vec<FixedPoint>, b: &Vec<FixedPoint>) -> FixedPoint {
        g_math::fixed_point::imperative::fused::euclidean_distance_squared(a, b)
    }

    /// Prune left ⟺ provably `d_q − m > τ`, entirely in squared space.
    /// Squaring both (non-negative, given `d_q > m`) sides:
    ///
    /// ```text
    /// s_q + m − s_τ > 2·√(s_q·m)
    /// ```
    ///
    /// One irrational term, replaced by [`sqrt_upper_bound`] — an upper
    /// bound only ever makes the right side larger, so the test may miss a
    /// prune (a wasted visit) but can never prune a true neighbor.
    ///
    /// Unlike the hyperbolic proxies (ratios < 1), squared Euclidean scores
    /// are unbounded, so `s_q·m` could saturate Q64.64 — and a saturated
    /// product UNDER-estimates the bound, which would flip conservatism.
    /// Guard: refuse to prune when either score is large enough for the
    /// product to exceed the representable range (integer part ≥ 2^31,
    /// i.e. distance ≥ ~46341). Refusing to prune is always sound.
    fn prune_left(&self, s_query: FixedPoint, median: FixedPoint, s_worst: FixedPoint) -> bool {
        if s_query <= median {
            return false; // d_q ≤ m — the left ball may contain neighbors
        }
        if sq_product_may_saturate(s_query, median) {
            return false;
        }
        let two = FixedPoint::from_int(2);
        let x_ub = sqrt_upper_bound(s_query * median);
        s_query + median - s_worst > two * x_ub
    }

    /// Prune right ⟺ provably `m − d_q > τ` (same identity, mirrored:
    /// requires `m > d_q`).
    fn prune_right(&self, s_query: FixedPoint, median: FixedPoint, s_worst: FixedPoint) -> bool {
        if median <= s_query {
            return false;
        }
        if sq_product_may_saturate(s_query, median) {
            return false;
        }
        let two = FixedPoint::from_int(2);
        let x_ub = sqrt_upper_bound(s_query * median);
        s_query + median - s_worst > two * x_ub
    }
}

/// Whether `a * b` risks leaving Q64.64's representable range. Each raw is
/// value·2^64; the product's value is a·b, which needs integer part < 2^63.
/// Requiring both integer parts < 2^31 (raw < 2^95) guarantees it with a
/// full bit to spare.
#[inline]
fn sq_product_may_saturate(a: FixedPoint, b: FixedPoint) -> bool {
    const LIMIT: i128 = 1 << 95;
    a.raw() >= LIMIT || b.raw() >= LIMIT
}

/// A Poincaré-disk point with its squared Euclidean norm cached — the
/// point type of the hyperbolic metric tree. Caching the norm turns each
/// proxy evaluation into one dot product plus a handful of arithmetic ops
/// (no sqrt at all): `|a−b|² = |a|² + |b|² − 2⟨a,b⟩`.
#[derive(Clone, Debug)]
pub struct CachedNormPoint {
    /// The point itself.
    pub point: HyperbolicPoint,
    /// `‖point‖²`, computed once at construction.
    pub norm_sq: FixedPoint,
}

impl CachedNormPoint {
    /// Wrap a point, caching its squared norm.
    pub fn new(point: HyperbolicPoint) -> Self {
        let norm_sq = point.coords().length_squared();
        Self { point, norm_sq }
    }
}

/// Hyperbolic (Poincaré disk) distance — the metric of the semantic disk semantic
/// disk (`docs/SEMANTIC_DISK.md`).
///
/// A true metric on the open disk; callers must supply strictly interior
/// points (derived barycenters always are), keeping distances out of the
/// saturating boundary regime.
///
/// # Proxy: the squared Möbius ratio
///
/// `d(a,b) = 2·atanh(r)` with `r = |a−b| / |1−āb|`. The exact kernel costs
/// ~78 µs/pair (four fixed-point sqrts + atanh, measured); `r²` needs none
/// of them:
///
/// ```text
/// r² = (|a|² + |b|² − 2⟨a,b⟩) / (1 − 2⟨a,b⟩ + |a|²·|b|²)
/// ```
///
/// `r²` is monotone in `r`, hence in `d`. Bounds (both sqrt-free, both
/// provable from the atanh series, both wide-margin under the `r ≤ 0.99`
/// clamp): `2r² ≤ 2r ≤ d` and `d ≤ 2r/(1−r²) ≤ (1+r²)/(1−r²)`.
pub struct HyperbolicMetric;

/// Squared Möbius ratio `r²` from pre-cached squared norms — the sqrt-free,
/// atanh-free proxy score shared by [`HyperbolicMetric`] and the hash-table
/// VP-tree. Monotone in hyperbolic distance; guards mirror the exact
/// kernel's (origin cases, degenerate denominator, boundary cap).
pub(crate) fn hyperbolic_ratio_sq(
    a: &HyperbolicPoint,
    a_norm_sq: FixedPoint,
    b: &HyperbolicPoint,
    b_norm_sq: FixedPoint,
) -> FixedPoint {
    let zero = FixedPoint::from_int(0);
    let one = FixedPoint::from_int(1);
    let cap = constants::near_boundary_sq();

    // Origin special cases mirror hyperbolic_ratio: ratio(0, q) = |q|,
    // so the squared proxy is the squared norm (capped like the main
    // branch, so ties beyond the cap stay consistent).
    let eps_sq = constants::small_epsilon_sq();
    if a_norm_sq < eps_sq {
        return if b_norm_sq > cap { cap } else { b_norm_sq };
    }
    if b_norm_sq < eps_sq {
        return if a_norm_sq > cap { cap } else { a_norm_sq };
    }

    // Cancellation-free squared Euclidean distance and Möbius denominator:
    //   ‖a − b‖² = Σ (a_i − b_i)²
    //   |1 − āb|² = (1 − ‖a‖²)(1 − ‖b‖²) + ‖a − b‖²
    //
    // At deep radii (depth 14–21, where 1 − ‖a‖² ~ 10⁻⁹ and ‖a − b‖² ~ 10⁻¹⁸),
    // shifting intermediate products right by 64 bits drops most significant
    // bits before the division. When the unshifted Q0.128 products fit in u128
    // (true for every deep near-boundary pair), compute the ratio directly in
    // unshifted u128 arithmetic before converting to Q64.64, preserving full
    // precision all the way to `max_safe_radius`.
    let ac = a.coords();
    let bc = b.coords();
    let gap_a = if one > a_norm_sq { one - a_norm_sq } else { zero };
    let gap_b = if one > b_norm_sq { one - b_norm_sq } else { zero };

    let u128_ratio = (|| -> Option<FixedPoint> {
        let ga: u128 = gap_a.raw().try_into().ok()?;
        let gb: u128 = gap_b.raw().try_into().ok()?;
        let gap_prod = ga.checked_mul(gb)?;
        let mut dist_sq_128: u128 = 0;
        for i in 0..ac.len() {
            let d = ac[i].raw().abs_diff(bc[i].raw());
            let sq = d.checked_mul(d)?;
            dist_sq_128 = dist_sq_128.checked_add(sq)?;
        }
        let den_sq_128 = gap_prod.checked_add(dist_sq_128)?;
        if den_sq_128 == 0 {
            return Some(cap);
        }
        // Only engage the exact unshifted Q0.128 path when `den_sq_128 < 2^96`
        // (i.e. `den_sq < 2^-32`, depth >= ~10 where Q64.64 products begin
        // losing significant bits). Two-step 32-bit long division computes
        // `floor(dist_sq_128 * 2^64 / den_sq_128)` with 0 ULP truncation error.
        if den_sq_128 >= (1u128 << 96) {
            return None;
        }
        let shifted = dist_sq_128 << 32;
        let q_hi = shifted / den_sq_128;
        let rem = shifted % den_sq_128;
        let q_lo = (rem << 32) / den_sq_128;
        let raw = ((q_hi << 32) | q_lo) as i128;
        let r_sq = FixedPoint::from_raw(raw);
        Some(if r_sq > cap { cap } else { r_sq })
    })();

    if let Some(r_sq) = u128_ratio {
        return r_sq;
    }

    let two = FixedPoint::from_int(2);
    let dot = ac.dot(bc);
    let mut dist_sq = a_norm_sq + b_norm_sq - two * dot;
    if dist_sq < zero {
        dist_sq = zero; // coincident points + rounding
    }
    let den_sq = one - two * dot + a_norm_sq * b_norm_sq;

    // Degenerate |1−āb| ≈ 0 guard — the SAME threshold the exact kernel
    // uses (`hyperbolic_ratio`), not the older ε² one: that guard sat ten
    // orders of magnitude above the arithmetic floor and saturated deep
    // near-boundary pairs to the cap, scoring a genuinely-near deep
    // neighbor as maximally far (caught by tests/depth.rs at depth 11).
    // Also catches rounding-negative values.
    if den_sq < constants::min_safe_denominator() {
        return cap;
    }

    let r_sq = dist_sq / den_sq;
    if r_sq > cap {
        cap
    } else {
        r_sq
    }
}

/// Provably `d_hi − d_lo > τ`, entirely in squared-ratio space (the tanh
/// subtraction identity with [`sqrt_upper_bound`] standing in for the one
/// irrational term — conservative, so a true neighbor is never pruned).
/// Caller must ensure `s_hi > s_lo`; the expression itself is symmetric.
pub(crate) fn sq_ratio_separation_exceeds(
    s_hi: FixedPoint,
    s_lo: FixedPoint,
    s_tau: FixedPoint,
) -> bool {
    let one = FixedPoint::from_int(1);
    let two = FixedPoint::from_int(2);
    let x_ub = sqrt_upper_bound(s_hi * s_lo);
    let one_minus_x = one - x_ub;
    s_hi + s_lo - two * x_ub > s_tau * (one_minus_x * one_minus_x)
}

impl Metric<CachedNormPoint> for HyperbolicMetric {
    fn distance(&self, a: &CachedNormPoint, b: &CachedNormPoint) -> FixedPoint {
        a.point.hyperbolic_distance(&b.point)
    }

    fn has_proxy(&self) -> bool {
        true
    }

    fn proxy(&self, a: &CachedNormPoint, b: &CachedNormPoint) -> FixedPoint {
        hyperbolic_ratio_sq(&a.point, a.norm_sq, &b.point, b.norm_sq)
    }

    /// Prune left ⟺ provably `d_q − m > τ` — the tanh subtraction identity
    /// (`r(x) = tanh(x/2)` is monotone, `tanh(a−b) = (rₐ−r_b)/(1−rₐr_b)`):
    ///
    /// ```text
    /// d_q − m > τ  ⟺  (r_q − r_m) > r_τ · (1 − r_q·r_m)     [r_q > r_m]
    /// ```
    ///
    /// Exact pruning power — no polynomial-bound loss (bounds like
    /// `d ≥ 2r` saturate at 2 while hyperbolic medians grow without
    /// bound, which collapses pruning at the top of the tree).
    ///
    /// Squaring both (non-negative) sides leaves ONE irrational term,
    /// `x = r_q·r_m = √(s_q·s_m)`:
    ///
    /// ```text
    /// s_q − 2x + s_m > s_τ · (1 − x)²
    /// ```
    ///
    /// The left side falls and the right side rises as x grows (both
    /// factors of d/dx: −2 vs 2·s_τ·(1−x) < 2), so substituting a
    /// GUARANTEED UPPER bound for x — [`sqrt_upper_bound`], pure
    /// integer/fixed-point, no floats, no gMath sqrt — keeps the test
    /// strictly conservative: it may descend a few percent more than
    /// exact, it can never prune a true neighbor.
    fn prune_left(&self, s_query: FixedPoint, median: FixedPoint, s_worst: FixedPoint) -> bool {
        s_query > median && sq_ratio_separation_exceeds(s_query, median, s_worst)
    }

    /// Prune right ⟺ provably `m − d_q > τ` (same identity, mirrored:
    /// requires `r_m > r_q`, i.e. `median > s_query`).
    fn prune_right(&self, s_query: FixedPoint, median: FixedPoint, s_worst: FixedPoint) -> bool {
        median > s_query && sq_ratio_separation_exceeds(median, s_query, s_worst)
    }

    /// Heuristic order (squares are monotone — sqrt-free and exact).
    fn left_first(&self, s_query: FixedPoint, median: FixedPoint) -> bool {
        s_query < median
    }
}

/// A guaranteed UPPER bound on √p in pure integer/fixed-point arithmetic —
/// no floats, no full-precision sqrt. Seed: the power of two above √p,
/// read off the raw bit length (shifts only). One Newton step
/// `x₁ = (x₀ + p/x₀)/2` is ≥ √p for ANY positive x₀ (AM-GM) and lands
/// within ~6.1% from a power-of-two seed. One-sided by construction, so
/// pruning needs no error pad; deterministic by construction, so the
/// no-floats determinism claim stays verifiable.
fn sqrt_upper_bound(p: FixedPoint) -> FixedPoint {
    let raw = p.raw();
    if raw <= 0 {
        return FixedPoint::from_int(0);
    }
    // p = raw / 2^64, so √p = √raw / 2^32. With b = bit_length(raw):
    // √raw < 2^⌈b/2⌉, hence seed_raw = 2^(⌈b/2⌉ + 32) ≥ √p in Q64.64
    // (b ≤ 65 for the r²-products here, so the shift never overflows).
    let b = 128 - (raw as u128).leading_zeros();
    let seed = FixedPoint::from_raw(1i128 << (b.div_ceil(2) + 32));
    // Two Newton steps (each preserves the upper bound): ~6.1% error after
    // the first, ~0.18% after the second — tight enough that pruning
    // visits stay within a few percent of the exact-sqrt count, for the
    // price of two fixed-point divisions.
    let x1 = FixedPoint::from_raw((seed.raw() + (p / seed).raw()) >> 1);
    FixedPoint::from_raw((x1.raw() + (p / x1).raw()) >> 1)
}

/// One tree node: an entry plus the median SCORE that partitions its
/// descendants (left: `score ≤ median`, right: `score ≥ median` —
/// inclusive boundaries; scores are exact distances for proxy-less
/// metrics, monotone surrogates otherwise).
struct TreeNode<P> {
    unique_id: String,
    point: P,
    median: FixedPoint,
    left: Option<Box<TreeNode<P>>>,
    right: Option<Box<TreeNode<P>>>,
}

/// Static VP-tree over `(unique_id, point)` entries under a pluggable metric.
pub struct MetricVpTree<P> {
    root: Option<Box<TreeNode<P>>>,
    len: usize,
}

impl<P> MetricVpTree<P> {
    /// Build a tree from entries. Deterministically selects the lexicographically
    /// smallest `unique_id` as each subtree's vantage point and partitions in
    /// place at the median index (`O(n)` per level, `O(n log n)` total) so the
    /// tree shape is independent of input order and strictly balanced
    /// (`depth <= ceil(log2(n + 1))`) even when every entry shares identical
    /// coordinates.
    pub fn build<M: Metric<P>>(entries: Vec<(String, P)>, metric: &M) -> Self {
        let len = entries.len();
        let zero = FixedPoint::from_int(0);
        let mut items: Vec<Option<(String, P, FixedPoint)>> = entries
            .into_iter()
            .map(|(uid, pt)| Some((uid, pt, zero)))
            .collect();
        let root = Self::build_slice(&mut items, metric);
        Self { root, len }
    }

    /// Number of entries in the tree.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the tree is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Maximum depth of the tree (0 for empty, 1 for a single node).
    #[cfg(test)]
    fn depth(&self) -> usize {
        fn node_depth<P>(n: &Option<Box<TreeNode<P>>>) -> usize {
            match n {
                None => 0,
                Some(b) => 1 + node_depth(&b.left).max(node_depth(&b.right)),
            }
        }
        node_depth(&self.root)
    }

    /// Proxy score when the metric offers one, exact distance otherwise.
    fn score<M: Metric<P>>(metric: &M, a: &P, b: &P) -> FixedPoint {
        if metric.has_proxy() {
            metric.proxy(a, b)
        } else {
            metric.distance(a, b)
        }
    }

    fn build_slice<M: Metric<P>>(
        slice: &mut [Option<(String, P, FixedPoint)>],
        metric: &M,
    ) -> Option<Box<TreeNode<P>>> {
        if slice.is_empty() {
            return None;
        }
        if slice.len() == 1 {
            let (unique_id, point, _) = slice[0].take().unwrap();
            return Some(Box::new(TreeNode {
                unique_id,
                point,
                median: FixedPoint::from_int(0),
                left: None,
                right: None,
            }));
        }

        // Deterministic vantage point: lexicographically smallest unique_id in
        // this slice (independent of input order or partition permutation).
        let vp_idx = slice
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.as_ref().unwrap().0.cmp(&b.1.as_ref().unwrap().0))
            .unwrap()
            .0;
        slice.swap(0, vp_idx);
        let (vp_id, vp_point, _) = slice[0].take().unwrap();

        let rest = &mut slice[1..];
        for slot in rest.iter_mut() {
            let item = slot.as_mut().unwrap();
            item.2 = Self::score(metric, &vp_point, &item.1);
        }

        // Partition in place in O(n) at the median index by total order
        // `(score, unique_id)`. Splitting at `mid` (rather than filtering
        // `score < median`) guarantees strict O(log n) balance even when all
        // points are identical, while preserving the pruning invariants:
        // every left item has `score <= median` and every right item has
        // `score >= median`.
        let mid = rest.len() / 2;
        rest.select_nth_unstable_by(mid, |a, b| {
            let a = a.as_ref().unwrap();
            let b = b.as_ref().unwrap();
            a.2.cmp(&b.2).then_with(|| a.0.cmp(&b.0))
        });
        let median = rest[mid].as_ref().unwrap().2;

        let (left_slice, right_slice) = rest.split_at_mut(mid);
        let left = Self::build_slice(left_slice, metric);
        let right = Self::build_slice(right_slice, metric);

        Some(Box::new(TreeNode {
            unique_id: vp_id,
            point: vp_point,
            median,
            left,
            right,
        }))
    }

    /// Find the k nearest entries to `query`, sorted ascending by
    /// `(distance, unique_id)` with **exact** distances.
    ///
    /// `metric` must be the same metric the tree was built with — pruning is
    /// unsound otherwise (see module docs).
    pub fn knn<M: Metric<P>>(&self, query: &P, k: usize, metric: &M) -> Vec<(String, FixedPoint)> {
        self.knn_filtered(query, k, metric, |_| true)
    }

    /// Like [`Self::knn`], but skips admitting any entry whose `unique_id` is
    /// present in `excluded` (while still using vantage-point triangle
    /// inequality bounds, which hold identically for excluded vantage points).
    ///
    /// Used by the incremental delta-overlay semantic index (G23) so stale or
    /// tombstoned keys never inflate the search ring or displace true winners.
    pub fn knn_excluding<M: Metric<P>>(
        &self,
        query: &P,
        k: usize,
        metric: &M,
        excluded: &std::collections::HashSet<&str>,
    ) -> Vec<(String, FixedPoint)> {
        if excluded.is_empty() {
            self.knn_filtered(query, k, metric, |_| true)
        } else {
            self.knn_filtered(query, k, metric, |uid| !excluded.contains(uid))
        }
    }

    /// Like [`Self::knn`], admitting only entries for which `accept(unique_id)`
    /// returns `true`.
    ///
    /// Triangle-inequality pruning holds identically for rejected vantage
    /// points, and pruning remains disabled until `k` accepted candidates have
    /// been collected, preserving exactness for any subset predicate.
    pub fn knn_filtered<M: Metric<P>, F: Fn(&str) -> bool>(
        &self,
        query: &P,
        k: usize,
        metric: &M,
        accept: F,
    ) -> Vec<(String, FixedPoint)> {
        if k == 0 {
            return Vec::new();
        }

        // Candidates kept sorted ascending by (score, uid); scores are
        // exact distances for proxy-less metrics.
        let mut candidates: Vec<(FixedPoint, &TreeNode<P>)> = Vec::with_capacity(k + 1);
        if let Some(ref root) = self.root {
            Self::search_knn(root, query, k, metric, &accept, &mut candidates);
        }

        // Winners get exact distances (recomputed for proxy metrics — k
        // exact calls total), and the output order is (distance, uid).
        let mut results: Vec<(String, FixedPoint)> = candidates
            .into_iter()
            .map(|(score, node)| {
                let d = if metric.has_proxy() {
                    metric.distance(query, &node.point)
                } else {
                    score
                };
                (node.unique_id.clone(), d)
            })
            .collect();
        results.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        results
    }

    /// Find every entry whose exact distance from `query` is `<= radius`,
    /// sorted ascending by `(distance, unique_id)`.
    ///
    /// `score_upper_bound`: optional upper bound on `metric.proxy(query, p)`
    /// guaranteed to hold whenever `metric.distance(query, p) <= radius`
    /// (`None` disables pruning and verifies every node exactly; for exact
    /// metrics without proxy, pass `Some(radius)`).
    pub fn within_radius<M: Metric<P>>(
        &self,
        query: &P,
        radius: FixedPoint,
        score_upper_bound: Option<FixedPoint>,
        metric: &M,
    ) -> Vec<(String, FixedPoint)> {
        if radius < FixedPoint::from_int(0) {
            return Vec::new();
        }
        let mut out = Vec::new();
        if let Some(ref root) = self.root {
            Self::search_radius(root, query, radius, score_upper_bound, metric, &mut out);
        }
        out.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        out
    }

    fn search_radius<M: Metric<P>>(
        node: &TreeNode<P>,
        query: &P,
        radius: FixedPoint,
        score_ub: Option<FixedPoint>,
        metric: &M,
        out: &mut Vec<(String, FixedPoint)>,
    ) {
        let s = Self::score(metric, query, &node.point);
        let may_match = match score_ub {
            Some(ub) => s <= ub,
            None => true,
        };
        if may_match {
            let d = if metric.has_proxy() {
                metric.distance(query, &node.point)
            } else {
                s
            };
            if d <= radius {
                out.push((node.unique_id.clone(), d));
            }
        }

        let visit_left = match score_ub {
            Some(ub) => !metric.prune_left(s, node.median, ub),
            None => true,
        };
        let visit_right = match score_ub {
            Some(ub) => !metric.prune_right(s, node.median, ub),
            None => true,
        };

        if visit_left {
            if let Some(ref left) = node.left {
                Self::search_radius(left, query, radius, score_ub, metric, out);
            }
        }
        if visit_right {
            if let Some(ref right) = node.right {
                Self::search_radius(right, query, radius, score_ub, metric, out);
            }
        }
    }

    /// The k-th-best score, or `None` while fewer than k candidates are
    /// known (pruning is disabled until the ring is full).
    fn worst_score<P2>(candidates: &[(FixedPoint, P2)], k: usize) -> Option<FixedPoint> {
        if candidates.len() < k {
            return None;
        }
        Some(candidates.last().unwrap().0)
    }

    fn search_knn<'a, M: Metric<P>, F: Fn(&str) -> bool>(
        node: &'a TreeNode<P>,
        query: &P,
        k: usize,
        metric: &M,
        accept: &F,
        candidates: &mut Vec<(FixedPoint, &'a TreeNode<P>)>,
    ) {
        let s = Self::score(metric, query, &node.point);

        // Admit the vantage point under the (score, uid) total order —
        // monotone in (distance, uid) — when accepted by the caller predicate.
        if accept(node.unique_id.as_str()) {
            let full = candidates.len() == k;
            let admit = !full || {
                let worst = candidates.last().unwrap();
                (s, node.unique_id.as_str()) < (worst.0, worst.1.unique_id.as_str())
            };
            if admit {
                candidates.push((s, node));
                candidates.sort_by(|a, b| {
                    a.0.cmp(&b.0)
                        .then_with(|| a.1.unique_id.cmp(&b.1.unique_id))
                });
                if candidates.len() > k {
                    candidates.truncate(k);
                }
            }
        }

        // Pruning decisions belong to the metric (each proves its own
        // bounds; see prune_left/prune_right docs). For proxy-less metrics
        // the defaults are the exact pre-proxy conditions, bit for bit.
        // Pruning stays disabled until k accepted candidates are known.
        let worst = Self::worst_score(candidates, k);
        let descend_left = |worst: Option<FixedPoint>| {
            worst.is_none_or(|w| !metric.prune_left(s, node.median, w))
        };
        let descend_right = |worst: Option<FixedPoint>| {
            worst.is_none_or(|w| !metric.prune_right(s, node.median, w))
        };

        // Closer subtree first for tighter pruning (heuristic — any order
        // is correct); re-read the worst score between the two descents —
        // the first may have shrunk it.
        if metric.left_first(s, node.median) {
            if let Some(ref left) = node.left {
                if descend_left(worst) {
                    Self::search_knn(left, query, k, metric, accept, candidates);
                }
            }
            let worst = Self::worst_score(candidates, k);
            if let Some(ref right) = node.right {
                if descend_right(worst) {
                    Self::search_knn(right, query, k, metric, accept, candidates);
                }
            }
        } else {
            if let Some(ref right) = node.right {
                if descend_right(worst) {
                    Self::search_knn(right, query, k, metric, accept, candidates);
                }
            }
            let worst = Self::worst_score(candidates, k);
            if let Some(ref left) = node.left {
                if descend_left(worst) {
                    Self::search_knn(left, query, k, metric, accept, candidates);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fp(v: i32) -> FixedPoint {
        FixedPoint::from_int(v)
    }

    fn point(coords: &[i32]) -> Vec<FixedPoint> {
        coords.iter().map(|&c| fp(c)).collect()
    }

    /// Brute-force reference: full scan, same (distance, uid) ordering.
    fn brute_knn(
        entries: &[(String, Vec<FixedPoint>)],
        query: &Vec<FixedPoint>,
        k: usize,
    ) -> Vec<(String, FixedPoint)> {
        let mut all: Vec<(FixedPoint, String)> = entries
            .iter()
            .map(|(uid, p)| (EuclideanMetric.distance(query, p), uid.clone()))
            .collect();
        all.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        all.truncate(k);
        all.into_iter().map(|(d, uid)| (uid, d)).collect()
    }

    /// Deterministic pseudo-random coordinates (no rand dependency): a
    /// simple LCG over a fixed seed.
    fn lcg_entries(n: usize, dims: usize, seed: u64) -> Vec<(String, Vec<FixedPoint>)> {
        let mut state = seed;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 33) % 2001) as i32 - 1000 // range [-1000, 1000]
        };
        (0..n)
            .map(|i| {
                let coords: Vec<FixedPoint> = (0..dims).map(|_| fp(next())).collect();
                (format!("node_{:05}", i), coords)
            })
            .collect()
    }

    #[test]
    fn knn_matches_brute_force() {
        for &(n, dims, seed) in &[(50usize, 2usize, 7u64), (200, 4, 42), (500, 8, 1234)] {
            let entries = lcg_entries(n, dims, seed);
            let tree = MetricVpTree::build(entries.clone(), &EuclideanMetric);
            let mut qstate = seed ^ 0xdead_beef;
            let mut next = || {
                qstate = qstate
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((qstate >> 33) % 2001) as i32 - 1000
            };
            for _ in 0..20 {
                let query: Vec<FixedPoint> = (0..dims).map(|_| fp(next())).collect();
                for &k in &[1usize, 5, 17, n + 10] {
                    let got = tree.knn(&query, k, &EuclideanMetric);
                    let want = brute_knn(&entries, &query, k);
                    assert_eq!(got, want, "n={} dims={} k={}", n, dims, k);
                }
            }
        }
    }

    #[test]
    fn ties_break_by_uid() {
        // Four entries at the same point: ties must resolve by uid, and the
        // result must be identical no matter the insertion order.
        let p = point(&[3, 4]);
        let mut entries: Vec<(String, Vec<FixedPoint>)> = ["d", "b", "a", "c"]
            .iter()
            .map(|s| (s.to_string(), p.clone()))
            .collect();
        let tree1 = MetricVpTree::build(entries.clone(), &EuclideanMetric);
        entries.reverse();
        let tree2 = MetricVpTree::build(entries, &EuclideanMetric);

        let query = point(&[0, 0]);
        let r1 = tree1.knn(&query, 2, &EuclideanMetric);
        let r2 = tree2.knn(&query, 2, &EuclideanMetric);
        assert_eq!(r1, r2);
        assert_eq!(r1[0].0, "a");
        assert_eq!(r1[1].0, "b");
    }

    fn hpoint(x: f32, y: f32) -> CachedNormPoint {
        CachedNormPoint::new(HyperbolicPoint::from_f32_slice(&[x, y]))
    }

    /// The load-bearing proxy assumptions: the squared-ratio proxy must be
    /// bracketed by its bounds against the EXACT kernel, on every code
    /// path (main, near-origin, boundary-clamped, coincident), and must
    /// order pairs the same way the exact distance does.
    #[test]
    fn hyperbolic_proxy_bounds_and_monotonicity() {
        let m = HyperbolicMetric;
        let cases = [
            (hpoint(0.3, 0.4), hpoint(-0.2, 0.5)),
            (hpoint(0.0, 0.0), hpoint(0.6, -0.3)),
            (hpoint(0.55, 0.0), hpoint(0.0, 0.0)),
            (hpoint(0.95, 0.0), hpoint(-0.95, 0.0)),
            (hpoint(0.98, 0.01), hpoint(0.97, 0.02)),
            (hpoint(0.1, 0.1), hpoint(0.1, 0.1)),
            (hpoint(0.001, 0.0), hpoint(0.0, 0.001)),
        ];
        let mut scored: Vec<(FixedPoint, FixedPoint)> = Vec::new();
        let two = FixedPoint::from_int(2);
        let one = FixedPoint::from_int(1);
        for (a, b) in &cases {
            let exact = m.distance(a, b);
            let s = m.proxy(a, b);
            // The bound facts the pruning proofs rest on:
            // 2s ≤ d (since s = r² ≤ r) and d ≤ 2r/(1−r²) ⟹ d² ≤ 4s/(1−s)².
            assert!(two * s <= exact, "lower bound violated: s={:?} d={:?}", s, exact);
            let denom = one - s;
            let d_sq_ub = FixedPoint::from_int(4) * s / (denom * denom);
            assert!(
                exact * exact <= d_sq_ub + constants::epsilon(),
                "upper bound violated: d²={:?} ub={:?}",
                exact * exact, d_sq_ub
            );
            scored.push((s, exact));
        }
        // Monotone: sorting by proxy and by exact distance agree.
        let mut by_proxy = scored.clone();
        by_proxy.sort_by(|a, b| a.0.cmp(&b.0));
        let mut by_exact = scored;
        by_exact.sort_by(|a, b| a.1.cmp(&b.1));
        let d_order: Vec<_> = by_proxy.iter().map(|(_, d)| *d).collect();
        let d_expected: Vec<_> = by_exact.iter().map(|(_, d)| *d).collect();
        assert_eq!(d_order, d_expected, "proxy ordering diverged from distance ordering");
    }

    /// Hyperbolic-metric tree results must equal a brute-force exact scan —
    /// the same bar the Euclidean path is held to. Returned distances are
    /// exact (winners are recomputed with the exact kernel).
    #[test]
    fn hyperbolic_knn_matches_brute_force() {
        let m = HyperbolicMetric;
        // Deterministic interior points (norm < ~0.9).
        let mut state = 7u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((state >> 33) % 1800) as f32 / 1000.0) - 0.9 // [-0.9, 0.9)
        };
        let entries: Vec<(String, CachedNormPoint)> = (0..300)
            .map(|i| {
                let (x, y) = (next() * 0.7, next() * 0.7); // keep |p| < 0.9
                (format!("p{:03}", i), hpoint(x, y))
            })
            .collect();
        let tree = MetricVpTree::build(entries.clone(), &m);

        for qi in [0usize, 111, 222] {
            let query = entries[qi].1.clone();
            for k in [1usize, 5, 20] {
                let got = tree.knn(&query, k, &m);
                let mut want: Vec<(FixedPoint, String)> = entries
                    .iter()
                    .map(|(uid, p)| (m.distance(&query, p), uid.clone()))
                    .collect();
                want.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                want.truncate(k);
                let want: Vec<(String, FixedPoint)> =
                    want.into_iter().map(|(d, uid)| (uid, d)).collect();
                assert_eq!(got, want, "qi={} k={}", qi, k);
            }
        }
    }

    #[test]
    fn empty_and_degenerate() {
        let tree: MetricVpTree<Vec<FixedPoint>> =
            MetricVpTree::build(Vec::new(), &EuclideanMetric);
        assert!(tree.is_empty());
        assert!(tree.knn(&point(&[0]), 5, &EuclideanMetric).is_empty());

        let tree = MetricVpTree::build(vec![("only".to_string(), point(&[1]))], &EuclideanMetric);
        assert_eq!(tree.len(), 1);
        let r = tree.knn(&point(&[0]), 3, &EuclideanMetric);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].0, "only");
        assert!(tree.knn(&point(&[0]), 0, &EuclideanMetric).is_empty());
    }

    /// Regression: identical coordinates previously degenerated the VP-tree
    /// into a depth-N linked list (O(N^2) build + stack overflow at scale).
    #[test]
    fn identical_points_stay_logarithmically_balanced() {
        let p = point(&[0, 0, 0, 0]);
        let entries: Vec<(String, Vec<FixedPoint>)> = (0..5_000)
            .map(|i| (format!("n{:05}", i), p.clone()))
            .collect();
        let tree = MetricVpTree::build(entries, &EuclideanMetric);
        assert_eq!(tree.len(), 5_000);
        assert!(
            tree.depth() <= 16,
            "tree degenerated on identical points: depth = {}",
            tree.depth()
        );
        let got = tree.knn(&p, 5, &EuclideanMetric);
        let ids: Vec<&str> = got.iter().map(|(id, _)| id.as_str()).collect();
        assert_eq!(ids, vec!["n00000", "n00001", "n00002", "n00003", "n00004"]);
    }
}
