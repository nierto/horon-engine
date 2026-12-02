//! Lazy per-slice semantic index cache with incremental delta-overlay (G23).
//!
//! Design: `docs/SEMANTIC_INDEX.md`. A VP-tree only prunes correctly for the
//! exact `dim_range` (metric) it was built over, so each queried slice gets
//! its own immutable tree, built lazily on first query and cached.
//!
//! # Incremental Delta-Overlay (G23)
//!
//! Previously, any single semantic mutation invalidated every cached slice and
//! forced an `O(N log N)` rebuild on the next query (~30 ms at 10k nodes).
//! Now, semantic upserts and removals append to a bounded delta log (up to
//! [`SEMANTIC_INDEX_DELTA_MAX`] entries). While a cached slice's build epoch
//! is still covered by the delta log, queries run `O(log N)` VP-tree search
//! excluding dirty/tombstoned keys (`MetricVpTree::knn_excluding`) and merge
//! exact distances over the small delta set — keeping interleaved write+query
//! workloads at `O(log N + Δ)` with **0-ULP exact parity** against a full scan.
//!
//! Once buffered mutations exceed [`SEMANTIC_INDEX_DELTA_MAX`] (e.g. during a
//! bulk load), the delta log resets in `O(1)` and advances `min_covered_epoch`,
//! triggering a clean lazy rebuild on the next query.
//!
//! # Race & Lock Safety
//!
//! - Writers mutate `nodes` FIRST, then acquire `delta.write()` and bump
//!   `epoch` inside it so `delta.entries` is strictly ordered by `epoch`.
//! - Readers lock `slices.read()` then `delta.read()` (strict lock hierarchy;
//!   never nested in reverse).
//! - Builders read `build_epoch = epoch` BEFORE calling `snapshot()` (with no
//!   locks held). Any write landing during `snapshot()` gets `epoch > build_epoch`
//!   and is automatically overlaid on the freshly built tree.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use g_math::fixed_point::Q64_64 as FixedPoint;

use crate::constants::{SEMANTIC_INDEX_DELTA_MAX, SEMANTIC_INDEX_MAX_SLICES};
use crate::metric_tree::{EuclideanMetric, Metric, MetricVpTree};

/// A VP-tree over one dimension slice, tagged with the epoch it was built at.
pub struct SliceIndex {
    /// Semantic epoch at build time.
    epoch: u64,
    /// The immutable tree over `(key, decoded slice coords)`.
    pub tree: MetricVpTree<Vec<FixedPoint>>,
}

/// Bounded deduplicated delta map covering all mutations since `min_covered_epoch`.
///
/// Keyed by node key (`key -> (latest_epoch, latest_coords)`), so repeated
/// updates to a hot key stay O(1) and consume only one delta slot instead of
/// forcing unnecessary VP-tree rebuilds.
struct DeltaLog {
    /// Any cached slice with `slice.epoch >= min_covered_epoch` can obtain exact
    /// current state by overlaying all `entries` with `entry_epoch > slice.epoch`.
    min_covered_epoch: u64,
    entries: HashMap<String, (u64, Option<Vec<u8>>)>,
}

/// Per-slice index cache keyed by `(dim_range.start, dim_range.end)`.
pub struct SemanticIndexCache {
    /// Monotonic semantic epoch counter (bumped after every mutation).
    epoch: AtomicU64,
    /// Bounded delta log of recent semantic upserts/deletes.
    delta: RwLock<DeltaLog>,
    /// Cached slice trees. `BTreeMap` for deterministic eviction order.
    slices: RwLock<BTreeMap<(usize, usize), Arc<SliceIndex>>>,
    /// Diagnostic counter: total full VP-tree builds performed (for tests/metrics).
    build_count: AtomicU64,
}

impl SemanticIndexCache {
    /// Create an empty cache at epoch 0.
    pub fn new() -> Self {
        Self {
            epoch: AtomicU64::new(0),
            delta: RwLock::new(DeltaLog {
                min_covered_epoch: 0,
                entries: HashMap::new(),
            }),
            slices: RwLock::new(BTreeMap::new()),
            build_count: AtomicU64::new(0),
        }
    }

    /// Record a semantic upsert (or clear, when `raw_coords.is_empty()`) for `key`.
    /// Callers must apply the mutation to `nodes` *before* calling this.
    pub fn record_upsert(&self, key: String, raw_coords: Vec<u8>) {
        let coords = if raw_coords.is_empty() {
            None
        } else {
            Some(raw_coords)
        };
        self.push_delta(key, coords);
    }

    /// Record the removal of `key` from the semantic candidate set.
    /// Callers must remove the node from `nodes` *before* calling this.
    pub fn record_remove(&self, key: String) {
        self.push_delta(key, None);
    }

    /// Advance the epoch counter for a structural mutation that did not alter
    /// any key's semantic coordinates (e.g. inserting a node with empty
    /// semantic coords, or retiring a stub already replaced by an embedded node).
    /// Cached slices remain valid without consuming delta-log slots.
    pub fn bump_noop(&self) {
        let _delta = self.delta.write().unwrap_or_else(|e| e.into_inner());
        self.epoch.fetch_add(1, Ordering::SeqCst);
    }

    /// Hard invalidation: advances the epoch and clears the delta log so every
    /// cached slice rebuilds on its next query.
    pub fn bump(&self) {
        let mut delta = self.delta.write().unwrap_or_else(|e| e.into_inner());
        let new_epoch = self.epoch.fetch_add(1, Ordering::SeqCst) + 1;
        delta.entries.clear();
        delta.min_covered_epoch = new_epoch;
    }

    fn push_delta(&self, key: String, coords: Option<Vec<u8>>) {
        let mut delta = self.delta.write().unwrap_or_else(|e| e.into_inner());
        let new_epoch = self.epoch.fetch_add(1, Ordering::SeqCst) + 1;
        let is_new_key = !delta.entries.contains_key(&key);
        if is_new_key && delta.entries.len() >= SEMANTIC_INDEX_DELTA_MAX {
            // Threshold reached (e.g. bulk load of >128 distinct keys): drop
            // the log in O(1) and force a clean rebuild on the next query.
            delta.entries.clear();
            delta.min_covered_epoch = new_epoch;
        } else {
            delta.entries.insert(key, (new_epoch, coords));
        }
    }

    /// Current epoch (test/diagnostic visibility).
    pub fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::SeqCst)
    }

    /// Total number of full VP-tree builds performed by this cache (diagnostic).
    pub fn build_count(&self) -> u64 {
        self.build_count.load(Ordering::Relaxed)
    }

    /// Get the cached tree for `dim_range` if exact (`slice.epoch == current`),
    /// or build a fresh one via `snapshot` and cache it.
    ///
    /// Prefer [`Self::query_or_build`] on query paths so incremental delta
    /// mutations are served in `O(log N + Δ)` without rebuilding.
    pub fn get_or_build<F>(&self, dim_range: &Range<usize>, snapshot: F) -> Arc<SliceIndex>
    where
        F: FnOnce() -> Vec<(String, Vec<FixedPoint>)>,
    {
        let key = (dim_range.start, dim_range.end);

        // Fast path: exact cached tree.
        let current = self.epoch.load(Ordering::SeqCst);
        {
            let slices = self.slices.read().unwrap_or_else(|e| e.into_inner());
            if let Some(idx) = slices.get(&key) {
                if idx.epoch == current {
                    return Arc::clone(idx);
                }
            }
        }

        self.build_and_cache(key, snapshot)
    }

    /// Ensure the VP-tree for `dim_range` is built and cached at the current
    /// epoch. Returns `true` if a fresh build was performed, `false` if the
    /// slice was already warm at the current epoch.
    pub fn warm_slice<F>(&self, dim_range: &Range<usize>, snapshot: F) -> bool
    where
        F: FnOnce() -> Vec<(String, Vec<FixedPoint>)>,
    {
        let key = (dim_range.start, dim_range.end);
        let current = self.epoch.load(Ordering::SeqCst);
        {
            let slices = self.slices.read().unwrap_or_else(|e| e.into_inner());
            if let Some(idx) = slices.get(&key) {
                if idx.epoch == current {
                    return false;
                }
            }
        }
        let _ = self.build_and_cache(key, snapshot);
        true
    }

    /// Answer an exact semantic k-NN query over `dim_range`, serving from the
    /// cached VP-tree + delta overlay whenever covered, and lazily rebuilding
    /// only when no covered slice exists or buffered mutations exceed
    /// [`SEMANTIC_INDEX_DELTA_MAX`].
    pub fn query_or_build<F, D>(
        &self,
        dim_range: &Range<usize>,
        query: &[FixedPoint],
        k: usize,
        snapshot: F,
        decode: D,
    ) -> Vec<(String, FixedPoint)>
    where
        F: FnOnce() -> Vec<(String, Vec<FixedPoint>)>,
        D: Fn(&[u8], &Range<usize>) -> Vec<FixedPoint>,
    {
        if k == 0 {
            return Vec::new();
        }
        let slice_key = (dim_range.start, dim_range.end);
        let query_vec = query.to_vec();

        // Attempt 1: serve from cached slice + delta overlay (read locks only).
        let cached_plan = {
            let slices = self.slices.read().unwrap_or_else(|e| e.into_inner());
            let delta = self.delta.read().unwrap_or_else(|e| e.into_inner());
            slices.get(&slice_key).and_then(|idx| {
                if idx.epoch < delta.min_covered_epoch {
                    return None;
                }
                let overlay = collect_overlay(&delta.entries, idx.epoch);
                if overlay.len() > SEMANTIC_INDEX_DELTA_MAX {
                    return None;
                }
                Some((Arc::clone(idx), overlay))
            })
        };

        if let Some((slice, overlay)) = cached_plan {
            return eval_with_overlay(&slice.tree, &overlay, dim_range, &query_vec, k, &decode);
        }

        // Cache miss or delta threshold exceeded: build fresh tree outside locks.
        let slice = self.build_and_cache(slice_key, snapshot);

        // If any concurrent writes landed during `snapshot()`, overlay them now
        // so the returned result is coherent with the latest committed state.
        let post_overlay = {
            let delta = self.delta.read().unwrap_or_else(|e| e.into_inner());
            if slice.epoch >= delta.min_covered_epoch {
                collect_overlay(&delta.entries, slice.epoch)
            } else {
                HashMap::new()
            }
        };
        eval_with_overlay(&slice.tree, &post_overlay, dim_range, &query_vec, k, &decode)
    }

    fn build_and_cache<F>(&self, key: (usize, usize), snapshot: F) -> Arc<SliceIndex>
    where
        F: FnOnce() -> Vec<(String, Vec<FixedPoint>)>,
    {
        // Read epoch BEFORE snapshot so any concurrent mutation landing mid-build
        // gets `epoch > build_epoch` and is overlaid (or triggers rebuild).
        let build_epoch = self.epoch.load(Ordering::SeqCst);
        let entries = snapshot();
        self.build_count.fetch_add(1, Ordering::Relaxed);
        let index = Arc::new(SliceIndex {
            epoch: build_epoch,
            tree: MetricVpTree::build(entries, &EuclideanMetric),
        });

        let mut slices = self.slices.write().unwrap_or_else(|e| e.into_inner());
        let mut delta = self.delta.write().unwrap_or_else(|e| e.into_inner());
        let min_cov = delta.min_covered_epoch;
        // Drop slices that are no longer covered by the delta log.
        slices.retain(|_, idx| idx.epoch >= min_cov);
        // Replace stale entry for `key` with our newer build (or keep an even
        // newer concurrent build if another thread beat us).
        let result = match slices.get(&key) {
            Some(existing) if existing.epoch >= index.epoch => Arc::clone(existing),
            _ => {
                slices.insert(key, Arc::clone(&index));
                index
            }
        };

        // Deterministic eviction: drop the lowest key that isn't the one just used.
        while slices.len() > SEMANTIC_INDEX_MAX_SLICES {
            let evict = slices
                .keys()
                .find(|&&k| k != key)
                .copied()
                .expect("cache over capacity implies a second key exists");
            slices.remove(&evict);
        }

        // Garbage-collect delta entries already folded into EVERY cached slice
        // so freshly built slices get the full `SEMANTIC_INDEX_DELTA_MAX` budget.
        if let Some(min_slice_epoch) = slices.values().map(|s| s.epoch).min() {
            if min_slice_epoch > delta.min_covered_epoch {
                delta.entries.retain(|_, (ep, _)| *ep > min_slice_epoch);
                delta.min_covered_epoch = min_slice_epoch;
            }
        }

        result
    }

    /// Number of currently cached slices (test visibility).
    pub fn cached_slice_count(&self) -> usize {
        self.slices.read().unwrap_or_else(|e| e.into_inner()).len()
    }
}

/// Collect all delta entries strictly newer than `since_epoch`.
fn collect_overlay(
    entries: &HashMap<String, (u64, Option<Vec<u8>>)>,
    since_epoch: u64,
) -> HashMap<String, Option<Vec<u8>>> {
    let mut overlay = HashMap::new();
    for (key, (epoch, coords)) in entries {
        if *epoch > since_epoch {
            overlay.insert(key.clone(), coords.clone());
        }
    }
    overlay
}

/// Execute an exact top-k query against an immutable VP-tree plus an exact
/// deduplicated overlay of mutated/deleted keys.
fn eval_with_overlay<D>(
    tree: &MetricVpTree<Vec<FixedPoint>>,
    overlay: &HashMap<String, Option<Vec<u8>>>,
    dim_range: &Range<usize>,
    query: &Vec<FixedPoint>,
    k: usize,
    decode: &D,
) -> Vec<(String, FixedPoint)>
where
    D: Fn(&[u8], &Range<usize>) -> Vec<FixedPoint>,
{
    if overlay.is_empty() {
        return tree.knn(query, k, &EuclideanMetric);
    }

    let excluded: HashSet<&str> = overlay.keys().map(String::as_str).collect();
    let mut results = tree.knn_excluding(query, k, &EuclideanMetric, &excluded);

    // Score live overlay entries using exact Euclidean distance (matching
    // `MetricVpTree::knn` and `nearest_semantic_scan` to 0 ULP).
    // Fast proxy filter: skip `sqrt` when we already have k results and the
    // squared distance exceeds the current k-th squared distance.
    let mut worst_dist_sq: Option<FixedPoint> = if results.len() == k {
        let d = results[k - 1].1;
        d.try_mul(d).ok()
    } else {
        None
    };

    for (key, maybe_raw) in overlay {
        let Some(raw) = maybe_raw else {
            continue; // tombstoned / cleared
        };
        let decoded = decode(raw, dim_range);
        if let Some(limit_sq) = worst_dist_sq {
            let proxy_sq = EuclideanMetric.proxy(query, &decoded);
            if proxy_sq > limit_sq {
                continue;
            }
        }
        let dist = EuclideanMetric.distance(query, &decoded);
        results.push((key.clone(), dist));
        if results.len() > k * 2 {
            results.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            results.truncate(k);
            worst_dist_sq = results[k - 1].1.try_mul(results[k - 1].1).ok();
        }
    }

    results.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    results.truncate(k);
    results
}

impl Default for SemanticIndexCache {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fp(v: i32) -> FixedPoint {
        FixedPoint::from_int(v)
    }

    fn encode_1d(v: i32) -> Vec<u8> {
        fp(v).raw().to_le_bytes().to_vec()
    }

    fn decode_1d(raw: &[u8], _r: &Range<usize>) -> Vec<FixedPoint> {
        let raw_i128 = i128::from_le_bytes(raw[0..16].try_into().unwrap());
        vec![FixedPoint::from_raw(raw_i128)]
    }

    fn snapshot_of(n: usize) -> Vec<(String, Vec<FixedPoint>)> {
        (0..n).map(|i| (format!("n{}", i), vec![fp(i as i32)])).collect()
    }

    #[test]
    fn cache_hit_and_epoch_invalidation() {
        let cache = SemanticIndexCache::new();
        let range = 16..17;

        let a = cache.get_or_build(&range, || snapshot_of(3));
        let b = cache.get_or_build(&range, || panic!("must be served from cache"));
        assert!(Arc::ptr_eq(&a, &b));

        cache.bump();
        let c = cache.get_or_build(&range, || snapshot_of(4));
        assert!(!Arc::ptr_eq(&a, &c));
        assert_eq!(c.tree.len(), 4);
    }

    #[test]
    fn delta_overlay_serves_updates_and_deletes_without_rebuilding() {
        let cache = SemanticIndexCache::new();
        let range = 0..1;

        // Initial build: n0=0, n1=1, n2=2, n3=3, n4=4
        let res0 = cache.query_or_build(&range, &[fp(0)], 2, || snapshot_of(5), decode_1d);
        assert_eq!(res0[0].0, "n0");
        assert_eq!(res0[1].0, "n1");
        assert_eq!(cache.build_count(), 1);

        // Move n4 to 0 and delete n0 — MUST NOT rebuild!
        cache.record_upsert("n4".to_string(), encode_1d(0));
        cache.record_remove("n0".to_string());

        let res1 = cache.query_or_build(
            &range,
            &[fp(0)],
            2,
            || panic!("must serve from delta overlay without rebuilding"),
            decode_1d,
        );
        assert_eq!(cache.build_count(), 1);
        assert_eq!(res1[0].0, "n4");
        assert_eq!(res1[0].1, fp(0));
        assert_eq!(res1[1].0, "n1");
        assert_eq!(res1[1].1, fp(1));
    }

    #[test]
    fn distinct_slices_get_distinct_trees() {
        let cache = SemanticIndexCache::new();
        let a = cache.get_or_build(&(16..18), || snapshot_of(2));
        let b = cache.get_or_build(&(16..20), || snapshot_of(5));
        assert!(!Arc::ptr_eq(&a, &b));
        assert_eq!(cache.cached_slice_count(), 2);
    }

    #[test]
    fn eviction_is_bounded_and_deterministic() {
        let cache = SemanticIndexCache::new();
        for i in 0..(SEMANTIC_INDEX_MAX_SLICES + 4) {
            cache.get_or_build(&(i..(i + 1)), || snapshot_of(1));
        }
        assert!(cache.cached_slice_count() <= SEMANTIC_INDEX_MAX_SLICES);
        // The most recently used slice must survive eviction.
        let last = SEMANTIC_INDEX_MAX_SLICES + 3;
        let again = cache.get_or_build(&(last..(last + 1)), || panic!("evicted the hot slice"));
        assert_eq!(again.tree.len(), 1);
    }
}
