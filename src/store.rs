//! store.rs - Simple, ergonomic wrapper around HTTStorage
//!
//! Provides a dead-simple API that hides all internal types (FixedPoint,
//! IntegrationError, geometric signatures, etc.) behind standard Rust types.
//!
//! # Quick Start
//!
//! ```
//! use horon_engine::Store;
//!
//! let store = Store::new();
//! store.put("/greeting", b"Hello, world!").unwrap();
//! let data = store.get("/greeting").unwrap();
//! assert_eq!(data, b"Hello, world!");
//! ```

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};
use std::fmt;
use std::ops::Range;
use std::sync::{Arc, RwLock};

use g_math::fixed_point::Q64_64 as FixedPoint;

use super::config::HTTStorageConfig;
use super::constants::{OUTLIER_KNN, OUTLIER_MIN_POPULATION};
use super::hyperbolic_geometry::HyperbolicPoint;
use super::metric_tree::{
    hyperbolic_ratio_sq, CachedNormPoint, EuclideanMetric, HyperbolicMetric, MetricVpTree,
};
use super::placement::PlacementProvider;
use super::storage::{HTTStorage, NodeInfo};
use super::tensor_network::HyperbolicTensorNetwork;
use super::tree_tensor::IntegrationError;

/// Minimum number of embedded nodes in a non-root subtree before
/// [`Store::nearest_in_subtree`] builds and caches a per-prefix hyperbolic
/// VP-tree instead of running a direct linear scan.
const SUBTREE_VP_FLOOR: usize = 64;

/// Maximum number of non-root subtree VP-trees retained simultaneously per
/// `Store` (invalidated automatically whenever `spatial_epoch` advances).
const MAX_CACHED_SUBTREE_VP_TREES: usize = 32;

// ---------------------------------------------------------------------------
// StoreError
// ---------------------------------------------------------------------------

/// Max-heap element ordered by `(score, key)` so the worst of the top-k sits
/// at the top of a `BinaryHeap` regardless of the payload type `T`.
struct HeapEntry<T>(FixedPoint, String, T);

impl<T> PartialEq for HeapEntry<T> {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0 && self.1 == other.1
    }
}
impl<T> Eq for HeapEntry<T> {}
impl<T> PartialOrd for HeapEntry<T> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl<T> Ord for HeapEntry<T> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.cmp(&other.0).then_with(|| self.1.cmp(&other.1))
    }
}

/// Simplified error type for Store operations.
#[derive(Debug)]
pub enum StoreError {
    /// The requested key was not found.
    NotFound(String),
    /// A key already exists (when an exclusive insert was expected).
    AlreadyExists(String),
    /// The operation was invalid (bad key, configuration error, etc.).
    InvalidOperation(String),
    /// An internal error occurred (lock poisoned, deserialization, etc.).
    Internal(String),
}

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StoreError::NotFound(msg) => write!(f, "not found: {}", msg),
            StoreError::AlreadyExists(msg) => write!(f, "already exists: {}", msg),
            StoreError::InvalidOperation(msg) => write!(f, "invalid operation: {}", msg),
            StoreError::Internal(msg) => write!(f, "internal error: {}", msg),
        }
    }
}

impl std::error::Error for StoreError {}

/// A semantic outlier found by [`Store::find_outliers`]: a node whose
/// average distance to its nearest peers is anomalously large relative to
/// the population under the queried prefix.
#[derive(Debug, Clone, PartialEq)]
pub struct SemanticOutlier {
    /// The outlying node's key.
    pub key: String,
    /// Its average distance to its k nearest peers in the population.
    pub avg_knn_distance: FixedPoint,
    /// How many standard deviations that average sits above the population
    /// mean (always > the requested threshold).
    pub z_score: FixedPoint,
    /// The closest peer — "even its best match is this far away".
    pub nearest_peer: String,
    /// Distance to that closest peer.
    pub nearest_distance: FixedPoint,
}

impl From<IntegrationError> for StoreError {
    fn from(e: IntegrationError) -> Self {
        match e {
            IntegrationError::NotFound(msg) => StoreError::NotFound(msg),
            IntegrationError::AlreadyExists(msg) => StoreError::AlreadyExists(msg),
            IntegrationError::ValidationFailed(msg) | IntegrationError::ConfigurationError(msg) => {
                StoreError::InvalidOperation(msg)
            }
            IntegrationError::OperationFailed(msg)
            | IntegrationError::DeserializationError(msg)
            | IntegrationError::LockError(msg) => StoreError::Internal(msg),
        }
    }
}

// ---------------------------------------------------------------------------
// StoreConfig
// ---------------------------------------------------------------------------

/// Minimal configuration for a Store.
///
/// Power users who need direct control over embedding dimension or other
/// internals should use [`HTTStorage`] directly.
pub struct StoreConfig {
    capacity: usize,
    tau: FixedPoint,
    placement_provider: Option<Arc<dyn PlacementProvider>>,
}

impl StoreConfig {
    /// Create a new config with default capacity (10,000 nodes).
    pub fn new() -> Self {
        Self {
            capacity: 10_000,
            tau: FixedPoint::from_int(0),
            placement_provider: None,
        }
    }

    /// Set the expected number of in-memory nodes.
    ///
    /// **Advisory only**: this sizes internal caches; it does not enforce a
    /// limit. Inserts beyond `capacity` succeed and the store grows unbounded.
    pub fn capacity(mut self, n: usize) -> Self {
        self.capacity = n;
        self
    }

    /// Set the Sarkar embedding scale factor τ.
    ///
    /// Controls the hyperbolic distance between parent and child nodes.
    /// Default is 1.0. Smaller values allow deeper trees within the same
    /// Q64.64 precision budget; larger values give better angular separation
    /// between siblings.
    pub fn tau(mut self, t: FixedPoint) -> Self {
        self.tau = t;
        self
    }

    /// Attach an optional pluggable [`PlacementProvider`] (G29).
    ///
    /// Default (`None`) uses classic planar Sarkar placement with zero
    /// trait-dispatch overhead. When a provider returns non-planar (`d > 2`)
    /// coordinates, spatial queries automatically route through a
    /// full-dimensional hyperbolic VP-tree.
    pub fn placement_provider(mut self, provider: Arc<dyn PlacementProvider>) -> Self {
        self.placement_provider = Some(provider);
        self
    }

    fn to_htt_config(&self) -> HTTStorageConfig {
        HTTStorageConfig {
            dimension: 4,
            max_memory_nodes: self.capacity,
            cache_size: std::cmp::max(self.capacity / 10, 10),
            tau: self.tau,
        }
    }
}

impl Default for StoreConfig {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// QueryAdapter
// ---------------------------------------------------------------------------

/// Result from a query adapter.
#[derive(Debug, Clone)]
pub enum QueryResult {
    /// A single entry with key, data, and metadata.
    Entry {
        /// The entry's path key.
        key: String,
        /// The entry's raw data payload.
        data: Vec<u8>,
        /// The entry's key-value metadata.
        meta: HashMap<String, String>,
    },
    /// A count of matching entries.
    Count(usize),
    /// A list of matching keys.
    Keys(Vec<String>),
}

/// Trait for pluggable query adapters.
///
/// Adapters encapsulate query logic (e.g. search by metadata, semantic
/// similarity, path patterns) and call `Store` methods internally.
/// This is object-safe: `dyn QueryAdapter` works.
pub trait QueryAdapter: Send + Sync {
    /// Execute a query against the store.
    fn execute(&self, store: &Store, query: &str) -> Result<Vec<QueryResult>, StoreError>;
}

// ---------------------------------------------------------------------------
// Store
// ---------------------------------------------------------------------------

/// Epoch-validated per-prefix spatial VP-tree cache for `O(log N_sub)`
/// [`Store::nearest_in_subtree`] queries on non-root subtrees.
type SubtreeVpCache = RwLock<(u64, BTreeMap<String, Arc<MetricVpTree<CachedNormPoint>>>)>;

/// One sample point along a [`Store::geodesic_corridor`]: `(parameter_t, nearest_neighbors)`.
pub type GeodesicCorridorStep = (FixedPoint, Vec<(String, FixedPoint)>);

/// A simple, ergonomic hierarchical data store backed by Hyperbolic Tree Tensors.
///
/// All keys are path-like strings (e.g. `"/users/alice"`). Parent directories
/// are created automatically. The root node `"/"` always exists.
///
/// # Examples
///
/// ```
/// use horon_engine::Store;
/// use g_math::fixed_point::Q64_64 as FixedPoint;
///
/// let store = Store::new();
///
/// // Store and retrieve data
/// store.put("/config/db", b"postgres://localhost").unwrap();
/// assert_eq!(store.get("/config/db").unwrap(), b"postgres://localhost");
///
/// // Coordinates and distances are Q64.64 fixed point, never floats: the
/// // same query returns bit-identical results on any platform. Converting
/// // from a decimal literal is explicit, so the lossy step is visible at
/// // the call site rather than hidden inside the API.
/// let origin: Vec<FixedPoint> = (0..4).map(|_| FixedPoint::from_int(0)).collect();
/// let (path, distance) = store.nearest(&origin).unwrap();
/// ```
pub struct Store {
    inner: HTTStorage,
    subtree_vp_cache: SubtreeVpCache,
}

impl Store {
    /// Create a new Store with default settings (capacity: 10,000).
    pub fn new() -> Self {
        Self::with_config(StoreConfig::new())
    }

    /// Create a new Store with custom configuration.
    pub fn with_config(config: StoreConfig) -> Self {
        let htt_cfg = config.to_htt_config();
        Self {
            inner: HTTStorage::new_with_placement(htt_cfg, config.placement_provider),
            subtree_vp_cache: RwLock::new((0, BTreeMap::new())),
        }
    }

    /// Store data at a key (upsert — inserts or updates).
    ///
    /// Parent directories are created automatically.
    pub fn put(&self, key: &str, data: &[u8]) -> Result<(), StoreError> {
        self.inner.store(key, data, None)?;
        Ok(())
    }

    /// Store data without geometric embedding (data + semantic only).
    ///
    /// Much faster than `put()` for bulk loading — skips Sarkar embedding,
    /// VP-tree, and power diagram construction. Semantic queries
    /// (`nearest_semantic`, `neighbors_semantic`, `get_semantic`) work
    /// normally. Spatial queries (`nearest`, `neighbors`) will not find
    /// nodes loaded this way.
    pub fn put_data_only(&self, key: &str, data: &[u8]) -> Result<(), StoreError> {
        self.inner.store_data_only(key, data, None)?;
        Ok(())
    }

    /// Store data with an explicit child_index for deterministic Sarkar reconstruction.
    ///
    /// Used during snapshot replay: the stored child_index ensures the node gets
    /// the same geometric position regardless of replay order.
    pub fn put_positioned(&self, key: &str, data: &[u8], child_index: u32) -> Result<(), StoreError> {
        self.inner.store_positioned(key, data, None, child_index)?;
        Ok(())
    }

    /// Store data at `key` with an explicit exact Q64.64 Poincaré-ball position
    /// (G29 pluggable placement seam).
    ///
    /// Upsert semantics: if `key` already exists, updates its payload and moves
    /// it to `position`. If `position` has non-zero coordinates beyond the 2D
    /// plane (`position[2..] != 0`), spatial queries automatically route
    /// through the full-dimensional hyperbolic VP-tree.
    pub fn put_with_position(
        &self,
        key: &str,
        data: &[u8],
        position: &[FixedPoint],
    ) -> Result<(), StoreError> {
        self.inner.store_with_position(key, data, None, position)?;
        Ok(())
    }

    /// Move an existing key (embedded or data-only) to an explicit exact Q64.64
    /// Poincaré-ball coordinate, preserving its payload, metadata, children,
    /// and semantic coordinates (G29).
    pub fn set_position(&self, key: &str, position: &[FixedPoint]) -> Result<(), StoreError> {
        self.inner.set_position(key, position)?;
        Ok(())
    }

    /// Returns `true` when at least one embedded node occupies non-planar
    /// (`d > 2`) coordinates and spatial queries (`nearest`, `nearest_k`,
    /// `neighbors`, `find_within`) are automatically routed through the
    /// full-dimensional hyperbolic VP-tree rather than the planar `CellIndex`.
    pub fn uses_non_planar_index(&self) -> bool {
        self.inner
            .shared_htt()
            .tensor_network()
            .uses_non_planar_index()
    }

    /// Retrieve data by key.
    pub fn get(&self, key: &str) -> Result<Vec<u8>, StoreError> {
        Ok(self.inner.retrieve(key)?)
    }

    /// Remove a key and its data.
    pub fn remove(&self, key: &str) -> Result<(), StoreError> {
        self.inner.delete(key)?;
        Ok(())
    }

    /// Check if a key exists.
    pub fn exists(&self, key: &str) -> bool {
        self.inner.exists(key)
    }

    /// List immediate children of a path.
    ///
    /// Returns only direct children (both embedded and data-only), not the full
    /// subtree.
    pub fn children(&self, path: &str) -> Result<Vec<String>, StoreError> {
        Ok(self.inner.children(path)?)
    }

    /// List all keys under a prefix (full subtree).
    pub fn list(&self, prefix: &str) -> Result<Vec<String>, StoreError> {
        Ok(self.inner.list(prefix)?)
    }

    /// Set a metadata field on a key.
    pub fn set_meta(&self, key: &str, name: &str, value: &str) -> Result<(), StoreError> {
        self.inner.set_metadata(key, name, value)?;
        Ok(())
    }

    /// Get all metadata for a key.
    pub fn get_meta(&self, key: &str) -> Result<HashMap<String, String>, StoreError> {
        Ok(self.inner.get_metadata(key)?)
    }

    /// What the engine knows about a node that you did not set: its key, size,
    /// content type, and two **process-local** timestamps.
    ///
    /// The timestamps do not survive a reload — a node is rebuilt in memory
    /// every time a store is opened — so they answer "what changed while this
    /// process was running" and nothing more. Never fold them into a content
    /// hash. Until 0.8.0 they leaked into [`Self::get_meta`] under the names
    /// `created_at` and `updated_at`, where they made two reads of one
    /// unmodified file disagree.
    pub fn get_node_info(&self, key: &str) -> Result<NodeInfo, StoreError> {
        Ok(self.inner.get_node_info(key)?)
    }

    /// Set semantic coordinates on a key (raw Q64.64 bytes, 16 bytes per dimension).
    ///
    /// Each coordinate is 16 bytes (i128 LE). For example, 2 semantic dimensions
    /// requires 32 bytes. Use `FixedPoint::from_f64(value).raw().to_le_bytes()`
    /// to encode each coordinate.
    ///
    /// Returns `InvalidOperation` if `coords` is not a multiple of 16 bytes —
    /// a misaligned vector would otherwise have its trailing partial dimension
    /// silently ignored by distance computations.
    pub fn set_semantic(&self, key: &str, coords: Vec<u8>) -> Result<(), StoreError> {
        if !coords.len().is_multiple_of(16) {
            return Err(StoreError::InvalidOperation(format!(
                "semantic coordinates must be a multiple of 16 bytes (one Q64.64 value per dimension); got {} bytes",
                coords.len()
            )));
        }
        self.inner.set_semantic(key, coords)?;
        Ok(())
    }

    /// Get semantic coordinates for a key (raw Q64.64 bytes).
    ///
    /// Returns empty Vec if no semantic coordinates have been set.
    pub fn get_semantic(&self, key: &str) -> Result<Vec<u8>, StoreError> {
        Ok(self.inner.get_semantic(key)?)
    }

    /// The deepest node this store can place, given its `tau`.
    ///
    /// A node sits at hyperbolic radius `depth × tau`, and Q64.64 stops
    /// representing coordinate differences faithfully past a radius of about
    /// 21 — beyond that every node saturates to the same distance and ranking
    /// becomes arbitrary. Placement past the limit is **refused**, so this is
    /// the number to design against rather than discover by failing.
    ///
    /// Raising `tau` for wider fan-out lowers this proportionally: the default
    /// `tau = 1.0` gives 21, `tau = 2.0` gives 10.
    ///
    /// Full metric fidelity degrades before the hard limit — the step error
    /// along a geodesic is 3.4e-8 at radius 16, 2.0e-4 at 20. See
    /// `docs/ARCHITECTURE.md`.
    pub fn max_depth(&self) -> u32 {
        let tau = self.inner.shared_htt().tensor_network().tau();
        crate::constants::floor_to_u32_saturating(crate::constants::max_safe_radius() / tau)
    }

    /// Find the nearest stored node to an arbitrary point in hyperbolic space.
    ///
    /// Coordinates are in the Poincare disk model (each component in `(-1, 1)`).
    /// The answer is the true nearest node: every surviving candidate is
    /// ranked by exact hyperbolic distance.
    ///
    /// **Cost**: the query's own cell, then rings outward until a proven lower
    /// bound rules out every cell not yet visited. Exact — nothing is capped,
    /// sampled or windowed. How many cells that takes depends on how the tree
    /// is shaped, so this is not O(1); measured figures are in BENCHMARKS.md.
    ///
    /// Returns `(key, hyperbolic_distance)`.
    pub fn nearest(&self, coords: &[FixedPoint]) -> Result<(String, FixedPoint), StoreError> {
        Ok(self.inner.nearest_neighbor_point(coords)?)
    }

    /// Find the k nearest stored nodes to an arbitrary point in hyperbolic space.
    ///
    /// Like `nearest()` but returns multiple candidates, enabling the caller
    /// to post-filter and still get results.
    ///
    /// **Cost**: as `nearest()` — the query's own cell, then rings outward until a proven lower
    /// bound rules out every cell not yet visited. Exact — nothing is capped,
    /// sampled or windowed. How many cells that takes depends on how the tree
    /// is shaped, so this is not O(1); measured figures are in BENCHMARKS.md.
    ///
    /// Returns `(key, hyperbolic_distance)` sorted by ascending distance.
    pub fn nearest_k(&self, coords: &[FixedPoint], k: usize) -> Result<Vec<(String, FixedPoint)>, StoreError> {
        Ok(self.inner.nearest_neighbor_point_k(coords, k)?)
    }

    /// Find the k nearest neighbors of an existing node.
    ///
    /// Returns keys sorted by ascending hyperbolic distance.
    /// The queried key itself is excluded from results.
    ///
    /// **Cost**: as `nearest_k()`, from the queried node's own position.
    pub fn neighbors(&self, path: &str, k: usize) -> Result<Vec<String>, StoreError> {
        Ok(self.inner.find_nearest(path, k)?)
    }

    // -----------------------------------------------------------------------
    // Subtree-scoped spatial & semantic queries + geodesic interpolation (G22)
    // -----------------------------------------------------------------------

    /// Normalize a subtree prefix to canonical leading-slash, no-trailing-slash
    /// form (except `"/"`).
    fn normalize_prefix(prefix: &str) -> String {
        let trimmed = prefix.trim().trim_end_matches('/');
        if trimmed.is_empty() || trimmed == "/" {
            "/".to_string()
        } else if trimmed.starts_with('/') {
            trimmed.to_string()
        } else {
            format!("/{}", trimmed)
        }
    }

    /// Collect the normalized keys in the subtree rooted at `norm_prefix`
    /// (`norm_prefix` itself if it exists, plus all strict descendants).
    fn subtree_keys(&self, norm_prefix: &str) -> Result<Vec<String>, StoreError> {
        let mut keys = self.list(norm_prefix)?;
        if self.exists(norm_prefix) {
            keys.push(norm_prefix.to_string());
        }
        keys.sort();
        keys.dedup();
        Ok(keys)
    }

    /// Returns `true` when `key` is an auto-created empty directory placeholder
    /// (such as the implicit root `"/"` or an automatically materialized parent
    /// path with `content_type == "application/x-directory"` and zero payload
    /// bytes).
    ///
    /// User-written nodes (including nodes with custom payloads written at a
    /// directory path via `put("/dir", b"data")`) return `false`.
    pub fn is_auto_directory(&self, key: &str) -> bool {
        let Ok(info) = self.inner.get_node_info(key) else {
            return false;
        };
        if info.size != 0 {
            return false;
        }
        self.inner
            .get_metadata(key)
            .ok()
            .and_then(|m| m.get("content_type").cloned())
            .is_some_and(|ct| ct == "application/x-directory")
    }

    /// Find the `k` nearest embedded nodes within the subtree rooted at `prefix`
    /// (`prefix` itself if present, plus all descendants under `prefix/`).
    ///
    /// Exact: for `prefix == "/"` delegates to [`Store::nearest_k`]. For
    /// non-root subtrees with at least `SUBTREE_VP_FLOOR` embedded nodes,
    /// lazily builds and caches an epoch-validated hyperbolic [`MetricVpTree`]
    /// so repeated queries run in `O(log N_sub)` with zero DashMap scans; below
    /// the floor, runs a direct squared-Möbius-ratio scan. Ties break
    /// deterministically by `(distance, key)`.
    pub fn nearest_in_subtree(
        &self,
        prefix: &str,
        coords: &[FixedPoint],
        k: usize,
    ) -> Result<Vec<(String, FixedPoint)>, StoreError> {
        let expected_dim = self.inner.dimension();
        if coords.len() != expected_dim {
            return Err(StoreError::InvalidOperation(format!(
                "query has {} coordinates but the store dimension is {}",
                coords.len(),
                expected_dim
            )));
        }
        if k == 0 {
            return Ok(Vec::new());
        }
        let norm_prefix = Self::normalize_prefix(prefix);
        if norm_prefix == "/" {
            let mut results = self.nearest_k(coords, k)?;
            results.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            return Ok(results);
        }

        let query = HyperbolicPoint::from_slice(coords);
        let tn = self.inner.shared_htt().tensor_network();
        let cur_epoch = tn.spatial_epoch();

        // Fast path: epoch-validated cached subtree VP-tree.
        {
            let guard = self
                .subtree_vp_cache
                .read()
                .unwrap_or_else(|e| e.into_inner());
            if guard.0 == cur_epoch {
                if let Some(tree) = guard.1.get(&norm_prefix) {
                    let q = CachedNormPoint::new(query);
                    return Ok(tree.knn(&q, k, &HyperbolicMetric));
                }
            }
        }

        // Cache miss: collect embedded subtree nodes once at `build_epoch`.
        let build_epoch = tn.spatial_epoch();
        let keys = self.subtree_keys(&norm_prefix)?;

        if keys.len() >= SUBTREE_VP_FLOOR {
            let mut entries: Vec<(String, CachedNormPoint)> = Vec::with_capacity(keys.len());
            for key in keys {
                if let Ok(pt) = self.position_fixed(&key) {
                    entries.push((key, CachedNormPoint::new(pt)));
                }
            }
            if entries.len() >= SUBTREE_VP_FLOOR {
                let tree = Arc::new(MetricVpTree::build(entries, &HyperbolicMetric));
                let q = CachedNormPoint::new(query);
                let results = tree.knn(&q, k, &HyperbolicMetric);

                let mut guard = self
                    .subtree_vp_cache
                    .write()
                    .unwrap_or_else(|e| e.into_inner());
                let latest_epoch = tn.spatial_epoch();
                if latest_epoch == build_epoch {
                    if guard.0 != build_epoch {
                        guard.1.clear();
                        guard.0 = build_epoch;
                    }
                    if guard.1.len() >= MAX_CACHED_SUBTREE_VP_TREES
                        && !guard.1.contains_key(&norm_prefix)
                    {
                        if let Some(first_key) = guard.1.keys().next().cloned() {
                            guard.1.remove(&first_key);
                        }
                    }
                    guard.1.insert(norm_prefix, tree);
                }
                return Ok(results);
            }

            // Fewer than `SUBTREE_VP_FLOOR` embedded nodes (mostly data-only):
            // finish directly from the already-collected `entries` without re-scanning.
            let q_norm_sq = query.coords().length_squared();
            let mut heap: BinaryHeap<HeapEntry<HyperbolicPoint>> =
                BinaryHeap::with_capacity(k + 1);
            for (key, cnp) in entries {
                let r_sq = hyperbolic_ratio_sq(&query, q_norm_sq, &cnp.point, cnp.norm_sq);
                if heap.len() < k {
                    heap.push(HeapEntry(r_sq, key, cnp.point));
                } else if let Some(top) = heap.peek() {
                    if r_sq < top.0 || (r_sq == top.0 && key < top.1) {
                        heap.pop();
                        heap.push(HeapEntry(r_sq, key, cnp.point));
                    }
                }
            }
            let mut results: Vec<(String, FixedPoint)> = heap
                .into_iter()
                .map(|HeapEntry(_, key, pt)| (key, query.hyperbolic_distance(&pt)))
                .collect();
            results.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            return Ok(results);
        }

        // Small subtree (< SUBTREE_VP_FLOOR): direct max-heap scan avoids VP-tree build cost.
        let q_norm_sq = query.coords().length_squared();
        let mut heap: BinaryHeap<HeapEntry<HyperbolicPoint>> = BinaryHeap::with_capacity(k + 1);
        for key in keys {
            let Ok(pt) = self.position_fixed(&key) else {
                continue; // data-only nodes have no hyperbolic position
            };
            let r_sq = hyperbolic_ratio_sq(&query, q_norm_sq, &pt, pt.coords().length_squared());
            if heap.len() < k {
                heap.push(HeapEntry(r_sq, key, pt));
            } else if let Some(top) = heap.peek() {
                if r_sq < top.0 || (r_sq == top.0 && key < top.1) {
                    heap.pop();
                    heap.push(HeapEntry(r_sq, key, pt));
                }
            }
        }

        let mut results: Vec<(String, FixedPoint)> = heap
            .into_iter()
            .map(|HeapEntry(_, key, pt)| (key, query.hyperbolic_distance(&pt)))
            .collect();
        results.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        Ok(results)
    }

    /// Find the `k` nearest nodes by Euclidean semantic distance over `dim_range`,
    /// restricted to the subtree rooted at `prefix` (`prefix` itself if present,
    /// plus all descendants under `prefix/`).
    ///
    /// Exact: ranks candidates in squared-distance space with a reusable scratch
    /// buffer and pays `sqrt` only on the `k` winners, breaking ties
    /// deterministically by `(distance, key)`.
    ///
    /// When `prefix` normalizes to `"/"`, delegates directly to
    /// [`Store::nearest_semantic`] (using the delta-overlay VP-tree above the
    /// index floor).
    pub fn nearest_semantic_in_subtree(
        &self,
        prefix: &str,
        query_coords: &[u8],
        k: usize,
        dim_range: Range<usize>,
    ) -> Result<Vec<(String, FixedPoint)>, StoreError> {
        if !query_coords.len().is_multiple_of(16) {
            return Err(StoreError::InvalidOperation(format!(
                "semantic query coordinates must be a multiple of 16 bytes; got {} bytes",
                query_coords.len()
            )));
        }
        Self::check_slice(&dim_range, query_coords.len() / 16, "query vector")?;
        if k == 0 {
            return Ok(Vec::new());
        }

        let norm_prefix = Self::normalize_prefix(prefix);
        if norm_prefix == "/" {
            return self.nearest_semantic(query_coords, k, dim_range);
        }

        let query = HyperbolicTensorNetwork::decode_semantic_slice(query_coords, &dim_range);
        let keys = self.subtree_keys(&norm_prefix)?;
        let mut cand_buf = Vec::with_capacity(query.len());
        let mut heap: BinaryHeap<(FixedPoint, String, Vec<FixedPoint>)> =
            BinaryHeap::with_capacity(k + 1);

        for key in keys {
            let Ok(raw) = self.inner.get_semantic(&key) else {
                continue;
            };
            if raw.is_empty() {
                continue;
            }
            cand_buf.clear();
            for dim in dim_range.clone() {
                cand_buf.push(HyperbolicTensorNetwork::decode_semantic_dim(&raw, dim));
            }
            let dist_sq = g_math::fixed_point::imperative::fused::euclidean_distance_squared(
                &query, &cand_buf,
            );
            if heap.len() < k {
                heap.push((dist_sq, key, cand_buf.clone()));
            } else if let Some((top_d, top_k, _)) = heap.peek() {
                if dist_sq < *top_d || (dist_sq == *top_d && key < *top_k) {
                    heap.pop();
                    heap.push((dist_sq, key, cand_buf.clone()));
                }
            }
        }

        let mut results: Vec<(String, FixedPoint)> = heap
            .into_iter()
            .map(|(_, key, coords)| {
                let d = g_math::fixed_point::imperative::fused::euclidean_distance(&query, &coords);
                (key, d)
            })
            .collect();
        results.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        Ok(results)
    }

    /// Compute the exact Q64.64 hyperbolic midpoint between two arbitrary
    /// Poincaré-ball points `a` and `b`.
    pub fn hyperbolic_midpoint_points(
        a: &[FixedPoint],
        b: &[FixedPoint],
    ) -> Result<Vec<FixedPoint>, StoreError> {
        if a.is_empty() || a.len() != b.len() {
            return Err(StoreError::InvalidOperation(format!(
                "points must be non-empty and have matching dimensions (got {} and {})",
                a.len(),
                b.len()
            )));
        }
        let pa = HyperbolicPoint::from_slice(a);
        let pb = HyperbolicPoint::from_slice(b);
        let mid = pa.hyperbolic_midpoint(&pb);
        Ok(mid.coords().iter().copied().collect())
    }

    /// Compute the exact Q64.64 hyperbolic midpoint between two embedded nodes
    /// `key_a` and `key_b`.
    pub fn hyperbolic_midpoint(
        &self,
        key_a: &str,
        key_b: &str,
    ) -> Result<Vec<FixedPoint>, StoreError> {
        let pa = self.position_fixed(key_a)?;
        let pb = self.position_fixed(key_b)?;
        let mid = pa.hyperbolic_midpoint(&pb);
        Ok(mid.coords().iter().copied().collect())
    }

    /// Sample `steps + 1` points equally spaced in hyperbolic arc length along
    /// the exact geodesic connecting arbitrary Poincaré-ball points `a` and `b`.
    ///
    /// Pure Q64.64 fixed point; returns `InvalidOperation` if `steps == 0` or
    /// dimensions disagree.
    pub fn geodesic_path_points(
        a: &[FixedPoint],
        b: &[FixedPoint],
        steps: usize,
    ) -> Result<Vec<Vec<FixedPoint>>, StoreError> {
        if a.is_empty() || a.len() != b.len() {
            return Err(StoreError::InvalidOperation(format!(
                "points must be non-empty and have matching dimensions (got {} and {})",
                a.len(),
                b.len()
            )));
        }
        if steps == 0 || steps > 1_000_000 {
            return Err(StoreError::InvalidOperation(format!(
                "geodesic steps must be in 1..=1_000_000 (got {})",
                steps
            )));
        }
        let pa = HyperbolicPoint::from_slice(a);
        let pb = HyperbolicPoint::from_slice(b);
        Ok(pa
            .geodesic_path(&pb, steps)
            .into_iter()
            .map(|p| p.coords().iter().copied().collect())
            .collect())
    }

    /// Sample `steps + 1` points equally spaced in hyperbolic arc length along
    /// the exact geodesic from embedded node `key_a` (`t = 0`) to `key_b` (`t = 1`).
    pub fn geodesic_path(
        &self,
        key_a: &str,
        key_b: &str,
        steps: usize,
    ) -> Result<Vec<Vec<FixedPoint>>, StoreError> {
        if steps == 0 || steps > 1_000_000 {
            return Err(StoreError::InvalidOperation(format!(
                "geodesic steps must be in 1..=1_000_000 (got {})",
                steps
            )));
        }
        let pa = self.position_fixed(key_a)?;
        let pb = self.position_fixed(key_b)?;
        Ok(pa
            .geodesic_path(&pb, steps)
            .into_iter()
            .map(|p| p.coords().iter().copied().collect())
            .collect())
    }

    /// Walk the exact hyperbolic geodesic from `key_a` to `key_b` in `steps`
    /// increments and return the `k_per_step` nearest stored nodes at each
    /// parameter value `t = i / steps` — surfaces bridge concepts lying
    /// geometrically along the shortest path between two branches.
    pub fn geodesic_corridor(
        &self,
        key_a: &str,
        key_b: &str,
        steps: usize,
        k_per_step: usize,
    ) -> Result<Vec<GeodesicCorridorStep>, StoreError> {
        let path = self.geodesic_path(key_a, key_b, steps)?;
        let steps_fp = FixedPoint::from_int(steps as i32);
        let mut out = Vec::with_capacity(path.len());
        for (i, coords) in path.iter().enumerate() {
            let t = if i == steps {
                FixedPoint::from_int(1)
            } else {
                FixedPoint::from_int(i as i32) / steps_fp
            };
            let mut near = if k_per_step == 0 {
                Vec::new()
            } else {
                self.nearest_k(coords, k_per_step)?
            };
            near.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            out.push((t, near));
        }
        Ok(out)
    }

    // -----------------------------------------------------------------------
    // Semantic dimensional distance queries
    // -----------------------------------------------------------------------

    /// Reject a dimension slice that cannot carry information.
    ///
    /// `decode_semantic_slice` zero-extends: a dimension past the end of a
    /// stored vector reads as zero. That is deliberate and lets a short vector
    /// compare against a long one. Two cases abuse it:
    ///
    /// - an **empty** range compares nothing, so every pair scores 0;
    /// - a range starting past the end of the *query's own* coordinates means
    ///   the query contributes zeros across the whole slice.
    ///
    /// Either way every candidate ties at distance zero, the deterministic
    /// key tie-break picks k of them, and the caller receives a confident,
    /// reproducible, information-free answer. That is the one thing this
    /// engine refuses to do, so it is an error instead.
    ///
    /// A range that merely *extends past* the data is still fine — that is
    /// zero-extension working as designed.
    fn check_slice(dim_range: &Range<usize>, query_dims: usize, what: &str) -> Result<(), StoreError> {
        if dim_range.start >= dim_range.end {
            return Err(StoreError::InvalidOperation(format!(
                "dimension range {}..{} is empty, so every node would tie at distance \
                 zero and the ranking would be arbitrary",
                dim_range.start, dim_range.end
            )));
        }
        if dim_range.start >= query_dims {
            return Err(StoreError::InvalidOperation(format!(
                "dimension range {}..{} starts past the {} of the {}, which has {} \
                 dimension(s); every value compared would be a zero-extension and the \
                 ranking would be arbitrary",
                dim_range.start, dim_range.end, "end", what, query_dims
            )));
        }
        Ok(())
    }

    /// Find the k nearest nodes by Euclidean distance across a dimensional slice.
    ///
    /// A dimensional slice selects which semantic dimensions to compare.
    /// For example, `16..33` compares only category preference axes,
    /// ignoring operational dimensions. Different slices answer different
    /// questions from the same data.
    ///
    /// `query_coords`: raw Q64.64 bytes (16 bytes per dimension).
    /// `k`: number of nearest neighbors to return.
    /// `dim_range`: which dimensions to include in the distance calculation.
    ///
    /// Returns `(key, distance)` sorted ascending by `(distance, key)` —
    /// ties break deterministically.
    /// Returns `InvalidOperation` if `query_coords` is not a multiple of 16 bytes.
    ///
    /// **Complexity** (`docs/SEMANTIC_INDEX.md`): stores below
    /// `SEMANTIC_INDEX_MIN_NODES` use a brute-force O(n × d) scan. Larger
    /// stores use a lazily built per-`dim_range` VP-tree: O(log n) expected
    /// per warm query on low-dimensional slices; the first query for a slice
    /// after any semantic write pays an O(n log n) rebuild. Results are
    /// identical on both paths.
    pub fn nearest_semantic(
        &self,
        query_coords: &[u8],
        k: usize,
        dim_range: Range<usize>,
    ) -> Result<Vec<(String, FixedPoint)>, StoreError> {
        if !query_coords.len().is_multiple_of(16) {
            return Err(StoreError::InvalidOperation(format!(
                "semantic query coordinates must be a multiple of 16 bytes; got {} bytes",
                query_coords.len()
            )));
        }
        Self::check_slice(&dim_range, query_coords.len() / 16, "query vector")?;
        let results = self.inner.nearest_semantic(query_coords, k, &dim_range)?;
        Ok(results)
    }

    /// Find the k nearest nodes to an existing node by semantic dimensional distance.
    ///
    /// Reads the node's semantic coordinates and finds the closest other nodes
    /// in the specified dimensional slice. The queried node is excluded.
    ///
    /// **Complexity**: same routing as [`Store::nearest_semantic`] (indexed
    /// above the node floor, brute-force below).
    ///
    /// Returns keys sorted by ascending semantic distance.
    pub fn neighbors_semantic(
        &self,
        path: &str,
        k: usize,
        dim_range: Range<usize>,
    ) -> Result<Vec<(String, FixedPoint)>, StoreError> {
        let anchor_dims = self.get_semantic(path)?.len() / 16;
        Self::check_slice(&dim_range, anchor_dims, "anchor node")?;
        let results = self.inner.neighbors_semantic(path, k, &dim_range)?;
        Ok(results)
    }

    /// Find the k stored nodes most similar to an existing node across a
    /// dimensional slice — "what's like this one?".
    ///
    /// This is [`Store::neighbors_semantic`] under a task-shaped name: it
    /// reads the node's semantic coordinates and returns the k nearest other
    /// nodes by Euclidean distance over `dim_range`, sorted ascending by
    /// `(distance, key)`. Same routing and cost as `nearest_semantic`.
    pub fn find_similar(
        &self,
        key: &str,
        k: usize,
        dim_range: Range<usize>,
    ) -> Result<Vec<(String, FixedPoint)>, StoreError> {
        self.neighbors_semantic(key, k, dim_range)
    }

    /// Execute a two-stage stratified geometric query directly on this store:
    /// Stage 1 filters by exact categorical metadata predicates; Stage 2 ranks
    /// survivors by the deterministic Q64.64 asymmetric weighted shortfall
    /// quasimetric and returns a replayable SHA3-256 [`crate::QueryReceipt`].
    pub fn query_stratified(
        &self,
        query: &crate::stratified::StratifiedQuery,
    ) -> Result<crate::stratified::StratifiedQueryResponse, StoreError> {
        crate::stratified::execute_stratified_query(self, query, |_| true)
    }

    /// Like [`Self::query_stratified`], restricting evaluation to keys where
    /// `allow_key(key)` returns `true` (e.g. for GACL read-access enforcement
    /// before candidate hashing or scoring).
    pub fn query_stratified_filtered<F>(
        &self,
        query: &crate::stratified::StratifiedQuery,
        allow_key: F,
    ) -> Result<crate::stratified::StratifiedQueryResponse, StoreError>
    where
        F: FnMut(&str) -> bool,
    {
        crate::stratified::execute_stratified_query(self, query, allow_key)
    }

    /// Compute the exact multi-objective Pareto non-dominated frontier over
    /// Stage-1 categorical survivors using deterministic Q64.64 shortfall and
    /// headroom comparison, returning a replayable SHA3-256 [`crate::QueryReceipt`].
    pub fn pareto_frontier(
        &self,
        query: &crate::stratified::StratifiedQuery,
    ) -> Result<crate::stratified::StratifiedQueryResponse, StoreError> {
        crate::stratified::execute_pareto_frontier(self, query, |_| true)
    }

    /// Like [`Self::pareto_frontier`], restricting evaluation to keys where
    /// `allow_key(key)` returns `true`.
    pub fn pareto_frontier_filtered<F>(
        &self,
        query: &crate::stratified::StratifiedQuery,
        allow_key: F,
    ) -> Result<crate::stratified::StratifiedQueryResponse, StoreError>
    where
        F: FnMut(&str) -> bool,
    {
        crate::stratified::execute_pareto_frontier(self, query, allow_key)
    }

    /// Find semantic outliers among the nodes under a key prefix:
    /// nodes whose average distance to their nearest peers is anomalously
    /// large relative to the population.
    ///
    /// For each node under `prefix` that has semantic coordinates, computes
    /// the average distance to its `OUTLIER_KNN` (10, capped at
    /// population−1) nearest peers **within the same population** over
    /// `dim_range`, then flags nodes whose average exceeds the population
    /// mean by more than `z_threshold` standard deviations. Returns outliers
    /// sorted by descending z-score (ties by key). This is the
    /// "room 403 rates unlike its floor-mates" / "course far from every
    /// peer" query as one call.
    ///
    /// Statistics are computed strictly within the prefix population — nodes
    /// outside `prefix` (or without coordinates) neither appear nor skew the
    /// baseline. Populations below `OUTLIER_MIN_POPULATION` (5) return no
    /// outliers: z-scores over a handful of nodes are noise, not findings.
    ///
    /// **Complexity**: builds a dedicated VP-tree over the population
    /// (O(m log m) distance evaluations) plus one k-NN query per node —
    /// ~seconds at 10k nodes, versus the O(m²) pairwise scan this replaces.
    /// Deterministic: identical stores produce identical results.
    ///
    /// Returns `InvalidOperation` if `z_threshold` is not a finite positive
    /// number.
    pub fn find_outliers(
        &self,
        prefix: &str,
        z_threshold: FixedPoint,
        dim_range: Range<usize>,
    ) -> Result<Vec<SemanticOutlier>, StoreError> {
        if z_threshold <= FixedPoint::from_int(0) {
            return Err(StoreError::InvalidOperation(format!(
                "z_threshold must be a positive number; got {}",
                z_threshold.to_f64()
            )));
        }
        // No single query vector here, so only the empty-range case is
        // checkable without scanning the population.
        if dim_range.start >= dim_range.end {
            return Err(StoreError::InvalidOperation(format!(
                "dimension range {}..{} is empty, so every node would tie at distance \
                 zero and no node could be an outlier",
                dim_range.start, dim_range.end
            )));
        }

        // Population: prefix members with semantic coordinates, key-sorted
        // (deterministic accumulation order for the statistics below).
        let mut keys = self.list(prefix)?;
        keys.sort();
        let entries: Vec<(String, Vec<FixedPoint>)> = keys
            .into_iter()
            .filter_map(|key| {
                let coords = self.inner.get_semantic(&key).ok()?;
                if coords.is_empty() {
                    return None;
                }
                Some((
                    key,
                    HyperbolicTensorNetwork::decode_semantic_slice(&coords, &dim_range),
                ))
            })
            .collect();

        if entries.len() < OUTLIER_MIN_POPULATION {
            return Ok(Vec::new());
        }

        // Population-local index: outlier statistics must not be skewed by
        // nodes outside the prefix, so the store-wide slice cache is not
        // reusable here.
        let tree = MetricVpTree::build(entries.clone(), &EuclideanMetric);
        let k = OUTLIER_KNN.min(entries.len() - 1);

        // Per-node average k-NN distance (querying k+1 to skip self).
        let zero = FixedPoint::from_int(0);
        let mut scored: Vec<(String, FixedPoint, String, FixedPoint)> = entries
            .iter()
            .map(|(key, point)| {
                let peers: Vec<(String, FixedPoint)> = tree
                    .knn(point, k + 1, &EuclideanMetric)
                    .into_iter()
                    .filter(|(id, _)| id != key)
                    .take(k)
                    .collect();
                let sum = peers.iter().fold(zero, |acc, (_, d)| acc + *d);
                let avg = sum / FixedPoint::from_int(k as i32);
                let (nearest_peer, nearest_distance) = peers[0].clone();
                (key.clone(), avg, nearest_peer, nearest_distance)
            })
            .collect();

        // Population statistics in fixed point: these feed the z-score that
        // decides which nodes are reported, so float arithmetic here would
        // put a nondeterministic step inside a query result.
        let n = FixedPoint::from_int(scored.len() as i32);
        let mean = scored.iter().fold(zero, |acc, (_, avg, _, _)| acc + *avg) / n;
        let variance = scored
            .iter()
            .fold(zero, |acc, (_, avg, _, _)| {
                let d = *avg - mean;
                acc + d * d
            })
            / n;
        let stdev = variance.sqrt();
        if stdev <= FixedPoint::from_raw(1) {
            return Ok(Vec::new()); // uniform population — no outliers
        }

        scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });

        Ok(scored
            .into_iter()
            .filter_map(|(key, avg, nearest_peer, nearest_distance)| {
                let z_score = (avg - mean) / stdev;
                (z_score > z_threshold).then_some(SemanticOutlier {
                    key,
                    avg_knn_distance: avg,
                    z_score,
                    nearest_peer,
                    nearest_distance,
                })
            })
            .collect())
    }

    /// Upgrade a data-only key (inserted via [`Store::put_data_only`]) to a
    /// full geometric embedding, in place.
    ///
    /// Missing ancestors are embedded first; the node's key, value,
    /// metadata, and semantic coordinates are preserved. After this call the
    /// key participates in spatial queries (`nearest`, `neighbors`,
    /// `find_within`) and has a [`Store::position`].
    ///
    /// Returns whether this call performed the upgrade (`false` = the key
    /// was already embedded; idempotent). Positions are derived state, not
    /// persisted: deterministic for a fixed operation sequence, but a
    /// lazily-loaded store must re-embed after reopening.
    pub fn embed_existing(&self, key: &str) -> Result<bool, StoreError> {
        Ok(self.inner.embed_existing(key)?)
    }

    /// Embed the prefix node (when it exists) and every data-only key under
    /// it (convenience). Parents embed before children (sorted order +
    /// ancestor recursion). Returns how many keys this call upgraded.
    pub fn embed_all(&self, prefix: &str) -> Result<usize, StoreError> {
        let mut upgraded = 0;
        if self.exists(prefix) && self.embed_existing(prefix)? {
            upgraded += 1;
        }
        let mut keys = self.list(prefix)?;
        keys.sort();
        for key in keys {
            if self.embed_existing(&key)? {
                upgraded += 1;
            }
        }
        Ok(upgraded)
    }

    /// Parallel disjoint-subtree bulk embedding (G28), guaranteed **bit-identical**
    /// to [`Store::embed_all`].
    ///
    /// Embeds the shallow frontier sequentially in sorted order until disjoint
    /// subtree roots fan out, then embeds each independent subtree concurrently
    /// across `std::thread::available_parallelism()` workers using
    /// `std::thread::scope` (no extra dependencies; falls back cleanly to
    /// sequential execution on `wasm32`).
    ///
    /// Because every parent's children are always embedded in identical sorted
    /// order and Sarkar placement depends only on `(parent_position, child_index, tau)`,
    /// every node lands at the exact same 128-bit Q64.64 Poincaré coordinates as
    /// sequential [`Store::embed_all`].
    pub fn embed_all_parallel(&self, prefix: &str) -> Result<usize, StoreError> {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        self.embed_all_parallel_with_threads(prefix, threads)
    }

    /// Parallel disjoint-subtree bulk embedding with an explicit worker count.
    ///
    /// `threads <= 1` (or `wasm32`) runs the identical sorted sequential path.
    pub fn embed_all_parallel_with_threads(
        &self,
        prefix: &str,
        threads: usize,
    ) -> Result<usize, StoreError> {
        let norm_prefix = Self::normalize_prefix(prefix);
        let mut upgraded = 0usize;
        if self.exists(&norm_prefix) && self.embed_existing(&norm_prefix)? {
            upgraded += 1;
        }

        let mut keys = self.list(&norm_prefix)?;
        if keys.is_empty() {
            return Ok(upgraded);
        }
        keys.sort();

        #[cfg(target_arch = "wasm32")]
        let effective_threads = {
            let _ = threads;
            1usize
        };
        #[cfg(not(target_arch = "wasm32"))]
        let effective_threads = threads.max(1);

        if effective_threads <= 1 || keys.len() < 16 {
            for key in keys {
                if self.embed_existing(&key)? {
                    upgraded += 1;
                }
            }
            return Ok(upgraded);
        }

        let min_depth = keys
            .iter()
            .map(|k| key_depth(k))
            .min()
            .unwrap_or(1);
        let max_depth = keys
            .iter()
            .map(|k| key_depth(k))
            .max()
            .unwrap_or(min_depth);

        // Choose the shallowest frontier depth where disjoint subtrees fan out
        // cleanly across workers.
        let mut split_depth = min_depth;
        for d in min_depth..=max_depth {
            let mut roots: HashSet<&str> = HashSet::new();
            for k in &keys {
                if key_depth(k) >= d {
                    roots.insert(ancestor_at_depth(k, d));
                }
            }
            split_depth = d;
            if roots.len() >= effective_threads {
                break;
            }
        }

        // Phase 1: embed all keys up to and including `split_depth` sequentially
        // in exact sorted order so every frontier root has bit-identical placement.
        let mut buckets: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for key in keys {
            if key_depth(&key) <= split_depth {
                if self.embed_existing(&key)? {
                    upgraded += 1;
                }
            } else {
                let root = ancestor_at_depth(&key, split_depth).to_string();
                buckets.entry(root).or_default().push(key);
            }
        }

        if buckets.is_empty() {
            return Ok(upgraded);
        }
        if buckets.len() == 1 {
            for (_, bucket) in buckets {
                for key in bucket {
                    if self.embed_existing(&key)? {
                        upgraded += 1;
                    }
                }
            }
            return Ok(upgraded);
        }

        // Phase 2: pack disjoint subtrees across `worker_count` lanes (largest
        // subtrees assigned first for balanced load; each subtree stays intact
        // in sorted order inside one lane).
        let worker_count = effective_threads.min(buckets.len());
        let mut ordered_buckets: Vec<Vec<String>> = buckets.into_values().collect();
        ordered_buckets.sort_by_key(|b| std::cmp::Reverse(b.len()));

        let mut lanes: Vec<Vec<Vec<String>>> = (0..worker_count).map(|_| Vec::new()).collect();
        let mut lane_loads: Vec<usize> = vec![0; worker_count];
        for bucket in ordered_buckets {
            let best = lane_loads
                .iter()
                .enumerate()
                .min_by_key(|(_, &load)| load)
                .map(|(i, _)| i)
                .unwrap_or(0);
            lane_loads[best] += bucket.len();
            lanes[best].push(bucket);
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            let lane_results: Vec<Result<usize, StoreError>> = std::thread::scope(|scope| {
                let handles: Vec<_> = lanes
                    .into_iter()
                    .map(|lane| {
                        scope.spawn(move || {
                            let mut local = 0usize;
                            for bucket in lane {
                                for key in bucket {
                                    if self.embed_existing(&key)? {
                                        local += 1;
                                    }
                                }
                            }
                            Ok(local)
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().unwrap_or_else(|_| {
                            Err(StoreError::Internal(
                                "embed_all_parallel worker thread panicked".to_string(),
                            ))
                        })
                    })
                    .collect()
            });
            for r in lane_results {
                upgraded += r?;
            }
        }

        #[cfg(target_arch = "wasm32")]
        {
            for lane in lanes {
                for bucket in lane {
                    for key in bucket {
                        if self.embed_existing(&key)? {
                            upgraded += 1;
                        }
                    }
                }
            }
        }

        Ok(upgraded)
    }

    /// Warm one or more semantic slice VP-trees concurrently (G28).
    ///
    /// Deduplicates identical slice ranges, validates every range (`start < end`),
    /// and builds all uncached slices in parallel via `std::thread::scope`
    /// (sequential on `wasm32`). No-op when the store has fewer nodes than
    /// `SEMANTIC_INDEX_MIN_NODES`. Returns how many VP-trees were freshly built.
    pub fn warm_semantic_slices(&self, slices: &[Range<usize>]) -> Result<usize, StoreError> {
        let mut unique: Vec<Range<usize>> = Vec::with_capacity(slices.len());
        let mut seen: HashSet<(usize, usize)> = HashSet::new();
        for r in slices {
            if r.start >= r.end {
                return Err(StoreError::InvalidOperation(format!(
                    "dimension range {}..{} is empty",
                    r.start, r.end
                )));
            }
            if seen.insert((r.start, r.end)) {
                unique.push(r.clone());
            }
        }
        if unique.is_empty() {
            return Ok(0);
        }

        let tn = self.inner.shared_htt().tensor_network();
        #[cfg(target_arch = "wasm32")]
        {
            let mut built = 0usize;
            for r in &unique {
                if tn.warm_semantic_slice(r) {
                    built += 1;
                }
            }
            Ok(built)
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            let workers = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(unique.len());
            if workers <= 1 {
                let mut built = 0usize;
                for r in &unique {
                    if tn.warm_semantic_slice(r) {
                        built += 1;
                    }
                }
                return Ok(built);
            }
            let chunk_size = unique.len().div_ceil(workers);
            let counts: Vec<usize> = std::thread::scope(|scope| {
                let handles: Vec<_> = unique
                    .chunks(chunk_size)
                    .map(|chunk| {
                        scope.spawn(move || {
                            let mut local = 0usize;
                            for r in chunk {
                                if tn.warm_semantic_slice(r) {
                                    local += 1;
                                }
                            }
                            local
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap_or(0))
                    .collect()
            });
            Ok(counts.into_iter().sum())
        }
    }

    /// The hyperbolic (Poincaré) position of a stored key.
    ///
    /// Errors for unknown keys and for data-only nodes (no embedding).
    pub fn position(&self, key: &str) -> Result<Vec<FixedPoint>, StoreError> {
        let point = self.inner.position(key)?;
        Ok(point.coords().iter().copied().collect())
    }

    /// The exact fixed-point position — crate-internal (semantic disk
    /// derives barycenters from it without an f64 round-trip).
    pub(crate) fn position_fixed(
        &self,
        key: &str,
    ) -> Result<crate::hyperbolic_geometry::HyperbolicPoint, StoreError> {
        Ok(self.inner.position(key)?)
    }

    /// Monotone counter of semantic-relevant mutations (coordinate writes,
    /// inserts, deletes). External caches over semantic state — e.g. the semantic disk
    /// [`crate::semantic_disk::SemanticDisk`] — tag their builds with it and
    /// rebuild when it has advanced, exactly like the internal index cache.
    pub fn semantic_epoch(&self) -> u64 {
        self.inner.semantic_epoch()
    }

    /// Unique per-store instance identity for external caches (`SemanticDisk`).
    pub(crate) fn store_id(&self) -> u64 {
        self.inner.shared_htt().tensor_network().store_id()
    }

    /// Compute the Euclidean distance between two raw semantic coordinate vectors
    /// across a dimensional slice.
    ///
    /// Utility method for computing distances without querying the store.
    pub fn semantic_distance(
        coords_a: &[u8],
        coords_b: &[u8],
        dim_range: Range<usize>,
    ) -> FixedPoint {
        HyperbolicTensorNetwork::semantic_distance(coords_a, coords_b, &dim_range)
    }

    /// Find all nodes within a hyperbolic distance of an existing node.
    ///
    /// **Cost**: ring expansion bounded by `radius` rather than by a running
    /// k-th distance, so it grows with the radius and the result size. A
    /// radius too large to express as a `cosh` prunes nothing and sweeps the
    /// whole index — slow, but still exact.
    pub fn find_within(&self, path: &str, radius: FixedPoint) -> Result<Vec<String>, StoreError> {
        Ok(self.inner.find_in_radius(path, radius)?)
    }

    /// Execute a query using a pluggable adapter.
    ///
    /// The adapter receives a reference to this store and the query string,
    /// and returns results by calling `get`, `list`, `neighbors`, etc.
    pub fn query(&self, adapter: &dyn QueryAdapter, query: &str) -> Result<Vec<QueryResult>, StoreError> {
        adapter.execute(self, query)
    }

    /// Number of stored entries (excludes the root node).
    pub fn len(&self) -> usize {
        self.inner.node_count().saturating_sub(1) // exclude root
    }

    /// Returns `true` if the store contains no user data.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Access the underlying `HTTStorage` for advanced operations.
    pub fn inner(&self) -> &HTTStorage {
        &self.inner
    }

    /// Mutably access the underlying `HTTStorage` for advanced operations.
    #[deprecated(note = "All HTTStorage methods now take &self; use inner() instead")]
    pub fn inner_mut(&mut self) -> &mut HTTStorage {
        &mut self.inner
    }
}

/// Depth of a normalized path (`"/"` → 0, `"/a"` → 1, `"/a/b"` → 2).
fn key_depth(key: &str) -> usize {
    if key == "/" {
        0
    } else {
        key.bytes().filter(|&b| b == b'/').count()
    }
}

/// Ancestor prefix of a normalized path at `depth >= 1`
/// (e.g. `ancestor_at_depth("/a/b/c", 2) == "/a/b"`).
fn ancestor_at_depth(key: &str, depth: usize) -> &str {
    if depth == 0 {
        return "/";
    }
    let mut seen = 0usize;
    for (idx, b) in key.bytes().enumerate() {
        if b == b'/' {
            if seen == depth {
                return &key[..idx];
            }
            seen += 1;
        }
    }
    key
}

/// Compute the lowest common ancestor path and tree path hop count between two
/// normalized slash-delimited keys (e.g. `"/a/b/c"` and `"/a/d"` → `("/a", 3)`).
impl Default for Store {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {

/// Exact fixed-point coordinates from decimal literals.
fn fp(vals: &[f64]) -> Vec<g_math::fixed_point::Q64_64> {
    vals.iter().map(|&v| g_math::fixed_point::Q64_64::from_f64(v)).collect()
}

    use super::*;

    #[test]
    fn test_new_store_is_empty() {
        let store = Store::new();
        assert!(store.is_empty());
        assert_eq!(store.len(), 0);
    }

    #[test]
    fn test_put_get_roundtrip() {
        let store = Store::new();
        store.put("/hello", b"world").unwrap();
        assert_eq!(store.get("/hello").unwrap(), b"world");
    }

    #[test]
    fn test_upsert() {
        let store = Store::new();
        store.put("/key", b"v1").unwrap();
        store.put("/key", b"v2").unwrap();
        assert_eq!(store.get("/key").unwrap(), b"v2");
    }

    #[test]
    fn test_remove() {
        let store = Store::new();
        store.put("/tmp", b"data").unwrap();
        assert!(store.exists("/tmp"));
        store.remove("/tmp").unwrap();
        assert!(!store.exists("/tmp"));
    }

    #[test]
    fn test_exists() {
        let store = Store::new();
        assert!(!store.exists("/nope"));
        store.put("/yes", b"").unwrap();
        assert!(store.exists("/yes"));
    }

    #[test]
    fn test_children() {
        let store = Store::new();
        store.put("/a/b", b"1").unwrap();
        store.put("/a/c", b"2").unwrap();
        store.put("/a/c/d", b"3").unwrap();

        let kids = store.children("/a").unwrap();
        assert!(kids.contains(&"/a/b".to_string()));
        assert!(kids.contains(&"/a/c".to_string()));
        // /a/c/d is a grandchild, not a direct child
        assert!(!kids.contains(&"/a/c/d".to_string()));
    }

    #[test]
    fn test_list() {
        let store = Store::new();
        store.put("/x/y", b"1").unwrap();
        store.put("/x/z", b"2").unwrap();

        let all = store.list("/x").unwrap();
        assert!(all.contains(&"/x/y".to_string()));
        assert!(all.contains(&"/x/z".to_string()));
    }

    #[test]
    fn test_metadata() {
        let store = Store::new();
        store.put("/doc", b"content").unwrap();
        store.set_meta("/doc", "author", "alice").unwrap();

        let meta = store.get_meta("/doc").unwrap();
        assert_eq!(meta.get("author"), Some(&"alice".to_string()));
    }

    #[test]
    fn test_nearest() {
        let store = Store::new();
        store.put("/a", b"a").unwrap();
        store.put("/b", b"b").unwrap();

        let (path, dist) = store.nearest(&fp(&[0.0, 0.0, 0.0, 0.0])).unwrap();
        // Origin query should find root "/"
        assert_eq!(path, "/");
        assert!(dist.to_f64() < 0.1);
    }

    #[test]
    fn test_neighbors() {
        let store = Store::new();
        store.put("/a", b"a").unwrap();
        store.put("/b", b"b").unwrap();
        store.put("/c", b"c").unwrap();

        let nbrs = store.neighbors("/a", 2).unwrap();
        assert!(!nbrs.is_empty());
        assert!(nbrs.len() <= 2);
        assert!(!nbrs.contains(&"/a".to_string()));
    }

    #[test]
    fn test_find_within() {
        let store = Store::new();
        store.put("/x", b"x").unwrap();
        store.put("/y", b"y").unwrap();

        let results = store.find_within("/x", g_math::fixed_point::Q64_64::from_f64(10.0)).unwrap();
        assert!(!results.is_empty());
    }

    #[test]
    fn test_error_not_found() {
        let store = Store::new();
        let err = store.get("/missing").unwrap_err();
        assert!(matches!(err, StoreError::NotFound(_)));
    }

    #[test]
    fn test_len_tracking() {
        let store = Store::new();
        assert_eq!(store.len(), 0);

        store.put("/one", b"1").unwrap();
        assert_eq!(store.len(), 1);

        store.put("/two", b"2").unwrap();
        assert_eq!(store.len(), 2);

        store.remove("/one").unwrap();
        assert_eq!(store.len(), 1);
    }

    #[test]
    fn test_inner_escape_hatch() {
        let store = Store::new();
        store.put("/test", b"data").unwrap();

        // Read access via inner()
        assert!(store.inner().exists("/test"));

        // Write access via inner() — all methods are now &self
        store.inner().store("/via_inner", b"inner", None).unwrap();
        assert!(store.exists("/via_inner"));
    }

    #[test]
    fn test_with_config() {
        let config = StoreConfig::new().capacity(500);
        let store = Store::with_config(config);
        assert!(store.is_empty());
    }

    #[test]
    fn test_tau_config() {
        let store = Store::with_config(StoreConfig::new().capacity(1000).tau(FixedPoint::from_f64(0.8)));
        store.put("/a", b"a").unwrap();
        store.put("/b", b"b").unwrap();
        store.put("/a/child", b"c").unwrap();
        assert_eq!(store.len(), 3);

        // NN should still work
        let (path, dist) = store.nearest(&fp(&[0.0, 0.0, 0.0, 0.0])).unwrap();
        assert_eq!(path, "/");
        assert!(dist.to_f64() < 0.1);
    }

    #[test]
    fn test_tau_deep_tree() {
        // A smaller tau buys depth, because a node sits at radius depth × tau
        // and the usable radius is fixed by the arithmetic, not by tau.
        //
        // This test previously built 40 levels at tau=0.8 — radius 32, well
        // past the point where the distance kernel saturates — and asserted
        // only that the key existed. It passed while every distance among
        // those nodes was meaningless. Placement past the limit is now
        // refused, so the honest assertions are: the limit scales with tau,
        // depth up to it works, and beyond it fails loudly.
        let store = Store::with_config(StoreConfig::new().tau(FixedPoint::from_f64(0.8)));
        let limit = store.max_depth();
        assert_eq!(limit, 26, "21 / 0.8 = 26 levels");
        assert!(
            limit > Store::new().max_depth(),
            "a smaller tau must allow more depth than the default"
        );

        let mut path = String::new();
        for i in 0..limit {
            path = format!("{}/n{}", path, i);
            store.put(&path, b"x").unwrap_or_else(|e| {
                panic!("level {i} is inside the limit of {limit} but was refused: {e:?}")
            });
        }
        assert!(store.exists(&path));

        // Past the limit: refused, not silently placed in the saturated band.
        let mut over = path.clone();
        let mut refused = false;
        for i in limit..(limit + 6) {
            over = format!("{}/n{}", over, i);
            if store.put(&over, b"x").is_err() {
                refused = true;
                break;
            }
        }
        assert!(refused, "placement past the depth limit must fail, not saturate");

        let (nn, _) = store.nearest(&fp(&[0.0, 0.0, 0.0, 0.0])).unwrap();
        assert!(store.exists(&nn));
    }

    #[test]
    fn test_query_adapter() {
        // Simple adapter that lists children of a path
        struct ChildrenAdapter;
        impl QueryAdapter for ChildrenAdapter {
            fn execute(&self, store: &Store, query: &str) -> Result<Vec<QueryResult>, StoreError> {
                let children = store.children(query)?;
                Ok(vec![QueryResult::Keys(children)])
            }
        }

        let store = Store::new();
        store.put("/a/b", b"1").unwrap();
        store.put("/a/c", b"2").unwrap();

        let results = store.query(&ChildrenAdapter, "/a").unwrap();
        assert_eq!(results.len(), 1);
        match &results[0] {
            QueryResult::Keys(keys) => {
                assert!(keys.contains(&"/a/b".to_string()));
                assert!(keys.contains(&"/a/c".to_string()));
            }
            _ => panic!("Expected Keys result"),
        }
    }

    #[test]
    fn test_query_adapter_object_safe() {
        // Verify QueryAdapter is object-safe (dyn QueryAdapter works)
        struct CountAdapter;
        impl QueryAdapter for CountAdapter {
            fn execute(&self, store: &Store, query: &str) -> Result<Vec<QueryResult>, StoreError> {
                let keys = store.list(query)?;
                Ok(vec![QueryResult::Count(keys.len())])
            }
        }

        let adapter: Box<dyn QueryAdapter> = Box::new(CountAdapter);
        let store = Store::new();
        store.put("/x", b"x").unwrap();
        store.put("/y", b"y").unwrap();

        let results = store.query(&*adapter, "/").unwrap();
        match &results[0] {
            QueryResult::Count(n) => assert_eq!(*n, 2),
            _ => panic!("Expected Count result"),
        }
    }

    #[test]
    fn test_nearest_semantic() {
        use g_math::fixed_point::Q64_64 as FixedPoint;

        let store = Store::new();
        store.put("/courses/trauma/emdr", b"EMDR").unwrap();
        store.put("/courses/trauma/ptss", b"PTSS").unwrap();
        store.put("/courses/cgt/basis", b"CGT").unwrap();

        // Encode helper: 2 dims (dim 0 = trauma, dim 1 = cgt)
        let coords = |d0: f64, d1: f64| -> Vec<u8> {
            let mut v = vec![0u8; 2 * 16];
            v[0..16].copy_from_slice(&FixedPoint::from_f64(d0).raw().to_le_bytes());
            v[16..32].copy_from_slice(&FixedPoint::from_f64(d1).raw().to_le_bytes());
            v
        };

        store.set_semantic("/courses/trauma/emdr", coords(0.9, 0.1)).unwrap();
        store.set_semantic("/courses/trauma/ptss", coords(0.8, 0.2)).unwrap();
        store.set_semantic("/courses/cgt/basis", coords(0.1, 0.9)).unwrap();

        // Query: student with strong trauma preference
        let query = coords(0.85, 0.15);
        let results = store.nearest_semantic(&query, 3, 0..2).unwrap();

        assert_eq!(results.len(), 3);
        // EMDR and PTSS should be closer than CGT
        let paths: Vec<&str> = results.iter().map(|(p, _)| p.as_str()).collect();
        assert!(paths[0].contains("trauma"), "Nearest should be a trauma course, got {}", paths[0]);
        assert!(paths[2].contains("cgt"), "Farthest should be CGT, got {}", paths[2]);
    }

    #[test]
    fn test_neighbors_semantic() {
        use g_math::fixed_point::Q64_64 as FixedPoint;

        let store = Store::new();
        store.put("/a", b"a").unwrap();
        store.put("/b", b"b").unwrap();
        store.put("/c", b"c").unwrap();

        let coords = |v: f64| -> Vec<u8> {
            let mut buf = vec![0u8; 16];
            buf[0..16].copy_from_slice(&FixedPoint::from_f64(v).raw().to_le_bytes());
            buf
        };

        store.set_semantic("/a", coords(0.1)).unwrap();
        store.set_semantic("/b", coords(0.2)).unwrap();
        store.set_semantic("/c", coords(0.9)).unwrap();

        // Neighbors of /a: /b should be closest, /c farthest
        let results = store.neighbors_semantic("/a", 2, 0..1).unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].0, "/b", "Nearest semantic neighbor of /a should be /b");
        assert_eq!(results[1].0, "/c", "Second neighbor of /a should be /c");

        // Self (/a) should not appear in results
        let paths: Vec<&str> = results.iter().map(|(p, _)| p.as_str()).collect();
        assert!(!paths.contains(&"/a"), "Self should be excluded from neighbors_semantic");
    }

    #[test]
    fn test_semantic_distance_utility() {
        use g_math::fixed_point::Q64_64 as FixedPoint;

        let coords = |d0: f64, d1: f64| -> Vec<u8> {
            let mut v = vec![0u8; 2 * 16];
            v[0..16].copy_from_slice(&FixedPoint::from_f64(d0).raw().to_le_bytes());
            v[16..32].copy_from_slice(&FixedPoint::from_f64(d1).raw().to_le_bytes());
            v
        };

        let a = coords(0.0, 0.0);
        let b = coords(0.3, 0.4);

        // Euclidean distance should be 0.5 (3-4-5 triangle)
        let dist = Store::semantic_distance(&a, &b, 0..2);
        assert!((dist.to_f64() - 0.5).abs() < 0.01,
            "Distance (0,0)→(0.3,0.4) should be 0.5, got {}", dist.to_f64());
    }
}
