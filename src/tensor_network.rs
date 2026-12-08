//! tensor_network.rs - Hyperbolic Tensor Network for Hierarchical Data
//!
//! This module implements the core data network over hyperbolic space:
//!
//! - Nodes embedded in the Poincaré disk with parent-child geometric relationships
//! - Exact storage of node data (metadata + raw value bytes)
//! - Spatial queries (nearest, k-nearest, range) delegated to `cell_index`

use std::collections::HashMap;
use std::collections::BinaryHeap;
use std::fmt::{self, Debug, Formatter};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use dashmap::DashMap;
use g_math::fixed_point::{Q64_64 as FixedPoint, FixedVector};
use super::hyperbolic_geometry::{PoincareDisk, HyperbolicPoint};
use super::hash_table::GeometricSignature;
use crate::constants;
use crate::cell_index::CellIndex;
use crate::metric_tree::{CachedNormPoint, HyperbolicMetric, MetricVpTree};
use crate::placement::{PlacementContext, PlacementProvider};
use crate::semantic_index::SemanticIndexCache;

/// Returns `true` when `point` has any non-zero coordinate past the 2D Sarkar
/// plane (`coords[2..] != 0`).
#[inline]
fn is_non_planar(point: &HyperbolicPoint) -> bool {
    point.coords().iter().skip(2).any(|c| c.raw() != 0)
}

/// Monotonic generator of per-network identities so external caches (like
/// [`crate::SemanticDisk`]) cannot alias across distinct `Store` instances that
/// happen to share the same `semantic_epoch`.
static NEXT_STORE_ID: AtomicU64 = AtomicU64::new(1);

/// Process-local wall-clock seconds, or `0` on `wasm32` where
/// `SystemTime::now()` is unavailable and would panic at runtime.
#[inline]
fn current_unix_secs() -> u64 {
    #[cfg(target_arch = "wasm32")]
    {
        0
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs()
    }
}

/// Exact metadata stored per node. Never lossy-compressed.
#[derive(Clone, Debug)]
pub struct NodeMetadata {
    /// Node key (path)
    pub key: String,
    /// Content type
    pub content_type: Option<String>,
    /// User-defined metadata
    pub metadata: HashMap<String, String>,
    /// When *this process* built the in-memory node, in seconds since the
    /// epoch.
    ///
    /// **Not a creation time.** Nodes are re-materialised on every load —
    /// replayed from a snapshot and a WAL — so this resets to "now" each time
    /// a store is opened, and it is deliberately not persisted by any
    /// consumer. It was called `created_at` until 0.8.0, which was a lie a
    /// downstream determinism audit caught: folding it into a content hash
    /// made two reads of one byte-identical file disagree.
    pub materialized_at: u64,
    /// When this process last mutated the node. Process-local, like
    /// [`Self::materialized_at`]; resets on reload.
    pub touched_at: u64,
}

impl NodeMetadata {
    /// Create new metadata with current timestamp.
    pub fn new(key: String, content_type: Option<String>) -> Self {
        let now = current_unix_secs();

        Self {
            key,
            content_type,
            metadata: HashMap::new(),
            materialized_at: now,
            touched_at: now,
        }
    }

    /// Record that this process mutated the node.
    pub fn touch(&mut self) {
        self.touched_at = current_unix_secs();
    }
}

/// Siblings per rainbow band: children beyond this cascade to the next
/// concentric ring. Derived from signature quantization capacity (see
/// `create_child_point`); 256 keeps a wide margin below the ~700-sibling
/// single-ring collision threshold.
pub const RAINBOW_BAND_CAPACITY: u32 = 256;
/// Each band steps outward by τ / RAINBOW_BAND_STEP_DIV.
const RAINBOW_BAND_STEP_DIV: i32 = 64;
/// Warn when fan-out reaches this many bands (spacing degradation).
const RAINBOW_BAND_WARN: u32 = 32;

/// Threshold at which a node materializes a hash index for O(1) child
/// dedup, removal, and replacement. Leaf and small-directory nodes keep
/// `child_index == None` (zero extra heap allocation).
const CHILD_INDEX_THRESHOLD: usize = 16;

/// A node in the hyperbolic tensor network.
///
/// Stores exact metadata and raw value bytes. Despite the historical name,
/// no compression is performed — the name is retained for API stability and
/// will be revisited before a 1.0 release.
#[derive(Clone, Debug)]
pub struct CompressedNode {
    /// Exact metadata (key, content_type, user metadata, timestamps)
    node_metadata: NodeMetadata,
    /// Raw value bytes (exact, no compression)
    value: Vec<u8>,
    /// Child node references by their geometric signatures
    children: Vec<GeometricSignature>,
    /// Lazy O(1) lookup index (`unique_id -> position in children`),
    /// materialized once `children.len() >= CHILD_INDEX_THRESHOLD`.
    child_index: Option<HashMap<String, usize>>,
    /// Semantic coordinates — raw Q64.64 bytes (16 bytes per dimension).
    /// Empty if no semantic dimensions are set.
    semantic_coords: Vec<u8>,
    /// Whether this node has a geometric embedding (false for data-only nodes).
    is_embedded: bool,
}

impl CompressedNode {
    /// Create a new node.
    pub fn new(metadata: NodeMetadata, value: Vec<u8>) -> Self {
        Self {
            node_metadata: metadata,
            value,
            children: Vec::new(),
            child_index: None,
            semantic_coords: Vec::new(),
            is_embedded: false,
        }
    }

    fn ensure_child_index(&mut self) {
        if self.child_index.is_none() && self.children.len() >= CHILD_INDEX_THRESHOLD {
            let mut map = HashMap::with_capacity(self.children.len() * 2);
            for (idx, sig) in self.children.iter().enumerate() {
                map.insert(sig.unique_id(), idx);
            }
            self.child_index = Some(map);
        }
    }

    /// Replace the entire child list (used when upgrading a data-only parent
    /// in place), keeping the lazy lookup index in sync.
    pub(crate) fn set_children(&mut self, children: Vec<GeometricSignature>) {
        self.children = children;
        self.child_index = None;
        self.ensure_child_index();
    }

    /// Whether this node has a geometric embedding in the Poincaré disk.
    pub fn is_embedded(&self) -> bool {
        self.is_embedded
    }

    /// Get the node metadata.
    pub fn metadata(&self) -> &NodeMetadata {
        &self.node_metadata
    }

    /// Get a mutable reference to the metadata.
    pub fn metadata_mut(&mut self) -> &mut NodeMetadata {
        &mut self.node_metadata
    }

    /// Get the raw value bytes.
    pub fn value(&self) -> &[u8] {
        &self.value
    }

    /// Update the value bytes.
    pub fn update_value(&mut self, value: Vec<u8>) {
        self.value = value;
        self.node_metadata.touch();
    }

    /// Add a child node reference (deduplicating by cached id in O(1) once
    /// the child list crosses [`CHILD_INDEX_THRESHOLD`]).
    pub fn add_child(&mut self, signature: GeometricSignature) {
        if let Some(index) = &mut self.child_index {
            if index.contains_key(signature.id()) {
                return;
            }
            let pos = self.children.len();
            index.insert(signature.unique_id(), pos);
            self.children.push(signature);
            return;
        }
        if !self.children.iter().any(|sig| sig.id() == signature.id()) {
            self.children.push(signature);
            self.ensure_child_index();
        }
    }

    /// Remove a child reference by unique id (used when the child is deleted).
    /// O(1) via `swap_remove` + index update on wide parents.
    pub fn remove_child(&mut self, unique_id: &str) {
        if let Some(index) = &mut self.child_index {
            if let Some(pos) = index.remove(unique_id) {
                self.children.swap_remove(pos);
                if pos < self.children.len() {
                    let moved_id = self.children[pos].unique_id();
                    index.insert(moved_id, pos);
                }
            }
            return;
        }
        if let Some(pos) = self.children.iter().position(|sig| sig.id() == unique_id) {
            self.children.swap_remove(pos);
        }
    }

    /// Replace an existing child reference (`old_uid`) with `new_sig`, or add
    /// `new_sig` if `old_uid` was not present. O(1) on wide parents.
    pub(crate) fn replace_child(&mut self, old_uid: &str, new_sig: GeometricSignature) {
        if old_uid == new_sig.id() {
            if let Some(index) = &self.child_index {
                if let Some(&pos) = index.get(old_uid) {
                    self.children[pos] = new_sig;
                    return;
                }
            } else if let Some(slot) = self.children.iter_mut().find(|sig| sig.id() == old_uid) {
                *slot = new_sig;
                return;
            }
            self.add_child(new_sig);
            return;
        }

        if let Some(index) = &mut self.child_index {
            let new_already_present = index.contains_key(new_sig.id());
            if let Some(old_pos) = index.remove(old_uid) {
                if new_already_present {
                    self.children.swap_remove(old_pos);
                    if old_pos < self.children.len() {
                        let moved_id = self.children[old_pos].unique_id();
                        index.insert(moved_id, old_pos);
                    }
                } else {
                    index.insert(new_sig.unique_id(), old_pos);
                    self.children[old_pos] = new_sig;
                }
            } else if !new_already_present {
                let pos = self.children.len();
                index.insert(new_sig.unique_id(), pos);
                self.children.push(new_sig);
            }
            return;
        }

        let new_already_present = self.children.iter().any(|sig| sig.id() == new_sig.id());
        if let Some(old_pos) = self.children.iter().position(|sig| sig.id() == old_uid) {
            if new_already_present {
                self.children.swap_remove(old_pos);
            } else {
                self.children[old_pos] = new_sig;
            }
        } else if !new_already_present {
            self.children.push(new_sig);
            self.ensure_child_index();
        }
    }

    /// Get the child node references.
    pub fn children(&self) -> &[GeometricSignature] {
        &self.children
    }

    /// Check if this node has any children.
    pub fn has_children(&self) -> bool {
        !self.children.is_empty()
    }

    /// Get the number of children.
    pub fn child_count(&self) -> usize {
        self.children.len()
    }

    /// Get the semantic coordinates (raw Q64.64 bytes, 16 bytes per dimension).
    pub fn semantic_coords(&self) -> &[u8] {
        &self.semantic_coords
    }

    /// Set the semantic coordinates (raw Q64.64 bytes).
    pub fn set_semantic_coords(&mut self, coords: Vec<u8>) {
        self.semantic_coords = coords;
    }
}

/// Hyperbolic Tensor Network for tree data representation.
///
/// Embeds hierarchical data into the Poincaré disk model using Sarkar's
/// cone-based construction. Each node occupies a point in hyperbolic space,
/// with children placed at hyperbolic distance τ from their parent using
/// Möbius reflections to preserve the tree structure as a Delaunay graph.
///
/// Internal maps use DashMap for lock-free concurrent reads, preparing
/// for multi-threaded access in later phases.
pub struct HyperbolicTensorNetwork {
    /// Unique per-instance identity (for external cache isolation).
    store_id: u64,
    /// The disk these points live in: dimension and the origin. Geometry
    /// only — it holds no nodes.
    poincare_disk: PoincareDisk,
    /// The spatial index. Every spatial read is answered here, exactly, by
    /// expanding rings until a proven lower bound rules out the rest.
    cell_index: CellIndex,
    /// Nodes mapped by their unique_id
    nodes: DashMap<String, CompressedNode>,
    /// Points in the Poincaré disk for each node (keyed by unique_id)
    point_map: DashMap<String, HyperbolicPoint>,
    /// Root node signature (Mutex: set once during root insert)
    root_signature: Mutex<Option<GeometricSignature>>,
    /// Sarkar embedding scale factor: parent-child hyperbolic distance
    tau: FixedPoint,
    /// Per-parent child count for Sarkar cone angular placement
    child_counts: DashMap<String, u32>,
    /// Largest degree for which PROOF.md's Delaunay hypothesis holds at this
    /// tau. Precomputed: deriving it costs an `exp` and an `atan`.
    max_degree: u32,
    /// Lazy per-slice VP-tree cache for semantic KNN, invalidated by a
    /// semantic-epoch counter (see `docs/SEMANTIC_INDEX.md`)
    semantic_index: SemanticIndexCache,
    /// Optional custom placement hook (G29); `None` = classic Sarkar placement.
    placement_provider: Option<Arc<dyn PlacementProvider>>,
    /// Number of currently embedded points with non-zero coordinates beyond the
    /// 2D Sarkar plane (`coords[2..] != 0`). When > 0, spatial queries route
    /// automatically to the full-dimensional hyperbolic VP-tree.
    non_planar_count: AtomicUsize,
    /// Monotone counter incremented on any spatial insert, move, or removal.
    spatial_epoch: AtomicU64,
    /// Lazy full-dimensional hyperbolic VP-tree used automatically whenever
    /// `non_planar_count > 0`.
    vp_index: RwLock<Option<(u64, Arc<MetricVpTree<CachedNormPoint>>)>>,
}

impl HyperbolicTensorNetwork {
    /// Create a new hyperbolic tensor network with the given Sarkar scale factor τ.
    pub fn new(dimension: usize, tau: FixedPoint) -> Self {
        Self::with_placement_provider(dimension, tau, None)
    }

    /// Create a new hyperbolic tensor network with an optional pluggable
    /// [`PlacementProvider`] (G29).
    pub fn with_placement_provider(
        dimension: usize,
        tau: FixedPoint,
        placement_provider: Option<Arc<dyn PlacementProvider>>,
    ) -> Self {
        Self {
            store_id: NEXT_STORE_ID.fetch_add(1, Ordering::Relaxed),
            poincare_disk: PoincareDisk::new(dimension),
            cell_index: CellIndex::default(),
            nodes: DashMap::new(),
            point_map: DashMap::new(),
            root_signature: Mutex::new(None),
            tau,
            child_counts: DashMap::new(),
            max_degree: constants::max_degree_for_tau(tau),
            semantic_index: SemanticIndexCache::new(),
            placement_provider,
            non_planar_count: AtomicUsize::new(0),
            spatial_epoch: AtomicU64::new(0),
            vp_index: RwLock::new(None),
        }
    }

    /// Returns `true` when at least one embedded node occupies `d > 2`
    /// non-planar coordinates and spatial queries are routed through the
    /// full-dimensional hyperbolic VP-tree rather than the planar `CellIndex`.
    pub fn uses_non_planar_index(&self) -> bool {
        self.non_planar_count.load(Ordering::Acquire) > 0
    }

    /// Unique per-instance identifier for external caches (such as `SemanticDisk`).
    pub(crate) fn store_id(&self) -> u64 {
        self.store_id
    }

    /// Add a node to the DashMap without computing geometric embedding.
    ///
    /// Creates a key-derived unique_id for path_map/id_to_path lookups.
    /// Semantic queries (nearest_semantic, neighbors_semantic, get/set)
    /// work normally. Spatial queries (nearest, neighbors) will not
    /// find this node until it is embedded.
    pub fn add_node_data_only(&self, metadata: NodeMetadata, value: Vec<u8>, level: u32) -> String {
        self.add_node_data_only_with_parent(metadata, value, None, level)
    }

    /// Add a data-only node and register its stub signature on `parent_uid` so
    /// tree topology (`children()`, `delete()` child-check, `embed_existing()`)
    /// remains consistent across embedded and data-only nodes alike.
    pub(crate) fn add_node_data_only_with_parent(
        &self,
        metadata: NodeMetadata,
        value: Vec<u8>,
        parent_uid: Option<&str>,
        _level: u32,
    ) -> String {
        use sha3::{Sha3_256, Digest as _};
        let mut hasher = Sha3_256::new();
        hasher.update(b"data_only:");
        hasher.update(metadata.key.as_bytes());
        let unique_id = hex::encode(&hasher.finalize()[..16]);

        let node = CompressedNode::new(metadata, value);
        self.nodes.insert(unique_id.clone(), node);
        if let Some(pid) = parent_uid {
            if let Some(mut parent_node) = self.nodes.get_mut(pid) {
                parent_node.add_child(GeometricSignature::stub(&unique_id));
            }
        }
        // Fresh data-only nodes carry no semantic coords; bump epoch without
        // invalidating cached semantic VP-trees (delta overlay stays covered).
        self.semantic_index.bump_noop();
        unique_id
    }

    /// Add a node to the tensor network.
    ///
    /// Computes a position in the Poincaré disk using Sarkar's cone construction:
    /// children are placed at hyperbolic distance τ from their parent, at
    /// golden-angle-spaced angles in the parent's reflected frame.
    pub fn add_node(&self,
                    metadata: NodeMetadata,
                    value: Vec<u8>,
                    parent_signature: Option<&GeometricSignature>,
                    level: u32) -> Option<GeometricSignature> {
        self.add_node_inner(metadata, value, parent_signature, level, None, Vec::new(), Vec::new(), None, None)
    }

    /// Add a node with an explicit child_index for deterministic Sarkar reconstruction.
    ///
    /// Used during snapshot replay: the stored child_index ensures the node gets
    /// the same geometric position regardless of replay order.
    pub fn add_node_positioned(&self,
                    metadata: NodeMetadata,
                    value: Vec<u8>,
                    parent_signature: Option<&GeometricSignature>,
                    level: u32,
                    child_index: u32) -> Option<GeometricSignature> {
        self.add_node_inner(metadata, value, parent_signature, level, Some(child_index), Vec::new(), Vec::new(), None, None)
    }

    /// Add a node at an explicit Poincaré-ball position (G29).
    pub fn add_node_with_position(
        &self,
        metadata: NodeMetadata,
        value: Vec<u8>,
        parent_signature: Option<&GeometricSignature>,
        level: u32,
        point: HyperbolicPoint,
    ) -> Option<GeometricSignature> {
        self.add_node_inner(
            metadata,
            value,
            parent_signature,
            level,
            None,
            Vec::new(),
            Vec::new(),
            None,
            Some(point),
        )
    }

    /// Upgrade a data-only node to a full embedded node, preserving its
    /// existing `children` and `semantic_coords` atomically and replacing
    /// `old_uid` in the parent's child list.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_node_upgraded(
        &self,
        metadata: NodeMetadata,
        value: Vec<u8>,
        parent_signature: Option<&GeometricSignature>,
        level: u32,
        existing_children: Vec<GeometricSignature>,
        semantic_coords: Vec<u8>,
        old_uid: &str,
    ) -> Option<GeometricSignature> {
        self.add_node_inner(
            metadata,
            value,
            parent_signature,
            level,
            None,
            existing_children,
            semantic_coords,
            Some(old_uid),
            None,
        )
    }

    /// Reposition an existing node (embedded or data-only) to an explicit
    /// Poincaré-ball point, preserving its children, value, metadata,
    /// `child_counts`, and semantic coordinates (G29).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_node_repositioned(
        &self,
        metadata: NodeMetadata,
        value: Vec<u8>,
        parent_signature: Option<&GeometricSignature>,
        level: u32,
        existing_children: Vec<GeometricSignature>,
        semantic_coords: Vec<u8>,
        old_uid: &str,
        point: HyperbolicPoint,
    ) -> Option<GeometricSignature> {
        self.add_node_inner(
            metadata,
            value,
            parent_signature,
            level,
            None,
            existing_children,
            semantic_coords,
            Some(old_uid),
            Some(point),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn add_node_inner(&self,
                    metadata: NodeMetadata,
                    value: Vec<u8>,
                    parent_signature: Option<&GeometricSignature>,
                    level: u32,
                    child_index_hint: Option<u32>,
                    existing_children: Vec<GeometricSignature>,
                    semantic_coords: Vec<u8>,
                    replacing_uid: Option<&str>,
                    explicit_point: Option<HyperbolicPoint>) -> Option<GeometricSignature> {
        // Q64.64 precision supports depth ≈ 44/τ before sibling separation
        // degrades near the disk boundary. Warn as inserts approach the
        // budget rather than silently losing angular precision.
        if self.tau > FixedPoint::from_int(0) {
            let depth_budget =
                crate::constants::floor_to_u32_saturating(FixedPoint::from_int(44) / self.tau);
            if level.saturating_mul(10) >= depth_budget.saturating_mul(9) {
                log::warn!(
                    "insert '{}' at depth {} approaches the Q64.64 precision budget (~{} levels at tau={}); sibling positions may lose separation",
                    metadata.key, level, depth_budget, self.tau.to_f64()
                );
            }
        }
        // Resolve the child index and geometric point WITHOUT yet advancing
        // the parent's sibling counter — the counter is committed only after
        // the insert is known to succeed (below), so a refused collision or
        // any other early return can never leave a gap in the index sequence
        // (which would make placement depend on transient failed inserts).
        //
        // The requested slot may already be occupied by a DIFFERENT key, and
        // that is not always a precision failure. Not every insert path feeds
        // the sibling counter: data-only nodes (`add_node_data_only`) and
        // ancestors auto-created during replay take positions without
        // reserving an index, so a counter-assigned index and an index
        // recorded in `_child_index` can name the same point. Whichever node
        // is replayed second then lands on an occupied slot.
        //
        // Refusing outright made the file unopenable — the failure surfaced as
        // `Failed to add node to tensor network` on reopen, after a
        // `put_data_only` + `compact()`, with no way to recover the data. So
        // probe forward for the next free slot instead. A file whose slots do
        // not collide is unaffected: the first probe succeeds, placement is
        // unchanged, and on-disk geometry stays bit-identical.
        // Optional custom placement (explicit caller point OR configured
        // `PlacementProvider` hook). When `None`, fall through to classic
        // planar Sarkar placement with zero trait-dispatch overhead.
        let custom_point: Option<HyperbolicPoint> = match explicit_point {
            Some(pt) => Some(pt),
            None => self.placement_provider.as_ref().and_then(|provider| {
                let parent_pos = parent_signature
                    .and_then(|ps| self.point_map.get(ps.id()).map(|r| r.value().clone()));
                let child_idx = child_index_hint.unwrap_or_else(|| {
                    parent_signature
                        .and_then(|ps| self.child_counts.get(ps.id()).map(|r| *r.value()))
                        .unwrap_or(0)
                });
                let ctx = PlacementContext {
                    key: &metadata.key,
                    level,
                    parent_position: parent_pos.as_ref(),
                    child_index: child_idx,
                    dimension: self.poincare_disk.dimension(),
                    tau: self.tau,
                };
                provider.place(&ctx)
            }),
        };

        let dim = self.poincare_disk.dimension();
        let mut resolved = None;

        if let Some(point) = custom_point {
            if point.dimension() != dim {
                log::error!(
                    "custom placement for '{}' has dimension {}, expected {}",
                    metadata.key,
                    point.dimension(),
                    dim
                );
                return None;
            }
            if crate::constants::min_safe_disk_gap()
                > FixedPoint::from_int(1) - point.coords().length_squared()
            {
                log::error!(
                    "refusing custom placement for '{}': hyperbolic radius exceeds max_safe_radius",
                    metadata.key
                );
                return None;
            }
            let child_index = child_index_hint.unwrap_or_else(|| {
                parent_signature
                    .and_then(|ps| self.child_counts.get(ps.id()).map(|r| *r.value()))
                    .unwrap_or(0)
            });
            let mut signature = GeometricSignature::embedded(&point, dim, level);
            let mut unique_id = signature.unique_id();
            let taken_by_other = self
                .nodes
                .get(&unique_id)
                .map(|existing| existing.metadata().key != metadata.key)
                .unwrap_or(false);
            if taken_by_other {
                signature =
                    GeometricSignature::embedded_disambiguated(&point, dim, level, &metadata.key);
                unique_id = signature.unique_id();
            }
            resolved = Some((point, child_index, signature, unique_id));
        } else {
            const MAX_PROBE: u32 = 1024;
            let mut probe = child_index_hint;

            for _ in 0..MAX_PROBE {
                let (point, child_index) = match parent_signature {
                    Some(parent_sig) => self.compute_child_placement(parent_sig, probe),
                    None => (self.poincare_disk.origin(), 0),
                };

                // Refuse placement past the radius where the distance kernel
                // stops being faithful. Beyond it queries do not get slower, they
                // get wrong — every node saturates to the same distance and
                // ranking becomes arbitrary — so this is an error, not a warning.
                // One subtraction and a compare; see `constants::max_safe_radius`.
                if crate::constants::min_safe_disk_gap()
                    > FixedPoint::from_int(1) - point.coords().length_squared()
                {
                    log::error!(
                        "refusing to place '{}' at level {}: hyperbolic radius exceeds {} \
                         (max_safe_radius), where the Q64.64 distance kernel saturates. \
                         Depth limit is floor(max_safe_radius / tau) = {} at tau = {}.",
                        metadata.key,
                        level,
                        crate::constants::max_safe_radius().to_f64(),
                        crate::constants::floor_to_u32_saturating(crate::constants::max_safe_radius() / self.tau),
                        self.tau.to_f64(),
                    );
                    return None;
                }

                let signature = GeometricSignature::embedded(&point, dim, level);
                let unique_id = signature.unique_id();

                // Re-inserting the same key is an update, not a collision.
                let taken_by_other = self
                    .nodes
                    .get(&unique_id)
                    .map(|existing| existing.metadata().key != metadata.key)
                    .unwrap_or(false);

                if !taken_by_other {
                    resolved = Some((point, child_index, signature, unique_id));
                    break;
                }

                // The root has exactly one slot (the origin); there is nothing to
                // probe, and a genuine clash there is a real error.
                if parent_signature.is_none() {
                    break;
                }
                probe = Some(child_index.saturating_add(1));
            }
        }

        let Some((point, child_index, signature, unique_id)) = resolved else {
            log::error!(
                "could not place '{}': no free sibling slot — \
                 precision budget exceeded (depth/fan-out); insert refused",
                metadata.key
            );
            return None;
        };

        // Commit the sibling-counter advance now that the insert will succeed.
        // Callers hold the parent stripe lock, so peek-then-commit is atomic
        // with respect to other inserts under the same parent.
        if let Some(parent_sig) = parent_signature {
            // Commit against the slot actually taken, not the one requested —
            // they differ when the probe above had to step past an occupied
            // position. `commit_child_index` takes the max, so for a
            // first-probe hit this is identical to the previous behaviour.
            self.commit_child_index(parent_sig.id(), Some(child_index), child_index);
        }

        let mut node = CompressedNode::new(metadata, value);
        node.is_embedded = true;
        node.metadata_mut().metadata.insert(
            "_child_index".to_string(),
            child_index.to_string(),
        );
        if !existing_children.is_empty() {
            node.set_children(existing_children);
        }
        let key_for_index = node.metadata().key.clone();
        let coords_for_index = if !semantic_coords.is_empty() {
            let cloned = semantic_coords.clone();
            node.set_semantic_coords(semantic_coords);
            Some(cloned)
        } else {
            None
        };
        self.nodes.insert(unique_id.clone(), node);
        if let Some(coords) = coords_for_index {
            self.semantic_index.record_upsert(key_for_index, coords);
        } else {
            self.semantic_index.bump_noop();
        }

        let old_pt = self.point_map.insert(unique_id.clone(), point.clone());
        let was_np = old_pt.as_ref().is_some_and(is_non_planar);
        let now_np = is_non_planar(&point);
        match (was_np, now_np) {
            (false, true) => {
                self.non_planar_count.fetch_add(1, Ordering::AcqRel);
            }
            (true, false) => {
                self.non_planar_count.fetch_sub(1, Ordering::AcqRel);
            }
            _ => {}
        }

        self.cell_index.insert(&unique_id, &point);
        self.spatial_epoch.fetch_add(1, Ordering::Release);

        // Preserve sibling counter if repositioning an existing parent node.
        if let Some(old_uid) = replacing_uid {
            if old_uid != unique_id {
                if let Some(cnt) = self.child_counts.get(old_uid).map(|r| *r.value()) {
                    self.child_counts.insert(unique_id.clone(), cnt);
                }
            }
        }

        if parent_signature.is_none() {
            let mut root = self.root_signature.lock().unwrap_or_else(|e| e.into_inner());
            if root.is_none() || replacing_uid.is_some() {
                *root = Some(signature.clone());
            }
        }

        if let Some(parent_sig) = parent_signature {
            if let Some(mut parent_node) = self.nodes.get_mut(parent_sig.id()) {
                if let Some(old_uid) = replacing_uid {
                    parent_node.replace_child(old_uid, signature.clone());
                } else {
                    parent_node.add_child(signature.clone());
                }
            }
        }

        Some(signature)
    }

    /// Place a child node using Sarkar's cone construction.
    ///
    /// 1. Look up parent's position in the Poincaré disk
    /// 2. Compute child angle: child_count × golden_angle (irrational spacing)
    /// 3. Create child at origin frame: (r·cos θ, r·sin θ, 0, …) where r = tanh(τ/2)
    /// 4. Möbius-reflect from origin to parent's position
    ///
    /// This produces embeddings where the tree IS its own Delaunay triangulation
    /// (Sarkar 2011), with (1+ε) distance distortion for any tree.
    /// Resolve the child index and Poincaré-disk point for a new child of
    /// `parent_signature`, **without** mutating the parent's sibling counter.
    ///
    /// The returned index is what the child *would* receive; the caller
    /// commits the counter advance via [`Self::commit_child_index`] once the
    /// insert is certain to succeed. Splitting peek from commit keeps the
    /// sibling-index sequence gap-free across refused/failed inserts, which
    /// is what makes placement independent of transient failures.
    fn compute_child_placement(&self, parent_signature: &GeometricSignature, child_index_hint: Option<u32>) -> (HyperbolicPoint, u32) {
        let parent_id = parent_signature.id();
        let dimension = self.poincare_disk.dimension();

        // Get parent position (root is at origin)
        let parent_point = self.point_map.get(parent_id)
            .map(|r| r.value().clone())
            .unwrap_or_else(|| HyperbolicPoint::origin(dimension));

        // Peek the child index: explicit hint (snapshot replay) or the current
        // auto-increment counter. No mutation here.
        let child_index = child_index_hint
            .unwrap_or_else(|| self.child_counts.get(parent_id).map(|r| *r.value()).unwrap_or(0));

        // Rainbow bands: siblings fill concentric rings instead of exhausting
        // one circle. Band 0 sits at the classic Sarkar distance τ —
        // bit-identical to the historical placement, so existing trees keep
        // their exact geometry. Each full band cascades outward by τ/64:
        // angular quantization capacity is renewed per ring, so fan-out is
        // collision-free by construction rather than guarded by warnings.
        // The angle sequence runs continuously across bands (a discretized
        // Vogel/phyllotaxis spiral).
        //
        // Capacity math: signatures quantize positions to 1e-3 cells; at
        // ring radius tanh(τ/2) the golden-angle minimum chord falls below a
        // cell around ~700 siblings (earlier for deep parents, which Möbius
        // reflection compresses). 256 leaves a wide margin; the τ/64 radial
        // step keeps adjacent bands ~6 cells apart.
        let band = child_index / RAINBOW_BAND_CAPACITY;
        if band >= RAINBOW_BAND_WARN {
            log::warn!(
                "parent of child '{}' reached rainbow band {} ({}+ siblings): placement \
                 remains collision-free but subtree spacing is degrading — consider restructuring",
                child_index, band, child_index
            );
        }
        let effective_tau = self.tau
            + self.tau * FixedPoint::from_int(band as i32)
                / FixedPoint::from_int(RAINBOW_BAND_STEP_DIV);
        let half_tau = effective_tau / FixedPoint::from_int(2);
        let r = half_tau.tanh();

        // Child angle: golden angle spacing ensures no clustering regardless of child count
        let angle = FixedPoint::from_int(child_index as i32) * constants::golden_angle();

        // Build child position in the origin frame
        let mut child_at_origin = FixedVector::new(dimension);
        if dimension >= 2 {
            let (sin_a, cos_a) = angle.sincos();
            child_at_origin[0] = r * cos_a;
            child_at_origin[1] = r * sin_a;
            // Higher dimensions stay at zero — children lie in a 2D geodesic submanifold
        } else {
            // 1D: alternate left/right
            child_at_origin[0] = if child_index.is_multiple_of(2) { r } else { -r };
        }
        let child_point = HyperbolicPoint::new(child_at_origin);

        // Möbius-reflect from origin to parent's position
        (child_point.reflect_from_origin(&parent_point), child_index)
    }

    /// Advance the parent's sibling counter after a successful insert.
    ///
    /// For an auto-increment insert this bumps the counter past `child_index`;
    /// for a hinted (snapshot-replay) insert it tracks the running maximum so
    /// later auto-increment inserts never collide with a replayed index.
    fn commit_child_index(&self, parent_id: &str, child_index_hint: Option<u32>, child_index: u32) {
        let (prev, next) = match child_index_hint {
            Some(hint) => {
                let current = self.child_counts.get(parent_id).map(|r| *r.value()).unwrap_or(0);
                (current, current.max(hint + 1))
            }
            None => (child_index, child_index + 1),
        };
        self.child_counts.insert(parent_id.to_string(), next);

        // `CONTRACT.scn.md` declares `tau >= -log(tan(pi / (2 * d_max)))` and
        // nothing used to check it. Since 0.6.0 a violation costs spacing
        // quality — crowded siblings, more nodes per cell, longer scans — and
        // never correctness, so this is a warning rather than an error. Fired
        // once per parent, on the crossing, so a wide tree does not spam.
        if prev <= self.max_degree && next > self.max_degree {
            log::warn!(
                "node '{}' now has {} children, past the {} that tau = {} supports \
                 (PROOF.md requires tau >= -log(tan(pi / (2 * d_max)))). Placement and \
                 query results stay correct; siblings crowd, so cells hold more nodes \
                 and scans lengthen. Raise tau via StoreConfig::tau() for wide trees.",
                parent_id,
                next,
                self.max_degree,
                self.tau.to_f64(),
            );
        }
    }

    /// The largest node degree for which `PROOF.md`'s Delaunay hypothesis holds
    /// at this network's tau. Exceeding it is a spacing-quality matter, not a
    /// correctness one — see `docs/GEOMETRY_TRACK.md`.
    pub fn max_degree(&self) -> u32 {
        self.max_degree
    }

    /// Get a node by its signature (returns cloned value).
    pub fn get_node_by_signature(&self, signature: &GeometricSignature) -> Option<CompressedNode> {
        self.nodes.get(signature.id()).map(|r| r.value().clone())
    }

    /// Clone only the value bytes of a node by its unique_id (avoids cloning
    /// metadata, children, and semantic vectors on `Store::get`).
    pub fn get_node_value(&self, unique_id: &str) -> Option<Vec<u8>> {
        self.nodes.get(unique_id).map(|r| r.value().value().to_vec())
    }

    /// Clone only the caller metadata map and content_type of a node.
    pub(crate) fn get_node_metadata_map(
        &self,
        unique_id: &str,
    ) -> Option<(HashMap<String, String>, Option<String>)> {
        self.nodes.get(unique_id).map(|r| {
            let m = r.value().metadata();
            (m.metadata.clone(), m.content_type.clone())
        })
    }

    /// Read node-info fields without cloning payloads or metadata maps.
    pub(crate) fn get_node_info_parts(
        &self,
        unique_id: &str,
    ) -> Option<(String, usize, Option<String>, u64, u64)> {
        self.nodes.get(unique_id).map(|r| {
            let n = r.value();
            let m = n.metadata();
            (
                m.key.clone(),
                n.value().len(),
                m.content_type.clone(),
                m.materialized_at,
                m.touched_at,
            )
        })
    }

    /// Update the value of a node by its unique_id.
    pub fn update_node_value(&self, unique_id: &str, value: Vec<u8>) -> bool {
        if let Some(mut node) = self.nodes.get_mut(unique_id) {
            node.update_value(value);
            true
        } else {
            false
        }
    }

    /// Set a metadata key-value pair on a node by its unique_id.
    pub fn set_node_metadata_entry(&self, unique_id: &str, key: &str, val: &str) -> bool {
        if let Some(mut node) = self.nodes.get_mut(unique_id) {
            node.metadata_mut().metadata.insert(key.to_string(), val.to_string());
            // `touched_at` claims to record the last mutation, so every
            // mutation has to advance it. Only value updates did.
            node.metadata_mut().touch();
            true
        } else {
            false
        }
    }

    /// Set semantic coordinates on a node by its unique_id.
    pub fn set_node_semantic(&self, unique_id: &str, coords: Vec<u8>) -> bool {
        if let Some(mut node) = self.nodes.get_mut(unique_id) {
            let key = node.metadata().key.clone();
            let coords_for_index = coords.clone();
            node.set_semantic_coords(coords);
            node.metadata_mut().touch();
            drop(node); // release the shard before recording the delta
            // Mutation first, then delta record + epoch bump: a concurrent
            // builder that pre-read the old epoch overlays this update cleanly.
            self.semantic_index.record_upsert(key, coords_for_index);
            true
        } else {
            false
        }
    }

    /// Get semantic coordinates for a node by its unique_id.
    pub fn get_node_semantic(&self, unique_id: &str) -> Option<Vec<u8>> {
        self.nodes.get(unique_id).map(|node| node.semantic_coords().to_vec())
    }

    /// Get the root node (cloned).
    pub fn root_node(&self) -> Option<CompressedNode> {
        let root = self.root_signature.lock().unwrap_or_else(|e| e.into_inner());
        root.as_ref().and_then(|sig| {
            self.get_node_by_signature(sig)
        })
    }

    /// Get the root node signature (cloned).
    pub fn root_signature(&self) -> Option<GeometricSignature> {
        self.root_signature.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Get the children of a node by its signature (cloned).
    pub fn children_of(&self, signature: &GeometricSignature) -> Vec<CompressedNode> {
        let child_sigs: Vec<GeometricSignature> = match self.nodes.get(signature.id()) {
            Some(r) => r.value().children().to_vec(),
            None => return Vec::new(),
        };

        let mut children = Vec::with_capacity(child_sigs.len());
        for child_sig in &child_sigs {
            if let Some(child) = self.nodes.get(child_sig.id()) {
                children.push(child.value().clone());
            }
        }

        children
    }

    /// Get the keys of all direct children of a node without cloning payloads,
    /// metadata maps, or semantic vectors.
    pub(crate) fn child_keys_of(&self, signature: &GeometricSignature) -> Vec<String> {
        let child_sigs: Vec<GeometricSignature> = match self.nodes.get(signature.id()) {
            Some(r) => r.value().children().to_vec(),
            None => return Vec::new(),
        };

        let mut keys = Vec::with_capacity(child_sigs.len());
        for child_sig in &child_sigs {
            if let Some(child) = self.nodes.get(child_sig.id()) {
                keys.push(child.value().metadata().key.clone());
            }
        }
        keys
    }

    /// Get the hyperbolic point for a node (cloned).
    pub fn get_point(&self, unique_id: &str) -> Option<HyperbolicPoint> {
        self.point_map.get(unique_id).map(|r| r.value().clone())
    }

    /// Monotone counter of semantic-relevant mutations (coordinate writes,
    /// inserts, deletes). External caches — like the semantic disk's
    /// derived-position index — use it exactly as the internal per-slice
    /// cache does: tag on build, rebuild when it has advanced.
    pub fn semantic_epoch(&self) -> u64 {
        self.semantic_index.epoch()
    }

    /// The Sarkar scale factor: the hyperbolic distance from any node to each
    /// of its children.
    pub fn tau(&self) -> FixedPoint {
        self.tau
    }

    /// The spatial index, for tests that compare it against brute force.
    pub fn cell_index(&self) -> &CellIndex {
        &self.cell_index
    }

    /// Get the number of nodes in the network.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Remove a node-map entry that has NO geometric registration — the
    /// data-only entry retired by `embed_existing` after its embedded
    /// replacement went live under a new signature-derived id. Not for
    /// embedded nodes: those need [`Self::unregister_node_with_parent`].
    pub fn remove_detached_node(&self, unique_id: &str) {
        self.nodes.remove(unique_id);
        self.child_counts.remove(unique_id);
        self.cell_index.remove(unique_id);
        if let Some((_, old_pt)) = self.point_map.remove(unique_id) {
            if is_non_planar(&old_pt) {
                self.non_planar_count.fetch_sub(1, Ordering::AcqRel);
            }
            self.spatial_epoch.fetch_add(1, Ordering::Release);
        }
        // The replacement embedded node for the same key is already live with
        // identical semantic coordinates, so logical semantic state is unchanged.
        self.semantic_index.bump_noop();
    }

    /// Unregister a node from the spatial index (for deletion).
    ///
    /// Prefer [`Self::unregister_node_with_parent`]: the parent is not derivable
    /// here, so the parent's child list keeps a dangling entry.
    pub fn unregister_node(&self, unique_id: &str) {
        self.unregister_node_with_parent(unique_id, None)
    }

    /// Unregister a node, removing it from the node map and from its parent's
    /// child list. The caller supplies `parent_uid`; it is resolved from the
    /// path map, which is authoritative for parentage.
    pub fn unregister_node_with_parent(&self, unique_id: &str, parent_uid: Option<&str>) {
        self.child_counts.remove(unique_id);

        self.cell_index.remove(unique_id);
        if let Some((_, old_pt)) = self.point_map.remove(unique_id) {
            if is_non_planar(&old_pt) {
                self.non_planar_count.fetch_sub(1, Ordering::AcqRel);
            }
            self.spatial_epoch.fetch_add(1, Ordering::Release);
        }

        // Remove the node itself — a ghost entry would keep serving stale
        // semantic coordinates to nearest_semantic and permanently fail
        // validate()'s nodes↔point_map invariant.
        let removed_key = self
            .nodes
            .remove(unique_id)
            .map(|(_, node)| node.metadata().key.clone());
        // Deletion changes the semantic candidate set: record tombstone in delta overlay.
        if let Some(key) = removed_key {
            self.semantic_index.record_remove(key);
        } else {
            self.semantic_index.bump_noop();
        }

        // Drop the deleted node from its parent's child list.
        if let Some(pid) = parent_uid {
            if let Some(mut parent_node) = self.nodes.get_mut(pid) {
                parent_node.remove_child(unique_id);
            }
        }

        // If the root itself was deleted, clear the root signature.
        let mut root = self.root_signature.lock().unwrap_or_else(|e| e.into_inner());
        if root.as_ref().map(|s| s.id()) == Some(unique_id) {
            *root = None;
        }
    }

    /// Monotone counter incremented on any spatial insert, move, or removal.
    pub fn spatial_epoch(&self) -> u64 {
        self.spatial_epoch.load(Ordering::Acquire)
    }

    /// Retrieve or lazily build the full-dimensional hyperbolic VP-tree used
    /// when non-planar (`d > 2`) embeddings are present (G29).
    fn get_or_build_vp_index(&self) -> Arc<MetricVpTree<CachedNormPoint>> {
        let cur_epoch = self.spatial_epoch.load(Ordering::Acquire);
        {
            let guard = self.vp_index.read().unwrap_or_else(|e| e.into_inner());
            if let Some((ep, tree)) = guard.as_ref() {
                if *ep == cur_epoch {
                    return Arc::clone(tree);
                }
            }
        }

        let build_epoch = self.spatial_epoch.load(Ordering::Acquire);
        let mut entries: Vec<(String, CachedNormPoint)> = self
            .point_map
            .iter()
            .map(|r| (r.key().clone(), CachedNormPoint::new(r.value().clone())))
            .collect();
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        let tree = Arc::new(MetricVpTree::build(entries, &HyperbolicMetric));

        let mut guard = self.vp_index.write().unwrap_or_else(|e| e.into_inner());
        let latest = self.spatial_epoch.load(Ordering::Acquire);
        if latest == build_epoch {
            *guard = Some((build_epoch, Arc::clone(&tree)));
        }
        tree
    }

    /// Conservative squared-Möbius-ratio upper bound corresponding to an exact
    /// hyperbolic radius `radius`, for sound triangle-inequality range pruning.
    fn hyperbolic_radius_score_ub(radius: FixedPoint) -> Option<FixedPoint> {
        if radius < FixedPoint::from_int(0) {
            return Some(FixedPoint::from_int(0));
        }
        if radius >= constants::max_safe_radius() {
            return None; // disable pruning near boundary saturation
        }
        let half = FixedPoint::from_raw(1i128 << 63);
        let slack = FixedPoint::from_raw(1i128 << 40); // ~1e-7 rounding margin
        let r_ub = (radius * half).tanh() + slack;
        let one = FixedPoint::from_int(1);
        if r_ub >= one {
            None
        } else {
            Some(r_ub * r_ub)
        }
    }

    /// Find all descendants of a node using the spatial index.
    ///
    /// Uses the parent's stored point + a τ-based radius to find all nodes
    /// within the Sarkar cone. Radius = 3·τ covers ~3 levels of descendants.
    pub fn find_descendants_spatial(&self, signature: &GeometricSignature) -> Vec<(String, FixedPoint)> {
        let unique_id = signature.id();
        let point = match self.point_map.get(unique_id) {
            Some(r) => r.value().clone(),
            None => return Vec::new(),
        };

        // Subtree radius: 3·τ — covers descendants within 3 levels of the Sarkar cone
        let subtree_radius = FixedPoint::from_int(3) * self.tau;

        self.nodes_in_radius(&point, subtree_radius)
            .into_iter()
            .filter(|(uid, _)| uid != unique_id)
            .collect()
    }

    /// The nearest stored node to an arbitrary point, exactly.
    ///
    /// Routes to the planar [`CellIndex`] for standard Sarkar trees and
    /// automatically switches to a full-dimensional hyperbolic [`MetricVpTree`]
    /// whenever any non-planar (`d > 2`) node is present (G29).
    pub fn nearest_neighbor_point(&self, query_poincare: &HyperbolicPoint) -> Option<(String, FixedPoint)> {
        self.nearest_neighbor_point_k(query_poincare, 1).into_iter().next()
    }

    /// The k nearest stored nodes to an arbitrary point, ascending by
    /// `(distance, unique_id)`.
    pub fn nearest_neighbor_point_k(&self, query_poincare: &HyperbolicPoint, k: usize) -> Vec<(String, FixedPoint)> {
        if self.uses_non_planar_index() {
            let tree = self.get_or_build_vp_index();
            let q = CachedNormPoint::new(query_poincare.clone());
            tree.knn(&q, k, &HyperbolicMetric)
        } else {
            self.cell_index.knn(query_poincare, k)
        }
    }

    /// Every stored node within `radius` of `centre`, ascending by
    /// `(distance, unique_id)`. Same expansion as `nearest_neighbor_point_k`
    /// with a fixed threshold instead of a moving k-th distance.
    pub fn nodes_in_radius(&self, centre: &HyperbolicPoint, radius: FixedPoint) -> Vec<(String, FixedPoint)> {
        if self.uses_non_planar_index() {
            let tree = self.get_or_build_vp_index();
            let q = CachedNormPoint::new(centre.clone());
            let ub = Self::hyperbolic_radius_score_ub(radius);
            tree.within_radius(&q, radius, ub, &HyperbolicMetric)
        } else {
            self.cell_index.within_radius(centre, radius)
        }
    }


    // -----------------------------------------------------------------------
    // Semantic dimensional distance queries
    // -----------------------------------------------------------------------

    /// Compute Euclidean distance between two semantic coordinate vectors
    /// across a dimensional slice (specified dimension range).
    ///
    /// Each dimension is 16 bytes (i128 LE, Q64.64 fixed-point).
    /// Dimensions outside the vectors are treated as zero.
    ///
    /// Uses gMath's fused kernel: differences, squares, and the accumulator
    /// all live at the compute tier, so the sum cannot wrap the way a
    /// storage-tier Q64.64 accumulator would for large coordinates or many
    /// dimensions.
    pub fn semantic_distance(
        coords_a: &[u8],
        coords_b: &[u8],
        dim_range: &Range<usize>,
    ) -> FixedPoint {
        let a = Self::decode_semantic_slice(coords_a, dim_range);
        let b = Self::decode_semantic_slice(coords_b, dim_range);
        g_math::fixed_point::imperative::fused::euclidean_distance(&a, &b)
    }

    /// Decode a single semantic dimension without allocating a `Vec`.
    /// Dimensions past the end of `coords` decode as zero.
    #[inline]
    pub fn decode_semantic_dim(coords: &[u8], dim: usize) -> FixedPoint {
        let start = dim.saturating_mul(16);
        let end = start.saturating_add(16);
        if coords.len() >= end {
            FixedPoint::from_raw(i128::from_le_bytes(
                coords[start..end].try_into().unwrap(),
            ))
        } else {
            FixedPoint::from_int(0)
        }
    }

    /// Decode a dimension slice into an existing buffer, avoiding per-node heap
    /// allocations on scan paths.
    #[inline]
    fn decode_semantic_slice_into(coords: &[u8], dim_range: &Range<usize>, out: &mut Vec<FixedPoint>) {
        out.clear();
        for dim in dim_range.clone() {
            out.push(Self::decode_semantic_dim(coords, dim));
        }
    }

    /// Decode a dimension slice of a raw Q64.64 coordinate vector.
    ///
    /// Dimensions beyond the end of `coords` decode as zero — short vectors
    /// are zero-extended, matching [`Self::semantic_distance`] semantics.
    pub fn decode_semantic_slice(coords: &[u8], dim_range: &Range<usize>) -> Vec<FixedPoint> {
        let mut out = Vec::with_capacity(dim_range.end.saturating_sub(dim_range.start));
        Self::decode_semantic_slice_into(coords, dim_range, &mut out);
        out
    }

    /// Find the k nearest nodes by Euclidean distance in semantic dimension space.
    ///
    /// `query_coords`: raw Q64.64 byte vector representing the query point.
    /// `k`: number of nearest neighbors to return.
    /// `dim_range`: which semantic dimensions to compare (the "dimensional slice").
    ///
    /// Returns `Vec<(key, distance)>` sorted ascending by `(distance, key)` —
    /// ties break deterministically by the user-visible node key, both for
    /// ordering and for which ties survive the k-boundary.
    ///
    /// Routing (`docs/SEMANTIC_INDEX.md`): stores below
    /// [`constants::SEMANTIC_INDEX_MIN_NODES`] use the brute-force scan;
    /// larger stores query a lazily built per-`dim_range` VP-tree, rebuilt
    /// when the semantic epoch has advanced (any coord write, insert, or
    /// delete). Warm-index queries are O(log n) expected on low-dimensional
    /// slices; the first query for a slice after a mutation pays the
    /// O(n log n) build. Results are identical to the scan path.
    pub fn nearest_semantic(
        &self,
        query_coords: &[u8],
        k: usize,
        dim_range: &Range<usize>,
    ) -> Vec<(String, FixedPoint)> {
        if k == 0 {
            return Vec::new();
        }

        if self.nodes.len() < constants::SEMANTIC_INDEX_MIN_NODES {
            return self.nearest_semantic_scan(query_coords, k, dim_range);
        }

        let query = Self::decode_semantic_slice(query_coords, dim_range);
        self.semantic_index.query_or_build(
            dim_range,
            &query,
            k,
            || {
                self.nodes
                    .iter()
                    .filter(|entry| !entry.value().semantic_coords().is_empty())
                    .map(|entry| {
                        (
                            entry.value().metadata().key.clone(),
                            Self::decode_semantic_slice(entry.value().semantic_coords(), dim_range),
                        )
                    })
                    .collect()
            },
            Self::decode_semantic_slice,
        )
    }

    /// Total full semantic VP-tree builds performed (diagnostic / test visibility).
    pub fn semantic_index_build_count(&self) -> u64 {
        self.semantic_index.build_count()
    }

    /// Warm the semantic VP-tree for `dim_range` if the store is at or above
    /// [`constants::SEMANTIC_INDEX_MIN_NODES`]. Returns `true` if a build ran.
    pub fn warm_semantic_slice(&self, dim_range: &Range<usize>) -> bool {
        if self.nodes.len() < constants::SEMANTIC_INDEX_MIN_NODES {
            return false;
        }
        self.semantic_index.warm_slice(dim_range, || {
            self.nodes
                .iter()
                .filter(|entry| !entry.value().semantic_coords().is_empty())
                .map(|entry| {
                    (
                        entry.value().metadata().key.clone(),
                        Self::decode_semantic_slice(entry.value().semantic_coords(), dim_range),
                    )
                })
                .collect()
        })
    }

    /// Reference brute-force path for [`Self::nearest_semantic`]:
    /// O(n × d) scan over every node with semantic coordinates.
    ///
    /// Same ordering contract as the indexed path — ascending
    /// `(distance, key)`. Public so tests and benchmarks can compare
    /// the two paths directly; prefer `nearest_semantic`, which picks.
    pub fn nearest_semantic_scan(
        &self,
        query_coords: &[u8],
        k: usize,
        dim_range: &Range<usize>,
    ) -> Vec<(String, FixedPoint)> {
        if k == 0 {
            return Vec::new();
        }

        // Decode the query once outside the loop and reuse a single scratch
        // buffer for candidate coordinates. Rank in squared-distance space
        // (strictly monotone, avoids a fixed-point sqrt per node) and pay the
        // exact sqrt only on the k surviving winners — matching `MetricVpTree`.
        let query = Self::decode_semantic_slice(query_coords, dim_range);
        let mut cand_buf = Vec::with_capacity(query.len());

        // Max-heap of size k on (dist_sq, key, decoded_coords): ties at the
        // k-boundary break by key, identical to the indexed path.
        let mut heap: BinaryHeap<(FixedPoint, String, Vec<FixedPoint>)> =
            BinaryHeap::with_capacity(k + 1);

        for entry in self.nodes.iter() {
            let coords = entry.value().semantic_coords();

            // Skip nodes with no semantic coordinates
            if coords.is_empty() {
                continue;
            }

            Self::decode_semantic_slice_into(coords, dim_range, &mut cand_buf);
            let dist_sq =
                g_math::fixed_point::imperative::fused::euclidean_distance_squared(&query, &cand_buf);
            let key = entry.value().metadata().key.as_str();

            if heap.len() < k {
                heap.push((dist_sq, key.to_string(), cand_buf.clone()));
            } else if let Some(worst) = heap.peek() {
                if (dist_sq, key) < (worst.0, worst.1.as_str()) {
                    heap.pop();
                    heap.push((dist_sq, key.to_string(), cand_buf.clone()));
                }
            }
        }

        // Recompute exact distances for the k winners and sort ascending by (distance, key).
        let mut results: Vec<(String, FixedPoint)> = heap
            .into_iter()
            .map(|(_, key, pts)| {
                let d = g_math::fixed_point::imperative::fused::euclidean_distance(&query, &pts);
                (key, d)
            })
            .collect();
        results.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        results
    }

    /// Check if the network has a valid structure.
    ///
    /// Verifies structural invariants across all internal data structures:
    /// nodes, point_map, child_counts, and the spatial index. Data-only nodes
    /// (`!node.is_embedded()`) are allowed to be absent from `point_map`.
    pub fn validate_network(&self) -> bool {
        if self.nodes.is_empty() {
            return false;
        }

        let root_sig = self.root_signature.lock().unwrap_or_else(|e| e.into_inner());
        if root_sig.is_none() {
            return false;
        }

        let root_id = root_sig.as_ref().unwrap().unique_id();
        drop(root_sig);
        if !self.nodes.contains_key(&root_id) {
            return false;
        }

        // Child signatures reference existing nodes
        for entry in self.nodes.iter() {
            let node = entry.value();
            for child_sig in node.children() {
                if !self.nodes.contains_key(child_sig.id()) {
                    return false;
                }
            }
        }

        // Every embedded node has a point_map entry; data-only nodes do not.
        for entry in self.nodes.iter() {
            let has_point = self.point_map.contains_key(entry.key());
            if entry.value().is_embedded() != has_point {
                return false;
            }
        }

        // point_map keys are a subset of nodes
        for entry in self.point_map.iter() {
            if !self.nodes.contains_key(entry.key()) {
                return false;
            }
        }

        // child_counts keys are a subset of nodes (no orphan entries)
        for entry in self.child_counts.iter() {
            if !self.nodes.contains_key(entry.key()) {
                return false;
            }
        }

        self.verify_index_locates_all_nodes()
    }

    /// **Functional** integrity: can the spatial index actually answer a query
    /// about what it holds?
    ///
    /// Every other check in this file is
    /// *referential* — it asks whether these maps point at things that exist.
    /// A structure can pass all of them and still be unable to find anything,
    /// which is exactly what happened: the bucket layer was referentially
    /// perfect while `nearest` returned the wrong node for 25 of 42 nodes in a
    /// deep tree. No check asked it to locate a node it had itself indexed.
    ///
    /// This one does. `point_map` is the authority on where a node is; the
    /// index is derived from it. Querying at a node's own stored position must
    /// return that node, because distance 0 is the global minimum of a metric
    /// — an expected answer known without any oracle.
    ///
    /// Ties are respected: several nodes may share a position, so the check is
    /// that *something* at distance zero comes back, not that a particular id
    /// does.
    ///
    /// O(n) queries, so it is a diagnostic rather than a hot path.
    pub fn verify_index_locates_all_nodes(&self) -> bool {
        for entry in self.point_map.iter() {
            let found = self.cell_index.knn(entry.value(), 1);
            match found.first() {
                // Distance is zero for the node itself, or for anything
                // embedded at the same position.
                Some((_, distance)) if *distance == FixedPoint::from_int(0) => {}
                _ => {
                    log::error!(
                        "spatial index cannot locate node {} at its own stored position",
                        entry.key()
                    );
                    return false;
                }
            }
        }
        true
    }
}

impl Debug for HyperbolicTensorNetwork {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "HyperbolicTensorNetwork(nodes={}, dimension={})",
               self.nodes.len(),
               self.poincare_disk.dimension())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compressed_node() {
        let metadata = NodeMetadata::new("test".to_string(), None);
        let value = b"Node data".to_vec();

        let node = CompressedNode::new(metadata, value.clone());

        assert_eq!(node.metadata().key, "test");
        assert_eq!(node.value(), &value[..]);
        assert!(!node.has_children());
        assert_eq!(node.child_count(), 0);
    }

    #[test]
    fn test_tensor_network_creation() {
        let network = HyperbolicTensorNetwork::new(2, constants::default_tau());

        assert_eq!(network.node_count(), 0);
        assert!(network.root_node().is_none());
    }

    #[test]
    fn test_adding_nodes() {
        let network = HyperbolicTensorNetwork::new(2, constants::default_tau());

        let root_meta = NodeMetadata::new("/".to_string(), None);
        let root_sig = network.add_node(
            root_meta,
            b"Root node data".to_vec(),
            None,
            0
        ).unwrap();

        assert_eq!(network.node_count(), 1);
        assert!(network.root_node().is_some());

        let child_meta = NodeMetadata::new("/child".to_string(), None);
        let child_sig = network.add_node(
            child_meta,
            b"Child node data".to_vec(),
            Some(&root_sig),
            1
        ).unwrap();

        assert_eq!(network.node_count(), 2);

        let root_node = network.get_node_by_signature(&root_sig).unwrap();
        assert_eq!(root_node.child_count(), 1);
        assert_eq!(root_node.children()[0].unique_id(), child_sig.unique_id());
    }

    #[test]
    fn test_network_validation() {
        let network = HyperbolicTensorNetwork::new(2, constants::default_tau());

        assert!(!network.validate_network());

        let root_sig = network.add_node(
            NodeMetadata::new("/".to_string(), None),
            b"Root data".to_vec(),
            None,
            0
        ).unwrap();

        assert!(network.validate_network());

        network.add_node(
            NodeMetadata::new("/child1".to_string(), None),
            b"Child 1 data".to_vec(),
            Some(&root_sig),
            1
        ).unwrap();

        network.add_node(
            NodeMetadata::new("/child2".to_string(), None),
            b"Child 2 data".to_vec(),
            Some(&root_sig),
            1
        ).unwrap();

        assert!(network.validate_network());
    }

    #[test]
    fn test_point_map() {
        let network = HyperbolicTensorNetwork::new(2, constants::default_tau());

        let root_sig = network.add_node(
            NodeMetadata::new("/".to_string(), None),
            b"root".to_vec(),
            None,
            0
        ).unwrap();

        // Root should be at origin
        let root_point = network.get_point(&root_sig.unique_id()).unwrap();
        assert!(root_point.euclidean_norm() < constants::epsilon());

        let child_sig = network.add_node(
            NodeMetadata::new("/child".to_string(), None),
            b"child".to_vec(),
            Some(&root_sig),
            1
        ).unwrap();

        // Child should be away from origin
        let child_point = network.get_point(&child_sig.unique_id()).unwrap();
        assert!(child_point.euclidean_norm() > constants::epsilon());
    }

    #[test]
    fn test_spatial_descendants() {
        let network = HyperbolicTensorNetwork::new(2, constants::default_tau());

        let root_sig = network.add_node(
            NodeMetadata::new("/".to_string(), None),
            b"root".to_vec(),
            None,
            0
        ).unwrap();

        let child_sig = network.add_node(
            NodeMetadata::new("/child".to_string(), None),
            b"child".to_vec(),
            Some(&root_sig),
            1
        ).unwrap();

        let _grandchild_sig = network.add_node(
            NodeMetadata::new("/child/grandchild".to_string(), None),
            b"grandchild".to_vec(),
            Some(&child_sig),
            2
        ).unwrap();

        // Root's spatial descendants should include child and grandchild
        let descendants = network.find_descendants_spatial(&root_sig);
        assert!(descendants.len() >= 2,
            "Expected at least 2 descendants, got {}", descendants.len());
    }

    #[test]
    fn test_sarkar_child_distance() {
        // Children should be at exactly hyperbolic distance τ from parent
        let tau = constants::default_tau();
        let network = HyperbolicTensorNetwork::new(2, tau);

        let root_sig = network.add_node(
            NodeMetadata::new("/".to_string(), None),
            b"root".to_vec(),
            None,
            0
        ).unwrap();

        let child_sig = network.add_node(
            NodeMetadata::new("/child".to_string(), None),
            b"child".to_vec(),
            Some(&root_sig),
            1
        ).unwrap();

        let root_point = network.get_point(&root_sig.unique_id()).unwrap();
        let child_point = network.get_point(&child_sig.unique_id()).unwrap();

        let dist = root_point.hyperbolic_distance(&child_point);
        let tolerance = FixedPoint::from_int(1) / FixedPoint::from_int(100);
        assert!((dist - tau).abs() < tolerance,
            "Child should be at distance τ={} from parent, got {}", tau, dist);
    }

    #[test]
    fn test_sarkar_sibling_separation() {
        // Multiple children of the same parent should be at distinct positions
        let network = HyperbolicTensorNetwork::new(2, constants::default_tau());

        let root_sig = network.add_node(
            NodeMetadata::new("/".to_string(), None),
            b"root".to_vec(),
            None,
            0
        ).unwrap();

        let mut child_sigs = Vec::new();
        for i in 0..5 {
            let sig = network.add_node(
                NodeMetadata::new(format!("/child{}", i), None),
                format!("child{}", i).into_bytes(),
                Some(&root_sig),
                1
            ).unwrap();
            child_sigs.push(sig);
        }

        // All children should be at the same distance from root
        let tau = constants::default_tau();
        let tolerance = FixedPoint::from_int(1) / FixedPoint::from_int(100);
        let root_point = network.get_point(&root_sig.unique_id()).unwrap();

        for sig in &child_sigs {
            let child_point = network.get_point(&sig.unique_id()).unwrap();
            let dist = root_point.hyperbolic_distance(&child_point);
            assert!((dist - tau).abs() < tolerance,
                "All children should be at distance τ from parent");
        }

        // All siblings should be pairwise distinct (non-zero distance)
        for i in 0..child_sigs.len() {
            for j in (i+1)..child_sigs.len() {
                let pi = network.get_point(&child_sigs[i].unique_id()).unwrap();
                let pj = network.get_point(&child_sigs[j].unique_id()).unwrap();
                let dist = pi.hyperbolic_distance(&pj);
                assert!(dist > constants::epsilon(),
                    "Siblings {} and {} should be at distinct positions", i, j);
            }
        }
    }

    #[test]
    fn test_nearest_neighbor_point_finds_self() {
        // Query at a node's own position should return that node
        let network = HyperbolicTensorNetwork::new(2, constants::default_tau());

        let root_sig = network.add_node(
            NodeMetadata::new("/".to_string(), None),
            b"root".to_vec(),
            None,
            0
        ).unwrap();

        let child_sig = network.add_node(
            NodeMetadata::new("/child".to_string(), None),
            b"child".to_vec(),
            Some(&root_sig),
            1
        ).unwrap();

        // Query at child's position should find child
        let child_point = network.get_point(&child_sig.unique_id()).unwrap();
        let (nn_id, nn_dist) = network.nearest_neighbor_point(&child_point).unwrap();

        assert_eq!(nn_id, child_sig.unique_id(),
            "Nearest neighbor at child's position should be child itself");
        let tolerance = FixedPoint::from_int(1) / FixedPoint::from_int(100);
        assert!(nn_dist < tolerance,
            "Distance to self should be ~0, got {}", nn_dist);
    }

    #[test]
    fn test_delete_removes_node_from_index() {
        let network = HyperbolicTensorNetwork::new(2, constants::default_tau());

        let root_sig = network.add_node(
            NodeMetadata::new("/".to_string(), None),
            b"root".to_vec(),
            None,
            0
        ).unwrap();

        let child_sig = network.add_node(
            NodeMetadata::new("/child".to_string(), None),
            b"child".to_vec(),
            Some(&root_sig),
            1
        ).unwrap();

        let child_id = child_sig.unique_id();
        let child_point = network.get_point(&child_id).unwrap();

        network.unregister_node_with_parent(&child_id, Some(&root_sig.unique_id()));

        assert!(network.get_point(&child_id).is_none(),
            "deleted node should leave point_map");

        // And the spatial index must stop returning it: querying at the
        // deleted node's own position may only find the root now.
        let (nn_id, _) = network.nearest_neighbor_point(&child_point).unwrap();
        assert_ne!(nn_id, child_id,
            "spatial index still returns a deleted node");
    }

    #[test]
    fn test_semantic_distance_identical() {
        // Identical coordinates → distance = 0
        let coords = {
            let mut v = vec![0u8; 3 * 16]; // 3 dims
            let val = FixedPoint::from_f64(0.5).raw().to_le_bytes();
            v[0..16].copy_from_slice(&val);
            v[16..32].copy_from_slice(&val);
            v[32..48].copy_from_slice(&val);
            v
        };
        let dist = HyperbolicTensorNetwork::semantic_distance(&coords, &coords, &(0..3));
        assert!(dist < constants::epsilon(), "Distance to self should be ~0, got {}", dist);
    }

    #[test]
    fn test_semantic_distance_known_value() {
        // dim0: (1.0, 0.0), dim1: (0.0, 0.0) → distance = 1.0
        let mut a = vec![0u8; 2 * 16];
        let one = FixedPoint::from_f64(1.0).raw().to_le_bytes();
        a[0..16].copy_from_slice(&one);
        // dim1 stays zero

        let b = vec![0u8; 2 * 16]; // all zero

        let dist = HyperbolicTensorNetwork::semantic_distance(&a, &b, &(0..2));
        let tolerance = FixedPoint::from_int(1) / FixedPoint::from_int(100);
        assert!((dist - FixedPoint::from_int(1)).abs() < tolerance,
            "Distance should be 1.0, got {}", dist);
    }

    #[test]
    fn test_semantic_distance_dimensional_slice() {
        // Only compare dim 1, ignore dim 0
        let mut a = vec![0u8; 2 * 16];
        let one = FixedPoint::from_f64(1.0).raw().to_le_bytes();
        a[0..16].copy_from_slice(&one); // dim 0 = 1.0

        let b = vec![0u8; 2 * 16]; // all zero

        // Slice dim 1 only → both are 0.0 at dim 1 → distance = 0
        let dist = HyperbolicTensorNetwork::semantic_distance(&a, &b, &(1..2));
        assert!(dist < constants::epsilon(),
            "Slicing only dim 1 should give distance ~0, got {}", dist);

        // Slice dim 0 only → (1.0 vs 0.0) → distance = 1.0
        let dist_full = HyperbolicTensorNetwork::semantic_distance(&a, &b, &(0..1));
        let tolerance = FixedPoint::from_int(1) / FixedPoint::from_int(100);
        assert!((dist_full - FixedPoint::from_int(1)).abs() < tolerance,
            "Slicing dim 0 should give distance 1.0, got {}", dist_full);
    }

    #[test]
    fn test_nearest_semantic_basic() {
        let network = HyperbolicTensorNetwork::new(2, constants::default_tau());

        // Add 3 nodes with semantic coords in 2 dims
        let root_sig = network.add_node(
            NodeMetadata::new("/".to_string(), None),
            b"root".to_vec(), None, 0,
        ).unwrap();

        let a_sig = network.add_node(
            NodeMetadata::new("/a".to_string(), None),
            b"a".to_vec(), Some(&root_sig), 1,
        ).unwrap();

        let b_sig = network.add_node(
            NodeMetadata::new("/b".to_string(), None),
            b"b".to_vec(), Some(&root_sig), 1,
        ).unwrap();

        let c_sig = network.add_node(
            NodeMetadata::new("/c".to_string(), None),
            b"c".to_vec(), Some(&root_sig), 1,
        ).unwrap();

        // Set semantic coords: /a at (0.8, 0.1), /b at (0.7, 0.2), /c at (0.1, 0.9)
        let make_coords = |d0: f64, d1: f64| -> Vec<u8> {
            let mut v = vec![0u8; 2 * 16];
            v[0..16].copy_from_slice(&FixedPoint::from_f64(d0).raw().to_le_bytes());
            v[16..32].copy_from_slice(&FixedPoint::from_f64(d1).raw().to_le_bytes());
            v
        };

        network.set_node_semantic(&a_sig.unique_id(), make_coords(0.8, 0.1));
        network.set_node_semantic(&b_sig.unique_id(), make_coords(0.7, 0.2));
        network.set_node_semantic(&c_sig.unique_id(), make_coords(0.1, 0.9));

        // Query near /a's position → /b should be closest, /c farthest
        let query = make_coords(0.8, 0.1);
        let results = network.nearest_semantic(&query, 3, &(0..2));

        assert!(!results.is_empty());

        // First result should be /a (distance ~0)
        let first_dist = results[0].1;
        assert!(first_dist < FixedPoint::from_f64(0.01),
            "Nearest to (0.8,0.1) should be /a at ~0 distance, got {}", first_dist);

        // /c should be much farther than /b
        if results.len() >= 3 {
            assert!(results[2].1 > results[1].1,
                "Third result should be farther than second");
        }
    }
}
