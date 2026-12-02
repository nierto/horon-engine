//! hash_table.rs — geometric node identity
//!
//! [`GeometricSignature`] is a node's identity: its depth in the tree plus its
//! position, quantised at 2^-20. `unique_id()` digests those two and nothing
//! else, so identity is a pure function of where a node sits — independent of
//! any index.
//!
//! That independence is the point. Until 0.6.0 this module held a table of
//! geometric buckets, each with its own VP-tree, and `unique_id` digested the
//! bucket hash as well — which made every node's name a function of which
//! bucket the index happened to choose, so the index could not be replaced
//! without renaming every node. The buckets are gone (see
//! `docs/ARCHITECTURE.md`); spatial queries are answered by [`crate::cell_index`].
//!
//! The module keeps its name so the public path
//! `horon_engine::hash_table::GeometricSignature` stays stable.

use std::fmt::{self, Debug, Formatter};
use std::hash::{Hash, Hasher};

use super::hyperbolic_geometry::HyperbolicPoint;
use crate::constants;

// ---------------------------------------------------------------------------
// GeometricSignature
// ---------------------------------------------------------------------------

/// A geometric signature for a node in hyperbolic space.
///
/// This signature uniquely identifies a point or region in the
/// hyperbolic space, enabling O(1) lookups. The derived `unique_id` is
/// computed once at construction and cached so hot-path lookups never re-run
/// SHA3-256.
#[derive(Clone)]
pub struct GeometricSignature {
    /// Hash value for O(1) lookup
    hash: String,
    /// Tree level for hierarchical navigation
    level: u32,
    /// Position signature in hyperbolic space
    position_signature: Vec<i32>,
    /// Precomputed result of `unique_id()` so reads do not re-hash via SHA3-256.
    cached_id: String,
}

impl PartialEq for GeometricSignature {
    fn eq(&self, other: &Self) -> bool {
        self.hash == other.hash
            && self.level == other.level
            && self.position_signature == other.position_signature
    }
}

impl Eq for GeometricSignature {}

impl Hash for GeometricSignature {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.hash.hash(state);
        self.level.hash(state);
        self.position_signature.hash(state);
    }
}

fn compute_unique_id(hash: &str, level: u32, position_signature: &[i32]) -> String {
    if position_signature.is_empty() {
        return hash.to_string();
    }
    use sha3::{Digest as _, Sha3_256};
    let mut hasher = Sha3_256::new();
    hasher.update(level.to_le_bytes());
    for &v in position_signature {
        hasher.update(v.to_le_bytes());
    }
    hex::encode(&hasher.finalize()[..16])
}

fn compute_unique_id_exact(level: u32, point: &HyperbolicPoint, dimension: usize) -> String {
    use sha3::{Digest as _, Sha3_256};
    let mut hasher = Sha3_256::new();
    hasher.update(level.to_le_bytes());
    for i in 0..dimension {
        hasher.update(point.coords()[i].raw().to_le_bytes());
    }
    hex::encode(&hasher.finalize()[..16])
}

impl GeometricSignature {
    /// Create a new geometric signature.
    pub fn new(hash: String, level: u32, position_signature: Vec<i32>) -> Self {
        let cached_id = compute_unique_id(&hash, level, &position_signature);
        Self {
            hash,
            level,
            position_signature,
            cached_id,
        }
    }

    /// Get the hash value.
    pub fn hash(&self) -> &str {
        &self.hash
    }

    /// Get the tree level.
    pub fn level(&self) -> u32 {
        self.level
    }

    /// Get the position signature.
    pub fn position_signature(&self) -> &[i32] {
        &self.position_signature
    }

    /// Create a stub signature for data-only nodes (no geometric meaning).
    pub fn stub(unique_id: &str) -> Self {
        let id = unique_id.to_string();
        Self {
            hash: id.clone(),
            level: 0,
            position_signature: Vec::new(),
            cached_id: id,
        }
    }

    /// Whether this is a stub signature (a data-only node with no geometric
    /// embedding — upgradeable via `embed_existing`).
    pub fn is_stub(&self) -> bool {
        self.position_signature.is_empty()
    }

    /// Borrow the precomputed unique node identifier without allocating or
    /// re-hashing.
    #[inline]
    pub fn id(&self) -> &str {
        &self.cached_id
    }

    /// Get a unique node identifier, derived from level and position alone.
    ///
    /// **Deliberately independent of the spatial index.** Uniqueness rests on
    /// `position_signature`, quantised at 2^-20 — pushing the birthday bound
    /// past millions of nodes.
    ///
    /// For stub signatures (data-only nodes), returns the hash directly.
    #[inline]
    pub fn unique_id(&self) -> String {
        self.cached_id.clone()
    }

    /// Create the signature of an embedded node at `point`, `level` deep.
    ///
    /// `unique_id` digests `level` and the exact Q64.64 raw coordinate bits
    /// (`5.4e-20` resolution), so siblings remain collision-free all the way to
    /// `max_safe_radius` (depth 21 at `tau = 1`, where Euclidean sibling spacing
    /// shrinks to `~1e-9`, well below `2^-20`). `position_signature` keeps the
    /// `2^-20` quantized preview for diagnostics. No index is consulted: this
    /// is a pure, cross-platform deterministic function of position and depth.
    pub fn embedded(point: &HyperbolicPoint, dimension: usize, level: u32) -> Self {
        let position_signature: Vec<i32> = (0..dimension)
            .map(|i| constants::quantize_position(point.coords()[i]))
            .collect();
        let id = compute_unique_id_exact(level, point, dimension);
        Self {
            hash: id.clone(),
            level,
            position_signature,
            cached_id: id,
        }
    }

    /// Create an embedded signature disambiguated by `key` when a custom
    /// placement intentionally assigns two distinct keys to identical
    /// Poincaré coordinates at the same level.
    pub fn embedded_disambiguated(
        point: &HyperbolicPoint,
        dimension: usize,
        level: u32,
        key: &str,
    ) -> Self {
        use sha3::{Digest as _, Sha3_256};
        let position_signature: Vec<i32> = (0..dimension)
            .map(|i| constants::quantize_position(point.coords()[i]))
            .collect();
        let mut hasher = Sha3_256::new();
        hasher.update(level.to_le_bytes());
        for i in 0..dimension {
            hasher.update(point.coords()[i].raw().to_le_bytes());
        }
        hasher.update(b"key:");
        hasher.update(key.as_bytes());
        let id = hex::encode(&hasher.finalize()[..16]);
        Self {
            hash: id.clone(),
            level,
            position_signature,
            cached_id: id,
        }
    }
}

impl Debug for GeometricSignature {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let prefix: String = self.hash.chars().take(8).collect();
        write!(
            f,
            "GeometricSignature(hash={}, level={})",
            prefix, self.level
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hyperbolic_geometry::PoincareDisk;

    #[test]
    fn embedded_signature_carries_level_and_position() {
        let disk = PoincareDisk::new(2);
        let point = disk.point_from_f32_slice(&[0.5, 0.0]);

        let signature = GeometricSignature::embedded(&point, 2, 3);
        assert_eq!(signature.level(), 3);
        assert_eq!(signature.position_signature().len(), 2);
        assert!(!signature.is_stub());
        assert_eq!(signature.hash(), signature.unique_id());
        assert_eq!(signature.id(), signature.unique_id());
    }

    #[test]
    fn distinct_positions_get_distinct_ids() {
        let disk = PoincareDisk::new(2);
        let a = GeometricSignature::embedded(&disk.point_from_f32_slice(&[0.5, 0.0]), 2, 1);
        let b = GeometricSignature::embedded(&disk.point_from_f32_slice(&[0.0, 0.5]), 2, 1);
        assert_ne!(a.unique_id(), b.unique_id());
    }

    #[test]
    fn same_position_at_different_levels_gets_distinct_ids() {
        let disk = PoincareDisk::new(2);
        let point = disk.point_from_f32_slice(&[0.25, 0.25]);
        let a = GeometricSignature::embedded(&point, 2, 1);
        let b = GeometricSignature::embedded(&point, 2, 2);
        assert_ne!(a.unique_id(), b.unique_id());
    }

    #[test]
    fn stub_signature_is_its_own_id() {
        let stub = GeometricSignature::stub("data-only-node");
        assert!(stub.is_stub());
        assert_eq!(stub.unique_id(), "data-only-node");
        assert_eq!(stub.id(), "data-only-node");
    }

    #[test]
    fn debug_format_survives_short_and_unicode_hashes() {
        let short = GeometricSignature::stub("abc");
        let empty = GeometricSignature::stub("");
        let unicode = GeometricSignature::stub("αβγδεζηθι");
        assert!(format!("{:?}", short).contains("abc"));
        assert!(format!("{:?}", empty).contains("hash="));
        assert!(format!("{:?}", unicode).contains("αβγδεζηθ"));
    }
}
