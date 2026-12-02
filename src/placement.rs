//! Minimal pluggable placement seam (G29).
//!
//! Default `horon-engine` stores place tree nodes via Sarkar's exact planar
//! construction with zero trait-dispatch overhead. External adapters (such as
//! learned hyperbolic embeddings from `horon-griemann`) can supply custom
//! deterministic Q64.64 Poincaré coordinates either at insert time via
//! [`PlacementProvider`] or post-hoc via [`crate::Store::put_with_position`]
//! and [`crate::Store::set_position`].
//!
//! Whenever any embedded node carries non-zero coordinates past the 2D plane
//! (`coords[2..] != 0`), spatial queries automatically switch from the planar
//! [`crate::cell_index::CellIndex`] to a full-dimensional exact hyperbolic
//! [`crate::metric_tree::MetricVpTree`] — preserving 0-ULP exactness in any
//! embedding dimension.

use g_math::fixed_point::Q64_64 as FixedPoint;

use crate::hyperbolic_geometry::HyperbolicPoint;

/// Read-only context supplied to [`PlacementProvider::place`] when inserting a
/// node.
pub struct PlacementContext<'a> {
    /// Normalized path key of the node being placed (e.g. `"/a/b"`).
    pub key: &'a str,
    /// Tree depth (`0` for root `"/"`).
    pub level: u32,
    /// Parent node's current Poincaré position (`None` for root `"/"`).
    pub parent_position: Option<&'a HyperbolicPoint>,
    /// Next sibling index under the parent (`0` for root).
    pub child_index: u32,
    /// Configured embedding dimension of the store (e.g. 4).
    pub dimension: usize,
    /// Configured Sarkar scale factor τ.
    pub tau: FixedPoint,
}

/// Minimal pluggable placement hook for custom hyperbolic embeddings.
///
/// Returning `Some(point)` places the node at `point` (validated to match the
/// store's dimension and stay inside `max_safe_radius`). Returning `None`
/// falls back transparently to classic Sarkar placement.
pub trait PlacementProvider: Send + Sync {
    /// Compute an optional custom Poincaré-ball position for the node described
    /// by `ctx`.
    fn place(&self, ctx: &PlacementContext<'_>) -> Option<HyperbolicPoint>;
}
