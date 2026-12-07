//! Shared fixed-point constants for the engine.
//!
//! All constants are constructed as exact rational values using
//! FixedPoint integer division. No floats are used.

use std::sync::OnceLock;
use g_math::fixed_point::Q64_64 as FixedPoint;

/// Below this many nodes, `nearest_semantic` stays on the brute-force scan:
/// a VP-tree build costs O(n log n) distance evaluations, which small stores
/// never amortize (see `docs/SEMANTIC_INDEX.md`).
pub const SEMANTIC_INDEX_MIN_NODES: usize = 256;

/// Maximum number of dimension slices the semantic index caches at once.
/// Eviction is deterministic (lowest key first), not wall-clock LRU.
pub const SEMANTIC_INDEX_MAX_SLICES: usize = 16;

/// Maximum number of buffered semantic mutations served via the exact delta
/// overlay before a slice VP-tree is rebuilt from scratch (G23).
pub const SEMANTIC_INDEX_DELTA_MAX: usize = 128;

/// Minimum population for `find_outliers`: z-scores over fewer nodes
/// are statistically meaningless, so smaller populations return no outliers.
pub const OUTLIER_MIN_POPULATION: usize = 5;

/// Neighborhood size for `find_outliers`: each node's outlier score is
/// its average distance to this many nearest peers (capped at population−1).
pub const OUTLIER_KNN: usize = 10;

/// 0.5 = 1/2 (exact power of two in Q64.64: `2^63`).
#[inline]
pub fn half() -> FixedPoint {
    FixedPoint::from_raw(1i128 << 63)
}

/// Largest norm/ratio the model represents: `1 − 10⁻¹²`.
///
/// Cached via `OnceLock` so hot paths (`hyperbolic_ratio_sq`, `ensure_in_disk`,
/// `clamp_ratio`) never re-parse the decimal string. Bit-identical to
/// `FixedPoint::from_str("0.999999999999")`.
///
/// This bounds the greatest expressible hyperbolic distance at
/// `2·atanh(1 − 10⁻¹²) ≈ 28.3`, which with the default τ = 1 is roughly 27
/// levels of nesting. The limit is a deliberate margin, not an arithmetic
/// one: `atanh`/`tanh` round-trip at 0 ULP out to `1 − 10⁻¹⁸`, and `1 − r²`
/// stays representable until about `1 − 10⁻¹⁹`, so this sits six orders of
/// magnitude clear of the floor.
#[inline]
pub fn near_boundary() -> FixedPoint {
    static VAL: OnceLock<FixedPoint> = OnceLock::new();
    *VAL.get_or_init(|| FixedPoint::from_str("0.999999999999"))
}

/// `near_boundary()²`, cached once for squared-ratio proxy clamping.
#[inline]
pub fn near_boundary_sq() -> FixedPoint {
    static VAL: OnceLock<FixedPoint> = OnceLock::new();
    *VAL.get_or_init(|| {
        let nb = near_boundary();
        nb * nb
    })
}

/// 0.99999 = 99999/100000 — tanh saturation bound
#[inline]
pub fn near_one() -> FixedPoint {
    static VAL: OnceLock<FixedPoint> = OnceLock::new();
    *VAL.get_or_init(|| FixedPoint::from_int(99999) / FixedPoint::from_int(100000))
}

/// 0.0001 = 1/10000 — standard epsilon for near-zero checks
#[inline]
pub fn epsilon() -> FixedPoint {
    static VAL: OnceLock<FixedPoint> = OnceLock::new();
    *VAL.get_or_init(|| FixedPoint::from_int(1) / FixedPoint::from_int(10000))
}

/// 0.00001 = 1/100000 — small epsilon for origin detection
#[inline]
pub fn small_epsilon() -> FixedPoint {
    static VAL: OnceLock<FixedPoint> = OnceLock::new();
    *VAL.get_or_init(|| FixedPoint::from_int(1) / FixedPoint::from_int(100000))
}

/// `small_epsilon()²`, cached once for origin squared-norm checks.
#[inline]
pub fn small_epsilon_sq() -> FixedPoint {
    static VAL: OnceLock<FixedPoint> = OnceLock::new();
    *VAL.get_or_init(|| {
        let e = small_epsilon();
        e * e
    })
}

/// How close to the boundary a point may sit before it is projected back in:
/// `ensure_in_disk` rescales when `1 − ‖p‖² < 10⁻¹²`.
///
/// Cached via `OnceLock` so `HyperbolicPoint::new` never re-parses the decimal
/// string. Matched to [`near_boundary`] so a rescaled point lands *inside* the
/// margin and does not immediately re-trigger.
#[inline]
pub fn boundary_margin() -> FixedPoint {
    static VAL: OnceLock<FixedPoint> = OnceLock::new();
    *VAL.get_or_init(|| FixedPoint::from_str("0.000000000001"))
}

/// Below this, the Möbius denominator `|1 − p̄q|²` is treated as degenerate.
///
/// Purely a division-safety bound, not a geometric one. `dist_sq ≤ 4` for any
/// two points in the disk, so the quotient stays inside Q64.64 as long as the
/// denominator exceeds `4 / (2⁶³−1) ≈ 8` ULP; 16 ULP doubles that margin.
///
/// This was `epsilon()² = 10⁻⁸` until 2026-07-30 — ten orders of magnitude
/// above the real floor. Since `|1 − p̄q|² = (1 − ‖p‖²)² + ‖p − q‖²` for
/// points at equal radius, ordinary sibling geometry at depth 11 evaluates to
/// ~3.5e-9 and tripped the guard, making the kernel return the saturation
/// value for *every* pair from that depth on. Every node became equidistant,
/// so nearest-neighbour ranking became arbitrary — the real cause of what
/// looked like a spatial-index limit.
#[inline]
pub fn min_safe_denominator() -> FixedPoint {
    FixedPoint::from_raw(16)
}

/// Largest hyperbolic radius at which a position is still meaningful.
///
/// **This is a measurement of the arithmetic, not a policy choice.** A node
/// sits at radius `depth × tau`, and `1 − ‖p‖² ≈ 4·e^(−r)`, so coordinate
/// *differences* shrink exponentially with radius. In Q64.64, `‖p − q‖²`
/// underflows once `‖p − q‖ < 2^-32`, and the distance kernel then returns its
/// saturation value for every pair — every node equidistant, ranking
/// arbitrary.
///
/// Measured step error along a geodesic, walking outward in steps of 1:
///
/// | radius | error in a unit step |
/// |--------|----------------------|
/// | 16     | 3.4e-8               |
/// | 18     | 8.9e-6               |
/// | 20     | 2.0e-4               |
/// | 22     | 4.5e-3               |
/// | 24     | saturated (28.324)   |
///
/// 21 is the last radius comfortably before saturation. Placement beyond it is
/// **refused** rather than warned about: past this point queries do not get
/// slower, they get wrong, and a wrong answer that looks like an answer is the
/// failure mode this engine has already paid for once.
#[inline]
pub fn max_safe_radius() -> FixedPoint {
    FixedPoint::from_int(21)
}

/// Radius slack added to [`max_safe_radius`] before it becomes a gap test.
///
/// Purely a rounding-safety bound, not a geometric one. The guard in
/// `add_node_inner` compares two quantities that are *meant to be equal* at
/// the cap: `1 − ‖p‖²` of a node placed at radius 21 (twenty chained Möbius
/// reflections) against `1 − tanh²(21/2)` (one `tanh`). Both are correct to
/// a handful of ULP, but not the *same* handful, and a strict compare with no
/// slack lets the rounding direction decide whether the documented depth is
/// accepted or refused.
///
/// That happened on the g_math 0.4 → 0.5 upgrade: multiply and divide went
/// from truncation to round-to-nearest, the reflected node at radius 21 moved
/// from 4 ULP inside the line to just past it, and `max_depth()` kept
/// promising a level the store refused. In radius terms the drift is ~1e-10;
/// 2⁻²⁰ is four orders of magnitude above it and far below any level spacing.
#[inline]
pub fn safe_radius_slack() -> FixedPoint {
    FixedPoint::from_raw(1 << 44)
}

/// `1 − ‖p‖²` at [`max_safe_radius`] plus [`safe_radius_slack`], as a
/// squared-norm test.
///
/// Cached via `OnceLock` so inserts do not re-evaluate `tanh` on every `put()`.
/// `1 − tanh²(21/2) ≈ 3.03e-9`.
#[inline]
pub fn min_safe_disk_gap() -> FixedPoint {
    static VAL: OnceLock<FixedPoint> = OnceLock::new();
    *VAL.get_or_init(|| {
        let edge = ((max_safe_radius() + safe_radius_slack()) / FixedPoint::from_int(2)).tanh();
        FixedPoint::from_int(1) - edge * edge
    })
}

/// The largest node degree for which `PROOF.md`'s Delaunay hypothesis holds
/// at the given tau.
///
/// The theorem requires `tau >= -log(tan(pi / (2 * d_max)))`. Inverted:
///
/// ```text
/// d_max = pi / (2 * arctan(e^-tau))
/// ```
///
/// Checks against the published table: tau = 1.0 gives 4 (the documented
/// `d_max ~= 4.46`), and 256 children need tau >= 5.094, which gives 256.
///
/// Computed once per network, never on an insert path — it costs an `exp` and
/// an `atan`.
#[inline]
pub fn max_degree_for_tau(tau: FixedPoint) -> u32 {
    if tau <= FixedPoint::from_int(0) {
        return 1;
    }
    if tau >= FixedPoint::from_int(44) {
        return u32::MAX;
    }
    let denom = FixedPoint::from_int(2) * (-tau).exp().atan();
    if denom <= FixedPoint::from_int(0) {
        return u32::MAX;
    }
    floor_to_u32_saturating(pi() / denom).max(1)
}

/// `floor(x)` clamped to `0..=u32::MAX`, exactly.
///
/// For counts derived by division (`21 / tau`, `pi / denom`), which leave the
/// i32 range of `to_int` once tau is small or large: `to_int` wrapped
/// silently before g_math 0.6.4 (`max_degree_for_tau(21.04)` gave 1 instead
/// of 2.16e9) and panics since, which made any `tau <= 2e-8` panic on the
/// first insert. The shift is exact because Q64_64 has 64 fraction bits.
#[inline]
pub fn floor_to_u32_saturating(x: FixedPoint) -> u32 {
    (x.raw() >> 64).clamp(0, u32::MAX as i128) as u32
}

/// Pi, parsed once from string for maximum precision and cached.
#[inline]
pub fn pi() -> FixedPoint {
    static VAL: OnceLock<FixedPoint> = OnceLock::new();
    *VAL.get_or_init(|| FixedPoint::from_str("3.14159265358979323846"))
}

/// Two * pi, cached once.
#[inline]
pub fn two_pi() -> FixedPoint {
    static VAL: OnceLock<FixedPoint> = OnceLock::new();
    *VAL.get_or_init(|| FixedPoint::from_int(2) * pi())
}

/// Golden angle = pi * (3 - sqrt(5)), computed once and cached so `put()`
/// never re-runs `sqrt(5)` or string parsing.
#[inline]
pub fn golden_angle() -> FixedPoint {
    static VAL: OnceLock<FixedPoint> = OnceLock::new();
    *VAL.get_or_init(|| pi() * (FixedPoint::from_int(3) - FixedPoint::from_int(5).sqrt()))
}

/// Safe atanh: clamps input to (-0.99, 0.99) then calls gMath's .atanh()
#[inline]
pub fn safe_atanh(x: FixedPoint) -> FixedPoint {
    let max = near_boundary();
    let clamped = if x > max {
        max
    } else if x < -max {
        -max
    } else {
        x
    };
    clamped.atanh()
}

/// Default Sarkar embedding scale factor τ = 1.0.
/// Controls parent-child hyperbolic distance. Q64.64 supports depth ~44/τ.
#[inline]
pub fn default_tau() -> FixedPoint {
    FixedPoint::from_int(1)
}

/// Quantization helper: converts a FixedPoint to an i32 by multiplying
/// by 1000 and rounding to the nearest integer.
/// Replaces the pattern `(x.to_f32() * 1000.0).round() as i32`
#[inline]
pub fn quantize_1000(x: FixedPoint) -> i32 {
    let scaled = x * FixedPoint::from_int(1000);
    // Round to nearest integer: add 0.5 (or subtract 0.5 if negative) then truncate
    let rounded = if scaled.is_negative() {
        scaled - half()
    } else {
        scaled + half()
    };
    rounded.to_int()
}

/// High-resolution quantization for node-identity position signatures:
/// 2^20 steps per unit (coordinates live inside the unit disk, so the
/// result fits an i32 with room to spare).
///
/// Node identity must NOT use `quantize_1000`: at 1/1000 resolution two
/// depth-2 cousins in *different branches* can quantize to identical
/// signatures at a few hundred nodes (silent data
/// crossover). 2^-20 resolution pushes the same birthday bound past
/// millions of nodes, and rainbow fan-out banding guarantees the true
/// positions are distinct.
#[inline]
pub fn quantize_position(x: FixedPoint) -> i32 {
    let scaled = x * FixedPoint::from_int(1 << 20);
    let rounded = if scaled.is_negative() {
        scaled - half()
    } else {
        scaled + half()
    };
    rounded.to_int()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The inverse of PROOF.md's hypothesis, checked against the two anchors
    /// the documentation already publishes: tau = 1.0 supports `d_max ~= 4.46`,
    /// and 256 children need `tau >= 5.094`.
    #[test]
    fn max_degree_matches_the_published_tau_table() {
        assert_eq!(max_degree_for_tau(FixedPoint::from_f64(1.0)), 4);
        assert_eq!(max_degree_for_tau(FixedPoint::from_f64(5.094)), 256);
        // Monotone: more spacing supports more children.
        let mut prev = 0;
        for t in [0.5f64, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0] {
            let d = max_degree_for_tau(FixedPoint::from_f64(t));
            assert!(d >= prev, "max_degree must not fall as tau rises: {t} gave {d}");
            prev = d;
        }
    }

    /// A degenerate tau must not yield a bound of zero, which would silence
    /// the warning this exists to raise.
    #[test]
    fn safe_radius_slack_admits_the_cap_and_nothing_near_the_next_level() {
        let gap_at = |r: FixedPoint| {
            let e = (r / FixedPoint::from_int(2)).tanh();
            FixedPoint::from_int(1) - e * e
        };
        let exact = gap_at(max_safe_radius());
        let guard = min_safe_disk_gap();
        // Slack is real: a node exactly at the cap is inside by a margin that
        // dwarfs any rounding of the placement path.
        assert!(guard < exact);
        assert!(exact - guard > FixedPoint::from_raw(1 << 12));
        // ... and tiny: a node 1/1024 of a radius unit past the cap is refused.
        let past = gap_at(max_safe_radius() + FixedPoint::from_int(1) / FixedPoint::from_int(1024));
        assert!(guard > past);
    }

    #[test]
    fn max_degree_is_at_least_one_for_any_tau() {
        for t in [0.0f64, 0.001, 40.0] {
            assert!(max_degree_for_tau(FixedPoint::from_f64(t)) >= 1);
        }
    }

    #[test]
    fn max_degree_stays_monotone_past_the_i32_range() {
        // The bound grows like (pi/2)·e^tau: it leaves i32 near tau = 21.04
        // and u32 near 21.72. It must keep growing, then saturate.
        assert_eq!(max_degree_for_tau(FixedPoint::from_str("21")), 2_071_590_911);
        assert!(max_degree_for_tau(FixedPoint::from_str("21.04")) > i32::MAX as u32);
        let mut prev = 0u32;
        for t in ["21", "21.04", "21.05", "21.7", "22", "25", "30", "40"] {
            let d = max_degree_for_tau(FixedPoint::from_str(t));
            assert!(d >= prev, "max_degree fell from {} to {} at tau = {}", prev, d, t);
            prev = d;
        }
        assert_eq!(max_degree_for_tau(FixedPoint::from_int(40)), u32::MAX);
    }

    #[test]
    fn floor_to_u32_saturating_is_exact_and_clamped() {
        assert_eq!(floor_to_u32_saturating(FixedPoint::from_str("2.999")), 2);
        assert_eq!(floor_to_u32_saturating(FixedPoint::from_str("-0.5")), 0);
        assert_eq!(floor_to_u32_saturating(FixedPoint::from_str("4294967295.9")), u32::MAX);
        assert_eq!(floor_to_u32_saturating(FixedPoint::from_str("4294967296")), u32::MAX);
        assert_eq!(floor_to_u32_saturating(FixedPoint::from_str("3000000000")), 3_000_000_000);
    }
}
