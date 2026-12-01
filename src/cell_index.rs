//! Hyperbolic cell index — a node's cell is *computed* from its coordinates.
//!
//! Replaces the fixed-bucket layer, which never located anything: its ~61
//! regions were seeded on a `dimension`-D golden spiral while the Sarkar
//! embedding is provably planar, so no bucket could contain any node and every
//! point fell through to a half-space sign test. Queries then sorted all
//! buckets with the exact kernel — and the bucket count was `1 + 14 × dimension`,
//! so the cost scaled with a configuration knob rather than with the data.
//!
//! # Why a computed cell
//!
//! Because the cell is a pure function of the point, it is O(1) with no search
//! and no global structure, and `shard = f(CellId)` is computable on any node
//! with no coordination — which is what a distributed deployment needs and
//! what a globally-structured tree cannot offer.
//!
//! # Pure fixed-point & integer arithmetic
//!
//! Every calculation — band tables, sector assignment, angular gaps, and
//! pruning bounds — runs exclusively in `g_math` Q64.64 fixed point and exact
//! `i128` integer arithmetic. No floating-point instructions or platform `libm`
//! calls appear anywhere on the build, insert, or query paths.
//!
//! No transcendental appears on any per-node or per-cell path: `tanh`/`sinh`/`cosh`
//! appear only in build-time tables, `atanh` and `atan2` appear nowhere, and
//! `sqrt` is paid at most once per query (plus final winner distance).
//!
//! # Exactness
//!
//! The ring expands until the per-cell lower bound proves nothing closer
//! remains. There is no window, no candidate cap and no count-based stopping
//! rule; if a bound cannot be proven (or overflows Q64.64), the search widens.
//! Degradation is toward more work, never toward a plausible answer.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::RwLock;

use dashmap::mapref::entry::Entry as DashEntry;
use dashmap::DashMap;
use g_math::fixed_point::Q64_64 as FixedPoint;

use crate::constants;
use crate::hyperbolic_geometry::HyperbolicPoint;
use crate::metric_tree::{CachedNormPoint, HyperbolicMetric, Metric};

/// Bands past this are unreachable: the Q64.64 distance kernel saturates
/// around hyperbolic radius 22, and `MAX_BANDS × W` covers well beyond it.
const MAX_BANDS: usize = 64;

/// Ceiling on sectors per band.
///
/// `k(b)` grows like `sinh`, passing `i32::MAX` around band 39 (3.9e9 at band
/// 40). Capping at `2^28` keeps every sector value well inside `i128` shift
/// headroom (`(2^28 + 1) << 66 < 2^95 << 2^127`).
///
/// Nothing is lost by capping: sectors exist to keep cells small, and a band
/// this far out holds at most a handful of nodes, so extra angular resolution
/// there subdivides emptiness.
const MAX_SECTORS: i64 = 1 << 28;

/// A cell: radial band and angular sector.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct CellId {
    /// Radial band — hyperbolic radius `[band·W, (band+1)·W)`.
    pub band: i32,
    /// Angular sector within the band, `0..sectors(band)`.
    pub sector: i64,
}

/// One indexed node.
#[derive(Clone)]
struct CellEntry {
    unique_id: String,
    point: CachedNormPoint,
}

/// Precomputed hyperbolic trig values for a band's inner and outer radii.
#[derive(Clone, Copy)]
struct BandTrig {
    cosh_lo: FixedPoint,
    sinh_lo: FixedPoint,
    exp_lo: FixedPoint,
    cosh_hi: FixedPoint,
    sinh_hi: FixedPoint,
    exp_hi: FixedPoint,
}

/// Per-band constants, computed once. Every transcendental in the query path
/// is hoisted into here.
#[derive(Clone)]
struct Band {
    /// `None` if either band edge exceeds Q64.64 `cosh` range (~44.36); in
    /// that case bounds cannot be proven and the band is never pruned.
    trig: Option<BandTrig>,
    /// Sector count, chosen so each sector subtends roughly constant
    /// hyperbolic arc length — which is what keeps occupancy flat as the
    /// space expands exponentially.
    sectors: i64,
}

/// Mutable occupancy state for a single radial band.
///
/// Storing the occupied sectors (`BTreeMap<sector, Vec<CellEntry>>`) under a
/// single per-band `RwLock` guarantees that sector presence and cell entries
/// never diverge under concurrent insert/remove, while allowing lock-free
/// parallel reads across threads.
#[derive(Default)]
struct BandState {
    sectors: BTreeMap<i64, Vec<CellEntry>>,
}

/// The spatial index.
///
/// Lock hierarchy (strict, deadlock-free):
/// - Writers acquire a `node_cell` shard lock (`DashMap::entry`), then at most
///   one `band_states[b]` write lock at a time.
/// - Readers never touch `node_cell`; they read `band_loads[b]` (atomic) and
///   acquire at most one `band_states[b]` read lock at a time.
pub struct CellIndex {
    /// Squared-norm thresholds. Band `b` covers `[thresholds[b], thresholds[b+1])`.
    ///
    /// This table *is* the definition of a band, not an approximation of
    /// `2·artanh(‖p‖)/W`.
    thresholds: Vec<FixedPoint>,
    bands: Vec<Band>,
    /// Occupied sectors and their entries, sharded by radial band.
    band_states: Vec<RwLock<BandState>>,
    /// Live node count per band, allowing queries to skip empty bands without
    /// acquiring any lock.
    band_loads: Vec<AtomicUsize>,
    /// `unique_id → CellId`, so removal and re-insertion touch at most two bands.
    node_cell: DashMap<String, CellId>,
    band_width: FixedPoint,
    arc: FixedPoint,
}

impl Default for CellIndex {
    fn default() -> Self {
        Self::new(constants::half(), constants::half())
    }
}

impl CellIndex {
    /// Build an index with band width `w` and target sector arc `arc`, both in
    /// hyperbolic units (`Q64.64` fixed point).
    ///
    /// Measured on 5 461 nodes: `0.5 / 0.5` gives 1 184 cells with a largest
    /// cell of 43. Both parameters must be strictly positive.
    pub fn new(w: FixedPoint, arc: FixedPoint) -> Self {
        let zero = FixedPoint::from_int(0);
        assert!(w > zero, "cell index band width must be positive");
        assert!(arc > zero, "cell index target arc must be positive");

        let two = FixedPoint::from_int(2);
        let half_w = w / two;
        let two_pi = constants::two_pi();

        let thresholds = (0..=MAX_BANDS)
            .map(|b| {
                // ‖p‖ = tanh(r/2) at the band edge; compare squared norms so
                // the query path needs neither artanh nor sqrt.
                let edge = (FixedPoint::from_int(b as i32) * half_w).tanh();
                edge * edge
            })
            .collect();

        let bands = (0..MAX_BANDS)
            .map(|b| {
                let lo = FixedPoint::from_int(b as i32) * w;
                let hi = FixedPoint::from_int((b + 1) as i32) * w;
                let mid = lo + half_w;

                // Widen each band's bounding interval [lo, hi] by a tiny
                // rounding slack (2^-30 ≈ 9.3e-10 hyperbolic units) so that
                // nodes sitting right on a quantized `thresholds[b]` edge at
                // depth 10–21 (where 1 ULP in norm² spans ~10^-11 in radius)
                // can never violate the lower bound and be falsely pruned.
                let edge_slack = FixedPoint::from_raw(1 << 34);
                let lo_safe = if lo > edge_slack { lo - edge_slack } else { zero };
                let hi_safe = hi + edge_slack;

                // Require `exp(hi_safe)` to fit in Q64.64 (holds up to ~43.6,
                // well beyond `max_safe_radius = 21`). Storing `exp(lo_safe)`
                // and `exp(hi_safe)` lets `radial_bound` and `bound_for_gap`
                // compute `cosh(r_q - r_e) = (e^{r_q}/e^{r_e} + e^{r_e}/e^{r_q}) / 2`
                // without subtracting two O(e^{r_q + r_e}) terms.
                let trig = (|| {
                    let exp_lo = lo_safe.try_exp().ok()?;
                    let exp_hi = hi_safe.try_exp().ok()?;
                    let cosh_lo = lo_safe.try_cosh().ok()?;
                    let cosh_hi = hi_safe.try_cosh().ok()?;
                    Some(BandTrig {
                        cosh_lo,
                        sinh_lo: lo_safe.sinh(),
                        exp_lo,
                        cosh_hi,
                        sinh_hi: hi_safe.sinh(),
                        exp_hi,
                    })
                })();

                // sectors ≈ ceil(2π · sinh(mid) / arc), saturating at MAX_SECTORS.
                let sectors = (|| {
                    let _ = mid.try_cosh().ok()?;
                    let circ = two_pi.try_mul(mid.sinh()).ok()?;
                    let ideal = circ.try_div(arc).ok()?;
                    let raw = ideal.raw();
                    let int_part = raw >> 64;
                    let frac_part = raw & ((1i128 << 64) - 1);
                    let ceil = int_part + i128::from(frac_part != 0);
                    Some(ceil.clamp(1, MAX_SECTORS as i128) as i64)
                })()
                .unwrap_or(MAX_SECTORS);

                Band { trig, sectors }
            })
            .collect();

        let band_states = (0..MAX_BANDS)
            .map(|_| RwLock::new(BandState::default()))
            .collect();
        let band_loads = (0..MAX_BANDS).map(|_| AtomicUsize::new(0)).collect();

        Self {
            thresholds,
            bands,
            band_states,
            band_loads,
            node_cell: DashMap::new(),
            band_width: w,
            arc,
        }
    }

    /// Band width and target arc this index was built with.
    pub fn parameters(&self) -> (FixedPoint, FixedPoint) {
        (self.band_width, self.arc)
    }

    /// Live node count.
    pub fn len(&self) -> usize {
        self.node_cell.len()
    }

    /// Whether the index holds no nodes.
    pub fn is_empty(&self) -> bool {
        self.node_cell.is_empty()
    }

    /// Number of materialised cells — occupancy diagnostics.
    pub fn cell_count(&self) -> usize {
        self.band_states
            .iter()
            .map(|b| b.read().unwrap_or_else(|e| e.into_inner()).sectors.len())
            .sum()
    }

    /// The cell a point belongs to. Comparisons and one division; no
    /// transcendental and no floating point.
    pub fn cell_of(&self, point: &HyperbolicPoint) -> CellId {
        let norm_sq = planar_norm_sq(point);
        let band = self.band_of(norm_sq);
        let sectors = self.bands[band as usize].sectors;
        CellId {
            band,
            sector: self.sector_of(point, sectors),
        }
    }

    fn band_of(&self, norm_sq: FixedPoint) -> i32 {
        // `partition_point` over the threshold table; the last band absorbs
        // anything at or beyond the representable radius.
        let idx = self.thresholds.partition_point(|t| *t <= norm_sq);
        (idx.max(1) - 1).min(MAX_BANDS - 1) as i32
    }

    fn sector_of(&self, point: &HyperbolicPoint, sectors: i64) -> i64 {
        let (x, y) = planar_xy(point);
        let pseudo = pseudo_angle(x, y);
        sector_from_pseudo(pseudo, sectors)
    }

    /// Register a node. Re-registering an id updates its stored point and moves
    /// it to its new cell if needed.
    pub fn insert(&self, unique_id: &str, point: &HyperbolicPoint) {
        let cell = self.cell_of(point);
        let cached = CachedNormPoint::new(point.clone());

        match self.node_cell.entry(unique_id.to_string()) {
            DashEntry::Occupied(mut occ) => {
                let previous = *occ.get();
                if previous == cell {
                    // Same cell: still update the stored coordinates in case
                    // the node moved within the cell.
                    let mut state = self.band_states[cell.band as usize]
                        .write()
                        .unwrap_or_else(|e| e.into_inner());
                    if let Some(members) = state.sectors.get_mut(&cell.sector) {
                        if let Some(existing) =
                            members.iter_mut().find(|e| e.unique_id == unique_id)
                        {
                            existing.point = cached;
                            return;
                        }
                        members.push(CellEntry {
                            unique_id: unique_id.to_string(),
                            point: cached,
                        });
                    } else {
                        state.sectors.insert(
                            cell.sector,
                            vec![CellEntry {
                                unique_id: unique_id.to_string(),
                                point: cached,
                            }],
                        );
                    }
                    return;
                }
                self.detach_from_band(unique_id, previous);
                self.attach_to_band(unique_id, cell, cached);
                *occ.get_mut() = cell;
            }
            DashEntry::Vacant(vac) => {
                self.attach_to_band(unique_id, cell, cached);
                vac.insert(cell);
            }
        }
    }

    /// Drop a node.
    pub fn remove(&self, unique_id: &str) {
        if let DashEntry::Occupied(occ) = self.node_cell.entry(unique_id.to_string()) {
            let cell = *occ.get();
            self.detach_from_band(unique_id, cell);
            occ.remove();
        }
    }

    fn attach_to_band(&self, unique_id: &str, cell: CellId, point: CachedNormPoint) {
        let band_idx = cell.band as usize;
        let mut state = self.band_states[band_idx]
            .write()
            .unwrap_or_else(|e| e.into_inner());
        state
            .sectors
            .entry(cell.sector)
            .or_default()
            .push(CellEntry {
                unique_id: unique_id.to_string(),
                point,
            });
        self.band_loads[band_idx].fetch_add(1, Ordering::Release);
    }

    fn detach_from_band(&self, unique_id: &str, cell: CellId) {
        let band_idx = cell.band as usize;
        let mut state = self.band_states[band_idx]
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let mut removed = 0usize;
        let mut emptied = false;
        if let Some(members) = state.sectors.get_mut(&cell.sector) {
            let before = members.len();
            members.retain(|e| e.unique_id != unique_id);
            removed = before - members.len();
            emptied = members.is_empty();
        }
        if emptied {
            state.sectors.remove(&cell.sector);
        }
        if removed > 0 {
            self.band_loads[band_idx].fetch_sub(removed, Ordering::Release);
        }
    }

    /// The k nearest nodes to `query`, ascending by `(distance, unique_id)`.
    pub fn knn(&self, query: &HyperbolicPoint, k: usize) -> Vec<(String, FixedPoint)> {
        if k == 0 {
            return Vec::new();
        }
        let probe = CachedNormPoint::new(query.clone());
        let mut best: Vec<(FixedPoint, String)> = Vec::with_capacity(k + 1);
        // Threshold in cosh space, matching the bounds. `None` until k found
        // (or if the k-th distance saturates and cannot express a cosh ceiling).
        let ceiling = std::cell::Cell::new(None::<FixedPoint>);

        self.expand(
            query,
            |members| {
                // Snapshot the current k-th worst BEFORE iterating the cell,
                // while `best` is guaranteed sorted (pushing mid-loop makes
                // `best` unsorted until after the loop).
                let cutoff = if best.len() == k {
                    Some((best[k - 1].0, best[k - 1].1.clone()))
                } else {
                    None
                };
                let mut changed = false;
                for entry in members {
                    // Rank in squared-ratio proxy space; the exact kernel is paid
                    // only for what survives into the result.
                    let score = HyperbolicMetric.proxy(&probe, &entry.point);
                    if let Some((worst_score, ref worst_id)) = cutoff {
                        if (score, entry.unique_id.as_str()) >= (worst_score, worst_id.as_str()) {
                            continue;
                        }
                    }
                    best.push((score, entry.unique_id.clone()));
                    changed = true;
                }
                if changed {
                    best.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                    best.dedup_by(|a, b| a.1 == b.1);
                    best.truncate(k);
                    if best.len() == k {
                        ceiling.set(cosh_from_proxy(best[k - 1].0));
                    }
                }
            },
            || ceiling.get(),
        );

        best.into_iter()
            .map(|(score, id)| (id, ratio_sq_to_distance(score)))
            .collect()
    }

    /// Every node within `radius` (hyperbolic) of `centre`.
    pub fn within_radius(
        &self,
        centre: &HyperbolicPoint,
        radius: FixedPoint,
    ) -> Vec<(String, FixedPoint)> {
        if radius < FixedPoint::from_int(0) {
            return Vec::new();
        }
        let probe = CachedNormPoint::new(centre.clone());
        // `radius` is caller-supplied and routinely means "everything" — horon
        // passes 1000. `cosh(1000)` is not representable in Q64.64, so ask for
        // the ceiling and accept that it may not exist: `None` means "no cell
        // can be ruled out". Degrades to a full scan, never to a wrong answer.
        let ceiling = radius.try_cosh().ok();
        let mut found: Vec<(String, FixedPoint)> = Vec::new();
        let limit = move || ceiling;
        self.expand(
            centre,
            |members| {
                for entry in members {
                    let distance = HyperbolicMetric.distance(&probe, &entry.point);
                    if distance <= radius {
                        found.push((entry.unique_id.clone(), distance));
                    }
                }
            },
            limit,
        );
        found.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        found
    }

    /// Walk cells outward from the query, calling `visit` on each occupied
    /// cell's slice that the bound cannot rule out.
    ///
    /// Bands are ordered by their radial lower bound `cosh(|r_q − nearest band
    /// edge|)`, which follows from `d ≥ |r_q − r_p|` through the origin. Within
    /// a band, occupied sectors are walked outward from the query's own; the
    /// monotone envelope breaks the loop once no further sector can beat the
    /// ceiling, while individual sectors use `continue`.
    fn expand<F, C>(&self, query: &HyperbolicPoint, mut visit: F, ceiling: C)
    where
        F: FnMut(&[CellEntry]),
        C: Fn() -> Option<FixedPoint>,
    {
        // Geometry is taken from the first two coordinates only. Structural
        // placement is provably planar, so for stored nodes this *is* the norm.
        // A caller may still hand `nearest` an off-plane query point; the plane
        // through the origin is totally geodesic, so projection onto it is
        // distance-decreasing and `d(q, p) >= d(proj(q), p)`. Bounding against
        // the projection therefore stays a valid lower bound on the true
        // distance, while scoring still uses every coordinate.
        let (qx, qy) = planar_xy(query);
        let norm_sq = qx * qx + qy * qy;
        let pseudo_q = pseudo_angle(qx, qy);

        let one = FixedPoint::from_int(1);
        let outside = one - norm_sq;

        // Past hyperbolic radius ~22.5 these no longer fit Q64.64 (sinh²r_q
        // leaves the ±9.2e18 range), and every outside-disk query lands there:
        // `ensure_in_disk` projects it to radius ~29. No bound is expressible,
        // so nothing can be ruled out: visit every occupied cell. Degrades to
        // a full scan, never to a wrong answer.
        let bounds = (|| {
            if outside <= FixedPoint::from_int(0) {
                return None;
            }
            let q_norm = norm_sq.sqrt();
            let cosh_q = (one + norm_sq).try_div(outside).ok()?;
            // sinh r_q = 2‖q‖/(1−‖q‖²), computed WITHOUT squaring `outside`.
            let sinh_q = (FixedPoint::from_int(2) * q_norm)
                .try_div(outside)
                .ok()?;
            // e^{r_q} = cosh r_q + sinh r_q = (1 + ‖q‖)² / (1 − ‖q‖²), strictly positive.
            let exp_q = cosh_q.try_add(sinh_q).ok()?;
            let sinh_q_sq = sinh_q.try_mul(sinh_q).ok()?;
            Some((exp_q, sinh_q, sinh_q_sq))
        })();

        let Some((exp_q, sinh_q, sinh_q_sq)) = bounds else {
            for band_idx in 0..MAX_BANDS {
                if self.band_loads[band_idx].load(Ordering::Acquire) == 0 {
                    continue;
                }
                let state = self.band_states[band_idx]
                    .read()
                    .unwrap_or_else(|e| e.into_inner());
                for members in state.sectors.values() {
                    visit(members);
                }
            }
            return;
        };

        // Occupied bands, ordered by radial bound then index (deterministic).
        let query_band = self.band_of(norm_sq) as usize;
        let mut order: Vec<(FixedPoint, usize)> = (0..MAX_BANDS)
            .filter(|&b| self.band_loads[b].load(Ordering::Acquire) > 0)
            .map(|b| (self.radial_bound(b, query_band, exp_q), b))
            .collect();
        order.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        for (radial, band_idx) in order {
            if let Some(limit) = ceiling() {
                if radial > limit {
                    break;
                }
            }
            let data = &self.bands[band_idx];
            let sectors = data.sectors;
            let centre = sector_from_pseudo(pseudo_q, sectors);

            let state = self.band_states[band_idx]
                .read()
                .unwrap_or_else(|e| e.into_inner());
            if state.sectors.is_empty() {
                continue;
            }

            // Occupied sectors only, ordered by circular distance from the
            // query's sector. The envelope bound grows monotonically with
            // offset so the first envelope failure ends the band; sector index
            // breaks ties deterministically.
            let mut candidates: Vec<(i64, i64)> = state
                .sectors
                .keys()
                .map(|&s| {
                    let raw = (s - centre).rem_euclid(sectors);
                    (raw.min(sectors - raw), s)
                })
                .collect();
            candidates.sort_unstable();

            for (offset, sector) in candidates {
                if let Some(limit) = ceiling() {
                    // Monotone envelope: smallest pseudo-angle gap any sector
                    // at this offset can have (exact integer floor, so never
                    // overestimates the gap).
                    let envelope_gap = FixedPoint::from_raw(
                        (((offset - 1).max(0) as i128) << 66) / (sectors as i128),
                    );
                    let envelope =
                        self.bound_for_gap(data, envelope_gap, exp_q, sinh_q, sinh_q_sq);
                    if envelope.exceeds(limit) {
                        break;
                    }
                    let bound =
                        self.cell_bound(data, sector, pseudo_q, exp_q, sinh_q, sinh_q_sq);
                    if bound.exceeds(limit) {
                        continue;
                    }
                }
                if let Some(members) = state.sectors.get(&sector) {
                    visit(members);
                }
            }
        }
    }

    /// `cosh` of the smallest possible distance from a query at `exp_q = e^{r_q}`
    /// to anything in `band` — from `d ≥ |r_q − r_p|`, so it needs no angle.
    ///
    /// Computed cancellation-free via `cosh(a − b) = ½(e^a/e^b + e^b/e^a)` so
    /// deep bands (r ≈ 18..21) never suffer `O(e^{2r})` subtraction cancellation.
    fn radial_bound(&self, band: usize, query_band: usize, exp_q: FixedPoint) -> FixedPoint {
        let one = FixedPoint::from_int(1);
        if band == query_band {
            return one;
        }
        let Some(trig) = self.bands[band].trig else {
            return one;
        };
        let exp_edge = if band > query_band {
            trig.exp_lo
        } else {
            trig.exp_hi
        };
        cosh_diff_from_exp(exp_q, exp_edge).unwrap_or(one)
    }

    /// Lower bound on `cosh d(query, cell)` in pure Q64.64 / `i128` arithmetic.
    ///
    /// Uses the cancellation-free hyperbolic law of cosines:
    /// `cosh d = cosh(r_q − r_p) + 2·sinh r_q·sinh r_p·sin²(Δθ/2)`.
    /// Minimized over `r_p ∈ [lo, hi]`; the interior minimum is returned
    /// **squared** as `1 + sinh²r_q · sin²Δθ` so no `sqrt` is taken.
    fn cell_bound(
        &self,
        data: &Band,
        sector: i64,
        pseudo_q: FixedPoint,
        exp_q: FixedPoint,
        sinh_q: FixedPoint,
        sinh_q_sq: FixedPoint,
    ) -> Bound {
        // Exact integer bounds on every pseudo-angle in `sector`:
        // a point lands in `sector` iff `sector <= (p_raw * sectors) >> 66 < sector + 1`,
        // so `lo = floor(sector * 4 / sectors)` <= p <= `ceil((sector + 1) * 4 / sectors) = hi`.
        let s = data.sectors as i128;
        let lo = FixedPoint::from_raw(((sector as i128) << 66) / s);
        let hi_num = ((sector + 1) as i128) << 66;
        let hi = FixedPoint::from_raw((hi_num + s - 1) / s);

        let four = FixedPoint::from_int(4);
        let circular = |a: FixedPoint, b: FixedPoint| {
            let d = (a - b).abs();
            let wrap = four - d;
            if d < wrap {
                d
            } else {
                wrap
            }
        };

        let gap = if pseudo_q >= lo && pseudo_q <= hi {
            FixedPoint::from_int(0)
        } else {
            let g_lo = circular(pseudo_q, lo);
            let g_hi = circular(pseudo_q, hi);
            if g_lo < g_hi {
                g_lo
            } else {
                g_hi
            }
        };

        self.bound_for_gap(data, gap, exp_q, sinh_q, sinh_q_sq)
    }

    /// Cancellation-free lower bound on `cosh d` for a given pseudo-angle gap.
    ///
    /// Evaluates `f(r) = cosh(r_q − r) + 2·sinh r_q·sinh r·sin²(Δθ/2)` and its
    /// derivative `f'(r) = sinh(r − r_q) + 2·sinh r_q·cosh r·sin²(Δθ/2)` —
    /// avoiding all `O(e^{r_q + r})` subtraction cancellation near depth 20.
    fn bound_for_gap(
        &self,
        data: &Band,
        gap: FixedPoint,
        exp_q: FixedPoint,
        sinh_q: FixedPoint,
        sinh_q_sq: FixedPoint,
    ) -> Bound {
        let Some(trig) = data.trig else {
            return Bound::Unbounded;
        };

        // The diamond pseudo-angle has dp/dθ = 1/(cos θ + sin θ)², whose exact
        // maximum is 1 (at θ = 0 and π/2), so Δθ ≥ Δp always.
        let pi = constants::pi();
        let delta_theta = if gap < pi { gap } else { pi };
        let half = constants::half();
        let two = FixedPoint::from_int(2);
        let zero = FixedPoint::from_int(0);

        let sin_half = (delta_theta * half).sin();
        let two_sin_half_sq = two * (sin_half * sin_half);

        // Helper: cancellation-free f(r_e) = cosh(r_q - r_e) + sinh_q * sinh_e * (2 sin²(Δθ/2))
        let eval_edge = |exp_e: FixedPoint, sinh_e: FixedPoint| -> Option<FixedPoint> {
            let base = cosh_diff_from_exp(exp_q, exp_e)?;
            let ang = sinh_q
                .try_mul(sinh_e)
                .ok()
                .and_then(|p| p.try_mul(two_sin_half_sq).ok())?;
            base.try_add(ang).ok()
        };

        // Helper: cancellation-free f'(r_e) = sinh(r_e - r_q) + sinh_q * cosh_e * (2 sin²(Δθ/2))
        let deriv_edge = |exp_e: FixedPoint, cosh_e: FixedPoint| -> Option<FixedPoint> {
            let base = sinh_diff_from_exp(exp_e, exp_q)?;
            let ang = sinh_q
                .try_mul(cosh_e)
                .ok()
                .and_then(|p| p.try_mul(two_sin_half_sq).ok())?;
            base.try_add(ang).ok()
        };

        // Because f(r) is strictly convex in r (f''(r) = f(r) >= 1):
        // - if f'(lo) >= 0, minimum on [lo, hi] is at r = lo;
        // - if f'(hi) <= 0, minimum on [lo, hi] is at r = hi;
        // - otherwise the global minimum lies strictly inside (lo, hi) and equals
        //   √(1 + sinh²r_q · sin²Δθ).
        let Some(d_lo) = deriv_edge(trig.exp_lo, trig.cosh_lo) else {
            return Bound::Unbounded;
        };
        if d_lo >= zero {
            return eval_edge(trig.exp_lo, trig.sinh_lo)
                .map(Bound::Plain)
                .unwrap_or(Bound::Unbounded);
        }

        let Some(d_hi) = deriv_edge(trig.exp_hi, trig.cosh_hi) else {
            return Bound::Unbounded;
        };
        if d_hi <= zero {
            return eval_edge(trig.exp_hi, trig.sinh_hi)
                .map(Bound::Plain)
                .unwrap_or(Bound::Unbounded);
        }

        // Interior minimum: √(1 + sinh²r_q · sin²Δθ), kept squared.
        let sin_dt = delta_theta.sin();
        let sin_sq = sin_dt * sin_dt;
        match sinh_q_sq.try_mul(sin_sq) {
            Ok(prod) => Bound::Squared(FixedPoint::from_int(1) + prod),
            Err(_) => Bound::Unbounded,
        }
    }
}

/// Cancellation-free `cosh(a − b) = ½(e^a/e^b + e^b/e^a)` from positive exponentials.
#[inline]
fn cosh_diff_from_exp(exp_a: FixedPoint, exp_b: FixedPoint) -> Option<FixedPoint> {
    let one = FixedPoint::from_int(1);
    let r1 = exp_a.try_div(exp_b).ok()?;
    let r2 = exp_b.try_div(exp_a).ok()?;
    let sum = r1.try_add(r2).ok()?;
    let val = sum * constants::half();
    Some(if val < one { one } else { val })
}

/// Cancellation-free `sinh(a − b) = ½(e^a/e^b − e^b/e^a)` from positive exponentials.
#[inline]
fn sinh_diff_from_exp(exp_a: FixedPoint, exp_b: FixedPoint) -> Option<FixedPoint> {
    let r1 = exp_a.try_div(exp_b).ok()?;
    let r2 = exp_b.try_div(exp_a).ok()?;
    let diff = r1.try_sub(r2).ok()?;
    Some(diff * constants::half())
}

/// A bound on `cosh d`, either directly, squared (the interior case, kept
/// squared so the query path never takes a `sqrt`), or unbounded (overflow:
/// cannot prune).
enum Bound {
    Plain(FixedPoint),
    Squared(FixedPoint),
    Unbounded,
}

impl Bound {
    /// Whether this bound rules out everything within `limit` (a `cosh d`).
    ///
    /// The squared case divides rather than squaring `limit` (`v / limit > limit`),
    /// avoiding Q64.64 overflow around hyperbolic radius 22.
    fn exceeds(&self, limit: FixedPoint) -> bool {
        match self {
            Bound::Plain(v) => *v > limit,
            Bound::Squared(v) => {
                if limit <= FixedPoint::from_int(0) {
                    false
                } else {
                    *v / limit > limit
                }
            }
            Bound::Unbounded => false,
        }
    }
}

/// Sector index for a pseudo-angle in `[0, 4)`, in exact `i128` arithmetic.
///
/// `pseudo` ∈ `[0, 4)` has raw value in `[0, 2^66)`; `sectors` ≤ `2^28`.
/// Their product fits in 94 bits (well within `i128`), and `>> 66` divides by
/// `4 · 2^64` with exact floor semantics — zero floats, zero division.
#[inline]
fn sector_from_pseudo(pseudo: FixedPoint, sectors: i64) -> i64 {
    let raw = pseudo.raw().max(0);
    let s = sectors as i128;
    let idx = (raw * s) >> 66;
    idx.rem_euclid(s) as i64
}

/// First two coordinates of a point, zero-padding if `dimension < 2`.
#[inline]
fn planar_xy(point: &HyperbolicPoint) -> (FixedPoint, FixedPoint) {
    let coords = point.coords();
    let zero = FixedPoint::from_int(0);
    let x = if !coords.is_empty() { coords[0] } else { zero };
    let y = if coords.len() > 1 { coords[1] } else { zero };
    (x, y)
}

/// Squared norm of a point's first two coordinates — the radius the cell
/// geometry works in. Equal to the full norm for every stored node, since
/// structural placement never leaves the plane.
#[inline]
fn planar_norm_sq(point: &HyperbolicPoint) -> FixedPoint {
    let (x, y) = planar_xy(point);
    x * x + y * y
}

/// Diamond pseudo-angle in `[0, 4)` — monotone in `atan2` at one division.
/// Not linear in θ; callers must use the exact max slope of 1 when converting
/// a pseudo-gap to an angular gap.
fn pseudo_angle(x: FixedPoint, y: FixedPoint) -> FixedPoint {
    let zero = FixedPoint::from_int(0);
    if x == zero && y == zero {
        return zero;
    }
    let one = FixedPoint::from_int(1);
    if y >= zero {
        if x >= zero {
            y / (x + y)
        } else {
            one - x / (y - x)
        }
    } else if x < zero {
        FixedPoint::from_int(2) - y / (-x - y)
    } else {
        FixedPoint::from_int(3) + x / (x - y)
    }
}

/// `cosh d` from a squared Möbius ratio `s = tanh²(d/2)`: `(1 + s)/(1 − s)`.
///
/// Returns `None` when `s >= 1` or the quotient leaves Q64.64 — meaning the
/// distance has saturated and cannot serve as a pruning ceiling (prune nothing
/// rather than pruning on a bogus bound).
fn cosh_from_proxy(s: FixedPoint) -> Option<FixedPoint> {
    let one = FixedPoint::from_int(1);
    let denominator = one - s;
    if denominator <= FixedPoint::from_int(0) {
        return None;
    }
    (one + s).try_div(denominator).ok()
}

/// Exact distance from a squared ratio: `d = 2·atanh(√s)`.
fn ratio_sq_to_distance(s: FixedPoint) -> FixedPoint {
    crate::hyperbolic_geometry::ratio_to_distance(s.sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point(x: f64, y: f64) -> HyperbolicPoint {
        HyperbolicPoint::from_slice(&[FixedPoint::from_f64(x), FixedPoint::from_f64(y)])
    }

    fn populated() -> (CellIndex, Vec<(String, HyperbolicPoint)>) {
        let index = CellIndex::default();
        let mut nodes = Vec::new();
        for i in 0..400 {
            let radius = 0.05 + 0.9 * ((i % 20) as f64) / 20.0;
            let angle = 0.37 * i as f64;
            let p = point(radius * angle.cos(), radius * angle.sin());
            let id = format!("n{i}");
            index.insert(&id, &p);
            nodes.push((id, p));
        }
        (index, nodes)
    }

    fn brute_force(
        nodes: &[(String, HyperbolicPoint)],
        q: &HyperbolicPoint,
        k: usize,
    ) -> Vec<String> {
        let mut all: Vec<(FixedPoint, String)> = nodes
            .iter()
            .map(|(id, p)| (q.hyperbolic_distance(p), id.clone()))
            .collect();
        all.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        all.into_iter().take(k).map(|(_, id)| id).collect()
    }

    #[test]
    fn cell_assignment_is_stable_and_reproducible() {
        let index = CellIndex::default();
        let p = point(0.3, -0.4);
        assert_eq!(index.cell_of(&p), index.cell_of(&p));
        assert_eq!(index.parameters(), (constants::half(), constants::half()));
    }

    #[test]
    fn a_node_is_its_own_nearest_neighbour() {
        let (index, nodes) = populated();
        for (id, p) in &nodes {
            let got = index.knn(p, 1);
            assert_eq!(&got[0].0, id, "{id} did not find itself");
        }
    }

    #[test]
    fn matches_brute_force_for_k_greater_than_one() {
        let (index, nodes) = populated();
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut rand = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for k in [1usize, 5, 20] {
            for _ in 0..40 {
                let r = rand().sqrt() * 0.95;
                let a = rand() * std::f64::consts::TAU;
                let q = point(r * a.cos(), r * a.sin());
                let got: Vec<String> = index.knn(&q, k).into_iter().map(|(id, _)| id).collect();
                let want = brute_force(&nodes, &q, k);
                assert_eq!(got, want, "k={k} disagreed with brute force");
            }
        }
    }

    #[test]
    fn within_radius_matches_brute_force() {
        let (index, nodes) = populated();
        let q = point(0.2, 0.1);
        for r in [0.5f64, 1.3, 2.7] {
            let radius = FixedPoint::from_f64(r);
            let mut got: Vec<String> = index
                .within_radius(&q, radius)
                .into_iter()
                .map(|(id, _)| id)
                .collect();
            let mut want: Vec<String> = nodes
                .iter()
                .filter(|(_, p)| q.hyperbolic_distance(p) <= radius)
                .map(|(id, _)| id.clone())
                .collect();
            got.sort();
            want.sort();
            assert_eq!(got, want, "radius {r} disagreed with brute force");
        }
    }

    #[test]
    fn concurrent_insert_query_and_remove_stay_coherent() {
        use std::sync::Arc;
        use std::thread;

        const THREADS: usize = 8;
        const PER_THREAD: usize = 200;

        fn site(t: usize, i: usize) -> HyperbolicPoint {
            let radius = 0.05 + 0.9 * (((t * 7 + i) % 20) as f64) / 20.0;
            let angle = 0.37 * (i as f64) + 0.11 * (t as f64);
            point(radius * angle.cos(), radius * angle.sin())
        }

        let index = Arc::new(CellIndex::default());

        let mut handles = Vec::new();
        for t in 0..THREADS {
            let idx = Arc::clone(&index);
            handles.push(thread::spawn(move || {
                for i in 0..PER_THREAD {
                    idx.insert(&format!("t{t}n{i}"), &site(t, i));
                }
            }));
        }
        for h in handles {
            h.join().expect("insert thread panicked");
        }
        assert_eq!(
            index.len(),
            THREADS * PER_THREAD,
            "concurrent inserts lost or duplicated nodes",
        );

        let mut handles = Vec::new();
        for t in 0..THREADS {
            let idx = Arc::clone(&index);
            handles.push(thread::spawn(move || -> usize {
                let mut seen = 0usize;
                if t % 2 == 0 {
                    for i in (1..PER_THREAD).step_by(2) {
                        idx.remove(&format!("t{t}n{i}"));
                    }
                    for i in (1..PER_THREAD).step_by(2) {
                        idx.insert(&format!("t{t}n{i}"), &site(t, i));
                    }
                } else {
                    for i in 0..PER_THREAD {
                        let q = site(t, i);
                        for (id, _) in idx.knn(&q, 5) {
                            assert!(
                                id.starts_with('t') && id.contains('n'),
                                "query returned an id that was never inserted: {id}",
                            );
                            seen += 1;
                        }
                        let r = FixedPoint::from_f64(0.5);
                        for (id, _) in idx.within_radius(&q, r) {
                            assert!(
                                id.starts_with('t'),
                                "radius query returned a foreign id: {id}",
                            );
                        }
                    }
                }
                seen
            }));
        }
        let seen: usize = handles
            .into_iter()
            .map(|h| h.join().expect("worker thread panicked"))
            .sum();
        assert!(seen > 0, "readers observed nothing at all");

        assert_eq!(
            index.len(),
            THREADS * PER_THREAD,
            "churn under contention changed the population",
        );

        for t in 0..THREADS {
            for i in (0..PER_THREAD).step_by(37) {
                let q = site(t, i);
                let hit = index.knn(&q, 1);
                assert!(!hit.is_empty(), "t{t}n{i} vanished from the index");
                assert_eq!(
                    hit[0].1,
                    FixedPoint::from_int(0),
                    "querying at a node's own position must return distance 0",
                );
            }
        }
    }

    /// Regression for the `detach` TOCTOU race: hammer a single cell with
    /// concurrent inserts and removals of distinct ids so the cell repeatedly
    /// empties and refills. Every surviving id must stay visible to queries.
    #[test]
    fn concurrent_same_cell_churn_never_loses_survivors() {
        use std::sync::Arc;
        use std::thread;

        let index = Arc::new(CellIndex::default());
        let p = point(0.3, 0.2);

        const THREADS: usize = 8;
        const ROUNDS: usize = 200;

        let mut handles = Vec::new();
        for t in 0..THREADS {
            let idx = Arc::clone(&index);
            let pt = p.clone();
            handles.push(thread::spawn(move || {
                for r in 0..ROUNDS {
                    let transient = format!("t{t}_r{r}");
                    idx.insert(&transient, &pt);
                    idx.remove(&transient);
                }
                idx.insert(&format!("survivor_{t}"), &pt);
            }));
        }
        for h in handles {
            h.join().expect("thread panicked");
        }

        assert_eq!(index.len(), THREADS);
        let found: Vec<String> = index.knn(&p, THREADS + 2).into_iter().map(|(id, _)| id).collect();
        assert_eq!(found.len(), THREADS, "some same-cell survivors vanished: {found:?}");
    }

    #[test]
    fn a_radius_too_large_for_cosh_returns_everything() {
        let (index, nodes) = populated();
        let q = point(0.2, 0.1);
        for r in [30, 100, 1_000, 100_000] {
            let got = index.within_radius(&q, FixedPoint::from_int(r));
            assert_eq!(
                got.len(),
                nodes.len(),
                "radius {r} should sweep the whole index",
            );
        }
    }

    #[test]
    fn removal_takes_a_node_out_of_results() {
        let (index, nodes) = populated();
        let (victim, at) = nodes[17].clone();
        assert_eq!(index.knn(&at, 1)[0].0, victim);
        index.remove(&victim);
        assert_eq!(index.len(), nodes.len() - 1);
        let ids: Vec<String> = index.knn(&at, 5).into_iter().map(|(id, _)| id).collect();
        assert!(!ids.contains(&victim), "removed node came back: {ids:?}");
    }

    #[test]
    fn reinsert_moves_a_node_between_cells() {
        let index = CellIndex::default();
        let start = point(0.1, 0.1);
        let end = point(-0.8, 0.2);
        index.insert("drifter", &start);
        let first = index.cell_of(&start);
        index.insert("drifter", &end);
        assert_ne!(first, index.cell_of(&end));
        assert_eq!(index.len(), 1, "moving a node must not duplicate it");
        assert_eq!(index.knn(&end, 1)[0].0, "drifter");
    }

    /// Re-inserting an id at a shifted point inside the *same* cell must update
    /// its stored coordinates rather than keeping the old ones.
    #[test]
    fn reinsert_within_same_cell_updates_coordinates() {
        let index = CellIndex::default();
        let p1 = point(0.10, 0.10);
        let p2 = point(0.11, 0.10);
        assert_eq!(index.cell_of(&p1), index.cell_of(&p2));

        index.insert("mover", &p1);
        index.insert("mover", &p2);
        assert_eq!(index.len(), 1);
        let (id, dist) = index.knn(&p2, 1).into_iter().next().unwrap();
        assert_eq!(id, "mover");
        assert_eq!(dist, FixedPoint::from_int(0), "stored point was not updated");
    }

    /// A 1-D point must not panic in planar projection.
    #[test]
    fn one_dimensional_points_do_not_panic() {
        let index = CellIndex::default();
        let p = HyperbolicPoint::from_slice(&[FixedPoint::from_f64(0.4)]);
        index.insert("p1d", &p);
        let got = index.knn(&p, 1);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].0, "p1d");
        assert_eq!(got[0].1, FixedPoint::from_int(0));
    }

    /// Saturated proxy scores (s >= 1) must disable pruning (`None`) rather
    /// than returning a bogus small cosh ceiling.
    #[test]
    fn cosh_from_proxy_returns_none_at_saturation() {
        assert!(cosh_from_proxy(FixedPoint::from_int(1)).is_none());
        assert!(cosh_from_proxy(FixedPoint::from_int(2)).is_none());
        assert!(cosh_from_proxy(FixedPoint::from_int(0)) == Some(FixedPoint::from_int(1)));
    }

    #[test]
    fn off_plane_queries_stay_exact() {
        let index = CellIndex::default();
        let mut nodes = Vec::new();
        for i in 0..400 {
            let radius = 0.05 + 0.9 * ((i % 20) as f64) / 20.0;
            let angle = 0.37 * i as f64;
            let p = HyperbolicPoint::from_slice(&[
                FixedPoint::from_f64(radius * angle.cos()),
                FixedPoint::from_f64(radius * angle.sin()),
                FixedPoint::from_int(0),
            ]);
            let id = format!("n{i}");
            index.insert(&id, &p);
            nodes.push((id, p));
        }
        for (dx, dy, dz) in [(0.2, -0.1, 0.3), (-0.5, 0.25, 0.15), (0.0, 0.0, 0.6)] {
            let q = HyperbolicPoint::from_slice(&[
                FixedPoint::from_f64(dx),
                FixedPoint::from_f64(dy),
                FixedPoint::from_f64(dz),
            ]);
            let got: Vec<String> = index.knn(&q, 5).into_iter().map(|(id, _)| id).collect();
            let want = brute_force(&nodes, &q, 5);
            assert_eq!(got, want, "off-plane query ({dx},{dy},{dz}) was not exact");
        }
    }

    #[test]
    fn every_cell_bound_is_a_true_lower_bound() {
        let (index, nodes) = populated();
        let mut state: u64 = 0x243F_6A88_85A3_08D3;
        let mut rand = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };

        const DEEP_NORMS: [f64; 3] = [1.0 - 2.5e-7, 1.0 - 1e-5, 1.0 - 1e-3];
        for (i, depth_norm) in DEEP_NORMS.iter().enumerate() {
            let angle = 0.9 * i as f64;
            index.insert(
                &format!("deep{i}"),
                &point(depth_norm * angle.cos(), depth_norm * angle.sin()),
            );
        }
        let nodes: Vec<(String, HyperbolicPoint)> = nodes
            .into_iter()
            .chain((0..3).map(|i| {
                let angle = 0.9 * i as f64;
                let n = DEEP_NORMS[i];
                (format!("deep{i}"), point(n * angle.cos(), n * angle.sin()))
            }))
            .collect();

        let one = FixedPoint::from_int(1);
        let two = FixedPoint::from_int(2);
        let mut checked = 0usize;
        let mut saturated = 0usize;
        for round in 0..120 {
            let r = if round % 4 == 0 {
                1.0 - 2.5e-7 * (1.0 + rand())
            } else {
                rand().sqrt() * 0.96
            };
            let a = rand() * std::f64::consts::TAU;
            let q = point(r * a.cos(), r * a.sin());

            let (qx, qy) = planar_xy(&q);
            let norm_sq = qx * qx + qy * qy;
            let outside = one - norm_sq;
            let cosh_q = (one + norm_sq) / outside;
            // Same first-power formula as `expand`: avoids squaring `outside`.
            let sinh_q = (two * norm_sq.sqrt()) / outside;
            let exp_q = cosh_q + sinh_q;
            let sinh_q_sq = sinh_q * sinh_q;
            let pseudo_q = pseudo_angle(qx, qy);

            for band_idx in 0..MAX_BANDS {
                let band_state = index.band_states[band_idx].read().unwrap();
                let data = &index.bands[band_idx];
                for (&sector, members) in &band_state.sectors {
                    let bound =
                        index.cell_bound(data, sector, pseudo_q, exp_q, sinh_q, sinh_q_sq);
                    for entry in members {
                        let actual = &nodes
                            .iter()
                            .find(|(n, _)| *n == entry.unique_id)
                            .expect("indexed node must exist in the fixture")
                            .1;
                        let d = q.hyperbolic_distance(actual);
                        let cosh_d = d.cosh();
                        if d > FixedPoint::from_int(27) {
                            saturated += 1;
                            continue;
                        }
                        checked += 1;
                        let holds = match bound {
                            Bound::Plain(v) => cosh_d >= v,
                            Bound::Squared(v) => cosh_d >= v / cosh_d,
                            Bound::Unbounded => true,
                        };
                        assert!(
                            holds,
                            "cell ({band_idx}, {sector}) claimed a bound that exceeds a member's \
                             true distance (cosh d = {})",
                            cosh_d.to_f64()
                        );
                    }
                }
            }
        }
        assert!(checked > 10_000, "too few (query, point) pairs checked: {checked}");
        assert!(
            saturated * 4 < checked,
            "{saturated} of {} pairs saturated the distance kernel",
            saturated + checked
        );
    }

    #[test]
    fn occupancy_is_spread_not_concentrated() {
        let (index, nodes) = populated();
        assert!(
            index.cell_count() > nodes.len() / 20,
            "cells {} for {} nodes — occupancy collapsed",
            index.cell_count(),
            nodes.len()
        );
    }
}
