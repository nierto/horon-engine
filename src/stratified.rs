//! Two-stage stratified geometric query engine with deterministic Q64.64
//! asymmetric weighted shortfall quasimetric, Pareto non-dominated frontier,
//! and replayable SHA3-256 query receipts.
//!
//! ## Why Two Stages?
//!
//! Real routing and multi-objective selection queries (e.g. zero-trust AI
//! inference nodes, agent tool providers, financial settlement routes) span
//! two mathematically incompatible spaces:
//!
//! 1. **Stage 1 — Exact Categorical Partitions (Discrete Space)**: Unordered
//!    enums (`region`, `tee`, `model_family`, `protocol`, `tenant`) have no
//!    meaningful Euclidean geometry. Filtering them as exact metadata
//!    predicates preserves discrete invariants without geometric distortion.
//! 2. **Stage 2 — Asymmetric Weighted Shortfall Quasimetric (Continuous Q64.64)**:
//!    Continuous SLA dimensions (`vram >= 80`, `p99_latency <= 50`,
//!    `cost <= 0.02`, `uptime >= 99.9`) are **asymmetric**, not symmetric
//!    Euclidean distances: exceeding a floor or beating a ceiling incurs
//!    **zero** shortfall penalty (and can optionally break ties by headroom).
//!
//! Every arithmetic operation uses [`g_math::fixed_point::Q64_64`] with zero
//! floating-point instructions, and every query result carries a canonical
//! SHA3-256 [`QueryReceipt`] binding `(query_spec, candidate_set, ranked_output)`
//! so independent nodes on `x86_64`, `aarch64`, or `wasm32` can replay the
//! query against the same snapshot and verify bit-identical receipts.

use std::collections::HashMap;

use g_math::fixed_point::Q64_64 as FixedPoint;
use sha3::{Digest, Sha3_256};

use crate::store::{Store, StoreError};

/// Stage-1 exact categorical predicate evaluated against a node's metadata map.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MetaPredicate {
    /// Metadata key must exist and equal `value`.
    Eq {
        /// Metadata key name.
        key: String,
        /// Required exact value.
        value: String,
    },
    /// Metadata key must either be absent or not equal `value`.
    NotEq {
        /// Metadata key name.
        key: String,
        /// Forbidden value.
        value: String,
    },
    /// Metadata key must exist and match at least one entry in `values`.
    In {
        /// Metadata key name.
        key: String,
        /// Allowed exact values.
        values: Vec<String>,
    },
    /// Metadata key must exist and start with `prefix`.
    Prefix {
        /// Metadata key name.
        key: String,
        /// Required value prefix.
        prefix: String,
    },
    /// Metadata key must be present (any value).
    Present {
        /// Metadata key name.
        key: String,
    },
}

impl MetaPredicate {
    /// Require `meta[key] == value`.
    pub fn eq(key: impl Into<String>, value: impl Into<String>) -> Self {
        Self::Eq {
            key: key.into(),
            value: value.into(),
        }
    }

    /// Require `meta[key] != value` (or absent).
    pub fn not_eq(key: impl Into<String>, value: impl Into<String>) -> Self {
        Self::NotEq {
            key: key.into(),
            value: value.into(),
        }
    }

    /// Require `meta[key]` to be one of `values`.
    pub fn one_of<I, S>(key: impl Into<String>, values: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self::In {
            key: key.into(),
            values: values.into_iter().map(Into::into).collect(),
        }
    }

    /// Require `meta[key]` to start with `prefix`.
    pub fn prefix(key: impl Into<String>, prefix: impl Into<String>) -> Self {
        Self::Prefix {
            key: key.into(),
            prefix: prefix.into(),
        }
    }

    /// Require `key` to exist in the node's metadata.
    pub fn present(key: impl Into<String>) -> Self {
        Self::Present { key: key.into() }
    }

    /// Evaluate this predicate against a node's metadata map.
    pub fn matches(&self, meta: &HashMap<String, String>) -> bool {
        match self {
            Self::Eq { key, value } => meta.get(key).is_some_and(|v| v == value),
            Self::NotEq { key, value } => meta.get(key).is_none_or(|v| v != value),
            Self::In { key, values } => meta.get(key).is_some_and(|v| values.iter().any(|a| a == v)),
            Self::Prefix { key, prefix } => meta.get(key).is_some_and(|v| v.starts_with(prefix)),
            Self::Present { key } => meta.contains_key(key),
        }
    }

    fn hash_canonical(&self, h: &mut Sha3_256) {
        match self {
            Self::Eq { key, value } => {
                h.update([0x01]);
                hash_str(h, key);
                hash_str(h, value);
            }
            Self::NotEq { key, value } => {
                h.update([0x02]);
                hash_str(h, key);
                hash_str(h, value);
            }
            Self::In { key, values } => {
                h.update([0x03]);
                hash_str(h, key);
                h.update((values.len() as u32).to_le_bytes());
                for v in values {
                    hash_str(h, v);
                }
            }
            Self::Prefix { key, prefix } => {
                h.update([0x04]);
                hash_str(h, key);
                hash_str(h, prefix);
            }
            Self::Present { key } => {
                h.update([0x05]);
                hash_str(h, key);
            }
        }
    }
}

/// Direction of a continuous semantic SLA objective.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObjectiveDirection {
    /// Floor requirement (`value >= target`): shortfall is `max(0, target - value)`,
    /// headroom is `max(0, value - target)`.
    AtLeast,
    /// Ceiling requirement (`value <= target`): shortfall is `max(0, value - target)`,
    /// headroom is `max(0, target - value)`.
    AtMost,
    /// Two-sided target (`value == target`): shortfall is `|value - target|`,
    /// headroom is `0`.
    Exact,
}

impl ObjectiveDirection {
    fn tag(self) -> u8 {
        match self {
            Self::AtLeast => 0x01,
            Self::AtMost => 0x02,
            Self::Exact => 0x03,
        }
    }
}

/// Norm used to aggregate per-axis weighted shortfalls into a scalar score.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AggregationNorm {
    /// Weighted sum $\sum_j w_j \cdot s_j$ (default; linear, interpretable, overflow-resistant).
    #[default]
    L1,
    /// Weighted Euclidean norm $\sqrt{\sum_j (w_j \cdot s_j)^2}$ via Q64.64 `sqrt`.
    L2,
    /// Weighted Chebyshev norm $\max_j (w_j \cdot s_j)$ (worst-axis SLA bound).
    Chebyshev,
}

impl AggregationNorm {
    fn tag(self) -> u8 {
        match self {
            Self::L1 => 0x01,
            Self::L2 => 0x02,
            Self::Chebyshev => 0x03,
        }
    }
}

/// A single continuous semantic dimension objective in Stage 2.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AxisObjective {
    /// Dimension index in the node's semantic coordinate vector (each dim = 16-byte Q64.64).
    pub dim: usize,
    /// Asymmetric floor (`AtLeast`), ceiling (`AtMost`), or two-sided (`Exact`).
    pub direction: ObjectiveDirection,
    /// Target threshold in Q64.64 fixed point.
    pub target: FixedPoint,
    /// Non-negative weight scaling this axis's shortfall (and headroom tie-breaker).
    pub weight: FixedPoint,
    /// Optional hard maximum unweighted shortfall; candidates violating this cap
    /// are excluded from the ranked output.
    pub hard_cap: Option<FixedPoint>,
}

impl AxisObjective {
    /// Floor objective: candidate should have `coord[dim] >= target`.
    pub fn at_least(dim: usize, target: FixedPoint, weight: FixedPoint) -> Self {
        Self {
            dim,
            direction: ObjectiveDirection::AtLeast,
            target,
            weight,
            hard_cap: None,
        }
    }

    /// Ceiling objective: candidate should have `coord[dim] <= target`.
    pub fn at_most(dim: usize, target: FixedPoint, weight: FixedPoint) -> Self {
        Self {
            dim,
            direction: ObjectiveDirection::AtMost,
            target,
            weight,
            hard_cap: None,
        }
    }

    /// Exact-target objective: candidate should have `coord[dim] == target`.
    pub fn exact(dim: usize, target: FixedPoint, weight: FixedPoint) -> Self {
        Self {
            dim,
            direction: ObjectiveDirection::Exact,
            target,
            weight,
            hard_cap: None,
        }
    }

    /// Attach a hard maximum unweighted shortfall ceiling; candidates exceeding
    /// `cap` on this axis are disqualified.
    pub fn with_hard_cap(mut self, cap: FixedPoint) -> Self {
        self.hard_cap = Some(cap);
        self
    }

    /// Evaluate `(raw_shortfall, raw_headroom)` for an observed coordinate value.
    #[inline]
    pub fn evaluate(&self, value: FixedPoint) -> (FixedPoint, FixedPoint) {
        let zero = FixedPoint::from_int(0);
        match self.direction {
            ObjectiveDirection::AtLeast => {
                if value < self.target {
                    (self.target - value, zero)
                } else {
                    (zero, value - self.target)
                }
            }
            ObjectiveDirection::AtMost => {
                if value > self.target {
                    (value - self.target, zero)
                } else {
                    (zero, self.target - value)
                }
            }
            ObjectiveDirection::Exact => {
                let diff = if value >= self.target {
                    value - self.target
                } else {
                    self.target - value
                };
                (diff, zero)
            }
        }
    }

    fn hash_canonical(&self, h: &mut Sha3_256) {
        h.update((self.dim as u64).to_le_bytes());
        h.update([self.direction.tag()]);
        h.update(self.target.raw().to_le_bytes());
        h.update(self.weight.raw().to_le_bytes());
        match self.hard_cap {
            Some(cap) => {
                h.update([1]);
                h.update(cap.raw().to_le_bytes());
            }
            None => h.update([0]),
        }
    }
}

/// Two-stage stratified geometric query specification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StratifiedQuery {
    /// Optional hierarchical subtree prefix (defaults to `"/"`).
    pub prefix: String,
    /// Stage-1 exact categorical metadata predicates (logical AND).
    pub predicates: Vec<MetaPredicate>,
    /// Stage-2 continuous Q64.64 asymmetric shortfall objectives.
    pub objectives: Vec<AxisObjective>,
    /// Norm combining weighted per-axis shortfalls into the ranking score.
    pub norm: AggregationNorm,
    /// When `true` (default), ties on shortfall score (notably candidates with
    /// `score == 0` satisfying all SLAs) are broken by higher weighted headroom
    /// before canonical key order.
    pub prefer_headroom: bool,
    /// Maximum number of ranked results to return (`None` = return all matching).
    pub limit: Option<usize>,
}

impl Default for StratifiedQuery {
    fn default() -> Self {
        Self::new()
    }
}

impl StratifiedQuery {
    /// Create a new query scoped to `"/"` with L1 shortfall norm and headroom tie-breaking.
    pub fn new() -> Self {
        Self {
            prefix: "/".to_string(),
            predicates: Vec::new(),
            objectives: Vec::new(),
            norm: AggregationNorm::L1,
            prefer_headroom: true,
            limit: None,
        }
    }

    /// Scope candidates to a hierarchical subtree prefix (e.g. `"/nodes/inference"`).
    pub fn prefix(mut self, prefix: impl Into<String>) -> Self {
        self.prefix = prefix.into();
        self
    }

    /// Add a Stage-1 exact categorical metadata predicate.
    pub fn filter(mut self, predicate: MetaPredicate) -> Self {
        self.predicates.push(predicate);
        self
    }

    /// Add a Stage-2 continuous Q64.64 axis objective.
    pub fn objective(mut self, objective: AxisObjective) -> Self {
        self.objectives.push(objective);
        self
    }

    /// Set the aggregation norm (`L1`, `L2`, or `Chebyshev`).
    pub fn norm(mut self, norm: AggregationNorm) -> Self {
        self.norm = norm;
        self
    }

    /// Control whether ties on shortfall score break by higher weighted headroom.
    pub fn prefer_headroom(mut self, prefer: bool) -> Self {
        self.prefer_headroom = prefer;
        self
    }

    /// Limit the number of returned ranked candidates.
    pub fn limit(mut self, k: usize) -> Self {
        self.limit = Some(k);
        self
    }

    fn validate(&self) -> Result<(), StoreError> {
        let zero = FixedPoint::from_int(0);
        for obj in &self.objectives {
            if obj.weight < zero {
                return Err(StoreError::InvalidOperation(format!(
                    "axis {} objective weight must be non-negative",
                    obj.dim
                )));
            }
            if let Some(cap) = obj.hard_cap {
                if cap < zero {
                    return Err(StoreError::InvalidOperation(format!(
                        "axis {} hard_cap must be non-negative",
                        obj.dim
                    )));
                }
            }
        }
        Ok(())
    }

    fn canonical_hash(&self) -> [u8; 32] {
        let mut h = Sha3_256::new();
        h.update(b"horon-stratified-query-v1:");
        hash_str(&mut h, &self.prefix);
        h.update((self.predicates.len() as u32).to_le_bytes());
        for p in &self.predicates {
            p.hash_canonical(&mut h);
        }
        h.update((self.objectives.len() as u32).to_le_bytes());
        for o in &self.objectives {
            o.hash_canonical(&mut h);
        }
        h.update([self.norm.tag()]);
        h.update([u8::from(self.prefer_headroom)]);
        match self.limit {
            Some(k) => {
                h.update([1]);
                h.update((k as u64).to_le_bytes());
            }
            None => h.update([0]),
        }
        h.finalize().into()
    }
}

/// A single candidate scored by [`Store::query_stratified`] or [`Store::pareto_frontier`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankedCandidate {
    /// Candidate node key in the store.
    pub key: String,
    /// Aggregated asymmetric shortfall score (`0` means every SLA objective was met).
    pub shortfall_score: FixedPoint,
    /// Weighted sum of favorable headroom across all objectives.
    pub headroom_score: FixedPoint,
    /// Per-objective unweighted shortfalls in query objective order.
    pub axis_shortfalls: Vec<FixedPoint>,
    /// Per-objective unweighted headrooms in query objective order.
    pub axis_headrooms: Vec<FixedPoint>,
}

impl RankedCandidate {
    /// Returns `true` if every axis objective had zero shortfall.
    pub fn satisfies_all(&self) -> bool {
        self.shortfall_score == FixedPoint::from_int(0)
            && self
                .axis_shortfalls
                .iter()
                .all(|&s| s == FixedPoint::from_int(0))
    }
}

/// Deterministic cryptographic receipt proving what query ran over which
/// exact Stage-1 candidate snapshot to produce the ranked output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueryReceipt {
    /// SHA3-256 of the canonical query specification.
    pub query_hash: [u8; 32],
    /// SHA3-256 of the canonical sorted Stage-1 surviving candidate set `(key, semantic_coords)`.
    pub candidate_set_hash: [u8; 32],
    /// SHA3-256 of the ranked result sequence `(key, shortfall, headroom, axis_shortfalls)`.
    pub result_hash: [u8; 32],
    /// Final SHA3-256 receipt digest binding `query_hash || candidate_set_hash || result_hash`.
    pub receipt_digest: [u8; 32],
    /// Total non-directory keys scanned under `prefix`.
    pub candidates_scanned: usize,
    /// Number of candidates passing all Stage-1 categorical predicates.
    pub candidates_passed_stage1: usize,
    /// Number of Stage-1 survivors also passing all optional `hard_cap` bounds.
    pub candidates_feasible: usize,
}

impl QueryReceipt {
    /// Lowercase hex encoding of [`Self::receipt_digest`].
    pub fn digest_hex(&self) -> String {
        hex::encode(self.receipt_digest)
    }
}

/// Complete output of [`Store::query_stratified`] or [`Store::pareto_frontier`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StratifiedQueryResponse {
    /// Deterministically ranked candidates (or Pareto non-dominated frontier).
    pub candidates: Vec<RankedCandidate>,
    /// Deterministic replayable SHA3-256 query receipt.
    pub receipt: QueryReceipt,
}

/// Decode Q64.64 dimension `dim` from raw little-endian semantic coordinate bytes.
#[inline]
fn decode_dim(raw: &[u8], dim: usize) -> Option<FixedPoint> {
    let off = dim.checked_mul(16)?;
    let slice = raw.get(off..off + 16)?;
    let arr: [u8; 16] = slice.try_into().ok()?;
    Some(FixedPoint::from_raw(i128::from_le_bytes(arr)))
}

fn hash_str(h: &mut Sha3_256, s: &str) {
    h.update((s.len() as u32).to_le_bytes());
    h.update(s.as_bytes());
}

fn eval_candidate(
    key: String,
    raw_sem: &[u8],
    query: &StratifiedQuery,
) -> Option<RankedCandidate> {
    let zero = FixedPoint::from_int(0);
    let mut axis_shortfalls = Vec::with_capacity(query.objectives.len());
    let mut axis_headrooms = Vec::with_capacity(query.objectives.len());
    let mut weighted_shortfalls = Vec::with_capacity(query.objectives.len());
    let mut headroom_sum = zero;

    for obj in &query.objectives {
        let val = decode_dim(raw_sem, obj.dim)?;
        let (sf, hr) = obj.evaluate(val);
        if let Some(cap) = obj.hard_cap {
            if sf > cap {
                return None;
            }
        }
        axis_shortfalls.push(sf);
        axis_headrooms.push(hr);
        weighted_shortfalls.push(sf * obj.weight);
        headroom_sum += hr * obj.weight;
    }

    let shortfall_score = match query.norm {
        AggregationNorm::L1 => {
            let mut sum = zero;
            for w in weighted_shortfalls {
                sum += w;
            }
            sum
        }
        AggregationNorm::L2 => {
            let mut sq = zero;
            for w in weighted_shortfalls {
                sq += w * w;
            }
            if sq == zero {
                zero
            } else {
                sq.sqrt()
            }
        }
        AggregationNorm::Chebyshev => {
            let mut max_w = zero;
            for w in weighted_shortfalls {
                if w > max_w {
                    max_w = w;
                }
            }
            max_w
        }
    };

    Some(RankedCandidate {
        key,
        shortfall_score,
        headroom_score: headroom_sum,
        axis_shortfalls,
        axis_headrooms,
    })
}

fn compare_candidates(a: &RankedCandidate, b: &RankedCandidate, prefer_headroom: bool) -> std::cmp::Ordering {
    a.shortfall_score
        .cmp(&b.shortfall_score)
        .then_with(|| {
            if prefer_headroom {
                // Higher headroom wins -> reverse comparison.
                b.headroom_score.cmp(&a.headroom_score)
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .then_with(|| a.key.cmp(&b.key))
}

/// Returns `true` iff candidate `a` Pareto-dominates `b`:
/// - On every objective axis `j`, `a` has `<=` shortfall than `b`, AND whenever
///   both have equal shortfall (`0`), `a` has `>=` headroom than `b`;
/// - On at least one objective axis, `a` is strictly better than `b`.
fn pareto_dominates(a: &RankedCandidate, b: &RankedCandidate) -> bool {
    let n = a.axis_shortfalls.len();
    if n == 0 || n != b.axis_shortfalls.len() {
        return false;
    }
    let mut strictly_better_any = false;
    for j in 0..n {
        let sa = a.axis_shortfalls[j];
        let sb = b.axis_shortfalls[j];
        if sa > sb {
            return false;
        }
        if sa < sb {
            strictly_better_any = true;
            continue;
        }
        // Equal shortfall on axis j: compare headroom (higher is better).
        let ha = a.axis_headrooms[j];
        let hb = b.axis_headrooms[j];
        if ha < hb {
            return false;
        }
        if ha > hb {
            strictly_better_any = true;
        }
    }
    strictly_better_any
}

fn collect_stage1_and_score<F>(
    store: &Store,
    query: &StratifiedQuery,
    mut allow_key: F,
) -> Result<(Vec<RankedCandidate>, [u8; 32], usize, usize), StoreError>
where
    F: FnMut(&str) -> bool,
{
    query.validate()?;

    let mut keys = store.list(&query.prefix)?;
    // Canonical sort so candidate-set hash and evaluation order are 100%
    // independent of DashMap shard iteration order.
    keys.sort();

    let mut candidates_scanned = 0usize;
    let mut stage1_survivors: Vec<(String, Vec<u8>)> = Vec::new();
    let max_dim_needed = query.objectives.iter().map(|o| o.dim).max();

    for key in keys {
        // Skip implicit auto-directories (unless the user explicitly wrote data/metadata on them).
        if store.is_auto_directory(&key) || !allow_key(&key) {
            continue;
        }
        candidates_scanned += 1;

        if !query.predicates.is_empty() {
            let meta = match store.get_meta(&key) {
                Ok(m) => m,
                Err(StoreError::NotFound(_)) => continue,
                Err(e) => return Err(e),
            };
            if !query.predicates.iter().all(|p| p.matches(&meta)) {
                continue;
            }
        }

        let raw_sem = match store.get_semantic(&key) {
            Ok(s) => s,
            Err(StoreError::NotFound(_)) => continue,
            Err(e) => return Err(e),
        };
        if let Some(max_d) = max_dim_needed {
            if raw_sem.len() < (max_d + 1) * 16 {
                continue;
            }
        }
        stage1_survivors.push((key, raw_sem));
    }

    let candidates_passed_stage1 = stage1_survivors.len();

    let mut cand_hasher = Sha3_256::new();
    cand_hasher.update(b"horon-stratified-candidates-v1:");
    cand_hasher.update((stage1_survivors.len() as u64).to_le_bytes());
    for (k, sem) in &stage1_survivors {
        hash_str(&mut cand_hasher, k);
        cand_hasher.update((sem.len() as u32).to_le_bytes());
        cand_hasher.update(sem);
    }
    let candidate_set_hash: [u8; 32] = cand_hasher.finalize().into();

    let mut scored = Vec::with_capacity(stage1_survivors.len());
    for (k, sem) in stage1_survivors {
        if let Some(rc) = eval_candidate(k, &sem, query) {
            scored.push(rc);
        }
    }

    Ok((scored, candidate_set_hash, candidates_scanned, candidates_passed_stage1))
}

fn finalize_receipt(
    mode_tag: &[u8],
    query: &StratifiedQuery,
    candidate_set_hash: [u8; 32],
    candidates_scanned: usize,
    candidates_passed_stage1: usize,
    candidates_feasible: usize,
    ranked: &[RankedCandidate],
) -> QueryReceipt {
    let query_hash = query.canonical_hash();

    let mut res_hasher = Sha3_256::new();
    res_hasher.update(mode_tag);
    res_hasher.update((ranked.len() as u64).to_le_bytes());
    for c in ranked {
        hash_str(&mut res_hasher, &c.key);
        res_hasher.update(c.shortfall_score.raw().to_le_bytes());
        res_hasher.update(c.headroom_score.raw().to_le_bytes());
        res_hasher.update((c.axis_shortfalls.len() as u32).to_le_bytes());
        for sf in &c.axis_shortfalls {
            res_hasher.update(sf.raw().to_le_bytes());
        }
    }
    let result_hash: [u8; 32] = res_hasher.finalize().into();

    let mut receipt_hasher = Sha3_256::new();
    receipt_hasher.update(b"horon-stratified-receipt-v1:");
    receipt_hasher.update(mode_tag);
    receipt_hasher.update(query_hash);
    receipt_hasher.update(candidate_set_hash);
    receipt_hasher.update(result_hash);
    let receipt_digest: [u8; 32] = receipt_hasher.finalize().into();

    QueryReceipt {
        query_hash,
        candidate_set_hash,
        result_hash,
        receipt_digest,
        candidates_scanned,
        candidates_passed_stage1,
        candidates_feasible,
    }
}

/// Execute a two-stage stratified asymmetric shortfall query directly on `store`.
pub(crate) fn execute_stratified_query<F>(
    store: &Store,
    query: &StratifiedQuery,
    allow_key: F,
) -> Result<StratifiedQueryResponse, StoreError>
where
    F: FnMut(&str) -> bool,
{
    let (mut scored, candidate_set_hash, candidates_scanned, candidates_passed_stage1) =
        collect_stage1_and_score(store, query, allow_key)?;
    let candidates_feasible = scored.len();

    scored.sort_by(|a, b| compare_candidates(a, b, query.prefer_headroom));
    if let Some(k) = query.limit {
        scored.truncate(k);
    }

    let receipt = finalize_receipt(
        b"horon-stratified-rank-v1:",
        query,
        candidate_set_hash,
        candidates_scanned,
        candidates_passed_stage1,
        candidates_feasible,
        &scored,
    );

    Ok(StratifiedQueryResponse {
        candidates: scored,
        receipt,
    })
}

/// Compute the exact Pareto non-dominated frontier over Stage-1 survivors
/// directly on `store`.
pub(crate) fn execute_pareto_frontier<F>(
    store: &Store,
    query: &StratifiedQuery,
    allow_key: F,
) -> Result<StratifiedQueryResponse, StoreError>
where
    F: FnMut(&str) -> bool,
{
    let (scored, candidate_set_hash, candidates_scanned, candidates_passed_stage1) =
        collect_stage1_and_score(store, query, allow_key)?;
    let candidates_feasible = scored.len();

    let mut frontier: Vec<RankedCandidate> = scored
        .iter()
        .enumerate()
        .filter(|(i, cand)| {
            !scored
                .iter()
                .enumerate()
                .any(|(j, other)| i != &j && pareto_dominates(other, cand))
        })
        .map(|(_, c)| c.clone())
        .collect();

    frontier.sort_by(|a, b| compare_candidates(a, b, query.prefer_headroom));
    if let Some(k) = query.limit {
        frontier.truncate(k);
    }

    let receipt = finalize_receipt(
        b"horon-stratified-pareto-v1:",
        query,
        candidate_set_hash,
        candidates_scanned,
        candidates_passed_stage1,
        candidates_feasible,
        &frontier,
    );

    Ok(StratifiedQueryResponse {
        candidates: frontier,
        receipt,
    })
}
