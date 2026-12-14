# Changelog

## 0.13.1 - 2026-12-14

### Fixed

- **Rust 1.100 Clippy & manifest clean:** resolved `clippy::needless_bool`, `clippy::unnecessary_sort_by`, and redundant `package.homepage` so all CI legs (`x86-64`, `arm64`, `msrv` 1.87.0, `wasm`) pass green on the release tag.

## 0.13.0 - 2026-12-13

### Breaking / Changed

- **`g_math` 0.7.8 → 0.8.0:** upgrades the public fixed-point dependency (`g_math::fixed_point::Q64_64` and `FixedVector`) to `g_math 0.8.0` (correctly rounded norms/distances, panic-free fallible geometry kernels, and audited guarantees). Callers passing `g_math` types must upgrade to `g_math 0.8` together.
- **`horon-wasm` synced to `0.13.0` (`g_math 0.8.0`):** verified 0-ULP `x86-64 == wasm32` parity across all `wasm/test.mjs` suites.

## 0.12.0 - 2026-12-08

### Added

- **Two-stage stratified geometric query engine (`stratified` module):**
  - `Store::query_stratified` & `Store::query_stratified_filtered`: Stage-1 exact categorical metadata predicates (`MetaPredicate::{Eq, NotEq, In, Prefix, Present}`) + Stage-2 deterministic `g_math` Q64.64 asymmetric weighted shortfall quasimetric (`AxisObjective::{at_least, at_most, exact}` with optional `hard_cap`, `AggregationNorm::{L1, L2, Chebyshev}`, and deterministic headroom + key tie-breaking).
  - `Store::pareto_frontier` & `Store::pareto_frontier_filtered`: exact multi-objective Pareto non-dominated frontier over Stage-1 survivors.
  - Replayable SHA3-256 `QueryReceipt` binding `(query_spec, canonical_candidate_set, ranked_output)` for zero-trust cross-architecture verification.
  - 50-scenario empirical routing study (`tests/stratified_engine.rs`) proving `ρ = 1.0000` (50/50 Top-1) vs `0.3954` tag-predicate count and `0.2536` symmetric Euclidean.
- **MSRV declared:** `rust-version = "1.87"`, enforced in CI alongside `cargo clippy --all-targets -- -D warnings` and `cargo package` verification.
- **Honest 8D uniform i.i.d. semantic benchmark:** added `k10_d8_uniform_iid` in `benches/semantic.rs` and documented true 8D uniform scaling (`1.07 ms` at 10k nodes) alongside correlated-data numbers in `BENCHMARKS.md`.

### Fixed

- **Eliminated `O(N²)` wide-parent child-list scaling (`CompressedNode`):** added a lazy `O(1)` lookup index (`child_index`, materialized once `children.len() >= 16`, zero heap overhead for leaves/small nodes) so inserting 40,000 siblings + removing 5,000 under a single parent drops from **>300 s → 0.51 s** (`tests/hardening_regressions.rs`).
- **Clippy clean:** zero warnings under `cargo clippy --all-targets -- -D warnings`.

## 0.11.2 - 2026-12-07

### Fixed

- **`max_degree_for_tau` hardening:** guarded against degenerate or extreme `tau` inputs so untrusted or malformed parameters cannot panic or overflow.
- **`g_math` 0.7.7 → 0.7.8:** picks up parser and binary-deserializer hardening.

## 0.11.1 - 2026-12-05

### Fixed

- **Indexed non-root `Store::nearest_in_subtree` (G22):** Non-root subtree
  queries previously scanned the full `DashMap` and linearly evaluated every
  node on each call (`O(N)` per query). `Store` now maintains an
  epoch-validated, bounded per-prefix hyperbolic `MetricVpTree` cache
  (`SUBTREE_VP_FLOOR = 64`, max `32` prefixes, auto-invalidated on any spatial
  mutation via `spatial_epoch`), bringing repeated subtree k-NN queries to
  `O(log N_sub)` with 0-ULP bit-identical parity against brute force.

### Added

- **`MetricVpTree::knn_filtered`:** Exact predicate-filtered k-NN over any
  `Metric<P>` while preserving sound triangle-inequality pruning.
- **`Store::is_auto_directory`:** Distinguishes auto-created empty directory
  placeholders (implicit root `"/"` and auto-materialized parent paths with
  `content_type == "application/x-directory"` and `size == 0`) from user-written
  nodes.
- **`HyperbolicTensorNetwork::spatial_epoch`:** Public read accessor for the
  monotone spatial mutation counter.

## 0.11.0 - 2026-12-02

### Added

- **Incremental delta-overlay semantic VP-tree (G23):** Built per-slice VP-trees
  stay immutable across interleaved semantic writes while a bounded deduplicated
  `DeltaLog` (`SEMANTIC_INDEX_DELTA_MAX = 128`) is merged with exact distances via
  `MetricVpTree::knn_excluding`. Cuts `index_rebuild_10k/write_then_query_k10_d8`
  from **30.46 ms → 23.7 µs** (**1,284× speedup**) with 0-ULP exact parity.
- **Pure Q64.64 geodesics & subtree-scoped queries (G22):** Added constant-speed
  hyperbolic geodesic primitives (`HyperbolicPoint::geodesic_point`,
  `geodesic_path`, `Store::hyperbolic_midpoint`, `geodesic_path`,
  `geodesic_corridor`) and exact path-boundary-isolated subtree queries
  (`Store::nearest_in_subtree`, `Store::nearest_semantic_in_subtree`).
- **Zero-copy WebAssembly SDK (`wasm/` — `horon-wasm` & `@geodineum/horon-wasm`, G27):**
  Added zero-dependency `cdylib` WASM bindings and ESM/TypeScript wrapper
  transferring raw little-endian Q64.64 `BigInt` buffers with verified **0-ULP
  bit-identical parity** between native x86-64 Rust and Node.js WASM, wired into
  CI (`.github/workflows/ci.yml`).
- **Parallel disjoint-subtree bulk embedding & slice warm-up (G28):** Added
  `Store::embed_all_parallel`, `Store::embed_all_parallel_with_threads` (0-ULP
  bit-identical to sequential `embed_all`), and concurrent
  `Store::warm_semantic_slices` using pure `std::thread::scope` (zero extra
  dependencies, clean `wasm32` fallback).
- **Minimal pluggable placement seam & higher-dimensional hyperbolic index (G29):**
  Added `PlacementProvider` trait, `PlacementContext`, `StoreConfig::placement_provider`,
  `Store::put_with_position`, `Store::set_position`, and automatic non-planar
  (`d > 2`) exact hyperbolic `MetricVpTree` routing with `within_radius` and
  automatic reversion to planar `CellIndex`.

## 0.10.0 - 2026-12-01

### Breaking / Changed

- **Zero floating-point arithmetic in all production compute paths.** Purged
  every remaining `f32`/`f64` operation from `CellIndex`, `SemanticDisk`,
  `StoreConfig`, `Store::find_outliers`, and distance/pruning kernels. Public
  APIs that previously accepted or returned `f64` (`StoreConfig::tau`,
  `SemanticDisk` weights/queries, `SemanticOutlier`, `CellIndex::new`) now use
  exact `g_math::fixed_point::Q64_64` throughout.
- **g_math 0.7.3 → 0.7.7.** Picks up `g_math`'s fast fixed-point division,
  square roots, and transcendentals (6–50× faster across primitives, spatial
  queries, semantic VP-tree, and `SemanticDisk` — see `BENCHMARKS.md`).
- **Removed unused legacy modules** (`error.rs`, `extension.rs`, `init.rs`,
  `metrics.rs`, `registry.rs`, `utils.rs`), tightening the crate to its clean
  core geometric surface and updating `CONTRACT.scn.md` to match.

### Added

- **WebAssembly (`wasm32-unknown-unknown`) support & CI gate (G20):** Guarded
  `SystemTime` usage for `wasm32`, verified zero-warning `wasm32-unknown-unknown`
  builds, and added a `wasm` job to `.github/workflows/ci.yml`.
- **CI benchmark regression gate (G6):** Added `scripts/check_bench_regression.py`
  and `.github/workflows/bench.yml` comparing base vs. head Criterion medians on
  the same runner (+15% threshold with 95% CI check).
- **Extreme-geometry verification suite (G21):** Added `tests/extreme_geometry.rs`
  verifying deep-tree inserts up to `max_depth()` across multiple `tau` values,
  clean refusal at `max_depth() + 1`, and brute-force k-NN parity at hyperbolic
  radii `r = 20..1000` plus exterior disk projections.

### Fixed

- **Deep-tree sibling identity collisions (depth 18–21):** `GeometricSignature::embedded`
  now digests `(level, exact Q64.64 raw bits)` instead of `2^-20` quantized
  coordinates, eliminating probe exhaustion when inserting siblings near
  `max_safe_radius`.
- **Catastrophic cancellation & band-edge rounding in `CellIndex`:** Rewrote
  `radial_bound` and `bound_for_gap` cancellation-free using positive
  exponential ratios `cosh(r_q - r_e) = ½(e^{r_q}/e^{r_e} + e^{r_e}/e^{r_q})`
  plus `2·sinh r_q·sinh r_e·sin²(Δθ/2)` with a `2^-30` band-edge rounding slack.
- **Deep-pair precision in `hyperbolic_ratio_sq` / `hyperbolic_ratio`:** Added
  exact 0-ULP unshifted Q0.128 `u128` two-step long division for deep pairs
  (`den_sq < 2^-32`), eliminating right-shift precision loss near depth 20.
- **Concurrent insert publication order:** `tree_tensor` now publishes into
  `path_map` before `id_to_path`, preventing concurrent spatial queries from
  observing a key before `exists(key)` / `get(key)` can resolve it.
- **Hardening audit fixes:** Fixed `StripedLock` key normalization, `CellIndex`
  concurrent churn safety, `SemanticDisk` cache isolation across stores, and
  `Debug` slicing on non-ASCII `GeometricSignature` hashes.

## 0.9.1 - 2026-11-22

### Changed

- **g_math 0.7.0 → 0.7.3, and the requirement is now `0.7.3`.** 0.7.3 makes
  g_math's division, square roots and transcendentals much faster and returns
  the same integers as before, so every stored and computed value is
  unchanged: horon's corpus regenerates byte-identically and both
  determinism checksums still match. No API change. The g_math fixes in
  0.7.1 and 0.7.2 (decompositions, wide-integer multiplies) touch nothing
  the engine calls.

  Measured with this crate's benches against 0.7.0, same machine and
  settings: hyperbolic distance about 10× faster (−90%), semantic distance
  −96%, `nearest_semantic` at 10k–100k nodes −77% to −83%, the 10k scan
  −94%, VP-tree k-nearest −67% to −84%, Poincaré↔Klein −75% to −89%,
  flat-tree insert −68% to −79%. Power distance, deletes and the marginal
  insert, which use no division, square root or transcendental, are
  unchanged.

## 0.9.0 - 2026-10-17

### Changed

- **g_math 0.6 → 0.7.** 0.7 makes the fixed-point format a type and removes
  `FixedPoint`, the `GMATH_PROFILE` build variable and the profile features.
  The engine uses `g_math::fixed_point::Q64_64` (`Fixed<i128, 64>`), the
  format the embedded profile selected, so stored and computed values are the
  same Q64.64 integers; no build profile or environment variable is involved
  any more. **Public signatures now take g_math 0.7's `Q64_64`**: a caller
  passing a g_math 0.6 `FixedPoint` must move to 0.7 too.
- 0.7 rounds the transcendentals (`tanh`, `sqrt`, `exp`, `atan`, ...)
  correctly where 0.6 was not, so a recomputed position, distance or score can
  differ from 0.8.0 in the last place. Do not mix results across the boundary
  in one dataset.

### Fixed

g_math 0.7 panics where 0.6.1 returned a wrapped value. Each of these was a
silent wrong answer under 0.6.1, found by the upgrade:

- **A small `tau` panicked on the first insert.** The precision-budget check
  and `max_depth()` take `floor(44 / tau)` and `floor(21 / tau)` through an
  i32. Any `tau <= 2e-8` left that range: under 0.6.1 the count wrapped,
  under 0.7 `put` and `max_depth()` panicked. Both now use an exact
  saturating floor (`constants::floor_to_u32_saturating`).
- **`max_degree_for_tau` returned garbage past `tau ~ 21.04`.** At 21.04 it
  returned 1 where the bound is 2.16e9; from 22 to 40 it returned arbitrary
  wrapped values. It now grows monotonically and saturates at `u32::MAX`.
- **A query past hyperbolic radius ~22.5 overflowed the pruning bounds**, and
  every outside-disk query lands there (it is projected to radius ~29).
  `sinh² r_q` left Q64.64; 0.6.1 wrapped it and pruned on garbage bounds.
  `nearest`/`nearest_k` now scan every occupied cell when no bound is
  expressible: slower for those queries, never wrong because of the bound.

## 0.8.0

Metadata honesty. Reported by a downstream determinism audit (gMaterials,
2026-09-05) that folded `get_meta` into a content hash and found **two reads of
one unmodified store disagreeing**.

### Fixed

- **`get_meta` returned the wall clock.** The map carried `created_at` and
  `updated_at`, read from `SystemTime::now()` when the node was *materialised*
  — not when it was created. Nodes are rebuilt on every load, so the values
  described the current process and changed between two reads of the same
  data. They were never durable either: the file layer stripped them before
  persisting, in five separate places, and so did every other known consumer.
  A field that no one could use and that broke anyone who tried.

- **`touched_at` only tracked value updates.** Metadata and semantic writes
  left it untouched, so a field documenting "the last mutation" missed two
  kinds of mutation. All three now advance it.

### Changed

**Breaking.** Both changes are mechanical; nothing loses a capability.

- **`get_meta` returns caller-supplied metadata and `content_type`, nothing
  else.** The four synthesised keys — `key`, `size`, `created_at`,
  `updated_at` — are gone from it. `_child_index` stays, because unlike those
  it is durable, deterministic and load-bearing: replay re-derives a node's
  position from it.

- **`NodeMetadata::created_at` / `updated_at` are now `materialized_at` /
  `touched_at`**, named for what they actually record. Nothing inside the
  engine read them; the compiler found both call sites.

### Added

- **`Store::get_node_info` / `HTTStorage::get_node_info` → [`NodeInfo`]**,
  carrying `key`, `size`, `content_type` and the two timestamps as typed
  fields rather than stringly ones. The timestamps are documented as
  process-local and explicitly not for content hashing.

## 0.7.1 - 2026-08-31

### Changed

- **g_math 0.5.0 → 0.6 (resolves to 0.6.1).** Additive over 0.5.x: no
  function this engine calls changed its signature or its rounding on the
  embedded profile (0.5.1's fixes are in the scientific-profile square root,
  the wide-integer orderings and the decimal types; 0.6.x adds certified
  intervals, exact predicates and a fused quadratic form). Every stored cell
  and file header stays valid; every test in the suite passed unchanged on
  the new version. Bumped so downstream crates that also depend on g_math
  can resolve a single version.

## 0.7.0 - 2026-08-25

### Changed

- **g_math 0.4.31 → 0.5.0.** Not a data-format change: `from_f64`, `to_f64`,
  `from_int` and `from_str` are byte-identical across the boundary, so stored
  cells and file headers stay valid with no regeneration. It **is** a
  precision change: binary multiply and divide now round to nearest instead of
  truncating, so a distance, score or position *recomputed* under 0.5.0 can
  differ from one computed under 0.4.x in the last place. Callers that hash,
  diff or golden-assert engine output should not mix results across the
  boundary in one dataset. 0.5.0 also stops arithmetic near the top of a tier
  from wrapping into a plausible wrong value instead of promoting.

### Fixed

- **The depth cap compared two equal numbers with no slack.** The guard that
  refuses placement past `max_safe_radius` (21) tested a node's `1 − ‖p‖²`
  (twenty chained Möbius reflections) against `1 − tanh²(21/2)` (one `tanh`)
  with a strict `>`. Both are right to a few ULP, but the rounding direction
  decided which side of the line radius 21 landed on. Under 0.4.x truncation
  it fell 4 ULP inside; under 0.5.0 round-to-nearest it fell just outside, so
  `max_depth()` promised 21 levels and the 21st was refused. The guard now
  carries `safe_radius_slack()` — 2⁻²⁰ in radius, four orders of magnitude
  above the observed drift — and the cap is inclusive by construction rather
  than by luck.

Three honesty fixes. No behavioural change to a correct call; each replaces a
silent or vacuous answer with a stated one.

### Fixed

- **A reader could see `NotFound` for a key that never went away.**
  `get_semantic`, `set_semantic`, `update_value` and `set_node_metadata`
  resolved a path to a `unique_id` and *dropped the `path_map` guard* before
  looking that id up in the network. `embed_existing` swaps a data-only node
  for an embedded one by inserting the new signature into `path_map` and then
  retiring the old node, so a reader descheduled in that window looked up an id
  the network had just released. All four now hold the guard across both reads,
  which is what `get()` has always done — and why `get()` never exhibited it.

  Found because 0.6.0 made embedding **37–150× faster**. The regression test
  that guards this behaviour spawned reader threads and started the embed
  immediately; embedding 51 nodes used to take long enough that the readers
  always overlapped it. Once it took microseconds, the readers frequently
  finished *after* the embed and the test began failing on its own liveness
  assertion (`reader did no work`) rather than on the defect it was written to
  catch. The test now waits for every reader to complete a pass before
  embedding, which both removes the false failure and makes the overlap it
  claims to test actually happen. The defect surfaced immediately after.

### Added

- **`constants::max_degree_for_tau`** and **`HyperbolicTensorNetwork::max_degree`**
  — the inverse of `PROOF.md`'s hypothesis, `d_max = pi / (2 * arctan(e^-tau))`.
  Reproduces the published table exactly: tau = 1.0 gives 4 (documented as
  `d_max ~= 4.46`), and 256 children need tau >= 5.094.

### Changed

- **A parent exceeding `max_degree(tau)` now warns**, once, on the crossing.
  `CONTRACT.scn.md` has always declared `tau >= -log(tan(pi / (2 * d_max)))`
  and nothing checked it. Since 0.6.0 a violation costs spacing quality —
  crowded siblings, more nodes per cell, longer scans — and never correctness,
  so this is a warning and not an error. Computed once per network; the insert
  path pays one integer comparison.

- **Dropped results are logged instead of vanishing.** `nearest_k` and
  `neighbors` translate index hits back to paths through `id_to_path` and
  silently skipped anything missing, so a caller could ask for `k` and get
  fewer with nothing saying why. A delete removes the path before the index
  entry, so a concurrent query seeing an unmapped id is benign and
  self-correcting — but a *persistent* count means `id_to_path` has drifted
  from the index, which no other check would catch. Self-exclusion in
  `neighbors` is discounted and not counted as a drop.

- **Semantic slices that cannot carry information are rejected.**
  `decode_semantic_slice` zero-extends by design, which lets a short vector
  compare against a long one. Two cases abused it: an **empty** range, and one
  starting past the end of the *query's own* coordinates. Either way every
  candidate tied at distance zero and the deterministic key tie-break picked
  `k` of them — a confident, reproducible, information-free answer.
  `nearest_semantic`, `neighbors_semantic` and `find_similar` now return
  `InvalidOperation`; `find_outliers` rejects the empty range (it has no single
  query vector to measure against). A range that merely *extends past* the
  data is still valid — that is zero-extension working as intended.

## 0.6.1

Documentation only. No code change, no API change; `0.6.0` and `0.6.1` are
behaviourally identical.

0.6.0's README was updated in part and not in whole, and crates.io renders the
README from the published tarball rather than from the repository — so the
landing page for the release advertised the previous version.

- **The install snippet said `horon-engine = "0.5"`.** That is the line people
  copy.
- **The performance table was the pre-0.6.0 set**, still crediting a grid probe
  and a power distance, and carrying a note that its rows predated 0.5.0.
  Replaced with the re-measured structural rows and a comparison column;
  semantic rows are unaffected by 0.6.0 and now say so.
- `nearest` was still described as "O(log n): the grid proposes candidates".
- `HTTStorage` was still offered as the way to set a grid resolution that no
  longer exists.
- README and crate-level docs linked into `docs/`, which is not packaged, so
  those links resolved to nothing on crates.io and docs.rs. They are absolute
  now.

## 0.6.0

Index replacement. `nearest`, `nearest_k`, `neighbors` and `find_within` are
answered by a computed cell index; the geometric bucket table, the Nielsen
power cells and the point-location grid are removed. **Breaking** — see
*Removed* — but no `.htt` format change and no stored coordinate moves: the
index is derived from the tree on load and never serialized.

The point of the release is that correctness stops depending on placement
quality. The cell index looks up the query's cell, then expands rings until a
proven lower bound rules out every cell it has not visited. Nothing is capped,
sampled or windowed; the search widens instead. `docs/ARCHITECTURE.md` is the
orientation doc.

### Added

- **`cell_index`** — radial bands from squared-norm thresholds, angular sectors
  from a diamond pseudo-angle. One division per query for the angle, at most
  one square root; no `atanh`, no `atan2`, no transcendental on any per-node or
  per-cell path.
- **`GeometricSignature::embedded(point, dimension, level)`** — builds a
  signature without consulting any index. Replaces
  `HyperbolicHashTable::create_signature`.
- **`Store::max_depth()`** — `floor(max_safe_radius / tau)`; 21 at the default
  τ = 1.0.
- **`HyperbolicTensorNetwork::verify_index_locates_all_nodes`**, wired into
  `validate_network`. Every existing integrity check was *referential* (do
  these maps point at things that exist?). This one is **functional**: it asks
  the index to find each node at that node's own stored position, where the
  answer — distance zero — is known without an oracle. The bucket layer passed
  every referential check while `nearest` returned the wrong node for 25 of 42
  nodes.

### Changed

- **Depth past `max_safe_radius` is now refused, not warned about.** Beyond
  hyperbolic radius 21 the Q64.64 distance kernel saturates: every node reads
  as the same distance from every other and ranking becomes arbitrary. An
  answer from that band is not slow, it is meaningless, so placement there is
  an error.
- **Measured, same machine and toolchain as the published 0.5.x figures**
  (i7-7700, rustc 1.94.0, `GMATH_PROFILE=embedded`):

  | Operation | 0.5.x | 0.6.0 |
  |---|---|---|
  | `nearest` | ~250–290 µs/query | **51–99 µs/query** (n = 10…200) |
  | `nearest` at the origin | ~82 µs | **7.6 µs** |
  | `neighbors` (k = 1…5) | ~2.1–4.3 ms/query | **38–223 µs/query** |
  | `put` (fresh flat tree) | ~3.5–7 ms/node | **46.8–95.6 µs/node** |
  | `remove` | ~0.2–3 ms/op | **7.9–30.7 µs/op** |

  Marginal `put` into a populated tree is ~1.18 µs against a published ~0.95 µs;
  the old code was not re-run, so that gap is not attributable. Every other row
  improved. The write-path gain is mostly the removal of one **exact** 37.5 µs
  hyperbolic distance per insert, which the bucket layer paid to keep a
  bucket's pruning radius current, plus two Klein bisectors and a grid-tile
  reassignment.

  Read the query rows with care: the 0.5.x `nearest` figure is the cost of an
  answer that was frequently wrong. 0.5.2 fixed the correctness and cost ~2 ms
  doing it; 0.6.0 is what removed that cost.

### Fixed

- **`find_within` panicked on a large radius.** `within_radius` turned the
  caller's radius into a `cosh` ceiling for the ring bound, and `cosh` is
  infallible in Q64.64 — it panics rather than saturating. Any radius past
  ~44 took the query down, and "give me everything" is a normal way to call
  this: `horon`'s own API-surface test passes 1000. A radius too large to
  express in cosh space is a radius that prunes nothing, so the ceiling is now
  optional and its absence means *scan everything*. Degrades to slow, never to
  wrong. Regression test: `a_radius_too_large_for_cosh_returns_everything`.

- **`nearest_k(q, 0)` claimed the tree was empty.** It read an empty result
  set as an empty index — two different causes behind one error — so asking a
  200-node store for zero neighbours got back
  `No nodes in tree for nearest neighbor query`. `neighbors(path, 0)` always
  returned `Ok([])`, so the sibling APIs disagreed. `k == 0` is now answered
  with nothing, and the error is reserved for the state it describes.

- Stale doc claim on `HyperbolicTreeTensor::nearest_neighbor_point` ("Uses the
  Nielsen power diagram grid for O(1) lookup") — neither the grid nor the O(1)
  claim survived this release.

### Removed

Breaking. Nothing here has a caller in `horon`, which imports only `Store`,
`StoreConfig`, `StoreError`, `SemanticDisk` and `SemanticOutlier`.

- `HyperbolicHashTable` and the whole bucket layer — `HyperbolicRegion`,
  `HyperbolicHashBucket`, `BucketEntry`, and the per-bucket `VPTree`. Measured
  reason: **0 of 57 buckets could contain any node.** 56 centres sit off the
  data plane (median 71.7% of their norm in dimensions 2–3) while structural
  placement is provably planar, so every node was placed by a half-space sign
  test rather than by containment.
- `PointLocationGrid`, and the `grid_resolution` knob on `HTTStorageConfig` /
  `HTTConfig` that configured it. One owner per tile, but Sarkar placement
  drives cells below tile size within a few levels — in the exact diagram 34 of
  43 nodes own no tile, none deeper than 2. Not repairable at any affordable
  resolution.
- `PowerCell`, `HalfPlane`, `compute_bisector`, `point_in_cell`. Two bisectors
  per insert whose `normal` and `offset` were never read in production; every
  real read used `neighbor_id`, which is parent + children and already in the
  tree.
- `HyperbolicTensorNetwork::{hash_table, get_klein_point, get_power_cell,
  grid_assigned_tile_count, with_grid_resolution}`, and the per-node
  `klein_points` cache that fed the bisectors. For Klein coordinates, convert
  on demand: `poincare_to_klein(&network.get_point(id)?)`.
- `pub use hash_table::HyperbolicHashTable` from the crate root, replaced by
  `pub use hash_table::GeometricSignature`.

`KleinPoint`, `poincare_to_klein`, `klein_to_poincare` and `power_distance`
stay: `SemanticDisk` is built on the Klein model.

Also not shipped: `src/spatial_index.rs`, a `MetricVpTree` wrapper held in
reserve while the cell index was being proven. It is nothing's dependency and
was never released; the file remains in the tree but is no longer a module.

### Notes

- The `hash_table` module keeps its name for this release although it no longer
  holds a hash table, so the public path
  `horon_engine::hash_table::GeometricSignature` does not move twice.
- `tests/power_diagram.rs` is now `tests/spatial_queries.rs` (all 34 tests
  kept — 31 never tested the power diagram), and `benches/power_diagram.rs` is
  `benches/spatial_queries.rs`. The bench name in CI moved with it.

## 0.5.2

Correctness release. No API changes, no `.htt` format changes, no stored
coordinates move. Two spatial queries were returning confidently wrong
answers; both are fixed and guarded by regression tests.

### Fixed

- **`Store::nearest` returned the wrong node.** The O(1) point-location grid
  holds one owner per tile, and Sarkar placement drives a node's power cell
  below tile size within a few levels — in a 43-node tree, no node deeper than
  2 owns a tile at all. The grid's answer was returned unverified, and the
  VP-tree was consulted only when the grid *missed*, never when it was
  *wrong*. The grid now proposes candidates and hyperbolic distance decides.

  Querying at a node's own exact stored position: **25 of 42 nodes wrong → 0**
  in a deep unbalanced tree, **4 of 30 → 0** in a flat one. Against brute force
  over 5,000 arbitrary query points: **2,023 wrong → 0**.

  Cost: `nearest` goes from 61.6 µs to 2.0 ms per query. That is not a
  regression against a working baseline — it is what the correct answer has
  always cost through `nearest_k`, which was already exact. The 2.0 ms is
  dominated by `find_nearest_nodes` taking a full `hyperbolic_distance` to
  every bucket centre purely to order buckets; that scan is the target of the
  index replacement in 0.6.0.

- **`SemanticDisk::concept_of` misclassified nested taxonomies.** Anchors were
  scored by the Euclidean power distance `‖x − k‖² − (1 − ‖k‖²)`, which agrees
  with the hyperbolic Voronoi diagram only when every anchor shares one Klein
  norm. Flat, single-depth specs satisfy that by construction; nested ones
  never do, because Sarkar places deeper concepts further out. Shallow anchors
  swallowed deeper anchors' own sites, and whole subtrees owned no cell.

  Now uses the exact Nielsen reduction `argmin_i (1 − ⟨x, k_i⟩)·γ_i`, reusing
  the γ already cached for the barycenter — one dot product per anchor, no
  sqrt, no division. Verified exact against true hyperbolic argmin on 200,000
  random queries; the old formula disagreed on 9.6% of the disk for a
  ten-anchor nested spec. Also ~4% *faster*, since it drops a per-call clone.

### Documentation

Several published claims did not match the implementation and have been
corrected rather than left standing.

- `nearest` is documented as O(log n), not O(1), with the reason.
- `PROOF.md` gains an **Implementation status** section: the Delaunay theorem
  is conditional on `tau >= -log(tan(pi / (2·d_max)))`, the shipped default
  `tau = 1.0` satisfies that only to `d_max ≈ 4.46`, and the cone construction
  the proof assumes is not implemented (21 of 43 nodes have a nearest
  neighbour that is not a tree neighbour). Query results are unaffected —
  every spatial query is decided by hyperbolic distance, never by the Delaunay
  identity.
- `README.md` gains a **Current limitations** section covering the `tau` /
  fan-out relationship, the Q64.64 depth bound (usable hyperbolic radius ≈ 17.5,
  saturating near 22), and the grid's role as candidate proposer.
- `klein.rs` documents that `power_distance` is the *Euclidean* power distance
  and coincides with the hyperbolic diagram only at equal Klein norms.
- Corrected stale timings in source comments: `hyperbolic_ratio` is 23.9 µs
  (not ~200 ns) and `hyperbolic_distance` is 37.5 µs (not ~62 µs);
  `power_distance` at 21.8 ns was accurate.

### Tests

- `tests/nearest_exactness.rs` — a node must be its own nearest neighbour, and
  arbitrary queries must match brute force. Both verified to fail on 0.5.1.
- `tests/semantic_disk.rs` — single-anchor identity for a nested taxonomy and
  for a spec whose anchors are each other's ancestors. Both verified to fail
  on 0.5.1.

243 tests pass.

### Not fixed in this release

The point-location grid and the fixed bucket partition are structurally unable
to do their jobs and are replaced, not repaired, in 0.6.0. They no longer
affect correctness; they cost query time.
