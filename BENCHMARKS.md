# horon-engine Benchmarks — measured 2026-12-01

Every engine number in this file is from a fresh run on the machine below on
**`g_math 0.7.6`** after the hardening & zero-float interventions:

- `g_math 0.7.3 → 0.7.6` (fast Q64.64 division, `sqrt`, and transcendentals)
- Zero-float `CellIndex` (pure Q64.64 / `i128`, per-band `RwLock` + atomic loads)
- Cached `GeometricSignature::id()` (removes SHA3-256 hashing from lookups) and
  `OnceLock`-cached geometry constants
- Zero-clone read accessors (`get`, `get_meta`, `get_node_info`)
- In-place `select_nth_unstable_by` VP-tree construction
- Squared-distance semantic scan with reusable scratch buffer
- Pure Q64.64 `SemanticDisk` without Klein→Poincaré→Klein roundtrips

Earlier baseline columns (2026-07-09 / 2026-08-22 on `g_math 0.4.x` / `0.6.0`)
are kept beside the fresh figures so every speedup is directly auditable.

## Machine & toolchain

- CPU: Intel Core i7-7700 (4 cores / 8 threads, 3.6–4.2 GHz)
- RAM: 62 GiB · Kernel: Linux 5.15.0-204-generic (x86-64)
- rustc 1.94.0 · criterion, `--release` (lto = fat, codegen-units = 1)
- `g_math 0.7.6` (`Q64_64` fixed-point type; no build profile needed)

## How to reproduce

```sh
cargo bench --bench spatial_queries
cargo bench --bench semantic
cargo run --release --example concurrency_bench
cargo run --release --example disk_nn_diag
```

## Geometric primitives (criterion medians)

| Benchmark | 2026-07 baseline | 2026-12 (`g_math 0.7.6`) | Speedup |
|---|---|---|---|
| Power distance, single 4D | 23.8 ns | **18.6 ns** | 1.3× |
| Brute-force NN, 10 / 100 sites (reference) | 233 ns / 2.45 µs | **183 ns / 1.82 µs** | 1.3× |
| Poincaré→Klein, 2D / 4D | 794 / 825 ns | **190 / 216 ns** | 3.8–4.2× |
| Klein roundtrip 4D (2 conversions + sqrt) | 26.9 µs | **1.14 µs** | **23.6×** |
| Hyperbolic distance, single 2D | 35.4 µs | **2.19 µs** | **16.2×** |
| Hyperbolic distance, single 4D | — | **2.20 µs** | — |
| Hyperbolic ratio, single 2D (no atanh) | 22.8 µs | **792 ns** | **28.8×** |
| Single-pair `semantic_distance` (d=8) | 17.0 µs | **1.20 µs** | **14.2×** |

An exact hyperbolic distance is still the dominant verification unit on the
spatial query path, now at **~2.2 µs** (down from 35.4 µs). `nearest` at
5.3 µs on a 10-node tree and 10.2 µs on 200 nodes is still only ~2–4 exact
distances plus cell-index overhead.

## Full storage-API operations

Criterion medians on the same i7-7700 machine. The 0.5.x and 0.6.0 columns are
the previously published figures, kept so every change is auditable.

| Operation | 0.5.x | 0.6.0 (2026-08) | Current (2026-12, `g_math 0.7.6`) | vs 0.6.0 | Notes |
|---|---|---|---|---|---|
| `put` (marginal, steady state) | ~0.95 µs | ~1.18 µs | **0.66–0.68 µs** | **1.7–1.8×** | 676 / 685 / 657 ns at base sizes 10 / 50 / 100 |
| `put` (fresh flat tree, n ≤ 100) | ~3.5–7 ms/node | 46.8–95.6 µs/node | **7.4–15.4 µs/node** | **6.2–6.4×** | 15.4 at n=10, 8.2 at 50, 7.4 at 100 (154 / 408 / 739 µs total) |
| `remove` (delete-all) | ~0.2–3 ms/op | 7.9–30.7 µs/op | **2.4–3.1 µs/op** | **3.2–10×** | 3.1 / 2.4 / 2.5 µs/op over 10 / 50 / 100-node trees |
| `nearest` (full API) | ~250–290 µs/query | 51–99 µs/query | **5.3–10.2 µs/query** | **8.1–9.7×** | 5.3 at n=10, 8.1 at 50, 9.2 at 100, 10.2 at 200 (10-query batch / 10) |
| `nearest` at the origin | ~82 µs | 7.6 µs | **1.00 µs** | **7.6×** | 50-node tree (997 ns); query sits on the root |
| `neighbors` (KNN, full API) | ~2.1–4.3 ms/query | 38–223 µs/query | **4.9–22.8 µs/query** | **6.3–10.3×** | k=1: 4.9/10.4/12.9/13.4 µs · k=5: 17.2/18.6/22.2/22.8 µs (n=10/50/100/200) |
| `store_then_query` (50 puts + 20 queries) | — | — | **666 µs** | — | End-to-end build + 10 `nearest` + 10 `neighbors(k=3)` |

### Concurrent throughput (`examples/concurrency_bench.rs`, 8 threads)

| Workload | Single-threaded | 8 threads | Scaling |
|---|---|---|---|
| Concurrent reads (`get` hot loop) | 3.61M ops/sec (~0.28 µs/op) | **9.23M ops/sec** | 2.55× |
| Concurrent writes (independent subtrees) | 131k ops/sec | **385k ops/sec** | 2.93× |
| Mixed read/write (4 readers + 4 writers) | 175k ops/sec | **295k ops/sec** | 1.68× |
| Concurrent nearest-neighbor queries | 93.9k ops/sec | **281k ops/sec** | 3.00× |

Honest note: full-API spatial queries verify every surviving candidate with the
exact (0-ULP) hyperbolic distance. That is the guarantee, not an inefficiency —
the cell index keeps the survivor count small, and the ring lower bound proves
when it may stop.

## Semantic queries — scan, indexed lookup, and rebuild

Stores ≥ 256 nodes route `nearest_semantic` through a lazy per-slice VP-tree
(`docs/SEMANTIC_INDEX.md`). Criterion medians, k=10, d=8, same machine:

| Store size | 2026-07 brute-force scan | 2026-07 indexed, warm | 2026-12 indexed, warm | Indexed speedup vs 2026-07 |
|---|---|---|---|---|
| 10 000 | 195 ms | 283 µs | **28.1 µs** | **10.1×** |
| 50 000 | 968 ms | 311 µs | **25.1 µs** | **12.4×** |
| 100 000 | 1 979 ms | 309 µs | **31.5 µs** | **9.8×** |

(d=2 slices: **17.7 µs / 16.6 µs / 19.7 µs** at 10k / 50k / 100k — 10.4–17.8×
faster than the 275 / 294 / 206 µs 2026-07 figures.)

> **Honest intrinsic-dimensionality disclosure (measured 2026-12-08):** The
> historical `k10_d8` benchmark generator (`(i * 2654435761) ^ (d * 40503)`)
> only varies the low bits across `d`, producing strongly correlated vectors
> (low intrinsic dimensionality) where a VP-tree prunes >99% of nodes (~28 µs).
> On **independent uniform i.i.d. 8D vectors** (`nearest_semantic/k10_d8_uniform_iid/10000`,
> SplitMix64 per `(i, d)`), exact metric VP-tree lookup measures **1.07 ms**
> median on this machine (still **~3× faster** than the 3.21 ms exact scan with
> 0-ULP exact recall, while transparently exhibiting the mathematical curse of
> dimensionality of exact metric trees in high uniform dimensions).

## Wide-parent O(1) child index & Stratified Multi-Objective Engine (measured 2026-12-08, `v0.12.0`)

- **Wide-parent 40,000 siblings (`tests/hardening_regressions.rs`):** Inserting
  40,000 siblings under one parent, upgrading 32 in place, and removing 5,000
  siblings completes in **0.51 s** release (`O(1)` lazy child index per wide
  node, vs >300 s under the previous `O(N²)` linear child-list scan).
- **Two-stage stratified shortfall & Pareto routing (`tests/stratified_engine.rs`):**
  50 multi-objective routing scenarios across 120 zero-trust inference nodes
  (categorical partitions `region` × `tee` + 6 continuous Q64.64 SLA axes:
  `free_vram_gb`, `p99_latency_ms`, `cost_per_1k`, `uptime_pct`,
  `throughput_tps`, `queue_depth`), evaluated against an independent asymmetric
  SLA utility oracle in **<0.03 s total** with bit-identical SHA3-256 query
  receipts:

| Selection engine | Mean Spearman ρ (50 scenarios) | Top-1 exact match |
|---|---|---|
| **Two-stage stratified shortfall (`Store::query_stratified`)** | **1.0000** | **50 / 50** |
| Orthodox coarse tag-predicate count | 0.3954 | 13 / 50 |
| Symmetric Euclidean (`Store::nearest_semantic` on target vector) | 0.2536 | 9 / 50 |

Side-by-side on identical 10k-node data (`scan_vs_indexed_10k` and
`index_rebuild_10k`):

| Benchmark (10k nodes, k=10, d=8) | 2026-07 baseline | 2026-12 (`g_math 0.7.6`) | Current (G23 delta overlay) | Speedup |
|---|---|---|---|---|
| Brute-force scan (`scan_k10_d8`) | 161.8 ms | **3.21 ms** | **3.21 ms** | **50.5×** |
| Warm indexed (`indexed_warm_k10_d8`) | 267 µs | **28.6 µs** | **28.6 µs** | **9.3×** (112× vs scan) |
| First query after write (`index_rebuild_10k`) | 1.17 s | 30.4 ms | **23.7 µs** | **1 284×** vs 30.4 ms (**49 300×** vs 2026-07) |

**Delta-overlay VP-tree (G23).** Built per-slice VP-trees remain immutable across
semantic writes while a bounded deduplicated delta log (up to `SEMANTIC_INDEX_DELTA_MAX = 128`
distinct dirty keys) is merged with exact distances via `MetricVpTree::knn_excluding`.
Interleaved write+query workloads drop from a **30.46 ms** full `O(n log n)` rebuild
to **23.7 µs** (`O(log n + Δ)`, **−99.925%**) while preserving 0-ULP byte-identical
results and deterministic `(distance, key)` tie-breaking (`tests/semantic_index.rs`).
Only once more than 128 distinct keys are mutated since the slice's build epoch does
the next query pay the `O(n log n)` rebuild.

## Semantic disk, 10k nodes (`semantic_disk_10k` bench)

| Query | Pre-proxy (2026-07) | Proxy (2026-07) | Current (2026-12, Q64.64 + `g_math 0.7.6`) | Speedup vs 2026-07 proxy |
|---|---|---|---|---|
| `disk.nearest`, warm, k=10 | 4.5 ms | 730 µs | **27.8 µs** | **26.2×** (162× vs pre-proxy) |
| `concept_of` (classification) | 70.8 µs | 24.0 µs | **799 ns** | **30.0×** (89× vs pre-proxy) |

Proxy diagnostic (`examples/disk_nn_diag.rs`, 10k nodes):
- Derive 10 000 positions: **20.2 ms** (~2.0 µs/node, down from ~30 µs/node)
- VP-tree build: **17.9 ms** (113 631 proxy calls, 0 exact calls)
- `knn k=10`: **66 visited nodes of 10 000**, 10 exact winner verifications
- Proxy distance primitive: **~83 ns/call** (down from ~4.3 µs) · exact kernel:
  **~1.68 µs/call** (down from ~35.4 µs)

Pruning runs in squared Möbius ratio space via the tanh subtraction identity,
`d_q − m > τ ⟺ (r_q−r_m) > r_τ(1−r_q·r_m)`, with a guaranteed one-sided integer
Newton upper bound on `√(s_q·s_m)` — **zero floats anywhere in the compute path
or API**, determinism verifiable by construction. The `k` winners are re-verified
with the exact kernel so results stay identical to a brute-force exact scan.
`concept_of` now operates directly on the Klein barycenter without a
Klein→Poincaré→Klein roundtrip or per-anchor heap allocations, cutting it from
24.0 µs to **799 ns**.

## Horon end-to-end operations (`benches/throughput.rs`, measured 2026-12-01, `g_math 0.7.6`)

`cargo bench --bench throughput` in `horon`, same i7-7700 machine, comparing
against the 2026-07-12 baseline below:

| Operation | 2026-07 baseline | 2026-12 (`g_math 0.7.6` + fixes) | Speedup |
|---|---|---|---|
| `get` (500-key file, per-op) | 0.95 µs | **0.25 µs** (125.6 µs / 500) | **3.8×** |
| `exists` (500-key file, per-op) | 0.12 µs | **0.15 µs** (75.1 µs / 500) | ~1× (adds key normalization) |
| `get_meta` (500-key file, per-op) | 1.46 µs | **0.30 µs** (151.5 µs / 500) | **4.8×** |
| Cold open, full geometry (100 nodes, raw / zstd) | 349 ms (~3.5 ms/node) | **839 / 859 µs** (**8.4–8.6 µs/node**) | **406–416×** |
| Cold open, WAL replay raw (100 nodes) | — | **2.98 ms** (29.8 µs/node) | — |
| `nearest` at origin (20 / 50 / 100 nodes) | 47–67 µs | **819 / 829 / 829 ns** | **57–81×** |
| `nearest` off-center (20 / 50 / 100 nodes) | 78–100 µs | **7.7 / 10.3 / 13.4 µs** | **7.5–10×** |
| `neighbors` k=3 (20 / 50 / 100 nodes) | 2.3–2.6 ms | **15.1 / 11.0 / 10.6 µs** | **152–245×** |
| WAL serialization (insert / +16 sem / delete) | 237 / 207 / 89 ns | **234 / 222 / 85 ns** | ~1× |
| Snapshot serialize 500 entries (raw / zstd) | 9.7 / 58.9 µs | **10.7 / 61.1 µs** | ~1× |
| Snapshot parse 500 entries (raw / zstd) | 128 / 148 µs | **131.5 / 154.3 µs** | ~1× |
| GACL checks (permits / can_access / decode) | 1.4 / 3.7 / 16 ns | **1.40 / 3.12 / 16.3 ns** | ~1.2× |
| `put` via WAL, default durability (fsync per append) | ~12 ms/op | **~9.1 ms/op** (457 ms / 50) | fsync-bound |
| `compact()` (≤100 nodes, raw / zstd) | 17–25 ms | **17.5 / 24.3 ms** | fsync-bound |
| File size, 100 nodes (raw / zstd) | 4 122 / 411 B | **4 122 / 411 B** (10.0×) | byte-identical |

---

## Historical storage-layer records (Horon, measured 2026-07)

> The sections below record earlier storage-layer measurements taken before the
> project rename (engine: horon-engine, storage layer: Horon) and before the
> `g_math 0.7.x` upgrades. Measurement records are kept verbatim under the names
> in use on the day they were made.

## Quantized semantic storage (gFile v0.7.0, format v4) — sizes, test-asserted

Not criterion numbers — exact byte-count equalities asserted by
`gFile/tests/quantized.rs` (`on_disk_size_shrinks`, `wal_record_sizes`) at
40 semantic dims (16 reserved + 24 user, a production catalog shape):

| record | full-width | quantized (no GACL) | quantized + GACL |
|---|---|---|---|
| semantic tail (snapshot entry / INSERT / SET_SEMANTIC) | 640 B | **48 B (13.3×)** | 304 B (2.1×) |
| SET_SEMANTIC WAL record, 2-byte key | 651 B | 59 B | 315 B |
| 100-node compacted file delta | — | **−59,200 B exactly** | — |

The same shrink applies to temporal trajectory records (the "640 B full-vector
writes" known limit of temporal epochs falls to 48 B in quantized files).
Precision: user dims carry ~4.3 significant digits (step 1/19683); determinism
is byte-exact (own golden CRC 0xA636A63E; pre-quantization golden 0x044E5F72
unchanged — default OFF is byte-identical).

## gFile end-to-end operations (throughput bench, measured 2026-07-12, gFile v0.8.0)

`GMATH_PROFILE=embedded cargo bench --bench throughput` in gFile, same machine.
First recorded gFile-side numbers — per-op figures derived from batch medians.

| Operation | Measured | Per-op |
|---|---|---|
| `get` / `exists` / `get_meta` (500-key file) | 477 µs / 61 µs / 731 µs per 500 | **0.95 / 0.12 / 1.46 µs** |
| `put` via WAL, default durability (fsync per append) | 1.21 s per 100 | **~12 ms — fsync-bound (disk physics)** |
| `put` marginal into existing tree (geometry + WAL + fsync) | — | ~18 ms |
| WAL entry serialization (insert / +16 sem dims / delete) | — | 237 / 207 / 89 ns |
| Snapshot serialize 500 entries (raw / zstd) | 9.7 / 58.9 µs | ~20 / 118 ns per entry |
| Snapshot parse 500 entries (raw / zstd) | 128 / 148 µs | ~256 / 296 ns per entry |
| Cold open, FULL geometry (Sarkar rebuild) | 349 ms per 100 nodes | **~3.5 ms/node — use lazy/partial for big files** |
| `compact()` (≤100 nodes) | 17–25 ms | zstd adds ~4 ms at 100 |
| `nearest` (origin / off-center, ≤100 nodes) | — | 47–67 / 78–100 µs |
| `neighbors` k=3 (≤100 nodes) | — | 2.3–2.6 ms |
| GACL checks (permits / can_access / band decode) | — | 1.4 / 3.7 / 16 ns — free at query scale |
| File size, 100 nodes (raw / zstd) | 4 122 / 411 B | 10× zstd on structured data |
