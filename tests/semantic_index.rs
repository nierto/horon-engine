//! Semantic-index regression tests: the lazy per-slice semantic VP-tree must be
//! result-identical to a brute-force reference, invalidate on every
//! semantic mutation, and break distance ties deterministically.
//!
//! `SEMANTIC_INDEX_MIN_NODES` (256) is the routing floor: stores below it
//! scan, stores above it use the index. Tests exercise both sides through
//! the public `Store` API.

use std::collections::BTreeMap;
use std::ops::Range;

use horon_engine::constants::SEMANTIC_INDEX_MIN_NODES;
use horon_engine::Store;
use g_math::fixed_point::Q64_64 as FixedPoint;

/// Encode values for dims 16..16+vals.len() as raw Q64.64 bytes
/// (dims 0..16 zeroed, GACL-reserved).
fn coords(vals: &[i32]) -> Vec<u8> {
    let mut out = vec![0u8; 16 * 16];
    for &v in vals {
        out.extend_from_slice(&FixedPoint::from_int(v).raw().to_le_bytes());
    }
    out
}

/// Deterministic pseudo-random values (no rand dependency).
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> i32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) % 201) as i32 - 100 // range [-100, 100]
    }
}

/// Build a store with `n` data-only nodes carrying semantic coords, plus a
/// local map of what was written (the reference input).
fn build_store(n: usize, dims: usize, seed: u64) -> (Store, BTreeMap<String, Vec<u8>>) {
    let store = Store::new();
    store.put_data_only("/n", b"parent").unwrap();

    let mut lcg = Lcg(seed);
    let mut written = BTreeMap::new();
    for i in 0..n {
        let key = format!("/n/{:05}", i);
        store.put_data_only(&key, b"x").unwrap();
        // Every third node gets a SHORT vector (one dim fewer): dims past
        // its end must decode as zero on both paths.
        let d = if i % 3 == 0 { dims - 1 } else { dims };
        let vals: Vec<i32> = (0..d).map(|_| lcg.next()).collect();
        let c = coords(&vals);
        store.set_semantic(&key, c.clone()).unwrap();
        written.insert(key, c);
    }
    (store, written)
}

/// Brute-force reference over the locally recorded coords, using the same
/// public distance function and the same (distance, key) total order.
fn reference_knn(
    written: &BTreeMap<String, Vec<u8>>,
    query: &[u8],
    k: usize,
    range: Range<usize>,
) -> Vec<(String, g_math::fixed_point::Q64_64)> {
    let mut all: Vec<(String, g_math::fixed_point::Q64_64)> = written
        .iter()
        .map(|(key, c)| (key.clone(), Store::semantic_distance(query, c, range.clone())))
        .collect();
    all.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap().then_with(|| a.0.cmp(&b.0)));
    all.truncate(k);
    all
}

/// Indexed path (above the floor) and scan path (below it) must both match
/// the reference exactly — keys AND distances — across slices and k values.
#[test]
fn nearest_semantic_matches_reference_on_both_paths() {
    for &(n, seed) in &[
        (60usize, 11u64),                          // below the floor: scan path
        (SEMANTIC_INDEX_MIN_NODES + 60, 4242u64),  // above the floor: indexed path
    ] {
        let (store, written) = build_store(n, 4, seed);
        let mut lcg = Lcg(seed ^ 0x5eed);

        for ref_range in [16..20usize, 16..18, 17..19] {
            for _ in 0..5 {
                let qvals: Vec<i32> = (0..4).map(|_| lcg.next()).collect();
                let query = coords(&qvals);
                for &k in &[1usize, 7, 25] {
                    let got = store
                        .nearest_semantic(&query, k, ref_range.clone())
                        .unwrap();
                    let want = reference_knn(&written, &query, k, ref_range.clone());
                    assert_eq!(
                        got, want,
                        "mismatch: n={} slice={:?} k={}",
                        n, ref_range, k
                    );
                }
            }
        }
    }
}

/// A semantic write after the index is warm must be visible to the very
/// next query (epoch invalidation), and a delete must remove the node.
#[test]
fn index_invalidates_on_write_and_delete() {
    let n = SEMANTIC_INDEX_MIN_NODES + 20;
    let (store, _) = build_store(n, 4, 99);

    let query = coords(&[500, 500, 500, 500]); // far from every node
    let range = 16..20usize;

    // Warm the index.
    let before = store.nearest_semantic(&query, 3, range.clone()).unwrap();
    assert_eq!(before.len(), 3);
    assert!(before[0].1.to_f64() > 0.0, "no node sits at the query point yet");

    // Move one node exactly onto the query point.
    let moved = "/n/00007";
    store.set_semantic(moved, query.clone()).unwrap();
    let after = store.nearest_semantic(&query, 3, range.clone()).unwrap();
    assert_eq!(after[0].0, moved, "stale index: write not visible");
    assert_eq!(after[0].1, g_math::fixed_point::Q64_64::from_int(0));

    // Delete it again: it must vanish from the results.
    store.remove(moved).unwrap();
    let gone = store.nearest_semantic(&query, 3, range.clone()).unwrap();
    assert!(
        gone.iter().all(|(key, _)| key != moved),
        "deleted node still served by the index: {:?}",
        gone
    );
}

/// Distance ties must break by key, identically on repeated queries.
#[test]
fn ties_break_deterministically_by_key() {
    let n = SEMANTIC_INDEX_MIN_NODES + 10;
    let (store, _) = build_store(n, 4, 7);

    // Place five nodes at the exact same coordinates.
    let spot = coords(&[77, 77, 77, 77]);
    let tied = ["/n/00050", "/n/00010", "/n/00030", "/n/00020", "/n/00040"];
    for key in &tied {
        store.set_semantic(key, spot.clone()).unwrap();
    }

    let r1 = store.nearest_semantic(&spot, 5, 16..20).unwrap();
    let r2 = store.nearest_semantic(&spot, 5, 16..20).unwrap();
    assert_eq!(r1, r2, "repeated identical queries must be byte-identical");

    let keys: Vec<&str> = r1.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(
        keys,
        vec!["/n/00010", "/n/00020", "/n/00030", "/n/00040", "/n/00050"],
        "distance-zero ties must be sorted by key"
    );
    assert!(r1.iter().all(|(_, d)| *d == g_math::fixed_point::Q64_64::from_int(0)));
}

/// G23: Interleaved writes, deletes, clears, and queries must match the
/// brute-force reference to 0 ULP on EVERY step while keeping the VP-tree
/// warm (zero rebuilds) until mutations exceed `SEMANTIC_INDEX_DELTA_MAX`.
#[test]
fn delta_overlay_matches_reference_across_interleaved_mutations_and_threshold() {
    use horon_engine::constants::SEMANTIC_INDEX_DELTA_MAX;

    let n = SEMANTIC_INDEX_MIN_NODES + 80;
    let (store, mut written) = build_store(n, 4, 2026);
    let range = 16..20usize;
    let mut lcg = Lcg(0xBEEF_CAFE);

    // Warm the index (1 build).
    let q0 = coords(&[10, -20, 30, -40]);
    let got0 = store.nearest_semantic(&q0, 10, range.clone()).unwrap();
    assert_eq!(got0, reference_knn(&written, &q0, 10, range.clone()));
    let net = store.inner().shared_htt().tensor_network();
    assert_eq!(net.semantic_index_build_count(), 1);

    // Perform up to SEMANTIC_INDEX_DELTA_MAX interleaved mutations:
    // mix of updates, new inserts, deletes of top-1 winners, clears, and embed_existing.
    for step in 0..SEMANTIC_INDEX_DELTA_MAX {
        let query_vals: Vec<i32> = (0..4).map(|_| lcg.next()).collect();
        let query = coords(&query_vals);

        match step % 5 {
            0 => {
                // Update an existing key to sit close to the query.
                let target = format!("/n/{:05}", (step * 7) % n);
                if written.contains_key(&target) {
                    let new_c = coords(&[
                        query_vals[0] + 1,
                        query_vals[1],
                        query_vals[2],
                        query_vals[3],
                    ]);
                    store.set_semantic(&target, new_c.clone()).unwrap();
                    written.insert(target, new_c);
                }
            }
            1 => {
                // Insert a brand-new key with semantic coords.
                let fresh = format!("/n/new_{:04}", step);
                store.put_data_only(&fresh, b"fresh").unwrap();
                let new_c = coords(&query_vals);
                store.set_semantic(&fresh, new_c.clone()).unwrap();
                written.insert(fresh, new_c);
            }
            2 => {
                // Delete the current nearest neighbor!
                let cur = store.nearest_semantic(&query, 1, range.clone()).unwrap();
                if let Some((victim, _)) = cur.first() {
                    store.remove(victim).unwrap();
                    written.remove(victim);
                }
            }
            3 => {
                // Clear semantic coords on an existing key.
                let target = format!("/n/{:05}", (step * 13 + 3) % n);
                if written.contains_key(&target) {
                    store.set_semantic(&target, Vec::new()).unwrap();
                    written.remove(&target);
                }
            }
            _ => {
                // Repeatedly update the same hot key (tests deduplication) +
                // embed an existing data-only node (must not tombstone it).
                let hot = "/n/00001".to_string();
                if written.contains_key(&hot) {
                    let new_c = coords(&[step as i32, -5, 12, 3]);
                    store.set_semantic(&hot, new_c.clone()).unwrap();
                    written.insert(hot.clone(), new_c);
                    let _ = store.embed_existing(&hot);
                }
            }
        }

        // Exact 0-ULP parity on EVERY single step.
        let got = store.nearest_semantic(&query, 10, range.clone()).unwrap();
        let want = reference_knn(&written, &query, 10, range.clone());
        assert_eq!(got, want, "delta overlay mismatch at step {}", step);
    }

    // All mutations within SEMANTIC_INDEX_DELTA_MAX distinct keys were served
    // without a single VP-tree rebuild!
    assert_eq!(
        net.semantic_index_build_count(),
        1,
        "delta overlay should have avoided rebuilding within SEMANTIC_INDEX_DELTA_MAX"
    );

    // Push distinct mutated keys past SEMANTIC_INDEX_DELTA_MAX -> clean rebuild on next query.
    for j in 0..(SEMANTIC_INDEX_DELTA_MAX + 5) {
        let k = format!("/n/overflow_{:04}", j);
        store.put_data_only(&k, b"x").unwrap();
        let oc = coords(&[42, j as i32, 42, 42]);
        store.set_semantic(&k, oc.clone()).unwrap();
        written.insert(k, oc);
    }

    let q_after = coords(&[42, 0, 42, 42]);
    let got_after = store.nearest_semantic(&q_after, 10, range.clone()).unwrap();
    assert_eq!(got_after, reference_knn(&written, &q_after, 10, range.clone()));
    assert_eq!(
        net.semantic_index_build_count(),
        2,
        "crossing SEMANTIC_INDEX_DELTA_MAX distinct keys should trigger one clean rebuild"
    );
}

#[test]
fn delta_overlay_handles_concurrent_writers_and_readers() {
    use std::sync::Arc;
    use std::thread;

    let store = Arc::new(Store::new());
    let range = 0..4;
    for i in 0..320usize {
        let k = format!("/c/node_{:04}", i);
        store.put_data_only(&k, b"v").unwrap();
        store
            .set_semantic(&k, coords(&[(i % 19) as i32, (i / 19) as i32, (i % 7) as i32, 0]))
            .unwrap();
    }
    // Warm the VP-tree before launching concurrent readers + writers.
    let q0 = coords(&[5, 5, 2, 0]);
    let _ = store.nearest_semantic(&q0, 5, range.clone()).unwrap();

    let mut handles = Vec::new();
    // 4 writer threads updating, inserting, and deleting across the delta threshold.
    for w in 0..4usize {
        let s = Arc::clone(&store);
        handles.push(thread::spawn(move || {
            for step in 0..60usize {
                let target = format!("/c/node_{:04}", (w * 60 + step) % 320);
                s.set_semantic(
                    &target,
                    coords(&[(step % 15) as i32, w as i32, (step % 5) as i32, 1]),
                )
                .unwrap();
                let extra = format!("/c/w{}_extra_{:03}", w, step);
                s.put_data_only(&extra, b"e").unwrap();
                s.set_semantic(&extra, coords(&[w as i32, step as i32, 3, 2]))
                    .unwrap();
                if step % 3 == 0 {
                    let _ = s.remove(&extra);
                }
            }
        }));
    }
    // 4 reader threads querying continuously during concurrent mutations.
    for r in 0..4usize {
        let s = Arc::clone(&store);
        handles.push(thread::spawn(move || {
            for step in 0..80usize {
                let q = coords(&[(step % 17) as i32, r as i32, (step % 5) as i32, 1]);
                let hits = s.nearest_semantic(&q, 10, 0..4).unwrap();
                assert_eq!(hits.len(), 10);
                for win in hits.windows(2) {
                    assert!(
                        win[0].1 < win[1].1 || (win[0].1 == win[1].1 && win[0].0 < win[1].0),
                        "concurrent nearest_semantic returned unsorted hits: {:?}",
                        hits
                    );
                }
            }
        }));
    }

    for h in handles {
        h.join().expect("worker thread panicked");
    }

    // Post-quiescence: indexed result MUST match brute-force scan bit-for-bit.
    let net = store.inner().shared_htt().tensor_network();
    for probe in 0..10i32 {
        let q = coords(&[probe, probe % 4, probe % 3, 1]);
        let indexed = store.nearest_semantic(&q, 12, range.clone()).unwrap();
        let scan = net.nearest_semantic_scan(&q, 12, &range);
        assert_eq!(indexed, scan, "post-concurrency mismatch on probe {}", probe);
    }
}
