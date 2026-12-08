//! G28 verification suite: bit-identical parallel disjoint-subtree `embed_all_parallel`
//! and concurrent multi-slice VP-tree warm-up (`warm_semantic_slices`).

use g_math::fixed_point::Q64_64 as FixedPoint;
use horon_engine::Store;

fn encode_sem(vals: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 16);
    for &v in vals {
        out.extend_from_slice(&FixedPoint::from_f64(v).raw().to_le_bytes());
    }
    out
}

fn populate_data_only_tree(store: &Store, branches: usize, subbranches: usize, leaves: usize) {
    // Deliberately insert in non-sorted order to prove canonical determinism.
    for b in (0..branches).rev() {
        for s in 0..subbranches {
            for l in (0..leaves).rev() {
                let key = format!("/org/branch_{:02}/sub_{:02}/leaf_{:03}", b, s, l);
                store.put_data_only(&key, key.as_bytes()).unwrap();
            }
        }
    }
}

#[test]
fn embed_all_parallel_is_zero_ulp_bit_identical_to_sequential_embed_all() {
    let seq = Store::new();
    let par = Store::new();

    populate_data_only_tree(&seq, 8, 4, 8);
    populate_data_only_tree(&par, 8, 4, 8);

    let seq_count = seq.embed_all("/").unwrap();
    let par_count = par.embed_all_parallel_with_threads("/", 4).unwrap();
    assert_eq!(seq_count, par_count);
    assert!(par_count >= 8 * 4 * 8);

    // Every single key must land at the EXACT same 128-bit Q64.64 coordinates!
    let mut keys = seq.list("/").unwrap();
    keys.sort();
    for key in &keys {
        let p_seq = seq.position(key).unwrap();
        let p_par = par.position(key).unwrap();
        assert_eq!(
            p_seq, p_par,
            "position mismatch between sequential and parallel embed_all for '{}'",
            key
        );
    }

    // Calling embed_all_parallel again is a clean idempotent no-op.
    assert_eq!(par.embed_all_parallel("/").unwrap(), 0);

    // Subtree-scoped parallel embed also matches sequential bit-for-bit.
    let sub_seq = Store::new();
    let sub_par = Store::new();
    populate_data_only_tree(&sub_seq, 4, 4, 6);
    populate_data_only_tree(&sub_par, 4, 4, 6);
    assert_eq!(
        sub_seq.embed_all("/org/branch_01").unwrap(),
        sub_par.embed_all_parallel_with_threads("/org/branch_01", 4).unwrap()
    );
    for key in sub_seq.list("/org/branch_01").unwrap() {
        assert_eq!(sub_seq.position(&key).unwrap(), sub_par.position(&key).unwrap());
    }
    // Untouched sibling branch remains unembedded.
    assert!(sub_par.position("/org/branch_02/sub_00/leaf_000").is_err());
}

#[test]
fn warm_semantic_slices_builds_all_slices_concurrently_and_serves_warm_hits() {
    let store = Store::new();
    // Above SEMANTIC_INDEX_MIN_NODES (256) so VP-tree indexing is active.
    for i in 0..320usize {
        let key = format!("/items/{:04}", i);
        store.put_data_only(&key, b"x").unwrap();
        let x = (i % 17) as f64 * 0.05;
        let y = (i / 17) as f64 * 0.05;
        let z = ((i * 7) % 23) as f64 * 0.04;
        let w = ((i * 11) % 19) as f64 * 0.05;
        let a = ((i * 3) % 29) as f64 * 0.03;
        let b = ((i * 13) % 31) as f64 * 0.03;
        store
            .set_semantic(&key, encode_sem(&[x, y, z, w, a, b]))
            .unwrap();
    }

    let tn = store.inner().shared_htt().tensor_network();
    assert_eq!(tn.semantic_index_build_count(), 0);

    // Warm 3 distinct slices (plus one duplicate that must be deduplicated).
    let built = store
        .warm_semantic_slices(&[0..2, 2..4, 4..6, 0..2])
        .unwrap();
    assert_eq!(built, 3);
    assert_eq!(tn.semantic_index_build_count(), 3);

    // Subsequent queries on every warmed slice must be 100% cache hits (0 new builds)
    // and match brute-force scan bit-for-bit!
    let q = encode_sem(&[0.25, 0.35, 0.15, 0.45, 0.20, 0.30]);
    for slice in [0..2, 2..4, 4..6] {
        let indexed = store.nearest_semantic(&q, 10, slice.clone()).unwrap();
        let scan = tn.nearest_semantic_scan(&q, 10, &slice);
        assert_eq!(indexed, scan);
    }
    assert_eq!(tn.semantic_index_build_count(), 3);

    // Re-warming with no mutations is a no-op (0 builds).
    assert_eq!(store.warm_semantic_slices(&[0..2, 2..4, 4..6]).unwrap(), 0);
    assert_eq!(tn.semantic_index_build_count(), 3);

    // Empty slice rejected cleanly.
    assert!(store.warm_semantic_slices(std::slice::from_ref(&(2..2))).is_err());
}

#[test]
fn embed_all_parallel_handles_deep_stem_and_preserves_semantics_at_scale() {
    // Deep single-chain stem `/a/b/c/d` before fanning out into 16 branches × 4 × 16 = 1024 leaves.
    // Exercises top-down frontier descent past depth 1 and verifies semantic coordinates
    // survive parallel upgrade bit-identically across 8 worker threads.
    let seq = Store::new();
    let par = Store::new();

    for br in (0..16usize).rev() {
        for sub in 0..4usize {
            for leaf in (0..16usize).rev() {
                let k = format!("/a/b/c/d/br_{:02}/s_{:02}/l_{:02}", br, sub, leaf);
                let sem = encode_sem(&[br as f64 * 0.05, sub as f64 * 0.2, leaf as f64 * 0.03]);
                seq.put_data_only(&k, k.as_bytes()).unwrap();
                seq.set_semantic(&k, sem.clone()).unwrap();
                par.put_data_only(&k, k.as_bytes()).unwrap();
                par.set_semantic(&k, sem).unwrap();
            }
        }
    }

    let n_seq = seq.embed_all("/").unwrap();
    let n_par = par.embed_all_parallel_with_threads("/", 8).unwrap();
    assert_eq!(n_seq, n_par);
    assert!(n_par > 1024);

    let keys = seq.list("/").unwrap();
    for k in &keys {
        assert_eq!(seq.position(k).unwrap(), par.position(k).unwrap(), "pos mismatch at {}", k);
        assert_eq!(
            seq.get_semantic(k).unwrap(),
            par.get_semantic(k).unwrap(),
            "semantic mismatch at {}",
            k
        );
    }
}
