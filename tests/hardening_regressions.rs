//! Regression tests for hardening fixes.
//!
//! Each test pins a bug that reached a release before being found: user-input
//! panics in `nearest`, range/KNN queries silently skipping deep nodes, and
//! deleted nodes ghosting in the semantic index. All three failed quietly —
//! wrong results, no error — which is why they get dedicated tests rather
//! than living inside a broader suite.

use horon_engine::Store;
use g_math::fixed_point::Q64_64 as FixedPoint;

fn coords1(v: f64) -> Vec<u8> {
    FixedPoint::from_f64(v).raw().to_le_bytes().to_vec()
}

/// `nearest`/`nearest_k` must reject wrong-dimension input with an
/// error, not panic in the geometry kernels.
#[test]
fn nearest_rejects_wrong_dimension_input() {
    let store = Store::new();
    store.put("/a", b"x").unwrap();

    assert!(store.nearest(&fp(&[0.1, 0.1])).is_err(), "2 coords vs dim=4 must error");
    assert!(store.nearest(&[]).is_err(), "empty coords must error");
    assert!(store.nearest_k(&fp(&[0.1; 7]), 3).is_err(), "7 coords vs dim=4 must error");
    // Correct dimension still works.
    assert!(store.nearest(&fp(&[0.1, 0.0, 0.0, 0.0])).is_ok());
}

/// `find_within` must see nodes at depth >= 2. Depth pushes nodes toward the
/// boundary exponentially, so a range query has to keep widening through the
/// outer bands rather than stopping at the query's own neighbourhood. The
/// bucket layer that originally failed this is gone; the property is not.
#[test]
fn find_within_sees_deep_nodes() {
    let store = Store::new();
    store.put("/n1", b"x").unwrap();
    store.put("/n1/n2", b"x").unwrap();
    store.put("/n1/n2/n3", b"x").unwrap();
    store.put("/n1/n2/n3/n4", b"x").unwrap();
    store.put("/n1/sib", b"x").unwrap();
    store.put("/n1/n2/sib", b"x").unwrap();

    // Every non-root node sits at hyperbolic distance tau (=1.0) from its
    // parent, so a radius-1.5 query from any node must at least find it.
    for key in ["/n1", "/n1/n2", "/n1/n2/n3", "/n1/n2/n3/n4"] {
        let hits = store.find_within(key, g_math::fixed_point::Q64_64::from_f64(1.5)).unwrap();
        assert!(
            !hits.is_empty(),
            "find_within({}, 1.5) returned nothing — parent is at distance 1.0",
            key
        );
    }

    // The depth-2 node must see both its parent and its sibling-branch child.
    let hits = store.find_within("/n1/n2", g_math::fixed_point::Q64_64::from_f64(1.5)).unwrap();
    assert!(hits.contains(&"/n1".to_string()), "parent missing: {:?}", hits);
    assert!(hits.contains(&"/n1/n2/n3".to_string()), "child missing: {:?}", hits);
}

/// `neighbors` (KNN) must also reach deep nodes.
#[test]
fn neighbors_sees_deep_nodes() {
    let store = Store::new();
    store.put("/n1", b"x").unwrap();
    store.put("/n1/n2", b"x").unwrap();
    store.put("/n1/n2/n3", b"x").unwrap();
    store.put("/n1/n2/n3/n4", b"x").unwrap();

    let n = store.neighbors("/n1/n2/n3", 2).unwrap();
    assert!(
        n.iter().any(|p| p == "/n1/n2" || p == "/n1/n2/n3/n4"),
        "KNN from a depth-3 node found neither parent nor child: {:?}",
        n
    );
}

/// deleting a node must actually remove it — its semantic coordinates
/// must not crowd out live results in `nearest_semantic`.
#[test]
fn deleted_node_does_not_ghost_semantic_results() {
    let store = Store::new();
    store.put("/a", b"x").unwrap();
    store.put("/b", b"x").unwrap();
    store.put("/c", b"x").unwrap();
    store.set_semantic("/a", coords1(1.0)).unwrap();
    store.set_semantic("/b", coords1(1.1)).unwrap();
    store.set_semantic("/c", coords1(5.0)).unwrap();

    store.remove("/b").unwrap();

    let res = store.nearest_semantic(&coords1(1.0), 2, 0..1).unwrap();
    assert_eq!(res.len(), 2, "ghost of /b crowded out a live result: {:?}", res);
    assert!(res.iter().all(|(p, _)| p != "/b"), "deleted /b returned: {:?}", res);
}

/// delete must keep the node count and store-level bookkeeping
/// consistent (len() uses the typed node count).
#[test]
fn delete_keeps_len_consistent() {
    let store = Store::new();
    store.put("/a", b"x").unwrap();
    store.put("/b", b"x").unwrap();
    assert_eq!(store.len(), 2);
    store.remove("/b").unwrap();
    assert_eq!(store.len(), 1);
    store.put("/b2", b"y").unwrap();
    assert_eq!(store.len(), 2);
}

/// Inserting then deleting a deep node must leave later spatial queries
/// correct. Originally this caught a bucket whose pruning radius stayed wide
/// after the deep node left, so every unrelated query over-scanned forever.
/// The cell index has no such per-region state — a deleted node leaves its
/// cell and that is all — but the observable property is worth keeping:
/// churn at depth must not perturb the answers.
#[test]
fn deep_node_churn_leaves_queries_correct() {
    let store = Store::new();
    store.put("/n1", b"x").unwrap();
    store.put("/n1/n2", b"x").unwrap();
    store.put("/n1/n2/n3", b"x").unwrap();
    // A transient deep branch, then removed.
    store.put("/n1/n2/n3/deep", b"x").unwrap();
    assert!(store.exists("/n1/n2/n3/deep"));
    store.remove("/n1/n2/n3/deep").unwrap();
    assert!(!store.exists("/n1/n2/n3/deep"));

    // The surviving nodes are still found at their true distances.
    let hits = store.find_within("/n1/n2", g_math::fixed_point::Q64_64::from_f64(1.5)).unwrap();
    assert!(hits.contains(&"/n1".to_string()), "parent missing after churn: {:?}", hits);
    assert!(hits.contains(&"/n1/n2/n3".to_string()), "child missing after churn: {:?}", hits);
    assert!(!hits.contains(&"/n1/n2/n3/deep".to_string()), "deleted node ghosted: {:?}", hits);
}

/// concurrent inserts and deletes of many distinct children under a
/// single shared parent stress the parent-keyed write serialization
/// (`insert_data_only`'s stripe lock and `delete`'s two-stripe hold). After
/// the storm, every key that was left inserted must exist, every key that was
/// removed must be gone, and the node count must match exactly — no lost
/// updates, no double-frees, no torn parent child-lists.
#[test]
fn concurrent_sibling_churn_stays_consistent() {
    use std::thread;

    let store = Store::new();
    store.put("/p", b"x").unwrap();

    const THREADS: usize = 8;
    const PER_THREAD: usize = 40;

    thread::scope(|s| {
        for t in 0..THREADS {
            let store = &store;
            s.spawn(move || {
                for i in 0..PER_THREAD {
                    let key = format!("/p/t{}_n{}", t, i);
                    store.put(&key, b"v").unwrap();
                    // Delete the odd-indexed ones back out; keep the even ones.
                    if i % 2 == 1 {
                        store.remove(&key).unwrap();
                    }
                }
            });
        }
    });

    // Even indices survive, odd indices were removed.
    let mut expected_survivors = 0;
    for t in 0..THREADS {
        for i in 0..PER_THREAD {
            let key = format!("/p/t{}_n{}", t, i);
            if i % 2 == 0 {
                assert!(store.exists(&key), "survivor missing: {}", key);
                expected_survivors += 1;
            } else {
                assert!(!store.exists(&key), "removed key still present: {}", key);
            }
        }
    }

    // len() counts every live node except the root: parent /p + survivors.
    assert_eq!(
        store.len(),
        expected_survivors + 1,
        "node count diverged from the survivor set after concurrent churn"
    );
}

/// Regression: data-only children must appear in `children()` and must block
/// `remove()` of their parent so they cannot be orphaned.
#[test]
fn data_only_children_are_listed_and_prevent_parent_removal() {
    let store = Store::new();
    store.put_data_only("/p/child", b"c").unwrap();

    let kids = store.children("/p").unwrap();
    assert_eq!(kids, vec!["/p/child".to_string()]);

    // Deleting /p while /p/child exists must be refused.
    assert!(
        store.remove("/p").is_err(),
        "deleting a parent with a data-only child must fail instead of orphaning it"
    );
    assert!(store.exists("/p"));
    assert!(store.exists("/p/child"));

    // Mixed: embedded parent + data-only child.
    store.put("/e", b"e").unwrap();
    store.put_data_only("/e/lazy", b"l").unwrap();
    assert_eq!(store.children("/e").unwrap(), vec!["/e/lazy".to_string()]);
    assert!(store.remove("/e").is_err());

    // After removing the child, removing the parent succeeds.
    store.remove("/e/lazy").unwrap();
    store.remove("/e").unwrap();
    assert!(!store.exists("/e"));
}

/// Regression: embedding a child under a data-only parent must auto-embed the
/// parent (so the child is placed at distance tau from the parent, not relative
/// to the origin), and upgrading a parent via `embed_existing` must preserve
/// all existing children.
#[test]
fn put_under_data_only_parent_and_embed_preserve_topology() {
    let store = Store::new();
    store.put_data_only("/a", b"a").unwrap();
    store.put_data_only("/a/lazy_sib", b"s").unwrap();

    // Embedded put under a data-only parent upgrades /a first.
    store.put("/a/embedded_child", b"e").unwrap();

    let pos_a = store.position("/a").expect("/a must be auto-embedded");
    let pos_child = store.position("/a/embedded_child").unwrap();
    let pa = horon_engine::HyperbolicPoint::from_slice(&pos_a);
    let pc = horon_engine::HyperbolicPoint::from_slice(&pos_child);
    let dist = pa.hyperbolic_distance(&pc);
    assert!(
        (dist - FixedPoint::from_int(1)).abs() < FixedPoint::from_f64(0.01),
        "child should sit at distance tau=1 from parent, got {}",
        dist.to_f64()
    );

    // Both the pre-existing data-only sibling and the new embedded child survive.
    let mut kids = store.children("/a").unwrap();
    kids.sort();
    assert_eq!(
        kids,
        vec![
            "/a/embedded_child".to_string(),
            "/a/lazy_sib".to_string()
        ]
    );
    assert!(
        store.inner().shared_htt().validate(),
        "mixed embedded + data-only store must pass validate()"
    );
}

/// Regression: mutations (`put` update, `set_meta`, `set_semantic`) racing
/// `embed_existing` on the same key must never be lost during the swap.
#[test]
fn embed_existing_never_loses_concurrent_mutations() {
    use std::sync::Arc;
    use std::thread;

    for round in 0..25 {
        let store = Arc::new(Store::new());
        let key = format!("/r{round}/target");
        store.put_data_only(&key, b"initial").unwrap();

        let s1 = Arc::clone(&store);
        let k1 = key.clone();
        let s2 = Arc::clone(&store);
        let k2 = key.clone();

        let embedder = thread::spawn(move || {
            s1.embed_existing(&k1).unwrap();
        });
        let writer = thread::spawn(move || {
            s2.put(&k2, b"updated").unwrap();
            s2.set_meta(&k2, "tag", "kept").unwrap();
            s2.set_semantic(&k2, coords1(42.0)).unwrap();
        });

        embedder.join().unwrap();
        writer.join().unwrap();

        assert_eq!(store.get(&key).unwrap(), b"updated", "value update lost on round {round}");
        assert_eq!(
            store.get_meta(&key).unwrap().get("tag").map(String::as_str),
            Some("kept"),
            "metadata update lost on round {round}"
        );
        assert_eq!(
            store.get_semantic(&key).unwrap(),
            coords1(42.0),
            "semantic update lost on round {round}"
        );
        assert!(store.position(&key).is_ok());
    }
}

/// Regression: key normalization must be consistent across every Store method
/// (including `children()`, trailing slashes, and repeated slashes).
#[test]
fn key_normalization_is_consistent_across_api() {
    let store = Store::new();
    store.put("a/b/", b"val").unwrap();

    assert!(store.exists("/a/b"));
    assert!(store.exists("a/b"));
    assert!(store.exists("/a/b/"));
    assert!(store.exists("//a///b//"));
    assert_eq!(store.get("a/b/").unwrap(), b"val");
    assert_eq!(store.children("a").unwrap(), vec!["/a/b".to_string()]);
    assert_eq!(store.children("/a/").unwrap(), vec!["/a/b".to_string()]);
    assert_eq!(store.children("//a//").unwrap(), vec!["/a/b".to_string()]);
    assert!(store.inner().shared_htt().validate());
}

/// Regression: `neighbors_semantic` on a missing key must return `NotFound`,
/// not mask it into `InvalidOperation`.
#[test]
fn neighbors_semantic_missing_key_returns_not_found() {
    use horon_engine::StoreError;

    let store = Store::new();
    let err = store.neighbors_semantic("/does_not_exist", 3, 0..2).unwrap_err();
    assert!(
        matches!(err, StoreError::NotFound(_)),
        "expected NotFound for missing key, got {err:?}"
    );
}

/// Regression: inserting, upgrading, and removing tens of thousands of siblings
/// under a single parent must stay O(N), not O(N^2). Previously `add_child`
/// and `remove_child` scanned `children: Vec<GeometricSignature>` linearly,
/// making 40,000 siblings under one parent take >300 s.
#[test]
fn wide_parent_40k_siblings_is_linear_not_quadratic() {
    use std::time::Instant;

    let store = Store::new();
    const N: usize = 40_000;

    let start = Instant::now();
    store.put_data_only("/wide", b"parent").unwrap();
    for i in 0..N {
        store
            .put_data_only(&format!("/wide/k_{i:05}"), b"v")
            .unwrap();
    }
    let insert_elapsed = start.elapsed();
    assert_eq!(store.children("/wide").unwrap().len(), N);
    assert!(
        insert_elapsed.as_secs() < 10,
        "40,000 sibling inserts under one parent took {:?} (O(N^2) regression!)",
        insert_elapsed
    );

    // Upgrade a subset in place (exercises `replace_child` through the index).
    for i in 0..32 {
        store.embed_existing(&format!("/wide/k_{i:05}")).unwrap();
    }
    assert_eq!(store.children("/wide").unwrap().len(), N);

    // Bulk removal from the wide parent must also stay O(N).
    let rem_start = Instant::now();
    for i in 0..5_000 {
        store.remove(&format!("/wide/k_{i:05}")).unwrap();
    }
    let rem_elapsed = rem_start.elapsed();
    assert_eq!(store.children("/wide").unwrap().len(), N - 5_000);
    assert!(
        rem_elapsed.as_secs() < 10,
        "5,000 sibling removals from a 40k parent took {:?} (O(N^2) regression!)",
        rem_elapsed
    );
    assert!(store.inner().shared_htt().validate());
}

/// Exact fixed-point coordinates from decimal literals.
fn fp(vals: &[f64]) -> Vec<g_math::fixed_point::Q64_64> {
    vals.iter().map(|&v| g_math::fixed_point::Q64_64::from_f64(v)).collect()
}
