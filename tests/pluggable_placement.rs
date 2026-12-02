//! G29 verification suite: minimal pluggable `PlacementProvider` seam,
//! `put_with_position` / `set_position` hooks, coincident-coordinate safety,
//! and automatic non-planar (`d > 2`) hyperbolic VP-tree routing with 0-ULP
//! exactness.

use std::sync::Arc;

use g_math::fixed_point::Q64_64 as FixedPoint;
use horon_engine::{HyperbolicPoint, PlacementContext, PlacementProvider, Store, StoreConfig};

fn fp(v: f64) -> FixedPoint {
    FixedPoint::from_f64(v)
}

fn pt4(a: f64, b: f64, c: f64, d: f64) -> [FixedPoint; 4] {
    [fp(a), fp(b), fp(c), fp(d)]
}

#[test]
fn automatic_non_planar_routing_switches_cleanly_and_reverts_to_cell_index() {
    let store = Store::new();
    store.put("/a/1", b"one").unwrap();
    store.put("/b/2", b"two").unwrap();
    assert!(!store.uses_non_planar_index(), "Sarkar tree stays planar");

    // Planar custom placement keeps CellIndex active.
    store.put_with_position("/p/planar", b"p", &pt4(0.3, -0.2, 0.0, 0.0)).unwrap();
    assert!(!store.uses_non_planar_index());

    // Non-planar d > 2 placement switches automatically to hyperbolic VP-tree.
    store.put_with_position("/np/one", b"np1", &pt4(0.1, 0.1, 0.45, -0.25)).unwrap();
    assert!(store.uses_non_planar_index());

    // Moving it back into the 2D plane reverts to CellIndex!
    store.set_position("/np/one", &pt4(0.1, 0.1, 0.0, 0.0)).unwrap();
    assert!(!store.uses_non_planar_index());

    // Moving it off-plane again, then deleting it, also reverts to CellIndex!
    store.set_position("/np/one", &pt4(0.1, 0.1, 0.0, 0.5)).unwrap();
    assert!(store.uses_non_planar_index());
    store.remove("/np/one").unwrap();
    assert!(!store.uses_non_planar_index());
}

#[test]
fn non_planar_4d_vp_tree_matches_brute_force_knn_and_radius_exactly() {
    let store = Store::new();

    // Populate 80 nodes spread across all 4 Poincaré dimensions, including
    // deliberate pairs with identical (x0, x1) but opposite (x2, x3).
    let mut keys = vec!["/".to_string()];
    for i in 0..80usize {
        let key = format!("/d4/node_{:03}", i);
        let x0 = ((i % 5) as f64 - 2.0) * 0.15;
        let x1 = (((i / 5) % 4) as f64 - 1.5) * 0.15;
        let x2 = (((i / 20) % 2) as f64 * 2.0 - 1.0) * (0.20 + (i % 7) as f64 * 0.04);
        let x3 = if i % 2 == 0 { 0.35 } else { -0.35 };
        store.put_with_position(&key, key.as_bytes(), &pt4(x0, x1, x2, x3)).unwrap();
        keys.push(key);
    }
    assert!(store.uses_non_planar_index());

    // Also include auto-created ancestor "/d4".
    if !keys.contains(&"/d4".to_string()) {
        keys.push("/d4".to_string());
    }

    let all_pts: Vec<(String, HyperbolicPoint)> = keys
        .iter()
        .map(|k| (k.clone(), HyperbolicPoint::from_slice(&store.position(k).unwrap())))
        .collect();

    // Test 12 diverse 4D queries against brute-force hyperbolic distances.
    let queries = [
        pt4(0.0, 0.0, 0.3, 0.3),
        pt4(0.0, 0.0, -0.3, -0.3),
        pt4(0.25, -0.15, 0.4, -0.35),
        pt4(-0.3, 0.2, -0.35, 0.35),
        pt4(0.15, 0.15, 0.0, -0.4),
        pt4(-0.15, -0.15, 0.45, 0.2),
    ];

    for q in &queries {
        let q_pt = HyperbolicPoint::from_slice(q);
        let mut expected: Vec<(String, FixedPoint)> = all_pts
            .iter()
            .map(|(k, p)| (k.clone(), q_pt.hyperbolic_distance(p)))
            .collect();
        expected.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

        // k-NN exact parity (check distance multiset + exact distances).
        let got_k = store.nearest_k(q, 8).unwrap();
        assert_eq!(got_k.len(), 8);
        for (i, ((gk, gd), (ek, ed))) in got_k.iter().zip(expected.iter().take(8)).enumerate() {
            assert_eq!(
                gd, ed,
                "k-NN distance mismatch at rank {} for query {:?}: got ({}, {}) vs expected ({}, {})",
                i, q, gk, gd.to_f64(), ek, ed.to_f64()
            );
        }

        // Single nearest matches rank 0.
        let (n_key, n_dist) = store.nearest(q).unwrap();
        assert_eq!(n_dist, expected[0].1);
        assert_eq!(n_key, got_k[0].0);
    }

    // Exact radius query (`find_within`) parity against brute force.
    let anchor = "/d4/node_017";
    let anchor_pt = HyperbolicPoint::from_slice(&store.position(anchor).unwrap());
    for radius_f in [0.5, 1.2, 2.5] {
        let radius = fp(radius_f);
        let mut expected_keys: Vec<String> = all_pts
            .iter()
            .filter(|(k, p)| k != anchor && anchor_pt.hyperbolic_distance(p) <= radius)
            .map(|(k, _)| k.clone())
            .collect();
        expected_keys.sort();

        let mut got_keys = store.find_within(anchor, radius).unwrap();
        got_keys.sort();
        assert_eq!(
            got_keys, expected_keys,
            "find_within mismatch on 4D VP-tree at radius {}",
            radius_f
        );
    }
}

struct HybridTestProvider;

impl PlacementProvider for HybridTestProvider {
    fn place(&self, ctx: &PlacementContext<'_>) -> Option<HyperbolicPoint> {
        if ctx.key.starts_with("/learned/") {
            // Deterministic 4D non-planar embedding keyed by child_index.
            let x2 = FixedPoint::from_f64(0.15 + (ctx.child_index as f64) * 0.05);
            let x3 = FixedPoint::from_f64(-0.20);
            Some(HyperbolicPoint::from_slice(&[
                FixedPoint::from_f64(0.10),
                FixedPoint::from_f64(0.05),
                x2,
                x3,
            ]))
        } else {
            None // Fall back to classic Sarkar placement
        }
    }
}

#[test]
fn placement_provider_seam_supports_custom_and_sarkar_fallback() {
    let cfg = StoreConfig::new().placement_provider(Arc::new(HybridTestProvider));
    let store = Store::with_config(cfg);

    store.put("/sarkar/a", b"sa").unwrap();
    assert!(!store.uses_non_planar_index());

    store.put("/learned/x", b"lx").unwrap();
    store.put("/learned/y", b"ly").unwrap();
    assert!(store.uses_non_planar_index());

    let px = store.position("/learned/x").unwrap();
    assert_eq!(px[2], fp(0.15));
    assert_eq!(px[3], fp(-0.20));
    let py = store.position("/learned/y").unwrap();
    assert_eq!(py[2], fp(0.20));
    assert_eq!(py[3], fp(-0.20));

    // Data & hierarchy APIs untouched.
    assert_eq!(store.get("/learned/x").unwrap(), b"lx");
    assert_eq!(store.get("/sarkar/a").unwrap(), b"sa");
    assert_eq!(store.children("/learned").unwrap().len(), 2);
}

#[test]
fn set_position_preserves_parent_children_metadata_and_handles_coincident_points() {
    let store = Store::new();
    store.put("/branch/c1", b"child1").unwrap();
    store.put("/branch/c2", b"child2").unwrap();
    store.set_meta("/branch", "owner", "core").unwrap();
    let sem = [fp(0.5), fp(0.75)]
        .iter()
        .flat_map(|v| v.raw().to_le_bytes())
        .collect::<Vec<u8>>();
    store.set_semantic("/branch", sem.clone()).unwrap();

    // Move internal parent node "/branch" to a 4D point.
    store.set_position("/branch", &pt4(0.2, 0.2, 0.3, -0.1)).unwrap();
    assert!(store.uses_non_planar_index());
    assert_eq!(store.position("/branch").unwrap(), pt4(0.2, 0.2, 0.3, -0.1));
    assert_eq!(store.get_meta("/branch").unwrap().get("owner").map(String::as_str), Some("core"));
    assert_eq!(store.get_semantic("/branch").unwrap(), sem);
    assert_eq!(store.get("/branch/c1").unwrap(), b"child1");
    assert_eq!(store.children("/branch").unwrap().len(), 2);

    // Upgrade a data-only node directly via set_position.
    store.put_data_only("/branch/lazy", b"lazy-data").unwrap();
    assert!(store.position("/branch/lazy").is_err());
    store.set_position("/branch/lazy", &pt4(-0.1, 0.2, 0.1, 0.2)).unwrap();
    assert_eq!(store.get("/branch/lazy").unwrap(), b"lazy-data");
    assert_eq!(store.position("/branch/lazy").unwrap(), pt4(-0.1, 0.2, 0.1, 0.2));

    // Coincident coordinates for two distinct keys must not collide or overwrite!
    let shared = pt4(0.25, -0.25, 0.25, 0.25);
    store.put_with_position("/dup/a", b"alpha", &shared).unwrap();
    store.put_with_position("/dup/b", b"beta", &shared).unwrap();
    assert_eq!(store.get("/dup/a").unwrap(), b"alpha");
    assert_eq!(store.get("/dup/b").unwrap(), b"beta");
    let near = store.nearest_k(&shared, 2).unwrap();
    let near_keys: Vec<&str> = near.iter().map(|(k, _)| k.as_str()).collect();
    assert!(near_keys.contains(&"/dup/a") && near_keys.contains(&"/dup/b"));
    assert_eq!(near[0].1.raw(), 0);
    assert_eq!(near[1].1.raw(), 0);

    // Dimension mismatch and exterior/boundary points rejected cleanly.
    assert!(store.put_with_position("/bad/dim", b"x", &[fp(0.1), fp(0.2)]).is_err());
    assert!(store.set_position("/branch", &[fp(0.1), fp(0.2)]).is_err());
    assert!(store.put_with_position("/bad/boundary", b"x", &pt4(0.999999999999, 0.0, 0.0, 0.0)).is_err());
    assert!(!store.exists("/bad/boundary"));
}

#[test]
fn non_planar_vp_index_invalidates_on_reposition_root_move_and_concurrency() {
    use std::thread;

    let store = Arc::new(Store::new());
    let p1 = pt4(0.10, 0.10, 0.40, 0.20);
    let p2 = pt4(-0.20, 0.15, -0.35, -0.25);
    let p3 = pt4(0.05, -0.10, 0.50, -0.30);

    store.put_with_position("/np/a", b"a", &p1).unwrap();
    store.put_with_position("/np/b", b"b", &p2).unwrap();
    assert!(store.uses_non_planar_index());

    // Warm vp_index by querying right at p1 -> must return /np/a at dist 0.
    let (k_before, d_before) = store.nearest(&p1).unwrap();
    assert_eq!(k_before, "/np/a");
    assert_eq!(d_before.raw(), 0);

    // Move /np/a from one non-planar point (p1) to ANOTHER non-planar point (p3).
    // Cached vp_index MUST invalidate immediately AND non_planar_count must stay exact!
    store.set_position("/np/a", &p3).unwrap();
    assert!(store.uses_non_planar_index());
    let (k_new, d_new) = store.nearest(&p3).unwrap();
    assert_eq!(k_new, "/np/a");
    assert_eq!(d_new.raw(), 0);
    let (k_old, d_old) = store.nearest(&p1).unwrap();
    assert!(d_old.raw() > 0, "stale vp_index returned distance 0 at old pos for {}", k_old);

    // Moving root "/" to a non-planar point and back to origin works cleanly.
    let root_np = pt4(0.0, 0.0, 0.25, 0.0);
    store.set_position("/", &root_np).unwrap();
    assert_eq!(store.position("/").unwrap(), root_np);
    assert_eq!(store.nearest(&root_np).unwrap().0, "/");
    store.set_position("/", &pt4(0.0, 0.0, 0.0, 0.0)).unwrap();

    // Concurrent readers querying nearest_k while writers repeatedly reposition 4D nodes.
    let mut handles = Vec::new();
    for w in 0..2usize {
        let s = Arc::clone(&store);
        handles.push(thread::spawn(move || {
            let key = if w == 0 { "/np/a" } else { "/np/b" };
            for step in 0..40usize {
                let z = 0.1 + (step % 7) as f64 * 0.05;
                let sign = if w == 0 { 1.0 } else { -1.0 };
                s.set_position(key, &pt4(0.1 * sign, -0.1 * sign, z * sign, 0.15))
                    .unwrap();
            }
        }));
    }
    for _ in 0..4usize {
        let s = Arc::clone(&store);
        handles.push(thread::spawn(move || {
            for step in 0..60usize {
                let q = pt4(0.05, 0.05, (step % 5) as f64 * 0.08, 0.1);
                let hits = s.nearest_k(&q, 3).unwrap();
                assert!(!hits.is_empty());
                for win in hits.windows(2) {
                    assert!(win[0].1 <= win[1].1);
                }
            }
        }));
    }
    for h in handles {
        h.join().expect("concurrent non-planar worker panicked");
    }

    // Removing BOTH non-planar nodes MUST revert `uses_non_planar_index()` cleanly to false
    // (proves zero count drift or underflow across dozens of non-planar -> non-planar moves!).
    store.remove("/np/a").unwrap();
    assert!(store.uses_non_planar_index());
    store.remove("/np/b").unwrap();
    assert!(
        !store.uses_non_planar_index(),
        "non_planar_count drifted after repeated non-planar moves!"
    );
}
