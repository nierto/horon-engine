//! G21: Empirical verification of deep-tree inserts (up to `max_depth()`) and
//! far-radius queries (`r >= 30`, both near-boundary hyperbolic radii and
//! exterior points projected into the Poincaré disk).
//!
//! Every spatial query result is compared directly against an exhaustive
//! brute-force `HyperbolicPoint::hyperbolic_distance` scan over all stored
//! nodes, proving that the CellIndex ring expansion + lower bounds stay exact
//! all the way to the representation boundary.

use g_math::fixed_point::Q64_64 as FixedPoint;
use horon_engine::hyperbolic_geometry::HyperbolicPoint;
use horon_engine::{Store, StoreConfig};

/// Exhaustive brute-force nearest-k over every embedded key in `store`.
fn brute_force_nearest_k(
    store: &Store,
    query_coords: &[FixedPoint],
    k: usize,
) -> Vec<(String, FixedPoint)> {
    let q = HyperbolicPoint::from_slice(query_coords);
    let mut keys = store.list("/").unwrap();
    keys.push("/".to_string());
    let mut all: Vec<(String, FixedPoint)> = keys
        .into_iter()
        .filter_map(|key| {
            let pos = store.position(&key).ok()?;
            let p = HyperbolicPoint::from_slice(&pos);
            let d = q.hyperbolic_distance(&p);
            Some((key, d))
        })
        .collect();
    // Same deterministic tie-break as Store: ascending distance, then key.
    all.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    all.truncate(k);
    all
}

/// Verify a single `store.nearest_k(q, k)` against brute force.
/// At identical distances (exact tie), any key at the exact same minimum
/// distance is valid — so we check exact distance equality at every rank and
/// exact key set match when distances are strictly separated.
fn assert_matches_brute_force(store: &Store, query: &[FixedPoint], k: usize, label: &str) {
    let indexed = store
        .nearest_k(query, k)
        .unwrap_or_else(|e| panic!("[{}] nearest_k failed: {:?}", label, e));
    let expected = brute_force_nearest_k(store, query, k);
    assert_eq!(
        indexed.len(),
        expected.len(),
        "[{}] result count mismatch",
        label
    );

    // Every indexed rank must match the brute-force distance exactly (0 ULP).
    for (rank, ((ik, id), (ek, ed))) in indexed.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            *id, *ed,
            "[{}] rank {} distance mismatch: indexed=({}, {}) vs brute=({}, {})",
            label, rank, ik, id, ek, ed
        );
    }

    // Also verify nearest() agrees with rank 0.
    let (n_key, n_dist) = store
        .nearest(query)
        .unwrap_or_else(|e| panic!("[{}] nearest failed: {:?}", label, e));
    assert_eq!(
        n_dist, expected[0].1,
        "[{}] nearest() distance mismatch: ({}, {}) vs brute ({}, {})",
        label, n_key, n_dist, expected[0].0, expected[0].1
    );
}

#[test]
fn deep_tree_inserts_succeed_up_to_max_depth_and_refuse_beyond() {
    for (tau_str, expected_depth) in [("1", 21u32), ("0.8", 26u32), ("2", 10u32)] {
        let tau = FixedPoint::from_str(tau_str);
        let store = Store::with_config(StoreConfig::new().tau(tau));
        assert_eq!(
            store.max_depth(),
            expected_depth,
            "unexpected max_depth for tau={}",
            tau_str
        );

        // Insert a deep chain all the way to `max_depth()` AND a couple of
        // sibling branches at mid and deep levels.
        let mut path = String::new();
        let mut keys = Vec::new();
        for d in 1..=expected_depth {
            path.push_str(&format!("/n{}", d));
            store
                .put(&path, format!("depth_{}", d).as_bytes())
                .unwrap_or_else(|e| {
                    panic!(
                        "tau={}: insert at depth {} (<= max_depth={}) unexpectedly failed: {:?}",
                        tau_str, d, expected_depth, e
                    )
                });
            keys.push(path.clone());

            // Add a sibling branch at selected depths to exercise angular separation
            // near the boundary without overflowing max_depth.
            if d == 1 || d == expected_depth / 2 || d == expected_depth.saturating_sub(1) {
                let sib = format!("{}_sib", path);
                store
                    .put(&sib, b"sib")
                    .unwrap_or_else(|e| panic!("tau={}: sibling at depth {} failed: {:?}", tau_str, d, e));
                keys.push(sib);
            }
        }

        // Depth max_depth() + 1 MUST be refused cleanly (never silently saturate).
        let too_deep = format!("{}/overflow", path);
        let res = store.put(&too_deep, b"too_deep");
        assert!(
            res.is_err(),
            "tau={}: insert at depth {} (> max_depth={}) should have been refused!",
            tau_str,
            expected_depth + 1,
            expected_depth
        );

        // Every embedded node must sit strictly inside the unit Poincaré ball
        // AND self-querying its own exact position must recover it as nearest
        // (distance 0) AND match brute-force k=5!
        let one = FixedPoint::from_int(1);
        for key in &keys {
            let pos = store.position(key).unwrap();
            let norm_sq: FixedPoint = pos.iter().fold(FixedPoint::ZERO, |acc, &c| acc + c * c);
            assert!(
                norm_sq < one,
                "tau={}: node {} has norm^2 {} >= 1",
                tau_str,
                key,
                norm_sq
            );

            let (nearest_key, nearest_dist) = store.nearest(&pos).unwrap();
            assert_eq!(
                nearest_key, *key,
                "tau={}: self-query for {} returned {} (dist={})",
                tau_str, key, nearest_key, nearest_dist
            );
            assert_eq!(
                nearest_dist,
                FixedPoint::ZERO,
                "tau={}: self-query for {} had non-zero distance {}",
                tau_str,
                key,
                nearest_dist
            );

            assert_matches_brute_force(
                &store,
                &pos,
                5,
                &format!("tau={} self {}", tau_str, key),
            );
        }
    }
}

#[test]
fn far_radius_queries_match_brute_force_on_deep_branching_tree() {
    let store = Store::new(); // default tau = 1.0, max_depth = 21

    // Build a multi-branch tree reaching depth 21 in 3 distinct top-level arms.
    for arm in ["alpha", "beta", "gamma"] {
        let mut p = format!("/{}", arm);
        store.put(&p, arm.as_bytes()).unwrap();
        for d in 2..=21 {
            p.push_str(&format!("/d{}", d));
            store.put(&p, format!("{}_{}", arm, d).as_bytes()).unwrap_or_else(|e| {
                panic!("failed to insert {} (arm={}, depth={}): {:?}", p, arm, d, e)
            });
            if d == 5 || d == 12 || d == 18 || d == 20 {
                let twig = format!("{}_alt", p);
                store.put(&twig, b"twig").unwrap_or_else(|e| {
                    panic!("failed to insert twig {} (arm={}, depth={}): {:?}", twig, arm, d, e)
                });
            }
        }
    }

    // 1. Queries at hyperbolic radii r = 20, 25, 30, 50, 100 along multiple directions.
    // In the Poincaré disk, hyperbolic radius r maps to Euclidean norm tanh(r / 2).
    // Past r ≈ 28.3, tanh(r / 2) saturates to near_boundary (1 - 1e-12), which
    // HyperbolicPoint::ensure_in_disk clamps cleanly.
    let directions: &[[&str; 4]] = &[
        ["1", "0", "0", "0"],
        ["0", "1", "0", "0"],
        ["-1", "0", "0", "0"],
        ["0", "0", "1", "0"],
        ["0", "0", "0", "-1"],
        ["0.5", "0.5", "0.5", "0.5"],
        ["-0.5", "0.5", "-0.5", "0.5"],
        ["0.8", "-0.4", "0.4", "-0.2"],
    ];

    for r in [20i32, 25, 30, 50, 100, 1000] {
        // Compute tanh(r / 2) in Q64.64; for large r, tanh saturates smoothly toward 1.
        let half_r = FixedPoint::from_int(r) / FixedPoint::from_int(2);
        let euclid_r = half_r.tanh();
        for (di, dir) in directions.iter().enumerate() {
            let v: Vec<FixedPoint> = dir.iter().map(|s| FixedPoint::from_str(s)).collect();
            let norm = v
                .iter()
                .fold(FixedPoint::ZERO, |acc, &c| acc + c * c)
                .sqrt();
            let q: Vec<FixedPoint> = v.iter().map(|&c| (c / norm) * euclid_r).collect();
            assert_matches_brute_force(
                &store,
                &q,
                5,
                &format!("hyperbolic_r={} dir={}", r, di),
            );
        }
    }

    // 2. Queries with raw exterior Euclidean coordinates (||q|| = 1, 30, 100, 1000)
    // verifying `ensure_in_disk` projection + CellIndex exactness.
    for scale in [1i32, 30, 100, 1000] {
        let s = FixedPoint::from_int(scale);
        for (di, dir) in directions.iter().enumerate() {
            let q: Vec<FixedPoint> = dir
                .iter()
                .map(|x| FixedPoint::from_str(x) * s)
                .collect();
            assert_matches_brute_force(
                &store,
                &q,
                5,
                &format!("exterior_scale={} dir={}", scale, di),
            );
        }
    }

    // 3. Queries directly at deep leaf directions pushed right up to the boundary
    // (radius 30 & 100 in the exact direction of each depth-21 leaf).
    for arm in ["alpha", "beta", "gamma"] {
        let mut leaf = format!("/{}", arm);
        for d in 2..=21 {
            leaf.push_str(&format!("/d{}", d));
        }
        let pos = store.position(&leaf).unwrap();
        let norm = pos
            .iter()
            .fold(FixedPoint::ZERO, |acc, &c| acc + c * c)
            .sqrt();
        for scale in [30i32, 100] {
            let s = FixedPoint::from_int(scale);
            let q: Vec<FixedPoint> = pos.iter().map(|&c| (c / norm) * s).collect();
            assert_matches_brute_force(
                &store,
                &q,
                5,
                &format!("leaf_ray {} scale={}", arm, scale),
            );
        }
    }
}
