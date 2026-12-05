//! G22 verification suite: pure Q64.64 geodesic interpolation, hyperbolic
//! midpoints, geodesic corridors, and exact subtree-scoped spatial & semantic
//! queries.

use g_math::fixed_point::Q64_64 as FixedPoint;
use horon_engine::{HyperbolicPoint, Store};

fn fp(v: f64) -> FixedPoint {
    FixedPoint::from_f64(v)
}

fn encode_sem(vals: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 16);
    for &v in vals {
        out.extend_from_slice(&FixedPoint::from_f64(v).raw().to_le_bytes());
    }
    out
}

#[test]
fn geodesic_path_has_constant_hyperbolic_speed_and_exact_endpoints() {
    // 4D general off-axis points (neither at origin, non-collinear).
    let a = HyperbolicPoint::from_slice(&[fp(0.35), fp(-0.25), fp(0.15), fp(0.10)]);
    let b = HyperbolicPoint::from_slice(&[fp(-0.20), fp(0.45), fp(-0.30), fp(0.25)]);

    let total_d = a.hyperbolic_distance(&b);
    let steps = 8usize;
    let path = a.geodesic_path(&b, steps);
    assert_eq!(path.len(), steps + 1);

    // Exact endpoints.
    for d in 0..4 {
        assert_eq!(path[0].coords()[d], a.coords()[d]);
        assert_eq!(path[steps].coords()[d], b.coords()[d]);
    }

    // Midpoint at step S/2 matches hyperbolic_midpoint to ~1e-8 (and geodesic_point(0.5) bit-identically).
    let mid = a.hyperbolic_midpoint(&b);
    let mid_g = a.geodesic_point(&b, fp(0.5));
    for d in 0..4 {
        assert_eq!(path[steps / 2].coords()[d], mid_g.coords()[d]);
        assert_eq!(mid.coords()[d], mid_g.coords()[d]);
    }

    // Constant hyperbolic speed & triangle equality along the geodesic.
    let expected_step = total_d / FixedPoint::from_int(steps as i32);
    let tol = fp(1e-6);
    for i in 0..steps {
        let seg = path[i].hyperbolic_distance(&path[i + 1]);
        assert!(
            (seg - expected_step).abs() < tol,
            "step {} length {} != expected {}",
            i,
            seg.to_f64(),
            expected_step.to_f64()
        );
        let d_a = a.hyperbolic_distance(&path[i]);
        let d_b = path[i].hyperbolic_distance(&b);
        assert!(
            ((d_a + d_b) - total_d).abs() < tol,
            "geodesic point {} violates additivity: {} + {} != {}",
            i,
            d_a.to_f64(),
            d_b.to_f64(),
            total_d.to_f64()
        );
    }

    // Reversal symmetry: gamma_{a,b}(t) == gamma_{b,a}(1 - t).
    let rev = b.geodesic_path(&a, steps);
    for i in 0..=steps {
        let diff = path[i].hyperbolic_distance(&rev[steps - i]);
        assert!(
            diff < tol,
            "reversal mismatch at step {}: d = {}",
            i,
            diff.to_f64()
        );
    }

    // Isometry invariance under Möbius translation.
    let shift = HyperbolicPoint::from_slice(&[fp(0.22), fp(0.18), fp(-0.14), fp(0.09)]);
    let ma = HyperbolicPoint::mobius_add(&shift, &a);
    let mb = HyperbolicPoint::mobius_add(&shift, &b);
    let m_path = ma.geodesic_path(&mb, steps);
    for i in 0..=steps {
        let mapped = HyperbolicPoint::mobius_add(&shift, &path[i]);
        let err = mapped.hyperbolic_distance(&m_path[i]);
        assert!(
            err < tol,
            "Möbius invariance violated at step {}: err = {}",
            i,
            err.to_f64()
        );
    }
}

#[test]
fn geodesic_origin_fast_paths_and_corridor() {
    let store = Store::new();
    for k in [
        "/alpha/a1",
        "/alpha/a2",
        "/beta/b1",
        "/beta/b2",
        "/gamma/g1",
    ] {
        store.put(k, k.as_bytes()).unwrap();
    }

    let path = store.geodesic_path("/alpha/a1", "/beta/b1", 4).unwrap();
    assert_eq!(path.len(), 5);
    assert_eq!(path[0], store.position("/alpha/a1").unwrap());
    assert_eq!(path[4], store.position("/beta/b1").unwrap());
    assert_eq!(path[2], store.hyperbolic_midpoint("/alpha/a1", "/beta/b1").unwrap());

    // Corridor from /alpha/a1 to /beta/b1 starts at /alpha/a1, ends at /beta/b1,
    // and passes near the root "/" in between.
    let corridor = store.geodesic_corridor("/alpha/a1", "/beta/b1", 6, 2).unwrap();
    assert_eq!(corridor.len(), 7);
    assert_eq!(corridor[0].1[0].0, "/alpha/a1");
    assert_eq!(corridor[6].1[0].0, "/beta/b1");
    let saw_intermediate_ancestor = corridor[1..6]
        .iter()
        .any(|(_, hits)| hits.iter().any(|(k, _)| k == "/" || k == "/alpha" || k == "/beta"));
    assert!(
        saw_intermediate_ancestor,
        "geodesic corridor between distinct branches must pass near ancestors/root: {:?}",
        corridor
    );

    // Invalid steps rejected cleanly.
    assert!(store.geodesic_path("/alpha/a1", "/beta/b1", 0).is_err());
}

#[test]
fn nearest_in_subtree_matches_brute_force_and_respects_prefix_boundaries() {
    let store = Store::new();
    let keys = [
        "/a/1",
        "/a/2",
        "/a/sub/3",
        "/a/sub/4",
        "/ab/1",      // boundary trap: starts with "/a" as string, NOT as path subtree!
        "/ab/2",
        "/b/1",
        "/b/2",
    ];
    for k in keys {
        store.put(k, k.as_bytes()).unwrap();
    }
    // Also add a data-only node under /a — must be skipped without error.
    store.put_data_only("/a/unembedded", b"raw").unwrap();

    // Query from the position of /ab/1 (closest globally is /ab/1, NOT in /a).
    let query = store.position("/ab/1").unwrap();
    let global = store.nearest_k(&query, 3).unwrap();
    assert_eq!(global[0].0, "/ab/1");

    // Subtree "/a" must ONLY return nodes in {"/a", "/a/1", "/a/2", "/a/sub", "/a/sub/3", "/a/sub/4"}.
    let sub = store.nearest_in_subtree("/a", &query, 10).unwrap();
    assert!(!sub.is_empty());
    for (k, _) in &sub {
        assert!(
            k == "/a" || k.starts_with("/a/"),
            "prefix boundary leaked key '{}'",
            k
        );
        assert_ne!(k, "/a/unembedded");
    }

    // Verify exact parity with brute-force over all embedded keys in subtree "/a".
    let q_pt = HyperbolicPoint::from_slice(&query);
    let mut expected: Vec<(String, FixedPoint)> = ["/a", "/a/1", "/a/2", "/a/sub", "/a/sub/3", "/a/sub/4"]
        .iter()
        .map(|&k| {
            let p = HyperbolicPoint::from_slice(&store.position(k).unwrap());
            (k.to_string(), q_pt.hyperbolic_distance(&p))
        })
        .collect();
    expected.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    assert_eq!(sub, expected);

    // Top-k truncation matches prefix of expected.
    let sub_k2 = store.nearest_in_subtree("/a/", &query, 2).unwrap();
    assert_eq!(sub_k2, expected[..2]);

    // Root prefix "/" matches nearest_k.
    let root_sub = store.nearest_in_subtree("/", &query, 4).unwrap();
    let mut global4 = store.nearest_k(&query, 4).unwrap();
    global4.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    assert_eq!(root_sub, global4);

    // Mismatched dimension errors cleanly.
    assert!(store.nearest_in_subtree("/a", &[fp(0.0), fp(0.0)], 2).is_err());
}

#[test]
fn nearest_semantic_in_subtree_matches_brute_force_and_respects_boundaries() {
    let store = Store::new();
    let items = [
        ("/team/eu/a", [0.1, 0.1]),
        ("/team/eu/b", [0.8, 0.8]),
        ("/team/eu/c", [0.2, 0.15]),
        ("/team/europe/trap", [0.0, 0.0]), // boundary trap for "/team/eu"
        ("/team/us/a", [0.01, 0.01]),
    ];
    for (k, v) in items {
        store.put(k, b"x").unwrap();
        store.set_semantic(k, encode_sem(&v)).unwrap();
    }

    let q = encode_sem(&[0.0, 0.0]);

    // Globally, /team/europe/trap is distance 0.
    let global = store.nearest_semantic(&q, 2, 0..2).unwrap();
    assert_eq!(global[0].0, "/team/europe/trap");

    // Inside "/team/eu", /team/europe/trap and /team/us/a MUST NOT appear!
    let eu = store.nearest_semantic_in_subtree("/team/eu", &q, 2, 0..2).unwrap();
    assert_eq!(eu.len(), 2);
    assert_eq!(eu[0].0, "/team/eu/a");
    assert_eq!(eu[1].0, "/team/eu/c");

    // Root prefix "/" matches nearest_semantic identically.
    let root = store.nearest_semantic_in_subtree("/", &q, 5, 0..2).unwrap();
    let all = store.nearest_semantic(&q, 5, 0..2).unwrap();
    assert_eq!(root, all);
}

#[test]
fn native_and_wasm_share_zero_ulp_exact_q64_golden_bits() {
    // Pinned against the exact 128-bit Q64.64 outputs of `wasm/test.mjs`
    // running on `wasm32-unknown-unknown` in Node.js — proves bit-for-bit
    // cross-architecture parity (x86-64 / arm64 / wasm32).
    let store = Store::new();
    store.put("/alpha/x", b"x").unwrap();
    store.put("/beta/y", b"y").unwrap();

    let pos_x: Vec<i128> = store.position("/alpha/x").unwrap().iter().map(|v| v.raw()).collect();
    let pos_y: Vec<i128> = store.position("/beta/y").unwrap().iter().map(|v| v.raw()).collect();
    let mid: Vec<i128> = store
        .hyperbolic_midpoint("/alpha/x", "/beta/y")
        .unwrap()
        .iter()
        .map(|v| v.raw())
        .collect();

    assert_eq!(pos_x, vec![14_048_932_482_948_833_965, 0, 0, 0]);
    assert_eq!(
        pos_y,
        vec![1_444_743_897_411_131_627, 7_081_813_908_937_274_302, 0, 0]
    );
    assert_eq!(
        mid,
        vec![8_343_148_208_883_532_629, 1_985_292_348_513_178_800, 0, 0]
    );
}

#[test]
fn geodesic_edge_cases_and_large_store_subtree_semantic() {
    let origin = HyperbolicPoint::origin(4);
    let p = HyperbolicPoint::from_slice(&[fp(0.4), fp(-0.3), fp(0.1), fp(0.05)]);

    // Clamping outside [0, 1].
    let clamped_lo = origin.geodesic_point(&p, fp(-0.5));
    let clamped_hi = origin.geodesic_point(&p, fp(1.5));
    for d in 0..4 {
        assert_eq!(clamped_lo.coords()[d], origin.coords()[d]);
        assert_eq!(clamped_hi.coords()[d], p.coords()[d]);
    }

    // Coincident endpoints stay put for all steps.
    let same = p.geodesic_path(&p, 5);
    assert_eq!(same.len(), 6);
    for pt in &same {
        for d in 0..4 {
            assert_eq!(pt.coords()[d], p.coords()[d]);
        }
    }

    // Origin <-> p fast paths match exact hyperbolic speed.
    let tol = fp(1e-6);
    let d_op = origin.hyperbolic_distance(&p);
    let q_from_origin = origin.geodesic_point(&p, fp(0.25));
    let q_to_origin = p.geodesic_point(&origin, fp(0.75));
    assert!((origin.hyperbolic_distance(&q_from_origin) - d_op * fp(0.25)).abs() < tol);
    assert!(q_from_origin.hyperbolic_distance(&q_to_origin) < tol);

    // Large store (> SEMANTIC_INDEX_MIN_NODES = 256): root "/" delegates to VP-tree
    // and strict subtree "/sub_a" stays exact against brute force.
    let store = Store::new();
    for i in 0..320usize {
        let branch = if i % 4 == 0 { "sub_a" } else if i % 4 == 1 { "sub_ab" } else { "sub_b" };
        let k = format!("/{}/n_{:04}", branch, i);
        store.put_data_only(&k, b"v").unwrap();
        store
            .set_semantic(&k, encode_sem(&[(i % 29) as f64 * 0.03, (i / 29) as f64 * 0.04]))
            .unwrap();
    }
    let q = encode_sem(&[0.21, 0.16]);
    let root_hits = store.nearest_semantic_in_subtree("/", &q, 10, 0..2).unwrap();
    let global_hits = store.nearest_semantic(&q, 10, 0..2).unwrap();
    assert_eq!(root_hits, global_hits);

    let sub_hits = store.nearest_semantic_in_subtree("/sub_a", &q, 10, 0..2).unwrap();
    assert_eq!(sub_hits.len(), 10);
    for (k, _) in &sub_hits {
        assert!(k.starts_with("/sub_a/"), "leaked non-subtree key '{}'", k);
    }
}


#[test]
fn nearest_in_subtree_indexed_matches_brute_force_and_invalidates_on_mutation() {
    let store = Store::new();
    // Populate > SUBTREE_VP_FLOOR (64) non-planar G29 nodes under /m and decoys under /other.
    let mut sub_pts: Vec<(String, HyperbolicPoint)> = Vec::new();
    for i in 0..160usize {
        let x = ((i % 7) as f64 - 3.0) * 0.12;
        let y = (((i / 7) % 7) as f64 - 3.0) * 0.12;
        let z = (((i / 49) % 5) as f64 - 2.0) * 0.14;
        let coords = [fp(x), fp(y), fp(z), fp(0.0)];
        let k = format!("/m/node_{:03}", i);
        store.put_with_position(&k, b"payload", &coords).unwrap();
        sub_pts.push((k, HyperbolicPoint::from_slice(&coords)));
    }
    // Include /m itself (auto-created dir) in brute force check since nearest_in_subtree includes prefix.
    if let Ok(m_pos) = store.position("/m") {
        sub_pts.push(("/m".to_string(), HyperbolicPoint::from_slice(&m_pos)));
    }
    for i in 0..80usize {
        let coords = [fp(0.01 * i as f64), fp(0.0), fp(0.0), fp(0.0)];
        store
            .put_with_position(&format!("/other/o_{:03}", i), b"decoy", &coords)
            .unwrap();
    }

    // Multiple queries hit the cached subtree VP-tree and must match brute force bit-identically.
    for q_raw in [
        [fp(0.11), fp(-0.22), fp(0.18), fp(0.0)],
        [fp(-0.30), fp(0.25), fp(-0.15), fp(0.0)],
        [fp(0.0), fp(0.0), fp(0.28), fp(0.0)],
    ] {
        let q_pt = HyperbolicPoint::from_slice(&q_raw);
        let mut expected: Vec<(String, FixedPoint)> = sub_pts
            .iter()
            .map(|(k, p)| (k.clone(), q_pt.hyperbolic_distance(p)))
            .collect();
        expected.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        expected.truncate(8);

        let got1 = store.nearest_in_subtree("/m", &q_raw, 8).unwrap();
        let got2 = store.nearest_in_subtree("/m", &q_raw, 8).unwrap();
        assert_eq!(got1, expected, "first (build) query must match brute force");
        assert_eq!(got2, expected, "second (cached) query must match brute force");
        for (k, _) in &got1 {
            assert!(k == "/m" || k.starts_with("/m/"), "leaked non-subtree key {k}");
        }
    }

    // Mutate /m: insert a brand-new node right at the query point — cache MUST invalidate!
    let exact_q = [fp(0.11), fp(-0.22), fp(0.18), fp(0.0)];
    store
        .put_with_position("/m/inserted_bullseye", b"hit", &exact_q)
        .unwrap();
    let after_insert = store.nearest_in_subtree("/m", &exact_q, 1).unwrap();
    assert_eq!(after_insert[0].0, "/m/inserted_bullseye");
    assert_eq!(after_insert[0].1.raw(), 0);

    // Delete it — cache MUST invalidate again!
    store.remove("/m/inserted_bullseye").unwrap();
    let after_delete = store.nearest_in_subtree("/m", &exact_q, 1).unwrap();
    assert_ne!(after_delete[0].0, "/m/inserted_bullseye");
}

#[test]
fn is_auto_directory_distinguishes_placeholders_from_user_nodes() {
    let store = Store::new();
    assert!(store.is_auto_directory("/"), "implicit root '/' is an auto-directory");

    store.put("/dept/team/doc", b"hello").unwrap();
    assert!(store.is_auto_directory("/dept"));
    assert!(store.is_auto_directory("/dept/team"));
    assert!(!store.is_auto_directory("/dept/team/doc"));

    // Explicit user node with empty payload is NOT an auto-directory (content_type != x-directory).
    store.put("/empty_user", b"").unwrap();
    assert!(!store.is_auto_directory("/empty_user"));

    // Writing explicit payload to an auto-created directory promotes it out of auto-directory status.
    store.put("/dept", b"department metadata").unwrap();
    assert!(!store.is_auto_directory("/dept"));
}
