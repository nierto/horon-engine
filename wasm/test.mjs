/**
 * End-to-end verification suite for @geodineum/horon-wasm (G27).
 * Exercises Store, SemanticDisk, G22 (subtrees & geodesics), zero-copy
 * Q64.64 binary buffers, and 0-ULP bit-exact parity with native horon-engine.
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { loadHoronWasm, Q64 } from "./js/index.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const wasmPath = path.join(__dirname, "horon_wasm.wasm");
const wasmBytes = fs.readFileSync(wasmPath);

const horon = await loadHoronWasm(wasmBytes);

// 1. Q64 exact codec tests
{
  const vals = [0n, Q64.ONE, -Q64.ONE, Q64.fromDecimal("0.25"), Q64.fromDecimal("-3.5")];
  const packed = Q64.encodeSlice(vals);
  assert.equal(packed.byteLength, vals.length * 16);
  const unpacked = Q64.decodeSlice(packed);
  assert.deepEqual(unpacked, vals);
  assert.equal(Q64.toNumber(Q64.fromDecimal("0.25")), 0.25);
  assert.equal(Q64.toNumber(Q64.fromDecimal("-3.5")), -3.5);
  console.log("  PASS  Q64 exact binary codec");
}

// 2. Store CRUD, metadata, data-only + embedAll, subtree spatial & semantic queries (G22)
{
  const store = horon.createStore();
  assert.equal(store.len(), 0);
  assert.equal(store.maxDepth(), 21);

  store.put("/a/1", "one");
  store.put("/a/2", new Uint8Array([1, 2, 3, 4]));
  store.put("/ab/trap", "trap");
  store.put("/b/1", "beta");
  store.putDataOnly("/a/lazy", "lazy-payload");
  assert.equal(store.getText("/a/1"), "one");
  assert.deepEqual(Array.from(store.get("/a/2")), [1, 2, 3, 4]);
  assert.equal(store.exists("/a/lazy"), true);

  store.setMeta("/a/1", "role", "primary");
  assert.equal(store.getMeta("/a/1").role, "primary");
  assert.ok(store.children("/a").includes("/a/1"));
  assert.ok(store.list("/a").includes("/a/2"));

  // Semantic coords via zero-copy Q64.64 binary slice
  store.setSemantic("/a/1", [Q64.fromDecimal("0.1"), Q64.fromDecimal("0.2")]);
  store.setSemantic("/a/2", [Q64.fromDecimal("0.9"), Q64.fromDecimal("0.9")]);
  store.setSemantic("/ab/trap", [0n, 0n]);
  store.setSemantic("/b/1", [Q64.fromDecimal("0.11"), Q64.fromDecimal("0.19")]);

  const rawSem = store.getSemantic("/a/1");
  assert.deepEqual(rawSem, [Q64.fromDecimal("0.1"), Q64.fromDecimal("0.2")]);

  // Subtree semantic query must not leak /ab/trap or /b/1
  const subSem = store.nearestSemanticInSubtree("/a", [0n, 0n], 2, 0, 2);
  assert.equal(subSem[0].key, "/a/1");
  assert.equal(subSem[1].key, "/a/2");

  // Subtree spatial query around /ab/trap's position must not leak /ab/trap
  const trapPos = store.positionRaw("/ab/trap");
  assert.equal(trapPos.byteLength, 64);
  const globalNear = store.nearest(trapPos, 1);
  assert.equal(globalNear[0].key, "/ab/trap");
  const subNear = store.nearestInSubtree("/a", trapPos, 5);
  assert.ok(subNear.length > 0);
  for (const h of subNear) {
    assert.ok(h.key === "/a" || h.key.startsWith("/a/"), `leaked ${h.key}`);
  }

  // Upgrade data-only node
  const upgraded = store.embedAll("/a");
  assert.equal(upgraded, 1);
  assert.equal(store.positionRaw("/a/lazy").byteLength, 64);

  // Geodesics & midpoint bit-exact equality
  const pathPts = store.geodesicPath("/a/1", "/b/1", 4);
  assert.equal(pathPts.length, 5);
  assert.deepEqual(pathPts[0].raw, store.position("/a/1").raw);
  assert.deepEqual(pathPts[4].raw, store.position("/b/1").raw);
  assert.deepEqual(pathPts[2].raw, store.hyperbolicMidpoint("/a/1", "/b/1").raw);

  const corridor = store.geodesicCorridor("/a/1", "/b/1", 4, 2);
  assert.equal(corridor.length, 5);
  assert.equal(corridor[0].hits[0].key, "/a/1");
  assert.equal(corridor[4].hits[0].key, "/b/1");

  store.remove("/a/lazy");
  assert.equal(store.exists("/a/lazy"), false);
  store.free();
  console.log("  PASS  HoronStore CRUD, zero-copy Q64, subtrees & geodesics");
}

// 3. SemanticDisk & lifecycle
{
  const store = horon.createStore();
  const nodes = [
    ["/physics/thermo/entropy", [0.9, 0.1, 0.0, 0.0]],
    ["/physics/thermo/boltzmann", [0.89, 0.11, 0.01, 0.0]],
    ["/physics/mechanics/force", [0.1, 0.9, 0.0, 0.0]],
    ["/physics/optics/lens", [0.0, 0.1, 0.9, 0.0]],
    ["/cs/info/shannon", [0.91, 0.1, 0.0, 0.0]],
    ["/cs/systems/kernel", [0.0, 0.0, 0.1, 0.9]],
    ["/cs/graphics/shader", [0.1, 0.2, 0.85, 0.1]],
    ["/bio/genetics/dna", [0.0, 0.0, 0.0, 0.0]],
  ];
  for (const [k, vec] of nodes) {
    store.put(k, "doc");
    store.setSemantic(k, vec.map((v) => Q64.fromDecimal(v.toFixed(2))));
  }

  // SemanticDisk concept classification & nearest
  const disk = store.buildSemanticDisk([
    ["/c/thermo", 0],
    ["/c/mech", 1],
    ["/c/optics", 2],
    ["/c/systems", 3],
  ]);
  assert.equal(disk.conceptOf("/physics/thermo/entropy"), "/c/thermo");
  assert.equal(disk.conceptOf("/cs/info/shannon"), "/c/thermo");
  assert.equal(disk.conceptOf("/cs/systems/kernel"), "/c/systems");
  assert.equal(disk.conceptOf("/bio/genetics/dna"), null);
  const diskPos = disk.position("/physics/thermo/entropy");
  assert.ok(diskPos && diskPos.raw.length === 4);
  const diskNear = disk.nearest("/physics/thermo/entropy", 2);
  assert.equal(diskNear.length, 2);

  disk.free();
  assert.throws(() => disk.conceptOf("/cs/info/shannon"), /already been freed/);
  store.free();
  assert.throws(() => store.len(), /already been freed/);
  console.log("  PASS  SemanticDisk & lifecycle");
}

// 3b. findOutliers, custom tau, and error handling in WASM
{
  const deep = horon.createStore({ tau: "0.5" });
  assert.equal(deep.maxDepth(), 42);
  deep.free();

  const s = horon.createStore();
  for (let i = 0; i < 8; i++) {
    s.put(`/pts/p${i}`, "ok");
    s.setSemantic(`/pts/p${i}`, [Q64.fromDecimal(`0.${i}`), Q64.fromDecimal("0.1")]);
  }
  s.put("/pts/outlier", "far");
  s.setSemantic("/pts/outlier", [Q64.fromDecimal("25.0"), Q64.fromDecimal("25.0")]);

  const outliers = s.findOutliers("/pts", "1.8", 0, 2);
  assert.equal(outliers.length, 1);
  assert.equal(outliers[0].key, "/pts/outlier");
  assert.ok(outliers[0].zScoreRaw > Q64.fromDecimal("1.8"));

  assert.throws(() => s.get("/does/not/exist"), /not found/i);
  assert.throws(() => s.nearestSemantic([0n, 0n], 1, 2, 2), /empty/i);
  s.free();
  console.log("  PASS  findOutliers, custom tau, and error handling");
}

// 4. Deterministic 0-ULP parity fingerprint (pinned identically in
//    `tests/geodesic_and_subtree.rs::native_and_wasm_share_zero_ulp_exact_q64_golden_bits`)
{
  const store = horon.createStore();
  store.put("/alpha/x", "x");
  store.put("/beta/y", "y");
  const posX = store.position("/alpha/x").raw;
  const posY = store.position("/beta/y").raw;
  const mid = store.hyperbolicMidpoint("/alpha/x", "/beta/y").raw;

  assert.deepEqual(posX, [14048932482948833965n, 0n, 0n, 0n]);
  assert.deepEqual(posY, [1444743897411131627n, 7081813908937274302n, 0n, 0n]);
  assert.deepEqual(mid, [8343148208883532629n, 1985292348513178800n, 0n, 0n]);
  store.free();
  console.log("  PASS  0-ULP cross-architecture parity (x86-64/arm64 == wasm32)");
}

console.log("ALL horon-wasm tests passed!");
