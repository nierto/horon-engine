//! Zero-copy WebAssembly bindings for `horon-engine` (G27).
//!
//! Exposes `Store`, `SemanticDisk`, subtree-scoped queries, and pure Q64.64
//! geodesics (G22) to browsers, Node.js, and Edge Workers without requiring
//! `wasm-bindgen`.
//!
//! ## Zero-Copy Binary Protocol
//! - Inputs are written by the host directly into WASM linear memory via
//!   `horon_alloc` / `horon_dealloc`.
//! - Outputs are placed in a module-owned contiguous `RESULT_BUF` readable
//!   directly by the host as a zero-copy `Uint8Array` / `DataView` slice at
//!   `(horon_result_ptr(), horon_result_len())`.
//! - Q64.64 vectors transfer as packed little-endian `i128` bytes (16 bytes
//!   per dimension) with zero floating-point conversion and 0-ULP bit-identical
//!   parity against native `x86-64` / `aarch64` `horon-engine`.

use std::alloc::{alloc as std_alloc, dealloc as std_dealloc, Layout};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use g_math::fixed_point::Q64_64 as FixedPoint;
use horon_engine::{SemanticDisk, SemanticOutlier, Store, StoreConfig};
use serde::{Deserialize, Serialize};

static NEXT_HANDLE: AtomicU32 = AtomicU32::new(1);

fn stores() -> &'static Mutex<HashMap<u32, Store>> {
    static STORES: OnceLock<Mutex<HashMap<u32, Store>>> = OnceLock::new();
    STORES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn disks() -> &'static Mutex<HashMap<u32, SemanticDisk>> {
    static DISKS: OnceLock<Mutex<HashMap<u32, SemanticDisk>>> = OnceLock::new();
    DISKS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn result_buf() -> &'static Mutex<Vec<u8>> {
    static BUF: OnceLock<Mutex<Vec<u8>>> = OnceLock::new();
    BUF.get_or_init(|| Mutex::new(Vec::new()))
}

fn error_buf() -> &'static Mutex<Vec<u8>> {
    static BUF: OnceLock<Mutex<Vec<u8>>> = OnceLock::new();
    BUF.get_or_init(|| Mutex::new(Vec::new()))
}

fn set_result(bytes: Vec<u8>) -> i32 {
    let mut guard = result_buf().lock().unwrap_or_else(|e| e.into_inner());
    *guard = bytes;
    let mut err = error_buf().lock().unwrap_or_else(|e| e.into_inner());
    err.clear();
    0
}

fn set_json_result<T: Serialize>(value: &T) -> i32 {
    match serde_json::to_vec(value) {
        Ok(bytes) => set_result(bytes),
        Err(e) => set_error(format!("serialize error: {}", e)),
    }
}

fn set_error(msg: impl Into<String>) -> i32 {
    let mut guard = error_buf().lock().unwrap_or_else(|e| e.into_inner());
    *guard = msg.into().into_bytes();
    -1
}

/// SAFETY: caller guarantees `(ptr, len)` refers to valid WASM linear memory.
unsafe fn read_slice<'a>(ptr: *const u8, len: usize) -> &'a [u8] {
    if len == 0 || ptr.is_null() {
        &[]
    } else {
        std::slice::from_raw_parts(ptr, len)
    }
}

unsafe fn read_str<'a>(ptr: *const u8, len: usize) -> Result<&'a str, i32> {
    std::str::from_utf8(read_slice(ptr, len)).map_err(|_| set_error("invalid UTF-8 string"))
}

fn decode_q64_slice(bytes: &[u8]) -> Result<Vec<FixedPoint>, String> {
    if bytes.len() % 16 != 0 {
        return Err(format!(
            "Q64.64 coordinate buffer must be a multiple of 16 bytes, got {}",
            bytes.len()
        ));
    }
    let mut out = Vec::with_capacity(bytes.len() / 16);
    for chunk in bytes.chunks_exact(16) {
        out.push(FixedPoint::from_raw(i128::from_le_bytes(
            chunk.try_into().unwrap(),
        )));
    }
    Ok(out)
}

fn encode_q64_slice(vals: &[FixedPoint]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 16);
    for v in vals {
        out.extend_from_slice(&v.raw().to_le_bytes());
    }
    out
}

fn parse_raw_fp(raw_str: &str) -> Result<FixedPoint, String> {
    raw_str
        .trim()
        .parse::<i128>()
        .map(FixedPoint::from_raw)
        .map_err(|_| format!("invalid Q64.64 raw integer '{}'", raw_str))
}

// ---------------------------------------------------------------------------
// Memory management & result accessors
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn horon_alloc(len: usize) -> *mut u8 {
    if len == 0 {
        return std::ptr::dangling_mut();
    }
    let Ok(layout) = Layout::from_size_align(len, 8) else {
        return std::ptr::null_mut();
    };
    unsafe { std_alloc(layout) }
}

#[no_mangle]
pub extern "C" fn horon_dealloc(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    if let Ok(layout) = Layout::from_size_align(len, 8) {
        unsafe { std_dealloc(ptr, layout) };
    }
}

#[no_mangle]
pub extern "C" fn horon_result_ptr() -> *const u8 {
    let guard = result_buf().lock().unwrap_or_else(|e| e.into_inner());
    guard.as_ptr()
}

#[no_mangle]
pub extern "C" fn horon_result_len() -> usize {
    let guard = result_buf().lock().unwrap_or_else(|e| e.into_inner());
    guard.len()
}

#[no_mangle]
pub extern "C" fn horon_last_error_ptr() -> *const u8 {
    let guard = error_buf().lock().unwrap_or_else(|e| e.into_inner());
    guard.as_ptr()
}

#[no_mangle]
pub extern "C" fn horon_last_error_len() -> usize {
    let guard = error_buf().lock().unwrap_or_else(|e| e.into_inner());
    guard.len()
}

// ---------------------------------------------------------------------------
// Store lifecycle & binary zero-copy primitives
// ---------------------------------------------------------------------------

/// Create a `Store`. `tau_lo` / `tau_hi` encode the signed `i128` Q64.64 raw
/// value for `tau` (0 means default `tau = 1.0`).
#[no_mangle]
pub extern "C" fn store_new(capacity: u32, tau_lo: u64, tau_hi: i64) -> u32 {
    let tau_raw = ((tau_hi as i128) << 64) | (tau_lo as u128 as i128);
    let mut cfg = StoreConfig::new();
    if capacity > 0 {
        cfg = cfg.capacity(capacity as usize);
    }
    if tau_raw > 0 {
        cfg = cfg.tau(FixedPoint::from_raw(tau_raw));
    }
    let handle = NEXT_HANDLE.fetch_add(1, Ordering::Relaxed);
    stores()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(handle, Store::with_config(cfg));
    handle
}

#[no_mangle]
pub extern "C" fn store_free(handle: u32) -> i32 {
    let removed = stores()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&handle)
        .is_some();
    if removed { 0 } else { set_error("invalid store handle") }
}

#[no_mangle]
pub extern "C" fn store_len(handle: u32) -> i32 {
    let guard = stores().lock().unwrap_or_else(|e| e.into_inner());
    match guard.get(&handle) {
        Some(s) => s.len() as i32,
        None => set_error("invalid store handle"),
    }
}

#[no_mangle]
pub extern "C" fn store_max_depth(handle: u32) -> i32 {
    let guard = stores().lock().unwrap_or_else(|e| e.into_inner());
    match guard.get(&handle) {
        Some(s) => s.max_depth() as i32,
        None => set_error("invalid store handle"),
    }
}

#[no_mangle]
pub extern "C" fn store_put(
    handle: u32,
    key_ptr: *const u8,
    key_len: usize,
    data_ptr: *const u8,
    data_len: usize,
) -> i32 {
    let key = match unsafe { read_str(key_ptr, key_len) } {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    let data = unsafe { read_slice(data_ptr, data_len) };
    let guard = stores().lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = guard.get(&handle) else {
        return set_error("invalid store handle");
    };
    match s.put(key, data) {
        Ok(()) => set_result(Vec::new()),
        Err(e) => set_error(e.to_string()),
    }
}

#[no_mangle]
pub extern "C" fn store_put_data_only(
    handle: u32,
    key_ptr: *const u8,
    key_len: usize,
    data_ptr: *const u8,
    data_len: usize,
) -> i32 {
    let key = match unsafe { read_str(key_ptr, key_len) } {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    let data = unsafe { read_slice(data_ptr, data_len) };
    let guard = stores().lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = guard.get(&handle) else {
        return set_error("invalid store handle");
    };
    match s.put_data_only(key, data) {
        Ok(()) => set_result(Vec::new()),
        Err(e) => set_error(e.to_string()),
    }
}

#[no_mangle]
pub extern "C" fn store_get(handle: u32, key_ptr: *const u8, key_len: usize) -> i32 {
    let key = match unsafe { read_str(key_ptr, key_len) } {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    let guard = stores().lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = guard.get(&handle) else {
        return set_error("invalid store handle");
    };
    match s.get(key) {
        Ok(bytes) => set_result(bytes),
        Err(e) => set_error(e.to_string()),
    }
}

#[no_mangle]
pub extern "C" fn store_remove(handle: u32, key_ptr: *const u8, key_len: usize) -> i32 {
    let key = match unsafe { read_str(key_ptr, key_len) } {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    let guard = stores().lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = guard.get(&handle) else {
        return set_error("invalid store handle");
    };
    match s.remove(key) {
        Ok(()) => set_result(Vec::new()),
        Err(e) => set_error(e.to_string()),
    }
}

#[no_mangle]
pub extern "C" fn store_exists(handle: u32, key_ptr: *const u8, key_len: usize) -> i32 {
    let key = match unsafe { read_str(key_ptr, key_len) } {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    let guard = stores().lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = guard.get(&handle) else {
        return set_error("invalid store handle");
    };
    if s.exists(key) { 1 } else { 0 }
}

#[no_mangle]
pub extern "C" fn store_embed_all(handle: u32, prefix_ptr: *const u8, prefix_len: usize) -> i32 {
    let prefix = match unsafe { read_str(prefix_ptr, prefix_len) } {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    let guard = stores().lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = guard.get(&handle) else {
        return set_error("invalid store handle");
    };
    match s.embed_all(prefix) {
        Ok(count) => count as i32,
        Err(e) => set_error(e.to_string()),
    }
}

#[no_mangle]
pub extern "C" fn store_set_semantic_raw(
    handle: u32,
    key_ptr: *const u8,
    key_len: usize,
    vec_ptr: *const u8,
    vec_len: usize,
) -> i32 {
    let key = match unsafe { read_str(key_ptr, key_len) } {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    let bytes = unsafe { read_slice(vec_ptr, vec_len) }.to_vec();
    let guard = stores().lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = guard.get(&handle) else {
        return set_error("invalid store handle");
    };
    match s.set_semantic(key, bytes) {
        Ok(()) => set_result(Vec::new()),
        Err(e) => set_error(e.to_string()),
    }
}

#[no_mangle]
pub extern "C" fn store_get_semantic_raw(handle: u32, key_ptr: *const u8, key_len: usize) -> i32 {
    let key = match unsafe { read_str(key_ptr, key_len) } {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    let guard = stores().lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = guard.get(&handle) else {
        return set_error("invalid store handle");
    };
    match s.get_semantic(key) {
        Ok(bytes) => set_result(bytes),
        Err(e) => set_error(e.to_string()),
    }
}

#[no_mangle]
pub extern "C" fn store_position_raw(handle: u32, key_ptr: *const u8, key_len: usize) -> i32 {
    let key = match unsafe { read_str(key_ptr, key_len) } {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    let guard = stores().lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = guard.get(&handle) else {
        return set_error("invalid store handle");
    };
    match s.position(key) {
        Ok(coords) => set_result(encode_q64_slice(&coords)),
        Err(e) => set_error(e.to_string()),
    }
}

#[no_mangle]
pub extern "C" fn store_hyperbolic_midpoint_raw(
    handle: u32,
    a_ptr: *const u8,
    a_len: usize,
    b_ptr: *const u8,
    b_len: usize,
) -> i32 {
    let key_a = match unsafe { read_str(a_ptr, a_len) } {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    let key_b = match unsafe { read_str(b_ptr, b_len) } {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    let guard = stores().lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = guard.get(&handle) else {
        return set_error("invalid store handle");
    };
    match s.hyperbolic_midpoint(key_a, key_b) {
        Ok(mid) => set_result(encode_q64_slice(&mid)),
        Err(e) => set_error(e.to_string()),
    }
}

#[no_mangle]
pub extern "C" fn store_geodesic_path_raw(
    handle: u32,
    a_ptr: *const u8,
    a_len: usize,
    b_ptr: *const u8,
    b_len: usize,
    steps: u32,
) -> i32 {
    let key_a = match unsafe { read_str(a_ptr, a_len) } {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    let key_b = match unsafe { read_str(b_ptr, b_len) } {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    let guard = stores().lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = guard.get(&handle) else {
        return set_error("invalid store handle");
    };
    match s.geodesic_path(key_a, key_b, steps as usize) {
        Ok(pts) => {
            let mut buf = Vec::with_capacity(pts.len() * 64);
            for p in &pts {
                for v in p {
                    buf.extend_from_slice(&v.raw().to_le_bytes());
                }
            }
            set_result(buf)
        }
        Err(e) => set_error(e.to_string()),
    }
}

#[derive(Serialize)]
struct RankedHit {
    key: String,
    distance_raw: String,
    distance: f64,
}

fn ranked_hits(pairs: Vec<(String, FixedPoint)>) -> Vec<RankedHit> {
    pairs
        .into_iter()
        .map(|(key, d)| RankedHit {
            key,
            distance_raw: d.raw().to_string(),
            distance: d.to_f64(),
        })
        .collect()
}

#[no_mangle]
pub extern "C" fn store_nearest_raw(
    handle: u32,
    coords_ptr: *const u8,
    coords_len: usize,
    k: u32,
) -> i32 {
    let coords = match decode_q64_slice(unsafe { read_slice(coords_ptr, coords_len) }) {
        Ok(v) => v,
        Err(msg) => return set_error(msg),
    };
    let guard = stores().lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = guard.get(&handle) else {
        return set_error("invalid store handle");
    };
    match s.nearest_k(&coords, k as usize) {
        Ok(hits) => set_json_result(&ranked_hits(hits)),
        Err(e) => set_error(e.to_string()),
    }
}

#[no_mangle]
pub extern "C" fn store_nearest_in_subtree_raw(
    handle: u32,
    prefix_ptr: *const u8,
    prefix_len: usize,
    coords_ptr: *const u8,
    coords_len: usize,
    k: u32,
) -> i32 {
    let prefix = match unsafe { read_str(prefix_ptr, prefix_len) } {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    let coords = match decode_q64_slice(unsafe { read_slice(coords_ptr, coords_len) }) {
        Ok(v) => v,
        Err(msg) => return set_error(msg),
    };
    let guard = stores().lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = guard.get(&handle) else {
        return set_error("invalid store handle");
    };
    match s.nearest_in_subtree(prefix, &coords, k as usize) {
        Ok(hits) => set_json_result(&ranked_hits(hits)),
        Err(e) => set_error(e.to_string()),
    }
}

#[no_mangle]
pub extern "C" fn store_nearest_semantic_raw(
    handle: u32,
    query_ptr: *const u8,
    query_len: usize,
    k: u32,
    dim_start: u32,
    dim_end: u32,
) -> i32 {
    let query = unsafe { read_slice(query_ptr, query_len) };
    let guard = stores().lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = guard.get(&handle) else {
        return set_error("invalid store handle");
    };
    match s.nearest_semantic(query, k as usize, dim_start as usize..dim_end as usize) {
        Ok(hits) => set_json_result(&ranked_hits(hits)),
        Err(e) => set_error(e.to_string()),
    }
}

#[no_mangle]
pub extern "C" fn store_nearest_semantic_in_subtree_raw(
    handle: u32,
    prefix_ptr: *const u8,
    prefix_len: usize,
    query_ptr: *const u8,
    query_len: usize,
    k: u32,
    dim_start: u32,
    dim_end: u32,
) -> i32 {
    let prefix = match unsafe { read_str(prefix_ptr, prefix_len) } {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    let query = unsafe { read_slice(query_ptr, query_len) };
    let guard = stores().lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = guard.get(&handle) else {
        return set_error("invalid store handle");
    };
    match s.nearest_semantic_in_subtree(
        prefix,
        query,
        k as usize,
        dim_start as usize..dim_end as usize,
    ) {
        Ok(hits) => set_json_result(&ranked_hits(hits)),
        Err(e) => set_error(e.to_string()),
    }
}

// ---------------------------------------------------------------------------
// Structured JSON commands (metadata, lists, outliers, corridor)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum StoreCmd {
    Children {
        path: String,
    },
    List {
        prefix: String,
    },
    SetMeta {
        key: String,
        name: String,
        value: String,
    },
    GetMeta {
        key: String,
    },
    Neighbors {
        key: String,
        k: usize,
    },
    NeighborsSemantic {
        key: String,
        k: usize,
        dim_start: usize,
        dim_end: usize,
    },
    GeodesicCorridor {
        key_a: String,
        key_b: String,
        steps: usize,
        k_per_step: usize,
    },
    FindOutliers {
        prefix: String,
        z_threshold_raw: String,
        dim_start: usize,
        dim_end: usize,
    },
}

#[derive(Serialize)]
struct OutlierDto {
    key: String,
    avg_knn_distance_raw: String,
    avg_knn_distance: f64,
    z_score_raw: String,
    z_score: f64,
    nearest_peer: String,
    nearest_distance_raw: String,
    nearest_distance: f64,
}

impl From<SemanticOutlier> for OutlierDto {
    fn from(o: SemanticOutlier) -> Self {
        Self {
            key: o.key,
            avg_knn_distance_raw: o.avg_knn_distance.raw().to_string(),
            avg_knn_distance: o.avg_knn_distance.to_f64(),
            z_score_raw: o.z_score.raw().to_string(),
            z_score: o.z_score.to_f64(),
            nearest_peer: o.nearest_peer,
            nearest_distance_raw: o.nearest_distance.raw().to_string(),
            nearest_distance: o.nearest_distance.to_f64(),
        }
    }
}

#[derive(Serialize)]
struct CorridorStepDto {
    t_raw: String,
    t: f64,
    hits: Vec<RankedHit>,
}

#[no_mangle]
pub extern "C" fn store_json_cmd(handle: u32, cmd_ptr: *const u8, cmd_len: usize) -> i32 {
    let raw = unsafe { read_slice(cmd_ptr, cmd_len) };
    let cmd: StoreCmd = match serde_json::from_slice(raw) {
        Ok(c) => c,
        Err(e) => return set_error(format!("invalid command JSON: {}", e)),
    };
    let guard = stores().lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = guard.get(&handle) else {
        return set_error("invalid store handle");
    };

    match cmd {
        StoreCmd::Children { path } => match s.children(&path) {
            Ok(v) => set_json_result(&v),
            Err(e) => set_error(e.to_string()),
        },
        StoreCmd::List { prefix } => match s.list(&prefix) {
            Ok(v) => set_json_result(&v),
            Err(e) => set_error(e.to_string()),
        },
        StoreCmd::SetMeta { key, name, value } => match s.set_meta(&key, &name, &value) {
            Ok(()) => set_result(Vec::new()),
            Err(e) => set_error(e.to_string()),
        },
        StoreCmd::GetMeta { key } => match s.get_meta(&key) {
            Ok(map) => set_json_result(&map),
            Err(e) => set_error(e.to_string()),
        },
        StoreCmd::Neighbors { key, k } => match s.neighbors(&key, k) {
            Ok(keys) => set_json_result(&keys),
            Err(e) => set_error(e.to_string()),
        },
        StoreCmd::NeighborsSemantic {
            key,
            k,
            dim_start,
            dim_end,
        } => match s.neighbors_semantic(&key, k, dim_start..dim_end) {
            Ok(hits) => set_json_result(&ranked_hits(hits)),
            Err(e) => set_error(e.to_string()),
        },
        StoreCmd::GeodesicCorridor {
            key_a,
            key_b,
            steps,
            k_per_step,
        } => match s.geodesic_corridor(&key_a, &key_b, steps, k_per_step) {
            Ok(steps_out) => {
                let dtos: Vec<CorridorStepDto> = steps_out
                    .into_iter()
                    .map(|(t, hits)| CorridorStepDto {
                        t_raw: t.raw().to_string(),
                        t: t.to_f64(),
                        hits: ranked_hits(hits),
                    })
                    .collect();
                set_json_result(&dtos)
            }
            Err(e) => set_error(e.to_string()),
        },
        StoreCmd::FindOutliers {
            prefix,
            z_threshold_raw,
            dim_start,
            dim_end,
        } => {
            let z = match parse_raw_fp(&z_threshold_raw) {
                Ok(v) => v,
                Err(msg) => return set_error(msg),
            };
            match s.find_outliers(&prefix, z, dim_start..dim_end) {
                Ok(out) => {
                    let dtos: Vec<OutlierDto> = out.into_iter().map(OutlierDto::from).collect();
                    set_json_result(&dtos)
                }
                Err(e) => set_error(e.to_string()),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// SemanticDisk bindings
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct DiskBuildReq {
    anchors: Vec<(String, usize)>,
}

#[no_mangle]
pub extern "C" fn disk_build_json(req_ptr: *const u8, req_len: usize) -> u32 {
    let raw = unsafe { read_slice(req_ptr, req_len) };
    let req: DiskBuildReq = match serde_json::from_slice(raw) {
        Ok(r) => r,
        Err(e) => {
            set_error(format!("invalid disk build JSON: {}", e));
            return 0;
        }
    };
    let anchor_refs: Vec<(&str, usize)> = req.anchors.iter().map(|(p, d)| (p.as_str(), *d)).collect();
    match SemanticDisk::build(&anchor_refs) {
        Ok(disk) => {
            let handle = NEXT_HANDLE.fetch_add(1, Ordering::Relaxed);
            disks()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(handle, disk);
            handle
        }
        Err(e) => {
            set_error(e.to_string());
            0
        }
    }
}

#[no_mangle]
pub extern "C" fn disk_free(disk_handle: u32) -> i32 {
    let removed = disks()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&disk_handle)
        .is_some();
    if removed { 0 } else { set_error("invalid disk handle") }
}

#[no_mangle]
pub extern "C" fn disk_position_raw(
    disk_handle: u32,
    store_handle: u32,
    key_ptr: *const u8,
    key_len: usize,
) -> i32 {
    let key = match unsafe { read_str(key_ptr, key_len) } {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    let s_guard = stores().lock().unwrap_or_else(|e| e.into_inner());
    let Some(store) = s_guard.get(&store_handle) else {
        return set_error("invalid store handle");
    };
    let d_guard = disks().lock().unwrap_or_else(|e| e.into_inner());
    let Some(disk) = d_guard.get(&disk_handle) else {
        return set_error("invalid disk handle");
    };
    match disk.position_of(store, key) {
        Ok(Some(coords)) => set_result(encode_q64_slice(&coords)),
        Ok(None) => set_result(Vec::new()),
        Err(e) => set_error(e.to_string()),
    }
}

#[no_mangle]
pub extern "C" fn disk_concept_of(
    disk_handle: u32,
    store_handle: u32,
    key_ptr: *const u8,
    key_len: usize,
) -> i32 {
    let key = match unsafe { read_str(key_ptr, key_len) } {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    let s_guard = stores().lock().unwrap_or_else(|e| e.into_inner());
    let Some(store) = s_guard.get(&store_handle) else {
        return set_error("invalid store handle");
    };
    let d_guard = disks().lock().unwrap_or_else(|e| e.into_inner());
    let Some(disk) = d_guard.get(&disk_handle) else {
        return set_error("invalid disk handle");
    };
    match disk.concept_of(store, key) {
        Ok(concept) => set_json_result(&concept),
        Err(e) => set_error(e.to_string()),
    }
}

#[no_mangle]
pub extern "C" fn disk_nearest(
    disk_handle: u32,
    store_handle: u32,
    key_ptr: *const u8,
    key_len: usize,
    k: u32,
) -> i32 {
    let key = match unsafe { read_str(key_ptr, key_len) } {
        Ok(s) => s,
        Err(rc) => return rc,
    };
    let s_guard = stores().lock().unwrap_or_else(|e| e.into_inner());
    let Some(store) = s_guard.get(&store_handle) else {
        return set_error("invalid store handle");
    };
    let d_guard = disks().lock().unwrap_or_else(|e| e.into_inner());
    let Some(disk) = d_guard.get(&disk_handle) else {
        return set_error("invalid disk handle");
    };
    match disk.nearest(store, key, k as usize) {
        Ok(hits) => set_json_result(&ranked_hits(hits)),
        Err(e) => set_error(e.to_string()),
    }
}
