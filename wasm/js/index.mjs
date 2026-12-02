/**
 * @geodineum/horon-wasm — Zero-copy WebAssembly SDK for horon-engine (G27).
 *
 * Works in Node.js, browsers, Cloudflare Workers, Deno, and Bun with zero
 * runtime dependencies and bit-exact Q64.64 fixed-point fidelity via BigInt.
 */

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder();

const MASK_64 = (1n << 64n) - 1n;
const TWO_64 = 1n << 64n;

/**
 * Exact Q64.64 fixed-point helpers (16-byte signed little-endian i128).
 */
export const Q64 = {
  /** Exact representation of 1.0 in Q64.64 (`1n << 64n`). */
  ONE: TWO_64,

  /**
   * Convert a decimal string (e.g. `"0.1"`, `"-2.5"`) directly to Q64.64
   * BigInt using exact integer arithmetic (zero float rounding).
   */
  fromDecimal(str) {
    const s = String(str).trim();
    const neg = s.startsWith("-");
    const body = neg || s.startsWith("+") ? s.slice(1) : s;
    const [intPart, fracPart = ""] = body.split(".");
    const digits = BigInt((intPart || "0") + fracPart);
    const scale = 10n ** BigInt(fracPart.length);
    // Round half away from zero: (digits * 2^64 + scale/2) / scale
    const mag = (digits * TWO_64 + (scale >> 1n)) / scale;
    return neg ? -mag : mag;
  },

  /**
   * Convert a JS number to Q64.64 BigInt (explicit boundary conversion).
   */
  fromNumber(x) {
    if (!Number.isFinite(x)) {
      throw new RangeError(`Q64.fromNumber requires finite number, got ${x}`);
    }
    if (x === 0) return 0n;
    const neg = x < 0;
    const ax = Math.abs(x);
    const intPart = Math.trunc(ax);
    const fracPart = ax - intPart;
    // IEEE-754 double has 53 bits of significand; scale fraction by 2^52 then shift << 12.
    const frac52 = BigInt(Math.round(fracPart * 4503599627370496));
    const mag = (BigInt(intPart) << 64n) + (frac52 << 12n);
    return neg ? -mag : mag;
  },

  /** Convert a Q64.64 BigInt to a JS float for display/plotting. */
  toNumber(raw) {
    const v = BigInt(raw);
    const neg = v < 0n;
    const mag = neg ? -v : v;
    const intPart = Number(mag >> 64n);
    const fracPart = Number((mag & MASK_64) >> 12n) / 4503599627370496;
    return neg ? -(intPart + fracPart) : intPart + fracPart;
  },

  /** Pack a sequence of Q64.64 BigInts (or numbers) into little-endian i128 bytes. */
  encodeSlice(values) {
    const buf = new Uint8Array(values.length * 16);
    const view = new DataView(buf.buffer);
    for (let i = 0; i < values.length; i++) {
      const v = typeof values[i] === "bigint" ? values[i] : Q64.fromNumber(values[i]);
      const lo = BigInt.asUintN(64, v);
      const hi = BigInt.asIntN(64, v >> 64n);
      view.setBigUint64(i * 16, lo, true);
      view.setBigInt64(i * 16 + 8, hi, true);
    }
    return buf;
  },

  /** Unpack little-endian i128 Q64.64 bytes into an array of signed BigInts. */
  decodeSlice(bytes) {
    if (bytes.byteLength % 16 !== 0) {
      throw new RangeError(`Q64 byte length must be a multiple of 16, got ${bytes.byteLength}`);
    }
    const count = bytes.byteLength / 16;
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const out = new Array(count);
    for (let i = 0; i < count; i++) {
      const lo = view.getBigUint64(i * 16, true);
      const hi = view.getBigInt64(i * 16 + 8, true);
      out[i] = (hi << 64n) | lo;
    }
    return out;
  },
};

function toQ64Bytes(coords) {
  if (coords instanceof Uint8Array) return coords;
  return Q64.encodeSlice(coords);
}

function toQ64Raw(value) {
  if (typeof value === "bigint") return value;
  if (typeof value === "string") return Q64.fromDecimal(value);
  return Q64.fromNumber(value);
}

function normalizeHits(rawHits) {
  return rawHits.map((h) => ({
    key: h.key,
    distanceRaw: BigInt(h.distance_raw),
    distance: h.distance,
  }));
}

/**
 * Loaded `horon-wasm` WebAssembly module instance.
 */
export class HoronWasm {
  constructor(instance) {
    this._exports = instance.exports;
    this._memory = instance.exports.memory;
  }

  _writeBytes(bytes) {
    const len = bytes.byteLength;
    if (len === 0) return [0, 0];
    const ptr = this._exports.horon_alloc(len);
    if (ptr === 0) throw new Error("horon-wasm: allocation failed");
    new Uint8Array(this._memory.buffer, ptr, len).set(bytes);
    return [ptr, len];
  }

  _writeString(str) {
    return this._writeBytes(textEncoder.encode(str));
  }

  _free(ptr, len) {
    if (ptr !== 0 && len !== 0) {
      this._exports.horon_dealloc(ptr, len);
    }
  }

  _lastError() {
    const ptr = this._exports.horon_last_error_ptr();
    const len = this._exports.horon_last_error_len();
    if (len === 0) return "unknown horon-wasm error";
    return textDecoder.decode(new Uint8Array(this._memory.buffer, ptr, len));
  }

  /** Zero-copy view into WASM linear memory for the most recent result. */
  _resultView() {
    const ptr = this._exports.horon_result_ptr();
    const len = this._exports.horon_result_len();
    return new Uint8Array(this._memory.buffer, ptr, len);
  }

  /** Copy the most recent result bytes out of WASM linear memory. */
  _resultBytes() {
    return this._resultView().slice();
  }

  _resultJson() {
    return JSON.parse(textDecoder.decode(this._resultView()));
  }

  _check(rc) {
    if (rc < 0) {
      throw new Error(`horon-wasm: ${this._lastError()}`);
    }
    return rc;
  }

  /**
   * Create a new in-memory hyperbolic `HoronStore`.
   * @param {{ capacity?: number, tau?: number | string | bigint }} [opts]
   */
  createStore(opts = {}) {
    const capacity = opts.capacity ?? 0;
    const tauRaw = opts.tau !== undefined ? toQ64Raw(opts.tau) : 0n;
    const tauLo = BigInt.asUintN(64, tauRaw);
    const tauHi = BigInt.asIntN(64, tauRaw >> 64n);
    const handle = this._exports.store_new(capacity >>> 0, tauLo, tauHi);
    if (handle === 0) {
      throw new Error(`horon-wasm: ${this._lastError()}`);
    }
    return new HoronStore(this, handle);
  }
}

/**
 * Handle to a live `horon_engine::Store` inside WebAssembly linear memory.
 */
export class HoronStore {
  constructor(wasm, handle) {
    this._wasm = wasm;
    this._handle = handle;
    this._freed = false;
  }

  _ensureAlive() {
    if (this._freed) {
      throw new Error("horon-wasm: HoronStore has already been freed");
    }
  }

  free() {
    if (!this._freed) {
      this._freed = true;
      this._wasm._exports.store_free(this._handle);
    }
  }

  [Symbol.dispose]() {
    this.free();
  }

  len() {
    this._ensureAlive();
    return this._wasm._check(this._wasm._exports.store_len(this._handle));
  }

  maxDepth() {
    this._ensureAlive();
    return this._wasm._check(this._wasm._exports.store_max_depth(this._handle));
  }

  put(key, data) {
    this._ensureAlive();
    const payload = typeof data === "string" ? textEncoder.encode(data) : data;
    const [kp, kl] = this._wasm._writeString(key);
    const [dp, dl] = this._wasm._writeBytes(payload);
    try {
      this._wasm._check(this._wasm._exports.store_put(this._handle, kp, kl, dp, dl));
    } finally {
      this._wasm._free(kp, kl);
      this._wasm._free(dp, dl);
    }
  }

  putDataOnly(key, data) {
    this._ensureAlive();
    const payload = typeof data === "string" ? textEncoder.encode(data) : data;
    const [kp, kl] = this._wasm._writeString(key);
    const [dp, dl] = this._wasm._writeBytes(payload);
    try {
      this._wasm._check(this._wasm._exports.store_put_data_only(this._handle, kp, kl, dp, dl));
    } finally {
      this._wasm._free(kp, kl);
      this._wasm._free(dp, dl);
    }
  }

  get(key) {
    this._ensureAlive();
    const [kp, kl] = this._wasm._writeString(key);
    try {
      this._wasm._check(this._wasm._exports.store_get(this._handle, kp, kl));
      return this._wasm._resultBytes();
    } finally {
      this._wasm._free(kp, kl);
    }
  }

  getText(key) {
    return textDecoder.decode(this.get(key));
  }

  remove(key) {
    this._ensureAlive();
    const [kp, kl] = this._wasm._writeString(key);
    try {
      this._wasm._check(this._wasm._exports.store_remove(this._handle, kp, kl));
    } finally {
      this._wasm._free(kp, kl);
    }
  }

  exists(key) {
    this._ensureAlive();
    const [kp, kl] = this._wasm._writeString(key);
    try {
      return this._wasm._check(this._wasm._exports.store_exists(this._handle, kp, kl)) === 1;
    } finally {
      this._wasm._free(kp, kl);
    }
  }

  embedAll(prefix = "/") {
    this._ensureAlive();
    const [pp, pl] = this._wasm._writeString(prefix);
    try {
      return this._wasm._check(this._wasm._exports.store_embed_all(this._handle, pp, pl));
    } finally {
      this._wasm._free(pp, pl);
    }
  }

  setSemanticRaw(key, rawBytes) {
    this._ensureAlive();
    const [kp, kl] = this._wasm._writeString(key);
    const [vp, vl] = this._wasm._writeBytes(rawBytes);
    try {
      this._wasm._check(this._wasm._exports.store_set_semantic_raw(this._handle, kp, kl, vp, vl));
    } finally {
      this._wasm._free(kp, kl);
      this._wasm._free(vp, vl);
    }
  }

  setSemantic(key, values) {
    this.setSemanticRaw(key, toQ64Bytes(values));
  }

  getSemanticRaw(key) {
    this._ensureAlive();
    const [kp, kl] = this._wasm._writeString(key);
    try {
      this._wasm._check(this._wasm._exports.store_get_semantic_raw(this._handle, kp, kl));
      return this._wasm._resultBytes();
    } finally {
      this._wasm._free(kp, kl);
    }
  }

  getSemantic(key) {
    return Q64.decodeSlice(this.getSemanticRaw(key));
  }

  positionRaw(key) {
    this._ensureAlive();
    const [kp, kl] = this._wasm._writeString(key);
    try {
      this._wasm._check(this._wasm._exports.store_position_raw(this._handle, kp, kl));
      return this._wasm._resultBytes();
    } finally {
      this._wasm._free(kp, kl);
    }
  }

  position(key) {
    const raw = Q64.decodeSlice(this.positionRaw(key));
    return { raw, floats: raw.map(Q64.toNumber) };
  }

  nearest(coords, k = 1) {
    this._ensureAlive();
    const [cp, cl] = this._wasm._writeBytes(toQ64Bytes(coords));
    try {
      this._wasm._check(this._wasm._exports.store_nearest_raw(this._handle, cp, cl, k >>> 0));
      return normalizeHits(this._wasm._resultJson());
    } finally {
      this._wasm._free(cp, cl);
    }
  }

  nearestInSubtree(prefix, coords, k = 1) {
    this._ensureAlive();
    const [pp, pl] = this._wasm._writeString(prefix);
    const [cp, cl] = this._wasm._writeBytes(toQ64Bytes(coords));
    try {
      this._wasm._check(
        this._wasm._exports.store_nearest_in_subtree_raw(this._handle, pp, pl, cp, cl, k >>> 0)
      );
      return normalizeHits(this._wasm._resultJson());
    } finally {
      this._wasm._free(pp, pl);
      this._wasm._free(cp, cl);
    }
  }

  nearestSemantic(query, k, dimStart, dimEnd) {
    this._ensureAlive();
    const [qp, ql] = this._wasm._writeBytes(toQ64Bytes(query));
    try {
      this._wasm._check(
        this._wasm._exports.store_nearest_semantic_raw(
          this._handle,
          qp,
          ql,
          k >>> 0,
          dimStart >>> 0,
          dimEnd >>> 0
        )
      );
      return normalizeHits(this._wasm._resultJson());
    } finally {
      this._wasm._free(qp, ql);
    }
  }

  nearestSemanticInSubtree(prefix, query, k, dimStart, dimEnd) {
    this._ensureAlive();
    const [pp, pl] = this._wasm._writeString(prefix);
    const [qp, ql] = this._wasm._writeBytes(toQ64Bytes(query));
    try {
      this._wasm._check(
        this._wasm._exports.store_nearest_semantic_in_subtree_raw(
          this._handle,
          pp,
          pl,
          qp,
          ql,
          k >>> 0,
          dimStart >>> 0,
          dimEnd >>> 0
        )
      );
      return normalizeHits(this._wasm._resultJson());
    } finally {
      this._wasm._free(pp, pl);
      this._wasm._free(qp, ql);
    }
  }

  hyperbolicMidpoint(keyA, keyB) {
    this._ensureAlive();
    const [ap, al] = this._wasm._writeString(keyA);
    const [bp, bl] = this._wasm._writeString(keyB);
    try {
      this._wasm._check(
        this._wasm._exports.store_hyperbolic_midpoint_raw(this._handle, ap, al, bp, bl)
      );
      const raw = Q64.decodeSlice(this._wasm._resultView());
      return { raw, floats: raw.map(Q64.toNumber) };
    } finally {
      this._wasm._free(ap, al);
      this._wasm._free(bp, bl);
    }
  }

  geodesicPath(keyA, keyB, steps) {
    this._ensureAlive();
    const [ap, al] = this._wasm._writeString(keyA);
    const [bp, bl] = this._wasm._writeString(keyB);
    try {
      this._wasm._check(
        this._wasm._exports.store_geodesic_path_raw(this._handle, ap, al, bp, bl, steps >>> 0)
      );
      const flat = Q64.decodeSlice(this._wasm._resultView());
      const pts = [];
      for (let i = 0; i < flat.length; i += 4) {
        const raw = flat.slice(i, i + 4);
        pts.push({ raw, floats: raw.map(Q64.toNumber) });
      }
      return pts;
    } finally {
      this._wasm._free(ap, al);
      this._wasm._free(bp, bl);
    }
  }

  _cmd(payload) {
    this._ensureAlive();
    const [cp, cl] = this._wasm._writeString(JSON.stringify(payload));
    try {
      this._wasm._check(this._wasm._exports.store_json_cmd(this._handle, cp, cl));
      const view = this._wasm._resultView();
      return view.byteLength === 0 ? undefined : JSON.parse(textDecoder.decode(view));
    } finally {
      this._wasm._free(cp, cl);
    }
  }

  children(path = "/") {
    return this._cmd({ op: "children", path });
  }

  list(prefix = "/") {
    return this._cmd({ op: "list", prefix });
  }

  setMeta(key, name, value) {
    this._cmd({ op: "set_meta", key, name, value });
  }

  getMeta(key) {
    return this._cmd({ op: "get_meta", key });
  }

  neighbors(key, k) {
    return this._cmd({ op: "neighbors", key, k });
  }

  neighborsSemantic(key, k, dimStart, dimEnd) {
    return normalizeHits(
      this._cmd({ op: "neighbors_semantic", key, k, dim_start: dimStart, dim_end: dimEnd })
    );
  }

  geodesicCorridor(keyA, keyB, steps, kPerStep) {
    return this._cmd({
      op: "geodesic_corridor",
      key_a: keyA,
      key_b: keyB,
      steps,
      k_per_step: kPerStep,
    }).map((s) => ({
      tRaw: BigInt(s.t_raw),
      t: s.t,
      hits: normalizeHits(s.hits),
    }));
  }

  findOutliers(prefix, zThreshold, dimStart, dimEnd) {
    return this._cmd({
      op: "find_outliers",
      prefix,
      z_threshold_raw: toQ64Raw(zThreshold).toString(),
      dim_start: dimStart,
      dim_end: dimEnd,
    }).map((o) => ({
      key: o.key,
      avgKnnDistanceRaw: BigInt(o.avg_knn_distance_raw),
      avgKnnDistance: o.avg_knn_distance,
      zScoreRaw: BigInt(o.z_score_raw),
      zScore: o.z_score,
      nearestPeer: o.nearest_peer,
      nearestDistanceRaw: BigInt(o.nearest_distance_raw),
      nearestDistance: o.nearest_distance,
    }));
  }

  buildSemanticDisk(anchors) {
    this._ensureAlive();
    const [rp, rl] = this._wasm._writeString(JSON.stringify({ anchors }));
    try {
      const handle = this._wasm._exports.disk_build_json(rp, rl);
      if (handle === 0) {
        throw new Error(`horon-wasm: ${this._wasm._lastError()}`);
      }
      return new HoronSemanticDisk(this._wasm, this._handle, handle);
    } finally {
      this._wasm._free(rp, rl);
    }
  }
}

/**
 * Handle to a `horon_engine::SemanticDisk` inside WebAssembly linear memory.
 */
export class HoronSemanticDisk {
  constructor(wasm, storeHandle, diskHandle) {
    this._wasm = wasm;
    this._storeHandle = storeHandle;
    this._handle = diskHandle;
    this._freed = false;
  }

  _ensureAlive() {
    if (this._freed) {
      throw new Error("horon-wasm: HoronSemanticDisk has already been freed");
    }
  }

  free() {
    if (!this._freed) {
      this._freed = true;
      this._wasm._exports.disk_free(this._handle);
    }
  }

  [Symbol.dispose]() {
    this.free();
  }

  position(key) {
    this._ensureAlive();
    const [kp, kl] = this._wasm._writeString(key);
    try {
      this._wasm._check(
        this._wasm._exports.disk_position_raw(this._handle, this._storeHandle, kp, kl)
      );
      const view = this._wasm._resultView();
      if (view.byteLength === 0) return null;
      const raw = Q64.decodeSlice(view);
      return { raw, floats: raw.map(Q64.toNumber) };
    } finally {
      this._wasm._free(kp, kl);
    }
  }

  conceptOf(key) {
    this._ensureAlive();
    const [kp, kl] = this._wasm._writeString(key);
    try {
      this._wasm._check(
        this._wasm._exports.disk_concept_of(this._handle, this._storeHandle, kp, kl)
      );
      return this._wasm._resultJson();
    } finally {
      this._wasm._free(kp, kl);
    }
  }

  nearest(key, k) {
    this._ensureAlive();
    const [kp, kl] = this._wasm._writeString(key);
    try {
      this._wasm._check(
        this._wasm._exports.disk_nearest(this._handle, this._storeHandle, kp, kl, k >>> 0)
      );
      return normalizeHits(this._wasm._resultJson());
    } finally {
      this._wasm._free(kp, kl);
    }
  }
}

/**
 * Instantiate `horon-wasm` from raw WASM bytes (`Uint8Array` / `ArrayBuffer`),
 * a `WebAssembly.Module`, or a `Response` (browser/edge streaming).
 */
export async function loadHoronWasm(source) {
  let instantiated;
  if (source instanceof WebAssembly.Module) {
    instantiated = { instance: await WebAssembly.instantiate(source, {}) };
  } else if (typeof Response !== "undefined" && source instanceof Response) {
    if (typeof WebAssembly.instantiateStreaming === "function") {
      instantiated = await WebAssembly.instantiateStreaming(source, {});
    } else {
      instantiated = await WebAssembly.instantiate(await source.arrayBuffer(), {});
    }
  } else {
    instantiated = await WebAssembly.instantiate(source, {});
  }
  return new HoronWasm(instantiated.instance);
}
