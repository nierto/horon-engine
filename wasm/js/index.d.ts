export type Q64Input = bigint | number | string;
export type Q64VectorInput = Uint8Array | ArrayLike<bigint | number>;

export interface Q64Point {
  raw: bigint[];
  floats: number[];
}

export interface RankedHit {
  key: string;
  distanceRaw: bigint;
  distance: number;
}

export interface CorridorStep {
  tRaw: bigint;
  t: number;
  hits: RankedHit[];
}

export interface SemanticOutlier {
  key: string;
  avgKnnDistanceRaw: bigint;
  avgKnnDistance: number;
  zScoreRaw: bigint;
  zScore: number;
  nearestPeer: string;
  nearestDistanceRaw: bigint;
  nearestDistance: number;
}

export declare const Q64: {
  readonly ONE: bigint;
  fromDecimal(str: string): bigint;
  fromNumber(x: number): bigint;
  toNumber(raw: bigint): number;
  encodeSlice(values: ArrayLike<bigint | number>): Uint8Array;
  decodeSlice(bytes: Uint8Array): bigint[];
};

export declare class HoronWasm {
  createStore(opts?: { capacity?: number; tau?: Q64Input }): HoronStore;
}

export declare class HoronStore implements Disposable {
  free(): void;
  [Symbol.dispose](): void;
  len(): number;
  maxDepth(): number;
  put(key: string, data: Uint8Array | string): void;
  putDataOnly(key: string, data: Uint8Array | string): void;
  get(key: string): Uint8Array;
  getText(key: string): string;
  remove(key: string): void;
  exists(key: string): boolean;
  embedAll(prefix?: string): number;
  children(path?: string): string[];
  list(prefix?: string): string[];
  setMeta(key: string, name: string, value: string): void;
  getMeta(key: string): Record<string, string>;
  setSemanticRaw(key: string, rawBytes: Uint8Array): void;
  setSemantic(key: string, values: Q64VectorInput): void;
  getSemanticRaw(key: string): Uint8Array;
  getSemantic(key: string): bigint[];
  positionRaw(key: string): Uint8Array;
  position(key: string): Q64Point;
  nearest(coords: Q64VectorInput, k?: number): RankedHit[];
  nearestInSubtree(prefix: string, coords: Q64VectorInput, k?: number): RankedHit[];
  neighbors(key: string, k: number): string[];
  nearestSemantic(query: Q64VectorInput, k: number, dimStart: number, dimEnd: number): RankedHit[];
  nearestSemanticInSubtree(
    prefix: string,
    query: Q64VectorInput,
    k: number,
    dimStart: number,
    dimEnd: number
  ): RankedHit[];
  neighborsSemantic(key: string, k: number, dimStart: number, dimEnd: number): RankedHit[];
  hyperbolicMidpoint(keyA: string, keyB: string): Q64Point;
  geodesicPath(keyA: string, keyB: string, steps: number): Q64Point[];
  geodesicCorridor(keyA: string, keyB: string, steps: number, kPerStep: number): CorridorStep[];
  findOutliers(prefix: string, zThreshold: Q64Input, dimStart: number, dimEnd: number): SemanticOutlier[];
  buildSemanticDisk(anchors: Array<[string, number]>): HoronSemanticDisk;
}

export declare class HoronSemanticDisk implements Disposable {
  free(): void;
  [Symbol.dispose](): void;
  position(key: string): Q64Point | null;
  conceptOf(key: string): string | null;
  nearest(key: string, k: number): RankedHit[];
}

export declare function loadHoronWasm(
  source: BufferSource | WebAssembly.Module | Response
): Promise<HoronWasm>;
