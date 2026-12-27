/* tslint:disable */
/* eslint-disable */

export class TopologyReport {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    estimated_crossing_number: number;
    is_entangled: boolean;
    knot_type: string;
    max_diameter: number;
    num_residues: number;
}

export function analyze_topology_wasm(coords: Float64Array): TopologyReport;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_get_topologyreport_estimated_crossing_number: (a: number) => number;
    readonly __wbg_get_topologyreport_is_entangled: (a: number) => number;
    readonly __wbg_get_topologyreport_knot_type: (a: number) => [number, number];
    readonly __wbg_get_topologyreport_max_diameter: (a: number) => number;
    readonly __wbg_get_topologyreport_num_residues: (a: number) => number;
    readonly __wbg_set_topologyreport_estimated_crossing_number: (a: number, b: number) => void;
    readonly __wbg_set_topologyreport_is_entangled: (a: number, b: number) => void;
    readonly __wbg_set_topologyreport_knot_type: (a: number, b: number, c: number) => void;
    readonly __wbg_set_topologyreport_max_diameter: (a: number, b: number) => void;
    readonly __wbg_set_topologyreport_num_residues: (a: number, b: number) => void;
    readonly __wbg_topologyreport_free: (a: number, b: number) => void;
    readonly analyze_topology_wasm: (a: number, b: number) => number;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
