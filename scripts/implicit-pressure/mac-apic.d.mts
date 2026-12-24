/**
 * Types of what the app and its tests use of mac-apic.mjs, the implicit-pressure prototype's solver (plain JavaScript,
 * which the prototype's page takes in as one text). See src/lib/mpm/reference/implicit-pressure.ts.
 */
export interface ImplicitOptions {
	liquids?: string[];
	/** 'layered', 'inverted' or 'columns'. */
	arrangement?: string;
	/** A scene of its own: 'down', 'column', 'shake', 'rotating' and others. */
	scenario?: string;
	shape?: 'box' | 'circle';
	/** The share of the box the liquid fills. */
	fill?: number;
	/** Residual of a pressure solve relative to its right-hand side. */
	tolerance?: number;
	/** The most iterations of a pressure solve. */
	maxIterations?: number;
	[name: string]: unknown;
}

export interface ImplicitDiagnostics {
	/** The area under the liquid's surface, as a share of the area its particles stand for. */
	envelope: number;
	centroidMm: number;
	rmsSpeed: number;
	maximumSpeed: number;
}

export interface ImplicitSimulation {
	/** Advances 1/120 s and returns the number of steps it took. `gravityAt` gives the body force (m/s²) at a time. */
	update(gravityAt?: (time: number) => [number, number]): number;
	diagnostics(): ImplicitDiagnostics;
	readonly time: number;
	readonly options: Required<Pick<ImplicitOptions, 'tolerance' | 'maxIterations'>> & ImplicitOptions;
	readonly state: {
		readonly n: number;
		readonly x: Float64Array;
		readonly y: Float64Array;
		readonly vx: Float64Array;
		readonly vy: Float64Array;
		readonly kind: Uint8Array;
	};
	/** Sums over all steps; `worstResidual` is the largest relative residual a step's solve ended with. */
	readonly stats: { steps: number; solves: number; iterations: number; maxIterations: number; unconverged: number; worstResidual: number };
}

/** A new box. The module holds one at a time: an earlier one refuses to go on. */
export function createSimulation(options?: ImplicitOptions): ImplicitSimulation;
