import type { MpmMlsGpuConfig } from '../kernels/layout.js';
import type { MpmMlsGpuAtomicSolverOptions } from '../kernels/solver.js';
import type { MpmParticle } from '../reference/solver.js';
import {
	createMpmTaitLiquidMaterial,
	deriveTaitPressureCoefficientPa
} from '../reference/tait-eos.js';
import { MPM_SI_BOX_DOMAIN } from '../si-domain.js';

export const SI_FLUID_GRID_CELLS = 40;
export const SI_FLUID_GRID = {
	cellsX: SI_FLUID_GRID_CELLS,
	cellsY: SI_FLUID_GRID_CELLS,
	cellSize: MPM_SI_BOX_DOMAIN.innerWidthM / SI_FLUID_GRID_CELLS
} as const;
export const SI_FLUID_PARTICLE_SPACING_M = 0.0025;
export const SI_FLUID_FILL_HEIGHT_M = 0.05;
export const SI_FLUID_EFFECTIVE_SOUND_SPEED_M_PER_S = 20;
/** Standard since the liquid correction (ledger 2026-11-01); 0.3 is kept for comparison. */
export const SI_FLUID_COURANT_LIMIT = 0.4;
export const SI_FLUID_CONSERVATIVE_COURANT_LIMIT = 0.3;
export const SI_FLUID_FIXED_STEP_SECONDS = 1 / 120;
export const SI_FLUID_MAX_MICROSTEPS_PER_BATCH = 512;
export const SI_FLUID_WALL_FRICTION = 1;
/**
 * Constrain only the wall nodes. The legacy eight-cell taper scaled velocities every
 * microstep, so its damping grew with the microstep count (dt-dependent hydrostatics).
 */
export const SI_FLUID_WALL_BOUNDARY_CELLS = 1;

export const SI_TAIT_WATER_PARAMETERS = {
	referenceDensityKgPerM3: 998.2,
	exponent: 7.15,
	pressureCoefficientPa: deriveTaitPressureCoefficientPa(
		998.2,
		7.15,
		SI_FLUID_EFFECTIVE_SOUND_SPEED_M_PER_S
	),
	ambientPressurePa: 101_325
} as const;

export interface SiFluidScene {
	readonly particles: readonly MpmParticle[];
	readonly config: MpmMlsGpuConfig;
}

/** Particles per reference spacing along each axis; total mass and area are preserved. */
export type SiFluidParticleRefinement = 1 | 2 | 4;

/**
 * Deterministic seeding offset as a fraction of the particle spacing. A perfect lattice
 * separates along its rows when thin sheets stretch, which shows as regular striations.
 */
export const SI_FLUID_LATTICE_JITTER = 0.25;

/**
 * SI lab default (atomic solver only): sub-cell pair separation with spray settling, plus
 * dead-banded grid-fill relaxation and grid-averaged J smoothing. See docs/LEDGER-POWDER-PLAY.md.
 */
export const SI_FLUID_LIQUID_CORRECTION = {
	liquidFillRelaxationSeconds: 0.05,
	liquidJSmoothingSeconds: 0.05,
	liquidSeparationDistance: 0.9
} as const satisfies MpmMlsGpuAtomicSolverOptions;

export interface SiFluidSceneOptions {
	/** Maximum offset per axis as a fraction of the spacing; 0 keeps the regular lattice. */
	readonly latticeJitter?: number;
	/** Artificial effective sound speed for the Tait coefficient (experiments only). */
	readonly effectiveSoundSpeedMPerS?: number;
}

export function createSiFluidScene(
	particleRefinement: SiFluidParticleRefinement = 1,
	{
		latticeJitter = SI_FLUID_LATTICE_JITTER,
		effectiveSoundSpeedMPerS = SI_FLUID_EFFECTIVE_SOUND_SPEED_M_PER_S
	}: SiFluidSceneOptions = {}
): SiFluidScene {
	if (![1, 2, 4].includes(particleRefinement)) {
		throw new RangeError('SI particle refinement must be 1, 2, or 4.');
	}
	if (!Number.isFinite(latticeJitter) || latticeJitter < 0 || latticeJitter >= 0.5) {
		throw new RangeError('SI lattice jitter must be at least 0 and below half a spacing.');
	}
	if (!Number.isFinite(effectiveSoundSpeedMPerS) || effectiveSoundSpeedMPerS <= 0) {
		throw new RangeError('SI effective sound speed must be positive.');
	}
	const material = createMpmTaitLiquidMaterial(
		effectiveSoundSpeedMPerS === SI_FLUID_EFFECTIVE_SOUND_SPEED_M_PER_S
			? SI_TAIT_WATER_PARAMETERS
			: {
				...SI_TAIT_WATER_PARAMETERS,
				pressureCoefficientPa: deriveTaitPressureCoefficientPa(
					SI_TAIT_WATER_PARAMETERS.referenceDensityKgPerM3,
					SI_TAIT_WATER_PARAMETERS.exponent,
					effectiveSoundSpeedMPerS
				)
			},
		MPM_SI_BOX_DOMAIN.extrusionDepthM
	);
	const spacing = SI_FLUID_PARTICLE_SPACING_M / particleRefinement;
	const particleArea = spacing ** 2;
	const columns =
		Math.floor(MPM_SI_BOX_DOMAIN.innerWidthM / SI_FLUID_PARTICLE_SPACING_M) *
		particleRefinement;
	const rows =
		Math.floor(SI_FLUID_FILL_HEIGHT_M / SI_FLUID_PARTICLE_SPACING_M) * particleRefinement;
	const particles: MpmParticle[] = [];

	let seed = 0x2468ace1;
	const offset = () => {
		seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
		return latticeJitter * (2 * (seed / 4294967296) - 1);
	};
	for (let row = 0; row < rows; row += 1) {
		for (let column = 0; column < columns; column += 1) {
			particles.push({
				position: {
					x: (column + 0.5 + offset()) * spacing,
					y:
						MPM_SI_BOX_DOMAIN.innerHeightM -
						SI_FLUID_FILL_HEIGHT_M +
						(row + 0.5 + offset()) * spacing
				},
				velocity: { x: 0, y: 0 },
				C: { m00: 0, m01: 0, m10: 0, m11: 0 },
				F: { m00: 1, m01: 0, m10: 0, m11: 1 },
				volume: particleArea
			});
		}
	}

	return {
		particles,
		config: {
			grid: SI_FLUID_GRID,
			particleMass: material.density * particleArea,
			particleVolume: particleArea,
			particleMarkerReferenceArea: particleArea,
			material,
			wallFriction: SI_FLUID_WALL_FRICTION,
			wallBoundaryCells: SI_FLUID_WALL_BOUNDARY_CELLS
		}
	};
}
