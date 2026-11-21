import type { MpmMlsGpuConfig } from '../kernels/layout.js';
import type { MpmMlsGpuAtomicSolverOptions } from '../kernels/solver.js';
import type { MpmMaterialParameters, MpmParticle } from '../reference/solver.js';
import {
	createMpmTaitLiquidMaterial,
	deriveTaitPressureCoefficientPa
} from '../reference/tait-eos.js';
import { MPM_SI_BOX_DOMAIN } from '../si-domain.js';
import {
	SI_FLUID_EFFECTIVE_SOUND_SPEED_M_PER_S,
	SI_FLUID_GRID,
	SI_FLUID_LATTICE_JITTER,
	SI_FLUID_PARTICLE_SPACING_M,
	SI_FLUID_WALL_BOUNDARY_CELLS,
	SI_TAIT_WATER_PARAMETERS
} from './si-fluid.js';

export type SiLiquidId = 'oil' | 'water' | 'syrup';

export interface SiLiquidDefinition {
	readonly id: SiLiquidId;
	readonly label: string;
	readonly referenceDensityKgPerM3: number;
	/** Newtonian dynamic viscosity; 0 leaves only the solver's numerical viscosity. */
	readonly dynamicViscosityPaS: number;
	/** Linear RGB used by the particle-splat liquid view. */
	readonly color: readonly [number, number, number];
}

/**
 * Illustrative liquids, exaggerated so their differences read at a 5 mm grid: the oil is
 * lighter and the syrup far more viscous than the everyday liquids they are named after.
 * The syrup's 15 Pa·s is the most this grid takes for free: its explicit viscous limit
 * 8 μ / (ρ₀ h) ≈ 17 m/s stays below the 20 m/s effective sound speed that sets the time step.
 */
export const SI_LIQUIDS = {
	oil: {
		id: 'oil',
		label: '油',
		referenceDensityKgPerM3: 800,
		dynamicViscosityPaS: 0.4,
		color: [0.96, 0.72, 0.2]
	},
	water: {
		id: 'water',
		label: '水',
		referenceDensityKgPerM3: SI_TAIT_WATER_PARAMETERS.referenceDensityKgPerM3,
		dynamicViscosityPaS: 0,
		color: [0.12, 0.48, 0.88]
	},
	syrup: {
		id: 'syrup',
		label: 'シロップ',
		referenceDensityKgPerM3: 1400,
		dynamicViscosityPaS: 15,
		color: [0.86, 0.2, 0.42]
	}
} as const satisfies Record<SiLiquidId, SiLiquidDefinition>;

/** `layered` is at rest; `inverted` and `columns` start out of equilibrium and overturn. */
export type SiLiquidsArrangement = 'layered' | 'inverted' | 'columns';
export type SiLiquidsParticleRefinement = 1 | 2;

export const SI_LIQUIDS_DEFAULT_IDS = ['oil', 'water', 'syrup'] as const satisfies readonly SiLiquidId[];
/** Liquid height as a fraction of the 200 mm box; the SI water lab uses 0.25. */
export const SI_LIQUIDS_DEFAULT_FILL_FRACTION = 0.7;
export const SI_LIQUIDS_MIN_FILL_FRACTION = 0.1;
export const SI_LIQUIDS_MAX_FILL_FRACTION = 0.9;
/**
 * Half-wave tilt of the interfaces in the `inverted` start. A perfectly level unstable stack
 * waits about a second for particle noise to grow; this starts the overturn at once.
 */
export const SI_LIQUIDS_INVERTED_TILT_M = 0.005;
/** Free-slip walls: a no-slip wall node drags a whole 5 mm cell and over-damps sloshing. */
export const SI_LIQUIDS_WALL_FRICTION = 0;

export interface SiLiquidsSceneOptions {
	/** Liquids to seed, each with an equal share of the filled area. */
	readonly liquids?: readonly SiLiquidId[];
	readonly fillFraction?: number;
	readonly arrangement?: SiLiquidsArrangement;
	readonly particleRefinement?: SiLiquidsParticleRefinement;
	readonly latticeJitter?: number;
	readonly effectiveSoundSpeedMPerS?: number;
	readonly wallFriction?: number;
	/** Multiplies every liquid's viscosity; 0 compares against inviscid liquids. */
	readonly viscosityScale?: number;
}

/**
 * The solver has two liquid velocity fields (its `water` and `oil` models). Liquids in
 * different fields stay separate through the phase contact; liquids in one field share its
 * velocity and can mix.
 */
export type SiLiquidPhaseField = 'water' | 'oil';

export interface SiLiquidsSceneLiquid {
	readonly definition: SiLiquidDefinition;
	readonly phaseField: SiLiquidPhaseField;
	readonly material: MpmMaterialParameters;
	readonly particleCount: number;
	/** Total reference (rest) area of this liquid's particles in m². */
	readonly referenceAreaM2: number;
}

export interface SiLiquidsScene {
	readonly particles: readonly MpmParticle[];
	readonly config: MpmMlsGpuConfig;
	/** Atomic-solver options this mixture needs; see `createSiLiquidsSolverOptions`. */
	readonly solverOptions: MpmMlsGpuAtomicSolverOptions;
	readonly liquids: readonly SiLiquidsSceneLiquid[];
	/** Index into `liquids` for each particle slot. */
	readonly liquidIndices: Uint8Array;
	readonly fillHeightM: number;
	readonly particleSpacingM: number;
}

/** The SI water lab's particle-distribution corrections, applied per phase field. */
export const SI_LIQUIDS_CORRECTION = {
	liquidFillRelaxationSeconds: 0.05,
	liquidJSmoothingSeconds: 0.05,
	liquidSeparationDistance: 0.9
} as const satisfies MpmMlsGpuAtomicSolverOptions;
/**
 * Terminal-slip time of liquids sharing a field: a stray drop of the lightest liquid inside
 * the heaviest rises at about 0.005 s × 0.75 × 9.81 m/s² ≈ 37 mm/s.
 */
export const SI_LIQUIDS_DRIFT_SECONDS = 0.005;
/**
 * The two phase fields touch where a node is at least this full of liquid. Their kernels
 * overlap across about one cell even when the liquids only meet, which is not contact.
 */
export const SI_LIQUIDS_CONTACT_FILL = 0.95;

/**
 * Stack the liquids by density and alternate the two fields around water, so every pair
 * that is adjacent in the settled stack sits in different fields and keeps a sharp interface.
 * Liquids that end up sharing a field are separated by another liquid when at rest.
 */
export function assignSiLiquidPhaseFields(
	liquids: readonly Pick<SiLiquidDefinition, 'id' | 'referenceDensityKgPerM3'>[]
): SiLiquidPhaseField[] {
	const ranked = liquids
		.map((_, index) => index)
		.sort(
			(first, second) =>
				liquids[first].referenceDensityKgPerM3 - liquids[second].referenceDensityKgPerM3
		);
	const waterRank = Math.max(
		0,
		ranked.findIndex((index) => liquids[index].id === 'water')
	);
	const fields: SiLiquidPhaseField[] = liquids.map(() => 'water');
	ranked.forEach((index, rank) => {
		fields[index] = Math.abs(rank - waterRank) % 2 === 0 ? 'water' : 'oil';
	});
	return fields;
}

function createLiquidMaterial(
	definition: SiLiquidDefinition,
	phaseField: SiLiquidPhaseField,
	effectiveSoundSpeedMPerS: number,
	viscosityScale: number
): MpmMaterialParameters {
	// Every liquid gets the same effective sound speed, so the CFL step matches the water lab.
	const material = createMpmTaitLiquidMaterial(
		{
			referenceDensityKgPerM3: definition.referenceDensityKgPerM3,
			exponent: SI_TAIT_WATER_PARAMETERS.exponent,
			pressureCoefficientPa: deriveTaitPressureCoefficientPa(
				definition.referenceDensityKgPerM3,
				SI_TAIT_WATER_PARAMETERS.exponent,
				effectiveSoundSpeedMPerS
			),
			ambientPressurePa: SI_TAIT_WATER_PARAMETERS.ambientPressurePa
		},
		MPM_SI_BOX_DOMAIN.extrusionDepthM,
		phaseField
	);
	const viscosity =
		definition.dynamicViscosityPaS * viscosityScale * MPM_SI_BOX_DOMAIN.extrusionDepthM;
	return viscosity > 0 ? { ...material, viscosity } : material;
}

export function createSiLiquidsScene({
	liquids: liquidIds = SI_LIQUIDS_DEFAULT_IDS,
	fillFraction = SI_LIQUIDS_DEFAULT_FILL_FRACTION,
	arrangement = 'layered',
	particleRefinement = 1,
	latticeJitter = SI_FLUID_LATTICE_JITTER,
	effectiveSoundSpeedMPerS = SI_FLUID_EFFECTIVE_SOUND_SPEED_M_PER_S,
	wallFriction = SI_LIQUIDS_WALL_FRICTION,
	viscosityScale = 1
}: SiLiquidsSceneOptions = {}): SiLiquidsScene {
	if (
		liquidIds.length === 0 ||
		new Set(liquidIds).size !== liquidIds.length ||
		liquidIds.some((id) => !Object.hasOwn(SI_LIQUIDS, id))
	) {
		throw new RangeError('SI liquids must be a non-empty list of distinct known liquid ids.');
	}
	if (
		!Number.isFinite(fillFraction) ||
		fillFraction < SI_LIQUIDS_MIN_FILL_FRACTION ||
		fillFraction > SI_LIQUIDS_MAX_FILL_FRACTION
	) {
		throw new RangeError(
			`SI liquid fill fraction must be within ${SI_LIQUIDS_MIN_FILL_FRACTION} and ${SI_LIQUIDS_MAX_FILL_FRACTION}.`
		);
	}
	if (arrangement !== 'layered' && arrangement !== 'inverted' && arrangement !== 'columns') {
		throw new RangeError('SI liquid arrangement must be layered, inverted, or columns.');
	}
	if (particleRefinement !== 1 && particleRefinement !== 2) {
		throw new RangeError('SI liquid particle refinement must be 1 or 2.');
	}
	if (!Number.isFinite(latticeJitter) || latticeJitter < 0 || latticeJitter >= 0.5) {
		throw new RangeError('SI lattice jitter must be at least 0 and below half a spacing.');
	}
	if (!Number.isFinite(effectiveSoundSpeedMPerS) || effectiveSoundSpeedMPerS <= 0) {
		throw new RangeError('SI effective sound speed must be positive.');
	}
	if (!Number.isFinite(wallFriction) || wallFriction < 0 || wallFriction > 1) {
		throw new RangeError('SI liquid wall friction must be between zero and one.');
	}
	if (!Number.isFinite(viscosityScale) || viscosityScale < 0) {
		throw new RangeError('SI liquid viscosity scale must be finite and non-negative.');
	}

	const definitions: readonly SiLiquidDefinition[] = liquidIds.map((id) => SI_LIQUIDS[id]);
	const phaseFields = assignSiLiquidPhaseFields(definitions);
	const materials = definitions.map((definition, index) =>
		createLiquidMaterial(
			definition,
			phaseFields[index],
			effectiveSoundSpeedMPerS,
			viscosityScale
		)
	);
	// Two rest densities in one field need the reference-volume transfer and the drift.
	const sharesField = phaseFields.some(
		(field, index) => phaseFields.indexOf(field) !== index
	);
	// Heaviest first: band 0 is the bottom layer (or the left column).
	const stableOrder = definitions
		.map((_, index) => index)
		.sort(
			(first, second) =>
				definitions[second].referenceDensityKgPerM3 -
				definitions[first].referenceDensityKgPerM3
		);
	const bandOrder =
		arrangement === 'inverted'
			? [...stableOrder].reverse()
			: arrangement === 'columns'
				? definitions.map((_, index) => index)
				: stableOrder;

	const spacing = SI_FLUID_PARTICLE_SPACING_M / particleRefinement;
	const particleArea = spacing ** 2;
	const columns =
		Math.floor(MPM_SI_BOX_DOMAIN.innerWidthM / SI_FLUID_PARTICLE_SPACING_M) *
		particleRefinement;
	const rows = Math.round(
		(fillFraction * MPM_SI_BOX_DOMAIN.innerHeightM) / spacing
	);
	const fillHeightM = rows * spacing;
	const bandCount = bandOrder.length;
	const particles: MpmParticle[] = [];
	const indices: number[] = [];
	const counts = definitions.map(() => 0);

	let seed = 0x2468ace1;
	const offset = () => {
		seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
		return latticeJitter * (2 * (seed / 4294967296) - 1);
	};
	// Rows run top to bottom like the SI water scene, so row 0 is the liquid surface.
	for (let row = 0; row < rows; row += 1) {
		for (let column = 0; column < columns; column += 1) {
			const tiltRows =
				arrangement === 'inverted'
					? (SI_LIQUIDS_INVERTED_TILT_M / spacing) *
						Math.cos((Math.PI * (column + 0.5)) / columns)
					: 0;
			const band =
				arrangement === 'columns'
					? Math.min(bandCount - 1, Math.floor((column * bandCount) / columns))
					: Math.min(
							bandCount - 1,
							Math.max(0, Math.floor(((rows - 1 - row - tiltRows) * bandCount) / rows))
						);
			const liquidIndex = bandOrder[band];
			particles.push({
				position: {
					x: (column + 0.5 + offset()) * spacing,
					y:
						MPM_SI_BOX_DOMAIN.innerHeightM -
						fillHeightM +
						(row + 0.5 + offset()) * spacing
				},
				velocity: { x: 0, y: 0 },
				C: { m00: 0, m01: 0, m10: 0, m11: 0 },
				F: { m00: 1, m01: 0, m10: 0, m11: 1 },
				volume: particleArea,
				material: materials[liquidIndex]
			});
			indices.push(liquidIndex);
			counts[liquidIndex] += 1;
		}
	}

	const waterMaterial = createMpmTaitLiquidMaterial(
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

	return {
		particles,
		config: {
			grid: SI_FLUID_GRID,
			// Reference mass for the fixed-point transfer; liquids derive theirs from density.
			particleMass: waterMaterial.density * particleArea,
			particleVolume: particleArea,
			particleMarkerReferenceArea: particleArea,
			material: waterMaterial,
			wallFriction,
			wallBoundaryCells: SI_FLUID_WALL_BOUNDARY_CELLS,
			fluidPalette: definitions.map(({ color }, index) => ({
				material: materials[index],
				color
			}))
		},
		solverOptions: {
			...SI_LIQUIDS_CORRECTION,
			...(new Set(phaseFields).size > 1 ? { liquidContactFill: SI_LIQUIDS_CONTACT_FILL } : {}),
			...(sharesField
				? { liquidMixedDensityPhases: true, liquidDriftSeconds: SI_LIQUIDS_DRIFT_SECONDS }
				: {})
		},
		liquids: definitions.map((definition, index) => ({
			definition,
			phaseField: phaseFields[index],
			material: materials[index],
			particleCount: counts[index],
			referenceAreaM2: counts[index] * particleArea
		})),
		liquidIndices: Uint8Array.from(indices),
		fillHeightM,
		particleSpacingM: spacing
	};
}
