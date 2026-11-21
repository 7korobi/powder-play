export type MpmConstitutiveModel = 'neo-hookean' | 'snow' | 'water' | 'oil' | 'powder';

export interface MpmTaitEquationOfState {
	readonly model: 'tait';
	readonly exponent: number;
}

export const MPM_CONSTITUTIVE_MODEL_CODES: Readonly<
	Record<MpmConstitutiveModel, number>
> = {
	'neo-hookean': 0,
	snow: 1,
	water: 2,
	oil: 3,
	powder: 4
};

export function normalizeMpmTaitEquationOfState(
	value: unknown,
	name: string
): MpmTaitEquationOfState | undefined {
	if (value === undefined) return undefined;
	if (typeof value !== 'object' || value === null || Array.isArray(value)) {
		throw new TypeError(`${name} must be an object.`);
	}
	const record = value as Record<string, unknown>;
	if (record.model !== 'tait') {
		throw new RangeError(`${name}.model must be 'tait'.`);
	}
	if (
		typeof record.exponent !== 'number' ||
		!Number.isFinite(record.exponent) ||
		record.exponent <= 0
	) {
		throw new RangeError(`${name}.exponent must be positive and finite.`);
	}
	return { model: 'tait', exponent: record.exponent };
}

export const MPM_LIQUID_CONTACT_SEPARATION_FRACTION = 0.25;
export const MPM_LIQUID_CONTACT_APPROACH_SPEED_MULTIPLIER = 1;
export const MPM_LIQUID_CONTACT_RELAXATION_SECONDS = 0.05;
export const MPM_LIQUID_STABLE_ORDER_EPSILON = 1e-3;
/**
 * Filled-node contact only: a node is on a resolved interface when the opposing phase-volume
 * gradients reach this fraction of its liquid volume (about 1–2 across a sharp interface,
 * below 0.3 inside a fine mixture or around a stray particle).
 */
export const MPM_LIQUID_CONTACT_RESOLVED_GRADIENT = 0.5;
/**
 * Filled-node contact only: dispersed phases separate along gravity at this many cells per
 * relaxation time for a unit density contrast (2.5 × 0.2 × 5 mm / 0.05 s = 50 mm/s for the
 * SI tank's oil in water).
 */
export const MPM_LIQUID_DEMIX_CELLS_PER_RELAXATION = 2.5;
export const MPM_TRIANGLE_FLUID_TANGENTIAL_DRAG_RATE = 4;
export const MPM_PARTICLE_MARKER_REFERENCE_AREA = 25;

export const SNOW_PLASTICITY = {
	compressionYield: 0.025,
	stretchYield: 0.0075,
	hardening: 10,
	minPlasticVolume: 0.6,
	maxPlasticVolume: 20,
	maxHardeningExponent: 20
} as const;

export function normalizeMpmConstitutiveModel(
	value: unknown,
	name: string
): MpmConstitutiveModel {
	if (value === undefined || value === 'neo-hookean') return 'neo-hookean';
	if (value === 'snow' || value === 'water' || value === 'oil' || value === 'powder') {
		return value;
	}
	throw new RangeError(
		`${name} must be 'neo-hookean', 'snow', 'water', 'oil', or 'powder'`
	);
}

export function encodeMpmConstitutiveModel(model: MpmConstitutiveModel): number {
	return MPM_CONSTITUTIVE_MODEL_CODES[model];
}

export function decodeMpmConstitutiveModel(code: number): MpmConstitutiveModel {
	switch (code) {
		case 0:
			return 'neo-hookean';
		case 1:
			return 'snow';
		case 2:
			return 'water';
		case 3:
			return 'oil';
		case 4:
			return 'powder';
		default:
			throw new RangeError(`GPU returned an unsupported MPM material model ${code}.`);
	}
}
