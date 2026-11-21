import { describe, expect, it } from 'vitest';
import { deriveMpmMlsGpuCflBounds } from '../kernels/cfl-bounds.js';
import { validateMpmMlsGpuInput } from '../kernels/layout.js';
import { MPM_SI_BOX_DOMAIN } from '../si-domain.js';
import {
	SI_FLUID_EFFECTIVE_SOUND_SPEED_M_PER_S,
	SI_FLUID_GRID,
	SI_FLUID_PARTICLE_SPACING_M
} from './si-fluid.js';
import {
	assignSiLiquidPhaseFields,
	createSiLiquidsScene,
	SI_LIQUIDS,
	SI_LIQUIDS_CONTACT_FILL,
	SI_LIQUIDS_CORRECTION,
	SI_LIQUIDS_DEFAULT_FILL_FRACTION,
	SI_LIQUIDS_DRIFT_SECONDS,
	SI_LIQUIDS_INVERTED_TILT_M
} from './si-liquids.js';

const BOX_HEIGHT = MPM_SI_BOX_DOMAIN.innerHeightM;

function heightRange(scene: ReturnType<typeof createSiLiquidsScene>, liquid: number) {
	const heights = scene.particles
		.filter((_, index) => scene.liquidIndices[index] === liquid)
		.map(({ position }) => BOX_HEIGHT - position.y);
	return [Math.min(...heights), Math.max(...heights)];
}

describe('SI multi-liquid scene', () => {
	it('fills 70% of the box with three equal layers, heaviest at the bottom', () => {
		const scene = createSiLiquidsScene({ latticeJitter: 0 });

		expect(SI_LIQUIDS_DEFAULT_FILL_FRACTION).toBe(0.7);
		expect(scene.config.grid).toEqual(SI_FLUID_GRID);
		expect(scene.fillHeightM).toBeCloseTo(0.14, 12);
		expect(scene.particleSpacingM).toBe(SI_FLUID_PARTICLE_SPACING_M);
		expect(scene.particles).toHaveLength(80 * 56);
		expect(scene.liquids.map(({ definition }) => definition.id)).toEqual([
			'oil',
			'water',
			'syrup'
		]);
		// 56 rows split into bands of 18, 19 and 19 rows from the top.
		expect(scene.liquids.map(({ particleCount }) => particleCount)).toEqual([
			18 * 80,
			19 * 80,
			19 * 80
		]);
		for (const liquid of scene.liquids) {
			expect(liquid.referenceAreaM2).toBeCloseTo(
				liquid.particleCount * SI_FLUID_PARTICLE_SPACING_M ** 2,
				15
			);
		}
		const [oil, water, syrup] = [0, 1, 2].map((liquid) => heightRange(scene, liquid));
		expect(syrup[0]).toBeCloseTo(SI_FLUID_PARTICLE_SPACING_M / 2, 12);
		expect(syrup[1]).toBeLessThan(water[0]);
		expect(water[1]).toBeLessThan(oil[0]);
		expect(oil[1]).toBeCloseTo(0.14 - SI_FLUID_PARTICLE_SPACING_M / 2, 12);
	});

	it('keeps every liquid at the common effective sound speed and its own density', () => {
		const scene = createSiLiquidsScene();
		const depth = MPM_SI_BOX_DOMAIN.extrusionDepthM;

		for (const { definition, material } of scene.liquids) {
			if (material.model !== 'water' && material.model !== 'oil') {
				throw new Error('Expected a liquid material.');
			}
			expect(material.density).toBeCloseTo(definition.referenceDensityKgPerM3 * depth, 10);
			expect(material.equationOfState).toEqual({ model: 'tait', exponent: 7.15 });
			const exponent = material.equationOfState?.exponent ?? Number.NaN;
			expect(Math.sqrt((exponent * material.lambda) / material.density)).toBeCloseTo(
				SI_FLUID_EFFECTIVE_SOUND_SPEED_M_PER_S,
				10
			);
			if (definition.dynamicViscosityPaS > 0) {
				expect(material.viscosity).toBeCloseTo(definition.dynamicViscosityPaS * depth, 12);
			} else {
				expect(material.viscosity).toBeUndefined();
			}
		}
		// The viscous liquids stay below the acoustic CFL speed, so they cost no extra microsteps.
		expect(deriveMpmMlsGpuCflBounds(scene.particles, scene.config)?.waveSpeedBound).toBeCloseTo(
			SI_FLUID_EFFECTIVE_SOUND_SPEED_M_PER_S,
			3
		);
	});

	it('puts liquids that touch in the settled stack into different velocity fields', () => {
		expect(assignSiLiquidPhaseFields([SI_LIQUIDS.oil, SI_LIQUIDS.water, SI_LIQUIDS.syrup])).toEqual(
			['oil', 'water', 'oil']
		);
		expect(assignSiLiquidPhaseFields([SI_LIQUIDS.syrup, SI_LIQUIDS.water])).toEqual([
			'oil',
			'water'
		]);
		expect(assignSiLiquidPhaseFields([SI_LIQUIDS.oil, SI_LIQUIDS.syrup])).toEqual([
			'water',
			'oil'
		]);
		expect(assignSiLiquidPhaseFields([SI_LIQUIDS.water])).toEqual(['water']);

		const scene = createSiLiquidsScene();
		expect(scene.liquids.map(({ phaseField, material }) => [phaseField, material.model])).toEqual(
			[
				['oil', 'oil'],
				['water', 'water'],
				['oil', 'oil']
			]
		);
	});

	it('asks the solver only for the corrections its mixture needs', () => {
		expect(createSiLiquidsScene().solverOptions).toEqual({
			...SI_LIQUIDS_CORRECTION,
			liquidContactFill: SI_LIQUIDS_CONTACT_FILL,
			liquidMixedDensityPhases: true,
			liquidDriftSeconds: SI_LIQUIDS_DRIFT_SECONDS
		});
		expect(createSiLiquidsScene({ liquids: ['oil', 'water'] }).solverOptions).toEqual({
			...SI_LIQUIDS_CORRECTION,
			liquidContactFill: SI_LIQUIDS_CONTACT_FILL
		});
		expect(createSiLiquidsScene({ liquids: ['water'] }).solverOptions).toEqual(
			SI_LIQUIDS_CORRECTION
		);
	});

	it('arranges the liquids upside down or side by side', () => {
		const layered = createSiLiquidsScene({ latticeJitter: 0 });
		const inverted = createSiLiquidsScene({ arrangement: 'inverted', latticeJitter: 0 });
		const columns = createSiLiquidsScene({ arrangement: 'columns', latticeJitter: 0 });

		// Lightest at the bottom, with interfaces tilted by ±5 mm so the overturn starts at once.
		const [oilRange, waterRange, syrupRange] = [0, 1, 2].map((liquid) =>
			heightRange(inverted, liquid)
		);
		expect(oilRange[0]).toBeLessThan(waterRange[0]);
		expect(waterRange[1]).toBeLessThan(syrupRange[1]);
		expect(oilRange[1] - waterRange[0]).toBeGreaterThan(0.005);
		expect(oilRange[1] - waterRange[0]).toBeLessThan(0.015);
		expect(SI_LIQUIDS_INVERTED_TILT_M).toBe(0.005);
		const inverseCounts = inverted.liquids.map(({ particleCount }) => particleCount).reverse();
		layered.liquids.forEach(({ particleCount }, index) => {
			expect(Math.abs(inverseCounts[index] - particleCount)).toBeLessThanOrEqual(80);
		});
		for (let liquid = 0; liquid < 3; liquid += 1) {
			expect(heightRange(columns, liquid)[1]).toBeCloseTo(0.14 - 0.00125, 12);
		}
		const xOf = (liquid: number) =>
			columns.particles
				.filter((_, index) => columns.liquidIndices[index] === liquid)
				.map(({ position }) => position.x);
		expect(Math.max(...xOf(0))).toBeLessThan(Math.min(...xOf(1)));
		expect(Math.max(...xOf(1))).toBeLessThan(Math.min(...xOf(2)));
	});

	it('scales the fill, the particle lattice and the viscosity', () => {
		const quarter = createSiLiquidsScene({ fillFraction: 0.25, liquids: ['water'] });
		const fine = createSiLiquidsScene({ particleRefinement: 2, latticeJitter: 0 });
		const coarse = createSiLiquidsScene({ latticeJitter: 0 });
		const inviscid = createSiLiquidsScene({ viscosityScale: 0 });

		expect(quarter.particles).toHaveLength(80 * 20);
		expect(quarter.fillHeightM).toBeCloseTo(0.05, 12);
		expect(fine.particles).toHaveLength(4 * coarse.particles.length);
		expect(fine.particleSpacingM).toBe(SI_FLUID_PARTICLE_SPACING_M / 2);
		expect(fine.config.particleVolume).toBeCloseTo(coarse.config.particleVolume / 4, 18);
		expect(inviscid.liquids.every(({ material }) => !('viscosity' in material))).toBe(true);
	});

	it('gives the GPU solver three materials and one palette colour for each liquid', () => {
		const scene = createSiLiquidsScene();
		const validated = validateMpmMlsGpuInput(scene.particles, scene.config);

		expect(validated.materialTable).toHaveLength(3);
		expect(validated.fluidPalette.map(({ color }) => color)).toEqual(
			scene.liquids.map(({ definition }) => [...definition.color])
		);
		expect(new Set(validated.fluidPalette.map(({ key }) => key)).size).toBe(3);
		expect(scene.config.wallFriction).toBe(0);
	});

	it('rejects unknown liquids and fills the solver cannot hold', () => {
		expect(() => createSiLiquidsScene({ liquids: [] })).toThrow(/distinct known liquid/);
		expect(() => createSiLiquidsScene({ liquids: ['water', 'water'] })).toThrow(
			/distinct known liquid/
		);
		expect(() => createSiLiquidsScene({ fillFraction: 0.95 })).toThrow(/fill fraction/);
		expect(() => createSiLiquidsScene({ viscosityScale: -1 })).toThrow(/viscosity scale/);
	});
});
