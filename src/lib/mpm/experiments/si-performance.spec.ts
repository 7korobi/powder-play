import { describe, expect, it } from 'vitest';
import type { MpmParticle } from '../reference/solver.js';
import {
	runSiPerformanceExperiment,
	summarizeSiHydrostaticColumn,
	summarizeSiParticleDifference,
	summarizeSiWater,
	type SiPerformanceOptions
} from './si-performance.js';

const particle: MpmParticle = {
	position: { x: 0.1, y: 0.1 },
	velocity: { x: 3, y: 4 },
	C: { m00: 0, m01: 0, m10: 0, m11: 0 },
	F: { m00: 1, m01: 0, m10: 0, m11: 1 },
	volume: 0.001
};

describe('SI performance quality diagnostics', () => {
	it('measures current area, density error and speed rather than reference area alone', () => {
		const result = summarizeSiWater([
			particle,
			{ ...particle, F: { m00: 0.98, m01: 0, m10: 0, m11: 1 } }
		], 0.002);
		expect(result.areaRatio).toBeCloseTo(0.99);
		expect(result.areaDriftPercent).toBeCloseTo(-1);
		expect(result.densityErrorPercentP95).toBeCloseTo(100 * (1 / 0.98 - 1));
		expect(result.maximumSpeed).toBe(5);
	});

	it('rejects empty, invalid and non-positive states', () => {
		expect(() => summarizeSiWater([], 1)).toThrow();
		expect(() => summarizeSiWater([particle], 0)).toThrow();
		expect(() => summarizeSiWater([{ ...particle, volume: undefined }], 1)).toThrow();
		expect(() => summarizeSiWater([{ ...particle, velocity: { x: NaN, y: 0 } }], 1)).toThrow();
		expect(() => summarizeSiWater([{
			...particle, F: { m00: -1, m01: 0, m10: 0, m11: 1 }
		}], 1)).toThrow();
	});
});

describe('SI performance experiment options', () => {
	it('rejects unsupported grid refinements before requesting WebGPU', async () => {
		const options = JSON.parse('{"gridRefinement":3}') as SiPerformanceOptions;
		await expect(runSiPerformanceExperiment(options)).rejects.toThrow(
			'Invalid SI performance experiment options.'
		);
	});

	it('rejects invalid microstep budgets before requesting WebGPU', async () => {
		const options = JSON.parse('{"maxMicrostepsPerBatch":0}') as SiPerformanceOptions;
		await expect(runSiPerformanceExperiment(options)).rejects.toThrow(
			'Invalid SI performance experiment options.'
		);
	});

	it('rejects unknown gravity schedules before requesting WebGPU', async () => {
		const options = JSON.parse('{"gravitySchedule":"up"}') as SiPerformanceOptions;
		await expect(runSiPerformanceExperiment(options)).rejects.toThrow(
			'Invalid SI performance experiment options.'
		);
	});

	it('rejects unknown timing profiles and wall widths before requesting WebGPU', async () => {
		for (const raw of ['{"profile":"trace"}', '{"wallBoundaryCells":0.5}']) {
			const options = JSON.parse(raw) as SiPerformanceOptions;
			await expect(runSiPerformanceExperiment(options)).rejects.toThrow(
				'Invalid SI performance experiment options.'
			);
		}
	});
});

describe('SI hydrostatic and convergence diagnostics', () => {
	const column = {
		domainWidthM: 0.2,
		domainHeightM: 0.2,
		binHeightM: 0.005,
		referenceDensityKgPerM3: 998.2,
		pressureCoefficientPa: 55_842,
		exponent: 7.15,
		gravityMPerS2: 9.81
	};
	const spacing = 0.0025;
	const hydrostaticColumn = (): MpmParticle[] => {
		const particles: MpmParticle[] = [];
		for (let row = 0; row < 20; row += 1) {
			for (let column_ = 0; column_ < 80; column_ += 1) {
				const depth = (row + 0.5) * spacing;
				const pressure = column.referenceDensityKgPerM3 * column.gravityMPerS2 * depth;
				const determinant = Math.pow(
					1 + pressure / column.pressureCoefficientPa,
					-1 / column.exponent
				);
				const stretch = Math.sqrt(determinant);
				particles.push({
					position: { x: (column_ + 0.5) * spacing, y: 0.15 + depth },
					velocity: { x: 0, y: 0 },
					C: { m00: 0, m01: 0, m10: 0, m11: 0 },
					F: { m00: stretch, m01: 0, m10: 0, m11: stretch },
					volume: spacing ** 2 / determinant
				});
			}
		}
		return particles;
	};

	it('recovers the hydrostatic slope and surface of an exact Tait column', () => {
		const result = summarizeSiHydrostaticColumn(hydrostaticColumn(), column);
		expect(result.surfaceY).toBeCloseTo(0.15, 12);
		expect(result.columnHeightM).toBeCloseTo(0.05, 12);
		expect(result.slopeErrorPercent).toBeCloseTo(0, 6);
		expect(result.maximumBinErrorPa).toBeLessThan(1e-6);
		expect(result.profile).toHaveLength(10);
		expect(result.maximumSpeed).toBe(0);
	});

	it('rejects empty columns and non-positive parameters', () => {
		expect(() => summarizeSiHydrostaticColumn([], column)).toThrow();
		expect(() =>
			summarizeSiHydrostaticColumn(hydrostaticColumn(), { ...column, binHeightM: 0 })
		).toThrow();
	});

	it('measures slot-ordered position, velocity and centroid differences', () => {
		const reference = hydrostaticColumn();
		const candidate = reference.map((item) => ({
			...item,
			position: { x: item.position.x + 0.001, y: item.position.y },
			velocity: { x: 0, y: 0.5 }
		}));
		const result = summarizeSiParticleDifference(reference, candidate);
		expect(result.rmsPositionM).toBeCloseTo(0.001, 12);
		expect(result.maximumPositionM).toBeCloseTo(0.001, 12);
		expect(result.rmsVelocityMPerS).toBeCloseTo(0.5, 12);
		expect(result.centroidDifferenceM).toBeCloseTo(0.001, 12);
		expect(() => summarizeSiParticleDifference(reference, candidate.slice(1))).toThrow();
	});
});
