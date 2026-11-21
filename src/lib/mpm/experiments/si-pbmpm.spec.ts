import { describe, expect, it } from 'vitest';
import { createSiFluidScene } from '../scenes/si-fluid.js';
import {
	mapSiPbMpmGridToPosition,
	mapSiPbMpmPositionToGrid,
	projectSiPbMpmVolumeIncrement,
	runSiPbMpmExperiment
} from './si-pbmpm.js';

describe('SI PB-MPM grid mapping', () => {
	it('uses grid-cell spacing for physical positions and round-trips the scene origin', () => {
		const firstParticle = createSiFluidScene(1, { latticeJitter: 0 }).particles[0];
		const gridPosition = mapSiPbMpmPositionToGrid(firstParticle.position);

		expect(gridPosition.x).toBeCloseTo(2.25);
		expect(gridPosition.y).toBeCloseTo(32.25);
		const worldPosition = mapSiPbMpmGridToPosition(gridPosition);
		expect(worldPosition.x).toBeCloseTo(firstParticle.position.x);
		expect(worldPosition.y).toBeCloseTo(firstParticle.position.y);
	});
});

describe('SI PB-MPM volume constraint', () => {
	it('applies an isotropic correction that cancels first-order volume error', () => {
		const jacobian = 0.9;
		const projected = projectSiPbMpmVolumeIncrement(jacobian, {
			m00: 0,
			m01: 0.02,
			m10: -0.01,
			m11: 0
		});

		expect(projected.m00).toBeCloseTo(0.5 * (1 / jacobian - 1));
		expect(projected.m11).toBeCloseTo(projected.m00);
		expect(projected.m01).toBe(0.02);
		expect(projected.m10).toBe(-0.01);
		expect(jacobian * (1 + projected.m00 + projected.m11)).toBeCloseTo(1);
	});

	it('rejects non-finite or non-positive deformation inputs', () => {
		expect(() => projectSiPbMpmVolumeIncrement(0, {
			m00: 0,
			m01: 0,
			m10: 0,
			m11: 0
		})).toThrow(RangeError);
		expect(() => projectSiPbMpmVolumeIncrement(1, {
			m00: Number.NaN,
			m01: 0,
			m10: 0,
			m11: 0
		})).toThrow(RangeError);
		expect(() => projectSiPbMpmVolumeIncrement(1, {
			m00: 0,
			m01: 0,
			m10: 0,
			m11: 0
		}, 2.1)).toThrow(RangeError);
	});

	it('rejects invalid experiment options before requesting WebGPU', async () => {
		await expect(runSiPbMpmExperiment({ simulationSeconds: 13 })).rejects.toThrow(
			'Invalid SI PB-MPM experiment options.'
		);
	});
});
