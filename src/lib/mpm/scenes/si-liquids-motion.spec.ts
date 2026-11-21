import { describe, expect, it } from 'vitest';
import {
	siLiquidsAcceleration,
	SI_LIQUIDS_STANDARD_GRAVITY_M_PER_S2 as G
} from './si-liquids-motion.js';

describe('SI liquid box motion', () => {
	it('points gravity along the tilt and clamps it to one g', () => {
		expect(siLiquidsAcceleration({ tilt: { x: 0, y: 1 } }, 0, 1 / 120)).toEqual({
			gravity: { x: 0, y: G },
			gravityMagnitude: G,
			oscillationAmplitude: 0
		});
		const steep = siLiquidsAcceleration({ tilt: { x: 3, y: 4 } }, 0, 1 / 120);
		expect(steep.gravity.x).toBeCloseTo(0.6 * G, 12);
		expect(steep.gravity.y).toBeCloseTo(0.8 * G, 12);
		expect(steep.gravityMagnitude).toBeCloseTo(G, 12);
		expect(
			siLiquidsAcceleration({ tilt: { x: 0, y: 0.25 } }, 0, 1 / 120).gravityMagnitude
		).toBeCloseTo(0.25 * G, 12);
	});

	it('adds the interval mean of a horizontal shake and reports its peak', () => {
		const quarterPeriod = siLiquidsAcceleration(
			{ tilt: { x: 0, y: 1 }, shakeAmplitudeG: 0.5, shakeFrequencyHz: 2 },
			0,
			0.125
		);
		// Mean of A sin(4 pi t) over the first quarter period is 2 A / pi.
		expect(quarterPeriod.gravity.x).toBeCloseTo((2 * 0.5 * G) / Math.PI, 12);
		expect(quarterPeriod.gravity.y).toBe(G);
		expect(quarterPeriod.oscillationAmplitude).toBeCloseTo(0.5 * G, 12);
		expect(
			siLiquidsAcceleration(
				{ tilt: { x: 0, y: 1 }, shakeAmplitudeG: 0.5, shakeFrequencyHz: 2 },
				0,
				0.5
			).gravity.x
		).toBeCloseTo(0, 12);
	});

	it('turns the gravity direction once per tumble period', () => {
		const quarter = siLiquidsAcceleration(
			{ tilt: { x: 0, y: 1 }, tumblePeriodSeconds: 4 },
			1,
			0
		);
		expect(quarter.gravity.x).toBeCloseTo(G, 12);
		expect(quarter.gravity.y).toBeCloseTo(0, 12);
		const half = siLiquidsAcceleration({ tilt: { x: 0, y: 1 }, tumblePeriodSeconds: 4 }, 2, 0);
		expect(half.gravity.y).toBeCloseTo(-G, 12);
		expect(half.gravityMagnitude).toBeCloseTo(G, 12);
	});

	it('adds a kick to both the acceleration and its bound', () => {
		const kicked = siLiquidsAcceleration(
			{ tilt: { x: 0, y: 1 }, kickG: { x: 0, y: -3 } },
			0,
			1 / 120
		);
		expect(kicked.gravity.y).toBeCloseTo(-2 * G, 12);
		expect(kicked.gravityMagnitude).toBeCloseTo(4 * G, 12);
	});

	it('rejects shaking beyond the supported amplitude and non-finite input', () => {
		expect(() =>
			siLiquidsAcceleration({ tilt: { x: 0, y: 1 }, shakeAmplitudeG: 2.5 }, 0, 0.01)
		).toThrow(/shake amplitude/);
		expect(() => siLiquidsAcceleration({ tilt: { x: Number.NaN, y: 1 } }, 0, 0.01)).toThrow(
			RangeError
		);
		expect(() => siLiquidsAcceleration({ tilt: { x: 0, y: 1 } }, 0, -1)).toThrow(RangeError);
	});
});
