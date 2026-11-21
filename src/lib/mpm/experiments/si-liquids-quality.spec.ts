import { describe, expect, it } from 'vitest';
import { siLiquidsScheduleMotion } from './si-liquids-quality.js';

describe('SI liquids experiment schedules', () => {
	it('turns gravity through down, right, left and down every 0.75 s', () => {
		const tilts = [0, 0.75, 1.5, 2.25, 3].map(
			(time) => siLiquidsScheduleMotion({ kind: 'rotating' }, time).tilt
		);
		expect(tilts).toEqual([
			{ x: 0, y: 1 },
			{ x: 1, y: 0 },
			{ x: -1, y: 0 },
			{ x: 0, y: 1 },
			{ x: 0, y: 1 }
		]);
	});

	it('returns to plain gravity once a schedule settles', () => {
		const shake = { kind: 'shake', amplitudeG: 0.5, frequencyHz: 2, settleAfterSeconds: 3 } as const;
		expect(siLiquidsScheduleMotion(shake, 2.99)).toEqual({
			tilt: { x: 0, y: 1 },
			shakeAmplitudeG: 0.5,
			shakeFrequencyHz: 2
		});
		expect(siLiquidsScheduleMotion(shake, 3)).toEqual({ tilt: { x: 0, y: 1 } });
		expect(
			siLiquidsScheduleMotion({ kind: 'rotating', settleAfterSeconds: 2.25 }, 2.3).tilt
		).toEqual({ x: 0, y: 1 });
		expect(siLiquidsScheduleMotion({ kind: 'tumble', periodSeconds: 4 }, 1)).toEqual({
			tilt: { x: 0, y: 1 },
			tumblePeriodSeconds: 4
		});
		expect(siLiquidsScheduleMotion({ kind: 'down' }, 10)).toEqual({ tilt: { x: 0, y: 1 } });
	});
});
