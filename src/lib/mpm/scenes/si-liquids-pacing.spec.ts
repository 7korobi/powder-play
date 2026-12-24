import { describe, expect, it } from 'vitest';
import {
	classifySiLiquidsHeadroom,
	estimateRefreshRateHz,
	estimateSiLiquidsPacings,
	isSiLiquidsProbeTrialComplete,
	recommendSiLiquidsPacing,
	siLiquidsMacrostepsPerUpdate,
	siLiquidsStartPacing,
	SI_LIQUIDS_COURANT_LIMIT,
	SI_LIQUIDS_DEFAULT_PACING,
	SI_LIQUIDS_RENDER_SCALES,
	SI_LIQUIDS_TIME_SCALES,
	SI_LIQUIDS_UPDATE_RATES,
	type SiLiquidsProbe,
	type SiLiquidsRenderScale,
	type SiLiquidsTimeScale,
	type SiLiquidsUpdateRate
} from './si-liquids-pacing.js';

/** A device whose GPU does one thing at a time. */
interface Device {
	/** What a round trip costs on top of its microsteps. */
	readonly roundTripSeconds: number;
	readonly microstepSeconds: number;
	/** Frame cost at full resolution; it scales with the pixel count. */
	readonly frameSeconds: number;
	readonly refreshRateHz: number;
}

interface ProbeConditions {
	readonly timeScale?: SiLiquidsTimeScale;
	readonly trialRenderScale?: SiLiquidsRenderScale;
	readonly microstepsPerMacrostep?: (updateRate: SiLiquidsUpdateRate) => number;
}

/** What the lab would measure on `device`: one simulated second per update rate. */
function probeOf(
	device: Device,
	{
		timeScale = 1,
		trialRenderScale = 1,
		microstepsPerMacrostep = () => 100
	}: ProbeConditions = {}
): SiLiquidsProbe {
	const frame = device.frameSeconds * trialRenderScale ** 2;
	return {
		trials: SI_LIQUIDS_UPDATE_RATES.map((updateRate) => {
			const microsteps = 120 * microstepsPerMacrostep(updateRate);
			const simulation =
				updateRate * device.roundTripSeconds + microsteps * device.microstepSeconds;
			let renders = Math.min(device.refreshRateHz / timeScale, updateRate);
			let busySeconds = simulation + renders * frame;
			if (busySeconds > 1 / timeScale) {
				// Saturated: the simulated second takes `busySeconds` of wall time.
				renders = updateRate;
				busySeconds = simulation + renders * frame;
				if (device.refreshRateHz * busySeconds < updateRate) {
					busySeconds = simulation / (1 - device.refreshRateHz * frame);
					renders = device.refreshRateHz * busySeconds;
				}
			}
			const wallSeconds = Math.max(busySeconds, 1 / timeScale);
			return {
				updateRate,
				load: {
					wallSeconds,
					busySeconds,
					simulatedSeconds: 1,
					microsteps,
					batches: updateRate,
					renders,
					utilization: busySeconds / wallSeconds,
					effectiveSpeed: 1 / wallSeconds,
					capacity: 1 / busySeconds
				}
			};
		}),
		trialRenderScale,
		renderCosts: SI_LIQUIDS_RENDER_SCALES.map((renderScale) => ({
			renderScale,
			secondsPerFrame: device.frameSeconds * renderScale ** 2
		})),
		refreshRateHz: device.refreshRateHz
	};
}

const FAST: Device = {
	roundTripSeconds: 0.0005,
	microstepSeconds: 0.00002,
	frameSeconds: 0.0005,
	refreshRateHz: 120
};

describe('SI liquids pacing options', () => {
	it('fuses macrosteps to reach the lower update rates', () => {
		expect(SI_LIQUIDS_UPDATE_RATES.map(siLiquidsMacrostepsPerUpdate)).toEqual([1, 2, 4]);
		expect(SI_LIQUIDS_DEFAULT_PACING).toEqual({ updateRate: 120, renderScale: 1, timeScale: 1 });
	});

	it('starts a handheld at 30 updates a second and half speed, anything else at full', () => {
		expect(siLiquidsStartPacing((query) => query === '(pointer: coarse) and (hover: none)')).toEqual({
			updateRate: 30,
			renderScale: 1,
			timeScale: 0.5
		});
		expect(siLiquidsStartPacing(() => false)).toEqual(SI_LIQUIDS_DEFAULT_PACING);
		expect(SI_LIQUIDS_COURANT_LIMIT).toBe(0.6);
	});

	it('classifies headroom against the comfortable and minimum margins', () => {
		expect(classifySiLiquidsHeadroom(2)).toBe('comfortable');
		expect(classifySiLiquidsHeadroom(1.3)).toBe('comfortable');
		expect(classifySiLiquidsHeadroom(1.29)).toBe('tight');
		expect(classifySiLiquidsHeadroom(1.05)).toBe('tight');
		expect(classifySiLiquidsHeadroom(1.04)).toBe('overloaded');
		expect(classifySiLiquidsHeadroom(0)).toBe('overloaded');
		expect(() => classifySiLiquidsHeadroom(Number.NaN)).toThrow(RangeError);
		expect(() => classifySiLiquidsHeadroom(-1)).toThrow(RangeError);
	});

	it('ends a trial sooner on a device that completes batches quickly', () => {
		expect(isSiLiquidsProbeTrialComplete(999, 100)).toBe(false);
		expect(isSiLiquidsProbeTrialComplete(1000, 5)).toBe(false);
		expect(isSiLiquidsProbeTrialComplete(1000, 6)).toBe(true);
		expect(isSiLiquidsProbeTrialComplete(2999, 2)).toBe(false);
		expect(isSiLiquidsProbeTrialComplete(3000, 2)).toBe(true);
		expect(isSiLiquidsProbeTrialComplete(19_999, 1)).toBe(false);
		expect(isSiLiquidsProbeTrialComplete(20_000, 1)).toBe(true);
	});
});

describe('display refresh estimate', () => {
	const intervals = (periodMs: number, count = 40): number[] => Array(count).fill(periodMs);

	it('recognises common refresh rates from animation-frame intervals', () => {
		expect(estimateRefreshRateHz(intervals(1000 / 60))).toBe(60);
		expect(estimateRefreshRateHz(intervals(8.3))).toBe(120);
		expect(estimateRefreshRateHz(intervals(6.94))).toBe(144);
		expect(estimateRefreshRateHz(intervals(1000 / 85))).toBe(85);
	});

	it('is not misled by missed frames or jitter', () => {
		const missed = intervals(16.7).map((interval, index) =>
			index % 3 === 0 ? interval * 2 : interval
		);
		expect(estimateRefreshRateHz(missed)).toBe(60);
		const jitter = intervals(16.7).map((interval, index) => interval + (index % 2 ? 0.6 : -0.6));
		expect(estimateRefreshRateHz(jitter)).toBe(60);
	});

	it('waits for enough frames', () => {
		expect(estimateRefreshRateHz(intervals(16.7, 7))).toBeNull();
		expect(estimateRefreshRateHz([0, Number.NaN, -3])).toBeNull();
	});
});

describe('SI liquids pacing estimates', () => {
	it('reproduces the measured capacity of each trial', () => {
		for (const timeScale of SI_LIQUIDS_TIME_SCALES) {
			for (const device of [
				FAST,
				{ ...FAST, microstepSeconds: 0.0001, refreshRateHz: 60 },
				{ ...FAST, microstepSeconds: 0.0002, frameSeconds: 0.004, refreshRateHz: 60 }
			]) {
				const probe = probeOf(device, { timeScale, trialRenderScale: 0.75 });
				const estimates = estimateSiLiquidsPacings(probe);
				for (const { updateRate, load } of probe.trials) {
					const estimate = estimates.find(
						(candidate) =>
							candidate.updateRate === updateRate &&
							candidate.renderScale === 0.75 &&
							candidate.timeScale === timeScale
					);
					expect(estimate?.capacity).toBeCloseTo(load.capacity ?? Number.NaN, 9);
				}
			}
		}
	});

	it('judges every update rate, resolution and time scale', () => {
		const estimates = estimateSiLiquidsPacings(probeOf(FAST));
		expect(estimates).toHaveLength(27);
		// 60 round trips, 12,000 microsteps and 60 frames per simulated second.
		const half = estimates.find(
			(estimate) =>
				estimate.updateRate === 60 && estimate.renderScale === 1 && estimate.timeScale === 1
		);
		expect(half?.capacity).toBeCloseTo(1 / (0.03 + 0.24 + 0.03), 9);
		expect(half?.headroom).toBeCloseTo(half?.capacity ?? 0, 12);
		expect(half?.status).toBe('comfortable');
		expect(half?.framesPerSecond).toBe(60);
	});

	it('renders every update in slow motion until the display limits it', () => {
		const device = { ...FAST, refreshRateHz: 60 };
		const estimates = estimateSiLiquidsPacings(probeOf(device));
		const at = (updateRate: SiLiquidsUpdateRate, timeScale: SiLiquidsTimeScale) =>
			estimates.find(
				(estimate) =>
					estimate.updateRate === updateRate &&
					estimate.renderScale === 1 &&
					estimate.timeScale === timeScale
			);
		// At real time a 60 Hz display shows every second update of 120.
		expect(at(120, 1)?.capacity).toBeCloseTo(1 / (0.06 + 0.24 + 60 * 0.0005), 9);
		expect(at(120, 1)?.framesPerSecond).toBe(60);
		// At half speed it shows all of them.
		expect(at(120, 0.5)?.capacity).toBeCloseTo(1 / (0.06 + 0.24 + 120 * 0.0005), 9);
		expect(at(120, 0.5)?.framesPerSecond).toBe(60);
		expect(at(60, 0.5)?.framesPerSecond).toBe(30);
		expect(at(30, 0.25)?.framesPerSecond).toBe(7.5);
	});

	it('counts the extra frames a device that falls behind has to draw', () => {
		const device: Device = {
			roundTripSeconds: 0,
			microstepSeconds: 0.000125,
			frameSeconds: 0.005,
			refreshRateHz: 60
		};
		const [estimate] = estimateSiLiquidsPacings(probeOf(device)).filter(
			(candidate) =>
				candidate.updateRate === 120 && candidate.renderScale === 1 && candidate.timeScale === 1
		);
		// 1.5 s of batches; the simulated second then spans 126 refreshes, so all 120 updates are drawn.
		expect(estimate?.capacity).toBeCloseTo(1 / (1.5 + 120 * 0.005), 9);
		expect(estimate?.status).toBe('overloaded');
	});

	it('judges every trial at the average microstep load of the probe', () => {
		// The liquid happened to be calm during the trial of 30 updates.
		const calmAtThirty = probeOf(FAST, {
			microstepsPerMacrostep: (updateRate) => (updateRate === 30 ? 80 : 120)
		});
		const capacity = (updateRate: SiLiquidsUpdateRate) =>
			estimateSiLiquidsPacings(calmAtThirty).find(
				(estimate) =>
					estimate.updateRate === updateRate &&
					estimate.renderScale === 1 &&
					estimate.timeScale === 1
			)?.capacity ?? Number.NaN;
		// On average the probe needed (120 + 120 + 80) / 3 microsteps per macrostep. A trial's
		// round trips are scaled along with its microsteps.
		const average = 320 / 3;
		expect(capacity(30)).toBeCloseTo(1 / ((0.015 + 0.192) * (average / 80) + 0.015), 9);
		expect(capacity(120)).toBeCloseTo(1 / ((0.06 + 0.288) * (average / 120) + 0.06), 9);
		// Without the scaling the calm trial would make 30 updates look far lighter than 120.
		expect(capacity(30) / capacity(120)).toBeLessThan(1 / (0.207 + 0.015) / (1 / (0.348 + 0.06)));
	});

	it('never attributes a whole trial to rendering', () => {
		const probe = probeOf(FAST);
		const inflated: SiLiquidsProbe = {
			...probe,
			renderCosts: probe.renderCosts.map((cost) => ({ ...cost, secondsPerFrame: 1 }))
		};
		for (const estimate of estimateSiLiquidsPacings(inflated)) {
			expect(estimate.capacity).toBeGreaterThan(0);
			expect(Number.isFinite(estimate.capacity)).toBe(true);
		}
	});

	it('rejects a probe it cannot interpret', () => {
		const probe = probeOf(FAST);
		expect(() => estimateSiLiquidsPacings({ ...probe, refreshRateHz: 0 })).toThrow(RangeError);
		expect(() =>
			estimateSiLiquidsPacings({ ...probe, renderCosts: probe.renderCosts.slice(1) })
		).toThrow(/frame cost/);
		expect(() =>
			estimateSiLiquidsPacings({
				...probe,
				renderCosts: [{ renderScale: 1, secondsPerFrame: Number.NaN }]
			})
		).toThrow(RangeError);
	});
});

describe('SI liquids pacing recommendation', () => {
	const pick = (device: Device, conditions?: ProbeConditions) => {
		const recommendation = recommendSiLiquidsPacing(probeOf(device, conditions));
		if (recommendation === null) throw new Error('expected a recommendation');
		const { updateRate, renderScale, timeScale, status } = recommendation.recommended;
		return { updateRate, renderScale, timeScale, status };
	};

	it('keeps everything on a fast device with a 120 Hz display', () => {
		expect(pick(FAST)).toEqual({
			updateRate: 120,
			renderScale: 1,
			timeScale: 1,
			status: 'comfortable'
		});
	});

	it('does not update more often than the display refreshes', () => {
		expect(pick({ ...FAST, refreshRateHz: 60 })).toEqual({
			updateRate: 60,
			renderScale: 1,
			timeScale: 1,
			status: 'comfortable'
		});
	});

	it('fuses updates when round trips are what the device cannot afford', () => {
		// 120 round trips of 4 ms leave 11% headroom; 60 leave 59%.
		expect(
			pick({
				roundTripSeconds: 0.004,
				microstepSeconds: 0.00003,
				frameSeconds: 0.0005,
				refreshRateHz: 120
			})
		).toEqual({ updateRate: 60, renderScale: 1, timeScale: 1, status: 'comfortable' });
	});

	it('lowers the resolution before the frame rate drops below 60', () => {
		// 60 full-resolution frames of 8 ms fill the second; a quarter of the pixels fits.
		expect(
			pick({
				roundTripSeconds: 0.0005,
				microstepSeconds: 0.00004,
				frameSeconds: 0.008,
				refreshRateHz: 60
			})
		).toEqual({ updateRate: 60, renderScale: 0.5, timeScale: 1, status: 'comfortable' });
	});

	it('prefers full resolution at 60 frames to a lower one at 120', () => {
		// 120 updates fit only at 0.75 resolution; 60 updates fit at full resolution.
		expect(
			pick({
				roundTripSeconds: 0.0005,
				microstepSeconds: 0.00003,
				frameSeconds: 0.003,
				refreshRateHz: 120
			})
		).toEqual({ updateRate: 60, renderScale: 1, timeScale: 1, status: 'comfortable' });
	});

	it('keeps 60 frames with a tight fit rather than halve them for headroom', () => {
		// Nearly all of the load is microsteps. 30 updates would be comfortable (1.31), while
		// 60 are tight at every resolution (1.27 to 1.29).
		const device: Device = {
			roundTripSeconds: 0.0005,
			microstepSeconds: 0.000062,
			frameSeconds: 0.0002,
			refreshRateHz: 60
		};
		const realTime = estimateSiLiquidsPacings(probeOf(device)).filter(
			(estimate) => estimate.timeScale === 1
		);
		expect(
			realTime.filter(({ updateRate }) => updateRate === 30).map(({ status }) => status)
		).toEqual(['comfortable', 'comfortable', 'comfortable']);
		expect(
			realTime.filter(({ updateRate }) => updateRate === 60).map(({ status }) => status)
		).toEqual(['tight', 'tight', 'tight']);
		expect(pick(device)).toEqual({
			updateRate: 60,
			renderScale: 1,
			timeScale: 1,
			status: 'tight'
		});
	});

	it('gives up resolution for headroom at the same frame rate', () => {
		// 60 full-resolution frames are tight (1.11); at 0.75 resolution they are comfortable.
		expect(
			pick({
				roundTripSeconds: 0.0005,
				microstepSeconds: 0.00004,
				frameSeconds: 0.0065,
				refreshRateHz: 60
			})
		).toEqual({ updateRate: 60, renderScale: 0.75, timeScale: 1, status: 'comfortable' });
	});

	it('accepts a tight fit at real time before slowing down', () => {
		// 60 updates leave 19% headroom; half speed would leave far more.
		expect(
			pick({
				roundTripSeconds: 0.0005,
				microstepSeconds: 0.000065,
				frameSeconds: 0.0005,
				refreshRateHz: 60
			})
		).toEqual({ updateRate: 60, renderScale: 1, timeScale: 1, status: 'tight' });
	});

	it('does not recommend a pacing that only just keeps up', () => {
		// At half speed the best pacing has 12% headroom, short of the 15% asked of a
		// recommendation; a quarter speed has plenty.
		const device: Device = {
			roundTripSeconds: 0.0005,
			microstepSeconds: 0.000145,
			frameSeconds: 0.0032,
			refreshRateHz: 60
		};
		const halfSpeed = estimateSiLiquidsPacings(probeOf(device)).filter(
			(estimate) => estimate.timeScale === 0.5
		);
		expect(halfSpeed.some(({ status }) => status === 'tight')).toBe(true);
		expect(Math.max(...halfSpeed.map(({ headroom }) => headroom))).toBeCloseTo(1.124, 3);
		expect(pick(device)).toEqual({
			updateRate: 120,
			renderScale: 1,
			timeScale: 0.25,
			status: 'comfortable'
		});
	});

	it('slows down a device that cannot compute a second per second', () => {
		// 1.2 s of microsteps per simulated second: half speed, with every update drawn.
		expect(
			pick({
				roundTripSeconds: 0.0005,
				microstepSeconds: 0.0001,
				frameSeconds: 0.0005,
				refreshRateHz: 60
			})
		).toEqual({ updateRate: 120, renderScale: 1, timeScale: 0.5, status: 'comfortable' });
	});

	it('gives the same advice whatever speed the probe ran at', () => {
		const device: Device = {
			roundTripSeconds: 0.0005,
			microstepSeconds: 0.0001,
			frameSeconds: 0.0005,
			refreshRateHz: 60
		};
		for (const timeScale of SI_LIQUIDS_TIME_SCALES) {
			for (const trialRenderScale of SI_LIQUIDS_RENDER_SCALES) {
				expect(pick(device, { timeScale, trialRenderScale })).toEqual({
					updateRate: 120,
					renderScale: 1,
					timeScale: 0.5,
					status: 'comfortable'
				});
			}
		}
	});

	it('falls back to the lightest pacing when nothing keeps up', () => {
		const recommendation = recommendSiLiquidsPacing(
			probeOf({
				roundTripSeconds: 0.05,
				microstepSeconds: 0.002,
				frameSeconds: 0.05,
				refreshRateHz: 60
			})
		);
		expect(recommendation?.recommended).toMatchObject({
			updateRate: 30,
			renderScale: 0.5,
			timeScale: 0.25,
			status: 'overloaded'
		});
		expect(recommendation?.recommended.capacity).toBeLessThan(0.05);
	});

	it('uses the update rates that were measured and gives up without any', () => {
		const probe = probeOf(FAST);
		const onlySixty = recommendSiLiquidsPacing({
			...probe,
			trials: probe.trials.filter(({ updateRate }) => updateRate === 60)
		});
		expect(onlySixty?.recommended.updateRate).toBe(60);
		expect(onlySixty?.estimates).toHaveLength(9);

		const empty = probe.trials.map(({ updateRate, load }) => ({
			updateRate,
			load: { ...load, simulatedSeconds: 0, microsteps: 0, batches: 0, capacity: null }
		}));
		expect(recommendSiLiquidsPacing({ ...probe, trials: empty })).toBeNull();
	});
});
