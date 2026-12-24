import type { MpmRenderFps } from '../kernels/frame-pacer.js';
import type { MpmLoadMeasurement } from '../load-counter.js';
import { SI_FLUID_FIXED_STEP_SECONDS } from './si-fluid.js';

/**
 * Simulation updates per simulated second. An update is one GPU round trip and at most one
 * rendered frame, so the lower rates fuse two or four 1/120 s macrosteps into a batch.
 * The microsteps a simulated second needs do not depend on it.
 */
export const SI_LIQUIDS_UPDATE_RATES = [120, 60, 30] as const satisfies readonly MpmRenderFps[];
export type SiLiquidsUpdateRate = (typeof SI_LIQUIDS_UPDATE_RATES)[number];
/** Canvas pixels along each axis, relative to the full-resolution canvas. */
export const SI_LIQUIDS_RENDER_SCALES = [1, 0.75, 0.5] as const;
export type SiLiquidsRenderScale = (typeof SI_LIQUIDS_RENDER_SCALES)[number];
/** Simulated seconds per wall second; below 1 the liquid moves in slow motion. */
export const SI_LIQUIDS_TIME_SCALES = [1, 0.5, 0.25] as const;
export type SiLiquidsTimeScale = (typeof SI_LIQUIDS_TIME_SCALES)[number];

export interface SiLiquidsPacing {
	readonly updateRate: SiLiquidsUpdateRate;
	readonly renderScale: SiLiquidsRenderScale;
	readonly timeScale: SiLiquidsTimeScale;
}

export const SI_LIQUIDS_DEFAULT_PACING = {
	updateRate: 120,
	renderScale: 1,
	timeScale: 1
} as const satisfies SiLiquidsPacing;

/** Where a phone or tablet starts instead (plan D3): 30 updates a second, played at half speed. */
export const SI_LIQUIDS_HANDHELD_PACING = {
	updateRate: 30,
	renderScale: 1,
	timeScale: 0.5
} as const satisfies SiLiquidsPacing;

/** The pacing a device starts with when the address asks for none. `matches` answers a media query. */
export function siLiquidsStartPacing(matches: (query: string) => boolean): SiLiquidsPacing {
	// (A screen worked by finger with nothing that hovers: phones and tablets, not a laptop with a touch screen.)
	return matches('(pointer: coarse) and (hover: none)') ? SI_LIQUIDS_HANDHELD_PACING : SI_LIQUIDS_DEFAULT_PACING;
}

/**
 * Courant limit of the multi-liquid lab (plan D6, T9). 0.6 takes about a third fewer microsteps than the 0.4 the SI
 * tank keeps, with the measured quality unchanged (plan §8.2).
 */
export const SI_LIQUIDS_COURANT_LIMIT = 0.6;

export function siLiquidsMacrostepsPerUpdate(updateRate: SiLiquidsUpdateRate): number {
	return Math.round(1 / (updateRate * SI_FLUID_FIXED_STEP_SECONDS));
}

/**
 * Capacity to keep free for stronger motion. In the 2026-11-22 runs shaking and sloshing took
 * 128–140 microsteps per macrostep at the 95th percentile against a median of 98–106.
 */
export const SI_LIQUIDS_COMFORTABLE_HEADROOM = 1.3;
/** With less than this the simulation falls behind even while the liquid is calm. */
export const SI_LIQUIDS_MINIMUM_HEADROOM = 1.05;
/**
 * Least predicted headroom of a pacing worth recommending. Shaking raises the median load by
 * about 8% (106 against 98 microsteps), and on emulated devices the predictions ranged from
 * 6% below to 3% above what the lab then measured (ledger 2026-11-22, 8-4).
 */
export const SI_LIQUIDS_RECOMMENDED_HEADROOM = 1.15;

export type SiLiquidsLoadStatus = 'comfortable' | 'tight' | 'overloaded';

/** `headroom` is the sustainable simulation speed divided by the requested one. */
export function classifySiLiquidsHeadroom(headroom: number): SiLiquidsLoadStatus {
	if (!Number.isFinite(headroom) || headroom < 0) {
		throw new RangeError('Headroom must be finite and non-negative.');
	}
	if (headroom >= SI_LIQUIDS_COMFORTABLE_HEADROOM) return 'comfortable';
	return headroom >= SI_LIQUIDS_MINIMUM_HEADROOM ? 'tight' : 'overloaded';
}

const COMMON_REFRESH_RATES_HZ = [30, 48, 50, 60, 72, 75, 90, 100, 120, 144, 165, 240];
const REFRESH_RATE_TOLERANCE = 0.05;
const MINIMUM_REFRESH_SAMPLES = 8;

/**
 * Display refresh rate from the time between animation frames. Missed frames only lengthen
 * an interval, so a low quantile is the display's own period.
 */
export function estimateRefreshRateHz(frameIntervalsMs: readonly number[]): number | null {
	const intervals = frameIntervalsMs
		.filter((interval) => Number.isFinite(interval) && interval > 0)
		.sort((first, second) => first - second);
	if (intervals.length < MINIMUM_REFRESH_SAMPLES) return null;
	const rate = 1000 / (intervals[Math.floor(intervals.length * 0.2)] ?? Number.NaN);
	if (!Number.isFinite(rate)) return null;
	const nearest = COMMON_REFRESH_RATES_HZ.reduce((best, candidate) =>
		Math.abs(candidate - rate) < Math.abs(best - rate) ? candidate : best
	);
	return Math.abs(nearest - rate) / nearest <= REFRESH_RATE_TOLERANCE
		? nearest
		: Math.round(rate);
}

/** A trial normally runs this long and at least this many batches. */
export const SI_LIQUIDS_PROBE_TRIAL_MS = 1000;
export const SI_LIQUIDS_PROBE_TRIAL_BATCHES = 6;
/** A device too slow for that gets this long, and two batches are enough. */
export const SI_LIQUIDS_PROBE_SLOW_TRIAL_MS = 3000;
export const SI_LIQUIDS_PROBE_SLOW_TRIAL_BATCHES = 2;
/** A trial stops here whatever it has measured. */
export const SI_LIQUIDS_PROBE_TRIAL_LIMIT_MS = 20_000;

export function isSiLiquidsProbeTrialComplete(elapsedMs: number, batches: number): boolean {
	return (
		(elapsedMs >= SI_LIQUIDS_PROBE_TRIAL_MS && batches >= SI_LIQUIDS_PROBE_TRIAL_BATCHES) ||
		(elapsedMs >= SI_LIQUIDS_PROBE_SLOW_TRIAL_MS &&
			batches >= SI_LIQUIDS_PROBE_SLOW_TRIAL_BATCHES) ||
		elapsedMs >= SI_LIQUIDS_PROBE_TRIAL_LIMIT_MS
	);
}

export interface SiLiquidsRateTrial {
	readonly updateRate: SiLiquidsUpdateRate;
	/** Load of the running lab at this update rate, its rendering included. */
	readonly load: MpmLoadMeasurement;
}

export interface SiLiquidsRenderCost {
	readonly renderScale: SiLiquidsRenderScale;
	/** GPU seconds one frame takes at this resolution. */
	readonly secondsPerFrame: number;
}

/** What the lab measures to judge every pacing: one trial per update rate and the frame costs. */
export interface SiLiquidsProbe {
	readonly trials: readonly SiLiquidsRateTrial[];
	/** Render scale the trials ran at. */
	readonly trialRenderScale: SiLiquidsRenderScale;
	readonly renderCosts: readonly SiLiquidsRenderCost[];
	readonly refreshRateHz: number;
}

export interface SiLiquidsPacingEstimate extends SiLiquidsPacing {
	/**
	 * Simulated seconds per second of GPU work with this pacing, as `MpmLoadMeasurement.capacity`
	 * measures it: the simulation speed itself once the device falls behind.
	 */
	readonly capacity: number;
	/** `capacity / timeScale`; at 1 the device exactly keeps up. */
	readonly headroom: number;
	readonly status: SiLiquidsLoadStatus;
	/** Frames that reach the screen each second while the pacing keeps up. */
	readonly framesPerSecond: number;
}

/** Frame timing is noisy; never attribute more than this share of a trial to rendering. */
const MAXIMUM_RENDER_SHARE = 0.9;

/**
 * `simulationSeconds` of batch work and one `frameSeconds` per rendered frame make up a
 * simulated second. Every update is rendered unless the display refreshes less often.
 */
function sustainedCapacity(
	simulationSeconds: number,
	frameSeconds: number,
	refreshRateHz: number,
	updateRate: number,
	timeScale: number
): number {
	const keepingUp =
		1 / (simulationSeconds + Math.min(refreshRateHz / timeScale, updateRate) * frameSeconds);
	if (keepingUp >= timeScale) return keepingUp;
	// Falling behind stretches a simulated second over more display refreshes.
	const displayLimited = (1 - refreshRateHz * frameSeconds) / simulationSeconds;
	return displayLimited > 0 && refreshRateHz / displayLimited < updateRate
		? displayLimited
		: 1 / (simulationSeconds + updateRate * frameSeconds);
}

/**
 * Predict the load of every pacing from the probe.
 *
 * Each trial gives the batch work of a simulated second at its update rate once its frames
 * are taken out. The liquid may have been calmer in one trial than in another, so that work
 * is scaled to the microsteps the probe needed per simulated second on average. The frames of
 * the pacing in question are then added back.
 */
export function estimateSiLiquidsPacings(probe: SiLiquidsProbe): SiLiquidsPacingEstimate[] {
	if (!Number.isFinite(probe.refreshRateHz) || probe.refreshRateHz <= 0) {
		throw new RangeError('The probe needs a positive display refresh rate.');
	}
	const frameSeconds = new Map<SiLiquidsRenderScale, number>();
	for (const { renderScale, secondsPerFrame } of probe.renderCosts) {
		if (!Number.isFinite(secondsPerFrame) || secondsPerFrame < 0) {
			throw new RangeError('Frame costs must be finite and non-negative.');
		}
		frameSeconds.set(renderScale, secondsPerFrame);
	}
	const trialFrameSeconds = frameSeconds.get(probe.trialRenderScale);
	if (trialFrameSeconds === undefined) {
		throw new RangeError('The probe has no frame cost for the scale its trials ran at.');
	}

	const usable = probe.trials.filter(
		({ load }) => load.simulatedSeconds > 0 && load.busySeconds > 0 && load.microsteps > 0
	);
	const sum = (pick: (load: MpmLoadMeasurement) => number): number =>
		usable.reduce((total, { load }) => total + pick(load), 0);
	const referenceMicrostepsPerSecond =
		sum((load) => load.microsteps) / sum((load) => load.simulatedSeconds);
	const simulationSecondsByRate = new Map<SiLiquidsUpdateRate, number>();
	for (const { updateRate, load } of usable) {
		const busy = load.busySeconds / load.simulatedSeconds;
		const frames = (load.renders / load.simulatedSeconds) * trialFrameSeconds;
		const simulation =
			(Math.max(busy - frames, busy * (1 - MAXIMUM_RENDER_SHARE)) *
				referenceMicrostepsPerSecond) /
			(load.microsteps / load.simulatedSeconds);
		// Repeated trials of one rate keep the heavier result.
		simulationSecondsByRate.set(
			updateRate,
			Math.max(simulation, simulationSecondsByRate.get(updateRate) ?? 0)
		);
	}

	const estimates: SiLiquidsPacingEstimate[] = [];
	for (const updateRate of SI_LIQUIDS_UPDATE_RATES) {
		const simulation = simulationSecondsByRate.get(updateRate);
		if (simulation === undefined) continue;
		for (const renderScale of SI_LIQUIDS_RENDER_SCALES) {
			const frame = frameSeconds.get(renderScale);
			if (frame === undefined) continue;
			for (const timeScale of SI_LIQUIDS_TIME_SCALES) {
				const capacity = sustainedCapacity(
					simulation,
					frame,
					probe.refreshRateHz,
					updateRate,
					timeScale
				);
				const headroom = capacity / timeScale;
				estimates.push({
					updateRate,
					renderScale,
					timeScale,
					capacity,
					headroom,
					status: classifySiLiquidsHeadroom(headroom),
					framesPerSecond: Math.min(probe.refreshRateHz, updateRate * timeScale)
				});
			}
		}
	}
	return estimates;
}

/** Up to here a higher frame rate matters more than anything but keeping real time. */
const SMOOTH_FRAMES_PER_SECOND = 60;

function smoothness({ framesPerSecond }: SiLiquidsPacingEstimate): number {
	return Math.min(framesPerSecond, SMOOTH_FRAMES_PER_SECOND);
}

/** Negative when `first` is the better of two equally smooth pacings. */
function compareQuality(first: SiLiquidsPacingEstimate, second: SiLiquidsPacingEstimate): number {
	return (
		Number(second.status === 'comfortable') - Number(first.status === 'comfortable') ||
		second.renderScale - first.renderScale ||
		second.framesPerSecond - first.framesPerSecond ||
		// The same picture with fewer round trips.
		first.updateRate - second.updateRate ||
		second.capacity - first.capacity
	);
}

export interface SiLiquidsPacingRecommendation {
	readonly recommended: SiLiquidsPacingEstimate;
	/** Every pacing the probe can judge. */
	readonly estimates: readonly SiLiquidsPacingEstimate[];
}

/**
 * The best-looking pacing the device sustains with `SI_LIQUIDS_RECOMMENDED_HEADROOM`. In
 * order: real time before slow motion; the smoothest motion it reaches at all, up to 60 frames
 * per second; comfortable headroom before a tight fit; resolution; smoothness beyond 60.
 * Resolution is given up for headroom, frame rate is not: a tight fit only lags while the
 * liquid is thrown about. When nothing keeps up, the pacing with the most capacity at the
 * slowest time scale. Null when no trial completed a batch.
 */
export function recommendSiLiquidsPacing(
	probe: SiLiquidsProbe
): SiLiquidsPacingRecommendation | null {
	const estimates = estimateSiLiquidsPacings(probe);
	if (estimates.length === 0) return null;
	for (const timeScale of SI_LIQUIDS_TIME_SCALES) {
		const sustained = estimates.filter(
			(estimate) =>
				estimate.timeScale === timeScale &&
				estimate.headroom >= SI_LIQUIDS_RECOMMENDED_HEADROOM
		);
		const smoothest = Math.max(...sustained.map(smoothness));
		const [recommended] = sustained
			.filter((estimate) => smoothness(estimate) === smoothest)
			.sort(compareQuality);
		if (recommended) return { recommended, estimates };
	}
	const slowest = Math.min(...SI_LIQUIDS_TIME_SCALES);
	const [recommended] = estimates
		.filter((estimate) => estimate.timeScale === slowest)
		.sort(
			(first, second) => second.capacity - first.capacity || compareQuality(first, second)
		);
	return recommended ? { recommended, estimates } : null;
}
