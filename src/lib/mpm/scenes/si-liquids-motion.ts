import { meanSinusoidalAcceleration } from '../kernels/oscillation.js';
import type { MpmVector2 } from '../reference/solver.js';

export const SI_LIQUIDS_STANDARD_GRAVITY_M_PER_S2 = 9.81;
/**
 * First sloshing mode of the 200 mm box at the default 140 mm depth:
 * sqrt(g k tanh(k h)) / 2 pi with k = pi / 0.2 m is about 1.95 Hz, so 2 Hz resonates.
 */
export const SI_LIQUIDS_SHAKE_FREQUENCY_HZ = 2;
export const SI_LIQUIDS_SHAKE_AMPLITUDE_G = 0.5;
export const SI_LIQUIDS_MAX_SHAKE_AMPLITUDE_G = 2;
export const SI_LIQUIDS_MIN_SHAKE_FREQUENCY_HZ = 0.5;
export const SI_LIQUIDS_MAX_SHAKE_FREQUENCY_HZ = 5;
export const SI_LIQUIDS_TUMBLE_PERIOD_SECONDS = 4;
/** An upward jolt of 3 g for 0.05 s gives the liquid about 1.5 m/s. */
export const SI_LIQUIDS_KICK_G = 3;
export const SI_LIQUIDS_KICK_SECONDS = 0.05;

/**
 * Share of `[startSeconds, startSeconds + durationSeconds]` that a kick starting at
 * `kickStartSeconds` covers. Scaling `kickG` by it gives the liquid the same impulse
 * however the batches divide the time.
 */
export function siLiquidsKickShare(
	startSeconds: number,
	durationSeconds: number,
	kickStartSeconds: number,
	kickSeconds = SI_LIQUIDS_KICK_SECONDS
): number {
	if (
		![startSeconds, durationSeconds, kickStartSeconds, kickSeconds].every(Number.isFinite) ||
		durationSeconds < 0 ||
		kickSeconds < 0
	) {
		throw new RangeError('A kick share needs finite times and non-negative durations.');
	}
	if (durationSeconds === 0) return 0;
	const overlap =
		Math.min(startSeconds + durationSeconds, kickStartSeconds + kickSeconds) -
		Math.max(startSeconds, kickStartSeconds);
	return Math.min(1, Math.max(0, overlap / durationSeconds));
}

/** How the box is being moved, in the box frame (y points down the screen). */
export interface SiLiquidsMotion {
	/** Gravity direction and strength in units of g; longer vectors are clamped to 1 g. */
	readonly tilt: MpmVector2;
	/** Horizontal sinusoidal shaking added to gravity. */
	readonly shakeAmplitudeG?: number;
	readonly shakeFrequencyHz?: number;
	/** Seconds per full turn of the gravity direction; 0 or omitted keeps it fixed. */
	readonly tumblePeriodSeconds?: number;
	/** Constant extra acceleration over the whole interval, in units of g. */
	readonly kickG?: MpmVector2;
}

export interface SiLiquidsAcceleration {
	/** Mean acceleration over the interval in m/s². */
	readonly gravity: MpmVector2;
	/** Bound on the steady part, for the CFL velocity envelope. */
	readonly gravityMagnitude: number;
	/** Peak of the sinusoidal part, for the CFL velocity envelope. */
	readonly oscillationAmplitude: number;
}

/** Mean acceleration of the liquid over `[startSeconds, startSeconds + durationSeconds]`. */
export function siLiquidsAcceleration(
	{
		tilt,
		shakeAmplitudeG = 0,
		shakeFrequencyHz = SI_LIQUIDS_SHAKE_FREQUENCY_HZ,
		tumblePeriodSeconds = 0,
		kickG = { x: 0, y: 0 }
	}: SiLiquidsMotion,
	startSeconds: number,
	durationSeconds: number
): SiLiquidsAcceleration {
	if (
		![tilt.x, tilt.y, kickG.x, kickG.y, startSeconds].every(Number.isFinite) ||
		!Number.isFinite(durationSeconds) ||
		durationSeconds < 0 ||
		!Number.isFinite(shakeAmplitudeG) ||
		shakeAmplitudeG < 0 ||
		shakeAmplitudeG > SI_LIQUIDS_MAX_SHAKE_AMPLITUDE_G ||
		!Number.isFinite(shakeFrequencyHz) ||
		shakeFrequencyHz < 0 ||
		!Number.isFinite(tumblePeriodSeconds) ||
		tumblePeriodSeconds < 0
	) {
		throw new RangeError(
			`Liquid motion needs finite inputs, a non-negative duration, and a shake amplitude within ${SI_LIQUIDS_MAX_SHAKE_AMPLITUDE_G} g.`
		);
	}
	const g = SI_LIQUIDS_STANDARD_GRAVITY_M_PER_S2;
	const tiltLength = Math.hypot(tilt.x, tilt.y);
	const tiltScale = tiltLength > 1 ? 1 / tiltLength : 1;
	let tiltX = tilt.x * tiltScale;
	let tiltY = tilt.y * tiltScale;
	if (tumblePeriodSeconds > 0) {
		const angle = (2 * Math.PI * (startSeconds + durationSeconds / 2)) / tumblePeriodSeconds;
		const cosine = Math.cos(angle);
		const sine = Math.sin(angle);
		[tiltX, tiltY] = [tiltX * cosine + tiltY * sine, tiltY * cosine - tiltX * sine];
	}
	const oscillationAmplitude = shakeAmplitudeG * g;
	return {
		gravity: {
			x:
				(tiltX + kickG.x) * g +
				meanSinusoidalAcceleration(
					startSeconds,
					durationSeconds,
					oscillationAmplitude,
					shakeFrequencyHz
				),
			y: (tiltY + kickG.y) * g
		},
		gravityMagnitude: (Math.min(1, tiltLength) + Math.hypot(kickG.x, kickG.y)) * g,
		oscillationAmplitude
	};
}
