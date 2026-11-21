import { calculateMpmCflStepBatch } from '../kernels/step-scheduler.js';
import { deriveMpmMlsGpuCflBounds } from '../kernels/cfl-bounds.js';
import {
	createExperimentalMpmMlsAtomicGpuSolver,
	type MpmMlsGpuAtomicSolverOptions,
	type MpmMlsGpuCflRejectedAttempt,
	type MpmMlsGpuRenderMode,
	type MpmMlsGpuSolver
} from '../kernels/solver.js';
import {
	hashSiLiquidsState,
	summarizeSiLiquids,
	type SiLiquidsGeometry,
	type SiLiquidsSummary
} from '../scenes/si-liquids-diagnostics.js';
import {
	SI_FLUID_COURANT_LIMIT,
	SI_FLUID_FIXED_STEP_SECONDS,
	SI_FLUID_MAX_MICROSTEPS_PER_BATCH
} from '../scenes/si-fluid.js';
import { createSiLiquidsScene, type SiLiquidsSceneOptions } from '../scenes/si-liquids.js';
import { siLiquidsAcceleration, type SiLiquidsMotion } from '../scenes/si-liquids-motion.js';
import { installGpuPassTimer } from './gpu-pass-timer.js';

/** The label the solver gives the compute pass that runs one batch of microsteps. */
const SIMULATION_PASS_LABEL = 'MLS-MPM simulation batch';
/** Macrosteps left out of the timing samples while pipelines and caches warm up. */
const TIMING_WARMUP_MACROSTEPS = 12;
/** GPU timestamps are read back for about this many macrosteps, spread over the run. */
const GPU_TIMING_SAMPLES = 120;

function distribution(values: readonly number[]) {
	if (values.length === 0) return null;
	const sorted = [...values].sort((first, second) => first - second);
	const quantile = (fraction: number) => sorted[Math.ceil(fraction * sorted.length) - 1];
	return {
		median: quantile(0.5),
		p95: quantile(0.95),
		min: sorted[0],
		max: sorted[sorted.length - 1],
		samples: sorted.length
	};
}

/** Scripted box motions for repeatable measurements. */
export type SiLiquidsGravitySchedule =
	| { readonly kind: 'down' }
	/** 0.75 s each of down, right, left, down, like the SI water experiments. */
	| { readonly kind: 'rotating'; readonly settleAfterSeconds?: number }
	/** Horizontal sinusoidal shaking on top of gravity, then rest. */
	| {
			readonly kind: 'shake';
			readonly amplitudeG: number;
			readonly frequencyHz: number;
			readonly settleAfterSeconds?: number;
	  }
	/** Gravity turns steadily, as if the box rolled. */
	| {
			readonly kind: 'tumble';
			readonly periodSeconds: number;
			readonly settleAfterSeconds?: number;
	  };

/** The box motion a schedule asks for at `startSeconds`. */
export function siLiquidsScheduleMotion(
	schedule: SiLiquidsGravitySchedule,
	startSeconds: number
): SiLiquidsMotion {
	const down = { tilt: { x: 0, y: 1 } };
	if (
		schedule.kind === 'down' ||
		(schedule.settleAfterSeconds !== undefined && startSeconds >= schedule.settleAfterSeconds)
	) {
		return down;
	}
	if (schedule.kind === 'rotating') {
		const phase = Math.floor(startSeconds / 0.75) % 4;
		if (phase === 1) return { tilt: { x: 1, y: 0 } };
		if (phase === 2) return { tilt: { x: -1, y: 0 } };
		return down;
	}
	if (schedule.kind === 'shake') {
		return {
			...down,
			shakeAmplitudeG: schedule.amplitudeG,
			shakeFrequencyHz: schedule.frequencyHz
		};
	}
	return { ...down, tumblePeriodSeconds: schedule.periodSeconds };
}

export interface SiLiquidsExperimentOptions {
	readonly scene?: SiLiquidsSceneOptions;
	/** Atomic-solver options merged over the ones the scene asks for. */
	readonly solver?: MpmMlsGpuAtomicSolverOptions;
	readonly schedule?: SiLiquidsGravitySchedule;
	readonly courantLimit?: number;
	readonly simulationSeconds?: number;
	/** Simulation times at which to summarize (and optionally draw) the state. */
	readonly snapshotSeconds?: readonly number[];
	readonly captureImages?: boolean;
	/**
	 * Reads back the frame just rendered as a data URL; defaults to `canvas.toDataURL`.
	 * Headless software adapters cannot read the canvas, so their harness copies the frame.
	 */
	readonly captureFrame?: (canvas: HTMLCanvasElement) => string | Promise<string>;
	/** Called after each snapshot, for progress reports during long runs. */
	readonly onSnapshot?: (simulationSeconds: number, summary: SiLiquidsSummary) => void;
	readonly renderMode?: MpmMlsGpuRenderMode;
	readonly canvasSize?: number;
	readonly maxMicrostepsPerBatch?: number;
	/**
	 * Also time the simulation compute passes with timestamp queries (`timing.gpuBatchMs`).
	 * Only a hardware adapter's timings say anything about performance.
	 */
	readonly gpuTiming?: boolean;
}

/**
 * Run in a dedicated localhost browser tab. Unlike the SI timing experiment this accepts a
 * software adapter, because particle state and microstep counts do not depend on the GPU.
 * Its `timing` does: read it only together with `environment.adapter`, and never record a
 * fallback adapter's times as performance.
 */
export async function runSiLiquidsExperiment({
	scene: sceneOptions = {},
	solver: solverOverrides = {},
	schedule = { kind: 'down' },
	courantLimit = SI_FLUID_COURANT_LIMIT,
	simulationSeconds = 2,
	snapshotSeconds,
	captureImages = false,
	captureFrame = (target) => target.toDataURL('image/png'),
	onSnapshot,
	renderMode = 'fluid',
	canvasSize = 512,
	maxMicrostepsPerBatch = SI_FLUID_MAX_MICROSTEPS_PER_BATCH,
	gpuTiming = false
}: SiLiquidsExperimentOptions = {}) {
	if (
		!Number.isFinite(simulationSeconds) ||
		simulationSeconds <= 0 ||
		simulationSeconds > 120 ||
		!Number.isFinite(courantLimit) ||
		courantLimit <= 0 ||
		courantLimit > 1 ||
		!Number.isSafeInteger(canvasSize) ||
		canvasSize < 16 ||
		!Number.isSafeInteger(maxMicrostepsPerBatch) ||
		maxMicrostepsPerBatch < 1 ||
		typeof gpuTiming !== 'boolean'
	) {
		throw new RangeError('Invalid SI liquids experiment options.');
	}
	const scene = createSiLiquidsScene(sceneOptions);
	const solverOptions = { ...scene.solverOptions, ...solverOverrides };
	const geometry: SiLiquidsGeometry = {
		domainWidthM: scene.config.grid.cellsX * scene.config.grid.cellSize,
		domainHeightM: scene.config.grid.cellsY * scene.config.grid.cellSize,
		particleSpacingM: scene.particleSpacingM
	};
	const bounds = deriveMpmMlsGpuCflBounds(scene.particles, scene.config);
	if (!bounds) throw new Error('Missing derived SI liquid CFL bounds.');
	const canvas = document.createElement('canvas');
	canvas.width = canvasSize;
	canvas.height = canvasSize;
	document.body.replaceChildren(canvas);
	const adapter = await navigator.gpu?.requestAdapter();
	if (gpuTiming && !adapter?.features.has('timestamp-query')) {
		throw new Error('GPU timing requires a WebGPU adapter with timestamp-query.');
	}
	// Installed before the solver asks for its device, which is the one it times.
	const gpuTimer = gpuTiming ? installGpuPassTimer(SIMULATION_PASS_LABEL) : null;
	let solver: MpmMlsGpuSolver | undefined;
	try {
		solver = await createExperimentalMpmMlsAtomicGpuSolver(
			canvas,
			scene.particles,
			scene.config,
			{ ...bounds, courantLimit },
			solverOptions
		);
		const activeSolver = solver;
		const pendingSnapshots = [...(snapshotSeconds ?? [simulationSeconds])].sort(
			(first, second) => first - second
		);
		const snapshots: Array<{
			readonly simulationTime: number;
			readonly summary: SiLiquidsSummary;
			readonly image?: string;
			readonly microstepsMedian: number;
			readonly microstepsMaximum: number;
			readonly waveSpeedBound: number;
		}> = [];
		const rejectedByFlags: Record<string, number> = {};
		const rejectedSamples: Array<{ simulationTime: number } & MpmMlsGpuCflRejectedAttempt> = [];
		const microstepsPerMacrostep: number[] = [];
		let windowMicrosteps: number[] = [];
		let simulationTime = 0;
		let requestedSeconds = 0;
		let latestVelocityBound = 0;
		let partialBatches = 0;
		let retryCount = 0;
		const batchSamples: number[] = [];
		const readbackSamples: number[] = [];
		const gpuSamples: number[] = [];
		let gpuTimedSeconds = 0;
		let gpuTimedMicrosteps = 0;
		const startedAt = performance.now();
		const capture = async () => {
			const particles = await activeSolver.readParticles();
			let image: string | undefined;
			if (captureImages) {
				// The canvas texture is only valid within the task that rendered it.
				activeSolver.render(renderMode);
				image = await captureFrame(canvas);
			}
			const sortedWindow = [...windowMicrosteps].sort((first, second) => first - second);
			const summary = summarizeSiLiquids(
				particles,
				scene.liquidIndices,
				scene.liquids.length,
				geometry
			);
			onSnapshot?.(simulationTime, summary);
			snapshots.push({
				simulationTime,
				summary,
				...(image === undefined ? {} : { image }),
				microstepsMedian: sortedWindow[Math.floor(sortedWindow.length / 2)] ?? 0,
				microstepsMaximum: sortedWindow[sortedWindow.length - 1] ?? 0,
				waveSpeedBound: activeSolver.cflBounds?.waveSpeedBound ?? Number.NaN
			});
			windowMicrosteps = [];
			return particles;
		};
		const macrosteps = Math.ceil(simulationSeconds / SI_FLUID_FIXED_STEP_SECONDS - 1e-9);
		const gpuTimingEvery = Math.max(
			1,
			Math.floor((macrosteps - TIMING_WARMUP_MACROSTEPS) / GPU_TIMING_SAMPLES)
		);
		for (let index = 0; index < macrosteps; index += 1) {
			let pendingSeconds = SI_FLUID_FIXED_STEP_SECONDS;
			let attempted = 0;
			let readbackMilliseconds = 0;
			requestedSeconds += pendingSeconds;
			const timed = index >= TIMING_WARMUP_MACROSTEPS;
			const gpuTimed =
				gpuTimer !== null &&
				timed &&
				(index - TIMING_WARMUP_MACROSTEPS) % gpuTimingEvery === 0;
			const macrostepStartSeconds = simulationTime;
			if (gpuTimed) gpuTimer.start();
			const macrostepStartedAt = performance.now();
			while (pendingSeconds > 1e-12) {
				const cfl = activeSolver.cflBounds;
				if (!cfl) throw new Error('Missing derived SI liquid CFL bounds.');
				const { gravity, gravityMagnitude, oscillationAmplitude } = siLiquidsAcceleration(
					siLiquidsScheduleMotion(schedule, simulationTime),
					simulationTime,
					pendingSeconds
				);
				const { batch, velocityBound } = calculateMpmCflStepBatch({
					accumulatorSeconds: pendingSeconds,
					elapsedSeconds: 0,
					simulationSpeed: 1,
					fixedStepSeconds: pendingSeconds,
					cellSize: scene.config.grid.cellSize,
					waveSpeedBound: cfl.waveSpeedBound,
					currentVelocityBound: Math.max(cfl.velocityBound, latestVelocityBound),
					courantLimit,
					maxMicrosteps: maxMicrostepsPerBatch,
					allowPartialBatch: true,
					gravityMagnitude,
					oscillationAmplitude,
					dragRadius: 0,
					dragStiffness: 0,
					dragDamping: 0
				});
				if (batch.macroStepCount !== 1) {
					throw new Error('One SI liquids batch must fit this experiment.');
				}
				const measurement = await activeSolver.stepCflBatchAdaptive(
					1,
					batch.macroDt,
					batch.microstepPlan,
					velocityBound,
					maxMicrostepsPerBatch,
					gravity
				);
				if (!(measurement.simulatedDuration > 0)) {
					throw new Error(
						`SI liquids CFL recovery made no progress; ${pendingSeconds} seconds remain.`
					);
				}
				for (const attempt of measurement.rejectedAttempts) {
					const key = `0x${attempt.flags.toString(16)}`;
					rejectedByFlags[key] = (rejectedByFlags[key] ?? 0) + 1;
					if (rejectedSamples.length < 8) rejectedSamples.push({ simulationTime, ...attempt });
				}
				pendingSeconds = measurement.remainingDuration;
				if (pendingSeconds > 0) partialBatches += 1;
				simulationTime += measurement.simulatedDuration;
				attempted += measurement.attemptedMicroStepCount;
				retryCount += measurement.retryCount;
				readbackMilliseconds += measurement.readbackMilliseconds;
				latestVelocityBound = measurement.recommendedVelocityBound;
			}
			if (timed) {
				batchSamples.push(performance.now() - macrostepStartedAt);
				readbackSamples.push(readbackMilliseconds);
			}
			if (gpuTimed) {
				// Null means more passes ran than the query set holds; that macrostep is skipped.
				const gpuMilliseconds = await gpuTimer.stop();
				if (gpuMilliseconds !== null) {
					gpuSamples.push(gpuMilliseconds);
					gpuTimedSeconds += simulationTime - macrostepStartSeconds;
					gpuTimedMicrosteps += attempted;
				}
			}
			microstepsPerMacrostep.push(attempted);
			windowMicrosteps.push(attempted);
			while (pendingSnapshots.length > 0 && simulationTime >= pendingSnapshots[0] - 1e-9) {
				pendingSnapshots.shift();
				await capture();
			}
		}
		await activeSolver.checkNumericalStatus();
		const finalParticles =
			snapshots.length > 0 && Math.abs(snapshots[snapshots.length - 1].simulationTime - simulationTime) < 1e-9
				? await activeSolver.readParticles()
				: await capture();
		const sortedMicrosteps = [...microstepsPerMacrostep].sort((first, second) => first - second);
		const microstepAt = (fraction: number) =>
			sortedMicrosteps[Math.min(sortedMicrosteps.length - 1, Math.max(0, Math.ceil(fraction * sortedMicrosteps.length) - 1))];
		return {
			environment: {
				userAgent: navigator.userAgent,
				adapter: adapter
					? {
							vendor: adapter.info.vendor,
							architecture: adapter.info.architecture,
							isFallbackAdapter: adapter.info.isFallbackAdapter
						}
					: null
			},
			conditions: {
				scene: sceneOptions,
				solver: solverOptions,
				schedule,
				courantLimit,
				simulationSeconds,
				particles: scene.particles.length,
				liquids: scene.liquids.map(({ definition, phaseField, particleCount, referenceAreaM2 }) => ({
					id: definition.id,
					phaseField,
					referenceDensityKgPerM3: definition.referenceDensityKgPerM3,
					dynamicViscosityPaS: definition.dynamicViscosityPaS,
					particleCount,
					referenceAreaM2
				})),
				fillHeightM: scene.fillHeightM,
				grid: scene.config.grid,
				wallFriction: scene.config.wallFriction
			},
			accounting: {
				macrosteps,
				requestedSimulationSeconds: requestedSeconds,
				completedSimulationSeconds: simulationTime,
				partialBatches,
				retryCount,
				rejectedAttemptsByFlags: rejectedByFlags,
				rejectedAttemptSamples: rejectedSamples
			},
			microstepsPerMacrostep: {
				median: microstepAt(0.5),
				p95: microstepAt(0.95),
				maximum: sortedMicrosteps[sortedMicrosteps.length - 1],
				total: sortedMicrosteps.reduce((sum, value) => sum + value, 0)
			},
			wallSeconds: (performance.now() - startedAt) / 1000,
			timing: {
				warmupMacrosteps: TIMING_WARMUP_MACROSTEPS,
				/** Wall time from planning a macrostep to the readback that completes it. */
				batchAndReadbackMs: distribution(batchSamples),
				readbackWaitMs: distribution(readbackSamples),
				/** GPU time of the simulation passes of one macrostep; null without `gpuTiming`. */
				gpuBatchMs: distribution(gpuSamples),
				gpuMillisecondsPerSimulationSecond:
					gpuTimedSeconds > 0
						? gpuSamples.reduce((sum, value) => sum + value, 0) / gpuTimedSeconds
						: null,
				gpuMicrosecondsPerMicrostep:
					gpuTimedMicrosteps > 0
						? (1000 * gpuSamples.reduce((sum, value) => sum + value, 0)) / gpuTimedMicrosteps
						: null
			},
			stateHash: hashSiLiquidsState(finalParticles),
			snapshots
		};
	} finally {
		try {
			solver?.dispose();
		} finally {
			gpuTimer?.dispose();
			canvas.remove();
		}
	}
}
