import { calculateMpmCflStepBatch } from '../kernels/step-scheduler.js';
import { deriveMpmMlsGpuCflBounds } from '../kernels/cfl-bounds.js';
import {
	createExperimentalMpmMlsAtomicGpuSolver,
	createMpmMlsGpuSolver,
	type MpmMlsGpuCflRejectedAttempt,
	type MpmMlsGpuRenderMode,
	type MpmMlsGpuSolver
} from '../kernels/solver.js';
import type { MpmParticle } from '../reference/solver.js';
import {
	createSiFluidScene,
	SI_FLUID_COURANT_LIMIT,
	SI_FLUID_FIXED_STEP_SECONDS,
	SI_FLUID_MAX_MICROSTEPS_PER_BATCH
} from '../scenes/si-fluid.js';

const BUFFER_USAGE = { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, QUERY_RESOLVE: 0x0200 };
const SIMULATION_PASS_LABEL = 'MLS-MPM simulation batch';
const SURFACE_COMPUTE_PASS_LABEL = 'MLS-MPM final-particle occupancy gather';

export function summarizeSiWater(particles: readonly MpmParticle[], referenceArea: number) {
	if (particles.length === 0 || !Number.isFinite(referenceArea) || referenceArea <= 0) {
		throw new RangeError('Water diagnostics require particles and a positive reference area.');
	}
	const determinants: number[] = [];
	let area = 0;
	let maximumSpeed = 0;
	for (const particle of particles) {
		const { F, velocity, position, C } = particle;
		const determinant = F.m00 * F.m11 - F.m01 * F.m10;
		const values = [
			...Object.values(F), ...Object.values(C), position.x, position.y,
			velocity.x, velocity.y, particle.volume
		];
		if (
			values.some((value) => typeof value !== 'number' || !Number.isFinite(value)) ||
			!Number.isFinite(determinant) ||
			determinant <= 0 ||
			particle.volume === undefined ||
			particle.volume <= 0
		) {
			throw new Error('Non-finite or non-positive water state in SI diagnostics.');
		}
		determinants.push(determinant);
		area += particle.volume * determinant;
		maximumSpeed = Math.max(maximumSpeed, Math.hypot(velocity.x, velocity.y));
	}
	return {
		areaRatio: area / referenceArea,
		areaDriftPercent: 100 * (area / referenceArea - 1),
		determinantMin: Math.min(...determinants),
		determinantMax: Math.max(...determinants),
		densityErrorPercentP95: distribution(
			determinants.map((value) => 100 * Math.abs(1 / value - 1))
		).p95,
		maximumSpeed
	};
}

function distribution(values: readonly number[]) {
	if (values.length === 0 || values.some((value) => !Number.isFinite(value))) {
		throw new Error('A timing distribution requires finite samples.');
	}
	const sorted = [...values].sort((a, b) => a - b);
	const quantile = (fraction: number) =>
		sorted[Math.ceil(fraction * sorted.length) - 1];
	return {
		median: quantile(0.5),
		p95: quantile(0.95),
		min: sorted[0],
		max: sorted[sorted.length - 1],
		samples: sorted.length
	};
}

export interface SiHydrostaticColumnParameters {
	readonly domainWidthM: number;
	readonly domainHeightM: number;
	readonly binHeightM: number;
	readonly referenceDensityKgPerM3: number;
	readonly pressureCoefficientPa: number;
	readonly exponent: number;
	readonly gravityMPerS2: number;
}

/**
 * Compare particle Tait pressures in a settled column (gravity +y) with the
 * incompressible hydrostatic reference p = rho0 g depth. Depth is measured
 * from the flat surface implied by the current liquid area sum(V0 J).
 */
export function summarizeSiHydrostaticColumn(
	particles: readonly MpmParticle[],
	{
		domainWidthM,
		domainHeightM,
		binHeightM,
		referenceDensityKgPerM3,
		pressureCoefficientPa,
		exponent,
		gravityMPerS2
	}: SiHydrostaticColumnParameters
) {
	const parameters = [
		domainWidthM, domainHeightM, binHeightM, referenceDensityKgPerM3,
		pressureCoefficientPa, exponent, gravityMPerS2
	];
	if (particles.length === 0 || parameters.some((value) => !Number.isFinite(value) || value <= 0)) {
		throw new RangeError('Hydrostatic diagnostics require particles and positive parameters.');
	}
	let area = 0;
	for (const particle of particles) {
		const determinant = particle.F.m00 * particle.F.m11 - particle.F.m01 * particle.F.m10;
		if (particle.volume === undefined || !(determinant > 0) || !Number.isFinite(particle.position.y)) {
			throw new Error('Hydrostatic diagnostics require positive particle areas.');
		}
		area += particle.volume * determinant;
	}
	const surfaceY = domainHeightM - area / domainWidthM;
	const bins = new Map<number, { depth: number; pressure: number; count: number }>();
	let sumDepth = 0;
	let sumPressure = 0;
	let sumDepthSquared = 0;
	let sumDepthPressure = 0;
	let maximumSpeed = 0;
	for (const particle of particles) {
		const determinant = particle.F.m00 * particle.F.m11 - particle.F.m01 * particle.F.m10;
		const pressure = pressureCoefficientPa * (Math.pow(1 / determinant, exponent) - 1);
		const depth = particle.position.y - surfaceY;
		const bin = Math.max(0, Math.floor(depth / binHeightM));
		const entry = bins.get(bin) ?? { depth: 0, pressure: 0, count: 0 };
		entry.depth += depth;
		entry.pressure += pressure;
		entry.count += 1;
		bins.set(bin, entry);
		sumDepth += depth;
		sumPressure += pressure;
		sumDepthSquared += depth * depth;
		sumDepthPressure += depth * pressure;
		maximumSpeed = Math.max(maximumSpeed, Math.hypot(particle.velocity.x, particle.velocity.y));
	}
	const count = particles.length;
	const denominator = count * sumDepthSquared - sumDepth * sumDepth;
	const slope = denominator > 0
		? (count * sumDepthPressure - sumDepth * sumPressure) / denominator
		: Number.NaN;
	const intercept = (sumPressure - slope * sumDepth) / count;
	const referenceSlope = referenceDensityKgPerM3 * gravityMPerS2;
	const columnHeight = domainHeightM - surfaceY;
	const profile = [...bins.entries()]
		.sort(([first], [second]) => first - second)
		.map(([, entry]) => {
			const depth = entry.depth / entry.count;
			const pressure = entry.pressure / entry.count;
			return {
				depthM: depth,
				pressurePa: pressure,
				referencePa: referenceSlope * depth,
				particles: entry.count
			};
		});
	const bottomPressure = referenceSlope * columnHeight;
	const errors = profile.map(({ pressurePa, referencePa }) => Math.abs(pressurePa - referencePa));
	return {
		surfaceY,
		columnHeightM: columnHeight,
		slopePaPerM: slope,
		referenceSlopePaPerM: referenceSlope,
		slopeErrorPercent: 100 * (slope / referenceSlope - 1),
		interceptPa: intercept,
		maximumBinErrorPa: Math.max(...errors),
		maximumBinErrorPercentOfBottom: 100 * Math.max(...errors) / bottomPressure,
		maximumSpeed,
		profile
	};
}

/** Particle-wise state difference for slot-ordered states from one initial scene. */
export function summarizeSiParticleDifference(
	reference: readonly MpmParticle[],
	candidate: readonly MpmParticle[]
) {
	if (reference.length === 0 || reference.length !== candidate.length) {
		throw new RangeError('Particle differences require equally sized non-empty states.');
	}
	let squaredPosition = 0;
	let maximumPosition = 0;
	let squaredVelocity = 0;
	let referenceCentroidX = 0;
	let referenceCentroidY = 0;
	let candidateCentroidX = 0;
	let candidateCentroidY = 0;
	for (let index = 0; index < reference.length; index += 1) {
		const first = reference[index];
		const second = candidate[index];
		const position = Math.hypot(
			second.position.x - first.position.x,
			second.position.y - first.position.y
		);
		const velocity = Math.hypot(
			second.velocity.x - first.velocity.x,
			second.velocity.y - first.velocity.y
		);
		if (!Number.isFinite(position) || !Number.isFinite(velocity)) {
			throw new Error('Particle differences require finite states.');
		}
		squaredPosition += position * position;
		maximumPosition = Math.max(maximumPosition, position);
		squaredVelocity += velocity * velocity;
		referenceCentroidX += first.position.x;
		referenceCentroidY += first.position.y;
		candidateCentroidX += second.position.x;
		candidateCentroidY += second.position.y;
	}
	const count = reference.length;
	return {
		rmsPositionM: Math.sqrt(squaredPosition / count),
		maximumPositionM: maximumPosition,
		rmsVelocityMPerS: Math.sqrt(squaredVelocity / count),
		centroidDifferenceM: Math.hypot(
			(candidateCentroidX - referenceCentroidX) / count,
			(candidateCentroidY - referenceCentroidY) / count
		)
	};
}

export interface SiPerformanceOptions {
	readonly courantLimit?: number;
	readonly simulationSeconds?: number;
	readonly render?: boolean;
	readonly renderMode?: MpmMlsGpuRenderMode;
	readonly transfer?: 'gather' | 'atomic';
	readonly particleRefinement?: 1 | 2 | 4;
	readonly gridRefinement?: 1 | 2;
	readonly maxMicrostepsPerBatch?: number;
	/** `slosh-then-settle` rotates gravity until 2.25 s, then keeps it pointing down. */
	readonly gravitySchedule?: 'rotating' | 'down' | 'slosh-then-settle';
	readonly wallBoundaryCells?: number;
	/** `stages` splits each dispatch into its own timed pass for attribution only. */
	readonly profile?: 'batch' | 'stages';
	/** Atomic transfer only: fuse microsteps into G2P+scatter and decode+update passes. */
	readonly fusedMicrosteps?: boolean;
	/** Atomic transfer only, experimental: see `MpmMlsGpuAtomicSolverOptions`. */
	readonly liquidFillRelaxationSeconds?: number;
	readonly liquidSeparationDistance?: number;
	readonly liquidSeparationStrength?: number;
	readonly liquidJSmoothingSeconds?: number;
	/** Artificial effective sound speed of the SI water (default 20 m/s). */
	readonly effectiveSoundSpeedMPerS?: number;
	readonly keepCanvas?: boolean;
}

/**
 * Run in a dedicated localhost browser tab, never in a running simulation.
 * GPU timestamps cover the normal batch; split-pass attribution is not used.
 * keepCanvas retains the GPU context for immediate screenshot inspection; reload that tab afterward.
 */
export async function runSiPerformanceExperiment({
	courantLimit = SI_FLUID_COURANT_LIMIT,
	simulationSeconds = 3,
	render = false,
	renderMode = 'surface',
	transfer = 'gather',
	particleRefinement = 1,
	gridRefinement = 1,
	maxMicrostepsPerBatch = SI_FLUID_MAX_MICROSTEPS_PER_BATCH,
	gravitySchedule = 'rotating',
	wallBoundaryCells,
	profile = 'batch',
	fusedMicrosteps = true,
	liquidFillRelaxationSeconds = 0,
	liquidSeparationDistance = 0,
	liquidSeparationStrength = 0.5,
	liquidJSmoothingSeconds = 0,
	effectiveSoundSpeedMPerS,
	keepCanvas = false
}: SiPerformanceOptions = {}, createSolver?: typeof createMpmMlsGpuSolver) {
	if (
		!Number.isFinite(courantLimit) || courantLimit <= 0 || courantLimit > 1 ||
		!Number.isFinite(simulationSeconds) || simulationSeconds < 0.1 ||
		simulationSeconds > 60 || typeof render !== 'boolean' ||
		typeof keepCanvas !== 'boolean' ||
		(renderMode !== 'surface' && renderMode !== 'particles' && renderMode !== 'fluid') ||
		(transfer !== 'gather' && transfer !== 'atomic') ||
		(gravitySchedule !== 'rotating' && gravitySchedule !== 'down' &&
			gravitySchedule !== 'slosh-then-settle') ||
		(profile !== 'batch' && profile !== 'stages') ||
		typeof fusedMicrosteps !== 'boolean' ||
		(wallBoundaryCells !== undefined &&
			(!Number.isFinite(wallBoundaryCells) || wallBoundaryCells < 1)) ||
		![1, 2, 4].includes(particleRefinement) ||
		![1, 2].includes(gridRefinement) ||
		!Number.isSafeInteger(maxMicrostepsPerBatch) ||
		maxMicrostepsPerBatch < 1
	) {
		throw new RangeError('Invalid SI performance experiment options.');
	}
	if (!navigator.gpu) throw new Error('WebGPU is required.');
	const adapter = await navigator.gpu.requestAdapter();
	if (!adapter || adapter.info.isFallbackAdapter || !adapter.features.has('timestamp-query')) {
		throw new Error('A hardware WebGPU adapter with timestamp-query is required.');
	}
	const canvas = document.createElement('canvas');
	canvas.width = 724;
	canvas.height = 724;
	document.body.replaceChildren(canvas);
	const requestDevice = GPUAdapter.prototype.requestDevice;
	let instrumentedDevice: GPUDevice | undefined;
	let restoreDevice: (() => void) | undefined;
	let querySet: GPUQuerySet | undefined;
	let resolved: GPUBuffer | undefined;
	let staging: GPUBuffer | undefined;
	let capture: {
		queryCount: number;
		dispatches: number;
		labels: string[];
		overflow: boolean;
	} | null = null;
	let solver: MpmMlsGpuSolver | undefined;
	let allocatedBytes = 0;
	// WebGPU caps a timestamp query set at 4,096 entries.
	const queryCapacity = profile === 'stages' ? 4096 : 256;
	const gpuSamples: number[] = [];
	const renderGpuSamples: number[] = [];
	const stageSamples = new Map<string, number[]>();
	const stageDispatchCounts = new Map<string, number>();
	const batchSamples: number[] = [];
	const readbackWaitSamples: number[] = [];
	const submitSamples: number[] = [];
	const renderSamples: number[] = [];
	const stepSamples: number[] = [];
	const snapshots: ReturnType<typeof summarizeSiWater>[] = [];
	let retryCount = 0;
	let microsteps = 0;
	let timedSimulationSeconds = 0;
	let timedGpuSeconds = 0;
	let timedDispatchCount = 0;
	let timedGpuMilliseconds = 0;
	GPUAdapter.prototype.requestDevice = async function (descriptor = {}) {
		if (instrumentedDevice) throw new Error('The SI experiment must own exactly one GPU device.');
		const device = await requestDevice.call(this, {
			...descriptor,
			requiredFeatures: [...new Set<GPUFeatureName>([
				...(descriptor.requiredFeatures ?? []), 'timestamp-query'
			])]
		});
		instrumentedDevice = device;
		const createBuffer = device.createBuffer.bind(device);
		const createEncoder = device.createCommandEncoder.bind(device);
		querySet = device.createQuerySet({ type: 'timestamp', count: queryCapacity });
		resolved = createBuffer({
			size: queryCapacity * 8, usage: BUFFER_USAGE.QUERY_RESOLVE | BUFFER_USAGE.COPY_SRC
		});
		staging = createBuffer({
			size: queryCapacity * 8, usage: BUFFER_USAGE.COPY_DST | BUFFER_USAGE.MAP_READ
		});
		device.createBuffer = (descriptor) => {
			allocatedBytes += descriptor.size;
			return createBuffer(descriptor);
		};
		device.createCommandEncoder = (descriptor) => {
			const encoder = createEncoder(descriptor);
			const recording = capture;
			if (!recording) return encoder;
			const begin = encoder.beginComputePass.bind(encoder);
			const beginRender = encoder.beginRenderPass.bind(encoder);
			const finish = encoder.finish.bind(encoder);
			const queryStart = recording.queryCount;
			const timestampWrites = (label: string) => {
				const index = recording.queryCount;
				if (index + 2 > queryCapacity) {
					recording.overflow = true;
					return undefined;
				}
				recording.queryCount += 2;
				recording.labels.push(label);
				return {
					querySet: querySet!,
					beginningOfPassWriteIndex: index,
					endOfPassWriteIndex: index + 1
				};
			};
			encoder.beginComputePass = (descriptor) => {
				if (descriptor?.label === SURFACE_COMPUTE_PASS_LABEL) {
					return begin({ ...descriptor, timestampWrites: timestampWrites('render: surface occupancy') });
				}
				if (descriptor?.label !== SIMULATION_PASS_LABEL) return begin(descriptor);
				if (profile === 'batch') {
					const pass = begin({ ...descriptor, timestampWrites: timestampWrites('simulation batch') });
					const dispatch = pass.dispatchWorkgroups.bind(pass);
					pass.dispatchWorkgroups = (...args) => {
						recording.dispatches += 1;
						dispatch(...args);
					};
					return pass;
				}
				// Attribution splits every dispatch into its own timed pass; batch timing keeps one pass.
				let pipeline: GPUComputePipeline | undefined;
				const bindGroups = new Map<number, GPUBindGroup | null>();
				const splitPass = {
					setPipeline(value: GPUComputePipeline) {
						pipeline = value;
					},
					setBindGroup(index: number, group: GPUBindGroup | null) {
						bindGroups.set(index, group);
					},
					dispatchWorkgroups(x: number, y?: number, z?: number) {
						if (!pipeline) throw new Error('SI stage dispatch has no pipeline.');
						recording.dispatches += 1;
						const stage = pipeline.label.replace(/^MLS-MPM /, '').replace(/ pipeline$/, '');
						const pass = begin({ label: pipeline.label, timestampWrites: timestampWrites(stage) });
						pass.setPipeline(pipeline);
						for (const [index, group] of bindGroups) pass.setBindGroup(index, group);
						pass.dispatchWorkgroups(x, y, z);
						pass.end();
					},
					end() {}
				};
				return splitPass as unknown as GPUComputePassEncoder;
			};
			encoder.beginRenderPass = (descriptor) =>
				beginRender({ ...descriptor, timestampWrites: timestampWrites('render: draw pass') });
			encoder.finish = (descriptor) => {
				const count = recording.queryCount - queryStart;
				if (count > 0) {
					// Resolve offsets must be 256-byte aligned; copy only this encoder's queries.
					encoder.resolveQuerySet(querySet!, queryStart, count, resolved!, 0);
					encoder.copyBufferToBuffer(resolved!, 0, staging!, queryStart * 8, count * 8);
				}
				return finish(descriptor);
			};
			return encoder;
		};
		restoreDevice = () => {
			device.createBuffer = createBuffer;
			device.createCommandEncoder = createEncoder;
		};
		return device;
	};
	try {
		const initial = createSiFluidScene(
			particleRefinement,
			effectiveSoundSpeedMPerS === undefined ? {} : { effectiveSoundSpeedMPerS }
		);
		const scene = {
			config: {
				...initial.config,
				...(wallBoundaryCells === undefined ? {} : { wallBoundaryCells }),
				grid: {
					cellsX: initial.config.grid.cellsX * gridRefinement,
					cellsY: initial.config.grid.cellsY * gridRefinement,
					cellSize: initial.config.grid.cellSize / gridRefinement
				}
			},
			particles: initial.particles
		};
		const referenceArea = scene.particles.reduce(
			(sum, particle) => sum + (particle.volume ?? scene.config.particleVolume), 0
		);
		const bounds = deriveMpmMlsGpuCflBounds(scene.particles, scene.config);
		if (!bounds) throw new Error('Missing derived SI CFL bounds.');
		const factory: typeof createMpmMlsGpuSolver = createSolver ?? (
			transfer === 'atomic'
				? (target, particles, config, bounds) =>
					createExperimentalMpmMlsAtomicGpuSolver(target, particles, config, bounds, {
						fusedMicrosteps,
						liquidFillRelaxationSeconds,
						liquidSeparationDistance,
						liquidSeparationStrength,
						liquidJSmoothingSeconds
					})
				: createMpmMlsGpuSolver
		);
		solver = await factory(canvas, scene.particles, scene.config, {
			...bounds, courantLimit
		});
		const initialAllocatedBytes = allocatedBytes;
		let simulationTime = 0;
		let latestVelocityBound = 0;
		let firstTimedAt = 0;
		let lastTimedAt = 0;
		let macrostepCount = 0;
		let requestedSeconds = 0;
		let partialBatches = 0;
		const windowMicrosteps: number[] = [];
		const boundHistory: Array<{
			simulationTime: number;
			waveSpeedBound: number;
			velocityBound: number;
			microstepsMedian: number;
			microstepsMax: number;
		}> = [];
		const rejectedByFlags: Record<string, number> = {};
		const rejectedSamples: Array<{ simulationTime: number } & MpmMlsGpuCflRejectedAttempt> = [];
		const requestedMacrosteps = Math.ceil(simulationSeconds / SI_FLUID_FIXED_STEP_SECONDS);
		const warmupMacrosteps = 12;
		const timestampEvery = Math.max(1, Math.floor(requestedMacrosteps / 36));
		let nextSnapshotTime = 1;
		for (let index = 0; index < requestedMacrosteps + warmupMacrosteps; index += 1) {
			const measuring = index >= warmupMacrosteps;
			const gravityPhase =
				gravitySchedule === 'down' ||
				(gravitySchedule === 'slosh-then-settle' && simulationTime >= 2.25)
					? 0
					: Math.floor(simulationTime / 0.75) % 4;
			const gravity = gravityPhase === 1
				? { x: 9.81, y: 0 }
				: gravityPhase === 2 ? { x: -9.81, y: 0 } : { x: 0, y: 9.81 };
			capture = measuring && (index - warmupMacrosteps) % timestampEvery === 0 &&
				gpuSamples.length < 36
				? { queryCount: 0, dispatches: 0, labels: [], overflow: false } : null;
			const started = performance.now();
			if (firstTimedAt === 0 && measuring) firstTimedAt = started;
			// Like the lab, an incomplete batch carries its remainder instead of dropping time.
			let pendingSeconds = SI_FLUID_FIXED_STEP_SECONDS;
			let macrostepDuration = 0;
			let macrostepAttempted = 0;
			let macrostepRetries = 0;
			let macrostepReadbackWait = 0;
			requestedSeconds += pendingSeconds;
			while (pendingSeconds > 1e-12) {
				const bounds = solver.cflBounds;
				if (!bounds) throw new Error('Missing derived SI CFL bounds.');
				const { batch, velocityBound } = calculateMpmCflStepBatch({
					accumulatorSeconds: pendingSeconds,
					elapsedSeconds: 0,
					simulationSpeed: 1,
					fixedStepSeconds: pendingSeconds,
					cellSize: scene.config.grid.cellSize,
					waveSpeedBound: bounds.waveSpeedBound,
					currentVelocityBound: Math.max(bounds.velocityBound, latestVelocityBound),
					courantLimit,
					maxMicrosteps: maxMicrostepsPerBatch,
					gravityMagnitude: 9.81,
					oscillationAmplitude: 0,
					dragRadius: 0,
					dragStiffness: 0,
					dragDamping: 0
				});
				if (batch.macroStepCount !== 1) throw new Error('One SI batch must fit this experiment.');
				const measurement = await solver.stepCflBatchAdaptive(
					1, batch.macroDt, batch.microstepPlan, velocityBound,
					maxMicrostepsPerBatch, gravity
				);
				if (!(measurement.simulatedDuration > 0)) {
					throw new Error(`SI CFL recovery made no progress; ${pendingSeconds} seconds remain.`);
				}
				for (const attempt of measurement.rejectedAttempts) {
					const key = `0x${attempt.flags.toString(16)}`;
					rejectedByFlags[key] = (rejectedByFlags[key] ?? 0) + 1;
					if (rejectedSamples.length < 8) {
						rejectedSamples.push({ simulationTime: simulationTime + macrostepDuration, ...attempt });
					}
				}
				pendingSeconds = measurement.remainingDuration;
				if (pendingSeconds > 0) partialBatches += 1;
				macrostepDuration += measurement.simulatedDuration;
				macrostepAttempted += measurement.attemptedMicroStepCount;
				macrostepRetries += measurement.retryCount;
				macrostepReadbackWait += measurement.readbackMilliseconds;
				latestVelocityBound = measurement.recommendedVelocityBound;
			}
			const completedAt = performance.now();
			macrostepCount += 1;
			simulationTime += macrostepDuration;
			windowMicrosteps.push(macrostepAttempted);
			if (render) {
				solver.render(renderMode);
				await solver.measureQueueCompletionMs();
			}
			const recording = capture;
			capture = null;
			lastTimedAt = performance.now();
			if (measuring) {
				timedSimulationSeconds += macrostepDuration;
				batchSamples.push(completedAt - started);
				readbackWaitSamples.push(macrostepReadbackWait);
				submitSamples.push(completedAt - started - macrostepReadbackWait);
				renderSamples.push(lastTimedAt - started);
				stepSamples.push(macrostepAttempted);
				retryCount += macrostepRetries;
				microsteps += macrostepAttempted;
			}
			if (recording && !recording.overflow) {
				if (recording.queryCount === 0) throw new Error('No simulation GPU timestamps were captured.');
				await staging!.mapAsync(1, 0, recording.queryCount * 8);
				const values = new BigUint64Array(staging!.getMappedRange(0, recording.queryCount * 8).slice(0));
				staging!.unmap();
				let milliseconds = 0;
				let renderMilliseconds = 0;
				const stages = new Map<string, number>();
				for (let query = 0; query < values.length; query += 2) {
					const label = recording.labels[query / 2];
					if (values[query + 1] < values[query]) {
						throw new Error(`Invalid or unresolved GPU timestamps for ${label}.`);
					}
					const elapsed = Number(values[query + 1] - values[query]) / 1e6;
					if (label.startsWith('render:')) renderMilliseconds += elapsed;
					else milliseconds += elapsed;
					stages.set(label, (stages.get(label) ?? 0) + elapsed);
					if (gpuSamples.length === 0) {
						stageDispatchCounts.set(label, (stageDispatchCounts.get(label) ?? 0) + 1);
					}
				}
				for (const [label, elapsed] of stages) {
					const samples = stageSamples.get(label) ?? [];
					samples.push(elapsed);
					stageSamples.set(label, samples);
				}
				gpuSamples.push(milliseconds);
				if (render) renderGpuSamples.push(renderMilliseconds);
				timedGpuMilliseconds += milliseconds;
				timedGpuSeconds += macrostepDuration;
				timedDispatchCount += recording.dispatches;
			}
			if (simulationTime >= nextSnapshotTime) {
				snapshots.push(summarizeSiWater(await solver.readParticles(), referenceArea));
				const sorted = [...windowMicrosteps].sort((a, b) => a - b);
				boundHistory.push({
					simulationTime,
					waveSpeedBound: solver.cflBounds?.waveSpeedBound ?? Number.NaN,
					velocityBound: latestVelocityBound,
					microstepsMedian: sorted[Math.floor(sorted.length / 2)],
					microstepsMax: sorted[sorted.length - 1]
				});
				windowMicrosteps.length = 0;
				nextSnapshotTime += 1;
			}
		}
		await solver.checkNumericalStatus();
		const particles = await solver.readParticles();
		const quality = summarizeSiWater(particles, referenceArea);
		return {
			environment: {
				userAgent: navigator.userAgent,
				adapter: {
					vendor: adapter.info.vendor, architecture: adapter.info.architecture,
					isFallbackAdapter: adapter.info.isFallbackAdapter
				},
				timestampQuery: true,
				canvas: [canvas.width, canvas.height]
			},
			conditions: {
				particles: particles.length,
				grid: scene.config.grid,
				courantLimit, render, renderMode, transfer, particleRefinement, gridRefinement,
				wallBoundaryCells: scene.config.wallBoundaryCells ?? 'default', profile,
				fusedMicrosteps: transfer === 'atomic' && fusedMicrosteps,
				liquidFillRelaxationSeconds, liquidSeparationDistance, liquidSeparationStrength,
				liquidJSmoothingSeconds, effectiveSoundSpeedMPerS: effectiveSoundSpeedMPerS ?? 'default',
				maxMicrostepsPerBatch, warmupMacrosteps, timedSimulationSeconds,
				gravity: gravitySchedule === 'down'
					? 'constant 9.81 m/s² toward +y (screen down)'
					: gravitySchedule === 'slosh-then-settle'
						? '0.75s down/right/left, then down from 2.25 s'
						: '0.75s down/right/left/down in simulation time',
				initialAllocatedBytes
			},
			accounting: {
				macrosteps: macrostepCount,
				requestedSimulationSeconds: requestedSeconds,
				completedSimulationSeconds: simulationTime,
				unaccountedSimulationSeconds: requestedSeconds - simulationTime,
				partialBatches,
				rejectedAttemptsByFlags: rejectedByFlags,
				rejectedAttemptSamples: rejectedSamples
			},
			boundHistory,
			gpuBatchMs: distribution(gpuSamples),
			stageGpuMs: Object.fromEntries([...stageSamples].map(([label, samples]) => [
				label,
				{ ...distribution(samples), dispatchesInFirstSample: stageDispatchCounts.get(label) ?? 0 }
			])),
			renderGpuMs: renderGpuSamples.length > 0 ? distribution(renderGpuSamples) : null,
			batchAndReadbackMs: distribution(batchSamples),
			readbackWaitMs: distribution(readbackWaitSamples),
			submitAndEncodeMs: distribution(submitSamples),
			batchReadbackAndRenderMs: distribution(renderSamples),
			attemptedMicrostepsPerBatch: distribution(stepSamples),
			gpuMillisecondsPerSimulationSecond: timedGpuMilliseconds / timedGpuSeconds,
			dispatchesPerSimulationSecond: timedDispatchCount / timedGpuSeconds,
			wholeRunSimulationWallRatio: timedSimulationSeconds / ((lastTimedAt - firstTimedAt) / 1000),
			timedBatchSimulationWallRatio: timedSimulationSeconds / (
				renderSamples.reduce((sum, value) => sum + value, 0) / 1000
			),
			retryCount, microsteps, finalCflBounds: solver.cflBounds,
			quality, snapshots,
			particleState: particles
		};
	} finally {
		capture = null;
		GPUAdapter.prototype.requestDevice = requestDevice;
		restoreDevice?.();
		try {
			if (!keepCanvas) solver?.dispose();
		} finally {
			staging?.destroy();
			resolved?.destroy();
			querySet?.destroy();
			if (!keepCanvas) canvas.remove();
		}
	}
}
