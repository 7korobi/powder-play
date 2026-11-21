import type { MpmMatrix2, MpmParticle } from '../reference/solver.js';
import {
	createSiFluidScene,
	SI_FLUID_GRID
} from '../scenes/si-fluid.js';
import { summarizeSiWater } from './si-performance.js';

const PARTICLE_VEC4S = 6;
const GRID_HALO_CELLS = 2;
const GRID_WIDTH = 44;
const GRID_HEIGHT = 44;
const PARTICLE_WORKGROUP_SIZE = 64;
const GRID_WORKGROUP_SIZE = 64;
const FIXED_POINT_SCALE = 2 ** 20;
const VOLUME_RELAXATION = 2;
const MAX_DISPLACEMENT_CELLS = 64;
const WARMUP_STEPS = 12;
const MAX_SAMPLES = 36;
const UNIFORM_BYTES = 48;
const UNIFORM_ALIGNMENT = 256;

const BUFFER_USAGE = {
	MAP_READ: 0x0001,
	COPY_SRC: 0x0004,
	COPY_DST: 0x0008,
	UNIFORM: 0x0040,
	STORAGE: 0x0080,
	QUERY_RESOLVE: 0x0200
} as const;
const MAP_MODE_READ = 0x0001;

const COMMON_WGSL = /* wgsl */ `
struct Params {
	dt: f32,
	gravityX: f32,
	gravityY: f32,
	particleCount: u32,
	gridWidth: u32,
	gridHeight: u32,
	haloCells: u32,
	stepIndex: u32,
	fixedPointScale: f32,
	relaxation: f32,
	gridCellSizeM: f32,
	maxDisplacementCells: f32,
}

struct WeightInfo {
	base: vec2<i32>,
	weightsX: vec3<f32>,
	weightsY: vec3<f32>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> particles: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> gridAccum: array<atomic<i32>>;
@group(0) @binding(3) var<storage, read_write> gridDisplacement: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> numericalStatus: atomic<u32>;

const PARTICLE_VEC4S: u32 = 6u;

fn particleOffset(particleIndex: u32, fieldIndex: u32) -> u32 {
	return particleIndex * PARTICLE_VEC4S + fieldIndex;
}

fn reportParticleFailure(particleIndex: u32, flag: f32, detail: f32) {
	let metadataIndex = particleOffset(particleIndex, 5u);
	var metadata = particles[metadataIndex];
	if (metadata.z == 0.0) {
		metadata.y = f32(params.stepIndex);
		metadata.z = flag;
		metadata.w = detail;
	}
	particles[metadataIndex] = metadata;
}

fn finiteScalar(value: f32) -> bool {
	return value == value && abs(value) < 3e38;
}

fn finiteVector2(value: vec2<f32>) -> bool {
	return finiteScalar(value.x) && finiteScalar(value.y);
}

fn finiteVector4(value: vec4<f32>) -> bool {
	return finiteScalar(value.x) && finiteScalar(value.y) &&
		finiteScalar(value.z) && finiteScalar(value.w);
}

fn quadraticWeights(position: vec2<f32>) -> WeightInfo {
	let base = vec2<i32>(floor(position - vec2<f32>(0.5)));
	let fraction = position - vec2<f32>(base);
	let x = fraction.x;
	let y = fraction.y;
	return WeightInfo(
		base,
		vec3<f32>(
			0.5 * (1.5 - x) * (1.5 - x),
			0.75 - (x - 1.0) * (x - 1.0),
			0.5 * (x - 0.5) * (x - 0.5)
		),
		vec3<f32>(
			0.5 * (1.5 - y) * (1.5 - y),
			0.75 - (y - 1.0) * (y - 1.0),
			0.5 * (y - 0.5) * (y - 0.5)
		)
	);
}

fn encodeFixedPoint(value: f32) -> i32 {
	let scaled = value * params.fixedPointScale;
	if (!finiteScalar(scaled) || abs(scaled) > 1000000000.0) {
		atomicOr(&numericalStatus, 2u);
		return 0;
	}
	return i32(round(scaled));
}
`;

const PREPARE_SHADER = /* wgsl */ `${COMMON_WGSL}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
	if (id.x >= params.particleCount) {
		return;
	}
	let base = particleOffset(id.x, 0u);
	let state = particles[base];
	let affine = particles[base + 1u];
	particles[base + 3u] = vec4<f32>(state.zw * params.dt, 0.0, 0.0);
	particles[base + 4u] = affine * params.dt;
}
`;

const CLEAR_GRID_SHADER = /* wgsl */ `${COMMON_WGSL}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
	let nodeCount = params.gridWidth * params.gridHeight;
	if (id.x >= nodeCount) {
		return;
	}
	let base = id.x * 3u;
	atomicStore(&gridAccum[base], 0);
	atomicStore(&gridAccum[base + 1u], 0);
	atomicStore(&gridAccum[base + 2u], 0);
}
`;

const SCATTER_SHADER = /* wgsl */ `${COMMON_WGSL}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
	if (id.x >= params.particleCount) {
		return;
	}
	let base = particleOffset(id.x, 0u);
	let state = particles[base];
	let position = state.xy;
	let delta = particles[base + 3u].xy;
	let volumeRatio = particles[base + 5u].x;
	if (!finiteScalar(volumeRatio) || volumeRatio <= 0.0) {
		reportParticleFailure(id.x, 8.0, volumeRatio);
		atomicOr(&numericalStatus, 8u);
		return;
	}
	var gradient = particles[base + 4u];
	if (!finiteVector4(gradient)) {
		reportParticleFailure(id.x, 16.0, gradient.x);
		atomicOr(&numericalStatus, 16u);
		return;
	}
	let volumeError = (1.0 / volumeRatio) - (gradient.x + gradient.w) - 1.0;
	let correction = 0.5 * params.relaxation * volumeError;
	gradient.x += correction;
	gradient.w += correction;
	let weights = quadraticWeights(position);
	let particleMass = 1.0 / f32(params.particleCount);

	for (var i = 0u; i < 3u; i += 1u) {
		for (var j = 0u; j < 3u; j += 1u) {
			let node = weights.base + vec2<i32>(i32(i), i32(j));
			if (
				node.x < 0 || node.y < 0 ||
				node.x >= i32(params.gridWidth) || node.y >= i32(params.gridHeight)
			) {
				reportParticleFailure(id.x, 4.0, position.y);
				atomicOr(&numericalStatus, 4u);
				continue;
			}
			let weight = weights.weightsX[i] * weights.weightsY[j];
			let offset = vec2<f32>(f32(i), f32(j)) -
				(position - vec2<f32>(weights.base));
			let affineDelta = vec2<f32>(
				gradient.x * offset.x + gradient.y * offset.y,
				gradient.z * offset.x + gradient.w * offset.y
			);
			let displacement = delta + affineDelta;
			if (
				!finiteVector2(displacement) ||
				any(abs(displacement) > vec2<f32>(params.maxDisplacementCells))
			) {
				atomicOr(&numericalStatus, 2u);
				continue;
			}
			let weightedMass = weight * particleMass;
			let nodeIndex = u32(node.y) * params.gridWidth + u32(node.x);
			let accumOffset = nodeIndex * 3u;
			atomicAdd(
				&gridAccum[accumOffset],
				encodeFixedPoint(weightedMass * displacement.x)
			);
			atomicAdd(
				&gridAccum[accumOffset + 1u],
				encodeFixedPoint(weightedMass * displacement.y)
			);
			atomicAdd(&gridAccum[accumOffset + 2u], encodeFixedPoint(weightedMass));
		}
	}
}
`;

const GRID_UPDATE_SHADER = /* wgsl */ `${COMMON_WGSL}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
	let nodeCount = params.gridWidth * params.gridHeight;
	if (id.x >= nodeCount) {
		return;
	}
	let x = id.x % params.gridWidth;
	let y = id.x / params.gridWidth;
	let maxX = params.gridWidth - params.haloCells;
	let maxY = params.gridHeight - params.haloCells;
	if (
		x < params.haloCells || x > maxX ||
		y < params.haloCells || y > maxY
	) {
		gridDisplacement[id.x] = vec2<f32>(0.0);
		return;
	}

	let accumOffset = id.x * 3u;
	let mass = f32(atomicLoad(&gridAccum[accumOffset + 2u])) / params.fixedPointScale;
	if (mass <= 1e-9) {
		gridDisplacement[id.x] = vec2<f32>(0.0);
		return;
	}
	var displacement = vec2<f32>(
		f32(atomicLoad(&gridAccum[accumOffset])) / params.fixedPointScale,
		f32(atomicLoad(&gridAccum[accumOffset + 1u])) / params.fixedPointScale
	) / mass;

	if (x == params.haloCells) {
		displacement.x = max(displacement.x, 0.0);
	} else if (x == maxX) {
		displacement.x = min(displacement.x, 0.0);
	}
	if (y == params.haloCells) {
		displacement.y = max(displacement.y, 0.0);
	} else if (y == maxY) {
		displacement.y = min(displacement.y, 0.0);
	}
	gridDisplacement[id.x] = displacement;
}
`;

const GATHER_SHADER = /* wgsl */ `${COMMON_WGSL}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
	if (id.x >= params.particleCount) {
		return;
	}
	let base = particleOffset(id.x, 0u);
	let position = particles[base].xy;
	let weights = quadraticWeights(position);
	var delta = vec2<f32>(0.0);
	var gradient = vec4<f32>(0.0);

	for (var i = 0u; i < 3u; i += 1u) {
		for (var j = 0u; j < 3u; j += 1u) {
			let node = weights.base + vec2<i32>(i32(i), i32(j));
			if (
				node.x < 0 || node.y < 0 ||
				node.x >= i32(params.gridWidth) || node.y >= i32(params.gridHeight)
			) {
				reportParticleFailure(id.x, 128.0, position.y);
				atomicOr(&numericalStatus, 128u);
				continue;
			}
			let weight = weights.weightsX[i] * weights.weightsY[j];
			let nodeIndex = u32(node.y) * params.gridWidth + u32(node.x);
			let weighted = weight * gridDisplacement[nodeIndex];
			let offset = vec2<f32>(f32(i), f32(j)) -
				(position - vec2<f32>(weights.base));
			delta += weighted;
			gradient.x += weighted.x * offset.x;
			gradient.y += weighted.x * offset.y;
			gradient.z += weighted.y * offset.x;
			gradient.w += weighted.y * offset.y;
		}
	}

	particles[base + 3u] = vec4<f32>(delta, 0.0, 0.0);
	particles[base + 4u] = 4.0 * gradient;
}
`;

const INTEGRATE_SHADER = /* wgsl */ `${COMMON_WGSL}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
	if (id.x >= params.particleCount) {
		return;
	}
	let base = particleOffset(id.x, 0u);
	let state = particles[base];
	let gradient = particles[base + 4u];
	let gravityDelta = vec2<f32>(params.gravityX, params.gravityY) *
		(params.dt * params.dt / params.gridCellSizeM);
	let minimum = vec2<f32>(f32(params.haloCells) + 0.001);
	let maximum = vec2<f32>(
		f32(params.gridWidth - params.haloCells) - 0.001,
		f32(params.gridHeight - params.haloCells) - 0.001
	);
	let unboundedPosition = state.xy + particles[base + 3u].xy + gravityDelta;
	let position = clamp(unboundedPosition, minimum, maximum);
	let velocity = (position - state.xy) / params.dt;

	var metadata = particles[base + 5u];
	let volumeIncrement = 1.0 + gradient.x + gradient.w;
	let volumeRatio = metadata.x * volumeIncrement;
	if (metadata.z == 0.0) {
		metadata.w = gradient.x + gradient.w;
	}
	if (!finiteVector2(position) || !finiteVector2(velocity)) {
		if (metadata.z == 0.0) {
			metadata.y = f32(params.stepIndex);
			metadata.z = 32.0;
		}
		atomicOr(&numericalStatus, 32u);
	}
	if (
		!finiteScalar(volumeRatio) || volumeRatio <= 0.0 ||
		!finiteVector4(gradient)
	) {
		if (metadata.z == 0.0) {
			metadata.y = f32(params.stepIndex);
			metadata.z = 64.0;
			metadata.w = gradient.x + gradient.w;
		}
		atomicOr(&numericalStatus, 64u);
	}

	particles[base] = vec4<f32>(position, velocity);
	particles[base + 1u] = gradient / params.dt;
	let scale = sqrt(max(volumeRatio, 1e-12));
	particles[base + 2u] = vec4<f32>(scale, 0.0, 0.0, scale);
	metadata.x = volumeRatio;
	particles[base + 5u] = metadata;
}
`;

export interface SiPbMpmExperimentOptions {
	readonly simulationSeconds?: number;
	readonly macroStepHz?: 30 | 60 | 120;
	readonly iterations?: 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128;
	readonly warmupSteps?: number;
}

export function mapSiPbMpmPositionToGrid(position: MpmParticle['position']) {
	return {
		x: position.x / SI_FLUID_GRID.cellSize + GRID_HALO_CELLS,
		y: position.y / SI_FLUID_GRID.cellSize + GRID_HALO_CELLS
	};
}

export function mapSiPbMpmGridToPosition(position: MpmParticle['position']) {
	return {
		x: (position.x - GRID_HALO_CELLS) * SI_FLUID_GRID.cellSize,
		y: (position.y - GRID_HALO_CELLS) * SI_FLUID_GRID.cellSize
	};
}

export function projectSiPbMpmVolumeIncrement(
	jacobian: number,
	increment: MpmMatrix2,
	relaxation = 1
): MpmMatrix2 {
	if (
		!Number.isFinite(jacobian) || jacobian <= 0 ||
		Object.values(increment).some((value) => !Number.isFinite(value)) ||
		!Number.isFinite(relaxation) || relaxation < 0 || relaxation > 2
	) {
		throw new RangeError('PB-MPM volume projection requires finite deformation and relaxation.');
	}
	const correction = 0.5 * relaxation *
		(1 / jacobian - increment.m00 - increment.m11 - 1);
	return {
		m00: increment.m00 + correction,
		m01: increment.m01,
		m10: increment.m10,
		m11: increment.m11 + correction
	};
}

export async function runSiPbMpmExperiment({
	simulationSeconds = 3,
	macroStepHz = 120,
	iterations = 128,
	warmupSteps = WARMUP_STEPS
}: SiPbMpmExperimentOptions = {}) {
	if (
		!Number.isFinite(simulationSeconds) || simulationSeconds <= 0 ||
		simulationSeconds > 12 ||
		(macroStepHz !== 30 && macroStepHz !== 60 && macroStepHz !== 120) ||
		![1, 2, 4, 8, 16, 32, 64, 128].includes(iterations) ||
		!Number.isInteger(warmupSteps) || warmupSteps < 0 || warmupSteps > 12
	) {
		throw new RangeError('Invalid SI PB-MPM experiment options.');
	}
	if (!navigator.gpu) throw new Error('WebGPU is required for the SI PB-MPM experiment.');
	const adapter = await navigator.gpu.requestAdapter();
	if (!adapter || adapter.info.isFallbackAdapter || !adapter.features.has('timestamp-query')) {
		throw new Error('A hardware WebGPU adapter with timestamp-query is required.');
	}
	const device = await adapter.requestDevice({ requiredFeatures: ['timestamp-query'] });
	const buffers: GPUBuffer[] = [];
	let querySet: GPUQuerySet | undefined;

	try {
		const initial = createSiFluidScene(1, { latticeJitter: 0 });
		const particleCount = initial.particles.length;
		if (particleCount !== 1600) {
			throw new Error(`The SI PB-MPM proof expects 1,600 particles; received ${particleCount}.`);
		}
		const dt = 1 / macroStepHz;
		const timedSteps = Math.ceil(simulationSeconds / dt);
		const timedSimulationSeconds = timedSteps * dt;
		const groupSize = Math.max(
			Math.ceil(timedSteps / MAX_SAMPLES),
			Math.ceil(macroStepHz / 15)
		);
		const sampleCount = Math.ceil(timedSteps / groupSize);
		const totalSteps = warmupSteps + timedSteps;
		const uniformStride = Math.ceil(UNIFORM_BYTES / UNIFORM_ALIGNMENT) * UNIFORM_ALIGNMENT;
		const uniformBytes = uniformStride * totalSteps;
		const particleBytes = particleCount * PARTICLE_VEC4S * 16;
		const nodeCount = GRID_WIDTH * GRID_HEIGHT;
		const gridAccumBytes = nodeCount * 3 * Int32Array.BYTES_PER_ELEMENT;
		const gridDisplacementBytes = nodeCount * 2 * Float32Array.BYTES_PER_ELEMENT;

		if (particleBytes > device.limits.maxStorageBufferBindingSize) {
			throw new RangeError('The SI PB-MPM particle state exceeds this device storage-buffer limit.');
		}

		const uniformBuffer = createBuffer(device, buffers, {
			label: 'SI PB-MPM per-step parameters',
			size: uniformBytes,
			usage: BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST
		});
		const particleBuffer = createBuffer(device, buffers, {
			label: 'SI PB-MPM particle state',
			size: particleBytes,
			usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_SRC | BUFFER_USAGE.COPY_DST
		});
		const gridAccumBuffer = createBuffer(device, buffers, {
			label: 'SI PB-MPM fixed-point grid accumulators',
			size: gridAccumBytes,
			usage: BUFFER_USAGE.STORAGE
		});
		const gridDisplacementBuffer = createBuffer(device, buffers, {
			label: 'SI PB-MPM grid displacement',
			size: gridDisplacementBytes,
			usage: BUFFER_USAGE.STORAGE
		});
		const statusBuffer = createBuffer(device, buffers, {
			label: 'SI PB-MPM numerical status',
			size: 4,
			usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_DST | BUFFER_USAGE.COPY_SRC
		});
		const particleReadback = createBuffer(device, buffers, {
			label: 'SI PB-MPM particle readback',
			size: particleBytes,
			usage: BUFFER_USAGE.COPY_DST | BUFFER_USAGE.MAP_READ
		});
		const statusReadback = createBuffer(device, buffers, {
			label: 'SI PB-MPM status readback',
			size: 4,
			usage: BUFFER_USAGE.COPY_DST | BUFFER_USAGE.MAP_READ
		});

		const parameterData = new ArrayBuffer(uniformBytes);
		const parameterView = new DataView(parameterData);
		for (let step = 0; step < totalSteps; step += 1) {
			const simulationTime = step * dt;
			const gravityPhase = Math.floor(simulationTime / 0.75) % 4;
			const gravity = gravityPhase === 1
				? { x: 9.81, y: 0 }
				: gravityPhase === 2
					? { x: -9.81, y: 0 }
					: { x: 0, y: 9.81 };
			const offset = step * uniformStride;
			parameterView.setFloat32(offset, dt, true);
			parameterView.setFloat32(offset + 4, gravity.x, true);
			parameterView.setFloat32(offset + 8, gravity.y, true);
			parameterView.setUint32(offset + 12, particleCount, true);
			parameterView.setUint32(offset + 16, GRID_WIDTH, true);
			parameterView.setUint32(offset + 20, GRID_HEIGHT, true);
			parameterView.setUint32(offset + 24, GRID_HALO_CELLS, true);
			parameterView.setUint32(offset + 28, step, true);
			parameterView.setFloat32(offset + 32, FIXED_POINT_SCALE, true);
			parameterView.setFloat32(offset + 36, VOLUME_RELAXATION, true);
			parameterView.setFloat32(offset + 40, SI_FLUID_GRID.cellSize, true);
			parameterView.setFloat32(offset + 44, MAX_DISPLACEMENT_CELLS, true);
		}
		device.queue.writeBuffer(uniformBuffer, 0, parameterData);

		const initialParticles = new Float32Array(particleCount * PARTICLE_VEC4S * 4);
		for (let index = 0; index < particleCount; index += 1) {
			const particle = initial.particles[index];
			const base = index * PARTICLE_VEC4S * 4;
			const gridPosition = mapSiPbMpmPositionToGrid(particle.position);
			initialParticles[base] = gridPosition.x;
			initialParticles[base + 1] = gridPosition.y;
			initialParticles[base + 2] =
				particle.velocity.x / SI_FLUID_GRID.cellSize;
			initialParticles[base + 3] =
				particle.velocity.y / SI_FLUID_GRID.cellSize;
			initialParticles[base + 4] = particle.C.m00;
			initialParticles[base + 5] = particle.C.m01;
			initialParticles[base + 6] = particle.C.m10;
			initialParticles[base + 7] = particle.C.m11;
			initialParticles[base + 8] = particle.F.m00;
			initialParticles[base + 9] = particle.F.m01;
			initialParticles[base + 10] = particle.F.m10;
			initialParticles[base + 11] = particle.F.m11;
			initialParticles[base + 20] =
				particle.F.m00 * particle.F.m11 - particle.F.m01 * particle.F.m10;
		}
		device.queue.writeBuffer(particleBuffer, 0, initialParticles);
		device.queue.writeBuffer(statusBuffer, 0, new Uint32Array([0]));

		const bindGroupLayout = device.createBindGroupLayout({
			label: 'SI PB-MPM bind group layout',
			entries: [
				{
					binding: 0,
					visibility: 4,
					buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: UNIFORM_BYTES }
				},
				{ binding: 1, visibility: 4, buffer: { type: 'storage' } },
				{ binding: 2, visibility: 4, buffer: { type: 'storage' } },
				{ binding: 3, visibility: 4, buffer: { type: 'storage' } },
				{ binding: 4, visibility: 4, buffer: { type: 'storage' } }
			]
		});
		const pipelineLayout = device.createPipelineLayout({
			label: 'SI PB-MPM pipeline layout',
			bindGroupLayouts: [bindGroupLayout]
		});
		const bindGroup = device.createBindGroup({
			label: 'SI PB-MPM bindings',
			layout: bindGroupLayout,
			entries: [
				{ binding: 0, resource: { buffer: uniformBuffer, offset: 0, size: UNIFORM_BYTES } },
				{ binding: 1, resource: { buffer: particleBuffer } },
				{ binding: 2, resource: { buffer: gridAccumBuffer } },
				{ binding: 3, resource: { buffer: gridDisplacementBuffer } },
				{ binding: 4, resource: { buffer: statusBuffer } }
			]
		});
		const pipelines = await createPipelines(device, pipelineLayout);
		const queryCount = sampleCount * 2;
		querySet = device.createQuerySet({
			label: 'SI PB-MPM timestamp queries',
			type: 'timestamp',
			count: queryCount
		});
		const queryResolve = createBuffer(device, buffers, {
			label: 'SI PB-MPM query resolve',
			size: alignTo(queryCount * 8, 256),
			usage: BUFFER_USAGE.QUERY_RESOLVE | BUFFER_USAGE.COPY_SRC
		});
		const queryReadback = createBuffer(device, buffers, {
			label: 'SI PB-MPM timestamp readback',
			size: queryCount * 8,
			usage: BUFFER_USAGE.COPY_DST | BUFFER_USAGE.MAP_READ
		});

		const particleWorkgroups = Math.ceil(particleCount / PARTICLE_WORKGROUP_SIZE);
		const gridWorkgroups = Math.ceil(nodeCount / GRID_WORKGROUP_SIZE);
		const dispatchStep = (pass: GPUComputePassEncoder, step: number) => {
			pass.setBindGroup(0, bindGroup, [step * uniformStride]);
			pass.setPipeline(pipelines.prepare);
			pass.dispatchWorkgroups(particleWorkgroups);
			for (let iteration = 0; iteration < iterations; iteration += 1) {
				pass.setPipeline(pipelines.clear);
				pass.dispatchWorkgroups(gridWorkgroups);
				pass.setPipeline(pipelines.scatter);
				pass.dispatchWorkgroups(particleWorkgroups);
				pass.setPipeline(pipelines.gridUpdate);
				pass.dispatchWorkgroups(gridWorkgroups);
				pass.setPipeline(pipelines.gather);
				pass.dispatchWorkgroups(particleWorkgroups);
			}
			pass.setPipeline(pipelines.integrate);
			pass.dispatchWorkgroups(particleWorkgroups);
		};

		if (warmupSteps > 0) {
			const warmupEncoder = device.createCommandEncoder({ label: 'SI PB-MPM warmup' });
			const warmupPass = warmupEncoder.beginComputePass({ label: 'SI PB-MPM warmup steps' });
			for (let step = 0; step < warmupSteps; step += 1) {
				dispatchStep(warmupPass, step);
			}
			warmupPass.end();
			device.queue.submit([warmupEncoder.finish()]);
			await device.queue.onSubmittedWorkDone();
			device.queue.writeBuffer(statusBuffer, 0, new Uint32Array([0]));
		}

		const startedAt = performance.now();
		const timedEncoder = device.createCommandEncoder({ label: 'SI PB-MPM timed experiment' });
		let timestampIndex = 0;
		for (let firstStep = 0; firstStep < timedSteps; firstStep += groupSize) {
			const groupEnd = Math.min(timedSteps, firstStep + groupSize);
			const pass = timedEncoder.beginComputePass({
				label: `SI PB-MPM steps ${firstStep}-${groupEnd}`,
				timestampWrites: {
					querySet,
					beginningOfPassWriteIndex: timestampIndex,
					endOfPassWriteIndex: timestampIndex + 1
				}
			});
			for (let step = firstStep; step < groupEnd; step += 1) {
				dispatchStep(pass, warmupSteps + step);
			}
			pass.end();
			timestampIndex += 2;
		}
		timedEncoder.resolveQuerySet(querySet, 0, queryCount, queryResolve, 0);
		timedEncoder.copyBufferToBuffer(queryResolve, 0, queryReadback, 0, queryCount * 8);
		timedEncoder.copyBufferToBuffer(particleBuffer, 0, particleReadback, 0, particleBytes);
		timedEncoder.copyBufferToBuffer(statusBuffer, 0, statusReadback, 0, 4);
		const timedCommandBuffer = timedEncoder.finish();
		const encodeMs = performance.now() - startedAt;
		const submittedAt = performance.now();
		device.queue.submit([timedCommandBuffer]);
		await device.queue.onSubmittedWorkDone();
		const completedAt = performance.now();
		await Promise.all([
			queryReadback.mapAsync(MAP_MODE_READ, 0, queryCount * 8),
			particleReadback.mapAsync(MAP_MODE_READ, 0, particleBytes),
			statusReadback.mapAsync(MAP_MODE_READ, 0, 4)
		]);

		const queryValues = new BigUint64Array(
			queryReadback.getMappedRange(0, queryCount * 8).slice(0)
		);
		const particleValues = new Float32Array(
			particleReadback.getMappedRange(0, particleBytes).slice(0)
		);
		const status = new Uint32Array(statusReadback.getMappedRange(0, 4).slice(0))[0];
		queryReadback.unmap();
		particleReadback.unmap();
		statusReadback.unmap();
		if (status !== 0) {
			const badParticle = findFirstGuardedParticle(particleValues, particleCount);
			const details = badParticle
				? ` First affected particle ${badParticle.index}, step ${badParticle.step}, ` +
					`volume ratio ${badParticle.volumeRatio}, failure code ${badParticle.failureCode}, ` +
					`detail ${badParticle.detail}, ` +
					`position (${badParticle.x}, ${badParticle.y}).`
				: '';
			throw new Error(
				`SI PB-MPM numerical guard failed with status ${describeStatus(status)}.${details}`
			);
		}

		const gpuGroupSamples: number[] = [];
		for (let index = 0; index < queryValues.length; index += 2) {
			if (queryValues[index + 1] <= queryValues[index]) {
				throw new Error(
					`SI PB-MPM produced an invalid GPU timestamp interval: ` +
					`${queryValues[index]} to ${queryValues[index + 1]}.`
				);
			}
			const groupIndex = index / 2;
			const firstStep = groupIndex * groupSize;
			const groupSteps = Math.min(groupSize, timedSteps - firstStep);
			gpuGroupSamples.push(
				Number(queryValues[index + 1] - queryValues[index]) / 1e6 / groupSteps
			);
		}
		const gpuGroupMilliseconds = queryValues.reduce((sum, value, index) => {
			if (index % 2 === 0) {
				const end = queryValues[index + 1];
				if (end <= value) throw new Error('SI PB-MPM produced an invalid GPU timestamp interval.');
				return sum + Number(end - value) / 1e6;
			}
			return sum;
		}, 0);

		const particles: MpmParticle[] = [];
		const gridCellSize = SI_FLUID_GRID.cellSize;
		for (let index = 0; index < particleCount; index += 1) {
			const base = index * PARTICLE_VEC4S * 4;
			const position = mapSiPbMpmGridToPosition({
				x: particleValues[base],
				y: particleValues[base + 1]
			});
			const velocity = {
				x: particleValues[base + 2] * gridCellSize,
				y: particleValues[base + 3] * gridCellSize
			};
			const C: MpmMatrix2 = {
				m00: particleValues[base + 4],
				m01: particleValues[base + 5],
				m10: particleValues[base + 6],
				m11: particleValues[base + 7]
			};
			const F: MpmMatrix2 = {
				m00: particleValues[base + 8],
				m01: particleValues[base + 9],
				m10: particleValues[base + 10],
				m11: particleValues[base + 11]
			};
			particles.push({
				position,
				velocity,
				C,
				F,
				volume: initial.particles[index].volume
			});
		}
		const referenceArea = initial.particles.reduce(
			(sum, particle) => sum + (particle.volume ?? initial.config.particleVolume), 0
		);
		const quality = summarizeSiWater(particles, referenceArea);
		const sample = distribution(gpuGroupSamples);
		const totalWallMs = completedAt - submittedAt;
		return {
			environment: {
				userAgent: navigator.userAgent,
				adapter: {
					vendor: adapter.info.vendor,
					architecture: adapter.info.architecture,
					isFallbackAdapter: adapter.info.isFallbackAdapter
				},
				timestampQuery: true,
				grid: [GRID_WIDTH, GRID_HEIGHT],
				allocatedBytes: buffers.reduce((sum, buffer) => sum + buffer.size, 0)
			},
			conditions: {
				particles: particleCount,
				macroStepHz,
				stepSeconds: dt,
				iterations,
				warmupSteps,
				timedSimulationSeconds,
				gravity: '0.75s down/right/left/down in simulation time',
				model: 'position-based volume constraint; no Tait EOS'
			},
			performance: {
				gpuMillisecondsPerMacrostep: sample,
				gpuMillisecondsPerSimulationSecond:
					gpuGroupMilliseconds / timedSimulationSeconds,
				gpuGroupMilliseconds: gpuGroupMilliseconds,
				cpuEncodeMs: encodeMs,
				queueCompletionMs: completedAt - submittedAt,
				timedWallMs: totalWallMs,
				simulationWallRatio: timedSimulationSeconds / (totalWallMs / 1000),
				constraintIterations: timedSteps * iterations
			},
			quality,
			particleState: particles
		};
	} finally {
		querySet?.destroy();
		for (const buffer of buffers) buffer.destroy();
		device.destroy();
	}
}

function createBuffer(
	device: GPUDevice,
	ownedBuffers: GPUBuffer[],
	descriptor: GPUBufferDescriptor
): GPUBuffer {
	const buffer = device.createBuffer(descriptor);
	ownedBuffers.push(buffer);
	return buffer;
}

async function createPipelines(
	device: GPUDevice,
	pipelineLayout: GPUPipelineLayout
) {
	const shaderSources = {
		prepare: PREPARE_SHADER,
		clear: CLEAR_GRID_SHADER,
		scatter: SCATTER_SHADER,
		gridUpdate: GRID_UPDATE_SHADER,
		gather: GATHER_SHADER,
		integrate: INTEGRATE_SHADER
	} as const;
	const entries = Object.entries(shaderSources) as [keyof typeof shaderSources, string][];
	const modules = await Promise.all(entries.map(async ([name, code]) => {
		const module = device.createShaderModule({ label: `SI PB-MPM ${name}`, code });
		const info = await module.getCompilationInfo();
		const errors = info.messages.filter((message) => message.type === 'error');
		if (errors.length > 0) {
			throw new Error(
				`SI PB-MPM ${name} WGSL compilation failed: ${errors.map((item) => item.message).join('; ')}`
			);
		}
		return [name, module] as const;
	}));
	const moduleByName = new Map(modules);
	await device.pushErrorScope('validation');
	const pipelines = Object.fromEntries(entries.map(([name]) => [
		name,
		device.createComputePipeline({
			label: `SI PB-MPM ${name}`,
			layout: pipelineLayout,
			compute: { module: moduleByName.get(name)!, entryPoint: 'main' }
		})
	])) as Record<keyof typeof shaderSources, GPUComputePipeline>;
	const error = await device.popErrorScope();
	if (error) throw new Error(`SI PB-MPM pipeline creation failed: ${error.message}`);
	return pipelines;
}

function distribution(values: readonly number[]) {
	if (values.length === 0 || values.some((value) => !Number.isFinite(value))) {
		throw new Error('SI PB-MPM timing samples must be finite and non-empty.');
	}
	const sorted = [...values].sort((a, b) => a - b);
	const quantile = (fraction: number) => sorted[Math.ceil(fraction * sorted.length) - 1];
	return {
		median: quantile(0.5),
		p95: quantile(0.95),
		min: sorted[0],
		max: sorted[sorted.length - 1],
		samples: sorted.length
	};
}

function describeStatus(status: number): string {
	const reasons = [
		...(status & 1 ? ['unclassified deformation failure'] : []),
		...(status & 2 ? ['fixed-point displacement bound exceeded'] : []),
		...(status & 4 ? ['particle stencil exceeded the grid'] : []),
		...(status & 8 ? ['non-finite or non-positive Jacobian before volume projection'] : []),
		...(status & 16 ? ['non-finite projected velocity gradient'] : []),
		...(status & 32 ? ['non-finite integrated particle kinematics'] : []),
		...(status & 64 ? ['non-finite or non-positive integrated deformation'] : []),
		...(status & 128 ? ['gather stencil exceeded the grid'] : [])
	];
	return reasons.length > 0 ? reasons.join(', ') : `unknown flag ${status}`;
}

function findFirstGuardedParticle(
	values: Float32Array,
	particleCount: number
): {
	index: number;
	step: number;
	volumeRatio: number;
	failureCode: number;
	detail: number;
	x: number;
	y: number;
} | undefined {
	for (let index = 0; index < particleCount; index += 1) {
		const base = index * PARTICLE_VEC4S * 4;
		if (values[base + 22] !== 0) {
			return {
				index,
				step: values[base + 21],
				volumeRatio: values[base + 20],
				failureCode: values[base + 22],
				detail: values[base + 23],
				x: values[base],
				y: values[base + 1]
			};
		}
	}
	return undefined;
}

function alignTo(value: number, alignment: number): number {
	return Math.ceil(value / alignment) * alignment;
}
