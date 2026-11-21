import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { MpmParticle } from '../reference/solver.js';
import { createMpmWebGpuSession } from '../platform/webgpu.js';
import {
	createExperimentalMpmMlsAtomicGpuSolver,
	createMpmMlsGpuSolver,
	MpmMlsGpuNumericalError
} from './solver.js';
import { calculateMpmCflMicrosteps } from './cfl.js';
import {
	NUMERICAL_STATUS_BYTES,
	OBJECT_ID_STRIDE_BYTES,
	PARTICLE_DAMAGE_WORD,
	PARTICLE_FLOATS,
	PARTICLE_MATERIAL_TAG_WORD,
	PARTICLE_STRIDE_BYTES,
	PARTICLE_VOLUME_WORD,
	packMpmMlsGpuParticleTag
} from './layout.js';
import {
	MLS_MPM_COMPUTE_WGSL,
	MLS_MPM_FLUID_PALETTE_RENDER_WGSL,
	MLS_MPM_MULTI_LIQUID_COMPUTE_WGSL,
	MLS_MPM_RENDER_WGSL
} from './shaders.js';
import { MPM_PARTICLE_MARKER_REFERENCE_AREA } from '../materials.js';

vi.mock('../platform/webgpu.js', () => ({
	createMpmWebGpuSession: vi.fn()
}));

beforeEach(() => {
	vi.clearAllMocks();
});

function setupDevice(maxComputeWorkgroupsPerDimension = 65_535) {
	const dispatches: {
		pipeline: string;
		input?: string;
		workgroups: number;
		workgroupsY: number;
	}[] = [];
	const buffers: { label: string; size: number; destroy: ReturnType<typeof vi.fn> }[] = [];
	let mappedBytes: ArrayBuffer | (() => ArrayBuffer) | null = null;
	const pass = {
		setPipeline: vi.fn(),
		setBindGroup: vi.fn(),
		dispatchWorkgroups: vi.fn((workgroups: number, workgroupsY = 1) => {
			const pipeline = pass.setPipeline.mock.lastCall?.[0];
			const bindGroup = pass.setBindGroup.mock.lastCall?.[1];
			const input = bindGroup.entries.find((entry: GPUBindGroupEntry) => entry.binding === 1);
			dispatches.push({
				pipeline: pipeline.label,
				input: input?.resource.buffer.label,
				workgroups,
				workgroupsY
			});
		}),
		end: vi.fn()
	};
	const renderPass = {
		setPipeline: vi.fn(),
		setBindGroup: vi.fn(),
		draw: vi.fn(),
		end: vi.fn()
	};
	const encoder = {
		beginComputePass: vi.fn(() => pass),
		beginRenderPass: vi.fn((_descriptor: GPURenderPassDescriptor) => renderPass),
		copyBufferToBuffer: vi.fn(),
		finish: vi.fn(() => ({}))
	};
	const queue = {
		writeBuffer: vi.fn(),
		submit: vi.fn(),
		onSubmittedWorkDone: vi.fn(async () => {})
	};
	const getCompilationInfo = vi.fn(async () => ({ messages: [] }));
	const canvasSize = { width: 64, height: 32 };
	const context = {
		getCurrentTexture: vi.fn(() => ({ ...canvasSize, createView: vi.fn(() => ({})) }))
	};
	const textures: { label: string; width: number; height: number; destroy: ReturnType<typeof vi.fn> }[] = [];
	const device = {
		limits: {
			maxBufferSize: 256 * 1024 * 1024,
			maxStorageBufferBindingSize: 128 * 1024 * 1024,
			maxUniformBufferBindingSize: 64 * 1024,
			maxComputeWorkgroupsPerDimension,
			maxStorageBuffersPerShaderStage: 8
		},
		lost: new Promise<GPUDeviceLostInfo>(() => {}),
		queue,
		pushErrorScope: vi.fn(),
		popErrorScope: vi.fn(async () => null),
		createShaderModule: vi.fn(() => ({ getCompilationInfo })),
		createComputePipelineAsync: vi.fn(async ({ label }) => ({
			label, getBindGroupLayout: () => ({})
		})),
		createRenderPipelineAsync: vi.fn(async ({ label }) => ({
			label, getBindGroupLayout: () => ({})
		})),
		createBuffer: vi.fn(({ label, size }) => {
			const buffer = {
				label,
				size,
				destroy: vi.fn(),
				mapAsync: vi.fn(async () => {}),
				getMappedRange: vi.fn(() => {
					const bytes =
						typeof mappedBytes === 'function' ? mappedBytes() : mappedBytes;
					return bytes?.slice(0, size) ?? new ArrayBuffer(size);
				}),
				unmap: vi.fn()
			};
			buffers.push(buffer);
			return buffer;
		}),
		createBindGroup: vi.fn((descriptor) => descriptor),
		createCommandEncoder: vi.fn(() => encoder),
		createTexture: vi.fn(({ label, size }) => {
			const texture = {
				label,
				width: size.width,
				height: size.height,
				createView: vi.fn(() => ({ texture: label })),
				destroy: vi.fn()
			};
			textures.push(texture);
			return texture;
		})
	};
	const dispose = vi.fn();
	vi.mocked(createMpmWebGpuSession).mockResolvedValue({
		adapter: {} as GPUAdapter,
		device: device as unknown as GPUDevice,
		context: context as unknown as GPUCanvasContext,
		format: 'bgra8unorm',
		lost: device.lost,
		dispose
	});
	return {
		device,
		encoder,
		pass,
		renderPass,
		canvasSize,
		textures,
		queue,
		dispatches,
		buffers,
		dispose,
		getCompilationInfo,
		setMappedBytes(bytes: ArrayBuffer | (() => ArrayBuffer)) {
			mappedBytes = bytes;
		}
	};
}

/** WGSL sources the fake device compiled, in order: the compute module, then the renderer. */
function compiledShaders(gpu: ReturnType<typeof setupDevice>): string[] {
	const calls = gpu.device.createShaderModule.mock.calls as unknown as [
		GPUShaderModuleDescriptor
	][];
	return calls.map(([descriptor]) => descriptor.code);
}

const CONFIG = {
	grid: { cellsX: 16, cellsY: 8, cellSize: 1 },
	particleMass: 0.1,
	particleVolume: 0.01,
	material: { lambda: 20, mu: 10 },
	capacity: 4
};
const PARTICLE: MpmParticle = {
	position: { x: 8, y: 4 },
	velocity: { x: 0, y: 0 },
	C: { m00: 0, m01: 0, m10: 0, m11: 0 },
	F: { m00: 1, m01: 0, m10: 0, m11: 1 }
};
const WATER_PARTICLE: MpmParticle = {
	...PARTICLE,
	material: { lambda: 8, mu: 0, model: 'water', density: 0.02 },
	volume: 25
};
const OIL_PARTICLE: MpmParticle = {
	...PARTICLE,
	position: { x: 9, y: 4 },
	material: { lambda: 6, mu: 0, model: 'oil', density: 0.016 },
	volume: 25
};
const BONDED_TRIANGLE_PARTICLES: readonly MpmParticle[] = [
	{
		...PARTICLE,
		position: { x: 8, y: 4 },
		objectId: 9,
		bondedTriangleVertex: 0
	},
	{
		...PARTICLE,
		position: { x: 8.6, y: 4 },
		objectId: 9,
		bondedTriangleVertex: 1
	},
	{
		...PARTICLE,
		position: { x: 8.3, y: 4.519615242270663 },
		objectId: 9,
		bondedTriangleVertex: 2
	}
];

function makeBondedTriangleParticles(bodyCount: number): MpmParticle[] {
	return Array.from({ length: bodyCount }, (_, objectIndex) =>
		BONDED_TRIANGLE_PARTICLES.map((particle) => ({
			...particle,
			objectId: 100 + objectIndex
		}))
	).flat();
}

const FRACTURE_PARTICLES: readonly MpmParticle[] = [
	{
		...PARTICLE,
		position: { x: 7, y: 4 },
		objectId: 11
	},
	{
		...PARTICLE,
		position: { x: 8, y: 4 },
		objectId: 11
	}
];
const CANVAS = { getContext() {} } as unknown as HTMLCanvasElement;

describe('float32 deformation integration', () => {
	it('preserves the orientation of a near-singular trial at the reported increment scale', () => {
		const f32 = Math.fround;
		const initial = [
			f32(0.06047571077942848),
			f32(0.17931117117404938),
			f32(0.17301689088344574),
			f32(0.5129971504211426)
		];
		const velocityGradient = [
			f32(0.1195390224456787),
			f32(0.15536771714687347),
			f32(0.040612027049064636),
			f32(0.3162637948989868)
		];
		const rowSum = (first: number, second: number) =>
			f32(f32(Math.abs(first)) + f32(Math.abs(second)));
		const deformationIncrement = Math.max(
			rowSum(velocityGradient[0], velocityGradient[1]),
			rowSum(velocityGradient[2], velocityGradient[3])
		);
		const substeps = Math.max(1, Math.ceil(deformationIncrement / 0.25));
		const substepDt = f32(1 / substeps);
		const update = [
			f32(1 + f32(substepDt * velocityGradient[0])),
			f32(substepDt * velocityGradient[1]),
			f32(substepDt * velocityGradient[2]),
			f32(1 + f32(substepDt * velocityGradient[3]))
		];
		const multiply = (left: number[], right: number[], fused: boolean) => {
			const dot = (a: number, b: number, c: number, d: number) => {
				const secondProduct = f32(c * d);
				return fused ? f32(a * b + secondProduct) : f32(f32(a * b) + secondProduct);
			};
			return [
				dot(left[0], right[0], left[1], right[2]),
				dot(left[0], right[1], left[1], right[3]),
				dot(left[2], right[0], left[3], right[2]),
				dot(left[2], right[1], left[3], right[3])
			];
		};
		const integrate = (fused: boolean) => {
			let result = initial;
			for (let step = 0; step < substeps; step += 1) {
				result = multiply(update, result, fused);
			}
			return result;
		};
		const determinant = (matrix: number[]) =>
			matrix[0] * matrix[3] - matrix[1] * matrix[2];
		const unfusedTrial = integrate(false);
		const fusedTrial = integrate(true);

		expect(deformationIncrement).toBe(0.35687583684921265);
		expect(substeps).toBe(2);
		expect(determinant(initial)).toBeGreaterThan(0);
		expect(determinant(initial)).toBeLessThan(1e-8);
		expect(determinant(unfusedTrial)).toBeLessThanOrEqual(0);
		expect(determinant(fusedTrial)).toBeGreaterThan(0);
		expect(MLS_MPM_COMPUTE_WGSL).toContain(
			'fma(update.x, result.x, update.y * result.z)'
		);
		expect(MLS_MPM_COMPUTE_WGSL).toContain(
			'let secondProductError = fma(matrix.y, matrix.z, -secondProduct);'
		);
		expect(MLS_MPM_COMPUTE_WGSL).toContain(
			'substeps = min(substeps * 2u, maximumSubsteps);'
		);
		expect(MLS_MPM_COMPUTE_WGSL).toContain(
			'const MIN_NEO_HOOKEAN_STRETCH: f32 = 0.05;'
		);
		expect(MLS_MPM_COMPUTE_WGSL).toContain(
			'const MAX_NEO_HOOKEAN_STRETCH: f32 = 20.0;'
		);
		expect(MLS_MPM_COMPUTE_WGSL).toContain('-u0.y');
		expect(MLS_MPM_COMPUTE_WGSL).toContain(
			'updatedF = projectNeoHookeanDeformation(trialF);'
		);
		expect(MLS_MPM_COMPUTE_WGSL).toContain('substeps < maximumSubsteps');
		expect(MLS_MPM_COMPUTE_WGSL).toContain('atomicOr(&stateError[0], ERROR_DEFORMATION);');
	});
});

describe('GPU MLS-MPM batch encoding', () => {
	it('keeps fixed-point P2G opt-in and allocates and disposes its grid scratch', async () => {
		const gpu = setupDevice();
		const solver = await createExperimentalMpmMlsAtomicGpuSolver(CANVAS, [PARTICLE], CONFIG);
		solver.stepBatch(2, 0.001, { x: 0, y: 0 });
		expect(gpu.dispatches.map(({ pipeline }) => pipeline)).toEqual([
			'MLS-MPM clearGridAtomic pipeline',
			...Array.from({ length: 2 }, () => [
				'prepareAndScatterParticles', 'gatherAtomicGrid', 'updateGrid', 'g2p', 'commitParticles'
			].map((name) => `MLS-MPM ${name} pipeline`)).flat()
		]);
		const scratch = gpu.buffers.find(({ label }) => label.includes('fixed-point grid'));
		expect(scratch?.size).toBe(209 * 44);
		const scatter = gpu.device.createBindGroup.mock.calls.find(
			([descriptor]) =>
				descriptor.entries.some((entry: GPUBindGroupEntry) => entry.binding === 29) &&
				descriptor.entries.some((entry: GPUBindGroupEntry) => entry.binding === 14)
		)?.[0];
		expect(scatter?.entries.map((entry: GPUBindGroupEntry) => entry.binding))
			.toEqual([0, 1, 29, 6, 14, 30]);
		solver.dispose();
		expect(scratch?.destroy).toHaveBeenCalledOnce();
		expect(new MpmMlsGpuNumericalError(65536).message).toContain('overflow');
	});

	it('fuses atomic CFL microsteps and rolls back to the failed step input by parity', async () => {
		const gpu = setupDevice();
		const cflBounds = { waveSpeedBound: 25, velocityBound: 1 };
		const solver = await createExperimentalMpmMlsAtomicGpuSolver(
			CANVAS,
			[PARTICLE],
			CONFIG,
			cflBounds
		);
		const plan = calculateMpmCflMicrosteps({
			macroDt: 0.025,
			cellSize: CONFIG.grid.cellSize,
			...cflBounds,
			maxMicrosteps: 6
		});
		expect(plan.stepCount).toBe(3);

		solver.stepCflBatch(1, 0.025, plan, 1, 6, { x: 0, y: 0 });

		expect(gpu.dispatches.map(({ pipeline }) => pipeline)).toEqual(
			[
				'clearGridAtomic',
				'prepareAndScatterParticles',
				'decodeAndUpdateGridInitial',
				'g2pAndScatter',
				'decodeAndUpdateGrid',
				'g2pAndScatter',
				'decodeAndUpdateGrid',
				'g2pFusedFinal',
				'commitFusedProgress',
				'measureParticleSpeedPartials',
				'reduceParticleSpeedPartials'
			].map((name) => `MLS-MPM ${name} pipeline`)
		);
		expect(
			gpu.dispatches
				.filter(({ pipeline }) => /g2p/.test(pipeline))
				.map(({ input }) => input)
		).toEqual(['MLS-MPM particle state A', 'MLS-MPM particle state B', 'MLS-MPM particle state A']);
		const bindGroupDescriptors = gpu.device.createBindGroup.mock.calls.map(([descriptor]) => descriptor);
		const bufferLabel = (descriptor: GPUBindGroupDescriptor, binding: number) =>
			(
				[...descriptor.entries].find((entry) => entry.binding === binding)
					?.resource as GPUBufferBinding | undefined
			)?.buffer.label;
		const hasBinding = (descriptor: GPUBindGroupDescriptor, binding: number) =>
			[...descriptor.entries].some((entry) => entry.binding === binding);
		const decodeGroups = bindGroupDescriptors.filter(
			(descriptor) => hasBinding(descriptor, 31) && hasBinding(descriptor, 7)
		);
		expect(
			decodeGroups.map((descriptor) => [
				bufferLabel(descriptor, 1),
				bufferLabel(descriptor, 29),
				bufferLabel(descriptor, 31)
			])
		).toEqual(
			expect.arrayContaining([
				['MLS-MPM particle state A', 'MLS-MPM experimental fixed-point grid', 'MLS-MPM experimental fixed-point grid (next)'],
				['MLS-MPM particle state B', 'MLS-MPM experimental fixed-point grid (next)', 'MLS-MPM experimental fixed-point grid']
			])
		);
		// G2P at input parity p scatters into the accumulator decoded at parity 1 - p.
		const fusedGroups = bindGroupDescriptors.filter(
			(descriptor) => hasBinding(descriptor, 29) && hasBinding(descriptor, 2)
		);
		expect(
			fusedGroups.map((descriptor) => [bufferLabel(descriptor, 1), bufferLabel(descriptor, 29)])
		).toEqual([
			['MLS-MPM particle state A', 'MLS-MPM experimental fixed-point grid (next)'],
			['MLS-MPM particle state B', 'MLS-MPM experimental fixed-point grid']
		]);

		// Two committed microsteps leave the last valid state in the starting buffer.
		const status = new ArrayBuffer(4 + 4 + 32 + 4);
		const view = new DataView(status);
		view.setFloat32(0, 50, true);
		view.setUint32(4, 2, true);
		view.setUint32(8, 16_384, true);
		view.setUint32(32, 3, true);
		view.setFloat32(16, 50, true);
		view.setFloat32(20, cflBounds.waveSpeedBound, true);
		view.setFloat32(24, 40, true);
		view.setFloat32(28, cflBounds.waveSpeedBound, true);
		gpu.setMappedBytes(status);
		await expect(solver.measureMaximumParticleSpeed()).rejects.toThrow(
			/particle exceeded the enforced CFL/
		);
		solver.render('particles');
		const renderedInput = gpu.renderPass.setBindGroup.mock.lastCall?.[1].entries.find(
			(entry: GPUBindGroupEntry) => entry.binding === 0
		)?.resource.buffer.label;
		expect(renderedInput).toBe('MLS-MPM particle state A');
		for (const entry of ['fn g2pFusedFinal(', 'fn g2pAndScatter(']) {
			const start = MLS_MPM_COMPUTE_WGSL.indexOf(entry);
			const body = MLS_MPM_COMPUTE_WGSL.slice(start, MLS_MPM_COMPUTE_WGSL.indexOf('\n}\n', start));
			// A prior failure must return before G2P's rollback copy can overwrite the valid buffer.
			expect(body.indexOf('atomicLoad(&stateError[0]) != 0u')).toBeGreaterThan(0);
			expect(body.indexOf('atomicLoad(&stateError[0]) != 0u')).toBeLessThan(
				body.indexOf('g2pParticle(')
			);
		}
		solver.dispose();
	});

	it('keeps the unfused fixed-point sequence when fusion is disabled', async () => {
		const gpu = setupDevice();
		const cflBounds = { waveSpeedBound: 25, velocityBound: 1 };
		const solver = await createExperimentalMpmMlsAtomicGpuSolver(
			CANVAS,
			[PARTICLE],
			CONFIG,
			cflBounds,
			{ fusedMicrosteps: false }
		);
		const plan = calculateMpmCflMicrosteps({
			macroDt: 0.025,
			cellSize: CONFIG.grid.cellSize,
			...cflBounds,
			maxMicrosteps: 6
		});
		solver.stepCflBatch(1, 0.025, plan, 1, 6, { x: 0, y: 0 });
		expect(gpu.dispatches.filter(({ pipeline }) => pipeline.includes('commitParticles')))
			.toHaveLength(3);
		expect(gpu.dispatches.some(({ pipeline }) => pipeline.includes('g2pAndScatter'))).toBe(false);
		solver.dispose();
	});

	it('separates liquid pairs once after fused microsteps and packs the experimental correction', async () => {
		const gpu = setupDevice();
		const cflBounds = { waveSpeedBound: 25, velocityBound: 1 };
		const solver = await createExperimentalMpmMlsAtomicGpuSolver(
			CANVAS,
			[PARTICLE],
			CONFIG,
			cflBounds,
			{
				liquidFillRelaxationSeconds: 0.05,
				liquidJSmoothingSeconds: 0.05,
				liquidSeparationDistance: 0.9
			}
		);
		const plan = calculateMpmCflMicrosteps({
			macroDt: 0.025,
			cellSize: CONFIG.grid.cellSize,
			...cflBounds,
			maxMicrosteps: 6
		});
		solver.stepCflBatch(1, 0.025, plan, 1, 6, { x: 0, y: 0 });

		const names = gpu.dispatches.map(({ pipeline }) => pipeline);
		expect(names.slice(names.indexOf('MLS-MPM commitFusedProgress pipeline'))).toEqual(
			[
				'commitFusedProgress',
				'clearSurfaceOccupancy',
				'buildBuckets',
				'separateLiquidParticles',
				'measureParticleSpeedPartials',
				'reduceParticleSpeedPartials'
			].map((name) => `MLS-MPM ${name} pipeline`)
		);
		// Three microsteps end in state B; separation writes state A, which becomes current.
		const inputOf = (name: string) =>
			gpu.dispatches.find(({ pipeline }) => pipeline.includes(name))?.input;
		expect(inputOf('separateLiquidParticles')).toBe('MLS-MPM particle state B');
		expect(inputOf('measureParticleSpeedPartials')).toBe('MLS-MPM particle state A');
		const simulationParameters = gpu.queue.writeBuffer.mock.calls.findLast(
			([buffer, offset, data]) =>
				buffer.label === 'MLS-MPM simulation parameters' &&
				offset === 0 &&
				data instanceof ArrayBuffer
		)?.[2] as ArrayBuffer;
		const correction = new Float32Array(simulationParameters, 144, 4);
		expect(correction[0]).toBeCloseTo(plan.microDt / 0.05, 6);
		expect(correction[1]).toBeCloseTo(0.9, 6);
		// 0.5 of the overlap per 1/120 s, capped at one full pass for this 25 ms batch.
		expect(correction[2]).toBe(1);
		expect(correction[3]).toBeCloseTo(plan.microDt / 0.05, 6);
		expect(new Float32Array(simulationParameters, 160, 1)[0]).toBeCloseTo(0.025, 6);
		await expect(
			createExperimentalMpmMlsAtomicGpuSolver(CANVAS, [PARTICLE], CONFIG, cflBounds, {
				liquidSeparationDistance: 2
			})
		).rejects.toThrow('liquidSeparationDistance');
		solver.dispose();

		const shader = MLS_MPM_COMPUTE_WGSL;
		const fill = shader.slice(shader.indexOf('fn liquidFillCorrection('));
		// Quadrature noise must stay inside the dead band; disabled corrections return exactly 1.
		expect(fill.indexOf('LIQUID_FILL_DEAD_BAND')).toBeGreaterThan(0);
		expect(fill.indexOf('if (!(rate > 0.0)) {\n\t\treturn 1.0;')).toBeGreaterThan(0);
		const separation = shader.slice(shader.indexOf('fn separateLiquidParticles('));
		expect(separation.indexOf('atomicLoad(&stateError[0]) != 0u')).toBeLessThan(
			separation.indexOf('particlesOut[particleIndex] = updated;')
		);
	});

	it('packs the mixed-liquid options and keeps their shader paths opt-in', async () => {
		const gpu = setupDevice();
		const cflBounds = { waveSpeedBound: 25, velocityBound: 1 };
		const solver = await createExperimentalMpmMlsAtomicGpuSolver(
			CANVAS,
			[PARTICLE],
			CONFIG,
			cflBounds,
			{ liquidMixedDensityPhases: true, liquidDriftSeconds: 0.005, liquidContactFill: 0.95 }
		);
		const plan = calculateMpmCflMicrosteps({
			macroDt: 0.025,
			cellSize: CONFIG.grid.cellSize,
			...cflBounds,
			maxMicrosteps: 6
		});
		solver.stepCflBatch(1, 0.025, plan, 1, 6, { x: 0, y: 0 });
		const simulationParameters = gpu.queue.writeBuffer.mock.calls.findLast(
			([buffer, offset, data]) =>
				buffer.label === 'MLS-MPM simulation parameters' &&
				offset === 0 &&
				data instanceof ArrayBuffer
		)?.[2] as ArrayBuffer;
		expect(Array.from(new Float32Array(simulationParameters, 160, 4))).toEqual([
			0.025, 1, 0.005, 0.95
		].map(Math.fround));
		// These options compile the multi-liquid kernels, whose accumulators hold two more
		// int32 words per node for the reference volumes of the two phase fields.
		expect(compiledShaders(gpu)).toEqual([MLS_MPM_MULTI_LIQUID_COMPUTE_WGSL, MLS_MPM_RENDER_WGSL]);
		expect(gpu.buffers.find(({ label }) => label.includes('fixed-point grid'))?.size).toBe(
			209 * 13 * 4
		);
		// No pair separation was requested, so the batch ends without the separation passes.
		expect(
			gpu.dispatches.some(({ pipeline }) => pipeline.includes('separateLiquidParticles'))
		).toBe(false);
		solver.dispose();
		for (const options of [
			{ liquidDriftSeconds: 0.5 },
			{ liquidContactFill: 0.2 },
			{ liquidMixedDensityPhases: 1 as never }
		]) {
			await expect(
				createExperimentalMpmMlsAtomicGpuSolver(CANVAS, [PARTICLE], CONFIG, cflBounds, options)
			).rejects.toThrow('liquidContactFill 0 or within [0.5, 1.5]');
		}

		const shader = MLS_MPM_MULTI_LIQUID_COMPUTE_WGSL;
		// The reference-volume scatter and its J target are both gated on the same flag.
		const scatter = shader.slice(
			shader.indexOf('fn scatterParticleState('),
			shader.indexOf('fn gatherAtomicGrid(')
		);
		expect(scatter).toContain('if (params.liquidSeparation.y > 0.5) {');
		expect(scatter).toContain('select(11u, 12u, model == MODEL_OIL)');
		const smoothing = shader.slice(
			shader.indexOf('fn liquidJSmoothing('),
			shader.indexOf('fn projectLiquidDeformation(')
		);
		expect(smoothing).toContain('var gridDeterminant = restDensity * phaseVolume / phaseMass;');
		expect(smoothing).toContain('gridDeterminant = phaseVolume / phaseReferenceVolume;');
		// J smoothing reads the particle's own phase field, not the water and oil sum.
		expect(shader).toContain('ownPhaseReferenceVolume,\n\t\t\t\ttrialDeterminant,');
		// The drift moves positions only; the stored velocity keeps the grid velocity.
		expect(shader).toContain('updatedPosition = updatedPosition + dt * driftVelocity;');
		expect(shader).not.toContain('velocity = velocity + driftVelocity');
		// Filled-node contact replaces the overlap-driven target and never demands a rebound.
		const contact = shader.slice(
			shader.indexOf('let contactFill = params.liquidSeparation.w;'),
			shader.indexOf('if (relativeNormalVelocity < minimumSeparationVelocity) {')
		);
		expect(contact).toContain('minimumSeparationVelocity = relativeNormalVelocity;');
		expect(contact).toContain('} else if (resolvedInterface && nodeFill >= contactFill) {');
		expect(contact).toContain('max(nodeFill - 1.0, 0.0)');
		// A resolved interface keeps its normal; only dispersed phases pass through each other,
		// along gravity and at a speed that grows with their density contrast.
		expect(contact).toContain(
			'if (\n\t\t\t\t!resolvedInterface &&\n\t\t\t\tdensityContrast * gravityAlignment < -LIQUID_STABLE_ORDER_EPSILON\n\t\t\t) {'
		);
		expect(contact).toContain('normal = sign(densityContrast) * gravity / gravityMagnitude;');
		expect(contact).toContain('LIQUID_DEMIX_CELLS_PER_RELAXATION *\n\t\t\t\t\t\tabs(densityContrast) *');
		expect(shader).toContain('const LIQUID_CONTACT_RESOLVED_GRADIENT: f32 = 0.5;');
		// Inviscid liquids skip the viscous stress.
		expect(shader).toContain('if (material.y > 0.0) {\n\t\t\t\tlet viscous = determinant * material.y;');
		expect(shader).toContain('const ATOMIC_GRID_WORDS: u32 = 13u;');
	});

	it('compiles the multi-liquid kernels only for scenes that ask for them', async () => {
		const compiled = async (create: () => Promise<{ dispose(): void }>) => {
			const gpu = setupDevice();
			(await create()).dispose();
			return compiledShaders(gpu)[0];
		};
		const viscous: MpmParticle = {
			...WATER_PARTICLE,
			material: { lambda: 8, mu: 0, model: 'water', density: 0.02, viscosity: 0.5 }
		};

		// Everything that existed before the multi-liquid options keeps its kernels, including
		// the single-liquid corrections of the SI water lab.
		expect(MLS_MPM_COMPUTE_WGSL).toContain('const ATOMIC_GRID_WORDS: u32 = 11u;');
		for (const text of [
			'liquidSeparation.y',
			'liquidSeparation.z',
			'liquidSeparation.w',
			'waterReferenceVolume',
			'viscous',
			'//#'
		]) {
			expect(MLS_MPM_COMPUTE_WGSL).not.toContain(text);
		}
		expect(MLS_MPM_MULTI_LIQUID_COMPUTE_WGSL).not.toContain('//#');
		expect(await compiled(() => createMpmMlsGpuSolver(CANVAS, [WATER_PARTICLE, OIL_PARTICLE], CONFIG))).toBe(
			MLS_MPM_COMPUTE_WGSL
		);
		expect(
			await compiled(() =>
				createExperimentalMpmMlsAtomicGpuSolver(CANVAS, [WATER_PARTICLE], CONFIG, undefined, {
					liquidFillRelaxationSeconds: 0.05,
					liquidJSmoothingSeconds: 0.05,
					liquidSeparationDistance: 0.9
				})
			)
		).toBe(MLS_MPM_COMPUTE_WGSL);
		// A viscous liquid or any one mixed-liquid option selects the other variant.
		expect(await compiled(() => createMpmMlsGpuSolver(CANVAS, [viscous], CONFIG))).toBe(
			MLS_MPM_MULTI_LIQUID_COMPUTE_WGSL
		);
		for (const options of [
			{ liquidMixedDensityPhases: true },
			{ liquidDriftSeconds: 0.005 },
			{ liquidContactFill: 0.95 }
		]) {
			expect(
				await compiled(() =>
					createExperimentalMpmMlsAtomicGpuSolver(CANVAS, [WATER_PARTICLE], CONFIG, undefined, options)
				)
			).toBe(MLS_MPM_MULTI_LIQUID_COMPUTE_WGSL);
		}

		// The kernels are chosen once, so a viscous liquid cannot join an inviscid solver later.
		setupDevice();
		const solver = await createMpmMlsGpuSolver(CANVAS, [WATER_PARTICLE], CONFIG);
		expect(() => solver.appendParticles([viscous])).toThrow('needs the multi-liquid kernels');
		solver.dispose();
	});

	it('uses one pass with ordered prepare and physics dispatches and correct ping-pong inputs', async () => {
		const gpu = setupDevice();
		const solver = await createMpmMlsGpuSolver(CANVAS, [PARTICLE], CONFIG);
		solver.stepBatch(3, 0.001, { x: 0, y: 0 });

		const names = ['prepareAndBuildBuckets', 'p2g', 'updateGrid', 'g2p', 'commitParticles'];
		expect(gpu.dispatches.map(({ pipeline }) => pipeline)).toEqual(
			[
				'MLS-MPM clearGrid pipeline',
				...Array.from({ length: 3 }, () => names.map((name) => `MLS-MPM ${name} pipeline`)).flat()
			]
		);
		expect(gpu.dispatches.filter(({ pipeline }) => pipeline.includes('prepareAndBuildBuckets')).map(({ input }) => input))
			.toEqual(['MLS-MPM particle state A', 'MLS-MPM particle state B', 'MLS-MPM particle state A']);
		expect(gpu.encoder.beginComputePass).toHaveBeenCalledOnce();
		expect(gpu.pass.end).toHaveBeenCalledOnce();
		expect(gpu.queue.submit).toHaveBeenCalledOnce();

		solver.step(0.001, { x: 0, y: 0 });
		expect(gpu.dispatches.at(17)?.input).toBe('MLS-MPM particle state B');
		expect(MLS_MPM_COMPUTE_WGSL).toContain(
			'let firstEntry = atomicLoad(&bucketHeads[nodeIndex]);'
		);
		expect(MLS_MPM_COMPUTE_WGSL).toContain('clearGridNode(nodeIndex);');
		expect(MLS_MPM_COMPUTE_WGSL).toContain('var entry = firstEntry;');
		solver.dispose();
		expect(gpu.buffers.find(({ label }) => label.includes('prepared affine'))?.size).toBe(64);
		expect(gpu.buffers.some(({ label }) => label.includes('fixed-point grid'))).toBe(false);
		for (const buffer of gpu.buffers) expect(buffer.destroy).toHaveBeenCalledOnce();
		expect(gpu.dispose).toHaveBeenCalledOnce();
	});

	it('runs every complete solver stage for each planned CFL microstep', async () => {
		const gpu = setupDevice();
		const cflBounds = { waveSpeedBound: 25, velocityBound: 1 };
		const solver = await createMpmMlsGpuSolver(CANVAS, [PARTICLE], CONFIG, cflBounds);
		const plan = calculateMpmCflMicrosteps({
			macroDt: 0.025,
			cellSize: CONFIG.grid.cellSize,
			...cflBounds,
			maxMicrosteps: 6
		});
		expect(plan.stepCount).toBe(3);

		solver.stepCflBatch(2, 0.025, plan, 1, 6, { x: 0, y: 0 });

		const stageNames = [
			'prepareAndBuildBuckets',
			'p2g',
			'updateGrid',
			'g2p',
			'commitParticles'
		];
		expect(gpu.dispatches.map(({ pipeline }) => pipeline)).toEqual(
			[
				'MLS-MPM clearGrid pipeline',
				...Array.from({ length: 6 }, () =>
					stageNames.map((name) => `MLS-MPM ${name} pipeline`)
				).flat(),
				'MLS-MPM measureParticleSpeedPartials pipeline',
				'MLS-MPM reduceParticleSpeedPartials pipeline'
			]
		);
		expect(gpu.encoder.beginComputePass).toHaveBeenCalledOnce();
		expect(MLS_MPM_COMPUTE_WGSL).toContain(
			'validateCflParticle(updatedParticle, particleIndex);'
		);
		expect(gpu.queue.submit).toHaveBeenCalledOnce();
		expect(solver.cflBounds).toEqual(cflBounds);
		const simulationParameters = gpu.queue.writeBuffer.mock.calls.findLast(
			([buffer, offset, data]) =>
				buffer.label === 'MLS-MPM simulation parameters' &&
				offset === 0 &&
				data instanceof ArrayBuffer
		)?.[2] as ArrayBuffer | undefined;
		expect(simulationParameters).toBeInstanceOf(ArrayBuffer);
		expect(new DataView(simulationParameters!).getFloat32(44, true)).toBeCloseTo(
			plan.microDt
		);
		expect(new DataView(simulationParameters!).getFloat32(96, true)).toBe(
			cflBounds.waveSpeedBound
		);
		expect(new DataView(simulationParameters!).getFloat32(100, true)).toBeGreaterThan(1);
		expect(new DataView(simulationParameters!).getFloat32(104, true)).toBe(1);
		solver.dispose();
	});

	it('validates CFL bounds after triangle contact and bond passes before commit', async () => {
		const gpu = setupDevice();
		const solver = await createMpmMlsGpuSolver(CANVAS, BONDED_TRIANGLE_PARTICLES, {
			...CONFIG,
			bondRestLength: 0.6
		});
		const bounds = solver.cflBounds!;
		const velocityBound = 0;
		const plan = calculateMpmCflMicrosteps({
			macroDt: 0.001,
			cellSize: CONFIG.grid.cellSize,
			waveSpeedBound: bounds.waveSpeedBound,
			velocityBound,
			maxMicrosteps: 1
		});

		solver.stepCflBatch(1, 0.001, plan, velocityBound, 1, { x: 0, y: 0 });

		expect(gpu.dispatches.map(({ pipeline }) => pipeline)).toEqual(
			[
				'clearGrid',
				'prepareAndBuildBuckets',
				'p2g',
				'buildTriangleFieldCandidates',
				'buildTriangleField',
				'updateGrid',
				'g2p',
				'applyTriangleContactImpulses',
				'solveBondedTriangles',
				'gatherTriangleContactStates',
				'gatherTrianglePairContacts',
				'applyTrianglePairContacts',
				'validateCflParticles',
				'commitParticles',
				'measureParticleSpeedPartials',
				'reduceParticleSpeedPartials'
			].map((name) => `MLS-MPM ${name} pipeline`)
		);
		solver.dispose();
	});

	it('requires derivable material bounds and rejects mismatched plans and multiplied cap overflow', async () => {
		const gpu = setupDevice();
		const powderConfig = {
			...CONFIG,
			material: {
				lambda: 20,
				mu: 10,
				model: 'powder' as const,
				frictionCoefficient: 0.5
			}
		};
		const solverWithoutBounds = await createMpmMlsGpuSolver(
			CANVAS,
			[PARTICLE],
			powderConfig
		);
		expect(solverWithoutBounds.cflBounds).toBeNull();
		const bounds = { waveSpeedBound: 25, velocityBound: 1 };
		const plan = calculateMpmCflMicrosteps({
			macroDt: 0.025,
			cellSize: CONFIG.grid.cellSize,
			...bounds,
			maxMicrosteps: 6
		});

		expect(() =>
			solverWithoutBounds.stepCflBatch(1, 0.025, plan, 1, 6, { x: 0, y: 0 })
		).toThrow(/no safely derived CFL bounds/);
		solverWithoutBounds.dispose();

		const solver = await createMpmMlsGpuSolver(CANVAS, [PARTICLE], CONFIG, bounds);
		expect(() =>
			solver.stepCflBatch(
				1,
				0.025,
				{ ...plan, microDt: plan.microDt / 2 },
				1,
				6,
				{ x: 0, y: 0 }
			)
		).toThrow(/does not match/);
		expect(() =>
			solver.stepCflBatch(2, 0.025, plan, 1, 5, { x: 0, y: 0 })
		).toThrow(/requested microstep count .* exceeds maxMicrosteps/);
		expect(gpu.device.createCommandEncoder).not.toHaveBeenCalled();
		solver.dispose();
	});

	it('rejects a caller velocity bound below the configured initial state', async () => {
		const movingParticle: MpmParticle = {
			...PARTICLE,
			velocity: { x: 2, y: 0 }
		};
		await expect(
			createMpmMlsGpuSolver(CANVAS, [movingParticle], CONFIG, {
				waveSpeedBound: 3,
				velocityBound: 1
			})
		).rejects.toThrow(
			/cflBounds.velocityBound must not be lower than the configured initial-state bound/
		);
		expect(createMpmWebGpuSession).not.toHaveBeenCalled();
	});

	it('rejects a per-batch velocity bound below the last measured maximum', async () => {
		const gpu = setupDevice();
		const movingParticle = { ...PARTICLE, velocity: { x: 2, y: 0 } };
		const solver = await createMpmMlsGpuSolver(CANVAS, [movingParticle], CONFIG);
		const bounds = solver.cflBounds!;
		const velocityBound = 1;
		const plan = calculateMpmCflMicrosteps({
			macroDt: 0.001,
			cellSize: CONFIG.grid.cellSize,
			waveSpeedBound: bounds.waveSpeedBound,
			velocityBound,
			maxMicrosteps: 1
		});

		expect(() =>
			solver.stepCflBatch(1, 0.001, plan, velocityBound, 1, { x: 0, y: 0 })
		).toThrow(/must cover the last submitted GPU maximum-particle envelope/);
		expect(gpu.device.createCommandEncoder).not.toHaveBeenCalled();
		solver.dispose();
	});

	it('requires the explicit drag damping factor to remain dissipative at GPU dt', async () => {
		const gpu = setupDevice();
		const solver = await createMpmMlsGpuSolver(CANVAS, [PARTICLE], CONFIG);
		const selection = {
			particleIndex: 0,
			objectId: 0,
			anchor: PARTICLE.position
		};
		solver.beginDrag(selection, PARTICLE.position, 1);
		const bounds = solver.cflBounds!;
		const plan = calculateMpmCflMicrosteps({
			macroDt: 1,
			cellSize: CONFIG.grid.cellSize,
			waveSpeedBound: bounds.waveSpeedBound,
			velocityBound: bounds.velocityBound,
			maxMicrosteps: 16
		});

		expect(plan.stepCount).toBe(7);
		expect(() =>
			solver.stepCflBatch(
				1,
				1,
				plan,
				bounds.velocityBound,
				16,
				{ x: 0, y: 0 }
			)
		).toThrow(/explicit drag damping update to remain dissipative/);
		expect(gpu.device.createCommandEncoder).not.toHaveBeenCalled();
		solver.dispose();
	});

	it('invalidates the CFL velocity state after a direct non-CFL step', async () => {
		const gpu = setupDevice();
		const solver = await createMpmMlsGpuSolver(CANVAS, [PARTICLE], CONFIG);
		const bounds = solver.cflBounds!;
		const plan = calculateMpmCflMicrosteps({
			macroDt: 0.001,
			cellSize: CONFIG.grid.cellSize,
			waveSpeedBound: bounds.waveSpeedBound,
			velocityBound: bounds.velocityBound,
			maxMicrosteps: 1
		});
		solver.step(0.001, { x: 0, y: 0 });

		expect(() =>
			solver.stepCflBatch(1, 0.001, plan, bounds.velocityBound, 1, { x: 0, y: 0 })
		).toThrow(/invalidated the tracked velocity bound/);
		solver.dispose();
	});

	it('reads a compact speed scalar and numerical status without reading particle buffers', async () => {
		const gpu = setupDevice();
		const solver = await createMpmMlsGpuSolver(CANVAS, [PARTICLE], CONFIG);
		const bounds = solver.cflBounds!;
		const plan = calculateMpmCflMicrosteps({
			macroDt: 0.001,
			cellSize: CONFIG.grid.cellSize,
			waveSpeedBound: bounds.waveSpeedBound,
			velocityBound: 0,
			maxMicrosteps: 1
		});
		solver.stepCflBatch(1, 0.001, plan, 0, 1, { x: 0, y: 0 });
		expect(() =>
			solver.stepCflBatch(1, 0.001, plan, 0, 1, { x: 0, y: 0 })
		).toThrow(/queue measureMaximumParticleSpeed\(\).*before submitting another/);

		await expect(solver.measureMaximumParticleSpeed()).resolves.toEqual({
			maximumSpeed: 0,
			maximumWaveSpeed: 0,
			sequence: 1
		});

		expect(gpu.encoder.copyBufferToBuffer).toHaveBeenCalledTimes(4);
		expect(gpu.encoder.copyBufferToBuffer).toHaveBeenNthCalledWith(
			1,
			expect.objectContaining({ label: 'MLS-MPM CFL maximum-speed scalar' }),
			0,
			expect.objectContaining({ label: 'MLS-MPM compact CFL speed/status readback' }),
			0,
			4
		);
		expect(gpu.encoder.copyBufferToBuffer).toHaveBeenNthCalledWith(
			2,
			expect.objectContaining({ label: 'MLS-MPM CFL committed microstep count' }),
			0,
			expect.objectContaining({ label: 'MLS-MPM compact CFL speed/status readback' }),
			4,
			4
		);
		expect(gpu.encoder.copyBufferToBuffer).toHaveBeenNthCalledWith(
			3,
			expect.objectContaining({ label: 'MLS-MPM numerical status' }),
			0,
			expect.objectContaining({ label: 'MLS-MPM compact CFL speed/status readback' }),
			8,
			32
		);
		expect(gpu.encoder.copyBufferToBuffer).toHaveBeenNthCalledWith(
			4,
			expect.objectContaining({ label: 'MLS-MPM CFL maximum-speed scalar' }),
			4,
			expect.objectContaining({ label: 'MLS-MPM compact CFL speed/status readback' }),
			40,
			4
		);
		expect(
			gpu.encoder.copyBufferToBuffer.mock.calls.some(([source]) =>
				String(source.label).includes('particle state')
			)
		).toBe(false);
		solver.dispose();
	});

	it('surfaces a GPU CFL-bound violation from the compact status readback', async () => {
		const gpu = setupDevice();
		const solver = await createMpmMlsGpuSolver(CANVAS, [PARTICLE], CONFIG);
		const bounds = solver.cflBounds!;
		const velocityBound = 1;
		const plan = calculateMpmCflMicrosteps({
			macroDt: 0.001,
			cellSize: CONFIG.grid.cellSize,
			waveSpeedBound: bounds.waveSpeedBound,
			velocityBound,
			maxMicrosteps: 1
		});
		solver.stepCflBatch(1, 0.001, plan, velocityBound, 1, { x: 0, y: 0 });

		const status = new ArrayBuffer(4 + 4 + 32 + 4);
		const view = new DataView(status);
		view.setFloat32(0, 50, true);
		view.setUint32(4, 0, true);
		view.setUint32(8, 16_384, true);
		view.setUint32(12, 0, true);
		view.setUint32(32, 3, true);
		view.setFloat32(16, 50, true);
		view.setFloat32(20, bounds.waveSpeedBound, true);
		view.setFloat32(24, 40, true);
		view.setFloat32(28, bounds.waveSpeedBound, true);
		gpu.setMappedBytes(status);
		await expect(solver.measureMaximumParticleSpeed()).rejects.toThrow(
			/particle exceeded the enforced CFL wave-speed or velocity bound at particle 0/
		);
		expect(() =>
			solver.stepCflBatch(1, 0.001, plan, velocityBound, 1, { x: 0, y: 0 })
		).toThrow(/failed CFL measurement invalidated the tracked velocity bound/);
		solver.dispose();
	});

	it('recovers a rejected CFL microstep by retrying the remaining duration at finer resolution', async () => {
		const gpu = setupDevice();
		const bounds = { waveSpeedBound: 25, velocityBound: 1 };
		const solver = await createMpmMlsGpuSolver(CANVAS, [PARTICLE], CONFIG, bounds);
		const plan = calculateMpmCflMicrosteps({
			macroDt: 0.001,
			cellSize: CONFIG.grid.cellSize,
			...bounds,
			maxMicrosteps: 8
		});
		let readbackCount = 0;
		gpu.setMappedBytes(() => {
			const snapshot = new ArrayBuffer(4 + 4 + 32 + 4);
			const view = new DataView(snapshot);
			view.setFloat32(0, 50, true);
			const currentReadback = readbackCount++;
			if (currentReadback === 0) {
				view.setUint32(4, 1, true);
				view.setUint32(8, 16_384, true);
				view.setUint32(12, 0, true);
				view.setUint32(32, 3, true);
				view.setFloat32(16, 50, true);
				view.setFloat32(20, bounds.waveSpeedBound, true);
				view.setFloat32(24, 40, true);
				view.setFloat32(28, bounds.waveSpeedBound, true);
			} else if (currentReadback === 1) {
				view.setUint32(4, 2, true);
			} else {
				view.setUint32(4, 1, true);
			}
			return snapshot;
		});

		const measurement = await solver.stepCflBatchAdaptive(
			3,
			0.001,
			plan,
			bounds.velocityBound,
			8,
			{ x: 0, y: 0 }
		);

		expect(measurement).toMatchObject({
			maximumSpeed: 50,
			sequence: 3,
			attemptedMicroStepCount: 7,
			retryCount: 1
		});
		expect(measurement.rejectedAttempts).toMatchObject([
			{
				flags: 16_384,
				completedMicrosteps: 1,
				measuredMaximumSpeed: 50,
				cflDetails: { particleSpeed: 50, velocityLimit: 40 }
			}
		]);
		// A batch with a rejection keeps the recovery bound instead of relaxing it.
		expect(solver.cflBounds?.waveSpeedBound).toBeCloseTo(bounds.waveSpeedBound * 1.25, 5);
		expect(gpu.dispatches.filter(({ pipeline }) => pipeline.includes('commitParticles'))).toHaveLength(
			7
		);
		expect(
			gpu.buffers.find(({ label }) => label === 'MLS-MPM CFL committed microstep count')?.size
		).toBe(Uint32Array.BYTES_PER_ELEMENT);
		expect(gpu.queue.writeBuffer).toHaveBeenCalledWith(
			expect.objectContaining({ label: 'MLS-MPM numerical status' }),
			0,
			expect.any(Uint32Array)
		);
		solver.dispose();
	});

	it('tracks the measured wave speed with headroom after clean CFL batches', async () => {
		const gpu = setupDevice();
		const bounds = { waveSpeedBound: 25, velocityBound: 1 };
		const solver = await createMpmMlsGpuSolver(CANVAS, [PARTICLE], CONFIG, bounds);
		let measuredWaveSpeed = 30;
		gpu.setMappedBytes(() => {
			const snapshot = new ArrayBuffer(4 + 4 + 32 + 4);
			const view = new DataView(snapshot);
			view.setFloat32(0, 0.5, true);
			view.setFloat32(40, measuredWaveSpeed, true);
			return snapshot;
		});
		const stepOnce = () => {
			const plan = calculateMpmCflMicrosteps({
				macroDt: 0.001,
				cellSize: CONFIG.grid.cellSize,
				waveSpeedBound: solver.cflBounds!.waveSpeedBound,
				velocityBound: 1,
				maxMicrosteps: 64
			});
			return solver.stepCflBatchAdaptive(1, 0.001, plan, 1, 64, { x: 0, y: 0 });
		};

		await expect(stepOnce()).resolves.toMatchObject({ maximumWaveSpeed: 30, retryCount: 0 });
		expect(solver.cflBounds?.waveSpeedBound).toBeCloseTo(33, 5);

		measuredWaveSpeed = 10;
		await expect(stepOnce()).resolves.toMatchObject({ maximumWaveSpeed: 10 });
		// Relaxation never drops below the bound certified when the solver was created.
		expect(solver.cflBounds?.waveSpeedBound).toBe(25);
		solver.dispose();
	});

	it('enforces the summed CFL speed rather than separate speed and wave limits', () => {
		const start = MLS_MPM_COMPUTE_WGSL.indexOf('fn validateCflParticle(');
		const end = MLS_MPM_COMPUTE_WGSL.indexOf('fn validateCflParticles(', start);
		const guard = MLS_MPM_COMPUTE_WGSL.slice(start, end);
		expect(guard).toContain('speed + waveSpeed > params.cflBounds.x + params.cflBounds.y');
		expect(guard).not.toContain('speed > params.cflBounds.y');
		expect(guard).not.toMatch(/\|\|\s*waveSpeed > params\.cflBounds\.x/);
		expect(MLS_MPM_COMPUTE_WGSL).toContain('cflMaximumSpeed[1] = cflWaveSpeedReduction[0];');
	});

	it('continues CFL recovery beyond four retries while microstep budget remains', async () => {
		const gpu = setupDevice();
		const bounds = { waveSpeedBound: 25, velocityBound: 1 };
		const solver = await createMpmMlsGpuSolver(CANVAS, [PARTICLE], CONFIG, bounds);
		const plan = calculateMpmCflMicrosteps({
			macroDt: 0.001,
			cellSize: CONFIG.grid.cellSize,
			...bounds,
			maxMicrosteps: 64
		});
		let readbackCount = 0;
		gpu.setMappedBytes(() => {
			const snapshot = new ArrayBuffer(4 + 4 + 32 + 4);
			const view = new DataView(snapshot);
			view.setFloat32(0, 50, true);
			if (readbackCount++ < 5) {
				view.setUint32(8, 16_384, true);
				view.setUint32(32, 3, true);
				view.setFloat32(16, 50, true);
				view.setFloat32(20, bounds.waveSpeedBound, true);
				view.setFloat32(24, 40, true);
				view.setFloat32(28, bounds.waveSpeedBound, true);
			}
			return snapshot;
		});

		const measurement = await solver.stepCflBatchAdaptive(
			1,
			0.001,
			plan,
			bounds.velocityBound,
			64,
			{ x: 0, y: 0 }
		);

		expect(measurement.retryCount).toBe(5);
		expect(measurement.remainingDuration).toBe(0);
		solver.dispose();
	});

	it('returns valid partial progress when the retry budget cannot fit, then resumes the remainder', async () => {
		const gpu = setupDevice();
		const bounds = { waveSpeedBound: 25, velocityBound: 1 };
		const solver = await createMpmMlsGpuSolver(CANVAS, [PARTICLE], CONFIG, bounds);
		const plan = calculateMpmCflMicrosteps({
			macroDt: 0.001,
			cellSize: CONFIG.grid.cellSize,
			...bounds,
			maxMicrosteps: 4
		});
		let readbackCount = 0;
		gpu.setMappedBytes(() => {
			const snapshot = new ArrayBuffer(4 + 4 + 32 + 4);
			const view = new DataView(snapshot);
			const currentReadback = readbackCount++;
			if (currentReadback === 0) {
				view.setFloat32(0, 50, true);
				view.setUint32(4, 1, true);
				view.setUint32(8, 16_384, true);
				view.setUint32(12, 0, true);
				view.setUint32(32, 3, true);
				view.setFloat32(16, 50, true);
				view.setFloat32(20, bounds.waveSpeedBound, true);
				view.setFloat32(24, 40, true);
				view.setFloat32(28, bounds.waveSpeedBound, true);
			} else {
				view.setFloat32(0, 0.5, true);
				view.setUint32(4, 2, true);
			}
			return snapshot;
		});

		const partial = await solver.stepCflBatchAdaptive(
			3,
			0.001,
			plan,
			bounds.velocityBound,
			4,
			{ x: 0, y: 0 }
		);
		expect(partial).toMatchObject({
			maximumSpeed: 50,
			sequence: 1,
			recommendedVelocityBound: 62.5,
			attemptedMicroStepCount: 3,
			retryCount: 0,
			simulatedDuration: 0.001,
			remainingDuration: 0.002
		});
		expect(partial.rejectedAttempts).toMatchObject([
			{ flags: 16_384, attemptedMicrosteps: 3, completedMicrosteps: 1 }
		]);

		const continuationVelocityBound = partial.recommendedVelocityBound;
		const continuationPlan = calculateMpmCflMicrosteps({
			macroDt: 0.001,
			cellSize: CONFIG.grid.cellSize,
			waveSpeedBound: solver.cflBounds!.waveSpeedBound,
			velocityBound: continuationVelocityBound,
			courantLimit: solver.cflBounds!.courantLimit,
			maxMicrosteps: 8
		});
		const continuation = await solver.stepCflBatchAdaptive(
			2,
			0.001,
			continuationPlan,
			continuationVelocityBound,
			8,
			{ x: 0, y: 0 }
		);

		expect(continuation).toMatchObject({
			attemptedMicroStepCount: 2,
			simulatedDuration: 0.002,
			remainingDuration: 0
		});
		expect(gpu.dispatches.filter(({ pipeline }) => pipeline.includes('commitParticles'))).toHaveLength(
			5
		);
		solver.dispose();
	});

	it('dispatches bonded triangle field, reaction, and constraint passes in dependency order', async () => {
		const gpu = setupDevice();
		const solver = await createMpmMlsGpuSolver(CANVAS, BONDED_TRIANGLE_PARTICLES, {
			...CONFIG,
			capacity: 6,
			bondRestLength: 0.6
		});
		solver.step(0.001, { x: 0, y: 0 });

		expect(gpu.dispatches.map(({ pipeline }) => pipeline)).toEqual([
			'MLS-MPM clearGrid pipeline',
			'MLS-MPM prepareAndBuildBuckets pipeline',
			'MLS-MPM p2g pipeline',
			'MLS-MPM buildTriangleFieldCandidates pipeline',
			'MLS-MPM buildTriangleField pipeline',
			'MLS-MPM updateGrid pipeline',
			'MLS-MPM g2p pipeline',
			'MLS-MPM applyTriangleContactImpulses pipeline',
			'MLS-MPM solveBondedTriangles pipeline',
			'MLS-MPM gatherTriangleContactStates pipeline',
			'MLS-MPM gatherTrianglePairContacts pipeline',
			'MLS-MPM applyTrianglePairContacts pipeline',
			'MLS-MPM commitParticles pipeline'
		]);
		expect(gpu.buffers.find(({ label }) => label.includes('triangle contact field'))?.size).toBe(
			209 * 32
		);
		expect(
			gpu.buffers.find(({ label }) => label.includes('triangle field candidate bitset'))?.size
		).toBe(2 * Uint32Array.BYTES_PER_ELEMENT);
		expect(gpu.buffers.find(({ label }) => label.includes('bonded triangle body indices'))?.size).toBe(
			2 * Uint32Array.BYTES_PER_ELEMENT
		);
		expect(gpu.buffers.find(({ label }) => label.includes('triangle-pair contact states'))?.size).toBe(
			2 * 4 * Float32Array.BYTES_PER_ELEMENT
		);
		expect(gpu.buffers.find(({ label }) => label.includes('triangle-pair contact cache'))?.size).toBe(
			2 * 2 * 4 * Float32Array.BYTES_PER_ELEMENT
		);
		solver.dispose();
	});

	it('sizes candidate storage and dispatches from each active bonded-body count', async () => {
		const grid = { cellsX: 220, cellsY: 150, cellSize: 1 };
		const tileCount = 140;

		for (const bodyCount of [1, 31, 32, 33, 200, 512]) {
			const gpu = setupDevice();
			const particles = makeBondedTriangleParticles(bodyCount);
			const solver = await createMpmMlsGpuSolver(CANVAS, particles, {
				...CONFIG,
				grid,
				capacity: bodyCount * 3,
				bondRestLength: 0.6
			});

			solver.step(0.001, { x: 0, y: 0 });

			const wordsPerTile = Math.ceil(bodyCount / 32);
			const candidateWordCount = tileCount * wordsPerTile;
			const contactDispatch = gpu.dispatches.find(
				({ pipeline }) => pipeline === 'MLS-MPM applyTriangleContactImpulses pipeline'
			);
			expect(
				gpu.buffers.find(({ label }) =>
					label.includes('triangle field candidate bitset')
				)?.size
			).toBe(candidateWordCount * Uint32Array.BYTES_PER_ELEMENT);
			expect(
				gpu.dispatches.find(
					({ pipeline }) =>
						pipeline === 'MLS-MPM buildTriangleFieldCandidates pipeline'
				)?.workgroups
			).toBe(Math.ceil(candidateWordCount / 64));
			expect(contactDispatch).toMatchObject({
				workgroups: bodyCount,
				workgroupsY: 1
			});
			solver.dispose();
		}
	});

	it('maps bonded triangle workgroups across the device dimension limit', async () => {
		const bodyCount = 17;
		const gpu = setupDevice(4);
		const particles = makeBondedTriangleParticles(bodyCount);
		const solver = await createMpmMlsGpuSolver(CANVAS, particles, {
			...CONFIG,
			capacity: particles.length,
			bondRestLength: 0.6
		});

		solver.step(0.001, { x: 0, y: 0 });

		expect(
			gpu.dispatches.find(
				({ pipeline }) =>
					pipeline === 'MLS-MPM applyTriangleContactImpulses pipeline'
			)
		).toMatchObject({ workgroups: 4, workgroupsY: 4 });
		solver.dispose();
	});

	it('grows candidate storage and rebinds when cloning crosses a body-word boundary', async () => {
		const initialBodyCount = 32;
		const gpu = setupDevice();
		const solver = await createMpmMlsGpuSolver(
			CANVAS,
			makeBondedTriangleParticles(initialBodyCount),
			{
				...CONFIG,
				grid: { cellsX: 220, cellsY: 150, cellSize: 1 },
				capacity: (initialBodyCount + 1) * 3,
				bondRestLength: 0.6
			}
		);

		solver.step(0.001, { x: 0, y: 0 });
		expect(
			gpu.buffers.find(({ label }) => label.includes('triangle field candidate bitset'))?.size
		).toBe(140 * Uint32Array.BYTES_PER_ELEMENT);
		expect(
			solver.clone(
				{
					particleIndex: 0,
					objectId: 100,
					anchor: BONDED_TRIANGLE_PARTICLES[0].position
				},
				{ x: 0.1, y: 0 }
			)
		).toBe(true);

		const candidateBuffers = gpu.buffers.filter(({ label }) =>
			label.includes('triangle field candidate bitset')
		);
		expect(candidateBuffers.map(({ size }) => size)).toEqual([
			140 * Uint32Array.BYTES_PER_ELEMENT,
			140 * 2 * Uint32Array.BYTES_PER_ELEMENT
		]);

		gpu.dispatches.length = 0;
		solver.step(0.001, { x: 0, y: 0 });
		expect(
			gpu.dispatches.find(
				({ pipeline }) =>
					pipeline === 'MLS-MPM buildTriangleFieldCandidates pipeline'
			)?.workgroups
		).toBe(Math.ceil((140 * 2) / 64));
		type CandidateBindingGroup = {
			readonly entries: readonly {
				readonly binding: number;
				readonly resource: { readonly buffer: unknown };
			}[];
		};
		const candidateBindingCalls = gpu.pass.setBindGroup.mock
			.calls as unknown as readonly (readonly [number, CandidateBindingGroup])[];
		const boundCandidateBuffers = candidateBindingCalls.flatMap(([, bindGroup]) =>
			bindGroup.entries
				.filter(({ binding }) => binding === 28)
				.map(({ resource }) => resource.buffer)
		);
		expect(boundCandidateBuffers.slice(-2)).toEqual([
			candidateBuffers[1],
			candidateBuffers[1]
		]);
		solver.dispose();
	});

	it('falls back to a full field scan above the explicit spatial-candidate body limit', async () => {
		const bodyCount = 513;
		const particles = makeBondedTriangleParticles(bodyCount);
		const gpu = setupDevice();
		const solver = await createMpmMlsGpuSolver(CANVAS, particles, {
			...CONFIG,
			capacity: particles.length,
			bondRestLength: 0.6
		});

		solver.step(0.001, { x: 0, y: 0 });

		expect(
			gpu.dispatches.some(
				({ pipeline }) => pipeline === 'MLS-MPM buildTriangleFieldCandidates pipeline'
			)
		).toBe(false);
		expect(
			gpu.dispatches.some(
				({ pipeline }) => pipeline === 'MLS-MPM buildTriangleField pipeline'
			)
		).toBe(true);
		solver.dispose();
	});

	it('shares triangle geometry per workgroup and scans conservative field candidates in body order', () => {
		const candidateStart = MLS_MPM_COMPUTE_WGSL.indexOf(
			'fn buildTriangleFieldCandidates('
		);
		const fieldStart = MLS_MPM_COMPUTE_WGSL.indexOf('fn buildTriangleField(');
		const fieldEnd = MLS_MPM_COMPUTE_WGSL.indexOf('\nfn applyWallCushion(', fieldStart);
		const candidateShader = MLS_MPM_COMPUTE_WGSL.slice(candidateStart, fieldStart);
		const fieldShader = MLS_MPM_COMPUTE_WGSL.slice(fieldStart, fieldEnd);
		const publishBarrier = fieldShader.indexOf('workgroupBarrier();');
		const candidateScan = fieldShader.indexOf(
			'while (candidateWord != 0u && !failed)'
		);
		const candidateIndexExtraction = fieldShader.indexOf(
			'countTrailingZeros(candidateWord)'
		);
		const candidateMaskClear = fieldShader.indexOf(
			'candidateWord = candidateWord & (candidateWord - 1u);'
		);
		const nodeAabbTest = fieldShader.indexOf(
			'if (dot(outside, outside) > params.bonding.z * params.bonding.z)'
		);
		const reuseBarrier = fieldShader.indexOf(
			'workgroupBarrier();',
			publishBarrier + 1
		);

		expect(candidateStart).toBeGreaterThanOrEqual(0);
		expect(fieldStart).toBeGreaterThanOrEqual(0);
		expect(fieldEnd).toBeGreaterThan(fieldStart);
		expect(MLS_MPM_COMPUTE_WGSL).toContain(
			'const TRIANGLE_FIELD_CANDIDATE_BODY_LIMIT: u32 = 512u;'
		);
		expect(candidateShader).toContain('let candidateBodyCount = min(');
		expect(candidateShader).toContain('let candidateWordsPerTile =');
		expect(candidateShader).toContain('outputIndex / candidateWordsPerTile');
		expect(candidateShader).toContain('outputIndex % candidateWordsPerTile');
		expect(candidateShader).toContain(
			'dot(outside, outside) <= params.bonding.z * params.bonding.z'
		);
		expect(candidateShader).toContain(
			'triangleFieldCandidates[outputIndex] = candidateWord;'
		);
		expect(MLS_MPM_COMPUTE_WGSL).toContain(
			'var<workgroup> triangleFieldBodyCache: array<TriangleFieldBody, 64>;'
		);
		expect(fieldShader).toContain(
			'@builtin(local_invocation_index) localIndex: u32'
		);
		expect(fieldShader).toContain('let cachedBodyIndex = bodyChunkStart + localIndex;');
		expect(fieldShader).toContain('triangleFieldBodyCache[localIndex] = TriangleFieldBody(');
		expect(publishBarrier).toBeGreaterThanOrEqual(0);
		expect(candidateScan).toBeGreaterThan(publishBarrier);
		expect(candidateIndexExtraction).toBeGreaterThan(candidateScan);
		expect(candidateMaskClear).toBeGreaterThan(candidateIndexExtraction);
		expect(nodeAabbTest).toBeGreaterThan(candidateMaskClear);
		expect(reuseBarrier).toBeGreaterThan(candidateScan);
		expect(fieldShader).toContain('let bodyIndex = bodyChunkStart + bodyOffset;');
		expect(fieldShader).toContain('if (bodyIndex >= params.counts.w) {');
		expect(fieldShader).toContain(
			'if (params.counts.w <= TRIANGLE_FIELD_CANDIDATE_BODY_LIMIT) {'
		);
		expect(fieldShader).toContain('candidateTileIndex * candidateWordsPerTile +');
		expect(fieldShader).toContain(
			'if (bodyChunkStart + TRIANGLE_FIELD_CANDIDATE_BODY_WORD_BITS < params.counts.w) {'
		);
		expect(fieldShader).toContain('var candidateWord0 = 0xffffffffu;');
		expect(fieldShader).toContain('var candidateWord1 = 0xffffffffu;');
		expect(fieldShader).toContain('triangleDistanceSample(');
		expect(fieldShader).toContain('if (sample.signedDistance < bestDistance) {');
	});

	it('dispatches pair contact gathering across the full bounded body-pair grid', async () => {
		const bodyCount = 9;
		const particles = Array.from({ length: bodyCount }, (_, objectIndex) =>
			BONDED_TRIANGLE_PARTICLES.map((particle) => ({
				...particle,
				objectId: 100 + objectIndex
			}))
		).flat();
		const gpu = setupDevice();
		const solver = await createMpmMlsGpuSolver(CANVAS, particles, {
			...CONFIG,
			capacity: particles.length,
			bondRestLength: 0.6
		});

		solver.step(0.001, { x: 0, y: 0 });

		expect(
			gpu.dispatches.find(
				({ pipeline }) => pipeline === 'MLS-MPM gatherTrianglePairContacts pipeline'
			)
		).toMatchObject({
			workgroups: Math.ceil((bodyCount * bodyCount) / 64)
		});
		expect(MLS_MPM_COMPUTE_WGSL).toContain(
			'if (pairIndex >= bodyCount * bodyCount) {'
		);
		expect(MLS_MPM_COMPUTE_WGSL).toContain(
			'let bodyIndex = pairIndex / bodyCount;'
		);
		expect(MLS_MPM_COMPUTE_WGSL).toContain(
			'let otherIndex = pairIndex % bodyCount;'
		);
		expect(MLS_MPM_COMPUTE_WGSL).toContain('bodyIndex >= otherIndex');
		solver.dispose();
	});

	it('traverses exact cached contacts in order and skips zero-degree pair scans', () => {
		const applyStart = MLS_MPM_COMPUTE_WGSL.indexOf(
			'fn applyTrianglePairContacts('
		);
		const applyEnd = MLS_MPM_COMPUTE_WGSL.indexOf('\n@compute', applyStart);
		const applyShader = MLS_MPM_COMPUTE_WGSL.slice(applyStart, applyEnd);
		const ownBodyValidation = applyShader.indexOf(
			'bondedTriangleVertexMarker(particlesOut[bodyStart]) != 1u'
		);
		const zeroDegreeFastPath = applyShader.indexOf(
			'if (bodyContactCount == 0u) {'
		);
		const candidateMaskLoop = applyShader.indexOf(
			'candidateWord == 0u'
		);
		const candidateIndexExtraction = applyShader.indexOf(
			'countTrailingZeros(candidateWord)'
		);
		const uncachedFallback = applyShader.indexOf(
			'fallbackIndex >= params.counts.w'
		);
		const cachedNonContact = applyShader.indexOf(
			'if (cachedContact.z <= 0.0) {'
		);
		const peerBodyValidation = applyShader.indexOf(
			'let otherStart = bondedBodyStarts[otherIndex];'
		);

		expect(applyStart).toBeGreaterThanOrEqual(0);
		expect(applyEnd).toBeGreaterThan(applyStart);
		expect(ownBodyValidation).toBeGreaterThanOrEqual(0);
		expect(zeroDegreeFastPath).toBeGreaterThan(ownBodyValidation);
		expect(candidateMaskLoop).toBeGreaterThan(zeroDegreeFastPath);
		expect(candidateIndexExtraction).toBeGreaterThan(candidateMaskLoop);
		expect(uncachedFallback).toBeGreaterThan(candidateIndexExtraction);
		expect(cachedNonContact).toBeGreaterThanOrEqual(0);
		expect(peerBodyValidation).toBeGreaterThan(cachedNonContact);
		expect(applyShader).toContain(
			'candidateWord = candidateWord & (candidateWord - 1u);'
		);
		expect(applyShader).toContain('contactDegree == 0u');
		expect(MLS_MPM_COMPUTE_WGSL).toContain(
			'trianglePairContactCandidates[bodyIndex * candidateWordCount + wordIndex]'
		);
		expect(MLS_MPM_COMPUTE_WGSL).toContain(
			'trianglePairContactCandidates[bodyCandidateWord]'
		);
		expect(applyShader).toContain(
			'if (particleObjectIds[otherStart] == objectId) {'
		);
		expect(applyShader).toContain('!finiteVec2(particles[vertex].position)');
		expect(applyShader).toContain('confineAxis(');
	});

	describe('GPU MLS-MPM free-surface rendering', () => {
		it('draws bonded pebble bodies as filled triangles with visible outlines', async () => {
			const gpu = setupDevice();
			const solver = await createMpmMlsGpuSolver(
				CANVAS,
				BONDED_TRIANGLE_PARTICLES,
				{ ...CONFIG, bondRestLength: 0.6 }
			);

			solver.render('particles');

			expect(
				gpu.renderPass.setPipeline.mock.calls.map(([pipeline]) => pipeline.label)
			).toEqual([
				'MLS-MPM particle render pipeline',
				'MLS-MPM pebble triangle render pipeline'
			]);
			expect(gpu.renderPass.draw.mock.calls).toEqual([
				[6, BONDED_TRIANGLE_PARTICLES.length],
				[3, 1]
			]);
			expect(MLS_MPM_RENDER_WGSL).toContain(
				'let start = bondedBodyStarts[instanceIndex]'
			);
			expect(MLS_MPM_RENDER_WGSL).toContain(
				'fn pebbleFragmentMain(input: PebbleVertexOutput)'
			);
			expect(MLS_MPM_RENDER_WGSL).toContain('fwidth(edgeDistance)');

			gpu.renderPass.setPipeline.mockClear();
			gpu.renderPass.draw.mockClear();
			solver.render('surface');

			expect(
				gpu.renderPass.setPipeline.mock.calls.map(([pipeline]) => pipeline.label)
			).toEqual([
				'MLS-MPM water/oil surface render pipeline',
				'MLS-MPM particle render pipeline',
				'MLS-MPM pebble triangle render pipeline'
			]);
			expect(gpu.renderPass.draw.mock.calls).toEqual([
				[3, 1],
				[6, BONDED_TRIANGLE_PARTICLES.length],
				[3, 1]
			]);
			solver.dispose();
		});

		it('updates live bucket counts after GPU-side clones', async () => {
			const gpu = setupDevice();
			const solver = await createMpmMlsGpuSolver(CANVAS, [PARTICLE], CONFIG);
			expect(
				solver.clone(
					{ particleIndex: 0, objectId: 0, anchor: PARTICLE.position },
					{ x: 0.1, y: 0 }
				)
			).toBe(true);
			expect(gpu.queue.writeBuffer).toHaveBeenLastCalledWith(
				expect.objectContaining({ label: 'MLS-MPM simulation parameters' }),
				16,
				new Uint32Array([2, 209, 18, 0])
			);

			gpu.dispatches.length = 0;
			solver.render('surface');
			expect(gpu.dispatches.find(({ pipeline }) => pipeline === 'MLS-MPM buildBuckets pipeline'))
				.toMatchObject({ input: 'MLS-MPM particle state A', workgroups: 1 });
			solver.dispose();
		});

		it('gathers water and oil from the final batch buffer before drawing surfaces without liquid markers', async () => {
			const gpu = setupDevice();
			const solver = await createMpmMlsGpuSolver(
				CANVAS,
				[WATER_PARTICLE, OIL_PARTICLE],
				CONFIG
			);
			expect(gpu.getCompilationInfo).toHaveBeenCalledTimes(2);
			solver.stepBatch(1, 0.001, { x: 0, y: 0 });

			const physicsBucket = gpu.dispatches.find(
				({ pipeline }) => pipeline === 'MLS-MPM prepareAndBuildBuckets pipeline'
			);
			expect(physicsBucket?.input).toBe('MLS-MPM particle state A');

			gpu.dispatches.length = 0;
			solver.render('surface');

			expect(gpu.dispatches.map(({ pipeline, input }) => [pipeline, input])).toEqual([
				['MLS-MPM clearSurfaceOccupancy pipeline', undefined],
				['MLS-MPM buildBuckets pipeline', 'MLS-MPM particle state B'],
				['MLS-MPM gatherSurfaceOccupancy pipeline', 'MLS-MPM particle state B']
			]);
			expect(gpu.renderPass.setPipeline.mock.calls.map(([pipeline]) => pipeline.label)).toEqual([
				'MLS-MPM water/oil surface render pipeline',
				'MLS-MPM particle render pipeline'
			]);
			expect(gpu.renderPass.draw.mock.calls).toEqual([
				[3, 1],
				[6, 2]
			]);

			gpu.dispatches.length = 0;
			gpu.renderPass.draw.mockClear();
			solver.render('particles');
			expect(gpu.dispatches).toEqual([]);
			expect(gpu.renderPass.draw.mock.calls).toEqual([[6, 2]]);
			expect(() => solver.render('unsupported' as 'surface')).toThrow(/render mode/);
			solver.dispose();
		});

		it('splats liquid particles into a canvas-sized density target before compositing', async () => {
			const gpu = setupDevice();
			const solver = await createMpmMlsGpuSolver(
				CANVAS,
				[WATER_PARTICLE, OIL_PARTICLE],
				CONFIG
			);
			solver.stepBatch(1, 0.001, { x: 0, y: 0 });
			gpu.dispatches.length = 0;
			solver.render('fluid');

			expect(gpu.dispatches).toEqual([]);
			expect(gpu.encoder.beginRenderPass).toHaveBeenCalledTimes(2);
			const splatDescriptor = gpu.encoder.beginRenderPass.mock.calls[0]?.[0];
			expect(splatDescriptor && [...splatDescriptor.colorAttachments][0]).toMatchObject({
				view: { texture: 'MLS-MPM fluid density target' },
				clearValue: { r: 0, g: 0, b: 0, a: 0 }
			});
			expect(gpu.renderPass.setPipeline.mock.calls.map(([pipeline]) => pipeline.label)).toEqual([
				'MLS-MPM fluid density splat pipeline',
				'MLS-MPM fluid surface composite pipeline',
				'MLS-MPM particle render pipeline'
			]);
			expect(gpu.renderPass.draw.mock.calls).toEqual([[6, 8], [3, 1], [6, 2]]);
			const splatGroup = gpu.renderPass.setBindGroup.mock.calls[0][1];
			expect(
				splatGroup.entries.find((entry: GPUBindGroupEntry) => entry.binding === 0)
					?.resource.buffer.label
			).toBe('MLS-MPM particle state B');
			expect(gpu.textures).toHaveLength(1);
			expect(gpu.textures[0]).toMatchObject({ width: 64, height: 32 });
			const renderParameters = gpu.queue.writeBuffer.mock.calls.findLast(
				([buffer]) => buffer.label === 'MLS-MPM render parameters'
			)?.[2] as Float32Array;
			// Liquid markers stay hidden; the splat kernel spans two reference spacings.
			expect(renderParameters[3]).toBe(1);
			expect(renderParameters[5]).toBeCloseTo(
				2 * Math.sqrt(MPM_PARTICLE_MARKER_REFERENCE_AREA),
				5
			);
			// Without a palette the renderer, its parameters and its bindings are the two-colour ones.
			expect(renderParameters.byteLength).toBe(32);
			expect(gpu.buffers.find(({ label }) => label === 'MLS-MPM render parameters')?.size).toBe(32);
			expect(compiledShaders(gpu)[1]).toBe(MLS_MPM_RENDER_WGSL);
			const compositeGroup = gpu.renderPass.setBindGroup.mock.calls[1][1];
			expect(
				compositeGroup.entries.map((entry: GPUBindGroupEntry) => entry.binding)
			).toEqual([5]);

			solver.render('fluid');
			expect(gpu.textures).toHaveLength(1);
			gpu.canvasSize.width = 128;
			solver.render('fluid');
			expect(gpu.textures).toHaveLength(2);
			expect(gpu.textures[0].destroy).toHaveBeenCalledOnce();
			solver.dispose();
			expect(gpu.textures[1].destroy).toHaveBeenCalledOnce();
		});

		it('colours up to three liquids by palette with its own renderer variant', async () => {
			const gpu = setupDevice();
			const solver = await createMpmMlsGpuSolver(CANVAS, [WATER_PARTICLE, OIL_PARTICLE], {
				...CONFIG,
				fluidPalette: [
					{ material: OIL_PARTICLE.material!, color: [1, 0.5, 0] },
					{ material: WATER_PARTICLE.material!, color: [0, 0.25, 1] }
				]
			});
			solver.stepBatch(1, 0.001, { x: 0, y: 0 });
			solver.render('fluid');

			expect(compiledShaders(gpu)).toEqual([
				MLS_MPM_COMPUTE_WGSL,
				MLS_MPM_FLUID_PALETTE_RENDER_WGSL
			]);
			expect(gpu.buffers.find(({ label }) => label === 'MLS-MPM render parameters')?.size).toBe(96);
			const renderParameterBytes = gpu.queue.writeBuffer.mock.calls.findLast(
				([buffer]) => buffer.label === 'MLS-MPM render parameters'
			)?.[2] as ArrayBuffer;
			expect(renderParameterBytes.byteLength).toBe(96);
			// Channel colours with an "owned" flag, then the material-table index of each owner:
			// the table holds the default solid, then water and oil in particle order.
			expect([...new Float32Array(renderParameterBytes, 32, 12)]).toEqual([
				1, 0.5, 0, 1,
				0, 0.25, 1, 1,
				0, 0, 0, 0
			]);
			expect([...new Uint32Array(renderParameterBytes, 80, 4)]).toEqual([
				2, 1, 0xffff_ffff, 0xffff_ffff
			]);
			// The palette composite reads the render parameters next to the density target.
			const compositeGroup = gpu.renderPass.setBindGroup.mock.calls[1][1];
			expect(
				compositeGroup.entries.map((entry: GPUBindGroupEntry) => entry.binding)
			).toEqual([1, 5]);
			solver.dispose();
		});
	});

	it('skips zero-workgroup particle dispatches while updating the empty grid', async () => {
		const gpu = setupDevice();
		const solver = await createMpmMlsGpuSolver(CANVAS, [], { ...CONFIG, capacity: undefined });
		solver.stepBatch(2, 0.001, { x: 0, y: 0 });
		expect(gpu.dispatches.map(({ pipeline, workgroups }) => [pipeline, workgroups])).toEqual(
			[
				['MLS-MPM clearGrid pipeline', 4],
				...Array.from({ length: 2 }, () => [
					['MLS-MPM p2g pipeline', 4],
					['MLS-MPM updateGrid pipeline', 4]
				]).flat()
			]
		);
		expect(gpu.buffers.find(({ label }) => label.includes('prepared affine'))?.size).toBe(16);
		solver.dispose();
	});

	it('rejects invalid batches before encoding and does not advance buffers after a failed submit', async () => {
		const gpu = setupDevice();
		const solver = await createMpmMlsGpuSolver(CANVAS, [PARTICLE], CONFIG);
		expect(() => solver.stepBatch(0, 0.001, { x: 0, y: 0 })).toThrow(/stepCount/);
		expect(() => solver.stepBatch(1, 0, { x: 0, y: 0 })).toThrow(/dt/);
		expect(gpu.device.createCommandEncoder).not.toHaveBeenCalled();

		gpu.queue.submit.mockImplementationOnce(() => { throw new Error('submit failure'); });
		expect(() => solver.stepBatch(3, 0.001, { x: 0, y: 0 })).toThrow(/encode or submit/);
		gpu.dispatches.length = 0;
		solver.step(0.001, { x: 0, y: 0 });
		expect(gpu.dispatches[1].input).toBe('MLS-MPM particle state A');
		solver.dispose();
	});

	it('keeps cloning in its own compute pass after a simulation batch', async () => {
		const gpu = setupDevice();
		const solver = await createMpmMlsGpuSolver(CANVAS, [PARTICLE], CONFIG);
		solver.stepBatch(2, 0.001, { x: 0, y: 0 });
		expect(solver.clone(
			{ particleIndex: 0, objectId: 0, anchor: PARTICLE.position },
			{ x: 0.1, y: 0 }
		)).toBe(true);
		expect(solver.particleCount).toBe(2);
		expect(gpu.dispatches.at(-1)?.pipeline).toBe('MLS-MPM cloneObject pipeline');
		expect(gpu.encoder.beginComputePass).toHaveBeenCalledTimes(2);
		expect(gpu.pass.end).toHaveBeenCalledTimes(2);
		solver.dispose();
	});

	it('appends only validated particles within reserved bounds and reports capacity outcomes', async () => {
		const gpu = setupDevice();
		const solver = await createMpmMlsGpuSolver(
			CANVAS,
			[WATER_PARTICLE, OIL_PARTICLE],
			{ ...CONFIG, capacity: 4 }
		);
		const writesBeforeInvalidBatch = gpu.queue.writeBuffer.mock.calls.length;
		const invalid = solver.appendParticles([
			{ ...PARTICLE, position: { x: CONFIG.grid.cellsX + 1, y: 4 } }
		]);
		expect(invalid).toMatchObject({
			requested: 1,
			accepted: 0,
			refused: 1,
			dropped: 0,
			activeParticleCount: 2
		});
		expect(gpu.queue.writeBuffer.mock.calls).toHaveLength(writesBeforeInvalidBatch);

		const appended = solver.appendParticles([
			{ ...PARTICLE, position: { x: 10, y: 4 }, velocity: { x: 3, y: 4 } },
			{ ...PARTICLE, position: { x: 11, y: 4 } },
			{ ...PARTICLE, position: { x: 12, y: 4 } }
		]);

		expect(appended).toMatchObject({
			requested: 3,
			accepted: 2,
			refused: 0,
			dropped: 1,
			activeParticleCount: 4,
			allocatedParticleCount: 4,
			capacity: 4
		});
		expect(appended.velocityBound).toBeCloseTo(5, 4);
		const stateWrites = gpu.queue.writeBuffer.mock.calls.filter(([buffer, offset]) =>
			String(buffer.label).includes('particle state') &&
			offset === 2 * PARTICLE_STRIDE_BYTES
		);
		expect(stateWrites).toHaveLength(2);
		for (const [buffer, offset, data] of stateWrites) {
			expect(offset).toBe(2 * PARTICLE_STRIDE_BYTES);
			expect(offset + data.byteLength).toBeLessThanOrEqual(buffer.size);
			expect(data.byteLength).toBe(2 * PARTICLE_STRIDE_BYTES);
		}

		const writesBeforeFullCapacityAttempt = gpu.queue.writeBuffer.mock.calls.length;
		const full = solver.appendParticles([{ ...PARTICLE, position: { x: 13, y: 4 } }]);
		expect(full).toMatchObject({
			requested: 1,
			accepted: 0,
			refused: 0,
			dropped: 1,
			activeParticleCount: 4,
			allocatedParticleCount: 4,
			capacity: 4
		});
		expect(gpu.queue.writeBuffer.mock.calls).toHaveLength(writesBeforeFullCapacityAttempt);
		solver.dispose();
	});

	it('grows the shared material table when an appended particle adds a new material', async () => {
		const gpu = setupDevice();
		const solver = await createMpmMlsGpuSolver(CANVAS, [PARTICLE], CONFIG);
		const materialBuffersBefore = gpu.buffers.filter(({ label }) =>
			label.includes('shared material parameters')
		);
		expect(materialBuffersBefore.map(({ size }) => size)).toEqual([16]);

		const appended = solver.appendParticles([
			{
				...PARTICLE,
				position: { x: 9, y: 4 },
				material: {
					lambda: 30,
					mu: 12,
					model: 'neo-hookean'
				}
			}
		]);
		expect(appended).toMatchObject({ accepted: 1, activeParticleCount: 2 });

		const materialBuffersAfter = gpu.buffers.filter(({ label }) =>
			label.includes('shared material parameters') ||
			label.includes('expanded shared material parameters')
		);
		expect(materialBuffersAfter.map(({ size }) => size)).toEqual([16, 32]);
		const originalBuffer = materialBuffersAfter[0];
		const expandedBuffer = materialBuffersAfter[1];
		expect(originalBuffer.destroy).not.toHaveBeenCalled();
		const tableWrite = gpu.queue.writeBuffer.mock.calls.find(
			([buffer]) => buffer === expandedBuffer
		);
		expect(tableWrite?.[1]).toBe(0);
		expect(Array.from(tableWrite?.[2] as Float32Array)).toEqual([
			20, 10, 0, 0,
			30, 12, 0, 0
		]);
		expect(
			gpu.device.createBindGroup.mock.calls.some(([descriptor]) =>
				descriptor.entries.some(
					(entry: GPUBindGroupEntry) =>
						entry.binding === 30 &&
						'buffer' in entry.resource &&
						entry.resource.buffer.label === expandedBuffer.label
				)
			)
		).toBe(true);
		gpu.pass.setBindGroup.mockClear();
		solver.step(0.001, { x: 0, y: 0 });
		expect(
			gpu.pass.setBindGroup.mock.calls.some(([, group]) =>
				group.entries.some(
					(entry: GPUBindGroupEntry) =>
						entry.binding === 30 &&
						'buffer' in entry.resource &&
						entry.resource.buffer.label === expandedBuffer.label
				)
			)
		).toBe(true);

		const tableWritesBeforeRepeat = gpu.queue.writeBuffer.mock.calls.filter(
			([buffer]) => String(buffer.label).includes('material parameters')
		).length;
		const repeatedMaterial = solver.appendParticles([
			{
				...PARTICLE,
				position: { x: 10, y: 4 },
				material: {
					lambda: 30,
					mu: 12,
					model: 'neo-hookean'
				}
			}
		]);
		expect(repeatedMaterial.accepted).toBe(1);
		expect(
			gpu.queue.writeBuffer.mock.calls.filter(([buffer]) =>
				String(buffer.label).includes('material parameters')
			)
		).toHaveLength(tableWritesBeforeRepeat);

		solver.dispose();
		expect(originalBuffer.destroy).toHaveBeenCalledOnce();
		expect(expandedBuffer.destroy).toHaveBeenCalledOnce();
	});

	it('reconstructs shared material and default particle volume from packed readback state', async () => {
		const gpu = setupDevice();
		const solver = await createMpmMlsGpuSolver(
			CANVAS,
			[{ ...PARTICLE, damage: 0.25 }, WATER_PARTICLE],
			CONFIG
		);
		const particleStateBytes = 2 * PARTICLE_STRIDE_BYTES;
		const objectIdOffset = particleStateBytes;
		const statusOffset = objectIdOffset + 2 * OBJECT_ID_STRIDE_BYTES;
		const readbackBytes =
			CONFIG.capacity * PARTICLE_STRIDE_BYTES +
			CONFIG.capacity * OBJECT_ID_STRIDE_BYTES +
			NUMERICAL_STATUS_BYTES;
		const snapshot = new ArrayBuffer(readbackBytes);
		const values = new Float32Array(snapshot, 0, 2 * PARTICLE_FLOATS);
		const words = new Uint32Array(snapshot, 0, 2 * PARTICLE_FLOATS);
		for (const offset of [0, PARTICLE_FLOATS]) {
			values[offset] = offset === 0 ? 8 : 9;
			values[offset + 1] = 4;
			values[offset + 8] = 1;
			values[offset + 11] = 1;
			values[offset + 12] = 1;
		}
		words[PARTICLE_MATERIAL_TAG_WORD] = packMpmMlsGpuParticleTag(0, 0, 0);
		words[PARTICLE_FLOATS + PARTICLE_MATERIAL_TAG_WORD] =
			packMpmMlsGpuParticleTag(2, 1, 0);
		values[PARTICLE_FLOATS + PARTICLE_VOLUME_WORD] = 25;
		values[PARTICLE_DAMAGE_WORD] = 0.25;
		new Uint32Array(snapshot, objectIdOffset, 2).set([0, 0]);
		new Uint32Array(snapshot, statusOffset, NUMERICAL_STATUS_BYTES / 4).set([
			0,
			0xffff_ffff,
			0,
			0,
			0,
			0,
			0,
			0
		]);
		gpu.setMappedBytes(snapshot);

		const particles = await solver.readParticles();
		expect(particles).toHaveLength(2);
		expect(particles[0]).toMatchObject({
			volume: Math.fround(CONFIG.particleVolume),
			damage: 0.25,
			material: { model: 'neo-hookean', lambda: 20, mu: 10 }
		});
		expect(particles[1]).toMatchObject({
			volume: 25,
			material: {
				model: 'water',
				lambda: 8,
				mu: 0,
				density: Math.fround(0.02)
			}
		});
		solver.dispose();
	});

	it('removes outlet liquids on the GPU without freeing or reusing their slots', async () => {
		const gpu = setupDevice();
		const solver = await createMpmMlsGpuSolver(
			CANVAS,
			[WATER_PARTICLE, OIL_PARTICLE, PARTICLE],
			{ ...CONFIG, capacity: 4 }
		);
		gpu.setMappedBytes(new Uint32Array([1]).buffer);

		await expect(
			solver.removeParticlesInOutlet({
				minX: 0,
				minY: 0,
				maxX: CONFIG.grid.cellsX,
				maxY: CONFIG.grid.cellsY
			})
		).resolves.toBe(1);

		expect(gpu.dispatches.map(({ pipeline }) => pipeline)).toContain(
			'MLS-MPM removeParticlesInOutlet pipeline'
		);
		expect(solver.particleCount).toBe(2);
		expect(solver.allocatedParticleCount).toBe(3);
		const appended = solver.appendParticles([{ ...PARTICLE, position: { x: 10, y: 4 } }]);
		expect(appended).toMatchObject({
			accepted: 1,
			activeParticleCount: 3,
			allocatedParticleCount: 4,
			capacity: 4
		});
		const appendedStateWrites = gpu.queue.writeBuffer.mock.calls.filter(
			([buffer, offset]) =>
				String(buffer.label).includes('particle state') &&
				offset === 3 * PARTICLE_STRIDE_BYTES
		);
		expect(appendedStateWrites).toHaveLength(2);
		solver.dispose();
	});

	it('dispatches GPU fracture damage and refuses to clone a bonded object', async () => {
		const gpu = setupDevice();
		const solver = await createMpmMlsGpuSolver(
			CANVAS,
			FRACTURE_PARTICLES,
			{
				...CONFIG,
				capacity: 4,
				fractureBonds: [
					{
						firstParticle: 0,
						secondParticle: 1,
						restLength: 1,
						failureStrain: 0.1,
						damage: 1,
						broken: true
					}
				]
			}
		);

		expect(
			solver.appendParticles([{ ...PARTICLE, position: { x: 9, y: 4 } }])
		).toMatchObject({
			accepted: 1,
			activeParticleCount: 3,
			allocatedParticleCount: 3
		});
		solver.stepBatch(1, 0.001, { x: 0, y: 0 });
		const pipelines = gpu.dispatches.map(({ pipeline }) => pipeline);
		expect(pipelines).toContain('MLS-MPM updateFractureBonds pipeline');
		expect(pipelines).toContain('MLS-MPM applyFractureParticleDamage pipeline');
		expect(pipelines.indexOf('MLS-MPM updateFractureBonds pipeline')).toBeLessThan(
			pipelines.indexOf('MLS-MPM applyFractureParticleDamage pipeline')
		);
		expect(pipelines.indexOf('MLS-MPM applyFractureParticleDamage pipeline')).toBeLessThan(
			pipelines.indexOf('MLS-MPM commitParticles pipeline')
		);
		expect(
			solver.clone(
				{ particleIndex: 0, objectId: 11, anchor: FRACTURE_PARTICLES[0].position },
				{ x: 1, y: 0 }
			)
		).toBe(false);
		expect(solver.particleCount).toBe(3);
		expect(
			gpu.dispatches.some(({ pipeline }) => pipeline === 'MLS-MPM cloneObject pipeline')
		).toBe(false);
		expect(MLS_MPM_COMPUTE_WGSL).toContain('if (bond.broken != 0u)');
		const applyDamageStart = MLS_MPM_COMPUTE_WGSL.indexOf(
			'fn applyFractureParticleDamage'
		);
		const initialTopologyBound = MLS_MPM_COMPUTE_WGSL.indexOf(
			'particleIndex >= params.fracture.x',
			applyDamageStart
		);
		const firstTopologyRead = MLS_MPM_COMPUTE_WGSL.indexOf(
			'let firstOffset = fractureBondTopology[particleIndex]',
			applyDamageStart
		);
		expect(initialTopologyBound).toBeGreaterThan(applyDamageStart);
		expect(initialTopologyBound).toBeLessThan(firstTopologyRead);
		solver.dispose();
	});
});
