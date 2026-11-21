import { describe, expect, it } from 'vitest';
import type { MpmParticle } from '../reference/solver.js';
import { MPM_PARTICLE_MARKER_REFERENCE_AREA } from '../materials.js';
import {
	calculateMpmMlsGpuBufferLayout,
	MAX_PARTICLE_MATERIAL_ID,
	packMpmMlsGpuParticleTag,
	packMpmMlsGpuStepParameters,
	unpackMpmMlsGpuParticleTag,
	validateMpmMlsGpuInput,
	type MpmMlsGpuConfig,
	type MpmMlsGpuDeviceLimits
} from './layout.js';
import { MLS_MPM_COMPUTE_WGSL } from './shaders.js';

const LIMITS: MpmMlsGpuDeviceLimits = {
	maxBufferSize: 256 * 1024 * 1024,
	maxStorageBufferBindingSize: 128 * 1024 * 1024,
	maxUniformBufferBindingSize: 64 * 1024,
	maxComputeWorkgroupsPerDimension: 65_535,
	maxStorageBuffersPerShaderStage: 8
};

const ZERO_MATRIX = { m00: 0, m01: 0, m10: 0, m11: 0 };
const IDENTITY = { m00: 1, m01: 0, m10: 0, m11: 1 };

function makeConfig(overrides: Partial<MpmMlsGpuConfig> = {}): MpmMlsGpuConfig {
	return {
		grid: { cellsX: 16, cellsY: 8, cellSize: 1 },
		particleMass: 0.1,
		particleVolume: 0.01,
		material: { lambda: 20, mu: 10 },
		...overrides
	};
}

function makeParticle(overrides: Partial<MpmParticle> = {}): MpmParticle {
	return {
		position: { x: 8, y: 4 },
		velocity: { x: 0, y: 0 },
		C: ZERO_MATRIX,
		F: IDENTITY,
		...overrides
	};
}

function makeBondedTriangleParticles(bodyCount: number): MpmParticle[] {
	return Array.from({ length: bodyCount }, (_, bodyIndex) => {
		const objectId = 100 + bodyIndex;
		return [
			makeParticle({
				objectId,
				position: { x: 0.1, y: 4 },
				bondedTriangleVertex: 0
			}),
			makeParticle({
				objectId,
				position: { x: 0.7, y: 4 },
				bondedTriangleVertex: 1
			}),
			makeParticle({
				objectId,
				position: { x: 0.4, y: 4.519615242270663 },
				bondedTriangleVertex: 2
			})
		];
	}).flat();
}

describe('GPU MLS-MPM input and buffer layout', () => {
	it('validates and packs the complete particle state, including both domain edges', () => {
		const state = validateMpmMlsGpuInput(
			[
				makeParticle({ position: { x: 0, y: 0 } }),
				makeParticle({ position: { x: 16, y: 8 } })
			],
			makeConfig()
		);

		expect(Array.from(state.packedParticles.slice(0, 12))).toEqual([
			0, 0, 0, 0,
			0, 0, 0, 0,
			1, 0, 0, 1
		]);
		expect(state.packedParticles[12]).toBe(1);
		expect(new Uint32Array(state.packedParticles.buffer)[13]).toBe(0);
		expect(Array.from(state.packedParticles.slice(14, 16))).toEqual([0, 0]);
		expect(Array.from(state.packedMaterialTable)).toEqual([20, 10, 0, 0]);
		expect(state.particleCount).toBe(2);
		expect(state.particleCapacity).toBe(2);
		expect(Array.from(state.packedObjectIds)).toEqual([0, 0]);
		expect(state.domainWidth).toBe(16);
		expect(state.domainHeight).toBe(8);
		expect(state.domainWidthF32).toBe(16);
		expect(state.domainHeightF32).toBe(8);
	});

	it('packs model, material index, and bonded-vertex marker into one lossless tag', () => {
		const tag = packMpmMlsGpuParticleTag(4, MAX_PARTICLE_MATERIAL_ID, 3);

		expect(tag).toBe(0xffff_fffc);
		expect(unpackMpmMlsGpuParticleTag(tag)).toEqual({
			modelCode: 4,
			materialId: MAX_PARTICLE_MATERIAL_ID,
			bondedTriangleVertexMarker: 3
		});
		expect(() => packMpmMlsGpuParticleTag(7, 0, 0)).toThrow(/supported/);
	});

	it('keeps legacy marker sizing by default and supports a physical reference area', () => {
		const legacy = validateMpmMlsGpuInput([makeParticle()], makeConfig());
		const referenceArea = 0.0025 ** 2;
		const si = validateMpmMlsGpuInput(
			[makeParticle()],
			makeConfig({ particleMarkerReferenceArea: referenceArea })
		);

		expect(legacy.particleMarkerReferenceAreaF32).toBe(MPM_PARTICLE_MARKER_REFERENCE_AREA);
		expect(si.particleMarkerReferenceAreaF32).toBeCloseTo(referenceArea);
		expect(si.config.particleMarkerReferenceArea).toBe(referenceArea);
		expect(() =>
			validateMpmMlsGpuInput(
				[makeParticle()],
				makeConfig({ particleMarkerReferenceArea: 0 })
			)
		).toThrow('particleMarkerReferenceArea must be greater than zero');
	});

	it('reserves a one-node halo around the physical grid and sizes all buffers', () => {
		const state = validateMpmMlsGpuInput([makeParticle()], makeConfig());
		const layout = calculateMpmMlsGpuBufferLayout(state, LIMITS);

		expect(layout).toMatchObject({
			nodeWidth: 19,
			nodeHeight: 11,
			nodeCount: 209,
			pairCount: 9,
			particleCapacity: 1,
			particleStateBytes: 64,
			particleBufferBytes: 64,
			materialTableBytes: 16,
			materialTableCapacity: 1,
			maxMaterialTableBytes: 32,
			preparedAffineBytes: 16,
			objectIdBufferBytes: 4,
			bucketHeadBytes: 836,
			bucketNextBytes: 36,
			gridStateBytes: 16_720,
			triangleFieldBytes: 6_688,
			triangleFieldCandidateBodyLimit: 512,
			triangleFieldCandidateTileCount: 2,
			triangleFieldCandidateWordsPerTile: 0,
			triangleFieldCandidateWordCount: 0,
			triangleFieldCandidateBytes: Uint32Array.BYTES_PER_ELEMENT,
			bondedBodyStartBytes: 4,
			triangleContactStateBytes: 16,
			trianglePairContactCacheCapacity: 0,
			trianglePairContactCacheBytes: 16,
			trianglePairContactCandidateBytes: 4,
			bondedBodyCapacity: 1,
			surfaceFieldBytes: 1672,
			readbackBytes: 100
		});
	});

	it('keeps empty-particle allocations valid without dispatching particle buffers of size zero', () => {
		const state = validateMpmMlsGpuInput([], makeConfig());
		const layout = calculateMpmMlsGpuBufferLayout(state, LIMITS);

		expect(layout.particleCapacity).toBe(0);
		expect(layout.particleStateBytes).toBe(0);
		expect(layout.particleBufferBytes).toBe(64);
		expect(layout.materialTableBytes).toBe(16);
		expect(layout.materialTableCapacity).toBe(1);
		expect(layout.maxMaterialTableBytes).toBe(16);
		expect(layout.preparedAffineBytes).toBe(16);
		expect(layout.bucketNextBytes).toBe(4);
		expect(layout.objectIdBufferBytes).toBe(4);
		expect(layout.gridStateBytes).toBe(16_720);
		expect(layout.triangleFieldBytes).toBe(6_688);
		expect(layout.triangleFieldCandidateWordCount).toBe(0);
		expect(layout.triangleFieldCandidateBytes).toBe(Uint32Array.BYTES_PER_ELEMENT);
		expect(layout.bondedBodyStartBytes).toBe(4);
		expect(layout.triangleContactStateBytes).toBe(16);
		expect(layout.trianglePairContactCacheCapacity).toBe(0);
		expect(layout.trianglePairContactCacheBytes).toBe(16);
		expect(layout.trianglePairContactCandidateBytes).toBe(4);
		expect(layout.bondedBodyCapacity).toBe(1);
		expect(layout.surfaceFieldBytes).toBe(1672);
		expect(layout.readbackBytes).toBe(36);
	});

	it('reserves capacity up front while packing only initial particle and object state', () => {
		const particles = [
			makeParticle({ objectId: 7 }),
			makeParticle({ position: { x: 9, y: 4 }, objectId: 7 })
		];
		const state = validateMpmMlsGpuInput(particles, makeConfig({ capacity: 4 }));
		const layout = calculateMpmMlsGpuBufferLayout(state, LIMITS);

		expect(state.particleCount).toBe(2);
		expect(state.particleCapacity).toBe(4);
		expect(Array.from(state.packedObjectIds)).toEqual([7, 7]);
		expect(state.objectRanges).toEqual([{ objectId: 7, start: 0, count: 2 }]);
		expect(layout.pairCount).toBe(36);
		expect(layout.particleStateBytes).toBe(128);
		expect(layout.particleBufferBytes).toBe(256);
		expect(layout.materialTableBytes).toBe(16);
		expect(layout.materialTableCapacity).toBe(1);
		expect(layout.maxMaterialTableBytes).toBe(80);
		expect(layout.preparedAffineBytes).toBe(64);
		expect(layout.objectIdBufferBytes).toBe(16);
		expect(layout.bucketNextBytes).toBe(144);
		expect(layout.readbackBytes).toBe(304);
	});

	it('supports a one-million particle capacity within standard desktop buffer limits', () => {
		const state = validateMpmMlsGpuInput(
			[makeParticle()],
			makeConfig({
				capacity: 1_000_000,
				grid: { cellsX: 220, cellsY: 600, cellSize: 10 }
			})
		);
		const layout = calculateMpmMlsGpuBufferLayout(state, LIMITS);

		expect(layout.particleCapacity).toBe(1_000_000);
		expect(layout.nodeCount).toBe(134_469);
		expect(layout.pairCount).toBe(9_000_000);
		expect(layout.particleBufferBytes).toBe(64_000_000);
		expect(layout.materialTableBytes).toBe(16);
		expect(layout.materialTableCapacity).toBe(1);
		expect(layout.maxMaterialTableBytes).toBe(16_000_016);
		expect(layout.preparedAffineBytes).toBe(16_000_000);
		expect(layout.objectIdBufferBytes).toBe(4_000_000);
		expect(layout.bucketNextBytes).toBe(36_000_000);
		expect(layout.bucketHeadBytes).toBe(537_876);
		expect(layout.gridStateBytes).toBe(10_757_520);
		expect(layout.triangleFieldBytes).toBe(4_303_008);
		expect(layout.triangleFieldCandidateWordCount).toBe(0);
		expect(layout.triangleFieldCandidateBytes).toBe(Uint32Array.BYTES_PER_ELEMENT);
		expect(layout.triangleFieldCandidateTileCount).toBe(532);
		expect(layout.bondedBodyStartBytes).toBe(1_333_332);
		expect(layout.triangleContactStateBytes).toBe(5_333_328);
		expect(layout.bondedBodyCapacity).toBe(333_333);
		expect(layout.trianglePairContactCacheCapacity).toBe(0);
		expect(layout.trianglePairContactCacheBytes).toBe(16);
		expect(layout.trianglePairContactCandidateBytes).toBe(4);
		expect(layout.surfaceFieldBytes).toBe(1_075_752);
		expect(layout.readbackBytes).toBe(68_000_032);
	});

	it('bounds triangle field candidate storage for a maximum-aspect-ratio grid', () => {
		const state = validateMpmMlsGpuInput(
			makeBondedTriangleParticles(512),
			makeConfig({
				grid: { cellsX: 1, cellsY: 419_427, cellSize: 1 },
				bondRestLength: 0.6,
				capacity: 1536
			})
		);
		const layout = calculateMpmMlsGpuBufferLayout(state, LIMITS);

		expect(layout.nodeWidth).toBe(4);
		expect(layout.nodeHeight).toBe(419_430);
		expect(layout.nodeCount).toBe(1_677_720);
		expect(layout.triangleFieldCandidateTileCount).toBe(26_215);
		expect(layout.triangleFieldCandidateWordCount).toBe(419_440);
		expect(layout.triangleFieldCandidateBytes).toBe(1_677_760);
		expect(layout.triangleFieldCandidateWordCount).toBeLessThanOrEqual(
			layout.nodeCount
		);
		expect(layout.triangleFieldCandidateWordsPerTile).toBe(
			Math.ceil(layout.triangleFieldCandidateBodyLimit / 32)
		);
		expect(MLS_MPM_COMPUTE_WGSL).toContain(
			`const TRIANGLE_FIELD_CANDIDATE_BODY_LIMIT: u32 = ${layout.triangleFieldCandidateBodyLimit}u;`
		);
		expect(MLS_MPM_COMPUTE_WGSL).toContain(
			'const TRIANGLE_FIELD_CANDIDATE_BODY_WORD_BITS: u32 = 32u;'
		);
		expect(MLS_MPM_COMPUTE_WGSL).toContain(
			'const TRIANGLE_FIELD_CANDIDATE_TILE_SIZE: u32 = 16u;'
		);
		expect(layout.triangleFieldCandidateBytes).toBeLessThanOrEqual(
			LIMITS.maxStorageBufferBindingSize
		);
		expect(layout.triangleFieldCandidateBytes).toBeLessThanOrEqual(
			4 * layout.nodeCount
		);
	});

	it('sizes candidate tile strides at the 32-bit body boundaries', () => {
		const grid = { cellsX: 220, cellsY: 150, cellSize: 1 };
		const tileCount = 140;

		for (const bodyCount of [1, 31, 32, 33, 200, 512]) {
			const state = validateMpmMlsGpuInput(
				makeBondedTriangleParticles(bodyCount),
				makeConfig({
					grid,
					bondRestLength: 0.6,
					capacity: bodyCount * 3
				})
			);
			const layout = calculateMpmMlsGpuBufferLayout(state, LIMITS);
			const wordsPerTile = Math.ceil(bodyCount / 32);

			expect(state.bondedBodyStarts).toHaveLength(bodyCount);
			expect(layout.triangleFieldCandidateBodyLimit).toBe(512);
			expect(layout.triangleFieldCandidateTileCount).toBe(tileCount);
			expect(layout.triangleFieldCandidateWordsPerTile).toBe(wordsPerTile);
			expect(layout.triangleFieldCandidateWordCount).toBe(tileCount * wordsPerTile);
			expect(layout.triangleFieldCandidateBytes).toBe(
				tileCount * wordsPerTile * Uint32Array.BYTES_PER_ELEMENT
			);
		}
	});

	it('interns repeated material definitions while preserving particle plastic history', () => {
		const particles = [
			makeParticle({
				objectId: 3,
				plasticVolume: 0.82,
				material: { lambda: 36, mu: 18, model: 'snow' }
			}),
			makeParticle({
				position: { x: 9, y: 4 },
				objectId: 3,
				material: { lambda: 24, mu: 12, model: 'neo-hookean' }
			})
		];
		const state = validateMpmMlsGpuInput(particles, makeConfig());
		const words = new Uint32Array(state.packedParticles.buffer);

		expect(state.packedParticles[12]).toBe(Math.fround(0.82));
		expect(unpackMpmMlsGpuParticleTag(words[13])).toEqual({
			modelCode: 1,
			materialId: 1,
			bondedTriangleVertexMarker: 0
		});
		expect(Array.from(state.packedMaterialTable)).toEqual([
			20, 10, 0, 0,
			36, 18, 0, 0,
			24, 12, 0, 0
		]);
		expect(state.packedParticles[14]).toBe(0);
		expect(state.packedParticles[15]).toBe(0);
		expect(state.packedParticles[28]).toBe(1);
		expect(unpackMpmMlsGpuParticleTag(words[29])).toEqual({
			modelCode: 0,
			materialId: 2,
			bondedTriangleVertexMarker: 0
		});
	});

	it('requires eight storage bindings for cached triangle-pair contact traversal', () => {
		const state = validateMpmMlsGpuInput([makeParticle()], makeConfig());
		expect(() =>
			calculateMpmMlsGpuBufferLayout(state, {
				...LIMITS,
				maxStorageBuffersPerShaderStage: 6
			})
		).toThrow(/eight storage buffers/);
		expect(() =>
			calculateMpmMlsGpuBufferLayout(state, {
				...LIMITS,
				maxStorageBuffersPerShaderStage: 7
			})
		).toThrow(/eight storage buffers/);
		expect(() => calculateMpmMlsGpuBufferLayout(state, LIMITS)).not.toThrow();
	});

	it('stores liquid density, powder friction, and Tait exponent in the material table', () => {
		const particles = [
			makeParticle({
				material: { lambda: 8, mu: 0, model: 'water', density: 1 },
				volume: 0.02
			}),
			makeParticle({
				position: { x: 9, y: 4 },
				material: { lambda: 6, mu: 0, model: 'oil', density: 0.8 }
			}),
			makeParticle({
				position: { x: 10, y: 4 },
				material: {
					lambda: 20,
					mu: 10,
					model: 'powder',
					frictionCoefficient: 0.55
				}
			})
		];
		const state = validateMpmMlsGpuInput(particles, makeConfig());
		const words = new Uint32Array(state.packedParticles.buffer);

		expect(unpackMpmMlsGpuParticleTag(words[13])).toMatchObject({
			modelCode: 2,
			materialId: 1
		});
		expect(state.packedParticles[14]).toBe(Math.fround(0.02));
		expect(unpackMpmMlsGpuParticleTag(words[29])).toMatchObject({
			modelCode: 3,
			materialId: 2
		});
		expect(state.packedParticles[30]).toBe(0);
		expect(unpackMpmMlsGpuParticleTag(words[45])).toMatchObject({
			modelCode: 4,
			materialId: 3
		});
		expect(Array.from(state.packedMaterialTable)).toEqual([
			20, 10, 0, 0,
			8, 0, 1, 0,
			6, 0, Math.fround(0.8), 0,
			20, 10, 0, Math.fround(0.55)
		]);
	});

	it('packs the Tait exponent into the shared material table', () => {
		const material = {
			lambda: 1_116,
			mu: 0 as const,
			model: 'water' as const,
			density: 19.964,
			equationOfState: { model: 'tait' as const, exponent: 7.15 }
		};
		const particles = [makeParticle({ material })];
		const state = validateMpmMlsGpuInput(
			particles,
			makeConfig({ material, wallFriction: 1 })
		);
		const layout = calculateMpmMlsGpuBufferLayout(state, LIMITS);
		const parameters = packMpmMlsGpuStepParameters(
			state,
			layout,
			0.001,
			{ x: 0, y: -9.81 }
		);

		expect(state.packedMaterialTable[3]).toBe(Math.fround(7.15));
		expect(layout.particleStateBytes).toBe(64);
		expect(parameters.byteLength).toBe(176);
		expect(Array.from(new Float32Array(parameters, 128, 4))).toEqual([
			1, 8, 0, 0
		]);
		expect(Array.from(new Float32Array(parameters, 144, 4))).toEqual([0, 0, 0, 0]);
		const corrected = packMpmMlsGpuStepParameters(
			state,
			layout,
			0.001,
			{ x: 0, y: -9.81 },
			undefined,
			undefined,
			null,
			undefined,
			{
				fillRelaxationRate: 0.25,
				separationDistance: 0.75,
				separationStrength: 0.5,
				batchSeconds: 0.0078125
			}
		);
		expect(Array.from(new Float32Array(corrected, 144, 4))).toEqual([0.25, 0.75, 0.5, 0]);
		expect(Array.from(new Float32Array(corrected, 160, 4))).toEqual([0.0078125, 0, 0, 0]);
		expect(() =>
			packMpmMlsGpuStepParameters(
				state,
				layout,
				0.001,
				{ x: 0, y: -9.81 },
				undefined,
				undefined,
				null,
				undefined,
				{ fillRelaxationRate: 2, separationDistance: 0, separationStrength: 0 }
			)
		).toThrow('liquidCorrection requires');

		const narrowState = validateMpmMlsGpuInput(
			particles,
			makeConfig({ material, wallFriction: 1, wallBoundaryCells: 1 })
		);
		const narrowParameters = packMpmMlsGpuStepParameters(
			narrowState,
			calculateMpmMlsGpuBufferLayout(narrowState, LIMITS),
			0.001,
			{ x: 0, y: -9.81 }
		);
		expect(Array.from(new Float32Array(narrowParameters, 128, 4))).toEqual([
			1, 1, 0, 0
		]);
		expect(() =>
			validateMpmMlsGpuInput(
				particles,
				makeConfig({ material, wallBoundaryCells: 0.5 })
			)
		).toThrow('wallBoundaryCells must be at least one grid cell');
	});

	it('keeps liquid viscosity in the shear slot and separate materials per viscosity', () => {
		const thin = { lambda: 8, mu: 0 as const, model: 'water' as const, density: 1 };
		const thick = { ...thin, viscosity: 0.125 };
		const state = validateMpmMlsGpuInput(
			[
				makeParticle({ material: thin }),
				makeParticle({ position: { x: 9, y: 4 }, material: thick }),
				makeParticle({ position: { x: 10, y: 4 }, material: { ...thick } })
			],
			makeConfig()
		);

		expect(Array.from(state.packedMaterialTable)).toEqual([
			20, 10, 0, 0,
			8, 0, 1, 0,
			8, 0.125, 1, 0
		]);
		expect(state.materialTable[1].material).toEqual(thin);
		expect(state.materialTable[2].material).toEqual(thick);
		expect(() =>
			validateMpmMlsGpuInput([makeParticle({ material: { ...thin, viscosity: -1 } })], makeConfig())
		).toThrow('viscosity must be non-negative');
		expect(() =>
			validateMpmMlsGpuInput(
				[makeParticle({ material: { lambda: 20, mu: 10, viscosity: 1 } as never })],
				makeConfig()
			)
		).toThrow('viscosity is only valid for liquids');
	});

	it('packs the mixed-liquid corrections after the batch duration', () => {
		const material = { lambda: 8, mu: 0 as const, model: 'water' as const, density: 1 };
		const state = validateMpmMlsGpuInput([makeParticle({ material })], makeConfig({ material }));
		const layout = calculateMpmMlsGpuBufferLayout(state, LIMITS);
		const pack = (correction: Parameters<typeof packMpmMlsGpuStepParameters>[8]) =>
			packMpmMlsGpuStepParameters(
				state,
				layout,
				0.001,
				{ x: 0, y: 9.81 },
				undefined,
				undefined,
				null,
				undefined,
				correction
			);
		const base = { fillRelaxationRate: 0, separationDistance: 0, separationStrength: 0 };

		expect(
			Array.from(
				new Float32Array(
					pack({
						...base,
						batchSeconds: 0.0078125,
						referenceVolumeTransfer: true,
						driftSeconds: 0.005,
						contactFill: 0.95
					}),
					160,
					4
				)
			)
		).toEqual([0.0078125, 1, Math.fround(0.005), Math.fround(0.95)]);
		expect(Array.from(new Float32Array(pack(base), 160, 4))).toEqual([0, 0, 0, 0]);
		expect(() => pack({ ...base, driftSeconds: 0.2 })).toThrow('driftSeconds in [0, 0.1]');
		expect(() => pack({ ...base, contactFill: 0.2 })).toThrow('contactFill of 0 or in [0.5, 1.5]');
	});

	it('resolves a liquid palette to material keys and rejects unusable entries', () => {
		const water = { lambda: 8, mu: 0 as const, model: 'water' as const, density: 1 };
		const oil = { lambda: 6, mu: 0 as const, model: 'oil' as const, density: 0.8 };
		const particles = [
			makeParticle({ material: water }),
			makeParticle({ position: { x: 9, y: 4 }, material: oil })
		];
		const fluidPalette = [
			{ material: oil, color: [1, 0.5, 0] as const },
			{ material: water, color: [0, 0.25, 1] as const }
		];
		const state = validateMpmMlsGpuInput(particles, makeConfig({ fluidPalette }));

		expect(state.fluidPalette).toEqual([
			{ key: state.materialTable[2].key, color: [1, 0.5, 0] },
			{ key: state.materialTable[1].key, color: [0, 0.25, 1] }
		]);
		expect(state.config.fluidPalette).toBe(fluidPalette);
		expect(validateMpmMlsGpuInput(particles, makeConfig()).fluidPalette).toEqual([]);
		const invalid = (palette: unknown) => () =>
			validateMpmMlsGpuInput(particles, makeConfig({ fluidPalette: palette as never }));
		expect(invalid([...fluidPalette, ...fluidPalette])).toThrow('at most 3 entries');
		expect(invalid([fluidPalette[0], fluidPalette[0]])).toThrow('repeats an earlier entry');
		expect(invalid([{ material: { lambda: 20, mu: 10 }, color: [1, 1, 1] }])).toThrow(
			'must be a liquid'
		);
		expect(invalid([{ material: water, color: [1, 2, 0] }])).toThrow(
			'three numbers between zero and one'
		);
	});

	it('packs bonded triangle vertices and exposes the active body count', () => {
		const particles: readonly MpmParticle[] = [
			makeParticle({
				objectId: 7,
				position: { x: 8, y: 4 },
				bondedTriangleVertex: 0
			}),
			makeParticle({
				objectId: 7,
				position: { x: 8.6, y: 4 },
				bondedTriangleVertex: 1
			}),
			makeParticle({
				objectId: 7,
				position: { x: 8.3, y: 4.519615242270663 },
				bondedTriangleVertex: 2
			})
		];
		const state = validateMpmMlsGpuInput(
			particles,
			makeConfig({ bondRestLength: 0.6, capacity: 6 })
		);
		const layout = calculateMpmMlsGpuBufferLayout(state, LIMITS);
		const words = new Uint32Array(state.packedParticles.buffer);
		const parameters = packMpmMlsGpuStepParameters(
			state,
			layout,
			0.001,
			{ x: 0, y: 0 }
		);

		expect([
			unpackMpmMlsGpuParticleTag(words[13]).bondedTriangleVertexMarker,
			unpackMpmMlsGpuParticleTag(words[29]).bondedTriangleVertexMarker,
			unpackMpmMlsGpuParticleTag(words[45]).bondedTriangleVertexMarker
		]).toEqual([1, 2, 3]);
		expect(Array.from(state.bondedBodyStarts)).toEqual([0]);
		expect(state.bondedBodyCountsByObjectId.get(7)).toBe(1);
		expect(layout.triangleFieldCandidateBodyLimit).toBe(512);
		expect(layout.triangleFieldCandidateWordsPerTile).toBe(1);
		expect(layout.trianglePairContactCacheCapacity).toBe(2);
		expect(layout.trianglePairContactCacheBytes).toBe(
			2 * 2 * 4 * Float32Array.BYTES_PER_ELEMENT
		);
		expect(layout.trianglePairContactCandidateBytes).toBe(8);
		expect(Array.from(new Uint32Array(parameters, 16, 4))).toEqual([
			3,
			layout.nodeCount,
			27,
			1
		]);
		expect(new Uint32Array(parameters, 112, 4)[3]).toBe(1);
		expect(new Float32Array(parameters, 32, 16)[12]).toBe(Math.fround(0.6));
	});

	it('falls back to direct pair contact tests above the bounded cache capacity', () => {
		const triangleParticles = [
			makeParticle({ objectId: 7, bondedTriangleVertex: 0 }),
			makeParticle({ objectId: 7, bondedTriangleVertex: 1 }),
			makeParticle({ objectId: 7, bondedTriangleVertex: 2 })
		];
		const state = validateMpmMlsGpuInput(
			triangleParticles,
			makeConfig({ bondRestLength: 0.6, capacity: 1539 })
		);
		const layout = calculateMpmMlsGpuBufferLayout(state, LIMITS);
		const parameters = packMpmMlsGpuStepParameters(
			state,
			layout,
			0.001,
			{ x: 0, y: 0 },
			state.particleCount,
			513
		);

		expect(layout.trianglePairContactCacheCapacity).toBe(512);
		expect(layout.trianglePairContactCacheBytes).toBe(4 * 1024 * 1024);
		expect(layout.trianglePairContactCandidateBytes).toBe(32 * 1024);
		expect(new Uint32Array(parameters, 112, 4)[3]).toBe(0);
	});

	it('packs persistent fracture bonds, per-particle damage, and CSR endpoint adjacency', () => {
		const particles = [
			makeParticle({
				position: { x: 7, y: 4 },
				objectId: 12,
				damage: 0.4
			}),
			makeParticle({
				position: { x: 8, y: 4 },
				objectId: 12
			})
		];
		const state = validateMpmMlsGpuInput(
			particles,
			makeConfig({
				capacity: 6,
				fractureBonds: [
					{
						firstParticle: 0,
						secondParticle: 1,
						restLength: 1,
						failureStrain: 0.2,
						damage: 1,
						broken: true
					}
				]
			})
		);
		const layout = calculateMpmMlsGpuBufferLayout(state, LIMITS);
		const parameters = packMpmMlsGpuStepParameters(
			state,
			layout,
			0.001,
			{ x: 0, y: 0 }
		);
		const bondWords = new Uint32Array(state.packedFractureBonds);
		const bondFloats = new Float32Array(state.packedFractureBonds);

		expect(state.fractureBondCount).toBe(1);
		expect(state.fractureBondIncidenceCount).toBe(2);
		expect(state.fractureBondCountsByObjectId.get(12)).toBe(1);
		expect(layout.fractureBondBufferBytes).toBe(24);
		expect(layout.fractureBondTopologyBufferBytes).toBe(20);
		expect(Array.from(bondWords.slice(0, 2))).toEqual([0, 1]);
		expect(Array.from(bondFloats.slice(2, 5))).toEqual([1, Math.fround(0.2), 1]);
		expect(bondWords[5]).toBe(1);
		expect(state.packedParticles[15]).toBe(Math.fround(0.4));
		expect(Array.from(state.packedFractureBondTopology)).toEqual([0, 1, 2, 0, 0]);
		expect(Array.from(new Uint32Array(parameters, 112, 4))).toEqual([2, 1, 2, 0]);
	});

	it('rejects invalid physical parameters and particle states rather than repairing them', () => {
		expect(() =>
			validateMpmMlsGpuInput([], makeConfig({ grid: { cellsX: 0, cellsY: 8, cellSize: 1 } }))
		).toThrow(/cellsX/);
		expect(() =>
			validateMpmMlsGpuInput([], makeConfig({ particleMass: 0 }))
		).toThrow(/particleMass/);
		expect(() =>
			validateMpmMlsGpuInput(
				[],
				makeConfig({ grid: { cellsX: 16, cellsY: 8, cellSize: 1e-50 } })
			)
		).toThrow(/float32 range/);
		expect(() =>
			validateMpmMlsGpuInput(
				[makeParticle({ position: { x: 16.01, y: 4 } })],
				makeConfig()
			)
		).toThrow(/grid domain/);
		expect(() =>
			validateMpmMlsGpuInput(
				[makeParticle({ F: { m00: -1, m01: 0, m10: 0, m11: 1 } })],
				makeConfig()
			)
		).toThrow(/determinant/);
		expect(() =>
			validateMpmMlsGpuInput(
				[makeParticle({ velocity: { x: Number.MAX_VALUE, y: 0 } })],
				makeConfig()
			)
		).toThrow(/float32 range/);
		expect(() =>
			validateMpmMlsGpuInput(
				[makeParticle({ C: { ...ZERO_MATRIX, m00: 1e-50 } })],
				makeConfig()
			)
		).toThrow(/underflows/);
		expect(() =>
			validateMpmMlsGpuInput(
				[makeParticle({ plasticVolume: 0 })],
				makeConfig()
			)
		).toThrow(/plasticVolume/);
		expect(() =>
			validateMpmMlsGpuInput(
				[makeParticle({ material: { lambda: 20, mu: 10, model: 'liquid' as 'neo-hookean' } })],
				makeConfig()
			)
		).toThrow(/model/);
		expect(() =>
			validateMpmMlsGpuInput(
				[
					makeParticle({
						material: {
							lambda: 8,
							mu: 10,
							model: 'water',
							density: 1
						} as MpmParticle['material']
					})
				],
				makeConfig()
			)
		).toThrow(/mu must be zero/);
		expect(() =>
			validateMpmMlsGpuInput(
				[
					makeParticle({
						material: { lambda: 20, mu: 10, model: 'powder' } as MpmParticle['material']
					})
				],
				makeConfig()
			)
		).toThrow(/frictionCoefficient/);
		expect(() =>
			validateMpmMlsGpuInput(
				[makeParticle({ volume: 0 })],
				makeConfig()
			)
		).toThrow(/volume/);
		expect(() => validateMpmMlsGpuInput([], makeConfig({ capacity: 0 }))).toThrow(
			/capacity/
		);
		expect(() =>
			validateMpmMlsGpuInput([makeParticle()], makeConfig({ capacity: 0 }))
		).toThrow(/capacity/);
		expect(() =>
			validateMpmMlsGpuInput([makeParticle({ objectId: -1 })], makeConfig())
		).toThrow(/objectId/);
		expect(() =>
			validateMpmMlsGpuInput(
				[
					makeParticle({ objectId: 1 }),
					makeParticle({ objectId: 2 }),
					makeParticle({ objectId: 1 })
				],
				makeConfig()
			)
		).toThrow(/must be contiguous/);
	});

	it('rejects device-limit violations and signed linked-list index overflow', () => {
		const state = validateMpmMlsGpuInput([makeParticle()], makeConfig());
		expect(() =>
			calculateMpmMlsGpuBufferLayout(state, {
				...LIMITS,
				maxComputeWorkgroupsPerDimension: 1
			})
		).toThrow(/maxComputeWorkgroupsPerDimension/);
		expect(() =>
			calculateMpmMlsGpuBufferLayout(state, {
				...LIMITS,
				maxStorageBufferBindingSize: 100
			})
		).toThrow(/maxStorageBufferBindingSize/);

		expect(() =>
			calculateMpmMlsGpuBufferLayout(
				{
					...state,
					particleCount: Math.floor(0x7fff_ffff / 9) + 1,
					particleCapacity: Math.floor(0x7fff_ffff / 9) + 1
				},
				LIMITS
			)
		).toThrow(/linked-list index range/);
	});

	it('packs the reference parameters and rejects invalid step inputs', () => {
		const config = makeConfig({
			grid: { cellsX: 2, cellsY: 3, cellSize: 0.5 },
			particleMass: 0.2,
			particleVolume: 0.01,
			material: { lambda: 20, mu: 10 }
		});
		const state = validateMpmMlsGpuInput(
			[makeParticle({ position: { x: 0.5, y: 0.75 } })],
			config
		);
		const layout = calculateMpmMlsGpuBufferLayout(state, LIMITS);
		const parameters = packMpmMlsGpuStepParameters(state, layout, 0.001, {
			x: 1,
			y: -2
		});

		expect(Array.from(new Uint32Array(parameters, 0, 8))).toEqual([
			2, 3, 5, 6,
			1, 30, 9, 0
		]);
		const floats = new Float32Array(parameters, 32, 16);
		expect(Array.from(floats.slice(0, 4))).toEqual([
			0.5,
			Math.fround(0.2),
			Math.fround(0.01),
			Math.fround(0.001)
		]);
		expect(Array.from(floats.slice(4, 8))).toEqual([20, 10, Math.fround(-0.00016), 16]);
		expect(Array.from(floats.slice(8, 12))).toEqual([1, -2, 1, 1.5]);
		expect(Array.from(floats.slice(12))).toEqual([
			0,
			Math.fround(0.35),
			1,
			Math.fround(Math.sqrt(0.01 / Math.PI) + 0.375)
		]);
		expect(new Float32Array(parameters, 32, 20)[19]).toBe(Math.fround(0.001));

		expect(() => packMpmMlsGpuStepParameters(state, layout, 0, { x: 0, y: 0 }))
			.toThrow(/dt/);
		expect(() =>
			packMpmMlsGpuStepParameters(state, layout, 0.001, { x: 0, y: Number.NaN })
		).toThrow(/gravity.y/);
	});

	it('packs and validates the bonded-triangle reference timestep', () => {
		const state = validateMpmMlsGpuInput(
			[makeParticle()],
			makeConfig({ bondReferenceDt: 1 / 240 })
		);
		const layout = calculateMpmMlsGpuBufferLayout(state, LIMITS);
		const parameters = packMpmMlsGpuStepParameters(
			state,
			layout,
			0.001,
			{ x: 0, y: 0 }
		);

		expect(new Float32Array(parameters, 32, 20)[19]).toBe(Math.fround(1 / 240));
		expect(() =>
			validateMpmMlsGpuInput(
				[makeParticle()],
				makeConfig({ bondReferenceDt: 0 })
			)
		).toThrow(/bondReferenceDt/);
	});

	it('packs the live particle count and stencil count without using reserved capacity', () => {
		const state = validateMpmMlsGpuInput(
			[makeParticle(), makeParticle({ position: { x: 9, y: 4 } })],
			makeConfig({ capacity: 8 })
		);
		const layout = calculateMpmMlsGpuBufferLayout(state, LIMITS);
		const parameters = packMpmMlsGpuStepParameters(
			state,
			layout,
			0.001,
			{ x: 0, y: 0 },
			3
		);

		expect(Array.from(new Uint32Array(parameters, 16, 4))).toEqual([3, 209, 27, 0]);
		expect(() =>
			packMpmMlsGpuStepParameters(state, layout, 0.001, { x: 0, y: 0 }, 9)
		).toThrow(/capacity/);
	});
});
