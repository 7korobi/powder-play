import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { installGpuPassTimer } from './gpu-pass-timer.js';

const LABEL = 'timed pass';
const QUERY_RESOLVE = 0x0200;

interface FakePassDescriptor {
	readonly label?: string;
	readonly timestampWrites?: {
		readonly beginningOfPassWriteIndex: number;
		readonly endOfPassWriteIndex: number;
	};
}

/** A WebGPU stand-in that records what the timer asks of it and replays `timestamps`. */
function createFakeWebGpu(timestamps: readonly bigint[]) {
	const log = {
		requestedFeatures: [] as string[][],
		passes: [] as FakePassDescriptor[],
		resolves: [] as number[][],
		copies: [] as number[][],
		maps: [] as number[][],
		destroyed: [] as string[]
	};
	const querySet = { destroy: () => log.destroyed.push('querySet') };
	const resolveBuffer = { destroy: () => log.destroyed.push('resolve') };
	const stagingBuffer = {
		mapAsync: async (mode: number, offset: number, size: number) => {
			log.maps.push([mode, offset, size]);
		},
		getMappedRange: (offset: number, size: number) =>
			BigUint64Array.from(timestamps).buffer.slice(offset, offset + size),
		unmap: () => {},
		destroy: () => log.destroyed.push('staging')
	};
	const createCommandEncoder = () => ({
		beginComputePass: (descriptor?: FakePassDescriptor) => {
			log.passes.push(descriptor ?? {});
			return {};
		},
		resolveQuerySet: (set: unknown, first: number, count: number, target: unknown, offset: number) => {
			expect(set).toBe(querySet);
			expect(target).toBe(resolveBuffer);
			log.resolves.push([first, count, offset]);
		},
		copyBufferToBuffer: (
			source: unknown,
			sourceOffset: number,
			target: unknown,
			targetOffset: number,
			size: number
		) => {
			expect(source).toBe(resolveBuffer);
			expect(target).toBe(stagingBuffer);
			log.copies.push([sourceOffset, targetOffset, size]);
		},
		finish: () => 'commands'
	});
	const device = {
		createQuerySet: () => querySet,
		createBuffer: ({ usage }: { usage: number }) =>
			usage & QUERY_RESOLVE ? resolveBuffer : stagingBuffer,
		createCommandEncoder
	};
	class FakeAdapter {
		async requestDevice(descriptor: { requiredFeatures?: string[] } = {}) {
			log.requestedFeatures.push([...(descriptor.requiredFeatures ?? [])]);
			return device;
		}
	}
	return { FakeAdapter, device, createCommandEncoder, log };
}

describe('GPU pass timer', () => {
	const globals = globalThis as { GPUAdapter?: unknown };
	let previousAdapter: unknown;

	beforeEach(() => {
		previousAdapter = globals.GPUAdapter;
	});
	afterEach(() => {
		globals.GPUAdapter = previousAdapter;
	});

	it('adds timestamp-query and times only the labelled passes of a recording', async () => {
		// Three intervals: 2.5 ms, 1 ms and 0.5 ms.
		const fake = createFakeWebGpu([1_000_000n, 3_500_000n, 10n, 1_000_010n, 5n, 500_005n]);
		globals.GPUAdapter = fake.FakeAdapter;
		const timer = installGpuPassTimer(LABEL);
		const device = await new fake.FakeAdapter().requestDevice({ requiredFeatures: ['subgroups'] });
		expect(fake.log.requestedFeatures).toEqual([['subgroups', 'timestamp-query']]);

		const idle = device.createCommandEncoder();
		idle.beginComputePass({ label: LABEL });
		idle.finish();
		expect(fake.log.passes[0].timestampWrites).toBeUndefined();
		expect(fake.log.resolves).toEqual([]);

		timer.start();
		const first = device.createCommandEncoder();
		first.beginComputePass({ label: 'another pass' });
		first.beginComputePass({ label: LABEL });
		expect(first.finish()).toBe('commands');
		const second = device.createCommandEncoder();
		second.beginComputePass({ label: LABEL });
		second.beginComputePass({ label: LABEL });
		second.finish();

		expect(fake.log.passes.slice(1).map(({ timestampWrites }) => timestampWrites
			? [timestampWrites.beginningOfPassWriteIndex, timestampWrites.endOfPassWriteIndex]
			: null
		)).toEqual([null, [0, 1], [2, 3], [4, 5]]);
		// Each encoder resolves its own queries to offset 0 and appends them to the staging buffer.
		expect(fake.log.resolves).toEqual([[0, 2, 0], [2, 4, 0]]);
		expect(fake.log.copies).toEqual([[0, 0, 16], [0, 16, 32]]);
		await expect(timer.stop()).resolves.toBeCloseTo(4, 12);
		expect(fake.log.maps).toEqual([[1, 0, 48]]);
		timer.dispose();
	});

	it('reports an overflow as null and a recording without the pass as an error', async () => {
		const fake = createFakeWebGpu([0n, 1n]);
		globals.GPUAdapter = fake.FakeAdapter;
		const timer = installGpuPassTimer(LABEL, 2);
		const device = await new fake.FakeAdapter().requestDevice();

		timer.start();
		const encoder = device.createCommandEncoder();
		encoder.beginComputePass({ label: LABEL });
		encoder.beginComputePass({ label: LABEL });
		encoder.finish();
		expect(fake.log.passes[1].timestampWrites).toBeUndefined();
		await expect(timer.stop()).resolves.toBeNull();

		timer.start();
		device.createCommandEncoder().finish();
		await expect(timer.stop()).rejects.toThrow('No GPU pass labelled "timed pass" was timed.');
		await expect(timer.stop()).rejects.toThrow('not recording');
		timer.dispose();
	});

	it('rejects timestamps that run backwards', async () => {
		const fake = createFakeWebGpu([5n, 1n]);
		globals.GPUAdapter = fake.FakeAdapter;
		const timer = installGpuPassTimer(LABEL);
		const device = await new fake.FakeAdapter().requestDevice();
		timer.start();
		expect(() => timer.start()).toThrow('already recording');
		const encoder = device.createCommandEncoder();
		encoder.beginComputePass({ label: LABEL });
		encoder.finish();
		await expect(timer.stop()).rejects.toThrow('Invalid or unresolved GPU timestamps.');
		timer.dispose();
	});

	it('puts the adapter and the device back and frees its queries on dispose', async () => {
		const fake = createFakeWebGpu([]);
		globals.GPUAdapter = fake.FakeAdapter;
		const original = fake.FakeAdapter.prototype.requestDevice;
		const timer = installGpuPassTimer(LABEL);
		expect(fake.FakeAdapter.prototype.requestDevice).not.toBe(original);
		const device = await new fake.FakeAdapter().requestDevice();
		expect(device.createCommandEncoder).not.toBe(fake.createCommandEncoder);
		await expect(new fake.FakeAdapter().requestDevice()).rejects.toThrow('exactly one device');

		timer.dispose();
		expect(fake.FakeAdapter.prototype.requestDevice).toBe(original);
		expect(device.createCommandEncoder).toBe(fake.createCommandEncoder);
		expect(fake.log.destroyed.sort()).toEqual(['querySet', 'resolve', 'staging']);
	});

	it('rejects query capacities WebGPU cannot hold', () => {
		globals.GPUAdapter = createFakeWebGpu([]).FakeAdapter;
		for (const capacity of [0, 1, 2.5, 4098]) {
			expect(() => installGpuPassTimer(LABEL, capacity)).toThrow(RangeError);
		}
	});
});
