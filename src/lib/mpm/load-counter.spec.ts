import { describe, expect, it } from 'vitest';
import { measureMpmLoad, MpmLoadCounter } from './load-counter.js';

describe('MPM load counter', () => {
	it('counts overlapping work once and leaves idle time out', () => {
		const counter = new MpmLoadCounter();
		const start = counter.snapshot(0);
		// A frame and a batch that overlap from 10 to 16 ms, then a batch on its own.
		counter.begin(10);
		counter.begin(12);
		counter.end(13);
		counter.end(16);
		counter.begin(30);
		counter.end(34);

		expect(counter.snapshot(100).busyMs).toBe(10);
		expect(measureMpmLoad(start, counter.snapshot(100)).utilization).toBeCloseTo(0.1, 12);
	});

	it('includes work still outstanding when a snapshot is taken', () => {
		const counter = new MpmLoadCounter();
		counter.begin(5);
		expect(counter.snapshot(9).busyMs).toBe(4);
		counter.end(11);
		expect(counter.snapshot(20).busyMs).toBe(6);
	});

	it('reports capacity as simulated time per busy time', () => {
		const counter = new MpmLoadCounter();
		const from = counter.snapshot(1000);
		// 120 batches of 1/120 s that each keep the GPU busy for 3 ms of an 8.33 ms frame.
		for (let batch = 0; batch < 120; batch += 1) {
			const startedAt = 1000 + (batch * 1000) / 120;
			counter.begin(startedAt);
			counter.recordBatch(1 / 120, 100);
			counter.end(startedAt + 3);
			if (batch % 2 === 0) counter.recordRender();
		}
		const load = measureMpmLoad(from, counter.snapshot(2000));

		expect(load.wallSeconds).toBe(1);
		expect(load.busySeconds).toBeCloseTo(0.36, 9);
		expect(load.simulatedSeconds).toBeCloseTo(1, 9);
		expect(load.batches).toBe(120);
		expect(load.microsteps).toBe(12_000);
		expect(load.renders).toBe(60);
		expect(load.utilization).toBeCloseTo(0.36, 9);
		expect(load.effectiveSpeed).toBeCloseTo(1, 9);
		expect(load.capacity).toBeCloseTo(1 / 0.36, 9);
	});

	it('equals the effective speed once the device is saturated', () => {
		const counter = new MpmLoadCounter();
		const from = counter.snapshot(0);
		for (let batch = 0; batch < 50; batch += 1) {
			counter.begin(batch * 20);
			counter.recordBatch(1 / 120, 100);
			counter.end((batch + 1) * 20);
		}
		const load = measureMpmLoad(from, counter.snapshot(1000));

		expect(load.utilization).toBe(1);
		expect(load.capacity).toBeCloseTo(load.effectiveSpeed, 12);
		expect(load.capacity).toBeCloseTo(50 / 120, 12);
	});

	it('has no capacity before a batch completes', () => {
		const counter = new MpmLoadCounter();
		const from = counter.snapshot(0);
		counter.begin(1);
		expect(measureMpmLoad(from, counter.snapshot(50)).capacity).toBeNull();
		expect(measureMpmLoad(from, from)).toMatchObject({
			wallSeconds: 0,
			utilization: 0,
			effectiveSpeed: 0,
			capacity: null
		});
	});

	it('rejects unmatched ends and invalid input', () => {
		const counter = new MpmLoadCounter();
		expect(() => counter.end(1)).toThrow(/matching begin/);
		expect(() => counter.begin(Number.NaN)).toThrow(RangeError);
		expect(() => counter.snapshot(-1)).toThrow(RangeError);
		expect(() => counter.recordBatch(-1, 10)).toThrow(RangeError);
		expect(() => counter.recordBatch(0.1, 1.5)).toThrow(RangeError);
		expect(() => measureMpmLoad(counter.snapshot(10), counter.snapshot(5))).toThrow(RangeError);
	});
});
