/**
 * Cumulative counters for a simulation loop that submits work to the GPU and is told when
 * it has finished. The difference between two snapshots is the load in between.
 */
export interface MpmLoadSnapshot {
	readonly timestampMs: number;
	/** Time with submitted work outstanding; overlapping work counts once. */
	readonly busyMs: number;
	readonly simulatedSeconds: number;
	readonly microsteps: number;
	readonly batches: number;
	readonly renders: number;
}

export interface MpmLoadMeasurement {
	readonly wallSeconds: number;
	readonly busySeconds: number;
	readonly simulatedSeconds: number;
	/** Microsteps as the caller counts them; see `MpmLoadCounter.recordBatch`. */
	readonly microsteps: number;
	readonly batches: number;
	readonly renders: number;
	/** Share of the wall time with submitted work outstanding. */
	readonly utilization: number;
	/** Simulated seconds per wall second. */
	readonly effectiveSpeed: number;
	/**
	 * Simulated seconds per busy second: the simulation speed the device sustains with the
	 * settings that were active. Null until a batch has completed.
	 */
	readonly capacity: number | null;
}

function assertTimestamp(nowMs: number): void {
	if (!Number.isFinite(nowMs) || nowMs < 0) {
		throw new RangeError('Load timestamps must be finite and non-negative.');
	}
}

export class MpmLoadCounter {
	private outstanding = 0;
	private busyStartedAtMs = 0;
	private busyMs = 0;
	private simulatedSeconds = 0;
	private microsteps = 0;
	private batches = 0;
	private renders = 0;

	/** Work was submitted; pair every call with `end` once that work is known to be done. */
	begin(nowMs: number): void {
		assertTimestamp(nowMs);
		if (this.outstanding === 0) this.busyStartedAtMs = nowMs;
		this.outstanding += 1;
	}

	end(nowMs: number): void {
		assertTimestamp(nowMs);
		if (this.outstanding === 0) {
			throw new RangeError('end() needs a matching begin().');
		}
		this.outstanding -= 1;
		if (this.outstanding === 0) this.busyMs += Math.max(0, nowMs - this.busyStartedAtMs);
	}

	/**
	 * `microsteps` measures how demanding the simulated time was. Count the microsteps the
	 * time step asked for, not the attempts that were rejected and retried: those depend on
	 * how the time was batched and already show in the busy time.
	 */
	recordBatch(simulatedSeconds: number, microsteps: number): void {
		if (!Number.isFinite(simulatedSeconds) || simulatedSeconds < 0) {
			throw new RangeError('A batch simulates a finite, non-negative duration.');
		}
		if (!Number.isSafeInteger(microsteps) || microsteps < 0) {
			throw new RangeError('A batch runs a non-negative whole number of microsteps.');
		}
		this.simulatedSeconds += simulatedSeconds;
		this.microsteps += microsteps;
		this.batches += 1;
	}

	recordRender(): void {
		this.renders += 1;
	}

	snapshot(nowMs: number): MpmLoadSnapshot {
		assertTimestamp(nowMs);
		return {
			timestampMs: nowMs,
			busyMs:
				this.busyMs +
				(this.outstanding > 0 ? Math.max(0, nowMs - this.busyStartedAtMs) : 0),
			simulatedSeconds: this.simulatedSeconds,
			microsteps: this.microsteps,
			batches: this.batches,
			renders: this.renders
		};
	}
}

export function measureMpmLoad(from: MpmLoadSnapshot, to: MpmLoadSnapshot): MpmLoadMeasurement {
	const wallSeconds = (to.timestampMs - from.timestampMs) / 1000;
	if (!Number.isFinite(wallSeconds) || wallSeconds < 0) {
		throw new RangeError('The later snapshot must not precede the earlier one.');
	}
	// Work in flight when a snapshot is taken can make busy time lead the wall clock by rounding.
	const busySeconds = Math.min(wallSeconds, Math.max(0, (to.busyMs - from.busyMs) / 1000));
	const simulatedSeconds = Math.max(0, to.simulatedSeconds - from.simulatedSeconds);
	const batches = to.batches - from.batches;
	return {
		wallSeconds,
		busySeconds,
		simulatedSeconds,
		microsteps: to.microsteps - from.microsteps,
		batches,
		renders: to.renders - from.renders,
		utilization: wallSeconds > 0 ? busySeconds / wallSeconds : 0,
		effectiveSpeed: wallSeconds > 0 ? simulatedSeconds / wallSeconds : 0,
		capacity:
			batches > 0 && simulatedSeconds > 0 && busySeconds > 0
				? simulatedSeconds / busySeconds
				: null
	};
}
