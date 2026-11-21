const BUFFER_USAGE = { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, QUERY_RESOLVE: 0x0200 };
const MAP_MODE_READ = 1;

export interface GpuPassTimer {
	/** Times the labelled passes of every command encoder created from now until `stop`. */
	start(): void;
	/**
	 * GPU milliseconds the passes recorded since `start` took, or null when more of them ran
	 * than the query set holds. Call it before the device submits anything else.
	 */
	stop(): Promise<number | null>;
	/** Removes the patches and frees the query resources; the device stays with its owner. */
	dispose(): void;
}

/**
 * Times a solver's compute passes with WebGPU timestamp queries, without the solver knowing.
 * It patches `GPUAdapter.prototype.requestDevice`, so install it before the solver asks for
 * its device: that device then gains `timestamp-query`, and every compute pass labelled
 * `passLabel` writes a begin and an end timestamp while a recording is active.
 */
export function installGpuPassTimer(passLabel: string, queryCapacity = 256): GpuPassTimer {
	if (!Number.isSafeInteger(queryCapacity) || queryCapacity < 2 || queryCapacity > 4096) {
		// WebGPU caps a query set at 4,096 entries.
		throw new RangeError('GPU pass timer capacity must be within 2 and 4,096 queries.');
	}
	const requestDevice = GPUAdapter.prototype.requestDevice;
	let timedDevice: GPUDevice | undefined;
	let restoreDevice: (() => void) | undefined;
	let querySet: GPUQuerySet | undefined;
	let resolved: GPUBuffer | undefined;
	let staging: GPUBuffer | undefined;
	let recording: { queryCount: number; overflow: boolean } | null = null;

	GPUAdapter.prototype.requestDevice = async function (descriptor = {}) {
		if (timedDevice) throw new Error('A GPU pass timer times exactly one device.');
		const device = await requestDevice.call(this, {
			...descriptor,
			requiredFeatures: [
				...new Set<GPUFeatureName>([...(descriptor.requiredFeatures ?? []), 'timestamp-query'])
			]
		});
		timedDevice = device;
		const timestamps = device.createQuerySet({ type: 'timestamp', count: queryCapacity });
		const resolveBuffer = device.createBuffer({
			size: queryCapacity * 8,
			usage: BUFFER_USAGE.QUERY_RESOLVE | BUFFER_USAGE.COPY_SRC
		});
		const stagingBuffer = device.createBuffer({
			size: queryCapacity * 8,
			usage: BUFFER_USAGE.COPY_DST | BUFFER_USAGE.MAP_READ
		});
		querySet = timestamps;
		resolved = resolveBuffer;
		staging = stagingBuffer;
		const ownCreateEncoder = Object.hasOwn(device, 'createCommandEncoder')
			? device.createCommandEncoder
			: undefined;
		const createEncoder = device.createCommandEncoder.bind(device);
		device.createCommandEncoder = (encoderDescriptor) => {
			const encoder = createEncoder(encoderDescriptor);
			const active = recording;
			if (!active) return encoder;
			const begin = encoder.beginComputePass.bind(encoder);
			const finish = encoder.finish.bind(encoder);
			const queryStart = active.queryCount;
			encoder.beginComputePass = (passDescriptor) => {
				if (passDescriptor?.label !== passLabel) return begin(passDescriptor);
				const index = active.queryCount;
				if (index + 2 > queryCapacity) {
					active.overflow = true;
					return begin(passDescriptor);
				}
				active.queryCount += 2;
				return begin({
					...passDescriptor,
					timestampWrites: {
						querySet: timestamps,
						beginningOfPassWriteIndex: index,
						endOfPassWriteIndex: index + 1
					}
				});
			};
			encoder.finish = (finishDescriptor) => {
				const count = active.queryCount - queryStart;
				if (count > 0) {
					// Resolve offsets must be 256-byte aligned; copy only this encoder's queries.
					encoder.resolveQuerySet(timestamps, queryStart, count, resolveBuffer, 0);
					encoder.copyBufferToBuffer(resolveBuffer, 0, stagingBuffer, queryStart * 8, count * 8);
				}
				return finish(finishDescriptor);
			};
			return encoder;
		};
		restoreDevice = () => {
			// A real device inherits the method, so removing the patch uncovers it again.
			if (ownCreateEncoder) device.createCommandEncoder = ownCreateEncoder;
			else delete (device as { createCommandEncoder?: unknown }).createCommandEncoder;
		};
		return device;
	};

	return {
		start() {
			if (recording) throw new Error('The GPU pass timer is already recording.');
			recording = { queryCount: 0, overflow: false };
		},
		async stop() {
			const finished = recording;
			recording = null;
			if (!finished) throw new Error('The GPU pass timer is not recording.');
			if (finished.overflow) return null;
			if (!staging || finished.queryCount === 0) {
				throw new Error(`No GPU pass labelled "${passLabel}" was timed.`);
			}
			const bytes = finished.queryCount * 8;
			await staging.mapAsync(MAP_MODE_READ, 0, bytes);
			const values = new BigUint64Array(staging.getMappedRange(0, bytes).slice(0));
			staging.unmap();
			let nanoseconds = 0n;
			for (let query = 0; query < values.length; query += 2) {
				if (values[query + 1] < values[query]) {
					throw new Error('Invalid or unresolved GPU timestamps.');
				}
				nanoseconds += values[query + 1] - values[query];
			}
			return Number(nanoseconds) / 1e6;
		},
		dispose() {
			recording = null;
			GPUAdapter.prototype.requestDevice = requestDevice;
			restoreDevice?.();
			staging?.destroy();
			resolved?.destroy();
			querySet?.destroy();
		}
	};
}
