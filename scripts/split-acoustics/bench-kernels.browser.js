// WebGPU cost model for the 2026-12-02 ledger record. Paste the whole file into the DevTools console of any
// page (or evaluate it through remote debugging on a phone); it resolves to an object of
// [min, median] microseconds per dispatch. The arithmetic is representative, not the solver's.
// Optional: window.__benchScale (default 1), __benchRuns (7), __benchWarmups (3), __benchParticles ([4480, 17920]).
(async () => {
	const adapter = await navigator.gpu.requestAdapter();
	if (!adapter) return { error: 'no adapter' };
	const hasTs = adapter.features.has('timestamp-query');
	const invocations = Math.min(1024, adapter.limits.maxComputeInvocationsPerWorkgroup);
	const device = await adapter.requestDevice({
		requiredFeatures: hasTs ? ['timestamp-query'] : [],
		requiredLimits: {
			maxComputeInvocationsPerWorkgroup: invocations,
			maxComputeWorkgroupSizeX: Math.min(1024, adapter.limits.maxComputeWorkgroupSizeX)
		}
	});
	const errors = [];
	device.addEventListener('uncapturederror', (event) => errors.push(String(event.error.message).slice(0, 300)));
	const SCALE = window.__benchScale ?? 1;
	const RUNS = window.__benchRuns ?? 7;
	const WARMUPS = window.__benchWarmups ?? 3;
	const COUNTS = window.__benchParticles ?? [4480, 17920];
	const W = 43;
	const N = W * W;
	const WORDS = 11; // words per node of the present-like transfer
	const KW = 65; // 13 offsets x (4 stiffness + 1 filter)
	const storage = (size) => device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
	const weights = `
		let base = vec2i(floor(a.xy - 0.5));
		let f = a.xy - vec2f(base);
		let wx = array<f32, 3>(0.5 * (1.5 - f.x) * (1.5 - f.x), 0.75 - (f.x - 1.0) * (f.x - 1.0), 0.5 * (f.x - 0.5) * (f.x - 0.5));
		let wy = array<f32, 3>(0.5 * (1.5 - f.y) * (1.5 - f.y), 0.75 - (f.y - 1.0) * (f.y - 1.0), 0.5 * (f.y - 0.5) * (f.y - 0.5));`;
	const header = (np) => `
		const NP = ${np}u; const W = ${W}u;
		@group(0) @binding(0) var<storage, read_write> particles: array<vec4f>;
		@group(0) @binding(1) var<storage, read> grid: array<vec4f>;
		@group(0) @binding(2) var<storage, read_write> words: array<atomic<i32>>;
		@group(0) @binding(3) var<storage, read_write> kwords: array<atomic<i32>>;
		fn node(base: vec2i, ox: i32, oy: i32) -> u32 { return u32(base.y + oy) * W + u32(base.x + ox); }`;
	const gather = `
		var v = vec2f(0.0); var b = vec4f(0.0);
		for (var oy = 0; oy < 3; oy++) { for (var ox = 0; ox < 3; ox++) {
			let w = wx[ox] * wy[oy]; let d = vec2f(f32(ox), f32(oy)) - f;
			let n = grid[node(base, ox, oy)];
			v += w * n.xy; b += w * vec4f(n.x * d.x, n.x * d.y, n.y * d.x, n.y * d.y);
		} }`;
	const modules = {
		// The present structure: gather, update the particle, then 9 x 11 atomic adds in one thread.
		chain: (np) => `${header(np)}
			@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
				let p = id.x; if (p >= NP) { return; }
				var a = particles[p * 3u]; ${weights} ${gather}
				particles[p * 3u] = vec4f(a.xy + 1e-7 * v, v); particles[p * 3u + 1u] = 4.0 * b;
				for (var oy = 0; oy < 3; oy++) { for (var ox = 0; ox < 3; ox++) {
					let w = wx[ox] * wy[oy]; let d = vec2f(f32(ox), f32(oy)) - f;
					let q = w * (1.0 + dot(v, d) + b.x * d.x + b.w * d.y);
					let slot = node(base, ox, oy) * ${WORDS}u;
					for (var k = 0u; k < ${WORDS}u; k++) { atomicAdd(&words[slot + k], i32(q * f32(k + 1u) * 4096.0)); }
				} }
			}`,
		// The same adds with one thread per particle-node pair.
		split: (np) => `${header(np)}
			@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
				let p = id.x / 9u; if (p >= NP) { return; }
				let o = i32(id.x % 9u); let ox = o % 3; let oy = o / 3;
				let a = particles[p * 3u]; let c = particles[p * 3u + 1u]; ${weights}
				let w = wx[ox] * wy[oy]; let d = vec2f(f32(ox), f32(oy)) - f;
				let q = w * (1.0 + dot(a.zw, d) + c.x * d.x + c.w * d.y);
				let slot = node(base, ox, oy) * ${WORDS}u;
				for (var k = 0u; k < ${WORDS}u; k++) { atomicAdd(&words[slot + k], i32(q * f32(k + 1u) * 4096.0)); }
			}`,
		// Gather only (the particle half of the present step, and of a split one).
		gather: (np) => `${header(np)}
			@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
				let p = id.x; if (p >= NP) { return; }
				var a = particles[p * 3u]; ${weights} ${gather}
				particles[p * 3u] = vec4f(a.xy + 1e-7 * v, v); particles[p * 3u + 1u] = 4.0 * b;
			}`,
		// Outer step of the frozen-weight scheme: 7 words per node plus 5 words for each of 45 node pairs.
		stiffness: (np) => `${header(np)}
			@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
				let p = id.x; if (p >= NP) { return; }
				let a = particles[p * 3u]; let c = particles[p * 3u + 1u]; ${weights}
				for (var na = 0; na < 9; na++) {
					let ax = na % 3; let ay = na / 3;
					let wa = wx[ax] * wy[ay]; let da = vec2f(f32(ax), f32(ay)) - f;
					let ia = node(base, ax, ay);
					let q = wa * (1.0 + dot(a.zw, da) + c.x * da.x + c.w * da.y);
					for (var k = 0u; k < 7u; k++) { atomicAdd(&words[ia * ${WORDS}u + k], i32(q * f32(k + 1u) * 4096.0)); }
					for (var nb = na; nb < 9; nb++) {
						let bx = nb % 3; let by = nb / 3;
						let wb = wx[bx] * wy[by]; let db = vec2f(f32(bx), f32(by)) - f;
						let dy = by - ay; let dx = bx - ax;
						let offset = u32(select(3 + (dy - 1) * 5 + dx + 2, dx, dy == 0));
						let slot = (ia * 13u + offset) * 5u;
						let s = wa * wb * 65536.0;
						atomicAdd(&kwords[slot], i32(s * da.x * db.x)); atomicAdd(&kwords[slot + 1u], i32(s * da.x * db.y));
						atomicAdd(&kwords[slot + 2u], i32(s * da.y * db.x)); atomicAdd(&kwords[slot + 3u], i32(s * da.y * db.y));
						atomicAdd(&kwords[slot + 4u], i32(s * (1.0 + 4.0 * dot(da, db))));
					}
				}
			}`,
		// The same with one thread per particle-node pair (at most 7 + 9 x 5 adds in a thread).
		stiffnessSplit: (np) => `${header(np)}
			@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
				let p = id.x / 9u; if (p >= NP) { return; }
				let na = i32(id.x % 9u);
				let a = particles[p * 3u]; let c = particles[p * 3u + 1u]; ${weights}
				let ax = na % 3; let ay = na / 3;
				let wa = wx[ax] * wy[ay]; let da = vec2f(f32(ax), f32(ay)) - f;
				let ia = node(base, ax, ay);
				let q = wa * (1.0 + dot(a.zw, da) + c.x * da.x + c.w * da.y);
				for (var k = 0u; k < 7u; k++) { atomicAdd(&words[ia * ${WORDS}u + k], i32(q * f32(k + 1u) * 4096.0)); }
				for (var nb = na; nb < 9; nb++) {
					let bx = nb % 3; let by = nb / 3;
					let wb = wx[bx] * wy[by]; let db = vec2f(f32(bx), f32(by)) - f;
					let dy = by - ay; let dx = bx - ax;
					let offset = u32(select(3 + (dy - 1) * 5 + dx + 2, dx, dy == 0));
					let slot = (ia * 13u + offset) * 5u;
					let s = wa * wb * 65536.0;
					atomicAdd(&kwords[slot], i32(s * da.x * db.x)); atomicAdd(&kwords[slot + 1u], i32(s * da.x * db.y));
					atomicAdd(&kwords[slot + 2u], i32(s * da.y * db.x)); atomicAdd(&kwords[slot + 3u], i32(s * da.y * db.y));
					atomicAdd(&kwords[slot + 4u], i32(s * (1.0 + 4.0 * dot(da, db))));
				}
			}`,
		// Final particle pass of the frozen-weight scheme: gather at the start point and at the midpoint.
		gatherTwice: (np) => `${header(np)}
			@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
				let p = id.x; if (p >= NP) { return; }
				var a = particles[p * 3u];
				var s = vec2f(0.0); var v = vec2f(0.0); var b = vec4f(0.0);
				{ ${weights}
					for (var oy = 0; oy < 3; oy++) { for (var ox = 0; ox < 3; ox++) {
						let w = wx[ox] * wy[oy]; let d = vec2f(f32(ox), f32(oy)) - f;
						let n = grid[node(base, ox, oy)];
						v += w * n.xy; s += w * n.zw; b += w * vec4f(n.x * d.x, n.x * d.y, n.y * d.x, n.y * d.y);
					} } }
				let start = a.xy;
				a = vec4f(clamp(start + 0.5e-7 * s, vec2f(1.0), vec2f(40.9)), a.zw);
				var t = vec2f(0.0); var g = vec4f(0.0);
				{ ${weights}
					for (var oy = 0; oy < 3; oy++) { for (var ox = 0; ox < 3; ox++) {
						let w = wx[ox] * wy[oy]; let d = vec2f(f32(ox), f32(oy)) - f;
						let n = grid[node(base, ox, oy)];
						t += w * n.zw; g += w * vec4f(n.z * d.x, n.z * d.y, n.w * d.x, n.w * d.y);
					} } }
				let growth = (1.0 + 4e-7 * g.x) * (1.0 + 4e-7 * g.w) - 16e-14 * g.y * g.z;
				particles[p * 3u] = vec4f(start + 1e-7 * t, v); particles[p * 3u + 1u] = 4.0 * b;
				particles[p * 3u + 2u] = vec4f(particles[p * 3u + 2u].x * growth, 0.0, 0.0, 0.0);
			}`
	};
	const gridModules = {
		// Turn the pair words into a 25-neighbour stencil of 5 coefficients (transposed for negative offsets).
		build: `
			const W = ${W}u;
			@group(0) @binding(0) var<storage, read_write> words: array<atomic<i32>>;
			@group(0) @binding(1) var<storage, read_write> kwords: array<atomic<i32>>;
			@group(0) @binding(2) var<storage, read_write> coef: array<f32>;
			@group(0) @binding(3) var<storage, read_write> aux: array<vec4f>;
			@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
				let i = id.x; if (i >= ${N}u) { return; }
				let x = i32(i % W); let y = i32(i / W);
				for (var dy = -2; dy <= 2; dy++) { for (var dx = -2; dx <= 2; dx++) {
					let o = u32((dy + 2) * 5 + dx + 2);
					let forward = dy > 0 || (dy == 0 && dx >= 0);
					let sx = select(-dx, dx, forward); let sy = select(-dy, dy, forward);
					let cx = clamp(x + select(dx, 0, forward), 0, ${W - 1}); let cy = clamp(y + select(dy, 0, forward), 0, ${W - 1});
					let owner = u32(cy) * W + u32(cx);
					let offset = u32(select(3 + (sy - 1) * 5 + sx + 2, sx, sy == 0));
					let slot = (owner * 13u + offset) * 5u;
					let k0 = f32(atomicLoad(&kwords[slot])); let k1 = f32(atomicLoad(&kwords[slot + 1u]));
					let k2 = f32(atomicLoad(&kwords[slot + 2u])); let k3 = f32(atomicLoad(&kwords[slot + 3u]));
					let k4 = f32(atomicLoad(&kwords[slot + 4u]));
					let out = (i * 25u + o) * 5u;
					coef[out] = k0 * 1e-9; coef[out + 1u] = select(k2, k1, forward) * 1e-9;
					coef[out + 2u] = select(k1, k2, forward) * 1e-9; coef[out + 3u] = k3 * 1e-9; coef[out + 4u] = k4 * 1e-9;
				} }
				var m = vec4f(0.0);
				for (var k = 0u; k < 7u; k++) { m += vec4f(f32(atomicLoad(&words[i * ${WORDS}u + k])) * 1e-9); }
				aux[i] = vec4f(1.0 + abs(m.x), m.y, m.z, 0.0);
			}`,
		// Clear the words of one node.
		clear: `
			@group(0) @binding(0) var<storage, read_write> words: array<atomic<i32>>;
			@group(0) @binding(1) var<storage, read_write> kwords: array<atomic<i32>>;
			@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
				let i = id.x; if (i >= ${N}u) { return; }
				for (var k = 0u; k < ${WORDS}u; k++) { atomicStore(&words[i * ${WORDS}u + k], 0); }
				for (var k = 0u; k < ${KW}u; k++) { atomicStore(&kwords[i * ${KW}u + k], 0); }
			}`
	};
	const innerBody = (from, to) => `{
		let x = i32(i % ${W}u); let y = i32(i / ${W}u);
		let own = ${from}[i]; let m = aux[i];
		var force = m.yz; var pv = vec2f(0.0);
		for (var dy = -2; dy <= 2; dy++) { for (var dx = -2; dx <= 2; dx++) {
			let n = ${from}[u32(clamp(y + dy, 0, ${W - 1})) * ${W}u + u32(clamp(x + dx, 0, ${W - 1}))];
			let c = (i * 25u + u32((dy + 2) * 5 + dx + 2)) * 5u;
			force -= vec2f(coef[c] * n.z + coef[c + 1u] * n.w, coef[c + 2u] * n.z + coef[c + 3u] * n.w);
			pv += coef[c + 4u] * n.xy;
		} }
		let v = 0.999 * (0.04 * pv + 0.96 * own.xy) + 1e-4 * force / m.x;
		${to}[i] = vec4f(v, own.zw + 1e-4 * v);
	}`;
	const innerDispatch = `
		@group(0) @binding(0) var<storage, read> a: array<vec4f>;
		@group(0) @binding(1) var<storage, read_write> b: array<vec4f>;
		@group(0) @binding(2) var<storage, read> coef: array<f32>;
		@group(0) @binding(3) var<storage, read> aux: array<vec4f>;
		@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
			let i = id.x; if (i >= ${N}u) { return; }
			${innerBody('a', 'b')}
		}`;
	const innerLoop = (size) => `
		struct Params { iterations: u32 }
		@group(0) @binding(0) var<storage, read_write> a: array<vec4f>;
		@group(0) @binding(1) var<storage, read_write> b: array<vec4f>;
		@group(0) @binding(2) var<storage, read> coef: array<f32>;
		@group(0) @binding(3) var<storage, read> aux: array<vec4f>;
		@group(0) @binding(4) var<uniform> params: Params;
		fn stepAB(i: u32) ${innerBody('a', 'b')}
		fn stepBA(i: u32) ${innerBody('b', 'a')}
		@compute @workgroup_size(${size}) fn main(@builtin(local_invocation_index) lid: u32) {
			for (var it = 0u; it < params.iterations; it++) {
				for (var k = lid; k < ${N}u; k += ${size}u) { stepAB(k); }
				storageBarrier();
				for (var k = lid; k < ${N}u; k += ${size}u) { stepBA(k); }
				storageBarrier();
			}
		}`;
	const compile = async (code, label) => {
		const module = device.createShaderModule({ code, label });
		const info = await module.getCompilationInfo();
		const messages = info.messages.filter((message) => message.type === 'error').map((message) => `${label}:${message.lineNum}: ${message.message}`);
		if (messages.length) errors.push(...messages);
		return device.createComputePipelineAsync({ label, layout: 'auto', compute: { module, entryPoint: 'main' } });
	};
	// One kernel a driver rejects must not hide the others.
	const attempt = async (label, body) => {
		try {
			return await body();
		} catch (error) {
			const message = String(error?.message ?? error).split('\n')[0].slice(0, 240);
			errors.push(`${label}: ${message}`);
			return { error: message };
		}
	};
	let lost = null;
	device.lost.then((info) => { lost = info.message || info.reason || 'lost'; });
	const querySet = hasTs ? device.createQuerySet({ type: 'timestamp', count: 2 }) : null;
	const resolveBuffer = hasTs ? device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }) : null;
	const readTimestamp = hasTs ? device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }) : null;
	const measure = async (encode) => {
		const encoder = device.createCommandEncoder();
		const pass = encoder.beginComputePass(hasTs ? { timestampWrites: { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : {});
		encode(pass);
		pass.end();
		if (hasTs) {
			encoder.resolveQuerySet(querySet, 0, 2, resolveBuffer, 0);
			encoder.copyBufferToBuffer(resolveBuffer, 0, readTimestamp, 0, 16);
		}
		const start = performance.now();
		device.queue.submit([encoder.finish()]);
		await device.queue.onSubmittedWorkDone();
		const wall = performance.now() - start;
		let gpu = null;
		if (hasTs) {
			await readTimestamp.mapAsync(GPUMapMode.READ);
			const times = new BigUint64Array(readTimestamp.getMappedRange().slice(0));
			readTimestamp.unmap();
			gpu = Number(times[1] - times[0]) / 1e6;
		}
		return { gpu, wall };
	};
	const repeat = async (encode, units) => {
		for (let warm = 0; warm < WARMUPS; warm += 1) await measure(encode);
		const samples = [];
		for (let run = 0; run < RUNS; run += 1) samples.push(await measure(encode));
		const pick = (key) => {
			const values = samples.map((sample) => sample[key]).filter((value) => value !== null).sort((first, second) => first - second);
			return values.length ? [+(values[0] * 1000 / units).toFixed(2), +(values[Math.floor(values.length / 2)] * 1000 / units).toFixed(2)] : null;
		};
		return { gpuUs: pick('gpu'), wallUs: pick('wall') };
	};
	const result = {
		adapter: { vendor: adapter.info.vendor, architecture: adapter.info.architecture, fallback: adapter.info.isFallbackAdapter },
		timestampQuery: hasTs, maxInvocations: invocations, hidden: document.visibilityState, note: '[min, median] microseconds per dispatch (per pair for empty, per inner step for the loops); { error } where the driver rejected a kernel'
	};
	const words = storage(N * WORDS * 4);
	const kwords = storage(N * KW * 4);
	const grid = storage(N * 16);
	const gridB = storage(N * 16);
	const aux = storage(N * 16);
	const coef = storage(N * 125 * 4);
	const gridInitial = new Float32Array(N * 4);
	for (let i = 0; i < N; i += 1) {
		gridInitial[i * 4] = 0.1 * Math.sin(i * 0.37); gridInitial[i * 4 + 1] = 0.1 * Math.cos(i * 0.11);
		gridInitial[i * 4 + 2] = 1e-3 * Math.sin(i * 0.05); gridInitial[i * 4 + 3] = 1e-3 * Math.cos(i * 0.07);
	}
	device.queue.writeBuffer(grid, 0, gridInitial);
	device.queue.writeBuffer(gridB, 0, gridInitial);
	device.queue.writeBuffer(aux, 0, new Float32Array(N * 4).fill(1));
	device.queue.writeBuffer(coef, 0, new Float32Array(N * 125).fill(1e-3));
	// The cost of dispatching alone: two trivial pipelines in turn, shaped like the present microstep
	// (70 workgroups over the particles, 29 over the grid) and with one workgroup each. Per pair.
	result.empty = await attempt('empty', async () => {
		const data = storage(16);
		const trivial = (slot) => `@group(0) @binding(0) var<storage, read_write> data: array<f32>;
			@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) { if (id.x == 0u) { data[${slot}] = data[${slot}] + 1.0; } }`;
		const pipelines = [await compile(trivial(0), 'emptyA'), await compile(trivial(1), 'emptyB')];
		const groups = pipelines.map((pipeline) => device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: data } }] }));
		const pairs = Math.max(2, Math.round(1000 * SCALE));
		const run = (first, second) => repeat((pass) => {
			for (let k = 0; k < pairs; k += 1) {
				pass.setPipeline(pipelines[0]); pass.setBindGroup(0, groups[0]); pass.dispatchWorkgroups(first);
				pass.setPipeline(pipelines[1]); pass.setBindGroup(0, groups[1]); pass.dispatchWorkgroups(second);
			}
		}, pairs);
		return { pair70and29: await run(70, 29), pair1and1: await run(1, 1) };
	});
	const particleDispatches = Math.max(2, Math.round(200 * SCALE));
	for (const np of COUNTS) {
		const particles = storage(np * 48);
		const data = new Float32Array(np * 12);
		let seed = 0x2468ace1;
		const random = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; };
		for (let p = 0; p < np; p += 1) {
			data[p * 12] = 1.5 + 39 * random(); data[p * 12 + 1] = 13 + 27.5 * random();
			data[p * 12 + 2] = random() - 0.5; data[p * 12 + 3] = random() - 0.5; data[p * 12 + 8] = 1;
		}
		device.queue.writeBuffer(particles, 0, data);
		const entry = {};
		for (const [name, source] of Object.entries(modules)) entry[name] = await attempt(`${name}${np}`, async () => {
			const pipeline = await compile(source(np), `${name}${np}`);
			const group = device.createBindGroup({
				layout: pipeline.getBindGroupLayout(0),
				entries: [
					{ binding: 0, resource: { buffer: particles } },
					...(name === 'split' || name === 'stiffness' || name === 'stiffnessSplit' ? [] : [{ binding: 1, resource: { buffer: grid } }]),
					...(name === 'gather' || name === 'gatherTwice' ? [] : [{ binding: 2, resource: { buffer: words } }]),
					...(name === 'stiffness' || name === 'stiffnessSplit' ? [{ binding: 3, resource: { buffer: kwords } }] : [])
				]
			});
			const threads = name === 'split' || name === 'stiffnessSplit' ? np * 9 : np;
			return repeat((pass) => {
				pass.setPipeline(pipeline); pass.setBindGroup(0, group);
				for (let k = 0; k < particleDispatches; k += 1) pass.dispatchWorkgroups(Math.ceil(threads / 64));
			}, particleDispatches);
		});
		result[`particles${np}`] = entry;
		particles.destroy();
	}
	const gridEntry = {};
	for (const [name, source] of Object.entries(gridModules)) gridEntry[name] = await attempt(name, async () => {
		const pipeline = await compile(source, name);
		const group = device.createBindGroup({
			layout: pipeline.getBindGroupLayout(0),
			entries: name === 'build'
				? [{ binding: 0, resource: { buffer: words } }, { binding: 1, resource: { buffer: kwords } }, { binding: 2, resource: { buffer: coef } }, { binding: 3, resource: { buffer: aux } }]
				: [{ binding: 0, resource: { buffer: words } }, { binding: 1, resource: { buffer: kwords } }]
		});
		return repeat((pass) => {
			pass.setPipeline(pipeline); pass.setBindGroup(0, group);
			for (let k = 0; k < particleDispatches; k += 1) pass.dispatchWorkgroups(Math.ceil(N / 64));
		}, particleDispatches);
	});
	const steps = Math.max(2, Math.round(2000 * SCALE));
	gridEntry.innerDispatch = await attempt('innerDispatch', async () => {
		const pipeline = await compile(innerDispatch, 'innerDispatch');
		const groups = [[grid, gridB], [gridB, grid]].map(([from, to]) => device.createBindGroup({
			layout: pipeline.getBindGroupLayout(0),
			entries: [{ binding: 0, resource: { buffer: from } }, { binding: 1, resource: { buffer: to } }, { binding: 2, resource: { buffer: coef } }, { binding: 3, resource: { buffer: aux } }]
		}));
		return repeat((pass) => {
			pass.setPipeline(pipeline);
			for (let k = 0; k < steps; k += 1) { pass.setBindGroup(0, groups[k % 2]); pass.dispatchWorkgroups(Math.ceil(N / 64)); }
		}, steps);
	});
	for (const size of invocations >= 1024 ? [256, 1024] : [256]) Object.assign(gridEntry, await attempt(`innerLoop${size}`, async () => {
		const pipeline = await compile(innerLoop(size), `innerLoop${size}`);
		const params = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
		device.queue.writeBuffer(params, 0, new Uint32Array([steps / 2, 0, 0, 0]));
		const group = device.createBindGroup({
			layout: pipeline.getBindGroupLayout(0),
			entries: [{ binding: 0, resource: { buffer: grid } }, { binding: 1, resource: { buffer: gridB } }, { binding: 2, resource: { buffer: coef } }, { binding: 3, resource: { buffer: aux } }, { binding: 4, resource: { buffer: params } }]
		});
		const whole = await repeat((pass) => { pass.setPipeline(pipeline); pass.setBindGroup(0, group); pass.dispatchWorkgroups(1); }, steps);
		// The cost of entering the loop: 100 dispatches of 8 steps each.
		device.queue.writeBuffer(params, 0, new Uint32Array([4, 0, 0, 0]));
		const chunks = await repeat((pass) => {
			pass.setPipeline(pipeline); pass.setBindGroup(0, group);
			for (let k = 0; k < 100; k += 1) pass.dispatchWorkgroups(1);
		}, 800);
		return { [`innerLoop${size}`]: whole, [`innerLoop${size}_8steps`]: chunks };
	}).then((entry) => (entry.error ? { [`innerLoop${size}`]: entry } : entry)));
	result.grid = gridEntry;
	result.deviceLost = lost;
	result.errors = errors;
	return result;
})()
