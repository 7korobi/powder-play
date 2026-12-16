// Helper threads of the prototype under Node (ledger record 22): do they compute the same thing as one
// thread, bit for bit, and how much faster is an update with them?
//
//   node scripts/implicit-pressure/measure-threads.mjs [most helpers] [same | time | all]
//
// The helpers default to the cores of this machine less one, three at most. Each line of times is the
// mean compute time of a 1/120 s update (best of three runs of 5 s) with 0, 1, 2 ... helpers keeping
// watch, and what the two loops that are shared out (particles to grid, grid to particles) took per step.
import os from 'node:os';
import { Worker } from 'node:worker_threads';

const here = new URL('.', import.meta.url);
const most = Number(process.argv[2] ?? Math.max(1, Math.min(3, os.availableParallelism() - 1)));
const what = process.argv[3] ?? 'all';
// Two copies of the module: one keeps its box to itself, the other in shared memory.
const plain = await import(new URL('./mac-apic.mjs?plain', here).href), shared = await import(new URL('./mac-apic.mjs', here).href);
const memory = new SharedArrayBuffer(shared.MEMORY_BYTES);
shared.shareMemory(memory);
const workers = Array.from({ length: most }, (_, index) => new Worker(new URL('./helper.mjs', here), { workerData: { memory, index } }));
const G = 9.81;
const shake = (g, hz) => { const pull = [0, -G]; return (time) => { pull[0] = g * G * Math.sin(2 * Math.PI * hz * time); return pull; }; };
const pipe = [{ flow: 0.003, capacity: 0.0005, inlets: [{ x: 0.05, y: 0.03, radius: 0.01 }], outlets: [{ x: 0.15, y: 0.17, radius: 0.01 }] }];
const first = shared.createSimulation({});
const started = performance.now();
while (first.threads.helpers < most) {
	if (performance.now() - started > 10000) throw new Error('the helpers did not start');
	await new Promise((resolve) => setTimeout(resolve, 20));
}
console.log(`${os.availableParallelism()} cores (${os.cpus()[0]?.model ?? 'unknown'}), ${first.threads.helpers} helpers`);
let different = false;

if (what !== 'time') {
	const cases = [
		['box, shake 2 g 0.8 Hz', { arrangement: 'columns' }, shake(2, 0.8)],
		['box, water, shake', { liquids: ['water'] }, shake(0.5, 2)],
		['circle, shake', { shape: 'circle', arrangement: 'columns' }, shake(2, 0.8)],
		['box, pump', {}, shake(0, 1), pipe],
		['circle, pump, shake', { shape: 'circle' }, shake(0.5, 2), pipe]
	];
	for (const [name, options, pull, pipes] of cases) {
		const results = [];
		for (let helpers = 1; helpers <= most; helpers += 1) {
			const one = plain.createSimulation(options), many = shared.createSimulation(options);
			if (pipes) { one.pipes.set(pipes); many.pipes.set(pipes); }
			many.threads.use(helpers, true);
			let at = -1;
			for (let update = 0; update < 240 && at < 0; update += 1) {
				one.update(pull); many.update(pull);
				// Helpers put to sleep leave every piece to this thread; woken, they take pieces again.
				if (update === 120) many.threads.use(helpers, false);
				if (update === 180) many.threads.use(helpers, true);
				if (one.state.n !== many.state.n) { at = update; break; }
				for (const key of ['x', 'y', 'vx', 'vy', 'cux', 'cvy', 'kind']) {
					const a = one.state[key], b = many.state[key];
					for (let p = 0; p < a.length; p += 1) if (a[p] !== b[p]) { at = update; break; }
					if (at >= 0) break;
				}
			}
			many.threads.use(0, false);
			if (at >= 0) different = true;
			results.push(at < 0 ? `${helpers}: identical` : `${helpers}: DIFFERENT at update ${at}`);
		}
		console.log(`${name.padEnd(24)} helpers ${results.join(', ')} (240 updates against one thread)`);
	}
}

if (what !== 'same') {
	const cases = [
		['rest', {}, shake(0, 1)],
		['shake 0.5 g 2 Hz', {}, shake(0.5, 2)],
		['shake 2 g 0.8 Hz', { arrangement: 'columns' }, shake(2, 0.8)],
		['circle, shake 2 g 0.8 Hz', { shape: 'circle', arrangement: 'columns' }, shake(2, 0.8)]
	];
	for (const [name, options, pull] of cases) {
		const row = [];
		for (let helpers = 0; helpers <= most; helpers += 1) {
			let best = [Infinity, 0, 0];
			for (let round = 0; round < 3; round += 1) {
				const simulation = shared.createSimulation(options);
				simulation.threads.use(helpers, true);
				const from = performance.now();
				for (let update = 0; update < 600; update += 1) simulation.update(pull);
				const ms = (performance.now() - from) / 600;
				if (ms < best[0]) best = [ms, (simulation.spent.transfer / simulation.stats.steps) * 1000, (simulation.spent.advect / simulation.stats.steps) * 1000];
				simulation.threads.use(0, false);
			}
			row.push(best);
		}
		console.log(`${name.padEnd(24)} ${row.map(([ms, transfer, advect], helpers) => `${helpers}: ${ms.toFixed(3)} ms x${(row[0][0] / ms).toFixed(2)} (${transfer.toFixed(0)} + ${advect.toFixed(0)} µs)`).join(' | ')}`);
	}
}
for (const worker of workers) await worker.terminate();
console.log(different ? 'DIFFERENT from one thread' : what === 'time' ? 'done' : 'the same as one thread, bit for bit');
process.exit(different ? 1 : 0);
