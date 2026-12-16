// Checks the prototype itself (mac-apic.mjs) for what ledger record 22 added: the round wall, the pipes
// and the helper threads; for what record 23 put right in how an outlet lets the liquid out; and for
// the outlets of record 24 that scatter it as a shower head does. Run it after changing the solver:
//
//   node scripts/implicit-pressure/check-solver.mjs
//
// (check-viewer.mjs checks the page's engine on top of it; compare-solvers.mjs times two versions.)
import os from 'node:os';
import { Worker } from 'node:worker_threads';

const here = new URL('.', import.meta.url);
const load = (file, tag) => import(new URL(`${file}?${tag}`, here).href);
const solver = await load('./mac-apic.mjs', 'plain');
const G = 9.81, AREA = 0.0025 ** 2;
const down = () => [0, -G];
const shake = (g, hz) => (time) => [g * G * Math.sin(2 * Math.PI * hz * time), -G];
let failures = 0;
const check = (name, ok, detail = '') => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${detail ? ` — ${detail}` : ''}`); if (!ok) failures += 1; };
/** The update at which two simulations first differ in a bit of their particles, or -1. */
const firstDifference = (one, other, pull, updates) => {
	for (let update = 0; update < updates; update += 1) {
		one.update(pull); other.update(pull);
		if (one.state.n !== other.state.n) return update;
		for (const key of ['x', 'y', 'vx', 'vy', 'cux', 'cuy', 'cvx', 'cvy', 'kind']) {
			const a = one.state[key], b = other.state[key];
			for (let p = 0; p < a.length; p += 1) if (a[p] !== b[p]) return update;
		}
	}
	return -1;
};
const speeds = (simulation) => {
	const { n, x, y, vx, vy } = simulation.state;
	let sum = 0, fastest = 0, farthest = 0;
	for (let p = 0; p < n; p += 1) { const v2 = vx[p] ** 2 + vy[p] ** 2; sum += v2; fastest = Math.max(fastest, v2); farthest = Math.max(farthest, Math.hypot(x[p] - 0.1, y[p] - 0.1)); }
	return { rms: Math.sqrt(sum / n) * 1000, fastest: Math.sqrt(fastest) * 1000, farthest: farthest * 1000 };
};
const pipe = (extra = {}) => [{ flow: 0.003, capacity: 0.0005, inlets: [{ x: 0.05, y: 0.03, radius: 0.01 }], outlets: [{ x: 0.15, y: 0.17, radius: 0.01 }], ...extra }];
// The page's two ways of scattering what an outlet lets out (record 24).
const SHOWER = { spread: 0.47, open: 0.2 }, WIDE = { spread: 1.2, open: 0.15 };

// 1. The box without pipes computes what it did before record 22 (the solver of records 17 to 19), bit for bit.
{
	const before = await load('./reference/mac-apic.record19.mjs', 'reference');
	for (const [name, options, pull] of [['layered at rest', {}, down], ['columns, shake 2 g 0.8 Hz', { arrangement: 'columns' }, shake(2, 0.8)], ['water, shake 0.5 g 2 Hz', { liquids: ['water'] }, shake(0.5, 2)]]) {
		const at = firstDifference(before.createSimulation(options), solver.createSimulation(options), pull, 120);
		check(`the box is unchanged: ${name}`, at < 0, at < 0 ? '' : `differs at update ${at}`);
	}
}
// 2. The loops cut into the pieces that helper threads take give the same bits as the plain loops.
{
	const cut = await load('./mac-apic.mjs', 'pieces');
	for (const [name, options, pull, pipes] of [['box, shake', { arrangement: 'columns' }, shake(2, 0.8)], ['circle, shake', { shape: 'circle', arrangement: 'columns' }, shake(2, 0.8)], ['circle, pump, shake', { shape: 'circle' }, shake(0.5, 2), pipe({ outlets: [{ x: 0.13, y: 0.16, radius: 0.01 }], inlets: [{ x: 0.1, y: 0.02, radius: 0.01 }] })], ['box, shower, shake', {}, shake(0.5, 2), pipe({ outlets: [{ x: 0.15, y: 0.17, radius: 0.01, ...SHOWER }] })]]) {
		const whole = solver.createSimulation(options), pieces = cut.createSimulation({ ...options, pieces: true });
		if (pipes) { whole.pipes.set(pipes); pieces.pipes.set(pipes); }
		const at = firstDifference(whole, pieces, pull, 180);
		check(`in pieces, the same bits: ${name}`, at < 0, at < 0 ? '' : `differs at update ${at}`);
	}
}
// 3. The round wall: nothing leaves it, a liquid at rest stays at rest, and it fills by area.
{
	const rest = solver.createSimulation({ shape: 'circle' });
	const centroid = rest.diagnostics().centroidMm;
	for (let update = 0; update < 480; update += 1) rest.update(down);
	const still = speeds(rest), settled = rest.diagnostics();
	check('round wall: three liquids at rest stay at rest', still.rms < 2 && still.fastest < 15, `rms ${still.rms.toFixed(2)} mm/s, fastest ${still.fastest.toFixed(0)} mm/s after 4 s`);
	check('round wall: the liquid keeps its place and its layers', Math.abs(settled.centroidMm - centroid) < 1 && settled.liquids.every((liquid) => liquid.purity > 0.9), `centroid ${centroid.toFixed(2)} → ${settled.centroidMm.toFixed(2)} mm, purity ${settled.liquids.map((liquid) => liquid.purity.toFixed(2)).join(' ')}`);
	check('round wall: 70% of the circle is 70% of the particles a full one holds', Math.abs(rest.state.n / solver.createSimulation({ shape: 'circle', fill: 1 }).state.n - 0.7) < 0.01);
	const water = solver.createSimulation({ shape: 'circle', liquids: ['water'] });
	for (let update = 0; update < 480; update += 1) water.update(down);
	check('round wall: water at rest only trembles', speeds(water).rms < 6, `rms ${speeds(water).rms.toFixed(2)} mm/s after 4 s`);
	const rough = solver.createSimulation({ shape: 'circle', arrangement: 'columns' });
	let farthest = 0, most = 0;
	const turned = (time) => { const angle = (2 * Math.PI * time) / 4; return [G * Math.sin(angle) + 2 * G * Math.sin(2 * Math.PI * 0.8 * time), -G * Math.cos(angle)]; };
	for (let update = 0; update < 480; update += 1) { most = Math.max(most, rough.update(turned)); if (update % 8 === 0) farthest = Math.max(farthest, speeds(rough).farthest); }
	check('round wall: shaken and turned, every particle stays inside and the steps stay few', farthest <= 100 && most <= 12 && rough.stats.unconverged === 0, `farthest ${farthest.toFixed(4)} mm, ${most} steps at most`);
}
// 4. Pipes: every particle is kept, the pump's rate is met in liquid and in air, and a stopped pump moves nothing.
{
	const passed = (simulation, port) => simulation.pipes.read().ports[port].passed.reduce((sum, count) => sum + count, 0);
	for (const [name, options, pipes] of [
		['box, outlet in the air', {}, pipe()],
		['box, outlet in the liquid', {}, pipe({ outlets: [{ x: 0.15, y: 0.03, radius: 0.01 }] })],
		['circle, outlet in the air', { shape: 'circle' }, pipe({ inlets: [{ x: 0.1, y: 0.02, radius: 0.01 }], outlets: [{ x: 0.13, y: 0.16, radius: 0.01 }] })]
	]) {
		const simulation = solver.createSimulation(options), n = simulation.state.n;
		simulation.pipes.set(pipes);
		let kept = true, most = 0;
		for (let update = 0; update < 240; update += 1) { most = Math.max(most, simulation.update(down)); kept &&= simulation.state.n + simulation.pipes.read().pipes[0].held === n; }
		const from = [passed(simulation, 0), passed(simulation, 1)];
		for (let update = 0; update < 240; update += 1) { most = Math.max(most, simulation.update(down)); kept &&= simulation.state.n + simulation.pipes.read().pipes[0].held === n; }
		const rates = [0, 1].map((port) => ((passed(simulation, port) - from[port]) * AREA) / 2);
		check(`pipes keep every particle: ${name}`, kept && simulation.state.n < n);
		check(`pipes pass the pump's rate: ${name}`, rates.every((rate) => Math.abs(rate / 0.003 - 1) < 0.05) && most <= 8, `in ${(rates[0] * 1e4).toFixed(1)}, out ${(rates[1] * 1e4).toFixed(1)} of 30 cm2/s, ${most} steps at most`);
		simulation.pipes.set(pipes.map((entry) => ({ ...entry, flow: 0 })));
		const stopped = simulation.state.exchanges, held = simulation.pipes.read().pipes[0].held;
		for (let update = 0; update < 120; update += 1) simulation.update(down);
		check(`a stopped pump moves nothing and the pipe keeps what it holds: ${name}`, simulation.state.exchanges === stopped && simulation.pipes.read().pipes[0].held === held && held >= 80);
	}
	// Record 23. What an outlet in the air lets out falls: nothing in the box moves faster than the pump's
	// push through the mouth and the drop to the pool give. (Until then every particle took the speed of
	// the stream below it and fell further: 3.6 m/s at 30 cm2/s, 4.6 m/s at 60, in 3 to 5 steps an update.)
	for (const flow of [0.003, 0.006]) {
		const simulation = solver.createSimulation({});
		simulation.pipes.set(pipe({ flow }));
		let fastest = 0, most = 0;
		for (let update = 0; update < 360; update += 1) { most = Math.max(most, simulation.update(down)); fastest = Math.max(fastest, speeds(simulation).fastest); }
		check(`an outlet in the air lets the liquid fall, it does not shoot it: ${flow * 1e4} cm2/s`, fastest < 1300 && most <= 2, `fastest ${(fastest / 1000).toFixed(2)} m/s, ${most} steps at most`);
	}
	// The smallest mouth the page offers, in liquid, at the largest flow. (Until record 23 it passed half and the pipe kept the rest: 119 cm2 after 4 s.)
	{
		const simulation = solver.createSimulation({}), n = simulation.state.n;
		simulation.pipes.set(pipe({ flow: 0.006, outlets: [{ x: 0.15, y: 0.05, radius: 0.005 }] }));
		for (let update = 0; update < 120; update += 1) simulation.update(down);
		const from = [passed(simulation, 0), passed(simulation, 1)];
		let kept = true;
		for (let update = 0; update < 240; update += 1) { simulation.update(down); kept &&= simulation.state.n + simulation.pipes.read().pipes[0].held === n; }
		const rates = [0, 1].map((port) => ((passed(simulation, port) - from[port]) * AREA) / 2), held = simulation.pipes.read().pipes[0].held * AREA;
		check('a mouth 10 mm wide in the liquid passes 60 cm2/s', kept && rates.every((rate) => Math.abs(rate / 0.006 - 1) < 0.05) && held < 0.00065, `in ${(rates[0] * 1e4).toFixed(1)}, out ${(rates[1] * 1e4).toFixed(1)} of 60 cm2/s, the pipe holds ${(held * 1e4).toFixed(1)} cm2`);
	}
	// An outlet that can let nothing out (here it lies outside the round wall) slows the pump to a stop: the pipe does not swallow the box.
	{
		const simulation = solver.createSimulation({ shape: 'circle' }), n = simulation.state.n;
		simulation.pipes.set(pipe({ inlets: [{ x: 0.1, y: 0.02, radius: 0.01 }], outlets: [{ x: 0.012, y: 0.012, radius: 0.01 }] }));
		for (let update = 0; update < 240; update += 1) simulation.update(down);
		const from = passed(simulation, 0);
		for (let update = 0; update < 120; update += 1) simulation.update(down);
		const held = simulation.pipes.read().pipes[0].held;
		check('a shut outlet stops the pump and the pipe holds little more than its volume', passed(simulation, 0) - from <= 1 && held * AREA < 0.0008 && held * AREA > 0.0005 && simulation.state.n + held === n, `the pipe holds ${(held * AREA * 1e4).toFixed(1)} of the box's ${(n * AREA * 1e4).toFixed(0)} cm2`);
	}
	// Record 24. An outlet that scatters the liquid as a shower head does: the pump's rate still passes and
	// every particle is kept, in the air and in the liquid; what falls from it is several times as wide
	// as what falls in one piece; and its drops leave no faster than the shower may let them (plus the fall).
	{
		/** After a second of pumping, three more: the rates through the two ports, and how wide the falling liquid is halfway between the mouth and the pool. */
		const pumped = (options, pipes, halfway) => {
			const simulation = solver.createSimulation(options), n = simulation.state.n;
			simulation.pipes.set(pipes);
			let kept = true, most = 0, fastest = 0, width = 0, seen = 0, from = null;
			for (let update = 0; update < 480; update += 1) {
				most = Math.max(most, simulation.update(down));
				kept &&= simulation.state.n + simulation.pipes.read().pipes[0].held === n;
				if (update === 119) from = [passed(simulation, 0), passed(simulation, 1)];
				if (update < 120) continue;
				fastest = Math.max(fastest, speeds(simulation).fastest);
				const { x, y } = simulation.state;
				let left = Infinity, right = -Infinity;
				for (let p = 0; p < simulation.state.n; p += 1) if (Math.abs(y[p] - halfway) < 0.004) { left = Math.min(left, x[p]); right = Math.max(right, x[p]); }
				if (right > left) { width += right - left; seen += 1; }
			}
			return { kept, most, fastest, width: seen > 0 ? (width / seen) * 1000 : 0, rates: [0, 1].map((port) => ((passed(simulation, port) - from[port]) * AREA) / 3) };
		};
		const told = (result) => `in ${(result.rates[0] * 1e4).toFixed(1)}, out ${(result.rates[1] * 1e4).toFixed(1)} of 30 cm2/s, ${result.most} steps at most`;
		const near = (result) => result.kept && result.rates.every((rate) => Math.abs(rate / 0.003 - 1) < 0.05);
		const piece = pumped({}, pipe(), 0.155), shower = pumped({}, pipe({ outlets: [{ x: 0.15, y: 0.17, radius: 0.01, ...SHOWER }] }), 0.155), wide = pumped({}, pipe({ outlets: [{ x: 0.15, y: 0.17, radius: 0.01, ...WIDE }] }), 0.155);
		check('a shower in the air passes the pump\'s rate and keeps every particle', near(shower) && near(wide) && shower.most <= 3 && wide.most <= 3, `${told(shower)}; wide: ${told(wide)}`);
		check('a shower scatters what falls from it', piece.width < 9 && shower.width > 2.5 * piece.width && wide.width > 1.2 * shower.width, `halfway to the pool the liquid is ${piece.width.toFixed(0)} mm wide in one piece, ${shower.width.toFixed(0)} mm as a shower, ${wide.width.toFixed(0)} mm scattered wide`);
		// 0.75 m/s through a fifth of a mouth 20 mm wide, and 0.4 m/s more from the fall to the pool.
		check('a shower\'s drops leave at the speed its nozzles give them', shower.fastest > 1000 && shower.fastest < 1400 && wide.fastest < 1700, `fastest ${(shower.fastest / 1000).toFixed(2)} m/s as a shower, ${(wide.fastest / 1000).toFixed(2)} m/s scattered wide (${(piece.fastest / 1000).toFixed(2)} m/s in one piece)`);
		const under = pumped({}, pipe({ outlets: [{ x: 0.15, y: 0.05, radius: 0.01, ...SHOWER }] }), 0.155);
		const round = pumped({ shape: 'circle' }, pipe({ inlets: [{ x: 0.1, y: 0.02, radius: 0.01 }], outlets: [{ x: 0.13, y: 0.16, radius: 0.01, ...WIDE }] }), 0.15);
		check('a shower in the liquid, and one in the round wall, pass the pump\'s rate', near(under) && near(round) && under.most <= 3 && round.most <= 3, `${told(under)}; circle: ${told(round)}`);
		// The smallest mouth at the largest flow would leave at 3 m/s: the shower lets it out at 1.5.
		const small = pumped({}, [{ flow: 0.006, capacity: 0.0005, inlets: [{ x: 0.05, y: 0.03, radius: 0.01 }], outlets: [{ x: 0.15, y: 0.17, radius: 0.005, ...SHOWER }] }], 0.155);
		check('a small shower at the largest flow stays within three steps an update', small.kept && small.rates.every((rate) => Math.abs(rate / 0.006 - 1) < 0.05) && small.most <= 3 && small.fastest < 2100, `in ${(small.rates[0] * 1e4).toFixed(1)}, out ${(small.rates[1] * 1e4).toFixed(1)} of 60 cm2/s, fastest ${(small.fastest / 1000).toFixed(2)} m/s, ${small.most} steps at most`);
		const read = solver.createSimulation({});
		read.pipes.set(pipe({ outlets: [{ x: 0.15, y: 0.17, radius: 0.01, ...SHOWER }, { x: 0.1, y: 0.17, radius: 0.01 }] }));
		const ports = read.pipes.read().ports;
		check('ports tell how they let the liquid out: an inlet and a plain outlet in one piece', ports[0].spread === 0 && ports[0].open === 1 && ports[1].spread === 0.47 && ports[1].open === 0.2 && ports[2].spread === 0 && ports[2].open === 1);
	}
	// Two pipes, ports of unequal number, one port moved while the pumps run.
	const several = solver.createSimulation({}), n = several.state.n;
	const set = (time) => several.pipes.set([
		{ flow: 0.003, capacity: 0.0003, inlets: [{ x: 0.04, y: 0.03, radius: 0.008 }, { x: 0.04 + 0.02 * Math.sin(time), y: 0.1, radius: 0.012 }], outlets: [{ x: 0.1, y: 0.18, radius: 0.01 }] },
		{ flow: 0.002, capacity: 0, inlets: [{ x: 0.16, y: 0.05, radius: 0.01 }], outlets: [{ x: 0.15, y: 0.16, radius: 0.006 }, { x: 0.18, y: 0.12, radius: 0.015 }] }
	]);
	set(0);
	let kept = true, most = 0;
	for (let update = 1; update <= 720; update += 1) {
		if (update % 6 === 0) set(update / 120);
		most = Math.max(most, several.update(down));
		const read = several.pipes.read();
		kept &&= several.state.n + read.pipes.reduce((sum, entry) => sum + entry.held, 0) === n;
	}
	check('two pipes with two inlets and two outlets, a port moving: every particle kept, no update blown up', kept && most <= 8 && several.state.x.length === several.state.n, `${most} steps at most`);
	const before = several.pipes.read();
	several.pipes.set([]);
	check('a pipe taken away: what it held is counted as lost', several.pipes.read().lost === before.pipes.reduce((sum, entry) => sum + entry.held, 0) && several.pipes.read().lost > 0);
}
// 5. Helper threads: the same bits as one thread, whoever takes which piece.
if (typeof SharedArrayBuffer === 'function') {
	const shared = await load('./mac-apic.mjs', 'shared');
	const memory = new SharedArrayBuffer(shared.MEMORY_BYTES);
	shared.shareMemory(memory);
	const wanted = Math.max(1, Math.min(3, os.availableParallelism() - 1));
	const workers = Array.from({ length: wanted }, (_, index) => new Worker(new URL('./helper.mjs', here), { workerData: { memory, index } }));
	const first = shared.createSimulation({});
	for (const from = performance.now(); first.threads.helpers < wanted && performance.now() - from < 10000;) await new Promise((resolve) => setTimeout(resolve, 20));
	check(`helper threads join (${wanted})`, first.threads.helpers === wanted);
	for (const [name, options, pull, pipes] of [['box, shake', { arrangement: 'columns' }, shake(2, 0.8)], ['circle, pump, shake', { shape: 'circle' }, shake(0.5, 2), pipe({ outlets: [{ x: 0.13, y: 0.16, radius: 0.01 }], inlets: [{ x: 0.1, y: 0.02, radius: 0.01 }] })], ['box, shower, shake', {}, shake(0.5, 2), pipe({ outlets: [{ x: 0.15, y: 0.17, radius: 0.01, ...SHOWER }] })]]) {
		const one = solver.createSimulation(options), many = shared.createSimulation(options);
		if (pipes) { one.pipes.set(pipes); many.pipes.set(pipes); }
		many.threads.use(wanted, true);
		const at = firstDifference(one, many, pull, 180);
		many.threads.use(0, false);
		check(`with ${wanted} helper(s), the same bits as one thread: ${name}`, at < 0, at < 0 ? '' : `differs at update ${at}`);
	}
	for (const worker of workers) await worker.terminate();
} else console.log('skip helper threads: no SharedArrayBuffer here');

console.log(failures === 0 ? 'all checks passed' : `${failures} checks FAILED`);
process.exit(failures === 0 ? 0 : 1);
