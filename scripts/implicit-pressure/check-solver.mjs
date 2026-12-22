// Checks the prototype itself (mac-apic.mjs) for what ledger record 22 added: the round wall, the pipes
// and the helper threads; for what record 23 put right in how an outlet lets the liquid out; for the
// outlets of record 24 that scatter it as a shower head does; for the waterwheel of record 25; and for
// its thin paddles, and the drops that lie on a paddle, of record 26; for the bearing's load of record 27; and
// for the rubber bag of record 28 (stage 1: a closed bag in the air), and of records 32 and 33 (a bag in the liquid of the box).
// Run it after changing the solver:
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
// The wheel where the page puts one: under the outlet of `pipe()`, a little to the left (record 25).
const WHEEL = { x: 0.13, y: 0.128, radius: 0.03 };
/** How far outside the wheel a point is (negative: inside it), from the wheel as `wheel.read()` gives it. */
const outsideWheel = (wheel, px, py) => {
	const rx = px - wheel.x, ry = py - wheel.y, lx = rx * wheel.cos + ry * wheel.sin, ly = ry * wheel.cos - rx * wheel.sin;
	let least = Math.hypot(lx, ly) - wheel.hub;
	for (let k = 0; k < wheel.paddles; k += 1) {
		const angle = (2 * Math.PI * k) / wheel.paddles, along = lx * Math.cos(angle) + ly * Math.sin(angle), across = Math.abs(Math.cos(angle) * ly - Math.sin(angle) * lx) - wheel.thickness / 2;
		const beyond = Math.max(-along, along - wheel.radius);
		least = Math.min(least, beyond > 0 || across > 0 ? Math.hypot(Math.max(beyond, 0), Math.max(across, 0)) : Math.max(beyond, across));
	}
	return least;
};
/** The particle deepest in the wheel: how far outside it lies, in mm (negative: inside). */
const deepest = (simulation) => {
	const { n, x, y } = simulation.state, wheel = simulation.wheel.read();
	let least = Infinity;
	for (let p = 0; p < n; p += 1) least = Math.min(least, outsideWheel(wheel, x[p], y[p]));
	return least * 1000;
};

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
	for (const [name, options, pull, pipes, wheel] of [['box, shake', { arrangement: 'columns' }, shake(2, 0.8)], ['circle, shake', { shape: 'circle', arrangement: 'columns' }, shake(2, 0.8)], ['circle, pump, shake', { shape: 'circle' }, shake(0.5, 2), pipe({ outlets: [{ x: 0.13, y: 0.16, radius: 0.01 }], inlets: [{ x: 0.1, y: 0.02, radius: 0.01 }] })], ['box, shower, shake', {}, shake(0.5, 2), pipe({ outlets: [{ x: 0.15, y: 0.17, radius: 0.01, ...SHOWER }] })], ['box, pump, wheel, shake', {}, shake(0.5, 2), pipe(), WHEEL], ['box, pump, thin wheel, shake', {}, shake(0.5, 2), pipe(), { ...WHEEL, thickness: 0.003 }]]) {
		const whole = solver.createSimulation(options), pieces = cut.createSimulation({ ...options, pieces: true });
		if (wheel) { whole.wheel.set(wheel); pieces.wheel.set(wheel); }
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
// 5. The waterwheel (record 25): a wall that turns, by a motor or by the liquid.
{
	const N = 40, H = 0.005, turns = (simulation) => simulation.wheel.read().turned / (2 * Math.PI);
	// On the grid the wheel is what its shape covers: the open share of every face and what its closed part
	// sweeps, against 400 points along the face. (Faces that the points put within a hundredth of the share
	// at which a face is closed whole are left out: there the two may fall on different sides.)
	{
		let worstShare = 0, worstSweep = 0, worstSum = 0, worstShut = 0, faces = 0;
		for (const [direction, paddles, x, y] of [[[1, 0.3], 6, 0.1013, 0.0987], [[0.3, 1], 4, 0.0712, 0.1203], [[1, 0.77], 8, 0.1107, 0.0911], [[-0.2, 1], 5, 0.0903, 0.1109]]) {
			const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.9 });
			simulation.wheel.set({ x, y, paddles, direction, drive: 'motor', speed: 0 });
			simulation.update(down);
			const wheel = simulation.wheel.read(), { wall, wheel: laid } = simulation.inner, S = 400;
			const within = (px, py) => outsideWheel(wheel, px, py) <= 0;
			for (let j = 0; j <= N; j += 1) {
				for (let i = 0; i <= N; i += 1) {
					// The upright face at the left of cell (i, j) and the level one at its bottom.
					for (const upright of [true, false]) {
						if (upright ? j === N : i === N) continue;
						let closed = 0, moment = 0;
						for (let m = 0; m < S; m += 1) {
							const at = (m + 0.5) / S, px = upright ? i * H : (i + at) * H, py = upright ? (j + at) * H : j * H;
							if (within(px, py)) { closed += 1; moment += upright ? py - wheel.y : px - wheel.x; }
						}
						let open = 1 - closed / S, sweep = ((upright ? -1 : 1) * moment) / S / H;
						if (Math.abs(open - 0.1) < 0.01) continue;
						if (open < 0.1) { open = 0; sweep = ((upright ? -1 : 1) * ((upright ? (j + 0.5) * H - wheel.y : (i + 0.5) * H - wheel.x))) / H; }
						const k = upright ? j * (N + 1) + i : j * N + i;
						worstShare = Math.max(worstShare, Math.abs(open - (upright ? wall.uOpen : wall.vOpen)[k]));
						worstSweep = Math.max(worstSweep, Math.abs(sweep - (upright ? laid.uSweep : laid.vSweep)[k]));
						faces += closed > 0 ? 1 : 0;
					}
				}
			}
			let sum = 0;
			for (let c = 0; c < N * N; c += 1) { sum += laid.s[c]; if (!wall.inside[c]) worstShut = Math.max(worstShut, Math.abs(laid.s[c])); }
			worstSum = Math.max(worstSum, Math.abs(sum));
		}
		check('the wheel on the grid is what its shape covers', worstShare < 0.006 && worstSweep < 0.03 && worstSum < 1e-10 && worstShut === 0 && faces > 400, `${faces} faces: open shares within ${worstShare.toFixed(4)}, sweeps within ${worstSweep.toFixed(4)}; all cells together sweep ${worstSum.toExponential(1)}, cells closed whole ${worstShut}`);
	}
	// Taken out again, nothing of it is left on the grids.
	{
		const simulation = solver.createSimulation({});
		simulation.wheel.set({ x: 0.1, y: 0.1, paddles: 8 });
		for (let update = 0; update < 60; update += 1) simulation.update(shake(0.5, 2));
		simulation.wheel.set(null);
		const { wall, wheel } = simulation.inner;
		const same = (a, b) => a.every((value, index) => value === b[index]), none = (a) => a.every((value) => value === 0);
		const clean = same(wall.uOpen, wall.uOwn) && same(wall.vOpen, wall.vOwn) && same(wall.inside, wall.insideOwn) && same(wall.room, wall.roomOwn) && wall.uPerOpen.every((value, k) => value === (wall.uOwn[k] > 0 ? 1 / wall.uOwn[k] : 0)) && none(wheel.uSweep) && none(wheel.vSweep) && none(wheel.s) && none(wheel.covered) && wheel.reach.every((value) => value === 1);
		for (let update = 0; update < 60; update += 1) simulation.update(shake(0.5, 2));
		check('a wheel taken out leaves the grids as the outer wall alone has them', clean && simulation.wheel.read() === null && simulation.state.n === 4480 && speeds(simulation).farthest < 142);
		let refused = false;
		try { simulation.wheel.set({ paddles: 7 }); } catch { refused = true; }
		check('a wheel of seven paddles is refused', refused && simulation.wheel.read() === null);
	}
	// A free wheel deep in still water has no reason to turn.
	{
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.8 }), n = simulation.state.n;
		simulation.wheel.set({ x: 0.1, y: 0.08, direction: [1, 0.3] });
		let quickest = 0;
		for (let update = 0; update < 480; update += 1) { simulation.update(down); if (update >= 120) quickest = Math.max(quickest, Math.abs(simulation.wheel.read().speed)); }
		const still = speeds(simulation), wheel = simulation.wheel.read();
		check('a free wheel deep in still water stays as it stands, and the water at rest', simulation.state.n === n && still.rms < 4 && quickest < 0.3 && Math.abs(wheel.turned) < 0.5 && deepest(simulation) > -0.05, `water rms ${still.rms.toFixed(2)} mm/s; the wheel turned ${wheel.turned.toFixed(3)} rad in 4 s, ${quickest.toFixed(3)} rad/s at most after the first second`);
	}
	// A motor turns it at its speed whatever the liquid does; the liquid makes way and none of it gets into the wheel.
	{
		const simulation = solver.createSimulation({}), n = simulation.state.n;
		simulation.wheel.set({ x: 0.1, y: 0.14, drive: 'motor', speed: 5 });
		let most = 0, least = Infinity, fastest = 0;
		for (let update = 0; update < 360; update += 1) { most = Math.max(most, simulation.update(down)); if (update % 4 === 0) { least = Math.min(least, deepest(simulation)); fastest = Math.max(fastest, speeds(simulation).fastest); } }
		const wheel = simulation.wheel.read();
		// The rational turn falls short of the angle by its cube over 12 at every step: two thousandths of a radian here.
		const angle = Math.atan2(wheel.sin, wheel.cos), short = Math.abs(((15 - angle + Math.PI) % (2 * Math.PI)) - Math.PI);
		check('a wheel turned by a motor keeps its speed and every particle, and lets none in', simulation.state.n === n && wheel.speed === 5 && Math.abs(wheel.turned - 15) < 1e-9 && short < 0.01 && least > -0.05 && most <= 2 && fastest < 900 && simulation.stats.unconverged === 0, `deepest particle ${least.toFixed(3)} mm, fastest ${fastest.toFixed(0)} mm/s (the paddles' tips: 176), ${most} steps at most, angle short by ${short.toFixed(4)} rad`);
	}
	// What a pump lets fall on a free wheel turns it the way the liquid falls; falling on the axle, it does not.
	{
		const fallen = (outletX) => {
			const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.5 }), n = simulation.state.n;
			simulation.wheel.set({ x: 0.12, y: 0.14 });
			simulation.pipes.set(pipe({ outlets: [{ x: outletX, y: 0.19, radius: 0.01 }] }));
			let kept = true, most = 0, least = Infinity;
			for (let update = 0; update < 360; update += 1) { most = Math.max(most, simulation.update(down)); kept &&= simulation.state.n + simulation.pipes.read().pipes[0].held === n; if (update % 4 === 0) least = Math.min(least, deepest(simulation)); }
			return { turns: turns(simulation), kept, most, least };
		};
		const right = fallen(0.14), left = fallen(0.1), middle = fallen(0.12);
		check('what falls on a free wheel turns it: clockwise on the right of the axle, the other way on the left', right.turns < -3 && left.turns > 3 && right.kept && left.kept && right.most <= 3 && left.most <= 3 && right.least > -0.05 && left.least > -0.05, `${right.turns.toFixed(1)} and ${left.turns.toFixed(1)} turns in 3 s, ${Math.max(right.most, left.most)} steps at most, deepest particle ${Math.min(right.least, left.least).toFixed(3)} mm`);
		// (Until record 26 the drops that lay on its paddles did not weigh on the wheel, and it stood within 0.01 turns.
		// With their weight it leans one way or the other, as a wheel under a stream on its axle does: up to 0.7 turns
		// in ten such scenes and their mirror images, half of them either way.)
		check('what falls on its axle turns it hardly at all', Math.abs(middle.turns) < 1 && middle.kept && middle.least > -0.05, `${middle.turns.toFixed(2)} turns in 3 s`);
	}
	// In the air nothing but its bearing slows a spinning wheel: by the factor 1 / (1 + friction dt) at every step.
	{
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.2 });
		simulation.wheel.set({ x: 0.1, y: 0.13, spin: 15, friction: 0.5 });
		let most = 0;
		for (let update = 0; update < 120; update += 1) most = Math.max(most, simulation.update(down));
		const speed = simulation.wheel.read().speed, expected = 15 / (1 + 0.5 / 120) ** 120;
		check('a wheel spinning in the air slows down as its bearing has it', Math.abs(speed / expected - 1) < 1e-9 && most === 1, `${speed.toFixed(4)} rad/s after a second, from 15`);
	}
	// Rough handling: a light wheel in a box shaken hard, and a wheel asked for outside the round wall.
	{
		const light = solver.createSimulation({}), n = light.state.n;
		light.wheel.set({ x: 0.07, y: 0.12, density: 50 });
		let most = 0, least = Infinity, quickest = 0;
		for (let update = 0; update < 360; update += 1) { most = Math.max(most, light.update(shake(2, 0.8))); quickest = Math.max(quickest, Math.abs(light.wheel.read().speed)); if (update % 4 === 0) least = Math.min(least, deepest(light)); }
		check('a light wheel in a box shaken hard: every particle kept and out of the wheel, no update blown up', light.state.n === n && least > -0.05 && most <= 8 && quickest < 80 && light.stats.unconverged === 0 && Number.isFinite(speeds(light).rms), `deepest particle ${least.toFixed(3)} mm, ${most} steps at most, the wheel at ${quickest.toFixed(1)} rad/s at most`);
		const round = solver.createSimulation({ shape: 'circle' }), inRound = round.state.n;
		round.wheel.set({ x: 0.19, y: 0.1, paddles: 8 });
		const wheel = round.wheel.read(), clear = 0.1 - Math.hypot(wheel.x - 0.1, wheel.y - 0.1) - Math.hypot(wheel.radius, wheel.thickness / 2);
		let farthest = 0, deep = Infinity, steps = 0;
		for (let update = 0; update < 360; update += 1) { steps = Math.max(steps, round.update(shake(2, 0.8))); if (update % 4 === 0) { deep = Math.min(deep, deepest(round)); farthest = Math.max(farthest, speeds(round).farthest); } }
		check('in the round wall the wheel is kept clear of the wall, and the liquid inside the wall and out of the wheel', clear > 0.0025 - 1e-9 && clear < 0.0026 && round.state.n === inRound && farthest <= 100 && deep > -0.05 && steps <= 8, `the wheel ${(clear * 1000).toFixed(2)} mm clear of the wall; farthest particle ${farthest.toFixed(3)} mm, deepest ${deep.toFixed(3)} mm, ${steps} steps at most`);
	}
}
// 6. Thin paddles, and drops lying on a paddle (record 26). A paddle thinner than a cell and a half is also a
// sheet along its middle: the faces it passes between are closed whole, and every cell counts the liquid of its own side.
{
	const H = 0.005, N = 40;
	// On the grid: going from cell to cell through open faces, within the paddles' reach, never leads from one
	// side of a paddle to the other. Every fourth wheel stands on the grid's lines, with paddles through the cells' centres.
	{
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.3 });
		const { wall, wheel: laid } = simulation.inner;
		let wheels = 0, joined = 0, groups = 0, thin = true;
		const group = new Int32Array(N * N), stack = new Int32Array(N * N);
		for (const paddles of [2, 4, 6, 8]) {
			for (const thickness of [0.0025, 0.003, 0.005]) {
				for (let turn = 0; turn < 12; turn += 1) {
					const onLines = turn % 4 === 0, a = 0.37 * turn + paddles;
					simulation.wheel.set({ x: onLines ? 0.1 : 0.1 + 0.0013 * turn, y: onLines ? 0.1 : 0.1 - 0.0007 * turn, radius: 0.02 + 0.01 * (turn % 4), paddles, thickness, drive: 'motor', speed: 0, direction: onLines ? [[1, 0], [1, 1], [0, 1]][(turn / 4) % 3] : [Math.cos(a), Math.sin(a)] });
					simulation.update(down);
					const wheel = simulation.wheel.read(), base = Math.atan2(wheel.sin, wheel.cos), each = (2 * Math.PI) / paddles;
					thin &&= laid.thin;
					wheels += 1;
					const within = (c) => Math.hypot(((c % N) + 0.5) * H - wheel.x, (Math.floor(c / N) + 0.5) * H - wheel.y) <= wheel.radius - 0.5 * H;
					// The sector a cell's centre lies in, or -1 where it is too close to a paddle's middle to say.
					const sector = (c) => {
						const px = ((c % N) + 0.5) * H - wheel.x, py = (Math.floor(c / N) + 0.5) * H - wheel.y;
						let t = (Math.atan2(py, px) - base) / each; t -= paddles * Math.floor(t / paddles);
						const off = Math.min(t - Math.floor(t), Math.ceil(t) - t) * each * Math.hypot(px, py);
						return off < 1e-7 ? -1 : Math.floor(t);
					};
					group.fill(-1);
					for (let start = 0; start < N * N; start += 1) {
						if (group[start] >= 0 || !within(start) || !wall.inside[start]) continue;
						let top = 0, seen = -1;
						stack[top++] = start; group[start] = start;
						while (top > 0) {
							const c = stack[--top], i = c % N, j = (c - i) / N, of = sector(c);
							if (of >= 0) { if (seen >= 0 && seen !== of) joined += 1; seen = of; }
							for (const [next, open] of [[c - 1, i > 0 ? wall.uOpen[j * (N + 1) + i] : 0], [c + 1, i < N - 1 ? wall.uOpen[j * (N + 1) + i + 1] : 0], [c - N, j > 0 ? wall.vOpen[j * N + i] : 0], [c + N, j < N - 1 ? wall.vOpen[(j + 1) * N + i] : 0]]) {
								if (open > 0 && group[next] < 0 && within(next)) { group[next] = start; stack[top++] = next; }
							}
						}
						groups += 1;
					}
				}
			}
		}
		check('thin paddles on the grid: no way from cell to cell leads through a paddle', joined === 0 && thin && wheels === 144 && groups >= 2 * wheels, `${wheels} wheels, ${groups} groups of cells joined by open faces, ${joined} of them on two sides of a paddle`);
		simulation.wheel.set({ thickness: 0.0074 });
		const below = laid.thin;
		simulation.wheel.set({ thickness: 0.0075 });
		check('a paddle of a cell and a half is laid as the thick ones of record 25 are', below && !laid.thin);
	}
	// Two paddles as a bucket: a wheel of four stands still with two of them up, a pump fills the V between them
	// for two seconds, and what does not fit runs over the tips. Laid by open shares alone, as a thick paddle is,
	// the grid lets the liquid through where the particles cannot go: nothing holds it up, and it packs into the V
	// several times denser than a liquid is.
	{
		const pump = (flow) => [{ flow, capacity: 0.0005, inlets: [{ x: 0.03, y: 0.02, radius: 0.01 }], outlets: [{ x: 0.1, y: 0.19, radius: 0.008 }] }];
		const bucket = (thickness, sheet, place) => {
			const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.35 }), n = simulation.state.n;
			simulation.wheel.set({ ...place, radius: 0.04, paddles: 4, thickness, drive: 'motor', speed: 0 });
			if (!sheet) simulation.inner.wheel.thin = false;
			simulation.pipes.set(pump(0.003));
			const wheel = simulation.wheel.read(), ux = wheel.cos, uy = wheel.sin;
			const held = () => { let inV = 0; const { n, x, y } = simulation.state; for (let p = 0; p < n; p += 1) { const rx = x[p] - wheel.x, ry = y[p] - wheel.y; if (rx * ux + ry * uy > 0 && -rx * uy + ry * ux > 0 && rx * rx + ry * ry < wheel.radius ** 2) inV += 1; } return inV; };
			let most = 0, settled = 0, least = Infinity;
			for (let update = 1; update <= 840; update += 1) {
				if (update === 241) simulation.pipes.set(pump(0));
				most = Math.max(most, simulation.update(down));
				if (update === 360) settled = held();
				if (update % 6 === 0) least = Math.min(least, deepest(simulation));
			}
			return { settled, end: held(), most, least, kept: simulation.state.n + simulation.pipes.read().pipes[0].held === n, unconverged: simulation.stats.unconverged };
		};
		const off = bucket(0.003, true, { x: 0.1013, y: 0.1261, direction: [1, 0.9] }), on = bucket(0.003, true, { x: 0.1, y: 0.125, direction: [1, 1] }), leaky = bucket(0.003, false, { x: 0.1013, y: 0.1261, direction: [1, 0.9] });
		// (The V has room for 115 particles at the spacing they are seeded with.)
		const holds = (b) => b.settled > 80 && b.settled < 125 && Math.abs(b.end - b.settled) <= 4 && b.kept && b.most <= 3 && b.least > -0.05 && b.unconverged === 0;
		check('two thin paddles hold water as a bucket does', holds(off) && holds(on), `${off.settled} particles a second after the pump stopped and ${off.end} four seconds later; on the grid's lines ${on.settled} and ${on.end}`);
		check('laid by open shares alone, the same paddles do not hold it up', leaky.settled > 3 * off.settled, `${leaky.settled} particles packed into the V, where ${off.settled} fit`);
	}
	// Nothing gets through a thin paddle, in it, or lost, in a box shaken hard; and what falls on a wheel with thin paddles turns it.
	{
		const simulation = solver.createSimulation({}), n = simulation.state.n;
		simulation.wheel.set({ x: 0.11, y: 0.1, radius: 0.04, paddles: 4, thickness: 0.003 });
		const each = Math.PI / 2;
		let through = 0, most = 0, least = Infinity, quickest = 0;
		for (let update = 0; update < 480; update += 1) {
			const before = { x: Float64Array.from(simulation.state.x.subarray(0, n)), y: Float64Array.from(simulation.state.y.subarray(0, n)), wheel: simulation.wheel.read() };
			most = Math.max(most, simulation.update(shake(2, 0.8)));
			const { x, y } = simulation.state, wheel = simulation.wheel.read();
			quickest = Math.max(quickest, Math.abs(wheel.speed));
			// Seen from the wheel: from one side of a paddle's middle to the other, between the hub and 2 mm short of the tip.
			for (let p = 0; p < n; p += 1) {
				const ax = before.x[p] - wheel.x, ay = before.y[p] - wheel.y, bx = x[p] - wheel.x, by = y[p] - wheel.y;
				if (ax * ax + ay * ay > 0.05 ** 2) continue;
				const ox = ax * before.wheel.cos + ay * before.wheel.sin, oy = ay * before.wheel.cos - ax * before.wheel.sin, lx = bx * wheel.cos + by * wheel.sin, ly = by * wheel.cos - bx * wheel.sin;
				for (let k = 0; k < 4; k += 1) {
					const ex = Math.cos(k * each), ey = Math.sin(k * each), s0 = ex * oy - ey * ox, s1 = ex * ly - ey * lx;
					if ((s0 > 0) === (s1 > 0)) continue;
					const a0 = ox * ex + oy * ey, a1 = lx * ex + ly * ey, at = a0 + (s0 / (s0 - s1)) * (a1 - a0);
					if (at > wheel.hub && at < wheel.radius - 0.002) { through += 1; break; }
				}
			}
			if (update % 4 === 0) least = Math.min(least, deepest(simulation));
		}
		check('nothing gets through a thin paddle in a box shaken hard, or into it, or lost', through === 0 && simulation.state.n === n && least > -0.05 && most <= 8 && quickest < 80 && simulation.stats.unconverged === 0, `${through} particles through in 4 s, deepest ${least.toFixed(3)} mm, ${most} steps at most, the wheel at ${quickest.toFixed(1)} rad/s at most`);
		const turns = (simulation) => simulation.wheel.read().turned / (2 * Math.PI);
		const fallen = (outletX) => {
			const under = solver.createSimulation({ liquids: ['water'], fill: 0.5 }), all = under.state.n;
			under.wheel.set({ x: 0.12, y: 0.14, thickness: 0.003 });
			under.pipes.set(pipe({ outlets: [{ x: outletX, y: 0.19, radius: 0.01 }] }));
			let kept = true, steps = 0, deep = Infinity;
			for (let update = 0; update < 360; update += 1) { steps = Math.max(steps, under.update(down)); kept &&= under.state.n + under.pipes.read().pipes[0].held === all; if (update % 4 === 0) deep = Math.min(deep, deepest(under)); }
			return { turns: turns(under), kept, steps, deep };
		};
		const right = fallen(0.14), left = fallen(0.1);
		check('what falls on a wheel with thin paddles turns it: clockwise on the right of the axle, the other way on the left', right.turns < -3 && left.turns > 3 && right.kept && left.kept && right.steps <= 3 && left.steps <= 3 && right.deep > -0.05 && left.deep > -0.05, `${right.turns.toFixed(1)} and ${left.turns.toFixed(1)} turns in 3 s`);
	}
	// At rest a wheel with thin paddles stays where it stands: half in three liquids at rest, between 4 s and 8 s.
	{
		const simulation = solver.createSimulation({}), n = simulation.state.n;
		simulation.wheel.set({ x: 0.1, y: 0.14, direction: [1, 0.3], thickness: 0.003 });
		let from = 0, quickest = 0, fastest = 0, most = 0;
		for (let update = 1; update <= 960; update += 1) {
			most = Math.max(most, simulation.update(down));
			if (update === 480) from = simulation.wheel.read().turned;
			if (update > 480) { quickest = Math.max(quickest, Math.abs(simulation.wheel.read().speed)); if (update % 4 === 0) fastest = Math.max(fastest, speeds(simulation).fastest); }
		}
		const moved = simulation.wheel.read().turned - from, still = speeds(simulation);
		// (It trembles: a cell at a paddle that lies in the surface changes sides with the least turn. The thick paddles' 0.003 rad/s it does not reach.)
		check('a free wheel with thin paddles stays as it stands in liquid at rest', simulation.state.n === n && Math.abs(moved) < 0.03 && quickest < 0.6 && still.rms < 2 && fastest < 150 && most === 1 && deepest(simulation) > -0.05, `turned ${moved.toFixed(4)} rad in 4 s, ${quickest.toFixed(3)} rad/s at most; liquid rms ${still.rms.toFixed(2)} mm/s, fastest particle ${fastest.toFixed(0)} mm/s`);
	}
	// Drops left lying on a paddle that does not move come to rest. Until record 26 they gathered speed where they lay
	// (7 m/s after two and a half seconds), the steps shrank with them and the update gave up after five seconds.
	// (On level thin paddles no drop stays: nothing holds it there but the paddle, and it slides off the tip. Tilted a little, they gather at the hub.)
	for (const [name, thickness, direction] of [['thick', 0.008, [1, 0]], ['thin', 0.003, [1, 0.35]]]) {
		const pump = (flow) => [{ flow, capacity: 0.0005, inlets: [{ x: 0.03, y: 0.02, radius: 0.01 }], outlets: [{ x: 0.1, y: 0.19, radius: 0.008 }] }];
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.35 }), n = simulation.state.n;
		simulation.wheel.set({ x: 0.1013, y: 0.1261, radius: 0.04, paddles: 4, thickness, drive: 'motor', speed: 0, direction });
		simulation.pipes.set(pump(0.003));
		// On the paddles: above the axle's height less the paddles' thickness, within the wheel's reach.
		const lying = () => { let count = 0; const { x, y } = simulation.state, wheel = simulation.wheel.read(); for (let p = 0; p < simulation.state.n; p += 1) if (y[p] > wheel.y - 0.006 && Math.hypot(x[p] - wheel.x, y[p] - wheel.y) < wheel.radius + 0.004) count += 1; return count; };
		let most = 0, late = 0, lateSteps = 0, failed = '', left = 0;
		try {
			for (let update = 1; update <= 960; update += 1) {
				if (update === 181) simulation.pipes.set(pump(0));
				const steps = simulation.update(down);
				most = Math.max(most, steps);
				if (update === 300) left = lying();
				if (update > 600) { lateSteps = Math.max(lateSteps, steps); if (update % 4 === 0) late = Math.max(late, speeds(simulation).fastest); }
			}
		} catch (error) { failed = error.message; }
		check(`drops lying on ${name} paddles that stand still come to rest`, failed === '' && most <= 3 && lateSteps === 1 && late < 400 && left >= 3 && simulation.state.n + simulation.pipes.read().pipes[0].held === n, failed || `${left} particles on the wheel a second after the pump stopped and ${lying()} after 8 s, fastest particle in the last 3 s ${late.toFixed(0)} mm/s, ${most} steps at most and ${lateSteps} at the end`);
	}
}
// 7. The bearing's load (record 27): a braking torque per unit of speed, which holds a wheel back by as much
// whatever its inertia. (The rate `friction` alone held a wheel of thin paddles back by a third of what it did
// a wheel of thick ones, and the page's three loads looked alike.)
{
	// In the air the load slows a wheel at the rate load / inertia: by the factor 1 / (1 + rate dt) at every step.
	const coast = (thickness) => {
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.2 });
		simulation.wheel.set({ x: 0.1, y: 0.13, spin: 15, friction: 0, load: 0.0005, thickness });
		let most = 0;
		for (let update = 0; update < 120; update += 1) most = Math.max(most, simulation.update(down));
		const wheel = simulation.wheel.read();
		return { speed: wheel.speed, expected: 15 / (1 + 0.0005 / wheel.inertia / 120) ** 120, inertia: wheel.inertia, rate: wheel.friction, load: wheel.load, most };
	};
	const thin = coast(0.003), thick = coast(0.008);
	check('a load on the bearing slows a wheel in the air by its torque over the wheel\'s inertia', Math.abs(thin.speed / thin.expected - 1) < 1e-9 && Math.abs(thick.speed / thick.expected - 1) < 1e-9 && thin.load === 0.0005 && Math.abs(thin.rate - 0.0005 / thin.inertia) < 1e-9 && thin.inertia < 0.5 * thick.inertia && thin.speed < 0.5 * thick.speed && thin.most === 1 && thick.most === 1, `after a second, from 15 rad/s: ${thin.speed.toFixed(3)} with thin paddles (inertia ${(thin.inertia * 1e6).toFixed(0)}e-6), ${thick.speed.toFixed(3)} with thick ones (${(thick.inertia * 1e6).toFixed(0)}e-6)`);
	// Under the page's pump, at the wheel's first place: the page's heaviest load (28 N s/m^3 times the radius squared) leaves a wheel of thin paddles turning, at a fraction of its speed.
	const under = (load) => {
		const simulation = solver.createSimulation({}), n = simulation.state.n;
		simulation.pipes.set(pipe());
		simulation.wheel.set({ ...WHEEL, thickness: 0.003, friction: 0.5, load });
		let from = 0, most = 0;
		for (let update = 1; update <= 960; update += 1) { most = Math.max(most, simulation.update(down)); if (update === 360) from = simulation.wheel.read().turned; }
		return { turns: (simulation.wheel.read().turned - from) / (2 * Math.PI) / 5, most, kept: simulation.state.n + simulation.pipes.read().pipes[0].held === n };
	};
	const light = under(0), heavy = under(28 * WHEEL.radius ** 2);
	check('under the pump a heavy load leaves the wheel turning at a fraction of its speed', light.turns < -0.5 && heavy.turns < -0.03 && heavy.turns > 0.4 * light.turns && light.kept && heavy.kept && light.most <= 2 && heavy.most <= 2, `${light.turns.toFixed(2)} turns a second without a load, ${heavy.turns.toFixed(2)} with it`);
}
// 8. The rubber bag (record 28, stage 1): a closed membrane in the air that holds all the liquid. Its nodes'
// velocities are solved together with the pressure, and its stiffness is part of that solve. (Since record 30
// a pump may fill it from a tank, and since record 31 it may rub on the wall.)
{
	const bagged = (spec = {}, options = {}) => { const simulation = solver.createSimulation({ liquids: ['water'], fill: 0, ...options }); simulation.bag.set({ x: 0.1, y: 0.031, radius: 0.03, tension: 10, stiffness: 40, ...spec }); return simulation; };
	const none = () => [0, 0];
	/** How many particles lie outside the membrane (even-odd rule). */
	const outside = (simulation) => {
		const bag = simulation.bag.read(), { n, x, y } = simulation.state;
		let count = 0;
		for (let p = 0; p < n; p += 1) {
			let inside = false;
			for (let k = 0; k < bag.nodes; k += 1) { const m = (k + 1) % bag.nodes; if ((bag.y[k] > y[p]) !== (bag.y[m] > y[p]) && x[p] < bag.x[k] + ((y[p] - bag.y[k]) / (bag.y[m] - bag.y[k])) * (bag.x[m] - bag.x[k])) inside = !inside; }
			if (!inside) count += 1;
		}
		return count;
	};
	/** The share of the particles that would have to move to give every cell what its part within the membrane stands for. */
	const uneven = (simulation) => {
		const { bag, cells } = simulation.inner;
		let missing = 0;
		for (let j = 0; j < 40; j += 1) {
			for (let i = 0; i < 40; i += 1) {
				let share = 0;
				for (let b = 0; b < 4; b += 1) for (let a = 0; a < 4; a += 1) share += bag.covered[(4 * j + b) * 160 + 4 * i + a];
				if (share > 0) missing += Math.max(0, share / 4 - cells.count[j * 40 + i]);
			}
		}
		return missing / simulation.state.n;
	};
	/** Follows a bag for so many updates: the range of its area against its liquid's, the most steps in an update, speeds in mm/s. */
	const follow = (simulation, pull, updates) => {
		const liquid = simulation.bag.read().liquid;
		let low = Infinity, high = -Infinity, most = 0, rms = 0, node = 0, pressure = 0, ratio = 0, pull1 = 0, rough = 0;
		for (let update = 0; update < updates; update += 1) {
			most = Math.max(most, simulation.update(pull));
			const bag = simulation.bag.read();
			low = Math.min(low, bag.area / liquid - 1); high = Math.max(high, bag.area / liquid - 1); rms += speeds(simulation).rms; node += bag.speed * 1000;
			pressure += bag.pressure.mean; ratio += bag.tension.mean / Math.sqrt(bag.area / Math.PI); pull1 = Math.max(pull1, bag.tension.most); rough += uneven(simulation);
		}
		return { low, high, most, rms: rms / updates, node: node / updates, pressure: pressure / updates, ratio: ratio / updates, pull: pull1, uneven: rough / updates };
	};
	{
		const simulation = bagged({ y: 0.1 }), bag = simulation.bag.read();
		check('a bag is put in full: the membrane encloses the area its particles stand for', simulation.state.n > 400 && bag.nodes === 47 && Math.abs(bag.area / bag.liquid - 1) < 1e-9 && Math.abs(bag.tension.mean - 10) < 1e-9 && bag.around > bag.rest, `${simulation.state.n} particles, ${bag.nodes} nodes, ${(bag.area * 1e6).toFixed(1)} mm^2`);
	}
	for (const spec of [{ tension: 10 }, { tension: 20, radius: 0.04 }]) {
		const simulation = bagged({ y: 0.1, ...spec });
		for (let update = 0; update < 240; update += 1) simulation.update(none);
		const seen = follow(simulation, none, 360);
		check(`without gravity the pressure in a round bag is its tension over its radius (${spec.tension} N/m)`, Math.abs(seen.pressure / seen.ratio - 1) < 0.01 && seen.low > -5e-4 && seen.high < 5e-4 && seen.most === 1 && seen.rms < 0.5, `${seen.pressure.toFixed(1)} Pa against ${seen.ratio.toFixed(1)}, area ${(seen.low * 100).toFixed(3)} to ${(seen.high * 100).toFixed(3)}%, ${seen.rms.toFixed(2)} mm/s`);
	}
	{
		// In free fall nothing pushes: the membrane and the liquid fall alike, and the pressure stays the tension's.
		const simulation = bagged({ y: 0.14 });
		for (let update = 0; update < 8; update += 1) simulation.update(down);
		const bag = simulation.bag.read(), { n, vy } = simulation.state, exact = (-G * 8) / 120;
		let liquid = 0; for (let p = 0; p < n; p += 1) liquid += vy[p] / n;
		const membrane = bag.wy.reduce((sum, value) => sum + value, 0) / bag.nodes;
		check('a bag in free fall falls as its liquid does, and its pressure does not change', Math.abs(membrane / exact - 1) < 0.005 && Math.abs(liquid / exact - 1) < 0.005 && bag.pressure.most - bag.pressure.least < 0.02 * bag.pressure.mean, `${membrane.toFixed(4)} and ${liquid.toFixed(4)} m/s against ${exact.toFixed(4)}, ${bag.pressure.least.toFixed(1)} to ${bag.pressure.most.toFixed(1)} Pa`);
	}
	{
		const simulation = bagged();
		for (let update = 0; update < 720; update += 1) simulation.update(down);
		const seen = follow(simulation, down, 480), bag = simulation.bag.read();
		check('a bag on the floor comes to rest and keeps its area', seen.low > -1e-3 && seen.high < 1e-3 && seen.most === 1 && seen.rms < 1.5 && seen.node < 1 && bag.held >= 6 && outside(simulation) === 0, `area ${(seen.low * 100).toFixed(3)} to ${(seen.high * 100).toFixed(3)}%, particles ${seen.rms.toFixed(2)} mm/s, nodes ${seen.node.toFixed(2)} mm/s, ${bag.held} nodes on the floor`);
	}
	{
		// Stiff rubber takes no more steps: its stiffness is inside the pressure solve.
		const soft = follow(bagged({ stiffness: 10 }), down, 480), stiff = follow(bagged({ stiffness: 10000 }), down, 480);
		check('a bag of stiff rubber takes no more steps than one of soft rubber', soft.most === 1 && stiff.most === 1 && soft.pull < 30 && stiff.pull < 400 && stiff.low > -0.01 && soft.low > -0.01, `most steps ${soft.most} and ${stiff.most}, tension up to ${soft.pull.toFixed(1)} and ${stiff.pull.toFixed(1)} N/m`);
	}
	{
		const simulation = bagged({ y: 0.0906 }), seen = follow(simulation, down, 360);
		check('a bag dropped from 60 mm keeps its area and its particles', seen.low > -0.015 && seen.high < 0.015 && seen.most <= 3 && seen.pull < 100 && outside(simulation) === 0 && simulation.stats.unconverged === 0, `area ${(seen.low * 100).toFixed(2)} to ${(seen.high * 100).toFixed(2)}%, most steps ${seen.most}, tension up to ${seen.pull.toFixed(1)} N/m`);
	}
	{
		const simulation = bagged();
		for (let update = 0; update < 120; update += 1) simulation.update(down);
		const seen = follow(simulation, shake(0.5, 2), 600);
		check('a shaken bag keeps its area, and its particles fill it evenly', seen.low > -0.015 && seen.high < 0.015 && seen.most <= 4 && seen.uneven < 0.12 && outside(simulation) === 0 && simulation.stats.unconverged === 0, `area ${(seen.low * 100).toFixed(2)} to ${(seen.high * 100).toFixed(2)}%, most steps ${seen.most}, ${(seen.uneven * 100).toFixed(1)}% of the particles out of place`);
	}
	{
		// Record 29: a bag takes the steps it needs whatever `stepsAtMost` says. Held to two steps an update, a
		// bag shaken hard lost its liquid through the membrane (and, once, its numbers), so the solver does not
		// apply the cap to it: with and without it the same bits come out.
		const other = await load('./mac-apic.mjs', 'bag-cap');
		const free = bagged({ y: 0.07 }, { liquids: ['oil', 'water', 'syrup'] });
		const capped = other.createSimulation({ liquids: ['oil', 'water', 'syrup'], fill: 0 });
		capped.bag.set({ x: 0.1, y: 0.07, radius: 0.03, tension: 10, stiffness: 40 });
		capped.options.stepsAtMost = 2;
		let most = 0, over = 0;
		const update = capped.update;
		capped.update = (pull) => { const steps = update(pull); most = Math.max(most, steps); if (steps > 2) over += 1; return steps; };
		const at = firstDifference(free, capped, shake(2, 0.8), 240);
		const bag = capped.bag.read();
		check('a cap on the steps is not applied to a bag', at < 0 && most > 2 && over >= 5 && Math.abs(bag.area / bag.liquid - 1) < 0.02 && outside(capped) === 0, at < 0 ? `under a cap of 2, ${over} of 240 updates took more (${most} at most), area ${((bag.area / bag.liquid - 1) * 100).toFixed(2)}%` : `differs at update ${at}`);
	}
	{
		// A viscous liquid in a bag comes to rest too (the floor's faces are left alone before the viscosity).
		const simulation = bagged({}, { liquids: ['syrup'] });
		for (let update = 0; update < 720; update += 1) simulation.update(down);
		let within = 0;
		for (let update = 0; update < 240; update += 1) {
			simulation.update(down);
			const { n, vx, vy } = simulation.state; let mx = 0, my = 0, sum = 0;
			for (let p = 0; p < n; p += 1) { mx += vx[p] / n; my += vy[p] / n; }
			for (let p = 0; p < n; p += 1) sum += (vx[p] - mx) ** 2 + (vy[p] - my) ** 2;
			within += Math.sqrt(sum / n) * 1000 / 240;
		}
		check('syrup in a bag on the floor comes to rest', within < 1, `${within.toFixed(2)} mm/s about its mean`);
	}
	{
		const simulation = bagged(), n = simulation.state.n;
		for (let update = 0; update < 60; update += 1) simulation.update(down);
		simulation.bag.set(null);
		const { wall } = simulation.inner;
		let open = true; for (let k = 0; k < wall.uOpen.length; k += 1) if (wall.uOpen[k] !== 1 || wall.vOpen[k] !== 1) open = false;
		for (let update = 0; update < 120; update += 1) simulation.update(down);
		check('with the membrane taken away the liquid is left, and spreads', simulation.bag.read() === null && simulation.state.n === n && open && speeds(simulation).farthest > 60, `${simulation.state.n} particles, furthest ${speeds(simulation).farthest.toFixed(0)} mm from the middle`);
	}
	{
		// Record 30: a pipe that ends in the bag. A tank (a pipe with that one port and nothing else) fills the
		// bag at the pump's rate, the bag's area follows its liquid, and nothing is lost between the two.
		const names = ['oil', 'water', 'syrup'];
		const simulation = bagged({ y: 0.07 }, { liquids: names });
		for (let update = 0; update < 240; update += 1) simulation.update(down);
		const first = simulation.state.n, port = { bag: true, radius: 0.008 }, tank = { flow: 0.001, capacity: 0, push: 3000 }, before = simulation.bag.read();
		simulation.pipes.set([{ ...tank, content: Array.from({ length: 2 * first }, (_, index) => names[index % 3]), outlets: [port] }]);
		let low = 0, high = 0, most = 0;
		const run = (updates) => { for (let update = 0; update < updates; update += 1) { most = Math.max(most, simulation.update(down)); const bag = simulation.bag.read(), off = bag.area / bag.liquid - 1; low = Math.min(low, off); high = Math.max(high, off); } };
		const held = () => simulation.pipes.read().pipes[0].held;
		run(360);
		const filled = simulation.bag.read();
		check('a tank fills the bag at the pump\'s rate, and the bag\'s area follows its liquid', Math.abs(simulation.state.n - first - 480) <= 3 && simulation.state.n + held() === 3 * first && low > -0.005 && high < 0.005 && most === 1 && filled.tension.mean > 2 * before.tension.mean && outside(simulation) === 0,
			`${simulation.state.n - first} particles in 3 s (480 is 10 cm^2/s), area ${(100 * low).toFixed(2)} to ${(100 * high).toFixed(2)}% off, pull ${before.tension.mean.toFixed(1)} to ${filled.tension.mean.toFixed(1)} N/m`);
		run(480);
		check('the tank runs empty at three times the bag\'s liquid, and the pump stops', simulation.state.n === 3 * first && held() === 0 && simulation.bag.read().flow === 0 && low > -0.005 && high < 0.005 && most === 1, `${simulation.state.n} particles, area ${(100 * low).toFixed(2)} to ${(100 * high).toFixed(2)}%`);
		// Emptied: the liquid closes in on the hose's end as fast as particles are taken there (within 6 mm of it, as dense as seeded).
		simulation.pipes.set([{ ...tank, flow: 0.002, inlets: [port] }]);
		run(120);
		let near = 0;
		for (let update = 0; update < 120; update += 1) {
			run(1);
			const { x: mx, y: my } = simulation.bag.read().middle, { n, x, y } = simulation.state;
			for (let p = 0; p < n; p += 1) if (Math.hypot(x[p] - mx, y[p] - my) < 0.006) near += 1;
		}
		const density = near / 120 / ((Math.PI * 36) / 6.25);
		check('emptied, the liquid closes in on the hose\'s end: no hole there', density > 0.8 && density < 1.2 && low > -0.01 && high < 0.01, `${density.toFixed(2)} of the seeded density within 6 mm`);
		// Down to the liquid a membrane stretched by 1% all round would hold as a circle, and no further.
		run(1200);
		const least = simulation.state.n, emptied = simulation.bag.read(), round = (emptied.rest * emptied.rest) / (4 * Math.PI);
		run(120);
		check('it is emptied until its membrane has 1% of stretch left, and no further', simulation.state.n === least && Math.abs((least * 6.25e-6) / round - 1.02) < 0.01 && emptied.down < 0.02 && emptied.tension.least > 2 && low > -0.01 && high < 0.01 && most === 1 && least + held() === 3 * first && outside(simulation) === 0,
			`${least} particles left (${(least / first).toFixed(2)} of what it was laid with, ${((least * 6.25e-6) / round).toFixed(3)} of the circle at rest), pull ${emptied.tension.least.toFixed(1)} N/m at the least`);
	}
	{
		// Stiff rubber takes little: the pump fills against 3 kPa at the most.
		const simulation = bagged({ y: 0.07, stiffness: 1000 });
		for (let update = 0; update < 240; update += 1) simulation.update(down);
		const first = simulation.state.n;
		simulation.pipes.set([{ flow: 0.001, capacity: 0, push: 3000, content: Array.from({ length: 2 * first }, () => 'water'), outlets: [{ bag: true, radius: 0.008 }] }]);
		for (let update = 0; update < 720; update += 1) simulation.update(down);
		const bag = simulation.bag.read();
		check('a bag of stiff rubber takes only what the pump\'s push allows', simulation.state.n > 1.1 * first && simulation.state.n < 1.3 * first && bag.laplace > 2850 && bag.laplace < 3050 && bag.flow < 2e-6 && Math.abs(bag.area / bag.liquid - 1) < 0.005,
			`${(simulation.state.n / first).toFixed(2)} of its liquid, the membrane presses with ${bag.laplace.toFixed(0)} Pa`);
	}
	{
		const refused = (act) => { try { act(); return false; } catch { return true; } };
		// With a bag in the box a pipe ends in the bag; a port in the bag needs a bag; and a bag is not taken out from under its pipes.
		const inBox = refused(() => bagged().pipes.set(pipe()));
		const noBag = refused(() => solver.createSimulation({ liquids: ['water'], fill: 0.2 }).pipes.set([{ flow: 0.001, capacity: 0, outlets: [{ bag: true, radius: 0.008 }] }]));
		const tanked = bagged();
		tanked.pipes.set([{ flow: 0, capacity: 0, content: ['water', 'water'], outlets: [{ bag: true, radius: 0.008 }] }]);
		const under = refused(() => tanked.bag.set(null));
		tanked.pipes.set([]);
		tanked.bag.set(null);
		check('pipes and the bag: a port outside the bag, a port in no bag and a bag taken from under its pipes are refused', inBox && noBag && under && tanked.bag.read() === null && tanked.pipes.read().lost === 2);
	}
	// The membrane rubs on the wall (record 31): a node the wall holds is held back along it by up to `friction`
	// times the wall's push. A bag then stays where it lies, and rolls where one without friction slides.
	{
		const middle = (simulation) => { const bag = simulation.bag.read(); return bag.x.reduce((sum, x) => sum + x, 0) / bag.nodes; };
		const liquid = (simulation) => { const { n, vx, x } = simulation.state; let speed = 0, place = 0; for (let p = 0; p < n; p += 1) { speed += vx[p]; place += x[p]; } return { speed: speed / n, place: place / n }; };
		const onFloor = (bag) => bag.y.map((y, node) => (y < 0.00051 ? node : -1)).filter((node) => node >= 0);
		const run = (simulation, updates, pull = down) => { let most = 0; for (let update = 0; update < updates; update += 1) most = Math.max(most, simulation.update(pull)); return most; };
		{
			// Dropped from 40 mm and left alone: where the membrane's middle is after 2 s and after 6 s.
			const left = (friction) => { const simulation = bagged({ y: 0.07, friction }); run(simulation, 240); const from = middle(simulation); run(simulation, 480); return { moved: 1000 * (middle(simulation) - from), bag: simulation.bag.read() }; };
			const slippery = left(0), rough = left(0.5);
			check('left alone on a floor without friction a bag slides; with friction it stays where it lies', Math.abs(slippery.moved) > 2 && Math.abs(rough.moved) < 0.1 && rough.bag.friction === 0.5 && slippery.bag.friction === 0,
				`${slippery.moved.toFixed(1)} mm in 4 s without, ${rough.moved.toFixed(2)} mm with`);
			// (The floor's push is read from the nodes it holds. It comes out 3% short of the weight: the liquid's
			// pressure counts as it is at the middle of the lowest cells, 2 mm above the membrane.)
			const weight = (rough.bag.liquid * 1000 + rough.bag.rest * rough.bag.mass) * G;
			check('the floor pushes the nodes it holds with the bag\'s weight', rough.bag.borne / weight > 0.94 && rough.bag.borne / weight < 1.01 && rough.bag.leant === 0 && slippery.bag.borne / weight > 0.94,
				`${rough.bag.borne.toFixed(2)} N/m for ${weight.toFixed(2)} N/m of weight`);
		}
		{
			// Pushed sideways with 1 m/s^2 for a tenth of a second.
			const pushed = (friction) => {
				const simulation = bagged({ x: 0.06, friction });
				run(simulation, 240);
				const from = liquid(simulation).place;
				run(simulation, 12, () => [1, -G]);
				const bag = simulation.bag.read(), speed = liquid(simulation).speed, floor = onFloor(bag);
				const top = bag.y.indexOf(Math.max(...bag.y)), slide = floor.reduce((sum, node) => sum + Math.abs(bag.wx[node]), 0) / floor.length;
				run(simulation, 60);
				const later = liquid(simulation);
				return { speed: 1000 * speed, top: bag.wx[top] / speed, slide: 1000 * slide, later: 1000 * later.speed, moved: 1000 * (later.place - from) };
			};
			const rough = pushed(0.5), slippery = pushed(0);
			check('pushed, a bag with friction rolls: its top runs at twice the liquid\'s speed and the nodes on the floor stay', rough.speed > 40 && rough.top > 1.7 && rough.top < 2.3 && rough.slide < 1,
				`liquid ${rough.speed.toFixed(1)} mm/s, top ${rough.top.toFixed(2)} times that, floor nodes ${rough.slide.toFixed(2)} mm/s`);
			check('it comes to rest, where one without friction slides on at the speed it was given', Math.abs(rough.later) < 3 && rough.moved > 3 && rough.moved < 20 && Math.abs(slippery.speed / 100 - 1) < 0.02 && Math.abs(slippery.later / 100 - 1) < 0.02 && Math.abs(slippery.top - 1) < 0.05 && slippery.slide > 95,
				`half a second on ${rough.later.toFixed(1)} mm/s after ${rough.moved.toFixed(1)} mm; without friction ${slippery.later.toFixed(1)} mm/s`);
		}
		{
			// Pushed hard (0.7 g for a fifth of a second): the friction's most is not enough to hold the floor's nodes.
			const slides = (friction) => {
				const simulation = bagged({ x: 0.05, friction });
				run(simulation, 240);
				let sum = 0, count = 0;
				for (let update = 0; update < 24; update += 1) { simulation.update(() => [0.7 * G, -G]); const bag = simulation.bag.read(); for (const node of onFloor(bag)) { sum += bag.wx[node]; count += 1; } }
				return (1000 * sum) / count;
			};
			const some = slides(0.5), much = slides(100);
			check('friction holds a node by no more than its coefficient times the wall\'s push: pushed hard, the floor\'s nodes slide', some > 10 && Math.abs(much) < 3, `${some.toFixed(1)} mm/s on average with a coefficient of 0.5, ${much.toFixed(1)} with 100`);
		}
		{
			// The smallest bag, of stiff rubber laid loose, kicked and shaken. (Such a run is chaotic: its worst step was
			// off by 2.5% of area on one machine and by 5.3% on another. Before a step was solved over for the
			// friction, `bagSlips`, it was 7.3% on the first.)
			const simulation = bagged({ y: 0.06, radius: 0.02, tension: 3, stiffness: 1000, friction: 0.5 }, { liquids: ['oil', 'water', 'syrup'], viscosity: { water: 0 } });
			const first = simulation.bag.read().liquid;
			let low = 0, high = 0, most = 0;
			for (let update = 0; update < 1200; update += 1) { most = Math.max(most, simulation.update((time) => [G * Math.sin(4 * Math.PI * time), time % 0.4 < 0.05 ? 2 * G : -G])); const off = simulation.bag.read().area / first - 1; low = Math.min(low, off); high = Math.max(high, off); }
			check('a bag with friction, kicked and shaken for ten seconds, keeps its particles, and its area to within a tenth', low > -0.1 && high < 0.1 && most <= 16 && outside(simulation) === 0 && simulation.state.n === 200, `area ${(100 * low).toFixed(1)} to ${(100 * high).toFixed(1)}%, ${most} steps at most`);
		}
		{
			// A bag put in after one with friction has none unless it is said.
			const spec = { x: 0.06, y: 0.05, radius: 0.03, tension: 10, stiffness: 40 }, tilt = () => [0.3 * G, -G];
			const after = bagged({ friction: 0.5 }), fresh = (await load('./mac-apic.mjs', 'no-friction')).createSimulation({ liquids: ['water'], fill: 0 });
			run(after, 60, tilt);
			after.bag.set(spec); fresh.bag.set(spec);
			const at = firstDifference(after, fresh, tilt, 120), a = after.bag.read(), b = fresh.bag.read();
			check('a bag put in after one with friction has none unless it is said', at < 0 && a.friction === 0 && a.x.every((value, node) => value === b.x[node] && a.y[node] === b.y[node] && a.wx[node] === b.wx[node] && a.wy[node] === b.wy[node]), at < 0 ? '' : `differs at update ${at}`);
		}
	}
	{
		const refused = (act) => { try { act(); return false; } catch { return true; } };
		const withWheel = refused(() => { const simulation = bagged(); simulation.wheel.set({ x: 0.1, y: 0.13 }); });
		const round = refused(() => bagged({}, { shape: 'circle' }));
		const withPipes = refused(() => { const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.2 }); simulation.pipes.set(pipe()); simulation.bag.set({ x: 0.1, y: 0.05, radius: 0.03 }); });
		check('a bag is refused with a wheel, in the round wall and with pipes', withWheel && round && withPipes);
		// A simulation after one with a bag is as if there had never been a bag.
		const fresh = await load('./mac-apic.mjs', 'after-bag');
		const at = firstDifference(solver.createSimulation({ arrangement: 'columns' }), fresh.createSimulation({ arrangement: 'columns' }), shake(2, 0.8), 60);
		check('a simulation started after one with a bag computes the same bits as a fresh one', at < 0, at < 0 ? '' : `differs at update ${at}`);
	}
}
// 9. The bag in the liquid of the box (record 32): the box's liquid stays around the bag as a second liquid
// with a grid of its own, and the two are tied through the membrane in the one pressure solve.
{
	const immersed = (liquid, spec = {}, options = {}) => { const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.7, ...options }); simulation.bag.set({ x: 0.1, y: 0.06, radius: 0.03, tension: 10, stiffness: 40, friction: 0.5, liquid, immersed: true, ...spec }); return simulation; };
	/** How many particles lie on the wrong side of the membrane: the bag's own outside it, the others within (even-odd rule). */
	const astray = (simulation) => {
		const bag = simulation.bag.read(), { n, around, x, y } = simulation.state;
		let count = 0;
		for (let p = 0; p < n; p += 1) {
			let inside = false;
			for (let k = 0; k < bag.nodes; k += 1) { const m = (k + 1) % bag.nodes; if ((bag.y[k] > y[p]) !== (bag.y[m] > y[p]) && x[p] < bag.x[k] + ((y[p] - bag.y[k]) / (bag.y[m] - bag.y[k])) * (bag.x[m] - bag.x[k])) inside = !inside; }
			if (inside !== p < n - around) count += 1;
		}
		return count;
	};
	const middle = (bag) => ({ x: bag.x.reduce((sum, value) => sum + value, 0) / bag.nodes, y: bag.y.reduce((sum, value) => sum + value, 0) / bag.nodes });
	/** The area of the membrane's polygon that lies below a level. */
	const below = (bag, level) => {
		let area = 0;
		for (let k = 0; k < bag.nodes; k += 1) {
			const m = (k + 1) % bag.nodes;
			let x0 = bag.x[k], y0 = bag.y[k], x1 = bag.x[m], y1 = bag.y[m];
			if (y0 > level && y1 > level) { area += (x0 - x1) * level; continue; }
			if (y0 > level) { const cut = x1 + ((level - y1) / (y0 - y1)) * (x0 - x1); area += (x0 - cut) * level; x0 = cut; y0 = level; }
			else if (y1 > level) { const cut = x0 + ((level - y0) / (y1 - y0)) * (x1 - x0); area += (cut - x1) * level; x1 = cut; y1 = level; }
			area += x0 * y1 - x1 * y0;
		}
		return 0.5 * Math.abs(area);
	};
	/** What the bag weighs in water, N per metre of depth: its liquid and its membrane, less the water both push aside. */
	const weight = (bag, density) => (bag.liquid * (density - 998.2) + bag.mass * bag.rest * (1 - 998.2 / 1100)) * G;
	{
		const box = solver.createSimulation({ liquids: ['water'], fill: 0.7 }).state.n;
		const simulation = immersed('syrup'), first = simulation.bag.read(), { n, around } = simulation.state;
		for (let update = 0; update < 12; update += 1) simulation.update(down);
		const bag = simulation.bag.read(), bears = bag.tension.mean / Math.sqrt(bag.area / Math.PI);
		check('a bag put into the liquid takes the place of what lay there, and the rest stays around it', first.immersed === true && n - around > 400 && around > 3900 && n < box && simulation.kinds.map((kind) => kind.name).join() === 'water,syrup' && Math.abs(first.area / first.liquid - 1) < 1e-9 && simulation.state.n === n && simulation.state.around === around && astray(simulation) === 0,
			`${box} particles in the box; then ${n - around} of syrup in the bag and ${around} of water around it`);
		check('the membrane bears the pressure within less the pressure without: its pull over its radius', Math.abs(bag.jump / bears - 1) < 0.03, `${bag.jump.toFixed(0)} Pa against ${bears.toFixed(0)}`);
	}
	{
		// Heavier than the water: it sinks and lies on the floor, which bears what the bag weighs in water.
		const simulation = immersed('syrup');
		let low = 0, high = 0, most = 0, borne = 0;
		for (let update = 0; update < 960; update += 1) {
			most = Math.max(most, simulation.update(down));
			const bag = simulation.bag.read(), off = bag.area / bag.liquid - 1;
			low = Math.min(low, off); high = Math.max(high, off);
			if (update >= 600) borne += bag.borne / 360;
		}
		const bag = simulation.bag.read(), at = middle(bag), asked = weight(bag, 1400);
		check('a bag of syrup sinks in water and lies on the floor, which bears what it weighs in water', at.y < 0.03 && Math.abs(at.x - 0.1) < 0.005 && bag.held >= 4 && Math.abs(borne / asked - 1) < 0.1 && low > -0.005 && high < 0.005 && most <= 2 && astray(simulation) === 0 && simulation.stats.unconverged === 0,
			`middle at ${(at.x * 1000).toFixed(1)}, ${(at.y * 1000).toFixed(1)} mm; the floor bears ${borne.toFixed(2)} N/m, the bag weighs ${asked.toFixed(2)} N/m in water; area ${(100 * low).toFixed(2)} to ${(100 * high).toFixed(2)}% off`);
	}
	{
		// Lighter: it floats as deep as its weight asks (Archimedes).
		const simulation = immersed('oil', { y: 0.1175, friction: 0 });
		let under = 0, wet = 0, most = 0;
		for (let update = 0; update < 1680; update += 1) {
			most = Math.max(most, simulation.update(down));
			if (update < 1440 || update % 24 !== 0) continue;
			const bag = simulation.bag.read();
			// The water's level: its own area and what the bag takes below the level fill the box up to it.
			let level = 0.14;
			for (let turn = 0; turn < 30; turn += 1) level = (simulation.state.around * AREA + below(bag, level)) / 0.2;
			under += below(bag, level) / 10; wet += bag.y.filter((value) => value < level).length / bag.nodes / 10;
		}
		const bag = simulation.bag.read(), skin = bag.mass * bag.rest, asked = (800 * bag.liquid + skin) / 998.2 - (wet * skin) / 1100;
		check('a bag of oil floats in water as deep as its weight asks', Math.abs(under / asked - 1) < 0.03 && under < 0.9 * bag.area && most <= 2 && astray(simulation) === 0 && simulation.stats.unconverged === 0, `${(under * 1e6).toFixed(0)} mm^2 of its ${(bag.area * 1e6).toFixed(0)} under the water's level; its weight asks for ${(asked * 1e6).toFixed(0)}`);
	}
	{
		// Of the same liquid as the water around: only the membrane weighs, less what it pushes aside.
		const simulation = immersed('water', { y: 0.07 });
		for (let update = 0; update < 180; update += 1) simulation.update(down);
		const { n, around, vy } = simulation.state;
		let fall = 0;
		for (let p = 0; p < n - around; p += 1) fall -= vy[p] / (n - around);
		check('a bag of water in water sinks by its membrane\'s weight alone', fall > 0.01 && fall < 0.06, `${(fall * 1000).toFixed(0)} mm/s after 1.5 s (a free fall would have 14 715)`);
	}
	{
		// Shaken hard among three liquids: both liquids stay on their sides of the membrane.
		const simulation = immersed('water', { y: 0.08 }, { liquids: ['oil', 'water', 'syrup'] }), count = simulation.state.n;
		let low = 0, high = 0, most = 0;
		for (let update = 0; update < 480; update += 1) { most = Math.max(most, simulation.update(shake(2, 0.8))); const bag = simulation.bag.read(), off = bag.area / bag.liquid - 1; low = Math.min(low, off); high = Math.max(high, off); }
		check('shaken at 2 g among three liquids the bag keeps its liquid, and the liquids around keep out', low > -0.04 && high < 0.04 && most <= 12 && simulation.state.n === count && astray(simulation) === 0 && simulation.stats.unconverged === 0, `area ${(100 * low).toFixed(1)} to ${(100 * high).toFixed(1)}% off, ${most} steps at the most`);
	}
	{
		// The bag's own tank, with liquid around the bag.
		const simulation = immersed('oil', { radius: 0.025 }), { n, around } = simulation.state, port = { bag: true, radius: 0.008 };
		let low = 0, high = 0;
		const run = (updates) => { for (let update = 0; update < updates; update += 1) { simulation.update(down); const bag = simulation.bag.read(), off = bag.area / bag.liquid - 1; low = Math.min(low, off); high = Math.max(high, off); } };
		simulation.pipes.set([{ flow: 0.002, capacity: 0, push: 3000, content: Array.from({ length: 300 }, () => 'oil'), outlets: [port] }]);
		run(180);
		const full = simulation.state.n - simulation.state.around, pull = simulation.bag.read().tension.mean;
		simulation.pipes.set([{ flow: 0.002, capacity: 0, push: 3000, inlets: [port] }]);
		run(180);
		const less = simulation.state.n - simulation.state.around;
		check('a tank fills and empties a bag that lies in liquid, and the liquid around is kept', full === n - around + 300 && pull > 15 && less < full - 200 && simulation.state.around === around && low > -0.01 && high < 0.01 && astray(simulation) === 0, `${n - around} particles in the bag, ${full} filled, ${less} emptied again; area ${(100 * low).toFixed(2)} to ${(100 * high).toFixed(2)}% off`);
		const refused = (act) => { try { act(); return false; } catch { return true; } };
		// (Until record 34 a pipe of the box's own was refused beside a bag in the liquid. Beside one in the air it still is: see section 8.)
		check('pipes of the box\'s own are taken beside a bag in the liquid', !refused(() => immersed('water').pipes.set(pipe())));
	}
	{
		// With nothing around it, a bag in the liquid is the bag in the air, bit for bit: the solve of two liquids with one of them empty.
		const other = await load('./mac-apic.mjs', 'nothing-around');
		const spec = { x: 0.1, y: 0.07, radius: 0.03, tension: 10, stiffness: 40, friction: 0.5 }, air = solver.createSimulation({ liquids: ['water'], fill: 0 }), empty = other.createSimulation({ liquids: ['water'], fill: 0 });
		air.bag.set(spec); empty.bag.set({ ...spec, immersed: true });
		const at = firstDifference(air, empty, shake(2, 0.8), 240), a = air.bag.read(), b = empty.bag.read();
		check('with no liquid around, the bag in the liquid computes the same bits as the bag in the air', at < 0 && empty.state.around === 0 && b.immersed === true && a.x.every((value, node) => value === b.x[node] && a.y[node] === b.y[node] && a.wx[node] === b.wx[node] && a.wy[node] === b.wy[node]), at < 0 ? '' : `differs at update ${at}`);
	}
	{
		// The membrane taken away: one liquid again, and a simulation after it is as if there had never been two.
		const simulation = immersed('oil'), count = simulation.state.n;
		for (let update = 0; update < 60; update += 1) simulation.update(down);
		simulation.bag.set(null);
		const joined = simulation.state.n === count && simulation.state.around === 0 && simulation.bag.read() === null;
		let most = 0;
		for (let update = 0; update < 120; update += 1) most = Math.max(most, simulation.update(down));
		check('the membrane taken away, the two liquids are the box\'s one liquid again', joined && simulation.state.n === count && most <= 2 && simulation.stats.unconverged === 0, `${count} particles`);
		const fresh = await load('./mac-apic.mjs', 'after-two');
		const at = firstDifference(solver.createSimulation({ arrangement: 'columns' }), fresh.createSimulation({ arrangement: 'columns' }), shake(2, 0.8), 60);
		check('a simulation started after one with a bag in the liquid computes the same bits as a fresh one', at < 0, at < 0 ? '' : `differs at update ${at}`);
	}
	{
		// Record 33: a box that is nearly full of liquid. A closed box that is full takes no more, so a tank fills a bag
		// there only until the two liquids together take nine tenths of the box.
		const simulation = immersed('water', { y: 0.085, radius: 0.045 }, { liquids: ['oil', 'water', 'syrup'], fill: 0.85 }), first = simulation.state.n - simulation.state.around, port = { bag: true, radius: 0.008 };
		simulation.pipes.set([{ flow: 0.002, capacity: 0, push: 3000, content: Array.from({ length: 2 * first }, () => 'water'), outlets: [port] }]);
		let low = 0, high = 0, most = 0;
		const run = (updates) => { for (let update = 0; update < updates; update += 1) { most = Math.max(most, simulation.update(down)); const bag = simulation.bag.read(), off = bag.area / bag.liquid - 1; low = Math.min(low, off); high = Math.max(high, off); } };
		run(840);
		const filled = simulation.state.n - simulation.state.around;
		run(120);
		const bag = simulation.bag.read(), all = simulation.state.n, share = (all * AREA) / 0.04;
		check('in a box that is nearly full, a tank fills the bag until the box has a tenth left, and stops', Math.abs(share - 0.9) < 0.005 && filled > 1.2 * first && all - simulation.state.around === filled && bag.spare < 0.02 && bag.up === Math.min(bag.up, bag.spare) && simulation.pipes.read().pipes[0].held > 0
			&& simulation.state.x.length === all && low > -0.01 && high < 0.01 && most <= 2 && astray(simulation) === 0 && simulation.stats.unconverged === 0,
			`${first} particles in the bag at first, ${filled} when the pump stops; the two liquids take ${(100 * share).toFixed(1)}% of the box`);
		const air = solver.createSimulation({ liquids: ['water'], fill: 0 });
		air.bag.set({ x: 0.1, y: 0.07, radius: 0.03 });
		check('a bag in the air has all the room it asks for', air.bag.read().spare === 1 && air.bag.read().up === 1);
	}
	{
		// Record 34: beside a bag in the liquid, pipes of the box's own. A port that does not say `bag` lies in the liquid around
		// the bag, so a pump may fill the bag with that liquid, empty the bag into the box, or work beside the bag as in any box.
		const inBag = { bag: true, radius: 0.008 }, low = { x: 0.03, y: 0.02, radius: 0.01 }, high = { x: 0.17, y: 0.17, radius: 0.01 };
		const within = (simulation) => simulation.state.n - simulation.state.around;
		const held = (simulation) => simulation.pipes.read().pipes.reduce((sum, pipe) => sum + pipe.held, 0);
		const watch = (simulation, updates, pull = down) => {
			let lowest = 0, highest = 0, most = 0;
			for (let update = 0; update < updates; update += 1) { most = Math.max(most, simulation.update(pull)); const bag = simulation.bag.read(), off = bag.area / bag.liquid - 1; lowest = Math.min(lowest, off); highest = Math.max(highest, off); }
			return { lowest, highest, most };
		};
		const layers = { liquids: ['oil', 'water', 'syrup'], arrangement: 'layered' };
		{
			const simulation = immersed('oil', {}, layers), first = within(simulation), all = simulation.state.n;
			simulation.pipes.set([{ flow: 0.001, capacity: 0, push: 3000, inlets: [low], outlets: [inBag] }]);
			const filling = watch(simulation, 360), filled = within(simulation), kinds = new Set(simulation.state.kind.subarray(0, filled));
			check('beside a bag in the liquid, a pump fills the bag with the liquid around it and every particle is kept', filled > first + 440 && filled <= first + 480 && simulation.state.n + held(simulation) === all && kinds.size > 1
				&& filling.lowest > -0.01 && filling.highest < 0.01 && filling.most <= 2 && astray(simulation) === 0 && simulation.stats.unconverged === 0,
				`${first} particles in the bag, ${filled} after 3 s at 10 cm2/s; area ${(100 * filling.lowest).toFixed(2)} to ${(100 * filling.highest).toFixed(2)}% off`);
			// The same pipe the other way round: out of the bag, into the box above the liquid.
			simulation.pipes.set([{ flow: 0.002, capacity: 0, push: 3000, inlets: [inBag], outlets: [high] }]);
			const emptying = watch(simulation, 600), left = within(simulation), bag = simulation.bag.read();
			check('the other way round it empties the bag into the box, and stops before the membrane goes slack', left < 0.75 * first && left > 0.6 * first && bag.down < 0.02 && simulation.state.n + held(simulation) === all
				&& emptying.lowest > -0.01 && emptying.highest < 0.01 && astray(simulation) === 0 && simulation.stats.unconverged === 0, `${left} particles left of ${first} at first`);
		}
		{
			const simulation = immersed('oil', {}, layers), first = within(simulation), all = simulation.state.n;
			simulation.pipes.set([{ flow: 0.001, capacity: 0, inlets: [low], outlets: [high] }]);
			const pumping = watch(simulation, 240), told = simulation.pipes.read().ports, passed = (port) => port.passed.reduce((sum, count) => sum + count, 0);
			check('a pump with both ports in the liquid around leaves the bag what it holds', within(simulation) === first && passed(told[0]) > 300 && passed(told[1]) > 300 && simulation.state.n + held(simulation) === all
				&& pumping.lowest > -0.01 && pumping.highest < 0.01 && astray(simulation) === 0, `${passed(told[0])} particles drawn in and ${passed(told[1])} let out in 2 s at 10 cm2/s`);
		}
		{
			// A port the bag lies over has nothing to work on: it rests. (A bag of the water it lies in: it stays where it is put.)
			const simulation = immersed('water'), first = within(simulation);
			simulation.pipes.set([{ flow: 0.001, capacity: 0, push: 3000, inlets: [{ x: 0.1, y: 0.06, radius: 0.01 }], outlets: [inBag] }]);
			watch(simulation, 60);
			const port = simulation.pipes.read().ports[0];
			check('a port of the liquid around that the bag lies over rests', port.resting && port.asked === 0 && port.passed.every((count) => count === 0) && within(simulation) === first);
		}
		{
			// A box at its limit (record 33): the tank cannot add to it. A pump that takes its liquid from around the bag adds nothing, and goes on.
			const simulation = immersed('water', { y: 0.085, radius: 0.045 }, { liquids: ['oil', 'water', 'syrup'], fill: 0.85 }), first = within(simulation);
			simulation.pipes.set([{ flow: 0.002, capacity: 0, push: 3000, content: Array.from({ length: 2 * first }, () => 'water'), outlets: [inBag] }]);
			watch(simulation, 840);
			const capped = within(simulation), bag = simulation.bag.read();
			simulation.pipes.set([{ flow: 0.002, capacity: 0, push: 3000, outlets: [inBag] }, { flow: 0.001, capacity: 0, push: 3000, inlets: [{ x: 0.02, y: 0.16, radius: 0.01 }], outlets: [inBag] }]);
			const more = watch(simulation, 240), grown = within(simulation), share = ((simulation.state.n + simulation.pipes.read().pipes[1].held) * AREA) / 0.04;
			check('in a box at its limit the tank stays stopped, and a pump still fills the bag from the liquid around', bag.spare < 0.02 && bag.full > 0.98 && bag.up < 0.02 && grown > capped + 250 && Math.abs(share - 0.9) < 0.005
				&& more.lowest > -0.01 && more.highest < 0.01 && astray(simulation) === 0 && simulation.stats.unconverged === 0,
				`${capped} particles in the bag when the tank stops, ${grown} after 2 s of the pump; the two liquids take ${(100 * share).toFixed(1)}% of the box`);
		}
	}
}
// 10. Helper threads: the same bits as one thread, whoever takes which piece.
if (typeof SharedArrayBuffer === 'function') {
	const shared = await load('./mac-apic.mjs', 'shared');
	const memory = new SharedArrayBuffer(shared.MEMORY_BYTES);
	shared.shareMemory(memory);
	const wanted = Math.max(1, Math.min(3, os.availableParallelism() - 1));
	const workers = Array.from({ length: wanted }, (_, index) => new Worker(new URL('./helper.mjs', here), { workerData: { memory, index } }));
	const first = shared.createSimulation({});
	for (const from = performance.now(); first.threads.helpers < wanted && performance.now() - from < 10000;) await new Promise((resolve) => setTimeout(resolve, 20));
	check(`helper threads join (${wanted})`, first.threads.helpers === wanted);
	for (const [name, options, pull, pipes, wheel] of [['box, shake', { arrangement: 'columns' }, shake(2, 0.8)], ['circle, pump, shake', { shape: 'circle' }, shake(0.5, 2), pipe({ outlets: [{ x: 0.13, y: 0.16, radius: 0.01 }], inlets: [{ x: 0.1, y: 0.02, radius: 0.01 }] })], ['box, shower, shake', {}, shake(0.5, 2), pipe({ outlets: [{ x: 0.15, y: 0.17, radius: 0.01, ...SHOWER }] })], ['box, pump, wheel, shake', {}, shake(0.5, 2), pipe(), WHEEL], ['box, pump, thin wheel, shake', {}, shake(0.5, 2), pipe(), { ...WHEEL, thickness: 0.003 }]]) {
		const one = solver.createSimulation(options), many = shared.createSimulation(options);
		if (wheel) { one.wheel.set(wheel); many.wheel.set(wheel); }
		if (pipes) { one.pipes.set(pipes); many.pipes.set(pipes); }
		many.threads.use(wanted, true);
		const at = firstDifference(one, many, pull, 180);
		many.threads.use(0, false);
		check(`with ${wanted} helper(s), the same bits as one thread: ${name}`, at < 0, at < 0 ? '' : `differs at update ${at}`);
	}
	{
		// With a bag: the particles and the membrane's nodes.
		const spec = { x: 0.1, y: 0.06, radius: 0.03, tension: 10, stiffness: 40 }, one = solver.createSimulation({ liquids: ['water'], fill: 0 }), many = shared.createSimulation({ liquids: ['water'], fill: 0 });
		one.bag.set(spec); many.bag.set(spec);
		many.threads.use(wanted, true);
		const at = firstDifference(one, many, shake(0.5, 2), 180), a = one.bag.read(), b = many.bag.read();
		many.threads.use(0, false);
		check(`with ${wanted} helper(s), the same bits as one thread: box, bag, shake`, at < 0 && a.x.every((value, k) => value === b.x[k] && a.y[k] === b.y[k] && a.wx[k] === b.wx[k] && a.wy[k] === b.wy[k]), at < 0 ? '' : `differs at update ${at}`);
	}
	{
		// With a bag that rubs on the wall (record 31), shaken hard enough to slide.
		const spec = { x: 0.1, y: 0.06, radius: 0.03, tension: 10, stiffness: 40, friction: 0.5 }, one = solver.createSimulation({ liquids: ['water'], fill: 0 }), many = shared.createSimulation({ liquids: ['water'], fill: 0 });
		one.bag.set(spec); many.bag.set(spec);
		many.threads.use(wanted, true);
		const at = firstDifference(one, many, shake(2, 0.8), 180), a = one.bag.read(), b = many.bag.read();
		many.threads.use(0, false);
		check(`with ${wanted} helper(s), the same bits as one thread: bag with friction, hard shake`, at < 0 && a.borne === b.borne && a.x.every((value, k) => value === b.x[k] && a.y[k] === b.y[k] && a.wx[k] === b.wx[k] && a.wy[k] === b.wy[k]), at < 0 ? '' : `differs at update ${at}`);
	}
	{
		// With a bag that is filled from its tank while the box is shaken (record 30).
		const spec = { x: 0.1, y: 0.06, radius: 0.03, tension: 10, stiffness: 40 }, tank = [{ flow: 0.002, capacity: 0, push: 3000, content: Array.from({ length: 600 }, () => 'water'), outlets: [{ bag: true, radius: 0.008 }] }];
		const one = solver.createSimulation({ liquids: ['water'], fill: 0 }), many = shared.createSimulation({ liquids: ['water'], fill: 0 });
		one.bag.set(spec); many.bag.set(spec); one.pipes.set(tank); many.pipes.set(tank);
		many.threads.use(wanted, true);
		const at = firstDifference(one, many, shake(0.5, 2), 180), a = one.bag.read(), b = many.bag.read();
		many.threads.use(0, false);
		check(`with ${wanted} helper(s), the same bits as one thread: bag filled from its tank, shake`, at < 0 && one.state.n > 800 && a.x.every((value, k) => value === b.x[k] && a.y[k] === b.y[k]), at < 0 ? `${one.state.n} particles` : `differs at update ${at}`);
	}
	{
		// With liquid around the bag (record 32): both liquids' particles and the membrane's nodes.
		const spec = { x: 0.1, y: 0.06, radius: 0.03, tension: 10, stiffness: 40, friction: 0.5, liquid: 'syrup', immersed: true }, one = solver.createSimulation({ liquids: ['water'], fill: 0.7 }), many = shared.createSimulation({ liquids: ['water'], fill: 0.7 });
		one.bag.set(spec); many.bag.set(spec);
		many.threads.use(wanted, true);
		const at = firstDifference(one, many, shake(2, 0.8), 180), a = one.bag.read(), b = many.bag.read();
		many.threads.use(0, false);
		check(`with ${wanted} helper(s), the same bits as one thread: bag in the liquid, hard shake`, at < 0 && one.state.around === many.state.around && one.state.around > 3900 && a.x.every((value, k) => value === b.x[k] && a.y[k] === b.y[k] && a.wx[k] === b.wx[k] && a.wy[k] === b.wy[k]), at < 0 ? `${one.state.n} particles` : `differs at update ${at}`);
	}
	{
		// With a pump that fills the bag from the liquid around it while the box is shaken (record 34): its ports work on both liquids.
		const spec = { x: 0.1, y: 0.06, radius: 0.03, tension: 10, stiffness: 40, friction: 0.5, liquid: 'oil', immersed: true }, pump = [{ flow: 0.002, capacity: 0, push: 3000, inlets: [{ x: 0.03, y: 0.02, radius: 0.01 }], outlets: [{ bag: true, radius: 0.008 }] }];
		const one = solver.createSimulation({ liquids: ['water'], fill: 0.7 }), many = shared.createSimulation({ liquids: ['water'], fill: 0.7 });
		one.bag.set(spec); many.bag.set(spec); one.pipes.set(pump); many.pipes.set(pump);
		many.threads.use(wanted, true);
		const at = firstDifference(one, many, shake(0.5, 2), 180), a = one.bag.read(), b = many.bag.read(), filled = one.state.n - one.state.around;
		many.threads.use(0, false);
		check(`with ${wanted} helper(s), the same bits as one thread: bag filled by a pump from the liquid around it, shake`, at < 0 && one.state.around === many.state.around && filled > 600 && a.x.every((value, k) => value === b.x[k] && a.y[k] === b.y[k]), at < 0 ? `${filled} particles in the bag` : `differs at update ${at}`);
	}
	for (const worker of workers) await worker.terminate();
} else console.log('skip helper threads: no SharedArrayBuffer here');

console.log(failures === 0 ? 'all checks passed' : `${failures} checks FAILED`);
process.exit(failures === 0 ? 0 : 1);
