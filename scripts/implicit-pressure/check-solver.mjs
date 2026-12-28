// Checks the prototype itself (mac-apic.mjs) for what ledger record 22 added: the round wall, the pipes
// and the helper threads; for what record 23 put right in how an outlet lets the liquid out; for the
// outlets of record 24 that scatter it as a shower head does; for the waterwheel of record 25; and for
// its thin paddles, and the drops that lie on a paddle, of record 26; for the bearing's load of record 27; and
// for the rubber bag of record 28 (stage 1: a closed bag in the air), and of records 32 and 33 (a bag in the liquid of the box);
// and for air, heat and boiling of records 37 to 39; for the gas that has a pressure, particles of air, vapour and a
// temperature of records 42 to 46; for the bubbles of blown air of record 49; for the box's own temperature of record 50;
// and for the vapour by cell that the page draws as mist (record 51); and for what is dissolved in the liquids
// (record 59): dyes, acid and base, sugar; and for the faucets, drains and outlets that shoot up of record 62; and
// for what a mouth does to a bag in the liquid that lies over it (record 63).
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
// (Record 73 changed what a drop does, a particle the pressure does not hold: `dropsRest`. With that off the box is the old one.)
{
	const before = await load('./reference/mac-apic.record19.mjs', 'reference');
	for (const [name, options, pull] of [['layered at rest', {}, down], ['columns, shake 2 g 0.8 Hz', { arrangement: 'columns' }, shake(2, 0.8)], ['water, shake 0.5 g 2 Hz', { liquids: ['water'] }, shake(0.5, 2)]]) {
		const at = firstDifference(before.createSimulation(options), solver.createSimulation({ ...options, dropsRest: false }), pull, 120);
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
{
	// Air, heat and boiling (records 37 to 39).
	const again = await load('./mac-apic.mjs', 'again');
	const kindCount = (simulation, name) => { const kind = simulation.kinds.findIndex((entry) => entry.name === name); let count = 0; if (kind >= 0) for (let p = 0; p < simulation.state.n; p += 1) if (simulation.state.kind[p] === kind) count += 1; return count; };
	const run = (simulation, updates, pull = down) => { for (let update = 0; update < updates; update += 1) simulation.update(pull); };
	const airPump = (flow = 0.0005) => [{ flow, capacity: 0, inlets: [{ x: 0.05, y: 0.18, radius: 0.008 }], outlets: [{ x: 0.1, y: 0.015, radius: 0.008 }] }];
	const boxPump = [{ flow: 0.003, capacity: 0.0005, inlets: [{ x: 0.05, y: 0.03, radius: 0.01 }], outlets: [{ x: 0.15, y: 0.17, radius: 0.01 }] }];
	{
		// Air off is the default, and with it on nothing changes until air appears.
		const plain = solver.createSimulation({ liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.7 }), airy = again.createSimulation({ liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.7, air: true });
		plain.pipes.set(boxPump); airy.pipes.set(boxPump);
		const at = firstDifference(plain, airy, shake(0.5, 2), 240);
		check('with air on, a pump whose inlet lies under liquid computes the same bits as with air off', at < 0 && airy.gas.read().drawn === 0 && airy.kinds.length === 3, at < 0 ? `air drawn ${airy.gas.read().drawn}` : `differs from update ${at}`);
	}
	{
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.7, air: true }), first = simulation.state.n;
		simulation.pipes.set(airPump());
		run(simulation, 480);
		const told = simulation.gas.read(), air = kindCount(simulation, 'air'), held = simulation.pipes.read().pipes[0].held;
		check('an inlet in open space draws air at the pump\'s rate, without taking a particle', Math.abs(told.drawn - 320) <= 4 && simulation.state.n - air === first, `${told.drawn} drawn in 4 s (320 asked for), ${simulation.state.n - air} of ${first} particles of water`);
		check('the outlet under water lets the air out as bubbles, and they leave the box at the surface', air >= 8 && air <= 60 && told.released + air + held === told.drawn && simulation.stats.unconverged === 0, `${air} in the box, ${told.released} gone, ${held} in the pipe`);
		let highest = 0; const kind = simulation.kinds.findIndex((entry) => entry.name === 'air');
		for (let p = 0; p < simulation.state.n; p += 1) if (simulation.state.kind[p] === kind && simulation.state.y[p] > highest) highest = simulation.state.y[p];
		check('no air lies on the liquid', highest < 0.16, `highest bubble at ${(highest * 1000).toFixed(0)} mm, the surface at about 140`);
		// Air off: the same pump runs dry, as it always did.
		const dry = solver.createSimulation({ liquids: ['water'], fill: 0.7 });
		dry.pipes.set(airPump());
		run(dry, 120);
		check('without air, an inlet in open space draws nothing', dry.gas.read().drawn === 0 && dry.state.n === first && dry.kinds.length === 1);
	}
	{
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.7, air: true }), first = simulation.state.n;
		simulation.pipes.set([{ flow: 0.001, capacity: 0, content: new Array(200).fill('air'), outlets: [{ x: 0.1, y: 0.015, radius: 0.008 }] }]);
		run(simulation, 60);
		const midway = kindCount(simulation, 'air');
		run(simulation, 360);
		check('a pipe can hold air, and all of it has left the box soon after it was let out', midway > 10 && kindCount(simulation, 'air') === 0 && simulation.gas.read().released === 200 && simulation.state.n === first, `${midway} bubbles after 0.5 s, ${simulation.gas.read().released} gone after 3.5 s`);
	}
	{
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.7, air: true });
		simulation.bag.set({ x: 0.1, y: 0.04, radius: 0.025, tension: 10, stiffness: 40, immersed: true, liquid: 'air' });
		const before = simulation.bag.read(), held = kindCount(simulation, 'air');
		run(simulation, 240);
		const after = simulation.bag.read(), centre = after.y.reduce((sum, value) => sum + value, 0) / after.y.length;
		check('a bag of air floats on the liquid and keeps its air', centre > 0.13 && Math.abs(after.area - before.area) < 0.01 * before.area && kindCount(simulation, 'air') === held && held > 250 && simulation.gas.read().released === 0, `centre at ${(centre * 1000).toFixed(0)} mm, ${held} particles of air`);
	}
	{
		// Heat. A point of no power starts nothing.
		const plain = solver.createSimulation({ liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.7 }), idle = again.createSimulation({ liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.7 });
		idle.heat.set([{ x: 0.1, y: 0.01, radius: 0.015, power: 0 }]);
		const at = firstDifference(plain, idle, shake(0.5, 2), 120);
		check('until a point warms or cools, the box computes the same bits', at < 0 && idle.heat.read().on === false, at < 0 ? '' : `differs from update ${at}`);
	}
	{
		const thirds = (simulation) => { const sum = [0, 0, 0], count = [0, 0, 0]; let speed = 0; for (let p = 0; p < simulation.state.n; p += 1) { const k = Math.min(2, Math.floor(simulation.state.y[p] / 0.0467)); sum[k] += simulation.state.warmth[p]; count[k] += 1; speed += Math.hypot(simulation.state.vx[p], simulation.state.vy[p]); } return { speed: speed / simulation.state.n, warm: sum.map((value, k) => 20 + value / Math.max(1, count[k])) }; };
		const warmed = (expansion) => { const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.7, boiling: false, expansion }); simulation.heat.set([{ x: 0.1, y: 0.01, radius: 0.015, power: 150 }]); run(simulation, 480); return { ...thirds(simulation), told: simulation.heat.read(), stats: { ...simulation.stats } }; };
		const still = warmed(0), turning = warmed(1);
		check('water warmed from below turns over, and carries the heat up', turning.speed > 0.01 && turning.warm[2] > turning.warm[0] + 5 && turning.stats.unconverged === 0, `mean speed ${(turning.speed * 1000).toFixed(0)} mm/s after 4 s; lowest third ${turning.warm[0].toFixed(1)}, highest third ${turning.warm[2].toFixed(1)} C`);
		check('without expansion the warmed water stays where it is', still.speed < 0.001 && still.warm[2] < 20.5, `mean speed ${(still.speed * 1000).toFixed(2)} mm/s; highest third ${still.warm[2].toFixed(1)} C`);
		check('with boiling off, water gets no hotter than its boiling point', Math.abs(turning.told.warmest - 100) < 0.5 && Math.abs(still.told.warmest - 100) < 1e-9, `warmest ${turning.told.warmest.toFixed(2)} C`);
	}
	{
		const simulation = solver.createSimulation({ liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.7, boiling: false });
		const total = () => { let sum = 0; for (let p = 0; p < simulation.state.n; p += 1) sum += simulation.state.warmth[p]; return sum; };
		simulation.heat.set([{ x: 0.1, y: 0.07, radius: 0.02, power: 100 }, { x: 0.03, y: 0.03, radius: 0.01, power: -300 }]);
		run(simulation, 120);
		const coldest = simulation.heat.read().coolest;
		simulation.heat.set([]);
		const kept = total();
		run(simulation, 240, shake(0.5, 2));
		const after = total(), told = simulation.heat.read();
		check('a point that cools stops at 0 degrees', Math.abs(coldest) < 1e-9, `coolest ${coldest.toFixed(3)} C`);
		check('heat passes between particles and none is lost', kept > 1000 && Math.abs(after - kept) < 1e-6 * kept && told.warmest < simulation.options.ambient + 60 && told.warmest - told.coolest > 1, `sum of warmth ${kept.toFixed(3)} before and ${after.toFixed(3)} after 2 s of shaking`);
		let wrong = 0;
		for (let p = 0; p < simulation.state.n; p += 1) { const kind = simulation.kinds[simulation.state.kind[p]], of = simulation.liquids[kind.name]; if (Math.abs(simulation.state.density[p] - kind.density * (1 - of.expansion * simulation.state.warmth[p])) > 1e-9) wrong += 1; }
		check('a liquid is lighter by its expansion for every kelvin', wrong === 0, `${wrong} particles off`);
	}
	{
		// Boiling.
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.7 }), first = simulation.state.n;
		simulation.heat.set([{ x: 0.1, y: 0.01, radius: 0.015, power: 400 }]);
		run(simulation, 720);
		const told = simulation.heat.read(), steam = kindCount(simulation, 'steam');
		check('water at its boiling point turns into steam, and steam turns back in cooler water or in open space', told.boiled > 30 && told.escaped > 10 && told.boiled === told.condensed + told.escaped + steam && simulation.state.n === first && simulation.stats.unconverged === 0, `${told.boiled} boiled in 6 s: ${told.condensed} turned back in the water, ${told.escaped} in open space, ${steam} are steam`);
		check('boiling water is no hotter than its boiling point', told.mean < 75 && told.warmest <= 100 + 1e-9, `mean ${told.mean.toFixed(1)} C, warmest ${told.warmest.toFixed(1)} C`);
		simulation.heat.set([{ x: 0.1, y: 0.01, radius: 0.015, power: 0 }]);
		run(simulation, 360);
		// (Until record 73 this also asked that the highest steam of the sixth second lie under 170 mm. That was the moment's chance:
		// the water boils in bursts, and between them steam stands at the lid — from the 2nd to the 4th second and at 6.5 s then, as now.)
		check('no steam is left 3 s after the point is turned off', kindCount(simulation, 'steam') === 0, `${kindCount(simulation, 'steam')} particles of steam`);
		const calm = solver.createSimulation({ liquids: ['water'], fill: 0.7, boiling: false });
		calm.heat.set([{ x: 0.1, y: 0.01, radius: 0.015, power: 400 }]);
		run(calm, 240);
		check('with boiling off there is no steam', calm.heat.read().boiled === 0 && calm.kinds.length === 1);
	}
	{
		// (Syrup boils too, into a vapour of its own: what has boiled comes back as syrup, so the amounts of the liquids stay. Oil does not boil.)
		const simulation = solver.createSimulation({ liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.7 });
		const amounts = () => [kindCount(simulation, 'oil'), kindCount(simulation, 'water') + kindCount(simulation, 'steam'), kindCount(simulation, 'syrup') + kindCount(simulation, 'syrupSteam')];
		const first = amounts();
		simulation.heat.set([{ x: 0.1, y: 0.015, radius: 0.015, power: 400 }]);
		run(simulation, 600);
		const vapour = kindCount(simulation, 'syrupSteam'), told = simulation.heat.read(), now = amounts();
		check('syrup boils into a vapour of its own, and the amounts of the three liquids stay', vapour > 10 && told.boiled > 100 && now.every((count, index) => count === first[index]) && simulation.kinds.length <= 6 && simulation.stats.unconverged === 0, `${vapour} particles of the syrup's vapour after 5 s, ${told.boiled} boiled; oil, water and syrup with their vapours ${now.join(', ')} (at first ${first.join(', ')})`);
	}
	{
		// Record 40: boiling takes latent heat; a vapour takes four particles' room, rises through open space, gives its heat to the lid and falls back as drops.
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.7 }), first = simulation.state.n;
		simulation.heat.set([{ x: 0.1, y: 0.01, radius: 0.015, power: 400 }]);
		let underLid = 0, drops = 0;
		for (let update = 1; update <= 960; update += 1) {
			simulation.update(down);
			if (update % 30 !== 0) continue;
			const { n, y, kind } = simulation.state, steam = simulation.kinds.findIndex((entry) => entry.name === 'steam');
			for (let p = 0; p < n; p += 1) { if (kind[p] === steam) { if (y[p] > 0.19) underLid += 1; } else if (y[p] > 0.17) drops += 1; }
		}
		const told = simulation.heat.read(), steam = kindCount(simulation, 'steam'), of = simulation.kinds.find((entry) => entry.name === 'steam');
		check('water takes its latent heat to boil: a point of 400 K/s boils tens of particles a second, not hundreds', told.boiled > 40 && told.boiled < 400 && told.warmest <= 100 + 1e-9 && simulation.state.n === first && simulation.stats.unconverged === 0, `${told.boiled} boiled in 8 s, the warmest liquid at ${told.warmest.toFixed(2)} C`);
		check('steam is as heavy as the water it was and four times as large', Math.abs(of.density * 4 - 998.2) < 1e-9 && simulation.liquids.steam.size === 4);
		check('steam rises through open space to the lid, gives its heat away there and falls back as drops', underLid > 0 && drops > 0 && told.escaped > 20 && told.boiled === told.condensed + told.escaped + steam && told.lost > 400 * told.escaped, `seen under the lid ${underLid} times and as drops above 170 mm ${drops} times; ${told.escaped} turned back in open space, ${told.condensed} in the water, ${steam} are steam; ${told.lost.toFixed(0)} K lost`);
		// (The heat in the box and the heat lost under the lid: with the point off, their sum stays.)
		const held = () => { let sum = 0; for (let p = 0; p < simulation.state.n; p += 1) sum += simulation.state.warmth[p]; return sum + simulation.heat.read().lost; };
		simulation.heat.set([{ x: 0.1, y: 0.01, radius: 0.015, power: 0 }]);
		const before = held();
		run(simulation, 360);
		const after = held();
		check('the heat in the box and the heat lost under the lid add up to what the point gave', Math.abs(after - before) < 1e-6 * before && kindCount(simulation, 'steam') === 0 && simulation.heat.read().lost > told.lost, `${before.toFixed(3)} K before, ${after.toFixed(3)} K three seconds after the point was turned off; lost ${told.lost.toFixed(0)} K then, ${simulation.heat.read().lost.toFixed(0)} K now`);
	}
	{
		// A closed box: no more boils than it has room for. And a bag swells by the room its vapour takes.
		const simulation = again.createSimulation({ liquids: ['water'], fill: 0.86 }), first = simulation.state.n;
		simulation.heat.set([{ x: 0.06, y: 0.02, radius: 0.03, power: 1000 }, { x: 0.14, y: 0.02, radius: 0.03, power: 1000 }]);
		let most = 0;
		for (let update = 1; update <= 1440; update += 1) { simulation.update(down); if (update % 20 === 0) { const taken = simulation.state.n + 3 * kindCount(simulation, 'steam'); if (taken > most) most = taken; } }
		const told = simulation.heat.read();
		check('no more boils than the closed box has room for', told.held > 0 && most <= 0.9 * 6400 && most > 0.88 * 6400 && simulation.state.n === first && simulation.stats.unconverged === 0, `liquid and vapour took ${most} particles' room at the most (the box has 6400), ${told.held} times a particle found no room, ${told.boiled} boiled`);
		const bagged = solver.createSimulation({ liquids: ['water'], fill: 0 });
		bagged.bag.set({ x: 0.1, y: 0.031, radius: 0.03, tension: 10, stiffness: 40 });
		run(bagged, 240);
		const was = bagged.bag.read().area;
		bagged.heat.set([{ x: 0.1, y: 0.02, radius: 0.015, power: 400 }]);
		run(bagged, 600);
		const bag = bagged.bag.read(), inBag = kindCount(bagged, 'steam'), expected = (bagged.state.n + 3 * inBag) * 6.25e-6;
		check('a bag swells by the room its vapour takes', inBag > 50 && Math.abs(bag.area - expected) < 0.02 * expected && bag.area > 1.5 * was && bagged.stats.unconverged === 0, `${inBag} of ${bagged.state.n} particles are steam; the membrane encloses ${(bag.area * 1e4).toFixed(1)} cm2 (${(was * 1e4).toFixed(1)} before, ${(expected * 1e4).toFixed(1)} by the particles)`);
	}
	{
		// Record 42 (a trial): with `atmosphere` the air is bodies of gas, each with a pressure. Without it nothing has changed.
		const ATM = 101325, water = { liquids: ['water'], arrangement: 'layered', fill: 0.7 }, pocket = { ...water, pockets: [{ x: 0.1, y: 0.04, radius: 0.02 }] };
		const plain = solver.createSimulation(water);
		run(plain, 30);
		const none = plain.bodies.read();
		check('without an atmosphere there are no bodies of gas', none.atmosphere === 0 && none.list.length === 0 && none.sealedMost === 0 && none.closed === 0);
		const open = solver.createSimulation({ ...water, atmosphere: ATM });
		run(open, 60);
		const outside = open.bodies.read();
		check('the air over the liquid of a box that is not sealed is the air outside', outside.list.length === 1 && outside.list[0].outside && outside.list[0].pressure === 0 && outside.sealedMost === 0, `${outside.list.length} bodies`);
		const still = solver.createSimulation({ ...water, atmosphere: ATM, sealed: true });
		run(still, 240);
		const one = still.bodies.read();
		check('the air of a sealed box at rest is one body, at the pressure it started with', one.list.length === 1 && !one.list[0].outside && Math.abs(one.list[0].pressure) < 20 && Math.abs(one.list[0].area - 0.012) < 1e-4 && Math.abs(one.list[0].amount - 0.012) < 1e-4 && still.stats.unconverged === 0, `${(one.list[0].area * 1e4).toFixed(2)} cm2 at ${one.list[0].pressure.toFixed(1)} Pa`);
		// A round pocket of air under the water: nothing holds it open without an atmosphere; with one it is a bubble.
		const emptyUnder = (simulation) => { const { n, x, y } = simulation.state, per = new Int32Array(1600); for (let p = 0; p < n; p += 1) per[Math.min(39, Math.floor(y[p] / 0.005)) * 40 + Math.min(39, Math.floor(x[p] / 0.005))] += 1; let empty = 0; for (let c = 0; c < 1040; c += 1) if (per[c] === 0) empty += 1; return empty; };
		const bubbleOf = (simulation) => {
			const told = simulation.bodies.read(), label = simulation.bodies.cells();
			let best = null;
			for (const body of told.list) {
				if (body.outside) continue;
				let sum = 0, many = 0, top = false;
				for (let c = 0; c < 1600; c += 1) if (label[c] === body.id) { sum += (Math.floor(c / 40) + 0.5) * 0.005; many += 1; if (c >= 1560) top = true; }
				if (!top && many > 0 && (!best || body.area > best.area)) best = { ...body, height: sum / many };
			}
			return best;
		};
		const fallen = solver.createSimulation(pocket);
		const holes = [emptyUnder(fallen)];
		run(fallen, 12);
		holes.push(emptyUnder(fallen));
		check('without an atmosphere a pocket in the water is closed at once', holes[0] > 30 && holes[1] === 0, `${holes[0]} empty cells under the surface at first, ${holes[1]} after 0.1 s`);
		for (const sealed of [false, true]) {
			const bubbling = solver.createSimulation({ ...pocket, atmosphere: ATM, sealed });
			run(bubbling, 6);
			const early = bubbleOf(bubbling);
			run(bubbling, 12);
			const later = bubbleOf(bubbling), ratio = later ? ((ATM + later.pressure) * later.area) / (ATM * later.amount) : 0;
			check(`with an atmosphere the pocket is a bubble that keeps its air and rises (${sealed ? 'sealed box' : 'box open to the air outside'})`, early !== null && later !== null && Math.abs(early.area - 12.9e-4) < 1e-4 && early.pressure > 400 && early.pressure < 1200 && Math.abs(ratio - 1) < 0.05 && later.area > 11e-4 && later.height > early.height + 0.02 && bubbling.stats.unconverged === 0, early && later ? `${(early.area * 1e4).toFixed(2)} cm2 at ${early.pressure.toFixed(0)} Pa and ${(early.height * 1000).toFixed(0)} mm after 0.05 s, ${(later.area * 1e4).toFixed(2)} cm2 at ${(later.height * 1000).toFixed(0)} mm after 0.15 s; pressure x area ${ratio.toFixed(3)} of the amount` : 'no bubble');
		}
		const thin = solver.createSimulation({ ...pocket, atmosphere: ATM / 20, sealed: true });
		run(thin, 6);
		const pressed = bubbleOf(thin);
		check('under a twentieth of the atmosphere the water presses the bubble visibly smaller', pressed !== null && pressed.area > 9e-4 && pressed.area < 11.6e-4 && pressed.pressure > 500, pressed ? `${(pressed.area * 1e4).toFixed(2)} cm2 at ${pressed.pressure.toFixed(0)} Pa after 0.05 s (12.9 cm2 at first)` : 'no bubble');
		// The box turned over at once: the water must change places with the air, which takes time, and the box keeps its air.
		const halfWay = (options, updates) => {
			const simulation = solver.createSimulation(options);
			let half = -1;
			for (let update = 1; update <= updates; update += 1) {
				simulation.update(() => [0, G]);
				if (half < 0) { const { n, y } = simulation.state; let sum = 0; for (let p = 0; p < n; p += 1) sum += y[p]; if (sum / n >= 0.1) half = update / 120; }
			}
			// (The module keeps one box: what is asked of this one is asked before the next is made.)
			const told = simulation.bodies.read();
			return { half, unconverged: simulation.stats.unconverged, lost: told.lost, largest: told.list.filter((body) => !body.outside).sort((a, b) => b.cells - a.cells)[0] };
		};
		const slab = halfWay(water, 60), turnedSealed = halfWay({ ...water, atmosphere: ATM, sealed: true }, 360), turnedOpen = halfWay({ ...water, atmosphere: ATM }, 360);
		const kept = turnedSealed.largest, hung = turnedOpen.largest;
		check('turned over, the water falls as one slab without an atmosphere and changes places with the air with one', slab.half > 0 && slab.half < 0.15 && turnedSealed.half > 0.3 && turnedSealed.half < 1 && turnedOpen.half > 0.3 && turnedOpen.half < 1 && turnedSealed.unconverged === 0 && turnedOpen.unconverged === 0, `half the way after ${slab.half.toFixed(2)} s, ${turnedSealed.half.toFixed(2)} s sealed, ${turnedOpen.half.toFixed(2)} s open`);
		check('a sealed box turned over keeps its air, at the pressure it had', kept !== undefined && kept.cells > 440 && Math.abs(kept.amount - 0.012) < 2.4e-4 && Math.abs(kept.pressure) < 500 && turnedSealed.lost === 0, kept ? `${kept.cells} cells, amount ${(kept.amount * 1e4).toFixed(1)} cm2, ${kept.pressure.toFixed(0)} Pa` : 'no body');
		check('in a box open to the air outside the air ends under the water, below the atmosphere by no more than the water\'s weight', hung !== undefined && hung.cells > 440 && hung.pressure < -100 && hung.pressure > -1600, hung ? `${hung.cells} cells at ${hung.pressure.toFixed(0)} Pa (the water's weight: ${(998.2 * G * 0.14).toFixed(0)} Pa)` : 'no body');
		// Shaken at the water's own beat with the lid closed: the pressure stays near the atmosphere's.
		const shaken = solver.createSimulation({ ...water, atmosphere: ATM, sealed: true });
		let low = 0, high = 0, finite = true;
		for (let update = 1; update <= 360; update += 1) {
			shaken.update((t) => [0.5 * G * Math.sin(4 * Math.PI * t), -G]);
			for (const body of shaken.bodies.read().list) if (body.cells >= 40) { if (body.pressure < low) low = body.pressure; if (body.pressure > high) high = body.pressure; }
		}
		for (let p = 0; p < shaken.state.n; p += 1) if (!Number.isFinite(shaken.state.x[p] + shaken.state.y[p])) finite = false;
		const after = shaken.bodies.read();
		check('a sealed box shaken hard keeps its air near the pressure it had', finite && shaken.stats.unconverged === 0 && low > -3000 && high < 3000 && after.lost === 0 && after.sealedMost > 1, `between ${low.toFixed(0)} and ${high.toFixed(0)} Pa in bodies of 40 cells or more; up to ${after.sealedMost} sealed bodies at once`);
	}
	{
		// Record 43: particles carry the gas. A sealed body's gas is with its puffs, a bubble smaller than a cell goes on as particles of air.
		const ATM = 101325, water = { liquids: ['water'], arrangement: 'layered', fill: 0.7 }, small = { ...water, pockets: [{ x: 0.1, y: 0.03, radius: 0.01 }] };
		const plain = solver.createSimulation(water);
		run(plain, 30);
		const none = plain.bodies.read();
		check('without an atmosphere there are no puffs and no gas to count', none.puffs.length === 0 && none.gas.total === 0 && none.shed === 0 && none.taken === 0);
		const still = solver.createSimulation({ ...water, atmosphere: ATM, sealed: true });
		run(still, 120);
		const calm = still.bodies.read(), cellsOf = still.bodies.cells();
		const inTheirBody = calm.puffs.every((puff) => cellsOf[Math.floor(puff.y / 0.005) * 40 + Math.floor(puff.x / 0.005)] === puff.id);
		const shares = calm.puffs.reduce((sum, puff) => sum + puff.amount, 0);
		check('the air over the liquid of a sealed box is held by 14 puffs with equal shares, spread over it', calm.puffs.length === 14 && inTheirBody && Math.abs(shares - calm.list[0].amount) < 1e-12 && calm.puffs.every((puff) => Math.abs(puff.amount - calm.puffs[0].amount) < 1e-15) && Math.abs(calm.puffs[0].area - 0.012 / 14) < 2e-6 && still.kinds.length === 1, `${calm.puffs.length} puffs of ${(calm.puffs[0].area * 1e4).toFixed(2)} cm2; kinds ${still.kinds.map((kind) => kind.name).join('+')}`);
		// (No two of them in the same place: the nearest pair is further apart than a cell and a half.)
		let nearest = Infinity;
		for (let a = 0; a < calm.puffs.length; a += 1) for (let b = a + 1; b < calm.puffs.length; b += 1) nearest = Math.min(nearest, Math.hypot(calm.puffs[a].x - calm.puffs[b].x, calm.puffs[a].y - calm.puffs[b].y));
		check('the puffs of a body keep apart', nearest > 0.02, `the nearest two are ${(nearest * 1000).toFixed(1)} mm apart`);
		// Shaken with the lid closed: the gas is in the bodies, in the liquid as particles of air, or in the crumbs, and the sum stays.
		const shaken = solver.createSimulation({ ...water, atmosphere: ATM, sealed: true });
		let least = Infinity, most = -Infinity, airMost = 0, puffsRight = true;
		for (let update = 1; update <= 360; update += 1) {
			shaken.update((t) => [0.5 * G * Math.sin(4 * Math.PI * t), -G]);
			const told = shaken.bodies.read();
			least = Math.min(least, told.gas.total); most = Math.max(most, told.gas.total); airMost = Math.max(airMost, told.gas.inLiquid / 6.25e-6);
			if (update % 30 === 0) for (const body of told.list) { const sum = told.puffs.filter((puff) => puff.id === body.id).reduce((total, puff) => total + puff.amount, 0); if (Math.abs(sum - body.amount) > 1e-9 * body.amount) puffsRight = false; }
		}
		const after = shaken.bodies.read(), airKind = shaken.kinds.findIndex((kind) => kind.name === 'air');
		let airNow = 0;
		for (let p = 0; p < shaken.state.n; p += 1) if (shaken.state.kind[p] === airKind) airNow += 1;
		check('a sealed box shaken hard keeps all of its gas: in its bodies, and as particles of air in the liquid', Math.abs(least - 0.012) < 1e-6 && most - least < 1e-12 && after.lost === 0 && after.moved === 0 && after.shed > 1e-4 && after.taken > 1e-4 && airMost >= 10 && Math.abs(after.gas.inLiquid - airNow * 6.25e-6) < 1e-12 && shaken.stats.unconverged === 0, `between ${(least * 1e4).toFixed(6)} and ${(most * 1e4).toFixed(6)} cm2; ${(after.shed * 1e4).toFixed(1)} cm2 shed into the liquid and ${(after.taken * 1e4).toFixed(1)} taken back, up to ${airMost.toFixed(0)} particles of air at once`);
		check('every sealed body\'s puffs hold what the body holds', puffsRight && after.puffs.length >= 10);
		// A bubble too small to stay a body: its gas reaches the air over the liquid all the same.
		for (const sealed of [true, false]) {
			const rising = solver.createSimulation({ ...small, atmosphere: ATM, sealed });
			run(rising, 1);
			const first = rising.bodies.read();
			run(rising, 179);
			const last = rising.bodies.read(), under = last.list.filter((body) => !body.outside && body.cells < 300).reduce((sum, body) => sum + body.amount, 0) + last.gas.inLiquid;
			if (sealed) check('the gas of a small bubble comes up to the air over the liquid (sealed box)', Math.abs(first.gas.total - 0.012324) < 2e-6 && Math.abs(last.gas.total - first.gas.total) < 1e-9 && under < 1e-5 && last.shed > 5e-5 && last.lost === 0 && rising.stats.unconverged === 0, `${(first.gas.total * 1e4).toFixed(2)} cm2 in the box at first and ${(last.gas.total * 1e4).toFixed(2)} after 1.5 s, of which ${(under * 1e4).toFixed(2)} still under the surface; ${(last.shed * 1e4).toFixed(2)} cm2 went as particles`);
			else check('the gas of a small bubble leaves a box that is open to the air outside', under < 1e-5 && last.gas.total < 1e-5 && last.shed > 5e-5 && rising.stats.unconverged === 0, `${(last.gas.total * 1e4).toFixed(2)} cm2 left in the box after 1.5 s; ${(last.shed * 1e4).toFixed(2)} cm2 went as particles, ${(last.lost * 1e4).toFixed(2)} cm2 of them out`);
		}
	}
	{
		// Record 44: bodies of gas with pipes and with the wheel.
		const ATM = 101325, PARTICLE = 6.25e-6, water = { liquids: ['water'], arrangement: 'layered', fill: 0.7 }, shut = { ...water, atmosphere: ATM, sealed: true };
		const top = { x: 0.05, y: 0.18, radius: 0.008 }, floor = { x: 0.1, y: 0.015, radius: 0.008 }, low = { x: 0.15, y: 0.03, radius: 0.01 };
		const largest = (told) => told.list.filter((body) => !body.outside).sort((a, b) => b.cells - a.cells)[0];
		// An air pump in a sealed box: what it draws from the air over the liquid comes out at the floor (as bubbles since record 49; the particles of air in the liquid are what the bubbles shed), and the box keeps its gas.
		const round = solver.createSimulation(shut);
		round.pipes.set([{ flow: 0.0005, capacity: 0, inlets: [top], outlets: [floor] }]);
		let least = Infinity, most = -Infinity, airMost = 0;
		for (let update = 1; update <= 240; update += 1) {
			round.update(() => [0, -G]);
			const told = round.bodies.read();
			least = Math.min(least, told.gas.total); most = Math.max(most, told.gas.total); airMost = Math.max(airMost, told.gas.inLiquid / PARTICLE);
		}
		const pumped = round.bodies.read();
		check('an air pump in a sealed box draws the air over the liquid at its rate, lets it out as bubbles, and the box keeps all of its gas', most - least < 1e-12 && Math.abs(pumped.drawn - 0.001) < 2e-5 && pumped.bubbles >= 2 && pumped.blown > 0.0005 && pumped.lost === 0 && pumped.pumps[0] === 1 && round.stats.unconverged === 0,
			`${(pumped.drawn * 1e4).toFixed(2)} cm2 drawn in 2 s at 5 cm2/s; ${(least * 1e4).toFixed(6)} to ${(most * 1e4).toFixed(6)} cm2 in the box and its pipe; ${pumped.bubbles} bubbles started, which took ${(pumped.blown * 1e4).toFixed(2)} cm2; up to ${airMost.toFixed(0)} particles of air in the liquid`);
		// Air let in from a tank: the box holds more, and its pressure is the gas law's.
		const filled = solver.createSimulation(shut);
		filled.pipes.set([{ flow: 0.001, capacity: 0, content: new Array(100).fill('air'), outlets: [floor] }]);
		run(filled, 1);
		const before = filled.bodies.read().gas.total;
		run(filled, 299);
		const more = filled.bodies.read(), head = largest(more), lawful = ATM * (100 * PARTICLE) / 0.012;
		check('air let into a sealed box from a tank raises its pressure by the gas law', Math.abs(before - (0.012 + 100 * PARTICLE)) < 1e-7 && Math.abs(more.gas.total - before) < 1e-12 && more.gas.inPipes === 0 && head !== undefined && Math.abs(head.pressure - lawful) < 0.05 * lawful && filled.stats.unconverged === 0,
			`${(before * 1e4).toFixed(4)} cm2 with the tank's 100 particles of air; the air over the liquid ends ${head ? head.pressure.toFixed(0) : '?'} Pa over the atmosphere (the gas law: ${lawful.toFixed(0)} Pa)`);
		// A pump stops where the pressure it meets is all it can push against.
		const pressed = solver.createSimulation(shut);
		pressed.pipes.set([{ flow: 0.003, capacity: 0, push: 3000, content: new Array(1600).fill('water'), outlets: [low] }]);
		run(pressed, 180);
		const stopped = pressed.bodies.read(), heldThen = pressed.pipes.read().pipes[0].held;
		run(pressed, 60);
		const still = pressed.bodies.read(), heldNow = pressed.pipes.read().pipes[0].held, over = largest(still);
		check('a pump that pushes 3 kPa stops filling a sealed box when the box pushes back as hard', stopped.pumps[0] < 0.05 && still.pumps[0] < 0.05 && heldNow === heldThen && heldNow > 1500 && over !== undefined && over.pressure > 1500 && over.pressure < 3000 && pressed.stats.unconverged === 0,
			`the pump keeps ${still.pumps[0].toFixed(2)} of its flow; ${1600 - heldNow} of its tank's 1600 particles went in; the air over the liquid is ${over ? over.pressure.toFixed(0) : '?'} Pa over the atmosphere (the outlet lies 11 cm under the liquid)`);
		// Water pumped out: the air over it takes the room, thinner by the gas law.
		const drained = solver.createSimulation(shut);
		drained.pipes.set([{ flow: 0.003, capacity: 0.03, inlets: [low] }]);
		run(drained, 240);
		const thin = drained.bodies.read(), stretched = largest(thin);
		check('water pumped out of a sealed box stretches the air over it by the gas law', stretched !== undefined && stretched.area > 0.0170 && stretched.area < 0.0185 && Math.abs(stretched.area * (ATM + stretched.pressure) - stretched.amount * ATM) < 0.01 * stretched.amount * ATM && Math.abs(thin.gas.total - 0.012) < 1e-7 && drained.stats.unconverged === 0,
			stretched ? `${(stretched.area * 1e4).toFixed(1)} cm2 at ${(stretched.pressure / 1000).toFixed(2)} kPa under the atmosphere's pressure after 2 s at 30 cm2/s; it holds ${(stretched.amount * 1e4).toFixed(2)} cm2` : 'no sealed body');
		// The air itself pumped out: a volume at the box's own pressure each second, so what is left falls off as exp(-flow t / area).
		const emptied = solver.createSimulation(shut);
		emptied.pipes.set([{ flow: 0.003, capacity: 0.03, inlets: [top] }]);
		run(emptied, 1);
		const whole = emptied.bodies.read().gas.total;
		run(emptied, 239);
		const rare = emptied.bodies.read(), left = largest(rare), law = whole * Math.exp(-0.003 * 2 / 0.012);
		let speed = 0;
		for (let p = 0; p < emptied.state.n; p += 1) speed += Math.hypot(emptied.state.vx[p], emptied.state.vy[p]);
		check('a pump that draws the air out of a sealed box takes a share of what is left each second', left !== undefined && Math.abs(left.amount - law) < 0.01 * law && Math.abs(rare.gas.total - whole) < 1e-12 && Math.abs(rare.gas.inPipes + left.amount - whole) < 1e-9 && speed / emptied.state.n < 0.002 && emptied.stats.unconverged === 0,
			left ? `${(left.amount * 1e4).toFixed(2)} cm2 left after 2 s at 30 cm2/s (as a share each second: ${(law * 1e4).toFixed(2)}), at ${(left.pressure / 1000).toFixed(2)} kPa; ${(rare.gas.inPipes * 1e4).toFixed(2)} cm2 in the pipe; the liquid moves ${(1000 * speed / emptied.state.n).toFixed(2)} mm/s` : 'no sealed body');
		// In an open box the air a pump blows in leaves at the top.
		const vented = solver.createSimulation({ ...water, atmosphere: ATM });
		vented.pipes.set([{ flow: 0.0005, capacity: 0, inlets: [top], outlets: [floor] }]);
		run(vented, 360);
		const gone = vented.bodies.read();
		// (Record 49: the air leaves as bubbles, bodies of gas that the air outside takes in (`joined`), and as the particles their fragments are (`lost`).)
		const left49 = gone.lost + gone.joined;
		check('in an open box the air a pump blows in at the floor leaves to the air outside', left49 > 0.0006 && left49 < 0.0015 && gone.bubbles >= 2 && gone.drawn === 0 && gone.gas.total < 0.0009 && Math.abs(left49 + gone.gas.total - 0.0015) < 0.0001 && vented.stats.unconverged === 0, `${(left49 * 1e4).toFixed(1)} of 15 cm2 has left after 3 s (${(gone.joined * 1e4).toFixed(1)} in bubbles, ${(gone.lost * 1e4).toFixed(1)} as particles); ${(gone.gas.total * 1e4).toFixed(2)} cm2 is on its way; ${gone.bubbles} bubbles started`);
		// The wheel. In the air alone it presses nothing and nothing presses it.
		const aired = solver.createSimulation({ ...shut, fill: 0.5 });
		aired.wheel.set({ x: 0.1, y: 0.15, paddles: 8, drive: 'motor', speed: 6 });
		let twist = 0, low44 = Infinity, high44 = -Infinity, kept = true;
		const start = (run(aired, 1), aired.bodies.read().gas.total);
		for (let update = 2; update <= 120; update += 1) {
			aired.update(() => [0, -G]);
			const told = aired.bodies.read(), body = largest(told);
			twist = Math.max(twist, Math.abs(aired.wheel.read().torque)); low44 = Math.min(low44, body.pressure); high44 = Math.max(high44, body.pressure);
			if (Math.abs(told.gas.total - start) > 1e-12) kept = false;
		}
		check('a wheel that turns in the air of a sealed box presses nothing: no torque, and the air keeps its pressure', twist < 1e-9 && low44 > -100 && high44 < 100 && kept && aired.stats.unconverged === 0, `torque up to ${twist.toExponential(1)} N m; the air between ${low44.toFixed(0)} and ${high44.toFixed(0)} Pa`);
		// A sealed box that starts with a wheel half in its still water starts at the atmosphere's pressure: its air is what the wheel and the liquid leave of the box.
		const afloat = solver.createSimulation(shut);
		afloat.wheel.set({ x: 0.1, y: 0.14, paddles: 8 });
		run(afloat, 1);
		const sealedIn = afloat.bodies.read().gas.total;
		run(afloat, 239);
		const rested = afloat.bodies.read(), pressedOn = largest(rested), resting = afloat.wheel.read().turned;
		check('a sealed box that starts with a wheel half in its still water starts at the atmosphere\'s pressure, and the wheel stays where it is', Math.abs(resting) < 0.2 && sealedIn > 0.0100 && sealedIn < 0.0101 && Math.abs(rested.gas.total - sealedIn) < 1e-12 && pressedOn !== undefined && Math.abs(pressedOn.pressure) < 500 && afloat.stats.unconverged === 0,
			`turned ${resting.toFixed(3)} rad in 2 s; the air, ${(sealedIn * 1e4).toFixed(2)} cm2 of it, is ${pressedOn ? pressedOn.pressure.toFixed(0) : '?'} Pa from the atmosphere's pressure`);
		// Air let in beside it: the air's pressure rises on the paddles in the air and, through the liquid, on those under it, and the two cancel.
		afloat.pipes.set([{ flow: 0.001, capacity: 0, content: new Array(100).fill('air'), outlets: [{ x: 0.03, y: 0.015, radius: 0.008 }] }]);
		run(afloat, 360);
		const risen = largest(afloat.bodies.read()), pushed = afloat.wheel.read().turned - resting;
		check('more air in the sealed box presses on the wheel\'s paddles from both sides: the wheel stays', risen !== undefined && risen.pressure > 5000 && risen.pressure < 7500 && Math.abs(pushed) < 0.3 && afloat.stats.unconverged === 0,
			`${risen ? (risen.pressure / 1000).toFixed(2) : '?'} kPa over the atmosphere after 100 particles of air were let in at the far side of the floor; the wheel turned ${pushed.toFixed(3)} rad in those 3 s`);
		// A wheel in an open box: the pockets of air its paddles take under the water are sealed, not the air outside (the hub over a cell is no lid).
		const dipped = solver.createSimulation({ ...water, atmosphere: ATM });
		dipped.wheel.set({ x: 0.1, y: 0.14, paddles: 8, drive: 'motor', speed: 6 });
		run(dipped, 240);
		const carried = dipped.bodies.read();
		check('the air a wheel\'s paddles take under the water of an open box is sealed in (the hub is no lid)', carried.sealedMean > 1.5 && carried.sealedMost >= 4 && dipped.stats.unconverged === 0, `${carried.sealedMean.toFixed(2)} sealed bodies on average, up to ${carried.sealedMost}`);
		// Water poured on a free wheel: open or sealed, the wheel turns alike, and faster than without an atmosphere (its lower paddles run in the air they hold).
		const speeds = [];
		for (const extra of [{}, { atmosphere: ATM }, { atmosphere: ATM, sealed: true }]) {
			const poured = solver.createSimulation({ ...water, ...extra });
			poured.wheel.set({ x: 0.11, y: 0.15, paddles: 8 });
			poured.pipes.set([{ flow: 0.003, capacity: 0.0005, inlets: [{ x: 0.17, y: 0.03, radius: 0.01 }], outlets: [{ x: 0.085, y: 0.19, radius: 0.008 }] }]);
			run(poured, 180);
			const from = poured.wheel.read().turned, first = poured.bodies.read().gas.total;
			let steady = true;
			for (let update = 181; update <= 420; update += 1) { poured.update(() => [0, -G]); if (extra.sealed && Math.abs(poured.bodies.read().gas.total - first) > 1e-12) steady = false; }
			speeds.push((poured.wheel.read().turned - from) / 2);
			if (!steady || poured.stats.unconverged !== 0) speeds.push(NaN);
		}
		check('water poured on a free wheel turns it alike in an open box and a sealed one, and faster than with no air to hold', speeds.length === 3 && speeds[1] > 8 && speeds[2] > 8 && Math.abs(speeds[1] - speeds[2]) < 3 && speeds[0] < 0.85 * Math.min(speeds[1], speeds[2]),
			`${speeds.map((speed) => speed.toFixed(1)).join(', ')} rad/s from 1.5 to 3.5 s: without an atmosphere, open, sealed`);
	}
	{
		// Record 45: with an atmosphere what boils is gas. A particle's worth of vapour takes 142 particles' areas at the atmosphere's pressure and at 100 C (record 46).
		const ATM = 101325, PARTICLE = 6.25e-6, LATENT = 540, water = { liquids: ['water'], arrangement: 'layered', fill: 0.7 }, floor = { x: 0.1, y: 0.01, radius: 0.015 };
		const count = (simulation, name) => { let n = 0; const { kind } = simulation.state; for (let p = 0; p < simulation.state.n; p += 1) if (simulation.kinds[kind[p]].name === name) n += 1; return n; };
		const vapourOf = (told, name) => told.steam.ofKind.find((entry) => entry.name === name)?.particles ?? 0;
		const inPipes = (simulation, name) => { let n = 0; simulation.pipes.read().pipes.forEach((pipe, at) => { for (const k of simulation.pipes.content(at, pipe.held)) if (k >= 0 && simulation.kinds[k].name === name) n += 1; }); return n; };
		const heatOf = (simulation, name) => { let sum = 0; const { kind, warmth } = simulation.state; for (let p = 0; p < simulation.state.n; p += 1) if (simulation.kinds[kind[p]].name === name) sum += warmth[p]; return sum; };
		// (Through `updates` updates: how far each liquid's particles and vapour together are from what the box started with, the pressures of
		// the sealed bodies of 20 cells and more, the fastest particle, the air, and what the points of heat gave.)
		const follow = (simulation, updates, first, piped = false) => {
			const seen = { gap: 0, low: Infinity, high: -Infinity, fastest: 0, airLow: Infinity, airHigh: -Infinity, given: 0 };
			for (let update = 0; update < updates; update += 1) {
				simulation.update(down);
				const told = simulation.bodies.read();
				for (const name of Object.keys(first)) seen.gap = Math.max(seen.gap, Math.abs(count(simulation, name) + (piped ? inPipes(simulation, name) : 0) + vapourOf(told, name) - first[name]));
				for (const body of told.list) if (!body.outside && body.cells >= 20) { seen.low = Math.min(seen.low, body.pressure); seen.high = Math.max(seen.high, body.pressure); }
				seen.airLow = Math.min(seen.airLow, told.gas.air); seen.airHigh = Math.max(seen.airHigh, told.gas.air);
				const { n, vx, vy } = simulation.state;
				for (let p = 0; p < n; p += 1) { const speed = Math.hypot(vx[p], vy[p]); if (speed > seen.fastest) seen.fastest = speed; }
				for (const point of simulation.heat.read().points) seen.given += (point.reached * point.power) / 120;
			}
			return seen;
		};
		const curve = (gauge) => { const x = (373.15 / 4893) * Math.log(1 + gauge / ATM); return (373.15 * x) / (1 - x); };
		// An open box at a steady boil: bubbles rise, the vapour turns back under the wall above and falls as drops, and nothing is lost.
		const open = solver.createSimulation({ ...water, ambient: 95, atmosphere: ATM });
		open.heat.set([{ ...floor, power: 50 }]);
		const openFirst = { water: count(open, 'water') }, openHeat = heatOf(open, 'water');
		const boiling = follow(open, 720, openFirst);
		const openTold = open.bodies.read(), openWarm = open.heat.read(), vapours = openTold.steam;
		check('water that boils under an atmosphere keeps its amount: its particles and its vapour together are what the box had', boiling.gap < 1e-9 && openWarm.boiled >= 5 && vapours.dripped >= 3 && open.stats.unconverged === 0,
			`${count(open, 'water')} particles and ${vapourOf(openTold, 'water').toFixed(3)} particles' worth of vapour of ${openFirst.water}; ${openWarm.boiled} boiled and ${vapours.dripped} fell as drops from the wall above in 6 s at 50 K/s`);
		const sealedVapour = openTold.list.reduce((sum, body) => sum + body.vapour, 0);
		check('a particle\'s worth of vapour is 142 particles\' areas at the atmosphere\'s pressure and at 100 C: at the box\'s own 95 C, that much less', Math.abs(sealedVapour - vapours.inBodies * 142 * PARTICLE * ((95 + 273.15) / 373.15)) < 1e-12 && vapours.risen > 3,
			`${(sealedVapour * 1e4).toFixed(4)} cm2 of vapour in the bubbles (counted at 95 C), ${vapours.inBodies.toFixed(4)} particles' worth`);
		check('an open box boils at the atmosphere\'s boiling point, calmly', Math.abs(openWarm.lift) < 0.6 && openWarm.mean > 98 && openWarm.mean < 100.5 && boiling.low > -3000 && boiling.high < 5000 && boiling.fastest < 5,
			`the liquid's mean ${openWarm.mean.toFixed(2)} C; bubbles of 20 cells and more ${(boiling.low / 1000).toFixed(2)} to ${(boiling.high / 1000).toFixed(2)} kPa over the atmosphere; the fastest particle ${boiling.fastest.toFixed(2)} m/s`);
		// (The heat: what the liquid holds more than at the start, what the vapour holds (its latent heat, and the 5 K that brought its
		// liquid to the boiling point), and what left by the wall above. The air's particles take a little more: see the record.)
		const accounted = heatOf(open, 'water') - openHeat + (vapours.inBodies + vapours.outside + vapours.waiting + vapours.wisps) * (5 + LATENT) + vapours.turnedBack * 5 + openWarm.lost;
		check('the heat a point gives is in the liquid, in the vapour, or has left by the wall above', Math.abs(accounted / boiling.given - 1) < 0.01 && openWarm.lost > 0,
			`given ${boiling.given.toFixed(0)}, found ${accounted.toFixed(0)} (kelvin of one particle); ${openWarm.lost.toFixed(0)} of it left by the wall above`);
		// A sealed box: the vapour stays, the pressure rises and the boiling point with it. Cooled, it comes back.
		const shut = solver.createSimulation({ ...water, ambient: 95, atmosphere: ATM, sealed: true });
		shut.heat.set([{ ...floor, power: 150 }]);
		const shutFirst = { water: count(shut, 'water') };
		const cooker = follow(shut, 960, shutFirst);
		const shutTold = shut.bodies.read(), shutWarm = shut.heat.read(), head = shutTold.list.filter((body) => !body.outside).sort((a, b) => b.cells - a.cells)[0];
		check('a sealed box that boils keeps its air and its water, and its pressure rises', cooker.gap < 1e-9 && cooker.airHigh - cooker.airLow < 1e-12 && Math.abs(cooker.airLow - 0.012) < 1e-9 && shutWarm.gauge > 30000 && shutWarm.gauge < 120000 && head !== undefined && Math.abs(head.pressure - shutWarm.gauge) < 8000 && shut.stats.unconverged === 0,
			`${(cooker.airLow * 1e4).toFixed(6)} cm2 of air throughout; after 8 s at 150 K/s its gas is ${(shutWarm.gauge / 1000).toFixed(1)} kPa over the atmosphere (the air over the liquid: ${head ? (head.pressure / 1000).toFixed(1) : '?'} kPa)`);
		check('the boiling point follows the pressure of the box\'s gas, and the water is hotter than it could be in the open', Math.abs(shutWarm.lift - curve(shutWarm.gauge)) < 1e-9 && shutWarm.lift > 8 && shutWarm.mean > 105 && Math.abs(shutWarm.warmest - (100 + shutWarm.lift)) < 0.01,
			`water boils at ${(100 + shutWarm.lift).toFixed(1)} C in it; the liquid's mean ${shutWarm.mean.toFixed(1)} C`);
		check('no body of gas in a sealed box that boils falls far under the atmosphere, and no particle is thrown', cooker.low > -5000 && cooker.fastest < 5,
			`bodies of 20 cells and more ${(cooker.low / 1000).toFixed(2)} to ${(cooker.high / 1000).toFixed(2)} kPa; the fastest particle ${cooker.fastest.toFixed(2)} m/s`);
		shut.heat.set([{ x: 0.1, y: 0.1, radius: 0.03, power: -300 }]);
		const cooled = follow(shut, 480, shutFirst), cold = shut.heat.read(), coldTold = shut.bodies.read(), coldHead = coldTold.list.filter((body) => !body.outside).sort((a, b) => b.cells - a.cells)[0];
		// (Record 46: its air is as warm as the liquid along it, and pushes by that. What a gas at that temperature gives in that room:)
		const coldLaw = coldHead ? ATM * ((coldHead.amount * (coldHead.celsius + 273.15)) / (95 + 273.15) / coldHead.area - 1) : NaN;
		check('cooled, the sealed box\'s vapour is water again, and its air pushes as its temperature has it', cooled.gap < 1e-9 && Math.abs(cold.gauge - coldLaw) < 1500 && cold.gauge < 1000 && cold.gauge > -30000 && coldTold.steam.particles < 0.5 && cold.mean < 60 && cooled.low > -30000 && shut.stats.unconverged === 0,
			`${(cold.gauge / 1000).toFixed(2)} kPa over the atmosphere after 4 s of a cold point (${(coldLaw / 1000).toFixed(2)} by its air at ${coldHead ? coldHead.celsius.toFixed(1) : '?'} C); ${coldTold.steam.particles.toFixed(2)} particles' worth of vapour left; the liquid's mean ${cold.mean.toFixed(1)} C`);
		// Under twice the atmosphere water boils at about 121 C. (The bubbles take room and the air is warmed a little: the box ends somewhat over twice.)
		const pressed = solver.createSimulation({ ...water, ambient: 99, atmosphere: ATM, sealed: true });
		pressed.pipes.set([{ flow: 0.004, capacity: 0, content: new Array(1920).fill('air'), outlets: [{ x: 0.1, y: 0.18, radius: 0.008 }] }]);
		run(pressed, 480);
		pressed.heat.set([{ ...floor, power: 150 }]);
		run(pressed, 120);
		const twice = pressed.heat.read(), twiceTold = pressed.bodies.read();
		check('with as much air again pumped into a sealed box, water boils at over 120 C', twice.gauge > 95000 && twice.gauge < 125000 && twice.lift > 20 && twice.lift < 24.5 && Math.abs(twice.warmest - (100 + twice.lift)) < 0.01 && twice.boiled + twiceTold.steam.risen > 1 && pressed.stats.unconverged === 0,
			`the box's gas ${(twice.gauge / 1000).toFixed(1)} kPa over the atmosphere; the warmest water ${twice.warmest.toFixed(2)} C; ${twice.boiled} particles boiled in 1 s at 150 K/s`);
		// Syrup, which hardly moves, boils as well. (A boiling point that fell with the height left its particles a trace short of their latent heat for ever.)
		const thick = solver.createSimulation({ liquids: ['syrup'], arrangement: 'layered', fill: 0.7, ambient: 100, atmosphere: ATM });
		thick.heat.set([{ ...floor, power: 100 }]);
		const thickFirst = { syrup: count(thick, 'syrup') }, slow = follow(thick, 240, thickFirst), thickWarm = thick.heat.read();
		let kept = 0;
		{ const { warmth, n } = thick.state; for (let p = 0; p < n; p += 1) if (warmth[p] > 5 + thickWarm.lift) kept += warmth[p] - 5 - thickWarm.lift; }
		check('syrup at rest boils at its point of heat, and holds no heat back', slow.gap < 1e-9 && thickWarm.boiled >= 5 && kept / LATENT < 2 && thick.stats.unconverged === 0,
			`${thickWarm.boiled} particles boiled in 2 s at 100 K/s; ${(kept / LATENT).toFixed(2)} particles' worth of latent heat held in the liquid`);
		// In cold water a bubble does not reach the surface: its vapour turns back in the liquid.
		const chilly = solver.createSimulation({ ...water, atmosphere: ATM });
		chilly.heat.set([{ ...floor, power: 400 }]);
		const chillyFirst = { water: count(chilly, 'water') }, short = follow(chilly, 480, chillyFirst), chillyWarm = chilly.heat.read(), chillyTold = chilly.bodies.read();
		check('in cold water the vapour of a bubble turns back in the liquid, and none reaches the wall above', short.gap < 1e-9 && chillyWarm.boiled >= 10 && chillyTold.steam.dripped === 0 && chillyTold.steam.formed >= chillyWarm.boiled - 5 && chillyTold.steam.particles < 5 && chillyWarm.mean < 60 && chilly.stats.unconverged === 0,
			`${chillyWarm.boiled} boiled and ${chillyTold.steam.formed} were liquid again in 4 s at 400 K/s from 20 C; the liquid's mean ${chillyWarm.mean.toFixed(1)} C`);
		// A round sealed box. (With the boiling point taken from the pressure the solve left in each cell, this one fell to a twentieth of the atmosphere at 7.65 s and threw a particle at 61 m/s.)
		const round = solver.createSimulation({ ...water, ambient: 90, atmosphere: ATM, shape: 'circle', sealed: true });
		round.heat.set([{ x: 0.1, y: 0.02, radius: 0.015, power: 100 }]);
		const roundFirst = { water: count(round, 'water') }, turned = follow(round, 1080, roundFirst), roundWarm = round.heat.read();
		check('a round sealed box boils for 9 s without a body of gas far under the atmosphere', turned.gap < 1e-9 && turned.airHigh - turned.airLow < 1e-12 && turned.low > -5000 && turned.fastest < 5 && roundWarm.mean > 104 && round.stats.unconverged === 0,
			`bodies of 20 cells and more ${(turned.low / 1000).toFixed(2)} to ${(turned.high / 1000).toFixed(2)} kPa; the fastest particle ${turned.fastest.toFixed(2)} m/s; the liquid's mean ${roundWarm.mean.toFixed(1)} C`);
		// Three liquids and an air pump in a sealed box: each liquid keeps its amount, in the box, in the pipe and as vapour, and the air stays air.
		const mixed = solver.createSimulation({ liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.7, ambient: 90, atmosphere: ATM, sealed: true });
		mixed.heat.set([{ ...floor, power: 100 }]);
		mixed.pipes.set([{ flow: 0.0005, capacity: 0, inlets: [{ x: 0.05, y: 0.18, radius: 0.008 }], outlets: [{ x: 0.17, y: 0.015, radius: 0.008 }] }]);
		const mixedFirst = { oil: count(mixed, 'oil'), water: count(mixed, 'water'), syrup: count(mixed, 'syrup') }, pumped = follow(mixed, 720, mixedFirst, true), mixedTold = mixed.bodies.read(), mixedWarm = mixed.heat.read();
		check('with three liquids and an air pump in a sealed box that boils, each liquid keeps its amount and the air stays air', pumped.gap < 1e-9 && pumped.airHigh - pumped.airLow < 1e-12 && mixedTold.drawn > 0.002 && mixedWarm.boiled >= 5 && mixed.stats.unconverged === 0,
			`${(pumped.airLow * 1e4).toFixed(6)} cm2 of air throughout, ${(mixedTold.drawn * 1e4).toFixed(1)} cm2 of it drawn through the pipe; ${mixedWarm.boiled} particles of syrup boiled in 6 s at 100 K/s`);
		// Without an atmosphere nothing of this: the boiling point stays, and what boils is a particle of vapour, as before.
		const plain = solver.createSimulation({ ...water, ambient: 95 });
		plain.heat.set([{ ...floor, power: 150 }]);
		run(plain, 240);
		const plainWarm = plain.heat.read(), plainTold = plain.bodies.read();
		check('without an atmosphere the boiling point stays where it was, and what boils is a particle of vapour', plainWarm.lift === 0 && plainWarm.gauge === 0 && plainTold.steam.particles === 0 && plainWarm.boiled > 0 && count(plain, 'steam') + plainWarm.condensed + plainWarm.escaped === plainWarm.boiled,
			`${plainWarm.boiled} boiled in 2 s at 150 K/s; ${count(plain, 'steam')} particles of vapour in the box`);
	}
	{
		// Record 46: a gas has a temperature. It pushes with its amount times its absolute temperature over the box's own.
		const ATM = 101325, PARTICLE = 6.25e-6, LATENT = 540, water = { liquids: ['water'], arrangement: 'layered', fill: 0.7 }, floor = { x: 0.1, y: 0.01, radius: 0.015 }, above = { x: 0.1, y: 0.17, radius: 0.015 };
		const largest = (told) => told.list.filter((body) => !body.outside).sort((a, b) => b.cells - a.cells)[0];
		// (What a body's gas pushes with, over the atmosphere's pressure, by its amount, its temperature and the area it has.)
		const byLaw = (body, ambient) => ATM * ((body.amount * (body.celsius + 273.15)) / (ambient + 273.15) / body.area - 1);
		const curve = (gauge) => { const x = (373.15 / 4893) * Math.log(1 + gauge / ATM); return (373.15 * x) / (1 - x); };
		// A sealed box whose liquid is warmed and does not boil: the air over it follows the liquid, and its pressure rises with its temperature.
		const shut = solver.createSimulation({ ...water, atmosphere: ATM, sealed: true, boiling: false });
		shut.heat.set([{ ...floor, power: 150 }]);
		run(shut, 1440);
		const shutTold = shut.bodies.read(), shutWarm = shut.heat.read(), over = largest(shutTold);
		check('the air over a liquid that is warmed in a sealed box is warmed by it, and pushes harder: by its temperature', over !== undefined && over.celsius > 45 && over.celsius < shutWarm.mean + 15 && Math.abs(over.pressure - byLaw(over, 20)) < 500 && over.pressure > 8000 && Math.abs(shutTold.gas.air - 0.012) < 1e-9 && shutTold.steam.particles === 0 && shut.stats.unconverged === 0,
			`after 12 s at 150 K/s the liquid's mean is ${shutWarm.mean.toFixed(1)} C, the air over it ${over ? over.celsius.toFixed(1) : '?'} C and ${over ? (over.pressure / 1000).toFixed(2) : '?'} kPa over the atmosphere (${over ? (byLaw(over, 20) / 1000).toFixed(2) : '?'} by its amount, temperature and area); ${(shutTold.gas.air * 1e4).toFixed(4)} cm2 of air`);
		check('the boiling point follows the pressure that warm air makes', Math.abs(shutWarm.lift - curve(shutWarm.gauge)) < 1e-9 && shutWarm.lift > 2 && Math.abs(shutWarm.gauge - over.pressure) < 500,
			`water would boil at ${(100 + shutWarm.lift).toFixed(1)} C in it`);
		// A point of heat in the air of a sealed box warms the air, and takes nothing from the liquid.
		const aired = solver.createSimulation({ ...water, atmosphere: ATM, sealed: true });
		aired.heat.set([{ ...above, power: 400 }]);
		run(aired, 720);
		const airedTold = aired.bodies.read(), airedWarm = aired.heat.read(), hot = largest(airedTold);
		check('a point of heat in the air of a sealed box warms the air, and the liquid stays as it is', hot !== undefined && hot.celsius > 70 && hot.celsius <= 150 && Math.abs(hot.pressure - byLaw(hot, 20)) < 300 && hot.pressure > 15000 && airedWarm.mean === 20 && airedWarm.warmest === 20 && airedWarm.points[0].reached === 0 && aired.stats.unconverged === 0,
			`after 6 s at 400 K/s the air is ${hot ? hot.celsius.toFixed(1) : '?'} C and ${hot ? (hot.pressure / 1000).toFixed(2) : '?'} kPa over the atmosphere; the liquid ${airedWarm.coolest.toFixed(1)} to ${airedWarm.warmest.toFixed(1)} C`);
		// A cold point there: the air is as cold as a point makes anything, and the box is under the atmosphere.
		const chilled = solver.createSimulation({ ...water, atmosphere: ATM, sealed: true });
		chilled.heat.set([{ ...above, power: -150 }]);
		run(chilled, 720);
		const chilledTold = chilled.bodies.read(), cold = largest(chilledTold);
		check('a cold point in the air of a sealed box leaves the box under the atmosphere', cold !== undefined && Math.abs(cold.celsius) < 0.5 && Math.abs(cold.pressure - ATM * (273.15 / 293.15 - 1)) < 300 && chilled.stats.unconverged === 0,
			`after 6 s at -150 K/s the air is ${cold ? cold.celsius.toFixed(1) : '?'} C and ${cold ? (cold.pressure / 1000).toFixed(2) : '?'} kPa over the atmosphere (a gas at 0 C that filled its room at 20 C: ${((ATM * (273.15 / 293.15 - 1)) / 1000).toFixed(2)})`);
		// An open box that boils: its bubbles are as warm as the water, so a particle's worth of vapour takes 142 areas there; and all the heat is found.
		const open = solver.createSimulation({ ...water, ambient: 95, atmosphere: ATM });
		open.heat.set([{ ...floor, power: 150 }]);
		let heatFirst = 0;
		{ const { kind, warmth } = open.state; for (let p = 0; p < open.state.n; p += 1) if (open.kinds[kind[p]].name === 'water') heatFirst += warmth[p]; }
		let given = 0, sum = 0, weight = 0, coolest = Infinity, warmest = -Infinity;
		for (let update = 0; update < 720; update += 1) {
			open.update(down);
			for (const point of open.heat.read().points) given += (point.reached * point.power) / 120;
			if (update < 240) continue;
			for (const body of open.bodies.read().list) {
				if (body.outside || !(body.amount > 0) || body.vapour < 0.95 * body.amount) continue;
				sum += body.amount * body.celsius; weight += body.amount; if (body.celsius < coolest) coolest = body.celsius; if (body.celsius > warmest) warmest = body.celsius;
			}
		}
		const bubbles = weight > 0 ? sum / weight : NaN, areas = (142 * (bubbles + 273.15)) / 373.15;
		check('the vapour of a bubble is as warm as the water that boils: a particle\'s worth takes 142 particles\' areas at the atmosphere\'s pressure', bubbles > 99 && bubbles < 110 && coolest > 95 && warmest <= 150 && areas > 141.5 && areas < 146,
			`bubbles of vapour at ${bubbles.toFixed(1)} C by amount (${coolest.toFixed(1)} to ${warmest.toFixed(1)}): ${areas.toFixed(1)} particles' areas for a particle's worth`);
		let heatLast = 0;
		{ const { kind, warmth } = open.state; for (let p = 0; p < open.state.n; p += 1) if (open.kinds[kind[p]].name === 'water') heatLast += warmth[p]; }
		const openTold = open.bodies.read(), openWarm = open.heat.read(), vapours = openTold.steam;
		const accounted = heatLast - heatFirst + (vapours.inBodies + vapours.outside + vapours.waiting + vapours.wisps) * (5 + LATENT) + vapours.turnedBack * 5 + openWarm.lost;
		check('a gas takes none of the box\'s heat: what a point gives is in the liquid, in the vapour, or has left by the wall above', Math.abs(accounted / given - 1) < 0.003 && openWarm.boiled > 20 && open.stats.unconverged === 0,
			`given ${given.toFixed(0)}, found ${accounted.toFixed(0)} (kelvin of one particle) in 6 s at 150 K/s; ${openWarm.boiled} particles boiled`);
	}
	{
		// Record 49: the air an outlet blows into the liquid leaves it as a bubble, a body of gas that holds `airBubble` particles' worth (0: as particles of air, as before).
		const ATM = 101325, PARTICLE = 6.25e-6, water = { liquids: ['water'], arrangement: 'layered', fill: 0.7 }, shut = { ...water, atmosphere: ATM, sealed: true };
		const floor = { x: 0.1, y: 0.015, radius: 0.008 }, top = { x: 0.05, y: 0.18, radius: 0.008 }, tank = (outlet) => [{ flow: 0.002, capacity: 0, content: new Array(64).fill('air'), outlets: [outlet] }];
		const sealedOf = (told) => told.list.filter((body) => !body.outside).sort((a, b) => b.cells - a.cells);
		const lawful = (ATM * 64 * PARTICLE) / 0.012;
		// One bubble: a tank's 64 particles of air, let out at the floor of a sealed box.
		const one = solver.createSimulation(shut);
		one.pipes.set(tank(floor));
		run(one, 1);
		const whole = one.bodies.read().gas.total;
		let kept = true, low = Infinity, high = -Infinity, cells = 0, joined = 0;
		for (let update = 2; update <= 120; update += 1) {
			one.update(down);
			const told = one.bodies.read(), [head, ...under] = sealedOf(told);
			if (Math.abs(told.gas.total - whole) > 1e-12) kept = false;
			for (const body of under) { if (body.cells < 4) continue; cells = Math.max(cells, body.cells); low = Math.min(low, body.pressure - head.pressure); high = Math.max(high, body.pressure - head.pressure); }
			if (joined === 0 && told.bubbles === 1 && under.length === 0) joined = update;
		}
		const risen = one.bodies.read(), over = sealedOf(risen)[0];
		check('air let out under the liquid of a sealed box rises as a bubble that the liquid presses, and joins the air above', risen.bubbles === 1 && cells >= 8 && low > -200 && high > 600 && high < 2000 && joined > 0 && kept && Math.abs(whole - (0.012 + 64 * PARTICLE)) < 1e-7 && Math.abs(over.pressure - lawful) < 0.05 * lawful && risen.gas.inLiquid <= 8 * PARTICLE && one.stats.unconverged === 0,
			`a bubble of up to ${cells} cells, ${low.toFixed(0)} to ${high.toFixed(0)} Pa over the air above it (the outlet lies 12.5 cm under the liquid: 1226 Pa); it has joined that air after ${(joined / 120).toFixed(2)} s, which ends ${over.pressure.toFixed(0)} Pa over the atmosphere (the gas law: ${lawful.toFixed(0)} Pa); ${(risen.gas.inLiquid / PARTICLE).toFixed(0)} particles of air are left in the liquid`);
		// An outlet that lies in a gas gives it the air: no bubble.
		const aired = solver.createSimulation(shut);
		aired.pipes.set(tank({ x: 0.1, y: 0.17, radius: 0.008 }));
		run(aired, 60);
		const straight = aired.bodies.read(), above = sealedOf(straight)[0];
		check('an outlet that lies in the air gives its air straight to that air: no bubble, no particles', straight.bubbles === 0 && Math.abs(straight.blown - 64 * PARTICLE) < 1e-12 && straight.gas.inLiquid === 0 && straight.gas.atOutlets === 0 && Math.abs(above.pressure - lawful) < 0.02 * lawful && aired.stats.unconverged === 0,
			`${(straight.blown / PARTICLE).toFixed(1)} particles' worth of air went into the air above, which ends ${above.pressure.toFixed(0)} Pa over the atmosphere (the gas law: ${lawful.toFixed(0)} Pa)`);
		// With `airBubble` 0 the air leaves as particles of air, as in record 44.
		const dotted = solver.createSimulation({ ...shut, airBubble: 0 });
		dotted.pipes.set([{ flow: 0.0005, capacity: 0, inlets: [top], outlets: [floor] }]);
		let dotsMost = 0, least = Infinity, most = -Infinity;
		for (let update = 1; update <= 240; update += 1) { dotted.update(down); const told = dotted.bodies.read(); dotsMost = Math.max(dotsMost, told.gas.inLiquid / PARTICLE); least = Math.min(least, told.gas.total); most = Math.max(most, told.gas.total); }
		const dots = dotted.bodies.read();
		check('with airBubble 0 an air pump lets its air out as particles of air, as before', dots.bubbles === 0 && dots.blown === 0 && dots.gas.atOutlets === 0 && dotsMost >= 10 && most - least < 1e-12 && dotted.stats.unconverged === 0, `up to ${dotsMost.toFixed(0)} particles of air in the liquid, no bubble started; ${(least * 1e4).toFixed(6)} to ${(most * 1e4).toFixed(6)} cm2 in the box and its pipe`);
		// Under a twentieth of the atmosphere the liquid's own weight counts: a bubble takes more room as it rises (an open box).
		const grows = (atmosphere) => {
			const simulation = solver.createSimulation({ ...water, atmosphere });
			simulation.pipes.set(tank(floor));
			let deep = 0, shallow = 0, deepAt = 0, shallowAt = 0;
			for (let update = 1; update <= 150; update += 1) {
				simulation.update(down);
				const bubble = sealedOf(simulation.bodies.read())[0];
				if (bubble === undefined || bubble.cells < 6 || !(bubble.amount > 0)) continue;
				const each = bubble.takes / bubble.amount;
				if (deep === 0) { deep = each; deepAt = bubble.pressure; }
				shallow = each; shallowAt = bubble.pressure;
			}
			return { ratio: deep > 0 ? shallow / deep : 0, law: (atmosphere + deepAt) / (atmosphere + shallowAt), unconverged: simulation.stats.unconverged };
		};
		const thin = grows(ATM / 20), thick = grows(ATM);
		check('under a twentieth of the atmosphere a bubble of air grows as it rises, by the gas law; under the whole atmosphere it hardly does', thin.ratio > 1.1 && thin.ratio < 1.4 && Math.abs(thin.ratio - thin.law) < 0.01 && thick.ratio > 0.999 && thick.ratio < 1.02 && thin.unconverged === 0 && thick.unconverged === 0,
			`the room a particle's worth of its air takes grows ${thin.ratio.toFixed(3)} times from the first sight of the bubble to the last (the pressures it was under: ${thin.law.toFixed(3)}); under the whole atmosphere ${thick.ratio.toFixed(4)} times`);
		// Air blown into warm water warms with it, and takes more room by its temperature.
		const warm = solver.createSimulation({ ...water, atmosphere: ATM, boiling: false });
		warm.heat.set([{ x: 0.1, y: 0.02, radius: 0.04, power: 400 }]);
		run(warm, 240);
		warm.heat.set([]);
		warm.pipes.set(tank(floor));
		let warmest = 0, off = 0, sights = 0;
		for (let update = 1; update <= 120; update += 1) {
			warm.update(down);
			for (const body of sealedOf(warm.bodies.read())) {
				if (body.cells < 4 || !(body.amount > 0)) continue;
				sights += 1; warmest = Math.max(warmest, body.celsius);
				off = Math.max(off, Math.abs((body.takes * (ATM + body.pressure)) / (body.amount * ATM) - (273.15 + body.celsius) / 293.15));
			}
		}
		check('air blown into warm water warms in it, and takes more room by its temperature', sights > 5 && warmest > 35 && warmest < warm.heat.read().warmest + 0.01 && off < 0.005 && warm.stats.unconverged === 0, `the bubble reaches ${warmest.toFixed(1)} C in water of ${warm.heat.read().mean.toFixed(1)} C (up to ${warm.heat.read().warmest.toFixed(1)}); its room over its amount is its absolute temperature over the box's, to ${off.toExponential(1)}`);
	}
	{
		// Record 50: the box has a temperature (`walls`, the speed in m/s at which heat crosses its walls; 0: none does, as before).
		const ATM = 101325, water = { liquids: ['water'], arrangement: 'layered', fill: 0.7 }, wide = { x: 0.1, y: 0.02, radius: 0.04, power: 400 };
		const heatOf = (simulation) => { let sum = 0; const { n, warmth } = simulation.state; for (let p = 0; p < n; p += 1) sum += warmth[p]; return sum; };
		const warmed = (options, updates = 240, point = wide) => { const simulation = solver.createSimulation({ ...water, boiling: false, ...options }); simulation.heat.set([point]); run(simulation, updates); simulation.heat.set([]); return simulation; };
		const largest = (told) => told.list.filter((body) => !body.outside).sort((a, b) => b.cells - a.cells)[0];
		// Without an atmosphere: a box that passes no heat keeps it, and one that does loses it to its walls and to the air over the liquid.
		const kept = warmed({}), keptBefore = heatOf(kept);
		run(kept, 1200);
		const keptAfter = heatOf(kept), keptTold = kept.heat.read();
		check('a box whose walls pass no heat keeps the heat it was given', Math.abs(keptAfter - keptBefore) < 1e-9 * keptBefore && keptTold.walled === 0 && keptTold.lost === 0 && keptTold.on && keptTold.rested === 0, `${keptBefore.toFixed(1)} K over all particles, ${keptAfter.toFixed(1)} after 10 s`);
		const cooling = warmed({ walls: 0.004 }), before = heatOf(cooling), lostBefore = cooling.heat.read().lost;
		run(cooling, 1200);
		const after = heatOf(cooling), told = cooling.heat.read();
		check('with walls that pass heat the liquid goes back towards the box\'s temperature, and what leaves is counted', after < 0.7 * before && after > 0.3 * before && Math.abs(before - after - (told.lost - lostBefore)) < 1e-9 * before && told.walled === told.lost && told.coolest >= 20 - 1e-9 && cooling.stats.unconverged === 0,
			`${before.toFixed(0)} K over all particles falls to ${after.toFixed(0)} in 10 s at 4 mm/s (mean ${told.mean.toFixed(1)} C, ${told.coolest.toFixed(1)} to ${told.warmest.toFixed(1)}); the walls and the air took ${(told.lost - lostBefore).toFixed(0)}`);
		// The round box: its wall is the arc.
		const arc = warmed({ walls: 0.004, shape: 'circle' }), arcBefore = heatOf(arc), arcLost = arc.heat.read().lost;
		run(arc, 600);
		const arcAfter = heatOf(arc);
		check('in the round box the arc passes the heat', arcAfter < 0.85 * arcBefore && Math.abs(arcBefore - arcAfter - (arc.heat.read().lost - arcLost)) < 1e-9 * arcBefore && arc.stats.unconverged === 0, `${arcBefore.toFixed(0)} K over all particles falls to ${arcAfter.toFixed(0)} in 5 s`);
		// What a pipe holds is at the box too.
		const tanked = (walls) => {
			const simulation = warmed({ walls }), tank = { flow: 0.004, capacity: 0.002, inlets: [{ x: 0.1, y: 0.03, radius: 0.01 }] };
			simulation.pipes.set([tank]);
			run(simulation, 60);
			simulation.pipes.set([{ ...tank, flow: 0 }]);
			const first = simulation.pipes.warmth(0), held = simulation.pipes.read().pipes[0].held, inBox = heatOf(simulation), lost = simulation.heat.read().lost;
			run(simulation, 300);
			const last = simulation.pipes.warmth(0);
			return { first, last, held, off: inBox - heatOf(simulation) + held * (first - last) - (simulation.heat.read().lost - lost), scale: inBox };
		};
		const thermos = tanked(0), pipe = tanked(0.004), lawful = 20 + (pipe.first - 20) * Math.exp((-0.004 * 2.5) / 0.005);
		check('what a pipe holds goes towards the box\'s temperature as the liquid along a wall does, and keeps its heat where the walls pass none', thermos.held > 200 && thermos.first > 40 && thermos.last === thermos.first && pipe.held > 200 && pipe.first > 40 && Math.abs(pipe.last - lawful) < 1e-3 && Math.abs(pipe.off) < 1e-6 * pipe.scale,
			`${pipe.held} particles taken in at ${pipe.first.toFixed(1)} C are at ${pipe.last.toFixed(2)} C after 2.5 s at 4 mm/s (by the rate: ${lawful.toFixed(2)}); ${thermos.first.toFixed(1)} C stays ${thermos.last.toFixed(1)} C in a box that passes no heat`);
		// A bag in the liquid: the liquid around it cools, the bag's own keeps its heat (no heat passes a membrane, as before).
		const bagged = solver.createSimulation({ liquids: ['water'], fill: 0.7, walls: 0.004, boiling: false });
		bagged.bag.set({ x: 0.1, y: 0.06, radius: 0.03, tension: 10, stiffness: 40, friction: 0.5, liquid: 'oil', immersed: true });
		run(bagged, 120);
		bagged.heat.set([{ x: 0.1, y: 0.06, radius: 0.08, power: 200 }]);
		run(bagged, 120);
		bagged.heat.set([]);
		const sides = () => { const { n, around, warmth } = bagged.state; let own = 0, outer = 0; for (let p = 0; p < n; p += 1) { if (p < n - around) own += warmth[p]; else outer += warmth[p]; } return { own, outer }; };
		const bagFirst = sides(), bagLost = bagged.heat.read().lost;
		run(bagged, 600);
		const bagLast = sides();
		check('with a bag in the liquid the liquid around it goes towards the box\'s temperature, and the bag\'s own keeps its heat', bagFirst.own > 5000 && Math.abs(bagLast.own - bagFirst.own) < 1e-9 * bagFirst.own && bagLast.outer < 0.85 * bagFirst.outer && Math.abs(bagFirst.outer - bagLast.outer - (bagged.heat.read().lost - bagLost)) < 1e-6 * bagFirst.outer && bagged.heat.read().rested === 0 && bagged.stats.unconverged === 0,
			`around the bag ${bagFirst.outer.toFixed(0)} K over all particles falls to ${bagLast.outer.toFixed(0)} in 5 s; in the bag ${bagFirst.own.toFixed(0)} stays ${bagLast.own.toFixed(0)} (to ${Math.abs(bagLast.own - bagFirst.own).toExponential(1)})`);
		// A sealed box: its gas goes towards the wall as well as towards the liquid, and the box pushes less as it cools.
		const alone = warmed({ atmosphere: ATM, sealed: true }, 480), hotAlone = alone.heat.read(), gasAlone = largest(alone.bodies.read()).celsius;
		const walled = warmed({ atmosphere: ATM, sealed: true, walls: 0.004 }, 480), hot = walled.heat.read(), gasWalled = largest(walled.bodies.read()).celsius;
		run(walled, 3600);
		const cool = walled.heat.read(), gasCool = largest(walled.bodies.read()).celsius;
		check('the gas of a sealed box goes towards its walls as well as towards the liquid', gasWalled > 20.5 && gasWalled < gasAlone - 3 && gasAlone < hotAlone.warmest, `after 4 s of warming the air over the liquid is ${gasWalled.toFixed(1)} C (${gasAlone.toFixed(1)} C in a box that passes no heat); the liquid's mean is ${hot.mean.toFixed(1)} C`);
		check('a sealed box pushes less as it cools', hot.gauge > 2000 && cool.gauge < 0.75 * hot.gauge && cool.gauge > -200 && cool.mean < hot.mean - 15 && gasCool < gasWalled && Math.abs(walled.bodies.read().gas.total - 0.012) < 1e-9 && walled.stats.unconverged === 0,
			`${(hot.gauge / 1000).toFixed(2)} kPa over the atmosphere at ${hot.mean.toFixed(1)} C falls to ${(cool.gauge / 1000).toFixed(2)} kPa at ${cool.mean.toFixed(1)} C in 30 s (its air: ${gasWalled.toFixed(1)} C to ${gasCool.toFixed(1)} C)`);
		// Left alone, it comes to rest at the box's temperature: nothing is warm any more, and the heat is not computed.
		const slight = { ...wide, power: 120 };
		const never = warmed({ atmosphere: ATM, sealed: true }, 2, slight);
		run(never, 2400);
		const neverTold = never.heat.read();
		const resting = warmed({ atmosphere: ATM, sealed: true, walls: 0.004 }, 2, slight), given = heatOf(resting) + resting.heat.read().lost;
		let restedAt = 0;
		for (let update = 1; update <= 4800 && restedAt === 0; update += 1) { resting.update(down); if (!resting.heat.read().on) restedAt = update; }
		const rest = resting.heat.read();
		let warmthLeft = 0;
		for (let p = 0; p < resting.state.n; p += 1) warmthLeft = Math.max(warmthLeft, Math.abs(resting.state.warmth[p]));
		const airLeft = Math.abs(largest(resting.bodies.read()).celsius - 20);
		resting.heat.set([wide]);
		check('a box that has come back to its own temperature rests: nothing is warm, and the heat is not computed until a point is set again', restedAt > 0 && rest.rested === 1 && warmthLeft === 0 && airLeft === 0 && rest.gauge === 0 && rest.mean === 20 && Math.abs(rest.lost - given) < 1e-6 * given && resting.heat.read().on && neverTold.on && neverTold.rested === 0 && neverTold.warmest > 20.5,
			`warmed by 2 K at the most, it rests after ${(restedAt / 120).toFixed(1)} s at 4 mm/s; all ${given.toFixed(0)} K over all particles have left; a box that passes no heat is at up to ${neverTold.warmest.toFixed(2)} C after 20 s, and its heat still runs`);
		// Open to the air outside, which is at the box's temperature: vapour that rises into it turns back.
		const steams = (walls) => {
			const simulation = solver.createSimulation({ ...water, atmosphere: ATM, walls });
			simulation.heat.set([wide]);
			run(simulation, 300);
			const read = simulation.bodies.read(), heat = simulation.heat.read(), vapour = read.steam.ofKind.find((entry) => entry.name === 'water')?.particles ?? 0;
			let liquid = 0;
			for (let p = 0; p < simulation.state.n; p += 1) if (simulation.kinds[simulation.state.kind[p]].name === 'water') liquid += 1;
			return { fogged: read.steam.fogged, boiled: heat.boiled, gap: Math.abs(liquid + vapour - 4480), lost: heat.lost, walled: heat.walled, unconverged: simulation.stats.unconverged };
		};
		const foggy = steams(0.0005), clear = steams(0);
		check('over an open box whose walls pass heat, vapour turns back in the air outside, which is at the box\'s temperature', foggy.fogged > 5 && foggy.boiled > 100 && foggy.gap < 1e-6 && foggy.walled > 0 && foggy.lost > foggy.walled && clear.fogged === 0 && clear.walled === 0 && clear.boiled > 100 && clear.gap < 1e-6 && foggy.unconverged === 0,
			`${foggy.fogged.toFixed(1)} particles' worth of vapour turned back in the air, of ${foggy.boiled} that boiled in 2.5 s; none of ${clear.boiled} in a box that passes no heat; the water is kept to ${foggy.gap.toExponential(1)} particles`);
	}
	{
		// Record 51: for the page's picture, how much of the gas in each cell is vapour (`bodies.mist`).
		const misted = solver.createSimulation({ liquids: ['water'], arrangement: 'layered', fill: 0.7, atmosphere: 101325, sealed: true, ambient: 95 }), into = new Uint8Array(1600).fill(7);
		const none = misted.bodies.mist(into), untouched = into.every((value) => value === 7);
		misted.heat.set([{ x: 0.1, y: 0.01, radius: 0.015, power: 150 }]);
		run(misted, 600);
		const some = misted.bodies.mist(into), label = misted.bodies.cells(), told = misted.bodies.read();
		let inLiquid = 0, off = 0, seen = 0;
		for (let c = 0; c < 1600; c += 1) {
			if (label[c] === 0) { if (into[c] !== 0) inLiquid += 1; continue; }
			const body = told.list.find((entry) => entry.id === label[c]);
			if (!body) continue;
			seen += 1; off = Math.max(off, Math.abs(into[c] - Math.round(255 * Math.min(1, body.vapour / body.amount))));
		}
		check('for a picture the solver tells, cell by cell, how much of the gas there is vapour', none === false && untouched && some === true && inLiquid === 0 && seen > 300 && off <= 1 && Math.max(...into) > 100 && Math.min(...into) === 0,
			`nothing before the water boils; after 5 s ${seen} cells of gas, the most ${Math.max(...into)} of 255, each within ${off} of its body's share`);
	}
}

// 11. What is dissolved in the liquids (record 59): the amounts stay, whatever carries them.
{
const run = (simulation, updates, pull = down) => { for (let update = 0; update < updates; update += 1) simulation.update(pull); };
{
	const still = solver.createSimulation({ liquids: ['water'], fill: 0.7, partSpread: 0, partEven: 0 });
	const empty = still.solutes.read(), off = still.solutes.on;
	still.solutes.set('magenta', 1, { x: 0.05, y: 0.05, radius: 0.03 });
	const first = Array.from(still.solutes.values('magenta')), at = still.solutes.read().magenta.total;
	run(still, 240, shake(2, 0.8));
	check('a box carries nothing until something is put in; with nothing passed between particles each keeps what it was given', !off && Object.keys(empty).length === 0 && at > 300 && still.solutes.read().magenta.total === at && first.every((value, p) => value === still.solutes.values('magenta')[p]), `${at.toFixed(0)} particles' worth of dye`);
}
{
	const sides = (simulation) => { const v = simulation.solutes.values('cyan'), { x, n } = simulation.state; let l = 0, nl = 0, r = 0, nr = 0; for (let p = 0; p < n; p += 1) { if (x[p] < 0.1) { l += v[p]; nl += 1; } else { r += v[p]; nr += 1; } } return [l / nl, r / nr]; };
	const dyed = solver.createSimulation({ liquids: ['water'], fill: 0.7 });
	dyed.solutes.set('cyan', 1, { x1: 0.1 });
	const start = dyed.solutes.read().cyan.total;
	run(dyed, 480);
	const [restLeft, restRight] = sides(dyed), rest = dyed.solutes.read().cyan;
	run(dyed, 480, shake(2, 0.8));
	const [left, right] = sides(dyed), after = dyed.solutes.read().cyan;
	check('dye put in one half stays in it at rest and mixes when the box is shaken, and none is made or lost', restLeft > 0.95 && restRight < 0.05 && Math.abs(left - 0.5) < 0.15 && Math.abs(right - 0.5) < 0.15 && Math.abs(rest.total - start) < 1e-8 && Math.abs(after.total - start) < 1e-8 && after.least >= 0 && after.most <= 1,
		`left and right ${restLeft.toFixed(2)} and ${restRight.toFixed(2)} after 4 s at rest, ${left.toFixed(2)} and ${right.toFixed(2)} after shaking`);
	const two = solver.createSimulation({ liquids: ['oil', 'water'], fill: 0.7 });
	two.solutes.set('yellow', 1);
	run(two, 360, shake(2, 0.8));
	let oily = 0, most = 0;
	const v = two.solutes.values('yellow');
	for (let p = 0; p < two.state.n; p += 1) if (two.kinds[two.state.kind[p]].name === 'oil') { oily += 1; most = Math.max(most, v[p]); }
	check('oil takes up no dye', oily > 1000 && most === 0 && two.solutes.read().yellow.most === 1);
	const bagged = solver.createSimulation({ liquids: ['water'], fill: 0.7 });
	bagged.bag.set({ x: 0.1, y: 0.08, radius: 0.035, immersed: true });
	bagged.solutes.set('cyan', 1, { x: 0.1, y: 0.08, radius: 0.02 });
	const inside = bagged.solutes.read().cyan.total;
	run(bagged, 360, shake(2, 0.8));
	const held = bagged.solutes.values('cyan'), around = bagged.state.around;
	let through = 0;
	for (let p = bagged.state.n - around; p < bagged.state.n; p += 1) through += held[p];
	check('nothing dissolved passes a bag\'s membrane', inside > 100 && around > 3000 && through === 0 && Math.abs(bagged.solutes.read().cyan.total - inside) < 1e-8);
}
{
	const tank = solver.createSimulation({ liquids: ['water'], fill: 0.5 });
	tank.pipes.set([
		{ flow: 0.001, capacity: 0.001, inlets: [{ x: 0.05, y: 0.02, radius: 0.01 }], outlets: [{ x: 0.15, y: 0.16, radius: 0.008 }] },
		{ flow: 0.0004, capacity: 0, content: new Array(480).fill('water'), paint: { magenta: 1 }, inlets: [], outlets: [{ x: 0.1, y: 0.19, radius: 0.008 }] }
	]);
	tank.solutes.set('cyan', 1, { x1: 0.1 });
	const before = tank.solutes.read();
	run(tank, 600);
	const after = tank.solutes.read();
	check('pipes carry what is dissolved: a painted tank pours it out, a pump takes it round, and the amounts stay', before.magenta.piped === 480 && before.magenta.liquid === 0 && after.magenta.liquid > 200 && after.cyan.piped > 50 && Math.abs(after.magenta.total - 480) < 1e-8 && Math.abs(after.cyan.total - before.cyan.total) < 1e-8,
		`${after.magenta.liquid.toFixed(0)} of the tank's 480 poured in 5 s, ${after.cyan.piped.toFixed(0)} of the other dye in the pump`);
}
for (const gas of [0, 101325]) {
	const boiled = solver.createSimulation({ liquids: ['water'], fill: 0.6, ambient: 95, atmosphere: gas });
	boiled.heat.set([{ x: 0.1, y: 0.01, radius: 0.015, power: 150 }]);
	boiled.solutes.set('cyan', 1, { kinds: ['water'] });
	const start = boiled.solutes.read().cyan.total;
	run(boiled, 960);
	const during = boiled.solutes.read().cyan, made = boiled.heat.read().boiled;
	boiled.heat.set([]);
	run(boiled, 600);
	const after = boiled.solutes.read().cyan;
	check(`what is dissolved stays in the liquid that does not boil away, ${gas ? 'with' : 'without'} a gas`, made > 50 && during.most > 1.05 && Math.abs(during.total - start) < 1e-8 && Math.abs(after.total - start) < 1e-8 && after.left < 1e-9,
		`${made} particles boiled; the most in a particle ${during.most.toFixed(2)}, ${after.left.toFixed(2)} left in cells 5 s after`);
}
{
	const sweet = solver.createSimulation({ liquids: ['water'], fill: 0.7 });
	const heights = () => { const v = sweet.solutes.values('sugar'), { y, n } = sweet.state; let s = 0, ns = 0, w = 0, nw = 0; for (let p = 0; p < n; p += 1) { if (v[p] > 0.5) { s += y[p]; ns += 1; } else { w += y[p]; nw += 1; } } return [s / ns, w / nw]; };
	sweet.solutes.set('sugar', 1, { y0: 0.07 });
	const [top, under] = heights();
	run(sweet, 960);
	const [sunk, risen] = heights();
	check('sugar water is heavier: put on top of water it goes under it', top > 0.09 && under < 0.05 && sunk < 0.05 && risen > 0.09 && sweet.stats.unconverged === 0 && Math.max(...sweet.state.density) > 1350 && Math.max(...sweet.state.viscosity) > 10,
		`the sweet half from ${(1000 * top).toFixed(0)} to ${(1000 * sunk).toFixed(0)} mm, the plain from ${(1000 * under).toFixed(0)} to ${(1000 * risen).toFixed(0)} mm in 8 s`);
	const make = () => solver.createSimulation({ liquids: ['oil', 'water'], fill: 0.7 });
	const plain = make();
	run(plain, 90, shake(2, 0.8));
	const expected = Array.from(plain.state.x), thick = Array.from(plain.state.viscosity);
	const cleared = make();
	cleared.solutes.set('sugar', 1); cleared.solutes.set('cyan', 1, { x1: 0.1 });
	const heavy = Math.max(...cleared.state.density);
	cleared.solutes.clear();
	run(cleared, 90, shake(2, 0.8));
	check('taking everything dissolved out leaves a box as one that never had any, to the bit', heavy <= 1000 && !cleared.solutes.on && cleared.state.x.length === expected.length && expected.every((value, p) => value === cleared.state.x[p]) && thick.every((value, p) => value === cleared.state.viscosity[p]));
	const stirred = make();
	stirred.solutes.set('sugar', 1);
	run(stirred, 2);
	const sugared = Math.max(...stirred.state.viscosity);
	stirred.solutes.clear();
	check('and what sugar had made heavier and thicker is as it was', sugared > 10 && Math.max(...stirred.state.viscosity) < 1 && Math.max(...stirred.state.density) <= 1000.001);
	const mixed = solver.createSimulation({ liquids: ['water'], fill: 0.7 });
	mixed.solutes.set('acid', 1, { x1: 0.1 }); mixed.solutes.set('base', 1, { x0: 0.1 });
	const start = mixed.solutes.read();
	run(mixed, 720, shake(2, 0.8));
	const end = mixed.solutes.read(), used = start.acid.total - end.acid.total, warmed = (13.6 * used) / mixed.state.n, mean = mixed.heat.read().mean - 20;
	check('acid and base cancel where they meet, and the liquid warms by what was cancelled', used > 0.9 * start.acid.total && Math.abs((start.acid.total - end.acid.total) - (start.base.total - end.base.total)) < 1e-8 && Math.abs(mean / warmed - 1) < 0.02,
		`${used.toFixed(0)} of ${start.acid.total.toFixed(0)} cancelled, the box ${mean.toFixed(2)} K warmer of ${warmed.toFixed(2)} expected`);
}
}

// 12. Faucets, drains and outlets that shoot up (record 62).
{
	const run = (simulation, updates) => { let most = 0; for (let update = 0; update < updates; update += 1) most = Math.max(most, simulation.update(down)); return most; };
	const held = (simulation) => simulation.pipes.read().pipes.reduce((sum, told) => sum + told.held, 0);
	/** What has been in the box and the pipes, less what the faucets have made: the same all along. */
	const balance = (simulation) => { const told = simulation.pipes.read(); return simulation.state.n + held(simulation) + told.lost + told.drained - told.made; };
	const tap = (extra = {}) => ({ flow: 0.003, source: 'water', outlets: [{ x: 0.05, y: 0.18, radius: 0.008 }], ...extra });
	const sink = { flow: 0.002, sink: true, inlets: [{ x: 0.17, y: 0.015, radius: 0.01 }] };
	{
		const box = solver.createSimulation({ fill: 0.4 }), n = box.state.n;
		box.pipes.set([tap(), sink]);
		let kept = true, most = 0;
		for (let second = 0; second < 4; second += 1) { most = Math.max(most, run(box, 120)); kept &&= balance(box) === n; }
		const told = box.pipes.read(), poured = (told.made - held(box)) * AREA / 4, taken = told.drained * AREA / 4;
		check('a faucet pours and a drain takes at their rates, and every particle is accounted for', kept && Math.abs(poured / 0.003 - 1) < 0.03 && Math.abs(taken / 0.002 - 1) < 0.03 && told.pipes[1].held === 0 && most <= 3 && box.stats.unconverged === 0,
			`poured ${(poured * 1e4).toFixed(1)} of 30 cm2/s, taken ${(taken * 1e4).toFixed(1)} of 20, ${most} steps at most`);
	}
	for (const [name, options, area] of [['box', {}, 0.04], ['circle', { shape: 'circle' }, Math.PI * 0.01]]) {
		const simulation = solver.createSimulation({ ...options, fill: 0.6 }), n = simulation.state.n;
		simulation.pipes.set([tap({ flow: 0.006, outlets: [{ x: 0.1, y: 0.17, radius: 0.01 }] })]);
		const most = run(simulation, 960), full = Math.floor((0.9 * area) / AREA);
		check(`a faucet stops when the ${name} is nine tenths full`, simulation.state.n === full && held(simulation) === 0 && balance(simulation) === n && most <= 3 && simulation.stats.unconverged === 0, `${simulation.state.n} of ${full}`);
	}
	{
		const painted = solver.createSimulation({ liquids: ['water'], fill: 0.3 });
		painted.pipes.set([tap({ paint: { magenta: 1 } })]);
		run(painted, 240);
		const dyed = () => painted.solutes.values('magenta').subarray(0, painted.state.n).filter((value) => value > 0.5).length;
		const before = dyed();
		painted.solutes.clear();
		const cleared = dyed();
		run(painted, 120);
		check('a painted faucet pours its colour, and goes on pouring it after the box is cleared', before > 500 && cleared === 0 && dyed() > 300 && painted.solutes.on, `${before} dyed, then ${dyed()}`);
	}
	{
		const refused = (list) => { try { solver.createSimulation({}).pipes.set(list); return false; } catch { return true; } };
		check('a faucet of a gas, a faucet with inlets and a drain with outlets are refused',
			refused([tap({ source: 'air' })]) && refused([tap({ inlets: [{ x: 0.1, y: 0.1, radius: 0.01 }] })]) && refused([{ flow: 0.001, sink: true, outlets: [{ x: 0.1, y: 0.1, radius: 0.01 }] }]));
	}
	{
		// The page keeps its pipes in fixed places, the ones that are not in use empty.
		const nothing = { flow: 0, capacity: 0, inlets: [], outlets: [] };
		const twin = await load('./mac-apic.mjs', 'twin');
		const one = solver.createSimulation({ arrangement: 'columns' }), other = twin.createSimulation({ arrangement: 'columns' });
		one.pipes.set(pipe()); other.pipes.set([...pipe(), nothing, nothing, nothing, nothing]);
		check('empty pipes beside a pump change nothing, to the bit', firstDifference(one, other, shake(0.5, 2), 180) < 0);
	}
	{
		// A fountain: what an outlet shoots up rises above it, what a plain outlet lets out does not.
		const top = (up) => {
			const simulation = solver.createSimulation({ fill: 0.25 });
			simulation.pipes.set(pipe({ inlets: [{ x: 0.1, y: 0.012, radius: 0.012 }], outlets: [{ x: 0.1, y: 0.07, radius: 0.008, open: 0.15, spread: 0.15, up }] }));
			let highest = 0, most = 0;
			for (let update = 0; update < 480; update += 1) { most = Math.max(most, simulation.update(down)); if (update > 120) for (let p = 0; p < simulation.state.n; p += 1) highest = Math.max(highest, simulation.state.y[p]); }
			return { highest: highest * 1000, most, sound: simulation.stats.unconverged === 0 };
		};
		const fountain = top(true), plain = top(false);
		check('an outlet that shoots up throws the liquid well above itself', fountain.highest > 100 && plain.highest < 80 && fountain.most <= 3 && fountain.sound, `highest ${fountain.highest.toFixed(0)} mm, a plain outlet ${plain.highest.toFixed(0)} mm, the mouth at 70`);
	}
}

// 13. A mouth of the liquid around that a bag lies over (record 63): an inlet holds the bag, an outlet pushes it off.
{
	const bagged = (mouths, { liquid, y, friction = 0.5, inlet, outlet, flow = 0.003 }) => {
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.7 });
		simulation.options.mouths = mouths;
		simulation.bag.set({ x: 0.1, y, radius: 0.03, tension: 10, stiffness: 40, friction, liquid, immersed: true });
		simulation.pipes.set([{ flow, capacity: 0, inlets: [{ ...inlet, radius: 0.008 }], outlets: [{ ...outlet, radius: 0.008 }] }]);
		return simulation;
	};
	const follow = (simulation, updates) => {
		const count = simulation.state.n;
		let off = 0, held = 0, holds = 0;
		for (let update = 0; update < updates; update += 1) {
			simulation.update(down);
			const bag = simulation.bag.read(), ports = simulation.pipes.read().ports;
			off = Math.max(off, Math.abs(bag.area / bag.liquid - 1));
			if (ports.some((port) => port.holds > 0)) held += 1;
			holds = Math.max(holds, ...ports.map((port) => port.holds));
		}
		const bag = simulation.bag.read(), mean = (list) => list.reduce((sum, value) => sum + value, 0) / list.length;
		return { x: 1000 * mean(bag.x), y: 1000 * mean(bag.y), share: held / updates, holds, off, kept: simulation.state.n + simulation.pipes.read().pipes.reduce((sum, pipe) => sum + pipe.held, 0) === count, unconverged: simulation.stats.unconverged, resting: simulation.pipes.read().ports.map((port) => port.resting) };
	};
	const sound = (...seen) => seen.every((one) => one.off < 0.01 && one.kept && one.unconverged === 0);
	const rising = { liquid: 'oil', y: 0.033, friction: 0, inlet: { x: 0.1, y: 0.006 }, outlet: { x: 0.18, y: 0.12 } };
	const loose = follow(bagged(false, rising), 360), caught = follow(bagged(true, rising), 360);
	check('an inlet under a bag that would rise holds it down', sound(loose, caught) && loose.y > 90 && caught.y < 55 && caught.share > 0.9 && caught.holds === 1 && loose.holds === 0 && sound(loose, caught), `an oil bag over an inlet on the floor, after 3 s: its middle ${caught.y.toFixed(0)} mm up, ${loose.y.toFixed(0)} mm with the mouths resting`);
	const inside = { liquid: 'oil', y: 0.06, inlet: { x: 0.1, y: 0.05 }, outlet: { x: 0.18, y: 0.12 } };
	const astir = follow(bagged(false, inside), 360), pinned = follow(bagged(true, inside), 360);
	const from = (seen) => Math.hypot(seen.x - 100, seen.y - 50);
	check('an inlet wholly under a bag holds the bag by its middle', from(pinned) < 3 && from(astir) > 8 && pinned.resting[0] && pinned.holds === 1 && sound(astir, pinned), `an oil bag over an inlet: its middle ${from(pinned).toFixed(1)} mm from the mouth after 3 s, ${from(astir).toFixed(1)} mm with the mouths resting`);
	const sunk = { liquid: 'syrup', y: 0.033, inlet: { x: 0.18, y: 0.12 }, outlet: { x: 0.092, y: 0.006 } };
	const stays = follow(bagged(false, sunk), 360), shoved = follow(bagged(true, sunk), 360);
	check('an outlet under a bag pushes it off, and then works', Math.abs(stays.x - 100) < 5 && stays.resting[1] && shoved.x > 130 && !shoved.resting[1] && shoved.holds === 2 && sound(stays, shoved), `a syrup bag over an outlet on the floor, after 3 s: its middle at x = ${shoved.x.toFixed(0)} mm, ${stays.x.toFixed(0)} mm with the mouths resting`);
	const stopped = follow(bagged(true, { ...rising, flow: 0 }), 240);
	check('with the pump stopped a mouth does nothing to the bag over it', stopped.holds === 0 && stopped.y > 60 && sound(stopped), `the oil bag's middle ${stopped.y.toFixed(0)} mm up after 2 s`);
}

// 14. The step cap: `stats.clipped` counts the updates whose last step the cap made longer than the liquid's
// speed allows (record 64). The page's automatic way of waiting goes by it.
{
	const scene = { liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.7 };
	const under = (stepsAtMost, pull, updates) => { const simulation = solver.createSimulation({ ...scene, stepsAtMost }); for (let update = 0; update < updates; update += 1) simulation.update(pull); return { ...simulation.stats }; };
	const free = under(0, shake(2, 0.8), 240), roomy = under(16, shake(2, 0.8), 240), tight = under(2, shake(2, 0.8), 240), still = under(2, down, 120);
	check('a cap that never cuts leaves no update counted: none, a roomy one, and a liquid at rest under a tight one', free.clipped === 0 && roomy.clipped === 0 && still.clipped === 0 && still.steps === 120, `${free.clipped}, ${roomy.clipped}, ${still.clipped}`);
	check('a cap under a hard shake counts the updates it cut short', tight.clipped > 0 && tight.clipped <= 240 && tight.steps < free.steps && free.steps > 2 * 240, `${tight.clipped} of 240 updates, ${tight.steps} steps against ${free.steps} without a cap`);
}
// 15. The small things of the heat (record 66). Each is off as before: the checks above hold the box to that.
{
	const run = (simulation, pull, updates) => { for (let update = 0; update < updates; update += 1) simulation.update(pull); return simulation; };
	const totalWarmth = (simulation) => { const { n, warmth } = simulation.state; let total = 0; for (let p = 0; p < n; p += 1) total += warmth[p]; return total; };
	const inBag = (simulation) => { const { n, around, warmth } = simulation.state; let total = 0; for (let p = 0; p < n - around; p += 1) total += warmth[p]; return total / (n - around); };
	// Heat through a bag's membrane.
	const membrane = (membraneHeat) => {
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.7, membraneHeat, boiling: false });
		simulation.bag.set({ x: 0.1, y: 0.06, radius: 0.03, tension: 10, stiffness: 40, friction: 0.5, liquid: 'water', immersed: true });
		run(simulation, down, 60); simulation.heat.set([{ x: 0.1, y: 0.06, radius: 0.015, power: 200 }]); run(simulation, down, 60); simulation.heat.set([]);
		const total = totalWarmth(simulation), held = inBag(simulation);
		run(simulation, shake(0.5, 2), 360);
		return { total, after: totalWarmth(simulation), held, then: inBag(simulation) };
	};
	const kept = membrane(0), passed = membrane(0.001);
	check('a membrane passes no heat unless told: what the bag held stays in it, shaken', Math.abs(kept.then / kept.held - 1) < 1e-3, `${kept.held.toFixed(2)} -> ${kept.then.toFixed(2)} K`);
	check('through a membrane that passes heat the bag cools and the liquid around warms, and the whole heat stays', passed.then < 0.9 * passed.held && Math.abs(passed.after / passed.total - 1) < 1e-3, `the bag ${passed.held.toFixed(2)} -> ${passed.then.toFixed(2)} K, all ${passed.total.toFixed(0)} -> ${passed.after.toFixed(0)}`);
	const airBag = (walls) => {
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0, membraneHeat: 0.001, walls, boiling: false });
		simulation.bag.set({ x: 0.1, y: 0.031, radius: 0.03, tension: 10, stiffness: 40 });
		simulation.heat.set([{ x: 0.1, y: 0.031, radius: 0.02, power: 200 }]); run(simulation, down, 240); simulation.heat.set([]);
		const hot = simulation.heat.read().mean;
		return { hot, then: run(simulation, down, 480).heat.read().mean };
	};
	const open = airBag(0.002), insulated = airBag(0);
	check('a bag in the air gives its heat to the room through its membrane, and none where the box passes none', open.then < open.hot - 5 && Math.abs(insulated.then - insulated.hot) < 0.5, `${open.hot.toFixed(1)} -> ${open.then.toFixed(1)} C, insulated ${insulated.hot.toFixed(1)} -> ${insulated.then.toFixed(1)} C`);
	// The room's temperature, changed while the box runs.
	const room = (walls) => {
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.5, walls, boiling: false });
		simulation.heat.set([{ x: 0.1, y: 0.02, radius: 0.015, power: 200 }]); run(simulation, down, 120); simulation.heat.set([]);
		const was = run(simulation, down, 1).heat.read().mean;
		simulation.options.ambient = 35;
		const just = run(simulation, down, 1).heat.read().mean;
		return { was, just, then: run(simulation, down, 1200).heat.read().mean };
	};
	const shut = room(0), warming = room(0.002), never = solver.createSimulation({ liquids: ['water'], fill: 0.5 });
	never.options.ambient = 5; run(never, down, 2);
	check('when the room changes, a liquid keeps its temperature and only a box with a temperature goes towards it', Math.abs(shut.just - shut.was) < 0.2 && Math.abs(shut.then - shut.was) < 1.5 && Math.abs(warming.just - warming.was) < 0.5 && warming.then > warming.was + 2 && !never.heat.on && never.heat.read().mean === 5,
		`insulated ${shut.was.toFixed(1)} -> ${shut.then.toFixed(1)} C, with walls ${warming.was.toFixed(1)} -> ${warming.then.toFixed(1)} C (room 35)`);
	// Vapour that leaves the box.
	const leaves = (options) => {
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.5, steamEscapes: true, ...options });
		const water = () => { const { n, kind } = simulation.state; let count = 0; for (let p = 0; p < n; p += 1) { const name = simulation.kinds[kind[p]].name; if (name === 'water' || name === 'steam') count += 1; } return count; };
		const had = water();
		simulation.heat.set([{ x: 0.1, y: 0.02, radius: 0.02, power: 300 }]); run(simulation, down, 1200); simulation.heat.set([]); run(simulation, down, 600);
		return { had, left: water() + (options.atmosphere ? simulation.bodies.read().steam.particles : 0), gone: simulation.heat.read().vented };
	};
	const bare = leaves({}), breathing = leaves({ atmosphere: 101325 }), lidded = leaves({ atmosphere: 101325, sealed: true });
	check('vapour that leaves an open box takes its liquid with it, and no more: without an atmosphere and with one', bare.gone > 100 && bare.left + bare.gone === bare.had && breathing.gone > 100 && Math.abs(breathing.left + breathing.gone - breathing.had) < 0.5,
		`${bare.had} = ${bare.left} left + ${bare.gone} gone; ${breathing.had} = ${breathing.left.toFixed(1)} + ${breathing.gone.toFixed(1)}`);
	check('and none leaves a box with its lid shut', lidded.gone === 0 && Math.abs(lidded.left - lidded.had) < 0.5, `${lidded.had} -> ${lidded.left.toFixed(1)}`);
	// A thinner air.
	const thin = (lowBoil) => { const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.5, atmosphere: 101325 / 20, lowBoil }); simulation.heat.set([{ x: 0.1, y: 0.02, radius: 0.02, power: 100 }]); const told = run(simulation, down, 480).heat.read(); return { at: 100 + told.lift, boiled: told.boiled }; };
	const stays = thin(false), follows = thin(true);
	check('under a twentieth of the atmosphere water boils at 100 C, or at about 31 C where the boiling point follows the pressure', stays.at === 100 && follows.at > 28 && follows.at < 34 && follows.boiled > stays.boiled, `${stays.at} C (${stays.boiled} boiled), ${follows.at.toFixed(1)} C (${follows.boiled} boiled)`);
	// A sealed box that water is poured into.
	const poured = (gasHeat) => {
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.3, atmosphere: 101325, sealed: true, gasHeat });
		run(simulation, down, 120); simulation.pipes.set([{ flow: 0.002, capacity: 0, source: 'water', inlets: [], outlets: [{ x: 0.1, y: 0.188, radius: 0.008 }] }]); run(simulation, down, 480);
		const gas = simulation.bodies.read().list.filter((body) => !body.outside).sort((a, b) => b.area - a.area)[0];
		return { celsius: gas.celsius, pressure: gas.pressure, liquid: simulation.heat.on ? simulation.heat.read().mean : 20 };
	};
	const cool = poured(false), squeezed = poured(true);
	check('water poured into a sealed box warms its gas where asked, and it presses harder; the liquid hardly changes', Math.abs(cool.celsius - 20) < 0.5 && squeezed.celsius > 32 && squeezed.pressure > 1.15 * cool.pressure && Math.abs(squeezed.liquid - 20) < 0.5,
		`${cool.celsius.toFixed(1)} C +${(cool.pressure / 1000).toFixed(1)} kPa, asked ${squeezed.celsius.toFixed(1)} C +${(squeezed.pressure / 1000).toFixed(1)} kPa, liquid ${squeezed.liquid.toFixed(2)} C`);
}
// 16. Strands of seaweed (record 67): chains from roots anywhere, lighter than water, that the liquid drags and that drag it back.
{
	const run = (simulation, updates, pull = down) => { for (let update = 0; update < updates; update += 1) simulation.update(pull); return simulation; };
	const water = (fill, options = {}) => solver.createSimulation({ liquids: ['water'], fill, ...options });
	const copy = (simulation) => { const { n, x, y, vx, vy } = simulation.state; return [x, y, vx, vy].map((values) => Float64Array.from(values.subarray(0, n))); };
	const same = (a, b) => a.every((values, k) => values.length === b[k].length && values.every((value, p) => value === b[k][p]));
	const fastest = (simulation) => { const { n, vx, vy } = simulation.state; let most = 0; for (let p = 0; p < n; p += 1) most = Math.max(most, Math.hypot(vx[p], vy[p])); return most; };
	// How far off the right length the furthest segment is.
	const stretch = (strands) => Math.max(...strands.map((strand) => { let most = 0; for (let i = 1; i < strand.x.length; i += 1) most = Math.max(most, Math.abs(Math.hypot(strand.x[i] - strand.x[i - 1], strand.y[i] - strand.y[i - 1]) - strand.spacing)); return most; }));
	const roots = [0.06, 0.14].map((x) => ({ x, y: 0.004, length: 0.08 }));
	const still = run(water(0.7), 120);
	still.weeds.set(roots);
	run(still, 240);
	const stood = still.weeds.read(), calm = fastest(still);
	check('strands in still water stand upright on their roots at their length, and leave the water at rest', stood.length === 2 && stood.every((strand, k) => strand.x[0] === roots[k].x && strand.y[0] === 0.004 && strand.y.at(-1) > 0.08 && Math.abs(strand.x.at(-1) - roots[k].x) < 0.005) && stretch(stood) < 0.0002 && calm < 0.003,
		`tips ${stood.map((strand) => (strand.y.at(-1) * 1000).toFixed(1)).join(' / ')} mm up, ${(stretch(stood) * 1000).toFixed(3)} mm off length, water at most ${(calm * 1000).toFixed(1)} mm/s`);
	const tips = [];
	let worst = 0;
	for (let update = 0; update < 480; update += 1) { still.update(shake(0.5, 1)); if (update % 10 === 9) { const strands = still.weeds.read(); tips.push(strands[0].x.at(-1)); worst = Math.max(worst, stretch(strands)); } }
	check('shaken, a strand sways with the water, keeps its root and its length', Math.max(...tips) - Math.min(...tips) > 0.02 && worst < 0.001 && still.weeds.read()[0].x[0] === 0.06, `tip ${(Math.min(...tips) * 1000).toFixed(0)} to ${(Math.max(...tips) * 1000).toFixed(0)} mm, ${(worst * 1000).toFixed(2)} mm off length at most`);
	// A root moved by hand takes the strand through still water, and the strand takes some water with it.
	const stirred = run(water(0.7), 60);
	stirred.weeds.set([{ x: 0.05, y: 0.004, length: 0.08 }]);
	run(stirred, 240);
	const before = fastest(stirred);
	let during = 0;
	for (let update = 1; update <= 60; update += 1) { stirred.weeds.set([{ x: 0.05 + (0.1 * update) / 60, y: 0.004, length: 0.08 }]); stirred.update(down); during = Math.max(during, fastest(stirred)); }
	check('a root moved across still water stirs it, and comes to where it was put', before < 0.003 && during > 0.01 && Math.abs(stirred.weeds.read()[0].x[0] - 0.15) < 1e-12, `water ${(before * 1000).toFixed(1)} -> ${(during * 1000).toFixed(0)} mm/s`);
	const air = water(0);
	// (From the middle of the floor: nearer a wall than its length, a falling strand comes to rest arched against it.)
	air.weeds.set([{ x: 0.1, y: 0.004, length: 0.08 }]);
	run(air, 360);
	const fallen = air.weeds.read()[0];
	check('with no liquid a strand lies down on the floor', Math.max(...fallen.y) < 0.008 && Math.abs(fallen.x.at(-1) - 0.1) > 0.06 && stretch([fallen]) < 0.001, `highest ${(Math.max(...fallen.y) * 1000).toFixed(1)} mm, tip ${(fallen.x.at(-1) * 1000).toFixed(0)} mm across`);
	const shallow = water(0.25);
	shallow.weeds.set([{ x: 0.1, y: 0.004, length: 0.12 }]);
	run(shallow, 480);
	const lies = shallow.weeds.read()[0];
	check('a strand longer than the water is deep lies along the surface', lies.y.at(-1) > 0.035 && lies.y.at(-1) < 0.065 && Math.abs(lies.x.at(-1) - 0.1) > 0.05, `water 50 mm deep, tip at ${(lies.x.at(-1) * 1000).toFixed(0)}, ${(lies.y.at(-1) * 1000).toFixed(0)} mm`);
	const circle = water(0.7, { shape: 'circle' });
	circle.weeds.set([{ x: 0.1, y: 0.006, length: 0.08 }, { x: 0.006, y: 0.1, length: 0.08 }]);
	let out = 0;
	for (let update = 0; update < 240; update += 1) { circle.update(shake(2, 0.8)); for (const strand of circle.weeds.read()) for (let i = 0; i < strand.x.length; i += 1) out = Math.max(out, Math.hypot(strand.x[i] - 0.1, strand.y[i] - 0.1)); }
	check('in a round box no strand leaves the circle, shaken hard', out <= 0.098 + 1e-9, `furthest ${(out * 1000).toFixed(2)} mm from the centre of a circle of 100`);
	// Unused, or resting: the same bits.
	const moved = (set) => { const simulation = water(0.5); set(simulation); return copy(run(simulation, 120, shake(0.5, 2))); };
	check('strands asked for and taken away again leave the box as it was, bit for bit', same(moved(() => {}), moved((simulation) => { simulation.weeds.set(roots); simulation.weeds.set([]); })));
	check('and strands in it do move its water', !same(moved(() => {}), moved((simulation) => simulation.weeds.set(roots))));
	const bagged = (immersed, weeds) => { const simulation = water(immersed ? 0.7 : 0); simulation.bag.set({ x: 0.1, y: 0.06, radius: 0.03, tension: 10, stiffness: 40, ...(immersed ? { liquid: 'oil', immersed: true } : {}) }); if (weeds) simulation.weeds.set(roots); return copy(run(simulation, 120, shake(0.5, 2))); };
	check('with a bag, in the air or in the liquid, strands rest and change nothing', same(bagged(false, false), bagged(false, true)) && same(bagged(true, false), bagged(true, true)));
}
// 17. Solid blocks (record 69): rigid polygons that float, sink, turn, and touch one another and the walls.
{
	const box = (x, y, width, height, density, extra = {}) => ({ shape: 'box', width, height, x, y, density, ...extra });
	const tilted = (degrees) => () => [G * Math.sin((degrees * Math.PI) / 180), -G * Math.cos((degrees * Math.PI) / 180)];
	const fastestBlock = (simulation) => Math.max(...simulation.solids.read().blocks.map((b) => Math.hypot(b.vx, b.vy) + Math.abs(b.spin) * b.radius));
	const within = (b) => b.corners.every(([x, y]) => x > -1e-9 && x < 0.2 + 1e-9 && y > -1e-9 && y < 0.2 + 1e-9);
	/** How deep the deepest particle lies in a block (m). */
	const deepestIn = (simulation) => {
		let deepest = 0;
		for (const b of simulation.solids.read().blocks) {
			const n = b.corners.length;
			for (let p = 0; p < simulation.state.n; p += 1) {
				const px = simulation.state.x[p], py = simulation.state.y[p];
				if ((px - b.x) ** 2 + (py - b.y) ** 2 > b.radius ** 2) continue;
				let outside = -Infinity;
				for (let k = 0; k < n; k += 1) { const [ax, ay] = b.corners[k], [bx, by] = b.corners[(k + 1) % n], length = Math.hypot(bx - ax, by - ay); outside = Math.max(outside, ((px - ax) * (by - ay) - (py - ay) * (bx - ax)) / length); }
				if (-outside > deepest) deepest = -outside;
			}
		}
		return deepest;
	};
	// On the grid a block is what its shape covers: what a unit of each of its speeds sweeps out of a cell is what a small move
	// takes from the cell's room (the block's area in the cell, by clipping). The box's own walls are not swept.
	{
		const N = 40, H = 0.005;
		const clip = (polygon, a, b, c) => {
			const out = [];
			for (let k = 0; k < polygon.length; k += 1) {
				const p = polygon[k], q = polygon[(k + 1) % polygon.length], dp = a * p[0] + b * p[1] - c, dq = a * q[0] + b * q[1] - c;
				if (dp <= 0) out.push(p);
				if ((dp < 0 && dq > 0) || (dp > 0 && dq < 0)) { const t = dp / (dp - dq); out.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]); }
			}
			return out;
		};
		const area = (polygon) => { let sum = 0; for (let k = 0; k < polygon.length; k += 1) { const p = polygon[k], q = polygon[(k + 1) % polygon.length]; sum += p[0] * q[1] - q[0] * p[1]; } return 0.5 * sum; };
		const inCell = (polygon, i, j) => { const part = clip(clip(clip(clip(polygon, -1, 0, -i * H), 1, 0, (i + 1) * H), 0, -1, -j * H), 0, 1, (j + 1) * H); return part.length > 2 ? area(part) : 0; };
		const moved = (corners, cx, cy, vx, vy, spin, e) => corners.map(([px, py]) => { const rx = px - cx, ry = py - cy, c = Math.cos(spin * e), s = Math.sin(spin * e); return [cx + vx * e + rx * c - ry * s, cy + vy * e + rx * s + ry * c]; });
		let worst = 0, cellsSeen = 0, worstArea = 0;
		for (const spec of [box(0.1013, 0.0987, 0.03, 0.02, 600, { direction: [Math.cos(0.4), Math.sin(0.4)] }), { shape: 'disc', radius: 0.017, sides: 8, x: 0.0531, y: 0.1466 }, { corners: [[-0.02, -0.01], [0.022, -0.012], [0.01, 0.018]], x: 0.15, y: 0.06, direction: [Math.cos(2.2), Math.sin(2.2)] }, box(0.0156, 0.0156, 0.03, 0.03, 600)]) {
			const simulation = solver.createSimulation({ fill: 0.02 });
			simulation.solids.set([spec]);
			simulation.update(() => [0, 0]);
			const s = simulation.inner.solids, b = simulation.solids.read().blocks[0], sweep = new Map(), e = 1e-6;
			for (let k = s.sweptFrom[0]; k < s.sweptFrom[1]; k += 1) sweep.set(s.sweptCell[k], [s.sweptX[k], s.sweptY[k], s.sweptT[k]]);
			worstArea = Math.max(worstArea, Math.abs(area(b.corners) - b.area) / b.area, Math.abs(b.mass - b.density * b.area) / b.mass);
			for (const [vx, vy, spin] of [[1, 0, 0], [0, 1, 0], [0, 0, 30]]) {
				const after = moved(b.corners, b.x, b.y, vx, vy, spin, e), before = moved(b.corners, b.x, b.y, vx, vy, spin, -e);
				for (let j = 1; j < N - 1; j += 1) for (let i = 1; i < N - 1; i += 1) {
					const rate = -(inCell(after, i, j) - inCell(before, i, j)) / (2 * e) / (H * H), said = sweep.get(j * N + i) ?? [0, 0, 0];
					worst = Math.max(worst, Math.abs(rate - (said[0] * vx + said[1] * vy + said[2] * spin)) / (Math.hypot(vx, vy) / H + (Math.abs(spin) * b.radius) / H));
					cellsSeen += 1;
				}
			}
		}
		check('a block on the grid sweeps what its shape covers', worst < 0.035 && worstArea < 1e-9 && cellsSeen > 15000, `${cellsSeen} cells: within ${worst.toFixed(4)} of a whole face`);
	}
	// Taken out again, nothing of them is left on the grids; and a box they were in and out of before it ran computes what a box without them does.
	{
		const simulation = solver.createSimulation({});
		simulation.solids.set([box(0.06, 0.17, 0.03, 0.03, 500), { shape: 'disc', radius: 0.014, sides: 8, x: 0.14, y: 0.17, density: 1800 }]);
		for (let update = 0; update < 90; update += 1) simulation.update(shake(0.5, 2));
		const one = simulation.solids.read();
		simulation.solids.remove(0);
		const left = simulation.solids.read();
		simulation.solids.set([]);
		const { wall, solids } = simulation.inner;
		const same = (a, b) => a.every((value, index) => value === b[index]), none = (a) => a.every((value) => value === 0);
		const clean = same(wall.uOpen, wall.uOwn) && same(wall.vOpen, wall.vOwn) && same(wall.inside, wall.insideOwn) && same(wall.room, wall.roomOwn) && wall.uPerOpen.every((value, k) => value === (wall.uOwn[k] > 0 ? 1 / wall.uOwn[k] : 0)) && none(solids.covered) && solids.reach.every((value) => value === 1) && none(solids.closed) && none(solids.lifted);
		for (let update = 0; update < 60; update += 1) simulation.update(shake(0.5, 2));
		check('blocks taken out leave the grids as the outer wall alone has them', clean && one.blocks.length === 2 && left.blocks.length === 1 && left.blocks[0].density === 1800 && simulation.solids.read() === null && simulation.state.n === 4480 && speeds(simulation).farthest < 142);
		let differs = -1;
		// (One box per module: the two are run one after the other and their particles compared at the end.)
		const final = (make) => { const s = make(); for (let update = 0; update < 120; update += 1) s.update(shake(0.5, 2)); return [Float64Array.from(s.state.x.subarray(0, s.state.n)), Float64Array.from(s.state.vy.subarray(0, s.state.n))]; };
		const a = final(() => solver.createSimulation({})), b = final(() => { const s = solver.createSimulation({}); s.solids.set([box(0.1, 0.18, 0.03, 0.03, 500)]); s.solids.set(null); return s; });
		for (let p = 0; p < a[0].length && differs < 0; p += 1) if (a[0][p] !== b[0][p] || a[1][p] !== b[1][p]) differs = p;
		check('a box that blocks were in and out of before it ran computes what a box without them does, bit for bit', differs < 0 && a[0].length === 4480);
	}
	// What blocks do not go together with, and what a block may not be, is said.
	{
		const refused = (make) => { try { make(); return false; } catch { return true; } };
		const fresh = (options = {}) => solver.createSimulation(options);
		const wooden = box(0.1, 0.17, 0.03, 0.03, 500);
		const withWheel = refused(() => { const s = fresh(); s.wheel.set({ x: 0.1, y: 0.1 }); s.solids.set([wooden]); }), wheelAfter = refused(() => { const s = fresh(); s.solids.set([wooden]); s.wheel.set({ x: 0.1, y: 0.1 }); });
		const withBag = refused(() => { const s = fresh({ fill: 0 }); s.bag.set({ x: 0.1, y: 0.1, radius: 0.05 }); s.solids.set([wooden]); }), bagAfter = refused(() => { const s = fresh(); s.solids.set([wooden]); s.bag.set({ x: 0.1, y: 0.1, radius: 0.05 }); });
		const round = refused(() => fresh({ shape: 'circle' }).solids.set([wooden])), gassy = refused(() => fresh({ atmosphere: 101325 }).solids.set([wooden]));
		const thin = refused(() => fresh().solids.set([box(0.1, 0.17, 0.04, 0.006, 500)])), dented = refused(() => fresh().solids.set([{ corners: [[0, 0], [0.03, 0], [0.01, 0.01], [0, 0.03]], x: 0.1, y: 0.15 }]));
		const many = refused(() => fresh().solids.set(Array.from({ length: 21 }, (_, k) => box(0.02 + 0.008 * k, 0.17, 0.012, 0.012, 500)))), wide = refused(() => fresh().solids.set([box(0.1, 0.1, 0.12, 0.03, 500)]));
		const s = fresh();
		s.solids.set([{ corners: [[0.03, 0], [0, 0.03], [0, 0]], x: 0.1, y: 0.15 }, box(0.001, 0.001, 0.02, 0.02, 500)]);
		const [turned, corner] = s.solids.read().blocks;
		check('blocks say what they do not go together with, and what a block may not be', withWheel && wheelAfter && withBag && bagAfter && round && gassy && thin && dented && many && wide,
			[withWheel, wheelAfter, withBag, bagAfter, round, gassy, thin, dented, many, wide].map(Number).join(''));
		check('corners given clockwise are turned, and a block put past a wall lies in the box', Math.abs(turned.area - 0.00045) < 1e-12 && Math.abs(turned.x - 0.11) < 1e-12 && Math.abs(turned.y - 0.16) < 1e-12 && within(corner) && Math.min(...corner.corners.map(([x]) => x)) > 0.0005);
	}
	// A wooden block floats, a heavy one sinks and lies on the floor, and the pressure reaches under it: it carries what the water it displaces weighs.
	{
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.5 });
		simulation.solids.set([box(0.06, 0.13, 0.03, 0.03, 500), box(0.14, 0.13, 0.03, 0.03, 2000)]);
		let lift = 0, liftHeavy = 0, level = 0;
		for (let update = 0; update < 720; update += 1) {
			simulation.update(down);
			if (update < 600) continue;
			const [wood, stone] = simulation.solids.read().blocks;
			lift += wood.force[1] / 120; liftHeavy += stone.force[1] / 120;
		}
		for (let p = 0; p < simulation.state.n; p += 1) level = Math.max(level, simulation.state.y[p]);
		const [wood, stone] = simulation.solids.read().blocks, weight = 0.0009 * 500 * G, displaced = 0.0009 * 998.2 * G;
		check('a wooden block floats and the water carries its weight', Math.abs(lift / weight - 1) < 0.1 && wood.y > level - 0.02 && wood.y < level + 0.01, `the pressure lifts it by ${(lift / weight).toFixed(3)} of its weight; its middle lies ${((level - wood.y) * 1000).toFixed(1)} mm under the highest particle`);
		check('a heavy block sinks and lies on the floor, and the pressure reaches under it', Math.abs(stone.y - 0.0156) < 5e-5 && Math.hypot(stone.vx, stone.vy) < 1e-3 && liftHeavy / displaced > 0.9 && liftHeavy / displaced < 1.1, `y ${(stone.y * 1000).toFixed(3)} mm; lifted by ${(liftHeavy / displaced).toFixed(3)} of the water it displaces`);
		check('no particle lies in a block, and none is lost', deepestIn(simulation) < 2e-4 && simulation.state.n === 3200, `deepest ${(deepestIn(simulation) * 1000).toFixed(3)} mm`);
	}
	// A wooden block set on the floor under water rises off it; so does one set on a shelf, wherever the shelf's top lies against the grid.
	{
		const risen = [];
		for (const top of [0, 0.05, 0.0512, 0.0547]) {
			const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.7 });
			simulation.solids.set(top === 0 ? [box(0.1, 0.0106, 0.04, 0.02, 500)] : [box(0.1, top - 0.0075, 0.08, 0.015, 1000, { fixed: true }), box(0.1, top + 0.0106, 0.04, 0.02, 500)]);
			for (let update = 0; update < 60; update += 1) simulation.update(down);
			const blocks = simulation.solids.read().blocks;
			risen.push((blocks[blocks.length - 1].y - top - 0.0106) * 1000);
			if (top !== 0 && (blocks[0].x !== 0.1 || blocks[0].y !== top - 0.0075 || blocks[0].vx !== 0)) risen.push(-1);
		}
		check('a wooden block rises off the floor, and off a shelf wherever its top lies against the grid', risen.length === 4 && risen.every((mm) => mm > 40), `after 0.5 s by ${risen.map((mm) => mm.toFixed(0)).join(', ')} mm`);
	}
	// Three blocks piled under water stay as they are.
	{
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.6 });
		simulation.solids.set([box(0.1, 0.0156, 0.04, 0.03, 2000), box(0.1, 0.0462, 0.036, 0.03, 1600), box(0.1, 0.0768, 0.03, 0.03, 1300)]);
		const first = simulation.solids.read().blocks;
		for (let update = 0; update < 1200; update += 1) simulation.update(down);
		const r = simulation.solids.read(), far = Math.max(...r.blocks.map((b, k) => Math.hypot(b.x - first[k].x, b.y - first[k].y))), envelope = simulation.diagnostics().envelope;
		check('three blocks piled under water stay as they are for ten seconds', far < 5e-4 && fastestBlock(simulation) < 1e-3 && r.deepest === 0 && simulation.stats.unconverged === 0 && Math.abs(envelope - (1 + 0.00318 / 0.024)) < 0.02 && simulation.stats.solves < 1.05 * simulation.stats.steps,
			`moved ${(far * 1000).toFixed(3)} mm, fastest ${(fastestBlock(simulation) * 1000).toFixed(3)} mm/s; liquid and blocks take ${envelope.toFixed(4)} of the liquid's area (${(1 + 0.00318 / 0.024).toFixed(4)}); ${r.rounds} solves more for the rows`);
	}
	// Friction: on a floor that leans less than the friction lets a block lie, it lies; on a steeper one it slides as the friction says.
	{
		const slide = (degrees) => {
			const simulation = solver.createSimulation({ liquids: ['water'], fill: 0 });
			simulation.solids.set([box(0.03, 0.0106, 0.03, 0.02, 1000)]);
			for (let update = 0; update < 60; update += 1) simulation.update(tilted(degrees));
			return simulation.solids.read().blocks[0].vx;
		};
		const lies = slide(15), slides = slide(20), expected = 0.5 * G * (Math.sin((20 * Math.PI) / 180) - 0.3 * Math.cos((20 * Math.PI) / 180));
		check('a block lies on a floor that leans by 15 degrees and slides on one that leans by 20, as its friction says', Math.abs(lies) < 1e-4 && Math.abs(slides / expected - 1) < 0.03, `${(lies * 1000).toFixed(3)} mm/s; ${(slides * 1000).toFixed(1)} mm/s after 0.5 s (${(expected * 1000).toFixed(1)})`);
	}
	// A disc rolls: on a slope it turns as fast as it goes.
	{
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0 });
		simulation.solids.set([{ shape: 'disc', radius: 0.015, sides: 12, x: 0.03, y: 0.0157, density: 1000 }]);
		for (let update = 0; update < 60; update += 1) simulation.update(tilted(10));
		const disc = simulation.solids.read().blocks[0];
		check('a disc rolls down a slope', disc.vx > 0.1 && Math.abs((-disc.spin * 0.015) / disc.vx - 1) < 0.1, `${(disc.vx * 1000).toFixed(0)} mm/s, turning at ${(-disc.spin * 15).toFixed(0)} mm/s at its rim`);
	}
	// A heavy block dropped on a floating board holds it down: the two sink together and lie on the floor, the block on the board.
	{
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.5 });
		simulation.solids.set([box(0.1, 0.102, 0.05, 0.02, 500), box(0.1, 0.16, 0.025, 0.025, 2500)]);
		for (let update = 0; update < 480; update += 1) simulation.update(down);
		const r = simulation.solids.read(), [board, stone] = r.blocks;
		check('a heavy block dropped on a floating board holds it down on the floor', Math.abs(board.y - 0.0106) < 2e-4 && Math.abs(stone.y - 0.0337) < 4e-4 && Math.abs(stone.x - board.x) < 0.015 && r.deepest < 2e-4 && fastestBlock(simulation) < 0.01,
			`the board at y ${(board.y * 1000).toFixed(2)} mm, the block on it at ${(stone.y * 1000).toFixed(2)} mm; deepest ${(r.deepest * 1000).toFixed(3)} mm`);
	}
	// In three liquids every block comes to lie at the liquid that carries it.
	{
		const simulation = solver.createSimulation({ liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.6 });
		simulation.solids.set([box(0.04, 0.15, 0.03, 0.03, 500), box(0.1, 0.15, 0.04, 0.02, 700), box(0.16, 0.15, 0.025, 0.025, 1200), box(0.07, 0.18, 0.03, 0.02, 2000), box(0.13, 0.18, 0.02, 0.03, 900), { shape: 'disc', radius: 0.014, sides: 8, x: 0.1, y: 0.185, density: 1600 }]);
		for (let update = 0; update < 960; update += 1) simulation.update(down);
		const r = simulation.solids.read(), y = r.blocks.map((b) => b.y * 1000);
		// The layers are 40 mm each: syrup to 40, water to 80, oil to 120 (and what the blocks displace on top of that).
		check('in three liquids every block comes to lie where its weight puts it', y[3] < 20 && y[5] < 20 && y[2] > 25 && y[2] < 70 && y[4] > 70 && y[4] < 105 && y[1] > y[4] && y[0] > y[1] && y[0] > 110 && r.deepest < 5e-4 && r.blocks.every(within),
			`at ${y.map((mm) => mm.toFixed(0)).join(', ')} mm for 500, 700, 1200, 2000, 900 and 1600 kg/m^3`);
	}
	// Two blocks that fly at one another corner first, in the air, do not come to lie in one another; nor do two that are put into one another stay there.
	{
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0 });
		const turn = [Math.SQRT1_2, Math.SQRT1_2];
		simulation.solids.set([box(0.06, 0.1, 0.03, 0.03, 800, { direction: turn, vx: 1.5 }), box(0.14, 0.1, 0.03, 0.03, 800, { direction: turn, vx: -1.5 })]);
		for (let update = 0; update < 30; update += 1) simulation.update(() => [0, 0]);
		const struck = simulation.solids.read(), [left, right] = struck.blocks;
		check('two blocks that fly at one another corner first do not come to lie in one another', struck.deepest < 3e-4 && right.x - left.x > 0.04 && left.vx < 0.2 && right.vx > -0.2, `deepest ${(struck.deepest * 1000).toFixed(3)} mm; they part at ${((right.vx - left.vx) * 1000).toFixed(0)} mm/s`);
		const other = solver.createSimulation({ liquids: ['water'], fill: 0.5 });
		other.solids.set([box(0.1, 0.03, 0.03, 0.03, 2000), box(0.11, 0.035, 0.03, 0.03, 2000)]);
		let fastest = 0;
		for (let update = 0; update < 240; update += 1) { other.update(down); fastest = Math.max(fastest, fastestBlock(other)); }
		const parted = other.solids.read();
		check('two blocks put into one another part, and no faster than they are let', parted.deepestNow === 0 && parted.deepest > 0.015 && fastest < 0.5 && parted.blocks.every(within), `from ${(parted.deepest * 1000).toFixed(1)} mm in one another, at ${fastest.toFixed(2)} m/s at the most`);
	}
	// Liquid shut in between blocks that touch has nowhere to go: its pressure is counted from one of its cells, and nothing is thrown.
	{
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.6 });
		simulation.solids.set([box(0.06, 0.0156, 0.04, 0.03, 2000), box(0.1, 0.0156, 0.04, 0.03, 2000), box(0.14, 0.0156, 0.04, 0.03, 2000)]);
		let fastest = 0, quickest = 0, worstPressure = 0;
		for (let update = 0; update < 60; update += 1) {
			simulation.update(down);
			fastest = Math.max(fastest, fastestBlock(simulation));
			for (let p = 0; p < simulation.state.n; p += 1) quickest = Math.max(quickest, Math.hypot(simulation.state.vx[p], simulation.state.vy[p]));
			for (const value of simulation.inner.cells.p) worstPressure = Math.max(worstPressure, Math.abs(value));
		}
		check('blocks set side by side in water, touching, throw nothing', fastest < 0.1 && quickest < 3 && worstPressure < 20000 && simulation.stats.unconverged === 0, `fastest block ${fastest.toFixed(3)} m/s, fastest particle ${quickest.toFixed(2)} m/s, highest pressure ${worstPressure.toFixed(0)} Pa`);
	}
	// A pull holds a block where it is pulled to, also a wooden one under water; let go, it rises again. A block held fast stays, and one that lands on it lies on it.
	{
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.6 });
		simulation.solids.set([box(0.1, 0.13, 0.03, 0.03, 500), box(0.15, 0.06, 0.06, 0.015, 1000, { fixed: true }), box(0.15, 0.1, 0.03, 0.03, 2000)]);
		for (let update = 0; update < 240; update += 1) { simulation.solids.pull(0, { x: 0.05, y: 0.04 }); simulation.update(down); }
		const heldAt = simulation.solids.read().blocks[0];
		simulation.solids.pull(0, null);
		for (let update = 0; update < 240; update += 1) simulation.update(down);
		const [wood, shelf, stone] = simulation.solids.read().blocks;
		check('a pull holds a wooden block under water, and let go it rises again', Math.hypot(heldAt.x - 0.05, heldAt.y - 0.04) < 0.008 && heldAt.pulled && !wood.pulled && wood.y > 0.1, `held ${(Math.hypot(heldAt.x - 0.05, heldAt.y - 0.04) * 1000).toFixed(1)} mm from where it was pulled to; back at y ${(wood.y * 1000).toFixed(0)} mm`);
		check('a block held fast stays, and one that lands on it lies on it', shelf.x === 0.15 && shelf.y === 0.06 && shelf.fixed && Math.abs(stone.y - 0.0831) < 3e-4 && Math.hypot(stone.vx, stone.vy) < 1e-3, `the block at y ${(stone.y * 1000).toFixed(2)} mm`);
	}
	// Shaken hard with six blocks: nothing breaks, the blocks stay in the box and out of one another, the particles out of the blocks.
	{
		const simulation = solver.createSimulation({ liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.6 });
		simulation.solids.set([box(0.04, 0.15, 0.03, 0.03, 500), box(0.1, 0.15, 0.04, 0.02, 700), box(0.16, 0.15, 0.025, 0.025, 1200), box(0.07, 0.18, 0.03, 0.02, 2000), box(0.13, 0.18, 0.02, 0.03, 900), { shape: 'disc', radius: 0.014, sides: 8, x: 0.1, y: 0.185, density: 1600 }]);
		let deepIn = 0, fastest = 0, out = false;
		for (let update = 0; update < 600; update += 1) {
			simulation.update(shake(1, 2));
			if (update % 10 === 9) deepIn = Math.max(deepIn, deepestIn(simulation));
			fastest = Math.max(fastest, fastestBlock(simulation));
			if (!simulation.solids.read().blocks.every(within)) out = true;
		}
		const r = simulation.solids.read();
		check('six blocks shaken hard for five seconds stay in the box, out of one another, and the liquid out of them', !out && r.deepest < 1.5e-3 && deepIn < 1e-3 && fastest < 5 && simulation.state.n === 3840 && simulation.stats.unconverged === 0 && r.spilt === 0,
			`deepest in one another ${(r.deepest * 1000).toFixed(2)} mm, deepest particle ${(deepIn * 1000).toFixed(2)} mm, fastest block ${fastest.toFixed(2)} m/s; ${(r.rounds / simulation.stats.steps).toFixed(2)} solves more a step for the rows`);
	}
	// The loops cut into the pieces helper threads take give the same bits with blocks in the box.
	{
		const blocks = [box(0.05, 0.15, 0.03, 0.03, 500), box(0.12, 0.16, 0.04, 0.02, 1500), { shape: 'disc', radius: 0.014, sides: 8, x: 0.16, y: 0.12, density: 900 }];
		const final = (pieces) => { const s = solver.createSimulation({ liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.6, pieces }); s.solids.set(blocks); for (let update = 0; update < 150; update += 1) s.update(shake(0.5, 2)); return [Float64Array.from(s.state.x.subarray(0, s.state.n)), Float64Array.from(s.state.vy.subarray(0, s.state.n)), JSON.stringify(s.solids.read().blocks)]; };
		const whole = final(false), cut = final(true);
		check('with blocks, the loops cut into pieces give the same bits', whole[2] === cut[2] && whole[0].every((value, p) => value === cut[0][p]) && whole[1].every((value, p) => value === cut[1][p]));
	}
}

// 18. Sand (record 70): a kind that comes to rest. It holds a slope, slides when the slope is too steep, lies still under water, and
// what it is not used in computes the same bits as before (that is what all the checks above say, with sand among the kinds the solver knows).
{
	const SAND = 1800;
	const tilted = (degrees) => () => [G * Math.sin((degrees * Math.PI) / 180), -G * Math.cos((degrees * Math.PI) / 180)];
	const grainsOf = (simulation) => { const s = simulation.state; let count = 0, fastest = 0, sum = 0; for (let p = 0; p < s.n; p += 1) if (s.density[p] === SAND) { const speed = Math.hypot(s.vx[p], s.vy[p]); count += 1; sum += speed; if (speed > fastest) fastest = speed; } return { count, fastest, mean: sum / Math.max(1, count) }; };
	/** The highest grain in each of twenty strips of 10 mm (m). */
	const outline = (simulation) => { const s = simulation.state, heights = new Array(20).fill(0); for (let p = 0; p < s.n; p += 1) if (s.density[p] === SAND) { const k = Math.min(19, Math.floor(s.x[p] / 0.01)); if (s.y[p] > heights[k]) heights[k] = s.y[p]; } return heights; };
	/** The slope of the outline between two strips, in degrees: the least squares line through the strips' tops. */
	const slopeOf = (heights, from, to) => { let sx = 0, sy = 0, sxx = 0, sxy = 0, m = 0; for (let k = from; k <= to; k += 1) { const x = (k + 0.5) * 0.01; sx += x; sy += heights[k]; sxx += x * x; sxy += x * heights[k]; m += 1; } return (Math.atan((m * sxy - sx * sy) / (m * sxx - sx * sx)) * 180) / Math.PI; };
	const places = (simulation) => [Float64Array.from(simulation.state.x.subarray(0, simulation.state.n)), Float64Array.from(simulation.state.y.subarray(0, simulation.state.n))];
	const movedFrom = (simulation, [x0, y0], more) => { const s = simulation.state; let far = 0, count = 0; for (let p = 0; p < x0.length; p += 1) { const d = Math.hypot(s.x[p] - x0[p], s.y[p] - y0[p]); if (d > far) far = d; if (d > more) count += 1; } return { far, count }; };
	// A column of dry sand, 100 mm square, let go: it slides out and comes to rest as a slope against the wall. (Water does not: see the dam break of 1.)
	{
		const simulation = solver.createSimulation({ scenario: 'column', liquids: ['sand'] });
		for (let update = 0; update < 360; update += 1) simulation.update(down);
		const heights = outline(simulation), grains = grainsOf(simulation), read = simulation.grains.read();
		check('a column of dry sand comes to rest as a slope', heights[0] > 0.07 && heights[0] < 0.1 && heights[19] < 0.04 && heights[19] > 0.005 && grains.mean < 1e-3 && read.resting > 0.9 * read.cells && simulation.state.n === 1600 && simulation.stats.unconverged === 0,
			`after 3 s ${(heights[0] * 1000).toFixed(0)} mm high at the wall, ${(heights[19] * 1000).toFixed(0)} mm at the far one, ${slopeOf(heights, 1, 17).toFixed(1)} degrees down; mean speed ${(grains.mean * 1000).toFixed(3)} mm/s; ${read.resting} of ${read.cells} cells at rest`);
	}
	// Poured from a tap it heaps up, and the heap stays: the grains do not creep (a liquid however viscous does: record 35-4).
	{
		const simulation = solver.createSimulation({ liquids: ['sand'], fill: 0.02 });
		simulation.pipes.set([{ flow: 0.0008, source: 'sand', outlets: [{ x: 0.1, y: 0.17, radius: 0.006 }] }]);
		for (let update = 0; update < 480; update += 1) simulation.update(down);
		simulation.pipes.set([]);
		// (How long the last grains of the skin take to find their place once the tap is closed is the heap's chance: 1 to 10 s for taps
		// a millimetre apart, before record 73 as after it. So: wait for a second in which no grain goes 1 mm, 12 s at most, and then
		// ask for 4 s of lying still. Until record 73 this asked it of the 3rd to the 6th second, which this tap happened to give.)
		let waited = 0, calm = false;
		while (waited < 12 && !calm) { const from = places(simulation); for (let update = 0; update < 120; update += 1) simulation.update(down); waited += 1; calm = movedFrom(simulation, from, 1e-3).far < 1e-3; }
		const heights = outline(simulation), was = places(simulation);
		let fastest = 0;
		for (let update = 0; update < 480; update += 1) { simulation.update(down); fastest = Math.max(fastest, grainsOf(simulation).fastest); }
		const moved = movedFrom(simulation, was, 1e-3), left = -slopeOf(heights, 2, 8), right = slopeOf(heights, 11, 17), read = simulation.grains.read();
		check('sand poured from a tap heaps up at its angle of repose, and the heap stays', heights[9] > 0.03 && left < -18 && left > -36 && right < -18 && right > -36 && calm && moved.far < 1e-3 && fastest < 2e-3 && read.rounds === 1,
			`${(Math.max(...heights) * 1000).toFixed(0)} mm high, ${(-left).toFixed(1)} and ${(-right).toFixed(1)} degrees; still ${waited} s after the tap closed; in 4 s more the furthest grain moved ${(moved.far * 1000).toFixed(2)} mm, the fastest at ${(fastest * 1000).toFixed(2)} mm/s`);
	}
	// A flat bed in a box that leans: it holds while the lean is small, slides when it is large, and what is left lies near the angle friction gives (atan 0.6 = 31 degrees).
	{
		const simulation = solver.createSimulation({ liquids: ['sand'], fill: 0.3 });
		for (let update = 0; update < 120; update += 1) simulation.update(down);
		const was = places(simulation);
		for (let update = 0; update < 240; update += 1) simulation.update(tilted(Math.min(15, update / 8)));
		const held = movedFrom(simulation, was, 2.5e-3);
		for (let update = 0; update < 600; update += 1) simulation.update(tilted(Math.min(45, 15 + update / 8)));
		const slid = movedFrom(simulation, was, 2.5e-3), level = 45 - slopeOf(outline(simulation), 4, 15), read = simulation.grains.read();
		check('a bed of sand holds in a box that leans by 15 degrees, slides in one that leans by 45, and lies at 26 to 38 degrees after', held.count < 20 && held.far < 6e-3 && slid.count > 300 && level > 26 && level < 38 && read.resting > 0.9 * read.cells,
			`at 15 degrees ${held.count} grains moved more than 2.5 mm (the furthest ${(held.far * 1000).toFixed(1)} mm); at 45, ${slid.count}; the surface then lies at ${level.toFixed(1)} degrees against level`);
	}
	// Under water: a bed lies still; a bank beside water, whose pores the water fills, slides down to a slope (it stood as a cliff while only the
	// liquid straight above a cell counted for its pores); and grains poured into water sink to the floor.
	{
		const bed = solver.createSimulation({ liquids: ['water', 'sand'], fill: 0.6 });
		for (let update = 0; update < 240; update += 1) bed.update(down);
		const grains = grainsOf(bed), read = bed.grains.read();
		let water = 0; for (let p = 0; p < bed.state.n; p += 1) if (bed.state.density[p] !== SAND) water = Math.max(water, Math.hypot(bed.state.vx[p], bed.state.vy[p]));
		check('a bed of sand under water lies still', grains.count === 1920 && grains.fastest < 1e-4 && water < 0.01 && read.resting === read.cells && read.yielding === 0, `fastest grain ${(grains.fastest * 1000).toFixed(3)} mm/s, fastest water ${(water * 1000).toFixed(1)} mm/s; ${read.resting} of ${read.cells} cells at rest`);
		const bank = solver.createSimulation({ liquids: ['sand', 'water'], arrangement: 'columns', fill: 0.5 });
		for (let update = 0; update < 480; update += 1) bank.update(down);
		const heights = outline(bank);
		check('a bank of sand beside water slides down to a slope', heights[0] < 0.09 && heights[0] > 0.05 && heights[14] > 0.015 && heights[14] < heights[0] - 0.015 && bank.stats.unconverged === 0, `after 4 s ${(heights[0] * 1000).toFixed(0)} mm at the wall, ${(heights[14] * 1000).toFixed(0)} mm at 145 mm`);
		const poured = solver.createSimulation({ liquids: ['water'], fill: 0.4 });
		poured.pipes.set([{ flow: 0.0008, source: 'sand', outlets: [{ x: 0.1, y: 0.17, radius: 0.006 }] }]);
		for (let update = 0; update < 360; update += 1) poured.update(down);
		let all = 0, low = 0; for (let p = 0; p < poured.state.n; p += 1) if (poured.state.density[p] === SAND) { all += 1; if (poured.state.y[p] < 0.03) low += 1; }
		check('sand poured into water sinks to the floor', all > 300 && low > 0.7 * all && poured.stats.unconverged === 0, `${low} of ${all} grains within 30 mm of the floor after 3 s`);
	}
	// Shaken hard with water over it, with blocks in the box: nothing fails, and nothing is lost.
	{
		const simulation = solver.createSimulation({ liquids: ['water', 'sand'], fill: 0.6 });
		simulation.solids.set([{ shape: 'box', width: 0.03, height: 0.03, x: 0.06, y: 0.16, density: 500 }, { shape: 'box', width: 0.03, height: 0.03, x: 0.14, y: 0.16, density: 2600 }]);
		let failed = '';
		try { for (let update = 0; update < 480; update += 1) simulation.update(shake(1, 2)); } catch (error) { failed = error.message; }
		const s = simulation.state;
		let out = 0; for (let p = 0; p < s.n; p += 1) if (!(s.x[p] >= 0 && s.x[p] <= 0.2 && s.y[p] >= 0 && s.y[p] <= 0.2)) out += 1;
		check('sand and water shaken hard, with blocks: nothing fails and nothing is lost', failed === '' && s.n === 3840 && out === 0 && simulation.stats.unconverged === 0 && grainsOf(simulation).count === 1920, failed || `${(simulation.stats.steps / 480).toFixed(2)} steps an update`);
	}
	// What sand does not go with yet says so.
	{
		const refused = (make) => { try { const simulation = make(); simulation.update(down); return ''; } catch (error) { return error.message; } };
		const round = refused(() => solver.createSimulation({ liquids: ['sand'], shape: 'circle' }));
		const gassy = refused(() => solver.createSimulation({ liquids: ['water', 'sand'], atmosphere: 101325 }));
		const bagged = refused(() => { const simulation = solver.createSimulation({ liquids: ['water', 'sand'], fill: 0 }); simulation.bag.set({ x: 0.1, y: 0.1, radius: 0.04 }); return simulation; });
		const late = refused(() => { const simulation = solver.createSimulation({ liquids: ['water'], shape: 'circle' }); simulation.pipes.set([{ flow: 0.0008, source: 'sand', outlets: [{ x: 0.1, y: 0.15, radius: 0.006 }] }]); return simulation; });
		check('sand is refused with the round wall, an atmosphere and a bag', [round, gassy, bagged, late].every((message) => message.includes('sand does not go with')), [round, gassy, bagged, late].map((message) => message || 'not refused').join(' | '));
	}
	// The loops cut into the pieces helper threads take give the same bits with sand in the box.
	{
		const final = (pieces) => { const s = solver.createSimulation({ liquids: ['oil', 'water', 'sand'], arrangement: 'columns', fill: 0.6, pieces }); for (let update = 0; update < 150; update += 1) s.update(shake(0.5, 2)); return [Float64Array.from(s.state.x.subarray(0, s.state.n)), Float64Array.from(s.state.y.subarray(0, s.state.n)), JSON.stringify(s.grains.read())]; };
		const whole = final(false), cut = final(true);
		check('with sand, the loops cut into pieces give the same bits', whole[2] === cut[2] && whole[0].every((value, p) => value === cut[0][p]) && whole[1].every((value, p) => value === cut[1][p]));
	}
}

// 19. Strands (record 71): soft lines. A strand is a row of thick links with a joint between every two. It hangs, holds what is poured
// into it, floats or sinks, and lies still in a heap; and a block is lifted by what it displaces wherever on the grid it lies.
{
	const quake = (g, hz) => (time) => [g * G * Math.sin(2 * Math.PI * hz * time), -G];
	const arc = (x0, x1, y, sag, links) => Array.from({ length: links + 1 }, (_, k) => { const t = k / links; return [x0 + (x1 - x0) * t, y - sag * (1 - (2 * t - 1) ** 2)]; });
	const straight = (x0, y0, x1, y1, links) => Array.from({ length: links + 1 }, (_, k) => [x0 + ((x1 - x0) * k) / links, y0 + ((y1 - y0) * k) / links]);
	const brick = (x, y, width, height, density, extra = {}) => ({ shape: 'box', width, height, x, y, density, ...extra });
	const fastest = (read) => Math.max(...read.blocks.map((b) => Math.hypot(b.vx, b.vy)));
	const spinning = (read) => Math.max(...read.blocks.map((b) => Math.abs(b.spin)));
	const apart = (read) => Math.max(0, ...read.joints.map((j) => j.off));
	const bends = (read) => read.blocks.slice(1).map((b, k) => { const a = read.blocks[k]; return (Math.abs(Math.atan2(b.sin * a.cos - b.cos * a.sin, b.cos * a.cos + b.sin * a.sin)) * 180) / Math.PI; });
	const refused = (make) => { try { make(); return false; } catch { return true; } };
	// What `strand` makes, and what is refused.
	{
		const s = solver.createSimulation({ liquids: ['water'], fill: 0.3 });
		const made = s.solids.strand({ points: arc(0.04, 0.16, 0.13, 0.03, 8), thickness: 0.0075, density: 1100 });
		const loose = s.solids.strand({ points: straight(0.05, 0.15, 0.15, 0.15, 5), pins: [true, false], first: 3 });
		s.solids.set(made.blocks, made.joints);
		const read = s.solids.read();
		check('a strand is links with a joint between every two, and a pin at each end that is held',
			made.blocks.length === 8 && made.joints.length === 9 && made.joints.filter((joint) => joint.a === null).length === 2 && made.joints.filter((joint) => joint.seal).length === 7
			&& loose.blocks.length === 5 && loose.joints.length === 5 && loose.joints[0].a === 3 && loose.joints[0].b === 4 && loose.joints.at(-1).a === null && loose.joints.at(-1).b === 3
			&& read.blocks.length === 8 && read.joints.length === 9 && read.joints.filter((joint) => joint.sealed).length === 7 && apart(read) < 1e-12,
			`${made.blocks.length} links, ${made.joints.length} joints; laid ${read.blocks.length} and ${read.joints.length}, apart ${apart(read).toExponential(1)} m`);
		check('what is no strand and no joint is refused',
			refused(() => s.solids.strand({ points: [[0.1, 0.1]] })) && refused(() => s.solids.strand({ points: [[0.1, 0.1], [0.101, 0.1]] }))
			&& refused(() => s.solids.set(made.blocks, [{ a: 0, b: 0, x: 0.1, y: 0.1 }])) && refused(() => s.solids.set(made.blocks, [{ a: 0, b: 8, x: 0.1, y: 0.1 }])) && refused(() => s.solids.set(made.blocks, [{ a: 0, b: 1 }]))
			&& refused(() => s.solids.set(made.blocks, Array.from({ length: 33 }, () => ({ a: 0, b: 1, x: 0.1, y: 0.1 })))));
	}
	// The lift on a thin block: that of the water it displaces, wherever on the grid it lies. (It is held by two pins, so that the pressure's force on it can be read.)
	{
		const link = (x, y, direction) => ({ corners: [[-0.012, -0.00375], [0.012, -0.00375], [0.012, 0.00375], [-0.012, 0.00375]], x, y, direction, density: 998.2 });
		const weight = 998.2 * G * 0.024 * 0.0075, lifts = [], grids = [];
		for (const buoyant of [true, false]) {
			for (const [direction, rise] of [[[1, 0], 0], [[1, 0], 0.002], [[1, 0], 0.0035], [[Math.cos(Math.PI / 18), Math.sin(Math.PI / 18)], 0.0015], [[1, 1], 0.001]]) {
				const s = solver.createSimulation({ liquids: ['water'], fill: 0.9, solidBuoyancy: buoyant });
				const cx = 0.1003, cy = 0.1 + rise, size = Math.hypot(direction[0], direction[1]), ex = (0.01 * direction[0]) / size, ey = (0.01 * direction[1]) / size;
				s.solids.set([link(cx, cy, direction)], [{ a: null, b: 0, x: cx - ex, y: cy - ey }, { a: null, b: 0, x: cx + ex, y: cy + ey }]);
				for (let k = 0; k < 40; k += 1) s.update(down);
				const block = s.solids.read().blocks[0];
				(buoyant ? lifts : grids).push([(block.force[1] + block.buoyed[1]) / weight, (block.force[0] + block.buoyed[0]) / weight, (block.force[2] + block.buoyed[2]) / (weight * 0.012)]);
			}
		}
		check('a thin block under water is lifted by the weight of the water it displaces, wherever on the grid it lies and however it leans',
			lifts.every(([up, across, turn]) => Math.abs(up - 1) < 0.01 && Math.abs(across) < 0.01 && Math.abs(turn) < 0.02), lifts.map(([up, across, turn]) => `${up.toFixed(3)} (${across.toFixed(3)}, ${turn.toFixed(3)})`).join(' '));
		check('(by the cells\' pressures alone it is two thirds or four thirds of that for a block that lies level, by where it lies)',
			Math.abs(grids[0][0] - 2 / 3) < 0.02 && Math.abs(grids[1][0] - 4 / 3) < 0.02 && Math.abs(grids[2][0] - 4 / 3) < 0.02, grids.map(([up]) => up.toFixed(3)).join(' '));
	}
	// A chain hung by both ends under water: it swings out to where it hangs, and comes to rest there.
	{
		const s = solver.createSimulation({ liquids: ['water'], fill: 0.9 });
		const made = s.solids.strand({ points: arc(0.04, 0.16, 0.13, 0.03, 8), thickness: 0.0075, density: 1100 });
		s.solids.set(made.blocks, made.joints);
		let early = 0, speed = 0, spin = 0;
		for (let k = 0; k < 1200; k += 1) { s.update(down); if (k < 120) early = Math.max(early, fastest(s.solids.read())); }
		for (let k = 0; k < 30; k += 1) { s.update(down); const read = s.solids.read(); speed = Math.max(speed, fastest(read)); spin = Math.max(spin, spinning(read)); }
		const read = s.solids.read(), low = Math.min(...read.blocks.map((block) => block.y));
		check('a chain hung by both ends under water swings out and comes to rest', early > 0.005 && speed < 0.003 && spin < 0.3 && apart(read) < 1e-5 && low > 0.095 && low < 0.105 && s.stats.unconverged === 0,
			`fastest in the first second ${(early * 1000).toFixed(1)} mm/s; after 10 s ${(speed * 1000).toFixed(2)} mm/s and ${spin.toFixed(3)} rad/s, joints ${(apart(read) * 1e6).toFixed(2)} um apart, lowest link at ${(low * 1000).toFixed(1)} mm`);
	}
	// A hammock: water poured into a strand that hangs by both ends stays in it.
	{
		const s = solver.createSimulation({ liquids: ['water'], fill: 0.05 });
		const points = [...straight(0.05, 0.15, 0.065, 0.1, 3), ...straight(0.065, 0.1, 0.1, 0.085, 2).slice(1), ...straight(0.1, 0.085, 0.135, 0.1, 2).slice(1), ...straight(0.135, 0.1, 0.15, 0.15, 3).slice(1)];
		const made = s.solids.strand({ points, thickness: 0.0075, density: 1100 });
		s.solids.set(made.blocks, made.joints);
		s.pipes.set([{ flow: 0.0005, source: 'water', outlets: [{ x: 0.1, y: 0.17, radius: 0.006 }] }]);
		const before = s.state.n, held = () => { let count = 0; for (let p = 0; p < s.state.n; p += 1) if (s.state.y[p] > 0.06) count += 1; return count; };
		for (let k = 0; k < 300; k += 1) s.update(down);
		s.pipes.set([]);
		for (let k = 0; k < 120; k += 1) s.update(down);
		const poured = s.state.n - before, first = held();
		for (let k = 0; k < 1200; k += 1) s.update(down);
		const read = s.solids.read(), last = held(), low = Math.min(...read.blocks.map((block) => block.y));
		check('a strand hung by both ends holds the water poured into it: none passes between its links', made.blocks.length === 10 && poured > 150 && first === poured && last === poured && apart(read) < 1e-5 && low > 0.075 && low < 0.092 && s.stats.unconverged === 0,
			`${poured} particles poured, ${first} held then and ${last} after 10 s; lowest link at ${(low * 1000).toFixed(1)} mm`);
	}
	// A strand that is not held: a light one floats, a heavy one sinks; shaken hard they stay in one piece, and in the box.
	{
		const told = [];
		let whole = true, kept = 0;
		for (const density of [500, 2000]) {
			const s = solver.createSimulation({ liquids: ['water', 'oil'], fill: 0.5 });
			const made = s.solids.strand({ points: straight(0.04, 0.14, 0.16, 0.14, 7), thickness: 0.0075, density, pins: [false, false] });
			s.solids.set(made.blocks, made.joints);
			for (let k = 0; k < 720; k += 1) s.update(down);
			const rest = s.solids.read();
			told.push([Math.min(...rest.blocks.map((block) => block.y)), Math.max(...rest.blocks.map((block) => block.y)), fastest(rest)]);
			for (let k = 0; k < 360; k += 1) { s.update(quake(1, 2)); kept = Math.max(kept, apart(s.solids.read())); }
			const after = s.solids.read();
			whole &&= after.blocks.every((block) => block.corners.every(([x, y]) => x > -1e-6 && x < 0.2 + 1e-6 && y > -1e-6 && y < 0.2 + 1e-6)) && after.spilt === 0 && s.stats.unconverged === 0 && s.state.n === 3200;
		}
		const [[lightLow, lightHigh], [heavyLow, heavyHigh, heavySpeed]] = told;
		check('a strand that is not held floats if it is light, and sinks and lies on the floor if it is heavy', lightLow > 0.09 && lightHigh < 0.11 && heavyLow > 0.003 && heavyHigh < 0.016 && heavySpeed < 0.001,
			`light: links at ${(lightLow * 1000).toFixed(1)} to ${(lightHigh * 1000).toFixed(1)} mm (the liquid stands 100 mm high); heavy: ${(heavyLow * 1000).toFixed(1)} to ${(heavyHigh * 1000).toFixed(1)} mm, ${(heavySpeed * 1000).toFixed(2)} mm/s`);
		check('shaken at 1 g a strand stays in one piece and in the box', whole && kept < 0.001, `joints ${(kept * 1000).toFixed(3)} mm apart at most${whole ? '' : '; out of the box, spilt or not converged'}`);
	}
	// A strand that falls in a heap comes to rest, its joints together. (Its links may bend sharply on one another: nothing stops the bend.)
	{
		const s = solver.createSimulation({ liquids: ['water'], fill: 0.02 });
		const made = s.solids.strand({ points: straight(0.06, 0.19, 0.075, 0.04, 9), thickness: 0.0075, density: 2000, pins: [false, false] });
		s.solids.set(made.blocks, made.joints);
		let speed = 0;
		for (let k = 0; k < 960; k += 1) { s.update(down); if (k >= 900) speed = Math.max(speed, fastest(s.solids.read())); }
		const read = s.solids.read(), top = Math.max(...read.blocks.map((block) => block.y));
		check('a strand that falls in a heap comes to rest, its joints together', speed < 0.006 && apart(read) < 1e-5 && read.spilt === 0 && top < 0.04 && top > 0.008 && s.stats.unconverged === 0,
			`${(speed * 1000).toFixed(2)} mm/s after 8 s; joints ${(apart(read) * 1e6).toFixed(2)} um apart; highest link at ${(top * 1000).toFixed(1)} mm; sharpest bend ${Math.max(...bends(read)).toFixed(0)} degrees; ${read.rows} rows`);
	}
	// A light strand held by its upper end is pushed together by its own lift. With nothing in its joints it folds up like a bellows;
	// with joints that are a little stiff (the page's) it rises in a curve and lies along the top of the liquid.
	{
		const told = [];
		for (const bend of [0, 0.005]) {
			const s = solver.createSimulation({ fill: 0.7 });
			const made = s.solids.strand({ points: straight(0.1, 0.145, 0.1, 0.055, 6), pins: [true, false], density: 500, thickness: 0.0075, bend });
			s.solids.set(made.blocks, made.joints);
			for (let k = 0; k < 960; k += 1) s.update(down);
			const read = s.solids.read();
			told.push([Math.max(...bends(read)), read.blocks.at(-1).y, apart(read), s.stats.unconverged]);
		}
		const [[folded], [curved, tip, off, unconverged]] = told;
		check('a light strand held by its upper end folds up when its joints are loose, and rises in a curve when they are a little stiff', folded > 120 && curved < 60 && tip > 0.125 && off < 1e-5 && unconverged === 0,
			`sharpest bend ${folded.toFixed(0)} degrees with loose joints; ${curved.toFixed(0)} degrees with stiff ones, the free end at ${(tip * 1000).toFixed(0)} mm (the liquid stands 140 mm high)`);
	}
	// Joints are for any blocks: two that are held together by a point, and one that hangs from a place in the box.
	{
		const s = solver.createSimulation({ liquids: ['water'], fill: 0.4 });
		s.solids.set([brick(0.07, 0.15, 0.03, 0.02, 600), brick(0.11, 0.15, 0.03, 0.02, 2000), brick(0.15, 0.17, 0.02, 0.03, 1500)], [{ a: 0, b: 1, x: 0.09, y: 0.15 }, { a: null, b: 2, x: 0.15, y: 0.19 }]);
		let worst = 0, swung = 0;
		for (let k = 0; k < 720; k += 1) { s.update(quake(0.3, 1)); const read = s.solids.read(); worst = Math.max(worst, apart(read)); swung = Math.max(swung, Math.abs(read.blocks[2].x - 0.15)); }
		const read = s.solids.read(), [wood, stone, bob] = read.blocks, arm = Math.hypot(bob.x - 0.15, bob.y - 0.19);
		check('a joint holds two blocks together by a point, and a pin holds one to a place in the box', worst < 1e-4 && stone.y < wood.y && Math.abs(Math.hypot(stone.x - wood.x, stone.y - wood.y) - 0.04) < 1e-3 && Math.abs(arm - 0.02) < 1e-4 && swung > 0.002 && read.joints.length === 2 && s.stats.unconverged === 0,
			`joints ${(worst * 1000).toFixed(4)} mm apart at most; the stone hangs ${((wood.y - stone.y) * 1000).toFixed(1)} mm below the wood; the pinned block swung ${(swung * 1000).toFixed(1)} mm and is ${(arm * 1000).toFixed(2)} mm from its pin`);
	}
	// A strand that was put in a box and taken out again before the box ran leaves nothing behind.
	{
		const run = (touched) => {
			const s = solver.createSimulation({ fill: 0.5 });
			if (touched) { const made = s.solids.strand({ points: arc(0.04, 0.16, 0.18, 0.03, 8), thickness: 0.0075, density: 1100 }); s.solids.set(made.blocks, made.joints); s.solids.set([]); }
			for (let k = 0; k < 60; k += 1) s.update(quake(0.5, 2));
			return [s.state.x.slice(0, s.state.n), s.state.y.slice(0, s.state.n)];
		};
		const a = run(false), b = run(true);
		let differs = -1;
		for (let p = 0; p < a[0].length && differs < 0; p += 1) if (a[0][p] !== b[0][p] || a[1][p] !== b[1][p]) differs = p;
		check('a box that a strand was in and out of before it ran computes what a box without one does, bit for bit', differs < 0 && a[0].length === 3200);
	}
}

// 20. Drops (record 73): what the pressure does not hold — a few particles alone, spray, what a drain leaves on the floor — falls,
// lands and lies there. Before, a drop on a wall stored speed without end (`gather`) and an update gave up after 2 to 5 s; and a slide
// of sand that reached the far wall just as an update ended on a sliver of a step was thrown to the lid (`update`).
{
	/** A box with nothing in it into which a tap lets `count` particles of `source`, the tap then closed. */
	const poured = (options, source, count, x = 0.1, y = 0.03) => {
		const simulation = solver.createSimulation({ fill: 0.001, ...options });
		simulation.pipes.set([{ flow: 0.0004, source, outlets: [{ x, y, radius: 0.004 }] }]);
		for (let update = 0; update < 4000 && simulation.state.n < count; update += 1) simulation.update(down);
		simulation.pipes.set([]);
		return simulation;
	};
	/** Ten seconds more: the most steps an update took, the fastest particle of the last two seconds, how high and how wide they lie; or that an update gave up. */
	const lie = (simulation, updates = 1200, pull = down) => {
		const s = simulation.state;
		let most = 0, late = 0, gaveUp = false;
		try {
			for (let update = 0; update < updates; update += 1) {
				most = Math.max(most, simulation.update(pull));
				if (update >= updates - 240) for (let p = 0; p < s.n; p += 1) late = Math.max(late, Math.hypot(s.vx[p], s.vy[p]));
			}
		} catch { gaveUp = true; }
		let high = 0, left = 1, right = 0;
		for (let p = 0; p < s.n; p += 1) { high = Math.max(high, s.y[p]); left = Math.min(left, s.x[p]); right = Math.max(right, s.x[p]); }
		return { most, late, high, wide: right - left, gaveUp, n: s.n };
	};
	const told = (lay) => (lay.gaveUp ? 'an update gave up' : `${lay.n} particles, at most ${lay.most} step(s) an update, the fastest of the last 2 s at ${(lay.late * 1000).toFixed(1)} mm/s, up to ${(lay.high * 1000).toFixed(1)} mm high, ${(lay.wide * 1000).toFixed(0)} mm wide`);
	{
		const lay = lie(poured({ liquids: ['water'] }, 'water', 36));
		check('a few drops of water let into an empty box lie on its floor', !lay.gaveUp && lay.n === 36 && lay.most === 1 && lay.late < 0.1 && lay.high < 0.003, told(lay));
		// (The solver of record 72: the drops store speed, the steps shrink with it, and the update gives up.)
		const before = lie(poured({ liquids: ['water'], dropsRest: false }, 'water', 36));
		check('with `dropsRest` off they store speed, as before record 73', before.gaveUp || before.most > 4, told(before));
	}
	{
		const few = lie(poured({ liquids: ['sand'] }, 'sand', 36)), more = lie(poured({ liquids: ['sand'] }, 'sand', 144));
		check('a few grains let into an empty box lie where they fell', !few.gaveUp && few.n === 36 && few.most === 1 && few.late < 0.05 && few.wide < 0.1, told(few));
		check('a handful of grains makes a small heap there', !more.gaveUp && more.n === 144 && more.most === 1 && more.late < 0.08 && more.high > 0.008 && more.wide < 0.16, told(more));
	}
	{
		// In the round box the drops run to the lowest place and swing there: nothing holds them but the wall.
		const lay = lie(poured({ shape: 'circle', liquids: ['water'] }, 'water', 36, 0.1, 0.06));
		check('a few drops in the round box stay at its bottom', !lay.gaveUp && lay.n === 36 && lay.most <= 2 && lay.late < 0.6 && lay.high < 0.03, told(lay));
	}
	{
		// What a drain on the floor leaves of three liquids: a few dozen particles that the pressure does not hold.
		const simulation = solver.createSimulation({ liquids: ['oil', 'water', 'syrup'], fill: 0.1 });
		simulation.pipes.set([{ flow: 0.003, capacity: 0, sink: true, inlets: [{ x: 0.1, y: 0.012, radius: 0.01 }], outlets: [] }]);
		const lay = lie(simulation, 3600);
		check('what a drain leaves on the floor lies there', !lay.gaveUp && lay.n < 160 && lay.most <= 2 && lay.late < 0.5, told(lay));
	}
	{
		// The loops cut into the pieces helper threads take: the same bits, with drops and with nothing else.
		const final = (pieces) => { const simulation = poured({ liquids: ['water'], pieces }, 'water', 36); lie(simulation, 240); const s = simulation.state; return [Float64Array.from(s.x.subarray(0, s.n)), Float64Array.from(s.vy.subarray(0, s.n))]; };
		const whole = final(false), cut = final(true);
		check('with drops alone, the loops cut into pieces give the same bits', whole[0].length === 36 && whole[0].every((value, p) => value === cut[0][p]) && whole[1].every((value, p) => value === cut[1][p]));
	}
	{
		// Boxes of sand turned on their side (or further) for 2.5 s and set level again: the slide runs to the far wall. Nothing in
		// such a box falls faster than 2 m/s; before, in 8 of 12 such boxes, up to 590 grains left the far wall at up to 60 m/s
		// (these three among them: 191 grains at 11 m/s, 334 at 16 m/s, 124 at 32 m/s).
		let worst = 0, steps = 0, thrown = 0;
		for (const [fill, degrees] of [[0.25, 90], [0.4, 120], [0.15, 75]]) {
			const angle = (degrees * Math.PI) / 180, simulation = solver.createSimulation({ liquids: ['sand'], fill }), s = simulation.state;
			for (let update = 0; update < 840; update += 1) {
				steps = Math.max(steps, simulation.update(() => (update < 300 ? [G * Math.sin(angle), -G * Math.cos(angle)] : [0, -G])));
				let over = 0;
				for (let p = 0; p < s.n; p += 1) { const speed = Math.hypot(s.vx[p], s.vy[p]); if (speed > worst) worst = speed; if (speed > 3) over += 1; }
				if (over > thrown) thrown = over;
			}
		}
		check('a slide of sand that reaches the far wall is not thrown', worst < 3 && thrown === 0 && steps <= 4, `the fastest grain of three boxes at ${worst.toFixed(2)} m/s, at most ${steps} steps an update`);
	}
}
// 21. Lumps (record 77): grains that hold together and move as one thing — ice, a crystal, sand that has set. A lump is a block: the
// convex shape around its grains, as heavy as they are and taking their room. The grains leave the box's particles and go where the lump goes. (The stiff
// pieces of sand do not make a solid that floats: such a square drifted and turned without end and shed its grains. Record 75.)
{
	const run = (simulation, updates, pull = down) => { let most = 0; for (let update = 0; update < updates; update += 1) most = Math.max(most, simulation.update(pull)); return most; };
	const refused = (act) => { try { act(); return false; } catch { return true; } };
	const three = () => solver.createSimulation({ liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.6 });
	/** The places of the box's own particles in a square. */
	const squareOf = (simulation, x, y, side) => { const s = simulation.state, list = []; for (let p = 0; p < s.n - s.bound; p += 1) if (Math.abs(s.x[p] - x) < 0.5 * side && Math.abs(s.y[p] - y) < 0.5 * side) list.push(p); return list; };
	/** Makes the particles of a square as dense as asked. (Before any lump is bound: after that the handle shows copies.) */
	const dense = (simulation, x, y, side, density) => { for (const p of squareOf(simulation, x, y, side)) simulation.state.density[p] = density; };
	/** How far the bound grains are from their places in their lumps (`own`: as `ownPlaces` found them), and how deep a grain lies outside its lump's shape. */
	const ownPlaces = (simulation) => { const s = simulation.state, blocks = simulation.solids.read().blocks, from = s.n - s.bound, own = []; for (let q = 0; q < s.bound; q += 1) { const b = blocks[s.lumps[q]], rx = s.x[from + q] - b.x, ry = s.y[from + q] - b.y; own.push([rx * b.cos + ry * b.sin, -rx * b.sin + ry * b.cos]); } return own; };
	const behind = (corners, x, y) => { let least = Infinity; for (let k = 0; k < corners.length; k += 1) { const [ax, ay] = corners[k], [bx, by] = corners[(k + 1) % corners.length], ex = bx - ax, ey = by - ay; least = Math.min(least, ((x - ax) * -ey + (y - ay) * ex) / Math.hypot(ex, ey)); } return least; };
	const carried = (simulation, own) => {
		const s = simulation.state, blocks = simulation.solids.read().blocks, from = s.n - s.bound; let off = 0, out = 0, wet = 0;
		for (let q = 0; q < s.bound; q += 1) { const b = blocks[s.lumps[q]]; off = Math.max(off, Math.hypot(s.x[from + q] - (b.x + own[q][0] * b.cos - own[q][1] * b.sin), s.y[from + q] - (b.y + own[q][0] * b.sin + own[q][1] * b.cos))); if (behind(b.corners, s.x[from + q], s.y[from + q]) < 0) out += 1; }
		for (const b of blocks) if (b.grains > 0) for (let p = 0; p < from; p += 1) wet = Math.max(wet, behind(b.corners, s.x[p], s.y[p]));
		return { off, out, wet };
	};
	const moving = (simulation) => { const s = simulation.state; let mass = 0, px = 0, py = 0, fastest = 0; for (let p = 0; p < s.n; p += 1) { const m = s.density[p] * AREA; mass += m; px += m * s.vx[p]; py += m * s.vy[p]; fastest = Math.max(fastest, Math.hypot(s.vx[p], s.vy[p])); } return { mass, px, py, fastest }; };
	/** The fastest a block went, and turned, in a second at rest. */
	const settled = (simulation, place) => { let speed = 0, spin = 0; for (let update = 0; update < 120; update += 1) { simulation.update(down); const b = simulation.solids.read().blocks[place]; speed = Math.max(speed, Math.hypot(b.vx, b.vy)); spin = Math.max(spin, Math.abs(b.spin)); } return { speed, spin }; };
	{
		const ice = solver.createSimulation({ liquids: ['water', 'ice'], fill: 0.5 }).kinds.find(({ name }) => name === 'ice');
		check('there are grains as light as ice', ice?.density === 917, `${ice?.density} kg/m^3`);
	}
	{
		// Binding: the grains leave the box's particles, and the block has their mass and their momentum.
		const simulation = three();
		run(simulation, 60, shake(0.3, 2));
		dense(simulation, 0.1, 0.07, 0.03, 917);
		const s = simulation.state, list = squareOf(simulation, 0.1, 0.07, 0.03), all = s.n, before = moving(simulation);
		let mass = 0, px = 0, py = 0; const were = list.map((p) => [s.x[p], s.y[p], s.kind[p], s.warmth[p]]);
		for (const p of list) { const m = s.density[p] * AREA; mass += m; px += m * s.vx[p]; py += m * s.vy[p]; }
		const place = simulation.solids.bind(list), b = simulation.solids.read().blocks[place], from = s.n - s.bound;
		let found = 0; for (let q = 0; q < s.bound; q += 1) if (were.some(([x, y, kind, warmth]) => x === s.x[from + q] && y === s.y[from + q] && kind === s.kind[from + q] && warmth === s.warmth[from + q])) found += 1;
		check('binding takes the grains out of the box\'s particles and shows them after those', place === 0 && s.n === all && s.bound === list.length && b.grains === list.length && s.lumps.length === list.length && s.lumps.every((lump) => lump === 0) && found === list.length, `${list.length} of ${all} bound, ${found} where they were, as they were`);
		check('a lump is as heavy as its grains and moves as they did on the whole', Math.abs(b.mass - mass) < 1e-9 * mass && Math.abs(b.mass * b.vx - px) < 1e-9 * mass && Math.abs(b.mass * b.vy - py) < 1e-9 * mass && Math.abs(moving(simulation).mass - before.mass) < 1e-9 * before.mass, `${(b.mass * 1000).toFixed(3)} g per mm of depth, (${(b.vx * 1000).toFixed(1)}, ${(b.vy * 1000).toFixed(1)}) mm/s`);
		check('a lump is the convex shape around its grains, takes the room they took and is as dense as they are', b.corners.length >= 4 && b.corners.length <= 12 && Math.abs(b.area - list.length * AREA) < 1e-6 * b.area && Math.abs(b.density - 917) < 1e-3 && carried(simulation, ownPlaces(simulation)).out === 0, `${b.corners.length} corners, ${(b.area * 1e6).toFixed(2)} mm^2 for ${(list.length * AREA * 1e6).toFixed(2)} mm^2 of grains, ${b.density.toFixed(2)} kg/m^3`);
	}
	{
		// Grains that turn make a lump that turns.
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.5 }), s = simulation.state, list = squareOf(simulation, 0.1, 0.05, 0.03);
		for (const p of list) { s.vx[p] = 0.1 - 3 * (s.y[p] - 0.05); s.vy[p] = 0.05 + 3 * (s.x[p] - 0.1); }
		simulation.solids.bind(list);
		const b = simulation.solids.read().blocks[0];
		check('a lump turns as its grains did', Math.abs(b.spin - 3) < 0.1 && Math.abs(b.vx - 0.1) < 0.001 && Math.abs(b.vy - 0.05) < 0.001, `${b.spin.toFixed(3)} rad/s for 3, (${(b.vx * 1000).toFixed(2)}, ${(b.vy * 1000).toFixed(2)}) mm/s for (100, 50)`);
	}
	{
		// It floats where a block of its weight floats, comes to rest, and carries its grains to the bit.
		const simulation = three();
		dense(simulation, 0.1, 0.07, 0.03, 917);
		const place = simulation.solids.bind(squareOf(simulation, 0.1, 0.07, 0.03)), own = ownPlaces(simulation), all = simulation.state.n;
		// (A square of this weight floats on a corner there: it takes some seconds to turn to that.)
		const most = run(simulation, 1080), rest = settled(simulation, place), b = simulation.solids.read().blocks[place], kept = carried(simulation, own);
		check('a lump lighter than water and heavier than oil comes to rest between the two', rest.speed < 0.003 && rest.spin < 0.1 && b.y > 0.07 && b.y < 0.088 && most <= 2 && simulation.stats.unconverged === 0, `middle at ${(b.y * 1000).toFixed(1)} mm (the two meet at 80), ${(rest.speed * 1000).toFixed(2)} mm/s and ${rest.spin.toFixed(3)} rad/s at the most in the tenth second`);
		check('its grains are where the lump puts them, and no liquid is in it', kept.off < 1e-12 && kept.out === 0 && kept.wet < 0.5 * 0.0025 && simulation.state.n === all, `grains off by ${kept.off.toExponential(1)} m, ${kept.out} outside, liquid ${(kept.wet * 1000).toFixed(2)} mm deep in it at the most`);
		// Shaken hard: it stays one thing.
		const hard = run(simulation, 480, shake(2, 0.8)), after = carried(simulation, own), then = simulation.solids.read().blocks[place];
		check('shaken at 2 g it stays one thing', hard <= 8 && after.off < 1e-12 && after.out === 0 && after.wet < 0.5 * 0.0025 && simulation.state.n === all && then.grains === own.length && simulation.stats.unconverged === 0, `${hard} steps an update at the most, grains off by ${after.off.toExponential(1)} m, liquid ${(after.wet * 1000).toFixed(2)} mm deep in it`);
		// Let go: the grains are the box's again, where they lay and moving as the lump moved.
		const s = simulation.state, from = s.n - s.bound, lay = Array.from({ length: s.bound }, (_, q) => [s.x[from + q], s.y[from + q]]), mass = moving(simulation).mass;
		simulation.solids.loose(place);
		let back = 0, apart = 0;
		for (let p = s.n - lay.length; p < s.n; p += 1) {
			if (lay.some(([x, y]) => s.x[p] === x && s.y[p] === y)) back += 1;
			apart = Math.max(apart, Math.hypot(s.vx[p] - (then.vx - then.spin * (s.y[p] - then.y)), s.vy[p] - (then.vy + then.spin * (s.x[p] - then.x))));
		}
		check('let go, the grains are the box\'s own again, where they lay and moving as the lump moved there', s.bound === 0 && s.n === all && simulation.solids.read() === null && back === lay.length && apart < 1e-12 && Math.abs(moving(simulation).mass - mass) < 1e-9 * mass, `${back} of ${lay.length} where they lay, their speeds off the lump's by ${apart.toExponential(1)} m/s at the most`);
		const on = run(simulation, 240), calm = moving(simulation);
		check('and the box goes on calmly', on <= 8 && calm.fastest < 1 && simulation.stats.unconverged === 0, `${on} steps an update at the most, fastest ${(calm.fastest * 1000).toFixed(0)} mm/s two seconds on`);
	}
	{
		// Heavy lumps sink, lie on the floor and on one another, and a block lies on them.
		const simulation = three();
		dense(simulation, 0.1, 0.03, 0.03, 2500); dense(simulation, 0.1, 0.065, 0.03, 2500);
		const low = simulation.solids.bind(squareOf(simulation, 0.1, 0.03, 0.03)), high = simulation.solids.bind(squareOf(simulation, 0.1, 0.065, 0.03)), own = ownPlaces(simulation);
		const top = simulation.solids.add({ shape: 'box', width: 0.03, height: 0.03, x: 0.1, y: 0.105, density: 2500 });
		const most = run(simulation, 600), read = simulation.solids.read(), [a, b, c] = read.blocks, kept = carried(simulation, own), floor = Math.min(...a.corners.map(([, y]) => y));
		check('two heavy lumps and a block lie on one another at rest', low === 0 && high === 1 && top === 2 && [a, b, c].every((k) => Math.hypot(k.vx, k.vy) < 0.0005) && floor < 0.001 && a.y < b.y - 0.025 && b.y < c.y - 0.025 && read.touching.length >= 3 && most <= 3 && simulation.stats.unconverged === 0 && kept.off < 1e-12 && kept.out === 0, `middles at ${[a, b, c].map((k) => (k.y * 1000).toFixed(1)).join(', ')} mm, the lowest ${(floor * 1000).toFixed(2)} mm off the floor, ${read.touching.length} rows touching, ${most} steps at the most`);
	}
	{
		// Places among the blocks: a block taken out before a lump, blocks set anew, a set that is refused.
		const simulation = three(), s = simulation.state;
		dense(simulation, 0.1, 0.07, 0.03, 917); dense(simulation, 0.16, 0.03, 0.02, 2500);
		simulation.solids.add({ shape: 'box', width: 0.02, height: 0.02, x: 0.04, y: 0.15, density: 600 });
		const one = simulation.solids.bind(squareOf(simulation, 0.1, 0.07, 0.03)), two = simulation.solids.bind(squareOf(simulation, 0.16, 0.03, 0.02)), own = ownPlaces(simulation), all = s.n;
		const counts = () => simulation.solids.read().blocks.map((b) => b.grains).join(','), whose = () => { const of = new Map(); for (const lump of s.lumps) of.set(lump, (of.get(lump) ?? 0) + 1); return [...of].sort((a, b) => a[0] - b[0]).map(([lump, count]) => `${lump}:${count}`).join(','); };
		const first = `${counts()} ${whose()}`;
		run(simulation, 60);
		simulation.solids.remove(0);
		const removed = `${counts()} ${whose()}`, afterRemove = carried(simulation, own);
		simulation.solids.set([{ shape: 'box', width: 0.02, height: 0.02, x: 0.04, y: 0.15, density: 600 }, { shape: 'disc', radius: 0.01, sides: 8, x: 0.07, y: 0.15, density: 600 }]);
		const set = `${counts()} ${whose()}`, afterSet = carried(simulation, own);
		const bad = refused(() => simulation.solids.set([{ shape: 'box', width: 0.02, height: 0.02, x: 0.04, y: 0.15 }, { shape: 'box', width: 0.001, height: 0.02, x: 0.07, y: 0.15 }]));
		const kept = `${counts()} ${whose()}`, afterBad = carried(simulation, own);
		simulation.solids.set([]);
		const emptied = `${counts()} ${whose()}`;
		const most = run(simulation, 120), on = carried(simulation, own);
		check('a lump keeps its grains when the blocks before it are taken out or set anew', one === 1 && two === 2 && first === '0,144,64 1:144,2:64' && removed === '144,64 0:144,1:64' && set === '0,0,144,64 2:144,3:64' && bad && kept === '0,144,64 1:144,2:64' && emptied === '144,64 0:144,1:64' && [afterRemove, afterSet, afterBad, on].every((k) => k.off < 1e-12 && k.out === 0) && s.n === all && most <= 3, `grains by block ${first} -> ${removed} -> ${set} -> ${kept} -> ${emptied}`);
		simulation.solids.loose(1); simulation.solids.loose(0);
		check('with its lumps let go, a box has no blocks', s.bound === 0 && s.n === all && simulation.solids.read() === null);
	}
	{
		// A tap counts what the lumps hold as part of what is in the box.
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.6 }), s = simulation.state;
		dense(simulation, 0.1, 0.03, 0.05, 2500);
		const place = simulation.solids.bind(squareOf(simulation, 0.1, 0.03, 0.05)), held = s.bound, first = s.n;
		simulation.pipes.set([{ flow: 0.003, source: 'water', outlets: [{ x: 0.05, y: 0.19, radius: 0.008 }] }]);
		let most = 0; for (let update = 0; update < 1200; update += 1) { simulation.update(down); most = Math.max(most, s.n); }
		check('a tap fills the box to nine tenths, the lump\'s grains counted', most === 5760 && s.n === 5760 && s.bound === held && held === 400 && simulation.solids.read().blocks[place].grains === 400, `${first} -> ${s.n} particles, ${held} of them in the lump`);
	}
	{
		// Sand that has set, in a bed of sand under water: shaken, and let go again.
		const simulation = solver.createSimulation({ liquids: ['water', 'sand'], fill: 0.6 }), s = simulation.state;
		run(simulation, 240);
		const list = []; for (let p = 0; p < s.n; p += 1) if (s.density[p] > 1700 && Math.abs(s.x[p] - 0.1) < 0.02 && s.y[p] > 0.02 && s.y[p] < 0.05) list.push(p);
		const place = simulation.solids.bind(list), own = ownPlaces(simulation);
		const shaken = run(simulation, 360, shake(0.5, 2)), kept = carried(simulation, own), cells = simulation.grains.read().cells;
		simulation.solids.loose(place);
		const on = run(simulation, 360), calm = moving(simulation), after = simulation.grains.read().cells;
		check('sand that has set is shaken as one thing in its bed, and is sand again when let go', list.length === 192 && shaken <= 6 && kept.off < 1e-12 && kept.out === 0 && on <= 4 && calm.fastest < 1 && after > cells && s.bound === 0 && simulation.stats.unconverged === 0, `${list.length} grains; ${shaken} steps an update at the most while shaken, ${on} after; cells of sand ${cells} with the lump, ${after} without; fastest ${(calm.fastest * 1000).toFixed(0)} mm/s`);
	}
	{
		// What is refused, and nothing is changed by the asking.
		const water = () => solver.createSimulation({ liquids: ['water'], fill: 0.5 });
		const rowOf = (simulation, halfWide, halfHigh) => { const s = simulation.state, list = []; for (let p = 0; p < s.n; p += 1) if (Math.abs(s.x[p] - 0.1) < halfWide && Math.abs(s.y[p] - 0.05) < halfHigh) list.push(p); return list; };
		const tried = (attempt, make = water) => { const simulation = make(), all = simulation.state.n; return refused(() => attempt(simulation)) && simulation.state.n === all && simulation.state.bound === 0; };
		check('a lump needs three grains that are particles of the box', tried((simulation) => simulation.solids.bind([0, 1])) && tried((simulation) => simulation.solids.bind([0, 1, 99999])) && tried((simulation) => simulation.solids.bind(7)));
		check('a lump is as thick and as small as a block has to be', tried((simulation) => simulation.solids.bind(rowOf(simulation, 0.02, 0.0025))) && tried((simulation) => simulation.solids.bind(rowOf(simulation, 0.06, 0.01))));
		const bent = (simulation) => { const s = simulation.state, list = []; for (let p = 0; p < s.n; p += 1) if ((Math.abs(s.x[p] - 0.08) < 0.006 && Math.abs(s.y[p] - 0.05) < 0.02) || (Math.abs(s.y[p] - 0.035) < 0.006 && s.x[p] > 0.08 && s.x[p] < 0.12)) list.push(p); simulation.solids.bind(list); };
		const hollow = (simulation) => { const s = simulation.state, list = []; for (let p = 0; p < s.n; p += 1) { const d = Math.hypot(s.x[p] - 0.1, s.y[p] - 0.05); if (d < 0.03 && d > 0.018) list.push(p); } simulation.solids.bind(list); };
		check('grains that lie as a bent or a hollow shape are not bound as one lump', tried(bent) && tried(hollow));
		check('a lump is not made of gas', tried((simulation) => { const list = rowOf(simulation, 0.015, 0.015); simulation.state.density[list[0]] = 100; simulation.solids.bind(list); }));
		const square = (simulation) => simulation.solids.bind(rowOf(simulation, 0.015, 0.015));
		const withWheel = () => { const simulation = water(); simulation.wheel.set(WHEEL); return simulation; }, withBag = () => { const simulation = solver.createSimulation({ liquids: ['water'], fill: 0 }); simulation.bag.set({ x: 0.1, y: 0.06, radius: 0.03 }); return simulation; };
		const said = [tried(square, () => solver.createSimulation({ liquids: ['water'], fill: 0.5, atmosphere: 101325 })), tried(square, withWheel), tried((simulation) => simulation.solids.bind([0, 1, 2]), withBag), tried(square, () => solver.createSimulation({ liquids: ['water'], fill: 0.5, shape: 'circle' }))];
		check('lumps go where blocks go: not with an atmosphere, a wheel, a bag or the round wall', said.every(Boolean), said.every(Boolean) ? '' : `refused: ${said.join(', ')}`);
		check('only a lump is let go', tried((simulation) => { simulation.solids.add({ x: 0.1, y: 0.15 }); simulation.solids.loose(0); }) && tried((simulation) => simulation.solids.loose(0)));
	}
}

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
	{
		// With air drawn by a pump and water boiling at a point, shaken (records 37 to 39): the slip a gas gets is the job's, and every thread reads it.
		const make = (module) => { const simulation = module.createSimulation({ liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.7, air: true }); simulation.pipes.set([{ flow: 0.001, capacity: 0, inlets: [{ x: 0.1, y: 0.19, radius: 0.008 }], outlets: [{ x: 0.15, y: 0.015, radius: 0.008 }] }]); simulation.heat.set([{ x: 0.06, y: 0.07, radius: 0.012, power: 600 }]); return simulation; };
		const one = make(solver), many = make(shared);
		many.threads.use(wanted, true);
		const at = firstDifference(one, many, shake(0.5, 2), 240), a = one.gas.read(), b = many.gas.read(), boiled = one.heat.read().boiled;
		many.threads.use(0, false);
		check(`with ${wanted} helper(s), the same bits as one thread: air pump and boiling water, shake`, at < 0 && a.drawn === b.drawn && a.drawn > 100 && boiled > 20 && boiled === many.heat.read().boiled, at < 0 ? `${a.drawn} of air drawn, ${boiled} boiled` : `differs from update ${at}`);
	}
	{
		// With sugar, acid and dye in the box (record 59): the densities the threads read are the dissolved ones.
		const make = (module) => { const simulation = module.createSimulation({ liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.7 }); simulation.solutes.set('sugar', 1, { x1: 0.08 }); simulation.solutes.set('acid', 1, { x1: 0.1 }); simulation.solutes.set('base', 1, { x0: 0.1 }); simulation.solutes.set('cyan', 1, { y0: 0.05 }); return simulation; };
		const one = make(solver), many = make(shared);
		many.threads.use(wanted, true);
		const at = firstDifference(one, many, shake(2, 0.8), 180), a = one.solutes.read(), b = many.solutes.read();
		many.threads.use(0, false);
		check(`with ${wanted} helper(s), the same bits as one thread: sugar, acid, base and dye, shaken hard`, at < 0 && JSON.stringify(a) === JSON.stringify(b) && one.state.viscosity.some((value, p) => value !== one.kinds[one.state.kind[p]].viscosity), at < 0 ? '' : `differs at update ${at}`);
	}
	{
		// With a faucet and a drain (record 62): particles come and go on the thread that runs the box.
		const make = (module) => { const simulation = module.createSimulation({ arrangement: 'columns' }); simulation.pipes.set([{ flow: 0.003, source: 'water', paint: { cyan: 1 }, outlets: [{ x: 0.05, y: 0.18, radius: 0.008 }] }, { flow: 0.003, sink: true, inlets: [{ x: 0.17, y: 0.015, radius: 0.01 }] }]); return simulation; };
		const one = make(solver), many = make(shared);
		many.threads.use(wanted, true);
		const at = firstDifference(one, many, shake(0.5, 2), 180), a = one.pipes.read(), b = many.pipes.read();
		many.threads.use(0, false);
		check(`with ${wanted} helper(s), the same bits as one thread: a faucet and a drain, shake`, at < 0 && a.made === b.made && a.drained === b.drained && a.drained > 100);
	}
	{
		// With strands of seaweed (record 67): they move on the thread that runs the box, and give the threads' particles their change of speed there.
		const make = (module) => { const simulation = module.createSimulation({ liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.7 }); simulation.weeds.set([0.06, 0.1, 0.14].map((x) => ({ x, y: 0.004, length: 0.08 }))); return simulation; };
		const one = make(solver), many = make(shared);
		many.threads.use(wanted, true);
		const at = firstDifference(one, many, shake(0.5, 2), 180), a = one.weeds.read(), b = many.weeds.read();
		many.threads.use(0, false);
		check(`with ${wanted} helper(s), the same bits as one thread: strands of seaweed, shake`, at < 0 && a.length === 3 && a.every((strand, s) => strand.x.every((value, i) => value === b[s].x[i] && strand.y[i] === b[s].y[i])), at < 0 ? '' : `differs at update ${at}`);
	}
	{
		// With blocks (record 69): they are laid, pushed and moved on the thread that runs the box, and the threads' particles are kept out of them there.
		const make = (module) => { const simulation = module.createSimulation({ liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.6 }); simulation.solids.set([{ shape: 'box', width: 0.03, height: 0.03, x: 0.05, y: 0.15, density: 500 }, { shape: 'box', width: 0.04, height: 0.02, x: 0.12, y: 0.16, density: 1500 }, { shape: 'disc', radius: 0.014, sides: 8, x: 0.16, y: 0.12, density: 900 }]); return simulation; };
		const one = make(solver), many = make(shared);
		many.threads.use(wanted, true);
		const at = firstDifference(one, many, shake(0.5, 2), 180), a = JSON.stringify(one.solids.read().blocks), b = JSON.stringify(many.solids.read().blocks);
		many.threads.use(0, false);
		check(`with ${wanted} helper(s), the same bits as one thread: blocks, shake`, at < 0 && a === b && one.solids.read().blocks.length === 3, at < 0 ? '' : `differs at update ${at}`);
	}
	{
		// With a lump (record 77): its grains are not among the particles the threads take. They are carried on the thread that runs the box.
		const make = (module) => {
			const simulation = module.createSimulation({ liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.6 }), s = simulation.state, list = [];
			for (let p = 0; p < s.n; p += 1) if (Math.abs(s.x[p] - 0.1) < 0.015 && Math.abs(s.y[p] - 0.07) < 0.015) { s.density[p] = 917; list.push(p); }
			simulation.solids.bind(list);
			return simulation;
		};
		const one = make(solver), many = make(shared);
		many.threads.use(wanted, true);
		const at = firstDifference(one, many, shake(0.5, 2), 180), a = JSON.stringify(one.solids.read().blocks), b = JSON.stringify(many.solids.read().blocks);
		many.threads.use(0, false);
		check(`with ${wanted} helper(s), the same bits as one thread: a lump, shake`, at < 0 && a === b && one.state.bound === 144 && many.state.bound === 144, at < 0 ? '' : `differs at update ${at}`);
	}
	{
		// With sand (record 70): its stress is found on the thread that runs the box, and the threads' grains are held still there.
		const make = (module) => module.createSimulation({ liquids: ['water', 'sand'], arrangement: 'columns', fill: 0.6 });
		const one = make(solver), many = make(shared);
		many.threads.use(wanted, true);
		const at = firstDifference(one, many, shake(0.5, 2), 180), a = JSON.stringify(one.grains.read()), b = JSON.stringify(many.grains.read());
		many.threads.use(0, false);
		check(`with ${wanted} helper(s), the same bits as one thread: sand and water, shake`, at < 0 && a === b && one.grains.read().cells > 100, at < 0 ? '' : `differs at update ${at}`);
	}
	{
		// With a strand (record 71): its links are blocks, and what holds them together is solved on the thread that runs the box.
		const make = (module) => {
			const made = module.createSimulation({ fill: 0.7 });
			const strand = made.solids.strand({ points: Array.from({ length: 9 }, (_, k) => [0.04 + 0.015 * k, 0.13 - 0.03 * (1 - (k / 4 - 1) ** 2)]), thickness: 0.0075, density: 1100 });
			made.solids.set(strand.blocks, strand.joints);
			return made;
		};
		const one = make(solver), many = make(shared);
		many.threads.use(wanted, true);
		const at = firstDifference(one, many, shake(0.5, 2), 180), a = JSON.stringify(one.solids.read()), b = JSON.stringify(many.solids.read());
		many.threads.use(0, false);
		check(`with ${wanted} helper(s), the same bits as one thread: a strand, shake`, at < 0 && a === b && one.solids.read().joints.length === 9, at < 0 ? '' : `differs at update ${at}`);
	}
	for (const worker of workers) await worker.terminate();
} else console.log('skip helper threads: no SharedArrayBuffer here');

console.log(failures === 0 ? 'all checks passed' : `${failures} checks FAILED`);
process.exit(failures === 0 ? 0 : 1);
