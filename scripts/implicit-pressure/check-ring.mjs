// Checks the prototype (mac-apic.mjs) for the box without an end (ledger record 90): `ring`, with which the left and the right wall of
// the box are one seam. What leaves the box to the right comes in from the left; a tilted box holds a river. And for the things that
// pass the seam with the liquid (record 91): blocks, a wheel and the ports of pipes. The sections go on from
// the numbers of check-solver.mjs, check-matter.mjs, check-bag.mjs, check-gas.mjs and check-liquid.mjs, which check the rest of the solver.
// Run it after changing the solver:
//
//   node scripts/implicit-pressure/check-ring.mjs
//
// (check-viewer-2.mjs checks the page's engine with such a box.)
import os from 'node:os';
import { Worker } from 'node:worker_threads';

const here = new URL('.', import.meta.url);
const load = (file, tag) => import(new URL(`${file}?${tag}`, here).href);
const solver = await load('./mac-apic.mjs', 'plain');
const G = 9.81, SIZE = 0.2, H = 0.005, N = 40;
const down = () => [0, -G];
const tilted = (degrees) => { const turn = (degrees * Math.PI) / 180, pull = [G * Math.sin(turn), -G * Math.cos(turn)]; return () => pull; };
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
/** The options the page gives its boxes (records 81 and 83). */
const PAGE = { paneFriction: 0.5, surfaceLeast: 0.000001, solidsSkin: false, viscosityWithPull: true, volumeCalm: true };
const run = (simulation, updates, pull = down) => { let most = 0; for (let update = 0; update < updates; update += 1) most = Math.max(most, simulation.update(pull)); return most; };
/** A particle's place along the box: the grid's place and how far the grid has gone (see `ringRides`). */
const along = (simulation, p) => { let x = simulation.state.x[p] + simulation.ring.offset; if (x >= SIZE) x -= SIZE; return x; };
/**
 * How the liquid lies and moves: its speeds (mm/s; `stream` is the mean along the box, the grid's own speed with it), the particles of
 * each column of cells, and the highest particle of each column (mm).
 */
const told = (simulation) => {
	const s = simulation.state, n = s.n, columns = new Float64Array(N), top = new Float64Array(N);
	let sum = 0, fastest = 0, stream = 0;
	for (let p = 0; p < n; p += 1) {
		const v2 = s.vx[p] ** 2 + s.vy[p] ** 2; sum += v2; fastest = Math.max(fastest, v2); stream += s.vx[p];
		const i = Math.min(N - 1, Math.floor(along(simulation, p) / H)); columns[i] += 1; top[i] = Math.max(top[i], s.y[p]);
	}
	let low = Infinity, high = 0;
	for (let i = 0; i < N; i += 1) { low = Math.min(low, top[i]); high = Math.max(high, top[i]); }
	return { n, rms: 1000 * Math.sqrt(sum / n), fastest: 1000 * Math.sqrt(fastest), stream: stream / n + simulation.ring.speed, columns, level: 1000 * (high - low) };
};
/** The speed a river comes to after `seconds` on a slope that pulls it at `pull` (m/s^2) against a friction of `rate` (1/s). */
const river = (pull, rate, seconds) => (pull / rate) * (1 - Math.exp(-rate * seconds));
/** The same, step by step as the box reckons it when every update is one step (a grid that rides): the friction, then the pull. */
const riverBySteps = (pull, rate, seconds) => { const dt = 1 / 120, keeps = 1 / (1 + rate * dt); return ((pull * dt) / (1 - keeps)) * (1 - keeps ** Math.round(seconds * 120)); };

// 33. The box without an end (record 90; `ring`). The left wall and the right wall are one seam: the seam's faces are faces like any
// other, the pressure passes them, and a particle that passes a wall comes in at the other. Nothing in the box says where the seam is.
// With `ringRides` the grid goes along with the liquid, and a river lies still on it. `ringShift` lifts what passes the seam; a shift
// that is no whole number of cells makes a strip of the seam meet two cells, which is how a pair of walls that does not lie along
// the grid will be joined. For liquids alone: what is not one is refused.
{
	{
		const stats = [];
		for (const liquids of [['water'], ['oil', 'water', 'syrup']]) {
			// (One box at a time: the module holds one.)
			const one = solver.createSimulation({ ...PAGE, liquids, fill: 0.6 }); run(one, 480); const a = told(one);
			const other = solver.createSimulation({ ...PAGE, liquids, fill: 0.6, ring: true }); run(other, 480); const b = told(other);
			stats.push({ liquids, a, b, unconverged: other.stats.unconverged });
		}
		check('a level box with a seam lies as still as one with walls: water, and three liquids in layers',
			stats.every(({ a, b, unconverged }) => b.rms < 0.1 && b.fastest < 0.6 && b.level < 1.5 && b.n === a.n && unconverged === 0),
			stats.map(({ liquids, a, b }) => `${liquids.length === 1 ? 'water' : 'three'}: ${b.rms.toFixed(2)} mm/s (with walls ${a.rms.toFixed(2)}), fastest ${b.fastest.toFixed(2)}, surface within ${b.level.toFixed(2)} mm`).join('; '));
	}
	{
		// Tilted, nothing holds the water but the panes: it runs round the box, at the speed their friction leaves it.
		const degrees = 5, pull = G * Math.sin((degrees * Math.PI) / 180), seconds = 8;
		const simulation = solver.createSimulation({ ...PAGE, liquids: ['water'], fill: 0.6, ring: true }), n = simulation.state.n;
		const most = run(simulation, seconds * 120, tilted(degrees)), now = told(simulation), law = river(pull, PAGE.paneFriction, seconds);
		// How far the law takes the water in that time, in widths of the box: that many times each particle has passed the seam.
		const laps = (pull / PAGE.paneFriction) * (seconds - (1 - Math.exp(-PAGE.paneFriction * seconds)) / PAGE.paneFriction) / SIZE;
		check('tilted, the water of a box with a seam runs as a river, as fast as the panes\' friction lets it, and none is lost',
			Math.abs(now.stream / law - 1) < 0.03 && now.n === n && Math.abs(simulation.ring.passed / n / laps - 1) < 0.05 && simulation.stats.unconverged === 0,
			`${now.stream.toFixed(3)} m/s after ${seconds} s at ${degrees} degrees (the law: ${law.toFixed(3)}), each particle ${(simulation.ring.passed / n).toFixed(1)} times through the seam (the law: ${laps.toFixed(1)}), ${most} steps an update at the most`);
	}
	{
		// The same river with the grid riding: level, and a step an update however fast it runs. What rubs, rubs on the box.
		const degrees = 10, pull = G * Math.sin((degrees * Math.PI) / 180), seconds = 8;
		const riding = solver.createSimulation({ ...PAGE, liquids: ['water'], fill: 0.6, ring: true, ringRides: true });
		const most = run(riding, seconds * 120, tilted(degrees)), now = told(riding), law = riverBySteps(pull, PAGE.paneFriction, seconds);
		const gone = riding.ring.gone, offset = riding.ring.offset, onGrid = now.fastest;
		const staying = solver.createSimulation({ ...PAGE, liquids: ['water'], fill: 0.6, ring: true });
		const mostStaying = run(staying, seconds * 120, tilted(degrees)), rough = told(staying);
		check('with the grid riding (`ringRides`) the river lies level on it and takes one step an update; on a grid that stays it roughens',
			Math.abs(now.stream / law - 1) < 0.005 && now.level < 2 && most === 1 && onGrid < 20 && rough.level > 6 && mostStaying > 2 && Math.abs(gone - SIZE * Math.round((gone - offset) / SIZE) - offset) < 1e-9,
			`riding: ${now.stream.toFixed(3)} m/s (the law: ${law.toFixed(3)}), surface within ${now.level.toFixed(1)} mm, ${most} step, fastest on the grid ${onGrid.toFixed(1)} mm/s, gone ${gone.toFixed(1)} m; staying: ${rough.stream.toFixed(3)} m/s, surface within ${rough.level.toFixed(1)} mm, ${mostStaying} steps`);
	}
	{
		// A thick liquid has nothing but the panes to hold it either, and they rub it only where `paneViscosity` says so (record 90):
		// without it oil and syrup run faster without end, with it each comes to its own speed, the thicker the slower.
		const degrees = 10, pull = G * Math.sin((degrees * Math.PI) / 180), seconds = 6, outcome = [];
		for (const [liquid, viscosity] of [['oil', 0.4], ['syrup', 15]]) {
			for (const paneViscosity of [0, 0.4]) {
				const simulation = solver.createSimulation({ ...PAGE, liquids: [liquid], fill: 0.6, ring: true, ringRides: true, paneViscosity });
				const most = run(simulation, seconds * 120, tilted(degrees)), now = told(simulation);
				outcome.push({ liquid, paneViscosity, stream: now.stream, law: paneViscosity > 0 ? riverBySteps(pull, PAGE.paneFriction * (1 + viscosity / paneViscosity), seconds) : pull * seconds, most, level: now.level });
			}
		}
		check('a thick liquid runs free in a box with a seam, and with `paneViscosity` the panes hold it, the thicker the harder: oil at twice water\'s rate, syrup at 38.5 times',
			outcome.every(({ stream, law, most, level }) => Math.abs(stream / law - 1) < 0.005 && most === 1 && level < 2.5),
			outcome.map(({ liquid, paneViscosity, stream, law }) => `${liquid}${paneViscosity > 0 ? ', held' : ''}: ${stream.toFixed(3)} m/s after ${seconds} s (${paneViscosity > 0 ? 'the law' : 'falling free along the slope'}: ${law.toFixed(3)})`).join('; '));
	}
	{
		// Nothing says where the seam is: what is seeded goes the same way wherever along the box it is seeded. A block that falls apart
		// has its two fronts meet half a box away from its middle: at the seam for the block seeded 10 cells along, and the block
		// seeded 33 along lies across it. Water straight down; syrup and oil on water with the box tilted, so that the pull is on the
		// seam's faces too and the slip looks along it; and oil beside water, whose two borders are the seam and the box's middle.
		const outcome = [];
		for (const [name, options, pull, updates] of [['water', { liquids: ['water'], scenario: 'column' }, down, 24], ['syrup, tilted', { liquids: ['syrup'], scenario: 'column' }, tilted(20), 24],
			['oil on water, tilted', { liquids: ['oil', 'water'], scenario: 'column' }, tilted(20), 24], ['oil beside water', { liquids: ['oil', 'water'], arrangement: 'columns', fill: 0.6 }, down, 36]]) {
			const seen = [];
			for (const cells of [0, 10, 33]) {
				const simulation = solver.createSimulation({ ...PAGE, ...options, ring: true }), s = simulation.state;
				for (let p = 0; p < s.n; p += 1) { let x = s.x[p] + cells * H; if (x >= SIZE) x -= SIZE; s.x[p] = x; }
				run(simulation, updates, pull);
				// The particles of each column of cells as the seeded liquid sees the columns, the first liquid's apart from the rest.
				const columns = new Float64Array(2 * N);
				for (let p = 0; p < s.n; p += 1) columns[(s.kind[p] === 0 ? 0 : N) + ((Math.min(N - 1, Math.floor(s.x[p] / H)) - cells + N) % N)] += 1;
				seen.push({ columns, passed: simulation.ring.passed, unconverged: simulation.stats.unconverged });
			}
			let most = 0;
			for (const other of seen.slice(1)) for (let i = 0; i < 2 * N; i += 1) most = Math.max(most, Math.abs(other.columns[i] - seen[0].columns[i]));
			outcome.push({ name, most, passed: seen[0].passed, seconds: updates / 120, unconverged: seen.reduce((sum, one) => sum + one.unconverged, 0) });
		}
		check('what is seeded goes the same way wherever along the box it is seeded: fronts meet at the seam as anywhere, and a block or a border may lie across it',
			outcome.every(({ most, passed, unconverged }) => most <= 2 && passed !== 0 && unconverged === 0),
			outcome.map(({ name, most, passed, seconds }) => `${name}: columns differ by ${most} particles at the most after ${seconds} s (${Math.abs(passed)} through the seam)`).join('; '));
	}
	{
		// The sharpest of these. With the pressure solved to the rounding, what is seeded at four places along the box ends in the same
		// places, seen from where it was seeded: within a millionth of a millimetre, where whatever treats the seam otherwise than the
		// inside of the box parts them by a thousandth and more. (At the page's tolerance the solves end at other roundings, and such boxes
		// part by a hundredth of a millimetre in a third of a second, as two boxes with walls do.) A column that falls and strikes the
		// lid; oil beside water; three liquids tilted, and upside down; syrup; a grid that rides; drops of oil in water; a colour.
		// (The column is also seeded ten cells along: its two fronts then meet at the seam, and their jet strikes the lid there.)
		const scenes = [
			['a column of water falls', { liquids: ['water'], scenario: 'column', places: [10, 20, 33] }, down, 48],
			['oil beside water', { liquids: ['oil', 'water'], arrangement: 'columns', fill: 0.5 }, down, 48],
			['three liquids tilted', { liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.6, paneViscosity: 0.4 }, tilted(20), 48],
			['three liquids upside down', { liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.6, paneViscosity: 0.4 }, () => [0.5, G], 60],
			['a column of syrup tilted', { liquids: ['syrup'], scenario: 'column', paneViscosity: 0.4 }, tilted(30), 48],
			['the grid rides', { liquids: ['water'], scenario: 'column', ringRides: true }, tilted(10), 36],
			['drops of oil in water', { liquids: ['oil', 'water'], scenario: 'column', sprinkled: true }, tilted(30), 24],
			['a colour in a river', { liquids: ['water'], fill: 0.5, dyed: true }, tilted(10), 48]
		];
		const seen = [];
		let worst = 0, live = true;
		for (const [name, { sprinkled, dyed, places = [7, 20, 33], ...options }, pull, updates] of scenes) {
			const end = (cells) => {
				const simulation = solver.createSimulation({ ...PAGE, tolerance: 1e-13, maxIterations: 4000, probeTolerance: 0, ...options, ring: true }), s = simulation.state;
				if (sprinkled) {
					const oil = simulation.kinds.findIndex((kind) => kind.name === 'oil'), water = simulation.kinds.findIndex((kind) => kind.name === 'water');
					for (let p = 0; p < s.n; p += 1) { const mine = p % 9 === 0 ? oil : water; s.kind[p] = mine; s.density[p] = simulation.kinds[mine].density; s.viscosity[p] = simulation.kinds[mine].viscosity; }
				}
				if (dyed) simulation.solutes.set('yellow', 1, { x: 0.05, y: 0.03, radius: 0.02 });
				for (let p = 0; p < s.n; p += 1) { let x = s.x[p] + cells * H; if (x >= SIZE) x -= SIZE; s.x[p] = x; }
				run(simulation, updates, pull);
				const x = new Float64Array(s.n);
				for (let p = 0; p < s.n; p += 1) { let at = along(simulation, p) - cells * H; if (at < 0) at += SIZE; x[p] = at; }
				return { x, y: Float64Array.from(s.y.subarray(0, s.n)), colour: dyed ? Float64Array.from(simulation.solutes.values('yellow').subarray(0, s.n)) : null, unconverged: simulation.stats.unconverged, passed: simulation.ring.passed };
			};
			const first = end(0);
			let apart = 0, colour = 0;
			for (const cells of places) {
				const other = end(cells);
				for (let p = 0; p < first.x.length; p += 1) {
					let dx = other.x[p] - first.x[p]; if (dx > 0.5 * SIZE) dx -= SIZE; else if (dx < -0.5 * SIZE) dx += SIZE;
					apart = Math.max(apart, Math.hypot(dx, other.y[p] - first.y[p]));
					if (dyed) colour = Math.max(colour, Math.abs(other.colour[p] - first.colour[p]));
				}
				if (other.unconverged !== 0) live = false;
			}
			if (first.unconverged !== 0 || first.passed === 0 || (dyed && !(first.colour.reduce((sum, value) => sum + value, 0) > 50))) live = false;
			worst = Math.max(worst, 1000 * apart, colour);
			seen.push(`${name} ${(1000 * apart).toExponential(0)}${dyed ? ` (its colour ${colour.toExponential(0)})` : ''}`);
		}
		check('with the pressure solved to the rounding, a scene ends in the same places wherever along the box it is seeded: nothing marks the seam', worst < 1e-6 && live,
			`the most that a particle ends apart, in mm, seeded at four places: ${seen.join('; ')}`);
	}
	{
		// Drops too small for the grid rise and sink by the slip, which reads the liquid a little way along the pull: across the seam too.
		// A block of water with drops of oil sprinkled in it, the box tilted: where the oil is must not go by where the block was seeded.
		const seen = [];
		for (const cells of [0, 10, 33]) {
			const simulation = solver.createSimulation({ ...PAGE, liquids: ['oil', 'water'], scenario: 'column', ring: true }), s = simulation.state;
			const oil = simulation.kinds.findIndex((kind) => kind.name === 'oil'), water = simulation.kinds.findIndex((kind) => kind.name === 'water');
			for (let p = 0; p < s.n; p += 1) {
				const mine = p % 9 === 0 ? oil : water;
				s.kind[p] = mine; s.density[p] = simulation.kinds[mine].density; s.viscosity[p] = simulation.kinds[mine].viscosity;
				let x = s.x[p] + cells * H; if (x >= SIZE) x -= SIZE; s.x[p] = x;
			}
			run(simulation, 24, tilted(30));
			let sumSin = 0, sumCos = 0, height = 0, count = 0;
			for (let p = 0; p < s.n; p += 1) { if (s.kind[p] !== oil) continue; let x = s.x[p] - cells * H; if (x < 0) x += SIZE; const turn = (2 * Math.PI * x) / SIZE; sumSin += Math.sin(turn); sumCos += Math.cos(turn); height += s.y[p]; count += 1; }
			let middle = (Math.atan2(sumSin, sumCos) * SIZE) / (2 * Math.PI); if (middle < 0) middle += SIZE;
			seen.push({ middle: 1000 * middle, height: (1000 * height) / count, count });
		}
		const apart = Math.max(...seen.slice(1).map((one) => Math.max(Math.abs(one.middle - seen[0].middle), Math.abs(one.height - seen[0].height))));
		check('drops of oil in water slip the same beside the seam as anywhere: the slip reads the liquid across it', apart < 0.03 && seen[0].count > 100,
			`${seen[0].count} drops in a block seeded at three places, after 0.2 s tilted by 30 degrees: the oil's middle lies within ${apart.toFixed(4)} mm of the same place (seen from the block)`);
	}
	{
		// A stream goes on: nothing along the box takes its speed. (On a grid that stays, with steps short enough for it to stay smooth.)
		const outcome = [];
		for (const ringRides of [true, false]) {
			const simulation = solver.createSimulation({ ...PAGE, paneFriction: 0, liquids: ['water'], fill: 0.6, ring: true, ringRides, ...(ringRides ? {} : { courant: 0.5 }) }), s = simulation.state;
			for (let p = 0; p < s.n; p += 1) s.vx[p] = 0.5;
			run(simulation, 360);
			outcome.push(told(simulation));
		}
		check('a stream keeps its speed: no wall takes it, on a grid that rides and on one that stays',
			Math.abs(outcome[0].stream - 0.5) < 1e-4 && outcome[0].level < 1.5 && Math.abs(outcome[1].stream - 0.5) < 0.005,
			`0.5 m/s, after 3 s: riding ${outcome[0].stream.toFixed(6)}, surface within ${outcome[0].level.toFixed(2)} mm; staying ${outcome[1].stream.toFixed(4)}`);
	}
	{
		// The grid that rides gives what the grid that stays gives: the same block set going, while it is too young to have roughened.
		// Where its liquid lies (the middle along the box, and how high), and how fast it moves.
		const seen = [];
		for (const ringRides of [false, true]) {
			const simulation = solver.createSimulation({ ...PAGE, liquids: ['water'], scenario: 'column', ring: true, ringRides }), s = simulation.state;
			for (let p = 0; p < s.n; p += 1) s.vx[p] = 0.3;
			run(simulation, 18);
			let sumSin = 0, sumCos = 0, height = 0, energy = 0;
			for (let p = 0; p < s.n; p += 1) { const turn = (2 * Math.PI * along(simulation, p)) / SIZE; sumSin += Math.sin(turn); sumCos += Math.cos(turn); height += s.y[p]; energy += (s.vx[p] + simulation.ring.speed) ** 2 + s.vy[p] ** 2; }
			let middle = (Math.atan2(sumSin, sumCos) * SIZE) / (2 * Math.PI); if (middle < 0) middle += SIZE;
			seen.push({ middle: 1000 * middle, height: (1000 * height) / s.n, speed: Math.sqrt(energy / s.n), offset: simulation.ring.offset, rides: simulation.ring.rides });
		}
		const [stays, rides] = seen;
		let apart = Math.abs(rides.middle - stays.middle); if (apart > 100) apart = 200 - apart;
		check('with a grid that rides the liquid lies in the box where it lies with one that stays: the particles\' places are the grid\'s, and `ring.offset` is the grid\'s place',
			apart < 1.5 && Math.abs(rides.height - stays.height) < 0.4 && Math.abs(rides.speed / stays.speed - 1) < 0.02 && rides.rides && !stays.rides && stays.offset === 0 && Math.abs(rides.offset - 0.0434) < 0.003,
			`a block set going at 0.3 m/s, after 0.15 s: its middle ${rides.middle.toFixed(1)} mm along the box (staying: ${stays.middle.toFixed(1)}), ${rides.height.toFixed(1)} mm up (${stays.height.toFixed(1)}), ${rides.speed.toFixed(3)} m/s (${stays.speed.toFixed(3)}); the grid has gone ${(1000 * rides.offset).toFixed(1)} mm`);
	}
	{
		// What is dissolved goes with the water, and from cell to cell through the seam as through any face. Dye in the left half:
		// one of its two edges is the seam. At rest it spreads into the clear water on both sides alike; then the river takes it round.
		const simulation = solver.createSimulation({ ...PAGE, liquids: ['water'], fill: 0.6, ring: true, ringRides: true }), s = simulation.state, n = s.n;
		simulation.solutes.set('magenta', 1, { x1: 0.1 });
		const began = Float64Array.from(s.x);
		const sum = () => { const dye = simulation.solutes.values('magenta'); let all = 0; for (let p = 0; p < n; p += 1) all += dye[p]; return all; };
		const before = sum();
		run(simulation, 240);
		// What the clear water beside either edge has taken: beside the box's middle, and beside the seam.
		let ahead = 0, behind = 0;
		{ const dye = simulation.solutes.values('magenta'); for (let p = 0; p < n; p += 1) { if (began[p] >= 0.1 && began[p] < 0.125) ahead += dye[p]; else if (began[p] >= 0.175) behind += dye[p]; } }
		run(simulation, 240, tilted(5));
		// Where the dye is, and where the water is that it was put into.
		const dye = simulation.solutes.values('magenta');
		let dyeSin = 0, dyeCos = 0, waterSin = 0, waterCos = 0;
		for (let p = 0; p < n; p += 1) {
			const turn = (2 * Math.PI * along(simulation, p)) / SIZE;
			dyeSin += dye[p] * Math.sin(turn); dyeCos += dye[p] * Math.cos(turn);
			if (began[p] < 0.1) { waterSin += Math.sin(turn); waterCos += Math.cos(turn); }
		}
		let apart = Math.abs(Math.atan2(dyeSin, dyeCos) - Math.atan2(waterSin, waterCos)) * (SIZE / (2 * Math.PI)); if (apart > 0.5 * SIZE) apart = SIZE - apart;
		check('what is dissolved spreads through the seam as through any face, and goes round with the water: no dye is lost',
			Math.abs(sum() / before - 1) < 1e-9 && apart < 0.002 && simulation.ring.gone > 1 && ahead > 5 && Math.abs(behind / ahead - 1) < 0.1,
			`at rest for 2 s, the clear water beside the dye's two edges has taken ${ahead.toFixed(1)} and ${behind.toFixed(1)} particles' worth (the second through the seam); then the river went ${simulation.ring.gone.toFixed(2)} m, and the dye's middle is ${(1000 * apart).toFixed(2)} mm from that of the water it was put into`);
	}
	{
		// Heat is not exchanged in a box with a seam (the points of heat are the box's, and what freezes or boils is no liquid):
		// a room that turns hot warms the water of a box with walls, and leaves this one as it is.
		const warmed = [];
		for (const ring of [false, true]) {
			const simulation = solver.createSimulation({ ...PAGE, liquids: ['water'], fill: 0.6, ring, walls: 0.5 }), s = simulation.state;
			simulation.options.ambient = 80;
			run(simulation, 240);
			let sum = 0; for (let p = 0; p < s.n; p += 1) sum += s.warmth[p];
			warmed.push(sum / s.n);
		}
		// (A particle's warmth is counted from the room's temperature: at 20 degrees in a room at 80 it is -60.)
		check('heat is not exchanged in a box with a seam: a room that turns hot warms a box with walls, and leaves this one', warmed[0] > warmed[1] + 5 && warmed[1] === -60, `the water after 2 s in a room at 80 degrees: ${(80 + warmed[0]).toFixed(1)} degrees with walls, ${(80 + warmed[1]).toFixed(1)} with the seam`);
	}
	{
		// A seam that lifts: what leaves to the right comes in higher on the left. A block of water that turns as it drifts, without
		// gravity and clear of the floor (the end of a seam is another matter): every particle ends where it ends through a seam that
		// does not lift, one lift higher if it has passed. To the rounding for a lift of whole cells; closely for a part of one.
		const end = (cellsUp) => {
			const simulation = solver.createSimulation({ ...PAGE, paneFriction: 0, liquids: ['water'], scenario: 'column', ring: true, ringShift: cellsUp * H }), s = simulation.state;
			for (let p = 0; p < s.n; p += 1) { s.y[p] += 8 * H; s.vx[p] = 0.5 - 2 * (s.y[p] - 0.09); s.vy[p] = 2 * (s.x[p] - 0.05); }
			run(simulation, 48, () => [0, 0]);
			return { x: Float64Array.from(s.x), y: Float64Array.from(s.y), n: s.n, unconverged: simulation.stats.unconverged, passed: simulation.ring.passed };
		};
		const plain = end(0), outcome = [];
		for (const cellsUp of [0.5, 1, 1.75]) {
			const lifted = end(cellsUp), lift = cellsUp * H;
			let sum = 0, worst = 0, times = 0;
			for (let p = 0; p < plain.n; p += 1) {
				let dx = lifted.x[p] - plain.x[p]; if (dx > 0.5 * SIZE) dx -= SIZE; else if (dx < -0.5 * SIZE) dx += SIZE;
				const dy = lifted.y[p] - plain.y[p], passes = Math.round(dy / lift), d2 = dx * dx + (dy - passes * lift) ** 2;
				sum += d2; worst = Math.max(worst, d2); times += passes;
			}
			outcome.push({ cellsUp, off: 1000 * Math.sqrt(sum / plain.n), worst: 1000 * Math.sqrt(worst), kept: lifted.n === plain.n, unconverged: lifted.unconverged, passed: lifted.passed, times });
		}
		check('a seam that lifts (`ringShift`) carries a block that turns as it drifts as one that does not, one lift higher: to a hundredth of a millimetre by whole cells, closely by parts of a cell',
			outcome.every(({ cellsUp, off, worst, kept, unconverged, passed, times }) => (Number.isInteger(cellsUp) ? worst < 0.01 : off < 0.15 && worst < 1) && kept && unconverged === 0 && passed === plain.passed && times === passed && passed > 1000),
			outcome.map(({ cellsUp, off, worst, passed, times, kept, unconverged }) => `${cellsUp} cells: ${off.toFixed(3)} mm off after 0.4 s (worst ${worst < 0.005 ? worst.toExponential(1) : worst.toFixed(2)}), ${passed} through the seam${times === passed && kept && unconverged === 0 ? '' : ` (lifted ${times}, unconverged ${unconverged})`}`).join('; ') + `; without a lift ${plain.passed} through the seam`);
	}
	{
		// What a particle beside one wall lays on the grid past that wall lands on the far side's first column, by the two weights of
		// the strips it meets there: the middle of what lands lies the lift above (from the right) or below (from the left) the middle of
		// what stays. A block on a lattice, at rest, without gravity; the cells' fill and mass, and the mass and volume of the faces.
		const SPACING = 0.0025, seen = [];
		let worst = 0, least = Infinity;
		for (const cellsUp of [0.75, 1.25]) {
			for (const side of ['left', 'right']) {
				const simulation = solver.createSimulation({ ...PAGE, liquids: ['water'], scenario: 'column', ring: true, ringShift: cellsUp * H }), s = simulation.state;
				const wide = Math.round(Math.sqrt(s.n));
				for (let p = 0; p < s.n; p += 1) { const a = ((p % wide) + 0.5) * SPACING; s.x[p] = side === 'left' ? a : SIZE - a; s.y[p] = 0.04 + (Math.floor(p / wide) + 0.5) * SPACING; s.vx[p] = 0; s.vy[p] = 0; }
				simulation.update(() => [0, 0]);
				const { cells, V } = simulation.inner, near = side === 'left' ? 0 : N - 1, far = side === 'left' ? N - 1 : 0, lift = side === 'left' ? -cellsUp : cellsUp;
				for (const [values, rows] of [[cells.fill, N], [cells.mass, N], [V.mass, N + 1], [V.volume, N + 1]]) {
					const middle = (column) => { let sum = 0, moment = 0; for (let j = 0; j < rows; j += 1) { sum += values[j * N + column]; moment += j * values[j * N + column]; } least = Math.min(least, sum); return moment / sum; };
					const apart = middle(far) - middle(near);
					worst = Math.max(worst, Math.abs(apart - lift));
					if (values === cells.fill) seen.push(`${cellsUp} cells, from the ${side}: ${apart.toFixed(6)}`);
				}
			}
		}
		check('what is laid on the grid past a wall lands across the seam by the strips\' two weights: its middle lies the lift higher, or lower', worst < 1e-9 && least > 1,
			`the middle of what lands, from the middle of what stays, in cells: ${seen.join('; ')} (the faces' mass and volume and the cells' mass the same, within ${worst.toExponential(1)})`);
	}
	{
		// With gravity such a seam is a lift, and the water runs without any tilt: g x shift / (width x friction).
		const outcome = [];
		for (const cellsUp of [0.75, 1.5]) {
			const simulation = solver.createSimulation({ ...PAGE, liquids: ['water'], fill: 0.6, ring: true, ringShift: cellsUp * H }), n = simulation.state.n;
			run(simulation, 1200);
			const now = told(simulation);
			outcome.push({ cellsUp, stream: now.stream, law: river((G * cellsUp * H) / SIZE, PAGE.paneFriction, 10), kept: now.n === n, unconverged: simulation.stats.unconverged });
		}
		check('through a seam that lifts the water runs round a level box, as fast as the lift drives it, half as fast for half the lift',
			outcome.every(({ stream, law, kept, unconverged }) => stream / law > 0.9 && stream / law < 1.03 && kept && unconverged === 0) && Math.abs(outcome[0].stream / outcome[1].stream - 0.5) < 0.04,
			outcome.map(({ cellsUp, stream, law }) => `${cellsUp} cells: ${stream.toFixed(3)} m/s (the lift gives ${law.toFixed(3)})`).join('; '));
	}
	{
		// The lift may be moved while the water lies in the box; held at nothing again, the water comes to rest.
		const simulation = solver.createSimulation({ ...PAGE, liquids: ['water'], fill: 0.6, ring: true }), n = simulation.state.n;
		let fastest = 0;
		for (let update = 0; update < 360; update += 1) { simulation.ring.set(0.5 * H * (1 - Math.cos((2 * Math.PI * 2 * update) / 120))); simulation.update(down); if (update % 20 === 0) fastest = Math.max(fastest, told(simulation).fastest); }
		const moved = told(simulation);
		simulation.ring.set(0);
		run(simulation, 1440);
		const rest = told(simulation);
		check('the lift may be moved under the water: it pumps, nothing is lost, and held at nothing the water comes to rest',
			moved.stream > 0.1 && fastest < 3000 && rest.n === n && rest.rms < 25 && simulation.stats.unconverged === 0,
			`moved between 0 and 1 cell at 2 Hz for 3 s: ${moved.stream.toFixed(3)} m/s round the box, fastest particle ${(fastest / 1000).toFixed(2)} m/s; 12 s after: ${rest.rms.toFixed(1)} mm/s`);
	}
	{
		// What does not go with a seam yet says so. (Record 91: blocks, a wheel and pipes go, where the seam does not lift.)
		const refused = (make) => { try { make(); return false; } catch (error) { return /seam/.test(error.message); } };
		const fresh = () => solver.createSimulation({ ...PAGE, liquids: ['oil', 'water'], fill: 0.6, ring: true });
		const lifted = () => solver.createSimulation({ ...PAGE, liquids: ['oil', 'water'], fill: 0.6, ring: true, ringShift: H });
		const tried = {
			'the round wall': refused(() => solver.createSimulation({ ring: true, shape: 'circle' })),
			'gas with a pressure': refused(() => solver.createSimulation({ ring: true, atmosphere: 101325 })),
			sand: refused(() => solver.createSimulation({ ring: true, liquids: ['water', 'sand'] })),
			'pipes with a lift': refused(() => lifted().pipes.set([{ flow: 0.003, capacity: 0.0005, inlets: [{ x: 0.05, y: 0.03, radius: 0.01 }], outlets: [{ x: 0.15, y: 0.17, radius: 0.01 }] }])),
			'a wheel with a lift': refused(() => lifted().wheel.set({ x: 0.1, y: 0.1, radius: 0.03 })),
			'blocks with a lift': refused(() => lifted().solids.set([{ shape: 'box', width: 0.03, height: 0.03, x: 0.1, y: 0.15, density: 500 }])),
			'a block with a lift': refused(() => lifted().solids.add({ shape: 'box', width: 0.03, height: 0.03, x: 0.1, y: 0.15, density: 500 })),
			'a lift under blocks': refused(() => { const simulation = fresh(); simulation.solids.set([{ shape: 'box', width: 0.03, height: 0.03, x: 0.1, y: 0.15, density: 500 }]); simulation.ring.set(H); }),
			'a lift under a wheel': refused(() => { const simulation = fresh(); simulation.wheel.set({ x: 0.1, y: 0.1, radius: 0.03 }); simulation.ring.set(H); }),
			'a lift under pipes': refused(() => { const simulation = fresh(); simulation.pipes.set([{ flow: 0.003, capacity: 0.0005, inlets: [{ x: 0.05, y: 0.03, radius: 0.01 }], outlets: [{ x: 0.15, y: 0.17, radius: 0.01 }] }]); simulation.ring.set(H); }),
			lumps: refused(() => { const simulation = fresh(); simulation.solids.bind(Array.from({ length: 40 }, (_, p) => p), {}); }),
			'a bag': refused(() => fresh().bag.set({ x: 0.1, y: 0.1, radius: 0.04, immersed: true })),
			bags: refused(() => fresh().bags.set([{ x: 0.06, y: 0.1, radius: 0.03, immersed: true }, { x: 0.14, y: 0.1, radius: 0.03, immersed: true }])),
			'points of heat': refused(() => fresh().heat.set([{ x: 0.1, y: 0.05, radius: 0.012, power: 300 }])),
			weeds: refused(() => fresh().weeds.set([{ x: 0.1, y: 0.004, length: 0.08 }])),
			soap: refused(() => fresh().solutes.set('soap', 0.1)),
			'a lift under a grid that rides': refused(() => solver.createSimulation({ ring: true, ringRides: true }).ring.set(H)),
			'a lift without a seam': refused(() => solver.createSimulation({}).ring.set(H))
		};
		// What is of the liquid goes: a colour, taking the pipes out, a box that has walls again. And blocks, pipes and a wheel, where the
		// seam does not lift; under a lift, taking them out.
		let goes = true;
		try {
			const simulation = fresh(); simulation.pipes.set([]); simulation.solutes.set('cyan', 1); simulation.bags.set([]); run(simulation, 12);
			const walled = solver.createSimulation({ liquids: ['water'] }); walled.wheel.set({ x: 0.13, y: 0.128, radius: 0.03 }); run(walled, 12);
			const things = fresh(); things.solids.set([{ shape: 'box', width: 0.03, height: 0.03, x: 0.1, y: 0.15, density: 500 }]); things.solids.add({ shape: 'box', width: 0.02, height: 0.02, x: 0.19, y: 0.15, density: 500 }); things.pipes.set([{ flow: 0.003, capacity: 0.0005, inlets: [{ x: 0.05, y: 0.03, radius: 0.01 }], outlets: [{ x: 0.15, y: 0.17, radius: 0.01 }] }]); run(things, 12);
			things.solids.set([]); things.pipes.set([]); things.wheel.set({ x: 0.1, y: 0.1, radius: 0.03 }); run(things, 12); things.wheel.set(null); things.ring.set(H); run(things, 12);
			const empty = lifted(); empty.solids.set([]); empty.pipes.set([]); empty.wheel.set(null); run(empty, 12);
		} catch (error) { goes = false; }
		const missed = Object.keys(tried).filter((name) => !tried[name]);
		check('what does not go with a seam yet is refused: the round wall, gas with a pressure, sand, bags, heat, weeds, soap, lumps, and blocks, a wheel or pipes where the seam lifts; blocks, a wheel and pipes go where it does not', missed.length === 0 && goes, missed.length > 0 ? `not refused: ${missed.join(', ')}` : goes ? `${Object.keys(tried).length} refusals` : 'something that goes was refused');
	}
	{
		// Boxes under pulls picked at random: tilts, shakes sideways and up and down, one to three liquids, grids that ride and that stay, seams that lift.
		let seedValue = 20261230;
		const random = () => ((seedValue = (Math.imul(seedValue, 1664525) + 1013904223) >>> 0) / 4294967296);
		const sets = [['water'], ['oil', 'water'], ['oil', 'water', 'syrup'], ['water', 'syrup']];
		let failed = 0, unconverged = 0, lost = 0, astray = 0, wild = 0, steps = 0;
		for (let box = 0; box < 8; box += 1) {
			const liquids = sets[box % sets.length], lifts = box % 4 === 0, tilt = (random() - 0.5) * 1.2, sideways = random() < 0.5 ? 2 * random() : 0, upDown = random() < 0.4 ? 0.8 * random() : 0, hertz = 0.5 + 4 * random();
			const pull = (time) => { const turn = tilt * Math.min(1, time); return [G * (Math.sin(turn) + sideways * Math.sin(2 * Math.PI * hertz * time)), -G * (Math.cos(turn) + upDown * Math.sin(2 * Math.PI * 1.7 * hertz * time))]; };
			const simulation = solver.createSimulation({ ...PAGE, paneViscosity: 0.4, liquids, fill: 0.3 + 0.5 * random(), arrangement: random() < 0.3 ? 'inverted' : 'layered', ring: true, ringRides: box % 2 === 1, ringShift: lifts ? (Math.round(8 * random()) / 4) * H : 0 });
			const n = simulation.state.n;
			try { steps = Math.max(steps, run(simulation, 300, pull)); } catch (error) { failed += 1; continue; }
			const s = simulation.state;
			for (let p = 0; p < s.n; p += 1) { if (!(s.x[p] >= 0 && s.x[p] < SIZE && s.y[p] > 0 && s.y[p] < SIZE)) astray += 1; if (s.vx[p] ** 2 + s.vy[p] ** 2 > 400) wild += 1; }
			unconverged += simulation.stats.unconverged; lost += n - s.n;
		}
		check('boxes with a seam under pulls picked at random: none fails, none loses a particle or lets one out of the box, every step converges',
			failed === 0 && unconverged === 0 && lost === 0 && astray === 0 && wild === 0, `8 boxes, 2.5 s each: failed ${failed}, unconverged ${unconverged}, lost ${lost}, out of the box ${astray}, over 20 m/s ${wild}; ${steps} steps an update at the most`);
	}
	{
		// A box takes nothing of the box before it in the same module (the module keeps one box): not the grid's place, the lift, what has
		// passed, nor what was laid past the walls. Boxes in a chain against each alone in a module of its own, to the bit.
		const hashOf = (simulation) => {
			const s = simulation.state, bytes = new Uint8Array(new Float64Array([...s.x.subarray(0, s.n), ...s.y.subarray(0, s.n), ...s.vx.subarray(0, s.n), ...s.vy.subarray(0, s.n), simulation.ring.offset, simulation.ring.passed]).buffer);
			let hash = 2166136261;
			for (let k = 0; k < bytes.length; k += 1) hash = Math.imul(hash ^ bytes[k], 16777619) >>> 0;
			return hash;
		};
		const three = { ...PAGE, paneViscosity: 0.4, liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.6 };
		const shaken = (time) => [2 * G * Math.sin(4 * Math.PI * time), -G];
		const boxes = {
			walls: (of) => { const simulation = of.createSimulation(three); run(simulation, 120, shaken); return hashOf(simulation); },
			round: (of) => { const simulation = of.createSimulation({ ...three, shape: 'circle' }); run(simulation, 120, shaken); return hashOf(simulation); },
			riding: (of) => { const simulation = of.createSimulation({ ...three, ring: true, ringRides: true }); simulation.solutes.set('yellow', 1, { x: 0.19, y: 0.03, radius: 0.02 }); run(simulation, 120, tilted(17)); return hashOf(simulation); },
			lifted: (of) => { const simulation = of.createSimulation({ ...three, ring: true }); run(simulation, 60, tilted(17)); simulation.ring.set(0.75 * H); run(simulation, 60, tilted(17)); return hashOf(simulation); }
		};
		const chain = await load('./mac-apic.mjs', 'chain'), order = ['riding', 'walls', 'lifted', 'round', 'lifted', 'riding', 'walls'], differ = [];
		for (let k = 0; k < order.length; k += 1) {
			const together = boxes[order[k]](chain), alone = boxes[order[k]](await load('./mac-apic.mjs', `alone-${k}`));
			if (together !== alone) differ.push(`${order[k]} after ${order[k - 1] ?? 'nothing'}`);
		}
		check('a box takes nothing of the box before it: with walls after a seam, with a seam after walls, lifted after riding, the same bits as alone', differ.length === 0,
			differ.length === 0 ? `${order.length} boxes in a chain (${order.join(', ')}), each as in a module of its own` : `differ: ${differ.join('; ')}`);
	}
}

// 34. Things in the box without an end (record 91): blocks, a wheel and the ports of pipes. Nothing of them knows the seam, and
// nothing of the seam knows them. The grid is turned along the box by whole cells so that its seam lies where they are not
// (`ring.hops`); their side walls are nets a cell within the seam, which show only where things leave the seam no column
// (`ring.crowded`). The grid rides while nothing holds it to the box. The handle takes and gives the box's places for things.
{
	const SHARP = { tolerance: 1e-13, maxIterations: 4000, probeTolerance: 0 };
	const PANES = { ...PAGE, paneViscosity: 0.4 };
	const three = { liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.6 }, water = { liquids: ['water'], fill: 0.6 };
	const turn = (x) => x - SIZE * Math.floor(x / SIZE), near = (d) => d - SIZE * Math.round(d / SIZE);
	/** Every particle of the liquid `cells` cells along the box: the liquid as it would lie had it been made there. */
	const carry = (simulation, cells) => { const s = simulation.state; for (let p = 0; p < s.n; p += 1) s.x[p] = turn(s.x[p] + cells * H); };
	/** How far the last block of the box has gone along it, in widths, counted on from `was` ({ x, laps }). */
	const lapsOn = (simulation, was) => { const blocks = simulation.solids.read().blocks, x = blocks[blocks.length - 1].x; was.laps += near(x - was.x) / SIZE; was.x = x; return was; };
	const streamOf = (simulation) => { const s = simulation.state; let sum = 0; for (let p = 0; p < s.n; p += 1) sum += s.vx[p]; return sum / s.n + simulation.ring.speed; };
	const scenes = {
		'a block afloat, riding': { options: { ...water, ringRides: true }, pull: tilted(10), updates: 48, blocks: (at) => [{ shape: 'box', width: 0.031, height: 0.029, x: at + 0.1013, y: 0.1307, density: 500, direction: [0.997551, 0.069943] }] },
		'two blocks falling into three liquids': { options: { ...three, ringRides: true }, pull: tilted(15), updates: 60, blocks: (at) => [{ shape: 'box', width: 0.041, height: 0.019, x: at + 0.0613, y: 0.1607, density: 1200, direction: [0.921061, 0.389418] }, { shape: 'box', width: 0.026, height: 0.024, x: at + 0.1413, y: 0.1507, density: 700, direction: [0.993956, 0.109778] }] },
		'two blocks on a hinge': { options: { ...three, ringRides: true }, pull: tilted(10), updates: 48, blocks: (at) => [{ shape: 'box', width: 0.041, height: 0.016, x: at + 0.0713, y: 0.1407, density: 600 }, { shape: 'box', width: 0.041, height: 0.016, x: at + 0.1113, y: 0.1407, density: 600 }], joints: (at) => [{ a: 0, b: 1, x: at + 0.0913, y: 0.1407 }] },
		'a strand pinned at both ends': { options: { ...water }, pull: tilted(12), updates: 48, strand: (at) => ({ points: [[at + 0.0513, 0.1507], [at + 0.0813, 0.1307], [at + 0.1113, 0.1207], [at + 0.1413, 0.1307], [at + 0.1713, 0.1507]], thickness: 0.0083, density: 1100, pins: [true, true] }) },
		'a loose strand, riding': { options: { ...three, ringRides: true }, pull: tilted(12), updates: 48, strand: (at) => ({ points: [[at + 0.0513, 0.1507], [at + 0.0813, 0.1407], [at + 0.1113, 0.1357], [at + 0.1413, 0.1407]], thickness: 0.0083, density: 700, pins: [false, false] }) },
		'a block pulled past the dotted line': { options: { ...water, ringRides: true }, pull: tilted(6), updates: 48, blocks: (at) => [{ shape: 'box', width: 0.031, height: 0.029, x: at + 0.1713, y: 0.1307, density: 600, direction: [0.995953, 0.089879] }], pulls: (at) => [[0, { x: at + 0.2313, y: 0.1107 }]] },
		'a block held by a grip and lifted': { options: { ...water, ringRides: true }, pull: tilted(6), updates: 48, blocks: (at) => [{ shape: 'box', width: 0.031, height: 0.029, x: at + 0.1013, y: 0.1307, density: 600 }], pulls: (at) => [[0, { x: at + 0.0913, y: 0.1457, at: { x: at + 0.0913, y: 0.1307 } }]] },
		'a wheel in a river': { options: { ...water }, pull: tilted(10), updates: 48, wheel: (at) => ({ x: at + 0.1013, y: 0.0987, radius: 0.0353, direction: [1, 0.2], thickness: 0.008, paddles: 6, drive: 'free', friction: 0.5, load: 0 }) },
		'a thin wheel with a motor': { options: { ...three }, pull: tilted(10), updates: 48, wheel: (at) => ({ x: at + 0.1013, y: 0.0887, radius: 0.0403, direction: [1, 0.3], thickness: 0.004, paddles: 8, drive: 'motor', speed: 6 }) },
		'a pump in three liquids': { options: { ...three }, pull: tilted(0), updates: 60, pipes: (at) => [{ flow: 0.002, capacity: 0.0005, inlets: [{ x: at + 0.0513, y: 0.0307, radius: 0.0103 }], outlets: [{ x: at + 0.1513, y: 0.1507, radius: 0.0103 }] }] },
		'a shower on a block afloat': { options: { ...water, ringRides: true }, pull: tilted(8), updates: 60, pipes: (at) => [{ flow: 0.003, capacity: 0.0005, inlets: [{ x: at + 0.0413, y: 0.0207, radius: 0.0123 }], outlets: [{ x: at + 0.1213, y: 0.1707, radius: 0.0123, spread: 2 }] }], blocks: (at) => [{ shape: 'box', width: 0.031, height: 0.029, x: at + 0.1713, y: 0.1307, density: 400, direction: [0.995953, 0.089879] }] },
		// (Where a block rubs on the floor or stands fixed in a stream, the rounding grows as the block sticks and slips: see below.)
		'a stone on the floor': { options: { ...water, ringRides: true }, pull: tilted(10), updates: 48, blocks: (at) => [{ shape: 'box', width: 0.031, height: 0.029, x: at + 0.1013, y: 0.0307, density: 2500, direction: [0.998750, 0.049979] }] },
		'a block fixed in a river': { options: { ...water }, pull: tilted(10), updates: 48, blocks: (at) => [{ shape: 'box', width: 0.021, height: 0.061, x: at + 0.1013, y: 0.0507, direction: [0.991562, 0.129634], fixed: true }] }
	};
	/**
	 * A scene built `cells` cells along the box, the liquid with it, with the pressure solved to the rounding: where the particles and
	 * the things are at the end, counted from where the scene was built.
	 */
	const built = (scene, cells, of = solver) => {
		const at = cells * H, { options, pull, updates, blocks, joints, wheel, pipes, strand, pulls } = scene;
		const simulation = of.createSimulation({ ...PANES, ...SHARP, ...options, ring: true });
		carry(simulation, cells);
		if (blocks) simulation.solids.set(blocks(at), joints ? joints(at) : undefined);
		if (strand) { const made = simulation.solids.strand(strand(at)); simulation.solids.set(made.blocks, made.joints); }
		if (pulls) for (const [place, to] of pulls(at)) simulation.solids.pull(place, to);
		if (wheel) simulation.wheel.set(wheel(at));
		if (pipes) simulation.pipes.set(pipes(at));
		let steps = 0, rode = 0;
		for (let u = 0; u < updates; u += 1) { steps += simulation.update(pull); if (simulation.ring.rides) rode += 1; }
		const s = simulation.state, n = s.n, x = new Float64Array(n);
		for (let p = 0; p < n; p += 1) x[p] = turn(s.x[p] + simulation.ring.offset - at);
		const things = [], solid = simulation.solids.read(), turning = simulation.wheel.read(), flowing = simulation.pipes.read();
		if (solid) for (const block of solid.blocks) things.push([turn(block.x - at), block.y, Math.atan2(block.sin, block.cos), block.vx, block.vy]);
		if (turning) things.push([turn(turning.x - at), turning.y, turning.speed, turning.turned, 0]);
		for (const port of flowing.ports) things.push([turn(port.x - at), port.y, port.passed.reduce((a, b) => a + b, 0), 0, 0]);
		return { x, y: Float64Array.from(s.y.subarray(0, n)), n, steps, rode, things, hops: simulation.ring.hops, unconverged: simulation.stats.unconverged };
	};
	/** How far two such ends lie apart: the particles (mm) and the things (their places in m, turns in radians, speeds in m/s). */
	const apart = (one, other) => {
		if (one.n !== other.n || one.things.length !== other.things.length) return { particles: Infinity, things: Infinity };
		let particles = 0, things = 0;
		for (let p = 0; p < one.n; p += 1) particles = Math.max(particles, Math.hypot(near(other.x[p] - one.x[p]), other.y[p] - one.y[p]));
		for (let k = 0; k < one.things.length; k += 1) for (let q = 0; q < 5; q += 1) things = Math.max(things, Math.abs(q === 0 ? near(other.things[k][q] - one.things[k][q]) : other.things[k][q] - one.things[k][q]));
		return { particles: 1000 * particles, things };
	};
	{
		// Built at four places of the box, the liquid with it. The grid's seam then lies elsewhere in the scene, and is turned out of the
		// things' way at other moments (`hops`); it rides or stays as the scene has it. Everything ends where it ends in the first, to
		// what the rounding leaves.
		let worst = 0, worstThing = 0, unconverged = 0, hopped = 0, hopsDiffer = 0;
		const told = [];
		for (const name of Object.keys(scenes).slice(0, 11)) {
			const first = built(scenes[name], 0), hops = [first.hops];
			let most = 0;
			unconverged += first.unconverged;
			for (const cells of [7, 20, 33]) {
				const other = built(scenes[name], cells), far = apart(first, other);
				most = Math.max(most, far.particles); worstThing = Math.max(worstThing, far.things); unconverged += other.unconverged; hops.push(other.hops);
			}
			worst = Math.max(worst, most);
			if (Math.max(...hops) > 0) hopped += 1;
			if (Math.max(...hops) !== Math.min(...hops)) hopsDiffer += 1;
			told.push(`${name} ${most.toExponential(0)} (hops ${hops.join('/')})`);
		}
		check('a box with things is the same box wherever it is built along the box: blocks, a hinge, strands, pulls, wheels, pipes; the seam turned out of their way at other moments',
			worst < 1e-8 && worstThing < 1e-9 && unconverged === 0 && hopped >= 8 && hopsDiffer >= 6,
			`11 scenes, each built 0, 7, 20 and 33 cells along: the particles end within ${worst.toExponential(1)} mm, the things within ${worstThing.toExponential(1)}; mm by scene: ${told.join('; ')}`);
		// A block that rubs on the floor, and one that stands fixed in the stream: the rounding grows there, as a block that sticks and
		// slips makes it grow. Built a whole width along, which is the same box but for the last bit of its places, the scene ends as
		// far off as built anywhere else.
		const rub = [];
		let most = 0, whole = 0;
		for (const name of Object.keys(scenes).slice(11)) {
			const first = built(scenes[name], 0);
			let here = 0, same = 0;
			for (const cells of [7, 20, 33]) here = Math.max(here, apart(first, built(scenes[name], cells)).particles);
			for (const cells of [40, 80]) same = Math.max(same, apart(first, built(scenes[name], cells)).particles);
			most = Math.max(most, here); whole = Math.max(whole, same);
			rub.push(`${name}: ${here.toExponential(1)} mm elsewhere, ${same.toExponential(1)} mm a whole width along`);
		}
		check('where a block rubs on the floor or stands fixed in the stream, the rounding grows, and no more than it does in the same place: far below what a seam that showed would leave',
			most < 1e-4 && whole < 1e-4 && whole > 0, rub.join('; '));
	}
	{
		// A block afloat on a river. The grid rides: every update is one step, and the block goes round the box with the water, past
		// the dotted line and past the grid's seam, which is turned out of its way. On a grid that stays, with short steps, the same river.
		const river = (extra) => {
			const simulation = solver.createSimulation({ ...PANES, liquids: ['water'], fill: 0.6, ring: true, ...extra });
			simulation.solids.set([{ shape: 'box', width: 0.031, height: 0.029, x: 0.1013, y: 0.1307, density: 500, direction: [0.997551, 0.069943] }]);
			const n = simulation.state.n, was = { x: 0.1013, laps: 0 };
			let steps = 0, rode = 0, low = Infinity, high = 0;
			for (let u = 0; u < 240; u += 1) { steps += simulation.update(tilted(5)); if (simulation.ring.rides) rode += 1; lapsOn(simulation, was); const y = simulation.solids.read().blocks[0].y; low = Math.min(low, y); high = Math.max(high, y); }
			return { laps: was.laps, steps, rode, low, high, lost: n - simulation.state.n, stream: streamOf(simulation), speed: simulation.solids.read().blocks[0].vx, hops: simulation.ring.hops, unconverged: simulation.stats.unconverged };
		};
		const riding = river({ ringRides: true }), staying = river({ courant: 0.5 });
		check('a block afloat goes round the box with the river, on a grid that rides: one step an update, the grid\'s seam turned out of its way, nothing lost',
			riding.laps > 5 && riding.steps === 240 && riding.rode === 240 && riding.hops >= 1 && riding.lost === 0 && riding.unconverged === 0 && riding.low > 0.1 && riding.high < 0.14,
			`2 s at 5 degrees: ${riding.laps.toFixed(2)} times round, ${riding.steps} steps in 240 updates, ${riding.hops} turns of the grid; the block between ${(1000 * riding.low).toFixed(0)} and ${(1000 * riding.high).toFixed(0)} mm up, at ${riding.speed.toFixed(2)} m/s in the box`);
		check('the same river with the block on it, on a grid that stays and takes short steps',
			staying.rode === 0 && Math.abs(staying.laps / riding.laps - 1) < 0.04 && Math.abs(staying.stream / riding.stream - 1) < 0.02 && staying.lost === 0,
			`riding: ${riding.laps.toFixed(2)} times round, the water at ${riding.stream.toFixed(3)} m/s; staying (${(staying.steps / 240).toFixed(1)} steps an update, ${staying.hops} turns of the grid): ${staying.laps.toFixed(2)} times, ${staying.stream.toFixed(3)} m/s`);
	}
	{
		// A stone on the floor: the floor rubs on it in the box, so the grid stays with the box from when the stone comes near the floor.
		// The river carries the stone along the floor, past the dotted line.
		const simulation = solver.createSimulation({ ...PANES, liquids: ['water'], fill: 0.6, ring: true, ringRides: true });
		simulation.solids.set([{ shape: 'box', width: 0.031, height: 0.029, x: 0.1013, y: 0.0607, density: 2500, direction: [0.998750, 0.049979] }]);
		const n = simulation.state.n, was = { x: 0.1013, laps: 0 };
		let rodeAtFirst = 0, rodeLater = 0, most = 0, high = 0;
		for (let u = 0; u < 360; u += 1) { most = Math.max(most, simulation.update(tilted(10))); lapsOn(simulation, was); if (simulation.ring.rides) { if (u < 12) rodeAtFirst += 1; else if (u >= 120) rodeLater += 1; } if (u >= 120) high = Math.max(high, simulation.solids.read().blocks[0].y); }
		check('a stone on the floor holds the grid to the box, and the river carries it along the floor past the dotted line',
			rodeAtFirst > 0 && rodeLater === 0 && was.laps > 1.5 && simulation.ring.hops >= 3 && high < 0.03 && simulation.state.n === n && simulation.stats.unconverged === 0,
			`3 s at 10 degrees: the grid rode ${rodeAtFirst} updates while the stone sank and none from 1 s on; the stone went ${was.laps.toFixed(2)} times round, never above ${(1000 * high).toFixed(1)} mm; ${simulation.ring.hops} turns of the grid, ${most} steps an update at the most`);
	}
	{
		// A wheel that stands across the dotted line, and a pump with its mouths on either side of it. The places read are the ones given.
		const simulation = solver.createSimulation({ ...PANES, liquids: ['water'], fill: 0.5, ring: true, ringRides: true });
		simulation.wheel.set({ x: 0.1913, y: 0.0987, radius: 0.0353, thickness: 0.008, paddles: 6, drive: 'free', friction: 0.5, load: 0 });
		const n = simulation.state.n, placed = simulation.wheel.read().x, seam = simulation.ring.offset;
		let rode = 0;
		for (let u = 0; u < 240; u += 1) { simulation.update(tilted(10)); if (simulation.ring.rides) rode += 1; }
		const read = simulation.wheel.read();
		// (The seam's place counted from the wheel's axle: more than the wheel's reach and a cell on either side.)
		const clear = Math.abs(near(seam - 0.1913));
		check('a wheel across the dotted line turns in the river: the grid\'s seam is put where the wheel is not, and the grid stays with the box',
			Math.abs(placed - 0.1913) < 1e-12 && Math.abs(read.x - 0.1913) < 1e-12 && simulation.ring.hops >= 1 && clear > 0.05 && rode === 0 && Math.abs(read.speed) > 2 && simulation.state.n === n && simulation.stats.unconverged === 0,
			`axle at 191.3 mm, reach 35 mm: read at ${(1000 * read.x).toFixed(1)} mm, the seam ${(1000 * clear).toFixed(0)} mm from the axle; after 2 s at 10 degrees ${(read.speed / (2 * Math.PI)).toFixed(2)} turns/s, ${(read.turned / (2 * Math.PI)).toFixed(1)} turns`);
		const pumped = solver.createSimulation({ ...PANES, liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.6, ring: true, ringRides: true });
		const before = pumped.state.n;
		pumped.pipes.set([{ flow: 0.003, capacity: 0.0005, inlets: [{ x: 0.1913, y: 0.0307, radius: 0.0123 }], outlets: [{ x: 0.0113, y: 0.1707, radius: 0.0103 }] }]);
		run(pumped, 240);
		const flow = pumped.pipes.read(), into = flow.ports[0].passed.reduce((a, b) => a + b, 0), out = flow.ports[1].passed.reduce((a, b) => a + b, 0);
		check('a pump takes the liquid in on one side of the dotted line and lets it out on the other: every particle is in the box or in the pipe',
			Math.abs(flow.ports[0].x - 0.1913) < 1e-12 && Math.abs(flow.ports[1].x - 0.0113) < 1e-12 && into > 800 && out > 700 && pumped.state.n + flow.pipes[0].held === before && into - out === flow.pipes[0].held && pumped.ring.rides === false && pumped.stats.unconverged === 0,
			`mouths at 191.3 and 11.3 mm, 20 mm apart across the line: ${into} particles in and ${out} out in 2 s, ${flow.pipes[0].held} in the pipe, ${pumped.state.n} of ${before} in the box; ${pumped.ring.hops} turn(s) of the grid`);
	}
	{
		// Where things leave the seam no column to lie in, the nets show: a river bed of fixed stones all along the box, and a block
		// afloat. The block stops a cell from the grid's seam, the water goes on. When the stones go, the block goes round.
		const simulation = solver.createSimulation({ ...PANES, liquids: ['water'], fill: 0.5, ring: true, ringRides: true });
		const stones = Array.from({ length: 13 }, (_, k) => ({ shape: 'box', width: 0.0113, height: 0.0113, x: 0.0077 + k * (SIZE / 13), y: 0.0063, fixed: true }));
		const float = { shape: 'box', width: 0.021, height: 0.019, x: 0.1013, y: 0.1207, density: 500 };
		simulation.solids.set([...stones, float]);
		const n = simulation.state.n, pull = tilted(6);
		let crowded = 0;
		for (let u = 0; u < 300; u += 1) { simulation.update(pull); if (simulation.ring.crowded) crowded += 1; }
		const held = simulation.solids.read().blocks[13], stream = streamOf(simulation), seam = simulation.ring.offset;
		// (The block's right side lies against the net, a cell before the seam, by the film a block keeps to a wall.)
		const gap = turn(seam - held.x) - 0.0105, hops = simulation.ring.hops;
		simulation.solids.set([{ ...float, x: held.x, y: held.y }]);
		const was = { x: held.x, laps: 0 };
		for (let u = 0; u < 240; u += 1) { simulation.update(pull); lapsOn(simulation, was); }
		check('where things leave the seam no column, they stop a cell from it and the liquid goes on; when the things go, the block goes round again',
			crowded === 300 && hops === 0 && gap > H && gap < H + 0.0008 && Math.abs(held.vx) < 0.05 && stream > 0.5 && !simulation.ring.crowded && was.laps > 3 && simulation.ring.hops >= 1 && simulation.state.n === n && simulation.stats.unconverged === 0,
			`13 fixed stones on the floor and a block afloat, 2.5 s at 6 degrees: the block rests ${(1000 * gap).toFixed(2)} mm before the seam (a cell is 5 mm) at ${held.vx.toFixed(3)} m/s, the water runs at ${stream.toFixed(2)} m/s; 2 s after the stones went, the block has gone ${was.laps.toFixed(1)} times round`);
	}
	{
		// The grid rides while nothing holds it to the box. A finger's pull on a block holds it; a quarter of a second after the block is
		// let go, it rides again. Nothing is felt in the box: the water runs as fast before and after.
		const simulation = solver.createSimulation({ ...PANES, liquids: ['water'], fill: 0.6, ring: true, ringRides: true });
		simulation.solids.set([{ shape: 'box', width: 0.031, height: 0.029, x: 0.1013, y: 0.1307, density: 500 }]);
		const pull = tilted(5), rides = [], streams = [];
		const go = (updates) => { for (let u = 0; u < updates; u += 1) simulation.update(pull); rides.push(simulation.ring.rides); streams.push(streamOf(simulation)); };
		go(60);
		const at = simulation.solids.read().blocks[0];
		simulation.solids.pull(0, { x: at.x, y: at.y });
		go(1); go(59);
		simulation.solids.pull(0, null);
		go(1); go(20); go(20);
		const jolt = Math.abs(streams[1] - streams[0]), again = Math.abs(streams[4] - streams[3]) / 20;
		check('the grid rides while nothing holds it to the box: a pull on a block holds it, and it rides again a quarter of a second after the block is let go; the water feels none of it',
			rides.join() === 'true,false,false,false,false,true' && jolt < 0.02 && again < 0.01 && simulation.stats.unconverged === 0,
			`riding ${rides.join(', ')} (before the pull, an update into it, at its end, an update after, 0.17 s after, 0.33 s after); the water at ${streams[0].toFixed(3)} m/s before the pull and ${streams[1].toFixed(3)} an update into it`);
		// A pull is the short way round: a block near the right edge, pulled to a place near the left edge, goes there past the dotted line.
		const short = solver.createSimulation({ ...PANES, liquids: ['water'], fill: 0.6, ring: true });
		short.solids.set([{ shape: 'box', width: 0.021, height: 0.019, x: 0.1813, y: 0.1307, density: 500 }]);
		short.solids.pull(0, { x: 0.0213, y: 0.1307 });
		const went = { x: 0.1813, laps: 0 };
		for (let u = 0; u < 60; u += 1) { short.update(down); lapsOn(short, went); }
		const there = short.solids.read().blocks[0];
		check('a pull takes a block the short way round: to a place 40 mm off past the dotted line, not 160 mm back through the box',
			went.laps > 0.15 && went.laps < 0.25 && Math.abs(near(there.x - 0.0213)) < 0.006, `pulled from 181.3 mm to 21.3 mm: after 0.5 s the block is at ${(1000 * there.x).toFixed(1)} mm, having gone ${(1000 * SIZE * went.laps).toFixed(1)} mm to the right`);
	}
	{
		// The handle takes and gives the box's places for things, wherever the grid has gone: its own places are those less `ring.offset`.
		const simulation = solver.createSimulation({ ...PANES, liquids: ['water'], fill: 0.5, ring: true, ringRides: true });
		run(simulation, 150, tilted(6));
		const speed = simulation.ring.speed, gone = simulation.ring.offset;
		simulation.solids.add({ shape: 'box', width: 0.021, height: 0.019, x: 0.0313, y: 0.1707, density: 700 });
		const first = simulation.solids.read().blocks[0];
		simulation.solids.add({ shape: 'box', width: 0.02 });
		const second = simulation.solids.read().blocks[1];
		// A colour put in a disc across the dotted line: the particles that carry it are the ones within the disc, in the box.
		const count = simulation.solutes.set('cyan', 1, { x: 0.003, y: 0.04, radius: 0.02 }), s = simulation.state;
		let within = 0;
		for (let p = 0; p < s.n; p += 1) if (Math.hypot(near(along(simulation, p) - 0.003), s.y[p] - 0.04) <= 0.02) within += 1;
		const piped = solver.createSimulation({ ...PANES, liquids: ['water'], fill: 0.5, ring: true });
		piped.solids.set([{ shape: 'box', width: 0.011, height: 0.021, x: 0.0113, y: 0.1707, fixed: true }]);
		const turned = piped.ring.offset;
		piped.pipes.set([{ flow: 0.001, capacity: 0.0005, inlets: [{ x: 0.0713, y: 0.03, radius: 0.01 }], outlets: [{ x: 0.1313, y: 0.03, radius: 0.01 }] }]);
		const ports = piped.pipes.read().ports, post = piped.solids.read().blocks[0];
		// (A wheel put nowhere stands in the middle of the box, on a grid that has ridden some way.)
		const wheeled = solver.createSimulation({ ...PANES, liquids: ['water'], fill: 0.5, ring: true, ringRides: true });
		run(wheeled, 100, tilted(6));
		wheeled.wheel.set({ radius: 0.03, thickness: 0.008, paddles: 6 });
		check('the handle takes and gives the box\'s places for things wherever the grid has gone: a block, a block and a wheel put nowhere, ports, a colour\'s place; a block starts at rest in the box',
			gone !== 0 && speed > 0.3 && Math.abs(first.x - 0.0313) < 1e-12 && Math.abs(first.vx) < 1e-12 && Math.abs(second.x - 0.1) < 1e-12 && count === within && within > 50
				&& turned !== 0 && Math.abs(ports[0].x - 0.0713) < 1e-12 && Math.abs(ports[1].x - 0.1313) < 1e-12 && Math.abs(post.x - 0.0113) < 1e-12 && wheeled.ring.offset !== 0 && Math.abs(wheeled.wheel.read().x - 0.1) < 1e-12,
			`the grid ${(1000 * gone).toFixed(1)} mm along and riding at ${speed.toFixed(2)} m/s: a block given at 31.3 mm reads ${(1000 * first.x).toFixed(1)} mm with ${first.vx.toFixed(3)} m/s, one put nowhere ${(1000 * second.x).toFixed(1)} mm; a colour in a disc across the line takes ${count} particles, ${within} lie in it; ports in a grid turned ${(1000 * turned).toFixed(0)} mm read where they were given, a wheel put nowhere in one ${(1000 * wheeled.ring.offset).toFixed(1)} mm along reads ${(1000 * wheeled.wheel.read().x).toFixed(1)} mm`);
	}
	{
		// Joints given afterwards (`join`) to blocks that lie across the grid's seam from each other: the blocks come to lie beside each
		// other and the seam goes elsewhere. Built at four places: the same end. A chain all the way round the box is refused.
		const pair = (cells) => {
			const at = 0.0513 + cells * H;
			const simulation = solver.createSimulation({ ...PANES, ...SHARP, liquids: ['water'], fill: 0.5, ring: true });
			carry(simulation, cells);
			// (A fixed post first, opposite the pair: it leaves the seam between the two blocks.)
			simulation.solids.set([{ shape: 'box', width: 0.011, height: 0.021, x: at + 0.1, y: 0.1707, fixed: true }]);
			simulation.solids.add({ shape: 'box', width: 0.021, height: 0.019, x: at - 0.04, y: 0.1307, density: 700 });
			simulation.solids.add({ shape: 'box', width: 0.021, height: 0.019, x: at + 0.04, y: 0.1307, density: 700 });
			const lying = simulation.solids.read().blocks, between = turn(simulation.ring.offset - lying[1].x) < turn(lying[2].x - lying[1].x);
			simulation.solids.join([{ a: 1, b: 2, x: at, y: 0.1307 }]);
			run(simulation, 36, () => [0.4 * G, -G]);
			const s = simulation.state, n = s.n, x = new Float64Array(n), read = simulation.solids.read();
			for (let p = 0; p < n; p += 1) x[p] = turn(s.x[p] + simulation.ring.offset - cells * H);
			return { x, y: Float64Array.from(s.y.subarray(0, n)), n, things: read.blocks.map((block) => [turn(block.x - cells * H), block.y, Math.atan2(block.sin, block.cos), block.vx, block.vy]), between, off: Math.max(...read.joints.map(({ off }) => off)), span: Math.hypot(near(read.blocks[1].x - read.blocks[2].x), read.blocks[1].y - read.blocks[2].y) };
		};
		const first = pair(0);
		let worst = 0, between = first.between ? 1 : 0, off = first.off;
		for (const cells of [7, 20, 28]) { const other = pair(cells), far = apart(first, other); worst = Math.max(worst, far.particles, 1000 * far.things); if (other.between) between += 1; off = Math.max(off, other.off); }
		let refused = false;
		try {
			const round = solver.createSimulation({ ...PANES, liquids: ['water'], fill: 0.5, ring: true });
			round.solids.set(Array.from({ length: 5 }, (_, k) => ({ shape: 'box', width: 0.021, height: 0.012, x: 0.02 + 0.04 * k, y: 0.15, density: 700 })), Array.from({ length: 4 }, (_, k) => ({ a: k, b: k + 1, x: 0.04 + 0.04 * k, y: 0.15 })));
			round.solids.join([{ a: 4, b: 0, x: 0, y: 0.15 }]);
		} catch (error) { refused = /round the box/.test(error.message); }
		check('a joint given afterwards holds two blocks that lay across the grid\'s seam from each other, the same wherever the pair is built; a chain all the way round the box is refused',
			between >= 3 && worst < 1e-8 && off < 1e-9 && Math.abs(first.span - 0.08) < 0.002 && refused,
			`a pair 80 mm apart, joined in the middle with the seam between them in ${between} of 4 boxes: after 0.3 s within ${worst.toExponential(1)} mm of each other, the pair ${(1000 * first.span).toFixed(2)} mm apart, the joint off by ${(1e9 * off).toExponential(1)} nm at the most`);
	}
	{
		// The grid is turned as things are put in, and everything read is where it was given, at once: a pair held together across the
		// dotted line, its joint, its corners.
		const simulation = solver.createSimulation({ ...PANES, liquids: ['water'], fill: 0.5, ring: true });
		const given = [{ shape: 'box', width: 0.021, height: 0.019, x: 0.1873, y: 0.1307, density: 700 }, { shape: 'box', width: 0.021, height: 0.019, x: 0.0093, y: 0.1307, density: 700 }];
		simulation.solids.set(given, [{ a: 0, b: 1, x: 0.1983, y: 0.1307 }]);
		const read = simulation.solids.read(), offset = simulation.ring.offset;
		let block = 0, corner = 0;
		read.blocks.forEach((b, k) => { block = Math.max(block, Math.abs(near(b.x - given[k].x)), Math.abs(b.y - given[k].y)); const mean = b.corners.reduce((sum, c) => sum + c[0], 0) / b.corners.length; corner = Math.max(corner, Math.abs(mean - b.x)); });
		const joint = Math.hypot(near(read.joints[0].x - 0.1983), read.joints[0].y - 0.1307);
		check('the grid is turned as things are put in, and what is read is at once where it was given: the blocks, their corners beside their middles, a joint between them across the dotted line',
			offset !== 0 && simulation.ring.hops === 1 && block < 1e-12 && corner < 1e-9 && joint < 1e-9 && read.joints.length >= 1,
			`the grid ${(1000 * offset).toFixed(0)} mm along after ${simulation.ring.hops} turn: the blocks off by ${block.toExponential(1)} m, their corners' middle by ${corner.toExponential(1)} m, the joint by ${joint.toExponential(1)} m`);
		// A particle that lay just short of where the grid is turned to stays within the box: the first cell, not one past the last.
		const below = (x) => { const value = new Float64Array([x]), bits = new BigInt64Array(value.buffer); bits[0] -= 1n; return value[0]; };
		const edge = solver.createSimulation({ ...PANES, liquids: ['water'], fill: 0.5, ring: true });
		for (let k = 1; k < 40; k += 1) edge.state.x[k] = below(k * H);
		edge.solids.set([{ shape: 'box', width: 0.021, height: 0.019, x: 0.1913, y: 0.1707, fixed: true }, { shape: 'box', width: 0.051, height: 0.019, x: 0.1203, y: 0.1707, fixed: true }]);
		let outside = 0;
		for (let p = 0; p < edge.state.n; p += 1) if (!(edge.state.x[p] >= 0 && edge.state.x[p] < SIZE)) outside += 1;
		const by = Math.round(edge.ring.offset / H);
		check('a particle that lay a hair short of where the grid is turned to stays within the box', by > 0 && by <= 12 && outside === 0, `the grid turned ${by} cells; ${outside} particles outside`);
	}
	{
		// The grid does not ride with a block near the lid, nor with a strand pinned to the box, though nothing else holds them.
		const under = solver.createSimulation({ ...PANES, liquids: ['water'], fill: 0.5, ring: true, ringRides: true });
		under.solids.set([{ shape: 'box', width: 0.031, height: 0.019, x: 0.1013, y: SIZE - 0.0105, density: 600 }]);
		under.update(down);
		// (Read now: the next box takes the module over, and every handle reads it.)
		const byLid = under.ring.rides;
		const hung = solver.createSimulation({ ...PANES, liquids: ['water'], fill: 0.5, ring: true, ringRides: true });
		const made = hung.solids.strand({ points: [[0.0513, 0.1507], [0.0813, 0.1407], [0.1113, 0.1357]], thickness: 0.0083, density: 1100, pins: [true, false] });
		hung.solids.set(made.blocks, made.joints);
		hung.update(down);
		check('the grid does not ride with a block by the lid, nor with a strand pinned to the box', byLid === false && hung.ring.rides === false, `by the lid: riding ${byLid}; pinned: riding ${hung.ring.rides}`);
	}
	{
		// A block that rides with the river goes on as it went when something holds the grid to the box.
		const simulation = solver.createSimulation({ ...PANES, liquids: ['water'], fill: 0.6, ring: true, ringRides: true });
		simulation.solids.set([{ shape: 'box', width: 0.031, height: 0.029, x: 0.1013, y: 0.1307, density: 500 }]);
		run(simulation, 90, tilted(6));
		const before = simulation.solids.read().blocks[0], rode = simulation.ring.rides;
		simulation.solids.add({ shape: 'box', width: 0.011, height: 0.011, x: turn(before.x + 0.1), y: 0.1807, fixed: true });
		simulation.update(tilted(6));
		const after = simulation.solids.read().blocks[0];
		check('when the grid stops riding, a block that rode with the river goes on in the box as it went',
			rode && !simulation.ring.rides && before.vx > 0.2 && Math.abs(after.vx - before.vx) < 0.05 && simulation.stats.unconverged === 0,
			`the block at ${before.vx.toFixed(3)} m/s while the grid rode, ${after.vx.toFixed(3)} m/s an update after a fixed block was put in far from it (riding: ${simulation.ring.rides})`);
	}
	{
		// A box so crowded that the seam has no column: a block or a wheel given across the line is put within the nets.
		const stones = Array.from({ length: 13 }, (_, k) => ({ shape: 'box', width: 0.0113, height: 0.0113, x: 0.0077 + k * (SIZE / 13), y: 0.0063, fixed: true }));
		const held = solver.createSimulation({ ...PANES, liquids: ['water'], fill: 0.5, ring: true, ringRides: true });
		held.solids.set([...stones, { shape: 'box', width: 0.021, height: 0.019, x: 0.0013, y: 0.1507, density: 700 }]);
		const block = held.solids.read().blocks[13], left = turn(block.x - held.ring.offset) - 0.0105, right = turn(block.x - held.ring.offset) + 0.0105, heldCrowded = held.ring.crowded;
		run(held, 24);
		const heldFailed = held.stats.unconverged;
		// (A wheel does not go with blocks: mouths of a pipe along the box stand in for the stones. A box is made only when the last is done with.)
		const turning = solver.createSimulation({ ...PANES, liquids: ['water'], fill: 0.5, ring: true, ringRides: true });
		const mouth = (x, y) => ({ x, y, radius: 0.0123 });
		turning.pipes.set([{ flow: 0.001, capacity: 0.0005, inlets: [mouth(0.055, 0.03), mouth(0.115, 0.03)], outlets: [mouth(0.085, 0.17), mouth(0.145, 0.17)] }]);
		turning.wheel.set({ x: 0.1983, y: 0.1207, radius: 0.03, thickness: 0.008, paddles: 6, drive: 'free', friction: 0.5, load: 0 });
		const axle = turn(turning.wheel.read().x - turning.ring.offset), turningCrowded = turning.ring.crowded;
		run(turning, 24);
		check('where the seam has no column, a block or a wheel given across the dotted line is put within the nets',
			heldCrowded && turningCrowded && left > H + 0.0005 && right < SIZE - H - 0.0005 && Math.abs(axle - (SIZE - H - Math.hypot(0.03, 0.004) - 0.0025)) < 1e-9 && heldFailed === 0 && turning.stats.unconverged === 0,
			`a block 21 mm wide given at 1.3 mm among 13 fixed stones lies from ${(1000 * left).toFixed(1)} to ${(1000 * right).toFixed(1)} mm from the seam; a wheel of 30 mm given at 198.3 mm among four mouths has its axle ${(1000 * axle).toFixed(1)} mm from it`);
	}
	{
		// Boxes with things under pulls picked at random: blocks light and heavy, free, fixed and jointed, a wheel, a pump; one to three liquids.
		let seedValue = 20261231;
		const random = () => ((seedValue = (Math.imul(seedValue, 1664525) + 1013904223) >>> 0) / 4294967296);
		const sets = [['water'], ['oil', 'water'], ['oil', 'water', 'syrup'], ['water', 'syrup']];
		let failed = 0, unconverged = 0, lost = 0, astray = 0, wild = 0, out = 0, steps = 0, hops = 0, rode = 0, stayed = 0;
		const kinds = [];
		for (let box = 0; box < 10; box += 1) {
			const liquids = sets[box % sets.length], tilt = (random() - 0.5) * 0.8, sideways = random() < 0.4 ? random() : 0, hertz = 0.5 + 3 * random();
			const pull = (time) => { const turned = tilt * Math.min(1, time); return [G * (Math.sin(turned) + sideways * Math.sin(2 * Math.PI * hertz * time)), -G * Math.cos(turned)]; };
			const simulation = solver.createSimulation({ ...PANES, liquids, fill: 0.35 + 0.4 * random(), ring: true, ringRides: box % 3 !== 2 });
			const n = simulation.state.n, kind = box % 5;
			let inPipe = 0;
			try {
				if (kind === 3) simulation.wheel.set({ x: SIZE * random(), y: 0.06 + 0.06 * random(), radius: 0.025 + 0.015 * random(), thickness: random() < 0.5 ? 0.004 : 0.008, paddles: 4 + 2 * Math.floor(3 * random()), drive: 'free', friction: 0.5, load: 0 });
				else {
					// (Each block in a stretch of the box of its own, so that none starts on another.)
					const many = 1 + Math.floor(4 * random()), slot = SIZE / many, from = SIZE * random();
					const blocks = Array.from({ length: many }, (_, k) => { const turned = 2 * Math.PI * random(); return { shape: random() < 0.3 ? 'disc' : 'box', radius: 0.009 + 0.008 * random(), width: Math.min(0.045, slot * (0.3 + 0.3 * random())), height: 0.012 + 0.012 * random(), x: from + slot * (k + 0.5), y: 0.03 + 0.14 * random(), density: random() < 0.4 ? 2000 : 300 + 600 * random(), direction: [Math.cos(turned), Math.sin(turned)], fixed: kind === 2 && random() < 0.4 }; });
					simulation.solids.set(blocks, kind === 1 && blocks.length > 1 ? [{ a: 0, b: 1, x: blocks[0].x, y: blocks[0].y }] : undefined);
				}
				if (kind === 4) simulation.pipes.set([{ flow: 0.001 + 0.003 * random(), capacity: 0.0005, inlets: [{ x: SIZE * random(), y: 0.02 + 0.04 * random(), radius: 0.008 + 0.006 * random() }], outlets: [{ x: SIZE * random(), y: 0.1 + 0.08 * random(), radius: 0.008 + 0.004 * random() }] }]);
				for (let u = 0; u < 240; u += 1) { steps = Math.max(steps, simulation.update(pull)); if (simulation.ring.rides) rode += 1; else stayed += 1; }
				inPipe = simulation.pipes.read().pipes.reduce((sum, pipe) => sum + pipe.held, 0);
			} catch (error) { failed += 1; kinds.push(`box ${box}: ${error.message}`); continue; }
			const s = simulation.state, read = simulation.solids.read();
			for (let p = 0; p < s.n; p += 1) { if (!(s.x[p] >= 0 && s.x[p] < SIZE && s.y[p] > 0 && s.y[p] < SIZE)) astray += 1; if (s.vx[p] ** 2 + s.vy[p] ** 2 > 400) wild += 1; }
			if (read) for (const block of read.blocks) for (const corner of block.corners) if (!(corner[1] > 0 && corner[1] < SIZE && Number.isFinite(corner[0]))) out += 1;
			unconverged += simulation.stats.unconverged; lost += n - s.n - inPipe; hops += simulation.ring.hops;
		}
		check('boxes with a seam and things in them under pulls picked at random: none fails, none loses a particle or lets one out, no block leaves the box, every step converges',
			failed === 0 && unconverged === 0 && lost === 0 && astray === 0 && wild === 0 && out === 0 && hops > 20 && rode > 200 && stayed > 200,
			`10 boxes, 2 s each: failed ${failed}${kinds.length > 0 ? ` (${kinds.join('; ')})` : ''}, unconverged ${unconverged}, lost ${lost}, out of the box ${astray}, over 20 m/s ${wild}, corners out ${out}; ${hops} turns of the grid, ${rode} updates riding and ${stayed} staying, ${steps} steps an update at the most`);
	}
	{
		// A box takes nothing of the box before it: with things, in a chain in one module against each alone in a module of its own.
		const hashOf = (simulation) => {
			const s = simulation.state, read = simulation.solids.read(), turning = simulation.wheel.read();
			const values = [...s.x.subarray(0, s.n), ...s.y.subarray(0, s.n), ...s.vx.subarray(0, s.n), ...s.vy.subarray(0, s.n), simulation.ring.offset, simulation.ring.hops, ...(read ? read.blocks.flatMap((block) => [block.x, block.y, block.sin]) : []), ...(turning ? [turning.x, turning.turned] : [])];
			const bytes = new Uint8Array(new Float64Array(values).buffer);
			let hash = 2166136261;
			for (let k = 0; k < bytes.length; k += 1) hash = Math.imul(hash ^ bytes[k], 16777619) >>> 0;
			return hash;
		};
		const three = { ...PANES, liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.6 };
		const boxes = {
			walls: (of) => { const simulation = of.createSimulation(three); simulation.solids.set([{ shape: 'box', width: 0.03, height: 0.02, x: 0.05, y: 0.15, density: 700 }]); run(simulation, 90, (time) => [2 * G * Math.sin(4 * Math.PI * time), -G]); return hashOf(simulation); },
			blocks: (of) => { const simulation = of.createSimulation({ ...three, ring: true, ringRides: true }); simulation.solids.set([{ shape: 'box', width: 0.03, height: 0.02, x: 0.19, y: 0.15, density: 700 }, { shape: 'disc', radius: 0.012, x: 0.07, y: 0.16, density: 2000 }]); run(simulation, 90, tilted(12)); return hashOf(simulation); },
			wheel: (of) => { const simulation = of.createSimulation({ ...three, ring: true }); simulation.wheel.set({ x: 0.01, y: 0.1, radius: 0.035, thickness: 0.008, paddles: 6 }); run(simulation, 90, tilted(12)); return hashOf(simulation); },
			pump: (of) => { const simulation = of.createSimulation({ ...three, ring: true, ringRides: true }); simulation.pipes.set([{ flow: 0.003, capacity: 0.0005, inlets: [{ x: 0.19, y: 0.03, radius: 0.012 }], outlets: [{ x: 0.02, y: 0.17, radius: 0.01 }] }]); run(simulation, 90, tilted(4)); return hashOf(simulation); },
			crowded: (of) => { const simulation = of.createSimulation({ ...three, ring: true }); simulation.solids.set(Array.from({ length: 13 }, (_, k) => ({ shape: 'box', width: 0.0113, height: 0.0113, x: 0.0077 + k * (SIZE / 13), y: 0.0063, fixed: true }))); run(simulation, 60, tilted(12)); return hashOf(simulation); },
			liquids: (of) => { const simulation = of.createSimulation({ ...three, ring: true, ringRides: true }); run(simulation, 90, tilted(12)); return hashOf(simulation); }
		};
		const chain = await load('./mac-apic.mjs', 'chain-things'), order = ['blocks', 'liquids', 'wheel', 'walls', 'pump', 'blocks', 'crowded', 'liquids', 'walls'], differ = [];
		for (let k = 0; k < order.length; k += 1) {
			const together = boxes[order[k]](chain), alone = boxes[order[k]](await load('./mac-apic.mjs', `alone-things-${k}`));
			if (together !== alone) differ.push(`${order[k]} after ${order[k - 1] ?? 'nothing'}`);
		}
		check('a box with things takes nothing of the box before it: the grid\'s turns, the nets, what holds the grid; the same bits as alone', differ.length === 0,
			differ.length === 0 ? `${order.length} boxes in a chain (${order.join(', ')}), each as in a module of its own` : `differ: ${differ.join('; ')}`);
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
	{
		// The loops of a box with a seam are its own: the helpers hold no seam, and are not given them.
		const options = { ...PAGE, liquids: ['oil', 'water'], fill: 0.6, ring: true, ringRides: true };
		const one = solver.createSimulation(options), many = shared.createSimulation(options);
		many.threads.use(wanted, true);
		const at = firstDifference(one, many, (time) => [G * (0.2 + Math.sin(2 * Math.PI * 2 * time)), -G], 180);
		many.threads.use(0, false);
		// (Record 91: and with blocks in it, which hold the grid at times and turn it.)
		const things = { ...PAGE, paneViscosity: 0.4, liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.6, ring: true, ringRides: true };
		const blocks = [{ shape: 'box', width: 0.031, height: 0.021, x: 0.1913, y: 0.1507, density: 700, direction: [0.9, 0.3] }, { shape: 'disc', radius: 0.012, x: 0.0713, y: 0.1607, density: 2000 }];
		const alone = solver.createSimulation(things); alone.solids.set(blocks);
		const helped = shared.createSimulation(things); helped.solids.set(blocks);
		helped.threads.use(wanted, true);
		const thingsAt = firstDifference(alone, helped, (time) => [G * (0.2 + 0.5 * Math.sin(2 * Math.PI * time)), -G], 180);
		helped.threads.use(0, false);
		const lie = (simulation) => simulation.solids.read().blocks.map(({ x, y, sin }) => `${x},${y},${sin}`).join();
		check(`with ${wanted} helper(s), the same bits as one thread: a box with a seam and blocks in it`, thingsAt < 0 && lie(alone) === lie(helped) && alone.ring.hops === helped.ring.hops && alone.ring.hops > 0, thingsAt < 0 ? `${alone.ring.hops} turns of the grid in 1.5 s` : `differ at update ${thingsAt}`);
		check(`with ${wanted} helper(s), the same bits as one thread: a box with a seam, tilted and shaken`, at < 0 && many.ring.gone === one.ring.gone, at < 0 ? `the grid has gone ${one.ring.gone.toFixed(3)} m` : `differs at update ${at}`);
	}
	for (const worker of workers) await worker.terminate();
} else console.log('skip helper threads: no SharedArrayBuffer here');

console.log(failures === 0 ? 'all checks passed' : `${failures} checks FAILED`);
process.exit(failures === 0 ? 0 : 1);
