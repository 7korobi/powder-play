// Checks the prototype (mac-apic.mjs) for the liquids themselves: stirred liquids that come back to layers, a thick liquid that lets go of
// the lid, and water that comes to rest without rubbing on anything (ledger record 83); and soap, with which oil and water stay mixed
// (ledger record 89); and the panes, which rub every liquid the harder the thicker it is (ledger record 90). The sections go on from the
// numbers of check-solver.mjs, check-matter.mjs, check-bag.mjs, check-gas.mjs and check-ring.mjs, which check the rest of the solver.
// Run it after changing the solver:
//
//   node scripts/implicit-pressure/check-liquid.mjs
//
// (check-viewer.mjs checks the page's engine on top of the three.)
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
// The wheel where the page puts one: under the outlet of `pipe()`, a little to the left (record 25).
const WHEEL = { x: 0.13, y: 0.128, radius: 0.03 };

// 27. Liquids that were stirred come back to layers (record 83). Measured, not made: the slip (`driftSeconds`) has let drops too small
// for the grid rise and sink since record 15, and nothing stays mixed. Two things did not come right by themselves, and each has an option
// that is off as it was: `viscosityWithPull` (the pull of the step is reckoned together with the viscosity: a thick liquid lets go of the
// lid) and `volumeCalm` (the correction of the volume feeds no swing: water comes to rest without rubbing on anything).
{
	const run = (simulation, updates, pull = down) => { let most = 0; for (let update = 0; update < updates; update += 1) most = Math.max(most, simulation.update(pull)); return most; };
	const CALM = { paneFriction: 0.5, surfaceLeast: 0.000001, solidsSkin: false };
	const WIDTH = 0.2;
	/**
	 * Where the kinds would lie in layers (the heaviest lowest, each as thick as its particles fill), and against that: the share of each
	 * kind within 2.5 mm of its band, how many particles lie more than 7.5 mm outside theirs, and how many each 5 mm row of cells holds.
	 */
	const layers = (simulation) => {
		const s = simulation.state, kinds = simulation.kinds, count = kinds.map(() => 0);
		for (let p = 0; p < s.n; p += 1) count[s.kind[p]] += 1;
		const order = kinds.map((kind, k) => k).filter((k) => count[k] > 0).sort((a, b) => kinds[b].density - kinds[a].density), band = [];
		let floor = 0;
		for (const k of order) { const thick = count[k] * AREA / WIDTH; band[k] = [floor, floor + thick]; floor += thick; }
		const home = kinds.map(() => 0), rows = new Array(Math.round(floor / 0.005)).fill(0);
		let deep = 0, high = 0;
		for (let p = 0; p < s.n; p += 1) {
			const k = s.kind[p], y = s.y[p];
			if (y >= band[k][0] - 0.0025 && y <= band[k][1] + 0.0025) home[k] += 1;
			if (y < band[k][0] - 0.0075 || y > band[k][1] + 0.0075) deep += 1;
			if (y > floor + 0.03) high += 1;
			const row = Math.floor(y / 0.005); if (row < rows.length) rows[row] += 1;
		}
		const inner = rows.slice(0, rows.length - 1);
		return { least: Math.min(...order.map((k) => home[k] / count[k])), deep, high, thinnest: Math.min(...inner), fullest: Math.max(...inner), speed: speeds(simulation).rms };
	};
	const said = (found) => `${(100 * found.least).toFixed(1)}% of the kind that is least at home, ${found.deep} particles deep in another's band, rows of ${found.thinnest} to ${found.fullest} (160 is even), ${found.speed.toFixed(1)} mm/s`;
	{
		// Oil and water, shaken hard for six seconds (2 g at 0.8 Hz: a third of the oil is left in its band), then left for twelve.
		const simulation = solver.createSimulation({ liquids: ['oil', 'water'], arrangement: 'layered', fill: 0.6, ...CALM });
		const most = run(simulation, 720, shake(2, 0.8)), stirred = layers(simulation);
		run(simulation, 1440);
		const found = layers(simulation);
		check('oil and water that were shaken hard are back in two layers twelve seconds later, evenly filled', stirred.least < 0.5 && stirred.deep > 1000 && found.least > 0.995 && found.deep === 0 && found.thinnest >= 148 && found.fullest <= 172 && most <= 6 && simulation.stats.unconverged === 0, `${said(found)}; when the shaking stopped: ${said(stirred)}`);
	}
	{
		// Three liquids; the box is turned over for two seconds and back, then left for five. Syrup that came to lie on the lid hung there
		// for ever as it was: the viscosity ran after gravity's pull of the step, and where the lid holds a thick liquid it took the pull back whole.
		const turned = (options) => {
			const simulation = solver.createSimulation({ liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.6, ...CALM, ...options });
			run(simulation, 300, (time) => (time < 2 ? [0, G] : [0, -G]));
			run(simulation, 600);
			return { ...layers(simulation), unconverged: simulation.stats.unconverged };
		};
		const was = turned({}), now = turned({ viscosityWithPull: true });
		check('syrup lets go of the lid when the box is turned back; as it was it hung there', was.high >= 10 && was.least < 0.995 && now.high === 0 && now.deep === 0 && now.least > 0.995 && now.unconverged === 0, `five seconds after: ${said(now)}; as it was ${was.high} particles stayed at the lid`);
	}
	{
		// Where the box's edge is not the wall (the round wall, a bag), the edge carries the pull like any face, so that the pull strains
		// nothing: thick liquids at rest stay at rest. (With the pull on the edge's faces and not on the others, they turned at 5 mm/s.)
		const round = solver.createSimulation({ shape: 'circle', viscosityWithPull: true });
		run(round, 480);
		const still = speeds(round);
		check('with `viscosityWithPull` three liquids at rest in the round wall stay at rest', still.rms < 2 && still.fastest < 15 && round.stats.unconverged === 0, `rms ${still.rms.toFixed(2)} mm/s, fastest ${still.fastest.toFixed(0)} mm/s after 4 s`);
		// The same with a bag: syrup in a bag that lies on the floor comes to rest. And the rates that the edge's faces were given for the
		// stages are zero again after the step: no stage sets them, and a step without the pull (the bag taken out) must find them so.
		const bagged = solver.createSimulation({ liquids: ['syrup'], fill: 0, viscosityWithPull: true });
		bagged.bag.set({ x: 0.1, y: 0.04, radius: 0.03, tension: 10, stiffness: 40 });
		run(bagged, 480);
		const { U, V } = bagged.inner, lying = speeds(bagged);
		let left = 0, carried = 0;
		for (let j = 0; j < 40; j += 1) left = Math.max(left, Math.abs(U.rate[j * 41]), Math.abs(U.rate[j * 41 + 40]));
		for (let i = 0; i < 40; i += 1) { left = Math.max(left, Math.abs(V.rate[i]), Math.abs(V.rate[1600 + i])); if (V.volume[i] > 0) carried += 1; }
		check('with `viscosityWithPull` syrup in a bag on the floor comes to rest, and the edge\'s rates are zero after the step', lying.rms < 5 && carried > 4 && left === 0 && bagged.stats.unconverged === 0, `rms ${lying.rms.toFixed(2)} mm/s after 4 s; ${carried} faces of the floor carry liquid`);
	}
	{
		// Without anything thick in the box, and without a pull, the option has nothing to do: the same bits.
		const after = (options, pull, updates) => { const simulation = solver.createSimulation(options); run(simulation, updates, pull); const s = simulation.state; return [s.x, s.y, s.vx, s.vy].map((values) => Float64Array.from(values.subarray(0, s.n))); };
		const alike = (one, other) => one.every((values, k) => values.length === other[k].length && values.every((value, p) => value === other[k][p]));
		const water = { liquids: ['water'], fill: 0.5 }, three = { liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.6 };
		check('water alone computes the same with `viscosityWithPull`; three liquids do not', alike(after(water, shake(0.5, 2), 120), after({ ...water, viscosityWithPull: true }, shake(0.5, 2), 120)) && !alike(after(three, shake(0.5, 2), 60), after({ ...three, viscosityWithPull: true }, shake(0.5, 2), 60)));
		check('`volumeCalm` changes nothing where the volume is not corrected', alike(after({ ...water, volumeSeconds: 0 }, shake(0.5, 2), 120), after({ ...water, volumeSeconds: 0, volumeCalm: true }, shake(0.5, 2), 120)) && !alike(after(water, shake(0.5, 2), 120), after({ ...water, volumeCalm: true }, shake(0.5, 2), 120)));
	}
	{
		// Water alone, its surface tilted at the start, and nothing that rubs. As it was the sway holds at a millimetre (section 25 of
		// check-solver.mjs). With the correction that feeds no swing, and the surface where it is, it dies within a minute.
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.5, tilt: 0.0025, surfaceLeast: 0.000001, volumeCalm: true });
		const middle = () => { const s = simulation.state; let sum = 0; for (let p = 0; p < s.n; p += 1) sum += s.x[p]; return sum / s.n; };
		const sway = () => { let low = Infinity, high = -Infinity; for (let update = 0; update < 120; update += 1) { simulation.update(down); const x = middle(); if (x < low) low = x; if (x > high) high = x; } return 0.5 * (high - low); };
		const first = sway();
		run(simulation, 48 * 120);
		const last = sway(), height = (() => { const s = simulation.state; let sum = 0; for (let p = 0; p < s.n; p += 1) sum += s.y[p]; return sum / s.n; })();
		check('water alone comes to rest without rubbing on anything: the correction of the volume feeds no swing', first > 0.0008 && last < 0.0002 && Math.abs(height - 0.05) < 0.0003 && simulation.stats.unconverged === 0, `the middle swings ${(first * 1000).toFixed(2)} mm to each side in the first second, ${(last * 1000).toFixed(3)} mm in the fiftieth; it stands ${(height * 1000).toFixed(2)} mm high (50)`);
	}
	{
		// What the filter leaves alone. Cells of sand keep what they ask: a bank of sand beside water slides down to a slope and stands
		// (with the sand's asks lessened too, it ran out flat: 48 mm at the wall, 52 mm at the far side).
		const bank = solver.createSimulation({ liquids: ['sand', 'water'], arrangement: 'columns', fill: 0.5, volumeCalm: true });
		run(bank, 480);
		const s = bank.state, heights = new Array(20).fill(0);
		for (let p = 0; p < s.n; p += 1) if (s.density[p] === 1800) { const k = Math.min(19, Math.floor(s.x[p] / 0.01)); if (s.y[p] > heights[k]) heights[k] = s.y[p]; }
		check('with `volumeCalm` a bank of sand beside water still slides down to a slope and stands', heights[0] < 0.09 && heights[0] > 0.05 && heights[14] > 0.015 && heights[14] < heights[0] - 0.015 && bank.stats.unconverged === 0, `after 4 s ${(heights[0] * 1000).toFixed(0)} mm at the wall, ${(heights[14] * 1000).toFixed(0)} mm at 145 mm`);
	}
	{
		// The air of a sealed box lifts every pressure at once, which is no swing: a sealed box with a wheel half in its still water
		// keeps the atmosphere's pressure. (With the pressures taken as they are, the air ended 1.8 kPa over it and the wheel turned.)
		const sealed = solver.createSimulation({ liquids: ['water'], arrangement: 'layered', fill: 0.7, atmosphere: 101325, sealed: true, volumeCalm: true });
		sealed.wheel.set({ x: 0.1, y: 0.14, paddles: 8 });
		run(sealed, 240);
		const air = sealed.bodies.read().list.filter((body) => !body.outside).sort((a, b) => b.cells - a.cells)[0], turned = sealed.wheel.read().turned;
		check('with `volumeCalm` a sealed box at rest keeps the atmosphere\'s pressure', air !== undefined && Math.abs(air.pressure) < 200 && Math.abs(turned) < 0.1 && sealed.stats.unconverged === 0, `the air is ${air ? air.pressure.toFixed(0) : '?'} Pa from it after 2 s; the wheel turned ${turned.toFixed(3)} rad`);
	}
	{
		// What the filter knows of the pressures goes when a bag is put in: a bag put in after another computes as one put in a fresh box.
		const spec = { x: 0.06, y: 0.05, radius: 0.03, tension: 10, stiffness: 40 }, tilt = () => [0.3 * G, -G], options = { liquids: ['water'], fill: 0, volumeCalm: true };
		const other = await load('./mac-apic.mjs', 'fresh');
		const after = solver.createSimulation(options), fresh = other.createSimulation(options);
		after.bag.set({ ...spec, x: 0.12, friction: 0.5 });
		run(after, 60, tilt);
		after.bag.set(spec); fresh.bag.set(spec);
		const at = firstDifference(after, fresh, tilt, 120);
		check('with `volumeCalm` a bag put in after another computes as one put in a fresh box', at < 0, at < 0 ? '' : `differs at update ${at}`);
	}
}

// 32. Soap: an emulsion (record 89). `soap` is one of the things dissolved (in water and syrup; `solutes.set('soap', ...)`). Where a cell's
// liquid holds a fiftieth of a measure of it and oil lies within two cells, the oil and that liquid no longer slip apart (`driftSeconds`
// does nothing to them there), and the cells in which the two are stirred through one another take the pressure's push as one liquid
// of the weight that all such liquid of the box has together. So oil and water that were stirred with soap stay as mixed as they were
// stirred. What was not stirred is weighed as it is: oil that lies on soapy water is as still as without soap. Without soap nothing
// of this runs.
{
	const run = (simulation, updates, pull = down) => { let most = 0; for (let update = 0; update < updates; update += 1) most = Math.max(most, simulation.update(pull)); return most; };
	const PAGE = { paneFriction: 0.5, surfaceLeast: 0.000001, solidsSkin: false, viscosityWithPull: true, volumeCalm: true };
	const hard = (seconds) => (time) => (time < seconds ? [3 * G * Math.sin(2 * Math.PI * 3 * time), -G] : [0, -G]);
	const box = (soap, liquids = ['oil', 'water'], more = {}) => { const simulation = solver.createSimulation({ liquids, arrangement: 'layered', fill: 0.6, ...PAGE, ...more }); if (soap > 0) simulation.solutes.set('soap', soap); return simulation; };
	/** The least and the most of a kind's share of the particles, over the bands of 10 mm that hold twenty particles or more. */
	const spread = (simulation, name = 'oil') => {
		const s = simulation.state, k = simulation.kinds.findIndex((kind) => kind.name === name), bands = Array.from({ length: 20 }, () => [0, 0]);
		for (let p = 0; p < s.n; p += 1) { const band = Math.min(19, Math.floor(s.y[p] / 0.01)); bands[band][0] += 1; if (s.kind[p] === k) bands[band][1] += 1; }
		const shares = bands.filter(([all]) => all >= 20).map(([all, mine]) => mine / all);
		return [Math.min(...shares), Math.max(...shares)];
	};
	const told = ([least, most]) => `${(100 * least).toFixed(0)} to ${(100 * most).toFixed(0)}%`;
	{
		// What soap is: dissolved in the water, not in the oil, and neither made nor lost.
		const simulation = box(0);
		const s = simulation.state, water = simulation.kinds.findIndex((kind) => kind.name === 'water');
		let waters = 0; for (let p = 0; p < s.n; p += 1) if (s.kind[p] === water) waters += 1;
		const put = simulation.solutes.set('soap', 0.1), first = simulation.solutes.read().soap;
		run(simulation, 240, hard(2));
		const after = simulation.solutes.read().soap, soap = simulation.solutes.values('soap');
		let inOil = 0; for (let p = 0; p < s.n; p += 1) if (s.kind[p] !== water && soap[p] !== 0) inOil += 1;
		check('soap is one of the things dissolved: in the water, not in the oil, and it stays what it was', simulation.solutes.names.includes('soap') && put === waters && Math.abs(first.total - 0.1 * waters) < 1e-9 && Math.abs(after.total - first.total) < 1e-9 && after.least > 0.0999 && after.most < 0.1001 && inOil === 0,
			`${put} particles of water took it; ${first.total.toFixed(2)} measures at first, ${after.total.toFixed(2)} after 2 s of shaking`);
	}
	{
		// Shaken hard for 4 s: with soap the two stay mixed, without they are back in layers.
		const plain = box(0);
		run(plain, 1920, hard(4));
		const apart = spread(plain);
		const soapy = box(0.1);
		const steps = run(soapy, 1920, hard(4));
		const mixed = spread(soapy), speed = speeds(soapy).rms;
		check('oil and water shaken hard are back in layers twelve seconds later; with soap in the water they stay mixed', apart[0] < 0.02 && apart[1] > 0.98 && mixed[0] > 0.35 && mixed[1] < 0.65 && plain.stats.unconverged === 0 && soapy.stats.unconverged === 0,
			`the oil's share of each 10 mm of height: ${told(apart)} without soap, ${told(mixed)} with; ${steps} steps an update at most`);
		run(soapy, 3360, down);
		const later = spread(soapy), calm = speeds(soapy).rms;
		check('…and a further 28 s later the emulsion is as it was, and at rest', later[0] > 0.35 && later[1] < 0.65 && calm < 1 && soapy.stats.unconverged === 0, `${told(later)}; ${calm.toFixed(2)} mm/s (${speed.toFixed(1)} twelve seconds after the shaking)`);
		// The soap taken out: they come apart.
		soapy.solutes.set('soap', 0);
		run(soapy, 1200, down);
		const parted = spread(soapy);
		check('…and with the soap taken out, it comes apart in ten seconds', parted[0] < 0.02 && parted[1] > 0.98, told(parted));
	}
	{
		// Half of what holds: not held.
		const simulation = box(0.01);
		run(simulation, 2880, hard(4));
		const found = spread(simulation);
		check('with half the soap that holds, oil and water come apart (twenty seconds after the shaking)', found[0] < 0.05 && found[1] > 0.95, told(found));
	}
	{
		// At rest soap stirs nothing.
		const simulation = box(0.1);
		run(simulation, 1200, down);
		const found = spread(simulation), speed = speeds(simulation).rms;
		check('oil over soapy water that is left alone stays in its layers, at rest', found[0] === 0 && found[1] === 1 && speed < 0.05, `${told(found)}, ${speed.toFixed(3)} mm/s after 10 s`);
	}
	{
		// Three liquids: the three stay mixed (over what syrup had sunk before it was stirred in). Water and syrup without oil are no business of soap's.
		const three = box(0.1, ['oil', 'water', 'syrup']);
		run(three, 2400, hard(4));
		const oil = spread(three, 'oil'), water = spread(three, 'water');
		const s = three.state, syrup = three.kinds.findIndex((kind) => kind.name === 'syrup');
		let high = 0, all = 0; for (let p = 0; p < s.n; p += 1) if (s.kind[p] === syrup) { all += 1; if (s.y[p] > 0.04) high += 1; }
		check('three liquids shaken with soap: oil, water and a good part of the syrup stay mixed', oil[1] < 0.65 && water[1] < 0.65 && high / all > 0.25 && three.stats.unconverged === 0, `sixteen seconds after: the oil's share ${told(oil)}, the water's ${told(water)}; ${(100 * high / all).toFixed(0)}% of the syrup above 40 mm`);
		const other = await load('./mac-apic.mjs', 'no-soap');
		const options = { liquids: ['water', 'syrup'], arrangement: 'layered', fill: 0.6, ...PAGE };
		const withSoap = solver.createSimulation(options), without = other.createSimulation(options);
		withSoap.solutes.set('soap', 0.1);
		const at = firstDifference(withSoap, without, hard(2), 360);
		check('water and syrup with soap and no oil run the same bits as without soap', at < 0, at < 0 ? '' : `differs at update ${at}`);
	}
	{
		// The emulsion weighs what its liquids weigh together (oil 800, water 998: 899): a block of 880 floats in it, one of 950 sinks.
		const heights = [];
		for (const soap of [0.1, 0]) {
			const simulation = box(soap);
			run(simulation, 720, hard(4));
			simulation.solids.set([{ shape: 'box', x: 0.06, y: 0.16, width: 0.03, height: 0.03, density: 880 }, { shape: 'box', x: 0.14, y: 0.16, width: 0.03, height: 0.03, density: 950 }]);
			run(simulation, 1200, down);
			heights.push([...simulation.solids.read().blocks.map((block) => block.y), simulation.stats.unconverged, ...spread(simulation)]);
		}
		const [inEmulsion, inLayers] = heights;
		check('a block of 880 kg/m3 floats on the emulsion and one of 950 sinks to its floor; in oil over water both lie at the water', inEmulsion[0] > 0.1 && inEmulsion[1] < 0.02 && inLayers[0] > inLayers[1] + 0.005 && inLayers[0] < 0.075 && inLayers[1] > 0.045
			&& inEmulsion[2] === 0 && inLayers[2] === 0 && inEmulsion[3] > 0.3 && inEmulsion[4] < 0.7, `their middles at ${inEmulsion.slice(0, 2).map((y) => (y * 1000).toFixed(1)).join(' and ')} mm in the emulsion, ${inLayers.slice(0, 2).map((y) => (y * 1000).toFixed(1)).join(' and ')} mm in layers`);
	}
	{
		// Gases slip as they did: air blown in at the floor of an emulsion comes up and is gone.
		const simulation = box(0.1, ['oil', 'water'], { air: true });
		run(simulation, 720, hard(4));
		simulation.pipes.set([{ flow: 0.001, capacity: 0.0002, inlets: [{ x: 0.1, y: 0.17, radius: 0.01 }], outlets: [{ x: 0.1, y: 0.02, radius: 0.01 }] }]);
		const air = () => { const s = simulation.state, k = simulation.kinds.findIndex((kind) => kind.name === 'air'); let count = 0; for (let p = 0; p < s.n; p += 1) if (s.kind[p] === k) count += 1; return count; };
		run(simulation, 480, down);
		const blown = air();
		simulation.pipes.set([]);
		run(simulation, 180, down);
		check('air blown into an emulsion comes up through it', blown > 20 && air() === 0 && simulation.stats.unconverged === 0, `${blown} particles of air in it while the pump ran, ${air()} a second and a half after`);
	}
	{
		// Never stirred, in a tilted box: the two liquids' own surface runs through the cells in steps, and every cell on it holds both.
		// They are weighed as without soap. (With one weight for every cell near oil and soap the liquid turned over for good, at 12 to
		// 17 mm/s. With one weight for the cells that hold both, those on the surface too: 1.74 mm/s, and the fastest particle at 23 mm/s.)
		// The pull is the same number at every update: this scene gives the same bits on every machine.
		const lean = () => [G * Math.sin(Math.PI / 9), -G * Math.cos(Math.PI / 9)], still = [];
		for (const soap of [0.1, 0]) {
			const simulation = box(soap);
			run(simulation, 3000, lean);
			let sum = 0, fastest = 0;
			for (let update = 0; update < 600; update += 1) { simulation.update(lean); if (update % 12 === 0) { const now = speeds(simulation); sum += now.rms / 50; fastest = Math.max(fastest, now.fastest); } }
			still.push([sum, fastest, simulation.stats.unconverged]);
		}
		check('oil on soapy water in a box tilted by 20 degrees, never stirred, lies as still as without soap', still[0][0] < 1.3 * still[1][0] + 0.2 && still[0][1] < 1.5 * still[1][1] + 5 && still[0][2] === 0,
			`from the 25th to the 30th second: ${still[0][0].toFixed(2)} mm/s with soap, ${still[1][0].toFixed(2)} without; the fastest particle ${still[0][1].toFixed(0)} and ${still[1][1].toFixed(0)} mm/s`);
	}
	{
		// The same with a wheel's thin blades in three liquids at rest (the scene of check-solver.mjs): fewer cells are near the oil under a blade.
		const still = [];
		for (const soap of [0.1, 0]) {
			const simulation = solver.createSimulation({});
			if (soap > 0) simulation.solutes.set('soap', soap);
			simulation.wheel.set({ x: 0.1, y: 0.14, direction: [1, 0.3], thickness: 0.003 });
			let fastest = 0;
			for (let update = 1; update <= 960; update += 1) { simulation.update(down); if (update > 480 && update % 4 === 0) fastest = Math.max(fastest, speeds(simulation).fastest); }
			still.push([speeds(simulation).rms, fastest]);
		}
		check('three liquids at rest with a wheel\'s thin blades in them are as still with soap as without', still[0][0] < 1.5 * still[1][0] + 0.5 && still[0][1] < 1.5 * still[1][1] + 10,
			`after 8 s ${still[0][0].toFixed(2)} mm/s with soap, ${still[1][0].toFixed(2)} without; the fastest particle from the 4th second on ${still[0][1].toFixed(0)} and ${still[1][1].toFixed(0)} mm/s`);
	}
	{
		// Shaken mildly, the water at the floor is not taken up. The emulsion lies on it, and stays as it is: nothing leaves it at its rim.
		const mild = (time) => (time < 4 ? [G * Math.sin(2 * Math.PI * 2 * time), -G] : [0, -G]);
		const shares = (simulation) => {
			const s = simulation.state, k = simulation.kinds.findIndex((kind) => kind.name === 'oil'), bands = Array.from({ length: 20 }, () => [0, 0]);
			for (let p = 0; p < s.n; p += 1) { const band = Math.min(19, Math.floor(s.y[p] / 0.01)); bands[band][0] += 1; if (s.kind[p] === k) bands[band][1] += 1; }
			return bands.filter(([all]) => all >= 20).map(([all, mine]) => mine / all);
		};
		const simulation = box(0.1);
		run(simulation, 3600, mild);
		const early = shares(simulation);
		run(simulation, 2400, down);
		const late = shares(simulation), calm = speeds(simulation).rms;
		let moved = 0;
		for (let band = 0; band < Math.min(early.length, late.length); band += 1) moved = Math.max(moved, Math.abs(late[band] - early[band]));
		const inIt = late.filter((share) => share > 0.3 && share < 0.8).length;
		check('shaken mildly, an emulsion lies on the water it did not take up, and stays as it is', late[0] < 0.02 && inIt >= 6 && early.length === late.length && moved < 0.08 && calm < 1 && simulation.stats.unconverged === 0,
			`the oil's share by 10 mm of height, 50 s after: ${late.map((share) => (100 * share).toFixed(0)).join(' ')}%; none changed by more than ${(100 * moved).toFixed(1)} points in the last 20 s; ${calm.toFixed(2)} mm/s`);
	}
	{
		// What is warm still rises: a point of heat at the floor of an emulsion warms its top, as it does in water, and nothing boils.
		// (Weighed all alike, the warm liquid stayed at the point: the lowest third 21.9 K and the highest 6.5 K, and the liquid at the point boiled.)
		const simulation = box(0.1);
		run(simulation, 720, hard(4));
		simulation.heat.set([{ x: 0.1, y: 0.01, radius: 0.015, power: 30 }]);
		run(simulation, 2400, down);
		const s = simulation.state, thirds = [[0, 0], [0, 0], [0, 0]];
		let most = 0;
		for (let p = 0; p < s.n; p += 1) { const third = Math.min(2, Math.floor(s.y[p] / 0.04)); thirds[third][0] += 1; thirds[third][1] += s.warmth[p]; most = Math.max(most, s.warmth[p]); }
		const [low, , high] = thirds.map(([count, sum]) => sum / Math.max(1, count)), mixed = spread(simulation);
		check('in an emulsion what is warm rises: a point of heat at its floor warms the top too, and nothing boils', high > 0.7 * low && most < 60 && mixed[0] > 0.25 && mixed[1] < 0.75 && simulation.stats.unconverged === 0,
			`after 20 s the lowest third is ${low.toFixed(1)} K warmer than the room and the highest ${high.toFixed(1)} K, the warmest particle ${most.toFixed(0)} K; the oil's share still ${told(mixed)}`);
	}
	{
		// Soap of no amount, and soap in the box before: nothing of either is left in what a box computes.
		const other = await load('./mac-apic.mjs', 'never-soap'), options = { liquids: ['oil', 'water'], arrangement: 'layered', fill: 0.6, ...PAGE };
		const none = solver.createSimulation(options), bare = other.createSimulation(options);
		none.solutes.set('soap', 0);
		const at = firstDifference(none, bare, hard(2), 300);
		check('soap of no amount in a box changes none of its bits', at < 0, at < 0 ? '' : `differs at update ${at}`);
		// A box with an emulsion runs in `solver` just before: its cells are full of soap. The next box does not find them: a new box
		// clears every array of the cells. (Oil and water side by side: there the slip, which the cells' soap lessens, works from the
		// first update.)
		const before = solver.createSimulation(options);
		before.solutes.set('soap', 0.1);
		run(before, 120, hard(2));
		const side = { ...options, arrangement: 'columns' }, used = solver.createSimulation(side), fresh = other.createSimulation(side);
		used.solutes.set('soap', 0.1); fresh.solutes.set('soap', 0.1);
		const then = firstDifference(used, fresh, hard(2), 300);
		check('a box with soap runs the same bits whatever box its module ran before', then < 0, then < 0 ? '' : `differs at update ${then}`);
		// Everything dissolved taken out: nothing of the soap is left in the cells either. A box that had soap in its water while it
		// lay at rest (which changes none of its bits), had it taken out, was shaken, and was given soap again, computes as a box
		// that gets its first soap then: the step after the soap goes in works with what the cells held last.
		const had = solver.createSimulation(options), never = other.createSimulation(options);
		had.solutes.set('soap', 0.1);
		const atRest = firstDifference(had, never, down, 30);
		had.solutes.clear();
		const shaken = firstDifference(had, never, hard(2), 120);
		had.solutes.set('soap', 0.1); never.solutes.set('soap', 0.1);
		const again = firstDifference(had, never, hard(2), 60);
		check('soap taken out with everything dissolved leaves nothing in the cells: put in again, it works as a box\'s first', atRest < 0 && shaken < 0 && again < 0,
			atRest >= 0 ? `at rest with soap: differs at update ${atRest}` : shaken >= 0 ? `shaken after it was taken out: differs at update ${shaken}` : again >= 0 ? `with soap again: differs at update ${again}` : '');
	}
}

// 34. The panes rub every liquid (record 90; `paneViscosity`). Until then water alone rubbed on them (record 81): a thick liquid came to
// rest by its viscosity. Oil did so slowly, and in a box whose walls are one seam nothing held oil or syrup at all (check-ring.mjs).
// With `paneViscosity` a liquid rubs at paneFriction x (1 + viscosity / paneViscosity); water, which has none here, as it did.
{
	const run = (simulation, updates, pull = down) => { let most = 0; for (let update = 0; update < updates; update += 1) most = Math.max(most, simulation.update(pull)); return most; };
	const PAGE = { paneFriction: 0.5, surfaceLeast: 0.000001, solidsSkin: false, viscosityWithPull: true, volumeCalm: true };
	{
		// Water has no viscosity in this model, and sand does not rub: a box of the two computes what it did.
		const at = [];
		for (const liquids of [['water'], ['water', 'sand']]) {
			const one = await load('./mac-apic.mjs', 'pane-a'), other = await load('./mac-apic.mjs', 'pane-b');
			at.push(firstDifference(one.createSimulation({ ...PAGE, liquids, fill: 0.6 }), other.createSimulation({ ...PAGE, liquids, fill: 0.6, paneViscosity: 0.4 }), shake(1, 2), 120));
		}
		check('`paneViscosity` changes no bit of a box of water, or of water and sand', at.every((update) => update < 0), at.map((update, k) => `${k === 0 ? 'water' : 'water and sand'}: ${update < 0 ? 'the same' : `differs at update ${update}`}`).join('; '));
	}
	{
		// A block of oil let go at a wall sways from side to side for a long time; rubbed by the panes it comes to rest.
		const sway = [];
		for (const paneViscosity of [0, 0.4]) {
			const simulation = solver.createSimulation({ ...PAGE, liquids: ['oil'], scenario: 'column', paneViscosity });
			run(simulation, 768);
			sway.push(speeds(simulation).rms);
		}
		check('a block of oil let go in a box with walls: it sways on for seconds as it was, and comes to rest where the panes rub it', sway[0] > 40 && sway[1] < 10, `after 6.4 s: ${sway[0].toFixed(0)} mm/s as it was, ${sway[1].toFixed(1)} mm/s with paneViscosity 0.4`);
	}
	{
		// Three liquids seeded upside down turn over: the syrup comes down later where the panes hold it, and the layers are the same in the end.
		const heights = [];
		for (const paneViscosity of [0, 0.4]) {
			const simulation = solver.createSimulation({ ...PAGE, liquids: ['oil', 'water', 'syrup'], fill: 0.7, arrangement: 'inverted', paneViscosity }), s = simulation.state;
			const mean = () => { const sum = simulation.kinds.map(() => [0, 0]); for (let p = 0; p < s.n; p += 1) { sum[s.kind[p]][0] += s.y[p]; sum[s.kind[p]][1] += 1; } return Object.fromEntries(simulation.kinds.map((kind, k) => [kind.name, (1000 * sum[k][0]) / sum[k][1]])); };
			run(simulation, 240); const early = mean();
			run(simulation, 480); const late = mean();
			heights.push({ early, late, unconverged: simulation.stats.unconverged });
		}
		const [was, held] = heights;
		check('three liquids seeded upside down turn over into the same layers: the syrup comes down later where the panes hold it',
			held.early.syrup > was.early.syrup + 10 && Math.abs(held.late.syrup - was.late.syrup) < 2 && Math.abs(held.late.oil - was.late.oil) < 2 && held.late.syrup < 30 && held.late.oil > 105 && held.unconverged === 0,
			`the syrup's mean height after 2 s: ${was.early.syrup.toFixed(0)} mm as it was, ${held.early.syrup.toFixed(0)} with paneViscosity 0.4; after 6 s: ${was.late.syrup.toFixed(0)} and ${held.late.syrup.toFixed(0)} (oil ${was.late.oil.toFixed(0)} and ${held.late.oil.toFixed(0)})`);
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
		// Three liquids with the options of record 83 (and those of record 81): what they add runs on the thread that runs the box.
		const options = { liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.6, paneFriction: 0.5, surfaceLeast: 0.000001, solidsSkin: false, viscosityWithPull: true, volumeCalm: true };
		const one = solver.createSimulation(options), many = shared.createSimulation(options);
		many.threads.use(wanted, true);
		const at = firstDifference(one, many, shake(0.5, 2), 180);
		many.threads.use(0, false);
		check(`with ${wanted} helper(s), the same bits as one thread: three liquids with the options of record 83, shake`, at < 0, at < 0 ? '' : `differs at update ${at}`);
	}
	{
		// Oil and water with soap (record 89): the threads are told which kinds the soap holds, and read the cells' marks.
		const options = { liquids: ['oil', 'water'], arrangement: 'layered', fill: 0.6, paneFriction: 0.5, surfaceLeast: 0.000001, solidsSkin: false, viscosityWithPull: true, volumeCalm: true };
		const one = solver.createSimulation(options), many = shared.createSimulation(options);
		one.solutes.set('soap', 0.1); many.solutes.set('soap', 0.1);
		many.threads.use(wanted, true);
		const at = firstDifference(one, many, (time) => [3 * G * Math.sin(2 * Math.PI * 3 * time), -G], 360);
		many.threads.use(0, false);
		const s = many.state, oil = many.kinds.findIndex((kind) => kind.name === 'oil');
		let low = 0, all = 0; for (let p = 0; p < s.n; p += 1) if (s.y[p] < 0.03) { all += 1; if (s.kind[p] === oil) low += 1; }
		check(`with ${wanted} helper(s), the same bits as one thread: oil and water with soap, shaken hard`, at < 0 && low / all > 0.2, at < 0 ? `${(100 * low / all).toFixed(0)}% oil in the lowest 30 mm after 3 s` : `differs at update ${at}`);
	}
	for (const worker of workers) await worker.terminate();
} else console.log('skip helper threads: no SharedArrayBuffer here');

console.log(failures === 0 ? 'all checks passed' : `${failures} checks FAILED`);
process.exit(failures === 0 ? 0 : 1);
