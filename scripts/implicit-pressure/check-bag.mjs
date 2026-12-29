// Checks the prototype (mac-apic.mjs) for bags beyond the one of records 28 to 34: several bags in one box, which lie against one
// another without lying in one another (ledger record 85), blocks beside bags, which hold one another off in the same way (ledger
// record 86), and bags of gas (ledger record 88). The sections go on from the numbers of check-solver.mjs, check-matter.mjs,
// check-liquid.mjs and check-gas.mjs, which check the rest of the solver (one bag among it: sections 8, 9 and 13 of check-solver.mjs).
// Run it after changing the solver:
//
//   node scripts/implicit-pressure/check-bag.mjs
//
// (check-viewer.mjs and check-viewer-2.mjs check the page's engine on top of the four.)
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
/** The update at which two simulations first differ in a bit of their particles, of their bags' nodes or of their blocks, or -1. */
const firstDifference = (one, other, pull, updates) => {
	for (let update = 0; update < updates; update += 1) {
		one.update(pull); other.update(pull);
		if (one.state.n !== other.state.n) return update;
		for (const key of ['x', 'y', 'vx', 'vy', 'cux', 'cuy', 'cvx', 'cvy', 'kind']) {
			const a = one.state[key], b = other.state[key];
			for (let p = 0; p < a.length; p += 1) if (a[p] !== b[p]) return update;
		}
		const mine = one.bags.read(), its = other.bags.read();
		if (mine.length !== its.length) return update;
		for (let k = 0; k < mine.length; k += 1) for (const key of ['x', 'y', 'wx', 'wy']) for (let node = 0; node < mine[k][key].length; node += 1) if (mine[k][key][node] !== its[k][key][node]) return update;
		const blocks = one.solids.read()?.blocks ?? [], others = other.solids.read()?.blocks ?? [];
		if (blocks.length !== others.length) return update;
		for (let k = 0; k < blocks.length; k += 1) for (const key of ['x', 'y', 'cos', 'sin', 'vx', 'vy', 'spin']) if (blocks[k][key] !== others[k][key]) return update;
	}
	return -1;
};
/** The options every box of the page has (records 81 and 83). */
const PAGE = { paneFriction: 0.5, surfaceLeast: 0.000001, solidsSkin: false, viscosityWithPull: true, volumeCalm: true };
const RUBBER = { tension: 10, stiffness: 40 };
const rubber = (list) => list.map((bag) => ({ ...RUBBER, ...bag }));

const run = (simulation, updates, pull = down, each = null) => { let most = 0; for (let update = 0; update < updates; update += 1) { most = Math.max(most, simulation.update(pull)); if (each) each(update); } return most; };
const middle = (bag) => { let x = 0, y = 0; for (let k = 0; k < bag.x.length; k += 1) { x += bag.x[k]; y += bag.y[k]; } return [x / bag.x.length, y / bag.x.length]; };
const around = (bag) => { let sum = 0; for (let k = 0, n = bag.x.length; k < n; k += 1) sum += Math.hypot(bag.x[(k + 1) % n] - bag.x[k], bag.y[(k + 1) % n] - bag.y[k]); return sum; };
/** How far the point lies within the closed line of a bag's nodes (m; negative: outside it). */
const within = (bag, px, py) => {
	const { x, y } = bag, n = x.length;
	let inside = false, nearest = Infinity;
	for (let k = 0, j = n - 1; k < n; j = k, k += 1) {
		if ((y[k] > py) !== (y[j] > py) && px < ((x[j] - x[k]) * (py - y[k])) / (y[j] - y[k]) + x[k]) inside = !inside;
		const ex = x[k] - x[j], ey = y[k] - y[j], t = Math.max(0, Math.min(1, ((px - x[j]) * ex + (py - y[j]) * ey) / (ex * ex + ey * ey)));
		nearest = Math.min(nearest, Math.hypot(px - x[j] - t * ex, py - y[j] - t * ey));
	}
	return inside ? nearest : -nearest;
};
/**
 * Whose liquid lies where: how far the worst particle of a bag's liquid lies outside its own membrane, and how far the worst particle
 * of the liquid around lies within a membrane (m; the particles are listed bag by bag, then the liquid around).
 */
const strays = (simulation) => {
	const s = simulation.state, read = simulation.bags.read();
	let from = 0, out = 0, entered = 0;
	for (const bag of read) { for (let p = from; p < from + bag.particles; p += 1) out = Math.max(out, -within(bag, s.x[p], s.y[p])); from += bag.particles; }
	for (let p = from; p < from + s.around; p += 1) for (const bag of read) entered = Math.max(entered, within(bag, s.x[p], s.y[p]));
	return { out, entered };
};
/** Runs the box and keeps the worst of what several bags must not do. */
const watch = (simulation, updates, pull) => {
	const first = simulation.bags.read(), kept = { nearest: Infinity, area: 0, out: 0, entered: 0, held: 0, steps: 0 };
	kept.steps = run(simulation, updates, pull, (update) => {
		kept.nearest = Math.min(kept.nearest, simulation.bags.nearest); kept.held = Math.max(kept.held, simulation.bags.touching);
		if (update % 10 !== 9) return;
		for (const [k, bag] of simulation.bags.read().entries()) kept.area = Math.max(kept.area, Math.abs(bag.area / first[k].area - 1));
		const stray = strays(simulation);
		kept.out = Math.max(kept.out, stray.out); kept.entered = Math.max(kept.entered, stray.entered);
	});
	return kept;
};
const told = (kept) => `nearest ${(kept.nearest * 1000).toFixed(2)} mm, areas off ${(kept.area * 100).toFixed(2)}% at most, liquid ${(kept.out * 1000).toFixed(2)} mm outside its bag and ${(kept.entered * 1000).toFixed(2)} mm within another's at most, ${kept.held} places held at most, ${kept.steps} steps an update at most`;

// 28. Several bags (record 85). Each bag's liquid has grids of its own, and all the bags, their liquids and the liquid around them are
// stepped in one pressure solve (`stepBags`). Where two membranes are about to meet, the push between them is one more unknown of that
// solve (`findTouches`): what a spring between the membranes could not do (record 84).
{
	{
		// One bag through `bags.set` is the bag of `bag.set`.
		for (const [name, fill, spec] of [['in the air', 0, { x: 0.1, y: 0.05, radius: 0.04 }], ['in water', 0.45, { x: 0.08, y: 0.06, radius: 0.03, liquid: 'oil', immersed: true }]]) {
			const other = await load('./mac-apic.mjs', `single-${fill}`);
			const one = solver.createSimulation({ liquids: ['water'], fill, ...PAGE }), list = other.createSimulation({ liquids: ['water'], fill, ...PAGE });
			one.bag.set({ ...RUBBER, ...spec }); list.bags.set(rubber([spec]));
			const at = firstDifference(one, list, shake(0.5, 2), 120);
			check(`\`bags.set\` with one bag ${name} computes as \`bag.set\` does`, at < 0 && list.bags.count === 1 && list.bags.read().length === 1, at < 0 ? `${list.bags.read()[0].particles} particles in the bag` : `differs at update ${at}`);
		}
	}
	{
		// The step of several bags is the step of one bag with liquid around it, written for any number: one bag gives the same bits by either.
		const scenes = [
			['a bag of oil in water, shaken', { liquids: ['water'], fill: 0.45 }, { x: 0.07, y: 0.05, radius: 0.028, liquid: 'oil', immersed: true }, shake(0.5, 2), 180],
			['a bag of three liquids among three liquids that rubs on the walls, the box turned', { liquids: ['oil', 'water', 'syrup'], fill: 0.7 }, { x: 0.1, y: 0.07, radius: 0.03, immersed: true, friction: 0.5 }, (time) => [G * Math.sin(1.5 * time), -G * Math.cos(1.5 * time)], 360]
		];
		for (const [name, options, spec, pull, updates] of scenes) {
			const other = await load('./mac-apic.mjs', `joint-${updates}`);
			const own = solver.createSimulation({ ...options, ...PAGE }), joint = other.createSimulation({ ...options, ...PAGE, bagsJoint: true });
			own.bag.set({ ...RUBBER, ...spec }); joint.bag.set({ ...RUBBER, ...spec });
			const at = firstDifference(own, joint, pull, updates);
			check(`one bag by the step of several bags (\`bagsJoint\`) computes as by its own: ${name}`, at < 0 && joint.options.bagsJoint === true && own.options.bagsJoint === false, at < 0 ? '' : `differs at update ${at}`);
		}
	}
	{
		// A bag that lies on two others: they carry it. (The two fill the floor from wall to wall, so the third cannot part them.)
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0, ...PAGE });
		simulation.bags.set(rubber([{ x: 0.05, y: 0.052, radius: 0.049 }, { x: 0.15, y: 0.052, radius: 0.049 }, { x: 0.1, y: 0.14, radius: 0.02 }]));
		const fall = watch(simulation, 480, down), kept = watch(simulation, 120, down);
		const read = simulation.bags.read(), top = read[2], [, height] = middle(top);
		const fastest = Math.max(...read.map((bag) => bag.speed)), weight = (top.particles * AREA * 1000 + top.mass * top.rest) * G;
		const sumX = read.reduce((sum, bag) => sum + bag.pushed[0], 0), sumY = read.reduce((sum, bag) => sum + bag.pushed[1], 0);
		check('three bags, the third let fall on the other two: they come to rest', fastest < 0.001 && simulation.stats.unconverged === 0, `${(fastest * 1000).toFixed(2)} mm/s after 5 s`);
		check('…the third lies on the two, not among them', height > 0.065 && top.touching > 0 && read[0].touching > 0 && read[1].touching > 0, `its middle ${(height * 1000).toFixed(1)} mm up, ${top.touching} places hold it`);
		// (The two meet first, at 1.5 m/s, as they spread on the floor. There a step is cut short (BAG_STRIDE), and a place where a node would
		// still end within the other bag is laid out anew (`touchesArrive`). Without the first, 1.3 mm in one another; without the second, 0.3 mm.)
		check('…as they fall and meet, no bag lies in another by more than 0.2 mm', fall.nearest > -0.0002 && fall.area < 0.005 && fall.out < 0.0006 && fall.steps > 1, told(fall));
		check('…and at rest they keep the gap between them, each as large as it was', kept.nearest > 0.0001 && kept.nearest < 0.0004 && kept.area < 0.002 && kept.out < 0.0006 && kept.steps === 1, told(kept));
		check('…the two push the third up with its weight (liquid and membrane)', Math.abs(top.pushed[1] / weight - 1) < 0.01 && Math.abs(top.pushed[0]) < 0.01 * weight, `${top.pushed[1].toFixed(3)} N for a metre of depth, its weight ${weight.toFixed(3)}`);
		check('…and are pushed down with as much: the pushes between bags add up to nothing', Math.abs(sumX) < 1e-9 * weight && Math.abs(sumY) < 1e-9 * weight && read[0].pushed[1] < 0 && read[1].pushed[1] < 0, `sum ${sumX.toExponential(1)}, ${sumY.toExponential(1)} N; on the two ${read[0].pushed[1].toFixed(2)} and ${read[1].pushed[1].toFixed(2)} N upwards`);
	}
	{
		// Shaken: side by side, a heap of four, and three shaken hard.
		const scenes = [
			['two bags side by side, shaken (0.5 g, 2 Hz, 4 s)', [{ x: 0.06, y: 0.035, radius: 0.03 }, { x: 0.135, y: 0.035, radius: 0.03 }], shake(0.5, 2), 480, -0.0003, 0.015],
			['four bags, shaken (0.5 g, 2 Hz, 5 s)', [{ x: 0.06, y: 0.035, radius: 0.03 }, { x: 0.14, y: 0.035, radius: 0.03 }, { x: 0.1, y: 0.1, radius: 0.03 }, { x: 0.1, y: 0.165, radius: 0.025 }], shake(0.5, 2), 600, -0.0004, 0.02],
			['three bags, shaken hard (2 g, 0.8 Hz, 5 s)', [{ x: 0.06, y: 0.035, radius: 0.03 }, { x: 0.14, y: 0.035, radius: 0.03 }, { x: 0.1, y: 0.1, radius: 0.03 }], shake(2, 0.8), 600, -0.0005, 0.02]
		];
		for (const [name, list, pull, updates, least, most] of scenes) {
			const simulation = solver.createSimulation({ liquids: ['water'], fill: 0, ...PAGE });
			simulation.bags.set(rubber(list));
			const before = simulation.bags.read().map((bag) => bag.particles), n0 = simulation.state.n;
			const kept = watch(simulation, updates, pull);
			const after = simulation.bags.read().map((bag) => bag.particles);
			const lengths = ['x', 'y', 'vx', 'vy', 'kind', 'density', 'warmth'].map((key) => simulation.state[key].length);
			check(`${name}: the box's particles are listed once each, bag by bag`, lengths.every((length) => length === n0) && n0 === before.reduce((sum, count) => sum + count, 0) && simulation.state.around === 0, `${n0} particles`);
			check(`${name}: they stay out of one another and as large as they were`, kept.nearest > least && kept.area < most && kept.held > 0 && simulation.stats.unconverged === 0 && simulation.bags.lost === 0, `${told(kept)}; ${simulation.bags.relaid} places laid out anew`);
			check('…and every bag keeps its liquid', kept.out < 0.0006 && simulation.state.n === n0 && after.every((count, k) => count === before[k]), `${after.join(', ')} particles`);
		}
	}
	{
		// In water: a bag of oil floats and a bag of syrup sinks, side by side, and the water stays out of both.
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.5, ...PAGE });
		simulation.bags.set(rubber([{ x: 0.06, y: 0.05, radius: 0.03, liquid: 'oil' }, { x: 0.14, y: 0.05, radius: 0.03, liquid: 'syrup' }]));
		const n0 = simulation.state.n, water = simulation.state.around;
		const kept = watch(simulation, 600, down);
		const read = simulation.bags.read(), [, oil] = middle(read[0]), [, syrup] = middle(read[1]);
		check('a bag of oil and a bag of syrup in water: the one floats, the other lies on the floor', oil > 0.07 && syrup < 0.035 && simulation.stats.unconverged === 0, `their middles ${(oil * 1000).toFixed(1)} and ${(syrup * 1000).toFixed(1)} mm up`);
		check('…each keeps its liquid and its size, and the water stays out of both', kept.out < 0.0006 && kept.entered < 0.0006 && kept.area < 0.005 && simulation.state.n === n0 && simulation.state.around === water, told(kept));
	}
	{
		// Three bags of oil that float, shaken: they meet at the surface.
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.45, ...PAGE });
		simulation.bags.set(rubber([{ x: 0.07, y: 0.05, radius: 0.028, liquid: 'oil' }, { x: 0.13, y: 0.05, radius: 0.028, liquid: 'oil' }, { x: 0.1, y: 0.12, radius: 0.028, liquid: 'oil' }]));
		const n0 = simulation.state.n, water = simulation.state.around;
		const kept = watch(simulation, 720, shake(0.3, 1));
		check('three bags of oil in water, shaken (0.3 g, 1 Hz, 6 s): they meet, and stay out of one another', kept.held > 0 && kept.nearest > -0.0005 && kept.area < 0.01 && simulation.stats.unconverged === 0, told(kept));
		check('…each keeps its liquid, and the water stays out of them', kept.out < 0.0006 && kept.entered < 0.0006 && simulation.state.n === n0 && simulation.state.around === water);
	}
	{
		// Heat (records 38 and 66), bag by bag: a point of heat warms the liquid of the bag it lies in, whichever bag that is, and a membrane that passes heat
		// passes it between that bag's liquid and the liquid around.
		const warmthOf = (simulation) => {
			const s = simulation.state, each = [];
			let from = 0, all = 0;
			for (const bag of simulation.bags.read()) { let sum = 0; for (let p = from; p < from + bag.particles; p += 1) sum += s.warmth[p]; each.push(sum / bag.particles); from += bag.particles; }
			let sum = 0;
			for (let p = from; p < from + s.around; p += 1) sum += s.warmth[p];
			for (let p = 0; p < s.n; p += 1) all += s.warmth[p];
			return { each, around: sum / s.around, all };
		};
		const heated = (membraneHeat) => {
			const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.6, membraneHeat, boiling: false, ...PAGE });
			simulation.bags.set(rubber([{ x: 0.06, y: 0.05, radius: 0.03, liquid: 'water', friction: 0.5 }, { x: 0.14, y: 0.05, radius: 0.03, liquid: 'water', friction: 0.5 }]));
			run(simulation, 60); simulation.heat.set([{ x: 0.14, y: 0.04, radius: 0.015, power: 200 }]); run(simulation, 60); simulation.heat.set([]);
			const before = warmthOf(simulation);
			run(simulation, 360, shake(0.3, 1));
			return { before, after: warmthOf(simulation) };
		};
		const kept = heated(0), passed = heated(0.001);
		check('a point of heat in the second of two bags warms that bag\'s liquid, and no other', kept.before.each[1] > 1 && Math.abs(kept.before.each[0]) < 1e-9 && Math.abs(kept.before.around) < 1e-9, `the bags ${kept.before.each.map((value) => value.toFixed(2)).join(' and ')} K, the water around ${kept.before.around.toFixed(2)} K`);
		check('…membranes that pass no heat keep it there, shaken', Math.abs(kept.after.each[1] / kept.before.each[1] - 1) < 1e-3 && Math.abs(kept.after.each[0]) < 1e-9, `${kept.before.each[1].toFixed(2)} -> ${kept.after.each[1].toFixed(2)} K`);
		check('…membranes that pass heat let it into the water around and on into the other bag, and the whole heat stays', passed.after.each[1] < 0.9 * passed.before.each[1] && passed.after.around > 0 && passed.after.each[0] > 0 && Math.abs(passed.after.all / passed.before.all - 1) < 1e-3,
			`the warmed bag ${passed.before.each[1].toFixed(2)} -> ${passed.after.each[1].toFixed(2)} K, the water around ${passed.after.around.toFixed(3)} K, the other bag ${passed.after.each[0].toFixed(4)} K, all ${passed.before.all.toFixed(0)} -> ${passed.after.all.toFixed(0)}`);
	}
	{
		// What had several bags computes afterwards as a fresh box does: with other bags, with one bag, and with none.
		const other = await load('./mac-apic.mjs', 'fresh');
		const options = { liquids: ['water'], fill: 0.4, ...PAGE };
		const used = solver.createSimulation(options), fresh = other.createSimulation(options);
		used.bags.set(rubber([{ x: 0.05, y: 0.05, radius: 0.03 }, { x: 0.15, y: 0.05, radius: 0.03 }, { x: 0.1, y: 0.12, radius: 0.03 }]));
		run(used, 90, shake(0.5, 2));
		const again = rubber([{ x: 0.06, y: 0.06, radius: 0.028, liquid: 'oil' }, { x: 0.14, y: 0.06, radius: 0.028, liquid: 'syrup' }]);
		const next = solver.createSimulation(options), nextFresh = other.createSimulation(options);
		next.bags.set(again); nextFresh.bags.set(again);
		let at = firstDifference(next, nextFresh, shake(0.5, 2), 90);
		check('after several bags, other bags compute as in a fresh box', at < 0, at < 0 ? '' : `differs at update ${at}`);
		const single = solver.createSimulation(options), singleFresh = other.createSimulation(options);
		single.bag.set({ ...again[0], immersed: true }); singleFresh.bag.set({ ...again[0], immersed: true });
		at = firstDifference(single, singleFresh, shake(0.5, 2), 90);
		check('…one bag computes as in a fresh box', at < 0 && single.bags.count === 1, at < 0 ? '' : `differs at update ${at}`);
		const none = solver.createSimulation(options), noneFresh = other.createSimulation(options);
		at = firstDifference(none, noneFresh, shake(0.5, 2), 90);
		check('…and a box without bags computes as a fresh one', at < 0 && none.bags.count === 0, at < 0 ? '' : `differs at update ${at}`);
		// Bags taken out in the middle of a run: the liquid around is the box's liquid again.
		const emptied = solver.createSimulation(options);
		emptied.bags.set(rubber([{ x: 0.06, y: 0.06, radius: 0.028 }, { x: 0.14, y: 0.06, radius: 0.028 }]));
		run(emptied, 60, down);
		const before = emptied.state.n;
		emptied.bags.set([]);
		const steps = run(emptied, 120, down);
		check('bags taken out of a running box leave their liquid in it', emptied.bags.count === 0 && emptied.state.n === before && emptied.state.around === 0 && emptied.stats.unconverged === 0, `${emptied.state.n} particles, ${steps} steps an update at most`);
	}
	{
		// What does not go together yet says so.
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.4, ...PAGE });
		const refused = (act) => { try { act(); return ''; } catch (error) { return error.message; } };
		const two = rubber([{ x: 0.06, y: 0.06, radius: 0.028 }, { x: 0.14, y: 0.06, radius: 0.028 }]);
		const five = refused(() => simulation.bags.set(rubber([0.03, 0.07, 0.11, 0.15, 0.185].map((x) => ({ x, y: 0.03, radius: 0.012 })))));
		const over = refused(() => simulation.bags.set(rubber([{ x: 0.08, y: 0.06, radius: 0.03 }, { x: 0.12, y: 0.06, radius: 0.03 }])));
		check('`bags.set` refuses a fifth bag, and bags laid over one another', /at most 4 bags/.test(five) && /laid over one another/.test(over) && simulation.bags.count === 0, `"${five}"; "${over}"`);
		simulation.bags.set(two);
		const piped = refused(() => simulation.pipes.set([{ flow: 0.003, capacity: 0.0005, inlets: [{ x: 0.05, y: 0.03, radius: 0.01 }], outlets: [{ x: 0.15, y: 0.17, radius: 0.01 }] }]));
		check('pipes are refused beside several bags', /pipes and several bags/.test(piped), `"${piped}"`);
		// (Record 88: several bags go into a box with an atmosphere. Until then they were refused there. The gas of such a box rests while
		// bags are in it, as it does with one: the box runs the same bits as one without an atmosphere.)
		const aired = solver.createSimulation({ liquids: ['water'], fill: 0.4, atmosphere: 101325, sealed: true, ...PAGE }), plain = (await load('./mac-apic.mjs', 'no-atmosphere')).createSimulation({ liquids: ['water'], fill: 0.4, ...PAGE });
		const sealed = refused(() => aired.bags.set(two));
		plain.bags.set(two);
		const at = sealed === '' ? firstDifference(aired, plain, shake(0.5, 2), 180) : 0;
		check('several bags go into a box with an atmosphere, whose gas rests: the same bits as without one', sealed === '' && at < 0 && aired.bodies.read().list.length === 0, sealed !== '' ? `"${sealed}"` : at < 0 ? '' : `differs at update ${at}`);
	}
}

// 29. Blocks beside bags (record 86). Blocks lie in the liquid around the bags (a bag that lay in the air lies in a liquid of no
// particles from then on), and where a membrane and a block are about to meet, the push between them is an unknown of the pressure
// solve as it is between two bags: a node of the membrane against a side of the block, a corner of the block against a segment of the
// membrane. Pipes go through the same step, so one bag may have pipes and blocks beside it.
{
	const box = (x, y, width, height, density, more = {}) => ({ shape: 'box', x, y, width, height, density, ...more });
	const weightOf = (bag) => (bag.particles * AREA * 1000 + bag.mass * bag.rest) * G;
	const refused = (act) => { try { act(); return ''; } catch (error) { return error.message; } };
	/** How far the point lies within a block of `solids.read()` (m; negative: outside it): its corners go round against the clock. */
	const inBlock = (block, px, py) => {
		const c = block.corners, n = c.length;
		let least = Infinity;
		for (let k = 0; k < n; k += 1) { const [ax, ay] = c[k], [bx, by] = c[(k + 1) % n], ex = bx - ax, ey = by - ay, d = (ex * (py - ay) - ey * (px - ax)) / Math.hypot(ex, ey); if (d < least) least = d; }
		return least;
	};
	/**
	 * Runs the box and keeps the worst of what bags and blocks must not do: what `watch` keeps, and how far a node of a membrane lies
	 * within a block, a corner of a block within a bag, and a particle of the liquid around within a block (every tenth update).
	 */
	const watchBlocks = (simulation, updates, pull) => {
		const first = simulation.bags.read(), kept = { nearest: Infinity, area: 0, out: 0, entered: 0, held: 0, steps: 0, node: 0, corner: 0, wet: 0, all: simulation.state.n, same: true };
		kept.steps = run(simulation, updates, pull, (update) => {
			kept.nearest = Math.min(kept.nearest, simulation.bags.nearest); kept.held = Math.max(kept.held, simulation.bags.touching);
			if (update % 10 !== 9) return;
			const read = simulation.bags.read(), blocks = simulation.solids.read()?.blocks ?? [], s = simulation.state;
			for (const [k, bag] of read.entries()) kept.area = Math.max(kept.area, Math.abs(bag.area / first[k].area - 1));
			const stray = strays(simulation);
			kept.out = Math.max(kept.out, stray.out); kept.entered = Math.max(kept.entered, stray.entered);
			if (s.n !== kept.all) kept.same = false;
			const from = read.reduce((sum, bag) => sum + bag.particles, 0);
			for (const block of blocks) {
				for (const bag of read) {
					for (let k = 0; k < bag.x.length; k += 1) kept.node = Math.max(kept.node, inBlock(block, bag.x[k], bag.y[k]));
					for (const [cx, cy] of block.corners) kept.corner = Math.max(kept.corner, within(bag, cx, cy));
				}
				for (let p = from; p < from + s.around; p += 1) kept.wet = Math.max(kept.wet, inBlock(block, s.x[p], s.y[p]));
			}
		});
		return kept;
	};
	const toldBlocks = (kept) => `nearest ${(kept.nearest * 1000).toFixed(2)} mm, a node ${(kept.node * 1000).toFixed(2)} mm within a block and a corner ${(kept.corner * 1000).toFixed(2)} mm within a bag at most, areas off ${(kept.area * 100).toFixed(2)}%, liquid ${(kept.out * 1000).toFixed(2)} mm outside its bag, the liquid around ${(kept.entered * 1000).toFixed(2)} mm within a bag and ${(kept.wet * 1000).toFixed(2)} mm within a block, ${kept.held} places, ${kept.steps} steps an update at most`;
	/** Whether nothing went wrong in the run `watchBlocks` kept: no particle more or less, every solve settled, no place left out. */
	const sound = (simulation, kept) => kept.same && simulation.stats.unconverged === 0 && simulation.bags.lost === 0;
	const turnOf = (block) => Math.atan2(block.sin, block.cos) * 180 / Math.PI;

	{
		// What record 69 refused: blocks beside a bag, and a bag beside blocks.
		const wood = box(0.15, 0.12, 0.03, 0.03, 500), bag = { ...RUBBER, x: 0.06, y: 0.06, radius: 0.03 };
		const first = solver.createSimulation({ liquids: ['water'], fill: 0.4, ...PAGE });
		first.bag.set({ ...bag, immersed: true });
		const after = refused(() => first.solids.set([wood])), keptFirst = watchBlocks(first, 120, down);
		const beside = after === '' && first.solids.read().blocks.length === 1 && sound(first, keptFirst), had = first.state.n;
		const second = solver.createSimulation({ liquids: ['water'], fill: 0.4, ...PAGE });
		second.solids.set([wood]);
		const before = refused(() => second.bag.set(bag)), keptSecond = watchBlocks(second, 120, down);
		check('blocks are put beside a bag, and a bag beside blocks', beside && before === '' && second.bag.read().immersed && sound(second, keptSecond),
			`${had} and ${second.state.n} particles; "${after}"; "${before}"`);
	}
	{
		// A bag at rest on a block. The block bears the bag's weight as nearly as the floor does (where a bag lies flat, the grid passes a few
		// hundredths of its liquid's weight on by the cells' faces and not by the membrane: the floor bears 97% of a bag, record 86).
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0, ...PAGE });
		simulation.bag.set({ ...RUBBER, friction: 0.5, x: 0.1, y: 0.07, radius: 0.025, mass: 1 });
		simulation.solids.add(box(0.1, 0.0225, 0.09, 0.03, 2000, { fixed: true }));
		const fall = watchBlocks(simulation, 720, down);
		let push = 0, side = 0;
		run(simulation, 120, down, () => { const [fx, fy] = simulation.bag.read().pushed; side += fx / 120; push += fy / 120; });
		const bag = simulation.bag.read(), weight = weightOf(bag), low = Math.min(...bag.y) - 0.0375;
		check('a bag let down on a fixed block in the air comes to rest on it', low > 0.0003 && low < 0.0005 && bag.speed < 0.001 && fall.nearest > -0.0003 && fall.node < 0.0001 && sound(simulation, fall),
			`its lowest node ${(low * 1000).toFixed(2)} mm over the block, ${(bag.speed * 1000).toFixed(2)} mm/s, ${bag.touching} places; ${toldBlocks(fall)}`);
		check('…and the block bears the bag\'s weight', Math.abs(push / weight - 1) < 0.03 && Math.abs(side) < 0.01 * weight, `pushed up with ${push.toFixed(3)} N/m, sideways ${side.toFixed(3)}; it weighs ${weight.toFixed(3)} (${(100 * (push / weight - 1)).toFixed(2)}%)`);
		// The last block taken away: the bag is one bag again (its places were left standing once, and went on pushing its nodes).
		simulation.solids.set([]);
		const first = simulation.bag.read().area, then = watch(simulation, 480, down), lying = simulation.bag.read();
		check('the block taken away, the bag falls to the floor and lies there as a bag does', simulation.solids.read() === null && simulation.bags.touching === 0 && Math.min(...lying.y) < 0.0006 && lying.speed < 0.002 && Math.abs(lying.area / first - 1) < 0.005 && then.out < 0.0003 && simulation.stats.unconverged === 0,
			`lowest node ${(Math.min(...lying.y) * 1000).toFixed(2)} mm, ${(lying.speed * 1000).toFixed(2)} mm/s, area ${(100 * (lying.area / first - 1)).toFixed(2)}%, liquid ${(then.out * 1000).toFixed(2)} mm outside it at most, borne ${lying.borne.toFixed(2)} N/m of ${weight.toFixed(2)}`);
	}
	{
		// A plank on a bag: the bag bears it. (Two fixed posts keep the plank over the bag: nothing rubs between a bag and a block.)
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0, ...PAGE });
		simulation.bag.set({ ...RUBBER, friction: 0.5, x: 0.1, y: 0.045, radius: 0.04 });
		simulation.solids.set([box(0.045, 0.045, 0.01, 0.08, 2000, { fixed: true }), box(0.155, 0.045, 0.01, 0.08, 2000, { fixed: true }), box(0.1, 0.12, 0.09, 0.015, 800)]);
		const fall = watchBlocks(simulation, 840, down);
		let push = 0;
		run(simulation, 120, down, () => { push += simulation.bag.read().pushed[1] / 120; });
		const plank = simulation.solids.read().blocks[2], bag = simulation.bag.read(), weight = 0.09 * 0.015 * 800 * G;
		check('a plank let fall on a bag between two posts comes to rest on the bag, and the bag bears it', plank.y > 0.055 && plank.y < 0.075 && Math.abs(turnOf(plank)) < 8 && Math.hypot(plank.vx, plank.vy) < 0.001 && Math.abs(-push / weight - 1) < 0.03 && fall.nearest > -0.0004 && fall.area < 0.01 && sound(simulation, fall),
			`the plank ${(plank.y * 1000).toFixed(1)} mm up, turned ${turnOf(plank).toFixed(1)} deg; it weighs ${weight.toFixed(2)} N/m, the bag is pushed down with ${(-push).toFixed(2)}; ${toldBlocks(fall)}`);
	}
	{
		// A heavy block let fall on a bag, 1.3 m/s when it strikes.
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0, ...PAGE });
		simulation.bag.set({ ...RUBBER, friction: 0.5, x: 0.1, y: 0.045, radius: 0.04 });
		simulation.solids.add(box(0.1, 0.17, 0.04, 0.04, 2000));
		const fall = watchBlocks(simulation, 480, down);
		check('a block of stone (3.2 kg/m) let fall 85 mm on a bag is caught: neither lies in the other, the bag keeps its liquid and its size', fall.nearest > -0.0006 && fall.node < 0.0004 && fall.corner < 0.0006 && fall.area < 0.02 && fall.out < 0.0003 && sound(simulation, fall), toldBlocks(fall));
	}
	{
		// In water. A bag of oil rises under a floating block; a block of stone sinks on a bag of syrup.
		const lift = solver.createSimulation({ liquids: ['water'], fill: 0.5, ...PAGE });
		lift.bag.set({ ...RUBBER, friction: 0.5, x: 0.1, y: 0.035, radius: 0.03, liquid: 'oil', immersed: true });
		lift.solids.add(box(0.1, 0.11, 0.06, 0.02, 500));
		const lifted = watchBlocks(lift, 960, down), wood = lift.solids.read().blocks[0], oil = lift.bag.read();
		check('a bag of oil that rises under a floating block of wood shoves it aside, and both float', wood.y > 0.09 && Math.max(...oil.y) > 0.095 && lifted.held > 0 && lifted.nearest > -0.0004 && lifted.area < 0.01 && lifted.entered < 0.0005 && lifted.wet < 0.0015 && sound(lift, lifted),
			`the block ${(wood.y * 1000).toFixed(1)} mm up, the bag's top ${(Math.max(...oil.y) * 1000).toFixed(1)} mm; ${toldBlocks(lifted)}`);
		const sink = solver.createSimulation({ liquids: ['water'], fill: 0.6, ...PAGE });
		sink.bag.set({ ...RUBBER, friction: 0.5, x: 0.1, y: 0.04, radius: 0.035, liquid: 'syrup', immersed: true });
		sink.solids.add(box(0.1, 0.15, 0.05, 0.03, 2000));
		const sunk = watchBlocks(sink, 960, down), stone = sink.solids.read().blocks[0], syrup = sink.bag.read();
		check('a block of stone that sinks on a bag of syrup slides off it and lies on the floor beside it', stone.y < 0.03 && Math.hypot(stone.vx, stone.vy) < 0.001 && sunk.held > 0 && sunk.nearest > -0.0004 && sunk.area < 0.01 && sunk.entered < 0.0005 && sunk.wet < 0.0015 && sound(sink, sunk),
			`the block ${(stone.y * 1000).toFixed(1)} mm up, the bag's top ${(Math.max(...syrup.y) * 1000).toFixed(1)} mm; ${toldBlocks(sunk)}`);
	}
	{
		// Shaken: two bags and three blocks in water, two bags and two blocks in the air.
		const wet = solver.createSimulation({ liquids: ['water'], fill: 0.55, ...PAGE });
		wet.bags.set(rubber([{ x: 0.06, y: 0.045, radius: 0.03, liquid: 'oil', friction: 0.5 }, { x: 0.14, y: 0.045, radius: 0.03, liquid: 'syrup', friction: 0.5 }]));
		wet.solids.set([box(0.05, 0.14, 0.03, 0.03, 500), box(0.1, 0.15, 0.03, 0.02, 2000), box(0.15, 0.14, 0.04, 0.02, 900)]);
		const shaken = watchBlocks(wet, 600, shake(1, 2));
		check('two bags and three blocks in water, shaken (1 g, 2 Hz, 5 s): nothing lies in anything, the bags keep their liquids and their sizes', shaken.nearest > -0.0008 && shaken.node < 0.0006 && shaken.corner < 0.0008 && shaken.area < 0.015 && shaken.out < 0.0003 && shaken.entered < 0.0005 && shaken.wet < 0.0015 && sound(wet, shaken), toldBlocks(shaken));
		const dry = solver.createSimulation({ liquids: ['water'], fill: 0, ...PAGE });
		dry.bags.set(rubber([{ x: 0.05, y: 0.04, radius: 0.03, friction: 0.5 }, { x: 0.15, y: 0.04, radius: 0.03, friction: 0.5 }]));
		dry.solids.set([box(0.1, 0.15, 0.03, 0.03, 800), box(0.1, 0.03, 0.02, 0.02, 2000)]);
		const thrown = watchBlocks(dry, 600, shake(1, 2));
		check('two bags and two blocks in the air, shaken (1 g, 2 Hz, 5 s): the blocks are thrown about among the bags, and stay out of them', thrown.nearest > -0.002 && thrown.node < 0.001 && thrown.corner < 0.002 && thrown.area < 0.03 && thrown.out < 0.0003 && sound(dry, thrown), `${toldBlocks(thrown)}; ${dry.bags.gaveWay} places gave way`);
	}
	{
		// Pipes with a bag and a block. A pump fills the bag with the water around it, under a floating block.
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.5, ...PAGE });
		simulation.bag.set({ ...RUBBER, friction: 0.5, x: 0.1, y: 0.04, radius: 0.03, immersed: true });
		simulation.solids.add(box(0.1, 0.1, 0.06, 0.02, 500));
		simulation.pipes.set([{ flow: 0.001, capacity: 0, push: 3000, inlets: [{ x: 0.03, y: 0.02, radius: 0.01 }], outlets: [{ bag: true, radius: 0.008 }] }]);
		const all = simulation.state.n, inBag = simulation.bag.read().particles;
		let nearest = Infinity;
		const steps = run(simulation, 360, down, () => { nearest = Math.min(nearest, simulation.bags.nearest); });
		const held = simulation.pipes.read().pipes.reduce((sum, pipe) => sum + pipe.held, 0), bag = simulation.bag.read(), wood = simulation.solids.read().blocks[0];
		check('beside a bag and a block, a pump fills the bag with the water around it and every particle is kept', bag.particles > 1.8 * inBag && simulation.state.n + held === all && nearest > -0.0004 && wood.y > 0.09 && simulation.stats.unconverged === 0,
			`${inBag} particles in the bag, ${bag.particles} after 3 s; ${simulation.state.n} in the box and ${held} in the pipe of ${all}; nearest ${(nearest * 1000).toFixed(2)} mm, the block ${(wood.y * 1000).toFixed(1)} mm up, ${steps} steps an update at most`);
		// One bag with pipes goes through the step of several bags when blocks lie beside it: without blocks, that step computes as the bag's own.
		const other = await load('./mac-apic.mjs', 'joint-pipes');
		const options = { liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.6, ...PAGE };
		const own = solver.createSimulation(options), joint = other.createSimulation({ ...options, bagsJoint: true });
		for (const one of [own, joint]) {
			one.bag.set({ ...RUBBER, x: 0.1, y: 0.05, radius: 0.03, liquid: 'oil', immersed: true });
			one.pipes.set([{ flow: 0.001, capacity: 0, push: 3000, inlets: [{ x: 0.03, y: 0.02, radius: 0.01 }], outlets: [{ bag: true, radius: 0.008 }] }, { flow: 0.002, capacity: 0.0005, inlets: [{ x: 0.17, y: 0.03, radius: 0.01 }], outlets: [{ x: 0.17, y: 0.1, radius: 0.01 }] }]);
		}
		const at = firstDifference(own, joint, shake(0.3, 1), 240);
		check('one bag with pipes by the step of several bags (`bagsJoint`) computes as by its own', at < 0 && joint.options.bagsJoint === true && own.bag.read().particles > 500, at < 0 ? `${own.bag.read().particles} particles in the bag after 2 s` : `differs at update ${at}`);
	}
	{
		// A strand hung across the water holds a bag of oil under it.
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.75, ...PAGE });
		simulation.bag.set({ ...RUBBER, friction: 0.5, x: 0.1, y: 0.04, radius: 0.03, liquid: 'oil', immersed: true });
		const strand = simulation.solids.strand({ thickness: 0.0075, bend: 0.005, points: Array.from({ length: 9 }, (_, k) => [0.04 + 0.015 * k, 0.11]) });
		simulation.solids.set(strand.blocks, strand.joints);
		const kept = watchBlocks(simulation, 600, down), bag = simulation.bag.read(), links = simulation.solids.read().blocks, lowest = Math.min(...links.map((link) => link.y));
		check('a bag of oil that rises under a strand hung across the water is held under it', middle(bag)[1] < lowest - 0.015 && Math.max(...bag.y) < lowest + 0.002 && kept.held > 0 && bag.pushed[1] < 0 && kept.nearest > -0.0005 && kept.area < 0.01 && sound(simulation, kept),
			`the bag's middle ${(middle(bag)[1] * 1000).toFixed(1)} mm up and its top ${(Math.max(...bag.y) * 1000).toFixed(1)}, the strand's lowest link ${(lowest * 1000).toFixed(1)}; pushed down with ${(-bag.pushed[1]).toFixed(1)} N/m; ${toldBlocks(kept)}`);
	}
	{
		// A finger lifts a block off a bag and presses it into the bag.
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.5, ...PAGE });
		simulation.bag.set({ ...RUBBER, friction: 0.5, x: 0.1, y: 0.04, radius: 0.03, liquid: 'oil', immersed: true });
		simulation.solids.add(box(0.1, 0.11, 0.04, 0.03, 2000));
		const fall = watchBlocks(simulation, 240, down);
		simulation.solids.pull(0, { x: 0.1, y: 0.16 });
		const up = watchBlocks(simulation, 240, down), high = simulation.solids.read().blocks[0].y;
		simulation.solids.pull(0, { x: 0.1, y: 0.02 });
		const pressed = watchBlocks(simulation, 240, down), low = simulation.solids.read().blocks[0].y;
		const worst = Math.min(fall.nearest, up.nearest, pressed.nearest), area = Math.max(fall.area, up.area, pressed.area);
		check('a finger lifts a block of stone off a bag and presses it down beside it: the bag gives way and keeps its size', high > 0.14 && low < 0.03 && worst > -0.001 && area < 0.015 && Math.max(fall.out, up.out, pressed.out) < 0.0003 && sound(simulation, fall) && sound(simulation, up) && sound(simulation, pressed),
			`the block up to ${(high * 1000).toFixed(1)} mm and down to ${(low * 1000).toFixed(1)}; nearest ${(worst * 1000).toFixed(2)} mm, areas off ${(area * 100).toFixed(2)}% at most`);
	}
	{
		// What had bags and blocks computes afterwards as a fresh box does: with bags and blocks again, with blocks alone, and with one bag.
		// (A bag remembers which of its places on blocks held, block by block: forgotten with the box, and when the list of blocks changes.)
		const other = await load('./mac-apic.mjs', 'fresh-blocks');
		const options = { liquids: ['water'], fill: 0.45, ...PAGE };
		const bags = rubber([{ x: 0.06, y: 0.045, radius: 0.03, liquid: 'oil' }, { x: 0.14, y: 0.045, radius: 0.03 }]);
		const used = solver.createSimulation(options);
		used.bags.set(bags);
		used.solids.set([box(0.05, 0.13, 0.03, 0.03, 500), box(0.14, 0.13, 0.03, 0.02, 2000)]);
		run(used, 120, shake(0.5, 2));
		const blocks = [box(0.06, 0.15, 0.03, 0.03, 500), box(0.14, 0.15, 0.03, 0.02, 2000), box(0.1, 0.17, 0.02, 0.02, 900)];
		const again = solver.createSimulation(options), againFresh = other.createSimulation(options);
		for (const one of [again, againFresh]) { one.bags.set(bags); one.solids.set(blocks); }
		let at = firstDifference(again, againFresh, shake(0.5, 2), 150);
		check('after bags and blocks, bags and blocks compute as in a fresh box', at < 0 && again.bags.gaveWay > 0, at < 0 ? `membranes gave way at ${again.bags.gaveWay} places on the way` : `differs at update ${at}`);
		// …and in the same box, with a block taken away and another put in.
		for (const one of [again, againFresh]) { one.solids.remove(0); one.solids.add(box(0.1, 0.17, 0.03, 0.02, 1500)); }
		at = firstDifference(again, againFresh, shake(0.5, 2), 90);
		check('…and so they do after a block was taken away and another put in', at < 0, at < 0 ? '' : `differs at update ${at}`);
		const next = solver.createSimulation(options), nextFresh = other.createSimulation(options);
		next.solids.set(blocks); nextFresh.solids.set(blocks);
		at = firstDifference(next, nextFresh, shake(0.5, 2), 120);
		check('…blocks alone compute as in a fresh box', at < 0 && next.bags.count === 0, at < 0 ? '' : `differs at update ${at}`);
		const single = solver.createSimulation(options), singleFresh = other.createSimulation(options);
		for (const one of [single, singleFresh]) one.bag.set({ ...RUBBER, x: 0.1, y: 0.05, radius: 0.03, liquid: 'oil', immersed: true });
		at = firstDifference(single, singleFresh, shake(0.5, 2), 90);
		check('…and one bag computes as in a fresh box', at < 0, at < 0 ? '' : `differs at update ${at}`);
	}
	{
		// What does not go together says so, and leaves the box as it was.
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.4, ...PAGE });
		simulation.bag.set({ ...RUBBER, x: 0.1, y: 0.06, radius: 0.03, immersed: true });
		const on = refused(() => simulation.solids.add(box(0.1, 0.07, 0.02, 0.02, 500))), inside = refused(() => simulation.solids.add(box(0.1, 0.06, 0.012, 0.012, 500)));
		const listed = refused(() => simulation.solids.set([box(0.17, 0.15, 0.02, 0.02, 500), box(0.11, 0.08, 0.02, 0.02, 500)]));
		check('a block is not put on a bag, nor within it, nor is a list with one that would be', /not put on a bag/.test(on) && /not put on a bag/.test(inside) && /not put on a bag/.test(listed) && simulation.solids.read() === null, `"${on}"`);
		const other = solver.createSimulation({ liquids: ['water'], fill: 0.4, ...PAGE });
		other.solids.add(box(0.1, 0.06, 0.03, 0.03, 500));
		const over = refused(() => other.bag.set({ ...RUBBER, x: 0.11, y: 0.07, radius: 0.03 }));
		check('a bag is not put on a block', /not put on a block/.test(over) && other.bag.read() === null, `"${over}"`);
		other.bag.set({ ...RUBBER, x: 0.16, y: 0.06, radius: 0.03 });
		const lumps = refused(() => other.solids.bind([0, 1, 2, 3]));
		check('lumps are refused beside a bag', /lumps and a bag/.test(lumps), `"${lumps}"`);
		const several = solver.createSimulation({ liquids: ['water'], fill: 0.4, ...PAGE });
		several.bags.set(rubber([{ x: 0.05, y: 0.05, radius: 0.028 }, { x: 0.15, y: 0.05, radius: 0.028 }]));
		several.solids.add(box(0.1, 0.15, 0.03, 0.03, 500));
		const piped = refused(() => several.pipes.set([{ flow: 0.003, capacity: 0.0005, inlets: [{ x: 0.1, y: 0.03, radius: 0.01 }], outlets: [{ x: 0.1, y: 0.17, radius: 0.01 }] }]));
		check('pipes are still refused beside several bags, with blocks or without', /pipes and several bags/.test(piped), `"${piped}"`);
	}
}

// 31. A bag of gas, a balloon (record 88). `gas: true` puts gas into the bag in place of liquid: no particles, and one pressure all
// through, which is one more unknown of the pressure solve and follows the gas's law (the area the gas takes times its pressure stays
// what it is). The bag is stepped with the liquid around it, which in the air is a liquid of no particles.
{
	const box = (x, y, width, height, density, more = {}) => ({ shape: 'box', x, y, width, height, density, ...more });
	const refused = (act) => { try { act(); return ''; } catch (error) { return error.message; } };
	const balloon = (x, y, more = {}) => ({ ...RUBBER, friction: 0.5, x, y, radius: 0.03, gas: true, ...more });
	/** How far the area of a bag of gas is off what its gas takes at its pressure, as a share. */
	const lawOff = (bag) => Math.abs((bag.area * (bag.gas.base + bag.gas.push)) / (bag.gas.amount * bag.gas.base) - 1);
	const speedOf = (bag) => { let vx = 0, vy = 0; for (let k = 0; k < bag.nodes; k += 1) { vx += bag.wx[k] / bag.nodes; vy += bag.wy[k] / bag.nodes; } return [vx, vy]; };
	/** The level of the water away from the bags: the highest particle within 30 mm of either wall. */
	/** How far the point lies within a block of `solids.read()` (m; negative: outside it), as in section 29. */
	const inBlock = (block, px, py) => { const c = block.corners, n = c.length; let least = Infinity; for (let k = 0; k < n; k += 1) { const [ax, ay] = c[k], [bx, by] = c[(k + 1) % n], ex = bx - ax, ey = by - ay, d = (ex * (py - ay) - ey * (px - ax)) / Math.hypot(ex, ey); if (d < least) least = d; } return least; };
	const levelOf = (simulation) => { const s = simulation.state; let top = 0; for (let p = 0; p < s.n; p += 1) if ((s.x[p] < 0.03 || s.x[p] > 0.17) && s.y[p] > top) top = s.y[p]; return top; };
	{
		// In the air: it falls as a body does, lies on the floor, and its gas keeps the law.
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0 });
		simulation.bag.set(balloon(0.1, 0.12));
		const first = simulation.bag.read();
		run(simulation, 12);
		const falling = speedOf(simulation.bag.read())[1];
		run(simulation, 468);
		const read = simulation.bag.read(), radius = around(read) / (2 * Math.PI);
		check('a bag of gas holds no particles, falls as a body does and lies on the floor', first.gas !== null && first.particles === 0 && simulation.state.n === 0 && Math.abs(falling + 0.981) < 0.002 && read.speed < 0.002 && Math.min(...read.y) < 0.002 && simulation.stats.unconverged === 0,
			`after 0.1 s it falls at ${(falling * -1000).toFixed(1)} mm/s (981), after 4 s it lies ${((Math.max(...read.x) - Math.min(...read.x)) * 1000).toFixed(1)} x ${((Math.max(...read.y) - Math.min(...read.y)) * 1000).toFixed(1)} mm at ${(read.speed * 1000).toFixed(2)} mm/s`);
		check('its gas keeps the law (the area it takes times its pressure), and presses as the membrane pulls', lawOff(read) < 1e-6 && Math.abs(read.gas.push / (read.tension.mean / radius) - 1) < 0.1 && read.pressure.mean === read.gas.push,
			`area ${(read.area * 1e4).toFixed(3)} cm2 at ${read.gas.push.toFixed(1)} Pa over ${read.gas.base} Pa holds ${(read.gas.amount * 1e4).toFixed(3)} cm2 at the base (off by ${lawOff(read).toExponential(1)}); pull ${read.tension.mean.toFixed(2)} N/m over ${(radius * 1000).toFixed(1)} mm is ${(read.tension.mean / radius).toFixed(1)} Pa`);
	}
	{
		// With the panes' rubbing (the page's boxes have it) its membrane rubs four times as hard as water: it falls slower.
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0, ...PAGE });
		simulation.bag.set(balloon(0.1, 0.12));
		run(simulation, 12);
		// (Twelve updates of a step each: the speed is cut by 1 / (1 + 4 x 0.5 / 120) and gains 9.81 / 120 m/s, in turn.)
		const keeps = 1 / (1 + (4 * 0.5) / 120), falling = -speedOf(simulation.bag.read())[1], expected = ((G / 120) * (1 - keeps ** 12)) / (1 - keeps);
		check('where water rubs on the panes, the membrane of a bag of gas rubs four times as hard', Math.abs(falling - expected) < 0.002 && expected < 0.9, `after 0.1 s it falls at ${(falling * 1000).toFixed(1)} mm/s (${(expected * 1000).toFixed(1)}; 981.0 without)`);
	}
	{
		// More gas, less gas, and gas let in and out.
		const sizes = [];
		for (const amount of [0.8, 1, 1.2, 1.5]) {
			const simulation = solver.createSimulation({ liquids: ['water'], fill: 0 });
			simulation.bag.set(balloon(0.1, 0.06, { amount }));
			run(simulation, 360);
			const read = simulation.bag.read();
			sizes.push([read.area, read.gas.push, lawOff(read), read.tension.mean]);
		}
		check('with more gas a bag is bigger and tighter', sizes.every(([area, push, off], k) => off < 1e-5 && (k === 0 || (area > sizes[k - 1][0] * 1.1 && push > sizes[k - 1][1] * 1.1))),
			sizes.map(([area, push, , pull], k) => `${[0.8, 1, 1.2, 1.5][k]}: ${(area * 1e4).toFixed(2)} cm2, ${push.toFixed(0)} Pa, ${pull.toFixed(1)} N/m`).join('; '));
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0 });
		simulation.bag.set(balloon(0.1, 0.06));
		run(simulation, 120);
		const before = simulation.bag.read();
		for (let update = 0; update < 120; update += 1) { simulation.bag.blow(before.gas.full / 240); simulation.update(down); }
		run(simulation, 120);
		const blown = simulation.bag.read();
		const left = simulation.bag.blow(-1);
		run(simulation, 240);
		const let_ = simulation.bag.read(), most = simulation.bag.blow(1);
		check('gas let in makes it bigger, and let out it keeps what holds its membrane taut', Math.abs(blown.gas.amount / before.gas.full - 1.5) < 1e-9 && Math.abs(blown.area / before.area - 1.5) < 0.01 && lawOff(blown) < 1e-4
			&& left === before.gas.least && Math.abs(left / before.gas.full - 1.1 / 1.25 ** 2) < 1e-9 && let_.tension.least > 0.5 && lawOff(let_) < 1e-4 && most === before.gas.most && Math.abs(most / before.gas.full - 3) < 1e-9 && simulation.stats.unconverged === 0,
			`half as much again: ${(before.area * 1e4).toFixed(2)} -> ${(blown.area * 1e4).toFixed(2)} cm2 at ${blown.gas.push.toFixed(0)} Pa; let out: ${(left / before.gas.full).toFixed(3)} of what filled it is left, ${(let_.area * 1e4).toFixed(2)} cm2, pull ${let_.tension.least.toFixed(2)} N/m at the least; at the most ${(most / before.gas.full).toFixed(1)} times`);
	}
	{
		// What does not go with it.
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.5 });
		const both = refused(() => simulation.bag.set(balloon(0.1, 0.05, { liquid: 'oil' })));
		const none = refused(() => simulation.bag.blow(0.0001));
		simulation.bag.set({ ...RUBBER, x: 0.1, y: 0.05, radius: 0.03, liquid: 'oil', immersed: true });
		const liquid = refused(() => simulation.bag.blow(0.0001));
		simulation.bag.set(balloon(0.1, 0.05));
		const pipe = refused(() => simulation.pipes.set([{ flow: 0.001, capacity: 0, inlets: [{ x: 0.05, y: 0.03, radius: 0.01 }], outlets: [{ bag: true, radius: 0.008 }] }]));
		const warm = refused(() => simulation.heat.set([{ x: 0.1, y: 0.05, radius: 0.02, power: 40, bag: true }]));
		const amount = refused(() => simulation.bag.blow(NaN));
		const beside = refused(() => simulation.pipes.set([{ flow: 0.002, capacity: 0.0005, inlets: [{ x: 0.05, y: 0.03, radius: 0.01 }], outlets: [{ x: 0.15, y: 0.17, radius: 0.01 }] }]));
		run(simulation, 240);
		const passed = simulation.pipes.read().pipes[0];
		check('a bag holds liquid or gas, gas is let into a bag of gas alone, and no pipe or point of heat goes into one', /liquid or gas/.test(both) && /bag of gas/.test(none) && /bag of gas/.test(liquid) && /bag of gas/.test(pipe) && /bag of gas/.test(warm) && /m\^2/.test(amount),
			[both, none, liquid, pipe, warm, amount].map((said) => (said ? 1 : 0)).join(''));
		check('a pump works beside a bag of gas', beside === '' && simulation.stats.unconverged === 0 && simulation.bag.read().gas !== null && lawOff(simulation.bag.read()) < 0.01, `refused: "${beside}"; ${JSON.stringify(passed).slice(0, 80)}`);
	}
	{
		// In water: it comes up, and floats with nearly all of it above the water.
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.5, ...PAGE });
		simulation.bag.set(balloon(0.1, 0.05));
		const all = simulation.state.n;
		const kept = watch(simulation, 720, down);
		const read = simulation.bag.read(), level = levelOf(simulation), [, my] = middle(read), lowest = Math.min(...read.y);
		check('in water a bag of gas comes up and floats, nearly all of it above the water', simulation.state.n === all && level - lowest > 0.001 && level - lowest < 0.012 && my > level + 0.015 && kept.entered < 0.0015 && lawOff(read) < 1e-3 && simulation.stats.unconverged === 0,
			`the water stands at ${(level * 1000).toFixed(1)} mm, the bag reaches ${((level - lowest) * 1000).toFixed(1)} mm into it with its middle ${((my - level) * 1000).toFixed(1)} mm above; liquid ${(kept.entered * 1000).toFixed(2)} mm within the bag at most; ${read.gas.push.toFixed(0)} Pa`);
	}
	{
		// Set on still water it stays where it is. (Flooded from the cells at the surface, the thin cells along its sides sent it along the water at 60 to 120 mm/s, from wall to wall, for good.)
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.4, ...PAGE });
		simulation.bag.set(balloon(0.1, 0.112));
		run(simulation, 480);
		const [x0] = middle(simulation.bag.read());
		let fastest = 0, furthest = 0;
		run(simulation, 720, down, () => { const read = simulation.bag.read(); fastest = Math.max(fastest, Math.abs(speedOf(read)[0])); furthest = Math.max(furthest, Math.abs(middle(read)[0] - x0)); });
		check('set on still water, a bag of gas stays where it is', fastest < 0.02 && furthest < 0.01 && simulation.stats.unconverged === 0, `from the fifth second to the tenth it goes along at ${(fastest * 1000).toFixed(1)} mm/s at the most and strays ${(furthest * 1000).toFixed(1)} mm`);
	}
	{
		// Held under water: smaller by its gas's law, visibly where the air is thin.
		const trap = [box(0.1, 0.1, 0.09, 0.01, 2000, { fixed: true }), box(0.06, 0.075, 0.01, 0.04, 2000, { fixed: true }), box(0.14, 0.075, 0.01, 0.04, 2000, { fixed: true })];
		const told = [];
		for (const atmosphere of [0, 5066]) {
			const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.7, ...PAGE, ...(atmosphere > 0 ? { atmosphere } : {}) });
			simulation.bag.set(balloon(0.1, 0.04));
			simulation.solids.set(trap);
			const first = simulation.bag.read();
			// (What the gas must press with: as the water does at the bag's lowest point, and as the membrane's pull does over its bend there —
			// the circle through the lowest node and the nodes three to either side. Both as means over the last second: the pressure of a
			// gas as stiff as the real atmosphere's goes up and down by a fifth with a quarter of a per cent of the bag's area.)
			let off = 0, push = 0, deep = 0;
			run(simulation, 600, down, (update) => {
				if (update < 480) return;
				const now = simulation.bag.read(), n = now.nodes;
				let k = 0; for (let q = 1; q < n; q += 1) if (now.y[q] < now.y[k]) k = q;
				const a = (k - 3 + n) % n, b = (k + 3) % n, ax = now.x[a], ay = now.y[a], bx = now.x[k], by = now.y[k], cx = now.x[b], cy = now.y[b];
				const bend = Math.abs(2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))) / (Math.hypot(ax - bx, ay - by) * Math.hypot(bx - cx, by - cy) * Math.hypot(cx - ax, cy - ay));
				off = Math.max(off, lawOff(now)); push += now.gas.push / 120; deep += (998.2 * G * (levelOf(simulation) - now.y[k]) + now.tension.mean * bend) / 120;
			});
			const read = simulation.bag.read();
			told.push({ base: read.gas.base, area: read.area / first.area, push, deep, off, unconverged: simulation.stats.unconverged, top: Math.max(...read.y) });
		}
		check('held under water a bag of gas is smaller by its gas\'s law: hardly at the real atmosphere, by a seventh at a twentieth of it',
			told.every((one) => one.off < 0.005 && one.unconverged === 0 && one.top > 0.09 && Math.abs(one.push / one.deep - 1) < 0.05) && told[0].base === 101325 && told[1].base === 5066 && told[0].area > 0.98 && told[0].area < 1 && told[1].area > 0.8 && told[1].area < 0.9,
			told.map((one) => `at ${one.base} Pa: ${(one.area * 100).toFixed(1)}% of its area, ${one.push.toFixed(0)} Pa over the last second (the water at its lowest point and its pull over its bend there: ${one.deep.toFixed(0)}), off the law by ${(one.off * 100).toFixed(2)}%`).join('; '));
	}
	{
		// A tall block between two posts, a piston, laid on it in the air: its gas bears the block, and gives by its law.
		const told = [];
		for (const atmosphere of [0, 5066]) {
			const simulation = solver.createSimulation({ liquids: ['water'], fill: 0, ...PAGE, ...(atmosphere > 0 ? { atmosphere } : {}) });
			simulation.bag.set(balloon(0.1, 0.031));
			simulation.solids.set([box(0.1, 0.092, 0.08, 0.05, 2000), box(0.0525, 0.05, 0.01, 0.096, 2000, { fixed: true }), box(0.1475, 0.05, 0.01, 0.096, 2000, { fixed: true })]);
			const first = simulation.bag.read();
			let node = 0;
			run(simulation, 720, down, (update) => { if (update % 10 !== 9) return; const bag = simulation.bag.read(); for (const block of simulation.solids.read().blocks) for (let k = 0; k < bag.nodes; k += 1) node = Math.max(node, inBlock(block, bag.x[k], bag.y[k])); });
			const read = simulation.bag.read(), piston = simulation.solids.read().blocks[0];
			// (Along how much of the block the membrane lies: the nodes within a film and a half of it.)
			let left = Infinity, right = -Infinity;
			for (let k = 0; k < read.nodes; k += 1) if (-inBlock(piston, read.x[k], read.y[k]) < 0.0008) { left = Math.min(left, read.x[k]); right = Math.max(right, read.x[k]); }
			told.push({ base: read.gas.base, y: piston.y, speed: Math.hypot(piston.vx, piston.vy), push: read.gas.push, alone: first.gas.push, bears: read.gas.push * (right - left), area: read.area / first.area, off: lawOff(read), node, unconverged: simulation.stats.unconverged });
		}
		const weight = 2000 * 0.08 * 0.05 * G;
		check('a block laid on a bag of gas is borne by its gas, which gives by its law',
			told.every((one) => one.y > 0.05 && one.speed < 0.001 && one.push > 3 * one.alone && Math.abs(one.bears / weight - 1) < 0.2 && one.off < 0.015 && one.node < 0.0005 && one.unconverged === 0) && told[0].area > 0.97 && told[1].area > 0.78 && told[1].area < 0.9 && told[1].y < told[0].y - 0.003,
			told.map((one) => `at ${one.base} Pa: the block lies at ${(one.y * 1000).toFixed(1)} mm; the gas at ${one.push.toFixed(0)} Pa (${one.alone.toFixed(0)} alone) bears ${one.bears.toFixed(1)} N/m of ${weight.toFixed(1)}; ${(one.area * 100).toFixed(1)}% of its area (off its law by ${(one.off * 100).toFixed(2)}%); a node ${(one.node * 1000).toFixed(2)} mm within a block at most`).join('; '));
	}
	{
		// Bags of gas, a bag of liquid and blocks in three liquids, shaken.
		// (Record 89: this check and the next did not shake their boxes until now. They took the time that `update` hands the pull, which is the time
		// since the box began, for the time into the update, and added it up: the phase of the shake ran away within a second, and the pull was up to
		// 1 g a different way at every step. Shaken for real, at nine shakes about 1 g and 2 Hz on two machines: here the gas is up to 1.6% off its
		// law for a moment (0.15% when jolted) and bags lie up to 0.6 mm in one another (they kept 0.33 mm apart); in the next, the bags in the thin
		// atmosphere are squeezed to 60% to 79% of their area (85% when jolted) and are up to 2.8% off the law, and those without an atmosphere to 96%.)
		const simulation = solver.createSimulation({ liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.5, ...PAGE });
		simulation.bags.set([balloon(0.05, 0.04, { radius: 0.025 }), balloon(0.15, 0.04), { ...RUBBER, friction: 0.5, x: 0.1, y: 0.12, radius: 0.03, liquid: 'syrup' }]);
		simulation.solids.set([box(0.04, 0.17, 0.03, 0.03, 500), box(0.16, 0.17, 0.04, 0.02, 2000)]);
		const all = simulation.state.n;
		let off = 0;
		const kept = { nearest: Infinity, entered: 0, out: 0 };
		const steps = run(simulation, 720, shake(1, 2), (update) => {
			kept.nearest = Math.min(kept.nearest, simulation.bags.nearest);
			if (update % 10 !== 9) return;
			for (const bag of simulation.bags.read()) if (bag.gas) off = Math.max(off, lawOff(bag));
			const stray = strays(simulation); kept.entered = Math.max(kept.entered, stray.entered); kept.out = Math.max(kept.out, stray.out);
		});
		check('two bags of gas, a bag of syrup and two blocks in three liquids, shaken: nothing is lost or mixed', simulation.state.n === all && off < 0.03 && kept.nearest > -0.001 && kept.entered < 0.003 && kept.out < 0.003 && simulation.stats.unconverged === 0,
			`the gas's law off by ${(off * 100).toFixed(2)}% at most, bags ${(kept.nearest * 1000).toFixed(2)} mm apart at the nearest, liquid ${(kept.entered * 1000).toFixed(2)} mm within a bag that is not its own and ${(kept.out * 1000).toFixed(2)} mm outside its own; ${steps} steps an update at most`);
	}
	{
		// Several bags in a box with an atmosphere (until this record they were refused there): the bags of gas count their gas from it, and give more where it is thin.
		const least = [];
		for (const atmosphere of [0, 5066]) {
			const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.6, ...PAGE, ...(atmosphere > 0 ? { atmosphere } : {}) });
			simulation.bags.set([balloon(0.05, 0.04, { radius: 0.028 }), balloon(0.15, 0.04, { radius: 0.028 }), { ...RUBBER, friction: 0.5, x: 0.1, y: 0.1, radius: 0.028, liquid: 'syrup' }]);
			const all = simulation.state.n, first = simulation.bags.read().map((bag) => bag.area);
			let low = Infinity, off = 0;
			run(simulation, 480, shake(1, 2), (update) => { if (update % 5 !== 4) return; const read = simulation.bags.read(); for (const k of [0, 1]) { low = Math.min(low, read[k].area / first[k]); off = Math.max(off, lawOff(read[k])); } });
			least.push({ base: simulation.bags.read()[0].gas.base, low, off, kept: simulation.state.n === all, unconverged: simulation.stats.unconverged, bodies: simulation.bodies.read().list.length });
		}
		check('two bags of gas and a bag of syrup, shaken, in a box without an atmosphere and in one with a thin one: the gas counts from it, and gives more', least.every((one) => one.kept && one.unconverged === 0 && one.off < 0.05 && one.bodies === 0)
			&& least[0].base === 101325 && least[1].base === 5066 && least[0].low > 0.94 && least[1].low < 0.9 && least[1].low > 0.5, least.map((one) => `counted from ${one.base} Pa: ${(one.low * 100).toFixed(1)}% of their area at the least, off the law by ${(one.off * 100).toFixed(2)}% at most`).join('; '));
	}
	{
		// A bag of gas leaves nothing behind: the box after it runs as in a module that never had one.
		const options = { liquids: ['water'], fill: 0.5, ...PAGE }, list = rubber([{ x: 0.07, y: 0.05, radius: 0.028, liquid: 'oil' }, { x: 0.13, y: 0.05, radius: 0.028, liquid: 'syrup' }]);
		const used = await load('./mac-apic.mjs', 'after-gas'), fresh = await load('./mac-apic.mjs', 'never-gas');
		const first = used.createSimulation({ liquids: ['water'], fill: 0.6, ...PAGE });
		first.bags.set([balloon(0.06, 0.05), balloon(0.14, 0.05, { amount: 1.4 })]);
		first.solids.set([box(0.1, 0.15, 0.04, 0.02, 2000)]);
		run(first, 120, shake(1, 2));
		const one = used.createSimulation(options), other = fresh.createSimulation(options);
		one.bags.set(list); other.bags.set(list);
		const at = firstDifference(one, other, shake(0.5, 2), 180);
		check('after a box with bags of gas, a box with bags of liquid runs the same bits as in a module that had none', at < 0, at < 0 ? '' : `differs at update ${at}`);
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
		// Several bags in water: the helpers work on the first bag's liquid and on the liquid around; the further bags' liquids are the first thread's.
		const options = { liquids: ['water'], fill: 0.45, ...PAGE };
		const list = rubber([{ x: 0.07, y: 0.05, radius: 0.028, liquid: 'oil' }, { x: 0.13, y: 0.05, radius: 0.028, liquid: 'syrup' }, { x: 0.1, y: 0.12, radius: 0.028, liquid: 'oil' }]);
		const one = solver.createSimulation(options), many = shared.createSimulation(options);
		one.bags.set(list); many.bags.set(list);
		many.threads.use(wanted, true);
		const at = firstDifference(one, many, shake(0.3, 1), 180);
		many.threads.use(0, false);
		check(`with ${wanted} helper(s), the same bits as one thread: three bags in water, shaken`, at < 0, at < 0 ? '' : `differs at update ${at}`);
	}
	{
		// Bags and blocks in water (record 86): the blocks are the first thread's, as they are without bags.
		const options = { liquids: ['water'], fill: 0.5, ...PAGE };
		const list = rubber([{ x: 0.06, y: 0.045, radius: 0.03, liquid: 'oil' }, { x: 0.14, y: 0.045, radius: 0.03, liquid: 'syrup' }]);
		const blocks = [{ shape: 'box', x: 0.05, y: 0.14, width: 0.03, height: 0.03, density: 500 }, { shape: 'box', x: 0.12, y: 0.15, width: 0.03, height: 0.02, density: 2000 }];
		const one = solver.createSimulation(options), many = shared.createSimulation(options);
		one.bags.set(list); many.bags.set(list); one.solids.set(blocks); many.solids.set(blocks);
		many.threads.use(wanted, true);
		const at = firstDifference(one, many, shake(0.5, 2), 240);
		many.threads.use(0, false);
		check(`with ${wanted} helper(s), the same bits as one thread: two bags and two blocks in water, shaken`, at < 0, at < 0 ? '' : `differs at update ${at}`);
	}
	{
		// A bag of gas, a bag of liquid and a block in water (record 88): the bag of gas has no liquid for a thread to work on.
		const options = { liquids: ['water'], fill: 0.5, ...PAGE };
		const list = [{ ...RUBBER, friction: 0.5, x: 0.06, y: 0.045, radius: 0.03, gas: true }, { ...RUBBER, x: 0.14, y: 0.045, radius: 0.03, liquid: 'syrup' }];
		const blocks = [{ shape: 'box', x: 0.1, y: 0.15, width: 0.03, height: 0.03, density: 500 }];
		const one = solver.createSimulation(options), many = shared.createSimulation(options);
		one.bags.set(list); many.bags.set(list); one.solids.set(blocks); many.solids.set(blocks);
		many.threads.use(wanted, true);
		const at = firstDifference(one, many, shake(0.5, 2), 240);
		many.threads.use(0, false);
		check(`with ${wanted} helper(s), the same bits as one thread: a bag of gas, a bag of syrup and a block in water, shaken`, at < 0, at < 0 ? '' : `differs at update ${at}`);
	}
	for (const worker of workers) await worker.terminate();
} else console.log('skip helper threads: no SharedArrayBuffer here');

console.log(failures === 0 ? 'all checks passed' : `${failures} checks FAILED`);
process.exit(failures === 0 ? 0 : 1);
