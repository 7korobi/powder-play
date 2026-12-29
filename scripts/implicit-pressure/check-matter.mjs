// Checks the prototype (mac-apic.mjs) for the matter that holds together: lumps of grains (ledger record 77), lumps
// that take grains in and let them go (record 78), freezing and melting (record 79), and lumps that join, part and
// break (record 80), each as hard to break as what it is made of (record 82). The sections keep the numbers they had in check-solver.mjs, where the first three were up to
// record 79; that file checks the rest of the solver.
// Run it after changing the solver:
//
//   node scripts/implicit-pressure/check-matter.mjs
//
// (check-viewer.mjs checks the page's engine on top of both.)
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
// 22. A lump changes (record 78): it takes particles of the box in and lets grains go, and is then the lump of the grains it holds — its
// shape, its weight and its movement follow, it keeps its place among the blocks, its frame, what pulls it and what is pinned to it, and
// nothing of the momentum is lost. (Freezing and melting, sticking and breaking are made of these two.)
{
	const run = (simulation, updates, pull = down) => { let most = 0; for (let update = 0; update < updates; update += 1) most = Math.max(most, simulation.update(pull)); return most; };
	const refused = (act) => { try { act(); return false; } catch { return true; } };
	const three = () => solver.createSimulation({ liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.6 });
	const pick = (simulation, test) => { const s = simulation.state, list = []; for (let p = 0; p < s.n - s.bound; p += 1) if (test(s.x[p], s.y[p])) list.push(p); return list; };
	const behind = (corners, x, y) => { let least = Infinity; for (let k = 0; k < corners.length; k += 1) { const [ax, ay] = corners[k], [bx, by] = corners[(k + 1) % corners.length], ex = bx - ax, ey = by - ay; least = Math.min(least, ((x - ax) * -ey + (y - ay) * ex) / Math.hypot(ex, ey)); } return least; };
	/** The mass, the momentum and the turning about the box's corner of the box's own particles and of the blocks (a lump's grains are in its block). */
	const moving = (simulation) => {
		const s = simulation.state, read = simulation.solids.read(); let m = 0, px = 0, py = 0, turn = 0;
		for (let p = 0; p < s.n - s.bound; p += 1) { const w = s.density[p] * AREA; m += w; px += w * s.vx[p]; py += w * s.vy[p]; turn += w * (s.x[p] * s.vy[p] - s.y[p] * s.vx[p]); }
		if (read) for (const b of read.blocks) { m += b.mass; px += b.mass * b.vx; py += b.mass * b.vy; turn += b.mass * (b.x * b.vy - b.y * b.vx) + b.inertia * b.spin; }
		return { m, px, py, turn };
	};
	/** How far outside its lump's shape a bound grain's middle lies at the most (the shape has twelve corners at most and takes the grains' room: a grain at its rim may look out by less than its radius). */
	const grainsOut = (simulation) => { const s = simulation.state, blocks = simulation.solids.read().blocks, from = s.n - s.bound; let out = 0; for (let q = 0; q < s.bound; q += 1) out = Math.max(out, -behind(blocks[s.lumps[q]].corners, s.x[from + q], s.y[from + q])); return out; };
	const boundAt = (simulation, places) => { const s = simulation.state, from = s.n - s.bound; let found = 0; for (const [x, y] of places) for (let q = 0; q < s.bound; q += 1) if (Math.hypot(s.x[from + q] - x, s.y[from + q] - y) < 1e-12) { found += 1; break; } return found; };
	/** The particles of the box that lie beside a lump, on one side of its middle, the nearest first. */
	const beside = (simulation, place, up, many) => {
		const s = simulation.state, b = simulation.solids.read().blocks[place], found = [];
		for (let p = 0; p < s.n - s.bound; p += 1) { if ((up ? s.y[p] < b.y : s.y[p] > b.y) || Math.abs(s.x[p] - b.x) > 0.02) continue; const d = -behind(b.corners, s.x[p], s.y[p]); if (d < 0.004) found.push([d, p]); }
		return found.sort((a, c) => a[0] - c[0]).slice(0, many).map(([, p]) => p);
	};
	/** A lump's own grains that lie furthest up or down, as places among the bound grains. */
	const outermost = (simulation, up, many) => { const s = simulation.state, from = s.n - s.bound, found = []; for (let q = 0; q < s.bound; q += 1) found.push([up ? -s.y[from + q] : s.y[from + q], q]); return found.sort((a, c) => a[0] - c[0]).slice(0, many).map(([, q]) => q); };
	{
		// Taking in, and letting the same grains go: counts, room, places, momentum, frame.
		const simulation = three(), s = simulation.state;
		run(simulation, 90, shake(0.3, 2));
		const place = simulation.solids.bind(pick(simulation, (x, y) => Math.abs(x - 0.1) < 0.015 && Math.abs(y - 0.06) < 0.01));
		run(simulation, 30, shake(0.3, 2));
		const before = simulation.solids.read().blocks[place], all = s.n, from = s.n - s.bound, lay = Array.from({ length: s.bound }, (_, q) => [s.x[from + q], s.y[from + q]]);
		const more = pick(simulation, (x, y) => { const rx = (x - before.x) * before.cos + (y - before.y) * before.sin, ry = (y - before.y) * before.cos - (x - before.x) * before.sin; return Math.abs(rx) < 0.016 && ry > 0.008 && ry < 0.018; });
		const taken = more.map((p) => [s.x[p], s.y[p]]), was = moving(simulation);
		const held = simulation.solids.grow(place, more), grown = simulation.solids.read().blocks[place], now = moving(simulation);
		check('a lump takes particles of the box in and is the lump of all its grains', held === lay.length + more.length && grown.grains === held && s.bound === held && s.n === all && more.length > 20 && boundAt(simulation, lay) === lay.length && boundAt(simulation, taken) === taken.length && grainsOut(simulation) < 0.5 * 0.0025, `${lay.length} + ${more.length} grains, all where they were`);
		check('grown, it takes the room of its grains and keeps its frame', Math.abs(grown.area - held * AREA) < 1e-6 * grown.area && grown.corners.length <= 12 && grown.turned === before.turned && Math.abs(grown.cos - before.cos) < 1e-12 && Math.abs(grown.sin - before.sin) < 1e-12 && grown.area > before.area, `${(before.area * 1e6).toFixed(2)} -> ${(grown.area * 1e6).toFixed(2)} mm^2 for ${held} grains`);
		check('nothing of the momentum is lost when a lump takes grains in', Math.abs(now.m - was.m) < 1e-9 * was.m && Math.abs(now.px - was.px) < 1e-9 * was.m && Math.abs(now.py - was.py) < 1e-9 * was.m && Math.abs(now.turn - was.turn) < 1e-5 * was.m, `momentum off by (${(now.px - was.px).toExponential(1)}, ${(now.py - was.py).toExponential(1)}), turning by ${(now.turn - was.turn).toExponential(1)}, of ${was.m.toFixed(1)} kg`);
		const f2 = s.n - s.bound, going = []; for (let q = 0; q < s.bound; q += 1) if (taken.some(([x, y]) => Math.hypot(s.x[f2 + q] - x, s.y[f2 + q] - y) < 1e-12)) going.push(q);
		const mid = moving(simulation), left = simulation.solids.shed(place, going), shrunk = simulation.solids.read().blocks[place], end = moving(simulation);
		let free = 0, apart = 0;
		for (let p = s.n - s.bound - going.length; p < s.n - s.bound; p += 1) { if (taken.some(([x, y]) => Math.hypot(s.x[p] - x, s.y[p] - y) < 1e-12)) free += 1; }
		check('a lump lets grains go: they are particles of the box where they lay, and it is the lump of the rest', left === lay.length && shrunk.grains === left && s.bound === left && s.n === all && free === going.length && boundAt(simulation, lay) === lay.length && Math.abs(shrunk.area - left * AREA) < 1e-6 * shrunk.area && grainsOut(simulation) < 0.5 * 0.0025 && Math.hypot(shrunk.x - before.x, shrunk.y - before.y) < 0.0005, `${held} - ${going.length} grains; ${free} of them free where they lay; middle ${(Math.hypot(shrunk.x - before.x, shrunk.y - before.y) * 1000).toFixed(3)} mm from where it was before the two changes`);
		check('nothing of the momentum is lost when a lump lets grains go', Math.abs(end.m - mid.m) < 1e-9 * mid.m && Math.abs(end.px - mid.px) < 1e-9 * mid.m && Math.abs(end.py - mid.py) < 1e-9 * mid.m && Math.abs(end.turn - mid.turn) < 1e-5 * mid.m, `momentum off by (${(end.px - mid.px).toExponential(1)}, ${(end.py - mid.py).toExponential(1)}), turning by ${(end.turn - mid.turn).toExponential(1)}`);
		const most = run(simulation, 240);
		check('and the box goes on calmly after the two changes', most <= 3 && simulation.stats.unconverged === 0, `${most} steps an update at the most`);
	}
	{
		// What cannot be: nothing is changed. And a lump of which too little is left is let go.
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.5 }), s = simulation.state;
		const place = simulation.solids.bind(pick(simulation, (x, y) => Math.abs(x - 0.1) < 0.015 && Math.abs(y - 0.05) < 0.015));
		const tried = (attempt) => { const all = s.n, held = s.bound, was = JSON.stringify(simulation.solids.read().blocks[place]); return refused(attempt) && s.n === all && s.bound === held && JSON.stringify(simulation.solids.read().blocks[place]) === was; };
		const said = [tried(() => simulation.solids.grow(place, pick(simulation, (x, y) => Math.abs(x - 0.17) < 0.005 && Math.abs(y - 0.05) < 0.01))), tried(() => simulation.solids.grow(place, pick(simulation, (x, y) => Math.abs(y - 0.05) < 0.012 && Math.abs(x - 0.1) < 0.07))), tried(() => simulation.solids.grow(place, [])), tried(() => simulation.solids.grow(place, [99999])), tried(() => simulation.solids.shed(place, [99999])), tried(() => simulation.solids.shed(place, [])), tried(() => simulation.solids.grow(3, [1, 2])), tried(() => simulation.solids.shed(3, [0]))];
		check('a change that cannot be is refused and changes nothing (grains apart from the lump, too wide a lump, no grains, grains that are not there, no lump)', said.every(Boolean), said.every(Boolean) ? '' : `refused: ${said.join(', ')}`);
		const small = solver.createSimulation({ liquids: ['water'], fill: 0.5 }), t = small.state, counts = [];
		small.solids.bind(pick(small, (x, y) => Math.abs(x - 0.1) < 0.006 && Math.abs(y - 0.05) < 0.006));
		const first = t.bound;
		for (let round = 0; round < 12 && small.solids.read() !== null; round += 1) counts.push(small.solids.shed(0, outermost(small, true, 1)));
		check('a lump of which too little is left to be one is let go whole', first === 16 && counts.join(',') === '15,14,13,12,0' && small.solids.read() === null && t.bound === 0 && t.n === 3200, `grains left after each grain let go: ${counts.join(', ')}`);
	}
	{
		// A pin and a pull stay through a change.
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.6 }), s = simulation.state;
		for (const p of pick(simulation, (x, y) => Math.abs(x - 0.1) < 0.02 && Math.abs(y - 0.08) < 0.01)) s.density[p] = 2500;
		const place = simulation.solids.bind(pick(simulation, (x, y) => Math.abs(x - 0.1) < 0.02 && Math.abs(y - 0.08) < 0.01));
		simulation.solids.join([{ a: null, b: place, x: 0.085, y: 0.08 }]);
		run(simulation, 360);
		const before = simulation.solids.read().blocks[place];
		const held = simulation.solids.grow(place, pick(simulation, (x, y) => { const rx = (x - before.x) * before.cos + (y - before.y) * before.sin, ry = (y - before.y) * before.cos - (x - before.x) * before.sin; return rx > 0.02 && rx < 0.03 && Math.abs(ry) < 0.01; }));
		const pin = simulation.solids.read().joints[0], most = run(simulation, 360), end = simulation.solids.read();
		check('a pinned lump hangs from its pin through a change', held > before.grains + 15 && Math.hypot(pin.x - 0.085, pin.y - 0.08) < 1e-9 && pin.off < 1e-9 && Math.hypot(end.joints[0].x - 0.085, end.joints[0].y - 0.08) < 1e-6 && end.joints[0].off < 1e-6 && end.blocks[place].y < 0.07 && most <= 3 && simulation.stats.unconverged === 0, `${before.grains} -> ${held} grains; the pin's two points ${(pin.off * 1e6).toExponential(1)} um apart at the change, ${(end.joints[0].off * 1e6).toExponential(1)} um three seconds on`);
		const other = solver.createSimulation({ liquids: ['water'], fill: 0.6 }), t = other.state;
		for (const p of pick(other, (x, y) => Math.abs(x - 0.1) < 0.015 && Math.abs(y - 0.03) < 0.01)) t.density[p] = 2500;
		other.solids.bind(pick(other, (x, y) => Math.abs(x - 0.1) < 0.015 && Math.abs(y - 0.03) < 0.01));
		run(other, 120);
		const lying = other.solids.read().blocks[0];
		other.solids.pull(0, { x: 0.1, y: 0.09, at: { x: lying.x + 0.01, y: lying.y } });
		run(other, 240);
		const hung = other.solids.read().blocks[0], grown = other.solids.grow(0, pick(other, (x, y) => behind(hung.corners, x, y) > -0.004));
		const now = other.solids.read().blocks[0], on = run(other, 240), then = other.solids.read().blocks[0];
		check('a pulled lump stays pulled through a change', hung.pulled && now.pulled && then.pulled && grown > hung.grains + 30 && hung.y > 0.07 && then.y > 0.07 && Math.abs(then.x - 0.1) < 0.005 && on <= 3, `${hung.grains} -> ${grown} grains; middle at (${(hung.x * 1000).toFixed(1)}, ${(hung.y * 1000).toFixed(1)}) before, (${(then.x * 1000).toFixed(1)}, ${(then.y * 1000).toFixed(1)}) two seconds after`);
	}
	{
		// Growing and shrinking for seconds: a light lump that floats on the oil, a heavy one that lies on the floor.
		for (const [name, density, at, up] of [['a light lump that floats', 500, [0.1, 0.11], false], ['a heavy lump that lies on the floor', 2500, [0.1, 0.012], true]]) {
			const simulation = three(), s = simulation.state;
			for (const p of pick(simulation, (x, y) => Math.abs(x - at[0]) < 0.015 && Math.abs(y - at[1]) < 0.01)) s.density[p] = density;
			const place = simulation.solids.bind(pick(simulation, (x, y) => Math.abs(x - at[0]) < 0.015 && Math.abs(y - at[1]) < 0.01)), first = s.bound, all = s.n, mass = moving(simulation).m;
			let most = run(simulation, 480), jump = 0;
			for (let update = 0; update < 360; update += 1) {
				if (update % 6 === 0) { const b = simulation.solids.read().blocks[place]; simulation.solids.grow(place, beside(simulation, place, up, 4)); const n = simulation.solids.read().blocks[place]; jump = Math.max(jump, Math.hypot(n.vx - b.vx, n.vy - b.vy)); }
				most = Math.max(most, simulation.update(down));
			}
			const grown = s.bound, wet = (() => { const b = simulation.solids.read().blocks[place]; let deep = 0; for (let p = 0; p < s.n - s.bound; p += 1) deep = Math.max(deep, behind(b.corners, s.x[p], s.y[p])); return deep; })();
			most = Math.max(most, run(simulation, 360));
			const rest = simulation.solids.read().blocks[place];
			for (let update = 0; update < 360; update += 1) { if (update % 6 === 0) simulation.solids.shed(place, outermost(simulation, up, 4)); most = Math.max(most, simulation.update(down)); }
			check(`${name} grows and shrinks for seconds, and the box stays calm`, first === 96 && grown === 336 && s.bound === 96 && s.n === all && most <= 2 && simulation.stats.unconverged === 0 && jump < 0.002 && wet < 0.5 * 0.0025 && grainsOut(simulation) < 0.5 * 0.0025 && Math.abs(moving(simulation).m - mass) < 1e-9 * mass && (!up || Math.hypot(rest.vx, rest.vy) < 0.0005), `${first} -> ${grown} -> ${s.bound} grains in 120 changes; ${most} steps an update at the most; its speed jumps by ${(jump * 1000).toFixed(2)} mm/s at a change at the most; liquid ${(wet * 1000).toFixed(2)} mm deep in it when grown, a grain's middle ${(grainsOut(simulation) * 1000).toFixed(2)} mm outside it at the most at the end${up ? `; grown, it lies at ${(Math.hypot(rest.vx, rest.vy) * 1000).toFixed(2)} mm/s` : ''}`);
		}
	}
}
// 23. Freezing and melting (record 79; `options.freezing`). Water that has given its heat of fusion is ice: grains that hold together as
// lumps, which take in what freezes against them and let go what melts. The heat is counted on one scale through both, so none is made or lost.
{
	const run = (simulation, updates, pull = down) => { let most = 0; for (let update = 0; update < updates; update += 1) most = Math.max(most, simulation.update(pull)); return most; };
	const icy = (options = {}) => solver.createSimulation({ liquids: ['water'], fill: 0.6, freezing: true, ...options });
	const heatOf = (simulation) => { const s = simulation.state; let sum = 0; for (let p = 0; p < s.n; p += 1) sum += s.warmth[p]; return sum; };
	const kindsOf = (simulation) => { const s = simulation.state, counts = {}; for (let p = 0; p < s.n - s.bound; p += 1) { const name = simulation.kinds[s.kind[p]].name; counts[name] = (counts[name] ?? 0) + 1; } return counts; };
	const point = (power, x = 0.1, y = 0.105) => [{ x, y, radius: 0.02, power }];
	{
		// Without the option a point cools water to zero degrees, and nothing freezes: as before.
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.6 });
		simulation.heat.set(point(-80));
		run(simulation, 720);
		const heat = simulation.heat.read(), kinds = kindsOf(simulation);
		check('without `freezing` a point cools water to zero degrees and no further', heat.frozen === 0 && kinds.water === 3840 && simulation.solids.read() === null && Math.abs(heat.coolest) < 1e-9 && simulation.kinds.every(({ name }) => name !== 'ice'), `coolest ${heat.coolest.toFixed(2)} C after 6 s`);
	}
	{
		// A point at the surface: ice, in a lump that floats there. Then the point is taken away, and a point warms: all of it melts.
		// (Boiling is off here: the point that melts the ice would boil the water beside it as well.)
		const simulation = icy({ boiling: false }), s = simulation.state;
		simulation.heat.set(point(-80));
		const most = run(simulation, 960), heat = simulation.heat.read(), kinds = kindsOf(simulation), read = simulation.solids.read(), lump = read?.blocks[0];
		check('with `freezing`, water that a point cools turns to ice, and the ice holds together as a lump', heat.frozen > 200 && heat.melted === 0 && s.bound > 200 && read.blocks.length === 1 && lump.grains === s.bound && Math.abs(lump.density - 917) < 1e-6 && (kinds.ice ?? 0) < 20 && s.n === 3840 && most <= 2 && simulation.stats.unconverged === 0 && heat.coolest > -40.001, `${heat.frozen} particles frozen in 8 s, ${s.bound} of them in a lump of ${lump?.density.toFixed(1)} kg/m^3, ${kinds.ice ?? 0} loose; coolest ${heat.coolest.toFixed(1)} C`);
		check('the lump of ice floats at the surface', lump.y > 0.095 && lump.y < 0.118 && Math.abs(lump.x - 0.1) < 0.02 && Math.max(...lump.corners.map(([, y]) => y)) > 0.118, `middle at (${(lump.x * 1000).toFixed(1)}, ${(lump.y * 1000).toFixed(1)}) mm, top at ${(Math.max(...lump.corners.map(([, y]) => y)) * 1000).toFixed(1)} mm; the water was filled to 120`);
		simulation.heat.set(point(0));
		const kept = heatOf(simulation);
		run(simulation, 1200);
		const later = heatOf(simulation), melting = simulation.heat.read();
		check('through freezing and melting the box keeps its heat', Math.abs(later - kept) < 1e-6 * Math.abs(kept) && melting.melted > 20 && s.bound < lump.grains, `${kept.toFixed(3)} -> ${later.toFixed(3)} K of a particle in 10 s, while ${melting.melted} grains melted`);
		simulation.heat.set(point(150, 0.1, 0.09));
		let seconds = 0;
		while (seconds < 60 && (s.bound > 0 || (kindsOf(simulation).ice ?? 0) > 0)) { run(simulation, 120); seconds += 1; }
		const end = simulation.heat.read(), last = kindsOf(simulation);
		check('warmed, all of the ice melts: the box holds water alone again', s.bound === 0 && simulation.solids.read() === null && (last.ice ?? 0) === 0 && last.water === 3840 && end.melted === end.frozen && simulation.stats.unconverged === 0, `${end.melted} of ${end.frozen} melted, ${seconds} s after a point began to warm`);
	}
	{
		// A point low down: the ice rises as it forms, one lump after the other.
		const simulation = icy(), s = simulation.state;
		simulation.heat.set(point(-80, 0.1, 0.04));
		const most = run(simulation, 960), read = simulation.solids.read(), heat = simulation.heat.read();
		const up = read ? read.blocks.filter((b) => b.y > 0.09).length : 0;
		check('cooled low down, the ice rises to the surface as it forms, lump after lump', read !== null && read.blocks.length >= 3 && up >= 2 && read.blocks.every((b) => b.grains >= 12 && Math.abs(b.density - 917) < 1e-6) && most <= 3 && simulation.stats.unconverged === 0 && s.n === 3840, `${read?.blocks.length} lumps after 8 s, ${up} of them at the surface; ${heat.frozen} frozen, ${heat.melted} melted again on the way`);
		const hard = run(simulation, 360, shake(1, 1.5));
		check('a box with ice is shaken hard and stays whole', hard <= 8 && simulation.stats.unconverged === 0 && s.n === 3840, `${hard} steps an update at the most`);
	}
	{
		// Between oil and water.
		const simulation = solver.createSimulation({ liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.6, freezing: true }), s = simulation.state;
		simulation.heat.set(point(-80, 0.1, 0.06));
		run(simulation, 960);
		const read = simulation.solids.read(), lump = read?.blocks[0], kinds = kindsOf(simulation);
		check('in three liquids the water freezes alone, and its ice lies between the oil and the water', read !== null && read.blocks.length >= 1 && lump.grains > 100 && lump.y > 0.06 && lump.y < 0.09 && kinds.oil === 1280 && kinds.syrup === 1280 && simulation.stats.unconverged === 0, `a lump of ${lump?.grains} grains with its middle at ${((lump?.y ?? 0) * 1000).toFixed(1)} mm (oil and water meet at 80)`);
	}
	{
		// Where sand and blocks do not go, nothing freezes.
		const round = solver.createSimulation({ liquids: ['water'], fill: 0.6, freezing: true, shape: 'circle' });
		round.heat.set(point(-80));
		run(round, 480);
		const inRound = round.heat.read();
		const aired = solver.createSimulation({ liquids: ['water'], fill: 0.6, freezing: true, atmosphere: 101325 });
		aired.heat.set(point(-80));
		run(aired, 480);
		const inAir = aired.heat.read();
		check('nothing freezes in the round box or under an atmosphere', inRound.frozen === 0 && Math.abs(inRound.coolest) < 1e-9 && inAir.frozen === 0 && Math.abs(inAir.coolest) < 1e-9, `coolest ${inRound.coolest.toFixed(2)} and ${inAir.coolest.toFixed(2)} C after 4 s under a point that cools`);
	}
	{
		// A lump takes part in the heat, whatever it is made of; and the room's temperature moves its warmth with the rest.
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.6 }), s = simulation.state, list = [];
		for (let p = 0; p < s.n; p += 1) if (Math.abs(s.x[p] - 0.1) < 0.015 && Math.abs(s.y[p] - 0.105) < 0.012) { s.density[p] = 500; list.push(p); }
		simulation.solids.bind(list);
		// (The point is under the lump, well clear of it: the water it warms rises to the lump.)
		simulation.heat.set([{ x: 0.1, y: 0.03, radius: 0.015, power: 100 }]);
		run(simulation, 600);
		let least = Infinity, most = -Infinity, mean = 0; for (let q = s.n - s.bound; q < s.n; q += 1) { least = Math.min(least, s.warmth[q]); most = Math.max(most, s.warmth[q]); mean += s.warmth[q] / s.bound; }
		check('heat passes into a lump from the liquid around it', least >= 0 && mean > 2 && most > 10 && most < 80 && simulation.heat.read().frozen === 0, `its grains are ${least.toFixed(1)} to ${most.toFixed(1)} K warmer, ${mean.toFixed(1)} on the whole, after 5 s over a point that warms the water`);
		const before = s.warmth[s.n - 1];
		simulation.options.ambient = 5; simulation.update(down);
		check('a change of the room\'s temperature counts a lump\'s warmth from the new one too', Math.abs(s.warmth[s.n - 1] - before - 15) < 1, `${before.toFixed(2)} -> ${s.warmth[s.n - 1].toFixed(2)} K over the room`);
	}
}
// 24. Lumps join, part and break (record 80). Two lumps become one lump where the grains of both can be one (`merge`). Two blocks of any
// kind are held together as one where they lie against each other (`weld`: two joints, so the pair has no way to turn) — a lump on a block,
// a body with a hollow. A lump parts along a line (`split`). A lump that is jolted harder than `options.lumpBreak` comes free of what holds
// it, or parts in two. Lumps of ice that lie against each other in the cold freeze together.
{
	const run = (simulation, updates, pull = down) => { let most = 0; for (let update = 0; update < updates; update += 1) most = Math.max(most, simulation.update(pull)); return most; };
	const reason = (act) => { try { act(); return ''; } catch (error) { return error.message; } };
	/** The places of the box's own particles in a rectangle, of one kind if a name is given. */
	const within = (simulation, [x0, x1, y0, y1], name) => { const s = simulation.state, list = []; for (let p = 0; p < s.n - s.bound; p += 1) if (s.x[p] >= x0 && s.x[p] < x1 && s.y[p] >= y0 && s.y[p] < y1 && (!name || simulation.kinds[s.kind[p]].name === name)) list.push(p); return list; };
	/** A box in which the particles of some rectangles are as light as ice and bound, a lump for each. (All are made light before the first is bound: after that the handle shows copies.) */
	const lumpsOf = (rectangles, options = {}) => {
		const simulation = solver.createSimulation({ liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.6, ...options });
		for (const rectangle of rectangles) for (const p of within(simulation, rectangle)) simulation.state.density[p] = 917;
		return { simulation, places: rectangles.map((rectangle) => simulation.solids.bind(within(simulation, rectangle))) };
	};
	const moving = (simulation) => { const s = simulation.state; let px = 0, py = 0; for (let p = 0; p < s.n; p += 1) { const m = s.density[p] * AREA; px += m * s.vx[p]; py += m * s.vy[p]; } return [px, py]; };
	/** Where the bound grains lie, in the order the handle shows them. */
	const grainsOf = (simulation) => { const s = simulation.state, from = s.n - s.bound; return Array.from({ length: s.bound }, (_, q) => [s.x[from + q], s.y[from + q], s.lumps[q]]); };
	const farthest = (one, other) => { let most = 0; for (let q = 0; q < one.length; q += 1) most = Math.max(most, Math.hypot(one[q][0] - other[q][0], one[q][1] - other[q][1])); return most; };
	const turnBetween = (blocks, a, b) => { const d = Math.atan2(blocks[b].sin, blocks[b].cos) - Math.atan2(blocks[a].sin, blocks[a].cos); return Math.atan2(Math.sin(d), Math.cos(d)); };
	/** A shaken stretch: the most the pins of the joints came apart (m), the most two blocks turned against each other (rad), the most steps in an update. */
	const held = (simulation, a, b, updates, pull) => {
		const from = turnBetween(simulation.solids.read().blocks, a, b); let off = 0, bend = 0, most = 0;
		for (let update = 0; update < updates; update += 1) { most = Math.max(most, simulation.update(pull)); const read = simulation.solids.read(); for (const joint of read.joints) off = Math.max(off, joint.off); bend = Math.max(bend, Math.abs(turnBetween(read.blocks, a, b) - from)); }
		return { off, bend, most };
	};
	const bodies = (read) => new Set(read.blocks.map((block) => block.body)).size;
	const LEFT = [0.07, 0.10, 0.06, 0.08], RIGHT = [0.10, 0.13, 0.06, 0.08], FAR = [0.14, 0.17, 0.06, 0.08];
	{
		// Two lumps become one: the grains of both, where they lie, with the room and the momentum of both.
		const { simulation, places: [a, b] } = lumpsOf([LEFT, RIGHT]);
		const before = simulation.solids.read().blocks, grains = grainsOf(simulation), was = moving(simulation);
		const place = simulation.solids.merge(b, a), read = simulation.solids.read(), now = moving(simulation), one = read.blocks[0];
		check('two lumps that lie against each other become one lump', place === 0 && read.blocks.length === 1 && one.grains === before[a].grains + before[b].grains && Math.abs(one.area - before[a].area - before[b].area) < 1e-12 && Math.abs(one.mass - before[a].mass - before[b].mass) < 1e-12 && one.age === 0,
			`${before[a].grains} + ${before[b].grains} grains in one of ${one.grains}, ${(one.area * 1e6).toFixed(2)} mm^2, ${one.corners.length} corners`);
		check('the grains lie where they lay, and the momentum is the same', farthest(grains, grainsOf(simulation)) < 1e-12 && Math.hypot(now[0] - was[0], now[1] - was[1]) < 1e-12, `moved ${farthest(grains, grainsOf(simulation)).toExponential(1)} m; momentum off ${Math.hypot(now[0] - was[0], now[1] - was[1]).toExponential(1)}`);
		const most = run(simulation, 240, shake(0.5, 2));
		check('the one lump holds its grains through a shake', simulation.state.bound === one.grains && simulation.solids.read().blocks.length === 1 && simulation.stats.unconverged === 0, `${most} steps an update at the most`);
	}
	{
		// What cannot be one lump is left as it was.
		const { simulation, places: [a, b] } = lumpsOf([LEFT, FAR]);
		const before = JSON.stringify(simulation.solids.read());
		const why = [reason(() => simulation.solids.merge(a, b)), reason(() => simulation.solids.merge(a, a)), reason(() => simulation.solids.merge(a, 5))];
		check('lumps that lie apart are not made one, and nothing changes', why.every((said) => said !== '') && JSON.stringify(simulation.solids.read()) === before && simulation.state.bound === 192, why[0]);
	}
	{
		// A lump parts along a line: the grains on either side are a lump each.
		const { simulation, places: [a] } = lumpsOf([[0.07, 0.13, 0.06, 0.08]]);
		const before = simulation.solids.read().blocks[a], grains = grainsOf(simulation), was = moving(simulation);
		const [rest, piece] = simulation.solids.split(a, { x: 0.1, y: 0.07, dx: 0, dy: 1 }), read = simulation.solids.read(), now = moving(simulation), after = grainsOf(simulation);
		// (The grains keep their places, but not their order among the bound: they are matched by where they lie.)
		const sides = after.every(([x, , lump]) => (x > 0.1) === (lump === piece)), lie = after.every(([x, y]) => grains.some(([wx, wy]) => Math.hypot(x - wx, y - wy) < 1e-12));
		check('a lump parts along a line into two lumps', rest === 0 && piece === 1 && read.blocks.length === 2 && read.blocks[rest].grains + read.blocks[piece].grains === before.grains && sides && Math.abs(read.blocks[rest].area + read.blocks[piece].area - before.area) < 1e-12,
			`${before.grains} grains in ${read.blocks[rest].grains} and ${read.blocks[piece].grains}`);
		check('its grains lie where they lay, and the momentum is the same', lie && Math.hypot(now[0] - was[0], now[1] - was[1]) < 1e-12 && read.blocks[rest].age === 0 && read.blocks[piece].age === 0, `momentum off ${Math.hypot(now[0] - was[0], now[1] - was[1]).toExponential(1)}`);
		const why = [reason(() => simulation.solids.split(rest, { x: 0.19, y: 0.07, dx: 0, dy: 1 })), reason(() => simulation.solids.split(rest, { x: 0.1, y: 0.07 })), reason(() => simulation.solids.split(7, { x: 0.1, y: 0.07, dx: 0, dy: 1 }))];
		check('a line that does not cross the lump parts nothing', why.every((said) => said !== '') && simulation.solids.read().blocks.length === 2 && simulation.state.bound === before.grains, why[0]);
	}
	{
		// A piece too thin to be a lump lies loose.
		const { simulation, places: [a] } = lumpsOf([[0.07, 0.13, 0.06, 0.08]]);
		const n = simulation.state.n, [rest, piece] = simulation.solids.split(a, { x: 0.125, y: 0.07, dx: 0, dy: 1 }), read = simulation.solids.read();
		check('a piece too thin to be a lump lies loose', rest === 0 && piece === -1 && read.blocks.length === 1 && read.blocks[0].grains === 176 && simulation.state.bound === 176 && simulation.state.n === n, `${read.blocks[0].grains} grains stay a lump, 16 lie loose`);
	}
	{
		// Two lumps held together move as one.
		const { simulation, places: [a, b] } = lumpsOf([LEFT, RIGHT]);
		const made = simulation.solids.weld(a, b), read = simulation.solids.read();
		check('two lumps that lie against each other are held together by two joints', made === 2 && read.joints.length === 2 && read.joints.every((joint) => joint.weld && joint.a === a && joint.b === b) && read.blocks[a].body === read.blocks[b].body && read.blocks.every((block) => block.grains === 96));
		// (Three rows hold a pair: a point, and the turn. With a fourth, that says what the three say, the ice came out with speeds that were no numbers.)
		simulation.update(down);
		check('a pair that is held together takes three rows', simulation.solids.read().rows === 3, `${simulation.solids.read().rows} rows`);
		const { off, bend, most } = held(simulation, a, b, 480, shake(0.5, 2));
		check('held together, they do not turn against each other in a shake', off < 30e-6 && bend < 0.002 && most <= 6 && simulation.stats.unconverged === 0, `pins ${(off * 1e6).toFixed(2)} um apart at the most; turned ${((bend * 180) / Math.PI).toFixed(3)} degrees; ${most} steps an update at the most`);
		// Other blocks set anew: what holds the two lumps stays, in their new places.
		simulation.solids.set([{ shape: 'box', width: 0.02, height: 0.02, x: 0.04, y: 0.15, density: 600 }]);
		const moved = simulation.solids.read();
		check('blocks that are set anew leave lumps held together', moved.blocks.length === 3 && moved.blocks[0].grains === 0 && moved.joints.length === 2 && moved.joints.every((joint) => joint.weld && joint.a === 1 && joint.b === 2 && joint.off < 1e-9) && moved.blocks[1].body === moved.blocks[2].body && moved.blocks[0].body === 0);
		const then = held(simulation, 1, 2, 240, shake(0.5, 2));
		check('and they move as one after it', then.off < 30e-6 && then.bend < 0.002 && simulation.stats.unconverged === 0, `pins ${(then.off * 1e6).toFixed(2)} um apart at the most`);
		const why = [reason(() => simulation.solids.weld(1, 2)), reason(() => simulation.solids.weld(0, 1)), reason(() => simulation.solids.weld(1, 1)), reason(() => simulation.solids.weld(1, 9))];
		check('what is held together already, or lies apart, is not held', why.every((said) => said !== '') && simulation.solids.read().joints.length === 2, `${why[0]}; ${why[1]}`);
		const gone = simulation.solids.unweld(1), free = simulation.solids.read();
		check('what holds them is taken away again', gone === 2 && free.joints.length === 0 && free.blocks[1].body !== free.blocks[2].body && free.blocks[1].age === 0 && free.blocks[2].age === 0 && simulation.solids.unweld(1) === 0);
	}
	{
		// A lump on a block of wood: held together, the two float as one.
		const simulation = solver.createSimulation({ liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.6 });
		for (const p of within(simulation, [0.07, 0.10, 0.09, 0.11])) simulation.state.density[p] = 917;
		const lump = simulation.solids.bind(within(simulation, [0.07, 0.10, 0.09, 0.11])), block = simulation.solids.add({ shape: 'box', width: 0.03, height: 0.02, x: 0.115, y: 0.1, density: 600 });
		const made = simulation.solids.weld(lump, block), { off, bend, most } = held(simulation, lump, block, 480, shake(0.5, 2)), read = simulation.solids.read();
		check('a lump and a block are held together too', made === 2 && read.blocks[lump].grains === 96 && read.blocks[block].grains === 0 && read.blocks[lump].body === read.blocks[block].body && off < 30e-6 && bend < 0.002 && simulation.stats.unconverged === 0,
			`pins ${(off * 1e6).toFixed(2)} um apart at the most; turned ${((bend * 180) / Math.PI).toFixed(3)} degrees; ${most} steps an update at the most`);
	}
	{
		// Three in a row: the middle one held to the right one, then made one with the left one. What held it holds the one lump.
		const { simulation, places: [a, b, c] } = lumpsOf([[0.04, 0.07, 0.06, 0.08], LEFT, RIGHT]);
		simulation.solids.weld(b, c);
		const one = simulation.solids.merge(a, b), read = simulation.solids.read();
		check('what held a lump holds the lump it becomes one with', one === 0 && read.blocks.length === 2 && read.blocks[0].grains === 192 && read.joints.length === 2 && read.joints.every((joint) => joint.weld && Math.min(joint.a, joint.b) === 0 && Math.max(joint.a, joint.b) === 1) && read.blocks[0].body === read.blocks[1].body);
		const { off, bend } = held(simulation, 0, 1, 240, shake(0.5, 2));
		check('and holds it through a shake', off < 30e-6 && bend < 0.002 && simulation.stats.unconverged === 0, `pins ${(off * 1e6).toFixed(2)} um apart at the most`);
	}
	{
		// An L of three: one over another, a third beside that. Held together through the lower one, the two others are one body with it.
		const { simulation, places: [low, top, side] } = lumpsOf([LEFT, [0.07, 0.10, 0.08, 0.10], RIGHT]);
		simulation.solids.weld(top, low); simulation.solids.weld(low, side);
		const why = reason(() => simulation.solids.weld(top, side)), read = simulation.solids.read();
		simulation.update(down);
		check('blocks held together through others are one body, are not held twice, and do not push each other', why !== '' && read.joints.length === 4 && bodies(read) === 1 && simulation.solids.read().rows === 6, `${why}; ${simulation.solids.read().rows} rows for the three`);
		// The upper one parts along an upright line: both halves still lie on the lower one, and stay held to it.
		const [rest, piece] = simulation.solids.split(top, { x: 0.085, y: 0.09, dx: 0, dy: 1 }), parted = simulation.solids.read();
		check('the pieces of a lump stay held to what they still lie against', rest >= 0 && piece >= 0 && parted.blocks.length === 4 && bodies(parted) === 1 && parted.joints.length === 6 && parted.joints.every((joint) => joint.weld) && !parted.joints.some((joint) => (joint.a === rest && joint.b === piece) || (joint.a === piece && joint.b === rest)),
			`${parted.blocks.map((block) => block.grains).join(', ')} grains; ${parted.joints.length} joints`);
	}
	{
		// A lump that lets go the grains next to the other no longer lies against it: what held the two goes.
		const { simulation, places: [a, b] } = lumpsOf([[0.06, 0.10, 0.06, 0.08], [0.10, 0.14, 0.06, 0.08]]);
		simulation.solids.weld(a, b);
		const near = () => { const s = simulation.state, from = s.n - s.bound, list = []; for (let q = 0; q < s.bound; q += 1) if (s.lumps[q] === a && s.x[from + q] > 0.094) list.push(q); return list; };
		const first = near(), left = simulation.solids.shed(a, first.slice(0, 8)), still = simulation.solids.read().joints.length;
		const then = simulation.solids.shed(a, near()), read = simulation.solids.read();
		check('what holds two blocks goes when they no longer lie against each other', first.length === 16 && left === 120 && still === 2 && then === 112 && read.joints.length === 0 && read.blocks[a].body !== read.blocks[b].body, `held with 8 grains gone; free with the two columns (5 mm) gone`);
	}
	{
		// A block has a number of its own, which stays while others come and go. A finger that holds a lump holds what it becomes.
		const { simulation, places: [first] } = lumpsOf([[0.04, 0.06, 0.06, 0.08], LEFT, RIGHT]);
		const ids = () => simulation.solids.read().blocks.map((block) => block.id), [, left, right] = ids();
		simulation.solids.loose(first);
		const moved = ids();
		simulation.solids.pull(1, { x: 0.12, y: 0.07, at: { x: 0.12, y: 0.07 } });
		const place = simulation.solids.merge(0, 1), held_ = simulation.solids.read().blocks[place];
		simulation.solids.pull(place, { x: 0.12, y: 0.1 });
		run(simulation, 240);
		const lifted = simulation.solids.read().blocks[place];
		// (Where the point that is held lies now: it was 20 mm to the right of the one lump's middle, or thereabouts.)
		const dx = 0.12 - held_.x, dy = 0.07 - held_.y, own = [dx * held_.cos + dy * held_.sin, dy * held_.cos - dx * held_.sin], at = [lifted.x + own[0] * lifted.cos - own[1] * lifted.sin, lifted.y + own[0] * lifted.sin + own[1] * lifted.cos];
		check('a block keeps its number when others go, and a finger its hold when two lumps become one', left !== right && moved.join() === [left, right].join() && ids().join() === `${right}` && held_.pulled && Math.hypot(at[0] - 0.12, at[1] - 0.1) < 0.004, `the point that was held is ${(Math.hypot(at[0] - 0.12, at[1] - 0.1) * 1000).toFixed(2)} mm from the finger after 2 s`);
	}
	{
		// A lump whose grains lie loosely (some of its middle are left out) is pressed against a wall and let go there: the
		// grains that stood out of its side, and of the box, lie in the box.
		const simulation = solver.createSimulation({ liquids: ['water'], arrangement: 'layered', fill: 0.6 });
		for (const p of within(simulation, [0.06, 0.12, 0.03, 0.07])) simulation.state.density[p] = 1600;
		const s = simulation.state, all = within(simulation, [0.06, 0.12, 0.03, 0.07]), list = all.filter((p, k) => k % 4 !== 0 || Math.abs(s.x[p] - 0.09) > 0.024 || Math.abs(s.y[p] - 0.05) > 0.014);
		const place = simulation.solids.bind(list);
		run(simulation, 240, () => [G, 0]);
		const held_ = simulation.state, from = held_.n - held_.bound; let beyond = 0;
		for (let q = from; q < held_.n; q += 1) beyond = Math.max(beyond, held_.x[q] - 0.2);
		simulation.solids.loose(place);
		const after = simulation.state; let outside = 0;
		for (let p = 0; p < after.n; p += 1) if (!(after.x[p] > 0 && after.x[p] < 0.2 && after.y[p] > 0 && after.y[p] < 0.2)) outside += 1;
		const why = reason(() => run(simulation, 120, shake(1, 2)));
		check('a lump that is let go against a wall leaves its grains in the box', beyond > 0 && outside === 0 && why === '' && after.n === 3840, `${all.length - list.length} of ${all.length} grains left out; the outermost stood ${(beyond * 1000).toFixed(2)} mm out of the box`);
	}
	{
		// Jolts. Without the option nothing breaks, however hard the box is shaken.
		const water = { liquids: ['water'], arrangement: 'layered' }, WIDE_LUMP = [0.07, 0.13, 0.09, 0.11];
		const { simulation } = lumpsOf([WIDE_LUMP], water);
		run(simulation, 480, shake(3, 1.5));
		const read = simulation.solids.read();
		check('without the option no jolt breaks a lump', read.blocks.length === 1 && read.blocks[0].grains === 192 && read.broken === 0 && read.blocks[0].jolt === 0);
		// With it, a lump that is thrown about breaks, into lumps and loose grains: none is lost.
		const { simulation: hit } = lumpsOf([WIDE_LUMP], { ...water, lumpBreak: 0.5 });
		run(hit, 60);
		const calm = hit.solids.read();
		let first = -1, jolt = 0;
		for (let update = 0; update < 480; update += 1) { hit.update(shake(3, 1.5)); const now = hit.solids.read(); if (now) for (const block of now.blocks) jolt = Math.max(jolt, block.jolt); if (first < 0 && (now?.broken ?? 1) > 0) first = update; }
		const after = hit.solids.read(), grainsLeft = after ? after.blocks.reduce((sum, block) => sum + block.grains, 0) : 0;
		check('a lump at rest is not jolted', calm.broken === 0 && calm.blocks[0].jolt < 0.05 && calm.blocks[0].age === 60, `${calm.blocks[0].jolt.toFixed(4)} m/s in a step at the most`);
		check('a lump that is thrown about breaks', first >= 0 && hit.state.n === 3840 && hit.state.bound === grainsLeft && grainsLeft < 192 && hit.stats.unconverged === 0, `first at update ${first}; jolts up to ${jolt.toFixed(2)} m/s; ${after ? `${after.blocks.length} lump(s) of ${after.blocks.map((block) => block.grains).join(', ')} grains` : 'no lump'} left of 192 grains after 4 s, ${after?.broken ?? '?'} breaks`);
		// One that a finger holds does not break, though it is jolted as hard.
		const { simulation: kept, places: [place] } = lumpsOf([WIDE_LUMP], { ...water, lumpBreak: 0.5 });
		run(kept, 60);
		kept.solids.pull(place, { x: 0.1, y: 0.1 });
		let most = 0;
		for (let update = 0; update < 480; update += 1) { kept.update(shake(3, 1.5)); most = Math.max(most, kept.solids.read().blocks[0].jolt); }
		check('a lump that a finger holds does not break', kept.solids.read().blocks.length === 1 && kept.solids.read().blocks[0].grains === 192 && kept.solids.read().broken === 0 && most > 0.5, `jolts up to ${most.toFixed(2)} m/s`);
		// Two that are held together come apart first, and are whole.
		const { simulation: pair, places: [a, b] } = lumpsOf([[0.07, 0.10, 0.09, 0.11], [0.10, 0.13, 0.09, 0.11]], { ...water, lumpBreak: 0.5 });
		pair.solids.weld(a, b);
		run(pair, 120);
		const lying = pair.solids.read();
		let at = -1;
		for (let update = 0; update < 480 && at < 0; update += 1) { pair.update(shake(2, 0.8)); if (pair.solids.read().broken > 0) at = update; }
		const apart = pair.solids.read();
		check('lumps held together come apart before one breaks', lying.joints.length === 2 && lying.broken === 0 && at >= 0 && apart.broken === 1 && apart.joints.length === 0 && apart.blocks.length === 2 && apart.blocks.every((block) => block.grains === 96 && block.age === 0), `at update ${at} of the shake`);
		// A row of four held together falls (the box is turned upside down) and lands with its two ends on two fixed blocks. A knock
		// over the limit parts it at one place, where the step had to carry the most: in the middle. On the flat wall, three times
		// the limit parts it at all three places.
		const lands = (rectangles, lumpBreak, blocks = []) => {
			const { simulation, places } = lumpsOf(rectangles, { ...water, fill: 0.3, lumpBreak });
			for (let k = 1; k < places.length; k += 1) simulation.solids.weld(places[k - 1], places[k]);
			for (const block of blocks) simulation.solids.add(block);
			run(simulation, 60); run(simulation, 30, () => [0, G]);
			return { read: simulation.solids.read(), stats: simulation.stats, n: simulation.state.n };
		};
		const ROW = [0.06, 0.08, 0.10, 0.12].map((x) => [x, x + 0.02, 0.03, 0.05]), ledges = [0.062, 0.138].map((x) => ({ shape: 'box', width: 0.012, height: 0.02, x, y: 0.185, fixed: true })), light = lands(ROW, 1, ledges), hard = lands(ROW, 0.5);
		check('a row held together breaks in the middle when it lands with its two ends on ledges', light.read.broken === 1 && light.read.blocks.slice(0, 4).map((block) => block.body).join() === '0,0,2,2' && light.read.blocks.slice(0, 4).every((block) => block.grains === 64) && light.stats.unconverged === 0, `bodies ${light.read.blocks.slice(0, 4).map((block) => block.body).join(', ')}`);
		check('and at more places where the knock is more times the limit', hard.read.broken === 3 && bodies(hard.read) === 4 && hard.read.blocks.every((block) => block.grains === 64) && hard.stats.unconverged === 0, `${hard.read.broken} places at three times the limit`);
		const two = lands([[0.08, 0.12, 0.02, 0.05]], 1), four = lands([[0.08, 0.12, 0.02, 0.05]], 0.5), sizes = (read) => read.blocks.map((block) => block.grains);
		check('a lump by itself breaks in two when it lands, and in four where the knock is twice the limit', two.read.broken === 1 && sizes(two.read).length === 2 && four.read.broken === 3 && sizes(four.read).length === 4 && [two, four].every(({ read, n }) => sizes(read).reduce((sum, grains) => sum + grains, 0) === 192 && n === 1920), `${sizes(two.read).join(', ')} grains; ${sizes(four.read).join(', ')} grains`);
		// A finger that holds one of the row spares the whole of it.
		const { simulation: row, places: links } = lumpsOf(ROW.map(([x0, x1]) => [x0, x1, 0.09, 0.11]), { ...water, lumpBreak: 0.5 });
		for (let k = 1; k < links.length; k += 1) row.solids.weld(links[k - 1], links[k]);
		run(row, 60);
		row.solids.pull(links[0], { x: 0.1, y: 0.1 });
		let hardest = 0;
		for (let update = 0; update < 360; update += 1) { row.update(shake(3, 1.5)); for (const block of row.solids.read().blocks) hardest = Math.max(hardest, block.jolt); }
		check('what is held together with a lump that a finger holds does not break either', row.solids.read().broken === 0 && row.solids.read().joints.length === 6 && hardest > 0.5, `jolts up to ${hardest.toFixed(2)} m/s`);
		// The option alone changes nothing: a box without lumps, and one whose lump is never jolted hard, compute the same bits.
		const plain = (lumpBreak) => solver.createSimulation({ liquids: ['oil', 'water', 'syrup'], arrangement: 'columns', fill: 0.6, lumpBreak });
		// (The module keeps one box: the two are run one after the other, and compared by what they came to.)
		const ended = (simulation, updates, pull) => { run(simulation, updates, pull); const s = simulation.state; return [s.n, Array.from(s.x.subarray(0, s.n)), Array.from(s.y.subarray(0, s.n)), Array.from(s.vx.subarray(0, s.n)), Array.from(s.vy.subarray(0, s.n))]; };
		const same = (one, other) => one[0] === other[0] && [1, 2, 3, 4].every((k) => one[k].every((value, p) => value === other[k][p]));
		const without = ended(plain(0), 240, shake(2, 0.8)), withIt = ended(plain(0.5), 240, shake(2, 0.8));
		const resting = (lumpBreak) => { const made = lumpsOf([WIDE_LUMP], { ...water, lumpBreak }); return ended(made.simulation, 240, shake(0.1, 1)); };
		check('the option alone changes no bit: no lump, and a lump that is not jolted hard', same(without, withIt) && same(resting(0), resting(0.5)));
	}
	{
		// Ice. Water cooled low down freezes into lumps that lie against each other: they freeze together, one lump where
		// the two can be one, else held as they are.
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.6, freezing: true });
		simulation.heat.set([{ x: 0.1, y: 0.04, radius: 0.02, power: -80 }]);
		const most = run(simulation, 1440), read = simulation.solids.read();
		const icy = read.joints.every((joint) => joint.weld && read.blocks[joint.a].ice && read.blocks[joint.b].ice);
		check('lumps of ice that lie against each other freeze together', read.stuck >= 3 && read.joints.length >= 4 && icy && bodies(read) < read.blocks.length && most <= 3 && simulation.stats.unconverged === 0,
			`after 12 s: ${read.blocks.length} lumps in ${bodies(read)} bodies, ${read.stuck} times frozen together; ${most} steps an update at the most`);
		// Shaken hard with the option, the ice breaks apart again; and no particle is lost.
		simulation.options.lumpBreak = 0.5;
		simulation.heat.set([]);
		run(simulation, 480, shake(2, 0.8));
		const after = simulation.solids.read();
		check('ice that froze together breaks apart when it is jolted', after.broken >= 1 && simulation.state.n === 3840 && simulation.stats.unconverged === 0, `${after.broken} breaks in 4 s; ${after.blocks.length} lumps in ${bodies(after)} bodies`);
	}
	{
		// Ice that a hand crushes (`loose`) lies loose for three seconds, in a box that is as cold as before; then it is ice in lumps again.
		const simulation = solver.createSimulation({ liquids: ['water'], fill: 0.6, freezing: true });
		simulation.heat.set([{ x: 0.1, y: 0.105, radius: 0.02, power: -80 }]);
		run(simulation, 960);
		const lumped = simulation.state.bound, blocks = simulation.solids.read().blocks.length;
		for (let place = blocks - 1; place >= 0; place -= 1) simulation.solids.loose(place);
		const icy = () => { const s = simulation.state; let count = 0; for (let p = 0; p < s.n - s.bound; p += 1) if (simulation.kinds[s.kind[p]].name === 'ice') count += 1; return count; };
		const loose = icy();
		run(simulation, 350);
		const still = simulation.state.bound, lying = icy();
		run(simulation, 130);
		check('ice that is crushed by hand lies loose for three seconds, then takes up again', lumped > 100 && loose >= lumped && still === 0 && lying > 100 && simulation.state.bound > 50, `${lumped} grains let go; ${lying} loose grains of ice after 2.9 s, none in a lump; ${simulation.state.bound} in lumps after 4 s`);
	}
	{
		// Sand that was made lumps is not ice: in a box where the water over it freezes, and the ice freezes together, the
		// two lumps of sand that lie against each other are as they were.
		const simulation = solver.createSimulation({ liquids: ['water', 'sand'], fill: 0.8, freezing: true });
		const a = simulation.solids.bind(within(simulation, [0.07, 0.10, 0.06, 0.08], 'sand')), b = simulation.solids.bind(within(simulation, [0.10, 0.13, 0.06, 0.08], 'sand'));
		simulation.heat.set([{ x: 0.1, y: 0.11, radius: 0.02, power: -80 }]);
		let was = simulation.state.bound, drop = 0, widest = 0;
		for (let update = 0; update < 1440; update += 1) { simulation.update(down); const now = simulation.state.bound; drop = Math.max(drop, was - now); was = now; for (const block of simulation.solids.read().blocks) widest = Math.max(widest, block.radius); }
		const read = simulation.solids.read(), ice = read.blocks.filter((block) => block.ice).length;
		check('lumps of sand do not freeze together, nor to ice, where ice freezes together', !read.blocks[a].ice && !read.blocks[b].ice && read.blocks[a].grains === 96 && read.blocks[b].grains === 96 && read.stuck >= 1 && read.joints.length >= 2 && read.joints.every((joint) => read.blocks[joint.a].ice && read.blocks[joint.b].ice) && read.blocks[a].body !== read.blocks[b].body && simulation.stats.unconverged === 0,
			`${ice} lumps of ice after 12 s, ${read.stuck} times frozen together; the two of sand as they were`);
		// (A lump that had grown as wide as may be lost one grain, and all its 646 lay loose. It becomes two lumps held together.)
		check('ice as wide as a lump may be is not let go whole for a grain that melts', widest > 0.048 && drop < 60, `the widest reached ${(widest * 1000).toFixed(1)} mm from its middle; ${drop} grains at the most went loose in one update`);
	}
}

// 26. How hard a lump is to break goes by what it is made of (record 82). `lumpBreak` is the jolt that breaks ice, or water that holds
// together; a lump breaks at that times the `tough` of its grains' kinds, on the average: sand 0.5, syrup 1.5, oil 2. Blocks that are held
// together come apart by the lump among them that was jolted the most for its toughness. (Lumps of water break as in section 24.)
{
	const run = (simulation, updates, pull = down) => { let most = 0; for (let update = 0; update < updates; update += 1) most = Math.max(most, simulation.update(pull)); return most; };
	const within = (simulation, [x0, x1, y0, y1]) => { const s = simulation.state, list = []; for (let p = 0; p < s.n - s.bound; p += 1) if (s.x[p] >= x0 && s.x[p] < x1 && s.y[p] >= y0 && s.y[p] < y1) list.push(p); return list; };
	/** A box of some kinds in which the particles of some rectangles are as light as ice and bound, a lump for each, held together in a row. */
	const lumps = (liquids, lumpBreak, rectangles, arrangement = 'layered') => {
		const simulation = solver.createSimulation({ liquids, arrangement, fill: 0.3, lumpBreak });
		for (const rectangle of rectangles) for (const p of within(simulation, rectangle)) simulation.state.density[p] = 917;
		const places = rectangles.map((rectangle) => simulation.solids.bind(within(simulation, rectangle)));
		for (let k = 1; k < places.length; k += 1) simulation.solids.weld(places[k - 1], places[k]);
		return simulation;
	};
	/** They fall to the lid (the box is turned over) and land. A lump of water is jolted by 1.5 m/s there, one of sand by 1.6, one of oil by 1.1. */
	const lands = (liquids, lumpBreak, rectangles) => { const simulation = lumps(liquids, lumpBreak, rectangles); run(simulation, 60); run(simulation, 30, () => [0, G]); return { read: simulation.solids.read(), n: simulation.state.n, unconverged: simulation.stats.unconverged }; };
	const ONE = [[0.08, 0.12, 0.02, 0.05]], ROW = [0.06, 0.08, 0.10, 0.12].map((x) => [x, x + 0.02, 0.03, 0.05]);
	const sizes = ({ read }) => read.blocks.map((block) => block.grains), whole = (landed) => sizes(landed).reduce((sum, grains) => sum + grains, 0) === 192 && landed.n === 1920 && landed.unconverged === 0;
	const bodies = ({ read }) => new Set(read.blocks.map((block) => block.body)).size;
	{
		const tough = (liquids, arrangement) => lumps(liquids, 0, ONE, arrangement).solids.read().blocks[0].tough;
		const of = { water: tough(['water']), sand: tough(['sand']), oil: tough(['oil']), syrup: tough(['syrup']), mixed: tough(['water', 'sand'], 'columns') };
		const box = solver.createSimulation({ liquids: ['water'], fill: 0.3 });
		box.solids.set([{ shape: 'box', width: 0.03, height: 0.03, x: 0.1, y: 0.1, density: 600 }]);
		check('a lump is as tough as what it is made of', of.water === 1 && of.sand === 0.5 && of.oil === 2 && of.syrup === 1.5 && of.mixed === 0.75 && box.solids.read().blocks[0].tough === 1, `water ${of.water}, sand ${of.sand}, syrup ${of.syrup}, oil ${of.oil}; half water and half sand ${of.mixed}`);
	}
	{
		const ice = lands(['water'], 2, ONE), clod = lands(['sand'], 2, ONE);
		check('a clod of sand breaks at a knock that leaves ice whole', ice.read.broken === 0 && sizes(ice).join() === '192' && clod.read.broken === 1 && sizes(clod).length === 2 && whole(ice) && whole(clod), `at a limit of 2 m/s: water ${sizes(ice).join(', ')} grains; sand ${sizes(clod).join(', ')}`);
		const wax = lands(['oil'], 0.4, ONE), brittle = lands(['water'], 0.4, ONE);
		check('a lump of oil breaks in two where one of water breaks in four', wax.read.broken === 1 && sizes(wax).length === 2 && brittle.read.broken === 3 && sizes(brittle).length === 4 && whole(wax) && whole(brittle), `at a limit of 0.4 m/s: oil ${sizes(wax).join(', ')} grains; water ${sizes(brittle).join(', ')}`);
	}
	{
		const ice = lands(['water'], 1, ROW), clods = lands(['sand'], 1, ROW);
		check('held together, clods of sand come apart at more places than lumps of water do', ice.read.broken === 1 && bodies(ice) === 2 && clods.read.broken === 2 && bodies(clods) === 3 && [ice, clods].every((landed) => sizes(landed).join() === '64,64,64,64' && landed.unconverged === 0), `a row of four at a limit of 1 m/s: water at ${ice.read.broken} place, sand at ${clods.read.broken}`);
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
		// A lump that takes grains in and lets grains go between the updates (record 78).
		const make = (module) => {
			const simulation = module.createSimulation({ liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.6 }), s = simulation.state, list = [];
			for (let p = 0; p < s.n; p += 1) if (Math.abs(s.x[p] - 0.1) < 0.015 && Math.abs(s.y[p] - 0.07) < 0.015) { s.density[p] = 917; list.push(p); }
			simulation.solids.bind(list);
			return simulation;
		};
		const change = (simulation) => {
			const s = simulation.state, b = simulation.solids.read().blocks[0], own = (x, y) => [(x - b.x) * b.cos + (y - b.y) * b.sin, (y - b.y) * b.cos - (x - b.x) * b.sin], more = [], going = [];
			for (let p = 0; p < s.n - s.bound; p += 1) { const [rx, ry] = own(s.x[p], s.y[p]); if (Math.abs(rx) < 0.014 && ry > 0.014 && ry < 0.021) more.push(p); }
			simulation.solids.grow(0, more);
			for (let q = 0, from = s.n - s.bound; q < s.bound; q += 1) { const [, ry] = own(s.x[from + q], s.y[from + q]); if (ry < -0.009) going.push(q); }
			simulation.solids.shed(0, going);
			return [more.length, going.length, s.bound];
		};
		const one = make(solver), many = make(shared);
		many.threads.use(wanted, true);
		let at = firstDifference(one, many, shake(0.5, 2), 60);
		const changed = change(one), same = changed.join() === change(many).join();
		if (at < 0) { at = firstDifference(one, many, shake(0.5, 2), 120); if (at >= 0) at += 60; }
		const a = JSON.stringify(one.solids.read().blocks), b = JSON.stringify(many.solids.read().blocks);
		many.threads.use(0, false);
		check(`with ${wanted} helper(s), the same bits as one thread: a lump that changes, shake`, at < 0 && a === b && same && changed[0] > 10 && changed[1] > 10, at < 0 ? `${changed[0]} grains in, ${changed[1]} out, ${changed[2]} held` : `differs at update ${at}`);
	}
	{
		// Freezing (record 79): the heat and the lumps are looked after on the thread that runs the box.
		const make = (module) => { const simulation = module.createSimulation({ liquids: ['water'], fill: 0.6, freezing: true }); simulation.heat.set([{ x: 0.1, y: 0.05, radius: 0.02, power: -80 }]); return simulation; };
		const one = make(solver), many = make(shared);
		many.threads.use(wanted, true);
		const at = firstDifference(one, many, down, 840), a = JSON.stringify(one.solids.read()?.blocks ?? null), b = JSON.stringify(many.solids.read()?.blocks ?? null);
		many.threads.use(0, false);
		check(`with ${wanted} helper(s), the same bits as one thread: water that freezes`, at < 0 && a === b && one.state.bound > 50, at < 0 ? `${one.state.bound} grains in lumps after 7 s` : `differs at update ${at}`);
	}
	{
		// Ice that freezes together, and breaks when the box is shaken (record 80): on the thread that runs the box, like the lumps.
		const make = (module) => { const simulation = module.createSimulation({ liquids: ['water'], fill: 0.6, freezing: true, lumpBreak: 0.5 }); simulation.heat.set([{ x: 0.1, y: 0.04, radius: 0.02, power: -80 }]); return simulation; };
		const one = make(solver), many = make(shared);
		many.threads.use(wanted, true);
		const cold = firstDifference(one, many, down, 1200), frozen = one.solids.read()?.stuck ?? 0;
		const hit = cold < 0 ? firstDifference(one, many, shake(2, 0.8), 240) : 0, a = JSON.stringify(one.solids.read()), b = JSON.stringify(many.solids.read());
		many.threads.use(0, false);
		check(`with ${wanted} helper(s), the same bits as one thread: ice that freezes together and breaks`, cold < 0 && hit < 0 && a === b && frozen >= 1 && (one.solids.read()?.broken ?? 0) >= 1, cold < 0 && hit < 0 ? `${frozen} times frozen together in 10 s, ${one.solids.read()?.broken} breaks in 2 s` : `differs at update ${cold < 0 ? 1200 + hit : cold}`);
	}
	for (const worker of workers) await worker.terminate();
} else console.log('skip helper threads: no SharedArrayBuffer here');

console.log(failures === 0 ? 'all checks passed' : `${failures} checks FAILED`);
process.exit(failures === 0 ? 0 : 1);
