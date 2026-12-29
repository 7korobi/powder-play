// Checks the prototype (mac-apic.mjs) for blocks among bodies of gas: with an atmosphere (`options.atmosphere`), blocks and strands
// are in the box together with air that has a pressure (ledger record 87). The sections go on from the numbers of check-solver.mjs,
// check-matter.mjs, check-liquid.mjs and check-bag.mjs, which check the rest of the solver (the gas without blocks: section 10 of
// check-solver.mjs; the blocks without gas: its sections 17 and 19).
// Run it after changing the solver:
//
//   node scripts/implicit-pressure/check-gas.mjs
//
// (check-viewer.mjs and check-viewer-2.mjs check the page's engine on top of the five.)
import os from 'node:os';
import { Worker } from 'node:worker_threads';

const here = new URL('.', import.meta.url);
const load = (file, tag) => import(new URL(`${file}?${tag}`, here).href);
const solver = await load('./mac-apic.mjs', 'plain');
const G = 9.81, AREA = 0.0025 ** 2, WATER = 998.2, ATMOSPHERE = 101325;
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
// The options the page runs with.
const PAGE = { paneFriction: 0.5, surfaceLeast: 0.000001, solidsSkin: false, viscosityWithPull: true, volumeCalm: true };
const AIR = { atmosphere: ATMOSPHERE }, SEALED = { atmosphere: ATMOSPHERE, sealed: true };
const box = (x, y, width, height, density, more = {}) => ({ shape: 'box', x, y, width, height, density, ...more });
const mm = (metres, digits = 2) => (metres * 1000).toFixed(digits);
const refused = (act) => { try { act(); return ''; } catch (error) { return String(error?.message ?? error); } };

// 30. Blocks among bodies of gas (record 87). Until this record the solver refused blocks under an atmosphere: the pressure had the
// blocks' speeds in it (record 69) or the bodies' pressures (record 42), not both. A sealed body's pressure now pushes a block through
// the cells of the body that the block's sides pass through, as the liquid's does through the liquid's cells, and a block that moves
// makes room in the body or takes it (`blocksAmongBodies`). So: a block floats as deep under pressed air as under none; a cup turned
// over keeps its air, rides on it, and takes it to the floor when it is heavy; and the gas of a sealed box is kept to the last bit,
// whatever the blocks do. Without an atmosphere nothing of this runs (the checks of check-solver.mjs hold the blocks to that).
{
	const run = (simulation, updates, pull = down, each = null) => { let most = 0; for (let update = 0; update < updates; update += 1) { most = Math.max(most, simulation.update(pull)); if (each) each(update); } return most; };
	const sealedOf = (simulation) => simulation.bodies.read().list.filter((body) => !body.outside);
	const turn = (block) => (Math.atan2(block.sin, block.cos) * 180) / Math.PI;
	/** The particles that are liquid: the gas sheds particles of air into the liquid, and takes them back. */
	const wet = (simulation) => { const s = simulation.state, air = simulation.kinds.findIndex((kind) => kind.name === 'air'); let n = 0; for (let p = 0; p < s.n; p += 1) if (s.kind[p] !== air) n += 1; return n; };
	/** How high the liquid stands where nothing floats: the middle one of the highest particles of the 5 mm columns, and half a particle. */
	const level = (simulation) => {
		const s = simulation.state, tops = new Float64Array(40);
		for (let p = 0; p < s.n; p += 1) { const i = Math.min(39, Math.floor(s.x[p] / 0.005)); if (s.y[p] > tops[i]) tops[i] = s.y[p]; }
		return Array.from(tops).sort((a, b) => a - b)[20] + 0.00125;
	};
	/** What blocks do in a run: the largest change of a block's speed from one update to the next, the fastest, and whether one left the box. */
	const watch = (simulation) => {
		let was = null;
		const seen = { jump: 0, fastest: 0, out: false, top: 0, low: 0 };
		return [seen, () => {
			const blocks = simulation.solids.read().blocks;
			blocks.forEach((block, k) => {
				const speed = Math.hypot(block.vx, block.vy);
				if (speed > seen.fastest) seen.fastest = speed;
				if (was && was.length === blocks.length) seen.jump = Math.max(seen.jump, Math.hypot(block.vx - was[k].vx, block.vy - was[k].vy));
				if (!(block.x > 0 && block.x < 0.2 && block.y > 0 && block.y < 0.2)) seen.out = true;
			});
			was = blocks;
			for (const body of sealedOf(simulation)) { if (body.pressure > seen.top) seen.top = body.pressure; if (body.pressure < seen.low) seen.low = body.pressure; }
		}];
	};

	// What goes together now, and what still does not.
	{
		const made = solver.createSimulation({ liquids: ['water'], fill: 0.5, ...PAGE, ...AIR });
		const taken = refused(() => made.solids.set([box(0.1, 0.15, 0.03, 0.03, 500)]));
		const sand = refused(() => { const s = solver.createSimulation({ liquids: ['sand'], fill: 0.3, ...PAGE, ...AIR }); s.update(down); });
		const wheeled = solver.createSimulation({ liquids: ['water'], fill: 0.5, ...PAGE, ...AIR });
		wheeled.wheel.set({ x: 0.1, y: 0.1, radius: 0.03 });
		const beside = refused(() => wheeled.solids.set([box(0.1, 0.17, 0.03, 0.03, 500)]));
		check('under an atmosphere a box takes blocks; sand it still does not, nor blocks beside a wheel', taken === '' && /sand does not go/.test(sand) && beside !== '', `"${taken}", "${sand}", "${beside}"`);
	}

	// Floating and sunk as without an atmosphere, in a box that is open and in one that is sealed.
	{
		const lies = (options) => {
			const s = solver.createSimulation({ liquids: ['water'], fill: 0.5, ...PAGE, ...options });
			s.solids.set([box(0.06, 0.13, 0.04, 0.03, 500), box(0.14, 0.13, 0.03, 0.03, 2000)]);
			run(s, 960);
			const [wood, stone] = s.solids.read().blocks;
			return { wood: wood.y, stone: stone.y, speed: Math.hypot(wood.vx, wood.vy), n: wet(s), unconverged: s.stats.unconverged, sealed: options.atmosphere > 0 ? sealedOf(s) : [] };
		};
		const none = lies({}), open = lies(AIR), shut = lies(SEALED);
		check('a block of wood floats as deep under an atmosphere as without one, and a stone lies on the floor: box open, box sealed',
			Math.abs(open.wood - none.wood) < 1e-3 && Math.abs(shut.wood - none.wood) < 1e-3 && Math.abs(open.stone - none.stone) < 5e-5 && Math.abs(shut.stone - none.stone) < 5e-5 && none.stone < 0.0157 && open.speed < 0.01 && shut.speed < 0.01
				&& open.n === 3200 && shut.n === 3200 && open.unconverged === 0 && shut.unconverged === 0 && shut.sealed.length === 1 && Math.abs(shut.sealed[0].pressure) < 200,
			`the wood's middle at ${mm(none.wood)} mm without, ${mm(open.wood)} open, ${mm(shut.wood)} sealed; the stone's at ${mm(none.stone)}, ${mm(open.stone)}, ${mm(shut.stone)}; the sealed box's air at ${shut.sealed[0]?.pressure.toFixed(0)} Pa`);
	}

	// A block in the air of a sealed box falls as in the open: the air pushes it from all sides alike.
	{
		const falls = (options) => { const s = solver.createSimulation({ liquids: ['water'], fill: 0.2, ...PAGE, ...options }); s.solids.set([box(0.1, 0.17, 0.04, 0.03, 500)]); run(s, 12); const [block] = s.solids.read().blocks; return [block.vy, block.vx, block.spin ?? 0]; };
		const none = falls({}), open = falls(AIR), shut = falls(SEALED);
		check('a block in the air of a sealed box falls as fast as in the open: 0.981 m/s after a tenth of a second, and straight',
			[none, open, shut].every(([vy, vx]) => Math.abs(vy + 0.981) < 0.002 && Math.abs(vx) < 1e-6) && Math.abs(shut[0] - none[0]) < 1e-6,
			`${(-none[0]).toFixed(4)} m/s without an atmosphere, ${(-open[0]).toFixed(4)} open, ${(-shut[0]).toFixed(4)} sealed`);
	}

	// Pressed air: a faucet fills a sealed box, the air is squeezed to a quarter over the atmosphere, and the wood floats as before.
	{
		const poured = (options) => {
			const s = solver.createSimulation({ liquids: ['water'], fill: 0.4, ...PAGE, ...options });
			s.solids.set([box(0.06, 0.09, 0.04, 0.03, 500)]);
			run(s, 480);
			const before = s.solids.read().blocks[0].y - level(s), gasBefore = options.atmosphere > 0 ? s.bodies.read().gas.total : 0;
			s.pipes.set([{ flow: 0.002, capacity: 0.0004, source: 'water', outlets: [{ x: 0.16, y: 0.03, radius: 0.01 }] }]);
			const [seen, look] = watch(s);
			run(s, 300, down, look);
			s.pipes.set([]);
			run(s, 600, down, look);
			const block = s.solids.read().blocks[0], gas = options.atmosphere > 0 ? s.bodies.read() : null;
			return { y: block.y, over: block.y - level(s), before, turned: turn(block), n: wet(s), gasBefore, gas: gas ? gas.gas.total : 0, sealed: gas ? gas.list.filter((body) => !body.outside) : [], unconverged: s.stats.unconverged, jump: seen.jump };
		};
		const shut = poured(SEALED), open = poured(AIR);
		const air = shut.sealed.reduce((largest, body) => (largest === null || body.area > largest.area ? body : largest), null);
		const law = air ? ATMOSPHERE * (air.amount / air.area - 1) : NaN;
		check('a faucet fills a sealed box: the air keeps its amount to the last bit and is pressed as its room says',
			air !== null && Math.abs(shut.gas - shut.gasBefore) < 1e-12 && shut.gasBefore > 0.02 && air.pressure > 20000 && Math.abs(air.pressure / law - 1) < 0.01 && shut.n === open.n && shut.n > 3200 && shut.unconverged === 0,
			`gas for ${(shut.gasBefore * 1e4).toFixed(3)} cm^2 before and ${(shut.gas * 1e4).toFixed(3)} after; ${(air?.amount * 1e4).toFixed(1)} cm^2 of it in ${(air?.area * 1e4).toFixed(1)} cm^2 at ${air?.pressure.toFixed(0)} Pa (by its room ${law.toFixed(0)} Pa)`);
		check('under the pressed air the wood floats as deep as in the open box, and is not knocked about',
			Math.abs(shut.y - open.y) < 5e-4 && Math.abs(shut.over - open.over) < 1.5e-3 && Math.abs(shut.turned) < 3 && shut.jump < 0.3,
			`its middle at ${mm(shut.y)} mm under ${air?.pressure.toFixed(0)} Pa and at ${mm(open.y)} mm in the open box; ${mm(shut.over)} and ${mm(open.over)} mm over the water (${mm(shut.before)} and ${mm(open.before)} before the faucet); largest change of its speed in an update ${(shut.jump * 1000).toFixed(0)} mm/s`);
	}

	// The lift the grid misses (record 71) ends at the gas's pressure, not at nothing: a disc and a three-cornered block, whose sides
	// slant through the water's surface, float as deep under pressed air as in the open box. (Reckoned from nothing, they rode 0.1 mm higher.)
	{
		const floats = (options) => {
			const s = solver.createSimulation({ liquids: ['water'], fill: 0.4, ...PAGE, ...options });
			s.solids.set([{ shape: 'disc', radius: 0.014, sides: 12, x: 0.05, y: 0.1, density: 500 }, { corners: [[-0.02, -0.01], [0.02, -0.01], [0, 0.02]], x: 0.11, y: 0.1, density: 500 }]);
			run(s, 480);
			s.pipes.set([{ flow: 0.002, capacity: 0.0004, source: 'water', outlets: [{ x: 0.17, y: 0.03, radius: 0.01 }] }]);
			run(s, 300);
			s.pipes.set([]);
			run(s, 480);
			let disc = 0, three = 0;
			run(s, 240, down, () => { const [a, b] = s.solids.read().blocks; disc += a.y / 240; three += b.y / 240; });
			return { disc, three, air: options.sealed ? sealedOf(s).reduce((most, body) => Math.max(most, body.pressure), 0) : 0, unconverged: s.stats.unconverged };
		};
		const shut = floats(SEALED), open = floats(AIR);
		check('a disc and a three-cornered block float as deep under pressed air as in the open box, to a twentieth of a millimetre',
			shut.air > 20000 && Math.abs(shut.disc - open.disc) < 5e-5 && Math.abs(shut.three - open.three) < 5e-5 && shut.unconverged === 0 && open.unconverged === 0,
			`under ${shut.air.toFixed(0)} Pa the disc's middle is ${mm(shut.disc - open.disc, 3)} mm higher than in the open box, the three-cornered block's ${mm(shut.three - open.three, 3)} mm`);
	}

	// A cup turned over: three blocks held together (record 80), a lid of 40 x 8 mm and two walls of 8 x 24 mm, 24 mm of room between them.
	{
		const INNER = 0.024, WALL = 0.008, HIGH = 0.024, SOLID = 0.04 * 0.008 + 2 * WALL * HIGH;
		// (`lid`, `walls`: how heavy the lid and the walls are, as shares of `density`. The page's cup has 0.25 and 1.625, which weighs as a whole what `density` says.)
		const cup = (x, y, density, lid = 1, walls = 1) => [box(x, y + 0.007, 0.04, 0.008, density * lid), box(x - 0.016, y - 0.009, WALL, HIGH, density * walls), box(x + 0.016, y - 0.009, WALL, HIGH, density * walls)];
		const put = (options, density, y = 0.12, lid = 1, walls = 1) => {
			const s = solver.createSimulation({ liquids: ['water'], fill: 0.5, ...PAGE, ...options });
			s.solids.set(cup(0.1, y, density, lid, walls));
			s.solids.weld(0, 1); s.solids.weld(0, 2);
			return s;
		};
		// Light (500 kg/m^3), set into the water with its walls' ends 10 mm under it: it rides on its air. The air's pressure on the lid
		// and the water's on the walls' ends bear its weight. (Dropped in from above it keeps what air the splash leaves it: any amount bears it.)
		{
			const s = put(AIR, 500, 0.111), first = (run(s, 2), sealedOf(s));
			const [seen, look] = watch(s);
			run(s, 958, down, look);
			const [lid] = s.solids.read().blocks, bodies = sealedOf(s), air = bodies.reduce((largest, body) => (largest === null || body.area > largest.area ? body : largest), null);
			const bare = put({}, 500, 0.111);
			run(bare, 960);
			const lower = bare.solids.read().blocks[0].y;
			// (The water in the cup stands where the air ends; the water outside stands higher by what the air is pressed.)
			const under = lid.y - 0.004, inside = under - (air ? air.area : 0) / INNER, outside = inside + (air ? air.pressure : 0) / (WATER * G), ends = under - HIGH;
			const borne = (air ? air.pressure : 0) * INNER + WATER * G * (outside - ends) * 2 * WALL, weight = 500 * SOLID * G;
			check('a light cup turned over keeps its air and rides on it: higher than without an atmosphere, where the water rises in it',
				air !== null && first.length === 1 && air.amount > 0.95 * first[0].amount && lid.y - lower > 0.003 && lid.y - lower < 0.012 && Math.abs(turn(lid)) < 5 && s.stats.unconverged === 0 && wet(s) === 3200,
				`its lid's middle at ${mm(lid.y)} mm, ${mm(lid.y - lower)} mm higher than without an atmosphere; air for ${(first[0]?.amount * 1e4).toFixed(2)} cm^2 at first, ${(air?.amount * 1e4).toFixed(2)} after 8 s`);
			check('the air in the cup and the water at its walls bear its weight', air !== null && air.pressure > 10 && Math.abs(borne / weight - 1) < 0.06,
				`air at ${air?.pressure.toFixed(1)} Pa on ${mm(INNER, 0)} mm of lid and water ${mm(outside - ends)} mm deep at the walls' ends bear ${borne.toFixed(3)} N/m; the cup weighs ${weight.toFixed(3)} N/m`);
		}
		// Heavy (2000 kg/m^3 as a whole, the lid light and the walls heavy, as the page's cup is): it goes to the floor and takes its air
		// with it. Under water the air is pressed by the water over it.
		{
			const s = put(AIR, 2000, 0.12, 0.25, 1.625), first = (run(s, 2), sealedOf(s));
			const [seen, look] = watch(s);
			run(s, 958, down, look);
			const [lid] = s.solids.read().blocks, bodies = sealedOf(s), air = bodies.reduce((largest, body) => (largest === null || body.area > largest.area ? body : largest), null);
			const under = lid.y - 0.004, inside = under - (air ? air.area : 0) / INNER, deep = level(s) - inside;
			check('a heavy cup turned over goes to the floor and takes its air with it',
				air !== null && first.length === 1 && lid.y < 0.0295 && lid.y > 0.028 && air.amount > 0.9 * first[0].amount && Math.abs(turn(lid)) < 2 && Math.hypot(lid.vx, lid.vy) < 0.005 && s.stats.unconverged === 0 && wet(s) === 3200 && !seen.out,
				`its lid's middle at ${mm(lid.y)} mm (the walls' ends on the floor: 28.6); air for ${(first[0]?.amount * 1e4).toFixed(2)} cm^2 at first, ${(air?.amount * 1e4).toFixed(2)} after 8 s, in ${(air?.area * 1e4).toFixed(2)} cm^2`);
			check('under water the cup\'s air is pressed by the water that stands over it', air !== null && Math.abs(air.pressure / (WATER * G * deep) - 1) < 0.04 && air.pressure > 700,
				`${air?.pressure.toFixed(0)} Pa; the water stands ${mm(deep, 1)} mm over the air's lower side, which is ${(WATER * G * deep).toFixed(0)} Pa`);
		}
		// As heavy at the lid as at the walls (1300 kg/m^3 throughout), let fall from over the water: with its air under the lid it is top-heavy
		// in the water. It turns over, the air leaves it, and it lies on the floor on its lid. (The air's lift acts where the air is.)
		{
			const s = put(AIR, 1300, 0.165);
			let most = 0;
			const [seen, look] = watch(s);
			run(s, 960, down, () => { look(); most = Math.max(most, Math.abs(turn(s.solids.read().blocks[0]))); });
			const [lid] = s.solids.read().blocks, airs = sealedOf(s).filter((body) => body.cells >= 6);
			check('a cup as heavy at the lid as at the walls is top-heavy on its air: it turns over, loses the air and lies on its lid',
				Math.abs(turn(lid)) > 150 && lid.y < 0.006 && airs.length === 0 && !seen.out && s.stats.unconverged === 0 && wet(s) === 3200,
				`turned ${turn(lid).toFixed(0)} degrees after 8 s, its lid's middle at ${mm(lid.y, 1)} mm; ${airs.length} bodies of air of six cells or more left`);
		}
	}

	// A bubble under blocks, in a sealed box: nothing is thrown, and the gas is kept.
	{
		const s = solver.createSimulation({ liquids: ['water'], fill: 0.6, ...PAGE, ...SEALED, pockets: [{ x: 0.1, y: 0.04, radius: 0.012 }] });
		s.solids.set([box(0.1, 0.12, 0.08, 0.02, 500), box(0.1, 0.075, 0.05, 0.02, 2500)]);
		run(s, 1);
		const before = s.bodies.read().gas.total, bubbles = sealedOf(s).length, liquid = wet(s);
		const [seen, look] = watch(s);
		run(s, 719, down, look);
		const after = s.bodies.read().gas.total;
		check('a bubble that rises under blocks in a sealed box throws nothing, and the gas is kept to the last bit',
			bubbles === 2 && Math.abs(after - before) < 1e-12 && seen.jump < 1 && !seen.out && s.stats.unconverged === 0 && wet(s) === liquid && Math.abs(seen.top) < 20000 && Math.abs(seen.low) < 20000,
			`${bubbles} bodies at first; gas for ${(before * 1e4).toFixed(4)} cm^2 before and after; largest change of a block's speed in an update ${(seen.jump * 1000).toFixed(0)} mm/s; the bodies' pressures between ${seen.low.toFixed(0)} and ${seen.top.toFixed(0)} Pa`);
	}

	// Shaken hard, sealed, three blocks: the gas is kept, the liquid is kept, the blocks stay in, no body stands at a pressure out of all measure.
	{
		const s = solver.createSimulation({ liquids: ['water'], fill: 0.5, ...PAGE, ...SEALED });
		s.solids.set([box(0.05, 0.14, 0.03, 0.03, 500), box(0.1, 0.14, 0.04, 0.02, 900), box(0.15, 0.14, 0.03, 0.03, 2000)]);
		run(s, 1);
		const before = s.bodies.read().gas.total;
		const [seen, look] = watch(s);
		run(s, 959, shake(1, 2), look);
		const read = s.bodies.read(), blocks = s.solids.read();
		check('three blocks shaken hard in a sealed box for eight seconds: the gas and the liquid are kept, and the blocks stay in the box',
			Math.abs(read.gas.total - before) < 1e-12 && Math.abs(before - (0.02 - 0.0026)) < 1e-9 && wet(s) === 3200 && !seen.out && seen.fastest < 5 && seen.jump < 3 && blocks.deepest < 1.5e-3 && s.stats.unconverged === 0,
			`gas for ${(before * 1e4).toFixed(4)} cm^2 before and ${(read.gas.total * 1e4).toFixed(4)} after; fastest block ${seen.fastest.toFixed(2)} m/s, largest change of a block's speed in an update ${seen.jump.toFixed(2)} m/s`);
		check('no body of gas stands at a pressure out of all measure beside the blocks', seen.top < 0.5 * ATMOSPHERE && seen.low > -0.5 * ATMOSPHERE,
			`between ${seen.low.toFixed(0)} and ${seen.top.toFixed(0)} Pa; ${(read.pressed * 1e4).toFixed(2)} cm^2 of gas pressed out of bodies that blocks left no room`);
	}

	// The slits between blocks that are held together hold no gas (SOLID_GAS_ROOM): four pieces side by side, as wide as the box, on water.
	// (With gas in the slits, bodies of no room stood at megapascals either way.)
	{
		const s = solver.createSimulation({ liquids: ['water'], fill: 0.3, ...PAGE, ...AIR });
		s.solids.set([0, 1, 2, 3].map((k) => box(0.025 + 0.05 * k, 0.12, 0.04994, 0.02, 5000)));
		for (const [a, b] of [[0, 1], [1, 2], [2, 3]]) s.solids.weld(a, b);
		const [seen, look] = watch(s);
		run(s, 120, down, look);
		const at = s.solids.read().blocks[0].y;
		let fastest = 0;
		run(s, 360, down, () => { look(); fastest = Math.max(fastest, ...s.solids.read().blocks.map((block) => Math.abs(block.vy))); });
		const now = s.solids.read().blocks[0].y;
		check('the slits between blocks that are held together hold no gas: a raft as wide as the box sinks slowly into the water, and no body stands at kilopascals',
			seen.top < 5000 && seen.low > -5000 && now < at && at - now < 0.03 && fastest < 0.05 && s.stats.unconverged === 0 && wet(s) === 1920,
			`the bodies' pressures between ${seen.low.toFixed(0)} and ${seen.top.toFixed(0)} Pa; the raft sank ${mm(at - now)} mm in 3 s, at ${(fastest * 1000).toFixed(1)} mm/s at the most`);
	}

	// A strand (record 71) under an atmosphere: hung by both ends in a sealed box and shaken.
	{
		const s = solver.createSimulation({ liquids: ['water'], fill: 0.7, ...PAGE, ...SEALED });
		const strand = s.solids.strand({ thickness: 0.0075, bend: 0.005, points: Array.from({ length: 11 }, (_, k) => [0.045 + 0.011 * k, 0.14 - 0.034 * (1 - (k / 5 - 1) ** 2)]), pins: [true, true], density: 1100, first: 0 });
		s.solids.set(strand.blocks, strand.joints);
		run(s, 240);
		const before = s.bodies.read().gas.total, low = Math.min(...s.solids.read().blocks.map((block) => block.y));
		let apart = 0;
		const [seen, look] = watch(s);
		run(s, 720, shake(1, 2), () => { look(); for (const joint of s.solids.read().joints) if (joint.off > apart) apart = joint.off; });
		check('a strand hung by both ends in a sealed box and shaken at 1 g stays in one piece, and the gas is kept',
			apart < 1e-3 && Math.abs(s.bodies.read().gas.total - before) < 1e-12 && low > 0.1 && low < 0.112 && seen.fastest < 3 && !seen.out && s.stats.unconverged === 0 && wet(s) === 4480,
			`joints ${mm(apart, 3)} mm apart at the most; its lowest link at ${mm(low, 1)} mm at rest; fastest link ${seen.fastest.toFixed(2)} m/s`);
	}

	// Vapour is gas as the air is (record 45): water that boils under blocks in a sealed box.
	{
		const s = solver.createSimulation({ liquids: ['water'], fill: 0.5, ...PAGE, ...SEALED });
		s.solids.set([box(0.05, 0.13, 0.03, 0.03, 500), box(0.1, 0.13, 0.04, 0.02, 900), box(0.15, 0.13, 0.03, 0.03, 2000)]);
		run(s, 1);
		const before = s.bodies.read().gas.air;
		s.heat.set([{ x: 0.1, y: 0.02, radius: 0.02, power: 150 }]);
		const [seen, look] = watch(s);
		run(s, 959, down, look);
		const read = s.bodies.read(), boiled = s.heat.read().boiled;
		check('water that boils under blocks in a sealed box: the vapour presses the air, the air is kept, and no block is thrown',
			boiled > 20 && read.gas.vapour > 1e-4 && Math.abs(read.gas.air - before) < 1e-9 && seen.jump < 1 && !seen.out && s.stats.unconverged === 0 && seen.top > 1000,
			`${boiled} particles boiled in 8 s; vapour for ${(read.gas.vapour * 1e4).toFixed(1)} cm^2 with air for ${(read.gas.air * 1e4).toFixed(3)} cm^2 (${(before * 1e4).toFixed(3)} before); the gas at ${seen.top.toFixed(0)} Pa at the most; largest change of a block's speed in an update ${(seen.jump * 1000).toFixed(0)} mm/s`);
	}

	// Blocks in and out before the box ran leave nothing behind (as section 17 of check-solver.mjs has it without an atmosphere).
	{
		const final = async (tag, prepare) => {
			const module = await load('./mac-apic.mjs', tag), s = module.createSimulation({ ...SEALED });
			prepare(s);
			for (let update = 0; update < 180; update += 1) s.update(shake(0.5, 2));
			return [s.state.n, Float64Array.from(s.state.x.subarray(0, s.state.n)), Float64Array.from(s.state.vy.subarray(0, s.state.n)), JSON.stringify(s.bodies.read().gas)];
		};
		const a = await final('never', () => {}), b = await final('inAndOut', (s) => { s.solids.set([box(0.1, 0.18, 0.03, 0.03, 500)]); s.solids.set(null); });
		let differs = a[0] === b[0] ? -1 : 0;
		for (let p = 0; p < a[0] && differs < 0; p += 1) if (a[1][p] !== b[1][p] || a[2][p] !== b[2][p]) differs = p;
		check('under an atmosphere a box that blocks were in and out of before it ran computes what a box without them does, bit for bit', differs < 0 && a[3] === b[3] && a[0] >= 4480);
	}

	// A box computes the same whatever box the module ran before it. (Found here, of record 80: the pull on blocks that are held together
	// counted by labels from the last time blocks were held together or parted, so a block added since had the label its place last
	// had, in this box or in the one before, and its weight was counted with a body it was no part of.)
	{
		const second = (module) => {
			const s = module.createSimulation({ liquids: ['water'], fill: 0.5, ...PAGE, ...AIR });
			s.solids.set([box(0.06, 0.127, 0.04, 0.008, 900), box(0.044, 0.111, 0.008, 0.024, 900), box(0.076, 0.111, 0.008, 0.024, 900)]);
			s.solids.weld(0, 1); s.solids.weld(0, 2);
			for (let update = 0; update < 60; update += 1) s.update(down);
			s.solids.add(box(0.15, 0.15, 0.03, 0.03, 2500));
			s.solids.pull(0, { x: 0.08, y: 0.13 });
			for (let update = 0; update < 120; update += 1) s.update(down);
			return JSON.stringify(s.solids.read().blocks.map((block) => [block.x, block.y, block.vx, block.vy]));
		};
		const fresh = second(await load('./mac-apic.mjs', 'fresh'));
		const used = await load('./mac-apic.mjs', 'used');
		{ const s = used.createSimulation({ liquids: ['water'], fill: 0.4, ...PAGE }); s.solids.set([box(0.03, 0.15, 0.02, 0.02, 500), box(0.05, 0.15, 0.02, 0.02, 500), box(0.1, 0.15, 0.02, 0.02, 500), box(0.15, 0.15, 0.02, 0.02, 500)]); s.solids.weld(0, 1); for (let update = 0; update < 30; update += 1) s.update(down); }
		check('a cup that is pulled while a block is added computes the same in a module that ran another box before as in a fresh one', second(used) === fresh);
	}
	// And a box of gas without blocks computes the same after a box in which blocks swept bodies of gas. (What the blocks had put
	// into the bodies' rows stayed in the solve of the next box, while this was being made: a sealed box at rest took 20 iterations a solve.)
	{
		const alone = (module) => {
			const s = module.createSimulation({ liquids: ['water'], fill: 0.5, ...PAGE, ...SEALED });
			for (let update = 0; update < 120; update += 1) s.update(shake(0.5, 2));
			return [JSON.stringify(Array.from(s.state.x.subarray(0, 400))), JSON.stringify(s.bodies.read().gas), s.stats.iterations];
		};
		const fresh = alone(await load('./mac-apic.mjs', 'gasFresh'));
		const used = await load('./mac-apic.mjs', 'gasUsed');
		{ const s = used.createSimulation({ liquids: ['water'], fill: 0.5, ...PAGE, ...SEALED }); s.solids.set([box(0.05, 0.11, 0.03, 0.03, 500), box(0.15, 0.11, 0.03, 0.03, 900)]); for (let update = 0; update < 60; update += 1) s.update(down); }
		const after = alone(used);
		check('a sealed box without blocks computes the same after a box in which blocks swept its air as in a fresh module', after[0] === fresh[0] && after[1] === fresh[1] && after[2] === fresh[2], `${fresh[2]} and ${after[2]} iterations`);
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
		// Blocks among bodies of gas (record 87): the blocks and the bodies are the first thread's.
		const options = { liquids: ['water'], fill: 0.5, ...PAGE, ...SEALED };
		const blocks = [box(0.05, 0.14, 0.03, 0.03, 500), box(0.1, 0.14, 0.04, 0.02, 900), box(0.15, 0.14, 0.03, 0.03, 2000)];
		const one = solver.createSimulation(options), many = shared.createSimulation(options);
		one.solids.set(blocks); many.solids.set(blocks);
		many.threads.use(wanted, true);
		const at = firstDifference(one, many, shake(0.5, 2), 240), a = JSON.stringify(one.bodies.read().gas), b = JSON.stringify(many.bodies.read().gas);
		many.threads.use(0, false);
		check(`with ${wanted} helper(s), the same bits as one thread: three blocks in a sealed box, shaken`, at < 0 && a === b, at < 0 ? '' : `differs at update ${at}`);
	}
	for (const worker of workers) await worker.terminate();
} else console.log('skip helper threads: no SharedArrayBuffer here');

console.log(failures === 0 ? 'all checks passed' : `${failures} checks FAILED`);
process.exit(failures === 0 ? 0 : 1);
