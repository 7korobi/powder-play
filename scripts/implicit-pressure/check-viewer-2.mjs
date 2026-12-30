// More checks of the viewer's engine (the function its worker runs), on from the sections of check-viewer.mjs, which has grown as
// long as one run may take: several bags on the page (ledger record 85), blocks beside bags (record 86), blocks under an atmosphere
// (record 87), a bag of gas (record 88), soap (record 89), a box whose left and right walls are one seam (record 90). Run it after changing
// viewer.html or mac-apic.mjs:
//
//   node scripts/implicit-pressure/build-viewer.mjs && node scripts/implicit-pressure/check-viewer-2.mjs
import { existsSync, readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createSimulation } from './mac-apic.mjs';

const built = process.argv[2] ?? join(dirname(fileURLToPath(import.meta.url)), 'dist', 'viewer.html');
if (!existsSync(built)) throw new Error(`${built} is missing: run build-viewer.mjs first.`);
const html = readFileSync(built, 'utf8');
// The engine is the first function of the page's own script, up to the comment that opens the shaders.
const page = html.slice(html.lastIndexOf('<script type="module">'));
const source = page.slice(page.indexOf('function engine('), page.indexOf("// The lab's liquid view"));
if (!source.startsWith('function engine(')) throw new Error('The engine was not found in the built page.');
const G = 9.81, UPDATE = 1 / 120;
let failures = 0;
const check = (name, ok, detail = '') => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${detail ? ` — ${detail}` : ''}`); if (!ok) failures += 1; };

/**
 * `stepCostMs`: how long this pretend device takes for one step; the clock moves on by it inside every
 * update. `sleepFactor`: how many times longer a step takes when the engine slept before the update
 * instead of polling, as on a real device (record 18). `helpers`: helper threads this pretend device
 * has, and `sharedMs(count)`: what the two shared loops cost per step with `count` of them at work.
 */
function harness({ stepCostMs = 0, sleepFactor = 1, helpers = 0, sharedMs = null } = {}) {
	let nowMs = 1000;
	const timers = [];
	const waits = { slept: 0, polled: 0, transfers: 0 };
	let sleptLast = true;
	const sent = [];
	const pulls = [];
	const crew = { uses: [] };
	let live = null;
	const wrapped = (options) => {
		const simulation = createSimulation(options);
		const update = simulation.update;
		if (helpers > 0) simulation.threads = { helpers, working: 0, use(count, watch) { this.working = count; crew.uses.push([count, watch]); } };
		simulation.update = (gravityAt) => {
			const steps = update((time) => { const pull = gravityAt(time); pulls.push([time, pull[0], pull[1]]); return pull; });
			nowMs += stepCostMs * steps * (sleptLast ? sleepFactor : 1);
			// Far more than the loops really took here, so that the pretend cost is what the engine sees.
			if (sharedMs) simulation.spent.advect += sharedMs(simulation.threads.working) * steps;
			return steps;
		};
		live = simulation;
		return simulation;
	};
	// The engine waits either by a timer or, where it must not rest, by posting to itself; both end up in `timers`.
	class Channel {
		constructor() {
			this.port1 = { onmessage: null };
			this.port2 = { postMessage: () => { waits.polled += 1; sleptLast = false; timers.push(() => this.port1.onmessage?.({})); } };
		}
	}
	const engine = new Function('performance', 'setTimeout', 'MessageChannel', `${source}; return engine;`)({ now: () => nowMs }, (callback) => { waits.slept += 1; sleptLast = true; timers.push(callback); }, Channel);
	const receive = engine(wrapped, (message, transfer) => { if (transfer !== undefined) waits.transfers += 1; sent.push(message); });
	/** Moves the clock on by `ms` in steps of one update and lets the engine tick at each. */
	const pass = (ms, stepMs = 4) => {
		for (let spent = 0; spent < ms - 1e-9; spent += stepMs) { nowMs += stepMs; for (const callback of timers.splice(0)) callback(); }
	};
	return { receive, pass, sent, pulls, waits, crew, get simulation() { return live; }, get clock() { return nowMs; } };
}
const near = (a, b, tolerance = 1e-9) => Math.abs(a - b) <= tolerance;

// 43. Several bags on the page (record 85). A scene that lists `bags` puts them all in the box: the frames carry every membrane (the
// first as `bag`, the others as `bag.more`), how many particles the bags hold together, and at how many places bags hold one another
// off. The tank and the pipes wait while there are several. The page lets them fall where they do not lie over one another.
{
	const failed = (h) => h.sent.some((message) => message.type === 'failed');
	const last = (h) => h.sent.findLast((message) => message.type === 'frame');
	const told = (h) => h.sent.findLast((message) => message.type === 'scene');
	const height = ({ y }) => (1000 * y.reduce((sum, value) => sum + value, 0)) / y.length;
	// What the page's own script says of the bags: where it lets them fall, how many there may be, and what `each` fills them with.
	const text = (pattern) => { const found = page.match(pattern); if (!found) throw new Error(`${pattern} was not found in the built page.`); return found[0]; };
	const BAG_DROP = Number(text(/const BAG_DROP = (\d+);/).match(/\d+/)[0]);
	const bagPlaces = new Function('BAG_DROP', `${text(/const bagPlaces = \(count, radius\) => \{[\s\S]*?\n\};/)} return bagPlaces;`)(BAG_DROP);
	const counts = JSON.parse(text(/const BAG_COUNTS = (\[[\d, ]+\]);/).match(/\[.*\]/)[0]);
	const each = JSON.parse(text(/const BAG_EACH = (\[[^\]]+\]);/).match(/\[.*\]/)[0].replaceAll("'", '"'));
	const specs = (count, radius, extra = {}) => bagPlaces(count, radius).map(([x, y], k) => ({ x: x / 1000, y: y / 1000, radius: radius / 1000, tension: 10, stiffness: 40, friction: 0.5, ...(typeof extra === 'function' ? extra(k) : extra) }));
	const scene = { type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.5, shape: 'box' };
	{
		// Three bags in the air, as the page puts them.
		const h = harness();
		h.receive({ type: 'tune', values: {} });
		const list = specs(3, 30);
		h.receive({ ...scene, bag: list[0], bags: list });
		const first = told(h), shown = last(h), counted = h.simulation.bags.read().map((bag) => bag.particles);
		check('a scene with three bags puts three in the box, and the frames carry every membrane', h.simulation.bags.count === 3 && shown.bag.more.length === 2 && shown.bag.more.every(({ x, y }) => x.length > 20 && x.length === y.length)
			&& shown.bag.x.length > 20 && !failed(h), `${counted.join(', ')} particles in the bags`);
		check('…the page is told how many particles the bags hold together: all there are, in the air', first.particles === counted.reduce((sum, count) => sum + count, 0) && !(first.around > 0) && shown.bag.holds === first.particles
			&& first.kind.length === first.particles && shown.positions.length === 2 * first.particles && shown.bag.around === undefined, `${first.particles} particles`);
		check('…and they have no tank and no port', shown.bag.tank === undefined && shown.bag.port === undefined && h.simulation.pipes.read().ports.length === 0);
		h.pass(3000);
		const after = last(h), nearest = h.simulation.bags.nearest;
		check('after 3 s they lie against one another, and the frames tell at how many places', after.bag.touching > 0 && after.bag.touching === h.simulation.bags.touching && nearest > -0.0005 && nearest < 0.0005 && !failed(h), `${after.bag.touching} places, ${(nearest * 1000).toFixed(2)} mm between the nearest two`);
		check('…with the page\'s things for water that comes to rest and for stirred liquids', h.simulation.options.paneFriction === 0.5 && h.simulation.options.viscosityWithPull === true && h.simulation.options.volumeCalm === true);
		// The pipes wait, in the air and in the liquid.
		h.receive({ type: 'pipes', pipes: [{ flow: 0.003, capacity: 0.0005, inlets: [{ x: 0.05, y: 0.03, radius: 0.01 }], outlets: [{ x: 0.15, y: 0.17, radius: 0.01 }] }] });
		h.receive({ type: 'tank', way: 'in', flow: 0.002 });
		h.pass(200);
		check('pipes and the tank wait while there are several bags', !failed(h) && h.simulation.pipes.read().ports.length === 0 && last(h).flow === undefined);
		// One bag again: the bag of before, with its tank.
		h.receive({ ...scene, bag: { ...specs(1, 30)[0], tank: 2, way: 'stop', flow: 0.001 } });
		h.pass(100);
		const single = last(h);
		check('a scene with one bag after that is the one bag with its tank', h.simulation.bags.count === 1 && single.bag.more === undefined && single.bag.touching === undefined && single.bag.tank !== undefined && !failed(h));
	}
	{
		// Three bags in water, each with its own liquid: oil, syrup, water. The pipes that came before the scene wait too.
		const h = harness();
		h.receive({ type: 'tune', values: {} });
		h.receive({ type: 'pipes', pipes: [{ flow: 0.003, capacity: 0.0005, inlets: [{ x: 0.05, y: 0.03, radius: 0.01 }], outlets: [{ x: 0.15, y: 0.17, radius: 0.01 }] }] });
		const list = specs(3, 20, (k) => ({ immersed: true, liquid: each[k % each.length] }));
		h.receive({ ...scene, bag: list[0], bags: list });
		const first = told(h), shown = last(h), own = h.simulation.bags.read().reduce((sum, bag) => sum + bag.particles, 0);
		check('three bags in the scene\'s water: the water stays around them, and the page is told how many particles are the bags\'', h.simulation.bags.count === 3 && first.around > 0 && first.particles === own + first.around
			&& first.kind.length === first.particles && shown.positions.length === 2 * first.particles && shown.bag.holds === own && shown.bag.around.particles === first.around && h.simulation.pipes.read().ports.length === 0 && !failed(h), `${own} particles in the bags, ${first.around} around them`);
		check('…each holds the liquid the page gave it', each.join() === 'oil,syrup,water' && h.simulation.bags.read().every((bag, k) => bag.particles > 100) && (() => {
			const names = h.simulation.kinds.map(({ name }) => name), { kind } = h.simulation.state;
			let from = 0;
			for (const [k, bag] of h.simulation.bags.read().entries()) { for (let p = from; p < from + bag.particles; p += 1) if (names[kind[p]] !== each[k]) return false; from += bag.particles; }
			return true;
		})());
		h.pass(6000);
		const after = last(h), oil = height(after.bag), syrup = height(after.bag.more[0]), water = height(after.bag.more[1]);
		// (The bag of water is as heavy as the water around but for its membrane: it sinks slowly, and lies on the floor too.)
		check('after 6 s the bag of oil floats over the other two, and the bag of syrup lies on the floor', oil > 70 && syrup < 30 && water < oil - 30 && !failed(h) && h.simulation.stats.unconverged === 0,
			`their middles ${oil.toFixed(0)}, ${syrup.toFixed(0)} and ${water.toFixed(0)} mm up`);
		check('…and every particle is still there, whose it was', h.simulation.state.n === first.particles && h.simulation.state.around === first.around);
	}
	{
		// Wherever the page lets bags fall, the solver takes them: every number of bags, every size, in the air and in the liquid.
		const sizes = [20, 30, 45], lines = [];
		let fits = true, taken = true;
		for (const count of counts) for (const radius of sizes) {
			const places = bagPlaces(count, radius);
			for (const [x, y] of places) if (x - radius < 0.6 || x + radius > 199.4 || y - radius < 0.6 || y + radius > 199.4) fits = false;
			for (let a = 0; a < places.length; a += 1) for (let b = a + 1; b < places.length; b += 1) if (Math.hypot(places[a][0] - places[b][0], places[a][1] - places[b][1]) < 2 * radius + 1) fits = false;
			if (places.length !== count) fits = false;
			for (const immersed of [false, true]) {
				const h = harness();
				const list = specs(count, radius, immersed ? { immersed: true, liquid: 'oil' } : {});
				h.receive({ ...scene, bag: list[0], ...(count > 1 ? { bags: list } : {}) });
				h.pass(50);
				const at = h.simulation?.bags.read().map((bag) => [bag.middle.x * 1000, bag.middle.y * 1000]) ?? [];
				if (failed(h) || !h.simulation || h.simulation.bags.count !== count) { taken = false; lines.push(`${count} of ${radius} mm ${immersed ? 'in the liquid' : 'in the air'}: ${h.sent.find((message) => message.type === 'failed')?.message ?? 'not there'}`); }
				// (Put where the page said: the solver moves a bag that does not fit the box, and tells where it put it.)
				else if (at.some(([x, y], k) => Math.abs(x - places[k][0]) > 0.001 || Math.abs(y - places[k][1]) > 0.001)) { taken = false; lines.push(`${count} of ${radius} mm: put at ${at.map(([x, y]) => `${x.toFixed(0)},${y.toFixed(0)}`).join(' ')}`); }
			}
		}
		check('the page offers one, two or three bags, and lets them fall inside the box and off one another', counts.join() === '1,2,3' && fits, counts.map((count) => `${count}: ${bagPlaces(count, 30).map(([x, y]) => `${x.toFixed(0)},${y.toFixed(0)}`).join(' ')}`).join('; '));
		check('…and the solver takes them where the page puts them, every number and size, in the air and in the liquid', taken, lines.join('; '));
	}
	check('the page says that it has several bags: the choice, what waits meanwhile, and its version', html.includes('id="bag-count"') && html.includes('id="bag-touch"') && html.includes("label: 'それぞれ別'") && html.includes("bagging.around === 'liquid' && bagging.count === 1")
		&& html.includes('袋が 2 つ以上あるあいだは休み'));
}

// 44. Blocks beside bags on the page (record 86). The blocks and the strand the page asks for are put beside the bags (one bag with
// its tank and the page's pipes, or several), the frames carry both, and what would start on a bag waits and is told (`rested`). A bag
// the page asked for in the air is told as one in the air, though the solver has it in a liquid of no particles beside blocks.
{
	const failed = (h) => h.sent.some((message) => message.type === 'failed');
	const last = (h) => h.sent.findLast((message) => message.type === 'frame');
	const text = (pattern) => { const found = page.match(pattern); if (!found) throw new Error(`${pattern} was not found in the built page.`); return found[0]; };
	const BAG_DROP = Number(text(/const BAG_DROP = (\d+);/).match(/\d+/)[0]);
	const bagPlaces = new Function('BAG_DROP', `${text(/const bagPlaces = \(count, radius\) => \{[\s\S]*?\n\};/)} return bagPlaces;`)(BAG_DROP);
	// The blocks and the strand as the page's own script asks for them.
	const asking = new Function(`${text(/const blocking = \{[^\n]*\n/)}${text(/const BLOCK_PLACES = [^\n]*\n/)}${text(/const BLOCK_WEIGHTS = [^\n]*\n/)}${text(/const BLOCK_SHAPES = [^\n]*\n/)}${text(/const blocksAsked = \(\) => [\s\S]*?\n\}\);\n/)}`
		+ `${text(/const stranding = \{[^\n]*\n/)}${text(/const STRAND_WEIGHTS = [^\n]*\n/)}${text(/const STRAND_SHAPES = \{[\s\S]*?\n\};\n/)}${text(/const strandAsked = \(\) => \{[\s\S]*?\n\};\n/)}`
		+ 'return { blocks: (count) => { blocking.count = count; return blocksAsked(); }, strand: (kind) => { stranding.kind = kind; return strandAsked(); } };')();
	const specs = (count, radius, extra = {}) => bagPlaces(count, radius).map(([x, y]) => ({ x: x / 1000, y: y / 1000, radius: radius / 1000, tension: 10, stiffness: 40, friction: 0.5, ...extra }));
	const scene = { type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.5, shape: 'box' };
	const inLine = (x, y, px, py) => { let inside = false; for (let k = 0, j = x.length - 1; k < x.length; j = k, k += 1) if ((y[k] > py) !== (y[j] > py) && px < ((x[j] - x[k]) * (py - y[k])) / (y[j] - y[k]) + x[k]) inside = !inside; return inside; };
	/** Whether, in a frame, a corner of a block lies within a membrane or a node of a membrane within a block. */
	const overlaps = (frame) => {
		const bags = frame.bag ? [frame.bag, ...(frame.bag.more ?? [])] : [];
		for (const block of frame.blocks ?? []) {
			const bx = [], by = [];
			for (let i = 0; i < block.corners.length; i += 2) { bx.push(block.corners[i]); by.push(block.corners[i + 1]); }
			for (const bag of bags) {
				for (let i = 0; i < bx.length; i += 1) if (inLine(bag.x, bag.y, bx[i], by[i])) return true;
				for (let k = 0; k < bag.x.length; k += 1) if (inLine(bx, by, bag.x[k], bag.y[k])) return true;
			}
		}
		return false;
	};
	const middleOf = (block) => { let x = 0, y = 0; for (let k = 0; k < block.corners.length; k += 2) { x += block.corners[k]; y += block.corners[k + 1]; } return [x / (block.corners.length / 2), y / (block.corners.length / 2)]; };
	{
		// One bag of oil in the scene's water, with its tank, the page's pump, and three blocks.
		const h = harness();
		h.receive({ type: 'tune', values: {} });
		h.receive({ type: 'blocks', blocks: asking.blocks(3), strand: null });
		h.receive({ ...scene, bag: { ...specs(1, 30, { immersed: true, liquid: 'oil' })[0], tank: 2, way: 'stop', flow: 0.001 } });
		const shown = last(h);
		check('a scene with one bag in its water and three blocks puts the blocks beside the bag, and the frames carry both', shown.blocks?.length === 3 && shown.bag.x.length > 20 && shown.bag.tank !== undefined && shown.bag.around.particles > 0
			&& shown.rested === undefined && h.simulation.solids.read().blocks.length === 3 && !failed(h), `${shown.bag.holds} particles in the bag, ${shown.bag.around.particles} around it`);
		h.pass(3000);
		const settled = last(h), holds = settled.bag.holds;
		check('after 3 s the blocks and the bag lie in the water and not in one another', settled.blocks.length === 3 && !overlaps(settled) && h.simulation.bags.nearest > -0.0005 && h.simulation.stats.unconverged === 0 && !failed(h),
			`blocks ${settled.blocks.map((block) => (middleOf(block)[1] * 1000).toFixed(0)).join(', ')} mm up, the bag's top ${(Math.max(...settled.bag.y) * 1000).toFixed(0)}`);
		h.receive({ type: 'tank', way: 'in', flow: 0.002 });
		h.receive({ type: 'pipes', pipes: [{ flow: 0.003, capacity: 0.0005, inlets: [{ x: 0.03, y: 0.03, radius: 0.01 }], outlets: [{ x: 0.17, y: 0.03, radius: 0.01 }] }] });
		h.pass(2000);
		const filled = last(h);
		check('…the tank fills the bag and the page\'s pump works beside it, with the blocks there', filled.bag.holds > holds + 100 && h.simulation.pipes.read().ports.length === 3 && filled.blocks.length === 3 && !overlaps(filled) && !failed(h),
			`${holds} particles in the bag, ${filled.bag.holds} after 2 s of the tank`);
		// A finger takes a block by its number and lifts it.
		const taken = filled.blocks[0], from = middleOf(taken);
		h.receive({ type: 'pull', id: taken.id, to: { x: from[0], y: 0.17, at: { x: from[0], y: from[1] } } });
		h.pass(1500);
		const lifted = last(h).blocks.find((block) => block.id === taken.id);
		check('…a finger lifts one of the blocks, by its number', lifted.pulled === true && middleOf(lifted)[1] > 0.15 && !failed(h), `from ${(from[1] * 1000).toFixed(0)} to ${(middleOf(lifted)[1] * 1000).toFixed(0)} mm up`);
		h.receive({ type: 'pull', id: taken.id, to: null });
		// The tool that binds grains finds none (a box with a bag has no sand, and does not freeze), says so, and nothing fails.
		h.receive({ type: 'lump', act: 'bind', x: 0.05, y: 0.03 });
		const said = h.sent.findLast((message) => message.type === 'said');
		check('…and the tool that binds grains finds none beside a bag, says so, and nothing fails', Boolean(said) && h.simulation.solids.read().blocks.every((block) => !(block.grains > 0)) && !failed(h), said?.text ?? 'nothing said');
		// Asked for none, the blocks go; asked again, they are back.
		h.receive({ type: 'blocks', blocks: [], strand: null });
		h.pass(100);
		const none = !last(h).blocks && h.simulation.solids.read() === null;
		h.receive({ type: 'blocks', blocks: asking.blocks(1), strand: null });
		h.pass(100);
		check('…asked for no blocks they are gone, and asked again they are back, with the bag still there', none && last(h).blocks?.length === 1 && Boolean(last(h).bag) && !failed(h));
		// A wheel still waits while there is a bag, and takes no block away.
		h.receive({ type: 'wheel', wheel: { x: 0.1, y: 0.1, radius: 0.03, thickness: 0.008, paddles: 6, drive: 'free', speed: 0, friction: 0.5, load: 0 } });
		h.pass(100);
		check('…and a wheel still waits while there is a bag', !last(h).wheel && last(h).blocks?.length === 1 && !failed(h));
	}
	{
		// The bag in the air: the page is told of a bag in the air, with its tank; the page's pipes wait as before.
		const h = harness();
		h.receive({ type: 'tune', values: {} });
		h.receive({ type: 'blocks', blocks: asking.blocks(3), strand: null });
		h.receive({ ...scene, bag: { ...specs(1, 30)[0], tank: 2, way: 'stop', flow: 0.001 } });
		h.receive({ type: 'pipes', pipes: [{ flow: 0.003, capacity: 0.0005, inlets: [{ x: 0.03, y: 0.03, radius: 0.01 }], outlets: [{ x: 0.17, y: 0.03, radius: 0.01 }] }] });
		const shown = last(h);
		check('a bag in the air with blocks beside it is told as a bag in the air', shown.blocks?.length === 3 && shown.bag.around === undefined && shown.bag.port === undefined && shown.bag.tank !== undefined
			&& h.simulation.bag.read().immersed === true && h.simulation.state.around === 0 && h.simulation.pipes.read().ports.length === 1 && !failed(h), `${shown.bag.holds} particles, all in the bag`);
		h.pass(3000);
		const settled = last(h), holds = settled.bag.holds;
		h.receive({ type: 'tank', way: 'in', flow: 0.002 });
		h.pass(2000);
		const filled = last(h);
		check('…the blocks fall beside it or on it and lie still, and its tank fills it', !overlaps(settled) && !overlaps(filled) && settled.blocks.every((block) => middleOf(block)[1] < 0.12) && filled.bag.holds > holds + 100 && h.simulation.stats.unconverged === 0 && !failed(h),
			`blocks ${settled.blocks.map((block) => (middleOf(block)[1] * 1000).toFixed(0)).join(', ')} mm up; ${holds} particles in the bag, ${filled.bag.holds} after 2 s of the tank`);
	}
	{
		// Three bags and six blocks in water.
		const h = harness();
		h.receive({ type: 'tune', values: {} });
		h.receive({ type: 'blocks', blocks: asking.blocks(6), strand: null });
		const list = specs(3, 30, { immersed: true, liquid: 'oil' });
		h.receive({ ...scene, bag: list[0], bags: list });
		const shown = last(h);
		h.pass(4000);
		const settled = last(h);
		check('three bags and six blocks in water: all are put, and after 4 s nothing lies in anything', shown.blocks?.length === 6 && shown.bag.more.length === 2 && shown.rested === undefined && settled.blocks.length === 6 && !overlaps(settled)
			&& h.simulation.bags.nearest > -0.0008 && h.simulation.stats.unconverged === 0 && !failed(h), `${settled.bag.touching} places hold, nearest ${(h.simulation.bags.nearest * 1000).toFixed(2)} mm`);
	}
	{
		// What would start on a bag waits, and the page is told: blocks under three large bags, the hung strand over one.
		const h = harness();
		h.receive({ type: 'tune', values: {} });
		h.receive({ type: 'blocks', blocks: asking.blocks(6), strand: null });
		const large = specs(3, 45);
		h.receive({ ...scene, bag: large[0], bags: large });
		const crowded = last(h), lying = crowded.blocks?.length ?? 0;
		check('blocks that would start on a bag wait, and the frames say how many', crowded.rested?.blocks > 0 && lying + crowded.rested.blocks === 6 && crowded.rested.strand === false && !failed(h), `${lying} put, ${crowded.rested?.blocks} wait`);
		h.pass(1000);
		check('…the others fall, and nothing fails', !overlaps(last(h)) && last(h).rested?.blocks === crowded.rested.blocks && !failed(h));
		h.receive({ type: 'blocks', blocks: asking.blocks(1), strand: asking.strand('hung') });
		h.receive({ ...scene, bag: { ...specs(1, 45)[0], tank: 2, way: 'stop', flow: 0.001 } });
		const over = last(h);
		check('a strand that would hang into a bag waits, and the block beside it is put', over.rested?.strand === true && over.rested.blocks === 0 && over.blocks?.length === 1 && over.blocks.every((block) => !block.link) && !failed(h));
		h.receive({ ...scene, bag: { ...specs(1, 20)[0], tank: 2, way: 'stop', flow: 0.001 } });
		const hung = last(h), links = hung.blocks?.filter((block) => block.link).length ?? 0;
		h.pass(3000);
		check('over a smaller bag the strand hangs, and after 3 s it and the bag are not in one another', hung.rested === undefined && links >= 8 && hung.blocks.length === links + 1 && !overlaps(last(h)) && h.simulation.stats.unconverged === 0 && !failed(h), `${links} links`);
		// Without a bag, nothing is said to wait.
		h.receive(scene);
		check('without a bag nothing waits', last(h).rested === undefined && last(h).blocks?.length === links + 1 && !failed(h));
	}
	check('the page says that blocks and the strand go beside bags, and its version', html.includes('id="block-now"') && html.includes('ゴム袋とは、押し合います（袋に重なる所から始まる塊は、休みます）') && html.includes('ゴム袋とは、押し合います（袋に重なる所から始まるひもは、休みます）')
		&& html.includes('塊とひもは、袋のとなりに置けて、袋と押し合います') && !html.includes('水車・ゴム袋・円い容器・気圧があるあいだは、置かれません'));
}

// 45. Blocks under an atmosphere on the page (record 87). With the page's gas on, the blocks and the strand the page asks for are put
// (until this record they waited), and the shape 「コップ」 makes cups turned over of the first two: three pieces each, which the engine
// holds together and which keep their air.
{
	const failed = (h) => h.sent.some((message) => message.type === 'failed');
	const last = (h) => h.sent.findLast((message) => message.type === 'frame'), told = (h) => h.sent.findLast((message) => message.type === 'report');
	const text = (pattern) => { const found = page.match(pattern); if (!found) throw new Error(`${pattern} was not found in the built page.`); return found[0]; };
	// The blocks and the strand as the page's own script asks for them, the cups among them.
	const asking = new Function(`${text(/const blocking = \{[^\n]*\n/)}${text(/const BLOCK_PLACES = [^\n]*\n/)}${text(/const BLOCK_WEIGHTS = [^\n]*\n/)}${text(/const BLOCK_SHAPES = [^\n]*\n/)}${text(/const CUPS_MOST = [^\n]*\n/)}${text(/const cupAsked = [\s\S]*?\n\];\n/)}${text(/const blocksAsked = \(\) => [\s\S]*?\n\}\);\n/)}`
		+ `${text(/const stranding = \{[^\n]*\n/)}${text(/const STRAND_WEIGHTS = [^\n]*\n/)}${text(/const STRAND_SHAPES = \{[\s\S]*?\n\};\n/)}${text(/const strandAsked = \(\) => \{[\s\S]*?\n\};\n/)}`
		+ 'return { blocks: (count, shape = "mixed", weight = "mixed") => { blocking.count = count; blocking.shape = shape; blocking.weight = weight; return blocksAsked(); }, strand: (kind) => { stranding.kind = kind; return strandAsked(); } };')();
	const scene = { type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.7, shape: 'box' };
	const middleOf = (block) => { let x = 0, y = 0; for (let k = 0; k < block.corners.length; k += 2) { x += block.corners[k]; y += block.corners[k + 1]; } return [x / (block.corners.length / 2), y / (block.corners.length / 2)]; };
	const sealedOf = (h) => h.simulation.bodies.read().list.filter((body) => !body.outside);
	{
		// What the page asks for: with 「コップ」 the first two of the blocks are cups of three pieces, the others boxes.
		const plain = asking.blocks(3), cups = asking.blocks(3, 'cup'), six = asking.blocks(6, 'cup'), one = asking.blocks(1, 'cup');
		const lid = cups[0], left = cups[1], right = cups[2];
		check('with the shape 「コップ」 the page asks for cups of three pieces in the first two places, and boxes in the others',
			plain.length === 3 && plain.every((block) => block.cup === undefined) && one.length === 3 && cups.length === 7 && six.length === 10 && cups.map((block) => block.cup ?? '-').join('') === '000111-' && six.map((block) => block.cup ?? '-').join('') === '000111----'
				&& near(lid.width, 0.04) && near(lid.height, 0.008) && near(left.width, 0.008) && near(left.height, 0.024) && near(lid.y - 0.004, left.y + 0.012) && near(right.x - left.x, 0.032) && near(lid.x, 0.055) && cups[6].width === 0.026
				&& near(lid.density, 125) && near(left.density, 812.5) && near(cups[3].density, 500) && near(cups[4].density, 3250) && near((lid.density * 3.2 + left.density * 3.84) / 7.04, 500) && cups[6].density === 900 && asking.strand('hung').points.length + six.length <= 21,
			`${cups.length} pieces for three blocks, ${six.length} for six; a lid of ${lid.width * 1000} x ${lid.height * 1000} mm at ${lid.density} kg/m^3, walls of ${left.width * 1000} x ${left.height * 1000} mm at ${left.density}: ${((lid.density * 3.2 + left.density * 3.84) / 7.04).toFixed(0)} as a whole`);
	}
	{
		// Gas on (the box open), three blocks: they are laid, fall in, and the reports tell of the gas.
		const h = harness();
		h.receive({ type: 'tune', values: { atmosphere: 101325, sealed: false } });
		h.receive({ type: 'blocks', blocks: asking.blocks(3), strand: null });
		h.receive(scene);
		const shown = last(h);
		check('with the gas on, a scene with three blocks puts them, and the frames carry them', h.simulation.options.atmosphere === 101325 && shown.blocks?.length === 3 && shown.rested === undefined && h.simulation.solids.read()?.blocks.length === 3 && !failed(h));
		h.pass(4000);
		const settled = last(h).blocks, heights = settled.map((block) => middleOf(block)[1]);
		check('they fall into the water under the atmosphere: the wooden one floats, the heavy one lies on the floor', heights[0] > 0.13 && heights[0] < 0.16 && heights[1] < 0.012 && Boolean(told(h).gas) && h.simulation.stats.unconverged === 0 && !failed(h),
			heights.map((y) => `${(y * 1000).toFixed(0)} mm`).join(', '));
		// The lid is closed while the box runs: the blocks stay, the gas is the box's own.
		h.receive({ type: 'tune', values: { atmosphere: 101325, sealed: true } });
		h.pass(1500);
		check('the lid closes over the blocks: they stay, and the reports tell of sealed gas', last(h).blocks?.length === 3 && told(h).gas?.sealed === true && sealedOf(h).length >= 1 && !failed(h), `${told(h).gas?.gauge.toFixed(0)} Pa over the atmosphere`);
		// Blocks that are put into a box whose lid is closed press its air by as much as they take of its room (as a wheel does: record 44).
		const before = sealedOf(h).reduce((largest, body) => (largest === null || body.area > largest.area ? body : largest), null);
		h.receive({ type: 'blocks', blocks: asking.blocks(6), strand: null });
		h.pass(3000);
		const after = sealedOf(h).reduce((largest, body) => (largest === null || body.area > largest.area ? body : largest), null);
		check('six blocks put under the closed lid press the air by as much as they take of its room: its amount stays', last(h).blocks?.length === 6 && Math.abs(after.amount / before.amount - 1) < 0.02 && after.area < 0.9 * before.area && after.pressure > before.pressure + 5000 && Math.abs(after.pressure / (101325 * (after.amount / after.area - 1)) - 1) < 0.05 && h.simulation.stats.unconverged === 0 && !failed(h),
			`air for ${(before.amount * 1e4).toFixed(1)} cm^2 in ${(before.area * 1e4).toFixed(1)} cm^2 at ${before.pressure.toFixed(0)} Pa before; for ${(after.amount * 1e4).toFixed(1)} in ${(after.area * 1e4).toFixed(1)} cm^2 at ${after.pressure.toFixed(0)} Pa after`);
	}
	{
		// Cups, gas on. The light one (500) rides on its air, the heavy one (2000) takes its air to the floor.
		const h = harness();
		h.receive({ type: 'tune', values: { atmosphere: 101325, sealed: false } });
		h.receive({ type: 'blocks', blocks: asking.blocks(3, 'cup'), strand: null });
		h.receive(scene);
		const read = h.simulation.solids.read(), bodies = read.blocks.map((block) => block.body);
		check('the engine holds the pieces of each cup together: seven blocks in three bodies, each wall held to its lid by two joints', last(h).blocks?.length === 7 && read.blocks.length === 7 && bodies.join(' ') === '0 0 0 3 3 3 6' && read.joints.filter((joint) => joint.weld).length === 8 && !failed(h),
			`bodies ${bodies.join(' ')}; ${read.joints.filter((joint) => joint.weld).length} joints that hold`);
		h.pass(5000);
		const after = h.simulation.solids.read().blocks, airs = sealedOf(h).filter((body) => body.cells >= 6).sort((a, b) => a.pressure - b.pressure);
		const lidLight = after[0].y, lidHeavy = after[3].y;
		check('after 5 s the light cup floats on its air and the heavy one stands on the floor with its air under water',
			airs.length === 2 && airs[0].pressure > 10 && airs[0].pressure < 150 && airs[1].pressure > 800 && lidLight > 0.14 && lidHeavy < 0.0295 && lidHeavy > 0.028 && Math.abs(after[4].y - after[5].y) < 0.002 && h.simulation.stats.unconverged === 0 && !failed(h),
			`the light cup's lid at ${(lidLight * 1000).toFixed(1)} mm with air at ${airs[0]?.pressure.toFixed(0)} Pa; the heavy cup's at ${(lidHeavy * 1000).toFixed(1)} mm with air at ${airs[1]?.pressure.toFixed(0)} Pa`);
		// The same without the gas: no air is kept (there is none to keep), and nothing fails.
		const bare = harness();
		bare.receive({ type: 'tune', values: {} });
		bare.receive({ type: 'blocks', blocks: asking.blocks(3, 'cup'), strand: null });
		bare.receive(scene);
		bare.pass(5000);
		const low = bare.simulation.solids.read().blocks[0].y;
		check('without the gas the light cup lies lower: the water rises in it', lidLight - low > 0.003 && bare.simulation.solids.read().blocks.length === 7 && told(bare).gas === null && !failed(bare), `${((lidLight - low) * 1000).toFixed(1)} mm lower`);
	}
	{
		// Six blocks with cups and a hung strand, gas on and the lid closed: twenty pieces, which is as many as the solver takes.
		const h = harness();
		h.receive({ type: 'tune', values: { atmosphere: 101325, sealed: true } });
		h.receive({ type: 'blocks', blocks: asking.blocks(6, 'cup'), strand: asking.strand('hung') });
		h.receive(scene);
		const shown = last(h), links = shown.blocks?.filter((block) => block.link).length ?? 0;
		h.pass(3000);
		check('six blocks with two cups among them and a hung strand are twenty pieces: all are put under a closed lid, and run', shown.blocks?.length === 20 && links === 10 && h.simulation.solids.read().blocks.length === 20 && h.simulation.stats.unconverged === 0 && !failed(h), `${shown.blocks?.length} pieces, ${links} of them links`);
	}
	{
		// A cup over a bag waits whole (the bag rests the gas, as before).
		const h = harness();
		h.receive({ type: 'tune', values: { atmosphere: 101325, sealed: false } });
		h.receive({ type: 'blocks', blocks: asking.blocks(1, 'cup'), strand: null });
		h.receive({ ...scene, fill: 0.5, bag: { x: 0.1, y: 0.16, radius: 0.03, tension: 10, stiffness: 40, friction: 0.5, immersed: false } });
		check('a cup that would start on a bag waits whole', last(h).rested?.blocks === 1 && !last(h).blocks && !failed(h));
		h.receive({ ...scene, fill: 0.5, bag: { x: 0.1, y: 0.05, radius: 0.03, tension: 10, stiffness: 40, friction: 0.5, immersed: true, liquid: 'oil' } });
		h.pass(500);
		const read = h.simulation.solids.read();
		check('beside a bag the cup is put whole and held together', last(h).rested === undefined && last(h).blocks?.length === 3 && read.blocks.map((block) => block.body).join(' ') === '0 0 0' && !failed(h));
	}
	check('the page says that blocks and the strand go into a box with gas, and names the cup',
		html.includes("{ value: 'cup', label: 'コップ' }") && html.includes('形の「コップ」では、はじめの 2 つが、逆さのコップになります') && html.includes('ふたを軽く、壁を重くしてあります') && html.includes('ふたを閉めた箱に塊を置くと、塊のぶんだけ空気が押されて、圧力が上がります') && html.includes('塊とひもは、気体の圧力を受けます') && !html.includes('水車・円い容器・気圧があるあいだは、置かれません')
			&& html.includes('水車・円い容器があるあいだは、置かれません。気体が「入」の箱にも置けます。'));
}
// 46. A bag of gas on the page (record 88). A bag whose content the page calls 「空気」 is asked for with `gas: true`: the box holds a
// balloon, the frames tell what gas it holds, and the tank's pump lets air into it and out of it (no pipe: the engine lets gas in update
// by update). No port and no point of heat is put in it.
{
	const failed = (h) => h.sent.some((message) => message.type === 'failed');
	const last = (h) => h.sent.findLast((message) => message.type === 'frame');
	const text = (pattern) => { const found = page.match(pattern); if (!found) throw new Error(`${pattern} was not found in the built page.`); return found[0]; };
	const scene = { type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.5, shape: 'box' };
	const spec = { x: 0.1, y: 0.05, radius: 0.03, tension: 10, stiffness: 40, friction: 0.5, gas: true };
	const lowest = ({ y }) => Math.min(...y);
	{
		// One in the scene's liquid, the tank's pump stopped.
		const h = harness();
		h.receive({ type: 'tune', values: {} });
		h.receive({ ...scene, bag: { ...spec, immersed: true, tank: 2, way: 'stop', flow: 0.001 } });
		const shown = last(h), read = h.simulation.bag.read(), gas = shown.bag.gas;
		check('a bag of gas on the page: the box holds one, the frames tell what gas it holds, and it has a hose but no pipe and no port',
			read.gas !== null && read.particles === 0 && Boolean(gas) && gas.amount === read.gas.amount && gas.full === gas.amount && gas.least < gas.full && Math.abs(gas.most / gas.full - 3) < 1e-9 && gas.base === 101325 && shown.bag.holds === 0
			&& shown.bag.tank?.gas === true && shown.bag.tank.way === 'stop' && shown.bag.port === undefined && h.simulation.pipes.read().ports.length === 0 && !failed(h),
			gas ? `${(gas.amount * 1e4).toFixed(2)} cm2 of gas, between ${(gas.least * 1e4).toFixed(2)} and ${(gas.most * 1e4).toFixed(2)}` : 'no gas told');
		h.pass(4000);
		const up = last(h);
		check('…it comes up and floats, and the frames give its one pressure', lowest(up.bag) > 0.07 && up.bag.pressure[0] === up.bag.pressure[2] && up.bag.pressure[1] === up.bag.gas.push && up.bag.gas.amount === gas.amount && up.bag.around.particles === h.simulation.state.n && !failed(h),
			`lowest node at ${(lowest(up.bag) * 1000).toFixed(1)} mm, ${up.bag.gas.push.toFixed(0)} Pa`);
		// The pump lets air in, at the rate it is set to, until the bag holds the most it may.
		h.receive({ type: 'tank', way: 'in', flow: 0.001 });
		const from = last(h).bag.gas.amount;
		h.pass(1000);
		const blown = last(h);
		check('the tank\'s pump lets air into it at the rate it is set to', Math.abs((blown.bag.gas.amount - from) / 0.001 - 1) < 0.03 && blown.bag.tank.way === 'in' && blown.bag.tank.full === 1 && blown.bag.area > up.bag.area * 1.2 && !failed(h),
			`${((blown.bag.gas.amount - from) * 1e4).toFixed(2)} cm2 in a second at 10 cm2/s; ${(up.bag.area * 1e4).toFixed(1)} -> ${(blown.bag.area * 1e4).toFixed(1)} cm2`);
		h.pass(6000);
		const full = last(h);
		check('…until it holds the most it may', full.bag.gas.amount === full.bag.gas.most && full.bag.tank.full === 0 && Math.abs(full.bag.area / up.bag.area - 3) < 0.1 && h.simulation.stats.unconverged === 0 && !failed(h), `${(full.bag.area * 1e4).toFixed(1)} cm2 at ${full.bag.gas.push.toFixed(0)} Pa`);
		h.receive({ type: 'tank', way: 'out', flow: 0.002 });
		h.pass(4500);
		const slack = last(h);
		check('…and takes it out until the membrane is about to go slack', slack.bag.gas.amount === slack.bag.gas.least && slack.bag.tank.down === 0 && slack.bag.tank.way === 'out' && slack.bag.tension > 0.5 && h.simulation.stats.unconverged === 0 && !failed(h),
			`${(slack.bag.area * 1e4).toFixed(1)} cm2, pull ${slack.bag.tension.toFixed(2)} N/m`);
		h.receive({ type: 'tank', way: 'stop', flow: 0.002 });
		h.pass(500);
		check('…and stopped, the bag keeps what it has', last(h).bag.gas.amount === slack.bag.gas.amount && last(h).bag.tank.way === 'stop' && h.simulation.pipes.read().ports.length === 0 && !failed(h));
	}
	{
		// A port and a point of heat that the page says are in the bag: beside a bag of gas, not in it. And the page's own pump works beside it.
		const h = harness();
		h.receive({ type: 'tune', values: {} });
		h.receive({ type: 'pipes', pipes: [{ flow: 0.002, capacity: 0.0005, inlets: [{ x: 0.05, y: 0.03, radius: 0.01 }], outlets: [{ x: 0.1, y: 0.05, radius: 0.01, bag: true }] }] });
		h.receive({ type: 'heat', heat: [{ x: 0.1, y: 0.05, radius: 0.015, power: 20, bag: true }] });
		h.receive({ ...scene, bag: { ...spec, immersed: true, tank: 2, way: 'in', flow: 0.0005 } });
		h.pass(1500);
		const ports = h.simulation.pipes.read().ports, shown = last(h);
		check('a port and a point of heat that the page says are in the bag lie beside a bag of gas, and the pump runs', !failed(h) && ports.length === 2 && ports.every((port) => !port.bag) && shown.flow?.pumpAt === 0 && shown.bag.gas.amount > shown.bag.gas.full
			&& h.simulation.stats.unconverged === 0, `${ports.length} ports, ${ports.filter((port) => port.bag).length} in the bag; gas ${(shown.bag.gas.amount / shown.bag.gas.full).toFixed(2)} times what filled it`);
		h.receive({ type: 'pipes', pipes: [{ flow: 0.001, capacity: 0.0005, inlets: [{ x: 0.05, y: 0.03, radius: 0.01, bag: true }], outlets: [{ x: 0.15, y: 0.03, radius: 0.01 }] }] });
		h.receive({ type: 'heat', heat: [{ x: 0.1, y: 0.05, radius: 0.015, power: -20, bag: true }] });
		h.pass(500);
		check('…and so when the pipes and the heat are set again while it runs', !failed(h) && h.simulation.pipes.read().ports.every((port) => !port.bag));
	}
	{
		// In the air it lies on the floor alone; with gas on and thin air, three of them, and blocks beside one.
		const h = harness();
		h.receive({ type: 'tune', values: {} });
		h.receive({ ...scene, bag: { ...spec, y: 0.1, immersed: false, tank: 2, way: 'stop', flow: 0.001 } });
		h.pass(2500);
		const alone = last(h);
		check('in the air a bag of gas lies on the floor, alone in the box', h.simulation.state.n === 0 && lowest(alone.bag) < 0.002 && alone.bag.around === undefined && alone.bag.gas.base === 101325 && !failed(h), `lowest node at ${(lowest(alone.bag) * 1000).toFixed(2)} mm`);
		h.receive({ type: 'tune', values: { atmosphere: 101325 / 20 } });
		h.receive({ type: 'blocks', blocks: [{ shape: 'box', x: 0.1, y: 0.15, width: 0.06, height: 0.03, density: 3000 }], strand: null });
		h.receive({ ...scene, fill: 0.6, bag: { ...spec, y: 0.035, immersed: true, tank: 2, way: 'stop', flow: 0.001 } });
		const thin = last(h);
		h.pass(3000);
		check('with the page\'s gas on, a bag of gas counts its gas from the page\'s atmosphere, and a block lies beside it', thin.bag.gas.base === 101325 / 20 && last(h).blocks?.length === 1 && h.simulation.stats.unconverged === 0 && !failed(h), `${last(h).bag.gas.push.toFixed(0)} Pa over ${thin.bag.gas.base.toFixed(0)}`);
		// (Until record 88 the solver refused several bags in a box with an atmosphere, and the page's scene stopped with its words.)
		h.receive({ type: 'blocks', blocks: [], strand: null });
		const three = [{ ...spec, x: 0.06, y: 0.04 }, { ...spec, x: 0.14, y: 0.04 }, { ...spec, x: 0.1, y: 0.11 }];
		h.receive({ ...scene, bag: three[0], bags: three });
		h.pass(2500);
		const shown = last(h);
		check('three bags of gas with the page\'s gas on: the frames tell the gas of each, counted from the page\'s atmosphere, and they have no hose', h.simulation.bags.count === 3 && Boolean(shown.bag.gas) && shown.bag.gas.base === 101325 / 20 && shown.bag.more.length === 2 && shown.bag.more.every((other) => other.gas?.amount > 0 && other.gas.base === 101325 / 20) && shown.bag.tank === undefined && shown.bag.holds === 0
			&& h.simulation.stats.unconverged === 0 && !failed(h), `${[shown.bag, ...shown.bag.more].map((bag) => (bag.gas.amount * 1e4).toFixed(1)).join(', ')} cm2`);
	}
	{
		// What the page's own script asks for: 「空気」 is gas, and nothing is tied into such a bag.
		const asks = text(/if \(bagging\.content === 'air'\) spec\.gas = true;/);
		const bagTakes = new Function('besideBag', 'bagging', `${text(/const bagTakes = \(\) => [^\n]*\n/)} return bagTakes;`);
		const takes = (content, beside) => bagTakes(() => beside, { content })();
		check('the page asks for a bag of gas where the bag\'s content is 「空気」, and ties no port or point of heat into one', asks.length > 0 && takes('oil', true) === true && takes('scene', true) === true && takes('air', true) === false && takes('oil', false) === false
			&& page.includes('const tied = (port) => Boolean(port.inBag) && bagTakes();') && page.includes('const heatTied = (point) => point.inBag && bagTakes();') && page.includes('const now = bagTakes() ? bagShown : null;'));
	}
	check('the page says what a bag of air is, how its pump works and what does not go into it',
		html.includes('「空気」にすると、袋は風船になります。') && html.includes('体積 × 圧力が変わりません') && html.includes('入るのは置いたときの 3 倍まで、抜けるのは膜がたるむ手前までです。') && html.includes('入口や出口の口と、温める点・冷やす点は、風船には差せません。')
			&& html.includes('袋の中身に空気を選ぶと、風船になります') && html.includes('「気体」が「入」の箱にも、2 つ以上置けます') && html.includes('<dt>袋の中身</dt>'));
}
// 47. Soap on the page (record 89). 「洗剤」 is one of the things a touch adds, and a button puts it into all the water. The frames show
// soapy water a little cloudy, and both the water and the oil as milk where the solver weighs the two as one. Oil that lies on soapy
// water unstirred keeps its colour.
{
	const failed = (h) => h.sent.some((message) => message.type === 'failed');
	const last = (h) => h.sent.findLast((message) => message.type === 'frame');
	const text = (pattern) => { const found = page.match(pattern); if (!found) throw new Error(`${pattern} was not found in the built page.`); return found[0]; };
	const scene = { type: 'scene', liquids: ['oil', 'water'], arrangement: 'layered', fill: 0.6, shape: 'box' };
	const shaking = (shakeG) => ({ type: 'motion', motion: { tilt: [0, 1], shakeG, shakeHz: 3, tumbling: false } });
	/** The mean colour and strength (0 to 1) that the last frame gives the particles of one liquid. */
	const tone = (h, name) => {
		const { n, kind } = h.simulation.state, dye = last(h).dye, k = h.simulation.kinds.findIndex((entry) => entry.name === name), sum = [0, 0, 0, 0];
		if (!dye) return null;
		let count = 0;
		for (let p = 0; p < n; p += 1) if (kind[p] === k) { for (let a = 0; a < 4; a += 1) sum[a] += dye[4 * p + a] / 255; count += 1; }
		return sum.map((value) => value / Math.max(1, count));
	};
	/** The least and the most of the oil's share of the particles, over the bands of 10 mm that hold twenty or more. */
	const spread = (h) => {
		const s = h.simulation.state, k = h.simulation.kinds.findIndex((entry) => entry.name === 'oil'), bands = Array.from({ length: 20 }, () => [0, 0]);
		for (let p = 0; p < s.n; p += 1) { const band = Math.min(19, Math.floor(s.y[p] / 0.01)); bands[band][0] += 1; if (s.kind[p] === k) bands[band][1] += 1; }
		const shares = bands.filter(([all]) => all >= 20).map(([all, mine]) => mine / all);
		return [Math.min(...shares), Math.max(...shares)];
	};
	const told = (tones) => tones.map((value) => value.toFixed(2)).join(' ');
	const h = harness();
	h.receive({ type: 'tune', values: {} });
	h.receive(scene);
	h.pass(200);
	const waters = h.simulation.state.kind.slice(0, h.simulation.state.n).filter((k) => h.simulation.kinds[k].name === 'water').length;
	{
		// The button: soap in all the water, at once, with what is dissolved there already.
		h.receive({ type: 'solute', name: 'yellow', at: { x: 0.05, y: 0.03, radius: 0.012 } });
		const dyed = h.simulation.solutes.read().yellow.total;
		h.receive({ type: 'solute', preset: 'soap' });
		const held = h.simulation.solutes.read(), water = tone(h, 'water'), oil = tone(h, 'oil');
		check('the page\'s button puts soap into all the water, and leaves what is dissolved there', Math.abs(held.soap.total - 0.1 * waters) < 1e-9 && held.soap.least > 0.0999 && held.yellow.total === dyed && dyed > 20 && !failed(h),
			`${held.soap.total.toFixed(1)} measures in ${waters} particles of water; ${held.yellow.total.toFixed(0)} of yellow as before`);
		check('…soapy water shows a little cloudy at once, and oil that lies on it unstirred keeps its colour', water !== null && water[3] > 0.2 && water[3] < 0.3 && water[2] > 0.9 && oil.every((value) => value === 0), water ? `water ${told(water)}, oil ${told(oil)}` : 'no colours sent');
		h.pass(1000);
		const rested = tone(h, 'oil');
		check('…also a second later', rested.every((value) => value < 0.01) && !failed(h), `oil ${told(rested)}`);
	}
	{
		// Shaken as hard as the page's own shake goes (2 g; here at 3 Hz, for 6 s), and left alone: milk.
		h.receive(shaking(2));
		h.pass(6000);
		h.receive(shaking(0));
		h.pass(12000);
		const mixed = spread(h), water = tone(h, 'water'), oil = tone(h, 'oil');
		check('shaken as hard as the page shakes, oil and soapy water stay mixed, and the frames show both as milk', mixed[0] > 0.3 && mixed[1] < 0.7 && oil[3] > 0.6 && water[3] > 0.6 && oil[0] > 0.9 && oil[1] > 0.9 && oil[2] > 0.8 && h.simulation.stats.unconverged === 0 && !failed(h),
			`twelve seconds after: the oil's share ${(100 * mixed[0]).toFixed(0)} to ${(100 * mixed[1]).toFixed(0)}% by 10 mm of height; oil ${told(oil)}, water ${told(water)}`);
		// Everything dissolved taken out: the colours end, and the liquids part.
		h.receive({ type: 'solute', clear: true });
		check('taking everything out takes the soap out and ends the colours', last(h).dye === undefined && !h.simulation.solutes.on);
		h.pass(12000);
		const parted = spread(h);
		check('…and oil and water part again', parted[0] < 0.02 && parted[1] > 0.98 && !failed(h), `${(100 * parted[0]).toFixed(0)} to ${(100 * parted[1]).toFixed(0)}%`);
	}
	{
		// A touch: soap where the finger is, a measure a particle; and 「ぬく」 takes it out there.
		const at = { x: 0.1, y: 0.03, radius: 0.012 };
		h.receive({ type: 'solute', name: 'soap', at });
		const put = h.simulation.solutes.read().soap;
		h.receive({ type: 'solute', name: 'none', at });
		const gone = h.simulation.solutes.read().soap;
		check('a touch adds soap where the finger is, and 「ぬく」 takes it out there', put.total > 40 && put.total < 100 && put.most === 1 && (gone === undefined || gone.total === 0) && !failed(h), `${put.total.toFixed(0)} particles of water took a measure each`);
	}
	// (The page shows liquid as full of soap by the solver's own number.)
	const { SOAP_FULL } = await import('./mac-apic.mjs');
	check('the page offers soap among the things to add and as a button, and says what it does',
		text(/\{ value: 'soap', label: '洗剤' \}/).length > 0 && SOAP_FULL > 0 && page.includes(`, SOAP_FULL = ${SOAP_FULL};`) && html.includes('<button type="button" id="dye-soap">水に洗剤を入れる</button>') && page.includes("element('dye-soap').addEventListener('click', () => sendSolute({ preset: 'soap' }));")
			&& html.includes('洗剤の入った水は、よく振ると、油と混ざったまま白くにごります（乳化）。') && html.includes('洗剤は、水に 50 分の 1 ほど溶けていれば、油を水の中にとどめます。'));
}
// 48. A box without an end on the page (records 90 and 91). 「左右が繋がる」 among the shapes is the solver's `ring` with the grid riding
// the stream: the frames carry the particles where they are in the box, and the report tells how fast the liquid goes round. Since
// record 91 blocks, a wheel and pipes go in such a box (the grid stays while something is fixed to it, and is turned along the box
// so that its own seam lies where nothing is); gas, heat, weeds and soap still wait. And every liquid of the page's boxes rubs on
// the panes (`paneViscosity`).
{
	const failed = (h) => h.sent.some((message) => message.type === 'failed');
	const last = (h, type = 'frame') => h.sent.findLast((message) => message.type === type);
	const text = (pattern) => { const found = page.match(pattern); if (!found) throw new Error(`${pattern} was not found in the built page.`); return found[0]; };
	const scene = { type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.6, shape: 'ring' };
	const tilt = (degrees) => ({ type: 'motion', motion: { tilt: [Math.sin((degrees * Math.PI) / 180), Math.cos((degrees * Math.PI) / 180)], shakeG: 0, shakeHz: 2, tumbling: false } });
	const pump = { flow: 0.003, capacity: 0.0005, inlets: [{ x: 0.05, y: 0.03, radius: 0.01 }], outlets: [{ x: 0.15, y: 0.17, radius: 0.01 }] };
	const wheel = { x: 0.13, y: 0.06, radius: 0.03, thickness: 0.006, paddles: 6, drive: 'free', speed: 0, friction: 0.5, load: 0 };
	const block = { shape: 'box', width: 0.03, height: 0.03, x: 0.1, y: 0.16, density: 500 };
	/** How far apart the frame's particles lie from the solver's, each `offset` along the box (m), and how many lie outside it. */
	const framed = (h) => {
		const s = h.simulation.state, shown = last(h), offset = h.simulation.ring.offset;
		let apart = 0, outside = 0;
		for (let p = 0; p < s.n; p += 37) { let x = s.x[p] + offset; if (x >= 0.2) x -= 0.2; apart = Math.max(apart, Math.abs(shown.positions[2 * p] - x)); }
		for (let p = 0; p < s.n; p += 1) if (!(shown.positions[2 * p] >= 0 && shown.positions[2 * p] <= 0.2)) outside += 1;
		return { apart, outside, offset };
	};
	const h = harness();
	h.receive({ type: 'tune', values: {} });
	h.receive(scene);
	{
		const told = last(h, 'scene'), of = h.simulation;
		check('a scene whose shape is `ring` has the box\'s left and right walls as one seam with the grid riding, and the page is told so', of.ring.on && of.ring.rides && told.box.ring === true && told.box.shape === 'box' && !failed(h),
			`${told.particles} particles`);
		check('…with nothing put in it, it holds the liquids: no gas with a pressure, nothing boils or freezes', of.options.atmosphere === 0 && of.options.boiling === false && of.options.freezing === false
			&& of.pipes.read().ports.length === 0 && of.wheel.read() === null && (of.solids.read()?.blocks ?? []).length === 0);
		// Weeds, heat and soap wait in it.
		h.receive({ type: 'weeds', weeds: [{ x: 0.05, y: 0.004, length: 0.06 }] });
		h.receive({ type: 'heat', heat: [{ x: 0.1, y: 0.05, radius: 0.012, power: 300 }] });
		h.receive({ type: 'solute', preset: 'soap' });
		h.receive({ type: 'solute', name: 'soap', at: { x: 0.1, y: 0.05, radius: 0.012 } });
		h.pass(200);
		check('…weeds, a point of heat and soap asked for meanwhile are not laid into it: nothing fails', !failed(h) && of.weeds.read().length === 0 && of.heat.read().points.length === 0 && !(of.solutes.read().soap?.total > 0));
	}
	{
		// Tilted, it is a river. The frames carry the particles where they are in the box; the report says how fast the river goes round.
		h.receive(tilt(10));
		h.pass(6000);
		const of = h.simulation, s = of.state, report = last(h, 'report'), { apart, outside } = framed(h);
		const pull = G * Math.sin(Math.PI / 18), keeps = 1 / (1 + 0.5 * UPDATE), law = ((pull * UPDATE) / (1 - keeps)) * (1 - keeps ** 720);
		check('…tilted, it is a river: the report tells how fast the liquid goes round the box, and the frames carry the particles where they are in it',
			Math.abs(report.stream / law - 1) < 0.03 && Math.abs(report.speed / report.stream - 1) < 0.02 && of.ring.gone > 5 && apart < 1e-6 && outside === 0 && !failed(h),
			`${report.stream.toFixed(2)} m/s after 6 s tilted by 10 degrees (the law: ${law.toFixed(2)}); the grid has gone ${of.ring.gone.toFixed(1)} m, and the frames' places are the grid's with that`);
		// A colour for the picture's left half lies on the box's left half, though the grid has gone on; and one drop of another where a finger is.
		h.receive({ type: 'solute', preset: 'halves' });
		h.receive({ type: 'solute', name: 'magenta', at: { x: 0.003, y: 0.05, radius: 0.012 } });
		const yellow = of.solutes.values('yellow'), magenta = of.solutes.values('magenta'), now = of.ring.offset;
		let left = 0, right = 0, dropped = 0, far = 0;
		for (let p = 0; p < s.n; p += 1) {
			let x = s.x[p] + now; if (x >= 0.2) x -= 0.2;
			if (yellow[p] > 0.5) { if (x < 0.1) left += 1; else right += 1; }
			if (magenta[p] > 0.5) { dropped += 1; const dx = Math.min(Math.abs(x - 0.003), 0.2 - Math.abs(x - 0.003)); if (Math.hypot(dx, s.y[p] - 0.05) > 0.0125) far += 1; }
		}
		check('…a colour for the left half of the picture lies on the left half of the box, and a drop where the finger is, across the seam too', left > 500 && right === 0 && dropped > 20 && far === 0 && !failed(h),
			`${left} particles yellow in the left half and ${right} in the right; a drop at 3 mm from the wall coloured ${dropped}, all within its radius`);
		// (Record 91.) A wheel put into the river: the grid stays where it has got to, and the frames are still told in the box's places.
		// (Put when the grid lies well along the box, so that there is something to tell apart.)
		for (let k = 0; k < 200 && !(of.ring.offset > 0.03 && of.ring.offset < 0.17); k += 1) h.pass(8);
		h.receive({ type: 'wheel', wheel });
		h.pass(600);
		const stayed = framed(h);
		check('…a wheel put into the river stops the grid where it has got to, and the frames still carry the particles where they are in the box', !failed(h) && !of.ring.rides && of.wheel.read() !== null && stayed.offset > 0.001 && stayed.apart < 1e-6 && stayed.outside === 0 && of.stats.unconverged === 0,
			`the grid lies ${(stayed.offset * 1000).toFixed(0)} mm along`);
		h.receive({ type: 'wheel', wheel: null });
	}
	{
		// Back to walls: what waited is in the box again.
		h.receive({ ...scene, shape: 'box' });
		h.pass(100);
		const of = h.simulation, told = last(h, 'scene');
		check('back in a box with walls, what waited is there again: the point of heat, the weed', !of.ring.on && told.box.ring === false && of.heat.read().points.length === 1 && of.weeds.read().length === 1 && !failed(h));
		check('…and every liquid of the page\'s boxes rubs on the panes, the thicker the harder', of.options.paneViscosity === 0.4 && of.options.paneFriction === 0.5 && text(/const PANE_VISCOSITY = 0\.4;/).length > 0);
	}
	{
		// (Record 91.) A pump, a wheel and a block asked for before the scene: a box with a seam takes them, at the box's places.
		const t = harness();
		t.receive({ type: 'tune', values: {} });
		t.receive({ type: 'pipes', pipes: [pump] });
		t.receive({ type: 'wheel', wheel });
		t.receive({ type: 'blocks', blocks: [block], strand: null });
		t.receive(scene);
		const of = t.simulation, ports = of.pipes.read().ports, turned = of.wheel.read();
		check('a pump and a wheel asked for before the scene are in the box with a seam, at the box\'s places; with a wheel the blocks wait, as between walls', !failed(t) && of.ring.on
			&& ports.length === 2 && near(ports[0].x, 0.05) && near(ports[1].x, 0.15) && near(turned.x, 0.13) && (of.solids.read()?.blocks ?? []).length === 0,
			`ports at ${ports.map((port) => (port.x * 1000).toFixed(0)).join(' and ')} mm, the wheel at ${(turned.x * 1000).toFixed(0)} mm, the grid ${(of.ring.offset * 1000).toFixed(0)} mm along`);
		t.pass(1500);
		const framedNow = framed(t), inFrame = last(t);
		check('…the grid stays while they are in it, and the frames still carry the particles and the wheel where they are in the box', !failed(t) && !of.ring.rides && framedNow.apart < 1e-6 && framedNow.outside === 0 && near(inFrame.wheel.x, 0.13)
			&& of.stats.unconverged === 0, `the grid ${(framedNow.offset * 1000).toFixed(0)} mm along`);
		t.receive({ type: 'wheel', wheel: null });
		t.pass(100);
		const blocks = of.solids.read()?.blocks ?? [];
		check('…the wheel taken away, the block that waited is put where it was asked, across the box\'s places', !failed(t) && blocks.length === 1 && Math.abs(blocks[0].x - 0.1) < 0.004, `at ${blocks.length ? (blocks[0].x * 1000).toFixed(1) : '-'} mm`);
		// A tap of sand waits in such a box.
		t.receive({ type: 'pipes', pipes: [{ ...pump, source: 'sand' }] });
		t.pass(300);
		check('…a tap of sand waits in it: nothing fails, and no sand comes', !failed(t) && !of.kinds.some(({ name }) => of.liquids[name].grains));
	}
	{
		// (Record 91.) A light block floats round with the river and passes the line: its corners then lie past a side, its middle in the box.
		const t = harness();
		t.receive({ type: 'tune', values: {} });
		t.receive({ type: 'blocks', blocks: [{ ...block, y: 0.14 }], strand: null });
		t.receive(scene);
		t.receive(tilt(5));
		let past = 0, middleOut = 0, frames = 0, wide = 0, seen = 0;
		for (let k = 0; k < 500; k += 1) {
			t.pass(8);
			const shown = last(t);
			if (shown.blocks?.length !== 1 || shown.positions === undefined) continue;
			frames += 1;
			const xs = Array.from(shown.blocks[0].corners).filter((_, i) => i % 2 === 0), low = Math.min(...xs), high = Math.max(...xs), middle = (low + high) / 2;
			if (low < 0 || high > 0.2) past += 1;
			if (!(middle > -0.001 && middle < 0.201)) middleOut += 1;
			wide = Math.max(wide, high - low);
		}
		const of = t.simulation;
		check('a floating block goes round with the river and across the line: then a corner lies past a side, its middle stays in the box, and it keeps its size', !failed(t) && of.stats.unconverged === 0 && past > 5 && middleOut === 0 && wide < 0.046,
			`${past} of ${frames} frames across the line, the grid ${(of.ring.offset * 1000).toFixed(0)} mm along after ${of.ring.hops} hops`);
	}
	{
		// (Record 91.) A cup of three blocks goes round the same way: the two pins of a pair are told the short way from one another.
		const t = harness();
		t.receive({ type: 'tune', values: {} });
		const cup = [
			{ cup: 0, x: 0.1, y: 0.147, shape: 'box', width: 0.04, height: 0.008, density: 250 },
			{ cup: 0, x: 0.084, y: 0.131, shape: 'box', width: 0.008, height: 0.024, density: 1625 },
			{ cup: 0, x: 0.116, y: 0.131, shape: 'box', width: 0.008, height: 0.024, density: 1625 }
		];
		t.receive({ type: 'blocks', blocks: cup, strand: null });
		t.receive(scene);
		t.receive(tilt(5));
		let pairs = 0, long = 0;
		for (let k = 0; k < 500; k += 1) {
			t.pass(8);
			const welds = last(t).welds;
			for (let a = 0; welds && a < welds.length; a += 4) { pairs += 1; if (Math.abs(welds[a + 2] - welds[a]) > 0.05) long += 1; }
		}
		check('…a cup goes round as one, and the line between the two pins of a pair never spans the picture', !failed(t) && t.simulation.stats.unconverged === 0 && pairs > 500 && long === 0, `${pairs} pairs seen, ${long} long`);
	}
	{
		// Sand and a bag take a box with walls from the shape, as they take it from the round wall.
		const sandy = harness();
		sandy.receive({ type: 'tune', values: {} });
		sandy.receive({ ...scene, liquids: ['water', 'sand'] });
		const withSand = !sandy.simulation.ring.on && !failed(sandy);
		const bagged = harness();
		bagged.receive({ type: 'tune', values: {} });
		bagged.receive({ ...scene, bag: { x: 0.1, y: 0.1, radius: 0.04, tension: 10, stiffness: 40, friction: 0.5, immersed: true } });
		check('sand and a bag take a box with walls, whatever the shape says', withSand && !bagged.simulation.ring.on && bagged.simulation.bags.count === 1 && !failed(bagged));
	}
	check('the page offers 「左右が繋がる」 among the shapes, draws the seam as dotted lines, says what waits, and its version',
		text(/\{ value: 'ring', label: '左右が繋がる' \}/).length > 0 && html.includes('.frame.ring::before') && html.includes("const RING_WAITS = ['空気と熱', '気体', '海藻', '粒のかたまり', 'ゴム袋'];")
			&& html.includes('<dt>箱を回る流れ</dt><dd id="stream">–</dd>') && html.includes('「左右が繋がる」は、果てのない箱です。') && html.includes('塊・ひも・水車・入口と出口も置けて') && html.includes('uniform float u_ring;')
			&& html.includes("const REVISION = '記録92・第50版';"));
	check('…what lies across the line is shown twice, both cut at the picture\'s edge, and the walls of the liquid\'s picture are drawn a width aside too',
		page.includes("const blockTwins = ") && page.includes("const wheelTwin = ") && page.includes("'url(#picture-edge)'") && page.includes('const asides = shape.ring ? [-box.size, 0, box.size] : [0];')
			&& html.includes('.frame.ring .ports .pin.heater') && !html.includes('.frame.ring .ports { visibility: hidden; }'));
}

{
	// Record 92: fixed blocks (a sample of obstacles), the stirring rod, and blocks drawn by a finger.
	const failed = (h) => h.sent.some((message) => message.type === 'failed');
	const last = (h) => h.sent.findLast((message) => message.type === 'frame');
	const text = (pattern) => { const found = page.match(pattern); if (!found) throw new Error(`${pattern} was not found in the built page.`); return found[0]; };
	const asking = new Function(`${text(/const blocking = \{[^\n]*\n/)}${text(/const BLOCK_PLACES = [^\n]*\n/)}${text(/const BLOCK_WEIGHTS = [^\n]*\n/)}${text(/const BLOCK_SHAPES = [^\n]*\n/)}${text(/const FIXED_PLACES = [^\n]*\n/)}${text(/const FIXED_SHAPES = [^\n]*\n/)}${text(/const ROD = [^\n]*\n/)}${text(/const CUPS_MOST = [^\n]*\n/)}${text(/const cupAsked = [\s\S]*?\n\];\n/)}${text(/const blocksAsked = \(\) => [\s\S]*?\n\}\);\n/)}`
		+ `${text(/const stranding = \{[^\n]*\n/)}${text(/const STRAND_WEIGHTS = [^\n]*\n/)}${text(/const STRAND_SHAPES = \{[\s\S]*?\n\};\n/)}${text(/const strandAsked = \(\) => \{[\s\S]*?\n\};\n/)}${text(/const DRAW_THIN = [^\n]*\n/)}${text(/const drawnShape = \(points\) => \{[\s\S]*?\n\};\n/)}`
		+ 'return { ask: (count, weight = "mixed", shape = "mixed", rod = false, strand = "none") => { Object.assign(blocking, { count, weight, shape, rod }); stranding.kind = strand; return { blocks: blocksAsked(), strand: strandAsked() }; }, drawn: drawnShape };')();
	const boxOf = (spec) => {
		const points = spec.corners ? spec.corners.map(([x, y]) => [spec.x + x, spec.y + y]) : spec.shape === 'disc' ? [[spec.x - spec.radius, spec.y - spec.radius], [spec.x + spec.radius, spec.y + spec.radius]] : [[spec.x - spec.width / 2, spec.y - spec.height / 2], [spec.x + spec.width / 2, spec.y + spec.height / 2]];
		return [Math.min(...points.map((p) => p[0])), Math.max(...points.map((p) => p[0])), Math.min(...points.map((p) => p[1])), Math.max(...points.map((p) => p[1]))];
	};
	const apart = (list) => list.every((a, i) => list.slice(i + 1).every((b) => { const [al, ar, ab, at] = boxOf(a), [bl, br, bb, bt] = boxOf(b); return ar < bl || br < al || at < bb || bt < ab; }));
	const inside = (list) => list.every((a) => { const [l, r, b, t] = boxOf(a); return l > 0 && r < 0.2 && b > 0 && t < 0.2; });
	const fixed = [1, 3, 6].map((count) => asking.ask(count, 'fixed', 'mixed', true).blocks);
	check('「固定」 asks for blocks that are held fast, down in the box, clear of each other and of the rod, and the boards of two sides tip towards the middle',
		fixed.map((list) => list.length).join() === '2,4,7' && fixed.every((list) => list.slice(0, -1).every((block) => block.fixed === true) && !list.at(-1).fixed && apart(list) && inside(list)) && fixed[2].slice(0, -1).every((block) => block.y <= 0.115)
			&& fixed[1][0].corners[0][1] > fixed[1][0].corners[1][1] && fixed[1][1].corners[0][1] < fixed[1][1].corners[1][1]);
	const rod = asking.ask(0, 'fixed', 'box', true).blocks, plain = asking.ask(3).blocks;
	check('the rod is one board of 12 x 60 mm by the right wall, a little heavier than water, and nothing else changes without it',
		rod.length === 1 && rod[0].width === 0.012 && rod[0].height === 0.06 && rod[0].density === 1100 && !rod[0].fixed && inside(rod) && plain.length === 3 && plain.every((block) => !block.fixed));
	const most = asking.ask(6, 'mixed', 'cup', true, 'hung');
	check('two cups, the hung strand and the rod stay within the 20 pieces of the solver', most.blocks.length + most.strand.points.length - 1 === 20 && asking.ask(6, 'mixed', 'cup', true).blocks.length === 11 && asking.ask(6, 'mixed', 'cup', false, 'hung').blocks.length === 10);
	// The shapes that a finger draws (mm).
	const loop = Array.from({ length: 25 }, (_, k) => [60 + 26 * Math.cos((2 * Math.PI * k) / 24), 60 + 18 * Math.sin((2 * Math.PI * k) / 24)]);
	const areaOf = (corners) => corners.reduce((sum, [ax, ay], k) => { const [bx, by] = corners[(k + 1) % corners.length]; return sum + (ax * by - bx * ay) / 2; }, 0);
	const narrowOf = (corners) => Math.min(...corners.map((a, k) => { const b = corners[(k + 1) % corners.length], length = Math.hypot(b[0] - a[0], b[1] - a[1]); return Math.max(...corners.map((q) => ((b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0])) / length)); }));
	const round = asking.drawn(loop), board = asking.drawn([[110, 70], [130, 62], [150, 50], [170, 40]]), corner = asking.drawn([[20, 20], [80, 20], [80, 40], [40, 40], [40, 80], [20, 80], [20, 20]]);
	check('a loop becomes the convex shape of 12 corners round it, counter-clockwise about its middle; a dent is filled', round.corners.length === 12 && areaOf(round.corners) > 0.92 * Math.PI * 26 * 18 && Math.hypot(round.x - 60, round.y - 60) < 0.5 && corner.corners.length === 5 && areaOf(corner.corners) > 2000,
		`${round.corners.length} corners, ${areaOf(round.corners).toFixed(0)} mm^2; the dented one ${corner.corners.length} corners`);
	check('a line becomes a board of 12 mm along it', board.corners.length === 4 && Math.abs(narrowOf(board.corners) - 12) < 0.01 && Math.abs(areaOf(board.corners) - 12 * Math.hypot(60, 30)) < 1, `${narrowOf(board.corners).toFixed(2)} mm wide`);
	check('what is tiny or huge is not a block, and is said why', Boolean(asking.drawn([[100, 150], [104, 152]]).why) && Boolean(asking.drawn([[10, 10], [190, 10], [190, 190], [10, 190]]).why));
	// In the box.
	const scene = { type: 'scene', liquids: ['water', 'oil'], arrangement: 'layered', fill: 0.5, shape: 'box' };
	const metres = (shape, extra) => ({ x: shape.x / 1000, y: shape.y / 1000, corners: shape.corners.map(([x, y]) => [x / 1000, y / 1000]), ...extra });
	const blocksOf = (h) => h.simulation.solids.read()?.blocks ?? [];
	{
		const h = harness();
		h.receive({ type: 'tune', values: {} });
		h.receive(scene);
		h.pass(500);
		const before = h.simulation.state.n;
		h.receive({ type: 'draw-block', block: metres(round, { density: 1000, fixed: true }) });
		h.receive({ type: 'draw-block', block: metres(board, { density: 500 }) });
		h.pass(2000);
		const [held, loose] = blocksOf(h);
		check('a drawn block is put into the box that runs, among the liquid; a fixed one stays where it was drawn and a light one rises', blocksOf(h).length === 2 && held.fixed && Math.abs(held.x - round.x / 1000) < 1e-9 && Math.abs(held.y - round.y / 1000) < 1e-9 && !loose.fixed && loose.y > board.y / 1000 + 0.005 && h.simulation.state.n === before && h.simulation.stats.unconverged === 0 && !failed(h),
			`held at ${(held.x * 1000).toFixed(1)}, ${(held.y * 1000).toFixed(1)} mm; the light one from ${board.y.toFixed(0)} to ${(loose.y * 1000).toFixed(0)} mm`);
		h.receive({ type: 'pull', id: held.id, to: { x: 0.15, y: 0.15, at: { x: held.x, y: held.y } } });
		h.pass(500);
		check('a finger does not move a fixed block', blocksOf(h)[0].x === held.x && blocksOf(h)[0].y === held.y && !failed(h));
		h.receive(scene);
		check('the drawn blocks are there again when the scene starts again', blocksOf(h).length === 2 && !failed(h));
		h.receive({ type: 'blocks', blocks: Array.from({ length: 20 }, (_, k) => ({ x: 0.012 + 0.025 * (k % 8), y: 0.14 + 0.02 * Math.floor(k / 8), shape: 'box', width: 0.016, height: 0.016, density: 900 })), strand: null });
		h.pass(200);
		h.receive({ type: 'draw-block', block: metres(round, { density: 1000, fixed: true }) });
		check('a block beyond the 20 pieces is not put, and is said', blocksOf(h).length === 20 && h.sent.some((message) => message.type === 'said' && message.text.includes('これ以上')) && !failed(h));
		h.receive({ type: 'blocks', blocks: [], strand: null });
		h.receive({ type: 'wheel', wheel: { x: 0.1, y: 0.1, radius: 0.03, thickness: 0.008, paddles: 6, drive: 'free', speed: 0, friction: 0.5, load: 0 } });
		h.pass(200);
		h.receive({ type: 'draw-block', block: metres(round, { density: 1000, fixed: true }) });
		check('beside a wheel a drawn block waits, and is said', blocksOf(h).length === 0 && h.sent.some((message) => message.type === 'said' && message.text.includes('水車')) && !failed(h));
	}
	{
		// The rod, held by its upper end and taken round: the liquid moves with it.
		const h = harness();
		h.receive({ type: 'tune', values: {} });
		h.receive({ type: 'blocks', blocks: asking.ask(0, 'mixed', 'mixed', true).blocks, strand: null });
		h.receive(scene);
		h.pass(2000);
		const speed = () => { const p = h.simulation.state; let sum = 0; for (let k = 0; k < p.n; k += 1) sum += p.vx[k] ** 2 + p.vy[k] ** 2; return Math.sqrt(sum / p.n); };
		const water = () => { const p = h.simulation.state; let up = 0; for (let k = 0; k < p.n; k += 1) if (p.kind[k] === 0 && p.y[k] > 0.06) up += 1; return up; };
		const stick = blocksOf(h)[0], grip = { x: stick.x, y: stick.y + 0.026 }, still = water();
		h.receive({ type: 'pull', id: stick.id, to: { ...grip, at: grip } });
		let fastest = 0, lifted = 0;
		for (let k = 0; k < 250; k += 1) {
			const a = (k / 62.5) * 2 * Math.PI;
			h.receive({ type: 'pull', id: stick.id, to: { x: 0.1 + 0.055 * Math.sin(a), y: 0.085 + 0.02 * Math.cos(a) } });
			h.pass(16);
			fastest = Math.max(fastest, speed()); lifted = Math.max(lifted, water() - still);
		}
		check('the rod stirs: taken round for 4 s it moves the liquid and carries water up into the oil', fastest > 0.1 && lifted > 50 && h.simulation.stats.unconverged === 0 && !failed(h), `liquid at up to ${(fastest * 1000).toFixed(0)} mm/s, ${lifted} more particles of water above 60 mm`);
	}
	check('the panel offers 「固定」, the rod and drawing, says what they do, and its version',
		html.includes("{ value: 'fixed', label: '固定' }") && html.includes('id="block-rod"') && html.includes('id="block-draw"') && html.includes('id="block-undraw"') && html.includes('指で描いて置く') && html.includes('障害物の見本') && html.includes("const REVISION = '記録92・第50版';"));
}

console.log(failures === 0 ? 'all checks passed' : `${failures} checks FAILED`);
process.exit(failures === 0 ? 0 : 1);
