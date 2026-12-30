// Checks the engine of the viewer (the function its worker runs) against the lab's motion model
// (src/lib/mpm/scenes/si-liquids-motion.ts) and the prototype's own measures, with a clock that this
// script moves. Run it after changing viewer.html or mac-apic.mjs:
//
//   node scripts/implicit-pressure/build-viewer.mjs && node scripts/implicit-pressure/check-viewer.mjs
//
// (check-viewer-2.mjs goes on from here: this file takes as long as one run may. Several bags on the page, record 85.)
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

// 1. At rest the pull is straight down and the clock is kept.
{
	const h = harness();
	h.receive({ type: 'tune', values: {} });
	h.receive({ type: 'scene', liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.7 });
	check('scene message', h.sent[0].type === 'scene' && h.sent[0].particles === 4480 && h.sent[0].kind.length === 4480 && h.sent[1].type === 'frame' && h.sent[1].positions.length === 8960);
	h.pass(1000);
	check('one second of clock is 120 updates', near(h.simulation.time, 1, UPDATE + 1e-9), `time ${h.simulation.time.toFixed(4)}`);
	check('pull at rest', h.pulls.every(([, x, y]) => x === 0 && near(y, -G)));
	const reports = h.sent.filter((message) => message.type === 'report');
	const last = reports.at(-1);
	const own = h.simulation.diagnostics().liquids;
	check('reports every half second', reports.length >= 2 && reports.length <= 3, `${reports.length} reports`);
	check('purity equals the prototype\'s', last.purity.every((entry, index) => entry.name === own[index].name) , last.purity.map((entry) => entry.value.toFixed(4)).join(' '));
	const advanced = reports.filter((report) => report.advanced).reduce((sum, report) => [sum[0] + report.advanced.simulated, sum[1] + report.advanced.wall], [0, 0]);
	check('clock kept', near(advanced[0] / advanced[1], 1, 0.02), `${(advanced[0] / advanced[1]).toFixed(3)}`);
	// A transferred buffer is detached in the engine's thread, which slows every array access there in some engines (record 17).
	check('frames reach the page as copies, never as transfers', h.waits.transfers === 0 && h.sent.filter((message) => message.type === 'frame').length > 100);
}
// 1b. Purity against diagnostics at the same instant.
{
	const h = harness();
	h.receive({ type: 'scene', liquids: ['oil', 'water', 'syrup'], arrangement: 'inverted', fill: 0.7 });
	h.pass(1500);
	h.receive({ type: 'pace', running: false, speed: 1 });
	h.pass(20);
	const last = h.sent.filter((message) => message.type === 'report').at(-1);
	const own = h.simulation.diagnostics();
	check('purity equals diagnostics() after 1.5 s of overturn', last.purity.every((entry, index) => near(entry.value, own.liquids[index].purity, 1e-12)), `${last.purity.map((entry) => entry.value.toFixed(3)).join(' ')} vs ${own.liquids.map((entry) => entry.purity.toFixed(3)).join(' ')}`);
	check('speed equals diagnostics()', near(last.speed, own.rmsSpeed, 1e-12), `${(last.speed * 1000).toFixed(1)} mm/s`);
	const before = h.simulation.time;
	h.pass(500);
	check('paused: time stands still', h.simulation.time === before);
}
// 2. Shake: A g sin(2 pi f (t - t0)) from the moment it is switched on, sideways only.
{
	const h = harness();
	h.receive({ type: 'scene', liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.7 });
	h.pass(250);
	const since = h.simulation.time;
	h.receive({ type: 'motion', motion: { tilt: [0, 1], shakeG: 0.5, shakeHz: 2, tumbling: false } });
	const from = h.pulls.length;
	h.pass(1500);
	const during = h.pulls.slice(from);
	const worst = Math.max(...during.map(([time, x, y]) => Math.max(Math.abs(x - 0.5 * G * Math.sin(2 * Math.PI * 2 * (time - since))), Math.abs(y + G))));
	check('shake follows 0.5 g sin(2 pi 2 Hz t) from switch-on', worst < 1e-9, `worst difference ${worst.toExponential(2)} m/s^2 over ${during.length} steps`);
	check('shake starts without a jump', during[0][1] === 0);
	// Changing the rate keeps the phase.
	const at = h.pulls.at(-1);
	h.receive({ type: 'motion', motion: { tilt: [0, 1], shakeG: 0.5, shakeHz: 5, tumbling: false } });
	h.pass(12);
	const next = h.pulls.at(-1);
	check('changing the rate does not move the phase', Math.abs(next[1] - at[1]) < 0.5 * G * 2 * Math.PI * 5 * (next[0] - at[0]) + 1e-9, `${at[1].toFixed(3)} -> ${next[1].toFixed(3)} m/s^2`);
	h.receive({ type: 'motion', motion: { tilt: [0, 1], shakeG: 0, shakeHz: 2, tumbling: false } });
	h.pass(100);
	check('shake off: straight down again', h.pulls.at(-1)[1] === 0 && near(h.pulls.at(-1)[2], -G));
}
// 3. Tumble: the lab's rotation, one turn per 4 s, starting from the tilt.
{
	const h = harness();
	h.receive({ type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.5 });
	h.pass(100);
	const since = h.simulation.time;
	h.receive({ type: 'motion', motion: { tilt: [0, 1], shakeG: 0, shakeHz: 2, tumbling: true } });
	const from = h.pulls.length;
	h.pass(4000);
	const during = h.pulls.slice(from);
	const worst = Math.max(...during.map(([time, x, y]) => {
		const angle = (2 * Math.PI * (time - since)) / 4;
		// The lab: [x, y] = [x cos + y sin, y cos - x sin] with y down the screen; the solver's y is up.
		return Math.max(Math.abs(x - G * Math.sin(angle)), Math.abs(y + G * Math.cos(angle)));
	}));
	check('tumble turns once per 4 s as in the lab', worst < 1e-8, `worst difference ${worst.toExponential(2)} m/s^2 over ${during.length} steps`);
	const quarter = during.find(([time]) => time - since >= 1 - 1e-9);
	check('after a quarter turn "down" is to the right', near(quarter[1], G, 1e-6) && Math.abs(quarter[2]) < 1e-6, `${quarter[1].toFixed(3)}, ${quarter[2].toFixed(3)}`);
}
// 4. Kick: 3 g upward for 0.05 s of simulated time, starting with the next update.
{
	const h = harness();
	h.receive({ type: 'scene', liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.7 });
	h.pass(200);
	const from = h.pulls.length;
	const since = h.simulation.time;
	h.receive({ type: 'kick' });
	h.pass(400);
	const during = h.pulls.slice(from);
	const kicked = during.filter(([, , y]) => near(y, 2 * G));
	const impulse = during.reduce((sum, [time, , y], index) => sum + (y + G) * ((during[index + 1]?.[0] ?? time) - time), 0);
	check('kick lasts 0.05 s', kicked.length > 0 && near(kicked[0][0], since) && kicked.every(([time]) => time < since + 0.05 - 1e-9) && during.filter(([time]) => time >= since + 0.05 - 1e-9).every(([, , y]) => near(y, -G)), `${kicked.length} steps, first at +${((kicked[0]?.[0] ?? 0) - since).toFixed(4)} s`);
	check('kick impulse is 3 g x 0.05 s', near(impulse, 3 * G * 0.05, 1e-9), `${impulse.toFixed(4)} m/s`);
}
// 5. Drag: the tilt is the lab's (y down the screen), at most 1 g.
{
	const h = harness();
	h.receive({ type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.5 });
	h.receive({ type: 'motion', motion: { tilt: [0.9, 0], shakeG: 0, shakeHz: 2, tumbling: false } });
	h.pass(50);
	check('tilt to the right', near(h.pulls.at(-1)[1], 0.9 * G) && near(h.pulls.at(-1)[2], 0));
	h.receive({ type: 'motion', motion: { tilt: [0, -0.5], shakeG: 0, shakeHz: 2, tumbling: false } });
	h.pass(50);
	check('tilt up the screen is up in the solver', near(h.pulls.at(-1)[1], 0) && near(h.pulls.at(-1)[2], 0.5 * G));
	check('frame carries the pull in g', near(h.sent.filter((message) => message.type === 'frame').at(-1).gravity[1], 0.5));
}
// 6. Tuning reaches the solver while it runs; a new scene starts with it.
{
	const h = harness();
	h.receive({ type: 'tune', values: { waterViscosity: 0.5, driftSeconds: 0.1, courant: 0.8, stepsAtMost: 2, viscosityScale: 1 } });
	h.receive({ type: 'scene', liquids: ['oil', 'water', 'syrup'], arrangement: 'columns', fill: 0.7 });
	const { options, kinds, state } = h.simulation;
	const viscosityOf = (name) => state.viscosity[state.kind.indexOf(kinds.findIndex((entry) => entry.name === name))];
	check('scene starts with the tuning', options.driftSeconds === 0.1 && options.courant === 0.8 && options.stepsAtMost === 2 && viscosityOf('water') === 0.5 && viscosityOf('oil') === 0.4 && viscosityOf('syrup') === 15);
	h.receive({ type: 'motion', motion: { tilt: [0, 1], shakeG: 2, shakeHz: 5, tumbling: false } });
	h.pass(1200);
	h.receive({ type: 'motion', motion: { tilt: [0, 1], shakeG: 0, shakeHz: 2, tumbling: false } });
	const reports = h.sent.filter((message) => message.type === 'report');
	check('step cap holds under a 2 g shake', reports.at(-1).steps.most === 2, `most ${reports.at(-1).steps.most}, mean ${reports.at(-1).steps.mean.toFixed(2)}`);
	h.receive({ type: 'tune', values: { waterViscosity: 1, viscosityScale: 0 } });
	check('no viscosity', viscosityOf('water') === 0 && viscosityOf('oil') === 0 && viscosityOf('syrup') === 0);
	h.receive({ type: 'tune', values: { viscosityScale: 1, stepsAtMost: 0, courant: 1.6, driftSeconds: 0 } });
	check('viscosity back, with the new water value', viscosityOf('water') === 1 && viscosityOf('oil') === 0.4 && viscosityOf('syrup') === 15 && h.simulation.options.driftSeconds === 0 && h.simulation.options.stepsAtMost === 0);
	h.pass(700);
	check('still running', Number.isFinite(h.sent.filter((message) => message.type === 'report').at(-1).speed) && !h.sent.some((message) => message.type === 'failed'));
}
// 7. Pace: half speed takes twice the clock; a slow device falls behind instead of piling work up.
{
	const h = harness();
	h.receive({ type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.25 });
	h.receive({ type: 'pace', running: true, speed: 0.5 });
	const before = h.simulation.time;
	h.pass(1000);
	check('half speed', near(h.simulation.time - before, 0.5, UPDATE + 1e-9), `${(h.simulation.time - before).toFixed(3)} s in 1 s`);
	h.receive({ type: 'pace', running: true, speed: 1 });
	const start = h.simulation.time;
	h.pass(1000, 100);
	check('ten ticks 100 ms apart advance at most 4 updates each', near(h.simulation.time - start, 10 * 4 * UPDATE, 1e-6), `${((h.simulation.time - start) * 120).toFixed(0)} updates`);
}
// 8. The automatic step cap follows what a step costs on the device, and never goes below two.
for (const [stepCostMs, expected] of [[0.5, 0], [1.5, 4], [3, 2], [5, 2]]) {
	const h = harness({ stepCostMs });
	h.receive({ type: 'tune', values: { capAutomatic: true } });
	h.receive({ type: 'scene', liquids: ['oil', 'water', 'syrup'], arrangement: 'columns', fill: 0.7 });
	h.receive({ type: 'motion', motion: { tilt: [0, 1], shakeG: 2, shakeHz: 2, tumbling: false } });
	h.pass(1500);
	const last = h.sent.filter((message) => message.type === 'report').at(-1);
	check(`automatic cap at ${stepCostMs} ms per step`, h.simulation.options.stepsAtMost === expected && last.cap === expected && (expected === 0 || last.steps.most <= expected) && near(last.stepMs, stepCostMs, 1e-9), `cap ${last.cap}, most ${last.steps.most} steps`);
}
{
	const h = harness({ stepCostMs: 3 });
	h.receive({ type: 'tune', values: { capAutomatic: false, stepsAtMost: 0 } });
	h.receive({ type: 'scene', liquids: ['oil', 'water', 'syrup'], arrangement: 'columns', fill: 0.7 });
	h.receive({ type: 'motion', motion: { tilt: [0, 1], shakeG: 2, shakeHz: 2, tumbling: false } });
	h.pass(1500);
	const last = h.sent.filter((message) => message.type === 'report').at(-1);
	check('without it, no cap is set and none is reported', h.simulation.options.stepsAtMost === 0 && last.cap === null && last.steps.most > 2, `most ${last.steps.most} steps`);
}
// 9. Solving the pressure once per step.
{
	const h = harness();
	h.receive({ type: 'tune', values: { releaseRounds: 0 } });
	h.receive({ type: 'scene', liquids: ['oil', 'water', 'syrup'], arrangement: 'inverted', fill: 0.7 });
	h.pass(1000);
	const { stats, options } = h.simulation;
	check('one pressure solve per step when re-solving is off', options.releaseRounds === 0 && stats.solves === stats.steps && stats.steps > 100, `${stats.solves} solves in ${stats.steps} steps`);
	h.receive({ type: 'tune', values: { releaseRounds: 3 } });
	// (Record 90: shaken. Since the panes rub oil and syrup too, layers that turn over are too calm after a second to need a second solve.)
	h.receive({ type: 'motion', motion: { tilt: [0, 1], shakeG: 2, shakeHz: 2, tumbling: false } });
	h.pass(500);
	check('and more again when it is back on', h.simulation.options.releaseRounds === 3 && stats.solves > stats.steps, `${stats.solves} solves in ${stats.steps} steps`);
	// One round of letting go: a second solve where a cell pulled, never a third.
	const one = harness();
	one.receive({ type: 'tune', values: { releaseRounds: 1 } });
	one.receive({ type: 'scene', liquids: ['oil', 'water', 'syrup'], arrangement: 'inverted', fill: 0.7 });
	one.receive({ type: 'motion', motion: { tilt: [0, 1], shakeG: 2, shakeHz: 2, tumbling: false } });
	one.pass(1000);
	const single = one.simulation.stats;
	check('at most two solves per step with one round', one.simulation.options.releaseRounds === 1 && single.solves > single.steps && single.solves <= 2 * single.steps, `${single.solves} solves in ${single.steps} steps`);
}
// 10. The measurement at full speed runs the ledger's scenes and reports their cost.
{
	const stepCostMs = 2;
	const h = harness({ stepCostMs });
	h.receive({ type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.25 });
	h.pass(100);
	const before = h.sent.length;
	h.receive({ type: 'bench' });
	h.pass(120000);
	const during = h.sent.slice(before);
	const done = during.find((message) => message.type === 'bench' && message.done);
	const parts = during.filter((message) => message.type === 'bench' && !message.done).map((message) => message.id);
	const scenes = during.filter((message) => message.type === 'scene');
	check('measurement announces its parts', parts.join(' ') === 'warm rest shake rotating hard round pump wheel bag bubbles boil gas steam weed blocks sand strand' && scenes.map((message) => message.particles).join(' ') === '4480 4480 4480 4480 4480 3499 4480 4480 1012 4480 4480 4480 4480 4480 4480 4480 4480', `${parts.join(' ')} | ${scenes.map((message) => message.particles).join(' ')}`);
	check('the round scene is announced as round, the others as the box', scenes.map((message) => message.box.shape).join(' ') === 'box box box box box circle box box box box box box box box box box box');
	check('measurement reports sixteen scenes', Boolean(done) && done.results.map((result) => result.id).join(' ') === 'rest shake rotating hard round pump wheel bag bubbles boil gas steam weed blocks sand strand');
	if (done) {
		const [rest, shake, rotating, hard, round, pump, wheel, bag, bubbles, boil, gas, steam, weed, blocks, sand, strand] = done.results;
		check('each scene covers its length', rest.updates === 360 && shake.updates === 480 && rotating.updates === 480 && hard.updates === 480 && round.updates === 360 && pump.updates === 360 && wheel.updates === 360 && bag.updates === 360 && bubbles.updates === 360 && boil.updates === 480 && gas.updates === 360 && steam.updates === 480 && weed.updates === 480 && blocks.updates === 480 && sand.updates === 480 && strand.updates === 480);
		{
			// Record 51: the last two scenes have an atmosphere, in a sealed box. Only the frames of the last tell of vapour, as mist by cell.
			const gasAt = during.findIndex((message) => message.type === 'bench' && message.id === 'gas'), steamAt = during.findIndex((message) => message.type === 'bench' && message.id === 'steam');
			const weedAt = during.findIndex((message) => message.type === 'bench' && message.id === 'weed');
			const mists = during.slice(steamAt, weedAt).filter((message) => message.type === 'frame' && message.mist);
			check('the scenes with an atmosphere run with one: the last one\'s frames carry its vapour as mist', gasAt > 0 && steamAt > gasAt && mists.length >= 3 && mists.every((message) => message.mist instanceof Uint8Array && message.mist.length === 1600) && !during.slice(0, steamAt).some((message) => message.type === 'frame' && message.mist) && gas.steps < 2 && steam.steps < 3,
				`${mists.length} frames with mist; ${gas.steps.toFixed(2)} and ${steam.steps.toFixed(2)} steps an update`);
		}
		{
			// Record 67: one scene shakes three strands of seaweed. Only its frames carry strands, and it takes about the steps of the shake without them.
			const reeds = during.filter((message) => message.type === 'frame' && message.weeds);
			const firstReed = during.findIndex((message) => message.type === 'frame' && message.weeds), weedAnnounced = during.findIndex((message) => message.type === 'bench' && message.id === 'weed');
			check('the scene of the seaweed shakes three strands', reeds.length >= 5 && firstReed > weedAnnounced && reeds.every((message) => message.weeds.length === 3 && message.weeds.every((strand) => strand.x.length === strand.y.length && strand.x.length > 8)) && Math.abs(weed.steps - shake.steps) < 0.2,
				`${reeds.length} frames with strands of ${reeds[0]?.weeds[0].x.length} nodes; ${weed.steps.toFixed(2)} steps an update beside ${shake.steps.toFixed(2)}`);
		}
		{
			// Record 71: the scene of the strand hangs ten links by two pins in the liquids and shakes them. Its frames carry the links as blocks that are marked.
			const from = during.findIndex((message) => message.type === 'bench' && message.id === 'strand');
			const linked = during.filter((message, k) => message.type === 'frame' && message.blocks && k > from);
			const inBox = (block) => block.corners instanceof Float32Array && block.corners.length === 8 && block.corners.every((value) => value > -1e-6 && value < 0.2 + 1e-6);
			check('the scene of the strand shakes ten links', from > 0 && linked.length >= 5 && linked.every((message) => message.blocks.length === 10 && message.blocks.every((block) => block.link === true && block.density === 1100 && inBox(block))) && strand.steps < shake.steps + 1.5,
				`${linked.length} frames with links; ${strand.steps.toFixed(2)} steps an update beside ${shake.steps.toFixed(2)}`);
		}
		{
			// Record 69: the scene of the blocks drops six of them into the liquids and shakes them. Its frames carry blocks: each its corners, x and y in turn, in the box.
			// (And the frames of the strand's scene, two scenes on: record 71.)
			const strandAnnounced = during.findIndex((message) => message.type === 'bench' && message.id === 'strand');
			const solid = during.filter((message, k) => message.type === 'frame' && message.blocks && k < strandAnnounced);
			const firstSolid = during.findIndex((message) => message.type === 'frame' && message.blocks), announced = during.findIndex((message) => message.type === 'bench' && message.id === 'blocks');
			const inBox = (block) => block.corners instanceof Float32Array && block.corners.length >= 6 && block.corners.length % 2 === 0 && block.corners.every((value) => value > -1e-6 && value < 0.2 + 1e-6);
			check('the scene of the blocks shakes six of them', solid.length >= 5 && firstSolid > announced && solid.every((message) => message.blocks.length === 6 && message.blocks.every(inBox)) && solid.at(-1).blocks.map((block) => block.density).join(' ') === '500 700 1200 2000 900 1600' && blocks.steps < shake.steps + 1.5 && strandAnnounced > firstSolid,
				`${solid.length} frames with blocks; ${blocks.steps.toFixed(2)} steps an update beside ${shake.steps.toFixed(2)}`);
		}
		// Record 29: the last scene is a bag of 45 mm on the floor, shaken as the box of `shake` is. Only its
		// frames tell of a bag; it keeps its area, and takes little more than a step an update (the box of
		// liquid takes two under the same shake: the bag's liquid has nowhere to fall from).
		const membranes = during.filter((message) => message.type === 'frame' && message.bag);
		const firstBag = during.findIndex((message) => message.type === 'frame' && message.bag), bagAnnounced = during.findIndex((message) => message.type === 'bench' && message.id === 'bag');
		const areas = membranes.map((message) => message.bag.area / message.bag.liquid - 1);
		check('the scene with the bag shakes it whole', membranes.length >= 5 && firstBag > bagAnnounced && membranes.every((message) => message.bag.x.length === message.bag.y.length && message.bag.x.length > 60 && message.wheel === undefined && message.flow === undefined && message.positions.length === 2 * 1012) && Math.max(...areas.map(Math.abs)) < 0.02 && bag.steps < 1.3,
			`${membranes.length} frames with the bag of ${membranes[0]?.bag.x.length} nodes, area ${(100 * Math.min(...areas)).toFixed(2)} to ${(100 * Math.max(...areas)).toFixed(2)}%, ${bag.steps.toFixed(2)} steps an update`);
		// Record 25: the last scene has a wheel under the pump's outlet. Only its frames tell of a wheel, and
		// by the end of its three seconds the falling liquid has turned it clockwise, in about one step an update.
		const turned = during.filter((message) => message.type === 'frame' && message.wheel);
		const first = during.findIndex((message) => message.type === 'frame' && message.wheel), announced = during.findIndex((message) => message.type === 'bench' && message.id === 'wheel');
		check('the scene with the wheel turns it by what the pump lets fall', turned.length >= 5 && first > announced && turned.at(-1).wheel.turned < -2 * Math.PI && turned.at(-1).wheel.drive === 'free' && wheel.steps < 1.3, `${turned.length} frames with the wheel, turned ${(turned.at(-1)?.wheel.turned / (2 * Math.PI)).toFixed(2)} turns, ${wheel.steps.toFixed(2)} steps an update`);
		// Record 26: it is the wheel the page puts, with thin paddles.
		check('the measured wheel has the page\'s thin paddles', turned.length > 0 && turned.every((message) => message.wheel.thickness === 0.003));
		// The pump lifts liquid to an outlet in the air, from where it falls a few centimetres: at that speed
		// one step an update is enough (record 23; it took three while the outlet shot the liquid out at 3 m/s).
		// The frames tell what passes the two ports. The round wall shakes like the box.
		// (Up to the scene with the bubbles, whose pump is another: records 37 to 39.)
		const flows = during.slice(0, during.findIndex((message) => message.type === 'bench' && message.id === 'bubbles')).filter((message) => message.type === 'frame' && message.flow).map((message) => message.flow.rates.map((kinds) => kinds.reduce((sum, rate) => sum + rate, 0)));
		const flowing = flows[flows.length - 1] ?? [0, 0];
		check('the new scenes do their work', pump.steps < 1.2 && flowing.length === 2 && flowing.every((rate) => near(rate, 0.003, 0.0003)) && round.steps > 1.5 && round.steps < 4, `round ${round.steps.toFixed(2)} pump ${pump.steps.toFixed(2)}, ${flowing.map((rate) => (rate * 1e4).toFixed(1)).join(' / ')} cm2/s through the ports`);
		// Records 37 to 39: the two last scenes. Air appears in the scene with the bubbles and in no scene before it, and
		// only the frames of the last scene carry temperatures: the scenes before these run as they always have.
		const at = (id) => during.findIndex((message) => message.type === 'bench' && message.id === id);
		const gassy = during.map((message, index) => (message.type === 'frame' && message.liquids ? index : -1)).filter((index) => index >= 0), heated = during.map((message, index) => (message.type === 'frame' && message.warmth ? index : -1)).filter((index) => index >= 0);
		check('air appears in the scene with the bubbles and in none before it', gassy.length >= 1 && gassy[0] > at('bubbles') && during[gassy[0]].liquids.some(({ name }) => name === 'air') && bubbles.steps < 2.5, `${gassy.length} frames name a gas, the first ${gassy[0] - at('bubbles')} messages into the scene; ${bubbles.steps.toFixed(2)} steps an update`);
		check('only the scene that boils carries temperatures, and its water boils', heated.length >= 5 && heated[0] > at('boil') && gassy.some((index) => index > at('boil') && during[index].liquids.some(({ name }) => name === 'steam')) && boil.steps < 3, `${heated.length} frames with temperatures; ${boil.steps.toFixed(2)} steps an update`);
		check('cost is steps times the cost of a step', done.results.every((result) => near(result.secondsPerSecond, (result.steps * stepCostMs * 120) / 1000, 1e-9) && near(result.median % stepCostMs, 0, 1e-9)), done.results.map((result) => result.secondsPerSecond.toFixed(3)).join(' '));
		// The same scenes as `measure.mjs scenes`, so their step counts are the ledger's. The moving scenes
		// are chaotic: nudging the start by 1e-13 m moves the shake between 2.01 and 2.08 steps and the
		// turning between 1.53 and 1.57 (record 17), and that is all a change of rounding may do here.
		check('the scenes are the ledger\'s', near(rest.steps, 1, 1e-9) && near(shake.steps, 2.045, 0.045) && near(rotating.steps, 1.545, 0.035), `steps ${rest.steps.toFixed(2)} ${shake.steps.toFixed(2)} ${rotating.steps.toFixed(2)} ${hard.steps.toFixed(2)}`);
		check('at full speed no part reports a pace', done.paced === false && done.results.every((result) => result.wait === 'none' && result.pace === null));
	}
	const after = h.sent.length;
	h.pass(200);
	check('after the measurement the engine waits for a scene', h.sent.slice(after).every((message) => message.type !== 'bench'));
	h.receive({ type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.25 });
	h.pass(300);
	check('and runs it', h.simulation.state.n === 1600 && h.simulation.time > 0.2);
}
// (Record 63: the bag in the liquid is measured apart from the others, on the thread the page gives such a bag.)
{
	const h = harness({ stepCostMs: 2 });
	h.receive({ type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.25 });
	h.pass(100);
	const before = h.sent.length;
	h.receive({ type: 'bench', sunk: 'only' });
	h.pass(30000);
	const during = h.sent.slice(before), done = during.find((message) => message.type === 'bench' && message.done);
	const parts = during.filter((message) => message.type === 'bench' && !message.done).map((message) => message.id);
	const bags = during.filter((message) => message.type === 'frame' && message.bag).at(-1)?.bag;
	check('asked for the bag in the liquid alone, the measurement warms up with it and reports it', parts.join(' ') === 'warm sunk' && Boolean(done) && done.results.map((result) => result.id).join(' ') === 'sunk' && done.results[0].updates === 360 && Boolean(bags?.around),
		done ? `${done.results[0].steps.toFixed(2)} steps a pretend update, ${bags?.around?.particles} particles around the bag` : 'not done');
}

// 11. A new scene cancels the measurement.
{
	const h = harness({ stepCostMs: 2 });
	h.receive({ type: 'bench' });
	// Five ticks: each runs a tenth of a second of work, so the measurement is in its second part.
	h.pass(20);
	h.receive({ type: 'scene', liquids: ['oil', 'water'], arrangement: 'layered', fill: 0.5 });
	h.pass(2000);
	check('a new scene cancels the measurement', !h.sent.some((message) => message.type === 'bench' && message.done) && h.simulation.kinds.length === 2 && h.simulation.time > 0.5);
}
// 12. Waiting without resting: the engine polls instead of sleeping while it runs, and sleeps again when paused.
{
	const h = harness();
	h.receive({ type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.25 });
	h.pass(200);
	check('by default the engine sleeps between updates', h.waits.polled === 0 && h.waits.slept > 40);
	h.receive({ type: 'pace', running: true, speed: 1, awake: true });
	const from = { ...h.waits }, before = h.simulation.time;
	h.pass(1000);
	check('awake: it polls, and keeps the clock', h.waits.polled - from.polled > 200 && h.waits.slept - from.slept <= 1 && near(h.simulation.time - before, 1, UPDATE + 1e-9), `${h.waits.polled - from.polled} polls, ${(h.simulation.time - before).toFixed(3)} s`);
	h.receive({ type: 'pace', running: false, speed: 1, awake: true });
	const paused = { ...h.waits };
	h.pass(200);
	check('awake but paused: it sleeps', h.waits.polled - paused.polled <= 1 && h.waits.slept - paused.slept > 40);
}
// 13. The measurement by the clock: every scene three ways (sleeping between updates, polling, the engine's own choice), with the pace it kept.
{
	const run = (stepCostMs) => {
		const h = harness({ stepCostMs });
		h.receive({ type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.25 });
		h.pass(100);
		const before = h.sent.length;
		const marks = [];
		h.receive({ type: 'bench', paced: true });
		// Note what the engine did to wait during each part.
		let seen = before;
		for (let passed = 0; passed < 120000; passed += 4) {
			h.pass(4);
			for (; seen < h.sent.length; seen += 1) if (h.sent[seen].type === 'bench') marks.push({ message: h.sent[seen], waits: { ...h.waits } });
			if (marks.at(-1)?.message.done) break;
		}
		return { h, marks, done: marks.at(-1)?.message.done ? marks.at(-1).message : null };
	};
	const { h, marks, done } = run(2);
	const parts = marks.filter(({ message }) => !message.done).map(({ message }) => `${message.id}/${message.wait}`);
	check('by the clock every scene runs sleeping, polling and choosing', parts.join(' ') === 'warm/none ' + ['rest', 'shake', 'rotating', 'hard', 'round', 'pump', 'wheel', 'bag', 'bubbles', 'boil', 'gas', 'steam', 'weed', 'blocks', 'sand', 'strand'].flatMap((id) => ['rest', 'poll', 'auto'].map((wait) => `${id}/${wait}`)).join(' '), parts.join(' '));
	check('and reports all three', Boolean(done) && done.paced === true && done.results.map((result) => `${result.id}/${result.wait}`).join(' ') === parts.slice(1).join(' '));
	if (done) {
		// At 2 ms a step the falling stream of the pump (up to five steps an update) is more than this device has time for.
		// (And so is the water over the sand, in the updates in which it is thrown furthest: how many those are goes with the last bits of
		// the shake's sine, which differ from one kind of processor to another. The scene kept 1.000 of the pace on one and 0.990 on another.)
		check('a device with time to spare keeps the pace either way', done.results.every((result) => result.pace > (result.id === 'pump' ? 0.9 : result.id === 'sand' ? 0.97 : 0.99) && result.pace <= 1 + 1e-9), done.results.map((result) => result.pace.toFixed(3)).join(' '));
		check('the cost is still steps times the cost of a step', done.results.every((result) => near(result.secondsPerSecond, (result.steps * 2 * 120) / 1000, 1e-9)));
		check('each scene covers its length', done.results.every((result) => result.updates === (['rest', 'round', 'pump', 'wheel', 'bag', 'bubbles', 'gas'].includes(result.id) ? 360 : 480)));
		// Between the announcements of two parts the engine waited the way the part asked.
		const waited = marks.slice(1).map(({ message, waits }, index) => ({ wait: marks[index].message.wait, slept: waits.slept - marks[index].waits.slept, polled: waits.polled - marks[index].waits.polled, id: message.id }));
		check('resting parts sleep and polling parts poll', waited.every(({ wait, slept, polled }) => wait === 'none' || wait === 'auto' || (wait === 'rest' ? polled <= 1 && slept > 200 : slept <= 1 && polled > 200)), waited.map(({ wait, slept, polled }) => `${wait} ${slept}/${polled}`).join(' '));
		// At 2 ms a step this device has all the time it needs at rest (2 ms an update) and under the shakes
		// (5 ms); the turned box asks for bursts of four and five steps (8 to 10 ms), more than it may sleep through.
		const share = Object.fromEntries(done.results.map((result) => [`${result.id}/${result.wait}`, result.polled]));
		check('the share of polling is reported: none sleeping, all polling, by need when choosing', share['rest/rest'] === 0 && share['hard/poll'] === 1 && share['rest/auto'] === 0 && share['rotating/auto'] > 0.5 && share['rotating/auto'] <= 1, done.results.filter((result) => result.wait === 'auto').map((result) => `${result.id} ${result.polled.toFixed(2)}`).join(' '));
	}
	h.pass(200);
	const slow = run(6);
	if (slow.done) {
		const pace = Object.fromEntries(slow.done.results.map((result) => [`${result.id}/${result.wait}`, result.pace]));
		check('a device too slow for the shakes falls behind there and not at rest', pace['rest/rest'] > 0.99 && pace['rest/poll'] > 0.99 && pace['hard/rest'] < 0.8 && pace['hard/poll'] < 0.8 && pace['shake/poll'] < 0.9, slow.done.results.map((result) => result.pace.toFixed(2)).join(' '));
	} else check('the slow device finishes the measurement', false);
}
// 14. The solver keeps one box: a newer simulation replaces the one before, which then refuses to go on.
{
	const first = createSimulation({ liquids: ['water'], fill: 0.25 });
	first.update();
	const second = createSimulation({ liquids: ['oil', 'water', 'syrup'], arrangement: 'columns', fill: 0.7 });
	let refused = false;
	try { first.update(); } catch { refused = true; }
	check('a replaced simulation refuses to advance', refused && second.update() >= 1 && second.state.n === 4480 && second.state.x.length === 4480 && second.time > 0);
	// Starting again gives the same particles, bit for bit, whatever ran before.
	const sum = (simulation) => { let total = 0; for (let p = 0; p < simulation.state.n; p += 1) total += simulation.state.x[p] * (p % 7 + 1) + simulation.state.y[p] * (p % 5 + 1); return total; };
	const runOnce = () => { const simulation = createSimulation({ arrangement: 'inverted' }); for (let update = 0; update < 60; update += 1) simulation.update(); return sum(simulation); };
	const one = runOnce();
	const between = createSimulation({ liquids: ['water'], scenario: 'shake', fill: 0.85 });
	for (let update = 0; update < 40; update += 1) between.update();
	const two = runOnce();
	check('a start leaves nothing of the simulation before', one === two, `${one} ${two}`);
}
// 15. Measuring does not leave the engine with a simulation that was replaced.
{
	const h = harness({ stepCostMs: 2 });
	h.receive({ type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.25 });
	h.pass(100);
	h.receive({ type: 'bench' });
	h.pass(120000);
	h.pass(300);
	check('nothing fails between a measurement and the next scene', !h.sent.some((message) => message.type === 'failed') && h.sent.some((message) => message.type === 'bench' && message.done));
	h.receive({ type: 'scene', liquids: ['oil', 'water'], arrangement: 'layered', fill: 0.5 });
	h.pass(500);
	check('and the next scene runs', !h.sent.some((message) => message.type === 'failed') && h.simulation.kinds.length === 2 && h.simulation.time > 0.4, `time ${h.simulation.time.toFixed(2)}`);
}
// 16. The automatic way of waiting: sleep while the work is light, poll while it is heavy, on devices
// that take several times as long for the same step after they slept.
{
	const latest = (h) => h.sent.filter((message) => message.type === 'report').at(-1);
	/** Simulated seconds per second of the pretend clock while `ms` of ticks pass. */
	const paceOver = (h, ms) => { const time = h.simulation.time, clock = h.clock; h.pass(ms); return (h.simulation.time - time) / ((h.clock - clock) / 1000); };
	const shaking = { tilt: [0, 1], shakeG: 2, shakeHz: 2, tumbling: false };
	// Light work: 0.4 ms a step, 1.2 ms after a sleep. Nothing to gain from polling.
	const light = harness({ stepCostMs: 0.4, sleepFactor: 3 });
	light.receive({ type: 'pace', running: true, speed: 1, awake: 'auto' });
	light.receive({ type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.5 });
	const lightPace = paceOver(light, 3000);
	check('automatic: light work is slept through', light.waits.polled === 0 && latest(light).waiting.automatic === true && latest(light).waiting.polling === false && near(lightPace, 1, 0.01), `pace ${lightPace.toFixed(3)}`);

	// Heavy work: 0.9 ms a step polling, 2.7 ms after a sleep, and a shake that needs three steps an update.
	// Sleeping through it, the device cannot keep the clock.
	const asleep = harness({ stepCostMs: 0.9, sleepFactor: 3 });
	asleep.receive({ type: 'pace', running: true, speed: 1, awake: false });
	asleep.receive({ type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.5 });
	asleep.receive({ type: 'motion', motion: shaking });
	asleep.pass(500);
	const asleepPace = paceOver(asleep, 3000);
	check('sleeping through heavy work loses the clock', asleepPace < 0.9, `pace ${asleepPace.toFixed(2)}, ${latest(asleep).steps.mean.toFixed(2)} steps`);
	// Choosing for itself, the engine polls through it and keeps the clock.
	const heavy = harness({ stepCostMs: 0.9, sleepFactor: 3 });
	heavy.receive({ type: 'pace', running: true, speed: 1, awake: 'auto' });
	heavy.receive({ type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.5 });
	heavy.receive({ type: 'motion', motion: shaking });
	heavy.pass(500);
	const from = { ...heavy.waits };
	const heavyPace = paceOver(heavy, 3000);
	const polled = heavy.waits.polled - from.polled, slept = heavy.waits.slept - from.slept;
	check('automatic: heavy work is polled through, and the clock kept', polled > 20 * slept && latest(heavy).waiting.polling === true && near(heavyPace, 1, 0.01), `${polled} polls, ${slept} sleeps, pace ${heavyPace.toFixed(3)}, ${latest(heavy).steps.mean.toFixed(2)} steps`);
	// When the shake stops and the liquid settles, the engine goes back to sleep and stays there.
	heavy.receive({ type: 'motion', motion: { ...shaking, shakeG: 0 } });
	heavy.pass(8000);
	const calm = { ...heavy.waits };
	heavy.pass(3000);
	check('automatic: it sleeps again once the work is light, and stays asleep', heavy.waits.polled - calm.polled === 0 && heavy.waits.slept - calm.slept > 500 && latest(heavy).waiting.polling === false, `${heavy.waits.polled - calm.polled} polls in the last 3 s, ${latest(heavy).steps.mean.toFixed(2)} steps`);

	// Poked again and again soon after it fell asleep (one second into each sleep the cap cuts an update short),
	// the engine lets the calm last twice as long each time before it sleeps: two seconds, then four, eight, sixteen.
	/** As if the cap had cut the next update short (record 64: that, not reaching the cap, wakes the engine). */
	const cutOnce = (h) => { const { update, stats } = h.simulation; h.simulation.update = (gravityAt) => { const steps = update(gravityAt); stats.clipped += 1; h.simulation.update = update; return steps; }; };
	const poked = harness({ stepCostMs: 0.72, sleepFactor: 6 });
	poked.receive({ type: 'tune', values: { capAutomatic: true } });
	poked.receive({ type: 'pace', running: true, speed: 1, awake: 'auto' });
	poked.receive({ type: 'scene', liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.7 });
	poked.pass(1000);
	const awakeFor = [];
	for (let round = 0; round < 4; round += 1) {
		cutOnce(poked);
		const from = poked.clock;
		let polledOnce = false, asleepAt = null;
		for (let passed = 0; passed < 60000 && asleepAt === null; passed += 8) {
			const before = { ...poked.waits };
			poked.pass(8);
			if (poked.waits.polled > before.polled) polledOnce = true;
			else if (polledOnce && poked.waits.slept > before.slept) asleepAt = poked.clock;
		}
		awakeFor.push(asleepAt === null ? Infinity : (asleepAt - from) / 1000);
		poked.pass(1000);
	}
	// The cut itself is one update; the rest is the calm the engine waits for.
	check('automatic: sleep that does not last is tried less and less often', awakeFor[0] > 2 && awakeFor[0] < 3 && [4, 8, 16].every((calm, index) => near(awakeFor[index + 1] - awakeFor[0], calm - 2, 0.2)),
		`polled for ${awakeFor.map((seconds) => seconds.toFixed(2)).join(', ')} s after each cut`);

	// Reaching the cap is not enough to poll for (record 64): a jolt that needs just the two steps it allows is slept through.
	const jolted = harness({ stepCostMs: 0.72, sleepFactor: 6 });
	jolted.receive({ type: 'tune', values: { capAutomatic: true } });
	jolted.receive({ type: 'pace', running: true, speed: 1, awake: 'auto' });
	jolted.receive({ type: 'scene', liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.7 });
	jolted.pass(1000);
	const cutBefore = jolted.simulation.stats.clipped, { update } = jolted.simulation;
	let reached = 0, most = 0;
	jolted.simulation.update = (gravityAt) => { const steps = update(gravityAt); if (steps >= 2) reached += 1; most = Math.max(most, steps); return steps; };
	jolted.receive({ type: 'kick' });
	jolted.pass(1200);
	check('automatic: the cap reached but not cutting a step is slept through', jolted.waits.polled === 0 && reached > 3 && most === 2 && latest(jolted).cap === 2 && jolted.simulation.stats.clipped === cutBefore,
		`${jolted.waits.polled} polls, ${reached} updates of two steps (most ${most}), cap ${latest(jolted).cap}, ${jolted.simulation.stats.clipped - cutBefore} updates cut`);

	// A device that loses nothing by sleeping (1.4 ms a step either way, as a slow desktop): after a shake
	// it goes back to sleep, although a still update takes more of its time than a phone could sleep through.
	const even = harness({ stepCostMs: 1.4, sleepFactor: 1 });
	even.receive({ type: 'tune', values: { capAutomatic: true } });
	even.receive({ type: 'pace', running: true, speed: 1, awake: 'auto' });
	even.receive({ type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.5 });
	even.receive({ type: 'motion', motion: shaking });
	even.pass(2000);
	const evenShaken = latest(even).waiting.polling;
	even.receive({ type: 'motion', motion: { ...shaking, shakeG: 0 } });
	even.pass(12000);
	const evenEnd = { ...even.waits };
	even.pass(2000);
	check('automatic: a device that loses nothing by sleeping sleeps again after the shake', evenShaken === true && latest(even).waiting.polling === false && even.waits.polled === evenEnd.polled,
		`polling in the shake ${evenShaken}, afterwards ${latest(even).waiting.polling}, ${latest(even).update.mean.toFixed(2)} ms an update`);

	// Slow playback leaves more time for an update: work that is polled through at full speed is slept through at half.
	const slowed = (speed) => {
		const h = harness({ stepCostMs: 2.4, sleepFactor: 3 });
		h.receive({ type: 'pace', running: true, speed, awake: 'auto' });
		h.receive({ type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.25 });
		h.pass(2000);
		return h.waits.polled;
	};
	const atFull = slowed(1), atHalf = slowed(0.5);
	check('automatic: at half speed the same work is light', atFull > 100 && atHalf === 0, `${atFull} polls at full speed, ${atHalf} at half`);

	// A phone as measured (record 19): 0.72 ms a step, six times that after a sleep, which is half of
	// what an update may take, and the automatic cap. A liquid at rest is slept through all the same:
	// the time of a sleeping device says little about the work.
	const phone = harness({ stepCostMs: 0.72, sleepFactor: 6 });
	phone.receive({ type: 'tune', values: { capAutomatic: true } });
	phone.receive({ type: 'pace', running: true, speed: 1, awake: 'auto' });
	phone.receive({ type: 'scene', liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.7 });
	const stillPace = paceOver(phone, 5000);
	check('automatic: a still liquid is slept through where sleeping takes half of an update\'s time', phone.waits.polled === 0 && latest(phone).waiting.polling === false && near(stillPace, 1, 0.01) && latest(phone).cap === 2 && near(latest(phone).stepMs, 4.32, 1e-6),
		`${phone.waits.polled} polls, pace ${stillPace.toFixed(3)}, cap ${latest(phone).cap}, ${latest(phone).stepMs.toFixed(2)} ms a step`);
	// One tick of the pretend clock at a time, until the engine has polled once more than before.
	const untilPolled = (h, most) => { const from = h.waits.polled; let ticks = 0; while (h.waits.polled === from && ticks < most) { h.pass(1000 * UPDATE, 1000 * UPDATE); ticks += 1; } return ticks; };
	const oneTick = (h, ticks = 1) => h.pass(ticks * 1000 * UPDATE, 1000 * UPDATE);
	// Shaken, it polls as soon as an update takes the two steps the sleeping cap allows. The cap then
	// goes by what a step costs while polling (0.72 ms: no cap), not by the slow steps before.
	phone.receive({ type: 'motion', motion: shaking });
	const firstWait = untilPolled(phone, 120);
	oneTick(phone, 10);
	check('automatic: shaken, it polls within a quarter of a second, and the cap of the sleeping way is gone ten updates later', firstWait < 30 && phone.simulation.options.stepsAtMost === 0, `polled after ${firstWait} ticks, cap ${phone.simulation.options.stepsAtMost}`);
	phone.pass(1000);
	check('polling, the cost of a step is the polling one', latest(phone).waiting.polling === true && latest(phone).cap === 0 && near(latest(phone).stepMs, 0.72, 0.05), `${latest(phone).stepMs.toFixed(2)} ms a step, ${latest(phone).steps.mean.toFixed(2)} steps`);
	// Still again, it sleeps again, and the cap is at once the sleeping way's.
	phone.receive({ type: 'motion', motion: { ...shaking, shakeG: 0 } });
	phone.pass(20000);
	check('still again it sleeps, and the sleeping cap is back', latest(phone).waiting.polling === false && latest(phone).cap === 2 && near(latest(phone).stepMs, 4.32, 0.05), `polling ${latest(phone).waiting.polling}, cap ${latest(phone).cap}, ${latest(phone).stepMs.toFixed(2)} ms a step`);
	// The second time the polling cost is known: the first update after the switch already runs without the cap.
	phone.receive({ type: 'motion', motion: shaking });
	const secondWait = untilPolled(phone, 120);
	oneTick(phone);
	check('automatic: shaken a second time, the first polled update already runs without the sleeping cap', secondWait < 30 && phone.simulation.options.stepsAtMost === 0, `polled after ${secondWait} ticks, cap ${phone.simulation.options.stepsAtMost}`);

	// With the automatic step cap: polling comes before the cap thins the liquid out.
	const capped = (awake) => {
		const h = harness({ stepCostMs: 1.2, sleepFactor: 3 });
		h.receive({ type: 'tune', values: { capAutomatic: true } });
		h.receive({ type: 'pace', running: true, speed: 1, awake });
		h.receive({ type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.5 });
		h.receive({ type: 'motion', motion: { tilt: [0, 1], shakeG: 2, shakeHz: 2, tumbling: false } });
		h.pass(3000);
		return latest(h);
	};
	const sleeping = capped(false), choosing = capped('auto');
	check('sleeping, the automatic cap goes down to two steps', sleeping.cap === 2 && sleeping.steps.most <= 2, `cap ${sleeping.cap}, most ${sleeping.steps.most}`);
	check('automatic: the engine polls instead, and the cap lets go', choosing.waiting.polling === true && (choosing.cap === 0 || choosing.cap >= 4) && choosing.steps.most > 2, `cap ${choosing.cap}, most ${choosing.steps.most}, ${choosing.steps.mean.toFixed(2)} steps`);
}
// 17. The round wall: the scene says so, and nothing leaves the circle however it is shaken.
{
	const h = harness();
	h.receive({ type: 'scene', liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.7, shape: 'circle' });
	h.pass(50);
	const scene = h.sent.findLast((message) => message.type === 'scene');
	check('a round scene is announced as round', scene.box.shape === 'circle' && scene.particles === 3499 && h.simulation.options.shape === 'circle', `${scene.box.shape} ${scene.particles}`);
	h.receive({ type: 'motion', motion: { tilt: [0, 1], shakeG: 2, shakeHz: 0.8, tumbling: true } });
	let farthest = 0;
	for (let passed = 0; passed < 3000; passed += 100) {
		h.pass(100);
		const { n, x, y } = h.simulation.state;
		for (let p = 0; p < n; p += 1) farthest = Math.max(farthest, Math.hypot(x[p] - 0.1, y[p] - 0.1));
	}
	check('shaken and turned, every particle stays in the circle', farthest <= 0.1 && h.simulation.time > 2.9 && !h.sent.some((message) => message.type === 'failed'), `farthest ${(farthest * 1000).toFixed(3)} mm`);
	h.receive({ type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.25 });
	h.pass(50);
	check('a scene without a shape is the box', h.sent.findLast((message) => message.type === 'scene').box.shape === 'box' && h.simulation.state.n === 1600);
}
// 18. Pipes: the page's pipe reaches the solver, the frames say which liquid each particle is whenever
// the particles change, and what passes the ports is reported for the page to colour them.
{
	const h = harness();
	const pipe = (flow, moved = 0) => [{ flow, capacity: 0.0005, inlets: [{ x: 0.05 + moved, y: 0.03, radius: 0.01 }], outlets: [{ x: 0.15, y: 0.03, radius: 0.01 }] }];
	h.receive({ type: 'pipes', pipes: pipe(0) });
	h.receive({ type: 'scene', liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.7 });
	h.pass(500);
	const quiet = h.sent.filter((message) => message.type === 'frame');
	check('a stopped pump moves nothing', h.simulation.state.n === 4480 && quiet.every((message) => message.kind === undefined) && h.simulation.pipes.read().pipes[0].held === 0);
	check('the ports are reported even while the pump is stopped', quiet.at(-1).flow?.rates.length === 2 && quiet.at(-1).flow.held[0] === 0, JSON.stringify(quiet.at(-1).flow?.held));
	const before = h.sent.length;
	h.receive({ type: 'pipes', pipes: pipe(0.003) });
	h.pass(2500);
	const frames = h.sent.slice(before).filter((message) => message.type === 'frame');
	const read = h.simulation.pipes.read();
	check('a running pump keeps every particle, in the box or in the pipe', h.simulation.state.n + read.pipes[0].held === 4480 && h.simulation.state.n < 4480, `${h.simulation.state.n} + ${read.pipes[0].held}`);
	check('frames carry the liquids whenever the particles change, and as many as positions', frames.filter((message) => message.kind).length > 100 && frames.every((message) => !message.kind || message.kind.length * 2 === message.positions.length) && frames.at(-1).positions.length === 2 * h.simulation.state.n);
	const flow = frames.at(-1).flow;
	const sum = (rates) => rates.reduce((total, rate) => total + rate, 0);
	check('what passes the ports is the pump\'s rate, in and out', Math.abs(sum(flow.rates[0]) / 0.003 - 1) < 0.1 && Math.abs(sum(flow.rates[1]) / 0.003 - 1) < 0.1, `${(sum(flow.rates[0]) * 1e4).toFixed(1)} in, ${(sum(flow.rates[1]) * 1e4).toFixed(1)} out, of 30 cm2/s`);
	// (Record 90: since the panes rub syrup forty times as hard as water, it comes to so strong a pump only half as fast as the pump
	// takes, and the water above is drawn down to the inlet: about half of what goes in. Before, three quarters were syrup.)
	check('the inlet in the syrup takes in syrup, with water the pump draws down to it and no oil, and the pipe holds its volume', flow.rates[0][2] > 0.35 * sum(flow.rates[0]) && flow.rates[0][0] === 0 && read.ports[0].passed[2] > read.ports[0].passed[1]
		&& Math.abs(flow.held[0] / 0.0005 - 1) < 0.15 && flow.content[0].length === 16 && flow.content[0].every((kind) => kind >= 0 && kind <= 2),
		`${(100 * flow.rates[0][2] / sum(flow.rates[0])).toFixed(0)}% of what goes in is syrup after 2.5 s (${read.ports[0].passed[2]} particles of syrup and ${read.ports[0].passed[1]} of water so far); held ${(flow.held[0] * 1e4).toFixed(2)} cm2, content ${flow.content[0].join('')}`);
	// A port moved while the pump runs (the page sends the pipe again on every move).
	h.receive({ type: 'pipes', pipes: pipe(0.003, 0.02) });
	h.pass(300);
	check('a port can be moved while the pump runs', Math.abs(h.simulation.pipes.read().ports[0].x - 0.07) < 1e-12 && h.simulation.state.n + h.simulation.pipes.read().pipes[0].held === 4480);
	h.receive({ type: 'pipes', pipes: pipe(0, 0.02) });
	const stoppedAt = h.simulation.state.exchanges;
	h.pass(1500);
	const after = h.sent.findLast((message) => message.type === 'frame');
	check('stopped again, nothing passes and the pipe keeps what it holds', h.simulation.state.exchanges === stoppedAt && h.simulation.pipes.read().pipes[0].held > 60 && sum(after.flow.rates[0]) < 1e-4, `${h.simulation.pipes.read().pipes[0].held} held`);
	// Paused: moving a port still shows at once.
	h.receive({ type: 'pace', running: false, speed: 1, awake: 'auto' });
	h.pass(50);
	const paused = h.sent.length;
	h.receive({ type: 'pipes', pipes: pipe(0, 0.03) });
	check('while paused a moved port is shown at once', h.sent.slice(paused).some((message) => message.type === 'frame' && message.flow));
	// A new scene starts with the pipe, empty.
	h.receive({ type: 'pace', running: true, speed: 1, awake: 'auto' });
	h.receive({ type: 'pipes', pipes: pipe(0.003) });
	h.receive({ type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.5 });
	h.pass(1000);
	check('a new scene starts with the pipe set and empty, and fills it', h.simulation.state.n < 3200 && h.simulation.state.n + h.simulation.pipes.read().pipes[0].held === 3200, `${h.simulation.state.n} + ${h.simulation.pipes.read().pipes[0].held}`);
	// Record 24: the outlet switched to a shower while the pump runs. The page sends the pipe again, with how the outlet lets the liquid out.
	h.receive({ type: 'pipes', pipes: [{ ...pipe(0.003)[0], outlets: [{ x: 0.15, y: 0.15, radius: 0.01, spread: 0.47, open: 0.2 }] }] });
	h.pass(2000);
	const showered = h.simulation.pipes.read(), shower = h.sent.findLast((message) => message.type === 'frame').flow;
	check('an outlet switched to a shower reaches the solver, and the pump\'s rate still passes', showered.ports[1].spread === 0.47 && showered.ports[1].open === 0.2 && h.simulation.state.n + showered.pipes[0].held === 3200 && Math.abs(sum(shower.rates[1]) / 0.003 - 1) < 0.1, `${(sum(shower.rates[1]) * 1e4).toFixed(1)} out of 30 cm2/s`);
	h.receive({ type: 'pipes', pipes: [{ flow: 0.003, capacity: 0, inlets: Array.from({ length: 11 }, () => ({ x: 0.1, y: 0.1, radius: 0.01 })), outlets: [] }] });
	h.pass(50);
	check('a pipe the solver refuses is reported, not thrown', h.sent.some((message) => message.type === 'failed' && /ports/.test(message.message)));
}

// 20. The waterwheel (record 25): the page's wheel reaches the solver, the frames tell where it stands
// and how it turns, and it can be moved, driven by a motor and taken out while the simulation runs.
{
	const h = harness();
	const pump = [{ flow: 0.003, capacity: 0.0005, inlets: [{ x: 0.05, y: 0.03, radius: 0.01 }], outlets: [{ x: 0.15, y: 0.17, radius: 0.01 }] }];
	const wheel = (extra = {}) => ({ x: 0.13, y: 0.128, radius: 0.03, thickness: 0.008, paddles: 6, drive: 'free', speed: 0, friction: 0.5, ...extra });
	const last = () => h.sent.findLast((message) => message.type === 'frame');
	h.receive({ type: 'scene', liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.7 });
	h.pass(200);
	check('without a wheel the frames tell of none', h.sent.filter((message) => message.type === 'frame').every((message) => message.wheel === undefined));
	// Set before a scene, the scene starts with it; the pump's stream then turns it clockwise.
	h.receive({ type: 'wheel', wheel: wheel() });
	check('a wheel put while the simulation runs is shown at once', last().wheel?.x === 0.13 && last().wheel.cos === 1 && last().wheel.paddles === 6 && last().wheel.hub > 0.01);
	h.receive({ type: 'pipes', pipes: pump });
	h.receive({ type: 'scene', liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.7 });
	h.pass(3000);
	const turned = last().wheel, held = () => h.simulation.pipes.read().pipes[0].held;
	check('a new scene starts with the wheel, and what the pump lets fall turns it clockwise', turned.turned < -2 * Math.PI && turned.speed < 0 && turned.drive === 'free' && h.simulation.state.n + held() === 4480, `${(turned.turned / (2 * Math.PI)).toFixed(2)} turns in 3 s, now ${(turned.speed / (2 * Math.PI)).toFixed(2)} turns a second`);
	check('the frames tell where the wheel stands as the solver has it', turned.cos === h.simulation.wheel.read().cos && turned.sin === h.simulation.wheel.read().sin && Math.abs(Math.hypot(turned.cos, turned.sin) - 1) < 1e-12);
	// Moved while it turns (the page sends the wheel again on every move): it keeps how it stands and turns.
	const before = h.simulation.wheel.read();
	h.receive({ type: 'wheel', wheel: wheel({ x: 0.06, y: 0.15 }) });
	const moved = last().wheel;
	check('a wheel can be moved while it turns, and keeps its turn', moved.x === 0.06 && moved.y === 0.15 && moved.cos === before.cos && moved.speed === before.speed && h.simulation.state.n + held() === 4480);
	h.pass(500);
	check('nothing fails after the move', !h.sent.some((message) => message.type === 'failed') && h.simulation.state.n + held() === 4480);
	// A motor holds its speed; the page's turns a second arrive as radians a second.
	h.receive({ type: 'wheel', wheel: wheel({ x: 0.1, y: 0.1, drive: 'motor', speed: 2 * Math.PI }) });
	const from = h.simulation.wheel.read().turned, since = h.simulation.time;
	h.pass(1000);
	const motor = last().wheel;
	check('a motor turns the wheel at the speed the page asks for', motor.drive === 'motor' && motor.speed === 2 * Math.PI && near((motor.turned - from) / (2 * Math.PI), h.simulation.time - since, 1e-9), `${((motor.turned - from) / (2 * Math.PI)).toFixed(3)} turns in ${(h.simulation.time - since).toFixed(3)} s`);
	// Paused: a move still shows at once.
	h.receive({ type: 'pace', running: false, speed: 1, awake: 'auto' });
	h.pass(50);
	const paused = h.sent.length;
	h.receive({ type: 'wheel', wheel: wheel({ x: 0.14, y: 0.1, drive: 'motor', speed: 2 * Math.PI }) });
	check('while paused a moved wheel is shown at once', h.sent.slice(paused).some((message) => message.type === 'frame' && message.wheel?.x === 0.14));
	h.receive({ type: 'pace', running: true, speed: 1, awake: 'auto' });
	// Taken out: the frames tell of none again, and the simulation goes on.
	h.receive({ type: 'wheel', wheel: null });
	const out = h.simulation.time;
	h.pass(500);
	check('a wheel taken out is gone from the frames, and the simulation goes on', last().wheel === undefined && h.simulation.wheel.read() === null && h.simulation.time > out + 0.4 && !h.sent.some((message) => message.type === 'failed'));
	h.receive({ type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.5 });
	h.pass(100);
	check('and the next scene starts without one', h.simulation.wheel.read() === null && last().wheel === undefined);
	h.receive({ type: 'wheel', wheel: wheel({ paddles: 7 }) });
	h.pass(50);
	check('a wheel the solver refuses is reported, not thrown', h.sent.some((message) => message.type === 'failed' && /paddles/.test(message.message)));
}

// 21. Thin paddles (record 26): the page's wheel has paddles 3 mm thick unless the thick ones are chosen.
// The solver lays them as sheets; the frames tell the thickness and the hub it gave the wheel.
{
	const h = harness();
	const pump = [{ flow: 0.003, capacity: 0.0005, inlets: [{ x: 0.05, y: 0.03, radius: 0.01 }], outlets: [{ x: 0.15, y: 0.17, radius: 0.01 }] }];
	const wheel = (extra = {}) => ({ x: 0.13, y: 0.128, radius: 0.03, thickness: 0.003, paddles: 6, drive: 'free', speed: 0, friction: 0.5, ...extra });
	const last = () => h.sent.findLast((message) => message.type === 'frame');
	h.receive({ type: 'wheel', wheel: wheel() });
	h.receive({ type: 'pipes', pipes: pump });
	h.receive({ type: 'scene', liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.7 });
	h.pass(100);
	// Between six thin paddles the hub leaves a cell's width: (1.5 + 2.5) mm over the sine of 30 degrees.
	check('a wheel with thin paddles is shown as the solver has it', last().wheel?.thickness === 0.003 && near(last().wheel.hub, 0.008, 1e-12) && h.simulation.inner.wheel.thin === true);
	h.pass(3000);
	const turned = last().wheel, held = () => h.simulation.pipes.read().pipes[0].held, updates = Math.round(h.simulation.time * 120);
	check('what the pump lets fall turns the thin paddles clockwise, in a step an update', turned.turned < -2 * Math.PI && turned.speed < 0 && h.simulation.state.n + held() === 4480 && updates > 300 && h.simulation.stats.steps <= 1.1 * updates, `${(turned.turned / (2 * Math.PI)).toFixed(2)} turns in ${(updates / 120).toFixed(2)} s, ${(h.simulation.stats.steps / updates).toFixed(2)} steps an update`);
	// The thick paddles in their place while it turns: the wheel keeps how it stands and turns.
	const before = h.simulation.wheel.read();
	h.receive({ type: 'wheel', wheel: wheel({ thickness: 0.008 }) });
	const thick = last().wheel;
	check('the paddles can be changed for thick ones while the wheel turns', thick.thickness === 0.008 && thick.cos === before.cos && thick.speed === before.speed && thick.hub > 0.01 && h.simulation.inner.wheel.thin === false);
	h.pass(500);
	h.receive({ type: 'wheel', wheel: wheel({ drive: 'motor', speed: 0 }) });
	h.pass(1500);
	check('and back, held still by the motor: nothing fails and no particle is lost', !h.sent.some((message) => message.type === 'failed') && last().wheel.thickness === 0.003 && last().wheel.speed === 0 && h.simulation.state.n + held() === 4480);
	// Record 27: the page's load on the bearing is a braking torque, which the solver turns into a rate by the wheel's inertia.
	h.receive({ type: 'wheel', wheel: wheel({ load: 0.0072 }) });
	const loaded = last().wheel;
	check('the load on the bearing reaches the solver', loaded.load === 0.0072 && near(loaded.friction, 0.5 + 0.0072 / loaded.inertia, 1e-9) && loaded.drive === 'free');
	// The frames tell how much the pipe holds, in the box's units: with the particles in the box, the page shows the number in all.
	const frame = last(), inPipe = Math.round(frame.flow.held[0] / (0.0025 * 0.0025));
	check('the particles in the box and in the pipe make up the number the scene began with', inPipe === held() && inPipe > 60 && h.simulation.state.n + inPipe === 4480, `${h.simulation.state.n} in the box and ${inPipe} in the pipe`);
}

// 19. Helper threads: the engine tries how many help while the work is heavy, uses the fewest that do
// nearly as well as the best, and sends them to sleep whenever it sleeps itself.
{
	const scene = { type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.25 };
	// Three helpers; the third adds 2%, less than a core is worth.
	const h = harness({ helpers: 3, sharedMs: (count) => [50, 30, 25, 24.5][count] });
	h.receive(scene);
	h.pass(400);
	check('at rest, asleep between updates, no helper is woken', h.crew.uses.length === 0 && h.waits.polled === 0, JSON.stringify(h.crew.uses));
	h.receive({ type: 'pace', running: true, speed: 1, awake: true });
	h.pass(1200);
	const runs = h.crew.uses.map(([count, watch]) => `${count}${watch ? 'w' : 's'}`).join(' ');
	check('polling, it tries every count from all down to none and settles on the fewest within 3% of the best', runs === '3w 2w 1w 0s 2w', runs);
	h.pass(600);
	const report = h.sent.findLast((message) => message.type === 'report');
	check('the report tells the helpers, those at work and what the trial found', report.threads.helpers === 3 && report.threads.working === 2 && report.threads.allowed === true && report.threads.costs.map((cost) => cost.toFixed(0)).join(' ') === '50 30 25 25', JSON.stringify(report.threads));
	const before = h.crew.uses.length;
	h.receive({ type: 'pace', running: true, speed: 1, awake: false });
	h.pass(100);
	check('going back to sleeping between updates sends the helpers to sleep', h.crew.uses.length === before + 1 && h.crew.uses.at(-1).join() === '0,false', JSON.stringify(h.crew.uses.slice(before)));
	h.receive({ type: 'pace', running: true, speed: 1, awake: true });
	h.pass(100);
	check('polling again, the number found is used at once, without a new trial', h.crew.uses.at(-1).join() === '2,true' && h.crew.uses.length === before + 2);
	h.receive({ type: 'tune', values: { helpers: 0 } });
	h.pass(600);
	check('told not to use helpers, it sends them to sleep and says so', h.crew.uses.at(-1).join() === '0,false' && h.sent.findLast((message) => message.type === 'report').threads.allowed === false);
	h.receive({ type: 'tune', values: { helpers: 'auto' } });
	h.receive({ type: 'pace', running: false, speed: 1, awake: true });
	h.pass(100);
	check('paused, the helpers sleep', h.crew.uses.at(-1).join() === '0,false', JSON.stringify(h.crew.uses.slice(-3)));
	// After twenty seconds of polling the counts are tried again.
	h.receive({ type: 'pace', running: true, speed: 1, awake: true });
	const from = h.crew.uses.length;
	h.pass(21000);
	check('after twenty seconds of heavy work the counts are tried again', h.crew.uses.slice(from).map(([count]) => count).join(' ') === '2 3 2 1 0 2', h.crew.uses.slice(from).map(([count]) => count).join(' '));
	// A device on which helpers only get in the way: none is used, and none keeps watch.
	const slow = harness({ helpers: 2, sharedMs: (count) => [50, 60, 75][count] });
	slow.receive(scene);
	slow.receive({ type: 'pace', running: true, speed: 1, awake: true });
	slow.pass(1500);
	check('where helpers do not help, none is used and none keeps a core busy', slow.crew.uses.map(([count, watch]) => `${count}${watch ? 'w' : 's'}`).join(' ') === '2w 1w 0s', slow.crew.uses.join(' '));
	// By its own choice: at rest it sleeps and the helpers with it; under a hard shake it polls and they work.
	const auto = harness({ stepCostMs: 0.72, sleepFactor: 6, helpers: 3, sharedMs: (count) => [50, 30, 25, 24.5][count] });
	auto.receive({ type: 'pace', running: true, speed: 1, awake: 'auto' });
	auto.receive({ type: 'tune', values: { capAutomatic: true } });
	auto.receive({ type: 'scene', liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.7 });
	auto.pass(2000);
	check('automatic waiting, liquid at rest: the helpers are left asleep', auto.crew.uses.length === 0, JSON.stringify(auto.crew.uses));
	auto.receive({ type: 'motion', motion: { tilt: [0, 1], shakeG: 2, shakeHz: 0.8, tumbling: false } });
	auto.pass(3000);
	check('automatic waiting, hard shake: the helpers work', auto.crew.uses.length >= 5 && auto.crew.uses.at(-1).join() === '2,true', auto.crew.uses.map(([count]) => count).join(' '));
	// A measurement says how many helpers worked.
	const bench = harness({ stepCostMs: 0.5, helpers: 2, sharedMs: (count) => [50, 30, 20][count] });
	bench.receive({ type: 'bench' });
	bench.pass(60000);
	const done = bench.sent.find((message) => message.type === 'bench' && message.done);
	check('a measurement reports the helpers at work in each part', Boolean(done) && done.results.every((result) => result.helpers > 0.5 && result.helpers <= 2), done?.results.map((result) => result.helpers.toFixed(2)).join(' '));
}

// 22. The rubber bag (records 28 and 29): a scene with a bag holds the bag and nothing else, in the box
// whatever the scene's wall; the frames carry its membrane; the pipes and the wheel wait until it is
// taken out; and no cap is set on its steps.
{
	const h = harness();
	const pump = [{ flow: 0.003, capacity: 0.0005, inlets: [{ x: 0.05, y: 0.03, radius: 0.01 }], outlets: [{ x: 0.15, y: 0.17, radius: 0.01 }] }];
	const wheel = (extra = {}) => ({ x: 0.13, y: 0.128, radius: 0.03, thickness: 0.003, paddles: 6, drive: 'free', speed: 0, friction: 0.5, ...extra });
	const bag = { x: 0.1, y: 0.07, radius: 0.03, tension: 10, stiffness: 40 };
	const scene = { type: 'scene', liquids: ['oil', 'water', 'syrup'], arrangement: 'columns', fill: 0.7, shape: 'box' };
	const last = () => h.sent.findLast((message) => message.type === 'frame');
	const report = () => h.sent.findLast((message) => message.type === 'report');
	const failed = () => h.sent.some((message) => message.type === 'failed');
	h.receive({ type: 'pipes', pipes: pump });
	h.receive({ type: 'wheel', wheel: wheel() });
	h.receive(scene);
	h.pass(300);
	check('without a bag the frames tell of none', h.sent.filter((message) => message.type === 'frame').every((message) => message.bag === undefined) && h.simulation.bag.read() === null && h.simulation.wheel.read() !== null);
	// The page asks for the bag with the scene, here with a round wall chosen: the bag comes in the box.
	h.receive({ ...scene, shape: 'circle', bag });
	h.pass(1000);
	const announced = h.sent.findLast((message) => message.type === 'scene'), read = h.simulation.bag.read();
	check('a scene with a bag holds the bag alone, in the box', announced.particles === 446 && announced.box.shape === 'box' && h.simulation.state.n === 446 && h.simulation.options.shape === 'box' && h.simulation.wheel.read() === null && h.simulation.pipes.read().ports.length === 0 && new Set(announced.kind).size === 3,
		`${announced.particles} particles in the ${announced.box.shape}, ${new Set(announced.kind).size} liquids`);
	const shown = last().bag;
	check('the frames carry the membrane as the solver has it', Boolean(shown) && shown.x.length === read.nodes && shown.y.length === read.nodes && shown.x.every((x, node) => Math.abs(x - read.x[node]) < 1e-7 && Math.abs(shown.y[node] - read.y[node]) < 1e-7) && shown.tension === read.tension.mean && shown.pressure.length === 3 && shown.pressure[0] <= shown.pressure[1] && shown.pressure[1] <= shown.pressure[2] && shown.area === read.area && last().wheel === undefined && last().flow === undefined,
		`${shown?.x.length} nodes, pull ${shown?.tension.toFixed(2)} N/m, ${shown?.pressure.map((value) => value.toFixed(0)).join(' / ')} Pa`);
	check('after a second the bag lies on the floor, whole', Math.min(...shown.y) < 0.001 && Math.abs(shown.area / shown.liquid - 1) < 0.005 && shown.onWall > 3 && !failed(), `lowest ${(1000 * Math.min(...shown.y)).toFixed(2)} mm, area ${(100 * (shown.area / shown.liquid - 1)).toFixed(3)}%, ${shown.onWall} nodes on the wall`);
	// Pipes and a wheel set meanwhile are kept for the next scene without a bag; the simulation is not touched.
	h.receive({ type: 'pipes', pipes: pump });
	h.receive({ type: 'wheel', wheel: wheel({ x: 0.06 }) });
	h.pass(500);
	check('pipes and a wheel set meanwhile wait, and nothing fails', !failed() && h.simulation.wheel.read() === null && h.simulation.pipes.read().ports.length === 0 && h.simulation.state.n === 446 && last().wheel === undefined);
	// A cap of two steps an update, and a shake that asks for more: the bag takes the steps it needs.
	h.receive({ type: 'tune', values: { stepsAtMost: 2, capAutomatic: false } });
	h.receive({ type: 'motion', motion: { tilt: [0, 1], shakeG: 2, shakeHz: 0.8, tumbling: false } });
	let low = 0, high = 0;
	for (let passed = 0; passed < 4000; passed += 100) { h.pass(100); const { area, liquid } = last().bag; low = Math.min(low, area / liquid - 1); high = Math.max(high, area / liquid - 1); }
	check('shaken hard under a cap of two steps, the bag takes the steps it needs and keeps its area', h.simulation.options.stepsAtMost === 2 && report().steps.most > 2 && report().uncapped === true && report().cap === null && low > -0.02 && high < 0.02 && !failed() && h.simulation.state.n === 446,
		`most ${report().steps.most} steps, area ${(100 * low).toFixed(2)} to ${(100 * high).toFixed(2)}%`);
	h.receive({ type: 'tune', values: { stepsAtMost: 0, capAutomatic: true } });
	h.pass(600);
	check('with the automatic cap the report tells of none for a bag', report().cap === null && report().uncapped === true);
	h.receive({ type: 'motion', motion: { tilt: [0, 1], shakeG: 0, shakeHz: 2, tumbling: false } });
	// Taken out: the next scene has its own liquid again, with the pipes and the wheel as they were last set.
	h.receive(scene);
	h.pass(600);
	const back = h.sent.findLast((message) => message.type === 'scene');
	check('taken out, the next scene has its own liquid, the pipes and the wheel as last set', back.particles === 4480 && h.simulation.bag.read() === null && last().bag === undefined && h.simulation.wheel.read()?.x === 0.06 && h.simulation.state.n + h.simulation.pipes.read().pipes[0].held === 4480 && report().uncapped === false && !failed(),
		`${h.simulation.state.n} in the box and ${h.simulation.pipes.read().pipes[0].held} in the pipe`);
	// A bag the solver refuses is reported, not thrown.
	h.receive({ ...scene, bag: { ...bag, radius: Number.NaN } });
	h.pass(100);
	check('a bag the solver refuses is reported, not thrown', h.sent.some((message) => message.type === 'failed' && /bag/.test(message.message)), h.sent.findLast((message) => message.type === 'failed')?.message);
	h.receive(scene);
	h.pass(300);
	check('and the next scene runs', h.simulation.state.n + h.simulation.pipes.read().pipes[0].held === 4480 && h.simulation.time > 0.2 && h.sent.filter((message) => message.type === 'failed').length === 1);
}

// 23. The bag's tank (record 30): a scene with a bag and a tank holds the bag's liquid in the box and the
// tank's outside it; the pump moves liquid between them at the rate the page says, the bag's area follows
// its liquid, the frames tell where the hose ends and what passes, and nothing is lost on the way.
{
	const h = harness();
	const bag = { x: 0.1, y: 0.07, radius: 0.03, tension: 10, stiffness: 40, tank: 2, way: 'stop', flow: 0.001 };
	const scene = { type: 'scene', liquids: ['oil', 'water', 'syrup'], arrangement: 'columns', fill: 0.7, shape: 'box' };
	const last = () => h.sent.findLast((message) => message.type === 'frame');
	const failed = () => h.sent.some((message) => message.type === 'failed');
	const tankHolds = () => h.simulation.pipes.read().pipes[0].held;
	const off = () => { const { area, liquid } = last().bag; return area / liquid - 1; };
	h.receive({ ...scene, bag });
	h.pass(1500);
	const read = h.simulation.pipes.read();
	check('a bag with a tank: twice the bag\'s liquid waits outside the box, the liquids in turn', h.simulation.state.n === 446 && read.pipes.length === 1 && read.pipes[0].held === 892 && read.pipes[0].flow === 0 && read.ports.length === 1 && read.ports[0].bag === true && h.simulation.pipes.content(0, 892).slice(0, 6).join('') === '012012' && h.simulation.kinds.map(({ name }) => name).join(' ') === 'oil water syrup',
		`${h.simulation.state.n} in the bag, ${read.pipes[0].held} in the tank`);
	const told = last().bag.tank, middle = h.simulation.bag.read().middle;
	check('the frames tell where the hose ends and what the tank holds', Boolean(told) && told.x === middle.x && told.y === middle.y && told.way === 'stop' && told.up === 1 && told.down === 1 && Math.abs(last().flow.held[0] - 892 * 6.25e-6) < 1e-12 && last().flow.content[0].length === 16,
		`at ${(1000 * told?.x).toFixed(1)}, ${(1000 * told?.y).toFixed(1)} mm`);
	// In: the bag takes ten square centimetres a second, and its area follows its liquid.
	h.receive({ type: 'tank', way: 'in', flow: 0.001 });
	let low = 0, high = 0;
	const follow = (milliseconds) => { for (let passed = 0; passed < milliseconds; passed += 100) { h.pass(100); low = Math.min(low, off()); high = Math.max(high, off()); } };
	follow(3000);
	const grown = h.simulation.state.n, pull = last().bag.tension;
	check('pumped in, the bag takes what the tank gives, at the rate said', Math.abs(grown - 446 - 480) <= 4 && grown + tankHolds() === 1338 && last().positions.length === 2 * grown && last().bag.tank.way === 'in' && Math.abs(last().flow.rates[0].reduce((sum, rate) => sum + rate, 0) - 0.001) < 5e-5 && !failed(),
		`${grown - 446} particles in 3 s (480 is 10 cm^2/s), ${tankHolds()} left in the tank`);
	check('the bag swells with its liquid, and its membrane pulls harder', low > -0.01 && high < 0.01 && pull > 25 && last().bag.liquid === grown * 6.25e-6, `area ${(100 * low).toFixed(2)} to ${(100 * high).toFixed(2)}% off the liquid's, pull ${pull.toFixed(1)} N/m`);
	// The page learns the liquids of the particles anew whenever some have come or gone.
	const kinds = h.sent.findLast((message) => message.type === 'frame' && message.kind);
	check('the particles\' liquids are told anew as they come', Boolean(kinds) && kinds.kind.length === kinds.positions.length / 2 && kinds.kind.length > 446);
	// Until the tank is empty: three times the liquid the bag was put in with.
	follow(4000);
	check('the tank runs empty and the pump stops by itself', h.simulation.state.n === 1338 && tankHolds() === 0 && last().flow.held[0] === 0 && h.simulation.pipes.read().ports[0].asked === 0 && low > -0.01 && high < 0.01 && !failed(), `${h.simulation.state.n} in the bag, area ${(100 * low).toFixed(2)} to ${(100 * high).toFixed(2)}%`);
	// Out: down to the area the membrane encloses at rest, and no further.
	h.receive({ type: 'tank', way: 'out', flow: 0.002 });
	follow(9000);
	const least = h.simulation.state.n;
	h.pass(1000);
	check('pumped out, the bag gives liquid until its membrane would go slack, and no more', least < 0.7 * 446 && least > 0.55 * 446 && h.simulation.state.n === least && least + tankHolds() === 1338 && last().bag.tank.down < 0.02 && last().bag.tension > 2 && low > -0.01 && high < 0.01 && !failed(),
		`${least} particles left (${(least / 446).toFixed(2)} of what it was put in with), pull ${last().bag.tension.toFixed(1)} N/m`);
	// Stopped, nothing moves between them; and a change of the rate alone keeps the way.
	h.receive({ type: 'tank', way: 'stop', flow: 0.0005 });
	h.pass(500);
	check('stopped, nothing passes', h.simulation.state.n === least && h.simulation.pipes.read().pipes[0].flow === 0 && last().bag.tank.way === 'stop' && last().bag.tank.flow === 0.0005);
	// A scene started while the pump runs takes the page's setting with it; without a tank the bag is closed.
	h.receive({ ...scene, bag: { ...bag, way: 'in', flow: 0.002 } });
	h.pass(1000);
	check('a new scene starts with the pump as the page has it', h.simulation.pipes.read().pipes[0].flow === 0.002 && h.simulation.state.n > 446 + 200 && h.simulation.state.n + tankHolds() === 1338 && !failed(), `${h.simulation.state.n} in the bag after a second`);
	h.receive({ ...scene, bag: { ...bag, tank: 0 } });
	h.pass(500);
	h.receive({ type: 'tank', way: 'in', flow: 0.001 });
	h.pass(500);
	check('a bag without a tank stays closed, whatever the pump is told', h.simulation.pipes.read().ports.length === 0 && h.simulation.state.n === 446 && last().bag.tank === undefined && last().flow === undefined && !failed());
	// Back to a scene without a bag: the page's own pipes, and no tank.
	h.receive({ type: 'pipes', pipes: [{ flow: 0.003, capacity: 0.0005, inlets: [{ x: 0.05, y: 0.03, radius: 0.01 }], outlets: [{ x: 0.15, y: 0.17, radius: 0.01 }] }] });
	h.receive(scene);
	h.pass(500);
	check('without the bag the page\'s own pipes are back', h.simulation.pipes.read().ports.length === 2 && h.simulation.pipes.read().ports.every((port) => !port.bag) && last().bag === undefined && h.simulation.state.n + tankHolds() === 4480 && !failed());
}

// 24. The bag's friction (record 31): a bag rubs on the floor and the walls as its scene says, and not at
// all when the scene says nothing of it (as the measurement's bag).
{
	const h = harness();
	// (Record 90: without the panes' rubbing. Since they rub oil and syrup too, a bag of the three comes to rest by its liquids alone.)
	h.receive({ type: 'tune', values: { paneFriction: 0 } });
	const bag = { x: 0.1, y: 0.07, radius: 0.03, tension: 10, stiffness: 40 };
	const scene = { type: 'scene', liquids: ['oil', 'water', 'syrup'], arrangement: 'columns', fill: 0.7, shape: 'box' };
	const last = () => h.sent.findLast((message) => message.type === 'frame');
	const failed = () => h.sent.some((message) => message.type === 'failed');
	/** Where the membrane's middle is, mm from the left wall. */
	const middle = () => { const { x } = last().bag; return (1000 * x.reduce((sum, value) => sum + value, 0)) / x.length; };
	/** How far a bag dropped from 40 mm moves between its second and its sixth second. (Without friction it slides on with what speed its landing left it: 7.4 mm on one machine, 3.2 mm on another.) */
	const moves = (friction) => { h.receive({ ...scene, bag: friction === undefined ? bag : { ...bag, friction } }); h.pass(2000); const from = middle(); h.pass(4000); return middle() - from; };
	const rough = moves(0.5), told = h.simulation.bag.read().friction, slippery = moves(undefined), untold = h.simulation.bag.read().friction;
	check('a bag whose scene gives it friction stays where it lies; one whose scene says nothing of it slides', told === 0.5 && untold === 0 && Math.abs(rough) < 0.1 && Math.abs(slippery) > 0.5 && !failed(),
		`${rough.toFixed(2)} mm in 4 s with a coefficient of 0.5, ${slippery.toFixed(1)} mm without`);
}

// 25. The bag in the liquid (records 32 and 33): a scene whose bag is `immersed` keeps the scene's own liquid
// around the bag. The frames carry both liquids' particles, the bag's first, and tell how many the bag holds
// and what lies around it; the tank holds the bag's liquid and none of the liquid around; and a box that is
// full takes no more.
{
	const h = harness();
	const bag = { x: 0.1, y: 0.07, radius: 0.03, tension: 10, stiffness: 40, friction: 0.5, immersed: true, liquid: 'oil', tank: 2, way: 'stop', flow: 0.002 };
	const scene = { type: 'scene', liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.7, shape: 'circle' };
	const last = () => h.sent.findLast((message) => message.type === 'frame');
	const told = () => h.sent.findLast((message) => message.type === 'scene');
	const failed = () => h.sent.some((message) => message.type === 'failed');
	const tankHolds = () => h.simulation.pipes.read().pipes[0].held;
	/** How high the membrane's middle is, mm. */
	const height = () => { const { y } = last().bag; return (1000 * y.reduce((sum, value) => sum + value, 0)) / y.length; };
	const oil = 0;
	h.receive({ ...scene, bag });
	const put = height();
	h.pass(500);
	const first = told(), shown = last();
	check('a bag in the liquid: the scene\'s liquid stays around it, in a square box, and the page is told how many particles are whose', first.particles === 4444 && first.around === 3998 && first.box.shape === 'box' && first.kind.length === 4444 && first.kind.subarray(0, 446).every((kind) => kind === oil)
		&& shown.positions.length === 2 * 4444 && shown.bag.holds === 446 && shown.bag.around.particles === 3998 && h.simulation.state.around === 3998 && !failed(),
		`${first.particles} particles, ${first.particles - first.around} of them the bag's, ${first.around} around it`);
	check('the frames tell the pressure within less the pressure without: the pull over the radius', Math.abs(shown.bag.around.jump / (shown.bag.tension / Math.sqrt(shown.bag.area / Math.PI)) - 1) < 0.05, `${shown.bag.around.jump.toFixed(0)} Pa, pull ${shown.bag.tension.toFixed(1)} N/m`);
	check('its tank holds twice the bag\'s liquid, of the bag\'s liquid alone', tankHolds() === 892 && h.simulation.pipes.content(0, 892).every((kind) => kind === oil) && Math.abs(shown.flow.held[0] - 892 * 6.25e-6) < 1e-12, `${tankHolds()} particles of oil`);
	// A bag of oil put in the water of three layers rises to the oil.
	h.pass(6000);
	check('a bag of oil rises among the layers', put < 75 && height() > 95 && !failed(), `its middle from ${put.toFixed(0)} to ${height().toFixed(0)} mm in 6.5 s`);
	// Filled: what comes is the bag's, and the page learns the particles' liquids anew, the bag's still first.
	h.receive({ type: 'tank', way: 'in', flow: 0.002 });
	h.pass(3500);
	const kinds = h.sent.findLast((message) => message.type === 'frame' && message.kind), full = last();
	check('filled from the tank, the bag grows and the liquid around it is kept', full.bag.holds === 1338 && tankHolds() === 0 && full.bag.around.particles === 3998 && full.positions.length === 2 * (1338 + 3998) && full.bag.tension > 25
		&& Boolean(kinds) && kinds.kind.length === 1338 + 3998 && kinds.kind.subarray(0, 1338).every((kind) => kind === oil) && Math.abs(full.bag.area / full.bag.liquid - 1) < 0.01 && !failed(),
		`${full.bag.holds} particles in the bag, pull ${full.bag.tension.toFixed(1)} N/m`);
	// A box that is nearly full: the pump stops when the two liquids take nine tenths of it. The bag holds the scene's own liquids here.
	h.receive({ ...scene, fill: 0.85, bag: { ...bag, y: 0.085, radius: 0.045, liquid: undefined, way: 'in' } });
	h.pass(8000);
	const before = last().bag.holds;
	h.pass(1000);
	const tight = last(), all = tight.positions.length / 2, inBag = told().particles - told().around;
	check('in a box that is nearly full the pump stops: the box takes no more', Math.abs(all * 6.25e-6 - 0.9 * 0.04) < 0.01 * 0.04 && tight.bag.tank.spare < 0.02 && tight.bag.tank.up < 0.02 && tight.bag.holds > inBag && tight.bag.holds === before && tankHolds() > 0 && !failed(),
		`${all} particles (${(100 * all * 6.25e-6 / 0.04).toFixed(1)}% of the box), ${tight.bag.holds} in the bag of ${inBag} at first, ${tankHolds()} left in the tank`);
	check('unless the scene names one, the bag holds the scene\'s own liquids', new Set(told().kind.subarray(0, inBag)).size === 3 && new Set(h.simulation.pipes.content(0, 30)).size === 3);
	// Back in the air: nothing around, and the box is the bag's alone.
	h.receive({ ...scene, bag: { ...bag, immersed: false, liquid: undefined, tank: 0 } });
	h.pass(500);
	check('a bag in the air after one in the liquid has nothing around it', told().around === 0 && told().particles === 446 && last().bag.around === undefined && last().bag.holds === 446 && h.simulation.state.around === 0 && !failed());
}

// 26. Pipes beside a bag in the liquid (record 34). The page's own pipes work there. A port the page has put in
// the bag (`bag` on a port of its pipes) sits at the bag's middle, the pump is held to what a bag takes, and the
// frames tell where the middle is, what the bag gives and takes, and which ports rest. The tank's pipe and port
// come before the page's.
{
	const h = harness();
	const bag = { x: 0.1, y: 0.07, radius: 0.03, tension: 10, stiffness: 40, friction: 0.5, immersed: true, liquid: 'oil', tank: 2, way: 'stop', flow: 0.001 };
	const scene = { type: 'scene', liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.7, shape: 'box' };
	const last = () => h.sent.findLast((message) => message.type === 'frame');
	const failed = () => h.sent.some((message) => message.type === 'failed');
	const read = () => h.simulation.pipes.read();
	const pipes = (flow, inletInBag, outletInBag) => ({ type: 'pipes', pipes: [{ flow, capacity: 0, inlets: [{ x: 0.03, y: 0.02, radius: 0.01, ...(inletInBag ? { bag: true } : {}) }], outlets: [{ x: 0.17, y: 0.17, radius: 0.01, spread: 0, open: 1, ...(outletInBag ? { bag: true } : {}) }] }] });
	// The pump is told before the scene, as the page tells it: 30 cm2/s, its outlet in the bag.
	h.receive(pipes(0.003, false, true));
	h.receive({ ...scene, bag });
	h.pass(250);
	const told = read(), early = last();
	check('beside a bag in the liquid the page\'s pipe comes after the tank\'s, and its port in the bag sits at the bag\'s middle', told.pipes.length === 2 && told.ports.length === 3 && told.ports[0].bag && !told.ports[1].bag && told.ports[1].inlet && told.ports[2].bag && !told.ports[2].inlet
		&& early.flow.pumpAt === 1 && Math.abs(told.ports[2].x - early.bag.port.x) < 1e-9 && Math.abs(told.ports[2].y - early.bag.port.y) < 1e-9 && !failed());
	check('a pump with a port in the bag runs no faster than 20 cm2/s, against the pressure the tank\'s pump fills against', told.pipes[1].flow === 0.002 && told.pipes[1].push === 3000);
	h.pass(3000);
	const full = last();
	check('it fills the bag with the liquid around it: the frames tell both counts, and every particle is kept', full.bag.holds > 446 + 800 && full.bag.holds + full.bag.around.particles + read().pipes[1].held === 4444 && read().pipes[0].held === 892
		&& Math.abs(full.bag.area / full.bag.liquid - 1) < 0.01 && full.bag.port.up > 0.5 && !failed(), `${full.bag.holds} particles in the bag, ${full.bag.around.particles} around it`);
	// The ports change places: the bag is emptied into the box, to the edge of slackness.
	h.receive(pipes(0.003, true, false));
	h.pass(6000);
	const slack = last();
	check('with the inlet in the bag instead, the bag is emptied into the box until its membrane is about to go slack', slack.bag.holds < 0.75 * 446 && slack.bag.holds > 0.6 * 446 && slack.bag.port.down < 0.02 && read().ports[1].bag && read().ports[1].inlet && !read().ports[2].bag
		&& slack.bag.holds + slack.bag.around.particles + read().pipes[1].held === 4444 && !failed(), `${slack.bag.holds} particles left in the bag`);
	// Taken out of the bag, the port is one of the liquid around, and the pump runs as the page set it.
	h.receive(pipes(0.001, false, false));
	h.pass(500);
	check('taken out of the bag, both ports lie in the liquid around and the pump runs as the page set it', read().ports.slice(1).every((port) => !port.bag) && read().pipes[1].flow === 0.001 && read().pipes[1].push === 0 && last().flow.resting.length === 3 && !failed());
	// A port put where the bag lies has nothing to work on.
	const middle = last().bag.port;
	h.receive({ type: 'pipes', pipes: [{ flow: 0.001, capacity: 0, inlets: [{ x: middle.x, y: middle.y, radius: 0.01 }], outlets: [{ x: 0.17, y: 0.17, radius: 0.01, spread: 0, open: 1 }] }] });
	h.pass(300);
	check('a port the bag lies over is told to rest', last().flow.resting[1] === true && last().flow.resting[2] === false && !failed());
	// (Record 63: and it is told that it holds the bag; the page's checkbox turns that off.)
	const holding = last().flow.holds.join();
	h.receive({ type: 'tune', values: { mouths: false } });
	h.pass(300);
	const let_go = last().flow.holds.join();
	h.receive({ type: 'tune', values: { mouths: true } });
	h.pass(300);
	check('a mouth that lies under the bag is told to hold it, and does not where the page says so', holding === '0,1,0' && let_go === '0,0,0' && last().flow.holds[1] === 1 && !failed(), `${holding} / ${let_go}`);
	// The tank's pump told anew: the page's pipe stays beside it.
	h.receive({ type: 'tank', way: 'in', flow: 0.001 });
	h.pass(300);
	check('the tank told anew leaves the page\'s pipe in its place', read().pipes.length === 2 && read().ports.length === 3 && read().pipes[0].flow === 0.001 && !failed());
	// With the bag in the air the pipes wait, whatever their ports say. Without a bag, a port that was in the bag is a port where the page last saw it.
	h.receive(pipes(0.003, false, true));
	h.receive({ ...scene, bag: { ...bag, immersed: false } });
	h.pass(300);
	const inAir = read();
	h.receive({ ...scene });
	h.pass(300);
	const plain = read();
	check('with the bag in the air the pipes wait, and without a bag a port that was in the bag is a port in the box', inAir.pipes.length === 1 && inAir.ports.length === 1 && plain.pipes.length === 1 && plain.ports.length === 2 && plain.ports.every((port) => !port.bag)
		&& plain.pipes[0].flow === 0.003 && Math.abs(plain.ports[1].x - 0.17) < 1e-12 && !failed());
}

// 27. Air, heat and boiling (records 37 to 39). The page's pump draws air while its inlet lies over the liquid, and
// the frames name the gas when it first appears and tell every particle's kind. A point of heat reaches the solver,
// and the frames carry every particle's temperature. Water boils at the point, unless the page has turned boiling
// off. A point the page has put in a bag in the liquid sits at the bag's middle, as a port does.
{
	const h = harness();
	const last = () => h.sent.findLast((message) => message.type === 'frame');
	const failed = () => h.sent.some((message) => message.type === 'failed');
	const count = (name) => { const told = h.sent.findLast((message) => message.type === 'frame' && message.kind), names = h.sent.findLast((message) => (message.type === 'frame' || message.type === 'scene') && message.liquids).liquids.map((liquid) => liquid.name); return told ? told.kind.reduce((sum, kind) => sum + (names[kind] === name ? 1 : 0), 0) : 0; };
	h.receive({ type: 'tune', values: {} });
	h.receive({ type: 'pipes', pipes: [{ flow: 0.001, capacity: 0, inlets: [{ x: 0.05, y: 0.18, radius: 0.008 }], outlets: [{ x: 0.1, y: 0.015, radius: 0.008, spread: 0, open: 1 }] }] });
	h.receive({ type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.7, shape: 'box' });
	h.pass(1500);
	const named = h.sent.find((message) => message.type === 'frame' && message.liquids), gas = h.simulation.gas.read();
	check('the page\'s pump draws air over the liquid, and the frames name the gas when it first appears', h.simulation.options.air === true && gas.drawn > 100 && Boolean(named) && named.liquids.map(({ name }) => name).join(' ') === 'water air' && named.kind.length === named.positions.length / 2 && !failed(), `${gas.drawn} of air drawn in 1.5 s; liquids ${named?.liquids.map(({ name }) => name).join(' ')}`);
	check('the frames tell which particles are air', count('air') === gas.particles.air && gas.particles.air > 5 && last().positions.length === 2 * h.simulation.state.n, `${count('air')} told, ${gas.particles.air} in the box`);
	check('the rates at the ports count the air, and the pipe\'s strip shows it', last().flow.rates[0].length === 2 && last().flow.rates[0][1] > 0.0005 && last().flow.rates[1][1] > 0.0005, `inlet ${(last().flow.rates[0][1] * 1e4).toFixed(1)}, outlet ${(last().flow.rates[1][1] * 1e4).toFixed(1)} cm2/s of air`);
	h.receive({ type: 'tune', values: { air: false } });
	h.pass(100);
	const before = h.simulation.gas.read().drawn;
	h.pass(500);
	check('with air turned off on the page the pump draws none', h.simulation.options.air === false && h.simulation.gas.read().drawn === before);
	// Heat: a point at the floor, strong.
	h.receive({ type: 'heat', heat: [{ x: 0.1, y: 0.01, radius: 0.015, power: 400 }] });
	h.pass(1500);
	const warm = last(), told = h.simulation.heat.read();
	check('a point of heat reaches the solver, and the frames carry every particle\'s temperature', told.on && told.points.length === 1 && told.points[0].power === 400 && warm.warmth instanceof Uint8Array && warm.warmth.length === warm.positions.length / 2 && Math.max(...warm.warmth) >= 190 && Math.min(...warm.warmth) >= 39 && !failed(), `warmest ${Math.max(...(warm.warmth ?? [0])) / 2} C, coolest ${Math.min(...(warm.warmth ?? [0])) / 2} C`);
	check('water boils at the point, and the frames name the steam and say that it takes four particles\' room', told.boiled > 5 && h.sent.some((message) => message.type === 'frame' && message.liquids?.some(({ name, size }) => name === 'steam' && size === 4) && message.liquids.every(({ name, size }) => name === 'steam' || size === 1)), `${told.boiled} boiled`);
	{
		// (Record 40: a particle at its boiling point holds latent heat on top. The frames give its temperature, which stops there.)
		const { n, warmth } = h.simulation.state; let most = -Infinity; for (let p = 0; p < n; p += 1) if (warmth[p] > most) most = warmth[p];
		check('the frames give temperatures, which stop at the boiling point whatever latent heat a particle holds', Math.max(...warm.warmth) === 200 && most > 85, `warmest in the frame ${Math.max(...warm.warmth) / 2} C; the most heat a particle holds is ${most.toFixed(0)} K over the box's 20 C`);
	}
	h.receive({ type: 'tune', values: { boiling: false } });
	h.pass(2500);
	const calm = h.simulation.heat.read().boiled;
	h.pass(500);
	check('with boiling turned off on the page no water boils', h.simulation.options.boiling === false && h.simulation.heat.read().boiled === calm && count('steam') === 0, `${count('steam')} of steam left`);
	h.receive({ type: 'heat', heat: [] });
	h.pass(100);
	check('the page takes the points away again', h.simulation.heat.read().points.length === 0 && Boolean(last().warmth));
	// A new scene keeps the points the page has set, and starts at the temperature the box begins at.
	h.receive({ type: 'tune', values: { boiling: true, air: true } });
	h.receive({ type: 'heat', heat: [{ x: 0.1, y: 0.07, radius: 0.012, power: -150 }] });
	h.receive({ type: 'scene', liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.7, shape: 'box' });
	h.pass(600);
	const cold = h.simulation.heat.read();
	check('a new scene has the page\'s points from its start', cold.on && cold.points.length === 1 && cold.points[0].power === -150 && cold.coolest < 5 && cold.warmest <= 20 + 1e-9 && !failed(), `coolest ${cold.coolest.toFixed(1)} C`);
}
{
	const h = harness();
	const failed = () => h.sent.some((message) => message.type === 'failed');
	h.receive({ type: 'tune', values: {} });
	h.receive({ type: 'heat', heat: [{ x: 0.02, y: 0.02, radius: 0.015, power: 150, bag: true }] });
	h.receive({ type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.7, shape: 'box', bag: { x: 0.1, y: 0.07, radius: 0.03, tension: 10, stiffness: 40, friction: 0.5, immersed: true, liquid: 'oil' } });
	h.pass(1000);
	const point = h.simulation.heat.read().points[0], membrane = h.simulation.bag.read(), { n, around, warmth } = h.simulation.state;
	// (The middle of the area within the membrane. No pipe is set here, so the solver does not look it up for a port.)
	const middle = { x: 0, y: 0 };
	{ let twice = 0, sx = 0, sy = 0; const { x, y } = membrane; for (let k = 0; k < x.length; k += 1) { const next = (k + 1) % x.length, cross = (x[k] - x[0]) * (y[next] - y[0]) - (x[next] - x[0]) * (y[k] - y[0]); twice += cross; sx += (x[k] + x[next] - 2 * x[0]) * cross; sy += (y[k] + y[next] - 2 * y[0]) * cross; } middle.x = x[0] + sx / (3 * twice); middle.y = y[0] + sy / (3 * twice); }
	let inBag = 0, outside = 0;
	for (let p = 0; p < n; p += 1) { if (p < n - around) inBag += warmth[p] / (n - around); else outside += warmth[p] / around; }
	check('a point of heat the page has put in the bag goes with the bag, at its middle, and warms only what the bag holds', point.bag && point.radius <= 0.008 && membrane.y.reduce((sum, value) => sum + value, 0) / membrane.y.length > 0.1 && Math.hypot(point.x - middle.x, point.y - middle.y) < 0.002 && inBag > 5 && outside === 0 && !failed(), `${(Math.hypot(point.x - middle.x, point.y - middle.y) * 1000).toFixed(2)} mm from the middle; the bag's liquid ${inBag.toFixed(1)} K warmer, the water around ${outside.toFixed(2)} K`);
}
{
	// Record 51 (version 24): gas with a pressure on the page. The box's gas in the reports, the lid, vapour as mist, bubbles of blown air, and the box's own temperature.
	const h = harness();
	const failed = () => h.sent.some((message) => message.type === 'failed');
	const last = () => h.sent.filter((message) => message.type === 'frame').at(-1), told = () => h.sent.filter((message) => message.type === 'report').at(-1);
	const water = { type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.7, shape: 'box' };
	h.receive({ type: 'tune', values: {} });
	h.receive(water);
	h.pass(1100);
	check('without an atmosphere the reports tell of no gas, and of heat that does not rest', h.simulation.options.atmosphere === 0 && told().gas === null && told().heat.on === false && told().heat.rested === false && told().heat.ambient === 20 && last().mist === undefined);
	h.receive({ type: 'tune', values: { atmosphere: 101325, sealed: true } });
	h.receive(water);
	h.pass(1100);
	const still = told();
	check('with an atmosphere the reports tell of the box\'s gas: sealed, at the atmosphere\'s pressure while nothing has happened', h.simulation.options.atmosphere === 101325 && h.simulation.options.sealed === true && h.simulation.options.airBubble === 64 && Boolean(still.gas) && still.gas.sealed && !still.gas.open && Math.abs(still.gas.gauge) < 200 && still.gas.bubbles === 0 && still.gas.vapour === 0 && still.gas.celsius === 20 && last().mist === undefined && !failed(),
		still.gas ? `${still.gas.gauge.toFixed(0)} Pa over the atmosphere` : 'no gas told');
	// A strong point at the floor: the water boils, the box presses, and the frames carry the vapour as mist.
	h.receive({ type: 'heat', heat: [{ x: 0.1, y: 0.01, radius: 0.015, power: 400 }] });
	h.pass(12000);
	const hot = told(), misty = last();
	// (The frames' mist holds what has just been too, record 61: at least the solver's own, cell by cell.)
	const vapour = new Uint8Array(1600);
	h.simulation.bodies.mist(vapour);
	check('boiled in the sealed box, the gas presses and is warm, water boils hotter, and the frames carry the vapour as mist by cell', hot.gas.gauge > 5000 && hot.gas.vapour > 0.5 && hot.gas.lift > 1 && hot.gas.celsius > 40 && misty.mist instanceof Uint8Array && misty.mist.length === 1600 && Math.max(...misty.mist) > 20 && vapour.every((value, c) => misty.mist[c] >= value) && vapour.subarray(0, 40).every((value) => value === 0 || value > 200) && !failed(),
		`${(hot.gas.gauge / 1000).toFixed(1)} kPa over the atmosphere at ${hot.gas.celsius.toFixed(0)} C; ${hot.gas.vapour.toFixed(1)} particles' worth of vapour; water boils at ${(100 + hot.gas.lift).toFixed(1)} C; the mist's most is ${Math.max(...misty.mist)} of 255`);
	// The lid, opened while the box runs, with the point taken away. (With the point still at work the water, hotter than it can be in the
	// open, boils over at once: the liquid it throws up lies against the upper wall and the gas under it stays shut in for some seconds.)
	h.receive({ type: 'heat', heat: [] });
	h.receive({ type: 'tune', values: { sealed: false } });
	h.pass(6000);
	const vented = told();
	check('the lid opens while the box runs: the box is at the atmosphere\'s pressure again', h.simulation.options.sealed === false && vented.gas.open && !vented.gas.sealed && vented.gas.gauge === 0 && vented.gas.celsius === null && !failed());
	// The box's own temperature, switched on while the box runs.
	h.receive({ type: 'tune', values: { walls: 0.004 } });
	h.pass(100);
	const before = h.simulation.heat.read();
	h.pass(8000);
	const cooler = h.simulation.heat.read();
	check('the box\'s own temperature is set while the box runs, and the liquid cools at its walls', h.simulation.options.walls === 0.004 && cooler.walled > before.walled && cooler.mean < before.mean - 5 && !failed(), `the liquid's mean ${before.mean.toFixed(1)} C falls to ${cooler.mean.toFixed(1)} C in 8 s at 4 mm/s`);
	// A box warmed a little comes to rest: the reports say so, and the frames carry no temperatures any more.
	h.receive({ type: 'tune', values: { atmosphere: 0, sealed: false, walls: 0.004 } });
	h.receive(water);
	h.receive({ type: 'heat', heat: [{ x: 0.1, y: 0.02, radius: 0.04, power: 60 }] });
	h.pass(20);
	h.receive({ type: 'heat', heat: [] });
	h.pass(100);
	const warmed = h.simulation.heat.read(), carried = Boolean(last().warmth);
	h.pass(15000);
	const rested = told();
	check('a box warmed a little comes to rest at its own temperature: the reports say so, and the frames carry no temperatures', warmed.on && warmed.warmest > 20.2 && carried && rested.heat.rested === true && rested.heat.on === false && rested.heat.ambient === 20 && last().warmth === undefined && !failed(), `warmed to ${warmed.warmest.toFixed(2)} C at the most`);
	// Air blown in by the page's pump leaves as bubbles; with the size set to nothing, as particles.
	h.receive({ type: 'tune', values: { atmosphere: 101325, sealed: true, walls: 0 } });
	h.receive({ type: 'pipes', pipes: [{ flow: 0.001, capacity: 0, inlets: [{ x: 0.05, y: 0.18, radius: 0.008 }], outlets: [{ x: 0.1, y: 0.015, radius: 0.008 }] }] });
	h.receive(water);
	h.pass(3000);
	const blown = h.simulation.bodies.read();
	h.receive({ type: 'tune', values: { airBubble: 0 } });
	h.pass(1000);
	const then = h.simulation.bodies.read().bubbles;
	h.pass(2000);
	const dotted = h.simulation.bodies.read();
	check('the pump\'s air leaves as bubbles in a box with an atmosphere, and as particles once the page sets the bubble\'s size to nothing', blown.bubbles >= 2 && Math.abs(blown.gas.total - 0.012) < 1e-9 && h.simulation.options.airBubble === 0 && dotted.bubbles === then && Math.abs(dotted.gas.total - 0.012) < 1e-9 && !failed(), `${blown.bubbles} bubbles in 3 s; ${dotted.bubbles - then} more in 2 s with the size at nothing`);
	// With a bag the gas is left out: the reports tell of none.
	h.receive({ type: 'pipes', pipes: [] });
	h.receive({ ...water, bag: { x: 0.1, y: 0.07, radius: 0.03, tension: 10, stiffness: 40, friction: 0.5, immersed: true, liquid: 'oil' } });
	h.pass(1100);
	check('with a bag in the box the reports tell of no gas', h.simulation.options.atmosphere === 101325 && told().gas === null && last().mist === undefined && !failed());
}

// 30. What is dissolved (records 59 and 60): the page's drops and ready-made ways reach the solver, and the frames
// carry a colour by particle only while something shows.
{
	const h = harness();
	const last = () => h.sent.findLast((message) => message.type === 'frame');
	const frames = () => h.sent.filter((message) => message.type === 'frame');
	/** The mean colour and strength of the particles `pick` chooses. */
	const mean = (pick) => {
		const { dye } = last(), { n, x, y, kind } = h.simulation.state, sum = [0, 0, 0, 0];
		let count = 0;
		for (let p = 0; p < n; p += 1) if (pick(x[p], y[p], h.simulation.kinds[kind[p]].name)) { for (let a = 0; a < 4; a += 1) sum[a] += dye[4 * p + a] / 255; count += 1; }
		return count ? sum.map((value) => value / count) : null;
	};
	h.receive({ type: 'tune', values: {} });
	h.receive({ type: 'scene', liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.7 });
	h.pass(300);
	check('a box with nothing dissolved sends no colours', frames().every((message) => message.dye === undefined) && !h.simulation.solutes.on);
	h.receive({ type: 'solute', preset: 'halves' });
	const yellow = mean((x, y, name) => name === 'water' && x < 0.1), cyan = mean((x, y, name) => name === 'water' && x >= 0.1), oil = mean((x, y, name) => name === 'oil'), syrup = mean((x, y, name) => name === 'syrup' && x < 0.1);
	check('yellow on the left and cyan on the right of the water, shown at once; oil takes none, syrup keeps some of its own', last().dye.length === 4 * h.simulation.state.n && yellow[0] > 0.9 && yellow[2] < 0.1 && cyan[0] < 0.1 && cyan[2] > 0.8 && oil.every((value) => value === 0) && syrup[3] < yellow[3] - 0.1,
		`water left ${yellow.map((value) => value.toFixed(2)).join(' ')}, right ${cyan.map((value) => value.toFixed(2)).join(' ')}`);
	h.receive({ type: 'solute', name: 'magenta', at: { x: 0.03, y: 0.07, radius: 0.012 } });
	const red = mean((x, y, name) => name === 'water' && Math.hypot(x - 0.03, y - 0.07) <= 0.012);
	check('magenta dropped on yellow makes red, as paint does', red !== null && red[0] > 0.8 && red[1] < 0.15 && red[2] < 0.1, red ? red.map((value) => value.toFixed(2)).join(' ') : 'no particle there');
	h.receive({ type: 'solute', name: 'none', at: { x: 0.03, y: 0.07, radius: 0.012 } });
	const gone = mean((x, y, name) => name === 'water' && Math.hypot(x - 0.03, y - 0.07) <= 0.012);
	check('taking out at a place leaves the liquid its own colour there', gone !== null && gone[3] === 0);
	h.receive({ type: 'solute', clear: true });
	check('taking everything out ends the colours and the solver\'s work on them', last().dye === undefined && !h.simulation.solutes.on);
	h.receive({ type: 'tune', values: { indicator: 'btb' } });
	const neutral = mean((x, y, name) => name === 'water');
	check('an indicator colours the water at once, green while neither acid nor base', neutral[1] > 0.55 && neutral[0] < 0.3 && neutral[2] < 0.45);
	h.receive({ type: 'solute', preset: 'acidbase' });
	const acid = mean((x, y, name) => name === 'water' && x < 0.1), base = mean((x, y, name) => name === 'water' && x >= 0.1);
	check('BTB: acid shows yellow, base blue', acid[0] > 0.85 && acid[2] < 0.2 && base[2] > 0.55 && base[0] < 0.2);
	h.receive({ type: 'tune', values: { indicator: 'cabbage' } });
	const sour = mean((x, y, name) => name === 'water' && x < 0.1);
	check('red cabbage: acid shows red', sour[0] > 0.75 && sour[1] < 0.3);
	h.receive({ type: 'tune', values: { indicator: 'none' } });
	const bare = mean((x, y, name) => name === 'water' && x < 0.1);
	check('without an indicator acid and base do not show', bare[3] === 0);
	h.receive({ type: 'solute', preset: 'sugar' });
	const above = () => { const { n, y } = h.simulation.state, v = h.simulation.solutes.values('sugar'); let s = 0, ns = 0, w = 0, nw = 0; for (let p = 0; p < n; p += 1) { if (h.simulation.kinds[h.simulation.state.kind[p]].name !== 'water') continue; if (v[p] > 0.5) { s += y[p]; ns += 1; } else { w += y[p]; nw += 1; } } return [s / ns, w / nw, ns / (ns + nw)]; };
	const [top, under, share] = above();
	h.pass(8000);
	const [sunk, risen] = above();
	check('the sugar way sweetens the upper half of the water, which then goes down through the rest of it', Math.abs(share - 0.5) < 0.1 && top > under && sunk < risen, `the sweet half from ${(1000 * top).toFixed(0)} to ${(1000 * sunk).toFixed(0)} mm, the rest from ${(1000 * under).toFixed(0)} to ${(1000 * risen).toFixed(0)} mm`);
	h.receive({ type: 'scene', liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.7 });
	h.pass(100);
	check('a new scene starts with nothing dissolved', !h.simulation.solutes.on && last().dye === undefined);
}

// 33. The box's light (record 65): by cell, what shines where two liquids that shine on meeting are together, and where
// a point warms; then the same spread around. Nothing is sent while nothing shines.
{
	const h = harness();
	const last = () => h.sent.findLast((message) => message.type === 'frame');
	h.receive({ type: 'scene', liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.7 });
	h.pass(100);
	check('a box where nothing shines sends no light', h.sent.filter((message) => message.type === 'frame').every((message) => message.light === undefined));
	h.receive({ type: 'solute', name: 'glowA', at: { x: 0.05, y: 0.07, radius: 0.012 } });
	h.pass(100);
	check('one of the two alone does not shine, and tints what holds it', last().light === undefined && last().dye.some((value, index) => index % 4 === 3 && value > 40));
	h.receive({ type: 'solute', preset: 'glow' });
	h.pass(2000);
	const light = last().light, cell = (x, y) => { const c = 40 * Math.floor(y / 0.005) + Math.floor(x / 0.005); return light ? Array.from(light.slice(4 * c, 4 * c + 4)) : [0, 0, 0, 0]; };
	const met = Math.max(...[0.0975, 0.1025].flatMap((x) => [0.03, 0.05, 0.07].map((y) => cell(x, y)[0]))), apart = Math.max(cell(0.02, 0.05)[0], cell(0.18, 0.05)[0]);
	check('left and right of the box hold one each: where they have met it shines, and light is spread around', Boolean(light) && light.length === 6400 && met > 40 && apart === 0 && cell(0.085, 0.05)[2] > 0 && light.every((value, index) => index % 2 === 0 || value === 0),
		light ? `at the middle ${met}, far from it ${apart}, around 15 mm off ${cell(0.085, 0.05)[2]}` : 'no light');
	h.receive({ type: 'solute', clear: true });
	h.receive({ type: 'heat', heat: [{ x: 0.1, y: 0.02, radius: 0.012, power: 400 }] });
	h.pass(100);
	check('a point that warms does not glow in a bright box', last().light === undefined);
	h.receive({ type: 'tune', values: { dark: true } });
	h.pass(100);
	const warm = last().light;
	const at = (x, y, k) => warm[4 * (40 * Math.floor(y / 0.005) + Math.floor(x / 0.005)) + k];
	check('a point that warms glows where it stands, in the warm part alone', Boolean(warm) && at(0.1, 0.02, 1) > 230 && at(0.1, 0.02, 3) > 100 && at(0.1, 0.1, 1) === 0 && warm.every((value, index) => index % 2 === 1 || value === 0),
		warm ? `at the point ${at(0.1, 0.02, 1)} (around ${at(0.1, 0.02, 3)}), 80 mm above ${at(0.1, 0.1, 1)}` : 'no light');
	h.receive({ type: 'heat', heat: [{ x: 0.1, y: 0.02, radius: 0.012, power: -400 }] });
	h.pass(100);
	check('a point that cools does not', last().light === undefined);
}

// 31. The mist on the picture (record 61): the vapour there is, and what has just been, fading.
{
	const h = harness();
	const last = () => h.sent.findLast((message) => message.type === 'frame');
	h.receive({ type: 'tune', values: { atmosphere: 101325, sealed: true } });
	h.receive({ type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.5 });
	h.receive({ type: 'heat', heat: [{ x: 0.1, y: 0.02, radius: 0.02, power: 300 }] });
	h.pass(6000);
	const own = new Uint8Array(1600);
	h.simulation.bodies.mist(own);
	const shown = last().mist;
	check('the frames carry as mist the vapour there is, and what has just been', Boolean(shown) && own.every((value, c) => shown[c] >= value) && shown.some((value, c) => value > own[c] + 2),
		shown ? `${shown.filter((value) => value > 1).length} cells shown, ${own.filter((value) => value > 1).length} with vapour now` : 'no mist');
	h.receive({ type: 'heat', heat: [] });
	h.pass(8000);
	// (Water left hotter than it can boil at goes on giving a little vapour: what has faded is the rest.)
	const left = new Uint8Array(1600), later = last().mist;
	h.simulation.bodies.mist(left);
	check('and what has been fades: seconds after the point is gone the picture holds only the vapour there is', !later || left.every((value, c) => later[c] >= value && later[c] - value <= 3), later ? `the most shown ${Math.max(...later)}, the most there is ${Math.max(...left)}` : 'no mist');
}

// 32. The faucet and the drain (record 62), as the page sends them: in their own places after the three pumps'.
{
	const h = harness();
	const last = () => h.sent.findLast((message) => message.type === 'frame');
	const nothing = { flow: 0, capacity: 0, inlets: [], outlets: [] };
	const pump = { flow: 0, capacity: 0.0005, inlets: [{ x: 0.05, y: 0.03, radius: 0.01 }], outlets: [{ x: 0.15, y: 0.17, radius: 0.01, spread: 0.15, open: 0.15, up: true }] };
	const tap = { flow: 0.003, capacity: 0, source: 'water', paint: { yellow: 1 }, inlets: [], outlets: [{ x: 0.1, y: 0.188, radius: 0.008 }] };
	const sink = { flow: 0.002, capacity: 0, sink: true, inlets: [{ x: 0.17, y: 0.012, radius: 0.01 }], outlets: [] };
	h.receive({ type: 'scene', liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.5 });
	h.receive({ type: 'pipes', pipes: [pump, nothing, nothing, tap, sink] });
	h.pass(3000);
	const told = h.simulation.pipes.read(), frame = last(), sum = (rates) => rates.reduce((total, rate) => total + rate, 0);
	check('the pipes the page sends with a faucet and a drain are taken: ports after the pump\'s, empty places without any', told.ports.length === 4 && !told.ports[2].inlet && told.ports[3].inlet && told.ports[1].up && frame.flow.rates.length === 4 && !h.sent.some((message) => message.type === 'failed'));
	check('the frames tell the page what the faucet and the drain pass, and the poured colour', Math.abs(sum(frame.flow.rates[2]) - 0.003) < 0.0002 && Math.abs(sum(frame.flow.rates[3]) - 0.002) < 0.0002 && Boolean(frame.dye) && frame.dye.length === 4 * h.simulation.state.n && told.made > 1000,
		`${(sum(frame.flow.rates[2]) * 1e4).toFixed(1)} poured, ${(sum(frame.flow.rates[3]) * 1e4).toFixed(1)} taken, ${told.made} made`);
	h.receive({ type: 'scene', liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.5 });
	h.pass(1000);
	check('a new scene starts with the faucet and the drain at work again', h.simulation.pipes.read().made > 200 && h.simulation.pipes.read().drained > 100 && !h.sent.some((message) => message.type === 'failed'));
}

// 34. The small things of the heat (record 66): the page's settings reach the solver, the frames tell the room's
// temperature beside the particles', and the measurement keeps every one of them off.
{
	const h = harness();
	const last = () => h.sent.findLast((message) => message.type === 'frame');
	const asked = { ambient: 35, membraneHeat: 0.002, steamEscapes: true, lowBoil: true, gasHeat: true, walls: 0.002 };
	const holds = (options, wanted) => Object.entries(wanted).every(([name, value]) => options[name] === value);
	h.receive({ type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.5 });
	h.pass(100);
	const plain = { ambient: 20, membraneHeat: 0, steamEscapes: false, lowBoil: false, gasHeat: false };
	check('as the page starts, nothing of record 66 is on', holds(h.simulation.options, plain));
	h.receive({ type: 'heat', heat: [{ x: 0.1, y: 0.02, radius: 0.02, power: 100 }] });
	h.pass(500);
	h.receive({ type: 'heat', heat: [] });
	h.pass(100);
	const before = h.simulation.heat.read().mean;
	h.receive({ type: 'tune', values: asked });
	h.pass(100);
	check('the page\'s room, membrane, vapour, boiling point and gas settings reach the solver while it runs', holds(h.simulation.options, asked));
	check('the frames tell the room\'s temperature with the particles\'', last().room === 35 && last().warmth instanceof Uint8Array && Math.abs(h.simulation.heat.read().mean - before) < 1,
		`room ${last().room}, mean ${before.toFixed(1)} -> ${h.simulation.heat.read().mean.toFixed(1)} C`);
	h.receive({ type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.5 });
	h.pass(100);
	check('a new scene starts with them', holds(h.simulation.options, asked));
	h.receive({ type: 'bench' });
	h.pass(20);
	check('the measurement keeps them all off', holds(h.simulation.options, { ...plain, walls: 0 }));
}

// 35. Strands of seaweed (record 67): the roots the page asks for reach the solver, the frames carry the strands, and a bag rests them.
{
	const h = harness();
	const last = () => h.sent.findLast((message) => message.type === 'frame');
	const water = { type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.7 };
	const roots = [0.06, 0.1, 0.14].map((x) => ({ x, y: 0.004, length: 0.08 }));
	h.receive(water);
	h.pass(200);
	check('without strands the frames tell of none', !last().weeds && h.simulation.weeds.read().length === 0);
	h.receive({ type: 'weeds', weeds: roots });
	h.pass(1500);
	const strands = last().weeds ?? [];
	check('the strands the page asks for stand on their roots, and the frames carry their nodes', strands.length === 3 && strands.every((strand, k) => strand.x instanceof Float32Array && strand.x.length === strand.y.length && strand.x.length > 8 && Math.abs(strand.x[0] - roots[k].x) < 1e-6 && Math.abs(strand.y[0] - 0.004) < 1e-6 && strand.y.at(-1) > 0.05),
		`${strands.length} strands, tips ${strands.map((strand) => (strand.y.at(-1) * 1000).toFixed(0)).join(' / ')} mm high`);
	h.receive({ type: 'weeds', weeds: [roots[0], { x: 0.17, y: 0.1, length: 0.04 }, roots[2]] });
	h.pass(100);
	const moved = last().weeds?.[1];
	check('a root the page moves takes its strand with it, at the new length', Boolean(moved) && Math.abs(moved.x[0] - 0.17) < 1e-6 && Math.abs(moved.y[0] - 0.1) < 1e-6 && moved.x.length === 6, moved ? `${moved.x.length} nodes from ${(moved.x[0] * 1000).toFixed(0)}, ${(moved.y[0] * 1000).toFixed(0)}` : 'no strand');
	h.receive(water);
	h.pass(200);
	check('a new scene starts with them', last().weeds?.length === 3);
	h.receive({ ...water, bag: { x: 0.1, y: 0.07, radius: 0.03, tension: 10, stiffness: 40, friction: 0.5, immersed: true, liquid: 'oil' } });
	h.receive({ type: 'weeds', weeds: roots });
	h.pass(200);
	check('with a bag none are laid or shown', !last().weeds && h.simulation.weeds.read().length === 0 && !h.sent.some((message) => message.type === 'failed'));
	h.receive(water);
	h.pass(200);
	check('and without it they are back', last().weeds?.length === 3);
	h.receive({ type: 'weeds', weeds: [] });
	h.pass(100);
	check('asked for none, they are gone', !last().weeds && h.simulation.weeds.read().length === 0);
}

// 36. Blocks (record 69): the blocks the page asks for reach the solver, the frames carry their corners, a finger pulls one, and what
// they do not go together with (a wheel, the round wall) makes them wait and fails nothing. Beside a bag they are laid
// (record 86: check-viewer-2.mjs, section 44, has more of that), and under an atmosphere (record 87: section 45 there).
{
	const h = harness();
	const last = () => h.sent.findLast((message) => message.type === 'frame');
	const failed = () => h.sent.some((message) => message.type === 'failed');
	const water = { type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.5 };
	const asked = [{ shape: 'box', width: 0.03, height: 0.03, x: 0.06, y: 0.16, density: 500 }, { shape: 'disc', radius: 0.012, sides: 12, x: 0.14, y: 0.16, density: 2000 }, { corners: [[-0.016, -0.009], [0.016, -0.009], [0, 0.016]], x: 0.1, y: 0.17, density: 900 }];
	const middle = (block) => { let x = 0, y = 0; for (let k = 0; k < block.corners.length; k += 2) { x += block.corners[k]; y += block.corners[k + 1]; } return [x / (block.corners.length / 2), y / (block.corners.length / 2)]; };
	h.receive(water);
	h.pass(200);
	check('without blocks the frames tell of none', !last().blocks && h.simulation.solids.read() === null);
	h.receive({ type: 'blocks', blocks: asked });
	const placed = last().blocks ?? [];
	check('the blocks the page asks for are shown at once, where they start', placed.length === 3 && placed.every((block) => block.corners instanceof Float32Array) && placed.map((block) => block.corners.length).join(' ') === '8 24 6' && Math.abs(middle(placed[0])[0] - 0.06) < 1e-6 && Math.abs(middle(placed[0])[1] - 0.16) < 1e-6 && placed.map((block) => block.density).join(' ') === '500 2000 900');
	h.pass(3000);
	const settled = last().blocks ?? [];
	// The wooden one floats, the heavy one lies on the floor (a disc of 12 mm, on the film it keeps), the third hangs in the water near the top.
	check('they fall into the liquid: the wooden one floats, the heavy one lies on the floor', settled.length === 3 && middle(settled[0])[1] > 0.08 && middle(settled[0])[1] < 0.125 && middle(settled[1])[1] < 0.014 && middle(settled[2])[1] > 0.06 && !failed(),
		settled.map((block) => `${(middle(block)[1] * 1000).toFixed(0)} mm`).join(', '));
	const from = middle(settled[1]);
	h.receive({ type: 'pull', block: 1, to: { x: from[0], y: from[1], at: { x: from[0], y: from[1] } } });
	h.receive({ type: 'pull', block: 1, to: { x: 0.1, y: 0.06 } });
	h.pass(1000);
	const pulled = middle(last().blocks[1]);
	check('a finger pulls a block to where it points, and holds it there', Math.hypot(pulled[0] - 0.1, pulled[1] - 0.06) < 0.01 && last().blocks[1].pulled === true, `${(pulled[0] * 1000).toFixed(1)}, ${(pulled[1] * 1000).toFixed(1)} mm`);
	h.receive({ type: 'pull', block: 1, to: null });
	h.receive({ type: 'pull', block: 7, to: { x: 0.1, y: 0.1 } });
	h.pass(1500);
	check('let go, the block falls again; a pull at a block that is not there does nothing', middle(last().blocks[1])[1] < 0.014 && last().blocks[1].pulled === false && !failed());
	h.receive(water);
	h.pass(30);
	const again = last().blocks ?? [];
	check('a new scene starts with them, where they start', again.length === 3 && middle(again[0])[1] > 0.15 && middle(again[1])[1] > 0.15, again.map((block) => `${(middle(block)[1] * 1000).toFixed(0)} mm`).join(', '));
	h.receive({ type: 'wheel', wheel: { x: 0.1, y: 0.1, radius: 0.03, thickness: 0.008, paddles: 6, drive: 'free', speed: 0, friction: 0.5, load: 0 } });
	h.pass(200);
	check('with a wheel the blocks wait', !last().blocks && Boolean(last().wheel) && h.simulation.solids.read() === null && !failed());
	h.receive({ type: 'wheel', wheel: null });
	h.pass(100);
	check('and without it they are back', last().blocks?.length === 3 && !last().wheel && !failed());
	h.receive({ ...water, bag: { x: 0.1, y: 0.07, radius: 0.03, tension: 10, stiffness: 40, friction: 0.5, immersed: true, liquid: 'oil' } });
	h.receive({ type: 'blocks', blocks: asked });
	h.pass(200);
	check('with a bag they are laid beside it', last().blocks?.length === 3 && Boolean(last().bag) && h.simulation.solids.read()?.blocks.length === 3 && !failed());
	h.receive({ ...water, shape: 'circle' });
	h.pass(200);
	check('nor in the round wall', !last().blocks && h.simulation.solids.read() === null && !failed());
	h.receive(water);
	h.pass(100);
	check('in the box they are back', last().blocks?.length === 3);
	h.receive({ type: 'blocks', blocks: [] });
	h.pass(100);
	check('asked for none, they are gone', !last().blocks && h.simulation.solids.read() === null && !failed());
}

// 37. Sand (record 70): a scene of sand reaches the solver and comes to rest, every grain has its colour, a tap pours it, and what it
// does not go together with (the round wall, a bag, an atmosphere) waits and fails nothing.
{
	const h = harness();
	const last = () => h.sent.findLast((message) => message.type === 'frame');
	const scene = () => h.sent.findLast((message) => message.type === 'scene');
	const failed = () => h.sent.some((message) => message.type === 'failed');
	const sandOf = (message) => message.liquids.findIndex(({ name }) => name === 'sand');
	h.receive({ type: 'scene', liquids: ['water', 'sand'], arrangement: 'layered', fill: 0.5 });
	h.pass(300);
	const told = scene(), sand = sandOf(told), grainsOf = Array.from(told.kind).filter((kind) => kind === sand).length;
	check('a scene of water and sand holds both, half and half', sand >= 0 && told.liquids[sand].density === 1800 && grainsOf === told.kind.length / 2 && !failed(), `${grainsOf} of ${told.kind.length} particles are sand`);
	const dye = last().dye;
	let coloured = 0, bare = 0, tints = new Set();
	if (dye) for (let p = 0; p < told.kind.length; p += 1) { if (told.kind[p] === sand) { if (dye[4 * p + 3] === 255 && dye[4 * p] > dye[4 * p + 2]) coloured += 1; tints.add(dye[4 * p]); } else if (dye[4 * p + 3] === 0) bare += 1; }
	check('every grain has sand\'s colour, a little lighter or darker, and the water none', Boolean(dye) && dye.length === 4 * told.kind.length && coloured === grainsOf && bare === told.kind.length - grainsOf && tints.size > 8, `${coloured} grains coloured in ${tints.size} tints, ${bare} particles of water bare`);
	const resting = h.simulation.grains.read();
	check('the bed lies still under the water', resting !== null && resting.cells > 300 && resting.resting === resting.cells && resting.yielding === 0, JSON.stringify(resting));
	// A scene of sand takes the box: asked for the round wall or a bag, it is the box without a bag all the same.
	h.receive({ type: 'scene', liquids: ['sand'], arrangement: 'layered', fill: 0.4, shape: 'circle' });
	h.pass(200);
	check('a scene of sand asked for in the round wall is in the box', scene().box.shape === 'box' && sandOf(scene()) === 0 && !failed());
	h.receive({ type: 'scene', liquids: ['water', 'sand'], arrangement: 'layered', fill: 0.4, bag: { x: 0.1, y: 0.1, radius: 0.04, immersed: true } });
	h.pass(200);
	check('and with a bag asked for it has none', !last().bag && h.simulation.bag.read() === null && !failed());
	// A tap of sand over water: the grains come, sink and lie on the floor.
	const tap = [{ flow: 0.001, capacity: 0, source: 'sand', paint: {}, inlets: [], outlets: [{ x: 0.1, y: 0.17, radius: 0.008 }] }];
	h.receive({ type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.4 });
	h.receive({ type: 'pipes', pipes: tap });
	h.pass(3000);
	const poured = h.simulation.state, sandKind = h.simulation.kinds.findIndex(({ name }) => name === 'sand');
	let grains = 0, low = 0;
	for (let p = 0; p < poured.n; p += 1) if (poured.kind[p] === sandKind) { grains += 1; if (poured.y[p] < 0.03) low += 1; }
	check('a tap pours sand into water, and it sinks to the floor', sandKind > 0 && grains > 200 && low > 0.6 * grains && Boolean(last().dye) && !failed(), `${grains} grains, ${low} of them within 30 mm of the floor`);
	// Where the solver takes no sand, the tap waits and keeps its place among the pipes.
	h.receive({ type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.4, shape: 'circle' });
	h.receive({ type: 'pipes', pipes: tap });
	h.pass(1000);
	const round = h.simulation.state;
	check('in the round wall a tap of sand waits', h.simulation.kinds.every(({ name }) => name !== 'sand') && round.n === scene().kind.length && h.simulation.pipes.read().pipes.length === 1 && !failed(), `${round.n} particles`);
}


// 38. A strand (record 71): the strand the page asks for reaches the solver as links held together by joints, after the blocks. It
// hangs, catches a block, a finger pulls a link, and where the solver takes no blocks the strand waits and fails nothing.
{
	const h = harness();
	const last = () => h.sent.findLast((message) => message.type === 'frame');
	const failed = () => h.sent.some((message) => message.type === 'failed');
	const middle = (block) => { let x = 0, y = 0; for (let k = 0; k < block.corners.length; k += 2) { x += block.corners[k]; y += block.corners[k + 1]; } return [x / (block.corners.length / 2), y / (block.corners.length / 2)]; };
	const apart = () => Math.max(0, ...h.simulation.solids.read().joints.map((joint) => joint.off));
	const three = { type: 'scene', liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.7 };
	// (The page's own: ten links hung by both ends, their pins at the top of a box that is 70% full.)
	const hung = { points: Array.from({ length: 11 }, (_, k) => [0.045 + 0.011 * k, 0.14 - 0.034 * (1 - (k / 5 - 1) ** 2)]), pins: [true, true], density: 1100 };
	const stone = [{ shape: 'box', width: 0.026, height: 0.026, x: 0.1, y: 0.165, density: 2000 }];
	h.receive(three);
	h.pass(100);
	h.receive({ type: 'blocks', blocks: [], strand: hung });
	const placed = last().blocks ?? [], told = h.simulation.solids.read();
	check('the strand the page asks for is shown at once: ten links, held together by joints and by a pin at either end',
		placed.length === 10 && placed.every((block) => block.link === true && block.corners.length === 8 && block.density === 1100) && told.joints.length === 11 && told.joints.filter((joint) => joint.a < 0).length === 2 && told.joints.filter((joint) => joint.sealed).length === 9 && !failed(),
		`${placed.length} links, ${told.joints.length} joints`);
	h.pass(4000);
	const hanging = last().blocks, lowest = Math.min(...hanging.map((block) => middle(block)[1])), speed = Math.max(...h.simulation.solids.read().blocks.map((block) => Math.hypot(block.vx, block.vy)));
	check('it hangs in the liquids by its two ends, and comes to rest', hanging.length === 10 && lowest > 0.095 && lowest < 0.115 && speed < 0.006 && apart() < 1e-5 && !failed(),
		`lowest link at ${(lowest * 1000).toFixed(1)} mm, fastest ${(speed * 1000).toFixed(2)} mm/s, joints ${(apart() * 1e6).toFixed(2)} um apart`);
	// With a block: the links come after it, and the strand catches what falls on it.
	h.receive({ type: 'blocks', blocks: stone, strand: hung });
	h.pass(5000);
	const both = last().blocks, caught = middle(both[0]);
	check('beside blocks the links come after them, and a stone that falls on the strand is caught by it', both.length === 11 && !both[0].link && both.slice(1).every((block) => block.link) && caught[1] > 0.085 && caught[1] < 0.14 && apart() < 1e-4 && !failed(),
		`the stone lies at ${(caught[1] * 1000).toFixed(1)} mm, joints ${(apart() * 1000).toFixed(4)} mm apart`);
	// A finger pulls a link as it pulls a block: the strand follows.
	const from = middle(both[6]);
	h.receive({ type: 'pull', block: 6, to: { x: from[0], y: from[1], at: { x: from[0], y: from[1] } } });
	h.receive({ type: 'pull', block: 6, to: { x: from[0], y: from[1] + 0.03 } });
	h.pass(1000);
	const pulled = middle(last().blocks[6]);
	check('a finger pulls a link, and the strand stays in one piece', pulled[1] > from[1] + 0.005 && last().blocks[6].pulled === true && apart() < 5e-4 && !failed(), `raised by ${((pulled[1] - from[1]) * 1000).toFixed(1)} mm, joints ${(apart() * 1000).toFixed(3)} mm apart`);
	h.receive({ type: 'pull', block: 6, to: null });
	// Where the solver takes no blocks (the round wall here), the strand waits; back in the box it is put again.
	h.receive({ ...three, shape: 'circle' });
	h.pass(200);
	const round = !last().blocks && h.simulation.solids.read() === null && !failed();
	h.receive(three);
	h.pass(100);
	check('in the round wall the strand waits, and is put again in the box', round && (last().blocks ?? []).length === 11 && !failed());
	h.receive({ type: 'blocks', blocks: [], strand: null });
	h.pass(50);
	check('taken away, the frames tell of no blocks', !last().blocks && h.simulation.solids.read() === null && !failed());
}
// 39. Freezing on the page (record 79): it is on from the start. A point that cools water makes ice, which the frames name, and a lump of
// it is told as a block that is a lump. A wheel and lumps do not go together: the lumps are let go.
{
	const h = harness();
	const last = () => h.sent.findLast((message) => message.type === 'frame');
	const failed = () => h.sent.some((message) => message.type === 'failed');
	/** How many particles the frames tell to be of a kind, by the names and the kinds they last gave. */
	const told = (name) => {
		const index = h.sent.findLast((message) => message.type === 'frame' && message.liquids)?.liquids.findIndex((liquid) => liquid.name === name) ?? -1, kinds = h.sent.findLast((message) => message.type === 'frame' && message.kind)?.kind;
		let count = 0;
		if (index >= 0 && kinds) for (const kind of kinds) if (kind === index) count += 1;
		return count;
	};
	h.receive({ type: 'tune', values: {} });
	h.receive({ type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.7, shape: 'box' });
	h.receive({ type: 'heat', heat: [{ x: 0.1, y: 0.125, radius: 0.015, power: -400 }] });
	h.pass(5000);
	const heat = h.simulation.heat.read(), state = h.simulation.state, frame = last();
	check('the page has freezing on: a point that cools water makes ice, and the frames name it', h.simulation.options.freezing === true && heat.frozen > 60 && told('ice') > 60 && told('ice') + told('water') === state.n && !failed(), `${heat.frozen} frozen, ${told('ice')} of ${state.n} particles told as ice`);
	check('the frames show the grains that a lump holds, and the lump as a block', state.bound > 40 && frame.positions.length === 2 * state.n && frame.blocks?.length >= 1 && frame.blocks.every((block) => block.lump === true && block.corners.length >= 6) && !failed(), `${state.bound} grains in ${frame.blocks?.length} lump(s)`);
	h.receive({ type: 'wheel', wheel: { x: 0.06, y: 0.05, radius: 0.03, thickness: 0.008, paddles: 6, drive: 'free', speed: 0, friction: 0.5 } });
	h.pass(1000);
	check('a wheel is set while there are lumps of ice: the lumps are let go, and the ice lies loose', !failed() && h.simulation.wheel.read() !== null && h.simulation.solids.read() === null && h.simulation.state.bound === 0 && !last().blocks && told('ice') > 20, `${told('ice')} grains of ice, none in a lump`);
	h.receive({ type: 'tune', values: { freezing: false } });
	h.receive({ type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.7, shape: 'box' });
	h.pass(4000);
	const off = h.simulation.heat.read();
	check('with freezing turned off on the page no water freezes', h.simulation.options.freezing === false && off.frozen === 0 && off.coolest > -1e-9 && off.coolest < 1 && !failed(), `coolest ${off.coolest.toFixed(2)} C after 4 s under the same point`);
}
// 40. The tools for lumps on the page (record 80): a finger binds the grains around it, parts a lump, or lets it go. What came of it is in
// the next frame, with the pins that hold two blocks together; where there was nothing to do, the page is told so in words.
{
	const h = harness();
	const last = () => h.sent.findLast((message) => message.type === 'frame');
	const failed = () => h.sent.some((message) => message.type === 'failed');
	const said = () => h.sent.filter((message) => message.type === 'said').map((message) => message.text);
	const act = (what, x, y, extra = {}) => h.receive({ type: 'lump', act: what, x, y, ...extra });
	const blocks = () => h.simulation.solids.read()?.blocks ?? [], lumps = () => blocks().filter((block) => block.grains > 0), bodies = () => new Set(blocks().map((block) => block.body)).size;
	const sandy = { type: 'scene', liquids: ['water', 'sand'], arrangement: 'layered', fill: 0.6, shape: 'box' };
	h.receive({ type: 'tune', values: {} });
	h.receive(sandy);
	h.pass(1000);
	const n = h.simulation.state.n;
	check('lumps break when they are knocked hard, from the start', h.simulation.options.lumpBreak === 0.5);
	act('bind', 0.06, 0.045);
	const one = lumps(), shown = last().blocks;
	check('a finger binds the grains around it into a lump, and the next frame shows it', one.length === 1 && one[0].grains > 40 && shown?.length === 1 && shown[0].lump === true && shown[0].ice === false && !last().welds && said().length === 0 && h.simulation.state.n === n, `${one[0]?.grains} grains of sand`);
	act('bind', 0.075, 0.045);
	const wider = lumps();
	check('beside a lump it binds the grains to that', wider.length === 1 && wider[0].grains > one[0].grains, `${wider[0]?.grains} grains`);
	for (let x = 0.081; x < 0.16; x += 0.006) act('bind', x, 0.045, { quiet: true });
	const chain = lumps(), pins = last().welds;
	check('along a stroke, what cannot be one lump is held together, and the frame tells the pins', chain.length >= 2 && bodies() === 1 && pins instanceof Float32Array && pins.length === 4 * (chain.length - 1) && pins.every((at) => at > 0.02 && at < 0.18) && said().length === 0, `${chain.map((block) => block.grains).join(', ')} grains; ${pins?.length} numbers for ${chain.length - 1} seam(s)`);
	h.pass(1000);
	check('it stays so while the box runs', lumps().length === chain.length && bodies() === 1 && last().welds?.length === pins.length && h.simulation.stats.unconverged === 0 && !failed());
	// A tap on a lump that is held to another: it comes free. A line across a lump parts it.
	act('split', lumps()[0].x, lumps()[0].y);
	check('a tap to part frees a lump of what it is held to, and leaves it whole', lumps().length === chain.length && bodies() === 2 && !last().welds && lumps()[0].grains === chain[0].grains);
	const middle = lumps()[0].x;
	act('split', middle, 0.08, { x1: middle, y1: 0.02 });
	const parted = lumps();
	check('a line drawn across a lump parts it there', parted.length === chain.length + 1 && parted.reduce((sum, block) => sum + block.grains, 0) === chain.reduce((sum, block) => sum + block.grains, 0) && said().length === 0, `${parted.map((block) => block.grains).join(', ')} grains`);
	const target = lumps()[0];
	act('crush', target.x, target.y);
	check('a lump that is crushed is loose grains again', lumps().length === parted.length - 1 && h.simulation.state.n === n && h.simulation.state.bound === parted.reduce((sum, block) => sum + block.grains, 0) - target.grains && last().blocks.length === parted.length - 1);
	// A line through a lump that is held to another, away from the seam: the piece at the seam stays held. A line along the seam: that goes, and the two are whole.
	h.receive(sandy);
	h.pass(500);
	for (let x = 0.05; x < 0.156; x += 0.006) act('bind', x, 0.045, { quiet: true });
	const pair = lumps(), wide = pair[0], x0 = wide.x - 0.01, seamed = last().welds;
	act('split', x0, 0.08, { x1: x0, y1: 0.02 });
	const three = lumps(), kept = last().welds;
	const [ax, ay, bx, by] = kept ?? [], long = Math.hypot(bx - ax, by - ay), ux = (bx - ax) / long, uy = (by - ay) / long;
	act('split', ax - 0.01 * ux, ay - 0.01 * uy, { x1: bx + 0.01 * ux, y1: by + 0.01 * uy });
	const freed = lumps();
	check('a line across a held lump leaves the piece at the seam held; a line along the seam frees the two, whole', pair.length === 2 && seamed?.length === 4 && three.length === 3 && kept?.length === 4 && new Set(three.map((one_) => one_.body)).size === 2 && !last().welds && freed.length === 3 && freed.every((one_, k) => one_.grains === three[k].grains) && bodies() === 3 && !failed(),
		`${pair.map((one_) => one_.grains).join(', ')} grains, then ${three.map((one_) => one_.grains).join(', ')}`);
	// Where there is nothing to do, the page is told; a finger that moves on says nothing.
	act('bind', 0.1, 0.19, { quiet: true }); act('split', 0.1, 0.19, { quiet: true }); act('crush', 0.1, 0.19, { quiet: true });
	const quiet = said().length;
	act('bind', 0.1, 0.19); act('split', 0.1, 0.19); act('split', 0.05, 0.19, { x1: 0.15, y1: 0.19 }); act('crush', 0.1, 0.19);
	check('where there is nothing to do the page is told so, but not while a finger moves on', quiet === 0 && said().length === 4 && said().every((text) => typeof text === 'string' && text.length > 5) && !failed(), said().join(' '));
	// A finger holds a lump by its own number. When a lump before it goes, its place among the blocks changes: the finger still holds it, and lets go of it.
	h.receive(sandy);
	act('bind', 0.05, 0.045); act('bind', 0.15, 0.045);
	const [other, mine] = last().blocks.map((shown_) => shown_.id), hold = lumps()[1];
	h.receive({ type: 'pull', id: mine, to: { x: hold.x, y: hold.y, at: { x: hold.x, y: hold.y } } });
	act('crush', lumps()[0].x, lumps()[0].y);
	h.receive({ type: 'pull', id: mine, to: { x: hold.x, y: 0.1 } });
	h.pass(1500);
	const drawn = lumps();
	h.receive({ type: 'pull', id: other, to: null });
	const stillHeld = lumps()[0].pulled;
	h.receive({ type: 'pull', id: mine, to: null });
	check('a finger keeps its hold on a lump when another goes, and lets go of the right one', other !== mine && drawn.length === 1 && drawn[0].id === mine && drawn[0].pulled && Math.abs(drawn[0].y - 0.1) < 0.01 && stillHeld && !lumps()[0].pulled && !failed(), `lifted to ${(drawn[0].y * 1000).toFixed(0)} mm`);
	// A block that lies on the sand: grains bound beside it are held to it. The block itself neither parts nor crumbles.
	h.receive(sandy);
	h.receive({ type: 'blocks', blocks: [{ shape: 'box', width: 0.03, height: 0.03, x: 0.1, y: 0.12, density: 1600 }], strand: null });
	h.pass(3000);
	const block = blocks()[0];
	act('bind', block.x + 0.02, block.y);
	check('grains bound beside a block are held to it', blocks().length === 2 && blocks()[1].grains > 15 && bodies() === 1 && last().welds?.length === 4 && last().blocks[0].lump === false, `${blocks()[1]?.grains} grains`);
	const before = said().length;
	act('split', block.x, block.y);
	const free = bodies() === 2 && blocks().length === 2;
	act('split', block.x, block.y); act('crush', block.x, block.y);
	check('a block comes free of them, and does not part nor crumble', free && blocks().length === 2 && blocks()[0].grains === 0 && said().length === before + 2 && !failed(), said().slice(before).join(' '));
	// Where grains cannot be bound, the page is told why.
	h.receive({ type: 'wheel', wheel: { x: 0.06, y: 0.05, radius: 0.03, thickness: 0.008, paddles: 6, drive: 'free', speed: 0, friction: 0.5 } });
	h.pass(100);
	const wheeled = said().length;
	act('bind', 0.12, 0.03);
	h.receive({ type: 'wheel', wheel: null });
	h.receive({ type: 'scene', liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.6, shape: 'box' });
	act('bind', 0.1, 0.05);
	check('with a wheel, and in a box without grains, the page is told why nothing is bound', said().length === wheeled + 2 && said()[wheeled].includes('水車') && said()[wheeled + 1].includes('粒') && lumps().length === 0 && !failed(), said().slice(wheeled).join(' '));
	h.receive({ type: 'tune', values: { lumpBreak: 0 } });
	const off = h.simulation.options.lumpBreak;
	h.receive(sandy);
	check('breaking is turned off on the page, and stays off in the next box', off === 0 && h.simulation.options.lumpBreak === 0);
}
// 41. Water comes to rest on the page (record 81). Every box of the page has the three things: water rubs on the panes (a setting,
// 「水の落ち着き」, at 0.5 a second from the start), the surface lies where it is in a cell, and particles are not pushed off the sides
// of blocks. And the page says what breaks how easily (record 82).
{
	const h = harness();
	const failed = () => h.sent.some((message) => message.type === 'failed');
	const speed = () => { const { n, vx, vy } = h.simulation.state; let sum = 0; for (let p = 0; p < n; p += 1) sum += vx[p] ** 2 + vy[p] ** 2; return Math.sqrt(sum / n); };
	const STILL = { tilt: [0, 1], shakeG: 0, shakeHz: 2, tumbling: false }, SHAKEN = { ...STILL, shakeG: 0.5 };
	/** A box of water is shaken for four seconds and left for fifteen: its speed on the average of the fifteenth second. */
	const shaken = (values) => {
		h.receive({ type: 'tune', values });
		h.receive({ type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.6, shape: 'box' });
		h.receive({ type: 'motion', motion: SHAKEN }); h.pass(4000);
		const wild = speed();
		h.receive({ type: 'motion', motion: STILL }); h.pass(14000);
		let left = 0;
		for (let tenth = 0; tenth < 10; tenth += 1) { h.pass(100); left += speed() / 10; }
		return { wild, left, options: { ...h.simulation.options } };
	};
	const now = shaken({});
	check('the page\'s boxes let water come to rest: it rubs on the panes, its surface lies where it is, nothing is pushed off a block\'s sides', now.options.paneFriction === 0.5 && now.options.surfaceLeast === 0.000001 && now.options.solidsSkin === false && !failed());
	check('a box of water that was shaken on the page is at rest fifteen seconds later', now.wild > 0.15 && now.left < 0.015 && !failed(), `${(now.left * 1000).toFixed(1)} mm/s (${(now.wild * 1000).toFixed(0)} at the end of the shake)`);
	const was = shaken({ paneFriction: 0 });
	check('with the setting at none the water sloshes on, as it did', was.options.paneFriction === 0 && was.options.surfaceLeast === 0.000001 && was.left > 0.04 && was.left > 4 * now.left && !failed(), `${(was.left * 1000).toFixed(0)} mm/s after the same`);
	// The setting changes while a box runs, and the next box has it.
	h.receive({ type: 'tune', values: { paneFriction: 1 } });
	const live = h.simulation.options.paneFriction;
	h.receive({ type: 'scene', liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.6, shape: 'box' });
	check('the setting reaches a box that runs, and the next box', live === 1 && h.simulation.options.paneFriction === 1 && !failed());
	// The page itself: the control with its four choices, 0.5 from the start in the page's copy of the settings and in the worker's. The
	// scenes of the measurement are built as they were, so that their steps stay the ledger's (the checks of the measurement above).
	check('the page has the control for it, at 0.5 from the start; the scenes of the measurement are built without the three', html.includes('id="pane-friction"') && html.includes("choices('pane-friction', [{ value: 0, label: 'なし' }, { value: 0.25, label: 'ゆっくり' }, { value: 0.5, label: 'ふつう' }, { value: 1, label: 'はやく' }], tuning.paneFriction") && html.split('waterViscosity: 0, paneFriction: 0.5,').length === 3 && html.includes('lumpBreak: 0, paneFriction: 0, surfaceLeast: 0.1, solidsSkin: true,'));
	check('the page says that what a lump is made of decides how easily it breaks', html.includes('砂は半分の強さで割れ') && html.includes('油は 2 倍の強さ'));
}
// 42. Liquids that were stirred, on the page (record 83). Every box of the page has the two things of record 83: the pull of the step is
// reckoned together with the viscosity (`viscosityWithPull`: a thick liquid lets go of the lid when the box is turned back), and the
// correction of the volume feeds no swing (`volumeCalm`).
// The scenes of the measurement have neither: their steps are the ledger's (the checks of the measurement above).
{
	const h = harness();
	const failed = () => h.sent.some((message) => message.type === 'failed');
	const STILL = { tilt: [0, 1], shakeG: 0, shakeHz: 2, tumbling: false };
	h.receive({ type: 'tune', values: {} });
	h.receive({ type: 'scene', liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.6, shape: 'box' });
	const options = { ...h.simulation.options };
	check('the page\'s boxes have the two things that put stirred liquids right', options.viscosityWithPull === true && options.volumeCalm === true && options.paneFriction === 0.5 && !failed());
	// The box is turned over for two seconds and back, then left for five. (As it was, some fifteen particles of syrup hung at the lid.)
	h.receive({ type: 'motion', motion: { ...STILL, tilt: [0, -1] } }); h.pass(2000);
	h.receive({ type: 'motion', motion: STILL }); h.pass(5000);
	{
		const { n, y, kind } = h.simulation.state, kinds = h.simulation.kinds, syrup = kinds.findIndex((entry) => entry.name === 'syrup'), count = kinds.map(() => 0);
		for (let p = 0; p < n; p += 1) count[kind[p]] += 1;
		const order = kinds.map((entry, k) => k).sort((a, b) => kinds[b].density - kinds[a].density), band = [];
		let floor = 0;
		for (const k of order) { const thick = count[k] * 0.0025 ** 2 / 0.2; band[k] = [floor, floor + thick]; floor += thick; }
		let high = 0, home = kinds.map(() => 0);
		for (let p = 0; p < n; p += 1) { const k = kind[p]; if (k === syrup && y[p] > floor + 0.03) high += 1; if (y[p] >= band[k][0] - 0.0025 && y[p] <= band[k][1] + 0.0025) home[k] += 1; }
		const least = Math.min(...order.map((k) => home[k] / count[k]));
		check('three liquids turned over and back on the page are in their layers five seconds later, and no syrup hangs at the lid', syrup >= 0 && high === 0 && least > 0.99 && !failed(), `${high} particles of syrup at the lid; ${(100 * least).toFixed(1)}% of the kind that is least at home`);
	}
	// With the rubbing at none, a small sway of water alone dies: the box is tipped a little for a quarter of a second and left.
	h.receive({ type: 'tune', values: { paneFriction: 0 } });
	h.receive({ type: 'scene', liquids: ['water'], arrangement: 'layered', fill: 0.5, shape: 'box' });
	const middle = () => { const { n, x } = h.simulation.state; let sum = 0; for (let p = 0; p < n; p += 1) sum += x[p]; return sum / n; };
	const sway = () => { let low = Infinity, top = -Infinity; for (let tick = 0; tick < 40; tick += 1) { h.pass(25); const x = middle(); if (x < low) low = x; if (x > top) top = x; } return 0.5 * (top - low); };
	h.receive({ type: 'motion', motion: { ...STILL, tilt: [0.02, 1] } }); h.pass(250);
	h.receive({ type: 'motion', motion: STILL });
	const first = sway();
	h.pass(68000);
	const last = sway();
	check('with the rubbing at none, a small sway of water alone dies on the page in about a minute', h.simulation.options.paneFriction === 0 && h.simulation.options.volumeCalm === true && first > 0.0005 && last < 0.0001 && !failed(), `the middle swings ${(first * 1000).toFixed(2)} mm to each side in the first second, ${(last * 1000).toFixed(3)} mm in the seventieth`);
	h.receive({ type: 'tune', values: { paneFriction: 0.5 } });
	check('the scenes of the measurement are built without the two, and the page says what the setting at none leaves', html.includes('solidsSkin: true, viscosityWithPull: false, volumeCalm: false,') && html.includes('viscosityWithPull: scene.viscosityWithPull ?? true, volumeCalm: scene.volumeCalm ?? true') && html.includes('1 mm ほどの小さな揺れは、1 分ほどで消えます'));
}
console.log(failures === 0 ? 'all checks passed' : `${failures} checks FAILED`);
process.exit(failures === 0 ? 0 : 1);
