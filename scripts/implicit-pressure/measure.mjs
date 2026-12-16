// Runs the measurements of ledger record 14 on the implicit-pressure prototype and prints them as tables.
//
//   node scripts/implicit-pressure/measure.mjs <set> [<set> ...] ['{"option": value}']
//   sets: scenes   one line per scene: steps, solver work, time, volume, particle spread, purity
//         times    the lab's measures at the times of the lab's own reference snapshots
//         damped   the same with the water given 0.5 Pa s, which matches the damping of the explicit scheme
//         courant  the step limit against steps, time and purity
//         parts    what each ingredient contributes (one switched off at a time)
//         slip     the slip time against purity
//         slosh    period and decay of the first sloshing mode, against viscosity and the explicit scheme
//         dam      energy left after a dam break, against the explicit scheme
// A JSON object among the arguments is added to the options of every run of the prototype. Record 14 was
// measured before single drops were freed from the walls (record 15): '{"wallsHoldDrops":true}' brings
// its numbers back exactly.
// Times are for one thread of whatever runs this; they vary by about a tenth between runs.
import { run as solve } from './mac-apic.mjs';
import * as explicit from '../split-acoustics/mpm.mjs';

const common = Object.assign({}, ...process.argv.slice(2).filter((argument) => argument.startsWith('{')).map((argument) => JSON.parse(argument)));
const run = (options = {}) => solve({ ...common, ...options });

const f = (value, digits = 2) => value.toFixed(digits);
const worstPurity = (result) => result.samples.reduce((low, sample) => Math.min(low, ...sample.liquids.map((liquid) => liquid.purity)), 1);
const peakSpeed = (result) => result.samples.reduce((high, sample) => Math.max(high, sample.rmsSpeed), 0);

function line(label, options) {
	const r = run({ trace: true, ...options });
	const e = r.end, several = r.liquids.length > 1;
	console.log(
		`${label.padEnd(30)} n=${String(r.particles).padStart(4)} | steps/update ${r.stepsPerUpdate.median}/${r.stepsPerUpdate.p95}/${r.stepsPerUpdate.maximum} mean ${f(r.stepsPerUpdate.mean)} | CG ${f(r.solver.meanIterations, 1).padStart(5)} in ${f(r.solver.solvesPerStep)} solves, viscous ${f(r.solver.viscousStagesPerStep, 1)} | ` +
			`${f(r.wallSecondsPerSimulatedSecond)} s/sim-s, update ${f(r.updateMilliseconds.median, 1)}/${f(r.updateMilliseconds.p95, 1)}/${f(r.updateMilliseconds.p99, 1)} ms | centroid ${f(r.centroidMm)} mm, p99 ${f(e.heightP99Mm, 0)} mm, packing ${f(e.packing.p01)}/${f(e.packing.median)}/${f(e.packing.p99)} | ` +
			`rms peak ${f(peakSpeed(r) * 1000, 0)} end ${f(e.rmsSpeed * 1000, 0)} mm/s` +
			(several ? ` | purity end ${e.liquids.map((liquid) => f(liquid.purity)).join('/')} worst ${f(worstPurity(r))} | heights ${e.liquids.map((liquid) => f(liquid.heightMm, 0)).join('/')} mm` : '')
	);
	return r;
}

const sets = {
	scenes() {
		console.log('# scenes (three liquids: oil, water, syrup; steps/update as median/p95/maximum; update time as median/p95/p99)');
		run({ scenario: 'rotating', seconds: 0.5 }); // let the engine compile the loops before timing anything
		line('rest', { scenario: 'down' });
		line('rotating', { scenario: 'rotating' });
		line('shake', { scenario: 'shake' });
		line('upside-down start', { scenario: 'down', arrangement: 'inverted', seconds: 5 });
		line('side-by-side start', { scenario: 'down', arrangement: 'columns' });
		line('rotating, fill 85%', { scenario: 'rotating', fill: 0.85 });
		line('rotating, fill 25%', { scenario: 'rotating', fill: 0.25 });
		console.log('# the same with water only');
		line('water: rest', { scenario: 'down', liquids: ['water'] });
		line('water: dam break', { scenario: 'column', liquids: ['water'] });
		line('water: rotating', { scenario: 'rotating', liquids: ['water'] });
		line('water: shake', { scenario: 'shake', liquids: ['water'] });
	},

	times(extra = {}) {
		// The times of the reference runs of the lab (ledger record 7): f1 rotating, f4 shake, f2 upside down, f3 side by side.
		const cases = [
			['rotating', { scenario: 'rotating' }, [0.75, 1, 1.25, 1.5, 1.9, 2.25, 2.6, 3, 3.5, 4]],
			['shake', { scenario: 'shake' }, [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4]],
			['upside-down start', { scenario: 'down', arrangement: 'inverted' }, [0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3, 4, 5]],
			['side-by-side start', { scenario: 'down', arrangement: 'columns' }, [0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.2]]
		];
		for (const [label, options, times] of cases) {
			const r = run({ trace: true, seconds: times[times.length - 1], sampleAt: times, ...options, ...extra });
			console.log(`# ${label}${extra.viscosity ? ', water 0.5 Pa s' : ''}: time, rms speed (mm/s), 99% height (mm), packing 1%/median/99%, then height (mm) and purity of ${r.liquids.join(', ')}`);
			for (const time of times) {
				const s = r.samples.find((sample) => Math.abs(sample.time - time) < 1e-6);
				console.log(`t=${f(time)}  rms ${f(s.rmsSpeed * 1000, 0).padStart(4)}  p99 ${f(s.heightP99Mm, 0).padStart(3)}  packing ${f(s.packing.p01)}/${f(s.packing.median)}/${f(s.packing.p99)}  ${s.liquids.map((liquid) => `${f(liquid.heightMm, 0).padStart(3)} ${f(liquid.purity)}`).join('  ')}`);
			}
		}
	},

	damped() {
		sets.times({ viscosity: { water: 0.5 } });
	},

	courant() {
		console.log('# step limit (largest particle travel per step, in cells)');
		run({ scenario: 'rotating', seconds: 0.5 });
		for (const courant of [0.8, 1.2, 1.6, 2.4]) {
			line(`rotating, limit ${courant}`, { scenario: 'rotating', courant });
			line(`shake, limit ${courant}`, { scenario: 'shake', courant });
		}
	},

	parts() {
		console.log('# rotating, one ingredient changed at a time');
		run({ scenario: 'rotating', seconds: 0.5 });
		line('as shipped', { scenario: 'rotating' });
		line('with suction', { scenario: 'rotating', tension: true });
		line('air pressure at cell centres', { scenario: 'rotating', surface: 'cells' });
		line('no pair separation', { scenario: 'rotating', separation: 0 });
		line('no density correction', { scenario: 'rotating', volumeSeconds: 0 });
		line('no viscosity', { scenario: 'rotating', viscosityScale: 0 });
		line('diagonal preconditioner', { scenario: 'rotating', preconditioner: 'jacobi' });
		line('tolerance 1e-5', { scenario: 'rotating', tolerance: 1e-5 });
	},

	slip() {
		console.log('# rotating, slip time of drops too small for the grid');
		for (const driftSeconds of [0, 0.005, 0.02, 0.05, 0.1]) line(`slip ${driftSeconds} s`, { scenario: 'rotating', driftSeconds });
	},

	slosh() {
		// Water 100 mm deep with the surface tilted by +-10 mm; the x centroid then swings at the first sloshing mode.
		const seconds = 10, depth = 0.1, tilt = 0.01, k = Math.PI / 0.2;
		const fit = (track) => {
			const rows = track.filter(([time]) => time >= 0.5);
			const mean = rows.reduce((sum, row) => sum + row[1], 0) / rows.length;
			const extrema = [];
			for (let index = 1; index < rows.length - 1; index += 1) {
				const before = rows[index - 1][1] - mean, here = rows[index][1] - mean, after = rows[index + 1][1] - mean;
				if (Math.abs(here) < Math.abs(before) || Math.abs(here) <= Math.abs(after) || Math.sign(before) !== Math.sign(here) || Math.sign(here) !== Math.sign(after)) continue;
				const last = extrema[extrema.length - 1];
				if (last && last[2] === Math.sign(here)) { if (Math.abs(here) > last[1]) extrema[extrema.length - 1] = [rows[index][0], Math.abs(here), Math.sign(here)]; }
				else extrema.push([rows[index][0], Math.abs(here), Math.sign(here)]);
			}
			let st = 0, sl = 0, stt = 0, stl = 0;
			for (const [time, amplitude] of extrema) { const log = Math.log(amplitude); st += time; sl += log; stt += time * time; stl += time * log; }
			const slope = (extrema.length * stl - st * sl) / (extrema.length * stt - st * st);
			return { period: (2 * (extrema[extrema.length - 1][0] - extrema[0][0])) / (extrema.length - 1), decay: -1 / slope };
		};
		const show = (label, steps, track, theory) => {
			const { period, decay } = fit(track);
			console.log(`${label.padEnd(34)} steps/update ${f(steps, 1).padStart(5)} | period ${f(period, 3)} s | amplitude falls to 1/e in ${f(decay, 1).padStart(5)} s${theory ? ` (viscous theory ${f(theory, 1)} s)` : ''}`);
		};
		console.log(`# first sloshing mode; theory for the period: ${f((2 * Math.PI) / Math.sqrt(9.81 * k * Math.tanh(k * depth)), 3)} s; viscous theory for the decay: 1 / (2 nu k^2)`);
		const implicit = (label, options, viscosity) => {
			const r = run({ scenario: 'down', liquids: ['water'], fill: depth / 0.2, tilt, seconds, track: true, ...options });
			show(label, r.stepsPerUpdate.mean, r.track, viscosity ? 998.2 / (2 * viscosity * k * k) : 0);
		};
		implicit('implicit, water 0 Pa s', {});
		for (const viscosity of [0.1, 0.3, 0.5, 1, 3]) implicit(`implicit, water ${viscosity} Pa s`, { viscosity: { water: viscosity } }, viscosity);
		for (const affine of [0.9, 0.5, 0]) implicit(`implicit, affine ${affine}`, { affine });
		implicit('implicit, 4 steps per update', { stepsAtLeast: 4 });
		implicit('implicit, air pressure at cell centres', { surface: 'cells' });
		// The explicit scheme of the lab (weakly compressible, sound speed 20 m/s, CFL 0.4), same start.
		const parameters = explicit.createParameters({});
		const full = explicit.createState({ fill: (depth + tilt) / explicit.SIZE, jitter: 0.1 });
		const keep = [];
		for (let p = 0; p < full.n; p += 1) if (explicit.SIZE - full.y[p] <= depth + tilt * ((2 * full.x[p]) / explicit.SIZE - 1)) keep.push(p);
		const state = { n: keep.length, time: 0 };
		for (const key of ['x', 'y', 'vx', 'vy', 'c00', 'c01', 'c10', 'c11', 'J']) state[key] = Float64Array.from(keep, (p) => full[key][p]);
		const workspace = explicit.createWorkspace(), track = [];
		for (let update = 0; update < seconds * 120; update += 1) {
			explicit.advanceBaseline(state, parameters, workspace, (update + 1) / 120 - state.time, explicit.SCHEDULES.down, { courant: 0.4 });
			state.time = (update + 1) / 120;
			track.push([state.time, (state.x.reduce((sum, value) => sum + value, 0) / state.n) * 1000]);
		}
		show('explicit, sound speed 20 m/s', workspace.counters.microsteps / (seconds * 120), track);
	},

	dam() {
		// Mechanical energy above the settled state, as a share of what the standing column starts with.
		const seconds = 8, spacing = 0.0025, size = 0.2;
		const report = (label, steps, energyAt, kineticBetween) =>
			console.log(`${label.padEnd(30)} steps/update ${f(steps, 1).padStart(5)} | energy left at 1, 2, 4, 8 s: ${[1, 2, 4, 8].map((time) => `${f(energyAt(time) * 100, 1)}%`).join(' ')} | mean kinetic energy 3-4 s ${f(kineticBetween(3, 4), 0)} mJ, 7-8 s ${f(kineticBetween(7, 8), 1)} mJ`);
		console.log('# dam break (water column 100 x 100 mm, 1,600 particles); energies per metre of depth');
		for (const [label, options] of [['implicit, water 0 Pa s', {}], ['implicit, water 0.5 Pa s', { viscosity: { water: 0.5 } }]]) {
			const r = run({ scenario: 'column', liquids: ['water'], seconds, trace: true, ...options });
			const area = r.particles * spacing * spacing, rest = 998.2 * 9.81 * area * (area / size / 2) * 1000, start = r.samples[0].potentialMj - rest;
			const window = (from, to) => r.samples.filter((sample) => sample.time > from + 1e-6 && sample.time <= to + 1e-6);
			report(label, r.stepsPerUpdate.mean, (time) => { const s = r.samples.find((sample) => Math.abs(sample.time - time) < 1e-6); return (s.kineticMj + s.potentialMj - rest) / start; }, (from, to) => window(from, to).reduce((sum, sample) => sum + sample.kineticMj, 0) / window(from, to).length);
		}
		const parameters = explicit.createParameters({}), state = explicit.createState({ fill: 0.5, layout: 'column' }), workspace = explicit.createWorkspace(), samples = [];
		const rest = -parameters.mass * state.n * explicit.G * (explicit.SIZE - (state.n * spacing * spacing) / size / 2);
		const start = explicit.diagnostics(state, parameters, explicit.SCHEDULES.down).energy.potential - rest;
		for (let update = 0; update < seconds * 120; update += 1) {
			explicit.advanceBaseline(state, parameters, workspace, (update + 1) / 120 - state.time, explicit.SCHEDULES.down, { courant: 0.4 });
			state.time = (update + 1) / 120;
			if ((update + 1) % 30 === 0) { const energy = explicit.diagnostics(state, parameters, explicit.SCHEDULES.down).energy; samples.push([state.time, (energy.kinetic + energy.potential - rest + energy.elastic) / start, energy.kinetic * 1000]); }
		}
		const window = (from, to) => samples.filter(([time]) => time > from + 1e-6 && time <= to + 1e-6);
		report('explicit, sound speed 20 m/s', workspace.counters.microsteps / (seconds * 120), (time) => samples.find(([t]) => Math.abs(t - time) < 1e-6)[1], (from, to) => window(from, to).reduce((sum, row) => sum + row[2], 0) / window(from, to).length);
	}
};

const wanted = process.argv.slice(2).filter((argument) => !argument.startsWith('{'));
if (wanted.length === 0 || wanted.some((name) => !(name in sets))) {
	console.log(`usage: node scripts/implicit-pressure/measure.mjs ${Object.keys(sets).join(' | ')}`);
	process.exit(wanted.length === 0 ? 0 : 1);
}
for (const name of wanted) sets[name]();
