// Usage: node scripts/split-acoustics/run.mjs '<json>' — runs one scheme on one scenario.
//   {"name":"base","scheme":"baseline","scenario":"rotating"}
//   {"name":"split","scheme":"split","scenario":"rotating"}            (midpoint, det, strain limit 0.15)
//   {"name":"dam","scheme":"split","scenario":"column","layout":"column","fill":0.5}
// Scenarios: down, rotating, shake, column. Results go to $OUT (default: the system temp directory).
import { mkdir, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import * as mpm from './mpm.mjs';

const outDir = process.env.OUT ?? join(tmpdir(), 'powder-play-split-acoustics');
await mkdir(outDir, { recursive: true });

const options = JSON.parse(process.argv[2] ?? '{}');
const {
	name = 'run', scheme = 'baseline', scenario = 'rotating', layout = 'pool', fill = 0.7, seconds = 4,
	sample = 0.25, soundSpeed = 20, spacing = 0.0025, macroHz = 120, quiet = false, maxWall = 200, ...schemeOptions
} = options;
const parameters = mpm.createParameters({ soundSpeed, spacing });
const state = mpm.createState({ fill, layout, spacing });
const ws = mpm.createWorkspace();
const gravity = mpm.SCHEDULES[scenario === 'column' ? 'down' : scenario];
const macroDt = 1 / macroHz;
const samples = [mpm.diagnostics(state, parameters, gravity)];
const perMacro = [];
const started = performance.now();
let nextSample = sample;
let failed = null;
const macros = Math.round(seconds * macroHz);
try {
	for (let macro = 0; macro < macros; macro += 1) {
		const before = { ...ws.counters };
		const target = (macro + 1) * macroDt;
		if (scheme === 'baseline') mpm.advanceBaseline(state, parameters, ws, target - state.time, gravity, schemeOptions);
		else mpm.advanceSplit(state, parameters, ws, target - state.time, gravity, { maxOuter: macroDt, ...schemeOptions });
		state.time = target;
		perMacro.push([ws.counters.microsteps - before.microsteps, ws.counters.outerSteps - before.outerSteps, ws.counters.innerSteps - before.innerSteps]);
		for (let p = 0; p < state.n; p += 1) {
			if (!Number.isFinite(state.x[p]) || !Number.isFinite(state.vx[p]) || !Number.isFinite(state.J[p])) throw new Error(`non-finite particle ${p} at t=${state.time.toFixed(4)}`);
		}
		if ((performance.now() - started) / 1000 > maxWall) throw new Error(`wall limit at t=${state.time.toFixed(4)} (last macro: ${perMacro[perMacro.length - 1].join('/')})`);
		if (state.time >= nextSample - 1e-9) {
			samples.push(mpm.diagnostics(state, parameters, gravity));
			nextSample += sample;
		}
	}
} catch (error) {
	failed = String(error.message);
}
const wallSeconds = (performance.now() - started) / 1000;
const column = (index) => perMacro.map((row) => row[index]).sort((a, b) => a - b);
const stats = (values) => ({ median: values[Math.floor(values.length / 2)], p95: values[Math.floor(values.length * 0.95)], max: values[values.length - 1], total: values.reduce((sum, value) => sum + value, 0) });
const result = {
	name, scheme, scenario, layout, fill, seconds, soundSpeed, particles: state.n, options: schemeOptions, failed, wallSeconds,
	perMacro: { microsteps: stats(column(0)), outerSteps: stats(column(1)), innerSteps: stats(column(2)) },
	samples
};
await writeFile(join(outDir, `${name}.json`), JSON.stringify(result));
if (!quiet) {
	const f = (value, digits = 4) => Number(value).toFixed(digits);
	console.log(`# ${name}: ${scheme} ${scenario} ${state.n} particles, ${failed ? `FAILED ${failed}` : 'ok'}, wall ${wallSeconds.toFixed(1)} s, per macro micro ${result.perMacro.microsteps.median}/${result.perMacro.microsteps.p95}/${result.perMacro.microsteps.max} outer ${result.perMacro.outerSteps.median}/${result.perMacro.outerSteps.p95}/${result.perMacro.outerSteps.max} inner ${result.perMacro.innerSteps.median}/${result.perMacro.innerSteps.p95}/${result.perMacro.innerSteps.max}`);
	for (const s of samples) {
		console.log(`  t=${f(s.time, 2)} vol ${f(s.volumeRatio, 5)} J[${f(s.J.min)} ${f(s.J.p01)} ${f(s.J.median)} ${f(s.J.p99)} ${f(s.J.max)}] c=(${f(s.centroid.x * 1000, 1)},${f(s.centroid.height * 1000, 1)})mm h95 ${f(s.height.p95 * 1000, 1)} h99 ${f(s.height.p99 * 1000, 1)} v ${f(s.speed.max, 3)}/${f(s.speed.rms, 3)} E ${f(s.energy.kinetic * 1000, 3)}/${f(s.energy.total * 1000, 3)}mJ nn ${f(s.nearest.p10, 2)}/${f(s.nearest.median, 2)}/${f(s.nearest.p90, 2)}`);
	}
}
