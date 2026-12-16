// Compares two versions of the prototype: do they compute the same thing, and how fast is each?
// Run it after every change that is meant to make mac-apic.mjs faster without changing its results.
//
//   node scripts/implicit-pressure/compare-solvers.mjs [same | time | all] [reference module] [candidate module]
//
// The reference defaults to reference/mac-apic.record16.mjs, the prototype exactly as it produced the
// numbers of ledger records 15 and 16; the candidate to mac-apic.mjs.
//
//   same   Both start from the same scene and take the same updates. The largest distance between
//          their particles is printed after 1, 2, 5, 10, 30 and 120 updates, with the solver's counters.
//          A change of rounding shows as about 1e-16 m after the first update and grows from there,
//          because the flow is chaotic; a change of logic shows at once, many orders larger.
//   time   Mean compute time of a 1/120 s update while three liquids are shaken (and while they only
//          settle), each version in turn, best of three. Every run makes a new simulation in this one
//          process, as a page does when its scene changes: versions from before record 17 run every
//          simulation after their first 10 to 20% slower, and that is the speed measured here.
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const what = ['same', 'time', 'all'].includes(process.argv[2]) ? process.argv[2] : 'all';
const paths = process.argv.slice(['same', 'time', 'all'].includes(process.argv[2]) ? 3 : 2);
const referencePath = resolve(paths[0] ?? join(here, 'reference', 'mac-apic.record16.mjs'));
const candidatePath = resolve(paths[1] ?? join(here, 'mac-apic.mjs'));
const reference = (await import(pathToFileURL(referencePath).href)).createSimulation;
const candidate = (await import(pathToFileURL(candidatePath).href)).createSimulation;
const G = 9.81;
const shake = (g, hz) => { const pull = [0, -G]; return (time) => { pull[0] = g * G * Math.sin(2 * Math.PI * hz * time); return pull; }; };
console.log(`reference ${referencePath}\ncandidate ${candidatePath}`);
let different = false;

if (what !== 'time') {
	const cases = [
		['at rest, layered', { arrangement: 'layered' }, shake(0, 1)],
		['columns settling', { arrangement: 'columns' }, shake(0, 1)],
		['inverted', { arrangement: 'inverted' }, shake(0, 1)],
		['shake 2 g 0.8 Hz', { arrangement: 'columns' }, shake(2, 0.8)],
		['water only, shake', { liquids: ['water'], arrangement: 'layered' }, shake(0.5, 2)],
		['single solve, shake', { arrangement: 'columns', releaseRounds: 0 }, shake(2, 0.8)],
		['no slip, shake', { arrangement: 'columns', driftSeconds: 0 }, shake(2, 0.8)]
	];
	console.log('# largest distance between the two versions\' particles, in metres, after so many updates');
	for (const [name, options, gravity] of cases) {
		const a = reference(options), b = candidate(options);
		const marks = [1, 2, 5, 10, 30, 120], out = [];
		let first = 0;
		for (let update = 1; update <= 120; update += 1) {
			const stepsA = a.update(gravity), stepsB = b.update(gravity);
			if (!marks.includes(update)) continue;
			let worst = 0;
			for (let p = 0; p < a.state.n; p += 1) worst = Math.max(worst, Math.abs(a.state.x[p] - b.state.x[p]), Math.abs(a.state.y[p] - b.state.y[p]));
			if (update === 1) first = worst;
			out.push(`${update}: ${worst.toExponential(1)}${stepsA === stepsB ? '' : ` (steps ${stepsA}/${stepsB})`}`);
		}
		// 1e-12 m is a ten-millionth of what a particle moves in one update at 1 mm/s.
		const verdict = first === 0 ? 'identical' : first < 1e-12 ? 'rounding' : 'DIFFERENT';
		if (verdict === 'DIFFERENT') different = true;
		console.log(`${name.padEnd(20)} ${verdict.padEnd(9)} ${out.join('  ')} | iterations ${a.stats.iterations}/${b.stats.iterations}, solves ${a.stats.solves}/${b.stats.solves}`);
	}
}

if (what !== 'same') {
	const seconds = 8;
	const workloads = [
		['columns settling', shake(0, 1)],
		['shake 0.5 g 2 Hz', shake(0.5, 2)],
		['shake 2 g 0.8 Hz', shake(2, 0.8)],
		['shake 2 g 2 Hz', shake(2, 2)]
	];
	const measure = (make, gravity) => {
		const simulation = make({ arrangement: 'columns' });
		for (let update = 0; update < 60; update += 1) simulation.update(gravity);   // let the engine compile
		const before = { ...simulation.stats };
		let total = 0, updates = 0;
		while (simulation.time < seconds + 0.5 - 1e-9) { const started = performance.now(); simulation.update(gravity); total += performance.now() - started; updates += 1; }
		const steps = simulation.stats.steps - before.steps;
		return { ms: total / updates, steps: steps / updates, iterations: (simulation.stats.iterations - before.iterations) / steps, solves: (simulation.stats.solves - before.solves) / steps };
	};
	const f = (value, digits = 2) => value.toFixed(digits);
	console.log(`# mean compute time of an update over ${seconds} s (best of 3); 8.33 ms is real time`);
	for (const [name, gravity] of workloads) {
		let a = null, b = null;
		for (let repeat = 0; repeat < 3; repeat += 1) {
			const one = measure(reference, gravity), other = measure(candidate, gravity);
			if (!a || one.ms < a.ms) a = one;
			if (!b || other.ms < b.ms) b = other;
		}
		console.log(`${name.padEnd(20)} ${f(a.ms)} ms (x${f(8.3333 / a.ms)}) -> ${f(b.ms)} ms (x${f(8.3333 / b.ms)})  ${b.ms < a.ms ? '-' : '+'}${f(100 * Math.abs(1 - b.ms / a.ms), 0)}% | steps ${f(a.steps)} -> ${f(b.steps)} | CG ${f(a.iterations, 1)} in ${f(a.solves)} solves -> ${f(b.iterations, 1)} in ${f(b.solves)}`);
	}
}
process.exit(different ? 1 : 0);
