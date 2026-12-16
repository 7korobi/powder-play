// Usage: node scripts/split-acoustics/summarize.mjs <name>... — step counts and end state of results from run.mjs.
import { readFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const outDir = process.env.OUT ?? join(tmpdir(), 'powder-play-split-acoustics');
const f = (value, digits = 4) => Number(value).toFixed(digits);
for (const name of process.argv.slice(2)) {
	let r;
	try { r = JSON.parse(await readFile(join(outDir, `${name}.json`), 'utf8')); } catch { console.log(`${name}: (missing)`); continue; }
	const s = r.samples;
	const minJ = Math.min(...s.map((x) => x.J.min)), maxJ = Math.max(...s.map((x) => x.J.max));
	const p01 = Math.min(...s.map((x) => x.J.p01)), p99 = Math.max(...s.map((x) => x.J.p99));
	const vol = [Math.min(...s.map((x) => x.volumeRatio)), Math.max(...s.map((x) => x.volumeRatio))];
	const last = s[s.length - 1];
	const tail = s.filter((x) => x.time >= r.seconds - 0.5 - 1e-9);
	const mean = (pick) => tail.reduce((sum, x) => sum + pick(x), 0) / tail.length;
	console.log(`${name.padEnd(22)} ${r.failed ? 'FAILED ' + r.failed : 'ok'} wall ${f(r.wallSeconds, 0)}s micro ${r.perMacro.microsteps.median}/${r.perMacro.microsteps.p95}/${r.perMacro.microsteps.max} outer ${r.perMacro.outerSteps.median}/${r.perMacro.outerSteps.p95}/${r.perMacro.outerSteps.max} (total ${r.perMacro.outerSteps.total}) inner ${r.perMacro.innerSteps.median}/${r.perMacro.innerSteps.p95}/${r.perMacro.innerSteps.max}`);
	console.log(`    vol ${f(vol[0], 5)}..${f(vol[1], 5)} J min ${f(minJ)} p01 ${f(p01)} p99 ${f(p99)} max ${f(maxJ)} | last 0.5s: cy ${f(mean((x) => x.centroid.height * 1000), 2)}mm h95 ${f(mean((x) => x.height.p95 * 1000), 1)} h99 ${f(mean((x) => x.height.p99 * 1000), 1)} dens ${f(mean((x) => x.density?.p10 ?? NaN), 2)}/${f(mean((x) => x.density?.middle ?? x.density?.median ?? NaN), 3)}/${f(mean((x) => x.density?.p90 ?? NaN), 2)} env ${f(mean((x) => x.envelopeRatio ?? NaN), 3)} vrms ${f(last.speed.rms, 3)} E ${f(last.energy.total * 1000, 1)}mJ`);
	if (process.env.TRACE) {
		const every = Number(process.env.TRACE);
		console.log('    ' + s.filter((_, i) => i % every === 0).map((x) => `t${f(x.time, 2)}:(${f(x.centroid.x * 1000, 0)},${f(x.centroid.height * 1000, 0)}) ke${f(x.energy.kinetic * 1000, 0)}`).join(' '));
	}
}
