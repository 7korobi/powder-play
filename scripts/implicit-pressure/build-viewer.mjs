// Builds the page that shows the implicit-pressure prototype: viewer.html with mac-apic.mjs written
// into it, as one file that opens from disk (double-click) or can be published as it is.
//
//   node scripts/implicit-pressure/build-viewer.mjs [output file]
//   default output: scripts/implicit-pressure/dist/viewer.html (kept on this machine, not in the repository)
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const marker = '/*@@SOLVER@@*/';
const template = readFileSync(join(here, 'viewer.html'), 'utf8');
const solver = readFileSync(join(here, 'mac-apic.mjs'), 'utf8');
if (template.split(marker).length !== 2) throw new Error(`viewer.html must hold ${marker} exactly once.`);
// The solver's text becomes the content of a script element, which these two sequences would end or escape.
if (/<\/script|<!--/i.test(solver)) throw new Error('mac-apic.mjs holds "</script" or "<!--", which cannot be written into a script element.');

const output = resolve(process.argv[2] ?? join(here, 'dist', 'viewer.html'));
mkdirSync(dirname(output), { recursive: true });
const ignore = join(here, 'dist', '.gitignore');
if (dirname(output) === join(here, 'dist') && !existsSync(ignore)) {
	writeFileSync(ignore, '# Output of build-viewer.mjs: kept on this machine, not in the repository.\n*\n!.gitignore\n');
}
// A function as the replacement: the solver's text holds "$" sequences that a string replacement would expand.
writeFileSync(output, template.replace(marker, () => solver.trimEnd()));
console.log(`${output} (${(readFileSync(output).length / 1024).toFixed(0)} KB)`);
