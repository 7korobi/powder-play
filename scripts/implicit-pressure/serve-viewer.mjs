// Serves the built page (dist/viewer.html) with the two headers that let a page share memory between
// threads (cross-origin isolation), so that the prototype's helper threads can run (ledger record 22).
// A file opened from disk and a published artifact do not get those headers: there the page computes
// on one thread, as before.
//
//   node scripts/implicit-pressure/build-viewer.mjs && node scripts/implicit-pressure/serve-viewer.mjs [port]
//
//   this computer:     http://localhost:8722/
//   a phone over USB:  adb reverse tcp:8722 tcp:8722     then http://localhost:8722/ in the phone's Chrome
//
// The server answers this computer only (127.0.0.1); `adb reverse` makes the phone's localhost reach it.
// Shared memory needs a secure context, which localhost is and an address on the local network is not.
// `?helpers=2` asks the page for that many helper threads (0 to 3) instead of its own choice.
import { existsSync, readFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const page = join(dirname(fileURLToPath(import.meta.url)), 'dist', 'viewer.html');
if (!existsSync(page)) throw new Error(`${page} is missing: run build-viewer.mjs first.`);
const port = Number(process.argv[2] ?? 8722);

createServer((request, response) => {
	const path = new URL(request.url, 'http://localhost').pathname;
	if (path !== '/' && path !== '/viewer.html') { response.writeHead(404, { 'content-type': 'text/plain' }); response.end('not found'); return; }
	// Read at every request, so a rebuilt page shows on reload.
	response.writeHead(200, {
		'content-type': 'text/html; charset=utf-8',
		'cross-origin-opener-policy': 'same-origin',
		// `credentialless` and not `require-corp`: the page's fonts come from another site, which the
		// stricter policy would keep out. Chrome and Firefox know it; Safari does not and stays on one thread.
		'cross-origin-embedder-policy': 'credentialless',
		'cache-control': 'no-store'
	});
	response.end(readFileSync(page));
}).listen(port, '127.0.0.1', () => {
	console.log(`http://localhost:${port}/   (${page})`);
	console.log(`phone over USB: adb reverse tcp:${port} tcp:${port}   then open the same address on the phone`);
});
