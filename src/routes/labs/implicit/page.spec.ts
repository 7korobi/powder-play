import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { GET } from './+server';

describe('the implicit-pressure page in the app', () => {
	it('is the page build-viewer.mjs makes, isolated so that its threads can share memory', async () => {
		const folder = mkdtempSync(join(tmpdir(), 'viewer-'));
		try {
			const built = join(folder, 'viewer.html');
			execFileSync(process.execPath, ['scripts/implicit-pressure/build-viewer.mjs', built]);
			const response = GET();
			expect(await response.text()).toBe(readFileSync(built, 'utf8'));
			expect(response.headers.get('cross-origin-opener-policy')).toBe('same-origin');
			expect(response.headers.get('cross-origin-embedder-policy')).toBe('require-corp');
			// The deployed page is a static file, whose headers come from /_headers.
			expect(readFileSync('_headers', 'utf8')).toContain(
				'/labs/implicit\n  Cross-Origin-Opener-Policy: same-origin\n  Cross-Origin-Embedder-Policy: require-corp\n'
			);
		} finally {
			rmSync(folder, { recursive: true, force: true });
		}
	});
});
