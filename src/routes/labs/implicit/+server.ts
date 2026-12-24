// The page of the implicit-pressure prototype (scripts/implicit-pressure), served by the app as it stands: one HTML
// file with the solver written into it, the same that build-viewer.mjs makes (page.spec.ts holds the two together).
// It is made once, while the app is built. The headers that let its threads share memory are in /_headers, since the
// built page is a static file; the ones here serve `vite dev`.
import solver from '../../../../scripts/implicit-pressure/mac-apic.mjs?raw';
import template from '../../../../scripts/implicit-pressure/viewer.html?raw';

export const prerender = true;

export function GET(): Response {
	// A function as the replacement: the solver's text holds "$" sequences that a string replacement would expand.
	const page = template.replace('/*@@SOLVER@@*/', () => solver.trimEnd());
	return new Response(page, {
		headers: {
			'content-type': 'text/html; charset=utf-8',
			'cross-origin-opener-policy': 'same-origin',
			'cross-origin-embedder-policy': 'require-corp'
		}
	});
}
