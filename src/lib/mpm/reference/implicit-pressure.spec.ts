import { describe, expect, it } from 'vitest';
import { createSimulation } from './implicit-pressure';

// The acceptance of M6 (docs/ROADMAP-MLS-MPM-MATERIALS.md, T15 of the tuning plan): every pressure solve ends within a
// relative residual of 1e-4, the liquid keeps its area within 2%, and a solve that did not converge is told apart.

const G = 9.81;
const down = (): [number, number] => [0, -G];
/** Shaken sideways for `seconds`, then calm. */
const shake = (g: number, hz: number, seconds: number) => (time: number): [number, number] => [
	time < seconds ? g * G * Math.sin(2 * Math.PI * hz * time) : 0,
	-G
];

const scenes = [
	{ name: 'three liquids at rest', options: { liquids: ['oil', 'water', 'syrup'], arrangement: 'layered', fill: 0.7 }, seconds: 2, pull: down },
	{ name: 'a water column that collapses', options: { liquids: ['water'], scenario: 'column' }, seconds: 6, pull: down },
	{ name: 'a shake, then calm', options: { arrangement: 'layered', fill: 0.7 }, seconds: 8, pull: shake(0.5, 2, 3) },
	{ name: 'a hard shake, then calm', options: { arrangement: 'columns', fill: 0.7 }, seconds: 8, pull: shake(2, 0.8, 3) },
	{ name: 'a round box shaken, then calm', options: { shape: 'circle' as const, fill: 0.7 }, seconds: 8, pull: shake(0.5, 2, 3) }
];

describe('implicit-pressure reference solver (M6)', () => {
	it.each(scenes)(
		'$name: every solve converges and the area stays within 2%',
		({ options, seconds, pull }) => {
			const simulation = createSimulation(options);
			const before = simulation.diagnostics().envelope;
			for (let update = 0; update < seconds * 120; update += 1) simulation.update(pull);
			expect(simulation.stats.unconverged).toBe(0);
			expect(simulation.stats.worstResidual).toBeLessThanOrEqual(1e-4);
			expect(Math.abs(simulation.diagnostics().envelope / before - 1)).toBeLessThanOrEqual(0.02);
		},
		60_000
	);

	it('tells a solve that stopped short of the tolerance', () => {
		const simulation = createSimulation({ liquids: ['water'], scenario: 'column', maxIterations: 2 });
		for (let update = 0; update < 30; update += 1) simulation.update(down);
		expect(simulation.stats.unconverged).toBeGreaterThan(0);
		expect(simulation.stats.worstResidual).toBeGreaterThan(simulation.options.tolerance);
		expect(simulation.state.x.subarray(0, simulation.state.n).every(Number.isFinite)).toBe(true);
	});
});
