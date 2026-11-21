import { describe, expect, it } from 'vitest';
import type { MpmParticle } from '../reference/solver.js';
import { hashSiLiquidsState, summarizeSiLiquids } from './si-liquids-diagnostics.js';

const SPACING = 0.0025;
const GEOMETRY = { domainWidthM: 0.2, domainHeightM: 0.2, particleSpacingM: SPACING };

/** A regular block of particles filling the box width up to `rows` spacings from the floor. */
function block(rows: number, { determinant = 1, pitch = SPACING } = {}): MpmParticle[] {
	const scale = Math.sqrt(determinant);
	const particles: MpmParticle[] = [];
	for (let row = 0; row < rows; row += 1) {
		for (let column = 0; column < 80; column += 1) {
			particles.push({
				position: { x: (column + 0.5) * pitch, y: 0.2 - (row + 0.5) * pitch },
				velocity: { x: 0, y: 0 },
				C: { m00: 0, m01: 0, m10: 0, m11: 0 },
				F: { m00: scale, m01: 0, m10: 0, m11: scale },
				volume: SPACING ** 2
			});
		}
	}
	return particles;
}

describe('SI liquid diagnostics', () => {
	it('reports rest volume, layer heights and unit packing for a regular lattice', () => {
		const particles = block(40);
		// Lower 20 rows are liquid 1, upper 20 rows liquid 0.
		const liquids = particles.map((_, index) => (index < 20 * 80 ? 1 : 0));
		const summary = summarizeSiLiquids(particles, liquids, 2, GEOMETRY);

		expect(summary.particles).toBe(3200);
		expect(summary.areaRatio).toBeCloseTo(1, 12);
		expect(summary.columnHeightM).toBeCloseTo(0.1, 12);
		expect(summary.liquids[1].centroidHeightM).toBeCloseTo(0.025, 12);
		expect(summary.liquids[0].centroidHeightM).toBeCloseTo(0.075, 12);
		expect(summary.liquids[0].heightP95M).toBeGreaterThan(summary.liquids[1].heightP95M);
		// The kernel sum over a rest-density lattice is one within quadrature error.
		expect(summary.packing?.median).toBeCloseTo(1, 1);
		expect(summary.packing?.samples).toBeGreaterThan(1500);
		// Only particles within a kernel radius of the interface see the other liquid.
		expect(summary.liquids[0].purity).toBeGreaterThan(0.9);
		expect(summary.liquids[0].purity).toBeLessThan(1);
	});

	it('separates tracked compression from crowding the tracked volume does not show', () => {
		const tracked = summarizeSiLiquids(
			block(40, { determinant: 0.9 }),
			new Uint8Array(3200),
			1,
			GEOMETRY
		);
		expect(tracked.areaRatio).toBeCloseTo(0.9, 12);
		expect(tracked.liquids[0].determinant.minimum).toBeCloseTo(0.9, 12);
		expect(tracked.columnHeightM).toBeCloseTo(0.09, 12);

		// Particles packed 10% closer in each direction while J still reads one.
		const crowded = summarizeSiLiquids(
			block(40, { pitch: 0.9 * SPACING }),
			new Uint8Array(3200),
			1,
			GEOMETRY
		);
		expect(crowded.areaRatio).toBeCloseTo(1, 12);
		expect(crowded.packing?.median).toBeCloseTo(0.81, 1);
	});

	it('reads a checkerboard of two liquids as fully mixed', () => {
		const particles = block(40);
		const liquids = particles.map((_, index) => ((index % 80) + Math.floor(index / 80)) % 2);
		const summary = summarizeSiLiquids(particles, liquids, 2, GEOMETRY);

		expect(summary.liquids[0].purity).toBeGreaterThan(0.4);
		expect(summary.liquids[0].purity).toBeLessThan(0.6);
	});

	it('hashes the float32 state and rejects malformed input', () => {
		const particles = block(2);
		const moved = particles.map((particle, index) =>
			index === 0 ? { ...particle, velocity: { x: 1e-6, y: 0 } } : particle
		);

		const speeds = summarizeSiLiquids(
			particles.map((particle, index) => ({
				...particle,
				velocity: { x: index < 80 ? 0.3 : 0, y: index < 80 ? 0.4 : 0 }
			})),
			new Uint8Array(particles.length),
			1,
			GEOMETRY
		);
		expect(speeds.maximumSpeedMPerS).toBeCloseTo(0.5, 12);
		expect(speeds.rmsSpeedMPerS).toBeCloseTo(0.5 / Math.SQRT2, 12);
		expect(speeds.liquids[0].rmsSpeedMPerS).toBeCloseTo(0.5 / Math.SQRT2, 12);
		expect(hashSiLiquidsState(particles)).toMatch(/^[0-9a-f]{8}$/);
		expect(hashSiLiquidsState(particles)).toBe(hashSiLiquidsState(block(2)));
		expect(hashSiLiquidsState(moved)).not.toBe(hashSiLiquidsState(particles));
		expect(() => summarizeSiLiquids(particles, [0], 1, GEOMETRY)).toThrow(RangeError);
		expect(() =>
			summarizeSiLiquids(particles, new Uint8Array(particles.length), 2, GEOMETRY)
		).toThrow(/no particles/);
	});
});
