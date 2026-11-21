import { describe, expect, it } from 'vitest';
import { MPM_SI_BOX_DOMAIN } from '../si-domain.js';
import {
	createSiFluidScene,
	SI_FLUID_EFFECTIVE_SOUND_SPEED_M_PER_S,
	SI_FLUID_FILL_HEIGHT_M,
	SI_FLUID_GRID,
	SI_FLUID_LATTICE_JITTER,
	SI_FLUID_PARTICLE_SPACING_M,
	SI_FLUID_WALL_BOUNDARY_CELLS,
	SI_FLUID_WALL_FRICTION,
	SI_TAIT_WATER_PARAMETERS
} from './si-fluid.js';

describe('SI Tait water scene', () => {
	it('fills a 200 mm closed-box test region with evenly spaced particles', () => {
		const { particles, config } = createSiFluidScene(1, { latticeJitter: 0 });

		expect(config.grid).toEqual(SI_FLUID_GRID);
		expect(config.grid.cellsX * config.grid.cellSize).toBe(
			MPM_SI_BOX_DOMAIN.innerWidthM
		);
		expect(config.grid.cellsY * config.grid.cellSize).toBe(
			MPM_SI_BOX_DOMAIN.innerHeightM
		);
		expect(particles).toHaveLength(80 * 20);
		expect(particles[0].position).toEqual({
			x: SI_FLUID_PARTICLE_SPACING_M / 2,
			y:
				MPM_SI_BOX_DOMAIN.innerHeightM -
				SI_FLUID_FILL_HEIGHT_M +
				SI_FLUID_PARTICLE_SPACING_M / 2
		});
		expect(particles.at(-1)?.position.y).toBeLessThan(
			MPM_SI_BOX_DOMAIN.innerHeightM
		);
		expect(particles.at(-1)?.position.x).toBeLessThan(
			MPM_SI_BOX_DOMAIN.innerWidthM
		);
	});

	it('uses the 20 mm extrusion depth and labels the relaxed sound-speed profile', () => {
		const { config } = createSiFluidScene();
		const material = config.material;

		expect(MPM_SI_BOX_DOMAIN.extrusionDepthM).toBe(0.02);
		expect(material.model).toBe('water');
		if (material.model !== 'water') throw new Error('Expected a water material.');
		expect(material.equationOfState).toEqual({ model: 'tait', exponent: 7.15 });
		expect(material.density).toBeCloseTo(
			SI_TAIT_WATER_PARAMETERS.referenceDensityKgPerM3 *
				MPM_SI_BOX_DOMAIN.extrusionDepthM
		);
		expect(material.lambda).toBeCloseTo(
			SI_TAIT_WATER_PARAMETERS.pressureCoefficientPa *
				MPM_SI_BOX_DOMAIN.extrusionDepthM
		);
		expect(SI_FLUID_EFFECTIVE_SOUND_SPEED_M_PER_S).toBe(20);
		expect(config.wallFriction).toBe(SI_FLUID_WALL_FRICTION);
		expect(config.wallBoundaryCells).toBe(SI_FLUID_WALL_BOUNDARY_CELLS);
		expect(SI_FLUID_WALL_BOUNDARY_CELLS).toBe(1);
	});

	it('refines the particle lattice while preserving total mass and area', () => {
		const coarse = createSiFluidScene(1, { latticeJitter: 0 });
		const fine = createSiFluidScene(2, { latticeJitter: 0 });
		const totalArea = (scene: ReturnType<typeof createSiFluidScene>) =>
			scene.particles.reduce((sum, particle) => sum + (particle.volume ?? 0), 0);

		expect(fine.particles).toHaveLength(4 * coarse.particles.length);
		expect(totalArea(fine)).toBeCloseTo(totalArea(coarse), 12);
		expect(fine.config.particleMass * fine.particles.length).toBeCloseTo(
			coarse.config.particleMass * coarse.particles.length,
			12
		);
		expect(fine.config.particleMarkerReferenceArea).toBeCloseTo(
			(coarse.config.particleMarkerReferenceArea ?? 0) / 4,
			15
		);
		expect(fine.particles[0].position.x).toBeCloseTo(SI_FLUID_PARTICLE_SPACING_M / 4, 15);
		expect(fine.particles[1].position.x - fine.particles[0].position.x).toBeCloseTo(
			SI_FLUID_PARTICLE_SPACING_M / 2,
			15
		);
		expect(() => createSiFluidScene(3 as 2)).toThrow('SI particle refinement');
	});

	it('jitters the seeding deterministically within each lattice cell', () => {
		const lattice = createSiFluidScene(2, { latticeJitter: 0 });
		const jittered = createSiFluidScene(2);
		const again = createSiFluidScene(2);
		const spacing = SI_FLUID_PARTICLE_SPACING_M / 2;

		expect(jittered.particles.map((particle) => particle.position)).toEqual(
			again.particles.map((particle) => particle.position)
		);
		let moved = 0;
		jittered.particles.forEach((particle, index) => {
			const reference = lattice.particles[index].position;
			const dx = Math.abs(particle.position.x - reference.x);
			const dy = Math.abs(particle.position.y - reference.y);
			expect(dx).toBeLessThanOrEqual(SI_FLUID_LATTICE_JITTER * spacing + 1e-15);
			expect(dy).toBeLessThanOrEqual(SI_FLUID_LATTICE_JITTER * spacing + 1e-15);
			if (dx > 0 || dy > 0) moved += 1;
		});
		expect(moved).toBe(jittered.particles.length);
		expect(() => createSiFluidScene(1, { latticeJitter: 0.5 })).toThrow('lattice jitter');
	});
});
