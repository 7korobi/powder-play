import type { MpmParticle } from '../reference/solver.js';

export interface SiLiquidsGeometry {
	readonly domainWidthM: number;
	readonly domainHeightM: number;
	/** Reference particle spacing; the packing kernel spans two spacings like the liquid view. */
	readonly particleSpacingM: number;
}

export interface SiLiquidQuantiles {
	readonly minimum: number;
	readonly p01: number;
	readonly p10: number;
	readonly median: number;
	readonly p90: number;
	readonly p99: number;
	readonly maximum: number;
}

export interface SiLiquidSummary {
	readonly particles: number;
	/** Tracked current area over rest area: sum(V0 J) / sum(V0). */
	readonly areaRatio: number;
	readonly determinant: SiLiquidQuantiles;
	/** Heights above the box floor in metres. */
	readonly centroidHeightM: number;
	readonly heightP05M: number;
	readonly heightP95M: number;
	readonly maximumSpeedMPerS: number;
	/** Rest-area-weighted root mean square speed. */
	readonly rmsSpeedMPerS: number;
	/**
	 * Kernel estimate of the actual particle packing, 1 / sum(V0 W), for particles away from
	 * walls and free surfaces. Below 1 means particles sit closer than their tracked J implies.
	 */
	readonly packing: (SiLiquidQuantiles & { readonly samples: number }) | null;
	/** Mean share of same-liquid reference area within the kernel radius (1 = unmixed). */
	readonly purity: number;
}

export interface SiLiquidsSummary {
	readonly liquids: readonly SiLiquidSummary[];
	readonly particles: number;
	readonly areaRatio: number;
	/** Height of a flat column holding the tracked liquid area. */
	readonly columnHeightM: number;
	/** 99th percentile particle height: how far the liquid really reaches. */
	readonly heightP99M: number;
	readonly maximumSpeedMPerS: number;
	readonly rmsSpeedMPerS: number;
	readonly packing: (SiLiquidQuantiles & { readonly samples: number }) | null;
}

function quantiles(values: readonly number[]): SiLiquidQuantiles {
	if (values.length === 0 || values.some((value) => !Number.isFinite(value))) {
		throw new Error('Liquid quantiles require finite samples.');
	}
	const sorted = [...values].sort((first, second) => first - second);
	const at = (fraction: number) =>
		sorted[Math.min(sorted.length - 1, Math.max(0, Math.ceil(fraction * sorted.length) - 1))];
	return {
		minimum: sorted[0],
		p01: at(0.01),
		p10: at(0.1),
		median: at(0.5),
		p90: at(0.9),
		p99: at(0.99),
		maximum: sorted[sorted.length - 1]
	};
}

/**
 * Per-liquid volume, layering and packing diagnostics for one particle readback.
 * `liquidIndices[slot]` names the liquid of each particle in solver slot order.
 */
export function summarizeSiLiquids(
	particles: readonly MpmParticle[],
	liquidIndices: ArrayLike<number>,
	liquidCount: number,
	{ domainWidthM, domainHeightM, particleSpacingM }: SiLiquidsGeometry
): SiLiquidsSummary {
	if (
		particles.length === 0 ||
		particles.length !== liquidIndices.length ||
		!Number.isSafeInteger(liquidCount) ||
		liquidCount < 1 ||
		![domainWidthM, domainHeightM, particleSpacingM].every(
			(value) => Number.isFinite(value) && value > 0
		)
	) {
		throw new RangeError(
			'Liquid diagnostics require particles, one liquid index per particle, and positive geometry.'
		);
	}
	const count = particles.length;
	const kernelRadius = 2 * particleSpacingM;
	const kernelRadiusSquared = kernelRadius * kernelRadius;
	const kernelScale = 4 / (Math.PI * kernelRadiusSquared);
	const x = new Float64Array(count);
	const y = new Float64Array(count);
	const referenceArea = new Float64Array(count);
	const determinant = new Float64Array(count);
	const speed = new Float64Array(count);
	for (let index = 0; index < count; index += 1) {
		const { position, velocity, F, volume } = particles[index];
		const liquid = liquidIndices[index];
		const j = F.m00 * F.m11 - F.m01 * F.m10;
		if (
			!Number.isSafeInteger(liquid) ||
			liquid < 0 ||
			liquid >= liquidCount ||
			volume === undefined ||
			!(volume > 0) ||
			!(j > 0) ||
			![position.x, position.y, velocity.x, velocity.y, j, volume].every(Number.isFinite)
		) {
			throw new Error(`Particle ${index} has a non-finite or non-positive liquid state.`);
		}
		x[index] = position.x;
		y[index] = position.y;
		referenceArea[index] = volume;
		determinant[index] = j;
		speed[index] = Math.hypot(velocity.x, velocity.y);
	}

	// Uniform hash of kernel-radius cells for the neighbour sums.
	const cellsX = Math.max(1, Math.ceil(domainWidthM / kernelRadius));
	const cellsY = Math.max(1, Math.ceil(domainHeightM / kernelRadius));
	const cellOf = (index: number) => {
		const cx = Math.min(cellsX - 1, Math.max(0, Math.floor(x[index] / kernelRadius)));
		const cy = Math.min(cellsY - 1, Math.max(0, Math.floor(y[index] / kernelRadius)));
		return cy * cellsX + cx;
	};
	const cellStarts = new Uint32Array(cellsX * cellsY + 1);
	for (let index = 0; index < count; index += 1) cellStarts[cellOf(index) + 1] += 1;
	for (let cell = 0; cell < cellsX * cellsY; cell += 1) cellStarts[cell + 1] += cellStarts[cell];
	const cursor = cellStarts.slice(0, cellsX * cellsY);
	const sorted = new Uint32Array(count);
	for (let index = 0; index < count; index += 1) sorted[cursor[cellOf(index)]++] = index;

	const packing = new Float64Array(count).fill(Number.NaN);
	const purity = new Float64Array(count);
	for (let index = 0; index < count; index += 1) {
		const cx = Math.min(cellsX - 1, Math.max(0, Math.floor(x[index] / kernelRadius)));
		const cy = Math.min(cellsY - 1, Math.max(0, Math.floor(y[index] / kernelRadius)));
		let density = 0;
		let sameArea = 0;
		let totalArea = 0;
		let sectors = 0;
		for (let ny = Math.max(0, cy - 1); ny <= Math.min(cellsY - 1, cy + 1); ny += 1) {
			for (let nx = Math.max(0, cx - 1); nx <= Math.min(cellsX - 1, cx + 1); nx += 1) {
				const cell = ny * cellsX + nx;
				for (let entry = cellStarts[cell]; entry < cellStarts[cell + 1]; entry += 1) {
					const neighbor = sorted[entry];
					const dx = x[neighbor] - x[index];
					const dy = y[neighbor] - y[index];
					const distanceSquared = dx * dx + dy * dy;
					if (distanceSquared >= kernelRadiusSquared) continue;
					const falloff = 1 - distanceSquared / kernelRadiusSquared;
					density += referenceArea[neighbor] * kernelScale * falloff * falloff * falloff;
					totalArea += referenceArea[neighbor];
					if (liquidIndices[neighbor] === liquidIndices[index]) {
						sameArea += referenceArea[neighbor];
					}
					if (neighbor !== index) {
						// Sectors are centred on the axes and diagonals, where lattice neighbours lie.
						const turn = (Math.atan2(dy, dx) + Math.PI) / (2 * Math.PI);
						sectors |= 1 << (Math.floor(turn * 8 + 0.5) & 7);
					}
				}
			}
		}
		purity[index] = sameArea / totalArea;
		// Truncated kernels at walls and free surfaces would read as dilute; skip those.
		const awayFromWalls =
			x[index] >= kernelRadius &&
			x[index] <= domainWidthM - kernelRadius &&
			y[index] >= kernelRadius &&
			y[index] <= domainHeightM - kernelRadius;
		if (awayFromWalls && sectors === 0xff) packing[index] = 1 / density;
	}

	const packingOf = (values: number[]) =>
		values.length === 0 ? null : { ...quantiles(values), samples: values.length };
	const liquids: SiLiquidSummary[] = [];
	for (let liquid = 0; liquid < liquidCount; liquid += 1) {
		const members: number[] = [];
		for (let index = 0; index < count; index += 1) {
			if (liquidIndices[index] === liquid) members.push(index);
		}
		if (members.length === 0) {
			throw new RangeError(`Liquid ${liquid} has no particles.`);
		}
		let rest = 0;
		let current = 0;
		let heightMoment = 0;
		let purityArea = 0;
		let maximumSpeed = 0;
		let squaredSpeed = 0;
		for (const index of members) {
			rest += referenceArea[index];
			current += referenceArea[index] * determinant[index];
			heightMoment += referenceArea[index] * (domainHeightM - y[index]);
			purityArea += referenceArea[index] * purity[index];
			maximumSpeed = Math.max(maximumSpeed, speed[index]);
			squaredSpeed += referenceArea[index] * speed[index] * speed[index];
		}
		const sortedHeights = members
			.map((index) => domainHeightM - y[index])
			.sort((first, second) => first - second);
		const heightAt = (fraction: number) =>
			sortedHeights[
				Math.min(
					sortedHeights.length - 1,
					Math.max(0, Math.ceil(fraction * sortedHeights.length) - 1)
				)
			];
		liquids.push({
			particles: members.length,
			areaRatio: current / rest,
			determinant: quantiles(members.map((index) => determinant[index])),
			centroidHeightM: heightMoment / rest,
			heightP05M: heightAt(0.05),
			heightP95M: heightAt(0.95),
			maximumSpeedMPerS: maximumSpeed,
			rmsSpeedMPerS: Math.sqrt(squaredSpeed / rest),
			packing: packingOf(
				members.map((index) => packing[index]).filter((value) => !Number.isNaN(value))
			),
			purity: purityArea / rest
		});
	}

	let rest = 0;
	let current = 0;
	let maximumSpeed = 0;
	let squaredSpeed = 0;
	const allHeights: number[] = [];
	for (let index = 0; index < count; index += 1) {
		rest += referenceArea[index];
		current += referenceArea[index] * determinant[index];
		maximumSpeed = Math.max(maximumSpeed, speed[index]);
		squaredSpeed += referenceArea[index] * speed[index] * speed[index];
		allHeights.push(domainHeightM - y[index]);
	}
	return {
		liquids,
		particles: count,
		areaRatio: current / rest,
		columnHeightM: current / domainWidthM,
		heightP99M: quantiles(allHeights).p99,
		maximumSpeedMPerS: maximumSpeed,
		rmsSpeedMPerS: Math.sqrt(squaredSpeed / rest),
		packing: packingOf(Array.from(packing).filter((value) => !Number.isNaN(value)))
	};
}

/** FNV-1a over the float32 bit patterns of positions, velocities and deformation. */
export function hashSiLiquidsState(particles: readonly MpmParticle[]): string {
	const values = new Float32Array(particles.length * 8);
	particles.forEach(({ position, velocity, F }, index) => {
		values.set(
			[position.x, position.y, velocity.x, velocity.y, F.m00, F.m01, F.m10, F.m11],
			index * 8
		);
	});
	const bytes = new Uint8Array(values.buffer);
	let hash = 0x811c9dc5;
	for (const byte of bytes) {
		hash ^= byte;
		hash = Math.imul(hash, 0x01000193) >>> 0;
	}
	return hash.toString(16).padStart(8, '0');
}
