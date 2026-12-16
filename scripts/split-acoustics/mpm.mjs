// CPU prototype for the 2026-12-02 ledger record: explicit Tait MLS-MPM (the kernel's water path, one
// liquid, no viscosity, none of the liquid corrections) and variants in which the particles are handled
// only a few times per macrostep while the grid alone takes the acoustic steps. Double precision.
//
// - advanceBaseline: the explicit reference (one particle pass per acoustic step).
// - advanceSplit -> tangentOuterStep: transfer weights frozen for one particle step, pressure
//   linearized about its start (stiffness assembled from the particles). This is the variant that
//   reproduced the reference. It needs `advect: 'midpoint'` with `jUpdate: 'det'` (the defaults) and a
//   limit on the strain per particle step; with `jUpdate: 'exp'` the liquid shrinks.
//   `stiffness: 'lattice'` replaces the assembled stiffness by fixed points every half cell: noisier, no gain.
// - advanceSplit with `variant: 'closure'` -> splitOuterStep: one pressure unknown per grid node.
//   Failed: it does not hold a liquid at rest (kept for the record).
export const CELLS = 40;
export const H = 0.005;
export const NW = CELLS + 3; // nodes per axis; node n in [-1, CELLS + 1] is stored at n + 1
export const NODES = NW * NW;
export const SIZE = CELLS * H;
export const RHO0 = 998.2;
export const GAMMA = 7.15;
export const G = 9.80665;
const D = 4 / (H * H);
const LATTICE = 2 * NW; // fixed quadrature points every H / 2; point a sits at node coordinate a / 2 - 1
const MIN_J = 0.5;
const MAX_J = 2;

export function createParameters({ soundSpeed = 20, spacing = 0.0025 } = {}) {
	const area = spacing * spacing;
	return {
		soundSpeed,
		spacing,
		volume: area,
		mass: RHO0 * area,
		tait: (RHO0 * soundSpeed * soundSpeed) / GAMMA
	};
}

/** `pool` fills the width up to `fill`; `column` stands the same particles on the left half. */
export function createState({ fill = 0.7, layout = 'pool', spacing = 0.0025, jitter = 0.25 } = {}) {
	const columns = Math.floor((layout === 'column' ? SIZE / 2 : SIZE) / spacing);
	const rows = Math.floor((fill * SIZE) / spacing);
	const n = columns * rows;
	const state = {
		n,
		x: new Float64Array(n),
		y: new Float64Array(n),
		vx: new Float64Array(n),
		vy: new Float64Array(n),
		c00: new Float64Array(n),
		c01: new Float64Array(n),
		c10: new Float64Array(n),
		c11: new Float64Array(n),
		J: new Float64Array(n).fill(1),
		time: 0
	};
	let seed = 0x2468ace1;
	const offset = () => {
		seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
		return jitter * (2 * (seed / 4294967296) - 1);
	};
	let p = 0;
	for (let row = 0; row < rows; row += 1) {
		for (let column = 0; column < columns; column += 1) {
			state.x[p] = (column + 0.5 + offset()) * spacing;
			state.y[p] = SIZE - rows * spacing + (row + 0.5 + offset()) * spacing;
			p += 1;
		}
	}
	return state;
}

export function createWorkspace() {
	return {
		mass: new Float64Array(NODES),
		momx: new Float64Array(NODES),
		momy: new Float64Array(NODES),
		vol: new Float64Array(NODES),
		gvx: new Float64Array(NODES),
		gvy: new Float64Array(NODES),
		// Split scheme only.
		ref: new Float64Array(NODES),
		nodeJ: new Float64Array(NODES),
		nodeJ0: new Float64Array(NODES),
		tau: new Float64Array(NODES),
		tau0: new Float64Array(NODES),
		f0x: new Float64Array(NODES),
		f0y: new Float64Array(NODES),
		barx: new Float64Array(NODES),
		bary: new Float64Array(NODES),
		A: new Float64Array(NODES * 50),
		K: new Float64Array(NODES * 100),
		latticeStiffness: new Float64Array(LATTICE * LATTICE),
		latticeMass: new Float64Array(LATTICE * LATTICE),
		latticeNodeMass: new Float64Array(NODES),
		accx: new Float64Array(NODES),
		accy: new Float64Array(NODES),
		filter: new Float64Array(NODES * 25),
		sx: new Float64Array(NODES),
		sy: new Float64Array(NODES),
		nextx: new Float64Array(NODES),
		nexty: new Float64Array(NODES),
		cellRef: new Float64Array(NODES),
		cellJ: new Float64Array(NODES),
		cellJ0: new Float64Array(NODES),
		cellTau: new Float64Array(NODES),
		counters: { microsteps: 0, outerSteps: 0, innerSteps: 0 }
	};
}

function waveSpeed(parameters, J) {
	return parameters.soundSpeed * Math.pow(J, -(GAMMA - 1) / 2);
}

function kirchhoff(parameters, J) {
	return -J * parameters.tait * (Math.pow(1 / J, GAMMA) - 1);
}

/** Largest particle speed and wave speed, as the kernel's CFL readback reports them. */
export function speedBounds(state, parameters) {
	let speed = 0;
	let wave = 0;
	for (let p = 0; p < state.n; p += 1) {
		const v = Math.hypot(state.vx[p], state.vy[p]);
		if (v > speed) speed = v;
		const c = waveSpeed(parameters, state.J[p]);
		if (c > wave) wave = c;
	}
	return { speed, wave };
}

function applyWalls(ws) {
	const { gvx, gvy } = ws;
	for (let ny = 0; ny < NW; ny += 1) {
		for (let nx = 0; nx < NW; nx += 1) {
			const i = ny * NW + nx;
			// One-sided free-slip walls on the nodes at and beyond the box faces.
			if ((nx - 1 <= 0 && gvx[i] < 0) || (nx - 1 >= CELLS && gvx[i] > 0)) gvx[i] = 0;
			if ((ny - 1 <= 0 && gvy[i] < 0) || (ny - 1 >= CELLS && gvy[i] > 0)) gvy[i] = 0;
		}
	}
}

function confine(state, p) {
	if (state.x[p] < 0) { state.x[p] = 0; state.vx[p] = 0; } else if (state.x[p] > SIZE) { state.x[p] = SIZE; state.vx[p] = 0; }
	if (state.y[p] < 0) { state.y[p] = 0; state.vy[p] = 0; } else if (state.y[p] > SIZE) { state.y[p] = SIZE; state.vy[p] = 0; }
}

/** One explicit microstep, as the reference solver and the WGSL kernel do it for water. */
export function baselineMicrostep(state, parameters, ws, dt, gx, gy, { buoyancy = true } = {}) {
	const { n, x, y, vx, vy, c00, c01, c10, c11, J } = state;
	const { mass, momx, momy, vol, gvx, gvy } = ws;
	const m = parameters.mass;
	const V0 = parameters.volume;
	mass.fill(0); momx.fill(0); momy.fill(0); vol.fill(0);
	const stressScale = -dt * V0 * D;
	for (let p = 0; p < n; p += 1) {
		const gxp = x[p] / H, gyp = y[p] / H;
		const bx = Math.floor(gxp - 0.5), by = Math.floor(gyp - 0.5);
		const fx = gxp - bx, fy = gyp - by;
		const wx0 = 0.5 * (1.5 - fx) ** 2, wx1 = 0.75 - (fx - 1) ** 2, wx2 = 0.5 * (fx - 0.5) ** 2;
		const wy0 = 0.5 * (1.5 - fy) ** 2, wy1 = 0.75 - (fy - 1) ** 2, wy2 = 0.5 * (fy - 0.5) ** 2;
		const Jp = J[p];
		const stress = stressScale * kirchhoff(parameters, Jp);
		const a00 = m * c00[p] + stress, a01 = m * c01[p], a10 = m * c10[p], a11 = m * c11[p] + stress;
		const mvx = m * vx[p], mvy = m * vy[p], volume = V0 * Jp;
		for (let oy = 0; oy < 3; oy += 1) {
			const wy = oy === 0 ? wy0 : oy === 1 ? wy1 : wy2;
			const dy = (oy - fy) * H;
			const row = (by + oy + 1) * NW + bx + 1;
			for (let ox = 0; ox < 3; ox += 1) {
				const w = (ox === 0 ? wx0 : ox === 1 ? wx1 : wx2) * wy;
				const dx = (ox - fx) * H;
				const i = row + ox;
				mass[i] += w * m;
				momx[i] += w * (mvx + a00 * dx + a01 * dy);
				momy[i] += w * (mvy + a10 * dx + a11 * dy);
				vol[i] += w * volume;
			}
		}
	}
	for (let i = 0; i < NODES; i += 1) {
		if (mass[i] > 0) {
			gvx[i] = momx[i] / mass[i] + dt * gx;
			gvy[i] = momy[i] / mass[i] + dt * gy;
		} else {
			gvx[i] = 0; gvy[i] = 0;
		}
	}
	applyWalls(ws);
	for (let p = 0; p < n; p += 1) {
		const gxp = x[p] / H, gyp = y[p] / H;
		const bx = Math.floor(gxp - 0.5), by = Math.floor(gyp - 0.5);
		const fx = gxp - bx, fy = gyp - by;
		const wx0 = 0.5 * (1.5 - fx) ** 2, wx1 = 0.75 - (fx - 1) ** 2, wx2 = 0.5 * (fx - 0.5) ** 2;
		const wy0 = 0.5 * (1.5 - fy) ** 2, wy1 = 0.75 - (fy - 1) ** 2, wy2 = 0.5 * (fy - 0.5) ** 2;
		let ux = 0, uy = 0, b00 = 0, b01 = 0, b10 = 0, b11 = 0, localMass = 0, localVolume = 0;
		for (let oy = 0; oy < 3; oy += 1) {
			const wy = oy === 0 ? wy0 : oy === 1 ? wy1 : wy2;
			const dy = (oy - fy) * H;
			const row = (by + oy + 1) * NW + bx + 1;
			for (let ox = 0; ox < 3; ox += 1) {
				const w = (ox === 0 ? wx0 : ox === 1 ? wx1 : wx2) * wy;
				const dx = (ox - fx) * H;
				const i = row + ox;
				ux += w * gvx[i]; uy += w * gvy[i];
				b00 += w * gvx[i] * dx; b01 += w * gvx[i] * dy;
				b10 += w * gvy[i] * dx; b11 += w * gvy[i] * dy;
				localMass += w * mass[i]; localVolume += w * vol[i];
			}
		}
		if (buoyancy) {
			const particleDensity = m / (V0 * J[p]);
			const relative = (particleDensity - localMass / localVolume) / particleDensity;
			ux += dt * gx * relative; uy += dt * gy * relative;
		}
		const n00 = b00 * D, n01 = b01 * D, n10 = b10 * D, n11 = b11 * D;
		const next = J[p] * ((1 + dt * n00) * (1 + dt * n11) - dt * n01 * dt * n10);
		J[p] = Math.min(MAX_J, Math.max(MIN_J, next));
		c00[p] = n00; c01[p] = n01; c10[p] = n10; c11[p] = n11;
		vx[p] = ux; vy[p] = uy;
		x[p] += dt * ux; y[p] += dt * uy;
		confine(state, p);
	}
	ws.counters.microsteps += 1;
}

/** Advance by `duration` with the acoustic CFL limiting every particle step. */
export function advanceBaseline(state, parameters, ws, duration, gravity, { courant = 0.4, margin = 1.1, buoyancy = true } = {}) {
	let remaining = duration;
	while (remaining > 1e-12) {
		const { speed, wave } = speedBounds(state, parameters);
		const [gx, gy] = gravity(state.time);
		const gmag = Math.hypot(gx, gy);
		let dt = (courant * H) / (margin * wave + speed);
		dt = (courant * H) / (margin * wave + speed + gmag * dt);
		if (dt >= remaining) dt = remaining;
		baselineMicrostep(state, parameters, ws, dt, gx, gy, { buoyancy });
		state.time += dt;
		remaining -= dt;
	}
}

const OFFSETS = [];
for (let oy = -2; oy <= 2; oy += 1) for (let ox = -2; ox <= 2; ox += 1) OFFSETS.push(oy * NW + ox);

/**
 * One particle step of `Dt` in which the grid takes `N` acoustic steps while the particles
 * stand still. The pressure force and the volume change use the particle quadrature of the
 * explicit scheme, frozen for the step, acting on a volume ratio carried by the nodes:
 *   f_i = sum_j A_ij tau(J_j),   dJ_j/dt = -J_j sum_i A_ij . v_i / W_j,
 *   A_ij = -(4/h^2) sum_p V0 w_ip w_jp (x_i - x_p),   W_j = sum_p V0 w_jp.
 */
export function splitOuterStep(state, parameters, ws, Dt, gx, gy, options = {}) {
	const {
		acousticCourant = 0.4, margin = 1.1, buoyancy = true, advect = 'mean', bulkViscosity = 0,
		// 'incremental': the particles' own stresses give the force at the start of the step and
		// the nodes carry only its change. 'nodal': the nodal volume ratio gives the whole force.
		force = 'incremental',
		// 'affine': each particle follows the mean velocity gradient it moved with, as in the
		// explicit scheme. 'ratio': it takes the interpolated change of the nodal ratio.
		jUpdate = 'affine'
	} = options;
	const { n, x, y, vx, vy, c00, c01, c10, c11, J } = state;
	const { mass, momx, momy, vol, gvx, gvy, ref, nodeJ, nodeJ0, tau, tau0, f0x, f0y, barx, bary, A } = ws;
	const m = parameters.mass;
	const V0 = parameters.volume;
	const incremental = force === 'incremental';
	mass.fill(0); momx.fill(0); momy.fill(0); vol.fill(0); ref.fill(0); A.fill(0); f0x.fill(0); f0y.fill(0);
	const w9 = new Float64Array(9), dx9 = new Float64Array(9), dy9 = new Float64Array(9);
	const i9 = new Int32Array(9), ox9 = new Int32Array(9), oy9 = new Int32Array(9);
	for (let p = 0; p < n; p += 1) {
		const gxp = x[p] / H, gyp = y[p] / H;
		const bx = Math.floor(gxp - 0.5), by = Math.floor(gyp - 0.5);
		const fx = gxp - bx, fy = gyp - by;
		const wx = [0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1) ** 2, 0.5 * (fx - 0.5) ** 2];
		const wy = [0.5 * (1.5 - fy) ** 2, 0.75 - (fy - 1) ** 2, 0.5 * (fy - 0.5) ** 2];
		const mvx = m * vx[p], mvy = m * vy[p];
		const a00 = m * c00[p], a01 = m * c01[p], a10 = m * c10[p], a11 = m * c11[p];
		const stress = incremental ? -V0 * D * kirchhoff(parameters, J[p]) : 0;
		let k = 0;
		for (let oy = 0; oy < 3; oy += 1) {
			for (let ox = 0; ox < 3; ox += 1) {
				const w = wx[ox] * wy[oy];
				const dx = (ox - fx) * H, dy = (oy - fy) * H;
				const i = (by + oy + 1) * NW + bx + ox + 1;
				mass[i] += w * m;
				momx[i] += w * (mvx + a00 * dx + a01 * dy);
				momy[i] += w * (mvy + a10 * dx + a11 * dy);
				f0x[i] += w * stress * dx;
				f0y[i] += w * stress * dy;
				ref[i] += w * V0;
				vol[i] += w * V0 * J[p];
				w9[k] = w; dx9[k] = dx; dy9[k] = dy; i9[k] = i; ox9[k] = ox; oy9[k] = oy;
				k += 1;
			}
		}
		for (let a = 0; a < 9; a += 1) {
			const scale = -D * V0 * w9[a];
			const ax = scale * dx9[a], ay = scale * dy9[a];
			const base = i9[a] * 50;
			for (let b = 0; b < 9; b += 1) {
				const slot = base + ((oy9[b] - oy9[a] + 2) * 5 + (ox9[b] - ox9[a] + 2)) * 2;
				A[slot] += ax * w9[b];
				A[slot + 1] += ay * w9[b];
			}
		}
	}
	let wave = 0;
	for (let i = 0; i < NODES; i += 1) {
		if (mass[i] > 0) {
			gvx[i] = momx[i] / mass[i]; gvy[i] = momy[i] / mass[i];
			nodeJ[i] = vol[i] / ref[i];
			const c = waveSpeed(parameters, nodeJ[i]);
			if (c > wave) wave = c;
		} else {
			gvx[i] = 0; gvy[i] = 0; nodeJ[i] = 1;
		}
		nodeJ0[i] = nodeJ[i];
		tau0[i] = incremental && mass[i] > 0 ? kirchhoff(parameters, nodeJ[i]) : 0;
	}
	const N = Math.max(1, Math.ceil((Dt * margin * wave) / (acousticCourant * H)));
	const dt = Dt / N;
	barx.fill(0); bary.fill(0);
	if (bulkViscosity > 0) ws.cellTau.fill(0);
	for (let step = 0; step < N; step += 1) {
		for (let i = 0; i < NODES; i += 1) tau[i] = mass[i] > 0 ? kirchhoff(parameters, nodeJ[i]) - tau0[i] : 0;
		if (bulkViscosity > 0) {
			// Linear artificial viscosity on the nodal expansion rate, from the previous step.
			for (let i = 0; i < NODES; i += 1) if (mass[i] > 0) tau[i] += bulkViscosity * ws.cellTau[i];
		}
		for (let i = 0; i < NODES; i += 1) {
			if (!(mass[i] > 0)) continue;
			let fx = f0x[i], fy = f0y[i];
			const base = i * 50;
			for (let o = 0; o < 25; o += 1) {
				const ax = A[base + 2 * o], ay = A[base + 2 * o + 1];
				// Entries outside a particle's stencil are zero, and so are those that would
				// reach past the edge of the node array.
				if (ax === 0 && ay === 0) continue;
				const t = tau[i + OFFSETS[o]];
				fx += ax * t;
				fy += ay * t;
			}
			gvx[i] += dt * (fx / mass[i] + gx);
			gvy[i] += dt * (fy / mass[i] + gy);
		}
		applyWalls(ws);
		for (let j = 0; j < NODES; j += 1) {
			if (!(mass[j] > 0)) continue;
			let sum = 0;
			for (let o = 0; o < 25; o += 1) {
				const i = j + OFFSETS[o];
				if (i < 0 || i >= NODES) continue;
				const slot = i * 50 + 2 * (24 - o);
				sum += A[slot] * gvx[i] + A[slot + 1] * gvy[i];
			}
			const rate = -sum / ref[j];
			if (bulkViscosity > 0) ws.cellTau[j] = parameters.tait * GAMMA * H * rate / parameters.soundSpeed;
			nodeJ[j] *= 1 + dt * rate;
		}
		for (let i = 0; i < NODES; i += 1) { barx[i] += gvx[i] / N; bary[i] += gvy[i] / N; }
	}
	for (let i = 0; i < NODES; i += 1) vol[i] = ref[i] * nodeJ[i];
	for (let p = 0; p < n; p += 1) {
		const gxp = x[p] / H, gyp = y[p] / H;
		const bx = Math.floor(gxp - 0.5), by = Math.floor(gyp - 0.5);
		const fx = gxp - bx, fy = gyp - by;
		const wx0 = 0.5 * (1.5 - fx) ** 2, wx1 = 0.75 - (fx - 1) ** 2, wx2 = 0.5 * (fx - 0.5) ** 2;
		const wy0 = 0.5 * (1.5 - fy) ** 2, wy1 = 0.75 - (fy - 1) ** 2, wy2 = 0.5 * (fy - 0.5) ** 2;
		let ux = 0, uy = 0, mx = 0, my = 0, b00 = 0, b01 = 0, b10 = 0, b11 = 0, localMass = 0, localVolume = 0, ratio = 0;
		let g00 = 0, g01 = 0, g10 = 0, g11 = 0;
		for (let oy = 0; oy < 3; oy += 1) {
			const wy = oy === 0 ? wy0 : oy === 1 ? wy1 : wy2;
			const dy = (oy - fy) * H;
			const row = (by + oy + 1) * NW + bx + 1;
			for (let ox = 0; ox < 3; ox += 1) {
				const w = (ox === 0 ? wx0 : ox === 1 ? wx1 : wx2) * wy;
				const dx = (ox - fx) * H;
				const i = row + ox;
				ux += w * gvx[i]; uy += w * gvy[i];
				mx += w * barx[i]; my += w * bary[i];
				b00 += w * gvx[i] * dx; b01 += w * gvx[i] * dy;
				b10 += w * gvy[i] * dx; b11 += w * gvy[i] * dy;
				localMass += w * mass[i]; localVolume += w * vol[i];
				ratio += w * (nodeJ[i] / nodeJ0[i]);
				g00 += w * barx[i] * dx; g01 += w * barx[i] * dy;
				g10 += w * bary[i] * dx; g11 += w * bary[i] * dy;
			}
		}
		if (jUpdate === 'affine') {
			// The mean velocity moved the particle, so its gradient gives the volume change.
			let scale = 1;
			const parts = Math.max(1, Math.ceil((Dt * D * Math.max(Math.abs(g00) + Math.abs(g01), Math.abs(g10) + Math.abs(g11))) / 0.25));
			const h = (Dt * D) / parts;
			for (let part = 0; part < parts; part += 1) scale *= (1 + h * g00) * (1 + h * g11) - h * g01 * h * g10;
			ratio = scale;
		}
		J[p] = Math.min(MAX_J, Math.max(MIN_J, J[p] * ratio));
		if (buoyancy) {
			const particleDensity = m / (V0 * J[p]);
			const relative = (particleDensity - localMass / localVolume) / particleDensity;
			ux += Dt * gx * relative; uy += Dt * gy * relative;
			mx += 0.5 * Dt * gx * relative; my += 0.5 * Dt * gy * relative;
		}
		c00[p] = b00 * D; c01[p] = b01 * D; c10[p] = b10 * D; c11[p] = b11 * D;
		vx[p] = ux; vy[p] = uy;
		if (advect === 'mean') { x[p] += Dt * mx; y[p] += Dt * my; } else { x[p] += Dt * ux; y[p] += Dt * uy; }
		confine(state, p);
	}
	ws.counters.outerSteps += 1;
	ws.counters.innerSteps += N;
}

/** Calls visit(node, weight, dx, dy) for the grid nodes around the fixed point (ax, ay). */
function forLatticeStencil(ax, ay, visit) {
	const gxq = ax / 2 - 1, gyq = ay / 2 - 1;
	const bx = Math.floor(gxq - 0.5), by = Math.floor(gyq - 0.5);
	const fx = gxq - bx, fy = gyq - by;
	for (let oy = 0; oy < 3; oy += 1) {
		const wy = oy === 0 ? 0.5 * (1.5 - fy) ** 2 : oy === 1 ? 0.75 - (fy - 1) ** 2 : 0.5 * (fy - 0.5) ** 2;
		if (wy === 0) continue;
		for (let ox = 0; ox < 3; ox += 1) {
			const wx = ox === 0 ? 0.5 * (1.5 - fx) ** 2 : ox === 1 ? 0.75 - (fx - 1) ** 2 : 0.5 * (fx - 0.5) ** 2;
			if (wx === 0) continue;
			visit((by + oy + 1) * NW + bx + ox + 1, wx * wy, (ox - fx) * H, (oy - fy) * H);
		}
	}
}

/** d(tau)/d(ln J) of the Kirchhoff pressure stress: the bulk modulus at J = 1. */
function tangent(parameters, J) {
	return parameters.tait * ((GAMMA - 1) * Math.pow(J, 1 - GAMMA) + J);
}

/**
 * One particle step of `Dt` that reproduces the explicit microsteps with the transfer weights
 * frozen and the pressure linearized about the particles' state at the start of the step.
 * With the grid displacement S accumulated since then, a microstep is
 *   v <- F v + dt ((f0 - K S) / m + g),   S <- S + dt v,
 *   f0_i = -(4/h^2) sum_p V0 tau(J_p) w_ip d_ip                       (the explicit force)
 *   K_ik = (4/h^2)^2 sum_p V0 kappa(J_p) w_ip w_kp d_ip d_kp^T          (its tangent)
 *   (F v)_i = sum_k [sum_p m w_ip w_kp (1 + (4/h^2) d_ip . d_kp)] v_k / m_i  (grid -> particles -> grid)
 * and the particles finally move by the interpolated S and change volume by its divergence.
 */
export function tangentOuterStep(state, parameters, ws, Dt, gx, gy, options = {}) {
	const { acousticCourant = 0.4, margin = 1.1, buoyancy = true, transferFilter = true, jUpdate = 'det', advect = 'midpoint', stiffness: stiffnessModel = 'particles', stiffnessScale = 1 } = options;
	const { n, x, y, vx, vy, c00, c01, c10, c11, J } = state;
	const { mass, momx, momy, vol, gvx, gvy, f0x, f0y, K, filter, sx, sy, nextx, nexty, latticeStiffness, latticeMass, latticeNodeMass, accx, accy } = ws;
	const lattice = stiffnessModel === 'lattice';
	const m = parameters.mass;
	const V0 = parameters.volume;
	mass.fill(0); momx.fill(0); momy.fill(0); vol.fill(0); f0x.fill(0); f0y.fill(0);
	if (lattice) { latticeStiffness.fill(0); latticeMass.fill(0); } else { K.fill(0); filter.fill(0); }
	const w9 = new Float64Array(9), dx9 = new Float64Array(9), dy9 = new Float64Array(9);
	const i9 = new Int32Array(9), ox9 = new Int32Array(9), oy9 = new Int32Array(9);
	let wave = 0;
	for (let p = 0; p < n; p += 1) {
		const gxp = x[p] / H, gyp = y[p] / H;
		const bx = Math.floor(gxp - 0.5), by = Math.floor(gyp - 0.5);
		const fx = gxp - bx, fy = gyp - by;
		const wx = [0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1) ** 2, 0.5 * (fx - 0.5) ** 2];
		const wy = [0.5 * (1.5 - fy) ** 2, 0.75 - (fy - 1) ** 2, 0.5 * (fy - 0.5) ** 2];
		const mvx = m * vx[p], mvy = m * vy[p];
		const a00 = m * c00[p], a01 = m * c01[p], a10 = m * c10[p], a11 = m * c11[p];
		const stress = -V0 * D * kirchhoff(parameters, J[p]);
		const stiffness = D * D * V0 * tangent(parameters, J[p]);
		const c = waveSpeed(parameters, J[p]);
		if (c > wave) wave = c;
		let k = 0;
		for (let oy = 0; oy < 3; oy += 1) {
			for (let ox = 0; ox < 3; ox += 1) {
				const w = wx[ox] * wy[oy];
				const dx = (ox - fx) * H, dy = (oy - fy) * H;
				const i = (by + oy + 1) * NW + bx + ox + 1;
				mass[i] += w * m;
				momx[i] += w * (mvx + a00 * dx + a01 * dy);
				momy[i] += w * (mvy + a10 * dx + a11 * dy);
				f0x[i] += w * stress * dx;
				f0y[i] += w * stress * dy;
				vol[i] += w * V0 * J[p];
				w9[k] = w; dx9[k] = dx; dy9[k] = dy; i9[k] = i; ox9[k] = ox; oy9[k] = oy;
				k += 1;
			}
		}
		if (lattice) {
			// Hand the particle's mass and stiffness to the four fixed points around it.
			const lx = 2 * (gxp + 1), ly = 2 * (gyp + 1);
			const ax = Math.floor(lx), ay = Math.floor(ly);
			const tx = lx - ax, ty = ly - ay;
			const share = V0 * tangent(parameters, J[p]) * stiffnessScale;
			for (let oy = 0; oy < 2; oy += 1) {
				for (let ox = 0; ox < 2; ox += 1) {
					const weight = (ox === 0 ? 1 - tx : tx) * (oy === 0 ? 1 - ty : ty);
					const q = (ay + oy) * LATTICE + ax + ox;
					latticeStiffness[q] += weight * share;
					latticeMass[q] += weight * m;
				}
			}
			continue;
		}
		for (let a = 0; a < 9; a += 1) {
			const i = i9[a];
			const sa = stiffness * w9[a];
			for (let b = 0; b < 9; b += 1) {
				const o = (oy9[b] - oy9[a] + 2) * 5 + (ox9[b] - ox9[a] + 2);
				const sab = sa * w9[b];
				const slot = (i * 25 + o) * 4;
				K[slot] += sab * dx9[a] * dx9[b];
				K[slot + 1] += sab * dx9[a] * dy9[b];
				K[slot + 2] += sab * dy9[a] * dx9[b];
				K[slot + 3] += sab * dy9[a] * dy9[b];
				filter[i * 25 + o] += m * w9[a] * w9[b] * (1 + D * (dx9[a] * dx9[b] + dy9[a] * dy9[b]));
			}
		}
	}
	for (let i = 0; i < NODES; i += 1) {
		if (mass[i] > 0) { gvx[i] = momx[i] / mass[i]; gvy[i] = momy[i] / mass[i]; } else { gvx[i] = 0; gvy[i] = 0; }
	}
	const N = Math.max(1, Math.ceil((Dt * margin * wave) / (acousticCourant * H)));
	if (!(N < 5000)) throw new Error(`${N} acoustic steps in one particle step at t=${state.time.toFixed(5)} (wave ${wave.toFixed(1)} m/s)`);
	const dt = Dt / N;
	sx.fill(0); sy.fill(0);
	if (lattice) {
		latticeNodeMass.fill(0);
		for (let ay = 0; ay < LATTICE; ay += 1) {
			for (let ax = 0; ax < LATTICE; ax += 1) {
				const q = ay * LATTICE + ax;
				if (!(latticeMass[q] > 0)) continue;
				forLatticeStencil(ax, ay, (i, w) => { latticeNodeMass[i] += w * latticeMass[q]; });
			}
		}
	}
	for (let step = 0; step < N; step += 1) {
		if (lattice) {
			// The fixed points act as particles that do not move: gather, then give back, without assembly.
			accx.fill(0); accy.fill(0); nextx.fill(0); nexty.fill(0);
			const filtering = transferFilter && step > 0;
			for (let ay = 0; ay < LATTICE; ay += 1) {
				for (let ax = 0; ax < LATTICE; ax += 1) {
					const q = ay * LATTICE + ax;
					const mq = latticeMass[q];
					if (!(mq > 0)) continue;
					let div = 0, ux = 0, uy = 0, b00 = 0, b01 = 0, b10 = 0, b11 = 0;
					forLatticeStencil(ax, ay, (i, w, dx, dy) => {
						div += w * (sx[i] * dx + sy[i] * dy);
						ux += w * gvx[i]; uy += w * gvy[i];
						b00 += w * gvx[i] * dx; b01 += w * gvx[i] * dy; b10 += w * gvy[i] * dx; b11 += w * gvy[i] * dy;
					});
					const push = -D * D * latticeStiffness[q] * div;
					forLatticeStencil(ax, ay, (i, w, dx, dy) => {
						accx[i] += w * push * dx; accy[i] += w * push * dy;
						if (filtering) {
							nextx[i] += w * mq * (ux + D * (b00 * dx + b01 * dy));
							nexty[i] += w * mq * (uy + D * (b10 * dx + b11 * dy));
						}
					});
				}
			}
			for (let i = 0; i < NODES; i += 1) {
				if (!(mass[i] > 0)) { gvx[i] = 0; gvy[i] = 0; continue; }
				const smooth = filtering && latticeNodeMass[i] > 0;
				const px = smooth ? nextx[i] / latticeNodeMass[i] : gvx[i];
				const py = smooth ? nexty[i] / latticeNodeMass[i] : gvy[i];
				// The fixed points' own mass goes with their stiffness: a node at the fringe of the particles
				// has almost no particle mass but an ordinary share of the fixed points' stiffness.
				const inertia = options.latticeInertia === 'particles' ? mass[i] : Math.max(latticeNodeMass[i], mass[i]);
				gvx[i] = px + dt * (f0x[i] / mass[i] + accx[i] / inertia + gx);
				gvy[i] = py + dt * (f0y[i] / mass[i] + accy[i] / inertia + gy);
			}
			applyWalls(ws);
			for (let i = 0; i < NODES; i += 1) { sx[i] += dt * gvx[i]; sy[i] += dt * gvy[i]; }
			continue;
		}
		for (let i = 0; i < NODES; i += 1) {
			if (!(mass[i] > 0)) { nextx[i] = 0; nexty[i] = 0; continue; }
			let fx = f0x[i], fy = f0y[i], px = 0, py = 0;
			for (let o = 0; o < 25; o += 1) {
				const weight = filter[i * 25 + o];
				if (weight === 0) continue;
				const k = i + OFFSETS[o];
				const slot = (i * 25 + o) * 4;
				fx -= K[slot] * sx[k] + K[slot + 1] * sy[k];
				fy -= K[slot + 2] * sx[k] + K[slot + 3] * sy[k];
				px += weight * gvx[k]; py += weight * gvy[k];
			}
			// The first microstep starts from the particles' own momentum, which P2G just gave.
			if (transferFilter && step > 0) { px /= mass[i]; py /= mass[i]; } else { px = gvx[i]; py = gvy[i]; }
			nextx[i] = px + dt * (fx / mass[i] + gx);
			nexty[i] = py + dt * (fy / mass[i] + gy);
		}
		gvx.set(nextx); gvy.set(nexty);
		applyWalls(ws);
		for (let i = 0; i < NODES; i += 1) { sx[i] += dt * gvx[i]; sy[i] += dt * gvy[i]; }
	}
	for (let p = 0; p < n; p += 1) {
		const gxp = x[p] / H, gyp = y[p] / H;
		const bx = Math.floor(gxp - 0.5), by = Math.floor(gyp - 0.5);
		const fx = gxp - bx, fy = gyp - by;
		const wx0 = 0.5 * (1.5 - fx) ** 2, wx1 = 0.75 - (fx - 1) ** 2, wx2 = 0.5 * (fx - 0.5) ** 2;
		const wy0 = 0.5 * (1.5 - fy) ** 2, wy1 = 0.75 - (fy - 1) ** 2, wy2 = 0.5 * (fy - 0.5) ** 2;
		let ux = 0, uy = 0, mx = 0, my = 0, b00 = 0, b01 = 0, b10 = 0, b11 = 0, localMass = 0, localVolume = 0;
		let s00 = 0, s01 = 0, s10 = 0, s11 = 0;
		for (let oy = 0; oy < 3; oy += 1) {
			const wy = oy === 0 ? wy0 : oy === 1 ? wy1 : wy2;
			const dy = (oy - fy) * H;
			const row = (by + oy + 1) * NW + bx + 1;
			for (let ox = 0; ox < 3; ox += 1) {
				const w = (ox === 0 ? wx0 : ox === 1 ? wx1 : wx2) * wy;
				const dx = (ox - fx) * H;
				const i = row + ox;
				ux += w * gvx[i]; uy += w * gvy[i];
				mx += w * sx[i]; my += w * sy[i];
				b00 += w * gvx[i] * dx; b01 += w * gvx[i] * dy;
				b10 += w * gvy[i] * dx; b11 += w * gvy[i] * dy;
				s00 += w * sx[i] * dx; s01 += w * sx[i] * dy;
				s10 += w * sy[i] * dx; s11 += w * sy[i] * dy;
				localMass += w * mass[i]; localVolume += w * vol[i];
			}
		}
		const before = J[p];
		let g00 = D * s00, g01 = D * s01, g10 = D * s10, g11 = D * s11;
		if (advect === 'midpoint') {
			// Treat the accumulated displacement as a field on the fixed grid and sample it half way.
			const px = Math.min(SIZE - 1e-9, Math.max(1e-9, x[p] + 0.5 * mx));
			const py = Math.min(SIZE - 1e-9, Math.max(1e-9, y[p] + 0.5 * my));
			const qx = px / H, qy = py / H;
			const cx = Math.floor(qx - 0.5), cy = Math.floor(qy - 0.5);
			const ex = qx - cx, ey = qy - cy;
			const vx0 = 0.5 * (1.5 - ex) ** 2, vx1 = 0.75 - (ex - 1) ** 2, vx2 = 0.5 * (ex - 0.5) ** 2;
			const vy0 = 0.5 * (1.5 - ey) ** 2, vy1 = 0.75 - (ey - 1) ** 2, vy2 = 0.5 * (ey - 0.5) ** 2;
			let tx = 0, ty = 0, m00 = 0, m01 = 0, m10 = 0, m11 = 0;
			for (let oy = 0; oy < 3; oy += 1) {
				const wy = oy === 0 ? vy0 : oy === 1 ? vy1 : vy2;
				const dy = (oy - ey) * H;
				const row = (cy + oy + 1) * NW + cx + 1;
				for (let ox = 0; ox < 3; ox += 1) {
					const w = (ox === 0 ? vx0 : ox === 1 ? vx1 : vx2) * wy;
					const dx = (ox - ex) * H;
					const i = row + ox;
					tx += w * sx[i]; ty += w * sy[i];
					m00 += w * sx[i] * dx; m01 += w * sx[i] * dy;
					m10 += w * sy[i] * dx; m11 += w * sy[i] * dy;
				}
			}
			m00 *= D; m01 *= D; m10 *= D; m11 *= D;
			// Gradient of x -> x + S(x + S(x) / 2): Gm (I + G0 / 2).
			const h00 = 1 + 0.5 * g00, h01 = 0.5 * g01, h10 = 0.5 * g10, h11 = 1 + 0.5 * g11;
			g00 = m00 * h00 + m01 * h10; const n01 = m00 * h01 + m01 * h11;
			const n10 = m10 * h00 + m11 * h10; g11 = m10 * h01 + m11 * h11;
			g01 = n01; g10 = n10;
			mx = tx; my = ty;
		}
		// 'det' is the area change of the map the particles actually follow; 'exp' only its linear part.
		const growth = jUpdate === 'det' ? (1 + g00) * (1 + g11) - g01 * g10 : Math.exp(g00 + g11);
		J[p] = Math.min(MAX_J, Math.max(MIN_J, before * growth));
		if (buoyancy) {
			// The explicit scheme applies this every microstep; here once with the mean state.
			const particleDensity = m / (V0 * 0.5 * (before + J[p]));
			const relative = (particleDensity - localMass / localVolume) / particleDensity;
			ux += Dt * gx * relative; uy += Dt * gy * relative;
			mx += 0.5 * Dt * Dt * gx * relative; my += 0.5 * Dt * Dt * gy * relative;
		}
		c00[p] = b00 * D; c01[p] = b01 * D; c10[p] = b10 * D; c11[p] = b11 * D;
		vx[p] = ux; vy[p] = uy;
		x[p] += mx; y[p] += my;
		confine(state, p);
	}
	ws.counters.outerSteps += 1;
	ws.counters.innerSteps += N;
}

/** Advance by `duration`; only the particle speed limits the particle steps. */
export function advanceSplit(state, parameters, ws, duration, gravity, options = {}) {
	const { advectiveCourant = 1, maxOuter = duration, strainLimit = 0.15 } = options;
	let remaining = duration;
	while (remaining > 1e-12) {
		const { speed } = speedBounds(state, parameters);
		let rate = 0;
		if (Number.isFinite(strainLimit)) {
			for (let p = 0; p < state.n; p += 1) {
				const norm = Math.hypot(state.c00[p], state.c01[p], state.c10[p], state.c11[p]);
				if (norm > rate) rate = norm;
			}
		}
		const [gx, gy] = gravity(state.time);
		const gmag = Math.hypot(gx, gy);
		let Dt = Math.min(remaining, maxOuter);
		Dt = Math.min(Dt, (advectiveCourant * H) / Math.max(speed + gmag * Dt, 1e-9));
		Dt = Math.min(Dt, (advectiveCourant * H) / Math.max(speed + gmag * Dt, 1e-9));
		if (rate > 0) Dt = Math.min(Dt, strainLimit / rate);
		// A short remainder at the end of the interval is not a collapse.
		if (!(Dt > 2e-6) && Dt < remaining) throw new Error(`outer step collapsed to ${Dt} s at t=${state.time.toFixed(5)} (speed ${speed.toFixed(2)} m/s, strain rate ${rate.toFixed(0)} /s)`);
		if (remaining - Dt < 1e-12) Dt = remaining;
		if (options.variant === 'closure') splitOuterStep(state, parameters, ws, Dt, gx, gy, options);
		else tangentOuterStep(state, parameters, ws, Dt, gx, gy, options);
		state.time += Dt;
		remaining -= Dt;
	}
}

function percentile(sorted, q) {
	return sorted[Math.min(sorted.length - 1, Math.max(0, Math.floor(q * sorted.length)))];
}

export function diagnostics(state, parameters, gravity) {
	const { n, x, y, vx, vy, J } = state;
	const m = parameters.mass;
	const [gx, gy] = gravity(state.time);
	let volume = 0, kinetic = 0, potential = 0, elastic = 0, cx = 0, cy = 0, speed = 0, square = 0;
	const B = parameters.tait;
	for (let p = 0; p < n; p += 1) {
		volume += J[p];
		const v2 = vx[p] * vx[p] + vy[p] * vy[p];
		kinetic += 0.5 * m * v2;
		square += v2;
		if (v2 > speed) speed = v2;
		potential -= m * (gx * x[p] + gy * y[p]);
		elastic += parameters.volume * B * (Math.pow(J[p], 1 - GAMMA) / (GAMMA - 1) + J[p] - GAMMA / (GAMMA - 1));
		cx += x[p]; cy += y[p];
	}
	const sortedJ = Float64Array.from(J).sort();
	const heights = Float64Array.from(y, (value) => SIZE - value).sort();
	// Nearest-neighbour distance in units of the seeding spacing.
	const cell = parameters.spacing * 2;
	const columns = Math.ceil(SIZE / cell) + 1;
	const buckets = new Map();
	for (let p = 0; p < n; p += 1) {
		const key = Math.floor(y[p] / cell) * columns + Math.floor(x[p] / cell);
		if (!buckets.has(key)) buckets.set(key, []);
		buckets.get(key).push(p);
	}
	const nearest = new Float64Array(n);
	for (let p = 0; p < n; p += 1) {
		const bx = Math.floor(x[p] / cell), by = Math.floor(y[p] / cell);
		let best = Infinity;
		for (let oy = -1; oy <= 1; oy += 1) {
			for (let ox = -1; ox <= 1; ox += 1) {
				const list = buckets.get((by + oy) * columns + bx + ox);
				if (!list) continue;
				for (const q of list) {
					if (q === p) continue;
					const d = (x[q] - x[p]) ** 2 + (y[q] - y[p]) ** 2;
					if (d < best) best = d;
				}
			}
		}
		nearest[p] = Math.sqrt(best) / parameters.spacing;
	}
	nearest.sort();
	// Positional density around each particle relative to the seeding density (1 = as seeded).
	const radius = 2.5 * parameters.spacing;
	const reach = Math.ceil(radius / cell);
	const density = new Float64Array(n);
	for (let p = 0; p < n; p += 1) {
		const bx = Math.floor(x[p] / cell), by = Math.floor(y[p] / cell);
		let count = 0;
		for (let oy = -reach; oy <= reach; oy += 1) {
			for (let ox = -reach; ox <= reach; ox += 1) {
				const list = buckets.get((by + oy) * columns + bx + ox);
				if (!list) continue;
				for (const q of list) if ((x[q] - x[p]) ** 2 + (y[q] - y[p]) ** 2 <= radius * radius) count += 1;
			}
		}
		density[p] = (count * parameters.spacing * parameters.spacing) / (Math.PI * radius * radius);
	}
	density.sort();
	// Area under the surface, strip by strip along both axes (voids and spray make it larger).
	const strips = Array.from({ length: CELLS }, () => []);
	for (let p = 0; p < n; p += 1) strips[Math.min(CELLS - 1, Math.max(0, Math.floor(x[p] / H)))].push(SIZE - y[p]);
	let envelope = 0;
	for (const strip of strips) {
		if (strip.length === 0) continue;
		strip.sort((a, b) => a - b);
		envelope += (strip[Math.min(strip.length - 1, Math.floor(strip.length * 0.98))] / 0.98) * H;
	}
	return {
		density: {
			p10: percentile(density, 0.1), median: percentile(density, 0.5), p90: percentile(density, 0.9),
			// Mean over the middle half: the median alone moves in steps of one neighbour.
			middle: density.subarray(Math.floor(n * 0.25), Math.floor(n * 0.75)).reduce((sum, value) => sum + value, 0) / (Math.floor(n * 0.75) - Math.floor(n * 0.25))
		},
		envelopeRatio: envelope / (n * parameters.spacing * parameters.spacing),
		time: state.time,
		volumeRatio: volume / n,
		J: { min: sortedJ[0], p01: percentile(sortedJ, 0.01), median: percentile(sortedJ, 0.5), p99: percentile(sortedJ, 0.99), max: sortedJ[n - 1] },
		centroid: { x: cx / n, height: SIZE - cy / n },
		height: { p50: percentile(heights, 0.5), p95: percentile(heights, 0.95), p99: percentile(heights, 0.99), max: heights[n - 1] },
		speed: { max: Math.sqrt(speed), rms: Math.sqrt(square / n) },
		energy: { kinetic, potential, elastic, total: kinetic + potential + elastic },
		nearest: { p10: percentile(nearest, 0.1), median: percentile(nearest, 0.5), p90: percentile(nearest, 0.9) }
	};
}

export const SCHEDULES = {
	down: () => [0, G],
	// 0.75 s each of down, right, left, then down for good: the ledger's rotating schedule.
	rotating: (time) => {
		if (time >= 2.25) return [0, G];
		const phase = Math.floor(time / 0.75) % 4;
		return phase === 1 ? [G, 0] : phase === 2 ? [-G, 0] : [0, G];
	},
	// 0.5 g at 2 Hz sideways for 3 s, then rest.
	shake: (time) => (time < 3 ? [0.5 * G * Math.sin(2 * Math.PI * 2 * time), G] : [0, G])
};
