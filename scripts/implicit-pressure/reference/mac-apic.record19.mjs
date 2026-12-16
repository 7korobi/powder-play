// CPU prototype for the 2026-12-02 ledger records 13 and 14: what the CPU can do when the pressure is
// solved implicitly on the grid instead of being stepped at the speed of sound, with several liquids.
// Incompressible liquids on a staggered (MAC) grid with APIC transfers, in this order each step:
//   particles to grid (mass-weighted, so each liquid keeps its density);
//   viscosity as the divergence of the full stress, explicit with Runge-Kutta-Legendre stages;
//   pressure: variable-density Poisson equation, conjugate gradients with an incomplete-Cholesky
//     preconditioner, the air's zero pressure applied where the surface really is inside a cell, and no
//     suction (a liquid lets go of walls and of itself instead of being held by negative pressure);
//   grid to particles, midpoint advection, and a slip that lets drops too small for the grid sink or rise;
// and once per 1/120 s update the lab's pair separation, which keeps the particles evenly spread.
// The box, the seeding, the liquids and the diagnostics match the multi-liquid lab (200 mm, 40x40 cells).
//
//   node scripts/implicit-pressure/mac-apic.mjs '{"scenario":"rotating"}'
//   scenarios: down, column, rotating, shake        arrangements: layered, inverted, columns
// Every option is listed with its default in `createSimulation` below; measure.mjs runs the sets recorded
// in the ledger. In a browser the source is handed to a worker as text: measure-android.mjs --only implicit
// calls `run(options)` there, and viewer.html drives `createSimulation` from its controls and draws it.
const N = 40;
const H = 0.005;
const SIZE = N * H;
const G = 9.81;
const SPACING = 0.0025;
const PER_CELL = (H / SPACING) ** 2;
const MACRO = 1 / 120;
/** Cells of one particle spacing: the scale at which the slip reads which liquid lies ahead. */
const FINE = Math.round(SIZE / SPACING);
// Multiplying by these is what the hot loops do instead of dividing by H and SPACING.
const PER_H = 1 / H;
const PER_SPACING = 1 / SPACING;
/** The most particles the box holds: one to every cell of one spacing. */
const CAPACITY = FINE * FINE;
const INVERTED_TILT = 0.005;
const LIQUIDS = {
	oil: { density: 800, viscosity: 0.4 },
	water: { density: 998.2, viscosity: 0 },
	syrup: { density: 1400, viscosity: 15 }
};

/**
 * A box of liquids that is advanced one 1/120 s update at a time. `run` below drives it through a
 * scenario and measures it; a page can drive it from its own controls instead (see viewer.html).
 *
 * There is one box per copy of this module. Every call starts it over with the options given and
 * returns a new handle; the handle of the simulation before it stops working (its `update` throws).
 * That is deliberate. The engine that compiles this code only reaches full speed where a loop's arrays
 * are known to it when it compiles: arrays that never change hands, read by functions that are made
 * once. A second set of arrays and functions per simulation made every simulation after the first run
 * 10 to 20% slower, and the pressure solve, whose functions were made anew every step, 2.3 times slower
 * (ledger record 17). So the arrays below are made once, at their largest size, and reused.
 */
let shared = null;
export function createSimulation(userOptions = {}) {
	shared ??= build();
	return shared(userOptions);
}

/** Every option with its default. */
function defaults() {
	return {
		scenario: 'down',
		liquids: ['oil', 'water', 'syrup'],
		arrangement: 'layered',
		fill: 0.7,
		/** Start with the surface tilted: this much higher at the right wall and lower at the left, in metres. */
		tilt: 0,
		seconds: 4,
		/** Largest particle travel per step, in cells. The pressure solve does not limit the step, so this may exceed 1. */
		courant: 1.6,
		/** Force at least this many steps per 1/120 s update (to study what many transfers do). */
		stepsAtLeast: 1,
		/** Take the rest of an update in one step once this many are done, however fast the liquid is; 0 sets no cap. */
		stepsAtMost: 0,
		/** Time constant that pulls the particle density back to the seeded one; 0 turns it off. */
		volumeSeconds: 0.05,
		/**
		 * 'sharp': the zero pressure of the air is applied where the surface is inside a cell, read off the
		 * smoothed filling (ghost fluid method). 'cells': every cell holding a particle is liquid and the air's
		 * pressure sits at the centre of the next cell, the first version; small waves then run 35% slow.
		 */
		surface: 'sharp',
		/**
		 * true brings back the behaviour of ledger record 14: a wall face alone also sets the velocity of the
		 * faces beside it, which froze single drops on walls and in corners.
		 */
		wallsHoldDrops: false,
		/** Multiplies every liquid's viscosity (the lab's viscosity setting). */
		viscosityScale: 1,
		/** Dynamic viscosity overrides in Pa s, e.g. {"water": 0.1}. */
		viscosity: {},
		/**
		 * Slip speed of a drop the grid cannot see, per unit of relative density and gravity: 0.05 s lets a
		 * lone oil drop rise through water at about 10 cm/s. 0 turns the slip off.
		 */
		driftSeconds: 0.05,
		/** How far along gravity the slip looks to either side, in particle spacings. */
		driftReach: 1.5,
		/** Closest two particles may sit, as a fraction of the spacing (the lab's liquidSeparationDistance); 0 turns it off. */
		separation: 0.9,
		/** Fraction of a pair's overlap removed per 1/120 s update (the lab's liquidSeparationStrength). */
		separationStrength: 0.5,
		/** Spread the particles once in this many updates; 1 is every update, as in the lab. */
		separationEvery: 1,
		/** 1 keeps each particle's velocity gradient (APIC); 0 drops it (PIC, strongly damped). */
		affine: 1,
		/** false: a liquid cannot pull, so it lets go of walls and of itself; true: plain incompressibility, with suction. */
		tension: false,
		/**
		 * How many times a step may solve the pressure again after letting go of the cells that pull.
		 * Fewer than 3 leaves the cells still pulling after the last solve for the next step to let go.
		 */
		releaseRounds: 3,
		/** 'mic' (modified incomplete Cholesky) or 'jacobi' (diagonal scaling, about six times the iterations). */
		preconditioner: 'mic',
		/** Residual of the pressure solve relative to its right-hand side. */
		tolerance: 1e-4,
		/**
		 * Residual at which the solves stop that only find out which cells pull (see `releaseRounds`); the
		 * solve after them runs to `tolerance`. At or below `tolerance`, every solve is accurate, as in records 14 to 16.
		 */
		probeTolerance: 0,
		/** Extra times at which to take diagnostics, besides every 0.25 s. */
		sampleAt: [],
		/** Times at which to copy the particle positions into the result. */
		snapshotAt: [],
		/** Record [time, centroid x, centroid y (mm), kinetic energy (mJ per metre of depth)] after every update. */
		track: false,
		/** Keep every diagnostics sample in the result, not just the first and the last. */
		trace: false,
	};
}

/** Makes the box (its arrays and the functions that work on them) and returns the function that starts a simulation in it. */
function build() {
	const options = defaults();
	const kinds = [];

	function gravity(time) {
		const { scenario } = options;
		if (scenario === 'rotating' && time < 2.25) {
			const phase = Math.floor(time / 0.75) % 4;
			if (phase === 1) return [G, 0];
			if (phase === 2) return [-G, 0];
		}
		if (scenario === 'shake' && time < 3) return [0.5 * G * Math.sin(2 * Math.PI * 2 * time), -G];
		return [0, -G];
	}

	/** The particles: `n` of them are in use. A handle shows them as arrays of that length (see `start`). */
	const particle = () => new Float64Array(CAPACITY);
	const particles = {
		n: 0, x: particle(), y: particle(), vx: particle(), vy: particle(),
		cux: particle(), cuy: particle(), cvx: particle(), cvy: particle(),
		kind: new Uint8Array(CAPACITY), density: particle(), viscosity: particle()
	};

	/** Places the particles of the scene; their velocities are already zero. */
	function seed() {
		const column = options.scenario === 'column';
		const columns = column ? 40 : 80;
		const rows = Math.round(((column ? 0.5 : options.fill) * SIZE) / SPACING);
		const reach = (col) => rows + Math.round(((options.tilt / SPACING) * (2 * col + 1 - columns)) / columns);
		let n = 0;
		for (let col = 0; col < columns; col += 1) n += reach(col);
		if (n > CAPACITY) throw new Error(`${n} particles do not fit the box (${CAPACITY} at most)`);
		const s = particles;
		s.n = n;
		// Bands as in the lab: heaviest at the bottom when layered, lightest at the bottom (and tilted by
		// half a wave so the overturn starts at once) when inverted, side by side in the given order as columns.
		const stable = kinds.map((_, index) => index).sort((a, b) => kinds[b].density - kinds[a].density);
		const order = options.arrangement === 'inverted' ? [...stable].reverse() : options.arrangement === 'columns' ? kinds.map((_, index) => index) : stable;
		const bands = kinds.length;
		let seedValue = 0x2468ace1;
		const random = () => ((seedValue = (Math.imul(seedValue, 1664525) + 1013904223) >>> 0) / 4294967296 - 0.5) * 0.2;
		for (let p = 0, row = 0, col = -1; p < n; p += 1) {
			do { col += 1; if (col === columns) { col = 0; row += 1; } } while (row >= reach(col));
			s.x[p] = (col + 0.5 + random()) * SPACING;
			s.y[p] = (row + 0.5 + random()) * SPACING;
			const lean = options.arrangement === 'inverted' ? (INVERTED_TILT / SPACING) * Math.cos((Math.PI * (col + 0.5)) / columns) : 0;
			const band = options.arrangement === 'columns' ? Math.floor((col * bands) / columns) : Math.floor(((row - lean) * bands) / rows);
			s.kind[p] = order[Math.min(bands - 1, Math.max(0, band))];
			s.density[p] = kinds[s.kind[p]].density;
			s.viscosity[p] = kinds[s.kind[p]].viscosity;
		}
	}

	const faces = (columns, rows) => {
		const make = () => new Float64Array(columns * rows);
		return { columns, rows, value: make(), mass: make(), volume: make(), k: make(), stageA: make(), stageB: make(), rate: make(), inverse: make() };
	};
	const U = faces(N + 1, N);
	const V = faces(N, N + 1);
	const cell = () => new Float64Array(N * N);
	const cells = { fill: cell(), mass: cell(), viscosity: cell(), count: cell(), density: cell(), distance: cell(), fluid: new Uint8Array(N * N), held: new Uint8Array(N * N), loose: new Uint8Array(N * N), kinds: new Uint8Array(N * N), kindsAcross: new Uint8Array(N * N), mixed: new Uint8Array(N * N), rhs: cell(), p: cell(), diagonal: cell(), normal: cell(), txx: cell(), tyy: cell() };
	const place = () => new Int32Array(N * N + 1), entry = () => new Float64Array(N * N + 1);
	const system = { slot: place(), list: place(), west: place(), east: place(), south: place(), north: place(), kw: entry(), ke: entry(), ks: entry(), kn: entry(), dg: entry(), b: entry(), x: entry(), r: entry(), z: entry(), d: entry(), q: entry(), factor: entry(), lw: entry(), ls: entry() };
	const corners = { shear: new Float64Array((N + 1) * (N + 1)), filling: new Float64Array((N + 1) * (N + 1)), txy: new Float64Array((N + 1) * (N + 1)) };
	const fine = { fill: new Float64Array(FINE * FINE), mass: new Float64Array(FINE * FINE) };
	const stats = { steps: 0, iterations: 0, solves: 0, released: 0, maxIterations: 0, unconverged: 0, worstResidual: 0, viscousStages: 0 };
	const spent = { transfer: 0, viscosity: 0, pressure: 0, advect: 0, separate: 0 };

	// Rows and columns past a wall repeat the last one: skipping them instead gives a one-sided gradient
	// that the affine transfer amplifies every step.
	const out = new Float64Array(3);
	function sample(field, columns, rows, offsetX, offsetY, px, py) {
		const fx = px / H - offsetX, fy = py / H - offsetY;
		const i0 = Math.floor(fx), j0 = Math.floor(fy), tx = fx - i0, ty = fy - j0;
		let value = 0, gx = 0, gy = 0;
		for (let dj = 0; dj < 2; dj += 1) {
			const j = Math.min(rows - 1, Math.max(0, j0 + dj));
			for (let di = 0; di < 2; di += 1) {
				const i = Math.min(columns - 1, Math.max(0, i0 + di));
				const wx = di ? tx : 1 - tx, wy = dj ? ty : 1 - ty, f = field[j * columns + i];
				value += wx * wy * f;
				gx += ((di ? 1 : -1) / H) * wy * f; gy += wx * ((dj ? 1 : -1) / H) * f;
			}
		}
		out[0] = value; out[1] = gx; out[2] = gy;
	}

	/** Mean density of the liquid around a point at the scale of one particle spacing; 0 where there is none. */
	const fineFill = fine.fill, fineMass = fine.mass;
	function mixture(px, py) {
		if (px < 0 || px > SIZE || py < 0 || py > SIZE) return 0;
		const fx = px * PER_SPACING - 0.5, fy = py * PER_SPACING - 0.5;
		const i0 = Math.floor(fx), j0 = Math.floor(fy), tx = fx - i0, ty = fy - j0;
		// i0 and j0 run from -1 to FINE - 1: columns and rows past a wall repeat the last one.
		const a = i0 < 0 ? 0 : i0, b = i0 + 1 > FINE - 1 ? FINE - 1 : i0 + 1;
		const r0 = (j0 < 0 ? 0 : j0) * FINE, r1 = (j0 + 1 > FINE - 1 ? FINE - 1 : j0 + 1) * FINE;
		const w00 = (1 - tx) * (1 - ty), w10 = tx * (1 - ty), w01 = (1 - tx) * ty, w11 = tx * ty;
		const fill = w00 * fineFill[r0 + a] + w10 * fineFill[r0 + b] + w01 * fineFill[r1 + a] + w11 * fineFill[r1 + b];
		if (!(fill > 1e-6)) return 0;
		return (w00 * fineMass[r0 + a] + w10 * fineMass[r0 + b] + w01 * fineMass[r1 + a] + w11 * fineMass[r1 + b]) / fill;
	}

	/** How fast the viscous stress changes the face velocities `u` and `v`: into the faces' `rate`. */
	function viscousRate(u, v) {
		const { normal, txx, tyy } = cells;
		const { shear, txy } = corners;
		const uRate = U.rate, vRate = V.rate, uInverse = U.inverse, vInverse = V.inverse;
		for (let j = 0; j < N; j += 1) {
			for (let i = 0; i < N; i += 1) {
				const c = j * N + i;
				txx[c] = normal[c] * (u[j * (N + 1) + i + 1] - u[j * (N + 1) + i]);
				tyy[c] = normal[c] * (v[c + N] - v[c]);
			}
		}
		for (let j = 1; j < N; j += 1) {
			for (let i = 1; i < N; i += 1) {
				const corner = j * (N + 1) + i;
				txy[corner] = shear[corner] > 0 ? shear[corner] * (u[corner] - u[corner - N - 1] + v[j * N + i] - v[j * N + i - 1]) : 0;
			}
		}
		for (let j = 0; j < N; j += 1) {
			for (let i = 1; i < N; i += 1) {
				const k = j * (N + 1) + i;
				uRate[k] = uInverse[k] * (txx[j * N + i] - txx[j * N + i - 1] + txy[k + N + 1] - txy[k]);
			}
		}
		for (let j = 1; j < N; j += 1) {
			for (let i = 0; i < N; i += 1) {
				const k = j * N + i, corner = j * (N + 1) + i;
				vRate[k] = vInverse[k] * (tyy[k] - tyy[k - N] + txy[corner + 1] - txy[corner]);
			}
		}
	}

	/**
	 * Viscosity as the divergence of the full stress mu (grad u + grad u^T), weighted by how much liquid
	 * each stress sample holds (Batty and Bridson 2008), so that a viscous liquid also resists being
	 * stretched or bent at its free surface and where it meets a thin liquid. Diffusing each velocity
	 * component on its own, as the first version did, leaves a viscous blob free to be pulled into threads.
	 * Normal stresses live in cells, shear stresses at cell corners; walls are free-slip. Explicit, with
	 * Runge-Kutta-Legendre stages (Meyer, Balsara and Aslam 2014): s stages cover s (s + 1) / 2 stable steps.
	 */
	function applyViscosity(dt) {
		const { fill, normal } = cells;
		const { shear, filling: cornerFill } = corners;
		const uRate = U.rate, vRate = V.rate;
		let any = false;
		for (let c = 0; c < N * N; c += 1) {
			// The viscosity of a cell is the mean over the particles it holds (such a cell has particle
			// weight on all four of its faces); how much liquid it holds is the smoothed filling.
			normal[c] = cells.count[c] > 0 ? ((2 * cells.viscosity[c]) / cells.count[c]) * Math.min(1, fill[c]) : 0;
			if (normal[c] > 0) any = true;
		}
		if (!any) return 0;
		shear.fill(0); cornerFill.fill(0);
		for (let j = 1; j < N; j += 1) {
			for (let i = 1; i < N; i += 1) {
				if (!(U.volume[j * (N + 1) + i] > 0) || !(U.volume[(j - 1) * (N + 1) + i] > 0) || !(V.volume[j * N + i] > 0) || !(V.volume[j * N + i - 1] > 0)) continue;
				// Shear passes from one liquid to the next in series: the thinner one decides (harmonic mean).
				let inverse = 0, count = 0, filling = 0;
				for (let around = 0; around < 4; around += 1) {
					const c = (j - (around >> 1)) * N + i - (around & 1);
					filling += fill[c];
					if (!(cells.count[c] > 0)) continue;
					count += 1;
					inverse += cells.viscosity[c] > 0 ? cells.count[c] / cells.viscosity[c] : Infinity;
				}
				if (count > 0 && inverse < Infinity) { cornerFill[j * (N + 1) + i] = Math.min(1, filling / 4); shear[j * (N + 1) + i] = (count / inverse) * cornerFill[j * (N + 1) + i]; }
			}
		}
		// Liquid mass per face, never less than half of what the fullest stress sample around it holds:
		// otherwise a face that one particle barely reaches would set the step for the whole grid.
		let stiffest = 0;
		for (let j = 0; j < N; j += 1) {
			for (let i = 1; i < N; i += 1) {
				const k = j * (N + 1) + i, left = j * N + i - 1, right = left + 1;
				if (!(U.volume[k] > 0)) { U.inverse[k] = 0; continue; }
				const held = Math.max(U.volume[k] / PER_CELL, 0.5 * Math.max(Math.min(1, fill[left]), Math.min(1, fill[right]), cornerFill[k], cornerFill[k + N + 1]));
				U.inverse[k] = U.volume[k] / (U.mass[k] * held * H * H);
				stiffest = Math.max(stiffest, U.inverse[k] * (2 * normal[left] + 2 * normal[right] + 4 * shear[k] + 4 * shear[k + N + 1]));
			}
		}
		for (let j = 1; j < N; j += 1) {
			for (let i = 0; i < N; i += 1) {
				const k = j * N + i, below = (j - 1) * N + i, above = below + N, corner = j * (N + 1) + i;
				if (!(V.volume[k] > 0)) { V.inverse[k] = 0; continue; }
				const held = Math.max(V.volume[k] / PER_CELL, 0.5 * Math.max(Math.min(1, fill[below]), Math.min(1, fill[above]), cornerFill[corner], cornerFill[corner + 1]));
				V.inverse[k] = V.volume[k] / (V.mass[k] * held * H * H);
				stiffest = Math.max(stiffest, V.inverse[k] * (2 * normal[below] + 2 * normal[above] + 4 * shear[corner] + 4 * shear[corner + 1]));
			}
		}
		if (!(stiffest > 0)) return 0;
		// Forward Euler is stable up to 2 / stiffest; s stages reach s (s + 1) / 2 times that.
		const reach = (dt * stiffest) / 1.8;
		const stages = Math.max(1, Math.ceil(0.5 * (Math.sqrt(1 + 8 * reach) - 1)));
		const weight = (2 * dt) / (stages * stages + stages);
		let beforeU = U.stageA, beforeV = V.stageA, nowU = U.stageB, nowV = V.stageB;
		beforeU.set(U.value); beforeV.set(V.value);
		viscousRate(beforeU, beforeV);
		for (let k = 0; k < nowU.length; k += 1) nowU[k] = beforeU[k] + weight * uRate[k];
		for (let k = 0; k < nowV.length; k += 1) nowV[k] = beforeV[k] + weight * vRate[k];
		for (let stage = 2; stage <= stages; stage += 1) {
			const keep = (2 * stage - 1) / stage, back = (1 - stage) / stage;
			viscousRate(nowU, nowV);
			for (let k = 0; k < nowU.length; k += 1) beforeU[k] = keep * nowU[k] + back * beforeU[k] + keep * weight * uRate[k];
			for (let k = 0; k < nowV.length; k += 1) beforeV[k] = keep * nowV[k] + back * beforeV[k] + keep * weight * vRate[k];
			[beforeU, nowU] = [nowU, beforeU]; [beforeV, nowV] = [nowV, beforeV];
		}
		U.value.set(nowU); V.value.set(nowV);
		return stages;
	}

	function walls() {
		for (let j = 0; j < N; j += 1) { U.value[j * (N + 1)] = 0; U.value[j * (N + 1) + N] = 0; }
		for (let i = 0; i < N; i += 1) { V.value[i] = 0; V.value[N * N + i] = 0; }
	}

	/** The density at a face no particle reaches, between two cells of which one at least is liquid. */
	function near(a, b) {
		return cells.fluid[a] ? cells.density[a] : cells.density[b];
	}

	/**
	 * Between a liquid cell and an air cell the pressure falls to zero at the surface, not at the air
	 * cell's centre: the fraction of the way at which the surface lies shortens the distance.
	 */
	function across(sharp, a, b) {
		const { fluid, distance } = cells;
		if (!sharp || (fluid[a] && fluid[b])) return 1;
		const inside = fluid[a] ? distance[a] : distance[b], outside = fluid[a] ? distance[b] : distance[a];
		return Math.max(0.1, Math.min(1, inside / (inside - outside)));
	}

	/**
	 * Solves for the pressure of the cells that carry it (`held`) and returns the residual relative to
	 * the right-hand side.
	 * The cells are packed into one list with their neighbours' places in it, so the solver's loops run
	 * without tests. Place `count` is a dummy that always holds zero. The list runs along the
	 * anti-diagonals of the grid (i + j rising). A cell's west and south neighbours then sit on the
	 * diagonal before its own and the cells of one diagonal do not depend on each other, so the
	 * processor works on several at once in the two sweeps of the preconditioner. Listed row by row,
	 * every cell waited for the one before it, and those two sweeps alone took a fifth of the whole
	 * simulation (ledger record 17).
	 */
	function solve(tolerance) {
		const { held, p, rhs, diagonal } = cells;
		const { slot, list, west, east, south, north, kw, ke, ks, kn, dg, b, x, r, z, d, q, factor, lw, ls } = system;
		const mic = options.preconditioner === 'mic', uk = U.k, vk = V.k;
		let count = 0;
		for (let sum = 0; sum <= 2 * N - 2; sum += 1) {
			for (let i = sum < N ? 0 : sum - N + 1, last = sum < N ? sum : N - 1; i <= last; i += 1) {
				const c = (sum - i) * N + i;
				if (held[c]) { slot[c] = count; list[count] = c; count += 1; }
			}
		}
		for (let m = 0; m < count; m += 1) {
			const c = list[m], i = c % N, j = (c - i) / N;
			const w = i > 0 && held[c - 1], e = i < N - 1 && held[c + 1], s = j > 0 && held[c - N], n = j < N - 1 && held[c + N];
			west[m] = w ? slot[c - 1] : count; kw[m] = w ? uk[j * (N + 1) + i] : 0;
			east[m] = e ? slot[c + 1] : count; ke[m] = e ? uk[j * (N + 1) + i + 1] : 0;
			south[m] = s ? slot[c - N] : count; ks[m] = s ? vk[j * N + i] : 0;
			north[m] = n ? slot[c + N] : count; kn[m] = n ? vk[(j + 1) * N + i] : 0;
			dg[m] = diagonal[c]; b[m] = rhs[c]; x[m] = p[c];
		}
		ke[count] = 0; kn[count] = 0; factor[count] = 0; x[count] = 0; z[count] = 0; d[count] = 0;
		// Modified incomplete Cholesky, level 0 (Bridson, "Fluid Simulation for Computer Graphics"):
		// about a fifth of the iterations of plain diagonal scaling on this grid. `lw` and `ls` are the
		// factor's west and south entries, kept for the forward sweep.
		if (mic) {
			for (let m = 0; m < count; m += 1) {
				const fw = factor[west[m]], fs = factor[south[m]], left = kw[m] * fw, below = ks[m] * fs;
				let pivot = dg[m] - left * left - below * below - 0.97 * (left * kn[west[m]] * fw + below * ke[south[m]] * fs);
				if (pivot < 0.25 * dg[m]) pivot = dg[m];
				factor[m] = 1 / Math.sqrt(pivot);
				lw[m] = left; ls[m] = below;
			}
		}
		// Start from the pressure at hand: the right-hand side changes little between steps.
		let norm0 = 0, norm = 0;
		for (let m = 0; m < count; m += 1) {
			const rm = b[m] - (dg[m] * x[m] - kw[m] * x[west[m]] - ke[m] * x[east[m]] - ks[m] * x[south[m]] - kn[m] * x[north[m]]);
			r[m] = rm; norm0 += b[m] * b[m]; norm += rm * rm;
		}
		const target = tolerance ** 2 * norm0;
		let iterations = 0;
		if (norm > target && norm0 > 0) {
			// z = M^-1 r in two sweeps (forward, then backward together with r.z), and d = z.
			let rz = 0;
			if (mic) {
				for (let m = 0; m < count; m += 1) z[m] = (r[m] + lw[m] * z[west[m]] + ls[m] * z[south[m]]) * factor[m];
				for (let m = count - 1; m >= 0; m -= 1) { const zm = (z[m] + factor[m] * (ke[m] * z[east[m]] + kn[m] * z[north[m]])) * factor[m]; z[m] = zm; rz += r[m] * zm; }
			} else {
				for (let m = 0; m < count; m += 1) { const zm = r[m] / dg[m]; z[m] = zm; rz += r[m] * zm; }
			}
			for (let m = 0; m < count; m += 1) d[m] = z[m];
			while (iterations < 600) {
				let dq = 0;
				for (let m = 0; m < count; m += 1) {
					const dm = d[m], qm = dg[m] * dm - kw[m] * d[west[m]] - ke[m] * d[east[m]] - ks[m] * d[south[m]] - kn[m] * d[north[m]];
					q[m] = qm; dq += dm * qm;
				}
				if (!(dq > 0)) break;
				const alpha = rz / dq;
				norm = 0;
				// The new pressure and residual, and in the same pass the forward sweep on the residual.
				if (mic) {
					for (let m = 0; m < count; m += 1) {
						x[m] += alpha * d[m];
						const rm = r[m] - alpha * q[m];
						r[m] = rm; norm += rm * rm;
						z[m] = (rm + lw[m] * z[west[m]] + ls[m] * z[south[m]]) * factor[m];
					}
				} else {
					for (let m = 0; m < count; m += 1) { x[m] += alpha * d[m]; const rm = r[m] - alpha * q[m]; r[m] = rm; norm += rm * rm; z[m] = rm / dg[m]; }
				}
				iterations += 1;
				if (!(norm > target)) break;
				let next = 0;
				if (mic) {
					for (let m = count - 1; m >= 0; m -= 1) { const zm = (z[m] + factor[m] * (ke[m] * z[east[m]] + kn[m] * z[north[m]])) * factor[m]; z[m] = zm; next += r[m] * zm; }
				} else {
					for (let m = 0; m < count; m += 1) next += r[m] * z[m];
				}
				const beta = next / rz;
				rz = next;
				for (let m = 0; m < count; m += 1) d[m] = z[m] + beta * d[m];
			}
		}
		for (let m = 0; m < count; m += 1) p[list[m]] = x[m];
		stats.iterations += iterations; stats.solves += 1;
		return norm0 > 0 ? Math.sqrt(norm / norm0) : 0;
	}

	/**
	 * A liquid cannot pull: where the solve wants suction to hold liquid together or against a wall,
	 * that cell is let go (zero pressure, free to thin out) and the rest is solved again. A cell let go
	 * that the flow squeezes (faster than 0.5 per second, well above the solver's noise) is taken back
	 * here. Returns how many were.
	 */
	function takeBack() {
		const { fluid, held, rhs, p } = cells;
		let changed = 0;
		for (let j = 0; j < N; j += 1) {
			for (let i = 0; i < N; i += 1) {
				const c = j * N + i;
				if (!fluid[c] || held[c]) continue;
				let squeeze = -rhs[c];
				if (i > 0 && held[c - 1]) squeeze -= U.k[j * (N + 1) + i] * p[c - 1];
				if (i < N - 1 && held[c + 1]) squeeze -= U.k[j * (N + 1) + i + 1] * p[c + 1];
				if (j > 0 && held[c - N]) squeeze -= V.k[j * N + i] * p[c - N];
				if (j < N - 1 && held[c + N]) squeeze -= V.k[(j + 1) * N + i] * p[c + N];
				if (squeeze < -0.5) { held[c] = 1; changed += 1; }
			}
		}
		return changed;
	}

	/**
	 * The pressure that keeps the liquid from being squeezed, and the velocities it leaves. No function is
	 * made in here or in the four above it: one made anew at every step is never compiled with its arrays
	 * known, and the conjugate gradients then ran 2.3 times slower (ledger record 17).
	 */
	function project(dt) {
		const { fill, fluid, held, loose, p, rhs, diagonal } = cells;
		const sharp = options.surface === 'sharp';
		// One coefficient per face: dt / (density h^2), zero at walls and between two air cells.
		U.k.fill(0); V.k.fill(0);
		for (let j = 0; j < N; j += 1) {
			for (let i = 1; i < N; i += 1) {
				const left = j * N + i - 1, right = left + 1, k = j * (N + 1) + i;
				if (fluid[left] || fluid[right]) U.k[k] = dt / ((U.volume[k] > 0 ? U.mass[k] / U.volume[k] : near(left, right)) * H * H * across(sharp, left, right));
			}
		}
		for (let j = 1; j < N; j += 1) {
			for (let i = 0; i < N; i += 1) {
				const below = (j - 1) * N + i, above = below + N, k = j * N + i;
				if (fluid[below] || fluid[above]) V.k[k] = dt / ((V.volume[k] > 0 ? V.mass[k] / V.volume[k] : near(below, above)) * H * H * across(sharp, below, above));
			}
		}
		for (let j = 0; j < N; j += 1) {
			for (let i = 0; i < N; i += 1) {
				const c = j * N + i;
				// Start from the cells that carried pressure in the previous step.
				held[c] = fluid[c] && !(loose[c] && !options.tension) ? 1 : 0;
				if (!fluid[c]) { rhs[c] = 0; p[c] = 0; loose[c] = 0; continue; }
				if (!held[c]) p[c] = 0;
				diagonal[c] = U.k[j * (N + 1) + i] + U.k[j * (N + 1) + i + 1] + V.k[j * N + i] + V.k[(j + 1) * N + i];
				const surface = (i > 0 && !fluid[c - 1]) || (i < N - 1 && !fluid[c + 1]) || (j > 0 && !fluid[c - N]) || (j < N - 1 && !fluid[c + N]);
				const divergence = (U.value[j * (N + 1) + i + 1] - U.value[j * (N + 1) + i] + V.value[(j + 1) * N + i] - V.value[j * N + i]) / H;
				// Where the particles have drifted denser or thinner than seeded, ask for a little divergence,
				// at a rate that does not depend on the step. Cells next to air are partly filled by nature,
				// so they are only ever asked to expand.
				const drift = Math.max(surface ? 0 : -0.5, Math.min(0.5, fill[c] - 1));
				rhs[c] = -divergence + (options.volumeSeconds > 0 ? drift / options.volumeSeconds : 0);
			}
		}
		const before = stats.iterations;
		if (!options.tension) takeBack();
		// While it is still being decided which cells pull, a rough solve is enough to see them; the
		// last solve, with the cells settled, is the accurate one.
		const rough = options.tension || options.releaseRounds === 0 || !(options.probeTolerance > options.tolerance) ? options.tolerance : options.probeTolerance;
		let residual = solve(rough);
		for (let round = 0; round < options.releaseRounds && !options.tension; round += 1) {
			let changed = 0;
			for (let c = 0; c < N * N; c += 1) {
				if (held[c] && p[c] < -1) { held[c] = 0; p[c] = 0; changed += 1; }
			}
			changed += takeBack();
			if (changed === 0) break;
			residual = solve(rough);
		}
		if (residual > options.tolerance) residual = solve(options.tolerance);
		if (options.releaseRounds < 3 && !options.tension) {
			for (let c = 0; c < N * N; c += 1) if (held[c] && p[c] < -1) held[c] = 0;
		}
		for (let c = 0; c < N * N; c += 1) {
			if (!fluid[c]) continue;
			if (!options.tension && p[c] < 0) p[c] = 0;
			loose[c] = held[c] ? 0 : 1;
			stats.released += loose[c];
		}
		stats.maxIterations = Math.max(stats.maxIterations, stats.iterations - before);
		stats.worstResidual = Math.max(stats.worstResidual, residual);
		if (residual > options.tolerance) stats.unconverged += 1;
		for (let j = 0; j < N; j += 1) {
			for (let i = 1; i < N; i += 1) {
				const left = j * N + i - 1, k = j * (N + 1) + i;
				if (U.k[k] > 0) U.value[k] -= U.k[k] * H * ((fluid[left + 1] ? p[left + 1] : 0) - (fluid[left] ? p[left] : 0));
			}
		}
		for (let j = 1; j < N; j += 1) {
			for (let i = 0; i < N; i += 1) {
				const below = (j - 1) * N + i, k = j * N + i;
				if (V.k[k] > 0) V.value[k] -= V.k[k] * H * ((fluid[below + N] ? p[below + N] : 0) - (fluid[below] ? p[below] : 0));
			}
		}
	}

	/**
	 * Faces the pressure solve did not touch. With the sharp surface, those right next to the liquid take the
	 * liquid's velocity whether or not particles reach them: they belong to the partly filled cells on top of
	 * the liquid, and left to gravity alone the particles there would sink into the liquid below. Faces
	 * further out keep what their particles brought (drops in flight), and empty ones take the mean of their
	 * neighbours so particles at the edge read something.
	 */
	const known = new Uint8Array((N + 1) * (N + 1)), layer = new Uint8Array((N + 1) * (N + 1));
	function extend(grid) {
		const { columns, rows, value, volume, k: solved } = grid;
		const sharp = options.surface === 'sharp', acrossX = columns === N + 1;
		for (let j = 0; j < rows; j += 1) {
			for (let i = 0; i < columns; i += 1) {
				const k = j * columns + i, wall = acrossX ? i === 0 || i === N : j === 0 || j === N;
				known[k] = (sharp ? solved[k] > 0 || (wall && volume[k] > 0) : volume[k] > 0) ? 1 : 0;
			}
		}
		// A face that carries particles follows the liquid next to it, with any wall face there counted
		// in. Next to a wall face alone it keeps its own velocity: otherwise the wall's zero would replace
		// it at every step and a single drop near a wall, above all in a corner, would never move again.
		const alone = sharp && !options.wallsHoldDrops;
		for (let sweep = 0; sweep < 2; sweep += 1) {
			layer.set(known);
			for (let j = 0; j < rows; j += 1) {
				for (let i = 0; i < columns; i += 1) {
					const k = j * columns + i;
					if (layer[k] || (sharp && sweep > 0 && volume[k] > 0)) continue;
					let sum = 0, total = 0, liquid = 0;
					if (i > 0 && layer[k - 1]) { sum += value[k - 1]; total += 1; if (solved[k - 1] > 0) liquid += 1; }
					if (i < columns - 1 && layer[k + 1]) { sum += value[k + 1]; total += 1; if (solved[k + 1] > 0) liquid += 1; }
					if (j > 0 && layer[k - columns]) { sum += value[k - columns]; total += 1; if (solved[k - columns] > 0) liquid += 1; }
					if (j < rows - 1 && layer[k + columns]) { sum += value[k + columns]; total += 1; if (solved[k + columns] > 0) liquid += 1; }
					if (total === 0 || (alone && sweep === 0 && volume[k] > 0 && liquid === 0)) continue;
					value[k] = sum / total; known[k] = 1;
				}
			}
		}
	}

	function step(dt, gx, gy) {
		const { n, x, y, vx, vy, cux, cuy, cvx, cvy, density, viscosity } = particles;
		let mark = performance.now(), now = mark;
		for (const grid of [U, V]) { grid.value.fill(0); grid.mass.fill(0); grid.volume.fill(0); grid.rate.fill(0); }
		cells.fill.fill(0); cells.mass.fill(0); cells.viscosity.fill(0); cells.count.fill(0); cells.fluid.fill(0);
		const several = kinds.length > 1 && options.driftSeconds > 0;
		if (several) { fine.fill.fill(0); fine.mass.fill(0); cells.kinds.fill(0); }
		const kind = particles.kind, cellKinds = cells.kinds, mixed = cells.mixed;
		// Particles to grid, written out weight by weight: this loop and the one that reads the grid back
		// are where a step spends most of its time. Rows and columns past a wall repeat the last one.
		const uValue = U.value, uMass = U.mass, uVolume = U.volume, vValue = V.value, vMass = V.mass, vVolume = V.volume;
		const cellFill = cells.fill, cellMass = cells.mass, cellCount = cells.count, cellViscosity = cells.viscosity;
		const share = 1 / PER_CELL, W = N + 1;
		for (let p = 0; p < n; p += 1) {
			const px = x[p] * PER_H, py = y[p] * PER_H, rho = density[p];
			const ui = Math.floor(px), ax = px - ui, hy = py - 0.5, hj = Math.floor(hy), ty = hy - hj;
			const r0 = hj < 0 ? 0 : hj, r1 = hj + 1 > N - 1 ? N - 1 : hj + 1;
			const vj = Math.floor(py), ay = py - vj, hx = px - 0.5, hi = Math.floor(hx), tx = hx - hi;
			const c0 = hi < 0 ? 0 : hi, c1 = hi + 1 > N - 1 ? N - 1 : hi + 1;
			// Horizontal velocity: faces (ui, r0) (ui + 1, r0) (ui, r1) (ui + 1, r1).
			{
				const w00 = (1 - ax) * (1 - ty), w10 = ax * (1 - ty), w01 = (1 - ax) * ty, w11 = ax * ty;
				const k00 = r0 * W + ui, k01 = r1 * W + ui, base = vx[p], sx = cux[p] * H, sy = cuy[p] * H, d0 = r0 - hy, d1 = r1 - hy;
				uVolume[k00] += w00; uMass[k00] += w00 * rho; uValue[k00] += w00 * rho * (base - sx * ax + sy * d0);
				uVolume[k00 + 1] += w10; uMass[k00 + 1] += w10 * rho; uValue[k00 + 1] += w10 * rho * (base + sx * (1 - ax) + sy * d0);
				uVolume[k01] += w01; uMass[k01] += w01 * rho; uValue[k01] += w01 * rho * (base - sx * ax + sy * d1);
				uVolume[k01 + 1] += w11; uMass[k01 + 1] += w11 * rho; uValue[k01 + 1] += w11 * rho * (base + sx * (1 - ax) + sy * d1);
			}
			// Vertical velocity: faces (c0, vj) (c1, vj) (c0, vj + 1) (c1, vj + 1).
			{
				const w00 = (1 - tx) * (1 - ay), w10 = tx * (1 - ay), w01 = (1 - tx) * ay, w11 = tx * ay;
				const k00 = vj * N + c0, k10 = vj * N + c1, base = vy[p], sx = cvx[p] * H, sy = cvy[p] * H, d0 = c0 - hx, d1 = c1 - hx;
				vVolume[k00] += w00; vMass[k00] += w00 * rho; vValue[k00] += w00 * rho * (base + sx * d0 - sy * ay);
				vVolume[k10] += w10; vMass[k10] += w10 * rho; vValue[k10] += w10 * rho * (base + sx * d1 - sy * ay);
				vVolume[k00 + N] += w01; vMass[k00 + N] += w01 * rho; vValue[k00 + N] += w01 * rho * (base + sx * d0 + sy * (1 - ay));
				vVolume[k10 + N] += w11; vMass[k10 + N] += w11 * rho; vValue[k10 + N] += w11 * rho * (base + sx * d1 + sy * (1 - ay));
			}
			// How full each cell is, and how heavy.
			{
				const w00 = (1 - tx) * (1 - ty) * share, w10 = tx * (1 - ty) * share, w01 = (1 - tx) * ty * share, w11 = tx * ty * share;
				cellFill[r0 * N + c0] += w00; cellMass[r0 * N + c0] += w00 * rho;
				cellFill[r0 * N + c1] += w10; cellMass[r0 * N + c1] += w10 * rho;
				cellFill[r1 * N + c0] += w01; cellMass[r1 * N + c0] += w01 * rho;
				cellFill[r1 * N + c1] += w11; cellMass[r1 * N + c1] += w11 * rho;
			}
			const home = (vj > N - 1 ? N - 1 : vj) * N + (ui > N - 1 ? N - 1 : ui);
			cellCount[home] += 1; cellViscosity[home] += viscosity[p];
			if (!several) continue;
			cellKinds[home] |= 1 << kind[p];
			// The same at the scale of one particle spacing, for the slip.
			const fx = x[p] * PER_SPACING - 0.5, fy = y[p] * PER_SPACING - 0.5, a0 = Math.floor(fx), b0 = Math.floor(fy), qx = fx - a0, qy = fy - b0;
			const e0 = a0 < 0 ? 0 : a0, e1 = a0 + 1 > FINE - 1 ? FINE - 1 : a0 + 1, f0 = (b0 < 0 ? 0 : b0) * FINE, f1 = (b0 + 1 > FINE - 1 ? FINE - 1 : b0 + 1) * FINE;
			const w00 = (1 - qx) * (1 - qy), w10 = qx * (1 - qy), w01 = (1 - qx) * qy, w11 = qx * qy;
			fineFill[f0 + e0] += w00; fineMass[f0 + e0] += w00 * rho;
			fineFill[f0 + e1] += w10; fineMass[f0 + e1] += w10 * rho;
			fineFill[f1 + e0] += w01; fineMass[f1 + e0] += w01 * rho;
			fineFill[f1 + e1] += w11; fineMass[f1 + e1] += w11 * rho;
		}
		if (several) {
			// Where only one liquid lies within two cells there is nothing for the slip to find: the
			// densities it looks up 1.5 spacings away come from particles at most 1.75 cells from the
			// particle. Marking the other cells here saves the lookups for most particles.
			const across = cells.kindsAcross;
			for (let j = 0; j < N; j += 1) {
				for (let i = 0; i < N; i += 1) {
					const c = j * N + i;
					across[c] = cellKinds[c] | (i > 0 ? cellKinds[c - 1] : 0) | (i > 1 ? cellKinds[c - 2] : 0) | (i < N - 1 ? cellKinds[c + 1] : 0) | (i < N - 2 ? cellKinds[c + 2] : 0);
				}
			}
			for (let j = 0; j < N; j += 1) {
				for (let i = 0; i < N; i += 1) {
					const c = j * N + i;
					const near = across[c] | (j > 0 ? across[c - N] : 0) | (j > 1 ? across[c - 2 * N] : 0) | (j < N - 1 ? across[c + N] : 0) | (j < N - 2 ? across[c + 2 * N] : 0);
					mixed[c] = (near & (near - 1)) !== 0 ? 1 : 0;
				}
			}
		}
		const sharp = options.surface === 'sharp';
		for (let c = 0; c < N * N; c += 1) {
			cells.density[c] = cells.fill[c] > 0 ? cells.mass[c] / cells.fill[c] : LIQUIDS.water.density;
			// The filling is the liquid seen through a tent one cell wide, so across a flat surface it runs
			// from 0 to 1 as 1/2 (1 - d)^2 on the air side and 1 - 1/2 (1 + d)^2 on the liquid side, where d
			// is the height of the cell centre above the surface in cells. Inverting that gives d to a
			// fraction of a cell; a cell is liquid when its centre lies below the surface.
			const f = Math.min(1, cells.fill[c]);
			cells.distance[c] = f <= 0.5 ? 1 - Math.sqrt(2 * f) : Math.sqrt(2 * (1 - f)) - 1;
			cells.fluid[c] = (sharp ? cells.distance[c] < 0 : cells.count[c] > 0) ? 1 : 0;
		}
		for (let k = 0; k < uValue.length; k += 1) uValue[k] = uVolume[k] > 0 ? uValue[k] / uMass[k] + dt * gx : 0;
		for (let k = 0; k < vValue.length; k += 1) vValue[k] = vVolume[k] > 0 ? vValue[k] / vMass[k] + dt * gy : 0;
		walls();
		now = performance.now(); spent.transfer += now - mark; mark = now;
		stats.viscousStages += applyViscosity(dt);
		walls();
		now = performance.now(); spent.viscosity += now - mark; mark = now;
		project(dt);
		extend(U);
		extend(V);
		walls();
		now = performance.now(); spent.pressure += now - mark; mark = now;
		const edge = 1e-6;
		const pull = Math.hypot(gx, gy);
		const slip = several && pull > 0 ? dt * options.driftSeconds : 0;
		const aheadX = slip > 0 ? (options.driftReach * SPACING * gx) / pull : 0, aheadY = slip > 0 ? (options.driftReach * SPACING * gy) / pull : 0;
		const affine = options.affine / H, half = 0.5 * dt, top = SIZE - edge;
		for (let p = 0; p < n; p += 1) {
			// Grid to particle: velocity and its gradient where the particle is ...
			const px = x[p] * PER_H, py = y[p] * PER_H;
			const ui = Math.floor(px), ax = px - ui, hy = py - 0.5, hj = Math.floor(hy), ty = hy - hj;
			const r0 = (hj < 0 ? 0 : hj) * W + ui, r1 = (hj + 1 > N - 1 ? N - 1 : hj + 1) * W + ui;
			const u00 = uValue[r0], u10 = uValue[r0 + 1], u01 = uValue[r1], u11 = uValue[r1 + 1];
			const up = (1 - ty) * (u00 + ax * (u10 - u00)) + ty * (u01 + ax * (u11 - u01));
			cux[p] = affine * ((1 - ty) * (u10 - u00) + ty * (u11 - u01)); cuy[p] = affine * ((1 - ax) * (u01 - u00) + ax * (u11 - u10));
			const vj = Math.floor(py), ay = py - vj, hx = px - 0.5, hi = Math.floor(hx), tx = hx - hi;
			const c0 = vj * N + (hi < 0 ? 0 : hi), c1 = vj * N + (hi + 1 > N - 1 ? N - 1 : hi + 1);
			const v00 = vValue[c0], v10 = vValue[c1], v01 = vValue[c0 + N], v11 = vValue[c1 + N];
			const vp = (1 - ay) * (v00 + tx * (v10 - v00)) + ay * (v01 + tx * (v11 - v01));
			cvx[p] = affine * ((1 - ay) * (v10 - v00) + ay * (v11 - v01)); cvy[p] = affine * ((1 - tx) * (v01 - v00) + tx * (v11 - v10));
			vx[p] = up; vy[p] = vp;
			// ... then move it with the velocity half a step ahead.
			let mx = x[p] + half * up, my = y[p] + half * vp;
			mx = (mx < edge ? edge : mx > top ? top : mx) * PER_H; my = (my < edge ? edge : my > top ? top : my) * PER_H;
			let um, vm;
			{
				const i = Math.floor(mx), a = mx - i, h = my - 0.5, j = Math.floor(h), t = h - j;
				const k0 = (j < 0 ? 0 : j) * W + i, k1 = (j + 1 > N - 1 ? N - 1 : j + 1) * W + i;
				um = (1 - t) * (uValue[k0] + a * (uValue[k0 + 1] - uValue[k0])) + t * (uValue[k1] + a * (uValue[k1 + 1] - uValue[k1]));
			}
			{
				const j = Math.floor(my), a = my - j, h = mx - 0.5, i = Math.floor(h), t = h - i;
				const k0 = j * N + (i < 0 ? 0 : i), k1 = j * N + (i + 1 > N - 1 ? N - 1 : i + 1);
				vm = (1 - a) * (vValue[k0] + t * (vValue[k1] - vValue[k0])) + a * (vValue[k0 + N] + t * (vValue[k1 + N] - vValue[k0 + N]));
			}
			let nx = x[p] + dt * um, ny = y[p] + dt * vm;
			if (slip > 0 && mixed[(vj > N - 1 ? N - 1 : vj) * N + (ui > N - 1 ? N - 1 : ui)] !== 0) {
				// A particle heavier than the liquid on both sides of it along gravity is a drop the grid
				// cannot see: let it sink. One lighter than both rises. A particle whose density lies between
				// the two sides sits on an interface the grid does resolve, stable or not, and is left to the
				// flow, so layers have to overturn by flowing and resting layers are not pushed apart.
				const below = mixture(x[p] + aheadX, y[p] + aheadY), above = mixture(x[p] - aheadX, y[p] - aheadY);
				const heavier = below > above ? below : above, lighter = above > 0 && below > 0 ? (below < above ? below : above) : heavier;
				if (below > 0 && density[p] > heavier) {
					const relative = (density[p] - heavier) / heavier;
					nx += slip * gx * relative; ny += slip * gy * relative;
				} else if (above > 0 && density[p] < lighter) {
					const relative = (lighter - density[p]) / lighter;
					nx -= slip * gx * relative; ny -= slip * gy * relative;
				}
			}
			x[p] = nx < edge ? edge : nx > top ? top : nx; y[p] = ny < edge ? edge : ny > top ? top : ny;
		}
		now = performance.now(); spent.advect += now - mark; mark = now;
		stats.steps += 1;
	}

	/**
	 * The lab's sub-cell redistribution, once per 1/120 s update: pairs closer than a fraction of the
	 * spacing are pushed apart (never pulled together), mirror images keep particles off the walls, and
	 * near a free surface nothing is pushed outward. The grid only sees four particles per cell on
	 * average; without this they bunch up and leave holes.
	 */
	const pairs = { starts: new Uint32Array(FINE * FINE + 1), cursor: new Uint32Array(FINE * FINE), items: new Uint32Array(CAPACITY), home: new Uint32Array(CAPACITY), shiftX: particle(), shiftY: particle(), pushX: particle(), pushY: particle(), deep: new Uint8Array(N * N) };
	function separate() {
		const { n, x, y, vx, vy, cux, cuy, cvx, cvy } = particles;
		const rest = options.separation * SPACING, rest2 = rest * rest, limit = 0.25 * SPACING, strength = options.separationStrength;
		const { starts, cursor, items, home, shiftX, shiftY, pushX, pushY, deep } = pairs;
		starts.fill(0);
		for (let p = 0; p < n; p += 1) {
			home[p] = Math.min(FINE - 1, Math.floor(y[p] * PER_SPACING)) * FINE + Math.min(FINE - 1, Math.floor(x[p] * PER_SPACING));
			starts[home[p] + 1] += 1;
		}
		for (let c = 0; c < FINE * FINE; c += 1) { starts[c + 1] += starts[c]; cursor[c] = starts[c]; }
		for (let p = 0; p < n; p += 1) items[cursor[home[p]]++] = p;
		// Cells with liquid all around: nothing there can be pushed out of the liquid.
		for (let j = 0; j < N; j += 1) {
			for (let i = 0; i < N; i += 1) {
				let full = 1;
				for (let oy = j > 0 ? j - 1 : 0; oy <= j + 1 && oy < N && full; oy += 1) {
					for (let ox = i > 0 ? i - 1 : 0; ox <= i + 1 && ox < N; ox += 1) if (cells.fill[oy * N + ox] < 0.9) { full = 0; break; }
				}
				deep[j * N + i] = full;
			}
		}
		// Every pair of real particles once, pushing both: the buckets of one row lie next to each other in
		// `items`, so a particle looks at the rest of its own bucket and the next one, then at three
		// buckets of the row above.
		pushX.fill(0, 0, n); pushY.fill(0, 0, n);
		for (let entry = 0; entry < n; entry += 1) {
			const p = items[entry], px = x[p], py = y[p], bx = home[p] % FINE, by = (home[p] - bx) / FINE;
			const right = bx < FINE - 1 ? bx + 1 : bx;
			let ax = 0, ay = 0;
			for (let row = 0; row < 2; row += 1) {
				if (row === 1 && by === FINE - 1) break;
				const from = row === 0 ? entry + 1 : starts[(by + 1) * FINE + (bx > 0 ? bx - 1 : 0)], to = starts[(by + row) * FINE + right + 1];
				for (let other = from; other < to; other += 1) {
					const q = items[other];
					const offX = px - x[q], offY = py - y[q], distance2 = offX * offX + offY * offY;
					if (distance2 >= rest2) continue;
					const distance = Math.sqrt(distance2);
					if (distance > 1e-6 * rest) {
						const scale = (0.5 * (rest - distance)) / distance, sx = scale * offX, sy = scale * offY;
						ax += sx; ay += sy; pushX[q] -= sx; pushY[q] -= sy;
					} else {
						// On top of each other: apart along x, the later particle to the right.
						const sx = 0.5 * (rest - distance) * (p > q ? 1 : -1);
						ax += sx; pushX[q] -= sx;
					}
				}
			}
			pushX[p] += ax; pushY[p] += ay;
		}
		for (let p = 0; p < n; p += 1) {
			const px = x[p], py = y[p];
			const wallX = px < 0.5 * SIZE ? 0 : SIZE, wallY = py < 0.5 * SIZE ? 0 : SIZE;
			const nearX = Math.abs(px - wallX) < rest, nearY = Math.abs(py - wallY) < rest;
			let dx = pushX[p], dy = pushY[p];
			if (nearX || nearY) {
				// Close to a wall: the images of the neighbours (and of the particle itself) in that wall push too.
				const bx = home[p] % FINE, by = (home[p] - bx) / FINE;
				for (let oy = by > 0 ? by - 1 : 0; oy <= by + 1 && oy < FINE; oy += 1) {
					const from = starts[oy * FINE + (bx > 0 ? bx - 1 : 0)], to = starts[oy * FINE + (bx < FINE - 1 ? bx + 1 : bx) + 1];
					for (let entry = from; entry < to; entry += 1) {
						const q = items[entry];
						for (let mirror = 1; mirror < 4; mirror += 1) {
							if (((mirror & 1) !== 0 && !nearX) || ((mirror & 2) !== 0 && !nearY)) continue;
							const offX = px - ((mirror & 1) !== 0 ? 2 * wallX - x[q] : x[q]), offY = py - ((mirror & 2) !== 0 ? 2 * wallY - y[q] : y[q]);
							const distance2 = offX * offX + offY * offY;
							if (distance2 >= rest2) continue;
							const distance = Math.sqrt(distance2);
							if (distance > 1e-6 * rest) { const scale = (0.5 * (rest - distance)) / distance; dx += scale * offX; dy += scale * offY; }
							else dx += 0.5 * (rest - distance) * (p > q ? 1 : -1);
						}
					}
				}
			}
			dx *= strength; dy *= strength;
			if ((dx !== 0 || dy !== 0) && !deep[Math.min(N - 1, Math.floor(py * PER_H)) * N + Math.min(N - 1, Math.floor(px * PER_H))]) {
				sample(cells.fill, N, N, 0.5, 0.5, px, py);
				const slope = Math.sqrt(out[1] * out[1] + out[2] * out[2]);
				if (out[0] < 0.9 && slope > 1e-6) {
					const outward = -(dx * out[1] + dy * out[2]) / slope;
					if (outward > 0) { dx += (outward * out[1]) / slope; dy += (outward * out[2]) / slope; }
				}
			}
			const length = Math.sqrt(dx * dx + dy * dy);
			if (length > limit) { dx *= limit / length; dy *= limit / length; }
			shiftX[p] = dx; shiftY[p] = dy;
		}
		for (let p = 0; p < n; p += 1) {
			if (shiftX[p] === 0 && shiftY[p] === 0) continue;
			const nx = Math.min(SIZE - 1e-6, Math.max(1e-6, x[p] + shiftX[p])), ny = Math.min(SIZE - 1e-6, Math.max(1e-6, y[p] + shiftY[p]));
			const ax = nx - x[p], ay = ny - y[p];
			// Stay on the particle's own velocity field: v(x + d) = v + C d.
			vx[p] += cux[p] * ax + cuy[p] * ay; vy[p] += cvx[p] * ax + cvy[p] * ay;
			x[p] = nx; y[p] = ny;
		}
	}

	/** The lab's measures (src/lib/mpm/scenes/si-liquids-diagnostics.ts) plus the volume the liquid takes up. */
	function diagnostics() {
		const { n, x, y, vx, vy, kind, density } = particles;
		const radius = 2 * SPACING, radius2 = radius * radius, kernel = (4 / (Math.PI * radius2)) * SPACING * SPACING;
		const side = Math.ceil(SIZE / radius);
		const bucket = (p) => Math.min(side - 1, Math.floor(y[p] / radius)) * side + Math.min(side - 1, Math.floor(x[p] / radius));
		const starts = new Uint32Array(side * side + 1);
		for (let p = 0; p < n; p += 1) starts[bucket(p) + 1] += 1;
		for (let c = 0; c < side * side; c += 1) starts[c + 1] += starts[c];
		const cursor = starts.slice(0, side * side), sorted = new Uint32Array(n);
		for (let p = 0; p < n; p += 1) sorted[cursor[bucket(p)]++] = p;
		const perKind = kinds.map((entry) => ({ name: entry.name, count: 0, height: 0, purity: 0, speed2: 0 }));
		const packing = [], heights = new Float64Array(n), strips = Array.from({ length: N }, () => []);
		let height = 0, kinetic = 0, potential = 0, speed2 = 0, fastest = 0;
		for (let p = 0; p < n; p += 1) {
			const bx = Math.min(side - 1, Math.floor(x[p] / radius)), by = Math.min(side - 1, Math.floor(y[p] / radius));
			let sum = 0, same = 0, total = 0, sectors = 0;
			for (let oy = Math.max(0, by - 1); oy <= Math.min(side - 1, by + 1); oy += 1) {
				for (let ox = Math.max(0, bx - 1); ox <= Math.min(side - 1, bx + 1); ox += 1) {
					for (let entry = starts[oy * side + ox]; entry < starts[oy * side + ox + 1]; entry += 1) {
						const other = sorted[entry], dx = x[other] - x[p], dy = y[other] - y[p], distance2 = dx * dx + dy * dy;
						if (distance2 >= radius2) continue;
						const falloff = 1 - distance2 / radius2;
						sum += kernel * falloff * falloff * falloff; total += 1;
						if (kind[other] === kind[p]) same += 1;
						if (other !== p) sectors |= 1 << (Math.floor(((Math.atan2(dy, dx) + Math.PI) / (2 * Math.PI)) * 8 + 0.5) & 7);
					}
				}
			}
			const inside = x[p] >= radius && x[p] <= SIZE - radius && y[p] >= radius && y[p] <= SIZE - radius;
			if (inside && sectors === 0xff) packing.push(1 / sum);
			const v2 = vx[p] * vx[p] + vy[p] * vy[p], own = perKind[kind[p]];
			own.count += 1; own.height += y[p]; own.purity += same / total; own.speed2 += v2;
			height += y[p]; speed2 += v2; fastest = Math.max(fastest, v2); heights[p] = y[p];
			kinetic += 0.5 * density[p] * SPACING * SPACING * v2; potential += density[p] * SPACING * SPACING * G * y[p];
			strips[Math.min(N - 1, Math.floor(x[p] / H))].push(y[p]);
		}
		let envelope = 0;
		for (const strip of strips) {
			if (strip.length === 0) continue;
			strip.sort((a, b) => a - b);
			envelope += (strip[Math.min(strip.length - 1, Math.floor(strip.length * 0.98))] / 0.98) * H;
		}
		heights.sort();
		packing.sort((a, b) => a - b);
		const at = (values, fraction) => values[Math.min(values.length - 1, Math.max(0, Math.ceil(fraction * values.length) - 1))];
		return {
			centroidMm: (height / n) * 1000, heightP99Mm: at(heights, 0.99) * 1000, envelope: envelope / (n * SPACING * SPACING),
			rmsSpeed: Math.sqrt(speed2 / n), maximumSpeed: Math.sqrt(fastest),
			// Per metre of depth; the potential energy is only meaningful while gravity points down.
			kineticMj: kinetic * 1000, potentialMj: potential * 1000,
			packing: packing.length === 0 ? null : { p01: at(packing, 0.01), p10: at(packing, 0.1), median: at(packing, 0.5), p90: at(packing, 0.9), p99: at(packing, 0.99), samples: packing.length },
			liquids: perKind.map((entry) => ({ name: entry.name, particles: entry.count, heightMm: (entry.height / entry.count) * 1000, purity: entry.purity / entry.count, rmsSpeed: Math.sqrt(entry.speed2 / entry.count) }))
		};
	}

	let time = 0, updates = 0;

	/**
	 * Advances one update of 1/120 s in as many steps as the liquid's speed asks for, then spreads the
	 * particles. `gravityAt(time)` gives the body force for each step. Returns the number of steps.
	 */
	function update(gravityAt) {
		const { vx, vy } = particles;
		let remaining = MACRO;
		let steps = 0;
		while (remaining > 1e-12) {
			const [gx, gy] = gravityAt(time);
			let fastest = 0;
			let checksum = 0;
			for (let p = 0; p < particles.n; p += 1) { const v2 = vx[p] * vx[p] + vy[p] * vy[p]; checksum += v2; if (v2 > fastest) fastest = v2; }
			if (!Number.isFinite(checksum)) throw new Error(`failed at t=${time.toFixed(4)}: a velocity is not finite`);
			let dt = Math.min(remaining, MACRO / options.stepsAtLeast, (options.courant * H) / Math.max(Math.sqrt(fastest) + Math.hypot(gx, gy) * MACRO, 1e-9));
			if (remaining - dt < 1e-9 || (options.stepsAtMost > 0 && steps >= options.stepsAtMost - 1)) dt = remaining;
			step(dt, gx, gy);
			remaining -= dt; time += dt; steps += 1;
			if (steps > 5000) throw new Error(`failed at t=${time.toFixed(4)} (${steps} steps in one update)`);
		}
		updates += 1;
		if (options.separation > 0 && updates % options.separationEvery === 0) { const before = performance.now(); separate(); spent.separate += performance.now() - before; }
		return steps;
	}

	/** Every array of the box, to wipe when a simulation starts. */
	const arrays = [U, V, cells, system, corners, fine, pairs, particles].flatMap((group) => Object.values(group).filter((value) => ArrayBuffer.isView(value)));
	arrays.push(known, layer, out);
	let generation = 0;

	/** Starts the box over with these options and returns the handle of the new simulation. */
	return function start(userOptions) {
		generation += 1;
		const mine = generation;
		const live = () => { if (mine !== generation) throw new Error('this simulation was replaced by a newer one: the module keeps one box'); };
		const fresh = { ...defaults(), ...userOptions };
		for (const key of Object.keys(options)) if (!(key in fresh)) delete options[key];
		for (const key of Object.keys(fresh)) options[key] = fresh[key];
		kinds.length = 0;
		for (const name of options.liquids) kinds.push({ name, density: LIQUIDS[name].density, viscosity: (options.viscosity[name] ?? LIQUIDS[name].viscosity) * options.viscosityScale });
		// Nothing of the simulation before is left: a start gives the same particles, bit for bit, as the first.
		for (const array of arrays) array.fill(0);
		for (const key of Object.keys(stats)) stats[key] = 0;
		for (const key of Object.keys(spent)) spent[key] = 0;
		time = 0; updates = 0;
		seed();
		const { n } = particles;
		const state = { n };
		for (const [name, array] of Object.entries(particles)) if (ArrayBuffer.isView(array)) state[name] = array.subarray(0, n);
		return {
			/** The options, liquids and counters are the box's own: they change when a newer simulation starts. */
			options, kinds, stats, spent,
			/** The particles as arrays of their number (`n`): positions, velocities, velocity gradients, liquid, density, viscosity. */
			state,
			/** The box in metres: its side, a grid cell and the seeded particle spacing. */
			box: { size: SIZE, cell: H, spacing: SPACING },
			/** Density (kg/m^3) and dynamic viscosity (Pa s) of every liquid the prototype knows. */
			liquids: LIQUIDS,
			/** Simulated seconds so far. */
			get time() { return time; },
			/** The body force the scenario prescribes at a time, as [x, y] in m/s^2 with y up. */
			scheduledGravity: gravity,
			/** One update of 1/120 s; `gravityAt(time)` gives the body force for each of its steps. Returns the number of steps. */
			update(gravityAt = gravity) { live(); return update(gravityAt); },
			/** Changes one liquid's dynamic viscosity (Pa s, before `viscosityScale`) while the simulation runs. */
			setViscosity(name, value) {
				live();
				const index = kinds.findIndex((entry) => entry.name === name);
				if (index < 0) return;
				kinds[index].viscosity = value * options.viscosityScale;
				for (let p = 0; p < n; p += 1) if (particles.kind[p] === index) particles.viscosity[p] = kinds[index].viscosity;
			},
			/** The lab's measures of the current state. */
			diagnostics() { live(); return diagnostics(); }
		};
	};
}

/** Runs one scenario from start to end and returns what the ledger records: steps, solver work, time and the lab's measures. */
export function run(userOptions = {}) {
	const simulation = createSimulation(userOptions);
	const { options, kinds, state, stats, spent } = simulation;
	const perMacro = [];
	const samples = [{ time: 0, ...simulation.diagnostics() }];
	const snapshots = [], track = [];
	const sampleTimes = [...new Set([...Array.from({ length: Math.floor(options.seconds / 0.25 + 1e-9) }, (_, index) => (index + 1) * 0.25), ...options.sampleAt])].sort((a, b) => a - b);
	const snapshotTimes = [...options.snapshotAt].sort((a, b) => a - b);
	const copy = (time) => ({ time, x: Array.from(state.x), y: Array.from(state.y), kind: Array.from(state.kind) });
	if (snapshotTimes[0] === 0) { snapshots.push(copy(0)); snapshotTimes.shift(); }
	const started = performance.now();
	const updateMs = [];
	let measuring = 0;
	while (simulation.time < options.seconds - 1e-9) {
		const updateStarted = performance.now();
		perMacro.push(simulation.update());
		const time = simulation.time;
		const pause = performance.now();
		updateMs.push(pause - updateStarted);
		if (options.track) {
			let sx = 0, sy = 0, kinetic = 0;
			for (let p = 0; p < state.n; p += 1) { sx += state.x[p]; sy += state.y[p]; kinetic += 0.5 * state.density[p] * SPACING * SPACING * (state.vx[p] * state.vx[p] + state.vy[p] * state.vy[p]); }
			track.push([time, (sx / state.n) * 1000, (sy / state.n) * 1000, kinetic * 1000]);
		}
		if (sampleTimes.length > 0 && time >= sampleTimes[0] - 1e-9) { samples.push({ time: sampleTimes.shift(), ...simulation.diagnostics() }); }
		if (snapshotTimes.length > 0 && time >= snapshotTimes[0] - 1e-9) snapshots.push(copy(snapshotTimes.shift()));
		measuring += performance.now() - pause;
	}
	const wall = (performance.now() - started - measuring) / 1000;
	perMacro.sort((a, b) => a - b);
	updateMs.sort((a, b) => a - b);
	const tail = samples.filter((entry) => entry.time >= options.seconds - 0.5 - 1e-9);
	const mean = (pick) => tail.reduce((sum, entry) => sum + pick(entry), 0) / tail.length;
	const f = (value, digits) => value.toFixed(digits);
	const first = samples[0], last = samples[samples.length - 1];
	const total = spent.transfer + spent.viscosity + spent.pressure + spent.advect + spent.separate;
	const result = {
		scenario: options.scenario, liquids: options.liquids, arrangement: options.arrangement, particles: state.n,
		stepsPerUpdate: { median: perMacro[perMacro.length >> 1], p95: perMacro[Math.floor(perMacro.length * 0.95)], maximum: perMacro[perMacro.length - 1], mean: stats.steps / perMacro.length },
		solver: { meanIterations: stats.iterations / stats.steps, solvesPerStep: stats.solves / stats.steps, releasedCellsPerStep: stats.released / stats.steps, maxIterations: stats.maxIterations, unconverged: stats.unconverged, worstResidual: stats.worstResidual, viscousStagesPerStep: stats.viscousStages / stats.steps },
		wallSecondsPerSimulatedSecond: wall / options.seconds, microsecondsPerStep: (wall * 1e6) / stats.steps,
		// Wall time of one 1/120 s update; 8.33 ms is real time.
		updateMilliseconds: { median: updateMs[updateMs.length >> 1], p95: updateMs[Math.floor(updateMs.length * 0.95)], p99: updateMs[Math.floor(updateMs.length * 0.99)], maximum: updateMs[updateMs.length - 1] },
		share: { transfer: spent.transfer / total, viscosity: spent.viscosity / total, pressure: spent.pressure / total, advect: spent.advect / total, separate: spent.separate / total },
		centroidMm: mean((entry) => entry.centroidMm), envelope: mean((entry) => entry.envelope), kineticMj: last.kineticMj,
		start: first, end: last, samples: options.trace ? samples : undefined, snapshots: snapshots.length > 0 ? snapshots : undefined, track: options.track ? track : undefined
	};
	result.text =
		`${options.scenario} ${options.liquids.join('+')}${options.arrangement === 'layered' ? '' : ` ${options.arrangement}`} n=${state.n}: steps/update ${result.stepsPerUpdate.median}/${result.stepsPerUpdate.p95}/${result.stepsPerUpdate.maximum} (mean ${f(result.stepsPerUpdate.mean, 2)}), ` +
		`CG ${f(result.solver.meanIterations, 1)}/${stats.maxIterations} in ${f(result.solver.solvesPerStep, 2)} solves, unconverged ${stats.unconverged}, viscous ${f(result.solver.viscousStagesPerStep, 1)} stages/step, wall ${f(result.wallSecondsPerSimulatedSecond, 2)} s/sim-s (${f(result.microsecondsPerStep, 0)} us/step; update ${f(result.updateMilliseconds.median, 1)}/${f(result.updateMilliseconds.p95, 1)}/${f(result.updateMilliseconds.maximum, 1)} ms; ` +
		`transfer ${f(result.share.transfer * 100, 0)}% viscosity ${f(result.share.viscosity * 100, 0)}% pressure ${f(result.share.pressure * 100, 0)}% advect ${f(result.share.advect * 100, 0)}% separate ${f(result.share.separate * 100, 0)}%)\n` +
		`   centroid ${f(result.centroidMm, 2)} mm, envelope ${f(result.envelope, 3)}, p99 height ${f(last.heightP99Mm, 1)} mm, packing ${last.packing ? `${f(last.packing.p01, 2)}/${f(last.packing.median, 3)}/${f(last.packing.p99, 2)}` : '-'}, rms ${f(last.rmsSpeed * 1000, 1)} mm/s, kinetic ${f(last.kineticMj, 1)} mJ` +
		(kinds.length > 1 ? `\n   ${last.liquids.map((liquid, index) => `${liquid.name}: height ${f(first.liquids[index].heightMm, 0)}→${f(liquid.heightMm, 0)} mm, purity ${f(first.liquids[index].purity, 2)}→${f(liquid.purity, 2)}`).join(' | ')}` : '');
	return result;
}

if (typeof process !== 'undefined' && process.argv?.[1]?.endsWith('mac-apic.mjs')) {
	console.log(run(JSON.parse(process.argv[2] ?? '{}')).text);
}
