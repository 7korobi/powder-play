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
// Since ledger record 22 the outer wall may also be a circle (`shape`), pipes may carry liquid from
// inlets to outlets anywhere in the box (`pipes` on a simulation's handle), and helper threads may share
// the loops over the particles (`shareMemory`, `serveHelper`); check-solver.mjs checks all three.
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
/** The area one particle stands for. */
const AREA = SPACING * SPACING;
/** Pipes and their ports (see `pipes` in `build`): how many the box holds, and how many cells one port may cover. */
const MOST_PIPES = 4;
const MOST_PORTS = 8;
const PORT_CELLS = 192;
const MOST_KINDS = 4;
const INVERTED_TILT = 0.005;
/** The round wall (`shape: 'circle'`): the largest circle that fits in the box. */
const CENTRE = 0.5 * SIZE;
const RADIUS = 0.5 * SIZE;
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
	shared ??= build(sharedMemory);
	return shared(userOptions);
}

/**
 * Threads (ledger record 22). The particles and the grids can lie in memory that several threads
 * see: the thread that runs the simulation then hands the two loops over the particles (particles to
 * grid, grid to particles) out in pieces, to itself and to helper threads, and the result is the same
 * as without helpers, bit for bit, whoever takes which piece.
 *   shareMemory(memory)        on the thread that simulates, before its first createSimulation;
 *   serveHelper(memory, index) on each helper thread: it then works for the other and never returns.
 * `memory` is one SharedArrayBuffer of MEMORY_BYTES. How many helpers work, and whether they keep
 * spinning between pieces or sleep, is set on the simulation's handle (`threads.use`).
 */
export const MEMORY_BYTES = 3 << 20;
let sharedMemory = null;
export function shareMemory(memory) {
	if (shared) throw new Error('shareMemory comes before the first createSimulation: the box is already made');
	if (!(memory instanceof SharedArrayBuffer) || memory.byteLength < MEMORY_BYTES) throw new Error(`shareMemory takes a SharedArrayBuffer of ${MEMORY_BYTES} bytes`);
	sharedMemory = memory;
}

/** On a helper thread: builds the box on the simulating thread's memory and works for it. Never returns. */
export function serveHelper(memory, index) {
	if (shared) throw new Error('this thread already holds a box of its own');
	if (!(memory instanceof SharedArrayBuffer)) throw new Error('serveHelper takes the SharedArrayBuffer given to shareMemory');
	shared = build(memory);
	shared.serve(index);
}

/** Every option with its default. */
function defaults() {
	return {
		scenario: 'down',
		/** The outer wall: 'box', the square of the lab, or 'circle', the largest circle that fits in it. */
		shape: 'box',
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
		/**
		 * true cuts the two loops over the particles into the pieces that helper threads would take
		 * (see `crew` in `build`) and runs them on this thread: the result has to be the same, bit for bit.
		 */
		pieces: false,
	};
}

/**
 * Makes the box (its arrays and the functions that work on them) and returns the function that starts
 * a simulation in it. With `memory`, the particles and the grids lie in it, at the same places for
 * every thread that builds the box on it.
 */
function build(memory = null) {
	const options = defaults();
	const kinds = [];
	// What the loops over the particles need to know of the step in hand (see `scatter`): where every thread can read it.
	const job = memory ? new Float64Array(memory, 512, 16) : new Float64Array(16);
	const J_N = 0, J_SEVERAL = 1, J_DT = 2, J_GX = 3, J_GY = 4, J_DRIFT = 5, J_REACH = 6, J_AFFINE = 7, J_ROUND = 8, J_REST = 9, J_STRENGTH = 10;
	// The first kilobyte of shared memory is the threads' own (see `crew`); the arrays follow, each on a multiple of 64 bytes.
	let taken = 1024;
	const take = (Type, length) => {
		if (!memory) return new Type(length);
		const array = new Type(memory, taken, length);
		taken = Math.ceil((taken + length * Type.BYTES_PER_ELEMENT) / 64) * 64;
		if (taken > memory.byteLength) throw new Error('the shared memory is too small for the box');
		return array;
	};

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
	const particle = () => take(Float64Array, CAPACITY);
	const particles = {
		n: 0, x: particle(), y: particle(), vx: particle(), vy: particle(),
		cux: particle(), cuy: particle(), cvx: particle(), cvy: particle(),
		kind: take(Uint8Array, CAPACITY), density: particle(), viscosity: particle()
	};

	/**
	 * The same in the round wall. A square lattice cut off by a circle leaves gaps along it that the
	 * liquid would first have to settle into, so the two rows of particles next to the wall follow the
	 * wall as rings and the lattice starts inside them. `fill` is the share of the circle's area; the
	 * liquids take equal shares of the particles, by height (or from left to right as columns).
	 */
	function seedRound() {
		const column = options.scenario === 'column';
		let seedValue = 0x2468ace1;
		const random = () => ((seedValue = (Math.imul(seedValue, 1664525) + 1013904223) >>> 0) / 4294967296 - 0.5) * 0.2;
		const px = [], py = [];
		const lattice2 = (RADIUS - 2.1 * SPACING) ** 2;
		for (let row = 0; row < FINE; row += 1) {
			for (let col = 0; col < FINE; col += 1) {
				const ox = (col + 0.5) * SPACING - CENTRE, oy = (row + 0.5) * SPACING - CENTRE;
				if (ox * ox + oy * oy > lattice2) continue;
				px.push((col + 0.5 + random()) * SPACING); py.push((row + 0.5 + random()) * SPACING);
			}
		}
		for (const depth of [1.5, 0.5]) {
			const radius = RADIUS - depth * SPACING, count = Math.round((2 * Math.PI * radius) / SPACING);
			for (let index = 0; index < count; index += 1) {
				const angle = (2 * Math.PI * (index + 0.5 * depth)) / count - 0.5 * Math.PI, along = random() * SPACING, inward = Math.abs(random()) * SPACING;
				px.push(CENTRE + (radius - inward) * Math.cos(angle) - along * Math.sin(angle)); py.push(CENTRE + (radius - inward) * Math.sin(angle) + along * Math.cos(angle));
			}
		}
		// From the bottom up, row by row as in the box: the memory then runs along the grid's rows.
		const places = px.map((_, index) => index).sort((a, b) => Math.floor(py[a] / SPACING) - Math.floor(py[b] / SPACING) || px[a] - px[b]);
		const heights = Float64Array.from(py).sort();
		const level = column ? 0.5 * SIZE : heights[Math.min(heights.length - 1, Math.max(0, Math.round(options.fill * heights.length) - 1))] + 1e-9;
		const chosen = places.filter((index) => py[index] <= level + (options.tilt * (px[index] - CENTRE)) / CENTRE && (!column || px[index] < 0.5 * SIZE));
		const n = chosen.length;
		const s = particles;
		s.n = n;
		const stable = kinds.map((_, index) => index).sort((a, b) => kinds[b].density - kinds[a].density);
		const order = options.arrangement === 'inverted' ? [...stable].reverse() : options.arrangement === 'columns' ? kinds.map((_, index) => index) : stable;
		const bands = kinds.length;
		// Equal shares by rank: of the height (less the half wave that starts an inverted stack turning), or of x.
		const measure = (index) => options.arrangement === 'columns' ? px[index] : py[index] - (options.arrangement === 'inverted' ? INVERTED_TILT * Math.cos((Math.PI * px[index]) / SIZE) : 0);
		const rank = new Uint32Array(px.length);
		[...chosen].sort((a, b) => measure(a) - measure(b)).forEach((index, position) => { rank[index] = position; });
		for (let p = 0; p < n; p += 1) {
			const index = chosen[p];
			s.x[p] = px[index]; s.y[p] = py[index];
			s.kind[p] = order[Math.min(bands - 1, Math.floor((rank[index] * bands) / n))];
			s.density[p] = kinds[s.kind[p]].density;
			s.viscosity[p] = kinds[s.kind[p]].viscosity;
		}
	}

	/** Places the particles of the scene; their velocities are already zero. */
	function seed() {
		if (options.shape === 'circle') { seedRound(); return; }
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
		const make = () => take(Float64Array, columns * rows);
		return { columns, rows, value: make(), mass: make(), volume: make(), imageMass: make(), imageVolume: make(), k: make(), stageA: make(), stageB: make(), rate: make(), inverse: make() };
	};
	const U = faces(N + 1, N);
	const V = faces(N, N + 1);
	const cell = () => take(Float64Array, N * N);
	const cells = { fill: cell(), mass: cell(), viscosity: cell(), count: cell(), density: cell(), distance: cell(), fluid: take(Uint8Array, N * N), held: take(Uint8Array, N * N), loose: take(Uint8Array, N * N), kinds: take(Uint8Array, N * N), kindsAcross: take(Uint8Array, N * N), mixed: take(Uint8Array, N * N), port: take(Uint8Array, N * N), rhs: cell(), p: cell(), diagonal: cell(), normal: cell(), txx: cell(), tyy: cell() };
	const place = () => take(Int32Array, N * N + 1), entry = () => take(Float64Array, N * N + 1);
	const system = { slot: place(), list: place(), west: place(), east: place(), south: place(), north: place(), kw: entry(), ke: entry(), ks: entry(), kn: entry(), dg: entry(), b: entry(), x: entry(), r: entry(), z: entry(), d: entry(), q: entry(), factor: entry(), lw: entry(), ls: entry() };
	const corners = { shear: take(Float64Array, (N + 1) * (N + 1)), filling: take(Float64Array, (N + 1) * (N + 1)), txy: take(Float64Array, (N + 1) * (N + 1)) };
	const fine = { fill: take(Float64Array, FINE * FINE), mass: take(Float64Array, FINE * FINE) };
	const stats = { steps: 0, iterations: 0, solves: 0, released: 0, maxIterations: 0, unconverged: 0, worstResidual: 0, viscousStages: 0 };
	const spent = { transfer: 0, viscosity: 0, pressure: 0, advect: 0, separate: 0 };

	/**
	 * The outer wall as the loops read it, filled in by `shapeWall` when a simulation starts. `uOpen` and
	 * `vOpen` hold the share of each face that the wall leaves open: the pressure equation weighs the
	 * flow through a face by it (Batty, Bertails and Bridson 2007), so a wall that cuts through cells
	 * still closes off its own shape and not a staircase. In the box every share is 1 and the wall is
	 * the grid's own edge, which `walls` sets to zero as before: the arithmetic is then the same as
	 * without the shares, bit for bit.
	 */
	const uFaces = (N + 1) * N, vFaces = N * (N + 1);
	const wall = {
		round: false,
		uOpen: new Float64Array(uFaces), vOpen: new Float64Array(vFaces), uPerOpen: new Float64Array(uFaces), vPerOpen: new Float64Array(vFaces),
		/** Cells with a face that liquid can cross, and the share of each cell's area that lies within the wall. */
		inside: new Uint8Array(N * N), room: new Float64Array(N * N),
		/** The faces the wall closes that particles next to it still read, with the wall's outward normal there. */
		uShut: new Int32Array(uFaces), uShutX: new Float64Array(uFaces), uShutY: new Float64Array(uFaces), uShutBy: new Float64Array(uFaces), uShutCount: 0,
		vShut: new Int32Array(vFaces), vShutX: new Float64Array(vFaces), vShutY: new Float64Array(vFaces), vShutBy: new Float64Array(vFaces), vShutCount: 0
	};
	function shapeWall() {
		const round = options.shape === 'circle';
		if (!round && options.shape !== 'box') throw new Error(`unknown shape "${options.shape}" (box or circle)`);
		wall.round = round;
		const { uOpen, vOpen, uPerOpen, vPerOpen, inside } = wall;
		// The share of a segment that lies in the circle: `fixed` is its offset from the centre across
		// its length, `from` and `to` are its ends along its length, all measured from the centre.
		const share = (fixed, from, to) => {
			if (!round) return 1;
			const half2 = RADIUS * RADIUS - fixed * fixed;
			if (!(half2 > 0)) return 0;
			const half = Math.sqrt(half2), open = (Math.min(to, half) - Math.max(from, -half)) / (to - from);
			// A sliver of a face carries no flow worth having and makes the pressure harder to solve.
			return open < 0.1 ? 0 : open > 1 ? 1 : open;
		};
		for (let j = 0; j < N; j += 1) for (let i = 0; i <= N; i += 1) uOpen[j * (N + 1) + i] = share(i * H - CENTRE, j * H - CENTRE, (j + 1) * H - CENTRE);
		for (let j = 0; j <= N; j += 1) for (let i = 0; i < N; i += 1) vOpen[j * N + i] = share(j * H - CENTRE, i * H - CENTRE, (i + 1) * H - CENTRE);
		for (let k = 0; k < uFaces; k += 1) uPerOpen[k] = uOpen[k] > 0 ? 1 / uOpen[k] : 0;
		for (let k = 0; k < vFaces; k += 1) vPerOpen[k] = vOpen[k] > 0 ? 1 / vOpen[k] : 0;
		for (let j = 0; j < N; j += 1) {
			for (let i = 0; i < N; i += 1) {
				const c = j * N + i;
				inside[c] = uOpen[j * (N + 1) + i] + uOpen[j * (N + 1) + i + 1] + vOpen[j * N + i] + vOpen[(j + 1) * N + i] > 0 ? 1 : 0;
				wall.room[c] = 1;
				if (!round) continue;
				// The share of the cell within the circle, from 8 x 8 points.
				let within = 0;
				for (let b = 0; b < 8; b += 1) for (let a = 0; a < 8; a += 1) if (((i + (a + 0.5) / 8) * H - CENTRE) ** 2 + ((j + (b + 0.5) / 8) * H - CENTRE) ** 2 < RADIUS * RADIUS) within += 1;
				wall.room[c] = within / 64;
			}
		}
		wall.uShutCount = 0; wall.vShutCount = 0;
		if (!round) return;
		// A particle at the wall reads faces up to a cell and a half beyond it.
		const reach = RADIUS + 1.5 * H;
		for (let j = 0; j < N; j += 1) {
			for (let i = 0; i <= N; i += 1) {
				const k = j * (N + 1) + i, px = i * H - CENTRE, py = (j + 0.5) * H - CENTRE, r = Math.hypot(px, py);
				if (uOpen[k] > 0 || r > reach) continue;
				wall.uShut[wall.uShutCount] = k; wall.uShutX[wall.uShutCount] = px / r; wall.uShutY[wall.uShutCount] = py / r; wall.uShutCount += 1;
			}
		}
		for (let j = 0; j <= N; j += 1) {
			for (let i = 0; i < N; i += 1) {
				const k = j * N + i, px = (i + 0.5) * H - CENTRE, py = j * H - CENTRE, r = Math.hypot(px, py);
				if (vOpen[k] > 0 || r > reach) continue;
				wall.vShut[wall.vShutCount] = k; wall.vShutX[wall.vShutCount] = px / r; wall.vShutY[wall.vShutCount] = py / r; wall.vShutCount += 1;
			}
		}
	}

	/**
	 * Faces inside the round wall hold what the liquid next to them does (see `extend`), for the particles
	 * at the wall to read. What crosses the wall is taken out of them, into it or out of it, as the wall
	 * faces of the box are set to zero: the particles at the wall then slide along it. (Taking out only
	 * what points into the wall let the particles next to it leave faster than the liquid behind them
	 * could follow, and a liquid at rest slowly rocked itself up.)
	 */
	function slideAlongWall() {
		const { uShut, uShutX, uShutY, uShutBy, vShut, vShutX, vShutY, vShutBy, uShutCount, vShutCount } = wall;
		const u = U.value, v = V.value;
		for (let m = 0; m < uShutCount; m += 1) {
			const k = uShut[m], i = k % (N + 1), j = (k - i) / (N + 1), a = i > 0 ? i - 1 : 0, b = i < N ? i : N - 1;
			const into = u[k] * uShutX[m] + 0.25 * (v[j * N + a] + v[j * N + b] + v[(j + 1) * N + a] + v[(j + 1) * N + b]) * uShutY[m];
			uShutBy[m] = into * uShutX[m];
		}
		for (let m = 0; m < vShutCount; m += 1) {
			const k = vShut[m], i = k % N, j = (k - i) / N, a = (j > 0 ? j - 1 : 0) * (N + 1) + i, b = (j < N ? j : N - 1) * (N + 1) + i;
			const into = 0.25 * (u[a] + u[a + 1] + u[b] + u[b + 1]) * vShutX[m] + v[k] * vShutY[m];
			vShutBy[m] = into * vShutY[m];
		}
		for (let m = 0; m < uShutCount; m += 1) u[uShut[m]] -= uShutBy[m];
		for (let m = 0; m < vShutCount; m += 1) v[vShut[m]] -= vShutBy[m];
	}

	/**
	 * At the round wall a cell's share of the liquid would fall short, because part of what the cell
	 * looks at lies in the wall, and read as a free surface. In the box, rows and columns past a wall
	 * repeat the last one, which mirrors the liquid in the wall; here the same is done particle by
	 * particle: one within a cell and a half of the wall also counts where its image lies, weighted by
	 * how much wider the ring is that the image stands for.
	 */
	function mirrorFill(n, gx, gy) {
		const { x, y, density } = particles;
		const cellFill = cells.fill, cellMass = cells.mass;
		const uMass = U.imageMass, uVolume = U.imageVolume, vMass = V.imageMass, vVolume = V.imageVolume, W = N + 1;
		uMass.fill(0); uVolume.fill(0); vMass.fill(0); vVolume.fill(0);
		const inner2 = (RADIUS - 1.5 * H) ** 2, share = 1 / PER_CELL;
		const pull = Math.hypot(gx, gy), downX = pull > 0 ? gx / pull : 0, downY = pull > 0 ? gy / pull : 0;
		for (let p = 0; p < n; p += 1) {
			const ox = x[p] - CENTRE, oy = y[p] - CENTRE, o2 = ox * ox + oy * oy;
			if (o2 <= inner2) continue;
			const rho = density[p];
			{
				// Where the circle touches the grid's edge, the loop over the particles has folded back what
				// fell past the edge. That is the box's wall, not this one: it is taken out again.
				const hx = x[p] * PER_H - 0.5, hy = y[p] * PER_H - 0.5, hi = Math.floor(hx), hj = Math.floor(hy);
				if (hi < 0 || hi > N - 2 || hj < 0 || hj > N - 2) {
					const tx = hx - hi, ty = hy - hj, pastLeft = hi < 0, pastRight = hi > N - 2, pastBottom = hj < 0, pastTop = hj > N - 2;
					const c0 = pastLeft ? 0 : hi, c1 = pastRight ? N - 1 : hi + 1, r0 = (pastBottom ? 0 : hj) * N, r1 = (pastTop ? N - 1 : hj + 1) * N;
					if (pastLeft || pastBottom) { const w = (1 - tx) * (1 - ty) * share; cellFill[r0 + c0] -= w; cellMass[r0 + c0] -= w * rho; }
					if (pastRight || pastBottom) { const w = tx * (1 - ty) * share; cellFill[r0 + c1] -= w; cellMass[r0 + c1] -= w * rho; }
					if (pastLeft || pastTop) { const w = (1 - tx) * ty * share; cellFill[r1 + c0] -= w; cellMass[r1 + c0] -= w * rho; }
					if (pastRight || pastTop) { const w = tx * ty * share; cellFill[r1 + c1] -= w; cellMass[r1 + c1] -= w * rho; }
				}
			}
			// Where the wall leans, an image straight through it would lie higher or lower than its
			// particle and the surface of a liquid at rest would bend up or down where it meets the wall,
			// which keeps the liquid there moving for ever. So the image is placed level with its particle
			// (across gravity), which keeps a level surface level; under and over the liquid, where the wall
			// faces along gravity, it goes straight through the wall.
			const r = Math.sqrt(o2), nx = ox / r, ny = oy / r, along = nx * downX + ny * downY;
			const level = Math.min(1, (1 - Math.abs(along)) / 0.3);
			let ex = nx - level * along * downX, ey = ny - level * along * downY;
			const length = Math.sqrt(ex * ex + ey * ey);
			ex /= length; ey /= length;
			const toWall = -(ox * ex + oy * ey) + Math.sqrt((ox * ex + oy * ey) ** 2 + RADIUS * RADIUS - o2);
			const hx = (x[p] + 2 * toWall * ex) * PER_H - 0.5, hy = (y[p] + 2 * toWall * ey) * PER_H - 0.5;
			// An image straight through the wall stands for a wider ring than its particle's; a level one for the same area.
			const hi = Math.floor(hx), hj = Math.floor(hy), tx = hx - hi, ty = hy - hj, weight = (1 + (1 - level) * ((2 * RADIUS - r) / r - 1)) * share;
			const left = hi >= 0 && hi < N, right = hi >= -1 && hi < N - 1;
			if (hj >= 0 && hj < N) {
				if (left) { const w = (1 - tx) * (1 - ty) * weight; cellFill[hj * N + hi] += w; cellMass[hj * N + hi] += w * rho; }
				if (right) { const w = tx * (1 - ty) * weight; cellFill[hj * N + hi + 1] += w; cellMass[hj * N + hi + 1] += w * rho; }
			}
			if (hj >= -1 && hj < N - 1) {
				if (left) { const w = (1 - tx) * ty * weight; cellFill[(hj + 1) * N + hi] += w; cellMass[(hj + 1) * N + hi] += w * rho; }
				if (right) { const w = tx * ty * weight; cellFill[(hj + 1) * N + hi + 1] += w; cellMass[(hj + 1) * N + hi + 1] += w * rho; }
			}
			// The faces count the image too, but only towards the density they give the pressure: where
			// two liquids meet at a leaning wall, the faces at the wall would otherwise see more of the one
			// below (or above) than the faces of the same row further in, and that difference turns the liquid.
			const fx = hx + 0.5, fy = hy + 0.5, scale = weight * PER_CELL;
			{
				const i = Math.floor(fx), a = fx - i, j = hj, t = ty;
				for (let dj = 0; dj < 2; dj += 1) {
					if (j + dj < 0 || j + dj > N - 1) continue;
					const wy = (dj ? t : 1 - t) * scale;
					if (i >= 0 && i <= N) { uVolume[(j + dj) * W + i] += (1 - a) * wy; uMass[(j + dj) * W + i] += (1 - a) * wy * rho; }
					if (i + 1 >= 0 && i + 1 <= N) { uVolume[(j + dj) * W + i + 1] += a * wy; uMass[(j + dj) * W + i + 1] += a * wy * rho; }
				}
			}
			{
				const j = Math.floor(fy), a = fy - j, i = hi, t = tx;
				for (let di = 0; di < 2; di += 1) {
					if (i + di < 0 || i + di > N - 1) continue;
					const wx = (di ? t : 1 - t) * scale;
					if (j >= 0 && j <= N) { vVolume[j * N + i + di] += (1 - a) * wx; vMass[j * N + i + di] += (1 - a) * wx * rho; }
					if (j + 1 >= 0 && j + 1 <= N) { vVolume[(j + 1) * N + i + di] += a * wx; vMass[(j + 1) * N + i + di] += a * wx * rho; }
				}
			}
		}
	}

	/**
	 * Pipes (`pipes.set` on the handle). A pipe takes liquid in at its inlets and lets it out again, in
	 * the order it came, at its outlets; both are discs that may lie anywhere in the box.
	 *   An inlet draws on the liquid around it from every side: the cells its disc covers are asked to
	 * converge (a sink in the pressure equation), and the particles nearest its centre are taken out at
	 * that rate and queued in the pipe with their liquid. Around an inlet the liquid may pull: there the
	 * rule that lets go of whatever would need suction is off (the decision of 2026-12-03).
	 *   An outlet lets out what the pipe holds beyond its own volume, no faster than the pump. Where its
	 * disc lies in liquid, the cells are asked to make room (a source) and the particles are put into
	 * the room made; in air they are put where the disc is free. They leave along gravity at the speed
	 * the pump pushes the liquid through the mouth (its share of the flow over the disc's width: 0.15 m/s
	 * for 30 cm^2/s through 20 mm) and fall from there. Until record 23 they took the velocity the grid
	 * had at the spot, which in air is that of the liquid let out just before, already falling: every
	 * particle started as fast as the stream below it and fell further, and within a second the outlet
	 * shot the liquid out at 3 m/s (4 at 60 cm^2/s), four times what the fall to the pool gives.
	 *   An outlet may scatter what it lets out, as a shower head does (record 24): `open` is the share of
	 * the mouth its nozzles leave open, so the liquid leaves that much faster and in drops instead of one
	 * strand, and `spread` is how far the outermost nozzles point outward (sideways speed over the speed
	 * along gravity: 0.47 is 25 degrees). Without them (1 and 0) the liquid leaves in one piece as above.
	 *   The box and the pipes together keep every particle.
	 */
	const ports = {
		count: 0,
		x: new Float64Array(MOST_PORTS), y: new Float64Array(MOST_PORTS), radius: new Float64Array(MOST_PORTS), inlet: new Uint8Array(MOST_PORTS), pipe: new Uint8Array(MOST_PORTS),
		cells: new Int32Array(MOST_PORTS * PORT_CELLS), cellCount: new Int32Array(MOST_PORTS),
		/** Area per second the port asked of the liquid in the last step (inlets negative), and the area it has yet to take in or may still let out. */
		asked: new Float64Array(MOST_PORTS), owed: new Float64Array(MOST_PORTS),
		/** Particles that have passed each port so far, per liquid. */
		passed: new Uint32Array(MOST_PORTS * MOST_KINDS),
		/** How an outlet scatters what it lets out (see above), and which of its nozzles is next. */
		spread: new Float64Array(MOST_PORTS), open: new Float64Array(MOST_PORTS), turn: new Int32Array(MOST_PORTS)
	};
	/** A shower lets the liquid out no faster than this (m/s), however small the share of its mouth that is open: faster drops cost steps. */
	const SHOWER_FASTEST = 1.5;
	const coprime = (a, b) => { while (b > 0) { const rest = a % b; a = b; b = rest; } return a === 1; };
	const pipes = {
		count: 0,
		flow: new Float64Array(MOST_PIPES), capacity: new Float64Array(MOST_PIPES), inlets: new Uint8Array(MOST_PIPES), outlets: new Uint8Array(MOST_PIPES),
		/** What each pipe holds: the liquids of its particles in the order they came, as a ring. */
		queue: new Uint8Array(MOST_PIPES * CAPACITY), head: new Int32Array(MOST_PIPES), length: new Int32Array(MOST_PIPES),
		/** Particles that were in a pipe when it was taken away. */
		lost: 0
	};
	// Places a particle may be let out at, as steps of half a spacing from an outlet's centre, nearest first.
	// (Steps of a whole spacing until record 23: in liquid too few of those were free, and a mouth 10 mm
	// wide passed little more than half of 30 cm^2/s.)
	const SPOT_REACH = 26;
	const spots = [];
	for (let b = -SPOT_REACH; b <= SPOT_REACH; b += 1) for (let a = -SPOT_REACH; a <= SPOT_REACH; a += 1) if (a * a + b * b <= SPOT_REACH * SPOT_REACH) spots.push([a * a + b * b, a, b]);
	spots.sort((first, second) => first[0] - second[0] || first[2] - second[2] || first[1] - second[1]);
	const spotA = Float64Array.from(spots, (spot) => 0.5 * spot[1]), spotB = Float64Array.from(spots, (spot) => 0.5 * spot[2]), spotD = Float64Array.from(spots, (spot) => 0.5 * Math.sqrt(spot[0]));
	const PICK = 2048, LET_OUT = 64;
	const pick = { index: new Int32Array(PICK), distance: new Float64Array(PICK), x: new Float64Array(PICK), y: new Float64Array(PICK), starts: new Int32Array(32 * 32 + 1), cursor: new Int32Array(32 * 32), items: new Int32Array(PICK), home: new Int32Array(PICK), used: new Uint8Array(spots.length), newX: new Float64Array(LET_OUT), newY: new Float64Array(LET_OUT) };
	let jitter = 0x13579bdf;
	/** Counts the times a pipe has changed which particles are in the box. */
	let exchanges = 0;

	/** Takes the pipes from a list (see `pipes.set`). A pipe that stays in the list keeps what it holds. */
	function setPipes(list) {
		if (!Array.isArray(list)) throw new Error('pipes.set takes a list of pipes');
		if (list.length > MOST_PIPES) throw new Error(`at most ${MOST_PIPES} pipes`);
		for (let pipe = list.length; pipe < pipes.count; pipe += 1) { pipes.lost += pipes.length[pipe]; pipes.length[pipe] = 0; pipes.head[pipe] = 0; }
		const before = { owed: Array.from(ports.owed), inlet: Array.from(ports.inlet), pipe: Array.from(ports.pipe), count: ports.count };
		let count = 0;
		list.forEach((entry, pipe) => {
			const inlets = entry.inlets ?? [], outlets = entry.outlets ?? [];
			pipes.flow[pipe] = Math.max(0, Number(entry.flow) || 0);
			pipes.capacity[pipe] = Math.max(0, Number(entry.capacity) || 0);
			pipes.inlets[pipe] = inlets.length; pipes.outlets[pipe] = outlets.length;
			for (const [inlet, group] of [[1, inlets], [0, outlets]]) {
				for (const port of group) {
					if (count >= MOST_PORTS) throw new Error(`at most ${MOST_PORTS} ports`);
					ports.x[count] = Math.min(SIZE, Math.max(0, Number(port.x)));
					ports.y[count] = Math.min(SIZE, Math.max(0, Number(port.y)));
					ports.radius[count] = Math.min(6 * H, Math.max(0.5 * SPACING, Number(port.radius)));
					if (!Number.isFinite(ports.x[count] + ports.y[count] + ports.radius[count])) throw new Error('a port needs x, y and radius in metres');
					ports.inlet[count] = inlet; ports.pipe[count] = pipe;
					ports.spread[count] = inlet ? 0 : Math.min(4, Math.max(0, Number(port.spread) || 0));
					ports.open[count] = inlet ? 1 : Math.min(1, Math.max(0.05, Number(port.open ?? 1) || 1));
					// A port that stays what and where in the list it was keeps what it had yet to pass.
					ports.owed[count] = count < before.count && before.inlet[count] === inlet && before.pipe[count] === pipe ? before.owed[count] : 0;
					count += 1;
				}
			}
		});
		for (let m = count; m < MOST_PORTS; m += 1) { ports.owed[m] = 0; ports.asked[m] = 0; }
		ports.count = count; pipes.count = list.length;
		layPorts();
	}

	/** The cells each port's disc covers (the cell of its centre at the least), and where suction is allowed. */
	function layPorts() {
		const mark = cells.port;
		mark.fill(0);
		for (let m = 0; m < ports.count; m += 1) {
			const px = ports.x[m], py = ports.y[m], radius = ports.radius[m], reach = radius + 1.5 * H, active = pipes.flow[ports.pipe[m]] > 0;
			const home = Math.min(N - 1, Math.floor(py * PER_H)) * N + Math.min(N - 1, Math.floor(px * PER_H));
			let count = 0;
			for (let j = Math.max(0, Math.floor((py - reach) * PER_H)); j <= Math.min(N - 1, Math.floor((py + reach) * PER_H)); j += 1) {
				for (let i = Math.max(0, Math.floor((px - reach) * PER_H)); i <= Math.min(N - 1, Math.floor((px + reach) * PER_H)); i += 1) {
					const c = j * N + i, away = Math.hypot((i + 0.5) * H - px, (j + 0.5) * H - py);
					if (!wall.inside[c]) continue;
					if ((away <= radius || c === home) && count < PORT_CELLS) { ports.cells[m * PORT_CELLS + count] = c; count += 1; if (active) mark[c] |= 1; }
					if (active && ports.inlet[m] && away <= reach) mark[c] |= 2;
				}
			}
			ports.cellCount[m] = count;
		}
	}

	/** What the ports ask of the pressure in this step: added to the right-hand side that `project` has made. */
	function askPorts(dt) {
		const { fluid, rhs } = cells;
		const { uOpen, vOpen } = wall;
		for (let m = 0; m < ports.count; m += 1) {
			ports.asked[m] = 0;
			const pipe = ports.pipe[m], flow = pipes.flow[pipe], count = ports.cellCount[m];
			if (!(flow > 0) || count === 0) continue;
			let rate;
			if (ports.inlet[m]) {
				rate = -flow / pipes.inlets[pipe];
				// Outlets that cannot pass what the pump asks (a small mouth deep in liquid, a mouth shut in) leave
				// the rest in the pipe. Past some slack the pump slows to what they do pass, so that the pipe
				// holds little more than its volume instead of swallowing the box. A pipe without outlets only takes.
				if (pipes.outlets[pipe] > 0) {
					const beyond = pipes.length[pipe] * AREA - pipes.capacity[pipe], slack = 2 * flow * MACRO + 8 * AREA, span = 4 * flow * MACRO + 8 * AREA;
					if (beyond > slack) rate *= beyond >= slack + span ? 0 : 1 - (beyond - slack) / span;
				}
			} else {
				// This outlet's share of what the pipe holds beyond its own volume, let out no faster than
				// the pump runs; what could not be placed in the steps before is still owed, within two updates' worth.
				// The liquid is asked for room at the pump's rate, not for all that is owed within this step:
				// a step can be a millionth of an update long, and the pressure that request took blew the liquid apart.
				const share = flow / pipes.outlets[pipe], ready = Math.max(0, pipes.length[pipe] * AREA - pipes.capacity[pipe]) / pipes.outlets[pipe];
				ports.owed[m] = Math.min(ready, ports.owed[m] + share * dt, 2 * share * MACRO + AREA);
				rate = Math.min(share, ready / dt);
			}
			const each = rate / (count * H * H);
			let reached = 0;
			for (let index = 0; index < count; index += 1) {
				const c = ports.cells[m * PORT_CELLS + index];
				if (!fluid[c]) continue;
				if (!ports.inlet[m]) {
					// Room has to be made only where the liquid is closed in; next to air there is room.
					const i = c % N, j = (c - i) / N;
					if ((i > 0 && uOpen[j * (N + 1) + i] > 0 && !fluid[c - 1]) || (i < N - 1 && uOpen[j * (N + 1) + i + 1] > 0 && !fluid[c + 1]) || (j > 0 && vOpen[j * N + i] > 0 && !fluid[c - N]) || (j < N - 1 && vOpen[(j + 1) * N + i] > 0 && !fluid[c + N])) continue;
				}
				rhs[c] += each;
				reached += 1;
			}
			ports.asked[m] = (rate * reached) / count;
		}
	}

	/** Takes out of the box the particles an inlet has drawn in: those nearest its centre, into its pipe. */
	function takeIn(m, dt) {
		const pipe = ports.pipe[m];
		ports.owed[m] = Math.min(ports.owed[m] - ports.asked[m] * dt, 8 * AREA);
		let wanted = Math.floor(ports.owed[m] / AREA);
		if (wanted <= 0) return;
		const s = particles, px = ports.x[m], py = ports.y[m], radius2 = ports.radius[m] * ports.radius[m];
		let found = 0;
		for (let p = 0; p < s.n; p += 1) {
			const dx = s.x[p] - px, dy = s.y[p] - py, d2 = dx * dx + dy * dy;
			if (d2 > radius2 || found === PICK) continue;
			pick.index[found] = p; pick.distance[found] = d2; found += 1;
		}
		if (wanted > found) wanted = found;
		for (let k = 0; k < wanted; k += 1) {
			let nearest = k;
			for (let q = k + 1; q < found; q += 1) if (pick.distance[q] < pick.distance[nearest]) nearest = q;
			const index = pick.index[nearest], distance = pick.distance[nearest];
			pick.index[nearest] = pick.index[k]; pick.distance[nearest] = pick.distance[k]; pick.index[k] = index; pick.distance[k] = distance;
		}
		// From the highest index down, so that the particle moved into a gap is never one still to go.
		const chosen = Array.from(pick.index.subarray(0, wanted)).sort((a, b) => b - a);
		for (const p of chosen) {
			const kind = s.kind[p];
			pipes.queue[pipe * CAPACITY + (pipes.head[pipe] + pipes.length[pipe]) % CAPACITY] = kind;
			pipes.length[pipe] += 1;
			ports.passed[m * MOST_KINDS + kind] += 1;
			const last = s.n - 1;
			if (p !== last) {
				s.x[p] = s.x[last]; s.y[p] = s.y[last]; s.vx[p] = s.vx[last]; s.vy[p] = s.vy[last];
				s.cux[p] = s.cux[last]; s.cuy[p] = s.cuy[last]; s.cvx[p] = s.cvx[last]; s.cvy[p] = s.cvy[last];
				s.kind[p] = s.kind[last]; s.density[p] = s.density[last]; s.viscosity[p] = s.viscosity[last];
			}
			s.n = last;
		}
		exchanges += 1;
		ports.owed[m] -= wanted * AREA;
	}

	/**
	 * Puts into the box the particles an outlet lets out. `gx`, `gy` is the gravity of the step.
	 *   In one piece (`spread` 0, `open` 1): where the disc is free, nearest its centre first, and all
	 * leave along gravity at the speed that carries the outlet's share of the flow through a mouth as
	 * wide as the disc.
	 *   As a shower: nozzles in a row across the mouth, 1.5 spacings apart, take turns. The liquid has
	 * only the share `open` of the mouth to leave by, so it leaves that much faster (SHOWER_FASTEST at
	 * the most), and a nozzle points outward by its place in the row, the outermost by `spread`. A
	 * particle that finds its nozzle taken, as most do in liquid, goes where the disc is free like the
	 * others and leaves in the direction of the nozzle beside it.
	 */
	function letOut(m, gx, gy) {
		const pipe = ports.pipe[m];
		let wanted = Math.min(Math.floor(ports.owed[m] / AREA + 1e-9), pipes.length[pipe], CAPACITY - particles.n, LET_OUT);
		if (wanted <= 0) return;
		const s = particles, px = ports.x[m], py = ports.y[m], radius = ports.radius[m];
		// The particles around the disc, sorted into squares of one spacing.
		const reach = radius + SPACING, side = Math.min(32, Math.ceil((2 * reach) * PER_SPACING) + 1), left = px - reach, bottom = py - reach;
		const { starts, cursor, items, home } = pick;
		starts.fill(0, 0, side * side + 1);
		let found = 0;
		for (let p = 0; p < s.n; p += 1) {
			const dx = s.x[p] - left, dy = s.y[p] - bottom;
			if (dx < 0 || dy < 0 || dx >= 2 * reach || dy >= 2 * reach || found === PICK) continue;
			pick.x[found] = s.x[p]; pick.y[found] = s.y[p];
			home[found] = Math.min(side - 1, Math.floor(dy * PER_SPACING)) * side + Math.min(side - 1, Math.floor(dx * PER_SPACING));
			starts[home[found] + 1] += 1; found += 1;
		}
		for (let c = 0; c < side * side; c += 1) { starts[c + 1] += starts[c]; cursor[c] = starts[c]; }
		for (let q = 0; q < found; q += 1) items[cursor[home[q]]++] = q;
		const within = Math.max(0, radius - 0.4 * SPACING) * PER_SPACING, rim2 = (RADIUS - 0.5 * SPACING) ** 2;
		// The velocity the particles leave with: what carries this outlet's share of the flow through a mouth as wide as the disc.
		const pull = Math.hypot(gx, gy), speed = pipes.flow[pipe] / pipes.outlets[pipe] / (2 * radius);
		const leaveX = pull > 1e-9 ? (speed * gx) / pull : 0, leaveY = pull > 1e-9 ? (speed * gy) / pull : 0;
		// A shower: the unit vectors along gravity and across it, half the length of the row of nozzles,
		// and the speed through the open share of the mouth. Without gravity there is no row, and nothing scatters.
		const spread = ports.spread[m], open = ports.open[m], shower = (spread > 0 || open < 1) && pull > 1e-9;
		const downX = shower ? gx / pull : 0, downY = shower ? gy / pull : 0, acrossX = -downY, acrossY = downX;
		const half = Math.max(0, radius - 0.4 * SPACING), fast = Math.max(speed, Math.min(speed / open, SHOWER_FASTEST));
		let placed = 0;
		pick.used.fill(0);
		/** Whether a particle put at (sx, sy) keeps `clear2` (a distance squared) to those in the box and to those this call has put in. */
		const fits = (sx, sy, clear2) => {
			const bx = Math.floor((sx - left) * PER_SPACING), by = Math.floor((sy - bottom) * PER_SPACING);
			for (let oy = by > 0 ? by - 1 : 0; oy <= by + 1 && oy < side; oy += 1) {
				for (let entry = starts[oy * side + (bx > 0 ? bx - 1 : 0)], end = starts[oy * side + (bx < side - 1 ? bx + 1 : side - 1) + 1]; entry < end; entry += 1) {
					const q = items[entry], dx = pick.x[q] - sx, dy = pick.y[q] - sy;
					if (dx * dx + dy * dy < clear2) return false;
				}
			}
			// The particles this call has put in are not among those sorted above.
			for (let q = 0; q < placed; q += 1) { const dx = pick.newX[q] - sx, dy = pick.newY[q] - sy; if (dx * dx + dy * dy < clear2) return false; }
			return true;
		};
		const inside = (sx, sy) => wall.round ? (sx - CENTRE) ** 2 + (sy - CENTRE) ** 2 <= rim2 : sx >= 0.5 * SPACING && sx <= SIZE - 0.5 * SPACING && sy >= 0.5 * SPACING && sy <= SIZE - 0.5 * SPACING;
		/** The pipe's next particle, put at (sx, sy). */
		const put = (sx, sy) => {
			pick.newX[placed] = sx; pick.newY[placed] = sy;
			const p = s.n, kind = pipes.queue[pipe * CAPACITY + pipes.head[pipe]];
			pipes.head[pipe] = (pipes.head[pipe] + 1) % CAPACITY; pipes.length[pipe] -= 1;
			ports.passed[m * MOST_KINDS + kind] += 1;
			s.x[p] = sx; s.y[p] = sy;
			if (shower) {
				// Outward by where it stands along the row: the direction of gravity, leant sideways by up to `spread`.
				const along = (sx - px) * acrossX + (sy - py) * acrossY;
				const lean = half > 0 ? spread * Math.max(-1, Math.min(1, along / half)) : 0, length = Math.sqrt(1 + lean * lean);
				s.vx[p] = (fast * (downX + lean * acrossX)) / length; s.vy[p] = (fast * (downY + lean * acrossY)) / length;
			} else { s.vx[p] = leaveX; s.vy[p] = leaveY; }
			s.cux[p] = 0; s.cuy[p] = 0; s.cvx[p] = 0; s.cvy[p] = 0;
			s.kind[p] = kind; s.density[p] = kinds[kind].density; s.viscosity[p] = kinds[kind].viscosity;
			s.n = p + 1;
			placed += 1;
		};
		if (shower) {
			// The nozzles take turns in an order that keeps successive drops apart (every `stride`-th of the row).
			const nozzles = Math.floor((2 * half) / (1.5 * SPACING)) + 1, clear2 = (0.8 * SPACING) ** 2;
			let stride = Math.max(1, Math.round(0.382 * nozzles));
			while (!coprime(stride, nozzles)) stride += 1;
			for (let tries = 0; tries < nozzles && placed < wanted; tries += 1) {
				const nozzle = (ports.turn[m] * stride) % nozzles;
				ports.turn[m] = (ports.turn[m] + 1) % nozzles;
				const along = nozzles > 1 ? half * ((2 * nozzle) / (nozzles - 1) - 1) : 0;
				jitter = (Math.imul(jitter, 1664525) + 1013904223) >>> 0;
				const sx = px + along * acrossX + ((jitter & 0xffff) / 65536 - 0.5) * 0.2 * SPACING, sy = py + along * acrossY + ((jitter >>> 16) / 65536 - 0.5) * 0.2 * SPACING;
				if (inside(sx, sy) && fits(sx, sy, clear2)) put(sx, sy);
			}
		}
		// First where a particle fits with room to spare, as in air. In liquid the pressure has made the
		// room (see `askPorts`), but spread over the disc and not as holes: there the widest gaps are taken
		// next, and the spreading of the particles after the update evens them out.
		for (let pass = 0; pass < 3 && placed < wanted; pass += 1) {
			const clear2 = ((pass === 0 ? 0.8 : pass === 1 ? 0.62 : 0.45) * SPACING) ** 2;
			for (let spot = 0; spot < spotD.length && placed < wanted; spot += 1) {
				if (spotD[spot] > within) break;
				if (pick.used[spot]) continue;
				jitter = (Math.imul(jitter, 1664525) + 1013904223) >>> 0;
				const sx = px + (spotA[spot] + ((jitter & 0xffff) / 65536 - 0.5) * 0.2) * SPACING, sy = py + (spotB[spot] + ((jitter >>> 16) / 65536 - 0.5) * 0.2) * SPACING;
				if (!inside(sx, sy) || !fits(sx, sy, clear2)) continue;
				put(sx, sy);
				pick.used[spot] = 1;
			}
		}
		if (placed > 0) exchanges += 1;
		ports.owed[m] -= placed * AREA;
	}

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
		const { fill, fluid, held, loose, p, rhs, diagonal, port } = cells;
		const sharp = options.surface === 'sharp';
		const { uOpen, vOpen, uPerOpen, vPerOpen } = wall;
		// One coefficient per face: dt / (density h^2) times the share of the face that is open, zero at
		// walls and between two air cells.
		U.k.fill(0); V.k.fill(0);
		for (let j = 0; j < N; j += 1) {
			for (let i = 1; i < N; i += 1) {
				const left = j * N + i - 1, right = left + 1, k = j * (N + 1) + i;
				if (fluid[left] || fluid[right]) U.k[k] = uOpen[k] * (dt / ((U.volume[k] > 0 ? (U.mass[k] + U.imageMass[k]) / (U.volume[k] + U.imageVolume[k]) : near(left, right)) * H * H * across(sharp, left, right)));
			}
		}
		for (let j = 1; j < N; j += 1) {
			for (let i = 0; i < N; i += 1) {
				const below = (j - 1) * N + i, above = below + N, k = j * N + i;
				if (fluid[below] || fluid[above]) V.k[k] = vOpen[k] * (dt / ((V.volume[k] > 0 ? (V.mass[k] + V.imageMass[k]) / (V.volume[k] + V.imageVolume[k]) : near(below, above)) * H * H * across(sharp, below, above)));
			}
		}
		for (let j = 0; j < N; j += 1) {
			for (let i = 0; i < N; i += 1) {
				const c = j * N + i;
				// Start from the cells that carried pressure in the previous step.
				held[c] = fluid[c] && !(loose[c] && !options.tension && (port[c] & 2) === 0) ? 1 : 0;
				if (!fluid[c]) { rhs[c] = 0; p[c] = 0; loose[c] = 0; continue; }
				if (!held[c]) p[c] = 0;
				diagonal[c] = U.k[j * (N + 1) + i] + U.k[j * (N + 1) + i + 1] + V.k[j * N + i] + V.k[(j + 1) * N + i];
				// Next to air means across a face that is open: a cell beyond the wall is not air.
				const surface = (i > 0 && uOpen[j * (N + 1) + i] > 0 && !fluid[c - 1]) || (i < N - 1 && uOpen[j * (N + 1) + i + 1] > 0 && !fluid[c + 1]) || (j > 0 && vOpen[j * N + i] > 0 && !fluid[c - N]) || (j < N - 1 && vOpen[(j + 1) * N + i] > 0 && !fluid[c + N]);
				const divergence = (uOpen[j * (N + 1) + i + 1] * U.value[j * (N + 1) + i + 1] - uOpen[j * (N + 1) + i] * U.value[j * (N + 1) + i] + vOpen[(j + 1) * N + i] * V.value[(j + 1) * N + i] - vOpen[j * N + i] * V.value[j * N + i]) / H;
				// Where the particles have drifted denser or thinner than seeded, ask for a little divergence,
				// at a rate that does not depend on the step. Cells next to air are partly filled by nature,
				// so they are only ever asked to expand.
				// Where a port takes liquid in or lets it out, the port says how much (see `askPorts`).
				const drift = (port[c] & 1) !== 0 ? 0 : Math.max(surface ? 0 : -0.5, Math.min(0.5, fill[c] - 1));
				// (In a cell that the wall cuts, of the part of it that is open.)
				rhs[c] = -divergence + (options.volumeSeconds > 0 ? (drift / options.volumeSeconds) * wall.room[c] : 0);
			}
		}
		if (ports.count > 0) askPorts(dt);
		const before = stats.iterations;
		if (!options.tension) takeBack();
		// While it is still being decided which cells pull, a rough solve is enough to see them; the
		// last solve, with the cells settled, is the accurate one.
		const rough = options.tension || options.releaseRounds === 0 || !(options.probeTolerance > options.tolerance) ? options.tolerance : options.probeTolerance;
		let residual = solve(rough);
		for (let round = 0; round < options.releaseRounds && !options.tension; round += 1) {
			let changed = 0;
			for (let c = 0; c < N * N; c += 1) {
				if (held[c] && p[c] < -1 && (port[c] & 2) === 0) { held[c] = 0; p[c] = 0; changed += 1; }
			}
			changed += takeBack();
			if (changed === 0) break;
			residual = solve(rough);
		}
		if (residual > options.tolerance) residual = solve(options.tolerance);
		if (options.releaseRounds < 3 && !options.tension) {
			for (let c = 0; c < N * N; c += 1) if (held[c] && p[c] < -1 && (port[c] & 2) === 0) held[c] = 0;
		}
		for (let c = 0; c < N * N; c += 1) {
			if (!fluid[c]) continue;
			if (!options.tension && p[c] < 0 && (port[c] & 2) === 0) p[c] = 0;
			loose[c] = held[c] ? 0 : 1;
			stats.released += loose[c];
		}
		stats.maxIterations = Math.max(stats.maxIterations, stats.iterations - before);
		stats.worstResidual = Math.max(stats.worstResidual, residual);
		if (residual > options.tolerance) stats.unconverged += 1;
		for (let j = 0; j < N; j += 1) {
			for (let i = 1; i < N; i += 1) {
				const left = j * N + i - 1, k = j * (N + 1) + i;
				if (U.k[k] > 0) U.value[k] -= U.k[k] * uPerOpen[k] * H * ((fluid[left + 1] ? p[left + 1] : 0) - (fluid[left] ? p[left] : 0));
			}
		}
		for (let j = 1; j < N; j += 1) {
			for (let i = 0; i < N; i += 1) {
				const below = (j - 1) * N + i, k = j * N + i;
				if (V.k[k] > 0) V.value[k] -= V.k[k] * vPerOpen[k] * H * ((fluid[below + N] ? p[below + N] : 0) - (fluid[below] ? p[below] : 0));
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
		// A face the round wall closes is never the liquid's own: it takes what the liquid next to it does
		// even where particles reach it. Left with what they brought, which the pressure does not touch,
		// it kept gravity's pull along the wall and fed it to the particles there (a draught down the wall).
		const open = acrossX ? wall.uOpen : wall.vOpen;
		for (let j = 0; j < rows; j += 1) {
			for (let i = 0; i < columns; i += 1) {
				// In the box the grid's edge is the wall, and its faces (set to zero) count as known where particles reach them.
				const k = j * columns + i, edge = !wall.round && (acrossX ? i === 0 || i === N : j === 0 || j === N);
				known[k] = (sharp ? solved[k] > 0 || (edge && volume[k] > 0) : volume[k] > 0) ? 1 : 0;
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
					if (layer[k] || (sharp && sweep > 0 && volume[k] > 0 && open[k] > 0)) continue;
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

	/**
	 * Particles to grid, written out weight by weight: this loop and the one that reads the grid back
	 * (`gather`) are where a step spends most of its time. Rows and columns past a wall repeat the last one.
	 * What the loop needs to know of the step is in `job`, where a helper thread reads it too.
	 */
	function scatter() {
		const n = job[J_N], several = job[J_SEVERAL] !== 0;
		const { x, y, vx, vy, cux, cuy, cvx, cvy, density, viscosity, kind } = particles;
		const uValue = U.value, uMass = U.mass, uVolume = U.volume, vValue = V.value, vMass = V.mass, vVolume = V.volume;
		const cellFill = cells.fill, cellMass = cells.mass, cellCount = cells.count, cellViscosity = cells.viscosity, cellKinds = cells.kinds;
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
	}

	/**
	 * The same in four parts that write different arrays: the faces of the horizontal velocity, those
	 * of the vertical velocity, the cells, and the grid of one spacing. Each part goes through the
	 * particles in their order, as `scatter` does, so every entry gets the same additions in the same
	 * order and the grids come out the same, bit for bit, whichever thread does which part.
	 */
	function scatterPart(which) {
		const n = job[J_N], several = job[J_SEVERAL] !== 0;
		const { x, y, vx, vy, cux, cuy, cvx, cvy, density, viscosity, kind } = particles;
		const uValue = U.value, uMass = U.mass, uVolume = U.volume, vValue = V.value, vMass = V.mass, vVolume = V.volume;
		const cellFill = cells.fill, cellMass = cells.mass, cellCount = cells.count, cellViscosity = cells.viscosity, cellKinds = cells.kinds;
		const share = 1 / PER_CELL, W = N + 1;
		if (which === 0) {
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
		}
		} else if (which === 1) {
		for (let p = 0; p < n; p += 1) {
			const px = x[p] * PER_H, py = y[p] * PER_H, rho = density[p];
			const ui = Math.floor(px), ax = px - ui, hy = py - 0.5, hj = Math.floor(hy), ty = hy - hj;
			const r0 = hj < 0 ? 0 : hj, r1 = hj + 1 > N - 1 ? N - 1 : hj + 1;
			const vj = Math.floor(py), ay = py - vj, hx = px - 0.5, hi = Math.floor(hx), tx = hx - hi;
			const c0 = hi < 0 ? 0 : hi, c1 = hi + 1 > N - 1 ? N - 1 : hi + 1;
			// Vertical velocity: faces (c0, vj) (c1, vj) (c0, vj + 1) (c1, vj + 1).
			{
				const w00 = (1 - tx) * (1 - ay), w10 = tx * (1 - ay), w01 = (1 - tx) * ay, w11 = tx * ay;
				const k00 = vj * N + c0, k10 = vj * N + c1, base = vy[p], sx = cvx[p] * H, sy = cvy[p] * H, d0 = c0 - hx, d1 = c1 - hx;
				vVolume[k00] += w00; vMass[k00] += w00 * rho; vValue[k00] += w00 * rho * (base + sx * d0 - sy * ay);
				vVolume[k10] += w10; vMass[k10] += w10 * rho; vValue[k10] += w10 * rho * (base + sx * d1 - sy * ay);
				vVolume[k00 + N] += w01; vMass[k00 + N] += w01 * rho; vValue[k00 + N] += w01 * rho * (base + sx * d0 + sy * (1 - ay));
				vVolume[k10 + N] += w11; vMass[k10 + N] += w11 * rho; vValue[k10 + N] += w11 * rho * (base + sx * d1 + sy * (1 - ay));
			}
		}
		} else if (which === 2) {
		for (let p = 0; p < n; p += 1) {
			const px = x[p] * PER_H, py = y[p] * PER_H, rho = density[p];
			const ui = Math.floor(px), ax = px - ui, hy = py - 0.5, hj = Math.floor(hy), ty = hy - hj;
			const r0 = hj < 0 ? 0 : hj, r1 = hj + 1 > N - 1 ? N - 1 : hj + 1;
			const vj = Math.floor(py), ay = py - vj, hx = px - 0.5, hi = Math.floor(hx), tx = hx - hi;
			const c0 = hi < 0 ? 0 : hi, c1 = hi + 1 > N - 1 ? N - 1 : hi + 1;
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
		}
		} else if (several) {
		for (let p = 0; p < n; p += 1) {
			const px = x[p] * PER_H, py = y[p] * PER_H, rho = density[p];
			const ui = Math.floor(px), ax = px - ui, hy = py - 0.5, hj = Math.floor(hy), ty = hy - hj;
			const r0 = hj < 0 ? 0 : hj, r1 = hj + 1 > N - 1 ? N - 1 : hj + 1;
			const vj = Math.floor(py), ay = py - vj, hx = px - 0.5, hi = Math.floor(hx), tx = hx - hi;
			const c0 = hi < 0 ? 0 : hi, c1 = hi + 1 > N - 1 ? N - 1 : hi + 1;
			// The same at the scale of one particle spacing, for the slip.
			const fx = x[p] * PER_SPACING - 0.5, fy = y[p] * PER_SPACING - 0.5, a0 = Math.floor(fx), b0 = Math.floor(fy), qx = fx - a0, qy = fy - b0;
			const e0 = a0 < 0 ? 0 : a0, e1 = a0 + 1 > FINE - 1 ? FINE - 1 : a0 + 1, f0 = (b0 < 0 ? 0 : b0) * FINE, f1 = (b0 + 1 > FINE - 1 ? FINE - 1 : b0 + 1) * FINE;
			const w00 = (1 - qx) * (1 - qy), w10 = qx * (1 - qy), w01 = (1 - qx) * qy, w11 = qx * qy;
			fineFill[f0 + e0] += w00; fineMass[f0 + e0] += w00 * rho;
			fineFill[f0 + e1] += w10; fineMass[f0 + e1] += w10 * rho;
			fineFill[f1 + e0] += w01; fineMass[f1 + e0] += w01 * rho;
			fineFill[f1 + e1] += w11; fineMass[f1 + e1] += w11 * rho;
		}
		}
	}

	/**
	 * Grid to particles `from` to `to`: each takes its velocity and the velocity's gradient from the grid,
	 * moves with the velocity half a step ahead, and slips if it is a drop the grid cannot see. A
	 * particle reads the grid and writes nothing but itself, so any thread may take any stretch.
	 */
	function gather(from, to) {
		const dt = job[J_DT], gx = job[J_GX], gy = job[J_GY], several = job[J_SEVERAL] !== 0;
		const { x, y, vx, vy, cux, cuy, cvx, cvy, density } = particles;
		const uValue = U.value, vValue = V.value, mixed = cells.mixed, W = N + 1;
		const edge = 1e-6;
		const pull = Math.hypot(gx, gy);
		const slip = several && pull > 0 ? dt * job[J_DRIFT] : 0;
		const aheadX = slip > 0 ? (job[J_REACH] * SPACING * gx) / pull : 0, aheadY = slip > 0 ? (job[J_REACH] * SPACING * gy) / pull : 0;
		const affine = job[J_AFFINE] / H, half = 0.5 * dt, top = SIZE - edge;
		const round = job[J_ROUND] !== 0, rim = RADIUS - edge, rim2 = rim * rim;
		for (let p = from; p < to; p += 1) {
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
			if (round) {
				const ox = mx - CENTRE, oy = my - CENTRE, o2 = ox * ox + oy * oy;
				if (o2 > rim2) { const back = rim / Math.sqrt(o2); mx = CENTRE + ox * back; my = CENTRE + oy * back; }
				mx *= PER_H; my *= PER_H;
			} else { mx = (mx < edge ? edge : mx > top ? top : mx) * PER_H; my = (my < edge ? edge : my > top ? top : my) * PER_H; }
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
			if (round) {
				const ox = nx - CENTRE, oy = ny - CENTRE, o2 = ox * ox + oy * oy;
				if (o2 > rim2) { const back = rim / Math.sqrt(o2); nx = CENTRE + ox * back; ny = CENTRE + oy * back; }
				x[p] = nx; y[p] = ny;
			} else { x[p] = nx < edge ? edge : nx > top ? top : nx; y[p] = ny < edge ? edge : ny > top ? top : ny; }
		}
	}

	/**
	 * The crew: the thread that simulates and its helpers, if the box lies in shared memory. A job is cut
	 * into pieces (the four parts of `scatterPart`, stretches of particles for `gather`, `settle` and `shift`); whoever is
	 * free claims the next piece, the simulating thread among them, and it goes on when all are done.
	 * `ctl` is theirs to talk through: the job's number (EPOCH), the pieces left with that number on
	 * them (CLAIM), the pieces done (DONE), which job (WHAT), whether helpers keep watch between jobs
	 * or sleep (SPIN), how many of them may work (ACTIVE) and how many there are (ALIVE).
	 */
	const ctl = memory ? new Int32Array(memory, 0, 16) : new Int32Array(16);
	const EPOCH = 0, CLAIM = 1, DONE = 2, WHAT = 3, SPIN = 4, ACTIVE = 5, ALIVE = 6;
	const PARTS = 4, STRETCHES = 16;
	function piece(what, index) {
		if (what === 1) scatterPart(index);
		else {
			const n = job[J_N], size = Math.ceil(n / STRETCHES), from = Math.min(n, index * size), to = Math.min(n, (index + 1) * size);
			if (what === 2) gather(from, to);
			else if (what === 3) settle(from, to);
			else shift(from, to);
		}
	}
	/** Takes pieces of job `tag` until none is left. A piece is claimed by lowering CLAIM while it still carries the tag. */
	function labour(tag) {
		for (;;) {
			const claim = Atomics.load(ctl, CLAIM);
			if (claim >>> 16 !== tag || (claim & 0xffff) === 0) return;
			if (Atomics.compareExchange(ctl, CLAIM, claim, claim - 1) !== claim) continue;
			piece(Atomics.load(ctl, WHAT), (claim & 0xffff) - 1);
			Atomics.add(ctl, DONE, 1);
		}
	}
	/** Runs a job with whoever helps and returns when every piece is done. */
	function together(what, pieces) {
		const tag = ((Atomics.load(ctl, EPOCH) + 1) & 0x7fff) || 1;
		Atomics.store(ctl, WHAT, what);
		Atomics.store(ctl, DONE, 0);
		Atomics.store(ctl, CLAIM, (tag << 16) | pieces);
		Atomics.store(ctl, EPOCH, tag);
		labour(tag);
		for (let waited = 0, since = 0; Atomics.load(ctl, DONE) < pieces; waited += 1) {
			// A helper that took a piece and never finished it (its thread was ended) would hold this one for ever.
			if ((waited & 0xfffff) !== 0xfffff) continue;
			if (since === 0) since = performance.now();
			else if (performance.now() - since > 5000) throw new Error('a helper thread did not finish its piece');
		}
	}
	/** What a helper thread does from the moment it has built the box: it never returns. */
	function serve(index) {
		let seen = Atomics.load(ctl, EPOCH);
		Atomics.add(ctl, ALIVE, 1);
		for (;;) {
			let idle = 0;
			while (Atomics.load(ctl, EPOCH) === seen) {
				// Told to sleep, or not among those who may work: asleep until that changes (`use` wakes it) or a while has passed.
				if (Atomics.load(ctl, SPIN) === 0 || index >= Atomics.load(ctl, ACTIVE)) Atomics.wait(ctl, EPOCH, seen, 100);
				// Keeping watch, but no job has come for some milliseconds: the other thread has stopped
				// without saying so. Look once a millisecond instead of burning a core for it.
				else if (idle > 4000000) Atomics.wait(ctl, EPOCH, seen, 1);
				else idle += 1;
			}
			seen = Atomics.load(ctl, EPOCH);
			if (index < Atomics.load(ctl, ACTIVE)) labour(seen);
		}
	}

	function step(dt, gx, gy) {
		const { n } = particles;
		let mark = performance.now(), now = mark;
		for (const grid of [U, V]) { grid.value.fill(0); grid.mass.fill(0); grid.volume.fill(0); grid.rate.fill(0); }
		cells.fill.fill(0); cells.mass.fill(0); cells.viscosity.fill(0); cells.count.fill(0); cells.fluid.fill(0);
		const several = kinds.length > 1 && options.driftSeconds > 0;
		if (several) { fine.fill.fill(0); fine.mass.fill(0); cells.kinds.fill(0); }
		const cellKinds = cells.kinds, mixed = cells.mixed;
		const uValue = U.value, uMass = U.mass, uVolume = U.volume, vValue = V.value, vMass = V.mass, vVolume = V.volume;
		job[J_N] = n; job[J_SEVERAL] = several ? 1 : 0; job[J_DT] = dt; job[J_GX] = gx; job[J_GY] = gy;
		job[J_DRIFT] = options.driftSeconds; job[J_REACH] = options.driftReach; job[J_AFFINE] = options.affine; job[J_ROUND] = wall.round ? 1 : 0;
		// With helpers at work the two loops over the particles are shared out; `pieces` does the same on this thread alone, for the checks.
		const helped = memory !== null && Atomics.load(ctl, ACTIVE) > 0;
		if (helped) together(1, PARTS);
		else if (options.pieces) for (let part = 0; part < PARTS; part += 1) piece(1, part);
		else scatter();
		if (wall.round) mirrorFill(n, gx, gy);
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
			cells.fluid[c] = (sharp ? cells.distance[c] < 0 : cells.count[c] > 0) && wall.inside[c] !== 0 ? 1 : 0;
		}
		for (let k = 0; k < uValue.length; k += 1) uValue[k] = uVolume[k] > 0 ? uValue[k] / uMass[k] + dt * gx : 0;
		for (let k = 0; k < vValue.length; k += 1) vValue[k] = vVolume[k] > 0 ? vValue[k] / vMass[k] + dt * gy : 0;
		// The round wall is not the grid's edge. Its faces are left alone until the pressure has been
		// solved: set to zero only where the circle touches the edge, they pulled on a viscous liquid
		// there and nowhere else along the wall, which kept syrup at rest turning.
		if (!wall.round) walls();
		now = performance.now(); spent.transfer += now - mark; mark = now;
		stats.viscousStages += applyViscosity(dt);
		if (!wall.round) walls();
		now = performance.now(); spent.viscosity += now - mark; mark = now;
		project(dt);
		extend(U);
		extend(V);
		if (wall.round) slideAlongWall();
		else walls();
		now = performance.now(); spent.pressure += now - mark; mark = now;
		if (helped) together(2, STRETCHES);
		else if (options.pieces) for (let stretch = 0; stretch < STRETCHES; stretch += 1) piece(2, stretch);
		else gather(0, n);
		if (ports.count > 0) {
			for (let m = 0; m < ports.count; m += 1) if (ports.inlet[m] && pipes.flow[ports.pipe[m]] > 0) takeIn(m, dt);
			for (let m = 0; m < ports.count; m += 1) if (!ports.inlet[m] && pipes.flow[ports.pipe[m]] > 0) letOut(m, gx, gy);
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
	const pairs = { starts: take(Uint32Array, FINE * FINE + 1), cursor: take(Uint32Array, FINE * FINE), items: take(Uint32Array, CAPACITY), home: take(Uint32Array, CAPACITY), shiftX: particle(), shiftY: particle(), pushX: particle(), pushY: particle(), deep: take(Uint8Array, N * N) };
	function separate() {
		const { n, x, y } = particles;
		const rest = options.separation * SPACING, rest2 = rest * rest;
		const { starts, cursor, items, home, pushX, pushY, deep } = pairs;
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
		// The rest is each particle's own business (it reads its neighbours and writes itself), so helpers share it.
		job[J_N] = n; job[J_REST] = options.separation; job[J_STRENGTH] = options.separationStrength; job[J_ROUND] = wall.round ? 1 : 0;
		const helped = memory !== null && Atomics.load(ctl, ACTIVE) > 0;
		if (helped) { together(3, STRETCHES); together(4, STRETCHES); }
		else if (options.pieces) { for (let stretch = 0; stretch < STRETCHES; stretch += 1) piece(3, stretch); for (let stretch = 0; stretch < STRETCHES; stretch += 1) piece(4, stretch); }
		else { settle(0, n); shift(0, n); }
	}

	/**
	 * How far particles `from` to `to` are to move: what their neighbours push (`pushX`, `pushY`), the
	 * push of the images in a wall close by, nothing out of the liquid's surface, a quarter spacing at most.
	 */
	function settle(from, to) {
		const { x, y } = particles;
		const rest = job[J_REST] * SPACING, rest2 = rest * rest, limit = 0.25 * SPACING, strength = job[J_STRENGTH];
		const { starts, items, home, shiftX, shiftY, pushX, pushY, deep } = pairs;
		const round = job[J_ROUND] !== 0, close2 = (RADIUS - rest) ** 2;
		for (let p = from; p < to; p += 1) {
			const px = x[p], py = y[p];
			const wallX = px < 0.5 * SIZE ? 0 : SIZE, wallY = py < 0.5 * SIZE ? 0 : SIZE;
			const nearX = Math.abs(px - wallX) < rest, nearY = Math.abs(py - wallY) < rest;
			let dx = pushX[p], dy = pushY[p];
			if (round) {
				// The same at the round wall: the image of a neighbour lies as far beyond the wall as the neighbour is from it.
				if ((px - CENTRE) * (px - CENTRE) + (py - CENTRE) * (py - CENTRE) > close2) {
					const bx = home[p] % FINE, by = (home[p] - bx) / FINE;
					for (let row = by > 0 ? by - 1 : 0; row <= by + 1 && row < FINE; row += 1) {
						const from = starts[row * FINE + (bx > 0 ? bx - 1 : 0)], to = starts[row * FINE + (bx < FINE - 1 ? bx + 1 : bx) + 1];
						for (let entry = from; entry < to; entry += 1) {
							const q = items[entry], qx = x[q] - CENTRE, qy = y[q] - CENTRE, q2 = qx * qx + qy * qy;
							if (q2 <= close2) continue;
							const outward = (2 * RADIUS) / Math.sqrt(q2) - 1;
							const offX = px - (CENTRE + qx * outward), offY = py - (CENTRE + qy * outward), distance2 = offX * offX + offY * offY;
							if (distance2 >= rest2) continue;
							const distance = Math.sqrt(distance2);
							if (distance > 1e-6 * rest) { const scale = (0.5 * (rest - distance)) / distance; dx += scale * offX; dy += scale * offY; }
							else { const back = (0.5 * rest) / Math.sqrt(q2); dx -= back * qx; dy -= back * qy; }
						}
					}
				}
			} else if (nearX || nearY) {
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
	}

	/** Moves particles `from` to `to` by what `settle` found, each staying on its own velocity field. */
	function shift(from, to) {
		const { x, y, vx, vy, cux, cuy, cvx, cvy } = particles;
		const { shiftX, shiftY } = pairs;
		const round = job[J_ROUND] !== 0, rim = RADIUS - 1e-6, rim2 = rim * rim;
		for (let p = from; p < to; p += 1) {
			if (shiftX[p] === 0 && shiftY[p] === 0) continue;
			let nx, ny;
			if (round) {
				nx = x[p] + shiftX[p]; ny = y[p] + shiftY[p];
				const ox = nx - CENTRE, oy = ny - CENTRE, o2 = ox * ox + oy * oy;
				if (o2 > rim2) { const back = rim / Math.sqrt(o2); nx = CENTRE + ox * back; ny = CENTRE + oy * back; }
			} else { nx = Math.min(SIZE - 1e-6, Math.max(1e-6, x[p] + shiftX[p])); ny = Math.min(SIZE - 1e-6, Math.max(1e-6, y[p] + shiftY[p])); }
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
			const inside = wall.round ? Math.hypot(x[p] - CENTRE, y[p] - CENTRE) <= RADIUS - radius : x[p] >= radius && x[p] <= SIZE - radius && y[p] >= radius && y[p] <= SIZE - radius;
			if (inside && sectors === 0xff) packing.push(1 / sum);
			const v2 = vx[p] * vx[p] + vy[p] * vy[p], own = perKind[kind[p]];
			own.count += 1; own.height += y[p]; own.purity += same / total; own.speed2 += v2;
			height += y[p]; speed2 += v2; fastest = Math.max(fastest, v2); heights[p] = y[p];
			kinetic += 0.5 * density[p] * SPACING * SPACING * v2; potential += density[p] * SPACING * SPACING * G * y[p];
			strips[Math.min(N - 1, Math.floor(x[p] / H))].push(y[p]);
		}
		let envelope = 0;
		for (let index = 0; index < N; index += 1) {
			const strip = strips[index];
			if (strip.length === 0) continue;
			strip.sort((a, b) => a - b);
			// Heights are counted from the floor: in the round wall, from the wall below the strip's middle.
			const floor = wall.round ? CENTRE - Math.sqrt(Math.max(0, RADIUS * RADIUS - ((index + 0.5) * H - CENTRE) ** 2)) : 0;
			envelope += ((strip[Math.min(strip.length - 1, Math.floor(strip.length * 0.98))] - floor) / 0.98) * H;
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
	start.serve = serve;
	return start;
	function start(userOptions) {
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
		shapeWall();
		for (const group of [ports, pipes]) for (const value of Object.values(group)) if (ArrayBuffer.isView(value)) value.fill(0);
		ports.count = 0; pipes.count = 0; pipes.lost = 0; jitter = 0x13579bdf; exchanges = 0;
		seed();
		// The particles as arrays of their number: made anew, when they are next read, after a pipe has changed that number.
		const names = Object.keys(particles).filter((name) => ArrayBuffer.isView(particles[name]));
		let views = null, viewed = -1;
		const view = (name) => {
			if (viewed !== particles.n) { viewed = particles.n; views = Object.fromEntries(names.map((key) => [key, particles[key].subarray(0, viewed)])); }
			return views[name];
		};
		const state = {
			get n() { return particles.n; },
			/** Goes up whenever a pipe has taken particles out or put some in: the arrays then hold other particles than before. */
			get exchanges() { return exchanges; }
		};
		for (const name of names) Object.defineProperty(state, name, { get: () => view(name), enumerable: true });
		return {
			/** The options, liquids and counters are the box's own: they change when a newer simulation starts. */
			options, kinds, stats, spent,
			/** The particles as arrays of their number (`n`): positions, velocities, velocity gradients, liquid, density, viscosity. */
			state,
			/** The grids as the last step left them, for checks: faces, cells and the wall's shares. */
			inner: { U, V, cells, wall },
			/**
			 * Helper threads (see `shareMemory`). `helpers` is how many have joined; `use(count, watch)` lets
			 * that many work from the next step on, and tells all of them to keep watch between jobs
			 * (`watch` true: each keeps a core busy) or to sleep. Without shared memory there are none.
			 */
			threads: {
				get helpers() { return memory ? Atomics.load(ctl, ALIVE) : 0; },
				get working() { return memory ? Atomics.load(ctl, ACTIVE) : 0; },
				use(count, watch) {
					if (!memory) return;
					Atomics.store(ctl, ACTIVE, Math.max(0, Math.min(count | 0, Atomics.load(ctl, ALIVE))));
					Atomics.store(ctl, SPIN, watch ? 1 : 0);
					Atomics.notify(ctl, EPOCH);
				}
			},
			/** The box in metres: its side, a grid cell and the seeded particle spacing. */
			box: { size: SIZE, cell: H, spacing: SPACING, shape: options.shape },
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
				for (let p = 0; p < particles.n; p += 1) if (particles.kind[p] === index) particles.viscosity[p] = kinds[index].viscosity;
			},
			/**
			 * Pipes that carry liquid from one place in the box to another (see `ports` in `build`).
			 * `set([{ flow, capacity, inlets: [{ x, y, radius }], outlets: [{ x, y, radius }] }])` replaces them
			 * while the simulation runs: `flow` is the pump's rate in m^2/s (0 stops it), `capacity` the area of
			 * liquid the pipe holds before any comes out, and the ports are discs in metres (y up). An outlet
			 * may also say `open` (share of its mouth the liquid leaves by, 1 unless said) and `spread` (how far
			 * its outermost nozzles point outward, 0 unless said): with them it scatters the liquid as a shower
			 * head does (see `letOut`). A pipe that stays in the list keeps what it holds. `read()` gives what the pipes hold and what has
			 * passed each port, `content(pipe, parts)` the liquids along a pipe from its outlet end to its inlet end.
			 */
			pipes: {
				set(list) { live(); setPipes(list); },
				read() {
					live();
					return {
						lost: pipes.lost,
						pipes: Array.from({ length: pipes.count }, (_, pipe) => ({ flow: pipes.flow[pipe], capacity: pipes.capacity[pipe], held: pipes.length[pipe] })),
						ports: Array.from({ length: ports.count }, (_, m) => ({
							inlet: ports.inlet[m] === 1, pipe: ports.pipe[m], x: ports.x[m], y: ports.y[m], radius: ports.radius[m], spread: ports.spread[m], open: ports.open[m],
							// Area per second the port moved in the last step as the pressure saw it, and the particles that have passed it, per liquid.
							asked: Math.abs(ports.asked[m]), passed: Array.from(ports.passed.subarray(m * MOST_KINDS, m * MOST_KINDS + kinds.length))
						}))
					};
				},
				content(pipe, parts) {
					live();
					const held = pipes.length[pipe] ?? 0;
					return Array.from({ length: parts }, (_, part) => held === 0 ? -1 : pipes.queue[pipe * CAPACITY + (pipes.head[pipe] + Math.min(held - 1, Math.floor(((part + 0.5) * held) / parts))) % CAPACITY]);
				}
			},
			/** The lab's measures of the current state. */
			diagnostics() { live(); return diagnostics(); }
		};
	}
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
