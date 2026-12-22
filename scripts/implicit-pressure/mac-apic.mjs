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
// Since record 25 a waterwheel may stand in the box (`wheel` on the handle): a wall that turns about a
// fixed axle, driven by a motor or by the liquid that meets its paddles. Since record 26 its paddles may
// be thin plates (3 mm, against a cell of 5 mm), which the grid holds as sheets without thickness.
// Since record 28 a rubber bag may hold the liquid (`bag` on the handle): a closed membrane in the air whose
// nodes move with the liquid, solved together with the pressure (stage 1). Since record 29 the page puts such
// a bag in the box; a bag takes the steps it needs whatever `stepsAtMost` says. Since record 30 a pipe may
// end in the bag: liquid pumped in from what the pipe holds makes the bag swell, liquid drawn out lets it shrink.
// Since record 31 the membrane may rub on the wall it lies on (`friction`): a bag left alone then stays where it is,
// and one that is pushed rolls, the membrane running round the liquid like a track.
// Since record 32 a bag may lie in the liquid of the box (`immersed`): the two liquids are kept on grids of their own
// and meet through the membrane, which the pressure within pushes one way and the pressure without the other.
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
export const MEMORY_BYTES = 6 << 20;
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
		/** Take the rest of an update in one step once this many are done, however fast the liquid is; 0 sets no cap. Not applied while a bag is in the box (see `update`). */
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
	const J_N = 0, J_SEVERAL = 1, J_DT = 2, J_GX = 3, J_GY = 4, J_DRIFT = 5, J_REACH = 6, J_AFFINE = 7, J_ROUND = 8, J_REST = 9, J_STRENGTH = 10, J_LAYER = 11;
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
	// (Twice the cells and one: with liquid around a bag the solver lists the cells of both liquids, see `solve`.)
	const place = () => take(Int32Array, 2 * N * N + 1), entry = () => take(Float64Array, 2 * N * N + 1);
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
		/** The same four as the outer wall alone leaves them: what they go back to where a wheel has lain over them (see `wheel`). */
		uOwn: new Float64Array(uFaces), vOwn: new Float64Array(vFaces), insideOwn: new Uint8Array(N * N), roomOwn: new Float64Array(N * N),
		/** The faces the wall closes that particles next to it still read, with the wall's outward normal there. */
		uShut: new Int32Array(uFaces), uShutX: new Float64Array(uFaces), uShutY: new Float64Array(uFaces), uShutBy: new Float64Array(uFaces), uShutCount: 0,
		vShut: new Int32Array(vFaces), vShutX: new Float64Array(vFaces), vShutY: new Float64Array(vFaces), vShutBy: new Float64Array(vFaces), vShutCount: 0
	};
	/**
	 * A second set of the same arrays (record 32): the liquid around a bag. A bag's own liquid lies on the
	 * grids above, as it does when the bag stands in the air. The liquid around it has grids and particles
	 * of its own: the two meet in the cells the membrane cuts, each on its side of it, each with a velocity
	 * and a pressure of its own there. The functions of the box work on whichever set is in hand (`use`):
	 * the arrays of `U`, `V`, `cells`, `fine`, `particles` and of the wall's shares are exchanged, nothing
	 * is copied. `home` keeps the first set while the other is in hand.
	 *   The exchange has a price outside this file's control (measured in Node 22, ledger record 32): once it
	 * has happened, the compiler no longer takes these arrays for constants, and every simulation of the
	 * same thread, with a bag or without, runs about 15% slower from then on (one that never puts a bag in
	 * liquid is not touched). A page that cares runs its bags in liquid on a thread of their own.
	 */
	const outer = {
		U: faces(N + 1, N), V: faces(N, N + 1),
		cells: { fill: cell(), mass: cell(), viscosity: cell(), count: cell(), density: cell(), distance: cell(), fluid: take(Uint8Array, N * N), held: take(Uint8Array, N * N), loose: take(Uint8Array, N * N), kinds: take(Uint8Array, N * N), kindsAcross: take(Uint8Array, N * N), mixed: take(Uint8Array, N * N), port: take(Uint8Array, N * N), rhs: cell(), p: cell(), diagonal: cell(), normal: cell(), txx: cell(), tyy: cell() },
		fine: { fill: take(Float64Array, FINE * FINE), mass: take(Float64Array, FINE * FINE) },
		particles: { n: 0, x: particle(), y: particle(), vx: particle(), vy: particle(), cux: particle(), cuy: particle(), cvx: particle(), cvy: particle(), kind: take(Uint8Array, CAPACITY), density: particle(), viscosity: particle() },
		/** The shares of the faces and cells that lie outside the membrane (see `shapeAround`). */
		uOpen: new Float64Array(uFaces), vOpen: new Float64Array(vFaces), uPerOpen: new Float64Array(uFaces), vPerOpen: new Float64Array(vFaces), inside: new Uint8Array(N * N), room: new Float64Array(N * N),
		/** For the filling of the cells that look across the membrane (`fillAround`). */
		mark: new Uint8Array(N * N), fillNext: new Float64Array(N * N), massNext: new Float64Array(N * N)
	};
	const home = { U: { ...U }, V: { ...V }, cells: { ...cells }, fine: { ...fine }, particles: { ...particles }, uOpen: wall.uOpen, vOpen: wall.vOpen, uPerOpen: wall.uPerOpen, vPerOpen: wall.vPerOpen, inside: wall.inside, room: wall.room };
	const particleArrays = Object.keys(particles).filter((name) => ArrayBuffer.isView(particles[name]));
	/** Which set is in hand, and a count that goes up whenever particles have moved (for the handle's view of both liquids at once). */
	let inHand = 0, moves = 0;
	/** Takes the box's own arrays in hand (0: the liquid of a scene, or of a bag), or those of the liquid around a bag (1). */
	function use(which) {
		if (which === inHand) return;
		const from = inHand === 0 ? home : outer, to = which === 0 ? home : outer;
		from.particles.n = particles.n;
		Object.assign(U, to.U); Object.assign(V, to.V); Object.assign(cells, to.cells); Object.assign(fine, to.fine); Object.assign(particles, to.particles);
		wall.uOpen = to.uOpen; wall.vOpen = to.vOpen; wall.uPerOpen = to.uPerOpen; wall.vPerOpen = to.vPerOpen; wall.inside = to.inside; wall.room = to.room;
		inHand = which;
	}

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
		wall.uOwn.set(uOpen); wall.vOwn.set(vOpen); wall.insideOwn.set(inside); wall.roomOwn.set(wall.room);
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
	 * The waterwheel (`wheel.set` on the handle, ledger record 25): a hub with straight paddles that turns
	 * about an axle fixed anywhere in the box. It is a wall that moves, and the loops read it the way they
	 * read the outer wall: by the share of each face it leaves open (`wall.uOpen`, `vOpen`), laid over the
	 * outer wall's own shares at every step (`shapeWheel`). On top of that:
	 *   The pressure equation counts what the wheel's part of each face sweeps along (`uSweep`, `vSweep`:
	 * the flow through the closed part of the face per unit of the wheel's speed, exact for a rigid turn),
	 * so the liquid makes way for a paddle and follows behind it.
	 *   A free wheel is turned by the pressure on it. Its speed is one more unknown of the pressure
	 * equation: a wheel far lighter than the liquid in its buckets cannot be pushed step by step, the two
	 * have to agree within the step. That adds one row and column to the system, `pull s s^T` with `s`
	 * the sweep of each cell, which the conjugate gradients take in passing (`solve`). With
	 * `drive: 'motor'` the wheel turns at a set speed whatever the liquid does.
	 *   Particles that fly into the wheel (drops the grid does not see) are stopped at its faces and
	 * pass their momentum on to it (`keepOut`).
	 *   Open shares alone hold the liquid back only where a paddle is thicker than a cell is wide from corner
	 * to corner (7.1 mm): a thinner one leaves cells with an opening on either side, and the liquid runs
	 * through them. A thin paddle (`wheel.thin`, record 26) is therefore also a sheet without thickness along
	 * its middle: every face whose two cells have their centres on different sides of that sheet is closed
	 * whole (`shutAcross`), which leaves no way round but past the tip, and each cell counts for its filling
	 * only the particles on its own side of the sheet (`forgetBehind`, `narrowView`). The particles
	 * themselves meet the paddle's real faces (`keepOut`). A thick paddle is laid as it was in record 25.
	 * Nothing here uses a sine or a cosine, which differ in their last bits between engines: the wheel's
	 * position is the unit vector along its first paddle, turned by a rational rotation at every step.
	 */
	const MOST_PADDLES = 12;
	const FINER = 4 * N;
	/** A cell that sees less open space than this share of its view pools it with its four neighbours' (see `fillAtWheel`); with less than WHEEL_POOL between the five, it takes its neighbours' filling. */
	const WHEEL_SEES = 0.8, WHEEL_POOL = 0.5;
	const TENT = Float64Array.of(0.125, 0.375, 0.625, 0.875, 0.875, 0.625, 0.375, 0.125);
	// The cosine and sine of a full turn divided by the number of paddles, from square roots alone.
	const PADDLE_TURN = {
		2: [-1, 0], 3: [-0.5, Math.sqrt(3) / 2], 4: [0, 1], 5: [(Math.sqrt(5) - 1) / 4, Math.sqrt(10 + 2 * Math.sqrt(5)) / 4], 6: [0.5, Math.sqrt(3) / 2],
		8: [Math.sqrt(0.5), Math.sqrt(0.5)], 10: [(1 + Math.sqrt(5)) / 4, Math.sqrt(10 - 2 * Math.sqrt(5)) / 4], 12: [Math.sqrt(3) / 2, 0.5]
	};
	const wheel = {
		on: false, free: true,
		/** Whether the paddles are too thin for open shares alone to hold the liquid back (see above). */
		thin: false,
		/** The axle, the paddles' length from it, the hub's radius, half a paddle's thickness, how far the corners of a paddle's tip lie from the axle, and the number of paddles. */
		x: 0, y: 0, radius: 0, hub: 0, half: 0, outer: 0, count: 0,
		/** Where the first paddle points (a unit vector), the speed in rad/s (counter-clockwise, y up), the speed a motor holds, and the turns so far in radians. */
		cos: 1, sin: 0, speed: 0, held: 0, turned: 0,
		/** Moment of inertia per metre of depth (kg m), the material's density it came from, the rate at which the bearing slows a free wheel (1/s), and the part of that rate given as a braking torque per unit of speed (N s per metre of depth; see `setWheel`). */
		inertia: 1, density: 0, friction: 0, load: 0,
		/** The last step's torque on the wheel per metre of depth (N): from the pressure, and from the particles it stopped. */
		torque: 0, struck: 0,
		/** In the step at hand: the speed the wheel would have if the liquid did not push it, the change of speed per unit of the pressure's sum over `s`, and that change as the last solve left it. */
		ahead: 0, pull: 0, lift: 0,
		/** The paddles' directions in the wheel's own frame and, as it stands now, in the box. */
		ex: new Float64Array(MOST_PADDLES), ey: new Float64Array(MOST_PADDLES), dx: new Float64Array(MOST_PADDLES), dy: new Float64Array(MOST_PADDLES),
		/** The cells the wheel lies over on the grids, if it has been laid on them. */
		laid: false, i0: 0, i1: 0, j0: 0, j1: 0,
		uSweep: new Float64Array(uFaces), vSweep: new Float64Array(vFaces), s: new Float64Array(N * N),
		/** How much of a quarter-cell sample the wheel covers, and the share of what each cell looks at for its filling that the wheel leaves open. */
		covered: new Float64Array(FINER * FINER), reach: new Float64Array(N * N).fill(1),
		mark: new Uint8Array(N * N).fill(1), fillNext: new Float64Array(N * N), massNext: new Float64Array(N * N),
		/** The faces the wheel closes, with its outward normal there (in the box's frame) and what `slideAlongWheel` is about to take out of each. */
		uShut: new Int32Array(uFaces), uShutX: new Float64Array(uFaces), uShutY: new Float64Array(uFaces), uShutBy: new Float64Array(uFaces), uShutCount: 0,
		vShut: new Int32Array(vFaces), vShutX: new Float64Array(vFaces), vShutY: new Float64Array(vFaces), vShutBy: new Float64Array(vFaces), vShutCount: 0,
		uShutMark: new Uint8Array(uFaces), vShutMark: new Uint8Array(vFaces),
		/** Where the particles were before they last moved (a step, or the spreading at the end of an update), for `keepOut` to see who went through a paddle. */
		wasX: new Float64Array(CAPACITY), wasY: new Float64Array(CAPACITY),
		/** The paddles near the cell or particle at hand (`narrowView`, `forgetBehind`): which, and where it lies along and across each. */
		nearby: new Int32Array(MOST_PADDLES), nearAlong: new Float64Array(MOST_PADDLES), nearAcross: new Float64Array(MOST_PADDLES),
		/** The cells that carry pressure and that the wheel sweeps, as places in the solver's list. */
		slots: new Int32Array(N * N), sweeps: new Float64Array(N * N)
	};
	const facing = { d: 0, x: 0, y: 0 };
	const spans = new Float64Array(2 * (MOST_PADDLES + 1));
	const covering = { length: 0, moment: 0 };

	/**
	 * The wheel's face nearest a point, given in the wheel's own frame from the axle: into `facing` go how
	 * far outside the wheel the point is (negative inside) and the outward normal there, in the same frame.
	 */
	function nearestFace(lx, ly) {
		const R = wheel.radius, w = wheel.half, count = wheel.count, ex = wheel.ex, ey = wheel.ey;
		const r = Math.sqrt(lx * lx + ly * ly);
		let best = r - wheel.hub, nx = r > 1e-12 ? lx / r : 1, ny = r > 1e-12 ? ly / r : 0;
		for (let k = 0; k < count; k += 1) {
			// The paddle runs from the axle to its tip; its end at the axle lies in the hub.
			const along = lx * ex[k] + ly * ey[k];
			if (along <= 0) continue;
			const side = ex[k] * ly - ey[k] * lx, across = (side < 0 ? -side : side) - w;
			if (across >= best) continue;
			const beyond = along - R;
			if (beyond >= best) continue;
			if (across <= 0 && beyond <= 0) {
				// Inside this paddle: out by its side or by its tip, whichever is nearer.
				if (across > beyond) { best = across; nx = side < 0 ? ey[k] : -ey[k]; ny = side < 0 ? -ex[k] : ex[k]; }
				else { best = beyond; nx = ex[k]; ny = ey[k]; }
			} else {
				const ox = beyond > 0 ? beyond : 0, oy = across > 0 ? across : 0, away = Math.sqrt(ox * ox + oy * oy);
				if (away >= best) continue;
				best = away;
				const oys = side < 0 ? -oy : oy;
				nx = (ox * ex[k] - oys * ey[k]) / away; ny = (ox * ey[k] + oys * ex[k]) / away;
			}
		}
		facing.d = best; facing.x = nx; facing.y = ny;
	}

	/**
	 * The part of a grid face the wheel covers. `fixed` is the face's place across its own length, `lo`
	 * and `hi` are its ends along it, all measured from the axle; `upright` says the face stands upright
	 * (it carries the horizontal velocity). Into `covering` go the covered length and its first moment
	 * about the axle, the integral of the place along the face over the covered part.
	 */
	function cover(fixed, lo, hi, upright) {
		const R = wheel.radius, w = wheel.half;
		const closest = lo > 0 ? lo : hi < 0 ? hi : 0;
		covering.length = 0; covering.moment = 0;
		if (fixed * fixed + closest * closest >= wheel.outer * wheel.outer) return;
		let count = 0;
		const hub2 = wheel.hub * wheel.hub - fixed * fixed;
		if (hub2 > 0) {
			const half = Math.sqrt(hub2), a = lo > -half ? lo : -half, b = hi < half ? hi : half;
			if (b > a) { spans[0] = a; spans[1] = b; count = 1; }
		}
		const middle = 0.5 * (lo + hi), halfLength = 0.5 * (hi - lo);
		for (let k = 0; k < wheel.count; k += 1) {
			const ex = wheel.dx[k], ey = wheel.dy[k];
			// Along the paddle and across it the place t on the face lies at aA + t bA and aB + t bB.
			const aA = upright ? fixed * ex : fixed * ey, bA = upright ? ey : ex, aB = upright ? -fixed * ey : fixed * ex, bB = upright ? ex : -ey;
			const reachB = halfLength * (bB < 0 ? -bB : bB), midB = aB + middle * bB;
			if (midB > w + reachB || midB < -w - reachB) continue;
			const reachA = halfLength * (bA < 0 ? -bA : bA), midA = aA + middle * bA;
			if (midA > R + reachA || midA < -reachA) continue;
			let a = lo, b = hi;
			if (bA > 1e-12) { const from = -aA / bA, to = (R - aA) / bA; if (from > a) a = from; if (to < b) b = to; }
			else if (bA < -1e-12) { const from = (R - aA) / bA, to = -aA / bA; if (from > a) a = from; if (to < b) b = to; }
			else if (aA < 0 || aA > R) continue;
			if (bB > 1e-12) { const from = (-w - aB) / bB, to = (w - aB) / bB; if (from > a) a = from; if (to < b) b = to; }
			else if (bB < -1e-12) { const from = (w - aB) / bB, to = (-w - aB) / bB; if (from > a) a = from; if (to < b) b = to; }
			else if (aB < -w || aB > w) continue;
			if (!(b > a)) continue;
			// Kept in the order of their starts.
			let at = count;
			while (at > 0 && spans[2 * at - 2] > a) { spans[2 * at] = spans[2 * at - 2]; spans[2 * at + 1] = spans[2 * at - 1]; at -= 1; }
			spans[2 * at] = a; spans[2 * at + 1] = b; count += 1;
		}
		if (count === 0) return;
		let length = 0, moment = 0, from = spans[0], to = spans[1];
		for (let m = 1; m < count; m += 1) {
			if (spans[2 * m] > to) { length += to - from; moment += 0.5 * (to * to - from * from); from = spans[2 * m]; to = spans[2 * m + 1]; }
			else if (spans[2 * m + 1] > to) to = spans[2 * m + 1];
		}
		covering.length = length + to - from; covering.moment = moment + 0.5 * (to * to - from * from);
	}

	/** Takes the wheel off the grids: the cells it lay over are the outer wall's alone again. */
	function liftWheel() {
		if (!wheel.laid) return;
		const { uOpen, vOpen, uPerOpen, vPerOpen, inside, room, uOwn, vOwn, insideOwn, roomOwn } = wall;
		const { i0, i1, j0, j1, uSweep, vSweep, s, reach, mark, covered } = wheel;
		for (let j = j0; j <= j1; j += 1) for (let i = i0; i <= i1 + 1; i += 1) { const k = j * (N + 1) + i; uOpen[k] = uOwn[k]; uPerOpen[k] = uOwn[k] > 0 ? 1 / uOwn[k] : 0; uSweep[k] = 0; }
		for (let j = j0; j <= j1 + 1; j += 1) for (let i = i0; i <= i1; i += 1) { const k = j * N + i; vOpen[k] = vOwn[k]; vPerOpen[k] = vOwn[k] > 0 ? 1 / vOwn[k] : 0; vSweep[k] = 0; }
		for (let j = j0; j <= j1; j += 1) for (let i = i0; i <= i1; i += 1) { const c = j * N + i; inside[c] = insideOwn[c]; room[c] = roomOwn[c]; s[c] = 0; }
		for (let j = j0 > 0 ? j0 - 1 : 0; j <= j1 + 1 && j < N; j += 1) for (let i = i0 > 0 ? i0 - 1 : 0; i <= i1 + 1 && i < N; i += 1) { reach[j * N + i] = 1; mark[j * N + i] = 1; }
		for (let b = 4 * j0; b < 4 * j1 + 4; b += 1) covered.fill(0, b * FINER + 4 * i0, b * FINER + 4 * i1 + 4);
		for (let m = 0; m < wheel.uShutCount; m += 1) wheel.uShutMark[wheel.uShut[m]] = 0;
		for (let m = 0; m < wheel.vShutCount; m += 1) wheel.vShutMark[wheel.vShut[m]] = 0;
		wheel.uShutCount = 0; wheel.vShutCount = 0;
		wheel.laid = false;
	}

	/** Marks the quarter-cell samples that a paddle or the hub covers (by how much, at its edge), within the cells the wheel lies over. */
	function paint(fromX, toX, fromY, toY, k) {
		const { covered, i0, i1, j0, j1 } = wheel;
		const quarter = 0.25 * H, perQuarter = 4 * PER_H, cx = wheel.x, cy = wheel.y, R = wheel.radius, w = wheel.half, hub = wheel.hub;
		let a0 = Math.floor((cx + fromX - quarter) * perQuarter - 0.5), a1 = Math.ceil((cx + toX + quarter) * perQuarter - 0.5), b0 = Math.floor((cy + fromY - quarter) * perQuarter - 0.5), b1 = Math.ceil((cy + toY + quarter) * perQuarter - 0.5);
		if (a0 < 4 * i0) a0 = 4 * i0; if (a1 > 4 * i1 + 3) a1 = 4 * i1 + 3; if (b0 < 4 * j0) b0 = 4 * j0; if (b1 > 4 * j1 + 3) b1 = 4 * j1 + 3;
		const ex = k < 0 ? 0 : wheel.dx[k], ey = k < 0 ? 0 : wheel.dy[k];
		for (let b = b0; b <= b1; b += 1) {
			const ry = (b + 0.5) * quarter - cy;
			for (let a = a0; a <= a1; a += 1) {
				const rx = (a + 0.5) * quarter - cx;
				let outside;
				if (k < 0) outside = Math.sqrt(rx * rx + ry * ry) - hub;
				else {
					const along = rx * ex + ry * ey, side = ex * ry - ey * rx, across = (side < 0 ? -side : side) - w, beyond = along - R;
					outside = across > beyond ? across : beyond;
					if (-along > outside) outside = -along;
				}
				const share = 0.5 - outside * perQuarter;
				if (share > covered[b * FINER + a]) covered[b * FINER + a] = share > 1 ? 1 : share;
			}
		}
	}

	/**
	 * Lays the wheel, as it stands now, over the grids: the faces' open shares and what their closed
	 * parts sweep, the cells' room, and the share of each cell's view that is not wheel.
	 */
	function shapeWheel() {
		liftWheel();
		const { uOpen, vOpen, uPerOpen, vPerOpen, inside, room, uOwn, vOwn, roomOwn } = wall;
		const { uSweep, vSweep, s, reach, covered, ex, ey, dx, dy } = wheel;
		const cx = wheel.x, cy = wheel.y, R = wheel.radius, w = wheel.half, cos = wheel.cos, sin = wheel.sin, quarter = 0.25 * H;
		for (let k = 0; k < wheel.count; k += 1) { dx[k] = ex[k] * cos - ey[k] * sin; dy[k] = ex[k] * sin + ey[k] * cos; }
		const span = wheel.outer + quarter;
		const i0 = Math.max(0, Math.floor((cx - span) * PER_H)), i1 = Math.min(N - 1, Math.floor((cx + span) * PER_H));
		const j0 = Math.max(0, Math.floor((cy - span) * PER_H)), j1 = Math.min(N - 1, Math.floor((cy + span) * PER_H));
		wheel.i0 = i0; wheel.i1 = i1; wheel.j0 = j0; wheel.j1 = j1; wheel.laid = true;
		let uShutCount = 0, vShutCount = 0;
		for (let j = j0; j <= j1; j += 1) {
			for (let i = i0; i <= i1 + 1; i += 1) {
				const k = j * (N + 1) + i, lo = j * H - cy, hi = lo + H, fixed = i * H - cx;
				cover(fixed, lo, hi, true);
				if (covering.length === 0) continue;
				// A sliver of a face carries no flow worth having: the wheel then closes the face whole, and sweeps with all of it.
				let open = 1 - covering.length * PER_H, moment = covering.moment;
				if (open < 0.1) {
					open = 0; moment = 0.5 * (hi * hi - lo * lo);
					const mid = lo + 0.5 * H;
					nearestFace(fixed * cos + mid * sin, mid * cos - fixed * sin);
					wheel.uShut[uShutCount] = k; wheel.uShutX[uShutCount] = facing.x * cos - facing.y * sin; wheel.uShutY[uShutCount] = facing.x * sin + facing.y * cos; uShutCount += 1;
					wheel.uShutMark[k] = 1;
				}
				const share = uOwn[k] * open;
				uOpen[k] = share < 0.1 ? 0 : share; uPerOpen[k] = share < 0.1 ? 0 : 1 / share;
				uSweep[k] = -moment * PER_H * PER_H;
			}
		}
		for (let j = j0; j <= j1 + 1; j += 1) {
			for (let i = i0; i <= i1; i += 1) {
				const k = j * N + i, lo = i * H - cx, hi = lo + H, fixed = j * H - cy;
				cover(fixed, lo, hi, false);
				if (covering.length === 0) continue;
				let open = 1 - covering.length * PER_H, moment = covering.moment;
				if (open < 0.1) {
					open = 0; moment = 0.5 * (hi * hi - lo * lo);
					const mid = lo + 0.5 * H;
					nearestFace(mid * cos + fixed * sin, fixed * cos - mid * sin);
					wheel.vShut[vShutCount] = k; wheel.vShutX[vShutCount] = facing.x * cos - facing.y * sin; wheel.vShutY[vShutCount] = facing.x * sin + facing.y * cos; vShutCount += 1;
					wheel.vShutMark[k] = 1;
				}
				const share = vOwn[k] * open;
				vOpen[k] = share < 0.1 ? 0 : share; vPerOpen[k] = share < 0.1 ? 0 : 1 / share;
				vSweep[k] = moment * PER_H * PER_H;
			}
		}
		wheel.uShutCount = uShutCount; wheel.vShutCount = vShutCount;
		if (wheel.thin) shutAcross();
		paint(-wheel.hub, wheel.hub, -wheel.hub, wheel.hub, -1);
		for (let k = 0; k < wheel.count; k += 1) {
			const tipX = R * dx[k], tipY = R * dy[k], wideX = w * (dy[k] < 0 ? -dy[k] : dy[k]), wideY = w * (dx[k] < 0 ? -dx[k] : dx[k]);
			paint((tipX < 0 ? tipX : 0) - wideX, (tipX > 0 ? tipX : 0) + wideX, (tipY < 0 ? tipY : 0) - wideY, (tipY > 0 ? tipY : 0) + wideY, k);
		}
		for (let j = j0; j <= j1; j += 1) {
			for (let i = i0; i <= i1; i += 1) {
				const c = j * N + i;
				inside[c] = uOpen[j * (N + 1) + i] + uOpen[j * (N + 1) + i + 1] + vOpen[j * N + i] + vOpen[(j + 1) * N + i] > 0 ? 1 : 0;
				let solid = 0;
				for (let b = 4 * j; b < 4 * j + 4; b += 1) for (let a = 4 * i; a < 4 * i + 4; a += 1) solid += covered[b * FINER + a];
				room[c] = roomOwn[c] * (1 - solid / 16);
				s[c] = uSweep[j * (N + 1) + i + 1] - uSweep[j * (N + 1) + i] + vSweep[(j + 1) * N + i] - vSweep[j * N + i];
			}
		}
		// What a cell looks at for its filling is a tent two cells wide; past the box's edge it sees the box mirrored.
		for (let j = j0 > 0 ? j0 - 1 : 0; j <= j1 + 1 && j < N; j += 1) {
			for (let i = i0 > 0 ? i0 - 1 : 0; i <= i1 + 1 && i < N; i += 1) {
				let solid = 0;
				for (let b = 0; b < 8; b += 1) {
					let row = 4 * j - 2 + b;
					if (row < 0) row = -1 - row; else if (row >= FINER) row = 2 * FINER - 1 - row;
					let line = 0;
					for (let a = 0; a < 8; a += 1) {
						let column = 4 * i - 2 + a;
						if (column < 0) column = -1 - column; else if (column >= FINER) column = 2 * FINER - 1 - column;
						line += TENT[a] * covered[row * FINER + column];
					}
					solid += TENT[b] * line;
				}
				reach[j * N + i] = 1 - solid / 16;
			}
		}
		if (wheel.thin) narrowView();
	}

	/**
	 * A thin paddle as a sheet along its middle, from the axle to the tip: closes whole every face whose two
	 * cells have their centres on different sides of it, with the sheet between the two. The sheet passes
	 * between two neighbouring centres once in every row of cells it runs through (a face of the horizontal
	 * velocity) and once in every column (one of the vertical), so each paddle closes a staircase of faces:
	 * liquid that goes from cell to cell cannot get to the other side but past the tip. Such a face sweeps
	 * with all of itself, as the faces do that the wheel covers but for a sliver.
	 *   A centre that lies on the sheet counts as on the side where `across` is negative, here and wherever
	 * else a side is asked for (`narrowView`, `forgetBehind`): the three have to agree, or a cell would
	 * count as its own the liquid of a side it has no open face to.
	 *   The staircase changes a face at a time as the wheel turns, where a thick paddle's shares change
	 * smoothly. A wheel at rest can stand right where a centre changes sides, and trembles there (0.1 to
	 * 0.2 rad/s, in place) while a cell at a paddle in the liquid's surface is liquid at one step and air
	 * at the next. (Tried against it: a centre inside a paddle kept its side until the paddle had passed
	 * it with all its thickness. That cell was quiet, but a wheel of four paddles half in water then swung
	 * to and fro at 3 rad/s without end, where it had trembled at 0.3; taken out again, record 26.)
	 */
	function shutAcross() {
		const { uOpen, vOpen, uPerOpen, vPerOpen } = wall;
		const { uSweep, vSweep, uShut, vShut, uShutX, uShutY, vShutX, vShutY, uShutMark, vShutMark, dx, dy, i0, i1, j0, j1 } = wheel;
		const cx = wheel.x, cy = wheel.y, R = wheel.radius;
		let uShutCount = wheel.uShutCount, vShutCount = wheel.vShutCount;
		for (let k = 0; k < wheel.count; k += 1) {
			const ex = dx[k], ey = dy[k], tipX = cx + R * ex, tipY = cy + R * ey;
			// The cells whose centres lie about the sheet, one more on every side.
			let a0 = Math.floor((cx < tipX ? cx : tipX) * PER_H - 0.5), a1 = Math.ceil((cx < tipX ? tipX : cx) * PER_H - 0.5) + 1;
			let b0 = Math.floor((cy < tipY ? cy : tipY) * PER_H - 0.5), b1 = Math.ceil((cy < tipY ? tipY : cy) * PER_H - 0.5) + 1;
			if (a0 < i0) a0 = i0; if (a1 > i1) a1 = i1; if (b0 < j0) b0 = j0; if (b1 > j1) b1 = j1;
			for (let j = b0; j <= b1; j += 1) {
				const py = (j + 0.5) * H - cy;
				for (let i = a0; i <= a1; i += 1) {
					const px = (i + 0.5) * H - cx, across = ex * py - ey * px, along = px * ex + py * ey;
					if (i > a0) {
						// The face to the left: between this cell and the one before it in the row.
						const qx = (i - 0.5) * H - cx, other = ex * py - ey * qx;
						if ((other > 0) !== (across > 0)) {
							const at = along + (across / (across - other)) * (qx * ex + py * ey - along), m = j * (N + 1) + i;
							if (at >= 0 && at <= R && !uShutMark[m]) {
								const lo = j * H - cy, hi = lo + H;
								uOpen[m] = 0; uPerOpen[m] = 0; uSweep[m] = -(0.5 * (hi * hi - lo * lo)) * PER_H * PER_H;
								uShut[uShutCount] = m; uShutX[uShutCount] = -ey; uShutY[uShutCount] = ex; uShutCount += 1; uShutMark[m] = 1;
							}
						}
					}
					if (j > b0) {
						// The face below: between this cell and the one under it.
						const qy = (j - 0.5) * H - cy, other = ex * qy - ey * px;
						if ((other > 0) !== (across > 0)) {
							const at = along + (across / (across - other)) * (px * ex + qy * ey - along), m = j * N + i;
							if (at >= 0 && at <= R && !vShutMark[m]) {
								const lo = i * H - cx, hi = lo + H;
								vOpen[m] = 0; vPerOpen[m] = 0; vSweep[m] = 0.5 * (hi * hi - lo * lo) * PER_H * PER_H;
								vShut[vShutCount] = m; vShutX[vShutCount] = -ey; vShutY[vShutCount] = ex; vShutCount += 1; vShutMark[m] = 1;
							}
						}
					}
				}
			}
		}
		wheel.uShutCount = uShutCount; wheel.vShutCount = vShutCount;
	}

	/**
	 * Takes out of a cell's view what lies behind a thin paddle: a quarter-cell sample on the other side
	 * of the paddle's sheet from the cell's centre, with the sheet between the two. The cell does not count
	 * the particles there either (`forgetBehind`), so its filling stays that of its own side: without
	 * this, liquid on one side of a paddle and air on the other read as half a filling on both.
	 */
	function narrowView() {
		const { reach, covered, dx, dy, nearby, nearAlong, nearAcross, i0, i1, j0, j1 } = wheel;
		const cx = wheel.x, cy = wheel.y, R = wheel.radius, count = wheel.count, quarter = 0.25 * H;
		for (let j = j0 > 0 ? j0 - 1 : 0; j <= j1 + 1 && j < N; j += 1) {
			for (let i = i0 > 0 ? i0 - 1 : 0; i <= i1 + 1 && i < N; i += 1) {
				// The paddles whose sheet passes through what the cell looks at: a square of two cells about its centre.
				const px = (i + 0.5) * H - cx, py = (j + 0.5) * H - cy;
				let near = 0;
				for (let k = 0; k < count; k += 1) {
					const ex = dx[k], ey = dy[k], across = ex * py - ey * px, wide = H * ((ex < 0 ? -ex : ex) + (ey < 0 ? -ey : ey));
					if (across >= wide || across <= -wide) continue;
					const along = px * ex + py * ey;
					if (along <= -wide || along >= R + wide) continue;
					nearby[near] = k; nearAlong[near] = along; nearAcross[near] = across; near += 1;
				}
				if (near === 0) continue;
				let hidden = 0;
				for (let b = 0; b < 8; b += 1) {
					let row = 4 * j - 2 + b;
					if (row < 0) row = -1 - row; else if (row >= FINER) row = 2 * FINER - 1 - row;
					const sy = (row + 0.5) * quarter - cy;
					for (let a = 0; a < 8; a += 1) {
						let column = 4 * i - 2 + a;
						if (column < 0) column = -1 - column; else if (column >= FINER) column = 2 * FINER - 1 - column;
						const open = 1 - covered[row * FINER + column];
						if (open <= 0) continue;
						const sx = (column + 0.5) * quarter - cx;
						for (let e = 0; e < near; e += 1) {
							const k = nearby[e], across = dx[k] * sy - dy[k] * sx, from = nearAcross[e];
							if ((across > 0) === (from > 0)) continue;
							const at = nearAlong[e] + (from / (from - across)) * (sx * dx[k] + sy * dy[k] - nearAlong[e]);
							if (at < 0 || at > R) continue;
							hidden += TENT[b] * TENT[a] * open;
							break;
						}
					}
				}
				const left = reach[j * N + i] - hidden / 16;
				reach[j * N + i] = left > 0 ? left : 0;
			}
		}
	}

	/**
	 * Takes back, from the cells' filling and weight, what the particles gave to cells on the other side of
	 * a thin paddle (see `narrowView`): a particle gives to the four cells whose centres surround it
	 * (`scatter`), and a cell whose centre lies across the paddle's sheet from the particle is not to count it.
	 */
	function forgetBehind(n) {
		const { x, y, density } = particles;
		const { dx, dy } = wheel;
		const cellFill = cells.fill, cellMass = cells.mass, share = 1 / PER_CELL;
		const cx = wheel.x, cy = wheel.y, R = wheel.radius, count = wheel.count, reach2 = (wheel.outer + 1.5 * H) ** 2;
		let taken = false;
		for (let p = 0; p < n; p += 1) {
			const rx = x[p] - cx, ry = y[p] - cy;
			if (rx * rx + ry * ry >= reach2) continue;
			let hide00 = false, hide10 = false, hide01 = false, hide11 = false, any = false;
			// The cells' centres as `scatter` has them.
			const hx = x[p] * PER_H - 0.5, hy = y[p] * PER_H - 0.5, hi = Math.floor(hx), hj = Math.floor(hy), tx = hx - hi, ty = hy - hj;
			const c0 = hi < 0 ? 0 : hi, c1 = hi + 1 > N - 1 ? N - 1 : hi + 1, r0 = hj < 0 ? 0 : hj, r1 = hj + 1 > N - 1 ? N - 1 : hj + 1;
			const px0 = (c0 + 0.5) * H - cx, px1 = (c1 + 0.5) * H - cx, py0 = (r0 + 0.5) * H - cy, py1 = (r1 + 0.5) * H - cy;
			for (let k = 0; k < count; k += 1) {
				const ex = dx[k], ey = dy[k], across = ex * ry - ey * rx, wide = H * ((ex < 0 ? -ex : ex) + (ey < 0 ? -ey : ey));
				if (across >= wide || across <= -wide) continue;
				const along = rx * ex + ry * ey;
				if (along <= -wide || along >= R + wide) continue;
				const side = across > 0;
				// Each centre in turn: across the sheet from the particle, with the sheet between the two?
				let other = ex * py0 - ey * px0;
				if (!hide00 && (other > 0) !== side) { const at = along + (across / (across - other)) * (px0 * ex + py0 * ey - along); if (at >= 0 && at <= R) { hide00 = true; any = true; } }
				other = ex * py0 - ey * px1;
				if (!hide10 && (other > 0) !== side) { const at = along + (across / (across - other)) * (px1 * ex + py0 * ey - along); if (at >= 0 && at <= R) { hide10 = true; any = true; } }
				other = ex * py1 - ey * px0;
				if (!hide01 && (other > 0) !== side) { const at = along + (across / (across - other)) * (px0 * ex + py1 * ey - along); if (at >= 0 && at <= R) { hide01 = true; any = true; } }
				other = ex * py1 - ey * px1;
				if (!hide11 && (other > 0) !== side) { const at = along + (across / (across - other)) * (px1 * ex + py1 * ey - along); if (at >= 0 && at <= R) { hide11 = true; any = true; } }
			}
			if (!any) continue;
			taken = true;
			const rho = density[p];
			if (hide00) { const w = (1 - tx) * (1 - ty) * share; cellFill[r0 * N + c0] -= w; cellMass[r0 * N + c0] -= w * rho; }
			if (hide10) { const w = tx * (1 - ty) * share; cellFill[r0 * N + c1] -= w; cellMass[r0 * N + c1] -= w * rho; }
			if (hide01) { const w = (1 - tx) * ty * share; cellFill[r1 * N + c0] -= w; cellMass[r1 * N + c0] -= w * rho; }
			if (hide11) { const w = tx * ty * share; cellFill[r1 * N + c1] -= w; cellMass[r1 * N + c1] -= w * rho; }
		}
		if (!taken) return;
		// Taking back what was added leaves crumbs of rounding where nothing is left: a filling of 1e-17 with a
		// weight of its own, whose quotient (the cell's density) is anything at all. An empty cell is empty.
		const a0 = wheel.i0 > 0 ? wheel.i0 - 1 : 0, a1 = wheel.i1 < N - 1 ? wheel.i1 + 1 : N - 1, b0 = wheel.j0 > 0 ? wheel.j0 - 1 : 0, b1 = wheel.j1 < N - 1 ? wheel.j1 + 1 : N - 1;
		for (let j = b0; j <= b1; j += 1) for (let i = a0; i <= a1; i += 1) { const c = j * N + i; if (cellFill[c] < 1e-9) { cellFill[c] = 0; cellMass[c] = 0; } }
	}

	/**
	 * Next to the wheel a cell's share of the liquid falls short, because part of what the cell looks at
	 * is wheel, and would read as a free surface. The outer walls mirror the liquid (see `mirrorFill`);
	 * here the share is taken of the part that is not wheel, which comes to the same.
	 *   A cell that sees little open space sees few particles, and its share of them alone is rough: with
	 * a third of its view open it came out under one half, which reads as air, once in sixty steps beside
	 * a turning wheel, and the liquid around it rushed into the hole at three times the wheel's speed. Such
	 * a cell pools what it and its four neighbours see. Cells that see almost nothing but wheel take the
	 * mean of their neighbours, so that the spreading of the particles (`settle`) finds no surface along a
	 * wheel that stands in liquid.
	 */
	function fillAtWheel() {
		const { reach, mark, fillNext, massNext } = wheel;
		const fill = cells.fill, mass = cells.mass;
		const a0 = wheel.i0 > 0 ? wheel.i0 - 1 : 0, a1 = wheel.i1 < N - 1 ? wheel.i1 + 1 : N - 1, b0 = wheel.j0 > 0 ? wheel.j0 - 1 : 0, b1 = wheel.j1 < N - 1 ? wheel.j1 + 1 : N - 1;
		// Across a thin paddle the neighbour is on the other side: a cell pools only with those it has an open face to.
		const thin = wheel.thin, uOpen = wall.uOpen, vOpen = wall.vOpen;
		let buried = 0;
		for (let j = b0; j <= b1; j += 1) {
			for (let i = a0; i <= a1; i += 1) {
				const c = j * N + i;
				if (reach[c] >= WHEEL_SEES) { mark[c] = 1; continue; }
				let open = reach[c], sum = fill[c], heavy = mass[c];
				if (i > 0 && (!thin || uOpen[j * (N + 1) + i] > 0)) { open += reach[c - 1]; sum += fill[c - 1]; heavy += mass[c - 1]; }
				if (i < N - 1 && (!thin || uOpen[j * (N + 1) + i + 1] > 0)) { open += reach[c + 1]; sum += fill[c + 1]; heavy += mass[c + 1]; }
				if (j > 0 && (!thin || vOpen[j * N + i] > 0)) { open += reach[c - N]; sum += fill[c - N]; heavy += mass[c - N]; }
				if (j < N - 1 && (!thin || vOpen[(j + 1) * N + i] > 0)) { open += reach[c + N]; sum += fill[c + N]; heavy += mass[c + N]; }
				if (open < WHEEL_POOL) { mark[c] = 0; buried += 1; }
				else { fillNext[c] = sum / open; massNext[c] = heavy / open; mark[c] = 2; }
			}
		}
		for (let j = b0; j <= b1; j += 1) {
			for (let i = a0; i <= a1; i += 1) {
				const c = j * N + i;
				if (mark[c] === 1 && reach[c] < 1) { const scale = 1 / reach[c]; fill[c] *= scale; mass[c] *= scale; }
			}
		}
		for (let j = b0; j <= b1; j += 1) for (let i = a0; i <= a1; i += 1) { const c = j * N + i; if (mark[c] === 2) { fill[c] = fillNext[c]; mass[c] = massNext[c]; mark[c] = 1; } }
		for (let sweep = 0; sweep < 2 && buried > 0; sweep += 1) {
			for (let j = b0; j <= b1; j += 1) {
				for (let i = a0; i <= a1; i += 1) {
					const c = j * N + i;
					if (mark[c] !== 0) continue;
					let sum = 0, heavy = 0, total = 0;
					if (i > 0 && mark[c - 1] === 1 && (!thin || uOpen[j * (N + 1) + i] > 0)) { sum += fill[c - 1]; heavy += mass[c - 1]; total += 1; }
					if (i < N - 1 && mark[c + 1] === 1 && (!thin || uOpen[j * (N + 1) + i + 1] > 0)) { sum += fill[c + 1]; heavy += mass[c + 1]; total += 1; }
					if (j > 0 && mark[c - N] === 1 && (!thin || vOpen[j * N + i] > 0)) { sum += fill[c - N]; heavy += mass[c - N]; total += 1; }
					if (j < N - 1 && mark[c + N] === 1 && (!thin || vOpen[(j + 1) * N + i] > 0)) { sum += fill[c + N]; heavy += mass[c + N]; total += 1; }
					if (total === 0) continue;
					fillNext[c] = sum / total; massNext[c] = heavy / total; mark[c] = 2;
				}
			}
			for (let j = b0; j <= b1; j += 1) for (let i = a0; i <= a1; i += 1) { const c = j * N + i; if (mark[c] === 2) { fill[c] = fillNext[c]; mass[c] = massNext[c]; mark[c] = 1; buried -= 1; } }
		}
	}

	/**
	 * The faces the wheel closes hold what the liquid next to them does (see `extend`), for the particles
	 * at the wheel to read. As at the round wall (`slideAlongWall`), what crosses the wheel's face is
	 * taken out of them, here measured against the wheel's own movement: the particles slide along a
	 * paddle and move with it.
	 */
	function slideAlongWheel() {
		const { uShut, uShutX, uShutY, uShutBy, vShut, vShutX, vShutY, vShutBy, uShutCount, vShutCount } = wheel;
		const u = U.value, v = V.value, cx = wheel.x, cy = wheel.y, speed = wheel.speed;
		for (let m = 0; m < uShutCount; m += 1) {
			const k = uShut[m], i = k % (N + 1), j = (k - i) / (N + 1), a = i > 0 ? i - 1 : 0, b = i < N ? i : N - 1;
			const rx = i * H - cx, ry = (j + 0.5) * H - cy;
			const into = (u[k] + speed * ry) * uShutX[m] + (0.25 * (v[j * N + a] + v[j * N + b] + v[(j + 1) * N + a] + v[(j + 1) * N + b]) - speed * rx) * uShutY[m];
			uShutBy[m] = into * uShutX[m];
		}
		for (let m = 0; m < vShutCount; m += 1) {
			const k = vShut[m], i = k % N, j = (k - i) / N, a = (j > 0 ? j - 1 : 0) * (N + 1) + i, b = (j < N ? j : N - 1) * (N + 1) + i;
			const rx = (i + 0.5) * H - cx, ry = j * H - cy;
			const into = (0.25 * (u[a] + u[a + 1] + u[b] + u[b + 1]) + speed * ry) * vShutX[m] + (v[k] - speed * rx) * vShutY[m];
			vShutBy[m] = into * vShutY[m];
		}
		for (let m = 0; m < uShutCount; m += 1) u[uShut[m]] -= uShutBy[m];
		for (let m = 0; m < vShutCount; m += 1) v[vShut[m]] -= vShutBy[m];
	}

	/**
	 * Turns the wheel by its speed times `dt`. The turn is the rational rotation with tangent of half
	 * the angle `speed dt / 2`: an exact rotation, short of the true angle by its cube over 12.
	 */
	function turnWheel(dt) {
		const t = 0.5 * wheel.speed * dt, scale = 1 / (1 + t * t);
		const cos = ((1 - t * t) * wheel.cos - 2 * t * wheel.sin) * scale, sin = (2 * t * wheel.cos + (1 - t * t) * wheel.sin) * scale;
		const length = Math.sqrt(cos * cos + sin * sin);
		wheel.cos = cos / length; wheel.sin = sin / length;
		wheel.turned += wheel.speed * dt;
	}

	/**
	 * Keeps the particles out of the wheel. A particle found inside it is put back on the wheel's
	 * nearest face and loses what speed it had into that face, measured against the wheel's movement.
	 *   After a step (`mode` 0): `cos0`, `sin0` is how the wheel stood before the step, and `wheel.wasX`,
	 * `wasY` where the particles were. A particle that has crossed the middle of a paddle within the step
	 * (a drop falling at a metre a second moves as far in a step as a paddle is thick) is put back on the
	 * side it came from. What the particles lose, the wheel gains: one after the other they push a free
	 * wheel, each by what a collision of the two would give.
	 *   (Until record 26 the place before the step was reckoned back from the particle's velocity. But a
	 * particle moves with what the grid holds half a step ahead of it, not with its own velocity, and the
	 * two differ most right at a wall: a particle could go 3 mm into a paddle while its velocity said 1 mm.
	 * In a paddle 8 mm thick the nearest face was still the one it came by; through one of 3 mm, a dozen
	 * particles in six seconds of hard shaking came out on the other side.)
	 *   A drop that lies on a face (closer than particles settle, in a cell the pressure does not hold) loses
	 * its speed into the face as well, though it is not in the wheel. Nothing else takes it: such a drop is
	 * moved by what the grid holds half a step ahead of it, which is the wheel's face and stands still, while
	 * its own velocity took gravity's pull at every step and handed it to the faces above it. Left alone,
	 * a drop on a level paddle of a wheel that did not turn stood where it was at ever greater speed, the
	 * steps shrank with it, and after five seconds the update gave up (record 26). Such a drop also gives up
	 * the velocity field it carried from the grid (its gradients): two drops side by side on a paddle
	 * otherwise kept a field that ran against itself between them, each at 1 to 2 m/s towards the other and
	 * neither moving, because the grid half a step ahead of each was where that field is zero.
	 *   After the particles were spread (`mode` 1): one closer to the wheel than half the rest distance is
	 * also pushed off it, as its own image in a wall pushes a particle off the wall (`settle`). One that the
	 * spreading pushed across the middle of a paddle goes back to its side, as after a step.
	 *   When the wheel is set (`mode` 2): out of it, and no more.
	 */
	function keepOut(dt, cos0, sin0, mode) {
		const { x, y, vx, vy, cux, cuy, cvx, cvy, density } = particles;
		const { wasX, wasY } = wheel;
		const n = particles.n, cx = wheel.x, cy = wheel.y, R = wheel.radius, w = wheel.half, count = wheel.count, ex = wheel.ex, ey = wheel.ey;
		const cos1 = wheel.cos, sin1 = wheel.sin, free = wheel.free && mode === 0, inertia = wheel.inertia;
		const rest = options.separation * SPACING, soft = mode === 1 ? 0.5 * rest : 0, strength = options.separationStrength;
		// (The corners of a paddle's tip lie a little further from the axle than `radius`: `outer`.)
		const skin = mode === 0 ? Math.max(0.5 * rest, 0.25 * SPACING) : 0, fluid = cells.fluid;
		const outer2 = (wheel.outer + (soft > skin ? soft : skin)) ** 2, reach = wheel.outer + (mode === 0 ? 2 * H : SPACING), reach2 = reach * reach, far2 = w * w;
		const edge = 1e-6, top = SIZE - edge, rim = RADIUS - edge, rim2 = rim * rim, round = wall.round;
		let speed = wheel.speed, struck = 0;
		for (let p = 0; p < n; p += 1) {
			const rx = x[p] - cx, ry = y[p] - cy;
			if (rx * rx + ry * ry >= reach2) continue;
			let lx = rx * cos1 + ry * sin1, ly = ry * cos1 - rx * sin1, nx = 0, ny = 0, hit = false, moved = false, lying = false;
			if (mode !== 2) {
				// Where the particle was before it moved, in the frame the wheel had then: in that frame the wheel stands still.
				const bx = wasX[p] - cx, by = wasY[p] - cy, ox = bx * cos0 + by * sin0, oy = by * cos0 - bx * sin0;
				const mx = lx - ox, my = ly - oy;
				if (mx * mx + my * my >= far2) {
					for (let k = 0; k < count; k += 1) {
						const before = ex[k] * oy - ey[k] * ox, after = ex[k] * ly - ey[k] * lx;
						if ((before > 0) === (after > 0)) continue;
						const alongBefore = ox * ex[k] + oy * ey[k], alongAfter = lx * ex[k] + ly * ey[k];
						const at = alongBefore + (before / (before - after)) * (alongAfter - alongBefore);
						if (at <= 0 || at >= R) continue;
						const side = before > 0 ? 1 : -1, along = alongAfter > 0 && alongAfter < R ? alongAfter : at;
						nx = -side * ey[k]; ny = side * ex[k];
						lx = along * ex[k] + w * nx; ly = along * ey[k] + w * ny;
						hit = true; moved = true;
						break;
					}
				}
			}
			// Out of a paddle may still be in the hub or in the next paddle: twice.
			if (!moved && rx * rx + ry * ry >= outer2) continue;
			for (let pass = 0; pass < 2; pass += 1) {
				nearestFace(lx, ly);
				const d = facing.d;
				if (d >= 0) {
					if (pass === 0 && d < soft) { const out = strength * (0.5 * rest - d); lx += out * facing.x; ly += out * facing.y; moved = true; }
					else if (pass === 0 && d < skin && !hit) {
						const i = Math.floor(x[p] * PER_H), j = Math.floor(y[p] * PER_H);
						if (!fluid[(j > N - 1 ? N - 1 : j) * N + (i > N - 1 ? N - 1 : i)]) { nx = facing.x; ny = facing.y; hit = true; lying = true; }
					}
					break;
				}
				lx -= d * facing.x; ly -= d * facing.y; nx = facing.x; ny = facing.y; hit = true; moved = true;
			}
			if (!moved && !lying) continue;
			let wx = lx * cos1 - ly * sin1, wy = lx * sin1 + ly * cos1;
			let px = cx + wx, py = cy + wy;
			if (moved) {
				if (round) { const ox = px - CENTRE, oy = py - CENTRE, o2 = ox * ox + oy * oy; if (o2 > rim2) { const back = rim / Math.sqrt(o2); px = CENTRE + ox * back; py = CENTRE + oy * back; } }
				else { px = px < edge ? edge : px > top ? top : px; py = py < edge ? edge : py > top ? top : py; }
				if (mode === 1) {
					// As in `shift`: the particle stays on its own velocity field.
					const ax = px - x[p], ay = py - y[p];
					vx[p] += cux[p] * ax + cuy[p] * ay; vy[p] += cvx[p] * ax + cvy[p] * ay;
				}
				x[p] = px; y[p] = py;
			} else { px = x[p]; py = y[p]; cux[p] = 0; cuy[p] = 0; cvx[p] = 0; cvy[p] = 0; }
			if (!hit) continue;
			wx = px - cx; wy = py - cy;
			const gx = nx * cos1 - ny * sin1, gy = nx * sin1 + ny * cos1;
			const into = (vx[p] + speed * wy) * gx + (vy[p] - speed * wx) * gy;
			if (into >= 0) continue;
			// The push that stops the particle against the face, shared with a free wheel by their inertias.
			const mass = density[p] * AREA, arm = wx * gy - wy * gx;
			const push = free ? (-mass * into) / (1 + (mass * arm * arm) / inertia) : -mass * into;
			vx[p] += (push / mass) * gx; vy[p] += (push / mass) * gy;
			if (free) speed -= (push * arm) / inertia;
			struck -= push * arm;
		}
		if (mode === 0) { if (wheel.free) wheel.speed = speed; wheel.struck = dt > 0 ? struck / dt : 0; }
	}

	/** Whether a particle put at a place in the box would lie in the wheel or closer to it than particles settle. */
	function atWheel(px, py) {
		const rx = px - wheel.x, ry = py - wheel.y;
		if (rx * rx + ry * ry >= (wheel.outer + SPACING) ** 2) return false;
		nearestFace(rx * wheel.cos + ry * wheel.sin, ry * wheel.cos - rx * wheel.sin);
		return facing.d < 0.4 * SPACING;
	}

	/** No wheel, and nothing of one left on the grids: for a box that starts over (`shapeWall` has made the wall anew). */
	function clearWheel() {
		wheel.on = false; wheel.laid = false; wheel.free = true; wheel.thin = false;
		wheel.cos = 1; wheel.sin = 0; wheel.speed = 0; wheel.held = 0; wheel.turned = 0; wheel.torque = 0; wheel.struck = 0; wheel.ahead = 0; wheel.pull = 0; wheel.lift = 0;
		wheel.uSweep.fill(0); wheel.vSweep.fill(0); wheel.s.fill(0); wheel.covered.fill(0); wheel.reach.fill(1); wheel.mark.fill(1);
		wheel.uShutCount = 0; wheel.vShutCount = 0; wheel.uShutMark.fill(0); wheel.vShutMark.fill(0);
	}

	/** Takes the wheel from what `wheel.set` was given (see the handle). A wheel that was there keeps how it stands and turns. */
	function setWheel(spec) {
		if (spec === null || spec === undefined || spec === false) {
			liftWheel();
			wheel.on = false; wheel.speed = 0; wheel.torque = 0; wheel.struck = 0; wheel.pull = 0; wheel.lift = 0;
			return;
		}
		if (bag.on) throw new Error('a wheel and a bag do not go together yet');
		const number = (value, otherwise) => (value === undefined || value === null ? otherwise : Number(value));
		const count = Math.round(number(spec.paddles, 6)), turn = PADDLE_TURN[count];
		if (!turn) throw new Error('a wheel has 2, 3, 4, 5, 6, 8, 10 or 12 paddles');
		const drive = spec.drive ?? 'free';
		if (drive !== 'free' && drive !== 'motor') throw new Error(`unknown drive "${drive}" (free or motor)`);
		const radius = Math.min(12 * H, Math.max(3 * H, number(spec.radius, 0.035)));
		// A paddle is as thick as a particle's spacing at the least: thinner, particles on its two sides would
		// push one another apart through it (`settle`). Thinner than a cell and a half it is laid as a thin one.
		const thickness = Math.min(4 * H, Math.max(SPACING, number(spec.thickness, 0.008)));
		// The hub covers the middle, where the paddles run into one another, out to where the gap between two
		// neighbours is as wide as a particle's spacing (the sine of half the angle between them is
		// sqrt((1 - cos) / 2)). Outside the hub no point then lies in two paddles, and a particle put out of one
		// is not left in the next: `nearestFace` may take them one at a time. (Eight paddles with the gap left
		// to close at the hub kept a few particles a tenth of a millimetre inside, pushed from one to the other.)
		// Between thin paddles the gap at the hub is a cell wide: the cells there would otherwise see next to
		// nothing of their own side, and read their filling from one particle or none.
		const meet = (0.5 * thickness + 0.5 * (thickness < 1.5 * H ? H : SPACING)) / Math.sqrt(0.5 * (1 - turn[0]));
		const hub = Math.min(radius - H, Math.max(meet, number(spec.hub, 0)));
		// The axle stays where the whole wheel is clear of the outer wall by a particle's spacing.
		const outer = Math.sqrt(radius * radius + 0.25 * thickness * thickness), clear = outer + SPACING;
		let px = number(spec.x, CENTRE), py = number(spec.y, CENTRE);
		if (!Number.isFinite(px + py + radius + thickness + hub)) throw new Error('a wheel needs x, y, radius, hub and thickness in metres');
		if (wall.round) {
			const ox = px - CENTRE, oy = py - CENTRE, away = Math.sqrt(ox * ox + oy * oy), most = Math.max(0, RADIUS - clear);
			if (away > most) { px = CENTRE + (ox * most) / away; py = CENTRE + (oy * most) / away; }
		} else { px = Math.min(SIZE - clear, Math.max(clear, px)); py = Math.min(SIZE - clear, Math.max(clear, py)); }
		const was = wheel.on;
		wheel.on = true; wheel.x = px; wheel.y = py; wheel.radius = radius; wheel.hub = hub; wheel.half = 0.5 * thickness; wheel.outer = outer; wheel.count = count; wheel.thin = thickness < 1.5 * H;
		wheel.ex[0] = 1; wheel.ey[0] = 0;
		for (let k = 1; k < count; k += 1) { wheel.ex[k] = wheel.ex[k - 1] * turn[0] - wheel.ey[k - 1] * turn[1]; wheel.ey[k] = wheel.ex[k - 1] * turn[1] + wheel.ey[k - 1] * turn[0]; }
		// The moment of inertia of the hub's disc and of the paddles from the hub outward, per metre of depth.
		wheel.density = Math.max(50, number(spec.density, 600));
		const reachOut = radius - hub;
		wheel.inertia = wheel.density * (0.5 * Math.PI * hub ** 4 + count * ((thickness * (radius ** 3 - hub ** 3)) / 3 + (reachOut * thickness ** 3) / 12));
		if (spec.inertia !== undefined && spec.inertia !== null && Number(spec.inertia) > 0) wheel.inertia = Number(spec.inertia);
		// The bearing brakes in proportion to the speed. `friction` gives it as the rate at which the wheel slows
		// down in the air, which says how the wheel coasts but not how hard it is to turn: a wheel of thin paddles
		// has a third of the inertia, and the same rate held it back by a third of the torque (the page's three
		// loads then looked alike, record 27). `load` gives the braking torque itself, per unit of speed and
		// metre of depth, and counts the same for a light wheel and a heavy one.
		wheel.load = Math.max(0, number(spec.load, 0));
		wheel.friction = Math.max(0, number(spec.friction, 0.5)) + wheel.load / wheel.inertia;
		wheel.free = drive === 'free';
		wheel.held = Number(spec.speed) || 0;
		if (!was) { wheel.cos = 1; wheel.sin = 0; wheel.speed = 0; wheel.turned = 0; wheel.torque = 0; wheel.struck = 0; }
		if (Array.isArray(spec.direction)) {
			const length = Math.sqrt(Number(spec.direction[0]) ** 2 + Number(spec.direction[1]) ** 2);
			if (!(length > 0)) throw new Error('a wheel\'s direction is a vector [x, y] that is not zero');
			wheel.cos = Number(spec.direction[0]) / length; wheel.sin = Number(spec.direction[1]) / length;
		}
		if (!wheel.free) wheel.speed = wheel.held;
		else if (spec.spin !== undefined && spec.spin !== null) wheel.speed = Number(spec.spin) || 0;
		// The particles that the wheel now lies on make way at once.
		keepOut(0, wheel.cos, wheel.sin, 2);
	}

	/**
	 * A rubber bag (`bag.set` on the handle; ledger record 28). Stage 1: one closed bag in the air, in the
	 * box, that holds all the liquid there is.
	 *   The membrane is a closed chain of nodes, counter-clockwise, joined by straight segments. A segment
	 * pulls when it is longer than its rest length and does nothing when it is shorter (it goes slack); it
	 * has mass and does not resist bending.
	 *   On the grid the membrane cuts the cells as the round wall does: a face is open by the share of it
	 * that lies within the membrane (`wall.uOpen`, `vOpen`), a cell with an open face is one of the bag's,
	 * and what lies outside the membrane is closed off. The bag's cells are liquid whatever the particles
	 * say, and the liquid in them may pull: a closed bag without air has no surface inside, and nothing in
	 * it is let go.
	 *   The membrane moves with the liquid, and the two have to agree within the step, as a free wheel and
	 * the liquid do (record 25): the nodes' velocities are unknowns of the pressure equation. What the
	 * membrane sweeps out of the liquid is counted piece by piece. A segment is cut where it crosses the
	 * grid's lines, and the flow of each piece (its length times the membrane's speed along its normal
	 * there) is taken from the cell the piece lies in. The open parts of a cell's faces and the pieces of
	 * membrane in it close a loop around the liquid in the cell: a bag that moves as a whole, with its
	 * liquid, then asks nothing of the pressure, at whatever speed. The pieces' flows add up to the rate
	 * at which the area within the membrane grows, so the liquid, which keeps its area, holds the bag's.
	 * The same numbers turned round are the pressure's push on the nodes. Call them `D`, the nodes' mass
	 * `M` and the membrane's stiffness as it lies now `K` (the stretch along the segments and the tension's
	 * pull across them, which is what makes a curved membrane press on the liquid). A step then solves
	 *     (A + dt h^2 D W D^T) p = b - D w*,   W = (M + dt^2 K)^-1,   w = w* + dt h^2 W D^T p
	 * where `A p = b` is the pressure equation without a bag and `w*` the velocities the membrane would
	 * take on its own. Stiff rubber then asks for no smaller steps: its stiffness is inside `W`. `W` is
	 * applied by a banded factorisation: with the nodes taken in turn from the two ends of the chain
	 * (0, n-1, 1, n-2, ...), neighbours on the ring lie at most two places apart.
	 *   Particles stay inside: one that comes closer to the membrane than particles settle, or through it,
	 * is put back (`keepIn`).
	 *   A node that comes to the outer wall stays on it while the bag presses it there: within the solve its
	 * velocity into the wall is held at zero (the node is made very heavy that way), and it is let go when
	 * the solve would have it pull away.
	 *   (Tried first and given up, record 28: laying the bag as the thin paddles are laid, with a cell the
	 * bag's when the membrane encloses its centre and the faces to the cells outside closed whole. Each
	 * piece's flow then went to the nearest such cell. The flows still added up to the area's rate, but
	 * cell by cell the loop above did not close, and a bag that merely moved was pushed about by pressures
	 * that grew with its speed: in free fall the membrane came 4% behind after 8 updates, shaken at half of
	 * gravity the liquid got 5 mm ahead of the membrane, and the particles gathered at one side and left a
	 * third of the bag empty. A tenth of the liquid also lay between the membrane and the closed faces,
	 * in no cell that held it.)
	 */
	const MOST_NODES = 256, MOST_PIECES = 6 * MOST_NODES, BAND = 6, MOST_CROSSINGS = 16;
	/** How close the membrane's middle comes to the outer wall, and how many times heavier a node held on the wall is made. */
	const BAG_SKIN = 0.0005, BAG_HELD = 1e9;
	/** A face of which less than this share lies within the membrane is closed. */
	const BAG_SLIVER = 0.02;
	/** A cell of the bag that sees less of its view within the membrane than this takes its filling for 1 unless it is off by more than BAG_BAND, and then counts only what is beyond that (see `fillInBag`). */
	const BAG_SEES = 0.999, BAG_BAND = 0.15;
	/** A cell of the liquid around the bag in which the membrane leaves less room than this share holds no particle of its own: it is liquid where a cell next to it is (`floodAround`). */
	const BAG_FILM = 0.35;
	/** The rubber's own density (kg/m^3): a membrane of so many kg/m^2 has the thickness that goes with it, and the liquid around buoys it up accordingly. */
	const BAG_RUBBER = 1100;
	/** The liquid around the bag is kept this far outside the membrane, m (`keepAround`): a tenth of a millimetre, as near as makes no difference. */
	const BAG_CLEAR = 0.0001;
	/**
	 * What bounds the liquid a pipe moves into the bag or out of it (record 30).
	 *   Nothing is drawn out once the bag's liquid is down to BAG_LEAST times the area its membrane would
	 * enclose as a circle at its rest length (a membrane stretched by 1% all round), and the flow thins out
	 * over the last BAG_THINS of that area. A bag with less liquid has more membrane than it needs: this
	 * membrane resists neither folding nor being pushed together, so it is not held in shape by anything,
	 * and of stiff rubber it is a sack that the liquid jerks taut. (Tried first: stopping at a mean pull
	 * of 2 N/m. Bags of soft rubber went down to a quarter of their liquid that way and bags of stiff rubber
	 * to a half, and lay still; but shaken at half of gravity the emptied stiff ones were off their
	 * liquid's area by up to 12% for an update at a time (16% at twice gravity), single segments pulling
	 * at 3,600 N/m and nodes moving at 15 m/s. Tried next: stopping at the circle's area itself. The smallest bag of stiff
	 * rubber, emptied to it and shaken at twice gravity, was still off by 8% at times, against 2% for the
	 * same bag as it is laid, which is 2% above the circle's area.)
	 *   The pull still counts: nothing is drawn out either once the mean pull is down to BAG_SLACK (N/m),
	 * or while the share BAG_LOOSE of the segments pull less than that. (The mean alone did not tell: a
	 * small bag of stiff rubber emptied within a third of a second crumpled, most of its segments slack
	 * and a few pulling at 1,600 N/m, and with a mean of 26 to 108 N/m it was emptied to the last particle.)
	 *   Nothing is let in once the segments are BAG_LONGEST long on average (the nodes are as many as the
	 * bag was laid with, and the grid has to see the membrane between them), or the bag takes BAG_MOST of the box.
	 */
	const BAG_SLACK = 2, BAG_LOOSE = 0.1, BAG_LEAST = 1.02, BAG_THINS = 0.05, BAG_LONGEST = 1.75 * H, BAG_MOST = 0.8 * SIZE * SIZE;
	/** With liquid around the bag (record 33), the two liquids together take this much of the box at the most: a tank fills the bag no further. */
	const BOX_MOST = 0.9 * SIZE * SIZE;
	/**
	 * A node that the wall holds and that slides along it slower than this (m/s) is rubbed as if it slid
	 * this fast (record 31): the wall's hold on a node that does not slide is whatever keeps it there, up to
	 * the friction's most, and a drag that grows without bound as the sliding stops stands in for that.
	 */
	const BAG_CREEP = 0.0005;
	/**
	 * The drag that stands for the friction is reckoned with how fast a node slid before. Where a node then
	 * slides more than this many times faster, the friction came out that many times stronger than its most:
	 * the step is solved over with the drag reckoned anew (`bagSlips`).
	 */
	const BAG_SLIPS = 2;
	const perNode = () => new Float64Array(MOST_NODES);
	const bag = {
		on: false, n: 0,
		/** The nodes: where they are and how they move. */
		x: perNode(), y: perNode(), wx: perNode(), wy: perNode(),
		/** One segment's rest length (m), the pull per unit of stretch (N/m), the membrane's mass per area (kg/m^2) and one node's mass per metre of depth (kg/m). */
		rest: 0, stiffness: 0, sigma: 0, mass: 0,
		/** Segment k runs from node k to the next: its direction, length and pull as it lies now. Its outward normal is (dy, -dx). */
		dx: perNode(), dy: perNode(), length: perNode(), tension: perNode(),
		/** Whether a node is held on the outer wall (1 on a wall to the left or right, 2 on the floor or the ceiling) or reaches it within the step in hand (4, 8), and the velocity that takes it there. */
		stuck: new Uint8Array(MOST_NODES), goX: perNode(), goY: perNode(),
		/** The nodes' velocities as the step in hand began (the solve of a step may be done over: see `bagArrivals`). */
		fromX: perNode(), fromY: perNode(),
		/**
		 * How hard the wall pushed each node it held in the last step (N per metre of depth): a wall to the left
		 * or right along x, the floor or the ceiling along y. And the friction's coefficient: such a node is
		 * held back along the wall by up to that times the push (record 31). `slid` is the speed of sliding
		 * that each node's friction was reckoned with in the last solve (none where it had no friction).
		 */
		pressX: perNode(), pressY: perNode(), friction: 0, slid: perNode(),
		/** Where node k's x stands in the order the factorisation takes them (its y follows), M + dt^2 K as a band and then its factor, and w* in that order. */
		at: new Int32Array(MOST_NODES), band: new Float64Array(2 * MOST_NODES * BAND), ahead: new Float64Array(2 * MOST_NODES), work: new Float64Array(2 * MOST_NODES),
		/** dt h^2 of the step in hand. */
		scale: 0,
		/** The bag's cells (those with a face that is open within the membrane), and the share of what each looks at for its filling that lies within the membrane. */
		type: new Uint8Array(N * N), reach: new Float64Array(N * N), mark: new Uint8Array(N * N), fillNext: new Float64Array(N * N), massNext: new Float64Array(N * N),
		/** How much of each quarter-cell sample lies within the membrane. */
		covered: new Float64Array(FINER * FINER), sums: new Float64Array(FINER * (FINER + 2)),
		i0: 0, i1: -1, j0: 0, j1: -1,
		/** Where the membrane crosses each line of the grid: the lines across x (heights, in order) and those across y. */
		uCross: new Float64Array((N + 1) * MOST_CROSSINGS), vCross: new Float64Array((N + 1) * MOST_CROSSINGS), uCount: new Int32Array(N + 1), vCount: new Int32Array(N + 1),
		cuts: new Float64Array(2 * N + 4),
		/** The pieces of the segments, one per cell a segment passes: the cell it counts for, its segment, and its length over h^2 shared between the segment's two nodes. */
		pieces: 0, pieceCell: new Int32Array(MOST_PIECES), pieceNode: new Int32Array(MOST_PIECES), pieceA: new Float64Array(MOST_PIECES), pieceB: new Float64Array(MOST_PIECES), pieceSlot: new Int32Array(MOST_PIECES),
		/**
		 * With liquid around the bag (record 32, `immersed`): the cell each piece lies in, the cell of the liquid
		 * around that it pushes (-1: none) and that cell's place in the solver's list; how much of each cell's
		 * view lies within the membrane (for the filling of the liquid around); and counters for checks:
		 * particles of the liquid around that were found within the membrane (so far), how many the last call
		 * put back outside, and how many cells without a particle were taken for liquid in the last step.
		 */
		immersed: false, pieceOwn: new Int32Array(MOST_PIECES), pieceOut: new Int32Array(MOST_PIECES), pieceOutSlot: new Int32Array(MOST_PIECES), seen: new Float64Array(N * N), entered: 0, pushed: 0, swept: 0, flooded: 0,
		/** How heavy the liquid around is at each node (kg/m^3; nothing in the air), for the membrane's own buoyancy (`wetNodes`). */
		wet: perNode(), wetBy: perNode(),
		/** The segments that pass each cell, for the particles to find the membrane near them. */
		passes: 0, passCell: new Int32Array(MOST_PIECES), passNode: new Int32Array(MOST_PIECES), bucketStart: new Int32Array(N * N + 1), bucketCursor: new Int32Array(N * N), bucketNode: new Int32Array(MOST_PIECES),
		/** The closed faces near the membrane that particles still read, with the membrane's outward normal and velocity where it is nearest, and what `slideAlongBag` is about to take out of each. */
		uShut: new Int32Array(uFaces), uShutX: new Float64Array(uFaces), uShutY: new Float64Array(uFaces), uShutWX: new Float64Array(uFaces), uShutWY: new Float64Array(uFaces), uShutBy: new Float64Array(uFaces), uShutCount: 0,
		vShut: new Int32Array(vFaces), vShutX: new Float64Array(vFaces), vShutY: new Float64Array(vFaces), vShutWX: new Float64Array(vFaces), vShutWY: new Float64Array(vFaces), vShutBy: new Float64Array(vFaces), vShutCount: 0,
		/** Counters for checks: pieces that found no cell of the bag (last step), particles put back (last call), particles found outside the membrane (so far) and how far the deepest was, and how many cells are the bag's. */
		lost: 0, put: 0, escaped: 0, deepest: 0, cells: 0,
		/**
		 * For the pipes that end in the bag (see `ports`): the middle of the membrane, where such a port sits;
		 * the area per second the ports asked for in the step in hand (into the bag positive); how freely
		 * liquid may be let in and drawn out (1 freely, 0 not at all: see BAG_SLACK); and the pressure the
		 * membrane's pull puts on the liquid as a round bag of its length would (2 pi times the mean pull over the length, Pa).
		 */
		middleX: 0, middleY: 0, flow: 0, up: 1, down: 1, laplace: 0,
		/** How freely the membrane itself lets liquid in, whatever room the box has (`up` is no more than this): record 34. */
		full: 1
	};

	/** The membrane's segments as they lie now: direction, length and pull. */
	function stretchBag() {
		const { n, x, y, dx, dy, length, tension } = bag;
		const rest = bag.rest, stiffness = bag.stiffness;
		for (let k = 0; k < n; k += 1) {
			const next = k + 1 < n ? k + 1 : 0, ex = x[next] - x[k], ey = y[next] - y[k], l = Math.sqrt(ex * ex + ey * ey);
			length[k] = l;
			if (l > 0) { dx[k] = ex / l; dy[k] = ey / l; }
			tension[k] = l > rest ? stiffness * (l / rest - 1) : 0;
		}
	}

	/**
	 * For the pipes that end in the bag, once the bag is laid over the grids in a step: where their ports sit
	 * and how freely liquid may pass them (see `bag.middleX` and BAG_SLACK).
	 *   A port sits at the middle of the area the membrane encloses. A bag bent round a corner has its middle
	 * outside itself; the port then sits at the centre of the nearest cell that lies wholly within the membrane
	 * (or mostly, in a bag too thin to have one).
	 */
	function portsInBag() {
		const { n, x, y, length, tension, type } = bag;
		const ox = x[0], oy = y[0];
		let twice = 0, sx = 0, sy = 0, around = 0, pull = 0, loose = 0;
		for (let k = 0; k < n; k += 1) {
			const next = k + 1 < n ? k + 1 : 0, ax = x[k] - ox, ay = y[k] - oy, bx = x[next] - ox, by = y[next] - oy, cross = ax * by - bx * ay;
			twice += cross; sx += (ax + bx) * cross; sy += (ay + by) * cross;
			around += length[k]; pull += tension[k];
			if (tension[k] < BAG_SLACK) loose += 1;
		}
		let mx = twice > 0 ? ox + sx / (3 * twice) : ox, my = twice > 0 ? oy + sy / (3 * twice) : oy;
		const i = Math.min(N - 1, Math.max(0, Math.floor(mx * PER_H))), j = Math.min(N - 1, Math.max(0, Math.floor(my * PER_H)));
		if (!(type[j * N + i] && wall.room[j * N + i] > 0.999)) {
			let best = Infinity, found = -1, most = 0;
			for (let pass = 0; pass < 2 && found < 0; pass += 1) {
				// First a cell wholly within the membrane; failing that, the fullest ones.
				const least = pass === 0 ? 0.999 : 0.5 * most;
				for (let cj = bag.j0; cj <= bag.j1; cj += 1) {
					for (let ci = bag.i0; ci <= bag.i1; ci += 1) {
						const c = cj * N + ci;
						if (!type[c]) continue;
						if (wall.room[c] > most) most = wall.room[c];
						if (wall.room[c] < least) continue;
						const dx = (ci + 0.5) * H - mx, dy = (cj + 0.5) * H - my, d2 = dx * dx + dy * dy;
						if (d2 < best) { best = d2; found = c; }
					}
				}
			}
			if (found >= 0) { mx = ((found % N) + 0.5) * H; my = (Math.floor(found / N) + 0.5) * H; }
		}
		bag.middleX = mx; bag.middleY = my;
		const mean = pull / n, room = Math.min(1, Math.max(0, (BAG_LONGEST - around / n) / (0.1 * BAG_LONGEST))), free = Math.min(1, Math.max(0, (BAG_MOST - 0.5 * twice) / (0.05 * BAG_MOST)));
		bag.laplace = around > 0 ? (2 * Math.PI * mean) / around : 0;
		const least = (BAG_LEAST * (n * bag.rest) ** 2) / (4 * Math.PI);
		// (By the liquid in the bag, not by the area within the membrane as it lies: shaken, that is off by a few per cent at times.)
		bag.down = Math.max(0, Math.min(1, (mean - BAG_SLACK) / BAG_SLACK, 1 - loose / (BAG_LOOSE * n), (particles.n * AREA - least) / (BAG_THINS * least)));
		// (The liquid around the bag has to have somewhere to go: record 33.)
		bag.spare = bag.immersed ? Math.min(1, Math.max(0, (BOX_MOST - 0.5 * twice - outer.particles.n * AREA) / (0.05 * BOX_MOST))) : 1;
		// (What the membrane allows by itself, and with it what the box has room for.)
		bag.full = Math.min(room, free);
		bag.up = Math.min(bag.full, bag.spare);
		let moved = false;
		for (let m = 0; m < ports.count; m += 1) if (ports.bag[m]) { ports.x[m] = mx; ports.y[m] = my; moved = true; }
		// (With liquid around the bag, `stepBoth` lays the ports once that liquid has its shape for the step.)
		if (moved && !bag.immersed) layPorts();
	}

	/**
	 * How far inside the membrane a place is (m; negative outside), as far as the membrane's segments in the
	 * cells around tell: a place with none of them near counts as deep inside if its cell is the bag's and as
	 * outside otherwise. For the particles a port lets out into the bag (see `letOut`).
	 */
	function depthInBag(px, py) {
		const { type, bucketStart, bucketNode, dx, dy, length } = bag, bx = bag.x, by = bag.y, n = bag.n;
		let i = Math.floor(px * PER_H), j = Math.floor(py * PER_H);
		if (i < 0 || j < 0 || i > N - 1 || j > N - 1) return -1;
		let best = Infinity, which = -1, along = 0;
		for (let oj = j > 0 ? j - 1 : 0; oj <= j + 1 && oj < N; oj += 1) {
			for (let oi = i > 0 ? i - 1 : 0; oi <= i + 1 && oi < N; oi += 1) {
				for (let e = bucketStart[oj * N + oi], end = bucketStart[oj * N + oi + 1]; e < end; e += 1) {
					const k = bucketNode[e], rx = px - bx[k], ry = py - by[k];
					let t = rx * dx[k] + ry * dy[k];
					if (t < 0) t = 0; else if (t > length[k]) t = length[k];
					const qx = rx - t * dx[k], qy = ry - t * dy[k], d2 = qx * qx + qy * qy;
					if (d2 < best) { best = d2; which = k; along = t; }
				}
			}
		}
		if (which < 0) return type[j * N + i] ? H : -1;
		const k = which;
		if (along > 0 && along < length[k]) return (px - bx[k]) * -dy[k] + (py - by[k]) * dx[k];
		// Nearest a node, where two segments meet: inward is between their two normals.
		const v = along > 0 ? (k + 1 < n ? k + 1 : 0) : k, before = v > 0 ? v - 1 : n - 1;
		const inX = -(dy[before] + dy[v]), inY = dx[before] + dx[v], away = Math.sqrt(best);
		return (px - bx[v]) * inX + (py - by[v]) * inY >= 0 ? away : -away;
	}

	/**
	 * Lays the bag, as it lies now, over the grids: the share of every face that lies within the membrane
	 * (what lies outside is closed: in stage 1 there is no liquid outside the bag), the cells that are the
	 * bag's and how much of each lies within the membrane, the share of each cell's view that does, and the
	 * pieces of the segments (see `bag`).
	 */
	function shapeBag() {
		const n = bag.n, bx = bag.x, by = bag.y;
		const { uOpen, vOpen, uPerOpen, vPerOpen, inside, room } = wall;
		const { type, reach, covered, sums, cuts, dx, dy, length } = bag;
		const port = cells.port, quarter = 0.25 * H, perQuarter = 4 * PER_H;
		for (let b = 4 * bag.j0; b < 4 * bag.j1 + 4; b += 1) covered.fill(0, b * FINER + 4 * bag.i0, b * FINER + 4 * bag.i1 + 4);
		let left = Infinity, right = -Infinity, low = Infinity, high = -Infinity;
		for (let k = 0; k < n; k += 1) { if (bx[k] < left) left = bx[k]; if (bx[k] > right) right = bx[k]; if (by[k] < low) low = by[k]; if (by[k] > high) high = by[k]; }
		const i0 = Math.max(0, Math.floor(left * PER_H)), i1 = Math.min(N - 1, Math.floor(right * PER_H)), j0 = Math.max(0, Math.floor(low * PER_H)), j1 = Math.min(N - 1, Math.floor(high * PER_H));
		bag.i0 = i0; bag.i1 = i1; bag.j0 = j0; bag.j1 = j1;
		// The share of every face that lies within the membrane: along each line of the grid, between the
		// membrane's crossings of that line taken in pairs.
		const { uCross, vCross, uCount, vCount } = bag;
		uCount.fill(0); vCount.fill(0);
		for (let k = 0; k < n; k += 1) {
			const next = k + 1 < n ? k + 1 : 0, ax = bx[k], ay = by[k], ex = bx[next] - ax, ey = by[next] - ay;
			const ia = Math.floor(ax * PER_H), ib = Math.floor(bx[next] * PER_H), ja = Math.floor(ay * PER_H), jb = Math.floor(by[next] * PER_H);
			for (let i = (ia < ib ? ia : ib) + 1, end = ia < ib ? ib : ia; i <= end; i += 1) {
				if (uCount[i] === MOST_CROSSINGS) continue;
				const at = ay + ((i * H - ax) / ex) * ey;
				let place = uCount[i];
				while (place > 0 && uCross[i * MOST_CROSSINGS + place - 1] > at) { uCross[i * MOST_CROSSINGS + place] = uCross[i * MOST_CROSSINGS + place - 1]; place -= 1; }
				uCross[i * MOST_CROSSINGS + place] = at; uCount[i] += 1;
			}
			for (let j = (ja < jb ? ja : jb) + 1, end = ja < jb ? jb : ja; j <= end; j += 1) {
				if (vCount[j] === MOST_CROSSINGS) continue;
				const at = ax + ((j * H - ay) / ey) * ex;
				let place = vCount[j];
				while (place > 0 && vCross[j * MOST_CROSSINGS + place - 1] > at) { vCross[j * MOST_CROSSINGS + place] = vCross[j * MOST_CROSSINGS + place - 1]; place -= 1; }
				vCross[j * MOST_CROSSINGS + place] = at; vCount[j] += 1;
			}
		}
		uOpen.fill(0); vOpen.fill(0); uPerOpen.fill(0); vPerOpen.fill(0); inside.fill(0); room.set(wall.roomOwn);
		for (let i = i0 + 1; i <= i1; i += 1) {
			for (let pair = 0; pair + 1 < uCount[i]; pair += 2) {
				const from = uCross[i * MOST_CROSSINGS + pair], to = uCross[i * MOST_CROSSINGS + pair + 1];
				for (let j = Math.max(j0, Math.floor(from * PER_H)), end = Math.min(j1, Math.floor(to * PER_H)); j <= end; j += 1) {
					const part = (to < (j + 1) * H ? to : (j + 1) * H) - (from > j * H ? from : j * H);
					if (part > 0) uOpen[j * (N + 1) + i] += part * PER_H;
				}
			}
		}
		for (let j = j0 + 1; j <= j1; j += 1) {
			for (let pair = 0; pair + 1 < vCount[j]; pair += 2) {
				const from = vCross[j * MOST_CROSSINGS + pair], to = vCross[j * MOST_CROSSINGS + pair + 1];
				for (let i = Math.max(i0, Math.floor(from * PER_H)), end = Math.min(i1, Math.floor(to * PER_H)); i <= end; i += 1) {
					const part = (to < (i + 1) * H ? to : (i + 1) * H) - (from > i * H ? from : i * H);
					if (part > 0) vOpen[j * N + i] += part * PER_H;
				}
			}
		}
		// (A sliver of a face is closed, as at the round wall: it carries next to no flow and makes the pressure harder to solve.)
		for (let j = j0; j <= j1; j += 1) for (let i = i0 + 1; i <= i1; i += 1) { const k = j * (N + 1) + i, open = uOpen[k]; if (open < BAG_SLIVER) uOpen[k] = 0; else { if (open > 1) uOpen[k] = 1; uPerOpen[k] = 1 / uOpen[k]; } }
		for (let j = j0 + 1; j <= j1; j += 1) for (let i = i0; i <= i1; i += 1) { const k = j * N + i, open = vOpen[k]; if (open < BAG_SLIVER) vOpen[k] = 0; else { if (open > 1) vOpen[k] = 1; vPerOpen[k] = 1 / vOpen[k]; } }
		// The bag's cells: those with a face the liquid can cross.
		type.fill(0);
		for (let c = 0; c < N * N; c += 1) port[c] &= 3;
		for (let j = j0; j <= j1; j += 1) {
			for (let i = i0; i <= i1; i += 1) {
				const c = j * N + i;
				if (!(uOpen[j * (N + 1) + i] + uOpen[j * (N + 1) + i + 1] + vOpen[j * N + i] + vOpen[(j + 1) * N + i] > 0)) continue;
				// (Bit 4: in the bag, where the liquid may pull.)
				type[c] = 1; inside[c] = 1; port[c] |= 4;
			}
		}
		// How much of each quarter-cell sample lies within the membrane, exactly: every segment adds, row by row,
		// the area it cuts off to its right, and the sums along a row are the shares (as outline fonts are filled).
		const stride = FINER + 2;
		for (let k = 0; k < n; k += 1) {
			const next = k + 1 < n ? k + 1 : 0;
			let ax = bx[k] * perQuarter, ay = by[k] * perQuarter, cx = bx[next] * perQuarter, cy = by[next] * perQuarter, way = 1;
			if (ay === cy) continue;
			if (ay > cy) { const sx = ax, sy = ay; ax = cx; ay = cy; cx = sx; cy = sy; way = -1; }
			const slope = (cx - ax) / (cy - ay);
			let px = ax;
			for (let row = Math.floor(ay), rows = Math.ceil(cy); row < rows; row += 1) {
				const tall = (row + 1 < cy ? row + 1 : cy) - (row > ay ? row : ay), nx = px + slope * tall, d = tall * way;
				const xl = px < nx ? px : nx, xr = px < nx ? nx : px, fl = Math.floor(xl), ir = Math.ceil(xr), base = row * stride + fl;
				if (ir <= fl + 1) {
					const mid = 0.5 * (px + nx) - fl;
					sums[base] += d - d * mid; sums[base + 1] += d * mid;
				} else {
					const s = 1 / (xr - xl), lf = xl - fl, first = 0.5 * s * (1 - lf) * (1 - lf), rf = xr - ir + 1, last = 0.5 * s * rf * rf, wide = ir - fl;
					sums[base] += d * first;
					if (wide === 2) sums[base + 1] += d * (1 - first - last);
					else {
						const second = s * (1.5 - lf);
						sums[base + 1] += d * (second - first);
						for (let xi = 2; xi < wide - 1; xi += 1) sums[base + xi] += d * s;
						sums[base + wide - 1] += d * (1 - (second + (wide - 3) * s) - last);
					}
					sums[base + wide] += d * last;
				}
				px = nx;
			}
		}
		for (let b = 4 * j0; b < 4 * j1 + 4; b += 1) {
			let sum = 0;
			for (let a = 4 * i0, end = 4 * i1 + 4; a < end; a += 1) {
				sum += sums[b * stride + a]; sums[b * stride + a] = 0;
				const share = sum < 0 ? -sum : sum;
				covered[b * FINER + a] = share > 1 ? 1 : share;
			}
			sums[b * stride + 4 * i1 + 4] = 0; sums[b * stride + 4 * i1 + 5] = 0;
		}
		let count = 0;
		for (let j = j0; j <= j1; j += 1) {
			for (let i = i0; i <= i1; i += 1) {
				if (!type[j * N + i]) continue;
				count += 1;
				let seen = 0;
				for (let b = 0; b < 8; b += 1) {
					let row = 4 * j - 2 + b;
					if (row < 0) row = -1 - row; else if (row >= FINER) row = 2 * FINER - 1 - row;
					let line = 0;
					for (let a = 0; a < 8; a += 1) {
						let column = 4 * i - 2 + a;
						if (column < 0) column = -1 - column; else if (column >= FINER) column = 2 * FINER - 1 - column;
						line += TENT[a] * covered[row * FINER + column];
					}
					seen += TENT[b] * line;
				}
				reach[j * N + i] = seen / 16;
				// (And how much of the cell itself lies within the membrane.)
				let within = 0;
				for (let b = 4 * j; b < 4 * j + 4; b += 1) for (let a = 4 * i; a < 4 * i + 4; a += 1) within += covered[b * FINER + a];
				room[j * N + i] = within / 16;
			}
		}
		bag.cells = count;
		// The pieces: each segment cut where it crosses the grid's lines.
		const { pieceCell, pieceOwn, pieceNode, pieceA, pieceB, passCell, passNode, bucketStart, bucketCursor, bucketNode } = bag;
		let pieces = 0, passes = 0, lost = 0;
		for (let k = 0; k < n; k += 1) {
			const next = k + 1 < n ? k + 1 : 0, ax = bx[k], ay = by[k], ex = bx[next] - ax, ey = by[next] - ay, l = length[k];
			if (!(l > 0)) continue;
			let found = 0;
			const ia = Math.floor(ax * PER_H), ib = Math.floor(bx[next] * PER_H), ja = Math.floor(ay * PER_H), jb = Math.floor(by[next] * PER_H);
			for (let i = (ia < ib ? ia : ib) + 1, end = ia < ib ? ib : ia; i <= end; i += 1) { cuts[found] = (i * H - ax) / ex; found += 1; }
			for (let j = (ja < jb ? ja : jb) + 1, end = ja < jb ? jb : ja; j <= end; j += 1) { cuts[found] = (j * H - ay) / ey; found += 1; }
			for (let a = 1; a < found; a += 1) { const value = cuts[a]; let b = a - 1; while (b >= 0 && cuts[b] > value) { cuts[b + 1] = cuts[b]; b -= 1; } cuts[b + 1] = value; }
			let from = 0;
			for (let m = 0; m <= found; m += 1) {
				let to = m < found ? cuts[m] : 1;
				if (to > 1) to = 1;
				if (!(to - from > 1e-12)) continue;
				const mid = 0.5 * (from + to);
				let i = Math.floor((ax + mid * ex) * PER_H), j = Math.floor((ay + mid * ey) * PER_H);
				if (i < 0) i = 0; else if (i > N - 1) i = N - 1;
				if (j < 0) j = 0; else if (j > N - 1) j = N - 1;
				let c = j * N + i;
				const own = c;
				if (passes < MOST_PIECES) { passCell[passes] = c; passNode[passes] = k; passes += 1; }
				if (!type[c]) {
					// (A cell with slivers of faces only is not the bag's.) The cell next to it inward: across the membrane's normal where that is steeper, else along the other axis, else both.
					const outX = dy[k], outY = -dx[k], si = outX > 0 ? -1 : 1, sj = outY > 0 ? -1 : 1, wide = (outX < 0 ? -outX : outX) >= (outY < 0 ? -outY : outY);
					const okI = i + si >= 0 && i + si < N, okJ = j + sj >= 0 && j + sj < N;
					const first = wide ? (okI ? c + si : -1) : (okJ ? c + sj * N : -1), second = wide ? (okJ ? c + sj * N : -1) : (okI ? c + si : -1), third = okI && okJ ? c + sj * N + si : -1;
					c = first >= 0 && type[first] ? first : second >= 0 && type[second] ? second : third >= 0 && type[third] ? third : -1;
				}
				if (c >= 0 && pieces < MOST_PIECES) {
					const share = (to - from) * l * PER_H * PER_H;
					pieceCell[pieces] = c; pieceOwn[pieces] = own; pieceNode[pieces] = k; pieceA[pieces] = share * (1 - mid); pieceB[pieces] = share * mid; pieces += 1;
				} else lost += 1;
				from = to;
			}
		}
		bag.pieces = pieces; bag.passes = passes; bag.lost = lost;
		bucketStart.fill(0);
		for (let e = 0; e < passes; e += 1) bucketStart[passCell[e] + 1] += 1;
		for (let c = 0; c < N * N; c += 1) { bucketStart[c + 1] += bucketStart[c]; bucketCursor[c] = bucketStart[c]; }
		for (let e = 0; e < passes; e += 1) bucketNode[bucketCursor[passCell[e]]++] = passNode[e];
	}

	/**
	 * How full the bag's cells are. A cell near the membrane sees particles only in the part of its view
	 * that lies within the membrane (`reach`), and its filling is the share of that part, as beside a wheel
	 * (`fillAtWheel`): a cell that sees little pools what it sees with the bag's cells next to it.
	 */
	function fillInBag() {
		const { type, reach, mark, fillNext, massNext, i0, i1, j0, j1 } = bag;
		const fill = cells.fill, mass = cells.mass;
		let buried = 0;
		for (let j = j0; j <= j1; j += 1) {
			for (let i = i0; i <= i1; i += 1) {
				const c = j * N + i;
				if (!type[c]) continue;
				if (reach[c] >= WHEEL_SEES) { mark[c] = 1; continue; }
				let open = reach[c], sum = fill[c], heavy = mass[c];
				if (i > 0 && type[c - 1]) { open += reach[c - 1]; sum += fill[c - 1]; heavy += mass[c - 1]; }
				if (i < N - 1 && type[c + 1]) { open += reach[c + 1]; sum += fill[c + 1]; heavy += mass[c + 1]; }
				if (j > 0 && type[c - N]) { open += reach[c - N]; sum += fill[c - N]; heavy += mass[c - N]; }
				if (j < N - 1 && type[c + N]) { open += reach[c + N]; sum += fill[c + N]; heavy += mass[c + N]; }
				if (open < WHEEL_POOL) { mark[c] = 0; buried += 1; }
				else { fillNext[c] = sum / open; massNext[c] = heavy / open; mark[c] = 2; }
			}
		}
		for (let j = j0; j <= j1; j += 1) {
			for (let i = i0; i <= i1; i += 1) {
				const c = j * N + i;
				if (type[c] && mark[c] === 1 && reach[c] < 1) { const scale = 1 / reach[c]; fill[c] *= scale; mass[c] *= scale; }
			}
		}
		for (let j = j0; j <= j1; j += 1) for (let i = i0; i <= i1; i += 1) { const c = j * N + i; if (type[c] && mark[c] === 2) { fill[c] = fillNext[c]; mass[c] = massNext[c]; mark[c] = 1; } }
		for (let sweep = 0; sweep < 2 && buried > 0; sweep += 1) {
			for (let j = j0; j <= j1; j += 1) {
				for (let i = i0; i <= i1; i += 1) {
					const c = j * N + i;
					if (!type[c] || mark[c] !== 0) continue;
					let sum = 0, heavy = 0, total = 0;
					if (i > 0 && type[c - 1] && mark[c - 1] === 1) { sum += fill[c - 1]; heavy += mass[c - 1]; total += 1; }
					if (i < N - 1 && type[c + 1] && mark[c + 1] === 1) { sum += fill[c + 1]; heavy += mass[c + 1]; total += 1; }
					if (j > 0 && type[c - N] && mark[c - N] === 1) { sum += fill[c - N]; heavy += mass[c - N]; total += 1; }
					if (j < N - 1 && type[c + N] && mark[c + N] === 1) { sum += fill[c + N]; heavy += mass[c + N]; total += 1; }
					if (total === 0) continue;
					fillNext[c] = sum / total; massNext[c] = heavy / total; mark[c] = 2;
				}
			}
			for (let j = j0; j <= j1; j += 1) for (let i = i0; i <= i1; i += 1) { const c = j * N + i; if (type[c] && mark[c] === 2) { fill[c] = fillNext[c]; mass[c] = massNext[c]; mark[c] = 1; buried -= 1; } }
		}
		// A cell that looks across the membrane counts few particles, and its filling comes out rough: one
		// particle moved by the spreading changed it by several per cent, the pressure answered with a flow
		// (`project` asks every cell to even out its filling), the membrane moved with that flow, and a bag
		// at rest kept trembling. Such a cell is taken to be full while its filling is within BAG_BAND of 1,
		// and counts only what is beyond that: enough to draw particles into a gap or thin out a heap when
		// the bag is thrown about. The cells well inside keep their own filling, so the particles still even
		// out; what holds the bag's area to its liquid is `bagAhead`.
		for (let j = j0; j <= j1; j += 1) {
			for (let i = i0; i <= i1; i += 1) {
				const c = j * N + i;
				if (!type[c] || reach[c] >= BAG_SEES) continue;
				// (A cell that neither saw enough nor had a neighbour to ask is taken to be full.)
				if (mark[c] === 0) { mass[c] = LIQUIDS.water.density; fill[c] = 1; continue; }
				const off = fill[c] - 1, kept = 1 + (off > BAG_BAND ? off - BAG_BAND : off < -BAG_BAND ? off + BAG_BAND : 0);
				mass[c] = fill[c] > 0 ? (mass[c] / fill[c]) * kept : LIQUIDS.water.density * kept;
				fill[c] = kept;
			}
		}
	}

	/** The bag's cells are liquid and no others are (see `bag`). */
	function bagCells() {
		const { type } = bag, { fluid, distance } = cells;
		for (let c = 0; c < N * N; c += 1) { fluid[c] = type[c]; if (type[c]) distance[c] = -1; }
	}

	/**
	 * The other side of the membrane (record 32): lays the bag over the grids of the liquid around it, once
	 * `shapeBag` has laid it over its own. Every face keeps the share of it that lies outside the membrane
	 * and every cell the room outside it; `seen` is how much of each cell's view lies within the membrane;
	 * and each piece of the membrane finds the cell of the liquid around that it pushes (`pieceOut`: none
	 * where only a sliver of a cell lies beyond the membrane and no cell next to it either).
	 */
	function shapeAround() {
		const { uOpen, vOpen, uPerOpen, vPerOpen, inside, room } = outer;
		const { uCross, vCross, uCount, vCount, covered, seen, i0, i1, j0, j1 } = bag;
		uOpen.set(wall.uOwn); vOpen.set(wall.vOwn);
		for (let i = i0 + 1; i <= i1; i += 1) {
			for (let pair = 0; pair + 1 < uCount[i]; pair += 2) {
				const from = uCross[i * MOST_CROSSINGS + pair], to = uCross[i * MOST_CROSSINGS + pair + 1];
				for (let j = Math.max(j0, Math.floor(from * PER_H)), end = Math.min(j1, Math.floor(to * PER_H)); j <= end; j += 1) {
					const part = (to < (j + 1) * H ? to : (j + 1) * H) - (from > j * H ? from : j * H);
					if (part > 0) uOpen[j * (N + 1) + i] -= part * PER_H;
				}
			}
		}
		for (let j = j0 + 1; j <= j1; j += 1) {
			for (let pair = 0; pair + 1 < vCount[j]; pair += 2) {
				const from = vCross[j * MOST_CROSSINGS + pair], to = vCross[j * MOST_CROSSINGS + pair + 1];
				for (let i = Math.max(i0, Math.floor(from * PER_H)), end = Math.min(i1, Math.floor(to * PER_H)); i <= end; i += 1) {
					const part = (to < (i + 1) * H ? to : (i + 1) * H) - (from > i * H ? from : i * H);
					if (part > 0) vOpen[j * N + i] -= part * PER_H;
				}
			}
		}
		for (let k = 0; k < uFaces; k += 1) { const open = uOpen[k]; if (open < BAG_SLIVER) { uOpen[k] = 0; uPerOpen[k] = 0; } else uPerOpen[k] = 1 / open; }
		for (let k = 0; k < vFaces; k += 1) { const open = vOpen[k]; if (open < BAG_SLIVER) { vOpen[k] = 0; vPerOpen[k] = 0; } else vPerOpen[k] = 1 / open; }
		inside.set(wall.insideOwn); room.set(wall.roomOwn); seen.fill(0);
		const a0 = i0 > 0 ? i0 - 1 : 0, a1 = i1 < N - 1 ? i1 + 1 : N - 1, b0 = j0 > 0 ? j0 - 1 : 0, b1 = j1 < N - 1 ? j1 + 1 : N - 1;
		for (let j = b0; j <= b1; j += 1) {
			for (let i = a0; i <= a1; i += 1) {
				const c = j * N + i;
				// What of the cell's view lies within the membrane: the tent of `shapeBag` over the quarter-cell samples.
				let within = 0;
				for (let b = 0; b < 8; b += 1) {
					let row = 4 * j - 2 + b;
					if (row < 0) row = -1 - row; else if (row >= FINER) row = 2 * FINER - 1 - row;
					let line = 0;
					for (let a = 0; a < 8; a += 1) {
						let column = 4 * i - 2 + a;
						if (column < 0) column = -1 - column; else if (column >= FINER) column = 2 * FINER - 1 - column;
						line += TENT[a] * covered[row * FINER + column];
					}
					within += TENT[b] * line;
				}
				seen[c] = within / 16;
				if (i < i0 || i > i1 || j < j0 || j > j1) continue;
				// (A cell of the liquid around has a face open within the box: the box's own edge does not count.)
				inside[c] = (i > 0 ? uOpen[j * (N + 1) + i] : 0) + (i < N - 1 ? uOpen[j * (N + 1) + i + 1] : 0) + (j > 0 ? vOpen[j * N + i] : 0) + (j < N - 1 ? vOpen[(j + 1) * N + i] : 0) > 0 ? 1 : 0;
				let area = 0;
				for (let b = 4 * j; b < 4 * j + 4; b += 1) for (let a = 4 * i; a < 4 * i + 4; a += 1) area += covered[b * FINER + a];
				const left = wall.roomOwn[c] - area / 16;
				room[c] = left > 0 ? left : 0;
			}
		}
		const { pieces, pieceOwn, pieceNode, pieceOut, dx, dy } = bag;
		for (let s = 0; s < pieces; s += 1) {
			let c = pieceOwn[s];
			if (!inside[c]) {
				// The cell next to it outward, found as `shapeBag` finds the one inward.
				const k = pieceNode[s], outX = dy[k], outY = -dx[k], i = c % N, j = (c - i) / N, si = outX > 0 ? 1 : -1, sj = outY > 0 ? 1 : -1, wide = (outX < 0 ? -outX : outX) >= (outY < 0 ? -outY : outY);
				const okI = i + si >= 0 && i + si < N, okJ = j + sj >= 0 && j + sj < N;
				const first = wide ? (okI ? c + si : -1) : (okJ ? c + sj * N : -1), second = wide ? (okJ ? c + sj * N : -1) : (okI ? c + si : -1), third = okI && okJ ? c + sj * N + si : -1;
				c = first >= 0 && inside[first] ? first : second >= 0 && inside[second] ? second : third >= 0 && inside[third] ? third : -1;
			}
			pieceOut[s] = c;
		}
	}

	/**
	 * How full the cells of the liquid around the bag are, where they look across the membrane: the share of
	 * the part of their view that lies outside it (1 - `seen`), as `fillInBag` reckons the bag's own cells.
	 * A cell that sees little pools what it sees with the cells of that liquid next to it.
	 */
	function fillAround() {
		const { seen, i0, i1, j0, j1 } = bag;
		const { inside, mark, fillNext, massNext } = outer, fill = outer.cells.fill, mass = outer.cells.mass;
		const a0 = i0 > 0 ? i0 - 1 : 0, a1 = i1 < N - 1 ? i1 + 1 : N - 1, b0 = j0 > 0 ? j0 - 1 : 0, b1 = j1 < N - 1 ? j1 + 1 : N - 1;
		let buried = 0;
		// (Marks: 3 a cell that is not this liquid's or sees its whole view, 1 one whose filling stands, 2 one about to take a pooled filling, 0 one still to be found.)
		for (let j = b0; j <= b1; j += 1) {
			for (let i = a0; i <= a1; i += 1) {
				const c = j * N + i;
				mark[c] = 3;
				if (!inside[c] || !(seen[c] > 0)) continue;
				const own = 1 - seen[c];
				if (own >= WHEEL_SEES) { mark[c] = 1; continue; }
				let open = own, sum = fill[c], heavy = mass[c];
				if (i > 0 && inside[c - 1]) { open += 1 - seen[c - 1]; sum += fill[c - 1]; heavy += mass[c - 1]; }
				if (i < N - 1 && inside[c + 1]) { open += 1 - seen[c + 1]; sum += fill[c + 1]; heavy += mass[c + 1]; }
				if (j > 0 && inside[c - N]) { open += 1 - seen[c - N]; sum += fill[c - N]; heavy += mass[c - N]; }
				if (j < N - 1 && inside[c + N]) { open += 1 - seen[c + N]; sum += fill[c + N]; heavy += mass[c + N]; }
				if (open < WHEEL_POOL) { mark[c] = 0; buried += 1; }
				else { fillNext[c] = sum / open; massNext[c] = heavy / open; mark[c] = 2; }
			}
		}
		for (let j = b0; j <= b1; j += 1) {
			for (let i = a0; i <= a1; i += 1) {
				const c = j * N + i;
				if (mark[c] === 1) { const scale = 1 / (1 - seen[c]); fill[c] *= scale; mass[c] *= scale; }
			}
		}
		for (let j = b0; j <= b1; j += 1) for (let i = a0; i <= a1; i += 1) { const c = j * N + i; if (mark[c] === 2) { fill[c] = fillNext[c]; mass[c] = massNext[c]; mark[c] = 1; } }
		for (let sweep = 0; sweep < 2 && buried > 0; sweep += 1) {
			for (let j = b0; j <= b1; j += 1) {
				for (let i = a0; i <= a1; i += 1) {
					const c = j * N + i;
					if (mark[c] !== 0) continue;
					let sum = 0, heavy = 0, total = 0;
					if (i > a0 && inside[c - 1] && (mark[c - 1] & 1) !== 0) { sum += fill[c - 1]; heavy += mass[c - 1]; total += 1; }
					if (i < a1 && inside[c + 1] && (mark[c + 1] & 1) !== 0) { sum += fill[c + 1]; heavy += mass[c + 1]; total += 1; }
					if (j > b0 && inside[c - N] && (mark[c - N] & 1) !== 0) { sum += fill[c - N]; heavy += mass[c - N]; total += 1; }
					if (j < b1 && inside[c + N] && (mark[c + N] & 1) !== 0) { sum += fill[c + N]; heavy += mass[c + N]; total += 1; }
					if (total === 0) continue;
					fillNext[c] = sum / total; massNext[c] = heavy / total; mark[c] = 2;
				}
			}
			for (let j = b0; j <= b1; j += 1) for (let i = a0; i <= a1; i += 1) { const c = j * N + i; if (mark[c] === 2) { fill[c] = fillNext[c]; mass[c] = massNext[c]; mark[c] = 1; buried -= 1; } }
		}
	}

	/**
	 * Cells of the liquid around the bag in which the membrane leaves too little room for a particle (the gap
	 * between the bag and a wall it lies against, above all) are liquid where a cell next to them is: the
	 * liquid's pressure reaches into the gap and bears on the membrane there. Called with that liquid in
	 * hand, once its cells are told apart from the air. (Left as air, the gap under a bag that lies on the
	 * floor carries no pressure, and the liquid above presses the bag down with its whole weight.)
	 */
	function floodAround() {
		const { i0, i1, j0, j1 } = bag, { fluid, distance, density, fill, mass } = cells, { uOpen, vOpen, inside, room } = wall;
		const a0 = i0 > 0 ? i0 - 1 : 0, a1 = i1 < N - 1 ? i1 + 1 : N - 1, b0 = j0 > 0 ? j0 - 1 : 0, b1 = j1 < N - 1 ? j1 + 1 : N - 1;
		const wide = a1 - a0 + 1, count = wide * (b1 - b0 + 1);
		let flooded = 0;
		for (let pass = 0; pass < 4; pass += 1) {
			let changed = 0;
			for (let turn = 0; turn < count; turn += 1) {
				// (Forwards and backwards in turn: a gap is filled from either end in two passes.)
				const at = (pass & 1) === 0 ? turn : count - 1 - turn, i = a0 + (at % wide), j = b0 + (at - (at % wide)) / wide, c = j * N + i;
				if (!inside[c] || fluid[c] || !(room[c] < BAG_FILM)) continue;
				const from = i > 0 && uOpen[j * (N + 1) + i] > 0 && fluid[c - 1] ? c - 1 : i < N - 1 && uOpen[j * (N + 1) + i + 1] > 0 && fluid[c + 1] ? c + 1 : j > 0 && vOpen[j * N + i] > 0 && fluid[c - N] ? c - N : j < N - 1 && vOpen[(j + 1) * N + i] > 0 && fluid[c + N] ? c + N : -1;
				if (from < 0) continue;
				fluid[c] = 1; distance[c] = -1; density[c] = density[from]; fill[c] = 1; mass[c] = density[from]; changed += 1;
			}
			if (changed === 0) break;
			flooded += changed;
		}
		bag.flooded = flooded;
	}

	/**
	 * How heavy the liquid around is at each node of the membrane (nothing where air lies around), from the
	 * cells its pieces push: for the membrane's own buoyancy (`bagAhead`). Called with the bag's liquid in
	 * hand, once the cells of the liquid around are told apart from the air.
	 */
	function wetNodes() {
		const { n, pieces, pieceNode, pieceOut, pieceA, pieceB, wet, wetBy } = bag, fluid = outer.cells.fluid, density = outer.cells.density;
		wet.fill(0, 0, n); wetBy.fill(0, 0, n);
		for (let s = 0; s < pieces; s += 1) {
			const k = pieceNode[s], next = k + 1 < n ? k + 1 : 0, o = pieceOut[s], heavy = o >= 0 && fluid[o] ? density[o] : 0;
			wet[k] += pieceA[s] * heavy; wetBy[k] += pieceA[s]; wet[next] += pieceB[s] * heavy; wetBy[next] += pieceB[s];
		}
		for (let k = 0; k < n; k += 1) wet[k] = wetBy[k] > 0 ? wet[k] / wetBy[k] : 0;
	}

	/** Factorises the band `M + dt^2 K` in place (Cholesky; the diagonal is kept as its inverse). */
	function bandFactor(dof) {
		const b = bag.band;
		for (let j = 0; j < dof; j += 1) {
			let sum = b[j * BAND];
			for (let d = 1; d < BAND && d <= j; d += 1) { const value = b[j * BAND + d]; sum -= value * value; }
			const inverse = 1 / Math.sqrt(sum);
			b[j * BAND] = inverse;
			for (let i = j + 1; i < dof && i - j < BAND; i += 1) {
				let value = b[i * BAND + i - j];
				for (let k = i - BAND + 1 > 0 ? i - BAND + 1 : 0; k < j; k += 1) value -= b[i * BAND + i - k] * b[j * BAND + j - k];
				b[i * BAND + i - j] = value * inverse;
			}
		}
	}

	/** `v` becomes `W v` (see `bag`), by the factor `bandFactor` left. */
	function bandSolve(v, dof) {
		const b = bag.band;
		for (let i = 0; i < dof; i += 1) {
			let sum = v[i];
			for (let d = 1; d < BAND && d <= i; d += 1) sum -= b[i * BAND + d] * v[i - d];
			v[i] = sum * b[i * BAND];
		}
		for (let i = dof - 1; i >= 0; i -= 1) {
			let sum = v[i];
			for (let d = 1; d < BAND && i + d < dof; d += 1) sum -= b[(i + d) * BAND + d] * v[i + d];
			v[i] = sum * b[i * BAND];
		}
	}

	/**
	 * Before the pressure is solved: the membrane's own step. Builds and factorises `M + dt^2 K`, finds the
	 * velocities `w*` the nodes would take from the membrane's pull and gravity alone, and takes what the
	 * membrane would then sweep out of each cell from the right-hand side. `again` says that the step in
	 * hand is being solved once more because nodes turned out to reach the wall within it (`bagArrivals`).
	 *   The first time round it also says by how much the bag's area is to change in the step. The
	 * pieces' flows give the rate at which the area changes with the nodes where they are; moved by their
	 * velocities over a whole step, the membrane encloses that and, on top, the step squared times the
	 * area the velocities themselves span (the area of a polygon is a quadratic form of its corners). A
	 * bag that turns or shears gained a sixth of a per cent of area at every step that way, and what
	 * brought it back acted over a twentieth of a second: shaken at half of gravity, the bag was up to 3%
	 * off the area of its liquid. So the cells of the bag are asked, all alike, for the flow that takes
	 * the area to the liquid's within an update, the second-order part of this step counted in as the
	 * velocities at hand give it and what the inner cells ask for on their own counted off.
	 *   A port in the bag (record 30) asks its own cells for the flow it lets in or draws out, on top of
	 * this: the bag swells or shrinks by that much in the step, and the particles put in at its end find
	 * the room (or leave it).
	 */
	function bagAhead(dt, again) {
		const { n, at, band, ahead, dx, dy, length, tension, wx, wy, stuck, goX, goY, fromX, fromY, pressX, pressY } = bag;
		const mass = bag.mass, dof = 2 * n, dt2 = dt * dt, along = bag.stiffness / bag.rest, gx = job[J_GX], gy = job[J_GY];
		const { pieces, pieceCell, pieceNode, pieceA, pieceB } = bag, rhs = cells.rhs;
		// (With liquid around the bag, record 32: what a piece sweeps out of its cell of the bag it sweeps into its cell of the liquid around.)
		const around = bag.immersed, pieceOut = bag.pieceOut, rhsOut = outer.cells.rhs;
		if (again) {
			for (let s = 0; s < pieces; s += 1) {
				const k = pieceNode[s], a = at[k], b = at[k + 1 < n ? k + 1 : 0], nx = dy[k], ny = -dx[k];
				rhs[pieceCell[s]] += pieceA[s] * (nx * ahead[a] + ny * ahead[a + 1]) + pieceB[s] * (nx * ahead[b] + ny * ahead[b + 1]);
				if (around && pieceOut[s] >= 0) rhsOut[pieceOut[s]] -= pieceA[s] * (nx * ahead[a] + ny * ahead[a + 1]) + pieceB[s] * (nx * ahead[b] + ny * ahead[b + 1]);
			}
		} else {
			// The velocities the step starts from. (Until record 31 a step that was solved over started the nodes
			// from the velocities the first solve had left them, which held the step's pushes already: on the
			// nodes' own mass, a twentieth of the liquid's, they were counted twice. The bags of record 29's
			// table run no worse for the correction; see the ledger.)
			fromX.set(wx.subarray(0, n)); fromY.set(wy.subarray(0, n));
			const { type, reach, x, y, i0, i1, j0, j1 } = bag, fill = cells.fill;
			let twice = 0, spanned = 0, asked = 0, count = 0;
			for (let k = 0; k < n; k += 1) { const next = k + 1 < n ? k + 1 : 0; twice += x[k] * y[next] - x[next] * y[k]; spanned += wx[k] * wy[next] - wx[next] * wy[k]; }
			// (Each cell by its room: the part of it within the membrane.)
			for (let j = j0; j <= j1; j += 1) {
				for (let i = i0; i <= i1; i += 1) {
					const c = j * N + i;
					if (!type[c]) continue;
					count += wall.room[c];
					if (options.volumeSeconds > 0) { const drift = fill[c] - 1; asked += ((drift < -0.5 ? -0.5 : drift > 0.5 ? 0.5 : drift) / options.volumeSeconds) * wall.room[c]; }
				}
			}
			// (Per cell and second, as the right-hand side counts. What the area is off by is made up at the rate
			// that closes it in one update, not in one step: asked of a step of a hundredth of a millisecond, the
			// last bit of an update, 0.4% of area took 15 MPa of suction and left the nodes at 20 m/s.)
			const each = count > 0 ? (((particles.n * AREA - 0.5 * twice) / MACRO - 0.5 * dt * spanned) / (H * H) - asked) / count : 0;
			for (let j = j0; j <= j1; j += 1) for (let i = i0; i <= i1; i += 1) { const c = j * N + i; if (type[c]) rhs[c] += each * wall.room[c]; }
		}
		band.fill(0, 0, dof * BAND);
		for (let k = 0; k < n; k += 1) {
			const q = at[k];
			band[q * BAND] = mass; band[(q + 1) * BAND] = mass;
			ahead[q] = mass * (fromX[k] + dt * gx); ahead[q + 1] = mass * (fromY[k] + dt * gy);
		}
		// (In liquid the membrane weighs less by the liquid its own thickness pushes aside: record 32.)
		if (around) { const wet = bag.wet; for (let k = 0; k < n; k += 1) { const q = at[k], less = (mass * dt * wet[k]) / BAG_RUBBER; ahead[q] -= less * gx; ahead[q + 1] -= less * gy; } }
		for (let k = 0; k < n; k += 1) {
			const pull = tension[k];
			if (!(pull > 0)) continue;
			const a = at[k], b = at[k + 1 < n ? k + 1 : 0], lo = a < b ? a : b, hi = a < b ? b : a, ex = dx[k], ey = dy[k];
			ahead[a] += dt * pull * ex; ahead[a + 1] += dt * pull * ey; ahead[b] -= dt * pull * ex; ahead[b + 1] -= dt * pull * ey;
			// Along the segment the rubber's stiffness, across it the pull over the length. (So the pull counts as
			// it will point at the end of the step, and the pressure as it points at the beginning. A membrane
			// that runs round the liquid, as that of a bag that rolls, is thereby held back at every node by
			// its pull times the angle its segments make there times the angle it turns through within the step.
			// That, and nothing physical, is what brings a bag that rolls to rest: ledger record 31.)
			const across = pull / length[k];
			const kxx = dt2 * (along * ex * ex + across * ey * ey), kxy = dt2 * (along - across) * ex * ey, kyy = dt2 * (along * ey * ey + across * ex * ex);
			band[a * BAND] += kxx; band[(a + 1) * BAND + 1] += kxy; band[(a + 1) * BAND] += kyy;
			band[b * BAND] += kxx; band[(b + 1) * BAND + 1] += kxy; band[(b + 1) * BAND] += kyy;
			band[hi * BAND + hi - lo] -= kxx; band[hi * BAND + hi - lo - 1] -= kxy;
			band[(hi + 1) * BAND + hi + 1 - lo] -= kxy; band[(hi + 1) * BAND + hi - lo] -= kyy;
		}
		// A node on the wall, or one that reaches it within this step, is made heavy across the wall: it keeps
		// the velocity it is given there (none, or the one that takes it onto the wall) whatever pushes it.
		for (let k = 0; k < n; k += 1) {
			const state = stuck[k];
			if (state === 0) continue;
			const q = at[k], heavy = BAG_HELD * mass;
			if ((state & 5) !== 0) { band[q * BAND] += heavy; if ((state & 4) !== 0) ahead[q] += heavy * goX[k]; }
			if ((state & 10) !== 0) { band[(q + 1) * BAND] += heavy; if ((state & 8) !== 0) ahead[q + 1] += heavy * goY[k]; }
		}
		// Friction (record 31): a node the wall holds is held back along the wall by up to `friction` times
		// the wall's push on it, against the way it slides. As a drag on its sliding it stays inside the
		// solve: the push of the last step over the speed of its sliding (no less than BAG_CREEP), so that a
		// node that slides fast feels the friction's most and one that hardly slides is as good as held.
		// (A node that lies in a corner is held both ways already; one that only arrives is not rubbed yet.)
		if (bag.friction > 0) {
			const slid = bag.slid;
			for (let k = 0; k < n; k += 1) {
				const state = stuck[k];
				slid[k] = 0;
				if (state !== 1 && state !== 2) continue;
				const q = at[k], push = state === 2 ? pressY[k] : pressX[k], slide = Math.abs(state === 2 ? wx[k] : wy[k]), reckoned = slide > BAG_CREEP ? slide : BAG_CREEP;
				if (!(push > 0)) continue;
				band[(state === 2 ? q : q + 1) * BAND] += (dt * bag.friction * push) / reckoned;
				slid[k] = reckoned;
			}
		}
		bandFactor(dof);
		bandSolve(ahead, dof);
		bag.scale = dt * H * H;
		for (let s = 0; s < pieces; s += 1) {
			const k = pieceNode[s], a = at[k], b = at[k + 1 < n ? k + 1 : 0], nx = dy[k], ny = -dx[k];
			rhs[pieceCell[s]] -= pieceA[s] * (nx * ahead[a] + ny * ahead[a + 1]) + pieceB[s] * (nx * ahead[b] + ny * ahead[b + 1]);
			if (around && pieceOut[s] >= 0) rhsOut[pieceOut[s]] += pieceA[s] * (nx * ahead[a] + ny * ahead[a + 1]) + pieceB[s] * (nx * ahead[b] + ny * ahead[b + 1]);
		}
	}

	/**
	 * The nodes that the velocities just solved would take through the outer wall within the step. Each is
	 * marked to arrive on the wall instead (4 across x, 8 across y), with the velocity that takes it there:
	 * the step is then solved again, so that the liquid meets a membrane that stops at the wall. (Stopped
	 * only afterwards, the nodes left the liquid behind them moving on: a bag dropped from 60 mm lost 8% of
	 * its area in the step it landed.) Returns how many were marked.
	 */
	function bagArrivals(dt) {
		const { n, x, y, wx, wy, stuck, goX, goY } = bag;
		const low = BAG_SKIN, high = SIZE - BAG_SKIN;
		let found = 0;
		for (let k = 0; k < n; k += 1) {
			const state = stuck[k];
			if ((state & 5) === 0) {
				const to = x[k] + dt * wx[k];
				if (to < low) { goX[k] = (low - x[k]) / dt; stuck[k] |= 4; found += 1; }
				else if (to > high) { goX[k] = (high - x[k]) / dt; stuck[k] |= 4; found += 1; }
			}
			if ((state & 10) === 0) {
				const to = y[k] + dt * wy[k];
				if (to < low) { goY[k] = (low - y[k]) / dt; stuck[k] |= 8; found += 1; }
				else if (to > high) { goY[k] = (high - y[k]) / dt; stuck[k] |= 8; found += 1; }
			}
		}
		return found;
	}

	/**
	 * The bag's part of the pressure equation: adds `sign dt h^2 D W D^T v` to `out`, both listed as the
	 * solver lists its cells (`pieceSlot`), and returns `v` times what was added, without the sign.
	 *   With liquid around the bag (record 32) a piece is pushed by the pressure within less the pressure
	 * without (`pieceOutSlot`), and what is added for its cell of the bag is taken from its cell of the
	 * liquid around: the two liquids are tied through the membrane and through nothing else.
	 */
	function bagTimes(v, out, sign) {
		const { n, at, work, pieces, pieceSlot, pieceNode, pieceA, pieceB, dx, dy } = bag;
		const dof = 2 * n, scale = bag.scale, around = bag.immersed, pieceOutSlot = bag.pieceOutSlot;
		work.fill(0, 0, dof);
		for (let s = 0; s < pieces; s += 1) {
			const value = around ? v[pieceSlot[s]] - v[pieceOutSlot[s]] : v[pieceSlot[s]];
			if (value === 0) continue;
			const k = pieceNode[s], a = at[k], b = at[k + 1 < n ? k + 1 : 0], nx = dy[k] * value, ny = -dx[k] * value;
			work[a] += pieceA[s] * nx; work[a + 1] += pieceA[s] * ny; work[b] += pieceB[s] * nx; work[b + 1] += pieceB[s] * ny;
		}
		bandSolve(work, dof);
		let dot = 0;
		for (let s = 0; s < pieces; s += 1) {
			const k = pieceNode[s], a = at[k], b = at[k + 1 < n ? k + 1 : 0], nx = dy[k], ny = -dx[k], m = pieceSlot[s];
			const more = scale * (pieceA[s] * (nx * work[a] + ny * work[a + 1]) + pieceB[s] * (nx * work[b] + ny * work[b + 1]));
			out[m] += sign * more; dot += v[m] * more;
			if (around) { const o = pieceOutSlot[s]; out[o] -= sign * more; dot -= v[o] * more; }
		}
		return dot;
	}

	/**
	 * How many nodes slid, in the solve just done, more than BAG_SLIPS times faster than their friction's
	 * drag was reckoned for. (Without the second solve a node that breaks loose is held too hard for the few
	 * steps its drag takes to follow. Over the 126 runs of record 29's table with friction, 151,200 updates on
	 * the Mac, the area was off by more than 2% in 365 updates without it and in 231 with it, and an update
	 * took more than 8 steps 26 times without and 8 times with. It adds 6% to the time of such runs, and
	 * nothing where no node slides.)
	 */
	function bagSlips() {
		if (!(bag.friction > 0)) return 0;
		const { n, wx, wy, stuck, slid } = bag;
		let found = 0;
		for (let k = 0; k < n; k += 1) {
			const reckoned = slid[k], state = stuck[k];
			if (!(reckoned > 0) || (state !== 1 && state !== 2)) continue;
			if (Math.abs(state === 2 ? wx[k] : wy[k]) > BAG_SLIPS * reckoned) found += 1;
		}
		return found;
	}

	/** After the pressure is solved: the nodes' velocities with the pressure's push on them. */
	function bagAfter() {
		const { n, at, work, ahead, pieces, pieceCell, pieceNode, pieceA, pieceB, dx, dy, wx, wy } = bag;
		const p = cells.p, held = cells.held, dof = 2 * n, scale = bag.scale;
		work.fill(0, 0, dof);
		const around = bag.immersed, pieceOut = bag.pieceOut, heldOut = outer.cells.held, pOut = outer.cells.p;
		for (let s = 0; s < pieces; s += 1) {
			const c = pieceCell[s];
			let press;
			if (around) {
				// (With liquid around: the pressure within less the pressure without.)
				const o = pieceOut[s];
				press = (held[c] ? p[c] : 0) - (o >= 0 && heldOut[o] ? pOut[o] : 0);
				if (press === 0) continue;
			} else {
				if (!held[c]) continue;
				press = p[c];
			}
			const k = pieceNode[s], a = at[k], b = at[k + 1 < n ? k + 1 : 0], nx = dy[k] * press, ny = -dx[k] * press;
			work[a] += pieceA[s] * nx; work[a + 1] += pieceA[s] * ny; work[b] += pieceB[s] * nx; work[b + 1] += pieceB[s] * ny;
		}
		bandSolve(work, dof);
		for (let k = 0; k < n; k += 1) { const q = at[k]; wx[k] = ahead[q] + scale * work[q]; wy[k] = ahead[q + 1] + scale * work[q + 1]; }
	}

	/**
	 * Lists the closed faces of one grid that lie within a cell and a half of the membrane, with the
	 * membrane's normal and velocity where it is nearest. Particles at the membrane read these faces. One
	 * that `extend`, just before, could not give the liquid's velocity takes the membrane's.
	 */
	function nearBag(grid) {
		const acrossX = grid.columns === N + 1, value = grid.value, open = acrossX ? wall.uOpen : wall.vOpen, columns = grid.columns;
		const list = acrossX ? bag.uShut : bag.vShut, listX = acrossX ? bag.uShutX : bag.vShutX, listY = acrossX ? bag.uShutY : bag.vShutY, listWX = acrossX ? bag.uShutWX : bag.vShutWX, listWY = acrossX ? bag.uShutWY : bag.vShutWY;
		const { bucketStart, bucketNode, dx, dy, length, wx, wy, n } = bag, bx = bag.x, by = bag.y;
		const reach2 = (1.5 * H) ** 2;
		let count = 0;
		const iFrom = Math.max(acrossX ? 1 : 0, bag.i0 - 2), iTo = Math.min(N - 1, bag.i1 + (acrossX ? 3 : 2)), jFrom = Math.max(acrossX ? 0 : 1, bag.j0 - 2), jTo = Math.min(N - 1, bag.j1 + (acrossX ? 2 : 3));
		for (let j = jFrom; j <= jTo; j += 1) {
			for (let i = iFrom; i <= iTo; i += 1) {
				const face = j * columns + i;
				if (open[face] > 0) continue;
				const px = acrossX ? i * H : (i + 0.5) * H, py = acrossX ? (j + 0.5) * H : j * H;
				let best = reach2, which = -1, along = 0;
				for (let oj = Math.max(0, acrossX ? j - 1 : j - 2); oj <= j + 1 && oj < N; oj += 1) {
					for (let oi = Math.max(0, acrossX ? i - 2 : i - 1); oi <= i + 1 && oi < N; oi += 1) {
						for (let e = bucketStart[oj * N + oi], end = bucketStart[oj * N + oi + 1]; e < end; e += 1) {
							const k = bucketNode[e], rx = px - bx[k], ry = py - by[k];
							let t = rx * dx[k] + ry * dy[k];
							if (t < 0) t = 0; else if (t > length[k]) t = length[k];
							const qx = rx - t * dx[k], qy = ry - t * dy[k], d2 = qx * qx + qy * qy;
							if (d2 < best) { best = d2; which = k; along = t; }
						}
					}
				}
				if (which < 0) continue;
				const next = which + 1 < n ? which + 1 : 0, share = length[which] > 0 ? along / length[which] : 0;
				const mx = wx[which] + share * (wx[next] - wx[which]), my = wy[which] + share * (wy[next] - wy[which]);
				if (!known[face]) value[face] = acrossX ? mx : my;
				list[count] = face; listX[count] = dy[which]; listY[count] = -dx[which]; listWX[count] = mx; listWY[count] = my; count += 1;
			}
		}
		if (acrossX) bag.uShutCount = count; else bag.vShutCount = count;
	}

	/**
	 * What crosses the membrane is taken out of the faces `nearBag` listed, measured against the
	 * membrane's own movement, as at the wheel (`slideAlongWheel`): the particles slide along the membrane
	 * and move with it.
	 */
	function slideAlongBag() {
		const { uShut, uShutX, uShutY, uShutWX, uShutWY, uShutBy, vShut, vShutX, vShutY, vShutWX, vShutWY, vShutBy, uShutCount, vShutCount } = bag;
		const u = U.value, v = V.value;
		for (let m = 0; m < uShutCount; m += 1) {
			const k = uShut[m], i = k % (N + 1), j = (k - i) / (N + 1), a = i > 0 ? i - 1 : 0, b = i < N ? i : N - 1;
			const into = (u[k] - uShutWX[m]) * uShutX[m] + (0.25 * (v[j * N + a] + v[j * N + b] + v[(j + 1) * N + a] + v[(j + 1) * N + b]) - uShutWY[m]) * uShutY[m];
			uShutBy[m] = into * uShutX[m];
		}
		for (let m = 0; m < vShutCount; m += 1) {
			const k = vShut[m], i = k % N, j = (k - i) / N, a = (j > 0 ? j - 1 : 0) * (N + 1) + i, b = (j < N ? j : N - 1) * (N + 1) + i;
			const into = (0.25 * (u[a] + u[a + 1] + u[b] + u[b + 1]) - vShutWX[m]) * vShutX[m] + (v[k] - vShutWY[m]) * vShutY[m];
			vShutBy[m] = into * vShutY[m];
		}
		for (let m = 0; m < uShutCount; m += 1) u[uShut[m]] -= uShutBy[m];
		for (let m = 0; m < vShutCount; m += 1) v[vShut[m]] -= vShutBy[m];
	}

	/** The fastest node's speed. */
	function bagSpeed() {
		const { n, wx, wy } = bag;
		let fastest = 0;
		for (let k = 0; k < n; k += 1) { const v2 = wx[k] * wx[k] + wy[k] * wy[k]; if (v2 > fastest) fastest = v2; }
		return Math.sqrt(fastest);
	}

	/**
	 * Moves the nodes by their velocities. A node that reaches the outer wall stops there and is held on
	 * it. One that was held kept all but no velocity through the solve; which way that little points says
	 * whether the wall had to push it (it stays) or would have had to pull it (it is let go).
	 */
	function moveBag(dt) {
		const { n, x, y, wx, wy, stuck, pressX, pressY } = bag;
		const low = BAG_SKIN, high = SIZE - BAG_SKIN, hold = (BAG_HELD * bag.mass) / dt;
		for (let k = 0; k < n; k += 1) {
			let state = stuck[k];
			// (The wall's push on a node it held: the little velocity the solve left the node, times the weight it was given.)
			pressX[k] = 0; pressY[k] = 0;
			if ((state & 4) !== 0) { x[k] = x[k] + dt * wx[k] < CENTRE ? low : high; wx[k] = 0; state = (state & 10) | 1; }
			else if ((state & 1) !== 0) { const away = x[k] < CENTRE ? wx[k] : -wx[k]; wx[k] = 0; if (away > 0) state &= 10; else pressX[k] = -away * hold; }
			else {
				x[k] += dt * wx[k];
				if (x[k] <= low) { x[k] = low; if (wx[k] < 0) wx[k] = 0; state |= 1; }
				else if (x[k] >= high) { x[k] = high; if (wx[k] > 0) wx[k] = 0; state |= 1; }
			}
			if ((state & 8) !== 0) { y[k] = y[k] + dt * wy[k] < CENTRE ? low : high; wy[k] = 0; state = (state & 5) | 2; }
			else if ((state & 2) !== 0) { const away = y[k] < CENTRE ? wy[k] : -wy[k]; wy[k] = 0; if (away > 0) state &= 5; else pressY[k] = -away * hold; }
			else {
				y[k] += dt * wy[k];
				if (y[k] <= low) { y[k] = low; if (wy[k] < 0) wy[k] = 0; state |= 2; }
				else if (y[k] >= high) { y[k] = high; if (wy[k] > 0) wy[k] = 0; state |= 2; }
			}
			stuck[k] = state;
		}
		stretchBag();
	}

	/**
	 * Keeps the particles in the bag: one that is closer to the membrane than half the rest distance, or
	 * beyond it, is put that far inside, and loses what speed it had towards the membrane, measured
	 * against the membrane's own movement there. `spread` says that the particles were just spread
	 * (`separate`): a particle moved then stays on its own velocity field, as in `shift`.
	 */
	function keepIn(spread) {
		const { x, y, vx, vy, cux, cuy, cvx, cvy } = particles;
		const count = particles.n, n = bag.n;
		const { type, bucketStart, bucketNode, dx, dy, length, wx, wy } = bag, bx = bag.x, by = bag.y;
		const gap = 0.5 * options.separation * SPACING, edge = 1e-6, top = SIZE - edge;
		let put = 0;
		for (let p = 0; p < count; p += 1) {
			const px = x[p], py = y[p];
			let i = Math.floor(px * PER_H), j = Math.floor(py * PER_H);
			if (i > N - 1) i = N - 1;
			if (j > N - 1) j = N - 1;
			let best = Infinity, which = -1, along = 0;
			for (let oj = j > 0 ? j - 1 : 0; oj <= j + 1 && oj < N; oj += 1) {
				for (let oi = i > 0 ? i - 1 : 0; oi <= i + 1 && oi < N; oi += 1) {
					for (let e = bucketStart[oj * N + oi], end = bucketStart[oj * N + oi + 1]; e < end; e += 1) {
						const k = bucketNode[e], rx = px - bx[k], ry = py - by[k];
						let t = rx * dx[k] + ry * dy[k];
						if (t < 0) t = 0; else if (t > length[k]) t = length[k];
						const qx = rx - t * dx[k], qy = ry - t * dy[k], d2 = qx * qx + qy * qy;
						if (d2 < best) { best = d2; which = k; along = t; }
					}
				}
			}
			if (which < 0) {
				if (type[j * N + i]) continue;
				// Far outside the bag: the nearest of all the segments.
				for (let k = 0; k < n; k += 1) {
					const rx = px - bx[k], ry = py - by[k];
					let t = rx * dx[k] + ry * dy[k];
					if (t < 0) t = 0; else if (t > length[k]) t = length[k];
					const qx = rx - t * dx[k], qy = ry - t * dy[k], d2 = qx * qx + qy * qy;
					if (d2 < best) { best = d2; which = k; along = t; }
				}
			}
			const k = which, next = k + 1 < n ? k + 1 : 0;
			// Where the membrane is nearest, the way inward from there, and how far inside the particle is (negative: outside).
			let fx, fy, mx, my, deep;
			if (along > 0 && along < length[k]) {
				mx = -dy[k]; my = dx[k];
				deep = (px - bx[k]) * mx + (py - by[k]) * my;
				fx = bx[k] + along * dx[k]; fy = by[k] + along * dy[k];
			} else {
				// Nearest a node, where two segments meet: inward is between their two normals.
				const v = along > 0 ? next : k, before = v > 0 ? v - 1 : n - 1;
				let ox = -(dy[before] + dy[v]), oy = dx[before] + dx[v];
				const ol = Math.sqrt(ox * ox + oy * oy);
				if (ol > 0) { ox /= ol; oy /= ol; } else { ox = -dy[v]; oy = dx[v]; }
				const rx = px - bx[v], ry = py - by[v], away = Math.sqrt(best), within = rx * ox + ry * oy >= 0;
				deep = within ? away : -away;
				if (within && away > 1e-9) { mx = rx / away; my = ry / away; } else { mx = ox; my = oy; }
				fx = bx[v]; fy = by[v];
			}
			if (deep < 0) { bag.escaped += 1; if (deep < bag.deepest) bag.deepest = deep; }
			if (deep >= gap) continue;
			let nx = fx + gap * mx, ny = fy + gap * my;
			nx = nx < edge ? edge : nx > top ? top : nx; ny = ny < edge ? edge : ny > top ? top : ny;
			if (spread) { const ax = nx - px, ay = ny - py; vx[p] += cux[p] * ax + cuy[p] * ay; vy[p] += cvx[p] * ax + cvy[p] * ay; }
			x[p] = nx; y[p] = ny;
			const share = length[k] > 0 ? along / length[k] : 0;
			const out = -((vx[p] - wx[k] - share * (wx[next] - wx[k])) * mx + (vy[p] - wy[k] - share * (wy[next] - wy[k])) * my);
			if (out > 0) { vx[p] += out * mx; vy[p] += out * my; }
			put += 1;
		}
		bag.put = put;
	}

	/**
	 * Keeps the liquid around the bag out of it: a particle within the membrane, or closer to it than
	 * `BAG_CLEAR`, is put that far outside, and what speed it had towards the membrane it shares with the
	 * membrane there, as two bodies do that meet and stay together: nothing is given to the pair or taken
	 * from it. (`keepIn` takes such speed from the bag's own liquid and gives it to nothing. Done to the
	 * liquid around, that sped up the liquid ahead of a moving bag at no cost to the bag: a floating bag
	 * went from wall to wall for as long as it was watched. Leaving the speed alone, a drop lying on the
	 * bag fell faster and faster where it lay; and a gap of half the rest distance kept the liquid astir.
	 * Ledger record 32.) It also takes the particles out of the films between the membrane and the wall.
	 * `spread` as in `keepIn`. Called with that liquid in hand.
	 */
	function keepAround(spread) {
		const { x, y, vx, vy, cux, cuy, cvx, cvy, density } = particles;
		const count = particles.n, n = bag.n, mass = bag.mass;
		const { type, bucketStart, bucketNode, dx, dy, length, wx, wy } = bag, bx = bag.x, by = bag.y;
		const gap = BAG_CLEAR, edge = 1e-6, top = SIZE - edge;
		// (Further than a cell from the cells the membrane passes there is no segment to find.)
		const a0 = bag.i0 - 1, a1 = bag.i1 + 1, b0 = bag.j0 - 1, b1 = bag.j1 + 1;
		// A gap between the membrane and a wall thinner than this is a film (see below); out of it a particle goes this far at a time.
		const thin = BAG_FILM * H, step = 0.25 * SPACING;
		let midX = 0, midY = 0;
		for (let k = 0; k < n; k += 1) { midX += bx[k]; midY += by[k]; }
		midX /= n; midY /= n;
		let pushed = 0;
		for (let p = 0; p < count; p += 1) {
			const px = x[p], py = y[p];
			let i = Math.floor(px * PER_H), j = Math.floor(py * PER_H);
			if (i > N - 1) i = N - 1;
			if (j > N - 1) j = N - 1;
			if (i < a0 || i > a1 || j < b0 || j > b1) continue;
			let best = Infinity, which = -1, along = 0;
			for (let oj = j > 0 ? j - 1 : 0; oj <= j + 1 && oj < N; oj += 1) {
				for (let oi = i > 0 ? i - 1 : 0; oi <= i + 1 && oi < N; oi += 1) {
					for (let e = bucketStart[oj * N + oi], end = bucketStart[oj * N + oi + 1]; e < end; e += 1) {
						const k = bucketNode[e], rx = px - bx[k], ry = py - by[k];
						let t = rx * dx[k] + ry * dy[k];
						if (t < 0) t = 0; else if (t > length[k]) t = length[k];
						const qx = rx - t * dx[k], qy = ry - t * dy[k], d2 = qx * qx + qy * qy;
						if (d2 < best) { best = d2; which = k; along = t; }
					}
				}
			}
			if (which < 0) {
				if (!type[j * N + i]) continue;
				// Deep within the bag: the nearest of all the segments.
				for (let k = 0; k < n; k += 1) {
					const rx = px - bx[k], ry = py - by[k];
					let t = rx * dx[k] + ry * dy[k];
					if (t < 0) t = 0; else if (t > length[k]) t = length[k];
					const qx = rx - t * dx[k], qy = ry - t * dy[k], d2 = qx * qx + qy * qy;
					if (d2 < best) { best = d2; which = k; along = t; }
				}
			}
			const k = which, next = k + 1 < n ? k + 1 : 0;
			// Where the membrane is nearest, the way outward from there, and how far outside the particle is (negative: within).
			let fx, fy, mx, my, clear;
			if (along > 0 && along < length[k]) {
				mx = dy[k]; my = -dx[k];
				clear = (px - bx[k]) * mx + (py - by[k]) * my;
				fx = bx[k] + along * dx[k]; fy = by[k] + along * dy[k];
			} else {
				// Nearest a node, where two segments meet: outward is between their two normals.
				const v = along > 0 ? next : k, before = v > 0 ? v - 1 : n - 1;
				let ox = dy[before] + dy[v], oy = -(dx[before] + dx[v]);
				const ol = Math.sqrt(ox * ox + oy * oy);
				if (ol > 0) { ox /= ol; oy /= ol; } else { ox = dy[v]; oy = -dx[v]; }
				const rx = px - bx[v], ry = py - by[v], away = Math.sqrt(best), beyond = rx * ox + ry * oy >= 0;
				clear = beyond ? away : -away;
				if (beyond && away > 1e-9) { mx = rx / away; my = ry / away; } else { mx = ox; my = oy; }
				fx = bx[v]; fy = by[v];
			}
			if (clear < 0) bag.entered += 1;
			// Between the membrane and a wall, where the two are closer than a film: the particle leaves the gap along the
			// wall, the way the gap opens (where the membrane lies along the wall: away from the bag's middle). Such a gap
			// is the pressure's business alone (`floodAround`). A particle in it is pushed through the membrane by its own
			// image in the wall whenever the particles are spread, and put back, and pushed again: under a bag that lay on
			// the floor that went on for good, and kept the liquid around astir (ledger record 32).
			let slideX = 0, slideY = 0;
			if (clear < thin) {
				const tx = mx > 1e-9 ? (SIZE - fx) / mx : mx < -1e-9 ? -fx / mx : Infinity, ty = my > 1e-9 ? (SIZE - fy) / my : my < -1e-9 ? -fy / my : Infinity;
				if (ty <= tx ? ty < thin : tx < thin) {
					if (ty <= tx) slideX = mx > 0.05 ? step : mx < -0.05 ? -step : px >= midX ? step : -step;
					else slideY = my > 0.05 ? step : my < -0.05 ? -step : py >= midY ? step : -step;
					bag.swept += 1;
				}
			}
			if (clear >= gap && slideX === 0 && slideY === 0) continue;
			let nx = (clear < gap ? fx + gap * mx : px) + slideX, ny = (clear < gap ? fy + gap * my : py) + slideY;
			nx = nx < edge ? edge : nx > top ? top : nx; ny = ny < edge ? edge : ny > top ? top : ny;
			if (spread) { const ax = nx - px, ay = ny - py; vx[p] += cux[p] * ax + cuy[p] * ay; vy[p] += cvx[p] * ax + cvy[p] * ay; }
			x[p] = nx; y[p] = ny;
			if (clear >= gap) continue;
			pushed += 1;
			// What speed the particle has towards the membrane the two share, as bodies that meet and stay together do:
			// the particle is slowed, and the two nodes of the segment are pushed along by what it loses.
			const share = length[k] > 0 ? along / length[k] : 0, rest = 1 - share;
			const into = -((vx[p] - rest * wx[k] - share * wx[next]) * mx + (vy[p] - rest * wy[k] - share * wy[next]) * my);
			if (into > 0) {
				const light = 1 / (density[p] * AREA), push = into / (light + (rest * rest + share * share) / mass);
				vx[p] += push * light * mx; vy[p] += push * light * my;
				wx[k] -= ((push * rest) / mass) * mx; wy[k] -= ((push * rest) / mass) * my;
				wx[next] -= ((push * share) / mass) * mx; wy[next] -= ((push * share) / mass) * my;
			}
		}
		bag.pushed = pushed;
	}

	/** The liquid around the bag goes back among the box's own particles, after those in hand (when the membrane is taken away, or a bag is put in anew). */
	function joinAround() {
		const others = outer.particles.n, mine = particles.n;
		if (others === 0) return;
		if (mine + others > CAPACITY) throw new Error(`${mine + others} particles do not fit the box (${CAPACITY} at most)`);
		for (const name of particleArrays) particles[name].set(outer.particles[name].subarray(0, others), mine);
		particles.n = mine + others; outer.particles.n = 0; exchanges += 1; moves += 1;
	}

	/** Takes the bag off the grids: the faces and cells are the outer wall's own again. */
	function liftBag() {
		if (!bag.on) return;
		wall.uOpen.set(wall.uOwn); wall.vOpen.set(wall.vOwn); wall.inside.set(wall.insideOwn); wall.room.set(wall.roomOwn);
		for (let k = 0; k < uFaces; k += 1) wall.uPerOpen[k] = wall.uOwn[k] > 0 ? 1 / wall.uOwn[k] : 0;
		for (let k = 0; k < vFaces; k += 1) wall.vPerOpen[k] = wall.vOwn[k] > 0 ? 1 / wall.vOwn[k] : 0;
		for (let c = 0; c < N * N; c += 1) cells.port[c] &= 3;
		bag.type.fill(0); bag.covered.fill(0); bag.bucketStart.fill(0);
		bag.pieces = 0; bag.passes = 0; bag.i1 = -1; bag.j1 = -1; bag.uShutCount = 0; bag.vShutCount = 0;
	}

	function clearBag() {
		bag.on = false; bag.n = 0; bag.pieces = 0; bag.passes = 0; bag.i0 = 0; bag.i1 = -1; bag.j0 = 0; bag.j1 = -1;
		bag.lost = 0; bag.put = 0; bag.escaped = 0; bag.deepest = 0; bag.scale = 0; bag.uShutCount = 0; bag.vShutCount = 0;
		bag.flow = 0; bag.up = 1; bag.down = 1; bag.laplace = 0; bag.spare = 1; bag.full = 1;
		bag.type.fill(0); bag.covered.fill(0); bag.sums.fill(0); bag.bucketStart.fill(0); bag.stuck.fill(0); bag.reach.fill(0); bag.mark.fill(0);
		bag.pressX.fill(0); bag.pressY.fill(0); bag.slid.fill(0); bag.friction = 0;
		bag.immersed = false; bag.entered = 0; bag.pushed = 0; bag.swept = 0; bag.flooded = 0; bag.seen.fill(0);
	}

	/**
	 * Takes the bag from what `bag.set` was given (see the handle): every particle in the box goes, and a
	 * round bag full of liquid is put in. With `immersed` (record 32) the liquid of the box stays, but for what
	 * lies where the bag is put: it is the liquid around the bag from then on, on its own arrays (`outer`).
	 */
	function setBag(spec) {
		// (Pipes are set after the bag and taken out before it: the ports of a bag's pipes lie in the bag.)
		if (ports.count > 0) throw new Error('take the pipes out before a bag is put in or taken out (pipes.set([]))');
		if (spec === null || spec === undefined || spec === false) { liftBag(); joinAround(); bag.on = false; bag.n = 0; bag.immersed = false; return; }
		if (wall.round) throw new Error('a bag stands in the box, not in the round wall (stage 1)');
		if (wheel.on) throw new Error('a bag and a wheel do not go together yet');
		const number = (value, otherwise) => (value === undefined || value === null ? otherwise : Number(value));
		const radius = Math.min(0.45 * SIZE, Math.max(3 * H, number(spec.radius, 0.03)));
		const clear = radius + BAG_SKIN + 1e-4;
		const cx = Math.min(SIZE - clear, Math.max(clear, number(spec.x, CENTRE))), cy = Math.min(SIZE - clear, Math.max(clear, number(spec.y, clear)));
		const spacing = Math.min(2 * H, Math.max(0.5 * SPACING, number(spec.spacing, 0.004)));
		const n = Math.min(MOST_NODES, Math.max(12, Math.round(number(spec.nodes, (2 * Math.PI * radius) / spacing))));
		const tension = Math.max(0, number(spec.tension, 10)), stiffness = Math.max(1e-3, number(spec.stiffness, 40)), sigma = Math.max(0.01, number(spec.mass, 1)), friction = Math.max(0, number(spec.friction, 0));
		if (!Number.isFinite(cx + cy + radius + spacing + tension + stiffness + sigma + friction)) throw new Error('a bag needs x, y and radius in metres, tension and stiffness in N/m, mass in kg/m^2 and a friction coefficient');
		// What the bag holds (record 32): the liquids named, heaviest lowest; unless one is named, every liquid of the simulation, as before.
		let content = null;
		if (spec.liquid !== undefined && spec.liquid !== null) {
			const wanted = [];
			for (const name of Array.isArray(spec.liquid) ? spec.liquid : [spec.liquid]) {
				if (!LIQUIDS[name]) throw new Error(`unknown liquid "${name}" for the bag`);
				if (!wanted.includes(name)) wanted.push(name);
			}
			if (kinds.length + wanted.filter((name) => !kinds.some((entry) => entry.name === name)).length > MOST_KINDS) throw new Error(`no more than ${MOST_KINDS} liquids in one box`);
			content = wanted.map((name) => {
				let index = kinds.findIndex((entry) => entry.name === name);
				if (index < 0) { kinds.push({ name, density: LIQUIDS[name].density, viscosity: (options.viscosity[name] ?? LIQUIDS[name].viscosity) * options.viscosityScale }); index = kinds.length - 1; }
				return index;
			});
			if (content.length === 0) content = null;
		}
		const immersed = Boolean(spec.immersed);
		liftBag();
		joinAround();
		// The liquid: two rings of particles along the membrane and a lattice within them, as in the round wall (`seedRound`).
		let seedValue = 0x2468ace1;
		const random = () => ((seedValue = (Math.imul(seedValue, 1664525) + 1013904223) >>> 0) / 4294967296 - 0.5) * 0.2;
		const px = [], py = [];
		const lattice2 = (radius - 2.1 * SPACING) ** 2;
		for (let row = Math.max(0, Math.floor((cy - radius) / SPACING)); row <= Math.min(FINE - 1, Math.floor((cy + radius) / SPACING)); row += 1) {
			for (let col = Math.max(0, Math.floor((cx - radius) / SPACING)); col <= Math.min(FINE - 1, Math.floor((cx + radius) / SPACING)); col += 1) {
				const ox = (col + 0.5) * SPACING - cx, oy = (row + 0.5) * SPACING - cy;
				if (ox * ox + oy * oy > lattice2) continue;
				px.push((col + 0.5 + random()) * SPACING); py.push((row + 0.5 + random()) * SPACING);
			}
		}
		for (const depth of [1.5, 0.5]) {
			const ring = radius - depth * SPACING, count = Math.round((2 * Math.PI * ring) / SPACING);
			for (let index = 0; index < count; index += 1) {
				const angle = (2 * Math.PI * (index + 0.5 * depth)) / count - 0.5 * Math.PI, along = random() * SPACING, inward = Math.abs(random()) * SPACING;
				px.push(cx + (ring - inward) * Math.cos(angle) - along * Math.sin(angle)); py.push(cy + (ring - inward) * Math.sin(angle) + along * Math.cos(angle));
			}
		}
		const count = px.length;
		if (count > CAPACITY) throw new Error(`${count} particles do not fit the box (${CAPACITY} at most)`);
		// With `immersed` the box's own liquid stays around the bag: its particles go to their own arrays, but for those where the bag is put.
		if (immersed) {
			const ring = Math.sqrt((2 * count * AREA) / (n * Math.sin((2 * Math.PI) / n))), keep2 = (ring + 0.5 * SPACING) ** 2, o = outer.particles;
			let kept = 0;
			for (let p = 0; p < particles.n; p += 1) {
				const ox = particles.x[p] - cx, oy = particles.y[p] - cy;
				if (ox * ox + oy * oy < keep2) continue;
				for (const name of particleArrays) o[name][kept] = particles[name][p];
				kept += 1;
			}
			o.n = kept;
		} else outer.particles.n = 0;
		const places = px.map((_, index) => index).sort((a, b) => Math.floor(py[a] / SPACING) - Math.floor(py[b] / SPACING) || px[a] - px[b]);
		const stable = (content ?? kinds.map((_, index) => index)).sort((a, b) => kinds[b].density - kinds[a].density);
		const rank = new Uint32Array(count);
		[...places].sort((a, b) => py[a] - py[b]).forEach((index, position) => { rank[index] = position; });
		const s = particles;
		for (let p = 0; p < count; p += 1) {
			const index = places[p];
			s.x[p] = px[index]; s.y[p] = py[index]; s.vx[p] = 0; s.vy[p] = 0; s.cux[p] = 0; s.cuy[p] = 0; s.cvx[p] = 0; s.cvy[p] = 0;
			s.kind[p] = stable[Math.min(stable.length - 1, Math.floor((rank[index] * stable.length) / count))];
			s.density[p] = kinds[s.kind[p]].density; s.viscosity[p] = kinds[s.kind[p]].viscosity;
		}
		s.n = count; exchanges += 1;
		// The membrane: a ring of nodes that encloses as much area as the particles stand for.
		const around = Math.sqrt((2 * count * AREA) / (n * Math.sin((2 * Math.PI) / n)));
		bag.n = n;
		for (let k = 0; k < n; k += 1) {
			const angle = (2 * Math.PI * k) / n;
			bag.x[k] = cx + around * Math.cos(angle); bag.y[k] = cy + around * Math.sin(angle); bag.wx[k] = 0; bag.wy[k] = 0; bag.stuck[k] = 0; bag.pressX[k] = 0; bag.pressY[k] = 0;
			bag.at[k] = 2 * (k < Math.ceil(n / 2) ? 2 * k : 2 * (n - 1 - k) + 1);
		}
		// It is laid stretched: at the pull asked for, a segment is `1 + tension / stiffness` times its rest length.
		const chord = 2 * around * Math.sin(Math.PI / n);
		bag.rest = chord / (1 + tension / stiffness); bag.stiffness = stiffness; bag.sigma = sigma; bag.mass = sigma * bag.rest; bag.friction = friction;
		bag.lost = 0; bag.put = 0; bag.escaped = 0; bag.deepest = 0;
		bag.flow = 0; bag.up = 1; bag.down = 1; bag.laplace = 0; bag.spare = 1; bag.full = 1; bag.middleX = cx; bag.middleY = cy;
		bag.immersed = immersed; bag.entered = 0; bag.pushed = 0; bag.swept = 0; bag.flooded = 0; moves += 1;
		bag.on = true;
		stretchBag();
	}

	/** The bag as it is, for the handle's `bag.read`. */
	function readBag() {
		if (!bag.on) return null;
		const { n, x, y, wx, wy, length, tension, type, stuck, pressX, pressY } = bag;
		let area = 0, around = 0, pull = 0, least = Infinity, most = -Infinity, fastest = 0, held = 0, borne = 0, leant = 0;
		for (let k = 0; k < n; k += 1) {
			const next = k + 1 < n ? k + 1 : 0;
			area += x[k] * y[next] - x[next] * y[k]; around += length[k]; pull += tension[k];
			if (tension[k] < least) least = tension[k];
			if (tension[k] > most) most = tension[k];
			const v2 = wx[k] * wx[k] + wy[k] * wy[k];
			if (v2 > fastest) fastest = v2;
			if ((stuck[k] & 3) !== 0) held += 1;
			borne += pressY[k]; leant += pressX[k];
		}
		let sum = 0, low = Infinity, high = -Infinity, count = 0;
		for (let c = 0; c < N * N; c += 1) { if (!type[c]) continue; const p = cells.p[c]; sum += p; count += 1; if (p < low) low = p; if (p > high) high = p; }
		// With liquid around (record 32): the pressure within less the pressure without, as the pieces of the membrane feel it on average.
		let jump = null;
		if (bag.immersed && bag.pieces > 0) {
			const { pieces, pieceCell, pieceOut, pieceA, pieceB } = bag, heldIn = cells.held, heldOut = outer.cells.held, pOut = outer.cells.p;
			let total = 0, along = 0;
			for (let s = 0; s < pieces; s += 1) { const c = pieceCell[s], o = pieceOut[s], share = pieceA[s] + pieceB[s]; total += share * ((heldIn[c] ? cells.p[c] : 0) - (o >= 0 && heldOut[o] ? pOut[o] : 0)); along += share; }
			jump = along > 0 ? total / along : null;
		}
		return {
			nodes: n, x: Array.from(x.subarray(0, n)), y: Array.from(y.subarray(0, n)), wx: Array.from(wx.subarray(0, n)), wy: Array.from(wy.subarray(0, n)),
			area: 0.5 * area, liquid: particles.n * AREA, around, rest: n * bag.rest, stiffness: bag.stiffness, mass: bag.sigma,
			// The friction's coefficient, and how hard the floor and the ceiling (`borne`) and the walls to the sides (`leant`) pushed the nodes they held in the last step, N per metre of depth.
			friction: bag.friction, borne, leant,
			// Whether liquid lies around the bag, how many particles that liquid has, the pressure within less the pressure without along the membrane, and counters for checks (see `bag`).
			immersed: bag.immersed, outside: outer.particles.n, jump, entered: bag.entered, pushed: bag.pushed, swept: bag.swept, flooded: bag.flooded,
			tension: { mean: pull / n, least, most }, speed: Math.sqrt(fastest), held,
			cells: count, pressure: count > 0 ? { mean: sum / count, least: low, most: high } : null,
			pieces: bag.pieces, lost: bag.lost, put: bag.put, escaped: bag.escaped, deepest: bag.deepest,
			// For the pipes that end in the bag: the middle of the membrane (as of the last step with such a pipe), the area per
			// second they asked for in the last step (into the bag positive), and how freely liquid may be let in and drawn out.
			middle: { x: bag.middleX, y: bag.middleY }, flow: bag.flow, up: bag.up, down: bag.down, laplace: bag.laplace,
			// With liquid around the bag: how much room the box still has for more liquid in the bag (1 plenty, 0 none; `up` is no more than this).
			spare: bag.spare,
			// How freely the membrane itself lets liquid in (what a pump that takes its liquid from around the bag goes by: it adds none to the box).
			full: bag.full
		};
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
	 *   A pipe may end in a bag (record 30): a port that says `bag: true` sits at the middle of the membrane
	 * and moves with it. Let out there, liquid makes the bag swell; drawn in there, it lets the bag shrink
	 * (the bag's area follows its particles, see `bagAhead`). The particles let out take the liquid's
	 * velocity where they are put, not a jet's: the bag is not pushed about by its own filling. A pipe
	 * with no other port is a tank: `content` says what it holds to begin with, and it gives or takes
	 * until it is empty or the bag will not give or take more (BAG_SLACK). `push` is the pressure (Pa) up
	 * to which the pump still fills a bag: against the last quarter of it the flow thins out, so a bag of
	 * stiff rubber takes little. While a bag stands in the air every port lies in it: there is no liquid outside.
	 *   With liquid around the bag (record 34) the other ports lie in that liquid, and a pipe may have its ends on
	 * either side of the membrane: an inlet in the liquid around and an outlet in the bag fill the bag with what
	 * is around it, the other way round the bag is emptied into the box, and a pipe with both ends outside is a
	 * pump as in a box without a bag. What limits a tank limits these too: the bag takes no more than its membrane
	 * and the pump's `push` allow, and gives none once it is about to go slack; the pump then slows to what passes.
	 * A port of the liquid around takes the cells that lie at least half outside the membrane. One the bag has
	 * come to lie over has none: it rests until the bag has moved on (`resting` in what `pipes.read` gives).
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
		spread: new Float64Array(MOST_PORTS), open: new Float64Array(MOST_PORTS), turn: new Int32Array(MOST_PORTS),
		/** Whether the port lies in the bag, at the middle of the membrane (see above). */
		bag: new Uint8Array(MOST_PORTS)
	};
	/** A shower lets the liquid out no faster than this (m/s), however small the share of its mouth that is open: faster drops cost steps. */
	const SHOWER_FASTEST = 1.5;
	/** The share of a cell that has to lie outside a bag's membrane for a port of the liquid around to take it (record 34). */
	const PORT_ROOM = 0.5;
	const coprime = (a, b) => { while (b > 0) { const rest = a % b; a = b; b = rest; } return a === 1; };
	const pipes = {
		count: 0,
		flow: new Float64Array(MOST_PIPES), capacity: new Float64Array(MOST_PIPES), inlets: new Uint8Array(MOST_PIPES), outlets: new Uint8Array(MOST_PIPES),
		/** The pressure up to which the pump fills a bag (Pa); 0 for any. */
		push: new Float64Array(MOST_PIPES),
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
		// Before anything is changed: where the ports may lie, and what the pipes are to hold.
		const loads = list.map((entry) => {
			for (const port of [...(entry.inlets ?? []), ...(entry.outlets ?? [])]) {
				if (port.bag && !bag.on) throw new Error('a port in the bag needs a bag in the box');
				if (!port.bag && bag.on && !bag.immersed) throw new Error('with a bag in the air, a pipe ends in the bag ({ bag: true }): there is no liquid outside it');
			}
			if (entry.content === undefined || entry.content === null) return null;
			const load = Array.from(entry.content, (liquid) => (typeof liquid === 'number' ? liquid : kinds.findIndex((kind) => kind.name === liquid)));
			if (load.length > CAPACITY || load.some((kind) => !(Number.isInteger(kind) && kind >= 0 && kind < kinds.length))) throw new Error(`a pipe's content is a list of at most ${CAPACITY} of the simulation's liquids`);
			return load;
		});
		for (let pipe = list.length; pipe < pipes.count; pipe += 1) { pipes.lost += pipes.length[pipe]; pipes.length[pipe] = 0; pipes.head[pipe] = 0; }
		const before = { owed: Array.from(ports.owed), inlet: Array.from(ports.inlet), pipe: Array.from(ports.pipe), count: ports.count };
		let count = 0;
		list.forEach((entry, pipe) => {
			const inlets = entry.inlets ?? [], outlets = entry.outlets ?? [];
			pipes.flow[pipe] = Math.max(0, Number(entry.flow) || 0);
			pipes.capacity[pipe] = Math.max(0, Number(entry.capacity) || 0);
			pipes.push[pipe] = Math.max(0, Number(entry.push) || 0);
			pipes.inlets[pipe] = inlets.length; pipes.outlets[pipe] = outlets.length;
			// What the pipe is said to hold replaces what it held; a pipe that is not told keeps it.
			if (loads[pipe]) {
				pipes.lost += pipe < pipes.count ? pipes.length[pipe] : 0;
				pipes.head[pipe] = 0; pipes.length[pipe] = loads[pipe].length;
				pipes.queue.set(loads[pipe], pipe * CAPACITY);
			}
			for (const [inlet, group] of [[1, inlets], [0, outlets]]) {
				for (const port of group) {
					if (count >= MOST_PORTS) throw new Error(`at most ${MOST_PORTS} ports`);
					ports.bag[count] = port.bag ? 1 : 0;
					ports.x[count] = port.bag ? bag.middleX : Math.min(SIZE, Math.max(0, Number(port.x)));
					ports.y[count] = port.bag ? bag.middleY : Math.min(SIZE, Math.max(0, Number(port.y)));
					ports.radius[count] = Math.min(6 * H, Math.max(0.5 * SPACING, Number(port.radius)));
					if (!Number.isFinite(ports.x[count] + ports.y[count] + ports.radius[count])) throw new Error(port.bag ? 'a port in the bag needs a radius in metres' : 'a port needs x, y and radius in metres');
					ports.inlet[count] = inlet; ports.pipe[count] = pipe;
					ports.spread[count] = inlet ? 0 : Math.min(4, Math.max(0, Number(port.spread) || 0));
					ports.open[count] = inlet ? 1 : Math.min(1, Math.max(0.05, Number(port.open ?? 1) || 1));
					// A port that stays what and where in the list it was keeps what it had yet to pass.
					ports.owed[count] = count < before.count && before.inlet[count] === inlet && before.pipe[count] === pipe ? before.owed[count] : 0;
					count += 1;
				}
			}
		});
		for (let m = count; m < MOST_PORTS; m += 1) { ports.owed[m] = 0; ports.asked[m] = 0; ports.bag[m] = 0; }
		ports.count = count; pipes.count = list.length;
		bag.flow = 0;
		layPorts();
	}

	/** The cells each port's disc covers (the cell of its centre at the least), and where suction is allowed. */
	function layPorts() {
		// With liquid around a bag (record 34) a port that is not the bag's lies in that liquid: its cells and its marks
		// are that liquid's, as the membrane was last laid over it (`shapeAround`).
		const around = bag.on && bag.immersed, markAround = outer.cells.port, insideAround = outer.inside, roomAround = outer.room;
		const mark = around ? home.cells.port : cells.port, own = bag.type;
		// (What the bag has marked as its cells stays: see `shapeBag`.)
		for (let c = 0; c < N * N; c += 1) mark[c] &= 4;
		if (around) markAround.fill(0);
		for (let m = 0; m < ports.count; m += 1) {
			const px = ports.x[m], py = ports.y[m], radius = ports.radius[m], reach = radius + 1.5 * H, active = pipes.flow[ports.pipe[m]] > 0;
			const outside = around && !ports.bag[m], marks = outside ? markAround : mark;
			const home = Math.min(N - 1, Math.floor(py * PER_H)) * N + Math.min(N - 1, Math.floor(px * PER_H));
			let count = 0;
			for (let j = Math.max(0, Math.floor((py - reach) * PER_H)); j <= Math.min(N - 1, Math.floor((py + reach) * PER_H)); j += 1) {
				for (let i = Math.max(0, Math.floor((px - reach) * PER_H)); i <= Math.min(N - 1, Math.floor((px + reach) * PER_H)); i += 1) {
					const c = j * N + i, away = Math.hypot((i + 0.5) * H - px, (j + 0.5) * H - py);
					// (The outer wall's own cells: a wheel that lies over the port now will have turned on by the next step.
					// For a port in the bag, the bag's cells as it lies in this step.
					// For a port in the liquid around a bag, the cells of that liquid that lie at least half outside the membrane.)
					if (ports.bag[m] ? !own[c] : outside ? !(insideAround[c] && roomAround[c] >= PORT_ROOM) : !wall.insideOwn[c]) continue;
					if ((away <= radius || c === home) && count < PORT_CELLS) { ports.cells[m * PORT_CELLS + count] = c; count += 1; if (active) marks[c] |= 1; }
					if (active && ports.inlet[m] && away <= reach) marks[c] |= 2;
				}
			}
			ports.cellCount[m] = count;
		}
	}

	/** What the ports ask of the pressure in this step: added to the right-hand side that `project` has made. */
	function askPorts(dt) {
		// (With liquid around a bag, each port asks the liquid it lies in: the bag's own, or the one around it. Record 34.)
		const around = bag.on && bag.immersed;
		for (let m = 0; m < ports.count; m += 1) {
			ports.asked[m] = 0;
			const pipe = ports.pipe[m], flow = pipes.flow[pipe], count = ports.cellCount[m];
			if (!(flow > 0) || count === 0) continue;
			if (around) use(ports.bag[m] ? 0 : 1);
			const { fluid, rhs } = cells;
			const { uOpen, vOpen } = wall;
			let rate;
			if (ports.inlet[m]) {
				// (Out of a bag no faster than its membrane allows: see BAG_SLACK.)
				rate = (-flow / pipes.inlets[pipe]) * (ports.bag[m] ? bag.down : 1);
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
				// Into a bag no faster than the bag takes it, and thinning out as the pressure the membrane puts on the
				// liquid comes within a quarter of what the pump pushes against.
				// (A tank adds liquid to the box and has to find room there; a pipe that takes its liquid in the box does not: record 34.)
				const push = pipes.push[pipe], gives = pipes.inlets[pipe] === 0 ? bag.up : bag.full, lets = !ports.bag[m] ? 1 : push > 0 ? Math.min(gives, Math.max(0, (push - bag.laplace) / (0.25 * push))) : gives;
				const share = (flow * lets) / pipes.outlets[pipe], ready = Math.max(0, pipes.length[pipe] * AREA - pipes.capacity[pipe]) / pipes.outlets[pipe];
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
			if (ports.bag[m]) bag.flow += ports.asked[m];
		}
		if (around) use(0);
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
		// In the box, the nearest to the centre go first. In a bag, any within the disc, each as likely as
		// the next: the cells of the disc are asked to converge all alike, and taking the nearest left a
		// hole at the hose's end that the liquid view showed as a bubble, a third of the disc across at 20 cm^2/s.
		const any = ports.bag[m] === 1;
		for (let k = 0; k < wanted; k += 1) {
			let nearest = k;
			if (any) { jitter = (Math.imul(jitter, 1664525) + 1013904223) >>> 0; nearest = k + (jitter >>> 8) % (found - k); }
			else for (let q = k + 1; q < found; q += 1) if (pick.distance[q] < pick.distance[nearest]) nearest = q;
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
		const spread = ports.spread[m], open = ports.open[m], shower = (spread > 0 || open < 1) && pull > 1e-9 && ports.bag[m] === 0;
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
		// (In the bag: inside the membrane, no closer to it than the particles are kept: see `keepIn`.)
		const inBag = ports.bag[m] === 1, skin = 0.5 * options.separation * SPACING + 1e-5;
		// (In the liquid around a bag: outside the membrane by as much.)
		const beside = bag.on && bag.immersed && !inBag;
		const inside = (sx, sy) => (inBag ? depthInBag(sx, sy) >= skin : (wall.round ? (sx - CENTRE) ** 2 + (sy - CENTRE) ** 2 <= rim2 : sx >= 0.5 * SPACING && sx <= SIZE - 0.5 * SPACING && sy >= 0.5 * SPACING && sy <= SIZE - 0.5 * SPACING) && !(wheel.on && atWheel(sx, sy)) && !(beside && depthInBag(sx, sy) > -skin));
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
			} else if (inBag) {
				// The liquid's velocity at the place: the room was made by the pressure, and a jet would push the bag about.
				sample(U.value, N + 1, N, 0, 0.5, sx, sy); s.vx[p] = out[0];
				sample(V.value, N, N + 1, 0.5, 0, sx, sy); s.vy[p] = out[0];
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
	function mixture(px, py) {
		if (px < 0 || px > SIZE || py < 0 || py > SIZE) return 0;
		const fineFill = fine.fill, fineMass = fine.mass;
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
		// With liquid around a bag (record 32) its cells follow in the list, each with its own neighbours: the
		// two liquids are tied only through the membrane (`bagTimes`). Their places are kept `base` further on.
		const own = count, both = bag.immersed, base = N * N;
		if (both) {
			const heldOut = outer.cells.held;
			for (let sum = 0; sum <= 2 * N - 2; sum += 1) {
				for (let i = sum < N ? 0 : sum - N + 1, last = sum < N ? sum : N - 1; i <= last; i += 1) {
					const c = (sum - i) * N + i;
					if (heldOut[c]) { slot[base + c] = count; list[count] = base + c; count += 1; }
				}
			}
		}
		for (let m = 0; m < own; m += 1) {
			const c = list[m], i = c % N, j = (c - i) / N;
			const w = i > 0 && held[c - 1], e = i < N - 1 && held[c + 1], s = j > 0 && held[c - N], n = j < N - 1 && held[c + N];
			west[m] = w ? slot[c - 1] : count; kw[m] = w ? uk[j * (N + 1) + i] : 0;
			east[m] = e ? slot[c + 1] : count; ke[m] = e ? uk[j * (N + 1) + i + 1] : 0;
			south[m] = s ? slot[c - N] : count; ks[m] = s ? vk[j * N + i] : 0;
			north[m] = n ? slot[c + N] : count; kn[m] = n ? vk[(j + 1) * N + i] : 0;
			dg[m] = diagonal[c]; b[m] = rhs[c]; x[m] = p[c];
		}
		if (both) {
			const { held: heldOut, p: pOut, rhs: rhsOut, diagonal: diagonalOut } = outer.cells, ukOut = outer.U.k, vkOut = outer.V.k;
			for (let m = own; m < count; m += 1) {
				const c = list[m] - base, i = c % N, j = (c - i) / N;
				const w = i > 0 && heldOut[c - 1], e = i < N - 1 && heldOut[c + 1], s = j > 0 && heldOut[c - N], n = j < N - 1 && heldOut[c + N];
				west[m] = w ? slot[base + c - 1] : count; kw[m] = w ? ukOut[j * (N + 1) + i] : 0;
				east[m] = e ? slot[base + c + 1] : count; ke[m] = e ? ukOut[j * (N + 1) + i + 1] : 0;
				south[m] = s ? slot[base + c - N] : count; ks[m] = s ? vkOut[j * N + i] : 0;
				north[m] = n ? slot[base + c + N] : count; kn[m] = n ? vkOut[(j + 1) * N + i] : 0;
				dg[m] = diagonalOut[c]; b[m] = rhsOut[c]; x[m] = pOut[c];
			}
		}
		ke[count] = 0; kn[count] = 0; factor[count] = 0; x[count] = 0; z[count] = 0; d[count] = 0;
		// A bag adds `dt h^2 D W D^T` to the system (see `bag`): the places in the list of the cells its pieces count for.
		const bagged = bag.on && bag.pieces > 0;
		if (bagged) { const { pieces, pieceCell, pieceSlot } = bag; for (let s = 0; s < pieces; s += 1) { const c = pieceCell[s]; pieceSlot[s] = held[c] ? slot[c] : count; } }
		if (bagged && both) { const { pieces, pieceOut, pieceOutSlot } = bag, heldOut = outer.cells.held; for (let s = 0; s < pieces; s += 1) { const c = pieceOut[s]; pieceOutSlot[s] = c >= 0 && heldOut[c] ? slot[base + c] : count; } }
		// A free wheel adds `pull s s^T` to the system (see `wheel`): the places in the list of the cells it sweeps.
		const pull = wheel.pull, sweptSlot = wheel.slots, sweptBy = wheel.sweeps;
		let swept = 0;
		if (pull > 0) {
			const sweep = wheel.s;
			for (let j = wheel.j0; j <= wheel.j1; j += 1) for (let i = wheel.i0; i <= wheel.i1; i += 1) { const c = j * N + i; if (held[c] && sweep[c] !== 0) { sweptSlot[swept] = slot[c]; sweptBy[swept] = sweep[c]; swept += 1; } }
		}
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
		if (swept > 0) {
			let turning = 0;
			for (let e = 0; e < swept; e += 1) turning += sweptBy[e] * x[sweptSlot[e]];
			turning *= pull;
			for (let e = 0; e < swept; e += 1) r[sweptSlot[e]] -= sweptBy[e] * turning;
			norm = 0;
			for (let m = 0; m < count; m += 1) norm += r[m] * r[m];
		}
		if (bagged) { bagTimes(x, r, -1); norm = 0; for (let m = 0; m < count; m += 1) norm += r[m] * r[m]; }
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
				if (swept > 0) {
					let turning = 0;
					for (let e = 0; e < swept; e += 1) turning += sweptBy[e] * d[sweptSlot[e]];
					turning *= pull;
					for (let e = 0; e < swept; e += 1) { const m = sweptSlot[e], more = sweptBy[e] * turning; q[m] += more; dq += d[m] * more; }
				}
				if (bagged) dq += bagTimes(d, q, 1);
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
		for (let m = 0; m < own; m += 1) p[list[m]] = x[m];
		if (both) { const pOut = outer.cells.p; for (let m = own; m < count; m += 1) pOut[list[m] - base] = x[m]; }
		if (swept > 0) {
			let turning = 0;
			for (let e = 0; e < swept; e += 1) turning += sweptBy[e] * x[sweptSlot[e]];
			wheel.lift = pull * turning;
		} else wheel.lift = 0;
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
		// (A free wheel has changed its speed by `lift` since the right-hand side was made: what it sweeps out of a cell has changed with it.)
		const lift = wheel.pull > 0 ? wheel.lift : 0, sweep = wheel.s;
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
				if (lift !== 0) squeeze += sweep[c] * lift;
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
				held[c] = fluid[c] && !(loose[c] && !options.tension && (port[c] & 6) === 0) ? 1 : 0;
				if (!fluid[c]) { rhs[c] = 0; p[c] = 0; loose[c] = 0; continue; }
				if (!held[c]) p[c] = 0;
				diagonal[c] = U.k[j * (N + 1) + i] + U.k[j * (N + 1) + i + 1] + V.k[j * N + i] + V.k[(j + 1) * N + i];
				// Next to air means across a face that is open: a cell beyond the wall is not air.
				const surface = (i > 0 && uOpen[j * (N + 1) + i] > 0 && !fluid[c - 1]) || (i < N - 1 && uOpen[j * (N + 1) + i + 1] > 0 && !fluid[c + 1]) || (j > 0 && vOpen[j * N + i] > 0 && !fluid[c - N]) || (j < N - 1 && vOpen[(j + 1) * N + i] > 0 && !fluid[c + N]);
				const divergence = (uOpen[j * (N + 1) + i + 1] * U.value[j * (N + 1) + i + 1] - uOpen[j * (N + 1) + i] * U.value[j * (N + 1) + i] + vOpen[(j + 1) * N + i] * V.value[(j + 1) * N + i] - vOpen[j * N + i] * V.value[j * N + i]) / H;
				// Where the particles have drifted denser or thinner than seeded, ask for a little divergence,
				// at a rate that does not depend on the step. Cells next to air are partly filled by nature,
				// so they are only ever asked to expand.
				// Where a port takes liquid in or lets it out, the port says how much (see `askPorts`). In a bag the
				// cells of a port ask for their filling all the same: taking particles out at a set rate while the
				// liquid closes in at a rate that goes with how many are left empties the place (a hole at the
				// hose's end, a third as dense as the liquid at 20 cm^2/s), and nothing else brings them back.
				const drift = (port[c] & 5) === 1 ? 0 : Math.max(surface ? 0 : -0.5, Math.min(0.5, fill[c] - 1));
				// (In a cell that the wall cuts, of the part of it that is open.)
				rhs[c] = -divergence + (options.volumeSeconds > 0 ? (drift / options.volumeSeconds) * wall.room[c] : 0);
			}
		}
		bag.flow = 0;
		if (ports.count > 0) askPorts(dt);
		if (wheel.on) {
			// What the wheel sweeps out of each cell, at the speed it would have if the liquid did not push it;
			// how the liquid's push changes that speed is part of the system (see `solve`).
			const slowed = 1 + dt * wheel.friction, sweep = wheel.s;
			wheel.ahead = wheel.free ? wheel.speed / slowed : wheel.held;
			wheel.pull = wheel.free ? (dt * H * H) / (wheel.inertia * slowed) : 0;
			for (let j = wheel.j0; j <= wheel.j1; j += 1) for (let i = wheel.i0; i <= wheel.i1; i += 1) { const c = j * N + i; if (fluid[c]) rhs[c] -= wheel.ahead * sweep[c]; }
		}
		if (bag.on) bagAhead(dt, false);
		const before = stats.iterations;
		if (!options.tension) takeBack();
		// While it is still being decided which cells pull, a rough solve is enough to see them; the
		// last solve, with the cells settled, is the accurate one.
		const rough = options.tension || options.releaseRounds === 0 || !(options.probeTolerance > options.tolerance) ? options.tolerance : options.probeTolerance;
		let residual = solve(rough);
		for (let round = 0; round < options.releaseRounds && !options.tension; round += 1) {
			let changed = 0;
			for (let c = 0; c < N * N; c += 1) {
				if (held[c] && p[c] < -1 && (port[c] & 6) === 0) { held[c] = 0; p[c] = 0; changed += 1; }
			}
			changed += takeBack();
			if (changed === 0) break;
			residual = solve(rough);
		}
		if (residual > options.tolerance) residual = solve(options.tolerance);
		if (bag.on) {
			// The nodes' velocities with this pressure; and once more, with the nodes that would pass the wall held to arrive on it
			// and with the friction reckoned anew for the nodes that slid much faster than it was reckoned for.
			bagAfter();
			for (let round = 0; round < 3 && bagArrivals(dt) + bagSlips() > 0; round += 1) { bagAhead(dt, true); residual = solve(options.tolerance); bagAfter(); }
		}
		if (options.releaseRounds < 3 && !options.tension) {
			for (let c = 0; c < N * N; c += 1) if (held[c] && p[c] < -1 && (port[c] & 6) === 0) held[c] = 0;
		}
		for (let c = 0; c < N * N; c += 1) {
			if (!fluid[c]) continue;
			if (!options.tension && p[c] < 0 && (port[c] & 6) === 0) p[c] = 0;
			loose[c] = held[c] ? 0 : 1;
			stats.released += loose[c];
		}
		if (wheel.on) {
			// The pressure's torque on the wheel, with the pressures the liquid is about to be moved by, and the speed that leaves the wheel.
			const sweep = wheel.s;
			let sum = 0;
			for (let j = wheel.j0; j <= wheel.j1; j += 1) for (let i = wheel.i0; i <= wheel.i1; i += 1) { const c = j * N + i; if (fluid[c]) sum += sweep[c] * p[c]; }
			wheel.torque = H * H * sum;
			wheel.speed = wheel.ahead + wheel.pull * sum;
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
		const fineFill = fine.fill, fineMass = fine.mass;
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
		const fineFill = fine.fill, fineMass = fine.mass;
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
		// (Which liquid's arrays the job is for: the one in hand on the thread that simulates.)
		use(job[J_LAYER]);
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

	/**
	 * With liquid around a bag (record 32) the pressure is solved for both liquids at once (`projectBoth`).
	 * The three functions below are `project` cut into the parts that are done for one liquid at a time, the
	 * one in hand: its pressure equation before anything pushes from outside; letting go of the cells that
	 * pull; and what is left to do once the pressure is known.
	 */
	function pressureOf(dt) {
		const { fill, fluid, held, loose, p, rhs, diagonal, port } = cells;
		const sharp = options.surface === 'sharp';
		const { uOpen, vOpen } = wall;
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
				held[c] = fluid[c] && !(loose[c] && !options.tension && (port[c] & 6) === 0) ? 1 : 0;
				if (!fluid[c]) { rhs[c] = 0; p[c] = 0; loose[c] = 0; continue; }
				if (!held[c]) p[c] = 0;
				diagonal[c] = U.k[j * (N + 1) + i] + U.k[j * (N + 1) + i + 1] + V.k[j * N + i] + V.k[(j + 1) * N + i];
				const surface = (i > 0 && uOpen[j * (N + 1) + i] > 0 && !fluid[c - 1]) || (i < N - 1 && uOpen[j * (N + 1) + i + 1] > 0 && !fluid[c + 1]) || (j > 0 && vOpen[j * N + i] > 0 && !fluid[c - N]) || (j < N - 1 && vOpen[(j + 1) * N + i] > 0 && !fluid[c + N]);
				const divergence = (uOpen[j * (N + 1) + i + 1] * U.value[j * (N + 1) + i + 1] - uOpen[j * (N + 1) + i] * U.value[j * (N + 1) + i] + vOpen[(j + 1) * N + i] * V.value[(j + 1) * N + i] - vOpen[j * N + i] * V.value[j * N + i]) / H;
				const drift = (port[c] & 5) === 1 ? 0 : Math.max(surface ? 0 : -0.5, Math.min(0.5, fill[c] - 1));
				rhs[c] = -divergence + (options.volumeSeconds > 0 ? (drift / options.volumeSeconds) * wall.room[c] : 0);
			}
		}
	}

	/** Lets go of the cells of the liquid in hand that pull (see `project`), and returns how many they were. */
	function letGo() {
		const { held, p, port } = cells;
		let changed = 0;
		for (let c = 0; c < N * N; c += 1) if (held[c] && p[c] < -1 && (port[c] & 6) === 0) { held[c] = 0; p[c] = 0; changed += 1; }
		return changed;
	}

	/** Once the pressure is known: no pull is left in the liquid in hand, and its faces take the pressure's push. */
	function pressureDone() {
		const { fluid, held, loose, p, port } = cells, { uPerOpen, vPerOpen } = wall;
		if (options.releaseRounds < 3 && !options.tension) {
			for (let c = 0; c < N * N; c += 1) if (held[c] && p[c] < -1 && (port[c] & 6) === 0) held[c] = 0;
		}
		for (let c = 0; c < N * N; c += 1) {
			if (!fluid[c]) continue;
			if (!options.tension && p[c] < 0 && (port[c] & 6) === 0) p[c] = 0;
			loose[c] = held[c] ? 0 : 1;
			stats.released += loose[c];
		}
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
	 * `project` for a bag with liquid around it: the pressure of the bag's liquid, the pressure of the liquid
	 * around and the membrane's movement in one solve. A piece of the membrane is pushed by the pressure
	 * within less the pressure without, and what it sweeps out of a cell of the one liquid it sweeps into
	 * a cell of the other (see `bagAhead`, `bagTimes`, `bagAfter`). Solved one after the other, with the
	 * pressure of the last step on the far side, a bag as heavy as the liquid it pushes aside cannot be
	 * kept steady at any length of step.
	 */
	function projectBoth(dt) {
		for (let which = 1; which >= 0; which -= 1) { use(which); pressureOf(dt); }
		bag.flow = 0;
		if (ports.count > 0) askPorts(dt);
		wetNodes();
		bagAhead(dt, false);
		const before = stats.iterations;
		if (!options.tension) { use(1); takeBack(); use(0); takeBack(); }
		const rough = options.tension || options.releaseRounds === 0 || !(options.probeTolerance > options.tolerance) ? options.tolerance : options.probeTolerance;
		let residual = solve(rough);
		for (let round = 0; round < options.releaseRounds && !options.tension; round += 1) {
			let changed = 0;
			for (let which = 1; which >= 0; which -= 1) { use(which); changed += letGo(); changed += takeBack(); }
			if (changed === 0) break;
			residual = solve(rough);
		}
		if (residual > options.tolerance) residual = solve(options.tolerance);
		bagAfter();
		for (let round = 0; round < 3 && bagArrivals(dt) + bagSlips() > 0; round += 1) { bagAhead(dt, true); residual = solve(options.tolerance); bagAfter(); }
		for (let which = 1; which >= 0; which -= 1) { use(which); pressureDone(); }
		stats.maxIterations = Math.max(stats.maxIterations, stats.iterations - before);
		stats.worstResidual = Math.max(stats.worstResidual, residual);
		if (residual > options.tolerance) stats.unconverged += 1;
	}

	/**
	 * `step` for a bag with liquid around it (record 32): everything that `step` does for one liquid is done
	 * for the liquid around the bag on its own grids (1) and for the bag's liquid on the box's own (0), the
	 * membrane is laid over both, and the pressure is solved for both at once. It ends with the box's own
	 * arrays in hand.
	 */
	function stepBoth(dt, gx, gy) {
		let mark = performance.now(), now = mark;
		const several = kinds.length > 1 && options.driftSeconds > 0, sharp = options.surface === 'sharp';
		const helped = memory !== null && Atomics.load(ctl, ACTIVE) > 0;
		for (let which = 1; which >= 0; which -= 1) {
			use(which);
			for (const grid of [U, V]) { grid.value.fill(0); grid.mass.fill(0); grid.volume.fill(0); grid.rate.fill(0); }
			cells.fill.fill(0); cells.mass.fill(0); cells.viscosity.fill(0); cells.count.fill(0); cells.fluid.fill(0);
			if (several) { fine.fill.fill(0); fine.mass.fill(0); cells.kinds.fill(0); }
			job[J_N] = particles.n; job[J_LAYER] = which; job[J_SEVERAL] = several ? 1 : 0; job[J_DT] = dt; job[J_GX] = gx; job[J_GY] = gy;
			job[J_DRIFT] = options.driftSeconds; job[J_REACH] = options.driftReach; job[J_AFFINE] = options.affine; job[J_ROUND] = 0;
			if (helped) together(1, PARTS);
			else if (options.pieces) for (let part = 0; part < PARTS; part += 1) piece(1, part);
			else scatter();
		}
		shapeBag(); fillInBag();
		if (ports.count > 0) portsInBag();
		shapeAround(); fillAround();
		if (ports.count > 0) layPorts();
		now = performance.now(); spent.transfer += now - mark; mark = now;
		for (let which = 1; which >= 0; which -= 1) {
			use(which);
			if (several) {
				const cellKinds = cells.kinds, mixed = cells.mixed, across = cells.kindsAcross;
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
			for (let c = 0; c < N * N; c += 1) {
				cells.density[c] = cells.fill[c] > 0 ? cells.mass[c] / cells.fill[c] : LIQUIDS.water.density;
				const f = Math.min(1, cells.fill[c]);
				cells.distance[c] = f <= 0.5 ? 1 - Math.sqrt(2 * f) : Math.sqrt(2 * (1 - f)) - 1;
				cells.fluid[c] = (sharp ? cells.distance[c] < 0 : cells.count[c] > 0) && wall.inside[c] !== 0 ? 1 : 0;
			}
			if (which === 0) bagCells();
			else floodAround();
			const uValue = U.value, uMass = U.mass, uVolume = U.volume, vValue = V.value, vMass = V.mass, vVolume = V.volume;
			for (let k = 0; k < uValue.length; k += 1) uValue[k] = uVolume[k] > 0 ? uValue[k] / uMass[k] + dt * gx : 0;
			for (let k = 0; k < vValue.length; k += 1) vValue[k] = vVolume[k] > 0 ? vValue[k] / vMass[k] + dt * gy : 0;
			// (As with a bag in the air, the faces of the box's walls are set after the viscosity.)
			stats.viscousStages += applyViscosity(dt);
			walls();
		}
		now = performance.now(); spent.viscosity += now - mark; mark = now;
		projectBoth(dt);
		for (let which = 1; which >= 0; which -= 1) {
			use(which);
			extend(U);
			nearBag(U);
			extend(V);
			nearBag(V);
			walls();
			slideAlongBag();
		}
		now = performance.now(); spent.pressure += now - mark; mark = now;
		for (let which = 1; which >= 0; which -= 1) {
			use(which);
			job[J_N] = particles.n; job[J_LAYER] = which;
			if (helped) together(2, STRETCHES);
			else if (options.pieces) for (let stretch = 0; stretch < STRETCHES; stretch += 1) piece(2, stretch);
			else gather(0, particles.n);
		}
		moveBag(dt); keepIn(false);
		use(1); keepAround(false); use(0);
		job[J_N] = particles.n; job[J_LAYER] = 0;
		if (ports.count > 0) {
			// (Each port takes from, and gives to, the liquid it lies in: record 34.)
			for (let m = 0; m < ports.count; m += 1) if (ports.inlet[m] && pipes.flow[ports.pipe[m]] > 0) { use(ports.bag[m] ? 0 : 1); takeIn(m, dt); }
			for (let m = 0; m < ports.count; m += 1) if (!ports.inlet[m] && pipes.flow[ports.pipe[m]] > 0) { use(ports.bag[m] ? 0 : 1); letOut(m, gx, gy); }
			use(0);
		}
		moves += 1;
		now = performance.now(); spent.advect += now - mark; mark = now;
		stats.steps += 1;
	}

	function step(dt, gx, gy) {
		if (bag.immersed) { stepBoth(dt, gx, gy); return; }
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
		if (wheel.on) { shapeWheel(); if (wheel.thin) forgetBehind(n); fillAtWheel(); }
		if (bag.on) { shapeBag(); fillInBag(); if (ports.count > 0) portsInBag(); }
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
		if (bag.on) bagCells();
		for (let k = 0; k < uValue.length; k += 1) uValue[k] = uVolume[k] > 0 ? uValue[k] / uMass[k] + dt * gx : 0;
		for (let k = 0; k < vValue.length; k += 1) vValue[k] = vVolume[k] > 0 ? vValue[k] / vMass[k] + dt * gy : 0;
		// The round wall is not the grid's edge. Its faces are left alone until the pressure has been
		// solved: set to zero only where the circle touches the edge, they pulled on a viscous liquid
		// there and nowhere else along the wall, which kept syrup at rest turning.
		// (Not with a bag: the floor's faces, at zero beside faces that carry gravity's pull of this step, sheared a viscous
		// liquid that lies on the floor as a blob, and syrup in a bag at rest kept turning at 12 mm/s. They are set after the viscosity.)
		if (!wall.round && !bag.on) walls();
		now = performance.now(); spent.transfer += now - mark; mark = now;
		stats.viscousStages += applyViscosity(dt);
		if (!wall.round) walls();
		now = performance.now(); spent.viscosity += now - mark; mark = now;
		project(dt);
		extend(U);
		if (bag.on) nearBag(U);
		extend(V);
		if (bag.on) nearBag(V);
		if (wall.round) slideAlongWall();
		else walls();
		if (wheel.on) slideAlongWheel();
		if (bag.on) slideAlongBag();
		now = performance.now(); spent.pressure += now - mark; mark = now;
		if (wheel.on) { wheel.wasX.set(particles.x.subarray(0, n)); wheel.wasY.set(particles.y.subarray(0, n)); }
		if (helped) together(2, STRETCHES);
		else if (options.pieces) for (let stretch = 0; stretch < STRETCHES; stretch += 1) piece(2, stretch);
		else gather(0, n);
		if (wheel.on) { const cos = wheel.cos, sin = wheel.sin; turnWheel(dt); keepOut(dt, cos, sin, 0); }
		if (bag.on) { moveBag(dt); keepIn(false); }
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
		job[J_N] = n; job[J_REST] = options.separation; job[J_STRENGTH] = options.separationStrength; job[J_ROUND] = wall.round ? 1 : 0; job[J_LAYER] = inHand;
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
			if (bag.immersed) { const ox = outer.particles.vx, oy = outer.particles.vy; for (let p = 0, others = outer.particles.n; p < others; p += 1) { const v2 = ox[p] * ox[p] + oy[p] * oy[p]; checksum += v2; if (v2 > fastest) fastest = v2; } }
			if (!Number.isFinite(checksum)) throw new Error(`failed at t=${time.toFixed(4)}: a velocity is not finite`);
			// The tips of the wheel's paddles count as the particles do: neither moves further in a step than the pressure's reach.
			let quickest = Math.sqrt(fastest);
			if (wheel.on) { const tip = Math.abs(wheel.speed) * wheel.outer; if (tip > quickest) quickest = tip; }
			if (bag.on) { const node = bagSpeed(); if (node > quickest) quickest = node; }
			let dt = Math.min(remaining, MACRO / options.stepsAtLeast, (options.courant * H) / Math.max(quickest + Math.hypot(gx, gy) * MACRO, 1e-9));
			// (A bag takes the steps it needs whatever `stepsAtMost` says. The cells its membrane cuts are laid out
			// once for a step and its pull is carried through the step by a linear estimate; both hold only while
			// nothing moves further in a step than `courant` allows. Made to take the rest of an update in one go,
			// a bag shaken hard lost a twelfth of its area and, once, its numbers: record 29.)
			if (remaining - dt < 1e-9 || (options.stepsAtMost > 0 && !bag.on && steps >= options.stepsAtMost - 1)) dt = remaining;
			// (With a bag, a last bit of the update shorter than a tenth of this step is taken along: on its own it costs a whole step.)
			else if (bag.on && remaining - dt < 0.1 * dt) dt = remaining;
			step(dt, gx, gy);
			remaining -= dt; time += dt; steps += 1;
			if (steps > 5000) throw new Error(`failed at t=${time.toFixed(4)} (${steps} steps in one update)`);
		}
		updates += 1;
		if (options.separation > 0 && updates % options.separationEvery === 0) { const before = performance.now(); if (wheel.on) { wheel.wasX.set(particles.x.subarray(0, particles.n)); wheel.wasY.set(particles.y.subarray(0, particles.n)); } separate(); if (wheel.on) keepOut(0, wheel.cos, wheel.sin, 1); if (bag.on) keepIn(true); spent.separate += performance.now() - before; }
		if (bag.immersed && options.separation > 0 && updates % options.separationEvery === 0) { const before = performance.now(); use(1); separate(); keepAround(true); use(0); job[J_LAYER] = 0; spent.separate += performance.now() - before; }
		moves += 1;
		return steps;
	}

	/** Every array of the box, to wipe when a simulation starts. */
	const arrays = [U, V, cells, system, corners, fine, pairs, particles, outer.U, outer.V, outer.cells, outer.fine, outer.particles, outer].flatMap((group) => Object.values(group).filter((value) => ArrayBuffer.isView(value)));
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
		use(0); outer.particles.n = 0; moves += 1;
		// Nothing of the simulation before is left: a start gives the same particles, bit for bit, as the first.
		for (const array of arrays) array.fill(0);
		for (const key of Object.keys(stats)) stats[key] = 0;
		for (const key of Object.keys(spent)) spent[key] = 0;
		time = 0; updates = 0;
		shapeWall();
		clearWheel();
		clearBag();
		for (const group of [ports, pipes]) for (const value of Object.values(group)) if (ArrayBuffer.isView(value)) value.fill(0);
		ports.count = 0; pipes.count = 0; pipes.lost = 0; jitter = 0x13579bdf; exchanges = 0;
		seed();
		// The particles as arrays of their number: made anew, when they are next read, after a pipe has changed that number.
		const names = Object.keys(particles).filter((name) => ArrayBuffer.isView(particles[name]));
		let views = null, viewed = -1;
		// With liquid around a bag (record 32) the handle shows the two liquids as one: the bag's particles first, then
		// those of the liquid around it. Each array is copied when it is next read after a particle has moved.
		const joined = {}, joinedAt = {}, shown = {};
		const view = (name) => {
			const others = outer.particles.n;
			if (others > 0) {
				const mine = particles.n;
				if (joinedAt[name] !== moves) {
					joined[name] ??= new particles[name].constructor(CAPACITY);
					joined[name].set(particles[name].subarray(0, mine)); joined[name].set(outer.particles[name].subarray(0, others), mine);
					joinedAt[name] = moves;
				}
				if (shown[name]?.length !== mine + others) shown[name] = joined[name].subarray(0, mine + others);
				return shown[name];
			}
			if (viewed !== particles.n) { viewed = particles.n; views = Object.fromEntries(names.map((key) => [key, particles[key].subarray(0, viewed)])); }
			return views[name];
		};
		const state = {
			get n() { return particles.n + outer.particles.n; },
			/** How many of them, the last ones, are the liquid around a bag. */
			get around() { return outer.particles.n; },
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
			inner: { U, V, cells, wall, wheel, bag, outer },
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
				for (let p = 0; p < outer.particles.n; p += 1) if (outer.particles.kind[p] === index) outer.particles.viscosity[p] = kinds[index].viscosity;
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
			 *   With a bag in the box (record 30) a port is `{ bag: true, radius }`: it sits at the middle of the
			 * bag and moves with it. A pipe may say `content` (the liquids it holds to begin with, by name, in the
			 * order they leave; this replaces what it held) and `push` (the pressure in Pa up to which its pump
			 * fills a bag; any, unless said). A pipe with one port in the bag and no other is a tank: as an outlet
			 * the port fills the bag from it, as an inlet it empties the bag into it.
			 *   With liquid around the bag (record 34) the ports that do not say `bag` lie in that liquid, so a pipe
			 * may pump the liquid around into the bag, the bag's liquid out to the box, or the liquid around from
			 * one place to another. Beside a bag in the air there is nothing to pump: there every port is the bag's.
			 */
			pipes: {
				set(list) { live(); setPipes(list); },
				read() {
					live();
					return {
						lost: pipes.lost,
						pipes: Array.from({ length: pipes.count }, (_, pipe) => ({ flow: pipes.flow[pipe], capacity: pipes.capacity[pipe], push: pipes.push[pipe], held: pipes.length[pipe] })),
						ports: Array.from({ length: ports.count }, (_, m) => ({
							inlet: ports.inlet[m] === 1, pipe: ports.pipe[m], bag: ports.bag[m] === 1, x: ports.x[m], y: ports.y[m], radius: ports.radius[m], spread: ports.spread[m], open: ports.open[m],
							// Whether the port has no cell to work on: a bag lies over it (record 34), or it lies outside the wall.
							resting: ports.cellCount[m] === 0,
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
			/**
			 * The waterwheel (see `wheel` in `build`). `set({ x, y, radius, hub, paddles, thickness, drive, speed,
			 * density, friction })` puts one in the box or changes the one there, which keeps how it stands and
			 * turns; `set(null)` takes it out. Lengths are in metres (y up): the axle, the paddles' length from
			 * it (15 to 60 mm), the hub's radius, and the paddles' thickness (2.5 to 20 mm, 8 mm if none is
			 * given; under 7.5 mm they are laid on the grid as thin paddles, see `wheel` in `build`). `paddles` is
			 * 2, 3, 4, 5, 6, 8, 10 or 12. `drive` is 'free' (the liquid turns the wheel; `density` in kg/m^3 gives
			 * its inertia, `friction` in 1/s the rate at which its bearing slows it in the air, and `load` in N s
			 * per metre of depth a braking torque per unit of speed on top of that) or 'motor' (it turns at
			 * `speed` rad/s, counter-clockwise positive). `direction: [x, y]` points its first paddle and `spin`
			 * gives a free wheel a speed, both at once. `read()` gives the wheel as it is: where its first paddle
			 * points (`cos`, `sin`), its speed, the angle turned so far, and the last step's torque on it per
			 * metre of depth, from the pressure (`torque`) and from the particles it stopped (`struck`); `friction`
			 * there is the bearing's whole rate, `load` included.
			 */
			wheel: {
				set(spec) { live(); setWheel(spec); },
				read() {
					live();
					if (!wheel.on) return null;
					return {
						x: wheel.x, y: wheel.y, radius: wheel.radius, hub: wheel.hub, paddles: wheel.count, thickness: 2 * wheel.half,
						drive: wheel.free ? 'free' : 'motor', cos: wheel.cos, sin: wheel.sin, speed: wheel.speed, turned: wheel.turned,
						torque: wheel.torque, struck: wheel.struck, inertia: wheel.inertia, density: wheel.density, friction: wheel.friction, load: wheel.load
					};
				}
			},
			/**
			 * A rubber bag (see `bag` in `build`; ledger record 28, stage 1: a closed bag in the air). `set({ x, y,
			 * radius, tension, stiffness, mass, spacing, friction })` takes every particle out of the box and puts
			 * a round bag full of liquid in (the simulation's liquids, layered by weight): its centre and radius in
			 * metres (y up), the pull along the membrane as it is laid (N/m, 10 unless said), the pull per unit of
			 * stretch (N/m, 40), the membrane's mass (kg/m^2, 1), the distance between its nodes (m, 0.004; or
			 * their number as `nodes`) and the coefficient of its friction on the outer wall (none unless said;
			 * record 31). `set(null)` takes the membrane away and leaves the liquid. `read()` gives the bag as it
			 * is: the nodes, the area within the membrane and the area the particles stand for, the membrane's
			 * length and rest length, its pull, the pressure in the bag's cells, how hard the wall pushes the nodes
			 * it holds (`borne` by the floor and the ceiling, `leant` on the walls to the sides) and counters for checks.
			 * A bag does not go together with the round wall or a wheel yet. Pipes are set after the bag and taken
			 * out before it, and end in the bag (see `pipes`): `read()` also gives the middle of the membrane, where
			 * their ports sit, and how freely liquid may be let in (`up`) and drawn out (`down`).
			 *   With `immersed: true` (record 32) the liquid of the box stays around the bag, but for what lies where
			 * the bag is put, and `liquid` names what the bag holds (one of the liquids the prototype knows, or
			 * several; unless said, the simulation's own). The two liquids then meet through the membrane.
			 * `state` shows the bag's particles first and those around it after them (`state.around` of them),
			 * and `read()` also gives `immersed`, `outside` (the particles around), `jump` (the pressure within
			 * less the pressure without, along the membrane) and more counters for checks: how often a particle
			 * around was found within the membrane and put back (`entered`), how many were held at the membrane
			 * in the last step (`pushed`), how often one was taken out of a film between the bag and a wall
			 * (`swept`), and how many cells of such films counted as liquid in the last step (`flooded`).
			 * `diagnostics()` then measures the bag's own liquid alone. Pipes other than the bag's tank, the
			 * wheel and the round wall do not go together with it.
			 */
			bag: {
				set(spec) { live(); setBag(spec); },
				read() { live(); return readBag(); }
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
