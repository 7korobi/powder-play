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
// Since record 90 the left and the right wall of the box may be one seam (`ring`): what leaves to the right comes in from the
// left, and a tilted box holds a river. See `ring` in `build`.
// Since record 91 blocks, a wheel and pipes go in such a box. They know nothing of the seam: the grid's seam goes where
// they are not (`placeRing`), so that they pass any place of the box.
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
const MOST_PIPES = 6;
const MOST_PORTS = 10;
const PORT_CELLS = 192;
const MOST_KINDS = 6;
const INVERTED_TILT = 0.005;
/** The round wall (`shape: 'circle'`): the largest circle that fits in the box. */
const CENTRE = 0.5 * SIZE;
const RADIUS = 0.5 * SIZE;
const LIQUIDS = {
	// (`expansion`: by how much of its density a liquid gets lighter per kelvin; `boil` and `vapour`: at how many
	// degrees Celsius it turns into which gas. Records 38 and 39.)
	// (Record 82, `tough`: how hard a lump of it is to break, against a lump of ice. Its grains are jolted apart at `lumpBreak` times this;
	// a kind without it counts 1. Oil that holds together gives like wax, a lump of syrup is hard candy, a clod of sand crumbles.)
	// (Record 89, `emulsifies`: with soap in the water or the syrup beside it, it stays mixed in them. See `SOAP_FULL`.)
	oil: { density: 800, viscosity: 0.4, expansion: 0.0007, tough: 2, emulsifies: true },
	// (`latent`: the heat a particle at its boiling point takes to become vapour, as the kelvin it would warm the
	// liquid by. Water's own: 2,260 kJ/kg over 4.19 kJ/kg K. Record 40.)
	// (`wisp`: with an atmosphere, the small particle its vapour goes on as where there is too little for a body of gas. Record 45.)
	// (Record 79, with `freezing`. `freeze` and `solid`: at how many degrees it freezes, and into grains of what; `fusion`: the heat a
	// particle at its freezing point gives to become solid, as the kelvin it would cool the liquid by. Water: 334 kJ/kg over 4.18.)
	// (Record 81, with `paneFriction`. `rubs`: the liquid rubs on the panes before and behind it. Water alone: the model gives it no
	// viscosity of its own, and oil and syrup come to rest by theirs.)
	water: { density: 998.2, viscosity: 0, expansion: 0.0003, boil: 100, vapour: 'steam', latent: 540, wisp: 'steamWisp', dissolves: true, freeze: 0, solid: 'ice', fusion: 80, rubs: true },
	syrup: { density: 1400, viscosity: 15, expansion: 0.0004, boil: 105, vapour: 'syrupSteam', latent: 540, wisp: 'syrupSteamWisp', dissolves: true, tough: 1.5 },
	// (`grains`: a kind that can come to rest. Wet sand as it lies in a bed: grains of 2,650 kg/m^3 with water between them. Record 70.)
	sand: { density: 1800, viscosity: 0, grains: true, tough: 0.5 },
	// (Record 77: grains as light as ice. Bound into a lump they float as a solid. Record 79: `melt`, the liquid they are again when
	// they have their heat of fusion back.)
	ice: { density: 917, viscosity: 0, grains: true, melt: 'water' },
	// Gases (record 37): particles like a liquid's, a tenth as dense as water. Lighter still costs steps and buys nothing to see.
	air: { density: 100, viscosity: 0, gas: true },
	// (`liquid`: what the gas turns back into when it cools. Each liquid that boils has a vapour of its own, so that
	// what has boiled comes back as the liquid it was and the amounts of the liquids stay. Oil does not boil. Record 39.)
	// (`size`: a particle of the vapour takes so many times the room of the liquid particle it was, and is as many
	// times less dense, so it weighs what the liquid particle weighed. Record 40.)
	steam: { density: 998.2 / 4, viscosity: 0, gas: true, liquid: 'water', size: 4 },
	syrupSteam: { density: 1400 / 4, viscosity: 0, gas: true, liquid: 'syrup', size: 4 },
	// (Record 45, with an atmosphere. A wisp: the vapour that fills one particle's area at the atmosphere's pressure, a
	// `gasParticle`-th of the particle of the liquid `of` it stands for. It moves as a particle of air does and holds no
	// heat of its own: the latent heat it stands for is given to the liquid when it turns back.)
	steamWisp: { density: 100, viscosity: 0, gas: true, of: 'water' },
	syrupSteamWisp: { density: 100, viscosity: 0, gas: true, of: 'syrup' }
};
/** The least `tough` a kind has (record 82): no lump breaks at a jolt under `lumpBreak` times this. */
const LEAST_TOUGH = Math.min(1, ...Object.values(LIQUIDS).map((liquid) => liquid.tough ?? 1));
/**
 * What a particle can carry besides its warmth (record 59): an amount from 0 to 1 that moves with the particle and
 * evens out with the particles around it, in the liquids that dissolve it (`dissolves`). A box carries none until one
 * is put in (`solutes.set`, or a pipe's `paint`); until then none of it runs and the box computes what it did, bit for bit.
 *   cyan, magenta, yellow: dyes, as paints that take light away. acid, base: they cancel where they meet, and give heat.
 *   sugar: makes the liquid heavier and thicker. glowA, glowB: two liquids that shine where they meet.
 *   soap (record 89): keeps oil mixed in the liquid that holds it. Liquids that do not dissolve in one another come apart, once they
 * have been stirred, by the slip (`driftSeconds`): a particle heavier than what lies over and under it sinks through it, a lighter one
 * rises. Where oil and a liquid with soap in it lie in one cell, the slip is the less the more soap there is, and with SOAP_FULL of
 * a measure, none: the two stay as mixed as they were stirred, an emulsion. What the grid can see still moves as its weight has it:
 * a blob of oil some cells wide rises through soapy water. Gases and grains slip as they did.
 */
const SOLUTES = ['cyan', 'magenta', 'yellow', 'acid', 'base', 'sugar', 'glowA', 'glowB', 'soap'];
/** (Record 89.) The place of soap among them, and how much of a measure of it in a cell's liquid ends the slip there (the page shows it by the same number). */
const SOAP = SOLUTES.indexOf('soap');
export const SOAP_FULL = 0.02;
const MOST_SOLUTES = SOLUTES.length;
const SOLUTE_FIELDS = SOLUTES.map((_, q) => `solute${q}`);
/** What a whole measure of sugar does: by how much heavier, and (at its fourth power) by how many Pa s thicker. */
const SUGAR_DENSE = 0.4;
const SUGAR_THICK = 15;
/** Heat (record 38): how many points warm or cool the box, how cold and how hot a liquid can get (degrees Celsius), and the heat of a gas particle next to a liquid's. */
const MOST_HEATERS = 4;
const COLDEST = 0;
/** With `freezing` (record 79): how cold a point makes a liquid that freezes, and its solid (degrees Celsius). */
const FROZEN_COLDEST = -40;
const HOTTEST = 150;
const GAS_HEAT = 0.1;
/**
 * A vapour in open space (record 40): it rises at SKY_RISE (m/s), reaching that speed in about SKY_SETTLE (s), and
 * gives its heat away at SKY_COOLS (K/s) on the way and at LID_COOLS under the lid. With BOX_FULL of the box taken
 * by liquid and vapour together nothing more boils: the box is closed, and has to keep room for both to move in.
 */
const SKY_RISE = 0.25;
const SKY_SETTLE = 0.05;
const SKY_COOLS = 100;
const LID_COOLS = 3000;
const BOX_FULL = 0.9;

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
		 * true: what the correction of the volume asks does no work that feeds a swing of the liquid (record 83; `calmAsks`).
		 * The correction answers 0.05 s late; where a surface swings through the cells, the late answer comes in step with
		 * the swing's own pressure and gives the swing back what it loses, which is how a box of water alone swayed by a
		 * millimetre for ever (record 22-2). With this the sway dies without any friction, within a minute.
		 */
		volumeCalm: false,
		/**
		 * true: one bag with liquid around it is stepped by the step of several bags (`stepBags`, record 85) and not by its own (`stepBoth`).
		 * The two give the same bits, with pipes too (record 86); this is here for the checks to say so. (Several bags are always
		 * stepped by theirs, and so is one bag with blocks beside it.)
		 */
		bagsJoint: false,
		/**
		 * The box is a thin tank, and a liquid that `rubs` loses its speed against the panes before and behind it at this rate
		 * (1/s; record 81). 0: no pane is there, and the box computes what it did before, bit for bit. Water in this model has no
		 * viscosity, and nothing else took its motion away: a box of water alone that had been shaken was still moving at 60 to
		 * 90 mm/s half a minute later, and the correction of the volume (`volumeSeconds`) then kept a sway of 1 mm for ever
		 * (record 22-2). At 0.5 the shaken box is at 15 mm/s after ten seconds, at 5 after fifteen and at rest after thirty,
		 * and the sway is gone in thirty. A layer that swings at 2 Hz between panes 10 mm apart rubs at about 0.5 per second:
		 * twice the root of (viscosity x angular frequency / 2), over the gap.
		 */
		paneFriction: 0,
		/**
		 * (Record 90.) With `paneFriction`: the viscosity (Pa s) at which the panes rub a liquid twice as hard as they rub water. A liquid
		 * then rubs at paneFriction x (1 + its viscosity / this): at 0.4, oil twice as hard as water and syrup 38.5 times. Grains and
		 * gases do not rub. 0: water alone rubs, as before, bit for bit. In a box with walls a thick liquid came to rest by its
		 * viscosity (oil slowly: a block of it let go was still swaying at 89 mm/s after six seconds; at 0.4 it is at 3). In a box
		 * whose walls are one seam (`ring`) nothing held it at all: tilted, oil and syrup ran faster without end.
		 */
		paneViscosity: 0,
		/**
		 * (Record 90.) `ring`: the left and the right wall of the box are one seam. What leaves the box to the right comes in from the
		 * left, and the pressure passes with it: a tilted box holds a river. For liquids, and since record 91 for blocks, a wheel
		 * and pipes with them (see `ring` in `build`).
		 * `ringShift`: what comes in from the right wall lies this much higher on the left (m); it need be no whole number of cells.
		 * `ringRides`: with no shift, the grid goes along the box at the liquid's mean speed, and the river lies still on it. The
		 * particles' places along the box are then the grid's: the handle's `ring.offset` says how far the grid has gone.
		 * (Record 91: it rides only while nothing is fixed to the box and no block lies by the floor or the lid. And with things in
		 * the box the grid is turned along the box now and then, riding or not. The places of things that the handle gives and takes
		 * (blocks, joints, the wheel, ports, a finger, a drop of colour) are the box's; only the particles' `state` and `inner`
		 * are the grid's: in the box they lie `ring.offset` further along.)
		 */
		ring: false,
		ringShift: 0,
		ringRides: false,
		/**
		 * 'sharp': the zero pressure of the air is applied where the surface is inside a cell, read off the
		 * smoothed filling (ghost fluid method). 'cells': every cell holding a particle is liquid and the air's
		 * pressure sits at the centre of the next cell, the first version; small waves then run 35% slow.
		 */
		surface: 'sharp',
		/**
		 * With 'sharp': the nearest to a cell's middle that the surface is taken to lie, as a share of the cell (record 81).
		 * A cell that has just become liquid has the surface at its middle; held 0.1 cells off, the air's pressure sat half a
		 * millimetre too high there, and every cell that changed sides pushed its neighbours by some millimetres a second. Water
		 * at rest whose surface lay in the middle of a row of cells stirred at 3 mm/s for ever (at 0.4 where it lay between two
		 * rows); at 0.000001 it lies still, and the pressure takes fewer iterations (2 to 4 a step for 10).
		 * Cells of sand keep 0.1 whatever is set here: with less a heap's surface does not come to rest.
		 */
		surfaceLeast: 0.1,
		/**
		 * true brings back the behaviour of ledger record 14: a wall face alone also sets the velocity of the
		 * faces beside it, which froze single drops on walls and in corners.
		 */
		wallsHoldDrops: false,
		/** Multiplies every liquid's viscosity (the lab's viscosity setting). */
		viscosityScale: 1,
		/**
		 * true: the pull of the step is reckoned together with the viscosity, not before it (record 83). As it was (false)
		 * gravity's g x dt is on the faces when the viscosity runs, and where a thick liquid is held by a wall (syrup under
		 * the lid of a box that was turned over: the wall's face is at zero, and the liquid resists being stretched away
		 * from it) the stiff stress takes the whole of the pull back within the step: the liquid stood still where it should
		 * creep at the speed at which the stress balances the pull. 15 particles of syrup of 1,280 hung at the lid for
		 * ever, at 0.1 mm/s. With this the stages of the viscosity carry the pull as a rate, and the creep comes out.
		 */
		viscosityWithPull: false,
		/** Dynamic viscosity overrides in Pa s, e.g. {"water": 0.1}. */
		viscosity: {},
		/**
		 * Slip speed of a drop the grid cannot see, per unit of relative density and gravity: 0.05 s lets a
		 * lone oil drop rise through water at about 10 cm/s. 0 turns the slip off.
		 */
		driftSeconds: 0.05,
		/** How far along gravity the slip looks to either side, in particle spacings. */
		driftReach: 1.5,
		/**
		 * Air (record 37). With it an inlet draws air through the share of its disc that lies in open space.
		 * (Air that comes to lie under open space leaves the box either way; a bag keeps the air it holds.)
		 */
		air: false,
		/**
		 * Heat (record 38; see `heat` in `build`). `ambient`: the temperature the box starts at and, with `cooling`,
		 * drifts back to (degrees Celsius). `expansion`: a factor on how much lighter the liquids get when warm (1: as
		 * the table of liquids says). `conduction`: how fast heat passes between particles (m^2/s; water's own
		 * 1.4e-7 would show nothing within minutes at this size). `cooling`: the time in seconds by which everything
		 * drifts back to `ambient`; 0 keeps the heat in the box.
		 * `walls` (record 50): the box itself is at `ambient`, and what touches it goes back to that temperature. The speed
		 * (m/s) at which heat crosses between the liquid and the box's own walls, floor and lid, and between the liquid's
		 * surface and the air outside where the box is open to it. A gas goes towards the walls it touches as it goes
		 * towards the liquid along it, by this speed over WALLS_EVEN; and a gas that the walls or a cold point have cooled
		 * holds no more vapour than its temperature lets it: the rest turns back into liquid there. 0: the box passes no
		 * heat, as before (only the vapour that turns back under the wall above takes heat out of it).
		 */
		ambient: 20,
		expansion: 1,
		conduction: 1e-5,
		cooling: 0,
		walls: 0,
		/** Heat through a bag's membrane (record 66; see `passMembrane`): the speed in m/s at which it crosses. 0: the membrane passes none, as before. */
		membraneHeat: 0,
		/**
		 * Record 66, each off as before. `steamEscapes`: in a box that is not sealed, vapour that has reached the open air
		 * (without an atmosphere: the wall above) leaves and does not come back, so the box loses the liquid it was.
		 * `lowBoil`: with an atmosphere, the boiling point follows the pressure itself, so that under a thinner air water
		 * boils cooler; otherwise it is 100 degrees at whatever atmosphere is chosen. `gasHeat`: what a sealed body of gas
		 * takes from the liquid to warm the liquid loses (and the other way round), and the gas of a sealed box warms as
		 * the liquid squeezes it.
		 */
		steamEscapes: false,
		lowBoil: false,
		gasHeat: false,
		/** Boiling (record 39): a liquid that reaches its boiling point turns into its vapour, particle by particle. */
		boiling: true,
		/** How much of a liquid's own latent heat a particle takes to boil (record 40): 1 is the liquid's own; less boils sooner and harder. */
		latent: 1,
		/**
		 * Freezing (record 79; off, and the box computes what it did). A liquid that has a solid (water: ice) turns into a
		 * grain of it, particle by particle, when it has given its heat of fusion at its freezing point, and a grain is
		 * liquid again when it has that heat back. Grains that lie together hold together as lumps (see `bound`): a lump
		 * takes in the grains that freeze against it and lets go the ones that melt (see `tendIce`). A point cools what
		 * freezes down to FROZEN_COLDEST. Not with the round wall, a bag or an atmosphere, as sand: nothing
		 * freezes there.
		 */
		freezing: false,
		/**
		 * Lumps break when they are knocked (record 80; 0: never, and nothing is counted). When a lump's speed changes by
		 * more than this in one step (m/s), blocks that are held together come apart where the step had to carry the most,
		 * and a lump by itself parts in two, along the way of the knock; at two or three times the value they break at more
		 * places (see `breakLumps`). Measured: a lump that floats at rest is knocked by 0.01 m/s, one in a box that is
		 * shaken at 0.5 g by up to 0.5, one that falls 140 mm onto a wall by 1.1 to 1.6.
		 *   The value is for a lump of ice, or of water that holds together. Other kinds break at this times their `tough`
		 * (record 82): sand at half, syrup at one and a half times, oil at twice.
		 */
		lumpBreak: 0,
		/**
		 * After the particles were spread, one closer to a block or a lump than half the rest distance is pushed off it (as
		 * off the wheel). `false` leaves it where it is (record 81): the push moves liquid without moving the block, and a
		 * block that floats low (ice) was never left alone by the water it shed and took on again; the first layer of
		 * particles then lies some tenths of a millimetre closer to a side.
		 */
		solidsSkin: true,
		/** The share of the slip (`driftSeconds`) a gas gets: a bubble too small for the grid rises at 0.05 s x g x this. */
		gasRise: 0.5,
		/**
		 * Gas with a pressure (records 42 to 45; see `bodies` in `build`). `atmosphere`: the pressure of the air outside
		 * the box, and of the air the box starts with, in pascal (101325 is the real one). 0 leaves the air what it has
		 * been: nothing, at pressure zero wherever there is no liquid. `sealed`: the box lets no air in or out; otherwise
		 * the air that touches the box's upper wall is the air outside. `gasSeconds`: the time within which a body's
		 * pressure is brought to what its amount gives at the area it has. With an atmosphere the liquid can pull.
		 * `gasParticle`: how many particles' areas of gas, at the atmosphere's pressure, one of the large particles of a
		 * body of gas holds (its puffs; 142 is what a particle of water makes as steam, in two dimensions). With an
		 * atmosphere a particle that boils becomes that much gas (record 45; see `steam` in `build`), and is a particle
		 * again when that much has turned back; the boiling point follows the pressure of the box's gas (100 degrees
		 * for water at the atmosphere's, 121 at twice that).
		 * Not with a bag in the box (the step is then what it was). With blocks (record 87): `read().pressed` of the bodies is
		 * the gas that blocks have pressed out of bodies they left no room (see SOLID_GAS_ROOM); it goes on with the crumbs.
		 * `airBubble` (record 49): the air a pipe lets out under liquid leaves as bubbles, bodies of gas like any other.
		 * An outlet gathers so many particles' areas of air (at the atmosphere's pressure) and then starts a bubble with
		 * them; while a body of gas lies at its mouth the air goes straight into that. 0: the air leaves as particles of
		 * air in the liquid, as it did before (record 44), which neither shrink under pressure nor grow when warmed.
		 */
		atmosphere: 0,
		sealed: false,
		/**
		 * Grains (record 70; see `grains` in `build`). `grainFriction`: the shear a cell of sand holds, as a share of the pressure on its
		 * grains; `grainWall`: the same for the sand's rub on the box's walls; `grainCohesion`: a shear it holds whatever the
		 * pressure (Pa; damp sand); `grainShare`: a cell is sand when this much of what fills it is grains; `grainStiffness`: how
		 * fast the stress grows against what shearing is left (1: the finest shearing the grid can show is gone in one round);
		 * `grainRounds`: how many times in an update's time. `grainSliver`: while there is sand, a last bit of an update
		 * shorter than a tenth of the step is taken along with that step (record 73; see `update`); `false` is the
		 * solver of record 72 and before, where a slide of sand that reached the far wall could be thrown to the lid.
		 */
		grainFriction: 0.6,
		grainWall: 0.5,
		grainCohesion: 0,
		grainShare: 0.5,
		grainStiffness: 1,
		grainRounds: 8,
		grainSliver: true,
		gasSeconds: 0.05,
		gasParticle: 142,
		airBubble: 64,
		/** Round places in the liquid that start empty (record 42, for trials): [{ x, y, radius }] in metres. In the box only. */
		pockets: [],
		/**
		 * What is dissolved in the liquids (record 59; see `SOLUTES`). `partSpread`: how fast it passes between cells
		 * (m^2/s); `partEven`: how fast the particles of a cell drift to its mean (1/s); `neutralHeat`: the kelvins a
		 * particle warms by as a whole measure of acid and of base cancel in it; `glowRate`: how fast two liquids that
		 * shine where they meet use each other up (1/s).
		 */
		partSpread: 1e-6,
		partEven: 4,
		neutralHeat: 13.6,
		glowRate: 0.1,
		/** Closest two particles may sit, as a fraction of the spacing (the lab's liquidSeparationDistance); 0 turns it off. */
		separation: 0.9,
		/** Fraction of a pair's overlap removed per 1/120 s update (the lab's liquidSeparationStrength). */
		separationStrength: 0.5,
		/** Spread the particles once in this many updates; 1 is every update, as in the lab. */
		separationEvery: 1,
		/** 1 keeps each particle's velocity gradient (APIC); 0 drops it (PIC, strongly damped). */
		affine: 1,
		/**
		 * A drop (a particle in a cell too thinly filled for the pressure to hold: spray, a grain alone, what is left on the
		 * floor of a drained box) keeps no velocity gradient, and lying on the outer wall it loses its speed into the wall, as
		 * it does on the wheel and on a block (record 73; see `gather`). A few grains alone rub on the wall they lie on though no
		 * cell holds enough sand to be sand (`settleGrains`). `false` is the solver of record 72 and before, where a few
		 * particles alone on a bare floor stored speed without end until an update gave up.
		 */
		dropsRest: true,
		/** false: a liquid cannot pull, so it lets go of walls and of itself; true: plain incompressibility, with suction. */
		tension: false,
		/**
		 * How many times a step may solve the pressure again after letting go of the cells that pull.
		 * Fewer than 3 leaves the cells still pulling after the last solve for the next step to let go.
		 */
		releaseRounds: 3,
		/**
		 * With a bag in the liquid: a port of the liquid around that the membrane lies across acts on the membrane, an
		 * inlet holding it to the mouth and an outlet pushing the bag off it (record 63). false leaves the port to rest.
		 */
		mouths: true,
		/** 'mic' (modified incomplete Cholesky) or 'jacobi' (diagonal scaling, about six times the iterations). */
		preconditioner: 'mic',
		/** Residual of the pressure solve relative to its right-hand side. */
		tolerance: 1e-4,
		/** The most iterations a pressure solve takes. One that ends there above `tolerance` is counted in `stats.unconverged`. */
		maxIterations: 600,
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
		/** Blocks (`solids` on the handle, record 69): the coefficient of their friction on one another and on the walls, and the rate at which the liquid slows a wet block that barely moves through it (1/s; see `solidsAhead`). */
		solidFriction: 0.3,
		solidDrag: 0.5,
		/**
		 * true: a block feels the liquid's pressure where its sides are, not where the middles of the cells they pass through are (see
		 * `buoySolids`, record 71). false is the solver of record 69, whose lift on a block a cell and a half thick is a third too
		 * small or too large by where on the grid the block lies.
		 */
		solidBuoyancy: true,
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
	const J_N = 0, J_SEVERAL = 1, J_DT = 2, J_GX = 3, J_GY = 4, J_DRIFT = 5, J_REACH = 6, J_AFFINE = 7, J_ROUND = 8, J_REST = 9, J_STRENGTH = 10, J_LAYER = 11, J_LIGHT = 12, J_LIGHTEN = 13, J_DROPS = 14, J_SOAP = 15;
	// The first kilobyte of shared memory is the threads' own (see `crew`); the arrays follow, each on a multiple of 64 bytes.
	let taken = 1024;
	// (Record 85. A further bag's arrays lie in a memory of their own, `aside`, one after another as the first bag's lie in the shared
	// one: where arrays lie beside one another decides how fast the loops over them run, by a factor of two for the pressure solve.)
	let aside = null;
	const take = (Type, length) => {
		if (aside) {
			const bytes = length * Type.BYTES_PER_ELEMENT;
			if (aside.taken + bytes > aside.buffer.byteLength) return new Type(length);
			const array = new Type(aside.buffer, aside.taken, length);
			aside.taken = Math.ceil((aside.taken + bytes) / 64) * 64;
			return array;
		}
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
	// (What is dissolved, record 59: an array a part. Only the thread that simulates reads them.)
	const soluteArrays = () => Object.fromEntries(SOLUTE_FIELDS.map((field) => [field, new Float64Array(CAPACITY)]));
	const particles = {
		n: 0, x: particle(), y: particle(), vx: particle(), vy: particle(),
		cux: particle(), cuy: particle(), cvx: particle(), cvy: particle(),
		kind: take(Uint8Array, CAPACITY), density: particle(), viscosity: particle(), warmth: particle(), ...soluteArrays()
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
		// (Record 42, for trials: the particles that would lie in a pocket are left out.)
		if (Array.isArray(options.pockets) && options.pockets.length > 0) {
			let kept = 0;
			for (let p = 0; p < n; p += 1) {
				if (options.pockets.some((pocket) => Math.hypot(s.x[p] - pocket.x, s.y[p] - pocket.y) < pocket.radius)) continue;
				s.x[kept] = s.x[p]; s.y[kept] = s.y[p]; s.kind[kept] = s.kind[p]; s.density[kept] = s.density[p]; s.viscosity[kept] = s.viscosity[p];
				kept += 1;
			}
			s.n = kept;
		}
	}

	const faces = (columns, rows) => {
		const make = () => take(Float64Array, columns * rows);
		return { columns, rows, value: make(), mass: make(), volume: make(), imageMass: make(), imageVolume: make(), k: make(), stageA: make(), stageB: make(), rate: make(), inverse: make() };
	};
	const U = faces(N + 1, N);
	const V = faces(N, N + 1);
	const cell = () => take(Float64Array, N * N);
	const cells = { fill: cell(), mass: cell(), viscosity: cell(), count: cell(), density: cell(), distance: cell(), fluid: take(Uint8Array, N * N), held: take(Uint8Array, N * N), loose: take(Uint8Array, N * N), kinds: take(Uint8Array, N * N), kindsAcross: take(Uint8Array, N * N), mixed: take(Uint8Array, N * N), soap: new Float32Array(N * N), warm: new Float32Array(N * N), warmOn: new Uint8Array(1), port: take(Uint8Array, N * N), rhs: cell(), p: cell(), diagonal: cell(), normal: cell(), txx: cell(), tyy: cell() };
	// (Twice the cells and one: with liquid around a bag the solver lists the cells of both liquids, see `solve`. Record 85, several
	// bags: and room for the cells of each further bag's liquid, 5120 places for the 4800 that three more bags can have. That is five
	// pages of 4096 bytes more for a list of places and ten for a list of numbers, so every array of the shared memory still begins as
	// far along its page as it did: where arrays lie beside one another decides how fast the loops over them run. The solver has to
	// find these lists in `system` itself, too: handed one set of lists or another as the box has one bag or several, it took twice
	// as long over the same cells.)
	const MOST_BAGS = 4;
	const place = () => take(Int32Array, 2 * N * N + 1 + 5120), entry = () => take(Float64Array, 2 * N * N + 1 + 5120);
	const system = { slot: place(), list: place(), west: place(), east: place(), south: place(), north: place(), kw: entry(), ke: entry(), ks: entry(), kn: entry(), dg: entry(), b: entry(), x: entry(), r: entry(), z: entry(), d: entry(), q: entry(), factor: entry(), lw: entry(), ls: entry() };
	const corners = { shear: take(Float64Array, (N + 1) * (N + 1)), filling: take(Float64Array, (N + 1) * (N + 1)), txy: take(Float64Array, (N + 1) * (N + 1)) };
	const fine = { fill: take(Float64Array, FINE * FINE), mass: take(Float64Array, FINE * FINE) };
	// (`clipped`: updates whose last step `stepsAtMost` made longer than the liquid's speed allows: record 64.)
	const stats = { steps: 0, clipped: 0, iterations: 0, solves: 0, released: 0, maxIterations: 0, unconverged: 0, worstResidual: 0, viscousStages: 0 };
	const spent = { transfer: 0, viscosity: 0, pressure: 0, advect: 0, separate: 0, heat: 0, solutes: 0 };
	/**
	 * What is dissolved (record 59; see `exchangeSolutes`). `live`: the places in `SOLUTES` of those the box carries. `held`:
	 * by cell, what particles that have boiled away left there, for the liquid that comes (one set for each liquid).
	 */
	const solutes = {
		live: [], at: new Int16Array(CAPACITY), sum: new Float64Array(N * N * MOST_SOLUTES), room: new Float64Array(N * N), gain: new Float64Array(N * N * MOST_SOLUTES),
		held: [new Float64Array(N * N * MOST_SOLUTES), new Float64Array(N * N * MOST_SOLUTES)]
	};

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
		/** By cell: the length of the box's own wall along the cell, in cell sides (record 50: what touches the wall there goes towards the box's temperature). */
		touch: new Float64Array(N * N),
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
	const makeSet = () => ({
		U: faces(N + 1, N), V: faces(N, N + 1),
		cells: { fill: cell(), mass: cell(), viscosity: cell(), count: cell(), density: cell(), distance: cell(), fluid: take(Uint8Array, N * N), held: take(Uint8Array, N * N), loose: take(Uint8Array, N * N), kinds: take(Uint8Array, N * N), kindsAcross: take(Uint8Array, N * N), mixed: take(Uint8Array, N * N), soap: new Float32Array(N * N), warm: new Float32Array(N * N), warmOn: new Uint8Array(1), port: take(Uint8Array, N * N), rhs: cell(), p: cell(), diagonal: cell(), normal: cell(), txx: cell(), tyy: cell() },
		fine: { fill: take(Float64Array, FINE * FINE), mass: take(Float64Array, FINE * FINE) },
		particles: { n: 0, x: particle(), y: particle(), vx: particle(), vy: particle(), cux: particle(), cuy: particle(), cvx: particle(), cvy: particle(), kind: take(Uint8Array, CAPACITY), density: particle(), viscosity: particle(), warmth: particle(), ...soluteArrays() },
		/** The shares of the faces and cells that lie outside the membrane (see `shapeAround`). */
		uOpen: new Float64Array(uFaces), vOpen: new Float64Array(vFaces), uPerOpen: new Float64Array(uFaces), vPerOpen: new Float64Array(vFaces), inside: new Uint8Array(N * N), room: new Float64Array(N * N),
		/** For the filling of the cells that look across the membrane (`fillAround`). */
		mark: new Uint8Array(N * N), fillNext: new Float64Array(N * N), massNext: new Float64Array(N * N)
	});
	const outer = makeSet();
	const home = { U: { ...U }, V: { ...V }, cells: { ...cells }, fine: { ...fine }, particles: { ...particles }, uOpen: wall.uOpen, vOpen: wall.vOpen, uPerOpen: wall.uPerOpen, vPerOpen: wall.vPerOpen, inside: wall.inside, room: wall.room };
	const particleArrays = Object.keys(particles).filter((name) => ArrayBuffer.isView(particles[name]));
	/**
	 * (Record 85: several bags.) Every bag's liquid has a set of these arrays of its own: the first bag's is `home`, as one bag's always
	 * was; a further bag's is made when it is first put in (`setOfBag`). `sets` lists them: 0 the box's own liquid or the first bag's, 1 the
	 * liquid around the bags, 2 and on the further bags' liquids. Two bags' liquids on one set of grids would mix through their membranes
	 * wherever these come within a cell and a half of each other: that is as far as a particle reaches on the grid.
	 *   The functions of a bag work on the bag in hand (`useBag`) and its liquid, which is then set 0 to them: `use(0)` takes the liquid
	 * of the bag in hand and `use(1)` the liquid around, whichever bag it is. The further sets lie in a memory of their own, not in the one
	 * that helper threads share: the helpers leave them alone (`helped`).
	 */
	const sets = [home, outer];
	/** Which set is in hand, and a count that goes up whenever particles have moved (for the handle's view of both liquids at once). */
	let inHand = 0, moves = 0, bagInHand = 0, setInHand = 0;
	/** Takes the box's own arrays in hand (0: the liquid of a scene, or of a bag), or those of the liquid around a bag (1). */
	function use(which) {
		useSet(which === 1 ? 1 : bagInHand === 0 ? 0 : bagInHand + 1);
		inHand = which;
	}
	/** Takes a set of arrays in hand by its place in `sets` (record 84). */
	function useSet(which) {
		if (which === setInHand) return;
		const from = sets[setInHand], to = sets[which];
		from.particles.n = particles.n;
		Object.assign(U, to.U); Object.assign(V, to.V); Object.assign(cells, to.cells); Object.assign(fine, to.fine); Object.assign(particles, to.particles);
		wall.uOpen = to.uOpen; wall.vOpen = to.vOpen; wall.uPerOpen = to.uPerOpen; wall.vPerOpen = to.vPerOpen; wall.inside = to.inside; wall.room = to.room;
		setInHand = which;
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
		// (Record 50: how much of the wall each cell has. Of the box: a side for each wall the cell lies at. Of the circle: the
		// arc that passes the cell, walked in steps of a hundredth of a cell just inside it.)
		wall.touch.fill(0);
		if (!round) for (let k = 0; k < N; k += 1) { wall.touch[k] += 1; wall.touch[(N - 1) * N + k] += 1; wall.touch[k * N] += 1; wall.touch[k * N + N - 1] += 1; }
		else {
			const steps = Math.ceil((2 * Math.PI * RADIUS) / (0.01 * H)), within = RADIUS - 0.25 * H;
			for (let k = 0; k < steps; k += 1) {
				const angle = (2 * Math.PI * (k + 0.5)) / steps, i = Math.floor((CENTRE + within * Math.cos(angle)) * PER_H), j = Math.floor((CENTRE + within * Math.sin(angle)) * PER_H);
				if (i >= 0 && i < N && j >= 0 && j < N) wall.touch[j * N + i] += (2 * Math.PI * RADIUS) / (steps * H);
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
		const edge = 1e-6, top = SIZE - edge, rim = RADIUS - edge, rim2 = rim * rim, round = wall.round, onSide = ring.on ? 1e-12 : 0;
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
				// (Record 91: as in `keepOutOfSolids`.)
				const d = onSide !== 0 && facing.d < 0 && facing.d > -onSide ? 0 : facing.d;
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
		if (ring.on && ring.shift !== 0) throw new Error('a wheel and a seam that lifts (`ringShift`) do not go together yet');
		if (bag.on) throw new Error('a wheel and a bag do not go together yet');
		if (solids.on) throw new Error('a wheel and blocks do not go together yet');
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
		// (Record 91: along a box with a seam the axle is left where it was put: the seam goes where the wheel is not. See `settleRing`.)
		} else if (ring.on) py = Math.min(SIZE - clear, Math.max(clear, py));
		else { px = Math.min(SIZE - clear, Math.max(clear, px)); py = Math.min(SIZE - clear, Math.max(clear, py)); }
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
		if (ring.on) settleRing();
		// The particles that the wheel now lies on make way at once.
		keepOut(0, wheel.cos, wheel.sin, 2);
	}

	/**
	 * Solid blocks (`solids` on the handle, ledger record 69): rigid convex polygons that float, sink, turn, and
	 * touch one another and the box's walls. A block is a wall that moves, laid over the grids at every step
	 * the way the wheel is (`laySolids`: the open shares of the faces and what their closed parts sweep along),
	 * but it has three speeds of its own, along x, along y and its spin, and all three are unknowns of the
	 * pressure equation, for the reason the wheel's one speed is: a block lighter than the liquid around it
	 * cannot be pushed step by step. That adds `dt h^2 S W S^T` to the system, with `S` what a unit of each speed
	 * sweeps out of each cell and `W` what a push does to the speeds (`solidsTimes`).
	 *   Where two blocks are near, or a block and a wall, a row says what the two may not do: come closer than
	 * they are, measured across the face between them (`findRows`). A row that touches and pushes is part of `W`
	 * (`holdRows`): there the two do not move against one another across the face, and the blocks such rows tie
	 * answer the liquid as one thing. So a pile on the floor is a pile to the pressure, and a block that another
	 * one holds down does not rise into it. Which rows push is found with the pressure: guessed from the last
	 * step's (`guessRows`), then a row that would have to pull is let go, a row left out that the blocks would
	 * break is taken in, and the pressure is solved again, three times at most (`reviseRows`).
	 *   A held row only ever stops two blocks against one another: whatever rows are held, the blocks lose
	 * movement by them and never gain any. Everything else the rows ask for is settled after the pressure, by the
	 * blocks alone, one row after the other (`finishSolids`): two blocks that are still apart may close their gap
	 * and no more, two that lie in one another part, and where two slide the friction slows them. The liquid sees
	 * that a step later. (Until this was so, held rows also closed gaps and parted blocks, each by its own measure.
	 * Rows that asked for different things of the same blocks then fought it out in the pressure equation: a
	 * block came out of one step at 500 rad/s.)
	 *   Blocks keep a film of liquid between them and to the walls (`SOLID_FILM`): through it the pressure reaches
	 * under a block that lies on the floor, which is what lifts a wooden one off it again.
	 * Liquid that blocks shut in altogether has its pressure counted from one of its own cells (`ventPockets`).
	 *   Where blocks do not slide on one another, or on a wall, their friction is a row too, along the face; where
	 * they slide it pushes as hard as the row across lets it. The liquid slides along a block freely: `drag` stands
	 * for what would hold a block back in it, and slows a wet block towards the liquid around it (`solidsAhead`).
	 *   A row is two blocks (or a wall and a block), what a unit of each of their speeds does to the row, and what
	 * the row asks for. A joint would be a row that is always held, and a block that is `fixed` is one that no push
	 * moves: both fit what is here. Blocks do not go together with the wheel or the round wall yet; beside bags they lie in the
	 * liquid around the bags (record 86), and under an atmosphere the bodies of gas push them as the liquid does (record 87: see
	 * `blocksAmongBodies`). As at the wheel, nothing uses a sine or a cosine.
	 */
	const MOST_SOLIDS = 20, MOST_CORNERS = 12, MOST_ROWS = 128, MOST_JOINTS = 48, MOST_DOF = 3 * MOST_SOLIDS, MOST_SWEPT = 4 * N * N, FACES = uFaces + vFaces, MOST_LAID = 2 * FACES;
	/** The film two blocks keep between them, how much closer than that they may come before they are pushed apart, how near a row is made, and the fastest they are pushed apart (m/s). */
	const SOLID_FILM = 0.12 * H, SOLID_SLOP = 0.02 * H, SOLID_NEAR = 0.5 * H, SOLID_OUT = 0.25;
	/** Two blocks no further apart than this beyond the film touch: only rows that touch are held with the pressure (see `holdRows`). */
	const SOLID_TOUCH = 0.02 * H;
	/**
	 * What makes `reviseRows` ask for another solve: a held row that pulls by more than this share of the hardest push, or a row left
	 * out that closes faster than this (m/s). Less than that the blocks settle after the pressure, and it is not worth a solve.
	 */
	const SOLID_PULLS = 0.01, SOLID_CLOSES = 0.002;
	/** The speed through the liquid (m/s) at which a wet block is slowed twice as fast as at rest (see `solidsAhead`). */
	const SOLID_DRAG_AT = 0.05;
	/** A cell that sees less open space than this pools with its neighbours (as at the wheel), and how many rings deep cells that see nothing take their neighbours' filling. */
	const SOLID_RINGS = 6;
	/** The least share of a face that a block leaves open: less is closed whole (see `laySolids`). */
	const SOLID_SLIVER = 0.03;
	/**
	 * (Record 87.) Among bodies of gas: a body that lies along a block and has less room than this share of a cell holds no gas.
	 * (The slit between a block and what it lies against, a cell that a block all but covers. With nearly nothing to tie its
	 * pressure to, a body of the kind stood at megapascals either way, and pushed the block with them.) What it would have
	 * held goes on with the bodies' crumbs, and its cells are a gap without gas: liquid to the pressure.
	 */
	const SOLID_GAS_ROOM = 0.125;
	/**
	 * (Record 87.) And a body along a block that holds less than this share of what its room holds at the atmosphere's pressure
	 * holds no gas either: a hollow that blocks have opened (two that part, a cup that has lost its air and is lifted) and that
	 * a sliver's worth of gas was left in. A body's pressure is never taken for less than a twentieth of the atmosphere's
	 * (`askBodies`), so with less gas than that there is no pressure at which the gas fills the room: shut in by blocks, where no
	 * liquid comes to close it, such a body's pressure fell by kilopascals an update, without end (-220 kPa was seen).
	 * As a gap it is liquid to the pressure, and fills as the liquid's own gaps do.
	 */
	const SOLID_GAS_LEAST = 0.05;
	const solidCorner = () => new Float64Array(MOST_SOLIDS * MOST_CORNERS), solidOne = () => new Float64Array(MOST_SOLIDS), solidRow = () => new Float64Array(MOST_ROWS), solidDof = () => new Float64Array(MOST_DOF);
	const solids = {
		on: false, count: 0,
		/** The step's gravity, the blocks' friction on one another and on the walls, and the rate at which the liquid slows a wet block that barely moves through it (1/s). */
		gx: 0, gy: 0, friction: 0.3, drag: 0.5,
		/** Each block: its number of corners, whether it is held fast, the corners and the sides' outward normals in its own frame (from its centre of mass) and in the box. */
		n: new Int32Array(MOST_SOLIDS), fixed: new Uint8Array(MOST_SOLIDS),
		ownX: solidCorner(), ownY: solidCorner(), sideX: solidCorner(), sideY: solidCorner(), sideD: solidCorner(),
		atX: solidCorner(), atY: solidCorner(), outX: solidCorner(), outY: solidCorner(), outD: solidCorner(),
		/** Where it is, how it stands (a unit vector), how it moves, the turns so far; per metre of depth its mass and moment of inertia and their reciprocals (zero for one held fast). */
		x: solidOne(), y: solidOne(), cos: solidOne(), sin: solidOne(), vx: solidOne(), vy: solidOne(), spin: solidOne(), turned: solidOne(),
		mass: solidOne(), inertia: solidOne(), perMass: solidOne(), perInertia: solidOne(), density: solidOne(), area: solidOne(), radius: solidOne(),
		/** A pull on a block (`pull` on the handle): towards where, of which point of the block (in its own frame), and whether there is one. */
		pullX: solidOne(), pullY: solidOne(), gripX: solidOne(), gripY: solidOne(), pulled: new Uint8Array(MOST_SOLIDS),
		/** (Record 80.) `serial`: a block's own number, from one on, which it keeps while its place changes because others come and go (`serials`: how many have been given). */
		serial: new Int32Array(MOST_SOLIDS), serials: 0,
		/** The cells each block lay over, and all of them together. */
		laid: 0, laidI0: new Int32Array(MOST_SOLIDS), laidI1: new Int32Array(MOST_SOLIDS), laidJ0: new Int32Array(MOST_SOLIDS), laidJ1: new Int32Array(MOST_SOLIDS), i0: 0, i1: -1, j0: 0, j1: -1,
		/** The faces the blocks cover, block by block (the level faces after the upright ones, `uFaces` further on): which, how much of it, and the first moment of that part along the face. */
		faces: 0, faceFrom: new Int32Array(MOST_SOLIDS + 1), faceAt: new Int32Array(MOST_LAID), faceBy: new Float64Array(MOST_LAID), faceFirst: new Float64Array(MOST_LAID),
		/** Of each face: how much the blocks cover between them, the first moment of that, the block that has most of it, and that block's part. */
		closed: new Float64Array(FACES), first: new Float64Array(FACES), most: new Int8Array(FACES).fill(-1), mostBy: new Float64Array(FACES),
		partBy: new Float64Array(FACES), partFirst: new Float64Array(FACES),
		/** The faces the blocks close, with the block's outward normal there and what `slideAlongSolids` is about to take out of each. */
		shut: 0, shutAt: new Int32Array(FACES), shutOf: new Int8Array(FACES), shutX: new Float64Array(FACES), shutY: new Float64Array(FACES), shutBy: new Float64Array(FACES), shutMark: new Uint8Array(FACES),
		/** What a unit of each of a block's speeds sweeps out of the cells along it, block by block; where those cells are in the solver's list; and what the blocks' change of speed since the right-hand side was made sweeps out of each cell. */
		sweptFrom: new Int32Array(MOST_SOLIDS + 1), sweptCell: new Int32Array(MOST_SWEPT), sweptX: new Float64Array(MOST_SWEPT), sweptY: new Float64Array(MOST_SWEPT), sweptT: new Float64Array(MOST_SWEPT), sweptSlot: new Int32Array(MOST_SWEPT),
		lifted: new Float64Array(N * N), stiff: false,
		/** What the lines that joints cut a link along would add to what it sweeps out of each cell (`sweepOfCuts`), and the cells that have any. */
		cutX: new Float64Array(N * N), cutY: new Float64Array(N * N), cutT: new Float64Array(N * N), cutCells: new Int32Array(64),
		/** What the liquid's pressure does to each block beyond what the cells' pressures say (`buoySolids`): two forces and a torque, per metre of depth. */
		buoy: new Float64Array(MOST_DOF), buoyant: true,
		/**
		 * (Record 87.) Among bodies of gas (`blocksAmongBodies`): whether any block sweeps a sealed body in this step, which bodies
		 * (`amongOf`, `amongMany` of them; `amongAt` by body, -1 for none), and by body in that list: what a unit of each of the
		 * blocks' speeds sweeps out of the body's cells (`amongSwept`), `give` times that (`amongGives`), the small system between
		 * the bodies (`amongT`, factorised), what the blocks sweep out of each ahead of the pressure (`amongAhead`), and room to reckon in.
		 */
		among: false, amongMany: 0, amongOf: new Int16Array(49), amongAt: new Int16Array(49).fill(-1),
		amongSwept: new Float64Array(48 * MOST_DOF), amongGives: new Float64Array(48 * MOST_DOF), amongT: new Float64Array(48 * 48),
		amongAhead: new Float64Array(48), amongDot: new Float64Array(48), amongPush: new Float64Array(48), amongPressure: new Float64Array(49),
		/** (Record 87.) By cell: the pressure of the body of gas along it, for `buoySolids`. */
		gasOver: new Float64Array(N * N),
		/** As the wheel's: how much of a quarter-cell sample the blocks cover, the share of each cell's view they leave open, and the marks and room `fillAtSolids` works with. */
		covered: new Float64Array(FINER * FINER), reach: new Float64Array(N * N).fill(1), mark: new Uint8Array(N * N).fill(1), fillNext: new Float64Array(N * N), massNext: new Float64Array(N * N), lines: new Float64Array((FINER + 8) * N),
		/** The cells a particle has to lie in to be anywhere near a block (`keepOutOfSolids`). */
		close: new Uint8Array(N * N),
		/** For `ventPockets`: the cells a way to the air has been found for, and those still to go on from. */
		reached: new Uint8Array(N * N), queue: new Int32Array(N * N),
		/**
		 * The speeds, three to a block. `per`: what a push does to each (the reciprocal of the mass or of the moment of inertia). `free`:
		 * what they would be with neither the liquid nor a row; `ahead`: with the rows held but no liquid; `speed`: as the last solve
		 * leaves them. `dot`: the pressure's sum over what each speed sweeps; `force`: the last step's push by the pressure (N, and N m,
		 * per metre of depth); `struck`: by the particles the block stopped. `give`: what a unit of `dot` does to the speeds.
		 */
		per: solidDof(), free: solidDof(), ahead: solidDof(), speed: solidDof(), dot: solidDof(), got: solidDof(), force: solidDof(), struck: solidDof(), give: new Float64Array(MOST_DOF * MOST_DOF),
		/**
		 * The rows. `rowA`, `rowB`: the two blocks (-1 to -4 for a wall in the first place: see `addRow`). `rowJ`: what a unit of each of their six speeds does
		 * to the row (how fast the two part); `rowT`: the same along the face between them, for the friction. `rowWant`: how fast they must
		 * part at the least (negative: they may still close a gap). `rowGap`: how far they are apart beyond the film; `rowX`, `rowY`: where.
		 * `rowPush`, `rowSlide`: the row's push and its friction in the step (N s per metre of depth); `rowHeld`: whether the row is in `W`;
		 * `rowStuck`: whether its friction is too (the two do not slide: see `guessRows`).
		 */
		rows: 0, held: 0, rowA: new Int32Array(MOST_ROWS), rowB: new Int32Array(MOST_ROWS), rowJ: new Float64Array(6 * MOST_ROWS), rowT: new Float64Array(6 * MOST_ROWS),
		rowWant: solidRow(), rowGap: solidRow(), rowX: solidRow(), rowY: solidRow(), rowPush: solidRow(), rowSlide: solidRow(), rowOver: solidRow(), rowAlong: solidRow(), rowHeld: new Uint8Array(MOST_ROWS), rowStuck: new Uint8Array(MOST_ROWS),
		heldRow: new Int32Array(2 * MOST_ROWS), need: new Float64Array(2 * MOST_ROWS), mu: new Float64Array(2 * MOST_ROWS), lower: new Float64Array(4 * MOST_ROWS * MOST_ROWS), tie: new Float64Array(2 * MOST_ROWS * MOST_DOF), half: new Float64Array(2 * MOST_ROWS * MOST_DOF),
		near2: solidOne(),
		/**
		 * Joints (record 71): pins that hold a point of one block on a point of another, or on a place in the box (`jointA` -1).
		 * `jointAX`, `jointAY`: the point in the first block's own frame (in the box, for a pin to the box); `jointBX`, `jointBY`: in the
		 * second's. `jointSeal`: the two are links of a strand, laid on the grid as one bent bar (see `cutAtJoints`). `jointBend`, `jointDamp`:
		 * how hard the joint turns back to the angle it was made at (N m per radian, per metre of depth) and how it slows the turning
		 * (N m s); `jointCos`, `jointSin`: that angle. `jointX`, `jointY`, `jointOff`: where the pin is, and how far its two points are apart.
		 * `tied`: which blocks a joint holds together (they do not touch as others do); `cuts`: how many sides more a block is laid with.
		 */
		joints: 0, sealed: 0, jointA: new Int32Array(MOST_JOINTS), jointB: new Int32Array(MOST_JOINTS), jointAX: new Float64Array(MOST_JOINTS), jointAY: new Float64Array(MOST_JOINTS), jointBX: new Float64Array(MOST_JOINTS), jointBY: new Float64Array(MOST_JOINTS),
		jointSeal: new Uint8Array(MOST_JOINTS), jointBend: new Float64Array(MOST_JOINTS), jointDamp: new Float64Array(MOST_JOINTS), jointCos: new Float64Array(MOST_JOINTS), jointSin: new Float64Array(MOST_JOINTS),
		/** (Record 80.) `jointWeld`: the joint is one of the two that hold two blocks together as one (`weldSolids`): 1 the first of the pair, 2 the second. The two lie one after the other. */
		jointWeld: new Uint8Array(MOST_JOINTS),
		/** (Record 80.) `body`: what `bodiesOf` found, by block: the lowest place among the blocks that it is held together with as one. */
		body: new Int8Array(MOST_SOLIDS), welded: false,
		/** (Record 80.) `jointLoad`: the most that the two joints of a pair carried in a step of this update, from one block to the other (N s per metre of depth; `noteJolts`). */
		jointLoad: new Float64Array(MOST_JOINTS),
		jointX: new Float64Array(MOST_JOINTS), jointY: new Float64Array(MOST_JOINTS), jointOff: new Float64Array(MOST_JOINTS),
		tied: new Uint8Array(MOST_SOLIDS * MOST_SOLIDS), cuts: new Int32Array(MOST_SOLIDS), jointTurn: solidOne(), rowTied: new Uint8Array(MOST_ROWS),
		/** Which blocks slid on which (or on which wall) when the last step ended: their friction starts the next step sliding (see `guessRows`). */
		slides: new Uint8Array((MOST_SOLIDS + 4) * MOST_SOLIDS), pairPush: new Float64Array((MOST_SOLIDS + 4) * MOST_SOLIDS), pairSlide: new Float64Array((MOST_SOLIDS + 4) * MOST_SOLIDS),
		/** For checks: the solves the rows asked for beyond the first, the steps in which the blocks settled something among themselves (see `finishSolids`), rows that found no room, cells let go to vent a pocket (`ventPockets`), and the deepest two blocks (or a block and a wall) have lain in one another (m). */
		rounds: 0, settled: 0, spilt: 0, vented: 0, deepest: 0, deepestNow: 0,
		/** Record 80: how many times lumps have frozen together, and how many times a jolt has broken one. */
		stuck: 0, broken: 0
	};
	const apart = { d: 0, k: 0 }, nearest = { d: 0, ax: 0, ay: 0, bx: 0, by: 0 };
	/**
	 * Lumps (ledger record 77): grains that hold together and move as one thing — ice, a crystal, sand that has set.
	 * A lump is a block: the convex shape around its grains, with their mass, solved with the pressure as every block is
	 * (floating, sinking, lying on the floor and on one another come with that). Its grains are taken out of the box's
	 * particles and kept here, each with the lump it belongs to and its place in the lump's own frame; they are put where
	 * the lump's movement puts them, to the bit, so a lump neither loses its shape nor sheds a grain. The loops over the
	 * particles never see them, and a box without a lump computes what it did.
	 *   (Sand's own "stiff pieces", record 70, do not serve for this: they are fitted after a pressure that took the
	 * piece for liquid. A square of bound grains as light as ice drifted and turned on the water at 24 to 137 mm/s
	 * without end, shed grains, and came apart when the box was shaken. Record 75.)
	 *   The handle shows the bound grains after the box's own (`state.bound` of them, `state.lumps` saying whose). The box's
	 * particles and the bound grains together are `CAPACITY` at most, and a tap and the boiling count both as what is in the box.
	 */
	const MOST_BOUND = CAPACITY;
	/** Grains are bound as one lump where the convex shape around their middles is at most this many times the room they take: a bent or hollow shape would hold liquid. */
	const LUMP_HOLLOW = 1.2;
	const bound = { n: 0, lump: new Int16Array(MOST_BOUND), ownX: new Float64Array(MOST_BOUND), ownY: new Float64Array(MOST_BOUND), of: new Int32Array(MOST_SOLIDS), at: new Int16Array(MOST_BOUND),
		/** Record 80, by block. `age`: updates since the lump was made, joined or parted. `ice`: its grains are of a solid that melts, and the ice is looked after (`tendIce`). `jolt`: the most its speed changed in a step of this update, and which way (`joltX`, `joltY`); `wasVx`, `wasVy`: its speed when the step began. */
		age: new Int32Array(MOST_SOLIDS), ice: new Uint8Array(MOST_SOLIDS), jolt: new Float64Array(MOST_SOLIDS), joltX: new Float64Array(MOST_SOLIDS), joltY: new Float64Array(MOST_SOLIDS), tough: new Float64Array(MOST_SOLIDS).fill(1), wasVx: new Float64Array(MOST_SOLIDS), wasVy: new Float64Array(MOST_SOLIDS) };
	/** Updates that the ice takes no loose grains in after a hand has let a lump go (`solids.loose`; see `tendIce`): three seconds. */
	const HAND_WAIT = 360;
	/** Updates that two lumps of ice lie against each other, or a lump lies after it was made or parted, before they freeze together: two seconds. */
	const STICK_AFTER = 240;
	/** Updates after a lump was made, joined or parted in which a jolt does not break it: a quarter of a second. */
	const BREAK_REST = 30;
	for (const name of particleArrays) bound[name] = new particles[name].constructor(MOST_BOUND);

	/** Where a block's corners and sides are in the box, from where it stands. */
	function placeSolid(b) {
		const { ownX, ownY, sideX, sideY, sideD, atX, atY, outX, outY, outD } = solids;
		const base = b * MOST_CORNERS, cos = solids.cos[b], sin = solids.sin[b], px = solids.x[b], py = solids.y[b];
		for (let k = base, end = base + solids.n[b]; k < end; k += 1) {
			atX[k] = px + ownX[k] * cos - ownY[k] * sin; atY[k] = py + ownX[k] * sin + ownY[k] * cos;
			const nx = sideX[k] * cos - sideY[k] * sin, ny = sideX[k] * sin + sideY[k] * cos;
			outX[k] = nx; outY[k] = ny; outD[k] = sideD[k] + nx * px + ny * py;
		}
	}

	/**
	 * The links of a strand overlap where a joint holds them: each reaches half its thickness past the pin. Laid as they are,
	 * the two would count that part twice, in what they cover and in what they sweep. So each is laid only up to the line
	 * through the pin that halves the angle between them: a side more, for the laying alone. The two parts meet along that
	 * line without a gap, as a bar bent there does, and what a turn of one against the other moves across the line
	 * cancels, half of it on either side of the pin.
	 */
	function cutAtJoints() {
		const s = solids, { outX, outY, outD, cuts } = s;
		cuts.fill(0, 0, s.count);
		for (let j = 0; j < s.joints; j += 1) {
			const a = s.jointA[j], b = s.jointB[j];
			if (s.jointSeal[j] === 0 || a < 0) continue;
			const px = s.x[b] + s.jointBX[j] * s.cos[b] - s.jointBY[j] * s.sin[b], py = s.y[b] + s.jointBX[j] * s.sin[b] + s.jointBY[j] * s.cos[b];
			let ax = px - s.x[a], ay = py - s.y[a], bx = s.x[b] - px, by = s.y[b] - py;
			const al = Math.sqrt(ax * ax + ay * ay), bl = Math.sqrt(bx * bx + by * by);
			if (!(al > 0) || !(bl > 0)) continue;
			ax /= al; ay /= al; bx /= bl; by /= bl;
			let mx = ax + bx, my = ay + by, ml = Math.sqrt(mx * mx + my * my);
			// (Folded flat on one another, the line is the first link's own end.)
			if (ml < 1e-6) { mx = ax; my = ay; ml = 1; }
			mx /= ml; my /= ml;
			if (s.n[a] + cuts[a] < MOST_CORNERS) { const k = a * MOST_CORNERS + s.n[a] + cuts[a]; outX[k] = mx; outY[k] = my; outD[k] = mx * px + my * py; cuts[a] += 1; }
			if (s.n[b] + cuts[b] < MOST_CORNERS) { const k = b * MOST_CORNERS + s.n[b] + cuts[b]; outX[k] = -mx; outY[k] = -my; outD[k] = -(mx * px + my * py); cuts[b] += 1; }
		}
	}

	/**
	 * The line a joint cuts a link along (`cutAtJoints`) is no side of it: the next link lies there, not liquid. What a block sweeps
	 * out of a cell is reckoned from how much of the cell's faces it covers, which takes every edge of the laid shape for a side.
	 * Left so, the pressure of the cells along the cut pushed the two links apart there, by a length of the cut that changed
	 * with where on the grid it lay, off the pin: a torque on either link, one against the other, several times what a link
	 * weighs in water. A chain under water never came to rest (its links turned to and fro, each against the next).
	 *   So for every cell the cut passes through, what that piece of it adds is taken out again: into `cutX`, `cutY`, `cutT` goes the
	 * piece's length times its normal, and times the turn about the block's middle. Returns how many cells were written (`cutCells`).
	 */
	function sweepOfCuts(b) {
		const s = solids, { outX, outY, outD, cutX, cutY, cutT, cutCells } = s;
		const base = b * MOST_CORNERS, own = base + s.n[b], last = own + s.cuts[b], cx = s.x[b], cy = s.y[b];
		let count = 0;
		for (let q = own; q < last; q += 1) {
			// A point of the line, and the way along it; then the part of it within the block's other sides.
			const nx = outX[q], ny = outY[q], px = nx * outD[q], py = ny * outD[q], ax = -ny, ay = nx;
			let from = -Infinity, to = Infinity;
			for (let k = base; k < last && to > from; k += 1) {
				if (k === q) continue;
				const across = outX[k] * ax + outY[k] * ay, rest = outD[k] - outX[k] * px - outY[k] * py;
				if (across > 1e-12) { const t = rest / across; if (t < to) to = t; }
				else if (across < -1e-12) { const t = rest / across; if (t > from) from = t; }
				else if (rest < 0) to = from;
			}
			if (!(to > from) || !(to - from < SIZE)) continue;
			for (let guard = 0; to - from > 1e-9 && guard < 4 * N; guard += 1) {
				let until = to;
				if (ax > 1e-12 || ax < -1e-12) {
					const x = (px + from * ax) * PER_H;
					let line = ax > 0 ? Math.floor(x + 1e-7) + 1 : Math.ceil(x - 1e-7) - 1, t = (line * H - px) / ax;
					if (t <= from + 1e-9) { line += ax > 0 ? 1 : -1; t = (line * H - px) / ax; }
					if (t < until) until = t;
				}
				if (ay > 1e-12 || ay < -1e-12) {
					const y = (py + from * ay) * PER_H;
					let line = ay > 0 ? Math.floor(y + 1e-7) + 1 : Math.ceil(y - 1e-7) - 1, t = (line * H - py) / ay;
					if (t <= from + 1e-9) { line += ay > 0 ? 1 : -1; t = (line * H - py) / ay; }
					if (t < until) until = t;
				}
				const middle = 0.5 * (from + until), mx = px + middle * ax, my = py + middle * ay, i = Math.floor(mx * PER_H), j = Math.floor(my * PER_H);
				if (i >= 0 && i < N && j >= 0 && j < N && count < cutCells.length) {
					const c = j * N + i, piece = until - from;
					cutX[c] += nx * piece; cutY[c] += ny * piece; cutT[c] += piece * ((mx - cx) * ny - (my - cy) * nx);
					cutCells[count] = c; count += 1;
				}
				from = until;
			}
		}
		return count;
	}

	/** The side of a block nearest a point in the box: into `facing` go how far outside the block the point is (negative inside) and the outward normal there. */
	function sideOf(b, px, py) {
		const { outX, outY, outD } = solids, base = b * MOST_CORNERS;
		let best = -Infinity, at = base;
		for (let k = base, end = base + solids.n[b]; k < end; k += 1) { const d = outX[k] * px + outY[k] * py - outD[k]; if (d > best) { best = d; at = k; } }
		facing.d = best; facing.x = outX[at]; facing.y = outY[at];
	}

	/** Takes the blocks off the grids: the cells they lay over are the outer wall's alone again. */
	function raiseSolids() {
		const s = solids;
		if (s.laid === 0) return;
		const { uOpen, vOpen, uPerOpen, vPerOpen, inside, room, uOwn, vOwn, insideOwn, roomOwn } = wall;
		const { faceAt, closed, first, most, mostBy, shutMark, covered, reach, mark, lifted, sweptCell } = s;
		for (let e = 0, end = s.faces; e < end; e += 1) {
			const f = faceAt[e];
			closed[f] = 0; first[f] = 0; most[f] = -1; mostBy[f] = 0; shutMark[f] = 0;
			if (f < uFaces) { uOpen[f] = uOwn[f]; uPerOpen[f] = uOwn[f] > 0 ? 1 / uOwn[f] : 0; }
			else { const k = f - uFaces; vOpen[k] = vOwn[k]; vPerOpen[k] = vOwn[k] > 0 ? 1 / vOwn[k] : 0; }
		}
		for (let b = 0; b < s.laid; b += 1) {
			const i0 = s.laidI0[b], i1 = s.laidI1[b], j0 = s.laidJ0[b], j1 = s.laidJ1[b];
			for (let j = j0; j <= j1; j += 1) for (let i = i0; i <= i1; i += 1) { const c = j * N + i; inside[c] = insideOwn[c]; room[c] = roomOwn[c]; }
			for (let j = j0 > 0 ? j0 - 1 : 0; j <= j1 + 1 && j < N; j += 1) for (let i = i0 > 0 ? i0 - 1 : 0; i <= i1 + 1 && i < N; i += 1) { reach[j * N + i] = 1; mark[j * N + i] = 1; }
			for (let q = 4 * j0; q < 4 * j1 + 4; q += 1) covered.fill(0, q * FINER + 4 * i0, q * FINER + 4 * i1 + 4);
		}
		for (let e = 0, end = s.sweptFrom[s.laid]; e < end; e += 1) lifted[sweptCell[e]] = 0;
		s.sweptFrom.fill(0);
		s.faces = 0; s.laid = 0; s.shut = 0; s.i0 = 0; s.i1 = -1; s.j0 = 0; s.j1 = -1;
	}

	/**
	 * Lays the blocks, as they stand now, over the grids: the faces' open shares, what each block's part of a
	 * face sweeps along per unit of its three speeds, the cells' room, and the share of each cell's view that
	 * is not block. A face that the blocks cover but for a sliver is closed whole, and the block that has most
	 * of it sweeps with what the others leave. The box's own walls are not swept: a block does not go through them.
	 */
	function laySolids() {
		raiseSolids();
		const s = solids, many = s.count;
		// (Record 86: beside bags the blocks are laid over the liquid around them, after the bags: `shapeAroundAll` has taken the
		// bags' share of the faces and of the cells' room, and the blocks take theirs of what is left.)
		const beside = bag.on;
		if (s.sealed > 0) { for (let b = 0; b < many; b += 1) placeSolid(b); cutAtJoints(); }
		const { uOpen, vOpen, uPerOpen, vPerOpen, inside, room, uOwn, vOwn, roomOwn } = wall;
		const { atX, atY, outX, outY, outD, faceFrom, faceAt, faceBy, faceFirst, closed, first, most, mostBy, partBy, partFirst, covered, reach } = s;
		const { shutAt, shutOf, shutX, shutY, shutMark, sweptFrom, sweptCell, sweptX, sweptY, sweptT } = s;
		const quarter = 0.25 * H, perQuarter = 4 * PER_H;
		let faces = 0, a0 = N, a1 = -1, b0 = N, b1 = -1;
		for (let b = 0; b < many; b += 1) {
			placeSolid(b);
			// (`end`: the sides the block is laid with, those a joint cuts it by among them; its corners are its own.)
			const base = b * MOST_CORNERS, end = base + s.n[b] + s.cuts[b];
			let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
			for (let k = base, last = base + s.n[b]; k < last; k += 1) { if (atX[k] < x0) x0 = atX[k]; if (atX[k] > x1) x1 = atX[k]; if (atY[k] < y0) y0 = atY[k]; if (atY[k] > y1) y1 = atY[k]; }
			const i0 = Math.max(0, Math.min(N - 1, Math.floor((x0 - quarter) * PER_H))), i1 = Math.min(N - 1, Math.max(0, Math.floor((x1 + quarter) * PER_H)));
			const j0 = Math.max(0, Math.min(N - 1, Math.floor((y0 - quarter) * PER_H))), j1 = Math.min(N - 1, Math.max(0, Math.floor((y1 + quarter) * PER_H)));
			s.laidI0[b] = i0; s.laidI1[b] = i1; s.laidJ0[b] = j0; s.laidJ1[b] = j1;
			if (i0 < a0) a0 = i0; if (i1 > a1) a1 = i1; if (j0 < b0) b0 = j0; if (j1 > b1) b1 = j1;
			faceFrom[b] = faces;
			// The upright faces, which carry the horizontal velocity: the part of each between the block's sides.
			for (let i = i0 > 1 ? i0 : 1, last = i1 + 1 < N ? i1 + 1 : N - 1; i <= last; i += 1) {
				const fixed = i * H;
				if (fixed <= x0 || fixed >= x1) continue;
				for (let j = j0; j <= j1; j += 1) {
					let from = j * H, to = from + H;
					for (let k = base; k < end && to > from; k += 1) {
						const across = outY[k], rest = outD[k] - outX[k] * fixed;
						if (across > 1e-12) { const t = rest / across; if (t < to) to = t; }
						else if (across < -1e-12) { const t = rest / across; if (t > from) from = t; }
						else if (rest < 0) to = from;
					}
					if (!(to > from) || faces >= MOST_LAID) continue;
					const f = j * (N + 1) + i, length = to - from, moment = 0.5 * (to * to - from * from);
					faceAt[faces] = f; faceBy[faces] = length; faceFirst[faces] = moment; faces += 1;
					closed[f] += length; first[f] += moment;
					if (length > mostBy[f]) { mostBy[f] = length; most[f] = b; }
				}
			}
			// The level faces, which carry the vertical velocity.
			for (let j = j0 > 1 ? j0 : 1, last = j1 + 1 < N ? j1 + 1 : N - 1; j <= last; j += 1) {
				const fixed = j * H;
				if (fixed <= y0 || fixed >= y1) continue;
				for (let i = i0; i <= i1; i += 1) {
					let from = i * H, to = from + H;
					for (let k = base; k < end && to > from; k += 1) {
						const across = outX[k], rest = outD[k] - outY[k] * fixed;
						if (across > 1e-12) { const t = rest / across; if (t < to) to = t; }
						else if (across < -1e-12) { const t = rest / across; if (t > from) from = t; }
						else if (rest < 0) to = from;
					}
					if (!(to > from) || faces >= MOST_LAID) continue;
					const f = uFaces + j * N + i, length = to - from, moment = 0.5 * (to * to - from * from);
					faceAt[faces] = f; faceBy[faces] = length; faceFirst[faces] = moment; faces += 1;
					closed[f] += length; first[f] += moment;
					if (length > mostBy[f]) { mostBy[f] = length; most[f] = b; }
				}
			}
		}
		faceFrom[many] = faces; s.faces = faces; s.laid = many; s.i0 = a0; s.i1 = a1; s.j0 = b0; s.j1 = b1;
		let shut = 0;
		for (let e = 0; e < faces; e += 1) {
			const f = faceAt[e], upright = f < uFaces, k = upright ? f : f - uFaces;
			// (A sliver of a face is closed, as at the wheel, but a thinner one: the film two blocks keep between them may lie across a line of the
			// grid and have half its width in either row of cells. With those faces closed the cells of the film were shut in two by two, the
			// pressure did not reach under a block there, and a wooden block lay on a shelf under water as if stuck to it.)
			let share = (beside ? (upright ? uOpen[k] : vOpen[k]) : upright ? uOwn[k] : vOwn[k]) * (1 - closed[f] * PER_H);
			if (share < SOLID_SLIVER) share = 0;
			if (upright) { uOpen[k] = share; uPerOpen[k] = share > 0 ? 1 / share : 0; }
			else { vOpen[k] = share; vPerOpen[k] = share > 0 ? 1 / share : 0; }
			if (share === 0 && shutMark[f] === 0) {
				shutMark[f] = 1;
				const b = most[f], i = upright ? k % (N + 1) : k % N, j = upright ? (k - i) / (N + 1) : (k - i) / N;
				sideOf(b, upright ? i * H : (i + 0.5) * H, upright ? (j + 0.5) * H : j * H);
				shutAt[shut] = f; shutOf[shut] = b; shutX[shut] = facing.x; shutY[shut] = facing.y; shut += 1;
			}
		}
		s.shut = shut;
		let swept = 0;
		for (let b = 0; b < many; b += 1) {
			sweptFrom[b] = swept;
			if (s.fixed[b]) continue;
			const cx = s.x[b], cy = s.y[b], cut = s.cuts[b] > 0 ? sweepOfCuts(b) : 0, { cutX, cutY, cutT } = s;
			for (let e = faceFrom[b], end = faceFrom[b + 1]; e < end; e += 1) {
				const f = faceAt[e];
				let length = faceBy[e], moment = faceFirst[e];
				if (shutMark[f] !== 0 && most[f] === b) {
					// The whole face, less what the other blocks have of it. Along an upright face the place is y, along a level one x.
					const upright = f < uFaces, k = upright ? f : f - uFaces, along = upright ? (k - (k % (N + 1))) / (N + 1) : k % N;
					length += H - closed[f]; moment += (along + 0.5) * H * H - first[f];
				}
				partBy[f] = length; partFirst[f] = moment;
			}
			for (let j = s.laidJ0[b], j1 = s.laidJ1[b]; j <= j1; j += 1) {
				for (let i = s.laidI0[b], i1 = s.laidI1[b]; i <= i1; i += 1) {
					const west = j * (N + 1) + i, east = west + 1, south = uFaces + j * N + i, north = south + N;
					const le = partBy[east], lw = partBy[west], ln = partBy[north], ls = partBy[south];
					let sx = 0, sy = 0, st = 0;
					if (cut > 0) {
						// (With the lines the joints cut the link along taken out again: see `sweepOfCuts`.)
						const c = j * N + i;
						sx = (le - lw + cutX[c]) * PER_H * PER_H; sy = (ln - ls + cutY[c]) * PER_H * PER_H;
						st = ((partFirst[west] - cy * lw) - (partFirst[east] - cy * le) + (partFirst[north] - cx * ln) - (partFirst[south] - cx * ls) + cutT[c]) * PER_H * PER_H;
					} else {
						if (le === 0 && lw === 0 && ln === 0 && ls === 0) continue;
						sx = (le - lw) * PER_H * PER_H; sy = (ln - ls) * PER_H * PER_H;
						st = ((partFirst[west] - cy * lw) - (partFirst[east] - cy * le) + (partFirst[north] - cx * ln) - (partFirst[south] - cx * ls)) * PER_H * PER_H;
					}
					if ((sx === 0 && sy === 0 && st === 0) || swept >= MOST_SWEPT) continue;
					sweptCell[swept] = j * N + i; sweptX[swept] = sx; sweptY[swept] = sy; sweptT[swept] = st; swept += 1;
				}
			}
			for (let e = faceFrom[b], end = faceFrom[b + 1]; e < end; e += 1) { partBy[faceAt[e]] = 0; partFirst[faceAt[e]] = 0; }
			for (let e = 0; e < cut; e += 1) { const c = s.cutCells[e]; cutX[c] = 0; cutY[c] = 0; cutT[c] = 0; }
		}
		sweptFrom[many] = swept;
		// How much of each quarter-cell sample the blocks cover, by how far the sample lies outside the block (half covered on its side).
		// A cell whose middle lies well outside has no sample covered, one whose middle lies well inside has them all.
		const well = (0.375 * Math.SQRT2 + 0.126) * H;
		for (let b = 0; b < many; b += 1) {
			const base = b * MOST_CORNERS, end = base + s.n[b] + s.cuts[b];
			for (let j = s.laidJ0[b], j1 = s.laidJ1[b]; j <= j1; j += 1) {
				for (let i = s.laidI0[b], i1 = s.laidI1[b]; i <= i1; i += 1) {
					const mx = (i + 0.5) * H, my = (j + 0.5) * H;
					let middle = -Infinity;
					for (let k = base; k < end; k += 1) { const d = outX[k] * mx + outY[k] * my - outD[k]; if (d > middle) middle = d; }
					if (middle > well) continue;
					for (let q = 4 * j; q < 4 * j + 4; q += 1) {
						const py = (q + 0.5) * quarter;
						for (let a = 4 * i; a < 4 * i + 4; a += 1) {
							let share = 1;
							if (middle >= -well) {
								const px = (a + 0.5) * quarter;
								let outside = -Infinity;
								for (let k = base; k < end; k += 1) { const d = outX[k] * px + outY[k] * py - outD[k]; if (d > outside) outside = d; }
								share = 0.5 - outside * perQuarter;
								if (!(share > 0)) continue;
							}
							const sum = covered[q * FINER + a] + (share > 1 ? 1 : share);
							covered[q * FINER + a] = sum > 1 ? 1 : sum;
						}
					}
				}
			}
		}
		for (let b = 0; b < many; b += 1) {
			const i0 = s.laidI0[b], i1 = s.laidI1[b], j0 = s.laidJ0[b], j1 = s.laidJ1[b];
			for (let j = j0; j <= j1; j += 1) {
				for (let i = i0; i <= i1; i += 1) {
					const c = j * N + i;
					// (A face of the box's own wall is no way out of a cell: a cell that a block leaves no other is no liquid's, as one inside a block.
					// Counted as open, such a cell between a block and the wall was a row of the pressure equation with nothing in it.)
					inside[c] = (i > 0 ? uOpen[j * (N + 1) + i] : 0) + (i < N - 1 ? uOpen[j * (N + 1) + i + 1] : 0) + (j > 0 ? vOpen[j * N + i] : 0) + (j < N - 1 ? vOpen[(j + 1) * N + i] : 0) > 0 ? 1 : 0;
					let solid = 0;
					for (let q = 4 * j; q < 4 * j + 4; q += 1) for (let a = 4 * i; a < 4 * i + 4; a += 1) solid += covered[q * FINER + a];
					room[c] = (beside ? around.room[c] : roomOwn[c]) * (1 - solid / 16);
				}
			}
			// What a cell looks at for its filling is a tent two cells wide; past the box's edge it sees the box mirrored.
			// (The tent across first, for every row of samples the cells look at; then down.)
			const jA = j0 > 0 ? j0 - 1 : 0, jB = j1 < N - 1 ? j1 + 1 : N - 1, iA = i0 > 0 ? i0 - 1 : 0, iB = i1 < N - 1 ? i1 + 1 : N - 1, lines = s.lines, rowA = 4 * jA - 2;
			for (let q = rowA, last = 4 * jB + 5; q <= last; q += 1) {
				const row = q < 0 ? -1 - q : q >= FINER ? 2 * FINER - 1 - q : q, to = (q - rowA) * N;
				for (let i = iA; i <= iB; i += 1) {
					let line = 0;
					for (let a = 0; a < 8; a += 1) {
						let column = 4 * i - 2 + a;
						if (column < 0) column = -1 - column; else if (column >= FINER) column = 2 * FINER - 1 - column;
						line += TENT[a] * covered[row * FINER + column];
					}
					lines[to + i] = line;
				}
			}
			for (let j = jA; j <= jB; j += 1) {
				for (let i = iA; i <= iB; i += 1) {
					let solid = 0;
					for (let q = 0; q < 8; q += 1) solid += TENT[q] * lines[(4 * j - 2 + q - rowA) * N + i];
					reach[j * N + i] = 1 - solid / 16;
				}
			}
		}
	}

	/**
	 * Next to a block a cell's share of the liquid falls short, as next to the wheel (`fillAtWheel`), and is taken of
	 * the part of its view that is not block. Cells that see next to nothing take their neighbours' filling, here
	 * through several rings: the film under a block that lies on the floor is a row of such cells, and counts as
	 * liquid where liquid lies around the block.
	 */
	function fillAtSolids() {
		const s = solids, { reach, mark, fillNext, massNext } = s;
		const fill = cells.fill, mass = cells.mass, inside = wall.inside;
		if (s.i1 < s.i0) return;
		const a0 = s.i0 > 0 ? s.i0 - 1 : 0, a1 = s.i1 < N - 1 ? s.i1 + 1 : N - 1, b0 = s.j0 > 0 ? s.j0 - 1 : 0, b1 = s.j1 < N - 1 ? s.j1 + 1 : N - 1;
		let buried = 0;
		for (let j = b0; j <= b1; j += 1) {
			for (let i = a0; i <= a1; i += 1) {
				const c = j * N + i;
				if (reach[c] >= WHEEL_SEES) { mark[c] = 1; continue; }
				let open = reach[c], sum = fill[c], heavy = mass[c];
				if (i > 0) { open += reach[c - 1]; sum += fill[c - 1]; heavy += mass[c - 1]; }
				if (i < N - 1) { open += reach[c + 1]; sum += fill[c + 1]; heavy += mass[c + 1]; }
				if (j > 0) { open += reach[c - N]; sum += fill[c - N]; heavy += mass[c - N]; }
				if (j < N - 1) { open += reach[c + N]; sum += fill[c + N]; heavy += mass[c + N]; }
				if (open < WHEEL_POOL) { mark[c] = 0; if (inside[c] !== 0) buried += 1; }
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
		// (Only cells that have an open face: the liquid does not reach the others, and they pass nothing on.)
		for (let ring = 0; ring < SOLID_RINGS && buried > 0; ring += 1) {
			let found = 0;
			for (let j = b0; j <= b1; j += 1) {
				for (let i = a0; i <= a1; i += 1) {
					const c = j * N + i;
					if (mark[c] !== 0 || inside[c] === 0) continue;
					let sum = 0, heavy = 0, total = 0;
					if (i > 0 && mark[c - 1] === 1 && wall.uOpen[j * (N + 1) + i] > 0) { sum += fill[c - 1]; heavy += mass[c - 1]; total += 1; }
					if (i < N - 1 && mark[c + 1] === 1 && wall.uOpen[j * (N + 1) + i + 1] > 0) { sum += fill[c + 1]; heavy += mass[c + 1]; total += 1; }
					if (j > 0 && mark[c - N] === 1 && wall.vOpen[j * N + i] > 0) { sum += fill[c - N]; heavy += mass[c - N]; total += 1; }
					if (j < N - 1 && mark[c + N] === 1 && wall.vOpen[(j + 1) * N + i] > 0) { sum += fill[c + N]; heavy += mass[c + N]; total += 1; }
					if (total === 0) continue;
					// (Such a cell has no measure of its own, so it cannot say that it holds too little or too much: where its
					// neighbours make it liquid it is full. A film that asked to be filled (see `volumeSeconds`) would draw liquid
					// in for ever, since no particle fits in it: 18 mm/s under a block on the floor, and six times the iterations.)
					const seen = sum / total;
					if (seen > 0.5) { fillNext[c] = 1; massNext[c] = heavy / sum; } else { fillNext[c] = seen; massNext[c] = heavy / total; }
					mark[c] = 2; found += 1;
				}
			}
			if (found === 0) break;
			for (let j = b0; j <= b1; j += 1) for (let i = a0; i <= a1; i += 1) { const c = j * N + i; if (mark[c] === 2) { fill[c] = fillNext[c]; mass[c] = massNext[c]; mark[c] = 1; buried -= 1; } }
		}
	}

	/** Makes a row between two blocks (`a` is -1 to -4 for the floor and the walls to the left, to the right and above): `nx`, `ny` points from the first to the second, the point is where they touch, `gap` how far apart they are beyond the film. */
	function addRow(a, b, nx, ny, px, py, gap, dt) {
		const s = solids;
		if (s.rows >= MOST_ROWS) { s.spilt += 1; return; }
		const i = s.rows, at = 6 * i, { rowJ, rowT } = s;
		if (a >= 0) {
			const rx = px - s.x[a], ry = py - s.y[a];
			rowJ[at] = -nx; rowJ[at + 1] = -ny; rowJ[at + 2] = -(rx * ny - ry * nx);
			rowT[at] = ny; rowT[at + 1] = -nx; rowT[at + 2] = -(rx * nx + ry * ny);
		} else { rowJ[at] = 0; rowJ[at + 1] = 0; rowJ[at + 2] = 0; rowT[at] = 0; rowT[at + 1] = 0; rowT[at + 2] = 0; }
		const rx = px - s.x[b], ry = py - s.y[b];
		rowJ[at + 3] = nx; rowJ[at + 4] = ny; rowJ[at + 5] = rx * ny - ry * nx;
		rowT[at + 3] = -ny; rowT[at + 4] = nx; rowT[at + 5] = rx * nx + ry * ny;
		s.rowA[i] = a; s.rowB[i] = b; s.rowGap[i] = gap; s.rowX[i] = px; s.rowY[i] = py;
		// Apart, they may close the gap and no more. In one another, they part at a fifth of the depth a step, and no faster than SOLID_OUT.
		s.rowWant[i] = gap > 0 ? -gap / dt : Math.min(SOLID_OUT, (0.2 * Math.max(0, -gap - SOLID_SLOP)) / dt);
		s.rowPush[i] = 0; s.rowSlide[i] = 0; s.rowHeld[i] = 0; s.rowStuck[i] = 0; s.rowTied[i] = 0;
		s.rows = i + 1;
	}

	/** How far block `b` lies outside the side of block `a` it is furthest outside of: into `apart`, with the side. Stops at the first side it lies further outside than `limit`. */
	function apartFrom(a, b, limit) {
		const { atX, atY, outX, outY, outD } = solids;
		const baseA = a * MOST_CORNERS, endA = baseA + solids.n[a], baseB = b * MOST_CORNERS, endB = baseB + solids.n[b];
		let best = -Infinity, at = baseA;
		for (let k = baseA; k < endA; k += 1) {
			let least = Infinity;
			for (let q = baseB; q < endB; q += 1) { const d = outX[k] * atX[q] + outY[k] * atY[q] - outD[k]; if (d < least) least = d; }
			if (least > best) { best = least; at = k; if (best > limit) break; }
		}
		apart.d = best; apart.k = at - baseA;
	}

	/**
	 * Where two blocks that lie apart are nearest one another: a corner of one and a point on a side of the other.
	 * Into `nearest` go the point on the first block, the point on the second, and how far apart they are.
	 */
	function nearestApart(a, b) {
		const { atX, atY } = solids, n = solids.n;
		let best = Infinity;
		for (let turn = 0; turn < 2; turn += 1) {
			const of = turn === 0 ? a : b, on = turn === 0 ? b : a, baseOf = of * MOST_CORNERS, baseOn = on * MOST_CORNERS;
			for (let k = baseOf, end = baseOf + n[of]; k < end; k += 1) {
				const vx = atX[k], vy = atY[k];
				for (let e = 0, sides = n[on]; e < sides; e += 1) {
					const x1 = atX[baseOn + e], y1 = atY[baseOn + e], ex = atX[baseOn + (e + 1) % sides] - x1, ey = atY[baseOn + (e + 1) % sides] - y1;
					let t = ((vx - x1) * ex + (vy - y1) * ey) / (ex * ex + ey * ey);
					t = t < 0 ? 0 : t > 1 ? 1 : t;
					const cx = x1 + t * ex, cy = y1 + t * ey, d2 = (vx - cx) * (vx - cx) + (vy - cy) * (vy - cy);
					if (d2 >= best) continue;
					best = d2;
					if (turn === 0) { nearest.ax = vx; nearest.ay = vy; nearest.bx = cx; nearest.by = cy; }
					else { nearest.ax = cx; nearest.ay = cy; nearest.bx = vx; nearest.by = vy; }
				}
			}
		}
		nearest.d = Math.sqrt(best);
	}

	/**
	 * The rows of this step: every corner of a block that is near a wall, and for every two blocks near one another
	 * the side of one that the other is furthest outside of, with the one or two points of the other's side that
	 * faces it (cut to the first side's length). "Near" is half a cell and what the two can travel in the step.
	 */
	function findRows(dt) {
		const s = solids, many = s.count, { atX, atY, outX, outY, n: sides } = s;
		s.rows = 0;
		let deepest = 0;
		// The joints first, so that they always find room: two rows each, along x and along y, that hold whichever way they are pushed.
		// (A turn of a step leaves the pin's two points a little apart: `drawJoints` puts them together again when the blocks have moved.)
		for (let j = 0; j < s.joints; j += 1) {
			const a = s.jointA[j], b = s.jointB[j];
			const bx = s.x[b] + s.jointBX[j] * s.cos[b] - s.jointBY[j] * s.sin[b], by = s.y[b] + s.jointBX[j] * s.sin[b] + s.jointBY[j] * s.cos[b];
			const ax = a < 0 ? s.jointAX[j] : s.x[a] + s.jointAX[j] * s.cos[a] - s.jointAY[j] * s.sin[a], ay = a < 0 ? s.jointAY[j] : s.y[a] + s.jointAX[j] * s.sin[a] + s.jointAY[j] * s.cos[a];
			const px = 0.5 * (ax + bx), py = 0.5 * (ay + by), ex = bx - ax, ey = by - ay;
			s.jointX[j] = px; s.jointY[j] = py; s.jointOff[j] = Math.sqrt(ex * ex + ey * ey);
			if (s.fixed[b] && (a < 0 || s.fixed[a])) continue;
			// (Record 80: the first joint of a pair that holds two blocks as one holds its point; the second then has one thing left to
			// hold, that the two do not turn against each other, and has one row for it. With two rows for each, one of the four said
			// what the other three had said, but for the rounding: ice held together at five places came out with speeds that were no numbers.)
			if (s.jointWeld[j] === 2) {
				const i = s.rows, at = 6 * i;
				addRow(a, b, 1, 0, px, py, 0, dt);
				if (s.rows === i) continue;
				s.rowJ[at] = 0; s.rowJ[at + 1] = 0; s.rowJ[at + 2] = -TURN_ARM; s.rowJ[at + 3] = 0; s.rowJ[at + 4] = 0; s.rowJ[at + 5] = TURN_ARM;
				s.rowTied[i] = 1; s.rowWant[i] = 0;
				continue;
			}
			for (let way = 0; way < 2; way += 1) {
				const i = s.rows;
				addRow(a < 0 ? -1 : a, b, way === 0 ? 1 : 0, way === 0 ? 0 : 1, px, py, 0, dt);
				if (s.rows === i) continue;
				s.rowTied[i] = 1; s.rowWant[i] = 0;
			}
		}
		const fall = Math.sqrt(s.gx * s.gx + s.gy * s.gy) * dt;
		for (let b = 0; b < many; b += 1) s.near2[b] = SOLID_NEAR + dt * (Math.sqrt(s.vx[b] * s.vx[b] + s.vy[b] * s.vy[b]) + Math.abs(s.spin[b]) * s.radius[b] + fall);
		for (let b = 0; b < many; b += 1) {
			if (s.fixed[b]) continue;
			const near = s.near2[b] + SOLID_FILM, radius = s.radius[b], base = b * MOST_CORNERS, end = base + sides[b];
			// (Record 91, `net`: the side walls are the box's, or in a box with a seam the nets a cell within the seam.)
			const left = net.left, right = net.right;
			if (s.x[b] - radius - left < near) for (let k = base; k < end; k += 1) if (atX[k] - left < near) { addRow(-2, b, 1, 0, atX[k], atY[k], atX[k] - left - SOLID_FILM, dt); if (left - atX[k] > deepest) deepest = left - atX[k]; }
			if (right - s.x[b] - radius < near) for (let k = base; k < end; k += 1) if (right - atX[k] < near) { addRow(-3, b, -1, 0, atX[k], atY[k], right - atX[k] - SOLID_FILM, dt); if (atX[k] - right > deepest) deepest = atX[k] - right; }
			if (s.y[b] - radius < near) for (let k = base; k < end; k += 1) if (atY[k] < near) { addRow(-1, b, 0, 1, atX[k], atY[k], atY[k] - SOLID_FILM, dt); if (-atY[k] > deepest) deepest = -atY[k]; }
			if (SIZE - s.y[b] - radius < near) for (let k = base; k < end; k += 1) if (SIZE - atY[k] < near) { addRow(-4, b, 0, -1, atX[k], atY[k], SIZE - atY[k] - SOLID_FILM, dt); if (atY[k] - SIZE > deepest) deepest = atY[k] - SIZE; }
		}
		for (let a = 0; a < many; a += 1) {
			for (let b = a + 1; b < many; b += 1) {
				if ((s.fixed[a] && s.fixed[b]) || s.tied[a * MOST_SOLIDS + b] !== 0) continue;
				const near = s.near2[a] + s.near2[b] + SOLID_FILM, far = s.radius[a] + s.radius[b] + near;
				const ox = s.x[b] - s.x[a], oy = s.y[b] - s.y[a];
				if (ox * ox + oy * oy >= far * far) continue;
				apartFrom(a, b, near);
				const fromA = apart.d, sideA = apart.k;
				if (fromA > near) continue;
				apartFrom(b, a, near);
				const fromB = apart.d, sideB = apart.k;
				if (fromB > near) continue;
				// The side to measure from: the first block's, unless the second's says clearly more (two faces that lie flat on one another say the same).
				const second = fromB > fromA + 0.1 * SOLID_SLOP, ref = second ? b : a, inc = second ? a : b;
				const k = ref * MOST_CORNERS + (second ? sideB : sideA), next = ref * MOST_CORNERS + ((second ? sideB : sideA) + 1) % sides[ref];
				const nx = outX[k], ny = outY[k], r1x = atX[k], r1y = atY[k];
				const length = (atX[next] - r1x) * -ny + (atY[next] - r1y) * nx;
				// The other block's side that faces this one most squarely.
				const baseI = inc * MOST_CORNERS, endI = baseI + sides[inc];
				let facingMost = Infinity, q = baseI;
				for (let e = baseI; e < endI; e += 1) { const d = outX[e] * nx + outY[e] * ny; if (d < facingMost) { facingMost = d; q = e; } }
				const q2 = baseI + (q - baseI + 1) % sides[inc];
				let p1x = atX[q], p1y = atY[q], p2x = atX[q2], p2y = atY[q2];
				let s1 = (p1x - r1x) * -ny + (p1y - r1y) * nx, s2 = (p2x - r1x) * -ny + (p2y - r1y) * nx;
				if ((s1 < 0 && s2 < 0) || (s1 > length && s2 > length)) {
					// The two face one another past the ends of their sides, corner to corner: one row, across the line between the nearest points.
					// (Without it two blocks that flew at one another corner first were 2 mm in one another before a row saw them.)
					nearestApart(a, b);
					const d = nearest.d;
					if (d > 1e-9 && d < near) addRow(a, b, (nearest.bx - nearest.ax) / d, (nearest.by - nearest.ay) / d, 0.5 * (nearest.ax + nearest.bx), 0.5 * (nearest.ay + nearest.by), d - SOLID_FILM, dt);
					continue;
				}
				if (s1 !== s2) {
					const dx = (p2x - p1x) / (s2 - s1), dy = (p2y - p1y) / (s2 - s1);
					const c1 = s1 < 0 ? 0 : s1 > length ? length : s1, c2 = s2 < 0 ? 0 : s2 > length ? length : s2;
					const m1x = p1x + (c1 - s1) * dx, m1y = p1y + (c1 - s1) * dy;
					p2x = p1x + (c2 - s1) * dx; p2y = p1y + (c2 - s1) * dy; p1x = m1x; p1y = m1y; s1 = c1; s2 = c2;
				}
				const d1 = (p1x - r1x) * nx + (p1y - r1y) * ny, d2 = (p2x - r1x) * nx + (p2y - r1y) * ny;
				// (The point is put halfway between the two faces. Two points closer together than a slop are one.)
				if (d1 < near) { addRow(ref, inc, nx, ny, p1x - 0.5 * d1 * nx, p1y - 0.5 * d1 * ny, d1 - SOLID_FILM, dt); if (-d1 > deepest) deepest = -d1; }
				if (d2 < near && Math.abs(s2 - s1) > SOLID_SLOP) { addRow(ref, inc, nx, ny, p2x - 0.5 * d2 * nx, p2y - 0.5 * d2 * ny, d2 - SOLID_FILM, dt); if (-d2 > deepest) deepest = -d2; }
			}
		}
		s.deepestNow = deepest;
		if (deepest > s.deepest) s.deepest = deepest;
	}

	/**
	 * A first reckoning of the rows without the liquid, the blocks one row after the other (projected Gauss-Seidel),
	 * with the pressure's push of the last step standing in for this step's. It says which rows push, to start
	 * from, and no more. Where a row pushes, the friction starts out holding, unless the two slid when the last
	 * step ended: the row along the face is held as the row across it is (`rowStuck`), and whether it holds is
	 * found with the pressure (`reviseRows`).
	 * (The pushes and the friction this reckoning leaves are not to be trusted. At a face that lies flat its two
	 * ends come out pulling against one another, a little unevenly: a pile crept sideways at millimetres a second
	 * with that friction put into the blocks' speeds. And where it took two blocks to strike one another hard, the
	 * friction that went with that push, kept while the push itself was solved anew, spun a block up to 500 rad/s.)
	 */
	function guessRows(dt) {
		const s = solids, rows = s.rows, dof = 3 * s.count, mu = s.friction;
		const { rowA, rowB, rowJ, rowT, rowWant, rowPush, rowSlide, rowOver, rowAlong, rowHeld, rowTied, per, free, force, speed: v } = s;
		if (rows === 0) return;
		for (let k = 0; k < dof; k += 1) v[k] = free[k] + dt * per[k] * force[k];
		for (let i = 0; i < rows; i += 1) {
			const at = 6 * i, a = 3 * rowA[i], b = 3 * rowB[i];
			let across = rowJ[at + 3] * rowJ[at + 3] * per[b] + rowJ[at + 4] * rowJ[at + 4] * per[b + 1] + rowJ[at + 5] * rowJ[at + 5] * per[b + 2];
			let along = rowT[at + 3] * rowT[at + 3] * per[b] + rowT[at + 4] * rowT[at + 4] * per[b + 1] + rowT[at + 5] * rowT[at + 5] * per[b + 2];
			if (a >= 0) {
				across += rowJ[at] * rowJ[at] * per[a] + rowJ[at + 1] * rowJ[at + 1] * per[a + 1] + rowJ[at + 2] * rowJ[at + 2] * per[a + 2];
				along += rowT[at] * rowT[at] * per[a] + rowT[at + 1] * rowT[at + 1] * per[a + 1] + rowT[at + 2] * rowT[at + 2] * per[a + 2];
			}
			rowOver[i] = across > 0 ? 1 / across : 0; rowAlong[i] = along > 0 ? 1 / along : 0;
		}
		for (let round = 0; round < 20; round += 1) {
			for (let i = 0; i < rows; i += 1) {
				const at = 6 * i, a = 3 * rowA[i], b = 3 * rowB[i];
				let next = 0, more = 0;
				// (A joint's row has no friction, and holds whichever way it is pushed.)
				if (rowTied[i] === 0) {
					let slip = rowT[at + 3] * v[b] + rowT[at + 4] * v[b + 1] + rowT[at + 5] * v[b + 2];
					if (a >= 0) slip += rowT[at] * v[a] + rowT[at + 1] * v[a + 1] + rowT[at + 2] * v[a + 2];
					const most = mu * rowPush[i];
					next = rowSlide[i] - slip * rowAlong[i];
					if (next > most) next = most; else if (next < -most) next = -most;
					more = next - rowSlide[i];
					rowSlide[i] = next;
					if (more !== 0) {
						v[b] += per[b] * rowT[at + 3] * more; v[b + 1] += per[b + 1] * rowT[at + 4] * more; v[b + 2] += per[b + 2] * rowT[at + 5] * more;
						if (a >= 0) { v[a] += per[a] * rowT[at] * more; v[a + 1] += per[a + 1] * rowT[at + 1] * more; v[a + 2] += per[a + 2] * rowT[at + 2] * more; }
					}
				}
				let parting = rowJ[at + 3] * v[b] + rowJ[at + 4] * v[b + 1] + rowJ[at + 5] * v[b + 2];
				if (a >= 0) parting += rowJ[at] * v[a] + rowJ[at + 1] * v[a + 1] + rowJ[at + 2] * v[a + 2];
				next = rowPush[i] + (rowWant[i] - parting) * rowOver[i];
				if (next < 0 && rowTied[i] === 0) next = 0;
				more = next - rowPush[i];
				rowPush[i] = next;
				if (more !== 0) {
					v[b] += per[b] * rowJ[at + 3] * more; v[b + 1] += per[b + 1] * rowJ[at + 4] * more; v[b + 2] += per[b + 2] * rowJ[at + 5] * more;
					if (a >= 0) { v[a] += per[a] * rowJ[at] * more; v[a + 1] += per[a + 1] * rowJ[at + 1] * more; v[a + 2] += per[a + 2] * rowJ[at + 2] * more; }
				}
			}
		}
		const rowStuck = s.rowStuck;
		const rowGap = s.rowGap;
		const slides = s.slides;
		for (let i = 0; i < rows; i += 1) {
			if (rowTied[i] !== 0) { rowHeld[i] = 1; rowStuck[i] = 0; rowSlide[i] = 0; continue; }
			rowHeld[i] = rowPush[i] > 0 && rowGap[i] < SOLID_TOUCH ? 1 : 0; rowStuck[i] = rowHeld[i] && slides[(rowA[i] + 4) * MOST_SOLIDS + rowB[i]] === 0 ? 1 : 0; rowSlide[i] = 0;
			// (Record 86, beside a bag: a row that the blocks would close within the step is held ahead of its touching, to close and no
			// more (`holdRows`). Until they touch, no friction holds along it.)
			if (bag.on && rowPush[i] > 0 && !(rowGap[i] < SOLID_TOUCH)) rowHeld[i] = 1;
		}
	}

	/**
	 * With the rows that are held: the speeds the blocks have ahead of the pressure (`ahead`) and what a push by
	 * the pressure does to them (`give`, with the step and the cells' size in it). The held rows are `N V = 0`:
	 * across a face that is held the two blocks do not close or part, along one whose friction holds they do not
	 * slide. With `K = N M^-1 N^T`, a push `f` leaves `V = P (free + M^-1 f)` with `P = 1 - M^-1 N^T K^-1 N`: so
	 * `W = M^-1 - M^-1 N^T K^-1 N M^-1`, which is symmetric and takes nothing the liquid could use against it.
	 * `K` is factored as `L L^T` (kept in `lower` for `rowPushes`); rows that say the same thing twice, as the
	 * two ends of a face that lies flat do under a turn they cannot make, are told apart by a part in 10^8.
	 */
	function holdRows(dt) {
		const s = solids, dof = 3 * s.count, rows = s.rows, scale = dt * H * H;
		const { rowA, rowB, rowJ, rowT, rowHeld, rowStuck, heldRow, per, free, ahead, give, need, lower, tie, half } = s;
		// The rows across the faces first, then the rows along them where the friction holds (`MOST_ROWS` further on).
		let m = 0;
		for (let i = 0; i < rows; i += 1) if (rowHeld[i]) { heldRow[m] = i; m += 1; }
		for (let i = 0; i < rows; i += 1) if (rowHeld[i] && rowStuck[i]) { heldRow[m] = MOST_ROWS + i; m += 1; }
		s.held = m;
		give.fill(0, 0, dof * dof);
		for (let k = 0; k < dof; k += 1) { give[k * dof + k] = scale * per[k]; ahead[k] = free[k]; }
		if (m === 0) return;
		tie.fill(0, 0, m * dof);
		for (let r = 0; r < m; r += 1) {
			const along = heldRow[r] >= MOST_ROWS, i = along ? heldRow[r] - MOST_ROWS : heldRow[r], of = along ? rowT : rowJ, at = 6 * i, a = 3 * rowA[i], b = 3 * rowB[i], to = r * dof;
			tie[to + b] = of[at + 3] * per[b]; tie[to + b + 1] = of[at + 4] * per[b + 1]; tie[to + b + 2] = of[at + 5] * per[b + 2];
			let short = -(of[at + 3] * free[b] + of[at + 4] * free[b + 1] + of[at + 5] * free[b + 2]);
			if (a >= 0) {
				tie[to + a] = of[at] * per[a]; tie[to + a + 1] = of[at + 1] * per[a + 1]; tie[to + a + 2] = of[at + 2] * per[a + 2];
				short -= of[at] * free[a] + of[at + 1] * free[a + 1] + of[at + 2] * free[a + 2];
			}
			// (Record 86, beside a bag: a row held ahead of its touching closes its gap in this step and no more, `N V = -gap / dt`. Left to
			// `finishSolids`, as it is without a bag, the block was stopped after the membranes had moved with it: a block that a bag
			// carried against a wall at 1.5 m/s lay 4 mm in the bag.)
			if (bag.on && !along && s.rowTied[i] === 0 && s.rowGap[i] >= SOLID_TOUCH) short += s.rowWant[i];
			need[r] = short;
		}
		for (let r = 0; r < m; r += 1) {
			const to = r * dof;
			for (let c = 0; c <= r; c += 1) {
				const along = heldRow[c] >= MOST_ROWS, i = along ? heldRow[c] - MOST_ROWS : heldRow[c], of = along ? rowT : rowJ, at = 6 * i, a = 3 * rowA[i], b = 3 * rowB[i];
				let sum = tie[to + b] * of[at + 3] + tie[to + b + 1] * of[at + 4] + tie[to + b + 2] * of[at + 5];
				if (a >= 0) sum += tie[to + a] * of[at] + tie[to + a + 1] * of[at + 1] + tie[to + a + 2] * of[at + 2];
				lower[r * m + c] = sum;
			}
			lower[r * m + r] *= 1 + 1e-8;
		}
		// Cholesky, in place, row by row. A pivot that rounding has left at nothing stands for a row that says nothing new: it is taken out.
		for (let r = 0; r < m; r += 1) {
			for (let c = 0; c <= r; c += 1) {
				let sum = lower[r * m + c];
				for (let e = 0; e < c; e += 1) sum -= lower[r * m + e] * lower[c * m + e];
				if (c < r) lower[r * m + c] = lower[c * m + c] > 0 ? sum / lower[c * m + c] : 0;
				else lower[r * m + r] = sum > 0 ? Math.sqrt(sum) : 0;
			}
		}
		// The rows' pushes without the liquid, `K^-1 need`, and the speeds with them.
		const push = s.mu;
		for (let r = 0; r < m; r += 1) { let sum = need[r]; for (let e = 0; e < r; e += 1) sum -= lower[r * m + e] * push[e]; push[r] = lower[r * m + r] > 0 ? sum / lower[r * m + r] : 0; }
		for (let r = m - 1; r >= 0; r -= 1) { let sum = push[r]; for (let e = r + 1; e < m; e += 1) sum -= lower[e * m + r] * push[e]; push[r] = lower[r * m + r] > 0 ? sum / lower[r * m + r] : 0; }
		for (let r = 0; r < m; r += 1) {
			const to = r * dof, by = push[r];
			if (heldRow[r] >= MOST_ROWS) s.rowSlide[heldRow[r] - MOST_ROWS] = by; else s.rowPush[heldRow[r]] = by;
			for (let k = 0; k < dof; k += 1) ahead[k] += tie[to + k] * by;
		}
		// `half = L^-1 N M^-1`, a column at a time; then `W = M^-1 - half^T half`.
		for (let k = 0; k < dof; k += 1) {
			for (let r = 0; r < m; r += 1) { let sum = tie[r * dof + k]; for (let e = 0; e < r; e += 1) sum -= lower[r * m + e] * half[e * dof + k]; half[r * dof + k] = lower[r * m + r] > 0 ? sum / lower[r * m + r] : 0; }
		}
		for (let k = 0; k < dof; k += 1) {
			for (let q = 0; q <= k; q += 1) {
				let sum = 0;
				for (let r = 0; r < m; r += 1) sum += half[r * dof + k] * half[r * dof + q];
				give[k * dof + q] -= scale * sum;
				if (q < k) give[q * dof + k] -= scale * sum;
			}
		}
	}

	/**
	 * Liquid that blocks have shut in: cells that carry pressure and have no way, from cell to cell, to one that
	 * carries none (the air, or a cell let go). The pressure of such a pocket is the liquid's guess: whatever the
	 * cells ask for together (see `volumeSeconds`) has nowhere to go, and where the blocks around it are held the
	 * equation has no answer at all (a pocket of two cells between two blocks that touched came out at 10^11 Pa and
	 * threw them across the box). So one cell of every pocket is let go before each solve: the pocket's pressure
	 * is counted from there, and what it asks for leaves by that cell. Returns how many were.
	 */
	function ventPockets() {
		const { held, p } = cells, uk = U.k, vk = V.k, { reached, queue } = solids;
		let count = 0, tail = 0;
		for (let j = 0; j < N; j += 1) {
			for (let i = 0; i < N; i += 1) {
				const c = j * N + i;
				reached[c] = 0;
				if (!held[c]) continue;
				count += 1;
				if ((i > 0 && !held[c - 1] && uk[j * (N + 1) + i] > 0) || (i < N - 1 && !held[c + 1] && uk[j * (N + 1) + i + 1] > 0) || (j > 0 && !held[c - N] && vk[j * N + i] > 0) || (j < N - 1 && !held[c + N] && vk[(j + 1) * N + i] > 0)) { reached[c] = 1; queue[tail] = c; tail += 1; }
			}
		}
		let head = 0, vented = 0, scan = 0;
		for (;;) {
			while (head < tail) {
				const c = queue[head], i = c % N, j = (c - i) / N;
				head += 1;
				if (i > 0 && held[c - 1] && !reached[c - 1] && uk[j * (N + 1) + i] > 0) { reached[c - 1] = 1; queue[tail] = c - 1; tail += 1; }
				if (i < N - 1 && held[c + 1] && !reached[c + 1] && uk[j * (N + 1) + i + 1] > 0) { reached[c + 1] = 1; queue[tail] = c + 1; tail += 1; }
				if (j > 0 && held[c - N] && !reached[c - N] && vk[j * N + i] > 0) { reached[c - N] = 1; queue[tail] = c - N; tail += 1; }
				if (j < N - 1 && held[c + N] && !reached[c + N] && vk[(j + 1) * N + i] > 0) { reached[c + N] = 1; queue[tail] = c + N; tail += 1; }
			}
			if (tail >= count) break;
			// The next cell that nothing has reached is let go, and what lies behind it is reached from it.
			while (scan < N * N && (!held[scan] || reached[scan])) scan += 1;
			if (scan >= N * N) break;
			held[scan] = 0; p[scan] = 0; count -= 1; vented += 1;
			const i = scan % N, j = (scan - i) / N;
			if (i > 0 && held[scan - 1] && !reached[scan - 1] && uk[j * (N + 1) + i] > 0) { reached[scan - 1] = 1; queue[tail] = scan - 1; tail += 1; }
			if (i < N - 1 && held[scan + 1] && !reached[scan + 1] && uk[j * (N + 1) + i + 1] > 0) { reached[scan + 1] = 1; queue[tail] = scan + 1; tail += 1; }
			if (j > 0 && held[scan - N] && !reached[scan - N] && vk[j * N + i] > 0) { reached[scan - N] = 1; queue[tail] = scan - N; tail += 1; }
			if (j < N - 1 && held[scan + N] && !reached[scan + N] && vk[(j + 1) * N + i] > 0) { reached[scan + N] = 1; queue[tail] = scan + N; tail += 1; }
		}
		solids.vented += vented;
		return vented;
	}

	/** Puts into the cells' right-hand sides what the blocks sweep out of them at the speeds they have ahead of the pressure (`sign` 1), or takes it out again (-1). */
	function askSolids(sign) {
		const s = solids, { sweptFrom, sweptCell, sweptX, sweptY, sweptT, ahead } = s, fluid = cells.fluid, rhs = cells.rhs;
		for (let b = 0; b < s.count; b += 1) {
			const vx = sign * ahead[3 * b], vy = sign * ahead[3 * b + 1], spin = sign * ahead[3 * b + 2];
			if (vx === 0 && vy === 0 && spin === 0) continue;
			for (let e = sweptFrom[b], end = sweptFrom[b + 1]; e < end; e += 1) { const c = sweptCell[e]; if (fluid[c]) rhs[c] -= sweptX[e] * vx + sweptY[e] * vy + sweptT[e] * spin; }
		}
	}

	/**
	 * The lift the grid misses (record 71). The pressure pushes a block through the cells its sides pass through, each with the one
	 * pressure it has, which is the pressure at its middle. In liquid at rest the pressure grows with the depth, so a side that
	 * lies below the middle of its cell is pushed too little and one above it too much: summed over the block, the lift is that
	 * of as many rows of cells as the block's sides lie apart, not that of the block. For a block of many cells the difference is
	 * small. A link of a strand is a cell and a half thick, and its lift was a third too small or too large by where on the grid
	 * it lay (two thirds or four thirds of the weight of the liquid it displaces, lying level): more than what a link weighs in
	 * water, so that a chain under water never came to rest, and a block as heavy as water hung on a line of the grid, trembling.
	 *   So the rest is added here, as a force of the block's own like its weight: along every side, cell by cell, the pressure
	 * that the liquid at rest has there beyond the cell's (its density times gravity times how far the place lies from the
	 * middle of the cell, along gravity), summed with Simpson's rule, which is exact for it, torque included. With this a block
	 * in liquid at rest is lifted by the weight of the liquid it displaces wherever it lies, and by nothing sideways. Where
	 * the liquid ends inside a cell the pressure does not fall below nothing. The liquid is not pushed back by this part: at
	 * rest its cells are in balance without it.
	 *   Of a strand's links, the sides as they are laid: cut where a joint cuts them (`cutAtJoints`).
	 */
	function buoySolids() {
		const s = solids, { atX, atY, outX, outY, outD, buoy } = s, fluid = cells.fluid, density = cells.density, p = cells.p, gx = s.gx, gy = s.gy;
		// (Record 87: under a sealed body of gas the liquid's pressure ends at the body's, not at nothing. By cell: the pressure of the
		// body along it, as the last step left it; of the air outside, none.)
		const gassy = options.atmosphere > 0 && !bag.on && bodies.edges > 0, gasOver = s.gasOver;
		if (gassy) { const { edgeCell, edgeBody, pressure } = bodies; gasOver.fill(0); for (let e = 0; e < bodies.edges; e += 1) gasOver[edgeCell[e]] = pressure[edgeBody[e]]; }
		for (let b = 0; b < s.count; b += 1) {
			const at = 3 * b;
			buoy[at] = 0; buoy[at + 1] = 0; buoy[at + 2] = 0;
			if (s.fixed[b]) continue;
			const base = b * MOST_CORNERS, sides = s.n[b], last = base + sides + s.cuts[b], cx = s.x[b], cy = s.y[b];
			let fx = 0, fy = 0, turn = 0;
			for (let k = 0; k < sides; k += 1) {
				const x0 = atX[base + k], y0 = atY[base + k], next = base + (k + 1 === sides ? 0 : k + 1), dx = atX[next] - x0, dy = atY[next] - y0;
				const length = Math.sqrt(dx * dx + dy * dy), nx = outX[base + k], ny = outY[base + k];
				if (!(length > 0)) continue;
				// The part of the side that the joints leave.
				let from = 0, to = 1;
				for (let q = base + sides; q < last && to > from; q += 1) {
					const d0 = outX[q] * x0 + outY[q] * y0 - outD[q], d1 = d0 + outX[q] * dx + outY[q] * dy;
					if (d0 > 0 && d1 > 0) to = from;
					else if (d0 > 0) { const t = d0 / (d0 - d1); if (t > from) from = t; }
					else if (d1 > 0) { const t = d0 / (d0 - d1); if (t < to) to = t; }
				}
				// From one line of the grid to the next.
				for (let guard = 0; to - from > 1e-9 && guard < 4 * N; guard += 1) {
					let until = to;
					if (dx > 1e-12 || dx < -1e-12) {
						const x = (x0 + from * dx) * PER_H;
						let line = dx > 0 ? Math.floor(x + 1e-7) + 1 : Math.ceil(x - 1e-7) - 1, t = (line * H - x0) / dx;
						if (t <= from + 1e-9) { line += dx > 0 ? 1 : -1; t = (line * H - x0) / dx; }
						if (t < until) until = t;
					}
					if (dy > 1e-12 || dy < -1e-12) {
						const y = (y0 + from * dy) * PER_H;
						let line = dy > 0 ? Math.floor(y + 1e-7) + 1 : Math.ceil(y - 1e-7) - 1, t = (line * H - y0) / dy;
						if (t <= from + 1e-9) { line += dy > 0 ? 1 : -1; t = (line * H - y0) / dy; }
						if (t < until) until = t;
					}
					const middle = 0.5 * (from + until), mx = x0 + middle * dx, my = y0 + middle * dy, i = Math.floor(mx * PER_H), j = Math.floor(my * PER_H);
					if (i >= 0 && i < N && j >= 0 && j < N && fluid[j * N + i]) {
						const c = j * N + i, heavy = density[c], over = gassy ? p[c] - gasOver[c] : p[c], least = over > 0 ? -over : -Infinity, mid = (i + 0.5) * H, level = (j + 0.5) * H;
						const ax = x0 + from * dx, ay = y0 + from * dy, bx = x0 + until * dx, by = y0 + until * dy;
						let qa = heavy * (gx * (ax - mid) + gy * (ay - level)), qm = heavy * (gx * (mx - mid) + gy * (my - level)), qb = heavy * (gx * (bx - mid) + gy * (by - level));
						if (qa < least) qa = least; if (qm < least) qm = least; if (qb < least) qb = least;
						const piece = ((until - from) * length) / 6, push = -piece * (qa + 4 * qm + qb);
						fx += push * nx; fy += push * ny;
						turn -= piece * (qa * ((ax - cx) * ny - (ay - cy) * nx) + 4 * qm * ((mx - cx) * ny - (my - cy) * nx) + qb * ((bx - cx) * ny - (by - cy) * nx));
					}
					from = until;
				}
			}
			buoy[at] = fx; buoy[at + 1] = fy; buoy[at + 2] = turn;
		}
	}

	/**
	 * What the blocks are about to do in this step, before the pressure is solved: the speeds gravity and a pull
	 * leave them with, the rows, the guess at which of them push, and what follows from that for the system.
	 */
	function solidsAhead(dt) {
		const s = solids, many = s.count, fluid = cells.fluid;
		const { per, free, sweptFrom, sweptCell } = s;
		let stiff = false;
		const u = U.value, v = V.value, uOpen = wall.uOpen, vOpen = wall.vOpen;
		// A joint that turns back to the angle it was made at: a spring on the turn of one block against the other, and a brake on how
		// fast it changes. No stiffer than a step can follow (a spring a step cannot follow swings up, not down).
		// (In a chain every joint's spring pulls on two links, and the links between two joints are pulled twice: a quarter of what one
		// joint alone could follow.)
		const jointTurn = s.jointTurn, buoy = s.buoy;
		jointTurn.fill(0, 0, many);
		if (s.buoyant) buoySolids();
		for (let j = 0; j < s.joints; j += 1) {
			if (!(s.jointBend[j] > 0) && !(s.jointDamp[j] > 0)) continue;
			const a = s.jointA[j], b = s.jointB[j], ca = a < 0 ? 1 : s.cos[a], sa = a < 0 ? 0 : s.sin[a];
			const cosTurn = s.cos[b] * ca + s.sin[b] * sa, sinTurn = s.sin[b] * ca - s.cos[b] * sa;
			const sinOff = sinTurn * s.jointCos[j] - cosTurn * s.jointSin[j], cosOff = cosTurn * s.jointCos[j] + sinTurn * s.jointSin[j];
			const off = cosOff > 0 ? sinOff : sinOff < 0 ? -1 : 1;
			let least = s.fixed[b] ? Infinity : s.inertia[b];
			if (a >= 0 && !s.fixed[a] && s.inertia[a] < least) least = s.inertia[a];
			if (!(least < Infinity)) continue;
			const spring = Math.min(s.jointBend[j], (0.2 * least) / (dt * dt)), brake = Math.min(s.jointDamp[j], (0.25 * least) / dt);
			const torque = -spring * off - brake * (s.spin[b] - (a < 0 ? 0 : s.spin[a]));
			jointTurn[b] += torque;
			if (a >= 0) jointTurn[a] -= torque;
		}
		for (let b = 0; b < many; b += 1) {
			const k = 3 * b;
			if (s.fixed[b]) { per[k] = 0; per[k + 1] = 0; per[k + 2] = 0; free[k] = 0; free[k + 1] = 0; free[k + 2] = 0; continue; }
			// How much of the block's outline is wet, and how the liquid along it moves (the cells' own faces, by their open shares).
			let wet = 0, flowX = 0, flowY = 0;
			for (let e = sweptFrom[b], end = sweptFrom[b + 1]; e < end; e += 1) {
				const c = sweptCell[e];
				if (!fluid[c]) continue;
				const i = c % N, j = (c - i) / N, west = j * (N + 1) + i, south = j * N + i;
				const acrossX = uOpen[west] + uOpen[west + 1], acrossY = vOpen[south] + vOpen[south + N];
				wet += 1;
				if (acrossX > 0) flowX += (uOpen[west] * u[west] + uOpen[west + 1] * u[west + 1]) / acrossX;
				if (acrossY > 0) flowY += (vOpen[south] * v[south] + vOpen[south + N] * v[south + N]) / acrossY;
			}
			if (wet > 0) { stiff = true; flowX /= wet; flowY /= wet; }
			// The liquid slides along a block freely, and what is solved here knows no other way for it to hold a block back. So a wet
			// block is slowed towards the liquid around it, and its spin towards none, the faster the faster it moves through the liquid.
			const all = sweptFrom[b + 1] - sweptFrom[b], share = all > 0 ? wet / all : 0;
			const through = Math.sqrt((s.vx[b] - flowX) ** 2 + (s.vy[b] - flowY) ** 2), round = Math.abs(s.spin[b]) * s.radius[b];
			const slowed = 1 + dt * s.drag * share * (1 + through / SOLID_DRAG_AT), spun = 1 + dt * s.drag * share * (1 + round / SOLID_DRAG_AT);
			per[k] = s.perMass[b] / slowed; per[k + 1] = s.perMass[b] / slowed; per[k + 2] = s.perInertia[b] / spun;
			let ax = s.gx + buoy[k] * s.perMass[b], ay = s.gy + buoy[k + 1] * s.perMass[b], turn = (jointTurn[b] + buoy[k + 2]) * s.perInertia[b];
			if (s.pulled[b]) {
				// A pull: a spring from the point of the block that is held to where it is pulled, as stiff as lets it follow a finger, and damped so that it does not swing.
				const cos = s.cos[b], sin = s.sin[b], rx = s.gripX[b] * cos - s.gripY[b] * sin, ry = s.gripX[b] * sin + s.gripY[b] * cos;
				// (Record 91: in a box with a seam the pull goes the short way round.)
				let far = s.pullX[b] - s.x[b] - rx;
				if (ring.on) far -= SIZE * Math.round(far / SIZE);
				let fx = 2500 * far - 100 * (s.vx[b] - s.spin[b] * ry), fy = 2500 * (s.pullY[b] - s.y[b] - ry) - 100 * (s.vy[b] + s.spin[b] * rx);
				const size = Math.sqrt(fx * fx + fy * fy), most = 100;
				if (size > most) { fx *= most / size; fy *= most / size; }
				// (Record 80: what is held together is drawn as one. The pull is for the weight of all of it, not of the block that the finger is on.)
				// (Record 87: by the blocks as they are held together now. The labels were those of the last time blocks were held together or
				// parted: a block added since had the label its place last had, in this box or in the box before it, and its weight was
				// counted with a body it was no part of.)
				if (s.welded) { const of = bodiesOf(); let all = 0; for (let q = 0; q < many; q += 1) if (of[q] === of[b]) all += s.mass[q]; const times = all / s.mass[b]; fx *= times; fy *= times; }
				ax += fx; ay += fy; turn += (rx * fy - ry * fx) * s.mass[b] * s.perInertia[b] - 10 * s.spin[b];
			}
			free[k] = (s.vx[b] + dt * ax + (slowed - 1) * flowX) / slowed; free[k + 1] = (s.vy[b] + dt * ay + (slowed - 1) * flowY) / slowed; free[k + 2] = (s.spin[b] + dt * turn) / spun;
		}
		s.stiff = stiff;
		findRows(dt);
		guessRows(dt);
		holdRows(dt);
		// (Record 87: among bodies of gas the blocks are ahead by other speeds and answer a push another way. See `blocksAmongBodies`.)
		if (options.atmosphere > 0 && !bag.on) blocksAmongBodies(); else s.among = false;
		askSolids(1);
	}

	/**
	 * (Record 87.) Blocks among bodies of gas. A sealed body's pressure pushes a block through the cells of the body that the block's
	 * sides pass through, as a liquid's pressure does through a liquid's cells; and a block that moves makes room in the body or takes
	 * it, which is in the body's row. With `s_b` what a unit of each of the blocks' speeds sweeps out of body b's cells, the blocks'
	 * speeds are `V = ahead + give (S^T p + sum s_b p_b)`, and the row of body b is `diag p_b - sum k p_c + s_b . V = row`.
	 *   Taking the bodies out of the system first leaves the blocks as `solve` knows them, with other speeds ahead, another answer
	 * to a push, and more cells in what they sweep (those along the bodies, which `solidsTimes` and `solve` add):
	 * `give' = give - W T^-1 W^T` and `ahead' = ahead + W T^-1 (row - s . ahead)`, with `W = give s` (a column a body) and
	 * `T = diag + s^T W` over the bodies that blocks sweep, which is small, symmetric and positive. As the wheel among bodies
	 * (`wheelAmongBodies`), with as many speeds as the blocks have.
	 *   The air outside is at no pressure and needs none of this, and a gap without gas is liquid to the pressure. In a sealed box
	 * the air has the room that liquid and blocks leave it, whatever the blocks do: a block let into the water of a sealed box
	 * takes as much room from the air as the water it lifts, and leaves the air as much.
	 */
	function blocksAmongBodies() {
		const s = solids, many = s.count, dof = 3 * many, { sweptFrom, sweptCell, sweptX, sweptY, sweptT, give, ahead, amongOf, amongAt, amongSwept: sw, amongGives: W, amongT: T, amongAhead, amongDot: u } = s;
		const { label, state, diag, row } = bodies, count = bodies.count;
		for (let m = 0; m < s.amongMany; m += 1) amongAt[amongOf[m]] = -1;
		s.among = false; s.amongMany = 0;
		if (count === 0 || many === 0) return;
		let m = 0;
		for (let q = 0; q < many; q += 1) {
			for (let e = sweptFrom[q], end = sweptFrom[q + 1]; e < end; e += 1) {
				const b = label[sweptCell[e]];
				// (A body that nothing ties to the liquid and that holds no gas has no row to speak of.)
				if (!(b > 0) || state[b] !== 0 || !(diag[b] > 0)) continue;
				let at = amongAt[b];
				if (at < 0) { at = m; amongAt[b] = at; amongOf[at] = b; sw.fill(0, at * MOST_DOF, at * MOST_DOF + dof); m += 1; }
				const to = at * MOST_DOF + 3 * q;
				sw[to] += sweptX[e]; sw[to + 1] += sweptY[e]; sw[to + 2] += sweptT[e];
			}
		}
		s.amongMany = m;
		if (m === 0) return;
		// `W = give s`, a column a body; `T = diag + s^T W`; and `row - s . ahead`.
		for (let a = 0; a < m; a += 1) {
			const from = a * MOST_DOF;
			let before = 0;
			for (let k = 0; k < dof; k += 1) { let sum = 0; for (let q = 0, line = k * dof; q < dof; q += 1) sum += give[line + q] * sw[from + q]; W[from + k] = sum; before += sw[from + k] * ahead[k]; }
			u[a] = row[amongOf[a]] - before;
		}
		for (let a = 0; a < m; a += 1) for (let c = 0; c <= a; c += 1) { let sum = a === c ? diag[amongOf[a]] : 0; for (let k = 0; k < dof; k += 1) sum += sw[a * MOST_DOF + k] * W[c * MOST_DOF + k]; T[a * m + c] = sum; }
		// Cholesky, in place (the lower half; the diagonal kept as its inverse).
		for (let a = 0; a < m; a += 1) {
			for (let c = 0; c <= a; c += 1) {
				let sum = T[a * m + c];
				for (let e = 0; e < c; e += 1) sum -= T[a * m + e] * T[c * m + e];
				if (c < a) T[a * m + c] = sum * T[c * m + c];
				else T[a * m + a] = 1 / Math.sqrt(sum > 0 ? sum : diag[amongOf[a]]);
			}
		}
		// `ahead' = ahead + W T^-1 (row - s . ahead)`.
		amongSolve(u, m);
		for (let a = 0; a < m; a += 1) { const by = u[a]; if (by === 0) continue; for (let k = 0, from = a * MOST_DOF; k < dof; k += 1) ahead[k] += W[from + k] * by; }
		// `give' = give - W T^-1 W^T`: with `Y = L^-1 W^T` (a row a body), `give - Y^T Y`. Kept in `amongGives`' place row by row.
		for (let k = 0; k < dof; k += 1) {
			for (let a = 0; a < m; a += 1) { let sum = W[a * MOST_DOF + k]; for (let e = 0; e < a; e += 1) sum -= T[a * m + e] * u[e]; u[a] = sum * T[a * m + a]; }
			for (let a = 0; a < m; a += 1) W[a * MOST_DOF + k] = u[a];
		}
		for (let k = 0; k < dof; k += 1) {
			for (let q = 0; q <= k; q += 1) {
				let sum = 0;
				for (let a = 0; a < m; a += 1) sum += W[a * MOST_DOF + k] * W[a * MOST_DOF + q];
				give[k * dof + q] -= sum;
				if (q < k) give[q * dof + k] -= sum;
			}
		}
		// What the blocks sweep out of each body at the speeds they are now ahead by, for the cells' right-hand sides (`solve`).
		for (let a = 0; a < m; a += 1) { let sum = 0; for (let k = 0, from = a * MOST_DOF; k < dof; k += 1) sum += sw[from + k] * ahead[k]; amongAhead[a] = sum; }
		s.among = true;
		// (A block that only gas touches is part of the system all the same: it moves the gas of one body against another's.)
		s.stiff = true;
	}
	/** `T^-1 v`, in place, with what `blocksAmongBodies` left of `T`. */
	function amongSolve(v, m) {
		const T = solids.amongT;
		for (let a = 0; a < m; a += 1) { let sum = v[a]; for (let e = 0; e < a; e += 1) sum -= T[a * m + e] * v[e]; v[a] = sum * T[a * m + a]; }
		for (let a = m - 1; a >= 0; a -= 1) { let sum = v[a]; for (let e = a + 1; e < m; e += 1) sum -= T[e * m + a] * v[e]; v[a] = sum * T[a * m + a]; }
	}
	/**
	 * (Record 87.) Among bodies of gas, what the cells along the swept bodies add to `S^T v` for the blocks: into `dot`, by
	 * `sum k v` over each body's cells (`amongDot`, in the order of `amongOf`). `v` by the solver's list (`slots` true) or by cell.
	 */
	function amongGather(v, slots, dot) {
		const s = solids, m = s.amongMany, dof = 3 * s.count, { amongAt, amongOf, amongSwept: sw, amongDot: sum } = s;
		const { edgeCell, edgeSlot, edgeBody, edgeK, diag } = bodies;
		sum.fill(0, 0, m);
		for (let e = 0; e < bodies.edges; e += 1) { const at = amongAt[edgeBody[e]]; if (at >= 0) sum[at] += edgeK[e] * v[slots ? edgeSlot[e] : edgeCell[e]]; }
		for (let a = 0; a < m; a += 1) { const by = sum[a] / diag[amongOf[a]]; if (by === 0) continue; for (let k = 0, from = a * MOST_DOF; k < dof; k += 1) dot[k] += sw[from + k] * by; }
	}

	/**
	 * The blocks' part of the system times a vector: `S give S^T v` is added to `out` (`sign` 1) or taken from it
	 * (-1), and the vector's product with it is returned. `v` and `out` are in the order of the solver's list of
	 * `count` cells; a cell that carries no pressure has its place at `count`, where `v` is zero.
	 */
	function solidsTimes(v, out, sign, count) {
		const s = solids, many = s.count, dof = 3 * many, { sweptFrom, sweptSlot, sweptX, sweptY, sweptT, dot, got, give } = s;
		for (let b = 0; b < many; b += 1) {
			let fx = 0, fy = 0, ft = 0;
			for (let e = sweptFrom[b], end = sweptFrom[b + 1]; e < end; e += 1) { const vm = v[sweptSlot[e]]; fx += sweptX[e] * vm; fy += sweptY[e] * vm; ft += sweptT[e] * vm; }
			dot[3 * b] = fx; dot[3 * b + 1] = fy; dot[3 * b + 2] = ft;
		}
		// (Record 87, among bodies of gas: with the cells along the bodies the blocks sweep.)
		if (s.among) amongGather(v, true, dot);
		for (let k = 0; k < dof; k += 1) { let sum = 0; for (let q = 0, row = k * dof; q < dof; q += 1) sum += give[row + q] * dot[q]; got[k] = sum; }
		let product = 0;
		for (let b = 0; b < many; b += 1) {
			const gx = sign * got[3 * b], gy = sign * got[3 * b + 1], gt = sign * got[3 * b + 2];
			if (gx === 0 && gy === 0 && gt === 0) continue;
			for (let e = sweptFrom[b], end = sweptFrom[b + 1]; e < end; e += 1) {
				const m = sweptSlot[e];
				if (m >= count) continue;
				const more = sweptX[e] * gx + sweptY[e] * gy + sweptT[e] * gt;
				out[m] += more; product += v[m] * more;
			}
		}
		if (s.among) {
			const { amongAt, amongOf, amongSwept: sw, amongPush: by } = s, { edgeSlot, edgeBody, edgeK, diag } = bodies;
			for (let a = 0; a < s.amongMany; a += 1) { let sum = 0; for (let k = 0, from = a * MOST_DOF; k < dof; k += 1) sum += sw[from + k] * got[k]; by[a] = (sign * sum) / diag[amongOf[a]]; }
			for (let e = 0; e < bodies.edges; e += 1) {
				const at = amongAt[edgeBody[e]], m = edgeSlot[e];
				if (at < 0 || m >= count) continue;
				const more = edgeK[e] * by[at];
				out[m] += more; product += v[m] * more;
			}
		}
		return sign * product;
	}

	/**
	 * The blocks' speeds with the pressure at hand (`speed`), and what their change since the right-hand side was
	 * made sweeps out of each cell (`lifted`, for `takeBack`). A cell that carries no pressure has none here.
	 */
	function solidsFollow() {
		const s = solids, many = s.count, dof = 3 * many, p = cells.p;
		const { sweptFrom, sweptCell, sweptX, sweptY, sweptT, dot, give, ahead, speed, lifted } = s;
		for (let b = 0; b < many; b += 1) {
			let fx = 0, fy = 0, ft = 0;
			for (let e = sweptFrom[b], end = sweptFrom[b + 1]; e < end; e += 1) { const pc = p[sweptCell[e]]; fx += sweptX[e] * pc; fy += sweptY[e] * pc; ft += sweptT[e] * pc; lifted[sweptCell[e]] = 0; }
			dot[3 * b] = fx; dot[3 * b + 1] = fy; dot[3 * b + 2] = ft;
		}
		// (Record 86: beside a bag, with the pushes of the places where a membrane and a block hold one another off.)
		if (bag.on && touch.count > 0) {
			const { count, block, jx, jy, jt, on, p: push } = touch, pushed = hold.t;
			pushed.fill(0, 0, dof);
			for (let i = 0; i < count; i += 1) { const q = block[i]; if (q < 0 || !on[i] || push[i] === 0) continue; const by = PER_H * push[i]; pushed[3 * q] += jx[i] * by; pushed[3 * q + 1] += jy[i] * by; pushed[3 * q + 2] += jt[i] * by; }
			for (let k = 0; k < dof; k += 1) { let sum = 0; for (let q = 0, row = k * dof; q < dof; q += 1) sum += give[row + q] * (dot[q] + pushed[q]); speed[k] = ahead[k] + sum; }
		} else if (s.among) {
			// (Record 87, among bodies of gas. The speeds, by what the cells give with those along the swept bodies; then each swept body's
			// pressure with those speeds, and `dot` as the whole push on the blocks, the bodies' with the cells': for the rows and for `read`.)
			const { amongOf, amongSwept: sw, amongDot: along, amongPressure: pb, got } = s, { diag, row } = bodies;
			for (let k = 0; k < dof; k += 1) got[k] = dot[k];
			amongGather(p, false, got);
			for (let k = 0; k < dof; k += 1) { let sum = 0; for (let q = 0, line = k * dof; q < dof; q += 1) sum += give[line + q] * got[q]; speed[k] = ahead[k] + sum; }
			for (let a = 0; a < s.amongMany; a += 1) {
				const body = amongOf[a], from = a * MOST_DOF;
				let swept = 0;
				for (let k = 0; k < dof; k += 1) swept += sw[from + k] * speed[k];
				// (`along` is `sum k p` over the body's cells, as `amongGather` has just left it.)
				const push = (row[body] + along[a] - swept) / diag[body];
				pb[body] = push;
				for (let k = 0; k < dof; k += 1) dot[k] += sw[from + k] * push;
			}
		} else
		for (let k = 0; k < dof; k += 1) { let sum = 0; for (let q = 0, row = k * dof; q < dof; q += 1) sum += give[row + q] * dot[q]; speed[k] = ahead[k] + sum; }
		for (let b = 0; b < many; b += 1) {
			const lx = speed[3 * b] - ahead[3 * b], ly = speed[3 * b + 1] - ahead[3 * b + 1], lt = speed[3 * b + 2] - ahead[3 * b + 2];
			if (lx === 0 && ly === 0 && lt === 0) continue;
			for (let e = sweptFrom[b], end = sweptFrom[b + 1]; e < end; e += 1) lifted[sweptCell[e]] += sweptX[e] * lx + sweptY[e] * ly + sweptT[e] * lt;
		}
	}

	/** How hard the held rows push with the pressure at hand (`dot`): into `rowPush`, and into `rowSlide` where the friction holds. A row that is not held has none. */
	function rowPushes(dt) {
		const s = solids, rows = s.rows, m = s.held, scale = dt * H * H;
		const { rowA, rowB, rowJ, rowT, rowHeld, rowStuck, rowPush, rowSlide, heldRow, per, free, need, lower, mu: push } = s;
		// (Record 86: beside a bag, the membranes' pushes on the blocks count with the pressure's (`solidsFollow` has just left them in
		// `hold.t`): a block that a bag lifts off the floor is let go by the floor, and one that a bag shoves along it slides.)
		const beside = bag.on, dot = beside && touch.count > 0 ? hold.all : s.dot;
		if (dot !== s.dot) { const own = s.dot, more = hold.t; for (let k = 0, dof = 3 * s.count; k < dof; k += 1) dot[k] = own[k] + more[k]; }
		for (let i = 0; i < rows; i += 1) { if (!rowHeld[i]) rowPush[i] = 0; if (!rowStuck[i]) rowSlide[i] = 0; }
		for (let r = 0; r < m; r += 1) {
			const along = heldRow[r] >= MOST_ROWS, i = along ? heldRow[r] - MOST_ROWS : heldRow[r], of = along ? rowT : rowJ, at = 6 * i, a = 3 * rowA[i], b = 3 * rowB[i];
			let short = -(of[at + 3] * (free[b] + scale * per[b] * dot[b]) + of[at + 4] * (free[b + 1] + scale * per[b + 1] * dot[b + 1]) + of[at + 5] * (free[b + 2] + scale * per[b + 2] * dot[b + 2]));
			if (a >= 0) short -= of[at] * (free[a] + scale * per[a] * dot[a]) + of[at + 1] * (free[a + 1] + scale * per[a + 1] * dot[a + 1]) + of[at + 2] * (free[a + 2] + scale * per[a + 2] * dot[a + 2]);
			// (A row held ahead of its touching: see `holdRows`.)
			if (beside && !along && s.rowTied[i] === 0 && s.rowGap[i] >= SOLID_TOUCH) short += s.rowWant[i];
			need[r] = short;
		}
		for (let r = 0; r < m; r += 1) { let sum = need[r]; for (let e = 0; e < r; e += 1) sum -= lower[r * m + e] * push[e]; push[r] = lower[r * m + r] > 0 ? sum / lower[r * m + r] : 0; }
		for (let r = m - 1; r >= 0; r -= 1) { let sum = push[r]; for (let e = r + 1; e < m; e += 1) sum -= lower[e * m + r] * push[e]; push[r] = lower[r * m + r] > 0 ? sum / lower[r * m + r] : 0; }
		for (let r = 0; r < m; r += 1) { if (heldRow[r] >= MOST_ROWS) rowSlide[heldRow[r] - MOST_ROWS] = push[r]; else rowPush[heldRow[r]] = push[r]; }
	}

	/**
	 * After a solve: lets go the held rows that pull, lets slide the faces whose friction would have to hold harder
	 * than the push between them lets it, takes in the rows left out that touch and that the blocks now close, and
	 * if any changed makes `ahead` and `give` anew (the right-hand sides with them) and says so: the pressure is
	 * then solved again. On the `last` round no push is let go, so that the rounds end with every row the blocks
	 * would break in hand: a row held a step too long keeps two blocks together for that step and no longer.
	 */
	function reviseRows(dt, last) {
		const s = solids, rows = s.rows;
		if (rows === 0) return false;
		solidsFollow();
		rowPushes(dt);
		const mu = s.friction, { rowA, rowB, rowJ, rowGap, rowHeld, rowStuck, rowPush, rowSlide, speed, slides, pairPush, pairSlide } = s;
		let changed = 0, largest = 0;
		for (let i = 0; i < rows; i += 1) if (rowHeld[i] && s.rowTied[i] === 0 && rowPush[i] > largest) largest = rowPush[i];
		// A face that touches at two points holds by the friction of both together, however the two share it (that is not determined).
		for (let i = 0; i < rows; i += 1) if (rowStuck[i]) { const pair = (rowA[i] + 4) * MOST_SOLIDS + rowB[i]; pairPush[pair] = 0; pairSlide[pair] = 0; }
		for (let i = 0; i < rows; i += 1) if (rowStuck[i]) { const pair = (rowA[i] + 4) * MOST_SOLIDS + rowB[i]; if (rowPush[i] > 0) pairPush[pair] += rowPush[i]; pairSlide[pair] += rowSlide[i]; }
		for (let i = 0; i < rows; i += 1) {
			// (A joint's rows stay as they are: they hold whichever way they are pushed.)
			if (s.rowTied[i] !== 0) continue;
			if (rowHeld[i]) {
				const pair = (rowA[i] + 4) * MOST_SOLIDS + rowB[i];
				if (!last && rowPush[i] < -SOLID_PULLS * largest - 1e-12) { rowHeld[i] = 0; rowStuck[i] = 0; rowPush[i] = 0; rowSlide[i] = 0; changed += 1; }
				else if (rowStuck[i] && Math.abs(pairSlide[pair]) > mu * pairPush[pair] * 1.02 + SOLID_PULLS * largest) { rowStuck[i] = 0; slides[pair] = 1; changed += 1; }
				continue;
			}
			if (!(rowGap[i] < SOLID_TOUCH) && !bag.on) continue;
			const at = 6 * i, a = 3 * rowA[i], b = 3 * rowB[i];
			let parting = rowJ[at + 3] * speed[b] + rowJ[at + 4] * speed[b + 1] + rowJ[at + 5] * speed[b + 2];
			if (a >= 0) parting += rowJ[at] * speed[a] + rowJ[at + 1] * speed[a + 1] + rowJ[at + 2] * speed[a + 2];
			// (Record 86, beside a bag: a row whose gap the blocks would close and more is held ahead of its touching.)
			if (!(rowGap[i] < SOLID_TOUCH)) { if (parting < s.rowWant[i] - SOLID_CLOSES) { rowHeld[i] = 1; rowStuck[i] = 0; changed += 1; } continue; }
			if (parting < -SOLID_CLOSES) { rowHeld[i] = 1; rowStuck[i] = slides[(rowA[i] + 4) * MOST_SOLIDS + rowB[i]] === 0 ? 1 : 0; changed += 1; }
		}
		if (changed === 0) return false;
		askSolids(-1);
		holdRows(dt);
		if (options.atmosphere > 0 && !bag.on) blocksAmongBodies(); else s.among = false;
		askSolids(1);
		s.rounds += 1;
		return true;
	}

	/**
	 * The step's last word on the blocks. Their speeds with the pressure the liquid is about to be moved by; then
	 * what the rows ask beyond holding, settled by the blocks alone, one row after the other: two blocks that are
	 * apart close their gap and no more, two that lie in one another part (`rowWant`), and where two slide the
	 * friction slows them, as hard as the push between them lets it. The liquid does not see this until the next
	 * step (`settled` counts the steps in which it changed a speed by more than a millimetre a second). And the
	 * pressure's push, for `read` and for the next step's guess.
	 */
	function finishSolids(dt) {
		const s = solids, many = s.count, rows = s.rows, mu = s.friction;
		solidsFollow();
		const { rowA, rowB, rowJ, rowT, rowWant, rowOver, rowAlong, rowStuck, rowPush, rowSlide, per, speed: v, dot, force } = s;
		if (rows > 0) {
			rowPushes(dt);
			const rowTied = s.rowTied;
			for (let i = 0; i < rows; i += 1) if (rowPush[i] < 0 && rowTied[i] === 0) rowPush[i] = 0;
			const pushed = s.need, slid = s.mu;
			pushed.fill(0, 0, rows); slid.fill(0, 0, rows);
			let first = 0;
			for (let round = 0; round < 30; round += 1) {
				let most = 0;
				for (let i = 0; i < rows; i += 1) {
					const at = 6 * i, a = 3 * rowA[i], b = 3 * rowB[i];
					let parting = rowJ[at + 3] * v[b] + rowJ[at + 4] * v[b + 1] + rowJ[at + 5] * v[b + 2];
					if (a >= 0) parting += rowJ[at] * v[a] + rowJ[at + 1] * v[a + 1] + rowJ[at + 2] * v[a + 2];
					// (A held row's push may be taken back, down to none: the friction turns a block, and the row at its other end then has less to hold.)
					const least = rowPush[i] > 0 ? -rowPush[i] : 0;
					let next = pushed[i] + (rowWant[i] - parting) * rowOver[i];
					if (next < least && rowTied[i] === 0) next = least;
					let more = next - pushed[i];
					if (more !== 0) {
						pushed[i] = next;
						v[b] += per[b] * rowJ[at + 3] * more; v[b + 1] += per[b + 1] * rowJ[at + 4] * more; v[b + 2] += per[b + 2] * rowJ[at + 5] * more;
						if (a >= 0) { v[a] += per[a] * rowJ[at] * more; v[a + 1] += per[a + 1] * rowJ[at + 1] * more; v[a + 2] += per[a + 2] * rowJ[at + 2] * more; }
						const by = Math.abs(rowWant[i] - parting);
						if (by > most) most = by;
					}
					if (rowStuck[i] || rowTied[i] !== 0) continue;
					const bound = mu * ((rowPush[i] > 0 ? rowPush[i] : 0) + pushed[i]);
					if (!(bound > 0) && slid[i] === 0) continue;
					let slip = rowT[at + 3] * v[b] + rowT[at + 4] * v[b + 1] + rowT[at + 5] * v[b + 2];
					if (a >= 0) slip += rowT[at] * v[a] + rowT[at + 1] * v[a + 1] + rowT[at + 2] * v[a + 2];
					next = slid[i] - slip * rowAlong[i];
					if (next > bound) next = bound; else if (next < -bound) next = -bound;
					more = next - slid[i];
					if (more === 0) continue;
					slid[i] = next;
					v[b] += per[b] * rowT[at + 3] * more; v[b + 1] += per[b + 1] * rowT[at + 4] * more; v[b + 2] += per[b + 2] * rowT[at + 5] * more;
					if (a >= 0) { v[a] += per[a] * rowT[at] * more; v[a + 1] += per[a + 1] * rowT[at + 1] * more; v[a + 2] += per[a + 2] * rowT[at + 2] * more; }
				}
				if (round === 0) first = most;
				if (most < 1e-5) break;
			}
			if (first > 1e-3) s.settled += 1;
			// Who slides on whom, for the next step: where the friction that was let slide has not had to push as hard as it may, it holds again.
			const slides = s.slides;
			for (let i = 0; i < rows; i += 1) {
				rowPush[i] += pushed[i];
				if (rowStuck[i] || rowTied[i] !== 0) continue;
				rowSlide[i] = slid[i];
				if (rowPush[i] > 0) slides[(rowA[i] + 4) * MOST_SOLIDS + rowB[i]] = Math.abs(slid[i]) >= 0.98 * mu * rowPush[i] ? 1 : 0;
			}
		}
		for (let b = 0; b < many; b += 1) {
			const k = 3 * b;
			s.vx[b] = v[k]; s.vy[b] = v[k + 1]; s.spin[b] = v[k + 2];
			force[k] = H * H * dot[k]; force[k + 1] = H * H * dot[k + 1]; force[k + 2] = H * H * dot[k + 2];
		}
		// (Record 86: beside a bag, with the membranes' pushes on the blocks.)
		if (bag.on && touch.count > 0) { const more = hold.t; for (let k = 0; k < 3 * many; k += 1) force[k] += H * H * more[k]; }
	}

	/**
	 * The faces the blocks close hold what the liquid next to them does (see `extend`), for the particles at a
	 * block to read. As at the wheel (`slideAlongWheel`), what crosses the block's side is taken out of them,
	 * measured against the block's own movement there: the particles slide along a block and move with it.
	 */
	function slideAlongSolids() {
		const s = solids, { shutAt, shutOf, shutX, shutY, shutBy } = s, u = U.value, v = V.value;
		for (let m = 0; m < s.shut; m += 1) {
			const f = shutAt[m], b = shutOf[m], spin = s.spin[b];
			if (f < uFaces) {
				const i = f % (N + 1), j = (f - i) / (N + 1), a = i > 0 ? i - 1 : 0, z = i < N ? i : N - 1;
				const rx = i * H - s.x[b], ry = (j + 0.5) * H - s.y[b];
				const into = (u[f] - s.vx[b] + spin * ry) * shutX[m] + (0.25 * (v[j * N + a] + v[j * N + z] + v[(j + 1) * N + a] + v[(j + 1) * N + z]) - s.vy[b] - spin * rx) * shutY[m];
				shutBy[m] = into * shutX[m];
			} else {
				const k = f - uFaces, i = k % N, j = (k - i) / N, a = (j > 0 ? j - 1 : 0) * (N + 1) + i, z = (j < N ? j : N - 1) * (N + 1) + i;
				const rx = (i + 0.5) * H - s.x[b], ry = j * H - s.y[b];
				const into = (0.25 * (u[a] + u[a + 1] + u[z] + u[z + 1]) - s.vx[b] + spin * ry) * shutX[m] + (v[k] - s.vy[b] - spin * rx) * shutY[m];
				shutBy[m] = into * shutY[m];
			}
		}
		for (let m = 0; m < s.shut; m += 1) { const f = shutAt[m]; if (f < uFaces) u[f] -= shutBy[m]; else v[f - uFaces] -= shutBy[m]; }
	}

	/**
	 * Draws the two points of every pin together again. The rows hold a joint's two points at one speed, which keeps them together
	 * to the first order of the step: a turn leaves them apart by half the turn squared times the arm (a quarter of a millimetre
	 * a step for a link that whips round at 50 rad/s). Here the blocks are moved, not sped up, by what closes the gap, each by its
	 * share of the inertia: rounds over the joints until none is more than a hundredth of a millimetre apart, twelve at most. (A speed
	 * that closed the gap instead would stay with the blocks.)
	 *   Nothing keeps two links of a strand from folding on one another (they do not touch as other blocks do). A stop on the bend
	 * was tried twice and taken out again: as a spring it was more than a step could follow once it was stiff enough to carry a
	 * heap of links, and as a turn back to the stop made here it fought the rows that carry the heap, which then never lay
	 * still (190 mm/s, for good). A heap without a stop lies still, bent up to some 150 degrees.
	 */
	function drawJoints() {
		const s = solids;
		for (let round = 0; round < 12; round += 1) {
			let apart = 0;
			for (let j = 0; j < s.joints; j += 1) {
				const a = s.jointA[j], b = s.jointB[j], freeA = a >= 0 && s.fixed[a] === 0, freeB = s.fixed[b] === 0;
				if (!freeA && !freeB) continue;
				const rbx = s.jointBX[j] * s.cos[b] - s.jointBY[j] * s.sin[b], rby = s.jointBX[j] * s.sin[b] + s.jointBY[j] * s.cos[b];
				let rax = 0, ray = 0, ax = s.jointAX[j], ay = s.jointAY[j];
				if (a >= 0) { rax = s.jointAX[j] * s.cos[a] - s.jointAY[j] * s.sin[a]; ray = s.jointAX[j] * s.sin[a] + s.jointAY[j] * s.cos[a]; ax = s.x[a] + rax; ay = s.y[a] + ray; }
				const ex = s.x[b] + rbx - ax, ey = s.y[b] + rby - ay;
				if (ex * ex + ey * ey > apart) apart = ex * ex + ey * ey;
				if (ex * ex + ey * ey < 1e-20) continue;
				const ma = freeA ? s.perMass[a] : 0, ia = freeA ? s.perInertia[a] : 0, mb = freeB ? s.perMass[b] : 0, ib = freeB ? s.perInertia[b] : 0;
				const k11 = ma + mb + ia * ray * ray + ib * rby * rby, k12 = -ia * rax * ray - ib * rbx * rby, k22 = ma + mb + ia * rax * rax + ib * rbx * rbx, det = k11 * k22 - k12 * k12;
				if (!(det > 0)) continue;
				const px = -(k22 * ex - k12 * ey) / det, py = -(k11 * ey - k12 * ex) / det;
				if (freeB) {
					s.x[b] += mb * px; s.y[b] += mb * py;
					const t = 0.5 * ib * (rbx * py - rby * px), scale = 1 / (1 + t * t), cos = ((1 - t * t) * s.cos[b] - 2 * t * s.sin[b]) * scale, sin = (2 * t * s.cos[b] + (1 - t * t) * s.sin[b]) * scale, length = Math.sqrt(cos * cos + sin * sin);
					s.cos[b] = cos / length; s.sin[b] = sin / length;
				}
				if (freeA) {
					s.x[a] -= ma * px; s.y[a] -= ma * py;
					const t = -0.5 * ia * (rax * py - ray * px), scale = 1 / (1 + t * t), cos = ((1 - t * t) * s.cos[a] - 2 * t * s.sin[a]) * scale, sin = (2 * t * s.cos[a] + (1 - t * t) * s.sin[a]) * scale, length = Math.sqrt(cos * cos + sin * sin);
					s.cos[a] = cos / length; s.sin[a] = sin / length;
				}
			}
			// (Kept in the box as they go: a link that the wall stops takes the others with it, not the other way round.)
			for (let b = 0; b < s.count; b += 1) {
				if (s.fixed[b]) continue;
				placeSolid(b);
				let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
				for (let k = b * MOST_CORNERS, end = k + s.n[b]; k < end; k += 1) { if (s.atX[k] < x0) x0 = s.atX[k]; if (s.atX[k] > x1) x1 = s.atX[k]; if (s.atY[k] < y0) y0 = s.atY[k]; if (s.atY[k] > y1) y1 = s.atY[k]; }
				x0 -= net.left;
				if (x0 < 0) { s.x[b] -= x0; if (x0 * x0 > apart) apart = x0 * x0; } else if (x1 > net.right) { s.x[b] -= x1 - net.right; if ((x1 - net.right) * (x1 - net.right) > apart) apart = (x1 - net.right) * (x1 - net.right); }
				if (y0 < 0) { s.y[b] -= y0; if (y0 * y0 > apart) apart = y0 * y0; } else if (y1 > SIZE) { s.y[b] -= y1 - SIZE; if ((y1 - SIZE) * (y1 - SIZE) > apart) apart = (y1 - SIZE) * (y1 - SIZE); }
			}
			if (apart < 1e-10) break;
		}
		for (let j = 0; j < s.joints; j += 1) {
			const a = s.jointA[j], b = s.jointB[j];
			const bx = s.x[b] + s.jointBX[j] * s.cos[b] - s.jointBY[j] * s.sin[b], by = s.y[b] + s.jointBX[j] * s.sin[b] + s.jointBY[j] * s.cos[b];
			const ax = a < 0 ? s.jointAX[j] : s.x[a] + s.jointAX[j] * s.cos[a] - s.jointAY[j] * s.sin[a], ay = a < 0 ? s.jointAY[j] : s.y[a] + s.jointAX[j] * s.sin[a] + s.jointAY[j] * s.cos[a];
			s.jointX[j] = 0.5 * (ax + bx); s.jointY[j] = 0.5 * (ay + by); s.jointOff[j] = Math.sqrt((bx - ax) * (bx - ax) + (by - ay) * (by - ay));
			if (s.fixed[b] === 0) placeSolid(b);
			if (a >= 0 && s.fixed[a] === 0) placeSolid(a);
		}
	}

	/**
	 * Moves the blocks by their speeds times `dt`; the turn is the wheel's rational rotation (`turnWheel`). A block
	 * that the rows have not kept in the box is put back in it, and loses what speed took it out.
	 */
	function moveSolids(dt) {
		const s = solids;
		for (let b = 0; b < s.count; b += 1) {
			if (s.fixed[b]) continue;
			s.x[b] += s.vx[b] * dt; s.y[b] += s.vy[b] * dt;
			const t = 0.5 * s.spin[b] * dt, scale = 1 / (1 + t * t);
			const cos = ((1 - t * t) * s.cos[b] - 2 * t * s.sin[b]) * scale, sin = (2 * t * s.cos[b] + (1 - t * t) * s.sin[b]) * scale, length = Math.sqrt(cos * cos + sin * sin);
			s.cos[b] = cos / length; s.sin[b] = sin / length; s.turned[b] += s.spin[b] * dt;
		}
		// (Record 71: the joints' points are drawn together before the blocks are kept in the box, so that what that moves is kept in too.)
		if (s.joints > 0) drawJoints();
		for (let b = 0; b < s.count; b += 1) {
			if (s.fixed[b]) continue;
			placeSolid(b);
			let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
			for (let k = b * MOST_CORNERS, end = k + s.n[b]; k < end; k += 1) { if (s.atX[k] < x0) x0 = s.atX[k]; if (s.atX[k] > x1) x1 = s.atX[k]; if (s.atY[k] < y0) y0 = s.atY[k]; if (s.atY[k] > y1) y1 = s.atY[k]; }
			let back = false;
			x0 -= net.left;
			if (x0 < 0) { s.x[b] -= x0; if (s.vx[b] < 0) s.vx[b] = 0; back = true; } else if (x1 > net.right) { s.x[b] -= x1 - net.right; if (s.vx[b] > 0) s.vx[b] = 0; back = true; }
			if (y0 < 0) { s.y[b] -= y0; if (s.vy[b] < 0) s.vy[b] = 0; back = true; } else if (y1 > SIZE) { s.y[b] -= y1 - SIZE; if (s.vy[b] > 0) s.vy[b] = 0; back = true; }
			if (back) placeSolid(b);
		}
	}

	/**
	 * Keeps the particles out of the blocks, as `keepOut` keeps them out of the wheel. A particle found in a
	 * block is put back on the block's nearest side and loses what speed it had into that side, measured against
	 * the block's movement there; after a step (`mode` 0) the block gains what the particle lost, each by what a
	 * collision of the two would give. A drop that lies on a side in a cell the pressure does not hold loses its
	 * speed into the side too, and the velocity field it carried (see `keepOut`). After the particles were
	 * spread (`mode` 1) one closer to a block than half the rest distance is pushed off it (`options.solidsSkin`). When blocks are set
	 * (`mode` 2): out of them, and no more. When a lump is made or changed (`mode` 3): out of them, and the lump
	 * gains what the particle lost, as after a step (its grains were in the box before, and nothing of the momentum is
	 * to be lost when it changes often). Out of one block may be in the next: twice.
	 */
	function keepOutOfSolids(mode) {
		const { x, y, vx, vy, cux, cuy, cvx, cvy, density } = particles;
		const s = solids, many = s.count, n = particles.n, near2 = s.near2, struck = s.struck;
		const rest = options.separation * SPACING, soft = mode === 1 && options.solidsSkin ? 0.5 * rest : 0, strength = options.separationStrength;
		const skin = mode === 0 ? Math.max(0.5 * rest, 0.25 * SPACING) : 0, fluid = cells.fluid;
		const edge = 1e-6, top = SIZE - edge, onSide = ring.on ? 1e-12 : 0;
		const close = s.close;
		close.fill(0);
		for (let b = 0; b < many; b += 1) {
			if (mode !== 0) placeSolid(b);
			const reach = s.radius[b] + (soft > skin ? soft : skin);
			near2[b] = reach * reach;
			const i0 = Math.max(0, Math.floor((s.x[b] - reach) * PER_H)), i1 = Math.min(N - 1, Math.floor((s.x[b] + reach) * PER_H)), j0 = Math.max(0, Math.floor((s.y[b] - reach) * PER_H)), j1 = Math.min(N - 1, Math.floor((s.y[b] + reach) * PER_H));
			for (let j = j0; j <= j1; j += 1) close.fill(1, j * N + i0, j * N + i1 + 1);
		}
		if (mode === 0) struck.fill(0, 0, 3 * many);
		for (let p = 0; p < n; p += 1) {
			let px = x[p], py = y[p], moved = false;
			if (close[Math.floor(py * PER_H) * N + Math.floor(px * PER_H)] === 0) continue;
			for (let pass = 0; pass < 2; pass += 1) {
				let again = false;
				for (let b = 0; b < many; b += 1) {
					const rx = px - s.x[b], ry = py - s.y[b];
					if (rx * rx + ry * ry >= near2[b]) continue;
					sideOf(b, px, py);
					// (Record 91, in a box with a seam: a particle that lies on the side to within the rounding is on it, whichever way the
					// rounding fell. One that was put on a side and not moved since is found a hair within it or a hair without, by its last
					// digit: within, it lost its speed into the side; without, it kept it, or was pushed off. The same box seeded a few cells
					// along the box then went another way, by a thousandth of a millimetre after two updates and by millimetres later.)
					const d = onSide !== 0 && facing.d < 0 && facing.d > -onSide ? 0 : facing.d;
					let lying = false;
					if (d >= 0) {
						if (d < soft) { if (pass === 0) { const out = strength * (0.5 * rest - d); px += out * facing.x; py += out * facing.y; moved = true; } continue; }
						if (!(d < skin) || pass > 0) continue;
						const i = Math.floor(px * PER_H), j = Math.floor(py * PER_H);
						if (fluid[(j > N - 1 ? N - 1 : j < 0 ? 0 : j) * N + (i > N - 1 ? N - 1 : i < 0 ? 0 : i)]) continue;
						lying = true;
					} else { px -= d * facing.x; py -= d * facing.y; moved = true; again = true; }
					if (!lying) { px = px < edge ? edge : px > top ? top : px; py = py < edge ? edge : py > top ? top : py; }
					else { cux[p] = 0; cuy[p] = 0; cvx[p] = 0; cvy[p] = 0; }
					const wx = px - s.x[b], wy = py - s.y[b], gx = facing.x, gy = facing.y;
					const into = (vx[p] - s.vx[b] + s.spin[b] * wy) * gx + (vy[p] - s.vy[b] - s.spin[b] * wx) * gy;
					if (into >= 0) continue;
					// The push that stops the particle against the side, shared with the block by their inertias.
					const mass = density[p] * AREA, arm = wx * gy - wy * gx, free = (mode === 0 || mode === 3) && !s.fixed[b];
					const push = free ? (-mass * into) / (1 + mass * (s.perMass[b] + arm * arm * s.perInertia[b])) : -mass * into;
					vx[p] += (push / mass) * gx; vy[p] += (push / mass) * gy;
					if (free) {
						s.vx[b] -= push * s.perMass[b] * gx; s.vy[b] -= push * s.perMass[b] * gy; s.spin[b] -= push * arm * s.perInertia[b];
						struck[3 * b] -= push * gx; struck[3 * b + 1] -= push * gy; struck[3 * b + 2] -= push * arm;
					}
				}
				if (!again) break;
			}
			if (!moved) continue;
			px = px < edge ? edge : px > top ? top : px; py = py < edge ? edge : py > top ? top : py;
			if (mode === 1) {
				// As in `shift`: the particle stays on its own velocity field.
				const ax = px - x[p], ay = py - y[p];
				vx[p] += cux[p] * ax + cuy[p] * ay; vy[p] += cvx[p] * ax + cvy[p] * ay;
			}
			x[p] = px; y[p] = py;
		}
	}

	/** Whether a particle put at a place in the box would lie in a block or closer to it than particles settle. */
	function atSolid(px, py) {
		const s = solids;
		for (let b = 0; b < s.count; b += 1) {
			const rx = px - s.x[b], ry = py - s.y[b];
			if (rx * rx + ry * ry >= (s.radius[b] + SPACING) ** 2) continue;
			placeSolid(b);
			sideOf(b, px, py);
			if (facing.d < 0.4 * SPACING) return true;
		}
		return false;
	}

	/** The fastest any point of a block moves (m/s): a block's corners count as the particles do for the length of a step. */
	function solidSpeed() {
		const s = solids;
		let fastest = 0;
		for (let b = 0; b < s.count; b += 1) { const tip = Math.sqrt(s.vx[b] * s.vx[b] + s.vy[b] * s.vy[b]) + Math.abs(s.spin[b]) * s.radius[b]; if (tip > fastest) fastest = tip; }
		return fastest;
	}

	/** No blocks, and nothing of them left on the grids: for a box that starts over (`shapeWall` has made the wall anew). */
	function clearSolids() {
		const s = solids;
		s.on = false; s.count = 0; s.laid = 0; s.faces = 0; s.shut = 0; s.rows = 0; s.held = 0; s.stiff = false; s.i0 = 0; s.i1 = -1; s.j0 = 0; s.j1 = -1;
		s.rounds = 0; s.settled = 0; s.spilt = 0; s.vented = 0; s.deepest = 0; s.deepestNow = 0; s.gx = 0; s.gy = 0; s.stuck = 0; s.broken = 0; s.serials = 0; s.welded = false;
		s.joints = 0; s.sealed = 0; s.tied.fill(0); s.cuts.fill(0);
		s.closed.fill(0); s.first.fill(0); s.most.fill(-1); s.mostBy.fill(0); s.partBy.fill(0); s.partFirst.fill(0); s.shutMark.fill(0);
		s.covered.fill(0); s.reach.fill(1); s.mark.fill(1); s.lifted.fill(0); s.sweptFrom.fill(0); s.faceFrom.fill(0);
		s.force.fill(0); s.struck.fill(0); s.speed.fill(0); s.dot.fill(0); s.pulled.fill(0); s.fixed.fill(0); s.slides.fill(0); s.buoy.fill(0);
		s.among = false; s.amongMany = 0; s.amongAt.fill(-1);
		s.buoyant = options.solidBuoyancy !== false;
		s.friction = Math.max(0, Number(options.solidFriction) || 0); s.drag = Math.max(0, Number(options.solidDrag) || 0);
		bound.n = 0; bound.of.fill(0); bound.age.fill(0); bound.ice.fill(0); bound.jolt.fill(0);
	}

	/**
	 * Makes the block in place `b` from what was asked for (see the handle): its corners counter-clockwise about its
	 * centre of mass, its sides, its mass and its moment of inertia per metre of depth, where it stands and how it moves.
	 */
	function makeSolid(b, spec) {
		const s = solids, number = (value, otherwise) => (value === undefined || value === null ? otherwise : Number(value));
		let points;
		if (Array.isArray(spec.corners)) points = spec.corners.map((corner) => [Number(corner[0]), Number(corner[1])]);
		else if (spec.shape === 'disc' || (spec.shape === undefined && spec.radius !== undefined)) {
			// A disc is a regular polygon. Its corners come from the wheel's turns, which use square roots alone.
			const sides = Math.round(number(spec.sides, 12)), turn = sides === 3 ? PADDLE_TURN[3] : PADDLE_TURN[sides];
			if (!turn || sides < 3) throw new Error('a disc has 3, 4, 5, 6, 8, 10 or 12 sides');
			const radius = number(spec.radius, 0.015);
			points = [[radius, 0]];
			for (let k = 1; k < sides; k += 1) points.push([points[k - 1][0] * turn[0] - points[k - 1][1] * turn[1], points[k - 1][0] * turn[1] + points[k - 1][1] * turn[0]]);
		} else {
			const w = 0.5 * number(spec.width, 0.03), h = 0.5 * number(spec.height, number(spec.width, 0.03));
			points = [[-w, -h], [w, -h], [w, h], [-w, h]];
		}
		const n = points.length;
		if (n < 3 || n > MOST_CORNERS) throw new Error(`a block has 3 to ${MOST_CORNERS} corners`);
		let twice = 0, cx = 0, cy = 0, second = 0;
		for (let k = 0; k < n; k += 1) {
			const [ax, ay] = points[k], [bx, by] = points[(k + 1) % n], cross = ax * by - bx * ay;
			twice += cross; cx += (ax + bx) * cross; cy += (ay + by) * cross;
			second += cross * (ax * ax + ax * bx + bx * bx + ay * ay + ay * by + by * by);
		}
		if (!Number.isFinite(twice + cx + cy) || twice === 0) throw new Error('a block needs corners [x, y] in metres that span an area');
		if (twice < 0) { points.reverse(); twice = -twice; cx = -cx; cy = -cy; second = -second; }
		const area = 0.5 * twice;
		cx /= 3 * twice; cy /= 3 * twice;
		const base = b * MOST_CORNERS;
		let radius = 0;
		for (let k = 0; k < n; k += 1) { s.ownX[base + k] = points[k][0] - cx; s.ownY[base + k] = points[k][1] - cy; radius = Math.max(radius, Math.hypot(points[k][0] - cx, points[k][1] - cy)); }
		let thin = Infinity;
		for (let k = 0; k < n; k += 1) {
			const ex = s.ownX[base + (k + 1) % n] - s.ownX[base + k], ey = s.ownY[base + (k + 1) % n] - s.ownY[base + k], length = Math.sqrt(ex * ex + ey * ey);
			if (!(length > 1e-9)) throw new Error('a block\'s corners are all different');
			s.sideX[base + k] = ey / length; s.sideY[base + k] = -ex / length; s.sideD[base + k] = (ey * s.ownX[base + k] - ex * s.ownY[base + k]) / length;
			// Every other corner lies behind this side, and the block is as thick, seen from this side, as the furthest of them lies behind it.
			let deep = 0;
			for (let q = 0; q < n; q += 1) {
				const behind = s.sideD[base + k] - (s.sideX[base + k] * s.ownX[base + q] + s.sideY[base + k] * s.ownY[base + q]);
				if (behind < -1e-9) throw new Error('a block is convex: no corner points inward');
				if (behind > deep) deep = behind;
			}
			if (deep < thin) thin = deep;
		}
		// Open shares alone hold the liquid back only where a wall is thicker than a cell is wide from corner to corner (see `wheel`).
		if (thin < 1.5 * H) throw new Error(`a block is at least ${(1500 * H).toFixed(1)} mm thick every way`);
		if (radius > 10 * H) throw new Error(`a block reaches at most ${(1000 * 10 * H).toFixed(0)} mm from its middle`);
		s.n[b] = n; s.area[b] = area; s.radius[b] = radius;
		s.fixed[b] = spec.fixed ? 1 : 0;
		s.density[b] = Math.min(20000, Math.max(50, number(spec.density, 600)));
		s.mass[b] = s.density[b] * area;
		s.inertia[b] = s.density[b] * (second / 12 - area * (cx * cx + cy * cy));
		s.perMass[b] = s.fixed[b] ? 0 : 1 / s.mass[b]; s.perInertia[b] = s.fixed[b] ? 0 : 1 / s.inertia[b];
		let cos = 1, sin = 0;
		if (Array.isArray(spec.direction)) {
			const length = Math.sqrt(Number(spec.direction[0]) ** 2 + Number(spec.direction[1]) ** 2);
			if (!(length > 0)) throw new Error('a block\'s direction is a vector [x, y] that is not zero');
			cos = Number(spec.direction[0]) / length; sin = Number(spec.direction[1]) / length;
		}
		// `x`, `y` is where the corners were given from: the centre of mass lies where that puts it.
		const px = number(spec.x, CENTRE), py = number(spec.y, CENTRE);
		if (!Number.isFinite(px + py + s.mass[b] + s.inertia[b])) throw new Error('a block needs x and y in metres');
		s.cos[b] = cos; s.sin[b] = sin; s.x[b] = px + cx * cos - cy * sin; s.y[b] = py + cx * sin + cy * cos;
		s.vx[b] = s.fixed[b] ? 0 : number(spec.vx, 0); s.vy[b] = s.fixed[b] ? 0 : number(spec.vy, 0); s.spin[b] = s.fixed[b] ? 0 : number(spec.spin, 0); s.turned[b] = 0;
		s.pulled[b] = 0;
		s.serials += 1; s.serial[b] = s.serials;
		for (let k = 0; k < 3; k += 1) { s.force[3 * b + k] = 0; s.struck[3 * b + k] = 0; }
		// Within the box, by the film it keeps to the walls.
		placeSolid(b);
		let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
		for (let k = base; k < base + n; k += 1) { x0 = Math.min(x0, s.atX[k]); x1 = Math.max(x1, s.atX[k]); y0 = Math.min(y0, s.atY[k]); y1 = Math.max(y1, s.atY[k]); }
		if (x1 - x0 > net.right - net.left - 2 * SOLID_FILM || y1 - y0 > SIZE - 2 * SOLID_FILM) throw new Error('a block fits in the box');
		// (Record 91: along a box with a seam a block is left where it was put: the seam goes where it is not. See `settleRing`.)
		if (ring.on) { /* nothing to do here */ } else if (x0 < SOLID_FILM) s.x[b] += SOLID_FILM - x0; else if (x1 > SIZE - SOLID_FILM) s.x[b] -= x1 - (SIZE - SOLID_FILM);
		if (y0 < SOLID_FILM) s.y[b] += SOLID_FILM - y0; else if (y1 > SIZE - SOLID_FILM) s.y[b] -= y1 - (SIZE - SOLID_FILM);
		placeSolid(b);
	}

	/** Copies block `from` into place `to` (for a block taken out of the middle of the list). */
	function copySolid(from, to) {
		const s = solids;
		for (const key of ['n', 'fixed', 'x', 'y', 'cos', 'sin', 'vx', 'vy', 'spin', 'turned', 'mass', 'inertia', 'perMass', 'perInertia', 'density', 'area', 'radius', 'pullX', 'pullY', 'gripX', 'gripY', 'pulled', 'serial']) s[key][to] = s[key][from];
		for (const key of ['ownX', 'ownY', 'sideX', 'sideY', 'sideD', 'atX', 'atY', 'outX', 'outY', 'outD']) s[key].copyWithin(to * MOST_CORNERS, from * MOST_CORNERS, (from + 1) * MOST_CORNERS);
		for (const key of ['force', 'struck']) s[key].copyWithin(3 * to, 3 * from, 3 * from + 3);
		bound.of[to] = bound.of[from]; bound.age[to] = bound.age[from]; bound.ice[to] = bound.ice[from]; bound.jolt[to] = bound.jolt[from]; bound.joltX[to] = bound.joltX[from]; bound.joltY[to] = bound.joltY[from];
	}

	/** What blocks do not go together with yet. (Under an atmosphere they go since record 87.) */
	function solidsAlone() {
		if (wheel.on) throw new Error('blocks and a wheel do not go together yet');
		if (wall.round) throw new Error('blocks and the round wall do not go together yet');
		// (Record 86: blocks go beside bags, in the liquid around them. A bag that lay in the air lies in a liquid of no particles from then on.)
		if (bag.on && !bag.immersed) bag.immersed = true;
	}

	/** (Record 86.) How far a point lies outside a block (m; negative: within it): from its nearest side, or from the corner beyond that side's end. */
	function blockFar(q, px, py) {
		const S = solids, { atX, atY, outX, outY, outD } = S, sides = S.n[q], base = q * MOST_CORNERS;
		let far = -Infinity, side = -1;
		for (let e = 0; e < sides; e += 1) { const d = outX[base + e] * px + outY[base + e] * py - outD[base + e]; if (d > far) { far = d; side = e; } }
		if (side < 0 || !(far > 0)) return far;
		const c0 = base + side, c1 = base + (side + 1 === sides ? 0 : side + 1), tx = atX[c1] - atX[c0], ty = atY[c1] - atY[c0];
		const along = (px - far * outX[c0] - atX[c0]) * tx + (py - far * outY[c0] - atY[c0]) * ty;
		if (along < 0) return Math.hypot(px - atX[c0], py - atY[c0]);
		if (along > tx * tx + ty * ty) return Math.hypot(px - atX[c1], py - atY[c1]);
		return far;
	}
	/**
	 * (Record 86.) Whether the block in place `q` lies on a bag: a node of a membrane within the block or nearer to it than the gap
	 * two of them keep, or a corner of the block (or its middle) within a membrane. A block and a bag are not put over one another:
	 * what holds them off one another (`findTouches`) could only tear them apart, and a block wholly within a bag would be held by nothing.
	 */
	function overBags(q) {
		const S = solids, base = q * MOST_CORNERS, sides = S.n[q];
		for (let b = 0; b < bags.count; b += 1) {
			const B = bagOf(b), { n, x, y } = B;
			if (!B.on) continue;
			for (let k = 0; k < n; k += 1) if (blockFar(q, x[k], y[k]) < BAG_TOUCH) return true;
			for (let c = -1; c < sides; c += 1) {
				const px = c < 0 ? S.x[q] : S.atX[base + c], py = c < 0 ? S.y[q] : S.atY[base + c];
				let inside = false;
				for (let k = 0, j = n - 1; k < n; j = k, k += 1) if ((y[k] > py) !== (y[j] > py) && px < ((x[j] - x[k]) * (py - y[k])) / (y[j] - y[k]) + x[k]) inside = !inside;
				if (inside) return true;
			}
		}
		return false;
	}
	/** Puts one more block in the box (see the handle) and returns its place in the list. The particles it lies on make way at once. */
	function addSolid(spec) {
		if (ring.on && ring.shift !== 0) throw new Error('blocks and a seam that lifts (`ringShift`) do not go together yet');
		const s = solids;
		solidsAlone();
		if (s.count >= MOST_SOLIDS) throw new Error(`a box holds at most ${MOST_SOLIDS} blocks`);
		if (spec === null || typeof spec !== 'object') throw new Error('a block is given as { shape, x, y, ... }');
		raiseSolids();
		makeSolid(s.count, spec);
		if (bag.on) { placeSolid(s.count); if (overBags(s.count)) throw new Error('a block is not put on a bag: put it further off'); }
		bound.of[s.count] = 0; bound.age[s.count] = 0; bound.ice[s.count] = 0; bound.jolt[s.count] = 0;
		s.count += 1; s.on = true;
		if (ring.on) settleRing();
		keepOutOfSolids(2);
		return s.count - 1;
	}

	/** Takes the block in a place out of the box; the blocks after it move up one place. */
	function removeSolid(index) {
		const s = solids, at = Math.round(Number(index));
		if (!(at >= 0 && at < s.count)) throw new Error('no block in that place');
		// (A lump's grains are the box's again, where they lie; the grains of the lumps after it follow those to their new places.)
		if (bound.of[at] > 0) freeBound(at);
		for (let q = 0; q < bound.n; q += 1) if (bound.lump[q] > at) bound.lump[q] -= 1;
		raiseSolids();
		for (let b = at + 1; b < s.count; b += 1) copySolid(b, b - 1);
		s.count -= 1; s.on = s.count > 0; bound.of[s.count] = 0;
		s.rows = 0; s.held = 0; s.slides.fill(0);
		// The joints that held the block go with it; the others follow their blocks to their new places.
		let kept = 0;
		for (let j = 0; j < s.joints; j += 1) {
			if (s.jointA[j] === at || s.jointB[j] === at) continue;
			for (const key of ['jointA', 'jointB', 'jointAX', 'jointAY', 'jointBX', 'jointBY', 'jointSeal', 'jointBend', 'jointDamp', 'jointCos', 'jointSin', 'jointWeld', 'jointLoad']) s[key][kept] = s[key][j];
			if (s.jointA[kept] > at) s.jointA[kept] -= 1;
			if (s.jointB[kept] > at) s.jointB[kept] -= 1;
			kept += 1;
		}
		s.joints = kept;
		tieSolids();
	}

	/** Moves a lump (see `bound`) from one place among the blocks to another, its grains with it. */
	function moveLump(from, to) {
		copySolid(from, to); bound.of[from] = 0;
		for (let q = 0; q < bound.n; q += 1) if (bound.lump[q] === from) bound.lump[q] = to;
	}

	/**
	 * Takes every block out and puts these in (see the handle). The lumps stay (record 77): they were not put in, they
	 * are grains of the box that hold together. They come after the new blocks, in the order they had.
	 */
	function setSolids(list, joints) {
		if (ring.on && ring.shift !== 0 && Array.isArray(list) && list.length > 0) throw new Error('blocks and a seam that lifts (`ringShift`) do not go together yet');
		const s = solids;
		let lumps = 0;
		for (let b = 0; b < s.count; b += 1) if (bound.of[b] > 0) lumps += 1;
		if (lumps > 0 && Array.isArray(list) && list.length + lumps > MOST_SOLIDS) throw new Error(`a box holds at most ${MOST_SOLIDS} blocks, its ${lumps} lumps among them`);
		// (Record 80: what holds two lumps together stays too. The lumps are counted from the first of them, as they will lie.)
		const welds = [], rank = new Int32Array(MOST_SOLIDS);
		for (let b = 0, seen = 0; b < s.count; b += 1) if (bound.of[b] > 0) { rank[b] = seen; seen += 1; }
		for (let j = 0; j < s.joints; j += 1) {
			const a = s.jointA[j], b = s.jointB[j];
			if (s.jointWeld[j] !== 0 && a >= 0 && bound.of[a] > 0 && bound.of[b] > 0) welds.push([s.jointWeld[j], rank[a], rank[b], s.jointAX[j], s.jointAY[j], s.jointBX[j], s.jointBY[j], s.jointCos[j], s.jointSin[j], s.jointX[j], s.jointY[j]]);
		}
		raiseSolids();
		// (The lumps wait in the last places meanwhile, the last of them first: no place is taken that still holds one.)
		for (let b = s.count - 1, to = MOST_SOLIDS - 1; b >= 0 && lumps > 0; b -= 1) if (bound.of[b] > 0) { if (to !== b) moveLump(b, to); to -= 1; }
		s.count = 0; s.on = false; s.rows = 0; s.held = 0; s.slides.fill(0);
		s.joints = 0; s.sealed = 0; s.tied.fill(0); s.cuts.fill(0);
		try {
			if (list === null || list === undefined || list === false) return;
			if (!Array.isArray(list)) throw new Error('blocks are given as a list');
			if (list.length > MOST_SOLIDS) throw new Error(`a box holds at most ${MOST_SOLIDS} blocks`);
			if (list.length === 0) return;
			solidsAlone();
			const before = s.count;
			for (const spec of list) {
				if (spec === null || typeof spec !== 'object') throw new Error('a block is given as { shape, x, y, ... }');
				makeSolid(s.count, spec);
				// (Record 86: none of them on a bag. The others of the list are not put in either then.)
				if (bag.on) { placeSolid(s.count); if (overBags(s.count)) { s.count = before; throw new Error('a block is not put on a bag: put it further off'); } }
				s.count += 1;
			}
			s.on = true;
			if (joints !== null && joints !== undefined) joinSolids(joints);
		} finally {
			for (let from = MOST_SOLIDS - lumps; from < MOST_SOLIDS; from += 1) { if (from !== s.count) moveLump(from, s.count); s.count += 1; s.on = true; }
			for (const [mark, a, b, ax, ay, bx, by, cos, sin, px, py] of welds) {
				if (mark === 1 && s.joints + 2 > MOST_JOINTS) break;
				const j = s.joints, first = s.count - lumps;
				s.jointA[j] = first + a; s.jointB[j] = first + b; s.jointAX[j] = ax; s.jointAY[j] = ay; s.jointBX[j] = bx; s.jointBY[j] = by; s.jointCos[j] = cos; s.jointSin[j] = sin;
				s.jointSeal[j] = 0; s.jointBend[j] = 0; s.jointDamp[j] = 0; s.jointX[j] = px; s.jointY[j] = py; s.jointOff[j] = 0; s.jointWeld[j] = mark;
				s.joints = j + 1;
			}
			if (welds.length > 0) tieSolids();
		}
		if (ring.on) settleRing();
		keepOutOfSolids(2);
	}

	/** Two blocks are held together where they lie within this of each other (record 80): the film between two that touch is a fifth of it. */
	const WELD_REACH = 0.003;
	/** The arm at which the row that holds a turn is counted (m): so that its speeds are of the size of the others'. */
	const TURN_ARM = 0.01;
	/** And stay held within this: a lump's outline moves by up to half a millimetre when it is shaped anew. */
	const KEEP_REACH = 0.0045;
	/**
	 * Which blocks move as one (record 80): into `solids.body` goes, for every block, the lowest place among the blocks
	 * it is held together with, through however many of them. (Joints of other kinds leave their two blocks a way to
	 * turn: those are not one body.)
	 */
	function bodiesOf() {
		const s = solids, body = s.body;
		for (let b = 0; b < s.count; b += 1) body[b] = b;
		for (let again = true; again;) {
			again = false;
			for (let j = 0; j < s.joints; j += 1) {
				if (s.jointWeld[j] === 0 || s.jointA[j] < 0) continue;
				const a = body[s.jointA[j]], b = body[s.jointB[j]];
				if (a !== b) { const low = a < b ? a : b; body[s.jointA[j]] = low; body[s.jointB[j]] = low; again = true; }
			}
		}
		return body;
	}
	/** The face that two blocks share, from one end to the other, halfway between the two, and how far apart they are there (`seamBetween`). */
	const seam = { x0: 0, y0: 0, x1: 0, y1: 0, d: Infinity };
	/**
	 * Where two blocks lie against each other (record 80): the stretch of the side of one that the other is furthest
	 * outside of, as far as the other's side that faces it runs along it within `WELD_REACH`. Where they meet corner to
	 * corner, or over less than five millimetres, a stretch of five about that place. `seam.d`: how far apart they are.
	 * (`reach`: `WELD_REACH`, or `KEEP_REACH` for two that are held already.)
	 */
	function seamBetween(a, b, reach) {
		const { atX, atY, outX, outY, n: sides } = solids;
		placeSolid(a); placeSolid(b);
		apartFrom(a, b, reach);
		const fromA = apart.d, sideA = apart.k;
		apartFrom(b, a, reach);
		const fromB = apart.d, sideB = apart.k;
		seam.d = fromA > fromB ? fromA : fromB;
		if (!(seam.d < reach)) return;
		const second = fromB > fromA + 0.1 * SOLID_SLOP, ref = second ? b : a, inc = second ? a : b, side = second ? sideB : sideA;
		const k = ref * MOST_CORNERS + side, next = ref * MOST_CORNERS + (side + 1) % sides[ref], nx = outX[k], ny = outY[k], r1x = atX[k], r1y = atY[k];
		const length = (atX[next] - r1x) * -ny + (atY[next] - r1y) * nx, baseI = inc * MOST_CORNERS;
		let facingMost = Infinity, q = baseI;
		for (let e = baseI, end = baseI + sides[inc]; e < end; e += 1) { const d = outX[e] * nx + outY[e] * ny; if (d < facingMost) { facingMost = d; q = e; } }
		const q2 = baseI + (q - baseI + 1) % sides[inc];
		// Along the first side (`s`) and off it (`d`): the two ends of the side that faces it.
		let s1 = (atX[q] - r1x) * -ny + (atY[q] - r1y) * nx, s2 = (atX[q2] - r1x) * -ny + (atY[q2] - r1y) * nx, d1 = (atX[q] - r1x) * nx + (atY[q] - r1y) * ny, d2 = (atX[q2] - r1x) * nx + (atY[q2] - r1y) * ny;
		if (s1 > s2) { let swap = s1; s1 = s2; s2 = swap; swap = d1; d1 = d2; d2 = swap; }
		const slope = s2 - s1 > 1e-9 ? (d2 - d1) / (s2 - s1) : 0;
		let low = s1 < 0 ? 0 : s1, high = s2 > length ? length : s2;
		if (slope > 1e-9) high = Math.min(high, s1 + (reach - d1) / slope); else if (slope < -1e-9) low = Math.max(low, s1 + (reach - d1) / slope);
		let mx, my, tx = -ny, ty = nx, half;
		if (low <= high) {
			const middle = 0.5 * (low + high), off = 0.5 * (d1 + (middle - s1) * slope);
			mx = r1x - ny * middle + nx * off; my = r1y + nx * middle + ny * off; half = 0.5 * (high - low);
		} else {
			// Corner to corner, past the ends of their sides: across the line between the nearest points.
			nearestApart(a, b);
			seam.d = nearest.d;
			mx = 0.5 * (nearest.ax + nearest.bx); my = 0.5 * (nearest.ay + nearest.by); half = 0;
			if (nearest.d > 1e-6) { tx = -(nearest.by - nearest.ay) / nearest.d; ty = (nearest.bx - nearest.ax) / nearest.d; }
		}
		half = Math.max(0.9 * half, 0.0025);
		seam.x0 = mx - tx * half; seam.y0 = my - ty * half; seam.x1 = mx + tx * half; seam.y1 = my + ty * half;
	}
	/**
	 * A lump that has changed its shape lies against others elsewhere than it did (record 80): the two pins that hold it
	 * to a block are laid anew where the two share a face now. Where they lie apart by now, what held them goes.
	 */
	function relaySeams(b) {
		const s = solids, others = [];
		for (let j = 0; j < s.joints; j += 1) {
			if (s.jointWeld[j] === 0 || (s.jointA[j] !== b && s.jointB[j] !== b)) continue;
			const other = s.jointA[j] === b ? s.jointB[j] : s.jointA[j];
			if (!others.includes(other)) others.push(other);
		}
		for (const other of others) {
			seamBetween(b, other, KEEP_REACH);
			if (!(seam.d < KEEP_REACH)) { unweldSolids(b, other); continue; }
			let first = true;
			for (let j = 0; j < s.joints; j += 1) {
				const ja = s.jointA[j], jb = s.jointB[j];
				if (s.jointWeld[j] === 0 || !((ja === b && jb === other) || (ja === other && jb === b))) continue;
				const px = first ? seam.x0 : seam.x1, py = first ? seam.y0 : seam.y1, ax = px - s.x[ja], ay = py - s.y[ja], bx = px - s.x[jb], by = py - s.y[jb];
				s.jointAX[j] = ax * s.cos[ja] + ay * s.sin[ja]; s.jointAY[j] = ay * s.cos[ja] - ax * s.sin[ja];
				s.jointBX[j] = bx * s.cos[jb] + by * s.sin[jb]; s.jointBY[j] = by * s.cos[jb] - bx * s.sin[jb];
				s.jointX[j] = px; s.jointY[j] = py; s.jointOff[j] = 0;
				first = false;
			}
		}
	}
	/**
	 * Holds two blocks together as one (record 80): two joints between them, at the two ends of the face they share
	 * (`seamBetween`). Two joints leave the pair no way to turn against each other, so the two move as one body, of any
	 * shape: a lump on a block, lumps of ice that have frozen together, a body with a hollow. The two keep their own
	 * shapes, weights and places among the blocks. Thrown, with nothing changed: where they do not lie against each
	 * other, are joined already, or the box holds its joints.
	 */
	function weldSolids(one, other, reach = WELD_REACH) {
		const s = solids, a = Math.round(Number(one)), b = Math.round(Number(other));
		if (!(a >= 0 && a < s.count && b >= 0 && b < s.count) || a === b) throw new Error('two blocks of the box are held together');
		if (s.tied[a * MOST_SOLIDS + b] === 1) throw new Error('the two are joined already');
		// (Through others: two more joints would hold nothing that is not held, and the joints would pull against each other.)
		if (bodiesOf()[a] === s.body[b]) throw new Error('the two are held together already');
		if (joinedThrough(a, b)) throw new Error('the two are joined through others already');
		if (s.joints + 2 > MOST_JOINTS) throw new Error(`a box holds at most ${MOST_JOINTS} joints`);
		seamBetween(a, b, reach);
		if (!(seam.d < reach)) throw new Error('two blocks are held together where they lie against each other');
		joinSolids([{ a, b, x: seam.x0, y: seam.y0 }, { a, b, x: seam.x1, y: seam.y1 }]);
		s.jointWeld[s.joints - 2] = 1; s.jointWeld[s.joints - 1] = 2;
		tieSolids();
		return 2;
	}

	/** Takes away what holds a block together with others as one (record 80), with `other` alone if one is given. Returns how many joints went. */
	function unweldSolids(place, other = -1) {
		const s = solids, b = Math.round(Number(place)), with_ = other === null || other === undefined ? -1 : Math.round(Number(other));
		if (!(b >= 0 && b < s.count)) throw new Error('no block in that place');
		let kept = 0;
		for (let j = 0; j < s.joints; j += 1) {
			const mine = s.jointWeld[j] !== 0 && (s.jointA[j] === b || s.jointB[j] === b) && (with_ < 0 || s.jointA[j] === with_ || s.jointB[j] === with_);
			// (The two are as they are from now: lumps of ice do not freeze together again at once.)
			if (mine) { bound.age[s.jointA[j]] = 0; bound.age[s.jointB[j]] = 0; continue; }
			if (kept !== j) for (const key of ['jointA', 'jointB', 'jointAX', 'jointAY', 'jointBX', 'jointBY', 'jointSeal', 'jointBend', 'jointDamp', 'jointCos', 'jointSin', 'jointWeld', 'jointLoad', 'jointX', 'jointY', 'jointOff']) s[key][kept] = s[key][j];
			kept += 1;
		}
		const gone = s.joints - kept;
		s.joints = kept;
		if (gone > 0) { s.rows = 0; s.held = 0; tieSolids(); }
		return gone;
	}

	/** Whether joints of any kind lead from one block to another, through however many blocks (record 80). Fixed blocks are one: the box holds them. */
	function joinedThrough(one, other) {
		const s = solids, seen = new Uint8Array(MOST_SOLIDS), next = [one];
		seen[one] = 1;
		while (next.length > 0) {
			const b = next.pop();
			if (b === other) return true;
			if (s.fixed[b] === 1) for (let k = 0; k < s.count; k += 1) if (s.fixed[k] === 1 && seen[k] === 0) { seen[k] = 1; next.push(k); }
			for (let j = 0; j < s.joints; j += 1) {
				const ja = s.jointA[j], jb = s.jointB[j], to = ja === b ? jb : jb === b ? ja : -1;
				if (to >= 0 && seen[to] === 0) { seen[to] = 1; next.push(to); }
			}
		}
		return false;
	}
	/** Which blocks the joints hold together (1: a joint between the two; 2, record 80: they are one body through others, and never touch), and how many joints lay their two blocks as one bent bar. */
	function tieSolids() {
		const s = solids;
		s.tied.fill(0); s.sealed = 0;
		for (let j = 0; j < s.joints; j += 1) {
			if (s.jointSeal[j] !== 0) s.sealed += 1;
			if (s.jointA[j] >= 0) { s.tied[s.jointA[j] * MOST_SOLIDS + s.jointB[j]] = 1; s.tied[s.jointB[j] * MOST_SOLIDS + s.jointA[j]] = 1; }
		}
		if (s.sealed === 0) s.cuts.fill(0);
		s.welded = false;
		for (let j = 0; j < s.joints && !s.welded; j += 1) s.welded = s.jointWeld[j] !== 0;
		if (!s.welded) return;
		const body = bodiesOf();
		for (let a = 0; a < s.count; a += 1) for (let b = 0; b < s.count; b += 1) if (a !== b && body[a] === body[b] && s.tied[a * MOST_SOLIDS + b] === 0) s.tied[a * MOST_SOLIDS + b] = 2;
	}

	/** Adds joints between the blocks as they stand (see the handle): each holds the point of the two blocks that lies at `x`, `y` now. */
	function joinSolids(list) {
		const s = solids;
		if (!Array.isArray(list)) throw new Error('joints are given as a list');
		for (const spec of list) {
			if (spec === null || typeof spec !== 'object') throw new Error('a joint is given as { a, b, x, y }');
			if (s.joints >= MOST_JOINTS) throw new Error(`a box holds at most ${MOST_JOINTS} joints`);
			const b = Math.round(Number(spec.b)), a = spec.a === null || spec.a === undefined ? -1 : Math.round(Number(spec.a));
			const px = Number(spec.x), py = Number(spec.y);
			if (!(b >= 0 && b < s.count) || !(a >= -1 && a < s.count) || a === b) throw new Error('a joint holds two blocks of the box together, or one to a place in it');
			if (!Number.isFinite(px + py)) throw new Error('a joint needs x and y in metres');
			const j = s.joints;
			// (Record 91: along a box with a seam the place is taken the short way round from block `b`, and block `a`, with what is
			// held to it already, comes to lie beside it: `settleRing` then puts the seam where they are not.)
			const jx = ring.on ? px - SIZE * Math.round((px - s.x[b]) / SIZE) : px;
			if (ring.on && a >= 0) { const turn = SIZE * Math.round((jx - s.x[a]) / SIZE); if (turn !== 0) turnHeld(a, b, turn); }
			s.jointA[j] = a; s.jointB[j] = b;
			const bx = jx - s.x[b], by = py - s.y[b];
			s.jointBX[j] = bx * s.cos[b] + by * s.sin[b]; s.jointBY[j] = by * s.cos[b] - bx * s.sin[b];
			if (a < 0) { s.jointAX[j] = jx; s.jointAY[j] = py; s.jointCos[j] = s.cos[b]; s.jointSin[j] = s.sin[b]; }
			else {
				const ax = jx - s.x[a], ay = py - s.y[a];
				s.jointAX[j] = ax * s.cos[a] + ay * s.sin[a]; s.jointAY[j] = ay * s.cos[a] - ax * s.sin[a];
				s.jointCos[j] = s.cos[b] * s.cos[a] + s.sin[b] * s.sin[a]; s.jointSin[j] = s.sin[b] * s.cos[a] - s.cos[b] * s.sin[a];
			}
			s.jointSeal[j] = spec.seal && a >= 0 ? 1 : 0;
			s.jointBend[j] = Math.max(0, Number(spec.bend) || 0); s.jointDamp[j] = Math.max(0, Number(spec.damp) || 0);
			s.jointX[j] = jx; s.jointY[j] = py; s.jointOff[j] = 0; s.jointWeld[j] = 0; s.jointLoad[j] = 0;
			s.joints = j + 1;
		}
		tieSolids();
	}

	/**
	 * (Record 91.) Along a box with a seam: block `a`, with every block that joints hold to it, is counted a whole width along
	 * (`by`), so that it lies beside block `b`, which a new joint is to hold it to. Nothing moves in the box.
	 */
	function turnHeld(a, b, by) {
		const s = solids, held = ring.group;
		for (let k = 0; k < s.count; k += 1) held[k] = 0;
		held[a] = 1;
		for (let pass = 0, changed = true; changed && pass < s.count; pass += 1) {
			changed = false;
			for (let j = 0; j < s.joints; j += 1) {
				const p = s.jointA[j], q = s.jointB[j];
				if (p >= 0 && held[p] !== held[q]) { held[p] = 1; held[q] = 1; changed = true; }
			}
		}
		if (held[b] === 1) throw new Error('joints do not hold blocks together all the way round the box');
		for (let k = 0; k < s.count; k += 1) if (held[k] === 1) s.x[k] += by;
		for (let j = 0; j < s.joints; j += 1) if (held[s.jointB[j]] === 1) { if (s.jointA[j] < 0) s.jointAX[j] += by; s.jointX[j] += by; }
	}

	/**
	 * A strand (record 71): what `set` takes for a soft line through the `points`, its pins. Every stretch between two pins is a link, a
	 * box as thick as the strand that reaches half a thickness past either pin; joints hold the links together at the pins, sealed, and
	 * turn back to the line as it was drawn by `bend`. `pins`: whether the first and the last point are held to the box. `first`: the
	 * place the first link will have among the blocks.
	 */
	function strandOf(spec) {
		if (spec === null || typeof spec !== 'object' || !Array.isArray(spec.points) || spec.points.length < 2) throw new Error('a strand is given as { points: [[x, y], ...] } with two points or more');
		const thick = Math.max(1.5 * H, Number(spec.thickness) || 0), density = Number(spec.density) || 1100, first = Math.round(Number(spec.first) || 0);
		const bend = Math.max(0, Number(spec.bend) || 0), damp = Math.max(0, Number(spec.damp) || 0), pins = Array.isArray(spec.pins) ? spec.pins : [true, true];
		const blocks = [], joints = [], half = 0.5 * thick;
		for (let k = 0; k + 1 < spec.points.length; k += 1) {
			const [x0, y0] = spec.points[k].map(Number), [x1, y1] = spec.points[k + 1].map(Number), length = Math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2);
			if (!(length > 0.5 * H)) throw new Error('a strand\'s points lie at least half a cell apart');
			const reach = 0.5 * length + half;
			blocks.push({ corners: [[-reach, -half], [reach, -half], [reach, half], [-reach, half]], x: 0.5 * (x0 + x1), y: 0.5 * (y0 + y1), direction: [x1 - x0, y1 - y0], density });
			if (k > 0) joints.push({ a: first + k - 1, b: first + k, x: x0, y: y0, seal: true, bend, damp });
		}
		if (pins[0]) joints.push({ a: null, b: first, x: Number(spec.points[0][0]), y: Number(spec.points[0][1]) });
		if (pins[1]) joints.push({ a: null, b: first + blocks.length - 1, x: Number(spec.points.at(-1)[0]), y: Number(spec.points.at(-1)[1]) });
		return { blocks, joints };
	}

	/** Pulls a block by one of its points towards a place in the box, as a finger would (see the handle); `null` lets it go. */
	function pullSolid(index, to) {
		const s = solids, b = Math.round(Number(index));
		if (!(b >= 0 && b < s.count)) throw new Error('no block in that place');
		if (to === null || to === undefined || to === false) { s.pulled[b] = 0; return; }
		const px = Number(to.x), py = Number(to.y);
		if (!Number.isFinite(px + py)) throw new Error('a pull needs x and y in metres');
		if (!s.pulled[b] || to.at !== undefined) {
			// The point that is held: where the pull starts (`at`, in the box), or the block's middle.
			let ax = to.at ? Number(to.at.x) - s.x[b] : 0;
			if (ring.on) ax -= SIZE * Math.round(ax / SIZE);
			const ay = to.at ? Number(to.at.y) - s.y[b] : 0;
			s.gripX[b] = ax * s.cos[b] + ay * s.sin[b]; s.gripY[b] = ay * s.cos[b] - ax * s.sin[b];
		}
		s.pullX[b] = px; s.pullY[b] = py; s.pulled[b] = s.fixed[b] ? 0 : 1;
	}

	/** The blocks as they are (see the handle), or null if there are none. */
	/** The corners of the convex shape around some points, counter-clockwise (Andrew's chain: no angle is taken). */
	function hullOf(points) {
		const sorted = points.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]), hull = [];
		const turn = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
		for (const p of sorted) { while (hull.length >= 2 && turn(hull[hull.length - 2], hull[hull.length - 1], p) <= 0) hull.pop(); hull.push(p); }
		const lower = hull.length + 1;
		for (let k = sorted.length - 2; k >= 0; k -= 1) { const p = sorted[k]; while (hull.length >= lower && turn(hull[hull.length - 2], hull[hull.length - 1], p) <= 0) hull.pop(); hull.push(p); }
		hull.pop();
		return hull;
	}

	/** Puts the bound grains where their lumps are, moving as the lumps move. */
	function carryBound() {
		const s = solids, { lump, ownX, ownY, x, y, vx, vy } = bound;
		for (let q = 0; q < bound.n; q += 1) {
			const b = lump[q], rx = ownX[q] * s.cos[b] - ownY[q] * s.sin[b], ry = ownX[q] * s.sin[b] + ownY[q] * s.cos[b];
			x[q] = s.x[b] + rx; y[q] = s.y[b] + ry; vx[q] = s.vx[b] - s.spin[b] * ry; vy[q] = s.vy[b] + s.spin[b] * rx;
		}
		moves += 1;
	}

	/** The area of a shape whose corners go counter-clockwise. */
	function areaOf(corners) {
		let twice = 0;
		for (let k = 0; k < corners.length; k += 1) { const [ax, ay] = corners[k], [bx, by] = corners[(k + 1) % corners.length]; twice += ax * by - bx * ay; }
		return 0.5 * twice;
	}

	/**
	 * The shape of a lump: the convex one around its grains' middles, made wider by as much as gives it the room the
	 * grains take (a grain's radius where they lie in rows), with twelve corners at most, and then drawn about its
	 * middle to that room to the last digits. So a lump is as dense as its grains, and the liquid around it keeps its
	 * level when grains are bound or let go. Null where the grains span no area, or lie bent or hollow (see `LUMP_HOLLOW`).
	 *   No search is needed for the width: the area of a convex shape widened by an octagon of radius r is its own area,
	 * plus 2 r times its mixed area with the octagon (half the sum over its sides of the side's length times how far
	 * the octagon reaches along the side's normal), plus r squared times the octagon's area (Steiner's formula).
	 */
	function lumpShape(points, room) {
		const around = hullOf(points);
		if (around.length < 3) return null;
		const own = areaOf(around);
		if (!(own > 0) || own > LUMP_HOLLOW * room) return null;
		let corners = around;
		if (own < room) {
			let mixed = 0;
			for (let k = 0; k < around.length; k += 1) {
				const [ax, ay] = around[k], [bx, by] = around[(k + 1) % around.length], ex = Math.abs(bx - ax), ey = Math.abs(by - ay), slant = (ex + ey) * Math.SQRT1_2;
				mixed += 0.5 * (ex > ey ? (ex > slant ? ex : slant) : ey > slant ? ey : slant);
			}
			const eight = 2 * Math.SQRT2, r = (Math.sqrt(mixed * mixed + eight * (room - own)) - mixed) / eight, d = r * Math.SQRT1_2, wide = [];
			for (const [px, py] of around) wide.push([px + r, py], [px - r, py], [px, py + r], [px, py - r], [px + d, py + d], [px - d, py + d], [px + d, py - d], [px - d, py - d]);
			corners = hullOf(wide);
		}
		// Twelve corners at most: the corner that takes least with it goes.
		const cut = (k) => { const a = corners[(k + corners.length - 1) % corners.length], b = corners[k], c = corners[(k + 1) % corners.length]; return Math.abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])); };
		while (corners.length > MOST_CORNERS) { let least = 0; for (let k = 1; k < corners.length; k += 1) if (cut(k) < cut(least)) least = k; corners.splice(least, 1); }
		let twice = 0, cx = 0, cy = 0;
		for (let k = 0; k < corners.length; k += 1) { const [ax, ay] = corners[k], [bx, by] = corners[(k + 1) % corners.length], cross = ax * by - bx * ay; twice += cross; cx += (ax + bx) * cross; cy += (ay + by) * cross; }
		cx /= 3 * twice; cy /= 3 * twice;
		const scale = Math.sqrt(room / (0.5 * twice));
		return corners.map(([px, py]) => [cx + (px - cx) * scale, cy + (py - cy) * scale]);
	}

	/**
	 * What some grains make as a lump: its shape, its middle, and how it moves and turns so that it has the mass, the
	 * momentum (`px`, `py`) and the turning about the box's corner (`turn`) that are given for it. The grains are given
	 * by where they are. Where they cannot be a lump, the reason is returned, in words (what a block must be, a lump
	 * must be: see `makeSolid`).
	 *   (A lump is a block, and a block's middle is its shape's. Counting its momentum as the block's own, not as its
	 * grains' one by one, keeps it to the last digits through every change, also where the grains are not all as heavy.)
	 */
	function lumpOf(gx, gy, mass, px, py, turn) {
		const count = gx.length;
		if (count < 3) return 'a lump is made of three or more grains';
		const points = [];
		for (let k = 0; k < count; k += 1) points.push([gx[k], gy[k]]);
		const corners = lumpShape(points, count * AREA);
		if (corners === null) return 'a lump\'s grains fill the convex shape around them';
		const n = corners.length;
		let twice = 0, cx = 0, cy = 0;
		for (let k = 0; k < n; k += 1) { const [ax, ay] = corners[k], [bx, by] = corners[(k + 1) % n], cross = ax * by - bx * ay; twice += cross; cx += (ax + bx) * cross; cy += (ay + by) * cross; }
		cx /= 3 * twice; cy /= 3 * twice;
		let radius = 0, thin = Infinity;
		for (let k = 0; k < n; k += 1) {
			const [ax, ay] = corners[k], [bx, by] = corners[(k + 1) % n], ex = bx - ax, ey = by - ay, length = Math.sqrt(ex * ex + ey * ey);
			if (!(length > 1e-9)) return 'a lump\'s grains span an area';
			let deep = 0;
			for (let q = 0; q < n; q += 1) { const behind = (ey * (ax - corners[q][0]) - ex * (ay - corners[q][1])) / length; if (behind > deep) deep = behind; }
			if (deep < thin) thin = deep;
			radius = Math.max(radius, Math.hypot(ax - cx, ay - cy));
		}
		if (thin < 1.5 * H) return `a block is at least ${(1500 * H).toFixed(1)} mm thick every way`;
		if (radius > 10 * H) return `a block reaches at most ${(1000 * 10 * H).toFixed(0)} mm from its middle`;
		const ux = px / mass, uy = py / mass;
		return { corners, cx, cy, area: 0.5 * twice, mass, ux, uy, turning: turn - mass * (cx * uy - cy * ux) };
	}

	/** Checks a list of places among the box's particles that are to be bound: whole numbers, each once, none of gas. Returned the last first. */
	function grainsToBind(list, least) {
		if (!Array.isArray(list) && !ArrayBuffer.isView(list)) throw new Error('a lump is made of the particles in a list of their places');
		const chosen = Array.from(new Set(Array.from(list, Number))).sort((a, b) => b - a);
		if (chosen.length < least || chosen.some((p) => !(Number.isInteger(p) && p >= 0 && p < particles.n))) throw new Error(least > 1 ? 'a lump is made of three or more of the box\'s particles' : 'a lump takes in particles of the box');
		if (chosen.some((p) => particles.density[p] < GAS_BELOW)) throw new Error('a lump is made of grains or of liquid, not of gas');
		return chosen;
	}

	/** Takes a particle of the box into a lump (`ownX`, `ownY`: its place in the lump's frame). The last particle takes its place among the box's. */
	function takeGrain(p, b, ownX, ownY) {
		const q = bound.n;
		for (const name of particleArrays) bound[name][q] = particles[name][p];
		bound.lump[q] = b; bound.ownX[q] = ownX; bound.ownY[q] = ownY;
		bound.n += 1;
		drop(particles, p);
	}

	/** Gives a bound grain back to the box's particles, where it lies and moving as it is carried. The last bound grain takes its place. */
	function giveGrain(q) {
		const p = particles.n;
		for (const name of particleArrays) particles[name][p] = bound[name][q];
		particles.cux[p] = 0; particles.cuy[p] = 0; particles.cvx[p] = 0; particles.cvy[p] = 0;
		// (Record 80: in the box. A lump has the room of its grains; where they lie loosely in it, the outermost of them stand out of
		// its sides by a millimetre or so, and a lump that is pressed against a wall has them outside the box. Given back there, a
		// grain read its speed from beyond the grid, and the box stopped.)
		const edge = 1e-6, top = SIZE - edge, gx = particles.x[p], gy = particles.y[p];
		particles.x[p] = gx < edge ? edge : gx > top ? top : gx; particles.y[p] = gy < edge ? edge : gy > top ? top : gy;
		particles.n += 1;
		const last = bound.n - 1;
		if (q !== last) { for (const name of particleArrays) bound[name][q] = bound[name][last]; bound.lump[q] = bound.lump[last]; bound.ownX[q] = bound.ownX[last]; bound.ownY[q] = bound.ownY[last]; }
		bound.n = last;
	}

	/**
	 * Binds particles of the box into a lump (see `bound`): the block around them, as heavy as they are and moving as
	 * they do on the whole. `list` holds their places among the box's particles. The shape is `lumpShape`'s; grains that
	 * lie as a bent or hollow shape are refused. What a block must be, a lump must be (7.5 mm thick every way, 50 mm
	 * from its middle at most). Returns the block's place.
	 */
	function bindGrains(list, spec = {}) {
		const s = solids;
		// (Record 91: blocks go in a box with a seam, lumps do not yet: the grains chosen may lie on both sides of the grid's seam.)
		if (ring.on) throw new Error('lumps and the seam (`ring`) do not go together yet');
		if (bag.on) throw new Error('lumps and a bag do not go together yet');
		// (Record 87: blocks go under an atmosphere, lumps do not yet. Sand and ice, which the page binds, are not there then either.)
		if (options.atmosphere > 0) throw new Error('lumps and an atmosphere do not go together yet');
		solidsAlone();
		if (s.count >= MOST_SOLIDS) throw new Error(`a box holds at most ${MOST_SOLIDS} blocks`);
		const chosen = grainsToBind(list, 3), { x, y, vx, vy, density } = particles;
		let mass = 0, px = 0, py = 0, turn = 0;
		for (const p of chosen) { const m = density[p] * AREA; mass += m; px += m * vx[p]; py += m * vy[p]; turn += m * (x[p] * vy[p] - y[p] * vx[p]); }
		const fit = lumpOf(chosen.map((p) => x[p]), chosen.map((p) => y[p]), mass, px, py, turn);
		if (typeof fit === 'string') throw new Error(fit);
		const b = s.count;
		raiseSolids();
		makeSolid(b, { corners: fit.corners, x: 0, y: 0, density: fit.mass / fit.area, fixed: Boolean(spec.fixed), vx: fit.ux, vy: fit.uy });
		if (!s.fixed[b]) s.spin[b] = fit.turning * s.perInertia[b];
		// The grains leave the box's particles, the last of them first (so that the places of the rest still hold).
		// (Record 80: a lump of a solid that melts is ice, and is looked after as ice. By what the kind is, not by the tables of
		// the heat: those are filled when the box first runs, with what the options say then.)
		bound.age[b] = 0; bound.jolt[b] = 0; bound.ice[b] = LIQUIDS[kinds[particles.kind[chosen[0]]].name].melt !== undefined ? 1 : 0;
		for (const p of chosen) takeGrain(p, b, x[p] - fit.cx, y[p] - fit.cy);
		bound.of[b] = chosen.length;
		s.count += 1; s.on = true;
		keepOutOfSolids(3);
		carryBound();
		exchanges += 1;
		return b;
	}

	/**
	 * Gives a lump the shape, the weight and the movement that its grains now make (`fit`: see `lumpOf`), in the place it
	 * has among the blocks. Its frame stays as it is turned, and what pulls it and what is pinned to it stay where they
	 * were in the box. Returns how far its middle went, in its own frame (its grains' places are counted from the middle).
	 */
	function reshapeLump(b, fit) {
		const s = solids, cos = s.cos[b], sin = s.sin[b], ox = s.x[b], oy = s.y[b], pulled = s.pulled[b], turned = s.turned[b], serial = s.serial[b];
		const force = [s.force[3 * b], s.force[3 * b + 1], s.force[3 * b + 2]], struck = [s.struck[3 * b], s.struck[3 * b + 1], s.struck[3 * b + 2]];
		const mx = (fit.cx - ox) * cos + (fit.cy - oy) * sin, my = (fit.cy - oy) * cos - (fit.cx - ox) * sin;
		makeSolid(b, { corners: fit.corners.map(([px, py]) => [(px - ox) * cos + (py - oy) * sin, (py - oy) * cos - (px - ox) * sin]), x: ox, y: oy, direction: [cos, sin], density: fit.mass / fit.area, fixed: s.fixed[b] === 1, vx: fit.ux, vy: fit.uy });
		if (!s.fixed[b]) s.spin[b] = fit.turning * s.perInertia[b];
		s.turned[b] = turned; s.pulled[b] = pulled; s.serial[b] = serial; s.gripX[b] -= mx; s.gripY[b] -= my;
		for (let k = 0; k < 3; k += 1) { s.force[3 * b + k] = force[k]; s.struck[3 * b + k] = struck[k]; }
		for (let j = 0; j < s.joints; j += 1) {
			if (s.jointA[j] === b) { s.jointAX[j] -= mx; s.jointAY[j] -= my; }
			if (s.jointB[j] === b) { s.jointBX[j] -= mx; s.jointBY[j] -= my; }
		}
		return [mx, my];
	}

	/**
	 * A lump takes in particles of the box (`list`: their places among the box's particles): it is the lump of its
	 * grains and these from now on, with the momentum of both. Where that cannot be a lump (too wide, bent), nothing is
	 * changed and the reason is thrown. Returns how many grains the lump holds.
	 */
	function growLump(place, list) {
		const s = solids, b = Math.round(Number(place));
		if (!(b >= 0 && b < s.count) || bound.of[b] === 0) throw new Error('no lump in that place');
		const chosen = grainsToBind(list, 1), { x, y, vx, vy, density } = particles;
		carryBound();
		// The lump's own mass, momentum and turning about the box's corner, and what the particles bring.
		let mass = s.mass[b], px = mass * s.vx[b], py = mass * s.vy[b], turn = mass * (s.x[b] * s.vy[b] - s.y[b] * s.vx[b]) + s.inertia[b] * s.spin[b];
		const gx = [], gy = [];
		for (let q = 0; q < bound.n; q += 1) if (bound.lump[q] === b) { gx.push(bound.x[q]); gy.push(bound.y[q]); }
		for (const p of chosen) { const m = density[p] * AREA; gx.push(x[p]); gy.push(y[p]); mass += m; px += m * vx[p]; py += m * vy[p]; turn += m * (x[p] * vy[p] - y[p] * vx[p]); }
		const fit = lumpOf(gx, gy, mass, px, py, turn);
		if (typeof fit === 'string') throw new Error(fit);
		raiseSolids();
		const cos = s.cos[b], sin = s.sin[b], held = bound.n, [mx, my] = reshapeLump(b, fit);
		for (let q = 0; q < held; q += 1) if (bound.lump[q] === b) { bound.ownX[q] -= mx; bound.ownY[q] -= my; }
		for (const p of chosen) takeGrain(p, b, (x[p] - fit.cx) * cos + (y[p] - fit.cy) * sin, (y[p] - fit.cy) * cos - (x[p] - fit.cx) * sin);
		bound.of[b] += chosen.length;
		keepOutOfSolids(3);
		carryBound();
		exchanges += 1;
		relaySeams(b);
		return bound.of[b];
	}

	/**
	 * A lump lets grains go (`list`: their places among the bound grains, as the handle's `state` shows them after the
	 * box's own): they are particles of the box again, where they lie and moving as the lump moved there, and the lump
	 * is the lump of the rest. Where the rest cannot be a lump (fewer than three, too thin, bent), all of it is let go
	 * and the block is taken out (the blocks after it move up a place). Returns how many grains the lump holds: 0 then.
	 */
	function shedLump(place, list, whole = true) {
		const s = solids, b = Math.round(Number(place));
		if (!(b >= 0 && b < s.count) || bound.of[b] === 0) throw new Error('no lump in that place');
		if (!Array.isArray(list) && !ArrayBuffer.isView(list)) throw new Error('a lump lets go the grains in a list of their places');
		const going = Array.from(new Set(Array.from(list, Number))).sort((a, b) => b - a);
		if (going.length < 1 || going.some((q) => !(Number.isInteger(q) && q >= 0 && q < bound.n && bound.lump[q] === b))) throw new Error('a lump lets go grains of its own');
		carryBound();
		// The lump's own mass, momentum and turning about the box's corner, less what the grains take with them.
		let mass = s.mass[b], px = mass * s.vx[b], py = mass * s.vy[b], turn = mass * (s.x[b] * s.vy[b] - s.y[b] * s.vx[b]) + s.inertia[b] * s.spin[b];
		const leaves = new Uint8Array(bound.n), gx = [], gy = [];
		for (const q of going) { const m = bound.density[q] * AREA; leaves[q] = 1; mass -= m; px -= m * bound.vx[q]; py -= m * bound.vy[q]; turn -= m * (bound.x[q] * bound.vy[q] - bound.y[q] * bound.vx[q]); }
		for (let q = 0; q < bound.n; q += 1) if (bound.lump[q] === b && leaves[q] === 0) { gx.push(bound.x[q]); gy.push(bound.y[q]); }
		const fit = lumpOf(gx, gy, mass, px, py, turn);
		// (`whole` false, record 80: the lump is left as it is where the rest cannot be one, and -1 says so.)
		if (typeof fit === 'string') { if (!whole) return -1; removeSolid(b); return 0; }
		raiseSolids();
		for (const q of going) giveGrain(q);
		const [mx, my] = reshapeLump(b, fit);
		for (let q = 0; q < bound.n; q += 1) if (bound.lump[q] === b) { bound.ownX[q] -= mx; bound.ownY[q] -= my; }
		bound.of[b] = gx.length;
		keepOutOfSolids(3);
		carryBound();
		exchanges += 1;
		relaySeams(b);
		return bound.of[b];
	}

	/**
	 * Two lumps become one (record 80): the lump of the grains of both, with the momentum and the turning of both, in the
	 * lower of their two places (the blocks after the other move up a place). Where the grains of both cannot be one
	 * lump (bent, too wide), nothing is changed and the reason is thrown. Returns the lump's place.
	 */
	function mergeLumps(one, other) {
		const s = solids;
		let a = Math.round(Number(one)), b = Math.round(Number(other));
		if (a > b) { const swap = a; a = b; b = swap; }
		if (!(a >= 0 && b < s.count) || a === b || bound.of[a] === 0 || bound.of[b] === 0) throw new Error('two lumps are joined');
		carryBound();
		let mass = 0, px = 0, py = 0, turn = 0;
		for (const k of [a, b]) { const m = s.mass[k]; mass += m; px += m * s.vx[k]; py += m * s.vy[k]; turn += m * (s.x[k] * s.vy[k] - s.y[k] * s.vx[k]) + s.inertia[k] * s.spin[k]; }
		const gx = [], gy = [];
		for (let q = 0; q < bound.n; q += 1) if (bound.lump[q] === a || bound.lump[q] === b) { gx.push(bound.x[q]); gy.push(bound.y[q]); }
		const fit = lumpOf(gx, gy, mass, px, py, turn);
		if (typeof fit === 'string') throw new Error(fit);
		raiseSolids();
		if (s.fixed[b] === 1) s.fixed[a] = 1;
		// (Where a finger holds the other lump, it holds the one that the two become, by the same point; and that has the number the finger knows.)
		const taken = s.pulled[b] === 1 && s.pulled[a] === 0, gx0 = s.x[b] + s.gripX[b] * s.cos[b] - s.gripY[b] * s.sin[b], gy0 = s.y[b] + s.gripX[b] * s.sin[b] + s.gripY[b] * s.cos[b];
		const cos = s.cos[a], sin = s.sin[a], [mx, my] = reshapeLump(a, fit);
		if (taken) {
			s.pulled[a] = s.fixed[a] === 1 ? 0 : 1; s.pullX[a] = s.pullX[b]; s.pullY[a] = s.pullY[b]; s.serial[a] = s.serial[b];
			s.gripX[a] = (gx0 - s.x[a]) * cos + (gy0 - s.y[a]) * sin; s.gripY[a] = (gy0 - s.y[a]) * cos - (gx0 - s.x[a]) * sin;
		}
		for (let q = 0; q < bound.n; q += 1) {
			if (bound.lump[q] === a) { bound.ownX[q] -= mx; bound.ownY[q] -= my; }
			else if (bound.lump[q] === b) { const rx = bound.x[q] - fit.cx, ry = bound.y[q] - fit.cy; bound.lump[q] = a; bound.ownX[q] = rx * cos + ry * sin; bound.ownY[q] = ry * cos - rx * sin; }
		}
		bound.of[a] += bound.of[b]; bound.of[b] = 0; bound.age[a] = 0; bound.jolt[a] = 0;
		if (bound.ice[b] === 1) bound.ice[a] = 1;
		// What held the other to third blocks, or to the box, holds the one lump from now on, where that is not held to them
		// already; what held the two to each other goes with the other's place.
		const carried = [];
		for (let j = 0; j < s.joints; j += 1) {
			const ja = s.jointA[j], jb = s.jointB[j];
			if ((ja !== b && jb !== b) || ja === a || jb === a) continue;
			const third = ja === b ? jb : ja, ox = ja === b ? s.jointAX[j] : s.jointBX[j], oy = ja === b ? s.jointAY[j] : s.jointBY[j];
			if (third >= 0 && s.tied[a * MOST_SOLIDS + third] === 1) continue;
			carried.push({ a: third < 0 ? null : third > b ? third - 1 : third, b: a, x: s.x[b] + ox * s.cos[b] - oy * s.sin[b], y: s.y[b] + ox * s.sin[b] + oy * s.cos[b], seal: s.jointSeal[j] === 1, bend: s.jointBend[j], damp: s.jointDamp[j], weld: s.jointWeld[j] });
		}
		removeSolid(b);
		// (No ring is closed: what the one lump is joined to already, through others, it is not held to once more.)
		for (let k = 0; k < carried.length; k += 1) {
			const { a: third, weld } = carried[k], pair = weld === 1 ? 2 : 1;
			if (third === null || !joinedThrough(a, third)) { joinSolids(carried.slice(k, k + pair)); for (let q = 0; q < pair; q += 1) s.jointWeld[s.joints - pair + q] = carried[k + q].weld; tieSolids(); }
			k += pair - 1;
		}
		relaySeams(a);
		keepOutOfSolids(3);
		carryBound();
		exchanges += 1;
		return a;
	}

	/**
	 * A lump parts along a line (record 80): through (`x0`, `y0`), along (`dx`, `dy`). The grains to the right of the line,
	 * seen along it, leave the lump and are a lump of their own, with what they had of the momentum; where they cannot
	 * be one (too few, too thin), they lie loose, and so does the rest where it cannot. What the lump was held together
	 * with holds the pieces that still lie against it. Returns the two places, the
	 * rest's first: -1 for a side that is no lump. The line parts the lump, or it is thrown that it does not.
	 */
	function splitLump(place, x0, y0, dx, dy) {
		const s = solids, b = Math.round(Number(place));
		if (!(b >= 0 && b < s.count) || bound.of[b] === 0) throw new Error('no lump in that place');
		if (!(Number.isFinite(x0) && Number.isFinite(y0) && Math.hypot(dx, dy) > 0)) throw new Error('a lump parts along a line: { x, y, dx, dy }');
		carryBound();
		const going = [];
		for (let q = 0; q < bound.n; q += 1) if (bound.lump[q] === b && (bound.x[q] - x0) * dy - (bound.y[q] - y0) * dx > 0) going.push(q);
		if (going.length === 0 || going.length === bound.of[b]) throw new Error('the line does not part the lump');
		// (What held it to others as one goes, and holds the pieces again that still lie against those.)
		const partners = [];
		for (let j = 0; j < s.joints; j += 1) {
			if (s.jointWeld[j] === 0 || (s.jointA[j] !== b && s.jointB[j] !== b)) continue;
			const other = s.jointA[j] === b ? s.jointB[j] : s.jointA[j];
			if (!partners.includes(other)) partners.push(other);
		}
		unweldSolids(b);
		const ice = bound.ice[b], first = particles.n, left = shedLump(b, going), piece = [];
		if (left > 0) { bound.age[b] = 0; bound.jolt[b] = 0; }
		for (let p = first; p < particles.n; p += 1) if ((particles.x[p] - x0) * dy - (particles.y[p] - y0) * dx > 0) piece.push(p);
		let second = -1;
		try { second = bindGrains(piece); bound.ice[second] = ice; } catch { /* They cannot be a lump: they lie loose. */ }
		for (const was of partners) {
			// (The blocks after a lump that is no more have moved up a place.)
			const other = left > 0 || was < b ? was : was - 1;
			for (const half of [left > 0 ? b : -1, second]) if (half >= 0) { try { weldSolids(half, other, KEEP_REACH); } catch { /* They do not lie against each other. */ } }
		}
		return [left > 0 ? b : -1, second];
	}

	/**
	 * A lump becomes two that are held together (record 80), parted across its longest way: what one lump could not be
	 * any more — bent, or too wide about its new middle — two can. `going`: grains of it that are about to leave (their
	 * places among the bound); the two have to be lumps without them. Returns whether it is done: not where a half is
	 * too small to be a lump, nor where the box has no place for one more. Nothing is changed then.
	 */
	function halveLump(b, going) {
		const s = solids;
		if (s.count >= MOST_SOLIDS || s.joints + 2 > MOST_JOINTS) return false;
		carryBound();
		const mine = [], age = bound.age[b], leaves = new Set(going);
		let cx = 0, cy = 0, xx = 0, xy = 0, yy = 0;
		for (let q = 0; q < bound.n; q += 1) if (bound.lump[q] === b && !leaves.has(q)) { mine.push(q); cx += bound.x[q]; cy += bound.y[q]; }
		if (mine.length < 6) return false;
		cx /= mine.length; cy /= mine.length;
		for (const q of mine) { const rx = bound.x[q] - cx, ry = bound.y[q] - cy; xx += rx * rx; xy += rx * ry; yy += ry * ry; }
		// (The way of the greatest spread, by square roots alone: every engine gives the same bits.)
		const half = 0.5 * (xx - yy), root = Math.sqrt(half * half + xy * xy), ux = half >= 0 ? half + root : xy, uy = half >= 0 ? xy : root - half;
		const dx = ux === 0 && uy === 0 ? 0 : -uy, dy = ux === 0 && uy === 0 ? 1 : ux;
		for (const right of [true, false]) {
			const side = mine.filter((q) => ((bound.x[q] - cx) * dy - (bound.y[q] - cy) * dx > 0) === right);
			if (typeof lumpOf(side.map((q) => bound.x[q]), side.map((q) => bound.y[q]), 1, 0, 0, 0) === 'string') return false;
		}
		const [rest, piece] = splitLump(b, cx, cy, dx, dy);
		if (rest >= 0) bound.age[rest] = age;
		if (piece >= 0) bound.age[piece] = age;
		if (rest >= 0 && piece >= 0) { try { weldSolids(rest, piece); } catch { /* They lie against each other. */ } }
		return true;
	}

	/** A lump's speed changed by this much in the step that ends (record 80; `options.lumpBreak`): the most of the update is kept. */
	function noteJolts() {
		const s = solids;
		for (let b = 0; b < s.count; b += 1) {
			if (bound.of[b] === 0) continue;
			const jx = s.vx[b] - bound.wasVx[b], jy = s.vy[b] - bound.wasVy[b], jolt = Math.sqrt(jx * jx + jy * jy);
			if (jolt > bound.jolt[b]) { bound.jolt[b] = jolt; bound.joltX[b] = jx; bound.joltY[b] = jy; }
		}
		// What each pair of joints that holds two blocks as one had to carry: the push of both, and what the two push against each
		// other to keep the blocks from turning. (The joints' rows come first, two to a joint, three to a pair; see `findRows`.)
		for (let j = 0, i = 0; j < s.joints; j += 1) {
			if (s.fixed[s.jointB[j]] && (s.jointA[j] < 0 || s.fixed[s.jointA[j]])) continue;
			if (s.jointWeld[j] === 1 && j + 1 < s.joints && i + 2 < s.rows) {
				// (From the middle of the two pins to the first: the arm of its push there.)
				const { rowPush } = s, rx = 0.5 * (s.jointX[j] - s.jointX[j + 1]), ry = 0.5 * (s.jointY[j] - s.jointY[j + 1]), arm = Math.sqrt(rx * rx + ry * ry) || 1;
				const px = rowPush[i], py = rowPush[i + 1], turning = Math.abs(TURN_ARM * rowPush[i + 2] + rx * py - ry * px) / arm;
				const load = Math.sqrt(px * px + py * py) + turning;
				if (load > s.jointLoad[j]) { s.jointLoad[j] = load; s.jointLoad[j + 1] = load; }
				j += 1; i += 1;
			}
			i += 2;
		}
	}

	/**
	 * A hard knock breaks what holds together (record 80): what a lump was jolted by in a step, against `options.lumpBreak`
	 * times how tough the lump is (record 82; `toughen`).
	 *   Blocks that are held together (see `bodiesOf`) come apart where the step had to carry the most from one to the
	 * other, at one place for a knock over the limit, at two for one over twice the limit, and so on. The lumps
	 * themselves stay whole.
	 *   A lump by itself breaks in two, along the line through its middle that the jolt ran along; at twice the limit
	 * the halves break once more, across it. Pieces that are too small to be lumps lie loose.
	 *   What a finger holds is spared, whole bodies of it; and what was made or broke a moment ago (`BREAK_REST`).
	 *   Blocks that are held together come apart by the lump among them that was jolted the most for its toughness.
	 */
	function breakLumps() {
		const s = solids, limit = options.lumpBreak, tough = bound.tough;
		// (Record 82. The quick way out: no lump was jolted by what breaks the kind that breaks most easily.)
		let any = false;
		for (let b = 0; b < s.count && !any; b += 1) any = bound.of[b] > 0 && bound.jolt[b] >= limit * LEAST_TOUGH;
		if (!any) return;
		toughen();
		const hit = (b) => bound.of[b] > 0 && bound.jolt[b] >= limit * tough[b] && bound.age[b] >= BREAK_REST && s.fixed[b] === 0;
		any = false;
		for (let b = 0; b < s.count && !any; b += 1) any = hit(b);
		if (!any) return;
		const body = Array.from(bodiesOf().subarray(0, s.count)), sizes = new Int32Array(MOST_SOLIDS), spared = new Uint8Array(MOST_SOLIDS), jolts = new Float64Array(MOST_SOLIDS);
		for (let b = 0; b < body.length; b += 1) {
			sizes[body[b]] += 1;
			if (s.pulled[b] === 1) spared[body[b]] = 1;
			if (hit(b) && bound.jolt[b] / tough[b] > jolts[body[b]]) jolts[body[b]] = bound.jolt[b] / tough[b];
		}
		for (let root = 0; root < body.length; root += 1) {
			if (sizes[root] < 2 || spared[root] === 1 || !(jolts[root] >= limit)) continue;
			for (let more = Math.floor(jolts[root] / limit); more > 0; more -= 1) {
				let worst = -1;
				for (let j = 0; j < s.joints; j += 1) if (s.jointWeld[j] === 1 && body[s.jointB[j]] === root && (worst < 0 || s.jointLoad[j] > s.jointLoad[worst])) worst = j;
				if (worst < 0) break;
				unweldSolids(s.jointA[worst], s.jointB[worst]);
				s.broken += 1;
			}
			for (let b = 0; b < body.length; b += 1) if (body[b] === root) bound.age[b] = 0;
		}
		// (The last of them first: a piece comes after all, and a lump that is no more moves up only the ones after it.)
		for (let b = body.length - 1; b >= 0; b -= 1) {
			if (sizes[body[b]] > 1 || spared[body[b]] === 1 || !hit(b)) continue;
			const jx = bound.joltX[b], jy = bound.joltY[b], twice = bound.jolt[b] >= 2 * limit * tough[b];
			let halves = null;
			try { halves = splitLump(b, s.x[b], s.y[b], jx, jy); s.broken += 1; } catch { /* The line does not part it. */ }
			if (halves === null || !twice) continue;
			for (const half of [halves[1], halves[0]]) if (half >= 0) { try { splitLump(half, s.x[half], s.y[half], -jy, jx); s.broken += 1; } catch { /* Nor this one. */ } }
		}
	}

	/**
	 * How tough each lump is (record 82): the `tough` of its grains' kinds, on the average. A lump of sand breaks at half the
	 * jolt that breaks ice, one of oil at twice; one of sand and water in equal parts at three quarters. Counted when it is
	 * asked for: a lump's grains change (it grows, melts, joins another, parts).
	 */
	const toughBy = new Float64Array(MOST_KINDS).fill(1);
	function toughen() {
		const tough = bound.tough, lump = bound.lump, kind = bound.kind, count = solids.count;
		for (let k = 0; k < kinds.length; k += 1) toughBy[k] = LIQUIDS[kinds[k].name].tough ?? 1;
		tough.fill(0, 0, count);
		for (let q = 0; q < bound.n; q += 1) tough[lump[q]] += toughBy[kind[q]];
		for (let b = 0; b < count; b += 1) tough[b] = bound.of[b] > 0 ? tough[b] / bound.of[b] : 1;
	}

	/** Gives a lump's grains back to the box's particles, where they lie and moving as the lump moves there. */
	function freeBound(b) {
		if (particles.n + bound.of[b] > CAPACITY) throw new Error('the box has no room for a lump\'s grains');
		carryBound();
		for (let q = bound.n - 1; q >= 0; q -= 1) if (bound.lump[q] === b) giveGrain(q);
		bound.of[b] = 0;
		exchanges += 1; moves += 1;
	}

	/** Lets a lump go: its grains are loose again, and its block is taken out. */
	function looseGrains(place) {
		const at = Math.round(Number(place));
		if (!(at >= 0 && at < solids.count) || bound.of[at] === 0) throw new Error('no lump in that place');
		removeSolid(at);
	}

	function readSolids() {
		const s = solids;
		if (!s.on) return null;
		const blocks = [], body = bodiesOf();
		if (bound.n > 0) toughen();
		for (let b = 0; b < s.count; b += 1) {
			placeSolid(b);
			const base = b * MOST_CORNERS, corners = [];
			for (let k = base; k < base + s.n[b]; k += 1) corners.push([s.atX[k], s.atY[k]]);
			blocks.push({
				x: s.x[b], y: s.y[b], cos: s.cos[b], sin: s.sin[b], vx: s.vx[b], vy: s.vy[b], spin: s.spin[b], turned: s.turned[b], corners,
				fixed: s.fixed[b] === 1, pulled: s.pulled[b] === 1, density: s.density[b], area: s.area[b], mass: s.mass[b], inertia: s.inertia[b], radius: s.radius[b], grains: bound.of[b], ice: bound.ice[b] === 1, age: bound.age[b], jolt: bound.jolt[b], tough: bound.of[b] > 0 ? bound.tough[b] : 1, body: body[b], id: s.serial[b],
				force: [s.force[3 * b], s.force[3 * b + 1], s.force[3 * b + 2]], buoyed: [s.buoy[3 * b], s.buoy[3 * b + 1], s.buoy[3 * b + 2]], struck: [s.struck[3 * b], s.struck[3 * b + 1], s.struck[3 * b + 2]]
			});
		}
		const touching = [];
		for (let i = 0; i < s.rows; i += 1) if (s.rowHeld[i] && s.rowTied[i] === 0) touching.push({ a: s.rowA[i] < 0 ? -1 : s.rowA[i], wall: s.rowA[i] < 0 ? -1 - s.rowA[i] : -1, b: s.rowB[i], x: s.rowX[i], y: s.rowY[i], gap: s.rowGap[i], push: s.rowPush[i], slide: s.rowSlide[i], stuck: s.rowStuck[i] === 1 });
		const joints = [];
		for (let j = 0; j < s.joints; j += 1) joints.push({ a: s.jointA[j], b: s.jointB[j], x: s.jointX[j], y: s.jointY[j], off: s.jointOff[j], sealed: s.jointSeal[j] === 1, weld: s.jointWeld[j] !== 0 });
		return { blocks, touching, joints, rows: s.rows, held: s.held, rounds: s.rounds, settled: s.settled, spilt: s.spilt, vented: s.vented, stuck: s.stuck, broken: s.broken, deepest: s.deepest, deepestNow: s.deepestNow, film: SOLID_FILM, friction: s.friction, drag: s.drag };
	}

	/**
	 * Grains (ledger record 70): a kind that can come to rest. Sand is a liquid to everything above: it has particles, a
	 * density and a pressure, and the pressure keeps it from being squeezed. What makes it sand is a shear stress that it
	 * carries on top of that, as much as friction allows: the pressure on it (less the pressure of the liquid in its
	 * pores) times `options.grainFriction`. Raising a liquid's viscosity does not do this (record 35-4): a viscous stress
	 * answers how fast the liquid is sheared, and falls to nothing as the pile slows; a pile needs a stress that stays
	 * while nothing moves.
	 *   The stress lives on the grid, where the viscous stress does: half the difference of the two normal stresses in
	 * the cells (`a`), the shear at the cells' corners (`b`), walls included, where the sand rubs on the box. It is found
	 * the way the pressure's partner would be in a solve for both (Uzawa's iteration), a little in every step and kept
	 * from step to step: after the pressure, wherever the sand would still be sheared the stress grows against that
	 * shearing (`grainStiffness`), and is then cut back to what friction allows. A pile that the stress holds within
	 * that limit everywhere is at rest for good, with a slope; where the limit is reached the sand gives way and flows,
	 * rubbed by exactly that much.
	 *   Until the stress has found the balance, the sand it holds within the limit would creep with what is left of the
	 * shearing. It does not: cells of sand that have not given way are joined into groups through their faces, and a
	 * group moves as one stiff piece, or not at all when it sticks to the box (Zhu and Bridson 2005 join cells this way,
	 * but by a test of one step, which finds every pile at rest; the stress kept from step to step is what tells a pile
	 * that holds from one that is about to slide). The grains of a group that lies still are not pushed about by the
	 * spacing of the particles (`separate`), and its cells ask for no change of their filling.
	 *   Sand and a liquid share one velocity: the sand sinks through water grain by grain (the slip, `driftSeconds`) and
	 * lies under it as a bed that the water does not seep through. Not with the round wall, a bag or an atmosphere.
	 */
	const grainKind = new Uint8Array(MOST_KINDS);
	/** A round that changes no stress by this much (Pa) is the last of its step. */
	const GRAIN_QUIET = 0.05;
	const grainCells = () => new Float64Array(N * N), grainCorners = () => new Float64Array((N + 1) * (N + 1));
	const grains = {
		on: false,
		/** Per cell: the grains' share of what fills it; whether it is a cell of sand; the pressure of the liquid in its pores (Pa), the level that liquid stands at and its density; the most shear the cell holds (Pa). */
		amount: grainCells(), share: grainCells(), sand: new Uint8Array(N * N), pore: grainCells(), head: grainCells(), thin: grainCells(), limit: grainCells(),
		/** Per cell: half the difference of its normal stresses (Pa), that before the round, whether it gave way. */
		a: grainCells(), aWas: grainCells(), yields: new Uint8Array(N * N),
		/** Per corner of the grid: the shear stress (Pa), that before the round and the most it holds; whether the corner carries one (1: among the cells, three of the four around it sand; 2: on a wall, between two); whether it was cut back in the last round (on a wall: slides there). */
		b: grainCorners(), bWas: grainCorners(), hold: grainCorners(), live: new Uint8Array((N + 1) * (N + 1)), slides: new Uint8Array((N + 1) * (N + 1)),
		/** The groups of cells that have not given way: each cell's group (from 1), the cells in the order they were found, and whether a cell's group lies still. */
		group: new Int32Array(N * N), found: new Int32Array(N * N), still: new Uint8Array(N * N),
		/** The cells of sand lie within these columns and rows. */
		i0: 0, i1: -1, j0: 0, j1: -1,
		/** Counts of the last step: cells of sand, those that gave way, groups, cells in groups that lie still, groups that move as a piece. */
		cells: 0, yielding: 0, groups: 0, resting: 0, moving: 0, rounds: 0
	};

	/** The grains' share of what fills each cell, as the particles lie (the weights of `scatter`). */
	function weighGrains() {
		const { x, y, kind } = particles, n = particles.n, amount = grains.amount, share = grains.share, fill = cells.fill, part = 1 / PER_CELL;
		amount.fill(0);
		for (let p = 0; p < n; p += 1) {
			if (grainKind[kind[p]] === 0) continue;
			const hx = x[p] * PER_H - 0.5, hy = y[p] * PER_H - 0.5, hi = Math.floor(hx), hj = Math.floor(hy), tx = hx - hi, ty = hy - hj;
			const c0 = hi < 0 ? 0 : hi, c1 = hi + 1 > N - 1 ? N - 1 : hi + 1, r0 = (hj < 0 ? 0 : hj) * N, r1 = (hj + 1 > N - 1 ? N - 1 : hj + 1) * N;
			amount[r0 + c0] += (1 - tx) * (1 - ty) * part; amount[r0 + c1] += tx * (1 - ty) * part;
			amount[r1 + c0] += (1 - tx) * ty * part; amount[r1 + c1] += tx * ty * part;
		}
		for (let c = 0; c < N * N; c += 1) share[c] = fill[c] > 0 ? amount[c] / fill[c] : 0;
	}

	/**
	 * Sand that lay still in the last step asks for no change of its filling: its grains are where they came to rest,
	 * not where a liquid's would be spread, and a pull towards an even filling would stir the pile for ever.
	 */
	function easeGrains() {
		const { fill, mass } = cells, { still, share } = grains, least = options.grainShare;
		for (let j = grains.j0; j <= grains.j1; j += 1) {
			for (let i = grains.i0; i <= grains.i1; i += 1) {
				const c = j * N + i;
				if (still[c] === 0 || share[c] < least || !(fill[c] > 0.9)) continue;
				mass[c] /= fill[c]; fill[c] = 1;
			}
		}
	}

	/** Which cells are sand in this step, and which corners carry a shear stress; what no longer does lets its stress go. */
	function markGrains() {
		const g = grains, { sand, share, a, b, live, still } = g, fluid = cells.fluid, least = options.grainShare, W = N + 1;
		let i0 = N, i1 = -1, j0 = N, j1 = -1, count = 0;
		for (let j = 0; j < N; j += 1) {
			for (let i = 0; i < N; i += 1) {
				const c = j * N + i;
				if (fluid[c] !== 0 && share[c] >= least) {
					sand[c] = 1; count += 1;
					if (i < i0) i0 = i; if (i > i1) i1 = i; if (j < j0) j0 = j; if (j > j1) j1 = j;
				} else { sand[c] = 0; a[c] = 0; still[c] = 0; }
			}
		}
		g.cells = count; g.i0 = i0; g.i1 = i1; g.j0 = j0; g.j1 = j1;
		for (let j = 0; j <= N; j += 1) {
			for (let i = 0; i <= N; i += 1) {
				const k = j * W + i;
				let kind = 0;
				// (Among the cells: three of the four around it are sand. The corner at the foot of a step in a heap's slope lies in the sand, and
				// carries the shear that keeps the step from spreading; left without, every step gave way and the slope crept.)
				if (i > 0 && i < N && j > 0 && j < N) { if (sand[(j - 1) * N + i - 1] + sand[(j - 1) * N + i] + sand[j * N + i - 1] + sand[j * N + i] >= 3) kind = 1; }
				else if (j === 0 && i > 0 && i < N) { if (sand[i - 1] && sand[i]) kind = 2; }
				else if (j === N && i > 0 && i < N) { if (sand[(N - 1) * N + i - 1] && sand[(N - 1) * N + i]) kind = 2; }
				else if (i === 0 && j > 0 && j < N) { if (sand[(j - 1) * N] && sand[j * N]) kind = 2; }
				else if (i === N && j > 0 && j < N) { if (sand[(j - 1) * N + N - 1] && sand[j * N + N - 1]) kind = 2; }
				live[k] = kind;
				if (kind === 0) b[k] = 0;
			}
		}
	}

	/**
	 * What the stress does to the faces' velocities in a step: `whole`, the stress as it stands (at the start of the
	 * step, with gravity); otherwise only what a round has just changed of it (after the pressure).
	 */
	function grainsToFaces(dt, whole) {
		const g = grains, { sand, a, aWas, b, bWas } = g, u = U.value, v = V.value, W = N + 1;
		const uOpen = wall.uOpen, vOpen = wall.vOpen;
		const i0 = Math.max(1, g.i0), i1 = Math.min(N - 1, g.i1 + 1), j0 = Math.max(1, g.j0), j1 = Math.min(N - 1, g.j1 + 1);
		for (let j = g.j0; j <= g.j1; j += 1) {
			for (let i = i0; i <= i1; i += 1) {
				const k = j * W + i, left = j * N + i - 1, right = left + 1;
				if ((sand[left] === 0 && sand[right] === 0) || !(U.volume[k] > 0) || !(uOpen[k] > 0)) continue;
				const pull = whole ? a[right] - a[left] + b[k + W] - b[k] : a[right] - aWas[right] - a[left] + aWas[left] + b[k + W] - bWas[k + W] - b[k] + bWas[k];
				if (pull !== 0) u[k] += (dt * pull * U.volume[k]) / (U.mass[k] * H);
			}
		}
		for (let j = j0; j <= j1; j += 1) {
			for (let i = g.i0; i <= g.i1; i += 1) {
				const k = j * N + i, below = k - N, corner = j * W + i;
				if ((sand[below] === 0 && sand[k] === 0) || !(V.volume[k] > 0) || !(vOpen[k] > 0)) continue;
				const pull = whole ? a[below] - a[k] + b[corner + 1] - b[corner] : a[below] - aWas[below] - a[k] + aWas[k] + b[corner + 1] - bWas[corner + 1] - b[corner] + bWas[corner];
				if (pull !== 0) v[k] += (dt * pull * V.volume[k]) / (V.mass[k] * H);
			}
		}
	}

	/**
	 * The pressure of the liquid in the sand's pores: friction comes from what presses grain on grain, and under water
	 * that is the pressure less the water's. The water in the pores stands as high as the liquid that touches the sand
	 * stands: every cell of liquid beside the sand gives a level (the liquid's surface above it, or what the liquids
	 * above it weigh as much of its own kind), the levels are passed on through the sand from cell to cell, the highest winning, and a cell's
	 * pores carry the weight of that liquid from the level down to the cell. Looked up straight above the cell only, a
	 * bank of sand beside water counted as dry: the water's pressure on its face held it up, and it stood as a cliff.
	 */
	function porePressure(gx, gy) {
		const g = grains, { sand, pore, head, thin } = g, { fluid, density, distance } = cells;
		const pull = Math.sqrt(gx * gx + gy * gy);
		const { i0, i1, j0, j1 } = g;
		for (let j = j0; j <= j1; j += 1) for (let i = i0; i <= i1; i += 1) { const c = j * N + i; pore[c] = 0; head[c] = -Infinity; thin[c] = 0; }
		if (!(pull > 0)) return;
		const ux = (-gx / pull) * H, uy = (-gy / pull) * H;
		let wet = false;
		for (let j = j0; j <= j1; j += 1) {
			for (let i = i0; i <= i1; i += 1) {
				const c = j * N + i;
				if (sand[c] === 0) continue;
				for (let side = 0; side < 4; side += 1) {
					const oi = side === 0 ? i - 1 : side === 1 ? i + 1 : i, oj = side === 2 ? j - 1 : side === 3 ? j + 1 : j;
					if (oi < 0 || oi >= N || oj < 0 || oj >= N) continue;
					const o = oj * N + oi;
					if (fluid[o] === 0 || sand[o] !== 0 || !(density[o] > 0)) continue;
					// The liquid's own weight above that cell, up to its surface: not its pressure, which also carries what the flow
					// presses with (where a slide of sand met the water, that pressure stood for a level far above the surface, and
					// with it the whole bank counted as afloat and ran out flat).
					let weight = 0, at = o, px = oi + 0.5, py = oj + 0.5;
					for (let far = 0; far < 2 * N; far += 1) {
						px -= gx / pull; py -= gy / pull;
						const next = px < 0 || py < 0 || px >= N || py >= N ? -1 : Math.floor(py) * N + Math.floor(px);
						if (next < 0 || fluid[next] === 0) { weight += density[at] * Math.min(1, Math.max(0, -distance[at])); break; }
						if (sand[next] !== 0) { weight += density[at]; continue; }
						weight += 0.5 * (density[at] + density[next]); at = next;
					}
					const level = (weight * H) / density[o] + (oi + 0.5) * ux + (oj + 0.5) * uy;
					if (level > head[c]) { head[c] = level; thin[c] = density[o]; wet = true; }
				}
			}
		}
		if (!wet) return;
		for (let pass = 0; pass < 2; pass += 1) {
			for (let j = j0; j <= j1; j += 1) {
				for (let i = i0; i <= i1; i += 1) {
					const c = j * N + i;
					if (sand[c] === 0) continue;
					if (i > i0 && sand[c - 1] !== 0 && head[c - 1] > head[c]) { head[c] = head[c - 1]; thin[c] = thin[c - 1]; }
					if (j > j0 && sand[c - N] !== 0 && head[c - N] > head[c]) { head[c] = head[c - N]; thin[c] = thin[c - N]; }
				}
			}
			for (let j = j1; j >= j0; j -= 1) {
				for (let i = i1; i >= i0; i -= 1) {
					const c = j * N + i;
					if (sand[c] === 0) continue;
					if (i < i1 && sand[c + 1] !== 0 && head[c + 1] > head[c]) { head[c] = head[c + 1]; thin[c] = thin[c + 1]; }
					if (j < j1 && sand[c + N] !== 0 && head[c + N] > head[c]) { head[c] = head[c + N]; thin[c] = thin[c + N]; }
				}
			}
		}
		for (let j = j0; j <= j1; j += 1) {
			for (let i = i0; i <= i1; i += 1) {
				const c = j * N + i;
				if (sand[c] === 0 || head[c] === -Infinity) continue;
				const under = head[c] - ((i + 0.5) * ux + (j + 0.5) * uy);
				if (under > 0) pore[c] = thin[c] * pull * under;
			}
		}
	}

	/** After the pressure: the stress grows against what shearing is left, is cut back to what friction allows, and the sand that it holds is made to move in stiff pieces. */
	function settleGrains(dt, gx, gy) {
		const g = grains, { sand, limit, pore, a, aWas, hold, yields, b, bWas, live, slides, group, found, still } = g;
		const { p, fluid, density } = cells, u = U.value, v = V.value, W = N + 1;
		g.yielding = 0; g.groups = 0; g.resting = 0; g.moving = 0;
		// (No cell holds enough sand to be sand: the few grains there are rub on the wall they lie on all the same. Record 73.)
		if (g.cells === 0) { if (options.dropsRest) rubLooseGrains(dt, gx, gy); return; }
		const { i0, i1, j0, j1 } = g;
		const mu = options.grainFriction, sticks = options.grainCohesion, wallMu = options.grainWall;
		// (A corner's stress answers the mean of the four cells around it; on a wall, of the two.)
		const stiff = (options.grainStiffness * H * H) / (4 * dt), perTwoH = 1 / (2 * H);
		porePressure(gx, gy);
		for (let j = j0; j <= j1; j += 1) for (let i = i0; i <= i1; i += 1) { const c = j * N + i; limit[c] = sand[c] !== 0 ? mu * Math.max(0, p[c] - pore[c]) + sticks : 0; }
		const n0 = j0, n1 = j1 + 1, m0 = i0, m1 = i1 + 1;
		// (So many rounds in an update's time, shared out over its steps; and no more once a round changes nothing: a heap at rest takes one.)
		const rounds = Math.max(2, Math.min(options.grainRounds, Math.round((options.grainRounds * dt) / MACRO)));
		g.rounds = 0;
		for (let round = 0; round < rounds; round += 1) {
			let changed = 0;
			for (let j = j0; j <= j1; j += 1) {
				for (let i = i0; i <= i1; i += 1) {
					const c = j * N + i;
					aWas[c] = a[c];
					if (sand[c] === 0) continue;
					const k = j * W + i;
					a[c] += stiff * density[c] * (u[k + 1] - u[k] - v[c + N] + v[c]) * perTwoH;
				}
			}
			for (let j = n0; j <= n1; j += 1) {
				for (let i = m0; i <= m1; i += 1) {
					const k = j * W + i;
					bWas[k] = b[k];
					if (live[k] === 0) continue;
					if (live[k] === 1) {
						const c = j * N + i, among = sand[c - N - 1] + sand[c - N] + sand[c - 1] + sand[c];
						const heavy = (sand[c - N - 1] * density[c - N - 1] + sand[c - N] * density[c - N] + sand[c - 1] * density[c - 1] + sand[c] * density[c]) / among;
						b[k] += stiff * heavy * (u[k] - u[k - W] + v[j * N + i] - v[j * N + i - 1]) * perTwoH;
					} else if (j === 0) b[k] += stiff * 0.5 * (density[i - 1] + density[i]) * 2 * u[i] * perTwoH;
					else if (j === N) b[k] -= stiff * 0.5 * (density[(N - 1) * N + i - 1] + density[(N - 1) * N + i]) * 2 * u[(N - 1) * W + i] * perTwoH;
					else if (i === 0) b[k] += stiff * 0.5 * (density[(j - 1) * N] + density[j * N]) * 2 * v[j * N] * perTwoH;
					else b[k] -= stiff * 0.5 * (density[(j - 1) * N + N - 1] + density[j * N + N - 1]) * 2 * v[j * N + N - 1] * perTwoH;
				}
			}
			// Cut back to what friction allows, each stress where it lives. A corner holds what the mean pressure of the cells around
			// it gives, against its own shear and the mean of those cells' stress. A cell holds the more of what its own pressure
			// gives and what its corners hold on the mean: at the top of a heap the cell's centre lies at the surface, where the
			// pressure is nothing, while its lower corners lie half a cell down and carry the shear that keeps the slope; measured
			// by its own pressure alone such a cell gave way at every slope, and the heap crept flat.
			for (let j = n0; j <= n1; j += 1) {
				for (let i = m0; i <= m1; i += 1) {
					const k = j * W + i;
					slides[k] = 0; hold[k] = 0;
					if (live[k] === 0) continue;
					if (live[k] === 1) {
						const c = j * N + i;
						const most = 0.25 * (limit[c - N - 1] + limit[c - N] + limit[c - 1] + limit[c]), normal = 0.25 * (a[c - N - 1] + a[c - N] + a[c - 1] + a[c]);
						const size2 = b[k] * b[k] + normal * normal;
						hold[k] = most;
						if (size2 > most * most) { b[k] *= most > 0 ? most / Math.sqrt(size2) : 0; slides[k] = 1; }
						continue;
					}
					// On a wall: the two cells that touch it there, and no more than the wall's own friction holds.
					const one = j === 0 ? i - 1 : j === N ? (N - 1) * N + i - 1 : i === 0 ? (j - 1) * N : (j - 1) * N + N - 1;
					const two = j === 0 || j === N ? one + 1 : one + N;
					const most = wallMu * 0.5 * (Math.max(0, p[one] - pore[one]) + Math.max(0, p[two] - pore[two])) + sticks;
					hold[k] = 0.5 * (limit[one] + limit[two]);
					if (b[k] > most) { b[k] = most; slides[k] = 1; } else if (b[k] < -most) { b[k] = -most; slides[k] = 1; }
				}
			}
			for (let j = j0; j <= j1; j += 1) {
				for (let i = i0; i <= i1; i += 1) {
					const c = j * N + i;
					yields[c] = 0;
					if (sand[c] === 0) continue;
					const k = j * W + i, shear = 0.25 * (b[k] + b[k + 1] + b[k + W] + b[k + W + 1]);
					const size2 = a[c] * a[c] + shear * shear, most = Math.max(limit[c], 0.25 * (hold[k] + hold[k + 1] + hold[k + W] + hold[k + W + 1]));
					if (size2 > most * most) { a[c] *= most > 0 ? most / Math.sqrt(size2) : 0; yields[c] = 1; }
					// (A cell with a corner among the cells that slides is sheared there.)
					else if ((live[k] === 1 && slides[k] !== 0) || (live[k + 1] === 1 && slides[k + 1] !== 0) || (live[k + W] === 1 && slides[k + W] !== 0) || (live[k + W + 1] === 1 && slides[k + W + 1] !== 0)) yields[c] = 1;
				}
			}
			for (let j = j0; j <= j1; j += 1) for (let i = i0; i <= i1; i += 1) { const c = j * N + i, by = a[c] - aWas[c]; if (by > changed) changed = by; else if (-by > changed) changed = -by; }
			for (let j = n0; j <= n1; j += 1) for (let i = m0; i <= m1; i += 1) { const k = j * W + i, by = b[k] - bWas[k]; if (by > changed) changed = by; else if (-by > changed) changed = -by; }
			g.rounds += 1;
			if (changed < GRAIN_QUIET) break;
			grainsToFaces(dt, false);
		}
		// Groups of cells that have not given way, joined through their faces.
		let groups = 0, yielding = 0;
		for (let j = j0; j <= j1; j += 1) for (let i = i0; i <= i1; i += 1) { const c = j * N + i; group[c] = 0; still[c] = 0; if (yields[c] !== 0) yielding += 1; }
		g.yielding = yielding;
		const uOpen = wall.uOpen, vOpen = wall.vOpen;
		for (let j = j0; j <= j1; j += 1) {
			for (let i = i0; i <= i1; i += 1) {
				const first = j * N + i;
				if (sand[first] === 0 || yields[first] !== 0 || group[first] !== 0) continue;
				groups += 1;
				let head = 0, tail = 0, sticking = false;
				found[tail++] = first; group[first] = groups;
				while (head < tail) {
					const c = found[head++], ci = c % N, cj = (c - ci) / N, k = cj * W + ci;
					// (It sticks to the box where a corner on a wall carries less than the wall's friction would hold.)
					if (!sticking) {
						if (cj === 0 && ((live[ci] === 2 && slides[ci] === 0) || (live[ci + 1] === 2 && slides[ci + 1] === 0))) sticking = true;
						else if (cj === N - 1 && ((live[N * W + ci] === 2 && slides[N * W + ci] === 0) || (live[N * W + ci + 1] === 2 && slides[N * W + ci + 1] === 0))) sticking = true;
						else if (ci === 0 && ((live[cj * W] === 2 && slides[cj * W] === 0) || (live[(cj + 1) * W] === 2 && slides[(cj + 1) * W] === 0))) sticking = true;
						else if (ci === N - 1 && ((live[cj * W + N] === 2 && slides[cj * W + N] === 0) || (live[(cj + 1) * W + N] === 2 && slides[(cj + 1) * W + N] === 0))) sticking = true;
					}
					if (ci > 0 && uOpen[k] > 0) { const o = c - 1; if (sand[o] !== 0 && yields[o] === 0 && group[o] === 0) { group[o] = groups; found[tail++] = o; } }
					if (ci < N - 1 && uOpen[k + 1] > 0) { const o = c + 1; if (sand[o] !== 0 && yields[o] === 0 && group[o] === 0) { group[o] = groups; found[tail++] = o; } }
					if (cj > 0 && vOpen[c] > 0) { const o = c - N; if (sand[o] !== 0 && yields[o] === 0 && group[o] === 0) { group[o] = groups; found[tail++] = o; } }
					if (cj < N - 1 && vOpen[c + N] > 0) { const o = c + N; if (sand[o] !== 0 && yields[o] === 0 && group[o] === 0) { group[o] = groups; found[tail++] = o; } }
				}
				// A face is the group's own where the cell beyond it is the group's too, or holds no liquid: the faces towards a liquid
				// and towards sand that flows keep what the pressure gave them, so that what lies there is not squeezed.
				const mine = (c, o) => group[o] === groups || fluid[o] === 0;
				if (sticking) {
					for (let at = 0; at < tail; at += 1) {
						const c = found[at], ci = c % N, cj = (c - ci) / N, k = cj * W + ci;
						still[c] = 1;
						if (ci > 0 && mine(c, c - 1)) u[k] = 0;
						if (ci < N - 1 && mine(c, c + 1)) u[k + 1] = 0;
						if (cj > 0 && mine(c, c - N)) v[c] = 0;
						if (cj < N - 1 && mine(c, c + N)) v[c + N] = 0;
					}
					g.resting += tail;
					continue;
				}
				// A piece that sticks to nothing keeps its momentum and its turning, and loses the rest of its motion: the least squares fit
				// of a stiff motion to its faces, each weighed by the mass it carries.
				let m = 0, mx = 0, my = 0;
				for (let at = 0; at < tail; at += 1) { const c = found[at], ci = c % N, cj = (c - ci) / N; m += density[c]; mx += density[c] * (ci + 0.5); my += density[c] * (cj + 0.5); }
				const cx = (mx / m) * H, cy = (my / m) * H;
				// Unknowns: the piece's velocity (X, Y) and its rate of turning T. A face of u at (x, y) reads X - T (y - cy); one of v, Y + T (x - cx).
				let sXX = 0, sXT = 0, sYY = 0, sYT = 0, sTT = 0, rX = 0, rY = 0, rT = 0;
				for (let at = 0; at < tail; at += 1) {
					const c = found[at], ci = c % N, cj = (c - ci) / N, k = cj * W + ci, weight = 0.5 * density[c];
					for (let side = 0; side < 2; side += 1) {
						const i = ci + side, o = side === 0 ? c - 1 : c + 1;
						if (i > 0 && i < N && !mine(c, o)) continue;
						const arm = -((cj + 0.5) * H - cy), value = i === 0 || i === N ? 0 : u[k + side];
						sXX += weight; sXT += weight * arm; sTT += weight * arm * arm; rX += weight * value; rT += weight * arm * value;
					}
					for (let side = 0; side < 2; side += 1) {
						const j2 = cj + side, o = side === 0 ? c - N : c + N;
						if (j2 > 0 && j2 < N && !mine(c, o)) continue;
						const arm = (ci + 0.5) * H - cx, value = j2 === 0 || j2 === N ? 0 : v[c + side * N];
						sYY += weight; sYT += weight * arm; sTT += weight * arm * arm; rY += weight * value; rT += weight * arm * value;
					}
				}
				// [sXX 0 sXT; 0 sYY sYT; sXT sYT sTT] [X Y T] = [rX rY rT]
				let X = 0, Y = 0, T = 0;
				if (sXX > 0 && sYY > 0) {
					const lower = sTT - (sXT * sXT) / sXX - (sYT * sYT) / sYY;
					T = lower > 1e-12 * sTT && tail > 1 ? (rT - (sXT * rX) / sXX - (sYT * rY) / sYY) / lower : 0;
					X = (rX - sXT * T) / sXX; Y = (rY - sYT * T) / sYY;
				}
				for (let at = 0; at < tail; at += 1) {
					const c = found[at], ci = c % N, cj = (c - ci) / N, k = cj * W + ci;
					const ux = X - T * ((cj + 0.5) * H - cy), uy0 = (ci + 0.5) * H - cx;
					if (ci > 0 && mine(c, c - 1)) u[k] = ux;
					if (ci < N - 1 && mine(c, c + 1)) u[k + 1] = ux;
					if (cj > 0 && mine(c, c - N)) v[c] = Y + T * uy0;
					if (cj < N - 1 && mine(c, c + N)) v[c + N] = Y + T * uy0;
				}
				g.moving += 1;
			}
		}
		g.groups = groups;
		rubLooseGrains(dt, gx, gy);
		// The loose grains on top of sand that lies still lie still with it. They are in cells too thinly filled to be liquid,
		// where nothing but gravity would move them: without this a pile sheds its skin down its slope, slowly, until it is flat.
		const amount = g.amount, share = g.share, least = options.grainShare;
		const a0 = Math.max(0, i0 - 1), a1 = Math.min(N - 1, i1 + 1), b0 = Math.max(0, j0 - 1), b1 = Math.min(N - 1, j1 + 1);
		for (let j = b0; j <= b1; j += 1) {
			for (let i = a0; i <= a1; i += 1) {
				const c = j * N + i;
				if (fluid[c] !== 0 || !(amount[c] > 0) || share[c] < least) continue;
				if (!((i > 0 && still[c - 1] === 1) || (i < N - 1 && still[c + 1] === 1) || (j > 0 && still[c - N] === 1) || (j < N - 1 && still[c + N] === 1))) continue;
				const k = j * W + i;
				still[c] = 2;
				if (i > 0 && (fluid[c - 1] === 0 || still[c - 1] === 1)) u[k] = 0;
				if (i < N - 1 && (fluid[c + 1] === 0 || still[c + 1] === 1)) u[k + 1] = 0;
				if (j > 0 && (fluid[c - N] === 0 || still[c - N] === 1)) v[c] = 0;
				if (j < N - 1 && (fluid[c + N] === 0 || still[c + N] === 1)) v[c + N] = 0;
			}
		}
	}

	/**
	 * Grains too thinly spread to be liquid (the front of a slide, a few grains deep) rub on the wall they lie on: gravity
	 * presses them on it, and the wall's friction takes that much of their speed along it in a step. Without this the front
	 * of a falling column ran over the floor as on ice, to the far wall, and lay there as a shelf.
	 */
	function rubLooseGrains(dt, gx, gy) {
		const { amount } = grains, fluid = cells.fluid, u = U.value, v = V.value, W = N + 1, mu = options.grainWall;
		const loose = (c) => fluid[c] === 0 && amount[c] > 0, dry = (c) => fluid[c] === 0;
		const rub = (field, k, most) => { const value = field[k]; field[k] = value > most ? value - most : value < -most ? value + most : 0; };
		const floor = mu * Math.max(0, -gy) * dt, lid = mu * Math.max(0, gy) * dt, west = mu * Math.max(0, -gx) * dt, east = mu * Math.max(0, gx) * dt;
		for (let i = 1; i < N; i += 1) {
			if (floor > 0 && dry(i - 1) && dry(i) && (loose(i - 1) || loose(i))) rub(u, i, floor);
			const top = (N - 1) * N + i;
			if (lid > 0 && dry(top - 1) && dry(top) && (loose(top - 1) || loose(top))) rub(u, (N - 1) * W + i, lid);
		}
		for (let j = 1; j < N; j += 1) {
			const left = j * N, right = j * N + N - 1;
			if (west > 0 && dry(left - N) && dry(left) && (loose(left - N) || loose(left))) rub(v, left, west);
			if (east > 0 && dry(right - N) && dry(right) && (loose(right - N) || loose(right))) rub(v, right, east);
		}
	}

	/** The grains of a group that lies still stay where they came to rest: the spacing of the particles does not move them. */
	function holdGrains() {
		const { x, y, kind } = particles, n = particles.n, { shiftX, shiftY } = pairs, still = grains.still;
		for (let p = 0; p < n; p += 1) {
			if (grainKind[kind[p]] === 0) continue;
			const c = Math.min(N - 1, Math.floor(y[p] * PER_H)) * N + Math.min(N - 1, Math.floor(x[p] * PER_H));
			if (still[c] !== 0) { shiftX[p] = 0; shiftY[p] = 0; }
		}
	}

	function clearGrains() {
		const g = grains;
		for (const value of Object.values(g)) if (ArrayBuffer.isView(value)) value.fill(0);
		g.on = false; g.i0 = 0; g.i1 = -1; g.j0 = 0; g.j1 = -1; g.cells = 0; g.yielding = 0; g.groups = 0; g.resting = 0; g.moving = 0;
		grainKind.fill(0);
	}

	function readGrains() {
		const g = grains;
		if (!g.on) return null;
		let most = 0;
		for (let c = 0; c < N * N; c += 1) { const size = Math.abs(g.a[c]); if (size > most) most = size; }
		return { cells: g.cells, yielding: g.yielding, groups: g.groups, resting: g.resting, moving: g.moving, rounds: g.rounds, stress: most, friction: options.grainFriction, wall: options.grainWall };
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
	 * Record 63. The pressure an inlet holds the membrane with and the one an outlet pushes it with (Pa): each on the
	 * length of membrane that lies across the mouth, so that a mouth of 8 mm holds up to 48 N per metre of depth
	 * and pushes with up to 24. A node is pushed no faster than BAG_PUSHED, and the inlet's damper reaches its most
	 * at BAG_GRIP (m/s).
	 */
	const BAG_SUCK = 3000, BAG_BLOW = 1500, BAG_PUSHED = 0.3, BAG_GRIP = 0.1;
	/**
	 * The drag that stands for the friction is reckoned with how fast a node slid before. Where a node then
	 * slides more than this many times faster, the friction came out that many times stronger than its most:
	 * the step is solved over with the drag reckoned anew (`bagSlips`).
	 */
	const BAG_SLIPS = 2;
	const perNode = () => new Float64Array(MOST_NODES);
	const MOST_TOUCHES = 2 * MOST_NODES;
	const makeBag = () => ({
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
		full: 1,
		/**
		 * (Record 85, with other bags in the box: see `touch`.) What the places where bags touch add to this bag's part of the pressure
		 * equation: the node each pushes, the push's direction times its share over h, and the place it belongs to. And, by node and
		 * other bag, whether the node was held off that bag in the last step and with how much.
		 */
		touches: 0, touchNode: new Int16Array(2 * MOST_TOUCHES), touchX: new Float64Array(2 * MOST_TOUCHES), touchY: new Float64Array(2 * MOST_TOUCHES), touchOf: new Int16Array(2 * MOST_TOUCHES), work2: new Float64Array(2 * MOST_NODES), answers: false,
		touchHeld: new Uint8Array(MOST_NODES * MOST_BAGS), touchP: new Float64Array(MOST_NODES * MOST_BAGS),
		/** How hard the other bags pushed this one in the last step, all their places together (N for a metre of depth). */
		pushX: 0, pushY: 0, touchCount: 0,
		/** (Record 86.) The same memory for the places on blocks: a node of this bag on a block, and a block's corner on this bag. */
		blockHeld: new Uint8Array(MOST_NODES * MOST_SOLIDS), blockP: new Float64Array(MOST_NODES * MOST_SOLIDS), cornerHeld: new Uint8Array(MOST_SOLIDS * MOST_CORNERS), cornerP: new Float64Array(MOST_SOLIDS * MOST_CORNERS),
		/**
		 * (Record 88.) A bag of gas, a balloon: `gas` says that the bag holds no liquid but gas, at one pressure all through. `gasBase` is
		 * the pressure its gas is counted from (Pa: the atmosphere's, or the real one where the box has none), `gasAmount` what it holds
		 * (Pa m^2: the area it takes times the pressure it takes it at), `gasFull` what filled it as it was laid, and `gasPush` its pressure
		 * over the base (Pa). For the step in
		 * hand: its row `gasSoft p + g . w = gasRow` (see `gasAhead`), `gasG` (g: what a unit of each node's velocity adds to the bag's
		 * area, over h^2), `gasZ` (the membrane's answer to g) and `gasT` (what the row is divided by once the membrane is in it).
		 */
		gas: false, gasBase: 0, gasAmount: 0, gasFull: 0, gasLeast: 0, gasPush: 0, gasRow: 0, gasSoft: 0, gasT: 0, gasG: new Float64Array(2 * MOST_NODES), gasZ: new Float64Array(2 * MOST_NODES)
	});
	const bag = makeBag();
	/**
	 * (Record 85: several bags.) `bags.count` bags stand in the box, each with liquid of its own. The functions of a bag work on the one
	 * in hand: `bag` holds its nodes and numbers, set 0 its liquid (`use`). `useBag` exchanges them: what `bag` held goes to `bagStores`
	 * (the arrays themselves; nothing is copied but the numbers), and with it what else belongs to that bag's liquid alone (`bagExtras`:
	 * what `calmAsks` knows of its pressures, the room its vapours take, what its cells hold dissolved).
	 *   With more than one bag the box is stepped by `stepBags`: every bag's liquid, the liquid around them (none, in the air) and every
	 * membrane in one pressure solve, as one bag with liquid around it is (`stepBoth`, record 32).
	 */
	const bags = { count: 0, rounds: 0, nearest: Infinity, lost: 0, closing: 0, relaid: 0, gaveWay: 0 };
	const bagStores = [], bagExtras = [];
	/** What a further bag needs: a set of arrays for its liquid, and a store for what `bag` holds while another bag is in hand. */
	const SET_BYTES = 5 << 18; // (They take 1.1 MB as the box is now; an array that finds no room is made by itself.)
	function setOfBag(b) {
		if (b === 0 || bagStores[b]) return;
		aside = { buffer: new ArrayBuffer(SET_BYTES), taken: 0 };
		let set;
		try { set = makeSet(); bagStores[b] = makeBag(); } finally { aside = null; }
		if (Object.keys(bagStores[b]).length !== BAG_FIELDS) throw new Error('copyBag does not know every field of a bag');
		sets[b + 1] = set;
		arrays.push(...[set.U, set.V, set.cells, set.fine, set.particles, set].flatMap((group) => Object.values(group).filter((value) => ArrayBuffer.isView(value))));
		bagExtras[b] = { calm: { steady: new Float64Array(N * N), known: new Uint8Array(N * N), swing: new Float64Array(N * N), asked: new Float64Array(N * N) }, swollen: 0, held: new Float64Array(N * N * MOST_SOLUTES) };
	}
	/**
	 * `Object.assign(to, from)` for two bags, every field by name: that takes a fortieth of the time, and a bag is taken in hand some
	 * thirty times an update. (A field added to `makeBag` is to be added here: `setOfBag` counts them.)
	 */
	const BAG_FIELDS = 120;
	/** (Record 88.) The pressure a balloon's gas is counted from in a box that has no atmosphere of its own (Pa). */
	const GAS_BASE = 101325;
	/** (Record 88.) How much harder a balloon's membrane rubs on the panes than water does (`rubOnPanes`). */
	const BAG_GAS_RUB = 4;
	/**
	 * (Record 88.) How little gas a balloon keeps: BAG_GAS_TAUT times what leaves its membrane without pull when it is round (two
	 * thirds of what filled it, at the pull and stiffness the page starts with). A slack membrane does not hold the liquid off: with
	 * 0.6 of its gas, shaken in water, liquid was found within it 4,000 times a second and put out again; with 0.4 it folded over
	 * itself. And how much it takes, as a share of what filled it as it was laid: BAG_GAS_MOST.
	 */
	const BAG_GAS_TAUT = 1.1, BAG_GAS_MOST = 3;
	function copyBag(to, from) {
		to.on = from.on; to.n = from.n; to.x = from.x; to.y = from.y; to.wx = from.wx; to.wy = from.wy; to.rest = from.rest; to.stiffness = from.stiffness;
		to.sigma = from.sigma; to.mass = from.mass; to.dx = from.dx; to.dy = from.dy; to.length = from.length; to.tension = from.tension;
		to.stuck = from.stuck; to.goX = from.goX; to.goY = from.goY; to.fromX = from.fromX; to.fromY = from.fromY; to.pressX = from.pressX;
		to.pressY = from.pressY; to.friction = from.friction; to.slid = from.slid; to.at = from.at; to.band = from.band; to.ahead = from.ahead;
		to.work = from.work; to.scale = from.scale; to.type = from.type; to.reach = from.reach; to.mark = from.mark; to.fillNext = from.fillNext;
		to.massNext = from.massNext; to.covered = from.covered; to.sums = from.sums; to.i0 = from.i0; to.i1 = from.i1; to.j0 = from.j0; to.j1 = from.j1;
		to.uCross = from.uCross; to.vCross = from.vCross; to.uCount = from.uCount; to.vCount = from.vCount; to.cuts = from.cuts; to.pieces = from.pieces;
		to.pieceCell = from.pieceCell; to.pieceNode = from.pieceNode; to.pieceA = from.pieceA; to.pieceB = from.pieceB; to.pieceSlot = from.pieceSlot;
		to.immersed = from.immersed; to.pieceOwn = from.pieceOwn; to.pieceOut = from.pieceOut; to.pieceOutSlot = from.pieceOutSlot; to.seen = from.seen;
		to.entered = from.entered; to.pushed = from.pushed; to.swept = from.swept; to.flooded = from.flooded; to.wet = from.wet; to.wetBy = from.wetBy;
		to.passes = from.passes; to.passCell = from.passCell; to.passNode = from.passNode; to.bucketStart = from.bucketStart;
		to.bucketCursor = from.bucketCursor; to.bucketNode = from.bucketNode; to.uShut = from.uShut; to.uShutX = from.uShutX; to.uShutY = from.uShutY;
		to.uShutWX = from.uShutWX; to.uShutWY = from.uShutWY; to.uShutBy = from.uShutBy; to.uShutCount = from.uShutCount; to.vShut = from.vShut;
		to.vShutX = from.vShutX; to.vShutY = from.vShutY; to.vShutWX = from.vShutWX; to.vShutWY = from.vShutWY; to.vShutBy = from.vShutBy;
		to.vShutCount = from.vShutCount; to.lost = from.lost; to.put = from.put; to.escaped = from.escaped; to.deepest = from.deepest;
		to.cells = from.cells; to.middleX = from.middleX; to.middleY = from.middleY; to.flow = from.flow; to.up = from.up; to.down = from.down;
		to.laplace = from.laplace; to.full = from.full; to.touches = from.touches; to.touchNode = from.touchNode; to.touchX = from.touchX;
		to.touchY = from.touchY; to.touchOf = from.touchOf; to.work2 = from.work2; to.answers = from.answers; to.touchHeld = from.touchHeld;
		to.touchP = from.touchP; to.pushX = from.pushX; to.pushY = from.pushY; to.touchCount = from.touchCount; to.blockHeld = from.blockHeld;
		to.blockP = from.blockP; to.cornerHeld = from.cornerHeld; to.cornerP = from.cornerP;
		to.gas = from.gas; to.gasBase = from.gasBase; to.gasAmount = from.gasAmount; to.gasFull = from.gasFull; to.gasLeast = from.gasLeast; to.gasPush = from.gasPush; to.gasRow = from.gasRow; to.gasSoft = from.gasSoft;
		to.gasT = from.gasT; to.gasG = from.gasG; to.gasZ = from.gasZ;
	}
	/**
	 * Takes a bag in hand: its nodes and numbers into `bag`, and, where a bag's liquid is in hand, its liquid. (With the liquid around
	 * the bags in hand, that stays in hand: `use(0)` then takes the liquid of the bag now in hand.)
	 */
	function useBag(b) {
		if (b === bagInHand) return;
		copyBag((bagStores[bagInHand] ??= { ...bag }), bag);
		const mine = (bagExtras[bagInHand] ??= {});
		mine.calm = calm[0]; mine.swollen = swollen[0]; mine.held = solutes.held[0];
		bagInHand = b;
		copyBag(bag, bagStores[b]);
		const its = bagExtras[b];
		calm[0] = its.calm; swollen[0] = its.swollen; solutes.held[0] = its.held;
		if (inHand === 0) useSet(b === 0 ? 0 : b + 1);
	}
	/** Bag `b`, whichever bag is in hand (the arrays are the same; the numbers of the one in hand are in `bag`). */
	function bagOf(b) { return b === bagInHand ? bag : bagStores[b]; }
	/**
	 * (Record 85.) Where bags touch. A spring between the membranes does not hold them apart (record 84: soft, they sink into one another;
	 * stiff, the box blows up), so what holds them apart is one more unknown of the pressure equation for every place where they are about
	 * to meet: a node of one bag near a segment of another (`findTouches`). Its unknown is the push between the two, as a pressure on a
	 * length h of membrane: on the node along the way out of the other bag, and the other way on the segment's two nodes, shared as the
	 * node lies between them. Its row says that the two do not come closer in the step than the gap between them (less BAG_TOUCH, which
	 * stays open: the membranes are drawn as two lines). A push cannot pull: a place whose push comes out negative is let go and the
	 * step solved again, and one let go that closes faster than its row allows is taken back, as the cells of a liquid are (`letGo`,
	 * `takeBack`).
	 *   Where the two are closer than that already, the solve keeps them from closing further and asks no more (record 86). Asked to part
	 * at the rate that mends it within an update, as record 85 had it, a bag shut in among blocks that cannot move had nowhere to part
	 * to, and the solve answered a wish for 19 mm/s with a million pascals; three small bags among blocks, shaken hard, were thrown
	 * across the box by a node that lay 14 mm in another bag. The membranes part afterwards instead, by themselves (`nodesGiveWay`):
	 * their nodes take the speed the place asks (`part`: the gap mended within an update, no faster than SOLID_OUT), and the liquid
	 * learns of it in the next step, as it learns of what the blocks settle among themselves.
	 *   The pushes are not among the unknowns the conjugate gradients see. Left there (as rows of their own, the first way this was
	 * built), a push and the pressure of the cell behind the node it pushes nearly undo one another, a pair for every place, and the
	 * solve took 36 to 113 iterations where one bag takes 13. They are taken out exactly instead (`holdTouches`): with the places that
	 * hold, the membranes answer a pressure as bodies that lean on one another do, `W - W J^T S^-1 J W` in place of `W`, where `J` are
	 * the places' rows and `S = give + dt h^2 J W J^T` is small and dense (as many rows as places hold) and factorised once a solve.
	 *   Every push gives a little, BAG_GIVES of what a node alone would (two bags that lie on one another are 0.04 mm closer than
	 * BAG_TOUCH for it): a node is often held off a segment, and a node of that segment off the first one's segments, by rows that say
	 * the same thing, and without the give the pressure equation would have no single answer.
	 *   Nothing rubs between two bags, nor between a bag and a block.
	 *   (Record 86.) Blocks beside bags are held off the membranes in the same way: a node of a membrane against the block's nearest side
	 * (or the corner beyond that side's end), and a corner of the block against the membrane's nearest segment. The block's part of
	 * such a row is its three speeds, and its answer to a push is `solids.give`, which knows the rows that tie blocks to one another, to
	 * the walls and to the floor: a block that lies on the floor is not pushed into it.
	 */
	const BAG_TOUCH = 0.0004, BAG_GIVES = 0.002, BAG_ROUNDS = 6, BAG_PULLS = 5, BAG_CLOSES = 2;
	/**
	 * A place is laid out once for a step, a node of one bag against a segment of the other, and holds only while the node stays near
	 * that segment. Two bags that spread on the floor as they landed met at 1.5 m/s: their membranes moved 14 mm against one another in
	 * a step, three nodes on, and lay 1.3 mm in one another for an update. So where membranes are within BAG_NEAR of one another, or
	 * would be after one more step, a step is no longer than they need to move BAG_STRIDE against one another (`update`; `bags.closing`
	 * is how fast they did in the last step): 0.3 mm in one another then, and bags that are shaken together take no more steps for it
	 * than they did. (Bags thrown at one another at 7 m/s, from further off than BAG_NEAR, lay 7 mm in one another until the step
	 * before they meet counted too.)
	 */
	const BAG_NEAR = 0.004, BAG_STRIDE = 0.006;
	const touch = {
		count: 0, held: 0,
		bagA: new Int8Array(MOST_TOUCHES), node: new Int16Array(MOST_TOUCHES), bagB: new Int8Array(MOST_TOUCHES), segment: new Int16Array(MOST_TOUCHES),
		along: new Float64Array(MOST_TOUCHES), nx: new Float64Array(MOST_TOUCHES), ny: new Float64Array(MOST_TOUCHES),
		/** How fast the two may close (m/s; negative: they are to part), the row's right-hand side, its give, and what a node alone would answer a push with. */
		row: new Float64Array(MOST_TOUCHES), part: new Float64Array(MOST_TOUCHES), rhs: new Float64Array(MOST_TOUCHES), soft: new Float64Array(MOST_TOUCHES), guess: new Float64Array(MOST_TOUCHES),
		on: new Uint8Array(MOST_TOUCHES), p: new Float64Array(MOST_TOUCHES), slot: new Int32Array(MOST_TOUCHES),
		/**
		 * (Record 86.) A place between a bag and a block: `block` (-1 between two bags), and `kind`: 1 a node of bag `bagA` on the block
		 * (`segment` the block's side), 2 a corner of the block (`node`) on a segment of bag `bagA`. `jx`, `jy`, `jt`: what a unit of each
		 * of the block's three speeds does to how fast the place parts.
		 */
		block: new Int8Array(MOST_TOUCHES), kind: new Uint8Array(MOST_TOUCHES), jx: new Float64Array(MOST_TOUCHES), jy: new Float64Array(MOST_TOUCHES), jt: new Float64Array(MOST_TOUCHES)
	};
	/**
	 * The places where bags are about to meet, as the step begins: every node of a bag that lies within reach of another bag's membrane,
	 * or within that bag. The reach is what the fastest node moves in two and a half steps (half a cell at the least).
	 */
	/**
	 * (Record 86.) Whether the point lies within the closed line of `n` nodes: by how often a ray from it crosses the line. Asked where
	 * the two segments at the nearest node say that the point lies within: where a membrane is folded back on itself (a node caught
	 * under a block's edge) the two have no way out between them to tell by, and said so of points 20 mm outside the bag.
	 */
	function insideLine(x, y, n, px, py) {
		let inside = false;
		for (let k = 0, j = n - 1; k < n; j = k, k += 1) if ((y[k] > py) !== (y[j] > py) && px < ((x[j] - x[k]) * (py - y[k])) / (y[j] - y[k]) + x[k]) inside = !inside;
		return inside;
	}
	function findTouches(dt) {
		const count = bags.count, gx = job[J_GX], gy = job[J_GY];
		let fastest = 0;
		for (let b = 0; b < count; b += 1) { const B = bagOf(b), { n, wx, wy } = B; B.touches = 0; for (let k = 0; k < n; k += 1) { const v2 = wx[k] * wx[k] + wy[k] * wy[k]; if (v2 > fastest) fastest = v2; } }
		const reach = Math.max(0.5 * H, 2.5 * dt * (Math.sqrt(fastest) + dt * Math.sqrt(gx * gx + gy * gy)));
		const slow = dt > MACRO ? dt : MACRO;
		let found = 0, lost = 0, nearest = Infinity, closing = 0;
		for (let a = 0; a < count; a += 1) {
			const A = bagOf(a), an = A.n, ax = A.x, ay = A.y;
			for (let b = 0; b < count; b += 1) {
				if (b === a) continue;
				const B = bagOf(b), bn = B.n, bx = B.x, by = B.y, ex = B.dx, ey = B.dy, el = B.length;
				let left = Infinity, right = -Infinity, low = Infinity, high = -Infinity;
				for (let m = 0; m < bn; m += 1) { if (bx[m] < left) left = bx[m]; if (bx[m] > right) right = bx[m]; if (by[m] < low) low = by[m]; if (by[m] > high) high = by[m]; }
				left -= reach; right += reach; low -= reach; high += reach;
				for (let k = 0; k < an; k += 1) {
					const px = ax[k], py = ay[k];
					if (px < left || px > right || py < low || py > high) continue;
					let best = Infinity, which = -1, along = 0;
					for (let m = 0; m < bn; m += 1) {
						const l = el[m];
						if (!(l > 0)) continue;
						const rx = px - bx[m], ry = py - by[m];
						let t = rx * ex[m] + ry * ey[m];
						if (t < 0) t = 0; else if (t > l) t = l;
						const qx = rx - t * ex[m], qy = ry - t * ey[m], d2 = qx * qx + qy * qy;
						if (d2 < best) { best = d2; which = m; along = t; }
					}
					if (which < 0) continue;
					// The way out of the other bag there, and how far outside it the node lies (negative: within), as `keepAround` finds it.
					const l = el[which], next = which + 1 < bn ? which + 1 : 0;
					let nx, ny, far;
					if (along > 0 && along < l) { nx = ey[which]; ny = -ex[which]; far = (px - bx[which]) * nx + (py - by[which]) * ny; }
					else {
						const v = along > 0 ? next : which, before = v > 0 ? v - 1 : bn - 1;
						let ox = ey[before] + ey[v], oy = -(ex[before] + ex[v]);
						const ol = Math.sqrt(ox * ox + oy * oy);
						if (ol > 0) { ox /= ol; oy /= ol; } else { ox = ey[v]; oy = -ex[v]; }
						const rx = px - bx[v], ry = py - by[v], away = Math.sqrt(best);
						let beyond = rx * ox + ry * oy >= 0;
						if (!beyond && !insideLine(bx, by, bn, px, py)) beyond = true;
						far = beyond ? away : -away;
						if (beyond && away > 1e-9) { nx = rx / away; ny = ry / away; } else { nx = ox; ny = oy; }
					}
					if (far < nearest) nearest = far;
					if (!(far < reach)) continue;
					if (found === MOST_TOUCHES) { lost += 1; continue; }
					const i = found, t = along / l, gap = far - BAG_TOUCH, key = k * MOST_BAGS + b;
					// (How fast the two move against one another, where they are within BAG_NEAR or would be after a step like this one.)
					{ const rx = A.wx[k] - (1 - t) * B.wx[which] - t * B.wx[next], ry = A.wy[k] - (1 - t) * B.wy[which] - t * B.wy[next], v2 = rx * rx + ry * ry, off = far - BAG_NEAR; if (v2 > closing && (off < 0 || off * off < v2 * dt * dt)) closing = v2; }
					found += 1;
					touch.bagA[i] = a; touch.node[i] = k; touch.bagB[i] = b; touch.segment[i] = which; touch.along[i] = t; touch.nx[i] = nx; touch.ny[i] = ny;
					touch.block[i] = -1; touch.kind[i] = 0;
					// (Record 86: in the solve the two are not asked to part, only not to close; `part` is what `nodesGiveWay` asks of the nodes.)
					touch.part[i] = gap >= 0 ? gap / dt : Math.max(gap / slow, -SOLID_OUT); touch.row[i] = gap >= 0 ? gap / dt : 0;
					touch.guess[i] = dt * (1 / A.mass + ((1 - t) * (1 - t) + t * t) / B.mass); touch.soft[i] = BAG_GIVES * touch.guess[i];
					touch.on[i] = A.touchHeld[key]; touch.p[i] = A.touchP[key];
					let e = A.touches;
					A.touchNode[e] = k; A.touchX[e] = PER_H * nx; A.touchY[e] = PER_H * ny; A.touchOf[e] = i; A.touches = e + 1;
					e = B.touches;
					if (t < 1) { B.touchNode[e] = which; B.touchX[e] = -PER_H * (1 - t) * nx; B.touchY[e] = -PER_H * (1 - t) * ny; B.touchOf[e] = i; e += 1; }
					if (t > 0) { B.touchNode[e] = next; B.touchX[e] = -PER_H * t * nx; B.touchY[e] = -PER_H * t * ny; B.touchOf[e] = i; e += 1; }
					B.touches = e;
				}
			}
		}
		// (Record 86: and the blocks beside the bags. A node of a membrane against the block: its nearest side, or the corner beyond that
		// side's end. A corner of the block against the membrane: its nearest segment, as a node of another bag would lie against it.)
		if (solids.on) {
			const S = solids, { atX, atY, outX, outY, outD } = S;
			for (let a = 0; a < count; a += 1) {
				const A = bagOf(a), an = A.n, ax = A.x, ay = A.y, ex = A.dx, ey = A.dy, el = A.length;
				let left = Infinity, right = -Infinity, low = Infinity, high = -Infinity;
				for (let m = 0; m < an; m += 1) { if (ax[m] < left) left = ax[m]; if (ax[m] > right) right = ax[m]; if (ay[m] < low) low = ay[m]; if (ay[m] > high) high = ay[m]; }
				for (let q = 0; q < S.count; q += 1) {
					const cx = S.x[q], cy = S.y[q], radius = S.radius[q], sides = S.n[q], base = q * MOST_CORNERS, vx = S.vx[q], vy = S.vy[q], spin = S.spin[q];
					const near = reach + 2.5 * dt * (Math.sqrt(vx * vx + vy * vy) + Math.abs(spin) * radius), wide = radius + near;
					if (cx + wide < left || cx - wide > right || cy + wide < low || cy - wide > high) continue;
					const perMass = S.fixed[q] ? 0 : S.perMass[q], perInertia = S.fixed[q] ? 0 : S.perInertia[q];
					for (let k = 0; k < an; k += 1) {
						const px = ax[k], py = ay[k];
						if ((px - cx) * (px - cx) + (py - cy) * (py - cy) > wide * wide) continue;
						let far = -Infinity, side = -1;
						for (let e = 0; e < sides; e += 1) { const d = outX[base + e] * px + outY[base + e] * py - outD[base + e]; if (d > far) { far = d; side = e; } }
						if (side < 0) continue;
						let nx = outX[base + side], ny = outY[base + side], fx = px - far * nx, fy = py - far * ny;
						if (far > 0) {
							const c0 = base + side, c1 = base + (side + 1 === sides ? 0 : side + 1), tx = atX[c1] - atX[c0], ty = atY[c1] - atY[c0], along = (fx - atX[c0]) * tx + (fy - atY[c0]) * ty;
							if (along < 0 || along > tx * tx + ty * ty) {
								const c = along < 0 ? c0 : c1, ox = px - atX[c], oy = py - atY[c], away = Math.sqrt(ox * ox + oy * oy);
								if (away > 1e-9) { nx = ox / away; ny = oy / away; far = away; fx = atX[c]; fy = atY[c]; }
							}
						}
						if (far < nearest) nearest = far;
						if (!(far < near)) continue;
						if (found === MOST_TOUCHES) { lost += 1; continue; }
						const i = found, gap = far - BAG_TOUCH, rx = fx - cx, ry = fy - cy, turn = rx * ny - ry * nx, key = k * MOST_SOLIDS + q;
						found += 1;
						touch.bagA[i] = a; touch.node[i] = k; touch.bagB[i] = -1; touch.segment[i] = side; touch.along[i] = 0; touch.nx[i] = nx; touch.ny[i] = ny;
						touch.block[i] = q; touch.kind[i] = 1; touch.jx[i] = -nx; touch.jy[i] = -ny; touch.jt[i] = -turn;
						// (Where they lie in one another already they part no faster than blocks are parted from one another.)
						// (In the solve the two are not asked to part, only not to close; `part` is what `nodesGiveWay` asks of the nodes.)
						touch.part[i] = gap >= 0 ? gap / dt : Math.max(gap / slow, -SOLID_OUT); touch.row[i] = gap >= 0 ? gap / dt : 0;
						touch.guess[i] = dt * (1 / A.mass + perMass + perInertia * turn * turn); touch.soft[i] = BAG_GIVES * touch.guess[i];
						touch.on[i] = A.blockHeld[key]; touch.p[i] = A.blockP[key];
						{ const ux = A.wx[k] - (vx - spin * ry), uy = A.wy[k] - (vy + spin * rx), v2 = ux * ux + uy * uy, off = far - BAG_NEAR; if (v2 > closing && (off < 0 || off * off < v2 * dt * dt)) closing = v2; }
						const e = A.touches;
						A.touchNode[e] = k; A.touchX[e] = PER_H * nx; A.touchY[e] = PER_H * ny; A.touchOf[e] = i; A.touches = e + 1;
					}
					for (let c = 0; c < sides; c += 1) {
						const px = atX[base + c], py = atY[base + c];
						if (px < left - near || px > right + near || py < low - near || py > high + near) continue;
						let best = Infinity, which = -1, along = 0;
						for (let m = 0; m < an; m += 1) {
							const l = el[m];
							if (!(l > 0)) continue;
							const rx = px - ax[m], ry = py - ay[m];
							let t = rx * ex[m] + ry * ey[m];
							if (t < 0) t = 0; else if (t > l) t = l;
							const qx = rx - t * ex[m], qy = ry - t * ey[m], d2 = qx * qx + qy * qy;
							if (d2 < best) { best = d2; which = m; along = t; }
						}
						if (which < 0) continue;
						const l = el[which], next = which + 1 < an ? which + 1 : 0;
						let nx, ny, far;
						if (along > 0 && along < l) { nx = ey[which]; ny = -ex[which]; far = (px - ax[which]) * nx + (py - ay[which]) * ny; }
						else {
							const v = along > 0 ? next : which, before = v > 0 ? v - 1 : an - 1;
							let ox = ey[before] + ey[v], oy = -(ex[before] + ex[v]);
							const ol = Math.sqrt(ox * ox + oy * oy);
							if (ol > 0) { ox /= ol; oy /= ol; } else { ox = ey[v]; oy = -ex[v]; }
							const rx = px - ax[v], ry = py - ay[v], away = Math.sqrt(best);
							let beyond = rx * ox + ry * oy >= 0;
							if (!beyond && !insideLine(ax, ay, an, px, py)) beyond = true;
							far = beyond ? away : -away;
							if (beyond && away > 1e-9) { nx = rx / away; ny = ry / away; } else { nx = ox; ny = oy; }
						}
						if (far < nearest) nearest = far;
						if (!(far < near)) continue;
						if (found === MOST_TOUCHES) { lost += 1; continue; }
						const i = found, t = along / l, gap = far - BAG_TOUCH, rx = px - cx, ry = py - cy, turn = rx * ny - ry * nx, key = q * MOST_CORNERS + c;
						found += 1;
						touch.bagA[i] = a; touch.node[i] = c; touch.bagB[i] = -1; touch.segment[i] = which; touch.along[i] = t; touch.nx[i] = nx; touch.ny[i] = ny;
						touch.block[i] = q; touch.kind[i] = 2; touch.jx[i] = nx; touch.jy[i] = ny; touch.jt[i] = turn;
						// (In the solve the two are not asked to part, only not to close; `part` is what `nodesGiveWay` asks of the nodes.)
						touch.part[i] = gap >= 0 ? gap / dt : Math.max(gap / slow, -SOLID_OUT); touch.row[i] = gap >= 0 ? gap / dt : 0;
						touch.guess[i] = dt * (((1 - t) * (1 - t) + t * t) / A.mass + perMass + perInertia * turn * turn); touch.soft[i] = BAG_GIVES * touch.guess[i];
						touch.on[i] = A.cornerHeld[key]; touch.p[i] = A.cornerP[key];
						{ const ux = vx - spin * ry - (1 - t) * A.wx[which] - t * A.wx[next], uy = vy + spin * rx - (1 - t) * A.wy[which] - t * A.wy[next], v2 = ux * ux + uy * uy, off = far - BAG_NEAR; if (v2 > closing && (off < 0 || off * off < v2 * dt * dt)) closing = v2; }
						let e = A.touches;
						if (t < 1) { A.touchNode[e] = which; A.touchX[e] = -PER_H * (1 - t) * nx; A.touchY[e] = -PER_H * (1 - t) * ny; A.touchOf[e] = i; e += 1; }
						if (t > 0) { A.touchNode[e] = next; A.touchX[e] = -PER_H * t * nx; A.touchY[e] = -PER_H * t * ny; A.touchOf[e] = i; e += 1; }
						A.touches = e;
					}
				}
			}
		}
		touch.count = found; bags.nearest = nearest; bags.lost += lost; bags.closing = Math.sqrt(closing);
	}
	/** Each bag's list of the places it has a part in, from the places as they are laid out: the node that is pushed, and the two nodes of the segment it is held off. */
	function listTouches() {
		const { count, bagA, node, bagB, segment, along, nx, ny, kind } = touch;
		for (let b = 0; b < bags.count; b += 1) bagOf(b).touches = 0;
		for (let i = 0; i < count; i += 1) {
			const A = bagOf(bagA[i]);
			// (A node of bag A: on a segment of another bag, or on a block.)
			if (kind[i] !== 2) { const e = A.touches; A.touchNode[e] = node[i]; A.touchX[e] = PER_H * nx[i]; A.touchY[e] = PER_H * ny[i]; A.touchOf[e] = i; A.touches = e + 1; }
			if (kind[i] === 1) continue;
			// (The segment: of bag B under a node of bag A, or of bag A under a block's corner.)
			const B = kind[i] === 2 ? A : bagOf(bagB[i]), m = segment[i], t = along[i], next = m + 1 < B.n ? m + 1 : 0;
			let e = B.touches;
			if (t < 1) { B.touchNode[e] = m; B.touchX[e] = -PER_H * (1 - t) * nx[i]; B.touchY[e] = -PER_H * (1 - t) * ny[i]; B.touchOf[e] = i; e += 1; }
			if (t > 0) { B.touchNode[e] = next; B.touchX[e] = -PER_H * t * nx[i]; B.touchY[e] = -PER_H * t * ny[i]; B.touchOf[e] = i; e += 1; }
			B.touches = e;
		}
	}
	/**
	 * After a solve: the places where a node would end the step within the other bag all the same, with the speeds the solve gave. A
	 * place is laid out as the step begins, the node against the segment nearest to it then, along the way out of the bag there. Where
	 * two membranes move far against one another in a step, or one bulges where the node arrives, that says too little: a large bag that
	 * fell on two small ones in a corner lay 7 mm in one of them for an update. Such a place is laid out anew, against the segment the
	 * node would end nearest to (of the BAG_AROUND on either side) and along the way out of the bag as that segment would lie; the step
	 * is then solved again, as it is for the nodes that arrive on a wall (`bagArrivals`). Returns how many.
	 */
	const BAG_AROUND = 3;
	function touchesArrive(dt) {
		const { count, bagA, node, bagB, segment, along, nx, ny, row, part, soft, guess, on } = touch, slow = dt > MACRO ? dt : MACRO;
		let found = 0;
		for (let i = 0; i < count; i += 1) {
			// (A place on a block is not laid out anew: a block's sides do not bend.)
			if (touch.kind[i] !== 0) continue;
			const A = bagOf(bagA[i]), B = bagOf(bagB[i]), k = node[i], bn = B.n, bx = B.x, by = B.y, wx = B.wx, wy = B.wy;
			const px = A.x[k] + dt * A.wx[k], py = A.y[k] + dt * A.wy[k];
			let best = Infinity, which = -1, t = 0, far = 0, ox = 0, oy = 0;
			for (let step = -BAG_AROUND; step <= BAG_AROUND; step += 1) {
				let m = segment[i] + step;
				if (m < 0) m += bn; else if (m >= bn) m -= bn;
				const next = m + 1 < bn ? m + 1 : 0, ax = bx[m] + dt * wx[m], ay = by[m] + dt * wy[m], cx = bx[next] + dt * wx[next] - ax, cy = by[next] + dt * wy[next] - ay, l2 = cx * cx + cy * cy;
				if (!(l2 > 0)) continue;
				let s = ((px - ax) * cx + (py - ay) * cy) / l2;
				if (s < 0) s = 0; else if (s > 1) s = 1;
				const qx = px - ax - s * cx, qy = py - ay - s * cy, d2 = qx * qx + qy * qy;
				if (d2 < best) { const l = Math.sqrt(l2); best = d2; which = m; t = s; ox = cy / l; oy = -cx / l; far = (px - ax) * ox + (py - ay) * oy; }
			}
			if (which < 0 || !(far < 0)) continue;
			// Laid out anew: how far the node is from that place of the segment now, along the way out as it will be.
			const next = which + 1 < bn ? which + 1 : 0, gap = (A.x[k] - (1 - t) * bx[which] - t * bx[next]) * ox + (A.y[k] - (1 - t) * by[which] - t * by[next]) * oy - BAG_TOUCH;
			// (A place that already says this is left: what it lacks is not where it is laid out.)
			if (on[i] && segment[i] === which && Math.abs(along[i] - t) < 0.05 && nx[i] * ox + ny[i] * oy > 0.999) continue;
			segment[i] = which; along[i] = t; nx[i] = ox; ny[i] = oy;
			part[i] = gap >= 0 ? gap / dt : Math.max(gap / slow, -SOLID_OUT); row[i] = gap >= 0 ? gap / dt : 0;
			guess[i] = dt * (1 / A.mass + ((1 - t) * (1 - t) + t * t) / B.mass); soft[i] = BAG_GIVES * guess[i];
			on[i] = 1;
			found += 1;
		}
		if (found > 0) listTouches();
		bags.relaid += found;
		return found;
	}
	/**
	 * The rows of the places where bags touch, once every bag's own step is known (`bagAhead`: the velocities the nodes would take from
	 * the membranes' pull and gravity alone): how fast the two would close by those, against how fast they may. `first` says that the
	 * step is being solved for the first time: a place that was held in the last step is held, and so is one that closes too fast already,
	 * by those velocities or by the ones the nodes had as the step began.
	 */
	/**
	 * (Record 86.) How fast a place on a block parts (m/s): the bag's part by its nodes' speeds ahead of the pressure (`ahead`) or the
	 * speeds they have (`wx`, `wy`), the block's by the three speeds given for it.
	 */
	function partsAtBlock(i, ahead, vx, vy, spin) {
		const { bagA, node, segment, along, nx, ny, kind, jx, jy, jt } = touch, A = bagOf(bagA[i]), own = jx[i] * vx + jy[i] * vy + jt[i] * spin;
		if (kind[i] === 1) {
			const k = node[i], a = A.at[k];
			return own + (ahead ? nx[i] * A.ahead[a] + ny[i] * A.ahead[a + 1] : nx[i] * A.wx[k] + ny[i] * A.wy[k]);
		}
		const m = segment[i], next = m + 1 < A.n ? m + 1 : 0, t = along[i], am = A.at[m], an = A.at[next];
		if (ahead) return own - nx[i] * ((1 - t) * A.ahead[am] + t * A.ahead[an]) - ny[i] * ((1 - t) * A.ahead[am + 1] + t * A.ahead[an + 1]);
		return own - nx[i] * ((1 - t) * A.wx[m] + t * A.wx[next]) - ny[i] * ((1 - t) * A.wy[m] + t * A.wy[next]);
	}
	/**
	 * (Record 86.) After the blocks' last word, the membranes give way. Two things leave a place between a membrane and a block closing
	 * faster than its row says once the solve is done. `finishSolids` settles among the blocks what the solve did not hold (the friction
	 * of a block that slides, a gap closed by the blocks alone), which the liquid sees in the next step; a membrane cannot wait. And every
	 * push gives a little (BAG_GIVES), by what a node alone would do with it: little where bags lie on one another along many nodes,
	 * much where a block's corner carries the whole push (a bag that shoved two blocks along the floor, 23 N/m through one corner, let
	 * that corner in by 0.5 mm a step, 1.3 mm in all). So with the blocks' speeds as they now are, the nodes of every such place take
	 * the speed its row says, the blocks keeping theirs. Two rounds: a node may stand in a place of its own and in one of a segment's.
	 * Returns how many places moved a node.
	 */
	function nodesGiveWay() {
		const { count, bagA, node, bagB, segment, along, nx, ny, part: row, kind, block } = touch, S = solids;
		let moved = 0;
		for (let round = 0; round < 2; round += 1) {
			for (let i = 0; i < count; i += 1) {
				if (kind[i] === 0) {
					// (Two bags: the node and the segment share it by what their nodes weigh.)
					const A = bagOf(bagA[i]), B = bagOf(bagB[i]), k = node[i], m = segment[i], next = m + 1 < B.n ? m + 1 : 0, t = along[i];
					const short = -row[i] - (nx[i] * (A.wx[k] - (1 - t) * B.wx[m] - t * B.wx[next]) + ny[i] * (A.wy[k] - (1 - t) * B.wy[m] - t * B.wy[next]));
					if (!(short > 1e-6)) continue;
					const own = 1 / A.mass, its = 1 / B.mass, by = short / (own + its * ((1 - t) * (1 - t) + t * t));
					A.wx[k] += by * own * nx[i]; A.wy[k] += by * own * ny[i];
					B.wx[m] -= by * its * (1 - t) * nx[i]; B.wy[m] -= by * its * (1 - t) * ny[i]; B.wx[next] -= by * its * t * nx[i]; B.wy[next] -= by * its * t * ny[i];
					if (round === 0) moved += 1;
					continue;
				}
				const q = block[i], short = -row[i] - partsAtBlock(i, false, S.vx[q], S.vy[q], S.spin[q]);
				if (!(short > 1e-6)) continue;
				const A = bagOf(bagA[i]);
				if (kind[i] === 1) { const k = node[i]; A.wx[k] += short * nx[i]; A.wy[k] += short * ny[i]; }
				else {
					const m = segment[i], next = m + 1 < A.n ? m + 1 : 0, t = along[i], by = short / ((1 - t) * (1 - t) + t * t);
					A.wx[m] -= by * (1 - t) * nx[i]; A.wy[m] -= by * (1 - t) * ny[i]; A.wx[next] -= by * t * nx[i]; A.wy[next] -= by * t * ny[i];
				}
				if (round === 0) moved += 1;
			}
		}
		bags.gaveWay += moved;
		return moved;
	}
	/** (Record 86.) No places any more: the bags hold nothing off until `findTouches` looks again. */
	function forgetTouches() {
		touch.count = 0; touch.held = 0; bags.nearest = Infinity; bags.closing = 0;
		for (let b = 0; b < bags.count; b += 1) { const B = bagOf(b); B.touches = 0; B.touchCount = 0; B.pushX = 0; B.pushY = 0; }
	}
	function touchRows(first) {
		const { count, bagA, node, bagB, segment, along, nx, ny, row, rhs, on, kind, block } = touch, S = solids;
		for (let i = 0; i < count; i += 1) {
			if (kind[i] !== 0) {
				const q = block[i], at = 3 * q;
				rhs[i] = -(partsAtBlock(i, true, S.ahead[at], S.ahead[at + 1], S.ahead[at + 2]) + row[i]) * PER_H;
				if (!first || on[i]) continue;
				if (rhs[i] > BAG_CLOSES || (partsAtBlock(i, false, S.vx[q], S.vy[q], S.spin[q]) + row[i]) * PER_H < -BAG_CLOSES) on[i] = 1;
				continue;
			}
			const A = bagOf(bagA[i]), B = bagOf(bagB[i]), a = A.at[node[i]], m = segment[i], bm = B.at[m], bn = B.at[m + 1 < B.n ? m + 1 : 0], t = along[i];
			const parting = nx[i] * (A.ahead[a] - (1 - t) * B.ahead[bm] - t * B.ahead[bn]) + ny[i] * (A.ahead[a + 1] - (1 - t) * B.ahead[bm + 1] - t * B.ahead[bn + 1]);
			rhs[i] = -(parting + row[i]) * PER_H;
			if (!first || on[i]) continue;
			// (As the nodes moved when the step began, which the pressures of the last step shaped: the better guess of the two.)
			const k = node[i], next = m + 1 < B.n ? m + 1 : 0;
			const before = nx[i] * (A.wx[k] - (1 - t) * B.wx[m] - t * B.wx[next]) + ny[i] * (A.wy[k] - (1 - t) * B.wy[m] - t * B.wy[next]);
			if (rhs[i] > BAG_CLOSES || (before + row[i]) * PER_H < -BAG_CLOSES) on[i] = 1;
		}
	}
	/**
	 * After a solve, with every bag's nodes at the velocities it gives them (`bagAfter`): lets go of the places whose push pulls, and
	 * takes back those let go that close faster than they may. Returns how many changed.
	 */
	function touchesChange() {
		const { count, bagA, node, bagB, segment, along, nx, ny, row, on, p, kind, block } = touch, speed = solids.speed;
		let changed = 0;
		for (let i = 0; i < count; i += 1) {
			if (on[i]) { if (p[i] < -BAG_PULLS) { on[i] = 0; p[i] = 0; changed += 1; } continue; }
			let parting;
			if (kind[i] !== 0) { const at = 3 * block[i]; parting = partsAtBlock(i, false, speed[at], speed[at + 1], speed[at + 2]); }
			else {
				const A = bagOf(bagA[i]), B = bagOf(bagB[i]), k = node[i], m = segment[i], next = m + 1 < B.n ? m + 1 : 0, t = along[i];
				parting = nx[i] * (A.wx[k] - (1 - t) * B.wx[m] - t * B.wx[next]) + ny[i] * (A.wy[k] - (1 - t) * B.wy[m] - t * B.wy[next]);
			}
			if ((parting + row[i]) * PER_H < -BAG_CLOSES) { on[i] = 1; changed += 1; }
		}
		return changed;
	}
	/** What the next step is to know of the places where bags touch: by node and other bag, whether it was held and with how much. */
	function keepTouches() {
		const { count, bagA, node, bagB, nx, ny, on, p, kind, block } = touch;
		let held = 0;
		for (let b = 0; b < bags.count; b += 1) { const B = bagOf(b); B.touchHeld.fill(0); B.touchP.fill(0); B.pushX = 0; B.pushY = 0; B.touchCount = 0; if (solids.on) { B.blockHeld.fill(0); B.blockP.fill(0); B.cornerHeld.fill(0); B.cornerP.fill(0); } }
		for (let i = 0; i < count; i += 1) {
			if (!on[i]) continue;
			const A = bagOf(bagA[i]), force = p[i] * H, pushed = p[i] > 0 ? p[i] : 0;
			held += 1; A.touchCount += 1;
			if (kind[i] === 0) {
				const B = bagOf(bagB[i]), key = node[i] * MOST_BAGS + bagB[i];
				A.touchHeld[key] = 1; A.touchP[key] = pushed; B.touchCount += 1;
				A.pushX += force * nx[i]; A.pushY += force * ny[i]; B.pushX -= force * nx[i]; B.pushY -= force * ny[i];
			} else if (kind[i] === 1) {
				const key = node[i] * MOST_SOLIDS + block[i];
				A.blockHeld[key] = 1; A.blockP[key] = pushed; A.pushX += force * nx[i]; A.pushY += force * ny[i];
			} else {
				const key = block[i] * MOST_CORNERS + node[i];
				A.cornerHeld[key] = 1; A.cornerP[key] = pushed; A.pushX -= force * nx[i]; A.pushY -= force * ny[i];
			}
		}
		touch.held = held;
	}
	/** `bandSolve` on the band of any bag. */
	function bandSolveOf(band, v, dof) {
		for (let i = 0; i < dof; i += 1) {
			let sum = v[i];
			for (let d = 1; d < BAND && d <= i; d += 1) sum -= band[i * BAND + d] * v[i - d];
			v[i] = sum * band[i * BAND];
		}
		for (let i = dof - 1; i >= 0; i -= 1) {
			let sum = v[i];
			for (let d = 1; d < BAND && i + d < dof; d += 1) sum -= band[(i + d) * BAND + d] * v[i + d];
			v[i] = sum * band[i * BAND];
		}
	}
	/**
	 * The places that hold, as a solve begins: `S = give + dt h^2 J W J^T` over them, factorised (Cholesky, the diagonal kept as its
	 * inverse). `hold.at` is each place's row in it (-1: it does not hold). No more than MOST_HELD hold at once.
	 */
	const MOST_HELD = 160;
	const hold = { count: 0, blocks: 0, cells: 0, of: new Int16Array(MOST_HELD), at: new Int16Array(MOST_TOUCHES), S: new Float64Array(MOST_HELD * MOST_HELD), c: new Float64Array(MOST_HELD), t: new Float64Array(MOST_DOF), g: new Float64Array(MOST_DOF), all: new Float64Array(MOST_DOF) };
	function holdTouches() {
		const { on, soft, p } = touch, { of, at, S } = hold;
		let rows = 0;
		for (let i = 0; i < touch.count; i += 1) {
			at[i] = -1;
			if (!on[i]) continue;
			if (rows === MOST_HELD) { on[i] = 0; p[i] = 0; bags.lost += 1; continue; }
			at[i] = rows; of[rows] = i; rows += 1;
		}
		hold.count = rows; hold.blocks = 0;
		if (rows === 0) return;
		S.fill(0, 0, rows * rows);
		for (let b = 0; b < bags.count; b += 1) {
			const B = bagOf(b), { n, at: order, work2, band, touches, touchNode, touchX, touchY, touchOf } = B, dof = 2 * n, scale = B.scale;
			for (let first = 0; first < touches; first += 1) {
				// (A place stands in a bag's list once, as the node it pushes, or twice in a row, as the two nodes of the segment.)
				const j = touchOf[first], column = at[j];
				if (column < 0 || (first > 0 && touchOf[first - 1] === j)) continue;
				work2.fill(0, 0, dof);
				for (let e = first; e < touches && touchOf[e] === j; e += 1) { const a = order[touchNode[e]]; work2[a] += touchX[e]; work2[a + 1] += touchY[e]; }
				bandSolveOf(band, work2, dof);
				if (B.gas) gasAnswer(B, work2);
				for (let e = 0; e < touches; e += 1) { const row = at[touchOf[e]]; if (row < 0) continue; const a = order[touchNode[e]]; S[row * rows + column] += scale * (touchX[e] * work2[a] + touchY[e] * work2[a + 1]); }
			}
		}
		// (Record 86: the places on blocks. A block answers a push as `give` says, which knows the rows that tie blocks to one another.)
		let onBlocks = 0;
		if (solids.on) {
			const dof = 3 * solids.count, give = solids.give, { block, jx, jy, jt } = touch, t = hold.t;
			for (let column = 0; column < rows; column += 1) {
				const j = of[column], q = block[j];
				if (q < 0) continue;
				onBlocks += 1;
				const a = 3 * q, x = PER_H * jx[j], y = PER_H * jy[j], turn = PER_H * jt[j];
				for (let k = 0; k < dof; k += 1) t[k] = give[k * dof + a] * x + give[k * dof + a + 1] * y + give[k * dof + a + 2] * turn;
				for (let row = 0; row < rows; row += 1) {
					const i = of[row], r = block[i];
					if (r >= 0) S[row * rows + column] += PER_H * (jx[i] * t[3 * r] + jy[i] * t[3 * r + 1] + jt[i] * t[3 * r + 2]);
				}
			}
		}
		hold.blocks = onBlocks;
		for (let k = 0; k < rows; k += 1) S[k * rows + k] += soft[of[k]];
		for (let j = 0; j < rows; j += 1) {
			let sum = S[j * rows + j];
			for (let k = 0; k < j; k += 1) sum -= S[j * rows + k] * S[j * rows + k];
			const inverse = 1 / Math.sqrt(sum > 1e-12 * soft[of[j]] ? sum : 1e-12 * soft[of[j]]);
			S[j * rows + j] = inverse;
			for (let i = j + 1; i < rows; i += 1) {
				let value = S[i * rows + j];
				for (let k = 0; k < j; k += 1) value -= S[i * rows + k] * S[j * rows + k];
				S[i * rows + j] = value * inverse;
			}
		}
	}
	/** `S^-1 v`, in place, with what `holdTouches` left. */
	function holdSolve(v) {
		const { count: rows, S } = hold;
		for (let i = 0; i < rows; i += 1) { let sum = v[i]; for (let k = 0; k < i; k += 1) sum -= S[i * rows + k] * v[k]; v[i] = sum * S[i * rows + i]; }
		for (let i = rows - 1; i >= 0; i -= 1) { let sum = v[i]; for (let k = i + 1; k < rows; k += 1) sum -= S[k * rows + i] * v[k]; v[i] = sum * S[i * rows + i]; }
	}
	/** Each bag's `work`: `W D^T v`, what its nodes answer the pressures `v` with (listed as the solver lists its cells). */
	function bagsAnswer(v) {
		for (let b = 0; b < bags.count; b += 1) {
			const B = bagOf(b), { n, at, work, band, pieces, pieceSlot, pieceOutSlot, pieceNode, pieceA, pieceB, dx, dy } = B, dof = 2 * n;
			work.fill(0, 0, dof);
			for (let s = 0; s < pieces; s += 1) {
				const value = v[pieceSlot[s]] - v[pieceOutSlot[s]];
				if (value === 0) continue;
				const k = pieceNode[s], a = at[k], c = at[k + 1 < n ? k + 1 : 0], nx = dy[k] * value, ny = -dx[k] * value;
				work[a] += pieceA[s] * nx; work[a + 1] += pieceA[s] * ny; work[c] += pieceB[s] * nx; work[c + 1] += pieceB[s] * ny;
			}
			bandSolveOf(band, work, dof);
			if (B.gas) gasAnswer(B, work);
		}
	}
	/** `dt h^2 J u` into `hold.c`: how fast the places that hold close by the nodes' answers in each bag's `work`. */
	function placesClose() {
		const { at: rowOf, c } = hold;
		c.fill(0, 0, hold.count);
		for (let b = 0; b < bags.count; b += 1) {
			const B = bagOf(b), { at, work, touches, touchNode, touchX, touchY, touchOf } = B, scale = B.scale;
			for (let e = 0; e < touches; e += 1) { const row = rowOf[touchOf[e]]; if (row < 0) continue; const a = at[touchNode[e]]; c[row] += scale * (touchX[e] * work[a] + touchY[e] * work[a + 1]); }
		}
		// (Record 86: and by the blocks' answers, `solids.got`.)
		if (hold.blocks > 0) {
			const { of } = hold, { block, jx, jy, jt } = touch, got = solids.got;
			for (let row = 0; row < hold.count; row += 1) { const i = of[row], q = block[i]; if (q >= 0) c[row] += PER_H * (jx[i] * got[3 * q] + jy[i] * got[3 * q + 1] + jt[i] * got[3 * q + 2]); }
		}
	}
	/** Each bag's `work2`: `W J^T y`, what its nodes answer the pushes `y` of the places that hold with (`hold.c`). Returns whether any bag has one. */
	function placesAnswer() {
		const { at: rowOf, c } = hold;
		for (let b = 0; b < bags.count; b += 1) {
			const B = bagOf(b), { n, at, work2, band, touches, touchNode, touchX, touchY, touchOf } = B, dof = 2 * n;
			let any = false;
			for (let e = 0; e < touches; e += 1) {
				const row = rowOf[touchOf[e]];
				if (row < 0) continue;
				if (!any) { work2.fill(0, 0, dof); any = true; }
				const a = at[touchNode[e]];
				work2[a] += touchX[e] * c[row]; work2[a + 1] += touchY[e] * c[row];
			}
			B.answers = any;
			if (any) { bandSolveOf(band, work2, dof); if (B.gas) gasAnswer(B, work2); }
		}
		// (Record 86: and the blocks', `give J^T y`, into `hold.g`.)
		if (hold.blocks > 0) {
			const { of, t, g } = hold, { block, jx, jy, jt } = touch, dof = 3 * solids.count, give = solids.give;
			t.fill(0, 0, dof);
			for (let row = 0; row < hold.count; row += 1) { const i = of[row], q = block[i]; if (q < 0) continue; const by = PER_H * c[row]; t[3 * q] += jx[i] * by; t[3 * q + 1] += jy[i] * by; t[3 * q + 2] += jt[i] * by; }
			for (let k = 0; k < dof; k += 1) { let sum = 0; for (let q = 0, row = k * dof; q < dof; q += 1) sum += give[row + q] * t[q]; g[k] = sum; }
		}
	}
	/** (Record 86.) The blocks' answer to the pressures `v`, `give S^T v`, into `solids.got`: nothing while no block is wet. */
	function blocksAnswer(v) {
		const s = solids, many = s.count, dof = 3 * many, { sweptFrom, sweptSlot, sweptX, sweptY, sweptT, dot, got, give } = s;
		if (!s.stiff) { got.fill(0, 0, dof); return; }
		for (let b = 0; b < many; b += 1) {
			let fx = 0, fy = 0, ft = 0;
			for (let e = sweptFrom[b], end = sweptFrom[b + 1]; e < end; e += 1) { const vm = v[sweptSlot[e]]; fx += sweptX[e] * vm; fy += sweptY[e] * vm; ft += sweptT[e] * vm; }
			dot[3 * b] = fx; dot[3 * b + 1] = fy; dot[3 * b + 2] = ft;
		}
		for (let k = 0; k < dof; k += 1) { let sum = 0; for (let q = 0, row = k * dof; q < dof; q += 1) sum += give[row + q] * dot[q]; got[k] = sum; }
	}
	/** (Record 86.) What the blocks sweep out of the cells by the speeds `by` (three a block): `sign` times it onto `out`, and `v` times it returned (without the sign). */
	function blocksSweep(by, v, out, sign) {
		const s = solids, many = s.count, count = hold.cells, { sweptFrom, sweptSlot, sweptX, sweptY, sweptT } = s;
		let product = 0;
		if (!s.stiff) return 0;
		for (let b = 0; b < many; b += 1) {
			const gx = by[3 * b], gy = by[3 * b + 1], gt = by[3 * b + 2];
			if (gx === 0 && gy === 0 && gt === 0) continue;
			for (let e = sweptFrom[b], end = sweptFrom[b + 1]; e < end; e += 1) {
				const m = sweptSlot[e];
				if (m >= count) continue;
				const more = sweptX[e] * gx + sweptY[e] * gy + sweptT[e] * gt;
				out[m] += sign * more; if (v) product += v[m] * more;
			}
		}
		return product;
	}
	/**
	 * `bagTimes` for several bags: adds `sign dt h^2 D (W - W J^T S^-1 J W) D^T v` to `out`, every bag's pieces between their cells of the
	 * bag and of the liquid around, and returns `v` times what was added, without the sign.
	 */
	function bagsTimes(v, out, sign) {
		const blocks = solids.on;
		bagsAnswer(v);
		if (blocks) blocksAnswer(v);
		if (hold.count > 0) {
			placesClose(); holdSolve(hold.c); placesAnswer();
			for (let b = 0; b < bags.count; b += 1) { const B = bagOf(b); if (!B.answers) continue; const { work, work2 } = B; for (let q = 0, dof = 2 * B.n; q < dof; q += 1) work[q] -= work2[q]; }
			if (hold.blocks > 0) { const got = solids.got, g = hold.g; for (let k = 0, dof = 3 * solids.count; k < dof; k += 1) got[k] -= g[k]; }
		}
		let dot = 0;
		for (let b = 0; b < bags.count; b += 1) {
			const B = bagOf(b), { n, at, work, pieces, pieceSlot, pieceOutSlot, pieceNode, pieceA, pieceB, dx, dy } = B, scale = B.scale;
			for (let s = 0; s < pieces; s += 1) {
				const k = pieceNode[s], a = at[k], c = at[k + 1 < n ? k + 1 : 0], nx = dy[k], ny = -dx[k], m = pieceSlot[s], o = pieceOutSlot[s];
				const more = scale * (pieceA[s] * (nx * work[a] + ny * work[a + 1]) + pieceB[s] * (nx * work[c] + ny * work[c + 1]));
				out[m] += sign * more; dot += v[m] * more;
				out[o] -= sign * more; dot -= v[o] * more;
			}
		}
		// (Record 86: the blocks beside the bags are part of this, with what the places on them take back of their answer.)
		if (blocks) dot += blocksSweep(solids.got, v, out, sign);
		return dot;
	}
	/** Before a solve: what the places that hold ask for by themselves (their rows' right-hand sides) is taken to the cells' right-hand sides, `b`. */
	function placesAsk(b) {
		const { of, c } = hold, rhs = touch.rhs;
		for (let k = 0; k < hold.count; k += 1) c[k] = rhs[of[k]];
		holdSolve(c); placesAnswer();
		for (let bagIndex = 0; bagIndex < bags.count; bagIndex += 1) {
			const B = bagOf(bagIndex);
			if (!B.answers) continue;
			const { n, at, work2, pieces, pieceSlot, pieceOutSlot, pieceNode, pieceA, pieceB, dx, dy } = B, scale = B.scale;
			for (let s = 0; s < pieces; s += 1) {
				const k = pieceNode[s], a = at[k], next = at[k + 1 < n ? k + 1 : 0], nx = dy[k], ny = -dx[k];
				const more = scale * (pieceA[s] * (nx * work2[a] + ny * work2[a + 1]) + pieceB[s] * (nx * work2[next] + ny * work2[next + 1]));
				b[pieceSlot[s]] -= more; b[pieceOutSlot[s]] += more;
			}
		}
		if (hold.blocks > 0) blocksSweep(hold.g, null, b, -1);
	}
	/** After a solve, with the pressures `x`: the pushes of the places that hold. */
	function placesPush(x) {
		const { of, c } = hold, { rhs, p } = touch;
		bagsAnswer(x);
		if (solids.on) blocksAnswer(x);
		placesClose();
		for (let k = 0; k < hold.count; k += 1) c[k] = rhs[of[k]] - c[k];
		holdSolve(c);
		for (let k = 0; k < hold.count; k += 1) p[of[k]] = c[k];
	}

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
		bag.down = Math.max(0, Math.min(1, (mean - BAG_SLACK) / BAG_SLACK, 1 - loose / (BAG_LOOSE * n), ((particles.n + swollen[0]) * AREA - least) / (BAG_THINS * least)));
		// (The liquid around the bag has to have somewhere to go: record 33.)
		bag.spare = bag.immersed ? Math.min(1, Math.max(0, (BOX_MOST - 0.5 * twice - (outer.particles.n + swollen[1]) * AREA) / (0.05 * BOX_MOST))) : 1;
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
		// (Record 88: a bag of gas has none. Its gas is one unknown of the pressure, not cells: see `gasAhead`.)
		if (bag.gas) { fluid.fill(0); return; }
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
	 * (Record 85.) `shapeAround` for several bags: every face of the liquid around keeps the share of it that lies outside every
	 * membrane and every cell the room outside them all; `around.seen` is how much of each cell's view lies within a membrane; and each
	 * piece of each membrane finds the cell of the liquid around that it pushes.
	 */
	const around = { seen: new Float64Array(N * N), used: new Float64Array(N * N), room: new Float64Array(N * N), i0: 0, i1: -1, j0: 0, j1: -1 };
	function shapeAroundAll() {
		const { uOpen, vOpen, uPerOpen, vPerOpen, inside, room } = outer, { seen, used } = around;
		uOpen.set(wall.uOwn); vOpen.set(wall.vOwn);
		let i0 = N, i1 = -1, j0 = N, j1 = -1;
		for (let b = 0; b < bags.count; b += 1) {
			const B = bagOf(b), { uCross, vCross, uCount, vCount } = B;
			if (B.i0 < i0) i0 = B.i0; if (B.i1 > i1) i1 = B.i1; if (B.j0 < j0) j0 = B.j0; if (B.j1 > j1) j1 = B.j1;
			for (let i = B.i0 + 1; i <= B.i1; i += 1) {
				for (let pair = 0; pair + 1 < uCount[i]; pair += 2) {
					const from = uCross[i * MOST_CROSSINGS + pair], to = uCross[i * MOST_CROSSINGS + pair + 1];
					for (let j = Math.max(B.j0, Math.floor(from * PER_H)), end = Math.min(B.j1, Math.floor(to * PER_H)); j <= end; j += 1) {
						const part = (to < (j + 1) * H ? to : (j + 1) * H) - (from > j * H ? from : j * H);
						if (part > 0) uOpen[j * (N + 1) + i] -= part * PER_H;
					}
				}
			}
			for (let j = B.j0 + 1; j <= B.j1; j += 1) {
				for (let pair = 0; pair + 1 < vCount[j]; pair += 2) {
					const from = vCross[j * MOST_CROSSINGS + pair], to = vCross[j * MOST_CROSSINGS + pair + 1];
					for (let i = Math.max(B.i0, Math.floor(from * PER_H)), end = Math.min(B.i1, Math.floor(to * PER_H)); i <= end; i += 1) {
						const part = (to < (i + 1) * H ? to : (i + 1) * H) - (from > i * H ? from : i * H);
						if (part > 0) vOpen[j * N + i] -= part * PER_H;
					}
				}
			}
		}
		around.i0 = i0; around.i1 = i1; around.j0 = j0; around.j1 = j1;
		for (let k = 0; k < uFaces; k += 1) { const open = uOpen[k]; if (open < BAG_SLIVER) { uOpen[k] = 0; uPerOpen[k] = 0; } else uPerOpen[k] = 1 / open; }
		for (let k = 0; k < vFaces; k += 1) { const open = vOpen[k]; if (open < BAG_SLIVER) { vOpen[k] = 0; vPerOpen[k] = 0; } else vPerOpen[k] = 1 / open; }
		inside.set(wall.insideOwn); room.set(wall.roomOwn); seen.fill(0); used.fill(0);
		for (let b = 0; b < bags.count; b += 1) {
			const B = bagOf(b), covered = B.covered;
			const a0 = B.i0 > 0 ? B.i0 - 1 : 0, a1 = B.i1 < N - 1 ? B.i1 + 1 : N - 1, b0 = B.j0 > 0 ? B.j0 - 1 : 0, b1 = B.j1 < N - 1 ? B.j1 + 1 : N - 1;
			for (let j = b0; j <= b1; j += 1) {
				for (let i = a0; i <= a1; i += 1) {
					const c = j * N + i;
					let within = 0;
					for (let q = 0; q < 8; q += 1) {
						let row = 4 * j - 2 + q;
						if (row < 0) row = -1 - row; else if (row >= FINER) row = 2 * FINER - 1 - row;
						let line = 0;
						for (let a = 0; a < 8; a += 1) {
							let column = 4 * i - 2 + a;
							if (column < 0) column = -1 - column; else if (column >= FINER) column = 2 * FINER - 1 - column;
							line += TENT[a] * covered[row * FINER + column];
						}
						within += TENT[q] * line;
					}
					seen[c] += within / 16;
					if (i < B.i0 || i > B.i1 || j < B.j0 || j > B.j1) continue;
					let area = 0;
					for (let q = 4 * j; q < 4 * j + 4; q += 1) for (let a = 4 * i; a < 4 * i + 4; a += 1) area += covered[q * FINER + a];
					used[c] += area / 16;
				}
			}
		}
		for (let j = j0; j <= j1; j += 1) {
			for (let i = i0; i <= i1; i += 1) {
				const c = j * N + i;
				if (seen[c] > 1) seen[c] = 1;
				inside[c] = (i > 0 ? uOpen[j * (N + 1) + i] : 0) + (i < N - 1 ? uOpen[j * (N + 1) + i + 1] : 0) + (j > 0 ? vOpen[j * N + i] : 0) + (j < N - 1 ? vOpen[(j + 1) * N + i] : 0) > 0 ? 1 : 0;
				const left = wall.roomOwn[c] - used[c];
				room[c] = left > 0 ? left : 0;
			}
		}
		// (Record 86: the room the bags leave, for the blocks to take theirs of: `laySolids`.)
		if (solids.on) around.room.set(room);
		for (let b = 0; b < bags.count; b += 1) {
			const B = bagOf(b), { pieces, pieceOwn, pieceNode, pieceOut, dx, dy } = B;
			for (let s = 0; s < pieces; s += 1) {
				let c = pieceOwn[s];
				if (!inside[c]) {
					const k = pieceNode[s], outX = dy[k], outY = -dx[k], i = c % N, j = (c - i) / N, si = outX > 0 ? 1 : -1, sj = outY > 0 ? 1 : -1, wide = (outX < 0 ? -outX : outX) >= (outY < 0 ? -outY : outY);
					const okI = i + si >= 0 && i + si < N, okJ = j + sj >= 0 && j + sj < N;
					const first = wide ? (okI ? c + si : -1) : (okJ ? c + sj * N : -1), second = wide ? (okJ ? c + sj * N : -1) : (okI ? c + si : -1), third = okI && okJ ? c + sj * N + si : -1;
					c = first >= 0 && inside[first] ? first : second >= 0 && inside[second] ? second : third >= 0 && inside[third] ? third : -1;
				}
				pieceOut[s] = c;
			}
		}
	}

	/**
	 * How full the cells of the liquid around the bag are, where they look across the membrane: the share of
	 * the part of their view that lies outside it (1 - `seen`), as `fillInBag` reckons the bag's own cells.
	 * A cell that sees little pools what it sees with the cells of that liquid next to it.
	 */
	function fillAround(seen = bag.seen, i0 = bag.i0, i1 = bag.i1, j0 = bag.j0, j1 = bag.j1) {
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
	function floodAround(i0 = bag.i0, i1 = bag.i1, j0 = bag.j0, j1 = bag.j1) {
		const { fluid, distance, density, fill, mass } = cells, { uOpen, vOpen, inside, room } = wall;
		const a0 = i0 > 0 ? i0 - 1 : 0, a1 = i1 < N - 1 ? i1 + 1 : N - 1, b0 = j0 > 0 ? j0 - 1 : 0, b1 = j1 < N - 1 ? j1 + 1 : N - 1;
		const wide = a1 - a0 + 1, count = wide * (b1 - b0 + 1);
		let flooded = 0;
		// (Record 88, with a bag of gas in the box: not from a cell at the liquid's surface, which is one that the cell over it, against
		// the pull, is open to and that holds air. A balloon lies on the water in a hollow a cell deep. Flooded from the cells at the
		// surface, the thin cells along its sides bore on it as liquid above the water does not, more on the side it came from than on
		// the side it went to: it ran along the water, faster and faster, to 120 mm/s, from wall to wall for good. A bag of liquid
		// lies deeper and is heavier: one of air particles drifted at 4.5 mm/s. The cells of a box without a bag of gas are flooded
		// as before.)
		let strict = false;
		for (let b = 0; b < bags.count; b += 1) if (bagOf(b).gas) strict = true;
		const gx = job[J_GX], gy = job[J_GY], upright = (gy < 0 ? -gy : gy) >= (gx < 0 ? -gx : gx);
		const atSurface = (c) => {
			const i = c % N, j = (c - i) / N;
			if (upright) return gy <= 0 ? j < N - 1 && vOpen[(j + 1) * N + i] > 0 && inside[c + N] !== 0 && !fluid[c + N] : j > 0 && vOpen[j * N + i] > 0 && inside[c - N] !== 0 && !fluid[c - N];
			return gx <= 0 ? i < N - 1 && uOpen[j * (N + 1) + i + 1] > 0 && inside[c + 1] !== 0 && !fluid[c + 1] : i > 0 && uOpen[j * (N + 1) + i] > 0 && inside[c - 1] !== 0 && !fluid[c - 1];
		};
		for (let pass = 0; pass < 4; pass += 1) {
			let changed = 0;
			for (let turn = 0; turn < count; turn += 1) {
				// (Forwards and backwards in turn: a gap is filled from either end in two passes.)
				const at = (pass & 1) === 0 ? turn : count - 1 - turn, i = a0 + (at % wide), j = b0 + (at - (at % wide)) / wide, c = j * N + i;
				if (!inside[c] || fluid[c] || !(room[c] < BAG_FILM)) continue;
				const from = i > 0 && uOpen[j * (N + 1) + i] > 0 && fluid[c - 1] ? c - 1 : i < N - 1 && uOpen[j * (N + 1) + i + 1] > 0 && fluid[c + 1] ? c + 1 : j > 0 && vOpen[j * N + i] > 0 && fluid[c - N] ? c - N : j < N - 1 && vOpen[(j + 1) * N + i] > 0 && fluid[c + N] ? c + N : -1;
				if (from < 0) continue;
				if (strict && atSurface(from)) continue;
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
	 * Record 63. What the ports of the liquid around do to a membrane that lies across their mouths, as part of the
	 * membrane's own step (within half a cell of the mouth). An inlet holds those nodes to its middle along the
	 * membrane's normal, as a spring with its damper, so that the membrane may still slide or roll along the mouth;
	 * an outlet pushes them towards the side the bag lies on. Both act only while the pipe's pump runs.
	 *   A mouth that lies wholly within the membrane has no node near it: then the same force, as on a length of
	 * membrane as long as the mouth is wide, acts on the bag as a whole, shared among its nodes.
	 */
	function gripMouths(dt) {
		const { n, at, band, ahead, x, y, fromX, fromY, rest } = bag, mass = bag.mass;
		for (let m = 0; m < ports.count; m += 1) {
			ports.gripped[m] = 0;
			if (!options.mouths || ports.bag[m] || !(pipes.flow[ports.pipe[m]] > 0)) continue;
			const cx = ports.x[m], cy = ports.y[m], reach = ports.radius[m] + 0.5 * H, inlet = ports.inlet[m] === 1;
			// (Towards the side the bag's middle lies on; a bag right over the mouth is pushed straight out from it.)
			let ux = bag.middleX - cx, uy = bag.middleY - cy;
			const away = Math.hypot(ux, uy), outward = !(away > 0.5 * reach);
			if (!outward) { ux /= away; uy /= away; }
			let touching = 0;
			for (let k = 0; k < n; k += 1) {
				const dx = x[k] - cx, dy = y[k] - cy, far = Math.hypot(dx, dy);
				if (far > reach) continue;
				const q = at[k];
				ports.gripped[m] = inlet ? 1 : 2;
				touching += 1;
				if (inlet) {
					const next = k + 1 < n ? k + 1 : 0, last = k > 0 ? k - 1 : n - 1;
					let nx = y[next] - y[last], ny = x[last] - x[next];
					const long = Math.hypot(nx, ny) || 1;
					nx /= long; ny /= long;
					const most = BAG_SUCK * rest, spring = most / reach, off = dx * nx + dy * ny;
					const speed = Math.abs(fromX[k] * nx + fromY[k] * ny), drag = most / Math.max(BAG_GRIP, speed);
					const hold = dt * drag + dt * dt * spring;
					band[q * BAND] += hold * nx * nx; band[(q + 1) * BAND + 1] += hold * nx * ny; band[(q + 1) * BAND] += hold * ny * ny;
					ahead[q] -= dt * spring * off * nx; ahead[q + 1] -= dt * spring * off * ny;
				} else {
					const px = outward ? dx / (far || 1) : ux, py = outward ? dy / (far || 1) : uy;
					if (!(fromX[k] * px + fromY[k] * py < BAG_PUSHED)) continue;
					const most = BAG_BLOW * rest, drag = (dt * most) / BAG_PUSHED;
					band[q * BAND] += drag * px * px; band[(q + 1) * BAND + 1] += drag * px * py; band[(q + 1) * BAND] += drag * py * py;
					ahead[q] += dt * most * px; ahead[q + 1] += dt * most * py;
				}
			}
			if (touching > 0 || !within(cx, cy)) continue;
			ports.gripped[m] = inlet ? 1 : 2;
			const most = ((inlet ? BAG_SUCK : BAG_BLOW) * 2 * ports.radius[m]) / n;
			if (inlet) {
				// The bag's middle is held to the mouth's by a spring that pulls no harder than `most`.
				const offX = cx - bag.middleX, offY = cy - bag.middleY, far = Math.hypot(offX, offY), pull = most / Math.max(reach, far), fx = pull * offX, fy = pull * offY;
				for (let k = 0; k < n; k += 1) {
					const q = at[k], drag = (dt * most) / Math.max(BAG_GRIP, Math.hypot(fromX[k], fromY[k]));
					band[q * BAND] += drag; band[(q + 1) * BAND] += drag;
					ahead[q] += dt * fx; ahead[q + 1] += dt * fy;
				}
			} else {
				// Out of the mouth's way: towards the side its middle lies on, or up if it lies right over the mouth.
				let px = ux, py = uy;
				if (outward) { const down = Math.hypot(job[J_GX], job[J_GY]) || 1; px = -job[J_GX] / down; py = -job[J_GY] / down; }
				for (let k = 0; k < n; k += 1) {
					if (!(fromX[k] * px + fromY[k] * py < BAG_PUSHED)) continue;
					const q = at[k], drag = (dt * most) / BAG_PUSHED;
					band[q * BAND] += drag * px * px; band[(q + 1) * BAND + 1] += drag * px * py; band[(q + 1) * BAND] += drag * py * py;
					ahead[q] += dt * most * px; ahead[q + 1] += dt * most * py;
				}
			}
		}
	}

	/** Whether a place lies within the membrane (even-odd rule). */
	function within(px, py) {
		const { n, x, y } = bag;
		let inside = false;
		for (let k = 0; k < n; k += 1) { const next = k + 1 < n ? k + 1 : 0; if ((y[k] > py) !== (y[next] > py) && px < x[k] + ((py - y[k]) / (y[next] - y[k])) * (x[next] - x[k])) inside = !inside; }
		return inside;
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
			const each = count > 0 ? ((((particles.n + swollen[0]) * AREA - 0.5 * twice) / MACRO - 0.5 * dt * spanned) / (H * H) - asked) / count : 0;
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
		if (around && ports.count > 0) gripMouths(dt);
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
		// (Record 88: the gas of a balloon pushes every node, and is pressed by what the nodes do. From here on `ahead` and the membrane's
		// answers have it in them.)
		if (bag.gas) gasAhead(dt, again);
		for (let s = 0; s < pieces; s += 1) {
			const k = pieceNode[s], a = at[k], b = at[k + 1 < n ? k + 1 : 0], nx = dy[k], ny = -dx[k];
			rhs[pieceCell[s]] -= pieceA[s] * (nx * ahead[a] + ny * ahead[a + 1]) + pieceB[s] * (nx * ahead[b] + ny * ahead[b + 1]);
			if (around && pieceOut[s] >= 0) rhsOut[pieceOut[s]] += pieceA[s] * (nx * ahead[a] + ny * ahead[a + 1]) + pieceB[s] * (nx * ahead[b] + ny * ahead[b + 1]);
		}
	}

	/**
	 * (Record 88.) The gas of a balloon in the step in hand. The gas has one pressure `p` (over `gasBase`), which pushes every segment of
	 * the membrane outward: on the nodes that is `g p`, with `g` the segments' lengths over h^2, half to either end, along the outward
	 * normals. And the same `g` says how fast the nodes' velocities `w` make the bag larger, so the gas has a row as a body of gas
	 * in the box has one (`askBodies`), with the membrane in the place of the liquid's faces:
	 *   `soft (p - p before) + g . w = (the area the gas takes - the area the bag has) / (an update's time h^2)`, less what the velocities at
	 * hand add to the area at second order within the step (as for a bag of liquid: see `bagAhead`).
	 * The membrane answers pushes `f` with `w = ahead + scale B^-1 f` (`B` is `M + dt^2 K`, factorised). With the gas's push among them
	 * and `p` taken out by its row, `z = B^-1 g` and `t = soft + scale g . z`:
	 *   `ahead' = ahead + (scale / t) (row - g . ahead) z`, and `B'^-1 f = B^-1 f - (scale / t) (z . f) z` (`gasAnswer`),
	 * which is what `bagTimes`, `bagAfter` and the places where bags and blocks touch use from here on. `again`: the step is solved over
	 * (nodes that arrive on a wall); the row stays, `z` and `t` are made anew with the membrane's new band.
	 */
	function gasAhead(dt, again) {
		const { n, at, ahead, dx, dy, length, wx, wy, x, y, gasG: g, gasZ: z } = bag, dof = 2 * n, scale = bag.scale, cellArea = H * H;
		g.fill(0, 0, dof);
		for (let k = 0; k < n; k += 1) {
			const a = at[k], b = at[k + 1 < n ? k + 1 : 0], half = (0.5 * length[k]) / cellArea, nx = dy[k] * half, ny = -dx[k] * half;
			g[a] += nx; g[a + 1] += ny; g[b] += nx; g[b + 1] += ny;
		}
		if (!again) {
			let twice = 0, spanned = 0;
			for (let k = 0; k < n; k += 1) { const next = k + 1 < n ? k + 1 : 0; twice += x[k] * y[next] - x[next] * y[k]; spanned += wx[k] * wy[next] - wx[next] * wy[k]; }
			// (As `askBodies` has it for a body of gas: the pressure counted in full, never for less than a twentieth of the base.)
			const base = bag.gasBase, full = Math.max(0.05 * base, base + bag.gasPush), takes = bag.gasAmount / full, gives = takes / full, area = 0.5 * twice;
			const most = 0.5 * Math.max(takes, area, cellArea);
			let off = takes - area;
			if (off > most) off = most; else if (off < -most) off = -most;
			bag.gasSoft = gives / (dt * cellArea);
			// (What the area is off by is made up within an update, as a bag of liquid's is (`bagAhead`), not within `gasSeconds`: where a block
			// lies on the bag, a part of what the nodes are asked to do is taken back after the solve (`nodesGiveWay`), and the area stays off
			// by what that part comes to in the time the row allows: 0.5% of it with `gasSeconds`, which is 500 Pa at the real atmosphere.)
			bag.gasRow = off / (MACRO * cellArea) - (0.5 * dt * spanned) / cellArea + bag.gasSoft * bag.gasPush;
		}
		for (let q = 0; q < dof; q += 1) z[q] = g[q];
		bandSolve(z, dof);
		let gz = 0, before = 0;
		for (let q = 0; q < dof; q += 1) { gz += g[q] * z[q]; before += g[q] * ahead[q]; }
		bag.gasT = bag.gasSoft + scale * gz;
		const lead = (scale * (bag.gasRow - before)) / bag.gasT;
		for (let q = 0; q < dof; q += 1) ahead[q] += lead * z[q];
	}
	/** (Record 88.) After `bandSolve` on `v`, for the bag `of`: the gas's part of the membrane's answer (see `gasAhead`). */
	function gasAnswer(of, v) {
		const { gasG: g, gasZ: z } = of, dof = 2 * of.n;
		let gv = 0;
		for (let q = 0; q < dof; q += 1) gv += g[q] * v[q];
		const less = (of.scale * gv) / of.gasT;
		if (less === 0) return;
		for (let q = 0; q < dof; q += 1) v[q] -= less * z[q];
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
		if (bag.gas) gasAnswer(bag, work);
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
		// (Record 85: and the push of the places where other bags touch this one.)
		if (touch.count > 0) {
			const { touches, touchNode, touchX, touchY, touchOf } = bag, { on, p: push } = touch;
			for (let e = 0; e < touches; e += 1) { const i = touchOf[e]; if (!on[i] || push[i] === 0) continue; const a = at[touchNode[e]]; work[a] += touchX[e] * push[i]; work[a + 1] += touchY[e] * push[i]; }
		}
		bandSolve(work, dof);
		if (bag.gas) gasAnswer(bag, work);
		for (let k = 0; k < n; k += 1) { const q = at[k]; wx[k] = ahead[q] + scale * work[q]; wy[k] = ahead[q + 1] + scale * work[q + 1]; }
		// (Record 88: the gas's pressure with these velocities, by its row.)
		if (bag.gas && bag.gasSoft > 0) { const g = bag.gasG; let grows = 0; for (let k = 0; k < n; k += 1) { const q = at[k]; grows += g[q] * wx[k] + g[q + 1] * wy[k]; } bag.gasPush = (bag.gasRow - grows) / bag.gasSoft; }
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
		bag.gas = false; bag.gasBase = 0; bag.gasAmount = 0; bag.gasFull = 0; bag.gasLeast = 0; bag.gasPush = 0; bag.gasRow = 0; bag.gasSoft = 0; bag.gasT = 0;
	}

	/**
	 * Takes the bag from what `bag.set` was given (see the handle): every particle in the box goes, and a
	 * round bag full of liquid is put in. With `immersed` (record 32) the liquid of the box stays, but for what
	 * lies where the bag is put: it is the liquid around the bag from then on, on its own arrays (`outer`).
	 */
	function setBag(spec, further = false) {
		// (Pipes are set after the bag and taken out before it: the ports of a bag's pipes lie in the bag.)
		if (ports.count > 0) throw new Error('take the pipes out before a bag is put in or taken out (pipes.set([]))');
		if (grains.on && spec) throw new Error('sand does not go with the round wall, a bag or an atmosphere');
		if (ring.on && spec) throw new Error('a bag and the seam (`ring`) do not go together yet');
		clearCalm();
		if (spec === null || spec === undefined || spec === false) { liftBag(); joinAround(); bag.on = false; bag.n = 0; bag.immersed = false; return; }
		// (Until record 88 several bags were refused in a box with an atmosphere. The gas of such a box rests while a bag is in it, with one
		// bag or several; and a bag of gas counts its gas from the atmosphere's pressure.)
		if (wall.round) throw new Error('a bag stands in the box, not in the round wall (stage 1)');
		if (wheel.on) throw new Error('a bag and a wheel do not go together yet');
		if (solids.on && bound.n > 0) throw new Error('a bag and lumps do not go together yet');
		const number = (value, otherwise) => (value === undefined || value === null ? otherwise : Number(value));
		const radius = Math.min(0.45 * SIZE, Math.max(3 * H, number(spec.radius, 0.03)));
		const clear = radius + BAG_SKIN + 1e-4;
		const cx = Math.min(SIZE - clear, Math.max(clear, number(spec.x, CENTRE))), cy = Math.min(SIZE - clear, Math.max(clear, number(spec.y, clear)));
		// (Record 86: not on a block.)
		if (solids.on) for (let q = 0; q < solids.count; q += 1) { placeSolid(q); if (blockFar(q, cx, cy) < radius + 2 * BAG_TOUCH) throw new Error('a bag is not put on a block: put it further off'); }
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
		// (Record 88: a bag of gas, `gas: true`. It is stepped as a bag with liquid around it, which in the air is a liquid of no particles.)
		const gassy = Boolean(spec.gas);
		if (gassy && content !== null) throw new Error('a bag holds a liquid or gas, not both');
		const immersed = Boolean(spec.immersed) || further || solids.on || gassy;
		if (!further) { liftBag(); joinAround(); }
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
		// (A bag of gas holds no particles.)
		if (gassy) { px.length = 0; py.length = 0; }
		const count = px.length;
		if (count > CAPACITY) throw new Error(`${count} particles do not fit the box (${CAPACITY} at most)`);
		// With `immersed` the box's own liquid stays around the bag: its particles go to their own arrays, but for those where the bag is put.
		if (immersed) {
			const ring = gassy ? radius : Math.sqrt((2 * count * AREA) / (n * Math.sin((2 * Math.PI) / n))), keep2 = (ring + 0.5 * SPACING) ** 2, o = outer.particles;
			// (Record 85: beside other bags the liquid around lies in its own arrays already.)
			const from = further ? o : particles, had = from.n;
			let kept = 0;
			for (let p = 0; p < had; p += 1) {
				const ox = from.x[p] - cx, oy = from.y[p] - cy;
				if (ox * ox + oy * oy < keep2) continue;
				if (from !== o || kept !== p) for (const name of particleArrays) o[name][kept] = from[name][p];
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
			bare(s, p);
		}
		s.n = count; exchanges += 1;
		// The membrane: a ring of nodes that encloses as much area as the particles stand for.
		// (A bag of gas: as wide as was asked for.)
		const around = gassy ? radius : Math.sqrt((2 * count * AREA) / (n * Math.sin((2 * Math.PI) / n)));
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
		// (Record 88: the gas. It is put in at the pressure the membrane's pull holds it at, as a round bag of this size: the bag is at rest as it is laid.)
		bag.gas = gassy; bag.gasBase = 0; bag.gasAmount = 0; bag.gasFull = 0; bag.gasLeast = 0; bag.gasPush = 0; bag.gasRow = 0; bag.gasSoft = 0; bag.gasT = 0;
		if (gassy) {
			const base = options.atmosphere > 0 ? options.atmosphere : GAS_BASE, area = 0.5 * n * around * around * Math.sin((2 * Math.PI) / n);
			// (How little it may hold: a tenth more than leaves the membrane without pull when the bag is round. See BAG_GAS_TAUT.)
			const push = number(spec.push, tension / around), least = Math.min(1, BAG_GAS_TAUT / (1 + tension / stiffness) ** 2), amount = Math.min(BAG_GAS_MOST, Math.max(least, number(spec.amount, 1)));
			if (!Number.isFinite(push + amount)) throw new Error('a bag of gas takes `push` in Pa and `amount` as a share of what fills it');
			bag.gasBase = base; bag.gasPush = push; bag.gasFull = (base + push) * area; bag.gasLeast = least * bag.gasFull; bag.gasAmount = amount * bag.gasFull;
		}
		stretchBag();
	}

	/**
	 * (Record 85.) The bags of the box: `list` holds what `bag.set` takes for one, a bag each (at most MOST_BAGS). One entry, or none, is
	 * `bag.set` itself. Several are laid with the liquid of the box around them, as `immersed` lays one (in a box without liquid they
	 * stand in the air), and where they do not lie over one another. Pipes do not go with several bags yet.
	 */
	/**
	 * (Record 86.) Takes the blocks off the grids they are laid over: those of the liquid around the bags, or the box's own while there
	 * is no bag. `laySolids` lays them anew in the next step, over whichever liquid is theirs by then.
	 */
	function raiseBlocks() {
		if (!solids.on) return;
		useBag(0);
		if (bag.on) { use(1); raiseSolids(); use(0); } else { use(0); raiseSolids(); }
	}
	/** (Record 86.) Does what is asked of the blocks with their own liquid in hand: beside a bag, the liquid around it. */
	function beside(work) {
		if (!bag.on) return work();
		use(1);
		try { return work(); } finally { use(0); }
	}
	/** (Record 86.) The list of blocks changed: what the bags remember of their places on blocks, block by block, no longer fits. */
	function forgetBlockPlaces() {
		for (let b = 0; b < bags.count; b += 1) { const B = bagOf(b); B.blockHeld.fill(0); B.blockP.fill(0); B.cornerHeld.fill(0); B.cornerP.fill(0); }
	}
	function setBags(list) {
		if (list === null || list === undefined || list === false) list = [];
		if (!Array.isArray(list)) list = [list];
		if (list.length > MOST_BAGS) throw new Error(`at most ${MOST_BAGS} bags in one box`);
		if (ports.count > 0) throw new Error('take the pipes out before a bag is put in or taken out (pipes.set([]))');
		if (list.some((spec) => spec === null || typeof spec !== 'object')) throw new Error('bags.set takes a list of bags, each as bag.set takes one');
		const wide = (spec) => Math.min(0.45 * SIZE, Math.max(3 * H, Number(spec.radius ?? 0.03)));
		const placed = list.map((spec) => { const clear = wide(spec) + BAG_SKIN + 1e-4; return [Math.min(SIZE - clear, Math.max(clear, Number(spec.x ?? CENTRE))), Math.min(SIZE - clear, Math.max(clear, Number(spec.y ?? clear)))]; });
		for (let a = 0; a < list.length; a += 1) for (let b = a + 1; b < list.length; b += 1) {
			if (Math.hypot(placed[a][0] - placed[b][0], placed[a][1] - placed[b][1]) < wide(list[a]) + wide(list[b]) + 2 * BAG_TOUCH) throw new Error('two bags are laid over one another: put them further apart');
		}
		raiseBlocks();
		takeOutBags();
		touch.count = 0; touch.held = 0; bags.rounds = 0; bags.nearest = Infinity; bags.lost = 0; bags.closing = 0; bags.relaid = 0; bags.gaveWay = 0;
		if (list.length === 0) { setBag(null); bags.count = 0; return; }
		setBag(list.length > 1 ? { ...list[0], immersed: true } : list[0]);
		bags.count = 1;
		bag.touches = 0; bag.touchHeld.fill(0); bag.touchP.fill(0); bag.blockHeld.fill(0); bag.blockP.fill(0); bag.cornerHeld.fill(0); bag.cornerP.fill(0);
		for (let b = 1; b < list.length; b += 1) {
			setOfBag(b);
			useBag(b);
			clearBag(); clearCalm0(); swollen[0] = 0; solutes.held[0].fill(0);
			bag.touches = 0; bag.touchHeld.fill(0); bag.touchP.fill(0); bag.blockHeld.fill(0); bag.blockP.fill(0); bag.cornerHeld.fill(0); bag.cornerP.fill(0);
			particles.n = 0;
			try { setBag(list[b], true); } catch (error) { bags.count = b; useBag(0); takeOutBags(); setBag(null); bags.count = 0; throw error; }
			bags.count = b + 1;
		}
		useBag(0);
		moves += 1;
	}
	/** The further bags go: their liquids join the first bag's (which `setBag` then joins with the liquid around, as it does for one bag). */
	function takeOutBags() {
		use(0);
		for (let b = bags.count - 1; b >= 1; b -= 1) { useBag(b); liftBag(); bag.on = false; bag.n = 0; bag.immersed = false; }
		useBag(0);
		for (let b = 1; b < bags.count; b += 1) {
			const of = sets[b + 1].particles, more = of.n, mine = particles.n;
			if (mine + more > CAPACITY) throw new Error(`${mine + more} particles do not fit the box (${CAPACITY} at most)`);
			for (const name of particleArrays) particles[name].set(of[name].subarray(0, more), mine);
			particles.n = mine + more; of.n = 0;
		}
		if (bags.count > 1) { exchanges += 1; moves += 1; }
		bags.count = bag.on ? 1 : 0; touch.count = 0; touch.held = 0;
	}
	/**
	 * (Record 88.) Lets so much gas into bag `b` (out of it, when negative): `amount` is the area it takes at the pressure the gas is
	 * counted from, m^2. The bag keeps what holds its membrane taut (BAG_GAS_TAUT), and holds BAG_GAS_MOST times what filled it as it
	 * was laid at the most, and no more than fills four tenths of the box. Returns what it holds then, as `read().gas.amount` gives it.
	 */
	function blowBag(amount, b = 0) {
		const of = b < bags.count ? bagOf(b) : null;
		if (!of || !of.on || !of.gas) throw new Error('gas is let into a bag of gas (bag.set({ gas: true }))');
		const more = Number(amount);
		if (!Number.isFinite(more)) throw new Error('bag.blow takes an area in m^2 (negative lets gas out)');
		const least = of.gasLeast, most = Math.max(least, Math.min(BAG_GAS_MOST * of.gasFull, 0.4 * SIZE * SIZE * of.gasBase));
		of.gasAmount = Math.min(most, Math.max(least, of.gasAmount + more * of.gasBase));
		return of.gasAmount / of.gasBase;
	}
	function readBags() {
		const read = [];
		use(0);
		for (let b = 0; b < bags.count; b += 1) { useBag(b); read.push(readBag()); }
		useBag(0);
		return read;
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
			for (let s = 0; s < pieces; s += 1) { const c = pieceCell[s], o = pieceOut[s], share = pieceA[s] + pieceB[s]; total += share * ((bag.gas ? bag.gasPush : heldIn[c] ? cells.p[c] : 0) - (o >= 0 && heldOut[o] ? pOut[o] : 0)); along += share; }
			jump = along > 0 ? total / along : null;
		}
		return {
			nodes: n, x: Array.from(x.subarray(0, n)), y: Array.from(y.subarray(0, n)), wx: Array.from(wx.subarray(0, n)), wy: Array.from(wy.subarray(0, n)),
			area: 0.5 * area, liquid: (particles.n + swollen[0]) * AREA, around, rest: n * bag.rest, stiffness: bag.stiffness, mass: bag.sigma,
			// (Record 88.) A bag of gas: the pressure its gas is counted from, its pressure over that, and what it holds as the area it takes at the base pressure (`full`: as it was laid; `least`, `most`: what `blow` leaves it and gives it). null for a bag of liquid.
			gas: bag.gas ? { base: bag.gasBase, push: bag.gasPush, amount: bag.gasAmount / bag.gasBase, full: bag.gasFull / bag.gasBase, least: bag.gasLeast / bag.gasBase, most: Math.max(bag.gasLeast, Math.min(BAG_GAS_MOST * bag.gasFull, 0.4 * SIZE * SIZE * bag.gasBase)) / bag.gasBase } : null,
			// The friction's coefficient, and how hard the floor and the ceiling (`borne`) and the walls to the sides (`leant`) pushed the nodes they held in the last step, N per metre of depth.
			friction: bag.friction, borne, leant,
			// Whether liquid lies around the bag, how many particles that liquid has, the pressure within less the pressure without along the membrane, and counters for checks (see `bag`).
			immersed: bag.immersed, outside: outer.particles.n, jump, entered: bag.entered, pushed: bag.pushed, swept: bag.swept, flooded: bag.flooded,
			tension: { mean: pull / n, least, most }, speed: Math.sqrt(fastest), held,
			// (A bag of gas has one pressure.)
			cells: count, pressure: bag.gas ? { mean: bag.gasPush, least: bag.gasPush, most: bag.gasPush } : count > 0 ? { mean: sum / count, least: low, most: high } : null,
			pieces: bag.pieces, lost: bag.lost, put: bag.put, escaped: bag.escaped, deepest: bag.deepest,
			// For the pipes that end in the bag: the middle of the membrane (as of the last step with such a pipe), the area per
			// second they asked for in the last step (into the bag positive), and how freely liquid may be let in and drawn out.
			middle: { x: bag.middleX, y: bag.middleY }, flow: bag.flow, up: bag.up, down: bag.down, laplace: bag.laplace,
			// With liquid around the bag: how much room the box still has for more liquid in the bag (1 plenty, 0 none; `up` is no more than this).
			spare: bag.spare,
			// How freely the membrane itself lets liquid in (what a pump that takes its liquid from around the bag goes by: it adds none to the box).
			full: bag.full,
			// (Record 85, with other bags in the box: how many particles its liquid has, and at how many places it is held off another bag.)
			particles: particles.n, touching: bag.touchCount, pushed: [bag.pushX, bag.pushY]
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
		/** The air an inlet has drawn in open space and not yet put into its pipe, as an area. */
		air: new Float64Array(MOST_PORTS),
		/** How an outlet scatters what it lets out (see above), and which of its nozzles is next. */
		spread: new Float64Array(MOST_PORTS), open: new Float64Array(MOST_PORTS), turn: new Int32Array(MOST_PORTS),
		/** Whether the port lies in the bag, at the middle of the membrane (see above). */
		bag: new Uint8Array(MOST_PORTS),
		/** Record 63: whether the port, one of the liquid around a bag, acted on the membrane in the last step: 1 an inlet holding it, 2 an outlet pushing it off. */
		gripped: new Uint8Array(MOST_PORTS),
		/** Whether an outlet lets the liquid out against gravity (record 62). */
		up: new Uint8Array(MOST_PORTS),
		/** With an atmosphere (record 49): the air an outlet has let out of its pipe and not yet given to a body of gas (Pa m^2), and that air's warmth (Pa m^2 K). See `giveAir`. */
		gathers: new Float64Array(MOST_PORTS), gatherWarm: new Float64Array(MOST_PORTS),
		/** For how long an outlet that has gathered air has been let no more of it (s). */
		gatherIdle: new Float64Array(MOST_PORTS)
	};
	/** A shower lets the liquid out no faster than this (m/s), however small the share of its mouth that is open: faster drops cost steps. */
	const SHOWER_FASTEST = 1.5;
	/** The share of the box that its particles and a faucet's pipe may cover before the faucet stops (record 62). */
	const FULL_SHARE = 0.9;
	/** The share of a cell that has to lie outside a bag's membrane for a port of the liquid around to take it (record 34). */
	const PORT_ROOM = 0.5;
	const coprime = (a, b) => { while (b > 0) { const rest = a % b; a = b; b = rest; } return a === 1; };
	const pipes = {
		count: 0,
		flow: new Float64Array(MOST_PIPES), capacity: new Float64Array(MOST_PIPES), inlets: new Uint8Array(MOST_PIPES), outlets: new Uint8Array(MOST_PIPES),
		/** The pressure up to which the pump fills a bag (Pa); 0 for any. */
		push: new Float64Array(MOST_PIPES),
		/** What each pipe holds: the liquids of its particles in the order they came, as a ring. */
		queue: new Uint8Array(MOST_PIPES * CAPACITY), warmth: new Float32Array(MOST_PIPES * CAPACITY), solutes: new Float64Array(MOST_PIPES * CAPACITY * MOST_SOLUTES), head: new Int32Array(MOST_PIPES), length: new Int32Array(MOST_PIPES),
		/** Particles that were in a pipe when it was taken away. */
		lost: 0,
		/** Record 62. By pipe: the liquid a faucet's pipe makes (its index plus one; 0 for none) and what is dissolved in it; whether the pipe throws away what it takes. */
		source: new Uint8Array(MOST_PIPES), paint: new Float64Array(MOST_PIPES * MOST_SOLUTES), sink: new Uint8Array(MOST_PIPES),
		/** How many pipes are faucets; the particles they have made so far, and those the drains have thrown away. */
		sources: 0, made: 0, drained: 0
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
	/** With an atmosphere (record 49): how many bubbles' worth of air an outlet holds at the most while no body of gas takes it. */
	const AIR_HELD = 4;
	/** And for how long an outlet waits for more air before it lets what it has gathered go as a smaller bubble (s). */
	const AIR_PATIENCE = 0.25;
	const pick = { index: new Int32Array(PICK), distance: new Float64Array(PICK), x: new Float64Array(PICK), y: new Float64Array(PICK), starts: new Int32Array(32 * 32 + 1), cursor: new Int32Array(32 * 32), items: new Int32Array(PICK), home: new Int32Array(PICK), used: new Uint8Array(spots.length), newX: new Float64Array(LET_OUT), newY: new Float64Array(LET_OUT) };
	let jitter = 0x13579bdf;
	/** Counts the times a pipe has changed which particles are in the box. */
	let exchanges = 0;

	/** Takes the pipes from a list (see `pipes.set`). A pipe that stays in the list keeps what it holds. */
	function setPipes(list) {
		if (!Array.isArray(list)) throw new Error('pipes.set takes a list of pipes');
		if (ring.on && ring.shift !== 0 && list.length > 0) throw new Error('pipes and a seam that lifts (`ringShift`) do not go together yet');
		if (list.length > MOST_PIPES) throw new Error(`at most ${MOST_PIPES} pipes`);
		if (list.length > 0 && bags.count > 1) throw new Error('pipes and several bags do not go together yet');
		// Before anything is changed: where the ports may lie, and what the pipes are to hold.
		const loads = list.map((entry) => {
			for (const port of [...(entry.inlets ?? []), ...(entry.outlets ?? [])]) {
				if (port.bag && !bag.on) throw new Error('a port in the bag needs a bag in the box');
				if (port.bag && bag.gas) throw new Error('a pipe does not end in a bag of gas yet');
				if (!port.bag && bag.on && !bag.immersed) throw new Error('with a bag in the air, a pipe ends in the bag ({ bag: true }): there is no liquid outside it');
			}
			const source = entry.source ?? null;
			if (source !== null && !(LIQUIDS[source] && !LIQUIDS[source].gas)) throw new Error("a pipe's source is one of the simulation's liquids");
			if (source !== null && (entry.inlets ?? []).length > 0) throw new Error('a pipe with a source has outlets only');
			if (entry.sink && (entry.outlets ?? []).length > 0) throw new Error('a pipe that throws away what it takes has inlets only');
			if (entry.content === undefined || entry.content === null) return null;
			const load = Array.from(entry.content, (liquid) => (typeof liquid === 'number' ? liquid : LIQUIDS[liquid] ? kindOf(liquid) : -1));
			if (load.length > CAPACITY || load.some((kind) => !(Number.isInteger(kind) && kind >= 0 && kind < kinds.length))) throw new Error(`a pipe's content is a list of at most ${CAPACITY} of the simulation's liquids`);
			return load;
		});
		for (let pipe = list.length; pipe < pipes.count; pipe += 1) { pipes.lost += pipes.length[pipe]; pipes.length[pipe] = 0; pipes.head[pipe] = 0; pipes.source[pipe] = 0; pipes.sink[pipe] = 0; }
		// (Record 49: the air the outlets had gathered for a bubble goes on with the bodies' crumbs: into the next air a body sheds, or the largest body.)
		for (let m = 0; m < MOST_PORTS; m += 1) if (ports.gathers[m] > 0) { bodies.crumbs += ports.gathers[m]; ports.gathers[m] = 0; ports.gatherWarm[m] = 0; ports.gatherIdle[m] = 0; }
		const before = { owed: Array.from(ports.owed), inlet: Array.from(ports.inlet), pipe: Array.from(ports.pipe), count: ports.count };
		let count = 0;
		list.forEach((entry, pipe) => {
			const inlets = entry.inlets ?? [], outlets = entry.outlets ?? [];
			pipes.flow[pipe] = Math.max(0, Number(entry.flow) || 0);
			pipes.capacity[pipe] = Math.max(0, Number(entry.capacity) || 0);
			pipes.push[pipe] = Math.max(0, Number(entry.push) || 0);
			pipes.inlets[pipe] = inlets.length; pipes.outlets[pipe] = outlets.length;
			const source = entry.source ?? null;
			pipes.source[pipe] = source === null ? 0 : kindOf(source) + 1;
			pipes.sink[pipe] = entry.sink ? 1 : 0;
			pipes.paint.fill(0, pipe * MOST_SOLUTES, (pipe + 1) * MOST_SOLUTES);
			if (source !== null) {
				for (const [name, value] of Object.entries(entry.paint ?? {})) {
					const q = bringIn(name, value);
					if (LIQUIDS[source].dissolves) pipes.paint[pipe * MOST_SOLUTES + q] = Number(value);
				}
			}
			// What the pipe is said to hold replaces what it held; a pipe that is not told keeps it.
			if (loads[pipe]) {
				pipes.lost += pipe < pipes.count ? pipes.length[pipe] : 0;
				pipes.head[pipe] = 0; pipes.length[pipe] = loads[pipe].length;
				pipes.queue.set(loads[pipe], pipe * CAPACITY); pipes.warmth.fill(0, pipe * CAPACITY, pipe * CAPACITY + loads[pipe].length);
				pipes.solutes.fill(0, pipe * CAPACITY * MOST_SOLUTES, (pipe * CAPACITY + loads[pipe].length) * MOST_SOLUTES);
				// (`paint`: what is dissolved in all of it, as `{ magenta: 1, sugar: 0.5 }`.)
				for (const [name, value] of Object.entries(entry.paint ?? {})) {
					const q = bringIn(name, value);
					for (let e = 0; e < loads[pipe].length; e += 1) if (LIQUIDS[kinds[loads[pipe][e]].name].dissolves) pipes.solutes[(pipe * CAPACITY + e) * MOST_SOLUTES + q] = Number(value);
				}
			}
			for (const [inlet, group] of [[1, inlets], [0, outlets]]) {
				for (const port of group) {
					if (count >= MOST_PORTS) throw new Error(`at most ${MOST_PORTS} ports`);
					ports.bag[count] = port.bag ? 1 : 0;
					// (Record 91: along a box with a seam, any place: it is brought within the box's width.)
					ports.x[count] = port.bag ? bag.middleX : ring.on ? Number(port.x) - SIZE * Math.floor(Number(port.x) / SIZE) : Math.min(SIZE, Math.max(0, Number(port.x)));
					ports.y[count] = port.bag ? bag.middleY : Math.min(SIZE, Math.max(0, Number(port.y)));
					ports.radius[count] = Math.min(6 * H, Math.max(0.5 * SPACING, Number(port.radius)));
					if (!Number.isFinite(ports.x[count] + ports.y[count] + ports.radius[count])) throw new Error(port.bag ? 'a port in the bag needs a radius in metres' : 'a port needs x, y and radius in metres');
					ports.inlet[count] = inlet; ports.pipe[count] = pipe;
					ports.spread[count] = inlet ? 0 : Math.min(4, Math.max(0, Number(port.spread) || 0));
					ports.up[count] = !inlet && port.up ? 1 : 0;
					ports.open[count] = inlet ? 1 : Math.min(1, Math.max(0.05, Number(port.open ?? 1) || 1));
					// A port that stays what and where in the list it was keeps what it had yet to pass.
					ports.owed[count] = count < before.count && before.inlet[count] === inlet && before.pipe[count] === pipe ? before.owed[count] : 0;
					count += 1;
				}
			}
		});
		for (let m = count; m < MOST_PORTS; m += 1) { ports.owed[m] = 0; ports.asked[m] = 0; ports.bag[m] = 0; }
		ports.count = count; pipes.count = list.length;
		pipes.sources = 0;
		for (let pipe = 0; pipe < pipes.count; pipe += 1) if (pipes.source[pipe] > 0) pipes.sources += 1;
		bag.flow = 0;
		layPorts();
		if (ring.on && ports.count > 0) settleRing();
	}

	/**
	 * A pipe with a `source` (record 62) makes its liquid as its outlets draw on it: before an update it is filled up to
	 * what two updates can pass and a little more, at the box's own temperature and with what it is `paint`ed with. It
	 * stops while what is in the box and in the pipe covers FULL_SHARE of the box.
	 */
	function feedSources() {
		const full = Math.floor((FULL_SHARE * (wall.round ? Math.PI * RADIUS * RADIUS : SIZE * SIZE)) / AREA), inBox = particles.n + bound.n + (bag.immersed ? outer.particles.n : 0);
		for (let pipe = 0; pipe < pipes.count; pipe += 1) {
			const kind = pipes.source[pipe] - 1;
			if (kind < 0 || !(pipes.flow[pipe] > 0)) continue;
			const most = Math.min(CAPACITY, Math.ceil((pipes.capacity[pipe] + 2 * pipes.flow[pipe] * MACRO) / AREA) + 8);
			// (Also after `solutes.clear()`: the faucet goes on pouring what it is said to.)
			for (let q = 0; q < MOST_SOLUTES; q += 1) if (pipes.paint[pipe * MOST_SOLUTES + q] > 0 && !solutes.live.includes(q)) solutes.live.push(q);
			while (pipes.length[pipe] < most && inBox + pipes.length[pipe] < full) {
				const slot = pipe * CAPACITY + ((pipes.head[pipe] + pipes.length[pipe]) % CAPACITY);
				pipes.queue[slot] = kind; pipes.warmth[slot] = 0;
				pipes.solutes.set(pipes.paint.subarray(pipe * MOST_SOLUTES, (pipe + 1) * MOST_SOLUTES), slot * MOST_SOLUTES);
				pipes.length[pipe] += 1; pipes.made += 1;
			}
		}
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
	function askPorts(dt, gassy) {
		// (With liquid around a bag, each port asks the liquid it lies in: the bag's own, or the one around it. Record 34.)
		const around = bag.on && bag.immersed;
		// (Record 44, with an atmosphere: a pump keeps the share of its flow that the pressure it meets leaves it.)
		if (gassy) pumpsAgainstGas();
		for (let m = 0; m < ports.count; m += 1) {
			ports.asked[m] = 0;
			const pipe = ports.pipe[m], flow = gassy ? pipes.flow[pipe] * bodies.pipeLets[pipe] : pipes.flow[pipe], count = ports.cellCount[m];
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
			// (Record 49, with an atmosphere: the air a pipe lets out goes into a body of gas, and the body makes its own room
			// (`giveAir`). While air is what the pipe lets out next, its outlets ask the liquid for none.)
			const bubbling = gassy && options.airBubble > 0 && !ports.inlet[m] && pipes.length[pipe] > 0 && pipes.queue[pipe * CAPACITY + pipes.head[pipe]] === gas.airKind;
			const each = bubbling ? 0 : rate / (count * H * H);
			let reached = 0, open = 0;
			const airy = options.air && ports.inlet[m] === 1 && !ports.bag[m];
			for (let index = 0; index < count; index += 1) {
				const c = ports.cells[m * PORT_CELLS + index];
				if (!fluid[c]) {
					// (Record 44, with an atmosphere: an inlet draws the gas of the body its cell lies in. Of the air outside as
					// before; a sealed body gives of what it holds.)
					if (gassy) { if (ports.inlet[m] === 1) { const body = bodies.label[c]; if (body > 0) { if (bodies.state[body] === 1) open += 1; else if (bodies.state[body] === 0) drawFromBody(m, body, (-rate / count) * dt, c); } } }
					else if (airy && openAbove(c, fluid)) open += 1;
					continue;
				}
				if (!ports.inlet[m]) {
					// Room has to be made only where the liquid is closed in; next to air there is room.
					const i = c % N, j = (c - i) / N;
					if ((i > 0 && uOpen[j * (N + 1) + i] > 0 && !fluid[c - 1]) || (i < N - 1 && uOpen[j * (N + 1) + i + 1] > 0 && !fluid[c + 1]) || (j > 0 && vOpen[j * N + i] > 0 && !fluid[c - N]) || (j < N - 1 && vOpen[(j + 1) * N + i] > 0 && !fluid[c + N])) continue;
				}
				if (bubbling) continue;
				rhs[c] += each;
				reached += 1;
			}
			ports.asked[m] = (rate * reached) / count;
			// (Through the share of its disc that lies in open space an inlet draws air: record 37.)
			if (open > 0) ports.air[m] += ((-rate * open) / count) * dt;
			if (ports.bag[m]) bag.flow += ports.asked[m];
		}
		if (around) use(0);
	}

	/** Takes out of the box the particles an inlet has drawn in: those nearest its centre, into its pipe. */
	function takeIn(m, dt) {
		// (Record 62: a drain's pipe keeps nothing of what it takes.)
		const pipe = ports.pipe[m], sunk = pipes.sink[pipe] === 1;
		ports.owed[m] = Math.min(ports.owed[m] - ports.asked[m] * dt, 8 * AREA);
		if (ports.air[m] >= AREA) { if (sunk) ports.air[m] = 0; else drawAir(m); }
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
			if (sunk) pipes.drained += 1;
			else {
				const slot = pipe * CAPACITY + (pipes.head[pipe] + pipes.length[pipe]) % CAPACITY;
				pipes.queue[slot] = kind; pipes.warmth[slot] = s.warmth[p];
				if (solutes.live.length > 0) toPipe(s, p, slot);
				pipes.length[pipe] += 1;
			}
			ports.passed[m * MOST_KINDS + kind] += 1;
			const last = s.n - 1;
			if (p !== last) {
				s.x[p] = s.x[last]; s.y[p] = s.y[last]; s.vx[p] = s.vx[last]; s.vy[p] = s.vy[last];
				s.cux[p] = s.cux[last]; s.cuy[p] = s.cuy[last]; s.cvx[p] = s.cvx[last]; s.cvy[p] = s.cvy[last];
				s.kind[p] = s.kind[last]; s.density[p] = s.density[last]; s.viscosity[p] = s.viscosity[last]; s.warmth[p] = s.warmth[last];
				for (const q of solutes.live) s[SOLUTE_FIELDS[q]][p] = s[SOLUTE_FIELDS[q]][last];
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
		// (Record 49, with an atmosphere: air is not put into the box as particles. The outlet gathers it for a bubble, a body of
		// gas (`giveAir`), and holds no more of it than AIR_HELD bubbles' worth: with that much waiting for a body, the pipe waits.)
		const airKind = options.airBubble > 0 && options.atmosphere > 0 && !bag.on ? gas.airKind : -1, quantum = options.atmosphere * AREA, holdsMost = AIR_HELD * options.airBubble * quantum;
		let aired = 0, wanted = Math.min(Math.floor(ports.owed[m] / AREA + 1e-9), pipes.length[pipe], airKind >= 0 ? LET_OUT : CAPACITY - particles.n - bound.n, LET_OUT);
		/** Takes the air at the pipe's head, as long as that is what comes next: into what the outlet has gathered. False: the outlet holds all it may. */
		const gather = () => {
			while (wanted > 0 && pipes.length[pipe] > 0 && pipes.queue[pipe * CAPACITY + pipes.head[pipe]] === airKind) {
				if (ports.gathers[m] >= holdsMost) return false;
				ports.gathers[m] += quantum; ports.gatherWarm[m] += quantum * pipes.warmth[pipe * CAPACITY + pipes.head[pipe]]; ports.gatherIdle[m] = 0;
				pipes.head[pipe] = (pipes.head[pipe] + 1) % CAPACITY; pipes.length[pipe] -= 1;
				ports.passed[m * MOST_KINDS + airKind] += 1; wanted -= 1; aired += 1;
			}
			return true;
		};
		if (airKind >= 0 && wanted > 0) { if (!gather()) wanted = 0; if (wanted > CAPACITY - particles.n - bound.n) wanted = Math.max(0, CAPACITY - particles.n - bound.n); }
		if (wanted <= 0) { if (aired > 0) { exchanges += 1; ports.owed[m] -= aired * AREA; } return; }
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
		const away = ports.up[m] ? -1 : 1;
		const leaveX = pull > 1e-9 ? (away * speed * gx) / pull : 0, leaveY = pull > 1e-9 ? (away * speed * gy) / pull : 0;
		// A shower: the unit vectors along gravity and across it, half the length of the row of nozzles,
		// and the speed through the open share of the mouth. Without gravity there is no row, and nothing scatters.
		const spread = ports.spread[m], open = ports.open[m], shower = (spread > 0 || open < 1) && pull > 1e-9 && ports.bag[m] === 0;
		const downX = shower ? (away * gx) / pull : 0, downY = shower ? (away * gy) / pull : 0, acrossX = -downY, acrossY = downX;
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
		const inside = (sx, sy) => (inBag ? depthInBag(sx, sy) >= skin : (wall.round ? (sx - CENTRE) ** 2 + (sy - CENTRE) ** 2 <= rim2 : sx >= 0.5 * SPACING && sx <= SIZE - 0.5 * SPACING && sy >= 0.5 * SPACING && sy <= SIZE - 0.5 * SPACING) && !(wheel.on && atWheel(sx, sy)) && !(solids.on && atSolid(sx, sy)) && !(beside && depthInBag(sx, sy) > -skin));
		/** The pipe's next particle, put at (sx, sy). */
		const put = (sx, sy) => {
			// (Record 49: air that comes next goes to the outlet's bubble first, and the place stays free for the liquid behind it.)
			if (airKind >= 0) { if (!gather()) wanted = placed; if (placed >= wanted || pipes.length[pipe] === 0) { wanted = placed; return; } }
			pick.newX[placed] = sx; pick.newY[placed] = sy;
			const p = s.n, from = pipe * CAPACITY + pipes.head[pipe], kind = pipes.queue[from], warm = pipes.warmth[from];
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
			s.kind[p] = kind; s.density[p] = kinds[kind].density; s.viscosity[p] = kinds[kind].viscosity; s.warmth[p] = warm;
			if (solutes.live.length > 0) fromPipe(s, p, from);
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
		if (placed + aired > 0) exchanges += 1;
		ports.owed[m] -= (placed + aired) * AREA;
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
		if (ring.on) {
			// (Record 90, the corners on the seam: column N, and column 0 with the same.)
			for (let j = 1; j < N; j += 1) {
				const corner = j * (N + 1) + N;
				txy[corner] = shear[corner] > 0 ? shear[corner] * (u[corner] - u[corner - N - 1] + v[j * N] - v[j * N + N - 1]) : 0;
				txy[corner - N] = txy[corner];
			}
		}
		for (let j = 0; j < N; j += 1) {
			for (let i = 1; i < N; i += 1) {
				const k = j * (N + 1) + i;
				uRate[k] = uInverse[k] * (txx[j * N + i] - txx[j * N + i - 1] + txy[k + N + 1] - txy[k]);
			}
		}
		if (ring.on) {
			// (The seam's own faces: column N, and column 0 with the same.)
			for (let j = 0; j < N; j += 1) {
				const k = j * (N + 1) + N;
				uRate[k] = uInverse[k] * (txx[j * N] - txx[j * N + N - 1] + txy[k + N + 1] - txy[k]);
				uRate[k - N] = uRate[k];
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
	/**
	 * (Record 83, `viscosityWithPull`.) The pull of the step as a rate, on the faces that hold liquid. The faces of the box's own edge
	 * are no stage's (`viscousRate` leaves their rate alone): in the box they stand at zero, and they hold a thick liquid. With the
	 * round wall or a bag they are set after the viscosity and carry the pull like any face (`edge`), so that the pull strains nothing.
	 */
	function pullRates(gx, gy, edge) {
		const uRate = U.rate, vRate = V.rate, uVolume = U.volume, vVolume = V.volume;
		for (let j = 0; j < N; j += 1) for (let i = 1; i < N; i += 1) { const k = j * (N + 1) + i; if (uVolume[k] > 0) uRate[k] += gx; }
		for (let j = 1; j < N; j += 1) for (let i = 0; i < N; i += 1) { const k = j * N + i; if (vVolume[k] > 0) vRate[k] += gy; }
		// (Record 90: the seam's faces carry the pull like any face within the box.)
		if (ring.on && !edge) for (let j = 0; j < N; j += 1) { const k = j * (N + 1) + N; if (uVolume[k] > 0) { uRate[k] += gx; uRate[k - N] += gx; } }
		if (!edge) return;
		for (let j = 0; j < N; j += 1) { const left = j * (N + 1), right = left + N; uRate[left] = uVolume[left] > 0 ? gx : 0; uRate[right] = uVolume[right] > 0 ? gx : 0; }
		for (let i = 0; i < N; i += 1) { const top = N * N + i; vRate[i] = vVolume[i] > 0 ? gy : 0; vRate[top] = vVolume[top] > 0 ? gy : 0; }
	}

	function applyViscosity(dt, gx = 0, gy = 0) {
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
		if (ring.on) {
			// (Record 90, the corners on the seam: the cells around them are in the first and the last column.)
			for (let j = 1; j < N; j += 1) {
				const corner = j * (N + 1) + N;
				if (!(U.volume[corner] > 0) || !(U.volume[corner - N - 1] > 0) || !(V.volume[j * N] > 0) || !(V.volume[j * N + N - 1] > 0)) continue;
				let inverse = 0, count = 0, filling = 0;
				for (let around = 0; around < 4; around += 1) {
					const c = (j - (around >> 1)) * N + ((around & 1) === 0 ? 0 : N - 1);
					filling += fill[c];
					if (!(cells.count[c] > 0)) continue;
					count += 1;
					inverse += cells.viscosity[c] > 0 ? cells.count[c] / cells.viscosity[c] : Infinity;
				}
				if (count > 0 && inverse < Infinity) { cornerFill[corner] = Math.min(1, filling / 4); shear[corner] = (count / inverse) * cornerFill[corner]; cornerFill[corner - N] = cornerFill[corner]; shear[corner - N] = shear[corner]; }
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
		if (ring.on) {
			// (The seam's own faces, between the last column and the first.)
			for (let j = 0; j < N; j += 1) {
				const k = j * (N + 1) + N, left = j * N + N - 1, right = j * N;
				if (!(U.volume[k] > 0)) { U.inverse[k] = 0; U.inverse[k - N] = 0; continue; }
				const held = Math.max(U.volume[k] / PER_CELL, 0.5 * Math.max(Math.min(1, fill[left]), Math.min(1, fill[right]), cornerFill[k], cornerFill[k + N + 1]));
				U.inverse[k] = U.volume[k] / (U.mass[k] * held * H * H); U.inverse[k - N] = U.inverse[k];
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
		// (Record 83, `viscosityWithPull`: the pull that the step has put on the faces is taken off again, and every stage has it as a rate.
		// A face that no stress holds ends where it was, g x dt on; one that a stiff stress holds ends at the speed of its creep.)
		const pulled = options.viscosityWithPull && (gx !== 0 || gy !== 0), edge = pulled && (wall.round || bag.on);
		if (pulled) {
			const uVolume = U.volume, vVolume = V.volume, pullX = dt * gx, pullY = dt * gy, from = edge ? 0 : 1, to = edge ? N : N - 1;
			for (let j = 0; j < N; j += 1) for (let i = from; i <= to; i += 1) { const k = j * (N + 1) + i; if (uVolume[k] > 0) beforeU[k] -= pullX; }
			for (let j = from; j <= to; j += 1) for (let i = 0; i < N; i += 1) { const k = j * N + i; if (vVolume[k] > 0) beforeV[k] -= pullY; }
			if (ring.on && !edge) for (let j = 0; j < N; j += 1) { const k = j * (N + 1) + N; if (uVolume[k] > 0) { beforeU[k] -= pullX; beforeU[k - N] -= pullX; } }
		}
		viscousRate(beforeU, beforeV);
		if (pulled) pullRates(gx, gy, edge);
		for (let k = 0; k < nowU.length; k += 1) nowU[k] = beforeU[k] + weight * uRate[k];
		for (let k = 0; k < nowV.length; k += 1) nowV[k] = beforeV[k] + weight * vRate[k];
		for (let stage = 2; stage <= stages; stage += 1) {
			const keep = (2 * stage - 1) / stage, back = (1 - stage) / stage;
			viscousRate(nowU, nowV);
			if (pulled) pullRates(gx, gy, edge);
			for (let k = 0; k < nowU.length; k += 1) beforeU[k] = keep * nowU[k] + back * beforeU[k] + keep * weight * uRate[k];
			for (let k = 0; k < nowV.length; k += 1) beforeV[k] = keep * nowV[k] + back * beforeV[k] + keep * weight * vRate[k];
			[beforeU, nowU] = [nowU, beforeU]; [beforeV, nowV] = [nowV, beforeV];
		}
		U.value.set(nowU); V.value.set(nowV);
		// (The edge's rates go back to zero: nothing else sets them, and a step without the pull must find them so.)
		if (edge) { for (let j = 0; j < N; j += 1) { uRate[j * (N + 1)] = 0; uRate[j * (N + 1) + N] = 0; } for (let i = 0; i < N; i += 1) { vRate[i] = 0; vRate[N * N + i] = 0; } }
		return stages;
	}

	/**
	 * (Record 90.) A world without an end. With `options.ring` the left wall and the right wall of the box are one seam: what leaves
	 * the box to the right comes in from the left, `options.ringShift` metres higher, and the pressure passes with it.
	 *   The seam's faces are the horizontal faces of `U`'s last column (N). Strip f lies between the cell (N - 1, f) and, on the
	 * left, the cells (0, f + rows) and (0, f + rows + 1), `part` of it in the upper one. With a shift that is no whole number of
	 * cells a strip meets two cells, and it stays one row of the system: k (e_a - whole e_b - part e_c)(the same)^T, symmetric
	 * whatever the shift (`ringTimes`). The cells' own lists of neighbours and the preconditioner are as they are for walls.
	 * Column 0 of `U` holds the same faces as the left side sees them (`unfoldRing`). A strip with nothing across it (past the
	 * floor or the lid) is wall.
	 *   The vertical faces and the cells have a column past either wall (`WV` columns) while the particles are laid on them and
	 * read from them; `foldRing` and `ringColumns` pass those to and from the far side with the shift's weights, the same both
	 * ways. A particle that passes a wall is put where the seam leads (`throughRing`); the particles' spacing, the extension of
	 * the velocities, the viscosity's corners and the slip look across the seam.
	 *   Bags, weeds, points of heat, sand, lumps, gas with a pressure and soap are refused while the box has a seam, and heat is
	 * not exchanged. The helper threads do not share its loops. The slip, the viscosity and what tells a surface look across the
	 * seam as if it had no shift. (Blocks, the wheel and pipes: record 91, see `placeRing`.)
	 *   `options.ringRides` (with no shift): the grid goes along the box at the liquid's mean speed (`rideRing`). Nothing in such
	 * a box tells the liquid's speed from the grid's, and a river then lies still on its grid: it stays level and takes one step
	 * an update. (Moving over the grid it roughened within a second, and not because of the seam: the particles' gradients and
	 * the step's length do that to any stream, which a box with walls never holds for long.)
	 */
	const WV = N + 2;
	const ring = {
		on: false, shift: 0, rows: 0, part: 0, near: 0, crossed: 0,
		// (`ringRides`.) Whether the grid rides, how fast it goes along the box, how far it has gone within the box's width (m) and in all.
		rides: false, speed: 0, offset: 0, gone: 0,
		// (Record 91.) `wants`: the options ask for a grid that rides. `stayedAt`: when something last held the grid to the box (s).
		// `hops`: how many times the grid was turned along the box. `busy`: the columns that things lie in. `row`, `group`: for the turning.
		wants: false, stayedAt: -Infinity, hops: 0, crowded: false, busy: new Uint8Array(N), row: new Float64Array(N), group: new Int32Array(64),
		open: new Uint8Array(N), k: new Float64Array(N),
		// The vertical faces' and the cells' sums with a column past either wall, and the vertical velocity with those columns.
		vValue: new Float64Array(WV * (N + 1)), vMass: new Float64Array(WV * (N + 1)), vVolume: new Float64Array(WV * (N + 1)), v: new Float64Array(WV * (N + 1)),
		fill: new Float64Array(WV * N), mass: new Float64Array(WV * N),
		at: new Float64Array(2), sa: new Int32Array(N), sb: new Int32Array(N), sc: new Int32Array(N)
	};

	/** Sets how much higher the left side of the seam lies, and which strips have something across them. */
	function shiftRing(shift) {
		ring.shift = shift;
		const up = shift / H, rows = Math.floor(up + 1e-9);
		let part = up - rows;
		if (part < 1e-9) part = 0;
		ring.rows = rows; ring.part = part; ring.near = Math.round(up);
		for (let f = 0; f < N; f += 1) ring.open[f] = ring.on && f + rows >= 0 && f + rows + (part > 0 ? 1 : 0) <= N - 1 ? 1 : 0;
	}

	/** Whether the seam is open beside a place near the left or the right wall. */
	function ringOpenAt(px, py) {
		const f = Math.floor((px < 0.5 * SIZE ? py - ring.shift : py) * PER_H);
		return f >= 0 && f < N && ring.open[f] !== 0;
	}

	/** Where a place past the left or the right wall is: through the seam where that is open, on the wall elsewhere. Into `ring.at`. */
	function throughRing(px, py, counts) {
		// (`last`: the last place before the right wall. What comes in from the left a hair before the seam stays where it is: held off
		// the seam by the walls' thousandth of a millimetre, it was moved by up to that, the one thing by which the seam still showed
		// when the pressure was solved to the rounding.)
		const at = ring.at, edge = 1e-6, top = SIZE - edge, last = SIZE * (1 - 2 ** -52);
		if (px >= SIZE) {
			const f = Math.floor(py * PER_H);
			if (f >= 0 && f < N && ring.open[f] !== 0) { px -= SIZE; py += ring.shift; if (px >= SIZE) px = last; if (counts) ring.crossed += 1; }
			else px = top;
		} else {
			const f = Math.floor((py - ring.shift) * PER_H);
			if (f >= 0 && f < N && ring.open[f] !== 0) { px += SIZE; py -= ring.shift; if (px >= SIZE) px = last; if (counts) ring.crossed -= 1; }
			else px = edge;
		}
		at[0] = px; at[1] = py;
	}

	/** After the particles have been laid on the grids: what fell past a wall goes to the faces and cells across the seam. */
	function foldRing() {
		const { rows, part, open, vValue, vMass, vVolume, fill, mass } = ring, W = N + 1, whole = 1 - part;
		// The seam's own faces. What the particles on the left gave to column 0 belongs to the strips; column 0 then holds the strips' sums.
		for (const sums of [U.value, U.mass, U.volume]) {
			for (let f = 0; f < N; f += 1) {
				if (open[f] === 0) continue;
				const b = (f + rows) * W;
				sums[f * W + N] += whole * sums[b] + (part > 0 ? part * sums[b + W] : 0);
			}
			for (let j = 0; j < N; j += 1) {
				const f = j - rows;
				let sum = 0;
				if (f >= 0 && f < N && open[f] !== 0) sum += whole * sums[f * W + N];
				if (part > 0 && f - 1 >= 0 && f - 1 < N && open[f - 1] !== 0) sum += part * sums[(f - 1) * W + N];
				sums[j * W] = sum;
			}
		}
		// The vertical faces (rows 0 to N) and the cells (rows 0 to N - 1): the box's own columns, then the two past the walls.
		for (let which = 0; which < 5; which += 1) {
			const wide = which === 0 ? vValue : which === 1 ? vMass : which === 2 ? vVolume : which === 3 ? fill : mass;
			const own = which === 0 ? V.value : which === 1 ? V.mass : which === 2 ? V.volume : which === 3 ? cells.fill : cells.mass;
			const last = which < 3 ? N : N - 1;
			for (let j = 0; j <= last; j += 1) for (let i = 0; i < N; i += 1) own[j * N + i] = wide[j * WV + i + 1];
			for (let j = 0; j <= last; j += 1) {
				// Past the left wall at this height: the last column, `shift` lower. Past the right wall: the first column, `shift` higher.
				const left = wide[j * WV], lower = j - rows;
				if (left !== 0) {
					if (lower <= last && (part > 0 ? lower - 1 : lower) >= 0) { own[lower * N + N - 1] += whole * left; if (part > 0) own[(lower - 1) * N + N - 1] += part * left; }
					else own[j * N] += left;
				}
				const right = wide[j * WV + N + 1], upper = j + rows;
				if (right !== 0) {
					if (upper >= 0 && (part > 0 ? upper + 1 : upper) <= last) { own[upper * N] += whole * right; if (part > 0) own[(upper + 1) * N] += part * right; }
					else own[j * N + N - 1] += right;
				}
			}
		}
	}

	/** The seam's faces as the left side sees them: column 0 of `U` from column N. */
	function unfoldRing() {
		const { rows, part, open } = ring, W = N + 1, whole = 1 - part, u = U.value;
		for (let j = 0; j < N; j += 1) {
			const f = j - rows;
			let sum = 0;
			if (f >= 0 && f < N && open[f] !== 0) sum += whole * u[f * W + N];
			if (part > 0 && f - 1 >= 0 && f - 1 < N && open[f - 1] !== 0) sum += part * u[(f - 1) * W + N];
			u[j * W] = sum;
		}
	}

	/** The box's walls with a seam: the floor and the lid, and the strips with nothing across them. */
	function wallsRing() {
		const W = N + 1;
		for (let f = 0; f < N; f += 1) if (ring.open[f] === 0) U.value[f * W + N] = 0;
		for (let i = 0; i < N; i += 1) { V.value[i] = 0; V.value[N * N + i] = 0; }
		unfoldRing();
	}

	/** The vertical velocity with the column past either wall, for the particles to read. */
	function ringColumns() {
		const { rows, part, v: wide } = ring, whole = 1 - part, v = V.value;
		for (let j = 0; j <= N; j += 1) {
			for (let i = 0; i < N; i += 1) wide[j * WV + i + 1] = v[j * N + i];
			const lower = j - rows, upper = j + rows;
			wide[j * WV] = lower <= N && (part > 0 ? lower - 1 : lower) >= 0 ? whole * v[lower * N + N - 1] + (part > 0 ? part * v[(lower - 1) * N + N - 1] : 0) : v[j * N];
			wide[j * WV + N + 1] = upper >= 0 && (part > 0 ? upper + 1 : upper) <= N ? whole * v[upper * N] + (part > 0 ? part * v[(upper + 1) * N] : 0) : v[j * N + N - 1];
		}
	}

	/** One coefficient per strip of the seam, as for the faces within the box. A strip's far side is wet where its cells' surface says so. */
	function ringCoefficients(dt, sharp) {
		const { rows, part, open, k } = ring, { fluid, density, distance } = cells, W = N + 1, whole = 1 - part;
		for (let f = 0; f < N; f += 1) {
			const face = f * W + N;
			k[f] = 0; U.k[face] = 0;
			if (open[f] === 0) continue;
			const a = f * N + N - 1, b = (f + rows) * N, c = part > 0 ? b + N : b;
			const far = whole * distance[b] + part * distance[c];
			const wetA = fluid[a] !== 0, wetB = part > 0 ? (fluid[b] !== 0 || fluid[c] !== 0) && (!sharp || far < 0) : fluid[b] !== 0;
			if (!wetA && !wetB) continue;
			const rho = U.volume[face] > 0 ? U.mass[face] / U.volume[face] : wetA ? density[a] : fluid[b] ? density[b] : density[c];
			let reach = 1;
			if (sharp && !(wetA && wetB)) {
				const inside = wetA ? distance[a] : far, outside = wetA ? far : distance[a];
				reach = inside < outside ? Math.max(options.surfaceLeast, Math.min(1, inside / (inside - outside))) : 1;
			}
			k[f] = dt / (rho * H * H * reach); U.k[face] = k[f];
		}
	}

	/** Whether the cell (i, j), in the first or the last column, has air across the seam. */
	function ringAir(i, j) {
		const { near, open } = ring, fluid = cells.fluid;
		if (i === N - 1) { const row = j + near; return open[j] !== 0 && row >= 0 && row < N && fluid[row * N] === 0; }
		if (i === 0) { const f = j - near; return f >= 0 && f < N && open[f] !== 0 && fluid[f * N + N - 1] === 0; }
		return false;
	}

	/** The strips' shares of the diagonal for the cells on the left (the cells on the right have theirs through `U.k`). */
	function ringDiagonal() {
		const { rows, part, k } = ring, { fluid, diagonal } = cells, whole = 1 - part;
		for (let f = 0; f < N; f += 1) {
			if (!(k[f] > 0)) continue;
			const b = (f + rows) * N;
			if (fluid[b]) diagonal[b] += k[f] * whole * whole;
			if (part > 0 && fluid[b + N]) diagonal[b + N] += k[f] * part * part;
		}
	}

	/** Where in the solver's list the cells of each strip are (`count`: not in it). */
	function ringSlots(count) {
		const { rows, part, k, sa, sb, sc } = ring, { held } = cells, slot = system.slot;
		for (let f = 0; f < N; f += 1) {
			if (!(k[f] > 0)) { sa[f] = count; sb[f] = count; sc[f] = count; continue; }
			const a = f * N + N - 1, b = (f + rows) * N;
			sa[f] = held[a] ? slot[a] : count; sb[f] = held[b] ? slot[b] : count; sc[f] = part > 0 && held[b + N] ? slot[b + N] : count;
		}
	}

	/**
	 * out += sign x (the seam's part of the system) x v, less what the cells' diagonals already hold of it. Returns v . (that x v).
	 * A strip's row is k (e_a - whole e_b - part e_c)(e_a - whole e_b - part e_c)^T: symmetric whatever the shift.
	 */
	function ringTimes(v, out, sign, count) {
		const { part, k, sa, sb, sc } = ring, whole = 1 - part;
		let dot = 0;
		for (let f = 0; f < N; f += 1) {
			const kf = k[f];
			if (!(kf > 0)) continue;
			const a = sa[f], b = sb[f], c = sc[f], va = v[a], vb = v[b], vc = v[c];
			const across = kf * (va - whole * vb - part * vc);
			if (a < count) { const more = across - kf * va; out[a] += sign * more; dot += va * more; }
			if (b < count) { const more = -whole * across - kf * whole * whole * vb; out[b] += sign * more; dot += vb * more; }
			if (c < count) { const more = -part * across - kf * part * part * vc; out[c] += sign * more; dot += vc * more; }
		}
		return dot;
	}

	/** For a cell in the first or the last column: the seam's coefficients times the pressures held across it (see `takeBack`). */
	function ringHeld(i, j) {
		const { rows, part, k } = ring, { held, p } = cells, whole = 1 - part;
		let sum = 0;
		if (i === N - 1) {
			if (k[j] > 0) { const b = (j + rows) * N; if (held[b]) sum += k[j] * whole * p[b]; if (part > 0 && held[b + N]) sum += k[j] * part * p[b + N]; }
		} else {
			const f = j - rows;
			if (f >= 0 && f < N && k[f] > 0 && held[f * N + N - 1]) sum += k[f] * whole * p[f * N + N - 1];
			if (part > 0 && f - 1 >= 0 && f - 1 < N && k[f - 1] > 0 && held[(f - 1) * N + N - 1]) sum += k[f - 1] * part * p[(f - 1) * N + N - 1];
		}
		return sum;
	}

	/** The pressure's push on the seam's faces, as on the faces within the box. */
	function ringPush() {
		const { rows, part, k } = ring, { fluid, p } = cells, W = N + 1, whole = 1 - part;
		for (let f = 0; f < N; f += 1) {
			if (!(k[f] > 0)) continue;
			const a = f * N + N - 1, b = (f + rows) * N, c = b + N;
			const pa = fluid[a] ? p[a] : 0, pb = whole * (fluid[b] ? p[b] : 0) + (part > 0 && fluid[c] ? part * p[c] : 0);
			U.value[f * W + N] -= k[f] * H * (pb - pa);
		}
		unfoldRing();
	}

	/** Which cells have more than one liquid within two cells of them (see `step`), with the columns across the seam. */
	function mixedAcrossRing() {
		const cellKinds = cells.kinds, mixed = cells.mixed, across = cells.kindsAcross;
		for (let j = 0; j < N; j += 1) {
			const row = j * N;
			for (let i = 0; i < N; i += 1) across[row + i] = cellKinds[row + i] | cellKinds[row + ((i + N - 1) % N)] | cellKinds[row + ((i + N - 2) % N)] | cellKinds[row + ((i + 1) % N)] | cellKinds[row + ((i + 2) % N)];
		}
		for (let j = 0; j < N; j += 1) {
			for (let i = 0; i < N; i += 1) {
				const c = j * N + i;
				const near = across[c] | (j > 0 ? across[c - N] : 0) | (j > 1 ? across[c - 2 * N] : 0) | (j < N - 1 ? across[c + N] : 0) | (j < N - 2 ? across[c + 2 * N] : 0);
				mixed[c] = (near & (near - 1)) !== 0 ? (emulsion.near !== 0 && (near & emulsion.near) !== 0 ? 1 + Math.round(254 * cells.soap[c]) : 1) : 0;
			}
		}
	}

	/** `extend` with the seam: its faces are faces like any other, and a face beside it has a neighbour across it. */
	function extendRing(grid) {
		const { columns, rows, value, volume, k: solved } = grid;
		const sharp = options.surface === 'sharp', acrossX = columns === N + 1, { near, open: passes } = ring;
		const open = acrossX ? wall.uOpen : wall.vOpen;
		// (Of the horizontal faces, column 0 is left out: it is column N as the left side sees it. See `unfoldRing`.)
		const first = acrossX ? 1 : 0;
		for (let j = 0; j < rows; j += 1) {
			for (let i = first; i < columns; i += 1) {
				const k = j * columns + i, edge = acrossX ? i === N && passes[j] === 0 : j === 0 || j === N;
				known[k] = (sharp ? solved[k] > 0 || (edge && volume[k] > 0) : volume[k] > 0) ? 1 : 0;
			}
		}
		const alone = sharp && !options.wallsHoldDrops;
		for (let sweep = 0; sweep < 2; sweep += 1) {
			layer.set(known);
			for (let j = 0; j < rows; j += 1) {
				for (let i = first; i < columns; i += 1) {
					const k = j * columns + i;
					if (layer[k] || (sharp && sweep > 0 && volume[k] > 0 && open[k] > 0)) continue;
					// The neighbours to the left and to the right: across the seam where the face lies beside it and it is open there.
					let left = -1, right = -1;
					if (acrossX) {
						if (i > 1) left = k - 1; else { const f = j - near; if (f >= 0 && f < N && passes[f] !== 0) left = f * columns + N; }
						if (i < N) right = k + 1; else if (passes[j] !== 0) { const row = j + near; if (row >= 0 && row < N) right = row * columns + 1; }
					} else {
						if (i > 0) left = k - 1; else { const row = j - near; if (row >= 0 && row <= N && passes[row < N ? row : N - 1] !== 0) left = row * columns + N - 1; }
						if (i < N - 1) right = k + 1; else { const row = j + near; if (row >= 0 && row <= N && passes[j < N ? j : N - 1] !== 0) right = row * columns; }
					}
					let sum = 0, total = 0, liquid = 0;
					if (left >= 0 && layer[left]) { sum += value[left]; total += 1; if (solved[left] > 0) liquid += 1; }
					if (right >= 0 && layer[right]) { sum += value[right]; total += 1; if (solved[right] > 0) liquid += 1; }
					if (j > 0 && layer[k - columns]) { sum += value[k - columns]; total += 1; if (solved[k - columns] > 0) liquid += 1; }
					if (j < rows - 1 && layer[k + columns]) { sum += value[k + columns]; total += 1; if (solved[k + columns] > 0) liquid += 1; }
					if (total === 0 || (alone && sweep === 0 && volume[k] > 0 && liquid === 0)) continue;
					value[k] = sum / total; known[k] = 1;
				}
			}
		}
	}

	/** Takes the liquid's mean speed along the box out of the particles and into the grid's own (`ring.speed`). */
	function rideRing() {
		const { vx, density, n } = particles;
		let sum = 0, mass = 0;
		for (let p = 0; p < n; p += 1) { sum += density[p] * vx[p]; mass += density[p]; }
		if (!(mass > 0)) return;
		const mean = sum / mass;
		for (let p = 0; p < n; p += 1) vx[p] -= mean;
		// (Record 91: the blocks are on the grid as the liquid is.)
		for (let b = 0; b < solids.count; b += 1) if (!solids.fixed[b]) solids.vx[b] -= mean;
		ring.speed += mean;
	}

	/**
	 * (Record 91.) Things in a box with a seam: blocks, the wheel and the ports of pipes.
	 *   Nothing of them knows the seam, and nothing of the seam knows them. Their side walls are the nets (`net`), a cell within
	 * the seam on either side, so that none of them ever lies on the seam's two columns; and the seam goes where they are not.
	 * Before a step, when a thing has come within `RING_CLEAR` columns of the seam, the grid is turned along the box by whole
	 * cells until its seam lies in the middle of the widest stretch that is free of things (`placeRing`, `hopRing`). What the
	 * grid holds goes with it: the particles, the things, and what the cells keep from step to step (the pressure, the cells let
	 * go, what `calmAsks` knows). Nothing in the box says where the grid's seam is, so a thing passes any place of the box, the
	 * picture's dotted line among them. Only where things leave no column free do the nets show: things then stop a cell from
	 * the seam on either side, and the liquid passes between them.
	 *   The grid rides (`ringRides`) while nothing is fixed to the box (the wheel, a pipe's port, a block that is fixed, pinned
	 * or pulled) and no block lies by the floor or the lid: the floor rubs on a block in the box, not on the grid. When
	 * something holds it, the grid stays with the box from that step on (`stopRiding`), and rides again a quarter of a second
	 * after the last thing has let it go.
	 */
	const RING_CLEAR = 3, RING_REST = 0.25;
	/** The side walls as the blocks and the wheel know them: the box's walls, or, in a box with a seam, the nets a cell within the seam. */
	const net = { left: 0, right: SIZE };

	/** Marks the columns that things lie in (`ring.busy`), each thing with a cell to spare on either side. Returns whether there are any. */
	function busyRing() {
		const busy = ring.busy, s = solids;
		busy.fill(0);
		let any = false;
		const mark = (x0, x1) => {
			any = true;
			const i0 = Math.floor((x0 - H) * PER_H), i1 = Math.floor((x1 + H) * PER_H);
			if (i1 - i0 >= N - 1) { busy.fill(1); return; }
			for (let i = i0; i <= i1; i += 1) busy[((i % N) + N) % N] = 1;
		};
		for (let b = 0; b < s.count; b += 1) {
			placeSolid(b);
			let x0 = Infinity, x1 = -Infinity;
			for (let k = b * MOST_CORNERS, end = k + s.n[b]; k < end; k += 1) { if (s.atX[k] < x0) x0 = s.atX[k]; if (s.atX[k] > x1) x1 = s.atX[k]; }
			mark(x0, x1);
		}
		// (What a joint holds together lies on one side of the seam: two blocks with their pin, and a block with its pin on the wall.)
		for (let j = 0; j < s.joints; j += 1) {
			const a = s.jointA[j], ax = a < 0 ? s.jointAX[j] : s.x[a], bx = s.x[s.jointB[j]];
			mark(ax < bx ? ax : bx, ax < bx ? bx : ax);
		}
		if (wheel.on) mark(wheel.x - wheel.outer - H, wheel.x + wheel.outer + H);
		for (let m = 0; m < ports.count; m += 1) if (!ports.bag[m]) mark(ports.x[m] - ports.radius[m] - H, ports.x[m] + ports.radius[m] + H);
		return any;
	}

	/** Turns the grid along the box so that its seam lies in the middle of the widest stretch free of things, when things have come near it. */
	function placeRing() {
		ring.crowded = false;
		if (!busyRing()) return;
		const busy = ring.busy;
		let left = 0, right = 0;
		while (left < N && busy[left] === 0) left += 1;
		if (left === N) return;
		while (busy[N - 1 - right] === 0) right += 1;
		if (left >= RING_CLEAR && right >= RING_CLEAR) return;
		// The widest free stretch round the box: `from` its first column, `best` its length.
		let best = 0, from = 0;
		for (let i = 0; i < N; i += 1) {
			if (busy[i] === 0 || busy[(i + 1) % N] !== 0) continue;
			let run = 1;
			while (busy[(i + 1 + run) % N] === 0) run += 1;
			if (run > best) { best = run; from = (i + 1) % N; }
		}
		// (No column free: the nets hold. A column that is free has no thing in the columns beside it either, only the cell they keep to spare.)
		if (best === 0) { ring.crowded = true; return; }
		const half = best >> 1, to = (from + half) % N, least = left < right ? left : right;
		if (to === 0 || !(half > least || least === 0)) return;
		hopRing(to);
	}

	/** One of the cells' arrays, turned with the grid: its column `to` becomes its first. */
	function rollCells(values, to) {
		const row = ring.row;
		for (let j = 0; j < N; j += 1) {
			const base = j * N;
			for (let i = 0; i < N; i += 1) row[i] = values[base + i];
			for (let i = 0; i < N; i += 1) values[base + i] = row[i + to < N ? i + to : i + to - N];
		}
	}

	/**
	 * Turns the grid along the box: its column `to` becomes its first. The particles, the things and what the cells keep from
	 * step to step go with it, and `ring.offset` says where the grid now lies in the box. Nothing in the box is moved by this.
	 * (Called only for a place that no thing lies across, with what it is held to: see `placeRing`.)
	 */
	function hopRing(to) {
		const by = to * H, s = solids, last = SIZE * (1 - 2 ** -52);
		const turned = (x) => { const at = x - by; return at - SIZE * Math.floor(at / SIZE); };
		// (The wheel and the blocks that lie on the grid's faces are lifted and laid anew in the next step, as in every step.)
		{
			// (A box with a seam holds no lumps, so no grains but the particles'.)
			const { x, n } = particles;
			for (let p = 0; p < n; p += 1) { let at = x[p] - by; if (at < 0) { at += SIZE; if (at >= SIZE) at = last; } x[p] = at; }
		}
		for (let b = 0; b < s.count; b += 1) { s.x[b] = turned(s.x[b]); if (s.pulled[b]) s.pullX[b] = turned(s.pullX[b]); }
		for (let j = 0; j < s.joints; j += 1) { if (s.jointA[j] < 0) s.jointAX[j] = turned(s.jointAX[j]); s.jointX[j] = turned(s.jointX[j]); }
		for (let b = 0; b < s.count; b += 1) placeSolid(b);
		if (wheel.on) wheel.x = turned(wheel.x);
		if (ports.count > 0) { for (let m = 0; m < ports.count; m += 1) if (!ports.bag[m]) ports.x[m] = turned(ports.x[m]); layPorts(); }
		for (const values of [cells.p, cells.loose, calm[0].steady, calm[0].known]) rollCells(values, to);
		ring.offset += by; ring.offset -= SIZE * Math.floor(ring.offset / SIZE);
		ring.hops += 1;
	}

	/** Whether the grid may ride in this step: nothing is fixed to the box, and no block lies so near the floor or the lid that it may come to touch it. */
	function mayRide(gx, gy) {
		if (wheel.on || ports.count > 0) return false;
		const s = solids, fall = Math.sqrt(gx * gx + gy * gy) * MACRO;
		for (let j = 0; j < s.joints; j += 1) if (s.jointA[j] < 0) return false;
		for (let b = 0; b < s.count; b += 1) {
			if (s.fixed[b] || s.pulled[b]) return false;
			// (As `findRows` reckons what is near, for the longest step there is.)
			const near = SOLID_NEAR + SOLID_FILM + MACRO * (Math.sqrt(s.vx[b] * s.vx[b] + s.vy[b] * s.vy[b]) + Math.abs(s.spin[b]) * s.radius[b] + fall);
			for (let k = b * MOST_CORNERS, end = k + s.n[b]; k < end; k += 1) if (s.atY[k] < near || SIZE - s.atY[k] < near) return false;
		}
		return true;
	}

	/** The grid stays with the box from here on: what it carried at its own speed now carries that speed itself. */
	function stopRiding() {
		const speed = ring.speed, { vx, n } = particles, s = solids;
		for (let p = 0; p < n; p += 1) vx[p] += speed;
		for (let b = 0; b < s.count; b += 1) if (!s.fixed[b]) s.vx[b] += speed;
		ring.speed = 0; ring.rides = false;
	}

	/** Before a step: whether the grid rides, and where its seam lies. */
	function tendRing(gx, gy) {
		if (ring.wants) {
			if (!mayRide(gx, gy)) { ring.stayedAt = time; if (ring.rides) stopRiding(); }
			else if (!ring.rides && time - ring.stayedAt >= RING_REST) ring.rides = true;
		}
		if (ring.rides) rideRing();
		if (solids.on || wheel.on || ports.count > 0) placeRing();
	}

	/**
	 * After things were put in the box or changed: each lies within the box's width as a whole (blocks that joints hold together
	 * go by their middle), the seam goes where they are not, and what then still lies past a net (there was no room) is put within it.
	 */
	function settleRing() {
		const s = solids, group = ring.group;
		for (let b = 0; b < s.count; b += 1) group[b] = b;
		for (let pass = 0, changed = true; changed && pass < s.count; pass += 1) {
			changed = false;
			for (let j = 0; j < s.joints; j += 1) {
				const a = s.jointA[j], b = s.jointB[j];
				if (a < 0 || group[a] === group[b]) continue;
				const low = group[a] < group[b] ? group[a] : group[b];
				group[a] = low; group[b] = low; changed = true;
			}
		}
		for (let g = 0; g < s.count; g += 1) {
			if (group[g] !== g) continue;
			let sum = 0, count = 0;
			for (let b = g; b < s.count; b += 1) if (group[b] === g) { sum += s.x[b]; count += 1; }
			const off = SIZE * Math.floor(sum / count / SIZE);
			if (off === 0) continue;
			for (let b = g; b < s.count; b += 1) if (group[b] === g) s.x[b] -= off;
			for (let j = 0; j < s.joints; j += 1) if (s.jointA[j] < 0 && group[s.jointB[j]] === g) s.jointAX[j] -= off;
		}
		if (wheel.on) wheel.x -= SIZE * Math.floor(wheel.x / SIZE);
		placeRing();
		for (let b = 0; b < s.count; b += 1) {
			placeSolid(b);
			let x0 = Infinity, x1 = -Infinity;
			for (let k = b * MOST_CORNERS, end = k + s.n[b]; k < end; k += 1) { if (s.atX[k] < x0) x0 = s.atX[k]; if (s.atX[k] > x1) x1 = s.atX[k]; }
			if (x0 < net.left + SOLID_FILM) s.x[b] += net.left + SOLID_FILM - x0; else if (x1 > net.right - SOLID_FILM) s.x[b] -= x1 - (net.right - SOLID_FILM);
			placeSolid(b);
		}
		if (wheel.on) { const clear = wheel.outer + SPACING; wheel.x = Math.min(net.right - clear, Math.max(net.left + clear, wheel.x)); }
	}

	/** `scatter` for a box with a seam: the vertical faces and the cells take a column past either wall (see `foldRing`), and the grid of one spacing goes round. */
	function scatterRing() {
		const n = job[J_N], several = job[J_SEVERAL] !== 0;
		const { x, y, vx, vy, cux, cuy, cvx, cvy, density, viscosity, kind } = particles;
		const fineFill = fine.fill, fineMass = fine.mass;
		const uValue = U.value, uMass = U.mass, uVolume = U.volume, vValue = ring.vValue, vMass = ring.vMass, vVolume = ring.vVolume;
		const cellFill = ring.fill, cellMass = ring.mass, cellCount = cells.count, cellViscosity = cells.viscosity, cellKinds = cells.kinds;
		const share = 1 / PER_CELL, W = N + 1;
		for (let p = 0; p < n; p += 1) {
			const px = x[p] * PER_H, py = y[p] * PER_H, rho = density[p];
			const ui = Math.floor(px), ax = px - ui, hy = py - 0.5, hj = Math.floor(hy), ty = hy - hj;
			const r0 = hj < 0 ? 0 : hj, r1 = hj + 1 > N - 1 ? N - 1 : hj + 1;
			const vj = Math.floor(py), ay = py - vj, hx = px - 0.5, hi = Math.floor(hx), tx = hx - hi;
			const c0 = hi + 1, c1 = hi + 2;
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
				const k00 = vj * WV + c0, k10 = k00 + 1, base = vy[p], sx = cvx[p] * H, sy = cvy[p] * H, d0 = -tx, d1 = 1 - tx;
				vVolume[k00] += w00; vMass[k00] += w00 * rho; vValue[k00] += w00 * rho * (base + sx * d0 - sy * ay);
				vVolume[k10] += w10; vMass[k10] += w10 * rho; vValue[k10] += w10 * rho * (base + sx * d1 - sy * ay);
				vVolume[k00 + WV] += w01; vMass[k00 + WV] += w01 * rho; vValue[k00 + WV] += w01 * rho * (base + sx * d0 + sy * (1 - ay));
				vVolume[k10 + WV] += w11; vMass[k10 + WV] += w11 * rho; vValue[k10 + WV] += w11 * rho * (base + sx * d1 + sy * (1 - ay));
			}
			// How full each cell is, and how heavy.
			{
				const w00 = (1 - tx) * (1 - ty) * share, w10 = tx * (1 - ty) * share, w01 = (1 - tx) * ty * share, w11 = tx * ty * share;
				cellFill[r0 * WV + c0] += w00; cellMass[r0 * WV + c0] += w00 * rho;
				cellFill[r0 * WV + c1] += w10; cellMass[r0 * WV + c1] += w10 * rho;
				cellFill[r1 * WV + c0] += w01; cellMass[r1 * WV + c0] += w01 * rho;
				cellFill[r1 * WV + c1] += w11; cellMass[r1 * WV + c1] += w11 * rho;
			}
			const home = (vj > N - 1 ? N - 1 : vj) * N + (ui > N - 1 ? N - 1 : ui);
			cellCount[home] += 1; cellViscosity[home] += viscosity[p];
			if (!several) continue;
			cellKinds[home] |= 1 << kind[p];
			// The same at the scale of one particle spacing, for the slip.
			const fx = x[p] * PER_SPACING - 0.5, fy = y[p] * PER_SPACING - 0.5, a0 = Math.floor(fx), b0 = Math.floor(fy), qx = fx - a0, qy = fy - b0;
			const e0 = a0 < 0 ? FINE - 1 : a0, e1 = a0 + 1 > FINE - 1 ? 0 : a0 + 1, f0 = (b0 < 0 ? 0 : b0) * FINE, f1 = (b0 + 1 > FINE - 1 ? FINE - 1 : b0 + 1) * FINE;
			const w00 = (1 - qx) * (1 - qy), w10 = qx * (1 - qy), w01 = (1 - qx) * qy, w11 = qx * qy;
			fineFill[f0 + e0] += w00; fineMass[f0 + e0] += w00 * rho;
			fineFill[f0 + e1] += w10; fineMass[f0 + e1] += w10 * rho;
			fineFill[f1 + e0] += w01; fineMass[f1 + e0] += w01 * rho;
			fineFill[f1 + e1] += w11; fineMass[f1 + e1] += w11 * rho;
		}
	}

	/** `gather` for a box with a seam: the vertical velocity is read with a column past either wall (`ringColumns`), and a particle that passes a wall goes where the seam leads. */
	function gatherRing(from, to) {
		const dt = job[J_DT], gx = job[J_GX], gy = job[J_GY], several = job[J_SEVERAL] !== 0, soapKinds = job[J_SOAP];
		const { x, y, vx, vy, cux, cuy, cvx, cvy, density, kind } = particles;
		const uValue = U.value, vValue = ring.v, mixed = cells.mixed, W = N + 1;
		const edge = 1e-6;
		const pull = Math.hypot(gx, gy);
		const slip = several && pull > 0 ? dt * job[J_DRIFT] : 0;
		// (A gas, a particle lighter than `light`, gets the share `lighten` of the slip: record 37. Without a gas `light` is 0.)
		const light = job[J_LIGHT], lighten = job[J_LIGHTEN];
		const aheadX = slip > 0 ? (job[J_REACH] * SPACING * gx) / pull : 0, aheadY = slip > 0 ? (job[J_REACH] * SPACING * gy) / pull : 0;
		const affine = job[J_AFFINE] / H, half = 0.5 * dt, top = SIZE - edge;
		const round = job[J_ROUND] !== 0, rim = RADIUS - edge, rim2 = rim * rim;
		const drops = job[J_DROPS] !== 0, fluid = cells.fluid, lying = 0.5 * SPACING, far = SIZE - lying, lying2 = (RADIUS - lying) * (RADIUS - lying);
		for (let p = from; p < to; p += 1) {
			// Grid to particle: velocity and its gradient where the particle is ...
			const px = x[p] * PER_H, py = y[p] * PER_H;
			const ui = Math.floor(px), ax = px - ui, hy = py - 0.5, hj = Math.floor(hy), ty = hy - hj;
			const r0 = (hj < 0 ? 0 : hj) * W + ui, r1 = (hj + 1 > N - 1 ? N - 1 : hj + 1) * W + ui;
			const u00 = uValue[r0], u10 = uValue[r0 + 1], u01 = uValue[r1], u11 = uValue[r1 + 1];
			const up = (1 - ty) * (u00 + ax * (u10 - u00)) + ty * (u01 + ax * (u11 - u01));
			cux[p] = affine * ((1 - ty) * (u10 - u00) + ty * (u11 - u01)); cuy[p] = affine * ((1 - ax) * (u01 - u00) + ax * (u11 - u10));
			const vj = Math.floor(py), ay = py - vj, hx = px - 0.5, hi = Math.floor(hx), tx = hx - hi;
			const c0 = vj * WV + hi + 1, c1 = c0 + 1;
			const v00 = vValue[c0], v10 = vValue[c1], v01 = vValue[c0 + WV], v11 = vValue[c1 + WV];
			const vp = (1 - ay) * (v00 + tx * (v10 - v00)) + ay * (v01 + tx * (v11 - v01));
			cvx[p] = affine * ((1 - ay) * (v10 - v00) + ay * (v11 - v01)); cvy[p] = affine * ((1 - tx) * (v01 - v00) + tx * (v11 - v10));
			vx[p] = up; vy[p] = vp;
			if (drops && fluid[(vj > N - 1 ? N - 1 : vj) * N + (ui > N - 1 ? N - 1 : ui)] === 0 && !(density[p] < light)) {
				// A drop: no gradient, and no speed into the outer wall it lies on.
				cux[p] = 0; cuy[p] = 0; cvx[p] = 0; cvy[p] = 0;
				if (round) {
					const ox = x[p] - CENTRE, oy = y[p] - CENTRE, o2 = ox * ox + oy * oy;
					if (o2 > lying2) { const out = up * ox + vp * oy; if (out > 0) { vx[p] = up - (out * ox) / o2; vy[p] = vp - (out * oy) / o2; } }
				} else {
					if (((x[p] < lying && up < 0) || (x[p] > far && up > 0)) && !ringOpenAt(x[p], y[p])) vx[p] = 0;
					if ((y[p] < lying && vp < 0) || (y[p] > far && vp > 0)) vy[p] = 0;
				}
			}
			// ... then move it with the velocity half a step ahead.
			let mx = x[p] + half * up, my = y[p] + half * vp;
			if (round) {
				const ox = mx - CENTRE, oy = my - CENTRE, o2 = ox * ox + oy * oy;
				if (o2 > rim2) { const back = rim / Math.sqrt(o2); mx = CENTRE + ox * back; my = CENTRE + oy * back; }
				mx *= PER_H; my *= PER_H;
			} else { if (mx >= SIZE || mx < 0) { throughRing(mx, my, false); mx = ring.at[0]; my = ring.at[1]; } mx *= PER_H; my = (my < edge ? edge : my > top ? top : my) * PER_H; }
			let um, vm;
			{
				const i = Math.floor(mx), a = mx - i, h = my - 0.5, j = Math.floor(h), t = h - j;
				const k0 = (j < 0 ? 0 : j) * W + i, k1 = (j + 1 > N - 1 ? N - 1 : j + 1) * W + i;
				um = (1 - t) * (uValue[k0] + a * (uValue[k0 + 1] - uValue[k0])) + t * (uValue[k1] + a * (uValue[k1 + 1] - uValue[k1]));
			}
			{
				const j = Math.floor(my), a = my - j, h = mx - 0.5, i = Math.floor(h), t = h - i;
				const k0 = j * WV + i + 1, k1 = k0 + 1;
				vm = (1 - a) * (vValue[k0] + t * (vValue[k1] - vValue[k0])) + a * (vValue[k0 + WV] + t * (vValue[k1 + WV] - vValue[k0 + WV]));
			}
			let nx = x[p] + dt * um, ny = y[p] + dt * vm;
			// (Record 89. `mixed` is 1 where liquids slip as they always did, and 2 to 255 where soap in the cell holds oil in its liquid:
			// the slip of the kinds soap is about is the less the more, down to none at 255.)
			const marked = slip > 0 ? mixed[(vj > N - 1 ? N - 1 : vj) * N + (ui > N - 1 ? N - 1 : ui)] : 0;
			const mine = marked === 0 ? 0 : marked === 1 || ((soapKinds >> kind[p]) & 1) === 0 ? slip : (slip * (255 - marked)) / 254;
			// (A particle the soap holds altogether looks nothing up.)
			if (mine !== 0) {
				// A particle heavier than the liquid on both sides of it along gravity is a drop the grid
				// cannot see: let it sink. One lighter than both rises. A particle whose density lies between
				// the two sides sits on an interface the grid does resolve, stable or not, and is left to the
				// flow, so layers have to overturn by flowing and resting layers are not pushed apart.
				const below = mixtureRing(x[p] + aheadX, y[p] + aheadY), above = mixtureRing(x[p] - aheadX, y[p] - aheadY);
				const heavier = below > above ? below : above, lighter = above > 0 && below > 0 ? (below < above ? below : above) : heavier;
				if (below > 0 && density[p] > heavier) {
					const relative = (density[p] - heavier) / heavier;
					nx += mine * gx * relative; ny += mine * gy * relative;
				} else if (above > 0 && density[p] < lighter) {
					const relative = ((lighter - density[p]) / lighter) * (density[p] < light ? lighten : 1);
					nx -= mine * gx * relative; ny -= mine * gy * relative;
				}
			}
			if (round) {
				const ox = nx - CENTRE, oy = ny - CENTRE, o2 = ox * ox + oy * oy;
				if (o2 > rim2) { const back = rim / Math.sqrt(o2); nx = CENTRE + ox * back; ny = CENTRE + oy * back; }
				x[p] = nx; y[p] = ny;
			} else { if (nx >= SIZE || nx < 0) { throughRing(nx, ny, true); nx = ring.at[0]; ny = ring.at[1]; } x[p] = nx; y[p] = ny < edge ? edge : ny > top ? top : ny; }
		}
	}

	/** `mixture` for a box with a seam: the columns go round. */
	function mixtureRing(px, py) {
		if (py < 0 || py > SIZE) return 0;
		if (px < 0) px += SIZE; else if (px >= SIZE) px -= SIZE;
		const fineFill = fine.fill, fineMass = fine.mass;
		const fx = px * PER_SPACING - 0.5, fy = py * PER_SPACING - 0.5;
		const i0 = Math.floor(fx), j0 = Math.floor(fy), tx = fx - i0, ty = fy - j0;
		// i0 and j0 run from -1 to FINE - 1: columns and rows past a wall repeat the last one.
		const a = i0 < 0 ? FINE - 1 : i0, b = i0 + 1 > FINE - 1 ? 0 : i0 + 1;
		const r0 = (j0 < 0 ? 0 : j0) * FINE, r1 = (j0 + 1 > FINE - 1 ? FINE - 1 : j0 + 1) * FINE;
		const w00 = (1 - tx) * (1 - ty), w10 = tx * (1 - ty), w01 = (1 - tx) * ty, w11 = tx * ty;
		const fill = w00 * fineFill[r0 + a] + w10 * fineFill[r0 + b] + w01 * fineFill[r1 + a] + w11 * fineFill[r1 + b];
		if (!(fill > 1e-6)) return 0;
		return (w00 * fineMass[r0 + a] + w10 * fineMass[r0 + b] + w01 * fineMass[r1 + a] + w11 * fineMass[r1 + b]) / fill;
	}

	/** `sample` for a box with a seam: the columns go round. */
	function sampleRing(field, columns, rows, offsetX, offsetY, px, py) {
		const fx = px / H - offsetX, fy = py / H - offsetY;
		const i0 = Math.floor(fx), j0 = Math.floor(fy), tx = fx - i0, ty = fy - j0;
		let value = 0, gx = 0, gy = 0;
		for (let dj = 0; dj < 2; dj += 1) {
			const j = Math.min(rows - 1, Math.max(0, j0 + dj));
			for (let di = 0; di < 2; di += 1) {
				const i = (i0 + di + columns) % columns;
				const wx = di ? tx : 1 - tx, wy = dj ? ty : 1 - ty, f = field[j * columns + i];
				value += wx * wy * f;
				gx += ((di ? 1 : -1) / H) * wy * f; gy += wx * ((dj ? 1 : -1) / H) * f;
			}
		}
		out[0] = value; out[1] = gx; out[2] = gy;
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
		const wet = fluid[a] ? a : b, inside = distance[wet], outside = fluid[a] ? distance[b] : distance[a];
		// (Record 81, `surfaceLeast`. Sand keeps a tenth of a cell: the grains at a heap's surface lie still by the little pressure that gives them.)
		const least = grains.on && grains.share[wet] >= options.grainShare ? 0.1 : options.surfaceLeast;
		return Math.max(least, Math.min(1, inside / (inside - outside)));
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
		// (Liquid that blocks have shut in has its pressure counted from one of its cells: see `ventPockets`.)
		// (Record 86: with a bag in the box the blocks lie in the liquid around it, whose cells are listed after the bag's.)
		const blocksAround = solids.on && bag.on;
		if (blocksAround) { use(1); ventPockets(); use(0); } else if (solids.on) ventPockets();
		const several = bags.count > 1 || blocksAround;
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
		// (Record 85, several bags: the cells of the further bags' liquids follow, each with its own neighbours.)
		const outerEnd = count;
		if (several) {
			for (let bagIndex = 1; bagIndex < bags.count; bagIndex += 1) {
				const of = sets[bagIndex + 1], heldB = of.cells.held, at = (bagIndex + 1) * N * N, from = count;
				for (let sum = 0; sum <= 2 * N - 2; sum += 1) {
					for (let i = sum < N ? 0 : sum - N + 1, last = sum < N ? sum : N - 1; i <= last; i += 1) {
						const c = (sum - i) * N + i;
						if (heldB[c]) { slot[at + c] = count; list[count] = at + c; count += 1; }
					}
				}
				const { p: pB, rhs: rhsB, diagonal: diagonalB } = of.cells, ukB = of.U.k, vkB = of.V.k;
				for (let m = from; m < count; m += 1) {
					const c = list[m] - at, i = c % N, j = (c - i) / N;
					const w = i > 0 && heldB[c - 1], e = i < N - 1 && heldB[c + 1], s = j > 0 && heldB[c - N], n = j < N - 1 && heldB[c + N];
					west[m] = w ? slot[at + c - 1] : -1; kw[m] = w ? ukB[j * (N + 1) + i] : 0;
					east[m] = e ? slot[at + c + 1] : -1; ke[m] = e ? ukB[j * (N + 1) + i + 1] : 0;
					south[m] = s ? slot[at + c - N] : -1; ks[m] = s ? vkB[j * N + i] : 0;
					north[m] = n ? slot[at + c + N] : -1; kn[m] = n ? vkB[(j + 1) * N + i] : 0;
					dg[m] = diagonalB[c]; b[m] = rhsB[c]; x[m] = pB[c];
				}
			}
			// (A cell with no neighbour on a side looks at the place after the last, which holds nothing.)
			for (let m = 0; m < outerEnd; m += 1) { if (west[m] === outerEnd) west[m] = count; if (east[m] === outerEnd) east[m] = count; if (south[m] === outerEnd) south[m] = count; if (north[m] === outerEnd) north[m] = count; }
			for (let m = outerEnd; m < count; m += 1) { if (west[m] < 0) west[m] = count; if (east[m] < 0) east[m] = count; if (south[m] < 0) south[m] = count; if (north[m] < 0) north[m] = count; }
		}
		ke[count] = 0; kn[count] = 0; factor[count] = 0; x[count] = 0; z[count] = 0; d[count] = 0;
		// (Record 90: the seam's strips are rows of their own, beside the cells' lists. See `ringTimes`.)
		const ringed = ring.on;
		if (ringed) ringSlots(count);
		// A bag adds `dt h^2 D W D^T` to the system (see `bag`): the places in the list of the cells its pieces count for.
		const bagged = bag.on && bag.pieces > 0;
		if (bagged) { const { pieces, pieceCell, pieceSlot } = bag; for (let s = 0; s < pieces; s += 1) { const c = pieceCell[s]; pieceSlot[s] = held[c] ? slot[c] : count; } }
		if (bagged && both) { const { pieces, pieceOut, pieceOutSlot } = bag, heldOut = outer.cells.held; for (let s = 0; s < pieces; s += 1) { const c = pieceOut[s]; pieceOutSlot[s] = c >= 0 && heldOut[c] ? slot[base + c] : count; } }
		if (several) {
			const heldOut = outer.cells.held;
			for (let bagIndex = 1; bagIndex < bags.count; bagIndex += 1) {
				const { pieces, pieceCell, pieceSlot, pieceOut, pieceOutSlot } = bagStores[bagIndex], heldB = sets[bagIndex + 1].cells.held, at = (bagIndex + 1) * N * N;
				for (let s = 0; s < pieces; s += 1) { const c = pieceCell[s], o = pieceOut[s]; pieceSlot[s] = heldB[c] ? slot[at + c] : count; pieceOutSlot[s] = o >= 0 && heldOut[o] ? slot[base + o] : count; }
			}
			// (Record 86: the cells the blocks beside the bags sweep, listed before the places ask anything of them.)
			if (blocksAround && solids.stiff) { const { sweptCell: at, sweptSlot: to } = solids; for (let e = 0, end = solids.sweptFrom[solids.count]; e < end; e += 1) to[e] = heldOut[at[e]] ? slot[base + at[e]] : count; }
			// (The places where bags touch and hold: their system, and what they ask of the cells.)
			holdTouches();
			if (hold.count > 0) placesAsk(b);
		}
		// A free wheel adds `pull s s^T` to the system (see `wheel`): the places in the list of the cells it sweeps.
		const pull = wheel.pull, sweptSlot = wheel.slots, sweptBy = wheel.sweeps;
		let swept = 0;
		if (pull > 0) {
			const sweep = wheel.s;
			for (let j = wheel.j0; j <= wheel.j1; j += 1) for (let i = wheel.i0; i <= wheel.i1; i += 1) { const c = j * N + i; if (held[c] && sweep[c] !== 0) { sweptSlot[swept] = slot[c]; sweptBy[swept] = sweep[c]; swept += 1; } }
		}
		// Blocks add `S give S^T` to the system (see `solids`): the places in the list of the cells they sweep.
		const blocked = solids.on && solids.stiff;
		if (blocked && !blocksAround) { const { sweptCell: at, sweptSlot: to } = solids; for (let e = 0, end = solids.sweptFrom[solids.count]; e < end; e += 1) to[e] = held[at[e]] ? slot[at[e]] : count; }
		// Bodies of gas (record 42). A sealed body is one more unknown, tied to each cell along it by the face between them:
		// `diag p_b - sum k p_c = row`. Taken out, it leaves `- k k^T / diag` on those cells and `k row / diag` on their right-hand sides.
		const gasEdges = bodies.edges, eSlot = bodies.edgeSlot, eBody = bodies.edgeBody, eK = bodies.edgeK, bDiag = bodies.diag, bRow = bodies.row, bDot = bodies.dot, bMany = bodies.count;
		if (gasEdges > 0) {
			// (Record 44, with a wheel among them: a body's row has the wheel's speed in it, and the cells along the body are swept with the wheel's.)
			const eCell = bodies.edgeCell, bSwept = bodies.swept, turning = wheel.on && bodies.turning, ahead = wheel.ahead;
			for (let e = 0; e < gasEdges; e += 1) {
				const c = eCell[e], body = eBody[e], m = held[c] ? slot[c] : count;
				eSlot[e] = m;
				if (m >= count) continue;
				b[m] += (eK[e] * (turning ? bRow[body] - bSwept[body] * ahead : bRow[body])) / bDiag[body];
				// (Record 87, blocks among them: a body's row has what the blocks sweep out of it ahead of the pressure. See `blocksAmongBodies`.)
				if (blocked && solids.among && solids.amongAt[body] >= 0) b[m] -= (eK[e] * solids.amongAhead[solids.amongAt[body]]) / bDiag[body];
				if (turning && pull > 0 && bSwept[body] !== 0 && swept < N * N) { sweptSlot[swept] = m; sweptBy[swept] = (eK[e] * bSwept[body]) / bDiag[body]; swept += 1; }
			}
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
		if (ringed) { ringTimes(x, r, -1, count); norm = 0; for (let m = 0; m < count; m += 1) norm += r[m] * r[m]; }
		if (swept > 0) {
			let turning = 0;
			for (let e = 0; e < swept; e += 1) turning += sweptBy[e] * x[sweptSlot[e]];
			turning *= pull;
			for (let e = 0; e < swept; e += 1) r[sweptSlot[e]] -= sweptBy[e] * turning;
			norm = 0;
			for (let m = 0; m < count; m += 1) norm += r[m] * r[m];
		}
		hold.cells = count;
		if (bagged || blocksAround) { if (several) bagsTimes(x, r, -1); else bagTimes(x, r, -1); norm = 0; for (let m = 0; m < count; m += 1) norm += r[m] * r[m]; }
		if (blocked && !blocksAround) { solidsTimes(x, r, -1, count); norm = 0; for (let m = 0; m < count; m += 1) norm += r[m] * r[m]; }
		if (gasEdges > 0) {
			bDot.fill(0, 0, bMany + 1);
			for (let e = 0; e < gasEdges; e += 1) bDot[eBody[e]] += eK[e] * x[eSlot[e]];
			for (let e = 0; e < gasEdges; e += 1) { const m = eSlot[e]; if (m < count) r[m] += (eK[e] * bDot[eBody[e]]) / bDiag[eBody[e]]; }
			norm = 0;
			for (let m = 0; m < count; m += 1) norm += r[m] * r[m];
		}
		const target = tolerance ** 2 * norm0, most = options.maxIterations;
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
			while (iterations < most) {
				let dq = 0;
				for (let m = 0; m < count; m += 1) {
					const dm = d[m], qm = dg[m] * dm - kw[m] * d[west[m]] - ke[m] * d[east[m]] - ks[m] * d[south[m]] - kn[m] * d[north[m]];
					q[m] = qm; dq += dm * qm;
				}
				if (ringed) dq += ringTimes(d, q, 1, count);
				if (swept > 0) {
					let turning = 0;
					for (let e = 0; e < swept; e += 1) turning += sweptBy[e] * d[sweptSlot[e]];
					turning *= pull;
					for (let e = 0; e < swept; e += 1) { const m = sweptSlot[e], more = sweptBy[e] * turning; q[m] += more; dq += d[m] * more; }
				}
				if (bagged || blocksAround) dq += several ? bagsTimes(d, q, 1) : bagTimes(d, q, 1);
				if (blocked && !blocksAround) dq += solidsTimes(d, q, 1, count);
				if (gasEdges > 0) {
					bDot.fill(0, 0, bMany + 1);
					for (let e = 0; e < gasEdges; e += 1) bDot[eBody[e]] += eK[e] * d[eSlot[e]];
					for (let e = 0; e < gasEdges; e += 1) { const m = eSlot[e]; if (m < count) { const less = (eK[e] * bDot[eBody[e]]) / bDiag[eBody[e]]; q[m] -= less; dq -= d[m] * less; } }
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
		for (let m = 0; m < own; m += 1) p[list[m]] = x[m];
		if (both) { const pOut = outer.cells.p; for (let m = own; m < outerEnd; m += 1) pOut[list[m] - base] = x[m]; }
		if (several) {
			for (let m = outerEnd; m < count; m += 1) { const place = list[m], set = (place - (place % (N * N))) / (N * N); sets[set].cells.p[place % (N * N)] = x[m]; }
			if (hold.count > 0) placesPush(x);
		}
		if (swept > 0) {
			let turning = 0;
			for (let e = 0; e < swept; e += 1) turning += sweptBy[e] * x[sweptSlot[e]];
			wheel.lift = pull * turning;
		} else wheel.lift = 0;
		if (gasEdges > 0 || (solids.among && blocked)) {
			// Each sealed body's pressure, from its row with the cells' pressures.
			const state = bodies.state, pressure = bodies.pressure;
			bDot.fill(0, 0, bMany + 1);
			for (let e = 0; e < gasEdges; e += 1) bDot[eBody[e]] += eK[e] * x[eSlot[e]];
			const turned = wheel.on && bodies.turning ? wheel.ahead + wheel.lift : 0, bSwept = bodies.swept;
			for (let body = 1; body <= bMany; body += 1) if (state[body] === 0) pressure[body] = (turned !== 0 ? bRow[body] + bDot[body] - bSwept[body] * turned : bRow[body] + bDot[body]) / bDiag[body];
			// (Record 87: less what the blocks sweep out of a body at the speeds this pressure gives them.)
			if (solids.among && blocked) {
				const S = solids, dof = 3 * S.count, { sweptFrom, sweptSlot: at, sweptX, sweptY, sweptT, dot, got, give, ahead: before, amongOf, amongSwept: sw } = S;
				for (let q = 0; q < S.count; q += 1) { let fx = 0, fy = 0, ft = 0; for (let e = sweptFrom[q], end = sweptFrom[q + 1]; e < end; e += 1) { const xm = x[at[e]]; fx += sweptX[e] * xm; fy += sweptY[e] * xm; ft += sweptT[e] * xm; } dot[3 * q] = fx; dot[3 * q + 1] = fy; dot[3 * q + 2] = ft; }
				amongGather(x, true, dot);
				for (let k = 0; k < dof; k += 1) { let sum = before[k]; for (let q = 0, line = k * dof; q < dof; q += 1) sum += give[line + q] * dot[q]; got[k] = sum; }
				for (let a = 0; a < S.amongMany; a += 1) { const body = amongOf[a]; let sum = 0; for (let k = 0, from = a * MOST_DOF; k < dof; k += 1) sum += sw[from + k] * got[k]; pressure[body] = (bRow[body] + bDot[body] - sum) / bDiag[body]; }
			}
		}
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
		// (So have blocks: `solidsFollow` reckons what they sweep now beyond what the right-hand side has.)
		// (Record 86: the blocks lift the cells of their own liquid, which beside a bag is the liquid around.)
		const blocked = solids.on && solids.stiff && !(bag.on && inHand === 0), lifted = solids.lifted;
		if (blocked) solidsFollow();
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
				if (ring.on && (i === 0 || i === N - 1)) squeeze -= ringHeld(i, j);
				if (lift !== 0) squeeze += sweep[c] * lift;
				if (blocked) squeeze += lifted[c];
				if (squeeze < -0.5) { held[c] = 1; changed += 1; }
			}
		}
		return changed;
	}

	/**
	 * Gas as bodies with a pressure (records 42 to 45). Without `options.atmosphere` the cells that hold no liquid
	 * are nothing: their pressure is zero, and air is wherever the liquid is not. With it, every connected body of
	 * such cells holds an amount of gas and has one pressure. (Sound crosses the box in 0.6 ms, a step lasts 4 to
	 * 8 ms: within a step a body's pressure is even.) The amount is the pressure times the area the gas takes
	 * (pascal times square metres, at the box's own temperature): a body's area follows from its amount, its
	 * temperature and its pressure.
	 *   `markBodies` finds the bodies at every step and says what each holds: a body goes on with what the bodies
	 * held from whose cells it is made (shared out by the areas where one has come apart), a body that touches the
	 * box's upper wall is the air outside unless the box is `sealed` (pressure `atmosphere`, as much air as it
	 * takes), and a gap that opens where no gas was holds none: its cells are solved as liquid, so the liquid
	 * closes it. A liquid can therefore pull (as with `tension`): it leaves a wall only where gas can get behind it,
	 * which under the upper wall of a box that is not sealed the air outside always can (`lets`).
	 *   `askBodies` gives each sealed body its row of the pressure system. A body's pressure is the unknown: one per
	 * body, tied to every liquid cell along it by the face between them. As the liquid flows away from the body the
	 * body grows and its pressure falls by what a gas at that pressure gives (area per pascal: the amount over the
	 * pressure squared), within the step. The area a body has (its cells less the liquid in them, and what the liquid
	 * cells along it leave empty) is counted from the particles and does not follow the flow exactly: the pressure is
	 * brought to what the amount gives at that area within `gasSeconds`, not at once, or every cell that changes sides
	 * would be a blow. `solve` takes the rows out of the system (each gives its body's pressure from the cells'), and
	 * `pushBodies` gives the faces along a body the pressure the cells' own loop took for zero.
	 *   Pressures are counted from `atmosphere`: the air outside is at zero, as the open air has always been here.
	 *   Particles carry the gas (record 43). A body that the liquid has closed over, a bubble smaller than a cell,
	 * goes on as particles of air in the liquid (`shedBody`): the air of record 37, one particle for what fills a
	 * particle's area at the atmosphere's pressure. They take room in the liquid as every particle does, rise through
	 * it, and where one comes into a sealed body the body takes what it holds; the air outside takes the particle
	 * (`settleGas`, at the start of a step). What is left over when a body is counted out in whole particles waits in
	 * `crumbs` for the next. Within a sealed body the gas is held by its puffs: a few large particles spread over the
	 * body, each with an equal share of what it holds (`spreadPuffs`). So all the gas of a box is with particles: the
	 * puffs of its bodies and the air in its liquid, and a sealed box keeps the sum.
	 *   Pipes and the wheel (record 44). An inlet draws the gas of the body its cell lies in: of the air outside as much
	 * as the pump asks, of a sealed body what the pump's volume holds at the body's pressure, and no more than the body
	 * has (`drawFromBody`); it goes through the pipe as air and comes out as particles of air. A pump meets the pressure
	 * at its outlets, less that at its inlets: its flow thins out over the last quarter of what it pushes against
	 * (`pumpsAgainstGas`), so it cannot fill a sealed box beyond that. A body's pressure pushes on the wheel's paddles
	 * as the liquid's does, and the wheel's turning makes room in a body or takes it (`wheelAmongBodies`).
	 * The air between two paddles that the water closes in is a sealed body, in an open box too: the hub over a cell is
	 * no lid. What a cell leaves empty is counted of the part of it that the wall and the wheel leave open. And a sealed
	 * box starts with the air that the liquid and the wheel leave of the box, at the atmosphere's pressure (`askBodies`).
	 *   Vapour (record 45): with an atmosphere a liquid boils into the gas of a body, and turns back out of it: see `steam`.
	 *   Temperature (record 46): a gas pushes with its amount times its temperature over the box's own: see `warmGas`.
	 */
	const MOST_BODIES = 48, BODY_ROW = MOST_BODIES + 1, MOST_PUFFS = 256, PUFF_SPEED = 0.5, CRUMBS_MOST = 8;
	const perBody = () => new Float64Array(BODY_ROW), perEdge = (Type) => new Type(4 * N * N), perPuff = () => new Float64Array(MOST_PUFFS);
	const bodies = {
		started: false, count: 0, countWas: 0, edges: 0, lost: 0, joined: 0, moved: 0, shed: 0, taken: 0, drawn: 0, blown: 0, bubbles: 0, crumbs: 0, turn: 0, air: 0, closed: 0, steps: 0, sealedSum: 0, sealedMost: 0, turning: false, first: false,
		/** (Record 87.) By body: how many of its cells a block covers a part of. And what blocks have pressed out of bodies with no room left, as area at the atmosphere's pressure. */
		cut: new Int32Array(MOST_BODIES + 1), pressed: 0,
		/** By cell (record 49): the air an outlet has gathered there for a bubble, until the bubble takes it (Pa m^2), and its warmth (Pa m^2 K). See `giveAir`. */
		airAt: new Float64Array(N * N), airWarmAt: new Float64Array(N * N),
		/** By body: what the wheel sweeps out of its cells for a unit of speed (`wheelAmongBodies`). By pipe: the pressures its ports meet, and the share of its flow that is left against them. */
		swept: new Float64Array(MOST_BODIES + 1), pipeIn: new Float64Array(MOST_PIPES), pipeOut: new Float64Array(MOST_PIPES), pipeIns: new Float64Array(MOST_PIPES), pipeOuts: new Float64Array(MOST_PIPES), pipeLets: new Float64Array(MOST_PIPES).fill(1),
		label: new Int16Array(N * N), was: new Int16Array(N * N), stack: new Int32Array(N * N),
		/** By cell: under the box's upper wall. Where the box is not sealed the air outside gets behind the liquid there. */
		lets: new Uint8Array(N * N),
		/** By body (from 1): 0 sealed, 1 the air outside, 2 a gap without gas (its cells are solved as liquid). */
		state: new Uint8Array(BODY_ROW), stateWas: new Uint8Array(BODY_ROW),
		amount: perBody(), amountWas: perBody(), pressure: perBody(), pressureWas: perBody(),
		/** By body: its gas's warmth, the kelvins it is over the box's own temperature summed over its amount (Pa m^2 K). Record 46: see `warmGas`. */
		warmth: perBody(), warmthWas: perBody(), liquidSum: perBody(), liquidFaces: perBody(), inDisc: perBody(),
		/** By body (record 50): the length of the box's own wall along its cells, in cell sides; and whether a point that cools reaches it. */
		walled: perBody(), cooled: new Uint8Array(BODY_ROW), mistOf: perBody(),
		area: perBody(), cellsIn: new Int32Array(BODY_ROW), touches: new Uint8Array(BODY_ROW), geometric: perBody(), target: perBody(),
		overlap: new Float64Array(BODY_ROW * BODY_ROW), given: perBody(),
		sumK: perBody(), away: perBody(), slack: perBody(), diag: perBody(), row: perBody(), dot: perBody(), fromOutside: perBody(), sealedArea: perBody(),
		edgeCell: perEdge(Int32Array), edgeSlot: perEdge(Int32Array), edgeBody: perEdge(Int16Array), edgeK: perEdge(Float64Array), edgeFace: perEdge(Int32Array), edgeTurn: perEdge(Int8Array)
	};
	/** The puffs: `n` large particles that hold the gas of the sealed bodies (see `spreadPuffs`). */
	const puffs = {
		n: 0, x: perPuff(), y: perPuff(), amount: perPuff(), body: new Int16Array(MOST_PUFFS), next: new Int16Array(MOST_PUFFS),
		sumX: perPuff(), sumY: perPuff(), weight: perPuff(), near: new Int32Array(MOST_PUFFS), nearBy: perPuff(),
		first: new Int16Array(BODY_ROW), many: new Int16Array(BODY_ROW), farCell: new Int32Array(BODY_ROW), farBy: perBody(), midX: perBody(), midY: perBody()
	};
	/**
	 * Vapour as gas (record 45). With an atmosphere a liquid that boils does not become a particle of vapour (record
	 * 40): what the particle was is part of a body's gas from there on, `gasParticle` particles' areas of it at the
	 * atmosphere's pressure, and the particle is gone.
	 *   A liquid that holds heat beyond its boiling point, with a body of gas in its cell or beside it, gives that heat
	 * up as vapour into the body at once, a part of a particle at a time (`exchangeHeat`; the liquid that the vapour
	 * was is owed by `dew`, and a particle goes when a whole one is owed). So a bubble at a point of heat grows
	 * steadily, hot liquid steams at its surface, and a sealed body whose vapour turns back under the wall above is
	 * filled again from the liquid under it: its pressure does not fall far below what the liquid's heat holds up.
	 * With liquid all around, a particle is gas when it has all of its latent heat (as in record 40).
	 *   That vapour waits at the cell where it boiled (`waits`), for a step: then it is part of the body in that cell or
	 * beside it. Where liquid lies over the cell and no body beside it, the cell is made the first cell of a bubble
	 * (`openSeeds`) until the vapour has pushed the liquid out of it. A body that has just been given vapour holds more
	 * than fills it: it grows as fast as `askBodies` lets a body grow (half of what it would take in `gasSeconds`, and
	 * with vapour in the box no faster than STEAM_SPEED along its edge). Vapour that boils within SEED_APART cells of a
	 * cell where some waits, waits there too: bubbles start at a few places.
	 *   Each sealed body knows how much of what it holds is which liquid's vapour (`of`); the air outside, all of it
	 * together, knows the vapour that has come to it (`outside`). Vapour turns back into liquid
	 *   - on liquid that is cooler than its boiling point, along the body: every second STEAM_SINKS times what would
	 *     bring that liquid's cell to that point, by the vapour's share of the body's gas. The liquid gets the heat
	 *     (`warms`, which `exchangeHeat` hands to the cell's particles);
	 *   - under the wall above, against gravity: every second what lies within STEAM_LID metres of that wall. The heat
	 *     leaves the box (`heat.lost`), and the liquid falls from there as drops. (The wall above of an open box lets
	 *     the air through, not the vapour: an open box keeps its liquids as well.)
	 * No faster, though, than the body can follow: a sealed body is never left with less than STEAM_THIN of what fills it
	 * at its pressure (a bubble whose vapour is gone at once is a hole that the liquid falls into). A body that holds
	 * nothing at all any more is a gap without gas (`markBodies`).
	 * What has turned back is a particle of the liquid again, at its boiling point, when it is a whole one (`dew` in
	 * the liquid, `drops` under the wall above). So the box keeps its liquids: for each, its particles and what is
	 * vapour, waits to be, or waits to be liquid again add up to what there was.
	 *   Vapour too small for a body, a bubble the liquid has closed over, goes on as wisps (`shedSteam`): particles
	 * like those of air (record 43), one for what fills a particle's area at the atmosphere's pressure, the
	 * `gasParticle`-th part of a particle of the liquid. A wisp rises, and is a body's vapour again where it comes
	 * into one (`settleGas`); in liquid cool enough to take its heat it turns back (`exchangeHeat`).
	 *   The boiling point follows the pressure of the box's gas (`liftBoiling`, `heat.lift`): by Clausius and Clapeyron
	 * with water's own latent heat, 100 degrees at the atmosphere's pressure, 121 at twice that. One number for the box,
	 * and the atmosphere's while a body reaches the air outside. So a sealed box that boils comes to rest: its pressure
	 * rises until the wall above turns back what boils, or until the liquid at the point of heat no longer reaches the
	 * boiling point (HOTTEST, at 4.7 atmospheres).
	 *   A particle's worth of vapour is `gasParticle` particles' areas at the atmosphere's pressure and at STEAM_BOILS, the
	 * temperature water boils at there: 142 times the water it was, as steam is 1700 times in three dimensions. At the
	 * box's own temperature it is that much less (record 46: a gas has a temperature, see `warmGas`). It comes into a body
	 * at the boiling point.
	 */
	/**
	 * How much of its latent heat a particle may lack when it turns to gas (K): the liquid around it gives that. (With a
	 * boiling point that fell with the height, as a first version had it, a liquid at rest passed a little heat upwards at
	 * every update, also from the particle its point of heat had just filled: syrup never boiled. With one boiling point
	 * for the box it boils without this as well; it is kept against a particle that is one rounding short at every update.)
	 */
	const STEAM_SHORT = 0.5;
	const VENT_SECONDS = 0.5;
	const STEAM_SINKS = 10, STEAM_LID = 0.3, STEAM_AT_MOST = 0.5, STEAM_THIN = 0.5, STEAM_SPEED = 0.5, SEED_APART = 2, SEED_FULL = 1.25, WAITS_MOST = 32;
	/** Clausius and Clapeyron for water: its latent heat times its molar mass over the gas constant (K), and its boiling point at the atmosphere's pressure (K). */
	const STEAM_CURVE = 4893, STEAM_BOILS = 373.15;
	/** The pressure at which the liquids boil where the table says (Pa): the chosen atmosphere's, or with `lowBoil` the real one's. */
	const REAL_AIR = 101325;
	const boilsAt = () => (options.lowBoil ? REAL_AIR : options.atmosphere);
	const steam = {
		any: false, seeds: 0, lids: 0, waiting: 0, formed: 0, dripped: 0, folded: 0, sunk: 0, lidded: 0, fogged: 0, risen: 0, shed: 0, taken: 0, upI: 0, upJ: 1,
		/** By body and kind (the liquid's): the vapour among what the body holds (Pa m^2). And of the step before. */
		of: new Float64Array(BODY_ROW * MOST_KINDS), was: new Float64Array(BODY_ROW * MOST_KINDS), holds: perBody(),
		/** By kind: the vapour in the air outside. */
		outside: new Float64Array(MOST_KINDS),
		/** Vapour that waits where it boiled: by kind and cell, by cell, the cells that hold some, and by body one of its cells that does (plus one). */
		waits: new Float64Array(MOST_KINDS * N * N), waitsAt: new Float64Array(N * N), seedCell: new Int32Array(N * N), seeded: new Uint8Array(N * N), nucleus: new Uint8Array(N * N), seedOf: new Int32Array(BODY_ROW),
		/** By kind: what has turned back and is no whole particle yet, in the liquid (and the cell where it last did) and under the wall above. */
		dew: new Float64Array(MOST_KINDS), dewAt: new Int32Array(MOST_KINDS), drops: new Float64Array(MOST_KINDS),
		/** By cell: the heat the liquid there has been given by vapour that turned back on it, in kelvin of one particle. */
		warms: new Float64Array(N * N),
		/** The cells of bodies that lie under the wall above, and how many each body has. */
		lidCell: new Int32Array(N * N), ceiling: new Int32Array(BODY_ROW),
		/** The liquid cells along bodies that hold vapour: the cell, the body, and the heat the cell takes in this step. */
		wetCell: perEdge(Int32Array), wetBody: perEdge(Int16Array), wetCool: perEdge(Float64Array), sinks: perBody(), spare: perBody(), wetAt: new Int32Array(BODY_ROW),
		/** By body: how many faces it has along liquid. */
		edgesOf: new Int32Array(BODY_ROW)
	};
	/** A particle's worth of vapour (Pa m^2 at the box's own temperature), and the latent heat that goes with one Pa m^2 of the vapour of kind `k` (kelvin of one particle). */
	const steamWhole = () => (options.gasParticle * options.atmosphere * AREA * (options.ambient + 273.15)) / STEAM_BOILS;
	const steamHeat = (k) => (byKind.fullAt[k] - byKind.boilAt[k]) / steamWhole();
	/**
	 * For `exchangeHeat`, with an atmosphere: by how many kelvin the boiling point lies over the boiling point at the
	 * atmosphere's pressure. By the pressure of the box's gas: all that its sealed bodies hold over all the room they
	 * have, or the atmosphere's while a body reaches the air outside (or the box has no gas). One number for the box:
	 * its bodies stand within a liquid column's weight of each other (a kilopascal or two, a few tenths of a kelvin).
	 * (What a body holds: its amount at its temperature, record 46.)
	 * (Never taken for less than a twentieth of the atmosphere's.)
	 *   Not by the pressure the solve left in each cell, as a first version had it. That pressure is what moves the
	 * liquid in one step: where a bubble closes or a splash lands it falls far below the gas's for a step or two, the
	 * boiling point there fell by tens of kelvin with it, and all the liquid around turned to vapour at once (a sealed
	 * round box at 100 K/s: 69 particles in one update, bodies read at a twentieth of the atmosphere while they held ten
	 * times what filled them, a particle at 61 m/s, and no way back, since the reading of a body that holds so much
	 * rises only by a part of itself in each step).
	 */
	function liftBoiling() {
		const { state, amount, warmth, geometric } = bodies, atmosphere = options.atmosphere, perK = 1 / (options.ambient + 273.15);
		let holds = 0, space = 0, open = false;
		if (bodies.started) for (let b = 1; b <= bodies.count; b += 1) {
			if (state[b] === 1) { open = true; break; }
			if (state[b] === 0) { holds += amount[b] + warmth[b] * perK; space += geometric[b]; }
		}
		const ratio = open || !(space > 0) ? 1 : holds / (atmosphere * space);
		// (Record 66, `lowBoil`: by the pressure itself, not by its share of the atmosphere chosen.)
		const over = options.lowBoil ? (atmosphere * ratio) / REAL_AIR : ratio, least = options.lowBoil ? 0.01 : 0.05;
		const x = (STEAM_BOILS / STEAM_CURVE) * Math.log(over > least ? over : least);
		heat.lift.fill((STEAM_BOILS * x) / (1 - x));
		heat.gauge = (ratio - 1) * atmosphere;
	}
	/** The body of gas in the cell `c` or in a cell beside it: a sealed one first, then the air outside. None: 0. */
	function bodyBeside(c) {
		if (!bodies.started) return 0;
		const { label, state } = bodies;
		const here = label[c];
		if (here > 0 && state[here] !== 2) return here;
		const i = c % N, j = (c - i) / N;
		let other = 0;
		for (let turn = 0; turn < 4; turn += 1) {
			if (turn === 0 ? i === 0 : turn === 1 ? i === N - 1 : turn === 2 ? j === 0 : j === N - 1) continue;
			const o = label[turn === 0 ? c - 1 : turn === 1 ? c + 1 : turn === 2 ? c - N : c + N];
			if (o > 0 && state[o] === 0) return o;
			if (o > 0 && state[o] === 1) other = o;
		}
		return other;
	}
	/** A particle of the liquid `k` has boiled in the cell `c`: its vapour waits there, or where vapour waits already within SEED_APART cells. */
	function seedSteam(k, c) {
		const whole = steamWhole(), { seedCell, waitsAt } = steam;
		let at = c;
		if (!(waitsAt[c] > 0)) {
			const i = c % N, j = (c - i) / N;
			for (let e = 0; e < steam.seeds; e += 1) {
				const o = seedCell[e], oi = o % N, oj = (o - oi) / N;
				if (waitsAt[o] > 0 && oi - i <= SEED_APART && i - oi <= SEED_APART && oj - j <= SEED_APART && j - oj <= SEED_APART) { at = o; break; }
			}
		}
		steam.waits[k * N * N + at] += whole; waitsAt[at] += whole; steam.waiting += whole; steam.any = true;
		if (!steam.seeded[at]) { steam.seeded[at] = 1; seedCell[steam.seeds] = at; steam.seeds += 1; }
	}
	/**
	 * Before the bodies are marked: a cell where vapour waits under liquid, with no body of the step before in it or
	 * beside it, is the first cell of a bubble, and stays that until the bubble's vapour has pushed the liquid out of
	 * it (`nucleus`). (Not a cell that liquid is crowding into: a cell that is taken for gas holds its liquid without
	 * pressure, and under a bubble that closes it would take in all that comes. And the cells that are neither are
	 * forgotten.)
	 */
	function openSeeds() {
		const { fluid, fill } = cells, inside = wall.inside, { was, amountWas, stateWas } = bodies, { seedCell, seeded, nucleus, waitsAt } = steam;
		let kept = 0;
		for (let e = 0; e < steam.seeds; e += 1) {
			// (Record 49: or the air of an outlet, for a bubble.)
			const c = seedCell[e], fresh = waitsAt[c] > 0 || bodies.airAt[c] > 0, opening = nucleus[c] === 1 && was[c] > 0 && stateWas[was[c]] === 0 && amountWas[was[c]] > 0;
			if (!fresh && !opening) { seeded[c] = 0; nucleus[c] = 0; continue; }
			seedCell[kept] = c; kept += 1;
			nucleus[c] = 0;
			if (!fluid[c] || !inside[c] || fill[c] > SEED_FULL) continue;
			if (!opening) {
				const i = c % N, j = (c - i) / N;
				if (was[c] > 0 || (i > 0 && was[c - 1] > 0) || (i < N - 1 && was[c + 1] > 0) || (j > 0 && was[c - N] > 0) || (j < N - 1 && was[c + N] > 0)) continue;
			}
			fluid[c] = 0; nucleus[c] = 1;
		}
		steam.seeds = kept;
	}
	/** The body `b` is made of the sealed body `a` of the step before, by the share `part` of it: so of its vapour. */
	function shareSteam(b, a, part) {
		const { of, was } = steam;
		for (let k = 0; k < kinds.length; k += 1) { const q = was[a * MOST_KINDS + k]; if (q > 0) of[b * MOST_KINDS + k] += q * part; }
	}
	/** The body `b` is the air outside now: the vapour of the sealed bodies it is made of is the air outside's. */
	function freeSteam(b) {
		const { overlap, given, stateWas } = bodies, { was, outside } = steam;
		for (let a = 1; a <= bodies.countWas; a += 1) {
			const part = overlap[b * BODY_ROW + a];
			if (!(part > 0) || stateWas[a] !== 0) continue;
			for (let k = 0; k < kinds.length; k += 1) { const q = was[a * MOST_KINDS + k]; if (q > 0) outside[k] += q * (part / given[a]); }
		}
	}
	/**
	 * The liquid has closed over the body `a` of the step before: its vapour goes on as wisps in that liquid, one for
	 * every particle's area of vapour at the atmosphere's pressure, where the body's cells were. What is left over, less
	 * than a wisp of each liquid's, turns back into the liquid there at once. Returns how much of what the body held
	 * was vapour (Pa m^2).
	 */
	function shedSteam(a) {
		const s = particles, was = bodies.was, { dew, dewAt, warms } = steam, quantum = options.atmosphere * AREA;
		const low = 0.5 * SPACING, high = SIZE - 0.5 * SPACING, rim = RADIUS - 0.5 * SPACING;
		let sum = 0, heatOf = 0, cellsOf = 0, at = 0;
		for (let c = 0; c < N * N; c += 1) if (was[c] === a) { cellsOf += 1; at = c; }
		const warm = bodies.amountWas[a] > 0 ? bodies.warmthWas[a] / bodies.amountWas[a] : 0;
		for (let k = 0; k < kinds.length; k += 1) {
			const q = steam.was[a * MOST_KINDS + k];
			if (!(q > 0)) continue;
			sum += q;
			// (Room is kept for what the pipes let out in a step.)
			const most = Math.floor(q / quantum + 1e-9), free = CAPACITY - s.n - bound.n - LET_OUT, many = cellsOf === 0 ? 0 : most < free ? most : free > 0 ? free : 0;
			let placed = 0;
			if (many > 0) {
				const wisp = kindOf(LIQUIDS[kinds[k].name].wisp);
				while (placed < many) {
					for (let c = 0; c < N * N && placed < many; c += 1) {
						if (was[c] !== a) continue;
						const turn = (bodies.turn += 1), i = c % N, j = (c - i) / N;
						let sx = (i + ((0.5 + turn * 0.7548776662466927) % 1)) * H, sy = (j + ((0.5 + turn * 0.5698402909980532) % 1)) * H;
						if (wall.round) { const dx = sx - CENTRE, dy = sy - CENTRE, far = Math.hypot(dx, dy); if (far > rim) { sx = CENTRE + (dx * rim) / far; sy = CENTRE + (dy * rim) / far; } }
						else { sx = Math.min(high, Math.max(low, sx)); sy = Math.min(high, Math.max(low, sy)); }
						const p = s.n;
						s.x[p] = sx; s.y[p] = sy;
						sample(U.value, N + 1, N, 0, 0.5, sx, sy); s.vx[p] = out[0];
						sample(V.value, N, N + 1, 0.5, 0, sx, sy); s.vy[p] = out[0];
						s.cux[p] = 0; s.cuy[p] = 0; s.cvx[p] = 0; s.cvy[p] = 0;
						s.kind[p] = wisp; s.density[p] = kinds[wisp].density; s.viscosity[p] = kinds[wisp].viscosity; s.warmth[p] = warm;
						bare(s, p);
						s.n = p + 1; placed += 1;
					}
				}
				exchanges += 1; steam.shed += placed;
			}
			const rest = q - placed * quantum;
			if (rest > 0) { dew[k] += rest; dewAt[k] = at; heatOf += rest * steamHeat(k); steam.folded += rest; }
		}
		if (heatOf > 0 && cellsOf > 0) { const each = heatOf / cellsOf; for (let c = 0; c < N * N; c += 1) if (was[c] === a) warms[c] += each; }
		return sum;
	}
	/** For `askBodies`: how much vapour each body holds (a body that is the air outside: what the air outside holds). */
	function countSteam() {
		const { of, holds, outside } = steam, state = bodies.state;
		let out = 0;
		for (let k = 0; k < kinds.length; k += 1) out += outside[k];
		for (let b = 1; b <= bodies.count; b += 1) {
			if (state[b] === 1) { holds[b] = out; continue; }
			let sum = 0;
			if (state[b] === 0) for (let k = 0; k < kinds.length; k += 1) sum += of[b * MOST_KINDS + k];
			holds[b] = sum;
		}
		return out;
	}
	/** Puts a particle of the liquid `k`, at its boiling point, into the cell `c`: `under` the wall above, half a spacing from it and at rest, or anywhere in the cell, moving as the liquid there does. */
	function addLiquid(k, c, under) {
		const s = particles;
		if (s.n + bound.n >= CAPACITY - LET_OUT) return false;
		const turn = (bodies.turn += 1), i = c % N, j = (c - i) / N, low = 0.5 * SPACING, high = SIZE - 0.5 * SPACING, rim = RADIUS - 0.5 * SPACING;
		let sx = (i + ((0.5 + turn * 0.7548776662466927) % 1)) * H, sy = (j + ((0.5 + turn * 0.5698402909980532) % 1)) * H;
		if (under) {
			if (steam.upJ !== 0) sy = steam.upJ > 0 ? (j + 1) * H - low : j * H + low;
			else sx = steam.upI > 0 ? (i + 1) * H - low : i * H + low;
		}
		if (wall.round) { const dx = sx - CENTRE, dy = sy - CENTRE, far = Math.hypot(dx, dy); if (far > rim) { sx = CENTRE + (dx * rim) / far; sy = CENTRE + (dy * rim) / far; } }
		else { sx = Math.min(high, Math.max(low, sx)); sy = Math.min(high, Math.max(low, sy)); }
		const p = s.n;
		s.x[p] = sx; s.y[p] = sy;
		if (under) { s.vx[p] = 0; s.vy[p] = 0; }
		else { sample(U.value, N + 1, N, 0, 0.5, sx, sy); s.vx[p] = out[0]; sample(V.value, N, N + 1, 0.5, 0, sx, sy); s.vy[p] = out[0]; }
		s.cux[p] = 0; s.cuy[p] = 0; s.cvx[p] = 0; s.cvy[p] = 0;
		s.kind[p] = k; s.viscosity[p] = kinds[k].viscosity; s.warmth[p] = byKind.boilAt[k] + heat.lift[c];
		s.density[p] = byKind.density[k] * (1 - byKind.expansion[k] * s.warmth[p]);
		bare(s, p);
		s.n = p + 1; exchanges += 1;
		return true;
	}
	/**
	 * The vapour's step, in `askBodies` when the liquid cells along the bodies are known (`wets` of them lie along
	 * bodies that hold vapour) and before the bodies ask for their pressures: vapour turns back on cooler liquid and
	 * under the wall above, the vapour that waits comes into its bodies, and what has turned back is liquid again.
	 */
	function exchangeSteam(dt, wets, outHolds) {
		const { label, state, amount, warmth, pressure, area, slack } = bodies, count = bodies.count, atmosphere = options.atmosphere, perK = 1 / (options.ambient + 273.15);
		const { of, outside, holds, sinks, spare, wetCell, wetBody, wetCool, wetAt, warms, dew, dewAt, drops, ceiling, waits, waitsAt, seedCell, lidCell } = steam;
		const many = kinds.length, whole = steamWhole(), sum = heat.sum, room = heat.room, lift = heat.lift, boilAt = byKind.boilAt;
		// (The coolest boiling point among the liquids that boil: liquid under it takes a vapour's heat.)
		let boilLow = Infinity;
		for (let k = 0; k < many; k += 1) if (boilAt[k] < boilLow) boilLow = boilAt[k];
		// The air outside: its area, the cells it has under the wall above, and the vapour's share of it.
		let outArea = 0, outCeiling = 0;
		for (let b = 1; b <= count; b += 1) if (state[b] === 1) { outArea += area[b] + slack[b]; outCeiling += ceiling[b]; }
		const outShare = outArea > 0 ? Math.min(1, outHolds / (atmosphere * outArea)) : 0;
		// How much of each sealed body's gas may turn back in this step: what it holds beyond STEAM_THIN of what fills it.
		for (let b = 1; b <= count; b += 1) {
			if (state[b] !== 0 || !(holds[b] > 0)) { spare[b] = 0; continue; }
			const has = area[b] + slack[b], least = STEAM_THIN * (has > 0 ? has : 0) * Math.max(0.05 * atmosphere, atmosphere + pressure[b]);
			// (Record 46: `least` is what the body pushes with, its amount at its temperature; `spare` is an amount.)
			const pushes = amount[b] + warmth[b] * perK;
			spare[b] = pushes > least ? (pushes - least) * (amount[b] / pushes) : 0;
		}
		// On cooler liquid: what each cell along a body takes in this step, and by body the sum.
		let sinkOut = 0, outAt = -1;
		if (wets > 0 && boilLow < Infinity) {
			sinks.fill(0, 0, count + 1);
			for (let e = 0; e < wets; e += 1) {
				const c = wetCell[e], b = wetBody[e], can = room[c] > 0 ? (boilLow + lift[c] - sum[c]) * room[c] - warms[c] : 0;
				if (!(can > 0)) { wetCool[e] = 0; continue; }
				const sealed = state[b] === 0, share = sealed ? (amount[b] > 0 ? holds[b] / amount[b] : 0) : outShare;
				const takes = STEAM_SINKS * dt * can * (share < 1 ? share : 1);
				wetCool[e] = takes;
				if (sealed) { sinks[b] += takes; wetAt[b] = c; } else { sinkOut += takes; outAt = c; }
			}
			// No more than STEAM_AT_MOST of a body's vapour in a step: `sinks` becomes the share of what the cells asked for that they get.
			for (let b = 1; b <= count; b += 1) {
				if (state[b] !== 0 || !(sinks[b] > 0)) continue;
				let has = 0;
				for (let k = 0; k < many; k += 1) { const q = of[b * MOST_KINDS + k]; if (q > 0) has += q * steamHeat(k); }
				// (No more than STEAM_AT_MOST of its vapour, and no more than the body may lose.)
				let most = STEAM_AT_MOST * has;
				if (holds[b] > 0 && most * holds[b] > has * spare[b]) most = (has * spare[b]) / holds[b];
				const get = sinks[b] > most ? most / sinks[b] : 1, heatOf = get * sinks[b];
				sinks[b] = get;
				if (!(has > 0) || !(heatOf > 0)) continue;
				let taken = 0;
				for (let k = 0; k < many; k += 1) {
					const q = of[b * MOST_KINDS + k];
					if (!(q > 0)) continue;
					const take = q * (heatOf / has);
					of[b * MOST_KINDS + k] = q - take; amount[b] -= take; dew[k] += take; dewAt[k] = wetAt[b]; steam.sunk += take; taken += take;
				}
				spare[b] -= taken; holds[b] -= taken;
				if (amount[b] < 0) amount[b] = 0;
				// (Record 46: what goes, goes at the body's temperature.)
				if (warmth[b] !== 0 && taken > 0) warmth[b] *= amount[b] / (amount[b] + taken);
			}
			let getOut = 1;
			if (sinkOut > 0) {
				let has = 0;
				for (let k = 0; k < many; k += 1) if (outside[k] > 0) has += outside[k] * steamHeat(k);
				const most = STEAM_AT_MOST * has, heatOf = sinkOut > most ? most : sinkOut;
				getOut = sinkOut > most ? most / sinkOut : 1;
				if (has > 0) for (let k = 0; k < many; k += 1) { const q = outside[k]; if (q > 0) { const take = q * (heatOf / has); outside[k] = q - take; dew[k] += take; dewAt[k] = outAt; steam.sunk += take; } }
			}
			for (let e = 0; e < wets; e += 1) if (wetCool[e] > 0) { const b = wetBody[e]; warms[wetCell[e]] += wetCool[e] * (state[b] === 0 ? sinks[b] : getOut); }
		}
		// Under the wall above: of each sealed body, and of the air outside, what lies within STEAM_LID x dt of that wall.
		for (let b = 1; b <= count; b += 1) {
			if (state[b] !== 0 || ceiling[b] === 0 || !(holds[b] > 0) || !(spare[b] > 0)) continue;
			const has = area[b] + slack[b];
			if (!(has > 0)) continue;
			const share = Math.min(1, (STEAM_LID * dt * ceiling[b] * H) / has, spare[b] / holds[b]), had = amount[b];
			for (let k = 0; k < many; k += 1) { const q = of[b * MOST_KINDS + k]; if (q > 0) { const take = q * share; of[b * MOST_KINDS + k] = q - take; amount[b] -= take; drops[k] += take; heat.lost += take * steamHeat(k); steam.lidded += take; } }
			if (amount[b] < 0) amount[b] = 0;
			if (warmth[b] !== 0 && had > 0) warmth[b] *= amount[b] / had;
		}
		if (options.steamEscapes && !options.sealed) {
			// (Record 66: the vapour in the air outside goes away with it, within VENT_SECONDS, and is liquid no more.)
			const part = 1 - Math.exp(-dt / VENT_SECONDS);
			for (let k = 0; k < many; k += 1) { const q = outside[k]; if (q > 0) { const gone = q * part; outside[k] = q - gone; heat.vented += gone / whole; heat.lost += gone * steamHeat(k); } }
		} else if (outCeiling > 0 && outArea > 0) {
			const share = Math.min(1, (STEAM_LID * dt * outCeiling * H) / outArea);
			for (let k = 0; k < many; k += 1) { const q = outside[k]; if (q > 0) { const take = q * share; outside[k] = q - take; drops[k] += take; heat.lost += take * steamHeat(k); steam.lidded += take; } }
		}
		// (Record 50.) A gas that the box's wall or a point that cools has cooled holds no more vapour than its temperature
		// lets it: a share of its pressure no greater than the pressure at which the liquid boils at that temperature. What
		// is beyond that turns back, within 1 / STEAM_FOGS seconds: as drops under the wall above where the body has one, or
		// into the liquid along it. Its latent heat has left the box. (A bubble that only its liquid has cooled gives its
		// vapour's heat to that liquid, above.)
		let cold = false;
		for (let h = 0; h < heat.count; h += 1) if (heat.power[h] < 0) cold = true;
		if (options.walls > 0 || cold) {
			const cooled = bodies.cooled, walled = bodies.walled, here = 1 - Math.exp(-STEAM_FOGS * dt), kelvin = options.ambient + 273.15;
			cooled.fill(0, 0, count + 1);
			if (cold) for (let h = 0; h < heat.count; h += 1) {
				if (!(heat.power[h] < 0)) continue;
				const hx = heat.x[h], hy = heat.y[h], r = heat.radius[h], r2 = r * r;
				for (let j = Math.max(0, Math.floor((hy - r) * PER_H)), j1 = Math.min(N - 1, Math.floor((hy + r) * PER_H)); j <= j1; j += 1) {
					for (let i = Math.max(0, Math.floor((hx - r) * PER_H)), i1 = Math.min(N - 1, Math.floor((hx + r) * PER_H)); i <= i1; i += 1) {
						const b = label[j * N + i], dx = (i + 0.5) * H - hx, dy = (j + 0.5) * H - hy;
						if (b > 0 && dx * dx + dy * dy <= r2) cooled[b] = 1;
					}
				}
			}
			for (let b = 1; b <= count; b += 1) {
				if (state[b] !== 0 || !(amount[b] > 0) || !(cooled[b] === 1 || (options.walls > 0 && walled[b] > 0))) continue;
				let vapour = 0;
				for (let k = 0; k < many; k += 1) vapour += of[b * MOST_KINDS + k];
				if (!(vapour > 0)) continue;
				const full = Math.max(0.05 * atmosphere, atmosphere + pressure[b]), partial = (full * vapour) / amount[b];
				const most = boilsAt() * Math.exp(STEAM_CURVE * (1 / STEAM_BOILS - 1 / (kelvin + warmth[b] / amount[b])));
				if (!(partial > most)) continue;
				// (No more than leaves the body STEAM_THIN of what fills it, as above.)
				const has = area[b] + slack[b], least = STEAM_THIN * (has > 0 ? has : 0) * full, pushes = amount[b] + warmth[b] * perK, free = pushes > least ? (pushes - least) * (amount[b] / pushes) : 0;
				let take = vapour * (1 - most / partial) * here;
				if (take > free) take = free;
				if (!(take > 0)) continue;
				// (Where the liquid goes: under the wall above, or into a liquid cell along the body.)
				let at = -1;
				if (ceiling[b] === 0) { for (let e = 0; e < wets && at < 0; e += 1) if (wetBody[e] === b) at = wetCell[e]; if (at < 0) continue; }
				const part = take / vapour, had = amount[b];
				for (let k = 0; k < many; k += 1) {
					const q = of[b * MOST_KINDS + k];
					if (!(q > 0)) continue;
					const gone = q * part;
					of[b * MOST_KINDS + k] = q - gone; amount[b] -= gone; heat.lost += gone * steamHeat(k); steam.fogged += gone;
					if (at < 0) drops[k] += gone; else { dew[k] += gone; dewAt[k] = at; }
				}
				if (amount[b] < 0) amount[b] = 0;
				if (warmth[b] !== 0 && had > 0) warmth[b] *= amount[b] / had;
			}
			// (The air outside is at the box's temperature, where the box has one.)
			if (options.walls > 0 && outArea > 0 && outCeiling > 0) {
				let vapour = 0;
				for (let k = 0; k < many; k += 1) vapour += outside[k];
				const partial = vapour / outArea, most = boilsAt() * Math.exp(STEAM_CURVE * (1 / STEAM_BOILS - 1 / kelvin));
				if (vapour > 0 && partial > most) {
					const part = (1 - most / partial) * here;
					for (let k = 0; k < many; k += 1) { const q = outside[k]; if (q > 0) { const gone = q * part; outside[k] = q - gone; drops[k] += gone; heat.lost += gone * steamHeat(k); steam.fogged += gone; } }
				}
			}
		}
		// The vapour that waits: into the body of its cell, or of a cell beside it (a sealed one first).
		for (let e = 0; e < steam.seeds; e += 1) {
			const c = seedCell[e], airHere = bodies.airAt[c];
			if (!(waitsAt[c] > 0) && !(airHere > 0)) continue;
			const b = bodyBeside(c);
			if (!(b > 0) || state[b] === 2) continue;
			const sealed = state[b] === 0;
			// (Record 49: the air an outlet gathered for this bubble. The air outside takes it as it takes a particle of air.)
			if (airHere > 0) { if (sealed) { amount[b] += airHere; warmth[b] += bodies.airWarmAt[c]; bodies.blown += airHere / atmosphere; bodies.bubbles += 1; } else bodies.lost += airHere / atmosphere; bodies.airAt[c] = 0; bodies.airWarmAt[c] = 0; }
			for (let k = 0; k < many; k += 1) {
				const q = waits[k * N * N + c];
				if (!(q > 0)) continue;
				if (sealed) { of[b * MOST_KINDS + k] += q; amount[b] += q; warmth[b] += q * (boilAt[k] + lift[c]); } else outside[k] += q;
				waits[k * N * N + c] = 0;
			}
			steam.waiting -= waitsAt[c]; waitsAt[c] = 0;
		}
		if (steam.waiting < 1e-9 * whole) steam.waiting = 0;
		// What has turned back and is a whole particle's worth: liquid again. In the liquid where it last turned back, and
		// as a drop under the wall above, at one of the cells there in turn.
		for (let k = 0; k < many; k += 1) {
			while (dew[k] >= whole) { if (!addLiquid(k, dewAt[k], false)) break; dew[k] -= whole; steam.formed += 1; }
			while (drops[k] >= whole && steam.lids > 0) {
				// (A cell under the wall above that belongs to a body, the next along a sequence that visits them evenly.)
				let c = -1;
				for (let tries = 0; tries < 8 && c < 0; tries += 1) { const at = lidCell[Math.floor((((bodies.turn += 1) * 0.6180339887498949) % 1) * steam.lids)]; if (label[at] > 0 && state[label[at]] !== 2) c = at; }
				if (c < 0 || !addLiquid(k, c, true)) break;
				drops[k] -= whole; steam.dripped += 1;
			}
			// (Record 50.) With none of its vapour left, what turned back in the liquid and what turned back under the wall above
			// may add up to a particle that neither holds alone, and no more would come to make either whole: it is liquid again,
			// where the last of it turned back in the liquid. (Until then the two wait apart, as they did.)
			if (dew[k] > 0 && drops[k] > 0 && dew[k] + drops[k] >= whole * (1 - 1e-6) && steam.waiting === 0 && !(outside[k] > 1e-9 * whole)) {
				let left = 0;
				for (let b = 1; b <= count; b += 1) if (state[b] === 0) left += of[b * MOST_KINDS + k];
				if (!(left > 1e-9 * whole) && addLiquid(k, dewAt[k], false)) { dew[k] += drops[k] - whole; drops[k] = 0; steam.formed += 1; }
			}
		}
	}
	function markBodies() {
		const { fluid, fill } = cells, { inside, insideOwn, room, uOpen, vOpen } = wall;
		const { label, was, stack, state, stateWas, amount, amountWas, warmth, warmthWas, pressure, pressureWas, area, cellsIn, touches, overlap, given, fromOutside, sealedArea } = bodies;
		const atmosphere = options.atmosphere, cellArea = H * H, perK = 1 / (options.ambient + 273.15);
		// (Record 87: with blocks in the box, which bodies lie along one. `roomOwn`: the cells' room without the blocks.)
		const blocksIn = solids.on && solids.count > 0, roomOwn = wall.roomOwn, cutOf = bodies.cut, thin = SOLID_GAS_ROOM * cellArea;
		if (!bodies.started) for (let c = 0; c < N * N; c += 1) bodies.lets[c] = insideOwn[c] && (c >= (N - 1) * N || !insideOwn[c + N]) ? 1 : 0;
		// (What the step before left: its bodies, what they held and the pressures the solve gave them.)
		was.set(label); stateWas.set(state); amountWas.set(amount); warmthWas.set(warmth); pressureWas.set(pressure); bodies.countWas = bodies.count; bodies.turning = false; bodies.first = !bodies.started;
		// (Record 45: the vapour the bodies held, the cells where vapour waits under liquid, and which way is up.)
		const misty = steam.any, upI = steam.upI, upJ = steam.upJ;
		if (misty) { steam.was.set(steam.of); if (steam.seeds > 0) openSeeds(); steam.lids = 0; }
		label.fill(0);
		let count = 0;
		for (let from = 0; from < N * N; from += 1) {
			if (fluid[from] || !inside[from] || label[from] !== 0) continue;
			// (More bodies than there is room for: the rest are taken for gaps without gas.)
			const mark = count < MOST_BODIES ? count + 1 : -1;
			if (mark > 0) count = mark;
			let top = 0, sum = 0, cellsHere = 0, vent = 0, roof = 0, along = 0, cut = 0;
			stack[top++] = from; label[from] = mark;
			while (top > 0) {
				const c = stack[--top], i = c % N, j = (c - i) / N, empty = room[c] * (1 - fill[c]);
				if (empty > 0) sum += empty * cellArea;
				cellsHere += 1; along += wall.touch[c];
				if (blocksIn && room[c] < roomOwn[c]) cut += 1;
				// (The box's own upper wall: the wheel's hub over a cell is no lid.)
				if (j === N - 1 || !insideOwn[c + N]) vent = 1;
				// (Record 45: the cells under the wall above, against gravity. Vapour turns back there.)
				if (misty) { const ui = i + upI, uj = j + upJ; if (ui < 0 || ui >= N || uj < 0 || uj >= N || !insideOwn[uj * N + ui]) { steam.lidCell[steam.lids] = c; steam.lids += 1; roof += 1; } }
				if (i > 0 && uOpen[j * (N + 1) + i] > 0) { const o = c - 1; if (!fluid[o] && inside[o] && label[o] === 0) { label[o] = mark; stack[top++] = o; } }
				if (i < N - 1 && uOpen[j * (N + 1) + i + 1] > 0) { const o = c + 1; if (!fluid[o] && inside[o] && label[o] === 0) { label[o] = mark; stack[top++] = o; } }
				if (j > 0 && vOpen[j * N + i] > 0) { const o = c - N; if (!fluid[o] && inside[o] && label[o] === 0) { label[o] = mark; stack[top++] = o; } }
				if (j < N - 1 && vOpen[(j + 1) * N + i] > 0) { const o = c + N; if (!fluid[o] && inside[o] && label[o] === 0) { label[o] = mark; stack[top++] = o; } }
			}
			if (mark > 0) { area[mark] = sum; cellsIn[mark] = cellsHere; touches[mark] = vent; steam.ceiling[mark] = roof; bodies.walled[mark] = along; cutOf[mark] = cut; }
		}
		// What each body is made of: the area of its cells that belonged to each body of the step before.
		overlap.fill(0, 0, (count + 1) * BODY_ROW); given.fill(0);
		if (bodies.started) {
			for (let c = 0; c < N * N; c += 1) {
				const b = label[c], a = was[c];
				if (b > 0 && a > 0) { const empty = room[c] * (1 - fill[c]); overlap[b * BODY_ROW + a] += (empty > 0 ? empty : 0) * cellArea + 1e-12; }
			}
			// A small body may have moved by a cell: it is then made of what lay next to its cells.
			for (let b = 1; b <= count; b += 1) {
				let known = 0;
				for (let a = 1; a <= bodies.countWas; a += 1) known += overlap[b * BODY_ROW + a];
				if (known > 0) continue;
				for (let c = 0; c < N * N; c += 1) {
					if (label[c] !== b) continue;
					const i = c % N, j = (c - i) / N, part = area[b] / (4 * cellsIn[b]) + 1e-12;
					if (i > 0 && was[c - 1] > 0) overlap[b * BODY_ROW + was[c - 1]] += part;
					if (i < N - 1 && was[c + 1] > 0) overlap[b * BODY_ROW + was[c + 1]] += part;
					if (j > 0 && was[c - N] > 0) overlap[b * BODY_ROW + was[c - N]] += part;
					if (j < N - 1 && was[c + N] > 0) overlap[b * BODY_ROW + was[c + N]] += part;
				}
			}
			for (let b = 1; b <= count; b += 1) for (let a = 1; a <= bodies.countWas; a += 1) given[a] += overlap[b * BODY_ROW + a];
		}
		if (misty) {
			steam.of.fill(0, 0, (count + 1) * MOST_KINDS);
			// (Which bodies hold a cell where vapour waits.)
			if (steam.seeds > 0) { steam.seedOf.fill(0, 0, count + 1); for (let e = 0; e < steam.seeds; e += 1) { const c = steam.seedCell[e], b = label[c]; if (b > 0) steam.seedOf[b] = c + 1; } }
		}
		let sealed = 0, gaps = 0, reaches = false;
		for (let b = 1; b <= count; b += 1) {
			fromOutside[b] = 0; sealedArea[b] = 0;
			if (!options.sealed && touches[b]) {
				state[b] = 1; amount[b] = 0; warmth[b] = 0; pressure[b] = 0; reaches = true;
				// (Record 49, for the count: what the sealed bodies it is made of held is the air outside's now. Their vapour: `freeSteam`.)
				if (bodies.started) for (let a = 1; a <= bodies.countWas; a += 1) {
					const part = overlap[b * BODY_ROW + a];
					if (!(part > 0) || stateWas[a] !== 0) continue;
					let air = amountWas[a];
					if (misty) for (let k = 0; k < kinds.length; k += 1) air -= steam.was[a * MOST_KINDS + k];
					if (air > 0) bodies.joined += (air * (part / given[a])) / atmosphere;
				}
				if (misty && bodies.started) freeSteam(b);
				continue;
			}
			// (`fromOutside`: the body holds air that was the air outside a step ago, or is the air a scene starts with. That
			// air is at the atmosphere's pressure and fills what the sealed bodies the body is also made of leave of its area:
			// `askBodies` adds it, when it has the area.)
			// (Record 87: along a block and with next to no room, a gap without gas from the start. See SOLID_GAS_ROOM.)
			if (!bodies.started && blocksIn && cutOf[b] > 0 && area[b] < thin) { state[b] = 2; amount[b] = 0; warmth[b] = 0; pressure[b] = 0; gaps += 1; continue; }
			if (!bodies.started) { state[b] = 0; amount[b] = 0; warmth[b] = 0; pressure[b] = 0; fromOutside[b] = 1; sealed += 1; continue; }
			let holds = 0, warm = 0, space = 0, pushed = 0, weight = 0, open = 0;
			for (let a = 1; a <= bodies.countWas; a += 1) {
				const part = overlap[b * BODY_ROW + a];
				if (!(part > 0) || stateWas[a] === 2) continue;
				// (Out of a sealed body: its share of what the body held and of its warmth, and the area that takes at the body's pressure.)
				if (stateWas[a] === 1) open += part;
				else { const share = amountWas[a] * (part / given[a]), glow = warmthWas[a] * (part / given[a]); holds += share; warm += glow; space += (share + glow * perK) / Math.max(0.05 * atmosphere, atmosphere + pressureWas[a]); pushed += pressureWas[a] * part; if (misty) shareSteam(b, a, part / given[a]); }
				weight += part;
			}
			if (!(weight > 0)) {
				const seed = misty && steam.seeds > 0 ? steam.seedOf[b] : 0;
				if (seed === 0) { state[b] = 2; amount[b] = 0; warmth[b] = 0; pressure[b] = 0; gaps += 1; continue; }
				// (Record 45: the first cell of a bubble of vapour. It holds nothing yet, and is at the pressure the liquid had there.)
				state[b] = 0; amount[b] = 0; warmth[b] = 0; sealedArea[b] = 0; pressure[b] = cells.p[seed - 1]; fromOutside[b] = 0; sealed += 1; continue;
			}
			// (Record 45: a body whose gas has all turned back, and that is nowhere the air outside's, is a gap without gas.)
			if (misty && !(holds > 1e-9 * atmosphere * cellArea) && !(open > 0) && !(steam.seeds > 0 && steam.seedOf[b] > 0)) { state[b] = 2; amount[b] = 0; warmth[b] = 0; pressure[b] = 0; gaps += 1; for (let k = 0; k < kinds.length; k += 1) steam.of[b * MOST_KINDS + k] = 0; continue; }
			// (Record 87: a body along a block that has next to no room left, or next to no gas for its room. What gas it has goes on with
			// the crumbs, and it is a gap; vapour keeps it a body.)
			if (blocksIn && cutOf[b] > 0 && (area[b] < thin || (!(open > 0) && holds < SOLID_GAS_LEAST * atmosphere * area[b]))) {
				let vapour = 0;
				if (misty) for (let k = 0; k < kinds.length; k += 1) vapour += steam.of[b * MOST_KINDS + k];
				if (!(vapour > 0)) { state[b] = 2; amount[b] = 0; warmth[b] = 0; pressure[b] = 0; gaps += 1; bodies.crumbs += holds; bodies.pressed += holds / atmosphere; continue; }
			}
			state[b] = 0; amount[b] = holds; warmth[b] = warm; sealedArea[b] = space; pressure[b] = pushed / weight; fromOutside[b] = open > 0 ? 1 : 0; sealed += 1;
		}
		// What a sealed body held that has no cell left, a bubble smaller than a cell, goes on as particles of air (record 43).
		if (bodies.started) {
			for (let a = 1; a <= bodies.countWas; a += 1) if (stateWas[a] === 0 && !(given[a] > 0) && amountWas[a] > 0) shedBody(a, amountWas[a]);
			// (No room for particles: what could not be made into them goes to the largest body, or out with the air outside.)
			if (bodies.crumbs > CRUMBS_MOST * atmosphere * AREA) {
				let largest = 0;
				for (let b = 1; b <= count; b += 1) if (state[b] === 0 && (largest === 0 || area[b] > area[largest])) largest = b;
				if (largest > 0) { if (warmth[largest] !== 0 && amount[largest] > 0) warmth[largest] *= (amount[largest] + bodies.crumbs) / amount[largest]; amount[largest] += bodies.crumbs; bodies.moved += bodies.crumbs / atmosphere; bodies.crumbs = 0; }
				else if (reaches) { bodies.lost += bodies.crumbs / atmosphere; bodies.crumbs = 0; }
			}
		}
		// A gap without gas is liquid to the pressure (and so are the bodies there was no room to count).
		if (gaps > 0 || count === MOST_BODIES) {
			for (let c = 0; c < N * N; c += 1) { const b = label[c]; if (b < 0 || (b > 0 && state[b] === 2)) { fluid[c] = 1; label[c] = 0; bodies.closed += 1; } }
		}
		bodies.count = count; bodies.started = true;
		bodies.steps += 1; bodies.sealedSum += sealed; if (sealed > bodies.sealedMost) bodies.sealedMost = sealed;
	}
	/**
	 * Puts what the body `a` of the step before held into the liquid that has closed over its cells, as particles of
	 * air: one for every particle's area of air at the atmosphere's pressure. What is left over waits in `crumbs`.
	 */
	function shedBody(a, held) {
		// (Record 45: its vapour goes on as wisps; the rest, its air, as particles of air.)
		if (steam.any) { held -= shedSteam(a); if (!(held > 0)) held = 0; }
		const s = particles, was = bodies.was, quantum = options.atmosphere * AREA, total = held + bodies.crumbs;
		// (Record 46: as warm as the body was.)
		const warm = bodies.amountWas[a] > 0 ? bodies.warmthWas[a] / bodies.amountWas[a] : 0;
		// (Room is kept for what the pipes let out in a step.)
		const most = Math.floor(total / quantum + 1e-9), free = CAPACITY - s.n - bound.n - LET_OUT, many = most < free ? most : free > 0 ? free : 0;
		let placed = 0;
		if (many > 0) {
			const air = kindOf('air'), low = 0.5 * SPACING, high = SIZE - 0.5 * SPACING, rim = RADIUS - 0.5 * SPACING;
			for (let any = true; any && placed < many; ) {
				any = false;
				for (let c = 0; c < N * N && placed < many; c += 1) {
					if (was[c] !== a) continue;
					any = true;
					// (Where in the cell: a sequence that fills a square evenly, carried on from particle to particle.)
					const turn = (bodies.turn += 1), i = c % N, j = (c - i) / N;
					let sx = (i + ((0.5 + turn * 0.7548776662466927) % 1)) * H, sy = (j + ((0.5 + turn * 0.5698402909980532) % 1)) * H;
					if (wall.round) { const dx = sx - CENTRE, dy = sy - CENTRE, far = Math.hypot(dx, dy); if (far > rim) { sx = CENTRE + (dx * rim) / far; sy = CENTRE + (dy * rim) / far; } }
					else { sx = Math.min(high, Math.max(low, sx)); sy = Math.min(high, Math.max(low, sy)); }
					const p = s.n;
					s.x[p] = sx; s.y[p] = sy;
					sample(U.value, N + 1, N, 0, 0.5, sx, sy); s.vx[p] = out[0];
					sample(V.value, N, N + 1, 0.5, 0, sx, sy); s.vy[p] = out[0];
					s.cux[p] = 0; s.cuy[p] = 0; s.cvx[p] = 0; s.cvy[p] = 0;
					s.kind[p] = air; s.density[p] = kinds[air].density; s.viscosity[p] = kinds[air].viscosity; s.warmth[p] = warm;
					bare(s, p);
					s.n = p + 1; placed += 1;
				}
			}
			if (placed > 0) exchanges += 1;
		}
		bodies.crumbs = total - placed * quantum; bodies.shed += placed * AREA;
	}
	/**
	 * Air in the liquid that has come to a body (by the cells of the step before): a sealed body takes what the
	 * particle holds, the air outside takes the particle. A particle has come to a body when it lies in one of its
	 * cells, or in the cell under one, along gravity: air that has risen to the top of the liquid floats there, in
	 * cells the liquid still half fills. Counts the air that is left in the liquid.
	 */
	function settleGas(gx, gy) {
		const s = particles, { kind, x, y } = s, { label, state, amount } = bodies, quantum = options.atmosphere * AREA;
		// (Record 45: the wall above, for the vapour: along the axis gravity mostly pulls along, as `markSky` has it.)
		if (Math.hypot(gx, gy) > 1e-9) { steam.upI = Math.abs(gx) > Math.abs(gy) ? (gx > 0 ? -1 : 1) : 0; steam.upJ = steam.upI !== 0 ? 0 : gy > 0 ? -1 : 1; }
		if (!gas.any) { bodies.air = 0; gas.bits = 0; gas.lone = kinds.length === 1; gas.alone = false; return; }
		const pull = Math.hypot(gx, gy), upX = pull > 1e-9 ? (-gx / pull) * H : 0, upY = pull > 1e-9 ? (-gy / pull) * H : 0;
		const wispOf = byKind.wispOf;
		let left = 0, gone = 0;
		// From the highest index down: the particle that takes a gap's place has been looked at.
		for (let p = s.n - 1; p >= 0; p -= 1) {
			// (Air, or a wisp of vapour: a gas that is no particle of record 40's vapour.)
			if (!gasKind[kind[p]] || byKind.condenseUnder[kind[p]] > -Infinity) continue;
			const i = Math.floor(x[p] * PER_H), j = Math.floor(y[p] * PER_H);
			let b = label[(j < N ? j : N - 1) * N + (i < N ? i : N - 1)];
			if (!(b > 0)) {
				const ax = x[p] + upX, ay = y[p] + upY;
				if (ax >= 0 && ax < SIZE && ay >= 0 && ay < SIZE) b = label[Math.floor(ay * PER_H) * N + Math.floor(ax * PER_H)];
			}
			const liquid = wispOf[kind[p]];
			if (liquid !== 0) {
				// (Record 45: a wisp. A sealed body's vapour again, or the air outside's.)
				if (b > 0 && state[b] === 0) { amount[b] += quantum; bodies.warmth[b] += quantum * s.warmth[p]; steam.of[b * MOST_KINDS + liquid - 1] += quantum; steam.taken += 1; drop(s, p); gone += 1; }
				else if (b > 0 && state[b] === 1) { steam.outside[liquid - 1] += quantum; steam.taken += 1; drop(s, p); gone += 1; }
				else left += 1;
			} else if (b > 0 && state[b] === 0) { amount[b] += quantum; bodies.warmth[b] += quantum * s.warmth[p]; bodies.taken += AREA; drop(s, p); gone += 1; }
			else if (b > 0 && state[b] === 1) { bodies.lost += AREA; drop(s, p); gone += 1; }
			else left += 1;
		}
		if (gone > 0) exchanges += 1;
		bodies.air = left;
		// (For `step`. `lone`: the box's kinds are one liquid and gases, so only what shares a cell with a gas can slip.
		// `alone`: and the only gas is air, with none of it in the liquid: the step has nothing to tell apart.)
		let liquidKinds = 0, bits = 0;
		for (let k = 0; k < kinds.length; k += 1) { if (gasKind[k]) bits |= 1 << k; else liquidKinds += 1; }
		gas.bits = bits; gas.lone = liquidKinds === 1;
		// (Record 45: or wisps, which are in the liquid or are not, as air is.)
		gas.alone = left === 0 && gas.lone && (kinds.length === 2 || !gas.steam);
	}
	/**
	 * The air the outlets have gathered (record 49; see `options.airBubble`), for `askBodies`. With a body of gas in the cell
	 * of an outlet's middle or beside it, the air is that body's at once: a sealed body's, as warm as it came, or the air
	 * outside's, which takes it as it takes a particle of air. Under liquid it waits at the outlet until there is a bubble's
	 * worth, and then in that cell as vapour waits where it has boiled: `openSeeds` makes the cell the first cell of a
	 * bubble, and `exchangeSteam` gives the bubble the air. An outlet that has been let no more air for AIR_PATIENCE
	 * (its pipe is empty, or its pump stands) starts a smaller bubble with what it has; less than fills a cell goes on
	 * with the bodies' crumbs. So the air a pump blows into a liquid is gas as the air over the
	 * liquid is: its bubbles are pressed smaller by the liquid over them, grow when they are warmed, and join the bubbles
	 * of vapour and the air above. (Until this record it was particles of air from the outlet on: record 44.)
	 */
	function giveAir(dt) {
		// (`least`: a bubble's worth, less what adding it up particle by particle may have lost.)
		const { state, amount, warmth, airAt, airWarmAt } = bodies, atmosphere = options.atmosphere, least = options.airBubble * atmosphere * AREA * (1 - 1e-9);
		for (let m = 0; m < ports.count; m += 1) {
			const q = ports.gathers[m];
			if (!(q > 0)) continue;
			ports.gatherIdle[m] += dt;
			const c = Math.min(N - 1, Math.floor(ports.y[m] * PER_H)) * N + Math.min(N - 1, Math.floor(ports.x[m] * PER_H)), b = bodyBeside(c);
			if (b > 0 && state[b] === 0) { amount[b] += q; warmth[b] += ports.gatherWarm[m]; bodies.blown += q / atmosphere; }
			else if (b > 0 && state[b] === 1) bodies.lost += q / atmosphere;
			else if (q < least && ports.gatherIdle[m] < AIR_PATIENCE) continue;
			else if (q < PER_CELL * atmosphere * AREA) bodies.crumbs += q;
			else {
				// (The seeds are the vapour's: from here on the box is looked at as one that holds vapour.)
				airAt[c] += q; airWarmAt[c] += ports.gatherWarm[m]; steam.any = true;
				if (!steam.seeded[c]) { steam.seeded[c] = 1; steam.seedCell[steam.seeds] = c; steam.seeds += 1; }
			}
			ports.gathers[m] = 0; ports.gatherWarm[m] = 0; ports.gatherIdle[m] = 0;
		}
	}
	function askBodies(dt) {
		const { fluid, fill } = cells, { room, uOpen, vOpen } = wall;
		const { label, state, amount, warmth, pressure, area, sumK, away, slack, diag, row, geometric, target, fromOutside, sealedArea, edgeCell, edgeBody, edgeK, edgeFace, edgeTurn } = bodies;
		const uk = U.k, vk = V.k, uv = U.value, vv = V.value, count = bodies.count, cellArea = H * H, W = N + 1;
		sumK.fill(0, 0, count + 1); away.fill(0, 0, count + 1); slack.fill(0, 0, count + 1);
		// (Record 45: the liquid cells along bodies that hold vapour are noted for `exchangeSteam`.)
		const misty = steam.any, steamy = steam.holds, outHolds = misty ? countSteam() : 0, edgesOf = steam.edgesOf;
		if (misty) edgesOf.fill(0, 0, count + 1);
		let edges = 0, wets = 0;
		for (let j = 0; j < N; j += 1) {
			for (let i = 0; i < N; i += 1) {
				const c = j * N + i;
				if (!fluid[c]) continue;
				// The bodies along this liquid cell, face by face. `turn`: on which side the body lies (0 west, 1 east, 2 south, 3 north).
				let along = 0;
				const first = edges;
				for (let turn = 0; turn < 4; turn += 1) {
					if (turn === 0 ? i === 0 : turn === 1 ? i === N - 1 : turn === 2 ? j === 0 : j === N - 1) continue;
					const o = turn === 0 ? c - 1 : turn === 1 ? c + 1 : turn === 2 ? c - N : c + N, b = label[o];
					if (!(b > 0)) continue;
					const k = turn === 0 ? j * W + i : turn === 1 ? j * W + i + 1 : turn === 2 ? j * N + i : (j + 1) * N + i;
					const kf = turn < 2 ? uk[k] : vk[k];
					if (!(kf > 0)) continue;
					edgeCell[edges] = c; edgeBody[edges] = b; edgeK[edges] = kf; edgeFace[edges] = k; edgeTurn[edges] = turn; edges += 1; along += 1;
				}
				if (along === 0) continue;
				// What the cell leaves empty is the bodies' along it; the air outside takes its share and needs no row.
				// (Of the part of the cell that is open: see `markBodies`.)
				const empty = (room[c] * (1 - fill[c]) * cellArea) / along;
				let kept = first;
				for (let e = first; e < edges; e += 1) {
					const b = edgeBody[e];
					slack[b] += empty;
					if (misty && steamy[b] > 0) { steam.wetCell[wets] = c; steam.wetBody[wets] = b; wets += 1; }
					if (state[b] !== 0) continue;
					const k = edgeFace[e], turn = edgeTurn[e];
					// (The liquid's speed away from the body through this face, as the cells count their own outflow.)
					sumK[b] += edgeK[e];
					if (misty) edgesOf[b] += 1;
					away[b] += (turn === 0 ? uOpen[k] * uv[k] : turn === 1 ? -uOpen[k] * uv[k] : turn === 2 ? vOpen[k] * vv[k] : -vOpen[k] * vv[k]) / H;
					if (kept !== e) { edgeCell[kept] = edgeCell[e]; edgeBody[kept] = b; edgeK[kept] = edgeK[e]; edgeFace[kept] = k; edgeTurn[kept] = turn; }
					kept += 1;
				}
				edges = kept;
			}
		}
		// (Record 49: the air the outlets have gathered, to the bodies at their mouths.)
		if (ports.count > 0 && options.airBubble > 0) giveAir(dt);
		if (misty) exchangeSteam(dt, wets, outHolds);
		const atmosphere = options.atmosphere, within = options.gasSeconds * cellArea, perK = 1 / (options.ambient + 273.15);
		// The air a sealed box starts with: what the liquid, the wheel and the other bodies leave of the box, at the atmosphere's
		// pressure. (Not the room its cells have at the first step. A wheel has pushed the liquid it lies in out of itself
		// (`keepOut`), and that liquid is about to make room for itself at the air's cost: counted by its cells, the air of a box
		// with a wheel ended 6 to 14 kPa above the atmosphere, and the air of a round box, whose liquid settles along the wall,
		// 1.2 kPa below it.) A wheel that is put into a sealed box later presses the air as any solid would.
		let over = 0, settled = 0;
		if (bodies.first && options.sealed) {
			for (let b = 1; b <= count; b += 1) if (state[b] === 0 && fromOutside[b] > 0 && (over === 0 || area[b] > area[over])) over = b;
			if (over > 0) {
				let open = 0, liquid = 0;
				for (let c = 0; c < N * N; c += 1) open += room[c];
				for (let p = 0; p < particles.n; p += 1) if (!gasKind[particles.kind[p]]) liquid += 1;
				settled = open * cellArea - liquid * AREA;
				for (let b = 1; b <= count; b += 1) if (b !== over) settled -= area[b] + slack[b];
			}
		}
		const starting = bodies.first;
		bodies.first = false;
		for (let b = 1; b <= count; b += 1) {
			geometric[b] = area[b] + slack[b];
			if (state[b] !== 0) { target[b] = geometric[b]; continue; }
			// (Record 49, for the count: air that a sealed body has of the air outside is taken off what has joined the air outside.)
			if (fromOutside[b] > 0) { const rest = geometric[b] - sealedArea[b]; if (rest > 0) { const more = b === over ? Math.max(settled, 0.5 * rest) : rest; amount[b] += atmosphere * more; if (!starting) bodies.joined -= more; } fromOutside[b] = 0; }
			// (Its pressure, counted in full; never taken for less than a twentieth of the air outside's. Record 46: the area its
			// gas takes is by its amount at its temperature.)
			const full = Math.max(0.05 * atmosphere, atmosphere + pressure[b]), takes = (amount[b] + warmth[b] * perK) / full, gives = takes / full;
			// The liquid's flow away from the body, over a cell's area (1/s), after the solve:
			//   away + sum k (p_b - p_c) = -(gives / (dt h^2)) (p_b - p_before) + (takes - has) / (gasSeconds h^2).
			const soft = gives / (dt * cellArea), most = 0.5 * Math.max(takes, geometric[b], cellArea);
			let off = takes - geometric[b];
			if (off > most) off = most; else if (off < -most) off = -most;
			// (Record 45: a body that has just been given vapour holds many times what fills it. Its edge moves no faster than STEAM_SPEED.)
			if (misty) { const fastest = STEAM_SPEED * edgesOf[b] * H * options.gasSeconds; if (off > fastest) off = fastest; }
			target[b] = takes;
			diag[b] = sumK[b] + soft;
			row[b] = -away[b] + off / within + soft * pressure[b];
		}
		bodies.edges = edges;
		spreadPuffs(dt);
	}
	/**
	 * The puffs of the sealed bodies, for this step: each stays with the body its cell is in, moves towards the
	 * middle of the body's cells that lie nearest to it (so the puffs of a body spread over it evenly), and holds an
	 * equal share of what the body holds. A body has one puff for every `gasParticle` particles' areas of gas at the
	 * atmosphere's pressure, and one at the least. Nothing of the pressure depends on them: they say where the gas is.
	 */
	function spreadPuffs(dt) {
		const { label, state, amount, cellsIn } = bodies, count = bodies.count, P = puffs;
		const { x, y, body, next, sumX, sumY, weight, near, nearBy, first, many, farCell, farBy, midX, midY } = P;
		const big = options.gasParticle * AREA * options.atmosphere, reach = PUFF_SPEED * dt;
		const cellAt = (px, py) => { const i = Math.floor(px * PER_H), j = Math.floor(py * PER_H); return (j < 0 ? 0 : j < N ? j : N - 1) * N + (i < 0 ? 0 : i < N ? i : N - 1); };
		first.fill(-1, 0, count + 1); many.fill(0, 0, count + 1); farBy.fill(-1, 0, count + 1); midX.fill(0, 0, count + 1); midY.fill(0, 0, count + 1);
		// Which body each puff lies in now. One whose cell is no sealed body's any more looks to the four cells around it, and is given up if they are none either.
		let kept = 0;
		for (let m = 0; m < P.n; m += 1) {
			let px = x[m], py = y[m];
			const c = cellAt(px, py), i = c % N, j = (c - i) / N;
			let b = label[c];
			if (!(b > 0 && state[b] === 0)) {
				let o = -1;
				if (i > 0 && label[c - 1] > 0 && state[label[c - 1]] === 0) o = c - 1;
				else if (i < N - 1 && label[c + 1] > 0 && state[label[c + 1]] === 0) o = c + 1;
				else if (j > 0 && label[c - N] > 0 && state[label[c - N]] === 0) o = c - N;
				else if (j < N - 1 && label[c + N] > 0 && state[label[c + N]] === 0) o = c + N;
				if (o < 0) continue;
				b = label[o]; px = ((o % N) + 0.5) * H; py = (Math.floor(o / N) + 0.5) * H;
			}
			x[kept] = px; y[kept] = py; body[kept] = b; next[kept] = first[b]; first[b] = kept; many[b] += 1;
			sumX[kept] = 0; sumY[kept] = 0; weight[kept] = 0; nearBy[kept] = Infinity; near[kept] = -1;
			kept += 1;
		}
		P.n = kept;
		for (let c = 0; c < N * N; c += 1) {
			const b = label[c];
			if (!(b > 0) || state[b] !== 0) continue;
			const cx = ((c % N) + 0.5) * H, cy = (Math.floor(c / N) + 0.5) * H;
			midX[b] += cx; midY[b] += cy;
			let best = -1, by = Infinity;
			for (let m = first[b]; m >= 0; m = next[m]) { const dx = x[m] - cx, dy = y[m] - cy, d = dx * dx + dy * dy; if (d < by) { by = d; best = m; } }
			if (best < 0) continue;
			sumX[best] += cx; sumY[best] += cy; weight[best] += 1;
			if (by < nearBy[best]) { nearBy[best] = by; near[best] = c; }
			if (by > farBy[b]) { farBy[b] = by; farCell[b] = c; }
		}
		for (let m = 0; m < P.n; m += 1) {
			if (!(weight[m] > 0)) continue;
			const b = body[m];
			let tx = sumX[m] / weight[m], ty = sumY[m] / weight[m];
			let dx = tx - x[m], dy = ty - y[m], far = Math.hypot(dx, dy), share = far > reach ? reach / far : 1;
			let nx = x[m] + dx * share, ny = y[m] + dy * share;
			if (label[cellAt(nx, ny)] !== b) {
				// (The middle of its cells lies outside the body, which bends: towards the nearest of its own cells instead.)
				const o = near[m];
				tx = ((o % N) + 0.5) * H; ty = (Math.floor(o / N) + 0.5) * H;
				dx = tx - x[m]; dy = ty - y[m]; far = Math.hypot(dx, dy); share = far > reach ? reach / far : 1;
				nx = x[m] + dx * share; ny = y[m] + dy * share;
				if (label[cellAt(nx, ny)] !== b) { nx = tx; ny = ty; }
			}
			x[m] = nx; y[m] = ny;
		}
		// How many puffs a body has. A body that has none gets all of its own at once, over its cells in the order they are counted; otherwise one is added, where the body's cells lie furthest from its puffs, or given up, the one with the fewest cells, in a step.
		for (let b = 1; b <= count; b += 1) {
			if (state[b] !== 0) continue;
			const wanted = Math.max(1, Math.round(amount[b] / big));
			if (many[b] === 0) {
				const fresh = Math.min(wanted, MOST_PUFFS - P.n);
				let seen = 0, made = 0;
				for (let c = 0; c < N * N && made < fresh; c += 1) {
					if (label[c] !== b) continue;
					if (seen === Math.floor(((made + 0.5) * cellsIn[b]) / fresh)) { const m = P.n; x[m] = ((c % N) + 0.5) * H; y[m] = (Math.floor(c / N) + 0.5) * H; body[m] = b; P.n = m + 1; made += 1; }
					seen += 1;
				}
				many[b] = made;
			} else if (many[b] < wanted && P.n < MOST_PUFFS && farBy[b] > 0) {
				const o = farCell[b], m = P.n;
				x[m] = ((o % N) + 0.5) * H; y[m] = (Math.floor(o / N) + 0.5) * H; body[m] = b; P.n = m + 1; many[b] += 1;
			} else if (many[b] > wanted) {
				let least = -1;
				for (let m = first[b]; m >= 0; m = next[m]) if (least < 0 || weight[m] < weight[least]) least = m;
				if (least >= 0) { body[least] = 0; many[b] -= 1; }
			}
		}
		let write = 0;
		for (let m = 0; m < P.n; m += 1) {
			if (body[m] === 0) continue;
			if (write !== m) { x[write] = x[m]; y[write] = y[m]; body[write] = body[m]; }
			write += 1;
		}
		P.n = write;
		for (let m = 0; m < P.n; m += 1) P.amount[m] = amount[body[m]] / many[body[m]];
	}
	function pushBodies() {
		const { edgeBody, edgeFace, edgeTurn, pressure } = bodies, { uPerOpen, vPerOpen } = wall;
		for (let e = 0; e < bodies.edges; e += 1) {
			const k = edgeFace[e], turn = edgeTurn[e], push = pressure[edgeBody[e]];
			if (turn === 0) U.value[k] += U.k[k] * uPerOpen[k] * H * push;
			else if (turn === 1) U.value[k] -= U.k[k] * uPerOpen[k] * H * push;
			else if (turn === 2) V.value[k] += V.k[k] * vPerOpen[k] * H * push;
			else V.value[k] -= V.k[k] * vPerOpen[k] * H * push;
		}
	}
	/** An inlet draws `volume` (m^2) of a sealed body's gas, at the body's pressure, into the air its pipe is owed: no more than the body holds, or than there is room for at the pipe's mouth. */
	function drawFromBody(m, b, volume, c) {
		const atmosphere = options.atmosphere, room = (8 * AREA - ports.air[m]) * atmosphere;
		const had = bodies.amount[b];
		if (!(had > 0)) return;
		// (Record 46: of a gas that is warmer than the box, the volume holds less.)
		let take = volume * Math.max(0.05 * atmosphere, atmosphere + bodies.pressure[b]) * (had / (had + bodies.warmth[b] / (options.ambient + 273.15)));
		if (take > room) take = room;
		if (take > had) take = had;
		if (!(take > 0)) return;
		// (Record 45: the vapour among what it draws turns back at the pipe's mouth. The pipe carries air.)
		let vapour = 0;
		if (steam.any) for (let k = 0; k < kinds.length; k += 1) { const q = steam.of[b * MOST_KINDS + k]; if (q > 0) { const part = q * (take / bodies.amount[b]); steam.of[b * MOST_KINDS + k] = q - part; steam.dew[k] += part; steam.dewAt[k] = c; vapour += part; } }
		bodies.amount[b] -= take; if (bodies.warmth[b] !== 0) bodies.warmth[b] *= bodies.amount[b] / had; ports.air[m] += (take - vapour) / atmosphere; bodies.drawn += (take - vapour) / atmosphere;
	}
	/**
	 * How much of its flow each pump keeps against the pressure it meets: the pressure at its outlets less the pressure at
	 * its inlets (a tank's is the atmosphere's), as the step before left them, in the liquid or in a body of gas. The flow
	 * thins out over the last quarter of what the pump pushes against (the pipe's `push`, or one atmosphere), and stops there.
	 */
	function pumpsAgainstGas() {
		const { fluid, p } = cells, { label, pressure, pipeIn, pipeOut, pipeIns, pipeOuts, pipeLets } = bodies;
		pipeIn.fill(0); pipeOut.fill(0); pipeIns.fill(0); pipeOuts.fill(0);
		for (let m = 0; m < ports.count; m += 1) {
			let sum = 0, many = 0;
			for (let index = 0; index < ports.cellCount[m]; index += 1) {
				const c = ports.cells[m * PORT_CELLS + index];
				if (fluid[c]) { sum += p[c]; many += 1; } else if (label[c] > 0) { sum += pressure[label[c]]; many += 1; }
			}
			if (many === 0) continue;
			const pipe = ports.pipe[m];
			if (ports.inlet[m]) { pipeIn[pipe] += sum / many; pipeIns[pipe] += 1; } else { pipeOut[pipe] += sum / many; pipeOuts[pipe] += 1; }
		}
		for (let pipe = 0; pipe < pipes.count; pipe += 1) {
			const push = pipes.push[pipe] > 0 ? pipes.push[pipe] : options.atmosphere;
			const against = (pipeOuts[pipe] > 0 ? pipeOut[pipe] / pipeOuts[pipe] : 0) - (pipeIns[pipe] > 0 ? pipeIn[pipe] / pipeIns[pipe] : 0);
			const lets = (push - against) / (0.25 * push);
			pipeLets[pipe] = lets < 0 ? 0 : lets < 1 ? lets : 1;
		}
	}
	/**
	 * A wheel among bodies of gas. With `swept` (by body: the sum of what the wheel sweeps out of its cells) the wheel's
	 * speed is `ahead + pull (s.p + swept.p_b)`, and a body's row has `swept` times that speed on its left: the room the
	 * wheel makes in the body. Taking the bodies out of the system first leaves the wheel as `solve` knows it, with another
	 * speed ahead, another pull, and more cells in what it sweeps: those along the bodies, which `solve` adds.
	 */
	function wheelAmongBodies() {
		const { label, state, diag, row, swept } = bodies, sweep = wheel.s, count = bodies.count;
		swept.fill(0, 0, count + 1);
		let any = false;
		for (let j = wheel.j0; j <= wheel.j1; j += 1) for (let i = wheel.i0; i <= wheel.i1; i += 1) { const c = j * N + i, b = label[c]; if (b > 0 && state[b] === 0 && sweep[c] !== 0) { swept[b] += sweep[c]; any = true; } }
		bodies.turning = any;
		if (!any) return;
		let stiff = 0, more = 0;
		for (let b = 1; b <= count; b += 1) if (swept[b] !== 0) { stiff += (swept[b] * swept[b]) / diag[b]; more += (swept[b] * row[b]) / diag[b]; }
		const less = 1 + wheel.pull * stiff;
		wheel.ahead = (wheel.ahead + wheel.pull * more) / less; wheel.pull /= less;
	}
	/**
	 * (Record 83, `options.volumeCalm`.) What the correction of the volume asks does no work that feeds a swing of the liquid.
	 *   The correction answers a filling that is off with a little divergence, 0.05 s late (`volumeSeconds`). Where a surface
	 * swings up and down through the cells, their filling swings with it, and the late answer comes in step with the
	 * swing's own pressure: it lifts where the pressure is high and lets down where it is low, and gives the swing back what
	 * the swing loses. A box of water alone swayed by a millimetre for ever (records 22-2 and 81).
	 *   The swing's pressure of a cell is its pressure of the step before over the mean of the liquid's (so that the air
	 * of a sealed box, which lifts every pressure at once, is no swing), less its own mean of that over the last second,
	 * and less the mean of the result over the cells (a box being filled is no swing either). The work an ask does on it
	 * is their product: an ask that lifts where the swing presses feeds the swing, one that lifts where it gives brakes it.
	 * Where the asks that feed do more work than those that brake, the ones that feed are lessened, all by the same
	 * share, until the two are even. Nothing is asked that the correction did not ask and no ask is turned round; and
	 * of an ask only what a filling 2% off would ask is weighed and lessened, so that a place that is really empty or
	 * crowded (the end of a hose that drains a bag) is filled as fast as ever. The worst this does is to answer a
	 * filling that is a little off half a swing later. Cells of sand are left out: what holds a bank of sand up is asked there.
	 * (Asking against the swing as well, which brakes it harder, let a block that floats low rock itself up to 45 mm/s.
	 * Lessening the asks along the swing's pressure everywhere, which asks of cells that had asked nothing, squeezed
	 * the bubbles of a sealed box that is shaken: 4 kPa where they had 0.8. And with the pressures taken as they are,
	 * the air of a sealed box that settles, 2 kPa up in a quarter of a second, counted as a swing for two seconds.)
	 */
	const CALM_SECONDS = 1, CALM_MOST = 0.02;
	const calm = [0, 1].map(() => ({ steady: new Float64Array(N * N), known: new Uint8Array(N * N), swing: new Float64Array(N * N), asked: new Float64Array(N * N) }));
	/** What `calmAsks` knows of the pressures goes: a new simulation, and a bag put in or taken out, start without it. */
	function clearCalm0() { const of = calm[0]; of.steady.fill(0); of.known.fill(0); of.swing.fill(0); of.asked.fill(0); }
	function clearCalm() {
		for (const of of calm) { of.steady.fill(0); of.known.fill(0); of.swing.fill(0); of.asked.fill(0); }
	}
	function calmAsks(dt) {
		const { steady, known, swing, asked } = calm[inHand], { fluid, held, p, rhs } = cells, room = wall.room;
		const share = Math.min(1, dt / CALM_SECONDS), most = CALM_MOST / options.volumeSeconds;
		const sandy = grains.on, sand = grains.share, least = options.grainShare;
		let sum = 0, size = 0;
		for (let c = 0; c < N * N; c += 1) if (fluid[c] && held[c]) { sum += room[c] * p[c]; size += room[c]; }
		if (!(size > 0)) return;
		const level = sum / size;
		sum = 0;
		for (let c = 0; c < N * N; c += 1) {
			swing[c] = 0;
			if (!fluid[c] || !held[c]) continue;
			const over = p[c] - level;
			// (A cell that is liquid for the first time starts from its pressure as it is: no swing yet.)
			if (known[c] === 0) { if (p[c] !== 0) { known[c] = 1; steady[c] = over; } continue; }
			steady[c] += (over - steady[c]) * share;
			swing[c] = over - steady[c]; sum += room[c] * swing[c];
		}
		const mean = sum / size;
		let feeds = 0, brakes = 0;
		for (let c = 0; c < N * N; c += 1) {
			if (!fluid[c] || !held[c] || known[c] === 0) continue;
			// (A cell of sand keeps what it asks: a bank of sand beside water, lessened too, ran out flat.)
			if (sandy && sand[c] >= least) { swing[c] = 0; continue; }
			swing[c] -= mean;
			const few = most * room[c], work = (asked[c] > few ? few : asked[c] < -few ? -few : asked[c]) * swing[c];
			if (work > 0) feeds += work; else brakes -= work;
		}
		if (!(feeds > brakes)) return;
		const less = 1 - brakes / feeds;
		for (let c = 0; c < N * N; c += 1) {
			if (!fluid[c] || !held[c] || !(asked[c] * swing[c] > 0)) continue;
			const few = most * room[c];
			rhs[c] -= less * (asked[c] > few ? few : asked[c] < -few ? -few : asked[c]);
		}
	}

	/**
	 * The pressure that keeps the liquid from being squeezed, and the velocities it leaves. No function is
	 * made in here or in the four above it: one made anew at every step is never compiled with its arrays
	 * known, and the conjugate gradients then ran 2.3 times slower (ledger record 17).
	 */
	function project(dt) {
		const { fill, fluid, held, loose, p, rhs, diagonal, port } = cells;
		const calming = options.volumeCalm && options.volumeSeconds > 0, asked = calm[inHand].asked;
		const sharp = options.surface === 'sharp';
		const { uOpen, vOpen, uPerOpen, vPerOpen } = wall;
		// (Record 42: with an atmosphere the cells without liquid are bodies of gas. A gap without gas becomes liquid to the pressure here.)
		// The liquid then pulls: it leaves a wall only where gas can get behind it (`pulls`, as with `options.tension`).
		// Along the upper wall of a box that is not sealed the air outside always can (`lid`): there a cell is let go as before.
		const gassy = options.atmosphere > 0 && !bag.on, pulls = options.tension || gassy;
		const lid = gassy && !options.sealed ? bodies.lets : null, releases = !pulls || lid !== null;
		if (gassy) markBodies();
		else { bodies.edges = 0; bodies.started = false; }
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
		if (ring.on) ringCoefficients(dt, sharp);
		if (emulsion.near !== 0) evenEmulsion(dt, sharp);
		for (let j = 0; j < N; j += 1) {
			for (let i = 0; i < N; i += 1) {
				const c = j * N + i;
				// Start from the cells that carried pressure in the previous step.
				held[c] = fluid[c] && !(loose[c] && (!pulls || (lid !== null && lid[c] === 1)) && (port[c] & 6) === 0) ? 1 : 0;
				if (!fluid[c]) { rhs[c] = 0; p[c] = 0; loose[c] = 0; continue; }
				if (!held[c]) p[c] = 0;
				diagonal[c] = U.k[j * (N + 1) + i] + U.k[j * (N + 1) + i + 1] + V.k[j * N + i] + V.k[(j + 1) * N + i];
				// Next to air means across a face that is open: a cell beyond the wall is not air.
				const surface = (i > 0 && uOpen[j * (N + 1) + i] > 0 && !fluid[c - 1]) || (i < N - 1 && uOpen[j * (N + 1) + i + 1] > 0 && !fluid[c + 1]) || (j > 0 && vOpen[j * N + i] > 0 && !fluid[c - N]) || (j < N - 1 && vOpen[(j + 1) * N + i] > 0 && !fluid[c + N]) || (ring.on && ringAir(i, j));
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
				if (calming) asked[c] = rhs[c] + divergence;
			}
		}
		if (ring.on) ringDiagonal();
		if (calming) calmAsks(dt);
		bag.flow = 0;
		if (ports.count > 0) askPorts(dt, gassy);
		if (gassy) askBodies(dt);
		if (wheel.on) {
			// What the wheel sweeps out of each cell, at the speed it would have if the liquid did not push it;
			// how the liquid's push changes that speed is part of the system (see `solve`).
			const slowed = 1 + dt * wheel.friction, sweep = wheel.s;
			wheel.ahead = wheel.free ? wheel.speed / slowed : wheel.held;
			wheel.pull = wheel.free ? (dt * H * H) / (wheel.inertia * slowed) : 0;
			// (Record 44: among bodies of gas the wheel is ahead by another speed and pulled another way. See `wheelAmongBodies`.)
			if (gassy) wheelAmongBodies();
			for (let j = wheel.j0; j <= wheel.j1; j += 1) for (let i = wheel.i0; i <= wheel.i1; i += 1) { const c = j * N + i; if (fluid[c]) rhs[c] -= wheel.ahead * sweep[c]; }
		}
		if (solids.on) solidsAhead(dt);
		if (bag.on) bagAhead(dt, false);
		const before = stats.iterations;
		if (releases) takeBack();
		// While it is still being decided which cells pull, a rough solve is enough to see them; the
		// last solve, with the cells settled, is the accurate one.
		const rough = !releases || options.releaseRounds === 0 || !(options.probeTolerance > options.tolerance) ? options.tolerance : options.probeTolerance;
		let residual = solve(rough);
		for (let round = 0; round < options.releaseRounds && releases; round += 1) {
			let changed = 0;
			for (let c = 0; c < N * N; c += 1) {
				if (held[c] && p[c] < -1 && (port[c] & 6) === 0 && (!pulls || lid[c] === 1)) { held[c] = 0; p[c] = 0; changed += 1; }
			}
			changed += takeBack();
			if (changed === 0) break;
			residual = solve(rough);
		}
		if (residual > options.tolerance) residual = solve(options.tolerance);
		// The rows between blocks are settled with the pressure: where they change, it is solved again (see `reviseRows`).
		if (solids.on) for (let round = 0; round < 3 && reviseRows(dt, round === 2); round += 1) if (solids.stiff) residual = solve(options.tolerance);
		if (bag.on) {
			// The nodes' velocities with this pressure; and once more, with the nodes that would pass the wall held to arrive on it
			// and with the friction reckoned anew for the nodes that slid much faster than it was reckoned for.
			bagAfter();
			for (let round = 0; round < 3 && bagArrivals(dt) + bagSlips() > 0; round += 1) { bagAhead(dt, true); residual = solve(options.tolerance); bagAfter(); }
		}
		if (options.releaseRounds < 3 && releases) {
			for (let c = 0; c < N * N; c += 1) if (held[c] && p[c] < -1 && (port[c] & 6) === 0 && (!pulls || lid[c] === 1)) held[c] = 0;
		}
		for (let c = 0; c < N * N; c += 1) {
			if (!fluid[c]) continue;
			if ((!pulls || (lid !== null && lid[c] === 1)) && p[c] < 0 && (port[c] & 6) === 0) p[c] = 0;
			loose[c] = held[c] ? 0 : 1;
			stats.released += loose[c];
		}
		if (wheel.on) {
			// The pressure's torque on the wheel, with the pressures the liquid is about to be moved by, and the speed that leaves the wheel.
			const sweep = wheel.s;
			let sum = 0;
			for (let j = wheel.j0; j <= wheel.j1; j += 1) for (let i = wheel.i0; i <= wheel.i1; i += 1) { const c = j * N + i; if (fluid[c]) sum += sweep[c] * p[c]; }
			if (gassy && bodies.turning) {
				// (The bodies' pressures push on the paddles as the liquid's does; the speed is the one the solve has found with them.)
				for (let b = 1; b <= bodies.count; b += 1) if (bodies.swept[b] !== 0) sum += bodies.swept[b] * bodies.pressure[b];
				wheel.torque = H * H * sum;
				wheel.speed = wheel.ahead + wheel.lift;
			} else {
				wheel.torque = H * H * sum;
				wheel.speed = wheel.ahead + wheel.pull * sum;
			}
		}
		if (solids.on) finishSolids(dt);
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
		if (ring.on) ringPush();
		if (gassy && bodies.edges > 0) pushBodies();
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
	 *   A drop — a particle in a cell too thinly filled for the pressure to hold (`cells.fluid` 0): spray, a grain
	 * alone, what is left of a drained box — keeps no gradient (`dropsRest`; record 73). The gradient of a particle
	 * that is alone on its faces is not a field's: it is the particle's own momentum set against whatever the faces
	 * next to it hold. Beside a face that stands still (a wall, sand at rest, or a face that merely stood still once)
	 * it settles into "nothing at that face, ever faster away from it": the far face is given H / y times the
	 * particle's speed (y: how far the particle is from the still face), the particle reads its own speed back from
	 * it, and gravity adds y / H of g dt to that at every step, without end, while the particle stays where it is,
	 * moved by the grid half a step ahead of it, which is the still face. The speed it stored made steps (an update
	 * took 12 of them over a drained floor, 26 while a box of sand was turned), `shift` multiplied it (it adds
	 * gradient times push) until an update gave up after two to five seconds, and neighbours were thrown about.
	 * Without the gradient the same particle falls as a body does, and beside a still face its speed stays within
	 * a / (1 - a) of g dt (a: its height in the cell).
	 *   Such a drop that lies on the outer wall (closer than its own radius) also loses its speed into the wall, as
	 * a drop on the wheel and on a block does (`keepOut`, `keepOutOfSolids`). A gas is not a drop.
	 */
	function gather(from, to) {
		const dt = job[J_DT], gx = job[J_GX], gy = job[J_GY], several = job[J_SEVERAL] !== 0, soapKinds = job[J_SOAP];
		const { x, y, vx, vy, cux, cuy, cvx, cvy, density, kind } = particles;
		const uValue = U.value, vValue = V.value, mixed = cells.mixed, W = N + 1;
		const edge = 1e-6;
		const pull = Math.hypot(gx, gy);
		const slip = several && pull > 0 ? dt * job[J_DRIFT] : 0;
		// (A gas, a particle lighter than `light`, gets the share `lighten` of the slip: record 37. Without a gas `light` is 0.)
		const light = job[J_LIGHT], lighten = job[J_LIGHTEN];
		const aheadX = slip > 0 ? (job[J_REACH] * SPACING * gx) / pull : 0, aheadY = slip > 0 ? (job[J_REACH] * SPACING * gy) / pull : 0;
		const affine = job[J_AFFINE] / H, half = 0.5 * dt, top = SIZE - edge;
		const round = job[J_ROUND] !== 0, rim = RADIUS - edge, rim2 = rim * rim;
		const drops = job[J_DROPS] !== 0, fluid = cells.fluid, lying = 0.5 * SPACING, far = SIZE - lying, lying2 = (RADIUS - lying) * (RADIUS - lying);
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
			if (drops && fluid[(vj > N - 1 ? N - 1 : vj) * N + (ui > N - 1 ? N - 1 : ui)] === 0 && !(density[p] < light)) {
				// A drop: no gradient, and no speed into the outer wall it lies on.
				cux[p] = 0; cuy[p] = 0; cvx[p] = 0; cvy[p] = 0;
				if (round) {
					const ox = x[p] - CENTRE, oy = y[p] - CENTRE, o2 = ox * ox + oy * oy;
					if (o2 > lying2) { const out = up * ox + vp * oy; if (out > 0) { vx[p] = up - (out * ox) / o2; vy[p] = vp - (out * oy) / o2; } }
				} else {
					if ((x[p] < lying && up < 0) || (x[p] > far && up > 0)) vx[p] = 0;
					if ((y[p] < lying && vp < 0) || (y[p] > far && vp > 0)) vy[p] = 0;
				}
			}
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
			// (Record 89. `mixed` is 1 where liquids slip as they always did, and 2 to 255 where soap in the cell holds oil in its liquid:
			// the slip of the kinds soap is about is the less the more, down to none at 255.)
			const marked = slip > 0 ? mixed[(vj > N - 1 ? N - 1 : vj) * N + (ui > N - 1 ? N - 1 : ui)] : 0;
			const mine = marked === 0 ? 0 : marked === 1 || ((soapKinds >> kind[p]) & 1) === 0 ? slip : (slip * (255 - marked)) / 254;
			// (A particle the soap holds altogether looks nothing up.)
			if (mine !== 0) {
				// A particle heavier than the liquid on both sides of it along gravity is a drop the grid
				// cannot see: let it sink. One lighter than both rises. A particle whose density lies between
				// the two sides sits on an interface the grid does resolve, stable or not, and is left to the
				// flow, so layers have to overturn by flowing and resting layers are not pushed apart.
				const below = mixture(x[p] + aheadX, y[p] + aheadY), above = mixture(x[p] - aheadX, y[p] - aheadY);
				const heavier = below > above ? below : above, lighter = above > 0 && below > 0 ? (below < above ? below : above) : heavier;
				if (below > 0 && density[p] > heavier) {
					const relative = (density[p] - heavier) / heavier;
					nx += mine * gx * relative; ny += mine * gy * relative;
				} else if (above > 0 && density[p] < lighter) {
					const relative = ((lighter - density[p]) / lighter) * (density[p] < light ? lighten : 1);
					nx -= mine * gx * relative; ny -= mine * gy * relative;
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
		{ const layer = job[J_LAYER]; useSet(layer); inHand = layer === 1 ? 1 : 0; }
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
		const calming = options.volumeCalm && options.volumeSeconds > 0, asked = calm[inHand].asked;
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
		if (emulsion.near !== 0) evenEmulsion(dt, sharp);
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
				if (calming) asked[c] = rhs[c] + divergence;
			}
		}
		if (calming) calmAsks(dt);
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
	 * (Record 85.) `projectBoth` for several bags: the pressure of every bag's liquid, the pressure of the liquid around them, every
	 * membrane's movement and the pushes between bags that touch (`touch`), in one solve. Bag 0 and its liquid are in hand at each solve.
	 */
	function projectBags(dt) {
		const count = bags.count;
		use(1); pressureOf(dt);
		if (ports.count > 0) {
			// (Pipes, record 86: one bag. What the ports ask of both liquids comes before the blocks and the membrane, as in `project` and `projectBoth`.)
			useBag(0); use(0); pressureOf(dt); bag.flow = 0; askPorts(dt);
			if (solids.on) { use(1); solidsAhead(dt); use(0); }
			wetNodes(); bagAhead(dt, false);
		} else {
			// (Record 86: what the blocks sweep out of the cells of the liquid around, as in `project`.)
			if (solids.on) solidsAhead(dt);
			for (let b = count - 1; b >= 0; b -= 1) { useBag(b); use(0); pressureOf(dt); bag.flow = 0; wetNodes(); bagAhead(dt, false); }
		}
		touchRows(true);
		const before = stats.iterations;
		if (!options.tension) { use(1); takeBack(); use(0); }
		const rough = options.tension || options.releaseRounds === 0 || !(options.probeTolerance > options.tolerance) ? options.tolerance : options.probeTolerance;
		let residual = solve(rough), rounds = 0;
		for (let round = 0; round < BAG_ROUNDS; round += 1) {
			let changed = 0;
			if (!options.tension && round < options.releaseRounds) { use(1); changed += letGo(); changed += takeBack(); use(0); }
			if (touch.count > 0) { for (let b = count - 1; b >= 0; b -= 1) { useBag(b); bagAfter(); } if (solids.on) { use(1); solidsFollow(); use(0); } changed += touchesChange(); }
			if (changed === 0) break;
			residual = solve(rough); rounds += 1;
		}
		if (residual > options.tolerance) residual = solve(options.tolerance);
		// (Record 86: the rows between blocks are settled with the pressure, as in `project`.)
		// (Where a membrane holds a block off, the rows between blocks change what the places ask, and the step is solved again for them too.)
		if (solids.on) { use(1); for (let round = 0; round < 3 && reviseRows(dt, round === 2); round += 1) if (solids.stiff || touch.count > 0) { touchRows(false); use(0); residual = solve(options.tolerance); use(1); } use(0); }
		for (let b = count - 1; b >= 0; b -= 1) { useBag(b); bagAfter(); }
		for (let round = 0; round < 3; round += 1) {
			let found = 0;
			for (let b = count - 1; b >= 0; b -= 1) { useBag(b); found += bagArrivals(dt) + bagSlips(); }
			if (touch.count > 0) found += touchesArrive(dt);
			if (found === 0) break;
			for (let b = count - 1; b >= 0; b -= 1) { useBag(b); bagAhead(dt, true); }
			touchRows(false);
			residual = solve(options.tolerance);
			for (let b = count - 1; b >= 0; b -= 1) { useBag(b); bagAfter(); }
		}
		// (Record 86: the solves since the rounds above (rows between blocks that changed, nodes that arrived) may have left
		// a place pulling, or one let go closing. Twice more at most.)
		if (touch.count > 0) {
			for (let round = 0; round < 2; round += 1) {
				if (solids.on) { use(1); solidsFollow(); use(0); }
				if (touchesChange() === 0) break;
				residual = solve(options.tolerance); rounds += 1;
				for (let b = count - 1; b >= 0; b -= 1) { useBag(b); bagAfter(); }
			}
		}
		use(1); pressureDone();
		if (solids.on) finishSolids(dt);
		if (touch.count > 0) nodesGiveWay();
		use(0);
		for (let b = count - 1; b >= 0; b -= 1) { useBag(b); pressureDone(); }
		keepTouches();
		if (rounds > bags.rounds) bags.rounds = rounds;
		stats.maxIterations = Math.max(stats.maxIterations, stats.iterations - before);
		stats.worstResidual = Math.max(stats.worstResidual, residual);
		if (residual > options.tolerance) stats.unconverged += 1;
	}

	/**
	 * A vapour takes `size` times the room of the liquid particle it was (record 40). `scatter` has laid every
	 * particle on the grids as one particle's worth; this lays the rest of each vapour particle beside it, weight by
	 * weight as `scatter` does. The cells then show more filling than fits, and the pressure makes the room
	 * (`project`: the drift it asks for). Nothing of this runs until a vapour is among the box's kinds.
	 *   `swollen` keeps how many particles' room the vapours of each set take beyond one each (0: the box's own liquid
	 * or a bag's, 1: the liquid around a bag): a bag's membrane encloses its liquid and that (`bagAhead`).
	 */
	const swollen = [0, 0];
	function swell() {
		const n = particles.n, several = job[J_SEVERAL] !== 0, sizes = byKind.size;
		const { x, y, vx, vy, cux, cuy, cvx, cvy, density, kind } = particles;
		const fineFill = fine.fill, fineMass = fine.mass;
		const uValue = U.value, uMass = U.mass, uVolume = U.volume, vValue = V.value, vMass = V.mass, vVolume = V.volume;
		const cellFill = cells.fill, cellMass = cells.mass;
		const share = 1 / PER_CELL, W = N + 1;
		let beyond = 0;
		for (let p = 0; p < n; p += 1) {
			const more = sizes[kind[p]] - 1;
			if (!(more > 0)) continue;
			beyond += more;
			const px = x[p] * PER_H, py = y[p] * PER_H, rho = density[p];
			const ui = Math.floor(px), ax = px - ui, hy = py - 0.5, hj = Math.floor(hy), ty = hy - hj;
			const r0 = hj < 0 ? 0 : hj, r1 = hj + 1 > N - 1 ? N - 1 : hj + 1;
			const vj = Math.floor(py), ay = py - vj, hx = px - 0.5, hi = Math.floor(hx), tx = hx - hi;
			const c0 = hi < 0 ? 0 : hi, c1 = hi + 1 > N - 1 ? N - 1 : hi + 1;
			{
				const w00 = more * (1 - ax) * (1 - ty), w10 = more * ax * (1 - ty), w01 = more * (1 - ax) * ty, w11 = more * ax * ty;
				const k00 = r0 * W + ui, k01 = r1 * W + ui, base = vx[p], sx = cux[p] * H, sy = cuy[p] * H, d0 = r0 - hy, d1 = r1 - hy;
				uVolume[k00] += w00; uMass[k00] += w00 * rho; uValue[k00] += w00 * rho * (base - sx * ax + sy * d0);
				uVolume[k00 + 1] += w10; uMass[k00 + 1] += w10 * rho; uValue[k00 + 1] += w10 * rho * (base + sx * (1 - ax) + sy * d0);
				uVolume[k01] += w01; uMass[k01] += w01 * rho; uValue[k01] += w01 * rho * (base - sx * ax + sy * d1);
				uVolume[k01 + 1] += w11; uMass[k01 + 1] += w11 * rho; uValue[k01 + 1] += w11 * rho * (base + sx * (1 - ax) + sy * d1);
			}
			{
				const w00 = more * (1 - tx) * (1 - ay), w10 = more * tx * (1 - ay), w01 = more * (1 - tx) * ay, w11 = more * tx * ay;
				const k00 = vj * N + c0, k10 = vj * N + c1, base = vy[p], sx = cvx[p] * H, sy = cvy[p] * H, d0 = c0 - hx, d1 = c1 - hx;
				vVolume[k00] += w00; vMass[k00] += w00 * rho; vValue[k00] += w00 * rho * (base + sx * d0 - sy * ay);
				vVolume[k10] += w10; vMass[k10] += w10 * rho; vValue[k10] += w10 * rho * (base + sx * d1 - sy * ay);
				vVolume[k00 + N] += w01; vMass[k00 + N] += w01 * rho; vValue[k00 + N] += w01 * rho * (base + sx * d0 + sy * (1 - ay));
				vVolume[k10 + N] += w11; vMass[k10 + N] += w11 * rho; vValue[k10 + N] += w11 * rho * (base + sx * d1 + sy * (1 - ay));
			}
			{
				const w00 = more * (1 - tx) * (1 - ty) * share, w10 = more * tx * (1 - ty) * share, w01 = more * (1 - tx) * ty * share, w11 = more * tx * ty * share;
				cellFill[r0 * N + c0] += w00; cellMass[r0 * N + c0] += w00 * rho;
				cellFill[r0 * N + c1] += w10; cellMass[r0 * N + c1] += w10 * rho;
				cellFill[r1 * N + c0] += w01; cellMass[r1 * N + c0] += w01 * rho;
				cellFill[r1 * N + c1] += w11; cellMass[r1 * N + c1] += w11 * rho;
			}
			if (!several) continue;
			const fx = x[p] * PER_SPACING - 0.5, fy = y[p] * PER_SPACING - 0.5, a0 = Math.floor(fx), b0 = Math.floor(fy), qx = fx - a0, qy = fy - b0;
			const e0 = a0 < 0 ? 0 : a0, e1 = a0 + 1 > FINE - 1 ? FINE - 1 : a0 + 1, f0 = (b0 < 0 ? 0 : b0) * FINE, f1 = (b0 + 1 > FINE - 1 ? FINE - 1 : b0 + 1) * FINE;
			const w00 = more * (1 - qx) * (1 - qy), w10 = more * qx * (1 - qy), w01 = more * (1 - qx) * qy, w11 = more * qx * qy;
			fineFill[f0 + e0] += w00; fineMass[f0 + e0] += w00 * rho;
			fineFill[f0 + e1] += w10; fineMass[f0 + e1] += w10 * rho;
			fineFill[f1 + e0] += w01; fineMass[f1 + e0] += w01 * rho;
			fineFill[f1 + e1] += w11; fineMass[f1 + e1] += w11 * rho;
		}
		swollen[inHand] = beyond;
	}
	/**
	 * Open space (record 40): the cells from the box's top, against gravity, down to the first cell that is mostly
	 * liquid. (Along the axis gravity mostly pulls along, as `faceUp` has it. A cell that holds a drop or two, or
	 * vapour alone, weighs less than SKY_UNDER of a cell full of water and is open space still: drops fall through
	 * it.) A vapour there is no longer held up by liquid: `liftSky` lets it rise instead of fall, and `exchangeHeat`
	 * cools it. Marked for the set in hand, at every step.
	 */
	const SKY_UNDER = 0.6 * LIQUIDS.water.density;
	/** A vapour in open space comes no closer to a wall than this (m): the drop it turns into has to get away from the wall, and one that lies on it hardly moves. */
	const SKY_CLEAR = 0.5 * SPACING;
	const sky = { cell: new Uint8Array(N * N), set: -1, upI: 0, upJ: 0 };
	function markSky(gx, gy) {
		const flags = sky.cell, mass = cells.mass;
		flags.fill(0); sky.set = -1; sky.upI = 0; sky.upJ = 0;
		if (!(Math.hypot(gx, gy) > 1e-9)) return;
		const upI = Math.abs(gx) > Math.abs(gy) ? (gx > 0 ? -1 : 1) : 0, upJ = upI !== 0 ? 0 : gy > 0 ? -1 : 1;
		sky.set = inHand; sky.upI = upI; sky.upJ = upJ;
		for (let line = 0; line < N; line += 1) {
			for (let down = 0; down < N; down += 1) {
				const along = upI + upJ > 0 ? N - 1 - down : down, c = upI !== 0 ? line * N + along : along * N + line;
				if (mass[c] >= SKY_UNDER) break;
				flags[c] = 1;
			}
		}
	}
	/**
	 * The vapour particles in open space, after `gather`: the grid has given each the fall of this step, as it gives a
	 * liquid's. They rise instead: the fall is taken back, and the particle's velocity goes towards SKY_RISE upward,
	 * most of the way in SKY_SETTLE. Its place follows by the same change. Liquid is not touched: a drop falls.
	 */
	function liftSky(dt, gx, gy) {
		const pull = Math.hypot(gx, gy);
		if (!(pull > 1e-9)) return;
		const n = particles.n, { x, y, vx, vy, kind } = particles, flags = sky.cell, sizes = byKind.size;
		const riseX = (-gx / pull) * SKY_RISE, riseY = (-gy / pull) * SKY_RISE, towards = Math.min(1, dt / SKY_SETTLE);
		const edge = SKY_CLEAR, top = SIZE - edge, rim = RADIUS - edge, rim2 = rim * rim;
		for (let p = 0; p < n; p += 1) {
			if (!(sizes[kind[p]] > 1)) continue;
			const i = Math.floor(x[p] * PER_H), j = Math.floor(y[p] * PER_H);
			if (!flags[(j < 0 ? 0 : j > N - 1 ? N - 1 : j) * N + (i < 0 ? 0 : i > N - 1 ? N - 1 : i)]) continue;
			const wasX = vx[p], wasY = vy[p], freeX = wasX - dt * gx, freeY = wasY - dt * gy;
			const nowX = freeX + towards * (riseX - freeX), nowY = freeY + towards * (riseY - freeY);
			vx[p] = nowX; vy[p] = nowY;
			let nx = x[p] + dt * (nowX - wasX), ny = y[p] + dt * (nowY - wasY);
			if (wall.round) {
				const ox = nx - CENTRE, oy = ny - CENTRE, o2 = ox * ox + oy * oy;
				if (o2 > rim2) { const back = rim / Math.sqrt(o2); nx = CENTRE + ox * back; ny = CENTRE + oy * back; }
				x[p] = nx; y[p] = ny;
			} else { x[p] = nx < edge ? edge : nx > top ? top : nx; y[p] = ny < edge ? edge : ny > top ? top : ny; }
		}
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
			job[J_N] = particles.n; job[J_LAYER] = setInHand; job[J_SEVERAL] = several ? 1 : 0; job[J_DT] = dt; job[J_GX] = gx; job[J_GY] = gy;
			job[J_DRIFT] = options.driftSeconds; job[J_REACH] = options.driftReach; job[J_SOAP] = soapNow(); job[J_LIGHT] = gas.any ? GAS_BELOW : 0; job[J_LIGHTEN] = options.gasRise; if (options.air) faceUp(gx, gy); job[J_AFFINE] = options.affine; job[J_DROPS] = options.dropsRest ? 1 : 0; job[J_ROUND] = 0;
			if (helped) together(1, PARTS);
			else if (options.pieces) for (let part = 0; part < PARTS; part += 1) piece(1, part);
			else scatter();
			if (gas.steam) swell();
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
						mixed[c] = (near & (near - 1)) !== 0 ? (emulsion.near !== 0 && (near & emulsion.near) !== 0 ? 1 + Math.round(254 * cells.soap[c]) : 1) : 0;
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
			else { floodAround(); if (gas.steam) markSky(gx, gy); else sky.set = -1; }
			const uValue = U.value, uMass = U.mass, uVolume = U.volume, vValue = V.value, vMass = V.mass, vVolume = V.volume;
			for (let k = 0; k < uValue.length; k += 1) uValue[k] = uVolume[k] > 0 ? uValue[k] / uMass[k] + dt * gx : 0;
			for (let k = 0; k < vValue.length; k += 1) vValue[k] = vVolume[k] > 0 ? vValue[k] / vMass[k] + dt * gy : 0;
			// (As with a bag in the air, the faces of the box's walls are set after the viscosity.)
			stats.viscousStages += applyViscosity(dt, gx, gy);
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
			job[J_N] = particles.n; job[J_LAYER] = setInHand;
			if (helped) together(2, STRETCHES);
			else if (options.pieces) for (let stretch = 0; stretch < STRETCHES; stretch += 1) piece(2, stretch);
			else gather(0, particles.n);
			if (which === 1 && sky.set === 1) liftSky(dt, gx, gy);
		}
		moveBag(dt); keepIn(false);
		use(1); keepAround(false); use(0);
		job[J_N] = particles.n; job[J_LAYER] = setInHand;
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

	/**
	 * The liquids that rub on the panes lose speed against the box (record 81; `options.paneFriction`), and their velocity
	 * fields with it. The box's own particles, and those around a bag. Grains, gases and what a lump holds do not rub.
	 */
	const rubBy = new Float64Array(MOST_KINDS);
	function rubOnPanes(dt) {
		// (What is kept of the speed over a step: 1 / (1 + rate x dt), the decay taken at the step's end. No exponential: the box
		// computes the same on every processor.)
		const keeps = 1 / (1 + options.paneFriction * dt);
		// (Record 88: so does the membrane of a bag of gas, BAG_GAS_RUB times as hard. Nothing else brings a balloon to rest: its gas
		// has no viscosity, and the water it lies on bears on it across, not along. One that had slipped out from under a block and
		// come up went along the water at 10 to 18 mm/s for twelve seconds, to the wall, faster than the water under it (2 to 4 mm/s):
		// the water that fills in behind it, a cell at a time, pushes it on. Rubbing as water does, it went on doing so; at four times
		// that it lies still after ten seconds. In the air it then falls to the floor of the box 15% slower. The membrane of a bag of
		// liquid is slowed by its liquid.)
		const rubber = 1 / (1 + BAG_GAS_RUB * options.paneFriction * dt);
		for (let b = 0; b < bags.count; b += 1) {
			const of = bagOf(b);
			if (!of.on || !of.gas) continue;
			const { n, wx, wy } = of;
			for (let k = 0; k < n; k += 1) { wx[k] *= rubber; wy[k] *= rubber; }
		}
		let any = false;
		for (let k = 0; k < kinds.length; k += 1) { const rubs = LIQUIDS[kinds[k].name].rubs === true; rubBy[k] = rubs ? keeps : 1; if (rubs) any = true; }
		// (Record 90, `paneViscosity`: a liquid with a viscosity rubs too, and every liquid 1 + viscosity / paneViscosity times as hard as water did.)
		if (options.paneViscosity > 0) {
			for (let k = 0; k < kinds.length; k += 1) {
				const of = LIQUIDS[kinds[k].name];
				if (of.grains || of.gas || !(of.rubs === true || kinds[k].viscosity > 0)) continue;
				rubBy[k] = 1 / (1 + options.paneFriction * (1 + kinds[k].viscosity / options.paneViscosity) * dt); any = true;
			}
		}
		if (!any) return;
		for (const set of bag.immersed ? [particles, inHand === 0 ? outer.particles : home.particles] : [particles]) {
			const { n, vx, vy, cux, cuy, cvx, cvy, kind } = set;
			for (let p = 0; p < n; p += 1) {
				const f = rubBy[kind[p]];
				if (f === 1) continue;
				// (Record 90: what rubs loses its speed against the box. With a grid that rides, the particle's speed along the box is the grid's and its own.)
				if (ring.rides) vx[p] = f * (vx[p] + ring.speed) - ring.speed; else vx[p] *= f;
				vy[p] *= f; cux[p] *= f; cuy[p] *= f; cvx[p] *= f; cvy[p] *= f;
			}
		}
		for (let b = 1; b < bags.count; b += 1) {
			const { n, vx, vy, cux, cuy, cvx, cvy, kind } = sets[b + 1].particles;
			for (let p = 0; p < n; p += 1) {
				const f = rubBy[kind[p]];
				if (f === 1) continue;
				vx[p] *= f; vy[p] *= f; cux[p] *= f; cuy[p] *= f; cvx[p] *= f; cvy[p] *= f;
			}
		}
	}

	/**
	 * (Record 85.) `stepBoth` for several bags: the liquid around them (which the helper threads share) and each bag with its liquid.
	 */
	function stepBags(dt, gx, gy) {
		let mark = performance.now(), now = mark;
		const several = kinds.length > 1 && options.driftSeconds > 0, sharp = options.surface === 'sharp';
		const helped = memory !== null && Atomics.load(ctl, ACTIVE) > 0, count = bags.count;
		const toGrids = (shared) => {
			for (const grid of [U, V]) { grid.value.fill(0); grid.mass.fill(0); grid.volume.fill(0); grid.rate.fill(0); }
			cells.fill.fill(0); cells.mass.fill(0); cells.viscosity.fill(0); cells.count.fill(0); cells.fluid.fill(0);
			if (several) { fine.fill.fill(0); fine.mass.fill(0); cells.kinds.fill(0); }
			job[J_N] = particles.n; job[J_LAYER] = setInHand; job[J_SEVERAL] = several ? 1 : 0; job[J_DT] = dt; job[J_GX] = gx; job[J_GY] = gy;
			job[J_DRIFT] = options.driftSeconds; job[J_REACH] = options.driftReach; job[J_SOAP] = soapNow(); job[J_LIGHT] = gas.any ? GAS_BELOW : 0; job[J_LIGHTEN] = options.gasRise; if (options.air) faceUp(gx, gy); job[J_AFFINE] = options.affine; job[J_DROPS] = options.dropsRest ? 1 : 0; job[J_ROUND] = 0;
			if (helped && shared) together(1, PARTS);
			else if (options.pieces) for (let part = 0; part < PARTS; part += 1) piece(1, part);
			else scatter();
			if (gas.steam) swell();
		};
		use(1); toGrids(true);
		// (Pipes, record 86: with one bag only. Which of the ports lie in it, as in `stepBoth`.)
		for (let b = count - 1; b >= 0; b -= 1) { useBag(b); use(0); toGrids(b === 0); shapeBag(); fillInBag(); if (b === 0 && ports.count > 0) portsInBag(); }
		// (Record 86: blocks lie in the liquid around the bags. They are taken off its grids before the bags are laid over them, and laid
		// over them after: both write the same faces.)
		if (solids.on) { use(1); raiseSolids(); use(0); }
		shapeAroundAll(); fillAround(around.seen, around.i0, around.i1, around.j0, around.j1);
		if (ports.count > 0) layPorts();
		if (solids.on) { use(1); solids.gx = gx; solids.gy = gy; laySolids(); fillAtSolids(); use(0); }
		findTouches(dt);
		now = performance.now(); spent.transfer += now - mark; mark = now;
		const ready = (liquidAround) => {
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
						mixed[c] = (near & (near - 1)) !== 0 ? (emulsion.near !== 0 && (near & emulsion.near) !== 0 ? 1 + Math.round(254 * cells.soap[c]) : 1) : 0;
					}
				}
			}
			for (let c = 0; c < N * N; c += 1) {
				cells.density[c] = cells.fill[c] > 0 ? cells.mass[c] / cells.fill[c] : LIQUIDS.water.density;
				const f = Math.min(1, cells.fill[c]);
				cells.distance[c] = f <= 0.5 ? 1 - Math.sqrt(2 * f) : Math.sqrt(2 * (1 - f)) - 1;
				cells.fluid[c] = (sharp ? cells.distance[c] < 0 : cells.count[c] > 0) && wall.inside[c] !== 0 ? 1 : 0;
			}
			if (!liquidAround) bagCells();
			else { floodAround(around.i0, around.i1, around.j0, around.j1); if (gas.steam) markSky(gx, gy); else sky.set = -1; }
			const uValue = U.value, uMass = U.mass, uVolume = U.volume, vValue = V.value, vMass = V.mass, vVolume = V.volume;
			for (let k = 0; k < uValue.length; k += 1) uValue[k] = uVolume[k] > 0 ? uValue[k] / uMass[k] + dt * gx : 0;
			for (let k = 0; k < vValue.length; k += 1) vValue[k] = vVolume[k] > 0 ? vValue[k] / vMass[k] + dt * gy : 0;
			stats.viscousStages += applyViscosity(dt, gx, gy);
			walls();
		};
		use(1); ready(true);
		for (let b = count - 1; b >= 0; b -= 1) { useBag(b); use(0); ready(false); }
		now = performance.now(); spent.viscosity += now - mark; mark = now;
		projectBags(dt);
		// (The liquid around: its closed faces near each membrane take that membrane's movement. `nearBag` reads what `extend` has just left.)
		use(1);
		extend(U);
		for (let b = count - 1; b >= 0; b -= 1) { useBag(b); nearBag(U); }
		extend(V);
		for (let b = count - 1; b >= 0; b -= 1) { useBag(b); nearBag(V); }
		walls();
		if (solids.on) slideAlongSolids();
		for (let b = count - 1; b >= 0; b -= 1) { useBag(b); slideAlongBag(); }
		for (let b = count - 1; b >= 0; b -= 1) { useBag(b); use(0); extend(U); nearBag(U); extend(V); nearBag(V); walls(); slideAlongBag(); }
		now = performance.now(); spent.pressure += now - mark; mark = now;
		const toParticles = (shared) => {
			job[J_N] = particles.n; job[J_LAYER] = setInHand;
			if (helped && shared) together(2, STRETCHES);
			else if (options.pieces) for (let stretch = 0; stretch < STRETCHES; stretch += 1) piece(2, stretch);
			else gather(0, particles.n);
		};
		use(1); toParticles(true);
		if (sky.set === 1) liftSky(dt, gx, gy);
		if (solids.on) { moveSolids(dt); keepOutOfSolids(0); }
		for (let b = count - 1; b >= 0; b -= 1) { useBag(b); use(0); toParticles(b === 0); moveBag(dt); keepIn(false); }
		use(1);
		for (let b = count - 1; b >= 0; b -= 1) { useBag(b); keepAround(false); }
		use(0);
		job[J_N] = particles.n; job[J_LAYER] = setInHand;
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
		// (`bagsJoint`: one bag in a liquid by the step of several, which it is the same to: the checks hold the two together.)
		// (Record 86: so is a bag with blocks beside it.)
		// (Record 88: and a bag of gas.)
		if (bags.count > 1 || (bag.immersed && (solids.on || options.bagsJoint || bag.gas))) { stepBags(dt, gx, gy); return; }
		// (Record 86: one bag whose last block was taken away steps as one bag again, and holds nothing off any more.)
		if (touch.count > 0) forgetTouches();
		if (bag.immersed) { stepBoth(dt, gx, gy); return; }
		// (Record 80: the lumps' speeds as the step begins, for the jolt it gives them.)
		if (bound.n > 0 && options.lumpBreak > 0) for (let b = 0; b < solids.count; b += 1) { bound.wasVx[b] = solids.vx[b]; bound.wasVy[b] = solids.vy[b]; }
		// (Record 43: air in the liquid that has come into a body of gas is the body's from here on.)
		if (options.atmosphere > 0 && bodies.started && !bag.on) settleGas(gx, gy);
		else { gas.alone = false; gas.lone = false; }
		const { n } = particles;
		let mark = performance.now(), now = mark;
		for (const grid of [U, V]) { grid.value.fill(0); grid.mass.fill(0); grid.volume.fill(0); grid.rate.fill(0); }
		if (ring.on) { ring.vValue.fill(0); ring.vMass.fill(0); ring.vVolume.fill(0); ring.fill.fill(0); ring.mass.fill(0); }
		cells.fill.fill(0); cells.mass.fill(0); cells.viscosity.fill(0); cells.count.fill(0); cells.fluid.fill(0);
		// (`gas.alone`: with an atmosphere, the air that has joined the box's kinds is all in the bodies of gas, and the liquid is one.)
		const several = kinds.length > 1 && options.driftSeconds > 0 && !gas.alone;
		if (several) { fine.fill.fill(0); fine.mass.fill(0); cells.kinds.fill(0); }
		const cellKinds = cells.kinds, mixed = cells.mixed;
		const uValue = U.value, uMass = U.mass, uVolume = U.volume, vValue = V.value, vMass = V.mass, vVolume = V.volume;
		job[J_N] = n; job[J_LAYER] = setInHand; job[J_SEVERAL] = several ? 1 : 0; job[J_DT] = dt; job[J_GX] = gx; job[J_GY] = gy;
		job[J_DRIFT] = options.driftSeconds; job[J_REACH] = options.driftReach; job[J_SOAP] = soapNow(); job[J_LIGHT] = gas.any ? GAS_BELOW : 0; job[J_LIGHTEN] = options.gasRise; if (options.air) faceUp(gx, gy); job[J_AFFINE] = options.affine; job[J_DROPS] = options.dropsRest ? 1 : 0; job[J_ROUND] = wall.round ? 1 : 0;
		// With helpers at work the two loops over the particles are shared out; `pieces` does the same on this thread alone, for the checks.
		const helped = memory !== null && Atomics.load(ctl, ACTIVE) > 0;
		// (Record 90: a box with a seam has loops of its own, which the helpers do not share.)
		if (ring.on) { scatterRing(); foldRing(); }
		else if (helped) together(1, PARTS);
		else if (options.pieces) for (let part = 0; part < PARTS; part += 1) piece(1, part);
		else scatter();
		if (grains.on) weighGrains();
		if (gas.steam) swell();
		if (wall.round) mirrorFill(n, gx, gy);
		if (wheel.on) { shapeWheel(); if (wheel.thin) forgetBehind(n); fillAtWheel(); }
		if (solids.on) { solids.gx = gx; solids.gy = gy; laySolids(); fillAtSolids(); }
		if (bag.on) { shapeBag(); fillInBag(); if (ports.count > 0) portsInBag(); }
		if (several && gas.lone) {
			// (Record 43, with an atmosphere: one liquid, and gas in it. Only what shares a cell with a gas is looked at for
			// the slip: the gas rises, and a drop among bubbles sinks.)
			const bits = gas.bits;
			for (let c = 0; c < N * N; c += 1) mixed[c] = (cellKinds[c] & bits) !== 0 ? 1 : 0;
		} else if (several) {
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
					mixed[c] = (near & (near - 1)) !== 0 ? (emulsion.near !== 0 && (near & emulsion.near) !== 0 ? 1 + Math.round(254 * cells.soap[c]) : 1) : 0;
				}
			}
		}
		if (ring.on && several && !gas.lone) mixedAcrossRing();
		if (grains.on) easeGrains();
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
		// (Open space is the box's own liquid's, or the liquid's around a bag: not a bag's.)
		if (gas.steam && !bag.on) markSky(gx, gy);
		else sky.set = -1;
		for (let k = 0; k < uValue.length; k += 1) uValue[k] = uVolume[k] > 0 ? uValue[k] / uMass[k] + dt * gx : 0;
		for (let k = 0; k < vValue.length; k += 1) vValue[k] = vVolume[k] > 0 ? vValue[k] / vMass[k] + dt * gy : 0;
		if (ring.on) unfoldRing();
		// (Record 70: which cells are sand, and what the stress they carry does to them in this step.)
		if (grains.on) { markGrains(); grainsToFaces(dt, true); }
		// The round wall is not the grid's edge. Its faces are left alone until the pressure has been
		// solved: set to zero only where the circle touches the edge, they pulled on a viscous liquid
		// there and nowhere else along the wall, which kept syrup at rest turning.
		// (Not with a bag: the floor's faces, at zero beside faces that carry gravity's pull of this step, sheared a viscous
		// liquid that lies on the floor as a blob, and syrup in a bag at rest kept turning at 12 mm/s. They are set after the viscosity.)
		if (ring.on) wallsRing(); else if (!wall.round && !bag.on) walls();
		now = performance.now(); spent.transfer += now - mark; mark = now;
		stats.viscousStages += applyViscosity(dt, gx, gy);
		if (ring.on) wallsRing(); else if (!wall.round) walls();
		now = performance.now(); spent.viscosity += now - mark; mark = now;
		project(dt);
		if (grains.on) settleGrains(dt, gx, gy);
		if (ring.on) extendRing(U); else extend(U);
		if (bag.on) nearBag(U);
		if (ring.on) extendRing(V); else extend(V);
		if (bag.on) nearBag(V);
		if (wall.round) slideAlongWall();
		else if (ring.on) wallsRing();
		else walls();
		if (wheel.on) slideAlongWheel();
		if (solids.on) slideAlongSolids();
		if (bag.on) slideAlongBag();
		now = performance.now(); spent.pressure += now - mark; mark = now;
		if (wheel.on) { wheel.wasX.set(particles.x.subarray(0, n)); wheel.wasY.set(particles.y.subarray(0, n)); }
		if (ring.on) { ringColumns(); gatherRing(0, n); }
		else if (helped) together(2, STRETCHES);
		else if (options.pieces) for (let stretch = 0; stretch < STRETCHES; stretch += 1) piece(2, stretch);
		else gather(0, n);
		if (sky.set === 0) liftSky(dt, gx, gy);
		if (wheel.on) { const cos = wheel.cos, sin = wheel.sin; turnWheel(dt); keepOut(dt, cos, sin, 0); }
		if (solids.on) { if (bound.n > 0 && options.lumpBreak > 0) noteJolts(); moveSolids(dt); if (bound.n > 0) carryBound(); keepOutOfSolids(0); }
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
		// (Record 85: a further bag's liquid is spread by the thread that runs the box.)
		const alone = setInHand > 1;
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
		if (ring.on) {
			// (Record 90: a cell in the first or the last column is deep only if the cells across the seam are full too.)
			const near = ring.near;
			for (let j = 0; j < N; j += 1) {
				for (let side = 0; side < 2; side += 1) {
					const c = j * N + (side === 0 ? 0 : N - 1), other = side === 0 ? N - 1 : 0, lift = side === 0 ? -near : near;
					if (!deep[c]) continue;
					for (let oy = j + lift - 1; oy <= j + lift + 1; oy += 1) if (oy >= 0 && oy < N && cells.fill[oy * N + other] < 0.9) { deep[c] = 0; break; }
				}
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
		if (ring.on) {
			// (Record 90, the pairs across the seam: a particle in the last column of buckets and one in the first, `shift` higher.)
			const lift = ring.shift, last = FINE - 1;
			for (let by = 0; by < FINE; by += 1) {
				for (let entry = starts[by * FINE + last], end = starts[by * FINE + last + 1]; entry < end; entry += 1) {
					const p = items[entry], px = x[p], py = y[p];
					if (!ringOpenAt(px, py)) continue;
					const row = Math.floor((py + lift) * PER_SPACING);
					for (let oy = row - 1; oy <= row + 1; oy += 1) {
						if (oy < 0 || oy > last) continue;
						for (let other = starts[oy * FINE], to = starts[oy * FINE + 1]; other < to; other += 1) {
							const q = items[other];
							const offX = px - (x[q] + SIZE), offY = py - (y[q] - lift), distance2 = offX * offX + offY * offY;
							if (distance2 >= rest2) continue;
							const distance = Math.sqrt(distance2);
							if (distance > 1e-6 * rest) { const scale = (0.5 * (rest - distance)) / distance, sx = scale * offX, sy = scale * offY; pushX[p] += sx; pushY[p] += sy; pushX[q] -= sx; pushY[q] -= sy; }
							else { const sx = 0.5 * (rest - distance) * (p > q ? 1 : -1); pushX[p] += sx; pushX[q] -= sx; }
						}
					}
				}
			}
		}
		// The rest is each particle's own business (it reads its neighbours and writes itself), so helpers share it.
		job[J_N] = n; job[J_REST] = options.separation; job[J_STRENGTH] = options.separationStrength; job[J_ROUND] = wall.round ? 1 : 0; job[J_LAYER] = setInHand;
		const helped = memory !== null && Atomics.load(ctl, ACTIVE) > 0;
		if (helped && !alone && !ring.on) { together(3, STRETCHES); if (grains.on) holdGrains(); together(4, STRETCHES); }
		else if (options.pieces) { for (let stretch = 0; stretch < STRETCHES; stretch += 1) piece(3, stretch); if (grains.on) holdGrains(); for (let stretch = 0; stretch < STRETCHES; stretch += 1) piece(4, stretch); }
		else { settle(0, n); if (grains.on) holdGrains(); shift(0, n); }
	}

	/**
	 * How far particles `from` to `to` are to move: what their neighbours push (`pushX`, `pushY`), the
	 * push of the images in a wall close by, nothing out of the liquid's surface, a quarter spacing at most.
	 */
	function settle(from, to) {
		const { x, y } = particles;
		const rest = job[J_REST] * SPACING, rest2 = rest * rest, limit = 0.25 * SPACING, strength = job[J_STRENGTH];
		const { starts, items, home, shiftX, shiftY, pushX, pushY, deep } = pairs;
		const round = job[J_ROUND] !== 0, close2 = (RADIUS - rest) ** 2, ringOn = ring.on;
		for (let p = from; p < to; p += 1) {
			const px = x[p], py = y[p];
			const wallX = px < 0.5 * SIZE ? 0 : SIZE, wallY = py < 0.5 * SIZE ? 0 : SIZE;
			// (Record 90: where the seam is open no wall is there, and the neighbours across it have pushed already. See `separate`.)
			const nearX = Math.abs(px - wallX) < rest && !(ringOn && ringOpenAt(px, py)), nearY = Math.abs(py - wallY) < rest;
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
				// (Record 90: beside the open seam the neighbours across it have images in the floor or the lid too. Without them a
				// particle on the floor in the first or the last column was pushed otherwise than one in the middle of the box.)
				if (ringOn && nearY && (bx === 0 || bx === FINE - 1) && ringOpenAt(px, py)) {
					const lift = ring.shift, side = bx === 0 ? -1 : 1, column = bx === 0 ? FINE - 1 : 0, row = Math.floor((py + side * lift) * PER_SPACING);
					for (let oy = row - 1; oy <= row + 1; oy += 1) {
						if (oy < 0 || oy > FINE - 1) continue;
						for (let entry = starts[oy * FINE + column], to = starts[oy * FINE + column + 1]; entry < to; entry += 1) {
							const q = items[entry];
							const offX = px - (x[q] + side * SIZE), offY = py - (2 * wallY - (y[q] - side * lift)), distance2 = offX * offX + offY * offY;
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
				if (ringOn) sampleRing(cells.fill, N, N, 0.5, 0.5, px, py); else sample(cells.fill, N, N, 0.5, 0.5, px, py);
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
		const round = job[J_ROUND] !== 0, rim = RADIUS - 1e-6, rim2 = rim * rim, ringOn = ring.on;
		for (let p = from; p < to; p += 1) {
			if (shiftX[p] === 0 && shiftY[p] === 0) continue;
			let nx, ny;
			if (ringOn) {
				// (Record 90. The push is what the particle moves by; where it comes to lie may be across the seam.)
				nx = x[p] + shiftX[p]; ny = Math.min(SIZE - 1e-6, Math.max(1e-6, y[p] + shiftY[p]));
				const ax = nx - x[p], ay = ny - y[p];
				vx[p] += cux[p] * ax + cuy[p] * ay; vy[p] += cvx[p] * ax + cvy[p] * ay;
				if (nx >= SIZE || nx < 0) { throughRing(nx, ny, true); nx = ring.at[0]; ny = ring.at[1]; }
				x[p] = nx; y[p] = ny;
				continue;
			}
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
	/**
	 * Gases (record 37). Air is a liquid of the table like the others, a tenth as dense as water and without
	 * viscosity: the pressure, the pipes and the slip treat its particles as they treat every particle. What
	 * makes it air is decided here:
	 *   with `options.air`, an inlet draws air through the share of its disc that lies in open space
	 * (`askPorts`, `drawAir`), at the pump's rate and without taking a particle for it, and an outlet lets
	 * it out as particles;
	 *   a particle of air that has no liquid in the cell one cell up from it, against gravity, has reached
	 * open space and is taken out of the box (`releaseGas`, once an update). Under a wall, under the bag or
	 * without gravity it stays. So does the air a bag holds.
	 * A kind joins the box's kinds when it is first asked for (`kindOf`): until then a box with `air` on
	 * computes what it computes without, bit for bit.
	 */
	const gas = { any: false, steam: false, known: -1, released: 0, drawn: 0, upI: 0, upJ: 0, alone: false, lone: false, bits: 0, airKind: -1 };
	const gasKind = new Uint8Array(MOST_KINDS);
	/**
	 * (Record 89.) Soap. `oily`: the kinds it keeps in a liquid, as bits (oil); `held`: those and the liquids that dissolve it, whose
	 * slip it lessens (not gases, not grains). `near`: `oily` while the box carries soap, else 0 (`soapNow`). `expansion`: what
	 * those kinds expand by, a kelvin, on average. The rest: what `evenEmulsion` works with, a number a cell.
	 */
	const emulsion = { oily: 0, held: 0, near: 0, expansion: 0, sort: new Uint8Array(N * N), core: new Uint8Array(N * N), mark: new Uint8Array(N * N), weight: new Float64Array(N * N), warmSum: new Float64Array(N * N), warmRoom: new Float64Array(N * N) };
	/**
	 * (Record 89.) An emulsion is one liquid to the pressure. A face takes the pressure's push by what the particles next to it weigh,
	 * and a cell holds four: with oil and water stirred through one another, one face is lighter than the next, and the pressure,
	 * which holds the mean, lifts the one and sinks the other, a little at every step, whatever the viscosity (it is reckoned before
	 * the pressure). In a minute the oil stood at the top again and the water at the bottom, with no slip at all.
	 *   So the cells in which soap holds oil in its liquid weigh one weight: what the liquid of all of them weighs together (and,
	 * where the box has heat, less by as much as a cell is warmer than they are on average: what is warm still rises). Such a
	 * cell has oil and a liquid with soap among its own particles, and no gas and no grain (`core`); or more than half of the
	 * cells around it are such (a cell of four particles of one kind, in the middle of an emulsion). A face beside such a cell
	 * weighs what its two cells do, by as much as the soap is full.
	 *   A cell through which the two liquids' own surface runs is not one of them: it has a cell of oil alone on one side and a
	 * cell of the other liquid alone on the side across. Oil that lies on soapy water unstirred is weighed as it is without
	 * soap, face for face, also in a tilted box, where the surface runs through the cells in steps.
	 *   (Two earlier forms. With the one weight for every face within two cells of oil and soap, oil on soapy water in a tilted
	 * box, never stirred, turned over at 12 to 17 mm/s for good: the steps of its surface were weighed as a level. And with
	 * the weight of the liquid within two cells, in place of all of it, an emulsion kept turning over and came apart: what is
	 * a little lighter over five cells rose, and that never ended.)
	 */
	function evenEmulsion(dt, sharp) {
		const { kinds: kindsAt, soap, fill, mass, density: own, fluid } = cells, { sort, core, mark, weight } = emulsion;
		const oily = emulsion.oily, held = emulsion.held, other = held & ~oily;
		// What a cell holds of the kinds soap is about, and nothing else: 1 oil, 2 a liquid that dissolves soap, 3 both.
		let both = 0;
		for (let c = 0; c < N * N; c += 1) {
			const k = kindsAt[c], s = fluid[c] === 0 || k === 0 || (k & ~held) !== 0 ? 0 : ((k & oily) !== 0 ? 1 : 0) | ((k & other) !== 0 ? 2 : 0);
			sort[c] = s;
			if (s === 3 && soap[c] > 0) both = 1;
		}
		if (both === 0) return;
		let any = 0;
		for (let j = 0; j < N; j += 1) {
			for (let i = 0; i < N; i += 1) {
				const c = j * N + i;
				if (sort[c] !== 3 || !(soap[c] > 0)) { core[c] = 0; continue; }
				const left = i > 0 ? sort[c - 1] : 0, right = i < N - 1 ? sort[c + 1] : 0, below = j > 0 ? sort[c - N] : 0, above = j < N - 1 ? sort[c + N] : 0;
				core[c] = (left === 1 && right === 2) || (left === 2 && right === 1) || (below === 1 && above === 2) || (below === 2 && above === 1) ? 0 : 1;
				any |= core[c];
			}
		}
		if (any === 0) return;
		const warmOn = cells.warmOn[0] !== 0, warm = cells.warm;
		let m = 0, f = 0, warmth = 0, room = 0;
		for (let j = 0; j < N; j += 1) {
			for (let i = 0; i < N; i += 1) {
				const c = j * N + i;
				let on = core[c];
				if (on === 0 && sort[c] !== 0 && soap[c] > 0) {
					// (Of the cells around it, those there are: more than half.)
					let around = 0, cores = 0;
					for (let q = j > 0 ? j - 1 : 0, top = j < N - 1 ? j + 1 : N - 1; q <= top; q += 1) for (let r = i > 0 ? i - 1 : 0, end = i < N - 1 ? i + 1 : N - 1; r <= end; r += 1) { around += 1; cores += core[q * N + r]; }
					on = 2 * cores > around - 1 ? 1 : 0;
				}
				mark[c] = on;
				if (on === 0) continue;
				m += mass[c]; f += fill[c];
				if (warmOn && warm[c] === warm[c]) { warmth += fill[c] * warm[c]; room += fill[c]; }
			}
		}
		if (!(f > 0)) return;
		const all = m / f, mean = room > 0 ? warmth / room : 0, expands = emulsion.expansion;
		for (let c = 0; c < N * N; c += 1) weight[c] = mark[c] === 0 ? own[c] : warmOn && warm[c] === warm[c] ? all * (1 - expands * (warm[c] - mean)) : all;
		const { uOpen, vOpen } = wall;
		for (let j = 0; j < N; j += 1) {
			for (let i = 1; i < N; i += 1) {
				const left = j * N + i - 1, right = left + 1, k = j * (N + 1) + i, a = mark[left], b = mark[right];
				if ((a | b) === 0 || U.k[k] === 0) continue;
				const fa = fill[left], fb = fill[right];
				if (!(fa + fb > 0)) continue;
				const rho = U.volume[k] > 0 ? (U.mass[k] + U.imageMass[k]) / (U.volume[k] + U.imageVolume[k]) : near(left, right);
				const much = a === 0 ? soap[right] : b === 0 || soap[left] > soap[right] ? soap[left] : soap[right];
				U.k[k] = uOpen[k] * (dt / ((rho + much * ((weight[left] * fa + weight[right] * fb) / (fa + fb) - rho)) * H * H * across(sharp, left, right)));
			}
		}
		for (let j = 1; j < N; j += 1) {
			for (let i = 0; i < N; i += 1) {
				const below = (j - 1) * N + i, above = below + N, k = j * N + i, a = mark[below], b = mark[above];
				if ((a | b) === 0 || V.k[k] === 0) continue;
				const fa = fill[below], fb = fill[above];
				if (!(fa + fb > 0)) continue;
				const rho = V.volume[k] > 0 ? (V.mass[k] + V.imageMass[k]) / (V.volume[k] + V.imageVolume[k]) : near(below, above);
				const much = a === 0 ? soap[above] : b === 0 || soap[below] > soap[above] ? soap[below] : soap[above];
				V.k[k] = vOpen[k] * (dt / ((rho + much * ((weight[below] * fa + weight[above] * fb) / (fa + fb) - rho)) * H * H * across(sharp, below, above)));
			}
		}
	}
	/** The kinds whose slip soap lessens, for the threads (0 while the box carries none), and `emulsion.near` set to match. */
	function soapNow() {
		const on = solutes.live.includes(SOAP);
		emulsion.near = on ? emulsion.oily : 0;
		return on ? emulsion.held : 0;
	}
	/** By kind: its density, its expansion per kelvin, the warmth at which it boils (Infinity: never), the warmth under which a gas turns back into its liquid (-Infinity: never), and the most warmth a point of heat gives it. */
	const byKind = { density: new Float64Array(MOST_KINDS), expansion: new Float64Array(MOST_KINDS), boilAt: new Float64Array(MOST_KINDS), condenseUnder: new Float64Array(MOST_KINDS), cap: new Float64Array(MOST_KINDS), size: new Float64Array(MOST_KINDS).fill(1), heat: new Float64Array(MOST_KINDS).fill(1), fullAt: new Float64Array(MOST_KINDS).fill(Infinity), top: new Float64Array(MOST_KINDS).fill(Infinity), wispOf: new Int8Array(MOST_KINDS), dissolves: new Uint8Array(MOST_KINDS), bottom: new Float64Array(MOST_KINDS).fill(-Infinity), fusion: new Float64Array(MOST_KINDS), emptyAt: new Float64Array(MOST_KINDS).fill(-Infinity), meltAt: new Float64Array(MOST_KINDS).fill(Infinity), coldest: new Float64Array(MOST_KINDS) };
	const GAS_BELOW = 500;
	/** The place of a liquid or gas among the box's kinds: it joins them when it is first asked for. */
	function kindOf(name) {
		let index = kinds.findIndex((entry) => entry.name === name);
		if (index < 0) {
			if (!LIQUIDS[name]) throw new Error(`unknown liquid "${name}"`);
			if (kinds.length >= MOST_KINDS) throw new Error(`no more than ${MOST_KINDS} liquids in one box`);
			kinds.push({ name, density: LIQUIDS[name].density, viscosity: (options.viscosity[name] ?? LIQUIDS[name].viscosity) * options.viscosityScale });
			index = kinds.length - 1;
			markGases();
		}
		return index;
	}
	/** Whether anything freezes in this box (`options.freezing`; record 79). */
	function freezes() {
		return Boolean(options.freezing) && !wall.round && !(options.atmosphere > 0) && !bag.on;
	}
	/** The place of a kind's solid, or of a solid's liquid, among the box's kinds (it joins them when first asked for); -1 where the box holds too many kinds already. */
	function otherState(k) {
		const of = LIQUIDS[kinds[k].name], name = of.solid ?? of.melt, index = kinds.findIndex((entry) => entry.name === name);
		return index >= 0 ? index : kinds.length < MOST_KINDS ? kindOf(name) : -1;
	}
	/** Which of the box's kinds are gases. */
	function markGases() {
		const frozen = freezes();
		gasKind.fill(0); gas.any = false; gas.steam = false; gas.airKind = -1;
		emulsion.oily = 0; emulsion.held = 0; emulsion.expansion = 0;
		let soapy = 0;
		grainKind.fill(0); grains.on = false;
		kinds.forEach((entry, index) => {
			const of = LIQUIDS[entry.name] ?? {};
			if (of.grains) {
				if (wall.round || options.atmosphere > 0 || bag.on) throw new Error('sand does not go with the round wall, a bag or an atmosphere');
				grainKind[index] = 1; grains.on = true;
			}
			if (entry.name === 'air') gas.airKind = index;
			if (of.gas) { gasKind[index] = 1; gas.any = true; if (of.liquid) gas.steam = true; }
			byKind.density[index] = entry.density;
			byKind.dissolves[index] = of.dissolves ? 1 : 0;
			if (of.emulsifies) emulsion.oily |= 1 << index;
			if ((of.emulsifies || of.dissolves) && !of.gas && !of.grains) { emulsion.held |= 1 << index; soapy += 1; emulsion.expansion += ((of.expansion ?? 0) * options.expansion - emulsion.expansion) / soapy; }
			// (How many particles' room it takes, and how much of a liquid particle's heat it holds: a vapour is the liquid it was. Record 40.)
			byKind.size[index] = of.size ?? 1;
			// (Record 46: with an atmosphere a gas weighs nothing in a cell's heat. See `warmGas`.)
			byKind.heat[index] = of.of ? 0 : of.gas && !of.liquid ? (options.atmosphere > 0 && !bag.on ? 0 : GAS_HEAT) : 1;
			// (Record 45: a wisp, and the place among the kinds of the liquid it is the vapour of, plus one.)
			byKind.wispOf[index] = of.of ? kinds.findIndex((other) => other.name === of.of) + 1 : 0;
			byKind.expansion[index] = of.gas ? 0 : (of.expansion ?? 0) * options.expansion;
			byKind.boilAt[index] = options.boiling && of.vapour ? of.boil - options.ambient : Infinity;
			// (Record 40. `fullAt`: the warmth at which a particle of the liquid has taken its latent heat as well, and is vapour.
			// A vapour is liquid again when it has given that heat back, which leaves it at the boiling point. `top`: the
			// temperature a particle of the kind has at the most, whatever heat it holds: a liquid that boils, and its vapour,
			// are at the boiling point while they hold latent heat.)
			byKind.fullAt[index] = byKind.boilAt[index] + (of.latent ?? 0) * options.latent;
			byKind.condenseUnder[index] = of.gas && of.liquid ? LIQUIDS[of.liquid].boil - options.ambient : -Infinity;
			byKind.top[index] = of.gas && of.liquid ? LIQUIDS[of.liquid].boil - options.ambient : byKind.boilAt[index];
			// (The most warmth a point gives a liquid that does not boil in this box: up to its boiling point, if it has one.)
			byKind.cap[index] = of.boil !== undefined ? of.boil - options.ambient : HOTTEST - options.ambient;
			// (Record 79, with `freezing`. `bottom`: the freezing point, as a warmth. Under it a liquid's warmth is its temperature
			// less the heat of fusion it has given so far, and its solid's the temperature less all of that heat: the two are
			// on one scale. `emptyAt`: the warmth at which a liquid has given all of it and is solid; `meltAt`: the warmth at
			// which a solid has it back and is liquid. `coldest`: the least warmth a point cools the kind to.)
			const melts = frozen && of.melt ? LIQUIDS[of.melt] : null, sets = frozen && of.solid !== undefined;
			byKind.bottom[index] = sets ? of.freeze - options.ambient : melts ? melts.freeze - options.ambient : -Infinity;
			byKind.fusion[index] = sets ? of.fusion : melts ? melts.fusion : 0;
			byKind.emptyAt[index] = sets ? byKind.bottom[index] - of.fusion : -Infinity;
			byKind.meltAt[index] = melts ? byKind.bottom[index] : Infinity;
			byKind.coldest[index] = (sets || melts ? FROZEN_COLDEST - byKind.fusion[index] : COLDEST) - options.ambient;
		});
		gas.known = kinds.length;
	}
	/** Which neighbour of a cell lies up from it, against gravity: along the axis gravity mostly pulls along. None without gravity. */
	function faceUp(gx, gy) {
		gas.upI = 0; gas.upJ = 0;
		if (!(Math.hypot(gx, gy) > 1e-9)) return;
		if (Math.abs(gy) >= Math.abs(gx)) gas.upJ = gy < 0 ? 1 : -1; else gas.upI = gx < 0 ? 1 : -1;
	}
	/**
	 * Whether a cell without liquid lies in open space: no liquid in the three cells straight above it either (or the
	 * wall comes first). A gap a pump has drawn into the liquid is not open space: it has liquid over it.
	 */
	function openAbove(c, fluid) {
		if (gas.upI === 0 && gas.upJ === 0) return false;
		let i = c % N, j = (c - i) / N;
		for (let k = 0; k < 3; k += 1) {
			i += gas.upI; j += gas.upJ;
			if (i < 0 || i >= N || j < 0 || j >= N) return true;
			if (fluid[j * N + i]) return false;
		}
		return true;
	}
	/** Takes particle `p` of the set `s` out: the last one takes its place. */
	function drop(s, p) {
		const last = s.n - 1;
		if (p !== last) for (const name of particleArrays) s[name][p] = s[name][last];
		s.n = last;
	}
	/**
	 * What is dissolved (record 59; see `SOLUTES`). A particle of a liquid that dissolves it carries an amount of each part
	 * the box has (`solutes.live`) as it carries its warmth: it goes where the particle goes, through pipes too, and the
	 * particles of a cell and of neighbouring cells even it out (`exchangeSolutes`), in the three steps of the heat. Nothing
	 * of it is made or lost: what boils away leaves it in the cell for the liquid that comes, and a new particle (a drop
	 * of vapour turned back, a puff of air) carries none.
	 */
	/** Puts nothing in particle `p` of the set `s`: a particle that is new. */
	function bare(s, p) { for (const q of solutes.live) s[SOLUTE_FIELDS[q]][p] = 0; }
	/** What particle `p` carries, into the place `slot` of the pipes' queue; and back out of it. */
	function toPipe(s, p, slot) { for (const q of solutes.live) pipes.solutes[slot * MOST_SOLUTES + q] = s[SOLUTE_FIELDS[q]][p]; }
	function fromPipe(s, p, slot) { for (const q of solutes.live) s[SOLUTE_FIELDS[q]][p] = pipes.solutes[slot * MOST_SOLUTES + q]; }
	/** What a particle carries stays with the liquid when it boils away: it waits in its cell for one to take it. */
	function bequeath(s, p, c) {
		const held = solutes.held[inHand];
		for (const q of solutes.live) { held[c * MOST_SOLUTES + q] += s[SOLUTE_FIELDS[q]][p]; s[SOLUTE_FIELDS[q]][p] = 0; }
	}
	/** The place of a part among `SOLUTES`; the box carries it from now on. `value`, what is to be put in: 0 to 1. */
	function bringIn(name, value) {
		const q = SOLUTES.indexOf(name);
		if (q < 0) throw new Error(`unknown part "${name}"`);
		if (!(Number(value) >= 0 && Number(value) <= 1)) throw new Error('a part is put in as an amount from 0 to 1');
		if (!solutes.live.includes(q)) solutes.live.push(q);
		return q;
	}
	/** Puts `value` of a part into the liquids within `where`: a disc `{ x, y, radius }` or a rectangle `{ x0, x1, y0, y1 }`, of the named `kinds` or of all that dissolve. */
	function setSolute(name, value, where = {}) {
		// (Record 90: what holds oil in soapy water is reckoned cell by cell, and not across the seam yet.)
		if (ring.on && name === 'soap' && Number(value) > 0) throw new Error('soap and the seam (`ring`) do not go together yet');
		const field = SOLUTE_FIELDS[bringIn(name, value)], amount = Number(value);
		if (gas.known !== kinds.length) markGases();
		const { x: cx, y: cy, radius, x0 = -Infinity, x1 = Infinity, y0 = -Infinity, y1 = Infinity, kinds: only } = where;
		// (Record 91: along a box with a seam the place is the box's: a particle's place in the box, and the short way round to a disc's middle.)
		const ringOn = ring.on, gone = ring.offset;
		let count = 0;
		for (const set of [particles, outer.particles]) {
			for (let p = 0; p < set.n; p += 1) {
				const k = set.kind[p];
				if (!byKind.dissolves[k] || (only && !only.includes(kinds[k].name))) continue;
				let px = set.x[p];
				const py = set.y[p];
				if (ringOn) { px += gone; if (px >= SIZE) px -= SIZE; }
				let dx = px - cx;
				if (ringOn && radius !== undefined) dx -= SIZE * Math.round(dx / SIZE);
				if (radius !== undefined ? Math.hypot(dx, py - cy) > radius : px < x0 || px >= x1 || py < y0 || py >= y1) continue;
				set[field][p] = amount;
				count += 1;
			}
		}
		moves += 1;
		return count;
	}
	/** Takes everything dissolved out: of the particles, the pipes and the cells. What sugar had made heavier and thicker is as it was, and the box costs no more for it. */
	function clearSolutes() {
		if (gas.known !== kinds.length) markGases();
		const sugared = solutes.live.includes(SOLUTES.indexOf('sugar'));
		for (const set of [particles, outer.particles]) {
			for (let q = 0; q < MOST_SOLUTES; q += 1) set[SOLUTE_FIELDS[q]].fill(0);
			if (!sugared) continue;
			for (let p = 0; p < set.n; p += 1) {
				const k = set.kind[p];
				if (!byKind.dissolves[k]) continue;
				set.density[p] = byKind.density[k] * (1 - byKind.expansion[k] * set.warmth[p]);
				set.viscosity[p] = kinds[k].viscosity;
			}
		}
		pipes.solutes.fill(0); solutes.held[0].fill(0); solutes.held[1].fill(0);
		for (const set of sets) { set.cells.soap.fill(0); set.cells.warmOn[0] = 0; }
		solutes.live.length = 0;
		moves += 1;
	}
	/** What the box holds of each part it has: in all, in the liquids, in the pipes and left in cells; and the least and most in a particle. */
	function readSolutes() {
		if (gas.known !== kinds.length) markGases();
		const result = {};
		for (const q of solutes.live) {
			const field = SOLUTE_FIELDS[q];
			let liquid = 0, piped = 0, left = 0, count = 0, least = Infinity, most = -Infinity;
			for (const set of [particles, outer.particles]) {
				for (let p = 0; p < set.n; p += 1) {
					if (!byKind.dissolves[set.kind[p]]) continue;
					const value = set[field][p];
					liquid += value; count += 1;
					if (value < least) least = value;
					if (value > most) most = value;
				}
			}
			for (let pipe = 0; pipe < pipes.count; pipe += 1) for (let e = 0, held = pipes.length[pipe], first = pipes.head[pipe]; e < held; e += 1) piped += pipes.solutes[(pipe * CAPACITY + ((first + e) % CAPACITY)) * MOST_SOLUTES + q];
			for (let c = 0; c < N * N; c += 1) left += solutes.held[0][c * MOST_SOLUTES + q] + solutes.held[1][c * MOST_SOLUTES + q];
			result[SOLUTES[q]] = { total: liquid + piped + left, liquid, piped, left, least: count ? least : 0, most: count ? most : 0 };
		}
		return result;
	}
	/**
	 * What is dissolved, once an update and for the set in hand: the particles of each cell that dissolve it are summed
	 * up, neighbouring cells pass some on through the faces the walls leave open (`partSpread`), and each particle takes
	 * its share of that and drifts towards its cell's mean (`partEven`). So the amounts stay, to the rounding, and no
	 * particle leaves the range of those around it. Then what acts on what: acid and base cancel where one particle
	 * holds both, and it warms; two liquids that shine use each other up; sugar makes a particle heavier and thicker.
	 */
	function exchangeSolutes() {
		if (gas.known !== kinds.length) markGases();
		const s = particles, n = s.n, { x, y, kind, warmth, density, viscosity } = s, { at, sum, room, gain } = solutes, { uOpen, vOpen } = wall;
		const live = solutes.live, K = live.length, held = solutes.held[inHand], fields = live.map((q) => s[SOLUTE_FIELDS[q]]), dissolves = byKind.dissolves;
		sum.fill(0); room.fill(0); gain.fill(0);
		for (let p = 0; p < n; p += 1) {
			if (!dissolves[kind[p]]) { at[p] = -1; continue; }
			const i = Math.floor(x[p] * PER_H), j = Math.floor(y[p] * PER_H), c = (j < 0 ? 0 : j > N - 1 ? N - 1 : j) * N + (i < 0 ? 0 : i > N - 1 ? N - 1 : i);
			at[p] = c; room[c] += 1;
			for (let a = 0; a < K; a += 1) sum[c * K + a] += fields[a][p];
		}
		for (let c = 0; c < N * N; c += 1) if (room[c] > 0) for (let a = 0; a < K; a += 1) sum[c * K + a] /= room[c];
		const pass = Math.min(0.2, (options.partSpread * MACRO) / (H * H)), blend = Math.min(1, Math.max(options.partEven * MACRO, 4 * pass));
		const share = (c, d) => {
			const most = pass * (room[c] < room[d] ? room[c] : room[d]);
			for (let a = 0; a < K; a += 1) { const flow = most * (sum[d * K + a] - sum[c * K + a]); gain[c * K + a] += flow; gain[d * K + a] -= flow; }
		};
		for (let j = 0; j < N; j += 1) {
			for (let i = 0; i < N; i += 1) {
				const c = j * N + i;
				if (!(room[c] > 0)) continue;
				if (i < N - 1 && room[c + 1] > 0 && uOpen[j * (N + 1) + i + 1] > 0) share(c, c + 1);
				if (j < N - 1 && room[c + N] > 0 && vOpen[(j + 1) * N + i] > 0) share(c, c + N);
			}
		}
		// (Record 90: and through the seam where it is open, the last column with the first; with a shift, the nearest row across.)
		if (ring.on) {
			for (let j = 0; j < N; j += 1) {
				const row = j + ring.near;
				if (ring.open[j] === 0 || row < 0 || row > N - 1) continue;
				const c = j * N + N - 1, d = row * N;
				if (room[c] > 0 && room[d] > 0) share(c, d);
			}
		}
		// (What particles that boiled away left in a cell goes to those that are there now.)
		for (let c = 0; c < N * N; c += 1) {
			if (!(room[c] > 0)) continue;
			for (let a = 0; a < K; a += 1) { const slot = c * MOST_SOLUTES + live[a]; if (held[slot] !== 0) { gain[c * K + a] += held[slot]; held[slot] = 0; } }
		}
		// (Record 89: how much of the slip the soap of each cell takes away, for the steps of the next update: the mean of the cell's
		// liquid that dissolves it, over SOAP_FULL. A cell that has no such liquid, oil alone, is as soapy as the soapiest cell beside
		// it: the oil at the rim of soapy water is held by it.)
		const soapAt = live.indexOf(SOAP);
		if (soapAt >= 0) {
			const soap = cells.soap;
			for (let c = 0; c < N * N; c += 1) { const level = room[c] > 0 ? sum[c * K + soapAt] / SOAP_FULL : 0; soap[c] = level > 1 ? 1 : level > 0 ? level : 0; }
			for (let j = 0; j < N; j += 1) {
				for (let i = 0; i < N; i += 1) {
					const c = j * N + i;
					if (room[c] > 0) continue;
					let most = 0;
					if (i > 0 && room[c - 1] > 0 && soap[c - 1] > most) most = soap[c - 1];
					if (i < N - 1 && room[c + 1] > 0 && soap[c + 1] > most) most = soap[c + 1];
					if (j > 0 && room[c - N] > 0 && soap[c - N] > most) most = soap[c - N];
					if (j < N - 1 && room[c + N] > 0 && soap[c + N] > most) most = soap[c + N];
					soap[c] = most;
				}
			}
			// (And how warm the liquid that soap holds is in each cell, where there is heat in the box: see `evenEmulsion`.)
			if (heat.on) {
				const heldBits = emulsion.held, tops = byKind.top, lift = heat.lift, { warmSum, warmRoom } = emulsion, warm = cells.warm;
				warmSum.fill(0); warmRoom.fill(0);
				for (let p = 0; p < n; p += 1) {
					const k = kind[p];
					if (((heldBits >> k) & 1) === 0) continue;
					const i = Math.floor(x[p] * PER_H), j = Math.floor(y[p] * PER_H), c = (j < 0 ? 0 : j > N - 1 ? N - 1 : j) * N + (i < 0 ? 0 : i > N - 1 ? N - 1 : i), top = tops[k] + lift[c];
					warmSum[c] += warmth[p] < top ? warmth[p] : top; warmRoom[c] += 1;
				}
				for (let c = 0; c < N * N; c += 1) warm[c] = warmRoom[c] > 0 ? warmSum[c] / warmRoom[c] : NaN;
				cells.warmOn[0] = 1;
			} else cells.warmOn[0] = 0;
		} else cells.warmOn[0] = 0;
		for (let p = 0; p < n; p += 1) {
			const c = at[p];
			if (c < 0) continue;
			for (let a = 0; a < K; a += 1) { const field = fields[a]; field[p] += gain[c * K + a] / room[c] + blend * (sum[c * K + a] - field[p]); }
		}
		const of = (name) => { const a = live.indexOf(SOLUTES.indexOf(name)); return a < 0 ? null : fields[a]; };
		const acid = of('acid'), base = of('base');
		if (acid && base) {
			const heats = options.neutralHeat;
			let made = false;
			for (let p = 0; p < n; p += 1) {
				if (at[p] < 0) continue;
				const r = acid[p] < base[p] ? acid[p] : base[p];
				if (!(r > 0)) continue;
				acid[p] -= r; base[p] -= r;
				if (heats > 0) { warmth[p] += heats * r; made = true; }
			}
			if (made) heat.on = true;
		}
		const glowA = of('glowA'), glowB = of('glowB');
		if (glowA && glowB) {
			const rate = options.glowRate * MACRO;
			for (let p = 0; p < n; p += 1) {
				if (at[p] < 0 || !(glowA[p] > 0 && glowB[p] > 0)) continue;
				const r = Math.min(glowA[p], glowB[p], rate * glowA[p] * glowB[p]);
				glowA[p] -= r; glowB[p] -= r;
			}
		}
		const sugar = of('sugar');
		if (sugar) {
			const tops = byKind.top, lift = heat.lift;
			for (let p = 0; p < n; p += 1) {
				const c = at[p];
				if (c < 0) continue;
				const k = kind[p], top = tops[k] + lift[c], warm = warmth[p] < top ? warmth[p] : top, much = sugar[p] < 0 ? 0 : sugar[p], sweet = much > 1 ? 1 : much;
				density[p] = byKind.density[k] * (1 - byKind.expansion[k] * warm) * (1 + SUGAR_DENSE * (much > 1.5 ? 1.5 : much));
				viscosity[p] = kinds[k].viscosity + SUGAR_THICK * options.viscosityScale * sweet * sweet * sweet * sweet;
			}
		}
	}
	/** Puts the air an inlet has drawn in open space into its pipe. No particle is taken for it. */
	function drawAir(m) {
		const pipe = ports.pipe[m], air = kindOf('air');
		while (ports.air[m] >= AREA && pipes.length[pipe] < CAPACITY) {
			const slot = pipe * CAPACITY + (pipes.head[pipe] + pipes.length[pipe]) % CAPACITY;
			pipes.queue[slot] = air; pipes.warmth[slot] = 0; pipes.solutes.fill(0, slot * MOST_SOLUTES, (slot + 1) * MOST_SOLUTES);
			pipes.length[pipe] += 1; ports.passed[m * MOST_KINDS + air] += 1; ports.air[m] -= AREA; gas.drawn += 1;
		}
		if (ports.air[m] > 8 * AREA) ports.air[m] = 8 * AREA;
	}
	/**
	 * Heat (records 38 and 39). Every particle carries its `warmth`: kelvin above `options.ambient`. Nothing of
	 * this runs, and the box computes what it did before, until a point that warms or cools is set (`heat.set`).
	 * From then on, once an update and for the set in hand:
	 *   the points add their `power` (K/s) to the liquid within their discs, between COLDEST and HOTTEST;
	 *   heat passes between the cells that hold particles, through faces the walls leave open, at
	 * `options.conduction`, and the particles of a cell drift to its mean at the rate that belongs to half a cell;
	 *   a liquid's density follows its temperature: lighter by the liquid's `expansion` per kelvin. The pressure
	 * already works with each particle's own density, so warm liquid rises without anything else.
	 * A particle of air counts as GAS_HEAT of a liquid's in a cell's heat: it takes its neighbours' temperature and
	 * hardly changes theirs.
	 *   Boiling (record 39, and as record 40 left it). `warmth` is the heat a particle holds, and its temperature
	 * only up to the boiling point: a liquid at its boiling point takes its latent heat on top (`latent`, in the
	 * kelvin it would warm the liquid by) and is vapour when it has all of it (`fullAt`). A point of heat warms the
	 * liquid in its disc to the boiling point and pools what it gives beyond that for the particles nearest to
	 * boiling, so bubbles form at a few places and no faster than the point's heat pays for. A vapour particle is
	 * the liquid particle it was: as heavy, `size` times as large (`swell`), with the same heat. It gives heat to
	 * cooler liquid around it as anything at the boiling point does, and is liquid again, at the boiling point, when
	 * the latent heat is gone. So what boils and turns back neither makes heat nor loses any.
	 *   No more boils than there is room for: the box is closed (BOX_FULL), and a bag takes what its membrane takes.
	 *   A vapour that has come out of the liquid rises through open space (`markSky`, `liftSky`) and gives its heat
	 * away there, to the lid above all (SKY_COOLS, LID_COOLS). `heat.lost` is the sum of it, in kelvin of one
	 * particle: the only heat that leaves the box. Then it is liquid again, and falls. `heat.escaped` counts those,
	 * `heat.condensed` the ones that turned back within the liquid, and `heat.held` the times a particle had its
	 * latent heat and found no room.
	 */
	const heat = {
		on: false, count: 0, boiled: 0, condensed: 0, escaped: 0, held: 0, lost: 0, walled: 0, rested: 0, vented: 0, list: new Int32Array(CAPACITY),
		/** The room's temperature the warmths are counted from (`roomChanged`), and the liquid's area in a sealed box as it was (`squeezeGas`). */
		ambient: NaN, liquidWas: NaN,
		x: new Float64Array(MOST_HEATERS), y: new Float64Array(MOST_HEATERS), radius: new Float64Array(MOST_HEATERS), power: new Float64Array(MOST_HEATERS), reached: new Int32Array(MOST_HEATERS), bag: new Uint8Array(MOST_HEATERS),
		sum: new Float64Array(N * N), room: new Float64Array(N * N), gain: new Float64Array(N * N), at: new Int16Array(CAPACITY), tuned: NaN,
		/** How far the boiling point lies over that at the atmosphere's pressure (K), by cell: the same in all of them, by `gauge`, the pressure of the box's gas over the atmosphere's (see `liftBoiling`). Zero without an atmosphere. Record 45. */
		lift: new Float64Array(N * N), lifted: false, gauge: 0,
		/** Record 79. `frozen`, `melted`: how many particles have turned solid, and liquid again. `lumpy`: the cells that hold grains of lumps (`lumps`: some do). `icy`: how many loose grains of a solid a cell holds. `turn`: the lump that takes grains in next. `seedWait`: updates until a new lump is tried again. */
		frozen: 0, melted: 0, lumpy: new Uint8Array(N * N), lumps: false, icy: new Uint8Array(N * N), turn: 0, seedWait: 0, pairTurn: 0, handWait: 0
	};
	function setHeat(list) {
		if (!Array.isArray(list)) throw new Error('heat.set takes a list of points');
		if (ring.on && list.length > 0) throw new Error('points of heat and the seam (`ring`) do not go together yet');
		if (list.length > MOST_HEATERS) throw new Error(`at most ${MOST_HEATERS} points of heat`);
		list.forEach((point, index) => {
			const x = Number(point.x), y = Number(point.y), radius = Number(point.radius), power = Number(point.power) || 0;
			if (!Number.isFinite(x + y + radius)) throw new Error('a point of heat needs x, y and radius in metres, and a power in kelvin per second (negative cools)');
			heat.x[index] = Math.min(SIZE, Math.max(0, x)); heat.y[index] = Math.min(SIZE, Math.max(0, y));
			heat.radius[index] = Math.min(10 * H, Math.max(0.5 * SPACING, radius)); heat.power[index] = Math.min(1000, Math.max(-1000, power));
			// (`bag`: the point sits in the bag, at the middle of what its membrane encloses, and warms only what the bag holds.)
			if (point.bag && bag.on && bag.gas) throw new Error('a point of heat does not sit in a bag of gas yet');
			heat.bag[index] = point.bag ? 1 : 0;
			if (heat.power[index] !== 0) heat.on = true;
		});
		heat.count = list.length;
	}
	/**
	 * A gas's temperature (record 46). Every sealed body has one, as its `warmth`: the kelvins its gas is over the box's
	 * own temperature (`ambient`), summed over its amount (Pa m^2 K). A gas pushes with its amount times its absolute
	 * temperature over the box's: `amount + warmth / (ambient + 273.15)`. That is what a body's row asks an area for, what
	 * the boiling point reads the box's pressure from, and what a pump's volume is counted in. So a body that is warmed
	 * grows, and where it cannot grow, in a sealed box, its pressure rises: 27% from 20 to 100 degrees.
	 *   The warmth goes with the gas: shared out with the amount where a body comes apart or bodies join (`markBodies`),
	 * with the air and the wisps a body sheds into the liquid (they are as warm as it was) and takes back (`settleGas`), and
	 * with what is drawn out of it. Vapour comes in at the boiling point. The air outside is at the box's temperature,
	 * and so is the air that comes from it.
	 *   Once an update (`warmGas`, in `exchangeHeat`) a sealed body's temperature goes towards the mean of the liquid
	 * cells along it: as if the heat crossed the surface at GAS_WARMS metres a second, so a small bubble follows its
	 * liquid at once and the air over the liquid of a box in a few seconds. And a point of heat warms (or cools) the gas
	 * in its disc as it does the liquid: its power, by the share of the body's cells that lie in the disc.
	 *   A gas weighs nothing in the box's heat: its temperature follows what it touches and takes no heat from it. (Air
	 * holds a few thousandths of the heat of as much water.) So with an atmosphere a particle of air counts for nothing
	 * in a cell's mean either, where without one it counts GAS_HEAT; and the walls give a gas no heat and take none, as
	 * they do with the liquid. Nor is a gas warmed by being pressed.
	 */
	const GAS_WARMS = 0.02;
	/**
	 * The box's own temperature (record 50; `options.walls`, a speed in m/s). The box is at `ambient`, and so is the air
	 * outside it. Once an update the liquid of every cell that lies along the box's own wall (`wall.touch`), or along the
	 * air outside, goes towards that temperature as if its heat crossed there at that speed; what it gives up has left the
	 * box (`heat.lost`, and `heat.walled` for this part of it). A sealed body of gas goes towards the wall it touches as it
	 * goes towards the liquid along it, the wall counting `walls` over WALLS_EVEN times as much per length (`warmGas`). And a
	 * gas that a wall or a cold point has cooled holds no more vapour than its temperature lets it (Clausius and Clapeyron
	 * again): what is beyond that turns back within a fifth of a second (STEAM_FOGS, in `exchangeSteam`), as drops under the
	 * wall above where the body has one, or into the liquid along it, and its latent heat has left the box. Neither a bag's
	 * membrane nor the wheel passes heat, as before: with a bag in the liquid, the liquid around it goes towards the walls and
	 * the air over it, and the bag's own liquid keeps its heat. What a pipe holds goes towards the box's temperature as a
	 * liquid one cell deep along a wall would. With everything within HEAT_RESTS kelvin of the box's temperature, no point of
	 * heat at work and no vapour left, what is left fades within HEAT_FADES seconds (a kelvin's difference would otherwise
	 * take minutes to go), and below HEAT_ENDS the heat stops being computed until a point is set again (`heat.rested`).
	 */
	const WALLS_EVEN = 0.005, STEAM_FOGS = 5, HEAT_RESTS = 1, HEAT_FADES = 1, HEAT_ENDS = 0.005;
	/**
	 * Record 66, `gasHeat`. A gas holds little heat: by the area it takes at the atmosphere's pressure, GAS_PER_LIQUID of
	 * what water holds (air's 1.2 kg/m^3 x 1005 J/kg K over water's 998 x 4182). What a body takes from the liquid along it
	 * to warm, that liquid loses, and what it gives, the liquid gains (`gasTook`, by body, in kelvin of one particle).
	 */
	const GAS_PER_LIQUID = 2.89e-4, gasTook = new Float64Array(BODY_ROW);
	/** And a sealed box's gas warms as it is squeezed (cools as it is let out): the liquid that a pump or the faucet adds leaves it less room, and T V^0.4 stays, as for air that has no time to give the heat away. */
	function squeezeGas() {
		const { n, kind } = particles;
		let liquid = 0;
		for (let p = 0; p < n; p += 1) if (!gasKind[kind[p]]) liquid += AREA;
		const was = heat.liquidWas, box = wall.round ? Math.PI * RADIUS * RADIUS : SIZE * SIZE, left = box - liquid;
		heat.liquidWas = liquid;
		if (!(was >= 0) || liquid === was || !(left > 0.02 * box) || !bodies.started) return;
		const by = Math.max(-0.05, Math.min(0.05, (0.4 * (liquid - was)) / left));
		const { state, amount, warmth } = bodies, kelvin = options.ambient + 273.15, coldest = COLDEST - options.ambient, hottest = HOTTEST - options.ambient;
		for (let b = 1; b <= bodies.count; b += 1) {
			if (state[b] !== 0 || !(amount[b] > 0)) continue;
			const now = warmth[b] / amount[b];
			warmth[b] = amount[b] * Math.max(Math.min(now, coldest), Math.min(Math.max(now, hottest), now + (kelvin + now) * by));
		}
	}
	function warmGas() {
		if (!bodies.started) return;
		const { state, amount, warmth, cellsIn, geometric, label, edgeCell, edgeBody, liquidSum, liquidFaces, inDisc } = bodies, { sum, room } = heat, count = bodies.count;
		const coldest = COLDEST - options.ambient, hot = HOTTEST - options.ambient;
		// Towards the liquid along it. (The faces between a sealed body and the liquid, as `askBodies` listed them in the last step.)
		liquidSum.fill(0, 0, count + 1); liquidFaces.fill(0, 0, count + 1);
		for (let e = 0; e < bodies.edges; e += 1) { const c = edgeCell[e]; if (room[c] > 0) { const b = edgeBody[e]; liquidSum[b] += sum[c]; liquidFaces[b] += 1; } }
		// (Record 50: and towards the box's own wall along it, which is at the box's temperature: a warmth of zero.)
		const byWall = options.walls > 0 ? (GAS_WARMS * options.walls) / WALLS_EVEN : 0, walled = bodies.walled;
		for (let b = 1; b <= count; b += 1) {
			if (state[b] !== 0 || !(amount[b] > 0)) continue;
			if (byWall > 0 && walled[b] > 0) {
				const was = warmth[b] / amount[b], has = geometric[b], fromLiquid = GAS_WARMS * liquidFaces[b], fromWall = byWall * walled[b], all = fromLiquid + fromWall;
				const towards = liquidFaces[b] > 0 ? (fromLiquid * (liquidSum[b] / liquidFaces[b])) / all : 0, share = has > 0 ? 1 - Math.exp((-all * H * MACRO) / has) : 1;
				warmth[b] = amount[b] * (was + share * (towards - was));
				if (options.gasHeat && liquidFaces[b] > 0) gasTook[b] = (amount[b] * share * (fromLiquid / all) * (liquidSum[b] / liquidFaces[b] - was) * GAS_PER_LIQUID) / (REAL_AIR * AREA);
				continue;
			}
			if (!(liquidFaces[b] > 0)) continue;
			const was = warmth[b] / amount[b], has = geometric[b], share = has > 0 ? 1 - Math.exp((-GAS_WARMS * liquidFaces[b] * H * MACRO) / has) : 1;
			warmth[b] = amount[b] * (was + share * (liquidSum[b] / liquidFaces[b] - was));
			if (options.gasHeat) gasTook[b] = (amount[b] * share * (liquidSum[b] / liquidFaces[b] - was) * GAS_PER_LIQUID) / (REAL_AIR * AREA);
		}
		if (options.gasHeat) {
			for (let e = 0; e < bodies.edges; e += 1) { const c = edgeCell[e], b = edgeBody[e]; if (room[c] > 0 && state[b] === 0 && liquidFaces[b] > 0) heat.gain[c] -= gasTook[b] / liquidFaces[b]; }
			gasTook.fill(0, 0, count + 1);
		}
		// The points of heat: the gas of the sealed bodies whose cells have their middles in a point's disc.
		for (let h = 0; h < heat.count; h += 1) {
			const add = heat.power[h] * MACRO;
			if (add === 0) continue;
			const hx = heat.x[h], hy = heat.y[h], r = heat.radius[h], r2 = r * r;
			const i0 = Math.max(0, Math.floor((hx - r) * PER_H)), i1 = Math.min(N - 1, Math.floor((hx + r) * PER_H)), j0 = Math.max(0, Math.floor((hy - r) * PER_H)), j1 = Math.min(N - 1, Math.floor((hy + r) * PER_H));
			let any = false;
			for (let j = j0; j <= j1; j += 1) {
				for (let i = i0; i <= i1; i += 1) {
					const b = label[j * N + i];
					if (!(b > 0) || state[b] !== 0) continue;
					const dx = (i + 0.5) * H - hx, dy = (j + 0.5) * H - hy;
					if (dx * dx + dy * dy > r2) continue;
					if (!any) { inDisc.fill(0, 0, count + 1); any = true; }
					inDisc[b] += 1;
				}
			}
			if (!any) continue;
			for (let b = 1; b <= count; b += 1) {
				if (!(inDisc[b] > 0) || !(amount[b] > 0)) continue;
				// (As with the liquid: a point does not cool what is colder than COLDEST already, nor warm what is hotter than HOTTEST.)
				const was = warmth[b] / amount[b], now = was + add * (inDisc[b] / cellsIn[b]);
				warmth[b] = amount[b] * (add < 0 ? (now < coldest ? (was < coldest ? was : coldest) : now) : now > hot ? (was > hot ? was : hot) : now);
			}
		}
	}
	function exchangeHeat() {
		// (The tables by kind follow the options that go into them, which a handle may change while the box runs.)
		const tuned = options.expansion + 1e3 * options.ambient + (options.boiling ? 1e6 : 0) + 1e7 * options.latent + (options.atmosphere > 0 && !bag.on ? 3e6 : 0) + (options.freezing ? 2e5 : 0);
		if (gas.known !== kinds.length || heat.tuned !== tuned) { markGases(); heat.tuned = tuned; }
		const s = particles, n = s.n, { x, y, kind, warmth, density, viscosity } = s, at = heat.at, list = heat.list;
		const { sum, room, gain } = heat, { uOpen, vOpen } = wall;
		const caps = byKind.cap, tops = byKind.top, boilAt = byKind.boilAt, fullAt = byKind.fullAt, sizes = byKind.size;
		// (Record 79: see `markGases`. Without `freezing` no kind has a `bottom`, and every sum below is what it was.)
		const bottoms = byKind.bottom, fusions = byKind.fusion, emptyAt = byKind.emptyAt, meltAt = byKind.meltAt, colds = byKind.coldest, frozen = freezes();
		// (Record 45, with an atmosphere: what boils is gas from there on, and the boiling point follows the pressure of the box's gas.
		// Without one `lift` is zero everywhere, and every sum below is what it was.)
		const vaporous = options.atmosphere > 0 && !bag.on, lift = heat.lift, hot = HOTTEST - options.ambient;
		if (vaporous) { liftBoiling(); heat.lifted = true; } else if (heat.lifted) { lift.fill(0); heat.gauge = 0; heat.lifted = false; }
		const cellOf = (p) => { const i = Math.floor(x[p] * PER_H), j = Math.floor(y[p] * PER_H); return (j < 0 ? 0 : j > N - 1 ? N - 1 : j) * N + (i < 0 ? 0 : i > N - 1 ? N - 1 : i); };
		// (The middle of the bag, for the points that sit in it: of the area within its membrane. And the membrane's area and length.)
		let middleX = 0, middleY = 0, bagArea = 0, bagAround = 0;
		if (bag.on) {
			const { n: nodes, x: bx, y: by } = bag, ox = bx[0], oy = by[0];
			let twice = 0, sx = 0, sy = 0;
			for (let k = 0; k < nodes; k += 1) { const next = k + 1 < nodes ? k + 1 : 0, ax = bx[k] - ox, ay = by[k] - oy, cx = bx[next] - ox, cy = by[next] - oy, cross = ax * cy - cx * ay; twice += cross; sx += (ax + cx) * cross; sy += (ay + cy) * cross; bagAround += Math.hypot(bx[next] - bx[k], by[next] - by[k]); }
			middleX = twice > 0 ? ox + sx / (3 * twice) : ox; middleY = twice > 0 ? oy + sy / (3 * twice) : oy; bagArea = 0.5 * Math.abs(twice);
		}
		for (let h = 0; h < heat.count; h += 1) {
			if (heat.bag[h] && bag.on) { if (inHand !== 0) continue; heat.x[h] = middleX; heat.y[h] = middleY; }
			const hx = heat.x[h], hy = heat.y[h], r2 = heat.radius[h] * heat.radius[h], add = heat.power[h] * MACRO;
			let reached = 0, pool = 0, waiting = 0;
			if (add !== 0) for (let p = 0; p < n; p += 1) {
				const dx = x[p] - hx, dy = y[p] - hy, k = kind[p];
				if (dx * dx + dy * dy > r2 || gasKind[k]) continue;
				const was = warmth[p], now = was + add;
				reached += 1;
				// (A point never cools what is colder than COLDEST already.)
				if (add < 0) { const least = colds[k]; warmth[p] = now < least ? (was < least ? was : least) : now; continue; }
				if (fullAt[k] < Infinity) {
					// A liquid that boils is warmed to its boiling point. What the point gives beyond that is latent heat, and it is pooled.
					const boil = vaporous ? boilAt[k] + lift[cellOf(p)] : boilAt[k];
					// (Under a pressure at which it would boil only above HOTTEST, it is warmed as a liquid that does not boil.)
					if (boil > hot) { warmth[p] = now > hot ? (was > hot ? was : hot) : now; continue; }
					if (was >= boil) pool += add;
					else if (now > boil) { warmth[p] = boil; pool += now - boil; }
					else { warmth[p] = now; continue; }
					list[waiting] = p; waiting += 1;
					continue;
				}
				// (Nor does it warm what is hotter than the liquid's most.)
				const hottest = caps[k];
				warmth[p] = now > hottest ? (was > hottest ? was : hottest) : now;
			}
			// (Record 79: and to the grains that lumps hold, between the same limits. A lump takes no part in a liquid's boiling.)
			if (add !== 0 && bound.n > 0) for (let q = 0; q < bound.n; q += 1) {
				const dx = bound.x[q] - hx, dy = bound.y[q] - hy;
				if (dx * dx + dy * dy > r2) continue;
				const k = bound.kind[q], was = bound.warmth[q], now = was + add, least = colds[k], most = caps[k];
				reached += 1;
				bound.warmth[q] = add < 0 ? (now < least ? (was < least ? was : least) : now) : now > most ? (was > most ? was : most) : now;
			}
			// The pooled latent heat goes to the particle that holds the most already, then to the next: bubbles form at a
			// few places, as they do at a hot spot, and the first one forms as soon as the liquid at the point is at its
			// boiling point. What no particle can take (all of them wait for room to boil into) is not given.
			while (pool > 0) {
				let best = -1, most = -Infinity;
				for (let w = 0; w < waiting; w += 1) { const q = list[w]; if (q >= 0 && warmth[q] > most) { most = warmth[q]; best = w; } }
				if (best < 0) break;
				const q = list[best], need = fullAt[kind[q]] + (vaporous ? lift[cellOf(q)] : 0) - warmth[q];
				if (need > pool) { warmth[q] += pool; pool = 0; }
				else { if (need > 0) { warmth[q] += need; pool -= need; } list[best] = -1; }
			}
			heat.reached[h] = (inHand === 0 ? 0 : heat.reached[h]) + reached;
		}
		if (options.cooling > 0) { const keep = Math.exp(-MACRO / options.cooling); for (let p = 0; p < n; p += 1) warmth[p] *= keep; }
		// Each cell's mean temperature. (A particle's temperature is its warmth, up to its kind's `top`: beyond that the heat is latent.)
		sum.fill(0); room.fill(0); gain.fill(0);
		let own = 0;
		for (let p = 0; p < n; p += 1) {
			const i = Math.floor(x[p] * PER_H), j = Math.floor(y[p] * PER_H), c = (j < 0 ? 0 : j > N - 1 ? N - 1 : j) * N + (i < 0 ? 0 : i > N - 1 ? N - 1 : i);
			const k = kind[p], weight = byKind.heat[k], warm = warmth[p];
			at[p] = c; own += sizes[k];
			const top = tops[k] + lift[c];
			let temp = warm < top ? warm : top;
			if (temp < bottoms[k]) temp = temp > bottoms[k] - fusions[k] ? bottoms[k] : temp + fusions[k];
			sum[c] += weight * temp; room[c] += weight;
		}
		// (Record 79: the grains that lumps hold are part of their cells' heat.)
		const lumpy = heat.lumpy;
		if (heat.lumps) { lumpy.fill(0); heat.lumps = false; }
		if (bound.n > 0) {
			heat.lumps = true;
			for (let q = 0; q < bound.n; q += 1) {
				const i = Math.floor(bound.x[q] * PER_H), j = Math.floor(bound.y[q] * PER_H), c = (j < 0 ? 0 : j > N - 1 ? N - 1 : j) * N + (i < 0 ? 0 : i > N - 1 ? N - 1 : i);
				const k = bound.kind[q], weight = byKind.heat[k], warm = bound.warmth[q], top = tops[k];
				let temp = warm < top ? warm : top;
				if (temp < bottoms[k]) temp = temp > bottoms[k] - fusions[k] ? bottoms[k] : temp + fusions[k];
				bound.at[q] = c; lumpy[c] = 1; sum[c] += weight * temp; room[c] += weight;
			}
		}
		for (let c = 0; c < N * N; c += 1) if (room[c] > 0) sum[c] /= room[c];
		// (Record 50: the liquid along the box's own wall, and along the air outside, goes towards the box's temperature. Not a
		// bag's liquid: no heat passes a membrane. Without an atmosphere the air outside is wherever a cell holds nothing.)
		if (options.walls > 0 && (!bag.on || inHand === 1)) {
			// (`covered`: with a bag in the liquid, the cells its membrane holds. They are not the air outside.)
			const touch = wall.touch, inside = wall.inside, per = (options.walls * H * MACRO) / AREA, label = vaporous && bodies.started ? bodies.label : null, state = bodies.state, covered = bag.on ? bag.type : null;
			let left = 0;
			for (let j = 0; j < N; j += 1) {
				for (let i = 0; i < N; i += 1) {
					const c = j * N + i;
					if (!(room[c] > 0)) continue;
					let faces = touch[c];
					if (i > 0 && uOpen[j * (N + 1) + i] > 0 && (label ? label[c - 1] > 0 && state[label[c - 1]] === 1 : !(room[c - 1] > 0) && inside[c - 1] && !(covered && covered[c - 1]))) faces += 1;
					if (i < N - 1 && uOpen[j * (N + 1) + i + 1] > 0 && (label ? label[c + 1] > 0 && state[label[c + 1]] === 1 : !(room[c + 1] > 0) && inside[c + 1] && !(covered && covered[c + 1]))) faces += 1;
					if (j > 0 && vOpen[j * N + i] > 0 && (label ? label[c - N] > 0 && state[label[c - N]] === 1 : !(room[c - N] > 0) && inside[c - N] && !(covered && covered[c - N]))) faces += 1;
					if (j < N - 1 && vOpen[(j + 1) * N + i] > 0 && (label ? label[c + N] > 0 && state[label[c + N]] === 1 : !(room[c + N] > 0) && inside[c + N] && !(covered && covered[c + N]))) faces += 1;
					if (!(faces > 0)) continue;
					const out = room[c] * sum[c] * (1 - Math.exp((-per * faces) / room[c]));
					gain[c] -= out; left += out;
				}
			}
			heat.lost += left; heat.walled += left;
			// (What a pipe holds is at the box too: it goes towards the box's temperature as a liquid one cell deep along a wall would.)
			if (!bag.on) {
				const keep = Math.exp((-options.walls * MACRO) / H);
				let piped = 0;
				for (let pipe = 0; pipe < pipes.count; pipe += 1) {
					for (let e = 0, held = pipes.length[pipe], first = pipes.head[pipe]; e < held; e += 1) {
						const slot = pipe * CAPACITY + ((first + e) % CAPACITY), warm = pipes.warmth[slot];
						if (warm === 0) continue;
						pipes.warmth[slot] = warm * keep; piped += byKind.heat[pipes.queue[slot]] * (warm - pipes.warmth[slot]);
					}
				}
				heat.lost += piped; heat.walled += piped;
			}
		}
		// (Record 46: the sealed bodies' gas goes towards the temperature of the liquid along it, and the points warm it.)
		// (Record 66: and with `gasHeat` a sealed box's gas warms first as the liquid has squeezed it.)
		if (vaporous && options.gasHeat && options.sealed) squeezeGas(); else heat.liquidWas = NaN;
		if (vaporous) warmGas();
		// Between neighbours, as much as the smaller of the two can take.
		const pass = Math.min(0.2, (options.conduction * MACRO) / (H * H));
		for (let j = 0; j < N; j += 1) {
			for (let i = 0; i < N; i += 1) {
				const c = j * N + i;
				if (!(room[c] > 0)) continue;
				if (i < N - 1 && room[c + 1] > 0 && uOpen[j * (N + 1) + i + 1] > 0) { const flow = pass * (room[c] < room[c + 1] ? room[c] : room[c + 1]) * (sum[c + 1] - sum[c]); gain[c] += flow; gain[c + 1] -= flow; }
				if (j < N - 1 && room[c + N] > 0 && vOpen[(j + 1) * N + i] > 0) { const flow = pass * (room[c] < room[c + N] ? room[c] : room[c + N]) * (sum[c + N] - sum[c]); gain[c] += flow; gain[c + N] -= flow; }
			}
		}
		// (Record 79: heat passes a lump. A face that a lump shuts, between two cells of which one at least holds grains of a lump,
		// passes heat where the wall alone would leave it open.)
		if (bound.n > 0) {
			const { uOwn, vOwn } = wall;
			for (let j = 0; j < N; j += 1) {
				for (let i = 0; i < N; i += 1) {
					const c = j * N + i;
					if (!(room[c] > 0)) continue;
					if (i < N - 1 && room[c + 1] > 0 && (lumpy[c] | lumpy[c + 1]) !== 0 && !(uOpen[j * (N + 1) + i + 1] > 0) && uOwn[j * (N + 1) + i + 1] > 0) { const flow = pass * (room[c] < room[c + 1] ? room[c] : room[c + 1]) * (sum[c + 1] - sum[c]); gain[c] += flow; gain[c + 1] -= flow; }
					if (j < N - 1 && room[c + N] > 0 && (lumpy[c] | lumpy[c + N]) !== 0 && !(vOpen[(j + 1) * N + i] > 0) && vOwn[(j + 1) * N + i] > 0) { const flow = pass * (room[c] < room[c + N] ? room[c] : room[c + N]) * (sum[c + N] - sum[c]); gain[c] += flow; gain[c + N] -= flow; }
				}
			}
		}
		// (Record 45: the heat of vapour that has turned back on the liquid of a cell, to the particles that are there now.)
		if (steam.any) { const warms = steam.warms; for (let c = 0; c < N * N; c += 1) if (warms[c] !== 0 && room[c] > 0) { gain[c] += warms[c]; warms[c] = 0; } }
		for (let c = 0; c < N * N; c += 1) if (room[c] > 0) gain[c] /= room[c];
		const blend = Math.min(1, 16 * pass);
		// (Record 40.) How much more may boil, in particles' areas: a particle that boils takes `size - 1` more. The box is
		// closed, so with BOX_FULL of it taken nothing boils until some vapour has turned back; a bag takes what its membrane
		// takes (BAG_LONGEST, BAG_MOST), and with liquid around it the two together what a tank may fill them to (BOX_MOST).
		let spare = 0;
		if (options.boiling) {
			if (!bag.on) spare = (BOX_FULL * (wall.round ? Math.PI * RADIUS * RADIUS : SIZE * SIZE)) / AREA - own - bound.n;
			else if (inHand === 1) spare = (BOX_MOST - bagArea) / AREA - own;
			else {
				const stretch = bagAround > 0 ? (0.9 * BAG_LONGEST * bag.n) / bagAround : 0;
				let most = Math.min(BAG_MOST, bagArea * stretch * stretch);
				if (bag.immersed) { const around = outer.particles; let other = 0; for (let p = 0; p < around.n; p += 1) other += sizes[around.kind[p]]; most = Math.min(most, BOX_MOST - other * AREA); }
				spare = most / AREA - own;
			}
		}
		const open = sky.set === inHand, flags = sky.cell, inside = wall.inside;
		// (Record 45: with an atmosphere what boils is gas from there on, not a particle. `list` is free again: the points are done.)
		const wholeHere = vaporous ? steamWhole() : 1, mostWaits = WAITS_MOST * wholeHere;
		let changed = 0, gone = 0, asked = steam.waiting, cold = false;
		for (let p = 0; p < n; p += 1) {
			const c = at[p];
			let k = kind[p];
			const was = warmth[p];
			// The cell's gain, and towards the cell's mean: by temperature, which is what the particles of a cell even out.
			const top = tops[k] + lift[c];
			// (A particle that weighs nothing in its cell's heat, alone in the cell, has no mean to go towards: it stays as warm as it is.)
			let temp = was < top ? was : top;
			if (temp < bottoms[k]) temp = temp > bottoms[k] - fusions[k] ? bottoms[k] : temp + fusions[k];
			let warm = room[c] > 0 ? was + gain[c] + blend * (sum[c] - temp) : was, above = false;
			if (open && sizes[k] > 1 && flags[c]) {
				// A vapour in open space gives its heat away, to the lid above all: that is the heat that leaves the box.
				const i = c % N, ui = i + sky.upI, uj = (c - i) / N + sky.upJ, lid = ui < 0 || ui >= N || uj < 0 || uj >= N || !inside[uj * N + ui];
				// (Record 66: or, where the box lets its vapour go, it leaves there. Not with an atmosphere: see `exchangeSteam`.)
				if (lid && options.steamEscapes && !vaporous) { list[gone] = -p - 1 - CAPACITY; gone += 1; continue; }
				const loss = MACRO * (lid ? LID_COOLS : SKY_COOLS);
				warm -= loss; heat.lost += loss; above = true;
			}
			warmth[p] = warm;
			if (vaporous && warm > top && fullAt[k] < Infinity) {
				// (Record 45.) It holds heat beyond its boiling point. With a body of gas in its cell or beside it, that heat makes
				// vapour of it at once, a part of the particle at a time (`steam.dew` owes the liquid, and this particle goes when a
				// whole one is owed): the liquid is at its boiling point again. With liquid all around it is gas when
				// it has all of its latent heat, unless too much vapour waits for its body already. (All but STEAM_SHORT: the
				// particle the point of heat has just filled gives a trace of that heat to its cell in the same update where the
				// cell is cooler, and would wait an update more, or for ever where it does so at every update. The liquid around
				// gives what is short.)
				const b = bodyBeside(c);
				if (b > 0) {
					const made = (warm - top) / steamHeat(k);
					if (bodies.state[b] === 0) { steam.of[b * MOST_KINDS + k] += made; bodies.amount[b] += made; bodies.warmth[b] += made * top; } else steam.outside[k] += made;
					steam.dew[k] -= made; steam.risen += made; steam.any = true; warm = top; warmth[p] = top;
					if (steam.dew[k] <= -wholeHere) { steam.dew[k] += wholeHere; list[gone] = -p - 1; gone += 1; }
				} else if (warm >= fullAt[k] + lift[c] - STEAM_SHORT) {
					if (asked < mostWaits) { asked += wholeHere; list[gone] = p; gone += 1; }
					else heat.held += 1;
				}
			} else if (!vaporous && warm >= fullAt[k]) {
				// It has its latent heat: vapour, if there is room for it.
				const vapour = kindOf(LIQUIDS[kinds[k].name].vapour), more = sizes[vapour] - 1;
				if (spare >= more) {
					spare -= more;
					k = vapour; kind[p] = k; viscosity[p] = kinds[k].viscosity; density[p] = kinds[k].density;
					if (solutes.live.length > 0) bequeath(s, p, c);
					heat.boiled += 1; changed += 1;
				} else heat.held += 1;
			} else if (warm < byKind.condenseUnder[k]) {
				// It has given its latent heat back: liquid again, at the boiling point.
				spare += sizes[k] - 1;
				k = kindOf(LIQUIDS[kinds[k].name].liquid); kind[p] = k; viscosity[p] = kinds[k].viscosity;
				if (above) heat.escaped += 1;
				else heat.condensed += 1;
				changed += 1;
			}
			// (Record 79.) A liquid that has given its heat of fusion is a grain of its solid, and a grain that has it back is liquid.
			if (warm <= emptyAt[k]) { const solid = otherState(k); if (solid >= 0) { k = solid; kind[p] = k; viscosity[p] = kinds[k].viscosity; heat.frozen += 1; changed += 1; } }
			else if (warm >= meltAt[k]) { const liquid = otherState(k); if (liquid >= 0) { k = liquid; kind[p] = k; viscosity[p] = kinds[k].viscosity; heat.melted += 1; changed += 1; } }
			if (warm < bottoms[k]) cold = true;
			if (!gasKind[k]) { const topNow = tops[k] + lift[c]; let tempNow = warm < topNow ? warm : topNow; if (tempNow < bottoms[k]) tempNow = tempNow > bottoms[k] - fusions[k] ? bottoms[k] : tempNow + fusions[k]; density[p] = byKind.density[k] * (1 - byKind.expansion[k] * tempNow); }
			// (Record 45: a wisp is looked at below.)
			else if (vaporous && byKind.wispOf[k] !== 0) { list[gone] = p; gone += 1; }
		}
		// (From the highest index down: the particle that takes a gap's place is one that stays.)
		for (let g = gone - 1; g >= 0; g -= 1) {
			// (A particle that went as vapour into a body, a part at a time: the last part has gone.)
			if (list[g] < -CAPACITY) { drop(s, -list[g] - 1 - CAPACITY); heat.vented += 1; changed += 1; continue; }
			if (list[g] < 0) { const gone = -list[g] - 1; if (solutes.live.length > 0) bequeath(s, gone, at[gone]); drop(s, gone); heat.boiled += 1; changed += 1; continue; }
			const p = list[g], k = kind[p], c = at[p], liquid = byKind.wispOf[k];
			if (liquid !== 0) {
				// A wisp turns back where the liquid of its cell can take its heat and stay under the boiling point.
				const heatOf = options.atmosphere * AREA * steamHeat(liquid - 1);
				if (!(room[c] > 0) || (boilAt[liquid - 1] + lift[c] - sum[c]) * room[c] - steam.warms[c] < heatOf) continue;
				steam.warms[c] += heatOf; steam.dew[liquid - 1] += options.atmosphere * AREA; steam.dewAt[liquid - 1] = c; steam.sunk += options.atmosphere * AREA;
				drop(s, p); changed += 1;
				continue;
			}
			// (The little it holds beyond its latent heat stays with the liquid there.)
			steam.warms[c] += warmth[p] - fullAt[k] - lift[c];
			if (solutes.live.length > 0) bequeath(s, p, c);
			seedSteam(k, c); drop(s, p);
			heat.boiled += 1; changed += 1;
		}
		if (changed > 0) exchanges += 1;
		// (Record 79.) The grains that lumps hold take their cells' heat as the particles do. Then the ice is looked after.
		let melting = 0;
		for (let q = 0; q < bound.n; q += 1) {
			const c = bound.at[q], k = bound.kind[q], was = bound.warmth[q], top = tops[k];
			let temp = was < top ? was : top;
			if (temp < bottoms[k]) temp = temp > bottoms[k] - fusions[k] ? bottoms[k] : temp + fusions[k];
			const warm = was + gain[c] + blend * (sum[c] - temp);
			bound.warmth[q] = warm;
			if (warm >= meltAt[k]) melting += 1;
			if (warm < bottoms[k] || temp > HEAT_RESTS || temp < -HEAT_RESTS) cold = true;
		}
		if (frozen) tendIce(melting);
		// (Record 50: with a box that has a temperature, everything comes back to it. When all of it is within HEAT_RESTS of it, no
		// point is at work and no vapour is left, the little that is left fades within HEAT_FADES seconds, and at HEAT_ENDS the
		// heat rests: nothing of it runs until a point is set again. What fades has left the box as the rest did.)
		if (options.walls > 0 && !bag.on && !(vaporous && options.gasHeat && options.sealed)) {
			// (Record 79: not while something is frozen, or partly, or a lump is not at the box's temperature: a warmth under the freezing point is not a temperature.)
			let busy = steam.waiting > 0 || cold, most = 0;
			for (let h = 0; h < heat.count && !busy; h += 1) if (heat.power[h] !== 0) busy = true;
			if (!busy && steam.any) {
				let vapour = 0;
				for (let k = 0; k < kinds.length; k += 1) { vapour += steam.outside[k]; for (let b = 1; b <= bodies.count; b += 1) if (bodies.state[b] === 0) vapour += steam.of[b * MOST_KINDS + k]; }
				if (vapour > 1e-9 * options.atmosphere * AREA) busy = true;
			}
			if (!busy && vaporous && bodies.started) for (let b = 1; b <= bodies.count; b += 1) if (bodies.state[b] === 0 && bodies.amount[b] > 0) { const warm = Math.abs(bodies.warmth[b]) / bodies.amount[b]; if (warm > most) most = warm; }
			for (let p = 0, m = s.n; p < m && !busy && most <= HEAT_RESTS; p += 1) { const warm = Math.abs(warmth[p]); if (warm > most) most = warm; if (gasKind[kind[p]] && byKind.wispOf[kind[p]] !== 0) busy = true; }
			for (let pipe = 0; pipe < pipes.count && !busy && most <= HEAT_RESTS; pipe += 1) for (let e = 0, held = pipes.length[pipe], first = pipes.head[pipe]; e < held; e += 1) { const warm = Math.abs(pipes.warmth[pipe * CAPACITY + ((first + e) % CAPACITY)]); if (warm > most) most = warm; }
			if (!busy && most <= HEAT_RESTS) {
				const ends = most <= HEAT_ENDS, keep = ends ? 0 : Math.exp(-MACRO / HEAT_FADES);
				let gone = 0;
				for (let p = 0, m = s.n; p < m; p += 1) { const k = kind[p], warm = warmth[p]; warmth[p] = warm * keep; gone += byKind.heat[k] * (warm - warmth[p]); if (ends && !gasKind[k]) density[p] = byKind.density[k]; }
				for (let pipe = 0; pipe < pipes.count; pipe += 1) for (let e = 0, held = pipes.length[pipe], first = pipes.head[pipe]; e < held; e += 1) { const slot = pipe * CAPACITY + ((first + e) % CAPACITY), warm = pipes.warmth[slot]; pipes.warmth[slot] = warm * keep; gone += byKind.heat[pipes.queue[slot]] * (warm - pipes.warmth[slot]); }
				// (A gas weighs nothing in the heat: its own, and what the outlets hold for their bubbles.)
				if (vaporous) { for (let b = 1; b <= bodies.count; b += 1) bodies.warmth[b] *= keep; for (let m = 0; m < ports.count; m += 1) ports.gatherWarm[m] *= keep; if (ends) bodies.airWarmAt.fill(0); }
				if (ends && steam.any) { const warms = steam.warms; for (let c = 0; c < N * N; c += 1) if (warms[c] !== 0) { gone += warms[c]; warms[c] = 0; } }
				heat.lost += gone; heat.walled += gone;
				// (As at the start: the boiling points are worked out again when a point is set.)
				if (ends) { heat.on = false; heat.rested += 1; heat.lift.fill(0); heat.lifted = false; heat.gauge = 0; }
			}
		}
	}
	/**
	 * Looks after the ice, once an update (record 79; `options.freezing`).
	 *   Grains of a lump that have their heat of fusion back leave it and are liquid. (Where the rest cannot be one lump it
	 * becomes two that are held together; a lump of which too little is left is let go whole: what of it is still cold
	 * lies loose.)
	 *   One lump, each in its turn, takes in the loose grains of a solid that lie against it, if it can be the lump of
	 * them too (a lump is convex, and no wider than a block may be).
	 *   Where no lump took any, loose grains that fill two cells by two make a new lump, if the box has room for a block.
	 * So ice that grows wider than a lump may be, or around a corner, is several lumps that lie against each other,
	 * and the grains between them that fit none lie loose.
	 */
	function tendIce(melting) {
		const s = solids, { x, y, kind, warmth, viscosity, density } = particles, meltAt = byKind.meltAt;
		if (melting > 0) {
			for (let b = s.count - 1; b >= 0; b -= 1) {
				if (bound.of[b] === 0) continue;
				const going = [];
				for (let q = 0; q < bound.n; q += 1) if (bound.lump[q] === b && bound.warmth[q] >= meltAt[bound.kind[q]]) going.push(q);
				if (going.length === 0) continue;
				const first = particles.n;
				if (shedLump(b, going, false) < 0) {
					// (Record 80. What is left cannot be one lump: a grain less at one end moves the middle, and a lump as wide as
					// may be reaches too far from it. It can be two that are held together, and they melt from the next update on.
					// Before, 646 grains lay loose at once for the one that had melted.)
					if (halveLump(b, going)) continue;
					shedLump(b, going);
				}
				for (let p = first; p < particles.n; p += 1) {
					if (!(warmth[p] >= meltAt[kind[p]])) continue;
					const liquid = otherState(kind[p]);
					if (liquid < 0) continue;
					const top = byKind.top[liquid];
					kind[p] = liquid; viscosity[p] = kinds[liquid].viscosity; density[p] = byKind.density[liquid] * (1 - byKind.expansion[liquid] * (warmth[p] < top ? warmth[p] : top));
					heat.melted += 1;
				}
			}
		}
		if (heat.seedWait > 0) heat.seedWait -= 1;
		// (Record 80.) Two lumps of ice that lie against each other, each for two seconds as it is and still frozen for the most part,
		// freeze together: one lump if the two can be one, else held together as they are. One pair is tried every tenth update, each in its turn. (Ice that floats in
		// water at its melting point has some of its heat of fusion back: asked to be colder than it melts, 105 pairs of 116 were not.)
		if (bound.n > 0 && s.rows > 0 && updates % 10 === 0) {
			let pairs = 0;
			const body = bodiesOf();
			const fits = (i) => s.rowA[i] >= 0 && s.rowHeld[i] === 1 && s.rowTied[i] === 0 && body[s.rowA[i]] !== body[s.rowB[i]] && bound.ice[s.rowA[i]] === 1 && bound.ice[s.rowB[i]] === 1 && bound.age[s.rowA[i]] >= STICK_AFTER && bound.age[s.rowB[i]] >= STICK_AFTER;
			for (let i = 0; i < s.rows; i += 1) if (fits(i)) pairs += 1;
			if (pairs > 0) {
				let wanted = heat.pairTurn % pairs, a = -1, b = -1;
				heat.pairTurn += 1;
				for (let i = 0; i < s.rows && a < 0; i += 1) if (fits(i)) { if (wanted === 0) { a = s.rowA[i]; b = s.rowB[i]; } wanted -= 1; }
				// Frozen for the most part: on the whole, each has less than a quarter of its heat of fusion back.
				let sumA = 0, sumB = 0, under = -Infinity;
				for (let q = 0; q < bound.n; q += 1) {
					if (bound.lump[q] === a) { sumA += bound.warmth[q]; under = meltAt[bound.kind[q]] - 0.75 * byKind.fusion[bound.kind[q]]; }
					else if (bound.lump[q] === b) sumB += bound.warmth[q];
				}
				if (sumA < under * bound.of[a] && sumB < under * bound.of[b]) {
					// One lump where the two can be one; else the two are held together as they are.
					try { mergeLumps(a, b); s.stuck += 1; } catch { try { weldSolids(a, b); s.stuck += 1; } catch { /* Neither: they lie against each other. */ } }
				}
			}
		}
		// (Record 80.) Grains that a hand has just let loose (`solids.loose`) lie loose for three seconds before ice takes
		// any in again: ice that is crushed in a cold box would be lumps at once, as if nothing had been done.
		if (heat.handWait > 0) { heat.handWait -= 1; return; }
		// The loose grains of solids, and how many of them each cell holds.
		const loose = heat.list, icy = heat.icy, n = particles.n;
		let many = 0;
		for (let p = 0; p < n; p += 1) {
			if (!(meltAt[kind[p]] < Infinity)) continue;
			if (many === 0) icy.fill(0);
			const i = Math.floor(x[p] * PER_H), j = Math.floor(y[p] * PER_H);
			loose[many] = p; many += 1; icy[(j < 0 ? 0 : j > N - 1 ? N - 1 : j) * N + (i < 0 ? 0 : i > N - 1 ? N - 1 : i)] += 1;
		}
		if (many === 0) return;
		// A lump takes in the grains that lie against it: within a grain's width of its sides.
		for (let tried = 0; tried < s.count; tried += 1) {
			const b = (heat.turn + tried) % s.count;
			if (bound.of[b] === 0 || bound.ice[b] === 0) continue;
			const near = s.radius[b] + SPACING, taken = [];
			for (let m = 0; m < many; m += 1) {
				const p = loose[m], rx = x[p] - s.x[b], ry = y[p] - s.y[b];
				if (rx * rx + ry * ry > near * near) continue;
				sideOf(b, x[p], y[p]);
				if (facing.d < SPACING) taken.push(p);
			}
			if (taken.length === 0) continue;
			heat.turn = b + 1;
			try { growLump(b, taken); return; } catch { /* It cannot be the lump of these too: they lie loose, and may make a lump of their own. */ }
			break;
		}
		// A new lump: the two cells by two that hold the most loose grains, three at the least in each.
		if (many < 12 || heat.seedWait > 0 || s.count >= MOST_SOLIDS) return;
		let best = -1, most = 11;
		for (let j = 0; j < N - 1; j += 1) {
			for (let i = 0; i < N - 1; i += 1) {
				const c = j * N + i, a = icy[c], b = icy[c + 1], d = icy[c + N], e = icy[c + N + 1];
				if (a < 3 || b < 3 || d < 3 || e < 3 || a + b + d + e <= most) continue;
				most = a + b + d + e; best = c;
			}
		}
		if (best < 0) return;
		const seed = [];
		for (let m = 0; m < many; m += 1) {
			const p = loose[m], i = Math.floor(x[p] * PER_H), j = Math.floor(y[p] * PER_H), c = (j < 0 ? 0 : j > N - 1 ? N - 1 : j) * N + (i < 0 ? 0 : i > N - 1 ? N - 1 : i);
			if (c === best || c === best + 1 || c === best + N || c === best + N + 1) seed.push(p);
		}
		try { bindGrains(seed); } catch { heat.seedWait = 30; }
	}
	/**
	 * The room's temperature has been changed while the box runs (record 66). What the liquids are stays: their warmths are
	 * counted from the new temperature, and in a box that has one (`walls`) they go towards it from there. An insulated box
	 * that no point has warmed or cooled is simply at the new temperature. Where gas with a pressure is at work (an
	 * atmosphere and no bag), a gas's amount is counted at the box's temperature, so the box has to start over to keep it
	 * (the page does): nothing is moved then.
	 */
	function roomChanged() {
		const by = heat.ambient - options.ambient;
		heat.ambient = options.ambient;
		if (!Number.isFinite(by) || by === 0 || (options.atmosphere > 0 && !bag.on) || !(heat.on || options.walls > 0)) return;
		for (const set of [particles, outer.particles]) for (let p = 0; p < set.n; p += 1) set.warmth[p] += by;
		for (let q = 0; q < bound.n; q += 1) bound.warmth[q] += by;
		for (let pipe = 0; pipe < pipes.count; pipe += 1) for (let e = 0, held = pipes.length[pipe], first = pipes.head[pipe]; e < held; e += 1) pipes.warmth[pipe * CAPACITY + ((first + e) % CAPACITY)] += by;
		heat.on = true;
	}
	/**
	 * Heat through a bag's membrane (record 66; `options.membraneHeat`, a speed in m/s; 0: none, as before). Once an
	 * update, after the heat of each liquid by itself: along every piece of the membrane, the liquid of the cell just within
	 * it and that of the cell just outside move towards each other's temperature as if their heat crossed there at that
	 * speed, and what the one gives the other takes. With the bag in the air there is no liquid outside: its liquid goes
	 * towards the room's temperature where the box has one (`walls`), at the slower of the two speeds.
	 */
	const sides = [0, 1].map(() => ({ sum: new Float64Array(N * N), was: new Float64Array(N * N), room: new Float64Array(N * N) }));
	const cellAt = (x, y) => { const i = Math.floor(x * PER_H), j = Math.floor(y * PER_H); return (j < 0 ? 0 : j > N - 1 ? N - 1 : j) * N + (i < 0 ? 0 : i > N - 1 ? N - 1 : i); };
	function cellMeans(set, { sum, was, room }) {
		const { x, y, kind, warmth } = set, lift = heat.lift;
		sum.fill(0); room.fill(0);
		for (let p = 0; p < set.n; p += 1) {
			const c = cellAt(x[p], y[p]), k = kind[p], weight = byKind.heat[k], top = byKind.top[k] + lift[c];
			sum[c] += weight * (warmth[p] < top ? warmth[p] : top); room[c] += weight;
		}
		for (let c = 0; c < N * N; c += 1) if (room[c] > 0) sum[c] /= room[c];
		was.set(sum);
	}
	function cellsTake(set, { sum, was, room }) {
		const { x, y, kind, warmth, density } = set, lift = heat.lift;
		for (let p = 0; p < set.n; p += 1) {
			const c = cellAt(x[p], y[p]);
			if (!(room[c] > 0) || sum[c] === was[c]) continue;
			warmth[p] += sum[c] - was[c];
			const k = kind[p];
			if (!gasKind[k]) { const top = byKind.top[k] + lift[c]; density[p] = byKind.density[k] * (1 - byKind.expansion[k] * (warmth[p] < top ? warmth[p] : top)); }
		}
	}
	function passMembrane() {
		const { n: nodes, x: bx, y: by } = bag, liquidOutside = bag.immersed;
		if (!liquidOutside && !(options.walls > 0)) return;
		// (Record 88: the gas of a balloon holds no heat here.)
		if (bag.gas) return;
		const speed = liquidOutside ? options.membraneHeat : Math.min(options.membraneHeat, options.walls), [mine, theirs] = sides;
		cellMeans(particles, mine);
		if (liquidOutside) cellMeans(outer.particles, theirs);
		// (Which way round the nodes go, so that a piece's outer side is known.)
		let twice = 0;
		for (let k = 0; k < nodes; k += 1) { const next = k + 1 < nodes ? k + 1 : 0; twice += (bx[k] - bx[0]) * (by[next] - by[0]) - (bx[next] - bx[0]) * (by[k] - by[0]); }
		const turn = twice >= 0 ? 1 : -1;
		// (The cell a little way off the piece; where that side has no particle there, the cell of the piece itself.)
		const near = ({ room }, x, y, mx, my) => { const c = cellAt(x, y); if (room[c] > 0) return c; const m = cellAt(mx, my); return room[m] > 0 ? m : -1; };
		for (let k = 0; k < nodes; k += 1) {
			const next = k + 1 < nodes ? k + 1 : 0, dx = bx[next] - bx[k], dy = by[next] - by[k], long = Math.hypot(dx, dy);
			if (!(long > 0)) continue;
			const nx = (turn * dy) / long, ny = (-turn * dx) / long, mx = bx[k] + 0.5 * dx, my = by[k] + 0.5 * dy, off = 0.75 * H;
			const a = near(mine, mx - off * nx, my - off * ny, mx, my);
			if (a < 0) continue;
			const swept = (speed * long * MACRO) / AREA, holds = mine.room[a];
			if (!liquidOutside) {
				const gone = holds * mine.sum[a] * (1 - Math.exp(-swept / holds));
				mine.sum[a] -= gone / holds; heat.lost += gone; heat.walled += gone;
				continue;
			}
			const b = near(theirs, mx + off * nx, my + off * ny, mx, my);
			if (b < 0) continue;
			const other = theirs.room[b], both = (holds * other) / (holds + other), passed = both * (mine.sum[a] - theirs.sum[b]) * (1 - Math.exp(-swept / both));
			mine.sum[a] -= passed / holds; theirs.sum[b] += passed / other;
		}
		cellsTake(particles, mine);
		if (liquidOutside) cellsTake(outer.particles, theirs);
	}
	/** Takes the air that has reached open space out of the set in hand (see `gas`). `gx`, `gy`: the gravity of the update's last step. */
	function releaseGas(gx, gy) {
		const pull = Math.hypot(gx, gy);
		if (!(pull > 1e-9)) return;
		const s = particles, { kind, x, y } = s, fluid = cells.fluid, inside = wall.inside;
		const upX = (-gx / pull) * H, upY = (-gy / pull) * H;
		let gone = 0;
		// From the highest index down: the particle that takes a gap's place has been looked at.
		const open = sky.set === inHand, flags = sky.cell;
		for (let p = s.n - 1; p >= 0; p -= 1) {
			// (A vapour stays: it rises through open space and turns back when it has given its heat away. Record 40.)
			if (!gasKind[kind[p]] || byKind.condenseUnder[kind[p]] > -Infinity) continue;
			const ax = x[p] + upX, ay = y[p] + upY;
			if (ax < 0 || ax >= SIZE || ay < 0 || ay >= SIZE) continue;
			const c = Math.floor(ay * PER_H) * N + Math.floor(ax * PER_H);
			// (Open space above it: no liquid there, or only the vapour that rises through it.)
			if (!inside[c] || (fluid[c] && !(open && flags[c]))) continue;
			drop(s, p); gone += 1;
		}
		if (gone > 0) { exchanges += 1; gas.released += gone; }
	}

	/**
	 * Strands of seaweed (record 67): chains of nodes held at their roots, lighter than water, that the liquid drags and
	 * that drag the liquid back. The liquid passes through them. Once an update, after the steps: each node meets the
	 * liquid of the four cells about it (their mass and momentum, from the particles), the drag between the two is passed
	 * both ways, and the chain is moved on in WEED_SUBSTEPS parts, its segments kept at their length and its bends within bounds
	 * (by moving the nodes themselves: Jakobsen, 2001). Nothing of it runs while there are none, nor with a bag in the box.
	 */
	const MOST_WEEDS = 8, WEED_NODES = 24, WEED_SPACING = 0.008, WEED_THICK = 0.003, WEED_DENSITY = 700;
	/** The rates at which the drag evens a node's speed with the liquid's, across the strand and along it (1/s), and the strand's own wish to run on straight. */
	const WEED_ACROSS = 30, WEED_ALONG = 6, WEED_STIFF = 1, WEED_SUBSTEPS = 4, WEED_ROUNDS = 4, WEED_MARGIN = 0.002;
	/** A node's speed also dies away by itself at this rate (1/s): a wet strand out of the liquid hangs limp and does not swing for long. */
	const WEED_LIMP = 3;
	/** The nodes two apart are at least this many segments' lengths apart: a bend of WEED_BEND at the node between. */
	const WEED_BEND = Math.PI / 6, WEED_CHORD = 2 * Math.cos(0.5 * WEED_BEND);
	const weedX = new Float64Array(WEED_NODES), weedY = new Float64Array(WEED_NODES);
	/** Moves two nodes of the strand at hand towards `length` apart: all the way (`part` 1), by a part of the way, or, with `part` negative, only where they are closer than that. */
	function weedKeep(i, j, length, part) {
		const dx = weedX[j] - weedX[i], dy = weedY[j] - weedY[i], far = Math.hypot(dx, dy);
		if (!(far > 1e-12) || (part < 0 && far >= length)) return;
		const move = ((far - length) / far) * (part < 0 ? 1 : part);
		if (i === 0) { weedX[j] -= dx * move; weedY[j] -= dy * move; return; }
		weedX[i] += 0.5 * dx * move; weedY[i] += 0.5 * dy * move; weedX[j] -= 0.5 * dx * move; weedY[j] -= 0.5 * dy * move;
	}
	const strand = () => new Float64Array(MOST_WEEDS * WEED_NODES);
	const weeds = {
		count: 0, nodes: new Int32Array(MOST_WEEDS), spacing: new Float64Array(MOST_WEEDS),
		x: strand(), y: strand(), vx: strand(), vy: strand(), ax: strand(), ay: strand(),
		/** By cell: the liquid's mass (kg/m) and momentum, and the change of speed the strands give it. */
		mass: new Float64Array(N * N), mx: new Float64Array(N * N), my: new Float64Array(N * N), dvx: new Float64Array(N * N), dvy: new Float64Array(N * N)
	};
	const placed = [0, 0];
	/** A place kept WEED_MARGIN within the outer wall. */
	function weedInside(x, y) {
		if (wall.round) {
			const dx = x - CENTRE, dy = y - CENTRE, far = Math.hypot(dx, dy), most = RADIUS - WEED_MARGIN;
			placed[0] = far > most ? CENTRE + (dx * most) / far : x; placed[1] = far > most ? CENTRE + (dy * most) / far : y;
		} else {
			placed[0] = x < WEED_MARGIN ? WEED_MARGIN : x > SIZE - WEED_MARGIN ? SIZE - WEED_MARGIN : x;
			placed[1] = y < WEED_MARGIN ? WEED_MARGIN : y > SIZE - WEED_MARGIN ? SIZE - WEED_MARGIN : y;
		}
		return placed;
	}
	/** Strands as `[{ x, y, length }]` (metres, y up; the root and the strand's length, 0.08 unless said). One that keeps its length keeps its shape, and its root is moved; a new one stands straight up from its root. */
	function setWeeds(list) {
		const wanted = Array.isArray(list) ? list.slice(0, MOST_WEEDS) : [];
		if (ring.on && wanted.length > 0) throw new Error('weeds and the seam (`ring`) do not go together yet');
		for (let s = 0; s < wanted.length; s += 1) {
			const { x, y, length = 0.08 } = wanted[s];
			const segments = Math.max(2, Math.min(WEED_NODES - 1, Math.round(length / WEED_SPACING))), nodes = segments + 1, base = s * WEED_NODES, spacing = length / segments;
			const kept = s < weeds.count && weeds.nodes[s] === nodes && weeds.spacing[s] === spacing;
			const [rx, ry] = weedInside(x, y);
			// (With a lean of a degree: in the air one that stood dead upright would never fall.)
			if (!kept) for (let i = 0; i < nodes; i += 1) { const [qx, qy] = weedInside(rx + 0.02 * i * spacing, ry + i * spacing); weeds.x[base + i] = qx; weeds.y[base + i] = qy; weeds.vx[base + i] = 0; weeds.vy[base + i] = 0; }
			weeds.x[base] = rx; weeds.y[base] = ry; weeds.vx[base] = 0; weeds.vy[base] = 0;
			weeds.nodes[s] = nodes; weeds.spacing[s] = spacing;
		}
		weeds.count = wanted.length;
	}
	function swayWeeds(gx, gy) {
		const { n, x, y, vx, vy, density } = particles, { mass, mx, my, dvx, dvy } = weeds;
		const cell = (p) => { const i = Math.floor(x[p] * PER_H), j = Math.floor(y[p] * PER_H); return (j < 0 ? 0 : j > N - 1 ? N - 1 : j) * N + (i < 0 ? 0 : i > N - 1 ? N - 1 : i); };
		mass.fill(0); mx.fill(0); my.fill(0); dvx.fill(0); dvy.fill(0);
		for (let p = 0; p < n; p += 1) { const c = cell(p), m = density[p] * AREA; mass[c] += m; mx[c] += m * vx[p]; my[c] += m * vy[p]; }
		const h = MACRO / WEED_SUBSTEPS, across = 1 - Math.exp(-WEED_ACROSS * MACRO), along = 1 - Math.exp(-WEED_ALONG * MACRO), stiff = 1 - Math.exp(-WEED_STIFF / (WEED_SUBSTEPS * WEED_ROUNDS * 60)), limp = Math.exp(-WEED_LIMP * MACRO);
		for (let s = 0; s < weeds.count; s += 1) {
			const base = s * WEED_NODES, nodes = weeds.nodes[s], d = weeds.spacing[s], own = WEED_DENSITY * d * WEED_THICK;
			for (let i = 1; i < nodes; i += 1) {
				const k = base + i;
				weeds.vx[k] *= limp; weeds.vy[k] *= limp;
				const u = weeds.x[k] * PER_H - 0.5, v = weeds.y[k] * PER_H - 0.5;
				const i0 = Math.max(0, Math.min(N - 2, Math.floor(u))), j0 = Math.max(0, Math.min(N - 2, Math.floor(v)));
				const fx = Math.max(0, Math.min(1, u - i0)), fy = Math.max(0, Math.min(1, v - j0));
				const c0 = j0 * N + i0, c1 = c0 + 1, c2 = c0 + N, c3 = c2 + 1, w0 = (1 - fx) * (1 - fy), w1 = fx * (1 - fy), w2 = (1 - fx) * fy, w3 = fx * fy;
				const about = w0 * mass[c0] + w1 * mass[c1] + w2 * mass[c2] + w3 * mass[c3];
				// Its weight, less that of the liquid in whose place it is (a full cell of water lifts it more than it weighs).
				const lift = about / (H * H) / WEED_DENSITY;
				weeds.ax[k] = gx * (1 - lift); weeds.ay[k] = gy * (1 - lift);
				if (!(about > 0)) continue;
				const tx = weeds.x[k] - weeds.x[k - 1], ty = weeds.y[k] - weeds.y[k - 1], long = Math.hypot(tx, ty) || 1, ex = tx / long, ey = ty / long;
				const rx = weeds.vx[k] - (w0 * mx[c0] + w1 * mx[c1] + w2 * mx[c2] + w3 * mx[c3]) / about, ry = weeds.vy[k] - (w0 * my[c0] + w1 * my[c1] + w2 * my[c2] + w3 * my[c3]) / about;
				const both = (own * about) / (own + about), ja = both * (-rx * ey + ry * ex) * across, jl = both * (rx * ex + ry * ey) * along;
				const jx = -ja * ey + jl * ex, jy = ja * ex + jl * ey;
				weeds.vx[k] -= jx / own; weeds.vy[k] -= jy / own;
				// The liquid takes what the node gave up, every particle of a cell the same change of speed.
				const gx0 = jx / about, gy0 = jy / about;
				dvx[c0] += w0 * gx0; dvx[c1] += w1 * gx0; dvx[c2] += w2 * gx0; dvx[c3] += w3 * gx0;
				dvy[c0] += w0 * gy0; dvy[c1] += w1 * gy0; dvy[c2] += w2 * gy0; dvy[c3] += w3 * gy0;
			}
			for (let part = 0; part < WEED_SUBSTEPS; part += 1) {
				// Where each node would go by itself ...
				for (let i = 0; i < nodes; i += 1) {
					const k = base + i;
					weedX[i] = i ? weeds.x[k] + h * (weeds.vx[k] + h * weeds.ax[k]) : weeds.x[k];
					weedY[i] = i ? weeds.y[k] + h * (weeds.vy[k] + h * weeds.ay[k]) : weeds.y[k];
				}
				// ... and then as the strand lets it: the segments keep their length, and no node bends further than WEED_BEND (the
				// two nodes about it stay far enough apart). The root does not move.
				for (let round = 0; round < WEED_ROUNDS; round += 1) {
					for (let i = 1; i < nodes; i += 1) weedKeep(i - 1, i, d, 1);
					for (let i = 1; i + 1 < nodes; i += 1) { weedKeep(i - 1, i + 1, d * WEED_CHORD, -1); weedKeep(i - 1, i + 1, 2 * d, stiff); }
					for (let i = 1; i < nodes; i += 1) { const [nx, ny] = weedInside(weedX[i], weedY[i]); weedX[i] = nx; weedY[i] = ny; }
				}
				for (let i = 1; i < nodes; i += 1) {
					const k = base + i;
					weeds.vx[k] = (weedX[i] - weeds.x[k]) / h; weeds.vy[k] = (weedY[i] - weeds.y[k]) / h; weeds.x[k] = weedX[i]; weeds.y[k] = weedY[i];
				}
			}
		}
		for (let p = 0; p < n; p += 1) { const c = cell(p); vx[p] += dvx[c]; vy[p] += dvy[c]; }
	}

	function update(gravityAt) {
		const { vx, vy } = particles;
		let remaining = MACRO;
		let steps = 0;
		let lastGx = 0, lastGy = 0;
		if (gas.known !== kinds.length) markGases();
		if (pipes.sources > 0) feedSources();
		// (Record 80: the lumps grow older, and their jolts are counted anew.)
		if (bound.n > 0) {
			for (let b = 0; b < solids.count; b += 1) { if (bound.of[b] > 0) bound.age[b] += 1; bound.jolt[b] = 0; }
			for (let j = 0; j < solids.joints; j += 1) solids.jointLoad[j] = 0;
		}
		while (remaining > 1e-12) {
			const [gx, gy] = gravityAt(time);
			// (Record 91: whether the grid may ride now, and where its seam is to lie.)
			if (ring.on) tendRing(gx, gy);
			let fastest = 0;
			let checksum = 0;
			for (let p = 0; p < particles.n; p += 1) { const v2 = vx[p] * vx[p] + vy[p] * vy[p]; checksum += v2; if (v2 > fastest) fastest = v2; }
			if (bag.immersed) { const ox = outer.particles.vx, oy = outer.particles.vy; for (let p = 0, others = outer.particles.n; p < others; p += 1) { const v2 = ox[p] * ox[p] + oy[p] * oy[p]; checksum += v2; if (v2 > fastest) fastest = v2; } }
			if (!Number.isFinite(checksum)) throw new Error(`failed at t=${time.toFixed(4)}: a velocity is not finite`);
			// The tips of the wheel's paddles count as the particles do: neither moves further in a step than the pressure's reach.
			let quickest = Math.sqrt(fastest);
			if (wheel.on) { const tip = Math.abs(wheel.speed) * wheel.outer; if (tip > quickest) quickest = tip; }
			if (solids.on) { const tip = solidSpeed(); if (tip > quickest) quickest = tip; }
			if (bag.on) { const node = bagSpeed(); if (node > quickest) quickest = node; }
			// (Record 85: the further bags' liquids and nodes.)
			if (bags.count > 1) {
				let most = 0;
				for (let b = 1; b < bags.count; b += 1) {
					const of = sets[b + 1].particles, ox = of.vx, oy = of.vy, store = bagStores[b];
					for (let p = 0, others = of.n; p < others; p += 1) { const v2 = ox[p] * ox[p] + oy[p] * oy[p]; checksum += v2; if (v2 > most) most = v2; }
					for (let k = 0; k < store.n; k += 1) { const v2 = store.wx[k] * store.wx[k] + store.wy[k] * store.wy[k]; checksum += v2; if (v2 > most) most = v2; }
				}
				if (!Number.isFinite(checksum)) throw new Error(`failed at t=${time.toFixed(4)}: a velocity is not finite`);
				if (Math.sqrt(most) > quickest) quickest = Math.sqrt(most);
			}
			let dt = Math.min(remaining, MACRO / options.stepsAtLeast, (options.courant * H) / Math.max(quickest + Math.hypot(gx, gy) * MACRO, 1e-9));
			// (Record 85, bags that meet fast: see BAG_STRIDE.)
			if ((bags.count > 1 || (bag.on && solids.on)) && bags.closing * dt > BAG_STRIDE) dt = BAG_STRIDE / bags.closing;
			// (A bag takes the steps it needs whatever `stepsAtMost` says. The cells its membrane cuts are laid out
			// once for a step and its pull is carried through the step by a linear estimate; both hold only while
			// nothing moves further in a step than `courant` allows. Made to take the rest of an update in one go,
			// a bag shaken hard lost a twelfth of its area and, once, its numbers: record 29.)
			if (remaining - dt < 1e-9) dt = remaining;
			else if (options.stepsAtMost > 0 && !bag.on && steps >= options.stepsAtMost - 1) { dt = remaining; stats.clipped += 1; }
			// (With a bag, a last bit of the update shorter than a tenth of this step is taken along: on its own it costs a whole step.)
			else if (bag.on && remaining - dt < 0.1 * dt) dt = remaining;
			// (So it is while there is sand, and there it is no matter of cost. The stress that sand keeps from step to step
			// was cut to what friction allowed in the step it was found in, a share of that step's pressure; and part of a
			// step's pressure is a push — what it takes to stop what runs into a wall, or to take out what the particles'
			// velocities do not agree on, within the step — which is the greater the shorter the step. After a sliver of a
			// step the stress stands sized by that push, and the next step puts it on the faces for its whole length
			// (`grainsToFaces`): after a last step of 0.02 ms, 400 times what friction ever held. A slide of sand that had just
			// reached the far wall was thrown to the lid, up to 590 grains at up to 60 m/s: in 8 of 12 boxes of sand that were
			// turned on their side or further and set level again, and with water over the sand an update gave up. With slivers
			// of less than a thirtieth of a step taken along none was thrown; a tenth leaves room. Record 73.)
			else if (grains.cells > 0 && options.grainSliver && remaining - dt < 0.1 * dt) dt = remaining;
			if (options.paneFriction > 0) rubOnPanes(dt);
			step(dt, gx, gy);
			if (ring.rides) { const along = ring.speed * dt; ring.gone += along; ring.offset += along; ring.offset -= SIZE * Math.floor(ring.offset / SIZE); }
			lastGx = gx; lastGy = gy;
			remaining -= dt; time += dt; steps += 1;
			if (steps > 5000) throw new Error(`failed at t=${time.toFixed(4)} (${steps} steps in one update)`);
		}
		updates += 1;
		if (bound.n > 0 && options.lumpBreak > 0) breakLumps();
		if (options.separation > 0 && updates % options.separationEvery === 0) { const before = performance.now(); if (wheel.on) { wheel.wasX.set(particles.x.subarray(0, particles.n)); wheel.wasY.set(particles.y.subarray(0, particles.n)); } separate(); if (wheel.on) keepOut(0, wheel.cos, wheel.sin, 1); if (solids.on && !bag.on) keepOutOfSolids(1); if (bag.on) keepIn(true); spent.separate += performance.now() - before; }
		// (Record 85: the further bags' liquids are spread as the first's is.)
		if (bags.count > 1 && options.separation > 0 && updates % options.separationEvery === 0) { const before = performance.now(); for (let b = 1; b < bags.count; b += 1) { useBag(b); separate(); keepIn(true); } useBag(0); job[J_LAYER] = setInHand; spent.separate += performance.now() - before; }
		if (bag.immersed && options.separation > 0 && updates % options.separationEvery === 0) { const before = performance.now(); use(1); separate(); if (solids.on) keepOutOfSolids(1); keepAround(true); for (let b = 1; b < bags.count; b += 1) { useBag(b); keepAround(true); } useBag(0); use(0); job[J_LAYER] = setInHand; spent.separate += performance.now() - before; }
		// (Air that has come to lie under open space leaves: the box's own liquid, or the liquid around a bag. A bag keeps what it holds.)
		// (Record 66: the room's temperature has been changed. And a sealed box's gas that warms as it is squeezed is followed from the start.)
		if (heat.ambient !== options.ambient) roomChanged();
		if (options.gasHeat && options.sealed && options.atmosphere > 0 && !bag.on) heat.on = true;
		// (Heat, once an update: record 38. Each liquid by itself, and then what passes a bag's membrane: record 66.)
		// (Record 90: not in a box with a seam. The points of heat are the box's, and what freezes or boils is no liquid.)
		if (heat.on && !ring.on) {
			const before = performance.now();
			exchangeHeat();
			if (bag.immersed) { use(1); exchangeHeat(); use(0); }
			if (bag.on && options.membraneHeat > 0) passMembrane();
			if (bags.count > 1) { for (let b = 1; b < bags.count; b += 1) { useBag(b); exchangeHeat(); if (options.membraneHeat > 0) passMembrane(); } useBag(0); }
			spent.heat += performance.now() - before;
		}
		// (What is dissolved, once an update, after the heat: record 59. Each liquid by itself: nothing passes a bag's membrane.)
		if (solutes.live.length > 0) {
			const before = performance.now();
			exchangeSolutes();
			if (bag.immersed) { use(1); exchangeSolutes(); use(0); }
			if (bags.count > 1) { for (let b = 1; b < bags.count; b += 1) { useBag(b); exchangeSolutes(); } useBag(0); }
			spent.solutes += performance.now() - before;
		}
		// (With an atmosphere the air that reaches a body of gas is taken by it, or by the air outside: `settleGas`.)
		if (gas.any && !(options.atmosphere > 0 && !bag.on)) {
			if (!bag.on) releaseGas(lastGx, lastGy);
			else if (bag.immersed) { use(1); releaseGas(lastGx, lastGy); use(0); }
		}
		// (The strands of seaweed, once an update: record 67. Not with a bag.)
		if (weeds.count > 0 && !bag.on) swayWeeds(lastGx, lastGy);
		moves += 1;
		return steps;
	}

	/** Every array of the box, to wipe when a simulation starts. */
	const arrays = [U, V, cells, system, corners, fine, pairs, particles, outer.U, outer.V, outer.cells, outer.fine, outer.particles, outer].flatMap((group) => Object.values(group).filter((value) => ArrayBuffer.isView(value)));
	arrays.push(known, layer, out, solutes.held[0], solutes.held[1]);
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
		use(0); useBag(0); outer.particles.n = 0; moves += 1;
		for (let b = 1; b < bagStores.length; b += 1) { sets[b + 1].particles.n = 0; const store = bagStores[b]; store.on = false; store.n = 0; store.immersed = false; store.touches = 0; }
		bags.count = 0; bags.rounds = 0; bags.nearest = Infinity; bags.lost = 0; bags.closing = 0; bags.relaid = 0; bags.gaveWay = 0; touch.count = 0; touch.held = 0; bag.touches = 0;
		// Nothing of the simulation before is left: a start gives the same particles, bit for bit, as the first.
		for (const array of arrays) array.fill(0);
		clearCalm();
		for (const key of Object.keys(stats)) stats[key] = 0;
		for (const key of Object.keys(spent)) spent[key] = 0;
		time = 0; updates = 0;
		solutes.live.length = 0;
		shapeWall();
		// (Record 90.)
		if (options.ring === true) {
			if (wall.round) throw new Error('the seam (`ring`) is of the box, not of the round wall');
			if (options.atmosphere > 0) throw new Error('gas with a pressure and the seam (`ring`) do not go together yet');
			if (options.liquids.some((name) => LIQUIDS[name].grains)) throw new Error('sand and the seam (`ring`) do not go together yet');
		}
		ring.on = options.ring === true; ring.crossed = 0; ring.k.fill(0); shiftRing(Number(options.ringShift) || 0);
		ring.speed = 0; ring.offset = 0; ring.gone = 0; ring.rides = ring.on && options.ringRides === true && ring.shift === 0;
		ring.wants = ring.rides; ring.stayedAt = -Infinity; ring.hops = 0; ring.crowded = false; ring.busy.fill(0);
		net.left = ring.on ? H : 0; net.right = ring.on ? SIZE - H : SIZE;
		clearWheel();
		clearSolids();
		clearGrains();
		clearBag();
		weeds.count = 0;
		for (const group of [ports, pipes]) for (const value of Object.values(group)) if (ArrayBuffer.isView(value)) value.fill(0);
		ports.count = 0; pipes.count = 0; pipes.lost = 0; pipes.sources = 0; pipes.made = 0; pipes.drained = 0; jitter = 0x13579bdf; exchanges = 0;
		gas.released = 0; gas.drawn = 0; gas.known = -1; gas.any = false; gas.steam = false; gas.airKind = -1; gasKind.fill(0);
		heat.lift.fill(0); heat.lifted = false; heat.gauge = 0;
		heat.frozen = 0; heat.melted = 0; heat.turn = 0; heat.seedWait = 0; heat.pairTurn = 0; heat.handWait = 0;
		heat.on = false; heat.count = 0; heat.boiled = 0; heat.condensed = 0; heat.escaped = 0; heat.held = 0; heat.lost = 0; heat.walled = 0; heat.rested = 0; heat.tuned = NaN;
		heat.vented = 0; heat.ambient = options.ambient; heat.liquidWas = NaN;
		sky.set = -1; sky.cell.fill(0); swollen[0] = 0; swollen[1] = 0;
		bodies.started = false; bodies.count = 0; bodies.countWas = 0; bodies.edges = 0; bodies.lost = 0; bodies.moved = 0; bodies.shed = 0; bodies.taken = 0; bodies.drawn = 0; bodies.turning = false; bodies.pipeLets.fill(1); bodies.crumbs = 0; bodies.blown = 0; bodies.bubbles = 0; bodies.joined = 0; bodies.airAt.fill(0); bodies.airWarmAt.fill(0); bodies.turn = 0; bodies.air = 0; puffs.n = 0; gas.alone = false; gas.lone = false; bodies.closed = 0; bodies.steps = 0; bodies.sealedSum = 0; bodies.sealedMost = 0; bodies.pressed = 0;
		bodies.label.fill(0); bodies.was.fill(0);
		steam.any = false; steam.seeds = 0; steam.lids = 0; steam.waiting = 0; steam.formed = 0; steam.dripped = 0; steam.folded = 0; steam.sunk = 0; steam.lidded = 0; steam.fogged = 0; steam.risen = 0; steam.shed = 0; steam.taken = 0; steam.upI = 0; steam.upJ = 1;
		for (const array of Object.values(steam)) if (ArrayBuffer.isView(array)) array.fill(0);
		seed();
		// The particles as arrays of their number: made anew, when they are next read, after a pipe has changed that number.
		const names = Object.keys(particles).filter((name) => ArrayBuffer.isView(particles[name]));
		let views = null, viewed = -1;
		// With liquid around a bag (record 32) the handle shows the two liquids as one: the bag's particles first, then
		// those of the liquid around it. Each array is copied when it is next read after a particle has moved.
		const joined = {}, joinedAt = {}, shown = {};
		const view = (name) => {
			// (Record 77: the grains that lumps hold come last. A bag's liquid and lumps do not go together.)
			// (Record 85: the further bags' liquids follow the first bag's, before the liquid around.)
			let further = 0;
			for (let b = 1; b < bags.count; b += 1) further += sets[b + 1].particles.n;
			const others = further + outer.particles.n + bound.n;
			if (others > 0) {
				const mine = particles.n + further, around = outer.particles.n;
				if (joinedAt[name] !== moves) {
					joined[name] ??= new particles[name].constructor(CAPACITY);
					joined[name].set(particles[name].subarray(0, particles.n));
					for (let b = 1, at = particles.n; b < bags.count; b += 1) { const of = sets[b + 1].particles; joined[name].set(of[name].subarray(0, of.n), at); at += of.n; }
					if (around > 0) joined[name].set(outer.particles[name].subarray(0, around), mine);
					if (bound.n > 0) joined[name].set(bound[name].subarray(0, bound.n), mine + around);
					joinedAt[name] = moves;
				}
				// (`mine` counts the further bags' particles, and so does `others`.)
				const all = particles.n + others;
				if (shown[name]?.length !== all) shown[name] = joined[name].subarray(0, all);
				return shown[name];
			}
			if (viewed !== particles.n) { viewed = particles.n; views = Object.fromEntries(names.map((key) => [key, particles[key].subarray(0, viewed)])); }
			return views[name];
		};
		const state = {
			get n() { let further = 0; for (let b = 1; b < bags.count; b += 1) further += sets[b + 1].particles.n; return particles.n + further + outer.particles.n + bound.n; },
			/** How many of them, the last ones, are the liquid around a bag. */
			get around() { return outer.particles.n; },
			/** How many of them, the last ones, are grains that lumps hold, and the block each of those belongs to (record 77). */
			get bound() { return bound.n; },
			get lumps() { return bound.lump.subarray(0, bound.n); },
			/** Goes up whenever a pipe has taken particles out or put some in: the arrays then hold other particles than before. */
			get exchanges() { return exchanges; }
		};
		for (const name of names) Object.defineProperty(state, name, { get: () => view(name), enumerable: true });
		// (Record 91.) Along a box with a seam the handle takes and gives the box's places for the things in it (blocks, the wheel,
		// ports, a pull, a colour's place): the grid's are those less `ring.offset`, and a setter may turn the grid. Only the
		// particles' own arrays (`state`) and `inner` are the grid's.
		const alongGrid = (spec) => (ring.on && spec !== null && typeof spec === 'object' && spec.x !== undefined && spec.x !== null ? { ...spec, x: Number(spec.x) - ring.offset } : spec);
		const allAlongGrid = (list) => (ring.on && Array.isArray(list) ? list.map(alongGrid) : list);
		// (A block or the wheel put nowhere lies in the middle of the box, and a block starts at the speed it is given in the box: the
		// grid's is that less its own.)
		const thingAlongGrid = (spec) => (ring.on && spec !== null && typeof spec === 'object' ? { ...spec, x: Number(spec.x ?? CENTRE) - ring.offset, ...(ring.speed !== 0 && !spec.fixed ? { vx: Number(spec.vx ?? 0) - ring.speed } : {}) } : spec);
		const thingsAlongGrid = (list) => (ring.on && Array.isArray(list) ? list.map(thingAlongGrid) : list);
		const alongBox = (x) => { const at = x + ring.offset; return at - SIZE * Math.floor(at / SIZE); };
		return {
			/** The options, liquids and counters are the box's own: they change when a newer simulation starts. */
			options, kinds, stats, spent,
			/** The particles as arrays of their number (`n`): positions, velocities, velocity gradients, liquid, density, viscosity. */
			state,
			/** The grids as the last step left them, for checks: faces, cells and the wall's shares. */
			inner: { U, V, cells, wall, wheel, bag, outer, solids, grains, ring },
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
			/**
			 * (Record 90.) The seam of a box whose left and right walls are one (`options.ring`). `rides`: the grid goes along the box with
			 * the liquid (`options.ringRides`). The particles' places along the box are then the grid's, and `offset` (m, within the box's
			 * width) is how far the grid has gone: a particle at x lies at x + offset in the box, less the width where that is past it.
			 * `speed`, `gone`: how fast the grid goes, and how far it has gone in all. `passed`: how many particles have passed the seam
			 * to the right, less those that passed it to the left. `set(shift)`: how much higher the left side lies (m).
			 *   (Record 91.) With things in the box (blocks, a wheel, pipes) the grid is also turned along the box by whole cells, so that
			 * its seam lies where they are not: `hops` counts those turns, and `offset` holds them. The places the handle takes and gives
			 * for things (a block, the wheel, a port, a pull, where a colour is put) are the box's; the particles' own arrays (`state`) and
			 * `inner` are the grid's, and a particle at x lies at x + `offset` in the box, less the width where that is past it. A block
			 * that lies across the picture's edge is given with its middle in the box and corners past the edge. `rides` tells whether
			 * the grid rides just now. `crowded`: things leave the seam no column to lie in, and stop a cell from it on either side, where
			 * it lies at `offset` in the box.
			 */
			ring: {
				get on() { return ring.on; }, get rides() { return ring.rides; }, get shift() { return ring.shift; },
				get offset() { return ring.offset; }, get speed() { return ring.speed; }, get gone() { return ring.gone; }, get passed() { return ring.crossed; },
				get hops() { return ring.hops; }, get crowded() { return ring.crowded; },
				set(shift) {
					live();
					if (!ring.on) throw new Error('the box has no seam (`ring`)');
					if (ring.wants && Number(shift) !== 0) throw new Error('a seam that lifts does not ride (`ringRides`)');
					if (Number(shift) !== 0 && (solids.on || wheel.on || ports.count > 0)) throw new Error('a seam that lifts (`ringShift`) and blocks, a wheel or pipes do not go together yet');
					shiftRing(Number(shift) || 0);
				}
			},
			/** The box in metres: its side, a grid cell and the seeded particle spacing. (`ring`: its left and right walls are one seam.) */
			box: { size: SIZE, cell: H, spacing: SPACING, shape: options.shape, ring: options.ring === true },
			/** Density (kg/m^3) and dynamic viscosity (Pa s) of every liquid the prototype knows. */
			liquids: LIQUIDS,
			/** Simulated seconds so far. */
			get time() { return time; },
			/** The body force the scenario prescribes at a time, as [x, y] in m/s^2 with y up. */
			scheduledGravity: gravity,
			/** One update of 1/120 s; `gravityAt(time)` gives the body force for each of its steps. Returns the number of steps. */
			update(gravityAt = gravity) { live(); return update(gravityAt); },
			/**
			 * Heat (records 38 and 39; see `heat` in `build`). `set([{ x, y, radius, power, bag }])` puts points in the box that
			 * warm (power in K/s) or cool (negative) the liquid within their discs (`bag`: the point sits at the bag's middle and warms only what the bag holds); the first one that does starts the
			 * box's heat. `read()` gives the points, the coolest, warmest and mean temperature of the liquids in degrees
			 * Celsius, how many particles have boiled, turned back in the liquid, and turned back at the surface, and `lost`,
			 * the heat a vapour has given to the wall above (kelvin of one particle). With an atmosphere (record 45) also
			 * `gauge`, the pressure of the box's gas over the atmosphere's (Pa), and `lift`, by how many kelvin the boiling
			 * point lies over the one at the atmosphere's pressure.
			 */
			heat: {
				/** Whether a point has warmed or cooled the box since it started. */
				get on() { return heat.on; },
				set(list) { live(); setHeat(list); },
				read() {
					live();
					if (gas.known !== kinds.length) markGases();
					let coolest = Infinity, warmest = -Infinity, total = 0, liquid = 0;
					// (Temperatures: a particle's warmth up to its kind's `top`. Beyond that the heat is latent.)
					for (const set of [particles, outer.particles]) for (let p = 0; p < set.n; p += 1) { const k = set.kind[p]; if (gasKind[k]) continue; const i = Math.floor(set.x[p] * PER_H), j = Math.floor(set.y[p] * PER_H), top = byKind.top[k] + (set === particles ? heat.lift[(j < 0 ? 0 : j > N - 1 ? N - 1 : j) * N + (i < 0 ? 0 : i > N - 1 ? N - 1 : i)] : 0); let warm = set.warmth[p] < top ? set.warmth[p] : top; if (warm < byKind.bottom[k]) warm = warm > byKind.bottom[k] - byKind.fusion[k] ? byKind.bottom[k] : warm + byKind.fusion[k]; total += warm; liquid += 1; if (warm < coolest) coolest = warm; if (warm > warmest) warmest = warm; }
					const points = [];
					for (let h = 0; h < heat.count; h += 1) points.push({ x: heat.x[h], y: heat.y[h], radius: heat.radius[h], power: heat.power[h], bag: heat.bag[h] === 1, reached: heat.reached[h] });
					return { on: heat.on, points, coolest: liquid ? options.ambient + coolest : options.ambient, warmest: liquid ? options.ambient + warmest : options.ambient, mean: options.ambient + (liquid ? total / liquid : 0), boiled: heat.boiled, frozen: heat.frozen, melted: heat.melted, condensed: heat.condensed, escaped: heat.escaped, held: heat.held, lost: heat.lost, walled: heat.walled, rested: heat.rested, vented: heat.vented, lift: heat.lift[0], gauge: heat.gauge };
				}
			},
			/**
			 * Bodies of gas (records 42 and 43; see `options.atmosphere`). `read()` gives the bodies as the last step had them:
			 * `outside` (the air outside, at pressure zero) or sealed, the area a body has (m^2), the area its amount takes at
			 * its pressure, its pressure over the atmosphere (Pa) and its amount as the area it takes at the atmosphere's
			 * pressure; the puffs that hold the sealed bodies' gas (`x`, `y`, the body's `id`, `amount` as the body's, and the
			 * `area` it takes at the body's pressure); where the box's gas is, each as area at the atmosphere's pressure
			 * (`gas`: in the sealed bodies, as particles of air in the liquid, as air in the pipes, in the crumbs, and their sum); how many sealed
			 * bodies a step had (mean, most); what has passed, as area at the atmosphere's pressure: `shed` from bodies into
			 * the liquid as particles, `taken` by bodies from them, `drawn` from sealed bodies by inlets, `lost` to the air
			 * outside as particles and `joined` to it with the sealed bodies it took in (less the air it gave where the liquid closed over some of it), `blown` by outlets into sealed bodies
			 * (`bubbles`: how many of them an outlet started; `gas.atOutlets`: the air outlets have gathered and not given yet;
			 * record 49), `moved` to the largest body for want of room for particles, `pressed` by blocks out of bodies they left no room
			 * (record 87; it waits in the crumbs); `pumps`, the share of its flow each pipe
			 * keeps against the pressure it meets; and how many cells without gas were closed. `cells()` gives each cell's body
			 * (0: none; a body's `id` in the list).
			 *   With vapour (record 45): a body's `vapour`, the part of its amount that is vapour; `gas.vapour` and `gas.air`,
			 * the sealed bodies' vapour and all the air there is; `steam`, the vapour in particles of the liquid it was
			 * (`inBodies`, `outside` in the air outside, `waiting` where it boiled, `wisps`, `turnedBack` and no whole particle
			 * yet, their sum `particles`, and `ofKind`, the sum for each liquid), the wisps in the box (`wispsNow`), and what has
			 * happened since the start: `risen` from hot liquid into bodies, `sunk` on cooler liquid, `lidded` under the wall
			 * above and `folded` (in particles of liquid), `formed` in the liquid and `dripped` from the wall above (particles).
			 */
			bodies: {
				read() {
					live();
					const list = [], held = [], atmosphere = options.atmosphere, s = particles;
					let inBodies = 0, air = 0, piped = 0, steamIn = 0, wisps = 0, wispsPiped = 0;
					if (atmosphere > 0) {
						for (let b = 1; b <= bodies.count; b += 1) {
							if (bodies.state[b] === 2) continue;
							let vapour = 0;
							if (steam.any && bodies.state[b] === 0) for (let k = 0; k < kinds.length; k += 1) vapour += steam.of[b * MOST_KINDS + k];
							list.push({ id: b, outside: bodies.state[b] === 1, cells: bodies.cellsIn[b], area: bodies.geometric[b], takes: bodies.target[b], pressure: bodies.pressure[b], amount: bodies.amount[b] / atmosphere, vapour: vapour / atmosphere, celsius: options.ambient + (bodies.amount[b] > 0 ? bodies.warmth[b] / bodies.amount[b] : 0) });
							steamIn += vapour;
							if (bodies.state[b] === 0) inBodies += bodies.amount[b] / atmosphere;
						}
						for (let m = 0; m < puffs.n; m += 1) { const b = puffs.body[m]; const warm = bodies.amount[b] > 0 ? bodies.warmth[b] / bodies.amount[b] : 0; held.push({ x: puffs.x[m], y: puffs.y[m], id: b, amount: puffs.amount[m] / atmosphere, area: (puffs.amount[m] * (1 + warm / (options.ambient + 273.15))) / Math.max(0.05 * atmosphere, atmosphere + bodies.pressure[b]), celsius: options.ambient + warm }); }
						if (gas.any && !bag.on) for (let p = 0; p < s.n; p += 1) if (gasKind[s.kind[p]] && !(byKind.condenseUnder[s.kind[p]] > -Infinity)) { if (byKind.wispOf[s.kind[p]] !== 0) wisps += 1; else air += 1; }
					}
					// (Air on its way through the pipes, and what an inlet has drawn that is no whole particle yet.)
					if (atmosphere > 0 && !bag.on) {
						for (let pipe = 0; pipe < pipes.count; pipe += 1) for (let i = 0; i < pipes.length[pipe]; i += 1) { const kind = pipes.queue[pipe * CAPACITY + (pipes.head[pipe] + i) % CAPACITY]; if (gasKind[kind] && !(byKind.condenseUnder[kind] > -Infinity)) { if (byKind.wispOf[kind] !== 0) wispsPiped += 1; else piped += AREA; } }
						for (let m = 0; m < ports.count; m += 1) piped += ports.air[m];
					}
					const crumbs = atmosphere > 0 ? bodies.crumbs / atmosphere : 0;
					// (Record 49: the air the outlets have gathered and no body has taken yet.)
					let gathered = 0;
					if (atmosphere > 0 && !bag.on) { for (let m = 0; m < ports.count; m += 1) gathered += ports.gathers[m]; for (let c = 0; c < N * N; c += 1) gathered += bodies.airAt[c]; gathered /= atmosphere; }
					// (Record 45. The vapour, in particles of the liquid it was: in the sealed bodies, in the air outside, waiting where it
					// boiled, and turned back but no whole particle yet. With the liquid's particles these add up to what the box had.)
					const whole = atmosphere > 0 ? steamWhole() : 1;
					let steamOut = 0, steamDew = 0;
					// (By liquid: all of its vapour, wherever it is, in particles of the liquid.)
					const ofKind = [];
					if (atmosphere > 0 && steam.any) for (let k = 0; k < kinds.length; k += 1) {
						steamOut += steam.outside[k]; steamDew += steam.dew[k] + steam.drops[k];
						if (gasKind[k]) continue;
						let all = steam.outside[k] + steam.dew[k] + steam.drops[k];
						for (let b = 1; b <= bodies.count; b += 1) if (bodies.state[b] === 0) all += steam.of[b * MOST_KINDS + k];
						for (let c = 0; c < N * N; c += 1) all += steam.waits[k * N * N + c];
						for (let p = 0; p < s.n; p += 1) if (byKind.wispOf[s.kind[p]] === k + 1) all += atmosphere * AREA;
						for (let pipe = 0; pipe < pipes.count; pipe += 1) for (let i = 0; i < pipes.length[pipe]; i += 1) if (byKind.wispOf[pipes.queue[pipe * CAPACITY + (pipes.head[pipe] + i) % CAPACITY]] === k + 1) all += atmosphere * AREA;
						ofKind.push({ name: kinds[k].name, particles: all / whole });
					}
					const asWisps = (wisps + wispsPiped) * atmosphere * AREA;
					const vapours = { inBodies: steamIn / whole, outside: steamOut / whole, waiting: steam.waiting / whole, turnedBack: steamDew / whole, wisps: asWisps / whole, particles: (steamIn + steamOut + steam.waiting + steamDew + asWisps) / whole, ofKind, wispsNow: wisps, wispsShed: steam.shed, wispsTaken: steam.taken, formed: steam.formed, dripped: steam.dripped, sunk: steam.sunk / whole, lidded: steam.lidded / whole, fogged: steam.fogged / whole, folded: steam.folded / whole, risen: steam.risen / whole };
					return { atmosphere, sealed: options.sealed, list, puffs: held, steam: vapours, gas: { inBodies, inLiquid: air * AREA, inPipes: piped, atOutlets: gathered, crumbs, total: inBodies + air * AREA + piped + gathered + crumbs, vapour: atmosphere > 0 ? steamIn / atmosphere : 0, air: inBodies - (atmosphere > 0 ? steamIn / atmosphere : 0) + air * AREA + piped + gathered + crumbs }, sealedMean: bodies.steps > 0 ? bodies.sealedSum / bodies.steps : 0, sealedMost: bodies.sealedMost, shed: bodies.shed, taken: bodies.taken, drawn: bodies.drawn, blown: bodies.blown, bubbles: bodies.bubbles, joined: bodies.joined, pumps: Array.from({ length: pipes.count }, (_, pipe) => (atmosphere > 0 && !bag.on ? bodies.pipeLets[pipe] : 1)), lost: bodies.lost, moved: bodies.moved, closed: bodies.closed, pressed: bodies.pressed };
				},
				cells() { live(); return bodies.label; },
				/**
				 * For a picture (record 51): into `into`, a byte for each cell, how much of the gas in the cell's body is vapour
				 * (255: all of it; 0: none of it, or no gas in the cell). The air outside counts as one body. False, with `into`
				 * left as it was, where the box holds no vapour to show (no atmosphere, a bag, or nothing has boiled).
				 */
				mist(into) {
					live();
					if (!(options.atmosphere > 0) || bag.on || !steam.any || !bodies.started) return false;
					const { label, state, amount, geometric } = bodies, { of, outside } = steam, count = bodies.count, share = bodies.mistOf;
					let outVapour = 0, outArea = 0, any = false;
					for (let k = 0; k < kinds.length; k += 1) outVapour += outside[k];
					for (let b = 1; b <= count; b += 1) if (state[b] === 1) outArea += geometric[b];
					const outShare = outArea > 0 ? Math.min(1, outVapour / (outArea * options.atmosphere)) : 0;
					for (let b = 1; b <= count; b += 1) {
						let vapour = 0;
						if (state[b] === 0 && amount[b] > 0) for (let k = 0; k < kinds.length; k += 1) vapour += of[b * MOST_KINDS + k];
						share[b] = state[b] === 1 ? outShare : state[b] === 0 && amount[b] > 0 ? Math.min(1, vapour / amount[b]) : 0;
						if (share[b] > 0) any = true;
					}
					if (!any) return false;
					for (let c = 0; c < N * N; c += 1) { const b = label[c]; into[c] = b > 0 ? Math.round(255 * share[b]) : 0; }
					return true;
				}
			},
			/**
			 * Gases (record 37; see `options.air`). `read()` gives how many particles of each gas the box holds, how many
			 * have left it for open space, and how many an inlet has drawn in there.
			 */
			gas: {
				read() {
					live();
					if (gas.known !== kinds.length) markGases();
					const counts = {};
					kinds.forEach((entry, index) => { if (gasKind[index]) counts[entry.name] = 0; });
					for (const set of [particles, outer.particles]) for (let p = 0; p < set.n; p += 1) if (gasKind[set.kind[p]]) counts[kinds[set.kind[p]].name] += 1;
					return { particles: counts, released: gas.released, drawn: gas.drawn };
				}
			},
			/**
			 * What is dissolved in the liquids (record 59; see `SOLUTES`). `set(name, value, where)` puts an amount (0 to 1) of
			 * a part into the liquids within `where`; from then on the box carries that part. `read()` gives, for each part it
			 * carries, the sum over its particles (`total`: in the liquids, `piped` in the pipes and `left` in cells whose
			 * particles boiled away) and the least and most in one particle. `values(name)`: by particle, as `state` shows them.
			 */
			solutes: {
				names: [...SOLUTES],
				get on() { return solutes.live.length > 0; },
				set(name, value, where) { live(); return setSolute(name, value, where); },
				clear() { live(); clearSolutes(); },
				read() { live(); return readSolutes(); },
				values(name) { live(); return state[SOLUTE_FIELDS[SOLUTES.indexOf(name)]]; }
			},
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
			 * passed each port, `content(pipe, parts)` the liquids along a pipe from its outlet end to its inlet end,
			 * `warmth(pipe)` the mean temperature of what it holds.
			 *   Record 62: a pipe with `source` (a liquid's name; outlets only) is a faucet, whose liquid is made as it
			 * is drawn on until the box is nine tenths full, `paint`ed as it says; one with `sink: true` (inlets only)
			 * is a drain, which keeps nothing of what it takes. `read()` gives the particles made and thrown away. An
			 * outlet may say `up: true` to let the liquid out against gravity.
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
				set(list) { live(); setPipes(ring.on && Array.isArray(list) ? list.map((pipe) => (pipe !== null && typeof pipe === 'object' ? { ...pipe, inlets: allAlongGrid(pipe.inlets), outlets: allAlongGrid(pipe.outlets) } : pipe)) : list); },
				read() {
					live();
					return {
						lost: pipes.lost, made: pipes.made, drained: pipes.drained,
						pipes: Array.from({ length: pipes.count }, (_, pipe) => ({ flow: pipes.flow[pipe], capacity: pipes.capacity[pipe], push: pipes.push[pipe], held: pipes.length[pipe] })),
						ports: Array.from({ length: ports.count }, (_, m) => ({
							inlet: ports.inlet[m] === 1, pipe: ports.pipe[m], bag: ports.bag[m] === 1, up: ports.up[m] === 1, x: ring.on ? alongBox(ports.x[m]) : ports.x[m], y: ports.y[m], radius: ports.radius[m], spread: ports.spread[m], open: ports.open[m],
							// Whether the port has no cell to work on: a bag lies over it (record 34), or it lies outside the wall.
							resting: ports.cellCount[m] === 0,
							// Record 63: 1 while an inlet of the liquid around holds a bag's membrane, 2 while an outlet pushes it off.
							holds: bag.on && bag.immersed ? ports.gripped[m] : 0,
							// Area per second the port moved in the last step as the pressure saw it, and the particles that have passed it, per liquid.
							asked: Math.abs(ports.asked[m]), passed: Array.from(ports.passed.subarray(m * MOST_KINDS, m * MOST_KINDS + kinds.length))
						}))
					};
				},
				content(pipe, parts) {
					live();
					const held = pipes.length[pipe] ?? 0;
					return Array.from({ length: parts }, (_, part) => held === 0 ? -1 : pipes.queue[pipe * CAPACITY + (pipes.head[pipe] + Math.min(held - 1, Math.floor(((part + 0.5) * held) / parts))) % CAPACITY]);
				},
				/** The mean temperature of what a pipe holds (C; the box's own where it holds nothing). With `walls` it goes towards the box's (record 50). */
				warmth(pipe) {
					live();
					const held = pipes.length[pipe] ?? 0;
					let sum = 0;
					for (let e = 0; e < held; e += 1) sum += pipes.warmth[pipe * CAPACITY + ((pipes.head[pipe] + e) % CAPACITY)];
					return options.ambient + (held > 0 ? sum / held : 0);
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
				set(spec) { live(); setWheel(ring.on && spec !== null && typeof spec === 'object' ? { ...spec, x: Number(spec.x ?? CENTRE) - ring.offset } : spec); },
				read() {
					live();
					if (!wheel.on) return null;
					return {
						x: ring.on ? alongBox(wheel.x) : wheel.x, y: wheel.y, radius: wheel.radius, hub: wheel.hub, paddles: wheel.count, thickness: 2 * wheel.half,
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
				set(spec) { live(); setBags(spec === null || spec === undefined || spec === false ? [] : [spec]); },
				read() { live(); return readBag(); },
				/** (Record 88.) Gas into a bag of gas, or out of it: see `blowBag`. */
				blow(amount) { live(); return blowBag(amount, 0); }
			},
			/**
			 * (Record 85.) Several bags: `set` takes a list of what `bag.set` takes for one (at most four; several stand in the liquid of the box,
			 * or in the air where it has none) and `read` gives a reading of each. `touching` is at how many places bags were held off one another
			 * in the last step, `nearest` how close two membranes came then (m; negative: one within the other), `rounds` the most times a step
			 * was solved over for the places that hold or let go.
			 */
			bags: {
				set(list) { live(); setBags(list); },
				read() { live(); return readBags(); },
				/** (Record 88.) Gas into bag `index`, a bag of gas, or out of it: see `blowBag`. */
				blow(amount, index = 0) { live(); return blowBag(amount, Math.floor(Number(index)) || 0); },
				get count() { return bags.count; },
				get touching() { return touch.held; },
				get nearest() { return bags.nearest; },
				get rounds() { return bags.rounds; },
				get lost() { return bags.lost; }, get relaid() { return bags.relaid; }, get gaveWay() { return bags.gaveWay; }
			},
			/**
			 * Strands of seaweed (record 67; see `swayWeeds`). `set([{ x, y, length }])` puts strands in the box, each rooted
			 * at a place (metres, y up) with its length; `set([])` takes them away. A strand set again with the same length keeps
			 * its shape and follows its root. `read()` gives each strand's nodes, from the root (`x`, `y`), and the distance
			 * between them. They rest while a bag is in the box, and pass through a wheel.
			 */
			weeds: {
				set(list) { live(); setWeeds(list); },
				read() {
					live();
					const strands = [];
					for (let s = 0; s < weeds.count; s += 1) { const base = s * WEED_NODES, end = base + weeds.nodes[s]; strands.push({ x: weeds.x.slice(base, end), y: weeds.y.slice(base, end), spacing: weeds.spacing[s] }); }
					return strands;
				}
			},
			/**
			 * Solid blocks (record 69; see `solids` in `build`). `set([{ shape, x, y, ... }])` takes every block out and puts
			 * these in; `add({ ... })` puts one more in and returns its place in the list; `remove(place)` takes one out
			 * (those after it move up). A block is `shape: 'box'` with `width` and `height`, `shape: 'disc'` with `radius`
			 * and `sides` (3, 4, 5, 6, 8, 10 or 12), or `corners: [[x, y], ...]` (3 to 12, convex, about `x`, `y`). Lengths
			 * are in metres (y up). `direction: [x, y]` turns it, `density` is in kg/m^3 (600 unless said), `vx`, `vy`
			 * (m/s) and `spin` (rad/s, counter-clockwise) set it moving, and `fixed: true` holds it fast. A block is at
			 * least 7.5 mm thick every way and reaches at most 50 mm from its middle; a box holds twelve. The particles a
			 * new block lies on make way at once. `pull(place, { x, y, at })` pulls a block towards a place as a finger
			 * would, by the point of it that lies at `at` (its middle unless said) when the pull starts; `pull(place, null)`
			 * lets it go. `read()` gives the blocks as they are (`blocks`: where, how they stand and move, their corners in
			 * the box, the pressure's last push `force` and the particles' `struck`, per metre of depth), the rows that push
			 * (`touching`) and counters for checks; null without blocks. `options.solidFriction` and `solidDrag` set the
			 * friction between blocks and on the walls and the rate at which the liquid slows a wet block. Blocks do not go
			 * together with the wheel or the round wall yet. Under an atmosphere (record 87) a sealed body of gas pushes the blocks its
			 * cells lie along and is squeezed by them: blocks that are held together around a hollow, open below, keep their air. Beside bags (record 86) they lie in the liquid around the
			 * bags and hold the membranes off as a bag holds another off; a block is not put on a bag, nor a bag on a block, and lumps
			 * (`bind`) are refused while there is a bag.
			 */
			solids: {
				set(list, joints) { live(); beside(() => setSolids(thingsAlongGrid(list), allAlongGrid(joints))); if (bag.on) forgetBlockPlaces(); },
				join(list) { live(); beside(() => { joinSolids(allAlongGrid(list)); }); },
				strand(spec) { return strandOf(spec); },
				add(spec) { live(); const place = beside(() => addSolid(thingAlongGrid(spec))); if (bag.on) forgetBlockPlaces(); return place; },
				remove(place) { live(); beside(() => removeSolid(place)); if (bag.on) forgetBlockPlaces(); },
				/**
				 * Lumps (record 77): `bind(list, { fixed })` makes one block of the particles whose places `list` holds — the convex
				 * shape around them, as heavy as they are — and returns its place among the blocks; the grains go where it goes.
				 * `loose(place)` lets it go again: the grains are loose where they lie, the block is taken out (`remove` does the
				 * same; after `loose` the ice of a box that freezes takes no loose grains in for three seconds). `set` leaves the lumps in the box, after the blocks it puts in. `read().blocks[k].grains` says how many
				 * grains a block holds (0: a block that was put in as one).
				 */
				bind(list, spec) { live(); return bindGrains(list, spec); },
				loose(place) { live(); looseGrains(place); heat.handWait = HAND_WAIT; },
				/**
				 * A lump changes (record 78): `grow(place, list)` takes particles of the box into the lump (their places among
				 * the box's particles), `shed(place, list)` lets grains of it go (their places among the bound grains, counted
				 * as `state` shows them after the box's own). The lump is then the lump of the grains it holds: its shape, its
				 * weight and its movement follow, nothing of the momentum is lost, and it keeps its place among the blocks.
				 * Both return how many grains it holds. `grow` throws, changing nothing, where the result cannot be a lump;
				 * `shed` lets all of it go where the rest cannot be one, and returns 0.
				 */
				grow(place, list) { live(); return growLump(place, list); },
				shed(place, list) { live(); return shedLump(place, list); },
				/**
				 * Lumps join and part (record 80). `merge(a, b)` makes one lump of two, in the lower of their places, with the
				 * momentum of both; it throws, changing nothing, where the grains of both cannot be one lump. `split(place,
				 * { x, y, dx, dy })` parts a lump along the line through (x, y) that runs along (dx, dy): the grains to the
				 * right of it are a lump of their own. It returns the two places, -1 for a side whose grains cannot be a lump
				 * and lie loose. (`options.lumpBreak`: a jolt breaks a lump. With `freezing`, lumps of ice that lie against
				 * each other freeze together. `read()` counts both: `broken`, `stuck`.)
				 */
				merge(a, b) { live(); return mergeLumps(a, b); },
				split(place, line) { live(); return splitLump(place, Number(line?.x), Number(line?.y), Number(line?.dx), Number(line?.dy)); },
				/**
				 * `weld(a, b)` holds two blocks of any kind together as one where they lie against each other (two joints: the
				 * pair has no way to turn): a lump on a block, a body with a hollow. Not two that are joined already, or through
				 * others. `unweld(place, other)` takes that away again (from all it is held to, without `other`); both return how
				 * many joints. A joint of the kind is told by `read().joints[k].weld`; blocks that are held together have the same
				 * `read().blocks[k].body`. (`id` there: a block's own number, which stays when others come and go and its place
				 * changes.)
				 */
				weld(a, b) { live(); return beside(() => weldSolids(a, b)); },
				unweld(place, other) { live(); return beside(() => unweldSolids(place, other)); },
				pull(place, to) { live(); pullSolid(place, ring.on && to !== null && typeof to === 'object' ? { ...alongGrid(to), ...(to.at ? { at: alongGrid(to.at) } : {}) } : to); },
				read() {
					live();
					const read = beside(() => readSolids());
					// (Record 91: a block's middle within the box's width, and its corners with it: a block across the picture's edge has corners past it. Its speed is the box's.)
					if (ring.on && read) {
						for (const block of read.blocks) { const by = alongBox(block.x) - block.x; block.x += by; for (const corner of block.corners) corner[0] += by; if (!block.fixed) block.vx += ring.speed; }
						for (const joint of read.joints) joint.x = alongBox(joint.x);
						for (const touch of read.touching) touch.x = alongBox(touch.x);
					}
					return read;
				}
			},
			/**
			 * Grains (record 70; see `grains` in `build`): sand is one of the liquids (`liquids: ['sand']`, a pipe's `source`). `read()` gives the
			 * counts of the last step: cells of sand, those that gave way, the groups of cells that held, the cells in groups that
			 * lie still and the groups that move as a piece, and the largest stress (Pa); null while the box holds no sand.
			 */
			grains: { read() { live(); return readGrains(); } },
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
