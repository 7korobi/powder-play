import {
	MPM_LIQUID_CONTACT_APPROACH_SPEED_MULTIPLIER,
	MPM_LIQUID_CONTACT_RELAXATION_SECONDS,
	MPM_LIQUID_CONTACT_RESOLVED_GRADIENT,
	MPM_LIQUID_CONTACT_SEPARATION_FRACTION,
	MPM_LIQUID_DEMIX_CELLS_PER_RELAXATION,
	MPM_PARTICLE_MARKER_REFERENCE_AREA,
	MPM_LIQUID_STABLE_ORDER_EPSILON,
	MPM_TRIANGLE_FLUID_TANGENTIAL_DRAG_RATE
} from '../materials.js';

/**
 * Both WGSL templates below hold two variants of their shader module. Lines between
 * `//#if NAME` and `//#else` (or `//#endif`) belong to the variant with NAME enabled, and
 * lines between `//#else` and `//#endif` to the variant without it. Markers do not nest.
 *
 * The variants without a name enabled are the modules of every scene that asks for neither
 * the multi-liquid kernels nor a liquid palette. Keeping them as their own text means such a
 * scene compiles the same WGSL, and so does the same GPU work, whatever the other variant
 * grows to need.
 */
function selectWgslVariant(template: string, name: string, enabled: boolean): string {
	const lines: string[] = [];
	let branch: 'if' | 'else' | null = null;
	for (const line of template.split('\n')) {
		if (line.startsWith('//#')) {
			if (line === `//#if ${name}` && branch === null) branch = 'if';
			else if (line === '//#else' && branch === 'if') branch = 'else';
			else if (line === '//#endif' && branch !== null) branch = null;
			else throw new Error(`Unexpected WGSL variant marker "${line}".`);
			continue;
		}
		if (branch === null || (branch === 'if') === enabled) lines.push(line);
	}
	if (branch !== null) throw new Error(`Unclosed WGSL variant marker for ${name}.`);
	return lines.join('\n');
}

const MLS_MPM_COMPUTE_TEMPLATE = /* wgsl */ `
struct Particle {
	position: vec2<f32>,
	velocity: vec2<f32>,
	c: vec4<f32>,
	f: vec4<f32>,
	plasticVolume: f32,
	materialTag: u32,
	volume: f32,
	damage: f32,
}

struct GridNode {
	mass: f32,
//#if MULTI_LIQUID
	// The two reference volumes occupy what was alignment padding; the stride stays 80 bytes.
	waterReferenceVolume: f32,
//#endif
	momentum: vec2<f32>,
	velocity: vec2<f32>,
	waterMass: f32,
//#if MULTI_LIQUID
	oilReferenceVolume: f32,
//#endif
	waterMomentum: vec2<f32>,
	waterVelocity: vec2<f32>,
	waterVolume: f32,
	oilMass: f32,
	oilMomentum: vec2<f32>,
	oilVelocity: vec2<f32>,
	oilVolume: f32,
}

struct TriangleFieldNode {
	signedDistance: f32,
	bodyStartPlusOne: u32,
	normal: vec2<f32>,
	barycentric: vec2<f32>,
	impulse: vec2<f32>,
}

struct TriangleFieldBody {
	first: vec2<f32>,
	second: vec2<f32>,
	third: vec2<f32>,
	minimum: vec2<f32>,
	maximum: vec2<f32>,
	bodyStart: u32,
	valid: u32,
}

struct TriangleContactImpulseBody {
	minimumNode: vec2<i32>,
	maximumNode: vec2<i32>,
	bodyStart: u32,
	valid: u32,
}

struct TriangleContactState {
	velocity: vec2<f32>,
	contactCount: atomic<u32>,
	padding: u32,
}

struct TriangleDistanceSample {
	signedDistance: f32,
	normal: vec2<f32>,
	barycentric: vec2<f32>,
	valid: u32,
}

struct SolidBond {
	endpoints: vec2<u32>,
	restLength: f32,
	failureStrain: f32,
	damage: f32,
	broken: u32,
}

struct SimulationParams {
	grid: vec4<u32>,
	counts: vec4<u32>,
	physical: vec4<f32>,
	material: vec4<f32>,
	gravityAndDomain: vec4<f32>,
	bonding: vec4<f32>,
	cflBounds: vec4<f32>,
	fracture: vec4<u32>,
	wall: vec4<f32>,
	liquidCorrection: vec4<f32>,
	liquidSeparation: vec4<f32>,
}

struct InteractionParams {
	targetAndRadius: vec4<f32>,
	force: vec4<f32>,
}

struct PickParams {
	pointAndRadius: vec4<f32>,
	countAndPadding: vec4<u32>,
}

struct CloneParams {
	rangeAndObjectId: vec4<u32>,
	offsetAndDomain: vec4<f32>,
	bondRangeAndCapacity: vec4<u32>,
}

struct OutletParams {
	bounds: vec4<f32>,
}


@group(0) @binding(0) var<uniform> params: SimulationParams;
@group(0) @binding(1) var<storage, read> particlesIn: array<Particle>;
@group(0) @binding(2) var<storage, read_write> particlesOut: array<Particle>;
@group(0) @binding(3) var<storage, read_write> bucketHeads: array<atomic<i32>>;
@group(0) @binding(4) var<storage, read_write> bucketNext: array<i32>;
@group(0) @binding(5) var<storage, read_write> gridNodes: array<GridNode>;
@group(0) @binding(6) var<storage, read_write> stateError: array<atomic<u32>>;
@group(0) @binding(7) var<uniform> interactionParams: InteractionParams;
@group(0) @binding(8) var<storage, read> particleObjectIds: array<u32>;
@group(0) @binding(9) var<uniform> pickParams: PickParams;
@group(0) @binding(10) var<storage, read_write> pickResult: array<u32>;
@group(0) @binding(11) var<storage, read_write> cloneParticles: array<Particle>;
@group(0) @binding(12) var<storage, read_write> cloneObjectIds: array<u32>;
@group(0) @binding(13) var<uniform> cloneParams: CloneParams;
@group(0) @binding(14) var<storage, read_write> preparedAffines: array<vec4<f32>>;
@group(0) @binding(15) var<storage, read_write> surfaceFields: array<vec2<f32>>;
@group(0) @binding(16) var<storage, read_write> triangleFieldNodes: array<TriangleFieldNode>;
@group(0) @binding(17) var<storage, read_write> bondedBodyStarts: array<u32>;
@group(0) @binding(18) var<storage, read_write> cflSpeedPartials: array<f32>;
@group(0) @binding(19) var<storage, read_write> cflMaximumSpeed: array<f32>;
@group(0) @binding(20) var<storage, read_write> fractureBonds: array<SolidBond>;
@group(0) @binding(21) var<storage, read> fractureBondTopology: array<u32>;
@group(0) @binding(22) var<uniform> outletParams: OutletParams;
@group(0) @binding(23) var<storage, read_write> outletRemovalCounter: array<atomic<u32>>;
@group(0) @binding(24) var<storage, read_write> cflStepProgress: array<atomic<u32>>;
@group(0) @binding(25) var<storage, read_write> triangleContactStates: array<TriangleContactState>;
@group(0) @binding(26) var<storage, read_write> trianglePairContactCache: array<vec4<f32>>;
@group(0) @binding(27) var<storage, read_write> trianglePairContactCandidates: array<atomic<u32>>;
@group(0) @binding(28) var<storage, read_write> triangleFieldCandidates: array<u32>;
@group(0) @binding(29) var<storage, read_write> atomicGrid: array<atomic<i32>>;
@group(0) @binding(30) var<storage, read> materialParameters: array<vec4<f32>>;
@group(0) @binding(31) var<storage, read_write> atomicGridNext: array<atomic<i32>>;

var<workgroup> cflSpeedReduction: array<f32, 64>;
var<workgroup> cflWaveSpeedReduction: array<f32, 64>;
var<workgroup> triangleFieldBodyCache: array<TriangleFieldBody, 64>;
var<workgroup> triangleContactImpulseBody: TriangleContactImpulseBody;
var<workgroup> triangleContactImpulseFirst: array<vec2<f32>, 64>;
var<workgroup> triangleContactImpulseSecond: array<vec2<f32>, 64>;
var<workgroup> triangleContactImpulseThird: array<vec2<f32>, 64>;

const ERROR_STENCIL: u32 = 1u;
const ERROR_DEFORMATION: u32 = 2u;
const ERROR_P2G: u32 = 4u;
const ERROR_GRID: u32 = 8u;
const ERROR_G2P: u32 = 16u;
const ERROR_DEFORMATION_SUBSTEP_LIMIT: u32 = 32u;
const ERROR_PROJECTED_DEFORMATION: u32 = 64u;
const ERROR_P2G_INVALID_MATERIAL: u32 = 128u;
const ERROR_P2G_NONFINITE_PARTICLE: u32 = 256u;
const ERROR_P2G_NONFINITE_ACCUMULATION: u32 = 1024u;
const ERROR_P2G_NONFINITE_NODE: u32 = 2048u;
const ERROR_TRIANGLE_CONTACT: u32 = 4096u;
const ERROR_TRIANGLE_BOND: u32 = 8192u;
const ERROR_CFL_BOUND: u32 = 16384u;
const ERROR_FRACTURE_BOND: u32 = 32768u;
const ERROR_FIXED_POINT_RANGE: u32 = 65536u;
const FIXED_POINT_SCALE: f32 = 16777216.0;
//#if MULTI_LIQUID
const ATOMIC_GRID_WORDS: u32 = 13u;
//#else
const ATOMIC_GRID_WORDS: u32 = 11u;
//#endif
const BONDED_TRIANGLE_SOLVER_ITERATIONS: u32 = 2u;
const TRIANGLE_CONTACT_SKIN_CELLS: f32 = 0.1;
const TRIANGLE_CONTACT_IMPULSE_RELAXATION: f32 = 0.25;
const LIQUID_CONTACT_SEPARATION_FRACTION: f32 = ${MPM_LIQUID_CONTACT_SEPARATION_FRACTION};
const LIQUID_CONTACT_APPROACH_SPEED_MULTIPLIER: f32 = ${MPM_LIQUID_CONTACT_APPROACH_SPEED_MULTIPLIER};
const LIQUID_CONTACT_RELAXATION_SECONDS: f32 = ${MPM_LIQUID_CONTACT_RELAXATION_SECONDS};
const LIQUID_STABLE_ORDER_EPSILON: f32 = ${MPM_LIQUID_STABLE_ORDER_EPSILON};
//#if MULTI_LIQUID
const LIQUID_CONTACT_RESOLVED_GRADIENT: f32 = ${MPM_LIQUID_CONTACT_RESOLVED_GRADIENT};
const LIQUID_DEMIX_CELLS_PER_RELAXATION: f32 = ${MPM_LIQUID_DEMIX_CELLS_PER_RELAXATION};
//#endif
const TRIANGLE_FLUID_TANGENTIAL_DRAG_RATE: f32 = ${MPM_TRIANGLE_FLUID_TANGENTIAL_DRAG_RATE};
const TRIANGLE_FIELD_CANDIDATE_BODY_LIMIT: u32 = 512u;
const TRIANGLE_FIELD_CANDIDATE_BODY_WORD_BITS: u32 = 32u;
const TRIANGLE_FIELD_CANDIDATE_TILE_SIZE: u32 = 16u;
const TRIANGLE_PAIR_CONTACT_CANDIDATE_WORD_BITS: u32 = 32u;
const SURFACE_ERROR_BUCKET: u32 = 1u;
const SURFACE_ERROR_PARTICLE_AREA: u32 = 2u;
const SURFACE_ERROR_ACCUMULATION: u32 = 4u;
const MODEL_NEO_HOOKEAN: u32 = 0u;
const MODEL_SNOW: u32 = 1u;
const MODEL_WATER: u32 = 2u;
const MODEL_OIL: u32 = 3u;
const MODEL_POWDER: u32 = 4u;
const MODEL_REMOVED: u32 = 7u;
const PARTICLE_MODEL_MASK: u32 = 7u;
const PARTICLE_BONDED_VERTEX_SHIFT: u32 = 3u;
const PARTICLE_MATERIAL_ID_SHIFT: u32 = 5u;

fn particleMaterialModel(particle: Particle) -> u32 {
	return particle.materialTag & PARTICLE_MODEL_MASK;
}

fn particleMaterialParameters(particle: Particle) -> vec4<f32> {
	return materialParameters[particle.materialTag >> PARTICLE_MATERIAL_ID_SHIFT];
}

fn bondedTriangleVertexMarker(particle: Particle) -> u32 {
	return (particle.materialTag >> PARTICLE_BONDED_VERTEX_SHIFT) & 3u;
}

fn particleReferenceVolume(particle: Particle) -> f32 {
	return select(params.physical.z, particle.volume, particle.volume > 0.0);
}
const SNOW_COMPRESSION_YIELD: f32 = 0.025;
const SNOW_STRETCH_YIELD: f32 = 0.0075;
const SNOW_HARDENING: f32 = 10.0;
const SNOW_MIN_PLASTIC_VOLUME: f32 = 0.6;
const SNOW_MAX_PLASTIC_VOLUME: f32 = 20.0;
const SNOW_MAX_HARDENING_EXPONENT: f32 = 20.0;
const MIN_LIQUID_DETERMINANT: f32 = 0.5;
const MAX_LIQUID_DETERMINANT: f32 = 2.0;
const LIQUID_FILL_INTERIOR_THRESHOLD: f32 = 0.6;
const LIQUID_FILL_DEAD_BAND: f32 = 0.03;
const LIQUID_FILL_MAX_STEP_RATIO: f32 = 1.05;
const LIQUID_SEPARATION_MAX_STEP: f32 = 0.25;
const LIQUID_SEPARATION_INTERIOR_FILL: f32 = 0.9;
const LIQUID_SPRAY_FILL: f32 = 0.4;
const MIN_POWDER_DETERMINANT: f32 = 0.5;
const MIN_NEO_HOOKEAN_STRETCH: f32 = 0.05;
const MAX_NEO_HOOKEAN_STRETCH: f32 = 20.0;
const MAX_NEO_HOOKEAN_STRETCH_SQUARED: f32 =
	MAX_NEO_HOOKEAN_STRETCH * MAX_NEO_HOOKEAN_STRETCH;
const MAX_DEFORMATION_INCREMENT: f32 = 0.25;
const MAX_DEFORMATION_SUBSTEPS: f32 = 64.0;

struct Decomposition2 {
	sigma: vec2<f32>,
	u0: vec2<f32>,
	u1: vec2<f32>,
	v0: vec2<f32>,
	v1: vec2<f32>,
}

fn finiteFloat(value: f32) -> bool {
	return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}

fn recordDeformationFailure(
	particleIndex: u32,
	failedDeterminant: f32,
	deformationIncrement: f32,
	precedingDeterminant: f32,
) {
	let previousClaim = atomicOr(&stateError[6], 1u);
	if (previousClaim == 0u) {
		atomicStore(&stateError[1], particleIndex);
		atomicStore(&stateError[2], bitcast<u32>(failedDeterminant));
		atomicStore(&stateError[3], bitcast<u32>(deformationIncrement));
		atomicStore(&stateError[4], bitcast<u32>(precedingDeterminant));
	}
}

fn recordProjectedDeformationFailure(particleIndex: u32, deformation: vec4<f32>) {
	let previousClaim = atomicOr(&stateError[6], 2u);
	if (previousClaim == 0u) {
		atomicStore(&stateError[1], particleIndex);
		atomicStore(&stateError[2], bitcast<u32>(deformation.x));
		atomicStore(&stateError[3], bitcast<u32>(deformation.y));
		atomicStore(&stateError[4], bitcast<u32>(deformation.z));
		atomicStore(&stateError[5], bitcast<u32>(deformation.w));
	}
}

fn finiteVec2(value: vec2<f32>) -> bool {
	return finiteFloat(value.x) && finiteFloat(value.y);
}

fn finiteVec4(value: vec4<f32>) -> bool {
	return finiteFloat(value.x) &&
		finiteFloat(value.y) &&
		finiteFloat(value.z) &&
		finiteFloat(value.w);
}

fn determinant2x2(matrix: vec4<f32>) -> f32 {
	let secondProduct = matrix.y * matrix.z;
	// Keep the product residual when the determinant terms nearly cancel.
	let secondProductError = fma(matrix.y, matrix.z, -secondProduct);
	return fma(matrix.x, matrix.w, -secondProduct) - secondProductError;
}

fn particleWaveSpeedBound(particle: Particle) -> f32 {
	let model = particleMaterialModel(particle);
	let material = particleMaterialParameters(particle);
	if (
		model == MODEL_WATER ||
		model == MODEL_OIL
	) {
		if (
			!finiteFloat(material.x) ||
			!finiteFloat(material.z) ||
			material.x <= 0.0 ||
			material.z <= 0.0
		) {
			return 3.402823466e38;
		}
		var waveSpeedSquared = material.x / material.z;
		if (material.w > 0.0) {
			let determinant = determinant2x2(particle.f);
			if (
				!finiteFloat(material.w) ||
				material.w <= 0.0 ||
				!finiteFloat(determinant) ||
				determinant <= 0.0
			) {
				return 3.402823466e38;
			}
			waveSpeedSquared =
				material.w *
				waveSpeedSquared *
				pow(1.0 / determinant, material.w - 1.0);
		}
		if (!finiteFloat(waveSpeedSquared) || waveSpeedSquared < 0.0) {
			return 3.402823466e38;
		}
		return sqrt(waveSpeedSquared);
	}
	if (model != MODEL_NEO_HOOKEAN) {
		return 3.402823466e38;
	}
	if (!finiteFloat(particle.damage)) {
		return 3.402823466e38;
	}
	let remainingStrength = 1.0 - clamp(particle.damage, 0.0, 1.0);
	if (remainingStrength <= 0.0) {
		return 0.0;
	}
	let lambda = material.x * remainingStrength;
	let mu = material.y * remainingStrength;

	let determinant = determinant2x2(particle.f);
	let deformationTrace =
		particle.f.x * particle.f.x +
		particle.f.y * particle.f.y +
		particle.f.z * particle.f.z +
		particle.f.w * particle.f.w;
	if (
		!finiteFloat(determinant) ||
		determinant <= 0.0 ||
		!finiteFloat(deformationTrace) ||
		!finiteFloat(lambda) ||
		!finiteFloat(mu) ||
		mu < 0.0
	) {
		return 3.402823466e38;
	}
	let discriminant = sqrt(max(
		0.0,
		deformationTrace * deformationTrace -
			4.0 * determinant * determinant,
	));
	let maximumStretchSquared = 0.5 * (deformationTrace + discriminant);
	let volumetricTangent = abs(
		lambda + mu - lambda * log(determinant),
	);
	let referenceDensity = params.physical.y / particleReferenceVolume(particle);
	let waveSpeedSquared =
		(mu * maximumStretchSquared + volumetricTangent) /
		referenceDensity;
	if (
		!finiteFloat(referenceDensity) ||
		referenceDensity <= 0.0 ||
		!finiteFloat(waveSpeedSquared) ||
		waveSpeedSquared < 0.0
	) {
		return 3.402823466e38;
	}
	return sqrt(waveSpeedSquared);
}

fn decompose2x2(matrix: vec4<f32>) -> Decomposition2 {
	let c00 = matrix.x * matrix.x + matrix.z * matrix.z;
	let c01 = matrix.x * matrix.y + matrix.z * matrix.w;
	let c11 = matrix.y * matrix.y + matrix.w * matrix.w;
	let radius = sqrt((c00 - c11) * (c00 - c11) + 4.0 * c01 * c01);
	let sigma0 = sqrt(max(0.0, 0.5 * (c00 + c11 + radius)));
	let determinant = determinant2x2(matrix);
	let sigma1 = determinant / max(sigma0, 1.0e-30);
	let angle = 0.5 * atan2(2.0 * c01, c00 - c11);
	let cosine = cos(angle);
	let sine = sin(angle);
	let v0 = vec2<f32>(cosine, sine);
	let v1 = vec2<f32>(-sine, cosine);
	let u0 = vec2<f32>(
		(matrix.x * v0.x + matrix.y * v0.y) / max(sigma0, 1.0e-30),
		(matrix.z * v0.x + matrix.w * v0.y) / max(sigma0, 1.0e-30),
	);
	let u1 = vec2<f32>(
		-u0.y,
		u0.x,
	);
	return Decomposition2(vec2<f32>(sigma0, sigma1), u0, u1, v0, v1);
}

fn polarRotation(decomposition: Decomposition2) -> vec4<f32> {
	return vec4<f32>(
		decomposition.u0.x * decomposition.v0.x +
			decomposition.u1.x * decomposition.v1.x,
		decomposition.u0.x * decomposition.v0.y +
			decomposition.u1.x * decomposition.v1.y,
		decomposition.u0.y * decomposition.v0.x +
			decomposition.u1.y * decomposition.v1.x,
		decomposition.u0.y * decomposition.v0.y +
			decomposition.u1.y * decomposition.v1.y,
	);
}

fn reconstructDeformation(
	decomposition: Decomposition2,
	sigma: vec2<f32>,
) -> vec4<f32> {
	return vec4<f32>(
		sigma.x * decomposition.u0.x * decomposition.v0.x +
			sigma.y * decomposition.u1.x * decomposition.v1.x,
		sigma.x * decomposition.u0.x * decomposition.v0.y +
			sigma.y * decomposition.u1.x * decomposition.v1.y,
		sigma.x * decomposition.u0.y * decomposition.v0.x +
			sigma.y * decomposition.u1.y * decomposition.v1.x,
		sigma.x * decomposition.u0.y * decomposition.v0.y +
			sigma.y * decomposition.u1.y * decomposition.v1.y,
	);
}

fn granularStressTimesFt(
	matrix: vec4<f32>,
	lambda: f32,
	mu: f32,
	frictionCoefficient: f32,
) -> vec4<f32> {
	let decomposition = decompose2x2(matrix);
	let logStretch = log(decomposition.sigma);
	let logVolume = logStretch.x + logStretch.y;
	let boundedLogVolume = max(log(MIN_POWDER_DETERMINANT), logVolume);
	let pressure = max(0.0, -(lambda + mu) * boundedLogVolume);
	let deviatoricLogStretch = 0.5 * (logStretch.x - logStretch.y);
	let maximumDeviatoricLogStretch =
		frictionCoefficient * pressure / (2.0 * mu);
	let projectedDeviatoricLogStretch =
		min(deviatoricLogStretch, maximumDeviatoricLogStretch);
	let meanLogStretch = 0.5 * logVolume;
	let principalStress = vec2<f32>(
		2.0 * mu * (meanLogStretch + projectedDeviatoricLogStretch) +
			lambda * logVolume,
		2.0 * mu * (meanLogStretch - projectedDeviatoricLogStretch) +
			lambda * logVolume,
	);
	return vec4<f32>(
		principalStress.x * decomposition.u0.x * decomposition.u0.x +
			principalStress.y * decomposition.u1.x * decomposition.u1.x,
		principalStress.x * decomposition.u0.x * decomposition.u0.y +
			principalStress.y * decomposition.u1.x * decomposition.u1.y,
		principalStress.x * decomposition.u0.y * decomposition.u0.x +
			principalStress.y * decomposition.u1.y * decomposition.u1.x,
		principalStress.x * decomposition.u0.y * decomposition.u0.y +
			principalStress.y * decomposition.u1.y * decomposition.u1.y,
	);
}

fn projectGranularDeformation(
	matrix: vec4<f32>,
	lambda: f32,
	mu: f32,
	frictionCoefficient: f32,
) -> vec4<f32> {
	let decomposition = decompose2x2(matrix);
	let logStretch = log(decomposition.sigma);
	let logVolume = logStretch.x + logStretch.y;
	let minimumLogVolume = log(MIN_POWDER_DETERMINANT);
	let boundedLogVolume = max(minimumLogVolume, logVolume);
	let pressure = max(0.0, -(lambda + mu) * boundedLogVolume);
	let deviatoricLogStretch = 0.5 * (logStretch.x - logStretch.y);
	let maximumDeviatoricLogStretch =
		frictionCoefficient * pressure / (2.0 * mu);
	if (
		deviatoricLogStretch <= maximumDeviatoricLogStretch &&
		logVolume >= minimumLogVolume
	) {
		return matrix;
	}
	let projectedDeviatoricLogStretch =
		min(deviatoricLogStretch, maximumDeviatoricLogStretch);
	let meanLogStretch = 0.5 * boundedLogVolume;
	let projectedSigma = exp(vec2<f32>(
		meanLogStretch + projectedDeviatoricLogStretch,
		meanLogStretch - projectedDeviatoricLogStretch,
	));
	return reconstructDeformation(decomposition, projectedSigma);
}

// Experimental: relax liquid J toward the grid-measured occupancy (J / fill).
// Free-surface and wall particles (a nearly empty stencil node) are only corrected when crowded.
fn liquidFillCorrection(phaseVolume: f32, minimumNodePhaseVolume: f32) -> f32 {
	let rate = params.liquidCorrection.x;
	if (!(rate > 0.0)) {
		return 1.0;
	}
	let cellArea = params.physical.x * params.physical.x;
	let fill = phaseVolume / cellArea;
	let interior = minimumNodePhaseVolume >= LIQUID_FILL_INTERIOR_THRESHOLD * cellArea;
	if (!finiteFloat(fill) || fill <= 0.0) {
		return 1.0;
	}
	// Quadrature noise stays inside the dead band; only the excess beyond it is corrected.
	var excess = 1.0;
	if (fill > 1.0 + LIQUID_FILL_DEAD_BAND) {
		excess = fill / (1.0 + LIQUID_FILL_DEAD_BAND);
	} else if (interior && fill < 1.0 - LIQUID_FILL_DEAD_BAND) {
		excess = fill / (1.0 - LIQUID_FILL_DEAD_BAND);
	} else {
		return 1.0;
	}
	return clamp(
		pow(excess, -rate),
		1.0 / LIQUID_FILL_MAX_STEP_RATIO,
		LIQUID_FILL_MAX_STEP_RATIO,
	);
}

//#if MULTI_LIQUID
// Experimental: relax liquid J toward the grid-averaged J of the particle's own phase field.
//#else
// Experimental: relax liquid J toward the grid-averaged J (rest density / local density).
//#endif
// Sub-cell J differences exert no grid force, so without this they never decay.
//#if MULTI_LIQUID
// One rest density per phase gives rest density / local density. Liquids of different rest
// density sharing a phase need the transferred reference volume instead (liquidSeparation.y).
fn liquidJSmoothing(
	restDensity: f32,
	phaseMass: f32,
	phaseVolume: f32,
	phaseReferenceVolume: f32,
	determinant: f32,
) -> f32 {
//#else
fn liquidJSmoothing(restDensity: f32, phaseMass: f32, phaseVolume: f32, determinant: f32) -> f32 {
//#endif
	let rate = params.liquidCorrection.w;
	if (!(rate > 0.0)) {
		return 1.0;
	}
//#if MULTI_LIQUID
	var gridDeterminant = restDensity * phaseVolume / phaseMass;
	if (params.liquidSeparation.y > 0.5) {
		gridDeterminant = phaseVolume / phaseReferenceVolume;
	}
//#else
	let gridDeterminant = restDensity * phaseVolume / phaseMass;
//#endif
	if (!finiteFloat(gridDeterminant) || gridDeterminant <= 0.0 || !(determinant > 0.0)) {
		return 1.0;
	}
	return clamp(
		pow(gridDeterminant / determinant, rate),
		1.0 / LIQUID_FILL_MAX_STEP_RATIO,
		LIQUID_FILL_MAX_STEP_RATIO,
	);
}

fn projectLiquidDeformation(matrix: vec4<f32>) -> vec4<f32> {
	let rotationNumerator = vec2<f32>(matrix.x + matrix.w, matrix.z - matrix.y);
	let rotationScale = max(abs(rotationNumerator.x), abs(rotationNumerator.y));
	let normalizedRotation = rotationNumerator / rotationScale;
	let rotationLength = length(normalizedRotation);
	let rotation = normalizedRotation / rotationLength;
	let volume = determinant2x2(matrix);
	let boundedVolume = clamp(
		volume,
		MIN_LIQUID_DETERMINANT,
		MAX_LIQUID_DETERMINANT,
	);
	let scale = sqrt(boundedVolume);
	return scale * vec4<f32>(rotation.x, -rotation.y, rotation.y, rotation.x);
}

fn projectNeoHookeanDeformation(matrix: vec4<f32>) -> vec4<f32> {
	let decomposition = decompose2x2(matrix);
	let projectedSigma = clamp(
		decomposition.sigma,
		vec2<f32>(MIN_NEO_HOOKEAN_STRETCH),
		vec2<f32>(MAX_NEO_HOOKEAN_STRETCH),
	);
	return reconstructDeformation(decomposition, projectedSigma);
}

fn quadraticWeights(fraction: f32) -> vec3<f32> {
	let left = 1.5 - fraction;
	let center = fraction - 1.0;
	let right = fraction - 0.5;
	return vec3<f32>(
		0.5 * left * left,
		0.75 - center * center,
		0.5 * right * right,
	);
}

fn stencilFitsHalo(base: vec2<i32>) -> bool {
	return base.x >= -1 &&
		base.y >= -1 &&
		base.x + 2 <= i32(params.grid.x + 1u) &&
		base.y + 2 <= i32(params.grid.y + 1u);
}

fn gridIndex(node: vec2<i32>) -> u32 {
	return u32(node.y + 1) * params.grid.z + u32(node.x + 1);
}

fn confineAxis(
	nextPosition: f32,
	velocity: f32,
	maximum: f32,
) -> vec2<f32> {
	if (nextPosition < 0.0 || (nextPosition == 0.0 && velocity < 0.0)) {
		return vec2<f32>(0.0, 0.0);
	}
	if (nextPosition > maximum || (nextPosition == maximum && velocity > 0.0)) {
		return vec2<f32>(maximum, 0.0);
	}
	return vec2<f32>(nextPosition, velocity);
}

fn cross2(first: vec2<f32>, second: vec2<f32>) -> f32 {
	return first.x * second.y - first.y * second.x;
}

fn closestPointOnSegment(
	point: vec2<f32>,
	start: vec2<f32>,
	end: vec2<f32>,
) -> vec3<f32> {
	let edge = end - start;
	let parameter = clamp(dot(point - start, edge) / dot(edge, edge), 0.0, 1.0);
	return vec3<f32>(start + parameter * edge, parameter);
}

fn triangleDistanceSample(
	point: vec2<f32>,
	first: vec2<f32>,
	second: vec2<f32>,
	third: vec2<f32>,
) -> TriangleDistanceSample {
	let signedArea = cross2(second - first, third - first);
	if (!finiteFloat(signedArea) || abs(signedArea) <= 1e-7) {
		return TriangleDistanceSample(0.0, vec2<f32>(0.0), vec2<f32>(0.0), 0u);
	}

	let closestFirstSecond = closestPointOnSegment(point, first, second);
	let closestSecondThird = closestPointOnSegment(point, second, third);
	let closestThirdFirst = closestPointOnSegment(point, third, first);
	var closestPoint = closestFirstSecond.xy;
	var closestEdge = second - first;
	var barycentric = vec2<f32>(closestFirstSecond.z, 0.0);
	var distanceSquared = dot(point - closestPoint, point - closestPoint);
	let secondThirdDistanceSquared =
		dot(point - closestSecondThird.xy, point - closestSecondThird.xy);
	if (secondThirdDistanceSquared < distanceSquared) {
		closestPoint = closestSecondThird.xy;
		closestEdge = third - second;
		barycentric = vec2<f32>(1.0 - closestSecondThird.z, closestSecondThird.z);
		distanceSquared = secondThirdDistanceSquared;
	}
	let thirdFirstDistanceSquared =
		dot(point - closestThirdFirst.xy, point - closestThirdFirst.xy);
	if (thirdFirstDistanceSquared < distanceSquared) {
		closestPoint = closestThirdFirst.xy;
		closestEdge = first - third;
		barycentric = vec2<f32>(0.0, 1.0 - closestThirdFirst.z);
		distanceSquared = thirdFirstDistanceSquared;
	}

	let sideFirst = cross2(second - first, point - first);
	let sideSecond = cross2(third - second, point - second);
	let sideThird = cross2(first - third, point - third);
	let inside =
		(signedArea > 0.0 &&
			sideFirst >= -1e-6 &&
			sideSecond >= -1e-6 &&
			sideThird >= -1e-6) ||
		(signedArea < 0.0 &&
			sideFirst <= 1e-6 &&
			sideSecond <= 1e-6 &&
			sideThird <= 1e-6);
	let distance = sqrt(max(0.0, distanceSquared));
	var normal = vec2<f32>(closestEdge.y, -closestEdge.x);
	if (signedArea < 0.0) {
		normal = -normal;
	}
	let normalLength = length(normal);
	if (normalLength <= 1e-8 || !finiteFloat(distance) || !finiteFloat(normalLength)) {
		return TriangleDistanceSample(0.0, vec2<f32>(0.0), vec2<f32>(0.0), 0u);
	}
	normal = normal / normalLength;
	if (!inside && distance > 1e-8) {
		normal = (point - closestPoint) / distance;
	}
	return TriangleDistanceSample(
		select(distance, -distance, inside),
		normal,
		barycentric,
		1u,
	);
}

fn clearGridNode(index: u32) {
	atomicStore(&bucketHeads[index], -1);
	gridNodes[index].mass = 0.0;
//#if MULTI_LIQUID
	gridNodes[index].waterReferenceVolume = 0.0;
	gridNodes[index].oilReferenceVolume = 0.0;
//#endif
	gridNodes[index].momentum = vec2<f32>(0.0, 0.0);
	gridNodes[index].velocity = vec2<f32>(0.0, 0.0);
	gridNodes[index].waterMass = 0.0;
	gridNodes[index].waterMomentum = vec2<f32>(0.0, 0.0);
	gridNodes[index].waterVelocity = vec2<f32>(0.0, 0.0);
	gridNodes[index].waterVolume = 0.0;
	gridNodes[index].oilMass = 0.0;
	gridNodes[index].oilMomentum = vec2<f32>(0.0, 0.0);
	gridNodes[index].oilVelocity = vec2<f32>(0.0, 0.0);
	gridNodes[index].oilVolume = 0.0;
	triangleFieldNodes[index].signedDistance = params.bonding.z;
	triangleFieldNodes[index].bodyStartPlusOne = 0u;
	triangleFieldNodes[index].normal = vec2<f32>(0.0, 0.0);
	triangleFieldNodes[index].barycentric = vec2<f32>(0.0, 0.0);
	triangleFieldNodes[index].impulse = vec2<f32>(0.0, 0.0);
}

@compute @workgroup_size(64)
fn clearGrid(@builtin(global_invocation_id) invocation: vec3<u32>) {
	if (invocation.x < params.counts.y) {
		clearGridNode(invocation.x);
	}
}

@compute @workgroup_size(64)
fn clearGridAtomic(@builtin(global_invocation_id) invocation: vec3<u32>) {
	let nodeIndex = invocation.x;
	if (nodeIndex >= params.counts.y) {
		return;
	}
	clearGridNode(nodeIndex);
	for (var field = 0u; field < ATOMIC_GRID_WORDS; field = field + 1u) {
		atomicStore(&atomicGrid[nodeIndex * ATOMIC_GRID_WORDS + field], 0);
		atomicStore(&atomicGridNext[nodeIndex * ATOMIC_GRID_WORDS + field], 0);
	}
}

fn insertParticleBucket(particleIndex: u32) {
	if (particleIndex >= params.counts.x) {
		return;
	}
	if (atomicLoad(&stateError[0]) != 0u) {
		return;
	}

	let particle = particlesIn[particleIndex];
	if (particleMaterialModel(particle) == MODEL_REMOVED) {
		return;
	}
	let gridPosition = particle.position / params.physical.x;
	if (!finiteVec2(gridPosition)) {
		atomicOr(&stateError[0], ERROR_STENCIL);
		return;
	}
	let base = vec2<i32>(floor(gridPosition - vec2<f32>(0.5, 0.5)));
	if (!stencilFitsHalo(base)) {
		atomicOr(&stateError[0], ERROR_STENCIL);
		return;
	}

	for (var oy = 0u; oy < 3u; oy = oy + 1u) {
		for (var ox = 0u; ox < 3u; ox = ox + 1u) {
			let node = base + vec2<i32>(i32(ox), i32(oy));
			let nodeIndex = gridIndex(node);
			if (nodeIndex >= params.counts.y) {
				atomicOr(&stateError[0], ERROR_STENCIL);
				return;
			}
			let pairIndex = particleIndex * 9u + oy * 3u + ox;
			let previousHead = atomicExchange(&bucketHeads[nodeIndex], i32(pairIndex));
			bucketNext[pairIndex] = previousHead;
		}
	}
}

@compute @workgroup_size(64)
fn buildBuckets(@builtin(global_invocation_id) invocation: vec3<u32>) {
	insertParticleBucket(invocation.x);
}

@compute @workgroup_size(64)
fn clearSurfaceOccupancy(@builtin(global_invocation_id) invocation: vec3<u32>) {
	let index = invocation.x;
	if (index >= params.counts.y) {
		return;
	}
	atomicStore(&bucketHeads[index], -1);
	surfaceFields[index] = vec2<f32>(0.0, 0.0);
}

@compute @workgroup_size(64)
fn gatherSurfaceOccupancy(@builtin(global_invocation_id) invocation: vec3<u32>) {
	let nodeIndex = invocation.x;
	if (
		nodeIndex >= params.counts.y ||
		atomicLoad(&stateError[0]) != 0u ||
		atomicLoad(&stateError[7]) != 0u
	) {
		return;
	}

	var waterArea = 0.0;
	var oilArea = 0.0;
	var entry = atomicLoad(&bucketHeads[nodeIndex]);
	var visited = 0u;

	loop {
		if (entry == -1) {
			break;
		}
		if (entry < -1 || visited >= params.counts.x) {
			atomicOr(&stateError[7], SURFACE_ERROR_BUCKET);
			return;
		}
		let pairIndex = u32(entry);
		if (pairIndex >= params.counts.z) {
			atomicOr(&stateError[7], SURFACE_ERROR_BUCKET);
			return;
		}
		let particleIndex = pairIndex / 9u;
		if (particleIndex >= params.counts.x) {
			atomicOr(&stateError[7], SURFACE_ERROR_BUCKET);
			return;
		}

		let supportIndex = pairIndex % 9u;
		let ox = supportIndex % 3u;
		let oy = supportIndex / 3u;
		let particle = particlesIn[particleIndex];
		let model = particleMaterialModel(particle);
		if (
			model == MODEL_WATER ||
			model == MODEL_OIL
		) {
			let gridPosition = particle.position / params.physical.x;
			if (!finiteVec2(gridPosition)) {
				atomicOr(&stateError[7], SURFACE_ERROR_PARTICLE_AREA);
				return;
			}
			let base = vec2<i32>(floor(gridPosition - vec2<f32>(0.5, 0.5)));
			let fraction = gridPosition - vec2<f32>(base);
			let weightsX = quadraticWeights(fraction.x);
			let weightsY = quadraticWeights(fraction.y);
			let weight = weightsX[ox] * weightsY[oy];
			let supportNode = base + vec2<i32>(i32(ox), i32(oy));
			if (!stencilFitsHalo(base) || gridIndex(supportNode) != nodeIndex) {
				atomicOr(&stateError[7], SURFACE_ERROR_BUCKET);
				return;
			}

			let determinant = determinant2x2(particle.f);
			let referenceVolume = particleReferenceVolume(particle);
			let currentArea = referenceVolume * determinant;
			let displayArea = currentArea * 2.0;
			let normalizedArea = displayArea * weight /
				(params.physical.x * params.physical.x);
			if (
				!finiteFloat(determinant) ||
				determinant <= 0.0 ||
				!finiteFloat(referenceVolume) ||
				referenceVolume <= 0.0 ||
				!finiteFloat(currentArea) ||
				currentArea <= 0.0 ||
				!finiteFloat(weight) ||
				weight < 0.0 ||
				!finiteFloat(normalizedArea) ||
				normalizedArea < 0.0
			) {
				atomicOr(&stateError[7], SURFACE_ERROR_PARTICLE_AREA);
				return;
			}

			if (model == MODEL_WATER) {
				waterArea = waterArea + normalizedArea;
			} else {
				oilArea = oilArea + normalizedArea;
			}
			if (!finiteFloat(waterArea) || !finiteFloat(oilArea)) {
				atomicOr(&stateError[7], SURFACE_ERROR_ACCUMULATION);
				return;
			}
		}

		entry = bucketNext[pairIndex];
		visited = visited + 1u;
	}

	surfaceFields[nodeIndex] = vec2<f32>(waterArea, oilArea);
}

fn prepareParticle(particleIndex: u32) {
	if (particleIndex >= params.counts.x) {
		return;
	}
	if (atomicLoad(&stateError[0]) != 0u) {
		return;
	}
	prepareParticleState(particlesIn[particleIndex], particleIndex);
}

fn prepareParticleState(particle: Particle, particleIndex: u32) {
	let model = particleMaterialModel(particle);
	if (model == MODEL_REMOVED) {
		preparedAffines[particleIndex] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
		return;
	}
	let material = particleMaterialParameters(particle);
	let referenceVolume = particleReferenceVolume(particle);

		let determinant = determinant2x2(particle.f);
		if (
			!finiteFloat(determinant) ||
			determinant <= 0.0 ||
			!finiteFloat(referenceVolume) ||
			referenceVolume <= 0.0
		) {
			atomicOr(&stateError[0], ERROR_DEFORMATION);
			return;
		}
		var stressTimesFt = vec4<f32>(0.0, 0.0, 0.0, 0.0);
		if (model == MODEL_NEO_HOOKEAN) {
			if (
				!finiteFloat(particle.damage) ||
				particle.damage < 0.0 ||
				particle.damage > 1.0
			) {
				atomicMin(&stateError[1], particleIndex);
				atomicOr(&stateError[0], ERROR_P2G | ERROR_P2G_INVALID_MATERIAL);
				return;
			}
			let inverseTranspose =
				vec4<f32>(particle.f.w, -particle.f.z, -particle.f.y, particle.f.x) /
				determinant;
			let pressure = material.x * log(determinant);
			let firstPiola =
				material.y * (particle.f - inverseTranspose) +
				pressure * inverseTranspose;
			stressTimesFt = vec4<f32>(
				firstPiola.x * particle.f.x + firstPiola.y * particle.f.y,
				firstPiola.x * particle.f.z + firstPiola.y * particle.f.w,
				firstPiola.z * particle.f.x + firstPiola.w * particle.f.y,
				firstPiola.z * particle.f.z + firstPiola.w * particle.f.w,
			);
			stressTimesFt =
				stressTimesFt * (1.0 - clamp(particle.damage, 0.0, 1.0));
		} else if (model == MODEL_SNOW) {
			if (
				!finiteFloat(particle.plasticVolume) ||
				particle.plasticVolume < SNOW_MIN_PLASTIC_VOLUME ||
				particle.plasticVolume > SNOW_MAX_PLASTIC_VOLUME
			) {
				atomicMin(&stateError[1], particleIndex);
				atomicOr(&stateError[0], ERROR_P2G | ERROR_P2G_INVALID_MATERIAL);
				return;
			}
			let decomposition = decompose2x2(particle.f);
			if (
				!finiteVec2(decomposition.sigma) ||
				any(decomposition.sigma <= vec2<f32>(0.0))
			) {
				atomicMin(&stateError[1], particleIndex);
				atomicOr(&stateError[0], ERROR_P2G | ERROR_P2G_INVALID_MATERIAL);
				return;
			}
			let rotation = polarRotation(decomposition);
			let hardeningExponent = clamp(
				SNOW_HARDENING * (1.0 - particle.plasticVolume),
				-SNOW_MAX_HARDENING_EXPONENT,
				SNOW_MAX_HARDENING_EXPONENT,
			);
			let hardening = exp(hardeningExponent);
			let mu = material.y * hardening;
			let lambda = material.x * hardening;
			let difference = particle.f - rotation;
			let shear = 2.0 * mu;
			let volumetric = lambda * determinant * (determinant - 1.0);
			stressTimesFt = vec4<f32>(
				shear * (difference.x * particle.f.x + difference.y * particle.f.y) +
					volumetric,
				shear * (difference.x * particle.f.z + difference.y * particle.f.w),
				shear * (difference.z * particle.f.x + difference.w * particle.f.y),
				shear * (difference.z * particle.f.z + difference.w * particle.f.w) +
					volumetric,
			);
		} else if (
			model == MODEL_WATER ||
			model == MODEL_OIL
		) {
			if (
				!finiteFloat(material.z) ||
				material.z <= 0.0 ||
				!finiteFloat(material.x) ||
				material.x <= 0.0 ||
				!finiteFloat(material.w) ||
//#if MULTI_LIQUID
				material.w < 0.0 ||
				!finiteFloat(material.y) ||
				material.y < 0.0
//#else
				material.w < 0.0
//#endif
			) {
				atomicMin(&stateError[1], particleIndex);
				atomicOr(&stateError[0], ERROR_P2G | ERROR_P2G_INVALID_MATERIAL);
				return;
			}
			if (material.w > 0.0) {
				let pressure =
					material.x * (pow(1.0 / determinant, material.w) - 1.0);
				let stress = -determinant * pressure;
				stressTimesFt = vec4<f32>(stress, 0.0, 0.0, stress);
			} else {
				let pressure = material.x * min(determinant - 1.0, 0.0);
				stressTimesFt = vec4<f32>(pressure, 0.0, 0.0, pressure);
			}
//#if MULTI_LIQUID
			// Liquids keep their Newtonian viscosity in the shear slot of the material table.
			// Kirchhoff form of the deviatoric stress mu (C + Cᵀ - tr(C) I); inviscid liquids skip it.
			if (material.y > 0.0) {
				let viscous = determinant * material.y;
				let shear = viscous * (particle.c.y + particle.c.z);
				let normal = viscous * (particle.c.x - particle.c.w);
				stressTimesFt = stressTimesFt + vec4<f32>(normal, shear, shear, -normal);
			}
//#endif
		} else if (model == MODEL_POWDER) {
			if (
				!finiteFloat(material.x) ||
				!finiteFloat(material.y) ||
				material.y <= 0.0 ||
				!finiteFloat(material.w) ||
				material.w < 0.0
			) {
				atomicMin(&stateError[1], particleIndex);
				atomicOr(&stateError[0], ERROR_P2G | ERROR_P2G_INVALID_MATERIAL);
				return;
			}
			stressTimesFt = granularStressTimesFt(
				particle.f,
				material.x,
				material.y,
				material.w,
			);
		} else {
			atomicMin(&stateError[1], particleIndex);
			atomicOr(&stateError[0], ERROR_P2G | ERROR_P2G_INVALID_MATERIAL);
			return;
		}
		var particleMass = params.physical.y;
		if (
			model == MODEL_WATER ||
			model == MODEL_OIL
		) {
			particleMass = material.z * referenceVolume;
		}
		let particleStressScale =
			-params.physical.w * referenceVolume * params.material.w;
		let affine =
			particleMass * particle.c +
			particleStressScale * stressTimesFt;
	if (!finiteVec4(stressTimesFt) || !finiteVec4(affine)) {
		atomicMin(&stateError[1], particleIndex);
		atomicOr(&stateError[0], ERROR_P2G | ERROR_P2G_NONFINITE_PARTICLE);
		return;
	}
	preparedAffines[particleIndex] = affine;
}

@compute @workgroup_size(64)
fn prepareAndBuildBuckets(@builtin(global_invocation_id) invocation: vec3<u32>) {
	prepareParticle(invocation.x);
	insertParticleBucket(invocation.x);
}

fn addFixedPoint(index: u32, value: f32) {
	let scaled = round(value * FIXED_POINT_SCALE);
	if (!finiteFloat(scaled) || abs(scaled) > 2147483520.0) {
		atomicOr(&stateError[0], ERROR_FIXED_POINT_RANGE);
		return;
	}
	let increment = i32(scaled);
	let preceding = atomicAdd(&atomicGrid[index], increment);
	if (
		(increment > 0 && preceding > 2147483647 - increment) ||
		(increment < 0 && preceding < (-2147483647 - 1) - increment)
	) {
		atomicOr(&stateError[0], ERROR_FIXED_POINT_RANGE);
	}
}

@compute @workgroup_size(64)
fn prepareAndScatterParticles(@builtin(global_invocation_id) invocation: vec3<u32>) {
	let particleIndex = invocation.x;
	prepareParticle(particleIndex);
	if (particleIndex >= params.counts.x || atomicLoad(&stateError[0]) != 0u) {
		return;
	}
	scatterParticleState(particlesIn[particleIndex], particleIndex);
}

fn scatterParticleState(particle: Particle, particleIndex: u32) {
	let model = particleMaterialModel(particle);
	if (model == MODEL_REMOVED) {
		return;
	}
	let material = particleMaterialParameters(particle);
	let referenceVolume = particleReferenceVolume(particle);
	let gridPosition = particle.position / params.physical.x;
	if (!finiteVec2(gridPosition)) {
		atomicOr(&stateError[0], ERROR_STENCIL);
		return;
	}
	let base = vec2<i32>(floor(gridPosition - vec2<f32>(0.5)));
	if (!stencilFitsHalo(base)) {
		atomicOr(&stateError[0], ERROR_STENCIL);
		return;
	}
	let fraction = gridPosition - vec2<f32>(base);
	let weightsX = quadraticWeights(fraction.x);
	let weightsY = quadraticWeights(fraction.y);
	let affine = preparedAffines[particleIndex];
	let isLiquid = model == MODEL_WATER || model == MODEL_OIL;
	let mass = select(
		params.physical.y,
		material.z * referenceVolume,
		isLiquid,
	);
	let volume = referenceVolume * determinant2x2(particle.f);
	for (var oy = 0u; oy < 3u; oy = oy + 1u) {
		for (var ox = 0u; ox < 3u; ox = ox + 1u) {
			let weight = weightsX[ox] * weightsY[oy];
			let dpos = (vec2<f32>(f32(ox), f32(oy)) - fraction) * params.physical.x;
			let momentum = vec2<f32>(
				mass * particle.velocity.x + affine.x * dpos.x + affine.y * dpos.y,
				mass * particle.velocity.y + affine.z * dpos.x + affine.w * dpos.y,
			);
			if (!finiteFloat(weight) || weight < 0.0 || !finiteVec2(momentum)) {
				atomicMin(&stateError[1], particleIndex);
				atomicOr(&stateError[0], ERROR_P2G | ERROR_P2G_NONFINITE_PARTICLE);
				return;
			}
			let node = gridIndex(base + vec2<i32>(i32(ox), i32(oy)));
			var field = node * ATOMIC_GRID_WORDS;
			if (model == MODEL_WATER) {
				field = field + 3u;
			} else if (model == MODEL_OIL) {
				field = field + 7u;
			}
			addFixedPoint(field, weight * mass / params.physical.y);
			addFixedPoint(field + 1u, weight * momentum.x / params.physical.y);
			addFixedPoint(field + 2u, weight * momentum.y / params.physical.y);
			if (isLiquid) {
				addFixedPoint(field + 3u, weight * volume / params.physical.z);
//#if MULTI_LIQUID
				if (params.liquidSeparation.y > 0.5) {
					addFixedPoint(
						node * ATOMIC_GRID_WORDS + select(11u, 12u, model == MODEL_OIL),
						weight * referenceVolume / params.physical.z,
					);
				}
//#endif
			}
		}
	}
}

@compute @workgroup_size(64)
fn gatherAtomicGrid(@builtin(global_invocation_id) invocation: vec3<u32>) {
	let nodeIndex = invocation.x;
	if (nodeIndex >= params.counts.y) {
		return;
	}
	clearGridNode(nodeIndex);
//#if MULTI_LIQUID
	var values: array<f32, 13>;
//#else
	var values: array<f32, 11>;
//#endif
	for (var field = 0u; field < ATOMIC_GRID_WORDS; field = field + 1u) {
		let index = nodeIndex * ATOMIC_GRID_WORDS + field;
		let value = atomicLoad(&atomicGrid[index]);
		atomicStore(&atomicGrid[index], 0);
		values[field] = f32(value) / FIXED_POINT_SCALE;
	}
	if (atomicLoad(&stateError[0]) != 0u) {
		return;
	}
//#if MULTI_LIQUID
	gridNodes[nodeIndex].waterReferenceVolume = values[11] * params.physical.z;
	gridNodes[nodeIndex].oilReferenceVolume = values[12] * params.physical.z;
//#endif
	gridNodes[nodeIndex].mass = values[0] * params.physical.y;
	gridNodes[nodeIndex].momentum = vec2<f32>(values[1], values[2]) * params.physical.y;
	gridNodes[nodeIndex].waterMass = values[3] * params.physical.y;
	gridNodes[nodeIndex].waterMomentum = vec2<f32>(values[4], values[5]) * params.physical.y;
	gridNodes[nodeIndex].waterVolume = values[6] * params.physical.z;
	gridNodes[nodeIndex].oilMass = values[7] * params.physical.y;
	gridNodes[nodeIndex].oilMomentum = vec2<f32>(values[8], values[9]) * params.physical.y;
	gridNodes[nodeIndex].oilVolume = values[10] * params.physical.z;
}

@compute @workgroup_size(64)
fn p2g(@builtin(global_invocation_id) invocation: vec3<u32>) {
	let nodeIndex = invocation.x;
	if (nodeIndex >= params.counts.y) {
		return;
	}
	let firstEntry = atomicLoad(&bucketHeads[nodeIndex]);
	// This node owns its list; recycle its head after insertion has finished.
	clearGridNode(nodeIndex);
	if (atomicLoad(&stateError[0]) != 0u) {
		return;
	}

	var solidMass = 0.0;
	var solidMomentum = vec2<f32>(0.0, 0.0);
	var waterMass = 0.0;
	var waterMomentum = vec2<f32>(0.0, 0.0);
	var waterVolume = 0.0;
	var oilMass = 0.0;
	var oilMomentum = vec2<f32>(0.0, 0.0);
	var oilVolume = 0.0;
	var entry = firstEntry;
	var visited = 0u;

	loop {
		if (entry == -1) {
			break;
		}
		if (entry < -1 || visited >= params.counts.x) {
			atomicOr(&stateError[0], ERROR_STENCIL);
			return;
		}
		let pairIndex = u32(entry);
		if (pairIndex >= params.counts.z) {
			atomicOr(&stateError[0], ERROR_STENCIL);
			return;
		}
		let particleIndex = pairIndex / 9u;
		if (particleIndex >= params.counts.x) {
			atomicOr(&stateError[0], ERROR_STENCIL);
			return;
		}

		let supportIndex = pairIndex % 9u;
		let ox = supportIndex % 3u;
		let oy = supportIndex / 3u;
		let particle = particlesIn[particleIndex];
		let gridPosition = particle.position / params.physical.x;
		if (!finiteVec2(gridPosition)) {
			atomicOr(&stateError[0], ERROR_STENCIL);
			return;
		}
		let base = vec2<i32>(floor(gridPosition - vec2<f32>(0.5, 0.5)));
		let fraction = gridPosition - vec2<f32>(base);
		let weightsX = quadraticWeights(fraction.x);
		let weightsY = quadraticWeights(fraction.y);
		let weight = weightsX[ox] * weightsY[oy];
		let supportNode = base + vec2<i32>(i32(ox), i32(oy));
		if (!stencilFitsHalo(base) || gridIndex(supportNode) != nodeIndex) {
			atomicOr(&stateError[0], ERROR_STENCIL);
			return;
		}
		let model = particleMaterialModel(particle);
		let material = particleMaterialParameters(particle);
		let referenceVolume = particleReferenceVolume(particle);
		var particleMass = params.physical.y;
		if (
			model == MODEL_WATER ||
			model == MODEL_OIL
		) {
			particleMass = material.z * referenceVolume;
		}
		let affine = preparedAffines[particleIndex];
		let dpos =
			(vec2<f32>(f32(ox), f32(oy)) - fraction) * params.physical.x;
		let particleMomentum = vec2<f32>(
			particleMass * particle.velocity.x +
				affine.x * dpos.x +
				affine.y * dpos.y,
			particleMass * particle.velocity.y +
				affine.z * dpos.x +
				affine.w * dpos.y,
		);
		if (
			!finiteFloat(weight) ||
			weight < 0.0 ||
			!finiteVec4(affine) ||
			!finiteVec2(dpos) ||
			!finiteVec2(particleMomentum)
		) {
			atomicMin(&stateError[1], particleIndex);
			atomicOr(&stateError[0], ERROR_P2G | ERROR_P2G_NONFINITE_PARTICLE);
			return;
		}

		let weightedMass = weight * particleMass;
		let weightedMomentum = weight * particleMomentum;
		if (model == MODEL_WATER) {
			let determinant = determinant2x2(particle.f);
			waterMass = waterMass + weightedMass;
			waterMomentum = waterMomentum + weightedMomentum;
			waterVolume = waterVolume + weight * referenceVolume * determinant;
		} else if (model == MODEL_OIL) {
			let determinant = determinant2x2(particle.f);
			oilMass = oilMass + weightedMass;
			oilMomentum = oilMomentum + weightedMomentum;
			oilVolume = oilVolume + weight * referenceVolume * determinant;
		} else {
			solidMass = solidMass + weightedMass;
			solidMomentum = solidMomentum + weightedMomentum;
		}
		if (
			!finiteFloat(solidMass) ||
			!finiteVec2(solidMomentum) ||
			!finiteFloat(waterMass) ||
			!finiteVec2(waterMomentum) ||
			!finiteFloat(waterVolume) ||
			!finiteFloat(oilMass) ||
			!finiteVec2(oilMomentum) ||
			!finiteFloat(oilVolume)
		) {
			atomicMin(&stateError[1], particleIndex);
			atomicOr(&stateError[0], ERROR_P2G | ERROR_P2G_NONFINITE_ACCUMULATION);
			return;
		}
		entry = bucketNext[pairIndex];
		visited = visited + 1u;
	}

	if (!finiteFloat(solidMass) || !finiteVec2(solidMomentum)) {
		atomicOr(&stateError[0], ERROR_P2G | ERROR_P2G_NONFINITE_NODE);
		return;
	}
	gridNodes[nodeIndex].mass = solidMass;
	gridNodes[nodeIndex].momentum = solidMomentum;
	gridNodes[nodeIndex].velocity = vec2<f32>(0.0, 0.0);
	gridNodes[nodeIndex].waterMass = waterMass;
	gridNodes[nodeIndex].waterMomentum = waterMomentum;
	gridNodes[nodeIndex].waterVolume = waterVolume;
	gridNodes[nodeIndex].oilMass = oilMass;
	gridNodes[nodeIndex].oilMomentum = oilMomentum;
	gridNodes[nodeIndex].oilVolume = oilVolume;
}

@compute @workgroup_size(64)
fn buildTriangleFieldCandidates(@builtin(global_invocation_id) invocation: vec3<u32>) {
	let outputIndex = invocation.x;
	let tileColumns =
		(params.grid.z + TRIANGLE_FIELD_CANDIDATE_TILE_SIZE - 1u) /
		TRIANGLE_FIELD_CANDIDATE_TILE_SIZE;
	let tileRows =
		(params.grid.w + TRIANGLE_FIELD_CANDIDATE_TILE_SIZE - 1u) /
		TRIANGLE_FIELD_CANDIDATE_TILE_SIZE;
	let candidateBodyCount = min(
		params.counts.w,
		TRIANGLE_FIELD_CANDIDATE_BODY_LIMIT,
	);
	let candidateWordsPerTile =
		(candidateBodyCount + TRIANGLE_FIELD_CANDIDATE_BODY_WORD_BITS - 1u) /
		TRIANGLE_FIELD_CANDIDATE_BODY_WORD_BITS;
	let candidateWordCount =
		tileColumns * tileRows * candidateWordsPerTile;
	if (outputIndex >= candidateWordCount) {
		return;
	}

	let tileIndex = outputIndex / candidateWordsPerTile;
	let bodyWord = outputIndex % candidateWordsPerTile;
	let tileColumn = tileIndex % tileColumns;
	let tileRow = tileIndex / tileColumns;
	let tileStorageMinimum = vec2<u32>(
		tileColumn * TRIANGLE_FIELD_CANDIDATE_TILE_SIZE,
		tileRow * TRIANGLE_FIELD_CANDIDATE_TILE_SIZE,
	);
	let tileStorageMaximum =
		min(
			tileStorageMinimum + vec2<u32>(TRIANGLE_FIELD_CANDIDATE_TILE_SIZE),
			params.grid.zw,
		) - vec2<u32>(1u);
	let tileNodeMinimum = vec2<i32>(tileStorageMinimum) - vec2<i32>(1);
	let tileNodeMaximum = vec2<i32>(tileStorageMaximum) - vec2<i32>(1);
	let tileMinimum =
		vec2<f32>(tileNodeMinimum) * params.physical.x;
	let tileMaximum =
		vec2<f32>(tileNodeMaximum) * params.physical.x;
	var candidateWord = 0u;

	if (params.counts.w <= TRIANGLE_FIELD_CANDIDATE_BODY_LIMIT) {
		for (
			var bodyLane = 0u;
			bodyLane < TRIANGLE_FIELD_CANDIDATE_BODY_WORD_BITS;
			bodyLane += 1u
		) {
			let bodyIndex =
				bodyWord * TRIANGLE_FIELD_CANDIDATE_BODY_WORD_BITS + bodyLane;
			if (bodyIndex >= candidateBodyCount) {
				break;
			}

			let bodyStart = bondedBodyStarts[bodyIndex];
			if (bodyStart + 2u >= params.counts.x) {
				candidateWord |= 1u << bodyLane;
				continue;
			}

			let first = particlesIn[bodyStart].position;
			let second = particlesIn[bodyStart + 1u].position;
			let third = particlesIn[bodyStart + 2u].position;
			if (!finiteVec2(first) || !finiteVec2(second) || !finiteVec2(third)) {
				candidateWord |= 1u << bodyLane;
				continue;
			}

			let minimum = min(first, min(second, third));
			let maximum = max(first, max(second, third));
			// The tile interval encloses every node point, so its AABB distance is conservative.
			let outside = max(
				max(minimum - tileMaximum, vec2<f32>(0.0)),
				tileMinimum - maximum,
			);
			if (dot(outside, outside) <= params.bonding.z * params.bonding.z) {
				candidateWord |= 1u << bodyLane;
			}
		}
	}

	// One invocation owns each tile/body-word entry, so every consumed word is fully overwritten.
	triangleFieldCandidates[outputIndex] = candidateWord;
}

@compute @workgroup_size(64)
fn buildTriangleField(
	@builtin(global_invocation_id) invocation: vec3<u32>,
	@builtin(local_invocation_index) localIndex: u32,
) {
	let index = invocation.x;
	let fieldActive =
		index < params.counts.y && atomicLoad(&stateError[0]) == 0u;
	let nodeStorage = vec2<u32>(index % params.grid.z, index / params.grid.z);
	let nodeCoordinate = vec2<i32>(i32(nodeStorage.x) - 1, i32(nodeStorage.y) - 1);
	let point = vec2<f32>(nodeCoordinate) * params.physical.x;
	var bestDistance = params.bonding.z;
	var bestBodyStartPlusOne = 0u;
	var bestNormal = vec2<f32>(0.0, 0.0);
	var bestBarycentric = vec2<f32>(0.0, 0.0);
	var failed = false;
	let candidateTileColumns =
		(params.grid.z + TRIANGLE_FIELD_CANDIDATE_TILE_SIZE - 1u) /
		TRIANGLE_FIELD_CANDIDATE_TILE_SIZE;
	let candidateTileIndex =
		(nodeStorage.y / TRIANGLE_FIELD_CANDIDATE_TILE_SIZE) * candidateTileColumns +
		nodeStorage.x / TRIANGLE_FIELD_CANDIDATE_TILE_SIZE;

	// Stage each chunk once per workgroup; candidate words retain ascending body order.
	for (var bodyChunkStart = 0u; bodyChunkStart < params.counts.w; bodyChunkStart += 64u) {
		let cachedBodyIndex = bodyChunkStart + localIndex;
		if (cachedBodyIndex < params.counts.w) {
			let bodyStart = bondedBodyStarts[cachedBodyIndex];
			if (bodyStart + 2u >= params.counts.x) {
				triangleFieldBodyCache[localIndex] = TriangleFieldBody(
					vec2<f32>(0.0),
					vec2<f32>(0.0),
					vec2<f32>(0.0),
					vec2<f32>(0.0),
					vec2<f32>(0.0),
					bodyStart,
					0u,
				);
			} else {
				let first = particlesIn[bodyStart].position;
				let second = particlesIn[bodyStart + 1u].position;
				let third = particlesIn[bodyStart + 2u].position;
				triangleFieldBodyCache[localIndex] = TriangleFieldBody(
					first,
					second,
					third,
					min(first, min(second, third)),
					max(first, max(second, third)),
					bodyStart,
					1u,
				);
			}
		}

		workgroupBarrier();
		if (fieldActive && !failed) {
			var candidateWord0 = 0xffffffffu;
			var candidateWord1 = 0xffffffffu;
			if (params.counts.w <= TRIANGLE_FIELD_CANDIDATE_BODY_LIMIT) {
				let candidateWordsPerTile =
					(params.counts.w + TRIANGLE_FIELD_CANDIDATE_BODY_WORD_BITS - 1u) /
					TRIANGLE_FIELD_CANDIDATE_BODY_WORD_BITS;
				let candidateWordIndex =
					candidateTileIndex * candidateWordsPerTile +
					bodyChunkStart / TRIANGLE_FIELD_CANDIDATE_BODY_WORD_BITS;
				candidateWord0 = triangleFieldCandidates[candidateWordIndex];
				candidateWord1 = 0u;
				if (bodyChunkStart + TRIANGLE_FIELD_CANDIDATE_BODY_WORD_BITS < params.counts.w) {
					candidateWord1 = triangleFieldCandidates[candidateWordIndex + 1u];
				}
			}

			for (
				var candidateWordOffset = 0u;
				candidateWordOffset < 2u && !failed;
				candidateWordOffset += 1u
			) {
				var candidateWord = select(
					candidateWord0,
					candidateWord1,
					candidateWordOffset == 1u,
				);
				while (candidateWord != 0u && !failed) {
					let bodyOffset =
						candidateWordOffset * TRIANGLE_FIELD_CANDIDATE_BODY_WORD_BITS +
						countTrailingZeros(candidateWord);
					candidateWord = candidateWord & (candidateWord - 1u);
					let bodyIndex = bodyChunkStart + bodyOffset;
					if (bodyIndex >= params.counts.w) {
						break;
					}

					let body = triangleFieldBodyCache[bodyOffset];
					if (body.valid == 0u) {
						atomicOr(&stateError[0], ERROR_TRIANGLE_BOND);
						failed = true;
						break;
					}
					let outside = max(
						max(body.minimum - point, vec2<f32>(0.0)),
						point - body.maximum,
					);
					if (dot(outside, outside) > params.bonding.z * params.bonding.z) {
						continue;
					}

					let sample = triangleDistanceSample(
						point,
						body.first,
						body.second,
						body.third,
					);
					if (sample.valid == 0u) {
						atomicMin(&stateError[1], body.bodyStart);
						atomicOr(&stateError[0], ERROR_TRIANGLE_CONTACT);
						failed = true;
						break;
					}
					if (sample.signedDistance < bestDistance) {
						bestDistance = sample.signedDistance;
						bestBodyStartPlusOne = body.bodyStart + 1u;
						bestNormal = sample.normal;
						bestBarycentric = sample.barycentric;
					}
				}
			}
		}
		workgroupBarrier();
	}

	if (fieldActive && !failed) {
		triangleFieldNodes[index].signedDistance = bestDistance;
		triangleFieldNodes[index].bodyStartPlusOne = bestBodyStartPlusOne;
		triangleFieldNodes[index].normal = bestNormal;
		triangleFieldNodes[index].barycentric = bestBarycentric;
		triangleFieldNodes[index].impulse = vec2<f32>(0.0, 0.0);
	}
}

fn applyWallCushion(velocity: f32, coordinate: i32, extent: i32) -> f32 {
	let cushionCells = min(params.wall.y, f32(extent) / 4.0);
	let wallDistance = select(f32(extent - coordinate), f32(coordinate), velocity < 0.0);
	return velocity * clamp(wallDistance / cushionCells, 0.0, 1.0);
}

fn applyWallTangentialFriction(
	velocity: f32,
	coordinate: i32,
	extent: i32,
	friction: f32,
) -> f32 {
	if (friction <= 0.0) {
		return velocity;
	}
	let wallDistance = max(0.0, min(f32(coordinate), f32(extent - coordinate)));
	let cushionCells = min(params.wall.y, f32(extent) / 4.0);
	let wallInfluence = 1.0 - clamp(wallDistance / cushionCells, 0.0, 1.0);
	return velocity * (1.0 - friction * wallInfluence);
}

fn integrateDeformation(
	deformation: vec4<f32>,
	velocityGradient: vec4<f32>,
	dt: f32,
	substeps: u32,
) -> vec4<f32> {
	let substepDt = dt / f32(substeps);
	let update = vec4<f32>(
		1.0 + substepDt * velocityGradient.x,
		substepDt * velocityGradient.y,
		substepDt * velocityGradient.z,
		1.0 + substepDt * velocityGradient.w,
	);
	var result = deformation;
	for (var step = 0u; step < substeps; step += 1u) {
		// Preserve low-order terms in each matrix dot product near singularity.
		result = vec4<f32>(
			fma(update.x, result.x, update.y * result.z),
			fma(update.x, result.y, update.y * result.w),
			fma(update.z, result.x, update.w * result.z),
			fma(update.z, result.y, update.w * result.w),
		);
	}
	return result;
}

struct GridUpdateInput {
	valid: bool,
	nodeCoordinate: vec2<i32>,
	solidVelocity: vec2<f32>,
	waterVelocity: vec2<f32>,
	oilVelocity: vec2<f32>,
	waterMass: f32,
	waterVolume: f32,
	oilMass: f32,
	oilVolume: f32,
	needsPhaseContact: bool,
}

// Reads this node only; callers supply neighbour phase-volume gradients when needed.
fn beginGridUpdate(index: u32) -> GridUpdateInput {
	var result: GridUpdateInput;
	result.valid = false;
	let nodeStorage = vec2<u32>(index % params.grid.z, index / params.grid.z);
	let nodeCoordinate = vec2<i32>(i32(nodeStorage.x) - 1, i32(nodeStorage.y) - 1);
	var solidMass = gridNodes[index].mass;
	var solidMomentum = gridNodes[index].momentum;
	var waterMass = gridNodes[index].waterMass;
	var waterMomentum = gridNodes[index].waterMomentum;
	var waterVolume = gridNodes[index].waterVolume;
	var oilMass = gridNodes[index].oilMass;
	var oilMomentum = gridNodes[index].oilMomentum;
	var oilVolume = gridNodes[index].oilVolume;
	if (
		!finiteFloat(solidMass) ||
		solidMass < 0.0 ||
		!finiteVec2(solidMomentum) ||
		!finiteFloat(waterMass) ||
		waterMass < 0.0 ||
		!finiteVec2(waterMomentum) ||
		!finiteFloat(waterVolume) ||
		waterVolume < 0.0 ||
		!finiteFloat(oilMass) ||
		oilMass < 0.0 ||
		!finiteVec2(oilMomentum) ||
		!finiteFloat(oilVolume) ||
		oilVolume < 0.0
	) {
		atomicOr(&stateError[0], ERROR_GRID);
		return result;
	}

	result.solidVelocity = finishGridVelocity(solidMass, solidMomentum, nodeCoordinate);
	result.waterVelocity = finishGridVelocity(waterMass, waterMomentum, nodeCoordinate);
	result.oilVelocity = finishGridVelocity(oilMass, oilMomentum, nodeCoordinate);
	result.nodeCoordinate = nodeCoordinate;
	result.waterMass = waterMass;
	result.waterVolume = waterVolume;
	result.oilMass = oilMass;
	result.oilVolume = oilVolume;
	result.needsPhaseContact =
		nodeCoordinate.x >= 0 &&
		nodeCoordinate.y >= 0 &&
		nodeCoordinate.x <= i32(params.grid.x) &&
		nodeCoordinate.y <= i32(params.grid.y) &&
		waterMass > 0.0 &&
		oilMass > 0.0 &&
		waterVolume > 0.0 &&
		oilVolume > 0.0;
	result.valid = true;
	return result;
}

fn finishGridUpdate(
	index: u32,
	input: GridUpdateInput,
	waterGradient: vec2<f32>,
	oilGradient: vec2<f32>,
) {
	let nodeCoordinate = input.nodeCoordinate;
	var solidVelocity = input.solidVelocity;
	var waterVelocity = input.waterVelocity;
	var oilVelocity = input.oilVelocity;
	let waterMass = input.waterMass;
	let waterVolume = input.waterVolume;
	let oilMass = input.oilMass;
	let oilVolume = input.oilVolume;
	if (input.needsPhaseContact) {
		let separation = oilGradient - waterGradient;
		let separationLength = length(separation);
		if (finiteFloat(separationLength) && separationLength > 1e-8) {
			var normal = separation / separationLength;
			let waterDensity = waterMass / waterVolume;
			let oilDensity = oilMass / oilVolume;
			let densityScale = max(waterDensity, oilDensity);
			let densityContrast = (oilDensity - waterDensity) / densityScale;
			let gravity = params.gravityAndDomain.xy;
			let gravityMagnitude = length(gravity);
			var gravityAlignment = 0.0;
			if (
				!finiteFloat(waterDensity) ||
				waterDensity <= 0.0 ||
				!finiteFloat(oilDensity) ||
				oilDensity <= 0.0 ||
				!finiteFloat(densityContrast) ||
				!finiteFloat(gravityMagnitude)
			) {
				atomicOr(&stateError[0], ERROR_GRID);
				return;
			}
			if (gravityMagnitude > 0.0) {
				gravityAlignment = dot(normal, gravity) / gravityMagnitude;
			}
			if (!finiteFloat(gravityAlignment)) {
				atomicOr(&stateError[0], ERROR_GRID);
				return;
			}
//#if MULTI_LIQUID
			// Filled-node contact (liquidSeparation.w > 0) tells a resolved interface from a
			// dispersed mixture by how strongly the two phase volumes oppose each other here.
			let contactFill = params.liquidSeparation.w;
			let resolvedInterface =
				contactFill > 0.0 &&
				separationLength >=
					LIQUID_CONTACT_RESOLVED_GRADIENT * (waterVolume + oilVolume);
			// The legacy contact, and a dispersed mixture, let an unstably ordered pair pass
			// through each other. A resolved interface keeps its normal instead, so heavy liquid
			// above light liquid has to overturn by flowing.
			if (
				!resolvedInterface &&
				densityContrast * gravityAlignment < -LIQUID_STABLE_ORDER_EPSILON
			) {
//#else
			if (densityContrast * gravityAlignment < -LIQUID_STABLE_ORDER_EPSILON) {
//#endif
				normal = -normal;
			}
//#if MULTI_LIQUID
			var demixing = false;
			if (contactFill > 0.0 && !resolvedInterface) {
				// No interface to speak of: separate along gravity, light phase upward.
				demixing =
					gravityMagnitude > 0.0 &&
					abs(densityContrast) > LIQUID_STABLE_ORDER_EPSILON;
				if (demixing) {
					normal = sign(densityContrast) * gravity / gravityMagnitude;
				}
			}
//#endif
			let relativeNormalVelocity = dot(oilVelocity - waterVelocity, normal);
			let overlapFraction = clamp(
				2.0 * min(waterVolume, oilVolume) / (waterVolume + oilVolume),
				0.0,
				1.0,
			);
//#if MULTI_LIQUID
			var minimumSeparationVelocity = max(
//#else
			let minimumSeparationVelocity = max(
//#endif
				LIQUID_CONTACT_SEPARATION_FRACTION *
					overlapFraction *
					params.physical.x /
					LIQUID_CONTACT_RELAXATION_SECONDS,
				max(-relativeNormalVelocity, 0.0) *
					LIQUID_CONTACT_APPROACH_SPEED_MULTIPLIER,
			);
//#if MULTI_LIQUID
			// Experimental filled-node contact. Kernel supports of two layers overlap even when
			// the liquids only touch, so the legacy target above keeps pushing resting layers
			// apart. On a resolved interface the phases are in contact only where the node is
			// full of liquid; contact then stops the approach without rebound, and only liquid
			// beyond a full node (interpenetration) is driven apart. In a dispersed mixture the
			// phases separate along gravity at a speed set by their density contrast.
			if (contactFill > 0.0) {
				let nodeFill =
					(waterVolume + oilVolume) /
					(params.physical.x * params.physical.x *
						nodeSupportFraction(nodeCoordinate.x, i32(params.grid.x)) *
						nodeSupportFraction(nodeCoordinate.y, i32(params.grid.y)));
				minimumSeparationVelocity = relativeNormalVelocity;
				if (demixing) {
					minimumSeparationVelocity =
						LIQUID_DEMIX_CELLS_PER_RELAXATION *
						abs(densityContrast) *
						params.physical.x /
						LIQUID_CONTACT_RELAXATION_SECONDS;
				} else if (resolvedInterface && nodeFill >= contactFill) {
					minimumSeparationVelocity =
						LIQUID_CONTACT_SEPARATION_FRACTION *
						overlapFraction *
						max(nodeFill - 1.0, 0.0) *
						params.physical.x /
						LIQUID_CONTACT_RELAXATION_SECONDS;
				}
			}
//#endif
			if (relativeNormalVelocity < minimumSeparationVelocity) {
				let impulseMagnitude =
					(minimumSeparationVelocity - relativeNormalVelocity) /
					(1.0 / waterMass + 1.0 / oilMass);
				let impulse = impulseMagnitude * normal;
				waterVelocity = waterVelocity - impulse / waterMass;
				oilVelocity = oilVelocity + impulse / oilMass;
			}
		}
	}

	var field = triangleFieldNodes[index];
	if (field.bodyStartPlusOne != 0u && field.signedDistance <= params.bonding.w) {
		let bodyStart = field.bodyStartPlusOne - 1u;
		if (bodyStart + 2u >= params.counts.x) {
			atomicOr(&stateError[0], ERROR_TRIANGLE_CONTACT);
			return;
		}
		let first = particlesIn[bodyStart];
		let second = particlesIn[bodyStart + 1u];
		let third = particlesIn[bodyStart + 2u];
		let barycentric = vec3<f32>(
			1.0 - field.barycentric.x - field.barycentric.y,
			field.barycentric.x,
			field.barycentric.y,
		);
		let surfaceVelocity =
			barycentric.x * first.velocity +
			barycentric.y * second.velocity +
			barycentric.z * third.velocity;
		let inverseBodyMass =
			dot(barycentric, barycentric) / params.physical.y;
		let normalLength = length(field.normal);
		if (
			!finiteVec2(surfaceVelocity) ||
			!finiteFloat(inverseBodyMass) ||
			inverseBodyMass <= 0.0 ||
			!finiteFloat(normalLength) ||
			normalLength <= 1e-8
		) {
			atomicOr(&stateError[0], ERROR_TRIANGLE_CONTACT);
			return;
		}
		let normal = field.normal / normalLength;
		if (waterMass > 0.0 && waterVolume > 0.0) {
			let relativeVelocity = waterVelocity - surfaceVelocity;
			let relativeNormalVelocity = dot(relativeVelocity, normal);
			let inverseEffectiveMass = 1.0 / waterMass + inverseBodyMass;
			var impulse = vec2<f32>(0.0, 0.0);
			if (relativeNormalVelocity < 0.0) {
				impulse =
					(-relativeNormalVelocity / inverseEffectiveMass) * normal;
			}
			let tangentialVelocity =
				relativeVelocity - relativeNormalVelocity * normal;
			let tangentialDamping =
				1.0 - exp(-TRIANGLE_FLUID_TANGENTIAL_DRAG_RATE * params.physical.w);
			impulse =
				impulse - (tangentialDamping / inverseEffectiveMass) * tangentialVelocity;
			waterVelocity = waterVelocity + impulse / waterMass;
			field.impulse = field.impulse - impulse;
		}
		if (oilMass > 0.0 && oilVolume > 0.0) {
			let relativeVelocity = oilVelocity - surfaceVelocity;
			let relativeNormalVelocity = dot(relativeVelocity, normal);
			let inverseEffectiveMass = 1.0 / oilMass + inverseBodyMass;
			var impulse = vec2<f32>(0.0, 0.0);
			if (relativeNormalVelocity < 0.0) {
				impulse =
					(-relativeNormalVelocity / inverseEffectiveMass) * normal;
			}
			let tangentialVelocity =
				relativeVelocity - relativeNormalVelocity * normal;
			let tangentialDamping =
				1.0 - exp(-TRIANGLE_FLUID_TANGENTIAL_DRAG_RATE * params.physical.w);
			impulse =
				impulse - (tangentialDamping / inverseEffectiveMass) * tangentialVelocity;
			oilVelocity = oilVelocity + impulse / oilMass;
			field.impulse = field.impulse - impulse;
		}
	}

	if (
		!finiteVec2(solidVelocity) ||
		!finiteVec2(waterVelocity) ||
		!finiteVec2(oilVelocity) ||
		!finiteVec2(field.impulse)
	) {
		atomicOr(&stateError[0], ERROR_GRID | ERROR_TRIANGLE_CONTACT);
		return;
	}
	solidVelocity.x = applyWallCushion(
		solidVelocity.x,
		nodeCoordinate.x,
		i32(params.grid.x),
	);
	solidVelocity.y = applyWallCushion(
		solidVelocity.y,
		nodeCoordinate.y,
		i32(params.grid.y),
	);
	waterVelocity.x = applyWallCushion(
		waterVelocity.x,
		nodeCoordinate.x,
		i32(params.grid.x),
	);
	waterVelocity.y = applyWallCushion(
		waterVelocity.y,
		nodeCoordinate.y,
		i32(params.grid.y),
	);
	oilVelocity.x = applyWallCushion(
		oilVelocity.x,
		nodeCoordinate.x,
		i32(params.grid.x),
	);
	oilVelocity.y = applyWallCushion(
		oilVelocity.y,
		nodeCoordinate.y,
		i32(params.grid.y),
	);
	solidVelocity.x = applyWallTangentialFriction(
		solidVelocity.x,
		nodeCoordinate.y,
		i32(params.grid.y),
		params.wall.x,
	);
	solidVelocity.y = applyWallTangentialFriction(
		solidVelocity.y,
		nodeCoordinate.x,
		i32(params.grid.x),
		params.wall.x,
	);
	waterVelocity.x = applyWallTangentialFriction(
		waterVelocity.x,
		nodeCoordinate.y,
		i32(params.grid.y),
		params.wall.x,
	);
	waterVelocity.y = applyWallTangentialFriction(
		waterVelocity.y,
		nodeCoordinate.x,
		i32(params.grid.x),
		params.wall.x,
	);
	oilVelocity.x = applyWallTangentialFriction(
		oilVelocity.x,
		nodeCoordinate.y,
		i32(params.grid.y),
		params.wall.x,
	);
	oilVelocity.y = applyWallTangentialFriction(
		oilVelocity.y,
		nodeCoordinate.x,
		i32(params.grid.x),
		params.wall.x,
	);
	gridNodes[index].velocity = solidVelocity;
	gridNodes[index].waterVelocity = waterVelocity;
	gridNodes[index].oilVelocity = oilVelocity;
	triangleFieldNodes[index].impulse = field.impulse;
}

@compute @workgroup_size(64)
fn updateGrid(@builtin(global_invocation_id) invocation: vec3<u32>) {
	let index = invocation.x;
	if (index >= params.counts.y) {
		return;
	}
	if (atomicLoad(&stateError[0]) != 0u) {
		return;
	}
	let input = beginGridUpdate(index);
	if (!input.valid) {
		return;
	}
	var waterGradient = vec2<f32>(0.0, 0.0);
	var oilGradient = vec2<f32>(0.0, 0.0);
	if (input.needsPhaseContact) {
		waterGradient = phaseVolumeGradient(input.nodeCoordinate, 0u);
		oilGradient = phaseVolumeGradient(input.nodeCoordinate, 1u);
	}
	finishGridUpdate(index, input, waterGradient, oilGradient);
}

fn accumulatedVolumeAtNode(nodeCoordinate: vec2<i32>, phase: u32) -> f32 {
	if (
		nodeCoordinate.x < -1 ||
		nodeCoordinate.y < -1 ||
		nodeCoordinate.x > i32(params.grid.x + 1u) ||
		nodeCoordinate.y > i32(params.grid.y + 1u)
	) {
		return 0.0;
	}
	let word = gridIndex(nodeCoordinate) * ATOMIC_GRID_WORDS + select(6u, 10u, phase == 1u);
	return f32(atomicLoad(&atomicGrid[word])) / FIXED_POINT_SCALE * params.physical.z;
}

fn accumulatedVolumeGradient(nodeCoordinate: vec2<i32>, phase: u32) -> vec2<f32> {
	return vec2<f32>(
		accumulatedVolumeAtNode(nodeCoordinate + vec2<i32>(1, 0), phase) -
			accumulatedVolumeAtNode(nodeCoordinate - vec2<i32>(1, 0), phase),
		accumulatedVolumeAtNode(nodeCoordinate + vec2<i32>(0, 1), phase) -
			accumulatedVolumeAtNode(nodeCoordinate - vec2<i32>(0, 1), phase),
	);
}

// Decodes the completed accumulator for this step and clears the other one for the next
// step's scatter. Neighbour volumes come from the accumulator because neighbouring nodes may
// not have written gridNodes yet within this dispatch.
fn decodeAndUpdateGridNode(nodeIndex: u32) {
//#if MULTI_LIQUID
	var values: array<f32, 13>;
//#else
	var values: array<f32, 11>;
//#endif
	for (var field = 0u; field < ATOMIC_GRID_WORDS; field = field + 1u) {
		let index = nodeIndex * ATOMIC_GRID_WORDS + field;
		atomicStore(&atomicGridNext[index], 0);
		values[field] = f32(atomicLoad(&atomicGrid[index])) / FIXED_POINT_SCALE;
	}
//#if MULTI_LIQUID
	gridNodes[nodeIndex].waterReferenceVolume = values[11] * params.physical.z;
	gridNodes[nodeIndex].oilReferenceVolume = values[12] * params.physical.z;
//#endif
	gridNodes[nodeIndex].mass = values[0] * params.physical.y;
	gridNodes[nodeIndex].momentum = vec2<f32>(values[1], values[2]) * params.physical.y;
	gridNodes[nodeIndex].waterMass = values[3] * params.physical.y;
	gridNodes[nodeIndex].waterMomentum = vec2<f32>(values[4], values[5]) * params.physical.y;
	gridNodes[nodeIndex].waterVolume = values[6] * params.physical.z;
	gridNodes[nodeIndex].oilMass = values[7] * params.physical.y;
	gridNodes[nodeIndex].oilMomentum = vec2<f32>(values[8], values[9]) * params.physical.y;
	gridNodes[nodeIndex].oilVolume = values[10] * params.physical.z;
	let input = beginGridUpdate(nodeIndex);
	if (!input.valid) {
		return;
	}
	var waterGradient = vec2<f32>(0.0, 0.0);
	var oilGradient = vec2<f32>(0.0, 0.0);
	if (input.needsPhaseContact) {
		waterGradient = accumulatedVolumeGradient(input.nodeCoordinate, 0u);
		oilGradient = accumulatedVolumeGradient(input.nodeCoordinate, 1u);
	}
	finishGridUpdate(nodeIndex, input, waterGradient, oilGradient);
}

@compute @workgroup_size(64)
fn decodeAndUpdateGridInitial(@builtin(global_invocation_id) invocation: vec3<u32>) {
	let nodeIndex = invocation.x;
	if (nodeIndex >= params.counts.y || atomicLoad(&stateError[0]) != 0u) {
		return;
	}
	decodeAndUpdateGridNode(nodeIndex);
}

// Reaching this pass without an error means the previous microstep's G2P completed.
@compute @workgroup_size(64)
fn decodeAndUpdateGrid(@builtin(global_invocation_id) invocation: vec3<u32>) {
	let nodeIndex = invocation.x;
	if (nodeIndex >= params.counts.y || atomicLoad(&stateError[0]) != 0u) {
		return;
	}
	if (nodeIndex == 0u && params.cflBounds.z >= 0.5) {
		atomicAdd(&cflStepProgress[0], 1u);
	}
	decodeAndUpdateGridNode(nodeIndex);
}

fn finishGridVelocity(
	mass: f32,
	momentum: vec2<f32>,
	nodeCoordinate: vec2<i32>,
) -> vec2<f32> {
	if (mass <= 0.0) {
		return vec2<f32>(0.0, 0.0);
	}
	var velocity = momentum / mass + params.physical.w * params.gravityAndDomain.xy;
	let dragRadius = interactionParams.targetAndRadius.z;
	if (
		dragRadius > 0.0 &&
		nodeCoordinate.x >= 0 &&
		nodeCoordinate.y >= 0 &&
		nodeCoordinate.x <= i32(params.grid.x) &&
		nodeCoordinate.y <= i32(params.grid.y)
	) {
		let nodePosition = vec2<f32>(nodeCoordinate) * params.physical.x;
		let displacement = interactionParams.targetAndRadius.xy - nodePosition;
		let distance = length(displacement);
		if (distance < dragRadius) {
			let falloff = 1.0 - distance / dragRadius;
			let acceleration =
				displacement * interactionParams.targetAndRadius.w -
				velocity * interactionParams.force.x;
			velocity = velocity + params.physical.w * falloff * acceleration;
		}
	}
	return velocity;
}

fn volumeAtNode(nodeCoordinate: vec2<i32>, phase: u32) -> f32 {
	if (
		nodeCoordinate.x < -1 ||
		nodeCoordinate.y < -1 ||
		nodeCoordinate.x > i32(params.grid.x + 1u) ||
		nodeCoordinate.y > i32(params.grid.y + 1u)
	) {
		return 0.0;
	}
	let node = gridNodes[gridIndex(nodeCoordinate)];
	return select(node.waterVolume, node.oilVolume, phase == 1u);
}

fn phaseVolumeGradient(nodeCoordinate: vec2<i32>, phase: u32) -> vec2<f32> {
	return vec2<f32>(
		volumeAtNode(nodeCoordinate + vec2<i32>(1, 0), phase) -
			volumeAtNode(nodeCoordinate - vec2<i32>(1, 0), phase),
		volumeAtNode(nodeCoordinate + vec2<i32>(0, 1), phase) -
			volumeAtNode(nodeCoordinate - vec2<i32>(0, 1), phase),
	);
}

fn projectLiquidFromTriangles(position: vec2<f32>, radius: f32) -> vec2<f32> {
	let gridPosition = position / params.physical.x;
	let base = vec2<i32>(floor(gridPosition - vec2<f32>(0.5, 0.5)));
	let fraction = gridPosition - vec2<f32>(base);
	let weightsX = quadraticWeights(fraction.x);
	let weightsY = quadraticWeights(fraction.y);
	var signedDistance = 0.0;
	var closestDistance = 3.402823466e38;
	var bodyStartPlusOne = 0u;
	var selectedNormal = vec2<f32>(0.0, 0.0);
	for (var y = 0u; y < 3u; y += 1u) {
		for (var x = 0u; x < 3u; x += 1u) {
			let node = base + vec2<i32>(i32(x), i32(y));
			let field = triangleFieldNodes[gridIndex(node)];
			let weight = weightsX[x] * weightsY[y];
			signedDistance += weight * field.signedDistance;
			if (
				field.bodyStartPlusOne != 0u &&
				field.signedDistance < closestDistance
			) {
				closestDistance = field.signedDistance;
				bodyStartPlusOne = field.bodyStartPlusOne;
				selectedNormal = field.normal;
			}
		}
	}
	if (bodyStartPlusOne != 0u) {
		var normal = vec2<f32>(0.0, 0.0);
		for (var y = 0u; y < 3u; y += 1u) {
			for (var x = 0u; x < 3u; x += 1u) {
				let node = base + vec2<i32>(i32(x), i32(y));
				let field = triangleFieldNodes[gridIndex(node)];
				if (field.bodyStartPlusOne == bodyStartPlusOne) {
					normal += weightsX[x] * weightsY[y] * field.normal;
				}
			}
		}
		let normalLength = length(normal);
		if (!finiteFloat(normalLength) || normalLength <= 1e-8) {
			normal = selectedNormal;
		} else {
			normal = normal / normalLength;
		}
		if (
			!finiteFloat(signedDistance) ||
			signedDistance >= radius ||
			!finiteVec2(normal)
		) {
			return position;
		}
		return position + (radius - signedDistance) * normal;
	}
	return position;
}

fn bondEdgeCorrection(
	first: vec2<f32>,
	second: vec2<f32>,
	restLength: f32,
	stiffness: f32,
) -> vec3<f32> {
	let difference = second - first;
	let distance = length(difference);
	if (!finiteFloat(distance) || distance <= 1e-10) {
		return vec3<f32>(0.0, 0.0, 0.0);
	}
	return vec3<f32>(
		difference * ((distance - restLength) * stiffness * 0.5 / distance),
		1.0,
	);
}

fn trianglePairContact(
	firstA: vec2<f32>,
	secondA: vec2<f32>,
	thirdA: vec2<f32>,
	firstB: vec2<f32>,
	secondB: vec2<f32>,
	thirdB: vec2<f32>,
	skin: f32,
) -> vec3<f32> {
	let edges = array<vec2<f32>, 6>(
		secondA - firstA,
		thirdA - secondA,
		firstA - thirdA,
		secondB - firstB,
		thirdB - secondB,
		firstB - thirdB,
	);
	var axes = array<vec2<f32>, 6>(
		vec2<f32>(0.0),
		vec2<f32>(0.0),
		vec2<f32>(0.0),
		vec2<f32>(0.0),
		vec2<f32>(0.0),
		vec2<f32>(0.0),
	);
	for (var axisIndex = 0u; axisIndex < 6u; axisIndex += 1u) {
		let edgeLength = length(edges[axisIndex]);
		if (!finiteFloat(edgeLength) || edgeLength <= 1e-10) {
			return vec3<f32>(0.0, 0.0, 0.0);
		}
		axes[axisIndex] =
			vec2<f32>(edges[axisIndex].y, -edges[axisIndex].x) / edgeLength;
	}

	var separated = false;
	var largestGap = -3.402823466e38;
	var smallestOverlap = 3.402823466e38;
	var contactAxis = vec2<f32>(0.0, 0.0);
	for (var axisIndex = 0u; axisIndex < 6u; axisIndex += 1u) {
		let axis = axes[axisIndex];
		let minA = min(
			dot(firstA, axis),
			min(dot(secondA, axis), dot(thirdA, axis)),
		);
		let maxA = max(
			dot(firstA, axis),
			max(dot(secondA, axis), dot(thirdA, axis)),
		);
		let minB = min(
			dot(firstB, axis),
			min(dot(secondB, axis), dot(thirdB, axis)),
		);
		let maxB = max(
			dot(firstB, axis),
			max(dot(secondB, axis), dot(thirdB, axis)),
		);
		let gap = max(minB - maxA, minA - maxB);
		if (gap > 0.0) {
			separated = true;
			if (gap > largestGap) {
				largestGap = gap;
				contactAxis = axis;
			}
		} else if (!separated && -gap < smallestOverlap) {
			smallestOverlap = -gap;
			contactAxis = axis;
		}
	}
	if (separated && largestGap > skin) {
		return vec3<f32>(0.0, 0.0, 0.0);
	}
	let centerDelta = (firstA + secondA + thirdA - firstB - secondB - thirdB) / 3.0;
	if (dot(centerDelta, contactAxis) < 0.0) {
		contactAxis = -contactAxis;
	}
	let penetration = select(skin + smallestOverlap, skin - largestGap, separated);
	if (!finiteFloat(penetration) || penetration <= 0.0) {
		return vec3<f32>(0.0, 0.0, 0.0);
	}
	return vec3<f32>(contactAxis, penetration);
}

fn triangleBodyContact(bodyIndex: u32, otherIndex: u32) -> vec3<f32> {
	let bodyStart = bondedBodyStarts[bodyIndex];
	let otherStart = bondedBodyStarts[otherIndex];
	let isFirst = bodyIndex < otherIndex;
	let firstStart = select(otherStart, bodyStart, isFirst);
	let secondStart = select(bodyStart, otherStart, isFirst);
	let firstMinimum = min(
		particlesIn[firstStart].position,
		min(particlesIn[firstStart + 1u].position, particlesIn[firstStart + 2u].position),
	);
	let firstMaximum = max(
		particlesIn[firstStart].position,
		max(particlesIn[firstStart + 1u].position, particlesIn[firstStart + 2u].position),
	);
	let secondMinimum = min(
		particlesIn[secondStart].position,
		min(particlesIn[secondStart + 1u].position, particlesIn[secondStart + 2u].position),
	);
	let secondMaximum = max(
		particlesIn[secondStart].position,
		max(particlesIn[secondStart + 1u].position, particlesIn[secondStart + 2u].position),
	);
	let aabbGap = max(secondMinimum - firstMaximum, firstMinimum - secondMaximum);
	let skin = params.physical.x * TRIANGLE_CONTACT_SKIN_CELLS;
	if (max(aabbGap.x, aabbGap.y) > skin) {
		return vec3<f32>(0.0, 0.0, 0.0);
	}
	let contact = trianglePairContact(
		particlesIn[firstStart].position,
		particlesIn[firstStart + 1u].position,
		particlesIn[firstStart + 2u].position,
		particlesIn[secondStart].position,
		particlesIn[secondStart + 1u].position,
		particlesIn[secondStart + 2u].position,
		skin,
	);
	return vec3<f32>(select(-contact.xy, contact.xy, isFirst), contact.z);
}

@compute @workgroup_size(64)
fn gatherTrianglePairContacts(
	@builtin(global_invocation_id) invocation: vec3<u32>,
) {
	let bodyCount = params.counts.w;
	if (bodyCount == 0u || params.fracture.w == 0u) {
		return;
	}
	let pairIndex = invocation.x;
	if (pairIndex >= bodyCount * bodyCount) {
		return;
	}
	let bodyIndex = pairIndex / bodyCount;
	let otherIndex = pairIndex % bodyCount;
	if (bodyIndex >= otherIndex || atomicLoad(&stateError[0]) != 0u) {
		return;
	}
	// gatherTriangleContactStates validates every body before this pair pass.
	let bodyStart = bondedBodyStarts[bodyIndex];
	let otherStart = bondedBodyStarts[otherIndex];
	let objectId = particleObjectIds[bodyStart];
	if (particleObjectIds[otherStart] == objectId) {
		return;
	}
	let contact = triangleBodyContact(bodyIndex, otherIndex);
	let cacheIndex = bodyIndex * bodyCount + otherIndex;
	trianglePairContactCache[cacheIndex] = vec4<f32>(contact, 0.0);
	if (contact.z > 0.0) {
		atomicAdd(&triangleContactStates[bodyIndex].contactCount, 1u);
		atomicAdd(&triangleContactStates[otherIndex].contactCount, 1u);
		let candidateWordCount =
			(bodyCount + TRIANGLE_PAIR_CONTACT_CANDIDATE_WORD_BITS - 1u) /
			TRIANGLE_PAIR_CONTACT_CANDIDATE_WORD_BITS;
		let bodyCandidateWord =
			bodyIndex * candidateWordCount +
			otherIndex / TRIANGLE_PAIR_CONTACT_CANDIDATE_WORD_BITS;
		let otherCandidateWord =
			otherIndex * candidateWordCount +
			bodyIndex / TRIANGLE_PAIR_CONTACT_CANDIDATE_WORD_BITS;
		atomicOr(
			&trianglePairContactCandidates[bodyCandidateWord],
			1u << (otherIndex % TRIANGLE_PAIR_CONTACT_CANDIDATE_WORD_BITS),
		);
		atomicOr(
			&trianglePairContactCandidates[otherCandidateWord],
			1u << (bodyIndex % TRIANGLE_PAIR_CONTACT_CANDIDATE_WORD_BITS),
		);
	}
}

@compute @workgroup_size(64)
fn gatherTriangleContactStates(
	@builtin(global_invocation_id) invocation: vec3<u32>,
) {
	let bodyIndex = invocation.x;
	if (bodyIndex >= params.counts.w || atomicLoad(&stateError[0]) != 0u) {
		return;
	}
	let bodyStart = bondedBodyStarts[bodyIndex];
	if (
		bodyStart + 2u >= params.counts.x ||
		bondedTriangleVertexMarker(particlesIn[bodyStart]) != 1u ||
		bondedTriangleVertexMarker(particlesIn[bodyStart + 1u]) != 2u ||
		bondedTriangleVertexMarker(particlesIn[bodyStart + 2u]) != 3u
	) {
		atomicMin(&stateError[1], bodyStart);
		atomicOr(&stateError[0], ERROR_TRIANGLE_BOND);
		return;
	}
	var contactCount = 0u;
	if (params.fracture.w == 0u) {
		let objectId = particleObjectIds[bodyStart];
		for (var otherIndex = 0u; otherIndex < params.counts.w; otherIndex += 1u) {
			if (otherIndex == bodyIndex) {
				continue;
			}
			let otherStart = bondedBodyStarts[otherIndex];
			if (
				otherStart + 2u >= params.counts.x ||
				bondedTriangleVertexMarker(particlesIn[otherStart]) != 1u ||
				bondedTriangleVertexMarker(particlesIn[otherStart + 1u]) != 2u ||
				bondedTriangleVertexMarker(particlesIn[otherStart + 2u]) != 3u
			) {
				atomicMin(&stateError[1], otherStart);
				atomicOr(&stateError[0], ERROR_TRIANGLE_BOND);
				return;
			}
			if (particleObjectIds[otherStart] == objectId) {
				continue;
			}
			let contact = triangleBodyContact(bodyIndex, otherIndex);
			if (contact.z > 0.0) {
				contactCount += 1u;
			}
		}
	}
	if (params.fracture.w != 0u) {
		let candidateWordCount =
			(params.counts.w + TRIANGLE_PAIR_CONTACT_CANDIDATE_WORD_BITS - 1u) /
			TRIANGLE_PAIR_CONTACT_CANDIDATE_WORD_BITS;
		for (
			var wordIndex = 0u;
			wordIndex < candidateWordCount;
			wordIndex += 1u
		) {
			atomicStore(
				&trianglePairContactCandidates[bodyIndex * candidateWordCount + wordIndex],
				0u,
			);
		}
	}
	let velocity =
		(particlesOut[bodyStart].velocity +
			particlesOut[bodyStart + 1u].velocity +
			particlesOut[bodyStart + 2u].velocity) / 3.0;
	triangleContactStates[bodyIndex].velocity = velocity;
	atomicStore(&triangleContactStates[bodyIndex].contactCount, contactCount);
	triangleContactStates[bodyIndex].padding = 0u;
}

@compute @workgroup_size(64)
fn g2p(@builtin(global_invocation_id) invocation: vec3<u32>) {
	g2pParticle(invocation.x);
}

// Fused batches roll back by buffer parity instead of commit copies. A dispatch that starts
// after a failure must not run G2P's rollback copy, which would overwrite the last valid buffer.
@compute @workgroup_size(64)
fn g2pFusedFinal(@builtin(global_invocation_id) invocation: vec3<u32>) {
	if (atomicLoad(&stateError[0]) != 0u) {
		return;
	}
	g2pParticle(invocation.x);
}

// G2P for step k followed by this particle's prepare and P2G scatter for step k + 1.
@compute @workgroup_size(64)
fn g2pAndScatter(@builtin(global_invocation_id) invocation: vec3<u32>) {
	let particleIndex = invocation.x;
	if (atomicLoad(&stateError[0]) != 0u) {
		return;
	}
	g2pParticle(particleIndex);
	if (particleIndex >= params.counts.x || atomicLoad(&stateError[0]) != 0u) {
		return;
	}
	let updatedParticle = particlesOut[particleIndex];
	prepareParticleState(updatedParticle, particleIndex);
	if (atomicLoad(&stateError[0]) != 0u) {
		return;
	}
	scatterParticleState(updatedParticle, particleIndex);
}

fn g2pParticle(particleIndex: u32) {
	if (particleIndex >= params.counts.x) {
		return;
	}
	let particle = particlesIn[particleIndex];
	let model = particleMaterialModel(particle);
	if (model == MODEL_REMOVED) {
		particlesOut[particleIndex] = particle;
		return;
	}
	if (atomicLoad(&stateError[0]) != 0u) {
		particlesOut[particleIndex] = particle;
		return;
	}
	let material = particleMaterialParameters(particle);
	let referenceVolume = particleReferenceVolume(particle);

	let gridPosition = particle.position / params.physical.x;
	if (!finiteVec2(gridPosition)) {
		atomicOr(&stateError[0], ERROR_STENCIL);
		return;
	}
	let base = vec2<i32>(floor(gridPosition - vec2<f32>(0.5, 0.5)));
	if (!stencilFitsHalo(base)) {
		atomicOr(&stateError[0], ERROR_STENCIL);
		return;
	}
	let fraction = gridPosition - vec2<f32>(base);
	let weightsX = quadraticWeights(fraction.x);
	let weightsY = quadraticWeights(fraction.y);
	let isWaterParticle = model == MODEL_WATER;
	let isOilParticle = model == MODEL_OIL;
	let isLiquidParticle = isWaterParticle || isOilParticle;
	var velocity = vec2<f32>(0.0, 0.0);
	var affine = vec4<f32>(0.0, 0.0, 0.0, 0.0);
	var phaseMass = 0.0;
	var phaseVolume = 0.0;
//#if MULTI_LIQUID
	var ownPhaseMass = 0.0;
	var ownPhaseVolume = 0.0;
	var ownPhaseReferenceVolume = 0.0;
//#endif
	var minimumNodePhaseVolume = 3.0e38;

	for (var oy = 0u; oy < 3u; oy = oy + 1u) {
		for (var ox = 0u; ox < 3u; ox = ox + 1u) {
			let node = base + vec2<i32>(i32(ox), i32(oy));
			let nodeIndex = gridIndex(node);
			if (nodeIndex >= params.counts.y) {
				atomicOr(&stateError[0], ERROR_STENCIL);
				return;
			}
			let weight = weightsX[ox] * weightsY[oy];
			let dpos =
				(vec2<f32>(f32(ox), f32(oy)) - fraction) * params.physical.x;
			var gridVelocity = gridNodes[nodeIndex].velocity;
			if (isWaterParticle) {
				gridVelocity = gridNodes[nodeIndex].waterVelocity;
			} else if (isOilParticle) {
				gridVelocity = gridNodes[nodeIndex].oilVelocity;
			}
			if (
				!finiteFloat(weight) ||
				weight < 0.0 ||
				!finiteVec2(dpos) ||
				!finiteVec2(gridVelocity)
			) {
				atomicOr(&stateError[0], ERROR_G2P);
				return;
			}
			velocity = velocity + weight * gridVelocity;
			if (isLiquidParticle) {
				let nodePhaseMass =
					gridNodes[nodeIndex].waterMass + gridNodes[nodeIndex].oilMass;
				let nodePhaseVolume =
					gridNodes[nodeIndex].waterVolume + gridNodes[nodeIndex].oilVolume;
				if (
					!finiteFloat(nodePhaseMass) ||
					nodePhaseMass < 0.0 ||
					!finiteFloat(nodePhaseVolume) ||
					nodePhaseVolume < 0.0
				) {
					atomicMin(&stateError[1], particleIndex);
					atomicOr(&stateError[0], ERROR_G2P);
					return;
				}
				phaseMass = phaseMass + weight * nodePhaseMass;
				phaseVolume = phaseVolume + weight * nodePhaseVolume;
				minimumNodePhaseVolume = min(minimumNodePhaseVolume, nodePhaseVolume);
//#if MULTI_LIQUID
				// The particle's own phase field: with a single phase these equal the sums above.
				ownPhaseMass = ownPhaseMass + weight * select(
					gridNodes[nodeIndex].waterMass,
					gridNodes[nodeIndex].oilMass,
					isOilParticle,
				);
				ownPhaseVolume = ownPhaseVolume + weight * select(
					gridNodes[nodeIndex].waterVolume,
					gridNodes[nodeIndex].oilVolume,
					isOilParticle,
				);
				ownPhaseReferenceVolume = ownPhaseReferenceVolume + weight * select(
					gridNodes[nodeIndex].waterReferenceVolume,
					gridNodes[nodeIndex].oilReferenceVolume,
					isOilParticle,
				);
//#endif
			}
			affine = affine + vec4<f32>(
				weight * gridVelocity.x * dpos.x,
				weight * gridVelocity.x * dpos.y,
				weight * gridVelocity.y * dpos.x,
				weight * gridVelocity.y * dpos.y,
			);
		}
	}

//#if MULTI_LIQUID
	var driftVelocity = vec2<f32>(0.0, 0.0);
//#endif
	if (isLiquidParticle) {
		let particleDeterminant = determinant2x2(particle.f);
		if (
			!finiteFloat(phaseMass) ||
			phaseMass <= 0.0 ||
			!finiteFloat(phaseVolume) ||
			phaseVolume <= 0.0 ||
			!finiteFloat(particleDeterminant) ||
			particleDeterminant <= 0.0
		) {
			atomicMin(&stateError[1], particleIndex);
			atomicOr(&stateError[0], ERROR_G2P);
			return;
		}
		let particleDensity = material.z / particleDeterminant;
		let localDensity = phaseMass / phaseVolume;
		let relativeDensity = (particleDensity - localDensity) / particleDensity;
		let separationAcceleration = relativeDensity * params.gravityAndDomain.xy;
		velocity = velocity + params.physical.w * separationAcceleration;
		if (
			!finiteFloat(particleDensity) ||
			particleDensity <= 0.0 ||
			!finiteFloat(localDensity) ||
			localDensity <= 0.0 ||
			!finiteFloat(relativeDensity) ||
			!finiteVec2(velocity)
		) {
			atomicMin(&stateError[1], particleIndex);
			atomicOr(&stateError[0], ERROR_G2P);
			return;
		}
//#if MULTI_LIQUID
		// Experimental: liquids sharing one phase field move with one grid velocity, so a
		// particle denser or lighter than its own field's mixture could never leave it.
		// Let it settle at the terminal slip speed driftSeconds * relative density * gravity.
		let driftSeconds = params.liquidSeparation.z;
		if (driftSeconds > 0.0) {
			let ownDensity = ownPhaseMass / ownPhaseVolume;
			driftVelocity =
				driftSeconds *
				((particleDensity - ownDensity) / particleDensity) *
				params.gravityAndDomain.xy;
			if (!finiteFloat(ownDensity) || ownDensity <= 0.0 || !finiteVec2(driftVelocity)) {
				atomicMin(&stateError[1], particleIndex);
				atomicOr(&stateError[0], ERROR_G2P);
				return;
			}
		}
//#endif
	}

	let updatedC = affine * params.material.w;
	let dt = params.physical.w;
//#if MULTI_LIQUID
	var updatedPosition = particle.position + dt * velocity;
	if (params.liquidSeparation.z > 0.0) {
		updatedPosition = updatedPosition + dt * driftVelocity;
	}
//#else
	let updatedPosition = particle.position + dt * velocity;
//#endif
	if (
		!finiteVec2(velocity) ||
		!finiteVec4(updatedC) ||
		!finiteVec2(updatedPosition)
	) {
		atomicOr(&stateError[0], ERROR_G2P);
		return;
	}
	let deformationRowSum = max(
		abs(updatedC.x) + abs(updatedC.y),
		abs(updatedC.z) + abs(updatedC.w),
	);
	let deformationIncrement = dt * deformationRowSum;
	let requiredSubsteps = ceil(deformationIncrement / MAX_DEFORMATION_INCREMENT);
	if (
		!finiteFloat(requiredSubsteps) ||
		requiredSubsteps > MAX_DEFORMATION_SUBSTEPS
	) {
		atomicMin(&stateError[1], particleIndex);
		atomicOr(&stateError[0], ERROR_DEFORMATION_SUBSTEP_LIMIT);
		return;
	}
	var substeps = max(1u, u32(requiredSubsteps));
	let maximumSubsteps = u32(MAX_DEFORMATION_SUBSTEPS);
	var trialF = integrateDeformation(particle.f, updatedC, dt, substeps);
	if (!finiteVec4(trialF)) {
		atomicOr(&stateError[0], ERROR_G2P);
		return;
	}
	var trialDeterminant = determinant2x2(trialF);
	// A near-singular F can lose its orientation to float32 rounding even
	// though each bounded update has positive determinant. Retry only that
	// update with finer substeps, and never accept a non-positive trial.
	while (
		finiteFloat(trialDeterminant) &&
		trialDeterminant <= 0.0 &&
		substeps < maximumSubsteps
	) {
		substeps = min(substeps * 2u, maximumSubsteps);
		trialF = integrateDeformation(particle.f, updatedC, dt, substeps);
		if (!finiteVec4(trialF)) {
			atomicOr(&stateError[0], ERROR_G2P);
			return;
		}
		trialDeterminant = determinant2x2(trialF);
	}
	var updatedF = trialF;
	var updatedPlasticVolume = particle.plasticVolume;
	if (!finiteFloat(trialDeterminant) || trialDeterminant <= 0.0) {
		recordDeformationFailure(
			particleIndex,
			trialDeterminant,
			deformationIncrement,
			determinant2x2(particle.f),
		);
		atomicOr(&stateError[0], ERROR_DEFORMATION);
		return;
	}
	if (model == MODEL_SNOW) {
		let decomposition = decompose2x2(trialF);
		if (
			!finiteVec2(decomposition.sigma) ||
			any(decomposition.sigma <= vec2<f32>(0.0))
		) {
			atomicOr(&stateError[0], ERROR_G2P);
			return;
		}
		let minimumStretch = 1.0 - SNOW_COMPRESSION_YIELD;
		let maximumStretch = 1.0 + SNOW_STRETCH_YIELD;
		let projectedSigma = clamp(
			decomposition.sigma,
			vec2<f32>(minimumStretch),
			vec2<f32>(maximumStretch),
		);
		let projectedDeterminant = projectedSigma.x * projectedSigma.y;
		updatedPlasticVolume = clamp(
			particle.plasticVolume * trialDeterminant / projectedDeterminant,
			SNOW_MIN_PLASTIC_VOLUME,
			SNOW_MAX_PLASTIC_VOLUME,
		);
		updatedF = reconstructDeformation(decomposition, projectedSigma);
	} else if (model == MODEL_POWDER) {
		if (
			!finiteFloat(material.x) ||
			!finiteFloat(material.y) ||
			material.y <= 0.0 ||
			!finiteFloat(material.w) ||
			material.w < 0.0
		) {
			atomicOr(&stateError[0], ERROR_G2P);
			return;
		}
		updatedF = projectGranularDeformation(
			trialF,
			material.x,
			material.y,
			material.w,
		);
	} else if (
		model == MODEL_WATER ||
		model == MODEL_OIL
	) {
		let fillCorrection =
			liquidFillCorrection(phaseVolume, minimumNodePhaseVolume) *
//#if MULTI_LIQUID
			liquidJSmoothing(
				material.z,
				ownPhaseMass,
				ownPhaseVolume,
				ownPhaseReferenceVolume,
				trialDeterminant,
			);
//#else
			liquidJSmoothing(material.z, phaseMass, phaseVolume, trialDeterminant);
//#endif
		var correctedF = trialF;
		if (fillCorrection != 1.0) {
			correctedF = trialF * sqrt(fillCorrection);
		}
		updatedF = projectLiquidDeformation(correctedF);
	} else if (model == MODEL_NEO_HOOKEAN) {
		let stretchTrace = dot(trialF, trialF);
		if (!finiteFloat(stretchTrace)) {
			atomicOr(&stateError[0], ERROR_G2P);
			return;
		}
		if (
			trialDeterminant <
				MIN_NEO_HOOKEAN_STRETCH * sqrt(stretchTrace) ||
			stretchTrace > MAX_NEO_HOOKEAN_STRETCH_SQUARED
		) {
			updatedF = projectNeoHookeanDeformation(trialF);
		}
	} else if (
		model != MODEL_NEO_HOOKEAN &&
		model != MODEL_WATER &&
		model != MODEL_OIL
	) {
		atomicOr(&stateError[0], ERROR_G2P);
		return;
	}
	let updatedDeterminant = determinant2x2(updatedF);
	if (
		!finiteVec4(updatedF) ||
		!finiteFloat(updatedPlasticVolume) ||
		updatedPlasticVolume < SNOW_MIN_PLASTIC_VOLUME ||
		updatedPlasticVolume > SNOW_MAX_PLASTIC_VOLUME
	) {
		atomicOr(&stateError[0], ERROR_G2P);
		return;
	}
	if (!finiteFloat(updatedDeterminant) || updatedDeterminant <= 0.0) {
		recordProjectedDeformationFailure(particleIndex, updatedF);
		atomicOr(&stateError[0], ERROR_PROJECTED_DEFORMATION);
		return;
	}

	let boundedX = confineAxis(
		updatedPosition.x,
		velocity.x,
		params.gravityAndDomain.z,
	);
	let boundedY = confineAxis(
		updatedPosition.y,
		velocity.y,
		params.gravityAndDomain.w,
	);
	var projectedPosition = vec2<f32>(boundedX.x, boundedY.x);
	if (isLiquidParticle) {
		let particleRadius = sqrt(referenceVolume * updatedDeterminant / 3.14159265359);
		if (!finiteFloat(particleRadius)) {
			atomicMin(&stateError[1], particleIndex);
			atomicOr(&stateError[0], ERROR_G2P);
			return;
		}
		projectedPosition = projectLiquidFromTriangles(projectedPosition, particleRadius);
	}
	let finalX = confineAxis(
		projectedPosition.x,
		boundedX.y,
		params.gravityAndDomain.z,
	);
	let finalY = confineAxis(
		projectedPosition.y,
		boundedY.y,
		params.gravityAndDomain.w,
	);
	var updatedParticle = particle;
	updatedParticle.position = vec2<f32>(finalX.x, finalY.x);
	updatedParticle.velocity = vec2<f32>(finalX.y, finalY.y);
	updatedParticle.c = updatedC;
	updatedParticle.f = updatedF;
	updatedParticle.plasticVolume = updatedPlasticVolume;
	particlesOut[particleIndex] = updatedParticle;
	if (params.counts.w == 0u) {
		validateCflParticle(updatedParticle, particleIndex);
	}
}

fn validateCflParticle(particle: Particle, particleIndex: u32) {
	if (
		particleIndex >= params.counts.x ||
		params.cflBounds.z < 0.5 ||
		atomicLoad(&stateError[0]) != 0u
	) {
		return;
	}

	if (particleMaterialModel(particle) == MODEL_REMOVED) {
		return;
	}
	let speed = length(particle.velocity);
	let waveSpeed = particleWaveSpeedBound(particle);
	// The plan certifies (waveSpeedBound + velocityLimit) * microDt <= courant * h.
	// Checking the sum enforces that CFL condition without rejecting slack trades.
	if (
		!finiteVec2(particle.velocity) ||
		!finiteFloat(speed) ||
		!finiteFloat(waveSpeed) ||
		speed + waveSpeed > params.cflBounds.x + params.cflBounds.y
	) {
		let previousClaim = atomicOr(&stateError[6], 3u);
		if (previousClaim == 0u) {
			atomicStore(&stateError[1], particleIndex);
			atomicStore(&stateError[2], bitcast<u32>(speed));
			atomicStore(&stateError[3], bitcast<u32>(waveSpeed));
			atomicStore(&stateError[4], bitcast<u32>(params.cflBounds.y));
			atomicStore(&stateError[5], bitcast<u32>(params.cflBounds.x));
		}
		atomicOr(&stateError[0], ERROR_CFL_BOUND);
	}
}

@compute @workgroup_size(64)
fn validateCflParticles(@builtin(global_invocation_id) invocation: vec3<u32>) {
	if (invocation.x < params.counts.x) {
		validateCflParticle(particlesIn[invocation.x], invocation.x);
	}
}

@compute @workgroup_size(64)
fn measureParticleSpeedPartials(
	@builtin(workgroup_id) workgroup: vec3<u32>,
	@builtin(local_invocation_id) local: vec3<u32>,
) {
	let particleIndex = workgroup.x * 64u + local.x;
	var maximumSpeed = 0.0;
	var maximumWaveSpeed = 0.0;
	if (particleIndex < params.counts.x) {
		let particle = particlesIn[particleIndex];
		if (particleMaterialModel(particle) != MODEL_REMOVED) {
			let speed = length(particle.velocity);
			maximumSpeed = select(3.402823466e38, speed, finiteFloat(speed));
			let waveSpeed = particleWaveSpeedBound(particle);
			maximumWaveSpeed = select(3.402823466e38, waveSpeed, finiteFloat(waveSpeed));
		}
	}
	cflSpeedReduction[local.x] = maximumSpeed;
	cflWaveSpeedReduction[local.x] = maximumWaveSpeed;
	workgroupBarrier();

	var stride = 32u;
	loop {
		if (stride == 0u) {
			break;
		}
		if (local.x < stride) {
			cflSpeedReduction[local.x] = max(
				cflSpeedReduction[local.x],
				cflSpeedReduction[local.x + stride],
			);
			cflWaveSpeedReduction[local.x] = max(
				cflWaveSpeedReduction[local.x],
				cflWaveSpeedReduction[local.x + stride],
			);
		}
		workgroupBarrier();
		stride = stride / 2u;
	}
	if (local.x == 0u) {
		// Speed partials occupy the first half and wave-speed partials the second half.
		let waveOffset = arrayLength(&cflSpeedPartials) / 2u;
		cflSpeedPartials[workgroup.x] = cflSpeedReduction[0];
		cflSpeedPartials[waveOffset + workgroup.x] = cflWaveSpeedReduction[0];
	}
}

@compute @workgroup_size(64)
fn reduceParticleSpeedPartials(
	@builtin(local_invocation_id) local: vec3<u32>,
) {
	let partialCount = (params.counts.x + 63u) / 64u;
	let waveOffset = arrayLength(&cflSpeedPartials) / 2u;
	var maximumSpeed = 0.0;
	var maximumWaveSpeed = 0.0;
	var partialIndex = local.x;
	loop {
		if (partialIndex >= partialCount) {
			break;
		}
		maximumSpeed = max(maximumSpeed, cflSpeedPartials[partialIndex]);
		maximumWaveSpeed = max(maximumWaveSpeed, cflSpeedPartials[waveOffset + partialIndex]);
		partialIndex = partialIndex + 64u;
	}
	cflSpeedReduction[local.x] = maximumSpeed;
	cflWaveSpeedReduction[local.x] = maximumWaveSpeed;
	workgroupBarrier();

	var stride = 32u;
	loop {
		if (stride == 0u) {
			break;
		}
		if (local.x < stride) {
			cflSpeedReduction[local.x] = max(
				cflSpeedReduction[local.x],
				cflSpeedReduction[local.x + stride],
			);
			cflWaveSpeedReduction[local.x] = max(
				cflWaveSpeedReduction[local.x],
				cflWaveSpeedReduction[local.x + stride],
			);
		}
		workgroupBarrier();
		stride = stride / 2u;
	}
	if (local.x == 0u) {
		cflMaximumSpeed[0] = cflSpeedReduction[0];
		cflMaximumSpeed[1] = cflWaveSpeedReduction[0];
	}
}

@compute @workgroup_size(64)
fn applyTriangleContactImpulses(
	@builtin(workgroup_id) workgroup: vec3<u32>,
	@builtin(local_invocation_index) localIndex: u32,
	@builtin(num_workgroups) numWorkgroups: vec3<u32>,
) {
	let workgroupCount = numWorkgroups.x * numWorkgroups.y;
	var bodyIndex = workgroup.x + workgroup.y * numWorkgroups.x;
	loop {
		if (bodyIndex >= params.counts.w) {
			break;
		}
		if (localIndex == 0u) {
			var body = TriangleContactImpulseBody(
				vec2<i32>(0),
				vec2<i32>(0),
				0u,
				0u,
			);
			if (atomicLoad(&stateError[0]) == 0u) {
				let bodyStart = bondedBodyStarts[bodyIndex];
				if (
					bodyStart + 2u >= params.counts.x ||
					bondedTriangleVertexMarker(particlesIn[bodyStart]) != 1u ||
					bondedTriangleVertexMarker(particlesIn[bodyStart + 1u]) != 2u ||
					bondedTriangleVertexMarker(particlesIn[bodyStart + 2u]) != 3u
				) {
					atomicMin(&stateError[1], bodyStart);
					atomicOr(&stateError[0], ERROR_TRIANGLE_BOND);
				} else {
					let first = particlesIn[bodyStart].position;
					let second = particlesIn[bodyStart + 1u].position;
					let third = particlesIn[bodyStart + 2u].position;
					let minimum = min(first, min(second, third)) -
						vec2<f32>(params.bonding.w);
					let maximum = max(first, max(second, third)) +
						vec2<f32>(params.bonding.w);
					body.minimumNode = clamp(
						vec2<i32>(floor(minimum / params.physical.x)),
						vec2<i32>(-1),
						vec2<i32>(i32(params.grid.x + 1u), i32(params.grid.y + 1u)),
					);
					body.maximumNode = clamp(
						vec2<i32>(ceil(maximum / params.physical.x)),
						vec2<i32>(-1),
						vec2<i32>(i32(params.grid.x + 1u), i32(params.grid.y + 1u)),
					);
					body.bodyStart = bodyStart;
					body.valid = 1u;
				}
			}
			triangleContactImpulseBody = body;
		}
		workgroupBarrier();

		let body = triangleContactImpulseBody;
		var impulseFirst = vec2<f32>(0.0, 0.0);
		var impulseSecond = vec2<f32>(0.0, 0.0);
		var impulseThird = vec2<f32>(0.0, 0.0);
		if (body.valid != 0u) {
			let nodeWidth = u32(body.maximumNode.x - body.minimumNode.x + 1);
			let nodeHeight = u32(body.maximumNode.y - body.minimumNode.y + 1);
			let nodeCount = nodeWidth * nodeHeight;
			var nodeIndex = localIndex;
			loop {
				if (nodeIndex >= nodeCount) {
					break;
				}
				let node = vec2<i32>(
					body.minimumNode.x + i32(nodeIndex % nodeWidth),
					body.minimumNode.y + i32(nodeIndex / nodeWidth),
				);
				let field = triangleFieldNodes[gridIndex(node)];
				if (field.bodyStartPlusOne == body.bodyStart + 1u) {
					let firstWeight = 1.0 - field.barycentric.x - field.barycentric.y;
					impulseFirst += firstWeight * field.impulse;
					impulseSecond += field.barycentric.x * field.impulse;
					impulseThird += field.barycentric.y * field.impulse;
				}
				nodeIndex += 64u;
			}
		}
		triangleContactImpulseFirst[localIndex] = impulseFirst;
		triangleContactImpulseSecond[localIndex] = impulseSecond;
		triangleContactImpulseThird[localIndex] = impulseThird;
		workgroupBarrier();

		var stride = 32u;
		loop {
			if (stride == 0u) {
				break;
			}
			if (localIndex < stride) {
				triangleContactImpulseFirst[localIndex] +=
					triangleContactImpulseFirst[localIndex + stride];
				triangleContactImpulseSecond[localIndex] +=
					triangleContactImpulseSecond[localIndex + stride];
				triangleContactImpulseThird[localIndex] +=
					triangleContactImpulseThird[localIndex + stride];
			}
			workgroupBarrier();
			stride = stride / 2u;
		}

		if (
			localIndex == 0u &&
			body.valid != 0u &&
			atomicLoad(&stateError[0]) == 0u
		) {
			let inverseMass = 1.0 / params.physical.y;
			let firstVelocity =
				particlesOut[body.bodyStart].velocity +
				inverseMass * triangleContactImpulseFirst[0];
			let secondVelocity =
				particlesOut[body.bodyStart + 1u].velocity +
				inverseMass * triangleContactImpulseSecond[0];
			let thirdVelocity =
				particlesOut[body.bodyStart + 2u].velocity +
				inverseMass * triangleContactImpulseThird[0];
			if (
				!finiteVec2(firstVelocity) ||
				!finiteVec2(secondVelocity) ||
				!finiteVec2(thirdVelocity)
			) {
				atomicMin(&stateError[1], body.bodyStart);
				atomicOr(&stateError[0], ERROR_TRIANGLE_CONTACT);
			} else {
				particlesOut[body.bodyStart].velocity = firstVelocity;
				particlesOut[body.bodyStart + 1u].velocity = secondVelocity;
				particlesOut[body.bodyStart + 2u].velocity = thirdVelocity;
			}
		}
		workgroupBarrier();
		bodyIndex += workgroupCount;
	}
}

@compute @workgroup_size(64)
fn solveBondedTriangles(@builtin(global_invocation_id) invocation: vec3<u32>) {
	let bodyIndex = invocation.x;
	if (bodyIndex >= params.counts.w || atomicLoad(&stateError[0]) != 0u) {
		return;
	}
	let bodyStart = bondedBodyStarts[bodyIndex];
	if (
		bodyStart + 2u >= params.counts.x ||
		bondedTriangleVertexMarker(particlesIn[bodyStart]) != 1u ||
		bondedTriangleVertexMarker(particlesIn[bodyStart + 1u]) != 2u ||
		bondedTriangleVertexMarker(particlesIn[bodyStart + 2u]) != 3u
	) {
		atomicMin(&stateError[1], bodyStart);
		atomicOr(&stateError[0], ERROR_TRIANGLE_BOND);
		return;
	}
	var first = particlesOut[bodyStart];
	var second = particlesOut[bodyStart + 1u];
	var third = particlesOut[bodyStart + 2u];
	let originalFirst = first.position;
	let originalSecond = second.position;
	let originalThird = third.position;
	let originalOffsets = array<vec2<f32>, 3>(
		vec2<f32>(0.0, 0.0),
		originalSecond - originalFirst,
		originalThird - originalFirst,
	);
	var firstOffset = originalOffsets[0];
	var secondOffset = originalOffsets[1];
	var thirdOffset = originalOffsets[2];
	let dt = params.physical.w;
	let inverseDt = 1.0 / dt;
	let stepRatio = dt / params.cflBounds.w;
	let bondStiffness =
		min(params.bonding.y * stepRatio * stepRatio, 1.0);
	for (
		var iteration = 0u;
		iteration < BONDED_TRIANGLE_SOLVER_ITERATIONS;
		iteration += 1u
	) {
		let firstEdge = bondEdgeCorrection(
			firstOffset,
			secondOffset,
			params.bonding.x,
			bondStiffness,
		);
		if (firstEdge.z == 0.0) {
			atomicMin(&stateError[1], bodyStart);
			atomicOr(&stateError[0], ERROR_TRIANGLE_BOND);
			return;
		}
		firstOffset += firstEdge.xy;
		secondOffset -= firstEdge.xy;

		let secondEdge = bondEdgeCorrection(
			secondOffset,
			thirdOffset,
			params.bonding.x,
			bondStiffness,
		);
		if (secondEdge.z == 0.0) {
			atomicMin(&stateError[1], bodyStart);
			atomicOr(&stateError[0], ERROR_TRIANGLE_BOND);
			return;
		}
		secondOffset += secondEdge.xy;
		thirdOffset -= secondEdge.xy;

		let thirdEdge = bondEdgeCorrection(
			thirdOffset,
			firstOffset,
			params.bonding.x,
			bondStiffness,
		);
		if (thirdEdge.z == 0.0) {
			atomicMin(&stateError[1], bodyStart);
			atomicOr(&stateError[0], ERROR_TRIANGLE_BOND);
			return;
		}
		thirdOffset += thirdEdge.xy;
		firstOffset -= thirdEdge.xy;
	}

	let bondedOffsets = array<vec2<f32>, 3>(
		firstOffset,
		secondOffset,
		thirdOffset,
	);
	let originalPositions = array<vec2<f32>, 3>(
		originalFirst,
		originalSecond,
		originalThird,
	);
	var particles = array<Particle, 3>(first, second, third);
	for (var vertex = 0u; vertex < 3u; vertex += 1u) {
		let displacement = bondedOffsets[vertex] - originalOffsets[vertex];
		let position = originalPositions[vertex] + displacement;
		let velocity =
			particles[vertex].velocity +
			displacement * inverseDt;
		let boundedX = confineAxis(
			position.x,
			velocity.x,
			params.gravityAndDomain.z,
		);
		let boundedY = confineAxis(
			position.y,
			velocity.y,
			params.gravityAndDomain.w,
		);
		particles[vertex].position = vec2<f32>(boundedX.x, boundedY.x);
		particles[vertex].velocity = vec2<f32>(boundedX.y, boundedY.y);
		if (
			!finiteVec2(particles[vertex].position) ||
			!finiteVec2(particles[vertex].velocity)
		) {
			atomicMin(&stateError[1], bodyStart);
			atomicOr(&stateError[0], ERROR_TRIANGLE_CONTACT);
			return;
		}
	}
	particlesOut[bodyStart] = particles[0];
	particlesOut[bodyStart + 1u] = particles[1];
	particlesOut[bodyStart + 2u] = particles[2];
}

@compute @workgroup_size(64)
fn applyTrianglePairContacts(@builtin(global_invocation_id) invocation: vec3<u32>) {
	let bodyIndex = invocation.x;
	if (bodyIndex >= params.counts.w || atomicLoad(&stateError[0]) != 0u) {
		return;
	}
	let bodyStart = bondedBodyStarts[bodyIndex];
	if (
		bodyStart + 2u >= params.counts.x ||
		bondedTriangleVertexMarker(particlesOut[bodyStart]) != 1u ||
		bondedTriangleVertexMarker(particlesOut[bodyStart + 1u]) != 2u ||
		bondedTriangleVertexMarker(particlesOut[bodyStart + 2u]) != 3u
	) {
		atomicMin(&stateError[1], bodyStart);
		atomicOr(&stateError[0], ERROR_TRIANGLE_BOND);
		return;
	}
	let bodyVelocity = triangleContactStates[bodyIndex].velocity;
	let bodyContactCount = atomicLoad(&triangleContactStates[bodyIndex].contactCount);
	let objectId = particleObjectIds[bodyStart];
	let bodyMass = 3.0 * params.physical.y;
	var collisionVelocityDelta = vec2<f32>(0.0, 0.0);
	var otherIndex = 0u;
	var fallbackIndex = 0u;
	var candidateWordIndex = 0u;
	var candidateWord = 0u;
	let candidateWordCount =
		(params.counts.w + TRIANGLE_PAIR_CONTACT_CANDIDATE_WORD_BITS - 1u) /
		TRIANGLE_PAIR_CONTACT_CANDIDATE_WORD_BITS;
	// Exact cached contacts are visited in ascending body order; larger body sets
	// retain the uncached full scan without imposing a candidate cap.
	loop {
		if (bodyContactCount == 0u) {
			break;
		}
		if (params.fracture.w != 0u) {
			if (candidateWord == 0u) {
				if (candidateWordIndex >= candidateWordCount) {
					break;
				}
				candidateWord = atomicLoad(
					&trianglePairContactCandidates[
						bodyIndex * candidateWordCount + candidateWordIndex
					],
				);
				if (candidateWord == 0u) {
					candidateWordIndex += 1u;
					continue;
				}
			}
			otherIndex =
				candidateWordIndex * TRIANGLE_PAIR_CONTACT_CANDIDATE_WORD_BITS +
				countTrailingZeros(candidateWord);
			candidateWord = candidateWord & (candidateWord - 1u);
			if (candidateWord == 0u) {
				candidateWordIndex += 1u;
			}
		} else {
			if (fallbackIndex >= params.counts.w) {
				break;
			}
			otherIndex = fallbackIndex;
			fallbackIndex += 1u;
			if (otherIndex == bodyIndex) {
				continue;
			}
		}
		var contact = vec3<f32>(0.0);
		if (params.fracture.w != 0u) {
			let firstIndex = min(bodyIndex, otherIndex);
			let secondIndex = max(bodyIndex, otherIndex);
			let cacheIndex = firstIndex * params.counts.w + secondIndex;
			let cachedContact = trianglePairContactCache[cacheIndex].xyz;
			// Avoid peer particle loads for the usual cached non-contact pair.
			if (cachedContact.z <= 0.0) {
				continue;
			}
			contact = vec3<f32>(
				select(-cachedContact.xy, cachedContact.xy, bodyIndex < otherIndex),
				cachedContact.z
			);
		}
		let otherStart = bondedBodyStarts[otherIndex];
		if (
			otherStart + 2u >= params.counts.x ||
			bondedTriangleVertexMarker(particlesOut[otherStart]) != 1u ||
			bondedTriangleVertexMarker(particlesOut[otherStart + 1u]) != 2u ||
			bondedTriangleVertexMarker(particlesOut[otherStart + 2u]) != 3u
		) {
			atomicMin(&stateError[1], otherStart);
			atomicOr(&stateError[0], ERROR_TRIANGLE_BOND);
			return;
		}
		if (particleObjectIds[otherStart] == objectId) {
			continue;
		}
		if (params.fracture.w == 0u) {
			contact = triangleBodyContact(bodyIndex, otherIndex);
			if (contact.z <= 0.0) {
				continue;
			}
		}
		let otherVelocity = triangleContactStates[otherIndex].velocity;
		let otherContactCount =
			atomicLoad(&triangleContactStates[otherIndex].contactCount);
		let contactDegree = max(bodyContactCount, otherContactCount);
		if (contactDegree == 0u) {
			atomicMin(&stateError[1], bodyStart);
			atomicOr(&stateError[0], ERROR_TRIANGLE_CONTACT);
			return;
		}
		let contactWeight = 1.0 / f32(contactDegree);
		let relativeNormalVelocity =
			dot(bodyVelocity - otherVelocity, contact.xy);
		if (relativeNormalVelocity < 0.0) {
			let impulseMagnitude =
				-relativeNormalVelocity / (2.0 / bodyMass);
			let impulseWeight =
				TRIANGLE_CONTACT_IMPULSE_RELAXATION * contactWeight;
			collisionVelocityDelta +=
				impulseWeight * impulseMagnitude * contact.xy / bodyMass;
		}
	}

	var particles = array<Particle, 3>(
		particlesOut[bodyStart],
		particlesOut[bodyStart + 1u],
		particlesOut[bodyStart + 2u],
	);
	for (var vertex = 0u; vertex < 3u; vertex += 1u) {
		let position = particles[vertex].position;
		let velocity = particles[vertex].velocity + collisionVelocityDelta;
		let boundedX = confineAxis(
			position.x,
			velocity.x,
			params.gravityAndDomain.z,
		);
		let boundedY = confineAxis(
			position.y,
			velocity.y,
			params.gravityAndDomain.w,
		);
		particles[vertex].position = vec2<f32>(boundedX.x, boundedY.x);
		particles[vertex].velocity = vec2<f32>(boundedX.y, boundedY.y);
		if (
			!finiteVec2(particles[vertex].position) ||
			!finiteVec2(particles[vertex].velocity)
		) {
			atomicMin(&stateError[1], bodyStart);
			atomicOr(&stateError[0], ERROR_TRIANGLE_CONTACT);
			return;
		}
	}
	particlesOut[bodyStart] = particles[0];
	particlesOut[bodyStart + 1u] = particles[1];
	particlesOut[bodyStart + 2u] = particles[2];
}

@compute @workgroup_size(64)
fn updateFractureBonds(@builtin(global_invocation_id) invocation: vec3<u32>) {
	let bondIndex = invocation.x;
	if (
		bondIndex >= params.fracture.y ||
		atomicLoad(&stateError[0]) != 0u
	) {
		return;
	}
	var bond = fractureBonds[bondIndex];
	let firstParticle = bond.endpoints.x;
	let secondParticle = bond.endpoints.y;
	if (
		firstParticle >= params.fracture.x ||
		secondParticle >= params.fracture.x ||
		firstParticle >= params.counts.x ||
		secondParticle >= params.counts.x ||
		!finiteFloat(bond.restLength) ||
		bond.restLength <= 0.0 ||
		!finiteFloat(bond.failureStrain) ||
		bond.failureStrain <= 0.0
	) {
		atomicMin(&stateError[1], min(firstParticle, secondParticle));
		atomicOr(&stateError[0], ERROR_FRACTURE_BOND);
		return;
	}
	if (bond.broken != 0u) {
		bond.damage = 1.0;
		fractureBonds[bondIndex] = bond;
		return;
	}
	let separation =
		particlesOut[secondParticle].position - particlesOut[firstParticle].position;
	let distance = length(separation);
	if (!finiteFloat(distance)) {
		atomicMin(&stateError[1], firstParticle);
		atomicOr(&stateError[0], ERROR_FRACTURE_BOND);
		return;
	}
	let tensileStrain = max(0.0, (distance - bond.restLength) / bond.restLength);
	bond.damage = max(bond.damage, min(1.0, tensileStrain / bond.failureStrain));
	if (tensileStrain >= bond.failureStrain) {
		bond.damage = 1.0;
		bond.broken = 1u;
	}
	fractureBonds[bondIndex] = bond;
}

@compute @workgroup_size(64)
fn applyFractureParticleDamage(@builtin(global_invocation_id) invocation: vec3<u32>) {
	let particleIndex = invocation.x;
	if (
		particleIndex >= params.fracture.x ||
		particleIndex >= params.counts.x ||
		atomicLoad(&stateError[0]) != 0u
	) {
		return;
	}
	let firstOffset = fractureBondTopology[particleIndex];
	let nextOffset = fractureBondTopology[particleIndex + 1u];
	if (nextOffset < firstOffset || nextOffset > params.fracture.z) {
		atomicMin(&stateError[1], particleIndex);
		atomicOr(&stateError[0], ERROR_FRACTURE_BOND);
		return;
	}
	var particle = particlesOut[particleIndex];
	if (particleMaterialModel(particle) != MODEL_NEO_HOOKEAN) {
		return;
	}
	var damage = clamp(particle.damage, 0.0, 1.0);
	let incidenceBase = params.fracture.x + 1u;
	for (var incidence = firstOffset; incidence < nextOffset; incidence = incidence + 1u) {
		let bondIndex = fractureBondTopology[incidenceBase + incidence];
		if (bondIndex >= params.fracture.y) {
			atomicMin(&stateError[1], particleIndex);
			atomicOr(&stateError[0], ERROR_FRACTURE_BOND);
			return;
		}
		damage = max(damage, fractureBonds[bondIndex].damage);
	}
	particle.damage = damage;
	particlesOut[particleIndex] = particle;
}

@compute @workgroup_size(64)
fn removeParticlesInOutlet(@builtin(global_invocation_id) invocation: vec3<u32>) {
	let particleIndex = invocation.x;
	if (particleIndex >= params.counts.x) {
		return;
	}
	var particle = particlesIn[particleIndex];
	let model = particleMaterialModel(particle);
	if (model == MODEL_REMOVED) {
		particlesOut[particleIndex] = particle;
		return;
	}
	let position = particle.position;
	let bounds = outletParams.bounds;
	if (
		(model == MODEL_WATER || model == MODEL_OIL) &&
		position.x >= bounds.x &&
		position.y >= bounds.y &&
		position.x <= bounds.z &&
		position.y <= bounds.w
	) {
		particle.materialTag =
			(particle.materialTag & ~PARTICLE_MODEL_MASK) | MODEL_REMOVED;
		atomicAdd(&outletRemovalCounter[0], 1u);
	}
	particlesOut[particleIndex] = particle;
}

@compute @workgroup_size(64)
fn commitParticles(@builtin(global_invocation_id) invocation: vec3<u32>) {
	let particleIndex = invocation.x;
	if (particleIndex >= params.counts.x) {
		return;
	}
	if (atomicLoad(&stateError[0]) != 0u) {
		particlesOut[particleIndex] = particlesIn[particleIndex];
		return;
	}
	if (particleIndex == 0u && params.cflBounds.z >= 0.5) {
		atomicAdd(&cflStepProgress[0], 1u);
	}
}

fn mirroredNodeCoordinate(coordinate: i32, extent: i32) -> i32 {
	if (coordinate < 0) {
		return -coordinate;
	}
	if (coordinate > extent) {
		return 2 * extent - coordinate;
	}
	return coordinate;
}

// Fraction of a node's quadratic B-spline support that lies inside the box.
fn nodeSupportFraction(coordinate: i32, extent: i32) -> f32 {
	if (coordinate == 0 || coordinate == extent) {
		return 0.5;
	}
	if (coordinate == 1 || coordinate == extent - 1) {
		return 47.0 / 48.0;
	}
	return 1.0;
}

// Grid-scale liquid fill and its gradient (grid units), with walls treated as mirrors so
// only free surfaces, not walls, read as partially filled.
fn wallMirroredLiquidFill(position: vec2<f32>) -> vec3<f32> {
	let gridPosition = position / params.physical.x;
	let base = vec2<i32>(floor(gridPosition - vec2<f32>(0.5, 0.5)));
	let fraction = gridPosition - vec2<f32>(base);
	let weightsX = quadraticWeights(fraction.x);
	let weightsY = quadraticWeights(fraction.y);
	let slopesX = vec3<f32>(fraction.x - 1.5, 2.0 - 2.0 * fraction.x, fraction.x - 0.5);
	let slopesY = vec3<f32>(fraction.y - 1.5, 2.0 - 2.0 * fraction.y, fraction.y - 0.5);
	let cellArea = params.physical.x * params.physical.x;
	var result = vec3<f32>(0.0, 0.0, 0.0);
	for (var oy = 0u; oy < 3u; oy = oy + 1u) {
		for (var ox = 0u; ox < 3u; ox = ox + 1u) {
			let node = base + vec2<i32>(i32(ox), i32(oy));
			let mirrored = vec2<i32>(
				mirroredNodeCoordinate(node.x, i32(params.grid.x)),
				mirroredNodeCoordinate(node.y, i32(params.grid.y)),
			);
			let nodeIndex = gridIndex(mirrored);
			let support =
				nodeSupportFraction(mirrored.x, i32(params.grid.x)) *
				nodeSupportFraction(mirrored.y, i32(params.grid.y));
			let nodeFill =
				(gridNodes[nodeIndex].waterVolume + gridNodes[nodeIndex].oilVolume) /
				(cellArea * support);
			result = result + nodeFill * vec3<f32>(
				weightsX[ox] * weightsY[oy],
				slopesX[ox] * weightsY[oy],
				weightsX[ox] * slopesY[oy],
			);
		}
	}
	return result;
}

// Experimental sub-cell redistribution, run once per batch after the final microstep.
// Liquid pairs closer than a fraction of their spacing are pushed apart (Jacobi, no attraction,
// so free surfaces are not diffused). Wall mirror images keep particles off the walls.
// Neighbors come from the nearest node's stencil list, which covers every particle within one cell.
@compute @workgroup_size(64)
fn separateLiquidParticles(@builtin(global_invocation_id) invocation: vec3<u32>) {
	let particleIndex = invocation.x;
	if (particleIndex >= params.counts.x || atomicLoad(&stateError[0]) != 0u) {
		return;
	}
	let particle = particlesIn[particleIndex];
	var updated = particle;
	let model = particleMaterialModel(particle);
	let separation = params.liquidCorrection.y;
	let strength = params.liquidCorrection.z;
	if ((model == MODEL_WATER || model == MODEL_OIL) && separation > 0.0 && strength > 0.0) {
		let ownSpacing = sqrt(
			particleReferenceVolume(particle) * max(determinant2x2(particle.f), 0.0),
		);
		let domain = params.gravityAndDomain.zw;
		let nearestWall = select(domain, vec2<f32>(0.0, 0.0), particle.position < 0.5 * domain);
		var sharesGridNodes = false;
		let node = vec2<i32>(round(particle.position / params.physical.x));
		if (
			!finiteFloat(ownSpacing) ||
			node.x < -1 ||
			node.y < -1 ||
			node.x > i32(params.grid.x + 1u) ||
			node.y > i32(params.grid.y + 1u)
		) {
			atomicMin(&stateError[1], particleIndex);
			atomicOr(&stateError[0], ERROR_STENCIL);
			return;
		}
		var displacement = vec2<f32>(0.0, 0.0);
		var entry = atomicLoad(&bucketHeads[gridIndex(node)]);
		var visited = 0u;
		loop {
			if (entry == -1) {
				break;
			}
			if (entry < -1 || visited >= params.counts.x || u32(entry) >= params.counts.z) {
				atomicOr(&stateError[0], ERROR_STENCIL);
				return;
			}
			let pairIndex = u32(entry);
			let neighborIndex = pairIndex / 9u;
			let neighbor = particlesIn[neighborIndex];
			let neighborModel = particleMaterialModel(neighbor);
			if (neighborModel == MODEL_WATER || neighborModel == MODEL_OIL) {
				let neighborSpacing = sqrt(
					particleReferenceVolume(neighbor) * max(determinant2x2(neighbor.f), 0.0),
				);
				let restDistance = separation * 0.5 * (ownSpacing + neighborSpacing);
				for (var mirror = 0u; mirror < 4u; mirror = mirror + 1u) {
					if (mirror == 0u && neighborIndex == particleIndex) {
						continue;
					}
					let mirrorX = mirror == 1u || mirror == 3u;
					let mirrorY = mirror == 2u || mirror == 3u;
					let center = vec2<f32>(
						select(neighbor.position.x, 2.0 * nearestWall.x - neighbor.position.x, mirrorX),
						select(neighbor.position.y, 2.0 * nearestWall.y - neighbor.position.y, mirrorY),
					);
					let offset = particle.position - center;
					let distance = length(offset);
					sharesGridNodes = sharesGridNodes || mirror == 0u;
					if (distance < restDistance) {
						var direction = vec2<f32>(
							select(-1.0, 1.0, particleIndex > neighborIndex),
							0.0,
						);
						if (distance > 1e-6 * restDistance) {
							direction = offset / distance;
						}
						displacement = displacement + 0.5 * (restDistance - distance) * direction;
					}
				}
			}
			entry = bucketNext[pairIndex];
			visited = visited + 1u;
		}
		var shift = strength * displacement;
		// Near a free surface, never push outward: the grid cannot pull such particles back.
		let fill = wallMirroredLiquidFill(particle.position);
		let fillGradientLength = length(fill.yz);
		if (fill.x < LIQUID_SEPARATION_INTERIOR_FILL && fillGradientLength > 1e-6) {
			let outward = -fill.yz / fillGradientLength;
			let outwardShift = dot(shift, outward);
			if (outwardShift > 0.0) {
				shift = shift - outwardShift * outward;
			}
		}
		// Sparse particles above the liquid share grid nodes with it and are held up by those
		// node velocities (numerical adhesion); let them fall from rest over the batch.
		let gravity = params.gravityAndDomain.xy;
		if (sharesGridNodes && fill.x < LIQUID_SPRAY_FILL && dot(fill.yz, gravity) > 0.0) {
			let batchSeconds = params.liquidSeparation.x;
			shift = shift + 0.5 * gravity * batchSeconds * batchSeconds;
		}
		let maximumShift = LIQUID_SEPARATION_MAX_STEP * ownSpacing;
		let shiftLength = length(shift);
		if (shiftLength > maximumShift) {
			shift = shift * (maximumShift / shiftLength);
		}
		let shiftedPosition = clamp(particle.position + shift, vec2<f32>(0.0, 0.0), domain);
		let applied = shiftedPosition - particle.position;
		updated.position = shiftedPosition;
		// Stay on the local APIC velocity field: v(x + d) = v + C d.
		updated.velocity = particle.velocity + vec2<f32>(
			particle.c.x * applied.x + particle.c.y * applied.y,
			particle.c.z * applied.x + particle.c.w * applied.y,
		);
		if (!finiteVec2(updated.position) || !finiteVec2(updated.velocity)) {
			atomicMin(&stateError[1], particleIndex);
			atomicOr(&stateError[0], ERROR_G2P);
			return;
		}
	}
	particlesOut[particleIndex] = updated;
}

// Counts the final fused microstep once its G2P completed without an error.
@compute @workgroup_size(1)
fn commitFusedProgress() {
	if (atomicLoad(&stateError[0]) == 0u && params.cflBounds.z >= 0.5) {
		atomicAdd(&cflStepProgress[0], 1u);
	}
}

@compute @workgroup_size(1)
fn pickParticle() {
	let point = pickParams.pointAndRadius.xy;
	let radiusSquared =
		pickParams.pointAndRadius.z * pickParams.pointAndRadius.z;
	var closestIndex = 0xffffffffu;
	var closestDistance = radiusSquared;

	for (var index = 0u; index < pickParams.countAndPadding.x; index = index + 1u) {
		if (particleMaterialModel(particlesIn[index]) == MODEL_REMOVED) {
			continue;
		}
		let position = particlesIn[index].position;
		let offset = position - point;
		let distanceSquared = dot(offset, offset);
		if (
			distanceSquared <= radiusSquared &&
			(closestIndex == 0xffffffffu || distanceSquared < closestDistance)
		) {
			closestDistance = distanceSquared;
			closestIndex = index;
		}
	}

	pickResult[0] = closestIndex;
	if (closestIndex == 0xffffffffu) {
		pickResult[1] = 0u;
		pickResult[2] = 0u;
		pickResult[3] = 0u;
		return;
	}

	let position = particlesIn[closestIndex].position;
	pickResult[1] = bitcast<u32>(position.x);
	pickResult[2] = bitcast<u32>(position.y);
	pickResult[3] = particleObjectIds[closestIndex];
}

@compute @workgroup_size(64)
fn cloneObject(@builtin(global_invocation_id) invocation: vec3<u32>) {
	let localIndex = invocation.x;
	if (localIndex >= cloneParams.rangeAndObjectId.y) {
		return;
	}

	let sourceIndex = cloneParams.rangeAndObjectId.x + localIndex;
	let destinationIndex = cloneParams.rangeAndObjectId.z + localIndex;
	var particle = cloneParticles[sourceIndex];
	particle.position = clamp(
		particle.position + cloneParams.offsetAndDomain.xy,
		vec2<f32>(0.0, 0.0),
		cloneParams.offsetAndDomain.zw,
	);
	cloneParticles[destinationIndex] = particle;
	cloneObjectIds[destinationIndex] = cloneParams.rangeAndObjectId.w;
	if (
		localIndex % 3u == 0u &&
		localIndex / 3u < cloneParams.bondRangeAndCapacity.x
	) {
		let bodyListIndex =
			cloneParams.bondRangeAndCapacity.y + localIndex / 3u;
		if (bodyListIndex < cloneParams.bondRangeAndCapacity.z) {
			bondedBodyStarts[bodyListIndex] = destinationIndex;
		}
	}
}
`;

const MLS_MPM_RENDER_TEMPLATE = /* wgsl */ `
struct Particle {
	position: vec2<f32>,
	velocity: vec2<f32>,
	c: vec4<f32>,
	f: vec4<f32>,
	plasticVolume: f32,
	materialTag: u32,
	volume: f32,
	damage: f32,
}

const MODEL_NEO_HOOKEAN: u32 = 0u;
const MODEL_SNOW: u32 = 1u;
const MODEL_WATER: u32 = 2u;
const MODEL_OIL: u32 = 3u;
const MODEL_POWDER: u32 = 4u;
const MODEL_REMOVED: u32 = 7u;
const PARTICLE_MODEL_MASK: u32 = 7u;
//#if FLUID_PALETTE
const PARTICLE_MATERIAL_ID_SHIFT: u32 = 5u;
const FLUID_CHANNELS: u32 = 3u;
//#endif

struct RenderParams {
	domainAndRadius: vec4<f32>,
	particleVolume: vec4<f32>,
//#if FLUID_PALETTE
	// Liquid view: colour of each density channel, and the material-table index that owns it
	// (0xffffffff leaves channel 0 to the water model and channel 1 to the oil model).
	fluidColors: array<vec4<f32>, 3>,
	fluidMaterialIds: vec4<u32>,
//#endif
}

struct SurfaceRenderParams {
	grid: vec4<u32>,
	domainAndCell: vec4<f32>,
}

@group(0) @binding(0) var<storage, read> particles: array<Particle>;
@group(0) @binding(1) var<uniform> params: RenderParams;
@group(0) @binding(2) var<storage, read> surfaceFields: array<vec2<f32>>;
@group(0) @binding(3) var<uniform> surfaceParams: SurfaceRenderParams;
@group(0) @binding(4) var<storage, read> bondedBodyStarts: array<u32>;
@group(0) @binding(5) var fluidDensity: texture_2d<f32>;

const PARTICLE_MARKER_REFERENCE_AREA: f32 = ${MPM_PARTICLE_MARKER_REFERENCE_AREA};
const PARTICLE_MARKER_AREA_SCALE: f32 = 2.0;

fn particleMaterialModel(particle: Particle) -> u32 {
	return particle.materialTag & PARTICLE_MODEL_MASK;
}

//#if FLUID_PALETTE
// Density channel of a liquid particle: its palette entry, else its model.
fn fluidChannel(particle: Particle) -> u32 {
	var channel = select(0u, 1u, particleMaterialModel(particle) == MODEL_OIL);
	let materialId = particle.materialTag >> PARTICLE_MATERIAL_ID_SHIFT;
	for (var entry = 0u; entry < FLUID_CHANNELS; entry = entry + 1u) {
		if (params.fluidMaterialIds[entry] == materialId) {
			channel = entry;
		}
	}
	return channel;
}

//#endif
struct VertexOutput {
	@builtin(position) position: vec4<f32>,
	@location(0) localPosition: vec2<f32>,
	@location(1) materialColor: vec3<f32>,
}

@vertex
fn vertexMain(
	@builtin(vertex_index) vertexIndex: u32,
	@builtin(instance_index) instanceIndex: u32,
) -> VertexOutput {
	let corners = array<vec2<f32>, 6>(
		vec2<f32>(-1.0, -1.0),
		vec2<f32>(1.0, -1.0),
		vec2<f32>(-1.0, 1.0),
		vec2<f32>(-1.0, 1.0),
		vec2<f32>(1.0, -1.0),
		vec2<f32>(1.0, 1.0),
	);
	let local = corners[vertexIndex];
	let particle = particles[instanceIndex];
	let model = particleMaterialModel(particle);
	if (model == MODEL_REMOVED) {
		var hidden: VertexOutput;
		hidden.position = vec4<f32>(2.0, 2.0, 0.0, 1.0);
		hidden.localPosition = local;
		hidden.materialColor = vec3<f32>(0.0, 0.0, 0.0);
		return hidden;
	}
	let isLiquid =
		model == MODEL_WATER ||
		model == MODEL_OIL;
	if (params.domainAndRadius.w > 0.5 && isLiquid) {
		var hidden: VertexOutput;
		hidden.position = vec4<f32>(2.0, 2.0, 0.0, 1.0);
		hidden.localPosition = local;
		hidden.materialColor = vec3<f32>(0.0, 0.0, 0.0);
		return hidden;
	}
	let worldPosition =
		particle.position +
		local *
		params.domainAndRadius.z *
		sqrt(
			select(params.particleVolume.x, particle.volume, particle.volume > 0.0) *
				PARTICLE_MARKER_AREA_SCALE /
				PARTICLE_MARKER_REFERENCE_AREA,
		);
	let clipPosition = vec2<f32>(
		2.0 * worldPosition.x / params.domainAndRadius.x - 1.0,
		1.0 - 2.0 * worldPosition.y / params.domainAndRadius.y,
	);
	var output: VertexOutput;
	output.position = vec4<f32>(clipPosition, 0.0, 1.0);
	output.localPosition = local;
	var materialColor = vec3<f32>(0.28, 0.78, 0.72);
	if (model == MODEL_SNOW) {
		materialColor = vec3<f32>(0.98, 0.56, 0.28);
	} else if (model == MODEL_WATER) {
		materialColor = vec3<f32>(0.18, 0.55, 0.95);
	} else if (model == MODEL_OIL) {
		materialColor = vec3<f32>(0.95, 0.75, 0.22);
	} else if (model == MODEL_POWDER) {
		materialColor = vec3<f32>(0.72, 0.48, 0.3);
	}
//#if FLUID_PALETTE
	if (isLiquid) {
		let channel = fluidChannel(particle);
		if (params.fluidColors[channel].a > 0.5) {
			materialColor = params.fluidColors[channel].rgb;
		}
	}
//#endif
	if (model == MODEL_NEO_HOOKEAN) {
		materialColor = mix(
			materialColor,
			vec3<f32>(0.94, 0.16, 0.13),
			clamp(particle.damage, 0.0, 1.0),
		);
	}
	output.materialColor = materialColor;
	return output;
}

@fragment
fn fragmentMain(input: VertexOutput) -> @location(0) vec4<f32> {
	if (dot(input.localPosition, input.localPosition) > 1.0) {
		discard;
	}
	return vec4<f32>(input.materialColor, 1.0);
}

struct PebbleVertexOutput {
	@builtin(position) position: vec4<f32>,
	@location(0) barycentric: vec3<f32>,
}

@vertex
fn pebbleVertexMain(
	@builtin(vertex_index) vertexIndex: u32,
	@builtin(instance_index) instanceIndex: u32,
) -> PebbleVertexOutput {
	let start = bondedBodyStarts[instanceIndex];
	let particle = particles[start + vertexIndex];
	let worldPosition = particle.position;
	let clipPosition = vec2<f32>(
		2.0 * worldPosition.x / params.domainAndRadius.x - 1.0,
		1.0 - 2.0 * worldPosition.y / params.domainAndRadius.y,
	);
	let barycentricCoordinates = array<vec3<f32>, 3>(
		vec3<f32>(1.0, 0.0, 0.0),
		vec3<f32>(0.0, 1.0, 0.0),
		vec3<f32>(0.0, 0.0, 1.0),
	);
	var output: PebbleVertexOutput;
	output.position = vec4<f32>(clipPosition, 0.0, 1.0);
	output.barycentric = barycentricCoordinates[vertexIndex];
	return output;
}

@fragment
fn pebbleFragmentMain(input: PebbleVertexOutput) -> @location(0) vec4<f32> {
	let edgeDistance = min(
		input.barycentric.x,
		min(input.barycentric.y, input.barycentric.z),
	);
	let fill = smoothstep(0.0, max(fwidth(edgeDistance) * 2.5, 1.0e-5), edgeDistance);
	let outlineColor = vec3<f32>(0.98, 0.78, 0.36);
	let pebbleColor = vec3<f32>(0.42, 0.34, 0.24);
	return vec4<f32>(mix(outlineColor, pebbleColor, fill), 1.0);
}

struct SurfaceVertexOutput {
	@builtin(position) position: vec4<f32>,
	@location(0) uv: vec2<f32>,
}

@vertex
fn surfaceVertexMain(@builtin(vertex_index) vertexIndex: u32) -> SurfaceVertexOutput {
	let positions = array<vec2<f32>, 3>(
		vec2<f32>(-1.0, -1.0),
		vec2<f32>(3.0, -1.0),
		vec2<f32>(-1.0, 3.0),
	);
	let clipPosition = positions[vertexIndex];
	var output: SurfaceVertexOutput;
	output.position = vec4<f32>(clipPosition, 0.0, 1.0);
	output.uv = vec2<f32>(
		0.5 * (clipPosition.x + 1.0),
		0.5 * (1.0 - clipPosition.y),
	);
	return output;
}

fn surfaceFieldAt(coordinate: vec2<u32>) -> vec2<f32> {
	return surfaceFields[coordinate.y * surfaceParams.grid.x + coordinate.x];
}

fn sampleSurfaceField(uv: vec2<f32>) -> vec2<f32> {
	let worldPosition = uv * surfaceParams.domainAndCell.xy;
	let gridPosition = worldPosition / surfaceParams.domainAndCell.z + vec2<f32>(1.0, 1.0);
	let maximumCoordinate = surfaceParams.grid.xy - vec2<u32>(1u, 1u);
	let clampedPosition = clamp(
		gridPosition,
		vec2<f32>(0.0, 0.0),
		vec2<f32>(maximumCoordinate),
	);
	let lower = vec2<u32>(floor(clampedPosition));
	let upper = min(lower + vec2<u32>(1u, 1u), maximumCoordinate);
	let fraction = clampedPosition - vec2<f32>(lower);
	let lowerRow = mix(surfaceFieldAt(lower), surfaceFieldAt(vec2<u32>(upper.x, lower.y)), fraction.x);
	let upperRow = mix(surfaceFieldAt(vec2<u32>(lower.x, upper.y)), surfaceFieldAt(upper), fraction.x);
	return mix(lowerRow, upperRow, fraction.y);
}

@fragment
fn surfaceFragmentMain(input: SurfaceVertexOutput) -> @location(0) vec4<f32> {
	let occupancy = sampleSurfaceField(input.uv);
	// Surface fields are display-scaled; the physical phase fields remain separate.
	let waterArea = max(occupancy.x, 0.0);
	let oilArea = max(occupancy.y, 0.0);
	let totalArea = waterArea + oilArea;
	let totalCoverage = smoothstep(0.115, 0.195, totalArea);
	if (totalCoverage <= 1.0e-5) {
		return vec4<f32>(0.035, 0.047, 0.063, 1.0);
	}

	let waterColor = vec3<f32>(0.12, 0.48, 0.88);
	let oilColor = vec3<f32>(0.91, 0.62, 0.18);
	let waterShare = waterArea / max(totalArea, 1.0e-5);
	let dominantPhaseColor = mix(oilColor, waterColor, smoothstep(0.35, 0.65, waterShare));
	let interfaceHighlight =
		(1.0 - smoothstep(0.06, 0.24, abs(waterShare - 0.5))) * 0.18;
	let materialColor = mix(
		dominantPhaseColor,
		vec3<f32>(0.96, 0.89, 0.68),
		interfaceHighlight,
	);
	let opacity = clamp(totalCoverage, 0.0, 1.0);
	let background = vec3<f32>(0.035, 0.047, 0.063);
	return vec4<f32>(mix(background, materialColor, opacity), 1.0);
}

const FLUID_PI: f32 = 3.14159265358979;

struct FluidSplatOutput {
	@builtin(position) position: vec4<f32>,
	@location(0) offset: vec2<f32>,
	@location(1) @interpolate(flat) weights: vec4<f32>,
}

// Each liquid particle adds its current area through a normalized kernel of radius
// params.particleVolume.y, so the 0.5 level of the sum sits on the physical free surface.
// The disc channel keeps isolated droplets visible at their area-equivalent radius.
// Instances come in groups of four: the particle and its mirror images across the nearest
// x wall, y wall and corner. Mirrors only add density near walls, where kernels would
// otherwise be truncated and leave a half-covered band along the container.
@vertex
fn fluidSplatVertexMain(
	@builtin(vertex_index) vertexIndex: u32,
	@builtin(instance_index) splatIndex: u32,
) -> FluidSplatOutput {
	let instanceIndex = splatIndex / 4u;
	let mirror = splatIndex % 4u;
	let corners = array<vec2<f32>, 6>(
		vec2<f32>(-1.0, -1.0),
		vec2<f32>(1.0, -1.0),
		vec2<f32>(-1.0, 1.0),
		vec2<f32>(-1.0, 1.0),
		vec2<f32>(1.0, -1.0),
		vec2<f32>(1.0, 1.0),
	);
	let particle = particles[instanceIndex];
	let model = particleMaterialModel(particle);
	var output: FluidSplatOutput;
	if (model != MODEL_WATER && model != MODEL_OIL) {
		output.position = vec4<f32>(2.0, 2.0, 0.0, 1.0);
		output.offset = vec2<f32>(0.0, 0.0);
		output.weights = vec4<f32>(0.0, 0.0, 0.0, 1.0);
		return output;
	}
	let kernelRadius = params.particleVolume.y;
	let domain = params.domainAndRadius.xy;
	let nearestWall = select(domain, vec2<f32>(0.0, 0.0), particle.position < 0.5 * domain);
	let wallDistance = abs(particle.position - nearestWall);
	let mirrorX = mirror == 1u || mirror == 3u;
	let mirrorY = mirror == 2u || mirror == 3u;
	if ((mirrorX && wallDistance.x >= kernelRadius) || (mirrorY && wallDistance.y >= kernelRadius)) {
		output.position = vec4<f32>(2.0, 2.0, 0.0, 1.0);
		output.offset = vec2<f32>(0.0, 0.0);
		output.weights = vec4<f32>(0.0, 0.0, 0.0, 1.0);
		return output;
	}
	let center = vec2<f32>(
		select(particle.position.x, 2.0 * nearestWall.x - particle.position.x, mirrorX),
		select(particle.position.y, 2.0 * nearestWall.y - particle.position.y, mirrorY),
	);
	let referenceVolume = select(params.particleVolume.x, particle.volume, particle.volume > 0.0);
	let determinant = particle.f.x * particle.f.w - particle.f.y * particle.f.z;
	let area = referenceVolume * max(determinant, 0.0);
	let discRadius = select(sqrt(area / FLUID_PI), 0.0, mirror != 0u);
	let offset = corners[vertexIndex] * max(kernelRadius, discRadius);
	let worldPosition = center + offset;
	output.position = vec4<f32>(
		2.0 * worldPosition.x / params.domainAndRadius.x - 1.0,
		1.0 - 2.0 * worldPosition.y / params.domainAndRadius.y,
		0.0,
		1.0,
	);
	output.offset = offset;
	let areaDensity = area * 4.0 / (FLUID_PI * kernelRadius * kernelRadius);
	output.weights = vec4<f32>(
//#if FLUID_PALETTE
		areaDensity,
		f32(fluidChannel(particle)),
//#else
		select(0.0, areaDensity, model == MODEL_WATER),
		select(0.0, areaDensity, model == MODEL_OIL),
//#endif
		discRadius,
		kernelRadius,
	);
	return output;
}

@fragment
fn fluidSplatFragmentMain(input: FluidSplatOutput) -> @location(0) vec4<f32> {
	let distance = length(input.offset);
	let q = min(distance / input.weights.w, 1.0);
	let falloff = 1.0 - q * q;
	let kernel = falloff * falloff * falloff;
	let pixelWorld = max(fwidth(distance), 1.0e-9);
	let disc = 1.0 - smoothstep(
		input.weights.z - 0.5 * pixelWorld,
		input.weights.z + 0.5 * pixelWorld,
		distance,
	);
//#if FLUID_PALETTE
	// Channels 0, 1 and 2 of the liquid density live in r, g and a; b holds the droplet discs.
	let density = input.weights.x * kernel;
	let channel = u32(input.weights.y);
	return vec4<f32>(
		select(0.0, density, channel == 0u),
		select(0.0, density, channel == 1u),
		disc,
		select(0.0, density, channel == 2u),
	);
//#else
	return vec4<f32>(input.weights.x * kernel, input.weights.y * kernel, disc, 0.0);
//#endif
}

fn fluidTotalAt(coordinate: vec2<i32>) -> f32 {
	let size = vec2<i32>(textureDimensions(fluidDensity));
	let clamped = clamp(coordinate, vec2<i32>(0, 0), size - vec2<i32>(1, 1));
	let sample = textureLoad(fluidDensity, clamped, 0);
//#if FLUID_PALETTE
	return sample.x + sample.y + sample.w;
//#else
	return sample.x + sample.y;
//#endif
}

@fragment
fn fluidCompositeFragmentMain(input: SurfaceVertexOutput) -> @location(0) vec4<f32> {
	let background = vec3<f32>(0.035, 0.047, 0.063);
	let coordinate = vec2<i32>(input.position.xy);
	let sample = textureLoad(fluidDensity, coordinate, 0);
//#if FLUID_PALETTE
	let total = sample.x + sample.y + sample.w;
//#else
	let total = sample.x + sample.y;
//#endif
	let gradient = 0.5 * vec2<f32>(
		fluidTotalAt(coordinate + vec2<i32>(1, 0)) - fluidTotalAt(coordinate - vec2<i32>(1, 0)),
		fluidTotalAt(coordinate + vec2<i32>(0, 1)) - fluidTotalAt(coordinate - vec2<i32>(0, 1)),
	);
	let gradientPerPixel = max(length(gradient), 1.0e-5);
	// Signed distance to the 0.5 density level in pixels, positive inside the liquid.
	let insidePixels = (total - 0.5) / gradientPerPixel;
	let surfaceCoverage = clamp(insidePixels + 0.5, 0.0, 1.0);
	let dropletCoverage = clamp(sample.z, 0.0, 1.0);
	let coverage = max(surfaceCoverage, dropletCoverage);
	if (coverage <= 1.0e-4) {
		return vec4<f32>(background, 1.0);
	}
//#if FLUID_PALETTE
	// Each liquid keeps its colour where it dominates; shares near a half blend, which reads
	// as a thin interface between two liquids and as a mixed colour inside a mixture.
	let shares = vec3<f32>(sample.x, sample.y, sample.w) / max(total, 1.0e-6);
	let sharpened = smoothstep(vec3<f32>(0.35), vec3<f32>(0.65), shares);
	let sharpenedSum = sharpened.x + sharpened.y + sharpened.z;
	var blend = shares;
	if (sharpenedSum > 1.0e-4) {
		blend = sharpened / sharpenedSum;
	}
	var color =
		blend.x * params.fluidColors[0].rgb +
		blend.y * params.fluidColors[1].rgb +
		blend.z * params.fluidColors[2].rgb;
	let dominantShare = max(shares.x, max(shares.y, shares.z));
	let interfaceHighlight = (1.0 - smoothstep(0.06, 0.24, dominantShare - 0.5)) * 0.18;
//#else
	let waterColor = vec3<f32>(0.12, 0.48, 0.88);
	let oilColor = vec3<f32>(0.91, 0.62, 0.18);
	let waterShare = sample.x / max(total, 1.0e-6);
	var color = mix(oilColor, waterColor, smoothstep(0.35, 0.65, waterShare));
	let interfaceHighlight = (1.0 - smoothstep(0.06, 0.24, abs(waterShare - 0.5))) * 0.18;
//#endif
	color = mix(color, vec3<f32>(0.96, 0.89, 0.68), interfaceHighlight);
	// A thin bright rim along the free surface and lighter spray read as liquid.
	let rim = (1.0 - smoothstep(0.0, 2.5, insidePixels)) * surfaceCoverage;
	let spray = max(dropletCoverage - surfaceCoverage, 0.0);
	color = mix(color, vec3<f32>(0.72, 0.88, 1.0), clamp(0.45 * rim + 0.35 * spray, 0.0, 1.0));
	return vec4<f32>(mix(background, color, coverage), 1.0);
}
`;

/**
 * Compute kernels of every scene that uses none of the multi-liquid options: 11 accumulator
 * words per node, J smoothing over both liquid models together and the legacy phase contact.
 */
export const MLS_MPM_COMPUTE_WGSL = selectWgslVariant(
	MLS_MPM_COMPUTE_TEMPLATE,
	'MULTI_LIQUID',
	false
);
/**
 * Compute kernels with liquid viscosity, J smoothing per phase field, the reference-volume
 * transfer (13 accumulator words per node), the sedimentation drift and filled-node contact.
 */
export const MLS_MPM_MULTI_LIQUID_COMPUTE_WGSL = selectWgslVariant(
	MLS_MPM_COMPUTE_TEMPLATE,
	'MULTI_LIQUID',
	true
);
/** Renderer whose liquid view colours the water and the oil model. */
export const MLS_MPM_RENDER_WGSL = selectWgslVariant(
	MLS_MPM_RENDER_TEMPLATE,
	'FLUID_PALETTE',
	false
);
/** Renderer whose liquid view and markers colour up to three liquids by `fluidPalette`. */
export const MLS_MPM_FLUID_PALETTE_RENDER_WGSL = selectWgslVariant(
	MLS_MPM_RENDER_TEMPLATE,
	'FLUID_PALETTE',
	true
);
