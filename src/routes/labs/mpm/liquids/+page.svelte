<script lang="ts">
	import { onMount } from 'svelte';
	import { goto } from '$app/navigation';
	import { projectDeviceOrientationGravity } from '#lib/input/sensors.js';
	import {
		createExperimentalMpmMlsAtomicGpuSolver,
		type MpmMlsGpuRenderMode,
		type MpmMlsGpuSolver
	} from '#lib/mpm/kernels/solver.js';
	import { deriveMpmMlsGpuCflBounds } from '#lib/mpm/kernels/cfl-bounds.js';
	import { MpmFramePacer } from '#lib/mpm/kernels/frame-pacer.js';
	import { calculateMpmCflStepBatch } from '#lib/mpm/kernels/step-scheduler.js';
	import {
		measureMpmLoad,
		MpmLoadCounter,
		type MpmLoadMeasurement,
		type MpmLoadSnapshot
	} from '#lib/mpm/load-counter.js';
	import type { MpmVector2 } from '#lib/mpm/reference/solver.js';
	import {
		SI_FLUID_EFFECTIVE_SOUND_SPEED_M_PER_S,
		SI_FLUID_FIXED_STEP_SECONDS,
		SI_FLUID_GRID,
		SI_FLUID_MAX_MICROSTEPS_PER_BATCH
	} from '#lib/mpm/scenes/si-fluid.js';
	import {
		createSiLiquidsScene,
		SI_LIQUIDS,
		SI_LIQUIDS_DEFAULT_FILL_FRACTION,
		SI_LIQUIDS_DEFAULT_IDS,
		type SiLiquidId,
		type SiLiquidsArrangement,
		type SiLiquidsParticleRefinement,
		type SiLiquidsSceneLiquid
	} from '#lib/mpm/scenes/si-liquids.js';
	import {
		summarizeSiLiquids,
		type SiLiquidsSummary
	} from '#lib/mpm/scenes/si-liquids-diagnostics.js';
	import {
		siLiquidsAcceleration,
		siLiquidsKickShare,
		SI_LIQUIDS_KICK_G,
		SI_LIQUIDS_MAX_SHAKE_AMPLITUDE_G,
		SI_LIQUIDS_MAX_SHAKE_FREQUENCY_HZ,
		SI_LIQUIDS_MIN_SHAKE_FREQUENCY_HZ,
		SI_LIQUIDS_SHAKE_AMPLITUDE_G,
		SI_LIQUIDS_SHAKE_FREQUENCY_HZ,
		SI_LIQUIDS_STANDARD_GRAVITY_M_PER_S2,
		SI_LIQUIDS_TUMBLE_PERIOD_SECONDS,
		type SiLiquidsMotion
	} from '#lib/mpm/scenes/si-liquids-motion.js';
	import {
		classifySiLiquidsHeadroom,
		estimateRefreshRateHz,
		isSiLiquidsProbeTrialComplete,
		recommendSiLiquidsPacing,
		siLiquidsMacrostepsPerUpdate,
		siLiquidsStartPacing,
		SI_LIQUIDS_COURANT_LIMIT,
		SI_LIQUIDS_DEFAULT_PACING,
		SI_LIQUIDS_RENDER_SCALES,
		SI_LIQUIDS_TIME_SCALES,
		SI_LIQUIDS_UPDATE_RATES,
		type SiLiquidsPacing,
		type SiLiquidsPacingEstimate,
		type SiLiquidsPacingRecommendation,
		type SiLiquidsRateTrial,
		type SiLiquidsRenderCost,
		type SiLiquidsRenderScale,
		type SiLiquidsTimeScale,
		type SiLiquidsUpdateRate
	} from '#lib/mpm/scenes/si-liquids-pacing.js';
	import { MPM_SI_BOX_DOMAIN } from '#lib/mpm/si-domain.js';

	const ARRANGEMENTS = [
		{ value: 'columns', label: '縦割り', hint: '横に並べた状態から一気に崩れて層になる' },
		{ value: 'inverted', label: '逆さ', hint: '重い液体が上。1〜2 秒かけて上下が入れ替わる' },
		{ value: 'layered', label: '層', hint: '重い順に積んだ静止状態' }
	] as const satisfies readonly { value: SiLiquidsArrangement; label: string; hint: string }[];
	/** The lab opens on the start that shows the density and viscosity differences at once. */
	const DEFAULT_ARRANGEMENT: SiLiquidsArrangement = 'columns';
	const FILL_FRACTIONS = [0.25, 0.5, SI_LIQUIDS_DEFAULT_FILL_FRACTION, 0.85] as const;
	const LIQUID_SETS = [
		{ ids: SI_LIQUIDS_DEFAULT_IDS, label: '油・水・シロップ' },
		{ ids: ['oil', 'water'], label: '油・水' },
		{ ids: ['water', 'syrup'], label: '水・シロップ' },
		{ ids: ['water'], label: '水のみ' }
	] as const satisfies readonly { ids: readonly SiLiquidId[]; label: string }[];
	const DIAGNOSTICS_INTERVAL_MS = 500;
	const RENDER_SCALE_LABELS = { 1: '高', 0.75: '中', 0.5: '低' } as const satisfies Record<
		SiLiquidsRenderScale,
		string
	>;
	const LOAD_STATUS_LABELS = {
		comfortable: '余裕があります',
		tight: 'ほぼ限界です',
		overloaded: '追いつけていません'
	} as const;
	/** The load readout covers this much time and moves on in steps of the sample interval. */
	const LOAD_WINDOW_MS = 3000;
	const LOAD_SAMPLE_INTERVAL_MS = 500;
	/** The first batches after start-up also compile and upload; they say nothing about the device. */
	const LOAD_WARMUP_BATCHES = 2;
	/** Unprocessed time at which an overloaded device is measured without being asked. */
	const AUTO_PROBE_BACKLOG_SECONDS = 0.25;
	/** Frames timed per resolution when measuring what a frame costs. */
	const PROBE_FRAME_SAMPLES = 5;
	/** Animation-frame intervals kept for the estimate of the display refresh rate. */
	const FRAME_INTERVAL_SAMPLES = 60;
	/** A kick share this small is rounding at the end of a kick, not a kick. */
	const KICK_SHARE_TOLERANCE = 1e-9;

	let canvas: HTMLCanvasElement;
	let solver: MpmMlsGpuSolver | null = null;
	let solverReady = $state(false);
	let paused = $state(false);
	let statusMessage = $state('WebGPU シミュレーションを準備しています。');
	let errorMessage = $state('');
	let particleCount = $state(0);
	let measuredFps = $state(0);
	let effectiveSpeed = $state(0);
	let unprocessedSeconds = $state(0);
	let simulatedSeconds = $state(0);
	let lastBatchMicrosteps = $state(0);
	let lastBatchMilliseconds = $state(0);
	let renderMode = $state<MpmMlsGpuRenderMode>('fluid');

	let updateRate = $state<SiLiquidsUpdateRate>(SI_LIQUIDS_DEFAULT_PACING.updateRate);
	let renderScale = $state<SiLiquidsRenderScale>(SI_LIQUIDS_DEFAULT_PACING.renderScale);
	let timeScale = $state<SiLiquidsTimeScale>(SI_LIQUIDS_DEFAULT_PACING.timeScale);
	/** What this device starts with (plan D3); an address leaves out what matches it. */
	let startPacing = $state<SiLiquidsPacing>(SI_LIQUIDS_DEFAULT_PACING);
	let canvasPixels = $state.raw({ width: 0, height: 0 });
	let refreshRateHz = $state(0);
	// Replaced wholesale on every sample.
	let load = $state.raw<MpmLoadMeasurement | null>(null);
	let unprocessedGrowth = $state(0);
	let probeRunning = $state(false);
	let probeStep = $state('');
	let probeNote = $state('');
	let recommendation = $state.raw<SiLiquidsPacingRecommendation | null>(null);
	// The notice under the canvas offers a recommendation until the pacing is next changed.
	let recommendationOffered = $state(false);
	let probeRequested = false;

	let arrangement = $state<SiLiquidsArrangement>(DEFAULT_ARRANGEMENT);
	let fillFraction = $state<number>(SI_LIQUIDS_DEFAULT_FILL_FRACTION);
	let liquidIds = $state<readonly SiLiquidId[]>(SI_LIQUIDS_DEFAULT_IDS);
	let particleRefinement = $state<SiLiquidsParticleRefinement>(1);
	let viscous = $state(true);
	// Replaced wholesale on every readback, so they need no deep reactivity.
	let sceneLiquids = $state.raw<readonly SiLiquidsSceneLiquid[]>([]);
	let fillHeightM = $state(0);
	let summary = $state.raw<SiLiquidsSummary | null>(null);

	let orientationStatus = $state<'idle' | 'unsupported' | 'requesting' | 'enabled' | 'denied'>(
		'idle'
	);
	let orientationMessage = $state('手動の重力ベクトルを使用しています。');
	let hasSensorGravity = $state(false);
	let sensorGravityUnit = $state<MpmVector2>({ x: 0, y: 1 });
	let manualGravityX = $state(0);
	let manualGravityY = $state(1);
	let dragTilt = $state<MpmVector2 | null>(null);
	let shaking = $state(false);
	let shakeAmplitudeG = $state(SI_LIQUIDS_SHAKE_AMPLITUDE_G);
	let shakeFrequencyHz = $state(SI_LIQUIDS_SHAKE_FREQUENCY_HZ);
	let tumbling = $state(false);
	let kickRequested = false;
	// Simulation time at which the latest kick began.
	let kickStartSeconds: number | null = null;

	let headroom = $derived.by(() => {
		const capacity = load?.capacity ?? null;
		return capacity === null ? null : capacity / timeScale;
	});
	let loadStatus = $derived(headroom === null ? null : classifySiLiquidsHeadroom(headroom));
	let recommended = $derived(recommendation?.recommended ?? null);
	let recommendationApplied = $derived(
		recommended !== null &&
			recommended.updateRate === updateRate &&
			recommended.renderScale === renderScale &&
			recommended.timeScale === timeScale
	);
	// Measuring again is worth offering unless the lab already runs the best it found and
	// said that this would not keep up.
	let measurementSuggested = $derived(
		loadStatus === 'overloaded' &&
			!(recommendationApplied && recommended?.status === 'overloaded')
	);

	let renderTarget = $derived(
		Math.min(updateRate * timeScale, refreshRateHz > 0 ? refreshRateHz : Number.POSITIVE_INFINITY)
	);

	function timeScaleLabel(scale: SiLiquidsTimeScale): string {
		return scale === 1 ? '等速' : `${scale}×`;
	}

	function pacingLabel(pacing: SiLiquidsPacing): string {
		return `${pacing.updateRate} 回/秒・解像度 ${RENDER_SCALE_LABELS[pacing.renderScale]}・${timeScaleLabel(pacing.timeScale)}`;
	}

	function labHref({
		start = arrangement,
		fill = fillFraction,
		liquids = liquidIds,
		refinement = particleRefinement,
		viscosity = viscous
	}: {
		start?: SiLiquidsArrangement;
		fill?: number;
		liquids?: readonly SiLiquidId[];
		refinement?: SiLiquidsParticleRefinement;
		viscosity?: boolean;
	} = {}): string {
		// The pacing follows the device rather than the scene, so every scene link carries it.
		return (
			`?start=${start}&fill=${fill}&liquids=${liquids.join(',')}&particles=${refinement}&viscosity=${viscosity ? 1 : 0}` +
			(updateRate === startPacing.updateRate ? '' : `&rate=${updateRate}`) +
			(renderScale === startPacing.renderScale ? '' : `&scale=${renderScale}`) +
			(timeScale === startPacing.timeScale ? '' : `&speed=${timeScale}`)
		);
	}

	/** The running loop picks the change up on its next frame. */
	function setPacing(pacing: Partial<SiLiquidsPacing>): void {
		updateRate = pacing.updateRate ?? updateRate;
		renderScale = pacing.renderScale ?? renderScale;
		timeScale = pacing.timeScale ?? timeScale;
		recommendationOffered = false;
		// Keep the address in step, so that a reload or a shared link opens with the same pacing.
		void goto(labHref(), { shallow: true, replace: true }).catch(() => undefined);
	}

	function describeRecommendation(estimate: SiLiquidsPacingEstimate): string {
		const speed = timeScaleLabel(estimate.timeScale);
		if (estimate.status === 'overloaded') {
			return `${speed} でも追いつけません（処理能力 ${estimate.capacity.toFixed(2)}×）。液体の量を減らすと粒子が減り、いくらか軽くなります。`;
		}
		const fit =
			estimate.timeScale === 1
				? estimate.status === 'comfortable'
					? '等速のまま、余裕をもって動かせます。'
					: '等速にほぼ届きます。強く揺すると一時的に遅れることがあります。'
				: estimate.status === 'comfortable'
					? `等速には届かないため、再生速度を ${speed} に下げます。未処理時間が溜まらなくなります。`
					: `等速には届きません。${speed} でもほぼ限界で、強く揺すると遅れることがあります。`;
		// The display, not the pacing, limits the frames: more updates would not show.
		const displayLimited =
			refreshRateHz > 0 &&
			estimate.updateRate < SI_LIQUIDS_UPDATE_RATES[0] &&
			estimate.framesPerSecond >=
				Math.min(refreshRateHz, SI_LIQUIDS_UPDATE_RATES[0] * estimate.timeScale);
		return displayLimited
			? `${fit}画面の更新が ${refreshRateHz} Hz なので、これより多く更新しても見えるコマは増えません。`
			: fit;
	}

	function currentTilt(): MpmVector2 {
		if (dragTilt) return dragTilt;
		return orientationStatus === 'enabled' && hasSensorGravity
			? sensorGravityUnit
			: { x: manualGravityX, y: manualGravityY };
	}

	/** Share of an interval of simulation time that the latest kick covers. */
	function kickShare(startSeconds: number, durationSeconds: number): number {
		return kickStartSeconds === null
			? 0
			: siLiquidsKickShare(startSeconds, durationSeconds, kickStartSeconds);
	}

	/** Motion of the box over an interval of simulation time. */
	function currentMotion(startSeconds: number, durationSeconds: number): SiLiquidsMotion {
		// The kick is averaged over the interval, so its impulse does not depend on the update rate.
		const share = kickShare(startSeconds, durationSeconds);
		return {
			tilt: currentTilt(),
			shakeAmplitudeG: shaking ? shakeAmplitudeG : 0,
			shakeFrequencyHz,
			tumblePeriodSeconds: tumbling ? SI_LIQUIDS_TUMBLE_PERIOD_SECONDS : 0,
			...(share > 0 ? { kickG: { x: 0, y: -SI_LIQUIDS_KICK_G * share } } : {})
		};
	}

	let appliedTilt = $derived.by(() => {
		const tilt = currentTilt();
		const length = Math.hypot(tilt.x, tilt.y);
		const scale = length > 1 ? 1 / length : 1;
		return { x: tilt.x * scale, y: tilt.y * scale };
	});

	function describeError(cause: unknown): string {
		return cause instanceof Error ? cause.message : String(cause);
	}

	function tiltFromPointer(event: PointerEvent): MpmVector2 {
		const bounds = canvas.getBoundingClientRect();
		// The vector from the box centre to the pointer is the direction that becomes "down".
		const x = ((event.clientX - bounds.left) / bounds.width) * 2 - 1;
		const y = ((event.clientY - bounds.top) / bounds.height) * 2 - 1;
		const length = Math.hypot(x, y);
		const scale = length > 1 ? 1 / length : 1;
		return { x: x * scale, y: y * scale };
	}

	function handlePointerDown(event: PointerEvent): void {
		if (!solverReady || errorMessage) return;
		canvas.setPointerCapture?.(event.pointerId);
		dragTilt = tiltFromPointer(event);
	}

	function handlePointerMove(event: PointerEvent): void {
		if (dragTilt) dragTilt = tiltFromPointer(event);
	}

	function handlePointerEnd(): void {
		dragTilt = null;
	}

	/** The kick begins with the next batch, so none of it falls into work already submitted. */
	function kick(): void {
		kickRequested = true;
	}

	function handleDeviceOrientation(event: DeviceOrientationEvent): void {
		if (
			event.beta === null ||
			event.gamma === null ||
			!Number.isFinite(event.beta) ||
			!Number.isFinite(event.gamma)
		) {
			hasSensorGravity = false;
			orientationMessage =
				'傾きデータがありません。手動の重力ベクトルに切り替えています。';
			return;
		}
		sensorGravityUnit = projectDeviceOrientationGravity(
			event.beta,
			event.gamma,
			window.screen.orientation?.angle ?? 0
		);
		hasSensorGravity = true;
		orientationMessage =
			'端末の傾きから重力を入力しています。シミュレーション画面は回転しません。';
	}

	async function toggleDeviceOrientation(): Promise<void> {
		if (orientationStatus === 'enabled') {
			window.removeEventListener('deviceorientation', handleDeviceOrientation);
			orientationStatus = 'idle';
			hasSensorGravity = false;
			orientationMessage = 'センサーを停止しました。手動の重力ベクトルを使用しています。';
			return;
		}

		const constructor = window.DeviceOrientationEvent as
			| (typeof DeviceOrientationEvent & {
					requestPermission?: () => Promise<'granted' | 'denied'>;
			  })
			| undefined;
		if (!constructor || !window.isSecureContext) {
			orientationStatus = 'unsupported';
			hasSensorGravity = false;
			orientationMessage =
				'端末センサーは非対応、または安全な接続ではありません。手動入力を使用できます。';
			return;
		}

		orientationStatus = 'requesting';
		try {
			const permission = constructor.requestPermission
				? await constructor.requestPermission.call(constructor)
				: 'granted';
			if (permission !== 'granted') {
				orientationStatus = 'denied';
				hasSensorGravity = false;
				orientationMessage =
					'端末センサーの許可がありません。手動の重力ベクトルを使用できます。';
				return;
			}
			window.addEventListener('deviceorientation', handleDeviceOrientation);
			orientationStatus = 'enabled';
			hasSensorGravity = false;
			orientationMessage =
				'端末センサーのデータを待っています。到着までは手動入力を使用します。';
		} catch (cause) {
			orientationStatus = 'denied';
			hasSensorGravity = false;
			orientationMessage = `端末センサーを有効化できませんでした: ${describeError(cause)}`;
		}
	}

	function readSceneParameters(searchParams: URLSearchParams): void {
		const start = searchParams.get('start');
		if (start !== null) {
			const match = ARRANGEMENTS.find(({ value }) => value === start);
			if (!match) throw new RangeError('start は layered・inverted・columns のいずれかです。');
			arrangement = match.value;
		}
		const fill = searchParams.get('fill');
		if (fill !== null) {
			const match = FILL_FRACTIONS.find((value) => String(value) === fill);
			if (match === undefined) {
				throw new RangeError(`fill は ${FILL_FRACTIONS.join('・')} のいずれかです。`);
			}
			fillFraction = match;
		}
		const liquids = searchParams.get('liquids');
		if (liquids !== null) {
			const match = LIQUID_SETS.find(({ ids }) => ids.join(',') === liquids);
			if (!match) {
				throw new RangeError(
					`liquids は ${LIQUID_SETS.map(({ ids }) => ids.join(',')).join(' / ')} のいずれかです。`
				);
			}
			liquidIds = match.ids;
		}
		const particles = searchParams.get('particles');
		if (particles !== null && particles !== '1' && particles !== '2') {
			throw new RangeError('particles は 1（標準）または 2（4 倍）です。');
		}
		particleRefinement = particles === '2' ? 2 : 1;
		const viscosity = searchParams.get('viscosity');
		if (viscosity !== null && viscosity !== '0' && viscosity !== '1') {
			throw new RangeError('viscosity は 0 または 1 です。');
		}
		viscous = viscosity !== '0';
		const rate = searchParams.get('rate');
		if (rate !== null) {
			const match = SI_LIQUIDS_UPDATE_RATES.find((value) => String(value) === rate);
			if (match === undefined) {
				throw new RangeError(`rate は ${SI_LIQUIDS_UPDATE_RATES.join('・')} のいずれかです。`);
			}
			updateRate = match;
		}
		const scale = searchParams.get('scale');
		if (scale !== null) {
			const match = SI_LIQUIDS_RENDER_SCALES.find((value) => String(value) === scale);
			if (match === undefined) {
				throw new RangeError(`scale は ${SI_LIQUIDS_RENDER_SCALES.join('・')} のいずれかです。`);
			}
			renderScale = match;
		}
		const speed = searchParams.get('speed');
		if (speed !== null) {
			const match = SI_LIQUIDS_TIME_SCALES.find((value) => String(value) === speed);
			if (match === undefined) {
				throw new RangeError(`speed は ${SI_LIQUIDS_TIME_SCALES.join('・')} のいずれかです。`);
			}
			timeScale = match;
		}
	}

	onMount(() => {
		let disposed = false;
		let frameHandle = 0;
		let lastFrameTimestamp: number | null = null;
		let renderWindowStartedAt = 0;
		let submittedRenderCount = 0;
		let simulationWindowStartedAt = 0;
		let simulationAccumulatorSeconds = 0;
		let inFlightSeconds = 0;
		let latestVelocityBound = 0;
		let batchPending = false;
		let diagnosticsPending = false;
		let diagnosticsDueAt = 0;
		// Set by every completed batch: a readback is only worth it once the state has moved on.
		let diagnosticsStale = true;
		let renderRequested = false;
		// A frame is drawn only when it would differ from the one on screen.
		let renderDirty = true;
		let renderedMode: MpmMlsGpuRenderMode | null = null;
		let liquidIndices: Uint8Array = new Uint8Array(0);
		let particleSpacingM = 0;

		const framePacer = new MpmFramePacer();
		const loadCounter = new MpmLoadCounter();
		const frameIntervalsMs: number[] = [];
		let loadSamples: { snapshot: MpmLoadSnapshot; unprocessedSeconds: number }[] = [];
		let warmupBatches = LOAD_WARMUP_BATCHES;
		let appliedPacing = '';
		let wasPaused = false;
		let autoProbeUsed = false;
		// While the lab measures the device it overrides the pacing without touching the controls.
		let probeUpdateRate: SiLiquidsUpdateRate | null = null;
		let probeRenderScale: SiLiquidsRenderScale | null = null;
		let probeHold = false;
		let probeAborted = false;
		const PROBE_ABORTED = Symbol('probe aborted');
		let waiters: (() => void)[] = [];

		/** Resolves on the next animation frame or completed GPU round trip. */
		const nextEvent = (): Promise<void> => new Promise((resolve) => waiters.push(resolve));
		const notify = (): void => {
			const pending = waiters;
			waiters = [];
			for (const resolve of pending) resolve();
		};

		const resizeCanvas = (): void => {
			const bounds = canvas.getBoundingClientRect();
			if (bounds.width <= 0 || bounds.height <= 0) return;
			const pixelRatio =
				Math.min(window.devicePixelRatio || 1, 2) * (probeRenderScale ?? renderScale);
			const width = Math.max(1, Math.round(bounds.width * pixelRatio));
			const height = Math.max(1, Math.round(bounds.height * pixelRatio));
			if (canvas.width !== width) canvas.width = width;
			if (canvas.height !== height) canvas.height = height;
			if (canvasPixels.width !== width || canvasPixels.height !== height) {
				canvasPixels = { width, height };
				// Resizing clears the canvas.
				renderDirty = true;
			}
		};
		const resizeObserver = new ResizeObserver(resizeCanvas);
		resizeObserver.observe(canvas);
		window.addEventListener('resize', resizeCanvas);
		resizeCanvas();

		const submitRender = (activeSolver: MpmMlsGpuSolver, timestamp: number): void => {
			activeSolver.render(renderMode);
			renderDirty = false;
			renderRequested = false;
			renderedMode = renderMode;
			if (renderWindowStartedAt === 0) renderWindowStartedAt = timestamp;
			submittedRenderCount += 1;
			// Until the queue has drained, the frame is work the GPU still owes.
			loadCounter.recordRender();
			loadCounter.begin(performance.now());
			void activeSolver
				.measureQueueCompletionMs()
				.catch(() => undefined)
				.then(() => loadCounter.end(performance.now()));
		};

		const fail = (cause: unknown): void => {
			paused = true;
			errorMessage = describeError(cause);
			statusMessage = 'シミュレーションを停止しました。';
			notify();
		};

		const start = async (): Promise<void> => {
			statusMessage = 'WebGPU パイプラインを作成しています。';
			startPacing = siLiquidsStartPacing((query) => window.matchMedia(query).matches);
			updateRate = startPacing.updateRate;
			renderScale = startPacing.renderScale;
			timeScale = startPacing.timeScale;
			readSceneParameters(new URL(window.location.href).searchParams);
			const scene = createSiLiquidsScene({
				liquids: liquidIds,
				fillFraction,
				arrangement,
				particleRefinement,
				viscosityScale: viscous ? 1 : 0
			});
			particleCount = scene.particles.length;
			sceneLiquids = scene.liquids;
			fillHeightM = scene.fillHeightM;
			liquidIndices = scene.liquidIndices;
			particleSpacingM = scene.particleSpacingM;
			const cflBounds = deriveMpmMlsGpuCflBounds(scene.particles, scene.config);
			if (cflBounds === null) {
				throw new Error('この材料から安全な CFL 上限を導出できませんでした。');
			}
			const createdSolver = await createExperimentalMpmMlsAtomicGpuSolver(
				canvas,
				scene.particles,
				scene.config,
				{ ...cflBounds, courantLimit: SI_LIQUIDS_COURANT_LIMIT },
				scene.solverOptions
			);
			if (disposed) {
				createdSolver.dispose();
				return;
			}
			if (createdSolver.cflBounds === null) {
				createdSolver.dispose();
				throw new Error('この材料から安全な CFL 上限を導出できませんでした。');
			}

			solver = createdSolver;
			solverReady = true;
			statusMessage = 'シミュレーションを実行中です。';
			resizeCanvas();
			submitRender(solver, performance.now());
			void solver.deviceLost.then((info) => {
				if (disposed || solver !== createdSolver || info.reason === 'destroyed') return;
				fail(new Error(`WebGPU device lost: ${info.message}`));
			});
		};

		const refreshDeviceOrientationSupport = (): void => {
			if (typeof window.DeviceOrientationEvent === 'undefined' || !window.isSecureContext) {
				orientationStatus = 'unsupported';
				orientationMessage =
					'端末センサーは非対応、または安全な接続ではありません。手動入力を使用できます。';
			}
		};

		const resetLoadWindow = (): void => {
			loadSamples = [];
			load = null;
			unprocessedGrowth = 0;
		};

		// Sampled as a batch completes, so that the window never cuts a batch in two.
		const sampleLoad = (nowMs: number): void => {
			if (warmupBatches > 0) {
				warmupBatches -= 1;
				return;
			}
			if (probeRunning) return;
			const latest = loadSamples.at(-1);
			if (latest && nowMs - latest.snapshot.timestampMs < LOAD_SAMPLE_INTERVAL_MS) return;
			const snapshot = loadCounter.snapshot(nowMs);
			loadSamples.push({ snapshot, unprocessedSeconds: simulationAccumulatorSeconds });
			while (
				loadSamples.length > 2 &&
				nowMs - (loadSamples[1]?.snapshot.timestampMs ?? nowMs) >= LOAD_WINDOW_MS
			) {
				loadSamples.shift();
			}
			const oldest = loadSamples[0];
			if (!oldest || oldest.snapshot === snapshot) return;
			const measurement = measureMpmLoad(oldest.snapshot, snapshot);
			load = measurement;
			unprocessedGrowth =
				measurement.wallSeconds > 0
					? (simulationAccumulatorSeconds - oldest.unprocessedSeconds) / measurement.wallSeconds
					: 0;
			// Unprocessed time that keeps piling up is the cue to measure what this device sustains.
			if (
				!autoProbeUsed &&
				measurement.capacity !== null &&
				measurement.wallSeconds * 1000 >= LOAD_WINDOW_MS - LOAD_SAMPLE_INTERVAL_MS &&
				simulationAccumulatorSeconds >= AUTO_PROBE_BACKLOG_SECONDS &&
				classifySiLiquidsHeadroom(measurement.capacity / timeScale) === 'overloaded'
			) {
				void runProbe();
			}
		};

		// The volume readout needs the particle state; read it between batches, at most twice a
		// second. The interval runs from the end of a readback and a batch must have completed in
		// between, so a slow readback can never crowd out the simulation.
		const readDiagnostics = (activeSolver: MpmMlsGpuSolver): void => {
			diagnosticsPending = true;
			diagnosticsStale = false;
			loadCounter.begin(performance.now());
			void activeSolver
				.readParticles()
				.then((particles) => {
					if (disposed || solver !== activeSolver) return;
					summary = summarizeSiLiquids(particles, liquidIndices, sceneLiquids.length, {
						domainWidthM: MPM_SI_BOX_DOMAIN.innerWidthM,
						domainHeightM: MPM_SI_BOX_DOMAIN.innerHeightM,
						particleSpacingM
					});
				})
				.catch((cause: unknown) => {
					if (!disposed) fail(cause);
				})
				.finally(() => {
					const completedAt = performance.now();
					loadCounter.end(completedAt);
					diagnosticsPending = false;
					diagnosticsDueAt = completedAt + DIAGNOSTICS_INTERVAL_MS;
					notify();
					if (disposed || solver !== activeSolver || errorMessage) return;
					if (renderRequested) {
						try {
							submitRender(activeSolver, completedAt);
						} catch (cause) {
							fail(cause);
						}
					}
					pumpSimulation();
				});
		};

		const pumpSimulation = (): void => {
			const activeSolver = solver;
			if (
				disposed ||
				errorMessage ||
				batchPending ||
				diagnosticsPending ||
				probeHold ||
				!activeSolver
			) {
				return;
			}
			if (diagnosticsStale && performance.now() >= diagnosticsDueAt) {
				readDiagnostics(activeSolver);
				return;
			}
			// One update advances this much simulation time in a single GPU round trip.
			const macrosteps = siLiquidsMacrostepsPerUpdate(probeUpdateRate ?? updateRate);
			const updateSeconds = macrosteps * SI_FLUID_FIXED_STEP_SECONDS;
			if (paused || simulationAccumulatorSeconds < updateSeconds) return;
			try {
				const bounds = activeSolver.cflBounds;
				if (bounds === null) {
					throw new Error('この材料から安全な CFL 上限を導出できませんでした。');
				}
				const startSeconds = simulatedSeconds;
				if (kickRequested) {
					kickRequested = false;
					kickStartSeconds = startSeconds;
				}
				const acceleration = (offsetSeconds: number, durationSeconds: number) =>
					siLiquidsAcceleration(
						currentMotion(startSeconds + offsetSeconds, durationSeconds),
						startSeconds + offsetSeconds,
						durationSeconds
					);
				const planned = acceleration(0, updateSeconds);
				// The CFL envelope has to cover a kick at full strength wherever it falls in the
				// update, not its mean: a batch cut short by the microstep cap may hold all of it.
				const kickedShare = kickShare(startSeconds, updateSeconds);
				const gravityMagnitude =
					planned.gravityMagnitude +
					(kickedShare > KICK_SHARE_TOLERANCE
						? (1 - kickedShare) * SI_LIQUIDS_KICK_G * SI_LIQUIDS_STANDARD_GRAVITY_M_PER_S2
						: 0);
				const { batch, velocityBound } = calculateMpmCflStepBatch({
					accumulatorSeconds: updateSeconds,
					elapsedSeconds: 0,
					simulationSpeed: 1,
					fixedStepSeconds: SI_FLUID_FIXED_STEP_SECONDS,
					cellSize: SI_FLUID_GRID.cellSize,
					waveSpeedBound: bounds.waveSpeedBound,
					currentVelocityBound: Math.max(bounds.velocityBound, latestVelocityBound),
					courantLimit: bounds.courantLimit ?? SI_LIQUIDS_COURANT_LIMIT,
					maxMicrosteps: SI_FLUID_MAX_MICROSTEPS_PER_BATCH,
					allowPartialBatch: true,
					gravityMagnitude,
					oscillationAmplitude: planned.oscillationAmplitude,
					dragRadius: 0,
					dragStiffness: 0,
					dragDamping: 0
				});
				if (batch.macroStepCount === 0) return;
				// The microstep cap can shorten a batch; its mean acceleration follows.
				const gravity =
					batch.simulatedSeconds === updateSeconds
						? planned.gravity
						: acceleration(0, batch.simulatedSeconds).gravity;
				simulationAccumulatorSeconds = Math.max(
					0,
					simulationAccumulatorSeconds - batch.simulatedSeconds
				);
				inFlightSeconds = batch.simulatedSeconds;
				batchPending = true;
				const startedAt = performance.now();
				loadCounter.begin(startedAt);
				void activeSolver
					.stepCflBatchAdaptive(
						batch.macroStepCount,
						batch.macroDt,
						batch.microstepPlan,
						velocityBound,
						// The plan stays within one batch's cap. Rejected attempts draw on the same
						// allowance per macrostep as the default pacing: a fused batch planned up to
						// the cap would otherwise have no microsteps left to retry with.
						SI_FLUID_MAX_MICROSTEPS_PER_BATCH * macrosteps,
						gravity,
						(offsetSeconds, durationSeconds) =>
							acceleration(offsetSeconds, durationSeconds).gravity
					)
					.then((measurement) => {
						if (disposed) return;
						simulatedSeconds += measurement.simulatedDuration;
						simulationAccumulatorSeconds += measurement.remainingDuration;
						if (measurement.remainingDuration > 0 && measurement.simulatedDuration <= 0) {
							throw new Error(
								`CFL 回復が進行できず、${measurement.remainingDuration} 秒が未処理です。`
							);
						}
						latestVelocityBound = measurement.recommendedVelocityBound;
						lastBatchMicrosteps = measurement.attemptedMicroStepCount;
						lastBatchMilliseconds = performance.now() - startedAt;
						// The microsteps the time step asked for; retried attempts show in the busy time.
						loadCounter.recordBatch(
							measurement.simulatedDuration,
							Math.round(
								(batch.microstepPlan.stepCount * measurement.simulatedDuration) / batch.macroDt
							)
						);
						diagnosticsStale = true;
						renderDirty = true;
					})
					.catch((cause: unknown) => {
						if (!disposed) fail(cause);
					})
					.finally(() => {
						const completedAt = performance.now();
						loadCounter.end(completedAt);
						inFlightSeconds = 0;
						batchPending = false;
						if (!disposed && !errorMessage) sampleLoad(completedAt);
						notify();
						if (disposed || solver !== activeSolver || errorMessage) return;
						if (renderRequested) {
							try {
								submitRender(activeSolver, completedAt);
							} catch (cause) {
								fail(cause);
							}
						}
						pumpSimulation();
					});
			} catch (cause) {
				fail(cause);
			}
		};

		const median = (values: readonly number[]): number => {
			const sorted = [...values].sort((first, second) => first - second);
			const middle = sorted.length / 2;
			return sorted.length % 2 === 0
				? ((sorted[middle - 1] ?? 0) + (sorted[middle] ?? 0)) / 2
				: (sorted[Math.floor(middle)] ?? 0);
		};

		// Measure what this device sustains: the cost of a frame at each resolution, then the
		// load of the running lab at each update rate. Nothing is applied; the controls stay put.
		const runProbe = async (): Promise<void> => {
			const activeSolver = solver;
			if (!activeSolver || probeRunning || paused || errorMessage) return;
			autoProbeUsed = true;
			probeRunning = true;
			probeAborted = false;
			probeNote = '';
			recommendation = null;
			resetLoadWindow();
			const trialRenderScale = renderScale;
			const check = (): void => {
				if (disposed || solver !== activeSolver || probeAborted || paused || errorMessage) {
					throw PROBE_ABORTED;
				}
			};
			try {
				// Frames are timed with the simulation held, so the GPU has nothing else to do.
				probeStep = '描画の重さを測っています';
				probeHold = true;
				while (batchPending || diagnosticsPending) await nextEvent();
				check();
				const idleSamples: number[] = [];
				for (let sample = 0; sample < PROBE_FRAME_SAMPLES; sample += 1) {
					idleSamples.push(await activeSolver.measureQueueCompletionMs());
				}
				const idleMs = median(idleSamples);
				const renderCosts: SiLiquidsRenderCost[] = [];
				for (const scale of SI_LIQUIDS_RENDER_SCALES) {
					probeRenderScale = scale;
					resizeCanvas();
					const frameSamples: number[] = [];
					// The first frame at a new size also allocates its target, so it is not timed.
					for (let sample = 0; sample <= PROBE_FRAME_SAMPLES; sample += 1) {
						const startedAt = performance.now();
						activeSolver.render(renderMode);
						await activeSolver.measureQueueCompletionMs();
						if (sample > 0) frameSamples.push(performance.now() - startedAt);
						check();
					}
					renderCosts.push({
						renderScale: scale,
						secondsPerFrame: Math.max(0, median(frameSamples) - idleMs) / 1000
					});
				}
				probeRenderScale = null;
				resizeCanvas();
				probeHold = false;

				// A trial starts and ends as a batch completes, so it holds whole batches only.
				const completedBatches = (): number => loadCounter.snapshot(performance.now()).batches;
				const nextBatch = async (): Promise<void> => {
					const before = completedBatches();
					while (completedBatches() === before) {
						await nextEvent();
						check();
					}
				};
				const trials: SiLiquidsRateTrial[] = [];
				for (const rate of SI_LIQUIDS_UPDATE_RATES) {
					probeStep = `${rate} 回/秒の負荷を測っています`;
					probeUpdateRate = rate;
					framePacer.reset();
					// A batch submitted at the previous rate may still be in flight.
					await nextBatch();
					const from = loadCounter.snapshot(performance.now());
					let to = from;
					do {
						await nextBatch();
						to = loadCounter.snapshot(performance.now());
					} while (
						!isSiLiquidsProbeTrialComplete(
							to.timestampMs - from.timestampMs,
							to.batches - from.batches
						)
					);
					trials.push({ updateRate: rate, load: measureMpmLoad(from, to) });
				}
				recommendation = recommendSiLiquidsPacing({
					trials,
					trialRenderScale,
					renderCosts,
					refreshRateHz: refreshRateHz > 0 ? refreshRateHz : 60
				});
				recommendationOffered = recommendation !== null;
				if (recommendation === null) probeNote = '計測できませんでした。';
			} catch (cause) {
				if (cause === PROBE_ABORTED) {
					if (!disposed) probeNote = '計測を中断しました。';
				} else if (!disposed) {
					fail(cause);
				}
			} finally {
				probeUpdateRate = null;
				probeRenderScale = null;
				probeHold = false;
				probeRunning = false;
				probeStep = '';
				if (!disposed) {
					resizeCanvas();
					framePacer.reset();
					resetLoadWindow();
					renderDirty = true;
				}
			}
		};

		const renderFrame = (timestamp: number): void => {
			if (disposed) return;
			if (lastFrameTimestamp !== null) {
				const elapsedMs = Math.max(0, timestamp - lastFrameTimestamp);
				frameIntervalsMs.push(elapsedMs);
				if (frameIntervalsMs.length > FRAME_INTERVAL_SAMPLES) frameIntervalsMs.shift();
				if (!paused && solver && !probeHold) {
					simulationAccumulatorSeconds += (elapsedMs / 1000) * timeScale;
				}
			}
			lastFrameTimestamp = timestamp;

			const pacing = `${updateRate}/${renderScale}/${timeScale}`;
			if (pacing !== appliedPacing) {
				appliedPacing = pacing;
				// A change of pacing is explicit, so the time the old one left unprocessed is dropped.
				simulationAccumulatorSeconds = 0;
				framePacer.reset();
				resizeCanvas();
				resetLoadWindow();
				if (probeRunning) probeAborted = true;
			}
			if (paused !== wasPaused) {
				wasPaused = paused;
				resetLoadWindow();
			}
			if (probeRunning && (paused || errorMessage)) probeAborted = true;
			if (probeRequested) {
				probeRequested = false;
				void runProbe();
			}

			if (renderWindowStartedAt === 0) renderWindowStartedAt = timestamp;
			if (timestamp - renderWindowStartedAt >= 500) {
				measuredFps = (submittedRenderCount * 1000) / (timestamp - renderWindowStartedAt);
				effectiveSpeed =
					((simulatedSeconds - simulationWindowStartedAt) * 1000) /
					(timestamp - renderWindowStartedAt);
				simulationWindowStartedAt = simulatedSeconds;
				submittedRenderCount = 0;
				renderWindowStartedAt = timestamp;
				refreshRateHz = estimateRefreshRateHz(frameIntervalsMs) ?? refreshRateHz;
			}

			const activeSolver = solver;
			if (activeSolver && !errorMessage && !probeHold) {
				if (renderMode !== renderedMode) renderDirty = true;
				// A pending batch will have changed the picture by the time the frame is drawn.
				if (
					(renderDirty || batchPending) &&
					!renderRequested &&
					framePacer.shouldRender(timestamp, probeUpdateRate ?? updateRate)
				) {
					renderRequested = true;
				}
				// Frames queue behind a pending batch or readback instead of piling up on the GPU.
				if (renderRequested && !batchPending && !diagnosticsPending) {
					try {
						submitRender(activeSolver, timestamp);
					} catch (cause) {
						fail(cause);
					}
				}
				pumpSimulation();
			}

			unprocessedSeconds = simulationAccumulatorSeconds + inFlightSeconds;
			notify();
			frameHandle = requestAnimationFrame(renderFrame);
		};

		const handleVisibilityChange = (): void => {
			// Time spent in the background is not simulation time the lab owes.
			lastFrameTimestamp = null;
			frameIntervalsMs.length = 0;
			resetLoadWindow();
			if (probeRunning) probeAborted = true;
			notify();
		};
		document.addEventListener('visibilitychange', handleVisibilityChange);

		refreshDeviceOrientationSupport();
		void start().catch(fail);
		frameHandle = requestAnimationFrame(renderFrame);

		return () => {
			disposed = true;
			cancelAnimationFrame(frameHandle);
			notify();
			resizeObserver.disconnect();
			window.removeEventListener('resize', resizeCanvas);
			document.removeEventListener('visibilitychange', handleVisibilityChange);
			window.removeEventListener('deviceorientation', handleDeviceOrientation);
			solver?.dispose();
			solver = null;
			solverReady = false;
		};
	});

	function cssColor([red, green, blue]: readonly [number, number, number]): string {
		// Palette colours are linear; convert to sRGB for the legend swatches.
		const channel = (value: number) =>
			Math.round(
				255 * (value <= 0.0031308 ? 12.92 * value : 1.055 * value ** (1 / 2.4) - 0.055)
			);
		return `rgb(${channel(red)} ${channel(green)} ${channel(blue)})`;
	}
</script>

<svelte:head>
	<title>多液体タンク | powder-play</title>
	<meta
		name="description"
		content="20 cm の水槽で、密度と粘性の違う液体を揺すり、傾け、入れ替える WebGPU MLS-MPM の実験室。"
	/>
</svelte:head>

<main class="page">
	<header class="page-header">
		<div>
			<a class="back-link" href="/labs">← Labs</a>
			<h1>多液体タンク</h1>
			<p>MLS-MPM / WebGPU · 固定小数点 atomic P2G · 2 つの速度場 · Tait 型状態方程式</p>
		</div>
		<span class="experiment-badge">試作</span>
	</header>

	<div class="workspace">
		<section class="simulation-section" aria-labelledby="scene-title">
			<div class="section-heading">
				<div>
					<h2 id="scene-title">200 mm × 200 mm の箱に液体 {(fillFraction * 100).toFixed(0)}%</h2>
					<p>
						画面全体が計算領域です。画面をドラッグすると、箱の中心から指の方向が「下」になります。
					</p>
				</div>
				<span class="closed-badge">四辺閉鎖</span>
			</div>

			<div class="simulation-frame">
				<canvas
					bind:this={canvas}
					aria-label="200 mm角の閉じた箱で動く複数の液体のシミュレーション"
					onpointerdown={handlePointerDown}
					onpointermove={handlePointerMove}
					onpointerup={handlePointerEnd}
					onpointercancel={handlePointerEnd}
					onlostpointercapture={handlePointerEnd}
				>
					WebGPU 対応ブラウザーが必要です。
				</canvas>
			</div>

			{#if probeRunning}
				<p class="pacing-notice" role="status">
					この端末に合う設定を計測しています。{probeStep}…
				</p>
			{:else if recommended && recommendationOffered && !recommendationApplied}
				<div class="pacing-notice" role="status">
					<p>
						<strong>推奨: {pacingLabel(recommended)}</strong>
						{describeRecommendation(recommended)}
					</p>
					<button
						class="primary-button"
						type="button"
						onclick={() => recommended && setPacing(recommended)}
					>
						この設定にする
					</button>
				</div>
			{:else if measurementSuggested}
				<div class="pacing-notice" role="status">
					<p>
						処理が追いついていません（処理能力 {(load?.capacity ?? 0).toFixed(2)}×）。この端末に合う設定を計測できます。
					</p>
					<button
						class="primary-button"
						type="button"
						onclick={() => (probeRequested = true)}
						disabled={paused || Boolean(errorMessage)}
					>
						計測する
					</button>
				</div>
			{/if}

			<div class="metrics" aria-label="シミュレーション計測値">
				<div class="metric">
					<span>描画提出 / 秒</span>
					<strong>
						{measuredFps.toFixed(0)}
						<small>
							/ {Number.isInteger(renderTarget) ? renderTarget : renderTarget.toFixed(1)} 目標
						</small>
					</strong>
				</div>
				<div class="metric">
					<span>液体粒子</span>
					<strong>{particleCount.toLocaleString()}</strong>
				</div>
				<div class="metric">
					<span>最終バッチ</span>
					<strong>{lastBatchMicrosteps} <small>microsteps</small></strong>
				</div>
				<div class="metric">
					<span>シミュレーション時刻</span>
					<strong>{simulatedSeconds.toFixed(2)} <small>s</small></strong>
				</div>
				<div class="metric">
					<span>実効時間倍率</span>
					<strong>
						{effectiveSpeed.toFixed(2)}
						<small>×{timeScale === 1 ? '' : `（設定 ${timeScale}×）`}</small>
					</strong>
				</div>
				<div class="metric">
					<span>未処理時間</span>
					<strong>{unprocessedSeconds.toFixed(3)} <small>s</small></strong>
				</div>
			</div>

			<div class="liquid-table-wrapper">
				<table class="liquid-table">
					<caption>
						液体ごとの物性と、潰れていないかの確認。体積保持は粒子が追跡する体積比 J の合計で、
						100% が元の体積です。純度は、まわりにある液体のうち同じ液体が占める割合です。
					</caption>
					<thead>
						<tr>
							<th scope="col">液体</th>
							<th scope="col">密度</th>
							<th scope="col">粘度</th>
							<th scope="col">速度場</th>
							<th scope="col">体積保持</th>
							<th scope="col">J 最小</th>
							<th scope="col">重心の高さ</th>
							<th scope="col">純度</th>
						</tr>
					</thead>
					<tbody>
						{#each sceneLiquids as liquid, index}
							{@const state = summary?.liquids[index]}
							<tr>
								<th scope="row">
									<span class="swatch" style:background={cssColor(liquid.definition.color)}></span>
									{liquid.definition.label}
								</th>
								<td>{liquid.definition.referenceDensityKgPerM3.toLocaleString()} kg/m³</td>
								<td>
									{viscous && liquid.definition.dynamicViscosityPaS > 0
										? `${liquid.definition.dynamicViscosityPaS} Pa·s`
										: '数値粘性のみ'}
								</td>
								<td>{liquid.phaseField === 'water' ? 'A' : 'B'}</td>
								<td>{state ? `${(state.areaRatio * 100).toFixed(2)}%` : '—'}</td>
								<td>{state ? state.determinant.minimum.toFixed(3) : '—'}</td>
								<td>{state ? `${(state.centroidHeightM * 1000).toFixed(1)} mm` : '—'}</td>
								<td>{state ? `${(state.purity * 100).toFixed(0)}%` : '—'}</td>
							</tr>
						{/each}
					</tbody>
					{#if summary}
						<tfoot>
							<tr>
								<th scope="row" colspan="4">液体全体</th>
								<td>{(summary.areaRatio * 100).toFixed(2)}%</td>
								<td colspan="3">
									体積換算の液柱 {(summary.columnHeightM * 1000).toFixed(1)} mm（初期
									{(fillHeightM * 1000).toFixed(1)} mm）· 最大速度
									{summary.maximumSpeedMPerS.toFixed(2)} m/s
								</td>
							</tr>
						</tfoot>
					{/if}
				</table>
			</div>
		</section>

		<aside class="control-panel" aria-label="シミュレーション設定">
			<div class="status-card" role="status" aria-live="polite">
				<span class:running={!paused && !errorMessage} class="status-dot"></span>
				<div>
					<strong>
						{paused && solverReady && !errorMessage
							? 'シミュレーションを一時停止しています。'
							: statusMessage}
					</strong>
					{#if lastBatchMilliseconds > 0}
						<small>直近バッチ {lastBatchMilliseconds.toFixed(1)} ms</small>
					{/if}
				</div>
			</div>

			{#if errorMessage}
				<p class="error-message" role="alert">{errorMessage}</p>
			{/if}

			<div class="button-row">
				<button
					class="primary-button"
					type="button"
					onclick={() => {
						paused = !paused;
					}}
					aria-pressed={paused}
					disabled={!solverReady || Boolean(errorMessage)}
				>
					{paused ? '再開' : '一時停止'}
				</button>
				<button class="secondary-button" type="button" onclick={() => window.location.reload()}>
					最初から
				</button>
			</div>

			<fieldset class="control-group motion-controls">
				<legend>動かす</legend>
				<p class="control-description">
					揺すりは箱を左右に振る加速度です。{SI_LIQUIDS_SHAKE_FREQUENCY_HZ} Hz 付近は液面の揺れと共鳴します。
					転がしは重力の向きを {SI_LIQUIDS_TUMBLE_PERIOD_SECONDS} 秒で一周させます。
				</p>
				<div class="button-row three-buttons">
					<button
						class="secondary-button"
						type="button"
						onclick={() => (shaking = !shaking)}
						aria-pressed={shaking}
						disabled={!solverReady || Boolean(errorMessage)}
					>
						揺する
					</button>
					<button
						class="secondary-button"
						type="button"
						onclick={() => (tumbling = !tumbling)}
						aria-pressed={tumbling}
						disabled={!solverReady || Boolean(errorMessage)}
					>
						転がす
					</button>
					<button
						class="secondary-button"
						type="button"
						onclick={kick}
						disabled={!solverReady || paused || Boolean(errorMessage)}
					>
						突き上げ
					</button>
				</div>
				<label for="shake-amplitude">
					揺すりの強さ <span>{shakeAmplitudeG.toFixed(2)} g</span>
				</label>
				<input
					id="shake-amplitude"
					type="range"
					min="0"
					max={SI_LIQUIDS_MAX_SHAKE_AMPLITUDE_G}
					step="0.05"
					bind:value={shakeAmplitudeG}
				/>
				<label for="shake-frequency">
					揺すりの速さ <span>{shakeFrequencyHz.toFixed(1)} Hz</span>
				</label>
				<input
					id="shake-frequency"
					type="range"
					min={SI_LIQUIDS_MIN_SHAKE_FREQUENCY_HZ}
					max={SI_LIQUIDS_MAX_SHAKE_FREQUENCY_HZ}
					step="0.1"
					bind:value={shakeFrequencyHz}
				/>
			</fieldset>

			<fieldset class="control-group pacing-controls">
				<legend>性能と描画設定</legend>
				<div class="load-status" data-status={probeRunning ? 'probing' : (loadStatus ?? 'unknown')}>
					<strong>
						{#if probeRunning}
							計測中です
						{:else if loadStatus}
							{LOAD_STATUS_LABELS[loadStatus]}
						{:else}
							{paused ? '一時停止中です' : '計測を待っています'}
						{/if}
					</strong>
					{#if load && load.capacity !== null && headroom !== null && !probeRunning}
						<span>
							処理能力 {load.capacity.toFixed(2)}×（{timeScaleLabel(timeScale)}に必要な量の
							{headroom.toFixed(2)} 倍）
						</span>
					{/if}
				</div>
				<p class="control-description">
					処理能力は、いまの設定でこの端末が進められるシミュレーション時間の倍率です。再生速度を下回ると未処理時間が溜まります。
				</p>
				<dl class="property-list">
					<div>
						<dt>GPU が働いている割合</dt>
						<dd>{load ? `${(load.utilization * 100).toFixed(0)}%` : '—'}</dd>
					</div>
					<div>
						<dt>未処理時間の増え方</dt>
						<dd>{load ? `${unprocessedGrowth >= 0 ? '+' : ''}${unprocessedGrowth.toFixed(2)} 秒/秒` : '—'}</dd>
					</div>
					<div>
						<dt>画面の更新</dt>
						<dd>{refreshRateHz > 0 ? `${refreshRateHz} Hz` : '—'}</dd>
					</div>
					<div>
						<dt>キャンバス</dt>
						<dd>{canvasPixels.width}×{canvasPixels.height} px</dd>
					</div>
				</dl>

				<p class="control-label">更新と描画の回数</p>
				<div class="button-row three-buttons" role="group" aria-label="更新と描画の回数">
					{#each SI_LIQUIDS_UPDATE_RATES as option}
						<button
							class="secondary-button"
							type="button"
							onclick={() => setPacing({ updateRate: option })}
							aria-pressed={updateRate === option}
						>
							{option} 回/秒
						</button>
					{/each}
				</div>
				<p class="control-description">
					1 回の更新で進める時間（1/120・1/60・1/30 秒）です。回数を減らすと GPU との往復と描画が減りますが、
					内部の計算ステップ数は変わりません。
				</p>

				<p class="control-label">描画解像度</p>
				<div class="button-row three-buttons" role="group" aria-label="描画解像度">
					{#each SI_LIQUIDS_RENDER_SCALES as option}
						<button
							class="secondary-button"
							type="button"
							onclick={() => setPacing({ renderScale: option })}
							aria-pressed={renderScale === option}
						>
							{RENDER_SCALE_LABELS[option]}
						</button>
					{/each}
				</div>

				<p class="control-label">再生速度</p>
				<div class="button-row three-buttons" role="group" aria-label="再生速度">
					{#each SI_LIQUIDS_TIME_SCALES as option}
						<button
							class="secondary-button"
							type="button"
							onclick={() => setPacing({ timeScale: option })}
							aria-pressed={timeScale === option}
						>
							{timeScaleLabel(option)}
						</button>
					{/each}
				</div>
				<p class="control-description">
					等速に届かない端末では、再生速度を下げると未処理時間が溜まらなくなります。設定を切り替えると、溜まっていた未処理時間は破棄します。
				</p>

				<button
					class="secondary-button full-width"
					type="button"
					onclick={() => (probeRequested = true)}
					disabled={!solverReady || paused || probeRunning || Boolean(errorMessage)}
				>
					{probeRunning ? `計測中: ${probeStep}` : 'この端末に合う設定を計測する'}
				</button>
				{#if probeNote}
					<p class="control-description">{probeNote}</p>
				{/if}
				{#if recommendation && recommended}
					<div class="probe-result">
						<table class="probe-table">
							<caption>
								{timeScaleLabel(recommended.timeScale)}で動かしたときの処理能力の見積もり（画面
								{refreshRateHz > 0 ? refreshRateHz : 60} Hz）。{recommended.timeScale}× を上回れば追いつけます。
							</caption>
							<thead>
								<tr>
									<th scope="col">更新と描画</th>
									{#each SI_LIQUIDS_RENDER_SCALES as scale}
										<th scope="col">解像度 {RENDER_SCALE_LABELS[scale]}</th>
									{/each}
								</tr>
							</thead>
							<tbody>
								{#each SI_LIQUIDS_UPDATE_RATES as rate}
									<tr>
										<th scope="row">{rate} 回/秒</th>
										{#each SI_LIQUIDS_RENDER_SCALES as scale}
											{@const estimate = recommendation.estimates.find(
												(candidate) =>
													candidate.updateRate === rate &&
													candidate.renderScale === scale &&
													candidate.timeScale === recommended.timeScale
											)}
											<td
												class:recommended-cell={recommended.updateRate === rate &&
													recommended.renderScale === scale}
											>
												{estimate ? `${estimate.capacity.toFixed(2)}×` : '—'}
											</td>
										{/each}
									</tr>
								{/each}
							</tbody>
						</table>
						<p class="control-description">
							<strong>推奨: {pacingLabel(recommended)}</strong>
							{describeRecommendation(recommended)}
						</p>
						{#if recommendationApplied}
							<p class="control-description">いまの設定が推奨と同じです。</p>
						{:else}
							<button
								class="primary-button full-width"
								type="button"
								onclick={() => setPacing(recommended)}
							>
								この設定にする
							</button>
						{/if}
					</div>
				{/if}
			</fieldset>

			<fieldset class="control-group">
				<legend>はじめの並べ方</legend>
				<p class="control-description">
					現在: {ARRANGEMENTS.find(({ value }) => value === arrangement)?.hint}。切り替えると初期状態から再開します。
				</p>
				<div class="button-row three-buttons">
					{#each ARRANGEMENTS as option}
						<a
							href={labHref({ start: option.value })}
							data-sveltekit-reload
							aria-current={arrangement === option.value ? 'page' : undefined}
						>
							{option.label}
						</a>
					{/each}
				</div>
			</fieldset>

			<fieldset class="control-group">
				<legend>液体の量</legend>
				<p class="control-description">
					箱の高さに対する液体の割合です。SI 水槽ラボは 25% です。切り替えると初期状態から再開します。
				</p>
				<div class="button-row four-buttons">
					{#each FILL_FRACTIONS as option}
						<a
							href={labHref({ fill: option })}
							data-sveltekit-reload
							aria-current={fillFraction === option ? 'page' : undefined}
						>
							{(option * 100).toFixed(0)}%
						</a>
					{/each}
				</div>
			</fieldset>

			<fieldset class="control-group">
				<legend>液体の組み合わせ</legend>
				<div class="button-row">
					{#each LIQUID_SETS as option}
						<a
							href={labHref({ liquids: option.ids })}
							data-sveltekit-reload
							aria-current={liquidIds.join(',') === option.ids.join(',') ? 'page' : undefined}
						>
							{option.label}
						</a>
					{/each}
				</div>
				<p class="control-description">
					粘性: {viscous ? 'あり（標準）' : 'なし（比較用）'}。なしにすると、どの液体も水のように動きます。
				</p>
				<div class="button-row">
					<a
						href={labHref({ viscosity: true })}
						data-sveltekit-reload
						aria-current={viscous ? 'page' : undefined}
					>
						粘性あり
					</a>
					<a
						href={labHref({ viscosity: false })}
						data-sveltekit-reload
						aria-current={!viscous ? 'page' : undefined}
					>
						粘性なし
					</a>
				</div>
			</fieldset>

			<fieldset class="control-group">
				<legend>粒子数</legend>
				<p class="control-description">
					現在: {particleCount.toLocaleString('ja-JP')} 粒子。液体の量は同じまま、粒子間隔だけを変えます。
				</p>
				<div class="button-row">
					<a
						href={labHref({ refinement: 1 })}
						data-sveltekit-reload
						aria-current={particleRefinement === 1 ? 'page' : undefined}
					>
						標準
					</a>
					<a
						href={labHref({ refinement: 2 })}
						data-sveltekit-reload
						aria-current={particleRefinement === 2 ? 'page' : undefined}
					>
						4 倍
					</a>
				</div>
			</fieldset>

			<fieldset class="control-group gravity-controls">
				<legend>重力・端末の傾き</legend>
				<p class="control-description">
					手動ベクトルは合成して最大 1 g に制限します。現在値:
					x {(appliedTilt.x * SI_LIQUIDS_STANDARD_GRAVITY_M_PER_S2).toFixed(2)}、y
					{(appliedTilt.y * SI_LIQUIDS_STANDARD_GRAVITY_M_PER_S2).toFixed(2)} m/s²（y 正方向は画面下）
				</p>
				<label for="gravity-x">
					左右方向 <span>{manualGravityX.toFixed(2)} g</span>
				</label>
				<input
					id="gravity-x"
					type="range"
					min="-1"
					max="1"
					step="0.01"
					bind:value={manualGravityX}
				/>
				<label for="gravity-y">
					上下方向 <span>{manualGravityY.toFixed(2)} g</span>
				</label>
				<input
					id="gravity-y"
					type="range"
					min="-1"
					max="1"
					step="0.01"
					bind:value={manualGravityY}
				/>
				<button
					class="secondary-button full-width"
					type="button"
					onclick={toggleDeviceOrientation}
					disabled={orientationStatus === 'unsupported' || orientationStatus === 'requesting'}
				>
					{orientationStatus === 'enabled' ? '端末センサーを停止' : '端末の傾きを使う'}
				</button>
				<p class="sensor-message">{orientationMessage}</p>
			</fieldset>

			<fieldset class="control-group">
				<legend>描画方式</legend>
				<div class="button-row" role="group" aria-label="描画方式">
					<button
						class="secondary-button"
						type="button"
						onclick={() => (renderMode = 'fluid')}
						aria-pressed={renderMode === 'fluid'}
					>
						液面
					</button>
					<button
						class="secondary-button"
						type="button"
						onclick={() => (renderMode = 'particles')}
						aria-pressed={renderMode === 'particles'}
					>
						粒子
					</button>
				</div>
			</fieldset>

			<fieldset class="control-group">
				<legend>数値近似</legend>
				<dl class="property-list">
					<div>
						<dt>格子</dt>
						<dd>
							{SI_FLUID_GRID.cellsX}×{SI_FLUID_GRID.cellsY}（{(SI_FLUID_GRID.cellSize * 1000).toFixed(0)} mm）
						</dd>
					</div>
					<div>
						<dt>面外厚さ d</dt>
						<dd>{(MPM_SI_BOX_DOMAIN.extrusionDepthM * 1000).toFixed(0)} mm</dd>
					</div>
					<div>
						<dt>計算用有効音速</dt>
						<dd>全液体 {SI_FLUID_EFFECTIVE_SOUND_SPEED_M_PER_S} m/s</dd>
					</div>
					<div>
						<dt>CFL 上限</dt>
						<dd>{SI_LIQUIDS_COURANT_LIMIT}</dd>
					</div>
					<div>
						<dt>壁の接線摩擦</dt>
						<dd>なし（free-slip）</dd>
					</div>
				</dl>
				<p class="caution">
					油とシロップは違いが見えるように誇張した例示用の液体で、実在の液体の物性ではありません。
					20 m/s の音速も計算量を抑えるための数値近似です。
				</p>
			</fieldset>

			<p class="scope-note">
				速度場 A と B の液体は接触で押し合い、混ざりません。同じ速度場の液体（油とシロップ）は
				出会うと混ざり、密度差でゆっくり分かれます。表面張力、濡れ、界面の摩擦、上部の空気は扱っていません。
			</p>
		</aside>
	</div>
</main>

<style>
	.page,
	.page :global(*) {
		box-sizing: border-box;
	}

	.page {
		min-height: 100svh;
		padding: clamp(1rem, 3vw, 2.5rem);
		background: #0b1220;
		color: #e5edf7;
		font-family:
			Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI",
			sans-serif;
	}

	.page-header,
	.section-heading {
		display: flex;
		align-items: flex-start;
		justify-content: space-between;
		gap: 1rem;
	}

	.page-header {
		max-width: 1440px;
		margin: 0 auto 1.5rem;
	}

	.page-header h1 {
		margin: 0.35rem 0 0.25rem;
		font-size: clamp(1.5rem, 3vw, 2.15rem);
		letter-spacing: -0.035em;
	}

	.page-header p,
	.section-heading p {
		margin: 0;
		color: #98a9bd;
	}

	.back-link {
		color: #78baff;
		font-size: 0.9rem;
		text-decoration: none;
	}

	.back-link:hover {
		text-decoration: underline;
	}

	.experiment-badge,
	.closed-badge {
		display: inline-flex;
		align-items: center;
		border: 1px solid #36506c;
		border-radius: 999px;
		color: #a9d4ff;
		font-size: 0.78rem;
		font-weight: 700;
		padding: 0.35rem 0.7rem;
		white-space: nowrap;
	}

	.workspace {
		display: grid;
		grid-template-columns: minmax(0, 1fr) minmax(300px, 360px);
		gap: clamp(1rem, 2.2vw, 2rem);
		max-width: 1440px;
		margin: 0 auto;
		align-items: start;
	}

	.simulation-section,
	.control-panel {
		min-width: 0;
	}

	.section-heading {
		align-items: center;
		margin-bottom: 0.8rem;
	}

	.section-heading h2 {
		margin: 0 0 0.25rem;
		font-size: 1.05rem;
	}

	.section-heading p {
		font-size: 0.82rem;
		line-height: 1.5;
	}

	.simulation-frame {
		width: min(100%, 76vh);
		aspect-ratio: 1;
		margin: 0 auto;
		overflow: hidden;
		border: 1px solid #52657b;
		border-radius: 0.75rem;
		background: #0d1a27;
		box-shadow: 0 18px 50px #0005;
	}

	canvas {
		display: block;
		width: 100%;
		height: 100%;
		touch-action: none;
		cursor: grab;
	}

	canvas:active {
		cursor: grabbing;
	}

	.pacing-notice {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: 0.8rem;
		width: min(100%, 76vh);
		margin: 0.8rem auto 0;
		padding: 0.7rem 0.8rem;
		border: 1px solid #8a6a2b;
		border-radius: 0.65rem;
		background: #2a2418;
		color: #f1d6a6;
		font-size: 0.82rem;
		line-height: 1.5;
	}

	.pacing-notice p {
		margin: 0;
	}

	.pacing-notice strong {
		display: block;
		color: #ffe7b8;
	}

	.pacing-notice button {
		flex: 0 0 auto;
		padding: 0 0.9rem;
	}

	.metrics {
		display: grid;
		grid-template-columns: repeat(3, minmax(0, 1fr));
		gap: 0.65rem;
		margin-top: 0.8rem;
	}

	.metric {
		display: grid;
		gap: 0.25rem;
		min-width: 0;
		padding: 0.7rem 0.8rem;
		border: 1px solid #233449;
		border-radius: 0.65rem;
		background: #101b2b;
	}

	.metric span,
	.metric small {
		color: #93a5ba;
		font-size: 0.72rem;
	}

	.metric strong {
		font-variant-numeric: tabular-nums;
		font-size: 1rem;
		overflow-wrap: anywhere;
	}

	.liquid-table-wrapper {
		margin-top: 0.8rem;
		overflow-x: auto;
		border: 1px solid #233449;
		border-radius: 0.65rem;
		background: #101b2b;
	}

	.liquid-table {
		width: 100%;
		border-collapse: collapse;
		font-size: 0.8rem;
		font-variant-numeric: tabular-nums;
	}

	.liquid-table caption {
		padding: 0.7rem 0.8rem 0.5rem;
		color: #9aadc2;
		font-size: 0.76rem;
		line-height: 1.5;
		text-align: left;
	}

	.liquid-table th,
	.liquid-table td {
		padding: 0.45rem 0.8rem;
		border-top: 1px solid #233449;
		text-align: right;
		white-space: nowrap;
	}

	.liquid-table th:first-child {
		text-align: left;
	}

	.liquid-table thead th {
		color: #93a5ba;
		font-size: 0.72rem;
		font-weight: 600;
	}

	.liquid-table tfoot td:last-child {
		color: #9aadc2;
		white-space: normal;
	}

	.swatch {
		display: inline-block;
		width: 0.7rem;
		height: 0.7rem;
		margin-right: 0.4rem;
		border-radius: 50%;
		vertical-align: -0.05rem;
	}

	.control-panel {
		display: grid;
		gap: 0.9rem;
	}

	.status-card {
		display: flex;
		align-items: center;
		gap: 0.7rem;
		min-height: 3.5rem;
		padding: 0.8rem 0.9rem;
		border: 1px solid #283b50;
		border-radius: 0.75rem;
		background: #101b2b;
	}

	.status-card strong,
	.status-card small {
		display: block;
	}

	.status-card strong {
		font-size: 0.88rem;
	}

	.status-card small {
		margin-top: 0.2rem;
		color: #93a5ba;
		font-size: 0.75rem;
	}

	.status-dot {
		width: 0.65rem;
		height: 0.65rem;
		flex: 0 0 auto;
		border-radius: 50%;
		background: #718096;
	}

	.status-dot.running {
		background: #43d39e;
		box-shadow: 0 0 0.65rem #43d39e88;
	}

	.button-row {
		display: grid;
		grid-template-columns: 1fr 1fr;
		gap: 0.65rem;
	}

	.three-buttons {
		grid-template-columns: repeat(3, minmax(0, 1fr));
	}

	.four-buttons {
		grid-template-columns: repeat(4, minmax(0, 1fr));
	}

	.button-row a {
		color: #a9d4ff;
		padding: 0.65rem 0.4rem;
		border: 1px solid #36506c;
		border-radius: 0.55rem;
		font-size: 0.86rem;
		text-align: center;
		text-decoration: none;
	}

	.button-row a[aria-current='page'] {
		background: #1d3650;
		font-weight: 700;
	}

	.button-row button[aria-pressed='true']:not(.primary-button) {
		border-color: #3f9ef4;
		background: #1d3650;
		color: #fff;
	}

	button {
		min-height: 2.7rem;
		border-radius: 0.55rem;
		font: inherit;
		font-size: 0.88rem;
		font-weight: 700;
		cursor: pointer;
	}

	button:focus-visible,
	input:focus-visible,
	a:focus-visible {
		outline: 3px solid #81c5ff;
		outline-offset: 2px;
	}

	button:disabled {
		cursor: not-allowed;
		opacity: 0.55;
	}

	.primary-button {
		border: 1px solid #3f9ef4;
		background: #1675c8;
		color: white;
	}

	.primary-button:hover:not(:disabled) {
		background: #2388dc;
	}

	.secondary-button {
		border: 1px solid #3a4f66;
		background: #162438;
		color: #d9e6f5;
	}

	.secondary-button:hover:not(:disabled) {
		background: #20344c;
	}

	.control-group {
		display: grid;
		gap: 0.6rem;
		margin: 0;
		padding: 0.9rem;
		border: 1px solid #283b50;
		border-radius: 0.75rem;
		background: #101b2b;
	}

	.control-group legend {
		padding: 0 0.3rem;
		font-size: 0.9rem;
		font-weight: 750;
	}

	.load-status {
		display: grid;
		gap: 0.2rem;
		padding: 0.6rem 0.7rem;
		border-left: 3px solid #718096;
		background: #0c1624;
		font-size: 0.8rem;
	}

	.load-status strong {
		font-size: 0.9rem;
	}

	.load-status span {
		color: #9aadc2;
		font-variant-numeric: tabular-nums;
	}

	.load-status[data-status='comfortable'] {
		border-left-color: #43d39e;
	}

	.load-status[data-status='tight'],
	.load-status[data-status='probing'] {
		border-left-color: #e6a746;
	}

	.load-status[data-status='overloaded'] {
		border-left-color: #e2647a;
	}

	.control-label {
		margin: 0.2rem 0 0;
		font-size: 0.82rem;
	}

	.probe-result {
		display: grid;
		gap: 0.6rem;
	}

	.probe-table {
		width: 100%;
		border-collapse: collapse;
		font-size: 0.78rem;
		font-variant-numeric: tabular-nums;
	}

	.probe-table caption {
		padding-bottom: 0.4rem;
		color: #9aadc2;
		line-height: 1.5;
		text-align: left;
	}

	.probe-table th,
	.probe-table td {
		padding: 0.35rem 0.4rem;
		border-top: 1px solid #233449;
		text-align: right;
	}

	.probe-table th:first-child {
		text-align: left;
	}

	.probe-table thead th {
		color: #93a5ba;
		font-weight: 600;
	}

	.probe-table .recommended-cell {
		background: #1d3650;
		color: #fff;
		font-weight: 700;
	}

	.control-description strong {
		display: block;
		color: #e5edf7;
	}

	.control-description,
	.sensor-message {
		margin: 0;
		color: #9aadc2;
		font-size: 0.78rem;
		line-height: 1.5;
	}

	label {
		display: flex;
		justify-content: space-between;
		gap: 0.75rem;
		font-size: 0.82rem;
	}

	label span {
		color: #a9d4ff;
		font-variant-numeric: tabular-nums;
	}

	input[type='range'] {
		width: 100%;
		margin: 0 0 0.35rem;
		accent-color: #55adf5;
	}

	.full-width {
		width: 100%;
	}

	.property-list {
		display: grid;
		gap: 0.4rem;
		margin: 0;
	}

	.property-list div {
		display: flex;
		justify-content: space-between;
		gap: 0.8rem;
		font-size: 0.8rem;
	}

	.property-list dt {
		color: #9aadc2;
	}

	.property-list dd {
		margin: 0;
		font-variant-numeric: tabular-nums;
		text-align: right;
	}

	.caution,
	.scope-note,
	.error-message {
		margin: 0;
		font-size: 0.78rem;
		line-height: 1.55;
	}

	.caution {
		padding: 0.65rem;
		border-left: 3px solid #e6a746;
		background: #2a2418;
		color: #f1d6a6;
	}

	.scope-note {
		color: #9aadc2;
	}

	.error-message {
		padding: 0.75rem;
		border: 1px solid #8d3d49;
		border-radius: 0.6rem;
		background: #351c27;
		color: #ffd5da;
		overflow-wrap: anywhere;
	}

	@media (max-width: 900px) {
		.workspace {
			grid-template-columns: minmax(0, 1fr);
		}

		.simulation-frame,
		.pacing-notice {
			width: min(100%, 70vh, 720px);
		}

		.control-panel {
			grid-template-columns: repeat(2, minmax(0, 1fr));
		}

		.status-card,
		.button-row,
		.pacing-controls,
		.motion-controls,
		.gravity-controls,
		.error-message,
		.scope-note {
			grid-column: 1 / -1;
		}
	}

	@media (max-width: 560px) {
		.page {
			padding: 1rem 0.75rem 1.5rem;
		}

		.page-header {
			margin-bottom: 1rem;
		}

		.control-panel {
			grid-template-columns: minmax(0, 1fr);
		}

		.metrics {
			grid-template-columns: repeat(2, minmax(0, 1fr));
		}
	}
</style>
