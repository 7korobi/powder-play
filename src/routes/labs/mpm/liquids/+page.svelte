<script lang="ts">
	import { onMount } from 'svelte';
	import { projectDeviceOrientationGravity } from '#lib/input/sensors.js';
	import {
		createExperimentalMpmMlsAtomicGpuSolver,
		type MpmMlsGpuRenderMode,
		type MpmMlsGpuSolver
	} from '#lib/mpm/kernels/solver.js';
	import { deriveMpmMlsGpuCflBounds } from '#lib/mpm/kernels/cfl-bounds.js';
	import { calculateMpmCflStepBatch } from '#lib/mpm/kernels/step-scheduler.js';
	import type { MpmVector2 } from '#lib/mpm/reference/solver.js';
	import {
		SI_FLUID_COURANT_LIMIT,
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
		SI_LIQUIDS_KICK_G,
		SI_LIQUIDS_KICK_SECONDS,
		SI_LIQUIDS_MAX_SHAKE_AMPLITUDE_G,
		SI_LIQUIDS_MAX_SHAKE_FREQUENCY_HZ,
		SI_LIQUIDS_MIN_SHAKE_FREQUENCY_HZ,
		SI_LIQUIDS_SHAKE_AMPLITUDE_G,
		SI_LIQUIDS_SHAKE_FREQUENCY_HZ,
		SI_LIQUIDS_STANDARD_GRAVITY_M_PER_S2,
		SI_LIQUIDS_TUMBLE_PERIOD_SECONDS,
		type SiLiquidsMotion
	} from '#lib/mpm/scenes/si-liquids-motion.js';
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
	let kickUntilSeconds = 0;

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
		return `?start=${start}&fill=${fill}&liquids=${liquids.join(',')}&particles=${refinement}&viscosity=${viscosity ? 1 : 0}`;
	}

	function currentTilt(): MpmVector2 {
		if (dragTilt) return dragTilt;
		return orientationStatus === 'enabled' && hasSensorGravity
			? sensorGravityUnit
			: { x: manualGravityX, y: manualGravityY };
	}

	function currentMotion(simulationSeconds: number): SiLiquidsMotion {
		return {
			tilt: currentTilt(),
			shakeAmplitudeG: shaking ? shakeAmplitudeG : 0,
			shakeFrequencyHz,
			tumblePeriodSeconds: tumbling ? SI_LIQUIDS_TUMBLE_PERIOD_SECONDS : 0,
			...(simulationSeconds < kickUntilSeconds ? { kickG: { x: 0, y: -SI_LIQUIDS_KICK_G } } : {})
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

	function kick(): void {
		kickUntilSeconds = simulatedSeconds + SI_LIQUIDS_KICK_SECONDS;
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
		let liquidIndices: Uint8Array = new Uint8Array(0);
		let particleSpacingM = 0;

		const resizeCanvas = (): void => {
			const bounds = canvas.getBoundingClientRect();
			if (bounds.width <= 0 || bounds.height <= 0) return;
			const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
			const width = Math.max(1, Math.round(bounds.width * pixelRatio));
			const height = Math.max(1, Math.round(bounds.height * pixelRatio));
			if (canvas.width !== width) canvas.width = width;
			if (canvas.height !== height) canvas.height = height;
		};
		const resizeObserver = new ResizeObserver(resizeCanvas);
		resizeObserver.observe(canvas);
		window.addEventListener('resize', resizeCanvas);
		resizeCanvas();

		const submitRender = (activeSolver: MpmMlsGpuSolver, timestamp: number): void => {
			activeSolver.render(renderMode);
			if (renderWindowStartedAt === 0) renderWindowStartedAt = timestamp;
			submittedRenderCount += 1;
		};

		const fail = (cause: unknown): void => {
			paused = true;
			errorMessage = describeError(cause);
			statusMessage = 'シミュレーションを停止しました。';
		};

		const start = async (): Promise<void> => {
			statusMessage = 'WebGPU パイプラインを作成しています。';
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
				{ ...cflBounds, courantLimit: SI_FLUID_COURANT_LIMIT },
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

		// The volume readout needs the particle state; read it between batches, at most twice a
		// second. The interval runs from the end of a readback and a batch must have completed in
		// between, so a slow readback can never crowd out the simulation.
		const readDiagnostics = (activeSolver: MpmMlsGpuSolver): void => {
			diagnosticsPending = true;
			diagnosticsStale = false;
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
					diagnosticsPending = false;
					diagnosticsDueAt = performance.now() + DIAGNOSTICS_INTERVAL_MS;
					if (disposed || solver !== activeSolver || errorMessage) return;
					if (renderRequested) {
						try {
							submitRender(activeSolver, performance.now());
							renderRequested = false;
						} catch (cause) {
							fail(cause);
						}
					}
					pumpSimulation();
				});
		};

		const pumpSimulation = (): void => {
			const activeSolver = solver;
			if (disposed || errorMessage || batchPending || diagnosticsPending || !activeSolver) {
				return;
			}
			if (diagnosticsStale && performance.now() >= diagnosticsDueAt) {
				readDiagnostics(activeSolver);
				return;
			}
			if (paused || simulationAccumulatorSeconds < SI_FLUID_FIXED_STEP_SECONDS) return;
			try {
				const bounds = activeSolver.cflBounds;
				if (bounds === null) {
					throw new Error('この材料から安全な CFL 上限を導出できませんでした。');
				}
				const { gravity, gravityMagnitude, oscillationAmplitude } = siLiquidsAcceleration(
					currentMotion(simulatedSeconds),
					simulatedSeconds,
					SI_FLUID_FIXED_STEP_SECONDS
				);
				const { batch, velocityBound } = calculateMpmCflStepBatch({
					accumulatorSeconds: SI_FLUID_FIXED_STEP_SECONDS,
					elapsedSeconds: 0,
					simulationSpeed: 1,
					fixedStepSeconds: SI_FLUID_FIXED_STEP_SECONDS,
					cellSize: SI_FLUID_GRID.cellSize,
					waveSpeedBound: bounds.waveSpeedBound,
					currentVelocityBound: Math.max(bounds.velocityBound, latestVelocityBound),
					courantLimit: bounds.courantLimit ?? SI_FLUID_COURANT_LIMIT,
					maxMicrosteps: SI_FLUID_MAX_MICROSTEPS_PER_BATCH,
					allowPartialBatch: true,
					gravityMagnitude,
					oscillationAmplitude,
					dragRadius: 0,
					dragStiffness: 0,
					dragDamping: 0
				});
				if (batch.macroStepCount === 0) return;
				simulationAccumulatorSeconds = Math.max(
					0,
					simulationAccumulatorSeconds - batch.simulatedSeconds
				);
				inFlightSeconds = batch.simulatedSeconds;
				batchPending = true;
				const startedAt = performance.now();
				void activeSolver
					.stepCflBatchAdaptive(
						batch.macroStepCount,
						batch.macroDt,
						batch.microstepPlan,
						velocityBound,
						SI_FLUID_MAX_MICROSTEPS_PER_BATCH,
						gravity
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
						diagnosticsStale = true;
					})
					.catch((cause: unknown) => {
						if (!disposed) fail(cause);
					})
					.finally(() => {
						inFlightSeconds = 0;
						batchPending = false;
						if (disposed || solver !== activeSolver || errorMessage) return;
						if (renderRequested) {
							try {
								submitRender(activeSolver, performance.now());
								renderRequested = false;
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

		const renderFrame = (timestamp: number): void => {
			if (disposed) return;
			if (lastFrameTimestamp !== null && !paused && solver) {
				simulationAccumulatorSeconds += Math.max(0, (timestamp - lastFrameTimestamp) / 1000);
			}
			lastFrameTimestamp = timestamp;

			if (renderWindowStartedAt === 0) renderWindowStartedAt = timestamp;
			if (timestamp - renderWindowStartedAt >= 500) {
				measuredFps = (submittedRenderCount * 1000) / (timestamp - renderWindowStartedAt);
				effectiveSpeed =
					((simulatedSeconds - simulationWindowStartedAt) * 1000) /
					(timestamp - renderWindowStartedAt);
				simulationWindowStartedAt = simulatedSeconds;
				submittedRenderCount = 0;
				renderWindowStartedAt = timestamp;
			}

			const activeSolver = solver;
			if (activeSolver && !errorMessage) {
				renderRequested = true;
				// Frames queue behind a pending batch or readback instead of piling up on the GPU.
				if (!batchPending && !diagnosticsPending) {
					try {
						submitRender(activeSolver, timestamp);
						renderRequested = false;
					} catch (cause) {
						fail(cause);
					}
				}
				pumpSimulation();
			}

			unprocessedSeconds = simulationAccumulatorSeconds + inFlightSeconds;
			frameHandle = requestAnimationFrame(renderFrame);
		};

		refreshDeviceOrientationSupport();
		void start().catch(fail);
		frameHandle = requestAnimationFrame(renderFrame);

		return () => {
			disposed = true;
			cancelAnimationFrame(frameHandle);
			resizeObserver.disconnect();
			window.removeEventListener('resize', resizeCanvas);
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

			<div class="metrics" aria-label="シミュレーション計測値">
				<div class="metric">
					<span>描画提出 / 秒</span>
					<strong>{measuredFps.toFixed(0)} <small>/ 120 目標</small></strong>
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
					<strong>{effectiveSpeed.toFixed(2)} <small>×</small></strong>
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
						<dd>{SI_FLUID_COURANT_LIMIT}</dd>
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

		.simulation-frame {
			width: min(100%, 70vh, 720px);
		}

		.control-panel {
			grid-template-columns: repeat(2, minmax(0, 1fr));
		}

		.status-card,
		.button-row,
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
