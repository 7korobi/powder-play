#!/usr/bin/env node
// Measures the multi-liquid lab on an Android phone connected over USB, without deploying:
// starts this checkout's dev server, maps it to the phone's localhost with adb, drives the phone's
// Chrome over the DevTools protocol, and saves what it reads as JSON.
//
//   node scripts/device-measure/measure-android.mjs            about 5 minutes
//   node scripts/device-measure/measure-android.mjs --quick    skips the probe and the sustained run
//
// Needs adb (Android platform-tools) on PATH, USB debugging allowed on the phone, and Chrome on it.
// Keep the phone unlocked with Chrome in front while it runs.
// Output: scripts/device-measure/results/<time>-<model>.json, latest.json, status.json, last-run.log.
//
// Options: --serial <id>, --port <dev server port, 5199>, --cdp-port <9333>,
//          --skip lab,probe,bench,liquids,particles,sustained,cpu,readback,implicit or --only <the same names>,
//          --adb <path to adb> (or the ADB environment variable) when adb is not on PATH,
//          --no-adb --cdp-url http://127.0.0.1:9222 (drive a desktop Chrome instead; for checking this script).
import { spawn, spawnSync } from 'node:child_process';
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, '../..');
const resultsDir = join(here, 'results');
const logFile = join(resultsDir, 'last-run.log');
const statusFile = join(resultsDir, 'status.json');

const argv = process.argv.slice(2);
const flag = (name) => argv.includes(`--${name}`);
const option = (name, fallback) => {
	const index = argv.indexOf(`--${name}`);
	return index >= 0 && argv[index + 1] ? argv[index + 1] : fallback;
};
const quick = flag('quick');
const useAdb = !flag('no-adb');
const rehearsal = flag('rehearsal'); // tiny runs, to check the plumbing on a slow software adapter
const port = Number(option('port', 5199));
const cdpPort = Number(option('cdp-port', 9333));
const cdpBase = option('cdp-url', `http://127.0.0.1:${cdpPort}`);
const skip = new Set(option('skip', '').split(',').filter(Boolean));
const only = new Set(option('only', '').split(',').filter(Boolean));
const pageBase = `http://localhost:${port}`;
let serial = option('serial', '');
const ADB = option('adb', process.env.ADB || 'adb');

const CHROME = 'com.android.chrome';
const SHAKE = { kind: 'shake', amplitudeG: 0.5, frequencyHz: 2, settleAfterSeconds: 3 };

class Fail extends Error {}

mkdirSync(resultsDir, { recursive: true });
writeFileSync(logFile, '');
const startedAt = new Date();
const clock = () => new Date().toISOString().slice(11, 19);
function log(line = '') {
	console.log(line);
	appendFileSync(logFile, `[${clock()}] ${line}\n`);
}
function setStatus(stage, extra = {}) {
	writeFileSync(statusFile, JSON.stringify({ stage, at: new Date().toISOString(), ...extra }, null, 1));
}

// ---------------------------------------------------------------- adb

function adbRaw(args, { allowFail = false, timeout = 20_000 } = {}) {
	const out = spawnSync(ADB, args, { encoding: 'utf8', timeout });
	if (out.error) {
		if (out.error.code === 'ENOENT') {
			throw new Fail(
				'adb が見つかりません。Android platform-tools を入れてください（Homebrew なら `brew install --cask android-platform-tools`）。' +
					'zip を展開して使う場合は、--adb <platform-tools/adb の場所> を付けて実行してください。'
			);
		}
		throw new Fail(`adb を実行できませんでした: ${out.error.message}`);
	}
	if (out.status !== 0 && !allowFail) {
		throw new Fail(`adb ${args.join(' ')} が失敗しました: ${(out.stderr || out.stdout || '').trim()}`);
	}
	return (out.stdout ?? '').trim();
}
const adb = (args, options) => adbRaw(serial ? ['-s', serial, ...args] : args, options);
const shell = (command, options) => adb(['shell', command], { allowFail: true, ...options });

function pickDevice() {
	const devices = adbRaw(['devices'])
		.split('\n')
		.slice(1)
		.map((line) => line.trim().split(/\s+/))
		.filter(([id]) => id);
	if (serial) {
		const found = devices.find(([id]) => id === serial);
		if (!found) throw new Fail(`--serial ${serial} の端末が adb devices にありません。`);
		devices.splice(0, devices.length, found);
	}
	if (devices.length === 0) {
		throw new Fail(
			'端末が見つかりません。端末の「開発者向けオプション」で「USB デバッグ」をオンにし、ケーブルがデータ通信に対応しているか確かめてください。'
		);
	}
	const unauthorized = devices.filter(([, state]) => state === 'unauthorized');
	if (unauthorized.length === devices.length) {
		throw new Fail('端末の画面に出ている「USB デバッグを許可しますか？」を許可してから、もう一度実行してください。');
	}
	const ready = devices.filter(([, state]) => state === 'device');
	if (ready.length === 0) throw new Fail(`端末が使える状態ではありません: ${devices.map((d) => d.join(' ')).join(', ')}`);
	if (ready.length > 1) {
		throw new Fail(`端末が複数あります。--serial で指定してください: ${ready.map(([id]) => id).join(', ')}`);
	}
	serial = ready[0][0];
}

function deviceInfo() {
	const prop = (name) => shell(`getprop ${name}`);
	const version = /versionName=(\S+)/.exec(shell(`dumpsys package ${CHROME}`))?.[1] ?? null;
	return {
		manufacturer: prop('ro.product.manufacturer'),
		model: prop('ro.product.model'),
		android: prop('ro.build.version.release'),
		sdk: Number(prop('ro.build.version.sdk')) || null,
		soc: [prop('ro.soc.manufacturer'), prop('ro.soc.model')].filter(Boolean).join(' ') || null,
		platform: prop('ro.board.platform') || prop('ro.hardware') || null,
		chrome: version
	};
}

/** Battery temperature, thermal status and battery saver: what makes two runs differ. */
function deviceState() {
	if (!useAdb) return null;
	const battery = shell('dumpsys battery');
	const number = (pattern) => {
		const match = pattern.exec(battery);
		return match ? Number(match[1]) : null;
	};
	const temperature = number(/temperature:\s*(-?\d+)/);
	const thermal = /Thermal Status:\s*(\d+)/.exec(shell('dumpsys thermalservice'))?.[1];
	return {
		batteryLevel: number(/level:\s*(\d+)/),
		batteryTemperatureC: temperature === null ? null : temperature / 10,
		charging: /(AC|USB|Wireless) powered:\s*true/.test(battery),
		thermalStatus: thermal === undefined ? null : Number(thermal),
		batterySaver: shell('settings get global low_power') === '1'
	};
}

// ---------------------------------------------------------------- dev server

let server;
async function startDevServer() {
	const vite = join(root, 'node_modules/vite/bin/vite.js');
	if (!existsSync(vite)) throw new Fail('node_modules がありません。リポジトリの直下で `npm install` を実行してください。');
	// 127.0.0.1, because adb connects the phone's localhost to the IPv4 loopback of this machine.
	server = spawn(process.execPath, [vite, 'dev', '--host', '127.0.0.1', '--port', String(port), '--strictPort'], {
		cwd: root,
		stdio: ['ignore', 'pipe', 'pipe']
	});
	let output = '';
	const keep = (chunk) => {
		output += chunk;
		appendFileSync(logFile, String(chunk).replace(/^/gm, '    [vite] '));
	};
	server.stdout.on('data', keep);
	server.stderr.on('data', keep);
	let exited = false;
	server.on('exit', () => (exited = true));
	const deadline = Date.now() + 90_000;
	while (Date.now() < deadline) {
		if (exited) throw new Fail(`開発サーバーを起動できませんでした（ポート ${port}）:\n${output.trim().slice(-600)}`);
		try {
			const response = await fetch(`http://127.0.0.1:${port}/labs`, { signal: AbortSignal.timeout(20_000) });
			if (response.ok) return;
		} catch {
			// not listening yet
		}
		await sleep(500);
	}
	throw new Fail('開発サーバーが 90 秒で応答しませんでした。');
}

// ---------------------------------------------------------------- DevTools protocol

class Cdp {
	static open(url) {
		return new Promise((resolveOpen, rejectOpen) => {
			const socket = new WebSocket(url);
			const cdp = new Cdp(socket);
			socket.addEventListener('open', () => resolveOpen(cdp));
			socket.addEventListener('error', () => rejectOpen(new Fail('ページの DevTools に接続できませんでした。')));
		});
	}
	constructor(socket) {
		this.socket = socket;
		this.nextId = 1;
		this.pending = new Map();
		this.waiters = [];
		socket.addEventListener('message', (event) => {
			const message = JSON.parse(event.data);
			if (message.id && this.pending.has(message.id)) {
				const { resolve: done, reject } = this.pending.get(message.id);
				this.pending.delete(message.id);
				if (message.error) reject(new Error(message.error.message));
				else done(message.result);
			} else if (message.method) {
				this.waiters = this.waiters.filter((waiter) => (waiter.method === message.method ? (waiter.done(), false) : true));
			}
		});
		socket.addEventListener('close', () => {
			for (const { reject } of this.pending.values()) reject(new Error('DevTools の接続が切れました。'));
			this.pending.clear();
		});
	}
	send(method, params = {}, timeoutMs = 30_000) {
		return new Promise((done, reject) => {
			const id = this.nextId++;
			const timer = setTimeout(() => {
				this.pending.delete(id);
				reject(new Error(`${method} が ${timeoutMs / 1000} 秒で返りませんでした。`));
			}, timeoutMs);
			this.pending.set(id, {
				resolve: (value) => (clearTimeout(timer), done(value)),
				reject: (error) => (clearTimeout(timer), reject(error))
			});
			this.socket.send(JSON.stringify({ id, method, params }));
		});
	}
	waitEvent(method, timeoutMs) {
		return new Promise((done) => {
			const timer = setTimeout(done, timeoutMs);
			this.waiters.push({ method, done: () => (clearTimeout(timer), done()) });
		});
	}
	async evaluate(expression, timeoutMs = 30_000) {
		const reply = await this.send(
			'Runtime.evaluate',
			{ expression, awaitPromise: true, returnByValue: true, userGesture: true },
			timeoutMs
		);
		if (reply.exceptionDetails) {
			throw new Error(reply.exceptionDetails.exception?.description ?? reply.exceptionDetails.text);
		}
		return reply.result.value;
	}
	async navigate(url) {
		const loaded = this.waitEvent('Page.loadEventFired', 90_000);
		await this.send('Page.navigate', { url });
		await loaded;
		await sleep(700);
		await this.evaluate(`navigator.wakeLock?.request('screen').catch(() => {}); true`).catch(() => {});
	}
	close() {
		this.socket.close();
	}
}

async function cdpJson(path, method = 'GET') {
	const response = await fetch(`${cdpBase}${path}`, { method, signal: AbortSignal.timeout(10_000) });
	if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
	return response.json();
}

async function openPage(url) {
	if (useAdb) {
		adb(['forward', `tcp:${cdpPort}`, 'localabstract:chrome_devtools_remote']);
		shell(`am start -n ${CHROME}/com.google.android.apps.chrome.Main -a android.intent.action.VIEW -d '${url}'`);
	} else {
		await cdpJson(`/json/new?${url}`, 'PUT');
	}
	const deadline = Date.now() + 30_000;
	let lastError = '';
	while (Date.now() < deadline) {
		try {
			const targets = await cdpJson('/json/list');
			const target = targets.find((item) => item.type === 'page' && item.url.startsWith(pageBase));
			if (target) return target;
		} catch (error) {
			lastError = error.message;
		}
		await sleep(1000);
	}
	const sockets = useAdb ? shell('cat /proc/net/unix | grep -a devtools_remote') : '';
	throw new Fail(
		`端末の Chrome のタブを見つけられませんでした（${lastError || 'タブがありません'}）。` +
			'端末のロックを外し、Chrome が開いているか確かめてください。' +
			(sockets ? `\n見つかった DevTools の口: ${sockets.replace(/\s+/g, ' ')}` : '')
	);
}

/** Runs `source` (an async function taking (args, job)) in the page and polls it, so a long run shows progress. */
async function runJob(cdp, name, source, args, timeoutMs) {
	const start = `(() => { const job = { done: false, progress: '' }; window.__measureJob = job;
		(async () => { try { job.result = await (${source})(${JSON.stringify(args ?? null)}, job); } catch (error) { job.error = String(error?.stack ?? error); } job.done = true; })();
		return true; })()`;
	const peek = `(() => { const job = window.__measureJob; return job ? JSON.stringify({ done: job.done, error: job.error ?? null, progress: job.progress }) : null; })()`;
	for (let attempt = 1; attempt <= 3; attempt += 1) {
		await cdp.evaluate(start);
		const began = Date.now();
		let shown = '';
		for (;;) {
			await sleep(1500);
			let state = null;
			try {
				state = JSON.parse(await cdp.evaluate(peek, 60_000));
			} catch {
				// the page is reloading
			}
			if (state === null) {
				// The dev server reloads the page once when it first bundles a dependency.
				log(`  ${name}: ページが読み込み直されました。やり直します（${attempt} 回目）`);
				await sleep(4000);
				break;
			}
			if (state.progress && state.progress !== shown) {
				shown = state.progress;
				log(`  ${name}: ${shown}`);
			}
			if (state.done) {
				if (state.error) throw new Error(`${name}: ${state.error.split('\n').slice(0, 3).join(' / ')}`);
				return JSON.parse(await cdp.evaluate('JSON.stringify(window.__measureJob.result ?? null)', 60_000));
			}
			if (Date.now() - began > timeoutMs) throw new Error(`${name}: ${timeoutMs / 1000} 秒で終わりませんでした。`);
		}
	}
	throw new Error(`${name}: ページが繰り返し読み込み直されました。`);
}

// ---------------------------------------------------------------- functions that run in the page

const pageEnvironment = async () => {
	const intervals = [];
	await new Promise((done) => {
		let last = 0;
		let count = 0;
		const tick = (time) => {
			if (last) intervals.push(time - last);
			last = time;
			count += 1;
			if (count < 90) requestAnimationFrame(tick);
			else done();
		};
		requestAnimationFrame(tick);
		setTimeout(done, 4000);
	});
	intervals.sort((first, second) => first - second);
	const adapter = await navigator.gpu?.requestAdapter();
	const info = adapter?.info;
	return {
		userAgent: navigator.userAgent,
		webgpu: Boolean(navigator.gpu),
		adapter: adapter
			? {
					vendor: info?.vendor ?? null,
					architecture: info?.architecture ?? null,
					device: info?.device ?? null,
					description: info?.description ?? null,
					isFallbackAdapter: info?.isFallbackAdapter ?? adapter.isFallbackAdapter ?? null,
					features: [...adapter.features].sort(),
					limits: {
						maxComputeInvocationsPerWorkgroup: adapter.limits.maxComputeInvocationsPerWorkgroup,
						maxComputeWorkgroupSizeX: adapter.limits.maxComputeWorkgroupSizeX,
						maxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage,
						maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize
					}
				}
			: null,
		frameIntervalMs: intervals.length ? intervals[intervals.length >> 1] : null,
		frames: intervals.length,
		visibility: document.visibilityState,
		devicePixelRatio: window.devicePixelRatio,
		screen: [screen.width, screen.height],
		hardwareConcurrency: navigator.hardwareConcurrency ?? null,
		deviceMemoryGb: navigator.deviceMemory ?? null
	};
};

const pageLabState = () => {
	const text = (selector) =>
		[...document.querySelectorAll(selector)].map((node) => node.textContent.replace(/\s+/g, ' ').trim());
	const canvas = document.querySelector('canvas');
	return JSON.stringify({
		status: text('.status-card strong')[0] ?? null,
		error: text('.error-message')[0] ?? null,
		metrics: Object.fromEntries(
			[...document.querySelectorAll('.metric')].map((node) => [
				node.querySelector('span')?.textContent.trim(),
				node.querySelector('strong')?.textContent.replace(/\s+/g, ' ').trim()
			])
		),
		loadStatus: document.querySelector('.load-status')?.dataset.status ?? null,
		load: text('.load-status')[0] ?? null,
		properties: text('.pacing-controls .property-list div'),
		notice: text('.pacing-notice')[0] ?? null,
		probeButton: text('.pacing-controls button.full-width')[0] ?? null,
		probeResult: text('.probe-result')[0] ?? null,
		probeTable: [...document.querySelectorAll('.probe-result tr')].map((row) =>
			[...row.querySelectorAll('th, td')].map((cell) => cell.textContent.replace(/\s+/g, ' ').trim())
		),
		pressed: text('.pacing-controls button[aria-pressed="true"]'),
		canvas: canvas ? [canvas.width, canvas.height] : null,
		visibility: document.visibilityState
	});
};

const pageLiquids = async (options, job) => {
	const { runSiLiquidsExperiment } = await import('/src/lib/mpm/experiments/si-liquids-quality.ts');
	return runSiLiquidsExperiment({
		...options,
		onSnapshot: (time, summary) => {
			job.progress = `t=${time.toFixed(2)} 秒、体積保持 ${summary.areaRatio.toFixed(4)}`;
		}
	});
};

/**
 * What the CPU cores could do: a plain JavaScript MLS-MPM microstep (water, Tait, 43x43 grid) in workers.
 * One worker gives the single-thread cost; several independent workers at once give the most that
 * threads could add on this device (slower cores and heat included). Not the solver, and not WebAssembly.
 */
const pageCpu = async (options, job) => {
	const kernel = () => {
		const NW = 43, H = 0.005, D = 4 / (H * H), RHO = 998.2, SOUND = 20, GAMMA = 7.15, G = 9.81, SIZE = 0.2;
		const BULK = (RHO * SOUND * SOUND) / GAMMA;
		const dt = (0.4 * H) / (1.1 * SOUND);
		const make = (n) => {
			const spacing = 0.0025, columns = 80;
			const state = { n, x: new Float32Array(n), y: new Float32Array(n), vx: new Float32Array(n), vy: new Float32Array(n), c: new Float32Array(n * 4), j: new Float32Array(n).fill(1), mass: new Float32Array(NW * NW), mx: new Float32Array(NW * NW), my: new Float32Array(NW * NW), m: RHO * spacing * spacing, v0: spacing * spacing };
			for (let p = 0; p < n; p += 1) { state.x[p] = (p % columns + 0.5) * spacing; state.y[p] = (Math.floor(p / columns) + 0.5) * spacing; }
			return state;
		};
		const step = (s) => {
			const { n, x, y, vx, vy, c, j, mass, mx, my, m, v0 } = s;
			mass.fill(0); mx.fill(0); my.fill(0);
			for (let p = 0; p < n; p += 1) {
				const gx = x[p] / H, gy = y[p] / H, bx = Math.floor(gx - 0.5), by = Math.floor(gy - 0.5), fx = gx - bx, fy = gy - by;
				const wx0 = 0.5 * (1.5 - fx) * (1.5 - fx), wx1 = 0.75 - (fx - 1) * (fx - 1), wx2 = 0.5 * (fx - 0.5) * (fx - 0.5);
				const wy0 = 0.5 * (1.5 - fy) * (1.5 - fy), wy1 = 0.75 - (fy - 1) * (fy - 1), wy2 = 0.5 * (fy - 0.5) * (fy - 0.5);
				const stress = -dt * v0 * D * (-j[p] * BULK * (Math.pow(j[p], -GAMMA) - 1));
				const a00 = m * c[p * 4] + stress, a01 = m * c[p * 4 + 1], a10 = m * c[p * 4 + 2], a11 = m * c[p * 4 + 3] + stress;
				const px = m * vx[p], py = m * vy[p];
				for (let oy = 0; oy < 3; oy += 1) {
					const wy = oy === 0 ? wy0 : oy === 1 ? wy1 : wy2, dy = (oy - fy) * H, row = (by + oy + 1) * NW + bx + 1;
					for (let ox = 0; ox < 3; ox += 1) {
						const w = (ox === 0 ? wx0 : ox === 1 ? wx1 : wx2) * wy, dx = (ox - fx) * H, i = row + ox;
						mass[i] += w * m; mx[i] += w * (px + a00 * dx + a01 * dy); my[i] += w * (py + a10 * dx + a11 * dy);
					}
				}
			}
			for (let i = 0; i < NW * NW; i += 1) {
				if (mass[i] <= 0) continue;
				let ux = mx[i] / mass[i], uy = my[i] / mass[i] - dt * G;
				const nx = (i % NW) - 1, ny = Math.floor(i / NW) - 1;
				if (nx <= 0 && ux < 0) ux = 0; if (nx >= 40 && ux > 0) ux = 0; if (ny <= 0 && uy < 0) uy = 0; if (ny >= 40 && uy > 0) uy = 0;
				mx[i] = ux; my[i] = uy;
			}
			for (let p = 0; p < n; p += 1) {
				const gx = x[p] / H, gy = y[p] / H, bx = Math.floor(gx - 0.5), by = Math.floor(gy - 0.5), fx = gx - bx, fy = gy - by;
				const wx0 = 0.5 * (1.5 - fx) * (1.5 - fx), wx1 = 0.75 - (fx - 1) * (fx - 1), wx2 = 0.5 * (fx - 0.5) * (fx - 0.5);
				const wy0 = 0.5 * (1.5 - fy) * (1.5 - fy), wy1 = 0.75 - (fy - 1) * (fy - 1), wy2 = 0.5 * (fy - 0.5) * (fy - 0.5);
				let ux = 0, uy = 0, b00 = 0, b01 = 0, b10 = 0, b11 = 0;
				for (let oy = 0; oy < 3; oy += 1) {
					const wy = oy === 0 ? wy0 : oy === 1 ? wy1 : wy2, dy = (oy - fy) * H, row = (by + oy + 1) * NW + bx + 1;
					for (let ox = 0; ox < 3; ox += 1) {
						const w = (ox === 0 ? wx0 : ox === 1 ? wx1 : wx2) * wy, dx = (ox - fx) * H, i = row + ox;
						ux += w * mx[i]; uy += w * my[i];
						b00 += w * mx[i] * dx; b01 += w * mx[i] * dy; b10 += w * my[i] * dx; b11 += w * my[i] * dy;
					}
				}
				vx[p] = ux; vy[p] = uy; c[p * 4] = D * b00; c[p * 4 + 1] = D * b01; c[p * 4 + 2] = D * b10; c[p * 4 + 3] = D * b11;
				j[p] = Math.min(2, Math.max(0.5, j[p] * (1 + dt * D * (b00 + b11))));
				x[p] = Math.min(SIZE - 1e-5, Math.max(1e-5, x[p] + dt * ux)); y[p] = Math.min(SIZE - 1e-5, Math.max(1e-5, y[p] + dt * uy));
			}
		};
		self.onmessage = (event) => {
			const { n, milliseconds } = event.data;
			const state = make(n);
			for (let warm = 0; warm < 60; warm += 1) step(state);
			let steps = 0;
			const from = performance.now();
			while (performance.now() - from < milliseconds) { for (let k = 0; k < 20; k += 1) step(state); steps += 20; }
			const elapsed = performance.now() - from;
			let sum = 0;
			for (let p = 0; p < n; p += 1) sum += state.j[p];
			self.postMessage({ steps, elapsed, meanJ: sum / n });
		};
	};
	const url = URL.createObjectURL(new Blob([`(${kernel})()`], { type: 'text/javascript' }));
	const run = (n, workers, milliseconds) =>
		Promise.all(Array.from({ length: workers }, () => new Promise((done, fail) => {
			const worker = new Worker(url);
			worker.onmessage = (event) => { worker.terminate(); done(event.data); };
			worker.onerror = (event) => { worker.terminate(); fail(new Error(event.message)); };
			worker.postMessage({ n, milliseconds });
		})));
	const result = { hardwareConcurrency: navigator.hardwareConcurrency, crossOriginIsolated: self.crossOriginIsolated, single: {}, parallel: [] };
	for (const n of options.particles) {
		const [one] = await run(n, 1, options.milliseconds);
		result.single[n] = { microsecondsPerMicrostep: (one.elapsed * 1000) / one.steps, meanJ: one.meanJ };
		job.progress = `1 スレッド、${n} 粒子: ${result.single[n].microsecondsPerMicrostep.toFixed(0)} µs/microstep`;
	}
	const n = options.particles[0];
	const base = 1e6 / result.single[n].microsecondsPerMicrostep;
	for (const workers of options.workers.filter((count) => count <= Math.max(1, navigator.hardwareConcurrency))) {
		const all = await run(n, workers, options.milliseconds);
		const rates = all.map((one) => (one.steps * 1000) / one.elapsed).sort((first, second) => second - first);
		const total = rates.reduce((sum, rate) => sum + rate, 0);
		result.parallel.push({ workers, totalRelativeToOne: total / base, fastest: rates[0] / base, slowest: rates[rates.length - 1] / base });
		job.progress = `${workers} スレッド同時: 合計で 1 スレッドの ${(total / base).toFixed(2)} 倍`;
	}
	URL.revokeObjectURL(url);
	return result;
};

/** How long a readback takes to come back after a submit with almost no GPU work, on the main thread and in a worker. */
const pageReadback = async (options) => {
	const measure = async (count) => {
		const adapter = await navigator.gpu.requestAdapter();
		const device = await adapter.requestDevice();
		const source = device.createBuffer({ size: 256, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
		const target = device.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
		const module = device.createShaderModule({ code: `@group(0) @binding(0) var<storage, read_write> data: array<f32>;
			@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) { if (id.x == 0u) { data[0] = data[0] + 1.0; } }` });
		const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } });
		const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: source } }] });
		const samples = [];
		for (let k = 0; k < count + 10; k += 1) {
			const encoder = device.createCommandEncoder();
			const pass = encoder.beginComputePass();
			pass.setPipeline(pipeline); pass.setBindGroup(0, group); pass.dispatchWorkgroups(1); pass.end();
			encoder.copyBufferToBuffer(source, 0, target, 0, 256);
			const from = performance.now();
			device.queue.submit([encoder.finish()]);
			await target.mapAsync(GPUMapMode.READ);
			if (k >= 10) samples.push(performance.now() - from);
			target.unmap();
		}
		device.destroy();
		samples.sort((first, second) => first - second);
		return { median: samples[samples.length >> 1], p10: samples[Math.floor(samples.length * 0.1)], p90: samples[Math.floor(samples.length * 0.9)], count: samples.length };
	};
	const main = await measure(options.count);
	const url = URL.createObjectURL(new Blob([`const measure = ${measure}; self.onmessage = async (event) => { try { self.postMessage({ ok: await measure(event.data) }); } catch (error) { self.postMessage({ error: String(error) }); } };`], { type: 'text/javascript' }));
	const worker = await new Promise((done) => {
		const thread = new Worker(url);
		thread.onmessage = (event) => { thread.terminate(); done(event.data.ok ?? { error: event.data.error }); };
		thread.onerror = (event) => { thread.terminate(); done({ error: event.message }); };
		thread.postMessage(options.count);
	});
	URL.revokeObjectURL(url);
	return { main, worker, visibility: document.visibilityState };
};

/**
 * The implicit-pressure CPU prototype (scripts/implicit-pressure/mac-apic.mjs) in one worker, with
 * several liquids. Its source is handed over as text: the dev server does not serve files outside src.
 */
const pageImplicit = async (options, job) => {
	// One worker for all cases, so only the first (a short warm-up) pays for compiling the loops.
	const source = `${options.source}\nself.onmessage = (event) => { try { const result = run(event.data); delete result.samples; self.postMessage({ ok: result }); } catch (error) { self.postMessage({ error: String(error) }); } };`;
	const url = URL.createObjectURL(new Blob([source], { type: 'text/javascript' }));
	const worker = new Worker(url, { type: 'module' });
	const ask = (message) =>
		new Promise((done) => {
			worker.onmessage = (event) => done(event.data);
			worker.onerror = (event) => done({ error: event.message ?? 'worker error' });
			worker.postMessage(message);
		});
	const runs = [];
	try {
		const warm = await ask({ scenario: 'rotating', seconds: options.warmSeconds });
		if (warm.error) throw new Error(warm.error);
		for (const entry of options.cases) {
			const reply = await ask({ ...entry.options, seconds: entry.options.seconds ?? options.seconds });
			if (reply.error) throw new Error(`${entry.label}: ${reply.error}`);
			runs.push({ label: entry.label, ...reply.ok });
			job.progress = `${entry.label}: ${reply.ok.wallSecondsPerSimulatedSecond.toFixed(2)} s/sim-s`;
		}
	} finally {
		worker.terminate();
		URL.revokeObjectURL(url);
	}
	return { runs };
};

// ---------------------------------------------------------------- phases

const result = {
	tool: 'measure-android',
	version: 1,
	startedAt: startedAt.toISOString(),
	options: { quick, rehearsal, skip: [...skip] },
	host: { platform: process.platform, node: process.version },
	device: null,
	environment: null,
	phases: [],
	errors: []
};

async function phase(name, body) {
	if (skip.has(name) || (only.size > 0 && !only.has(name))) return;
	setStatus(name);
	log(`\n== ${name}`);
	const entry = { name, startedAt: new Date().toISOString(), before: deviceState() };
	result.phases.push(entry);
	const began = Date.now();
	try {
		entry.data = await body();
	} catch (error) {
		if (error instanceof Fail) throw error;
		entry.error = String(error.message ?? error);
		result.errors.push(`${name}: ${entry.error}`);
		log(`  失敗: ${entry.error}`);
	}
	entry.seconds = (Date.now() - began) / 1000;
	entry.after = deviceState();
}

const labState = async (cdp) => JSON.parse(await cdp.evaluate(`(${pageLabState})()`));

function labLine(state) {
	const m = state.metrics;
	return `倍率 ${m['実効時間倍率'] ?? '-'}、未処理 ${m['未処理時間'] ?? '-'}、描画 ${m['描画提出 / 秒'] ?? '-'} | ${state.load ?? '-'}`;
}

async function sampleLab(cdp, seconds) {
	const samples = [];
	const from = Date.now();
	while ((Date.now() - from) / 1000 < seconds) {
		await sleep(2000);
		const state = await labState(cdp);
		samples.push({ at: Math.round((Date.now() - from) / 100) / 10, ...state });
	}
	return samples;
}

async function labRun(cdp, query, seconds) {
	await cdp.navigate(`${pageBase}/labs/mpm/liquids${query}`);
	const began = Date.now();
	let state = await labState(cdp);
	while (!state.status?.includes('実行中') && !state.error && Date.now() - began < 150_000) {
		await sleep(1000);
		state = await labState(cdp);
	}
	if (!state.status?.includes('実行中')) {
		const reason = state.error ?? `実行中になりませんでした（状態: ${state.status ?? '不明'}、画面: ${state.visibility}）`;
		log(`  ${query || '既定'}: ${reason}`);
		return { query, startupSeconds: (Date.now() - began) / 1000, error: reason, samples: [] };
	}
	const startupSeconds = (Date.now() - began) / 1000;
	const samples = await sampleLab(cdp, seconds);
	// A phone that cannot keep up starts the lab's own measurement, which hides the capacity for a while.
	const readings = samples.filter((sample) => /処理能力/.test(sample.load ?? ''));
	log(`  ${query || '既定（120 回/秒）'}: ${labLine(readings[readings.length - 1] ?? samples[samples.length - 1])}`);
	return { query, startupSeconds, samples };
}

async function labProbe(cdp) {
	const idle = 'この端末に合う設定を計測する';
	const click = (label, scope) =>
		cdp.evaluate(`(() => { const button = [...document.querySelectorAll(${JSON.stringify(scope)})].find((node) => node.textContent.includes(${JSON.stringify(label)})); if (!button) return false; button.click(); return true; })()`);
	const began = Date.now();
	let state = await labState(cdp);
	let started = false;
	let shown = '';
	// A phone that cannot keep up starts this measurement by itself within a few seconds: wait for that
	// one, and start our own only when none comes.
	for (;;) {
		if (state.probeButton === idle) {
			if (state.probeResult) break;
			if (!started && Date.now() - began > 8000) {
				started = await click(idle, '.pacing-controls button.full-width');
				if (!started) return { error: '計測のボタンが見つかりませんでした。', state };
			}
		} else if (state.probeButton?.startsWith('計測中') && state.probeButton !== shown) {
			shown = state.probeButton;
			log(`  ${shown}`);
		}
		if (Date.now() - began > 240_000) return { error: '計測が 240 秒で終わりませんでした。', state };
		await sleep(1500);
		state = await labState(cdp);
	}
	for (const row of state.probeTable) log(`  ${row.join(' | ')}`);
	if (state.notice) log(`  ${state.notice}`);
	const probe = { seconds: (Date.now() - began) / 1000, automatic: !started, state };
	if (await click('この設定にする', '.probe-result button, .pacing-notice button')) {
		probe.applied = await sampleLab(cdp, 20);
		const last = probe.applied[probe.applied.length - 1];
		log(`  適用後（${last.pressed.join('・')}）: ${labLine(last)} / ${last.properties.slice(0, 2).join('、')}`);
	}
	return probe;
}

function benchSource() {
	const file = readFileSync(join(root, 'scripts/split-acoustics/bench-kernels.browser.js'), 'utf8');
	const body = file.split('\n').filter((line) => !line.startsWith('//')).join('\n').trim();
	const settings = rehearsal
		? { scale: 0.01, runs: 1, warmups: 1, particles: [4480] }
		: { scale: 0.5, runs: 5, warmups: 2, particles: quick ? [4480] : [4480, 17920] };
	return `async () => { window.__benchScale = ${settings.scale}; window.__benchRuns = ${settings.runs}; window.__benchWarmups = ${settings.warmups}; window.__benchParticles = ${JSON.stringify(settings.particles)}; return await ${body}; }`;
}

function liquidsLine(run) {
	const t = run.timing;
	const micro = run.microstepsPerMacrostep;
	const fixed = (value, digits) => (value === null || value === undefined ? '-' : value.toFixed(digits));
	const last = run.snapshots[run.snapshots.length - 1]?.summary;
	return (
		`microstep ${micro.median}/${micro.p95}/${micro.maximum}、棄却 ${run.accounting.retryCount}、` +
		`GPU ${fixed(t.gpuMillisecondsPerSimulationSecond, 0)} ms/シミュレーション秒（${fixed(t.gpuMicrosecondsPerMicrostep, 1)} µs/microstep）、` +
		`実時間 ${fixed(run.wallSeconds / run.accounting.completedSimulationSeconds, 2)} 秒/シミュレーション秒、体積保持 ${fixed(last?.areaRatio, 4)}`
	);
}

async function main() {
	log(`measure-android ${startedAt.toISOString()}${quick ? '（--quick）' : ''}`);
	if (typeof WebSocket !== 'function') throw new Fail(`Node.js ${process.version} には WebSocket がありません。22 以降で実行してください。`);
	setStatus('device');
	if (useAdb) {
		pickDevice();
		result.device = deviceInfo();
		const d = result.device;
		log(`端末: ${d.manufacturer} ${d.model}、Android ${d.android}、Chrome ${d.chrome ?? '（見つかりません）'}、SoC ${d.soc ?? d.platform ?? '不明'}`);
		if (!d.chrome) throw new Fail('端末に Chrome（com.android.chrome）が見つかりません。');
		const state = deviceState();
		log(`電池 ${state.batteryLevel}%、${state.batteryTemperatureC} °C、熱の状態 ${state.thermalStatus ?? '不明'}${state.batterySaver ? '、バッテリーセーバーがオンです（オフにすると本来の性能になります）' : ''}`);
	}
	setStatus('server');
	log('開発サーバーを起動します…');
	await startDevServer();
	if (useAdb) adb(['reverse', `tcp:${port}`, `tcp:${port}`]);
	setStatus('page');
	const target = await openPage(`${pageBase}/labs`);
	const cdp = await Cdp.open(target.webSocketDebuggerUrl);
	const keepAwake = useAdb ? setInterval(() => shell('input keyevent 224'), 20_000) : null;
	try {
		await cdp.send('Page.enable');
		await cdp.send('Runtime.enable');
		await cdp.send('Page.bringToFront').catch(() => {});
		await cdp.navigate(`${pageBase}/labs`);

		result.environment = await runJob(cdp, '環境', pageEnvironment.toString(), null, 60_000);
		const env = result.environment;
		log(`ブラウザー: ${env.userAgent}`);
		if (env.visibility !== 'visible' || env.frames < 10) {
			throw new Fail('端末の画面にページが表示されていません。ロックを外して Chrome を前面にしてから、もう一度実行してください。');
		}
		log(`画面: ${env.frameIntervalMs ? (1000 / env.frameIntervalMs).toFixed(0) : '?'} Hz、${env.screen.join('×')}（倍率 ${env.devicePixelRatio}）`);
		if (!env.webgpu || !env.adapter) {
			throw new Fail(env.webgpu ? 'WebGPU のアダプターを取得できませんでした（この端末の GPU は Chrome の WebGPU の対象外のようです）。' : 'この Chrome には WebGPU がありません。');
		}
		const a = env.adapter;
		log(`GPU: ${[a.vendor, a.architecture, a.device, a.description].filter(Boolean).join(' / ')}、timestamp-query ${a.features.includes('timestamp-query') ? 'あり' : 'なし'}、1 ワークグループ最大 ${a.limits.maxComputeInvocationsPerWorkgroup}`);
		const gpuTiming = a.features.includes('timestamp-query');

		await phase('lab', async () => {
			const seconds = rehearsal ? 6 : 20;
			const runs = [];
			for (const query of rehearsal ? [''] : ['', '?rate=60', '?rate=30']) runs.push(await labRun(cdp, query, seconds));
			return { runs };
		});

		if (!quick && !rehearsal) {
			await phase('probe', async () => {
				await cdp.navigate(`${pageBase}/labs/mpm/liquids`);
				let state = await labState(cdp);
				for (let waited = 0; !state.status?.includes('実行中') && waited < 120; waited += 1) {
					await sleep(1000);
					state = await labState(cdp);
				}
				return labProbe(cdp);
			});
		}

		await phase('bench', async () => {
			await cdp.navigate(`${pageBase}/labs`);
			const bench = await runJob(cdp, '費用の比', benchSource(), null, 600_000);
			const p = bench.particles4480;
			const g = bench.grid;
			const pick = (entry) => (entry?.error ? '失敗' : `${(entry?.gpuUs ?? entry?.wallUs)?.[1] ?? '-'} µs`);
			log(`  ${bench.timestampQuery ? 'GPU 時間' : '実時間'}の中央値（1 dispatch あたり）`);
			log(`  何もしない dispatch 2 回: ${pick(bench.empty?.pair70and29)}（1 ワークグループずつなら ${pick(bench.empty?.pair1and1)}）`);
			log(`  粒子の読み取りだけ: ${pick(p?.gather)}、読み取り + atomic 加算（現行の形）: ${pick(p?.chain)}、スレッドを分けた加算: ${pick(p?.split)}`);
			log(`  格子の反復: ${pick(g?.innerDispatch)}、1 dispatch の中で回す反復: ${pick(g?.innerLoop256)}（256）/ ${pick(g?.innerLoop1024)}（1024）`);
			log(`  分離方式の粒子の処理: ${pick(p?.stiffness)}、係数の組み立て: ${pick(g?.build)}、消去: ${pick(g?.clear)}、読み取り 2 回: ${pick(p?.gatherTwice)}`);
			for (const message of bench.errors ?? []) log(`  エラー: ${message}`);
			if (bench.deviceLost) log(`  GPU の device が失われました: ${bench.deviceLost}`);
			return bench;
		});

		const liquidsRun = async (label, courantLimit, simulationSeconds, scene) => {
			await cdp.navigate(`${pageBase}/labs`);
			const run = await runJob(
				cdp,
				label,
				pageLiquids.toString(),
				{ courantLimit, schedule: SHAKE, simulationSeconds, snapshotSeconds: [simulationSeconds], gpuTiming, ...(scene ? { scene } : {}) },
				900_000
			);
			const count = run.conditions?.particles;
			log(`  ${label}: ${count ? `${count} 粒子、` : ''}${liquidsLine(run)}`);
			return { label, courantLimit, simulationSeconds, scene: scene ?? null, run };
		};

		await phase('liquids', async () => {
			const runs = [];
			// 0.4 again at the end shows how much the phone slowed down while the others ran.
			for (const courantLimit of rehearsal ? [0.6] : [0.4, 0.6, 0.8, 0.4]) {
				runs.push(await liquidsRun(`係数 ${courantLimit}`, courantLimit, rehearsal ? 0.1 : 2));
			}
			return { runs };
		});

		// How much of a microstep depends on the number of particles: what a lighter scene would buy.
		await phase('particles', async () => {
			const variants = [
				['液量 25%', { fillFraction: 0.25 }],
				['液量 50%', { fillFraction: 0.5 }],
				['粒子 4 倍', { particleRefinement: 2 }]
			];
			const runs = [];
			for (const [label, scene] of rehearsal ? variants.slice(0, 1) : variants) {
				runs.push(await liquidsRun(`${label}（係数 0.6）`, 0.6, rehearsal ? 0.1 : 2, scene));
			}
			return { runs };
		});

		await phase('cpu', async () => {
			await cdp.navigate(`${pageBase}/labs`);
			const cores = env.hardwareConcurrency ?? 4;
			const cpu = await runJob(
				cdp,
				'CPU',
				pageCpu.toString(),
				{ particles: [4480, 1600], workers: [...new Set([2, 4, cores - 1, cores])].filter((count) => count >= 2), milliseconds: rehearsal ? 300 : 2500 },
				300_000
			);
			for (const [count, one] of Object.entries(cpu.single)) log(`  1 スレッド、${count} 粒子: ${one.microsecondsPerMicrostep.toFixed(0)} µs/microstep（平均 J ${one.meanJ.toFixed(4)}）`);
			for (const entry of cpu.parallel) log(`  ${entry.workers} スレッド同時: 合計で 1 スレッドの ${entry.totalRelativeToOne.toFixed(2)} 倍（最も速い ${entry.fastest.toFixed(2)}、最も遅い ${entry.slowest.toFixed(2)}）`);
			return cpu;
		});

		await phase('implicit', async () => {
			await cdp.navigate(`${pageBase}/labs`);
			// Three liquids (oil, water, syrup; 70%, 4,480 particles) unless a case says otherwise.
			const cases = [
				{ label: '静止', options: { scenario: 'down' } },
				{ label: '回転', options: { scenario: 'rotating' } },
				{ label: '揺らし', options: { scenario: 'shake' } },
				{ label: '逆さから', options: { scenario: 'down', arrangement: 'inverted' } },
				{ label: '回転（刻みの上限 0.8）', options: { scenario: 'rotating', courant: 0.8 } },
				{ label: '揺らし（水だけ）', options: { scenario: 'shake', liquids: ['water'] } }
			];
			const data = await runJob(
				cdp,
				'陰的な圧力（CPU 1 スレッド）',
				pageImplicit.toString(),
				{ source: readFileSync(join(root, 'scripts/implicit-pressure/mac-apic.mjs'), 'utf8'), cases: rehearsal ? cases.slice(0, 2) : cases, seconds: rehearsal ? 0.5 : 4, warmSeconds: rehearsal ? 0.1 : 0.5 },
				600_000
			);
			log('  1更新（1/120秒）は 8.33 ms 以内なら等速。時間は 中央値/95%点/99%点');
			for (const run of data.runs) {
				const purity = run.end.liquids.length > 1 ? `、純度 ${run.end.liquids.map((liquid) => liquid.purity.toFixed(2)).join('/')}` : '';
				log(`  ${run.label}: ${run.wallSecondsPerSimulatedSecond.toFixed(2)} 秒/シミュレーション秒（処理能力 ${(1 / run.wallSecondsPerSimulatedSecond).toFixed(2)}×）、1更新 ${run.updateMilliseconds.median.toFixed(1)}/${run.updateMilliseconds.p95.toFixed(1)}/${run.updateMilliseconds.p99.toFixed(1)} ms、刻み ${run.stepsPerUpdate.mean.toFixed(2)} 回/更新（最大 ${run.stepsPerUpdate.maximum}）、圧力の反復 ${run.solver.meanIterations.toFixed(1)} 回/刻み${purity}`);
			}
			return data;
		});

		await phase('readback', async () => {
			await cdp.navigate(`${pageBase}/labs`);
			const readback = await runJob(cdp, '読み戻し', pageReadback.toString(), { count: rehearsal ? 20 : 150 }, 120_000);
			const show = (entry) => (entry.error ? `失敗（${entry.error}）` : `${entry.median.toFixed(2)} ms（10%点 ${entry.p10.toFixed(2)}、90%点 ${entry.p90.toFixed(2)}）`);
			log(`  メインスレッド: ${show(readback.main)}`);
			log(`  ワーカー: ${show(readback.worker)}`);
			return readback;
		});

		if (!quick && !rehearsal) {
			await phase('sustained', async () => {
				const runs = [];
				const from = Date.now();
				while ((Date.now() - from) / 1000 < 60 && runs.length < 15) {
					const entry = await liquidsRun(`連続 ${runs.length + 1} 回目（係数 0.6）`, 0.6, 2);
					runs.push({ at: (Date.now() - from) / 1000, state: deviceState(), ...entry });
				}
				return { runs };
			});
		}
	} finally {
		if (keepAwake) clearInterval(keepAwake);
		await cdpJson(`/json/close/${target.id}`).catch(() => {});
		cdp.close();
	}
}

function cleanup() {
	server?.kill();
	if (useAdb && serial) {
		adb(['reverse', '--remove', `tcp:${port}`], { allowFail: true });
		adb(['forward', '--remove', `tcp:${cdpPort}`], { allowFail: true });
	}
}

function save() {
	result.finishedAt = new Date().toISOString();
	const model = (result.device?.model ?? 'desktop').replace(/[^\w.-]+/g, '-');
	const stamp = startedAt.toISOString().replace(/[-:]/g, '').replace('T', '-').slice(0, 15);
	const file = join(resultsDir, `${stamp}-${model}.json`);
	const text = JSON.stringify(result, null, 1);
	writeFileSync(file, text);
	writeFileSync(join(resultsDir, 'latest.json'), text);
	return file;
}

process.on('SIGINT', () => {
	log('中断しました。');
	cleanup();
	setStatus('interrupted', { ok: false });
	process.exit(130);
});

try {
	await main();
	cleanup();
	const file = save();
	log(`\n結果を保存しました: ${file}`);
	if (result.errors.length) log(`途中で失敗した項目: ${result.errors.join(' / ')}`);
	setStatus('done', { ok: result.errors.length === 0, file, errors: result.errors });
} catch (error) {
	cleanup();
	const message = error instanceof Fail ? error.message : String(error?.stack ?? error);
	result.errors.push(message);
	const file = result.device || result.environment ? save() : null;
	log(`\n中止しました: ${message}`);
	setStatus('failed', { ok: false, message, file });
	process.exitCode = 1;
}
