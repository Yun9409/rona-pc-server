import assert from 'node:assert/strict';
import http from 'node:http';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '..');
const lib = await import(new URL('../dist/lib.mjs', import.meta.url).href);

const PNG_1X1 =
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';

function httpReq(port, method, p, { headers = {}, body } = {}) {
  return new Promise((resolve, reject) => {
    const payload = body === undefined ? undefined : Buffer.from(JSON.stringify(body));
    const r = http.request(
      {
        host: '127.0.0.1',
        port,
        method,
        path: p,
        headers: {
          ...(payload ? { 'Content-Type': 'application/json', 'Content-Length': payload.length } : {}),
          ...headers,
        },
      },
      (res) => {
        const chunks = [];
        res.on('data', (c) => chunks.push(c));
        res.on('end', () => {
          const text = Buffer.concat(chunks).toString('utf8');
          let json = null;
          try {
            json = JSON.parse(text);
          } catch {}
          resolve({ status: res.statusCode, text, json });
        });
      }
    );
    r.on('error', reject);
    if (payload) r.write(payload);
    r.end();
  });
}

async function waitFor(fn, timeoutMs = 25000, stepMs = 40) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    const val = await fn();
    if (val) return val;
    await new Promise((r) => setTimeout(r, stepMs));
  }
  throw new Error('waitFor timed out');
}

describe('RONA PC Server DiT optimization phase 1 regressions', () => {
  let home;
  let modelsRoot;
  let logDir;
  let extraLoraDirA;
  let extraLoraDirB;
  let ctx;
  let server;
  let port;
  const auth = { Authorization: 'Bearer phase1-token' };

  before(async () => {
    home = mkdtempSync(path.join(tmpdir(), 'rona-pc-phase1-'));
    modelsRoot = path.join(home, 'models');
    logDir = path.join(home, 'logs');
    extraLoraDirA = path.join(home, 'custom-loras-alpha');
    extraLoraDirB = path.join(home, 'custom-loras-beta');
    mkdirSync(path.join(modelsRoot, 'comfy', 'diffusion_models'), { recursive: true });
    mkdirSync(path.join(modelsRoot, 'comfy', 'upscale_models'), { recursive: true });
    mkdirSync(extraLoraDirA, { recursive: true });
    mkdirSync(extraLoraDirB, { recursive: true });
    mkdirSync(logDir, { recursive: true });

    writeFileSync(path.join(modelsRoot, 'comfy', 'diffusion_models', 'flux2-dev.gguf'), Buffer.alloc(64));
    writeFileSync(path.join(modelsRoot, 'comfy', 'upscale_models', 'RealESRGAN_x4plus.pth'), Buffer.alloc(64));
    writeFileSync(path.join(extraLoraDirA, 'alpha-style.safetensors'), Buffer.alloc(128));
    writeFileSync(path.join(extraLoraDirB, 'beta-detail.safetensors'), Buffer.alloc(256));

    process.env.RONA_PC_SERVER_HOME = home;
    process.env.MOCK_LOG_DIR = logDir;
    process.env.MOCK_SD_LOAD_MS = '60';
    process.env.MOCK_SD_STEP_MS = '15';
    process.env.MOCK_SD_ENABLE_IMG_GEN = '1';

    const sdMock = path.join(root, 'tests', 'mock', 'sd-mock.mjs');
    const llamaMock = path.join(root, 'tests', 'mock', 'llama-mock.mjs');

    ctx = await lib.createContext({
      logger: () => {},
      configOverride: {
        host: '127.0.0.1',
        port: 0,
        auth_enabled: true,
        auth_token: 'phase1-token',
        allow_localhost_without_auth: false,
        sd_unload_grace_sec: 120,
        comfyui_models_root: path.join(modelsRoot, 'comfy'),
        lora_dirs: [extraLoraDirA, extraLoraDirB],
        outputs_dir: path.join(home, 'outputs'),
        runtime_dir: path.join(home, 'runtime'),
        llama_binary_path: process.execPath,
        llama_binary_prefix_args: [llamaMock],
        sd_binary_path: process.execPath,
        sd_binary_prefix_args: [sdMock],
      },
    });
    server = lib.createHttpServer(ctx);
    await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
    port = server.address().port;
  });

  after(async () => {
    delete process.env.MOCK_SD_ENABLE_IMG_GEN;
    if (ctx) await ctx.manager.unloadAll();
    if (server) await new Promise((resolve) => server.close(resolve));
    rmSync(home, { recursive: true, force: true });
  });

  it('targets stable-diffusion.cpp master-1348-d0c29f3 & llama.cpp b13701+/b13733, defaults SageAttention ON while preserving explicit user modes, guards CPU/legacy/sage3, and persists across reload', () => {
    assert.equal(lib.TARGET_SD_TAG, 'master-1348-d0c29f3');
    assert.equal(lib.MIN_RECOMMENDED_LLAMA_BUILD, 13701);
    assert.equal(lib.TARGET_LLAMA_TAG, 'b13733');

    const defaultPreset = lib.defaultSdPreset();
    assert.equal(defaultPreset.flash_attn, true);
    assert.equal(defaultPreset.attn_type, 'sage');

    const modernProbe = {
      ok: true,
      text: '--listen-ip --listen-port --hires-upscalers-dir --attn-type --flash-attn --conditioning-cache-size --batched-cfg --lora-apply-mode',
      flags: new Set([
        '--listen-ip',
        '--listen-port',
        '--hires-upscalers-dir',
        '--attn-type',
        '--flash-attn',
        '--conditioning-cache-size',
        '--batched-cfg',
        '--lora-apply-mode',
      ]),
    };

    // Default SageAttention ON emits --attn-type sage on CUDA and Vulkan without warnings
    for (const gpu of [
      { backend: 'cuda', deviceName: 'NVIDIA GeForce RTX 4070', computeCap: '8.9', smArch: 'SM89' },
      { backend: 'vulkan', deviceName: 'AMD Radeon RX 7800 XT', computeCap: '', smArch: '' },
    ]) {
      const sageDefault = lib.buildSdArgs({
        host: '127.0.0.1',
        port: 8088,
        hiresUpscalersDir: 'C:\\models\\upscalers',
        gpu,
        preset: defaultPreset,
        probe: modernProbe,
      });
      assert.equal(sageDefault.args[sageDefault.args.indexOf('--attn-type') + 1], 'sage');
      assert.equal(sageDefault.args.includes('--flash-attn'), false);
      assert.deepEqual(sageDefault.warnings, []);
    }

    // CPU-only environment falls back silently for default sage, and warns for explicit GPU kernel
    const cpuFallback = lib.buildSdArgs({
      host: '127.0.0.1',
      port: 8088,
      gpu: { backend: 'cpu', deviceName: 'CPU', computeCap: '', smArch: '' },
      preset: defaultPreset,
      probe: modernProbe,
    });
    assert.equal(cpuFallback.args.includes('--attn-type'), false);
    assert.deepEqual(cpuFallback.warnings, []);

    const cpuForcedFallback = lib.buildSdArgs({
      host: '127.0.0.1',
      port: 8088,
      gpu: { backend: 'cpu', deviceName: 'CPU', computeCap: '', smArch: '' },
      preset: { ...defaultPreset, attn_type: 'sage2' },
      probe: modernProbe,
    });
    assert.equal(cpuForcedFallback.args.includes('--attn-type'), false);
    assert.ok(cpuForcedFallback.warnings.some((w) => w.includes('CPU') && w.includes('sage2')));

    // Legacy sd-server without --attn-type falls back to --flash-attn with warning
    const legacyProbe = {
      ok: true,
      text: '--listen-ip --listen-port --flash-attn',
      flags: new Set(['--listen-ip', '--listen-port', '--flash-attn']),
    };
    const legacyFallback = lib.buildSdArgs({
      host: '127.0.0.1',
      port: 8088,
      gpu: { backend: 'cuda', deviceName: 'NVIDIA GeForce RTX 4070', computeCap: '8.9', smArch: 'SM89' },
      preset: defaultPreset,
      probe: legacyProbe,
    });
    assert.equal(legacyFallback.args.includes('--attn-type'), false);
    assert.equal(legacyFallback.args[legacyFallback.args.indexOf('--flash-attn') + 1], 'off,diffusion=on,vae=on');
    assert.ok(legacyFallback.warnings.some((w) => w.includes('--attn-type') && w.includes('폴백')));

    // Legacy OFF emits --flash-attn off without warning
    const legacyOff = lib.buildSdArgs({
      host: '127.0.0.1',
      port: 8088,
      gpu: { backend: 'cuda', deviceName: 'NVIDIA GeForce RTX 4070', computeCap: '8.9', smArch: 'SM89' },
      preset: { ...defaultPreset, flash_attn: false, attn_type: 'off' },
      probe: legacyProbe,
    });
    assert.equal(legacyOff.args[legacyOff.args.indexOf('--flash-attn') + 1], 'off');
    assert.deepEqual(legacyOff.warnings, []);

    // Explicit empty attn_type preserves --flash-attn behavior
    const defaultBuilt = lib.buildSdArgs({
      host: '127.0.0.1',
      port: 8089,
      hiresUpscalersDir: 'C:\\models\\upscalers',
      preset: { ...lib.defaultSdPreset(), attn_type: '', flash_attn: true, flash_attn_mode: 'off,diffusion=on,vae=on' },
      probe: modernProbe,
    });
    assert.ok(defaultBuilt.args.includes('--listen-port'));
    assert.equal(defaultBuilt.args[defaultBuilt.args.indexOf('--listen-port') + 1], '8089');
    assert.ok(defaultBuilt.args.includes('--hires-upscalers-dir'));
    assert.ok(defaultBuilt.args.includes('--flash-attn'));
    assert.equal(defaultBuilt.args.includes('--attn-type'), false);

    // Explicit user modes (off, flash, sage2, sage2++, int8) emit exact --attn-type
    for (const mode of ['off', 'flash', 'sage2', 'sage2++', 'int8']) {
      const modeBuilt = lib.buildSdArgs({
        host: '127.0.0.1',
        port: 8090,
        gpu: { backend: 'cuda', deviceName: 'NVIDIA GeForce RTX 4070', computeCap: '8.9', smArch: 'SM89' },
        preset: { ...lib.defaultSdPreset(), attn_type: mode, flash_attn: mode !== 'off' },
        probe: modernProbe,
      });
      assert.equal(modeBuilt.args[modeBuilt.args.indexOf('--attn-type') + 1], mode);
    }

    // Non-Blackwell GPU (RTX 4070 SM89) guards sage3 -> downgrades to sage2 with warning
    const guardedBuilt = lib.buildSdArgs({
      host: '127.0.0.1',
      port: 8091,
      gpu: { backend: 'cuda', deviceName: 'NVIDIA GeForce RTX 4070', computeCap: '8.9', smArch: 'SM89' },
      preset: { ...lib.defaultSdPreset(), attn_type: 'sage3' },
      probe: modernProbe,
    });
    assert.equal(guardedBuilt.args[guardedBuilt.args.indexOf('--attn-type') + 1], 'sage2');
    assert.ok(guardedBuilt.warnings.some((w) => w.includes('sage3')));

    // Blackwell GPU (RTX 5090 SM120) retains sage3
    const blackwellBuilt = lib.buildSdArgs({
      host: '127.0.0.1',
      port: 8092,
      gpu: { backend: 'cuda', deviceName: 'NVIDIA GeForce RTX 5090', computeCap: '12.0', smArch: 'SM120' },
      preset: { ...lib.defaultSdPreset(), attn_type: 'sage3' },
      probe: modernProbe,
    });
    assert.equal(blackwellBuilt.args[blackwellBuilt.args.indexOf('--attn-type') + 1], 'sage3');
    assert.deepEqual(blackwellBuilt.warnings, []);

    // Persistence across restart (savePresets / loadPresets) never overwrites explicit user choices
    const prevHome = process.env.RONA_PC_SERVER_HOME;
    const tmpHome = mkdtempSync(path.join(tmpdir(), 'rona-pc-sage-persist-'));
    try {
      process.env.RONA_PC_SERVER_HOME = tmpHome;
      const fresh = lib.loadPresets();
      assert.equal(fresh.sd_default.flash_attn, true);
      assert.equal(fresh.sd_default.attn_type, 'sage');

      // Legacy OFF (flash_attn: false without attn_type) resolves to attn_type: 'off' and persists
      const legacyOffPreset = lib.sanitizeSdPreset({ flash_attn: false });
      assert.equal(legacyOffPreset.flash_attn, false);
      assert.equal(legacyOffPreset.attn_type, 'off');
      writeFileSync(lib.presetsFilePath(), JSON.stringify({ ...fresh, sd_default: legacyOffPreset }, null, 2), 'utf8');
      const reloadedLegacyOff = lib.loadPresets();
      assert.equal(reloadedLegacyOff.sd_default.flash_attn, false);
      assert.equal(reloadedLegacyOff.sd_default.attn_type, 'off');

      // Explicit flash_attn_mode without attn_type clears attn_type to '' so --flash-attn mode is honored
      const explicitFlashMode = lib.sanitizeSdPreset({ flash_attn: true, flash_attn_mode: 'off,diffusion=on,vae=on' });
      assert.equal(explicitFlashMode.attn_type, '');
      assert.equal(explicitFlashMode.flash_attn_mode, 'off,diffusion=on,vae=on');

      // Explicit modes survive presets.json reload without being reset to sage
      for (const explicit of [
        { flash_attn: false, attn_type: 'off' },
        { flash_attn: true, attn_type: 'flash' },
        { flash_attn: true, attn_type: 'sage2' },
        { flash_attn: true, attn_type: 'sage2++' },
        { flash_attn: true, attn_type: 'int8' },
      ]) {
        const nextPreset = lib.sanitizeSdPreset(explicit);
        writeFileSync(lib.presetsFilePath(), JSON.stringify({ ...fresh, sd_default: nextPreset }, null, 2), 'utf8');
        const reloaded = lib.loadPresets();
        assert.equal(reloaded.sd_default.flash_attn, explicit.flash_attn);
        assert.equal(reloaded.sd_default.attn_type, explicit.attn_type);
      }
    } finally {
      if (prevHome === undefined) delete process.env.RONA_PC_SERVER_HOME;
      else process.env.RONA_PC_SERVER_HOME = prevHome;
      rmSync(tmpHome, { recursive: true, force: true });
    }
  });

  it('reuses loaded DiT sd-server without restarting on standalone upscaleImage() and sends upscaler/repeats/tile_size=256', async () => {
    await ctx.manager.unloadAll();
    writeFileSync(path.join(logDir, 'events.log'), '');

    const dit = ctx.catalog.models.find((m) => m.filename === 'flux2-dev.gguf');
    assert.ok(dit);

    // 1) Load DiT sd-server via hires-enabled generation (kept resident by sd_unload_grace_sec=120)
    const gen = await httpReq(port, 'POST', '/api/sd/generate', {
      headers: auth,
      body: {
        prompt: 'a scenic mountain',
        steps: 4,
        width: 512,
        height: 512,
        model: dit.id,
        enable_hr: true,
        hr_upscaler: 'RealESRGAN_x4plus.pth',
      },
    });
    assert.equal(gen.status, 202);
    const job = await waitFor(async () => {
      const r = await httpReq(port, 'GET', `/api/sd/jobs/${gen.json.id}`, { headers: auth });
      return r.json.status === 'done' || r.json.status === 'error' ? r.json : null;
    });
    assert.equal(job.status, 'done', job.error || '');

    const ditPid = readFileSync(path.join(logDir, 'sd-pid.txt'), 'utf8').trim();
    const sdArgs = JSON.parse(readFileSync(path.join(logDir, 'sd-args.json'), 'utf8'));
    assert.ok(sdArgs.includes('--hires-upscalers-dir'), 'main DiT sd-server must mount --hires-upscalers-dir');

    // 2) Call standalone upscale while DiT sd-server is loaded
    const up = await httpReq(port, 'POST', '/api/sd/upscale', {
      headers: auth,
      body: {
        image: `data:image/png;base64,${PNG_1X1}`,
        upscaler_model: 'RealESRGAN_x4plus.pth',
        upscale_factor: 2,
      },
    });
    assert.equal(up.status, 200, up.text);
    assert.equal(up.json.ok, true);

    const upscalePid = readFileSync(path.join(logDir, 'sd-upscale-pid.txt'), 'utf8').trim();
    assert.equal(upscalePid, ditPid, 'upscaleImage must reuse loaded DiT sd-server PID without killing it');

    const starts = readFileSync(path.join(logDir, 'events.log'), 'utf8')
      .split(/\r?\n/)
      .filter((l) => l.startsWith('sd-start '));
    assert.equal(starts.length, 1, `expected exactly 1 sd-server start, got ${starts.length}`);

    const upscaleBody = JSON.parse(readFileSync(path.join(logDir, 'sd-upscale-body.json'), 'utf8'));
    assert.equal(upscaleBody.upscaler, 'RealESRGAN_x4plus');
    assert.equal(upscaleBody.repeats, 1);
    assert.equal(upscaleBody.tile_size, 256);
    assert.equal(upscaleBody.upscaler_model, 'RealESRGAN_x4plus.pth');
    assert.equal(upscaleBody.upscale_factor, 2);
  });

  it('keeps stagedDir and sd-server key stable across 2 consecutive multi-folder LoRA generations (0 restarts)', async () => {
    await ctx.manager.unloadAll();
    writeFileSync(path.join(logDir, 'events.log'), '');

    const dit = ctx.catalog.models.find((m) => m.filename === 'flux2-dev.gguf');
    const loraA = ctx.catalog.models.find((m) => m.filename === 'alpha-style.safetensors');
    const loraB = ctx.catalog.models.find((m) => m.filename === 'beta-detail.safetensors');
    assert.ok(dit && loraA && loraB);

    const reqBody = {
      prompt: '1girl, studio portrait',
      steps: 4,
      width: 512,
      height: 512,
      model: dit.id,
      loras: [
        { id: loraA.id, weight: 0.7, enabled: true },
        { id: loraB.id, weight: 0.5, enabled: true },
      ],
    };

    const g1 = await httpReq(port, 'POST', '/api/sd/generate', { headers: auth, body: reqBody });
    assert.equal(g1.status, 202);
    const j1 = await waitFor(async () => {
      const r = await httpReq(port, 'GET', `/api/sd/jobs/${g1.json.id}`, { headers: auth });
      return r.json.status === 'done' || r.json.status === 'error' ? r.json : null;
    });
    assert.equal(j1.status, 'done', j1.error || '');

    const pid1 = readFileSync(path.join(logDir, 'sd-pid.txt'), 'utf8').trim();
    const args1 = JSON.parse(readFileSync(path.join(logDir, 'sd-args.json'), 'utf8'));
    const stagedDir1 = args1[args1.indexOf('--lora-model-dir') + 1];
    assert.ok(stagedDir1 && stagedDir1.includes('lora-links'), `expected staged lora-links dir, got ${stagedDir1}`);
    assert.equal(stagedDir1.includes(g1.json.id), false, 'stagedDir must use content hash, never job.id');

    const g2 = await httpReq(port, 'POST', '/api/sd/generate', { headers: auth, body: reqBody });
    assert.equal(g2.status, 202);
    const j2 = await waitFor(async () => {
      const r = await httpReq(port, 'GET', `/api/sd/jobs/${g2.json.id}`, { headers: auth });
      return r.json.status === 'done' || r.json.status === 'error' ? r.json : null;
    });
    assert.equal(j2.status, 'done', j2.error || '');

    const pid2 = readFileSync(path.join(logDir, 'sd-pid.txt'), 'utf8').trim();
    const args2 = JSON.parse(readFileSync(path.join(logDir, 'sd-args.json'), 'utf8'));
    const stagedDir2 = args2[args2.indexOf('--lora-model-dir') + 1];

    assert.equal(stagedDir2, stagedDir1);
    assert.equal(pid2, pid1, '2nd multi-folder LoRA generation must reuse exact same sd-server PID');
    const starts = readFileSync(path.join(logDir, 'events.log'), 'utf8')
      .split(/\r?\n/)
      .filter((l) => l.startsWith('sd-start '));
    assert.equal(starts.length, 1, `expected 0 restarts (1 total start), got ${starts.length}`);
  });

  it('passes cache_mode/cache_option (with steps<=8 guard), hires, slg, vae_tiling_params, and inline <lora:...> to /sdcpp/v1/img_gen', async () => {
    await ctx.manager.unloadAll();
    const dit = ctx.catalog.models.find((m) => m.filename === 'flux2-dev.gguf');
    assert.ok(dit);

    // Case A: steps > 8 with legacy cache_dit + hires + slg + shifted_timestep + custom_sigmas + inline <lora:...>
    const gen1 = await httpReq(port, 'POST', '/api/sd/generate', {
      headers: auth,
      body: {
        prompt: '1girl, <lora:alpha-style:0.65>, sunset ocean',
        steps: 20,
        width: 832,
        height: 1216,
        cfg_scale: 4.0,
        model: dit.id,
        sdcpp_ext: {
          generate: {
            stepCache: {
              mode: 'cache_dit',
              residualDiffThreshold: 0.14,
              maxWarmupSteps: 3,
              scmMask: '1,1,0,1',
              scmPolicy: 'dynamic',
            },
            hiresFix: {
              enabled: true,
              upscalerModel: 'RealESRGAN_x4plus.pth',
              scale: 1.5,
              width: 1280,
              height: 1856,
              steps: 10,
              denoisingStrength: 0.35,
              tileSize: 256,
              customSigmas: '1.0, 0.5, 0.0',
            },
            slg: {
              scale: 2.5,
              skipLayers: '7, 8, 9',
              layerStart: 0.01,
              layerEnd: 0.2,
            },
            timestepShift: 250,
            customSigmas: '14.6, 8.2, 0.0',
          },
        },
      },
    });
    assert.equal(gen1.status, 202);
    const job1 = await waitFor(async () => {
      const r = await httpReq(port, 'GET', `/api/sd/jobs/${gen1.json.id}`, { headers: auth });
      return r.json.status === 'done' || r.json.status === 'error' ? r.json : null;
    });
    assert.equal(job1.status, 'done', job1.error || '');

    const imgGenBody1 = JSON.parse(readFileSync(path.join(logDir, 'sd-last-img-gen-body.json'), 'utf8'));
    assert.equal(imgGenBody1.prompt, '1girl, sunset ocean');
    assert.deepEqual(imgGenBody1.lora, [{ path: 'alpha-style.safetensors', multiplier: 0.65, is_high_noise: false }]);
    assert.equal(imgGenBody1.cache_mode, 'cache-dit');
    assert.equal(imgGenBody1.cache_option, 'threshold=0.14,warmup=3');
    assert.equal(imgGenBody1.scm_mask, '1,1,0,1');
    assert.equal(imgGenBody1.scm_policy_dynamic, true);
    assert.deepEqual(imgGenBody1.hires, {
      enabled: true,
      upscaler: 'RealESRGAN_x4plus',
      scale: 1.5,
      target_width: 1280,
      target_height: 1856,
      steps: 10,
      denoising_strength: 0.35,
      upscale_tile_size: 256,
      custom_sigmas: [1, 0.5, 0],
    });
    assert.deepEqual(imgGenBody1.sample_params.guidance.slg, {
      scale: 2.5,
      layers: [7, 8, 9],
      layer_start: 0.01,
      layer_end: 0.2,
    });
    assert.equal(imgGenBody1.sample_params.shifted_timestep, 250);
    assert.deepEqual(imgGenBody1.sample_params.custom_sigmas, [14.6, 8.2, 0]);
    assert.equal(imgGenBody1.vae_tiling_params.enabled, true, 'Hires target >= 1280 must auto-enable VAE tiling');

    // Case B: steps <= 8 automatically omits cache_mode / cache_option, and high-res 1280x768 auto-enables VAE tiling
    const gen2 = await httpReq(port, 'POST', '/api/sd/generate', {
      headers: auth,
      body: {
        prompt: 'fast distilled portrait',
        steps: 4,
        width: 1280,
        height: 768,
        cfg_scale: 1.0,
        model: dit.id,
        sdcpp_ext: {
          generate: {
            stepCache: {
              mode: 'spectrum',
              spectrumW: 0.5,
              maxWarmupSteps: 2,
            },
          },
        },
      },
    });
    assert.equal(gen2.status, 202);
    const job2 = await waitFor(async () => {
      const r = await httpReq(port, 'GET', `/api/sd/jobs/${gen2.json.id}`, { headers: auth });
      return r.json.status === 'done' || r.json.status === 'error' ? r.json : null;
    });
    assert.equal(job2.status, 'done', job2.error || '');

    const imgGenBody2 = JSON.parse(readFileSync(path.join(logDir, 'sd-last-img-gen-body.json'), 'utf8'));
    assert.equal('cache_mode' in imgGenBody2, false, 'steps <= 8 must auto-bypass cache_mode');
    assert.equal('cache_option' in imgGenBody2, false);
    assert.equal(imgGenBody2.vae_tiling_params.enabled, true, 'max(1280, 768) >= 1280 must auto-enable VAE tiling');

    // Case C: explicit latent Hires.fix upscaler wins over residual ESRGAN upscalerModel
    const gen3 = await httpReq(port, 'POST', '/api/sd/generate', {
      headers: auth,
      body: {
        prompt: 'latent hires priority test',
        steps: 12,
        width: 832,
        height: 1216,
        cfg_scale: 4.5,
        model: dit.id,
        sdcpp_ext: {
          generate: {
            hiresFix: {
              enabled: 'on',
              upscaler: 'Latent (bicubic antialiased)',
              upscalerModel: 'RealESRGAN_x4plus.pth',
              scale: 1.5,
              steps: 6,
              denoisingStrength: 0.35,
            },
          },
        },
      },
    });
    assert.equal(gen3.status, 202);
    const job3 = await waitFor(async () => {
      const r = await httpReq(port, 'GET', `/api/sd/jobs/${gen3.json.id}`, { headers: auth });
      return r.json.status === 'done' || r.json.status === 'error' ? r.json : null;
    });
    assert.equal(job3.status, 'done', job3.error || '');
    const imgGenBody3 = JSON.parse(readFileSync(path.join(logDir, 'sd-last-img-gen-body.json'), 'utf8'));
    assert.equal(imgGenBody3.hires.upscaler, 'Latent (bicubic antialiased)');

    // Case D: upscaler: 'None' is stripped so sd-server never disables hires_enabled
    const gen4 = await httpReq(port, 'POST', '/api/sd/generate', {
      headers: auth,
      body: {
        prompt: 'none upscaler guard test',
        steps: 12,
        width: 832,
        height: 1216,
        cfg_scale: 4.5,
        model: dit.id,
        sdcpp_ext: {
          generate: {
            hiresFix: {
              enabled: 'on',
              upscaler: 'None',
              scale: 1.5,
              steps: 6,
              denoisingStrength: 0.35,
            },
          },
        },
      },
    });
    assert.equal(gen4.status, 202);
    const job4 = await waitFor(async () => {
      const r = await httpReq(port, 'GET', `/api/sd/jobs/${gen4.json.id}`, { headers: auth });
      return r.json.status === 'done' || r.json.status === 'error' ? r.json : null;
    });
    assert.equal(job4.status, 'done', job4.error || '');
    const imgGenBody4 = JSON.parse(readFileSync(path.join(logDir, 'sd-last-img-gen-body.json'), 'utf8'));
    assert.notEqual(imgGenBody4.hires.upscaler, 'None');
    assert.equal(imgGenBody4.hires.upscaler, undefined);
  });
});
