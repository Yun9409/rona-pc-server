import assert from 'node:assert/strict';
import http from 'node:http';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '..');
const lib = await import(new URL('../dist/lib.mjs', import.meta.url).href);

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

describe('RONA PC Server Stage 4: zero-restart LoRA toggle, polling/preview tuning & desktop bridge', () => {
  let home;
  let modelsRoot;
  let logDir;
  let ctx;
  let server;
  let port;
  const auth = { Authorization: 'Bearer stage4-token' };

  before(async () => {
    home = mkdtempSync(path.join(tmpdir(), 'rona-pc-stage4-'));
    modelsRoot = path.join(home, 'models');
    logDir = path.join(home, 'logs');
    mkdirSync(path.join(modelsRoot, 'comfy', 'checkpoints'), { recursive: true });
    mkdirSync(path.join(modelsRoot, 'comfy', 'loras'), { recursive: true });
    mkdirSync(logDir, { recursive: true });

    writeFileSync(path.join(modelsRoot, 'comfy', 'checkpoints', 'sdxl-base.safetensors'), Buffer.alloc(64));
    writeFileSync(path.join(modelsRoot, 'comfy', 'loras', 'style-one.safetensors'), Buffer.alloc(96));
    writeFileSync(path.join(modelsRoot, 'comfy', 'loras', 'detail-two.safetensors'), Buffer.alloc(128));

    process.env.RONA_PC_SERVER_HOME = home;
    process.env.MOCK_LOG_DIR = logDir;
    process.env.MOCK_SD_LOAD_MS = '60';
    process.env.MOCK_SD_STEP_MS = '10';
    process.env.MOCK_SD_ENABLE_IMG_GEN = '1';

    const sdMock = path.join(root, 'tests', 'mock', 'sd-mock.mjs');
    const llamaMock = path.join(root, 'tests', 'mock', 'llama-mock.mjs');

    ctx = await lib.createContext({
      logger: () => {},
      configOverride: {
        host: '127.0.0.1',
        port: 0,
        auth_enabled: true,
        auth_token: 'stage4-token',
        allow_localhost_without_auth: false,
        sd_unload_grace_sec: 120,
        comfyui_models_root: path.join(modelsRoot, 'comfy'),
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
    if (server) {
      server.closeAllConnections?.();
      await new Promise((resolve) => server.close(resolve));
    }
    rmSync(home, { recursive: true, force: true });
  });

  it('keeps the exact same sd-server PID across LoRA toggle 0 -> 1 -> 2 -> 0 and optimizes preview_interval', async () => {
    await ctx.manager.unloadAll();
    writeFileSync(path.join(logDir, 'events.log'), '');

    const ckpt = ctx.catalog.models.find((m) => m.filename === 'sdxl-base.safetensors');
    const lora1 = ctx.catalog.models.find((m) => m.filename === 'style-one.safetensors');
    const lora2 = ctx.catalog.models.find((m) => m.filename === 'detail-two.safetensors');
    assert.ok(ckpt && lora1 && lora2);

    async function runGen(loras, steps) {
      const res = await httpReq(port, 'POST', '/api/sd/generate', {
        headers: auth,
        body: {
          prompt: '1girl, scenic',
          steps,
          width: 512,
          height: 512,
          model: ckpt.id,
          loras,
        },
      });
      assert.equal(res.status, 202, res.text);
      const job = await waitFor(async () => {
        const r = await httpReq(port, 'GET', `/api/sd/jobs/${res.json.id}`, { headers: auth });
        return r.json.status === 'done' || r.json.status === 'error' ? r.json : null;
      });
      assert.equal(job.status, 'done', job.error || '');
      const pid = readFileSync(path.join(logDir, 'sd-pid.txt'), 'utf8').trim();
      const body = JSON.parse(readFileSync(path.join(logDir, 'sd-last-img-gen-body.json'), 'utf8'));
      return { pid, body };
    }

    // 0 LoRAs (20 steps -> preview_interval = 4)
    const r0 = await runGen([], 20);
    assert.equal(r0.body.lora, undefined);
    assert.equal(r0.body.preview_interval, 4);

    // 1 LoRA (8 steps turbo -> preview_interval = 4 per PS-18)
    const r1 = await runGen([{ id: lora1.id, weight: 0.75, enabled: true }], 8);
    assert.equal(r1.pid, r0.pid, '0 -> 1 LoRA must reuse same sd-server PID');
    assert.deepEqual(r1.body.lora, [
      { path: 'style-one.safetensors', multiplier: 0.75, is_high_noise: false },
    ]);
    assert.equal(r1.body.preview_interval, 4);

    // 2 LoRAs
    const r2 = await runGen(
      [
        { id: lora2.id, weight: 0.5, enabled: true },
        { id: lora1.id, weight: 0.8, enabled: true },
      ],
      16
    );
    assert.equal(r2.pid, r0.pid, '1 -> 2 LoRAs must reuse same sd-server PID');
    assert.deepEqual(r2.body.lora, [
      { path: 'detail-two.safetensors', multiplier: 0.5, is_high_noise: false },
      { path: 'style-one.safetensors', multiplier: 0.8, is_high_noise: false },
    ]);
    assert.equal(r2.body.preview_interval, 4);

    // Back to 0 LoRAs
    const r3 = await runGen([], 12);
    assert.equal(r3.pid, r0.pid, '2 -> 0 LoRAs must reuse same sd-server PID');
    assert.equal(r3.body.lora, undefined);
    assert.equal(r3.body.preview_interval, 2);

    const starts = readFileSync(path.join(logDir, 'events.log'), 'utf8')
      .split(/\r?\n/)
      .filter((l) => l.startsWith('sd-start '));
    assert.equal(starts.length, 1, `expected exactly 1 sd-server start across 0->1->2->0 toggle, got ${starts.length}`);
  });

  it('desktop bridge forwards batchSeeds, vaeTileSize, hiresFix, stepCache, prevents duplicate -1 seeds, and runs /api/sd/upscale for autoUpscale', async () => {
    const bridgeCode = readFileSync(path.join(root, 'public', 'bridge', 'pc-rona-bridge.js'), 'utf8');
    const calls = [];
    let jobSeq = 0;

    const storageMap = new Map();
    const sandbox = {
      console,
      URL,
      URLSearchParams,
      AbortController,
      DOMException,
      Blob,
      navigator: { clipboard: { writeText: async () => {} } },
      history: { replaceState: () => {} },
      FileReader: class FakeFileReader {
        readAsDataURL() {
          this.result = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';
          setTimeout(() => {
            if (this.onload) this.onload();
            if (this.onloadend) this.onloadend();
          }, 0);
        }
      },
      setTimeout,
      clearTimeout,
      localStorage: {
        getItem: (k) => (storageMap.has(k) ? storageMap.get(k) : null),
        setItem: (k, v) => storageMap.set(String(k), String(v)),
        removeItem: (k) => storageMap.delete(k),
      },
      location: { origin: 'http://127.0.0.1:8787', search: '' },
      document: {
        documentElement: { classList: { toggle: () => {} } },
        body: { appendChild: () => {} },
        createElement: () => ({ style: {}, setAttribute: () => {}, remove: () => {} }),
        getElementById: () => null,
        addEventListener: () => {},
      },
      fetch: async (url, init = {}) => {
        const u = String(url);
        const method = init.method || 'GET';
        const body = init.body ? JSON.parse(init.body) : undefined;
        calls.push({ url: u, method, body });
        if (u === '/api/sd/generate') {
          jobSeq += 1;
          return {
            ok: true,
            status: 202,
            text: async () => JSON.stringify({ id: `job-${jobSeq}` }),
          };
        }
        if (u.startsWith('/api/sd/jobs/') && u.endsWith('/image')) {
          return {
            ok: true,
            status: 200,
            blob: async () => new Blob([Buffer.from('png')]),
          };
        }
        if (u.startsWith('/api/sd/jobs/')) {
          const genCall = [...calls].reverse().find((c) => c.url === '/api/sd/generate');
          return {
            ok: true,
            status: 200,
            text: async () =>
              JSON.stringify({
                status: 'done',
                seed: genCall?.body?.seed ?? 111,
                model: 'sdxl-base',
                width: 832,
                height: 1216,
                elapsedMs: 1200,
              }),
          };
        }
        if (u === '/api/sd/upscale') {
          return {
            ok: true,
            status: 200,
            text: async () =>
              JSON.stringify({
                ok: true,
                dataUrl: 'data:image/png;base64,UPSCALED_IMAGE_DATA',
                width: 1664,
                height: 2432,
                model: '4x-UltraSharp',
              }),
          };
        }
        return { ok: true, status: 200, text: async () => '{}' };
      },
    };
    sandbox.window = sandbox;
    vm.runInNewContext(bridgeCode, sandbox);
    assert.ok(sandbox.window.rona && sandbox.window.rona.images);

    // 1) Explicit batchSeeds + vaeTileSize + stepCache + autoUpscale -> calls /api/sd/upscale
    const res1 = await sandbox.window.rona.images.generate({
      prompt: 'test portrait',
      width: 832,
      height: 1216,
      steps: 20,
      cfgScale: 5.5,
      seed: -1,
      batchCount: 2,
      batchSeeds: [1001, 2002],
      vaeTileSize: 512,
      stepCache: { mode: 'cache-dit', residualDiffThreshold: 0.14 },
      autoUpscale: true,
      autoUpscaleScale: 2,
      hiresUpscalerModel: '4x-UltraSharp.pth',
      hiresTileSize: 256,
    });
    const genCalls1 = calls.filter((c) => c.url === '/api/sd/generate');
    assert.equal(genCalls1.length, 2);
    assert.equal(genCalls1[0].body.seed, 1001);
    assert.equal(genCalls1[1].body.seed, 2002);
    assert.deepEqual(genCalls1[0].body.vaeTiling, { tileSizeX: 512, tileSizeY: 512 });
    assert.deepEqual(genCalls1[0].body.stepCache, { mode: 'cache-dit', residualDiffThreshold: 0.14 });
    const upscaleCalls = calls.filter((c) => c.url === '/api/sd/upscale');
    assert.equal(upscaleCalls.length, 2);
    assert.equal(upscaleCalls[0].body.upscale_factor, 2);
    assert.equal(upscaleCalls[0].body.tile_size, 256);
    assert.equal(upscaleCalls[0].body.upscaler_model, '4x-UltraSharp.pth');
    assert.equal(res1.dataUrl, 'data:image/png;base64,UPSCALED_IMAGE_DATA');

    // 2) Hires.fix forwarding + negative seed duplicate guard
    calls.length = 0;
    await sandbox.window.rona.images.generate({
      prompt: 'hires shot',
      width: 832,
      height: 1216,
      steps: 20,
      cfgScale: 5.5,
      seed: -1,
      batchCount: 2,
      hiresFixEnabled: true,
      hiresFixScale: 1.5,
      hiresFixDenoise: 0.35,
      hiresFixSteps: 10,
      hiresUpscalerModel: '4x-UltraSharp.pth',
      hiresTileSize: 256,
      autoUpscale: false,
    });
    const genCalls2 = calls.filter((c) => c.url === '/api/sd/generate');
    assert.equal(genCalls2.length, 2);
    assert.ok(genCalls2[0].body.seed > 0);
    assert.ok(genCalls2[1].body.seed > 0);
    assert.notEqual(genCalls2[0].body.seed, genCalls2[1].body.seed);
    assert.deepEqual(genCalls2[0].body.hiresFix, {
      enabled: true,
      scale: 1.5,
      denoisingStrength: 0.35,
      steps: 10,
      upscalerModel: '4x-UltraSharp.pth',
      tileSize: 256,
    });
    assert.equal(calls.filter((c) => c.url === '/api/sd/upscale').length, 0);

    // 3) Synced Lana static build manifest is >= v1.1.38
    const syncedManifest = JSON.parse(
      readFileSync(path.join(root, 'public', 'lana', 'manifest.json'), 'utf8')
    );
    assert.ok(
      lib.compareVersions(syncedManifest.version, '1.1.38') >= 0,
      `expected synced Lana manifest >= 1.1.38, got ${syncedManifest.version}`
    );
  });
});
