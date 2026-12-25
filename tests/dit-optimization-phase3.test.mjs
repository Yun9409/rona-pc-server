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

describe('RONA PC Server DiT optimization phase 3 (colon sanitizer, Qwen 2.1 Turbo 9-sigma, adaptive Flow Shift)', () => {
  let home;
  let modelsRoot;
  let logDir;
  let ctx;
  let server;
  let port;
  const auth = { Authorization: 'Bearer phase3-token' };

  before(async () => {
    home = mkdtempSync(path.join(tmpdir(), 'rona-pc-phase3-'));
    modelsRoot = path.join(home, 'models');
    logDir = path.join(home, 'logs');
    mkdirSync(path.join(modelsRoot, 'comfy', 'diffusion_models'), { recursive: true });
    mkdirSync(path.join(modelsRoot, 'comfy', 'checkpoints'), { recursive: true });
    mkdirSync(path.join(modelsRoot, 'comfy', 'vae'), { recursive: true });
    mkdirSync(logDir, { recursive: true });

    writeFileSync(path.join(modelsRoot, 'comfy', 'diffusion_models', 'qwen-image-2.1-turbo-Q4_K_M.gguf'), Buffer.alloc(64));
    writeFileSync(path.join(modelsRoot, 'comfy', 'diffusion_models', 'flux2-klein-4b.gguf'), Buffer.alloc(64));
    writeFileSync(path.join(modelsRoot, 'comfy', 'checkpoints', 'illustrious-sdxl.safetensors'), Buffer.alloc(64));
    writeFileSync(path.join(modelsRoot, 'comfy', 'vae', 'ae.safetensors'), Buffer.alloc(64));

    process.env.RONA_PC_SERVER_HOME = home;
    process.env.MOCK_LOG_DIR = logDir;
    process.env.MOCK_SD_LOAD_MS = '40';
    process.env.MOCK_SD_STEP_MS = '12';
    process.env.MOCK_SD_ENABLE_IMG_GEN = '1';

    const sdMock = path.join(root, 'tests', 'mock', 'sd-mock.mjs');
    const llamaMock = path.join(root, 'tests', 'mock', 'llama-mock.mjs');

    ctx = await lib.createContext({
      logger: () => {},
      configOverride: {
        host: '127.0.0.1',
        port: 0,
        auth_enabled: true,
        auth_token: 'phase3-token',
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
    if (server) await new Promise((resolve) => server.close(resolve));
    rmSync(home, { recursive: true, force: true });
  });

  it('pure helpers match core-image-hub parity for prompt attention, Qwen 9-sigma, and adaptive Flow Shift', () => {
    assert.equal(
      lib.sanitizeSdCppPromptAttention('(smile:1.25), (clock showing 10:30), (aspect 16:9), (age: 18), (ISO: 400), (camera: 50mm lens), (smile)'),
      '(smile:1.25), \\(clock showing 10:30\\), \\(aspect 16:9\\), \\(age: 18\\), \\(ISO: 400\\), (camera: 50mm lens), (smile)'
    );
    assert.deepEqual(lib.parseCustomSigmasList('qwen-image-2.1-turbo'), [
      1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0,
    ]);
    assert.equal(lib.computeAdaptiveDitFlowShift(512, 512), 0.63);
    assert.equal(lib.computeAdaptiveDitFlowShift(1024, 1024), 1.15);
    assert.equal(lib.computeAdaptiveDitFlowShift(1024, 1536), 1.35);
  });

  it('sanitizes prompts, auto-applies Qwen 2.1 Turbo 9-sigma only at 8 steps, and computes adaptive flow_shift in /sdcpp/v1/img_gen', async () => {
    await ctx.manager.unloadAll();

    const qwenTurbo = ctx.catalog.models.find((m) => m.filename === 'qwen-image-2.1-turbo-Q4_K_M.gguf');
    const flux = ctx.catalog.models.find((m) => m.filename === 'flux2-klein-4b.gguf');
    const sdxl = ctx.catalog.models.find((m) => m.filename === 'illustrious-sdxl.safetensors');
    assert.ok(qwenTurbo && flux && sdxl);

    // 1) Qwen-Image 2.1 Turbo at 8 steps + natural language colon prompt + autoFlowShift via sdcpp_ext
    const g1 = await httpReq(port, 'POST', '/api/sd/generate', {
      headers: auth,
      body: {
        prompt: '(smile:1.25), (clock showing 10:30), (ISO: 400)',
        negative_prompt: '(ratio 16:9), (blurry:1.2)',
        steps: 8,
        width: 512,
        height: 512,
        model: qwenTurbo.id,
        sdcpp_ext: { generate: { autoFlowShift: true } },
      },
    });
    assert.equal(g1.status, 202);
    const j1 = await waitFor(async () => {
      const r = await httpReq(port, 'GET', `/api/sd/jobs/${g1.json.id}`, { headers: auth });
      return r.json.status === 'done' || r.json.status === 'error' ? r.json : null;
    });
    assert.equal(j1.status, 'done', j1.error || '');

    const body1 = JSON.parse(readFileSync(path.join(logDir, 'sd-last-img-gen-body.json'), 'utf8'));
    assert.equal(body1.prompt, '(smile:1.25), \\(clock showing 10:30\\), \\(ISO: 400\\)');
    assert.equal(body1.negative_prompt, '\\(ratio 16:9\\), (blurry:1.2)');
    assert.deepEqual(body1.sample_params.custom_sigmas, [
      1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0,
    ]);
    assert.equal(body1.sample_params.flow_shift, 0.63);

    // 2) Qwen-Image 2.1 Turbo at 12 steps -> must NOT inject 9-sigma schedule; manual flow_shift overrides auto_flow_shift
    const g2 = await httpReq(port, 'POST', '/api/sd/generate', {
      headers: auth,
      body: {
        prompt: 'clean poster',
        steps: 12,
        width: 512,
        height: 512,
        model: qwenTurbo.id,
        flow_shift: 2.5,
        auto_flow_shift: true,
      },
    });
    assert.equal(g2.status, 202);
    const j2 = await waitFor(async () => {
      const r = await httpReq(port, 'GET', `/api/sd/jobs/${g2.json.id}`, { headers: auth });
      return r.json.status === 'done' || r.json.status === 'error' ? r.json : null;
    });
    assert.equal(j2.status, 'done', j2.error || '');

    const body2 = JSON.parse(readFileSync(path.join(logDir, 'sd-last-img-gen-body.json'), 'utf8'));
    assert.equal(body2.sample_params.custom_sigmas, undefined);
    assert.equal(body2.sample_params.flow_shift, 2.5);

    // 3) Explicit custom_sigmas preset name on non-Qwen model expands to 9-sigma array
    const g3 = await httpReq(port, 'POST', '/api/sd/generate', {
      headers: auth,
      body: {
        prompt: 'portrait',
        steps: 8,
        width: 1024,
        height: 1024,
        model: flux.id,
        custom_sigmas: 'qwen-image-2.1-turbo',
        auto_flow_shift: true,
      },
    });
    assert.equal(g3.status, 202);
    const j3 = await waitFor(async () => {
      const r = await httpReq(port, 'GET', `/api/sd/jobs/${g3.json.id}`, { headers: auth });
      return r.json.status === 'done' || r.json.status === 'error' ? r.json : null;
    });
    assert.equal(j3.status, 'done', j3.error || '');

    const body3 = JSON.parse(readFileSync(path.join(logDir, 'sd-last-img-gen-body.json'), 'utf8'));
    assert.equal(body3.sample_params.custom_sigmas.length, 9);
    assert.equal(body3.sample_params.flow_shift, 1.15);

    // 4) Non-DiT SDXL checkpoint ignores auto_flow_shift
    const g4 = await httpReq(port, 'POST', '/api/sd/generate', {
      headers: auth,
      body: {
        prompt: 'anime illustration',
        steps: 8,
        width: 1024,
        height: 1024,
        model: sdxl.id,
        auto_flow_shift: true,
      },
    });
    assert.equal(g4.status, 202);
    const j4 = await waitFor(async () => {
      const r = await httpReq(port, 'GET', `/api/sd/jobs/${g4.json.id}`, { headers: auth });
      return r.json.status === 'done' || r.json.status === 'error' ? r.json : null;
    });
    assert.equal(j4.status, 'done', j4.error || '');

    const body4 = JSON.parse(readFileSync(path.join(logDir, 'sd-last-img-gen-body.json'), 'utf8'));
    assert.equal(body4.sample_params.flow_shift, undefined);
  });
});
