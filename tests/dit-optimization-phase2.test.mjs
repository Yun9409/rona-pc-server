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

describe('RONA PC Server DiT optimization phase 2 (TAE preview-only & preview: tae)', () => {
  let home;
  let modelsRoot;
  let logDir;
  let ctx;
  let server;
  let port;
  const auth = { Authorization: 'Bearer phase2-token' };

  before(async () => {
    home = mkdtempSync(path.join(tmpdir(), 'rona-pc-phase2-'));
    modelsRoot = path.join(home, 'models');
    logDir = path.join(home, 'logs');
    mkdirSync(path.join(modelsRoot, 'comfy', 'diffusion_models'), { recursive: true });
    mkdirSync(path.join(modelsRoot, 'comfy', 'vae'), { recursive: true });
    mkdirSync(logDir, { recursive: true });

    writeFileSync(path.join(modelsRoot, 'comfy', 'diffusion_models', 'flux2-dev.gguf'), Buffer.alloc(64));
    writeFileSync(path.join(modelsRoot, 'comfy', 'diffusion_models', 'qwen-image-2.1.gguf'), Buffer.alloc(64));
    writeFileSync(path.join(modelsRoot, 'comfy', 'vae', 'ae.safetensors'), Buffer.alloc(64));
    writeFileSync(path.join(modelsRoot, 'comfy', 'vae', 'taef2.safetensors'), Buffer.alloc(64));
    writeFileSync(path.join(modelsRoot, 'comfy', 'vae', 'taeqi2_1.safetensors'), Buffer.alloc(64));

    process.env.RONA_PC_SERVER_HOME = home;
    process.env.MOCK_LOG_DIR = logDir;
    process.env.MOCK_SD_LOAD_MS = '50';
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
        auth_token: 'phase2-token',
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

  it('buildSdArgs emits --taesd-preview-only by default when both --vae and --tae are set, and omits it on fast_decode or TAE-only', () => {
    const probe = {
      ok: true,
      text: '--listen-ip --listen-port --vae --tae --taesd-preview-only --conditioning-cache-size --batched-cfg --lora-apply-mode',
      flags: new Set([
        '--listen-ip',
        '--listen-port',
        '--vae',
        '--tae',
        '--taesd-preview-only',
        '--conditioning-cache-size',
        '--batched-cfg',
        '--lora-apply-mode',
      ]),
    };

    const previewOnly = lib.buildSdArgs({
      host: '127.0.0.1',
      port: 8100,
      vaePath: 'C:\\models\\vae\\ae.safetensors',
      taePath: 'C:\\models\\vae\\taef2.safetensors',
      preset: lib.defaultSdPreset(),
      probe,
    });
    assert.ok(previewOnly.args.includes('--vae'));
    assert.ok(previewOnly.args.includes('--tae'));
    assert.ok(previewOnly.args.includes('--taesd-preview-only'));

    const fastDecode = lib.buildSdArgs({
      host: '127.0.0.1',
      port: 8101,
      vaePath: 'C:\\models\\vae\\ae.safetensors',
      taePath: 'C:\\models\\vae\\taef2.safetensors',
      taePreviewOnly: false,
      preset: lib.defaultSdPreset(),
      probe,
    });
    assert.ok(fastDecode.args.includes('--tae'));
    assert.equal(fastDecode.args.includes('--taesd-preview-only'), false);

    const taeOnly = lib.buildSdArgs({
      host: '127.0.0.1',
      port: 8102,
      taePath: 'C:\\models\\vae\\taef2.safetensors',
      preset: lib.defaultSdPreset(),
      probe,
    });
    assert.ok(taeOnly.args.includes('--tae'));
    assert.equal(taeOnly.args.includes('--taesd-preview-only'), false);
  });

  it('auto-mounts DiT family TAE with --taesd-preview-only and switches imgGenBody.preview to tae / none / proj accurately', async () => {
    await ctx.manager.unloadAll();

    const flux = ctx.catalog.models.find((m) => m.filename === 'flux2-dev.gguf');
    const qwen = ctx.catalog.models.find((m) => m.filename === 'qwen-image-2.1.gguf');
    const vae = ctx.catalog.models.find((m) => m.filename === 'ae.safetensors');
    assert.ok(flux && qwen && vae);

    // 1) Flux2 + VAE -> auto-matches taef2.safetensors, adds --taesd-preview-only, preview='tae'
    const g1 = await httpReq(port, 'POST', '/api/sd/generate', {
      headers: auth,
      body: { prompt: 'cyberpunk skyline', steps: 4, width: 512, height: 512, model: flux.id, vae: vae.id },
    });
    assert.equal(g1.status, 202);
    const j1 = await waitFor(async () => {
      const r = await httpReq(port, 'GET', `/api/sd/jobs/${g1.json.id}`, { headers: auth });
      return r.json.status === 'done' || r.json.status === 'error' ? r.json : null;
    });
    assert.equal(j1.status, 'done', j1.error || '');

    const args1 = JSON.parse(readFileSync(path.join(logDir, 'sd-args.json'), 'utf8'));
    const body1 = JSON.parse(readFileSync(path.join(logDir, 'sd-last-img-gen-body.json'), 'utf8'));
    assert.ok(args1.includes('--tae'));
    assert.ok(args1[args1.indexOf('--tae') + 1].endsWith('taef2.safetensors'));
    assert.ok(args1.includes('--taesd-preview-only'));
    assert.equal(body1.preview, 'tae');

    // 2) Qwen-Image + fast_decode via sdcpp_ext.load + preview disabled via showDiffusionProcess:false
    const g2 = await httpReq(port, 'POST', '/api/sd/generate', {
      headers: auth,
      body: {
        prompt: 'ink wash landscape',
        steps: 4,
        width: 512,
        height: 512,
        model: qwen.id,
        vae: vae.id,
        sdcpp_ext: {
          load: { taeDecodeMode: 'fast_decode' },
          generate: { showDiffusionProcess: false },
        },
      },
    });
    assert.equal(g2.status, 202);
    const j2 = await waitFor(async () => {
      const r = await httpReq(port, 'GET', `/api/sd/jobs/${g2.json.id}`, { headers: auth });
      return r.json.status === 'done' || r.json.status === 'error' ? r.json : null;
    });
    assert.equal(j2.status, 'done', j2.error || '');

    const args2 = JSON.parse(readFileSync(path.join(logDir, 'sd-args.json'), 'utf8'));
    const body2 = JSON.parse(readFileSync(path.join(logDir, 'sd-last-img-gen-body.json'), 'utf8'));
    assert.ok(args2.includes('--tae'));
    assert.ok(args2[args2.indexOf('--tae') + 1].endsWith('taeqi2_1.safetensors'));
    assert.equal(args2.includes('--taesd-preview-only'), false);
    assert.equal(body2.preview, 'none');

    // 3) Explicit tae: 'none' disables TAE and keeps preview='proj'
    const g3 = await httpReq(port, 'POST', '/api/sd/generate', {
      headers: auth,
      body: {
        prompt: 'studio portrait',
        steps: 4,
        width: 512,
        height: 512,
        model: flux.id,
        vae: vae.id,
        tae: 'none',
      },
    });
    assert.equal(g3.status, 202);
    const j3 = await waitFor(async () => {
      const r = await httpReq(port, 'GET', `/api/sd/jobs/${g3.json.id}`, { headers: auth });
      return r.json.status === 'done' || r.json.status === 'error' ? r.json : null;
    });
    assert.equal(j3.status, 'done', j3.error || '');

    const args3 = JSON.parse(readFileSync(path.join(logDir, 'sd-args.json'), 'utf8'));
    const body3 = JSON.parse(readFileSync(path.join(logDir, 'sd-last-img-gen-body.json'), 'utf8'));
    assert.equal(args3.includes('--tae'), false);
    assert.equal(args3.includes('--taesd-preview-only'), false);
    assert.equal(body3.preview, 'proj');
  });
});
