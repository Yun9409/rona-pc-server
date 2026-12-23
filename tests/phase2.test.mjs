import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const repo = path.resolve(here, '..');
const home = mkdtempSync(path.join(os.tmpdir(), 'rona-phase2-test-'));
const prevHome = process.env.RONA_PC_SERVER_HOME;
process.env.RONA_PC_SERVER_HOME = home;

const lib = await import(pathToFileURL(path.join(repo, 'dist', 'lib.mjs')).href);

function httpReq(port, method, reqPath, { body, headers = {} } = {}) {
  return new Promise((resolve, reject) => {
    const data = body === undefined ? null : Buffer.from(JSON.stringify(body));
    const r = http.request(
      {
        host: '127.0.0.1',
        port,
        method,
        path: reqPath,
        headers: {
          ...(data ? { 'Content-Type': 'application/json', 'Content-Length': data.length } : {}),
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
          resolve({ status: res.statusCode, headers: res.headers, text, json });
        });
      }
    );
    r.on('error', reject);
    if (data) r.write(data);
    r.end();
  });
}

let ctx;
let pcServer;
let pcPort;
let mockMobileServer;
let mockMobilePort;
let mockMobileAiCoreMode = 'ok'; // 'ok' | 'unsupported'
let mockMobileCancelCount = 0;
const MOBILE_TOKEN = 'mobile-secret-token-phase2';
const PNG_1X1 = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';

before(async () => {
  const modelsRoot = path.join(home, 'models');
  mkdirSync(path.join(modelsRoot, 'llm'), { recursive: true });
  mkdirSync(path.join(modelsRoot, 'comfy', 'upscale_models'), { recursive: true });
  writeFileSync(path.join(modelsRoot, 'llm', 'aux-small-q4.gguf'), Buffer.alloc(16, 1));
  writeFileSync(path.join(modelsRoot, 'comfy', 'upscale_models', 'RealESRGAN_x2plus.pth'), Buffer.alloc(16, 2));

  // Mock Android RonaMobileNodeServer
  mockMobileServer = http.createServer((req, res) => {
    const url = new URL(req.url || '/', 'http://127.0.0.1');
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      const raw = Buffer.concat(chunks).toString('utf8');
      let body = {};
      try {
        body = raw ? JSON.parse(raw) : {};
      } catch {}

      if (req.method === 'GET' && url.pathname === '/api/node/ping') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            ok: true,
            deviceName: 'Mock Galaxy S25',
            soc: 'SM8750',
            port: mockMobilePort,
            tokenRequired: true,
            batteryPercent: 84,
            thermalStatus: 0,
            capabilities: { llm: true, sd: true, upscale: true, aiCore: mockMobileAiCoreMode === 'ok' },
            running: { llm: true, sd: true },
          })
        );
        return;
      }

      const auth = String(req.headers.authorization || '');
      if (auth !== `Bearer ${MOBILE_TOKEN}`) {
        res.writeHead(401, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ ok: false, error: { message: '인증 토큰 불일치', code: 'UNAUTHORIZED' } }));
        return;
      }

      if (req.method === 'GET' && url.pathname === '/api/node/models') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            ok: true,
            models: [
              { id: 'llm:mobile-q4.gguf', name: 'mobile-q4.gguf', category: 'llm', sizeBytes: 1234 },
              { id: 'checkpoints:mobile-sd.safetensors', name: 'mobile-sd.safetensors', category: 'checkpoints', sizeBytes: 5678 },
            ],
            activeLlm: 'mobile-q4.gguf',
            activeSd: 'mobile-sd.safetensors',
            sdBackend: 'Hexagon HTP0',
          })
        );
        return;
      }

      if (req.method === 'POST' && url.pathname === '/api/node/llm/chat') {
        if (body.stream) {
          res.writeHead(200, { 'Content-Type': 'text/event-stream; charset=utf-8' });
          res.write(`data: ${JSON.stringify({ choices: [{ delta: { content: '모바일 스트림 응답' } }] })}\n\n`);
          res.write('data: [DONE]\n\n');
          res.end();
          return;
        }
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            object: 'chat.completion',
            model: 'mobile-q4.gguf',
            choices: [{ index: 0, message: { role: 'assistant', content: '모바일 JSON 응답' }, finish_reason: 'stop' }],
          })
        );
        return;
      }

      if (req.method === 'POST' && url.pathname === '/api/node/aicore/generate') {
        if (mockMobileAiCoreMode !== 'ok') {
          res.writeHead(501, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ ok: false, error: { message: 'AI Core 미지원 기기', code: 'AICORE_UNAVAILABLE' } }));
          return;
        }
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ ok: true, text: '모바일 AI Core 요약 결과', thinking: '', model: 'gemini-nano' }));
        return;
      }

      if (req.method === 'POST' && url.pathname === '/api/node/sd/generate') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            ok: true,
            b64_json: PNG_1X1,
            dataUrl: `data:image/png;base64,${PNG_1X1}`,
            mimeType: 'image/png',
            backend: 'Hexagon HTP0',
            model: 'mobile-sd.safetensors',
            seed: 42,
            width: 512,
            height: 512,
          })
        );
        return;
      }

      if (req.method === 'POST' && url.pathname === '/api/node/sd/upscale') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            ok: true,
            b64_json: PNG_1X1,
            dataUrl: `data:image/png;base64,${PNG_1X1}`,
            mimeType: 'image/png',
            backend: 'Hexagon HTP0',
            width: 1024,
            height: 1024,
          })
        );
        return;
      }

      if (req.method === 'POST' && url.pathname === '/api/node/cancel') {
        mockMobileCancelCount += 1;
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ ok: true, cancelled: true }));
        return;
      }

      res.writeHead(404);
      res.end();
    });
  });
  await new Promise((r) => mockMobileServer.listen(0, '127.0.0.1', r));
  mockMobilePort = mockMobileServer.address().port;

  ctx = await lib.createContext({
    logger: () => {},
    configOverride: {
      host: '127.0.0.1',
      port: 0,
      comfyui_models_root: path.join(modelsRoot, 'comfy'),
      llm_dirs: [path.join(modelsRoot, 'llm')],
      llama_binary_path: process.execPath,
      llama_binary_prefix_args: [path.join(here, 'mock', 'llama-mock.mjs')],
      sd_binary_path: process.execPath,
      sd_binary_prefix_args: [path.join(here, 'mock', 'sd-mock.mjs')],
      outputs_dir: path.join(home, 'outputs'),
      runtime_dir: path.join(home, 'runtime'),
      auth_enabled: true,
      auth_token: 'pc-test-token',
    },
  });
  ctx.rescan();
  pcServer = lib.createHttpServer(ctx);
  await new Promise((r) => pcServer.listen(0, '127.0.0.1', r));
  pcPort = pcServer.address().port;
});

after(async () => {
  try {
    await ctx.manager.unloadAll();
  } catch {}
  await new Promise((r) => pcServer.close(r));
  await new Promise((r) => mockMobileServer.close(r));
  if (prevHome === undefined) delete process.env.RONA_PC_SERVER_HOME;
  else process.env.RONA_PC_SERVER_HOME = prevHome;
  rmSync(home, { recursive: true, force: true });
});

describe('Phase 2: 모바일 노드 프록시 · 인증 · 보조 LLM · 음성 · PC CUDA 가드', () => {
  it('잘못된 모바일 토큰으로는 401 오류를 그대로 전달함', async () => {
    const save = await httpReq(pcPort, 'POST', '/api/mobile-node/config', {
      body: {
        enabled: true,
        baseUrl: `http://127.0.0.1:${mockMobilePort}`,
        token: 'wrong-token',
        label: '테스트 폰',
        preferMobileAiCore: true,
      },
    });
    assert.equal(save.status, 200);
    assert.equal(save.json.ping.reachable, true);

    const modelsRes = await httpReq(pcPort, 'GET', '/api/mobile-node/models');
    assert.equal(modelsRes.status, 401);
  });

  it('올바른 토큰으로 상태·모델·LLM(JSON/SSE)·SD·업스케일·취소 프록시가 동작함', async () => {
    const save = await httpReq(pcPort, 'POST', '/api/mobile-node/config', {
      body: {
        enabled: true,
        baseUrl: `http://127.0.0.1:${mockMobilePort}`,
        token: MOBILE_TOKEN,
        label: 'Galaxy S25',
        preferMobileAiCore: true,
      },
    });
    assert.equal(save.status, 200);
    assert.equal(save.json.ping.deviceName, 'Mock Galaxy S25');

    const status = await httpReq(pcPort, 'GET', '/api/mobile-node/status');
    assert.equal(status.status, 200);
    assert.equal(status.json.config.hasToken, true);
    assert.equal(status.json.ping.capabilities.aiCore, true);

    const models = await httpReq(pcPort, 'GET', '/api/mobile-node/models');
    assert.equal(models.status, 200);
    assert.equal(models.json.models.length, 2);

    const llmJson = await httpReq(pcPort, 'POST', '/api/mobile-node/llm/chat', {
      body: { messages: [{ role: 'user', content: '안녕' }], stream: false },
    });
    assert.equal(llmJson.status, 200);
    assert.equal(llmJson.json.choices[0].message.content, '모바일 JSON 응답');

    const llmSse = await httpReq(pcPort, 'POST', '/api/mobile-node/llm/chat', {
      body: { messages: [{ role: 'user', content: '스트림' }], stream: true },
    });
    assert.equal(llmSse.status, 200);
    assert.ok(llmSse.text.includes('모바일 스트림 응답'));

    const sdGen = await httpReq(pcPort, 'POST', '/api/mobile-node/sd/generate', {
      body: { prompt: 'sky', width: 512, height: 512 },
    });
    assert.equal(sdGen.status, 200);
    assert.equal(sdGen.json.ok, true);
    assert.equal(sdGen.json.backend, 'Hexagon HTP0');

    const sdUp = await httpReq(pcPort, 'POST', '/api/mobile-node/sd/upscale', {
      body: { image: PNG_1X1, upscale_factor: 2 },
    });
    assert.equal(sdUp.status, 200);
    assert.equal(sdUp.json.width, 1024);

    const cancel = await httpReq(pcPort, 'POST', '/api/mobile-node/cancel', { body: {} });
    assert.equal(cancel.status, 200);
    assert.ok(mockMobileCancelCount >= 1);
  });

  it('보조 LLM(/api/auxiliary/generate): 모바일 AI Core 위임 후 미지원(501) 시 PC CUDA LLM으로 폴백함', async () => {
    mockMobileAiCoreMode = 'ok';
    const auxMobile = await httpReq(pcPort, 'POST', '/api/auxiliary/generate', {
      body: { mode: 'mobile_node', prompt: '대화 요약해줘' },
    });
    assert.equal(auxMobile.status, 200);
    assert.equal(auxMobile.json.provider, 'mobile_aicore');
    assert.equal(auxMobile.json.text, '모바일 AI Core 요약 결과');

    mockMobileAiCoreMode = 'unsupported';
    const auxFallback = await httpReq(pcPort, 'POST', '/api/auxiliary/generate', {
      body: { mode: 'mobile_node', prompt: '폴백 테스트' },
    });
    assert.equal(auxFallback.status, 200);
    assert.equal(auxFallback.json.provider, 'pc_local_cuda');
    assert.ok(typeof auxFallback.json.fallbackFrom === 'string' && auxFallback.json.fallbackFrom.length > 0);
  });

  it('음성 런타임(/api/audio/*): 로컬 바이너리 미설치 시 browser 폴백 안내를 반환함', async () => {
    const st = await httpReq(pcPort, 'GET', '/api/audio/status');
    assert.equal(st.status, 200);
    assert.equal(st.json.stt.fallback, 'browser');
    assert.equal(st.json.tts.fallback, 'browser');

    const stt = await httpReq(pcPort, 'POST', '/api/audio/stt', {
      body: { audioBase64: 'AAAA', mimeType: 'audio/wav' },
    });
    assert.equal(stt.status, 200);
    assert.equal(stt.json.fallback, 'browser');

    const tts = await httpReq(pcPort, 'POST', '/api/audio/tts', {
      body: { text: '안녕하세요' },
    });
    assert.equal(tts.status, 200);
    assert.equal(tts.json.fallback, 'browser');
  });

  it('PC CUDA 인자 빌더가 Android Hexagon 전용 옵션을 차단하고 업스케일 API가 동작함', async () => {
    const sdBuilt = lib.buildSdArgs({
      host: '127.0.0.1',
      port: 8188,
      checkpointPath: 'C:\\models\\a.safetensors',
      preset: { ...lib.defaultSdPreset(), extra_args: '--hexagon-devices HTP0 --backend hexagon --seed 7' },
      probe: null,
    });
    assert.ok(!sdBuilt.args.some((a) => /hexagon|htp/i.test(a)));
    assert.ok(sdBuilt.warnings.some((w) => w.includes('Hexagon')));

    const llmBuilt = lib.buildLlamaArgs({
      modelPath: 'C:\\models\\m.gguf',
      host: '127.0.0.1',
      port: 8080,
      preset: { ...lib.defaultLlmPreset(), extra_args: '--device HTP0 --hexagon-power-mode burst' },
      probe: null,
    });
    assert.ok(!llmBuilt.args.some((a) => /hexagon|htp/i.test(a)));
    assert.ok(llmBuilt.warnings.some((w) => w.includes('Hexagon')));

    const up = await httpReq(pcPort, 'POST', '/api/sd/upscale', {
      body: { image: `data:image/png;base64,${PNG_1X1}`, upscale_factor: 2 },
    });
    assert.equal(up.status, 200);
    assert.equal(up.json.ok, true);
    assert.ok(up.json.dataUrl.startsWith('data:image/png;base64,'));
  });
});
