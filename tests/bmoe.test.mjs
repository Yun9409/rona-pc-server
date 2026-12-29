import assert from 'node:assert/strict';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import {
  BMOE_RELEASE_REPOS,
  bmoeDataDirFor,
  buildBmoeArgs,
  clearBmoePlanCache,
  createContext,
  createHttpServer,
  defaultLlmPreset,
  inspectGgufMoeMetadata,
  isMoeModelName,
  pickBmoeAssets,
  resolveLlmEngineForModel,
  sanitizeLlmPreset,
  validateLlmPresetPatch,
  validateServerEnginePatch,
} from '../dist/lib.mjs';

const MOCK_LLAMA = path.resolve(process.cwd(), 'tests', 'mock', 'llama-mock.mjs');
const MOCK_BMOE = path.resolve(process.cwd(), 'tests', 'mock', 'bmoe-mock.mjs');

/** 테스트용 최소 유효 GGUF v3 바이너리 헤더(KV 테이블 포함)를 생성합니다. */
function makeSyntheticGguf(kvs) {
  const parts = [];
  const pushU32 = (n) => {
    const b = Buffer.alloc(4);
    b.writeUInt32LE(n, 0);
    parts.push(b);
  };
  const pushU64 = (n) => {
    const b = Buffer.alloc(8);
    b.writeBigUInt64LE(BigInt(n), 0);
    parts.push(b);
  };
  const pushStr = (s) => {
    const buf = Buffer.from(s, 'utf8');
    pushU64(buf.length);
    parts.push(buf);
  };

  parts.push(Buffer.from('GGUF', 'utf8'));
  pushU32(3); // version 3
  pushU64(0); // tensor count
  pushU64(kvs.length); // kv count

  for (const kv of kvs) {
    pushStr(kv.key);
    if (kv.type === 'string') {
      pushU32(8);
      pushStr(String(kv.value));
    } else if (kv.type === 'u32') {
      pushU32(4);
      pushU32(Number(kv.value));
    }
  }
  return Buffer.concat(parts);
}

async function req(port, method, p, { headers = {}, body } = {}) {
  const init = { method, headers: { ...headers } };
  if (body !== undefined) {
    init.body = JSON.stringify(body);
    init.headers['Content-Type'] = 'application/json';
  }
  const res = await fetch(`http://127.0.0.1:${port}${p}`, init);
  const text = await res.text();
  let json = null;
  try {
    json = JSON.parse(text);
  } catch {
    /* ignore */
  }
  return { status: res.status, text, json };
}

describe('BigMoeOnEdge (Windows CUDA bmoe-server) 통합 검증', () => {
  it('BMOE_RELEASE_REPOS는 Helldez/BigMoeOnEdge를 최우선으로 조회한다', () => {
    assert.equal(BMOE_RELEASE_REPOS[0], 'Helldez/BigMoeOnEdge');
  });

  it('buildBmoeArgs가 요청된 CLI 형식(--auto --no-api-key --host --port --ctx-size -m)을 정확히 구성한다', () => {
    const preset = sanitizeLlmPreset({
      llm_engine: 'bmoe',
      ctx_size: 16384,
      threads: 8,
      threads_batch: 12,
      bmoe_cache_mb: 4096,
      bmoe_prefill_device: 'cpu',
      bmoe_auto_plan: true,
      n_gpu_layers: 0,
    });
    const res = buildBmoeArgs({
      modelPath: 'C:\\models\\Gemma-4-26B-A4B-Q4_K_M.gguf',
      host: '127.0.0.1',
      port: 18765,
      dataDir: 'C:\\runtime\\bmoe-data',
      modelsDir: 'C:\\models',
      preset,
      probe: null,
    });
    assert.deepEqual(res.args.slice(0, 10), [
      '--auto',
      '--no-api-key',
      '--host',
      '127.0.0.1',
      '--port',
      '18765',
      '--ctx-size',
      '16384',
      '-m',
      'C:\\models\\Gemma-4-26B-A4B-Q4_K_M.gguf',
    ]);
    assert.ok(res.args.includes('--data-dir'));
    assert.ok(res.args.includes('--models-dir'));
    assert.ok(res.args.includes('--cache-mb'));
    assert.ok(res.args.includes('4096'));
    assert.equal(res.args.includes('--prefill-device'), false);
    assert.ok(res.args.includes('cpu'));
    assert.ok(res.args.includes('--devices'));
    assert.equal(res.args.includes('--chat-only'), false);

    // n_gpu_layers !== 0일 때는 --prefill-device cpu가 정상 전달된다
    const gpuPreset = sanitizeLlmPreset({
      llm_engine: 'bmoe',
      ctx_size: 16384,
      bmoe_cache_mb: 4096,
      bmoe_prefill_device: 'cpu',
      bmoe_auto_plan: true,
      n_gpu_layers: 'auto',
    });
    const gpuRes = buildBmoeArgs({
      modelPath: 'C:\\models\\Gemma-4-26B-A4B-Q4_K_M.gguf',
      host: '127.0.0.1',
      port: 18765,
      dataDir: 'C:\\runtime\\bmoe-data',
      modelsDir: 'C:\\models',
      preset: gpuPreset,
      probe: null,
    });
    assert.ok(gpuRes.args.includes('--prefill-device'));
    assert.equal(gpuRes.args[gpuRes.args.indexOf('--prefill-device') + 1], 'cpu');
  });

  it('pickBmoeAssets가 Windows x64 CUDA일 때 코어 아카이브와 CUDA 팩을 모두 선택한다', () => {
    const fakeReleases = [
      {
        tag_name: 'v0.59.0',
        draft: false,
        prerelease: false,
        assets: [
          {
            name: 'bmoe-cli-v0.59.0-windows-x86_64.zip',
            size: 15568096,
            browser_download_url: 'https://example.com/win.zip',
          },
          {
            name: 'bmoe-pack-cuda-v0.59.0-windows-x86_64.zip',
            size: 986907250,
            browser_download_url: 'https://example.com/win-cuda.zip',
          },
          {
            name: 'bmoe-cli-v0.59.0-linux-aarch64.tar.gz',
            size: 19310441,
            browser_download_url: 'https://example.com/arm.tar.gz',
          },
        ],
      },
    ];
    const winCudaPicks = pickBmoeAssets(fakeReleases, 'win32', 'x64', 'cuda');
    assert.equal(winCudaPicks.length, 2);
    assert.equal(winCudaPicks[0].role, 'core');
    assert.equal(winCudaPicks[0].asset.name, 'bmoe-cli-v0.59.0-windows-x86_64.zip');
    assert.equal(winCudaPicks[1].role, 'cuda_pack');
    assert.equal(winCudaPicks[1].asset.name, 'bmoe-pack-cuda-v0.59.0-windows-x86_64.zip');

    const winCpuPicks = pickBmoeAssets(fakeReleases, 'win32', 'x64', 'cpu');
    assert.equal(winCpuPicks.length, 1);
    assert.equal(winCpuPicks[0].asset.name, 'bmoe-cli-v0.59.0-windows-x86_64.zip');

    const armPick = pickBmoeAssets(fakeReleases, 'linux', 'arm64', 'cpu');
    assert.equal(armPick.length, 1);
    assert.equal(armPick[0].asset.name, 'bmoe-cli-v0.59.0-linux-aarch64.tar.gz');
  });

  it('inspectGgufMoeMetadata가 GGUF 메타데이터(expert_count > 0)와 일반 Dense 모델을 정확히 판별한다', () => {
    const tmp = mkdtempSync(path.join(os.tmpdir(), 'rona-gguf-meta-'));
    try {
      const moePath = path.join(tmp, 'model-a.gguf');
      writeFileSync(
        moePath,
        makeSyntheticGguf([
          { key: 'general.architecture', type: 'string', value: 'gemma4' },
          { key: 'gemma4.expert_count', type: 'u32', value: 128 },
          { key: 'gemma4.expert_used_count', type: 'u32', value: 8 },
        ])
      );
      const moeMeta = inspectGgufMoeMetadata(moePath);
      assert.equal(moeMeta.isMoe, true);
      assert.equal(moeMeta.architecture, 'gemma4');
      assert.equal(moeMeta.expertCount, 128);
      assert.equal(moeMeta.expertUsedCount, 8);
      assert.equal(moeMeta.detectionSource, 'gguf_metadata');

      const densePath = path.join(tmp, 'DeepSeek-R1-Distill-Qwen-7B.gguf');
      writeFileSync(
        densePath,
        makeSyntheticGguf([
          { key: 'general.architecture', type: 'string', value: 'qwen2' },
          { key: 'qwen2.block_count', type: 'u32', value: 28 },
        ])
      );
      const denseMeta = inspectGgufMoeMetadata(densePath);
      assert.equal(denseMeta.isMoe, false);
      assert.equal(denseMeta.architecture, 'qwen2');
      assert.equal(denseMeta.expertCount, 0);
      assert.equal(denseMeta.detectionSource, 'gguf_metadata');

      assert.equal(isMoeModelName('Gemma-4-26B-A4B-Q4_K_M.gguf'), true);
      assert.equal(isMoeModelName('DeepSeek-R1-Distill-Qwen-7B.gguf'), false);
      assert.equal(isMoeModelName('Llama-3.1-8B-Instruct.gguf'), false);
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });

  it('resolveLlmEngineForModel이 auto/llama/bmoe 모드에 따라 정확히 라우팅한다', () => {
    const moeModel = {
      filename: 'Gemma-4-26B-A4B.gguf',
      displayName: 'Gemma-4-26B-A4B',
      absolutePath: '/tmp/nonexistent-moe.gguf',
      gguf: { isMoe: true, architecture: 'gemma4', expertCount: 128, expertUsedCount: 8, detectionSource: 'gguf_metadata' },
    };
    const denseModel = {
      filename: 'Llama-3.1-8B.gguf',
      displayName: 'Llama-3.1-8B',
      absolutePath: '/tmp/nonexistent-dense.gguf',
      gguf: { isMoe: false, architecture: 'llama', expertCount: 0, expertUsedCount: 0, detectionSource: 'gguf_metadata' },
    };

    assert.equal(resolveLlmEngineForModel({ mode: 'auto', model: moeModel, bmoeAvailable: true }).activeEngine, 'bmoe');
    assert.equal(resolveLlmEngineForModel({ mode: 'auto', model: denseModel, bmoeAvailable: true }).activeEngine, 'llama');
    assert.equal(resolveLlmEngineForModel({ mode: 'llama', model: moeModel, bmoeAvailable: true }).activeEngine, 'llama');
    assert.equal(resolveLlmEngineForModel({ mode: 'bmoe', model: denseModel, bmoeAvailable: true }).activeEngine, 'bmoe');

    const fallback = resolveLlmEngineForModel({ mode: 'auto', model: moeModel, bmoeAvailable: false });
    assert.equal(fallback.activeEngine, 'llama');
    assert.ok(fallback.warning?.includes('bmoe-server'));
  });

  it('validateLlmPresetPatch 및 validateServerEnginePatch가 auto/llama/bmoe를 검증한다', () => {
    for (const mode of ['auto', 'llama', 'bmoe']) {
      const okPreset = validateLlmPresetPatch({ llm_engine: mode, bmoe_cache_mb: 2048 });
      assert.equal(okPreset.ok, true);
      if (okPreset.ok) assert.equal(okPreset.value.llm_engine, mode);

      const okSrv = validateServerEnginePatch({ llm_engine: mode });
      assert.equal(okSrv.ok, true);
      if (okSrv.ok) assert.equal(okSrv.value.llm_engine, mode);
    }
    assert.equal(validateLlmPresetPatch({ llm_engine: 'invalid_engine' }).ok, false);
    assert.equal(validateServerEnginePatch({ llm_engine: 'invalid_engine' }).ok, false);
  });

  describe('자동 전환(auto) · 실시간 로그 · 플랜 재측정 · 안전 폴백 E2E 검증', () => {
    let tmpDir;
    let prevHome;
    let prevBmoeLogDir;
    let ctx;
    let server;
    let port;

    before(async () => {
      tmpDir = mkdtempSync(path.join(os.tmpdir(), 'rona-bmoe-e2e-'));
      prevHome = process.env.RONA_PC_SERVER_HOME;
      prevBmoeLogDir = process.env.MOCK_BMOE_LOG_DIR;
      process.env.RONA_PC_SERVER_HOME = tmpDir;
      process.env.MOCK_BMOE_LOG_DIR = tmpDir;

      const llmDir = path.join(tmpDir, 'models', 'llm');
      mkdirSync(llmDir, { recursive: true });
      writeFileSync(
        path.join(llmDir, 'Gemma-4-26B-A4B-Q4_K_M.gguf'),
        makeSyntheticGguf([
          { key: 'general.architecture', type: 'string', value: 'gemma4' },
          { key: 'gemma4.expert_count', type: 'u32', value: 128 },
          { key: 'gemma4.expert_used_count', type: 'u32', value: 8 },
        ])
      );
      writeFileSync(
        path.join(llmDir, 'Llama-3.1-8B-Q4_K_M.gguf'),
        makeSyntheticGguf([
          { key: 'general.architecture', type: 'string', value: 'llama' },
          { key: 'llama.block_count', type: 'u32', value: 32 },
        ])
      );

      ctx = await createContext({
        logger: () => {},
        configOverride: {
          host: '127.0.0.1',
          port: 0,
          auth_enabled: false,
          llm_dirs: [llmDir],
          runtime_dir: path.join(tmpDir, 'runtime'),
          outputs_dir: path.join(tmpDir, 'outputs'),
          llama_binary_path: process.execPath,
          llama_binary_prefix_args: [MOCK_LLAMA],
          bmoe_binary_path: process.execPath,
          bmoe_binary_prefix_args: [MOCK_BMOE],
        },
      });
      server = createHttpServer(ctx);
      await new Promise((r) => server.listen(0, '127.0.0.1', r));
      port = server.address().port;
    });

    after(async () => {
      await ctx?.manager.unloadAll();
      await new Promise((r) => server?.close(r));
      if (prevHome === undefined) delete process.env.RONA_PC_SERVER_HOME;
      else process.env.RONA_PC_SERVER_HOME = prevHome;
      if (prevBmoeLogDir === undefined) delete process.env.MOCK_BMOE_LOG_DIR;
      else process.env.MOCK_BMOE_LOG_DIR = prevBmoeLogDir;
      rmSync(tmpDir, { recursive: true, force: true });
    });

    it('기본 auto 모드에서 MoE 모델은 bmoe-server, Dense 모델은 llama-server로 자동 라우팅된다', async () => {
      const modelsRes = await req(port, 'GET', '/v1/models');
      assert.equal(modelsRes.status, 200);
      const moeEntry = modelsRes.json.data.find((m) => m.filename.includes('Gemma-4-26B-A4B'));
      const denseEntry = modelsRes.json.data.find((m) => m.filename.includes('Llama-3.1-8B'));
      assert.equal(moeEntry.is_moe, true);
      assert.equal(moeEntry.expert_count, 128);
      assert.equal(denseEntry.is_moe, false);

      // 1) MoE 모델 호출 -> bmoe-server 자동 실행
      const moeChat = await req(port, 'POST', '/v1/chat/completions', {
        body: { model: moeEntry.id, messages: [{ role: 'user', content: 'hi moe' }], stream: false },
      });
      assert.equal(moeChat.status, 200);
      assert.equal(moeChat.json.choices[0].message.content, 'bmoe-ok');

      const stMoe = await req(port, 'GET', '/api/status');
      assert.equal(stMoe.status, 200);
      assert.equal(stMoe.json.settings.llmEngine, 'auto');
      assert.equal(stMoe.json.engine.llm.engineKind, 'bmoe');
      assert.equal(stMoe.json.engine.llm.engineMode, 'auto');
      assert.ok(stMoe.json.engine.llm.activeBackend.includes('BigMoeOnEdge'));

      // 실제 bmoe-mock에 전달된 CLI 인자 검증
      const recordedArgs = JSON.parse(readFileSync(path.join(tmpDir, 'bmoe-args.json'), 'utf8'));
      assert.equal(recordedArgs[0], '--auto');
      assert.equal(recordedArgs[1], '--no-api-key');
      assert.ok(recordedArgs.includes('--ctx-size'));
      assert.ok(recordedArgs.includes('-m'));

      // 2) 실시간 로그 API 확인
      const logsRes = await req(port, 'GET', '/api/engine/logs?limit=50');
      assert.equal(logsRes.status, 200);
      assert.equal(logsRes.json.engineKind, 'bmoe');
      assert.ok(logsRes.json.lines.some((l) => l.includes('[bmoe-server]')));

      // 3) 플랜 재측정(플랜 캐시 초기화) API 확인
      const bmoeDataDir = bmoeDataDirFor(ctx.config.runtime_dir);
      mkdirSync(bmoeDataDir, { recursive: true });
      writeFileSync(path.join(bmoeDataDir, 'runs.json'), '{"cached":true}');
      const resetRes = await req(port, 'POST', '/api/engine/bmoe/reset-plan');
      assert.equal(resetRes.status, 200);
      assert.equal(resetRes.json.ok, true);
      assert.equal(resetRes.json.stoppedRunningBmoe, true);
      assert.ok(resetRes.json.clearedPaths.includes('runs.json'));
      assert.equal(existsSync(path.join(bmoeDataDir, 'runs.json')), false);

      // 4) Dense 모델 호출 -> llama-server 자동 전환
      const denseChat = await req(port, 'POST', '/v1/chat/completions', {
        body: { model: denseEntry.id, messages: [{ role: 'user', content: 'hi dense' }], stream: false },
      });
      assert.equal(denseChat.status, 200);
      const stDense = await req(port, 'GET', '/api/status');
      assert.equal(stDense.json.engine.llm.running, true);
      assert.equal(stDense.json.engine.llm.engineKind, 'llama');
    });

    it('clearBmoePlanCache가 플랜·보정 캐시 파일만 안전하게 제거한다', () => {
      const dir = mkdtempSync(path.join(os.tmpdir(), 'rona-bmoe-plan-'));
      try {
        const dataDir = bmoeDataDirFor(dir);
        mkdirSync(path.join(dataDir, 'plans'), { recursive: true });
        writeFileSync(path.join(dataDir, 'runs.json'), '{}');
        writeFileSync(path.join(dataDir, 'plans', 'gemma4.json'), '{}');
        writeFileSync(path.join(dataDir, 'user-note.txt'), 'keep');
        const out = clearBmoePlanCache(dir);
        assert.ok(out.clearedPaths.includes('runs.json'));
        assert.ok(out.clearedPaths.includes('plans'));
        assert.equal(existsSync(path.join(dataDir, 'runs.json')), false);
        assert.equal(existsSync(path.join(dataDir, 'user-note.txt')), true);
      } finally {
        rmSync(dir, { recursive: true, force: true });
      }
    });

    it('bmoe_binary_path가 없으면 llama-server로 안전 폴백하며 경고를 남긴다', async () => {
      await ctx.manager.unloadAll();
      ctx.config.bmoe_binary_path = '';
      ctx.runtime.bmoeServerPath = '';
      ctx.presets.llm_default = { ...defaultLlmPreset(), llm_engine: 'bmoe' };

      const chat = await req(port, 'POST', '/v1/chat/completions', {
        body: { messages: [{ role: 'user', content: 'fallback test' }], stream: false },
      });
      assert.equal(chat.status, 200);
      const st = await req(port, 'GET', '/api/status');
      assert.equal(st.json.engine.llm.running, true);
      assert.equal(st.json.engine.llm.engineKind, 'llama');
      assert.ok(
        st.json.engine.llm.warnings.some((w) => w.includes('bmoe-server')),
        `expected bmoe fallback warning, got: ${JSON.stringify(st.json.engine.llm.warnings)}`
      );
    });
  });
});
