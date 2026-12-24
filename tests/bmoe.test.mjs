import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import {
  buildBmoeArgs,
  createContext,
  createHttpServer,
  defaultLlmPreset,
  pickBmoeAssets,
  sanitizeLlmPreset,
  validateLlmPresetPatch,
} from '../dist/lib.mjs';

const MOCK_LLAMA = path.resolve(process.cwd(), 'tests', 'mock', 'llama-mock.mjs');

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

describe('BigMoeOnEdge (bmoe-server) 통합 검증', () => {
  it('buildBmoeArgs가 v0.59.0 CLI 인자를 정확히 구성한다', () => {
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
      modelPath: 'C:\\models\\Qwen3-30B-A3B.gguf',
      host: '127.0.0.1',
      port: 18765,
      dataDir: 'C:\\runtime\\bmoe-data',
      modelsDir: 'C:\\models',
      preset,
      probe: null,
    });
    assert.ok(res.args.includes('-m'));
    assert.ok(res.args.includes('C:\\models\\Qwen3-30B-A3B.gguf'));
    assert.ok(res.args.includes('--no-api-key'));
    assert.ok(res.args.includes('--chat-only'));
    assert.ok(res.args.includes('--auto'));
    assert.ok(res.args.includes('--cache-mb'));
    assert.ok(res.args.includes('4096'));
    assert.ok(res.args.includes('--prefill-device'));
    assert.ok(res.args.includes('cpu'));
    assert.ok(res.args.includes('--devices'));
  });

  it('pickBmoeAssets가 Windows x64 및 Linux aarch64 아카이브를 정확히 선택한다', () => {
    const fakeReleases = [
      {
        tag_name: 'v0.59.0',
        draft: false,
        prerelease: false,
        assets: [
          { name: 'bmoe-cli-v0.59.0-windows-x86_64.zip', size: 15568096, browser_download_url: 'https://example.com/win.zip' },
          { name: 'bmoe-cli-v0.59.0-linux-aarch64.tar.gz', size: 19310441, browser_download_url: 'https://example.com/arm.tar.gz' },
        ],
      },
    ];
    const winPick = pickBmoeAssets(fakeReleases, 'win32', 'x64');
    assert.equal(winPick.length, 1);
    assert.equal(winPick[0].asset.name, 'bmoe-cli-v0.59.0-windows-x86_64.zip');
    const armPick = pickBmoeAssets(fakeReleases, 'linux', 'arm64');
    assert.equal(armPick.length, 1);
    assert.equal(armPick[0].asset.name, 'bmoe-cli-v0.59.0-linux-aarch64.tar.gz');
  });

  it('validateLlmPresetPatch가 bmoe 엔진 필드를 검증하고 잘못된 값을 차단한다', () => {
    const ok = validateLlmPresetPatch({
      llm_engine: 'bmoe',
      bmoe_cache_mb: 2048,
      bmoe_prefill_device: 'auto',
      bmoe_auto_plan: true,
    });
    assert.equal(ok.ok, true);
    if (ok.ok) {
      assert.equal(ok.value.llm_engine, 'bmoe');
      assert.equal(ok.value.bmoe_cache_mb, 2048);
    }
    const bad = validateLlmPresetPatch({ llm_engine: 'invalid_engine' });
    assert.equal(bad.ok, false);
  });

  describe('bmoe-server 런타임 실행 및 미설치 시 llama-server 안전 폴백', () => {
    let tmpDir;
    let prevHome;
    let ctx;
    let server;
    let port;

    before(async () => {
      tmpDir = mkdtempSync(path.join(os.tmpdir(), 'rona-bmoe-test-'));
      prevHome = process.env.RONA_PC_SERVER_HOME;
      process.env.RONA_PC_SERVER_HOME = tmpDir;
      const llmDir = path.join(tmpDir, 'models', 'llm');
      mkdirSync(llmDir, { recursive: true });
      writeFileSync(path.join(llmDir, 'Qwen3-30B-A3B-Q4_K_M.gguf'), 'GGUF');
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
          bmoe_binary_prefix_args: [MOCK_LLAMA],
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
      rmSync(tmpDir, { recursive: true, force: true });
    });

    it('llm_engine=bmoe일 때 bmoe-server 경로로 실행되고 status에 bmoeReady/engineKind가 반영된다', async () => {
      const patch = await req(port, 'PATCH', '/api/engine/settings', {
        body: { llm: { llm_engine: 'bmoe', bmoe_cache_mb: 2048 } },
      });
      assert.equal(patch.status, 200);
      assert.equal(patch.json.llm.llm_engine, 'bmoe');

      const chat = await req(port, 'POST', '/v1/chat/completions', {
        body: { messages: [{ role: 'user', content: 'hello bmoe' }], stream: false },
      });
      assert.equal(chat.status, 200);

      const st = await req(port, 'GET', '/api/status');
      assert.equal(st.status, 200);
      assert.equal(st.json.runtime.bmoeReady, true);
      assert.equal(st.json.engine.llm.running, true);
      assert.equal(st.json.engine.llm.engineKind, 'bmoe');
    });

    it('bmoe_binary_path가 없으면 llama-server로 자동 폴백하며 경고를 남긴다', async () => {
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
