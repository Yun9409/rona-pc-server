import assert from 'node:assert/strict';
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  utimesSync,
  writeFileSync,
} from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import {
  buildBmoeArgs,
  buildLlamaArgs,
  createContext,
  createHttpServer,
  defaultLlmPreset,
  isSwaOrHybridLlamaModel,
  mergeSamplingBody,
  parseHelpFlags,
  pruneSlotCacheDir,
  sanitizeChatCompletionBody,
  sanitizeLlmPreset,
} from '../dist/lib.mjs';

const MOCK_LLAMA = path.resolve(process.cwd(), 'tests', 'mock', 'llama-mock.mjs');
const MOCK_BMOE = path.resolve(process.cwd(), 'tests', 'mock', 'bmoe-mock.mjs');
const MOCK_SD = path.resolve(process.cwd(), 'tests', 'mock', 'sd-mock.mjs');

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const isAlive = (pid) => {
  if (!pid) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
};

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
  pushU32(3);
  pushU64(0);
  pushU64(kvs.length);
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

async function req(port, method, p, { body } = {}) {
  const init = { method, headers: {} };
  if (body !== undefined) {
    init.body = JSON.stringify(body);
    init.headers['Content-Type'] = 'application/json';
  }
  const res = await fetch(`http://127.0.0.1:${port}${p}`, init);
  const text = await res.text();
  let json = null;
  try {
    json = JSON.parse(text);
  } catch {}
  return { status: res.status, text, json };
}

async function waitFor(fn, timeoutMs = 8000, step = 40) {
  const start = Date.now();
  for (;;) {
    const v = await fn();
    if (v) return v;
    if (Date.now() - start > timeoutMs) throw new Error('waitFor timeout');
    await sleep(step);
  }
}

describe('rona-pc-server v1.0.39 LLM preload, BMoE dual-mode unload, llama NVMe slots & schema', () => {
  it('buildBmoeArgs preserves first 10 args, adds --parent-pid & --ctx-checkpoints, treats gpu as auto, never injects --release-mmap', () => {
    const helpText = [
      '--auto',
      '--no-auto',
      '--no-api-key',
      '--host HOST',
      '--port PORT',
      '-c, --ctx-size N',
      '-m, --model FILE',
      '--data-dir DIR',
      '--models-dir DIR',
      '--prefill-device MODE',
      '--parent-pid PID',
      '--ctx-checkpoints N',
      '--release-mmap',
    ].join('\n');
    const probe = { flags: parseHelpFlags(helpText), text: helpText, ok: true };

    const preset = sanitizeLlmPreset({
      llm_engine: 'bmoe',
      ctx_size: 16384,
      bmoe_auto_plan: true,
      bmoe_prefill_device: 'gpu',
      bmoe_ctx_checkpoints: 24,
    });
    const res = buildBmoeArgs({
      modelPath: 'C:\\models\\Gemma-4-26B-A4B.gguf',
      host: '127.0.0.1',
      port: 19001,
      dataDir: 'C:\\rt\\bmoe-data',
      modelsDir: 'C:\\models',
      preset,
      probe,
    });

    assert.deepEqual(res.args.slice(0, 10), [
      '--auto',
      '--no-api-key',
      '--host',
      '127.0.0.1',
      '--port',
      '19001',
      '--ctx-size',
      '16384',
      '-m',
      'C:\\models\\Gemma-4-26B-A4B.gguf',
    ]);
    assert.equal(res.args.includes('--prefill-device'), false, 'gpu must map to auto and omit --prefill-device');
    assert.equal(res.args.includes('--release-mmap'), false, '--release-mmap must never be injected');
    assert.equal(res.args[res.args.indexOf('--parent-pid') + 1], String(process.pid));
    assert.equal(res.args[res.args.indexOf('--ctx-checkpoints') + 1], '24');

    const disabledCp = buildBmoeArgs({
      modelPath: 'C:\\models\\Gemma-4-26B-A4B.gguf',
      host: '127.0.0.1',
      port: 19001,
      dataDir: 'C:\\rt\\bmoe-data',
      modelsDir: 'C:\\models',
      preset: sanitizeLlmPreset({ llm_engine: 'bmoe', bmoe_ctx_checkpoints: 0 }),
      probe,
    });
    assert.equal(disabledCp.args.includes('--ctx-checkpoints'), false);
  });

  it('buildLlamaArgs adds --no-warmup, adaptive --ctx-checkpoints, and --slot-save-path when supported and not overridden', () => {
    const helpText = [
      '-m, --model FILE',
      '--host HOST',
      '--port PORT',
      '--no-webui',
      '--no-warmup',
      '--ctx-checkpoints N',
      '--slot-save-path DIR',
      '-c, --ctx-size N',
      '--jinja',
    ].join('\n');
    const probe = { flags: parseHelpFlags(helpText), text: helpText, ok: true };
    const built = buildLlamaArgs({
      modelPath: 'C:\\models\\llama-8b.gguf',
      host: '127.0.0.1',
      port: 19002,
      slotSaveDir: 'C:\\rt\\slot-cache',
      preset: defaultLlmPreset(),
      probe,
    });
    assert.ok(built.args.includes('--no-warmup'));
    assert.equal(built.args[built.args.indexOf('--ctx-checkpoints') + 1], '4');
    assert.equal(built.args[built.args.indexOf('--slot-save-path') + 1], 'C:\\rt\\slot-cache');

    const overridden = buildLlamaArgs({
      modelPath: 'C:\\models\\llama-8b.gguf',
      host: '127.0.0.1',
      port: 19002,
      slotSaveDir: 'C:\\rt\\slot-cache',
      preset: { ...defaultLlmPreset(), extra_args: '--ctx-checkpoints 8' },
      probe,
    });
    assert.equal(overridden.args.filter((a) => a === '--ctx-checkpoints').length, 1);
    assert.equal(overridden.args[overridden.args.indexOf('--ctx-checkpoints') + 1], '8');
  });

  it('sanitizeChatCompletionBody & mergeSamplingBody migrate reasoning_budget, fill thinking=off tokens=0, and default cache_prompt=true for llama', () => {
    const cleaned = sanitizeChatCompletionBody({
      reasoning_budget: 0,
      temperature: 0.7,
    });
    assert.equal('reasoning_budget' in cleaned, false);
    assert.equal(cleaned.reasoning_budget_tokens, 0);

    const offPreset = { ...defaultLlmPreset(), enable_thinking: 'off' };
    const mergedLlama = mergeSamplingBody({ messages: [] }, offPreset, { engineKind: 'llama' });
    assert.deepEqual(mergedLlama.chat_template_kwargs, { enable_thinking: false });
    assert.equal(mergedLlama.reasoning_budget_tokens, 0);
    assert.equal(mergedLlama.cache_prompt, true);

    const explicitCacheFalse = mergeSamplingBody(
      { messages: [], cache_prompt: false, reasoning_budget: 128 },
      offPreset,
      { engineKind: 'llama' }
    );
    assert.equal(explicitCacheFalse.cache_prompt, false);
    assert.equal(explicitCacheFalse.reasoning_budget_tokens, 128);
    assert.equal('reasoning_budget' in explicitCacheFalse, false);

    assert.equal(isSwaOrHybridLlamaModel({ filename: 'Gemma-4-12B.gguf', displayName: 'Gemma 4' }), true);
    assert.equal(isSwaOrHybridLlamaModel({ filename: 'Llama-3.1-8B.gguf', displayName: 'Llama 3.1' }), false);
  });

  it('pruneSlotCacheDir retains only the newest 2 .bin files', async () => {
    const dir = mkdtempSync(path.join(os.tmpdir(), 'rona-slot-prune-'));
    try {
      const f1 = path.join(dir, 'a.bin');
      const f2 = path.join(dir, 'b.bin');
      const f3 = path.join(dir, 'c.bin');
      writeFileSync(f1, '1');
      writeFileSync(f2, '2');
      writeFileSync(f3, '3');
      const now = Date.now() / 1000;
      utimesSync(f1, now - 30, now - 30);
      utimesSync(f2, now - 20, now - 20);
      utimesSync(f3, now - 10, now - 10);
      await pruneSlotCacheDir(dir, 2);
      const rem = readdirSync(dir).sort();
      assert.deepEqual(rem, ['b.bin', 'c.bin']);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  describe('E2E: POST /api/llm/preload, BMoE park/restore vs idle kill, and llama slot save/restore', () => {
    let tmpDir;
    let prevHome;
    let prevLogDir;
    let prevBmoeLogDir;
    let prevFailUnload;
    let prevLlamaLoadMs;
    let ctx;
    let server;
    let port;
    let moeEntry;
    let denseEntry;
    let swaDenseEntry;
    let sdEntry;

    before(async () => {
      tmpDir = mkdtempSync(path.join(os.tmpdir(), 'rona-v1039-e2e-'));
      prevHome = process.env.RONA_PC_SERVER_HOME;
      prevLogDir = process.env.MOCK_LOG_DIR;
      prevBmoeLogDir = process.env.MOCK_BMOE_LOG_DIR;
      prevFailUnload = process.env.MOCK_BMOE_FAIL_UNLOAD;
      prevLlamaLoadMs = process.env.MOCK_LLAMA_LOAD_MS;

      process.env.RONA_PC_SERVER_HOME = tmpDir;
      process.env.MOCK_LOG_DIR = tmpDir;
      process.env.MOCK_BMOE_LOG_DIR = tmpDir;
      process.env.MOCK_LLAMA_LOAD_MS = '250';
      delete process.env.MOCK_BMOE_FAIL_UNLOAD;

      const llmDir = path.join(tmpDir, 'models', 'llm');
      const ckptDir = path.join(tmpDir, 'models', 'checkpoints');
      mkdirSync(llmDir, { recursive: true });
      mkdirSync(ckptDir, { recursive: true });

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
      writeFileSync(
        path.join(llmDir, 'Gemma-4-Dense-12B.gguf'),
        makeSyntheticGguf([
          { key: 'general.architecture', type: 'string', value: 'gemma4' },
          { key: 'gemma4.block_count', type: 'u32', value: 40 },
        ])
      );
      writeFileSync(path.join(ckptDir, 'sdxl-base.safetensors'), Buffer.alloc(32, 1));

      ctx = await createContext({
        logger: () => {},
        configOverride: {
          host: '127.0.0.1',
          port: 0,
          auth_enabled: false,
          llm_dirs: [llmDir],
          checkpoint_dirs: [ckptDir],
          runtime_dir: path.join(tmpDir, 'runtime'),
          outputs_dir: path.join(tmpDir, 'outputs'),
          llama_binary_path: process.execPath,
          llama_binary_prefix_args: [MOCK_LLAMA],
          bmoe_binary_path: process.execPath,
          bmoe_binary_prefix_args: [MOCK_BMOE],
          sd_binary_path: process.execPath,
          sd_binary_prefix_args: [MOCK_SD],
          llm_idle_timeout_sec: 1.5,
          sd_unload_grace_sec: 0,
        },
      });
      // 호스트 실 GPU 여유 VRAM 상태와 무관하게 parkedBmoe 유지 경로를 결정적으로 검증
      ctx.gpu = {
        ...ctx.gpu,
        backend: 'cuda',
        deviceName: 'Mock RTX 4090 24GB',
        vramTotalMb: 24576,
        vramFreeMb: 20480,
        vramUsedMb: 4096,
      };
      ctx.refreshGpu = async () => ctx.gpu;
      ctx.rescan();
      server = createHttpServer(ctx);
      await new Promise((r) => server.listen(0, '127.0.0.1', r));
      port = server.address().port;

      const models = (await req(port, 'GET', '/v1/models')).json.data;
      moeEntry = models.find((m) => m.filename.includes('Gemma-4-26B-A4B'));
      denseEntry = models.find((m) => m.filename.includes('Llama-3.1-8B'));
      swaDenseEntry = models.find((m) => m.filename.includes('Gemma-4-Dense-12B'));
      const cat = ctx.getModelsCatalog(false);
      sdEntry = cat.models.find((m) => m.category === 'checkpoints');
    });

    after(async () => {
      await ctx?.manager.unloadAll();
      await new Promise((r) => server?.close(r));
      if (prevHome === undefined) delete process.env.RONA_PC_SERVER_HOME;
      else process.env.RONA_PC_SERVER_HOME = prevHome;
      if (prevLogDir === undefined) delete process.env.MOCK_LOG_DIR;
      else process.env.MOCK_LOG_DIR = prevLogDir;
      if (prevBmoeLogDir === undefined) delete process.env.MOCK_BMOE_LOG_DIR;
      else process.env.MOCK_BMOE_LOG_DIR = prevBmoeLogDir;
      if (prevFailUnload === undefined) delete process.env.MOCK_BMOE_FAIL_UNLOAD;
      else process.env.MOCK_BMOE_FAIL_UNLOAD = prevFailUnload;
      if (prevLlamaLoadMs === undefined) delete process.env.MOCK_LLAMA_LOAD_MS;
      else process.env.MOCK_LLAMA_LOAD_MS = prevLlamaLoadMs;
      rmSync(tmpDir, { recursive: true, force: true });
    });

    it('POST /api/llm/preload coalesces concurrent calls, hands off to /v1/chat/completions with same PID, hits alreadyReady, and unloads on idle', async () => {
      await ctx.manager.unloadAll();

      // 1) Concurrent preload + chat handoff during load must share ONE process
      const p1 = req(port, 'POST', '/api/llm/preload', { body: { model: denseEntry.id } });
      const p2 = req(port, 'POST', '/api/llm/preload', { body: { model: denseEntry.id } });
      await sleep(50);
      const chatPromise = req(port, 'POST', '/v1/chat/completions', {
        body: { model: denseEntry.id, messages: [{ role: 'user', content: 'hello' }], stream: false },
      });

      const [r1, r2, chatRes] = await Promise.all([p1, p2, chatPromise]);
      assert.equal(r1.status, 200);
      assert.equal(r1.json.ok, true);
      assert.equal(r2.json.ok, true);
      assert.equal(chatRes.status, 200);

      const events = readFileSync(path.join(tmpDir, 'events.log'), 'utf8')
        .trim()
        .split('\n')
        .filter((l) => l.startsWith('llama-start'));
      assert.equal(events.length, 1, 'preload + concurrent chat must not spawn duplicate llama-server');

      // 2) Already ready -> alreadyReady: true without restart
      const hit = await req(port, 'POST', '/api/llm/preload', { body: { model: denseEntry.id } });
      assert.equal(hit.status, 200);
      assert.equal(hit.json.ok, true);
      assert.equal(hit.json.alreadyReady, true);
      assert.equal(hit.json.engineKind, 'llama');

      // 3) Idle timeout unloads preloaded llama-server and saves NVMe KV slot snapshot
      const pid = Number(readFileSync(path.join(tmpDir, 'llama-pid.txt'), 'utf8'));
      await waitFor(() => !isAlive(pid) && ctx.manager.state === 'IDLE', 6000);
      const slotDir = path.join(tmpDir, 'runtime', 'slot-cache');
      const slotFiles = existsSync(slotDir) ? readdirSync(slotDir).filter((f) => f.endsWith('.bin')) : [];
      assert.equal(slotFiles.length, 1, 'dense llama-server should persist KV slot snapshot on idle unload');

      // 4) Next preload restores KV slot snapshot on boot
      const r3 = await req(port, 'POST', '/api/llm/preload', { body: { model: denseEntry.id } });
      assert.equal(r3.json.ok, true);
      const evAfter = readFileSync(path.join(tmpDir, 'events.log'), 'utf8');
      assert.ok(evAfter.includes('slot-restore '), 'restarted dense llama-server must restore KV slot');
      await ctx.manager.unloadAll();
    });

    it('SWA/hybrid Dense model (Gemma-4) omits --slot-save-path and skips slot endpoints', async () => {
      await ctx.manager.unloadAll();
      const res = await req(port, 'POST', '/api/llm/preload', { body: { model: swaDenseEntry.id } });
      assert.equal(res.status, 200);
      assert.equal(res.json.ok, true);
      const args = JSON.parse(readFileSync(path.join(tmpDir, 'llama-args.json'), 'utf8'));
      assert.equal(args.includes('--slot-save-path'), false, 'Gemma 4 SWA model must not use --slot-save-path');
      assert.ok(args.includes('--no-warmup'));
      await ctx.manager.unloadAll();
    });

    it('preload skips with busy while SD job is active, and yields/aborts if SD arrives mid-preload', async () => {
      await ctx.manager.unloadAll();
      // Trigger SD job directly
      const sdRes = await req(port, 'POST', '/api/sd/generate', {
        body: { prompt: 'a cat', model: sdEntry.id, steps: 4, width: 512, height: 512 },
      });
      assert.equal(sdRes.status, 202);
      const jobId = sdRes.json.id;

      // Preload during active SD must immediately return busy without disturbing SD
      const busyPre = await req(port, 'POST', '/api/llm/preload', { body: { model: denseEntry.id } });
      assert.equal(busyPre.status, 200);
      assert.equal(busyPre.json.ok, false);
      assert.equal(busyPre.json.skipped, 'busy');

      await waitFor(async () => {
        const j = (await req(port, 'GET', `/api/sd/jobs/${jobId}`)).json;
        return j && (j.status === 'done' || j.status === 'error');
      }, 10000);
      const finalJob = (await req(port, 'GET', `/api/sd/jobs/${jobId}`)).json;
      assert.equal(finalJob.status, 'done');

      // Now test preload aborted by incoming SD job mid-load
      process.env.MOCK_LLAMA_LOAD_MS = '1200';
      const slowPreload = req(port, 'POST', '/api/llm/preload', { body: { model: denseEntry.id } });
      await sleep(100);
      const sdRes2 = await req(port, 'POST', '/api/sd/generate', {
        body: { prompt: 'a dog', model: sdEntry.id, steps: 4, width: 512, height: 512 },
      });
      assert.equal(sdRes2.status, 202);
      const preOut = await slowPreload;
      assert.equal(preOut.json.ok, false);
      await waitFor(async () => {
        const j = (await req(port, 'GET', `/api/sd/jobs/${sdRes2.json.id}`)).json;
        return j && j.status === 'done';
      }, 10000);
      process.env.MOCK_LLAMA_LOAD_MS = '250';
    });

    it('BMoE dual-mode unload: parks via session/unload on SD switch and restores via runs/load with same PID, fully kills on idle/unloadAll', async () => {
      await ctx.manager.unloadAll();
      // 1) Start BMoE via chat
      const c1 = await req(port, 'POST', '/v1/chat/completions', {
        body: { model: moeEntry.id, messages: [{ role: 'user', content: 'hi moe' }], stream: false },
      });
      assert.equal(c1.status, 200);
      const pid1 = Number(readFileSync(path.join(tmpDir, 'bmoe-pid.txt'), 'utf8'));
      assert.equal(isAlive(pid1), true);

      // 2) Switch to SD -> BMoE should call session/unload and stay parked (same PID alive!)
      const sdRes = await req(port, 'POST', '/api/sd/generate', {
        body: { prompt: 'mountain landscape', model: sdEntry.id, steps: 4, width: 512, height: 512 },
      });
      assert.equal(sdRes.status, 202);
      await waitFor(async () => {
        const j = (await req(port, 'GET', `/api/sd/jobs/${sdRes.json.id}`)).json;
        return j && j.status === 'done';
      }, 10000);
      assert.equal(isAlive(pid1), true, 'parked bmoe-server daemon should remain alive during SD switch');

      // 3) Return to chat -> restores via /api/runs/load on the SAME PID!
      const c2 = await req(port, 'POST', '/v1/chat/completions', {
        body: { model: moeEntry.id, messages: [{ role: 'user', content: 'welcome back' }], stream: false },
      });
      assert.equal(c2.status, 200);
      const pid2 = Number(readFileSync(path.join(tmpDir, 'bmoe-pid.txt'), 'utf8'));
      assert.equal(pid2, pid1, 'BMoE return from SD must reuse parked daemon without respawning');
      const bmoeEvents = readFileSync(path.join(tmpDir, 'bmoe-events.log'), 'utf8');
      assert.ok(bmoeEvents.includes('bmoe-session-unload'));
      assert.ok(bmoeEvents.includes('bmoe-runs-load:run-latest-1'));

      // 4) Idle unload terminates BMoE process completely (0W D3cold)
      await waitFor(() => !isAlive(pid1) && ctx.manager.state === 'IDLE', 6000);
      assert.equal(isAlive(pid1), false);

      // 5) Fallback: if session/unload fails, BMoE is force-killed immediately on SD switch
      process.env.MOCK_BMOE_FAIL_UNLOAD = '1';
      const c3 = await req(port, 'POST', '/v1/chat/completions', {
        body: { model: moeEntry.id, messages: [{ role: 'user', content: 'fallback test' }], stream: false },
      });
      assert.equal(c3.status, 200);
      const pid3 = Number(readFileSync(path.join(tmpDir, 'bmoe-pid.txt'), 'utf8'));
      assert.equal(isAlive(pid3), true);
      const sdRes2 = await req(port, 'POST', '/api/sd/generate', {
        body: { prompt: 'ocean', model: sdEntry.id, steps: 4, width: 512, height: 512 },
      });
      await waitFor(async () => {
        const j = (await req(port, 'GET', `/api/sd/jobs/${sdRes2.json.id}`)).json;
        return j && j.status === 'done';
      }, 10000);
      assert.equal(isAlive(pid3), false, 'failed session/unload must fall back to full process termination');
      delete process.env.MOCK_BMOE_FAIL_UNLOAD;
    });
  });
});
