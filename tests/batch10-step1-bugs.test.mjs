import assert from 'node:assert/strict';
import http from 'node:http';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { describe, it } from 'node:test';
import {
  buildLlamaArgs,
  buildSdArgs,
  createManagedLineSplitter,
  defaultLlmPreset,
  defaultSdPreset,
  internalHttpRequest,
  parseHelpFlags,
  VramManager,
} from '../dist/lib.mjs';

const REPO = path.resolve(import.meta.dirname, '..');
const vramSrc = readFileSync(path.join(REPO, 'src', 'vramManager.ts'), 'utf8').replace(/\r\n/g, '\n');
const httpSrc = readFileSync(path.join(REPO, 'src', 'httpServer.ts'), 'utf8').replace(/\r\n/g, '\n');

function flagValue(args, flag) {
  const idx = args.indexOf(flag);
  return idx >= 0 && idx + 1 < args.length ? args[idx + 1] : null;
}

describe('Batch 10 Step 1 PC Server regressions (BUG-03..08, BUG-12..16)', () => {
  it('BUG-03: BMoE and Llama MTP standalone fallback recomputes standalone key instead of reusing MTP key', () => {
    const bmoeFallbackIdx = vramSrc.indexOf('bmoe-server 단독 폴백 실행 인자');
    assert.ok(bmoeFallbackIdx > 0);
    const bmoeSlice = vramSrc.slice(bmoeFallbackIdx - 900, bmoeFallbackIdx + 700);
    assert.ok(bmoeSlice.includes('const fallbackKey = createHash(\'sha1\').update(`bmoe:${JSON.stringify(fallbackProbeArgs.args)}`).digest(\'hex\')'));
    assert.ok(bmoeSlice.includes('key: fallbackKey'));

    const llamaFallbackIdx = vramSrc.indexOf('llama-server 단독 폴백 실행 인자');
    assert.ok(llamaFallbackIdx > 0);
    const llamaSlice = vramSrc.slice(llamaFallbackIdx - 900, llamaFallbackIdx + 700);
    assert.ok(llamaSlice.includes('const fallbackKey = createHash(\'sha1\').update(`llama:${JSON.stringify(fallbackProbeArgs.args)}`).digest(\'hex\')'));
    assert.ok(llamaSlice.includes('key: fallbackKey'));
  });

  it('BUG-04: buildSdArgs injects --attn-type sage only on CUDA, never on ROCm or Vulkan when attn_type is blank', () => {
    const modernHelp = [
      '  --listen-ip IP',
      '  --listen-port PORT',
      '  -m, --model FILE',
      '  --attn-type TYPE',
      '  --flash-attn MODE',
    ].join('\n');
    const probe = { flags: parseHelpFlags(modernHelp), text: modernHelp, ok: true };
    const preset = { ...defaultSdPreset(), attn_type: '', flash_attn: true };

    const cudaRes = buildSdArgs({
      host: '127.0.0.1',
      port: 8188,
      checkpointPath: 'C:\\models\\sd.safetensors',
      gpu: { backend: 'cuda', deviceName: 'RTX 4090', computeCap: '8.9', smArch: 'SM89' },
      preset,
      probe,
    });
    assert.equal(flagValue(cudaRes.args, '--attn-type'), 'sage');

    for (const backend of ['rocm', 'vulkan']) {
      const nonCudaRes = buildSdArgs({
        host: '127.0.0.1',
        port: 8188,
        checkpointPath: 'C:\\models\\sd.safetensors',
        gpu: { backend, deviceName: `AMD ${backend}`, computeCap: '', smArch: '' },
        preset,
        probe,
      });
      assert.equal(nonCudaRes.args.includes('--attn-type'), false, `${backend} must not get forced --attn-type sage`);
      assert.equal(flagValue(nonCudaRes.args, '--flash-attn'), 'off,diffusion=on,vae=on');
    }
  });

  it('BUG-05: createManagedLineSplitter preserves multi-byte UTF-8 and lines split across chunk boundaries and flushes tail', () => {
    const lines = [];
    const splitter = createManagedLineSplitter((line) => lines.push(line));
    const utf8Line = Buffer.from('진행률 step 10/20 완료\n마지막줄(개행없음)', 'utf8');
    // Split directly inside a 3-byte Hangul character and mid-line
    splitter.push(utf8Line.subarray(0, 2));
    splitter.push(utf8Line.subarray(2, 12));
    splitter.push(utf8Line.subarray(12, 24));
    splitter.push(utf8Line.subarray(24));
    assert.deepEqual(lines, ['진행률 step 10/20 완료']);
    splitter.flush();
    assert.deepEqual(lines, ['진행률 step 10/20 완료', '마지막줄(개행없음)']);
  });

  it('BUG-06: handleChat and /api/aux/run immediately reject when AbortSignal is already aborted before upstream request', () => {
    const chatIdx = httpSrc.indexOf('const forwardOnce = (reqPayload: Record<string, unknown>');
    assert.ok(chatIdx > 0);
    const chatSlice = httpSrc.slice(chatIdx, chatIdx + 450);
    assert.ok(chatSlice.includes('if (signal.aborted)'), 'handleChat forwardOnce must check signal.aborted before http.request');
    assert.ok(chatSlice.indexOf('if (signal.aborted)') < chatSlice.indexOf('http.request('));

    const auxIdx = httpSrc.indexOf('const llmJson = await new Promise<Record<string, unknown>>');
    assert.ok(auxIdx > 0);
    const auxSlice = httpSrc.slice(auxIdx, auxIdx + 350);
    assert.ok(auxSlice.includes('if (signal.aborted)'), '/api/aux/run must check signal.aborted before http.request');
    assert.ok(auxSlice.indexOf('if (signal.aborted)') < auxSlice.indexOf('http.request('));
  });

  it('BUG-07: idleTerminateParkedBmoe reschedules idle timer when deferred by active work', () => {
    const fnIdx = vramSrc.indexOf('private async idleTerminateParkedBmoe()');
    assert.ok(fnIdx > 0);
    const fnSlice = vramSrc.slice(fnIdx, fnIdx + 450);
    assert.match(
      fnSlice,
      /if\s*\(this\.current\s*\|\|\s*this\.hasQueuedOrRunningSdWork\(\)\s*\|\|\s*this\.hasActiveVideoWork\(\)\)\s*\{\s*this\.scheduleParkedBmoeIdle\(\);\s*return;\s*\}/
    );
  });

  it('BUG-08: preloadLlm aborts previous in-flight preload for a different model before registering new entry', async () => {
    const modelA = { id: 'm-a', displayName: 'Model A', absolutePath: 'C:\\a.gguf', sizeBytes: 1e9, kind: 'llm' };
    const modelB = { id: 'm-b', displayName: 'Model B', absolutePath: 'C:\\b.gguf', sizeBytes: 1e9, kind: 'llm' };
    const mgr = new VramManager({
      getConfig: () => ({ llm_idle_timeout_sec: 60, llm_load_timeout_sec: 5, runtime_dir: '' }),
      getCatalog: () => ({ models: [modelA, modelB] }),
      getPresets: () => ({ llm: {}, llm_default: defaultLlmPreset(), sd: {}, sd_default: defaultSdPreset() }),
      getRuntime: () => ({ backend: 'cpu' }),
    });
    // Hold the mutex so preload A enters preloadInFlight while waiting for acquire()
    let releaseHold;
    const holdPromise = new Promise((r) => {
      releaseHold = r;
    });
    const origAcquire = mgr.acquire.bind(mgr);
    let acquireCalls = 0;
    mgr.acquire = async () => {
      acquireCalls += 1;
      if (acquireCalls === 1) {
        await holdPromise;
      }
      return origAcquire();
    };
    mgr.resolveLlmModel = (ref) => (ref === 'm-b' ? modelB : modelA);
    mgr.ensureLlm = async (m, _p, sig) => {
      if (sig.aborted) throw new DOMException('Aborted', 'AbortError');
      return { port: 12345, preset: defaultLlmPreset(), reused: false };
    };
    mgr.releaseGpuAudioForVram = async () => {};

    const pA = mgr.preloadLlm('m-a');
    const firstController = mgr.preloadInFlight?.ac;
    assert.ok(firstController, 'first preload controller must be tracked');
    const pB = mgr.preloadLlm('m-b');
    assert.equal(firstController.signal.aborted, true, 'switching preload model must abort previous in-flight preload');
    releaseHold();
    const [resA, resB] = await Promise.all([pA, pB]);
    assert.equal(resA.ok, false);
    assert.equal(resA.skipped, 'aborted');
    assert.equal(resB.ok, true);
    assert.equal(resB.modelId, 'm-b');
  });

  it('BUG-12: buildLlamaArgs MoE auto plan passes -ngl 999 instead of 99', () => {
    const help = [
      '-m, --model FILE',
      '--fit on|off',
      '-ngl, --gpu-layers N',
      '--cpu-moe',
      '--moe-cache-mib N',
      '--load-mode MODE',
      '-fa, --flash-attn MODE',
      '-ctk TYPE',
      '-ctv TYPE',
      '-c, --ctx-size N',
      '-b, --batch-size N',
      '-ub, --ubatch-size N',
    ].join('\n');
    const built = buildLlamaArgs({
      modelPath: 'C:\\models\\Qwen-120L-MoE.gguf',
      host: '127.0.0.1',
      port: 18080,
      preset: defaultLlmPreset(),
      probe: { flags: parseHelpFlags(help), text: help, ok: true },
      isMoeModel: true,
      modelSizeBytes: 18 * 1024 * 1024 * 1024,
      gpuVramTotalMb: 8188,
      gpuVramFreeMb: 7600,
    });
    assert.equal(flagValue(built.args, '-ngl'), '999');
  });

  it('BUG-13: buildLlamaArgs clamps MTP spec_draft_n_max to 1..4 for all user-supplied values', () => {
    const help = [
      '-m, --model FILE',
      '--spec-type draft-mtp',
      '--spec-draft-n-max N',
      '--spec-draft-p-min P',
    ].join('\n');
    const probe = { flags: parseHelpFlags(help), text: help, ok: true };
    const cases = [
      [0, '1'],
      [-5, '1'],
      [3, '3'],
      [8, '4'],
      [16, '4'],
      [32, '4'],
    ];
    for (const [inputMax, expected] of cases) {
      const built = buildLlamaArgs({
        modelPath: 'C:\\models\\gemma4.gguf',
        specMtpEnabled: true,
        host: '127.0.0.1',
        port: 18081,
        preset: { ...defaultLlmPreset(), specMtpEnabled: true, spec_draft_n_max: inputMax, specMtpDraftMax: undefined },
        probe,
      });
      assert.equal(flagValue(built.args, '--spec-draft-n-max'), expected, `spec_draft_n_max=${inputMax} must clamp to ${expected}`);
    }
  });

  it('BUG-14: buildSdArgs preserves explicit advanced flash_attn_mode via --attn-type when flag probe fails', () => {
    const failedProbe = { ok: false, flags: new Set(), text: '' };
    const res = buildSdArgs({
      host: '127.0.0.1',
      port: 8189,
      checkpointPath: 'C:\\models\\sd.safetensors',
      gpu: { backend: 'cuda', deviceName: 'RTX 4070', computeCap: '8.9', smArch: 'SM89' },
      preset: { ...defaultSdPreset(), attn_type: '', flash_attn: true, flash_attn_mode: 'sage2' },
      probe: failedProbe,
    });
    assert.equal(flagValue(res.args, '--attn-type'), 'sage2');
  });

  it('BUG-15: internalHttpRequest enforces maxResponseBytes cap and cleans up abort listener on response error', async () => {
    const srv = http.createServer((req, res) => {
      if (req.url === '/big') {
        res.writeHead(200, { 'Content-Type': 'text/plain' });
        res.end('x'.repeat(4096));
        return;
      }
      if (req.url === '/reset') {
        res.writeHead(200, { 'Content-Type': 'text/plain', 'Content-Length': '10000' });
        res.write('partial');
        setTimeout(() => req.socket.destroy(), 20);
        return;
      }
      res.writeHead(200);
      res.end('ok');
    });
    await new Promise((resolve) => srv.listen(0, '127.0.0.1', resolve));
    const addr = srv.address();
    const port = typeof addr === 'object' && addr ? addr.port : 0;
    try {
      await assert.rejects(
        () => internalHttpRequest({ port, method: 'GET', path: '/big', maxResponseBytes: 512 }),
        /응답 크기 제한 512/
      );

      let removeCalls = 0;
      const ac = new AbortController();
      const origRemove = ac.signal.removeEventListener.bind(ac.signal);
      ac.signal.removeEventListener = (...args) => {
        removeCalls += 1;
        return origRemove(...args);
      };
      await assert.rejects(
        () => internalHttpRequest({ port, method: 'GET', path: '/reset', signal: ac.signal }),
        /.+/
      );
      assert.ok(removeCalls >= 1, 'abort listener must be removed immediately on response error');
    } finally {
      await new Promise((resolve) => srv.close(resolve));
    }
  });

  it('BUG-16: handleChat non-streaming path guards writeHead with !res.headersSent and end with !res.writableEnded', () => {
    const branchIdx = httpSrc.indexOf("upRes.headers['content-type'] || 'application/json'");
    assert.ok(branchIdx > 0);
    const slice = httpSrc.slice(branchIdx - 220, branchIdx + 260);
    assert.ok(slice.includes('if (!res.headersSent)'));
    assert.ok(slice.includes('if (!res.writableEnded)'));
  });
});
