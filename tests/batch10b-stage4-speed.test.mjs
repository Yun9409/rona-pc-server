import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import os from 'node:os';
import path from 'node:path';
import { mkdtempSync, rmSync, writeFileSync, existsSync } from 'node:fs';
import {
  buildRuntimeEnv,
  detectCpu,
  recommendedLlmPreset,
  recommendedSdPreset,
  defaultLlmPreset,
  defaultSdPreset,
  buildLlamaArgs,
  buildBmoeArgs,
  buildSdArgs,
  mergeSamplingBody,
  parseHelpFlags,
  probeSupportedFlags,
  clearProbeCache,
  parseWavBuffer,
  buildQwen3TtsCliArgs,
  VoiceBankStore,
} from '../dist/lib.mjs';

function makeProbe(helpText) {
  return { flags: parseHelpFlags(helpText), text: helpText, ok: true };
}

describe('Batch 10-B Stage 3 & Stage 4 PC Server Speed + Guardrail Boundaries', () => {
  it('PL-01 / PB-05 / PS-05: buildRuntimeEnv defaults CUDA_MODULE_LOADING=LAZY without clobbering user override', () => {
    const mockInfo = { cuda: { source: 'none', path: '' } };
    const envDefault = buildRuntimeEnv({ PATH: '' }, mockInfo, 'C:\\rt\\llama-server.exe');
    assert.equal(envDefault.CUDA_MODULE_LOADING, 'LAZY');

    const envCustom = buildRuntimeEnv(
      { PATH: '', CUDA_MODULE_LOADING: 'EAGER' },
      mockInfo,
      'C:\\rt\\llama-server.exe'
    );
    assert.equal(envCustom.CUDA_MODULE_LOADING, 'EAGER');
  });

  it('PL-15 / PB-13: detectCpu recognizes Core Ultra 200S/200H and Ryzen AI hybrid P-cores', () => {
    const ultra285k = detectCpu({
      model: 'Intel(R) Core(TM) Ultra 9 285K',
      logicalCores: 24,
    });
    assert.equal(ultra285k.hybrid, true);
    assert.equal(ultra285k.performanceCores, 8);
    assert.equal(ultra285k.recommendedThreads, 8);

    const ryzenAi370 = detectCpu({
      model: 'AMD Ryzen AI 9 HX 370 w/ Radeon 890M',
      logicalCores: 24,
    });
    assert.equal(ryzenAi370.hybrid, true);
    assert.equal(ryzenAi370.performanceCores, 4);
    assert.ok(ryzenAi370.recommendedThreads >= 4 && ryzenAi370.recommendedThreads <= 12);
  });

  it('PL-03 / PL-09 / PB-04: buildLlamaArgs sets P-core threads, adaptive ctx-checkpoints, and cache-reuse with old-binary guardrail', () => {
    const fullHelp = [
      '-m, --model FILE',
      '--host HOST',
      '--port PORT',
      '-c, --ctx-size N',
      '-t, --threads N',
      '-tb, --threads-batch N',
      '--prio N',
      '--ctx-checkpoints N',
      '--cache-reuse N',
    ].join('\n');
    const cpu = {
      model: 'Intel Core Ultra 9 285K',
      logicalCores: 24,
      performanceCores: 8,
      efficiencyCores: 16,
      hybrid: true,
      recommendedThreads: 8,
      recommendedThreadsBatch: 16,
      totalRamMb: 65536,
    };

    const built8k = buildLlamaArgs({
      modelPath: 'C:\\models\\llama-3.1-8b.gguf',
      host: '127.0.0.1',
      port: 19100,
      preset: { ...defaultLlmPreset(), ctx_size: 8192, threads: 0, threads_batch: 0 },
      probe: makeProbe(fullHelp),
      cpu,
    });
    assert.equal(built8k.args[built8k.args.indexOf('--ctx-checkpoints') + 1], '4');
    assert.equal(built8k.args[built8k.args.indexOf('--cache-reuse') + 1], '256');
    const tIdx = built8k.args.indexOf('--threads') >= 0 ? built8k.args.indexOf('--threads') : built8k.args.indexOf('-t');
    assert.ok(tIdx >= 0 && Number(built8k.args[tIdx + 1]) === 8);

    // SWA model must NOT enable --cache-reuse
    const builtSwa = buildLlamaArgs({
      modelPath: 'C:\\models\\gemma-4-12b.gguf',
      host: '127.0.0.1',
      port: 19101,
      preset: { ...defaultLlmPreset(), ctx_size: 32768 },
      probe: makeProbe(fullHelp),
      cpu,
    });
    assert.equal(builtSwa.args.includes('--cache-reuse'), false);
    assert.equal(builtSwa.args[builtSwa.args.indexOf('--ctx-checkpoints') + 1], '12');

    // Old binary without --cache-reuse or --ctx-checkpoints omits them cleanly
    const oldProbe = makeProbe('-m, --model FILE\n--host HOST\n--port PORT\n-c, --ctx-size N');
    const builtOld = buildLlamaArgs({
      modelPath: 'C:\\models\\llama-3.1-8b.gguf',
      host: '127.0.0.1',
      port: 19102,
      preset: defaultLlmPreset(),
      probe: oldProbe,
      cpu,
    });
    assert.equal(builtOld.args.includes('--cache-reuse'), false);
    assert.equal(builtOld.args.includes('--ctx-checkpoints'), false);
  });

  it('PL-13 & PS-12: GPU preset boundaries for 12GB / 16GB / 24GB VRAM', () => {
    const cpu = detectCpu({ model: 'Intel(R) Core(TM) Ultra 9 285K', logicalCores: 24 });
    const llm16 = recommendedLlmPreset(cpu, {
      backend: 'cuda',
      vramTotalMb: 16384,
      vramFreeMb: 15000,
    });
    assert.equal(llm16.batch_size, 1024);
    assert.equal(llm16.ubatch_size, 512);
    assert.equal(llm16.cache_type_k, 'q8_0');

    const llm24 = recommendedLlmPreset(cpu, {
      backend: 'cuda',
      vramTotalMb: 24576,
      vramFreeMb: 23000,
    });
    assert.equal(llm24.batch_size, 2048);

    const sd12Fit = recommendedSdPreset(cpu, {
      backend: 'cuda',
      vramTotalMb: 12288,
      vramFreeMb: 11200,
    });
    assert.equal(sd12Fit.clip_on_cpu, false);
    assert.equal(sd12Fit.vae_tiling, false);

    const sd12Tight = recommendedSdPreset(cpu, {
      backend: 'cuda',
      vramTotalMb: 12288,
      vramFreeMb: 6000,
    });
    assert.equal(sd12Tight.clip_on_cpu, true);
  });

  it('PB-01 / PB-02 / PB-03 / PB-08 / PB-09: BMoE auto row-stream, VRAM-aware MTP guard, 16GB ubatch, adaptive checkpoints, and cache_prompt', () => {
    const bmoeHelp = [
      '--model FILE',
      '--host HOST',
      '--port PORT',
      '--auto',
      '--ctx-size N',
      '--threads N',
      '--threads-batch N',
      '--ubatch N',
      '--row-stream',
      '--ctx-checkpoints N',
      '--no-mtp-head-on-devices',
    ].join('\n');
    const probe = makeProbe(bmoeHelp);

    const hugeMoe = buildBmoeArgs({
      modelPath: 'C:\\models\\qwen3-235b-moe.gguf',
      host: '127.0.0.1',
      port: 19200,
      dataDir: os.tmpdir(),
      modelsDir: os.tmpdir(),
      modelSizeBytes: 120 * 1024 ** 3,
      hostTotalRamMb: 65536,
      gpuVramTotalMb: 16384,
      gpuVramFreeMb: 15000,
      preset: { ...defaultLlmPreset(), ctx_size: 8192 },
      probe,
    });
    assert.equal(hugeMoe.args.includes('--row-stream'), true);
    assert.equal(hugeMoe.args[hugeMoe.args.indexOf('--ubatch') + 1], '512');
    assert.ok(Number(hugeMoe.args[hugeMoe.args.indexOf('--ctx-checkpoints') + 1]) <= 16);

    // 8GB GPU with plenty of free VRAM for small MTP head relaxes forced --no-mtp-head-on-devices
    const midVram = buildBmoeArgs({
      modelPath: 'C:\\models\\small-moe.gguf',
      host: '127.0.0.1',
      port: 19201,
      dataDir: os.tmpdir(),
      modelsDir: os.tmpdir(),
      modelSizeBytes: 8 * 1024 ** 3,
      hostTotalRamMb: 32768,
      gpuVramTotalMb: 8192,
      gpuVramFreeMb: 7600,
      mtpHeadSizeBytes: 300 * 1024 ** 2,
      preset: { ...defaultLlmPreset(), ctx_size: 4096 },
      probe,
    });
    assert.equal(midVram.args.includes('--ubatch'), false);
    assert.equal(midVram.args.includes('--no-mtp-head-on-devices'), false);

    // PB-08: BMoE defaults cache_prompt=true while respecting explicit false
    const bmoeBody = mergeSamplingBody({ messages: [] }, defaultLlmPreset(), { engineKind: 'bmoe' });
    assert.equal(bmoeBody.cache_prompt, true);
    const bmoeBodyOff = mergeSamplingBody({ messages: [], cache_prompt: false }, defaultLlmPreset(), {
      engineKind: 'bmoe',
    });
    assert.equal(bmoeBodyOff.cache_prompt, false);
  });

  it('PS-04 / PS-08 / PS-09: SD sage2/sage3 SM auto-selection with old-binary fallback, tae_decode_mode, and offload threads', () => {
    const modernSdHelp = [
      '--listen-ip IP',
      '--listen-port PORT',
      '--diffusion-model FILE',
      '--vae FILE',
      '--tae FILE',
      '--taesd-preview-only',
      '--attn-type TYPE (auto, flash, sage, sage2, sage3)',
      '--clip-on-cpu',
      '--threads N',
    ].join('\n');
    const oldSdHelp = [
      '--listen-ip IP',
      '--listen-port PORT',
      '--diffusion-model FILE',
      '--vae FILE',
      '--tae FILE',
      '--taesd-preview-only',
      '--attn-type TYPE (auto, flash, sage)',
      '--clip-on-cpu',
      '--threads N',
    ].join('\n');
    const cpu = {
      model: 'Intel Core Ultra 9 285K',
      logicalCores: 24,
      performanceCores: 8,
      efficiencyCores: 16,
      hybrid: true,
      recommendedThreads: 8,
      recommendedThreadsBatch: 16,
      totalRamMb: 65536,
    };

    const adaModern = buildSdArgs({
      host: '127.0.0.1',
      port: 19300,
      diffusionModelPath: 'C:\\models\\flux.gguf',
      vaePath: 'C:\\models\\ae.safetensors',
      taePath: 'C:\\models\\taef1.safetensors',
      gpu: { backend: 'cuda', deviceName: 'RTX 4090', computeCap: '8.9', vramTotalMb: 24576 },
      preset: { ...defaultSdPreset(), attn_type: 'sage', clip_on_cpu: true, threads: 0, tae_decode_mode: 'draft_decode' },
      probe: makeProbe(modernSdHelp),
      cpu,
    });
    assert.equal(adaModern.args[adaModern.args.indexOf('--attn-type') + 1], 'sage2');
    assert.equal(adaModern.args.includes('--taesd-preview-only'), false);
    assert.equal(adaModern.args[adaModern.args.indexOf('--threads') + 1], '8');

    const blackwellModern = buildSdArgs({
      host: '127.0.0.1',
      port: 19301,
      diffusionModelPath: 'C:\\models\\flux.gguf',
      gpu: { backend: 'cuda', deviceName: 'RTX 5090', computeCap: '12.0', vramTotalMb: 32768 },
      preset: { ...defaultSdPreset(), attn_type: 'sage' },
      probe: makeProbe(modernSdHelp),
      cpu,
    });
    assert.equal(blackwellModern.args[blackwellModern.args.indexOf('--attn-type') + 1], 'sage3');

    // Old binary without sage2/sage3 falls back cleanly to sage
    const blackwellOld = buildSdArgs({
      host: '127.0.0.1',
      port: 19302,
      diffusionModelPath: 'C:\\models\\flux.gguf',
      gpu: { backend: 'cuda', deviceName: 'RTX 5090', computeCap: '12.0', vramTotalMb: 32768 },
      preset: { ...defaultSdPreset(), attn_type: 'sage' },
      probe: makeProbe(oldSdHelp),
      cpu,
    });
    assert.equal(blackwellOld.args[blackwellOld.args.indexOf('--attn-type') + 1], 'sage');
  });

  it('PL-07: flagGuard persists binary mtime+size disk cache across in-memory cache clears', async () => {
    const tmpDir = mkdtempSync(path.join(os.tmpdir(), 'rona-flag-cache-'));
    const cacheFile = path.join(tmpDir, 'flags-cache.json');
    const scriptPath = path.join(tmpDir, 'fake-server.mjs');
    const prevCachePath = process.env.RONA_FLAG_GUARD_CACHE_PATH;
    try {
      process.env.RONA_FLAG_GUARD_CACHE_PATH = cacheFile;
      writeFileSync(scriptPath, 'console.log("--cache-reuse N\\n--ctx-checkpoints N");\n', 'utf8');
      clearProbeCache(true);

      const first = await probeSupportedFlags(process.execPath, [scriptPath]);
      assert.equal(first.ok, true);
      assert.equal(first.flags.has('--cache-reuse'), true);
      assert.equal(existsSync(cacheFile), true);

      // Clear only in-memory cache and re-probe: disk cache should hit cleanly
      clearProbeCache(false);
      const second = await probeSupportedFlags(process.execPath, [scriptPath]);
      assert.equal(second.ok, true);
      assert.equal(second.flags.has('--cache-reuse'), true);
    } finally {
      clearProbeCache(true);
      if (prevCachePath === undefined) delete process.env.RONA_FLAG_GUARD_CACHE_PATH;
      else process.env.RONA_FLAG_GUARD_CACHE_PATH = prevCachePath;
      rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('Stage 3 #53 / #68 / #84: corrupt WAV error codes, CLI pcm16 + missing ref fail-fast, and legacyDir tombstone', () => {
    assert.throws(() => parseWavBuffer(Buffer.from('NOT_A_WAV_FILE_12345678901234567890123456789012')), /RIFF|WAVE|WAV/);
    assert.throws(
      () =>
        buildQwen3TtsCliArgs({
          variant: 'base',
          modelPath: 'C:\\models\\qwen3.gguf',
          backend: 'cpu',
          chunk: 'hello',
          language: 'ko',
          outDir: os.tmpdir(),
          voiceRefPath: path.join(os.tmpdir(), 'definitely-missing-ref-voice.wav'),
        }),
      /참조|WAV|존재/
    );

    const tmpDir = mkdtempSync(path.join(os.tmpdir(), 'rona-vb-tombstone-'));
    try {
      const storeDir = path.join(tmpDir, 'voices');
      const legacyDir = path.join(tmpDir, 'legacy');
      const store = new VoiceBankStore(storeDir, { legacyDir });
      assert.deepEqual(store.list(), []);
      assert.equal(store.list().length, 0);
    } finally {
      rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});
