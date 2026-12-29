import assert from 'node:assert/strict';
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import {
  buildBmoeArgs,
  buildLlamaArgs,
  buildSdArgs,
  createContext,
  createHttpServer,
  defaultLlmPreset,
  defaultSdPreset,
  parseBmoeDescribeParamsFlags,
  parseHelpFlags,
  planLlamaMoeGpuCache,
  resolveLlmEngineForModel,
  sanitizeLlmPreset,
  sanitizeSdPreset,
} from '../dist/lib.mjs';

function flagValue(args, flag) {
  const idx = args.indexOf(flag);
  return idx >= 0 ? args[idx + 1] : undefined;
}

async function reqJson(port, method, urlPath, body) {
  const init = { method, headers: {} };
  if (body !== undefined) {
    init.headers['Content-Type'] = 'application/json';
    init.body = JSON.stringify(body);
  }
  const res = await fetch(`http://127.0.0.1:${port}${urlPath}`, init);
  const text = await res.text();
  let json = null;
  try {
    json = JSON.parse(text);
  } catch {
    /* ignore */
  }
  return { status: res.status, json, text };
}

describe('Batch QA Server Regressions — Audio Uninstall API, SageAttention Priority, BMoE Flag Probe & 26B-A4B MoE Speed Plan', () => {
  let tmpDir;
  let prevHome;
  let ctx;
  let server;
  let port;

  before(async () => {
    tmpDir = mkdtempSync(path.join(os.tmpdir(), 'rona-batch-qa-srv-'));
    prevHome = process.env.RONA_PC_SERVER_HOME;
    process.env.RONA_PC_SERVER_HOME = tmpDir;
    ctx = await createContext({
      logger: () => {},
      configOverride: {
        host: '127.0.0.1',
        port: 0,
        auth_enabled: false,
        runtime_dir: path.join(tmpDir, 'runtime'),
        outputs_dir: path.join(tmpDir, 'outputs'),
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

  it('1. DELETE /api/audio/models/:id and POST /api/audio/uninstall remove installed voice artifacts and report freedBytes', async () => {
    const audioModelsDir = path.join(tmpDir, 'models', 'audio');
    const whisperFile = path.join(audioModelsDir, 'ggml-large-v3-turbo-q5_0.bin');
    const qwenBaseDir = path.join(audioModelsDir, 'Qwen3-TTS-1.7B-Base');
    mkdirSync(qwenBaseDir, { recursive: true });
    writeFileSync(whisperFile, Buffer.alloc(4096, 7));
    writeFileSync(path.join(qwenBaseDir, 'qwen3-tts-12hz-1.7b-base-q8_0_v2.gguf'), Buffer.alloc(8192, 3));

    ctx.config.audio.whisperModelPath = whisperFile;

    // Delete single-file artifact via DELETE /api/audio/models/:id
    const delWhisper = await reqJson(port, 'DELETE', '/api/audio/models/stt-whisper-ko-turbo');
    assert.equal(delWhisper.status, 200, delWhisper.text);
    assert.equal(delWhisper.json.ok, true);
    assert.equal(delWhisper.json.id, 'stt-whisper-ko-turbo');
    assert.ok(delWhisper.json.freedBytes >= 4096);
    assert.equal(existsSync(whisperFile), false);
    assert.equal(ctx.config.audio.whisperModelPath, '');

    // Delete directory artifact via POST /api/audio/uninstall
    const delQwen = await reqJson(port, 'POST', '/api/audio/uninstall', { id: 'tts-qwen3-1.7b-base' });
    assert.equal(delQwen.status, 200, delQwen.text);
    assert.equal(delQwen.json.ok, true);
    assert.ok(delQwen.json.freedBytes >= 8192);
    assert.equal(existsSync(qwenBaseDir), false);

    // Unknown artifact ID returns 400 safely
    const delUnknown = await reqJson(port, 'DELETE', '/api/audio/models/not_a_real_audio_artifact');
    assert.equal(delUnknown.status, 400);
    assert.equal(delUnknown.json.ok, false);
  });

  it('2. sdArgs prioritizes --attn-type sage on GPU, supports sage2/sage2++/int8/off, and falls back silently on CPU or legacy binary', () => {
    const modernHelp = [
      '  --listen-ip IP',
      '  --listen-port PORT',
      '  -m, --model FILE',
      '  --diffusion-fa',
      '  --attn-type TYPE',
    ].join('\n');
    const modernProbe = { flags: parseHelpFlags(modernHelp), text: modernHelp, ok: true };
    const legacyHelp = [
      '  --listen-ip IP',
      '  --listen-port PORT',
      '  -m, --model FILE',
      '  --diffusion-fa',
    ].join('\n');
    const legacyProbe = { flags: parseHelpFlags(legacyHelp), text: legacyHelp, ok: true };
    const gpuCuda = { backend: 'cuda', deviceName: 'RTX 4070', vramTotalMb: 8188, vramFreeMb: 7500, vramUsedMb: 688, driverVersion: '', computeCap: '8.9', smArch: 'sm_89', detectedBy: 'nvidia-smi' };
    const gpuCpu = { backend: 'cpu', deviceName: 'CPU', vramTotalMb: 0, vramFreeMb: 0, vramUsedMb: 0, driverVersion: '', computeCap: '', smArch: '', detectedBy: 'fallback' };

    // Default GPU -> --attn-type sage (no redundant --diffusion-fa)
    const gpuDefault = buildSdArgs({
      host: '127.0.0.1',
      port: 19001,
      checkpointPath: 'C:\\models\\sd.safetensors',
      gpu: gpuCuda,
      preset: defaultSdPreset(),
      probe: modernProbe,
    });
    assert.equal(flagValue(gpuDefault.args, '--attn-type'), 'sage');
    assert.equal(gpuDefault.args.includes('--diffusion-fa'), false);

    // Explicit sage2++ and int8
    for (const mode of ['sage2', 'sage2++', 'int8']) {
      const res = buildSdArgs({
        host: '127.0.0.1',
        port: 19002,
        checkpointPath: 'C:\\models\\sd.safetensors',
        gpu: gpuCuda,
        preset: sanitizeSdPreset({ attn_type: mode }),
        probe: modernProbe,
      });
      assert.equal(flagValue(res.args, '--attn-type'), mode);
    }

    // Explicit off -> passes --attn-type off (no --diffusion-fa)
    const offRes = buildSdArgs({
      host: '127.0.0.1',
      port: 19003,
      checkpointPath: 'C:\\models\\sd.safetensors',
      gpu: gpuCuda,
      preset: sanitizeSdPreset({ attn_type: 'off', flash_attn: false }),
      probe: modernProbe,
    });
    assert.equal(flagValue(offRes.args, '--attn-type'), 'off');
    assert.equal(offRes.args.includes('--diffusion-fa'), false);

    // CPU environment -> silently skips --attn-type sage without crashing
    const cpuRes = buildSdArgs({
      host: '127.0.0.1',
      port: 19004,
      checkpointPath: 'C:\\models\\sd.safetensors',
      gpu: gpuCpu,
      preset: defaultSdPreset(),
      probe: modernProbe,
    });
    assert.equal(cpuRes.args.includes('--attn-type'), false);
    assert.equal(cpuRes.warnings.length, 0);

    // Legacy binary without --attn-type -> silently falls back internally to --diffusion-fa
    const legacyRes = buildSdArgs({
      host: '127.0.0.1',
      port: 19005,
      checkpointPath: 'C:\\models\\sd.safetensors',
      gpu: gpuCuda,
      preset: defaultSdPreset(),
      probe: legacyProbe,
    });
    assert.equal(legacyRes.args.includes('--attn-type'), false);
    assert.equal(legacyRes.args.includes('--diffusion-fa'), true);
  });

  it('3. parseBmoeDescribeParamsFlags extracts top-level flags, shorts, and switches from bmoe-cli --describe-params JSON', () => {
    const sampleJson = JSON.stringify([
      { key: 'ctx-size', flag: '--ctx-size', short: '-c' },
      { key: 'cache-type-k', flag: '--cache-type-k', short: '-ctk' },
      { key: 'cache-type-v', flag: '--cache-type-v', short: '-ctv' },
      {
        key: 'spec',
        flag: '',
        switches: [
          { flag: '--mtp', value: 'mtp' },
          { flag: '--drafter', value: 'drafter' },
          { flag: '--ngram', value: 'ngram' },
        ],
      },
      {
        key: 'mtp-head-on-devices',
        flag: '',
        switches: [
          { flag: '--mtp-head-on-devices', value: 'true' },
          { flag: '--no-mtp-head-on-devices', value: 'false' },
        ],
      },
      { key: 'draft', flag: '--draft' },
      { key: 'mtp-p-min', flag: '--mtp-p-min' },
    ]);
    const parsed = parseBmoeDescribeParamsFlags(sampleJson);
    for (const f of [
      '--ctx-size',
      '-c',
      '--cache-type-k',
      '-ctk',
      '--cache-type-v',
      '-ctv',
      '--mtp',
      '--drafter',
      '--ngram',
      '--mtp-head-on-devices',
      '--no-mtp-head-on-devices',
      '--draft',
      '--mtp-p-min',
    ]) {
      assert.equal(parsed.has(f), true, `expected flag ${f}`);
    }
  });

  it('4. Routes RAM-resident 26B-A4B Q5_K_M on 8GB GPU to high-speed llama.cpp GPU MoE cache plan and guards 8GB BMoE MTP OOM', () => {
    const modelBytes26B = 19_117_067_384; // Wicked-Stuff-26B-A4B Q5_K_M (~17.8 GiB)
    const modelBytes100B = 60 * 1024 * 1024 * 1024; // SSD-streaming huge MoE (~60 GiB)
    const moe26B = {
      filename: 'Wicked-Stuff-26B-A4B-v3.0-Final.i1-Q5_K_M.gguf',
      displayName: 'Wicked-Stuff-26B-A4B',
      absolutePath: 'C:\\models\\Wicked-Stuff-26B-A4B-v3.0-Final.i1-Q5_K_M.gguf',
      sizeBytes: modelBytes26B,
      gguf: { isMoe: true, architecture: 'gemma4', expertCount: 128, expertUsedCount: 8, detectionSource: 'gguf_metadata' },
    };

    // 8GB GPU + 32GB RAM + llama --moe-cache-mib -> auto-routes 26B-A4B to fast llama.cpp GPU expert cache path
    const decision26B = resolveLlmEngineForModel({
      mode: 'auto',
      model: moe26B,
      bmoeAvailable: true,
      gpuVramTotalMb: 8188,
      hostTotalRamMb: 32768,
      modelSizeBytes: modelBytes26B,
      llamaSupportsMoeCache: true,
    });
    assert.equal(decision26B.activeEngine, 'llama');
    assert.ok(decision26B.reason.includes('GPU 전문가 캐시'));

    // 60GB MoE on 32GB RAM -> still routes to bmoe for SSD streaming
    const decision100B = resolveLlmEngineForModel({
      mode: 'auto',
      model: { ...moe26B, sizeBytes: modelBytes100B },
      bmoeAvailable: true,
      gpuVramTotalMb: 8188,
      hostTotalRamMb: 32768,
      modelSizeBytes: modelBytes100B,
      llamaSupportsMoeCache: true,
    });
    assert.equal(decision100B.activeEngine, 'bmoe');

    // buildLlamaArgs generates optimal --fit off -ngl 99 --cpu-moe --moe-cache-mib + q8_0 KV + -b 512 -ub 256
    const llamaHelp = [
      '  -m, --model FILE',
      '  --host HOST',
      '  --port PORT',
      '  --no-webui',
      '  --fit [on|off]',
      '  -fitc, --fit-ctx N',
      '  -ngl, --n-gpu-layers N',
      '  --cpu-moe',
      '  --moe-cache-mib N',
      '  --kv-offload, --no-kv-offload',
      '  --load-mode MODE',
      '  -sm, --split-mode MODE',
      '  -mg, --main-gpu N',
      '  -fa, --flash-attn [on|off|auto]',
      '  -ctk, --cache-type-k TYPE',
      '  -ctv, --cache-type-v TYPE',
      '  -c, --ctx-size N',
      '  -b, --batch-size N',
      '  -ub, --ubatch-size N',
      '  -np, --parallel N',
      '  -t, --threads N',
      '  -tb, --threads-batch N',
      '  --no-warmup',
      '  --ctx-checkpoints N',
      '  --spec-type TYPE',
      '  --spec-draft-model FILE',
      '  --spec-draft-n-max N',
      '  --spec-draft-p-min P',
      '  --jinja',
    ].join('\n');
    const llamaProbe = { flags: parseHelpFlags(llamaHelp), text: llamaHelp, ok: true };
    const legacyBottleneckPreset = sanitizeLlmPreset({
      fit: 'on',
      n_gpu_layers: 'auto',
      cache_type_k: 'f16',
      cache_type_v: 'f16',
      ctx_size: 16384,
      batch_size: 2048,
      ubatch_size: 512,
      threads: 6,
      threads_batch: 10,
      speculative_mode: 'draft-mtp',
      specMtpEnabled: true,
      spec_draft_n_max: 3,
      spec_draft_p_min: 0.75,
    });

    const plan = planLlamaMoeGpuCache({
      preset: legacyBottleneckPreset,
      probe: llamaProbe,
      isMoeModel: true,
      modelSizeBytes: modelBytes26B,
      gpuVramTotalMb: 8188,
      gpuVramFreeMb: 7900,
      mtpEnabled: true,
    });
    assert.equal(plan.enabled, true);
    assert.ok(plan.moeCacheMib >= 4000 && plan.moeCacheMib <= 4500, `unexpected moeCacheMib=${plan.moeCacheMib}`);
    assert.equal(plan.cacheTypeK, 'q8_0');
    assert.equal(plan.cacheTypeV, 'q8_0');
    assert.equal(plan.batchSize, 512);
    assert.equal(plan.ubatchSize, 256);

    const built = buildLlamaArgs({
      modelPath: moe26B.absolutePath,
      specMtpEnabled: true,
      specMtpModelPath: 'C:\\models\\draft_mtp\\mtp-gemma-4-26B-A4B-it.gguf',
      host: '127.0.0.1',
      port: 19400,
      preset: legacyBottleneckPreset,
      probe: llamaProbe,
      isMoeModel: true,
      modelSizeBytes: modelBytes26B,
      gpuVramTotalMb: 8188,
      gpuVramFreeMb: 7900,
    });
    assert.equal(flagValue(built.args, '--fit'), 'off');
    assert.equal(flagValue(built.args, '-ngl'), '999');
    assert.equal(built.args.includes('--cpu-moe'), true);
    assert.equal(flagValue(built.args, '--moe-cache-mib'), String(plan.moeCacheMib));
    assert.equal(flagValue(built.args, '--load-mode'), 'none');
    assert.equal(flagValue(built.args, '--flash-attn'), 'on');
    assert.equal(flagValue(built.args, '--cache-type-k'), 'q8_0');
    assert.equal(flagValue(built.args, '--cache-type-v'), 'q8_0');
    assert.equal(flagValue(built.args, '--batch-size'), '512');
    assert.equal(flagValue(built.args, '--ubatch-size'), '256');
    assert.equal(flagValue(built.args, '--spec-type'), 'draft-mtp');

    // Explicit bmoe mode on 8GB GPU with 19GB model omits --mtp-head-on-devices to prevent OOM
    const bmoeProbe = {
      flags: new Set([
        '--auto',
        '--no-api-key',
        '--host',
        '--port',
        '--ctx-size',
        '-m',
        '--data-dir',
        '--models-dir',
        '--cache-type-k',
        '--cache-type-v',
        '--mtp',
        '--mtp-head',
        '--mtp-head-on-devices',
        '--no-mtp-head-on-devices',
        '--draft',
        '--mtp-p-min',
      ]),
      text: '',
      ok: true,
    };
    const bmoe8gb = buildBmoeArgs({
      modelPath: moe26B.absolutePath,
      specMtpEnabled: true,
      specMtpModelPath: 'C:\\models\\draft_mtp\\mtp-gemma-4-26B-A4B-it.gguf',
      cudaAvailable: true,
      host: '127.0.0.1',
      port: 19401,
      dataDir: 'C:\\rt\\bmoe-data',
      modelsDir: 'C:\\models',
      preset: { ...defaultLlmPreset(), llm_engine: 'bmoe', speculative_mode: 'draft-mtp', specMtpEnabled: true },
      probe: bmoeProbe,
      modelSizeBytes: modelBytes26B,
      gpuVramTotalMb: 8188,
    });
    assert.equal(bmoe8gb.args.includes('--mtp-head-on-devices'), false);
    assert.equal(bmoe8gb.args.includes('--no-mtp-head-on-devices'), true);
  });
});
