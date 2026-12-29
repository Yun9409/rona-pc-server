import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { describe, it } from 'node:test';
import {
  buildBmoeArgs,
  buildLlamaArgs,
  buildQwen3TtsBaseSpeechPayload,
  buildQwen3TtsCliArgs,
  buildQwen3TtsServerConfigPayload,
  buildSdArgs,
  createContext,
  defaultConfig,
  defaultLlmPreset,
  defaultSdPreset,
  evaluateSdGenerationOntology,
  inspectGgufMoeMetadata,
  isReliableQwen3ReferenceText,
  KOREAN_AUDIO_ARTIFACTS,
  migrateLegacySdVaeOnCpuDefault,
  normalizeQwen3TtsLanguage,
  parseHelpFlags,
  planLlamaMoeGpuCache,
  recommendedSdPreset,
  validateQwen3TtsWavOutput,
} from '../dist/lib.mjs';

function makeProbe(text) {
  return { flags: parseHelpFlags(text), text, ok: true };
}

function makeMinimalPngWithSize(width, height) {
  // Minimal valid PNG signature + IHDR chunk (readImageBufferDimensions inspects IHDR width/height)
  const buf = Buffer.alloc(33);
  Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]).copy(buf, 0);
  buf.writeUInt32BE(13, 8);
  buf.write('IHDR', 12, 'ascii');
  buf.writeUInt32BE(width, 16);
  buf.writeUInt32BE(height, 20);
  buf[24] = 8; // bit depth
  buf[25] = 2; // RGB
  return buf;
}

function makePcm16Wav24k(durationSec, amplitude = 0.2) {
  const sr = 24000;
  const n = Math.max(1, Math.round(sr * durationSec));
  const dataBytes = n * 2;
  const buf = Buffer.alloc(44 + dataBytes);
  buf.write('RIFF', 0, 'ascii');
  buf.writeUInt32LE(36 + dataBytes, 4);
  buf.write('WAVE', 8, 'ascii');
  buf.write('fmt ', 12, 'ascii');
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(sr, 24);
  buf.writeUInt32LE(sr * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36, 'ascii');
  buf.writeUInt32LE(dataBytes, 40);
  for (let i = 0; i < n; i += 1) {
    const v = Math.sin((2 * Math.PI * 330 * i) / sr) * amplitude;
    buf.writeInt16LE(Math.round(Math.max(-1, Math.min(1, v)) * 32767), 44 + i * 2);
  }
  return buf;
}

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

describe('Batch 10-C PC Image Gen, 4x Upscale, Qwen3-TTS & LLM/BMoE Guards', () => {
  const cpu = {
    model: 'Test CPU',
    logicalCores: 16,
    performanceCores: 8,
    efficiencyCores: 8,
    hybrid: true,
    recommendedThreads: 8,
    recommendedThreadsBatch: 12,
    totalRamMb: 32768,
  };

  it('1) 8GB GPU keeps vae_on_cpu=false, prioritizes GPU clip_on_cpu when DGL free VRAM fits, and strips --vae-tiling on video', () => {
    const sd8gb = recommendedSdPreset(cpu, { backend: 'cuda', vramTotalMb: 8192, vramFreeMb: 7100 });
    assert.equal(sd8gb.vae_on_cpu, false);
    assert.equal(sd8gb.clip_on_cpu, false);

    const sd8gbTeFits = recommendedSdPreset(
      cpu,
      { backend: 'cuda', vramTotalMb: 8192, vramFreeMb: 7000 },
      { estimatedTextEncoderBytes: 4.5 * 1024 * 1024 * 1024 }
    );
    assert.equal(sd8gbTeFits.vae_on_cpu, false);
    assert.equal(sd8gbTeFits.clip_on_cpu, false);

    const sd8gbTeTight = recommendedSdPreset(
      cpu,
      { backend: 'cuda', vramTotalMb: 8192, vramFreeMb: 4800 },
      { estimatedTextEncoderBytes: 4.6 * 1024 * 1024 * 1024 }
    );
    assert.equal(sd8gbTeTight.vae_on_cpu, false);
    assert.equal(sd8gbTeTight.clip_on_cpu, true);

    // Startup migration resets stale vae_on_cpu: true on >= 6500 MB GPUs
    const mig = migrateLegacySdVaeOnCpuDefault(
      defaultConfig(),
      {
        llm_default: defaultLlmPreset(),
        sd_default: { ...defaultSdPreset(), vae_on_cpu: true },
        llm: {},
        sd: { m1: { ...defaultSdPreset(), vae_on_cpu: true } },
      },
      { backend: 'cuda', vramTotalMb: 8192 }
    );
    assert.equal(mig.migrated, true);
    assert.equal(mig.presets.sd_default.vae_on_cpu, false);
    assert.equal(mig.presets.sd.m1.vae_on_cpu, false);

    // Ontology matcher never recommends vae_on_cpu: true on 8GB GPU
    const onto = evaluateSdGenerationOntology({
      model: {
        id: 'flux',
        filename: 'flux-dev.gguf',
        displayName: 'flux-dev',
        category: 'diffusion_models',
        relativePath: 'flux-dev.gguf',
        sizeBytes: 9.7 * 1024 * 1024 * 1024,
        modifiedAt: 0,
        absolutePath: 'C:\\models\\flux-dev.gguf',
        rootPath: 'C:\\models',
      },
      t5xxl: {
        id: 'te1',
        filename: 't5xxl_q4_k.gguf',
        displayName: 't5xxl_q4_k',
        category: 'text_encoders',
        relativePath: 't5xxl_q4_k.gguf',
        sizeBytes: 4.7 * 1024 * 1024 * 1024,
      },
      gpu: { backend: 'cuda', deviceName: 'RTX 4060', vramTotalMb: 8192, vramFreeMb: 7100 },
      sdPreset: { vae_tiling: false, clip_on_cpu: false, vae_on_cpu: true },
    });
    assert.equal(onto.recommendedSdPreset?.vae_on_cpu, false);
    assert.equal(onto.recommendedSdPreset?.clip_on_cpu, false);

    // buildSdArgs strips unintended --vae-on-cpu on 8GB GPU and strips --vae-tiling for video (#1284)
    const sdProbe = makeProbe(
      '--listen-ip IP\n--listen-port PORT\n--diffusion-model P\n--vae-on-cpu\n--clip-on-cpu\n--vae-tiling\n--vae-tile-size S\n--vae-tile-overlap F\n--attn-type T'
    );
    const imgBuilt = buildSdArgs({
      host: '127.0.0.1',
      port: 8188,
      diffusionModelPath: 'C:\\m\\dit.gguf',
      gpu: { backend: 'cuda', deviceName: 'RTX 4060', computeCap: '8.9', smArch: 'sm_89', vramTotalMb: 8192, vramFreeMb: 7000 },
      textEncoderBytes: 4.2 * 1024 * 1024 * 1024,
      preset: { ...defaultSdPreset(), vae_on_cpu: true, clip_on_cpu: true, vae_tiling: true },
      probe: sdProbe,
    });
    assert.equal(imgBuilt.args.includes('--vae-on-cpu'), false);
    assert.equal(imgBuilt.args.includes('--clip-on-cpu'), false);

    const vidBuilt = buildSdArgs({
      host: '127.0.0.1',
      port: 8188,
      diffusionModelPath: 'C:\\m\\wan22.gguf',
      gpu: { backend: 'cuda', deviceName: 'RTX 4060', computeCap: '8.9', smArch: 'sm_89', vramTotalMb: 8192, vramFreeMb: 7000 },
      isVideo: true,
      preset: { ...defaultSdPreset(), vae_tiling: true, extra_args: '--vae-tiling' },
      probe: sdProbe,
    });
    assert.equal(vidBuilt.args.includes('--vae-tiling'), false);
    assert.ok(vidBuilt.warnings.some((w) => w.includes('1284')));
  });

  it('2) VramManager.upscaleImage runs sd-cli -M upscale and verifies real 3072x4096 4x output, rejecting 1x fallback', async () => {
    const tmpRoot = mkdtempSync(path.join(os.tmpdir(), 'rona-b10c-up-'));
    const prevHome = process.env.RONA_PC_SERVER_HOME;
    process.env.RONA_PC_SERVER_HOME = tmpRoot;
    try {
      const modelsDir = path.join(tmpRoot, 'models');
      const upscalersDir = path.join(modelsDir, 'upscale_models');
      mkdirSync(upscalersDir, { recursive: true });
      const upscalerFile = path.join(upscalersDir, 'RealESRGAN_x4plus.pth');
      writeFileSync(upscalerFile, Buffer.alloc(64));

      const mockCliScript = path.join(tmpRoot, 'mock-sd-cli.mjs');
      const cliArgsLog = path.join(tmpRoot, 'cli-args.json');
      writeFileSync(
        mockCliScript,
        `import { readFileSync, writeFileSync } from 'node:fs';
const argv = process.argv.slice(2);
writeFileSync(${JSON.stringify(cliArgsLog)}, JSON.stringify(argv));
const outIdx = argv.indexOf('-o');
const inIdx = argv.indexOf('-i');
const inBuf = readFileSync(argv[inIdx + 1]);
const inW = inBuf.readUInt32BE(16);
const inH = inBuf.readUInt32BE(20);
const scale = process.env.MOCK_UPSCALE_FAIL_1X === '1' ? 1 : 4;
const outBuf = Buffer.alloc(33);
Buffer.from([0x89,0x50,0x4e,0x47,0x0d,0x0a,0x1a,0x0a]).copy(outBuf, 0);
outBuf.writeUInt32BE(13, 8);
outBuf.write('IHDR', 12, 'ascii');
outBuf.writeUInt32BE(inW * scale, 16);
outBuf.writeUInt32BE(inH * scale, 20);
outBuf[24] = 8;
outBuf[25] = 2;
writeFileSync(argv[outIdx + 1], outBuf);
`,
        'utf8'
      );

      const ctx = await createContext({
        logger: () => {},
        configOverride: {
          upscaler_dirs: [upscalersDir],
          sd_cli_binary_path: process.execPath,
          sd_cli_binary_prefix_args: [mockCliScript],
        },
      });
      const inputPng = makeMinimalPngWithSize(768, 1024);
      const res = await ctx.manager.upscaleImage({
        image: `data:image/png;base64,${inputPng.toString('base64')}`,
        upscaler_model: 'RealESRGAN_x4plus.pth',
        upscale_factor: 4,
      });
      assert.equal(res.ok, true);
      assert.equal(res.width, 3072);
      assert.equal(res.height, 4096);
      const loggedArgs = JSON.parse(readFileSync(cliArgsLog, 'utf8'));
      assert.ok(loggedArgs.includes('-M') && loggedArgs[loggedArgs.indexOf('-M') + 1] === 'upscale');
      assert.ok(loggedArgs.includes('--upscale-model'));

      // Un-upscaled 1x output MUST throw 502 instead of silently succeeding
      process.env.MOCK_UPSCALE_FAIL_1X = '1';
      await assert.rejects(
        () =>
          ctx.manager.upscaleImage({
            image: `data:image/png;base64,${inputPng.toString('base64')}`,
            upscaler_model: 'RealESRGAN_x4plus.pth',
            upscale_factor: 4,
          }),
        /해상도/
      );
      delete process.env.MOCK_UPSCALE_FAIL_1X;
      await ctx.manager.unloadAll();
    } finally {
      delete process.env.MOCK_UPSCALE_FAIL_1X;
      if (prevHome === undefined) delete process.env.RONA_PC_SERVER_HOME;
      else process.env.RONA_PC_SERVER_HOME = prevHome;
      rmSync(tmpRoot, { recursive: true, force: true });
    }
  });

  it('3) Qwen3-TTS: x_vector_only_mode + incremental conditioning, Korean language normalization, isolated server config, WAV check, portable binary', () => {
    assert.equal(normalizeQwen3TtsLanguage('ko'), 'korean');
    assert.equal(normalizeQwen3TtsLanguage('ko-KR'), 'korean');
    assert.equal(normalizeQwen3TtsLanguage('한국어'), 'korean');
    assert.equal(isReliableQwen3ReferenceText(''), false);
    assert.equal(isReliableQwen3ReferenceText('샘플'), false);
    assert.equal(isReliableQwen3ReferenceText('ref.wav'), false);
    assert.equal(isReliableQwen3ReferenceText('안녕하세요 반갑습니다.'), true);

    const payloadNoRef = buildQwen3TtsBaseSpeechPayload({
      chunk: '테스트 문장입니다.',
      voiceRefPath: 'C:\\voices\\ref.wav',
      referenceText: '테스트',
      language: 'ko',
    });
    assert.equal(payloadNoRef.language, 'korean');
    assert.equal(payloadNoRef.options.x_vector_only_mode, true);
    assert.equal(payloadNoRef.options.text_conditioning_mode, 'incremental');
    assert.equal('reference_text' in payloadNoRef, false);

    const srvCfg = buildQwen3TtsServerConfigPayload({
      modelId: 'qwen3_tts_base',
      modelPath: 'C:\\m\\qwen3.gguf',
      task: 'clon',
      backend: 'cpu',
    });
    assert.equal(srvCfg.models[0].session_options['qwen3_tts.voice_prompt_cache_slots'], 0);
    assert.equal(srvCfg.models[0].session_options['qwen3_tts.mem_saver'], true);

    const tmpRef = mkdtempSync(path.join(os.tmpdir(), 'rona-qwen-cli-'));
    try {
      const refWav = path.join(tmpRef, 'ref.wav');
      writeFileSync(refWav, makePcm16Wav24k(0.5, 0.25));
      const cliArgs = buildQwen3TtsCliArgs({
        variant: 'base',
        modelPath: 'C:\\m\\base.gguf',
        backend: 'cpu',
        chunk: '안녕하세요.',
        language: 'ko-KR',
        outDir: tmpRef,
        voiceRefPath: refWav,
        referenceText: '',
      });
      assert.equal(cliArgs[cliArgs.indexOf('--language') + 1], 'korean');
      assert.ok(cliArgs.includes('x_vector_only_mode=true'));
      assert.ok(cliArgs.includes('text_conditioning_mode=incremental'));
    } finally {
      rmSync(tmpRef, { recursive: true, force: true });
    }

    assert.equal(validateQwen3TtsWavOutput(makePcm16Wav24k(0.5, 0.0001), 10).ok, false);
    assert.equal(validateQwen3TtsWavOutput(makePcm16Wav24k(0.6, 0.2), 10).ok, true);

    const audioCppArtifact = KOREAN_AUDIO_ARTIFACTS.find((a) => a.id === 'runtime-audiocpp');
    assert.ok(audioCppArtifact?.archiveUrl?.includes('portable.zip'));
  });

  it('4) Llama & BigMoeOnEdge guards: drafter lowVramGuard, Hexagon filter, cpu-only no redundant prefill-device, MTP metadata guard, qwen3.6 SWA, multi-GPU --ts skip', () => {
    const bmoeProbe = makeProbe(
      '--auto\n--no-auto\n--no-api-key\n--host H\n--port P\n--ctx-size N\n-m F\n--data-dir D\n--models-dir D\n--devices D\n--prefill-device D\n--mtp\n--drafter\n--drafter-file F\n--[no-]drafter-on-devices\n--draft N\n--mtp-p-min P'
    );

    // 8GB GPU + large MoE model with draft-model must apply lowVramGuard
    const bmoeDraft8gb = buildBmoeArgs({
      modelPath: 'C:\\m\\big-moe-30b.gguf',
      draftModelPath: 'C:\\m\\draft-0.5b.gguf',
      cudaAvailable: true,
      host: '127.0.0.1',
      port: 8081,
      dataDir: 'C:\\data',
      modelsDir: 'C:\\m',
      modelSizeBytes: 18 * 1024 * 1024 * 1024,
      gpuVramTotalMb: 8192,
      gpuVramFreeMb: 4200,
      preset: {
        ...defaultLlmPreset(),
        speculative_mode: 'draft-model',
        extra_args: '--hexagon --device htp0',
      },
      probe: bmoeProbe,
    });
    assert.equal(bmoeDraft8gb.args.includes('--drafter-on-devices'), false);
    assert.equal(bmoeDraft8gb.args.includes('--no-drafter-on-devices'), true);
    assert.equal(bmoeDraft8gb.args.includes('--hexagon'), false);
    assert.equal(bmoeDraft8gb.args.includes('htp0'), false);
    assert.ok(bmoeDraft8gb.warnings.some((w) => w.includes('Hexagon')));

    // n_gpu_layers === 0 passes --devices cpu without redundant --prefill-device cpu
    const bmoeCpuOnly = buildBmoeArgs({
      modelPath: 'C:\\m\\moe.gguf',
      host: '127.0.0.1',
      port: 8081,
      dataDir: 'C:\\data',
      modelsDir: 'C:\\m',
      preset: { ...defaultLlmPreset(), n_gpu_layers: 0, bmoe_prefill_device: 'cpu' },
      probe: bmoeProbe,
    });
    assert.ok(bmoeCpuOnly.args.includes('--devices'));
    assert.equal(bmoeCpuOnly.args.includes('--prefill-device'), false);

    // MTP head tensor missing in metadata -> --mtp not activated
    const bmoeNoMtp = buildBmoeArgs({
      modelPath: 'C:\\m\\moe-no-mtp.gguf',
      specMtpEnabled: true,
      modelHasMtpHead: false,
      host: '127.0.0.1',
      port: 8081,
      dataDir: 'C:\\data',
      modelsDir: 'C:\\m',
      preset: { ...defaultLlmPreset(), specMtpEnabled: true },
      probe: bmoeProbe,
    });
    assert.equal(bmoeNoMtp.args.includes('--mtp'), false);

    const llamaProbe = makeProbe(
      '-m F\n--host H\n--port P\n--no-webui\n--fit M\n--fit-ctx N\n-ngl N\n--cpu-moe\n--moe-cache-mib N\n--kv-offload\n--load-mode M\n--split-mode M\n--main-gpu N\n--flash-attn [on|off|auto]\n--cache-type-k T\n--cache-type-v T\n--ctx-size N\n--batch-size N\n--ubatch-size N\n--parallel N\n--jinja\n--cache-reuse N\n--spec-type mtp\n--spec-draft-n-max N\n--spec-draft-p-min P\n--ts SPLIT'
    );
    const llamaNoMtp = buildLlamaArgs({
      modelPath: 'C:\\m\\qwen3.6-27b.gguf',
      specMtpEnabled: true,
      modelHasMtpHead: false,
      host: '127.0.0.1',
      port: 8080,
      preset: { ...defaultLlmPreset(), specMtpEnabled: true },
      probe: llamaProbe,
    });
    assert.equal(llamaNoMtp.args.includes('--spec-type'), false);
    // qwen3.6 is treated as SWA/hybrid -> no --cache-reuse
    assert.equal(llamaNoMtp.args.includes('--cache-reuse'), false);

    // Multi-GPU --ts skips automatic single-value --moe-cache-mib
    const multiGpuPlan = planLlamaMoeGpuCache({
      preset: { ...defaultLlmPreset(), extra_args: '--ts 50,50' },
      probe: llamaProbe,
      isMoeModel: true,
      modelSizeBytes: 18 * 1024 * 1024 * 1024,
      gpuVramTotalMb: 8192,
      gpuVramFreeMb: 7200,
    });
    assert.equal(multiGpuPlan.enabled, false);

    // GGUF metadata inspection detects hasMtpHead from nextn_predict_layers
    const tmpGgufDir = mkdtempSync(path.join(os.tmpdir(), 'rona-gguf-mtp-'));
    try {
      const noMtpFile = path.join(tmpGgufDir, 'plain.gguf');
      writeFileSync(
        noMtpFile,
        makeSyntheticGguf([
          { key: 'general.architecture', type: 'string', value: 'qwen3moe' },
          { key: 'qwen3moe.expert_count', type: 'u32', value: 128 },
          { key: 'qwen3moe.block_count', type: 'u32', value: 48 },
        ])
      );
      const withMtpFile = path.join(tmpGgufDir, 'with-mtp.gguf');
      writeFileSync(
        withMtpFile,
        makeSyntheticGguf([
          { key: 'general.architecture', type: 'string', value: 'qwen3moe' },
          { key: 'qwen3moe.expert_count', type: 'u32', value: 128 },
          { key: 'qwen3moe.block_count', type: 'u32', value: 48 },
          { key: 'qwen3moe.nextn_predict_layers', type: 'u32', value: 1 },
        ])
      );
      assert.equal(inspectGgufMoeMetadata(noMtpFile).hasMtpHead, false);
      assert.equal(inspectGgufMoeMetadata(withMtpFile).hasMtpHead, true);
    } finally {
      rmSync(tmpGgufDir, { recursive: true, force: true });
    }
  });
});
