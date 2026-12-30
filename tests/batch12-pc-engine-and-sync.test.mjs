import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync, mkdtempSync, readFileSync, rmSync, utimesSync, writeFileSync } from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const repo = path.resolve(here, '..');
const lib = await import(pathToFileURL(path.join(repo, 'dist', 'lib.mjs')).href);

function readSrc(rel) {
  return readFileSync(path.join(repo, rel), 'utf8').replace(/\r\n/g, '\n');
}

const CPU_SAMPLE = {
  model: 'Intel Core Ultra 7 265K',
  logicalCores: 20,
  performanceCores: 8,
  efficiencyCores: 12,
  hybrid: true,
  recommendedThreads: 8,
  recommendedThreadsBatch: 14,
  totalRamMb: 32768,
};

function makeProbe(helpText) {
  return { flags: lib.parseHelpFlags(helpText), text: helpText, ok: true };
}

function httpJson(port, method, reqPath, body) {
  return new Promise((resolve, reject) => {
    const data = body !== undefined ? Buffer.from(JSON.stringify(body), 'utf8') : null;
    const headers = data
      ? { 'Content-Type': 'application/json', 'Content-Length': String(data.length) }
      : {};
    const req = http.request({ host: '127.0.0.1', port, method, path: reqPath, headers }, (res) => {
      const chunks = [];
      res.on('data', (c) => chunks.push(c));
      res.on('end', () => {
        const text = Buffer.concat(chunks).toString('utf8');
        let json = null;
        try {
          json = JSON.parse(text);
        } catch {}
        resolve({ status: res.statusCode, json, text });
      });
    });
    req.on('error', reject);
    if (data) req.write(data);
    req.end();
  });
}

describe('Batch 12 PC Server: VRAM, Embedding, Upscaler, BMoE, VoxCPM2, Sync & VoiceBank Tombstones', () => {
  it('Item 2: 8GB GPU keeps offload_to_cpu=false, vae_tiling=true, 2048 MiB teSafetyMarginMb, and avoids --params-backend *=cpu', () => {
    const preset8gb = lib.recommendedSdPreset(CPU_SAMPLE, {
      backend: 'cuda',
      vramTotalMb: 8192,
      vramFreeMb: 6800,
    });
    assert.equal(preset8gb.offload_to_cpu, false);
    assert.equal(preset8gb.vae_tiling, true);

    const preset4gb = lib.recommendedSdPreset(CPU_SAMPLE, {
      backend: 'cuda',
      vramTotalMb: 4096,
      vramFreeMb: 3400,
    });
    assert.equal(preset4gb.offload_to_cpu, true);

    const modernHelp = '--listen-ip IP\n--listen-port PORT\n--diffusion-model PATH\n--backend EXPR\n--params-backend EXPR';
    const built8gb = lib.buildSdArgs({
      host: '127.0.0.1',
      port: 8188,
      diffusionModelPath: 'C:\\models\\zimage.gguf',
      gpu: { backend: 'cuda', deviceName: 'RTX 4060', computeCap: '8.9', smArch: 'sm_89', vramTotalMb: 8192, vramFreeMb: 6800 },
      textEncoderBytes: 5.0 * 1024 * 1024 * 1024,
      preset: { ...lib.defaultSdPreset(), offload_to_cpu: true, clip_on_cpu: false },
      probe: makeProbe(modernHelp),
      cpu: CPU_SAMPLE,
    });
    assert.equal(built8gb.args.includes('--params-backend'), false);
    // 5120 MiB TE + 2048 MiB margin > 6800 MiB free -> safely switches te=cpu to avoid WDDM spill
    assert.equal(built8gb.args[built8gb.args.indexOf('--backend') + 1], 'te=cpu');

    // Explicit forceOffloadToCpu still honors --params-backend *=cpu when explicitly requested
    const forced = lib.buildSdArgs({
      host: '127.0.0.1',
      port: 8188,
      diffusionModelPath: 'C:\\models\\zimage.gguf',
      gpu: { backend: 'cuda', deviceName: 'RTX 4060', computeCap: '8.9', smArch: 'sm_89', vramTotalMb: 8192, vramFreeMb: 6800 },
      preset: { ...lib.defaultSdPreset(), offload_to_cpu: true },
      forceOffloadToCpu: true,
      probe: makeProbe(modernHelp),
      cpu: CPU_SAMPLE,
    });
    assert.equal(forced.args[forced.args.indexOf('--params-backend') + 1], '*=cpu');
  });

  it('Item 9: embeddingRuntime declares stderrTail before child error listener and splits oversized inputs cleanly', () => {
    const embSrc = readSrc('src/embeddingRuntime.ts');
    const tailIdx = embSrc.indexOf('const stderrTail: string[] = [];');
    const errIdx = embSrc.indexOf("child.on('error'");
    assert.ok(tailIdx > 0 && errIdx > tailIdx, 'stderrTail must be declared before child.on(error)');

    const shortChunks = lib.splitOversizedEmbeddingText('짧은 문장입니다.', 512, 512);
    assert.equal(shortChunks.length, 1);

    const longText = '한국어 장기 기억 임베딩 테스트 문장입니다. '.repeat(80);
    const splitChunks = lib.splitOversizedEmbeddingText(longText, 512, 512);
    assert.ok(splitChunks.length >= 2, 'oversized Korean text should split into multiple safe chunks');
    for (const c of splitChunks) {
      assert.ok(c.length <= 512, 'each split chunk must fit safely under ubatchSize');
    }
  });

  it('Item 10: buildSdCliUpscaleArgs appends --conv-direct on for GPU upscale only when cliHelpProbe confirms support', () => {
    const supported = new Set(['-M', '-i', '-o', '--upscale-repeats', '--upscale-tile-size', '--backend', '--conv-direct']);
    const gpuArgs = lib.buildSdCliUpscaleArgs({
      upscalerModelPath: 'C:\\upscale\\realesrgan.pth',
      inputPath: 'in.png',
      outputPath: 'out.png',
      repeats: 1,
      tileSize: 256,
      useGpu: true,
      supportedFlags: supported,
      helpOk: true,
    });
    const idx = gpuArgs.indexOf('--conv-direct');
    assert.ok(idx >= 0 && gpuArgs[idx + 1] === 'on');

    // CPU fallback must NOT pass --conv-direct
    const cpuArgs = lib.buildSdCliUpscaleArgs({
      upscalerModelPath: 'C:\\upscale\\realesrgan.pth',
      inputPath: 'in.png',
      outputPath: 'out.png',
      repeats: 1,
      tileSize: 256,
      backend: 'cpu',
      supportedFlags: supported,
      helpOk: true,
    });
    assert.equal(cpuArgs.includes('--conv-direct'), false);

    // Unsupported binary without --conv-direct omits flag
    const legacyFlags = new Set(['-M', '-i', '-o', '--upscale-repeats', '--upscale-tile-size']);
    const legacyArgs = lib.buildSdCliUpscaleArgs({
      upscalerModelPath: 'C:\\upscale\\realesrgan.pth',
      inputPath: 'in.png',
      outputPath: 'out.png',
      repeats: 1,
      tileSize: 256,
      useGpu: true,
      supportedFlags: legacyFlags,
      helpOk: true,
    });
    assert.equal(legacyArgs.includes('--conv-direct'), false);
  });

  it('Item 11: sd-server fatal load detector and Vulkan device lost / consecutive HTTP 500 zombie guard', () => {
    assert.ok(lib.findSdServerFatalLoadLine(['[INFO] starting', '[ERROR] failed to load model weights']));
    assert.equal(lib.findSdServerFatalLoadLine(['[INFO] listening on 127.0.0.1:8188']), null);
    assert.equal(lib.isVulkanDeviceLostLogLine('ggml_vulkan: VK_ERROR_DEVICE_LOST during submit'), true);
    assert.equal(lib.isVulkanDeviceLostLogLine('vkQueueSubmit failed: device lost'), true);
    assert.equal(lib.isVulkanDeviceLostLogLine('slot 0 completed normally'), false);
    assert.equal(lib.ZOMBIE_LLM_HTTP500_THRESHOLD, 3);

    const vramSrc = readSrc('src/vramManager.ts');
    assert.equal(vramSrc.includes('waitSdServerReady('), true);
    assert.equal(vramSrc.includes('reportLlmInferenceStatus('), true);
    assert.equal(vramSrc.includes('terminateZombieLlm('), true);
  });

  it('Item 13: buildBmoeArgs caps ctx_size >= 65536 to 32768 on Windows 8~12GB VRAM --auto mode', () => {
    const bmoeProbe = makeProbe('--auto\n--no-auto\n--no-api-key\n--host\n--port\n--ctx-size\n--cache-type-k\n--cache-type-v');
    const win8gb = lib.buildBmoeArgs({
      modelPath: 'C:\\models\\moe.gguf',
      host: '127.0.0.1',
      port: 18080,
      dataDir: 'C:\\data',
      modelsDir: 'C:\\models',
      preset: { ...lib.defaultLlmPreset(), bmoe_auto_plan: true, ctx_size: 65536 },
      probe: bmoeProbe,
      gpuVramTotalMb: 8192,
      platform: 'win32',
    });
    assert.equal(win8gb.args[win8gb.args.indexOf('--ctx-size') + 1], '32768');
    assert.equal(win8gb.preset.ctx_size, 32768);
    assert.ok(win8gb.warnings.some((w) => w.includes('32768') && w.includes('WDDM')));

    const win12gb = lib.buildBmoeArgs({
      modelPath: 'C:\\models\\moe.gguf',
      host: '127.0.0.1',
      port: 18080,
      dataDir: 'C:\\data',
      modelsDir: 'C:\\models',
      preset: { ...lib.defaultLlmPreset(), bmoe_auto_plan: true, ctx_size: 131072 },
      probe: bmoeProbe,
      gpuVramTotalMb: 12288,
      platform: 'win32',
    });
    assert.equal(win12gb.args[win12gb.args.indexOf('--ctx-size') + 1], '32768');

    // 16GB+ VRAM or Linux is NOT capped
    const win16gb = lib.buildBmoeArgs({
      modelPath: 'C:\\models\\moe.gguf',
      host: '127.0.0.1',
      port: 18080,
      dataDir: 'C:\\data',
      modelsDir: 'C:\\models',
      preset: { ...lib.defaultLlmPreset(), bmoe_auto_plan: true, ctx_size: 65536 },
      probe: bmoeProbe,
      gpuVramTotalMb: 16384,
      platform: 'win32',
    });
    assert.equal(win16gb.args[win16gb.args.indexOf('--ctx-size') + 1], '65536');
  });

  it('Item 15: PC VoxCPM2 fast cache toggle defaults OFF, keeps Qwen3 slots at 0, and enables prompt_cache_slots=4 + mem_saver=false on roomy VRAM when ON', () => {
    const defAudio = lib.defaultAudioConfig();
    assert.equal(defAudio.voxcpm2FastCache, false);

    // Qwen3-TTS keeps voice_prompt_cache_slots: 0 untouched
    const qwenCfg = lib.buildQwen3TtsServerConfigPayload({
      modelId: 'qwen3_tts_base',
      modelPath: 'C:\\audio\\qwen3.gguf',
      task: 'clon',
      backend: 'cuda',
    });
    assert.equal(qwenCfg.models[0].session_options['qwen3_tts.voice_prompt_cache_slots'], 0);

    // Default OFF
    const offCfg = lib.buildVoxCpm2ServerConfigPayload({
      modelPath: 'C:\\audio\\voxcpm2.gguf',
      backend: 'cuda',
    });
    assert.equal(offCfg.models[0].session_options['voxcpm2.mem_saver'], true);
    assert.equal(offCfg.models[0].session_options['voxcpm2.prompt_cache_slots'], 0);

    // ON with roomy VRAM (>= 6144 MiB free)
    const onRoomy = lib.buildVoxCpm2ServerConfigPayload({
      modelPath: 'C:\\audio\\voxcpm2.gguf',
      backend: 'cuda',
      fastCache: true,
      vramFreeMb: 7500,
      vramTotalMb: 12288,
    });
    assert.equal(onRoomy.models[0].session_options['voxcpm2.mem_saver'], false);
    assert.equal(onRoomy.models[0].session_options['voxcpm2.prompt_cache_slots'], 4);

    // ON with tight VRAM (< 6144 MiB free) keeps mem_saver=true while allowing prompt_cache_slots=4
    const onTight = lib.buildVoxCpm2CliArgs({
      modelPath: 'C:\\audio\\voxcpm2.gguf',
      backend: 'cuda',
      chunk: '안녕하세요',
      outDir: os.tmpdir(),
      fastCache: true,
      vramFreeMb: 3500,
      vramTotalMb: 8192,
    });
    assert.ok(onTight.includes('voxcpm2.mem_saver=true'));
    assert.ok(onTight.includes('voxcpm2.prompt_cache_slots=4'));
  });

  it('Items 16, 18, 19: SyncStore clamps future clock skew (>60s), persists compact JSON asynchronously with flush, and GCs expired orphan blobs only', async () => {
    const tmpDir = mkdtempSync(path.join(os.tmpdir(), 'rona-batch12-sync-'));
    try {
      const store = new lib.SyncStore(tmpDir);
      const now = Date.now();
      const futureTs = now + 3_600_000; // +1 hour ahead

      const pushFuture = store.push('skewed-device', [
        {
          id: 'char:arona',
          namespace: 'characters',
          updatedAt: futureTs,
          payload: { name: 'Arona', desc: 'from future clock' },
        },
        {
          id: 'char:deleted-future',
          namespace: 'characters',
          deleted: true,
          deletedAt: futureTs,
          updatedAt: futureTs,
          payload: null,
        },
      ]);
      assert.equal(pushFuture.applied, 2);
      const rec = pushFuture.records.find((r) => r.id === 'char:arona');
      const tomb = pushFuture.records.find((r) => r.id === 'char:deleted-future');
      assert.ok(rec.updatedAt <= Date.now() + 1000, 'future updatedAt must be clamped to server time');
      assert.ok(tomb.deletedAt <= Date.now() + 1000, 'future deletedAt must be clamped to server time');

      // Subsequent normal device edit with newer timestamp wins cleanly
      const laterTs = rec.updatedAt + 5000;
      const pushNormal = store.push('normal-device', [
        {
          id: 'char:arona',
          namespace: 'characters',
          updatedAt: laterTs,
          payload: { name: 'Arona', desc: 'real latest' },
        },
      ]);
      assert.equal(pushNormal.applied, 1);

      // Flush async persist and verify compact JSON on disk
      await store.flush();
      const rawDisk = readFileSync(path.join(tmpDir, 'state.json'), 'utf8');
      assert.equal(rawDisk.includes('\n  '), false, 'state.json must be compact JSON');

      // Blob GC: 1 referenced blob, 1 fresh orphan (within grace), 1 expired orphan (past grace)
      const refBuf = Buffer.from('referenced-blob-data');
      const refHash = createHash('sha256').update(refBuf).digest('hex');
      const freshOrphanBuf = Buffer.from('fresh-orphan-data');
      const freshHash = createHash('sha256').update(freshOrphanBuf).digest('hex');
      const oldOrphanBuf = Buffer.from('old-orphan-data');
      const oldHash = createHash('sha256').update(oldOrphanBuf).digest('hex');

      store.writeBlob(refHash, refBuf, 'image/png');
      store.writeBlob(freshHash, freshOrphanBuf, 'image/png');
      store.writeBlob(oldHash, oldOrphanBuf, 'image/png');

      store.push('normal-device', [
        {
          id: 'gal:1',
          namespace: 'galleryMeta',
          updatedAt: laterTs + 100,
          payload: { id: 'gal:1', imageSha256: refHash },
        },
      ]);
      const oldTime = new Date(Date.now() - 48 * 60 * 60 * 1000);
      utimesSync(store.blobPath(oldHash), oldTime, oldTime);

      const gcRes = store.gcOrphanBlobs({ gracePeriodMs: 24 * 60 * 60 * 1000 });
      assert.equal(gcRes.scanned, 3);
      assert.equal(gcRes.removed, 1);
      assert.equal(store.hasBlob(refHash).exists, true);
      assert.equal(store.hasBlob(freshHash).exists, true);
      assert.equal(store.hasBlob(oldHash).exists, false);
      assert.equal(existsSync(`${store.blobPath(oldHash)}.meta.json`), false);

      store.dispose();
    } finally {
      rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('Item 18: config.ts atomicWriteJson uses unique tmp filename and retry guard', () => {
    const cfgSrc = readSrc('src/config.ts');
    assert.match(cfgSrc, /\$\{file\}\.\$\{process\.pid\}\.\$\{Date\.now\(\)\}/);
    assert.match(cfgSrc, /TRANSIENT_FS_LOCK_CODES/);
    assert.match(cfgSrc, /isTransientFsLockError/);
  });

  it('Item 20: VoiceBankStore records server-side deletion tombstones and HTTP /api/audio/voices exposes them + blocks auto-sync resurrection', async () => {
    const tmpHome = mkdtempSync(path.join(os.tmpdir(), 'rona-batch12-vb-'));
    const prevHome = process.env.RONA_PC_SERVER_HOME;
    process.env.RONA_PC_SERVER_HOME = tmpHome;
    let server = null;
    let ctx = null;
    try {
      const store = new lib.VoiceBankStore();
      // Create minimal valid 1-second 24kHz mono 16-bit PCM WAV
      const sampleRate = 24000;
      const samples = new Float32Array(sampleRate);
      for (let i = 0; i < samples.length; i += 1) {
        samples[i] = Math.sin((2 * Math.PI * 440 * i) / sampleRate) * 0.25;
      }
      const wavBuf = lib.encodeWav16BitMono(samples, sampleRate);
      const imported = await store.importVoice({
        id: 'voice_arona_01',
        name: '아로나 테스트',
        audioBuffer: wavBuf,
        fileName: 'arona.wav',
        promptText: '안녕하세요 선생님.',
      });
      assert.equal(imported.entry.id, 'voice_arona_01');

      ctx = await lib.createContext({
        logger: () => {},
        configOverride: {
          host: '127.0.0.1',
          port: 0,
          outputs_dir: path.join(tmpHome, 'outputs'),
          runtime_dir: path.join(tmpHome, 'runtime'),
          auth_enabled: false,
          allow_localhost_without_auth: true,
        },
      });
      server = lib.createHttpServer(ctx);
      await new Promise((r) => server.listen(0, '127.0.0.1', r));
      const port = server.address().port;

      // DELETE records tombstone
      const delRes = await httpJson(port, 'DELETE', '/api/audio/voices/voice_arona_01');
      assert.equal(delRes.status, 200);
      assert.equal(delRes.json.ok, true);
      assert.ok(typeof delRes.json.deletedAt === 'number' && delRes.json.deletedAt > 0);

      // GET /api/audio/voices returns deletedVoices tombstone
      const listRes = await httpJson(port, 'GET', '/api/audio/voices');
      assert.equal(listRes.status, 200);
      assert.equal(listRes.json.voices.length, 0);
      assert.equal(listRes.json.deletedVoices.length, 1);
      assert.equal(listRes.json.deletedVoices[0].id, 'voice_arona_01');

      // Auto-sync re-upload with respectTombstones: true and older updatedAt is blocked
      const blocked = await httpJson(port, 'POST', '/api/audio/voices/import', {
        id: 'voice_arona_01',
        name: '아로나 테스트',
        audioBase64: wavBuf.toString('base64'),
        fileName: 'arona.wav',
        respectTombstones: true,
        updatedAt: delRes.json.deletedAt - 10_000,
      });
      assert.equal(blocked.status, 200);
      assert.equal(blocked.json.ok, false);
      assert.equal(blocked.json.tombstoned, true);
    } finally {
      if (server) await new Promise((r) => server.close(r));
      ctx?.syncStore?.dispose();
      if (prevHome === undefined) delete process.env.RONA_PC_SERVER_HOME;
      else process.env.RONA_PC_SERVER_HOME = prevHome;
      rmSync(tmpHome, { recursive: true, force: true });
    }
  });
});
