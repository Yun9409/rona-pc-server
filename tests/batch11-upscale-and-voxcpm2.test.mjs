import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { describe, it } from 'node:test';

const lib = await import('../dist/lib.mjs');

function makeMinimalPng(width, height) {
  const buf = Buffer.alloc(36, 0);
  // PNG signature
  Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]).copy(buf, 0);
  // IHDR length (13) + type ('IHDR')
  buf.writeUInt32BE(13, 8);
  buf.write('IHDR', 12, 'ascii');
  buf.writeUInt32BE(width, 16);
  buf.writeUInt32BE(height, 20);
  buf[24] = 8; // bit depth
  buf[25] = 2; // color type RGB
  return buf;
}

function makeToneWav(sampleRate, durationSec = 0.6, freqHz = 440, amp = 0.25) {
  const len = Math.round(durationSec * sampleRate);
  const samples = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    samples[i] = Math.sin((2 * Math.PI * freqHz * i) / sampleRate) * amp;
  }
  return lib.encodeWav16BitMono(samples, sampleRate);
}

function makeSilentWav(sampleRate, durationSec = 0.6) {
  const len = Math.round(durationSec * sampleRate);
  return lib.encodeWav16BitMono(new Float32Array(len), sampleRate);
}

describe('Batch 11: PC 자동 업스케일 x4 sd-cli 오류 진단/폴백 및 VoxCPM2 한국어 TTS 통합', () => {
  it('1. extractSdCliErrorDetail: ggml_cuda_init 초기화 배너 대신 [ERROR]/[E] 또는 끝 400자를 우선 추출', () => {
    const cudaBanner =
      'ggml_cuda_init: found 1 CUDA devices:\n' +
      '  Device 0: NVIDIA GeForce RTX 4070 Laptop GPU, compute capability 8.9, VMM: yes\n' +
      'load_backend: loaded CUDA backend from C:\\runtime\\sd\\ggml-cuda.dll\n' +
      'load_backend: loaded CPU backend from C:\\runtime\\sd\\ggml-cpu.dll\n' +
      'using CUDA0 backend with 8188 MB VRAM\n';
    assert.ok(cudaBanner.length > 260, '배너가 기존 260자 컷오프보다 길어야 함');

    const withErrorTag = `${cudaBanner}[INFO] loading upscaler\n[ERROR] sd.cpp:2104 - CUDA out of memory allocating tile buffer\n`;
    const extractedErr = lib.extractSdCliErrorDetail(withErrorTag, '');
    assert.ok(extractedErr.includes('CUDA out of memory allocating tile buffer'), `got: ${extractedErr}`);
    assert.ok(!extractedErr.includes('ggml_cuda_init'), '앞부분 초기화 배너를 반환하면 안 됨');

    const withShortETag = `${cudaBanner}[E] ggml_backend_cuda_buffer_type_alloc_buffer: failed to allocate 2176.00 MiB`;
    const extractedShortE = lib.extractSdCliErrorDetail(withShortETag, '');
    assert.ok(extractedShortE.includes('failed to allocate 2176.00 MiB'), `got: ${extractedShortE}`);

    const progressNoise = '\r  |====>| 12/160\r  |========>| 80/160\r';
    const tailText = 'X'.repeat(500) + 'REAL_TAIL_CAUSE_400_MARKER';
    const extractedTail = lib.extractSdCliErrorDetail(cudaBanner, progressNoise + tailText, 400);
    assert.ok(extractedTail.includes('REAL_TAIL_CAUSE_400_MARKER'), `got: ${extractedTail}`);
    assert.ok(extractedTail.length <= 400, `tail length should be <= 400, got ${extractedTail.length}`);
    assert.ok(!extractedTail.includes('|====>|'), '진행률 막대는 제거되어야 함');
  });

  it('2. buildSdCliUpscaleArgs: --help 미지원 플래그 차단 및 --backend cpu 폴백 옵션 분기', () => {
    const limitedFlags = new Set(['-M', '--upscale-model', '-i', '-o']);
    const filtered = lib.buildSdCliUpscaleArgs({
      upscalerModelPath: 'C:\\models\\4x-UltraSharp.pth',
      inputPath: 'C:\\tmp\\in.png',
      outputPath: 'C:\\tmp\\out.png',
      repeats: 1,
      tileSize: 128,
      backend: 'cpu',
      supportedFlags: limitedFlags,
      helpOk: true,
    });
    assert.deepEqual(filtered, [
      '-M',
      'upscale',
      '--upscale-model',
      'C:\\models\\4x-UltraSharp.pth',
      '-i',
      'C:\\tmp\\in.png',
      '-o',
      'C:\\tmp\\out.png',
    ]);

    const fullFlags = new Set([
      '-M',
      '--upscale-model',
      '-i',
      '-o',
      '--upscale-repeats',
      '--upscale-tile-size',
      '--backend',
    ]);
    const fullArgs = lib.buildSdCliUpscaleArgs({
      upscalerModelPath: 'C:\\models\\4x-UltraSharp.pth',
      inputPath: 'C:\\tmp\\in.png',
      outputPath: 'C:\\tmp\\out.png',
      repeats: 2,
      tileSize: 64,
      backend: 'cpu',
      supportedFlags: fullFlags,
      helpOk: true,
    });
    assert.equal(fullArgs[fullArgs.indexOf('--upscale-repeats') + 1], '2');
    assert.equal(fullArgs[fullArgs.indexOf('--upscale-tile-size') + 1], '64');
    assert.equal(fullArgs[fullArgs.indexOf('--backend') + 1], 'cpu');

    assert.equal(lib.isSdCliUpscaleRetryableError('[E] CUDA out of memory', ''), true);
    assert.equal(lib.isSdCliUpscaleRetryableError('tile size exceeded', ''), true);
  });

  it('3. VramManager.upscaleImage: 타일 64 재시도, --backend cpu 안전 폴백 및 실제 오류 끝부분 반환 검증', async () => {
    const tmpDir = mkdtempSync(path.join(os.tmpdir(), 'rona-upscale-b11-'));
    try {
      const upscalerPath = path.join(tmpDir, '4x-UltraSharp.pth');
      writeFileSync(upscalerPath, Buffer.from('stub-upscaler'));
      const mockScript = path.join(tmpDir, 'mock-sd-cli.mjs');
      const stateFile = path.join(tmpDir, 'mode.txt');
      const callsLog = path.join(tmpDir, 'calls.log');

      writeFileSync(
        mockScript,
        `
import { appendFileSync, readFileSync, writeFileSync } from 'node:fs';
const args = process.argv.slice(2);
if (args.includes('--help')) {
  console.log('Usage: sd-cli -M upscale --upscale-model <path> -i <in> -o <out> --upscale-repeats <n> --upscale-tile-size <n> --backend <cpu|cuda>');
  process.exit(0);
}
const mode = readFileSync(${JSON.stringify(stateFile)}, 'utf8').trim();
const tileIdx = args.indexOf('--upscale-tile-size');
const tile = tileIdx >= 0 ? Number(args[tileIdx + 1]) : 256;
const backendIdx = args.indexOf('--backend');
const backend = backendIdx >= 0 ? args[backendIdx + 1] : 'cuda';
const outIdx = args.indexOf('-o');
const outPath = outIdx >= 0 ? args[outIdx + 1] : '';
appendFileSync(${JSON.stringify(callsLog)}, JSON.stringify({ tile, backend }) + '\\n');
const banner = 'ggml_cuda_init: found 1 CUDA devices:\\n  Device 0: RTX 4070 Laptop GPU, VMM: yes\\nload_backend: loaded CUDA backend from C:\\\\runtime\\\\sd\\\\ggml-cuda.dll\\nload_backend: loaded CPU backend from C:\\\\runtime\\\\sd\\\\ggml-cpu.dll\\n' + 'init '.repeat(40) + '\\n';
process.stderr.write(banner);
function writeOutPng() {
  const buf = Buffer.alloc(36, 0);
  Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]).copy(buf, 0);
  buf.writeUInt32BE(13, 8);
  buf.write('IHDR', 12, 'ascii');
  buf.writeUInt32BE(1024, 16);
  buf.writeUInt32BE(1024, 20);
  buf[24] = 8;
  buf[25] = 2;
  writeFileSync(outPath, buf);
}
if (mode === 'tile64_ok') {
  if (tile > 64) {
    process.stderr.write('[ERROR] CUDA out of memory at tile ' + tile + '\\n');
    process.exit(1);
  }
  writeOutPng();
  process.exit(0);
}
if (mode === 'cpu_ok') {
  if (backend !== 'cpu') {
    process.stderr.write('[E] ggml_backend_cuda_alloc failed for tile ' + tile + '\\n');
    process.exit(1);
  }
  writeOutPng();
  process.exit(0);
}
process.stderr.write('[ERROR] fatal_upscale_decode_root_cause_999\\n');
process.exit(1);
`,
        'utf8'
      );

      const cfg = {
        ...lib.defaultConfig(),
        sd_cli_binary_path: process.execPath,
        sd_cli_binary_prefix_args: [mockScript],
      };
      const catalog = {
        scannedAt: new Date().toISOString(),
        models: [
          {
            id: 'upscalers/4x-UltraSharp.pth',
            relativePath: 'upscalers/4x-UltraSharp.pth',
            absolutePath: upscalerPath,
            filename: '4x-UltraSharp.pth',
            name: '4x-UltraSharp.pth',
            displayName: '4x-UltraSharp',
            category: 'upscalers',
            format: 'pth',
            sizeBytes: 16,
            mtimeMs: Date.now(),
          },
        ],
      };
      const runtime = {
        llamaServerPath: '',
        sdServerPath: '',
        sdCliPath: '',
        cudaAvailable: true,
        backend: 'cuda',
        cuda: { source: 'none', version: '', path: '' },
      };
      const mgr = new lib.VramManager({
        getConfig: () => cfg,
        getCatalog: () => catalog,
        getPresets: () => ({ llm: {}, sd: {} }),
        getRuntime: () => runtime,
        getGpu: () => ({
          vendor: 'nvidia',
          name: 'RTX 4070 Laptop GPU',
          vramTotalMb: 8188,
          vramFreeMb: 3200,
          backend: 'cuda',
        }),
        log: () => {},
      });

      const inPngBase64 = makeMinimalPng(256, 256).toString('base64');

      // Case A: initial tile=128 fails on CUDA OOM -> retries with tile=64 and succeeds
      writeFileSync(stateFile, 'tile64_ok', 'utf8');
      writeFileSync(callsLog, '', 'utf8');
      const resTile64 = await mgr.upscaleImage({
        image: inPngBase64,
        upscaler: 'upscalers/4x-UltraSharp.pth',
        upscale_factor: 4,
      });
      assert.equal(resTile64.width, 1024);
      assert.equal(resTile64.height, 1024);
      const callsA = readFileSync(callsLog, 'utf8')
        .trim()
        .split('\n')
        .map((l) => JSON.parse(l));
      assert.deepEqual(callsA, [
        { tile: 128, backend: 'cuda' },
        { tile: 64, backend: 'cuda' },
      ]);

      // Case B: both CUDA tile=128 and tile=64 fail -> falls back to --backend cpu tile=64
      writeFileSync(stateFile, 'cpu_ok', 'utf8');
      writeFileSync(callsLog, '', 'utf8');
      const resCpu = await mgr.upscaleImage({
        image: inPngBase64,
        upscaler: 'upscalers/4x-UltraSharp.pth',
        upscale_factor: 4,
      });
      assert.equal(resCpu.width, 1024);
      const callsB = readFileSync(callsLog, 'utf8')
        .trim()
        .split('\n')
        .map((l) => JSON.parse(l));
      assert.deepEqual(callsB, [
        { tile: 128, backend: 'cuda' },
        { tile: 64, backend: 'cuda' },
        { tile: 64, backend: 'cpu' },
      ]);

      // Case C: all attempts fail -> error surfaces real [ERROR] tail, not leading ggml_cuda_init banner
      writeFileSync(stateFile, 'fail_all', 'utf8');
      await assert.rejects(
        () =>
          mgr.upscaleImage({
            image: inPngBase64,
            upscaler: 'upscalers/4x-UltraSharp.pth',
            upscale_factor: 4,
          }),
        (err) => {
          assert.ok(err.message.includes('fatal_upscale_decode_root_cause_999'), `got: ${err.message}`);
          assert.ok(!err.message.includes('ggml_cuda_init'), `banner leaked: ${err.message}`);
          return true;
        }
      );
    } finally {
      lib.clearProbeCache();
      rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('4. VoxCPM2 아티팩트 최상단 추천 등록, runtime-audiocpp 의존성 자동 포함 및 설정 위생 검증', () => {
    const visibleMain = lib.KOREAN_AUDIO_ARTIFACTS.filter((a) => !a.hiddenInUi && a.category !== 'runtime');
    assert.equal(visibleMain[0].id, 'tts-voxcpm2-q8');
    assert.equal(visibleMain[0].name, 'VoxCPM2 한국어 자연 음성');
    assert.equal(visibleMain[0].sizeHint, '약 3.0 GB');
    assert.equal(visibleMain[0].recommended, true);
    assert.equal(
      visibleMain[0].files[0].url,
      'https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/VoxCPM2-GGUF/voxcpm2-q8_0.gguf'
    );
    // 하위 호환 Qwen3-TTS 3종 유지
    const ids = new Set(lib.KOREAN_AUDIO_ARTIFACTS.map((a) => a.id));
    assert.ok(ids.has('tts-qwen3-1.7b-base'));
    assert.ok(ids.has('tts-qwen3-1.7b-voicedesign'));
    assert.ok(ids.has('tts-qwen3-1.7b-customvoice'));

    assert.equal(lib.sanitizeAudioConfig({ ttsProvider: 'voxcpm2_tts' }).ttsProvider, 'voxcpm2_tts');

    const tmpDir = mkdtempSync(path.join(os.tmpdir(), 'rona-voxcpm2-deps-'));
    try {
      const cfg = { ...lib.defaultConfig(), runtime_dir: path.join(tmpDir, 'runtime') };
      const queue = lib.resolveInstallQueueWithDependencies(cfg, ['tts-voxcpm2-q8']);
      assert.deepEqual(
        queue.map((s) => s.id),
        ['runtime-audiocpp', 'tts-voxcpm2-q8']
      );
    } finally {
      rmSync(tmpDir, { recursive: true, force: true });
    }

    const defaultCfg = lib.defaultConfig();
    const optimalVox = lib.buildOptimalPcAudioConfigForInstalledArtifacts(
      defaultCfg.audio,
      ['tts-voxcpm2-q8'],
      defaultCfg
    );
    assert.equal(optimalVox.ttsProvider, 'voxcpm2_tts');
    const optimalQwen = lib.buildOptimalPcAudioConfigForInstalledArtifacts(
      defaultCfg.audio,
      ['tts-qwen3-1.7b-base'],
      defaultCfg
    );
    assert.equal(optimalQwen.ttsProvider, 'qwen3_tts_clone');
  });

  it('5. VoxCPM2 서버 설정/인자, /v1/audio/speech 옵션, 클로닝 분기, 보이스 디자인 형식, 0.75초 무음 패딩, 48kHz 검증', () => {
    const cfgPayload = lib.buildVoxCpm2ServerConfigPayload({
      modelPath: 'C:\\models\\audio\\VoxCPM2\\voxcpm2-q8_0.gguf',
      backend: 'cuda',
      voicesDirPath: 'C:\\voices',
    });
    assert.equal(cfgPayload.models[0].id, 'voxcpm2');
    assert.equal(cfgPayload.models[0].family, 'voxcpm2');
    assert.equal(cfgPayload.models[0].task, 'clon');
    assert.equal(cfgPayload.models[0].mode, 'offline');
    assert.equal(cfgPayload.models[0].session_options['voxcpm2.mem_saver'], true);
    assert.equal(cfgPayload.models[0].session_options['voxcpm2.prompt_cache_slots'], 0);

    const serverArgs = lib.buildVoxCpm2ServerArgs({
      modelPath: 'C:\\models\\audio\\VoxCPM2\\voxcpm2-q8_0.gguf',
      backend: 'cuda',
      voicesDirPath: 'C:\\voices',
      configPath: 'C:\\tmp\\voxcpm2.json',
      port: 48725,
    });
    assert.equal(serverArgs[serverArgs.indexOf('--family') + 1], 'voxcpm2');
    assert.equal(serverArgs[serverArgs.indexOf('--task') + 1], 'clon');
    assert.equal(serverArgs[serverArgs.indexOf('--mode') + 1], 'offline');

    // 클로닝 - 명확한 전사문 있음 -> ultimate_clone: true + reference_text
    const cloneWithText = lib.buildVoxCpm2SpeechPayload({
      chunk: '안녕하세요, 자연스러운 한국어 음성입니다.',
      voiceRefPath: 'C:\\tmp\\ref_padded.wav',
      referenceText: '안녕하세요 반갑습니다 테스트 문장입니다.',
    });
    assert.equal(cloneWithText.model, 'voxcpm2');
    assert.equal(cloneWithText.voice_ref, 'C:\\tmp\\ref_padded.wav');
    assert.equal(cloneWithText.reference_text, '안녕하세요 반갑습니다 테스트 문장입니다.');
    assert.equal('language' in cloneWithText, false, 'VoxCPM2 C++ 세션은 language를 받으면 오류 발생');
    assert.equal(cloneWithText.options.guidance_scale, 2.0);
    assert.equal(cloneWithText.options.num_inference_steps, 10);
    assert.equal(cloneWithText.options.retry_badcase, true);
    assert.equal(cloneWithText.options.retry_badcase_max_times, 3);
    assert.equal(cloneWithText.options.retry_badcase_ratio_threshold, 6);
    assert.equal(cloneWithText.options.chunk_strategy, 'continuation');
    assert.equal(cloneWithText.options.ultimate_clone, true);
    assert.equal(
      'reference_text' in cloneWithText.options,
      false,
      'options.reference_text는 audio.cpp docs/tts.md 규격에 없으므로 최상위 reference_text만 전송해야 합니다.'
    );

    // referenceTextVerified: false 전달 시 ultimate_clone 비활성화 및 최상위 reference_text 생략
    const cloneUnverified = lib.buildVoxCpm2SpeechPayload({
      chunk: '안녕하세요.',
      voiceRefPath: 'C:\\tmp\\ref_padded.wav',
      referenceText: '충분히 긴 검증되지 않은 전사 문장입니다.',
      referenceTextVerified: false,
    });
    assert.equal(cloneUnverified.options.ultimate_clone, false);
    assert.equal('reference_text' in cloneUnverified, false);
    assert.equal('reference_text' in cloneUnverified.options, false);

    // 클로닝 - 전사문 없음/불확실 -> ultimate_clone: false + reference_text 미전달
    const cloneRefOnly = lib.buildVoxCpm2SpeechPayload({
      chunk: '안녕하세요.',
      voiceRefPath: 'C:\\tmp\\ref_padded.wav',
      referenceText: 'sample.wav',
    });
    assert.equal(cloneRefOnly.options.ultimate_clone, false);
    assert.equal('reference_text' in cloneRefOnly, false);
    assert.equal('reference_text' in cloneRefOnly.options, false);

    // 보이스 디자인 -> "(스타일 묘사)대사 본문" 형식
    assert.equal(
      lib.formatVoxCpm2VoiceDesignText('차분하고 따뜻한 한국어 여성', '오늘 하루도 고생 많으셨어요.'),
      '(차분하고 따뜻한 한국어 여성)오늘 하루도 고생 많으셨어요.'
    );
    const vdesPayload = lib.buildVoxCpm2SpeechPayload({
      chunk: '오늘 하루도 고생 많으셨어요.',
      styleDescription: '차분하고 따뜻한 한국어 여성',
    });
    assert.equal(vdesPayload.input, '(차분하고 따뜻한 한국어 여성)오늘 하루도 고생 많으셨어요.');
    assert.equal('voice_ref' in vdesPayload, false);
    assert.equal('ultimate_clone' in vdesPayload.options, false);
    assert.equal('language' in vdesPayload, false);

    // OpenBMB/VoxCPM #272: 참조 WAV 끝 0.75초 무음 패딩
    const ref24k = makeToneWav(24000, 1.0, 440, 0.3);
    const padded = lib.appendTrailingSilenceToWav(ref24k, 0.75);
    const origParsed = lib.parseWavBuffer(ref24k);
    const paddedParsed = lib.parseWavBuffer(padded);
    assert.equal(paddedParsed.sampleRate, 24000);
    assert.equal(paddedParsed.samples.length, origParsed.samples.length + Math.round(24000 * 0.75));
    // 끝부분이 무음(0)인지 확인
    let tailPeak = 0;
    for (let i = origParsed.samples.length; i < paddedParsed.samples.length; i++) {
      tailPeak = Math.max(tailPeak, Math.abs(paddedParsed.samples[i]));
    }
    assert.equal(tailPeak, 0);

    // 48kHz WAV 헤더·RMS·Peak 검증
    const valid48k = makeToneWav(48000, 0.6, 440, 0.25);
    const okMeta = lib.validateVoxCpm2WavOutput(valid48k, 10);
    assert.equal(okMeta.ok, true);
    assert.equal(okMeta.sampleRate, 48000);
    assert.ok(okMeta.durationSec >= 0.5);

    const wrongRate24k = makeToneWav(24000, 0.6, 440, 0.25);
    const wrongRateRes = lib.validateVoxCpm2WavOutput(wrongRate24k, 10);
    assert.equal(wrongRateRes.ok, false);
    assert.match(wrongRateRes.reason, /48000Hz/);

    const silent48k = makeSilentWav(48000, 0.6);
    const silentRes = lib.validateVoxCpm2WavOutput(silent48k, 10);
    assert.equal(silentRes.ok, false);
    assert.match(silentRes.reason, /무음|소리/);
  });

  it('6. VoxCPM2 비정상 응답(무음 48kHz WAV) 수신 시 상주 프로세스 즉시 종료 복구 검증', async () => {
    const tmpDir = mkdtempSync(path.join(os.tmpdir(), 'rona-voxcpm2-recover-'));
    let requestCount = 0;
    const mockServer = http.createServer((req, res) => {
      if (req.method === 'GET' && req.url === '/health') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end('{"ok":true}');
        return;
      }
      if (req.method === 'POST' && req.url === '/v1/audio/speech') {
        requestCount += 1;
        // Return silent 48kHz WAV to trigger immediate resident restart recovery
        const silentWav = makeSilentWav(48000, 0.5);
        res.writeHead(200, { 'Content-Type': 'audio/wav', 'Content-Length': silentWav.length });
        res.end(silentWav);
        return;
      }
      res.writeHead(404);
      res.end();
    });

    const events = [];
    try {
      await new Promise((r) => mockServer.listen(0, '127.0.0.1', r));
      const port = mockServer.address().port;

      const spawnImpl = () => {
        events.push('spawn');
        const child = Object.assign(new EventEmitter(), {
          exitCode: null,
          killed: false,
          kill() {
            if (!this.killed) {
              this.killed = true;
              this.exitCode = 0;
              events.push('kill');
              queueMicrotask(() => this.emit('exit', 0, 'SIGTERM'));
            }
            return true;
          },
        });
        return child;
      };

      await lib.ensureAudioCppServerRunning({
        serverBinaryPath: 'C:\\runtime\\audiocpp_server.exe',
        family: 'voxcpm2',
        modelId: 'voxcpm2',
        task: 'clon',
        modelPath: 'C:\\models\\voxcpm2-q8_0.gguf',
        backend: 'cpu',
        port,
        voicesDirPath: tmpDir,
        spawnImpl,
      });
      assert.equal(lib.getActiveAudioCppModelId(), 'voxcpm2');

      const silentRes = await fetch(`http://127.0.0.1:${port}/v1/audio/speech`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(
          lib.buildVoxCpm2SpeechPayload({
            chunk: '테스트',
            styleDescription: '차분한 목소리',
          })
        ),
      });
      const buf = Buffer.from(await silentRes.arrayBuffer());
      assert.equal(requestCount, 1);
      const check = lib.validateVoxCpm2WavOutput(buf, 3);
      assert.equal(check.ok, false);
      await lib.stopAudioCppServer();
      assert.deepEqual(events, ['spawn', 'kill']);
      assert.equal(lib.getActiveAudioCppModelId(), null);
    } finally {
      await lib.stopAudioCppServer();
      await new Promise((r) => mockServer.close(r));
      rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('7. VramManager.upscaleImage: blob:/http(s):// 주소 및 손상 Base64 입력 시 sd-cli 미실행 400 차단 검증', async () => {
    const tmpDir = mkdtempSync(path.join(os.tmpdir(), 'rona-upscale-guard-b11b-'));
    try {
      const mockScript = path.join(tmpDir, 'never-run-sd-cli.mjs');
      const callsLog = path.join(tmpDir, 'calls.log');
      writeFileSync(
        mockScript,
        `import { appendFileSync } from 'node:fs'; appendFileSync(${JSON.stringify(callsLog)}, 'EXECUTED\\n'); process.exit(1);\n`,
        'utf8'
      );
      writeFileSync(callsLog, '', 'utf8');

      const cfg = {
        ...lib.defaultConfig(),
        sd_cli_binary_path: process.execPath,
        sd_cli_binary_prefix_args: [mockScript],
      };
      const mgr = new lib.VramManager({
        getConfig: () => cfg,
        getCatalog: () => ({ scannedAt: new Date().toISOString(), models: [] }),
        getPresets: () => ({ llm: {}, sd: {} }),
        getRuntime: () => ({
          llamaServerPath: '',
          sdServerPath: '',
          sdCliPath: '',
          cudaAvailable: true,
          backend: 'cuda',
          cuda: { source: 'none', version: '', path: '' },
        }),
        getGpu: () => ({
          vendor: 'nvidia',
          name: 'RTX 4070 Laptop GPU',
          vramTotalMb: 8188,
          vramFreeMb: 3200,
          backend: 'cuda',
        }),
        log: () => {},
      });

      const invalidInputs = [
        'blob:http://127.0.0.1:48720/a1b2c3d4-0000-0000-0000-000000000000',
        'http://127.0.0.1:48720/image.png',
        'https://example.com/image.png',
        'data:image/png;base64,' + Buffer.from('not-a-valid-image-header-at-all-1234567890').toString('base64'),
        Buffer.from('corrupted-raw-bytes-without-magic-signature').toString('base64'),
      ];

      for (const badImage of invalidInputs) {
        await assert.rejects(
          () => mgr.upscaleImage({ image: badImage, upscale_factor: 2 }),
          (err) => {
            assert.equal(err?.status, 400, `expected HttpError(400) for ${badImage.slice(0, 32)}, got status=${err?.status}`);
            return true;
          }
        );
      }
      assert.equal(
        readFileSync(callsLog, 'utf8').trim(),
        '',
        '잘못된 업스케일 입력 시 sd-cli가 한 번도 실행되면 안 됩니다.'
      );
    } finally {
      lib.clearProbeCache();
      rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('8. runLocalTts: voice_ref 없는 voxcpm2_tts 일반 복제 요청은 기본 음성 폴백 대신 404로 차단되고 Electron 복구 리스너가 등록됨', async () => {
    const tmpDir = mkdtempSync(path.join(os.tmpdir(), 'rona-voxcpm2-404-'));
    try {
      const modelsDir = path.join(tmpDir, 'models', 'audio', 'VoxCPM2');
      const runtimeDir = path.join(tmpDir, 'runtime', 'audiocpp');
      mkdirSync(modelsDir, { recursive: true });
      mkdirSync(runtimeDir, { recursive: true });
      writeFileSync(path.join(modelsDir, 'voxcpm2-q8_0.gguf'), Buffer.alloc(64, 1));
      const exeName = process.platform === 'win32' ? 'audiocpp_server.exe' : 'audiocpp_server';
      writeFileSync(path.join(runtimeDir, exeName), Buffer.alloc(16, 1));

      const cfg = {
        ...lib.defaultConfig(),
        models_dir: path.join(tmpDir, 'models'),
        runtime_dir: path.join(tmpDir, 'runtime'),
        audio: {
          ...lib.defaultConfig().audio,
          ttsProvider: 'voxcpm2_tts',
        },
      };

      const res = await lib.runLocalTts(cfg, {
        text: '안녕하세요 테스트 발화입니다.',
        provider: 'voxcpm2_tts',
      });
      assert.equal(res.ok, false);
      assert.equal(res.statusCode, 404);
      assert.equal(res.provider, 'voxcpm2_tts');

      const electronMainSrc = readFileSync(
        path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')), '../electron/main.ts'),
        'utf8'
      ).replace(/\r\n/g, '\n');
      assert.match(electronMainSrc, /win\.webContents\.on\('render-process-gone'/);
      assert.match(electronMainSrc, /win\.on\('unresponsive'/);
      assert.match(electronMainSrc, /app\.on\('child-process-gone'/);
      assert.match(electronMainSrc, /RENDERER_RECOVERY_MAX_ATTEMPTS/);
    } finally {
      rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});
