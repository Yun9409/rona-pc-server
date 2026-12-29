import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';

const lib = await import('../dist/lib.mjs');

function makeToneWav24k(durationSec = 0.8, freqHz = 440) {
  const sr = 24000;
  const len = Math.round(durationSec * sr);
  const samples = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    samples[i] = Math.sin((2 * Math.PI * freqHz * i) / sr) * 0.25;
  }
  return lib.encodeWav16BitMono(samples, sr);
}

async function httpJson(port, method, urlPath, body) {
  return new Promise((resolve, reject) => {
    const payload = body !== undefined ? Buffer.from(JSON.stringify(body), 'utf8') : null;
    const req = http.request(
      {
        hostname: '127.0.0.1',
        port,
        path: urlPath,
        method,
        headers: payload
          ? { 'Content-Type': 'application/json', 'Content-Length': payload.length }
          : {},
      },
      (res) => {
        const chunks = [];
        res.on('data', (c) => chunks.push(c));
        res.on('end', () => {
          const text = Buffer.concat(chunks).toString('utf8');
          let json = null;
          try {
            json = JSON.parse(text);
          } catch {
            /* ignore */
          }
          resolve({ status: res.statusCode, text, json });
        });
      }
    );
    req.on('error', reject);
    if (payload) req.write(payload);
    req.end();
  });
}

describe('Patch v1.0.75 (Batch 8) Qwen3-TTS 3종 연동 및 PC 모델 목록 3종 정리', () => {
  it('1. SERVER_VERSION 1.0.75 이상 및 레거시 zonos3_clone / supertonic3_ko 설정 자동 마이그레이션', () => {
    const [maj, min, pat] = String(lib.SERVER_VERSION).split('.').map(Number);
    assert.ok(maj > 1 || (maj === 1 && (min > 0 || pat >= 75)), `expected SERVER_VERSION >= 1.0.75, got ${lib.SERVER_VERSION}`);
    assert.equal(lib.defaultAudioConfig().ttsProvider, 'qwen3_tts_clone');
    assert.equal(lib.sanitizeAudioConfig({ ttsProvider: 'zonos3_clone' }).ttsProvider, 'qwen3_tts_clone');
    assert.equal(lib.sanitizeAudioConfig({ ttsProvider: 'supertonic3_ko' }).ttsProvider, 'qwen3_tts_clone');
    assert.equal(lib.sanitizeAudioConfig({ ttsProvider: 'qwen3_tts_clone' }).ttsProvider, 'qwen3_tts_clone');
    assert.equal(lib.sanitizeAudioConfig({ ttsProvider: 'external_clone_api' }).ttsProvider, 'external_clone_api');
    assert.equal(lib.sanitizeAudioConfig({ ttsProvider: 'browser_fallback' }).ttsProvider, 'browser_fallback');
  });

  it('2. KOREAN_AUDIO_ARTIFACTS에 Qwen3-TTS 3종 GGUF URL/경로 반영, 구 4종 제거, 실행 엔진 hiddenInUi 및 메인 3종 필터 검증', () => {
    const byId = new Map(lib.KOREAN_AUDIO_ARTIFACTS.map((a) => [a.id, a]));

    const base = byId.get('tts-qwen3-1.7b-base');
    const vdes = byId.get('tts-qwen3-1.7b-voicedesign');
    const custom = byId.get('tts-qwen3-1.7b-customvoice');
    assert.ok(base && vdes && custom);

    assert.equal(base.name, 'Qwen3-TTS 1.7B 보이스 클로닝');
    assert.equal(base.hiddenInUi, false);
    assert.equal(base.uiScope, 'main');
    assert.equal(
      base.files[0].url,
      'https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-q8_0_v2.gguf'
    );
    assert.ok(base.targetSubpath.replace(/\\/g, '/').endsWith('audio/Qwen3-TTS-1.7B-Base'));
    assert.equal(base.files[0].relativeDest, 'qwen3-tts-12hz-1.7b-base-q8_0_v2.gguf');

    assert.equal(vdes.name, 'Qwen3-TTS 1.7B 보이스 디자인');
    assert.equal(vdes.hiddenInUi, true);
    assert.equal(vdes.uiScope, 'voice_create');
    assert.equal(
      vdes.files[0].url,
      'https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF/qwen3-tts-12hz-1.7b-voicedesign-q8_0.gguf'
    );
    assert.ok(vdes.targetSubpath.replace(/\\/g, '/').endsWith('audio/Qwen3-TTS-1.7B-VoiceDesign'));

    assert.equal(custom.name, 'Qwen3-TTS 1.7B 커스텀 보이스');
    assert.equal(custom.hiddenInUi, true);
    assert.equal(custom.uiScope, 'voice_create');
    assert.equal(
      custom.files[0].url,
      'https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF/qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf'
    );
    assert.ok(custom.targetSubpath.replace(/\\/g, '/').endsWith('audio/Qwen3-TTS-1.7B-CustomVoice'));

    assert.equal(byId.get('runtime-audiocpp')?.hiddenInUi, true);
    assert.equal(byId.get('runtime-sherpa-onnx')?.hiddenInUi, true);
    assert.equal(byId.has('tts-zonos3-mini'), false);
    assert.equal(byId.has('tts-supertonic3-ko'), false);
    assert.equal(byId.has('stt-zipformer-ko'), false);
    assert.equal(byId.has('vad-silero'), false);

    const visibleMain = lib.KOREAN_AUDIO_ARTIFACTS.filter((a) => !a.hiddenInUi && a.category !== 'runtime');
    assert.deepEqual(
      visibleMain.map((a) => a.name),
      [
        'VoxCPM2 한국어 자연 음성',
        'Qwen3-TTS 1.7B 보이스 클로닝',
        'Qwen3-ASR 0.6B 한국어 음성 인식',
        'Whisper Large v3 Turbo',
      ]
    );
  });

  it('3. Qwen3-TTS 3종 설치 큐 해석 시 runtime-audiocpp 미설치 상태면 백그라운드 자동 선행 설치 포함', () => {
    const tmpDir = mkdtempSync(path.join(os.tmpdir(), 'rona-qwen3-deps-'));
    try {
      const cfg = { ...lib.defaultConfig(), runtime_dir: path.join(tmpDir, 'runtime') };
      for (const id of ['tts-qwen3-1.7b-base', 'tts-qwen3-1.7b-voicedesign', 'tts-qwen3-1.7b-customvoice']) {
        const q = lib.resolveInstallQueueWithDependencies(cfg, [id]);
        assert.deepEqual(
          q.map((s) => s.id),
          ['runtime-audiocpp', id]
        );
      }
      // runtime-audiocpp가 이미 존재하면 중복 추가하지 않음
      const audioCppDir = path.join(cfg.runtime_dir, 'audio-cpp');
      mkdirSync(audioCppDir, { recursive: true });
      const exe = process.platform === 'win32' ? '.exe' : '';
      writeFileSync(path.join(audioCppDir, `audiocpp_server${exe}`), Buffer.from('stub'));
      const qInstalled = lib.resolveInstallQueueWithDependencies(cfg, ['tts-qwen3-1.7b-voicedesign']);
      assert.deepEqual(
        qInstalled.map((s) => s.id),
        ['tts-qwen3-1.7b-voicedesign']
      );
    } finally {
      rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('4. Qwen3-TTS 서버/CLI 페이로드, 9종 기본 화자 정규화, 24kHz 속도 보정(0.8x~1.2x) 검증', () => {
    const baseWithText = lib.buildQwen3TtsBaseSpeechPayload({
      chunk: '안녕하세요.',
      voiceRefPath: 'C:\\voices\\a.wav',
      referenceText: '참조 대본입니다.',
      language: 'ko',
    });
    assert.equal(baseWithText.model, 'qwen3_tts_base');
    assert.equal(baseWithText.voice_ref, 'C:\\voices\\a.wav');
    assert.equal(baseWithText.reference_text, '참조 대본입니다.');
    assert.equal(baseWithText.options.reference_text, '참조 대본입니다.');
    assert.equal('x_vector_only_mode' in baseWithText.options, false);
    assert.equal('speed' in baseWithText, false);

    const baseNoText = lib.buildQwen3TtsBaseSpeechPayload({
      chunk: '안녕하세요.',
      voiceRefPath: 'C:\\voices\\a.wav',
      language: 'ko',
    });
    assert.equal(baseNoText.options.x_vector_only_mode, true);

    const vdesPayload = lib.buildQwen3TtsVoiceDesignSpeechPayload({
      chunk: '반가워요.',
      description: '따뜻하고 차분한 한국어 여성',
      language: 'ko',
    });
    assert.equal(vdesPayload.model, 'qwen3_tts_voicedesign');
    assert.equal(vdesPayload.instruct, '따뜻하고 차분한 한국어 여성');
    assert.equal('instructions' in vdesPayload, false);

    const customPayload = lib.buildQwen3TtsCustomVoiceSpeechPayload({
      chunk: '오늘도 힘내세요!',
      speakerApiId: 'sohee',
      instruction: '밝고 다정하게',
      language: 'ko',
    });
    assert.equal(customPayload.model, 'qwen3_tts_customvoice');
    assert.equal(customPayload.options.voice_id, 'sohee');
    assert.equal(customPayload.instruct, '밝고 다정하게');

    const tmpRefDir = mkdtempSync(path.join(os.tmpdir(), 'rona-qwen3-ref-'));
    try {
      const refWav = path.join(tmpRefDir, 'ref.wav');
      writeFileSync(refWav, makeToneWav24k(0.5));
      assert.throws(() =>
        lib.buildQwen3TtsCliArgs({
          variant: 'base',
          modelPath: 'C:\\models\\base.gguf',
          backend: 'cpu',
          chunk: '테스트',
          language: 'ko',
          outDir: 'C:\\tmp\\out',
          referenceText: '참조 문장',
        })
      );
      const cliBaseArgs = lib.buildQwen3TtsCliArgs({
        variant: 'base',
        modelPath: 'C:\\models\\base.gguf',
        backend: 'cpu',
        chunk: '테스트',
        language: 'ko',
        outDir: 'C:\\tmp\\out',
        voiceRefPath: refWav,
        referenceText: '참조 문장',
      });
      assert.equal(cliBaseArgs[cliBaseArgs.indexOf('--family') + 1], 'qwen3_tts');
      assert.equal(cliBaseArgs[cliBaseArgs.indexOf('--model') + 1], 'C:\\models\\base.gguf');
      assert.equal(cliBaseArgs[cliBaseArgs.indexOf('--out-format') + 1], 'pcm16');
      assert.equal(cliBaseArgs[cliBaseArgs.indexOf('--voice-ref') + 1], refWav);
      assert.equal(cliBaseArgs[cliBaseArgs.indexOf('--reference-text') + 1], '참조 문장');
    } finally {
      rmSync(tmpRefDir, { recursive: true, force: true });
    }

    const expectedSpeakers = ['Sohee', 'Serena', 'Vivian', 'Ryan', 'Aiden', 'Ono_Anna', 'Dylan', 'Eric', 'Uncle_Fu'];
    assert.deepEqual(
      lib.QWEN3_CUSTOM_VOICE_SPEAKERS.map((s) => s.id),
      expectedSpeakers
    );
    for (const sp of expectedSpeakers) {
      const resolved = lib.resolveQwen3CustomVoiceSpeaker(sp.toLowerCase());
      assert.ok(resolved, `화자 정규화 실패: ${sp}`);
      assert.equal(resolved.id, sp);
    }

    const wav = makeToneWav24k(1.0);
    const slower = lib.ensure24kMonoWav(lib.timeScaleWavPreservingPitch(wav, 0.8));
    const faster = lib.ensure24kMonoWav(lib.timeScaleWavPreservingPitch(wav, 1.2));
    assert.equal(slower.sampleRate, 24000);
    assert.equal(faster.sampleRate, 24000);
    assert.ok(slower.durationSec > 1.1, `0.8x는 길어져야 함: ${slower.durationSec}`);
    assert.ok(faster.durationSec < 0.9, `1.2x는 짧아져야 함: ${faster.durationSec}`);
  });

  it('5. 다른 Qwen3-TTS 모델로 전환 시 이전 상주 audio.cpp 프로세스를 먼저 종료해 VRAM 겹침 방지', async () => {
    const tmpDir = mkdtempSync(path.join(os.tmpdir(), 'rona-qwen3-switch-'));
    const healthServer = http.createServer((req, res) => {
      if (req.method === 'GET' && req.url === '/health') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end('{"ok":true}');
        return;
      }
      res.writeHead(404);
      res.end();
    });

    const events = [];
    let spawnSeq = 0;

    try {
      await new Promise((r) => healthServer.listen(0, '127.0.0.1', r));
      const mockPort = healthServer.address().port;

      const makeSpawnImpl = () => (_bin, spawnArgs) => {
        const idx = ++spawnSeq;
        const task = spawnArgs[spawnArgs.indexOf('--task') + 1];
        const cfgFile = spawnArgs[spawnArgs.indexOf('--config') + 1];
        const cfgObj = JSON.parse(readFileSync(cfgFile, 'utf8'));
        const modelId = cfgObj.models[0].id;
        events.push(`spawn:${idx}:${modelId}:${task}`);
        const child = Object.assign(new EventEmitter(), {
          exitCode: null,
          killed: false,
          kill() {
            if (!this.killed) {
              this.killed = true;
              this.exitCode = 0;
              events.push(`kill:${idx}:${modelId}`);
              queueMicrotask(() => this.emit('exit', 0, 'SIGTERM'));
            }
            return true;
          },
        });
        return child;
      };

      await lib.ensureAudioCppServerRunning({
        serverBinaryPath: 'C:\\runtime\\audiocpp_server.exe',
        family: 'qwen3_tts',
        modelId: 'qwen3_tts_base',
        task: 'clon',
        modelPath: 'C:\\models\\base.gguf',
        backend: 'cpu',
        port: mockPort,
        voicesDirPath: tmpDir,
        spawnImpl: makeSpawnImpl(),
      });
      assert.equal(lib.getActiveAudioCppModelId(), 'qwen3_tts_base');

      // VoiceDesign 전환 -> 이전 Base 프로세스가 먼저 종료된 뒤 새 프로세스 기동
      await lib.ensureAudioCppServerRunning({
        serverBinaryPath: 'C:\\runtime\\audiocpp_server.exe',
        family: 'qwen3_tts',
        modelId: 'qwen3_tts_voicedesign',
        task: 'vdes',
        modelPath: 'C:\\models\\vdes.gguf',
        backend: 'cpu',
        port: mockPort,
        voicesDirPath: tmpDir,
        spawnImpl: makeSpawnImpl(),
      });
      assert.equal(lib.getActiveAudioCppModelId(), 'qwen3_tts_voicedesign');

      // CustomVoice 전환 -> 이전 VoiceDesign 프로세스가 먼저 종료된 뒤 새 프로세스 기동
      await lib.ensureAudioCppServerRunning({
        serverBinaryPath: 'C:\\runtime\\audiocpp_server.exe',
        family: 'qwen3_tts',
        modelId: 'qwen3_tts_customvoice',
        task: 'tts',
        modelPath: 'C:\\models\\custom.gguf',
        backend: 'cpu',
        port: mockPort,
        voicesDirPath: tmpDir,
        spawnImpl: makeSpawnImpl(),
      });
      assert.equal(lib.getActiveAudioCppModelId(), 'qwen3_tts_customvoice');

      assert.deepEqual(events, [
        'spawn:1:qwen3_tts_base:clon',
        'kill:1:qwen3_tts_base',
        'spawn:2:qwen3_tts_voicedesign:vdes',
        'kill:2:qwen3_tts_voicedesign',
        'spawn:3:qwen3_tts_customvoice:tts',
      ]);
    } finally {
      await lib.stopAudioCppServer();
      await new Promise((r) => healthServer.close(r));
      rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  describe('6. HTTP 라우트 /api/audio/voice-design, /api/audio/custom-voice, /api/audio/tts 커스텀 화자 검증', () => {
    let tmpHome;
    let prevHome;
    let server;
    let port;

    before(async () => {
      tmpHome = mkdtempSync(path.join(os.tmpdir(), 'rona-qwen3-http-'));
      prevHome = process.env.RONA_PC_SERVER_HOME;
      process.env.RONA_PC_SERVER_HOME = tmpHome;

      const ctx = await lib.createContext({
        logger: () => {},
        configOverride: {
          host: '127.0.0.1',
          port: 0,
          auth_enabled: false,
          runtime_dir: path.join(tmpHome, 'runtime'),
          outputs_dir: path.join(tmpHome, 'outputs'),
        },
      });
      server = lib.createHttpServer(ctx);
      await new Promise((r) => server.listen(0, '127.0.0.1', r));
      port = server.address().port;
    });

    after(async () => {
      await lib.stopAudioCppServer();
      if (server) await new Promise((r) => server.close(r));
      if (prevHome === undefined) delete process.env.RONA_PC_SERVER_HOME;
      else process.env.RONA_PC_SERVER_HOME = prevHome;
      rmSync(tmpHome, { recursive: true, force: true });
    });

    it('입력값 및 미설치 가드가 명확한 400 응답을 반환함', async () => {
      const noDesc = await httpJson(port, 'POST', '/api/audio/voice-design', { text: '안녕하세요' });
      assert.equal(noDesc.status, 400);
      assert.equal(noDesc.json.ok, false);

      const noModel = await httpJson(port, 'POST', '/api/audio/voice-design', {
        description: '차분한 여성 목소리',
        text: '안녕하세요 반갑습니다.',
        speed: 1.0,
        language: 'ko',
      });
      assert.equal(noModel.status, 400);
      assert.equal(noModel.json.ok, false);

      const badSpeaker = await httpJson(port, 'POST', '/api/audio/custom-voice', {
        speaker: 'UnknownSpeaker',
        text: '안녕하세요',
      });
      assert.equal(badSpeaker.status, 400);
      assert.equal(badSpeaker.json.ok, false);

      const ttsCustomNoModel = await httpJson(port, 'POST', '/api/audio/tts', {
        text: '안녕하세요',
        customSpeaker: 'Sohee',
        customInstruction: '따뜻하고 친근하게',
      });
      assert.equal(ttsCustomNoModel.status, 400);
      assert.equal(ttsCustomNoModel.json.ok, false);
      assert.equal(existsSync(path.join(tmpHome, 'models', 'audio', 'Qwen3-TTS-1.7B-CustomVoice')), false);
    });
  });
});
