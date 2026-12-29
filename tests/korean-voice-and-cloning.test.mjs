import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';

const lib = await import('../dist/lib.mjs');

function makeToneSamples(durationSec, sampleRate, freqHz = 440, amplitude = 0.25) {
  const len = Math.round(durationSec * sampleRate);
  const out = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    out[i] = Math.sin((2 * Math.PI * freqHz * i) / sampleRate) * amplitude;
  }
  return out;
}

function concatFloat32(arrays) {
  const total = arrays.reduce((a, b) => a + b.length, 0);
  const out = new Float32Array(total);
  let offset = 0;
  for (const arr of arrays) {
    out.set(arr, offset);
    offset += arr.length;
  }
  return out;
}

function encodeRawPcmS16(samples) {
  const buf = Buffer.alloc(samples.length * 2);
  for (let i = 0; i < samples.length; i++) {
    const v = Math.max(-1, Math.min(1, samples[i]));
    buf.writeInt16LE(Math.round(v * 32767), i * 2);
  }
  return buf;
}

async function httpReq(port, method, urlPath, { body } = {}) {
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
          const buf = Buffer.concat(chunks);
          let json = null;
          try {
            json = JSON.parse(buf.toString('utf8'));
          } catch {
            /* binary */
          }
          resolve({ status: res.statusCode, headers: res.headers, buf, json });
        });
      }
    );
    req.on('error', reject);
    if (payload) req.write(payload);
    req.end();
  });
}

describe('한국어 음성 정규화·환각 필터링 (koreanSpeechNormalizer)', () => {
  it('지문 제거, <think>/<tool_call>/코드/URL 제거, NFC 정규화 및 지문 단독 폴백을 수행함', () => {
    const nfdKorean = '안녕'.normalize('NFD');
    const input = `<think>내부 추론</think><tool_call>{"name":"search"}</tool_call>${nfdKorean}하세요! (살짝 미소 지으며) *고개를 끄덕인다* 오늘 일정은 https://example.com 참고해 주세요.\n\`\`\`js\nconsole.log(1)\n\`\`\``;
    const chunks = lib.prepareKoreanTtsChunks(input, { readNarration: false });
    assert.equal(chunks.length, 1);
    assert.ok(chunks[0].includes('안녕하세요!'));
    assert.ok(!chunks[0].includes('내부 추론'));
    assert.ok(!chunks[0].includes('search'));
    assert.ok(!chunks[0].includes('미소 지으며'));
    assert.ok(!chunks[0].includes('고개를 끄덕인다'));
    assert.ok(!chunks[0].includes('https://'));
    assert.ok(!chunks[0].includes('console.log'));

    // 전체가 지문뿐인 경우 원문 텍스트 유지 안전 폴백
    const narrationOnly = lib.prepareKoreanTtsChunks('(조용히 창밖을 바라본다)', { readNarration: false });
    assert.equal(narrationOnly.length, 1);
    assert.equal(narrationOnly[0], '조용히 창밖을 바라본다');
  });

  it('Supertonic-3 감정 태그(<laugh>, <sigh>, <breath>) 보존 및 일반 엔진 호흡 치환을 구분함', () => {
    const sample = '정말 반가워요! <laugh> 잠깐만요 <sigh> 이제 시작해요 <breath>';
    const preserved = lib.prepareKoreanTtsChunks(sample, { preserveExpressiveTags: true }).join(' ');
    assert.ok(preserved.includes('<laugh>'));
    assert.ok(preserved.includes('<sigh>'));
    assert.ok(preserved.includes('<breath>'));

    const replaced = lib.prepareKoreanTtsChunks(sample, { preserveExpressiveTags: false }).join(' ');
    assert.ok(!replaced.includes('<laugh>'));
    assert.ok(!replaced.includes('<sigh>'));
    assert.ok(!replaced.includes('<breath>'));
    assert.ok(replaced.includes('정말 반가워요!'));
  });

  it('200자 이상 장문 한국어를 문장 경계 기준으로 200자 이내 청크로 분할함', () => {
    const sentence = '오늘 저녁에는 따뜻한 국물 요리를 먹으면서 하루 동안 있었던 이야기를 천천히 나누어 보려고 해요.';
    const longText = Array.from({ length: 8 }, () => sentence).join(' ');
    const chunks = lib.prepareKoreanTtsChunks(longText, { maxChunkChars: 200 });
    assert.ok(chunks.length >= 2);
    for (const c of chunks) {
      assert.ok(c.length <= 200, `청크 길이가 200자를 초과함: ${c.length}`);
    }
  });

  it('SenseVoice 특수 태그 제거 및 한국어 무음 환각 단독 문구를 필터링함', () => {
    assert.equal(lib.filterKoreanSttHallucinations('<|ko|><|NEUTRAL|><|Speech|>오늘 날씨 어때요?'), '오늘 날씨 어때요?');
    assert.equal(lib.filterKoreanSttHallucinations('MBC 뉴스 이덕영입니다.'), '');
    assert.equal(lib.filterKoreanSttHallucinations('시청해주셔서 감사합니다.'), '');
    assert.equal(lib.filterKoreanSttHallucinations('시청해 주셔서 감사합니다!'), '');
    assert.equal(lib.filterKoreanSttHallucinations('구독과 좋아요 부탁드립니다.'), '');
    assert.equal(lib.filterKoreanSttHallucinations('자막 제공 배달의민족'), '');
    assert.equal(lib.filterKoreanSttHallucinations('진행에 김민수'), '');
    // 실제 대화에 포함된 경우 유지
    assert.equal(
      lib.filterKoreanSttHallucinations('방금 MBC 뉴스에서 나온 소식 정리해 줘.'),
      '방금 MBC 뉴스에서 나온 소식 정리해 줘.'
    );
  });
});

describe('순수 TS WAV/PCM 오디오 컨디셔너 및 보이스 뱅크', () => {
  it('무음 트림 + 앞 60ms / 뒤 180ms 패딩 + -3 dBFS 피크 정규화를 수행함', async () => {
    const sr = 24000;
    const leadSilence = new Float32Array(sr * 1.0); // 1초 무음
    const speech = makeToneSamples(2.0, sr, 440, 0.95); // 클리핑 직전 큰 음성
    const trailSilence = new Float32Array(sr * 1.2); // 1.2초 무음
    const wavIn = lib.encodeWav16BitMono(concatFloat32([leadSilence, speech, trailSilence]), sr);

    const out = await lib.conditionReferenceAudioToWav({ buffer: wavIn, fileName: 'sample.wav' });
    assert.equal(out.sampleRate, 24000);
    // 2.0초 발화 + 앞 60ms + 뒤 180ms ≈ 2.24초 (앞뒤 2.2초 무음이 제거됨)
    assert.ok(out.durationSec >= 2.15 && out.durationSec <= 2.4, `예상 길이 벗어남: ${out.durationSec}`);
    assert.ok(out.trimmedLeadingSec >= 0.9);
    assert.ok(out.trimmedTrailingSec >= 1.1);
    assert.ok(out.peakLinear <= 0.7085, `피크가 -3 dBFS(0.7079) 초과: ${out.peakLinear}`);

    const parsed24k = lib.parseWavBuffer(out.wav44k);
    assert.equal(parsed24k.sampleRate, 24000);
    // 마지막 180ms 패딩 구간이 무음인지 확인
    const tailSamples = Math.round(24000 * 0.17);
    let tailMax = 0;
    for (let i = parsed24k.samples.length - tailSamples; i < parsed24k.samples.length; i++) {
      tailMax = Math.max(tailMax, Math.abs(parsed24k.samples[i]));
    }
    assert.ok(tailMax < 0.005, `끝단 180ms 패딩이 무음이 아님: ${tailMax}`);

    const parsed16k = lib.parseWavBuffer(out.wav16k);
    assert.equal(parsed16k.sampleRate, 16000);
  });

  it('15초 초과 음성을 6~15초 사이 최저 에너지 지점에서 자동 크롭하고 0.8초 미만은 거부함', async () => {
    const sr = 16000;
    const part1 = makeToneSamples(8.0, sr, 300, 0.2);
    const quietDip = new Float32Array(Math.round(sr * 0.4)); // 8.0~8.4초 무음 지점
    const part2 = makeToneSamples(10.0, sr, 350, 0.2);
    const longWav = lib.encodeWav16BitMono(concatFloat32([part1, quietDip, part2]), sr);

    const out = await lib.conditionReferenceAudioToWav({ buffer: longWav, fileName: 'long.wav' });
    assert.ok(out.durationSec <= 15.01, `15초를 초과함: ${out.durationSec}`);
    assert.ok(out.durationSec >= 7.8 && out.durationSec <= 9.2, `최저 에너지 지점(8.2초 부근)에서 분할되지 않음: ${out.durationSec}`);

    const tooShortWav = lib.encodeWav16BitMono(makeToneSamples(0.3, sr, 440, 0.2), sr);
    await assert.rejects(() => lib.conditionReferenceAudioToWav({ buffer: tooShortWav }), /0\.8초/);
  });

  it('헤더 없는 Raw PCM(pcm_24000)을 24 kHz WAV로 래핑하고 다중 WAV를 120ms 갭으로 병합함', async () => {
    const rawPcm = encodeRawPcmS16(makeToneSamples(1.5, 24000, 520, 0.15));
    const conditioned = await lib.conditionReferenceAudioToWav({
      buffer: rawPcm,
      fileName: 'voice_pcm_24000.pcm',
      mimeType: 'audio/pcm',
    });
    assert.equal(conditioned.sampleRate, 24000);
    assert.ok(conditioned.durationSec >= 1.6 && conditioned.durationSec <= 1.9);

    const w1 = lib.encodeWav16BitMono(makeToneSamples(0.5, 44100, 440, 0.2), 44100);
    const w2 = lib.encodeWav16BitMono(makeToneSamples(0.5, 44100, 660, 0.2), 44100);
    const merged = lib.mergeWavBuffersWithSilence([w1, w2], 120, 44100);
    const parsed = lib.parseWavBuffer(merged);
    assert.equal(parsed.sampleRate, 44100);
    const expectedLen = Math.round(44100 * (0.5 + 0.12 + 0.5));
    assert.ok(Math.abs(parsed.samples.length - expectedLen) <= 4);
  });

  it('AudioConfig 새 필드 클램핑 및 압축 경로 이탈 검증이 정확함', () => {
    const cfg = lib.sanitizeAudioConfig({
      sttProvider: 'qwen3_asr_local',
      ttsProvider: 'supertonic3_ko',
      supertonicSteps: 2, // 4~12 클램프
      supertonicSpeakerId: 99, // 0~9 클램프
      zonosPort: 80, // 1024~65535 클램프
      zonosBackend: 'cpu',
      readNarration: false,
    });
    assert.equal(cfg.supertonicSteps, 4);
    assert.equal(cfg.supertonicSpeakerId, 9);
    assert.equal(cfg.zonosPort, 1024);
    assert.equal(cfg.zonosBackend, 'cpu');

    assert.equal(lib.isSafeArchiveEntryPath('sherpa-onnx/bin/sherpa-onnx-offline.exe'), true);
    assert.equal(lib.isSafeArchiveEntryPath('../evil.dll'), false);
    assert.equal(lib.isSafeArchiveEntryPath('C:\\Windows\\System32\\x.dll'), false);
    assert.equal(lib.isSafeArchiveEntryPath('/etc/passwd'), false);
  });
});

describe('신규 /api/audio/* 라우트 및 보이스 뱅크·ElevenLabs Pull 계약', () => {
  let tmpHome;
  let server;
  let port;
  let prevHome;

  before(async () => {
    tmpHome = mkdtempSync(path.join(os.tmpdir(), 'rona-audio-test-'));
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
    await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
    port = server.address().port;
  });

  after(async () => {
    await lib.stopZonosServer();
    if (server) {
      await new Promise((resolve) => server.close(resolve));
    }
    if (prevHome === undefined) delete process.env.RONA_PC_SERVER_HOME;
    else process.env.RONA_PC_SERVER_HOME = prevHome;
    rmSync(tmpHome, { recursive: true, force: true });
  });

  it('상태/카탈로그/설치 상태 라우트가 한국어 추천 목록과 엔진별 상태를 반환함', async () => {
    const statusRes = await httpReq(port, 'GET', '/api/audio/status');
    assert.equal(statusRes.status, 200);
    assert.equal(statusRes.json.ok, true);
    assert.equal(statusRes.json.recommendedStt, 'qwen3_asr_local');
    assert.equal(statusRes.json.recommendedTts, 'voxcpm2_tts');
    assert.equal(statusRes.json.voiceBankCount, 0);
    assert.ok(statusRes.json.engines.stt.qwen3_asr_local);
    assert.ok(statusRes.json.engines.tts.voxcpm2_tts);
    assert.ok(statusRes.json.engines.tts.qwen3_tts_clone);

    const catRes = await httpReq(port, 'GET', '/api/audio/catalog');
    assert.equal(catRes.status, 200);
    const ids = catRes.json.artifacts.map((a) => a.id);
    for (const expectedId of [
      'runtime-audiocpp',
      'runtime-sherpa-onnx',
      'tts-voxcpm2-q8',
      'tts-qwen3-1.7b-base',
      'tts-qwen3-1.7b-voicedesign',
      'tts-qwen3-1.7b-customvoice',
      'stt-qwen3-asr-0.6b',
      'stt-whisper-ko-turbo',
    ]) {
      assert.ok(ids.includes(expectedId), `카탈로그 항목 누락: ${expectedId}`);
    }
    for (const removedId of ['tts-zonos3-mini', 'tts-supertonic3-ko', 'stt-zipformer-ko', 'vad-silero']) {
      assert.ok(!ids.includes(removedId), `제거되어야 할 항목이 남아 있음: ${removedId}`);
    }

    const instStatus = await httpReq(port, 'GET', '/api/audio/install/status');
    assert.equal(instStatus.status, 200);
    assert.equal(instStatus.json.running, false);
  });

  it('보이스 뱅크 CRUD, prompt_text 마침표 보정 및 오디오 스트리밍이 정상 동작함', async () => {
    const sampleWav = lib.encodeWav16BitMono(makeToneSamples(2.0, 24000, 440, 0.25), 24000);
    const imp = await httpReq(port, 'POST', '/api/audio/voices/import', {
      body: {
        name: '세리나 한국어',
        characterId: 'char_serina',
        fileName: 'serina.wav',
        mimeType: 'audio/wav',
        audioBase64: sampleWav.toString('base64'),
        promptText: '안녕하세요, 오늘도 좋은 하루 보내세요',
      },
    });
    assert.equal(imp.status, 200);
    assert.equal(imp.json.ok, true);
    const voiceId = imp.json.voice.id;
    assert.equal(imp.json.voice.promptText, '안녕하세요, 오늘도 좋은 하루 보내세요.');

    const promptTextFilePath = path.join(tmpHome, 'voices', 'prompt_text');
    assert.ok(existsSync(promptTextFilePath));
    const ptContent = readFileSync(promptTextFilePath, 'utf8');
    assert.ok(ptContent.includes(`${voiceId}|안녕하세요, 오늘도 좋은 하루 보내세요.`));

    const listRes = await httpReq(port, 'GET', '/api/audio/voices');
    assert.equal(listRes.status, 200);
    assert.equal(listRes.json.voices.length, 1);

    const audioRes = await httpReq(port, 'GET', `/api/audio/voices/${voiceId}/audio`);
    assert.equal(audioRes.status, 200);
    assert.equal(audioRes.headers['content-type'], 'audio/wav');
    assert.equal(audioRes.buf.toString('ascii', 0, 4), 'RIFF');

    const patchRes = await httpReq(port, 'PATCH', `/api/audio/voices/${voiceId}`, {
      body: { name: '세리나 차분한 톤', promptText: '천천히 이야기해 볼까요?' },
    });
    assert.equal(patchRes.status, 200);
    assert.equal(patchRes.json.voice.name, '세리나 차분한 톤');
    assert.equal(patchRes.json.voice.promptText, '천천히 이야기해 볼까요?');
    assert.ok(readFileSync(promptTextFilePath, 'utf8').includes(`${voiceId}|천천히 이야기해 볼까요?`));

    const delRes = await httpReq(port, 'DELETE', `/api/audio/voices/${voiceId}`);
    assert.equal(delRes.status, 200);
    assert.equal(existsSync(path.join(tmpHome, 'voices', `${voiceId}.wav`)), false);
  });

  it('ElevenLabs history pull이 오디오와 대본을 보이스 뱅크에 영구 저장하고 API 키를 저장하지 않음', async () => {
    const mockWav = lib.encodeWav16BitMono(makeToneSamples(1.8, 22050, 392, 0.22), 22050);
    const mockFetch = async (url, init) => {
      assert.equal(init?.headers?.['xi-api-key'], 'sk_test_secret_key');
      if (String(url).endsWith('/audio')) {
        return new Response(mockWav, { status: 200, headers: { 'Content-Type': 'audio/wav' } });
      }
      return new Response(
        JSON.stringify({ text: '반가워요, 테스트 대사입니다', voice_name: '소라', voice_id: 'el_voice_01' }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      );
    };

    const pulled = await lib.pullElevenLabsToVoiceBank(
      { audio: lib.defaultAudioConfig(), runtime_dir: path.join(tmpHome, 'runtime') },
      { apiKey: 'sk_test_secret_key', historyItemId: 'hist_123', characterId: 'char_sora' },
      mockFetch
    );
    assert.equal(pulled.entry.name, '소라');
    assert.equal(pulled.entry.promptText, '반가워요, 테스트 대사입니다.');
    assert.equal(pulled.entry.elevenLabsHistoryItemId, 'hist_123');
    assert.equal(pulled.entry.source, 'elevenlabs_pull');

    const indexJson = readFileSync(path.join(tmpHome, 'voices', 'index.json'), 'utf8');
    assert.ok(!indexJson.includes('sk_test_secret_key'));
  });
});

describe('ZONOS3-Mini 서버 클로닝 기동 설정 및 단일 보이스 소스 배타 전송', () => {
  it('buildZonosServerConfigPayload, buildZonosServerArgs 및 ensureZonosServerRunning이 task=clon, mode=offline, path 키로 서버를 기동함', async () => {
    const backbonePath = 'C:\\models\\ZONOS3-Mini-GGUF\\backbone-ptq.gguf';
    const voicesDirPath = 'C:\\server-data\\voices';
    const configPath = 'C:\\tmp\\rona-zonos3-server.json';

    const cfgPayload = lib.buildZonosServerConfigPayload({ backbonePath, backend: 'cpu' });
    assert.equal(cfgPayload.models.length, 1);
    const modelCfg = cfgPayload.models[0];
    assert.equal(modelCfg.id, 'zonos3');
    assert.equal(modelCfg.family, 'zonos3');
    assert.equal(modelCfg.path, backbonePath);
    assert.equal('model' in modelCfg, false);
    assert.equal(modelCfg.task, 'clon');
    assert.equal(modelCfg.mode, 'offline');
    assert.equal(modelCfg.backend, 'cpu');
    assert.deepEqual(modelCfg.session_options, {
      'zonos3.voice_cache_slots': 8,
      'zonos3.encoder_backend': 'cpu',
    });

    const args = lib.buildZonosServerArgs({
      backbonePath,
      backend: 'cpu',
      port: 12345,
      voicesDirPath,
      configPath,
    });
    const readFlagValue = (flag) => {
      const idx = args.indexOf(flag);
      assert.ok(idx >= 0 && idx + 1 < args.length, `인자 누락: ${flag}`);
      return args[idx + 1];
    };
    assert.equal(readFlagValue('--task'), 'clon');
    assert.equal(readFlagValue('--mode'), 'offline');
    assert.equal(readFlagValue('--model'), backbonePath);
    assert.equal(readFlagValue('--family'), 'zonos3');
    assert.equal(readFlagValue('--config'), configPath);
    assert.equal(readFlagValue('--voice-dir'), voicesDirPath);

    const tmpVoicesDir = mkdtempSync(path.join(os.tmpdir(), 'rona-zonos-cfg-test-'));
    const healthServer = http.createServer((req, res) => {
      if (req.method === 'GET' && req.url === '/health') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end('{"ok":true}');
        return;
      }
      res.writeHead(404);
      res.end();
    });

    let capturedArgs = null;
    let capturedConfigPath = '';
    let capturedConfigJson = null;

    try {
      await new Promise((resolve) => healthServer.listen(0, '127.0.0.1', resolve));
      const mockPort = healthServer.address().port;

      const baseUrl = await lib.ensureZonosServerRunning({
        serverBinaryPath: 'C:\\runtime\\audiocpp_server.exe',
        backbonePath,
        backend: 'cpu',
        port: mockPort,
        voicesDirPath: tmpVoicesDir,
        spawnImpl: (_bin, spawnArgs) => {
          capturedArgs = spawnArgs;
          const cfgIdx = spawnArgs.indexOf('--config');
          assert.ok(cfgIdx >= 0 && cfgIdx + 1 < spawnArgs.length);
          capturedConfigPath = spawnArgs[cfgIdx + 1];
          capturedConfigJson = JSON.parse(readFileSync(capturedConfigPath, 'utf8'));

          const fakeChild = Object.assign(new EventEmitter(), {
            exitCode: null,
            killed: false,
            kill() {
              if (!this.killed) {
                this.killed = true;
                this.exitCode = 0;
                queueMicrotask(() => this.emit('exit', 0, 'SIGTERM'));
              }
              return true;
            },
          });
          return fakeChild;
        },
      });

      assert.equal(baseUrl, `http://127.0.0.1:${mockPort}`);
      assert.ok(Array.isArray(capturedArgs));
      assert.equal(capturedArgs[capturedArgs.indexOf('--task') + 1], 'clon');
      assert.equal(capturedArgs[capturedArgs.indexOf('--mode') + 1], 'offline');
      assert.equal(capturedArgs[capturedArgs.indexOf('--config') + 1], capturedConfigPath);
      assert.equal(capturedConfigJson.models[0].path, backbonePath);
      assert.equal(capturedConfigJson.models[0].task, 'clon');
      assert.equal(capturedConfigJson.models[0].mode, 'offline');
      assert.equal('model' in capturedConfigJson.models[0], false);

      await lib.stopZonosServer();
      assert.equal(existsSync(capturedConfigPath), false);
    } finally {
      await lib.stopZonosServer();
      await new Promise((resolve) => healthServer.close(resolve));
      rmSync(tmpVoicesDir, { recursive: true, force: true });
    }
  });

  it('buildZonosServerSpeechPayload 및 synthesizeZonosChunkViaServer가 단일 보이스 소스 배타 우선순위와 boolean text_normalization을 지킴', async () => {
    const tmpDir = mkdtempSync(path.join(os.tmpdir(), 'rona-zonos-payload-test-'));
    const embeddingPath = path.join(tmpDir, 'ellie.embedding.npy');
    const voiceRefPath = path.join(tmpDir, 'ellie.wav');
    const missingEmbeddingPath = path.join(tmpDir, 'missing.embedding.npy');
    const missingVoiceRefPath = path.join(tmpDir, 'missing.wav');
    const dummyWav = lib.encodeWav16BitMono(makeToneSamples(0.2, 44100, 340, 0.2), 44100);
    writeFileSync(embeddingPath, Buffer.alloc(192 * 4, 0));
    writeFileSync(voiceRefPath, dummyWav);

    const receivedBodies = [];
    const mockServer = http.createServer((req, res) => {
      if (req.method === 'POST' && req.url === '/v1/audio/speech') {
        const chunks = [];
        req.on('data', (c) => chunks.push(c));
        req.on('end', () => {
          const body = JSON.parse(Buffer.concat(chunks).toString('utf8'));
          const voiceSources = [
            'voice' in body ? 'voice' : null,
            'voice_ref' in body ? 'voice_ref' : null,
            body.options && 'speaker_embedding_file' in body.options ? 'speaker_embedding_file' : null,
          ].filter(Boolean);
          if (voiceSources.length > 1) {
            res.writeHead(400, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({ error: `zonos3: give one voice source (${voiceSources.join(', ')})` }));
            return;
          }
          receivedBodies.push(body);
          res.writeHead(200, { 'Content-Type': 'audio/wav' });
          res.end(dummyWav);
        });
        return;
      }
      res.writeHead(404);
      res.end();
    });

    try {
      await new Promise((resolve) => mockServer.listen(0, '127.0.0.1', resolve));
      const baseUrl = `http://127.0.0.1:${mockServer.address().port}`;

      // 1) embeddingPath 존재 -> options.speaker_embedding_file만 전송
      const p1 = lib.buildZonosServerSpeechPayload({
        chunk: '테스트 문장 1',
        voiceId: 'v_ellie_test',
        voiceRefPath,
        embeddingPath,
        language: 'ko',
        textNormalization: true,
      });
      assert.equal(p1.options.speaker_embedding_file, embeddingPath);
      assert.equal('voice' in p1, false);
      assert.equal('voice_ref' in p1, false);
      assert.equal(typeof p1.options.text_normalization, 'boolean');
      assert.equal(p1.options.text_normalization, true);

      await lib.synthesizeZonosChunkViaServer({
        baseUrl,
        chunk: '테스트 문장 1',
        voiceId: 'v_ellie_test',
        voiceRefPath,
        embeddingPath,
        language: 'ko',
        textNormalization: true,
      });

      // 2) embeddingPath 없음/미존재 + voiceRefPath 존재 -> voice_ref만 전송
      await lib.synthesizeZonosChunkViaServer({
        baseUrl,
        chunk: '테스트 문장 2',
        voiceId: 'v_ellie_test',
        voiceRefPath,
        embeddingPath: missingEmbeddingPath,
        language: 'ko',
        textNormalization: false,
      });

      // 3) 둘 다 미존재 + voiceId만 존재 -> voice만 전송
      await lib.synthesizeZonosChunkViaServer({
        baseUrl,
        chunk: '테스트 문장 3',
        voiceId: 'v_ellie_test',
        voiceRefPath: missingVoiceRefPath,
        embeddingPath: missingEmbeddingPath,
        language: 'ko',
        textNormalization: true,
      });

      assert.equal(receivedBodies.length, 3);

      assert.equal(receivedBodies[0].options.speaker_embedding_file, embeddingPath);
      assert.equal('voice' in receivedBodies[0], false);
      assert.equal('voice_ref' in receivedBodies[0], false);
      assert.strictEqual(receivedBodies[0].options.text_normalization, true);

      assert.equal(receivedBodies[1].voice_ref, voiceRefPath);
      assert.equal('voice' in receivedBodies[1], false);
      assert.equal('speaker_embedding_file' in receivedBodies[1].options, false);
      assert.strictEqual(receivedBodies[1].options.text_normalization, false);

      assert.equal(receivedBodies[2].voice, 'v_ellie_test');
      assert.equal('voice_ref' in receivedBodies[2], false);
      assert.equal('speaker_embedding_file' in receivedBodies[2].options, false);
      assert.strictEqual(receivedBodies[2].options.text_normalization, true);
    } finally {
      await new Promise((resolve) => mockServer.close(resolve));
      rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});
