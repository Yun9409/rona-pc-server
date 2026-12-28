import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const repo = path.resolve(here, '..');
const home = mkdtempSync(path.join(os.tmpdir(), 'rona-patch66-test-'));
const prevHome = process.env.RONA_PC_SERVER_HOME;
process.env.RONA_PC_SERVER_HOME = home;

const lib = await import(pathToFileURL(path.join(repo, 'dist', 'lib.mjs')).href);

function postJson(port, reqPath, body, token) {
  return new Promise((resolve, reject) => {
    const data = Buffer.from(JSON.stringify(body), 'utf8');
    const r = http.request(
      {
        host: '127.0.0.1',
        port,
        method: 'POST',
        path: reqPath,
        headers: {
          'Content-Type': 'application/json',
          'Content-Length': String(data.length),
          Authorization: `Bearer ${token}`,
        },
      },
      (res) => {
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
      }
    );
    r.on('error', reject);
    r.write(data);
    r.end();
  });
}

let ctx;
let server;
let port;
const TOKEN = 'patch66-secret-token';

before(async () => {
  ctx = await lib.createContext({
    logger: () => {},
    configOverride: {
      host: '127.0.0.1',
      port: 0,
      outputs_dir: path.join(home, 'outputs'),
      runtime_dir: path.join(home, 'runtime'),
      auth_enabled: true,
      allow_localhost_without_auth: false,
      auth_token: TOKEN,
    },
  });
  server = lib.createHttpServer(ctx);
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  port = server.address().port;
});

after(async () => {
  await new Promise((r) => server.close(r));
  if (prevHome === undefined) delete process.env.RONA_PC_SERVER_HOME;
  else process.env.RONA_PC_SERVER_HOME = prevHome;
  rmSync(home, { recursive: true, force: true });
});

describe('rona-pc-server v1.0.66 QA defect regressions', () => {
  it('Task 2: unregistered voiceId without referenceAudioBase64 returns 404 JSON instead of synthesizing default voice', async () => {
    const direct = await lib.runLocalTts(ctx.config, {
      text: '안녕하세요 테스트입니다.',
      provider: 'zonos3_clone',
      voiceId: 'nonexistent-voice-id-999',
    });
    assert.equal(direct.ok, false);
    assert.equal(direct.statusCode, 404);
    assert.match(String(direct.message || ''), /선택한 음성 레퍼런스를 PC 서버에서 찾을 수 없습니다/);

    const httpRes = await postJson(
      port,
      '/api/audio/tts',
      {
        text: '안녕하세요 테스트입니다.',
        provider: 'zonos3_clone',
        voiceId: 'nonexistent-voice-id-999',
      },
      TOKEN
    );
    assert.equal(httpRes.status, 404);
    assert.equal(httpRes.json?.ok, false);
    assert.match(String(httpRes.json?.message || ''), /선택한 음성 레퍼런스를 PC 서버에서 찾을 수 없습니다/);
  });

  it('Task 3: LWW sync preserves custom Hypa presets against unmodified default placeholders in both orders', () => {
    const defaultPayload = {
      kind: 'hypaPreset',
      data: {
        id: 'hypa-balanced',
        name: '균형 요약',
        summaryPrompt:
          '대화의 핵심 사건, 인물 간 감정·관계 변화, 약속, 중요한 사실만 간결하고 정확하게 한국어로 요약하세요.',
        summaryIntervalTurns: 6,
        maxInjectTokens: 1200,
      },
    };
    const customPayload = {
      kind: 'hypaPreset',
      data: {
        id: 'hypa-balanced',
        name: '내 장편 RPG 요약',
        summaryPrompt: '등장인물 호감도, 소지품, 퀘스트 진행도를 JSON 항목으로 요약하세요.',
        summaryIntervalTurns: 4,
        maxInjectTokens: 2400,
      },
    };

    assert.equal(
      lib.isUnmodifiedDefaultPlaceholderRecord('ltm', 'hypa-preset:hypa-balanced', defaultPayload),
      true
    );
    assert.equal(
      lib.isUnmodifiedDefaultPlaceholderRecord('ltm', 'hypa-preset:hypa-balanced', customPayload),
      false
    );

    const store = new lib.SyncStore(path.join(home, 'sync-hypa-test'));

    // Order A: Receiver pushes unmodified default FIRST with a NEWER timestamp, then sender pushes custom with an OLDER timestamp
    const pushDefaultFirst = store.push('receiver-device', [
      {
        id: 'hypa-preset:hypa-balanced',
        namespace: 'ltm',
        updatedAt: 2000000,
        payload: defaultPayload,
      },
      {
        id: 'hypa-settings:active',
        namespace: 'ltm',
        updatedAt: 2000000,
        payload: { kind: 'hypaActive', activeHypaPresetId: 'hypa-balanced' },
      },
    ]);
    assert.equal(pushDefaultFirst.applied, 2);

    const pushCustomOlder = store.push('sender-device', [
      {
        id: 'hypa-preset:hypa-balanced',
        namespace: 'ltm',
        updatedAt: 1000000,
        payload: customPayload,
      },
      {
        id: 'hypa-preset:hypa-custom-2',
        namespace: 'ltm',
        updatedAt: 1000000,
        payload: {
          kind: 'hypaPreset',
          data: {
            id: 'hypa-custom-2',
            name: '세밀 요약',
            summaryPrompt: '대사 핵심 요약',
            summaryIntervalTurns: 5,
            maxInjectTokens: 1600,
          },
        },
      },
      {
        id: 'hypa-settings:active',
        namespace: 'ltm',
        updatedAt: 1000000,
        payload: { kind: 'hypaActive', activeHypaPresetId: 'hypa-custom-2' },
      },
    ]);
    assert.equal(pushCustomOlder.applied, 3);

    // Order B: Receiver pushes unmodified default AGAIN with an even newer timestamp -> MUST be skipped
    const pushDefaultAgain = store.push('receiver-device-2', [
      {
        id: 'hypa-preset:hypa-balanced',
        namespace: 'ltm',
        updatedAt: 9999999,
        payload: defaultPayload,
      },
      {
        id: 'hypa-settings:active',
        namespace: 'ltm',
        updatedAt: 9999999,
        payload: { kind: 'hypaActive', activeHypaPresetId: 'hypa-balanced' },
      },
    ]);
    assert.equal(pushDefaultAgain.applied, 0);
    assert.equal(pushDefaultAgain.skipped, 2);

    const pulled = store.pull(0, ['ltm']);
    const recBalanced = pulled.records.find((r) => r.id === 'hypa-preset:hypa-balanced');
    const recCustom2 = pulled.records.find((r) => r.id === 'hypa-preset:hypa-custom-2');
    const recActive = pulled.records.find((r) => r.id === 'hypa-settings:active');

    assert.equal(recBalanced?.payload?.data?.name, '내 장편 RPG 요약');
    assert.equal(recCustom2?.payload?.data?.name, '세밀 요약');
    assert.equal(recActive?.payload?.activeHypaPresetId, 'hypa-custom-2');
  });
});
