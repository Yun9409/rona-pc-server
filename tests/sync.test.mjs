import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, rmSync } from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const repo = path.resolve(here, '..');
const home = mkdtempSync(path.join(os.tmpdir(), 'rona-sync-test-'));
const prevHome = process.env.RONA_PC_SERVER_HOME;
process.env.RONA_PC_SERVER_HOME = home;

const lib = await import(pathToFileURL(path.join(repo, 'dist', 'lib.mjs')).href);

function req(port, method, reqPath, { body, rawBody, headers = {} } = {}) {
  return new Promise((resolve, reject) => {
    const data =
      rawBody !== undefined
        ? rawBody
        : body !== undefined
          ? Buffer.from(JSON.stringify(body), 'utf8')
          : null;
    const h = { ...headers };
    if (data && !rawBody && !h['Content-Type']) h['Content-Type'] = 'application/json';
    if (data) h['Content-Length'] = String(data.length);
    const r = http.request({ host: '127.0.0.1', port, method, path: reqPath, headers: h }, (res) => {
      const chunks = [];
      res.on('data', (c) => chunks.push(c));
      res.on('end', () => {
        const buf = Buffer.concat(chunks);
        const text = buf.toString('utf8');
        let json = null;
        try {
          json = JSON.parse(text);
        } catch {}
        resolve({ status: res.statusCode, headers: res.headers, buf, text, json });
      });
    });
    r.on('error', reject);
    if (data) r.write(data);
    r.end();
  });
}

let ctx;
let server;
let port;
const TOKEN = 'sync-secret-bearer-token';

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

const authHeaders = { Authorization: `Bearer ${TOKEN}` };

describe('RONA Sync 실시간 양방향 동기화 허브', () => {
  it('Bearer 토큰 없이 /api/sync/* 접근 시 401로 차단함', async () => {
    const r1 = await req(port, 'GET', '/api/sync/status');
    assert.equal(r1.status, 401);
    const r2 = await req(port, 'POST', '/api/sync/pull', { body: { sinceCursor: 0 } });
    assert.equal(r2.status, 401);
    const r3 = await req(port, 'POST', '/api/sync/push', { body: { deviceId: 'dev1', changes: [] } });
    assert.equal(r3.status, 401);
  });

  it('채팅 append-only 합집합 병합: PC와 폰에서 동시 편집해도 메시지 유실 0건', async () => {
    const p1 = await req(port, 'POST', '/api/sync/push', {
      headers: authHeaders,
      body: {
        deviceId: 'pc-desktop',
        changes: [
          {
            id: 'chat-session-1',
            namespace: 'chats',
            updatedAt: 1000,
            payload: {
              id: 'chat-session-1',
              title: '아리아 대화',
              messages: [
                { id: 'm1', role: 'user', content: '안녕', timestamp: 100 },
                { id: 'm2', role: 'assistant', content: 'PC 응답', timestamp: 200 },
              ],
            },
          },
        ],
      },
    });
    assert.equal(p1.status, 200);
    assert.equal(p1.json.applied, 1);

    // 모바일이 m2를 모르는 상태에서 m3를 추가해 push
    const p2 = await req(port, 'POST', '/api/sync/push', {
      headers: authHeaders,
      body: {
        deviceId: 'mobile-phone',
        changes: [
          {
            id: 'chat-session-1',
            namespace: 'chats',
            updatedAt: 1100,
            payload: {
              id: 'chat-session-1',
              title: '아리아 대화',
              messages: [
                { id: 'm1', role: 'user', content: '안녕 (수정됨)', timestamp: 100, updatedAt: 1100 },
                { id: 'm3', role: 'user', content: '폰에서 보낸 메시지', timestamp: 300 },
              ],
            },
          },
        ],
      },
    });
    assert.equal(p2.status, 200);
    assert.equal(p2.json.merged, 1);

    const pulled = await req(port, 'POST', '/api/sync/pull', {
      headers: authHeaders,
      body: { sinceCursor: 0, namespaces: ['chats'] },
    });
    assert.equal(pulled.status, 200);
    const session = pulled.json.records.find((r) => r.id === 'chat-session-1');
    assert.ok(session);
    const ids = session.payload.messages.map((m) => m.id);
    assert.deepEqual(ids, ['m1', 'm2', 'm3']);
    assert.equal(session.payload.messages[0].content, '안녕 (수정됨)');
  });

  it('빈 기기 접속 시 기존 데이터를 덮어쓰거나 삭제하지 않으며, tombstone 삭제만 전파함', async () => {
    await req(port, 'POST', '/api/sync/push', {
      headers: authHeaders,
      body: {
        deviceId: 'pc-desktop',
        changes: [
          { id: 'char-aria', namespace: 'characters', updatedAt: 2000, payload: { id: 'char-aria', name: '아리아' } },
          { id: 'ltm-1', namespace: 'ltm', updatedAt: 2000, payload: { id: 'ltm-1', summary: '첫 만남 기억' } },
          { id: 'preset-1', namespace: 'presets', updatedAt: 2000, payload: { id: 'preset-1', name: '기본 프리셋' } },
        ],
      },
    });

    // 빈 기기가 changes: [] 로 접속
    const emptyPush = await req(port, 'POST', '/api/sync/push', {
      headers: authHeaders,
      body: { deviceId: 'fresh-phone', changes: [] },
    });
    assert.equal(emptyPush.status, 200);

    const status = await req(port, 'GET', '/api/sync/status', { headers: authHeaders });
    assert.equal(status.status, 200);
    assert.equal(status.json.counts.characters, 1);
    assert.equal(status.json.counts.ltm, 1);
    assert.equal(status.json.counts.presets, 1);

    // 명시적 tombstone 삭제 전파
    const cursorBeforeDelete = status.json.cursor;
    const delRes = await req(port, 'POST', '/api/sync/push', {
      headers: authHeaders,
      body: {
        deviceId: 'pc-desktop',
        changes: [{ id: 'ltm-1', namespace: 'ltm', updatedAt: 3000, deletedAt: 3000 }],
      },
    });
    assert.equal(delRes.status, 200);
    assert.equal(delRes.json.applied, 1);

    const delta = await req(port, 'POST', '/api/sync/pull', {
      headers: authHeaders,
      body: { sinceCursor: cursorBeforeDelete },
    });
    assert.equal(delta.status, 200);
    const tomb = delta.json.records.find((r) => r.id === 'ltm-1');
    assert.ok(tomb && tomb.deletedAt === 3000);

    const afterStatus = await req(port, 'GET', '/api/sync/status', { headers: authHeaders });
    assert.equal(afterStatus.json.counts.ltm, 0);
  });

  it('SHA-256 바이너리 애셋(blobs) 저장·중복 제거·조회·해시 불일치 차단', async () => {
    const sample = Buffer.from('rona-avatar-png-binary-payload-v1', 'utf8');
    const sha = createHash('sha256').update(sample).digest('hex');

    const headMissing = await req(port, 'HEAD', `/api/sync/blobs/${sha}`, { headers: authHeaders });
    assert.equal(headMissing.status, 404);

    const badPut = await req(port, 'PUT', `/api/sync/blobs/${sha}`, {
      headers: { ...authHeaders, 'Content-Type': 'image/png' },
      rawBody: Buffer.from('corrupted-bytes', 'utf8'),
    });
    assert.equal(badPut.status, 400);

    const put1 = await req(port, 'PUT', `/api/sync/blobs/${sha}`, {
      headers: { ...authHeaders, 'Content-Type': 'image/png' },
      rawBody: sample,
    });
    assert.equal(put1.status, 200);
    assert.equal(put1.json.deduplicated, false);

    const put2 = await req(port, 'PUT', `/api/sync/blobs/${sha}`, {
      headers: { ...authHeaders, 'Content-Type': 'image/png' },
      rawBody: sample,
    });
    assert.equal(put2.status, 200);
    assert.equal(put2.json.deduplicated, true);

    const headOk = await req(port, 'HEAD', `/api/sync/blobs/${sha}`, { headers: authHeaders });
    assert.equal(headOk.status, 200);

    const got = await req(port, 'GET', `/api/sync/blobs/${sha}`, { headers: authHeaders });
    assert.equal(got.status, 200);
    assert.equal(got.headers['content-type'], 'image/png');
    assert.deepEqual(got.buf, sample);
  });

  it('PUT /api/sync/blobs/:sha256 JSON({ base64, mimeType }) 업로드를 검증·저장·조회하고 해시 불일치를 차단함', async () => {
    const sample = Buffer.from('rona-android-webview-json-blob-payload-v2', 'utf8');
    const sha = createHash('sha256').update(sample).digest('hex');

    const badJsonPut = await req(port, 'PUT', `/api/sync/blobs/${sha}`, {
      headers: authHeaders,
      body: { base64: Buffer.from('tampered', 'utf8').toString('base64'), mimeType: 'image/webp' },
    });
    assert.equal(badJsonPut.status, 400);

    const putOk = await req(port, 'PUT', `/api/sync/blobs/${sha}`, {
      headers: authHeaders,
      body: { base64: sample.toString('base64'), mimeType: 'image/webp' },
    });
    assert.equal(putOk.status, 200);
    assert.equal(putOk.json.deduplicated, false);

    const got = await req(port, 'GET', `/api/sync/blobs/${sha}`, { headers: authHeaders });
    assert.equal(got.status, 200);
    assert.equal(got.headers['content-type'], 'image/webp');
    assert.deepEqual(got.buf, sample);
  });

  it('GET /api/sync/events SSE 스트림이 push 직후 변경 알림을 브로드캐스트함', async () => {
    const received = await new Promise((resolve, reject) => {
      const sseReq = http.request(
        { host: '127.0.0.1', port, method: 'GET', path: '/api/sync/events', headers: authHeaders },
        (res) => {
          let buf = '';
          res.on('data', (chunk) => {
            buf += chunk.toString('utf8');
            if (buf.includes('event: ready') && !buf.includes('event: sync')) {
              void req(port, 'POST', '/api/sync/push', {
                headers: authHeaders,
                body: {
                  deviceId: 'sse-tester',
                  changes: [
                    { id: 'meta-1', namespace: 'galleryMeta', updatedAt: 5000, payload: { id: 'meta-1', prompt: 'sunset' } },
                  ],
                },
              });
            }
            if (buf.includes('event: sync')) {
              sseReq.destroy();
              resolve(buf);
            }
          });
          res.on('error', reject);
        }
      );
      sseReq.on('error', (err) => {
        if (err.code !== 'ECONNRESET') reject(err);
      });
      sseReq.end();
      setTimeout(() => {
        sseReq.destroy();
        reject(new Error('SSE 이벤트 수신 타임아웃'));
      }, 5000);
    });
    assert.ok(String(received).includes('galleryMeta'));
  });

  it('deleted: true 툼스톤 영구 전파 시 구버전 레코드 재부활을 차단하고, 첫인사 중복 말풍선을 정리함', async () => {
    // 1) 캐릭터 생성 후 deleted: true 로 삭제
    await req(port, 'POST', '/api/sync/push', {
      headers: authHeaders,
      body: {
        deviceId: 'phone-a',
        changes: [
          {
            id: 'char:char-aria-01',
            namespace: 'characters',
            updatedAt: 10000,
            payload: { kind: 'character', data: { id: 'char-aria-01', name: '아리아 (샘플 캐릭터)' } },
          },
        ],
      },
    });
    const delPush = await req(port, 'POST', '/api/sync/push', {
      headers: authHeaders,
      body: {
        deviceId: 'phone-a',
        changes: [
          { id: 'char:char-aria-01', namespace: 'characters', updatedAt: 12000, deleted: true },
        ],
      },
    });
    assert.equal(delPush.status, 200);
    assert.equal(delPush.json.records[0].deleted, true);
    assert.ok(delPush.json.records[0].deletedAt >= 12000);

    // 다른 기기가 오래된 updatedAt으로 아리아를 다시 밀어 올려도 무시됨
    const zombiePush = await req(port, 'POST', '/api/sync/push', {
      headers: authHeaders,
      body: {
        deviceId: 'pc-b',
        changes: [
          {
            id: 'char:char-aria-01',
            namespace: 'characters',
            updatedAt: 11000,
            payload: { kind: 'character', data: { id: 'char-aria-01', name: '아리아 (샘플 캐릭터)' } },
          },
        ],
      },
    });
    assert.equal(zombiePush.status, 200);
    assert.equal(zombiePush.json.skipped, 1);

    // 2) 서로 다른 init-* ID를 가진 중복 첫인사 말풍선 정리 확인
    const merged = lib.mergeChatPayload(
      {
        messages: [
          { id: 'init-char-aria-01-100', role: 'assistant', content: '안녕하세요!', createdAt: '시작', greetingIndex: 0 },
          { id: 'init-char-aria-01-200', role: 'assistant', content: '안녕하세요!', createdAt: '시작', greetingIndex: 0 },
        ],
      },
      {
        messages: [
          { id: 'init-char-aria-01-300', role: 'assistant', content: '안녕하세요!', createdAt: '시작', greetingIndex: 0 },
          { id: 'u1', role: 'user', content: '반가워', timestamp: 500 },
        ],
      },
      1000,
      2000
    );
    assert.equal(merged.messages.length, 2);
    assert.equal(merged.messages[0].content, '안녕하세요!');
    assert.equal(merged.messages[1].id, 'u1');
  });

  it('미수정 기본 플레이스홀더(페르소나 "사용자"/프로필/샘플 캐릭터/기본 에이전트)는 기존 커스텀 레코드를 덮어쓸 수 없다', async () => {
    // 1) 폰에서 실제 커스텀 페르소나·프로필·커스텀 에이전트 업로드
    const customPush = await req(port, 'POST', '/api/sync/push', {
      headers: authHeaders,
      body: {
        deviceId: 'phone-main',
        changes: [
          {
            id: 'persona:persona-default',
            namespace: 'characters',
            updatedAt: 50_000,
            payload: {
              kind: 'persona',
              data: { id: 'persona-default', name: '윤', memo: '내 실제 프로필', description: '개발자' },
            },
          },
          {
            id: 'user-profile:active',
            namespace: 'characters',
            updatedAt: 50_000,
            payload: {
              kind: 'userProfile',
              activePersonaId: 'persona-default',
              userName: '윤',
            },
          },
          {
            id: 'agent:agent-story-assistant',
            namespace: 'presets',
            updatedAt: 50_000,
            payload: {
              kind: 'customAgent',
              data: {
                id: 'agent-story-assistant',
                name: '내 커스텀 스토리 에이전트',
                description: '사용자 맞춤 수정본',
              },
            },
          },
        ],
      },
    });
    assert.equal(customPush.status, 200);
    assert.equal(customPush.json.applied, 3);

    // 2) 새 PC가 더 큰 updatedAt으로 미수정 기본 플레이스홀더("사용자", 기본 프로필, 기본 에이전트)를 PUSH 시도 -> 전부 거부
    const overwriteAttempt = await req(port, 'POST', '/api/sync/push', {
      headers: authHeaders,
      body: {
        deviceId: 'new-pc',
        changes: [
          {
            id: 'persona:persona-default',
            namespace: 'characters',
            updatedAt: 99_999,
            payload: {
              kind: 'persona',
              data: { id: 'persona-default', name: '사용자', memo: '기본 프로필', description: '' },
            },
          },
          {
            id: 'user-profile:active',
            namespace: 'characters',
            updatedAt: 99_999,
            payload: {
              kind: 'userProfile',
              activePersonaId: 'persona-default',
              userName: '사용자',
            },
          },
          {
            id: 'agent:agent-story-assistant',
            namespace: 'presets',
            updatedAt: 99_999,
            payload: {
              kind: 'customAgent',
              data: {
                id: 'agent-story-assistant',
                name: '로어북·기억 보조 에이전트',
                description: '로어북과 장기기억 도구를 연결해 캐릭터 설정과 문맥을 정밀하게 유지하는 기본 에이전트',
              },
            },
          },
        ],
      },
    });
    assert.equal(overwriteAttempt.status, 200);
    assert.equal(overwriteAttempt.json.applied, 0);
    assert.equal(overwriteAttempt.json.skipped, 3);

    const pulled = await req(port, 'POST', '/api/sync/pull', {
      headers: authHeaders,
      body: { sinceCursor: 0, namespaces: ['characters', 'presets'] },
    });
    const personaRec = pulled.json.records.find((r) => r.id === 'persona:persona-default');
    const profileRec = pulled.json.records.find((r) => r.id === 'user-profile:active');
    const agentRec = pulled.json.records.find((r) => r.id === 'agent:agent-story-assistant');
    assert.equal(personaRec.payload.data.name, '윤');
    assert.equal(profileRec.payload.userName, '윤');
    assert.equal(agentRec.payload.data.name, '내 커스텀 스토리 에이전트');
  });

  it('updatedAt 엄격 LWW 및 삭제 툼스톤 SSE 전파와 deletedAt 이하 재업로드 영구 거부를 검증함', async () => {
    // 1) LWW: 최신 수정본(200_000)이 먼저 저장된 뒤 구버전(150_000)은 거부되고, 더 최신(250_000)만 승리
    await req(port, 'POST', '/api/sync/push', {
      headers: authHeaders,
      body: {
        deviceId: 'phone-a',
        changes: [
          {
            id: 'char:char-lww-1',
            namespace: 'characters',
            updatedAt: 200_000,
            payload: { kind: 'character', data: { id: 'char-lww-1', name: '루나 v2' } },
          },
        ],
      },
    });
    const stalePush = await req(port, 'POST', '/api/sync/push', {
      headers: authHeaders,
      body: {
        deviceId: 'pc-b',
        changes: [
          {
            id: 'char:char-lww-1',
            namespace: 'characters',
            updatedAt: 150_000,
            payload: { kind: 'character', data: { id: 'char-lww-1', name: '루나 v1 (오래됨)' } },
          },
        ],
      },
    });
    assert.equal(stalePush.json.skipped, 1);

    const newerPush = await req(port, 'POST', '/api/sync/push', {
      headers: authHeaders,
      body: {
        deviceId: 'pc-b',
        changes: [
          {
            id: 'char:char-lww-1',
            namespace: 'characters',
            updatedAt: 250_000,
            payload: { kind: 'character', data: { id: 'char-lww-1', name: '루나 v3 (최신)' } },
          },
        ],
      },
    });
    assert.equal(newerPush.json.applied, 1);

    // 2) SSE 구독 중 한쪽 기기에서 삭제 시 삭제 이벤트가 즉시 내려오고 deletedAt 이하 재업로드 영구 거부
    const sseDeleteFrame = await new Promise((resolve, reject) => {
      const sseReq = http.request(
        { host: '127.0.0.1', port, method: 'GET', path: '/api/sync/events', headers: authHeaders },
        (res) => {
          let buf = '';
          res.on('data', (chunk) => {
            buf += chunk.toString('utf8');
            if (buf.includes('event: ready') && !buf.includes('char:char-lww-1')) {
              void req(port, 'POST', '/api/sync/push', {
                headers: authHeaders,
                body: {
                  deviceId: 'phone-a',
                  changes: [
                    {
                      id: 'char:char-lww-1',
                      namespace: 'characters',
                      updatedAt: 300_000,
                      deleted: true,
                      deletedAt: 300_000,
                    },
                  ],
                },
              });
            }
            if (buf.includes('event: sync') && buf.includes('char:char-lww-1')) {
              sseReq.destroy();
              resolve(buf);
            }
          });
          res.on('error', reject);
        }
      );
      sseReq.on('error', (err) => {
        if (err.code !== 'ECONNRESET') reject(err);
      });
      sseReq.end();
      setTimeout(() => {
        sseReq.destroy();
        reject(new Error('삭제 SSE 이벤트 타임아웃'));
      }, 5000);
    });
    assert.ok(String(sseDeleteFrame).includes('"deletions"'));
    assert.ok(String(sseDeleteFrame).includes('char:char-lww-1'));

    // 상대 기기가 deletedAt과 같거나 이전 시각으로 재업로드 시도 -> 영구 거부
    const zombieEqual = await req(port, 'POST', '/api/sync/push', {
      headers: authHeaders,
      body: {
        deviceId: 'pc-b',
        changes: [
          {
            id: 'char:char-lww-1',
            namespace: 'characters',
            updatedAt: 300_000,
            payload: { kind: 'character', data: { id: 'char-lww-1', name: '루나 v3 (좀비)' } },
          },
        ],
      },
    });
    assert.equal(zombieEqual.json.skipped, 1);
  });

  it('PUT /api/sync/blobs/:sha256 raw 바이너리 스트리밍 업로드·GET 스트리밍·SHA 불일치 거부 및 JSON 하위 호환 검증', async () => {
    const rawPayload = Buffer.alloc(2 * 1024 * 1024);
    for (let i = 0; i < rawPayload.length; i += 1024) {
      rawPayload[i] = (i / 1024) & 0xff;
    }
    const sha = createHash('sha256').update(rawPayload).digest('hex');

    // 1) Raw binary streaming PUT (image/png)
    const putRaw = await new Promise((resolve, reject) => {
      const r = http.request(
        {
          host: '127.0.0.1',
          port,
          method: 'PUT',
          path: `/api/sync/blobs/${sha}`,
          headers: {
            ...authHeaders,
            'Content-Type': 'image/png',
            'Content-Length': String(rawPayload.length),
          },
        },
        (res) => {
          const chunks = [];
          res.on('data', (c) => chunks.push(c));
          res.on('end', () => {
            const text = Buffer.concat(chunks).toString('utf8');
            resolve({ status: res.statusCode, json: JSON.parse(text) });
          });
        }
      );
      r.on('error', reject);
      r.end(rawPayload);
    });
    assert.equal(putRaw.status, 200);
    assert.equal(putRaw.json.ok, true);
    assert.equal(putRaw.json.sha256, sha);
    assert.equal(putRaw.json.sizeBytes, rawPayload.length);

    // 2) HEAD & streaming GET exact match
    const getRaw = await new Promise((resolve, reject) => {
      const r = http.request(
        { host: '127.0.0.1', port, method: 'GET', path: `/api/sync/blobs/${sha}`, headers: authHeaders },
        (res) => {
          const chunks = [];
          res.on('data', (c) => chunks.push(c));
          res.on('end', () => resolve({ status: res.statusCode, contentType: res.headers['content-type'], buf: Buffer.concat(chunks) }));
        }
      );
      r.on('error', reject);
      r.end();
    });
    assert.equal(getRaw.status, 200);
    assert.equal(getRaw.contentType, 'image/png');
    assert.equal(Buffer.compare(getRaw.buf, rawPayload), 0);

    // 3) SHA mismatch rejected with HTTP 400
    const badSha = 'a'.repeat(64);
    const badPut = await new Promise((resolve, reject) => {
      const r = http.request(
        {
          host: '127.0.0.1',
          port,
          method: 'PUT',
          path: `/api/sync/blobs/${badSha}`,
          headers: { ...authHeaders, 'Content-Type': 'application/octet-stream' },
        },
        (res) => {
          const chunks = [];
          res.on('data', (c) => chunks.push(c));
          res.on('end', () => resolve({ status: res.statusCode }));
        }
      );
      r.on('error', reject);
      r.end(Buffer.from('mismatch-bytes'));
    });
    assert.equal(badPut.status, 400);

    // 4) Legacy JSON base64 upload still works (backward compatible)
    const legacyBuf = Buffer.from('legacy-base64-blob-content');
    const legacySha = createHash('sha256').update(legacyBuf).digest('hex');
    const putLegacy = await req(port, 'PUT', `/api/sync/blobs/${legacySha}`, {
      headers: authHeaders,
      body: { base64: legacyBuf.toString('base64'), mimeType: 'image/webp' },
    });
    assert.equal(putLegacy.status, 200);
    assert.equal(putLegacy.json.sha256, legacySha);
  });

  it('Electron PC(rona-desktop://app)에서 GET /api/sync/blobs/:sha 스트리밍 응답 복원 및 galleryMeta 누락 보정 Pull을 검증함', async () => {
    // 1x1 PNG binary payload pushed by Android phone
    const pngBuf = Buffer.from(
      '89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4890000000d49444154789c6360f8cf0000000400012734270a0000000049454e44ae426082',
      'hex'
    );
    const sha = createHash('sha256').update(pngBuf).digest('hex');

    const putRes = await req(port, 'PUT', `/api/sync/blobs/${sha}`, {
      headers: { ...authHeaders, 'Content-Type': 'image/png' },
      rawBody: pngBuf,
    });
    assert.equal(putRes.status, 200);

    const pushMeta = await req(port, 'POST', '/api/sync/push', {
      headers: authHeaders,
      body: {
        deviceId: 'android-phone-1',
        changes: [
          {
            id: 'phone-img-reconcile-1',
            namespace: 'galleryMeta',
            updatedAt: 500_000,
            payload: {
              id: 'phone-img-reconcile-1',
              prompt: 'from phone gallery',
              createdAt: '2026-12-24T05:10:00.000Z',
              blobSha256: sha,
              blobMimeType: 'image/png',
            },
          },
          {
            id: 'phone-img-deleted-1',
            namespace: 'galleryMeta',
            updatedAt: 500_001,
            deleted: true,
            deletedAt: 500_001,
          },
        ],
      },
    });
    assert.equal(pushMeta.status, 200);

    // Electron Desktop renderer origin 요청 시뮬레이션: 스트리밍 GET + 공식 앱 오리진 CORS 헤더 + Data URL 복원 검증
    const getRes = await req(port, 'GET', `/api/sync/blobs/${sha}`, {
      headers: { ...authHeaders, Origin: 'rona-desktop://app' },
    });
    assert.equal(getRes.status, 200);
    assert.equal(getRes.headers['access-control-allow-origin'], 'rona-desktop://app');
    assert.ok(
      String(getRes.headers['access-control-expose-headers'] || '').toLowerCase().includes('content-type'),
      'Access-Control-Expose-Headers에 Content-Type이 포함되어야 함'
    );
    assert.equal(getRes.headers['cross-origin-resource-policy'], 'cross-origin');
    assert.equal(getRes.headers['content-type'], 'image/png');
    assert.equal(Number(getRes.headers['content-length']), pngBuf.length);
    assert.equal(Buffer.compare(getRes.buf, pngBuf), 0);
    const restoredDataUrl = `data:${getRes.headers['content-type']};base64,${getRes.buf.toString('base64')}`;
    assert.ok(restoredDataUrl.startsWith('data:image/png;base64,iVBORw0KGgo'));
    assert.equal(restoredDataUrl, `data:image/png;base64,${pngBuf.toString('base64')}`);

    // Reconcile pull(sinceCursor: 0, namespaces: ['galleryMeta'])가 활성 항목과 삭제 툼스톤을 모두 정확히 반환함
    const reconcilePull = await req(port, 'POST', '/api/sync/pull', {
      headers: authHeaders,
      body: { sinceCursor: 0, namespaces: ['galleryMeta'] },
    });
    assert.equal(reconcilePull.status, 200);
    const activeRec = reconcilePull.json.records.find((r) => r.id === 'phone-img-reconcile-1');
    const deletedRec = reconcilePull.json.records.find((r) => r.id === 'phone-img-deleted-1');
    assert.ok(activeRec && !activeRec.deleted && activeRec.payload.blobSha256 === sha);
    assert.ok(deletedRec && deletedRec.deleted === true && deletedRec.deletedAt === 500_001);
  });

  it('RisuAI 데이터(risuData) Push/Pull·대용량 바이너리 스트리밍·최신 타임스탬프 LWW·삭제 툼스톤을 검증함', async () => {
    const dbV1 = Buffer.from('RISUSAVE-MAIN-DB-V1-CHARACTERS-LOREBOOK-PRESETS', 'utf8');
    const shaV1 = createHash('sha256').update(dbV1).digest('hex');
    const dbV2 = Buffer.from('RISUSAVE-MAIN-DB-V2-NEWER-CHAT-HISTORY', 'utf8');
    const shaV2 = createHash('sha256').update(dbV2).digest('hex');
    const assetBuf = Buffer.from('risu-asset-webp-binary-data-123456', 'utf8');
    const assetSha = createHash('sha256').update(assetBuf).digest('hex');

    // raw binary blob 스트리밍 업로드
    const upDb1 = await req(port, 'PUT', `/api/sync/blobs/${shaV1}`, {
      headers: { ...authHeaders, 'Content-Type': 'application/octet-stream' },
      rawBody: dbV1,
    });
    assert.equal(upDb1.status, 200);
    const upDb2 = await req(port, 'PUT', `/api/sync/blobs/${shaV2}`, {
      headers: { ...authHeaders, 'Content-Type': 'application/octet-stream' },
      rawBody: dbV2,
    });
    assert.equal(upDb2.status, 200);
    const upAsset = await req(port, 'PUT', `/api/sync/blobs/${assetSha}`, {
      headers: { ...authHeaders, 'Content-Type': 'image/webp' },
      rawBody: assetBuf,
    });
    assert.equal(upAsset.status, 200);

    // 1) 초기 Push (database.bin + asset)
    const p1 = await req(port, 'POST', '/api/sync/push', {
      headers: authHeaders,
      body: {
        deviceId: 'phone-risu',
        changes: [
          {
            id: 'risu:main:database/database.bin',
            namespace: 'risuData',
            updatedAt: 700_000,
            payload: {
              kind: 'risuEntry',
              store: 'main',
              storageKey: 'database/database.bin',
              valueType: 'binary',
              blobSha256: shaV1,
              mimeType: 'application/octet-stream',
              sizeBytes: dbV1.length,
              updatedAt: 700_000,
            },
          },
          {
            id: 'risu:main:assets/aria.webp',
            namespace: 'risuData',
            updatedAt: 700_000,
            payload: {
              kind: 'risuEntry',
              store: 'main',
              storageKey: 'assets/aria.webp',
              valueType: 'binary',
              blobSha256: assetSha,
              mimeType: 'image/webp',
              sizeBytes: assetBuf.length,
              updatedAt: 700_000,
            },
          },
        ],
      },
    });
    assert.equal(p1.status, 200);
    assert.equal(p1.json.applied, 2);

    const st1 = await req(port, 'GET', '/api/sync/status', { headers: authHeaders });
    assert.equal(st1.status, 200);
    assert.equal(st1.json.counts.risuData, 2);

    // 2) 최신 타임스탬프 LWW: 더 새로운 t=800_000은 승리하고, 구버전 t=650_000은 무시됨
    const pNew = await req(port, 'POST', '/api/sync/push', {
      headers: authHeaders,
      body: {
        deviceId: 'pc-risu',
        changes: [
          {
            id: 'risu:main:database/database.bin',
            namespace: 'risuData',
            updatedAt: 800_000,
            payload: {
              kind: 'risuEntry',
              store: 'main',
              storageKey: 'database/database.bin',
              valueType: 'binary',
              blobSha256: shaV2,
              mimeType: 'application/octet-stream',
              sizeBytes: dbV2.length,
              updatedAt: 800_000,
            },
          },
        ],
      },
    });
    assert.equal(pNew.status, 200);
    assert.equal(pNew.json.applied, 1);

    const pStale = await req(port, 'POST', '/api/sync/push', {
      headers: authHeaders,
      body: {
        deviceId: 'old-phone',
        changes: [
          {
            id: 'risu:main:database/database.bin',
            namespace: 'risuData',
            updatedAt: 650_000,
            payload: {
              kind: 'risuEntry',
              store: 'main',
              storageKey: 'database/database.bin',
              valueType: 'binary',
              blobSha256: shaV1,
              mimeType: 'application/octet-stream',
              sizeBytes: dbV1.length,
              updatedAt: 650_000,
            },
          },
        ],
      },
    });
    assert.equal(pStale.status, 200);
    assert.equal(pStale.json.skipped, 1);

    // 3) 삭제 툼스톤 전파 검증
    const pDel = await req(port, 'POST', '/api/sync/push', {
      headers: authHeaders,
      body: {
        deviceId: 'pc-risu',
        changes: [
          {
            id: 'risu:main:assets/aria.webp',
            namespace: 'risuData',
            updatedAt: 810_000,
            deleted: true,
            deletedAt: 810_000,
          },
        ],
      },
    });
    assert.equal(pDel.status, 200);
    assert.equal(pDel.json.applied, 1);

    const pullRisu = await req(port, 'POST', '/api/sync/pull', {
      headers: authHeaders,
      body: { sinceCursor: 0, namespaces: ['risuData'] },
    });
    assert.equal(pullRisu.status, 200);
    const dbRec = pullRisu.json.records.find((r) => r.id === 'risu:main:database/database.bin');
    const delAssetRec = pullRisu.json.records.find((r) => r.id === 'risu:main:assets/aria.webp');
    assert.ok(dbRec && dbRec.payload.blobSha256 === shaV2 && dbRec.updatedAt === 800_000);
    assert.ok(delAssetRec && delAssetRec.deleted === true && delAssetRec.deletedAt === 810_000);

    const st2 = await req(port, 'GET', '/api/sync/status', { headers: authHeaders });
    assert.equal(st2.json.counts.risuData, 1);
  });

  it('채팅 메시지 삭제(deletedMessages)·초기화(clearedBeforeTs) LWW 병합 시 삭제된 메시지가 부활하지 않고 동시 신규 메시지는 유지됨', async () => {
    // 1) 초기 세션 푸시 (인사말 + m1 + m2)
    await req(port, 'POST', '/api/sync/push', {
      headers: authHeaders,
      body: {
        deviceId: 'phone-a',
        changes: [
          {
            id: 'solo:char-x:sess-del-msg',
            namespace: 'chats',
            updatedAt: 900_000,
            payload: {
              kind: 'solo',
              charId: 'char-x',
              session: { id: 'sess-del-msg', name: '테스트방', updatedAt: new Date(900_000).toISOString() },
              messages: [
                { id: 'init-char-x', role: 'assistant', content: '안녕하세요', createdAt: '시작', greetingIndex: 0 },
                { id: 'm1', role: 'user', content: '첫 질문', timestamp: 900_100 },
                { id: 'm2', role: 'assistant', content: '지울 응답', timestamp: 900_200 },
              ],
            },
          },
        ],
      },
    });

    // 2) 기기 A에서 m2 삭제 + 재생성(m2_new) 푸시
    const delMsgPush = await req(port, 'POST', '/api/sync/push', {
      headers: authHeaders,
      body: {
        deviceId: 'phone-a',
        changes: [
          {
            id: 'solo:char-x:sess-del-msg',
            namespace: 'chats',
            updatedAt: 901_000,
            payload: {
              kind: 'solo',
              charId: 'char-x',
              session: {
                id: 'sess-del-msg',
                name: '테스트방',
                updatedAt: new Date(901_000).toISOString(),
                deletedMessages: { m2: 901_000 },
              },
              deletedMessages: { m2: 901_000 },
              messages: [
                { id: 'init-char-x', role: 'assistant', content: '안녕하세요', createdAt: '시작', greetingIndex: 0 },
                { id: 'm1', role: 'user', content: '첫 질문', timestamp: 900_100 },
                { id: 'm2_new', role: 'assistant', content: '재생성 응답', timestamp: 901_100 },
              ],
            },
          },
        ],
      },
    });
    assert.equal(delMsgPush.status, 200);
    assert.equal(delMsgPush.json.merged, 1);

    // 3) 기기 B가 아직 m2를 가진 과거 사본에 m3를 추가해 푸시 -> m2는 부활하지 않고 m3는 정상 병합
    const peerPush = await req(port, 'POST', '/api/sync/push', {
      headers: authHeaders,
      body: {
        deviceId: 'pc-b',
        changes: [
          {
            id: 'solo:char-x:sess-del-msg',
            namespace: 'chats',
            updatedAt: 901_500,
            payload: {
              kind: 'solo',
              charId: 'char-x',
              session: { id: 'sess-del-msg', name: '테스트방', updatedAt: new Date(901_500).toISOString() },
              messages: [
                { id: 'init-char-x', role: 'assistant', content: '안녕하세요', createdAt: '시작', greetingIndex: 0 },
                { id: 'm1', role: 'user', content: '첫 질문', timestamp: 900_100 },
                { id: 'm2', role: 'assistant', content: '지울 응답', timestamp: 900_200 },
                { id: 'm3', role: 'user', content: '기기 B 신규 질문', timestamp: 901_500 },
              ],
            },
          },
        ],
      },
    });
    assert.equal(peerPush.status, 200);
    const pulled = await req(port, 'POST', '/api/sync/pull', {
      headers: authHeaders,
      body: { sinceCursor: 0, namespaces: ['chats'] },
    });
    const rec = pulled.json.records.find((r) => r.id === 'solo:char-x:sess-del-msg');
    assert.ok(rec);
    assert.deepEqual(
      rec.payload.messages.map((m) => m.id),
      ['init-char-x', 'm1', 'm2_new', 'm3']
    );
    assert.equal(rec.payload.deletedMessages.m2, 901_000);
    assert.equal(rec.payload.session.deletedMessages.m2, 901_000);

    // 4) 더 최근 시각으로 m2가 수정되면 deletedMessages를 해제하고 살아남음 + clearedBeforeTs 검증
    const revived = lib.mergeChatPayload(
      rec.payload,
      {
        ...rec.payload,
        clearedBeforeTs: 901_200,
        messages: [
          ...rec.payload.messages,
          { id: 'm2', role: 'assistant', content: '최신 수정본', timestamp: 900_200, updatedAt: 902_000 },
        ],
      },
      901_500,
      902_000
    );
    assert.deepEqual(
      revived.messages.map((m) => m.id),
      ['init-char-x', 'm2', 'm3']
    );
    assert.equal(revived.deletedMessages?.m2, undefined);
    assert.equal(revived.clearedBeforeTs, 901_200);
    assert.equal(revived.session.clearedBeforeTs, 901_200);
  });

  it('툼스톤 이후 더 최신 수정본(incomingUpdatedAt > deletedAt)이 승리하며, chats 재생성 시 죽은 옛 payload와 합집합되지 않음', async () => {
    // 1) 채팅방 생성 -> 삭제(t=950_000) -> 과거 사본(t=950_000 이하) 거부 -> 더 최신 수정본(t=960_000)으로 복구
    await req(port, 'POST', '/api/sync/push', {
      headers: authHeaders,
      body: {
        deviceId: 'phone-a',
        changes: [
          {
            id: 'solo:char-revive:sess-1',
            namespace: 'chats',
            updatedAt: 940_000,
            payload: {
              kind: 'solo',
              charId: 'char-revive',
              session: { id: 'sess-1', name: '옛 채팅방' },
              messages: [{ id: 'old-m1', role: 'user', content: '죽은 옛 메시지', timestamp: 940_000 }],
            },
          },
        ],
      },
    });
    const delRes = await req(port, 'POST', '/api/sync/push', {
      headers: authHeaders,
      body: {
        deviceId: 'phone-a',
        changes: [
          {
            id: 'solo:char-revive:sess-1',
            namespace: 'chats',
            updatedAt: 950_000,
            deleted: true,
            deletedAt: 950_000,
          },
        ],
      },
    });
    assert.equal(delRes.status, 200);
    assert.equal(delRes.json.applied, 1);

    const staleAttempt = await req(port, 'POST', '/api/sync/push', {
      headers: authHeaders,
      body: {
        deviceId: 'pc-b',
        changes: [
          {
            id: 'solo:char-revive:sess-1',
            namespace: 'chats',
            updatedAt: 950_000,
            payload: {
              kind: 'solo',
              charId: 'char-revive',
              session: { id: 'sess-1', name: '좀비' },
              messages: [{ id: 'old-m1', role: 'user', content: '좀비', timestamp: 940_000 }],
            },
          },
        ],
      },
    });
    assert.equal(staleAttempt.json.skipped, 1);

    const newerRevive = await req(port, 'POST', '/api/sync/push', {
      headers: authHeaders,
      body: {
        deviceId: 'pc-b',
        changes: [
          {
            id: 'solo:char-revive:sess-1',
            namespace: 'chats',
            updatedAt: 960_000,
            payload: {
              kind: 'solo',
              charId: 'char-revive',
              session: { id: 'sess-1', name: '새로 작성된 채팅방' },
              messages: [{ id: 'new-m1', role: 'user', content: '새 메시지', timestamp: 960_000 }],
            },
          },
        ],
      },
    });
    assert.equal(newerRevive.status, 200);
    assert.equal(newerRevive.json.applied, 1);

    // 더 과거 시각(t=955_000)의 지연 삭제가 들어와도 t=960_000 최신 수정본이 승리해 유지됨
    const staleDelete = await req(port, 'POST', '/api/sync/push', {
      headers: authHeaders,
      body: {
        deviceId: 'phone-a',
        changes: [
          {
            id: 'solo:char-revive:sess-1',
            namespace: 'chats',
            updatedAt: 955_000,
            deleted: true,
            deletedAt: 955_000,
          },
        ],
      },
    });
    assert.equal(staleDelete.json.skipped, 1);

    const pulled = await req(port, 'POST', '/api/sync/pull', {
      headers: authHeaders,
      body: { sinceCursor: 0, namespaces: ['chats'] },
    });
    const activeRec = pulled.json.records.find((r) => r.id === 'solo:char-revive:sess-1');
    assert.ok(activeRec);
    assert.equal(activeRec.deleted, undefined);
    assert.equal(activeRec.deletedAt, undefined);
    assert.equal(activeRec.updatedAt, 960_000);
    assert.deepEqual(
      activeRec.payload.messages.map((m) => m.id),
      ['new-m1']
    );
  });

  it('merges secrets namespace with Non-Empty LWW and keeps counts.secrets accurate', async () => {
    const authHeaders = { Authorization: `Bearer ${TOKEN}` };

    const seedRes = await req(port, 'POST', '/api/sync/push', {
      headers: authHeaders,
      body: {
        deviceId: 'phone-a',
        changes: [
          {
            id: 'api_secrets_v1',
            namespace: 'secrets',
            updatedAt: 1_000_000,
            payload: {
              kind: 'api_secrets_v1',
              entries: {
                hfToken: { value: 'hf_keep_me', updatedAt: 1_000_000 },
                elevenLabsApiKey: { value: 'el_old_key', updatedAt: 1_000_000 },
                civitaiToken: { value: 'civ_clear_me', updatedAt: 1_000_000 },
              },
            },
          },
        ],
      },
    });
    assert.equal(seedRes.status, 200);
    assert.equal(seedRes.json.applied, 1);

    // Empty incoming without clearedAt MUST NOT wipe hfToken; newer non-empty wins; explicit clearedAt clears
    const mergeRes = await req(port, 'POST', '/api/sync/push', {
      headers: authHeaders,
      body: {
        deviceId: 'pc-b',
        changes: [
          {
            id: 'api_secrets_v1',
            namespace: 'secrets',
            updatedAt: 1_005_000,
            payload: {
              kind: 'api_secrets_v1',
              entries: {
                hfToken: { value: '', updatedAt: 1_009_000 },
                elevenLabsApiKey: { value: 'el_new_key', updatedAt: 1_004_000 },
                civitaiToken: { value: '', updatedAt: 1_005_000, clearedAt: 1_005_000 },
                'provider:anthropic': { value: 'sk-ant-synced', updatedAt: 1_005_000 },
              },
            },
          },
        ],
      },
    });
    assert.equal(mergeRes.status, 200);

    const statusRes = await req(port, 'GET', '/api/sync/status', { headers: authHeaders });
    assert.equal(statusRes.status, 200);
    assert.equal(statusRes.json.counts.secrets, 1);

    const pulled = await req(port, 'POST', '/api/sync/pull', {
      headers: authHeaders,
      body: { sinceCursor: 0, namespaces: ['secrets'] },
    });
    assert.equal(pulled.status, 200);
    const rec = pulled.json.records.find((r) => r.id === 'api_secrets_v1');
    assert.ok(rec);
    assert.equal(rec.payload.entries.hfToken.value, 'hf_keep_me');
    assert.equal(rec.payload.entries.elevenLabsApiKey.value, 'el_new_key');
    assert.equal(rec.payload.entries.civitaiToken.value, '');
    assert.equal(rec.payload.entries.civitaiToken.clearedAt, 1_005_000);
    assert.equal(rec.payload.entries['provider:anthropic'].value, 'sk-ant-synced');
  });

  it('propagates batched LTM bulk-delete tombstones via pull and SSE', async () => {
    const authHeaders = { Authorization: `Bearer ${TOKEN}` };

    const pushSeed = await req(port, 'POST', '/api/sync/push', {
      headers: authHeaders,
      body: {
        deviceId: 'phone-a',
        changes: [
          {
            id: 'ltm-bulk-1',
            namespace: 'ltm',
            updatedAt: 2_000_000,
            payload: { id: 'ltm-bulk-1', summary: '삭제 대상 1', pinned: false },
          },
          {
            id: 'ltm-bulk-2',
            namespace: 'ltm',
            updatedAt: 2_000_000,
            payload: { id: 'ltm-bulk-2', summary: '고정 유지', pinned: true },
          },
        ],
      },
    });
    assert.equal(pushSeed.status, 200);
    const preCursor = pushSeed.json.cursor;

    const events = [];
    const sseReq = http.request({
      host: '127.0.0.1',
      port,
      method: 'GET',
      path: `/api/sync/events?sinceCursor=${preCursor}`,
      headers: { ...authHeaders, Accept: 'text/event-stream' },
    });
    const sseReady = new Promise((resolve, reject) => {
      let buf = '';
      sseReq.on('response', (res) => {
        res.setEncoding('utf8');
        res.on('data', (chunk) => {
          buf += chunk;
          const parts = buf.split('\n\n');
          buf = parts.pop() || '';
          for (const part of parts) {
            if (part.includes('data:')) events.push(part);
          }
          resolve();
        });
      });
      sseReq.on('error', reject);
      sseReq.end();
    });

    await new Promise((r) => setTimeout(r, 80));
    const bulkDel = await req(port, 'POST', '/api/sync/push', {
      headers: authHeaders,
      body: {
        deviceId: 'phone-a',
        changes: [
          {
            id: 'ltm-bulk-1',
            namespace: 'ltm',
            updatedAt: 2_010_000,
            deleted: true,
            deletedAt: 2_010_000,
          },
        ],
      },
    });
    assert.equal(bulkDel.status, 200);
    assert.equal(bulkDel.json.applied, 1);

    await Promise.race([sseReady, new Promise((r) => setTimeout(r, 500))]);
    sseReq.destroy();

    const pulled = await req(port, 'POST', '/api/sync/pull', {
      headers: authHeaders,
      body: { sinceCursor: preCursor, namespaces: ['ltm'] },
    });
    assert.equal(pulled.status, 200);
    const tomb = pulled.json.records.find((r) => r.id === 'ltm-bulk-1');
    assert.ok(tomb);
    assert.equal(tomb.deleted, true);
    assert.ok(events.length >= 1, 'Expected SSE event for batched LTM tombstone');
  });
});
