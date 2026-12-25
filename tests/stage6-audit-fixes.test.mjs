import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const repo = path.resolve(here, '..');
const lib = await import(pathToFileURL(path.join(repo, 'dist', 'lib.mjs')).href);

describe('6단계: 레거시 메시지 ID 타임스탬프 · O(1) 스킵 · HTTP 에러 문구 · 온톨로지 정리', () => {
  it('msg-<13자리> ID 타임스탬프 추론 폴백이 삭제/정렬 시 정상 동작한다', () => {
    const ts1 = 1760000100000;
    const ts2 = 1760000200000;
    assert.equal(lib.inferLegacyMessageIdTimestampMs(`msg-${ts1}-user`), ts1);
    assert.equal(lib.inferLegacyMessageIdTimestampMs('init-char-aria'), 0);
    assert.equal(lib.inferLegacyMessageIdTimestampMs('msg-12345'), 0);

    const merged = lib.mergeChatPayload(
      {
        id: 'chat-legacy',
        deletedMessages: { [`msg-${ts1}-a`]: ts1 + 5000 },
        messages: [
          { id: `msg-${ts2}-b`, role: 'assistant', content: '이후 응답' },
          { id: `msg-${ts1}-a`, role: 'user', content: '삭제 대상' },
        ],
      },
      {
        id: 'chat-legacy',
        messages: [
          { id: `msg-${ts1}-a`, role: 'user', content: '삭제 대상' },
          { id: `msg-${ts2}-b`, role: 'assistant', content: '이후 응답' },
        ],
      },
      ts2,
      ts2
    );
    assert.deepEqual(
      merged.messages.map((m) => m.id),
      [`msg-${ts2}-b`]
    );
  });

  it('SyncStore.push가 변경 없는 동일 채팅 페이로드에서 O(1) 스킵 및 커서 미증가를 보장한다', () => {
    const tmpDir = mkdtempSync(path.join(os.tmpdir(), 'rona-sync-o1-'));
    try {
      const store = new lib.SyncStore(tmpDir);
      const payload = {
        id: 'chat-o1',
        messages: [
          { id: 'm1', role: 'user', content: '안녕', timestamp: 1760000100000 },
          { id: 'm2', role: 'assistant', content: '반가워', timestamp: 1760000105000 },
        ],
      };
      const first = store.push('dev-a', [
        { id: 'chat-o1', namespace: 'chats', updatedAt: 1760000105000, payload },
      ]);
      assert.equal(first.applied, 1);
      const c1 = first.cursor;

      // 동일 참조 + 동일 시각 -> O(1) 스킵
      const second = store.push('dev-a', [
        { id: 'chat-o1', namespace: 'chats', updatedAt: 1760000105000, payload },
      ]);
      assert.equal(second.skipped, 1);
      assert.equal(second.merged, 0);
      assert.equal(second.cursor, c1);

      // 동일 JSON 복제본 + 이전/동일 시각 -> 스킵
      const clonePayload = JSON.parse(JSON.stringify(payload));
      const third = store.push('dev-b', [
        { id: 'chat-o1', namespace: 'chats', updatedAt: 1760000105000, payload: clonePayload },
      ]);
      assert.equal(third.skipped, 1);
      assert.equal(third.merged, 0);
      assert.equal(third.cursor, c1);
    } finally {
      rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('사용자 노출 에러 문구에 원시 (HTTP XXX)가 남지 않으며 온톨로지 괄호 라벨이 정리되었다', () => {
    assert.equal(lib.describeHttpStatusKo(401), '인증에 실패했습니다');
    assert.equal(lib.describeHttpStatusKo(404), '요청한 경로 또는 리소스를 찾을 수 없습니다');
    assert.equal(lib.describeHttpStatusKo(500), '서버 내부 오류가 발생했습니다');

    for (const rel of ['src/updater.ts', 'src/mobileNodeClient.ts', 'src/httpServer.ts']) {
      const src = readFileSync(path.join(repo, rel), 'utf8');
      assert.equal(/\(HTTP\s*\$\{/.test(src), false, `${rel} should not contain raw (HTTP \${...})`);
    }
    const vramSrc = readFileSync(path.join(repo, 'src/vramManager.ts'), 'utf8');
    assert.equal(/throw new HttpError\([^)]*\(HTTP\s*\$\{/.test(vramSrc), false);

    const matcherSrc = readFileSync(path.join(repo, 'src/ontology/matcher.ts'), 'utf8');
    assert.equal(matcherSrc.includes('(CPU 유지 옵션)'), false);
    assert.ok(matcherSrc.includes('8GB 이하 VRAM 여유 확보: CPU 유지 옵션'));
  });
});
