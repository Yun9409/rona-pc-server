import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import {
  SyncStore,
  SYNC_NAMESPACES,
  isValidSyncNamespace,
  defaultSyncConfig,
  sanitizeSyncConfig,
  SERVER_VERSION,
} from '../dist/lib.mjs';

function makeTmpDir(prefix = 'rona-companion-sync-') {
  return mkdtempSync(path.join(tmpdir(), prefix));
}

function sha256Hex(buf) {
  return createHash('sha256').update(buf).digest('hex');
}

describe('companion 동기화 네임스페이스, 하위 호환 마이그레이션, 톰스톤 및 Blob GC 보호', () => {
  it('SYNC_NAMESPACES와 기본 SyncConfig에 companion이 포함되고 SERVER_VERSION이 1.0.110임', () => {
    assert.equal(SERVER_VERSION, '1.0.110');
    assert.ok(SYNC_NAMESPACES.includes('companion'));
    assert.equal(isValidSyncNamespace('companion'), true);
    const def = defaultSyncConfig();
    assert.ok(def.namespaces.includes('companion'));
    const sanitized = sanitizeSyncConfig({ namespaces: ['characters', 'companion'] });
    assert.deepEqual(sanitized.namespaces, ['characters', 'companion']);
  });

  it('기존 state.json에 companion 키가 없어도 자동으로 빈 버킷으로 마이그레이션함', () => {
    const dir = makeTmpDir('rona-companion-migrate-');
    try {
      const legacyState = {
        schemaVersion: 1,
        cursor: 3,
        lastUpdatedAt: 1700000000000,
        records: {
          characters: {},
          chats: {},
          ltm: {},
          presets: {},
          galleryMeta: {},
          risuData: {},
          secrets: {},
        },
      };
      writeFileSync(path.join(dir, 'state.json'), JSON.stringify(legacyState), 'utf8');

      const store = new SyncStore(dir);
      try {
        const st = store.getStatus();
        assert.equal(st.cursor, 3);
        assert.equal(st.counts.companion, 0);
        const pulled = store.pull({ sinceCursor: 0, namespaces: ['companion'] });
        assert.deepEqual(pulled.records, []);
      } finally {
        store.dispose();
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('companion 레코드 푸시·풀·LWW 병합·삭제 톰스톤 및 __rona_blob__ 참조 Blob GC 보호를 검증함', async () => {
    const dir = makeTmpDir('rona-companion-gc-');
    try {
      const store = new SyncStore(dir);
      try {
        const zipPayload = Buffer.from('PK\x03\x04FAKE-LIVE2D-MODEL-ARCHIVE-DATA-0123456789');
        const zipSha = sha256Hex(zipPayload);
        const thumbPayload = Buffer.from('\x89PNG\r\n\x1a\nFAKE-THUMB');
        const thumbSha = sha256Hex(thumbPayload);
        const orphanPayload = Buffer.from('UNREFERENCED-ORPHAN-BLOB');
        const orphanSha = sha256Hex(orphanPayload);

        store.writeBlob(zipSha, zipPayload, 'application/zip');
        store.writeBlob(thumbSha, thumbPayload, 'image/png');
        store.writeBlob(orphanSha, orphanPayload, 'application/octet-stream');

        const baseTs = Date.now() - 5000;
        const push1 = store.push('pc-dev-1', [
          {
            id: 'blob:companion:blob:item:1',
            namespace: 'companion',
            updatedAt: baseTs,
            payload: {
              kind: 'companionBlob',
              blobKey: 'companion:blob:item:1',
              blobRef: `__rona_blob__:${zipSha}:application/zip`,
              mimeType: 'application/zip',
              byteLength: zipPayload.length,
            },
          },
          {
            id: 'kv:companion:avatars:index',
            namespace: 'companion',
            updatedAt: baseTs,
            payload: {
              kind: 'companionKv',
              kvKey: 'companion:avatars:index',
              value: [
                {
                  id: 'avatar-live2d-1',
                  name: '아로나 Live2D',
                  avatarType: 'live2d',
                  archiveBlobKey: 'companion:blob:item:1',
                  thumbnailBlobRef: `__rona_blob__:${thumbSha}:image/png`,
                },
              ],
            },
          },
        ]);

        assert.equal(push1.applied, 2);
        assert.equal(store.getStatus().counts.companion, 2);

        // Pull companion namespace incrementally
        const pulled = store.pull({ sinceCursor: 0, namespaces: ['companion'] });
        assert.equal(pulled.records.length, 2);

        // LWW: older update must be skipped; newer update wins
        const stalePush = store.push('mob-dev-2', [
          {
            id: 'kv:companion:avatars:index',
            namespace: 'companion',
            updatedAt: baseTs - 1000,
            payload: { kind: 'companionKv', kvKey: 'companion:avatars:index', value: [] },
          },
        ]);
        assert.equal(stalePush.skipped, 1);

        // GC with gracePeriodMs=0 must KEEP zipSha & thumbSha referenced by companion records, and DELETE orphanSha
        const refs = store.collectReferencedBlobHashes();
        assert.ok(refs.has(zipSha), 'companion archive blob must be referenced');
        assert.ok(refs.has(thumbSha), 'companion thumbnail blob must be referenced');
        assert.ok(!refs.has(orphanSha), 'orphan blob must not be referenced');

        const gc1 = store.gcOrphanBlobs({ gracePeriodMs: 0 });
        assert.equal(gc1.removed, 1);
        assert.equal(store.hasBlob(zipSha).exists, true);
        assert.equal(store.hasBlob(thumbSha).exists, true);
        assert.equal(store.hasBlob(orphanSha).exists, false);

        // Deletion tombstone for companion blob record
        const delTs = baseTs + 1000;
        const delPush = store.push('pc-dev-1', [
          {
            id: 'blob:companion:blob:item:1',
            namespace: 'companion',
            updatedAt: delTs,
            deleted: true,
            deletedAt: delTs,
          },
        ]);
        assert.equal(delPush.applied, 1);
        assert.equal(store.getStatus().counts.companion, 1);

        const afterDelPull = store.pull({ sinceCursor: push1.cursor, namespaces: ['companion'] });
        assert.equal(afterDelPull.records.length, 1);
        assert.equal(afterDelPull.records[0].deleted, true);
        assert.equal(afterDelPull.records[0].deletedAt, delTs);

        // Now zipSha is no longer referenced, so GC removes zipSha while keeping thumbSha
        const gc2 = store.gcOrphanBlobs({ gracePeriodMs: 0 });
        assert.equal(gc2.removed, 1);
        assert.equal(store.hasBlob(zipSha).exists, false);
        assert.equal(store.hasBlob(thumbSha).exists, true);

        await store.flush();
      } finally {
        store.dispose();
      }

      // Reload from disk and confirm companion records & tombstones persist cleanly
      const reloaded = new SyncStore(dir);
      try {
        assert.equal(reloaded.getStatus().counts.companion, 1);
        const all = reloaded.pull({ sinceCursor: 0, namespaces: ['companion'] });
        assert.equal(all.records.length, 2);
        const tomb = all.records.find((r) => r.id === 'blob:companion:blob:item:1');
        assert.equal(tomb?.deleted, true);
      } finally {
        reloaded.dispose();
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
