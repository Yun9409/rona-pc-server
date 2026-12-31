import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync, mkdtempSync, rmSync, utimesSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { after, describe, it } from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '..');
const { SyncStore } = await import(pathToFileURL(path.join(repoRoot, 'dist', 'lib.mjs')).href);

const tmpDir = mkdtempSync(path.join(os.tmpdir(), 'rona-sync-avatar-guard-'));
after(() => {
  rmSync(tmpDir, { recursive: true, force: true });
});

const IMG_PNG = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';
const IMG_WEBP = 'data:image/webp;base64,UklGRh4AAABXRUJQVlA4TBEAAAAvAAAAAAfQ//73v/+BiOh/AAA=';

describe('Batch 25: SyncStore server-side character avatar guard & __rona_blob__ GC protection', () => {
  it('never overwrites a live server avatar or __rona_blob__ reference with empty/corrupt incoming avatar', () => {
    const store = new SyncStore(path.join(tmpDir, 'sync-1'));
    const blobBytes = Buffer.from('fake-avatar-png-payload');
    const blobSha = createHash('sha256').update(blobBytes).digest('hex');
    store.writeBlob(blobSha, blobBytes, 'image/png');
    const validBlobRef = `__rona_blob__:${blobSha}:image/png`;

    // 1) Initial push with valid data:image avatar and another with valid __rona_blob__ ref
    store.push('pc-hub', [
      {
        id: 'char:char-data-1',
        namespace: 'characters',
        updatedAt: 10_000,
        payload: {
          kind: 'character',
          data: { id: 'char-data-1', name: '아로나', avatar: IMG_PNG, description: '초기 설명' },
        },
      },
      {
        id: 'char:char-blob-1',
        namespace: 'characters',
        updatedAt: 10_000,
        payload: {
          kind: 'character',
          data: { id: 'char-blob-1', name: '프라나', avatar: validBlobRef, description: '블롭 설명' },
        },
      },
    ]);

    // 2) Newer push from another device with empty/broken avatars must preserve existing live avatars
    store.push('mobile-broken', [
      {
        id: 'char:char-data-1',
        namespace: 'characters',
        updatedAt: 20_000,
        payload: {
          kind: 'character',
          data: { id: 'char-data-1', name: '아로나', avatar: '', description: '텍스트 수정' },
        },
      },
      {
        id: 'char:char-blob-1',
        namespace: 'characters',
        updatedAt: 20_000,
        payload: {
          kind: 'character',
          data: { id: 'char-blob-1', name: '프라나', avatar: '__rona_blob__:corrupt', description: '블롭 텍스트 수정' },
        },
      },
    ]);

    const pulled = store.pull({ sinceCursor: 0, namespaces: ['characters'] });
    const recData = pulled.records.find((r) => r.id === 'char:char-data-1');
    const recBlob = pulled.records.find((r) => r.id === 'char:char-blob-1');
    assert.ok(recData && recBlob);
    assert.equal(recData.payload.data.description, '텍스트 수정');
    assert.equal(recData.payload.data.avatar, IMG_PNG, 'empty incoming avatar must not clobber live data:image avatar');
    assert.equal(recBlob.payload.data.description, '블롭 텍스트 수정');
    assert.equal(recBlob.payload.data.avatar, validBlobRef, 'corrupt incoming token must not clobber live __rona_blob__ ref');

    // 3) Valid replacement avatar DOES update cleanly
    store.push('pc-hub', [
      {
        id: 'char:char-data-1',
        namespace: 'characters',
        updatedAt: 30_000,
        payload: {
          kind: 'character',
          data: { id: 'char-data-1', name: '아로나', avatar: IMG_WEBP, description: '아바타 교체' },
        },
      },
    ]);
    const pulled2 = store.pull({ sinceCursor: 0, namespaces: ['characters'] });
    const recUpdated = pulled2.records.find((r) => r.id === 'char:char-data-1');
    assert.equal(recUpdated.payload.data.avatar, IMG_WEBP);

    // 4) Orphan blob GC recognizes __rona_blob__:<sha256>:<mime> and keeps referenced avatar blob alive
    const blobFile = store.blobPath(blobSha);
    const oldTime = new Date(Date.now() - 48 * 60 * 60 * 1000);
    utimesSync(blobFile, oldTime, oldTime);
    const gcRes = store.gcOrphanBlobs({ gracePeriodMs: 1000 });
    assert.equal(gcRes.removed, 0);
    assert.equal(existsSync(blobFile), true, 'blob referenced via __rona_blob__: must survive GC');
    store.dispose();
  });
});
