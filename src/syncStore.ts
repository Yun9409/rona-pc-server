import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readdirSync, readFileSync, renameSync, statSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import {
  SYNC_NAMESPACES,
  type SyncEventPayload,
  type SyncNamespace,
  type SyncPushChange,
  type SyncRecord,
} from './types';

interface SyncDiskState {
  schemaVersion: number;
  cursor: number;
  lastUpdatedAt: number;
  records: Record<SyncNamespace, Record<string, SyncRecord>>;
}

export interface SyncStatusSummary {
  ok: true;
  cursor: number;
  lastUpdatedAt: number;
  counts: Record<SyncNamespace, number> & { blobs: number };
}

export interface SyncPullResult {
  ok: true;
  cursor: number;
  sinceCursor: number;
  records: SyncRecord[];
}

export interface SyncPushResult {
  ok: true;
  cursor: number;
  applied: number;
  merged: number;
  skipped: number;
  records: SyncRecord[];
}

const SHA256_RE = /^[a-f0-9]{64}$/;

function isPlainObj(v: unknown): v is Record<string, unknown> {
  return Boolean(v) && typeof v === 'object' && !Array.isArray(v);
}

function emptyRecordsMap(): Record<SyncNamespace, Record<string, SyncRecord>> {
  return {
    characters: {},
    chats: {},
    ltm: {},
    presets: {},
    galleryMeta: {},
  };
}

function messageTimestamp(m: Record<string, unknown>, fallbackIndex: number): number {
  for (const k of ['timestamp', 'createdAt', 'updatedAt']) {
    const v = m[k];
    if (typeof v === 'number' && Number.isFinite(v)) return v;
    if (typeof v === 'string' && v.trim()) {
      const parsed = Date.parse(v);
      if (Number.isFinite(parsed)) return parsed;
    }
  }
  return fallbackIndex;
}

function messageUpdatedAt(m: Record<string, unknown>): number {
  for (const k of ['updatedAt', 'deletedAt', 'timestamp', 'createdAt']) {
    const v = m[k];
    if (typeof v === 'number' && Number.isFinite(v)) return v;
    if (typeof v === 'string' && v.trim()) {
      const parsed = Date.parse(v);
      if (Number.isFinite(parsed)) return parsed;
    }
  }
  return 0;
}

function isGreetingLikeMessage(m: Record<string, unknown>): boolean {
  const role = typeof m.role === 'string' ? m.role : '';
  if (role !== 'assistant') return false;
  const id = typeof m.id === 'string' ? m.id : '';
  const createdAt = typeof m.createdAt === 'string' ? m.createdAt.trim() : '';
  return (
    id.startsWith('init-') ||
    createdAt === '시작' ||
    (typeof m.greetingIndex === 'number' && Number.isFinite(m.greetingIndex))
  );
}

function dedupeGreetingMessages(messages: Record<string, unknown>[]): Record<string, unknown>[] {
  const out: Record<string, unknown>[] = [];
  const seenGreetingContents = new Set<string>();
  for (const m of messages) {
    const role = typeof m.role === 'string' ? m.role : '';
    const normContent = typeof m.content === 'string' ? m.content.trim() : '';
    const greetingLike = isGreetingLikeMessage(m);
    if (greetingLike && normContent) {
      if (seenGreetingContents.has(normContent)) continue;
      seenGreetingContents.add(normContent);
    }
    const prev = out[out.length - 1];
    if (
      prev &&
      role === 'assistant' &&
      prev.role === 'assistant' &&
      normContent &&
      typeof prev.content === 'string' &&
      prev.content.trim() === normContent &&
      (greetingLike || isGreetingLikeMessage(prev))
    ) {
      continue;
    }
    out.push(m);
  }
  return out;
}

/**
 * 채팅 세션 payload를 충돌 안전 병합합니다:
 * - 메시지 ID 단위 append-only 합집합 병합 (PC와 모바일에서 번갈아 채팅해도 메시지 유실 0건)
 * - 동일 메시지 ID의 수정/삭제(deletedAt)만 updatedAt/deletedAt 기준 LWW 처리
 * - 기기별 init-* 첫인사 말풍선 중복 증식 자동 정리
 */
export function mergeChatPayload(
  existingPayload: unknown,
  incomingPayload: unknown,
  existingUpdatedAt: number,
  incomingUpdatedAt: number
): unknown {
  if (!isPlainObj(existingPayload) || !isPlainObj(incomingPayload)) {
    return incomingUpdatedAt >= existingUpdatedAt ? incomingPayload : existingPayload;
  }
  const exMsgs = Array.isArray(existingPayload.messages) ? existingPayload.messages : null;
  const inMsgs = Array.isArray(incomingPayload.messages) ? incomingPayload.messages : null;

  const baseMeta =
    incomingUpdatedAt >= existingUpdatedAt
      ? { ...existingPayload, ...incomingPayload }
      : { ...incomingPayload, ...existingPayload };

  if (!exMsgs && !inMsgs) {
    return baseMeta;
  }

  const byId = new Map<string, { msg: Record<string, unknown>; order: number }>();
  let orderCounter = 0;

  const ingest = (list: unknown[] | null) => {
    if (!list) return;
    for (const raw of list) {
      if (!isPlainObj(raw)) continue;
      const id = typeof raw.id === 'string' && raw.id.trim() ? raw.id.trim() : `anon-${orderCounter}`;
      const prev = byId.get(id);
      if (!prev) {
        byId.set(id, { msg: { ...raw, id }, order: orderCounter++ });
        continue;
      }
      const prevTs = messageUpdatedAt(prev.msg);
      const nextTs = messageUpdatedAt(raw);
      const prevDeleted = typeof prev.msg.deletedAt === 'number' && prev.msg.deletedAt > 0 ? prev.msg.deletedAt : 0;
      const nextDeleted = typeof raw.deletedAt === 'number' && raw.deletedAt > 0 ? raw.deletedAt : 0;
      if (nextDeleted > prevDeleted && nextDeleted >= prevTs) {
        byId.set(id, { msg: { ...prev.msg, ...raw, id }, order: prev.order });
      } else if (nextTs >= prevTs && !(prevDeleted > nextTs)) {
        byId.set(id, { msg: { ...prev.msg, ...raw, id }, order: prev.order });
      }
    }
  };

  ingest(exMsgs);
  ingest(inMsgs);

  const mergedMessages = dedupeGreetingMessages(
    Array.from(byId.values())
      .sort((a, b) => {
        const ta = messageTimestamp(a.msg, a.order);
        const tb = messageTimestamp(b.msg, b.order);
        if (ta !== tb) return ta - tb;
        return a.order - b.order;
      })
      .map((entry) => entry.msg)
  );

  return {
    ...baseMeta,
    messages: mergedMessages,
  };
}

export function isValidSyncNamespace(v: unknown): v is SyncNamespace {
  return typeof v === 'string' && (SYNC_NAMESPACES as readonly string[]).includes(v);
}

export function isValidBlobHash(sha256: string): boolean {
  return SHA256_RE.test((sha256 || '').trim().toLowerCase());
}

export class SyncStore {
  readonly syncDir: string;
  readonly stateFile: string;
  readonly blobsDir: string;
  private state: SyncDiskState;
  private readonly listeners = new Set<(event: SyncEventPayload) => void>();

  constructor(syncDir: string) {
    this.syncDir = path.resolve(syncDir);
    this.stateFile = path.join(this.syncDir, 'state.json');
    this.blobsDir = path.join(this.syncDir, 'blobs');
    mkdirSync(this.syncDir, { recursive: true });
    mkdirSync(this.blobsDir, { recursive: true });
    this.state = this.loadState();
  }

  private loadState(): SyncDiskState {
    if (!existsSync(this.stateFile)) {
      return {
        schemaVersion: 1,
        cursor: 0,
        lastUpdatedAt: 0,
        records: emptyRecordsMap(),
      };
    }
    try {
      const parsed = JSON.parse(readFileSync(this.stateFile, 'utf8')) as Partial<SyncDiskState>;
      const records = emptyRecordsMap();
      if (parsed.records && typeof parsed.records === 'object') {
        for (const ns of SYNC_NAMESPACES) {
          const bucket = (parsed.records as Record<string, unknown>)[ns];
          if (isPlainObj(bucket)) {
            for (const [id, rec] of Object.entries(bucket)) {
              if (!isPlainObj(rec)) continue;
              const deletedAtVal =
                typeof rec.deletedAt === 'number' && rec.deletedAt > 0
                  ? rec.deletedAt
                  : rec.deleted === true
                    ? (typeof rec.updatedAt === 'number' && rec.updatedAt > 0 ? rec.updatedAt : 1)
                    : undefined;
              records[ns][id] = {
                id,
                namespace: ns,
                updatedAt: typeof rec.updatedAt === 'number' ? rec.updatedAt : 0,
                ...(deletedAtVal ? { deleted: true, deletedAt: deletedAtVal } : {}),
                deviceId: typeof rec.deviceId === 'string' ? rec.deviceId : 'unknown',
                cursor: typeof rec.cursor === 'number' ? rec.cursor : 0,
                payload: deletedAtVal ? null : rec.payload,
              };
            }
          }
        }
      }
      return {
        schemaVersion: 1,
        cursor: typeof parsed.cursor === 'number' && Number.isFinite(parsed.cursor) ? parsed.cursor : 0,
        lastUpdatedAt: typeof parsed.lastUpdatedAt === 'number' && Number.isFinite(parsed.lastUpdatedAt) ? parsed.lastUpdatedAt : 0,
        records,
      };
    } catch {
      return {
        schemaVersion: 1,
        cursor: 0,
        lastUpdatedAt: 0,
        records: emptyRecordsMap(),
      };
    }
  }

  private persist(): void {
    mkdirSync(this.syncDir, { recursive: true });
    const tmp = `${this.stateFile}.tmp`;
    writeFileSync(tmp, JSON.stringify(this.state, null, 2), 'utf8');
    renameSync(tmp, this.stateFile);
  }

  subscribe(listener: (event: SyncEventPayload) => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  private emit(event: SyncEventPayload): void {
    for (const fn of this.listeners) {
      try {
        fn(event);
      } catch {
        /* 구독자 콜백 오류 무시 */
      }
    }
  }

  getStatus(): SyncStatusSummary {
    const counts = {
      characters: 0,
      chats: 0,
      ltm: 0,
      presets: 0,
      galleryMeta: 0,
      blobs: 0,
    };
    for (const ns of SYNC_NAMESPACES) {
      for (const rec of Object.values(this.state.records[ns])) {
        if (!rec.deletedAt) counts[ns] += 1;
      }
    }
    try {
      counts.blobs = readdirSync(this.blobsDir).filter((n) => SHA256_RE.test(n)).length;
    } catch {
      counts.blobs = 0;
    }
    return {
      ok: true,
      cursor: this.state.cursor,
      lastUpdatedAt: this.state.lastUpdatedAt,
      counts,
    };
  }

  pull(opts: { sinceCursor?: number; namespaces?: SyncNamespace[] } = {}): SyncPullResult {
    const sinceCursor =
      typeof opts.sinceCursor === 'number' && Number.isFinite(opts.sinceCursor) && opts.sinceCursor >= 0
        ? Math.trunc(opts.sinceCursor)
        : 0;
    const nsList =
      Array.isArray(opts.namespaces) && opts.namespaces.length > 0
        ? opts.namespaces.filter(isValidSyncNamespace)
        : [...SYNC_NAMESPACES];

    const records: SyncRecord[] = [];
    for (const ns of nsList) {
      for (const rec of Object.values(this.state.records[ns])) {
        if (rec.cursor > sinceCursor) {
          records.push(rec);
        }
      }
    }
    records.sort((a, b) => a.cursor - b.cursor);
    return {
      ok: true,
      cursor: this.state.cursor,
      sinceCursor,
      records,
    };
  }

  push(deviceId: string, changes: SyncPushChange[]): SyncPushResult {
    const cleanDevice = (deviceId || '').trim() || 'unknown';
    if (!Array.isArray(changes) || changes.length === 0) {
      return {
        ok: true,
        cursor: this.state.cursor,
        applied: 0,
        merged: 0,
        skipped: 0,
        records: [],
      };
    }

    let applied = 0;
    let merged = 0;
    let skipped = 0;
    const touchedNamespaces = new Set<SyncNamespace>();
    const outRecords: SyncRecord[] = [];
    const now = Date.now();

    for (const raw of changes) {
      if (!raw || typeof raw !== 'object') {
        skipped += 1;
        continue;
      }
      if (!isValidSyncNamespace(raw.namespace)) {
        skipped += 1;
        continue;
      }
      const id = typeof raw.id === 'string' ? raw.id.trim() : '';
      if (!id || id.length > 256) {
        skipped += 1;
        continue;
      }
      const incomingUpdatedAt =
        typeof raw.updatedAt === 'number' && Number.isFinite(raw.updatedAt) && raw.updatedAt > 0
          ? Math.round(raw.updatedAt)
          : now;
      const incomingDeletedAt =
        typeof raw.deletedAt === 'number' && Number.isFinite(raw.deletedAt) && raw.deletedAt > 0
          ? Math.round(raw.deletedAt)
          : raw.deleted === true
            ? Math.max(incomingUpdatedAt, now)
            : undefined;

      const bucket = this.state.records[raw.namespace];
      const existing = bucket[id];

      if (!existing) {
        this.state.cursor += 1;
        const created: SyncRecord = {
          id,
          namespace: raw.namespace,
          updatedAt: incomingDeletedAt ? Math.max(incomingUpdatedAt, incomingDeletedAt) : incomingUpdatedAt,
          ...(incomingDeletedAt ? { deleted: true, deletedAt: incomingDeletedAt } : {}),
          deviceId: cleanDevice,
          cursor: this.state.cursor,
          payload: incomingDeletedAt ? null : raw.payload,
        };
        bucket[id] = created;
        touchedNamespaces.add(raw.namespace);
        outRecords.push(created);
        applied += 1;
        continue;
      }

      // 명시적 삭제 tombstone 처리
      if (incomingDeletedAt) {
        const existingEffTs = Math.max(existing.updatedAt, existing.deletedAt || 0);
        if (incomingDeletedAt >= existingEffTs || !existing.deletedAt) {
          this.state.cursor += 1;
          const tombTs = Math.max(incomingDeletedAt, existingEffTs);
          const tomb: SyncRecord = {
            id,
            namespace: raw.namespace,
            updatedAt: tombTs,
            deleted: true,
            deletedAt: tombTs,
            deviceId: cleanDevice,
            cursor: this.state.cursor,
            payload: null,
          };
          bucket[id] = tomb;
          touchedNamespaces.add(raw.namespace);
          outRecords.push(tomb);
          applied += 1;
        } else {
          skipped += 1;
        }
        continue;
      }

      // 기존 tombstone보다 오래된 업데이트는 무시 (삭제 툼스톤 영구 우선)
      if (existing.deletedAt && incomingUpdatedAt <= existing.deletedAt) {
        skipped += 1;
        continue;
      }

      // chats 네임스페이스는 항상 메시지 ID 합집합 병합 (동시 채팅 유실 방지)
      if (raw.namespace === 'chats' && !existing.deletedAt) {
        const mergedPayload = mergeChatPayload(existing.payload, raw.payload, existing.updatedAt, incomingUpdatedAt);
        const changed = JSON.stringify(mergedPayload) !== JSON.stringify(existing.payload);
        if (!changed && incomingUpdatedAt <= existing.updatedAt) {
          skipped += 1;
          continue;
        }
        this.state.cursor += 1;
        const nextRec: SyncRecord = {
          id,
          namespace: 'chats',
          updatedAt: Math.max(existing.updatedAt, incomingUpdatedAt),
          deviceId: cleanDevice,
          cursor: this.state.cursor,
          payload: mergedPayload,
        };
        bucket[id] = nextRec;
        touchedNamespaces.add('chats');
        outRecords.push(nextRec);
        merged += 1;
        continue;
      }

      // characters / ltm / presets / galleryMeta: 엔티티 ID 단위 updatedAt LWW
      if (incomingUpdatedAt >= existing.updatedAt) {
        if (
          !existing.deletedAt &&
          incomingUpdatedAt === existing.updatedAt &&
          JSON.stringify(existing.payload) === JSON.stringify(raw.payload)
        ) {
          skipped += 1;
          continue;
        }
        this.state.cursor += 1;
        const nextRec: SyncRecord = {
          id,
          namespace: raw.namespace,
          updatedAt: incomingUpdatedAt,
          deviceId: cleanDevice,
          cursor: this.state.cursor,
          payload: raw.payload,
        };
        bucket[id] = nextRec;
        touchedNamespaces.add(raw.namespace);
        outRecords.push(nextRec);
        applied += 1;
      } else {
        skipped += 1;
      }
    }

    if (touchedNamespaces.size > 0) {
      this.state.lastUpdatedAt = now;
      this.persist();
      this.emit({
        cursor: this.state.cursor,
        namespaces: Array.from(touchedNamespaces),
        deviceId: cleanDevice,
        updatedAt: now,
      });
    }

    return {
      ok: true,
      cursor: this.state.cursor,
      applied,
      merged,
      skipped,
      records: outRecords,
    };
  }

  blobPath(sha256: string): string {
    const clean = sha256.trim().toLowerCase();
    if (!isValidBlobHash(clean)) {
      throw new Error('올바르지 않은 SHA-256 해시 형식입니다.');
    }
    return path.join(this.blobsDir, clean);
  }

  hasBlob(sha256: string): { exists: boolean; sizeBytes: number } {
    const clean = sha256.trim().toLowerCase();
    if (!isValidBlobHash(clean)) return { exists: false, sizeBytes: 0 };
    const file = path.join(this.blobsDir, clean);
    if (!existsSync(file)) return { exists: false, sizeBytes: 0 };
    try {
      const st = statSync(file);
      return { exists: st.isFile(), sizeBytes: st.size };
    } catch {
      return { exists: false, sizeBytes: 0 };
    }
  }

  readBlob(sha256: string): { buffer: Buffer; mimeType: string } | null {
    const clean = sha256.trim().toLowerCase();
    if (!isValidBlobHash(clean)) return null;
    const file = path.join(this.blobsDir, clean);
    if (!existsSync(file)) return null;
    const buffer = readFileSync(file);
    let mimeType = 'application/octet-stream';
    const metaFile = `${file}.meta.json`;
    if (existsSync(metaFile)) {
      try {
        const meta = JSON.parse(readFileSync(metaFile, 'utf8')) as { mimeType?: string };
        if (meta.mimeType) mimeType = meta.mimeType;
      } catch {
        /* 기본 MIME 사용 */
      }
    }
    return { buffer, mimeType };
  }

  writeBlob(
    expectedSha256: string,
    data: Buffer,
    mimeType = 'application/octet-stream'
  ): { ok: true; sha256: string; deduplicated: boolean; sizeBytes: number } {
    const clean = expectedSha256.trim().toLowerCase();
    if (!isValidBlobHash(clean)) {
      throw new Error('올바르지 않은 SHA-256 해시 형식입니다.');
    }
    const actual = createHash('sha256').update(data).digest('hex');
    if (actual !== clean) {
      throw new Error(`바이너리 SHA-256 불일치: 기대=${clean.slice(0, 12)}, 실제=${actual.slice(0, 12)}`);
    }
    mkdirSync(this.blobsDir, { recursive: true });
    const file = path.join(this.blobsDir, clean);
    if (existsSync(file)) {
      return { ok: true, sha256: clean, deduplicated: true, sizeBytes: statSync(file).size };
    }
    const tmp = `${file}.tmp`;
    writeFileSync(tmp, data);
    renameSync(tmp, file);
    writeFileSync(`${file}.meta.json`, JSON.stringify({ sha256: clean, mimeType, sizeBytes: data.length }), 'utf8');
    return { ok: true, sha256: clean, deduplicated: false, sizeBytes: data.length };
  }
}
