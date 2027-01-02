import { createHash, randomBytes } from 'node:crypto';
import {
  copyFileSync,
  createReadStream,
  createWriteStream,
  existsSync,
  mkdirSync,
  promises as fsp,
  readdirSync,
  readFileSync,
  renameSync,
  statSync,
  unlinkSync,
  writeFileSync,
  type ReadStream,
} from 'node:fs';
import path from 'node:path';
import type { Readable } from 'node:stream';
import {
  SYNC_NAMESPACES,
  type SyncDeletionEvent,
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
const INLINE_BLOB_TOKEN_RE = /^__rona_blob__:([a-f0-9]{64})(?::.*)?$/i;
const SERVER_UNHYDRATED_AVATAR_RE =
  /^(?:__?idb(?:_avatar|_media|_asset)?__?|idb:\/\/|idb:|unhydrated|pending|null|undefined|\[object\s+object\]|about:blank)/i;
const SERVER_VALID_AVATAR_SRC_RE =
  /^(?:data:image\/|blob:|https?:\/\/|\/|\.\.?\/|capacitor:\/\/|file:\/\/|asset:\/\/|app:\/\/|rona-desktop:\/\/)/i;

/**
 * Returns true if a character `avatar` value on the sync hub is either a valid
 * image URL/data URI or a well-formed `__rona_blob__:<64-hex>[:mime]` reference.
 */
export function isValidServerAvatarValue(value: unknown): value is string {
  if (typeof value !== 'string') return false;
  const trimmed = value.trim();
  if (!trimmed) return false;
  if (trimmed.startsWith('__rona_blob__:')) {
    return INLINE_BLOB_TOKEN_RE.test(trimmed);
  }
  if (SERVER_UNHYDRATED_AVATAR_RE.test(trimmed)) return false;
  return SERVER_VALID_AVATAR_SRC_RE.test(trimmed);
}

function readCharacterAvatarFromPayload(payload: unknown): {
  avatar: unknown;
  nestedInData: boolean;
} | null {
  if (!isPlainObj(payload)) return null;
  if (isPlainObj(payload.data)) {
    return { avatar: payload.data.avatar, nestedInData: true };
  }
  if ('avatar' in payload) {
    return { avatar: payload.avatar, nestedInData: false };
  }
  return null;
}

/**
 * Protects a live character avatar (valid URL/data URI or `__rona_blob__:<sha256>` ref)
 * stored on the sync hub from being overwritten by an incoming empty or corrupted avatar.
 */
export function guardIncomingCharacterAvatarPayload(
  existingPayload: unknown,
  incomingPayload: unknown,
  hasBlob?: (sha256: string) => boolean
): unknown {
  const existingInfo = readCharacterAvatarFromPayload(existingPayload);
  const incomingInfo = readCharacterAvatarFromPayload(incomingPayload);
  if (!existingInfo || !incomingInfo) return incomingPayload;
  if (!isValidServerAvatarValue(existingInfo.avatar)) return incomingPayload;

  const existingAvatar = existingInfo.avatar.trim();
  const incomingValid = isValidServerAvatarValue(incomingInfo.avatar);
  if (incomingValid) {
    // Also guard against a dangling incoming `__rona_blob__:<sha>` whose blob does not exist
    // when the server already holds a live data URI or an on-disk blob.
    if (hasBlob) {
      const incBlobMatch = INLINE_BLOB_TOKEN_RE.exec((incomingInfo.avatar as string).trim());
      if (incBlobMatch) {
        const incSha = incBlobMatch[1].toLowerCase();
        const exBlobMatch = INLINE_BLOB_TOKEN_RE.exec(existingAvatar);
        const existingLive = exBlobMatch ? hasBlob(exBlobMatch[1].toLowerCase()) : true;
        if (!hasBlob(incSha) && existingLive) {
          return applyPreservedCharacterAvatar(incomingPayload, existingAvatar, incomingInfo.nestedInData);
        }
      }
    }
    return incomingPayload;
  }

  return applyPreservedCharacterAvatar(incomingPayload, existingAvatar, incomingInfo.nestedInData);
}

function applyPreservedCharacterAvatar(
  incomingPayload: unknown,
  preservedAvatar: string,
  nestedInData: boolean
): unknown {
  if (!isPlainObj(incomingPayload)) return incomingPayload;
  if (nestedInData && isPlainObj(incomingPayload.data)) {
    return {
      ...incomingPayload,
      data: {
        ...incomingPayload.data,
        avatar: preservedAvatar,
      },
    };
  }
  return {
    ...incomingPayload,
    avatar: preservedAvatar,
  };
}

function isPlainObj(v: unknown): v is Record<string, unknown> {
  return Boolean(v) && typeof v === 'object' && !Array.isArray(v);
}

const FORBIDDEN_RECORD_IDS = new Set(['__proto__', 'constructor', 'prototype']);

function createNullBucket(): Record<string, SyncRecord> {
  return Object.create(null) as Record<string, SyncRecord>;
}

function emptyRecordsMap(): Record<SyncNamespace, Record<string, SyncRecord>> {
  return {
    characters: createNullBucket(),
    chats: createNullBucket(),
    ltm: createNullBucket(),
    presets: createNullBucket(),
    galleryMeta: createNullBucket(),
    risuData: createNullBucket(),
    companion: createNullBucket(),
    secrets: createNullBucket(),
  };
}

export interface SecretSyncEntry {
  value: string;
  updatedAt: number;
  clearedAt?: number;
}

export interface SecretsSyncPayload {
  kind: 'api_secrets_v1';
  entries: Record<string, SecretSyncEntry>;
}

/**
 * Non-Empty LWW (Last-Write-Wins) secret entry merge:
 * - An empty incoming value without an explicit `clearedAt` NEVER overwrites a non-empty value.
 * - A non-empty incoming value always fills an empty slot.
 * - Between two non-empty values, the higher `updatedAt` wins.
 * - An explicit `clearedAt` greater than the other entry's `updatedAt` clears the entry.
 */
export function mergeSecretsPayload(
  existingPayload: unknown,
  incomingPayload: unknown,
  existingUpdatedAt: number,
  incomingUpdatedAt: number
): SecretsSyncPayload {
  const readEntries = (raw: unknown, fallbackTs: number): Record<string, SecretSyncEntry> => {
    const out: Record<string, SecretSyncEntry> = {};
    if (!isPlainObj(raw)) return out;
    const src = isPlainObj(raw.entries) ? raw.entries : raw;
    for (const [key, item] of Object.entries(src)) {
      const k = key.trim();
      if (!k || k === 'kind' || k === 'entries') continue;
      if (typeof item === 'string') {
        const val = item.trim();
        if (val) out[k] = { value: val, updatedAt: fallbackTs };
        continue;
      }
      if (!isPlainObj(item)) continue;
      const val = typeof item.value === 'string' ? item.value.trim() : '';
      const ts =
        typeof item.updatedAt === 'number' && Number.isFinite(item.updatedAt) && item.updatedAt > 0
          ? Math.round(item.updatedAt)
          : fallbackTs;
      const clearedAt =
        typeof item.clearedAt === 'number' && Number.isFinite(item.clearedAt) && item.clearedAt > 0
          ? Math.round(item.clearedAt)
          : undefined;
      out[k] = clearedAt ? { value: val, updatedAt: ts, clearedAt } : { value: val, updatedAt: ts };
    }
    return out;
  };

  const ex = readEntries(existingPayload, existingUpdatedAt);
  const inc = readEntries(incomingPayload, incomingUpdatedAt);
  const keys = new Set([...Object.keys(ex), ...Object.keys(inc)]);
  const merged: Record<string, SecretSyncEntry> = {};

  for (const k of keys) {
    const a = ex[k];
    const b = inc[k];
    if (a && !b) {
      merged[k] = a;
      continue;
    }
    if (!a && b) {
      if (b.value || b.clearedAt) merged[k] = b;
      continue;
    }
    if (!a || !b) continue;

    // Explicit clear wins only when strictly newer than the non-empty entry
    const aCleared = Boolean(a.clearedAt && !a.value);
    const bCleared = Boolean(b.clearedAt && !b.value);
    if (bCleared && !aCleared) {
      merged[k] = (b.clearedAt || 0) >= a.updatedAt ? b : a;
      continue;
    }
    if (aCleared && !bCleared) {
      merged[k] = b.value && b.updatedAt > (a.clearedAt || 0) ? b : a;
      continue;
    }
    if (a.value && !b.value) {
      merged[k] = a;
      continue;
    }
    if (!a.value && b.value) {
      merged[k] = b;
      continue;
    }
    merged[k] = b.updatedAt >= a.updatedAt ? b : a;
  }

  return { kind: 'api_secrets_v1', entries: merged };
}

const LEGACY_MSG_ID_TS_RE = /^msg-(\d{13})(?:[-_].*)?$/;
const MIN_LEGACY_TS_MS = 1_577_836_800_000; // 2020-01-01T00:00:00Z
const MAX_LEGACY_TS_MS = 4_102_444_800_000; // 2100-01-01T00:00:00Z

export function inferLegacyMessageIdTimestampMs(id: unknown): number {
  if (typeof id !== 'string') return 0;
  const m = LEGACY_MSG_ID_TS_RE.exec(id.trim());
  if (!m) return 0;
  const parsed = Number(m[1]);
  if (!Number.isFinite(parsed) || parsed < MIN_LEGACY_TS_MS || parsed > MAX_LEGACY_TS_MS) {
    return 0;
  }
  return parsed;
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
  const inferred = inferLegacyMessageIdTimestampMs(m.id);
  if (inferred > 0) return inferred;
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
  return inferLegacyMessageIdTimestampMs(m.id);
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

const MAX_DELETED_MESSAGES_PER_SESSION = 500;

function readDeletedMessagesMap(payload: Record<string, unknown>): Record<string, number> {
  const out: Record<string, number> = {};
  const candidates: unknown[] = [payload.deletedMessages];
  if (isPlainObj(payload.session)) {
    candidates.push(payload.session.deletedMessages);
  }
  for (const cand of candidates) {
    if (!isPlainObj(cand)) continue;
    for (const [rawId, rawTs] of Object.entries(cand)) {
      const id = rawId.trim();
      const ts = typeof rawTs === 'number' && Number.isFinite(rawTs) && rawTs > 0 ? Math.round(rawTs) : 0;
      if (id && ts > 0) {
        out[id] = Math.max(out[id] || 0, ts);
      }
    }
  }
  return out;
}

function readClearedBeforeTs(payload: Record<string, unknown>): number {
  const top =
    typeof payload.clearedBeforeTs === 'number' && Number.isFinite(payload.clearedBeforeTs) && payload.clearedBeforeTs > 0
      ? Math.round(payload.clearedBeforeTs)
      : 0;
  const nested =
    isPlainObj(payload.session) &&
    typeof payload.session.clearedBeforeTs === 'number' &&
    Number.isFinite(payload.session.clearedBeforeTs) &&
    payload.session.clearedBeforeTs > 0
      ? Math.round(payload.session.clearedBeforeTs)
      : 0;
  return Math.max(top, nested);
}

function trimDeletedMessagesMap(
  map: Record<string, number>,
  maxEntries = MAX_DELETED_MESSAGES_PER_SESSION
): Record<string, number> {
  const entries = Object.entries(map).filter(
    ([id, ts]) => Boolean(id) && typeof ts === 'number' && Number.isFinite(ts) && ts > 0
  );
  if (entries.length <= maxEntries) {
    return Object.fromEntries(entries);
  }
  entries.sort((a, b) => b[1] - a[1]);
  return Object.fromEntries(entries.slice(0, maxEntries));
}

function canChatPayloadsBeIdentical(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  if (!isPlainObj(a) || !isPlainObj(b)) return false;
  const aMsgs = Array.isArray(a.messages) ? a.messages : null;
  const bMsgs = Array.isArray(b.messages) ? b.messages : null;
  if (Boolean(aMsgs) !== Boolean(bMsgs)) return false;
  if (aMsgs && bMsgs) {
    if (aMsgs.length !== bMsgs.length) return false;
    if (aMsgs.length > 0) {
      const aFirst = aMsgs[0];
      const bFirst = bMsgs[0];
      const aLast = aMsgs[aMsgs.length - 1];
      const bLast = bMsgs[bMsgs.length - 1];
      if (isPlainObj(aFirst) && isPlainObj(bFirst)) {
        if (aFirst.id !== bFirst.id || aFirst.updatedAt !== bFirst.updatedAt) return false;
      }
      if (isPlainObj(aLast) && isPlainObj(bLast)) {
        if (
          aLast.id !== bLast.id ||
          aLast.updatedAt !== bLast.updatedAt ||
          aLast.content !== bLast.content
        ) {
          return false;
        }
      }
    }
  }
  if (readClearedBeforeTs(a) !== readClearedBeforeTs(b)) return false;
  const aDel = isPlainObj(a.deletedMessages) ? Object.keys(a.deletedMessages).length : 0;
  const bDel = isPlainObj(b.deletedMessages) ? Object.keys(b.deletedMessages).length : 0;
  if (aDel !== bDel) return false;
  return true;
}

/**
 * 채팅 세션 payload를 충돌 안전 병합합니다:
 * - 메시지 ID 단위 합집합 병합 + deletedMessages / clearedBeforeTs 기준 LWW 삭제 반영
 * - 동일 메시지 ID의 수정/삭제는 updatedAt/deletedMessages 기준 최신 시각 우선(LWW)
 * - 기기별 init-* 첫인사 말풍선 중복 증식 자동 정리
 */
export function mergeChatPayload(
  existingPayload: unknown,
  incomingPayload: unknown,
  existingUpdatedAt: number,
  incomingUpdatedAt: number
): unknown {
  if (existingPayload === incomingPayload) {
    return existingPayload;
  }
  if (!isPlainObj(existingPayload) || !isPlainObj(incomingPayload)) {
    return incomingUpdatedAt >= existingUpdatedAt ? incomingPayload : existingPayload;
  }
  const exMsgs = Array.isArray(existingPayload.messages) ? existingPayload.messages : null;
  const inMsgs = Array.isArray(incomingPayload.messages) ? incomingPayload.messages : null;

  const baseMeta =
    incomingUpdatedAt >= existingUpdatedAt
      ? { ...existingPayload, ...incomingPayload }
      : { ...incomingPayload, ...existingPayload };

  const mergedDeletedMessages = readDeletedMessagesMap(existingPayload);
  for (const [id, ts] of Object.entries(readDeletedMessagesMap(incomingPayload))) {
    mergedDeletedMessages[id] = Math.max(mergedDeletedMessages[id] || 0, ts);
  }
  const mergedClearedBeforeTs = Math.max(
    readClearedBeforeTs(existingPayload),
    readClearedBeforeTs(incomingPayload)
  );

  if (!exMsgs && !inMsgs) {
    return baseMeta;
  }

  const byId = new Map<string, { msg: Record<string, unknown>; order: number }>();
  let orderCounter = 0;

  const ingest = (list: unknown[] | null) => {
    if (!list) return;
    let anonIndex = 0;
    for (const raw of list) {
      if (!isPlainObj(raw)) continue;
      let id = typeof raw.id === 'string' && raw.id.trim() ? raw.id.trim() : '';
      if (!id) {
        const rolePart = typeof raw.role === 'string' ? raw.role.trim() : 'msg';
        const tsPart = messageTimestamp(raw, 0);
        const textPart = typeof raw.text === 'string' ? raw.text.slice(0, 48) : typeof raw.content === 'string' ? raw.content.slice(0, 48) : '';
        const digest = createHash('sha1').update(`${rolePart}|${tsPart}|${textPart}`).digest('hex').slice(0, 12);
        id = `anon-${digest}-${anonIndex++}`;
      }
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

  const surviving: Array<{ msg: Record<string, unknown>; order: number }> = [];
  for (const [id, entry] of byId.entries()) {
    const msgTs = messageUpdatedAt(entry.msg) || messageTimestamp(entry.msg, 0);
    const delTs = mergedDeletedMessages[id] || 0;
    if (delTs > 0) {
      if (delTs >= msgTs) {
        continue;
      }
      delete mergedDeletedMessages[id];
    }
    if (
      mergedClearedBeforeTs > 0 &&
      !isGreetingLikeMessage(entry.msg) &&
      msgTs > 0 &&
      msgTs <= mergedClearedBeforeTs
    ) {
      continue;
    }
    surviving.push(entry);
  }

  const mergedMessages = dedupeGreetingMessages(
    surviving
      .sort((a, b) => {
        const ta = messageTimestamp(a.msg, a.order);
        const tb = messageTimestamp(b.msg, b.order);
        if (ta !== tb) return ta - tb;
        return a.order - b.order;
      })
      .map((entry) => entry.msg)
  );

  const trimmedDeleted = trimDeletedMessagesMap(mergedDeletedMessages);
  const hasDeleted = Object.keys(trimmedDeleted).length > 0;
  const out: Record<string, unknown> = {
    ...baseMeta,
    messages: mergedMessages,
  };
  if (hasDeleted) {
    out.deletedMessages = trimmedDeleted;
  } else {
    delete out.deletedMessages;
  }
  if (mergedClearedBeforeTs > 0) {
    out.clearedBeforeTs = mergedClearedBeforeTs;
  } else {
    delete out.clearedBeforeTs;
  }
  if (isPlainObj(out.session)) {
    const nextSession: Record<string, unknown> = { ...out.session };
    if (hasDeleted) {
      nextSession.deletedMessages = trimmedDeleted;
    } else {
      delete nextSession.deletedMessages;
    }
    if (mergedClearedBeforeTs > 0) {
      nextSession.clearedBeforeTs = mergedClearedBeforeTs;
    } else {
      delete nextSession.clearedBeforeTs;
    }
    out.session = nextSession;
  }
  return out;
}

function strField(obj: Record<string, unknown>, key: string): string {
  const v = obj[key];
  return typeof v === 'string' ? v.trim() : '';
}

function isDefaultPersonaData(data: Record<string, unknown>): boolean {
  const name = strField(data, 'name');
  const memo = strField(data, 'memo');
  const desc = strField(data, 'description');
  const isDefaultName = name === '' || name === '사용자' || name === 'User';
  const isDefaultMemo = memo === '' || memo === '기본 프로필' || memo === 'Default Profile';
  return isDefaultName && isDefaultMemo && !desc;
}

function isDefaultCharacterData(id: string, data: Record<string, unknown>): boolean {
  const charId = strField(data, 'id') || (id.startsWith('char:') ? id.slice(5) : id);
  const name = strField(data, 'name');
  if (charId === 'char-aria-01' || name === '아리아 (샘플 캐릭터)') {
    const desc = strField(data, 'description');
    const creator = strField(data, 'creator');
    const subtitle = strField(data, 'subtitle');
    const looksDefaultName = name === '' || name === '아리아' || name === '아리아 (샘플 캐릭터)';
    const looksDefaultDesc =
      !desc || desc.startsWith('심야 도서관 열람실에서 이야기를 나누는 차분하고 재치 있는 대화 파트너');
    const looksDefaultMeta =
      (!creator || creator === 'RONA') &&
      (!subtitle || subtitle.includes('RisuAI 채팅 테스트용 기본 카드'));
    return looksDefaultName && looksDefaultDesc && looksDefaultMeta;
  }
  if (name === '새 캐릭터') {
    const desc = strField(data, 'description');
    const personality = strField(data, 'personality');
    const scenario = strField(data, 'scenario');
    const firstMessage = strField(data, 'firstMessage');
    return !desc && !personality && !scenario && !firstMessage;
  }
  return false;
}

function isDefaultAgentData(id: string, data: Record<string, unknown>): boolean {
  const agentId = strField(data, 'id') || (id.startsWith('agent:') ? id.slice(6) : id);
  if (agentId !== 'agent-story-assistant') return false;
  const name = strField(data, 'name');
  const desc = strField(data, 'description');
  return (
    name === '로어북·기억 보조 에이전트' &&
    (!desc || desc.includes('캐릭터 설정과 문맥을 정밀하게 유지하는 기본 에이전트'))
  );
}

function isDefaultSkillData(id: string, data: Record<string, unknown>): boolean {
  const skillId = strField(data, 'id') || (id.startsWith('skill:') ? id.slice(6) : id);
  const name = strField(data, 'name');
  if (skillId === 'skill-lore-keeper') {
    return name === '로어북 정합성 검수';
  }
  if (skillId === 'skill-scene-director') {
    return name === '시네마틱 장면 묘사';
  }
  return false;
}

const DEFAULT_HYPA_PRESET_SIGNATURES: Record<
  string,
  { name: string; promptPrefix: string; interval: number; maxTokens: number }
> = {
  'hypa-balanced': {
    name: '균형 요약',
    promptPrefix: '대화의 핵심 사건, 인물 간 감정·관계 변화, 약속, 중요한 사실만 간결하고 정확하게 한국어로 요약하세요.',
    interval: 6,
    maxTokens: 1200,
  },
  'hypa-story': {
    name: '장편 서사',
    promptPrefix: '장편 소설의 연속성을 위해 장소·시간 흐름, 인물 성격/비밀, 복선, 감정선 변화를 빠짐없이 구조화해 요약하세요.',
    interval: 8,
    maxTokens: 2000,
  },
  'hypa-battery': {
    name: '배터리 절약',
    promptPrefix: '중요한 사실과 관계 변화만 2~3문장으로 아주 간결하게 요약하세요.',
    interval: 12,
    maxTokens: 800,
  },
};

function isDefaultHypaPresetData(id: string, data: Record<string, unknown>): boolean {
  const presetId = strField(data, 'id') || (id.startsWith('hypa-preset:') ? id.slice(12) : id);
  const sig = DEFAULT_HYPA_PRESET_SIGNATURES[presetId];
  if (!sig) return false;
  const name = strField(data, 'name');
  const prompt = strField(data, 'summaryPrompt');
  const interval = typeof data.summaryIntervalTurns === 'number' ? data.summaryIntervalTurns : sig.interval;
  const maxTokens = typeof data.maxInjectTokens === 'number' ? data.maxInjectTokens : sig.maxTokens;
  const matchesName = !name || name === sig.name;
  const matchesPrompt = !prompt || prompt === sig.promptPrefix;
  return matchesName && matchesPrompt && interval === sig.interval && maxTokens === sig.maxTokens;
}

/**
 * 미수정 기본 플레이스홀더 레코드(새 기기의 기본 페르소나/프로필/샘플 캐릭터/기본 에이전트·스킬/기본 하이파 프리셋)를 판별합니다.
 */
export function isUnmodifiedDefaultPlaceholderRecord(
  namespace: SyncNamespace,
  id: string,
  payload: unknown
): boolean {
  if (!isPlainObj(payload)) return false;
  const kind = strField(payload, 'kind');
  const data = isPlainObj(payload.data) ? payload.data : payload;

  if (namespace === 'characters') {
    if (kind === 'persona' || id.startsWith('persona:')) {
      return isDefaultPersonaData(data);
    }
    if (kind === 'userProfile' || id === 'user-profile:active') {
      const activeId = strField(payload, 'activePersonaId');
      const userName = strField(payload, 'userName');
      const isDefaultActive = !activeId || activeId === 'persona-default' || activeId === 'default';
      const isDefaultUserName = userName === '' || userName === '사용자' || userName === 'User';
      return isDefaultActive && isDefaultUserName;
    }
    if (kind === 'character' || id.startsWith('char:')) {
      return isDefaultCharacterData(id, data);
    }
  }

  if (namespace === 'presets') {
    if (kind === 'customAgent' || id.startsWith('agent:')) {
      return isDefaultAgentData(id, data);
    }
    if (kind === 'customSkill' || id.startsWith('skill:')) {
      return isDefaultSkillData(id, data);
    }
    if (kind === 'agentBindings' || id === 'agent-bindings:active') {
      if (payload.explicit === true) return false;
      return !strField(payload, 'activeChatAgentId') && !strField(payload, 'activeWorkshopAgentId');
    }
  }

  if (namespace === 'ltm') {
    if (kind === 'hypaPreset' || id.startsWith('hypa-preset:')) {
      return isDefaultHypaPresetData(id, data);
    }
    if (kind === 'hypaActive' || id === 'hypa-settings:active') {
      if (payload.explicit === true) return false;
      const activeId = strField(payload, 'activeHypaPresetId');
      return !activeId || activeId === 'hypa-balanced';
    }
  }

  return false;
}

export function isValidSyncNamespace(v: unknown): v is SyncNamespace {
  return typeof v === 'string' && (SYNC_NAMESPACES as readonly string[]).includes(v);
}

export function isValidBlobHash(sha256: string): boolean {
  return SHA256_RE.test((sha256 || '').trim().toLowerCase());
}

export const MAX_FUTURE_CLOCK_SKEW_MS = 60_000;
export const DEFAULT_ORPHAN_BLOB_GRACE_MS = 24 * 60 * 60 * 1000;
const SYNC_PERSIST_DEBOUNCE_MS = 150;
const ORPHAN_BLOB_GC_INTERVAL_MS = 6 * 60 * 60 * 1000;
const TRANSIENT_FS_RENAME_CODES = new Set(['EBUSY', 'EPERM', 'EACCES', 'EAGAIN']);

const activeSyncStoreRefs = new Set<WeakRef<SyncStore>>();
let syncExitHookRegistered = false;

function registerSyncStoreForExitFlush(store: SyncStore): void {
  activeSyncStoreRefs.add(new WeakRef(store));
  if (syncExitHookRegistered) return;
  syncExitHookRegistered = true;
  process.on('exit', () => {
    for (const ref of activeSyncStoreRefs) {
      const target = ref.deref();
      if (!target) {
        activeSyncStoreRefs.delete(ref);
        continue;
      }
      try {
        target.flushSync();
      } catch {
        /* ignore exit flush error */
      }
    }
  });
}

function collectSha256Strings(value: unknown, out: Set<string>, depth = 0): void {
  if (depth > 16 || value === null || value === undefined) return;
  if (typeof value === 'string') {
    const trimmed = value.trim();
    if (trimmed.length === 64 && SHA256_RE.test(trimmed.toLowerCase())) {
      out.add(trimmed.toLowerCase());
      return;
    }
    if (trimmed.length === 71 && trimmed.toLowerCase().startsWith('sha256:')) {
      const hash = trimmed.slice(7).toLowerCase();
      if (SHA256_RE.test(hash)) out.add(hash);
      return;
    }
    const inlineBlobMatch = INLINE_BLOB_TOKEN_RE.exec(trimmed);
    if (inlineBlobMatch) {
      out.add(inlineBlobMatch[1].toLowerCase());
    }
    return;
  }
  if (Array.isArray(value)) {
    for (const item of value) {
      collectSha256Strings(item, out, depth + 1);
    }
    return;
  }
  if (typeof value === 'object') {
    for (const val of Object.values(value as Record<string, unknown>)) {
      collectSha256Strings(val, out, depth + 1);
    }
  }
}

export class SyncStore {
  readonly syncDir: string;
  readonly stateFile: string;
  readonly blobsDir: string;
  private state: SyncDiskState;
  private readonly listeners = new Set<(event: SyncEventPayload) => void>();
  private static readonly MAX_PAYLOAD_JSON_CACHE_ENTRIES = 512;
  private static readonly MAX_PAYLOAD_JSON_CACHE_CHARS = 256 * 1024;
  private readonly payloadJsonCache = new Map<string, string>();
  private persistTimer: NodeJS.Timeout | null = null;
  private persistInFlight: Promise<void> | null = null;
  private persistDirty = false;
  private gcTimer: NodeJS.Timeout | null = null;

  private cacheKey(ns: SyncNamespace, id: string): string {
    return `${ns}:${id}`;
  }

  private getCachedPayloadJson(ns: SyncNamespace, id: string, payload: unknown): string {
    const key = this.cacheKey(ns, id);
    const cached = this.payloadJsonCache.get(key);
    if (cached !== undefined) {
      this.payloadJsonCache.delete(key);
      this.payloadJsonCache.set(key, cached);
      return cached;
    }
    const serialized = JSON.stringify(payload);
    this.setCachedPayloadJson(ns, id, serialized);
    return serialized;
  }

  private setCachedPayloadJson(ns: SyncNamespace, id: string, serialized: string): void {
    const key = this.cacheKey(ns, id);
    if (serialized.length > SyncStore.MAX_PAYLOAD_JSON_CACHE_CHARS) {
      this.payloadJsonCache.delete(key);
      return;
    }
    if (this.payloadJsonCache.has(key)) {
      this.payloadJsonCache.delete(key);
    } else if (this.payloadJsonCache.size >= SyncStore.MAX_PAYLOAD_JSON_CACHE_ENTRIES) {
      const oldestKey = this.payloadJsonCache.keys().next().value as string | undefined;
      if (oldestKey !== undefined) {
        this.payloadJsonCache.delete(oldestKey);
      }
    }
    this.payloadJsonCache.set(key, serialized);
  }

  private clearCachedPayloadJson(ns: SyncNamespace, id: string): void {
    this.payloadJsonCache.delete(this.cacheKey(ns, id));
  }

  constructor(syncDir: string) {
    this.syncDir = path.resolve(syncDir);
    this.stateFile = path.join(this.syncDir, 'state.json');
    this.blobsDir = path.join(this.syncDir, 'blobs');
    mkdirSync(this.syncDir, { recursive: true });
    mkdirSync(this.blobsDir, { recursive: true });
    this.state = this.loadState();
    registerSyncStoreForExitFlush(this);
    this.gcTimer = setInterval(() => {
      try {
        this.gcOrphanBlobs();
      } catch {
        /* ignore periodic GC errors */
      }
    }, ORPHAN_BLOB_GC_INTERVAL_MS);
    this.gcTimer.unref();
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
              if (!id || FORBIDDEN_RECORD_IDS.has(id) || !isPlainObj(rec)) continue;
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
      try {
        if (existsSync(this.stateFile)) {
          const backupPath = `${this.stateFile}.corrupt.${Date.now()}.bak`;
          copyFileSync(this.stateFile, backupPath);
        }
      } catch {
        /* 백업 실패 시에도 서버 기동 유지 */
      }
      return {
        schemaVersion: 1,
        cursor: 0,
        lastUpdatedAt: 0,
        records: emptyRecordsMap(),
      };
    }
  }

  private makeUniqueTmpPath(targetFile: string): string {
    return `${targetFile}.${process.pid}.${Date.now()}.${randomBytes(4).toString('hex')}.tmp`;
  }

  private persist(): void {
    this.persistDirty = true;
    if (this.persistTimer) return;
    this.persistTimer = setTimeout(() => {
      this.persistTimer = null;
      void this.drainAsyncPersist();
    }, SYNC_PERSIST_DEBOUNCE_MS);
  }

  private drainAsyncPersist(): Promise<void> {
    if (this.persistInFlight) return this.persistInFlight;
    if (!this.persistDirty) return Promise.resolve();
    this.persistInFlight = (async () => {
      while (this.persistDirty) {
        this.persistDirty = false;
        const compactJson = JSON.stringify(this.state);
        const tmp = this.makeUniqueTmpPath(this.stateFile);
        try {
          await fsp.mkdir(this.syncDir, { recursive: true });
          await fsp.writeFile(tmp, compactJson, { encoding: 'utf8', mode: 0o600 });
          let renamed = false;
          for (let attempt = 0; attempt < 5; attempt += 1) {
            try {
              await fsp.rename(tmp, this.stateFile);
              renamed = true;
              break;
            } catch (err) {
              const code = (err as NodeJS.ErrnoException | null)?.code;
              if (!code || !TRANSIENT_FS_RENAME_CODES.has(code) || attempt === 4) {
                throw err;
              }
              await new Promise((r) => setTimeout(r, 25 * (attempt + 1)));
            }
          }
          if (!renamed) {
            throw new Error('sync state rename failed');
          }
        } catch {
          try {
            if (existsSync(tmp)) unlinkSync(tmp);
          } catch {
            /* ignore tmp cleanup error */
          }
        }
      }
    })().finally(() => {
      this.persistInFlight = null;
      if (this.persistDirty && !this.persistTimer) {
        void this.drainAsyncPersist();
      }
    });
    return this.persistInFlight;
  }

  async flush(): Promise<void> {
    if (this.persistTimer) {
      clearTimeout(this.persistTimer);
      this.persistTimer = null;
    }
    while (this.persistDirty || this.persistInFlight) {
      if (this.persistInFlight) {
        await this.persistInFlight;
      } else {
        await this.drainAsyncPersist();
      }
    }
  }

  flushSync(): void {
    if (this.persistTimer) {
      clearTimeout(this.persistTimer);
      this.persistTimer = null;
    }
    if (!this.persistDirty) return;
    this.persistDirty = false;
    mkdirSync(this.syncDir, { recursive: true });
    const tmp = this.makeUniqueTmpPath(this.stateFile);
    try {
      writeFileSync(tmp, JSON.stringify(this.state), { encoding: 'utf8', mode: 0o600 });
      renameSync(tmp, this.stateFile);
    } catch {
      try {
        if (existsSync(tmp)) unlinkSync(tmp);
      } catch {
        /* ignore tmp cleanup error */
      }
    }
  }

  dispose(): void {
    if (this.gcTimer) {
      clearInterval(this.gcTimer);
      this.gcTimer = null;
    }
    this.flushSync();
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
      risuData: 0,
      companion: 0,
      secrets: 0,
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
    const deletionEvents: SyncDeletionEvent[] = [];
    const outRecords: SyncRecord[] = [];
    const now = Date.now();

    const hasCustomPersonaInHub = (): boolean =>
      Object.values(this.state.records.characters).some(
        (rec) =>
          !rec.deletedAt &&
          (rec.id.startsWith('persona:') || rec.id === 'user-profile:active') &&
          !isUnmodifiedDefaultPlaceholderRecord('characters', rec.id, rec.payload)
      );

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
      if (!id || id.length > 256 || FORBIDDEN_RECORD_IDS.has(id)) {
        skipped += 1;
        continue;
      }
      const maxAllowedTs = now + MAX_FUTURE_CLOCK_SKEW_MS;
      const rawUpdatedAt =
        typeof raw.updatedAt === 'number' && Number.isFinite(raw.updatedAt) && raw.updatedAt > 0
          ? Math.round(raw.updatedAt)
          : now;
      const incomingUpdatedAt = rawUpdatedAt > maxAllowedTs ? now : rawUpdatedAt;
      const rawDeletedAt =
        typeof raw.deletedAt === 'number' && Number.isFinite(raw.deletedAt) && raw.deletedAt > 0
          ? Math.round(raw.deletedAt)
          : raw.deleted === true
            ? Math.max(incomingUpdatedAt, now)
            : undefined;
      const incomingDeletedAt =
        rawDeletedAt !== undefined ? (rawDeletedAt > maxAllowedTs ? now : rawDeletedAt) : undefined;

      const bucket = this.state.records[raw.namespace];
      const existing = bucket[id];

      // 명시적 삭제 tombstone 엄격 LWW 처리 (deletedAt >= updatedAt일 때만 삭제 확정 + SSE 전파)
      if (incomingDeletedAt) {
        const existingIsPlaceholder = Boolean(
          existing &&
            !existing.deletedAt &&
            isUnmodifiedDefaultPlaceholderRecord(raw.namespace, id, existing.payload)
        );
        const canApplyDelete = !existing
          ? true
          : existing.deletedAt
            ? incomingDeletedAt >= existing.deletedAt
            : existingIsPlaceholder || incomingDeletedAt >= existing.updatedAt;
        if (canApplyDelete) {
          this.state.cursor += 1;
          const tombTs = existingIsPlaceholder
            ? Math.max(incomingDeletedAt, existing?.updatedAt || 0)
            : incomingDeletedAt;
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
          this.clearCachedPayloadJson(raw.namespace, id);
          touchedNamespaces.add(raw.namespace);
          deletionEvents.push({ namespace: raw.namespace, id, deletedAt: tombTs });
          outRecords.push(tomb);
          applied += 1;
        } else {
          skipped += 1;
        }
        continue;
      }

      const incomingIsPlaceholder = isUnmodifiedDefaultPlaceholderRecord(
        raw.namespace,
        id,
        raw.payload
      );

      // 기존 tombstone 이후 이전 시각(updatedAt <= deletedAt) 재업로드는 영구 거부
      if (existing?.deletedAt) {
        if (incomingUpdatedAt <= existing.deletedAt || incomingIsPlaceholder) {
          skipped += 1;
          continue;
        }
      }

      // 미수정 기본 플레이스홀더가 이미 존재하는 커스텀 레코드를 덮어쓰려 하면 거부
      if (incomingIsPlaceholder) {
        if (
          existing &&
          !existing.deletedAt &&
          !isUnmodifiedDefaultPlaceholderRecord(raw.namespace, id, existing.payload)
        ) {
          skipped += 1;
          continue;
        }
        if (
          raw.namespace === 'characters' &&
          (id.startsWith('persona:') || id === 'user-profile:active') &&
          hasCustomPersonaInHub()
        ) {
          skipped += 1;
          continue;
        }
      }

      if (!existing) {
        this.state.cursor += 1;
        const created: SyncRecord = {
          id,
          namespace: raw.namespace,
          updatedAt: incomingUpdatedAt,
          deviceId: cleanDevice,
          cursor: this.state.cursor,
          payload: raw.payload,
        };
        bucket[id] = created;
        this.clearCachedPayloadJson(raw.namespace, id);
        touchedNamespaces.add(raw.namespace);
        outRecords.push(created);
        applied += 1;
        continue;
      }

      // chats 네임스페이스는 항상 메시지 ID 합집합 병합 (동시 채팅 유실 방지)
      if (raw.namespace === 'chats' && !existing.deletedAt) {
        // O(1) 사전 체크: 참조 동일 또는 동일 구조·직렬화 페이로드는 병합 생략
        if (existing.payload === raw.payload && incomingUpdatedAt <= existing.updatedAt) {
          skipped += 1;
          continue;
        }
        const existingJson = this.getCachedPayloadJson('chats', id, existing.payload);
        if (canChatPayloadsBeIdentical(existing.payload, raw.payload)) {
          const incomingJson = JSON.stringify(raw.payload);
          if (incomingJson === existingJson) {
            if (incomingUpdatedAt <= existing.updatedAt) {
              skipped += 1;
              continue;
            }
            this.state.cursor += 1;
            const bumpedRec: SyncRecord = {
              id,
              namespace: 'chats',
              updatedAt: incomingUpdatedAt,
              deviceId: cleanDevice,
              cursor: this.state.cursor,
              payload: existing.payload,
            };
            bucket[id] = bumpedRec;
            this.setCachedPayloadJson('chats', id, existingJson);
            touchedNamespaces.add('chats');
            outRecords.push(bumpedRec);
            merged += 1;
            continue;
          }
        }
        const mergedPayload = mergeChatPayload(existing.payload, raw.payload, existing.updatedAt, incomingUpdatedAt);
        const mergedJson = JSON.stringify(mergedPayload);
        const changed = mergedJson !== existingJson;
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
        this.setCachedPayloadJson('chats', id, mergedJson);
        touchedNamespaces.add('chats');
        outRecords.push(nextRec);
        merged += 1;
        continue;
      }

      // secrets 네임스페이스는 항상 Non-Empty LWW 필드별 안전 병합 (빈칸 덮어쓰기 방지)
      if (raw.namespace === 'secrets' && !existing.deletedAt) {
        const existingJson = this.getCachedPayloadJson('secrets', id, existing.payload);
        const mergedPayload = mergeSecretsPayload(
          existing.payload,
          raw.payload,
          existing.updatedAt,
          incomingUpdatedAt
        );
        const mergedJson = JSON.stringify(mergedPayload);
        if (mergedJson === existingJson && incomingUpdatedAt <= existing.updatedAt) {
          skipped += 1;
          continue;
        }
        this.state.cursor += 1;
        const nextRec: SyncRecord = {
          id,
          namespace: 'secrets',
          updatedAt: Math.max(existing.updatedAt, incomingUpdatedAt),
          deviceId: cleanDevice,
          cursor: this.state.cursor,
          payload: mergedPayload,
        };
        bucket[id] = nextRec;
        this.setCachedPayloadJson('secrets', id, mergedJson);
        touchedNamespaces.add('secrets');
        outRecords.push(nextRec);
        merged += 1;
        continue;
      }

      // characters / ltm / presets / galleryMeta: 엄격한 updatedAt 최신 우선(LWW)
      // 단, 기존 레코드가 미수정 기본 플레이스홀더이고 수신 레코드가 실제 커스텀 레코드면 커스텀 우선
      // 또한 characters 레코드의 avatar가 빈 문자열이거나 미복원 손상 값이면 기존 서버의 정상 avatar / __rona_blob__: 참조를 보호
      const effectiveIncomingPayload =
        raw.namespace === 'characters' && !existing.deletedAt
          ? guardIncomingCharacterAvatarPayload(existing.payload, raw.payload, (sha) => this.hasBlob(sha).exists)
          : raw.payload;
      const existingIsPlaceholder =
        !existing.deletedAt &&
        isUnmodifiedDefaultPlaceholderRecord(raw.namespace, id, existing.payload);
      let incomingJsonCache: string | undefined;
      const payloadDiffersAtSameTs = (): boolean => {
        if (existing.payload === effectiveIncomingPayload) return false;
        const exJson = this.getCachedPayloadJson(raw.namespace, id, existing.payload);
        incomingJsonCache = JSON.stringify(effectiveIncomingPayload);
        return exJson !== incomingJsonCache;
      };
      const shouldWinLww =
        Boolean(existing.deletedAt) ||
        (existingIsPlaceholder && !incomingIsPlaceholder) ||
        incomingUpdatedAt > existing.updatedAt ||
        (incomingUpdatedAt === existing.updatedAt && payloadDiffersAtSameTs());

      if (shouldWinLww) {
        this.state.cursor += 1;
        const nextRec: SyncRecord = {
          id,
          namespace: raw.namespace,
          updatedAt:
            existingIsPlaceholder && !incomingIsPlaceholder
              ? Math.max(incomingUpdatedAt, existing.updatedAt)
              : incomingUpdatedAt,
          deviceId: cleanDevice,
          cursor: this.state.cursor,
          payload: effectiveIncomingPayload,
        };
        bucket[id] = nextRec;
        if (incomingJsonCache !== undefined) {
          this.setCachedPayloadJson(raw.namespace, id, incomingJsonCache);
        } else {
          this.clearCachedPayloadJson(raw.namespace, id);
        }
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
        ...(deletionEvents.length > 0 ? { deletions: deletionEvents } : {}),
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

  openBlobReadStream(sha256: string): { stream: ReadStream; mimeType: string; sizeBytes: number } | null {
    const clean = sha256.trim().toLowerCase();
    if (!isValidBlobHash(clean)) return null;
    const file = path.join(this.blobsDir, clean);
    if (!existsSync(file)) return null;
    const st = statSync(file);
    if (!st.isFile()) return null;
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
    return { stream: createReadStream(file), mimeType, sizeBytes: st.size };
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
    const tmp = this.makeUniqueTmpPath(file);
    writeFileSync(tmp, data);
    renameSync(tmp, file);
    const metaFile = `${file}.meta.json`;
    const metaTmp = this.makeUniqueTmpPath(metaFile);
    writeFileSync(metaTmp, JSON.stringify({ sha256: clean, mimeType, sizeBytes: data.length }), 'utf8');
    renameSync(metaTmp, metaFile);
    return { ok: true, sha256: clean, deduplicated: false, sizeBytes: data.length };
  }

  collectReferencedBlobHashes(): Set<string> {
    const referenced = new Set<string>();
    for (const ns of SYNC_NAMESPACES) {
      for (const rec of Object.values(this.state.records[ns])) {
        if (rec.deletedAt || rec.deleted) continue;
        collectSha256Strings(rec.payload, referenced);
      }
    }
    return referenced;
  }

  gcOrphanBlobs(opts?: {
    gracePeriodMs?: number;
    nowMs?: number;
  }): { scanned: number; removed: number; freedBytes: number } {
    const gracePeriodMs =
      typeof opts?.gracePeriodMs === 'number' && Number.isFinite(opts.gracePeriodMs) && opts.gracePeriodMs >= 0
        ? opts.gracePeriodMs
        : DEFAULT_ORPHAN_BLOB_GRACE_MS;
    const nowMs =
      typeof opts?.nowMs === 'number' && Number.isFinite(opts.nowMs) && opts.nowMs > 0
        ? opts.nowMs
        : Date.now();
    if (!existsSync(this.blobsDir)) {
      return { scanned: 0, removed: 0, freedBytes: 0 };
    }
    const referenced = this.collectReferencedBlobHashes();
    let entries: string[];
    try {
      entries = readdirSync(this.blobsDir);
    } catch {
      return { scanned: 0, removed: 0, freedBytes: 0 };
    }

    let scanned = 0;
    let removed = 0;
    let freedBytes = 0;

    for (const name of entries) {
      const lower = name.toLowerCase();
      if (SHA256_RE.test(lower)) {
        scanned += 1;
        if (referenced.has(lower)) continue;
        const fullPath = path.join(this.blobsDir, name);
        try {
          const st = statSync(fullPath);
          if (!st.isFile()) continue;
          if (nowMs - st.mtimeMs < gracePeriodMs) continue;
          unlinkSync(fullPath);
          removed += 1;
          freedBytes += st.size;
          const metaPath = `${fullPath}.meta.json`;
          if (existsSync(metaPath)) {
            try {
              const mst = statSync(metaPath);
              unlinkSync(metaPath);
              freedBytes += mst.size;
            } catch {
              /* ignore meta delete error */
            }
          }
        } catch {
          /* ignore individual file errors */
        }
        continue;
      }

      if (lower.endsWith('.meta.json')) {
        const stem = lower.slice(0, -'.meta.json'.length);
        if (!SHA256_RE.test(stem) || referenced.has(stem)) continue;
        const blobFile = path.join(this.blobsDir, stem);
        if (existsSync(blobFile)) continue;
        const metaPath = path.join(this.blobsDir, name);
        try {
          const mst = statSync(metaPath);
          if (!mst.isFile()) continue;
          if (nowMs - mst.mtimeMs < gracePeriodMs) continue;
          unlinkSync(metaPath);
          removed += 1;
          freedBytes += mst.size;
        } catch {
          /* ignore orphan meta delete error */
        }
      }
    }

    return { scanned, removed, freedBytes };
  }

  async writeBlobFromStream(
    expectedSha256: string,
    source: Readable,
    mimeType = 'application/octet-stream'
  ): Promise<{ ok: true; sha256: string; deduplicated: boolean; sizeBytes: number }> {
    const clean = expectedSha256.trim().toLowerCase();
    if (!isValidBlobHash(clean)) {
      throw new Error('올바르지 않은 SHA-256 해시 형식입니다.');
    }
    mkdirSync(this.blobsDir, { recursive: true });
    const file = path.join(this.blobsDir, clean);
    const tmp = `${file}.${process.pid}.${Date.now()}.${Math.random().toString(36).slice(2, 6)}.tmp`;
    const hasher = createHash('sha256');
    let sizeBytes = 0;

    const cleanupTmp = () => {
      try {
        if (existsSync(tmp)) unlinkSync(tmp);
      } catch {
        /* 임시 파일 정리 실패 무시 */
      }
    };

    try {
      await new Promise<void>((resolve, reject) => {
        const ws = createWriteStream(tmp);
        let settled = false;
        const fail = (err: unknown) => {
          if (settled) return;
          settled = true;
          ws.destroy();
          reject(err instanceof Error ? err : new Error(String(err)));
        };

        ws.on('error', fail);
        source.on('error', fail);
        source.on('aborted', () => fail(new Error('업로드 스트림이 중단되었습니다.')));
        source.on('data', (chunk: Buffer | string) => {
          const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
          sizeBytes += buf.length;
          hasher.update(buf);
          if (!ws.write(buf)) {
            source.pause();
            ws.once('drain', () => source.resume());
          }
        });
        source.on('end', () => {
          ws.end();
        });
        ws.on('finish', () => {
          if (settled) return;
          settled = true;
          resolve();
        });
      });

      const actual = hasher.digest('hex');
      if (actual !== clean) {
        cleanupTmp();
        throw new Error(`바이너리 SHA-256 불일치: 기대=${clean.slice(0, 12)}, 실제=${actual.slice(0, 12)}`);
      }
      if (existsSync(file)) {
        cleanupTmp();
        return { ok: true, sha256: clean, deduplicated: true, sizeBytes: statSync(file).size };
      }
      renameSync(tmp, file);
      const cleanMime = (mimeType || 'application/octet-stream').split(';')[0]?.trim() || 'application/octet-stream';
      writeFileSync(`${file}.meta.json`, JSON.stringify({ sha256: clean, mimeType: cleanMime, sizeBytes }), 'utf8');
      return { ok: true, sha256: clean, deduplicated: false, sizeBytes };
    } catch (err) {
      cleanupTmp();
      throw err;
    }
  }
}
