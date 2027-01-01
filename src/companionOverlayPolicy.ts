import type { CompanionOverlayBounds, CompanionOverlaySettings } from './types';

export const COMPANION_OVERLAY_CHANNEL_PREFIX = 'rona-desktop-companion:' as const;

export const COMPANION_OVERLAY_ALLOWED_ACTIONS = [
  'ping',
  'get-state',
  'open',
  'close',
  'set-bounds',
  'move-by',
  'set-always-on-top',
  'set-click-through',
  'set-roaming',
  'sync-state',
  'focus-main',
] as const;

export type CompanionOverlayAction = (typeof COMPANION_OVERLAY_ALLOWED_ACTIONS)[number];

const ALLOWED_ACTION_SET: ReadonlySet<string> = new Set(COMPANION_OVERLAY_ALLOWED_ACTIONS);

const FORBIDDEN_OVERLAY_KEYS: ReadonlySet<string> = new Set([
  'url',
  'href',
  'src',
  'script',
  'code',
  'eval',
  'html',
  'command',
  'exec',
  'shell',
  'filepath',
  'path',
]);

export const COMPANION_OVERLAY_DEFAULT_WIDTH = 360;
export const COMPANION_OVERLAY_DEFAULT_HEIGHT = 480;
export const COMPANION_OVERLAY_MIN_WIDTH = 220;
export const COMPANION_OVERLAY_MIN_HEIGHT = 280;
export const COMPANION_OVERLAY_MAX_WIDTH = 1200;
export const COMPANION_OVERLAY_MAX_HEIGHT = 1200;

export interface OverlayWorkArea {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface CompanionOverlaySyncedState {
  characterId?: string | null;
  characterName?: string;
  avatarPackId?: string | null;
  mood?: string;
  moodIntensity?: number;
  theme?: 'light' | 'dark';
  palette?: 'arona' | 'plana';
  bubbleText?: string;
  isGenerating?: boolean;
  updatedAt?: number;
}

export interface CompanionOverlayValidatedMessage {
  action: CompanionOverlayAction;
  requestId: string;
  payload?: Record<string, unknown>;
}

export type CompanionOverlayValidationResult =
  | { ok: true; message: CompanionOverlayValidatedMessage }
  | { ok: false; error: string };

export interface CompanionRoamingState {
  x: number;
  y: number;
  width: number;
  height: number;
  direction: 1 | -1;
  enabled: boolean;
  paused: boolean;
  speedPxPerSec?: number;
}

export interface CompanionRoamingStepResult {
  x: number;
  y: number;
  direction: 1 | -1;
  moved: boolean;
}

function hasForbiddenField(value: unknown, depth = 0): boolean {
  if (depth > 4 || !value || typeof value !== 'object') return false;
  if (Array.isArray(value)) {
    return value.some((item) => hasForbiddenField(item, depth + 1));
  }
  for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
    if (FORBIDDEN_OVERLAY_KEYS.has(k.toLowerCase())) return true;
    if (hasForbiddenField(v, depth + 1)) return true;
  }
  return false;
}

export function isAllowedCompanionOverlayAction(action: unknown): action is CompanionOverlayAction {
  return typeof action === 'string' && ALLOWED_ACTION_SET.has(action);
}

export function sanitizeCompanionOverlaySyncedState(
  raw: unknown
): { ok: true; value: CompanionOverlaySyncedState } | { ok: false; error: string } {
  if (raw === undefined) return { ok: true, value: {} };
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return { ok: false, error: '동기화 상태 형식이 올바르지 않습니다.' };
  }
  if (hasForbiddenField(raw)) {
    return { ok: false, error: '허용되지 않은 필드가 포함되어 있습니다.' };
  }
  const src = raw as Record<string, unknown>;
  const out: CompanionOverlaySyncedState = {};

  if (src.characterId === null || typeof src.characterId === 'string') {
    out.characterId = src.characterId === null ? null : src.characterId.slice(0, 120);
  }
  if (typeof src.characterName === 'string') {
    out.characterName = src.characterName.slice(0, 120);
  }
  if (src.avatarPackId === null || typeof src.avatarPackId === 'string') {
    out.avatarPackId = src.avatarPackId === null ? null : src.avatarPackId.slice(0, 120);
  }
  if (typeof src.mood === 'string') {
    out.mood = src.mood.slice(0, 48);
  }
  if (typeof src.moodIntensity === 'number' && Number.isFinite(src.moodIntensity)) {
    out.moodIntensity = Math.max(0, Math.min(1, src.moodIntensity));
  }
  if (src.theme === 'light' || src.theme === 'dark') {
    out.theme = src.theme;
  }
  if (src.palette === 'arona' || src.palette === 'plana') {
    out.palette = src.palette;
  }
  if (typeof src.bubbleText === 'string') {
    out.bubbleText = src.bubbleText.slice(0, 400);
  }
  if (typeof src.isGenerating === 'boolean') {
    out.isGenerating = src.isGenerating;
  }
  if (typeof src.updatedAt === 'number' && Number.isFinite(src.updatedAt)) {
    out.updatedAt = Math.trunc(src.updatedAt);
  }

  return { ok: true, value: out };
}

export function validateCompanionOverlayPayload(
  action: CompanionOverlayAction,
  rawPayload: unknown
): { ok: true; payload?: Record<string, unknown> } | { ok: false; error: string } {
  if (rawPayload !== undefined) {
    if (!rawPayload || typeof rawPayload !== 'object' || Array.isArray(rawPayload)) {
      return { ok: false, error: '요청 페이로드 형식이 올바르지 않습니다.' };
    }
    if (hasForbiddenField(rawPayload)) {
      return { ok: false, error: '허용되지 않은 보안 필드가 차단되었습니다.' };
    }
  }

  const p = (rawPayload ?? {}) as Record<string, unknown>;
  switch (action) {
    case 'ping':
    case 'get-state':
    case 'close':
    case 'focus-main':
      return { ok: true };
    case 'open': {
      const out: Record<string, unknown> = {};
      if (p.syncState !== undefined) {
        const s = sanitizeCompanionOverlaySyncedState(p.syncState);
        if (!s.ok) return s;
        out.syncState = s.value;
      }
      if (p.bounds !== undefined) {
        const b = validateCompanionOverlayPayload('set-bounds', p.bounds);
        if (!b.ok) return b;
        if (b.payload) out.bounds = b.payload;
      }
      return { ok: true, payload: out };
    }
    case 'set-bounds': {
      if (!rawPayload) return { ok: false, error: '창 크기 또는 위치 값이 필요합니다.' };
      const out: Record<string, unknown> = {};
      if (p.x !== undefined) {
        if (typeof p.x !== 'number' || !Number.isFinite(p.x)) {
          return { ok: false, error: 'x 좌표가 올바르지 않습니다.' };
        }
        out.x = Math.round(p.x);
      }
      if (p.y !== undefined) {
        if (typeof p.y !== 'number' || !Number.isFinite(p.y)) {
          return { ok: false, error: 'y 좌표가 올바르지 않습니다.' };
        }
        out.y = Math.round(p.y);
      }
      if (p.width !== undefined) {
        if (typeof p.width !== 'number' || !Number.isFinite(p.width)) {
          return { ok: false, error: '너비 값이 올바르지 않습니다.' };
        }
        out.width = Math.max(
          COMPANION_OVERLAY_MIN_WIDTH,
          Math.min(COMPANION_OVERLAY_MAX_WIDTH, Math.round(p.width))
        );
      }
      if (p.height !== undefined) {
        if (typeof p.height !== 'number' || !Number.isFinite(p.height)) {
          return { ok: false, error: '높이 값이 올바르지 않습니다.' };
        }
        out.height = Math.max(
          COMPANION_OVERLAY_MIN_HEIGHT,
          Math.min(COMPANION_OVERLAY_MAX_HEIGHT, Math.round(p.height))
        );
      }
      return { ok: true, payload: out };
    }
    case 'move-by': {
      if (
        typeof p.dx !== 'number' ||
        !Number.isFinite(p.dx) ||
        typeof p.dy !== 'number' ||
        !Number.isFinite(p.dy)
      ) {
        return { ok: false, error: '이동 델타 좌표가 올바르지 않습니다.' };
      }
      return {
        ok: true,
        payload: {
          dx: Math.max(-2000, Math.min(2000, Math.round(p.dx))),
          dy: Math.max(-2000, Math.min(2000, Math.round(p.dy))),
        },
      };
    }
    case 'set-always-on-top': {
      if (typeof p.alwaysOnTop !== 'boolean') {
        return { ok: false, error: '항상 위 설정은 불리언이어야 합니다.' };
      }
      return { ok: true, payload: { alwaysOnTop: p.alwaysOnTop } };
    }
    case 'set-click-through': {
      if (typeof p.ignore !== 'boolean') {
        return { ok: false, error: '클릭 투과 설정은 불리언이어야 합니다.' };
      }
      const out: Record<string, unknown> = { ignore: p.ignore };
      if (p.locked !== undefined) {
        if (typeof p.locked !== 'boolean') {
          return { ok: false, error: '클릭 투과 잠금 값은 불리언이어야 합니다.' };
        }
        out.locked = p.locked;
      }
      return { ok: true, payload: out };
    }
    case 'set-roaming': {
      if (typeof p.enabled !== 'boolean') {
        return { ok: false, error: '로밍 활성화 값은 불리언이어야 합니다.' };
      }
      const out: Record<string, unknown> = { enabled: p.enabled };
      if (p.paused !== undefined) {
        if (typeof p.paused !== 'boolean') {
          return { ok: false, error: '로밍 일시 정지 값은 불리언이어야 합니다.' };
        }
        out.paused = p.paused;
      }
      return { ok: true, payload: out };
    }
    case 'sync-state': {
      const s = sanitizeCompanionOverlaySyncedState(rawPayload);
      if (!s.ok) return s;
      return { ok: true, payload: s.value as Record<string, unknown> };
    }
  }
}

export function validateCompanionOverlayMessage(raw: unknown): CompanionOverlayValidationResult {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return { ok: false, error: '메시지 객체 형식이 올바르지 않습니다.' };
  }
  const msg = raw as Record<string, unknown>;
  if (typeof msg.type !== 'string' || !msg.type.startsWith(COMPANION_OVERLAY_CHANNEL_PREFIX)) {
    return { ok: false, error: '지원하지 않는 메시지 채널입니다.' };
  }
  const action = msg.type.slice(COMPANION_OVERLAY_CHANNEL_PREFIX.length);
  if (!isAllowedCompanionOverlayAction(action)) {
    return { ok: false, error: `허용되지 않은 액션입니다: ${action}` };
  }
  if (typeof msg.requestId !== 'string' || msg.requestId.trim().length === 0 || msg.requestId.length > 96) {
    return { ok: false, error: '유효한 requestId가 필요합니다.' };
  }
  if (hasForbiddenField(msg)) {
    return { ok: false, error: '허용되지 않은 보안 필드가 차단되었습니다.' };
  }

  const payloadCheck = validateCompanionOverlayPayload(action, msg.payload);
  if (!payloadCheck.ok) return payloadCheck;

  return {
    ok: true,
    message: {
      action,
      requestId: msg.requestId.trim(),
      ...(payloadCheck.payload !== undefined ? { payload: payloadCheck.payload } : {}),
    },
  };
}

export function defaultCompanionOverlaySettings(): CompanionOverlaySettings {
  return {
    alwaysOnTop: true,
    roaming: false,
    clickThroughLocked: false,
    bounds: {
      width: COMPANION_OVERLAY_DEFAULT_WIDTH,
      height: COMPANION_OVERLAY_DEFAULT_HEIGHT,
    },
  };
}

export function sanitizeCompanionOverlaySettings(
  input: unknown,
  base: CompanionOverlaySettings = defaultCompanionOverlaySettings()
): CompanionOverlaySettings {
  const src = (input && typeof input === 'object' && !Array.isArray(input) ? input : {}) as Record<
    string,
    unknown
  >;
  let bounds: CompanionOverlayBounds = base.bounds ?? {
    width: COMPANION_OVERLAY_DEFAULT_WIDTH,
    height: COMPANION_OVERLAY_DEFAULT_HEIGHT,
  };
  if (src.bounds && typeof src.bounds === 'object' && !Array.isArray(src.bounds)) {
    const b = src.bounds as Record<string, unknown>;
    const rawW = typeof b.width === 'number' && Number.isFinite(b.width) ? b.width : bounds.width;
    const rawH = typeof b.height === 'number' && Number.isFinite(b.height) ? b.height : bounds.height;
    const width = Math.max(
      COMPANION_OVERLAY_MIN_WIDTH,
      Math.min(COMPANION_OVERLAY_MAX_WIDTH, Math.round(rawW))
    );
    const height = Math.max(
      COMPANION_OVERLAY_MIN_HEIGHT,
      Math.min(COMPANION_OVERLAY_MAX_HEIGHT, Math.round(rawH))
    );
    const x = typeof b.x === 'number' && Number.isFinite(b.x) ? Math.round(b.x) : bounds.x;
    const y = typeof b.y === 'number' && Number.isFinite(b.y) ? Math.round(b.y) : bounds.y;
    bounds = {
      width,
      height,
      ...(x !== undefined ? { x } : {}),
      ...(y !== undefined ? { y } : {}),
    };
  }
  return {
    alwaysOnTop: typeof src.alwaysOnTop === 'boolean' ? src.alwaysOnTop : base.alwaysOnTop,
    roaming: typeof src.roaming === 'boolean' ? src.roaming : base.roaming,
    clickThroughLocked:
      typeof src.clickThroughLocked === 'boolean'
        ? src.clickThroughLocked
        : Boolean(base.clickThroughLocked),
    bounds,
  };
}

/**
 * Clamps floating companion overlay bounds cleanly inside the active display's `workArea`.
 */
export function clampOverlayBoundsToWorkArea(
  bounds: Partial<CompanionOverlayBounds>,
  workArea: OverlayWorkArea
): Required<CompanionOverlayBounds> {
  const waWidth = Math.max(COMPANION_OVERLAY_MIN_WIDTH, Math.round(workArea.width || 1280));
  const waHeight = Math.max(COMPANION_OVERLAY_MIN_HEIGHT, Math.round(workArea.height || 720));
  const waX = Number.isFinite(workArea.x) ? Math.round(workArea.x) : 0;
  const waY = Number.isFinite(workArea.y) ? Math.round(workArea.y) : 0;

  const rawW =
    typeof bounds.width === 'number' && Number.isFinite(bounds.width)
      ? Math.round(bounds.width)
      : COMPANION_OVERLAY_DEFAULT_WIDTH;
  const rawH =
    typeof bounds.height === 'number' && Number.isFinite(bounds.height)
      ? Math.round(bounds.height)
      : COMPANION_OVERLAY_DEFAULT_HEIGHT;

  const width = Math.max(
    COMPANION_OVERLAY_MIN_WIDTH,
    Math.min(COMPANION_OVERLAY_MAX_WIDTH, Math.min(waWidth, rawW))
  );
  const height = Math.max(
    COMPANION_OVERLAY_MIN_HEIGHT,
    Math.min(COMPANION_OVERLAY_MAX_HEIGHT, Math.min(waHeight, rawH))
  );

  const defaultX = waX + Math.max(0, waWidth - width - 24);
  const defaultY = waY + Math.max(0, waHeight - height - 16);

  const rawX = typeof bounds.x === 'number' && Number.isFinite(bounds.x) ? Math.round(bounds.x) : defaultX;
  const rawY = typeof bounds.y === 'number' && Number.isFinite(bounds.y) ? Math.round(bounds.y) : defaultY;

  const maxX = Math.max(waX, waX + waWidth - width);
  const maxY = Math.max(waY, waY + waHeight - height);

  return {
    x: Math.max(waX, Math.min(maxX, rawX)),
    y: Math.max(waY, Math.min(maxY, rawY)),
    width,
    height,
  };
}

/**
 * Advances desktop horizontal roaming smoothly across `workArea`, pausing cleanly
 * while hovered, dragged, or showing speech bubbles and reversing at screen edges.
 */
export function stepCompanionRoaming(
  state: CompanionRoamingState,
  workArea: OverlayWorkArea,
  dtMs: number
): CompanionRoamingStepResult {
  const clamped = clampOverlayBoundsToWorkArea(
    { x: state.x, y: state.y, width: state.width, height: state.height },
    workArea
  );
  if (!state.enabled || state.paused || !Number.isFinite(dtMs) || dtMs <= 0) {
    return {
      x: clamped.x,
      y: clamped.y,
      direction: state.direction,
      moved: false,
    };
  }

  const margin = 16;
  const minX = workArea.x + margin;
  const maxX = Math.max(minX, workArea.x + workArea.width - clamped.width - margin);
  if (maxX <= minX) {
    return {
      x: clamped.x,
      y: clamped.y,
      direction: state.direction,
      moved: false,
    };
  }

  const speed = Math.max(12, Math.min(240, state.speedPxPerSec ?? 46));
  const safeDtSec = Math.min(0.15, Math.max(0.004, dtMs / 1000));
  const delta = Math.max(1, Math.round(speed * safeDtSec)) * state.direction;
  let nextX = clamped.x + delta;
  let nextDirection: 1 | -1 = state.direction;

  if (nextX >= maxX) {
    nextX = maxX;
    nextDirection = -1;
  } else if (nextX <= minX) {
    nextX = minX;
    nextDirection = 1;
  }

  return {
    x: nextX,
    y: clamped.y,
    direction: nextDirection,
    moved: nextX !== clamped.x || nextDirection !== state.direction,
  };
}

/**
 * Self-contained same-origin HTML host shell served at `rona-desktop://app/__companion-overlay__`.
 * Loads `rona-mod-companion` from same-origin IndexedDB (`rona_extensions_v1`) with fallback
 * to `/__companion-overlay__/fallback-bundle.json`, bridges `window.rona` storage/info/theme RPC
 * directly to IndexedDB, and relays strictly validated `rona-desktop-companion:*` messages to Electron.
 */
export function buildCompanionOverlayHostHtml(): string {
  return `<!doctype html>
<html lang="ko">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>RONA Companion Overlay</title>
  <style>
    html, body {
      margin: 0;
      padding: 0;
      width: 100%;
      height: 100%;
      overflow: hidden;
      color-scheme: normal;
      background: transparent !important;
      background-color: rgba(0, 0, 0, 0) !important;
      user-select: none;
      -webkit-user-select: none;
    }
    #overlay-mount {
      position: fixed;
      inset: 0;
      width: 100%;
      height: 100%;
      color-scheme: normal;
      background: transparent !important;
      background-color: rgba(0, 0, 0, 0) !important;
    }
    iframe {
      width: 100%;
      height: 100%;
      border: 0;
      display: block;
      color-scheme: normal;
      background: transparent !important;
      background-color: rgba(0, 0, 0, 0) !important;
    }
    .overlay-fallback {
      position: fixed;
      inset: 12px;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      gap: 10px;
      border-radius: 20px;
      padding: 16px;
      text-align: center;
      font-family: "Pretendard", "Noto Sans KR", "Segoe UI", sans-serif;
      font-size: 13px;
      color: #f1f5f9;
      background: rgba(15, 23, 42, 0.86);
      border: 1px solid rgba(56, 189, 248, 0.4);
      box-sizing: border-box;
    }
    .overlay-fallback-detail {
      font-size: 12px;
      line-height: 1.45;
      color: #cbd5e1;
      max-width: 280px;
      word-break: keep-all;
    }
    .overlay-fallback button {
      min-height: 44px;
      padding: 0 16px;
      border-radius: 12px;
      border: 0;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      background: #38bdf8;
      color: #090d16;
    }
  </style>
</head>
<body>
  <div id="overlay-mount"></div>
  <script>
  (function () {
    const IDB_NAME = 'rona_extensions_v1';
    const STORE_BUNDLES = 'bundles';
    const STORE_KV = 'kv';
    const STORE_BLOBS = 'blobs';
    const COMPANION_PREFIX = 'rona-desktop-companion:';
    const ALLOWED_ACTIONS = new Set([
      'ping', 'get-state', 'open', 'close', 'set-bounds', 'move-by',
      'set-always-on-top', 'set-click-through', 'set-roaming', 'sync-state', 'focus-main'
    ]);

    const overlayApi = window.ronaCompanionOverlay;
    let activePackId = 'pack-rona-rona-mod-companion';
    let iframeEl = null;
    let latestSyncedState = {};

    function openExtDb() {
      return new Promise(function (resolve, reject) {
        const req = indexedDB.open(IDB_NAME);
        req.onupgradeneeded = function () {
          const db = req.result;
          if (!db.objectStoreNames.contains(STORE_BUNDLES)) {
            db.createObjectStore(STORE_BUNDLES, { keyPath: 'packId' });
          }
          if (!db.objectStoreNames.contains(STORE_KV)) {
            const kv = db.createObjectStore(STORE_KV, { keyPath: 'nsKey' });
            kv.createIndex('by_ns', 'namespace', { unique: false });
          }
          if (!db.objectStoreNames.contains(STORE_BLOBS)) {
            const bl = db.createObjectStore(STORE_BLOBS, { keyPath: 'nsKey' });
            bl.createIndex('by_ns', 'namespace', { unique: false });
          }
        };
        req.onsuccess = function () { resolve(req.result); };
        req.onerror = function () { reject(req.error || new Error('IndexedDB 열기 실패')); };
      });
    }

    function resolveNamespace(scope) {
      return scope === 'shared' ? 'shared' : 'app:' + activePackId;
    }

    async function idbGetKv(key, scope) {
      const db = await openExtDb();
      const ns = resolveNamespace(scope);
      return new Promise(function (resolve) {
        try {
          const tx = db.transaction(STORE_KV, 'readonly');
          const req = tx.objectStore(STORE_KV).get(ns + '::' + key);
          req.onsuccess = function () { resolve(req.result ? req.result.value : null); };
          req.onerror = function () { resolve(null); };
        } catch (_) { resolve(null); }
      });
    }

    async function idbSetKv(key, value, scope) {
      const db = await openExtDb();
      const ns = resolveNamespace(scope);
      return new Promise(function (resolve) {
        try {
          const tx = db.transaction(STORE_KV, 'readwrite');
          tx.objectStore(STORE_KV).put({
            nsKey: ns + '::' + key,
            namespace: ns,
            key: key,
            value: value,
            updatedAt: new Date().toISOString()
          });
          tx.oncomplete = function () { resolve(true); };
          tx.onerror = function () { resolve(false); };
        } catch (_) { resolve(false); }
      });
    }

    async function idbRemoveKv(key, scope) {
      const db = await openExtDb();
      const ns = resolveNamespace(scope);
      return new Promise(function (resolve) {
        try {
          const tx = db.transaction(STORE_KV, 'readwrite');
          tx.objectStore(STORE_KV).delete(ns + '::' + key);
          tx.oncomplete = function () { resolve(true); };
          tx.onerror = function () { resolve(false); };
        } catch (_) { resolve(false); }
      });
    }

    async function idbKeysKv(scope) {
      const db = await openExtDb();
      const ns = resolveNamespace(scope);
      return new Promise(function (resolve) {
        try {
          const tx = db.transaction(STORE_KV, 'readonly');
          const store = tx.objectStore(STORE_KV);
          const req = store.indexNames.contains('by_ns')
            ? store.index('by_ns').getAll(IDBKeyRange.only(ns))
            : store.getAll();
          req.onsuccess = function () {
            const list = Array.isArray(req.result) ? req.result : [];
            resolve(list.filter(function (r) { return r && r.namespace === ns; }).map(function (r) { return r.key; }));
          };
          req.onerror = function () { resolve([]); };
        } catch (_) { resolve([]); }
      });
    }

    function base64ToArrayBuffer(b64) {
      const clean = b64.includes(',') ? b64.slice(b64.indexOf(',') + 1) : b64;
      const bin = atob(clean);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      return bytes.buffer;
    }

    async function idbGetBlob(key, scope) {
      const db = await openExtDb();
      const ns = resolveNamespace(scope);
      const rec = await new Promise(function (resolve) {
        try {
          const tx = db.transaction(STORE_BLOBS, 'readonly');
          const req = tx.objectStore(STORE_BLOBS).get(ns + '::' + key);
          req.onsuccess = function () { resolve(req.result || null); };
          req.onerror = function () { resolve(null); };
        } catch (_) { resolve(null); }
      });
      if (!rec) return null;
      let buf = null;
      if (rec.dataBuffer instanceof ArrayBuffer) {
        buf = rec.dataBuffer.slice(0);
      } else if (rec.dataBuffer && ArrayBuffer.isView(rec.dataBuffer)) {
        buf = new Uint8Array(rec.dataBuffer.buffer, rec.dataBuffer.byteOffset, rec.dataBuffer.byteLength).slice().buffer;
      } else if (typeof Blob !== 'undefined' && rec.dataBuffer instanceof Blob) {
        buf = await rec.dataBuffer.arrayBuffer();
      } else if (typeof rec.dataBase64 === 'string' && rec.dataBase64) {
        buf = base64ToArrayBuffer(rec.dataBase64);
      }
      if (!buf) return null;
      return {
        buffer: buf,
        mimeType: rec.mimeType || 'application/octet-stream'
      };
    }

    async function idbSetBlob(key, data, mimeType, scope) {
      const db = await openExtDb();
      const ns = resolveNamespace(scope);
      let dataBuffer = new ArrayBuffer(0);
      if (data instanceof ArrayBuffer) dataBuffer = data.slice(0);
      else if (ArrayBuffer.isView(data)) {
        dataBuffer = new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice().buffer;
      } else if (typeof data === 'string' && data) {
        dataBuffer = base64ToArrayBuffer(data);
      }
      return new Promise(function (resolve) {
        try {
          const tx = db.transaction(STORE_BLOBS, 'readwrite');
          tx.objectStore(STORE_BLOBS).put({
            nsKey: ns + '::' + key,
            namespace: ns,
            key: key,
            mimeType: mimeType || 'application/octet-stream',
            dataBuffer: dataBuffer,
            byteLength: dataBuffer.byteLength,
            updatedAt: new Date().toISOString()
          });
          tx.oncomplete = function () { resolve(true); };
          tx.onerror = function () { resolve(false); };
        } catch (_) { resolve(false); }
      });
    }

    function detectSavedPackId() {
      try {
        const raw = localStorage.getItem('rona_installed_modules_registry_v1');
        if (raw) {
          const list = JSON.parse(raw);
          if (Array.isArray(list)) {
            const found = list.find(function (m) {
              return m && (m.moduleId === 'rona-mod-companion' || m.id === 'rona-mod-companion');
            });
            if (found && typeof found.packId === 'string' && found.packId) {
              return found.packId;
            }
          }
        }
      } catch (_) {}
      return 'pack-rona-rona-mod-companion';
    }

    async function loadCompanionBundle() {
      activePackId = detectSavedPackId();
      try {
        const db = await openExtDb();
        if (db.objectStoreNames.contains(STORE_BUNDLES)) {
          const direct = await new Promise(function (resolve) {
            try {
              const tx = db.transaction(STORE_BUNDLES, 'readonly');
              const req = tx.objectStore(STORE_BUNDLES).get(activePackId);
              req.onsuccess = function () { resolve(req.result || null); };
              req.onerror = function () { resolve(null); };
            } catch (_) { resolve(null); }
          });
          if (direct && direct.entryHtml) {
            if (typeof direct.packId === 'string' && direct.packId) {
              activePackId = direct.packId;
            }
            return direct;
          }

          const allBundles = await new Promise(function (resolve) {
            try {
              const tx = db.transaction(STORE_BUNDLES, 'readonly');
              const req = tx.objectStore(STORE_BUNDLES).getAll();
              req.onsuccess = function () { resolve(Array.isArray(req.result) ? req.result : []); };
              req.onerror = function () { resolve([]); };
            } catch (_) { resolve([]); }
          });
          const matched = allBundles.find(function (b) {
            return b && (
              (b.manifest && b.manifest.id === 'rona-mod-companion') ||
              b.slug === 'rona-mod-companion' ||
              b.packId === 'pack-rona-rona-mod-companion'
            );
          });
          if (matched && matched.entryHtml) {
            if (typeof matched.packId === 'string' && matched.packId) {
              activePackId = matched.packId;
            }
            return matched;
          }
        }
      } catch (_) {}

      try {
        const fallbackRes = await fetch('/__companion-overlay__/fallback-bundle.json', { cache: 'no-store' });
        if (fallbackRes.ok) {
          const parsed = await fallbackRes.json();
          if (parsed && parsed.entryHtml) {
            if (typeof parsed.packId === 'string' && parsed.packId) {
              activePackId = parsed.packId;
            }
            return parsed;
          }
        }
      } catch (_) {}
      return null;
    }

    function detectInitialThemeAndPalette() {
      let theme = latestSyncedState.theme === 'light' || latestSyncedState.theme === 'dark' ? latestSyncedState.theme : 'dark';
      let palette = latestSyncedState.palette === 'plana' || latestSyncedState.palette === 'arona' ? latestSyncedState.palette : 'arona';
      try {
        const rawSettings = localStorage.getItem('kora_settings_v1') || localStorage.getItem('rona_settings_v1');
        if (rawSettings) {
          const s = JSON.parse(rawSettings);
          if (!latestSyncedState.theme && (s.theme === 'light' || s.theme === 'dark')) theme = s.theme;
          if (!latestSyncedState.palette && (s.themePalette === 'plana' || s.themePalette === 'arona')) palette = s.themePalette;
        }
      } catch (_) {}
      return { theme: theme, palette: palette };
    }

    function buildOverlayBootstrapScript(themeInfo) {
      return '(function(){' +
        'window.__RONA_COMPANION_OVERLAY__=true;' +
        'try{' +
          'document.documentElement.dataset.companionOverlay="true";' +
          'document.documentElement.style.setProperty("color-scheme","normal","important");' +
          'document.documentElement.classList.toggle("dark",' + JSON.stringify(themeInfo.theme === 'dark') + ');' +
          'document.documentElement.dataset.palette=' + JSON.stringify(themeInfo.palette) + ';' +
        '}catch(_){}' +
        'var seq=0,pending=new Map(),themeListeners=new Set();' +
        'function callHost(method,args,transfer){' +
          'var id="ov-rpc-"+(++seq);' +
          'return new Promise(function(resolve,reject){' +
            'pending.set(id,{resolve:resolve,reject:reject});' +
            'var msg={__ronaOverlayRpc:true,id:id,method:method,args:args||[]};' +
            'if(transfer&&transfer.length){window.parent.postMessage(msg,"*",transfer);}else{window.parent.postMessage(msg,"*");}' +
          '});' +
        '}' +
        'window.addEventListener("message",function(ev){' +
          'var d=ev.data;if(!d||typeof d!=="object")return;' +
          'if(d.__ronaOverlayRpcRes){' +
            'var p=pending.get(d.id);if(!p)return;pending.delete(d.id);' +
            'if(d.ok)p.resolve(d.result);else p.reject(new Error(d.error||"Overlay RPC error"));' +
            'return;' +
          '}' +
          'if(d.__ronaOverlayTheme){' +
            'themeListeners.forEach(function(fn){try{fn(d.theme,d.palette);}catch(_){}});' +
          '}' +
        '});' +
        'window.rona={' +
          'info:{get:function(){return callHost("info.get");}},' +
          'storage:{' +
            'get:function(k,o){return callHost("storage.get",[k,o]);},' +
            'set:function(k,v,o){return callHost("storage.set",[k,v,o]);},' +
            'remove:function(k,o){return callHost("storage.remove",[k,o]);},' +
            'keys:function(o){return callHost("storage.keys",[o]);},' +
            'getBlob:function(k,o){return callHost("storage.getBlob",[k,o]);},' +
            'setBlob:function(k,data,mime,o){' +
              'if(data instanceof Uint8Array){var ab=data.slice().buffer;return callHost("storage.setBlob",[k,ab,mime,o],[ab]);}' +
              'if(data instanceof ArrayBuffer){var ab2=data.slice(0);return callHost("storage.setBlob",[k,ab2,mime,o],[ab2]);}' +
              'return callHost("storage.setBlob",[k,data,mime,o]);' +
            '}' +
          '},' +
          'ui:{' +
            'toast:function(){return Promise.resolve();},' +
            'onThemeChange:function(fn){if(typeof fn==="function")themeListeners.add(fn);return function(){themeListeners.delete(fn);};}' +
          '},' +
          'characters:{list:function(){return Promise.resolve([]);},get:function(){return Promise.resolve(null);}}' +
        '};' +
      '})();';
    }

    function inlineBundleSrcDoc(bundle, bootstrapScript) {
      const files = bundle.files || {};
      const entryPath = bundle.entryPath || 'index.html';
      const baseDir = entryPath.includes('/') ? entryPath.slice(0, entryPath.lastIndexOf('/')) : '';
      const lookup = function (ref) {
        if (!ref || /^(https?:|data:|blob:|mailto:|#)/i.test(ref.trim())) return null;
        const clean = ref.split(/[?#]/)[0].replace(/^\\.\\//, '').replace(/^\\/+/, '');
        const resolved = baseDir ? baseDir + '/' + clean : clean;
        return files[resolved] || files[clean] || null;
      };
      let html = String(bundle.entryHtml || '');
      html = html.replace(/<link\\b([^>]*)>/gi, function (match, attrs) {
        if (!/\\brel=["']stylesheet["']/i.test(attrs)) return match;
        const hm = /\\bhref=["']([^"']+)["']/i.exec(attrs);
        if (!hm || !hm[1]) return match;
        const f = lookup(hm[1]);
        if (!f) return match;
        const safeCss = String(f.content || '')
          .replace(/@font-face\\s*\\{[^}]*_kora_system_font[^}]*\\}/gi, '')
          .replace(/<\\/style>/gi, '<\\\\/style>');
        return '<style>\\n' + safeCss + '\\n</sty' + 'le>';
      });
      html = html.replace(/<script\\b([^>]*)src=["']([^"']+)["']([^>]*)>\\s*<\\/script>/gi, function (match, pre, src, post) {
        const f = lookup(src);
        if (!f) return match;
        const isMod = /\\btype=["']module["']/i.test(pre + post);
        const safeCode = String(f.content || '').replace(/<\\/script>/gi, '<\\\\/script>');
        return '<script' + (isMod ? ' type="module"' : '') + '>\\n' + safeCode + '\\n</scr' + 'ipt>';
      });
      const inject = '<style>html,body,#root{color-scheme:normal!important;background:transparent!important;background-color:rgba(0,0,0,0)!important;}</sty' + 'le><script>' +
        bootstrapScript.replace(/<\\/script>/gi, '<\\\\/script>') +
        '</scr' + 'ipt>';
      if (/<head[^>]*>/i.test(html)) {
        html = html.replace(/<head[^>]*>/i, function (m) { return m + '\\n' + inject; });
      } else {
        html = inject + '\\n' + html;
      }
      return html;
    }

    function showFallbackNotice(msg, detail) {
      if (overlayApi) void overlayApi.invoke('set-click-through', { ignore: false, locked: true });
      const mount = document.getElementById('overlay-mount');
      if (!mount) return;
      mount.textContent = '';
      const box = document.createElement('div');
      box.className = 'overlay-fallback';

      const msgEl = document.createElement('div');
      msgEl.textContent = String(msg || '플로팅 화면을 불러오지 못했습니다.');
      box.appendChild(msgEl);

      if (detail) {
        const detailEl = document.createElement('div');
        detailEl.className = 'overlay-fallback-detail';
        detailEl.textContent = String(detail);
        box.appendChild(detailEl);
      }

      const btn = document.createElement('button');
      btn.id = 'ov-return-btn';
      btn.type = 'button';
      btn.textContent = '창으로 복귀';
      if (overlayApi) {
        btn.addEventListener('click', function () {
          void overlayApi.invoke('focus-main');
          void overlayApi.invoke('close');
        });
      }
      box.appendChild(btn);
      mount.appendChild(box);
    }

    window.addEventListener('message', async function (event) {
      const data = event.data;
      if (!data || typeof data !== 'object') return;
      const srcWin = event.source;

      if (data.__ronaOverlayRpc && srcWin && typeof srcWin.postMessage === 'function') {
        const id = data.id;
        const method = data.method;
        const args = Array.isArray(data.args) ? data.args : [];
        try {
          let result = null;
          let transfer = [];
          if (method === 'info.get') {
            const t = detectInitialThemeAndPalette();
            result = {
              appName: 'RONA',
              sdkVersion: '1.5.1',
              bridgeVersion: '1.5.1',
              platform: 'web',
              isDesktop: true,
              theme: t.theme,
              palette: t.palette,
              themeMode: t.theme,
              language: 'ko',
              extensionId: activePackId,
              capabilities: ['llm', 'images', 'gallery', 'characters', 'memories', 'ui']
            };
          } else if (method === 'storage.get') {
            result = await idbGetKv(String(args[0] || ''), args[1] && args[1].scope);
          } else if (method === 'storage.set') {
            await idbSetKv(String(args[0] || ''), args[1], args[2] && args[2].scope);
          } else if (method === 'storage.remove') {
            await idbRemoveKv(String(args[0] || ''), args[1] && args[1].scope);
          } else if (method === 'storage.keys') {
            result = await idbKeysKv(args[0] && args[0].scope);
          } else if (method === 'storage.getBlob') {
            const b = await idbGetBlob(String(args[0] || ''), args[1] && args[1].scope);
            if (b && b.buffer) {
              result = { dataBuffer: b.buffer, byteLength: b.buffer.byteLength, mimeType: b.mimeType };
              transfer = [b.buffer];
            }
          } else if (method === 'storage.setBlob') {
            await idbSetBlob(String(args[0] || ''), args[1], args[2], args[3] && args[3].scope);
          }
          srcWin.postMessage({ __ronaOverlayRpcRes: true, id: id, ok: true, result: result }, '*', transfer);
        } catch (err) {
          srcWin.postMessage({ __ronaOverlayRpcRes: true, id: id, ok: false, error: err && err.message ? err.message : String(err) }, '*');
        }
        return;
      }

      if (typeof data.type === 'string' && data.type.indexOf(COMPANION_PREFIX) === 0 && overlayApi) {
        const action = data.type.slice(COMPANION_PREFIX.length);
        if (!ALLOWED_ACTIONS.has(action)) return;
        const requestId = typeof data.requestId === 'string' ? data.requestId : '';
        try {
          const res = await overlayApi.invoke(action, data.payload);
          if (srcWin && typeof srcWin.postMessage === 'function') {
            srcWin.postMessage({
              type: COMPANION_PREFIX + 'response',
              action: action,
              requestId: requestId,
              ok: Boolean(res && res.ok),
              data: res ? res.data : undefined,
              error: res ? res.error : undefined
            }, '*');
          }
        } catch (err) {
          if (srcWin && typeof srcWin.postMessage === 'function') {
            srcWin.postMessage({
              type: COMPANION_PREFIX + 'response',
              action: action,
              requestId: requestId,
              ok: false,
              error: err && err.message ? err.message : String(err)
            }, '*');
          }
        }
      }
    });

    if (overlayApi && typeof overlayApi.onEvent === 'function') {
      overlayApi.onEvent(function (evt) {
        if (!evt || typeof evt !== 'object') return;
        if (evt.event === 'synced-state' && evt.data && typeof evt.data === 'object') {
          latestSyncedState = Object.assign({}, latestSyncedState, evt.data);
          if (iframeEl && iframeEl.contentWindow && (evt.data.theme || evt.data.palette)) {
            iframeEl.contentWindow.postMessage({
              __ronaOverlayTheme: true,
              theme: latestSyncedState.theme || 'dark',
              palette: latestSyncedState.palette || 'arona'
            }, '*');
          }
        }
        if (iframeEl && iframeEl.contentWindow) {
          iframeEl.contentWindow.postMessage({
            type: COMPANION_PREFIX + 'event',
            event: evt.event,
            data: evt.data
          }, '*');
        }
      });
    }

    function pushInitialOverlayStateToIframe(targetIframe) {
      if (!targetIframe || !targetIframe.contentWindow) return;
      const currentTheme = detectInitialThemeAndPalette();
      targetIframe.contentWindow.postMessage({
        __ronaOverlayTheme: true,
        theme: currentTheme.theme,
        palette: currentTheme.palette
      }, '*');
      if (latestSyncedState && Object.keys(latestSyncedState).length > 0) {
        targetIframe.contentWindow.postMessage({
          type: COMPANION_PREFIX + 'event',
          event: 'synced-state',
          data: latestSyncedState
        }, '*');
      }
    }

    (async function boot() {
      try {
        if (overlayApi) {
          const st = await overlayApi.invoke('get-state');
          if (st && st.ok && st.data && st.data.syncedState) {
            latestSyncedState = Object.assign({}, st.data.syncedState);
          }
        }
        const bundle = await loadCompanionBundle();
        if (!bundle || !bundle.entryHtml) {
          showFallbackNotice(
            '동반자 화면을 찾지 못했습니다.',
            'RONA 창에서 동반자 앱을 설치하거나 한 번 연 뒤 다시 시도해 주세요.'
          );
          return;
        }
        const themeInfo = detectInitialThemeAndPalette();
        const srcDoc = inlineBundleSrcDoc(bundle, buildOverlayBootstrapScript(themeInfo));
        const mount = document.getElementById('overlay-mount');
        if (!mount) {
          showFallbackNotice(
            '플로팅 화면을 표시할 영역을 찾지 못했습니다.',
            'RONA 창으로 돌아간 뒤 바탕화면 띄우기를 다시 실행해 주세요.'
          );
          return;
        }
        const iframe = document.createElement('iframe');
        iframe.setAttribute('sandbox', 'allow-scripts allow-forms allow-downloads allow-modals');
        iframe.setAttribute('allowtransparency', 'true');
        iframe.title = '동반자 플로팅 스테이지';
        iframe.addEventListener('load', function () {
          pushInitialOverlayStateToIframe(iframe);
        });
        iframe.srcdoc = srcDoc;
        iframeEl = iframe;
        mount.textContent = '';
        mount.appendChild(iframe);
      } catch (err) {
        const reason = err && err.message ? '원인: ' + String(err.message) : '잠시 후 RONA 창에서 다시 열어 주세요.';
        showFallbackNotice('플로팅 화면을 불러오지 못했습니다.', reason);
      }
    })();
  })();
  </script>
</body>
</html>`;
}
