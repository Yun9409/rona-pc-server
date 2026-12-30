import { spawn } from 'node:child_process';
import { timingSafeEqual } from 'node:crypto';
import { createReadStream, existsSync, mkdirSync, promises as fsp, readFileSync, statSync } from 'node:fs';
import http, { type IncomingMessage, type ServerResponse } from 'node:http';
import path from 'node:path';
import { SERVER_VERSION, type AppContext } from './app';
import {
  buildOptimalPcAudioConfigForInstalledArtifacts,
  cancelAudioInstall,
  getAudioCatalog,
  getAudioInstallStatus,
  getAudioStatus,
  importVoiceIntoBank,
  pullElevenLabsToVoiceBank,
  runCustomVoice,
  runLocalStt,
  runLocalTts,
  runVoiceDesign,
  startAudioArtifactInstall,
  uninstallAudioArtifact,
} from './audioRuntime';
import {
  cancelEmbeddingInstall,
  EmbeddingRuntimeError,
  getEmbeddingCatalog,
  getEmbeddingInstallStatus,
  getEmbeddingStatus,
  listInstalledEmbeddingModels,
  runEmbeddings,
  startEmbeddingArtifactInstall,
  stopEmbeddingServer,
  type EmbeddingInputRole,
} from './embeddingRuntime';
import { parseKoreanDocument } from './koreanDocumentParser';
import { isValidVoiceId, VoiceBankStore, voicesDir } from './voiceBankStore';
import {
  defaultAudioConfig,
  defaultAuxiliaryConfig,
  defaultEmbeddingConfig,
  defaultMobileNodeConfig,
  defaultSyncConfig,
  mergePresetPayload,
  sanitizeAudioConfig,
  sanitizeAuxiliaryConfig,
  sanitizeEmbeddingConfig,
  sanitizeLlmPreset,
  sanitizeMobileNodeConfig,
  sanitizeSdPreset,
  sanitizeSyncConfig,
  validateLlmPresetPatch,
  validateSdPresetPatch,
  validateServerEnginePatch,
  validateServerPassword,
} from './config';
import { ensureBmoeRuntimeBinary, ensureRuntimeBinaries, installState, runtimeDirSize } from './cudaRuntime';
import { applyLlmSafetyGuards } from './flagGuard';
import { mergeSamplingBody } from './llmArgs';
import {
  cancelMobileNode,
  fetchMobileNodeModels,
  generateMobileNodeAiCore,
  generateMobileNodeSd,
  pingMobileNode,
  proxyMobileNodeLlmChat,
  upscaleMobileNodeSd,
} from './mobileNodeClient';
import { publicCatalog, toPublic } from './modelScanner';
import { getOntologyCatalog } from './ontology/matcher';
import { describeHttpStatusKo } from './httpStatusMessage';
import { isValidBlobHash, isValidSyncNamespace } from './syncStore';
import {
  getRisuInstallProgress,
  getRisuInstallStatus,
  installRisuFromManifest,
  resolveRisuInstallDir,
  uninstallRisuBundle,
} from './risuRuntime';
import {
  SD_STAGE_LABELS,
  VIDEO_STAGE_LABELS,
  type SdGenerateRequest,
  type SdUpscaleRequest,
  type SyncPushChange,
  type VideoGenerateRequest,
} from './types';
import {
  executeExternalHttpFetch,
  executeImageProxyRequest,
  type ExternalHttpFetchRequest,
  type ImageProxyRequestBody,
} from './externalHttpProxy';
import { executeWebRead, executeWebSearch, WebSearchToolError } from './webSearchTool';
import { UPDATE_PRESERVED_PATHS } from './updater';
import { HttpError, STATE_LABELS } from './vramManager';

const MAX_BODY = 128 * 1024 * 1024;
const SYNC_MAX_JSON_BODY = 200 * 1024 * 1024;
const DEFAULT_BODY_IDLE_TIMEOUT_MS = 30_000;
const STREAM_BODY_IDLE_TIMEOUT_MS = 120_000;
const DEFAULT_SHORT_REQUEST_TIMEOUT_MS = 30_000;
const RUNTIME_DIR_SIZE_CACHE_TTL_MS = 30_000;
const MAX_SYNC_SSE_CONNECTIONS = 8;
const MAX_JOB_SSE_CONNECTIONS = 16;
const MAX_TOOLS_REJECTED_CACHE = 64;
const MAX_OUTPUT_META_CACHE = 512;

interface SseClientHandle {
  res: ServerResponse;
  cleanup: () => void;
}

interface ServerSseRegistry {
  syncClients: Set<SseClientHandle>;
  jobClients: Set<SseClientHandle>;
  localUpstreamAgent: http.Agent;
}

function createLocalUpstreamAgent(): http.Agent {
  return new http.Agent({
    keepAlive: true,
    maxSockets: 32,
    keepAliveMsecs: 30_000,
  });
}

const fallbackLocalUpstreamAgent = createLocalUpstreamAgent();
const serverSseRegistries = new WeakMap<http.Server, ServerSseRegistry>();
const runtimeDirSizeCache = new Map<string, { bytes: number; cachedAt: number }>();
const toolsRejectedCaches = new WeakMap<AppContext, Map<string, number>>();
const outputMetaCache = new Map<string, { mtimeMs: number; meta: Record<string, unknown> }>();

function getToolsRejectedCache(ctx: AppContext): Map<string, number> {
  let cache = toolsRejectedCaches.get(ctx);
  if (!cache) {
    cache = new Map<string, number>();
    toolsRejectedCaches.set(ctx, cache);
  }
  return cache;
}

function rememberToolsRejected(cache: Map<string, number>, key: string): void {
  cache.delete(key);
  cache.set(key, Date.now());
  while (cache.size > MAX_TOOLS_REJECTED_CACHE) {
    const oldest = cache.keys().next().value as string | undefined;
    if (!oldest) break;
    cache.delete(oldest);
  }
}

function getCachedOutputMeta(metaPath: string, mtimeMs: number): Record<string, unknown> | null {
  const hit = outputMetaCache.get(metaPath);
  if (!hit || hit.mtimeMs !== mtimeMs) return null;
  outputMetaCache.delete(metaPath);
  outputMetaCache.set(metaPath, hit);
  return hit.meta;
}

function setCachedOutputMeta(metaPath: string, mtimeMs: number, meta: Record<string, unknown>): void {
  outputMetaCache.delete(metaPath);
  outputMetaCache.set(metaPath, { mtimeMs, meta });
  while (outputMetaCache.size > MAX_OUTPUT_META_CACHE) {
    const oldest = outputMetaCache.keys().next().value as string | undefined;
    if (!oldest) break;
    outputMetaCache.delete(oldest);
  }
}

function getSseRegistry(server: http.Server | null | undefined): ServerSseRegistry {
  if (!server) {
    return { syncClients: new Set(), jobClients: new Set(), localUpstreamAgent: fallbackLocalUpstreamAgent };
  }
  let reg = serverSseRegistries.get(server);
  if (!reg) {
    reg = { syncClients: new Set(), jobClients: new Set(), localUpstreamAgent: createLocalUpstreamAgent() };
    serverSseRegistries.set(server, reg);
  }
  return reg;
}

function registerSseClient(set: Set<SseClientHandle>, maxClients: number, handle: SseClientHandle): void {
  while (set.size >= maxClients) {
    const oldest = set.values().next().value as SseClientHandle | undefined;
    if (!oldest) break;
    set.delete(oldest);
    try {
      oldest.cleanup();
      if (!oldest.res.writableEnded && !oldest.res.destroyed) {
        oldest.res.end();
      }
    } catch {
      try {
        oldest.res.destroy();
      } catch {
        /* ignore */
      }
    }
  }
  set.add(handle);
}

function safeSseWrite(res: ServerResponse, chunk: string, onDead: () => void): boolean {
  if (res.writableEnded || res.destroyed || !res.writable) {
    onDead();
    return false;
  }
  try {
    res.write(chunk);
    return true;
  } catch {
    onDead();
    try {
      if (!res.destroyed) res.destroy();
    } catch {
      /* ignore */
    }
    return false;
  }
}

function getCachedRuntimeDirSize(runtimeDir: string): number {
  const now = Date.now();
  const cached = runtimeDirSizeCache.get(runtimeDir);
  if (cached && now - cached.cachedAt < RUNTIME_DIR_SIZE_CACHE_TTL_MS) {
    return cached.bytes;
  }
  const bytes = runtimeDirSize(runtimeDir);
  runtimeDirSizeCache.set(runtimeDir, { bytes, cachedAt: now });
  return bytes;
}

function isLongRunningRoute(pathname: string): boolean {
  return (
    pathname === '/v1/chat/completions' ||
    pathname.startsWith('/api/sync/') ||
    pathname.startsWith('/api/audio/models/') ||
    pathname.startsWith('/api/audio/install') ||
    pathname.startsWith('/api/cuda/') ||
    pathname.startsWith('/api/update/') ||
    pathname.startsWith('/api/sd/jobs/') ||
    pathname.startsWith('/api/sd/upscale') ||
    pathname.startsWith('/api/sd/generate') ||
    pathname.startsWith('/api/sd/convert') ||
    pathname.startsWith('/api/video/') ||
    pathname.startsWith('/api/audio/tts') ||
    pathname.startsWith('/api/audio/voice-design') ||
    pathname.startsWith('/api/audio/custom-voice') ||
    pathname.startsWith('/api/audio/stt') ||
    pathname.startsWith('/api/audio/voices/import') ||
    pathname.startsWith('/api/audio/elevenlabs/pull') ||
    pathname.startsWith('/v1/audio/tts') ||
    pathname.startsWith('/v1/audio/voice-design') ||
    pathname.startsWith('/v1/audio/custom-voice') ||
    pathname.startsWith('/v1/audio/stt') ||
    pathname.startsWith('/v1/audio/voices/import') ||
    pathname.startsWith('/v1/audio/elevenlabs/pull') ||
    pathname.startsWith('/api/mobile-node/') ||
    pathname === '/api/auxiliary/generate' ||
    pathname === '/api/miniapps/risu/install' ||
    pathname === '/api/models/rescan' ||
    pathname === '/api/models/download' ||
    pathname === '/api/rag/parse-document' ||
    pathname === '/v1/embeddings' ||
    pathname === '/api/tools/web-search' ||
    pathname === '/api/tools/web-read' ||
    pathname === '/api/image/proxy' ||
    pathname === '/api/hub/proxy' ||
    pathname === '/api/llm/preload' ||
    pathname === '/api/engine/unload' ||
    pathname === '/api/engine/bmoe/reset-plan' ||
    pathname === '/api/bmoe/reset-plan'
  );
}

const MIME: Record<string, string> = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.avif': 'image/avif',
  '.gif': 'image/gif',
  '.mp3': 'audio/mpeg',
  '.wav': 'audio/wav',
  '.ogg': 'audio/ogg',
  '.webm': 'video/webm',
  '.mp4': 'video/mp4',
  '.avi': 'video/x-msvideo',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon',
  '.woff': 'font/woff',
  '.woff2': 'font/woff2',
  '.ttf': 'font/ttf',
  '.otf': 'font/otf',
  '.wasm': 'application/wasm',
  '.lua': 'text/plain; charset=utf-8',
  '.md': 'text/markdown; charset=utf-8',
  '.map': 'application/json',
  '.txt': 'text/plain; charset=utf-8',
};

const DEFAULT_CORS_ALLOW_HEADERS =
  'Authorization, Content-Type, Accept, X-Requested-With, Cache-Control, Pragma, X-Title, HTTP-Referer, x-api-key, anthropic-version';

const TRUSTED_APP_EXACT_ORIGINS = new Set([
  'rona-desktop://app',
  'capacitor://localhost',
  'ionic://localhost',
]);

export function isAllowedCorsOrigin(rawOrigin: string, req?: IncomingMessage): boolean {
  const origin = String(rawOrigin || '').trim();
  if (!origin || origin === 'null') return false;
  const lower = origin.toLowerCase();
  if (TRUSTED_APP_EXACT_ORIGINS.has(lower)) return true;

  let parsed: URL;
  try {
    parsed = new URL(origin);
  } catch {
    return false;
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return false;
  const host = parsed.hostname.toLowerCase();
  if (host === 'localhost' || host === '127.0.0.1' || host === '::1' || host === '[::1]') {
    return true;
  }
  const reqHost = typeof req?.headers?.host === 'string' ? req.headers.host.trim().toLowerCase() : '';
  if (reqHost && parsed.host.toLowerCase() === reqHost) {
    return true;
  }
  return false;
}

function setCors(res: ServerResponse, req?: IncomingMessage) {
  const rawOrigin = typeof req?.headers?.origin === 'string' ? req.headers.origin.trim() : '';
  const allowedOrigin = rawOrigin && isAllowedCorsOrigin(rawOrigin, req) ? rawOrigin : '';

  res.setHeader('Vary', 'Origin');
  if (allowedOrigin) {
    res.setHeader('Access-Control-Allow-Origin', allowedOrigin);
    res.setHeader('Access-Control-Allow-Private-Network', 'true');
  }
  res.setHeader('Access-Control-Allow-Methods', 'GET,HEAD,POST,PUT,PATCH,DELETE,OPTIONS');
  const reqHeaders = typeof req?.headers?.['access-control-request-headers'] === 'string'
    ? req.headers['access-control-request-headers'].trim()
    : '';
  res.setHeader(
    'Access-Control-Allow-Headers',
    reqHeaders ? `${DEFAULT_CORS_ALLOW_HEADERS}, ${reqHeaders}` : DEFAULT_CORS_ALLOW_HEADERS
  );
  res.setHeader('Access-Control-Expose-Headers', 'Content-Type, Content-Length');
  res.setHeader('Access-Control-Max-Age', '600');
}

function sendJson(res: ServerResponse, status: number, body: unknown) {
  if (res.headersSent) return;
  const text = JSON.stringify(body);
  res.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8', 'Content-Length': Buffer.byteLength(text), 'Cache-Control': 'no-store' });
  res.end(text);
}

function sendError(res: ServerResponse, status: number, message: string, field?: string, code?: string) {
  sendJson(res, status, {
    error: {
      message,
      type: status >= 500 ? 'server_error' : status === 409 ? 'conflict_error' : 'invalid_request_error',
      ...(field ? { field } : {}),
      ...(code ? { code } : {}),
    },
  });
}

function readBody(
  req: IncomingMessage,
  maxBytes = MAX_BODY,
  idleTimeoutMs = DEFAULT_BODY_IDLE_TIMEOUT_MS
): Promise<Buffer> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    let size = 0;
    let settled = false;
    let lastChunkAt = Date.now();
    let idleInterval: NodeJS.Timeout | null = null;

    const clearTimer = () => {
      if (idleInterval) {
        clearInterval(idleInterval);
        idleInterval = null;
      }
    };

    const fail = (err: Error) => {
      if (settled) return;
      settled = true;
      clearTimer();
      reject(err);
    };

    if (idleTimeoutMs > 0) {
      const checkIntervalMs = Math.max(50, Math.min(2000, Math.floor(idleTimeoutMs / 4) || 50));
      idleInterval = setInterval(() => {
        if (settled) {
          clearTimer();
          return;
        }
        if (Date.now() - lastChunkAt >= idleTimeoutMs) {
          fail(new HttpError(408, '요청 본문 수신 시간이 초과되었습니다.'));
          req.destroy();
        }
      }, checkIntervalMs);
    }

    req.on('data', (c: Buffer) => {
      if (settled) return;
      size += c.length;
      if (maxBytes > 0 && size > maxBytes) {
        fail(
          new HttpError(
            413,
            `요청 크기가 허용 한도(${Math.round(maxBytes / (1024 * 1024))}MB)를 초과했습니다.`
          )
        );
        req.destroy();
        return;
      }
      chunks.push(c);
      lastChunkAt = Date.now();
    });
    req.on('end', () => {
      if (settled) return;
      settled = true;
      clearTimer();
      resolve(Buffer.concat(chunks));
    });
    req.on('aborted', () => {
      fail(new HttpError(499, '클라이언트 연결이 중단되었습니다.'));
    });
    req.on('close', () => {
      if (!settled) {
        clearTimer();
        if (!req.complete) {
          fail(new HttpError(499, '클라이언트 연결이 중단되었습니다.'));
        }
      }
    });
    req.on('error', (err) => fail(err));
  });
}

async function readJson(req: IncomingMessage, maxBytes = MAX_BODY): Promise<Record<string, unknown>> {
  const buf = await readBody(req, maxBytes);
  if (buf.length === 0) return {};
  try {
    const parsed = JSON.parse(buf.toString('utf8')) as unknown;
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) return parsed as Record<string, unknown>;
    throw new Error('object expected');
  } catch {
    throw new HttpError(400, 'JSON 형식이 올바르지 않습니다.');
  }
}

function isLocalRequest(req: IncomingMessage): boolean {
  const addr = req.socket.remoteAddress || '';
  const local = addr === '127.0.0.1' || addr === '::1' || addr === '::ffff:127.0.0.1';
  return local && !req.headers['x-forwarded-for'];
}

function tokenEquals(a: string, b: string): boolean {
  const ab = Buffer.from(a);
  const bb = Buffer.from(b);
  return ab.length === bb.length && timingSafeEqual(ab, bb);
}

function isAuthorized(ctx: AppContext, req: IncomingMessage, url: URL): boolean {
  const cfg = ctx.config;
  if (!cfg.auth_enabled) return true;
  const rawOrigin = typeof req.headers.origin === 'string' ? req.headers.origin.trim() : '';
  const untrustedCrossOrigin = Boolean(rawOrigin) && !isAllowedCorsOrigin(rawOrigin, req);
  if (cfg.allow_localhost_without_auth && isLocalRequest(req) && !untrustedCrossOrigin) return true;
  const header = String(req.headers.authorization || '');
  const m = header.match(/^Bearer\s+(.+)$/i);
  const provided = m ? m[1].trim() : url.searchParams.get('token') || '';
  return Boolean(provided) && tokenEquals(provided, cfg.auth_token);
}

function pickString(obj: Record<string, unknown>, ...keys: string[]): string | undefined {
  for (const k of keys) {
    const v = obj[k];
    if (typeof v === 'string' && v.trim()) return v;
  }
  return undefined;
}

function pickNumber(obj: Record<string, unknown>, ...keys: string[]): number | undefined {
  for (const k of keys) {
    const v = obj[k];
    if (typeof v === 'number' && Number.isFinite(v)) return v;
    if (typeof v === 'string' && v.trim() !== '' && Number.isFinite(Number(v))) return Number(v);
  }
  return undefined;
}

function pickBool(obj: Record<string, unknown>, ...keys: string[]): boolean | undefined {
  for (const k of keys) {
    const v = obj[k];
    if (typeof v === 'boolean') return v;
  }
  return undefined;
}

function pickRecord(obj: Record<string, unknown>, ...keys: string[]): Record<string, unknown> | undefined {
  for (const k of keys) {
    const v = obj[k];
    if (v && typeof v === 'object' && !Array.isArray(v)) return v as Record<string, unknown>;
  }
  return undefined;
}

function normalizeSdBody(body: Record<string, unknown>): SdGenerateRequest {
  const lorasRaw = Array.isArray(body.loras) ? (body.loras as unknown[]) : [];
  const rawSigmas = body.custom_sigmas ?? body.customSigmas;
  const custom_sigmas =
    typeof rawSigmas === 'string'
      ? rawSigmas
      : Array.isArray(rawSigmas)
        ? rawSigmas.filter((n): n is number => typeof n === 'number' && Number.isFinite(n))
        : undefined;
  return {
    prompt: pickString(body, 'prompt') || '',
    negative_prompt: pickString(body, 'negative_prompt', 'negativePrompt'),
    width: pickNumber(body, 'width'),
    height: pickNumber(body, 'height'),
    steps: pickNumber(body, 'steps'),
    cfg_scale: pickNumber(body, 'cfg_scale', 'cfgScale'),
    seed: pickNumber(body, 'seed'),
    sampler: pickString(body, 'sampler', 'sampler_name'),
    scheduler: pickString(body, 'scheduler'),
    clip_skip: pickNumber(body, 'clip_skip', 'clipSkip'),
    flow_shift: pickNumber(body, 'flow_shift', 'flowShift'),
    auto_flow_shift: pickBool(body, 'auto_flow_shift', 'autoFlowShift'),
    eta: pickNumber(body, 'eta'),
    timestep_shift: pickNumber(body, 'timestep_shift', 'timestepShift', 'shifted_timestep'),
    shifted_timestep: pickNumber(body, 'shifted_timestep', 'timestep_shift', 'timestepShift'),
    custom_sigmas,
    batch_count: pickNumber(body, 'batch_count', 'batchCount', 'n_iter'),
    guidance: pickNumber(body, 'guidance'),
    distilled_guidance: pickNumber(body, 'distilled_guidance', 'distilledGuidance', 'imgDistilledCfg'),
    model: pickString(body, 'model', 'model_id', 'modelId'),
    vae: pickString(body, 'vae', 'vae_id', 'vaeId'),
    tae: pickString(body, 'tae', 'tae_id', 'taeId', 'taePath', 'tae_path'),
    tae_decode_mode: (() => {
      const raw = pickString(body, 'tae_decode_mode', 'taeDecodeMode')?.trim().toLowerCase();
      if (raw === 'fast_decode' || raw === 'draft_decode') return 'fast_decode';
      if (raw === 'tae_only') return 'tae_only';
      if (raw === 'preview_only' || raw === 'full') return 'preview_only';
      return undefined;
    })(),
    preview: (() => {
      const raw = pickString(body, 'preview', 'preview_mode', 'previewMode')?.trim().toLowerCase();
      return raw === 'tae' || raw === 'proj' || raw === 'none' ? raw : undefined;
    })(),
    clip_l: pickString(body, 'clip_l', 'clipL', 'clip_l_id'),
    clip_g: pickString(body, 'clip_g', 'clipG', 'clip_g_id'),
    t5xxl: pickString(body, 't5xxl', 't5xxl_id'),
    llm_encoder: pickString(body, 'llm_encoder', 'llmEncoder', 'llm_encoder_id'),
    tokenizer: pickString(body, 'tokenizer', 'tokenizer_id', 'tokenizerId', 'tokenizer_path'),
    loras: lorasRaw
      .filter((l): l is Record<string, unknown> => Boolean(l) && typeof l === 'object')
      .map((l) => ({
        id: pickString(l, 'id'),
        name: pickString(l, 'name'),
        path: pickString(l, 'path', 'filePath', 'relativePath', 'filename'),
        weight: pickNumber(l, 'weight', 'strength', 'multiplier'),
        enabled: typeof l.enabled === 'boolean' ? l.enabled : undefined,
      })),
    init_image: pickString(body, 'init_image', 'initImage', 'init_image_data_url'),
    ref_images: Array.isArray(body.ref_images)
      ? body.ref_images.filter((x): x is string => typeof x === 'string' && x.trim().length > 0)
      : Array.isArray(body.refImages)
        ? body.refImages.filter((x): x is string => typeof x === 'string' && x.trim().length > 0)
        : undefined,
    img_cfg: pickNumber(body, 'img_cfg', 'imgCfg'),
    denoising_strength: pickNumber(body, 'denoising_strength', 'denoisingStrength'),
    cache_mode: pickString(body, 'cache_mode', 'cacheMode'),
    cache_option: pickString(body, 'cache_option', 'cacheOption'),
    scm_mask: pickString(body, 'scm_mask', 'scmMask'),
    scm_policy_dynamic: pickBool(body, 'scm_policy_dynamic', 'scmPolicyDynamic'),
    stepCache: pickRecord(body, 'stepCache', 'step_cache'),
    enable_hr: pickBool(body, 'enable_hr', 'enableHr'),
    hr_upscaler: pickString(body, 'hr_upscaler', 'hrUpscaler'),
    hr_scale: pickNumber(body, 'hr_scale', 'hrScale'),
    hr_resize_x: pickNumber(body, 'hr_resize_x', 'hrResizeX'),
    hr_resize_y: pickNumber(body, 'hr_resize_y', 'hrResizeY'),
    hr_steps: pickNumber(body, 'hr_steps', 'hrSteps'),
    hr_second_pass_steps: pickNumber(body, 'hr_second_pass_steps', 'hrSecondPassSteps'),
    hr_tile_size: pickNumber(body, 'hr_tile_size', 'hrTileSize'),
    hires: pickRecord(body, 'hires'),
    hiresFix: pickRecord(body, 'hiresFix', 'hires_fix'),
    slg: pickRecord(body, 'slg'),
    vae_tiling_params: pickRecord(body, 'vae_tiling_params', 'vaeTilingParams'),
    vaeTiling: pickRecord(body, 'vaeTiling', 'vae_tiling'),
    sdcpp_ext: pickRecord(body, 'sdcpp_ext'),
    sdcppExt: pickRecord(body, 'sdcppExt'),
    sd: (() => {
      const baseSd =
        body.sd && typeof body.sd === 'object' ? { ...(body.sd as SdGenerateRequest['sd']) } : undefined;
      const rawTaeMode = pickString(body, 'tae_decode_mode', 'taeDecodeMode')?.trim().toLowerCase();
      if (rawTaeMode === 'tae_only' && !baseSd?.tae_decode_mode) {
        return { ...(baseSd || {}), tae_decode_mode: 'tae_only' as const };
      }
      return baseSd;
    })(),
  };
}

function normalizeVideoBody(body: Record<string, unknown>): VideoGenerateRequest {
  const rawInput = pickString(body, 'inputMode', 'input_mode');
  const rawFormat = pickString(body, 'output_format', 'outputFormat');
  return {
    inputMode: rawInput === 'i2v' ? 'i2v' : 't2v',
    prompt: pickString(body, 'prompt') || '',
    negative_prompt: pickString(body, 'negative_prompt', 'negativePrompt'),
    model: pickString(body, 'model', 'model_id', 'modelId'),
    modelPreset: pickString(body, 'modelPreset', 'model_preset'),
    vae: pickString(body, 'vae', 'vae_id', 'vaeId'),
    t5xxl: pickString(body, 't5xxl', 't5xxl_id'),
    llm_encoder: pickString(body, 'llm_encoder', 'llmEncoder', 'llm_encoder_id'),
    high_noise_model: pickString(body, 'high_noise_model', 'highNoiseModel'),
    clip_vision: pickString(body, 'clip_vision', 'clipVision'),
    width: pickNumber(body, 'width'),
    height: pickNumber(body, 'height'),
    durationSec: pickNumber(body, 'durationSec', 'duration_sec'),
    video_frames: pickNumber(body, 'video_frames', 'videoFrames', 'frameCount'),
    fps: pickNumber(body, 'fps'),
    steps: pickNumber(body, 'steps'),
    cfg_scale: pickNumber(body, 'cfg_scale', 'cfgScale'),
    flow_shift: pickNumber(body, 'flow_shift', 'flowShift'),
    seed: pickNumber(body, 'seed'),
    init_image: pickString(body, 'init_image', 'initImage', 'initImageDataUrl', 'init_image_data_url'),
    output_format: rawFormat === 'avi' || rawFormat === 'webp' || rawFormat === 'webm' ? rawFormat : undefined,
    sd: body.sd && typeof body.sd === 'object' ? (body.sd as VideoGenerateRequest['sd']) : undefined,
  };
}

// ───────────── 상태 ─────────────

async function buildStatus(ctx: AppContext, withLogs: boolean) {
  const gpu = ctx.gpu;
  ctx.triggerGpuRefresh();
  const rt = ctx.runtime;
  const counts: Record<string, number> = {};
  for (const m of ctx.catalog.models) counts[m.category] = (counts[m.category] || 0) + 1;
  const snap = ctx.manager.snapshot(withLogs);
  return {
    ok: true,
    name: 'rona-pc-server',
    version: ctx.appVersion || SERVER_VERSION,
    uptimeSec: Math.round((Date.now() - ctx.startedAt) / 1000),
    state: snap.state,
    stateLabel: snap.stateLabel,
    gpu: {
      backend: gpu.backend,
      deviceName: gpu.deviceName,
      vramTotalMb: gpu.vramTotalMb,
      vramFreeMb: gpu.vramFreeMb,
      vramUsedMb: gpu.vramUsedMb,
      driverVersion: gpu.driverVersion,
      computeCap: gpu.computeCap,
      smArch: gpu.smArch,
      detectedBy: gpu.detectedBy,
    },
    cuda: {
      source: rt.cuda.source,
      path: rt.cuda.path,
      version: rt.cuda.version,
      dlls: rt.cuda.dlls,
      notes: rt.cuda.notes,
    },
    runtime: {
      dir: rt.runtimeDir,
      llamaServer: rt.llamaServerPath,
      bmoeServer: rt.bmoeServerPath,
      bmoeCli: rt.bmoeCliPath,
      sdServer: rt.sdServerPath,
      sdCli: rt.sdCliPath,
      llamaReady: Boolean(ctx.config.llama_binary_path || rt.llamaServerPath),
      bmoeReady: Boolean(ctx.config.bmoe_binary_path || rt.bmoeServerPath),
      bmoeCudaPackReady: rt.bmoeCudaPackReady,
      bmoeVersion: rt.bmoeVersion || rt.manifest?.bmoe?.tag || '',
      sdReady: Boolean(ctx.config.sd_binary_path || rt.sdServerPath),
      sdCliReady: ctx.sdConverter.hasSdCliBinary(),
      manifest: rt.manifest,
      sizeBytes: withLogs ? getCachedRuntimeDirSize(rt.runtimeDir) : undefined,
      notes: rt.notes,
      install: { ...installState },
    },
    cpu: ctx.cpu,
    engine: { llm: snap.llm, sd: snap.sd, video: snap.video, queue: snap.queue },
    models: { counts, scannedAt: ctx.catalog.scannedAt, warnings: ctx.catalog.warnings },
    settings: {
      llmIdleTimeoutSec: ctx.config.llm_idle_timeout_sec,
      sdUnloadGraceSec: ctx.config.sd_unload_grace_sec,
      authEnabled: ctx.config.auth_enabled,
      ontologyAdviceEnabled: ctx.config.ontologyAdviceEnabled !== false,
      llmEngine: ctx.presets.llm_default.llm_engine || ctx.config.llm_engine || 'auto',
    },
  };
}

// ───────────── 채팅 프록시 ─────────────

function writeSseHeaders(res: ServerResponse) {
  res.writeHead(200, {
    'Content-Type': 'text/event-stream; charset=utf-8',
    'Cache-Control': 'no-cache, no-transform',
    Connection: 'keep-alive',
    'X-Accel-Buffering': 'no',
  });
  res.flushHeaders?.();
}

async function handleChat(
  ctx: AppContext,
  req: IncomingMessage,
  res: ServerResponse,
  localAgent: http.Agent = fallbackLocalUpstreamAgent
) {
  const body = await readJson(req);
  const stream = body.stream === true;
  const modelRef = typeof body.model === 'string' ? body.model : undefined;
  const clientAbort = new AbortController();
  res.on('close', () => {
    if (!res.writableEnded) clientAbort.abort();
  });
  try {
    await ctx.manager.withLlm({ modelRef, signal: clientAbort.signal }, async ({ port, preset, model, signal, engineKind }) => {
      const payload = mergeSamplingBody({ ...body, model: model.displayName }, preset, { engineKind });
      const toolsRejectedCache = getToolsRejectedCache(ctx);
      const toolsModelKey = `${engineKind}:${model.id}:${model.modifiedAt || 0}:${preset.jinja ? 1 : 0}`;
      const knownNoTools = engineKind === 'llama' && toolsRejectedCache.has(toolsModelKey);
      if (knownNoTools) {
        // LRU 갱신 후 실패가 확정된 모델의 tools 왕복을 생략합니다.
        toolsRejectedCache.delete(toolsModelKey);
        toolsRejectedCache.set(toolsModelKey, Date.now());
        delete payload.tools;
        delete payload.tool_choice;
      }
      const hasLlamaTools =
        engineKind === 'llama' && !knownNoTools && Array.isArray(payload.tools) && payload.tools.length > 0;

      const forwardOnce = (reqPayload: Record<string, unknown>, allowRetryWithoutTools: boolean, allowReusedSocketRetry = true) =>
        new Promise<'retry_without_tools' | 'done_ok' | 'done_err'>((resolve, reject) => {
          if (signal.aborted) {
            reject(new DOMException('Aborted', 'AbortError'));
            return;
          }
          const data = Buffer.from(JSON.stringify(reqPayload));
          const up = http.request(
            {
              host: '127.0.0.1',
              port,
              method: 'POST',
              path: '/v1/chat/completions',
              agent: localAgent,
              headers: { 'Content-Type': 'application/json', 'Content-Length': data.length },
            },
            (upRes) => {
              const upStatus = upRes.statusCode || 200;
              const upOk = upStatus >= 200 && upStatus < 300;
              if (!upOk) {
                const errChunks: Buffer[] = [];
                upRes.on('data', (c: Buffer) => errChunks.push(c));
                upRes.on('end', () => {
                  if (allowRetryWithoutTools && (upStatus === 400 || upStatus === 422)) {
                    ctx.logger(
                      `llama-server가 tools 포함 요청에 HTTP ${upStatus}을 반환해 tools/tool_choice를 제거하고 1회 자동 재시도합니다.`
                    );
                    resolve('retry_without_tools');
                    return;
                  }
                  const rawBuf = Buffer.concat(errChunks);
                  const errDetailText = rawBuf.toString('utf8');
                  ctx.manager.reportLlmInferenceStatus(port, upStatus, errDetailText);
                  const buf =
                    rawBuf.length > 0
                      ? rawBuf
                      : Buffer.from(
                          JSON.stringify({
                            error: {
                              message: 'LLM 서버 오류',
                              type: upStatus >= 500 ? 'server_error' : 'invalid_request_error',
                              code: upStatus,
                            },
                          }),
                          'utf8'
                        );
                  if (!res.headersSent) {
                    res.writeHead(upStatus, {
                      'Content-Type': String(upRes.headers['content-type'] || 'application/json; charset=utf-8'),
                      'Content-Length': buf.length,
                      'Cache-Control': 'no-store',
                    });
                  }
                  if (!res.writableEnded) res.end(buf);
                  resolve('done_err');
                });
                upRes.on('error', reject);
                return;
              }
              if (stream) {
                if (!res.headersSent) {
                  writeSseHeaders(res);
                  res.flushHeaders?.();
                }
                upRes.on('data', (c: Buffer) => {
                  if (!res.writableEnded) res.write(c);
                });
                upRes.on('end', () => {
                  ctx.manager.reportLlmInferenceStatus(port, upStatus);
                  if (!res.writableEnded) res.end();
                  resolve('done_ok');
                });
                upRes.on('error', reject);
              } else {
                const chunks: Buffer[] = [];
                upRes.on('data', (c: Buffer) => chunks.push(c));
                upRes.on('end', () => {
                  ctx.manager.reportLlmInferenceStatus(port, upStatus);
                  const buf = Buffer.concat(chunks);
                  if (!res.headersSent) {
                    res.writeHead(upStatus, {
                      'Content-Type': String(upRes.headers['content-type'] || 'application/json'),
                      'Content-Length': buf.length,
                    });
                  }
                  if (!res.writableEnded) {
                    res.end(buf);
                  }
                  resolve('done_ok');
                });
                upRes.on('error', reject);
              }
            }
          );
          const onAbort = () => up.destroy(new DOMException('Aborted', 'AbortError'));
          signal.addEventListener('abort', onAbort, { once: true });
          up.on('error', (e: NodeJS.ErrnoException) => {
            signal.removeEventListener('abort', onAbort);
            if (
              allowReusedSocketRetry &&
              up.reusedSocket &&
              !res.headersSent &&
              !signal.aborted &&
              (e.code === 'ECONNRESET' || e.code === 'EPIPE')
            ) {
              forwardOnce(reqPayload, allowRetryWithoutTools, false).then(resolve, reject);
              return;
            }
            reject(e);
          });
          up.setTimeout(0);
          up.on('close', () => signal.removeEventListener('abort', onAbort));
          up.write(data);
          up.end();
        });

      const firstOutcome = await forwardOnce(payload, hasLlamaTools);
      if (firstOutcome === 'retry_without_tools') {
        const retryPayload: Record<string, unknown> = { ...payload };
        delete retryPayload.tools;
        delete retryPayload.tool_choice;
        const retryOutcome = await forwardOnce(retryPayload, false);
        if (retryOutcome === 'done_ok') {
          rememberToolsRejected(toolsRejectedCache, toolsModelKey);
        }
      }
    });
    if (stream && res.headersSent && !res.writableEnded) res.end();
  } catch (err) {
    const aborted = err instanceof DOMException && err.name === 'AbortError';
    if (aborted) {
      if (!res.writableEnded) res.end();
      return;
    }
    const status = err instanceof HttpError ? err.status : 502;
    const message = err instanceof Error ? err.message : String(err);
    if (res.headersSent) {
      if (!res.writableEnded) {
        res.write(`data: ${JSON.stringify({ error: { message, code: status } })}\n\n`);
        res.write('data: [DONE]\n\n');
        res.end();
      }
    } else {
      sendError(res, status, message);
    }
  }
}

// ───────────── 정적 파일 ─────────────

function safeJoin(root: string, rel: string): string | null {
  let decoded: string;
  try {
    decoded = decodeURIComponent(rel);
  } catch {
    return null;
  }
  if (decoded.includes('\0')) return null;
  const target = path.resolve(root, `.${decoded.startsWith('/') ? decoded : `/${decoded}`}`);
  const base = path.resolve(root);
  if (target !== base && !target.startsWith(base + path.sep)) return null;
  return target;
}

function pipeFileStreamSafely(
  file: string,
  res: ServerResponse,
  req?: IncomingMessage,
  opts?: { start?: number; end?: number }
) {
  const stream = createReadStream(file, opts);
  const cleanup = () => {
    if (!stream.destroyed) stream.destroy();
  };
  req?.on('close', cleanup);
  stream.on('error', () => {
    cleanup();
    if (!res.headersSent) {
      sendError(res, 404, '파일을 읽지 못했습니다.');
    } else if (!res.writableEnded) {
      res.end();
    }
  });
  stream.pipe(res);
}

function serveFile(res: ServerResponse, file: string, extraHeaders: Record<string, string> = {}, req?: IncomingMessage) {
  const ext = path.extname(file).toLowerCase();
  let st: ReturnType<typeof statSync>;
  try {
    st = statSync(file);
  } catch {
    sendError(res, 404, '파일을 찾을 수 없습니다.');
    return;
  }
  if (!st.isFile()) {
    sendError(res, 404, '파일을 찾을 수 없습니다.');
    return;
  }
  const contentType = MIME[ext] || 'application/octet-stream';
  const rangeHeader = req?.headers.range;
  if (typeof rangeHeader === 'string' && rangeHeader.startsWith('bytes=')) {
    const m = rangeHeader.match(/^bytes=(\d*)-(\d*)$/);
    if (m) {
      const start = m[1] ? Number(m[1]) : 0;
      const end = m[2] ? Math.min(st.size - 1, Number(m[2])) : st.size - 1;
      if (Number.isFinite(start) && Number.isFinite(end) && start >= 0 && start <= end && start < st.size) {
        const chunkLen = end - start + 1;
        res.writeHead(206, {
          'Content-Type': contentType,
          'Content-Length': chunkLen,
          'Content-Range': `bytes ${start}-${end}/${st.size}`,
          'Accept-Ranges': 'bytes',
          'Cache-Control': ext === '.html' ? 'no-store' : 'public, max-age=300',
          ...extraHeaders,
        });
        pipeFileStreamSafely(file, res, req, { start, end });
        return;
      }
    }
  }
  res.writeHead(200, {
    'Content-Type': contentType,
    'Content-Length': st.size,
    'Accept-Ranges': 'bytes',
    'Cache-Control': ext === '.html' ? 'no-store' : 'public, max-age=300',
    ...extraHeaders,
  });
  pipeFileStreamSafely(file, res, req);
}

const BRIDGE_TAG = '<script src="/bridge/pc-rona-bridge.js"></script>';

function serveLanaIndex(res: ServerResponse, file: string) {
  let html = readFileSync(file, 'utf8');
  if (!html.includes('pc-rona-bridge.js')) {
    html = /<head[^>]*>/i.test(html) ? html.replace(/<head[^>]*>/i, (m) => `${m}\n    ${BRIDGE_TAG}`) : `${BRIDGE_TAG}\n${html}`;
  }
  const buf = Buffer.from(html, 'utf8');
  res.writeHead(200, { 'Content-Type': MIME['.html'], 'Content-Length': buf.length, 'Cache-Control': 'no-store' });
  res.end(buf);
}

function serveStatic(ctx: AppContext, url: URL, res: ServerResponse): boolean {
  const pathname = url.pathname;
  if (pathname === '/settings' || pathname === '/settings/') {
    const f = path.join(ctx.publicDir, 'settings', 'index.html');
    if (existsSync(f)) {
      serveFile(res, f);
      return true;
    }
    return false;
  }
  if (pathname === '/desktop' || pathname === '/desktop/' || pathname.startsWith('/desktop/')) {
    const desktopRoot = path.join(ctx.publicDir, 'desktop');
    const rel = pathname === '/desktop' || pathname === '/desktop/' ? '/index.html' : pathname.slice('/desktop'.length);
    let f = safeJoin(desktopRoot, rel);
    if (f && existsSync(f) && statSync(f).isDirectory()) {
      f = path.join(f, 'index.html');
    }
    if (f && existsSync(f) && statSync(f).isFile()) {
      serveFile(res, f);
      return true;
    }
    return false;
  }
  if (pathname === '/risu' || pathname === '/risu/' || pathname.startsWith('/risu/')) {
    const rel = pathname === '/risu' || pathname === '/risu/' ? '/index.html' : pathname.slice('/risu'.length);
    const risuRoots = [resolveRisuInstallDir(), path.join(ctx.publicDir, 'desktop', 'risu')];
    for (const risuRoot of risuRoots) {
      let f = safeJoin(risuRoot, rel);
      if (f && existsSync(f) && statSync(f).isDirectory()) {
        f = path.join(f, 'index.html');
      }
      if (f && existsSync(f) && statSync(f).isFile()) {
        const ext = path.extname(f).toLowerCase();
        const extra =
          ext === '.html' || path.basename(f) === 'kora-risu-bridge.js'
            ? { 'Cache-Control': 'no-store' }
            : undefined;
        serveFile(res, f, extra);
        return true;
      }
    }
    return false;
  }
  if (pathname.startsWith('/bridge/')) {
    const f = safeJoin(path.join(ctx.publicDir, 'bridge'), pathname.slice('/bridge'.length));
    if (f && existsSync(f) && statSync(f).isFile()) {
      serveFile(res, f, { 'Cache-Control': 'no-store' });
      return true;
    }
    return false;
  }
  const lanaRoot = path.join(ctx.publicDir, 'lana');
  if (pathname === '/' || pathname === '/index.html') {
    const f = path.join(lanaRoot, 'index.html');
    if (existsSync(f)) {
      serveLanaIndex(res, f);
      return true;
    }
    const page = Buffer.from(
      '<!doctype html><meta charset="utf-8"><title>RONA PC 서버</title><body style="font-family:sans-serif;padding:24px"><h2>라나 화면이 아직 준비되지 않았습니다.</h2><p><code>npm run sync:lana</code> 로 라나 빌드를 가져온 뒤 다시 열어 주세요.</p><p><a href="/settings">서버 설정 열기</a></p>',
      'utf8'
    );
    res.writeHead(200, { 'Content-Type': MIME['.html'], 'Content-Length': page.length });
    res.end(page);
    return true;
  }
  const f = safeJoin(lanaRoot, pathname);
  if (f && existsSync(f) && statSync(f).isFile()) {
    serveFile(res, f);
    return true;
  }
  return false;
}

// ───────────── 출력 폴더 ─────────────

const OUTPUT_NAME = /^[A-Za-z0-9._ \-()\uAC00-\uD7A3]+\.(png|jpg|jpeg|webp|webm|mp4|avi)$/i;

async function listOutputs(ctx: AppContext, limit: number, offset: number) {
  const dir = ctx.config.outputs_dir;
  let allNames: string[];
  try {
    allNames = await fsp.readdir(dir);
  } catch {
    return { total: 0, items: [] as unknown[] };
  }
  const nameSet = new Set(allNames);
  const outputNames = allNames.filter((n) => OUTPUT_NAME.test(n));
  const files: Array<{ name: string; mtime: number; size: number }> = [];
  const STAT_BATCH = 32;
  for (let i = 0; i < outputNames.length; i += STAT_BATCH) {
    const batch = outputNames.slice(i, i + STAT_BATCH);
    const stats = await Promise.all(
      batch.map(async (name) => {
        try {
          const st = await fsp.stat(path.join(dir, name));
          if (!st.isFile()) return null;
          return { name, mtime: st.mtimeMs, size: st.size };
        } catch {
          return null;
        }
      })
    );
    for (const entry of stats) {
      if (entry) files.push(entry);
    }
  }
  files.sort((a, b) => b.mtime - a.mtime);
  const slice = files.slice(offset, offset + limit);
  const items = await Promise.all(
    slice.map(async (f) => {
      let meta: Record<string, unknown> = {};
      const metaName = `${f.name}.json`;
      if (nameSet.has(metaName)) {
        const metaPath = path.join(dir, metaName);
        try {
          const metaSt = await fsp.stat(metaPath);
          const cached = getCachedOutputMeta(metaPath, metaSt.mtimeMs);
          if (cached) {
            meta = cached;
          } else {
            const raw = await fsp.readFile(metaPath, 'utf8');
            const parsed = JSON.parse(raw) as unknown;
            if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
              meta = parsed as Record<string, unknown>;
              setCachedOutputMeta(metaPath, metaSt.mtimeMs, meta);
            }
          }
        } catch {
          /* 메타 없음 또는 손상 */
        }
      }
      return {
        file: f.name,
        url: `/outputs/${encodeURIComponent(f.name)}`,
        sizeBytes: f.size,
        createdAt: new Date(f.mtime).toISOString(),
        ...meta,
      };
    })
  );
  return { total: files.length, items };
}

// ───────────── 라우터 ─────────────

async function route(
  ctx: AppContext,
  req: IncomingMessage,
  res: ServerResponse,
  sseRegistry?: ServerSseRegistry
) {
  req.socket?.setNoDelay?.(true);
  const url = new URL(req.url || '/', 'http://localhost');
  const method = (req.method || 'GET').toUpperCase();
  const p = url.pathname;
  setCors(res, req);

  if (method === 'OPTIONS') {
    res.writeHead(204);
    res.end();
    return;
  }

  if (p === '/api/ping') {
    sendJson(res, 200, { ok: true, name: 'rona-pc-server', version: ctx.appVersion || SERVER_VERSION, authRequired: ctx.config.auth_enabled });
    return;
  }

  if (isLongRunningRoute(p)) {
    req.setTimeout?.(0);
    res.setTimeout?.(0);
  } else {
    res.setTimeout?.(DEFAULT_SHORT_REQUEST_TIMEOUT_MS, () => {
      if (!res.headersSent) {
        sendError(res, 504, 'PC 서버 요청 처리 시간이 초과되었습니다.');
      } else if (!res.writableEnded) {
        res.destroy();
      }
    });
  }

  const protectedPath = p.startsWith('/api/') || p.startsWith('/v1/') || p.startsWith('/outputs/');
  if (protectedPath && !isAuthorized(ctx, req, url)) {
    res.setHeader('WWW-Authenticate', 'Bearer realm="rona-pc-server"');
    sendError(res, 401, '인증이 필요합니다. 서버 토큰을 확인해 주세요.');
    return;
  }

  if (method === 'GET' && p === '/api/status') {
    sendJson(res, 200, await buildStatus(ctx, url.searchParams.get('logs') === '1'));
    return;
  }
  if (method === 'GET' && p === '/api/models') {
    const cat = url.searchParams.get('category');
    const forceRefresh = url.searchParams.get('refresh') === '1';
    const catalog = ctx.getModelsCatalog(forceRefresh);
    const pub = publicCatalog(catalog);
    sendJson(res, 200, cat ? { ...pub, models: pub.models.filter((m) => m.category === cat) } : pub);
    return;
  }
  if (method === 'POST' && p === '/api/models/rescan') {
    const fresh = ctx.rescan();
    sendJson(res, 200, publicCatalog(fresh));
    return;
  }
  if (method === 'POST' && p === '/api/models/download') {
    const body = await readJson(req);
    try {
      const job = ctx.modelDownloader.startDownload({
        url: pickString(body, 'url', 'downloadUrl') || '',
        fileName: pickString(body, 'fileName', 'filename') || '',
        displayName: pickString(body, 'displayName', 'name'),
        category: pickString(body, 'category', 'targetCategory', 'targetRole', 'sdCategory'),
        authToken: pickString(body, 'authToken'),
        authProvider: (pickString(body, 'authProvider') || '') as 'huggingface' | 'civitai' | '',
        autoConvertGguf: pickBool(body, 'autoConvertGguf', 'autoConvert') === true,
        convertWeightType: pickString(body, 'convertWeightType', 'weightType'),
        deleteSourceAfterConvert: pickBool(body, 'deleteSourceAfterConvert', 'deleteSource') === true,
      });
      sendJson(res, 202, { ok: true, job });
    } catch (err) {
      const msg = err instanceof Error ? err.message : '모델 다운로드 시작에 실패했습니다.';
      const status = /이미 다른 모델/.test(msg) ? 409 : 400;
      sendError(res, status, msg);
    }
    return;
  }
  if (method === 'GET' && p === '/api/models/download/status') {
    const dlStatus = ctx.modelDownloader.getStatus();
    const convStatus = ctx.sdConverter.getStatus(dlStatus.active?.convertJobId || dlStatus.latest?.convertJobId || undefined);
    sendJson(res, 200, {
      ok: true,
      ...dlStatus,
      convert: convStatus.job,
      sdCliReady: convStatus.sdCliReady,
    });
    return;
  }
  if (method === 'POST' && p === '/api/models/download/cancel') {
    const result = ctx.modelDownloader.cancelDownload();
    sendJson(res, 200, result);
    return;
  }
  if (method === 'GET' && p === '/api/ontology/catalog') {
    sendJson(res, 200, {
      ok: true,
      catalog: getOntologyCatalog(),
      gpu: {
        backend: ctx.gpu.backend,
        deviceName: ctx.gpu.deviceName,
        vramTotalMb: ctx.gpu.vramTotalMb,
      },
    });
    return;
  }
  if (p === '/api/config') {
    if (method === 'GET') {
      sendJson(res, 200, {
        ...ctx.config,
        auth_token_custom: Boolean(ctx.config.auth_token_custom),
      });
      return;
    }
    if (method === 'PUT' || method === 'PATCH' || method === 'POST') {
      const body = await readJson(req);
      const nextBody: Record<string, unknown> = { ...body };
      const rawCustomPw =
        typeof body.server_password === 'string'
          ? body.server_password
          : typeof body.auth_token === 'string' && body.auth_token.trim() !== ctx.config.auth_token
            ? body.auth_token
            : undefined;
      if (rawCustomPw !== undefined && rawCustomPw.trim().length > 0) {
        const check = validateServerPassword(rawCustomPw);
        if (!check.ok) {
          throw new HttpError(400, check.error);
        }
        nextBody.auth_token = check.value;
        if (typeof body.auth_token_custom !== 'boolean') {
          nextBody.auth_token_custom = true;
        }
      } else if (typeof body.server_password === 'string' && body.server_password.trim().length === 0) {
        throw new HttpError(400, '서버 비밀번호는 4자 이상 입력해 주세요.');
      }
      delete nextBody.server_password;
      const out = ctx.applyConfig(nextBody as never);
      if ('llm_engine' in body && body.llm_engine !== undefined && out.config.llm_engine) {
        ctx.applyPresets({
          ...ctx.presets,
          llm_default: sanitizeLlmPreset({ ...ctx.presets.llm_default, llm_engine: out.config.llm_engine }, ctx.presets.llm_default),
        });
        ctx.manager.notifyEngineSettingsUpdated({ llmChanged: true });
      }
      sendJson(res, 200, {
        config: {
          ...out.config,
          auth_token_custom: Boolean(out.config.auth_token_custom),
        },
        restartRequired: out.restartRequired,
        models: publicCatalog(ctx.catalog).counts,
      });
      return;
    }
  }
  if (p === '/api/presets') {
    if (method === 'GET') {
      sendJson(res, 200, { ...ctx.presets, recommended: ctx.recommended(), cpu: ctx.cpu });
      return;
    }
    if (method === 'PUT' || method === 'PATCH') {
      const body = await readJson(req);
      const merged = mergePresetPayload(ctx.presets, body).store;
      const warnings: Record<string, string[]> = {};
      const guardedLlm: Record<string, (typeof merged.llm)[string]> = {};
      const touched = body.llm && typeof body.llm === 'object' ? Object.keys(body.llm as Record<string, unknown>) : [];
      for (const [id, preset] of Object.entries(merged.llm)) {
        if (!touched.includes(id)) {
          guardedLlm[id] = preset;
          continue;
        }
        const g = applyLlmSafetyGuards(preset);
        guardedLlm[id] = g.preset;
        if (g.warnings.length > 0) warnings[id] = g.warnings;
      }
      let llmDefault = merged.llm_default;
      if (body.llm_default) {
        const g = applyLlmSafetyGuards(llmDefault);
        llmDefault = g.preset;
        if (g.warnings.length > 0) warnings.llm_default = g.warnings;
      }
      const finalStore = { ...merged, llm: guardedLlm, llm_default: llmDefault };
      ctx.applyPresets(finalStore);
      const impact = ctx.manager.notifyEngineSettingsUpdated({
        sdChanged: Boolean(body.sd_default || body.sd),
        llmChanged: Boolean(body.llm_default || body.llm),
      });
      sendJson(res, 200, { ...finalStore, warnings, ...impact });
      return;
    }
  }
  if (p === '/api/engine/settings') {
    const buildPayload = (
      sdModelId: string,
      llmModelId: string,
      extra?: {
        warnings?: string[];
        sdInvalidated?: boolean;
        llmRunning?: boolean;
        llmBusy?: boolean;
        llmReloadOnNextRequest?: boolean;
        appliedMessage?: string;
      }
    ) => {
      const snap = ctx.manager.snapshot(false);
      const sdBase = sdModelId && ctx.presets.sd[sdModelId] ? ctx.presets.sd[sdModelId] : ctx.presets.sd_default;
      const llmBase = llmModelId && ctx.presets.llm[llmModelId] ? ctx.presets.llm[llmModelId] : ctx.presets.llm_default;
      return {
        ok: true,
        sdModelId,
        llmModelId,
        sd: { ...sdBase, sd_unload_grace_sec: ctx.config.sd_unload_grace_sec },
        llm: { ...llmBase, llm_idle_timeout_sec: ctx.config.llm_idle_timeout_sec },
        sd_default: ctx.presets.sd_default,
        llm_default: ctx.presets.llm_default,
        sd_models: ctx.presets.sd,
        llm_models: ctx.presets.llm,
        ontologyAdviceEnabled: ctx.config.ontologyAdviceEnabled !== false,
        server: {
          llm_idle_timeout_sec: ctx.config.llm_idle_timeout_sec,
          sd_unload_grace_sec: ctx.config.sd_unload_grace_sec,
          ontologyAdviceEnabled: ctx.config.ontologyAdviceEnabled !== false,
          llm_engine: ctx.presets.llm_default.llm_engine ?? ctx.config.llm_engine ?? 'auto',
        },
        recommended: ctx.recommended(),
        cpu: ctx.cpu,
        engine: {
          state: snap.state,
          stateLabel: snap.stateLabel,
          llmRunning: snap.llm.running,
          llmEngineKind: snap.llm.engineKind,
          llmEngineMode: snap.llm.engineMode,
          llmActiveBackend: snap.llm.activeBackend,
          llmRoutingReason: snap.llm.routingReason,
          llmModelId: snap.llm.modelId,
          llmModelName: snap.llm.modelName,
          sdRunning: snap.sd.running,
          sdModelName: snap.sd.modelName,
        },
        ...(extra ?? {}),
      };
    };

    if (method === 'GET') {
      const sdModelId = (url.searchParams.get('sdModel') || '').trim();
      const llmModelId = (url.searchParams.get('llmModel') || '').trim();
      sendJson(res, 200, buildPayload(sdModelId, llmModelId));
      return;
    }
    if (method === 'PATCH' || method === 'POST' || method === 'PUT') {
      const body = await readJson(req);
      const sdModelId = typeof body.sdModelId === 'string' ? body.sdModelId.trim() : '';
      const llmModelId = typeof body.llmModelId === 'string' ? body.llmModelId.trim() : '';
      const resetSdModel = body.resetSdModel === true;
      const resetLlmModel = body.resetLlmModel === true;

      const serverRaw: Record<string, unknown> =
        body.server && typeof body.server === 'object' && !Array.isArray(body.server)
          ? { ...(body.server as Record<string, unknown>) }
          : {};
      if ('llm_idle_timeout_sec' in body && body.llm_idle_timeout_sec !== undefined) {
        serverRaw.llm_idle_timeout_sec = body.llm_idle_timeout_sec;
      }
      if ('sd_unload_grace_sec' in body && body.sd_unload_grace_sec !== undefined) {
        serverRaw.sd_unload_grace_sec = body.sd_unload_grace_sec;
      }
      if ('ontologyAdviceEnabled' in body && body.ontologyAdviceEnabled !== undefined) {
        serverRaw.ontologyAdviceEnabled = body.ontologyAdviceEnabled;
      }
      if ('llm_engine' in body && body.llm_engine !== undefined) {
        serverRaw.llm_engine = body.llm_engine;
      }

      let sdRaw: Record<string, unknown> | undefined;
      if ('sd' in body && body.sd !== undefined) {
        if (!body.sd || typeof body.sd !== 'object' || Array.isArray(body.sd)) {
          sendError(res, 400, '이미지 엔진 설정 형식이 올바르지 않습니다.', 'sd');
          return;
        }
        sdRaw = { ...(body.sd as Record<string, unknown>) };
        if ('sd_unload_grace_sec' in sdRaw && sdRaw.sd_unload_grace_sec !== undefined) {
          serverRaw.sd_unload_grace_sec = sdRaw.sd_unload_grace_sec;
          delete sdRaw.sd_unload_grace_sec;
        }
        if ('ontologyAdviceEnabled' in sdRaw && sdRaw.ontologyAdviceEnabled !== undefined) {
          serverRaw.ontologyAdviceEnabled = sdRaw.ontologyAdviceEnabled;
          delete sdRaw.ontologyAdviceEnabled;
        }
      }

      let llmRaw: Record<string, unknown> | undefined;
      if ('llm' in body && body.llm !== undefined) {
        if (!body.llm || typeof body.llm !== 'object' || Array.isArray(body.llm)) {
          sendError(res, 400, 'LLM 엔진 설정 형식이 올바르지 않습니다.', 'llm');
          return;
        }
        llmRaw = { ...(body.llm as Record<string, unknown>) };
        if ('llm_idle_timeout_sec' in llmRaw && llmRaw.llm_idle_timeout_sec !== undefined) {
          serverRaw.llm_idle_timeout_sec = llmRaw.llm_idle_timeout_sec;
          delete llmRaw.llm_idle_timeout_sec;
        }
      }
      // 전역 기본 설정일 때 server.llm_engine과 llm_default.llm_engine을 동기화
      if (!llmModelId) {
        if (llmRaw && 'llm_engine' in llmRaw && llmRaw.llm_engine !== undefined && serverRaw.llm_engine === undefined) {
          serverRaw.llm_engine = llmRaw.llm_engine;
        } else if (serverRaw.llm_engine !== undefined) {
          llmRaw = { ...(llmRaw ?? {}), llm_engine: serverRaw.llm_engine };
        }
      }

      const sdCheck = sdRaw ? validateSdPresetPatch(sdRaw) : null;
      if (sdCheck && !sdCheck.ok) {
        sendError(res, 400, sdCheck.message, sdCheck.field);
        return;
      }
      const llmCheck = llmRaw ? validateLlmPresetPatch(llmRaw) : null;
      if (llmCheck && !llmCheck.ok) {
        sendError(res, 400, llmCheck.message, llmCheck.field);
        return;
      }
      const srvCheck = Object.keys(serverRaw).length > 0 ? validateServerEnginePatch(serverRaw) : null;
      if (srvCheck && !srvCheck.ok) {
        sendError(res, 400, srvCheck.message, srvCheck.field);
        return;
      }

      const nextPresets = {
        llm_default: ctx.presets.llm_default,
        sd_default: ctx.presets.sd_default,
        llm: { ...ctx.presets.llm },
        sd: { ...ctx.presets.sd },
      };
      const warnings: string[] = [];
      let sdChanged = false;
      let llmChanged = false;

      if (resetSdModel && sdModelId) {
        delete nextPresets.sd[sdModelId];
        sdChanged = true;
      } else if (sdCheck && sdCheck.ok && Object.keys(sdCheck.value).length > 0) {
        if (sdModelId) {
          const base = nextPresets.sd[sdModelId] ?? nextPresets.sd_default;
          nextPresets.sd[sdModelId] = sanitizeSdPreset(sdCheck.value, base);
        } else {
          nextPresets.sd_default = sanitizeSdPreset(sdCheck.value, nextPresets.sd_default);
        }
        sdChanged = true;
      }

      if (resetLlmModel && llmModelId) {
        delete nextPresets.llm[llmModelId];
        llmChanged = true;
      } else if (llmCheck && llmCheck.ok && Object.keys(llmCheck.value).length > 0) {
        const base = llmModelId ? (nextPresets.llm[llmModelId] ?? nextPresets.llm_default) : nextPresets.llm_default;
        const sanitized = sanitizeLlmPreset({ ...base, ...llmCheck.value }, base);
        const guarded = applyLlmSafetyGuards(sanitized);
        if (guarded.warnings.length > 0) warnings.push(...guarded.warnings);
        if (llmModelId) nextPresets.llm[llmModelId] = guarded.preset;
        else nextPresets.llm_default = guarded.preset;
        llmChanged = true;
      }

      if (srvCheck && srvCheck.ok && Object.keys(srvCheck.value).length > 0) {
        ctx.applyConfig(srvCheck.value);
        if (srvCheck.value.sd_unload_grace_sec !== undefined) sdChanged = true;
        if (srvCheck.value.llm_idle_timeout_sec !== undefined || srvCheck.value.llm_engine !== undefined) {
          llmChanged = true;
        }
      }

      if (sdChanged || llmChanged) {
        ctx.applyPresets(nextPresets);
      }

      const impact = ctx.manager.notifyEngineSettingsUpdated({ sdChanged, llmChanged });
      let appliedMessage = '설정이 저장되었습니다.';
      if (sdChanged && llmChanged) {
        appliedMessage = impact.llmReloadOnNextRequest
          ? '저장됨 — 다음 이미지 생성 및 다음 대화 요청 시 새 설정으로 다시 불러옵니다.'
          : '저장됨 — 다음 이미지 생성 및 대화 로드부터 적용됩니다.';
      } else if (sdChanged) {
        appliedMessage = '저장됨 — 다음 이미지 생성부터 적용됩니다.';
      } else if (llmChanged) {
        appliedMessage = impact.llmReloadOnNextRequest
          ? '저장됨 — 다음 대화 요청 시 새 설정으로 LLM을 다시 불러옵니다.'
          : '저장됨 — 다음 대화 로드부터 적용됩니다.';
      }

      sendJson(res, 200, buildPayload(sdModelId, llmModelId, { warnings, ...impact, appliedMessage }));
      return;
    }
  }
  if (method === 'POST' && p === '/api/engine/unload') {
    await ctx.manager.unloadAll();
    sendJson(res, 200, { ok: true, ...ctx.manager.snapshot() });
    return;
  }
  if (method === 'POST' && (p === '/api/engine/bmoe/reset-plan' || p === '/api/bmoe/reset-plan')) {
    const result = await ctx.manager.resetBmoePlan();
    sendJson(res, 200, result);
    return;
  }
  if (method === 'GET' && p === '/api/engine/logs') {
    const limit = Number(url.searchParams.get('limit') || 120);
    const safeLimit = Number.isFinite(limit) ? limit : 120;
    const scope = (url.searchParams.get('scope') || '').trim().toLowerCase();
    const logs = ctx.manager.getLlmLogs(safeLimit);
    const sdLogs = ctx.manager.getSdLogs(safeLimit);
    const serverLogs = ctx.getRecentServerLogs(safeLimit);
    sendJson(res, 200, {
      ok: true,
      state: ctx.manager.state,
      stateLabel: STATE_LABELS[ctx.manager.state],
      ...logs,
      ...(scope === 'sd' ? { lines: sdLogs.lines } : {}),
      ...(scope === 'all' ? { lines: [...serverLogs, ...sdLogs.lines, ...logs.lines].slice(-safeLimit) } : {}),
      sdLogs: sdLogs.lines,
      serverLogs,
    });
    return;
  }
  if (method === 'GET' && p === '/api/sd/logs') {
    const limit = Number(url.searchParams.get('limit') || 120);
    const safeLimit = Number.isFinite(limit) ? limit : 120;
    const sdLogs = ctx.manager.getSdLogs(safeLimit);
    const serverLogs = ctx.getRecentServerLogs(safeLimit);
    sendJson(res, 200, {
      ok: true,
      state: ctx.manager.state,
      stateLabel: STATE_LABELS[ctx.manager.state],
      ...sdLogs,
      serverLogs,
    });
    return;
  }
  if (p === '/api/runtime') {
    sendJson(res, 200, {
      runtime: { ...ctx.runtime, manifest: ctx.runtime.manifest },
      install: { ...installState },
    });
    return;
  }
  if (method === 'POST' && (p === '/api/runtime/ensure' || p === '/api/runtime/ensure-bmoe')) {
    if (installState.running) {
      sendJson(res, 202, { ok: true, install: { ...installState } });
      return;
    }
    const body = await readJson(req).catch(() => ({} as Record<string, unknown>));
    const wantBmoe = p === '/api/runtime/ensure-bmoe' || body.target === 'bmoe';
    const job = wantBmoe
      ? ensureBmoeRuntimeBinary(ctx.config.runtime_dir, ctx.gpu.backend, { force: body.force === true })
      : ensureRuntimeBinaries(ctx.config.runtime_dir, ctx.gpu.backend, { force: body.force === true });
    void job
      .then(() => ctx.refreshRuntime())
      .catch((e) => ctx.logger(`런타임 준비 실패: ${e instanceof Error ? e.message : String(e)}`));
    sendJson(res, 202, { ok: true, install: { ...installState, running: true } });
    return;
  }

  if (method === 'GET' && p === '/api/update/status') {
    sendJson(res, 200, {
      ok: true,
      update: ctx.updater.getStatus(),
      activeWork: ctx.manager.getActiveWorkStatus(),
      preservedPaths: [...UPDATE_PRESERVED_PATHS],
    });
    return;
  }
  if (method === 'POST' && p === '/api/update/check') {
    const update = await ctx.updater.check();
    sendJson(res, 200, {
      ok: update.status !== 'error',
      update,
      activeWork: ctx.manager.getActiveWorkStatus(),
      preservedPaths: [...UPDATE_PRESERVED_PATHS],
    });
    return;
  }
  if (method === 'POST' && p === '/api/update/download') {
    const body = await readJson(req).catch(() => ({} as Record<string, unknown>));
    const autoApply = body.autoApply === true;
    const activeWork = ctx.manager.getActiveWorkStatus();
    if (autoApply && activeWork.busy) {
      sendJson(res, 409, {
        ok: false,
        busy: true,
        activeWork,
        update: ctx.updater.getStatus(),
        preservedPaths: [...UPDATE_PRESERVED_PATHS],
        error: {
          message: activeWork.reason,
          type: 'conflict_error',
          code: 'ENGINE_BUSY',
        },
      });
      return;
    }
    const update = ctx.updater.startDownload({
      autoApply,
      onReady: autoApply
        ? () => {
            const latestWork = ctx.manager.getActiveWorkStatus();
            if (latestWork.busy) {
              ctx.updater.markDeferredForBusy(latestWork.reason);
              ctx.logger(`자동 업데이트 적용 보류: ${latestWork.reason}`);
              return;
            }
            void ctx.updater
              .apply({
                unloadAll: () => ctx.manager.unloadAll(),
                shutdownServer: ctx.requestShutdown,
              })
              .catch((e) => ctx.logger(`자동 업데이트 적용 실패: ${e instanceof Error ? e.message : String(e)}`));
          }
        : undefined,
    });
    sendJson(res, 202, {
      ok: true,
      update,
      activeWork,
      preservedPaths: [...UPDATE_PRESERVED_PATHS],
    });
    return;
  }
  if (method === 'POST' && p === '/api/update/apply') {
    const activeWork = ctx.manager.getActiveWorkStatus();
    if (activeWork.busy) {
      sendJson(res, 409, {
        ok: false,
        busy: true,
        activeWork,
        update: ctx.updater.getStatus(),
        preservedPaths: [...UPDATE_PRESERVED_PATHS],
        error: {
          message: activeWork.reason,
          type: 'conflict_error',
          code: 'ENGINE_BUSY',
        },
      });
      return;
    }
    try {
      const update = await ctx.updater.apply({
        unloadAll: () => ctx.manager.unloadAll(),
        shutdownServer: ctx.requestShutdown,
      });
      sendJson(res, 202, {
        ok: true,
        update,
        activeWork,
        preservedPaths: [...UPDATE_PRESERVED_PATHS],
      });
    } catch (err) {
      throw new HttpError(400, err instanceof Error ? err.message : String(err));
    }
    return;
  }

  if (method === 'GET' && p === '/v1/models') {
    const llms = ctx.getModelsCatalog(false).models.filter((m) => m.category === 'llm').map(toPublic);
    const seenIds = new Set<string>();
    const modelData: Array<Record<string, unknown>> = [];
    for (const m of llms) {
      seenIds.add(m.id);
      modelData.push({
        id: m.id,
        object: 'model',
        created: Math.floor(m.modifiedAt / 1000),
        owned_by: 'rona-pc-server',
        name: m.displayName,
        filename: m.filename,
        size: m.sizeBytes,
        is_moe: Boolean(m.gguf?.isMoe),
        expert_count: m.gguf?.expertCount ?? 0,
        architecture: m.gguf?.architecture ?? '',
      });
    }
    const embeddingModels = listInstalledEmbeddingModels(ctx.config);
    for (const em of embeddingModels) {
      if (seenIds.has(em.id)) continue;
      seenIds.add(em.id);
      modelData.push({
        id: em.id,
        object: 'model',
        created: Math.floor(em.modifiedAt / 1000),
        owned_by: 'rona-pc-server',
        name: em.displayName,
        filename: em.filename,
        size: em.sizeBytes,
        capability: 'embedding',
        is_embedding: true,
        pooling: em.pooling,
        dimensions: em.dimensions,
      });
    }
    sendJson(res, 200, {
      object: 'list',
      data: modelData,
    });
    return;
  }
  if (method === 'POST' && p === '/v1/embeddings') {
    const body = await readJson(req);
    const rawInput = body.input;
    const isValidInput =
      typeof rawInput === 'string' ||
      (Array.isArray(rawInput) && rawInput.length > 0 && rawInput.every((item) => typeof item === 'string'));
    if (!isValidInput || (typeof rawInput === 'string' && rawInput.length === 0)) {
      sendError(res, 400, '임베딩 요청의 input 필드는 비어 있지 않은 문자열 또는 문자열 배열이어야 합니다.', 'input');
      return;
    }
    const rawRole = pickString(body, 'input_role', 'inputRole');
    const inputRole: EmbeddingInputRole | undefined =
      rawRole === 'query' || rawRole === 'document' ? rawRole : undefined;
    const rawFormat = pickString(body, 'encoding_format', 'encodingFormat');
    const encodingFormat = rawFormat === 'base64' ? 'base64' : rawFormat === 'float' ? 'float' : undefined;
    try {
      const result = await runEmbeddings(
        ctx.config,
        ctx.runtime,
        {
          model: pickString(body, 'model'),
          input: rawInput as string | string[],
          encodingFormat,
          inputRole,
        },
        ctx.logger
      );
      sendJson(res, 200, result);
    } catch (err) {
      if (err instanceof EmbeddingRuntimeError) {
        sendError(res, err.status, err.message, undefined, err.code);
      } else {
        sendError(res, 500, err instanceof Error ? err.message : String(err));
      }
    }
    return;
  }
  if (method === 'POST' && p === '/v1/chat/completions') {
    await handleChat(ctx, req, res, sseRegistry?.localUpstreamAgent ?? fallbackLocalUpstreamAgent);
    return;
  }
  if (method === 'POST' && p === '/api/llm/preload') {
    const body = await readJson(req);
    const modelRef = typeof body.model === 'string' && body.model.trim() ? body.model.trim() : undefined;
    const result = await ctx.manager.preloadLlm(modelRef);
    sendJson(res, 200, result);
    return;
  }

  if (method === 'POST' && p === '/api/sd/generate') {
    const body = await readJson(req);
    const job = ctx.manager.createSdJob(normalizeSdBody(body));
    sendJson(res, 202, { id: job.id, job });
    return;
  }
  if (method === 'POST' && p === '/api/sd/upscale') {
    const body = await readJson(req);
    const clientAbort = new AbortController();
    res.on('close', () => {
      if (!res.writableEnded) clientAbort.abort();
    });
    const upReq: SdUpscaleRequest = {
      image: pickString(body, 'image', 'image_b64', 'dataUrl') || '',
      upscaler_model: pickString(body, 'upscaler_model', 'upscalerModel', 'upscaler', 'model'),
      upscale_factor: pickNumber(body, 'upscale_factor', 'upscaleFactor', 'scale'),
      repeats: pickNumber(body, 'repeats'),
      tile_size: pickNumber(body, 'tile_size', 'tileSize'),
      sd: body.sd && typeof body.sd === 'object' ? (body.sd as SdUpscaleRequest['sd']) : undefined,
    };
    const result = await ctx.manager.upscaleImage(upReq, clientAbort.signal);
    sendJson(res, 200, result);
    return;
  }

  // ───────────── 체크포인트 GGUF 양자화 및 INT8 역양자화 변환 API (/api/sd/convert*) ─────────────
  if (method === 'POST' && p === '/api/sd/convert') {
    const body = await readJson(req);
    try {
      const job = ctx.sdConverter.startConversion({
        modelId: pickString(body, 'modelId', 'id'),
        modelRef: pickString(body, 'modelRef', 'model', 'modelPath', 'relativePath', 'fileName'),
        weightType: pickString(body, 'weightType', 'weight_type', 'grade', 'quant') || 'q8_0',
        deleteSource: pickBool(body, 'deleteSource', 'delete_source') === true,
        overwrite: pickBool(body, 'overwrite') === true,
        tensorTypeRules: pickString(body, 'tensorTypeRules', 'tensor_type_rules'),
        threads: pickNumber(body, 'threads', 'cpuThreads'),
      });
      sendJson(res, 202, { ok: true, id: job.id, job });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'GGUF 양자화 변환을 시작하지 못했습니다.';
      const status = /이미 다른 체크포인트/.test(msg)
        ? 409
        : /sd-cli/.test(msg)
          ? 503
          : /찾지 못했습니다|찾을 수 없습니다/.test(msg)
            ? 404
            : 400;
      sendError(res, status, msg);
    }
    return;
  }
  if (method === 'GET' && p === '/api/sd/convert/status') {
    const jobId = url.searchParams.get('id') || undefined;
    sendJson(res, 200, { ok: true, ...ctx.sdConverter.getStatus(jobId) });
    return;
  }
  if (method === 'POST' && p === '/api/sd/convert/cancel') {
    const body = await readJson(req).catch(() => ({} as Record<string, unknown>));
    const jobId = pickString(body, 'id', 'jobId');
    const result = await ctx.sdConverter.cancelConversion(jobId);
    sendJson(res, 200, result);
    return;
  }
  const sdConvJobMatch = p.match(/^\/api\/sd\/convert\/jobs\/([^/]+)(\/cancel)?$/);
  if (sdConvJobMatch) {
    const jobId = decodeURIComponent(sdConvJobMatch[1]);
    if (sdConvJobMatch[2] === '/cancel' && method === 'POST') {
      const result = await ctx.sdConverter.cancelConversion(jobId);
      sendJson(res, 200, result);
      return;
    }
    if (!sdConvJobMatch[2] && method === 'GET') {
      const st = ctx.sdConverter.getStatus(jobId);
      if (!st.job) {
        sendError(res, 404, '변환 작업을 찾을 수 없습니다.');
        return;
      }
      sendJson(res, 200, { ok: true, ...st });
      return;
    }
  }

  // ───────────── 모바일 노드 프록시 (/api/mobile-node/*) ─────────────
  if (method === 'GET' && p === '/api/mobile-node/status') {
    const mobileCfg = sanitizeMobileNodeConfig(ctx.config.mobileNode, defaultMobileNodeConfig());
    const pingAbort = new AbortController();
    const onClose = () => {
      if (!res.writableEnded) pingAbort.abort();
    };
    res.on('close', onClose);
    const ping = mobileCfg.baseUrl
      ? await pingMobileNode(mobileCfg, { timeoutMs: 3500, signal: pingAbort.signal }).finally(() => {
          res.off('close', onClose);
        })
      : { ok: false, reachable: false, latencyMs: 0, baseUrl: '', error: '모바일 노드 주소가 설정되어 있지 않습니다.' };
    if (!mobileCfg.baseUrl) res.off('close', onClose);
    if (res.writableEnded || res.destroyed) return;
    sendJson(res, 200, {
      ok: true,
      config: {
        enabled: mobileCfg.enabled,
        baseUrl: mobileCfg.baseUrl,
        label: mobileCfg.label,
        preferMobileAiCore: mobileCfg.preferMobileAiCore,
        hasToken: Boolean(mobileCfg.token),
      },
      ping,
      auxiliary: sanitizeAuxiliaryConfig(ctx.config.auxiliary, defaultAuxiliaryConfig()),
    });
    return;
  }
  if (method === 'POST' && p === '/api/mobile-node/config') {
    const body = await readJson(req);
    const prevMobile = sanitizeMobileNodeConfig(ctx.config.mobileNode, defaultMobileNodeConfig());
    const nextMobile = sanitizeMobileNodeConfig(
      {
        ...prevMobile,
        ...(body.mobileNode && typeof body.mobileNode === 'object' ? (body.mobileNode as Record<string, unknown>) : body),
      },
      prevMobile
    );
    const patch: Record<string, unknown> = { mobileNode: nextMobile };
    if (body.auxiliary && typeof body.auxiliary === 'object') {
      const prevAux = sanitizeAuxiliaryConfig(ctx.config.auxiliary, defaultAuxiliaryConfig());
      patch.auxiliary = sanitizeAuxiliaryConfig(body.auxiliary, prevAux);
    }
    if (body.audio && typeof body.audio === 'object') {
      const prevAudio = sanitizeAudioConfig(ctx.config.audio, defaultAudioConfig());
      patch.audio = sanitizeAudioConfig(body.audio, prevAudio);
    }
    ctx.applyConfig(patch as never);
    const ping = nextMobile.baseUrl
      ? await pingMobileNode(nextMobile, { timeoutMs: 5000 })
      : { ok: false, reachable: false, latencyMs: 0, baseUrl: '' };
    sendJson(res, 200, {
      ok: true,
      config: {
        enabled: nextMobile.enabled,
        baseUrl: nextMobile.baseUrl,
        label: nextMobile.label,
        preferMobileAiCore: nextMobile.preferMobileAiCore,
        hasToken: Boolean(nextMobile.token),
      },
      ping,
      auxiliary: ctx.config.auxiliary,
      audio: ctx.config.audio,
    });
    return;
  }
  if (method === 'GET' && p === '/api/mobile-node/models') {
    const data = await fetchMobileNodeModels(ctx.config.mobileNode);
    sendJson(res, 200, data);
    return;
  }
  if (method === 'POST' && p === '/api/mobile-node/llm/chat') {
    const body = await readJson(req);
    const clientAbort = new AbortController();
    res.on('close', () => {
      if (!res.writableEnded) clientAbort.abort();
    });
    await proxyMobileNodeLlmChat(ctx.config.mobileNode, body, res, clientAbort.signal);
    return;
  }
  if (method === 'POST' && p === '/api/mobile-node/aicore/generate') {
    const body = await readJson(req);
    const clientAbort = new AbortController();
    res.on('close', () => {
      if (!res.writableEnded) clientAbort.abort();
    });
    const data = await generateMobileNodeAiCore(ctx.config.mobileNode, body, { signal: clientAbort.signal });
    sendJson(res, 200, data);
    return;
  }
  if (method === 'POST' && p === '/api/mobile-node/sd/generate') {
    const body = await readJson(req);
    const clientAbort = new AbortController();
    res.on('close', () => {
      if (!res.writableEnded) clientAbort.abort();
    });
    const data = await generateMobileNodeSd(ctx.config.mobileNode, body, { signal: clientAbort.signal });
    sendJson(res, 200, data);
    return;
  }
  if (method === 'POST' && p === '/api/mobile-node/sd/upscale') {
    const body = await readJson(req);
    const clientAbort = new AbortController();
    res.on('close', () => {
      if (!res.writableEnded) clientAbort.abort();
    });
    const data = await upscaleMobileNodeSd(ctx.config.mobileNode, body, { signal: clientAbort.signal });
    sendJson(res, 200, data);
    return;
  }
  if (method === 'POST' && p === '/api/mobile-node/cancel') {
    const data = await cancelMobileNode(ctx.config.mobileNode);
    sendJson(res, 200, data);
    return;
  }

  // ───────────── PC 보조 LLM (AI Core 대체 · 모바일 위임) ─────────────
  if (method === 'POST' && p === '/api/auxiliary/generate') {
    const body = await readJson(req);
    const auxCfg = sanitizeAuxiliaryConfig(ctx.config.auxiliary, defaultAuxiliaryConfig());
    const mobileCfg = sanitizeMobileNodeConfig(ctx.config.mobileNode, defaultMobileNodeConfig());
    const reqMode = pickString(body, 'mode');
    const effMode =
      reqMode === 'local_cuda' || reqMode === 'mobile_node' || reqMode === 'same_as_main' ? reqMode : auxCfg.mode;
    const clientAbort = new AbortController();
    res.on('close', () => {
      if (!res.writableEnded) clientAbort.abort();
    });

    let fallbackFrom: string | undefined;
    if (effMode === 'mobile_node' && mobileCfg.enabled && mobileCfg.baseUrl && mobileCfg.preferMobileAiCore) {
      try {
        const aiCoreRes = await generateMobileNodeAiCore(mobileCfg, body, {
          signal: clientAbort.signal,
          timeoutMs: 90_000,
        });
        sendJson(res, 200, {
          ok: true,
          provider: 'mobile_aicore',
          text: typeof aiCoreRes.text === 'string' ? aiCoreRes.text : '',
          thinking: typeof aiCoreRes.thinking === 'string' ? aiCoreRes.thinking : '',
          model: typeof aiCoreRes.model === 'string' ? aiCoreRes.model : 'mobile-aicore',
        });
        return;
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') {
          if (!res.writableEnded) res.end();
          return;
        }
        fallbackFrom = err instanceof Error ? err.message : String(err);
        ctx.logger(`모바일 AI Core 위임 실패로 PC 로컬 CUDA LLM으로 폴백합니다: ${fallbackFrom}`);
      }
    }

    const rawMsgs = Array.isArray(body.messages) ? (body.messages as Array<Record<string, unknown>>) : [];
    const messages: Array<{ role: string; content: string }> = [];
    const sys = pickString(body, 'systemInstruction', 'system');
    if (sys) messages.push({ role: 'system', content: sys });
    for (const m of rawMsgs) {
      if (m && typeof m.role === 'string' && typeof m.content === 'string') {
        messages.push({ role: m.role, content: m.content });
      }
    }
    const prompt = pickString(body, 'prompt');
    if (messages.length === 0 && prompt) {
      messages.push({ role: 'user', content: prompt });
    }
    if (messages.length === 0) {
      sendError(res, 400, '보조 작업에 전달할 메시지 또는 프롬프트가 비어 있습니다.');
      return;
    }

    const modelRef =
      effMode === 'local_cuda'
        ? pickString(body, 'model', 'modelId') || auxCfg.modelId || undefined
        : pickString(body, 'model', 'modelId') || undefined;

    await ctx.manager.withLlm({ modelRef, signal: clientAbort.signal }, async ({ port, preset, model, signal, engineKind }) => {
      const chatPayload = mergeSamplingBody(
        {
          model: model.displayName,
          messages,
          stream: false,
          ...(typeof body.temperature === 'number' ? { temperature: body.temperature } : {}),
          ...(typeof body.max_tokens === 'number'
            ? { max_tokens: body.max_tokens }
            : typeof body.maxOutputTokens === 'number'
              ? { max_tokens: body.maxOutputTokens }
              : {}),
          ...(body.jsonMode === true ? { response_format: { type: 'json_object' } } : {}),
        },
        preset,
        { engineKind }
      );
      const dataBuf = Buffer.from(JSON.stringify(chatPayload), 'utf8');
      const localAgent = sseRegistry?.localUpstreamAgent ?? fallbackLocalUpstreamAgent;
      const llmJson = await new Promise<Record<string, unknown>>((resolve, reject) => {
        if (signal.aborted) {
          reject(new DOMException('Aborted', 'AbortError'));
          return;
        }
        const up = http.request(
          {
            host: '127.0.0.1',
            port,
            method: 'POST',
            path: '/v1/chat/completions',
            agent: localAgent,
            headers: { 'Content-Type': 'application/json', 'Content-Length': dataBuf.length },
          },
          (upRes) => {
            const chunks: Buffer[] = [];
            upRes.on('data', (c: Buffer) => chunks.push(c));
            upRes.on('end', () => {
              const rawText = Buffer.concat(chunks).toString('utf8');
              const code = upRes.statusCode || 502;
              if (code < 200 || code >= 300) {
                const detail = rawText.trim().slice(0, 200);
                reject(
                  new HttpError(
                    code,
                    detail
                      ? `보조 LLM 실행 오류(${describeHttpStatusKo(code)}): ${detail}`
                      : `보조 LLM 실행 오류: ${describeHttpStatusKo(code)}.`
                  )
                );
                return;
              }
              try {
                resolve(JSON.parse(rawText) as Record<string, unknown>);
              } catch {
                reject(new HttpError(502, '보조 LLM 응답 JSON을 해석하지 못했습니다.'));
              }
            });
            upRes.on('error', reject);
          }
        );
        const onAbort = () => up.destroy(new DOMException('Aborted', 'AbortError'));
        signal.addEventListener('abort', onAbort, { once: true });
        up.on('error', (e) => {
          signal.removeEventListener('abort', onAbort);
          reject(e);
        });
        up.on('close', () => signal.removeEventListener('abort', onAbort));
        up.write(dataBuf);
        up.end();
      });

      const choices = Array.isArray(llmJson.choices) ? (llmJson.choices as Array<Record<string, unknown>>) : [];
      const firstMsg =
        choices[0]?.message && typeof choices[0].message === 'object'
          ? (choices[0].message as Record<string, unknown>)
          : {};
      sendJson(res, 200, {
        ok: true,
        provider: 'pc_local_cuda',
        text: typeof firstMsg.content === 'string' ? firstMsg.content : '',
        thinking: typeof firstMsg.reasoning_content === 'string' ? firstMsg.reasoning_content : '',
        model: model.displayName,
        ...(fallbackFrom ? { fallbackFrom } : {}),
      });
    });
    return;
  }

  // ───────────── 외부 모델 허브 / 토큰 검증 Node 프록시 (/api/image/proxy, /api/hub/proxy) ─────────────
  if (method === 'POST' && p === '/api/image/proxy') {
    const body = (await readJson(req)) as ImageProxyRequestBody;
    const proxied = await executeImageProxyRequest(body);
    sendJson(res, proxied.status, proxied.json);
    return;
  }
  if (method === 'POST' && p === '/api/hub/proxy') {
    const body = (await readJson(req)) as unknown as ExternalHttpFetchRequest;
    const proxied = await executeExternalHttpFetch(body);
    sendJson(res, proxied.status || 200, proxied);
    return;
  }

  // ───────────── 자율 웹 검색 · 웹페이지 본문 열람 도구 (/api/tools/web-*) ─────────────
  if (method === 'POST' && p === '/api/tools/web-search') {
    const body = await readJson(req);
    const query = typeof body.query === 'string' ? body.query : '';
    const maxResults = pickNumber(body, 'maxResults', 'max_results');
    const abortCtrl = new AbortController();
    res.on('close', () => {
      if (!res.writableEnded) abortCtrl.abort();
    });
    try {
      const result = await executeWebSearch({ query, maxResults, signal: abortCtrl.signal });
      sendJson(res, 200, result);
    } catch (err) {
      if (err instanceof WebSearchToolError) {
        sendError(res, err.status, err.message, undefined, err.code);
      } else {
        sendError(res, 502, err instanceof Error ? err.message : String(err));
      }
    }
    return;
  }
  if (method === 'POST' && p === '/api/tools/web-read') {
    const body = await readJson(req);
    const targetUrl = typeof body.url === 'string' ? body.url : '';
    const maxChars = pickNumber(body, 'maxChars', 'max_chars');
    const abortCtrl = new AbortController();
    res.on('close', () => {
      if (!res.writableEnded) abortCtrl.abort();
    });
    try {
      const result = await executeWebRead({ url: targetUrl, maxChars, signal: abortCtrl.signal });
      sendJson(res, 200, result);
    } catch (err) {
      if (err instanceof WebSearchToolError) {
        sendError(res, err.status, err.message, undefined, err.code);
      } else {
        sendError(res, 400, err instanceof Error ? err.message : String(err));
      }
    }
    return;
  }

  // ───────────── RONA Sync 실시간 양방향 동기화 허브 (/api/sync/*) ─────────────
  if (method === 'GET' && p === '/api/sync/status') {
    const syncCfg = sanitizeSyncConfig(ctx.config.sync, defaultSyncConfig());
    sendJson(res, 200, {
      ...ctx.syncStore.getStatus(),
      config: syncCfg,
    });
    return;
  }
  if (method === 'POST' && p === '/api/sync/pull') {
    const body = await readJson(req);
    const sinceCursor = pickNumber(body, 'sinceCursor', 'since_cursor') ?? 0;
    const namespaces = Array.isArray(body.namespaces) ? body.namespaces.filter(isValidSyncNamespace) : undefined;
    sendJson(res, 200, ctx.syncStore.pull({ sinceCursor, namespaces }));
    return;
  }
  if (method === 'POST' && p === '/api/sync/push') {
    const body = await readJson(req, SYNC_MAX_JSON_BODY);
    const deviceId = pickString(body, 'deviceId', 'device_id') || 'unknown';
    const changes = Array.isArray(body.changes) ? (body.changes as SyncPushChange[]) : [];
    const result = ctx.syncStore.push(deviceId, changes);
    sendJson(res, 200, result);
    return;
  }
  if (method === 'GET' && p === '/api/sync/events') {
    const reg = sseRegistry ?? getSseRegistry(null);
    req.socket?.setTimeout?.(0);
    req.socket?.setNoDelay?.(true);
    req.socket?.setKeepAlive?.(true, 15_000);
    writeSseHeaders(res);
    res.flushHeaders?.();
    const st = ctx.syncStore.getStatus();
    let cleaned = false;
    let heartbeat: NodeJS.Timeout | null = null;
    let unsub: (() => void) | null = null;
    const handle: SseClientHandle = {
      res,
      cleanup: () => {
        if (cleaned) return;
        cleaned = true;
        if (heartbeat) {
          clearInterval(heartbeat);
          heartbeat = null;
        }
        if (unsub) {
          unsub();
          unsub = null;
        }
        reg.syncClients.delete(handle);
        req.off('close', handle.cleanup);
        req.off('aborted', handle.cleanup);
        req.off('error', handle.cleanup);
        res.off('close', handle.cleanup);
        res.off('error', handle.cleanup);
        res.off('finish', handle.cleanup);
      },
    };
    registerSseClient(reg.syncClients, MAX_SYNC_SSE_CONNECTIONS, handle);
    if (!safeSseWrite(res, `event: ready\ndata: ${JSON.stringify({ cursor: st.cursor, lastUpdatedAt: st.lastUpdatedAt })}\n\n`, handle.cleanup)) {
      return;
    }
    unsub = ctx.syncStore.subscribe((ev) => {
      safeSseWrite(res, `event: sync\ndata: ${JSON.stringify(ev)}\n\n`, handle.cleanup);
    });
    heartbeat = setInterval(() => {
      safeSseWrite(res, ': ping\n\n', handle.cleanup);
    }, 25_000);
    heartbeat.unref?.();
    req.on('close', handle.cleanup);
    req.on('aborted', handle.cleanup);
    req.on('error', handle.cleanup);
    res.on('close', handle.cleanup);
    res.on('error', handle.cleanup);
    res.on('finish', handle.cleanup);
    return;
  }
  const blobMatch = p.match(/^\/api\/sync\/blobs\/([a-fA-F0-9]{64})$/);
  if (blobMatch) {
    const sha256 = blobMatch[1].toLowerCase();
    if (!isValidBlobHash(sha256)) {
      sendError(res, 400, '올바르지 않은 SHA-256 해시입니다.');
      return;
    }
    if (method === 'HEAD') {
      const info = ctx.syncStore.hasBlob(sha256);
      if (!info.exists) {
        res.writeHead(404);
        res.end();
        return;
      }
      res.writeHead(200, { 'Content-Length': info.sizeBytes, 'Cache-Control': 'public, max-age=31536000, immutable' });
      res.end();
      return;
    }
    if (method === 'GET') {
      const opened = ctx.syncStore.openBlobReadStream(sha256);
      if (!opened) {
        sendError(res, 404, '요청한 바이너리 애셋을 찾을 수 없습니다.');
        return;
      }
      res.writeHead(200, {
        'Content-Type': opened.mimeType,
        'Content-Length': opened.sizeBytes,
        'Cache-Control': 'public, max-age=31536000, immutable',
        'Cross-Origin-Resource-Policy': 'cross-origin',
      });
      const cleanupStream = () => {
        if (!opened.stream.destroyed) opened.stream.destroy();
      };
      req.on('close', cleanupStream);
      opened.stream.on('error', () => {
        cleanupStream();
        if (!res.writableEnded) res.end();
      });
      opened.stream.pipe(res);
      return;
    }
    if (method === 'PUT') {
      const rawContentType = String(req.headers['content-type'] || 'application/octet-stream').trim();
      if (/^application\/json\b/i.test(rawContentType)) {
        // Legacy base64 JSON blob upload path (guarded at 200MB to prevent unbounded OOM)
        const rawBuf = await readBody(req, SYNC_MAX_JSON_BODY, STREAM_BODY_IDLE_TIMEOUT_MS);
        let parsed: Record<string, unknown>;
        try {
          parsed = JSON.parse(rawBuf.toString('utf8')) as Record<string, unknown>;
        } catch {
          sendError(res, 400, 'JSON 바이너리 업로드 본문이 올바르지 않습니다.');
          return;
        }
        const b64 = typeof parsed.base64 === 'string' ? parsed.base64.trim() : '';
        if (!b64) {
          sendError(res, 400, 'base64 필드가 비어 있습니다.');
          return;
        }
        const payloadBuf = Buffer.from(b64, 'base64');
        const mimeType =
          typeof parsed.mimeType === 'string' && parsed.mimeType.trim()
            ? parsed.mimeType.trim()
            : 'application/octet-stream';
        try {
          const saved = ctx.syncStore.writeBlob(sha256, payloadBuf, mimeType);
          sendJson(res, 200, saved);
        } catch (err) {
          sendError(res, 400, err instanceof Error ? err.message : String(err));
        }
        return;
      }
      // Unlimited raw binary streaming upload path (application/octet-stream, image/*, video/*, etc.)
      const mimeType = rawContentType.split(';')[0]?.trim() || 'application/octet-stream';
      try {
        const saved = await ctx.syncStore.writeBlobFromStream(sha256, req, mimeType);
        sendJson(res, 200, saved);
      } catch (err) {
        sendError(res, 400, err instanceof Error ? err.message : String(err));
      }
      return;
    }
  }

  // ───────────── PC 음성 런타임 (한국어 멀티 STT·TTS · ZONOS3 클로닝 · 보이스 뱅크) ─────────────
  const audioPath = p.startsWith('/v1/audio/') ? `/api/audio/${p.slice('/v1/audio/'.length)}` : p;
  if (method === 'GET' && audioPath === '/api/audio/status') {
    sendJson(
      res,
      200,
      getAudioStatus(ctx.config, { gpu: ctx.gpu, cpu: ctx.cpu, cuda: ctx.runtime.cuda })
    );
    return;
  }
  if (method === 'PUT' && audioPath === '/api/audio/config') {
    const body = await readJson(req);
    const prevAudio = sanitizeAudioConfig(ctx.config.audio, defaultAudioConfig());
    const nextAudio = sanitizeAudioConfig(body, prevAudio);
    ctx.applyConfig({ audio: nextAudio });
    sendJson(res, 200, {
      ok: true,
      audio: ctx.config.audio,
      status: getAudioStatus(ctx.config, { gpu: ctx.gpu, cpu: ctx.cpu, cuda: ctx.runtime.cuda }),
    });
    return;
  }
  if (method === 'GET' && audioPath === '/api/audio/catalog') {
    sendJson(res, 200, getAudioCatalog(ctx.config));
    return;
  }
  if (method === 'POST' && audioPath === '/api/audio/install') {
    const body = await readJson(req);
    const idsRaw = Array.isArray(body.ids)
      ? body.ids.filter((v): v is string => typeof v === 'string')
      : typeof body.id === 'string'
        ? [body.id]
        : [];
    const result = startAudioArtifactInstall(ctx.config, idsRaw, {
      onComplete: (completedIds) => {
        const prevAudio = sanitizeAudioConfig(ctx.config.audio, defaultAudioConfig());
        const optimalAudio = buildOptimalPcAudioConfigForInstalledArtifacts(
          prevAudio,
          completedIds,
          ctx.config
        );
        ctx.applyConfig({ audio: optimalAudio });
      },
    });
    sendJson(res, result.accepted ? 202 : 400, result);
    return;
  }
  if (method === 'GET' && audioPath === '/api/audio/install/status') {
    sendJson(res, 200, { ok: true, ...getAudioInstallStatus() });
    return;
  }
  if (method === 'POST' && audioPath === '/api/audio/install/cancel') {
    sendJson(res, 200, { ok: true, ...cancelAudioInstall() });
    return;
  }
  const audioModelDeleteMatch =
    method === 'DELETE' ? audioPath.match(/^\/api\/audio\/models\/([^/]+)$/) : null;
  if (audioModelDeleteMatch || (method === 'POST' && audioPath === '/api/audio/uninstall')) {
    let targetIds: string[] = [];
    if (audioModelDeleteMatch) {
      targetIds = [decodeURIComponent(audioModelDeleteMatch[1])];
    } else {
      const body = await readJson(req);
      if (Array.isArray(body.ids)) {
        targetIds = body.ids.filter((v): v is string => typeof v === 'string' && v.trim().length > 0);
      } else if (typeof body.id === 'string' && body.id.trim()) {
        targetIds = [body.id.trim()];
      } else if (typeof body.modelId === 'string' && body.modelId.trim()) {
        targetIds = [body.modelId.trim()];
      }
    }
    if (targetIds.length === 0) {
      sendError(res, 400, '삭제할 음성 모델 ID가 필요합니다.');
      return;
    }
    const env = { gpu: ctx.gpu, cpu: ctx.cpu, cuda: ctx.runtime.cuda };
    const results = [];
    let totalFreedBytes = 0;
    const removedAll: string[] = [];
    let anyFailed = false;
    let firstError = '';
    for (const id of targetIds) {
      const r = await uninstallAudioArtifact(ctx.config, id, env);
      results.push({ id: r.id, ok: r.ok, deleted: r.deleted, freedBytes: r.freedBytes, error: r.error });
      totalFreedBytes += r.freedBytes;
      removedAll.push(...r.removedPaths);
      if (!r.ok && !anyFailed) {
        anyFailed = true;
        firstError = r.error || '음성 모델 삭제에 실패했습니다.';
      }
    }
    if (removedAll.length > 0) {
      runtimeDirSizeCache.delete(ctx.config.runtime_dir);
      const prevAudio = sanitizeAudioConfig(ctx.config.audio, defaultAudioConfig());
      const nextAudio = { ...prevAudio };
      let audioChanged = false;
      for (const key of [
        'zonosBinaryDir',
        'zonosModelDir',
        'sherpaBinaryDir',
        'supertonicModelDir',
        'sttModelDir',
        'sileroVadModelPath',
        'whisperModelPath',
      ] as const) {
        if (nextAudio[key] && !existsSync(nextAudio[key])) {
          nextAudio[key] = '';
          audioChanged = true;
        }
      }
      if (audioChanged) {
        ctx.applyConfig({ audio: nextAudio });
      }
    }
    const status = getAudioStatus(ctx.config, env);
    const catalog = getAudioCatalog(ctx.config);
    if (anyFailed && results.length === 1) {
      sendJson(res, 400, {
        ok: false,
        id: results[0].id,
        deleted: results[0].deleted,
        freedBytes: totalFreedBytes,
        removedPaths: removedAll,
        error: firstError,
        status,
        catalog,
      });
      return;
    }
    sendJson(res, 200, {
      ok: !anyFailed,
      id: results.length === 1 ? results[0].id : undefined,
      deleted: removedAll.length > 0,
      freedBytes: totalFreedBytes,
      removedPaths: removedAll,
      results,
      ...(firstError ? { error: firstError } : {}),
      status,
      catalog,
    });
    return;
  }
  if (method === 'GET' && audioPath === '/api/audio/voices') {
    const store = new VoiceBankStore();
    sendJson(res, 200, {
      ok: true,
      folderPath: store.dir,
      voices: store.list(),
      deletedVoices: store.listTombstones(),
    });
    return;
  }
  if (method === 'POST' && audioPath === '/api/audio/voices/open-folder') {
    const dir = voicesDir();
    mkdirSync(dir, { recursive: true });
    if (process.env.RONA_NO_OPEN_FOLDER === '1') {
      sendJson(res, 200, { ok: true, folderPath: dir });
      return;
    }
    try {
      if (ctx.openFolder) {
        const opened = await ctx.openFolder(dir);
        if (!opened.ok) {
          sendError(res, 500, opened.error || '보이스 저장 폴더를 열지 못했습니다.');
          return;
        }
        sendJson(res, 200, { ok: true, folderPath: dir });
        return;
      }
      const cmd = process.platform === 'win32' ? 'explorer.exe' : process.platform === 'darwin' ? 'open' : 'xdg-open';
      const child = spawn(cmd, [dir], { detached: true, stdio: 'ignore' });
      child.on('error', (err) => {
        ctx.logger(`폴더 열기 프로세스 실행 실패: ${err.message}`);
      });
      child.unref();
      sendJson(res, 200, { ok: true, folderPath: dir });
    } catch (err) {
      sendError(res, 500, err instanceof Error ? err.message : String(err));
    }
    return;
  }
  if (method === 'POST' && audioPath === '/api/audio/voices/import') {
    const body = await readJson(req);
    const audioBase64 = pickString(body, 'audioBase64', 'audio');
    if (!audioBase64) {
      sendError(res, 400, '등록할 음성 데이터(audioBase64)가 비어 있습니다.');
      return;
    }
    try {
      const requestedId = pickString(body, 'id');
      const respectTombstones = pickBool(body, 'respectTombstones') === true;
      if (respectTombstones && requestedId) {
        const tombStore = new VoiceBankStore();
        const existingTomb = tombStore.getTombstone(requestedId);
        const clientUpdatedAt = pickNumber(body, 'updatedAt') ?? 0;
        if (existingTomb && existingTomb.deletedAt >= clientUpdatedAt) {
          sendJson(res, 200, {
            ok: false,
            tombstoned: true,
            id: requestedId,
            deletedAt: existingTomb.deletedAt,
          });
          return;
        }
      }
      const imported = await importVoiceIntoBank(ctx.config, {
        id: requestedId,
        name: pickString(body, 'name') || pickString(body, 'fileName') || '한국어 보이스',
        audioBase64,
        mimeType: pickString(body, 'mimeType'),
        fileName: pickString(body, 'fileName'),
        pcmSampleRate: pickNumber(body, 'pcmSampleRate'),
        trimStartSec: pickNumber(body, 'trimStartSec'),
        trimEndSec: pickNumber(body, 'trimEndSec'),
        characterId: pickString(body, 'characterId'),
        promptText: pickString(body, 'promptText'),
        language: pickString(body, 'language') || 'ko',
        elevenLabsVoiceId: pickString(body, 'elevenLabsVoiceId'),
        elevenLabsHistoryItemId: pickString(body, 'elevenLabsHistoryItemId'),
      });
      sendJson(res, 200, {
        ok: true,
        voice: imported.entry,
        savedFilePath: imported.entry.savedFilePath,
        conditioned: imported.conditioned,
      });
    } catch (err) {
      sendError(res, 400, err instanceof Error ? err.message : String(err));
    }
    return;
  }
  const voiceRouteMatch = audioPath.match(/^\/api\/audio\/voices\/([^/]+?)(?:\/(audio))?$/);
  if (voiceRouteMatch) {
    const voiceId = decodeURIComponent(voiceRouteMatch[1]);
    const subAction = voiceRouteMatch[2];
    if (!isValidVoiceId(voiceId)) {
      sendError(res, 400, '올바르지 않은 보이스 ID입니다.');
      return;
    }
    const store = new VoiceBankStore();
    if (subAction === 'audio' && method === 'GET') {
      const wavBuf = store.readAudioBuffer(voiceId);
      if (!wavBuf) {
        sendError(res, 404, '보이스 오디오 파일을 찾을 수 없습니다.');
        return;
      }
      res.writeHead(200, {
        'Content-Type': 'audio/wav',
        'Content-Length': wavBuf.length,
        'Cache-Control': 'no-store',
      });
      res.end(wavBuf);
      return;
    }
    if (!subAction && method === 'PATCH') {
      const body = await readJson(req);
      const updated = store.update(voiceId, {
        ...(typeof body.name === 'string' ? { name: body.name } : {}),
        ...(typeof body.promptText === 'string' ? { promptText: body.promptText } : {}),
        ...(typeof body.characterId === 'string' ? { characterId: body.characterId } : {}),
        ...(typeof body.language === 'string' ? { language: body.language } : {}),
      });
      if (!updated) {
        sendError(res, 404, '해당 보이스를 찾을 수 없습니다.');
        return;
      }
      sendJson(res, 200, { ok: true, voice: updated });
      return;
    }
    if (!subAction && method === 'DELETE') {
      const removedRes = store.removeWithTombstone(voiceId);
      if (!removedRes.removed) {
        sendError(res, 404, '해당 보이스를 찾을 수 없습니다.');
        return;
      }
      sendJson(res, 200, { ok: true, id: voiceId, deletedAt: removedRes.deletedAt });
      return;
    }
  }
  if (method === 'POST' && audioPath === '/api/audio/elevenlabs/pull') {
    const body = await readJson(req);
    try {
      const imported = await pullElevenLabsToVoiceBank(ctx.config, {
        apiKey: pickString(body, 'apiKey') || '',
        historyItemId: pickString(body, 'historyItemId'),
        voiceId: pickString(body, 'voiceId'),
        sampleId: pickString(body, 'sampleId', 'sample_id'),
        promptText: pickString(body, 'promptText', 'prompt_text'),
        name: pickString(body, 'name'),
        characterId: pickString(body, 'characterId'),
        trimStartSec: pickNumber(body, 'trimStartSec'),
        trimEndSec: pickNumber(body, 'trimEndSec'),
        language: pickString(body, 'language') || 'ko',
      });
      sendJson(res, 200, {
        ok: true,
        voice: imported.entry,
        savedFilePath: imported.entry.savedFilePath,
        conditioned: imported.conditioned,
      });
    } catch (err) {
      sendError(res, 400, err instanceof Error ? err.message : String(err));
    }
    return;
  }
  if (method === 'POST' && audioPath === '/api/audio/stt') {
    const body = await readJson(req);
    const out = await runLocalStt(ctx.config, {
      audioBase64: pickString(body, 'audioBase64', 'audio'),
      mimeType: pickString(body, 'mimeType'),
      language: pickString(body, 'language') || 'ko',
      provider: pickString(body, 'provider') as Parameters<typeof runLocalStt>[1]['provider'],
    });
    sendJson(res, out.ok ? 200 : 400, out);
    return;
  }
  if (method === 'POST' && audioPath === '/api/audio/voice-design') {
    const body = await readJson(req);
    const clientAbort = new AbortController();
    res.on('close', () => {
      if (!res.writableEnded) clientAbort.abort();
    });
    const out = await runVoiceDesign(
      ctx.config,
      {
        description: pickString(body, 'description', 'instruct'),
        text: pickString(body, 'text'),
        speed: pickNumber(body, 'speed'),
        pitch: pickNumber(body, 'pitch'),
        language: pickString(body, 'language') || 'ko',
        provider: pickString(body, 'provider') as Parameters<typeof runVoiceDesign>[1]['provider'],
      },
      clientAbort.signal,
      { gpu: ctx.gpu }
    );
    if (!res.writableEnded && !res.destroyed) {
      sendJson(res, out.ok ? 200 : (out.statusCode ?? 400), out);
    }
    return;
  }
  if (method === 'POST' && audioPath === '/api/audio/custom-voice') {
    const body = await readJson(req);
    const clientAbort = new AbortController();
    res.on('close', () => {
      if (!res.writableEnded) clientAbort.abort();
    });
    const out = await runCustomVoice(
      ctx.config,
      {
        speaker: pickString(body, 'speaker', 'customSpeaker'),
        instruction: pickString(body, 'instruction', 'customInstruction', 'instruct'),
        text: pickString(body, 'text'),
        speed: pickNumber(body, 'speed'),
        rate: pickNumber(body, 'rate'),
        pitch: pickNumber(body, 'pitch'),
        language: pickString(body, 'language') || 'ko',
        readNarration: pickBool(body, 'readNarration'),
      },
      clientAbort.signal
    );
    if (!res.writableEnded && !res.destroyed) {
      sendJson(res, out.ok ? 200 : (out.statusCode ?? 400), out);
    }
    return;
  }
  if (method === 'POST' && audioPath === '/api/audio/tts') {
    const body = await readJson(req);
    const clientAbort = new AbortController();
    res.on('close', () => {
      if (!res.writableEnded) clientAbort.abort();
    });
    const out = await runLocalTts(
      ctx.config,
      {
        text: pickString(body, 'text'),
        voice: pickString(body, 'voice'),
        voiceId: pickString(body, 'voiceId'),
        voiceRefPath: pickString(body, 'voiceRefPath'),
        referenceAudioBase64: pickString(body, 'referenceAudioBase64'),
        promptText: pickString(body, 'promptText'),
        referenceTextVerified: pickBool(body, 'referenceTextVerified'),
        provider: pickString(body, 'provider') as Parameters<typeof runLocalTts>[1]['provider'],
        rate: pickNumber(body, 'rate'),
        speed: pickNumber(body, 'speed'),
        pitch: pickNumber(body, 'pitch'),
        speakerId: pickNumber(body, 'speakerId'),
        steps: pickNumber(body, 'steps'),
        readNarration: pickBool(body, 'readNarration'),
        language: pickString(body, 'language') || 'ko',
        emotion: pickString(body, 'emotion'),
        emotionIntensity: pickNumber(body, 'emotionIntensity'),
        prosodyPause: pickBool(body, 'prosodyPause'),
        customSpeaker: pickString(body, 'customSpeaker', 'speaker'),
        customInstruction: pickString(body, 'customInstruction', 'instruction'),
      },
      clientAbort.signal,
      { gpu: ctx.gpu }
    );
    if (!res.writableEnded && !res.destroyed) {
      sendJson(res, out.ok ? 200 : (out.statusCode ?? 400), out);
    }
    return;
  }

  // ───────────── 제로 VRAM 한국어 임베딩 서브 서버 및 문서 파서 (/api/embeddings/*, /api/rag/*) ─────────────
  if (method === 'GET' && p === '/api/embeddings/status') {
    sendJson(res, 200, getEmbeddingStatus(ctx.config, ctx.runtime));
    return;
  }
  if (method === 'PUT' && p === '/api/embeddings/config') {
    const body = await readJson(req);
    const prevEmb = sanitizeEmbeddingConfig(ctx.config.embedding, defaultEmbeddingConfig());
    const nextEmb = sanitizeEmbeddingConfig(body, prevEmb);
    ctx.applyConfig({ embedding: nextEmb });
    sendJson(res, 200, { ok: true, embedding: ctx.config.embedding, status: getEmbeddingStatus(ctx.config, ctx.runtime) });
    return;
  }
  if (method === 'GET' && p === '/api/embeddings/catalog') {
    sendJson(res, 200, getEmbeddingCatalog(ctx.config));
    return;
  }
  if (method === 'POST' && p === '/api/embeddings/install') {
    const body = await readJson(req);
    const idsRaw = Array.isArray(body.ids)
      ? body.ids.filter((v): v is string => typeof v === 'string')
      : typeof body.id === 'string'
        ? [body.id]
        : ['bge-m3-q8_0'];
    const result = startEmbeddingArtifactInstall(idsRaw);
    sendJson(res, result.accepted ? 202 : 400, result);
    return;
  }
  if (method === 'GET' && p === '/api/embeddings/install/status') {
    sendJson(res, 200, { ok: true, ...getEmbeddingInstallStatus() });
    return;
  }
  if (method === 'POST' && p === '/api/embeddings/install/cancel') {
    sendJson(res, 200, { ok: true, ...cancelEmbeddingInstall() });
    return;
  }
  if (method === 'POST' && p === '/api/embeddings/unload') {
    await stopEmbeddingServer();
    sendJson(res, 200, { ok: true, running: false });
    return;
  }
  if (method === 'POST' && p === '/api/rag/parse-document') {
    const body = await readJson(req);
    const fileName = pickString(body, 'fileName', 'filename', 'name');
    const contentBase64 = pickString(body, 'contentBase64', 'base64', 'data');
    const text = typeof body.text === 'string' ? body.text : undefined;
    if (!fileName) {
      sendError(res, 400, '문서 파일 이름(fileName)이 필요합니다.', 'fileName');
      return;
    }
    if (!contentBase64 && !text) {
      sendError(res, 400, '문서 데이터(contentBase64 또는 text)가 필요합니다.', 'contentBase64');
      return;
    }
    try {
      const parsed = parseKoreanDocument({
        fileName,
        mimeType: pickString(body, 'mimeType', 'mime_type'),
        contentBase64,
        text,
        chunkChars: pickNumber(body, 'chunkChars', 'chunk_chars'),
        overlapChars: pickNumber(body, 'overlapChars', 'overlap_chars'),
      });
      if (!parsed.ok) {
        sendJson(res, 422, {
          ...parsed,
          error: {
            message: parsed.warning || '문서에서 텍스트를 추출하지 못했습니다.',
            type: 'unprocessable_document',
          },
        });
        return;
      }
      sendJson(res, 200, parsed);
    } catch (err) {
      sendError(res, 400, err instanceof Error ? err.message : String(err));
    }
    return;
  }
  const jobMatch = p.match(/^\/api\/sd\/jobs\/([\w-]+)(?:\/(image|cancel|events))?$/);
  if (jobMatch) {
    const rec = ctx.manager.getJob(jobMatch[1]);
    if (!rec) {
      sendError(res, 404, '작업을 찾을 수 없습니다.');
      return;
    }
    const action = jobMatch[2];
    if (!action && method === 'GET') {
      const lastPreviewRaw = url.searchParams.get('lastPreviewStep');
      const lastPreviewStep =
        lastPreviewRaw !== null && lastPreviewRaw.trim() !== '' && Number.isFinite(Number(lastPreviewRaw))
          ? Math.trunc(Number(lastPreviewRaw))
          : undefined;
      const snapJob = ctx.manager.getJobSnapshot(rec.job.id, { lastPreviewStep }) || rec.job;
      sendJson(res, 200, {
        ...snapJob,
        stageLabels: SD_STAGE_LABELS,
        engineState: ctx.manager.state,
        engineStateLabel: STATE_LABELS[ctx.manager.state],
      });
      return;
    }
    if (action === 'events' && method === 'GET') {
      const reg = sseRegistry ?? getSseRegistry(null);
      req.socket?.setTimeout?.(0);
      req.socket?.setNoDelay?.(true);
      req.socket?.setKeepAlive?.(true, 15_000);
      writeSseHeaders(res);
      res.flushHeaders?.();
      let lastSentPreviewStep = -1;
      let cleaned = false;
      let ticker: NodeJS.Timeout | null = null;
      const onJob = (updated: { id?: string }) => {
        if (updated && updated.id === rec.job.id) writeSnapshot();
      };
      const handle: SseClientHandle = {
        res,
        cleanup: () => {
          if (cleaned) return;
          cleaned = true;
          if (ticker) {
            clearInterval(ticker);
            ticker = null;
          }
          ctx.manager.off('job', onJob);
          reg.jobClients.delete(handle);
          req.off('close', handle.cleanup);
          req.off('aborted', handle.cleanup);
          req.off('error', handle.cleanup);
          res.off('close', handle.cleanup);
          res.off('error', handle.cleanup);
          res.off('finish', handle.cleanup);
        },
      };
      const writeSnapshot = () => {
        if (cleaned || res.writableEnded || res.destroyed) {
          handle.cleanup();
          return;
        }
        const snapJob = ctx.manager.getJobSnapshot(rec.job.id, { lastPreviewStep: lastSentPreviewStep }) || rec.job;
        if (snapJob.previewDataUrl && typeof snapJob.previewStep === 'number' && snapJob.previewStep >= 0) {
          lastSentPreviewStep = snapJob.previewStep;
        }
        const wrote = safeSseWrite(
          res,
          `event: job\ndata: ${JSON.stringify({
            ...snapJob,
            stageLabels: SD_STAGE_LABELS,
            engineState: ctx.manager.state,
            engineStateLabel: STATE_LABELS[ctx.manager.state],
          })}\n\n`,
          handle.cleanup
        );
        if (!wrote) return;
        if (snapJob.status === 'done' || snapJob.status === 'error' || snapJob.status === 'cancelled') {
          handle.cleanup();
          if (!res.writableEnded) res.end();
        }
      };
      registerSseClient(reg.jobClients, MAX_JOB_SSE_CONNECTIONS, handle);
      ticker = setInterval(writeSnapshot, 800);
      ticker.unref?.();
      ctx.manager.on('job', onJob);
      req.on('close', handle.cleanup);
      req.on('aborted', handle.cleanup);
      req.on('error', handle.cleanup);
      res.on('close', handle.cleanup);
      res.on('error', handle.cleanup);
      res.on('finish', handle.cleanup);
      writeSnapshot();
      return;
    }
    if (action === 'image' && method === 'GET') {
      if (rec.job.status !== 'done' || !rec.imagePath || !existsSync(rec.imagePath)) {
        sendError(res, 404, '아직 생성된 이미지가 없습니다.');
        return;
      }
      serveFile(res, rec.imagePath, { 'Cache-Control': 'no-store' });
      return;
    }
    if (action === 'cancel' && method === 'POST') {
      const job = await ctx.manager.cancelSdJob(rec.job.id);
      sendJson(res, 200, { ok: true, job });
      return;
    }
  }

  // ───────────── 영상 생성 API (/api/video/*) ─────────────
  if (method === 'GET' && p === '/api/video/models') {
    sendJson(res, 200, ctx.manager.getVideoModelsSummary());
    return;
  }
  if (method === 'POST' && p === '/api/video/generate') {
    const body = await readJson(req);
    const job = ctx.manager.createVideoJob(normalizeVideoBody(body));
    sendJson(res, 202, { id: job.id, job });
    return;
  }
  const vidJobMatch = p.match(/^\/api\/video\/jobs\/([\w-]+)(?:\/(file|cancel))?$/);
  if (vidJobMatch) {
    const rec = ctx.manager.getVideoJob(vidJobMatch[1]);
    if (!rec) {
      sendError(res, 404, '영상 작업을 찾을 수 없습니다.');
      return;
    }
    const action = vidJobMatch[2];
    if (!action && method === 'GET') {
      sendJson(res, 200, {
        ...rec.job,
        stageLabels: VIDEO_STAGE_LABELS,
        engineState: ctx.manager.state,
        engineStateLabel: STATE_LABELS[ctx.manager.state],
      });
      return;
    }
    if (action === 'file' && method === 'GET') {
      if (rec.job.status !== 'done' || !rec.filePath || !existsSync(rec.filePath)) {
        sendError(res, 404, '아직 생성된 영상 파일이 없습니다.');
        return;
      }
      serveFile(res, rec.filePath, { 'Cache-Control': 'no-store' }, req);
      return;
    }
    if (action === 'cancel' && method === 'POST') {
      const job = await ctx.manager.cancelVideoJob(rec.job.id);
      sendJson(res, 200, { ok: true, job });
      return;
    }
  }

  // ───────────── RisuAI PC 온디맨드 설치·제거·상태 API (/api/miniapps/risu/*) ─────────────
  if (method === 'GET' && p === '/api/miniapps/risu/status') {
    sendJson(res, 200, getRisuInstallStatus());
    return;
  }
  if (method === 'GET' && p === '/api/miniapps/risu/progress') {
    sendJson(res, 200, getRisuInstallProgress());
    return;
  }
  if (method === 'POST' && p === '/api/miniapps/risu/install') {
    const body = await readJson(req);
    const manifestUrl = pickString(body, 'manifestUrl', 'manifest_url');
    const currentSha = pickString(body, 'currentSha', 'current_sha');
    const currentBuiltAt = pickString(body, 'currentBuiltAt', 'current_built_at');
    const force = Boolean(body.force);
    try {
      const result = await installRisuFromManifest({
        manifestUrl: manifestUrl || undefined,
        currentSha: currentSha || undefined,
        currentBuiltAt: currentBuiltAt || undefined,
        force,
        allowLoopback: process.env.RONA_RISU_ALLOW_LOOPBACK === '1',
        logger: ctx.logger,
      });
      sendJson(res, 200, result);
    } catch (err) {
      sendError(res, 400, err instanceof Error ? err.message : 'RisuAI 설치에 실패했습니다.');
    }
    return;
  }
  if ((method === 'POST' && p === '/api/miniapps/risu/uninstall') || (method === 'DELETE' && p === '/api/miniapps/risu')) {
    try {
      const result = uninstallRisuBundle({ logger: ctx.logger });
      sendJson(res, 200, result);
    } catch (err) {
      sendError(res, 409, err instanceof Error ? err.message : 'RisuAI 제거에 실패했습니다.');
    }
    return;
  }

  if (method === 'GET' && p === '/api/outputs') {
    const limit = Math.min(200, Math.max(1, Number(url.searchParams.get('limit')) || 60));
    const offset = Math.max(0, Number(url.searchParams.get('offset')) || 0);
    sendJson(res, 200, await listOutputs(ctx, limit, offset));
    return;
  }
  const outMatch = p.match(/^\/outputs\/([^/]+)$/);
  if (method === 'GET' && outMatch) {
    let name = '';
    try {
      name = decodeURIComponent(outMatch[1]);
    } catch {
      name = '';
    }
    const full = path.join(ctx.config.outputs_dir, name);
    let isRegularFile = false;
    try {
      isRegularFile = OUTPUT_NAME.test(name) && existsSync(full) && statSync(full).isFile();
    } catch {
      isRegularFile = false;
    }
    if (!isRegularFile) {
      sendError(res, 404, '파일을 찾을 수 없습니다.');
      return;
    }
    serveFile(res, full, { 'Cache-Control': 'public, max-age=3600' }, req);
    return;
  }

  if (method === 'GET' && serveStatic(ctx, url, res)) return;

  sendError(res, 404, '요청한 경로를 찾을 수 없습니다.');
}

export function createHttpServer(ctx: AppContext): http.Server {
  const sseRegistry: ServerSseRegistry = {
    syncClients: new Set(),
    jobClients: new Set(),
    localUpstreamAgent: createLocalUpstreamAgent(),
  };
  const server = http.createServer((req, res) => {
    route(ctx, req, res, sseRegistry).catch((err: unknown) => {
      if (err instanceof HttpError) {
        sendError(res, err.status, err.message, undefined, err.code);
        return;
      }
      ctx.logger(`요청 처리 오류: ${err instanceof Error ? err.message : String(err)}`);
      if (!res.headersSent) sendError(res, 500, '서버 내부 오류가 발생했습니다.');
      else if (!res.writableEnded) res.end();
    });
  });
  serverSseRegistries.set(server, sseRegistry);
  server.on('close', () => {
    sseRegistry.localUpstreamAgent.destroy();
    for (const handle of [...sseRegistry.syncClients, ...sseRegistry.jobClients]) {
      try {
        handle.cleanup();
        if (!handle.res.writableEnded && !handle.res.destroyed) {
          handle.res.end();
        }
      } catch {
        try {
          handle.res.destroy();
        } catch {
          /* ignore */
        }
      }
    }
    sseRegistry.syncClients.clear();
    sseRegistry.jobClients.clear();
  });
  // Keep headersTimeout strictly greater than keepAliveTimeout per Node.js HTTP docs
  server.requestTimeout = 0;
  server.keepAliveTimeout = 15_000;
  server.headersTimeout = 30_000;
  return server;
}
