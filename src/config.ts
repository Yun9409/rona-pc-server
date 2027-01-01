import { existsSync, mkdirSync, readFileSync, renameSync, statSync, unlinkSync, writeFileSync } from 'node:fs';
import { randomBytes } from 'node:crypto';
import path from 'node:path';
import {
  KV_CACHE_TYPES,
  SYNC_NAMESPACES,
  type AudioConfig,
  type AuxiliaryConfig,
  type AuxiliaryMode,
  type CompanionOverlaySettings,
  type DesktopSettings,
  type DesktopWindowBounds,
  type EmbeddingConfig,
  type EmbeddingPooling,
  type EngineSettingsServerFields,
  type ExternalCloneApiFormat,
  type GpuInfo,
  type KvCacheType,
  type LlmEngineKind,
  type LlmPreset,
  type MobileNodeConfig,
  type PresetStore,
  type SdLoraApplyMode,
  type SdPreset,
  type SdTaeDecodeMode,
  type ServerConfig,
  type SttProvider,
  type SyncConfig,
  type SyncNamespace,
  type TtsProvider,
  type ZonosBackend,
} from './types';

import {
  defaultCompanionOverlaySettings,
  sanitizeCompanionOverlaySettings,
} from './companionOverlayPolicy';

export function appRoot(): string {
  return path.resolve(process.env.RONA_PC_SERVER_HOME || process.cwd());
}

export function defaultLlmPreset(): LlmPreset {
  return {
    llm_engine: 'auto',
    bmoe_cache_mb: 0,
    bmoe_cache_ceil_mb: 0,
    bmoe_prefill_device: 'auto',
    bmoe_auto_plan: true,
    bmoe_row_stream: false,
    bmoe_ctx_checkpoints: 16,
    fit: 'on',
    fit_ctx: 4096,
    n_gpu_layers: 'auto',
    cpu_moe: false,
    n_cpu_moe: 0,
    moe_cache_mb: 0,
    override_tensor: [],
    kv_offload: true,
    load_mode: 'mmap',
    lazy_mode: 'auto',
    split_mode: 'layer',
    main_gpu: 0,
    flash_attn: 'on',
    cache_type_k: 'q8_0',
    cache_type_v: 'q8_0',
    swa_full: false,
    ctx_size: 8192,
    batch_size: 2048,
    ubatch_size: 512,
    parallel: 1,
    /** 0 = 자동 (감지된 물리 P-코어 기반 최적 스레드 자동 전달) */
    threads: 0,
    /** 0 = 자동 (감지된 물리 P-코어·프리필 코어 기반 자동 전달) */
    threads_batch: 0,
    /** 0 = 자동 (Windows에서는 --prio 1 자동 적용) */
    prio: 0,
    speculative_mode: 'none',
    draft_model_id: '',
    spec_draft_n_max: 16,
    spec_draft_p_min: 0.75,
    specMtpEnabled: false,
    specMtpModelPath: '',
    specMtpDraftMax: 2,
    jinja: true,
    enable_thinking: 'auto',
    temperature: 0.7,
    top_p: 0.95,
    top_k: 40,
    min_p: 0.05,
    repeat_penalty: 1.0,
    presence_penalty: 0,
    frequency_penalty: 0,
    seed: -1,
    max_tokens: -1,
    extra_args: '',
  };
}

export function defaultSdPreset(): SdPreset {
  return {
    flash_attn: true,
    flash_attn_mode: '',
    attn_type: 'sage',
    offload_to_cpu: false,
    clip_on_cpu: false,
    vae_on_cpu: false,
    vae_tiling: false,
    vae_tile_size: 512,
    vae_tile_overlap: 0.125,
    weight_type: '',
    lora_apply_mode: 'auto',
    prediction: '',
    vae_format: '',
    rng: '',
    tensor_type_rules: '',
    conditioning_cache_size: 4,
    batched_cfg: 'off',
    tae: '',
    tae_decode_mode: 'preview_only',
    threads: 0,
    extra_args: '',
  };
}

export function defaultDesktopSettings(): DesktopSettings {
  return {
    closeToTray: true,
    releaseWindowOnTrayMinimize: true,
    startMinimizedToTray: false,
    launchAtLogin: false,
    trayNoticeShown: false,
  };
}

export function sanitizeDesktopSettings(
  input: unknown,
  base: DesktopSettings = defaultDesktopSettings()
): DesktopSettings {
  const src = (input && typeof input === 'object' ? input : {}) as Record<string, unknown>;
  let windowBounds: DesktopWindowBounds | undefined = base.windowBounds;
  if (src.windowBounds && typeof src.windowBounds === 'object' && !Array.isArray(src.windowBounds)) {
    const wb = src.windowBounds as Record<string, unknown>;
    const width = Math.round(num(wb.width, base.windowBounds?.width ?? 1280, 960, 8192));
    const height = Math.round(num(wb.height, base.windowBounds?.height ?? 860, 680, 8192));
    const x = typeof wb.x === 'number' && Number.isFinite(wb.x) ? Math.round(wb.x) : base.windowBounds?.x;
    const y = typeof wb.y === 'number' && Number.isFinite(wb.y) ? Math.round(wb.y) : base.windowBounds?.y;
    windowBounds = {
      width,
      height,
      ...(x !== undefined ? { x } : {}),
      ...(y !== undefined ? { y } : {}),
      maximized: bool(wb.maximized, Boolean(base.windowBounds?.maximized)),
    };
  }
  let companionOverlay: CompanionOverlaySettings | undefined = base.companionOverlay;
  if (
    src.companionOverlay &&
    typeof src.companionOverlay === 'object' &&
    !Array.isArray(src.companionOverlay)
  ) {
    companionOverlay = sanitizeCompanionOverlaySettings(
      src.companionOverlay,
      base.companionOverlay ?? defaultCompanionOverlaySettings()
    );
  }
  return {
    closeToTray: bool(src.closeToTray, base.closeToTray),
    releaseWindowOnTrayMinimize: bool(
      src.releaseWindowOnTrayMinimize,
      base.releaseWindowOnTrayMinimize ?? true
    ),
    startMinimizedToTray: bool(src.startMinimizedToTray, base.startMinimizedToTray),
    launchAtLogin: bool(src.launchAtLogin, base.launchAtLogin),
    trayNoticeShown: bool(src.trayNoticeShown, Boolean(base.trayNoticeShown)),
    ...(windowBounds ? { windowBounds } : {}),
    ...(companionOverlay ? { companionOverlay } : {}),
  };
}

export function defaultMobileNodeConfig(): MobileNodeConfig {
  return {
    enabled: false,
    baseUrl: '',
    token: '',
    label: '내 모바일 기기',
    preferMobileAiCore: true,
  };
}

export function sanitizeMobileNodeConfig(
  input: unknown,
  base: MobileNodeConfig = defaultMobileNodeConfig()
): MobileNodeConfig {
  const src = (input && typeof input === 'object' ? input : {}) as Record<string, unknown>;
  return {
    enabled: bool(src.enabled, base.enabled),
    baseUrl: str(src.baseUrl, base.baseUrl).trim().replace(/\/+$/, ''),
    token: str(src.token, base.token).trim(),
    label: str(src.label, base.label).trim() || base.label,
    preferMobileAiCore: bool(src.preferMobileAiCore, base.preferMobileAiCore),
  };
}

export function defaultAuxiliaryConfig(): AuxiliaryConfig {
  return {
    mode: 'local_cuda',
    modelId: '',
  };
}

export function sanitizeAuxiliaryConfig(
  input: unknown,
  base: AuxiliaryConfig = defaultAuxiliaryConfig()
): AuxiliaryConfig {
  const src = (input && typeof input === 'object' ? input : {}) as Record<string, unknown>;
  return {
    mode: oneOf<AuxiliaryMode>(src.mode, ['local_cuda', 'mobile_node', 'same_as_main'] as const, base.mode),
    modelId: str(src.modelId, base.modelId).trim(),
  };
}

export const STT_PROVIDERS: readonly SttProvider[] = [
  'qwen3_asr_local',
  'zipformer_ko_local',
  'whisper_local',
  'sensevoice_ko_local',
  'browser_fallback',
];

export const TTS_PROVIDERS: readonly TtsProvider[] = [
  'voxcpm2_tts',
  'qwen3_tts_clone',
  'zonos3_clone',
  'supertonic3_ko',
  'external_clone_api',
  'local_tts',
  'browser_fallback',
];

export const ZONOS_BACKENDS: readonly ZonosBackend[] = ['cpu', 'vulkan', 'cuda'];
export const EXTERNAL_CLONE_API_FORMATS: readonly ExternalCloneApiFormat[] = [
  'openai_speech',
  'gpt_sovits_v2',
  'cosyvoice',
];

export function defaultAudioConfig(): AudioConfig {
  return {
    sttProvider: 'qwen3_asr_local',
    whisperBinaryPath: '',
    whisperModelPath: '',
    ttsProvider: 'qwen3_tts_clone',
    ttsBinaryPath: '',
    ttsVoice: '',
    sherpaBinaryDir: '',
    sttModelDir: '',
    sileroVadModelPath: '',
    zonosBinaryDir: '',
    zonosModelDir: '',
    zonosBackend: 'cpu',
    zonosPort: 48731,
    supertonicModelDir: '',
    supertonicSpeakerId: 0,
    supertonicSteps: 6,
    externalCloneApiUrl: '',
    externalCloneApiFormat: 'openai_speech',
    koreanTextNormalize: true,
    readNarration: false,
    voxcpm2FastCache: false,
  };
}

function migrateLegacyTtsProvider(provider: TtsProvider): TtsProvider {
  if (provider === 'zonos3_clone' || provider === 'supertonic3_ko') {
    return 'qwen3_tts_clone';
  }
  return provider;
}

export function sanitizeAudioConfig(
  input: unknown,
  base: AudioConfig = defaultAudioConfig()
): AudioConfig {
  const src = (input && typeof input === 'object' ? input : {}) as Record<string, unknown>;
  const defaults = defaultAudioConfig();
  const baseTts = migrateLegacyTtsProvider(base.ttsProvider ?? defaults.ttsProvider);
  const resolvedTts = migrateLegacyTtsProvider(oneOf<TtsProvider>(src.ttsProvider, TTS_PROVIDERS, baseTts));
  return {
    sttProvider: oneOf<SttProvider>(src.sttProvider, STT_PROVIDERS, base.sttProvider ?? defaults.sttProvider),
    whisperBinaryPath: normPathStr(src.whisperBinaryPath, base.whisperBinaryPath ?? ''),
    whisperModelPath: normPathStr(src.whisperModelPath, base.whisperModelPath ?? ''),
    ttsProvider: resolvedTts,
    ttsBinaryPath: normPathStr(src.ttsBinaryPath, base.ttsBinaryPath ?? ''),
    ttsVoice: str(src.ttsVoice, base.ttsVoice ?? '').trim(),
    sherpaBinaryDir: normPathStr(src.sherpaBinaryDir, base.sherpaBinaryDir ?? defaults.sherpaBinaryDir),
    sttModelDir: normPathStr(src.sttModelDir, base.sttModelDir ?? defaults.sttModelDir),
    sileroVadModelPath: normPathStr(src.sileroVadModelPath, base.sileroVadModelPath ?? defaults.sileroVadModelPath),
    zonosBinaryDir: normPathStr(src.zonosBinaryDir, base.zonosBinaryDir ?? defaults.zonosBinaryDir),
    zonosModelDir: normPathStr(src.zonosModelDir, base.zonosModelDir ?? defaults.zonosModelDir),
    zonosBackend: oneOf<ZonosBackend>(src.zonosBackend, ZONOS_BACKENDS, base.zonosBackend ?? defaults.zonosBackend),
    zonosPort: Math.round(num(src.zonosPort, base.zonosPort ?? defaults.zonosPort, 1024, 65535)),
    supertonicModelDir: normPathStr(src.supertonicModelDir, base.supertonicModelDir ?? defaults.supertonicModelDir),
    supertonicSpeakerId: Math.round(
      num(src.supertonicSpeakerId, base.supertonicSpeakerId ?? defaults.supertonicSpeakerId, 0, 9)
    ),
    supertonicSteps: Math.round(
      num(src.supertonicSteps, base.supertonicSteps ?? defaults.supertonicSteps, 4, 12)
    ),
    externalCloneApiUrl: str(src.externalCloneApiUrl, base.externalCloneApiUrl ?? defaults.externalCloneApiUrl)
      .trim()
      .replace(/\/+$/, ''),
    externalCloneApiFormat: oneOf<ExternalCloneApiFormat>(
      src.externalCloneApiFormat,
      EXTERNAL_CLONE_API_FORMATS,
      base.externalCloneApiFormat ?? defaults.externalCloneApiFormat
    ),
    koreanTextNormalize: bool(src.koreanTextNormalize, base.koreanTextNormalize ?? defaults.koreanTextNormalize),
    readNarration: bool(src.readNarration, base.readNarration ?? defaults.readNarration),
    voxcpm2FastCache: bool(
      src.voxcpm2FastCache,
      Boolean(base.voxcpm2FastCache ?? defaults.voxcpm2FastCache)
    ),
  };
}

export const EMBEDDING_POOLINGS: readonly EmbeddingPooling[] = ['cls', 'mean', 'last'];

export function defaultEmbeddingConfig(): EmbeddingConfig {
  return {
    enabled: true,
    modelPath: '',
    pooling: 'cls',
    port: 48732,
    threads: 4,
    contextSize: 2048,
    ubatchSize: 2048,
    idleUnloadSec: 180,
  };
}

export function sanitizeEmbeddingConfig(
  input: unknown,
  base: EmbeddingConfig = defaultEmbeddingConfig()
): EmbeddingConfig {
  const src = (input && typeof input === 'object' ? input : {}) as Record<string, unknown>;
  const defaults = defaultEmbeddingConfig();
  const contextSize = Math.round(num(src.contextSize, base.contextSize ?? defaults.contextSize, 512, 8192));
  const rawUbatch = Math.round(num(src.ubatchSize, base.ubatchSize ?? defaults.ubatchSize, 256, 8192));
  return {
    enabled: bool(src.enabled, base.enabled ?? defaults.enabled),
    modelPath: normPathStr(src.modelPath, base.modelPath ?? defaults.modelPath),
    pooling: oneOf<EmbeddingPooling>(src.pooling, EMBEDDING_POOLINGS, base.pooling ?? defaults.pooling),
    port: Math.round(num(src.port, base.port ?? defaults.port, 1024, 65535)),
    threads: Math.round(num(src.threads, base.threads ?? defaults.threads, 1, 32)),
    contextSize,
    ubatchSize: Math.min(contextSize, Math.max(256, rawUbatch)),
    idleUnloadSec: Math.round(num(src.idleUnloadSec, base.idleUnloadSec ?? defaults.idleUnloadSec, 0, 86400)),
  };
}

export function defaultSyncConfig(): SyncConfig {
  return {
    enabled: true,
    namespaces: [...SYNC_NAMESPACES],
    syncGalleryBlobs: true,
  };
}

export function sanitizeSyncConfig(
  input: unknown,
  base: SyncConfig = defaultSyncConfig()
): SyncConfig {
  const src = (input && typeof input === 'object' ? input : {}) as Record<string, unknown>;
  let namespaces = base.namespaces;
  if (Array.isArray(src.namespaces)) {
    const valid = src.namespaces
      .filter((v): v is SyncNamespace => typeof v === 'string' && (SYNC_NAMESPACES as readonly string[]).includes(v));
    namespaces = [...new Set(valid)];
  }
  return {
    enabled: bool(src.enabled, base.enabled),
    namespaces,
    syncGalleryBlobs: bool(src.syncGalleryBlobs, base.syncGalleryBlobs),
  };
}

export function defaultConfig(): ServerConfig {
  const root = appRoot();
  return {
    host: '0.0.0.0',
    port: 8787,
    auth_enabled: true,
    auth_token: randomBytes(16).toString('hex'),
    auth_token_custom: false,
    allow_localhost_without_auth: true,
    llm_idle_timeout_sec: 300,
    sd_unload_grace_sec: 0,
    ontologyAdviceEnabled: true,
    comfyui_models_root: '',
    llm_dirs: [],
    checkpoint_dirs: [],
    diffusion_dirs: [],
    lora_dirs: [],
    vae_dirs: [],
    text_encoder_dirs: [],
    draft_mtp_dirs: [],
    upscaler_dirs: [],
    outputs_dir: path.join(root, 'outputs'),
    runtime_dir: path.join(root, 'runtime'),
    llm_engine: 'auto',
    llama_binary_path: '',
    bmoe_binary_path: '',
    sd_binary_path: '',
    sd_cli_binary_path: '',
    llama_binary_prefix_args: [],
    bmoe_binary_prefix_args: [],
    sd_binary_prefix_args: [],
    sd_cli_binary_prefix_args: [],
    llm_load_timeout_sec: 600,
    sd_load_timeout_sec: 600,
    sd_attn_default_migrated: false,
    sd_vae_gpu_default_migrated: false,
    desktop: defaultDesktopSettings(),
    mobileNode: defaultMobileNodeConfig(),
    auxiliary: defaultAuxiliaryConfig(),
    audio: defaultAudioConfig(),
    embedding: defaultEmbeddingConfig(),
    sync: defaultSyncConfig(),
  };
}

function num(v: unknown, fallback: number, min?: number, max?: number): number {
  const n = typeof v === 'string' && v.trim() !== '' ? Number(v) : v;
  if (typeof n !== 'number' || !Number.isFinite(n)) return fallback;
  let out = n;
  if (min !== undefined && out < min) out = min;
  if (max !== undefined && out > max) out = max;
  return out;
}

function bool(v: unknown, fallback: boolean): boolean {
  if (typeof v === 'boolean') return v;
  if (v === 'true' || v === 1 || v === '1') return true;
  if (v === 'false' || v === 0 || v === '0') return false;
  return fallback;
}

function str(v: unknown, fallback: string): string {
  return typeof v === 'string' ? v : fallback;
}

/** 경로 문자열의 중복 역슬래시·따옴표·끝 구분자를 정규화합니다(UNC 접두사 `\\server\share` 보존). */
export function normalizeFsPath(raw: string): string {
  let s = raw.trim();
  if ((s.startsWith('"') && s.endsWith('"')) || (s.startsWith("'") && s.endsWith("'"))) {
    s = s.slice(1, -1).trim();
  }
  if (!s) return '';
  if (process.platform === 'win32') {
    const isUnc = /^\\\\[^\\]/.test(s);
    const body = isUnc ? s.slice(2) : s;
    const collapsed = body.replace(/[\\/]+/g, '\\');
    s = path.normalize(isUnc ? `\\\\${collapsed}` : collapsed);
    if (s.length > 3 && /[\\/]$/.test(s) && !/^\\\\[^\\]+\\[^\\]+\\?$/.test(s)) {
      s = s.replace(/[\\/]+$/, '');
    }
    return s;
  }
  s = path.normalize(s);
  if (s.length > 1 && s.endsWith('/')) s = s.replace(/\/+$/, '');
  return s;
}

function normPathStr(v: unknown, fallback: string): string {
  return normalizeFsPath(str(v, fallback));
}

function pathArray(v: unknown, fallback: string[]): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const item of strArray(v, fallback)) {
    const n = normalizeFsPath(item);
    if (!n) continue;
    const key = process.platform === 'win32' ? n.toLowerCase() : n;
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(n);
  }
  return out;
}

function oneOf<T extends string>(v: unknown, allowed: readonly T[], fallback: T): T {
  return typeof v === 'string' && (allowed as readonly string[]).includes(v) ? (v as T) : fallback;
}

function strArray(v: unknown, fallback: string[]): string[] {
  if (!Array.isArray(v)) {
    if (typeof v === 'string') {
      return v
        .split(/\r?\n/)
        .map((s) => s.trim())
        .filter(Boolean);
    }
    return fallback;
  }
  return v.filter((s): s is string => typeof s === 'string').map((s) => s.trim()).filter(Boolean);
}

export function sanitizeLlmPreset(input: unknown, base: LlmPreset = defaultLlmPreset()): LlmPreset {
  const src = (input && typeof input === 'object' ? input : {}) as Record<string, unknown>;
  const ngl = src.n_gpu_layers;
  let n_gpu_layers: 'auto' | number = base.n_gpu_layers;
  if (ngl === 'auto' || ngl === '' || ngl === 'AUTO') n_gpu_layers = 'auto';
  else if (ngl !== undefined) n_gpu_layers = Math.round(num(ngl, typeof base.n_gpu_layers === 'number' ? base.n_gpu_layers : 0, 0, 999));
  return {
    llm_engine: oneOf<LlmEngineKind>(src.llm_engine, ['auto', 'llama', 'bmoe'] as const, base.llm_engine ?? 'auto'),
    bmoe_cache_mb: Math.round(num(src.bmoe_cache_mb, base.bmoe_cache_mb ?? 0, 0, 524288)),
    bmoe_cache_ceil_mb: Math.round(num(src.bmoe_cache_ceil_mb, base.bmoe_cache_ceil_mb ?? 0, -1, 524288)),
    bmoe_prefill_device: oneOf(src.bmoe_prefill_device, ['auto', 'cpu', 'gpu'] as const, base.bmoe_prefill_device ?? 'auto'),
    bmoe_auto_plan: bool(src.bmoe_auto_plan, base.bmoe_auto_plan ?? true),
    bmoe_row_stream:
      src.bmoe_row_stream === undefined
        ? (base.bmoe_row_stream ?? false)
        : typeof src.bmoe_row_stream === 'string' && src.bmoe_row_stream.trim().toLowerCase() === 'auto'
          ? 'auto'
          : bool(src.bmoe_row_stream, base.bmoe_row_stream === true),
    bmoe_ctx_checkpoints: Math.round(num(src.bmoe_ctx_checkpoints, base.bmoe_ctx_checkpoints ?? 16, -1, 64)),
    fit: oneOf(src.fit, ['on', 'off'] as const, base.fit),
    fit_ctx: Math.round(num(src.fit_ctx, base.fit_ctx, 256, 1048576)),
    n_gpu_layers,
    cpu_moe: bool(src.cpu_moe, base.cpu_moe),
    n_cpu_moe: Math.round(num(src.n_cpu_moe, base.n_cpu_moe, 0, 999)),
    moe_cache_mb: Math.round(num(src.moe_cache_mb, base.moe_cache_mb ?? 0, 0, 524288)),
    override_tensor: strArray(src.override_tensor, base.override_tensor),
    kv_offload: bool(src.kv_offload, base.kv_offload),
    load_mode: oneOf(src.load_mode, ['mmap', 'no-mmap', 'mlock'] as const, base.load_mode),
    lazy_mode: oneOf(src.lazy_mode, ['auto', 'on', 'off'] as const, base.lazy_mode ?? 'auto'),
    split_mode: oneOf(src.split_mode, ['none', 'layer', 'row', 'tensor'] as const, base.split_mode),
    main_gpu: Math.round(num(src.main_gpu, base.main_gpu, 0, 63)),
    flash_attn: oneOf(src.flash_attn, ['auto', 'on', 'off'] as const, base.flash_attn),
    cache_type_k: oneOf<KvCacheType>(src.cache_type_k, KV_CACHE_TYPES, base.cache_type_k),
    cache_type_v: oneOf<KvCacheType>(src.cache_type_v, KV_CACHE_TYPES, base.cache_type_v),
    swa_full: bool(src.swa_full, base.swa_full),
    ctx_size: Math.round(num(src.ctx_size, base.ctx_size, 256, 4194304)),
    batch_size: Math.round(num(src.batch_size, base.batch_size, 1, 65536)),
    ubatch_size: Math.round(num(src.ubatch_size, base.ubatch_size, 1, 65536)),
    parallel: Math.round(num(src.parallel, base.parallel, 1, 64)),
    threads: Math.round(num(src.threads, base.threads, 0, 512)),
    threads_batch: Math.round(num(src.threads_batch, base.threads_batch, 0, 512)),
    prio: Math.round(num(src.prio, base.prio, -1, 3)),
    speculative_mode: (() => {
      const explicitMode =
        src.speculative_mode === 'none' || src.speculative_mode === 'draft-mtp' || src.speculative_mode === 'draft-model'
          ? src.speculative_mode
          : undefined;
      if (explicitMode !== undefined) return explicitMode;
      if (src.specMtpEnabled === true) return 'draft-mtp';
      if (src.specMtpEnabled === false && base.speculative_mode === 'draft-mtp') return 'none';
      return base.speculative_mode;
    })(),
    draft_model_id: str(src.draft_model_id, base.draft_model_id),
    spec_draft_n_max: Math.round(num(src.spec_draft_n_max, base.spec_draft_n_max, 1, 256)),
    spec_draft_p_min: num(src.spec_draft_p_min, base.spec_draft_p_min, 0, 1),
    specMtpEnabled: (() => {
      if (typeof src.specMtpEnabled === 'boolean') return src.specMtpEnabled;
      if (src.speculative_mode === 'draft-mtp') return true;
      if (src.speculative_mode === 'none' || src.speculative_mode === 'draft-model') return false;
      return Boolean(base.specMtpEnabled ?? base.speculative_mode === 'draft-mtp');
    })(),
    specMtpModelPath: str(src.specMtpModelPath, base.specMtpModelPath ?? ''),
    specMtpDraftMax: Math.round(num(src.specMtpDraftMax, base.specMtpDraftMax ?? 2, 1, 4)),
    jinja: bool(src.jinja, base.jinja),
    enable_thinking: oneOf(src.enable_thinking, ['auto', 'on', 'off'] as const, base.enable_thinking),
    temperature: num(src.temperature, base.temperature, 0, 5),
    top_p: num(src.top_p, base.top_p, 0, 1),
    top_k: Math.round(num(src.top_k, base.top_k, 0, 100000)),
    min_p: num(src.min_p, base.min_p, 0, 1),
    repeat_penalty: num(src.repeat_penalty, base.repeat_penalty, 0, 5),
    presence_penalty: num(src.presence_penalty, base.presence_penalty, -5, 5),
    frequency_penalty: num(src.frequency_penalty, base.frequency_penalty, -5, 5),
    seed: Math.round(num(src.seed, base.seed, -1, 4294967295)),
    max_tokens: Math.round(num(src.max_tokens, base.max_tokens, -1, 4194304)),
    extra_args: str(src.extra_args, base.extra_args),
  };
}

export const SD_LORA_APPLY_MODES: readonly SdLoraApplyMode[] = ['auto', 'immediately', 'at_runtime', 'merge', 'forward'];
export const SD_TAE_DECODE_MODES: readonly SdTaeDecodeMode[] = [
  'preview_only',
  'fast_decode',
  'full',
  'draft_decode',
  'tae_only',
];

const SD_FLASH_ATTN_VALUES = new Set([
  'on',
  'off',
  'auto',
  'flash',
  'sage',
  'sage1',
  'sage2',
  'sage2++',
  'sage3',
  'int8',
  'i8',
  'sol',
  'spark',
]);
const SD_FLASH_ATTN_MODULES = new Set([
  'diffusion',
  'dit',
  'unet',
  'vae',
  'te',
  'clip',
  'text_encoder',
  'controlnet',
  'llm',
]);
const SD_PREDICTION_VALUES = new Set([
  '',
  'default',
  'eps',
  'v',
  'edm_v',
  'flow',
  'sd3_flow',
  'flux2_flow',
  'flux_flow',
  'sefi_flow',
  'minit2i_flow',
  'sensenova_u1_flow',
  'flux3_flow',
  'h3_av_flow',
  'ming_image_flow',
]);
const SD_VAE_FORMAT_VALUES = new Set(['', 'default', 'auto', 'flux', 'sd3', 'flux2', 'wan']);
const SD_RNG_VALUES = new Set(['', 'default', 'std_default', 'cuda', 'cpu']);

export function isValidSdFlashAttnExpr(raw: string): boolean {
  const clean = raw.trim();
  if (!clean) return true;
  const parts = clean.split(',');
  for (const part of parts) {
    const token = part.trim().toLowerCase();
    if (!token) return false;
    if (token.includes('=')) {
      const [mod, val, ...rest] = token.split('=');
      if (rest.length > 0 || !mod || !val) return false;
      if (!SD_FLASH_ATTN_MODULES.has(mod.trim()) || !SD_FLASH_ATTN_VALUES.has(val.trim())) return false;
    } else if (!SD_FLASH_ATTN_VALUES.has(token)) {
      return false;
    }
  }
  return true;
}

export interface ValidationFailure {
  ok: false;
  field: string;
  message: string;
}

export interface ValidationSuccess<T> {
  ok: true;
  value: T;
}

export type ValidationResult<T> = ValidationSuccess<T> | ValidationFailure;

function fail(field: string, message: string): ValidationFailure {
  return { ok: false, field, message };
}

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return Boolean(v) && typeof v === 'object' && !Array.isArray(v);
}

function checkBool(obj: Record<string, unknown>, key: string, label: string): ValidationResult<boolean | undefined> {
  if (!(key in obj) || obj[key] === undefined) return { ok: true, value: undefined };
  if (typeof obj[key] !== 'boolean') return fail(key, `${label} 값은 참/거짓(boolean)이어야 합니다.`);
  return { ok: true, value: obj[key] as boolean };
}

function checkNumRange(
  obj: Record<string, unknown>,
  key: string,
  label: string,
  min: number,
  max: number,
  integer = false
): ValidationResult<number | undefined> {
  if (!(key in obj) || obj[key] === undefined) return { ok: true, value: undefined };
  const raw = obj[key];
  if (typeof raw !== 'number' || !Number.isFinite(raw)) {
    return fail(key, `${label} 값은 숫자여야 합니다.`);
  }
  if (integer && !Number.isInteger(raw)) {
    return fail(key, `${label} 값은 정수여야 합니다.`);
  }
  if (raw < min || raw > max) {
    return fail(key, `${label} 값은 ${min}~${max} 범위여야 합니다.`);
  }
  return { ok: true, value: raw };
}

function checkEnum<T extends string>(
  obj: Record<string, unknown>,
  key: string,
  label: string,
  allowed: readonly T[],
  caseInsensitive = false
): ValidationResult<T | undefined> {
  if (!(key in obj) || obj[key] === undefined) return { ok: true, value: undefined };
  const raw = obj[key];
  if (typeof raw !== 'string') return fail(key, `${label} 값은 문자열이어야 합니다.`);
  const norm = caseInsensitive ? raw.trim().toLowerCase() : raw.trim();
  if (!(allowed as readonly string[]).includes(norm)) {
    return fail(key, `${label} 값은 ${allowed.join(', ')} 중 하나여야 합니다.`);
  }
  return { ok: true, value: norm as T };
}

function checkString(
  obj: Record<string, unknown>,
  key: string,
  label: string,
  maxLen = 2048
): ValidationResult<string | undefined> {
  if (!(key in obj) || obj[key] === undefined) return { ok: true, value: undefined };
  if (typeof obj[key] !== 'string') return fail(key, `${label} 값은 문자열이어야 합니다.`);
  const s = obj[key] as string;
  if (s.length > maxLen) return fail(key, `${label} 값이 너무 깁니다.`);
  return { ok: true, value: s };
}

export function validateSdPresetPatch(input: unknown): ValidationResult<Partial<SdPreset>> {
  if (!isPlainObject(input)) return fail('sd', '이미지 엔진 설정 형식이 올바르지 않습니다.');
  const out: Partial<SdPreset> = {};

  for (const [key, label] of [
    ['vae_tiling', 'VAE 타일링'],
    ['vae_on_cpu', 'VAE CPU 처리'],
    ['clip_on_cpu', '텍스트 인코더 CPU 처리'],
    ['offload_to_cpu', '가중치 CPU 오프로드'],
  ] as const) {
    const r = checkBool(input, key, label);
    if (!r.ok) return r;
    if (r.value !== undefined) out[key] = r.value;
  }

  const tileSize = checkNumRange(input, 'vae_tile_size', 'VAE 타일 크기', 0, 4096, true);
  if (!tileSize.ok) return tileSize;
  if (tileSize.value !== undefined) out.vae_tile_size = tileSize.value;

  const tileOverlap = checkNumRange(input, 'vae_tile_overlap', 'VAE 타일 겹침 비율', 0, 0.99, false);
  if (!tileOverlap.ok) return tileOverlap;
  if (tileOverlap.value !== undefined) out.vae_tile_overlap = tileOverlap.value;

  const condCache = checkNumRange(input, 'conditioning_cache_size', '컨디셔닝 캐시 크기', 0, 128, true);
  if (!condCache.ok) return condCache;
  if (condCache.value !== undefined) out.conditioning_cache_size = condCache.value;

  const threads = checkNumRange(input, 'threads', '이미지 엔진 CPU 스레드', 0, 512, true);
  if (!threads.ok) return threads;
  if (threads.value !== undefined) out.threads = threads.value;

  const loraMode = checkEnum(input, 'lora_apply_mode', 'LoRA 적용 방식', SD_LORA_APPLY_MODES, true);
  if (!loraMode.ok) return loraMode;
  if (loraMode.value !== undefined) out.lora_apply_mode = loraMode.value;

  const batchedCfg = checkEnum(input, 'batched_cfg', '배치 CFG', ['on', 'off'] as const, true);
  if (!batchedCfg.ok) return batchedCfg;
  if (batchedCfg.value !== undefined) out.batched_cfg = batchedCfg.value;

  const taeMode = checkEnum<SdTaeDecodeMode>(
    input,
    'tae_decode_mode',
    'TAE 디코드 모드',
    SD_TAE_DECODE_MODES,
    true
  );
  if (!taeMode.ok) return taeMode;
  if (taeMode.value !== undefined) out.tae_decode_mode = taeMode.value;

  const taeRef = checkString(input, 'tae', 'TAE 경량 디코더', 512);
  if (!taeRef.ok) return taeRef;
  if (taeRef.value !== undefined) out.tae = taeRef.value.trim();

  if ('flash_attn' in input && input.flash_attn !== undefined) {
    const v = input.flash_attn;
    if (typeof v === 'boolean') {
      out.flash_attn = v;
    } else if (typeof v === 'string') {
      if (!isValidSdFlashAttnExpr(v)) {
        return fail('flash_attn', 'Flash Attention 설정 형식이 올바르지 않습니다.');
      }
      out.flash_attn = v.trim();
    } else {
      return fail('flash_attn', 'Flash Attention 값은 참/거짓 또는 허용된 모드 문자열이어야 합니다.');
    }
  }

  if ('flash_attn_mode' in input && input.flash_attn_mode !== undefined) {
    if (typeof input.flash_attn_mode !== 'string') {
      return fail('flash_attn_mode', 'Flash Attention 세부 모드는 문자열이어야 합니다.');
    }
    if (!isValidSdFlashAttnExpr(input.flash_attn_mode)) {
      return fail('flash_attn_mode', 'Flash Attention 세부 모드 값이 올바르지 않습니다.');
    }
    out.flash_attn_mode = input.flash_attn_mode.trim();
  }

  if ('attn_type' in input && input.attn_type !== undefined) {
    if (typeof input.attn_type !== 'string') {
      return fail('attn_type', '어텐션 방식 값은 문자열이어야 합니다.');
    }
    if (!isValidSdFlashAttnExpr(input.attn_type)) {
      return fail('attn_type', '어텐션 방식 설정 값이 올바르지 않습니다.');
    }
    out.attn_type = input.attn_type.trim();
  }

  for (const [key, label, maxLen] of [
    ['weight_type', '가중치 양자화 형식', 64],
    ['tensor_type_rules', '텐서별 양자화 규칙', 512],
    ['extra_args', '이미지 엔진 추가 옵션', 2048],
  ] as const) {
    const r = checkString(input, key, label, maxLen);
    if (!r.ok) return r;
    if (r.value !== undefined) out[key] = key === 'extra_args' ? r.value : r.value.trim();
  }

  if ('prediction' in input && input.prediction !== undefined) {
    if (typeof input.prediction !== 'string' || !SD_PREDICTION_VALUES.has(input.prediction.trim().toLowerCase())) {
      return fail('prediction', '지원하지 않는 예측 방식 값입니다.');
    }
    out.prediction = input.prediction.trim().toLowerCase();
  }
  if ('vae_format' in input && input.vae_format !== undefined) {
    if (typeof input.vae_format !== 'string' || !SD_VAE_FORMAT_VALUES.has(input.vae_format.trim().toLowerCase())) {
      return fail('vae_format', '지원하지 않는 VAE 형식 값입니다.');
    }
    out.vae_format = input.vae_format.trim().toLowerCase();
  }
  if ('rng' in input && input.rng !== undefined) {
    if (typeof input.rng !== 'string' || !SD_RNG_VALUES.has(input.rng.trim().toLowerCase())) {
      return fail('rng', '지원하지 않는 난수 생성기 값입니다.');
    }
    out.rng = input.rng.trim().toLowerCase();
  }

  return { ok: true, value: out };
}

export function validateLlmPresetPatch(input: unknown): ValidationResult<Partial<LlmPreset>> {
  if (!isPlainObject(input)) return fail('llm', 'LLM 엔진 설정 형식이 올바르지 않습니다.');
  const out: Partial<LlmPreset> = {};

  for (const [key, label] of [
    ['cpu_moe', 'MoE 전체 CPU 배치'],
    ['kv_offload', 'KV 캐시 GPU 배치'],
    ['swa_full', '슬라이딩 윈도우 전체 확장'],
    ['jinja', 'Jinja 템플릿 사용'],
  ] as const) {
    const r = checkBool(input, key, label);
    if (!r.ok) return r;
    if (r.value !== undefined) out[key] = r.value;
  }

  if ('n_gpu_layers' in input && input.n_gpu_layers !== undefined) {
    const v = input.n_gpu_layers;
    if (v === 'auto' || v === 'AUTO') {
      out.n_gpu_layers = 'auto';
    } else if (typeof v === 'number' && Number.isInteger(v) && v >= 0 && v <= 999) {
      out.n_gpu_layers = v;
    } else {
      return fail('n_gpu_layers', 'GPU 레이어 수는 auto 또는 0~999 범위의 정수여야 합니다.');
    }
  }

  if ('override_tensor' in input && input.override_tensor !== undefined) {
    const v = input.override_tensor;
    if (!Array.isArray(v) || !v.every((item) => typeof item === 'string')) {
      return fail('override_tensor', '텐서 단위 배치 규칙은 문자열 목록이어야 합니다.');
    }
    out.override_tensor = v.map((s) => s.trim()).filter(Boolean);
  }

  const llmEngine = checkEnum<LlmEngineKind>(input, 'llm_engine', 'LLM 엔진', ['auto', 'llama', 'bmoe'] as const);
  if (!llmEngine.ok) return llmEngine;
  if (llmEngine.value !== undefined) out.llm_engine = llmEngine.value;

  const bmoePrefill = checkEnum(input, 'bmoe_prefill_device', 'BigMoeOnEdge 프리필 장치', ['auto', 'cpu', 'gpu'] as const);
  if (!bmoePrefill.ok) return bmoePrefill;
  if (bmoePrefill.value !== undefined) out.bmoe_prefill_device = bmoePrefill.value;

  const bmoeAutoPlan = checkBool(input, 'bmoe_auto_plan', 'BigMoeOnEdge 자동 플래닝');
  if (!bmoeAutoPlan.ok) return bmoeAutoPlan;
  if (bmoeAutoPlan.value !== undefined) out.bmoe_auto_plan = bmoeAutoPlan.value;

  const bmoeCacheMb = checkNumRange(input, 'bmoe_cache_mb', 'BigMoeOnEdge 전문가 캐시(MiB)', 0, 524288, true);
  if (!bmoeCacheMb.ok) return bmoeCacheMb;
  if (bmoeCacheMb.value !== undefined) out.bmoe_cache_mb = bmoeCacheMb.value;

  const bmoeCacheCeilMb = checkNumRange(input, 'bmoe_cache_ceil_mb', 'BigMoeOnEdge 자동 캐시 상한(MiB)', -1, 524288, true);
  if (!bmoeCacheCeilMb.ok) return bmoeCacheCeilMb;
  if (bmoeCacheCeilMb.value !== undefined) out.bmoe_cache_ceil_mb = bmoeCacheCeilMb.value;

  if ('bmoe_row_stream' in input && input.bmoe_row_stream !== undefined) {
    const rawRowStream = input.bmoe_row_stream;
    if (typeof rawRowStream === 'boolean') {
      out.bmoe_row_stream = rawRowStream;
    } else if (typeof rawRowStream === 'string' && rawRowStream.trim().toLowerCase() === 'auto') {
      out.bmoe_row_stream = 'auto';
    } else {
      return fail('bmoe_row_stream', 'BigMoeOnEdge 임베딩 SSD 직독 값은 참/거짓(boolean) 또는 auto여야 합니다.');
    }
  }

  const bmoeCtxCheckpoints = checkNumRange(input, 'bmoe_ctx_checkpoints', 'BigMoeOnEdge 컨텍스트 체크포인트', -1, 64, true);
  if (!bmoeCtxCheckpoints.ok) return bmoeCtxCheckpoints;
  if (bmoeCtxCheckpoints.value !== undefined) out.bmoe_ctx_checkpoints = bmoeCtxCheckpoints.value;

  const moeCacheMb = checkNumRange(input, 'moe_cache_mb', 'GPU 전문가 캐시(MiB)', 0, 524288, true);
  if (!moeCacheMb.ok) return moeCacheMb;
  if (moeCacheMb.value !== undefined) out.moe_cache_mb = moeCacheMb.value;

  const fit = checkEnum(input, 'fit', '자동 메모리 맞춤', ['on', 'off'] as const);
  if (!fit.ok) return fit;
  if (fit.value !== undefined) out.fit = fit.value;

  const loadMode = checkEnum(input, 'load_mode', '모델 로딩 방식', ['mmap', 'no-mmap', 'mlock'] as const);
  if (!loadMode.ok) return loadMode;
  if (loadMode.value !== undefined) out.load_mode = loadMode.value;

  const lazyMode = checkEnum(input, 'lazy_mode', 'SSD 지연 로딩', ['auto', 'on', 'off'] as const);
  if (!lazyMode.ok) return lazyMode;
  if (lazyMode.value !== undefined) out.lazy_mode = lazyMode.value;

  const splitMode = checkEnum(input, 'split_mode', '멀티 GPU 분할', ['none', 'layer', 'row', 'tensor'] as const);
  if (!splitMode.ok) return splitMode;
  if (splitMode.value !== undefined) out.split_mode = splitMode.value;

  const flashAttn = checkEnum(input, 'flash_attn', 'Flash Attention', ['auto', 'on', 'off'] as const);
  if (!flashAttn.ok) return flashAttn;
  if (flashAttn.value !== undefined) out.flash_attn = flashAttn.value;

  const cacheK = checkEnum(input, 'cache_type_k', 'K 캐시 양자화', KV_CACHE_TYPES);
  if (!cacheK.ok) return cacheK;
  if (cacheK.value !== undefined) out.cache_type_k = cacheK.value;

  const cacheV = checkEnum(input, 'cache_type_v', 'V 캐시 양자화', KV_CACHE_TYPES);
  if (!cacheV.ok) return cacheV;
  if (cacheV.value !== undefined) out.cache_type_v = cacheV.value;

  const specMode = checkEnum(input, 'speculative_mode', '투기적 디코딩 방식', ['none', 'draft-mtp', 'draft-model'] as const);
  if (!specMode.ok) return specMode;
  if (specMode.value !== undefined) out.speculative_mode = specMode.value;

  const thinking = checkEnum(input, 'enable_thinking', '추론 모드', ['auto', 'on', 'off'] as const);
  if (!thinking.ok) return thinking;
  if (thinking.value !== undefined) out.enable_thinking = thinking.value;

  const intFields: Array<[keyof LlmPreset, string, number, number]> = [
    ['fit_ctx', '최소 컨텍스트 하한', 256, 1048576],
    ['n_cpu_moe', 'CPU MoE 레이어 수', 0, 999],
    ['main_gpu', '주 GPU 번호', 0, 63],
    ['ctx_size', '컨텍스트 길이', 256, 4194304],
    ['batch_size', '배치 크기', 1, 65536],
    ['ubatch_size', '마이크로배치 크기', 1, 65536],
    ['parallel', '병렬 슬롯 수', 1, 64],
    ['threads', 'CPU 스레드 수', 0, 512],
    ['threads_batch', '배치 스레드 수', 0, 512],
    ['prio', '프로세스 우선순위', -1, 3],
    ['spec_draft_n_max', '최대 초안 토큰 수', 1, 256],
    ['top_k', '상위 후보 개수', 0, 100000],
    ['seed', '고정 시드', -1, 4294967295],
    ['max_tokens', '최대 응답 토큰 수', -1, 4194304],
  ];
  for (const [key, label, min, max] of intFields) {
    const r = checkNumRange(input, key, label, min, max, true);
    if (!r.ok) return r;
    if (r.value !== undefined) (out as Record<string, unknown>)[key] = r.value;
  }

  const floatFields: Array<[keyof LlmPreset, string, number, number]> = [
    ['spec_draft_p_min', '최소 채택 확률', 0, 1],
    ['temperature', '창의성 온도', 0, 5],
    ['top_p', '누적 확률 임계값', 0, 1],
    ['min_p', '최소 확률 임계값', 0, 1],
    ['repeat_penalty', '반복 억제', 0, 5],
    ['presence_penalty', '등장 빈도 억제', -5, 5],
    ['frequency_penalty', '빈도 비례 억제', -5, 5],
  ];
  for (const [key, label, min, max] of floatFields) {
    const r = checkNumRange(input, key, label, min, max, false);
    if (!r.ok) return r;
    if (r.value !== undefined) (out as Record<string, unknown>)[key] = r.value;
  }

  const specMtpEnabled = checkBool(input, 'specMtpEnabled', 'MTP 추측 디코딩 사용');
  if (!specMtpEnabled.ok) return specMtpEnabled;
  if (specMtpEnabled.value !== undefined) out.specMtpEnabled = specMtpEnabled.value;

  const specMtpDraftMax = checkNumRange(input, 'specMtpDraftMax', 'MTP 드래프트 토큰 수', 1, 4, true);
  if (!specMtpDraftMax.ok) return specMtpDraftMax;
  if (specMtpDraftMax.value !== undefined) out.specMtpDraftMax = specMtpDraftMax.value;

  const specMtpModelPath = checkString(input, 'specMtpModelPath', '외부 MTP 모델 경로', 1024);
  if (!specMtpModelPath.ok) return specMtpModelPath;
  if (specMtpModelPath.value !== undefined) out.specMtpModelPath = specMtpModelPath.value;

  const draftId = checkString(input, 'draft_model_id', '드래프트 모델', 512);
  if (!draftId.ok) return draftId;
  if (draftId.value !== undefined) out.draft_model_id = draftId.value;

  const extraArgs = checkString(input, 'extra_args', 'LLM 추가 옵션', 2048);
  if (!extraArgs.ok) return extraArgs;
  if (extraArgs.value !== undefined) out.extra_args = extraArgs.value;

  return { ok: true, value: out };
}

export function validateServerEnginePatch(input: unknown): ValidationResult<Partial<EngineSettingsServerFields>> {
  if (!isPlainObject(input)) return fail('server', '서버 엔진 설정 형식이 올바르지 않습니다.');
  const out: Partial<EngineSettingsServerFields> = {};
  const idle = checkNumRange(input, 'llm_idle_timeout_sec', 'LLM 유휴 자동 언로드 시간', -1, 86400, false);
  if (!idle.ok) return idle;
  if (idle.value !== undefined) out.llm_idle_timeout_sec = idle.value;

  const grace = checkNumRange(input, 'sd_unload_grace_sec', '이미지 모델 유지 시간', 0, 3600, false);
  if (!grace.ok) return grace;
  if (grace.value !== undefined) out.sd_unload_grace_sec = grace.value;

  const ontologyAdvice = checkBool(input, 'ontologyAdviceEnabled', '권장 설정 알림');
  if (!ontologyAdvice.ok) return ontologyAdvice;
  if (ontologyAdvice.value !== undefined) out.ontologyAdviceEnabled = ontologyAdvice.value;

  const llmEngine = checkEnum<LlmEngineKind>(input, 'llm_engine', 'PC LLM 엔진', ['auto', 'llama', 'bmoe'] as const);
  if (!llmEngine.ok) return llmEngine;
  if (llmEngine.value !== undefined) out.llm_engine = llmEngine.value;

  return { ok: true, value: out };
}

function sanitizeSdFlashAttn(v: unknown, fallback: boolean | string): boolean | string {
  if (typeof v === 'boolean') return v;
  if (v === 1 || v === '1' || v === 'true') return true;
  if (v === 0 || v === '0' || v === 'false') return false;
  if (typeof v === 'string') {
    const clean = v.trim();
    if (clean) return clean;
  }
  return fallback;
}

export function sanitizeSdPreset(input: unknown, base: SdPreset = defaultSdPreset()): SdPreset {
  const src = (input && typeof input === 'object' ? input : {}) as Record<string, unknown>;
  const defaults = defaultSdPreset();
  const baseMode = base.lora_apply_mode ?? defaults.lora_apply_mode ?? 'auto';
  const rawLoraMode = typeof src.lora_apply_mode === 'string' ? src.lora_apply_mode.trim().toLowerCase() : src.lora_apply_mode;
  const lora_apply_mode: SdLoraApplyMode =
    rawLoraMode === '' || rawLoraMode === 'default'
      ? 'auto'
      : oneOf<SdLoraApplyMode>(rawLoraMode, SD_LORA_APPLY_MODES, baseMode);
  const baseOverlap = base.vae_tile_overlap ?? defaults.vae_tile_overlap ?? 0.125;
  const baseCache = base.conditioning_cache_size ?? defaults.conditioning_cache_size ?? 8;
  const baseBatchedCfg = base.batched_cfg ?? defaults.batched_cfg ?? 'off';
  const baseTaeMode = base.tae_decode_mode ?? defaults.tae_decode_mode ?? 'preview_only';
  const rawAttnType = typeof src.attn_type === 'string' ? src.attn_type.trim() : '';
  const hasExplicitAttnType = rawAttnType.length > 0;
  const explicitFlashAttnMode = typeof src.flash_attn_mode === 'string' ? src.flash_attn_mode.trim() : '';
  const flashAttnTurnedOff =
    ('flash_attn' in src &&
      (src.flash_attn === false ||
        src.flash_attn === 0 ||
        src.flash_attn === '0' ||
        (typeof src.flash_attn === 'string' && /^(?:false|off)$/i.test(src.flash_attn.trim())))) ||
    explicitFlashAttnMode.toLowerCase() === 'off';
  const nextAttnType = hasExplicitAttnType
    ? rawAttnType
    : flashAttnTurnedOff
      ? 'off'
      : explicitFlashAttnMode
        ? ''
        : (base.attn_type ?? defaults.attn_type ?? 'sage').trim();
  return {
    flash_attn: sanitizeSdFlashAttn(src.flash_attn, base.flash_attn),
    flash_attn_mode: str(src.flash_attn_mode, base.flash_attn_mode ?? '').trim(),
    attn_type: nextAttnType,
    offload_to_cpu: bool(src.offload_to_cpu, base.offload_to_cpu),
    clip_on_cpu: bool(src.clip_on_cpu, base.clip_on_cpu),
    vae_on_cpu: bool(src.vae_on_cpu, base.vae_on_cpu),
    vae_tiling: bool(src.vae_tiling, base.vae_tiling),
    vae_tile_size: Math.round(num(src.vae_tile_size, base.vae_tile_size, 0, 4096)),
    vae_tile_overlap: num(src.vae_tile_overlap, baseOverlap, 0, 0.99),
    weight_type: str(src.weight_type, base.weight_type).trim(),
    lora_apply_mode,
    prediction: str(src.prediction, base.prediction ?? '').trim(),
    vae_format: str(src.vae_format, base.vae_format ?? '').trim(),
    rng: str(src.rng, base.rng ?? '').trim(),
    tensor_type_rules: str(src.tensor_type_rules, base.tensor_type_rules ?? '').trim(),
    conditioning_cache_size: Math.round(num(src.conditioning_cache_size, baseCache, 0, 128)),
    batched_cfg: oneOf(src.batched_cfg, ['on', 'off'] as const, baseBatchedCfg),
    tae: str(src.tae, base.tae ?? '').trim(),
    tae_decode_mode: oneOf<SdTaeDecodeMode>(
      typeof src.tae_decode_mode === 'string' ? src.tae_decode_mode.trim().toLowerCase() : src.tae_decode_mode,
      SD_TAE_DECODE_MODES,
      baseTaeMode
    ),
    threads: Math.round(num(src.threads, base.threads, 0, 512)),
    extra_args: str(src.extra_args, base.extra_args),
  };
}

export function validateServerPassword(raw: unknown): { ok: true; value: string } | { ok: false; error: string } {
  if (typeof raw !== 'string') {
    return { ok: false, error: '서버 비밀번호 형식이 올바르지 않습니다.' };
  }
  const trimmed = raw.trim();
  if (trimmed.length < 4) {
    return { ok: false, error: '서버 비밀번호는 4자 이상 입력해 주세요.' };
  }
  if (trimmed.length > 128) {
    return { ok: false, error: '서버 비밀번호는 128자 이하로 입력해 주세요.' };
  }
  if (/[^\x21-\x7E]/.test(trimmed)) {
    return {
      ok: false,
      error: '서버 비밀번호는 공백·줄바꿈 없는 영문, 숫자, 기호만 사용할 수 있습니다.',
    };
  }
  return { ok: true, value: trimmed };
}

export function sanitizeConfig(input: unknown, base: ServerConfig): ServerConfig {
  const src = (input && typeof input === 'object' ? input : {}) as Record<string, unknown>;
  const hasServerPassword = typeof src.server_password === 'string' && src.server_password.trim().length > 0;
  const rawTokenCandidate = hasServerPassword
    ? String(src.server_password).trim()
    : str(src.auth_token, base.auth_token).trim();
  const safeToken =
    rawTokenCandidate && !/[^\x21-\x7E]/.test(rawTokenCandidate)
      ? rawTokenCandidate.slice(0, 128)
      : base.auth_token;
  const authTokenCustom = hasServerPassword
    ? true
    : typeof src.auth_token_custom === 'boolean'
      ? src.auth_token_custom
      : Boolean(base.auth_token_custom);
  return {
    host: str(src.host, base.host).trim() || base.host,
    port: Math.round(num(src.port, base.port, 1, 65535)),
    auth_enabled: bool(src.auth_enabled, base.auth_enabled),
    auth_token: safeToken || base.auth_token,
    auth_token_custom: authTokenCustom,
    allow_localhost_without_auth: bool(src.allow_localhost_without_auth, base.allow_localhost_without_auth),
    llm_idle_timeout_sec: num(src.llm_idle_timeout_sec, base.llm_idle_timeout_sec, -1, 86400),
    sd_unload_grace_sec: num(src.sd_unload_grace_sec, base.sd_unload_grace_sec, 0, 3600),
    ontologyAdviceEnabled: bool(src.ontologyAdviceEnabled, base.ontologyAdviceEnabled),
    comfyui_models_root: normPathStr(src.comfyui_models_root, base.comfyui_models_root),
    llm_dirs: pathArray(src.llm_dirs, base.llm_dirs),
    checkpoint_dirs: pathArray(src.checkpoint_dirs, base.checkpoint_dirs),
    diffusion_dirs: pathArray(src.diffusion_dirs, base.diffusion_dirs),
    lora_dirs: pathArray(src.lora_dirs, base.lora_dirs),
    vae_dirs: pathArray(src.vae_dirs, base.vae_dirs),
    text_encoder_dirs: pathArray(src.text_encoder_dirs, base.text_encoder_dirs),
    draft_mtp_dirs: pathArray(src.draft_mtp_dirs, base.draft_mtp_dirs),
    upscaler_dirs: pathArray(src.upscaler_dirs, base.upscaler_dirs ?? []),
    outputs_dir: normPathStr(src.outputs_dir, base.outputs_dir) || base.outputs_dir,
    runtime_dir: normPathStr(src.runtime_dir, base.runtime_dir) || base.runtime_dir,
    llm_engine: oneOf<LlmEngineKind>(src.llm_engine, ['auto', 'llama', 'bmoe'] as const, base.llm_engine ?? 'auto'),
    llama_binary_path: normPathStr(src.llama_binary_path, base.llama_binary_path),
    bmoe_binary_path: normPathStr(src.bmoe_binary_path, base.bmoe_binary_path ?? ''),
    sd_binary_path: normPathStr(src.sd_binary_path, base.sd_binary_path),
    sd_cli_binary_path: normPathStr(src.sd_cli_binary_path, base.sd_cli_binary_path ?? ''),
    llama_binary_prefix_args: strArray(src.llama_binary_prefix_args, base.llama_binary_prefix_args),
    bmoe_binary_prefix_args: strArray(src.bmoe_binary_prefix_args, base.bmoe_binary_prefix_args ?? []),
    sd_binary_prefix_args: strArray(src.sd_binary_prefix_args, base.sd_binary_prefix_args),
    sd_cli_binary_prefix_args: strArray(src.sd_cli_binary_prefix_args, base.sd_cli_binary_prefix_args ?? []),
    llm_load_timeout_sec: Math.round(num(src.llm_load_timeout_sec, base.llm_load_timeout_sec, 10, 7200)),
    sd_load_timeout_sec: Math.round(num(src.sd_load_timeout_sec, base.sd_load_timeout_sec, 10, 7200)),
    sd_attn_default_migrated: bool(src.sd_attn_default_migrated, Boolean(base.sd_attn_default_migrated)),
    sd_vae_gpu_default_migrated: bool(src.sd_vae_gpu_default_migrated, Boolean(base.sd_vae_gpu_default_migrated)),
    desktop: sanitizeDesktopSettings(src.desktop, base.desktop ?? defaultDesktopSettings()),
    mobileNode: sanitizeMobileNodeConfig(src.mobileNode, base.mobileNode ?? defaultMobileNodeConfig()),
    auxiliary: sanitizeAuxiliaryConfig(src.auxiliary, base.auxiliary ?? defaultAuxiliaryConfig()),
    audio: sanitizeAudioConfig(src.audio, base.audio ?? defaultAudioConfig()),
    embedding: sanitizeEmbeddingConfig(src.embedding, base.embedding ?? defaultEmbeddingConfig()),
    sync: sanitizeSyncConfig(src.sync, base.sync ?? defaultSyncConfig()),
  };
}

const TRANSIENT_FS_LOCK_CODES = new Set(['EBUSY', 'EPERM', 'EACCES', 'EAGAIN']);

function sleepSyncBrief(ms: number): void {
  try {
    Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, Math.max(1, ms));
  } catch {
    const end = Date.now() + Math.max(1, ms);
    while (Date.now() < end) {
      /* fallback busy wait */
    }
  }
}

function isTransientFsLockError(err: unknown): boolean {
  const code = (err as NodeJS.ErrnoException | null)?.code;
  return typeof code === 'string' && TRANSIENT_FS_LOCK_CODES.has(code);
}

function atomicWriteJson(file: string, data: unknown): void {
  mkdirSync(path.dirname(file), { recursive: true });
  const tmp = `${file}.${process.pid}.${Date.now()}.${randomBytes(4).toString('hex')}.tmp`;
  const serialized = JSON.stringify(data, null, 2);
  try {
    writeFileSync(tmp, serialized, 'utf8');
    let lastErr: unknown = null;
    for (let attempt = 0; attempt < 5; attempt += 1) {
      try {
        renameSync(tmp, file);
        return;
      } catch (err) {
        lastErr = err;
        if (!isTransientFsLockError(err) || attempt === 4) {
          throw err;
        }
        sleepSyncBrief(20 * (attempt + 1));
      }
    }
    if (lastErr) throw lastErr;
  } catch (err) {
    try {
      if (existsSync(tmp)) unlinkSync(tmp);
    } catch {
      /* ignore tmp cleanup error */
    }
    throw err;
  }
}

export function configFilePath(): string {
  return path.join(appRoot(), 'config.json');
}

export function presetsFilePath(): string {
  return path.join(appRoot(), 'presets.json');
}

function readRawJsonObject(file: string): Record<string, unknown> | null {
  if (!existsSync(file)) return null;
  for (let attempt = 0; attempt < 5; attempt += 1) {
    try {
      const parsed = JSON.parse(readFileSync(file, 'utf8')) as unknown;
      return isPlainObject(parsed) ? parsed : null;
    } catch (err) {
      if (attempt < 4 && (isTransientFsLockError(err) || err instanceof SyntaxError)) {
        sleepSyncBrief(20 * (attempt + 1));
        continue;
      }
      return null;
    }
  }
  return null;
}

export function configBackupFilePath(): string {
  return path.join(appRoot(), 'config.json.bak');
}

export function loadConfig(): ServerConfig {
  const base = defaultConfig();
  const file = configFilePath();
  const bakFile = configBackupFilePath();
  let filePresent = existsSync(file);
  if (!filePresent) {
    // Windows에서 atomic rename 직후 짧은 순간 existsSync가 false로 보일 수 있어 짧게 재확인합니다.
    sleepSyncBrief(25);
    filePresent = existsSync(file);
  }
  if (!filePresent) {
    const bakRaw = readRawJsonObject(bakFile);
    if (bakRaw && typeof bakRaw.auth_token === 'string' && bakRaw.auth_token.trim()) {
      const recovered = sanitizeConfig(bakRaw, base);
      atomicWriteJson(file, recovered);
      return recovered;
    }
    atomicWriteJson(file, base);
    return base;
  }
  const raw = readRawJsonObject(file);
  if (!raw) {
    const bakRaw = readRawJsonObject(bakFile);
    if (bakRaw && typeof bakRaw.auth_token === 'string' && bakRaw.auth_token.trim()) {
      const recovered = sanitizeConfig(bakRaw, base);
      try {
        atomicWriteJson(file, recovered);
      } catch {
        /* 일시 잠금 중 복구 쓰기 실패 시 메모리 상 복구 설정만 반환 */
      }
      return recovered;
    }
    // 기존 config.json이 존재하나 일시 잠금·손상으로 읽지 못한 경우 새 랜덤 토큰으로 덮어쓰지 않습니다.
    return base;
  }
  // 기존 사용자의 config.json 값(특히 사용자 지정 고정 비밀번호)은 재시작·업데이트 시 절대 랜덤 토큰으로 덮어쓰지 않습니다.
  return sanitizeConfig(raw, base);
}

export function saveConfig(
  cfg: ServerConfig,
  engineDefaults?: { llm_default?: LlmPreset; sd_default?: SdPreset }
): void {
  const file = configFilePath();
  const existing = readRawJsonObject(file) ?? {};
  const payload: Record<string, unknown> = {
    ...existing,
    ...cfg,
  };
  if (engineDefaults?.llm_default) payload.llm_default = engineDefaults.llm_default;
  if (engineDefaults?.sd_default) payload.sd_default = engineDefaults.sd_default;
  atomicWriteJson(file, payload);
  try {
    atomicWriteJson(configBackupFilePath(), payload);
  } catch {
    // 백업 기록 실패는 무시하고 주 config.json 저장을 유지합니다.
  }
}

export function loadDesktopSettings(): DesktopSettings {
  const cfg = loadConfig();
  return sanitizeDesktopSettings(cfg.desktop, defaultDesktopSettings());
}

export function saveDesktopSettings(patch: Partial<DesktopSettings>): DesktopSettings {
  const cfg = loadConfig();
  const current = sanitizeDesktopSettings(cfg.desktop, defaultDesktopSettings());
  const next = sanitizeDesktopSettings({ ...current, ...patch }, current);
  saveConfig({ ...cfg, desktop: next });
  return next;
}

export function readRawStoredSdDefault(): Record<string, unknown> | null {
  const pFile = presetsFilePath();
  const cFile = configFilePath();
  const cfgRaw = readRawJsonObject(cFile);
  const presetRaw = readRawJsonObject(pFile);
  const cfgSd = cfgRaw && isPlainObject(cfgRaw.sd_default) ? cfgRaw.sd_default : null;
  const presetSd = presetRaw && isPlainObject(presetRaw.sd_default) ? presetRaw.sd_default : null;
  if (cfgSd && presetSd) {
    let cfgMtime = 0;
    let presetMtime = 0;
    try {
      cfgMtime = statSync(cFile).mtimeMs;
      presetMtime = statSync(pFile).mtimeMs;
    } catch {
      /* fallback order */
    }
    return cfgMtime > presetMtime ? cfgSd : presetSd;
  }
  return cfgSd ?? presetSd ?? null;
}

export function migrateLegacySdAttentionDefault(
  cfg: ServerConfig,
  presets: PresetStore,
  rawSdDefault: Record<string, unknown> | null,
  gpuBackend: string
): { config: ServerConfig; presets: PresetStore; migrated: boolean; flagUpdated: boolean } {
  if (cfg.sd_attn_default_migrated) {
    return { config: cfg, presets, migrated: false, flagUpdated: false };
  }
  if (gpuBackend === 'cpu') {
    return { config: cfg, presets, migrated: false, flagUpdated: false };
  }
  const rawAttn =
    rawSdDefault && typeof rawSdDefault.attn_type === 'string'
      ? rawSdDefault.attn_type.trim()
      : '';
  const rawFlashMode =
    rawSdDefault && typeof rawSdDefault.flash_attn_mode === 'string'
      ? rawSdDefault.flash_attn_mode.trim()
      : '';
  const hasExplicitNonEmptyAttn = rawAttn.length > 0;
  const hasExplicitFlashMode = rawFlashMode.length > 0;
  const currentAttn = String(presets.sd_default?.attn_type ?? '').trim();

  if (
    (!hasExplicitNonEmptyAttn && !hasExplicitFlashMode) &&
    (rawSdDefault !== null || !currentAttn)
  ) {
    const legacyEmpty = rawSdDefault !== null && (rawAttn === '' || !('attn_type' in rawSdDefault));
    const currentNeedsUpgrade = !currentAttn || currentAttn === 'off' || presets.sd_default.flash_attn !== true;
    if (legacyEmpty && currentNeedsUpgrade) {
      return {
        config: { ...cfg, sd_attn_default_migrated: true },
        presets: {
          ...presets,
          sd_default: {
            ...presets.sd_default,
            attn_type: 'sage',
            flash_attn: true,
            flash_attn_mode: '',
          },
        },
        migrated: true,
        flagUpdated: true,
      };
    }
  }

  return {
    config: { ...cfg, sd_attn_default_migrated: true },
    presets,
    migrated: false,
    flagUpdated: true,
  };
}

/** 8GB 이상(vramTotalMb >= 6500) GPU에서 기존 저장 프리셋에 의도치 않게 남은 vae_on_cpu: true를 1회 보정합니다. */
export function migrateLegacySdVaeOnCpuDefault(
  cfg: ServerConfig,
  presets: PresetStore,
  gpu: Pick<GpuInfo, 'backend' | 'vramTotalMb'>
): { config: ServerConfig; presets: PresetStore; migrated: boolean; flagUpdated: boolean } {
  if (cfg.sd_vae_gpu_default_migrated) {
    return { config: cfg, presets, migrated: false, flagUpdated: false };
  }
  if (!gpu || gpu.backend === 'cpu' || (gpu.vramTotalMb || 0) < 6500) {
    return { config: cfg, presets, migrated: false, flagUpdated: false };
  }
  let changed = false;
  const nextDefault = presets.sd_default.vae_on_cpu
    ? ((changed = true), { ...presets.sd_default, vae_on_cpu: false })
    : presets.sd_default;
  const nextSdModels: Record<string, SdPreset> = { ...presets.sd };
  for (const [id, sdPreset] of Object.entries(presets.sd)) {
    if (sdPreset && sdPreset.vae_on_cpu) {
      nextSdModels[id] = { ...sdPreset, vae_on_cpu: false };
      changed = true;
    }
  }
  return {
    config: { ...cfg, sd_vae_gpu_default_migrated: true },
    presets: changed ? { ...presets, sd_default: nextDefault, sd: nextSdModels } : presets,
    migrated: changed,
    flagUpdated: true,
  };
}

export function loadPresets(): PresetStore {
  const pFile = presetsFilePath();
  const cFile = configFilePath();
  let store: PresetStore = {
    llm_default: defaultLlmPreset(),
    sd_default: defaultSdPreset(),
    llm: {},
    sd: {},
  };
  const cfgRaw = readRawJsonObject(cFile);
  const cfgHasEngine = Boolean(
    cfgRaw && (isPlainObject(cfgRaw.llm_default) || isPlainObject(cfgRaw.sd_default))
  );
  const presetRaw = readRawJsonObject(pFile);
  const cfgEnginePayload: Record<string, unknown> | null = cfgHasEngine && cfgRaw
    ? {
        ...(isPlainObject(cfgRaw.llm_default) ? { llm_default: cfgRaw.llm_default } : {}),
        ...(isPlainObject(cfgRaw.sd_default) ? { sd_default: cfgRaw.sd_default } : {}),
      }
    : null;

  if (cfgEnginePayload && presetRaw) {
    let cfgMtime = 0;
    let presetMtime = 0;
    try {
      cfgMtime = statSync(cFile).mtimeMs;
      presetMtime = statSync(pFile).mtimeMs;
    } catch {
      /* 기본 순서 사용 */
    }
    if (cfgMtime > presetMtime) {
      store = mergePresetPayload(store, presetRaw).store;
      store = mergePresetPayload(store, cfgEnginePayload).store;
    } else {
      store = mergePresetPayload(store, cfgEnginePayload).store;
      store = mergePresetPayload(store, presetRaw).store;
    }
    return store;
  }
  if (cfgEnginePayload) store = mergePresetPayload(store, cfgEnginePayload).store;
  if (presetRaw) store = mergePresetPayload(store, presetRaw).store;
  return store;
}

export function savePresets(store: PresetStore): void {
  atomicWriteJson(presetsFilePath(), store);
}

/** 요청 본문을 현재 프리셋에 안전하게 병합합니다. */
export function mergePresetPayload(
  current: PresetStore,
  payload: Record<string, unknown>
): { store: PresetStore } {
  const next: PresetStore = {
    llm_default: current.llm_default,
    sd_default: current.sd_default,
    llm: { ...current.llm },
    sd: { ...current.sd },
  };
  if (payload.llm_default && typeof payload.llm_default === 'object') {
    next.llm_default = sanitizeLlmPreset(payload.llm_default, current.llm_default);
  }
  if (payload.sd_default && typeof payload.sd_default === 'object') {
    next.sd_default = sanitizeSdPreset(payload.sd_default, current.sd_default);
  }
  if (payload.llm && typeof payload.llm === 'object') {
    for (const [id, value] of Object.entries(payload.llm as Record<string, unknown>)) {
      if (value === null) {
        delete next.llm[id];
        continue;
      }
      next.llm[id] = sanitizeLlmPreset(value, next.llm[id] ?? next.llm_default);
    }
  }
  if (payload.sd && typeof payload.sd === 'object') {
    for (const [id, value] of Object.entries(payload.sd as Record<string, unknown>)) {
      if (value === null) {
        delete next.sd[id];
        continue;
      }
      next.sd[id] = sanitizeSdPreset(value, next.sd[id] ?? next.sd_default);
    }
  }
  return { store: next };
}

