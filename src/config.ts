import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { randomBytes } from 'node:crypto';
import path from 'node:path';
import {
  KV_CACHE_TYPES,
  type KvCacheType,
  type LlmPreset,
  type PresetStore,
  type SdLoraApplyMode,
  type SdPreset,
  type ServerConfig,
} from './types';

export function appRoot(): string {
  return path.resolve(process.env.RONA_PC_SERVER_HOME || process.cwd());
}

export function defaultLlmPreset(): LlmPreset {
  return {
    fit: 'on',
    fit_ctx: 4096,
    n_gpu_layers: 'auto',
    cpu_moe: false,
    n_cpu_moe: 0,
    override_tensor: [],
    kv_offload: true,
    load_mode: 'mmap',
    split_mode: 'layer',
    main_gpu: 0,
    flash_attn: 'auto',
    cache_type_k: 'f16',
    cache_type_v: 'f16',
    swa_full: false,
    ctx_size: 8192,
    batch_size: 2048,
    ubatch_size: 512,
    parallel: 1,
    threads: 0,
    threads_batch: 0,
    prio: 0,
    speculative_mode: 'none',
    draft_model_id: '',
    spec_draft_n_max: 16,
    spec_draft_p_min: 0.75,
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
    flash_attn: false,
    flash_attn_mode: '',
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
    conditioning_cache_size: 8,
    batched_cfg: 'off',
    threads: 0,
    extra_args: '',
  };
}

export function defaultConfig(): ServerConfig {
  const root = appRoot();
  return {
    host: '0.0.0.0',
    port: 8787,
    auth_enabled: true,
    auth_token: randomBytes(16).toString('hex'),
    allow_localhost_without_auth: true,
    llm_idle_timeout_sec: 300,
    sd_unload_grace_sec: 0,
    comfyui_models_root: '',
    llm_dirs: [],
    checkpoint_dirs: [],
    diffusion_dirs: [],
    lora_dirs: [],
    vae_dirs: [],
    text_encoder_dirs: [],
    draft_mtp_dirs: [],
    outputs_dir: path.join(root, 'outputs'),
    runtime_dir: path.join(root, 'runtime'),
    llama_binary_path: '',
    sd_binary_path: '',
    llama_binary_prefix_args: [],
    sd_binary_prefix_args: [],
    llm_load_timeout_sec: 600,
    sd_load_timeout_sec: 600,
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
    fit: oneOf(src.fit, ['on', 'off'] as const, base.fit),
    fit_ctx: Math.round(num(src.fit_ctx, base.fit_ctx, 256, 1048576)),
    n_gpu_layers,
    cpu_moe: bool(src.cpu_moe, base.cpu_moe),
    n_cpu_moe: Math.round(num(src.n_cpu_moe, base.n_cpu_moe, 0, 999)),
    override_tensor: strArray(src.override_tensor, base.override_tensor),
    kv_offload: bool(src.kv_offload, base.kv_offload),
    load_mode: oneOf(src.load_mode, ['mmap', 'no-mmap', 'mlock'] as const, base.load_mode),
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
    speculative_mode: oneOf(src.speculative_mode, ['none', 'draft-mtp', 'draft-model'] as const, base.speculative_mode),
    draft_model_id: str(src.draft_model_id, base.draft_model_id),
    spec_draft_n_max: Math.round(num(src.spec_draft_n_max, base.spec_draft_n_max, 1, 256)),
    spec_draft_p_min: num(src.spec_draft_p_min, base.spec_draft_p_min, 0, 1),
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

const SD_LORA_APPLY_MODES: readonly SdLoraApplyMode[] = ['auto', 'immediately', 'at_runtime', 'merge', 'forward'];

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
  return {
    flash_attn: sanitizeSdFlashAttn(src.flash_attn, base.flash_attn),
    flash_attn_mode: str(src.flash_attn_mode, base.flash_attn_mode ?? '').trim(),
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
    threads: Math.round(num(src.threads, base.threads, 0, 512)),
    extra_args: str(src.extra_args, base.extra_args),
  };
}

export function sanitizeConfig(input: unknown, base: ServerConfig): ServerConfig {
  const src = (input && typeof input === 'object' ? input : {}) as Record<string, unknown>;
  const token = str(src.auth_token, base.auth_token).trim();
  return {
    host: str(src.host, base.host).trim() || base.host,
    port: Math.round(num(src.port, base.port, 1, 65535)),
    auth_enabled: bool(src.auth_enabled, base.auth_enabled),
    auth_token: token || base.auth_token,
    allow_localhost_without_auth: bool(src.allow_localhost_without_auth, base.allow_localhost_without_auth),
    llm_idle_timeout_sec: num(src.llm_idle_timeout_sec, base.llm_idle_timeout_sec, -1, 86400),
    sd_unload_grace_sec: num(src.sd_unload_grace_sec, base.sd_unload_grace_sec, 0, 3600),
    comfyui_models_root: normPathStr(src.comfyui_models_root, base.comfyui_models_root),
    llm_dirs: pathArray(src.llm_dirs, base.llm_dirs),
    checkpoint_dirs: pathArray(src.checkpoint_dirs, base.checkpoint_dirs),
    diffusion_dirs: pathArray(src.diffusion_dirs, base.diffusion_dirs),
    lora_dirs: pathArray(src.lora_dirs, base.lora_dirs),
    vae_dirs: pathArray(src.vae_dirs, base.vae_dirs),
    text_encoder_dirs: pathArray(src.text_encoder_dirs, base.text_encoder_dirs),
    draft_mtp_dirs: pathArray(src.draft_mtp_dirs, base.draft_mtp_dirs),
    outputs_dir: normPathStr(src.outputs_dir, base.outputs_dir) || base.outputs_dir,
    runtime_dir: normPathStr(src.runtime_dir, base.runtime_dir) || base.runtime_dir,
    llama_binary_path: normPathStr(src.llama_binary_path, base.llama_binary_path),
    sd_binary_path: normPathStr(src.sd_binary_path, base.sd_binary_path),
    llama_binary_prefix_args: strArray(src.llama_binary_prefix_args, base.llama_binary_prefix_args),
    sd_binary_prefix_args: strArray(src.sd_binary_prefix_args, base.sd_binary_prefix_args),
    llm_load_timeout_sec: Math.round(num(src.llm_load_timeout_sec, base.llm_load_timeout_sec, 10, 7200)),
    sd_load_timeout_sec: Math.round(num(src.sd_load_timeout_sec, base.sd_load_timeout_sec, 10, 7200)),
  };
}

function atomicWriteJson(file: string, data: unknown): void {
  mkdirSync(path.dirname(file), { recursive: true });
  const tmp = `${file}.tmp`;
  writeFileSync(tmp, JSON.stringify(data, null, 2), 'utf8');
  renameSync(tmp, file);
}

export function configFilePath(): string {
  return path.join(appRoot(), 'config.json');
}

export function presetsFilePath(): string {
  return path.join(appRoot(), 'presets.json');
}

export function loadConfig(): ServerConfig {
  const base = defaultConfig();
  const file = configFilePath();
  if (!existsSync(file)) {
    atomicWriteJson(file, base);
    return base;
  }
  try {
    const raw = JSON.parse(readFileSync(file, 'utf8')) as unknown;
    const merged = sanitizeConfig(raw, base);
    atomicWriteJson(file, merged);
    return merged;
  } catch {
    return base;
  }
}

export function saveConfig(cfg: ServerConfig): void {
  atomicWriteJson(configFilePath(), cfg);
}

export function loadPresets(): PresetStore {
  const file = presetsFilePath();
  const store: PresetStore = {
    llm_default: defaultLlmPreset(),
    sd_default: defaultSdPreset(),
    llm: {},
    sd: {},
  };
  if (!existsSync(file)) return store;
  try {
    const raw = JSON.parse(readFileSync(file, 'utf8')) as Record<string, unknown>;
    return mergePresetPayload(store, raw).store;
  } catch {
    return store;
  }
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

