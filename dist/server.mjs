import { createRequire as __cr } from 'node:module'; const require = __cr(import.meta.url);

// src/app.ts
import { existsSync as existsSync16, mkdirSync as mkdirSync11 } from "node:fs";
import path16 from "node:path";
import { fileURLToPath } from "node:url";

// src/config.ts
import { existsSync, mkdirSync, readFileSync, renameSync, statSync, writeFileSync } from "node:fs";
import { randomBytes } from "node:crypto";
import path from "node:path";

// src/types.ts
var KV_CACHE_TYPES = [
  "f32",
  "f16",
  "bf16",
  "q8_0",
  "q4_0",
  "q4_1",
  "q5_0",
  "q5_1",
  "iq4_nl",
  "f8_e4m3"
];
var SYNC_NAMESPACES = [
  "characters",
  "chats",
  "ltm",
  "presets",
  "galleryMeta",
  "risuData",
  "secrets"
];
var SD_STAGE_LABELS = {
  queued: "\uB300\uAE30 \uC911",
  unloading_llm: "LLM \uC885\uB8CC \uC911",
  loading_sd: "\uC774\uBBF8\uC9C0 \uBAA8\uB378 \uB85C\uB4DC \uC911",
  conditioning: "\uD504\uB86C\uD504\uD2B8 \uC778\uCF54\uB529 \uC911",
  sampling: "\uC0D8\uD50C\uB9C1 \uC911",
  hires_fix: "Hires.fix",
  generating: "\uC0DD\uC131 \uC911",
  vae_decode: "VAE \uB514\uCF54\uB529 \uC911",
  cleanup: "\uBA54\uBAA8\uB9AC \uC815\uB9AC \uC911",
  done: "\uC644\uB8CC",
  error: "\uC624\uB958",
  cancelled: "\uCDE8\uC18C\uB428"
};
var VIDEO_STAGE_LABELS = {
  queued: "\uB300\uAE30 \uC911",
  unloading_engines: "\uAE30\uC874 \uC5D4\uC9C4 VRAM \uD574\uC81C \uC911",
  loading_video: "\uC601\uC0C1 \uBAA8\uB378 \uB85C\uB4DC \uC911",
  generating: "\uC601\uC0C1 \uD504\uB808\uC784 \uC0DD\uC131 \uC911",
  encoding: "\uC601\uC0C1 \uD30C\uC77C \uC800\uC7A5 \uC911",
  cleanup: "VRAM \uC815\uB9AC \uC911",
  done: "\uC644\uB8CC",
  error: "\uC624\uB958",
  cancelled: "\uCDE8\uC18C\uB428"
};

// src/config.ts
function appRoot() {
  return path.resolve(process.env.RONA_PC_SERVER_HOME || process.cwd());
}
function defaultLlmPreset() {
  return {
    llm_engine: "auto",
    bmoe_cache_mb: 0,
    bmoe_cache_ceil_mb: 0,
    bmoe_prefill_device: "auto",
    bmoe_auto_plan: true,
    bmoe_row_stream: false,
    bmoe_ctx_checkpoints: 16,
    fit: "on",
    fit_ctx: 4096,
    n_gpu_layers: "auto",
    cpu_moe: false,
    n_cpu_moe: 0,
    moe_cache_mb: 0,
    override_tensor: [],
    kv_offload: true,
    load_mode: "mmap",
    lazy_mode: "auto",
    split_mode: "layer",
    main_gpu: 0,
    flash_attn: "on",
    cache_type_k: "q8_0",
    cache_type_v: "q8_0",
    swa_full: false,
    ctx_size: 8192,
    batch_size: 2048,
    ubatch_size: 512,
    parallel: 1,
    threads: 0,
    threads_batch: 0,
    prio: 0,
    speculative_mode: "none",
    draft_model_id: "",
    spec_draft_n_max: 16,
    spec_draft_p_min: 0.75,
    specMtpEnabled: false,
    specMtpModelPath: "",
    specMtpDraftMax: 2,
    jinja: true,
    enable_thinking: "auto",
    temperature: 0.7,
    top_p: 0.95,
    top_k: 40,
    min_p: 0.05,
    repeat_penalty: 1,
    presence_penalty: 0,
    frequency_penalty: 0,
    seed: -1,
    max_tokens: -1,
    extra_args: ""
  };
}
function defaultSdPreset() {
  return {
    flash_attn: true,
    flash_attn_mode: "",
    attn_type: "sage",
    offload_to_cpu: false,
    clip_on_cpu: false,
    vae_on_cpu: false,
    vae_tiling: false,
    vae_tile_size: 512,
    vae_tile_overlap: 0.125,
    weight_type: "",
    lora_apply_mode: "auto",
    prediction: "",
    vae_format: "",
    rng: "",
    tensor_type_rules: "",
    conditioning_cache_size: 8,
    batched_cfg: "off",
    tae: "",
    tae_decode_mode: "preview_only",
    threads: 0,
    extra_args: ""
  };
}
function defaultDesktopSettings() {
  return {
    closeToTray: true,
    releaseWindowOnTrayMinimize: true,
    startMinimizedToTray: false,
    launchAtLogin: false,
    trayNoticeShown: false
  };
}
function sanitizeDesktopSettings(input, base = defaultDesktopSettings()) {
  const src = input && typeof input === "object" ? input : {};
  let windowBounds = base.windowBounds;
  if (src.windowBounds && typeof src.windowBounds === "object" && !Array.isArray(src.windowBounds)) {
    const wb = src.windowBounds;
    const width = Math.round(num(wb.width, base.windowBounds?.width ?? 1280, 960, 8192));
    const height = Math.round(num(wb.height, base.windowBounds?.height ?? 860, 680, 8192));
    const x = typeof wb.x === "number" && Number.isFinite(wb.x) ? Math.round(wb.x) : base.windowBounds?.x;
    const y = typeof wb.y === "number" && Number.isFinite(wb.y) ? Math.round(wb.y) : base.windowBounds?.y;
    windowBounds = {
      width,
      height,
      ...x !== void 0 ? { x } : {},
      ...y !== void 0 ? { y } : {},
      maximized: bool(wb.maximized, Boolean(base.windowBounds?.maximized))
    };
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
    ...windowBounds ? { windowBounds } : {}
  };
}
function defaultMobileNodeConfig() {
  return {
    enabled: false,
    baseUrl: "",
    token: "",
    label: "\uB0B4 \uBAA8\uBC14\uC77C \uAE30\uAE30",
    preferMobileAiCore: true
  };
}
function sanitizeMobileNodeConfig(input, base = defaultMobileNodeConfig()) {
  const src = input && typeof input === "object" ? input : {};
  return {
    enabled: bool(src.enabled, base.enabled),
    baseUrl: str(src.baseUrl, base.baseUrl).trim().replace(/\/+$/, ""),
    token: str(src.token, base.token).trim(),
    label: str(src.label, base.label).trim() || base.label,
    preferMobileAiCore: bool(src.preferMobileAiCore, base.preferMobileAiCore)
  };
}
function defaultAuxiliaryConfig() {
  return {
    mode: "local_cuda",
    modelId: ""
  };
}
function sanitizeAuxiliaryConfig(input, base = defaultAuxiliaryConfig()) {
  const src = input && typeof input === "object" ? input : {};
  return {
    mode: oneOf(src.mode, ["local_cuda", "mobile_node", "same_as_main"], base.mode),
    modelId: str(src.modelId, base.modelId).trim()
  };
}
var STT_PROVIDERS = [
  "qwen3_asr_local",
  "zipformer_ko_local",
  "whisper_local",
  "sensevoice_ko_local",
  "browser_fallback"
];
var TTS_PROVIDERS = [
  "qwen3_tts_clone",
  "zonos3_clone",
  "supertonic3_ko",
  "external_clone_api",
  "local_tts",
  "browser_fallback"
];
var ZONOS_BACKENDS = ["cpu", "vulkan", "cuda"];
var EXTERNAL_CLONE_API_FORMATS = [
  "openai_speech",
  "gpt_sovits_v2",
  "cosyvoice"
];
function defaultAudioConfig() {
  return {
    sttProvider: "qwen3_asr_local",
    whisperBinaryPath: "",
    whisperModelPath: "",
    ttsProvider: "qwen3_tts_clone",
    ttsBinaryPath: "",
    ttsVoice: "",
    sherpaBinaryDir: "",
    sttModelDir: "",
    sileroVadModelPath: "",
    zonosBinaryDir: "",
    zonosModelDir: "",
    zonosBackend: "cpu",
    zonosPort: 48731,
    supertonicModelDir: "",
    supertonicSpeakerId: 0,
    supertonicSteps: 6,
    externalCloneApiUrl: "",
    externalCloneApiFormat: "openai_speech",
    koreanTextNormalize: true,
    readNarration: false
  };
}
function migrateLegacyTtsProvider(provider) {
  if (provider === "zonos3_clone" || provider === "supertonic3_ko") {
    return "qwen3_tts_clone";
  }
  return provider;
}
function sanitizeAudioConfig(input, base = defaultAudioConfig()) {
  const src = input && typeof input === "object" ? input : {};
  const defaults = defaultAudioConfig();
  const baseTts = migrateLegacyTtsProvider(base.ttsProvider ?? defaults.ttsProvider);
  const resolvedTts = migrateLegacyTtsProvider(oneOf(src.ttsProvider, TTS_PROVIDERS, baseTts));
  return {
    sttProvider: oneOf(src.sttProvider, STT_PROVIDERS, base.sttProvider ?? defaults.sttProvider),
    whisperBinaryPath: normPathStr(src.whisperBinaryPath, base.whisperBinaryPath ?? ""),
    whisperModelPath: normPathStr(src.whisperModelPath, base.whisperModelPath ?? ""),
    ttsProvider: resolvedTts,
    ttsBinaryPath: normPathStr(src.ttsBinaryPath, base.ttsBinaryPath ?? ""),
    ttsVoice: str(src.ttsVoice, base.ttsVoice ?? "").trim(),
    sherpaBinaryDir: normPathStr(src.sherpaBinaryDir, base.sherpaBinaryDir ?? defaults.sherpaBinaryDir),
    sttModelDir: normPathStr(src.sttModelDir, base.sttModelDir ?? defaults.sttModelDir),
    sileroVadModelPath: normPathStr(src.sileroVadModelPath, base.sileroVadModelPath ?? defaults.sileroVadModelPath),
    zonosBinaryDir: normPathStr(src.zonosBinaryDir, base.zonosBinaryDir ?? defaults.zonosBinaryDir),
    zonosModelDir: normPathStr(src.zonosModelDir, base.zonosModelDir ?? defaults.zonosModelDir),
    zonosBackend: oneOf(src.zonosBackend, ZONOS_BACKENDS, base.zonosBackend ?? defaults.zonosBackend),
    zonosPort: Math.round(num(src.zonosPort, base.zonosPort ?? defaults.zonosPort, 1024, 65535)),
    supertonicModelDir: normPathStr(src.supertonicModelDir, base.supertonicModelDir ?? defaults.supertonicModelDir),
    supertonicSpeakerId: Math.round(
      num(src.supertonicSpeakerId, base.supertonicSpeakerId ?? defaults.supertonicSpeakerId, 0, 9)
    ),
    supertonicSteps: Math.round(
      num(src.supertonicSteps, base.supertonicSteps ?? defaults.supertonicSteps, 4, 12)
    ),
    externalCloneApiUrl: str(src.externalCloneApiUrl, base.externalCloneApiUrl ?? defaults.externalCloneApiUrl).trim().replace(/\/+$/, ""),
    externalCloneApiFormat: oneOf(
      src.externalCloneApiFormat,
      EXTERNAL_CLONE_API_FORMATS,
      base.externalCloneApiFormat ?? defaults.externalCloneApiFormat
    ),
    koreanTextNormalize: bool(src.koreanTextNormalize, base.koreanTextNormalize ?? defaults.koreanTextNormalize),
    readNarration: bool(src.readNarration, base.readNarration ?? defaults.readNarration)
  };
}
var EMBEDDING_POOLINGS = ["cls", "mean", "last"];
function defaultEmbeddingConfig() {
  return {
    enabled: true,
    modelPath: "",
    pooling: "cls",
    port: 48732,
    threads: 4,
    contextSize: 2048,
    ubatchSize: 2048,
    idleUnloadSec: 600
  };
}
function sanitizeEmbeddingConfig(input, base = defaultEmbeddingConfig()) {
  const src = input && typeof input === "object" ? input : {};
  const defaults = defaultEmbeddingConfig();
  const contextSize = Math.round(num(src.contextSize, base.contextSize ?? defaults.contextSize, 512, 8192));
  const rawUbatch = Math.round(num(src.ubatchSize, base.ubatchSize ?? defaults.ubatchSize, 256, 8192));
  return {
    enabled: bool(src.enabled, base.enabled ?? defaults.enabled),
    modelPath: normPathStr(src.modelPath, base.modelPath ?? defaults.modelPath),
    pooling: oneOf(src.pooling, EMBEDDING_POOLINGS, base.pooling ?? defaults.pooling),
    port: Math.round(num(src.port, base.port ?? defaults.port, 1024, 65535)),
    threads: Math.round(num(src.threads, base.threads ?? defaults.threads, 1, 32)),
    contextSize,
    ubatchSize: Math.min(contextSize, Math.max(256, rawUbatch)),
    idleUnloadSec: Math.round(num(src.idleUnloadSec, base.idleUnloadSec ?? defaults.idleUnloadSec, 0, 86400))
  };
}
function defaultSyncConfig() {
  return {
    enabled: true,
    namespaces: [...SYNC_NAMESPACES],
    syncGalleryBlobs: true
  };
}
function sanitizeSyncConfig(input, base = defaultSyncConfig()) {
  const src = input && typeof input === "object" ? input : {};
  let namespaces = base.namespaces;
  if (Array.isArray(src.namespaces)) {
    const valid = src.namespaces.filter((v) => typeof v === "string" && SYNC_NAMESPACES.includes(v));
    namespaces = [...new Set(valid)];
  }
  return {
    enabled: bool(src.enabled, base.enabled),
    namespaces,
    syncGalleryBlobs: bool(src.syncGalleryBlobs, base.syncGalleryBlobs)
  };
}
function defaultConfig() {
  const root = appRoot();
  return {
    host: "0.0.0.0",
    port: 8787,
    auth_enabled: true,
    auth_token: randomBytes(16).toString("hex"),
    auth_token_custom: false,
    allow_localhost_without_auth: true,
    llm_idle_timeout_sec: 300,
    sd_unload_grace_sec: 0,
    ontologyAdviceEnabled: true,
    comfyui_models_root: "",
    llm_dirs: [],
    checkpoint_dirs: [],
    diffusion_dirs: [],
    lora_dirs: [],
    vae_dirs: [],
    text_encoder_dirs: [],
    draft_mtp_dirs: [],
    upscaler_dirs: [],
    outputs_dir: path.join(root, "outputs"),
    runtime_dir: path.join(root, "runtime"),
    llm_engine: "auto",
    llama_binary_path: "",
    bmoe_binary_path: "",
    sd_binary_path: "",
    sd_cli_binary_path: "",
    llama_binary_prefix_args: [],
    bmoe_binary_prefix_args: [],
    sd_binary_prefix_args: [],
    sd_cli_binary_prefix_args: [],
    llm_load_timeout_sec: 600,
    sd_load_timeout_sec: 600,
    sd_attn_default_migrated: false,
    desktop: defaultDesktopSettings(),
    mobileNode: defaultMobileNodeConfig(),
    auxiliary: defaultAuxiliaryConfig(),
    audio: defaultAudioConfig(),
    embedding: defaultEmbeddingConfig(),
    sync: defaultSyncConfig()
  };
}
function num(v, fallback, min, max) {
  const n = typeof v === "string" && v.trim() !== "" ? Number(v) : v;
  if (typeof n !== "number" || !Number.isFinite(n)) return fallback;
  let out = n;
  if (min !== void 0 && out < min) out = min;
  if (max !== void 0 && out > max) out = max;
  return out;
}
function bool(v, fallback) {
  if (typeof v === "boolean") return v;
  if (v === "true" || v === 1 || v === "1") return true;
  if (v === "false" || v === 0 || v === "0") return false;
  return fallback;
}
function str(v, fallback) {
  return typeof v === "string" ? v : fallback;
}
function normalizeFsPath(raw) {
  let s = raw.trim();
  if (s.startsWith('"') && s.endsWith('"') || s.startsWith("'") && s.endsWith("'")) {
    s = s.slice(1, -1).trim();
  }
  if (!s) return "";
  if (process.platform === "win32") {
    const isUnc = /^\\\\[^\\]/.test(s);
    const body = isUnc ? s.slice(2) : s;
    const collapsed = body.replace(/[\\/]+/g, "\\");
    s = path.normalize(isUnc ? `\\\\${collapsed}` : collapsed);
    if (s.length > 3 && /[\\/]$/.test(s) && !/^\\\\[^\\]+\\[^\\]+\\?$/.test(s)) {
      s = s.replace(/[\\/]+$/, "");
    }
    return s;
  }
  s = path.normalize(s);
  if (s.length > 1 && s.endsWith("/")) s = s.replace(/\/+$/, "");
  return s;
}
function normPathStr(v, fallback) {
  return normalizeFsPath(str(v, fallback));
}
function pathArray(v, fallback) {
  const seen = /* @__PURE__ */ new Set();
  const out = [];
  for (const item of strArray(v, fallback)) {
    const n = normalizeFsPath(item);
    if (!n) continue;
    const key = process.platform === "win32" ? n.toLowerCase() : n;
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(n);
  }
  return out;
}
function oneOf(v, allowed, fallback) {
  return typeof v === "string" && allowed.includes(v) ? v : fallback;
}
function strArray(v, fallback) {
  if (!Array.isArray(v)) {
    if (typeof v === "string") {
      return v.split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
    }
    return fallback;
  }
  return v.filter((s) => typeof s === "string").map((s) => s.trim()).filter(Boolean);
}
function sanitizeLlmPreset(input, base = defaultLlmPreset()) {
  const src = input && typeof input === "object" ? input : {};
  const ngl = src.n_gpu_layers;
  let n_gpu_layers = base.n_gpu_layers;
  if (ngl === "auto" || ngl === "" || ngl === "AUTO") n_gpu_layers = "auto";
  else if (ngl !== void 0) n_gpu_layers = Math.round(num(ngl, typeof base.n_gpu_layers === "number" ? base.n_gpu_layers : 0, 0, 999));
  return {
    llm_engine: oneOf(src.llm_engine, ["auto", "llama", "bmoe"], base.llm_engine ?? "auto"),
    bmoe_cache_mb: Math.round(num(src.bmoe_cache_mb, base.bmoe_cache_mb ?? 0, 0, 524288)),
    bmoe_cache_ceil_mb: Math.round(num(src.bmoe_cache_ceil_mb, base.bmoe_cache_ceil_mb ?? 0, -1, 524288)),
    bmoe_prefill_device: oneOf(src.bmoe_prefill_device, ["auto", "cpu", "gpu"], base.bmoe_prefill_device ?? "auto"),
    bmoe_auto_plan: bool(src.bmoe_auto_plan, base.bmoe_auto_plan ?? true),
    bmoe_row_stream: bool(src.bmoe_row_stream, base.bmoe_row_stream ?? false),
    bmoe_ctx_checkpoints: Math.round(num(src.bmoe_ctx_checkpoints, base.bmoe_ctx_checkpoints ?? 16, 0, 64)),
    fit: oneOf(src.fit, ["on", "off"], base.fit),
    fit_ctx: Math.round(num(src.fit_ctx, base.fit_ctx, 256, 1048576)),
    n_gpu_layers,
    cpu_moe: bool(src.cpu_moe, base.cpu_moe),
    n_cpu_moe: Math.round(num(src.n_cpu_moe, base.n_cpu_moe, 0, 999)),
    moe_cache_mb: Math.round(num(src.moe_cache_mb, base.moe_cache_mb ?? 0, 0, 524288)),
    override_tensor: strArray(src.override_tensor, base.override_tensor),
    kv_offload: bool(src.kv_offload, base.kv_offload),
    load_mode: oneOf(src.load_mode, ["mmap", "no-mmap", "mlock"], base.load_mode),
    lazy_mode: oneOf(src.lazy_mode, ["auto", "on", "off"], base.lazy_mode ?? "auto"),
    split_mode: oneOf(src.split_mode, ["none", "layer", "row", "tensor"], base.split_mode),
    main_gpu: Math.round(num(src.main_gpu, base.main_gpu, 0, 63)),
    flash_attn: oneOf(src.flash_attn, ["auto", "on", "off"], base.flash_attn),
    cache_type_k: oneOf(src.cache_type_k, KV_CACHE_TYPES, base.cache_type_k),
    cache_type_v: oneOf(src.cache_type_v, KV_CACHE_TYPES, base.cache_type_v),
    swa_full: bool(src.swa_full, base.swa_full),
    ctx_size: Math.round(num(src.ctx_size, base.ctx_size, 256, 4194304)),
    batch_size: Math.round(num(src.batch_size, base.batch_size, 1, 65536)),
    ubatch_size: Math.round(num(src.ubatch_size, base.ubatch_size, 1, 65536)),
    parallel: Math.round(num(src.parallel, base.parallel, 1, 64)),
    threads: Math.round(num(src.threads, base.threads, 0, 512)),
    threads_batch: Math.round(num(src.threads_batch, base.threads_batch, 0, 512)),
    prio: Math.round(num(src.prio, base.prio, -1, 3)),
    speculative_mode: (() => {
      const explicitMode = src.speculative_mode === "none" || src.speculative_mode === "draft-mtp" || src.speculative_mode === "draft-model" ? src.speculative_mode : void 0;
      if (explicitMode !== void 0) return explicitMode;
      if (src.specMtpEnabled === true) return "draft-mtp";
      if (src.specMtpEnabled === false && base.speculative_mode === "draft-mtp") return "none";
      return base.speculative_mode;
    })(),
    draft_model_id: str(src.draft_model_id, base.draft_model_id),
    spec_draft_n_max: Math.round(num(src.spec_draft_n_max, base.spec_draft_n_max, 1, 256)),
    spec_draft_p_min: num(src.spec_draft_p_min, base.spec_draft_p_min, 0, 1),
    specMtpEnabled: (() => {
      if (typeof src.specMtpEnabled === "boolean") return src.specMtpEnabled;
      if (src.speculative_mode === "draft-mtp") return true;
      if (src.speculative_mode === "none" || src.speculative_mode === "draft-model") return false;
      return Boolean(base.specMtpEnabled ?? base.speculative_mode === "draft-mtp");
    })(),
    specMtpModelPath: str(src.specMtpModelPath, base.specMtpModelPath ?? ""),
    specMtpDraftMax: Math.round(num(src.specMtpDraftMax, base.specMtpDraftMax ?? 2, 1, 4)),
    jinja: bool(src.jinja, base.jinja),
    enable_thinking: oneOf(src.enable_thinking, ["auto", "on", "off"], base.enable_thinking),
    temperature: num(src.temperature, base.temperature, 0, 5),
    top_p: num(src.top_p, base.top_p, 0, 1),
    top_k: Math.round(num(src.top_k, base.top_k, 0, 1e5)),
    min_p: num(src.min_p, base.min_p, 0, 1),
    repeat_penalty: num(src.repeat_penalty, base.repeat_penalty, 0, 5),
    presence_penalty: num(src.presence_penalty, base.presence_penalty, -5, 5),
    frequency_penalty: num(src.frequency_penalty, base.frequency_penalty, -5, 5),
    seed: Math.round(num(src.seed, base.seed, -1, 4294967295)),
    max_tokens: Math.round(num(src.max_tokens, base.max_tokens, -1, 4194304)),
    extra_args: str(src.extra_args, base.extra_args)
  };
}
var SD_LORA_APPLY_MODES = ["auto", "immediately", "at_runtime", "merge", "forward"];
var SD_FLASH_ATTN_VALUES = /* @__PURE__ */ new Set([
  "on",
  "off",
  "auto",
  "flash",
  "sage",
  "sage1",
  "sage2",
  "sage2++",
  "sage3",
  "int8",
  "i8",
  "sol",
  "spark"
]);
var SD_FLASH_ATTN_MODULES = /* @__PURE__ */ new Set([
  "diffusion",
  "dit",
  "unet",
  "vae",
  "te",
  "clip",
  "text_encoder",
  "controlnet",
  "llm"
]);
var SD_PREDICTION_VALUES = /* @__PURE__ */ new Set([
  "",
  "default",
  "eps",
  "v",
  "edm_v",
  "flow",
  "sd3_flow",
  "flux2_flow",
  "flux_flow",
  "sefi_flow",
  "minit2i_flow",
  "sensenova_u1_flow",
  "flux3_flow",
  "h3_av_flow",
  "ming_image_flow"
]);
var SD_VAE_FORMAT_VALUES = /* @__PURE__ */ new Set(["", "default", "auto", "flux", "sd3", "flux2", "wan"]);
var SD_RNG_VALUES = /* @__PURE__ */ new Set(["", "default", "std_default", "cuda", "cpu"]);
function isValidSdFlashAttnExpr(raw) {
  const clean = raw.trim();
  if (!clean) return true;
  const parts = clean.split(",");
  for (const part of parts) {
    const token = part.trim().toLowerCase();
    if (!token) return false;
    if (token.includes("=")) {
      const [mod, val, ...rest] = token.split("=");
      if (rest.length > 0 || !mod || !val) return false;
      if (!SD_FLASH_ATTN_MODULES.has(mod.trim()) || !SD_FLASH_ATTN_VALUES.has(val.trim())) return false;
    } else if (!SD_FLASH_ATTN_VALUES.has(token)) {
      return false;
    }
  }
  return true;
}
function fail(field, message) {
  return { ok: false, field, message };
}
function isPlainObject(v) {
  return Boolean(v) && typeof v === "object" && !Array.isArray(v);
}
function checkBool(obj, key, label) {
  if (!(key in obj) || obj[key] === void 0) return { ok: true, value: void 0 };
  if (typeof obj[key] !== "boolean") return fail(key, `${label} \uAC12\uC740 \uCC38/\uAC70\uC9D3(boolean)\uC774\uC5B4\uC57C \uD569\uB2C8\uB2E4.`);
  return { ok: true, value: obj[key] };
}
function checkNumRange(obj, key, label, min, max, integer = false) {
  if (!(key in obj) || obj[key] === void 0) return { ok: true, value: void 0 };
  const raw = obj[key];
  if (typeof raw !== "number" || !Number.isFinite(raw)) {
    return fail(key, `${label} \uAC12\uC740 \uC22B\uC790\uC5EC\uC57C \uD569\uB2C8\uB2E4.`);
  }
  if (integer && !Number.isInteger(raw)) {
    return fail(key, `${label} \uAC12\uC740 \uC815\uC218\uC5EC\uC57C \uD569\uB2C8\uB2E4.`);
  }
  if (raw < min || raw > max) {
    return fail(key, `${label} \uAC12\uC740 ${min}~${max} \uBC94\uC704\uC5EC\uC57C \uD569\uB2C8\uB2E4.`);
  }
  return { ok: true, value: raw };
}
function checkEnum(obj, key, label, allowed, caseInsensitive = false) {
  if (!(key in obj) || obj[key] === void 0) return { ok: true, value: void 0 };
  const raw = obj[key];
  if (typeof raw !== "string") return fail(key, `${label} \uAC12\uC740 \uBB38\uC790\uC5F4\uC774\uC5B4\uC57C \uD569\uB2C8\uB2E4.`);
  const norm = caseInsensitive ? raw.trim().toLowerCase() : raw.trim();
  if (!allowed.includes(norm)) {
    return fail(key, `${label} \uAC12\uC740 ${allowed.join(", ")} \uC911 \uD558\uB098\uC5EC\uC57C \uD569\uB2C8\uB2E4.`);
  }
  return { ok: true, value: norm };
}
function checkString(obj, key, label, maxLen = 2048) {
  if (!(key in obj) || obj[key] === void 0) return { ok: true, value: void 0 };
  if (typeof obj[key] !== "string") return fail(key, `${label} \uAC12\uC740 \uBB38\uC790\uC5F4\uC774\uC5B4\uC57C \uD569\uB2C8\uB2E4.`);
  const s = obj[key];
  if (s.length > maxLen) return fail(key, `${label} \uAC12\uC774 \uB108\uBB34 \uAE41\uB2C8\uB2E4.`);
  return { ok: true, value: s };
}
function validateSdPresetPatch(input) {
  if (!isPlainObject(input)) return fail("sd", "\uC774\uBBF8\uC9C0 \uC5D4\uC9C4 \uC124\uC815 \uD615\uC2DD\uC774 \uC62C\uBC14\uB974\uC9C0 \uC54A\uC2B5\uB2C8\uB2E4.");
  const out = {};
  for (const [key, label] of [
    ["vae_tiling", "VAE \uD0C0\uC77C\uB9C1"],
    ["vae_on_cpu", "VAE CPU \uCC98\uB9AC"],
    ["clip_on_cpu", "\uD14D\uC2A4\uD2B8 \uC778\uCF54\uB354 CPU \uCC98\uB9AC"],
    ["offload_to_cpu", "\uAC00\uC911\uCE58 CPU \uC624\uD504\uB85C\uB4DC"]
  ]) {
    const r = checkBool(input, key, label);
    if (!r.ok) return r;
    if (r.value !== void 0) out[key] = r.value;
  }
  const tileSize = checkNumRange(input, "vae_tile_size", "VAE \uD0C0\uC77C \uD06C\uAE30", 0, 4096, true);
  if (!tileSize.ok) return tileSize;
  if (tileSize.value !== void 0) out.vae_tile_size = tileSize.value;
  const tileOverlap = checkNumRange(input, "vae_tile_overlap", "VAE \uD0C0\uC77C \uACB9\uCE68 \uBE44\uC728", 0, 0.99, false);
  if (!tileOverlap.ok) return tileOverlap;
  if (tileOverlap.value !== void 0) out.vae_tile_overlap = tileOverlap.value;
  const condCache = checkNumRange(input, "conditioning_cache_size", "\uCEE8\uB514\uC154\uB2DD \uCE90\uC2DC \uD06C\uAE30", 0, 128, true);
  if (!condCache.ok) return condCache;
  if (condCache.value !== void 0) out.conditioning_cache_size = condCache.value;
  const threads = checkNumRange(input, "threads", "\uC774\uBBF8\uC9C0 \uC5D4\uC9C4 CPU \uC2A4\uB808\uB4DC", 0, 512, true);
  if (!threads.ok) return threads;
  if (threads.value !== void 0) out.threads = threads.value;
  const loraMode = checkEnum(input, "lora_apply_mode", "LoRA \uC801\uC6A9 \uBC29\uC2DD", SD_LORA_APPLY_MODES, true);
  if (!loraMode.ok) return loraMode;
  if (loraMode.value !== void 0) out.lora_apply_mode = loraMode.value;
  const batchedCfg = checkEnum(input, "batched_cfg", "\uBC30\uCE58 CFG", ["on", "off"], true);
  if (!batchedCfg.ok) return batchedCfg;
  if (batchedCfg.value !== void 0) out.batched_cfg = batchedCfg.value;
  const taeMode = checkEnum(
    input,
    "tae_decode_mode",
    "TAE \uB514\uCF54\uB4DC \uBAA8\uB4DC",
    ["preview_only", "fast_decode"],
    true
  );
  if (!taeMode.ok) return taeMode;
  if (taeMode.value !== void 0) out.tae_decode_mode = taeMode.value;
  const taeRef = checkString(input, "tae", "TAE \uACBD\uB7C9 \uB514\uCF54\uB354", 512);
  if (!taeRef.ok) return taeRef;
  if (taeRef.value !== void 0) out.tae = taeRef.value.trim();
  if ("flash_attn" in input && input.flash_attn !== void 0) {
    const v = input.flash_attn;
    if (typeof v === "boolean") {
      out.flash_attn = v;
    } else if (typeof v === "string") {
      if (!isValidSdFlashAttnExpr(v)) {
        return fail("flash_attn", "Flash Attention \uC124\uC815 \uD615\uC2DD\uC774 \uC62C\uBC14\uB974\uC9C0 \uC54A\uC2B5\uB2C8\uB2E4.");
      }
      out.flash_attn = v.trim();
    } else {
      return fail("flash_attn", "Flash Attention \uAC12\uC740 \uCC38/\uAC70\uC9D3 \uB610\uB294 \uD5C8\uC6A9\uB41C \uBAA8\uB4DC \uBB38\uC790\uC5F4\uC774\uC5B4\uC57C \uD569\uB2C8\uB2E4.");
    }
  }
  if ("flash_attn_mode" in input && input.flash_attn_mode !== void 0) {
    if (typeof input.flash_attn_mode !== "string") {
      return fail("flash_attn_mode", "Flash Attention \uC138\uBD80 \uBAA8\uB4DC\uB294 \uBB38\uC790\uC5F4\uC774\uC5B4\uC57C \uD569\uB2C8\uB2E4.");
    }
    if (!isValidSdFlashAttnExpr(input.flash_attn_mode)) {
      return fail("flash_attn_mode", "Flash Attention \uC138\uBD80 \uBAA8\uB4DC \uAC12\uC774 \uC62C\uBC14\uB974\uC9C0 \uC54A\uC2B5\uB2C8\uB2E4.");
    }
    out.flash_attn_mode = input.flash_attn_mode.trim();
  }
  if ("attn_type" in input && input.attn_type !== void 0) {
    if (typeof input.attn_type !== "string") {
      return fail("attn_type", "\uC5B4\uD150\uC158 \uBC29\uC2DD \uAC12\uC740 \uBB38\uC790\uC5F4\uC774\uC5B4\uC57C \uD569\uB2C8\uB2E4.");
    }
    if (!isValidSdFlashAttnExpr(input.attn_type)) {
      return fail("attn_type", "\uC5B4\uD150\uC158 \uBC29\uC2DD \uC124\uC815 \uAC12\uC774 \uC62C\uBC14\uB974\uC9C0 \uC54A\uC2B5\uB2C8\uB2E4.");
    }
    out.attn_type = input.attn_type.trim();
  }
  for (const [key, label, maxLen] of [
    ["weight_type", "\uAC00\uC911\uCE58 \uC591\uC790\uD654 \uD615\uC2DD", 64],
    ["tensor_type_rules", "\uD150\uC11C\uBCC4 \uC591\uC790\uD654 \uADDC\uCE59", 512],
    ["extra_args", "\uC774\uBBF8\uC9C0 \uC5D4\uC9C4 \uCD94\uAC00 \uC635\uC158", 2048]
  ]) {
    const r = checkString(input, key, label, maxLen);
    if (!r.ok) return r;
    if (r.value !== void 0) out[key] = key === "extra_args" ? r.value : r.value.trim();
  }
  if ("prediction" in input && input.prediction !== void 0) {
    if (typeof input.prediction !== "string" || !SD_PREDICTION_VALUES.has(input.prediction.trim().toLowerCase())) {
      return fail("prediction", "\uC9C0\uC6D0\uD558\uC9C0 \uC54A\uB294 \uC608\uCE21 \uBC29\uC2DD \uAC12\uC785\uB2C8\uB2E4.");
    }
    out.prediction = input.prediction.trim().toLowerCase();
  }
  if ("vae_format" in input && input.vae_format !== void 0) {
    if (typeof input.vae_format !== "string" || !SD_VAE_FORMAT_VALUES.has(input.vae_format.trim().toLowerCase())) {
      return fail("vae_format", "\uC9C0\uC6D0\uD558\uC9C0 \uC54A\uB294 VAE \uD615\uC2DD \uAC12\uC785\uB2C8\uB2E4.");
    }
    out.vae_format = input.vae_format.trim().toLowerCase();
  }
  if ("rng" in input && input.rng !== void 0) {
    if (typeof input.rng !== "string" || !SD_RNG_VALUES.has(input.rng.trim().toLowerCase())) {
      return fail("rng", "\uC9C0\uC6D0\uD558\uC9C0 \uC54A\uB294 \uB09C\uC218 \uC0DD\uC131\uAE30 \uAC12\uC785\uB2C8\uB2E4.");
    }
    out.rng = input.rng.trim().toLowerCase();
  }
  return { ok: true, value: out };
}
function validateLlmPresetPatch(input) {
  if (!isPlainObject(input)) return fail("llm", "LLM \uC5D4\uC9C4 \uC124\uC815 \uD615\uC2DD\uC774 \uC62C\uBC14\uB974\uC9C0 \uC54A\uC2B5\uB2C8\uB2E4.");
  const out = {};
  for (const [key, label] of [
    ["cpu_moe", "MoE \uC804\uCCB4 CPU \uBC30\uCE58"],
    ["kv_offload", "KV \uCE90\uC2DC GPU \uBC30\uCE58"],
    ["swa_full", "\uC2AC\uB77C\uC774\uB529 \uC708\uB3C4\uC6B0 \uC804\uCCB4 \uD655\uC7A5"],
    ["jinja", "Jinja \uD15C\uD50C\uB9BF \uC0AC\uC6A9"]
  ]) {
    const r = checkBool(input, key, label);
    if (!r.ok) return r;
    if (r.value !== void 0) out[key] = r.value;
  }
  if ("n_gpu_layers" in input && input.n_gpu_layers !== void 0) {
    const v = input.n_gpu_layers;
    if (v === "auto" || v === "AUTO") {
      out.n_gpu_layers = "auto";
    } else if (typeof v === "number" && Number.isInteger(v) && v >= 0 && v <= 999) {
      out.n_gpu_layers = v;
    } else {
      return fail("n_gpu_layers", "GPU \uB808\uC774\uC5B4 \uC218\uB294 auto \uB610\uB294 0~999 \uBC94\uC704\uC758 \uC815\uC218\uC5EC\uC57C \uD569\uB2C8\uB2E4.");
    }
  }
  if ("override_tensor" in input && input.override_tensor !== void 0) {
    const v = input.override_tensor;
    if (!Array.isArray(v) || !v.every((item) => typeof item === "string")) {
      return fail("override_tensor", "\uD150\uC11C \uB2E8\uC704 \uBC30\uCE58 \uADDC\uCE59\uC740 \uBB38\uC790\uC5F4 \uBAA9\uB85D\uC774\uC5B4\uC57C \uD569\uB2C8\uB2E4.");
    }
    out.override_tensor = v.map((s) => s.trim()).filter(Boolean);
  }
  const llmEngine = checkEnum(input, "llm_engine", "LLM \uC5D4\uC9C4", ["auto", "llama", "bmoe"]);
  if (!llmEngine.ok) return llmEngine;
  if (llmEngine.value !== void 0) out.llm_engine = llmEngine.value;
  const bmoePrefill = checkEnum(input, "bmoe_prefill_device", "BigMoeOnEdge \uD504\uB9AC\uD544 \uC7A5\uCE58", ["auto", "cpu", "gpu"]);
  if (!bmoePrefill.ok) return bmoePrefill;
  if (bmoePrefill.value !== void 0) out.bmoe_prefill_device = bmoePrefill.value;
  const bmoeAutoPlan = checkBool(input, "bmoe_auto_plan", "BigMoeOnEdge \uC790\uB3D9 \uD50C\uB798\uB2DD");
  if (!bmoeAutoPlan.ok) return bmoeAutoPlan;
  if (bmoeAutoPlan.value !== void 0) out.bmoe_auto_plan = bmoeAutoPlan.value;
  const bmoeCacheMb = checkNumRange(input, "bmoe_cache_mb", "BigMoeOnEdge \uC804\uBB38\uAC00 \uCE90\uC2DC(MiB)", 0, 524288, true);
  if (!bmoeCacheMb.ok) return bmoeCacheMb;
  if (bmoeCacheMb.value !== void 0) out.bmoe_cache_mb = bmoeCacheMb.value;
  const bmoeCacheCeilMb = checkNumRange(input, "bmoe_cache_ceil_mb", "BigMoeOnEdge \uC790\uB3D9 \uCE90\uC2DC \uC0C1\uD55C(MiB)", -1, 524288, true);
  if (!bmoeCacheCeilMb.ok) return bmoeCacheCeilMb;
  if (bmoeCacheCeilMb.value !== void 0) out.bmoe_cache_ceil_mb = bmoeCacheCeilMb.value;
  const bmoeRowStream = checkBool(input, "bmoe_row_stream", "BigMoeOnEdge \uC784\uBCA0\uB529 SSD \uC9C1\uB3C5");
  if (!bmoeRowStream.ok) return bmoeRowStream;
  if (bmoeRowStream.value !== void 0) out.bmoe_row_stream = bmoeRowStream.value;
  const bmoeCtxCheckpoints = checkNumRange(input, "bmoe_ctx_checkpoints", "BigMoeOnEdge \uCEE8\uD14D\uC2A4\uD2B8 \uCCB4\uD06C\uD3EC\uC778\uD2B8", 0, 64, true);
  if (!bmoeCtxCheckpoints.ok) return bmoeCtxCheckpoints;
  if (bmoeCtxCheckpoints.value !== void 0) out.bmoe_ctx_checkpoints = bmoeCtxCheckpoints.value;
  const moeCacheMb = checkNumRange(input, "moe_cache_mb", "GPU \uC804\uBB38\uAC00 \uCE90\uC2DC(MiB)", 0, 524288, true);
  if (!moeCacheMb.ok) return moeCacheMb;
  if (moeCacheMb.value !== void 0) out.moe_cache_mb = moeCacheMb.value;
  const fit = checkEnum(input, "fit", "\uC790\uB3D9 \uBA54\uBAA8\uB9AC \uB9DE\uCDA4", ["on", "off"]);
  if (!fit.ok) return fit;
  if (fit.value !== void 0) out.fit = fit.value;
  const loadMode = checkEnum(input, "load_mode", "\uBAA8\uB378 \uB85C\uB529 \uBC29\uC2DD", ["mmap", "no-mmap", "mlock"]);
  if (!loadMode.ok) return loadMode;
  if (loadMode.value !== void 0) out.load_mode = loadMode.value;
  const lazyMode = checkEnum(input, "lazy_mode", "SSD \uC9C0\uC5F0 \uB85C\uB529", ["auto", "on", "off"]);
  if (!lazyMode.ok) return lazyMode;
  if (lazyMode.value !== void 0) out.lazy_mode = lazyMode.value;
  const splitMode = checkEnum(input, "split_mode", "\uBA40\uD2F0 GPU \uBD84\uD560", ["none", "layer", "row", "tensor"]);
  if (!splitMode.ok) return splitMode;
  if (splitMode.value !== void 0) out.split_mode = splitMode.value;
  const flashAttn = checkEnum(input, "flash_attn", "Flash Attention", ["auto", "on", "off"]);
  if (!flashAttn.ok) return flashAttn;
  if (flashAttn.value !== void 0) out.flash_attn = flashAttn.value;
  const cacheK = checkEnum(input, "cache_type_k", "K \uCE90\uC2DC \uC591\uC790\uD654", KV_CACHE_TYPES);
  if (!cacheK.ok) return cacheK;
  if (cacheK.value !== void 0) out.cache_type_k = cacheK.value;
  const cacheV = checkEnum(input, "cache_type_v", "V \uCE90\uC2DC \uC591\uC790\uD654", KV_CACHE_TYPES);
  if (!cacheV.ok) return cacheV;
  if (cacheV.value !== void 0) out.cache_type_v = cacheV.value;
  const specMode = checkEnum(input, "speculative_mode", "\uD22C\uAE30\uC801 \uB514\uCF54\uB529 \uBC29\uC2DD", ["none", "draft-mtp", "draft-model"]);
  if (!specMode.ok) return specMode;
  if (specMode.value !== void 0) out.speculative_mode = specMode.value;
  const thinking = checkEnum(input, "enable_thinking", "\uCD94\uB860 \uBAA8\uB4DC", ["auto", "on", "off"]);
  if (!thinking.ok) return thinking;
  if (thinking.value !== void 0) out.enable_thinking = thinking.value;
  const intFields = [
    ["fit_ctx", "\uCD5C\uC18C \uCEE8\uD14D\uC2A4\uD2B8 \uD558\uD55C", 256, 1048576],
    ["n_cpu_moe", "CPU MoE \uB808\uC774\uC5B4 \uC218", 0, 999],
    ["main_gpu", "\uC8FC GPU \uBC88\uD638", 0, 63],
    ["ctx_size", "\uCEE8\uD14D\uC2A4\uD2B8 \uAE38\uC774", 256, 4194304],
    ["batch_size", "\uBC30\uCE58 \uD06C\uAE30", 1, 65536],
    ["ubatch_size", "\uB9C8\uC774\uD06C\uB85C\uBC30\uCE58 \uD06C\uAE30", 1, 65536],
    ["parallel", "\uBCD1\uB82C \uC2AC\uB86F \uC218", 1, 64],
    ["threads", "CPU \uC2A4\uB808\uB4DC \uC218", 0, 512],
    ["threads_batch", "\uBC30\uCE58 \uC2A4\uB808\uB4DC \uC218", 0, 512],
    ["prio", "\uD504\uB85C\uC138\uC2A4 \uC6B0\uC120\uC21C\uC704", -1, 3],
    ["spec_draft_n_max", "\uCD5C\uB300 \uCD08\uC548 \uD1A0\uD070 \uC218", 1, 256],
    ["top_k", "\uC0C1\uC704 \uD6C4\uBCF4 \uAC1C\uC218", 0, 1e5],
    ["seed", "\uACE0\uC815 \uC2DC\uB4DC", -1, 4294967295],
    ["max_tokens", "\uCD5C\uB300 \uC751\uB2F5 \uD1A0\uD070 \uC218", -1, 4194304]
  ];
  for (const [key, label, min, max] of intFields) {
    const r = checkNumRange(input, key, label, min, max, true);
    if (!r.ok) return r;
    if (r.value !== void 0) out[key] = r.value;
  }
  const floatFields = [
    ["spec_draft_p_min", "\uCD5C\uC18C \uCC44\uD0DD \uD655\uB960", 0, 1],
    ["temperature", "\uCC3D\uC758\uC131 \uC628\uB3C4", 0, 5],
    ["top_p", "\uB204\uC801 \uD655\uB960 \uC784\uACC4\uAC12", 0, 1],
    ["min_p", "\uCD5C\uC18C \uD655\uB960 \uC784\uACC4\uAC12", 0, 1],
    ["repeat_penalty", "\uBC18\uBCF5 \uC5B5\uC81C", 0, 5],
    ["presence_penalty", "\uB4F1\uC7A5 \uBE48\uB3C4 \uC5B5\uC81C", -5, 5],
    ["frequency_penalty", "\uBE48\uB3C4 \uBE44\uB840 \uC5B5\uC81C", -5, 5]
  ];
  for (const [key, label, min, max] of floatFields) {
    const r = checkNumRange(input, key, label, min, max, false);
    if (!r.ok) return r;
    if (r.value !== void 0) out[key] = r.value;
  }
  const specMtpEnabled = checkBool(input, "specMtpEnabled", "MTP \uCD94\uCE21 \uB514\uCF54\uB529 \uC0AC\uC6A9");
  if (!specMtpEnabled.ok) return specMtpEnabled;
  if (specMtpEnabled.value !== void 0) out.specMtpEnabled = specMtpEnabled.value;
  const specMtpDraftMax = checkNumRange(input, "specMtpDraftMax", "MTP \uB4DC\uB798\uD504\uD2B8 \uD1A0\uD070 \uC218", 1, 4, true);
  if (!specMtpDraftMax.ok) return specMtpDraftMax;
  if (specMtpDraftMax.value !== void 0) out.specMtpDraftMax = specMtpDraftMax.value;
  const specMtpModelPath = checkString(input, "specMtpModelPath", "\uC678\uBD80 MTP \uBAA8\uB378 \uACBD\uB85C", 1024);
  if (!specMtpModelPath.ok) return specMtpModelPath;
  if (specMtpModelPath.value !== void 0) out.specMtpModelPath = specMtpModelPath.value;
  const draftId = checkString(input, "draft_model_id", "\uB4DC\uB798\uD504\uD2B8 \uBAA8\uB378", 512);
  if (!draftId.ok) return draftId;
  if (draftId.value !== void 0) out.draft_model_id = draftId.value;
  const extraArgs = checkString(input, "extra_args", "LLM \uCD94\uAC00 \uC635\uC158", 2048);
  if (!extraArgs.ok) return extraArgs;
  if (extraArgs.value !== void 0) out.extra_args = extraArgs.value;
  return { ok: true, value: out };
}
function validateServerEnginePatch(input) {
  if (!isPlainObject(input)) return fail("server", "\uC11C\uBC84 \uC5D4\uC9C4 \uC124\uC815 \uD615\uC2DD\uC774 \uC62C\uBC14\uB974\uC9C0 \uC54A\uC2B5\uB2C8\uB2E4.");
  const out = {};
  const idle = checkNumRange(input, "llm_idle_timeout_sec", "LLM \uC720\uD734 \uC790\uB3D9 \uC5B8\uB85C\uB4DC \uC2DC\uAC04", -1, 86400, false);
  if (!idle.ok) return idle;
  if (idle.value !== void 0) out.llm_idle_timeout_sec = idle.value;
  const grace = checkNumRange(input, "sd_unload_grace_sec", "\uC774\uBBF8\uC9C0 \uBAA8\uB378 \uC720\uC9C0 \uC2DC\uAC04", 0, 3600, false);
  if (!grace.ok) return grace;
  if (grace.value !== void 0) out.sd_unload_grace_sec = grace.value;
  const ontologyAdvice = checkBool(input, "ontologyAdviceEnabled", "\uAD8C\uC7A5 \uC124\uC815 \uC54C\uB9BC");
  if (!ontologyAdvice.ok) return ontologyAdvice;
  if (ontologyAdvice.value !== void 0) out.ontologyAdviceEnabled = ontologyAdvice.value;
  const llmEngine = checkEnum(input, "llm_engine", "PC LLM \uC5D4\uC9C4", ["auto", "llama", "bmoe"]);
  if (!llmEngine.ok) return llmEngine;
  if (llmEngine.value !== void 0) out.llm_engine = llmEngine.value;
  return { ok: true, value: out };
}
function sanitizeSdFlashAttn(v, fallback) {
  if (typeof v === "boolean") return v;
  if (v === 1 || v === "1" || v === "true") return true;
  if (v === 0 || v === "0" || v === "false") return false;
  if (typeof v === "string") {
    const clean = v.trim();
    if (clean) return clean;
  }
  return fallback;
}
function sanitizeSdPreset(input, base = defaultSdPreset()) {
  const src = input && typeof input === "object" ? input : {};
  const defaults = defaultSdPreset();
  const baseMode = base.lora_apply_mode ?? defaults.lora_apply_mode ?? "auto";
  const rawLoraMode = typeof src.lora_apply_mode === "string" ? src.lora_apply_mode.trim().toLowerCase() : src.lora_apply_mode;
  const lora_apply_mode = rawLoraMode === "" || rawLoraMode === "default" ? "auto" : oneOf(rawLoraMode, SD_LORA_APPLY_MODES, baseMode);
  const baseOverlap = base.vae_tile_overlap ?? defaults.vae_tile_overlap ?? 0.125;
  const baseCache = base.conditioning_cache_size ?? defaults.conditioning_cache_size ?? 8;
  const baseBatchedCfg = base.batched_cfg ?? defaults.batched_cfg ?? "off";
  const baseTaeMode = base.tae_decode_mode ?? defaults.tae_decode_mode ?? "preview_only";
  const rawAttnType = typeof src.attn_type === "string" ? src.attn_type.trim() : "";
  const hasExplicitAttnType = rawAttnType.length > 0;
  const explicitFlashAttnMode = typeof src.flash_attn_mode === "string" ? src.flash_attn_mode.trim() : "";
  const flashAttnTurnedOff = "flash_attn" in src && (src.flash_attn === false || src.flash_attn === 0 || src.flash_attn === "0" || typeof src.flash_attn === "string" && /^(?:false|off)$/i.test(src.flash_attn.trim())) || explicitFlashAttnMode.toLowerCase() === "off";
  const nextAttnType = hasExplicitAttnType ? rawAttnType : flashAttnTurnedOff ? "off" : explicitFlashAttnMode ? "" : (base.attn_type ?? defaults.attn_type ?? "sage").trim();
  return {
    flash_attn: sanitizeSdFlashAttn(src.flash_attn, base.flash_attn),
    flash_attn_mode: str(src.flash_attn_mode, base.flash_attn_mode ?? "").trim(),
    attn_type: nextAttnType,
    offload_to_cpu: bool(src.offload_to_cpu, base.offload_to_cpu),
    clip_on_cpu: bool(src.clip_on_cpu, base.clip_on_cpu),
    vae_on_cpu: bool(src.vae_on_cpu, base.vae_on_cpu),
    vae_tiling: bool(src.vae_tiling, base.vae_tiling),
    vae_tile_size: Math.round(num(src.vae_tile_size, base.vae_tile_size, 0, 4096)),
    vae_tile_overlap: num(src.vae_tile_overlap, baseOverlap, 0, 0.99),
    weight_type: str(src.weight_type, base.weight_type).trim(),
    lora_apply_mode,
    prediction: str(src.prediction, base.prediction ?? "").trim(),
    vae_format: str(src.vae_format, base.vae_format ?? "").trim(),
    rng: str(src.rng, base.rng ?? "").trim(),
    tensor_type_rules: str(src.tensor_type_rules, base.tensor_type_rules ?? "").trim(),
    conditioning_cache_size: Math.round(num(src.conditioning_cache_size, baseCache, 0, 128)),
    batched_cfg: oneOf(src.batched_cfg, ["on", "off"], baseBatchedCfg),
    tae: str(src.tae, base.tae ?? "").trim(),
    tae_decode_mode: oneOf(src.tae_decode_mode, ["preview_only", "fast_decode"], baseTaeMode),
    threads: Math.round(num(src.threads, base.threads, 0, 512)),
    extra_args: str(src.extra_args, base.extra_args)
  };
}
function validateServerPassword(raw) {
  if (typeof raw !== "string") {
    return { ok: false, error: "\uC11C\uBC84 \uBE44\uBC00\uBC88\uD638 \uD615\uC2DD\uC774 \uC62C\uBC14\uB974\uC9C0 \uC54A\uC2B5\uB2C8\uB2E4." };
  }
  const trimmed = raw.trim();
  if (trimmed.length < 4) {
    return { ok: false, error: "\uC11C\uBC84 \uBE44\uBC00\uBC88\uD638\uB294 4\uC790 \uC774\uC0C1 \uC785\uB825\uD574 \uC8FC\uC138\uC694." };
  }
  if (trimmed.length > 128) {
    return { ok: false, error: "\uC11C\uBC84 \uBE44\uBC00\uBC88\uD638\uB294 128\uC790 \uC774\uD558\uB85C \uC785\uB825\uD574 \uC8FC\uC138\uC694." };
  }
  if (/[^\x21-\x7E]/.test(trimmed)) {
    return {
      ok: false,
      error: "\uC11C\uBC84 \uBE44\uBC00\uBC88\uD638\uB294 \uACF5\uBC31\xB7\uC904\uBC14\uAFC8 \uC5C6\uB294 \uC601\uBB38, \uC22B\uC790, \uAE30\uD638\uB9CC \uC0AC\uC6A9\uD560 \uC218 \uC788\uC2B5\uB2C8\uB2E4."
    };
  }
  return { ok: true, value: trimmed };
}
function sanitizeConfig(input, base) {
  const src = input && typeof input === "object" ? input : {};
  const hasServerPassword = typeof src.server_password === "string" && src.server_password.trim().length > 0;
  const rawTokenCandidate = hasServerPassword ? String(src.server_password).trim() : str(src.auth_token, base.auth_token).trim();
  const safeToken = rawTokenCandidate && !/[^\x21-\x7E]/.test(rawTokenCandidate) ? rawTokenCandidate.slice(0, 128) : base.auth_token;
  const authTokenCustom = hasServerPassword ? true : typeof src.auth_token_custom === "boolean" ? src.auth_token_custom : Boolean(base.auth_token_custom);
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
    llm_engine: oneOf(src.llm_engine, ["auto", "llama", "bmoe"], base.llm_engine ?? "auto"),
    llama_binary_path: normPathStr(src.llama_binary_path, base.llama_binary_path),
    bmoe_binary_path: normPathStr(src.bmoe_binary_path, base.bmoe_binary_path ?? ""),
    sd_binary_path: normPathStr(src.sd_binary_path, base.sd_binary_path),
    sd_cli_binary_path: normPathStr(src.sd_cli_binary_path, base.sd_cli_binary_path ?? ""),
    llama_binary_prefix_args: strArray(src.llama_binary_prefix_args, base.llama_binary_prefix_args),
    bmoe_binary_prefix_args: strArray(src.bmoe_binary_prefix_args, base.bmoe_binary_prefix_args ?? []),
    sd_binary_prefix_args: strArray(src.sd_binary_prefix_args, base.sd_binary_prefix_args),
    sd_cli_binary_prefix_args: strArray(src.sd_cli_binary_prefix_args, base.sd_cli_binary_prefix_args ?? []),
    llm_load_timeout_sec: Math.round(num(src.llm_load_timeout_sec, base.llm_load_timeout_sec, 10, 7200)),
    sd_load_timeout_sec: Math.round(num(src.sd_load_timeout_sec, base.sd_load_timeout_sec, 10, 7200)),
    sd_attn_default_migrated: bool(src.sd_attn_default_migrated, Boolean(base.sd_attn_default_migrated)),
    desktop: sanitizeDesktopSettings(src.desktop, base.desktop ?? defaultDesktopSettings()),
    mobileNode: sanitizeMobileNodeConfig(src.mobileNode, base.mobileNode ?? defaultMobileNodeConfig()),
    auxiliary: sanitizeAuxiliaryConfig(src.auxiliary, base.auxiliary ?? defaultAuxiliaryConfig()),
    audio: sanitizeAudioConfig(src.audio, base.audio ?? defaultAudioConfig()),
    embedding: sanitizeEmbeddingConfig(src.embedding, base.embedding ?? defaultEmbeddingConfig()),
    sync: sanitizeSyncConfig(src.sync, base.sync ?? defaultSyncConfig())
  };
}
function atomicWriteJson(file, data) {
  mkdirSync(path.dirname(file), { recursive: true });
  const tmp = `${file}.tmp`;
  writeFileSync(tmp, JSON.stringify(data, null, 2), "utf8");
  renameSync(tmp, file);
}
function configFilePath() {
  return path.join(appRoot(), "config.json");
}
function presetsFilePath() {
  return path.join(appRoot(), "presets.json");
}
function readRawJsonObject(file) {
  if (!existsSync(file)) return null;
  try {
    const parsed = JSON.parse(readFileSync(file, "utf8"));
    return isPlainObject(parsed) ? parsed : null;
  } catch {
    return null;
  }
}
function configBackupFilePath() {
  return path.join(appRoot(), "config.json.bak");
}
function loadConfig() {
  const base = defaultConfig();
  const file = configFilePath();
  const bakFile = configBackupFilePath();
  if (!existsSync(file)) {
    const bakRaw = readRawJsonObject(bakFile);
    if (bakRaw && typeof bakRaw.auth_token === "string" && bakRaw.auth_token.trim()) {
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
    if (bakRaw && typeof bakRaw.auth_token === "string" && bakRaw.auth_token.trim()) {
      const recovered = sanitizeConfig(bakRaw, base);
      atomicWriteJson(file, recovered);
      return recovered;
    }
    return base;
  }
  return sanitizeConfig(raw, base);
}
function saveConfig(cfg, engineDefaults) {
  const file = configFilePath();
  const existing = readRawJsonObject(file) ?? {};
  const payload = {
    ...existing,
    ...cfg
  };
  if (engineDefaults?.llm_default) payload.llm_default = engineDefaults.llm_default;
  if (engineDefaults?.sd_default) payload.sd_default = engineDefaults.sd_default;
  atomicWriteJson(file, payload);
  try {
    atomicWriteJson(configBackupFilePath(), payload);
  } catch {
  }
}
function readRawStoredSdDefault() {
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
    }
    return cfgMtime > presetMtime ? cfgSd : presetSd;
  }
  return cfgSd ?? presetSd ?? null;
}
function migrateLegacySdAttentionDefault(cfg, presets, rawSdDefault, gpuBackend) {
  if (cfg.sd_attn_default_migrated) {
    return { config: cfg, presets, migrated: false, flagUpdated: false };
  }
  if (gpuBackend === "cpu") {
    return { config: cfg, presets, migrated: false, flagUpdated: false };
  }
  const rawAttn = rawSdDefault && typeof rawSdDefault.attn_type === "string" ? rawSdDefault.attn_type.trim() : "";
  const rawFlashMode = rawSdDefault && typeof rawSdDefault.flash_attn_mode === "string" ? rawSdDefault.flash_attn_mode.trim() : "";
  const hasExplicitNonEmptyAttn = rawAttn.length > 0;
  const hasExplicitFlashMode = rawFlashMode.length > 0;
  const currentAttn = String(presets.sd_default?.attn_type ?? "").trim();
  if (!hasExplicitNonEmptyAttn && !hasExplicitFlashMode && (rawSdDefault !== null || !currentAttn)) {
    const legacyEmpty = rawSdDefault !== null && (rawAttn === "" || !("attn_type" in rawSdDefault));
    const currentNeedsUpgrade = !currentAttn || currentAttn === "off" || presets.sd_default.flash_attn !== true;
    if (legacyEmpty && currentNeedsUpgrade) {
      return {
        config: { ...cfg, sd_attn_default_migrated: true },
        presets: {
          ...presets,
          sd_default: {
            ...presets.sd_default,
            attn_type: "sage",
            flash_attn: true,
            flash_attn_mode: ""
          }
        },
        migrated: true,
        flagUpdated: true
      };
    }
  }
  return {
    config: { ...cfg, sd_attn_default_migrated: true },
    presets,
    migrated: false,
    flagUpdated: true
  };
}
function loadPresets() {
  const pFile = presetsFilePath();
  const cFile = configFilePath();
  let store = {
    llm_default: defaultLlmPreset(),
    sd_default: defaultSdPreset(),
    llm: {},
    sd: {}
  };
  const cfgRaw = readRawJsonObject(cFile);
  const cfgHasEngine = Boolean(
    cfgRaw && (isPlainObject(cfgRaw.llm_default) || isPlainObject(cfgRaw.sd_default))
  );
  const presetRaw = readRawJsonObject(pFile);
  const cfgEnginePayload = cfgHasEngine && cfgRaw ? {
    ...isPlainObject(cfgRaw.llm_default) ? { llm_default: cfgRaw.llm_default } : {},
    ...isPlainObject(cfgRaw.sd_default) ? { sd_default: cfgRaw.sd_default } : {}
  } : null;
  if (cfgEnginePayload && presetRaw) {
    let cfgMtime = 0;
    let presetMtime = 0;
    try {
      cfgMtime = statSync(cFile).mtimeMs;
      presetMtime = statSync(pFile).mtimeMs;
    } catch {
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
function savePresets(store) {
  atomicWriteJson(presetsFilePath(), store);
}
function mergePresetPayload(current, payload) {
  const next = {
    llm_default: current.llm_default,
    sd_default: current.sd_default,
    llm: { ...current.llm },
    sd: { ...current.sd }
  };
  if (payload.llm_default && typeof payload.llm_default === "object") {
    next.llm_default = sanitizeLlmPreset(payload.llm_default, current.llm_default);
  }
  if (payload.sd_default && typeof payload.sd_default === "object") {
    next.sd_default = sanitizeSdPreset(payload.sd_default, current.sd_default);
  }
  if (payload.llm && typeof payload.llm === "object") {
    for (const [id, value] of Object.entries(payload.llm)) {
      if (value === null) {
        delete next.llm[id];
        continue;
      }
      next.llm[id] = sanitizeLlmPreset(value, next.llm[id] ?? next.llm_default);
    }
  }
  if (payload.sd && typeof payload.sd === "object") {
    for (const [id, value] of Object.entries(payload.sd)) {
      if (value === null) {
        delete next.sd[id];
        continue;
      }
      next.sd[id] = sanitizeSdPreset(value, next.sd[id] ?? next.sd_default);
    }
  }
  return { store: next };
}

// src/cudaRuntime.ts
import { createHash } from "node:crypto";
import { createReadStream, createWriteStream, existsSync as existsSync2, mkdirSync as mkdirSync2, readdirSync, readFileSync as readFileSync2, rmSync, statSync as statSync2, writeFileSync as writeFileSync2 } from "node:fs";
import { execFile } from "node:child_process";
import path2 from "node:path";
import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";
var IS_WIN = process.platform === "win32";
var CUDA_MAJOR = 12;
var CUDA_DLLS = [`cudart64_${CUDA_MAJOR}.dll`, `cublas64_${CUDA_MAJOR}.dll`, `cublasLt64_${CUDA_MAJOR}.dll`];
var MIN_RECOMMENDED_LLAMA_BUILD = 13701;
var TARGET_LLAMA_TAG = "b13733";
var BMOE_TARGET_VERSION = "v0.59.0";
var BMOE_RELEASE_REPOS = ["Helldez/BigMoeOnEdge", "Yun9409/BigMoeOnEdge"];
var BMOE_CUDA_PACK_MARKER_WIN = "ggml-cuda.dll";
var BMOE_CUDA_PACK_MARKER_LINUX = "libggml-cuda.so";
function parseLlamaBuildNumber(tag) {
  const m = String(tag || "").trim().match(/^b(\d+)$/i);
  return m ? Number.parseInt(m[1], 10) : 0;
}
function dirHasAll(dir, names) {
  return names.every((n) => existsSync2(path2.join(dir, n)));
}
function listSystemCudaDirs(env) {
  const out = [];
  const push = (dir, version = "") => {
    if (!dir) return;
    if (!out.some((o) => o.dir.toLowerCase() === dir.toLowerCase())) out.push({ dir, version });
  };
  const versionOf = (p) => {
    const m = p.match(/v?(\d+\.\d+)/i);
    return m ? m[1] : "";
  };
  for (const [k, v] of Object.entries(env)) {
    if (/^CUDA_PATH_V12_\d+$/i.test(k) && v) push(path2.join(v, "bin"), versionOf(v));
  }
  if (env.CUDA_PATH) push(path2.join(env.CUDA_PATH, "bin"), versionOf(env.CUDA_PATH));
  if (IS_WIN) {
    const pf = env["ProgramFiles"] || "C:\\Program Files";
    const base = path2.join(pf, "NVIDIA GPU Computing Toolkit", "CUDA");
    try {
      for (const name of readdirSync(base)) {
        if (/^v12\.\d+$/i.test(name)) push(path2.join(base, name, "bin"), versionOf(name));
      }
    } catch {
    }
  } else {
    try {
      for (const name of readdirSync("/usr/local")) {
        if (/^cuda-12\.\d+$/i.test(name)) push(path2.join("/usr/local", name, "lib64"), versionOf(name));
      }
    } catch {
    }
    push("/usr/local/cuda/lib64");
  }
  for (const entry of String(env.PATH || env.Path || "").split(path2.delimiter)) {
    if (entry) push(entry);
  }
  return out;
}
function probeCuda(runtimeDir, env = process.env) {
  const notes = [];
  if (!IS_WIN) {
    const bundledLinux = path2.join(runtimeDir, "cuda");
    return existsSync2(bundledLinux) ? { source: "bundled", path: bundledLinux, version: "", dlls: [], notes } : { source: "none", path: "", version: "", dlls: [], notes };
  }
  for (const cand of listSystemCudaDirs(env)) {
    if (existsSync2(cand.dir) && dirHasAll(cand.dir, CUDA_DLLS)) {
      return { source: "system", path: cand.dir, version: cand.version || `${CUDA_MAJOR}.x`, dlls: CUDA_DLLS, notes };
    }
  }
  const bundleDirs = [path2.join(runtimeDir, "cuda"), path2.join(runtimeDir, "llama"), path2.join(runtimeDir, "sd")];
  for (const dir of bundleDirs) {
    if (existsSync2(dir) && dirHasAll(dir, CUDA_DLLS)) {
      return { source: "bundled", path: dir, version: `${CUDA_MAJOR}.x`, dlls: CUDA_DLLS, notes };
    }
    const nested = findDirContaining(dir, CUDA_DLLS, 3);
    if (nested) return { source: "bundled", path: nested, version: `${CUDA_MAJOR}.x`, dlls: CUDA_DLLS, notes };
  }
  notes.push("\uD638\uD658 CUDA \uB7F0\uD0C0\uC784\uC744 \uCC3E\uC9C0 \uBABB\uD588\uC2B5\uB2C8\uB2E4. [\uB7F0\uD0C0\uC784 \uC900\uBE44]\uB97C \uC2E4\uD589\uD574 \uC8FC\uC138\uC694.");
  return { source: "none", path: "", version: "", dlls: [], notes };
}
function findDirContaining(root, names, depth) {
  if (!existsSync2(root)) return null;
  if (dirHasAll(root, names)) return root;
  if (depth <= 0) return null;
  let entries;
  try {
    entries = readdirSync(root, { withFileTypes: true });
  } catch {
    return null;
  }
  for (const e of entries) {
    if (e.isDirectory()) {
      const hit = findDirContaining(path2.join(root, e.name), names, depth - 1);
      if (hit) return hit;
    }
  }
  return null;
}
function findBinary(root, baseName, depth = 3) {
  const exe = IS_WIN ? `${baseName}.exe` : baseName;
  const walk = (dir, d) => {
    if (!existsSync2(dir)) return "";
    const direct = path2.join(dir, exe);
    if (existsSync2(direct)) return direct;
    if (d <= 0) return "";
    let entries;
    try {
      entries = readdirSync(dir, { withFileTypes: true });
    } catch {
      return "";
    }
    for (const e of entries) {
      if (e.isDirectory()) {
        const hit = walk(path2.join(dir, e.name), d - 1);
        if (hit) return hit;
      }
    }
    return "";
  };
  return walk(root, depth);
}
function readManifest(runtimeDir) {
  try {
    return JSON.parse(readFileSync2(path2.join(runtimeDir, "manifest.json"), "utf8"));
  } catch {
    return null;
  }
}
function findSystemBmoeBinary(baseName, env) {
  const exe = IS_WIN ? `${baseName}.exe` : baseName;
  const dirs = [];
  if (IS_WIN) {
    const localAppData = env.LOCALAPPDATA || "";
    const userProfile = env.USERPROFILE || "";
    if (localAppData) {
      dirs.push(
        path2.join(localAppData, "BigMoeOnEdge"),
        path2.join(localAppData, "Programs", "BigMoeOnEdge"),
        path2.join(localAppData, "bmoe", "bin")
      );
    }
    if (userProfile) {
      dirs.push(path2.join(userProfile, ".local", "bin"));
    }
  } else {
    const home = env.HOME || "";
    if (home) dirs.push(path2.join(home, ".local", "bin"));
    dirs.push("/usr/local/bin");
  }
  const pathVal = String(env.PATH || env.Path || "");
  for (const entry of pathVal.split(path2.delimiter)) {
    if (entry) dirs.push(entry);
  }
  for (const dir of dirs) {
    const candidate = path2.join(dir, exe);
    if (existsSync2(candidate)) return candidate;
  }
  return "";
}
function bmoeDataDirFor(runtimeDir) {
  return path2.join(runtimeDir, "bmoe-data");
}
function clearBmoePlanCache(runtimeDir) {
  const dataDir = bmoeDataDirFor(runtimeDir);
  const clearedPaths = [];
  if (!existsSync2(dataDir)) {
    mkdirSync2(dataDir, { recursive: true });
    return { clearedPaths, dataDir };
  }
  const fixedTargets = [
    "runs.json",
    "calibration.json",
    "plan.json",
    "plans.json",
    "bench.json",
    "records",
    "plans",
    "model_records",
    "measurements",
    "cache"
  ];
  for (const rel of fixedTargets) {
    const full = path2.join(dataDir, rel);
    if (existsSync2(full)) {
      rmSync(full, { recursive: true, force: true });
      clearedPaths.push(rel);
    }
  }
  try {
    for (const ent of readdirSync(dataDir, { withFileTypes: true })) {
      if (/(?:^plan|plan\.json$|\.plan\.json$|calibration.*\.json$|bench.*\.json$)/i.test(ent.name)) {
        const full = path2.join(dataDir, ent.name);
        if (existsSync2(full)) {
          rmSync(full, { recursive: true, force: true });
          if (!clearedPaths.includes(ent.name)) clearedPaths.push(ent.name);
        }
      }
    }
  } catch {
  }
  mkdirSync2(dataDir, { recursive: true });
  return { clearedPaths, dataDir };
}
function hasBmoeCudaPack(bmoeServerPath, runtimeDir) {
  const marker = IS_WIN ? BMOE_CUDA_PACK_MARKER_WIN : BMOE_CUDA_PACK_MARKER_LINUX;
  const dirs = [];
  if (bmoeServerPath) dirs.push(path2.dirname(bmoeServerPath));
  dirs.push(
    path2.join(runtimeDir, "bmoe"),
    path2.join(bmoeDataDirFor(runtimeDir), "backends", "cuda")
  );
  for (const dir of dirs) {
    if (dir && existsSync2(path2.join(dir, marker))) return true;
  }
  if (bmoeServerPath && findDirContaining(path2.dirname(bmoeServerPath), [marker], 2)) {
    return true;
  }
  return false;
}
function probeRuntime(runtimeDir, backend, overrides = {}, env = process.env) {
  const cuda = backend === "cuda" ? probeCuda(runtimeDir, env) : { source: "none", path: "", version: "", dlls: [], notes: [] };
  const llamaServerPath = overrides.llama && existsSync2(overrides.llama) ? overrides.llama : findBinary(path2.join(runtimeDir, "llama"), "llama-server");
  const altEnginesBmoeDir = path2.join(path2.dirname(runtimeDir), "engines", "bmoe");
  const bmoeServerPath = overrides.bmoe && existsSync2(overrides.bmoe) ? overrides.bmoe : findBinary(path2.join(runtimeDir, "bmoe"), "bmoe-server", 4) || findBinary(altEnginesBmoeDir, "bmoe-server", 4) || findSystemBmoeBinary("bmoe-server", env);
  const bmoeCliPath = findBinary(path2.join(runtimeDir, "bmoe"), "bmoe-cli", 4) || findBinary(altEnginesBmoeDir, "bmoe-cli", 4) || findSystemBmoeBinary("bmoe-cli", env);
  const bmoeCudaPackReady = Boolean(bmoeServerPath && hasBmoeCudaPack(bmoeServerPath, runtimeDir));
  const sdServerPath = overrides.sd && existsSync2(overrides.sd) ? overrides.sd : findBinary(path2.join(runtimeDir, "sd"), "sd-server");
  const sdSiblingDir = sdServerPath ? path2.dirname(sdServerPath) : "";
  const sdCliPath = overrides.sdCli && existsSync2(overrides.sdCli) ? overrides.sdCli : (sdSiblingDir ? findBinary(sdSiblingDir, "sd-cli", 1) || findBinary(sdSiblingDir, "sd", 1) : "") || findBinary(path2.join(runtimeDir, "sd"), "sd-cli") || findBinary(path2.join(runtimeDir, "sd"), "sd");
  const manifest = readManifest(runtimeDir);
  const bmoeVersion = manifest?.bmoe?.tag || "";
  const notes = [...cuda.notes];
  if (!llamaServerPath) notes.push("llama-server \uC2E4\uD589 \uD30C\uC77C\uC774 \uC5C6\uC2B5\uB2C8\uB2E4.");
  if (!sdServerPath) notes.push("sd-server \uC2E4\uD589 \uD30C\uC77C\uC774 \uC5C6\uC2B5\uB2C8\uB2E4.");
  if (backend === "cuda" && bmoeServerPath && !bmoeCudaPackReady) {
    notes.push("BigMoeOnEdge CUDA \uD329(ggml-cuda.dll)\uC774 \uAC10\uC9C0\uB418\uC9C0 \uC54A\uC558\uC2B5\uB2C8\uB2E4. [BigMoeOnEdge CUDA \uC124\uCE58]\uB85C CUDA \uD329\uC744 \uD568\uAED8 \uC124\uCE58\uD574 \uC8FC\uC138\uC694.");
  }
  const installedLlamaBuild = parseLlamaBuildNumber(manifest?.llama?.tag);
  if (installedLlamaBuild >= 1e3 && installedLlamaBuild < MIN_RECOMMENDED_LLAMA_BUILD) {
    notes.push(`\uC124\uCE58\uB41C llama-server(${manifest?.llama?.tag})\uAC00 \uC774\uC804 \uBE4C\uB4DC\uC785\uB2C8\uB2E4. \uB7F0\uD0C0\uC784 \uC900\uBE44\uB85C \uCD5C\uC2E0 \uBE4C\uB4DC(${TARGET_LLAMA_TAG} \uC774\uC0C1)\uB97C \uC801\uC6A9\uD574 \uC8FC\uC138\uC694.`);
  }
  return {
    backend,
    runtimeDir,
    cuda,
    llamaServerPath,
    bmoeServerPath,
    bmoeCliPath,
    bmoeCudaPackReady,
    bmoeVersion,
    sdServerPath,
    sdCliPath,
    manifest,
    notes
  };
}
function buildRuntimeEnv(base, info, binary) {
  const env = { ...base };
  const pathKey = IS_WIN ? Object.keys(env).find((k) => k.toLowerCase() === "path") || "Path" : "PATH";
  const extras = [];
  if (binary) extras.push(path2.dirname(binary));
  if (info.cuda.source !== "none" && info.cuda.path) extras.push(info.cuda.path);
  const current = env[pathKey] || "";
  env[pathKey] = [...extras, current].filter(Boolean).join(path2.delimiter);
  if (!IS_WIN && info.cuda.path) {
    env.LD_LIBRARY_PATH = [info.cuda.path, path2.dirname(binary), env.LD_LIBRARY_PATH || ""].filter(Boolean).join(":");
  }
  return env;
}
function pickBmoeAssets(releases, platform = process.platform, arch = process.arch, backend = "cpu") {
  let coreRe;
  let cudaRe = null;
  if (platform === "win32") {
    coreRe = arch === "arm64" ? /^bmoe-cli-v[\d.]+-windows-arm64\.zip$/i : /^bmoe-cli-v[\d.]+-windows-x86_64\.zip$/i;
    if (backend === "cuda" && arch !== "arm64") {
      cudaRe = /^bmoe-(?:pack-)?cuda-v[\d.]+-windows-x86_64\.zip$/i;
    }
  } else if (platform === "darwin") {
    coreRe = /^bmoe-cli-v[\d.]+-macos-arm64\.tar\.gz$/i;
  } else {
    coreRe = arch === "arm64" ? /^bmoe-cli-v[\d.]+-linux-aarch64\.tar\.gz$/i : /^bmoe-cli-v[\d.]+-linux-x86_64\.tar\.gz$/i;
    if (backend === "cuda" && arch !== "arm64") {
      cudaRe = /^bmoe-(?:pack-)?cuda-v[\d.]+-linux-x86_64\.tar\.gz$/i;
    }
  }
  for (const rel of releases) {
    if (rel.draft) continue;
    const assets = rel.assets || [];
    const core = assets.find((a) => coreRe.test(a.name));
    if (!core) continue;
    const picks = [{ repo: "bmoe", tag: rel.tag_name, asset: core, role: "core" }];
    if (cudaRe) {
      const cudaPack = assets.find((a) => cudaRe.test(a.name));
      if (cudaPack) {
        picks.push({ repo: "bmoe", tag: rel.tag_name, asset: cudaPack, role: "cuda_pack" });
      }
    }
    return picks;
  }
  return [];
}
function pickLlamaAssets(releases, backend, platform = process.platform) {
  const patterns = [];
  const extra = [];
  if (platform === "win32") {
    if (backend === "cuda") {
      patterns.push(/^llama-.*-bin-win-cuda-12\.\d+-x64\.zip$/);
      extra.push(/^cudart-llama-bin-win-cuda-12\.\d+-x64\.zip$/);
    } else if (backend === "cpu") {
      patterns.push(/^llama-.*-bin-win-cpu-x64\.zip$/);
    } else {
      patterns.push(/^llama-.*-bin-win-vulkan-x64\.zip$/);
    }
  } else {
    patterns.push(backend === "cpu" ? /^llama-.*-bin-ubuntu-x64\.(zip|tar\.gz)$/ : /^llama-.*-bin-ubuntu-vulkan-x64\.(zip|tar\.gz)$/);
  }
  for (const rel of releases) {
    if (rel.draft || !/^b\d+$/.test(rel.tag_name)) continue;
    const main2 = patterns.map((re) => rel.assets.find((a) => re.test(a.name)));
    const sup = extra.map((re) => rel.assets.find((a) => re.test(a.name)));
    if (main2.every(Boolean) && sup.every(Boolean)) {
      return [...main2, ...sup].map((asset) => ({ repo: "llama", tag: rel.tag_name, asset }));
    }
  }
  return [];
}
function pickSdAssets(releases, backend, platform = process.platform) {
  let re;
  if (platform === "win32") {
    re = backend === "cuda" ? /^sd-.*-bin-win-cuda12-x64\.zip$/ : backend === "cpu" ? /^sd-.*-bin-win-(avx2|noavx|avx512)-x64\.zip$/ : /^sd-.*-bin-win-vulkan-x64\.zip$/;
    if (backend === "cpu") re = /^sd-.*-bin-win-avx2-x64\.zip$/;
  } else {
    re = backend === "cpu" ? /^sd-.*-bin-Linux-Ubuntu-[\d.]+-x86_64\.zip$/ : /^sd-.*-bin-Linux-Ubuntu-[\d.]+-x86_64-vulkan\.zip$/;
  }
  for (const rel of releases) {
    if (rel.draft) continue;
    const asset = rel.assets.find((a) => re.test(a.name));
    if (asset) return [{ repo: "sd", tag: rel.tag_name, asset }];
  }
  return [];
}
var installState = { running: false, step: "", percent: 0, message: "", error: null, finishedAt: null };
async function ghJson(url) {
  const res = await fetch(url, { headers: { "User-Agent": "rona-pc-server", Accept: "application/vnd.github+json" } });
  if (!res.ok) throw new Error(`GitHub \uC751\uB2F5 \uC624\uB958 ${res.status}: ${url}`);
  return await res.json();
}
async function downloadVerified(asset, destFile, onProgress) {
  const res = await fetch(asset.browser_download_url, { headers: { "User-Agent": "rona-pc-server" }, redirect: "follow" });
  if (!res.ok || !res.body) throw new Error(`\uB0B4\uB824\uBC1B\uAE30 \uC2E4\uD328 ${res.status}: ${asset.name}`);
  const total = Number(res.headers.get("content-length") || asset.size || 0);
  let received = 0;
  const hash = createHash("sha256");
  const out = createWriteStream(destFile);
  const nodeStream = Readable.fromWeb(res.body);
  nodeStream.on("data", (chunk) => {
    received += chunk.length;
    hash.update(chunk);
    if (total > 0) onProgress(Math.min(100, Math.round(received / total * 100)));
  });
  await pipeline(nodeStream, out);
  const digest = hash.digest("hex");
  const expected = (asset.digest || "").replace(/^sha256:/i, "").toLowerCase();
  if (expected && expected !== digest) {
    rmSync(destFile, { force: true });
    throw new Error(`SHA256 \uAC80\uC99D \uC2E4\uD328: ${asset.name}`);
  }
  if (!expected) throw new Error(`SHA256 \uC815\uBCF4\uB97C \uD655\uC778\uD560 \uC218 \uC5C6\uC5B4 \uC124\uCE58\uB97C \uC911\uB2E8\uD569\uB2C8\uB2E4: ${asset.name}`);
  return digest;
}
function extractArchive(archive, dest) {
  mkdirSync2(dest, { recursive: true });
  return new Promise((resolve, reject) => {
    const isTar = /\.tar\.gz$/i.test(archive);
    const [cmd, args] = IS_WIN || isTar ? ["tar", ["-xf", archive, "-C", dest]] : ["unzip", ["-o", archive, "-d", dest]];
    execFile(cmd, args, { windowsHide: true, maxBuffer: 16 * 1024 * 1024 }, (err, _o, stderr) => {
      if (err) reject(new Error(`\uC555\uCD95 \uD574\uC81C \uC2E4\uD328: ${stderr || err.message}`));
      else resolve();
    });
  });
}
async function ensureRuntimeBinaries(runtimeDir, backend, opts = {}) {
  if (installState.running) throw new Error("\uC774\uBBF8 \uB7F0\uD0C0\uC784\uC744 \uC900\uBE44\uD558\uB294 \uC911\uC785\uB2C8\uB2E4.");
  Object.assign(installState, { running: true, step: "query", percent: 0, message: "\uB9B4\uB9AC\uC2A4 \uC815\uBCF4\uB97C \uD655\uC778\uD558\uB294 \uC911", error: null });
  try {
    mkdirSync2(runtimeDir, { recursive: true });
    const dl = path2.join(runtimeDir, "_downloads");
    mkdirSync2(dl, { recursive: true });
    const [llamaRels, sdRels] = await Promise.all([
      ghJson("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=12"),
      ghJson("https://api.github.com/repos/leejet/stable-diffusion.cpp/releases?per_page=12")
    ]);
    const llamaPicks = pickLlamaAssets(llamaRels, backend);
    const sdPicks = pickSdAssets(sdRels, backend);
    if (llamaPicks.length === 0) throw new Error("\uB0B4\uB824\uBC1B\uC744 \uC218 \uC788\uB294 llama-server \uBE4C\uB4DC\uB97C \uCC3E\uC9C0 \uBABB\uD588\uC2B5\uB2C8\uB2E4.");
    if (sdPicks.length === 0) throw new Error("\uB0B4\uB824\uBC1B\uC744 \uC218 \uC788\uB294 sd-server \uBE4C\uB4DC\uB97C \uCC3E\uC9C0 \uBABB\uD588\uC2B5\uB2C8\uB2E4.");
    const existing = readManifest(runtimeDir);
    const manifest = {
      createdAt: (/* @__PURE__ */ new Date()).toISOString(),
      backend,
      ...existing?.bmoe ? { bmoe: existing.bmoe } : {}
    };
    const jobs = [...llamaPicks, ...sdPicks];
    let idx = 0;
    for (const pick of jobs) {
      idx += 1;
      const isCudart = pick.asset.name.startsWith("cudart-");
      const targetDir = path2.join(runtimeDir, pick.repo === "sd" ? "sd" : isCudart ? "cuda" : "llama");
      const file = path2.join(dl, pick.asset.name);
      Object.assign(installState, { step: "download", message: `${pick.asset.name} \uB0B4\uB824\uBC1B\uB294 \uC911 (${idx}/${jobs.length})` });
      const digest = await downloadVerified(pick.asset, file, (pct) => {
        installState.percent = Math.round((idx - 1 + pct / 100) / jobs.length * 90);
      });
      Object.assign(installState, { step: "extract", message: `${pick.asset.name} \uC555\uCD95 \uD574\uC81C \uC911` });
      if (opts.force) rmSync(targetDir, { recursive: true, force: true });
      await extractArchive(file, targetDir);
      rmSync(file, { force: true });
      const rec = { name: pick.asset.name, sha256: digest, size: pick.asset.size };
      const key = pick.repo === "sd" ? "sd" : "llama";
      const slot = manifest[key] ||= { tag: pick.tag, assets: [] };
      slot.assets.push(rec);
    }
    writeFileSync2(path2.join(runtimeDir, "manifest.json"), JSON.stringify(manifest, null, 2), "utf8");
    rmSync(dl, { recursive: true, force: true });
    Object.assign(installState, { step: "done", percent: 100, message: "\uB7F0\uD0C0\uC784 \uC900\uBE44\uAC00 \uB05D\uB0AC\uC2B5\uB2C8\uB2E4.", finishedAt: Date.now() });
    return manifest;
  } catch (err) {
    installState.error = err instanceof Error ? err.message : String(err);
    installState.message = installState.error;
    throw err;
  } finally {
    installState.running = false;
  }
}
async function ensureBmoeRuntimeBinary(runtimeDir, backend, opts = {}) {
  if (installState.running) throw new Error("\uC774\uBBF8 \uB7F0\uD0C0\uC784\uC744 \uC900\uBE44\uD558\uB294 \uC911\uC785\uB2C8\uB2E4.");
  Object.assign(installState, { running: true, step: "query", percent: 0, message: "BigMoeOnEdge \uB9B4\uB9AC\uC2A4 \uD655\uC778 \uC911", error: null });
  try {
    mkdirSync2(runtimeDir, { recursive: true });
    const dl = path2.join(runtimeDir, "_downloads");
    mkdirSync2(dl, { recursive: true });
    let picks = [];
    let pickedRepo = "";
    for (const repo of BMOE_RELEASE_REPOS) {
      try {
        const rels = await ghJson(`https://api.github.com/repos/${repo}/releases?per_page=8`);
        const found = pickBmoeAssets(rels, process.platform, process.arch, backend);
        if (found.length > 0) {
          picks = found.map((p) => ({ ...p, sourceRepo: repo }));
          pickedRepo = repo;
          break;
        }
      } catch {
      }
    }
    if (picks.length === 0) {
      throw new Error(`BigMoeOnEdge (${BMOE_TARGET_VERSION}) \uB9B4\uB9AC\uC2A4 \uC790\uC0B0\uC744 \uCC3E\uC9C0 \uBABB\uD588\uC2B5\uB2C8\uB2E4.`);
    }
    const corePick = picks.find((p) => p.role !== "cuda_pack") ?? picks[0];
    const cudaPackPick = picks.find((p) => p.role === "cuda_pack") ?? null;
    if (picks.some((p) => !p.asset.digest)) {
      try {
        const feedUrl = `https://github.com/${pickedRepo}/releases/download/${corePick.tag}/feed.json`;
        const feedRes = await fetch(feedUrl, { headers: { "User-Agent": "rona-pc-server" }, redirect: "follow" });
        if (feedRes.ok) {
          const feed = await feedRes.json();
          const entries = [
            ...Object.values(feed.archives || {}),
            ...Array.isArray(feed.packs) ? feed.packs : Object.values(feed.packs || {})
          ];
          for (const pick of picks) {
            if (pick.asset.digest) continue;
            const hit = entries.find((e) => e?.url && e.url.endsWith(`/${pick.asset.name}`) && e.sha256);
            if (hit?.sha256) pick.asset = { ...pick.asset, digest: `sha256:${hit.sha256}` };
          }
        }
      } catch {
      }
    }
    const targetDir = path2.join(runtimeDir, "bmoe");
    const totalBytes = picks.reduce((sum, p) => sum + Math.max(1, p.asset.size || 1), 0);
    let completedBytes = 0;
    const installedAssets = [];
    const coreFile = path2.join(dl, corePick.asset.name);
    Object.assign(installState, {
      step: "download",
      message: `${corePick.asset.name} \uB0B4\uB824\uBC1B\uB294 \uC911 (1/${picks.length})`
    });
    const coreDigest = await downloadVerified(corePick.asset, coreFile, (pct) => {
      const done = completedBytes + Math.max(1, corePick.asset.size || 1) * pct / 100;
      installState.percent = Math.min(88, Math.round(done / totalBytes * 88));
    });
    completedBytes += Math.max(1, corePick.asset.size || 1);
    Object.assign(installState, { step: "extract", message: `${corePick.asset.name} \uC555\uCD95 \uD574\uC81C \uC911` });
    if (opts.force) rmSync(targetDir, { recursive: true, force: true });
    await extractArchive(coreFile, targetDir);
    rmSync(coreFile, { force: true });
    installedAssets.push({ name: corePick.asset.name, sha256: coreDigest, size: corePick.asset.size });
    const installedServerPath = findBinary(targetDir, "bmoe-server", 4);
    if (!installedServerPath) {
      throw new Error(`\uC555\uCD95 \uD574\uC81C \uD6C4 bmoe-server \uC2E4\uD589 \uD30C\uC77C\uC744 \uCC3E\uC9C0 \uBABB\uD588\uC2B5\uB2C8\uB2E4: ${targetDir}`);
    }
    const bmoeBinaryDir = path2.dirname(installedServerPath);
    let cudaPackInstalled = hasBmoeCudaPack(installedServerPath, runtimeDir);
    if (cudaPackPick) {
      const cudaFile = path2.join(dl, cudaPackPick.asset.name);
      Object.assign(installState, {
        step: "download",
        message: `${cudaPackPick.asset.name} (CUDA \uD329) \uB0B4\uB824\uBC1B\uB294 \uC911 (2/${picks.length})`
      });
      const cudaDigest = await downloadVerified(cudaPackPick.asset, cudaFile, (pct) => {
        const done = completedBytes + Math.max(1, cudaPackPick.asset.size || 1) * pct / 100;
        installState.percent = Math.min(92, Math.round(done / totalBytes * 88));
      });
      Object.assign(installState, { step: "extract", message: `${cudaPackPick.asset.name} \uC555\uCD95 \uD574\uC81C \uBC0F \uAC80\uC99D \uC911`, percent: 94 });
      await extractArchive(cudaFile, bmoeBinaryDir);
      rmSync(cudaFile, { force: true });
      installedAssets.push({ name: cudaPackPick.asset.name, sha256: cudaDigest, size: cudaPackPick.asset.size });
      cudaPackInstalled = hasBmoeCudaPack(installedServerPath, runtimeDir);
      if (!cudaPackInstalled) {
        const marker = IS_WIN ? BMOE_CUDA_PACK_MARKER_WIN : BMOE_CUDA_PACK_MARKER_LINUX;
        throw new Error(`CUDA \uD329 \uC555\uCD95 \uD574\uC81C \uD6C4 ${marker} \uAC80\uC99D\uC5D0 \uC2E4\uD328\uD588\uC2B5\uB2C8\uB2E4: ${bmoeBinaryDir}`);
      }
    }
    rmSync(dl, { recursive: true, force: true });
    const prev = readManifest(runtimeDir);
    const manifest = {
      createdAt: (/* @__PURE__ */ new Date()).toISOString(),
      backend: prev?.backend ?? backend,
      ...prev?.llama ? { llama: prev.llama } : {},
      ...prev?.sd ? { sd: prev.sd } : {},
      bmoe: {
        tag: corePick.tag,
        repo: pickedRepo,
        cudaPackInstalled,
        installDir: bmoeBinaryDir,
        assets: installedAssets
      }
    };
    writeFileSync2(path2.join(runtimeDir, "manifest.json"), JSON.stringify(manifest, null, 2), "utf8");
    Object.assign(installState, {
      step: "done",
      percent: 100,
      message: cudaPackInstalled ? `BigMoeOnEdge CUDA (${corePick.tag}) \uC124\uCE58\uAC00 \uB05D\uB0AC\uC2B5\uB2C8\uB2E4.` : `BigMoeOnEdge (${corePick.tag}) \uC124\uCE58\uAC00 \uB05D\uB0AC\uC2B5\uB2C8\uB2E4.`,
      finishedAt: Date.now()
    });
    return manifest;
  } catch (err) {
    installState.error = err instanceof Error ? err.message : String(err);
    installState.message = installState.error;
    throw err;
  } finally {
    installState.running = false;
  }
}
function runtimeDirSize(dir) {
  let total = 0;
  const walk = (d) => {
    let entries;
    try {
      entries = readdirSync(d, { withFileTypes: true });
    } catch {
      return;
    }
    for (const e of entries) {
      const p = path2.join(d, e.name);
      if (e.isDirectory()) walk(p);
      else {
        try {
          total += statSync2(p).size;
        } catch {
        }
      }
    }
  };
  walk(dir);
  return total;
}

// src/gpu.ts
import { execFile as execFile2 } from "node:child_process";
import os from "node:os";
function run(cmd, args, timeoutMs = 6e3) {
  return new Promise((resolve) => {
    try {
      execFile2(cmd, args, { timeout: timeoutMs, windowsHide: true, maxBuffer: 4 * 1024 * 1024 }, (err, stdout, stderr) => {
        resolve({ ok: !err, stdout: String(stdout || ""), stderr: String(stderr || "") });
      });
    } catch {
      resolve({ ok: false, stdout: "", stderr: "" });
    }
  });
}
function smFromCompute(cap) {
  const m = cap.trim().match(/^(\d+)\.(\d+)$/);
  return m ? `sm_${m[1]}${m[2]}` : "";
}
function parseNvidiaSmiCsv(text) {
  const line2 = text.split(/\r?\n/).map((l) => l.trim()).find(Boolean);
  if (!line2) return null;
  const parts = line2.split(",").map((p) => p.trim());
  if (parts.length < 4) return null;
  const [name, total, free, used, driver = "", cap = ""] = parts;
  const totalMb = Number(total);
  if (!name || !Number.isFinite(totalMb)) return null;
  return {
    backend: "cuda",
    deviceName: name,
    vramTotalMb: Math.round(totalMb),
    vramFreeMb: Math.round(Number(free) || 0),
    vramUsedMb: Math.round(Number(used) || 0),
    driverVersion: driver,
    computeCap: cap,
    smArch: smFromCompute(cap),
    detectedBy: "nvidia-smi"
  };
}
var NVIDIA_QUERY = "name,memory.total,memory.free,memory.used,driver_version,compute_cap";
async function detectGpu() {
  const nv = await run("nvidia-smi", [`--query-gpu=${NVIDIA_QUERY}`, "--format=csv,noheader,nounits"]);
  if (nv.ok) {
    const parsed = parseNvidiaSmiCsv(nv.stdout);
    if (parsed) return parsed;
  }
  const nv2 = await run("nvidia-smi", ["--query-gpu=name,memory.total,memory.free,memory.used,driver_version", "--format=csv,noheader,nounits"]);
  if (nv2.ok) {
    const parsed = parseNvidiaSmiCsv(nv2.stdout);
    if (parsed) return parsed;
  }
  const rocm = await run("rocm-smi", ["--showproductname", "--showmeminfo", "vram", "--json"]);
  if (rocm.ok && rocm.stdout.trim().startsWith("{")) {
    try {
      const json = JSON.parse(rocm.stdout);
      const card = Object.values(json)[0] || {};
      const total = Number(card["VRAM Total Memory (B)"] || 0) / 1048576;
      const used = Number(card["VRAM Total Used Memory (B)"] || 0) / 1048576;
      return {
        backend: "rocm",
        deviceName: card["Card Series"] || card["Card series"] || "AMD GPU",
        vramTotalMb: Math.round(total),
        vramFreeMb: Math.max(0, Math.round(total - used)),
        vramUsedMb: Math.round(used),
        driverVersion: "",
        computeCap: "",
        smArch: "",
        detectedBy: "rocm-smi"
      };
    } catch {
    }
  }
  const vk = await run("vulkaninfo", ["--summary"]);
  if (vk.ok) {
    const m = vk.stdout.match(/deviceName\s*=\s*(.+)/);
    if (m) {
      return {
        backend: "vulkan",
        deviceName: m[1].trim(),
        vramTotalMb: 0,
        vramFreeMb: 0,
        vramUsedMb: 0,
        driverVersion: "",
        computeCap: "",
        smArch: "",
        detectedBy: "vulkaninfo"
      };
    }
  }
  return {
    backend: "cpu",
    deviceName: "CPU",
    vramTotalMb: 0,
    vramFreeMb: 0,
    vramUsedMb: 0,
    driverVersion: "",
    computeCap: "",
    smArch: "",
    detectedBy: "fallback"
  };
}
var cachedVramSnapshot = null;
var VRAM_REFRESH_TTL_MS = 3e3;
async function refreshVram(gpu) {
  if (gpu.backend !== "cuda") return gpu;
  const now = Date.now();
  if (cachedVramSnapshot && now - cachedVramSnapshot.ts < VRAM_REFRESH_TTL_MS) {
    return {
      ...gpu,
      vramTotalMb: cachedVramSnapshot.gpu.vramTotalMb,
      vramFreeMb: cachedVramSnapshot.gpu.vramFreeMb,
      vramUsedMb: cachedVramSnapshot.gpu.vramUsedMb
    };
  }
  const nv = await run("nvidia-smi", ["--query-gpu=memory.total,memory.free,memory.used", "--format=csv,noheader,nounits"]);
  if (!nv.ok) return gpu;
  const line2 = nv.stdout.split(/\r?\n/).map((l) => l.trim()).find(Boolean);
  if (!line2) return gpu;
  const [total, free, used] = line2.split(",").map((p) => Number(p.trim()));
  if (!Number.isFinite(total)) return gpu;
  const next = {
    ...gpu,
    vramTotalMb: Math.round(total),
    vramFreeMb: Math.round(free || 0),
    vramUsedMb: Math.round(used || 0)
  };
  cachedVramSnapshot = { gpu: next, ts: now };
  return next;
}
var KNOWN_HYBRID = [
  { re: /i9-1\d{3}0H(?!X)/i, p: 6, e: 8 },
  { re: /i7-1\d{3}0H(?!X)/i, p: 6, e: 8 },
  { re: /i5-1\d{3}0H(?!X)/i, p: 4, e: 8 },
  { re: /i9-1\d{3}0(HX|K)/i, p: 8, e: 16 },
  { re: /i7-14700K/i, p: 8, e: 12 },
  { re: /i7-13700K/i, p: 8, e: 8 },
  { re: /i5-13600K/i, p: 6, e: 8 },
  { re: /Ultra 9 185H/i, p: 6, e: 10 },
  { re: /Ultra 7 155H/i, p: 6, e: 10 }
];
function detectCpu() {
  const cpus = os.cpus();
  const model = (cpus[0]?.model || "CPU").replace(/\s+/g, " ").trim();
  const logical = cpus.length || 4;
  const totalRamMb = Math.round(os.totalmem() / 1048576);
  const known = KNOWN_HYBRID.find((k) => k.re.test(model));
  if (known) {
    return {
      model,
      logicalCores: logical,
      performanceCores: known.p,
      efficiencyCores: known.e,
      hybrid: true,
      recommendedThreads: known.p,
      recommendedThreadsBatch: known.p + Math.floor(known.e / 2),
      totalRamMb
    };
  }
  const hybridGuess = /Core\(TM\)\s+(i[3579]-1[2-9]\d{3}|Ultra)/i.test(model);
  if (hybridGuess) {
    const p = Math.max(4, Math.round(logical / 3));
    const e = Math.max(0, logical - p * 2);
    return {
      model,
      logicalCores: logical,
      performanceCores: p,
      efficiencyCores: e,
      hybrid: true,
      recommendedThreads: p,
      recommendedThreadsBatch: p + Math.floor(e / 2),
      totalRamMb
    };
  }
  const physical = Math.max(2, Math.floor(logical / 2));
  return {
    model,
    logicalCores: logical,
    performanceCores: physical,
    efficiencyCores: 0,
    hybrid: false,
    recommendedThreads: physical,
    recommendedThreadsBatch: Math.max(4, logical - 2),
    totalRamMb
  };
}
function recommendedLlmPreset(cpu, gpu) {
  const vramMb = gpu && gpu.backend !== "cpu" ? Math.max(0, Number(gpu.vramTotalMb) || 0) : 0;
  const isCpuOnly = !gpu || gpu.backend === "cpu" || vramMb <= 0;
  const lowVram = isCpuOnly || vramMb < 6500;
  const highVram = !isCpuOnly && vramMb >= 15500;
  const midHighVram = !isCpuOnly && vramMb >= 10500 && vramMb < 15500;
  const ctxSize = highVram ? 16384 : midHighVram ? 12288 : lowVram ? 4096 : 8192;
  const fitCtx = highVram ? 8192 : lowVram ? 2048 : 4096;
  return {
    ...defaultLlmPreset(),
    fit: "on",
    fit_ctx: fitCtx,
    n_gpu_layers: isCpuOnly ? 0 : "auto",
    flash_attn: isCpuOnly ? "auto" : "on",
    cache_type_k: highVram ? "f16" : "q8_0",
    cache_type_v: highVram ? "f16" : "q8_0",
    ctx_size: ctxSize,
    batch_size: lowVram ? 256 : 512,
    ubatch_size: lowVram ? 128 : 256,
    parallel: 1,
    kv_offload: !isCpuOnly,
    load_mode: "mmap",
    jinja: true,
    threads: cpu.recommendedThreads,
    threads_batch: cpu.recommendedThreadsBatch
  };
}
function recommendedSdPreset(cpu, gpu) {
  const vramMb = gpu && gpu.backend !== "cpu" ? Math.max(0, Number(gpu.vramTotalMb) || 0) : 0;
  const isCpuOnly = !gpu || gpu.backend === "cpu" || vramMb <= 0;
  const lowVram = isCpuOnly || vramMb < 6500;
  const highVram = !isCpuOnly && vramMb >= 15500;
  const midHighVram = !isCpuOnly && vramMb >= 10500 && vramMb < 15500;
  return {
    ...defaultSdPreset(),
    flash_attn: !isCpuOnly,
    attn_type: isCpuOnly ? "off" : "sage",
    offload_to_cpu: !highVram && !midHighVram,
    clip_on_cpu: !highVram,
    vae_on_cpu: lowVram,
    vae_tiling: !highVram,
    vae_tile_size: lowVram ? 256 : 512,
    threads: cpu.recommendedThreads
  };
}

// src/modelScanner.ts
import { createHash as createHash2 } from "node:crypto";
import { existsSync as existsSync4, readdirSync as readdirSync2, realpathSync, statSync as statSync4 } from "node:fs";
import path4 from "node:path";

// src/ggufMeta.ts
import { closeSync, existsSync as existsSync3, fstatSync, openSync, readSync, statSync as statSync3 } from "node:fs";
import path3 from "node:path";
var GGUF_SCALAR_SIZE = {
  0: 1,
  // UINT8
  1: 1,
  // INT8
  2: 2,
  // UINT16
  3: 2,
  // INT16
  4: 4,
  // UINT32
  5: 4,
  // INT32
  6: 4,
  // FLOAT32
  7: 1,
  // BOOL
  10: 8,
  // UINT64
  11: 8,
  // INT64
  12: 8
  // FLOAT64
};
var GgufHeaderReader = class {
  fd;
  fileSize;
  filePos = 0;
  buf = Buffer.alloc(0);
  off = 0;
  chunkSize = 256 * 1024;
  constructor(filePath) {
    this.fd = openSync(filePath, "r");
    this.fileSize = fstatSync(this.fd).size;
  }
  close() {
    try {
      closeSync(this.fd);
    } catch {
    }
  }
  ensure(n) {
    if (n < 0 || n > 64 * 1024 * 1024) throw new Error("GGUF field too large");
    if (this.buf.length - this.off >= n) return;
    const rem = this.buf.subarray(this.off);
    const need = Math.max(this.chunkSize, n - rem.length);
    const toRead = Math.min(need, this.fileSize - this.filePos);
    if (rem.length + toRead < n) throw new Error("GGUF EOF");
    const chunk = Buffer.alloc(toRead);
    const got = readSync(this.fd, chunk, 0, toRead, this.filePos);
    this.filePos += got;
    this.buf = Buffer.concat([rem, chunk.subarray(0, got)]);
    this.off = 0;
    if (this.buf.length < n) throw new Error("GGUF EOF");
  }
  readBytes(n) {
    this.ensure(n);
    const slice = this.buf.subarray(this.off, this.off + n);
    this.off += n;
    return slice;
  }
  readU8() {
    this.ensure(1);
    const v = this.buf.readUInt8(this.off);
    this.off += 1;
    return v;
  }
  readI8() {
    this.ensure(1);
    const v = this.buf.readInt8(this.off);
    this.off += 1;
    return v;
  }
  readU16() {
    this.ensure(2);
    const v = this.buf.readUInt16LE(this.off);
    this.off += 2;
    return v;
  }
  readI16() {
    this.ensure(2);
    const v = this.buf.readInt16LE(this.off);
    this.off += 2;
    return v;
  }
  readU32() {
    this.ensure(4);
    const v = this.buf.readUInt32LE(this.off);
    this.off += 4;
    return v;
  }
  readI32() {
    this.ensure(4);
    const v = this.buf.readInt32LE(this.off);
    this.off += 4;
    return v;
  }
  readU64() {
    this.ensure(8);
    const v = Number(this.buf.readBigUInt64LE(this.off));
    this.off += 8;
    return v;
  }
  readI64() {
    this.ensure(8);
    const v = Number(this.buf.readBigInt64LE(this.off));
    this.off += 8;
    return v;
  }
  readString() {
    const len = this.readU64();
    if (len > 8 * 1024 * 1024) throw new Error("GGUF string too long");
    this.ensure(len);
    const s = this.buf.toString("utf8", this.off, this.off + len);
    this.off += len;
    return s;
  }
  readIntValue(type) {
    switch (type) {
      case 0:
        return this.readU8();
      case 1:
        return this.readI8();
      case 2:
        return this.readU16();
      case 3:
        return this.readI16();
      case 4:
        return this.readU32();
      case 5:
        return this.readI32();
      case 10:
        return this.readU64();
      case 11:
        return this.readI64();
      default:
        this.skipValue(type);
        return null;
    }
  }
  skip(n) {
    if (n <= 0) return;
    const avail = this.buf.length - this.off;
    if (n <= avail) {
      this.off += n;
      return;
    }
    this.filePos += n - avail;
    if (this.filePos > this.fileSize) throw new Error("GGUF EOF");
    this.buf = Buffer.alloc(0);
    this.off = 0;
  }
  skipValue(type) {
    if (type === 8) {
      this.skip(this.readU64());
      return;
    }
    if (type === 9) {
      const et = this.readU32();
      const count = this.readU64();
      const sz2 = GGUF_SCALAR_SIZE[et];
      if (sz2) {
        this.skip(count * sz2);
      } else if (et === 8) {
        for (let i = 0; i < count; i += 1) this.skip(this.readU64());
      } else {
        throw new Error(`Unsupported GGUF array element type: ${et}`);
      }
      return;
    }
    const sz = GGUF_SCALAR_SIZE[type];
    if (!sz) throw new Error(`Unsupported GGUF value type: ${type}`);
    this.skip(sz);
  }
};
var MOE_NAME_PATTERNS = [
  /\d+(?:\.\d+)?b[-_. ]?a\d+(?:\.\d+)?b/i,
  /(?:^|[-_. /\s])a\d+(?:\.\d+)?b(?:[-_. /\s]|$)/i,
  /(?:^|[-_. /\s])moe(?:[-_. /\s]|$)/i,
  /qwen[234][._-]?moe/i,
  /gemma[-_.]?4[-_.].*a\d+(?:\.\d+)?b/i,
  /mixtral/i,
  /(?:^|[-_. /\s])\d+x\d+(?:\.\d+)?b(?:[-_. /\s]|$)/i,
  /gpt[-_. ]?oss[-_. ]?(?:20b|120b)/i,
  /llama[-_. ]?4[-_. ]?(?:scout|maverick)/i
];
var DEEPSEEK_MOE_RE = /deepseek[-_. ]?(?:v2|v3|r1)(?:[-_. /\s]|$)/i;
var DISTILL_RE = /distill/i;
function isMoeModelName(name) {
  const clean = (name || "").trim();
  if (!clean) return false;
  if (MOE_NAME_PATTERNS.some((re) => re.test(clean))) return true;
  if (DEEPSEEK_MOE_RE.test(clean) && !DISTILL_RE.test(clean)) return true;
  return false;
}
var DRAFT_MTP_FILENAME_PREFIXES = ["mtp-", "dflash-", "draft-"];
function isDraftOrMtpCompanionFilename(name) {
  const base = (name || "").replace(/\\/g, "/").split("/").pop()?.trim().toLowerCase() ?? "";
  if (!base) return false;
  return DRAFT_MTP_FILENAME_PREFIXES.some((prefix) => base.startsWith(prefix));
}
function inspectGgufMoeMetadata(filePath, fallbackName) {
  const nameForFallback = fallbackName || path3.basename(filePath || "");
  const isCompanionByFilename = isDraftOrMtpCompanionFilename(nameForFallback);
  const fallbackResult = () => {
    const byName = isMoeModelName(nameForFallback);
    return {
      isMoe: byName,
      architecture: "",
      expertCount: 0,
      expertUsedCount: 0,
      detectionSource: byName ? "filename" : "none",
      isDraftOrMtpCompanion: isCompanionByFilename
    };
  };
  if (!filePath || !filePath.toLowerCase().endsWith(".gguf") || !existsSync3(filePath)) {
    return fallbackResult();
  }
  let reader = null;
  try {
    if (statSync3(filePath).size < 24) return fallbackResult();
    reader = new GgufHeaderReader(filePath);
    if (reader.readBytes(4).toString("utf8") !== "GGUF") return fallbackResult();
    const version = reader.readU32();
    if (version < 2 || version > 3) return fallbackResult();
    reader.readU64();
    const nKv = Math.min(reader.readU64(), 512);
    let architecture = "";
    let expertCount = 0;
    let expertUsedCount = 0;
    let blockCount = 0;
    let nextnPredictLayers = 0;
    let hasTargetLayers = false;
    for (let i = 0; i < nKv; i += 1) {
      const key = reader.readString();
      const type = reader.readU32();
      if (key === "general.architecture" && type === 8) {
        architecture = reader.readString().trim();
      } else if (key === "general.type" && type === 8) {
        reader.readString();
      } else if (key === "expert_count" || key.endsWith(".expert_count")) {
        const v = reader.readIntValue(type);
        if (typeof v === "number" && Number.isFinite(v) && v > 0) {
          expertCount = Math.max(expertCount, Math.round(v));
        }
      } else if (key === "expert_used_count" || key.endsWith(".expert_used_count")) {
        const v = reader.readIntValue(type);
        if (typeof v === "number" && Number.isFinite(v) && v > 0) {
          expertUsedCount = Math.max(expertUsedCount, Math.round(v));
        }
      } else if (key === "block_count" || key.endsWith(".block_count")) {
        const v = reader.readIntValue(type);
        if (typeof v === "number" && Number.isFinite(v) && v > 0) {
          blockCount = Math.max(blockCount, Math.round(v));
        }
      } else if (key === "nextn_predict_layers" || key.endsWith(".nextn_predict_layers")) {
        const v = reader.readIntValue(type);
        if (typeof v === "number" && Number.isFinite(v) && v > 0) {
          nextnPredictLayers = Math.max(nextnPredictLayers, Math.round(v));
        }
      } else if (key === "target_layers" || key.endsWith(".target_layers")) {
        hasTargetLayers = true;
        reader.skipValue(type);
      } else {
        if (architecture && (key === "tokenizer.ggml.tokens" || key === "tokenizer.ggml.merges")) {
          break;
        }
        reader.skipValue(type);
      }
    }
    const archLower = architecture.toLowerCase();
    const isMoe = expertCount > 0 || archLower.includes("moe");
    const isDraftOrMtpCompanion = archLower.endsWith("-assistant") || archLower === "dflash" || archLower.endsWith("dflash") || hasTargetLayers || blockCount > 0 && nextnPredictLayers >= blockCount || isCompanionByFilename;
    return {
      isMoe,
      architecture,
      expertCount,
      expertUsedCount,
      detectionSource: "gguf_metadata",
      isDraftOrMtpCompanion
    };
  } catch {
    return fallbackResult();
  } finally {
    reader?.close();
  }
}
function resolveLlmEngineForModel(opts) {
  const mode = opts.mode === "llama" || opts.mode === "bmoe" || opts.mode === "auto" ? opts.mode : "auto";
  const gguf = opts.model.gguf ?? inspectGgufMoeMetadata(opts.model.absolutePath, opts.model.filename || opts.model.displayName);
  if (mode === "llama") {
    return {
      mode,
      activeEngine: "llama",
      isMoe: gguf.isMoe,
      gguf,
      reason: "\uC218\uB3D9 \uC120\uD0DD: llama.cpp"
    };
  }
  if (mode === "bmoe") {
    if (opts.bmoeAvailable) {
      return {
        mode,
        activeEngine: "bmoe",
        isMoe: gguf.isMoe,
        gguf,
        reason: "\uC218\uB3D9 \uC120\uD0DD: BigMoeOnEdge"
      };
    }
    return {
      mode,
      activeEngine: "llama",
      isMoe: gguf.isMoe,
      gguf,
      reason: "BigMoeOnEdge \uBBF8\uC124\uCE58\uB85C llama.cpp \uD3F4\uBC31",
      warning: "bmoe-server \uBC14\uC774\uB108\uB9AC\uAC00 \uC124\uCE58\uB418\uC9C0 \uC54A\uC544 llama-server\uB85C \uC790\uB3D9 \uD3F4\uBC31\uD588\uC2B5\uB2C8\uB2E4. [BigMoeOnEdge CUDA \uC124\uCE58]\uB97C \uC2E4\uD589\uD574 \uC8FC\uC138\uC694."
    };
  }
  if (gguf.isMoe) {
    const vramMb = typeof opts.gpuVramTotalMb === "number" && Number.isFinite(opts.gpuVramTotalMb) ? opts.gpuVramTotalMb : 0;
    const ramMb = typeof opts.hostTotalRamMb === "number" && Number.isFinite(opts.hostTotalRamMb) ? opts.hostTotalRamMb : 0;
    const modelBytes = typeof opts.modelSizeBytes === "number" && opts.modelSizeBytes > 0 ? opts.modelSizeBytes : typeof opts.model.sizeBytes === "number" && opts.model.sizeBytes > 0 ? opts.model.sizeBytes : 0;
    const exceedsVram = vramMb > 0 && vramMb <= 12288 && modelBytes >= vramMb * 1024 * 1024 * 1.15;
    const fitsInSystemRam = ramMb > 0 && modelBytes <= ramMb * 1024 * 1024 * 0.78;
    if (opts.llamaSupportsMoeCache === true && exceedsVram && fitsInSystemRam) {
      const detail = gguf.expertCount > 0 ? `\uC790\uB3D9 \uAC10\uC9C0: RAM \uC0C1\uC8FC MoE \uBAA8\uB378(expert_count=${gguf.expertCount}) \u2192 llama.cpp GPU \uC804\uBB38\uAC00 \uCE90\uC2DC \uACE0\uC18D \uACBD\uB85C` : "\uC790\uB3D9 \uAC10\uC9C0: RAM \uC0C1\uC8FC MoE \uBAA8\uB378 \u2192 llama.cpp GPU \uC804\uBB38\uAC00 \uCE90\uC2DC \uACE0\uC18D \uACBD\uB85C";
      return {
        mode,
        activeEngine: "llama",
        isMoe: true,
        gguf,
        reason: detail
      };
    }
    if (opts.bmoeAvailable) {
      const detail = gguf.expertCount > 0 ? `\uC790\uB3D9 \uAC10\uC9C0: MoE \uBAA8\uB378(expert_count=${gguf.expertCount}) \u2192 BigMoeOnEdge` : "\uC790\uB3D9 \uAC10\uC9C0: MoE \uBAA8\uB378 \u2192 BigMoeOnEdge";
      return {
        mode,
        activeEngine: "bmoe",
        isMoe: true,
        gguf,
        reason: detail
      };
    }
    return {
      mode,
      activeEngine: "llama",
      isMoe: true,
      gguf,
      reason: "\uC790\uB3D9 \uAC10\uC9C0: MoE \uBAA8\uB378(BigMoeOnEdge \uBBF8\uC124\uCE58\uB85C llama.cpp \uD3F4\uBC31)",
      warning: "MoE \uBAA8\uB378\uC774 \uAC10\uC9C0\uB418\uC5C8\uC73C\uB098 bmoe-server\uAC00 \uC124\uCE58\uB418\uC9C0 \uC54A\uC544 llama-server\uB85C \uC2E4\uD589\uD569\uB2C8\uB2E4. [BigMoeOnEdge CUDA \uC124\uCE58]\uB97C \uC2E4\uD589\uD558\uBA74 MoE \uAC00\uC18D\uC744 \uC0AC\uC6A9\uD560 \uC218 \uC788\uC2B5\uB2C8\uB2E4."
    };
  }
  return {
    mode,
    activeEngine: "llama",
    isMoe: false,
    gguf,
    reason: "\uC790\uB3D9 \uAC10\uC9C0: \uC77C\uBC18 Dense \uBAA8\uB378 \u2192 llama.cpp"
  };
}

// src/ontology/catalog.json
var catalog_default = {
  "@context": {
    rona: "https://rona.local/ontology/v1#",
    schema: "https://schema.org/",
    domain: "rona:domain",
    tier: "rona:tier",
    status: "rona:status",
    class: "@type",
    compatibleWith: "rona:compatibleWith",
    requiresAsset: "rona:requiresAsset",
    conflictsWith: "rona:conflictsWith",
    recommendsPreset: "rona:recommendsPreset"
  },
  "@type": "rona:OntologyCatalog",
  schemaVersion: "1.0.0",
  updatedAt: "2026-12-18",
  domains: [
    {
      id: "image-generation",
      label: "\uC774\uBBF8\uC9C0 \uC0DD\uC131",
      description: "\uB85C\uCEEC\xB7PC \uC11C\uBC84 \uC774\uBBF8\uC9C0 \uBAA8\uB378, \uD14D\uC2A4\uD2B8 \uC778\uCF54\uB354, VAE, LoRA \uD638\uD658 \uBC0F \uAD8C\uC7A5 \uD30C\uB77C\uBBF8\uD130 \uC815\uC758",
      tier: "page",
      status: "published"
    },
    {
      id: "rag-memory",
      label: "\uC7A5\uAE30\uAE30\uC5B5 \xB7 \uAC80\uC0C9",
      description: "\uB300\uD654 \uC7A5\uAE30\uAE30\uC5B5 \uBC0F \uB85C\uC5B4\uBD81\uC758 Gold(page) / Bronze(snippet) \uACC4\uCE35\uACFC \uCD9C\uCC98 \uBA54\uD0C0\uB370\uC774\uD130 \uC815\uC758",
      tier: "page",
      status: "published"
    }
  ],
  architectures: [
    {
      id: "sdxl",
      class: "Architecture",
      domain: "image-generation",
      tier: "page",
      status: "published",
      label: "SDXL / Illustrious",
      aliases: ["sdxl", "illustrious", "pony", "noobai", "animagine", "wai_nsfw", "kohaku"],
      matchPatterns: [
        "(?:^|[^a-z0-9])(sdxl|sd_xl|sd-xl|illustrious|ilxl|pony|noobai|animagine)(?:$|[^a-z0-9])"
      ],
      requiresAsset: [],
      recommendedPreset: {
        steps: 28,
        cfg_scale: 6,
        cfg_range: [5, 7.5],
        sampler: "euler_a",
        scheduler: "karras",
        min_vram_gb: 6
      },
      notes: "\uD45C\uC900 \uCCB4\uD06C\uD3EC\uC778\uD2B8 \uACC4\uC5F4\uB85C \uB0B4\uC7A5 VAE\uC640 \uD14D\uC2A4\uD2B8 \uC778\uCF54\uB354\uB97C \uAE30\uBCF8 \uC0AC\uC6A9\uD569\uB2C8\uB2E4."
    },
    {
      id: "sd15",
      class: "Architecture",
      domain: "image-generation",
      tier: "page",
      status: "published",
      label: "SD 1.5",
      aliases: ["sd15", "sd1.5", "sd_1_5", "v1-5"],
      matchPatterns: [
        "(?:^|[^a-z0-9])(sd15|sd1\\.5|sd_1_5|sd-1\\.5|v1-5)(?:$|[^a-z0-9])"
      ],
      requiresAsset: [],
      recommendedPreset: {
        steps: 25,
        cfg_scale: 7,
        cfg_range: [5.5, 8],
        sampler: "euler_a",
        scheduler: "karras",
        min_vram_gb: 4
      },
      notes: "\uACBD\uB7C9 512~768 \uD574\uC0C1\uB3C4 \uAE30\uC900 \uCCB4\uD06C\uD3EC\uC778\uD2B8 \uACC4\uC5F4\uC785\uB2C8\uB2E4."
    },
    {
      id: "flux2",
      class: "Architecture",
      domain: "image-generation",
      tier: "page",
      status: "published",
      label: "Flux 2 / Flux",
      aliases: ["flux2", "flux.2", "flux-2", "flux", "klein"],
      matchPatterns: [
        "(?:^|[^a-z0-9])(flux2|flux\\.2|flux-2|flux_2|flux1|flux-dev|flux-schnell|flux_dev|flux_schnell|klein)(?:$|[^a-z0-9])",
        "(?:^|[^a-z0-9])flux(?:$|[^a-z0-9])"
      ],
      requiresAsset: ["Vae", "TextEncoder"],
      recommendedPreset: {
        steps: 20,
        cfg_scale: 1,
        cfg_range: [1, 1.5],
        distilled_guidance: 3.5,
        sampler: "euler",
        scheduler: "simple",
        flow_shift: 3,
        min_vram_gb: 8
      },
      notes: "Flow \uAE30\uBC18 DiT \uBAA8\uB378\uB85C \uC678\uBD80 VAE\uC640 \uD14D\uC2A4\uD2B8 \uC778\uCF54\uB354\uAC00 \uD544\uC694\uD569\uB2C8\uB2E4."
    },
    {
      id: "z_image",
      class: "Architecture",
      domain: "image-generation",
      tier: "page",
      status: "published",
      label: "Z-Image",
      aliases: ["z-image", "z_image", "zimage"],
      matchPatterns: [
        "(?:^|[^a-z0-9])(z-image|z_image|zimage)(?:$|[^a-z0-9])"
      ],
      requiresAsset: ["Vae", "TextEncoder"],
      recommendedPreset: {
        steps: 20,
        cfg_scale: 3.5,
        cfg_range: [1, 4.5],
        sampler: "euler",
        scheduler: "simple",
        flow_shift: 3,
        min_vram_gb: 8
      },
      turboRecommendedPreset: {
        steps: 8,
        cfg_scale: 1,
        cfg_range: [1, 1.5],
        sampler: "euler",
        scheduler: "simple",
        flow_shift: 3,
        min_vram_gb: 8
      },
      notes: "Z-Image DiT \uACC4\uC5F4\uC774\uBA70 Turbo \uBCC0\uD615\uC740 8\uC2A4\uD15D\xB7\uB0AE\uC740 CFG\uAC00 \uAD8C\uC7A5\uB429\uB2C8\uB2E4."
    },
    {
      id: "qwen_image",
      class: "Architecture",
      domain: "image-generation",
      tier: "page",
      status: "published",
      label: "Qwen Image / Anima",
      aliases: ["qwen-image", "qwen_image", "qwenimage", "anima"],
      matchPatterns: [
        "(?:^|[^a-z0-9])(qwen-image|qwen_image|qwenimage|anima)(?:$|[^a-z0-9])"
      ],
      requiresAsset: ["Vae", "TextEncoder"],
      recommendedPreset: {
        steps: 20,
        cfg_scale: 4,
        cfg_range: [3, 5],
        sampler: "euler",
        scheduler: "simple",
        flow_shift: 3,
        min_vram_gb: 8
      },
      notes: "Qwen \uAE30\uBC18 \uD14D\uC2A4\uD2B8 \uC778\uCF54\uB354\uC640 \uC678\uBD80 VAE \uC870\uD569\uC774 \uD544\uC694\uD569\uB2C8\uB2E4."
    },
    {
      id: "moss",
      class: "Architecture",
      domain: "image-generation",
      tier: "page",
      status: "published",
      label: "MOSS",
      aliases: ["moss", "moss-image", "moss_image", "moss-t2i"],
      matchPatterns: [
        "(?:^|[^a-z0-9])(moss|moss-image|moss_image|moss-t2i|moss2)(?:$|[^a-z0-9])"
      ],
      requiresAsset: ["Vae", "TextEncoder"],
      largeTextEncoderRisk: true,
      recommendedPreset: {
        steps: 20,
        cfg_scale: 4,
        cfg_range: [3, 5],
        sampler: "euler",
        scheduler: "simple",
        flow_shift: 3,
        min_vram_gb: 8
      },
      notes: "MOSS DiT \uBAA8\uB378\uC740 \uB300\uC6A9\uB7C9 \uD14D\uC2A4\uD2B8 \uC778\uCF54\uB354\uB97C \uB3D9\uBC18\uD558\uBBC0\uB85C 8GB \uC774\uD558 VRAM\uC5D0\uC11C VAE \uD0C0\uC77C\uB9C1\uACFC CPU \uC624\uD504\uB85C\uB4DC \uD65C\uC6A9\uC744 \uAD8C\uC7A5\uD569\uB2C8\uB2E4."
    },
    {
      id: "wan22",
      class: "Architecture",
      domain: "image-generation",
      tier: "page",
      status: "published",
      label: "Wan 2.2",
      aliases: ["wan2.2", "wan22", "wan_2_2", "wan-2.2", "wan2.1", "wan21"],
      matchPatterns: [
        "(?:^|[^a-z0-9])(wan2\\.2|wan22|wan_2_2|wan-2\\.2|wan2\\.1|wan21)(?:$|[^a-z0-9])"
      ],
      requiresAsset: ["Vae", "TextEncoder"],
      largeTextEncoderRisk: true,
      recommendedPreset: {
        steps: 20,
        cfg_scale: 5,
        cfg_range: [3.5, 6],
        sampler: "euler",
        scheduler: "simple",
        flow_shift: 5,
        min_vram_gb: 10
      },
      notes: "Wan \uACC4\uC5F4\uC740 \uACE0\uD574\uC0C1\uB3C4/Flow Shift \uC124\uC815\uACFC \uCDA9\uBD84\uD55C VRAM \uD655\uBCF4\uAC00 \uC911\uC694\uD569\uB2C8\uB2E4."
    }
  ],
  loraProfiles: [
    {
      id: "lora-distilled-4step",
      class: "Lora",
      domain: "image-generation",
      tier: "page",
      status: "published",
      roleTag: "turbo",
      label: "4\uC2A4\uD15D \uACE0\uC18D \uC99D\uB958 LoRA",
      matchPatterns: [
        "(?:^|[^a-z0-9])(4-?steps?|4step)(?:$|[^a-z0-9])"
      ],
      recommendedPreset: {
        steps: 4,
        cfg_scale: 1.5,
        cfg_range: [1, 2],
        sampler: "euler",
        scheduler: "simple"
      },
      maxSafeCfg: 2.5
    },
    {
      id: "lora-distilled-dmd2-turbo",
      class: "Lora",
      domain: "image-generation",
      tier: "page",
      status: "published",
      roleTag: "turbo",
      label: "\uD130\uBCF4 \xB7 DMD2 \uC99D\uB958 LoRA",
      matchPatterns: [
        "(?:^|[^a-z0-9])(dmd2|8-?steps?|8step|turbo|lightning|hyper-?sd|lcm)(?:$|[^a-z0-9])"
      ],
      recommendedPreset: {
        steps: 8,
        cfg_scale: 1.5,
        cfg_range: [1, 2],
        sampler: "euler",
        scheduler: "simple"
      },
      maxSafeCfg: 2.5
    }
  ],
  relationships: [
    {
      type: "requiresAsset",
      from: "Architecture:moss",
      to: ["Vae", "TextEncoder"],
      description: "MOSS DiT \uBAA8\uB378\uC740 \uBCC4\uB3C4 VAE\uC640 \uD14D\uC2A4\uD2B8 \uC778\uCF54\uB354\uAC00 \uD568\uAED8 \uD544\uC694\uD569\uB2C8\uB2E4."
    },
    {
      type: "requiresAsset",
      from: "Architecture:flux2",
      to: ["Vae", "TextEncoder"],
      description: "Flux \uACC4\uC5F4 DiT \uBAA8\uB378\uC740 \uBCC4\uB3C4 VAE\uC640 \uD14D\uC2A4\uD2B8 \uC778\uCF54\uB354\uAC00 \uD544\uC694\uD569\uB2C8\uB2E4."
    },
    {
      type: "requiresAsset",
      from: "Architecture:z_image",
      to: ["Vae", "TextEncoder"],
      description: "Z-Image \uBAA8\uB378\uC740 \uBCC4\uB3C4 VAE\uC640 \uD14D\uC2A4\uD2B8 \uC778\uCF54\uB354\uAC00 \uD544\uC694\uD569\uB2C8\uB2E4."
    },
    {
      type: "requiresAsset",
      from: "Architecture:qwen_image",
      to: ["Vae", "TextEncoder"],
      description: "Qwen Image \uBAA8\uB378\uC740 \uBCC4\uB3C4 VAE\uC640 \uD14D\uC2A4\uD2B8 \uC778\uCF54\uB354\uAC00 \uD544\uC694\uD569\uB2C8\uB2E4."
    },
    {
      type: "requiresAsset",
      from: "Architecture:wan22",
      to: ["Vae", "TextEncoder"],
      description: "Wan 2.2 \uBAA8\uB378\uC740 \uBCC4\uB3C4 VAE\uC640 \uD14D\uC2A4\uD2B8 \uC778\uCF54\uB354\uAC00 \uD544\uC694\uD569\uB2C8\uB2E4."
    },
    {
      type: "recommendsPreset",
      from: "Lora:turbo",
      to: "Preset:steps=8,cfg=1~2,euler,simple",
      description: "\uC99D\uB958/\uD130\uBCF4/DMD2 LoRA\uB294 \uB0AE\uC740 \uC2A4\uD15D(4~8)\uACFC CFG 1~2 \uAD6C\uAC04\uC774 \uAD8C\uC7A5\uB429\uB2C8\uB2E4."
    },
    {
      type: "conflictsWith",
      from: "Lora:variant-mismatch",
      to: "Checkpoint:variant",
      description: "base\uC640 sft \uBCC0\uD615 \uB610\uB294 \uC11C\uB85C \uB2E4\uB978 \uC544\uD0A4\uD14D\uCC98\uC758 LoRA \uC870\uD569\uC740 \uD654\uC9C8 \uC800\uD558\uB098 \uBD95\uAD34\uB97C \uC720\uBC1C\uD560 \uC218 \uC788\uC2B5\uB2C8\uB2E4."
    }
  ],
  vramRules: {
    lowVramThresholdMb: 8704,
    largeTextEncoderBytes: 46e8,
    recommendedVaeTileOverlap: 0.125,
    recommendedVaeTileSize: 512
  }
};

// src/ontology/matcher.ts
var CATALOG = catalog_default;
var COMPILED_ARCHS = CATALOG.architectures.map((arch) => ({
  rule: arch,
  regexes: arch.matchPatterns.map((p) => new RegExp(p, "i"))
}));
var COMPILED_LORA_PROFILES = CATALOG.loraProfiles.map((prof) => ({
  rule: prof,
  regexes: prof.matchPatterns.map((p) => new RegExp(p, "i"))
}));
var TURBO_MODEL_RE = /(?:^|[^a-z0-9])(turbo|lightning|dmd2|lcm|4-?steps?|8-?steps?)(?:$|[^a-z0-9])/i;
var LARGE_ENCODER_NAME_RE = /(?:^|[^a-z0-9])(qwen|t5xxl|t5-xxl|t5_xxl|gemma|llama|mistral|moss)(?:$|[^a-z0-9])/i;
function categoryToEntityClass(category) {
  if (category === "loras") return "Lora";
  if (category === "vae") return "Vae";
  if (category === "text_encoders") return "TextEncoder";
  return "Checkpoint";
}
function buildSearchText(entry) {
  const parts = [entry.relativePath, entry.filename, entry.displayName].filter((v) => typeof v === "string" && v.trim().length > 0).map((v) => v.replace(/\.(safetensors|gguf|ckpt|pt|pth|bin|json)$/i, ""));
  return parts.join(" ");
}
function inferVariantTagFromName(text) {
  if (!text.trim()) return void 0;
  const hasSft = /(?:^|[\s._\-/(\[])sft(?:$|[\s._\-/)\]]|v?\d)/i.test(text);
  const hasBase = /(?:^|[\s._\-/(\[])base(?:$|[\s._\-/)\]]|v?\d)/i.test(text);
  if (hasSft && hasBase) return void 0;
  if (hasSft) return "sft";
  if (hasBase) return "base";
  return void 0;
}
function detectArchitectureRule(text) {
  for (const item of COMPILED_ARCHS) {
    if (item.regexes.some((re) => re.test(text))) {
      return item.rule;
    }
  }
  return void 0;
}
function detectLoraProfile(text) {
  for (const item of COMPILED_LORA_PROFILES) {
    if (item.regexes.some((re) => re.test(text))) {
      return item.rule;
    }
  }
  return void 0;
}
function getOntologyCatalog() {
  return CATALOG;
}
function matchModelOntology(entry) {
  const entityClass = categoryToEntityClass(entry.category);
  const text = buildSearchText(entry);
  const archRule = detectArchitectureRule(text);
  const variant = inferVariantTagFromName(text);
  const roleTags = [];
  if (entry.category === "loras") {
    const loraProf = detectLoraProfile(text);
    if (loraProf) {
      roleTags.push(loraProf.roleTag);
      if (/dmd2/i.test(text)) roleTags.push("dmd2");
      if (/8-?steps?/i.test(text)) roleTags.push("8-steps");
      if (/4-?steps?/i.test(text)) roleTags.push("4-steps");
      if (/lightning/i.test(text)) roleTags.push("lightning");
    }
    const matched = Boolean(archRule || loraProf || variant);
    return {
      domain: "image-generation",
      tier: matched ? "page" : "snippet",
      status: matched ? "published" : "draft",
      entityClass,
      matched,
      ...archRule ? { architecture: archRule.id, architectureLabel: archRule.label } : {},
      ...variant ? { variant } : {},
      roleTags: Array.from(new Set(roleTags)),
      ...loraProf ? { recommendedPreset: { ...loraProf.recommendedPreset }, notes: loraProf.label } : {}
    };
  }
  if (entry.category === "text_encoders") {
    const isLarge = entry.sizeBytes >= CATALOG.vramRules.largeTextEncoderBytes || entry.sizeBytes === 0 && LARGE_ENCODER_NAME_RE.test(text);
    if (isLarge) roleTags.push("large-encoder");
    const matched = Boolean(archRule || isLarge);
    return {
      domain: "image-generation",
      tier: matched ? "page" : "snippet",
      status: matched ? "published" : "draft",
      entityClass,
      matched,
      ...archRule ? { architecture: archRule.id, architectureLabel: archRule.label } : {},
      roleTags,
      ...isLarge ? { isLargeTextEncoder: true } : {}
    };
  }
  if (entry.category === "vae") {
    const matched = Boolean(archRule);
    return {
      domain: "image-generation",
      tier: matched ? "page" : "snippet",
      status: matched ? "published" : "draft",
      entityClass,
      matched,
      ...archRule ? { architecture: archRule.id, architectureLabel: archRule.label } : {},
      roleTags
    };
  }
  if (entry.category === "llm" || entry.category === "draft_mtp") {
    const looksLikeMtpAssistant = /(?:^|[-_.\s])(?:mtp|assistant)(?:[-_.\s.]|$)/i.test(entry.filename);
    const llmRoleTags = entry.category === "draft_mtp" ? ["draft-mtp"] : looksLikeMtpAssistant ? ["llm", "draft-mtp"] : ["llm"];
    return {
      domain: "image-generation",
      tier: "snippet",
      status: "draft",
      entityClass: "TextEncoder",
      matched: false,
      roleTags: llmRoleTags,
      ...entry.sizeBytes >= CATALOG.vramRules.largeTextEncoderBytes ? { isLargeTextEncoder: true } : {}
    };
  }
  const isTurboModel = TURBO_MODEL_RE.test(text);
  if (isTurboModel) roleTags.push("turbo");
  if (entry.category === "diffusion_models") roleTags.push("dit");
  else roleTags.push("checkpoint");
  if (!archRule) {
    return {
      domain: "image-generation",
      tier: "snippet",
      status: "draft",
      entityClass,
      matched: false,
      ...variant ? { variant } : {},
      roleTags
    };
  }
  const preset = isTurboModel && archRule.turboRecommendedPreset ? { ...archRule.turboRecommendedPreset } : { ...archRule.recommendedPreset };
  return {
    domain: "image-generation",
    tier: "page",
    status: "published",
    entityClass,
    matched: true,
    architecture: archRule.id,
    architectureLabel: archRule.label,
    ...variant ? { variant } : {},
    roleTags,
    ...archRule.requiresAsset.length > 0 ? { requiredAssets: [...archRule.requiresAsset] } : {},
    recommendedPreset: preset,
    ...archRule.notes ? { notes: archRule.notes } : {}
  };
}
function formatCfgHint(preset) {
  if (preset.cfg_range) return `${preset.cfg_range[0]}~${preset.cfg_range[1]}`;
  if (typeof preset.cfg_scale === "number") return String(preset.cfg_scale);
  return "1~2";
}
function evaluateSdGenerationOntology(input) {
  if (input.enabled === false) {
    return {
      domain: "image-generation",
      warnings: [],
      advisories: []
    };
  }
  const modelMeta = input.model.ontology ?? matchModelOntology(input.model);
  const archRule = modelMeta.architecture ? CATALOG.architectures.find((a) => a.id === modelMeta.architecture) : void 0;
  const advisories = [];
  const warnings = [];
  const pushAdvisory = (adv) => {
    if (advisories.some((a) => a.code === adv.code && a.message === adv.message)) return;
    advisories.push(adv);
    warnings.push(adv.message);
  };
  let recommendedPreset = modelMeta.recommendedPreset ? { ...modelMeta.recommendedPreset } : void 0;
  let recommendedSdPreset2;
  const activeLoras = (input.loras || []).filter((l) => l && l.entry);
  const loraMetas = activeLoras.map((l) => ({
    ...l,
    meta: l.entry.ontology ?? matchModelOntology(l.entry),
    profile: detectLoraProfile(buildSearchText(l.entry))
  }));
  const turboLoras = loraMetas.filter((l) => l.meta.roleTags.includes("turbo") || Boolean(l.profile));
  const regularLoras = loraMetas.filter((l) => !l.meta.roleTags.includes("turbo") && !l.profile);
  if (turboLoras.length > 0) {
    const primaryTurbo = turboLoras[0];
    const turboPreset = primaryTurbo.profile?.recommendedPreset ?? primaryTurbo.meta.recommendedPreset;
    if (turboPreset) {
      recommendedPreset = {
        ...recommendedPreset || {},
        ...turboPreset
      };
    }
    const recSteps = turboPreset?.steps ?? 8;
    const cfgHint = turboPreset ? formatCfgHint(turboPreset) : "1~2";
    const recSampler = turboPreset?.sampler || recommendedPreset?.sampler || "euler";
    const recScheduler = turboPreset?.scheduler || recommendedPreset?.scheduler || "simple";
    const names = turboLoras.map((l) => l.entry.displayName).join(", ");
    const reqSteps = input.request?.steps;
    const reqCfg = input.request?.cfg_scale;
    const maxSafeCfg = primaryTurbo.profile?.maxSafeCfg ?? 2.5;
    const currentMismatch = typeof reqSteps === "number" && reqSteps > recSteps + 4 || typeof reqCfg === "number" && reqCfg > maxSafeCfg;
    pushAdvisory({
      code: "turbo_lora_preset",
      severity: currentMismatch ? "warn" : "info",
      relation: "recommendsPreset",
      title: `\uD130\uBCF4 LoRA \uAC10\uC9C0: \uAD8C\uC7A5 \uC2A4\uD15D ${recSteps} \xB7 CFG ${cfgHint}`,
      message: `\uC99D\uB958/\uD130\uBCF4 LoRA(${names})\uAC00 \uD65C\uC131\uD654\uB418\uC5B4 \uC788\uC2B5\uB2C8\uB2E4. \uAD8C\uC7A5 \uC2A4\uD15D ${recSteps}, CFG ${cfgHint}, \uC0D8\uD50C\uB7EC ${recSampler} \xB7 \uC2A4\uCF00\uC904\uB7EC ${recScheduler}\uB97C \uAD8C\uC7A5\uD569\uB2C8\uB2E4.` + (typeof reqSteps === "number" || typeof reqCfg === "number" ? ` (\uD604\uC7AC \uC124\uC815: \uC2A4\uD15D ${reqSteps ?? "\uAE30\uBCF8"}, CFG ${reqCfg ?? "\uAE30\uBCF8"})` : "")
    });
    if (regularLoras.length > 0 && (typeof reqCfg !== "number" || reqCfg > maxSafeCfg)) {
      pushAdvisory({
        code: "turbo_with_regular_lora_cfg",
        severity: "warn",
        relation: "conflictsWith",
        title: `\uD130\uBCF4 LoRA + \uC77C\uBC18 LoRA(${regularLoras.length}\uAC1C) \uBCD1\uC6A9 CFG \uC8FC\uC758`,
        message: `\uD130\uBCF4 LoRA\uC640 \uC77C\uBC18 LoRA ${regularLoras.length}\uAC1C\uB97C \uD568\uAED8 \uC4F8 \uB54C CFG(${reqCfg ?? "\uAE30\uBCF8"})\uAC00 \uB108\uBB34 \uB192\uC73C\uBA74 \uC0C9 \uBC88\uC9D0\xB7\uACFC\uD3EC\uD654\uAC00 \uC0DD\uAE38 \uC218 \uC788\uC2B5\uB2C8\uB2E4. CFG\uB97C ${cfgHint} \uBC94\uC704\uB85C \uB0AE\uCD94\uB294 \uAC83\uC744 \uAD8C\uC7A5\uD569\uB2C8\uB2E4.`
      });
    }
  }
  for (const item of loraMetas) {
    if (modelMeta.architecture && item.meta.architecture && modelMeta.architecture !== item.meta.architecture) {
      pushAdvisory({
        code: `arch_mismatch:${item.entry.id}`,
        severity: "warn",
        relation: "conflictsWith",
        title: `LoRA \uC544\uD0A4\uD14D\uCC98 \uBD88\uC77C\uCE58 \uC8FC\uC758 (${item.entry.displayName})`,
        message: `\uBA54\uC778 \uBAA8\uB378(${modelMeta.architectureLabel || modelMeta.architecture})\uACFC LoRA '${item.entry.displayName}'(${item.meta.architectureLabel || item.meta.architecture})\uC758 \uC544\uD0A4\uD14D\uCC98\uAC00 \uB2E4\uB985\uB2C8\uB2E4. \uC758\uB3C4\uB41C \uC870\uD569\uC774 \uC544\uB2C8\uB77C\uBA74 \uBE44\uD65C\uC131\uD654\uB97C \uAD8C\uC7A5\uD569\uB2C8\uB2E4.`
      });
    }
    if (modelMeta.variant && item.meta.variant && modelMeta.variant !== item.meta.variant) {
      pushAdvisory({
        code: `variant_mismatch:${item.entry.id}`,
        severity: "warn",
        relation: "conflictsWith",
        title: `LoRA \uBCC0\uD615(${item.meta.variant.toUpperCase()}) \uBD88\uC77C\uCE58 \uC8FC\uC758`,
        message: `\uBA54\uC778 \uBAA8\uB378(${modelMeta.variant.toUpperCase()})\uACFC LoRA '${item.entry.displayName}'(${item.meta.variant.toUpperCase()})\uC758 \uBCC0\uD615\uC774 \uB2E4\uB985\uB2C8\uB2E4. \uC801\uC6A9 \uAC15\uB3C4\uB97C \uB0AE\uCD94\uAC70\uB098 \uD638\uD658 \uBCC0\uD615\uC744 \uAD8C\uC7A5\uD569\uB2C8\uB2E4.`
      });
    }
  }
  const encoders = [input.clipL, input.clipG, input.t5xxl, input.llmEncoder].filter(
    (e) => Boolean(e)
  );
  if (input.model.category === "diffusion_models" && archRule && archRule.requiresAsset.length > 0) {
    if (archRule.requiresAsset.includes("Vae") && !input.vae) {
      pushAdvisory({
        code: "missing_required_vae",
        severity: "info",
        relation: "requiresAsset",
        title: `${archRule.label} \uBAA8\uB378\uC5D0 \uBCC4\uB3C4 VAE \uAD8C\uC7A5`,
        message: `${archRule.label} DiT \uBAA8\uB378\uC740 \uBCC4\uB3C4 VAE \uC120\uD0DD\uC774 \uD544\uC694\uD560 \uC218 \uC788\uC2B5\uB2C8\uB2E4. \uC774\uBBF8\uC9C0\uAC00 \uAE68\uC9C0\uAC70\uB098 \uB85C\uB4DC\uC5D0 \uC2E4\uD328\uD558\uBA74 \uD638\uD658 VAE\uB97C \uC9C0\uC815\uD574 \uC8FC\uC138\uC694.`
      });
    }
    if (archRule.requiresAsset.includes("TextEncoder") && encoders.length === 0) {
      pushAdvisory({
        code: "missing_required_encoder",
        severity: "info",
        relation: "requiresAsset",
        title: `${archRule.label} \uBAA8\uB378\uC5D0 \uD14D\uC2A4\uD2B8 \uC778\uCF54\uB354 \uAD8C\uC7A5`,
        message: `${archRule.label} DiT \uBAA8\uB378\uC740 \uD14D\uC2A4\uD2B8 \uC778\uCF54\uB354(CLIP / T5-XXL / LLM \uC778\uCF54\uB354) \uC120\uD0DD\uC774 \uD544\uC694\uD560 \uC218 \uC788\uC2B5\uB2C8\uB2E4.`
      });
    }
  }
  const vramTotalMb = input.gpu?.vramTotalMb ?? 0;
  const isLowVram = vramTotalMb > 0 && vramTotalMb <= CATALOG.vramRules.lowVramThresholdMb;
  const largeEncoders = encoders.filter((enc) => {
    const encMeta = enc.ontology ?? matchModelOntology(enc);
    return Boolean(encMeta.isLargeTextEncoder) || enc.sizeBytes >= CATALOG.vramRules.largeTextEncoderBytes;
  });
  const hasLargeEncoderRisk = largeEncoders.length > 0 || Boolean(archRule?.largeTextEncoderRisk) || input.model.sizeBytes >= CATALOG.vramRules.largeTextEncoderBytes;
  if (isLowVram && hasLargeEncoderRisk) {
    const overlap = CATALOG.vramRules.recommendedVaeTileOverlap;
    const tileSize = CATALOG.vramRules.recommendedVaeTileSize;
    const currentTiling = input.sdPreset?.vae_tiling === true;
    const currentClipCpu = input.sdPreset?.clip_on_cpu === true;
    const currentVaeCpu = input.sdPreset?.vae_on_cpu === true;
    recommendedSdPreset2 = {
      vae_tiling: true,
      vae_tile_size: tileSize,
      vae_tile_overlap: overlap,
      clip_on_cpu: true,
      ...currentVaeCpu ? { vae_on_cpu: true } : {}
    };
    const encDesc = largeEncoders.length > 0 ? `\uB300\uC6A9\uB7C9 \uD14D\uC2A4\uD2B8 \uC778\uCF54\uB354(${largeEncoders.map((e) => e.displayName).join(", ")})` : `${modelMeta.architectureLabel || input.model.displayName} \uB300\uC6A9\uB7C9 \uBAA8\uB378`;
    const vramGb = (vramTotalMb / 1024).toFixed(1);
    if (!currentTiling) {
      pushAdvisory({
        code: "low_vram_vae_tiling",
        severity: "warn",
        relation: "recommendsPreset",
        title: `8GB \uC774\uD558 VRAM \uD658\uACBD\uC5D0\uC11C\uB294 VAE \uD0C0\uC77C\uB9C1(\uACB9\uCE68 ${overlap})\uC744 \uAD8C\uC7A5\uD569\uB2C8\uB2E4`,
        message: `${encDesc}\uC640 ${vramGb}GB VRAM \uC870\uD569\uC5D0\uC11C\uB294 \uBA54\uBAA8\uB9AC \uBD80\uC871\uC744 \uB9C9\uAE30 \uC704\uD574 VAE \uD0C0\uC77C\uB9C1(\uD0C0\uC77C ${tileSize}, \uACB9\uCE68 ${overlap}) \uD65C\uC131\uD654\uB97C \uAD8C\uC7A5\uD569\uB2C8\uB2E4.${!currentClipCpu ? " \uD544\uC694 \uC2DC \uD14D\uC2A4\uD2B8 \uC778\uCF54\uB354 CPU \uC720\uC9C0 \uB610\uB294 VAE CPU \uC720\uC9C0 \uC635\uC158\uB3C4 \uD568\uAED8 \uACE0\uB824\uD574 \uC8FC\uC138\uC694." : ""}`
      });
    } else if (!currentClipCpu && !currentVaeCpu) {
      pushAdvisory({
        code: "low_vram_cpu_offload",
        severity: "info",
        relation: "recommendsPreset",
        title: "8GB \uC774\uD558 VRAM \uC5EC\uC720 \uD655\uBCF4: CPU \uC720\uC9C0 \uC635\uC158",
        message: `${encDesc}\uC640 ${vramGb}GB VRAM \uC870\uD569\uC5D0\uC11C \uBA54\uBAA8\uB9AC \uBD80\uC871\uC774 \uBC1C\uC0DD\uD558\uBA74 \uD14D\uC2A4\uD2B8 \uC778\uCF54\uB354 CPU \uC720\uC9C0 \uB610\uB294 VAE CPU \uC720\uC9C0 \uC635\uC158\uC744 \uC120\uD0DD\uC801\uC73C\uB85C \uCF1C \uBCF4\uC138\uC694.`
      });
    }
  }
  return {
    domain: "image-generation",
    ...modelMeta.architecture ? { matchedArchitecture: modelMeta.architecture } : {},
    ...modelMeta.architectureLabel ? { matchedArchitectureLabel: modelMeta.architectureLabel } : {},
    warnings,
    advisories,
    ...recommendedPreset ? { recommendedPreset } : {},
    ...recommendedSdPreset2 ? { recommendedSdPreset: recommendedSdPreset2 } : {}
  };
}

// src/modelScanner.ts
var ALL_EXTS = /* @__PURE__ */ new Set([".gguf", ".safetensors", ".ckpt", ".pt", ".pth"]);
var GGUF_ONLY = ["llm", "draft_mtp"];
var MAX_DEPTH = 6;
var MAX_FILES = 2e4;
var MODEL_SCAN_CACHE_TTL_MS = 3e4;
var modelScanCache = null;
var modelScanExecutionCount = 0;
function buildModelScanCacheKey(config) {
  const norm = (p) => normalizeFsPath(p).toLowerCase();
  const normList = (arr) => (arr ?? []).map(norm).filter(Boolean).join("|");
  return [
    norm(config.comfyui_models_root),
    normList(config.llm_dirs),
    normList(config.checkpoint_dirs),
    normList(config.diffusion_dirs),
    normList(config.lora_dirs),
    normList(config.vae_dirs),
    normList(config.text_encoder_dirs),
    normList(config.draft_mtp_dirs),
    normList(config.upscaler_dirs)
  ].join("::");
}
function invalidateModelScanCache() {
  modelScanCache = null;
}
function getCachedModels(config, opts = {}) {
  const ttlMs = typeof opts.ttlMs === "number" && opts.ttlMs >= 0 ? opts.ttlMs : MODEL_SCAN_CACHE_TTL_MS;
  const now = typeof opts.now === "number" ? opts.now : Date.now();
  const key = buildModelScanCacheKey(config);
  if (!opts.forceRefresh && modelScanCache && modelScanCache.key === key && now - modelScanCache.cachedAt < ttlMs) {
    return modelScanCache.catalog;
  }
  const fresh = scanModels(config);
  modelScanCache = { key, cachedAt: now, catalog: fresh };
  return fresh;
}
var COMFY_SUBDIRS = [
  { dir: "checkpoints", category: "checkpoints" },
  { dir: "diffusion_models", category: "diffusion_models" },
  { dir: "unet", category: "diffusion_models" },
  { dir: "loras", category: "loras" },
  { dir: "vae", category: "vae" },
  { dir: "clip", category: "text_encoders" },
  { dir: "text_encoders", category: "text_encoders" },
  { dir: "tokenizers", category: "text_encoders" },
  { dir: "llm", category: "llm" },
  { dir: "LLM", category: "llm" },
  { dir: "draft_mtp", category: "draft_mtp" },
  { dir: "mtp", category: "draft_mtp" },
  { dir: "upscale_models", category: "upscalers" },
  { dir: "upscalers", category: "upscalers" },
  { dir: "esrgan", category: "upscalers" }
];
function isAllowedModelFile(category, filename, ext) {
  if (ALL_EXTS.has(ext)) {
    return !(GGUF_ONLY.includes(category) && ext !== ".gguf");
  }
  if (category === "text_encoders" && ext === ".json") {
    const lower = filename.toLowerCase();
    return lower.includes("tokenizer") && !lower.includes("tokenizer_config") && !lower.endsWith(".metadata.json");
  }
  return false;
}
function isSafeRelativePath(rel) {
  if (typeof rel !== "string" || rel.length === 0 || rel.length > 1024) return false;
  if (rel.includes("\0")) return false;
  const norm = rel.replace(/\\/g, "/");
  if (norm.startsWith("/") || /^[a-zA-Z]:/.test(norm)) return false;
  return !norm.split("/").some((seg) => seg === "..");
}
function isInside(root, target) {
  const rel = path4.relative(root, target);
  return rel !== "" && !rel.startsWith("..") && !path4.isAbsolute(rel);
}
function makeModelId(category, realPath) {
  const key = process.platform === "win32" ? realPath.toLowerCase() : realPath;
  return `${category}:${createHash2("sha256").update(key).digest("hex").slice(0, 12)}`;
}
function collectRoots(config) {
  const roots = [];
  const warnings = [];
  const add = (dir, category) => {
    const d = normalizeFsPath(dir);
    if (!d) return;
    roots.push({ root: d, category });
  };
  const comfy = normalizeFsPath(config.comfyui_models_root);
  if (comfy) {
    if (!existsSync4(comfy)) {
      warnings.push(`\uACF5\uC720 \uBAA8\uB378 \uB8E8\uD2B8 \uD3F4\uB354\uB97C \uCC3E\uC744 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4: ${comfy}`);
    } else {
      for (const { dir, category } of COMFY_SUBDIRS) add(path4.join(comfy, dir), category);
    }
  }
  config.llm_dirs.forEach((d) => add(d, "llm"));
  config.checkpoint_dirs.forEach((d) => add(d, "checkpoints"));
  config.diffusion_dirs.forEach((d) => add(d, "diffusion_models"));
  config.lora_dirs.forEach((d) => add(d, "loras"));
  config.vae_dirs.forEach((d) => add(d, "vae"));
  config.text_encoder_dirs.forEach((d) => add(d, "text_encoders"));
  config.draft_mtp_dirs.forEach((d) => add(d, "draft_mtp"));
  (config.upscaler_dirs ?? []).forEach((d) => add(d, "upscalers"));
  return { roots, warnings };
}
function scanModels(config) {
  modelScanExecutionCount += 1;
  const { roots, warnings } = collectRoots(config);
  const models = [];
  const seen = /* @__PURE__ */ new Set();
  let fileCount = 0;
  for (const { root, category } of roots) {
    let realRoot;
    try {
      if (!existsSync4(root) || !statSync4(root).isDirectory()) continue;
      realRoot = realpathSync(root);
    } catch {
      warnings.push(`\uD3F4\uB354\uB97C \uC77D\uC744 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4: ${root}`);
      continue;
    }
    const visitedDirs = /* @__PURE__ */ new Set();
    const walk = (dir, depth) => {
      if (depth > MAX_DEPTH || fileCount > MAX_FILES) return;
      let realDir;
      try {
        realDir = realpathSync(dir);
      } catch {
        return;
      }
      if (realDir !== realRoot && !isInside(realRoot, realDir)) return;
      if (visitedDirs.has(realDir)) return;
      visitedDirs.add(realDir);
      let entries;
      try {
        entries = readdirSync2(dir, { withFileTypes: true });
      } catch {
        return;
      }
      for (const ent of entries) {
        if (ent.name.startsWith(".") || ent.name === "node_modules") continue;
        const full = path4.join(dir, ent.name);
        if (ent.isDirectory() || ent.isSymbolicLink()) {
          let isDir = ent.isDirectory();
          if (ent.isSymbolicLink()) {
            try {
              isDir = statSync4(full).isDirectory();
            } catch {
              continue;
            }
          }
          if (isDir) {
            walk(full, depth + 1);
            continue;
          }
        }
        const ext = path4.extname(ent.name).toLowerCase();
        if (!isAllowedModelFile(category, ent.name, ext)) continue;
        let real;
        try {
          real = realpathSync(full);
        } catch {
          continue;
        }
        if (!isInside(realRoot, real)) continue;
        let st;
        try {
          st = statSync4(real);
        } catch {
          continue;
        }
        if (!st.isFile()) continue;
        const realKey = process.platform === "win32" ? real.toLowerCase() : real;
        if (category === "llm" && seen.has(`llm|${realKey}`)) continue;
        const gguf = category === "llm" && ext === ".gguf" ? inspectGgufMoeMetadata(real, ent.name) : void 0;
        const finalCategory = category === "llm" && gguf?.isDraftOrMtpCompanion === true ? "draft_mtp" : category;
        const key = `${finalCategory}|${realKey}`;
        if (seen.has(key)) continue;
        seen.add(key);
        fileCount += 1;
        const relativePath = path4.relative(realRoot, path4.join(realDir, ent.name)).replace(/\\/g, "/");
        const baseEntry = {
          id: makeModelId(finalCategory, real),
          filename: ent.name,
          displayName: path4.basename(ent.name, ext),
          category: finalCategory,
          relativePath,
          sizeBytes: st.size,
          modifiedAt: Math.round(st.mtimeMs),
          absolutePath: real,
          rootPath: realRoot
        };
        models.push({
          ...baseEntry,
          ...gguf ? { gguf } : {},
          ontology: matchModelOntology(baseEntry)
        });
      }
    };
    walk(root, 0);
  }
  models.sort((a, b) => a.category.localeCompare(b.category) || a.displayName.localeCompare(b.displayName));
  const catalog = { scannedAt: Date.now(), models, warnings };
  modelScanCache = {
    key: buildModelScanCacheKey(config),
    cachedAt: catalog.scannedAt,
    catalog
  };
  return catalog;
}
function toPublic(entry) {
  const { absolutePath: _abs, rootPath: _root, ...rest } = entry;
  return rest;
}
function publicCatalog(catalog) {
  const counts = {};
  for (const m of catalog.models) counts[m.category] = (counts[m.category] || 0) + 1;
  return {
    scannedAt: catalog.scannedAt,
    warnings: catalog.warnings,
    counts,
    ontologyVersion: getOntologyCatalog().schemaVersion,
    models: catalog.models.map(toPublic)
  };
}
function resolveModelRef(catalog, ref, categories) {
  if (!ref || typeof ref !== "string") return null;
  const value = ref.trim();
  if (!value || value.includes("\0")) return null;
  const pool = catalog.models.filter((m) => categories.includes(m.category));
  const byId = pool.find((m) => m.id === value);
  if (byId) return byId;
  const stripExt = (p) => p.replace(/\.[^/.]+$/, "");
  if (!isSafeRelativePath(value)) {
    const rawNorm = value.replace(/\\/g, "/").replace(/\/+/g, "/").replace(/\/+$/, "");
    const segments = rawNorm.split("/");
    const isAbsoluteRef = rawNorm.startsWith("/") || /^[a-zA-Z]:\//.test(rawNorm);
    if (!isAbsoluteRef || segments.some((seg) => seg === "..")) return null;
    const loraPool = pool.filter((m) => m.category === "loras");
    if (loraPool.length === 0) return null;
    const baseRaw = segments[segments.length - 1] || "";
    if (!baseRaw || baseRaw === "." || baseRaw === ".." || !isSafeRelativePath(baseRaw)) return null;
    const baseLower = baseRaw.toLowerCase();
    const baseStem2 = stripExt(baseLower);
    const rawNormLower = rawNorm.toLowerCase();
    const byFile2 = loraPool.filter((m) => m.filename.toLowerCase() === baseLower);
    if (byFile2.length === 1) return byFile2[0];
    if (byFile2.length > 1) {
      const bySuffix = byFile2.find((m) => rawNormLower.endsWith(`/${m.relativePath.toLowerCase()}`));
      return bySuffix || byFile2[0];
    }
    const byStem = loraPool.filter(
      (m) => stripExt(m.filename).toLowerCase() === baseStem2 || m.displayName.toLowerCase() === baseLower || m.displayName.toLowerCase() === baseStem2
    );
    if (byStem.length >= 1) return byStem[0];
    return null;
  }
  const norm = value.replace(/\\/g, "/").replace(/^(?:\.\/)+/, "").replace(/\/+/g, "/").replace(/\/+$/, "").toLowerCase();
  if (!norm) return null;
  const byRel = pool.find((m) => m.relativePath.toLowerCase() === norm);
  if (byRel) return byRel;
  const byRelStem = pool.find((m) => stripExt(m.relativePath).toLowerCase() === norm);
  if (byRelStem) return byRelStem;
  const base = norm.split("/").pop() || norm;
  const baseStem = stripExt(base);
  const byFile = pool.filter((m) => m.filename.toLowerCase() === base);
  if (byFile.length === 1) return byFile[0];
  const byDisplay = pool.filter(
    (m) => m.displayName.toLowerCase() === norm || m.displayName.toLowerCase() === base || m.displayName.toLowerCase() === baseStem || stripExt(m.filename).toLowerCase() === baseStem
  );
  if (byDisplay.length >= 1) return byDisplay[0];
  return null;
}
function videoEntryText(m) {
  return `${m.displayName} ${m.filename} ${m.relativePath}`.toLowerCase();
}
function inferVideoModelKey(entry) {
  const txt = videoEntryText(entry);
  if (/vae|umt5|t5[-_. ]?xxl|clip[-_. ]?vision|audio[-_. ]?enc|wav2vec|lora/i.test(txt)) return null;
  if (/minimax[-_. ]?h3/i.test(txt)) return "minimax_h3";
  if (/wan[-_. ]?2\.?2/i.test(txt)) {
    if (/(a14b|14b)/i.test(txt)) return "wan22_14b";
    return "wan22_5b";
  }
  if (/wan[-_. ]?2\.?1/i.test(txt) || /(ltx[-_. ]?video|hunyuan[-_. ]?video|ti2v|i2v|t2v)/i.test(txt)) {
    return "other";
  }
  return null;
}
function scanVideoModelBundles(catalog) {
  const diffusionPool = catalog.models.filter(
    (m) => m.category === "diffusion_models" || m.category === "checkpoints"
  );
  const vaePool = catalog.models.filter((m) => m.category === "vae");
  const encPool = catalog.models.filter((m) => m.category === "text_encoders" || m.category === "llm");
  const findVae = (re) => vaePool.find((m) => re.test(videoEntryText(m))) ?? null;
  const findEnc = (re) => encPool.find((m) => re.test(videoEntryText(m))) ?? null;
  const out = [];
  for (const model of diffusionPool) {
    const key = inferVideoModelKey(model);
    if (!key) continue;
    if (key === "wan22_14b" && /high[-_. ]?noise/i.test(videoEntryText(model))) {
      const hasLow = diffusionPool.some(
        (other) => other.id !== model.id && inferVideoModelKey(other) === "wan22_14b" && !/high[-_. ]?noise/i.test(videoEntryText(other))
      );
      if (hasLow) continue;
    }
    let highNoise = null;
    let vae = null;
    let t5xxl = null;
    let llmEncoder = null;
    let clipVision = null;
    const missing = [];
    if (key === "wan22_5b") {
      vae = findVae(/wan[-_. ]?2\.?2.*vae|vae.*wan[-_. ]?2\.?2/i) ?? findVae(/wan.*vae|vae.*wan|taew|taehv/i);
      t5xxl = findEnc(/umt5/i);
      if (!vae) missing.push("Wan2.2_VAE.safetensors");
      if (!t5xxl) missing.push("umt5-xxl \uC778\uCF54\uB354(GGUF/Safetensors)");
    } else if (key === "wan22_14b") {
      highNoise = diffusionPool.find(
        (other) => other.id !== model.id && inferVideoModelKey(other) === "wan22_14b" && /high[-_. ]?noise/i.test(videoEntryText(other))
      ) ?? null;
      vae = findVae(/wan[-_. ]?2\.?1.*vae|vae.*wan[-_. ]?2\.?1/i) ?? findVae(/wan.*vae|vae.*wan|taew|taehv/i);
      t5xxl = findEnc(/umt5/i);
      clipVision = findEnc(/clip[-_. ]?vision/i);
      if (!vae) missing.push("wan_2.1_vae.safetensors");
      if (!t5xxl) missing.push("umt5-xxl \uC778\uCF54\uB354(GGUF/Safetensors)");
    } else if (key === "minimax_h3") {
      vae = findVae(/minimax.*vae|visual[-_. ]?vae/i);
      llmEncoder = findEnc(/qwen3[-_. ]?vl|minimax.*(llm|text|encoder)/i);
      if (!vae) missing.push("MiniMax-H3 Visual VAE");
      if (!llmEncoder) missing.push("Qwen3-VL \uD14D\uC2A4\uD2B8 \uC778\uCF54\uB354");
    } else {
      vae = findVae(/wan.*vae|vae/i);
      t5xxl = findEnc(/umt5|t5[-_. ]?xxl/i);
      if (!vae) missing.push("\uC601\uC0C1 VAE");
      if (!t5xxl) missing.push("\uD14D\uC2A4\uD2B8 \uC778\uCF54\uB354");
    }
    out.push({
      info: {
        id: model.id,
        name: model.displayName,
        modelKey: key,
        ready: missing.length === 0,
        missingComponents: missing,
        ...vae ? { vaeId: vae.id } : {},
        ...t5xxl ? { t5xxlId: t5xxl.id } : {},
        ...llmEncoder ? { llmEncoderId: llmEncoder.id } : {},
        ...highNoise ? { highNoiseId: highNoise.id } : {},
        ...clipVision ? { clipVisionId: clipVision.id } : {}
      },
      model,
      highNoise,
      vae,
      t5xxl,
      llmEncoder,
      clipVision
    });
  }
  const rank = (k) => k === "wan22_5b" ? 0 : k === "wan22_14b" ? 1 : k === "minimax_h3" ? 2 : 3;
  out.sort((a, b) => rank(a.info.modelKey) - rank(b.info.modelKey) || a.info.name.localeCompare(b.info.name));
  return out;
}

// src/modelHubDownloadManager.ts
import { randomUUID as randomUUID2 } from "node:crypto";
import { createWriteStream as createWriteStream2, existsSync as existsSync7, mkdirSync as mkdirSync3, renameSync as renameSync3, rmSync as rmSync3, statSync as statSync7 } from "node:fs";
import path7 from "node:path";
import { Readable as Readable2 } from "node:stream";

// src/sdModelConverter.ts
import { execFile as execFile3, spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import { existsSync as existsSync6, openSync as openSync2, readSync as readSync2, closeSync as closeSync2, renameSync as renameSync2, rmSync as rmSync2, statSync as statSync6 } from "node:fs";
import os2 from "node:os";
import path6 from "node:path";

// src/safetensorsInt8Dequantizer.ts
import { existsSync as existsSync5, statSync as statSync5, statfsSync, unlinkSync } from "node:fs";
import { mkdir, open } from "node:fs/promises";
import path5 from "node:path";
var MAX_HEADER_BYTES = 128 * 1024 * 1024;
var MAX_COMFY_QUANT_BYTES = 64 * 1024;
var MAX_SCALE_ELEMENTS = 64e6;
var IO_CHUNK_BYTES = 1024 * 1024;
var DEQUANT_CHUNK_ELEMS = 512 * 1024;
var SUPPORTED_INT8_FORMATS = /* @__PURE__ */ new Set([
  "int8",
  "int8_tensorwise",
  "int8_blockwise",
  "int8_rowwise",
  "int8_channelwise",
  "int8_per_row",
  "int8_per_channel",
  "int8_per_tensor"
]);
var FORBIDDEN_COMPANION_SUFFIXES = [
  ".weight_s_rel",
  ".weight_s_channel",
  ".weight_codebook",
  ".weight_zero_point",
  ".zero_point",
  ".qzeros",
  ".weight_scale_2",
  ".pre_quant_scale"
];
var NON_WEIGHT_FORBIDDEN_SUFFIXES = ["_zero_point", "_s_rel", "_s_channel", "_codebook"];
var UnsupportedInt8FormatError = class extends Error {
  code = "UNSUPPORTED_INT8_FORMAT";
  constructor(message) {
    super(message);
    this.name = "UnsupportedInt8FormatError";
  }
};
var InsufficientDiskSpaceError = class extends Error {
  code = "INSUFFICIENT_DISK_SPACE";
  requiredBytes;
  availableBytes;
  constructor(requiredBytes, availableBytes, message) {
    super(message);
    this.name = "InsufficientDiskSpaceError";
    this.requiredBytes = requiredBytes;
    this.availableBytes = availableBytes;
  }
};
var DequantCancelledError = class extends Error {
  code = "DEQUANT_CANCELLED";
  constructor(message = "INT8 \uC5ED\uC591\uC790\uD654 \uC804\uCC98\uB9AC\uAC00 \uCDE8\uC18C\uB418\uC5C8\uC2B5\uB2C8\uB2E4.") {
    super(message);
    this.name = "DequantCancelledError";
  }
};
var SCRATCH_F32 = new Float32Array(1);
var SCRATCH_U32 = new Uint32Array(SCRATCH_F32.buffer);
var SCRATCH_F64 = new Float64Array(1);
var SCRATCH_F64_DV = new DataView(SCRATCH_F64.buffer);
function isSafetensorsPath(filePath) {
  if (!filePath) return false;
  const lower = filePath.trim().toLowerCase();
  return lower.endsWith(".safetensors") || lower.endsWith(".sft");
}
function isValidConvrotGroupSize(group) {
  return group === 1 || group === 4 || group === 16 || group === 64 || group === 256;
}
function dtypeElementBytes(dtype) {
  switch (dtype) {
    case "F64":
    case "I64":
    case "U64":
      return 8;
    case "F32":
    case "I32":
    case "U32":
      return 4;
    case "F16":
    case "BF16":
    case "I16":
    case "U16":
      return 2;
    case "BOOL":
    case "U8":
    case "I8":
    case "F8_E4M3":
    case "F8_E5M2":
    default:
      return 1;
  }
}
function floatToBf16Bits(value) {
  SCRATCH_F32[0] = value;
  const bits = SCRATCH_U32[0];
  if ((bits & 2147483647) > 2139095040) {
    return (bits >>> 16 | 64) & 65535;
  }
  const lsb = bits >>> 16 & 1;
  const roundingBias = 32767 + lsb;
  return bits + roundingBias >>> 0 >>> 16 & 65535;
}
function bf16ToFloat(bf16Unsigned) {
  SCRATCH_U32[0] = (bf16Unsigned & 65535) << 16 >>> 0;
  return SCRATCH_F32[0];
}
function f16ToFloat(halfUnsigned) {
  const h = halfUnsigned & 65535;
  const sign = (h & 32768) << 16 >>> 0;
  const exp = h >>> 10 & 31;
  let mant = h & 1023;
  if (exp === 0) {
    if (mant === 0) {
      SCRATCH_U32[0] = sign;
      return SCRATCH_F32[0];
    }
    let shift = 0;
    while ((mant & 1024) === 0) {
      mant <<= 1;
      shift += 1;
    }
    mant &= 1023;
    const fExp2 = 127 - 15 - shift << 23 >>> 0;
    SCRATCH_U32[0] = (sign | fExp2 | mant << 13) >>> 0;
    return SCRATCH_F32[0];
  }
  if (exp === 31) {
    const fMant = mant === 0 ? 0 : (mant << 13 | 4194304) >>> 0;
    SCRATCH_U32[0] = (sign | 2139095040 | fMant) >>> 0;
    return SCRATCH_F32[0];
  }
  const fExp = exp + (127 - 15) << 23 >>> 0;
  SCRATCH_U32[0] = (sign | fExp | mant << 13) >>> 0;
  return SCRATCH_F32[0];
}
function rotateConvrotInPlace(values, group) {
  if (group <= 1) return;
  const scale = Math.fround(1 / Math.sqrt(group));
  for (let i = 0; i < group; i += 1) {
    values[i] = Math.fround(values[i] * scale);
  }
  for (let stride = 1; stride < group; stride *= 4) {
    const step = stride * 4;
    for (let base = 0; base < group; base += step) {
      for (let j = 0; j < stride; j += 1) {
        const i0 = base + j;
        const i1 = i0 + stride;
        const i2 = i1 + stride;
        const i3 = i2 + stride;
        const a = values[i0];
        const b = values[i1];
        const c = values[i2];
        const d = values[i3];
        values[i0] = Math.fround(Math.fround(Math.fround(a + b) + c) - d);
        values[i1] = Math.fround(Math.fround(Math.fround(a + b) - c) + d);
        values[i2] = Math.fround(Math.fround(Math.fround(a - b) + c) + d);
        values[i3] = Math.fround(Math.fround(Math.fround(-a + b) + c) + d);
      }
    }
  }
}
function getAvailableDiskBytesForDir(dirPath) {
  let current = path5.resolve(dirPath);
  for (let depth = 0; depth < 32; depth += 1) {
    if (existsSync5(current)) {
      try {
        const st = statfsSync(current);
        const avail = Number(st.bavail) * Number(st.bsize);
        if (Number.isFinite(avail) && avail >= 0) return avail;
      } catch {
        return -1;
      }
      return -1;
    }
    const parent = path5.dirname(current);
    if (parent === current) break;
    current = parent;
  }
  return -1;
}
function noInt8FastPath(isSafetensors, inputFileSize) {
  return {
    isSafetensors,
    hasInt8Tensors: false,
    inputFileSize,
    inputDataStart: 0,
    int8TensorCount: 0,
    copiedTensorCount: 0,
    droppedAuxTensorCount: 0,
    detectedFormats: [],
    estimatedOutputFileSize: 0,
    requiredDiskBytes: 0,
    preservedMetadata: {},
    outputTensors: [],
    paddedOutputHeaderBytes: Buffer.alloc(0)
  };
}
function isPlainRecord(v) {
  return Boolean(v && typeof v === "object" && !Array.isArray(v));
}
function asNonNegativeSafeInt(value, fieldName) {
  if (typeof value === "number" && Number.isInteger(value) && value >= 0 && value <= Number.MAX_SAFE_INTEGER) {
    return value;
  }
  throw new Error(`Safetensors \uC815\uC218 \uD544\uB4DC \uC624\uB958: ${fieldName}=${String(value)}`);
}
function parseTensorEntry(name, rawValue, dataSize) {
  if (!isPlainRecord(rawValue)) {
    throw new Error(`\uC798\uBABB\uB41C Safetensors \uD150\uC11C \uD5E4\uB354 \uD56D\uBAA9: ${name}`);
  }
  const dtype = rawValue.dtype;
  const shapeList = rawValue.shape;
  const offsetList = rawValue.data_offsets;
  if (typeof dtype !== "string" || !Array.isArray(shapeList) || !Array.isArray(offsetList)) {
    throw new Error(`Safetensors \uD150\uC11C \uBA54\uD0C0\uB370\uC774\uD130 \uB204\uB77D: ${name}`);
  }
  if (offsetList.length !== 2) {
    throw new Error(`Safetensors data_offsets \uD615\uC2DD \uC624\uB958: ${name}`);
  }
  const begin = asNonNegativeSafeInt(offsetList[0], `${name}.data_offsets[0]`);
  const end = asNonNegativeSafeInt(offsetList[1], `${name}.data_offsets[1]`);
  if (begin > end || end > dataSize) {
    throw new Error(`Safetensors data_offsets \uBC94\uC704 \uCD08\uACFC: ${name} [${begin}, ${end}] / ${dataSize}`);
  }
  const shape = new Array(shapeList.length);
  let elements = 1;
  for (let i = 0; i < shapeList.length; i += 1) {
    const d = asNonNegativeSafeInt(shapeList[i], `${name}.shape[${i}]`);
    shape[i] = d;
    if (d === 0) {
      elements = 0;
    } else if (elements > 0) {
      if (d > Math.floor(Number.MAX_SAFE_INTEGER / elements)) {
        throw new Error(`Safetensors \uD150\uC11C \uCC28\uC6D0 \uACF1 \uC624\uBC84\uD50C\uB85C\uC6B0: ${name}`);
      }
      elements *= d;
    }
  }
  return {
    name,
    dtype,
    shape,
    elements,
    begin,
    end,
    byteLength: end - begin
  };
}
function readStringProp(primary, fallback, key, defVal) {
  const v1 = primary[key];
  if (typeof v1 === "string") return v1;
  if (fallback && typeof fallback[key] === "string") return fallback[key];
  return defVal;
}
function readBoolProp(primary, fallback, key, defVal) {
  const v1 = primary[key];
  if (typeof v1 === "boolean") return v1;
  if (fallback && typeof fallback[key] === "boolean") return fallback[key];
  return defVal;
}
function readIntProp(primary, fallback, key, defVal) {
  const v1 = primary[key];
  if (typeof v1 === "number" && Number.isFinite(v1)) return Math.trunc(v1);
  if (fallback && typeof fallback[key] === "number" && Number.isFinite(fallback[key])) {
    return Math.trunc(fallback[key]);
  }
  return defVal;
}
function extractComfyQuantMeta(root) {
  const params = isPlainRecord(root.params) ? root.params : null;
  const format = readStringProp(root, params, "format", "");
  const convrot = readBoolProp(root, params, "convrot", false);
  let convrotGroupSize = readIntProp(root, params, "convrot_groupsize", 0);
  if (convrotGroupSize <= 0) {
    convrotGroupSize = readIntProp(root, params, "convrot_group_size", 0);
  }
  let blockSize = readIntProp(root, params, "block_size", 0);
  if (blockSize <= 0) {
    blockSize = readIntProp(root, params, "group_size", 0);
  }
  return { format, convrot, convrotGroupSize, blockSize };
}
function parseComfyQuantJson(tensorName, jsonText) {
  let parsed;
  try {
    parsed = JSON.parse(jsonText);
  } catch (err) {
    throw new UnsupportedInt8FormatError(
      `comfy_quant JSON \uD30C\uC2F1 \uC2E4\uD328 (${tensorName}): ${err instanceof Error ? err.message : String(err)}`
    );
  }
  if (!isPlainRecord(parsed)) {
    throw new UnsupportedInt8FormatError(`comfy_quant JSON \uB8E8\uD2B8\uAC00 \uAC1D\uCCB4\uAC00 \uC544\uB2D9\uB2C8\uB2E4: ${tensorName}`);
  }
  return extractComfyQuantMeta(parsed);
}
function parseFileQuantizationMetadata(jsonText, out) {
  try {
    const parsed = JSON.parse(jsonText);
    if (!isPlainRecord(parsed) || !isPlainRecord(parsed.layers)) return;
    for (const [k, v] of Object.entries(parsed.layers)) {
      if (isPlainRecord(v)) {
        out.set(k, extractComfyQuantMeta(v));
      }
    }
  } catch {
  }
}
function modulePrefixForTensor(tensorName) {
  if (tensorName.endsWith(".weight")) {
    return tensorName.slice(0, -".weight".length);
  }
  return tensorName;
}
function isSupportedScaleDtype(dtype) {
  return dtype === "F32" || dtype === "F16" || dtype === "BF16" || dtype === "F64";
}
function findScaleTensor(weightName, prefix, tensors) {
  const candidates = weightName.endsWith(".weight") ? [
    `${prefix}.weight_scale`,
    `${prefix}.scale_weight`,
    `${prefix}.weight_scale_inv`,
    `${prefix}.scale`,
    `${prefix}.scales`
  ] : [
    `${weightName}_scale`,
    `${weightName}.weight_scale`,
    `${weightName}.scale_weight`,
    `${weightName}.weight_scale_inv`,
    `${weightName}.scale`
  ];
  for (const cand of candidates) {
    const hit = tensors.get(cand);
    if (hit) return hit;
  }
  return null;
}
function isLeadingShapeWithTrailingOnes(shape, dim0) {
  if (shape.length === 0 || shape[0] !== dim0) return false;
  for (let i = 1; i < shape.length; i += 1) {
    if (shape[i] !== 1) return false;
  }
  return true;
}
function isTwoDimWithTrailingOnes(shape, dim0, dim1) {
  if (shape.length < 2 || shape[0] !== dim0 || shape[1] !== dim1) return false;
  for (let i = 2; i < shape.length; i += 1) {
    if (shape[i] !== 1) return false;
  }
  return true;
}
function ceilDiv(a, b) {
  return Math.floor((a + b - 1) / b);
}
function formatShape(shape) {
  return `[${shape.join(", ")}]`;
}
function resolveScaleLayout(weight, scale, rawFmt, convrot, convrotGroupSize, blockSizeHint) {
  const ws = weight.shape;
  const ss = scale.shape;
  const wRank = ws.length;
  const sRank = ss.length;
  const explicitBlockwise = rawFmt === "int8_blockwise";
  if (scale.elements === 1) {
    if (explicitBlockwise && blockSizeHint > 0) {
      if (wRank !== 2 || ceilDiv(ws[0], blockSizeHint) !== 1 || ceilDiv(ws[1], blockSizeHint) !== 1) {
        throw new UnsupportedInt8FormatError(
          `int8_blockwise(block_size=${blockSizeHint}) \uD150\uC11C '${weight.name}'\uC758 \uC2A4\uCF00\uC77C\uC774 \uC2A4\uCE7C\uB77C(1\uAC1C)\uB85C shape ${formatShape(ws)}\uC640 \uC77C\uCE58\uD558\uC9C0 \uC54A\uC2B5\uB2C8\uB2E4.`
        );
      }
    }
    const k = wRank >= 2 ? ws[wRank - 1] : weight.elements;
    const formatLabel = convrot ? `int8_convrot_h${convrotGroupSize}` : explicitBlockwise ? "int8_blockwise" : "int8_tensorwise";
    return {
      weight,
      scale,
      scaleMode: "SCALAR",
      formatLabel,
      convrot,
      convrotGroupSize,
      outerCount: 1,
      rowWidth: weight.elements,
      cols: k,
      blockRows: 0,
      blockCols: 0,
      scaleCols: 0
    };
  }
  if (wRank === 3 && !explicitBlockwise) {
    const [e, n, k] = ws;
    if (isLeadingShapeWithTrailingOnes(ss, e)) {
      return {
        weight,
        scale,
        scaleMode: "PER_ROW",
        formatLabel: convrot ? `int8_convrot_h${convrotGroupSize}` : "int8_per_channel",
        convrot,
        convrotGroupSize,
        outerCount: e,
        rowWidth: n * k,
        cols: k,
        blockRows: 0,
        blockCols: 0,
        scaleCols: 0
      };
    }
    if (isTwoDimWithTrailingOnes(ss, e, n)) {
      return {
        weight,
        scale,
        scaleMode: "PER_ROW",
        formatLabel: convrot ? `int8_convrot_h${convrotGroupSize}` : "int8_rowwise",
        convrot,
        convrotGroupSize,
        outerCount: e * n,
        rowWidth: k,
        cols: k,
        blockRows: 0,
        blockCols: 0,
        scaleCols: 0
      };
    }
  }
  if (wRank >= 1 && !explicitBlockwise) {
    const n = ws[0];
    if (n > 0 && isLeadingShapeWithTrailingOnes(ss, n) && (sRank === 1 || sRank === 2 || sRank === wRank)) {
      const inner = Math.floor(weight.elements / n);
      const k = wRank >= 2 ? ws[wRank - 1] : inner;
      const formatLabel = convrot ? `int8_convrot_h${convrotGroupSize}` : wRank === 2 ? "int8_rowwise" : "int8_per_channel";
      return {
        weight,
        scale,
        scaleMode: "PER_ROW",
        formatLabel,
        convrot,
        convrotGroupSize,
        outerCount: n,
        rowWidth: inner,
        cols: k,
        blockRows: 0,
        blockCols: 0,
        scaleCols: 0
      };
    }
  }
  if (wRank === 2 && !convrot && !explicitBlockwise && sRank === 2 && ss[0] === 1 && ss[1] === ws[1]) {
    return {
      weight,
      scale,
      scaleMode: "PER_COL",
      formatLabel: "int8_per_column",
      convrot: false,
      convrotGroupSize: 0,
      outerCount: ws[0],
      rowWidth: ws[1],
      cols: ws[1],
      blockRows: 0,
      blockCols: 0,
      scaleCols: 0
    };
  }
  if (wRank === 2 && !convrot) {
    const [n, k] = ws;
    if (n > 0 && k > 0) {
      if (sRank === 2 && ss[0] > 0 && ss[1] > 0) {
        const [s0, s1] = ss;
        if (blockSizeHint > 0) {
          if (s0 === ceilDiv(n, blockSizeHint) && s1 === ceilDiv(k, blockSizeHint)) {
            return {
              weight,
              scale,
              scaleMode: "BLOCKWISE_2D",
              formatLabel: "int8_blockwise",
              convrot: false,
              convrotGroupSize: 0,
              outerCount: n,
              rowWidth: k,
              cols: k,
              blockRows: blockSizeHint,
              blockCols: blockSizeHint,
              scaleCols: s1
            };
          }
          if (s0 === n && s1 === ceilDiv(k, blockSizeHint)) {
            return {
              weight,
              scale,
              scaleMode: "BLOCKWISE_2D",
              formatLabel: "int8_blockwise",
              convrot: false,
              convrotGroupSize: 0,
              outerCount: n,
              rowWidth: k,
              cols: k,
              blockRows: 1,
              blockCols: blockSizeHint,
              scaleCols: s1
            };
          }
          if (s0 === ceilDiv(n, blockSizeHint) && s1 === k) {
            return {
              weight,
              scale,
              scaleMode: "BLOCKWISE_2D",
              formatLabel: "int8_blockwise",
              convrot: false,
              convrotGroupSize: 0,
              outerCount: n,
              rowWidth: k,
              cols: k,
              blockRows: blockSizeHint,
              blockCols: 1,
              scaleCols: s1
            };
          }
          throw new UnsupportedInt8FormatError(
            `int8_blockwise(block_size=${blockSizeHint}) \uC2A4\uCF00\uC77C shape \uBD88\uC77C\uCE58: weight=${weight.name}${formatShape(ws)}, scale=${scale.name}${formatShape(ss)}`
          );
        } else if (n % s0 === 0 && k % s1 === 0) {
          const br = Math.floor(n / s0);
          const bc = Math.floor(k / s1);
          const validBlock = br === 1 && bc > 1 || br > 1 && bc === br || explicitBlockwise && br >= 1 && bc >= 1;
          if (validBlock && br <= 2147483647 && bc <= 2147483647 && s1 <= 2147483647) {
            return {
              weight,
              scale,
              scaleMode: "BLOCKWISE_2D",
              formatLabel: "int8_blockwise",
              convrot: false,
              convrotGroupSize: 0,
              outerCount: n,
              rowWidth: k,
              cols: k,
              blockRows: br,
              blockCols: bc,
              scaleCols: s1
            };
          }
        }
      } else if (explicitBlockwise && blockSizeHint > 0 && sRank === 1) {
        const g0 = ceilDiv(n, blockSizeHint);
        const g1 = ceilDiv(k, blockSizeHint);
        if (scale.elements === g0 * g1 && g1 <= 2147483647) {
          return {
            weight,
            scale,
            scaleMode: "BLOCKWISE_2D",
            formatLabel: "int8_blockwise",
            convrot: false,
            convrotGroupSize: 0,
            outerCount: n,
            rowWidth: k,
            cols: k,
            blockRows: blockSizeHint,
            blockCols: blockSizeHint,
            scaleCols: g1
          };
        }
        if (scale.elements === n * g1 && g1 <= 2147483647) {
          return {
            weight,
            scale,
            scaleMode: "BLOCKWISE_2D",
            formatLabel: "int8_blockwise",
            convrot: false,
            convrotGroupSize: 0,
            outerCount: n,
            rowWidth: k,
            cols: k,
            blockRows: 1,
            blockCols: blockSizeHint,
            scaleCols: g1
          };
        }
      }
    }
  }
  throw new UnsupportedInt8FormatError(
    `\uC9C0\uC6D0\uB418\uC9C0 \uC54A\uB294 INT8 \uC2A4\uCF00\uC77C shape \uC870\uD569\uC785\uB2C8\uB2E4: weight=${weight.name}${formatShape(ws)}, scale=${scale.name}${formatShape(ss)}${rawFmt ? `, format=${rawFmt}` : ""}${convrot ? ", convrot=true" : ""}`
  );
}
function buildInt8TensorPlan(weight, tensors, comfyQuantByModule, fileLevelQuantMeta) {
  const name = weight.name;
  const prefix = modulePrefixForTensor(name);
  for (const suffix of FORBIDDEN_COMPANION_SUFFIXES) {
    const cand = prefix + suffix;
    if (tensors.has(cand)) {
      throw new UnsupportedInt8FormatError(
        `\uC9C0\uC6D0\uB418\uC9C0 \uC54A\uB294 INT8 \uC591\uC790\uD654 \uBCF4\uC870 \uD150\uC11C\uAC00 \uAC10\uC9C0\uB418\uC5C8\uC2B5\uB2C8\uB2E4 (${cand}). \uC11C\uBE0C\uBC14\uC774\uD2B8(w6a8/w4a8/w4a4) \uB610\uB294 \uBE44\uB300\uCE6D(zero_point/pre_quant_scale) INT8 \uBAA8\uB378\uC740 GGUF \uBCC0\uD658 \uC2DC \uB178\uC774\uC988\uB97C \uC720\uBC1C\uD558\uBBC0\uB85C \uCC28\uB2E8\uB429\uB2C8\uB2E4.`
      );
    }
  }
  if (!name.endsWith(".weight")) {
    for (const extra of NON_WEIGHT_FORBIDDEN_SUFFIXES) {
      if (tensors.has(name + extra)) {
        throw new UnsupportedInt8FormatError(
          `\uC9C0\uC6D0\uB418\uC9C0 \uC54A\uB294 INT8 \uC591\uC790\uD654 \uBCF4\uC870 \uD150\uC11C\uAC00 \uAC10\uC9C0\uB418\uC5C8\uC2B5\uB2C8\uB2E4: ${name + extra}`
        );
      }
    }
  }
  if (weight.elements !== weight.byteLength) {
    throw new UnsupportedInt8FormatError(
      `I8 \uD150\uC11C \uBC14\uC774\uD2B8 \uD06C\uAE30\uC640 shape \uC694\uC18C \uC218\uAC00 \uC77C\uCE58\uD558\uC9C0 \uC54A\uC2B5\uB2C8\uB2E4: ${name} (elements=${weight.elements}, bytes=${weight.byteLength})`
    );
  }
  let meta = comfyQuantByModule.get(prefix);
  if (!meta && prefix !== name) meta = comfyQuantByModule.get(name);
  if (!meta) meta = fileLevelQuantMeta.get(prefix);
  if (!meta && prefix !== name) meta = fileLevelQuantMeta.get(name);
  const rawFmt = meta ? meta.format.trim().toLowerCase() : "";
  if (rawFmt && !SUPPORTED_INT8_FORMATS.has(rawFmt)) {
    throw new UnsupportedInt8FormatError(
      `\uC9C0\uC6D0\uB418\uC9C0 \uC54A\uB294 INT8 \uC591\uC790\uD654 \uD3EC\uB9F7\uC785\uB2C8\uB2E4: format='${meta?.format}' (tensor='${name}'). w6a8_int8\xB7convrot_w4a4\xB7asym_w4a8_int8 \uB4F1 \uD328\uD0B9/\uC11C\uBE0C\uBC14\uC774\uD2B8 \uD3EC\uB9F7\uC740 GGUF \uBCC0\uD658\uC744 \uC9C0\uC6D0\uD558\uC9C0 \uC54A\uC2B5\uB2C8\uB2E4.`
    );
  }
  const convrot = Boolean(meta && meta.convrot);
  const convrotGroupSize = convrot ? meta && meta.convrotGroupSize > 0 ? meta.convrotGroupSize : 256 : 0;
  const blockSizeHint = meta ? meta.blockSize : 0;
  if (convrot) {
    if (rawFmt === "int8_blockwise") {
      throw new UnsupportedInt8FormatError(`ConvRot + int8_blockwise \uC870\uD569\uC740 \uC9C0\uC6D0\uB418\uC9C0 \uC54A\uC2B5\uB2C8\uB2E4: ${name}`);
    }
    if (!isValidConvrotGroupSize(convrotGroupSize)) {
      throw new UnsupportedInt8FormatError(
        `\uC9C0\uC6D0\uB418\uC9C0 \uC54A\uB294 ConvRot \uADF8\uB8F9 \uD06C\uAE30\uC785\uB2C8\uB2E4 (convrot_groupsize=${convrotGroupSize}, \uD5C8\uC6A9\uAC12: 1, 4, 16, 64, 256): ${name}`
      );
    }
    if (weight.shape.length < 2 || weight.shape.length > 3) {
      throw new UnsupportedInt8FormatError(
        `ConvRot INT8 \uD150\uC11C\uB294 2D/3D \uAC00\uC911\uCE58\uB9CC \uC9C0\uC6D0\uD569\uB2C8\uB2E4 (rank=${weight.shape.length}): ${name}`
      );
    }
    const k = weight.shape[weight.shape.length - 1];
    if (k <= 0 || k % convrotGroupSize !== 0) {
      throw new UnsupportedInt8FormatError(
        `ConvRot \uC785\uB825 \uCC28\uC6D0 K(${k})\uAC00 convrot_groupsize(${convrotGroupSize})\uC758 \uBC30\uC218\uAC00 \uC544\uB2D9\uB2C8\uB2E4: ${name}`
      );
    }
  }
  const scale = findScaleTensor(name, prefix, tensors);
  if (!scale) {
    throw new UnsupportedInt8FormatError(
      `INT8 \uD150\uC11C\uC5D0 \uB300\uC751\uD558\uB294 \uC2A4\uCF00\uC77C \uD150\uC11C(weight_scale / scale_weight / weight_scale_inv)\uAC00 \uB204\uB77D\uB418\uC5C8\uC2B5\uB2C8\uB2E4: ${name}`
    );
  }
  if (!isSupportedScaleDtype(scale.dtype)) {
    throw new UnsupportedInt8FormatError(
      `\uC9C0\uC6D0\uB418\uC9C0 \uC54A\uB294 INT8 \uC2A4\uCF00\uC77C dtype\uC785\uB2C8\uB2E4 (${scale.name}: ${scale.dtype}, \uC9C0\uC6D0: F32/F16/BF16/F64)`
    );
  }
  const expectedScaleBytes = scale.elements * dtypeElementBytes(scale.dtype);
  if (expectedScaleBytes !== scale.byteLength) {
    throw new UnsupportedInt8FormatError(
      `INT8 \uC2A4\uCF00\uC77C \uD150\uC11C \uBC14\uC774\uD2B8 \uD06C\uAE30\uAC00 \uC77C\uCE58\uD558\uC9C0 \uC54A\uC2B5\uB2C8\uB2E4: ${scale.name} (expected=${expectedScaleBytes}, actual=${scale.byteLength})`
    );
  }
  if (scale.elements <= 0 || scale.elements > MAX_SCALE_ELEMENTS) {
    throw new UnsupportedInt8FormatError(
      `INT8 \uC2A4\uCF00\uC77C \uD150\uC11C \uC694\uC18C \uC218\uAC00 \uBE44\uC815\uC0C1\uC785\uB2C8\uB2E4: ${scale.name} (elements=${scale.elements})`
    );
  }
  return resolveScaleLayout(weight, scale, rawFmt, convrot, convrotGroupSize, blockSizeHint);
}
function buildPaddedSafetensorsHeader(preservedMeta, tensors) {
  const headerObj = {};
  if (Object.keys(preservedMeta).length > 0) {
    headerObj.__metadata__ = preservedMeta;
  }
  for (const tp of tensors) {
    headerObj[tp.name] = {
      dtype: tp.outputDtype,
      shape: tp.shape,
      data_offsets: [tp.outputOffset, tp.outputOffset + tp.outputByteLength]
    };
  }
  const raw = Buffer.from(JSON.stringify(headerObj), "utf8");
  const rem = 8 + raw.length & 7;
  if (rem === 0) return raw;
  const pad = 8 - rem;
  const padded = Buffer.allocUnsafe(raw.length + pad);
  raw.copy(padded, 0);
  padded.fill(32, raw.length);
  return padded;
}
async function readExactAt(fh, buf, length, position) {
  let offset = 0;
  while (offset < length) {
    const { bytesRead } = await fh.read(buf, offset, length - offset, position + offset);
    if (bytesRead <= 0) {
      throw new Error("Safetensors \uD30C\uC77C \uC77D\uAE30 \uC911 \uC608\uAE30\uCE58 \uC54A\uC740 EOF\uAC00 \uBC1C\uC0DD\uD588\uC2B5\uB2C8\uB2E4.");
    }
    offset += bytesRead;
  }
}
async function writeAll(fh, buf, length) {
  let offset = 0;
  while (offset < length) {
    const { bytesWritten } = await fh.write(buf, offset, length - offset);
    if (bytesWritten <= 0) {
      throw new Error("\uC784\uC2DC BF16 Safetensors \uD30C\uC77C \uC4F0\uAE30\uC5D0 \uC2E4\uD328\uD588\uC2B5\uB2C8\uB2E4.");
    }
    offset += bytesWritten;
  }
}
var BufferedFileWriter = class {
  constructor(fh, capacity = IO_CHUNK_BYTES) {
    this.fh = fh;
    this.buf = Buffer.allocUnsafe(capacity);
  }
  buf;
  used = 0;
  async write(src, length = src.length) {
    if (length <= 0) return;
    if (length >= this.buf.length) {
      await this.flush();
      await writeAll(this.fh, src, length);
      return;
    }
    if (this.used + length > this.buf.length) {
      await this.flush();
    }
    src.copy(this.buf, this.used, 0, length);
    this.used += length;
  }
  async flush() {
    if (this.used > 0) {
      await writeAll(this.fh, this.buf, this.used);
      this.used = 0;
    }
  }
};
function checkAborted(signal) {
  if (signal?.aborted) {
    throw new DequantCancelledError();
  }
}
async function inspectSafetensorsInt8(inputPath) {
  let st;
  try {
    st = statSync5(inputPath);
  } catch {
    throw new Error(`\uC785\uB825 Safetensors \uD30C\uC77C\uC744 \uC77D\uC744 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4: ${inputPath}`);
  }
  if (!st.isFile()) {
    throw new Error(`\uC785\uB825 Safetensors \uD30C\uC77C\uC744 \uC77D\uC744 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4: ${inputPath}`);
  }
  const fileSize = st.size;
  if (fileSize < 10) {
    return noInt8FastPath(false, fileSize);
  }
  const fh = await open(inputPath, "r");
  try {
    const lenBuf = Buffer.allocUnsafe(8);
    await readExactAt(fh, lenBuf, 8, 0);
    const headerLenBig = lenBuf.readBigUInt64LE(0);
    if (headerLenBig <= 1n || headerLenBig > BigInt(MAX_HEADER_BYTES) || headerLenBig > BigInt(fileSize) - 8n) {
      return noInt8FastPath(false, fileSize);
    }
    const headerLen = Number(headerLenBig);
    const headerBytes = Buffer.allocUnsafe(headerLen);
    await readExactAt(fh, headerBytes, headerLen, 8);
    let parsedRoot;
    try {
      parsedRoot = JSON.parse(headerBytes.toString("utf8"));
    } catch {
      return noInt8FastPath(false, fileSize);
    }
    if (!isPlainRecord(parsedRoot)) {
      return noInt8FastPath(false, fileSize);
    }
    const dataStart = 8 + headerLen;
    const dataSize = fileSize - dataStart;
    let hasAnyI8 = false;
    for (const [key, val] of Object.entries(parsedRoot)) {
      if (key === "__metadata__") continue;
      if (isPlainRecord(val) && val.dtype === "I8") {
        hasAnyI8 = true;
        break;
      }
    }
    if (!hasAnyI8) {
      return noInt8FastPath(true, fileSize);
    }
    const preservedMeta = {};
    const fileLevelQuantMeta = /* @__PURE__ */ new Map();
    const rawMeta = parsedRoot.__metadata__;
    if (isPlainRecord(rawMeta)) {
      for (const [mk, mv] of Object.entries(rawMeta)) {
        if (typeof mv !== "string") continue;
        if (mk === "_quantization_metadata") {
          parseFileQuantizationMetadata(mv, fileLevelQuantMeta);
        } else {
          preservedMeta[mk] = mv;
        }
      }
    }
    const tensors = /* @__PURE__ */ new Map();
    for (const [name, val] of Object.entries(parsedRoot)) {
      if (name === "__metadata__") continue;
      tensors.set(name, parseTensorEntry(name, val, dataSize));
    }
    const comfyQuantByModule = /* @__PURE__ */ new Map();
    const allComfyQuantTensorNames = /* @__PURE__ */ new Set();
    for (const ti of tensors.values()) {
      if (!ti.name.endsWith(".comfy_quant")) continue;
      allComfyQuantTensorNames.add(ti.name);
      if (ti.dtype !== "U8") {
        throw new UnsupportedInt8FormatError(
          `INT8 \uBAA8\uB378\uC758 comfy_quant \uBA54\uD0C0\uB370\uC774\uD130 dtype\uC774 U8\uC774 \uC544\uB2D9\uB2C8\uB2E4: ${ti.name} (${ti.dtype})`
        );
      }
      if (ti.byteLength <= 0 || ti.byteLength > MAX_COMFY_QUANT_BYTES) {
        throw new UnsupportedInt8FormatError(
          `INT8 \uBAA8\uB378\uC758 comfy_quant \uBA54\uD0C0\uB370\uC774\uD130 \uD06C\uAE30\uAC00 \uC62C\uBC14\uB974\uC9C0 \uC54A\uC2B5\uB2C8\uB2E4: ${ti.name} (${ti.byteLength} bytes)`
        );
      }
      const jsonBytes = Buffer.allocUnsafe(ti.byteLength);
      await readExactAt(fh, jsonBytes, ti.byteLength, dataStart + ti.begin);
      const meta = parseComfyQuantJson(ti.name, jsonBytes.toString("utf8"));
      const modulePrefix = ti.name.slice(0, -".comfy_quant".length);
      comfyQuantByModule.set(modulePrefix, meta);
    }
    const int8Plans = /* @__PURE__ */ new Map();
    const consumedAuxTensors = /* @__PURE__ */ new Set();
    const detectedFormatsSet = /* @__PURE__ */ new Set();
    const markOptionalAuxDrop = (candidate) => {
      if (tensors.has(candidate)) consumedAuxTensors.add(candidate);
    };
    for (const ti of tensors.values()) {
      if (ti.dtype !== "I8") continue;
      const plan = buildInt8TensorPlan(ti, tensors, comfyQuantByModule, fileLevelQuantMeta);
      int8Plans.set(ti.name, plan);
      detectedFormatsSet.add(plan.formatLabel);
      consumedAuxTensors.add(plan.scale.name);
      const prefix = modulePrefixForTensor(ti.name);
      markOptionalAuxDrop(`${prefix}.comfy_quant`);
      markOptionalAuxDrop(`${ti.name}.comfy_quant`);
      markOptionalAuxDrop(`${prefix}.input_scale`);
      markOptionalAuxDrop(`${prefix}.scale_input`);
      markOptionalAuxDrop(`${ti.name}_input_scale`);
    }
    for (const cq of allComfyQuantTensorNames) {
      consumedAuxTensors.add(cq);
    }
    const outputList = [];
    let copiedCount = 0;
    for (const ti of tensors.values()) {
      if (consumedAuxTensors.has(ti.name)) continue;
      const i8Plan = int8Plans.get(ti.name) ?? null;
      if (i8Plan) {
        if (ti.elements > Math.floor(Number.MAX_SAFE_INTEGER / 2)) {
          throw new UnsupportedInt8FormatError(`BF16 \uCD9C\uB825 \uD06C\uAE30 \uC624\uBC84\uD50C\uB85C\uC6B0: ${ti.name}`);
        }
        const bf16Bytes = ti.elements * 2;
        outputList.push({
          name: ti.name,
          outputDtype: "BF16",
          shape: ti.shape,
          outputByteLength: bf16Bytes,
          sourceTensor: ti,
          int8Plan: i8Plan,
          outputOffset: 0
        });
      } else {
        outputList.push({
          name: ti.name,
          outputDtype: ti.dtype,
          shape: ti.shape,
          outputByteLength: ti.byteLength,
          sourceTensor: ti,
          int8Plan: null,
          outputOffset: 0
        });
        copiedCount += 1;
      }
    }
    outputList.sort((a, b) => dtypeElementBytes(b.outputDtype) - dtypeElementBytes(a.outputDtype));
    let cursor = 0;
    for (const out of outputList) {
      out.outputOffset = cursor;
      cursor += out.outputByteLength;
    }
    const paddedHeader = buildPaddedSafetensorsHeader(preservedMeta, outputList);
    const estimatedOutputSize = 8 + paddedHeader.length + cursor;
    const heuristicRequired = Math.ceil(fileSize * 2.2);
    const requiredDiskBytes = Math.max(estimatedOutputSize, heuristicRequired);
    return {
      isSafetensors: true,
      hasInt8Tensors: true,
      inputFileSize: fileSize,
      inputDataStart: dataStart,
      int8TensorCount: int8Plans.size,
      copiedTensorCount: copiedCount,
      droppedAuxTensorCount: consumedAuxTensors.size,
      detectedFormats: Array.from(detectedFormatsSet),
      estimatedOutputFileSize: estimatedOutputSize,
      requiredDiskBytes,
      preservedMetadata: preservedMeta,
      outputTensors: outputList,
      paddedOutputHeaderBytes: paddedHeader
    };
  } finally {
    await fh.close();
  }
}
async function readScaleTensorAsFloat(fh, dataStart, scale) {
  const count = scale.elements;
  const elemBytes = dtypeElementBytes(scale.dtype);
  const raw = Buffer.allocUnsafe(count * elemBytes);
  await readExactAt(fh, raw, raw.length, dataStart + scale.begin);
  const out = new Float32Array(count);
  const checkFinite = (idx, v) => {
    if (!Number.isFinite(v)) {
      throw new UnsupportedInt8FormatError(
        `INT8 \uC2A4\uCF00\uC77C \uD150\uC11C\uC5D0 \uBE44\uC815\uC0C1(NaN/Inf) \uAC12\uC774 \uD3EC\uD568\uB418\uC5B4 \uC788\uC2B5\uB2C8\uB2E4: ${scale.name}[${idx}]=${v}`
      );
    }
  };
  switch (scale.dtype) {
    case "F32":
      for (let i = 0; i < count; i += 1) {
        const v = raw.readFloatLE(i * 4);
        checkFinite(i, v);
        out[i] = v;
      }
      break;
    case "BF16":
      for (let i = 0; i < count; i += 1) {
        const h = raw.readUInt16LE(i * 2);
        const v = bf16ToFloat(h);
        checkFinite(i, v);
        out[i] = v;
      }
      break;
    case "F16":
      for (let i = 0; i < count; i += 1) {
        const h = raw.readUInt16LE(i * 2);
        const v = f16ToFloat(h);
        checkFinite(i, v);
        out[i] = v;
      }
      break;
    case "F64":
      for (let i = 0; i < count; i += 1) {
        SCRATCH_F64_DV.setFloat64(0, raw.readDoubleLE(i * 8), true);
        const v = Math.fround(SCRATCH_F64[0]);
        checkFinite(i, v);
        out[i] = v;
      }
      break;
    default:
      throw new UnsupportedInt8FormatError(`\uC9C0\uC6D0\uB418\uC9C0 \uC54A\uB294 \uC2A4\uCF00\uC77C dtype: ${scale.dtype}`);
  }
  return out;
}
async function streamCopyExact(fh, srcOffset, totalBytes, writer, copyBuf, signal) {
  if (totalBytes <= 0) return;
  let pos = srcOffset;
  let remaining = totalBytes;
  while (remaining > 0) {
    checkAborted(signal);
    const toRead = Math.min(copyBuf.length, remaining);
    await readExactAt(fh, copyBuf, toRead, pos);
    await writer.write(copyBuf, toRead);
    pos += toRead;
    remaining -= toRead;
  }
}
async function streamDequantizeConvrot(fh, startPos, plan, scales, writer, i8Buf, i8View, bf16Buf, groupBuf, signal) {
  const group = plan.convrotGroupSize;
  const k = plan.cols;
  const totalRows = Math.floor(plan.weight.elements / k);
  const maxChunkElems = Math.floor(i8Buf.length / group) * group;
  let pos = startPos;
  for (let row = 0; row < totalRows; row += 1) {
    if ((row & 127) === 0) checkAborted(signal);
    const s = plan.scaleMode === "SCALAR" ? scales[0] : scales[Math.floor(row * k / plan.rowWidth)];
    let col = 0;
    while (col < k) {
      const n = Math.min(maxChunkElems, k - col);
      await readExactAt(fh, i8Buf, n, pos);
      pos += n;
      if (group <= 1) {
        for (let i = 0; i < n; i += 1) {
          const bf = floatToBf16Bits(Math.fround(i8View[i] * s));
          const p = i << 1;
          bf16Buf[p] = bf & 255;
          bf16Buf[p + 1] = bf >>> 8 & 255;
        }
      } else {
        for (let base = 0; base < n; base += group) {
          for (let g = 0; g < group; g += 1) {
            groupBuf[g] = Math.fround(i8View[base + g] * s);
          }
          rotateConvrotInPlace(groupBuf, group);
          for (let g = 0; g < group; g += 1) {
            const bf = floatToBf16Bits(groupBuf[g]);
            const p = base + g << 1;
            bf16Buf[p] = bf & 255;
            bf16Buf[p + 1] = bf >>> 8 & 255;
          }
        }
      }
      await writer.write(bf16Buf, n << 1);
      col += n;
    }
  }
}
async function streamDequantizeInt8Tensor(fh, dataStart, plan, scales, writer, i8Buf, i8View, bf16Buf, convrotBuf, signal) {
  const totalElems = plan.weight.elements;
  if (totalElems <= 0) return;
  let pos = dataStart + plan.weight.begin;
  if (plan.convrot) {
    await streamDequantizeConvrot(fh, pos, plan, scales, writer, i8Buf, i8View, bf16Buf, convrotBuf, signal);
    return;
  }
  switch (plan.scaleMode) {
    case "SCALAR": {
      const s = scales[0];
      let remaining = totalElems;
      while (remaining > 0) {
        checkAborted(signal);
        const n = Math.min(i8Buf.length, remaining);
        await readExactAt(fh, i8Buf, n, pos);
        pos += n;
        for (let i = 0; i < n; i += 1) {
          const bf = floatToBf16Bits(Math.fround(i8View[i] * s));
          const p = i << 1;
          bf16Buf[p] = bf & 255;
          bf16Buf[p + 1] = bf >>> 8 & 255;
        }
        await writer.write(bf16Buf, n << 1);
        remaining -= n;
      }
      break;
    }
    case "PER_ROW": {
      const outerCount = plan.outerCount;
      const rowWidth = plan.rowWidth;
      for (let row = 0; row < outerCount; row += 1) {
        if ((row & 255) === 0) checkAborted(signal);
        const s = scales[row];
        let rem = rowWidth;
        while (rem > 0) {
          const n = Math.min(i8Buf.length, rem);
          await readExactAt(fh, i8Buf, n, pos);
          pos += n;
          for (let i = 0; i < n; i += 1) {
            const bf = floatToBf16Bits(Math.fround(i8View[i] * s));
            const p = i << 1;
            bf16Buf[p] = bf & 255;
            bf16Buf[p + 1] = bf >>> 8 & 255;
          }
          await writer.write(bf16Buf, n << 1);
          rem -= n;
        }
      }
      break;
    }
    case "PER_COL": {
      const rows = plan.outerCount;
      const cols = plan.cols;
      for (let row = 0; row < rows; row += 1) {
        if ((row & 255) === 0) checkAborted(signal);
        let col = 0;
        while (col < cols) {
          const n = Math.min(i8Buf.length, cols - col);
          await readExactAt(fh, i8Buf, n, pos);
          pos += n;
          for (let i = 0; i < n; i += 1) {
            const bf = floatToBf16Bits(Math.fround(i8View[i] * scales[col + i]));
            const p = i << 1;
            bf16Buf[p] = bf & 255;
            bf16Buf[p + 1] = bf >>> 8 & 255;
          }
          await writer.write(bf16Buf, n << 1);
          col += n;
        }
      }
      break;
    }
    case "BLOCKWISE_2D": {
      const rows = plan.outerCount;
      const cols = plan.cols;
      const br = plan.blockRows;
      const bc = plan.blockCols;
      const s1 = plan.scaleCols;
      for (let row = 0; row < rows; row += 1) {
        if ((row & 255) === 0) checkAborted(signal);
        const scaleRowBase = Math.floor(row / br) * s1;
        let col = 0;
        while (col < cols) {
          const n = Math.min(i8Buf.length, cols - col);
          await readExactAt(fh, i8Buf, n, pos);
          pos += n;
          let idx = 0;
          while (idx < n) {
            const absCol = col + idx;
            const blkCol = Math.floor(absCol / bc);
            const offsetInBlk = absCol % bc;
            const run2 = Math.min(n - idx, bc - offsetInBlk);
            const s = scales[scaleRowBase + blkCol];
            const end = idx + run2;
            for (let i = idx; i < end; i += 1) {
              const bf = floatToBf16Bits(Math.fround(i8View[i] * s));
              const p = i << 1;
              bf16Buf[p] = bf & 255;
              bf16Buf[p + 1] = bf >>> 8 & 255;
            }
            idx = end;
          }
          await writer.write(bf16Buf, n << 1);
          col += n;
        }
      }
      break;
    }
  }
}
async function dequantizeSafetensorsInt8ToBf16(inputPath, outputPath, opts = {}) {
  const inspection = opts.inspection ?? await inspectSafetensorsInt8(inputPath);
  if (!inspection.hasInt8Tensors) {
    throw new Error(`\uC785\uB825 \uD30C\uC77C\uC5D0 INT8 \uD150\uC11C\uAC00 \uC5C6\uC2B5\uB2C8\uB2E4: ${inputPath}`);
  }
  const outParent = path5.dirname(outputPath);
  const availBytes = typeof opts.availableDiskBytes === "number" ? opts.availableDiskBytes : getAvailableDiskBytesForDir(outParent);
  if (availBytes >= 0 && availBytes < inspection.requiredDiskBytes) {
    const reqGb = (inspection.requiredDiskBytes / (1024 * 1024 * 1024)).toFixed(2);
    const availGb = (availBytes / (1024 * 1024 * 1024)).toFixed(2);
    throw new InsufficientDiskSpaceError(
      inspection.requiredDiskBytes,
      availBytes,
      `INT8 \u2192 BF16 \uC5ED\uC591\uC790\uD654 \uC784\uC2DC \uACF5\uAC04\uC774 \uBD80\uC871\uD569\uB2C8\uB2E4 (\uD544\uC694 \uC57D ${reqGb} GB, \uC5EC\uC720 ${availGb} GB). \uC800\uC7A5 \uACF5\uAC04\uC744 \uD655\uBCF4\uD55C \uB4A4 \uB2E4\uC2DC \uC2DC\uB3C4\uD574 \uC8FC\uC138\uC694.`
    );
  }
  await mkdir(outParent, { recursive: true });
  if (existsSync5(outputPath)) {
    try {
      unlinkSync(outputPath);
    } catch {
    }
  }
  const totalDataBytes = Math.max(
    1,
    inspection.estimatedOutputFileSize - 8 - inspection.paddedOutputHeaderBytes.length
  );
  const totalTensors = inspection.outputTensors.length;
  let writtenDataBytes = 0;
  let lastReportedPct = -1;
  let completed = false;
  let inFh = null;
  let outFh = null;
  try {
    inFh = await open(inputPath, "r");
    outFh = await open(outputPath, "w");
    const writer = new BufferedFileWriter(outFh, IO_CHUNK_BYTES);
    const lenBytes = Buffer.allocUnsafe(8);
    lenBytes.writeBigUInt64LE(BigInt(inspection.paddedOutputHeaderBytes.length), 0);
    await writer.write(lenBytes, 8);
    await writer.write(inspection.paddedOutputHeaderBytes, inspection.paddedOutputHeaderBytes.length);
    const copyBuf = Buffer.allocUnsafe(IO_CHUNK_BYTES);
    const i8Buf = Buffer.allocUnsafe(DEQUANT_CHUNK_ELEMS);
    const i8View = new Int8Array(i8Buf.buffer, i8Buf.byteOffset, i8Buf.byteLength);
    const bf16Buf = Buffer.allocUnsafe(DEQUANT_CHUNK_ELEMS * 2);
    const convrotBuf = new Float32Array(256);
    if (opts.onProgress) {
      opts.onProgress({
        percent: 0,
        doneTensors: 0,
        totalTensors,
        writtenBytes: 0,
        totalBytes: totalDataBytes,
        status: `INT8 \u2192 BF16 \uC5ED\uC591\uC790\uD654 \uC804\uCC98\uB9AC \uC2DC\uC791 (${inspection.int8TensorCount}\uAC1C \uD150\uC11C, ${inspection.detectedFormats.join(", ")})`
      });
      lastReportedPct = 0;
    }
    for (let tIdx = 0; tIdx < totalTensors; tIdx += 1) {
      checkAborted(opts.signal);
      const plan = inspection.outputTensors[tIdx];
      if (!plan.int8Plan) {
        await streamCopyExact(
          inFh,
          inspection.inputDataStart + plan.sourceTensor.begin,
          plan.outputByteLength,
          writer,
          copyBuf,
          opts.signal
        );
      } else {
        const scales = await readScaleTensorAsFloat(inFh, inspection.inputDataStart, plan.int8Plan.scale);
        await streamDequantizeInt8Tensor(
          inFh,
          inspection.inputDataStart,
          plan.int8Plan,
          scales,
          writer,
          i8Buf,
          i8View,
          bf16Buf,
          convrotBuf,
          opts.signal
        );
      }
      writtenDataBytes += plan.outputByteLength;
      const pct = Math.min(100, Math.floor(writtenDataBytes * 100 / totalDataBytes));
      if (opts.onProgress && (pct > lastReportedPct || tIdx + 1 === totalTensors)) {
        lastReportedPct = pct;
        opts.onProgress({
          percent: pct,
          doneTensors: tIdx + 1,
          totalTensors,
          writtenBytes: writtenDataBytes,
          totalBytes: totalDataBytes,
          status: `INT8 \u2192 BF16 \uC5ED\uC591\uC790\uD654 \uC804\uCC98\uB9AC \uC911 (${tIdx + 1}/${totalTensors})`
        });
      }
    }
    await writer.flush();
    completed = true;
  } finally {
    if (outFh) {
      await outFh.close().catch(() => void 0);
    }
    if (inFh) {
      await inFh.close().catch(() => void 0);
    }
    if (!completed && existsSync5(outputPath)) {
      try {
        unlinkSync(outputPath);
      } catch {
      }
    }
  }
  const actualLen = statSync5(outputPath).size;
  if (actualLen !== inspection.estimatedOutputFileSize) {
    try {
      unlinkSync(outputPath);
    } catch {
    }
    throw new Error(
      `\uC784\uC2DC BF16 Safetensors \uCD9C\uB825 \uD06C\uAE30 \uBD88\uC77C\uCE58: actual=${actualLen}, expected=${inspection.estimatedOutputFileSize}`
    );
  }
  return {
    outputPath,
    int8TensorCount: inspection.int8TensorCount,
    copiedTensorCount: inspection.copiedTensorCount,
    droppedAuxTensorCount: inspection.droppedAuxTensorCount,
    outputFileSize: actualLen,
    detectedFormats: inspection.detectedFormats
  };
}

// src/sdModelConverter.ts
var SD_CONVERT_STAGE_LABELS = {
  queued: "\uBCC0\uD658 \uB300\uAE30 \uC911",
  inspecting: "\uBAA8\uB378 \uD615\uC2DD \uD655\uC778 \uC911",
  unloading: "\uC2E4\uD589 \uC911\uC778 \uC5D4\uC9C4 \uC815\uB9AC \uC911",
  dequantizing: "\uC5ED\uC591\uC790\uD654 \uC804\uCC98\uB9AC \uC911",
  quantizing: "GGUF \uC591\uC790\uD654 \uBCC0\uD658 \uC911",
  verifying: "\uBCC0\uD658 \uACB0\uACFC \uAC80\uC99D \uC911",
  rescanning: "\uBAA8\uB378 \uBAA9\uB85D \uBC18\uC601 \uC911",
  done: "\uC644\uB8CC",
  error: "\uC624\uB958",
  cancelled: "\uCDE8\uC18C\uB428"
};
var PC_SD_CONVERT_GRADES = [
  {
    id: "q8_0",
    label: "Q8_0",
    cliType: "q8_0",
    summary: "\uACE0\uD654\uC9C8 \uAD8C\uC7A5 \xB7 \uC57D 5~6GB",
    approxSizeLabel: "\uC57D 5~6GB",
    recommended: true
  },
  {
    id: "q6_K",
    label: "Q6_K",
    cliType: "q6_K",
    summary: "\uD654\uC9C8\xB7\uC6A9\uB7C9 \uADE0\uD615 \xB7 \uC57D 4.5GB",
    approxSizeLabel: "\uC57D 4.5GB"
  },
  {
    id: "q4_K_M",
    label: "Q4_K_M",
    cliType: "q4_K",
    summary: "\uC800VRAM \uBA40\uD2F0\uD0DC\uC2A4\uD0B9 \xB7 \uC57D 3~3.5GB",
    approxSizeLabel: "\uC57D 3~3.5GB"
  },
  {
    id: "q4_0",
    label: "Q4_0",
    cliType: "q4_0",
    summary: "\uC800VRAM \xB7 \uBAA8\uBC14\uC77C \uACF5\uC6A9 \xB7 \uC57D 3~3.5GB",
    approxSizeLabel: "\uC57D 3~3.5GB",
    mobileShared: true
  }
];
function normalizeSdConvertWeightType(raw) {
  const clean = String(raw || "").trim();
  const lower = clean.toLowerCase();
  if (!lower) return { label: "q8_0", cliType: "q8_0", quantized: true };
  switch (lower) {
    case "q8_0":
    case "q8":
      return { label: "q8_0", cliType: "q8_0", quantized: true };
    case "q6_k":
      return { label: "q6_K", cliType: "q6_K", quantized: true };
    case "q5_k":
      return { label: "q5_K", cliType: "q5_K", quantized: true };
    case "q5_1":
      return { label: "q5_1", cliType: "q5_1", quantized: true };
    case "q5_0":
      return { label: "q5_0", cliType: "q5_0", quantized: true };
    case "q4_k_m":
      return { label: "q4_K_M", cliType: "q4_K", quantized: true };
    case "q4_k":
      return { label: "q4_K", cliType: "q4_K", quantized: true };
    case "q4_1":
      return { label: "q4_1", cliType: "q4_1", quantized: true };
    case "q4_0":
    case "q4":
      return { label: "q4_0", cliType: "q4_0", quantized: true };
    case "q3_k":
      return { label: "q3_K", cliType: "q3_K", quantized: true };
    case "q2_k":
      return { label: "q2_K", cliType: "q2_K", quantized: true };
    case "iq4_xs":
      return { label: "iq4_xs", cliType: "iq4_xs", quantized: true };
    case "iq4_nl":
      return { label: "iq4_nl", cliType: "iq4_nl", quantized: true };
    case "f16":
    case "fp16":
      return { label: "f16", cliType: "f16", quantized: false };
    case "bf16":
      return { label: "bf16", cliType: "bf16", quantized: false };
    case "f32":
    case "fp32":
      return { label: "f32", cliType: "f32", quantized: false };
    default:
      return null;
  }
}
function isConvertibleCheckpointFilename(filePathOrName) {
  const lower = String(filePathOrName || "").trim().toLowerCase();
  if (!lower || lower.endsWith(".gguf")) return false;
  return /\.(safetensors|sft|ckpt|pt|pth|bin)$/i.test(lower);
}
function buildDefaultSdConvertTensorRules(normalized) {
  if (!normalized.quantized) return "";
  return [
    "(^|\\.)time_embedding\\.=f32",
    "(^|\\.)video_embedder\\.=f16",
    "(^|\\.)final_linear_video\\.=f16",
    "(^|\\.)shared_block_modulation\\.=f16",
    "(^|\\.)video_head_modulation\\.=f16",
    "(^|\\.)text_embedder\\.proj\\.=f16",
    "(^|\\.)emb_in\\.=f16",
    "(^|\\.)ref_time_in\\.=f16",
    "(^|\\.)stream_modulation\\.=f16",
    "(^|\\.)adaLN_modulation\\.=f16",
    "(^|\\.)llm_adapter\\.=f16",
    "(^|\\.)t_embedder\\.=f16",
    "(^|\\.)final_layer\\.=f16"
  ].join(",");
}
function parseSdConvertPercent(line2) {
  if (!line2) return -1;
  const pctMatch = line2.match(/(\d{1,3})(?:\.\d+)?\s*%/);
  if (pctMatch) {
    const v = Number.parseInt(pctMatch[1], 10);
    if (Number.isFinite(v) && v >= 0 && v <= 100) return v;
  }
  const fracMatch = line2.match(/\b(\d{1,5})\s*\/\s*(\d{1,5})\b/);
  if (fracMatch) {
    const cur = Number.parseInt(fracMatch[1], 10);
    const total = Number.parseInt(fracMatch[2], 10);
    if (Number.isFinite(cur) && Number.isFinite(total) && total > 0 && cur >= 0 && cur <= total) {
      return Math.min(100, Math.max(0, Math.round(cur * 100 / total)));
    }
  }
  return -1;
}
function validateConvertedGgufFile(ggufPath, minBytes) {
  if (!ggufPath || !existsSync6(ggufPath)) return false;
  let st;
  try {
    st = statSync6(ggufPath);
  } catch {
    return false;
  }
  const floor = Math.max(24, minBytes);
  if (!st.isFile() || st.size < floor || st.size < 24) return false;
  const hdr = Buffer.allocUnsafe(24);
  let fd = null;
  try {
    fd = openSync2(ggufPath, "r");
    const n = readSync2(fd, hdr, 0, 24, 0);
    if (n < 24) return false;
  } catch {
    return false;
  } finally {
    if (fd !== null) {
      try {
        closeSync2(fd);
      } catch {
      }
    }
  }
  if (hdr[0] !== 71 || hdr[1] !== 71 || hdr[2] !== 85 || hdr[3] !== 70) {
    return false;
  }
  const version = hdr.readUInt32LE(4);
  if (version < 2 || version > 3) return false;
  const tensorCount = hdr.readBigUInt64LE(8);
  const kvCount = hdr.readBigUInt64LE(16);
  return tensorCount > 0n && tensorCount < 1000000n && kvCount < 1000000n;
}
function sanitizeTempToken(raw) {
  const clean = raw.replace(/[^a-zA-Z0-9._-]+/g, "_").replace(/^[._-]+/, "").slice(0, 64);
  return clean || "model";
}
function buildConvertedGgufPath(srcAbsolutePath, weightLabel) {
  const dir = path6.dirname(srcAbsolutePath);
  const base = path6.basename(srcAbsolutePath);
  const ext = path6.extname(base);
  const rawStem = ext ? base.slice(0, -ext.length) : base;
  const suffix = `-${weightLabel}`;
  const stem = rawStem.toLowerCase().endsWith(suffix.toLowerCase()) ? rawStem : `${rawStem}${suffix}`;
  return path6.join(dir, `${stem}.gguf`);
}
function killProcessTree(proc) {
  return new Promise((resolve) => {
    if (!proc.pid || proc.killed || proc.exitCode !== null) {
      resolve();
      return;
    }
    if (process.platform === "win32") {
      execFile3("taskkill", ["/PID", String(proc.pid), "/T", "/F"], { windowsHide: true }, () => resolve());
      return;
    }
    try {
      proc.kill("SIGKILL");
    } catch {
    }
    resolve();
  });
}
var SdModelConverter = class {
  constructor(deps) {
    this.deps = deps;
  }
  activeJob = null;
  latestJob = null;
  jobs = /* @__PURE__ */ new Map();
  activeAbort = null;
  activeChild = null;
  resolveSdCliBinary() {
    const cfg = this.deps.getConfig();
    const rt = this.deps.getRuntime();
    const binary = (cfg.sd_cli_binary_path && existsSync6(cfg.sd_cli_binary_path) ? cfg.sd_cli_binary_path : "") || rt.sdCliPath;
    if (!binary || !existsSync6(binary)) {
      throw new Error("sd-cli \uBCC0\uD658 \uB3C4\uAD6C\uB97C \uCC3E\uC744 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4. \uC124\uC815 \uD654\uBA74\uC5D0\uC11C [\uB7F0\uD0C0\uC784 \uC900\uBE44]\uB97C \uBA3C\uC800 \uC2E4\uD589\uD574 \uC8FC\uC138\uC694.");
    }
    return {
      binary,
      prefix: cfg.sd_cli_binary_prefix_args ?? [],
      env: buildRuntimeEnv(process.env, rt, binary)
    };
  }
  hasSdCliBinary() {
    const cfg = this.deps.getConfig();
    const rt = this.deps.getRuntime();
    const binary = (cfg.sd_cli_binary_path && existsSync6(cfg.sd_cli_binary_path) ? cfg.sd_cli_binary_path : "") || rt.sdCliPath;
    return Boolean(binary && existsSync6(binary));
  }
  isBusy() {
    return Boolean(this.activeJob && (this.activeJob.status === "queued" || this.activeJob.status === "running"));
  }
  getStatus(jobId) {
    const target = jobId ? this.jobs.get(jobId) ?? null : this.activeJob ?? this.latestJob;
    return {
      sdCliReady: this.hasSdCliBinary(),
      busy: this.isBusy(),
      active: this.activeJob ? { ...this.activeJob } : null,
      latest: this.latestJob ? { ...this.latestJob } : null,
      job: target ? { ...target } : null,
      grades: PC_SD_CONVERT_GRADES
    };
  }
  resolveSourceEntry(req) {
    const catalog = this.deps.getCatalog();
    const ref = (req.modelId || req.modelRef || "").trim();
    if (ref) {
      const hit = resolveModelRef(catalog, ref, ["checkpoints", "diffusion_models"]);
      if (!hit) {
        throw new Error(`\uBCC0\uD658\uD560 \uC774\uBBF8\uC9C0 \uBAA8\uB378\uC744 PC \uBAA8\uB378 \uBAA9\uB85D\uC5D0\uC11C \uCC3E\uC9C0 \uBABB\uD588\uC2B5\uB2C8\uB2E4: ${ref}`);
      }
      return {
        entry: hit,
        absolutePath: hit.absolutePath,
        fileName: hit.filename,
        displayName: hit.displayName,
        category: hit.category,
        modelId: hit.id
      };
    }
    if (req.internalAbsolutePath && existsSync6(req.internalAbsolutePath)) {
      const abs = path6.resolve(req.internalAbsolutePath);
      const normAbs = process.platform === "win32" ? abs.toLowerCase() : abs;
      const hit = catalog.models.find(
        (m) => (process.platform === "win32" ? m.absolutePath.toLowerCase() : m.absolutePath) === normAbs
      );
      if (hit) {
        return {
          entry: hit,
          absolutePath: hit.absolutePath,
          fileName: hit.filename,
          displayName: hit.displayName,
          category: hit.category,
          modelId: hit.id
        };
      }
      const fileName = path6.basename(abs);
      const ext = path6.extname(fileName);
      return {
        entry: null,
        absolutePath: abs,
        fileName,
        displayName: ext ? fileName.slice(0, -ext.length) : fileName,
        category: req.internalCategory || "checkpoints",
        modelId: ""
      };
    }
    throw new Error("\uBCC0\uD658\uD560 \uBAA8\uB378\uC744 \uC9C0\uC815\uD574 \uC8FC\uC138\uC694.");
  }
  startConversion(req) {
    if (this.isBusy()) {
      throw new Error("\uC774\uBBF8 \uB2E4\uB978 \uCCB4\uD06C\uD3EC\uC778\uD2B8 GGUF \uBCC0\uD658 \uC791\uC5C5\uC774 \uC9C4\uD589 \uC911\uC785\uB2C8\uB2E4.");
    }
    const normalized = normalizeSdConvertWeightType(req.weightType || "q8_0");
    if (!normalized) {
      throw new Error(`\uC9C0\uC6D0\uD558\uC9C0 \uC54A\uB294 GGUF \uC591\uC790\uD654 \uB4F1\uAE09\uC785\uB2C8\uB2E4: ${String(req.weightType || "")}`);
    }
    const resolved = this.resolveSourceEntry(req);
    if (!isConvertibleCheckpointFilename(resolved.fileName)) {
      throw new Error(
        `\uC774\uBBF8 GGUF \uD30C\uC77C\uC774\uAC70\uB098 \uBCC0\uD658\uD560 \uC218 \uC5C6\uB294 \uD615\uC2DD\uC785\uB2C8\uB2E4: ${resolved.fileName} (.safetensors/.ckpt \uD30C\uC77C\uB9CC \uBCC0\uD658 \uAC00\uB2A5)`
      );
    }
    if (!existsSync6(resolved.absolutePath)) {
      throw new Error(`\uC6D0\uBCF8 \uBAA8\uB378 \uD30C\uC77C\uC744 \uCC3E\uC744 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4: ${resolved.fileName}`);
    }
    this.resolveSdCliBinary();
    const now = Date.now();
    const job = {
      id: `sdconv-${randomUUID().slice(0, 12)}`,
      status: "queued",
      stage: "queued",
      stageLabel: SD_CONVERT_STAGE_LABELS.queued,
      percent: 0,
      message: `${resolved.displayName} (${normalized.label}) GGUF \uBCC0\uD658\uC744 \uC900\uBE44\uD558\uB294 \uC911...`,
      sourceModelId: resolved.modelId,
      sourceDisplayName: resolved.displayName,
      sourceFileName: resolved.fileName,
      sourceCategory: resolved.category,
      weightType: normalized.label,
      cliType: normalized.cliType,
      deleteSource: req.deleteSource === true,
      usedInt8Preprocess: false,
      detectedInt8Formats: [],
      outputModelId: "",
      outputDisplayName: "",
      outputFileName: path6.basename(buildConvertedGgufPath(resolved.absolutePath, normalized.label)),
      outputRelativePath: "",
      outputSizeBytes: 0,
      reusedExisting: false,
      sourceDeleted: false,
      freedSourceBytes: 0,
      createdAt: now,
      startedAt: null,
      finishedAt: null,
      elapsedMs: 0,
      error: null,
      logTail: ""
    };
    this.activeJob = job;
    this.latestJob = job;
    this.jobs.set(job.id, job);
    if (this.jobs.size > 20) {
      const oldestKey = this.jobs.keys().next().value;
      if (oldestKey && oldestKey !== job.id) this.jobs.delete(oldestKey);
    }
    const ac = new AbortController();
    this.activeAbort = ac;
    void this.runConversionJob(job, resolved.absolutePath, normalized, req, ac).catch((err) => {
      this.deps.log(`GGUF \uBCC0\uD658 \uC791\uC5C5 \uC608\uC678: ${err instanceof Error ? err.message : String(err)}`);
    });
    return { ...job };
  }
  async cancelConversion(jobId) {
    const job = this.activeJob;
    if (!job || jobId && job.id !== jobId) {
      return { ok: true, cancelled: false, job: jobId ? this.jobs.get(jobId) ?? null : this.latestJob };
    }
    if (job.status !== "queued" && job.status !== "running") {
      return { ok: true, cancelled: false, job: { ...job } };
    }
    this.activeAbort?.abort();
    if (this.activeChild) {
      await killProcessTree(this.activeChild);
    }
    return { ok: true, cancelled: true, job: { ...job } };
  }
  setStage(job, stage, percent, message) {
    job.stage = stage;
    job.stageLabel = SD_CONVERT_STAGE_LABELS[stage];
    if (typeof percent === "number" && Number.isFinite(percent)) {
      job.percent = Math.min(100, Math.max(0, Math.round(percent)));
    }
    if (message !== void 0) {
      job.message = message;
    }
    if (job.startedAt) {
      job.elapsedMs = Date.now() - job.startedAt;
    }
  }
  async runConversionJob(job, inputAbsPath, normalized, req, ac) {
    job.status = "running";
    job.startedAt = Date.now();
    const outputPath = buildConvertedGgufPath(inputAbsPath, normalized.label);
    const workDir = path6.dirname(outputPath);
    const startTs = Date.now();
    const safeStem = sanitizeTempToken(path6.basename(inputAbsPath, path6.extname(inputAbsPath)));
    const tmpOutPath = path6.join(workDir, `.rona_convert_${startTs}_${safeStem}-${normalized.label}.tmp.gguf`);
    let dequantTmpPath = null;
    const logs = [];
    const pushLog = (line2) => {
      const clean = line2.trim();
      if (!clean) return;
      logs.push(clean);
      if (logs.length > 80) logs.shift();
      job.logTail = logs.slice(-15).join("\n");
    };
    try {
      const srcSize = statSync6(inputAbsPath).size;
      const defaultFloor = Math.max(1024 * 1024, Math.min(16 * 1024 * 1024, Math.floor(srcSize / 16)));
      const minValidBytes = typeof this.deps.minValidGgufBytes === "number" ? this.deps.minValidGgufBytes : defaultFloor;
      if (!req.overwrite && existsSync6(outputPath)) {
        if (validateConvertedGgufFile(outputPath, minValidBytes)) {
          this.setStage(job, "rescanning", 96, `\uAE30\uC874 \uBCC0\uD658 GGUF \uC7AC\uC0AC\uC6A9: ${path6.basename(outputPath)}`);
          if (req.deleteSource && path6.resolve(inputAbsPath) !== path6.resolve(outputPath)) {
            await this.deps.unloadActiveEngines();
            try {
              const freed = statSync6(inputAbsPath).size;
              rmSync2(inputAbsPath, { force: true });
              job.sourceDeleted = true;
              job.freedSourceBytes = freed;
            } catch {
            }
          }
          const finalEntry2 = this.rescanAndFindOutput(outputPath);
          job.reusedExisting = true;
          this.finalizeSuccess(job, outputPath, finalEntry2);
          return;
        }
        rmSync2(outputPath, { force: true });
      }
      this.setStage(job, "inspecting", 2, `Safetensors \uD5E4\uB354 \uD655\uC778 \uC911: ${job.sourceFileName}`);
      if (ac.signal.aborted) throw new DequantCancelledError();
      let inspection = null;
      if (isSafetensorsPath(inputAbsPath)) {
        inspection = await inspectSafetensorsInt8(inputAbsPath);
      }
      const needsInt8Preprocess = Boolean(inspection && inspection.hasInt8Tensors);
      job.usedInt8Preprocess = needsInt8Preprocess;
      job.detectedInt8Formats = inspection?.detectedFormats ?? [];
      this.setStage(job, "unloading", 4, "\uC2E4\uD589 \uC911\uC778 AI \uC5D4\uC9C4 \uBA54\uBAA8\uB9AC \uC815\uB9AC \uC911...");
      await this.deps.unloadActiveEngines();
      if (ac.signal.aborted) throw new DequantCancelledError();
      let effectiveInputPath = inputAbsPath;
      if (needsInt8Preprocess && inspection) {
        dequantTmpPath = path6.join(workDir, `.${safeStem}_${startTs}.dequant_bf16.tmp.safetensors`);
        effectiveInputPath = dequantTmpPath;
        this.setStage(
          job,
          "dequantizing",
          5,
          `INT8 \uBAA8\uB378 \uAC10\uC9C0 (${inspection.detectedFormats.join(", ")}) \u2014 \uC5ED\uC591\uC790\uD654 \uC804\uCC98\uB9AC \uC2DC\uC791`
        );
        this.deps.log(
          `INT8 Safetensors \uAC10\uC9C0 (${job.sourceFileName}, ${inspection.int8TensorCount}\uAC1C \uD150\uC11C, ${inspection.detectedFormats.join(", ")}) \u2192 BF16 \uC2A4\uD2B8\uB9AC\uBC0D \uC5ED\uC591\uC790\uD654 \uC2DC\uC791`
        );
        const availBytes = getAvailableDiskBytesForDir(workDir);
        const preSummary = await dequantizeSafetensorsInt8ToBf16(inputAbsPath, dequantTmpPath, {
          inspection,
          availableDiskBytes: availBytes,
          signal: ac.signal,
          onProgress: (p) => {
            const mapped = Math.min(50, Math.max(5, Math.round(p.percent * 0.5)));
            this.setStage(job, "dequantizing", mapped, p.status);
          }
        });
        pushLog(
          `INT8 \u2192 BF16 \uC5ED\uC591\uC790\uD654 \uC644\uB8CC (${preSummary.int8TensorCount}\uAC1C \uD150\uC11C, ${preSummary.detectedFormats.join(", ")})`
        );
        this.setStage(
          job,
          "quantizing",
          50,
          `\uC5ED\uC591\uC790\uD654 \uC644\uB8CC \u2014 GGUF(${normalized.label}) \uC591\uC790\uD654 \uBCC0\uD658 \uC2DC\uC791`
        );
      } else {
        this.setStage(job, "quantizing", 8, `GGUF(${normalized.label}) \uC591\uC790\uD654 \uBCC0\uD658 \uC2DC\uC791: ${job.sourceFileName}`);
      }
      if (ac.signal.aborted) throw new DequantCancelledError();
      const { binary, prefix, env } = this.resolveSdCliBinary();
      const threads = typeof req.threads === "number" && Number.isFinite(req.threads) && req.threads > 0 ? Math.min(32, Math.max(1, Math.round(req.threads))) : Math.min(16, Math.max(2, this.deps.getRecommendedThreads() || Math.max(2, Math.floor(os2.cpus().length / 2))));
      const effRules = typeof req.tensorTypeRules === "string" && req.tensorTypeRules.trim() ? req.tensorTypeRules.trim() : buildDefaultSdConvertTensorRules(normalized);
      const args = [
        ...prefix,
        "-M",
        "convert",
        "-m",
        effectiveInputPath,
        "--type",
        normalized.cliType,
        "-o",
        tmpOutPath,
        "-t",
        String(threads)
      ];
      if (effRules) {
        args.push("--tensor-type-rules", effRules);
      }
      this.deps.log(`sd-cli GGUF \uBCC0\uD658 \uC2E4\uD589: ${binary} ${args.join(" ")}`);
      await new Promise((resolve, reject) => {
        const child = spawn(binary, args, {
          cwd: workDir,
          env,
          windowsHide: true,
          stdio: ["ignore", "pipe", "pipe"]
        });
        this.activeChild = child;
        const handleData = (chunk) => {
          const text = chunk.toString("utf8");
          const parts = text.split(/[\r\n]+/);
          for (const rawLine of parts) {
            const line2 = rawLine.trim();
            if (!line2) continue;
            pushLog(line2);
            const rawPct = parseSdConvertPercent(line2);
            const mappedPct = rawPct >= 0 ? needsInt8Preprocess ? Math.min(98, 50 + Math.round(rawPct * 0.48)) : Math.min(98, Math.max(8, Math.round(rawPct * 0.96))) : void 0;
            if (mappedPct !== void 0 || /convert|tensor|quant|saving|writing|error|warn/i.test(line2)) {
              this.setStage(job, "quantizing", mappedPct, `GGUF \uC591\uC790\uD654 \uBCC0\uD658 \uC911: ${line2.slice(0, 140)}`);
            }
          }
        };
        child.stdout?.on("data", handleData);
        child.stderr?.on("data", handleData);
        const onAbort = () => {
          void killProcessTree(child);
        };
        ac.signal.addEventListener("abort", onAbort, { once: true });
        child.once("error", (err) => {
          ac.signal.removeEventListener("abort", onAbort);
          if (this.activeChild === child) this.activeChild = null;
          reject(err);
        });
        child.once("close", (code, signalName) => {
          ac.signal.removeEventListener("abort", onAbort);
          if (this.activeChild === child) this.activeChild = null;
          if (ac.signal.aborted) {
            reject(new DequantCancelledError("GGUF \uC591\uC790\uD654 \uBCC0\uD658\uC774 \uCDE8\uC18C\uB418\uC5C8\uC2B5\uB2C8\uB2E4."));
            return;
          }
          if (code !== 0) {
            const tail = logs.slice(-6).join(" | ");
            reject(
              new Error(
                `GGUF \uC591\uC790\uD654 \uBCC0\uD658 \uC2E4\uD328 (\uCF54\uB4DC ${code ?? signalName ?? "unknown"})${tail ? `: ${tail}` : ""}`
              )
            );
            return;
          }
          resolve();
        });
      });
      if (ac.signal.aborted) throw new DequantCancelledError("GGUF \uC591\uC790\uD654 \uBCC0\uD658\uC774 \uCDE8\uC18C\uB418\uC5C8\uC2B5\uB2C8\uB2E4.");
      this.setStage(job, "verifying", 98, "\uC0DD\uC131\uB41C GGUF \uD30C\uC77C \uBB34\uACB0\uC131 \uAC80\uC99D \uC911...");
      if (!validateConvertedGgufFile(tmpOutPath, minValidBytes)) {
        throw new Error("\uBCC0\uD658\uB41C GGUF \uCD9C\uB825 \uD30C\uC77C\uC774 \uBE44\uC5B4 \uC788\uAC70\uB098 GGUF \uD5E4\uB354 \uAC80\uC99D\uC5D0 \uC2E4\uD328\uD588\uC2B5\uB2C8\uB2E4.");
      }
      if (existsSync6(outputPath)) {
        rmSync2(outputPath, { force: true });
      }
      renameSync2(tmpOutPath, outputPath);
      if (req.deleteSource && path6.resolve(inputAbsPath) !== path6.resolve(outputPath)) {
        if (validateConvertedGgufFile(outputPath, minValidBytes)) {
          try {
            const freed = statSync6(inputAbsPath).size;
            rmSync2(inputAbsPath, { force: true });
            job.sourceDeleted = true;
            job.freedSourceBytes = freed;
          } catch (delErr) {
            this.deps.log(
              `\uBCC0\uD658 \uD6C4 \uC6D0\uBCF8 \uD30C\uC77C \uC0AD\uC81C \uAC74\uB108\uB700 (${job.sourceFileName}): ${delErr instanceof Error ? delErr.message : String(delErr)}`
            );
          }
        }
      }
      this.setStage(job, "rescanning", 99, "PC \uBAA8\uB378 \uBAA9\uB85D\uC5D0 \uC0C8 GGUF\uB97C \uBC18\uC601\uD558\uB294 \uC911...");
      const finalEntry = this.rescanAndFindOutput(outputPath);
      this.finalizeSuccess(job, outputPath, finalEntry);
      this.deps.log(
        `GGUF \uBCC0\uD658 \uC644\uB8CC: ${job.sourceFileName} \u2192 ${job.outputFileName} (${normalized.label}, ${(job.outputSizeBytes / (1024 * 1024)).toFixed(1)} MB)`
      );
    } catch (err) {
      const cancelled = ac.signal.aborted || err instanceof DequantCancelledError;
      job.finishedAt = Date.now();
      job.elapsedMs = job.startedAt ? job.finishedAt - job.startedAt : 0;
      if (cancelled) {
        job.status = "cancelled";
        this.setStage(job, "cancelled", job.percent, "GGUF \uC591\uC790\uD654 \uBCC0\uD658\uC774 \uCDE8\uC18C\uB418\uC5C8\uC2B5\uB2C8\uB2E4.");
        job.error = null;
      } else {
        const msg = err instanceof Error ? err.message : String(err);
        job.status = "error";
        this.setStage(job, "error", job.percent, msg);
        job.error = msg;
      }
    } finally {
      if (dequantTmpPath && existsSync6(dequantTmpPath)) {
        try {
          rmSync2(dequantTmpPath, { force: true });
        } catch {
        }
      }
      if (existsSync6(tmpOutPath)) {
        try {
          rmSync2(tmpOutPath, { force: true });
        } catch {
        }
      }
      if (this.activeAbort === ac) this.activeAbort = null;
      if (this.activeJob?.id === job.id) {
        this.latestJob = { ...job };
        this.activeJob = null;
      }
    }
  }
  rescanAndFindOutput(outputPath) {
    const freshCatalog = this.deps.rescanModels();
    const normOut = process.platform === "win32" ? path6.resolve(outputPath).toLowerCase() : path6.resolve(outputPath);
    return freshCatalog.models.find((m) => {
      const cand = process.platform === "win32" ? path6.resolve(m.absolutePath).toLowerCase() : path6.resolve(m.absolutePath);
      return cand === normOut;
    }) ?? null;
  }
  finalizeSuccess(job, outputPath, entry) {
    const outStat = existsSync6(outputPath) ? statSync6(outputPath) : null;
    job.outputModelId = entry?.id || "";
    job.outputDisplayName = entry?.displayName || path6.basename(outputPath, ".gguf");
    job.outputFileName = entry?.filename || path6.basename(outputPath);
    job.outputRelativePath = entry?.relativePath || job.outputFileName;
    job.outputSizeBytes = entry?.sizeBytes || outStat?.size || 0;
    job.status = "done";
    job.error = null;
    job.finishedAt = Date.now();
    job.elapsedMs = job.startedAt ? job.finishedAt - job.startedAt : 0;
    const deletedNote = job.sourceDeleted ? " \xB7 \uC6D0\uBCF8 \uC815\uB9AC\uB428" : "";
    this.setStage(
      job,
      "done",
      100,
      `GGUF(${job.weightType}) \uBCC0\uD658 \uC644\uB8CC: ${job.outputFileName}${deletedNote}`
    );
  }
};

// src/modelHubDownloadManager.ts
var MAX_REDIRECTS = 8;
var CATEGORY_DIR_MAP = {
  checkpoints: { configKey: "checkpoint_dirs", subdir: "checkpoints" },
  diffusion_models: { configKey: "diffusion_dirs", subdir: "diffusion_models" },
  loras: { configKey: "lora_dirs", subdir: "loras" },
  vae: { configKey: "vae_dirs", subdir: "vae" },
  text_encoders: { configKey: "text_encoder_dirs", subdir: "text_encoders" },
  upscalers: { configKey: "upscaler_dirs", subdir: "upscale_models" },
  llm: { configKey: "llm_dirs", subdir: "llm" },
  draft_mtp: { configKey: "draft_mtp_dirs", subdir: "draft_mtp" }
};
function normalizeDownloadCategory(raw) {
  const low = String(raw || "").trim().toLowerCase();
  if (low === "diffusion_models" || low === "sd_dit" || low === "dit" || low === "unet") {
    return "diffusion_models";
  }
  if (low === "loras" || low === "lora" || low === "sd_lora") return "loras";
  if (low === "vae" || low === "sd_vae") return "vae";
  if (low === "text_encoders" || low === "encoders" || low === "encoder" || low === "sd_encoder" || low === "clip" || low === "mmproj") {
    return "text_encoders";
  }
  if (low === "upscalers" || low === "upscaler" || low === "sd_upscaler" || low === "upscale_models") {
    return "upscalers";
  }
  if (low === "draft_mtp" || low === "draft" || low === "mtp") return "draft_mtp";
  if (low === "llm" || low === "llm_models") return "llm";
  return "checkpoints";
}
function sanitizeDownloadFileName(raw) {
  const base = path7.basename(String(raw || "").trim().replace(/\\/g, "/"));
  const cleaned = base.replace(/[\u0000-\u001f<>:"/\\|?*]+/g, "_").replace(/^\.+/, "").trim();
  if (!cleaned || cleaned === "." || cleaned === "..") {
    return "model.safetensors";
  }
  return cleaned;
}
function isLoopbackHost(hostname) {
  const h = hostname.toLowerCase();
  return h === "127.0.0.1" || h === "localhost" || h === "::1" || h === "[::1]";
}
function isTrustedModelHubDownloadUrl(rawUrl) {
  let u;
  try {
    u = new URL(rawUrl);
  } catch {
    return false;
  }
  const allowLoopback = process.env.RONA_MODEL_DOWNLOAD_ALLOW_LOOPBACK === "1";
  if (u.protocol === "http:") {
    return allowLoopback && isLoopbackHost(u.hostname);
  }
  if (u.protocol !== "https:") return false;
  const host = u.hostname.toLowerCase();
  if (allowLoopback && isLoopbackHost(host)) return true;
  if (host === "huggingface.co" || host.endsWith(".huggingface.co") || host === "hf.co" || host.endsWith(".hf.co") || host === "civitai.com" || host.endsWith(".civitai.com") || host === "github.com" || host === "objects.githubusercontent.com" || host === "release-assets.githubusercontent.com" || host === "github-releases.githubusercontent.com") {
    return true;
  }
  return false;
}
function isRedirectUrlSafe(rawUrl) {
  let u;
  try {
    u = new URL(rawUrl);
  } catch {
    return false;
  }
  const allowLoopback = process.env.RONA_MODEL_DOWNLOAD_ALLOW_LOOPBACK === "1";
  if (u.protocol === "http:") {
    return allowLoopback && isLoopbackHost(u.hostname);
  }
  if (u.protocol !== "https:") return false;
  const h = u.hostname.replace(/^\[|\]$/g, "").toLowerCase();
  if (!h) return false;
  if (!allowLoopback && (isLoopbackHost(h) || h === "::" || h.endsWith(".local") || h.endsWith(".internal") || /^0\.|^10\.|^100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.|^127\.|^192\.168\.|^172\.(1[6-9]|2\d|3[01])\.|^169\.254\./.test(h) || /^::ffff:/i.test(h) || /^f[cd][0-9a-f]{2}:/i.test(h) || /^fe[89ab][0-9a-f]?:/i.test(h))) {
    return false;
  }
  return true;
}
async function fetchFollowingRedirectsWithIsolatedAuth(initialUrl, authHeaderValue, signal) {
  const initialOrigin = new URL(initialUrl).origin;
  let currentUrl = initialUrl;
  for (let hop = 0; hop <= MAX_REDIRECTS; hop += 1) {
    const curOrigin = new URL(currentUrl).origin;
    const headers = {
      "User-Agent": "RONA-Desktop-ModelHub/1.0"
    };
    if (authHeaderValue && curOrigin === initialOrigin) {
      headers.Authorization = authHeaderValue;
    }
    const res = await fetch(currentUrl, {
      method: "GET",
      headers,
      redirect: "manual",
      signal
    });
    if (res.status >= 300 && res.status < 400) {
      const loc = res.headers.get("location");
      if (!loc) return res;
      const nextUrl = new URL(loc, currentUrl).toString();
      if (!isRedirectUrlSafe(nextUrl)) {
        throw new Error("\uD5C8\uC6A9\uB418\uC9C0 \uC54A\uC740 \uB2E4\uC6B4\uB85C\uB4DC \uB9AC\uB514\uB809\uC158 \uB300\uC0C1\uC774 \uCC28\uB2E8\uB418\uC5C8\uC2B5\uB2C8\uB2E4.");
      }
      currentUrl = nextUrl;
      continue;
    }
    return res;
  }
  throw new Error("\uB2E4\uC6B4\uB85C\uB4DC \uB9AC\uB514\uB809\uC158 \uD69F\uC218\uAC00 \uB108\uBB34 \uB9CE\uC2B5\uB2C8\uB2E4.");
}
var ModelHubDownloadManager = class {
  constructor(deps) {
    this.deps = deps;
  }
  activeJob = null;
  latestJob = null;
  activeAbort = null;
  isBusy() {
    return Boolean(
      this.activeJob && (this.activeJob.status === "queued" || this.activeJob.status === "downloading")
    );
  }
  getStatus() {
    return {
      busy: this.isBusy(),
      active: this.activeJob ? { ...this.activeJob } : null,
      latest: this.latestJob ? { ...this.latestJob } : null
    };
  }
  resolveTargetDir(category) {
    const cfg = this.deps.getConfig();
    const spec = CATEGORY_DIR_MAP[category];
    const configuredDirs = cfg[spec.configKey] ?? [];
    for (const d of configuredDirs) {
      const norm = normalizeFsPath(d);
      if (norm) {
        mkdirSync3(norm, { recursive: true });
        return norm;
      }
    }
    const comfy = normalizeFsPath(cfg.comfyui_models_root);
    if (comfy) {
      const sub = path7.join(comfy, spec.subdir);
      mkdirSync3(sub, { recursive: true });
      return sub;
    }
    const defaultDir = normalizeFsPath(path7.join(appRoot(), "models", spec.subdir));
    mkdirSync3(defaultDir, { recursive: true });
    this.deps.applyConfig({
      [spec.configKey]: [...configuredDirs, defaultDir]
    });
    return defaultDir;
  }
  startDownload(req) {
    if (this.isBusy()) {
      throw new Error("\uC774\uBBF8 \uB2E4\uB978 \uBAA8\uB378\uC744 \uB2E4\uC6B4\uB85C\uB4DC\uD558\uB294 \uC911\uC785\uB2C8\uB2E4.");
    }
    const rawUrl = String(req.url || "").trim();
    if (!rawUrl || !isTrustedModelHubDownloadUrl(rawUrl)) {
      throw new Error("\uD5C8\uC6A9\uB41C \uACF5\uC2DD \uBAA8\uB378 \uD5C8\uBE0C(HTTPS) \uB2E4\uC6B4\uB85C\uB4DC \uC8FC\uC18C\uAC00 \uC544\uB2D9\uB2C8\uB2E4.");
    }
    const fileName = sanitizeDownloadFileName(req.fileName || "");
    const category = normalizeDownloadCategory(req.category);
    const autoConvert = Boolean(
      req.autoConvertGguf && (category === "checkpoints" || category === "diffusion_models") && isConvertibleCheckpointFilename(fileName)
    );
    const normWt = autoConvert ? normalizeSdConvertWeightType(req.convertWeightType || "q8_0") : null;
    if (autoConvert && !normWt) {
      throw new Error(`\uC9C0\uC6D0\uD558\uC9C0 \uC54A\uB294 GGUF \uC591\uC790\uD654 \uB4F1\uAE09\uC785\uB2C8\uB2E4: ${String(req.convertWeightType || "")}`);
    }
    const displayName = String(req.displayName || "").trim() || path7.basename(fileName, path7.extname(fileName));
    const job = {
      id: `pcmdl-${randomUUID2().slice(0, 12)}`,
      status: "downloading",
      fileName,
      displayName,
      category,
      downloadedBytes: 0,
      totalBytes: 0,
      percent: 0,
      speedBytesPerSec: 0,
      savedModelId: "",
      savedRelativePath: "",
      savedSizeBytes: 0,
      autoConvertGguf: autoConvert,
      convertWeightType: normWt?.label || "",
      deleteSourceAfterConvert: Boolean(req.deleteSourceAfterConvert),
      convertJobId: "",
      convertError: null,
      message: `${fileName} \uB2E4\uC6B4\uB85C\uB4DC\uB97C \uC2DC\uC791\uD558\uB294 \uC911...`,
      error: null,
      createdAt: Date.now(),
      startedAt: Date.now(),
      finishedAt: null
    };
    this.activeJob = job;
    this.latestJob = job;
    const ac = new AbortController();
    this.activeAbort = ac;
    void this.runDownload(job, rawUrl, req, ac).catch((err) => {
      this.deps.log(`PC \uBAA8\uB378 \uB2E4\uC6B4\uB85C\uB4DC \uC608\uC678: ${err instanceof Error ? err.message : String(err)}`);
    });
    return { ...job };
  }
  cancelDownload() {
    if (!this.activeJob || this.activeJob.status !== "queued" && this.activeJob.status !== "downloading") {
      return { ok: true, cancelled: false, job: this.latestJob ? { ...this.latestJob } : null };
    }
    this.activeAbort?.abort();
    return { ok: true, cancelled: true, job: { ...this.activeJob } };
  }
  async runDownload(job, rawUrl, req, ac) {
    const targetDir = this.resolveTargetDir(job.category);
    const finalPath = path7.join(targetDir, job.fileName);
    const partPath = path7.join(targetDir, `.${job.fileName}.${job.id}.part`);
    try {
      const token = String(req.authToken || "").trim();
      const authHeader = token ? `Bearer ${token}` : "";
      const res = await fetchFollowingRedirectsWithIsolatedAuth(rawUrl, authHeader, ac.signal);
      if (!res.ok || !res.body) {
        job.httpStatus = res.status;
        if (res.status === 401 || res.status === 403) {
          throw new Error(`\uC811\uADFC \uD1A0\uD070\uC774 \uD544\uC694\uD55C \uBAA8\uB378\uC785\uB2C8\uB2E4 (HTTP ${res.status}). \uC124\uC815\uC5D0\uC11C \uD1A0\uD070\uC744 \uD655\uC778\uD574 \uC8FC\uC138\uC694.`);
        }
        throw new Error(`\uBAA8\uB378 \uB2E4\uC6B4\uB85C\uB4DC \uC2E4\uD328 (HTTP ${res.status} ${res.statusText})`);
      }
      const contentLen = Number(res.headers.get("content-length") || 0);
      if (Number.isFinite(contentLen) && contentLen > 0) {
        job.totalBytes = contentLen;
      }
      const out = createWriteStream2(partPath);
      const nodeStream = Readable2.fromWeb(
        res.body
      );
      let lastTickAt = Date.now();
      let lastTickBytes = 0;
      await new Promise((resolve, reject) => {
        const cleanup = () => {
          nodeStream.destroy();
          out.destroy();
        };
        const onAbort = () => {
          cleanup();
          reject(new DOMException("Aborted", "AbortError"));
        };
        if (ac.signal.aborted) {
          onAbort();
          return;
        }
        ac.signal.addEventListener("abort", onAbort, { once: true });
        nodeStream.on("data", (chunk) => {
          job.downloadedBytes += chunk.length;
          if (job.totalBytes > 0) {
            job.percent = Math.min(99, Math.round(job.downloadedBytes * 100 / job.totalBytes));
          }
          const now = Date.now();
          const dt = now - lastTickAt;
          if (dt >= 400) {
            job.speedBytesPerSec = Math.round((job.downloadedBytes - lastTickBytes) * 1e3 / dt);
            lastTickAt = now;
            lastTickBytes = job.downloadedBytes;
          }
          job.message = `\uB2E4\uC6B4\uB85C\uB4DC \uC911: ${job.fileName}${job.totalBytes > 0 ? ` (${job.percent}%)` : ""}`;
        });
        nodeStream.on("error", (err) => {
          ac.signal.removeEventListener("abort", onAbort);
          out.destroy();
          reject(err);
        });
        out.on("error", (err) => {
          ac.signal.removeEventListener("abort", onAbort);
          nodeStream.destroy();
          reject(err);
        });
        out.on("finish", () => {
          ac.signal.removeEventListener("abort", onAbort);
          resolve();
        });
        nodeStream.pipe(out);
      });
      if (ac.signal.aborted) {
        throw new DOMException("Aborted", "AbortError");
      }
      if (job.totalBytes > 0 && job.downloadedBytes < job.totalBytes) {
        throw new Error(`\uB2E4\uC6B4\uB85C\uB4DC\uAC00 \uC644\uB8CC\uB418\uC9C0 \uC54A\uC558\uC2B5\uB2C8\uB2E4 (${job.downloadedBytes} / ${job.totalBytes} bytes).`);
      }
      if (existsSync7(finalPath)) {
        rmSync3(finalPath, { force: true });
      }
      renameSync3(partPath, finalPath);
      const finalStat = statSync7(finalPath);
      job.savedSizeBytes = finalStat.size;
      job.downloadedBytes = finalStat.size;
      job.totalBytes = Math.max(job.totalBytes, finalStat.size);
      job.percent = 100;
      const freshCatalog = this.deps.rescanModels();
      const normFinal = process.platform === "win32" ? path7.resolve(finalPath).toLowerCase() : path7.resolve(finalPath);
      const matched = freshCatalog.models.find((m) => {
        const cand = process.platform === "win32" ? path7.resolve(m.absolutePath).toLowerCase() : path7.resolve(m.absolutePath);
        return cand === normFinal;
      });
      job.savedModelId = matched?.id || "";
      job.savedRelativePath = matched?.relativePath || job.fileName;
      if (job.autoConvertGguf) {
        try {
          const converter = this.deps.getSdConverter();
          const convJob = converter.startConversion({
            modelId: job.savedModelId || void 0,
            internalAbsolutePath: finalPath,
            internalCategory: job.category,
            weightType: job.convertWeightType || "q8_0",
            deleteSource: job.deleteSourceAfterConvert
          });
          job.convertJobId = convJob.id;
          job.status = "done";
          job.message = `\uB2E4\uC6B4\uB85C\uB4DC \uC644\uB8CC \u2014 GGUF(${job.convertWeightType}) \uC790\uB3D9 \uBCC0\uD658\uC744 \uC2DC\uC791\uD588\uC2B5\uB2C8\uB2E4.`;
        } catch (convErr) {
          const cMsg = convErr instanceof Error ? convErr.message : String(convErr);
          job.convertError = cMsg;
          job.status = "done";
          job.message = `\uB2E4\uC6B4\uB85C\uB4DC \uC644\uB8CC (${job.fileName}) \xB7 \uC790\uB3D9 GGUF \uBCC0\uD658 \uAC74\uB108\uB700: ${cMsg}`;
        }
      } else {
        job.status = "done";
        job.message = `\uB2E4\uC6B4\uB85C\uB4DC \uBC0F \uBAA8\uB378 \uB4F1\uB85D \uC644\uB8CC: ${job.fileName}`;
      }
      job.finishedAt = Date.now();
      this.deps.log(
        `PC \uBAA8\uB378 \uD5C8\uBE0C \uB2E4\uC6B4\uB85C\uB4DC \uC644\uB8CC: ${job.fileName} (${(job.savedSizeBytes / (1024 * 1024)).toFixed(1)} MB, id=${job.savedModelId || "unindexed"}${job.convertJobId ? `, convertJobId=${job.convertJobId}` : ""})`
      );
    } catch (err) {
      if (existsSync7(partPath)) {
        try {
          rmSync3(partPath, { force: true });
        } catch {
        }
      }
      const isAbort = ac.signal.aborted || err instanceof Error && err.name === "AbortError";
      job.finishedAt = Date.now();
      if (isAbort) {
        job.status = "cancelled";
        job.message = "\uB2E4\uC6B4\uB85C\uB4DC\uAC00 \uCDE8\uC18C\uB418\uC5C8\uC73C\uBA70 \uC784\uC2DC \uD30C\uC77C\uC744 \uC815\uB9AC\uD588\uC2B5\uB2C8\uB2E4.";
        job.error = null;
      } else {
        const msg = err instanceof Error ? err.message : String(err);
        job.status = "error";
        job.error = msg;
        job.message = msg;
      }
    } finally {
      if (this.activeAbort === ac) this.activeAbort = null;
      if (this.activeJob?.id === job.id) {
        this.latestJob = { ...job };
        this.activeJob = null;
      }
    }
  }
};

// src/syncStore.ts
import { createHash as createHash3 } from "node:crypto";
import {
  copyFileSync,
  createReadStream as createReadStream2,
  createWriteStream as createWriteStream3,
  existsSync as existsSync8,
  mkdirSync as mkdirSync4,
  readdirSync as readdirSync3,
  readFileSync as readFileSync3,
  renameSync as renameSync4,
  statSync as statSync8,
  unlinkSync as unlinkSync2,
  writeFileSync as writeFileSync3
} from "node:fs";
import path8 from "node:path";
var SHA256_RE = /^[a-f0-9]{64}$/;
function isPlainObj(v) {
  return Boolean(v) && typeof v === "object" && !Array.isArray(v);
}
var FORBIDDEN_RECORD_IDS = /* @__PURE__ */ new Set(["__proto__", "constructor", "prototype"]);
function createNullBucket() {
  return /* @__PURE__ */ Object.create(null);
}
function emptyRecordsMap() {
  return {
    characters: createNullBucket(),
    chats: createNullBucket(),
    ltm: createNullBucket(),
    presets: createNullBucket(),
    galleryMeta: createNullBucket(),
    risuData: createNullBucket(),
    secrets: createNullBucket()
  };
}
function mergeSecretsPayload(existingPayload, incomingPayload, existingUpdatedAt, incomingUpdatedAt) {
  const readEntries = (raw, fallbackTs) => {
    const out = {};
    if (!isPlainObj(raw)) return out;
    const src = isPlainObj(raw.entries) ? raw.entries : raw;
    for (const [key, item] of Object.entries(src)) {
      const k = key.trim();
      if (!k || k === "kind" || k === "entries") continue;
      if (typeof item === "string") {
        const val2 = item.trim();
        if (val2) out[k] = { value: val2, updatedAt: fallbackTs };
        continue;
      }
      if (!isPlainObj(item)) continue;
      const val = typeof item.value === "string" ? item.value.trim() : "";
      const ts = typeof item.updatedAt === "number" && Number.isFinite(item.updatedAt) && item.updatedAt > 0 ? Math.round(item.updatedAt) : fallbackTs;
      const clearedAt = typeof item.clearedAt === "number" && Number.isFinite(item.clearedAt) && item.clearedAt > 0 ? Math.round(item.clearedAt) : void 0;
      out[k] = clearedAt ? { value: val, updatedAt: ts, clearedAt } : { value: val, updatedAt: ts };
    }
    return out;
  };
  const ex = readEntries(existingPayload, existingUpdatedAt);
  const inc = readEntries(incomingPayload, incomingUpdatedAt);
  const keys = /* @__PURE__ */ new Set([...Object.keys(ex), ...Object.keys(inc)]);
  const merged = {};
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
  return { kind: "api_secrets_v1", entries: merged };
}
var LEGACY_MSG_ID_TS_RE = /^msg-(\d{13})(?:[-_].*)?$/;
var MIN_LEGACY_TS_MS = 15778368e5;
var MAX_LEGACY_TS_MS = 41024448e5;
function inferLegacyMessageIdTimestampMs(id) {
  if (typeof id !== "string") return 0;
  const m = LEGACY_MSG_ID_TS_RE.exec(id.trim());
  if (!m) return 0;
  const parsed = Number(m[1]);
  if (!Number.isFinite(parsed) || parsed < MIN_LEGACY_TS_MS || parsed > MAX_LEGACY_TS_MS) {
    return 0;
  }
  return parsed;
}
function messageTimestamp(m, fallbackIndex) {
  for (const k of ["timestamp", "createdAt", "updatedAt"]) {
    const v = m[k];
    if (typeof v === "number" && Number.isFinite(v)) return v;
    if (typeof v === "string" && v.trim()) {
      const parsed = Date.parse(v);
      if (Number.isFinite(parsed)) return parsed;
    }
  }
  const inferred = inferLegacyMessageIdTimestampMs(m.id);
  if (inferred > 0) return inferred;
  return fallbackIndex;
}
function messageUpdatedAt(m) {
  for (const k of ["updatedAt", "deletedAt", "timestamp", "createdAt"]) {
    const v = m[k];
    if (typeof v === "number" && Number.isFinite(v)) return v;
    if (typeof v === "string" && v.trim()) {
      const parsed = Date.parse(v);
      if (Number.isFinite(parsed)) return parsed;
    }
  }
  return inferLegacyMessageIdTimestampMs(m.id);
}
function isGreetingLikeMessage(m) {
  const role = typeof m.role === "string" ? m.role : "";
  if (role !== "assistant") return false;
  const id = typeof m.id === "string" ? m.id : "";
  const createdAt = typeof m.createdAt === "string" ? m.createdAt.trim() : "";
  return id.startsWith("init-") || createdAt === "\uC2DC\uC791" || typeof m.greetingIndex === "number" && Number.isFinite(m.greetingIndex);
}
function dedupeGreetingMessages(messages) {
  const out = [];
  const seenGreetingContents = /* @__PURE__ */ new Set();
  for (const m of messages) {
    const role = typeof m.role === "string" ? m.role : "";
    const normContent = typeof m.content === "string" ? m.content.trim() : "";
    const greetingLike = isGreetingLikeMessage(m);
    if (greetingLike && normContent) {
      if (seenGreetingContents.has(normContent)) continue;
      seenGreetingContents.add(normContent);
    }
    const prev = out[out.length - 1];
    if (prev && role === "assistant" && prev.role === "assistant" && normContent && typeof prev.content === "string" && prev.content.trim() === normContent && (greetingLike || isGreetingLikeMessage(prev))) {
      continue;
    }
    out.push(m);
  }
  return out;
}
var MAX_DELETED_MESSAGES_PER_SESSION = 500;
function readDeletedMessagesMap(payload) {
  const out = {};
  const candidates = [payload.deletedMessages];
  if (isPlainObj(payload.session)) {
    candidates.push(payload.session.deletedMessages);
  }
  for (const cand of candidates) {
    if (!isPlainObj(cand)) continue;
    for (const [rawId, rawTs] of Object.entries(cand)) {
      const id = rawId.trim();
      const ts = typeof rawTs === "number" && Number.isFinite(rawTs) && rawTs > 0 ? Math.round(rawTs) : 0;
      if (id && ts > 0) {
        out[id] = Math.max(out[id] || 0, ts);
      }
    }
  }
  return out;
}
function readClearedBeforeTs(payload) {
  const top = typeof payload.clearedBeforeTs === "number" && Number.isFinite(payload.clearedBeforeTs) && payload.clearedBeforeTs > 0 ? Math.round(payload.clearedBeforeTs) : 0;
  const nested = isPlainObj(payload.session) && typeof payload.session.clearedBeforeTs === "number" && Number.isFinite(payload.session.clearedBeforeTs) && payload.session.clearedBeforeTs > 0 ? Math.round(payload.session.clearedBeforeTs) : 0;
  return Math.max(top, nested);
}
function trimDeletedMessagesMap(map, maxEntries = MAX_DELETED_MESSAGES_PER_SESSION) {
  const entries = Object.entries(map).filter(
    ([id, ts]) => Boolean(id) && typeof ts === "number" && Number.isFinite(ts) && ts > 0
  );
  if (entries.length <= maxEntries) {
    return Object.fromEntries(entries);
  }
  entries.sort((a, b) => b[1] - a[1]);
  return Object.fromEntries(entries.slice(0, maxEntries));
}
function canChatPayloadsBeIdentical(a, b) {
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
        if (aLast.id !== bLast.id || aLast.updatedAt !== bLast.updatedAt || aLast.content !== bLast.content) {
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
function mergeChatPayload(existingPayload, incomingPayload, existingUpdatedAt, incomingUpdatedAt) {
  if (existingPayload === incomingPayload) {
    return existingPayload;
  }
  if (!isPlainObj(existingPayload) || !isPlainObj(incomingPayload)) {
    return incomingUpdatedAt >= existingUpdatedAt ? incomingPayload : existingPayload;
  }
  const exMsgs = Array.isArray(existingPayload.messages) ? existingPayload.messages : null;
  const inMsgs = Array.isArray(incomingPayload.messages) ? incomingPayload.messages : null;
  const baseMeta = incomingUpdatedAt >= existingUpdatedAt ? { ...existingPayload, ...incomingPayload } : { ...incomingPayload, ...existingPayload };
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
  const byId = /* @__PURE__ */ new Map();
  let orderCounter = 0;
  const ingest = (list) => {
    if (!list) return;
    let anonIndex = 0;
    for (const raw of list) {
      if (!isPlainObj(raw)) continue;
      let id = typeof raw.id === "string" && raw.id.trim() ? raw.id.trim() : "";
      if (!id) {
        const rolePart = typeof raw.role === "string" ? raw.role.trim() : "msg";
        const tsPart = messageTimestamp(raw, 0);
        const textPart = typeof raw.text === "string" ? raw.text.slice(0, 48) : typeof raw.content === "string" ? raw.content.slice(0, 48) : "";
        const digest = createHash3("sha1").update(`${rolePart}|${tsPart}|${textPart}`).digest("hex").slice(0, 12);
        id = `anon-${digest}-${anonIndex++}`;
      }
      const prev = byId.get(id);
      if (!prev) {
        byId.set(id, { msg: { ...raw, id }, order: orderCounter++ });
        continue;
      }
      const prevTs = messageUpdatedAt(prev.msg);
      const nextTs = messageUpdatedAt(raw);
      const prevDeleted = typeof prev.msg.deletedAt === "number" && prev.msg.deletedAt > 0 ? prev.msg.deletedAt : 0;
      const nextDeleted = typeof raw.deletedAt === "number" && raw.deletedAt > 0 ? raw.deletedAt : 0;
      if (nextDeleted > prevDeleted && nextDeleted >= prevTs) {
        byId.set(id, { msg: { ...prev.msg, ...raw, id }, order: prev.order });
      } else if (nextTs >= prevTs && !(prevDeleted > nextTs)) {
        byId.set(id, { msg: { ...prev.msg, ...raw, id }, order: prev.order });
      }
    }
  };
  ingest(exMsgs);
  ingest(inMsgs);
  const surviving = [];
  for (const [id, entry] of byId.entries()) {
    const msgTs = messageUpdatedAt(entry.msg) || messageTimestamp(entry.msg, 0);
    const delTs = mergedDeletedMessages[id] || 0;
    if (delTs > 0) {
      if (delTs >= msgTs) {
        continue;
      }
      delete mergedDeletedMessages[id];
    }
    if (mergedClearedBeforeTs > 0 && !isGreetingLikeMessage(entry.msg) && msgTs > 0 && msgTs <= mergedClearedBeforeTs) {
      continue;
    }
    surviving.push(entry);
  }
  const mergedMessages = dedupeGreetingMessages(
    surviving.sort((a, b) => {
      const ta = messageTimestamp(a.msg, a.order);
      const tb = messageTimestamp(b.msg, b.order);
      if (ta !== tb) return ta - tb;
      return a.order - b.order;
    }).map((entry) => entry.msg)
  );
  const trimmedDeleted = trimDeletedMessagesMap(mergedDeletedMessages);
  const hasDeleted = Object.keys(trimmedDeleted).length > 0;
  const out = {
    ...baseMeta,
    messages: mergedMessages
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
    const nextSession = { ...out.session };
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
function strField(obj, key) {
  const v = obj[key];
  return typeof v === "string" ? v.trim() : "";
}
function isDefaultPersonaData(data) {
  const name = strField(data, "name");
  const memo = strField(data, "memo");
  const desc = strField(data, "description");
  const isDefaultName = name === "" || name === "\uC0AC\uC6A9\uC790" || name === "User";
  const isDefaultMemo = memo === "" || memo === "\uAE30\uBCF8 \uD504\uB85C\uD544" || memo === "Default Profile";
  return isDefaultName && isDefaultMemo && !desc;
}
function isDefaultCharacterData(id, data) {
  const charId = strField(data, "id") || (id.startsWith("char:") ? id.slice(5) : id);
  const name = strField(data, "name");
  if (charId === "char-aria-01" || name === "\uC544\uB9AC\uC544 (\uC0D8\uD50C \uCE90\uB9AD\uD130)") {
    const desc = strField(data, "description");
    const creator = strField(data, "creator");
    const subtitle = strField(data, "subtitle");
    const looksDefaultName = name === "" || name === "\uC544\uB9AC\uC544" || name === "\uC544\uB9AC\uC544 (\uC0D8\uD50C \uCE90\uB9AD\uD130)";
    const looksDefaultDesc = !desc || desc.startsWith("\uC2EC\uC57C \uB3C4\uC11C\uAD00 \uC5F4\uB78C\uC2E4\uC5D0\uC11C \uC774\uC57C\uAE30\uB97C \uB098\uB204\uB294 \uCC28\uBD84\uD558\uACE0 \uC7AC\uCE58 \uC788\uB294 \uB300\uD654 \uD30C\uD2B8\uB108");
    const looksDefaultMeta = (!creator || creator === "RONA") && (!subtitle || subtitle.includes("RisuAI \uCC44\uD305 \uD14C\uC2A4\uD2B8\uC6A9 \uAE30\uBCF8 \uCE74\uB4DC"));
    return looksDefaultName && looksDefaultDesc && looksDefaultMeta;
  }
  if (name === "\uC0C8 \uCE90\uB9AD\uD130") {
    const desc = strField(data, "description");
    const personality = strField(data, "personality");
    const scenario = strField(data, "scenario");
    const firstMessage = strField(data, "firstMessage");
    return !desc && !personality && !scenario && !firstMessage;
  }
  return false;
}
function isDefaultAgentData(id, data) {
  const agentId = strField(data, "id") || (id.startsWith("agent:") ? id.slice(6) : id);
  if (agentId !== "agent-story-assistant") return false;
  const name = strField(data, "name");
  const desc = strField(data, "description");
  return name === "\uB85C\uC5B4\uBD81\xB7\uAE30\uC5B5 \uBCF4\uC870 \uC5D0\uC774\uC804\uD2B8" && (!desc || desc.includes("\uCE90\uB9AD\uD130 \uC124\uC815\uACFC \uBB38\uB9E5\uC744 \uC815\uBC00\uD558\uAC8C \uC720\uC9C0\uD558\uB294 \uAE30\uBCF8 \uC5D0\uC774\uC804\uD2B8"));
}
function isDefaultSkillData(id, data) {
  const skillId = strField(data, "id") || (id.startsWith("skill:") ? id.slice(6) : id);
  const name = strField(data, "name");
  if (skillId === "skill-lore-keeper") {
    return name === "\uB85C\uC5B4\uBD81 \uC815\uD569\uC131 \uAC80\uC218";
  }
  if (skillId === "skill-scene-director") {
    return name === "\uC2DC\uB124\uB9C8\uD2F1 \uC7A5\uBA74 \uBB18\uC0AC";
  }
  return false;
}
var DEFAULT_HYPA_PRESET_SIGNATURES = {
  "hypa-balanced": {
    name: "\uADE0\uD615 \uC694\uC57D",
    promptPrefix: "\uB300\uD654\uC758 \uD575\uC2EC \uC0AC\uAC74, \uC778\uBB3C \uAC04 \uAC10\uC815\xB7\uAD00\uACC4 \uBCC0\uD654, \uC57D\uC18D, \uC911\uC694\uD55C \uC0AC\uC2E4\uB9CC \uAC04\uACB0\uD558\uACE0 \uC815\uD655\uD558\uAC8C \uD55C\uAD6D\uC5B4\uB85C \uC694\uC57D\uD558\uC138\uC694.",
    interval: 6,
    maxTokens: 1200
  },
  "hypa-story": {
    name: "\uC7A5\uD3B8 \uC11C\uC0AC",
    promptPrefix: "\uC7A5\uD3B8 \uC18C\uC124\uC758 \uC5F0\uC18D\uC131\uC744 \uC704\uD574 \uC7A5\uC18C\xB7\uC2DC\uAC04 \uD750\uB984, \uC778\uBB3C \uC131\uACA9/\uBE44\uBC00, \uBCF5\uC120, \uAC10\uC815\uC120 \uBCC0\uD654\uB97C \uBE60\uC9D0\uC5C6\uC774 \uAD6C\uC870\uD654\uD574 \uC694\uC57D\uD558\uC138\uC694.",
    interval: 8,
    maxTokens: 2e3
  },
  "hypa-battery": {
    name: "\uBC30\uD130\uB9AC \uC808\uC57D",
    promptPrefix: "\uC911\uC694\uD55C \uC0AC\uC2E4\uACFC \uAD00\uACC4 \uBCC0\uD654\uB9CC 2~3\uBB38\uC7A5\uC73C\uB85C \uC544\uC8FC \uAC04\uACB0\uD558\uAC8C \uC694\uC57D\uD558\uC138\uC694.",
    interval: 12,
    maxTokens: 800
  }
};
function isDefaultHypaPresetData(id, data) {
  const presetId = strField(data, "id") || (id.startsWith("hypa-preset:") ? id.slice(12) : id);
  const sig = DEFAULT_HYPA_PRESET_SIGNATURES[presetId];
  if (!sig) return false;
  const name = strField(data, "name");
  const prompt = strField(data, "summaryPrompt");
  const interval = typeof data.summaryIntervalTurns === "number" ? data.summaryIntervalTurns : sig.interval;
  const maxTokens = typeof data.maxInjectTokens === "number" ? data.maxInjectTokens : sig.maxTokens;
  const matchesName = !name || name === sig.name;
  const matchesPrompt = !prompt || prompt === sig.promptPrefix;
  return matchesName && matchesPrompt && interval === sig.interval && maxTokens === sig.maxTokens;
}
function isUnmodifiedDefaultPlaceholderRecord(namespace, id, payload) {
  if (!isPlainObj(payload)) return false;
  const kind = strField(payload, "kind");
  const data = isPlainObj(payload.data) ? payload.data : payload;
  if (namespace === "characters") {
    if (kind === "persona" || id.startsWith("persona:")) {
      return isDefaultPersonaData(data);
    }
    if (kind === "userProfile" || id === "user-profile:active") {
      const activeId = strField(payload, "activePersonaId");
      const userName = strField(payload, "userName");
      const isDefaultActive = !activeId || activeId === "persona-default" || activeId === "default";
      const isDefaultUserName = userName === "" || userName === "\uC0AC\uC6A9\uC790" || userName === "User";
      return isDefaultActive && isDefaultUserName;
    }
    if (kind === "character" || id.startsWith("char:")) {
      return isDefaultCharacterData(id, data);
    }
  }
  if (namespace === "presets") {
    if (kind === "customAgent" || id.startsWith("agent:")) {
      return isDefaultAgentData(id, data);
    }
    if (kind === "customSkill" || id.startsWith("skill:")) {
      return isDefaultSkillData(id, data);
    }
    if (kind === "agentBindings" || id === "agent-bindings:active") {
      if (payload.explicit === true) return false;
      return !strField(payload, "activeChatAgentId") && !strField(payload, "activeWorkshopAgentId");
    }
  }
  if (namespace === "ltm") {
    if (kind === "hypaPreset" || id.startsWith("hypa-preset:")) {
      return isDefaultHypaPresetData(id, data);
    }
    if (kind === "hypaActive" || id === "hypa-settings:active") {
      if (payload.explicit === true) return false;
      const activeId = strField(payload, "activeHypaPresetId");
      return !activeId || activeId === "hypa-balanced";
    }
  }
  return false;
}
function isValidSyncNamespace(v) {
  return typeof v === "string" && SYNC_NAMESPACES.includes(v);
}
function isValidBlobHash(sha256) {
  return SHA256_RE.test((sha256 || "").trim().toLowerCase());
}
var SyncStore = class _SyncStore {
  syncDir;
  stateFile;
  blobsDir;
  state;
  listeners = /* @__PURE__ */ new Set();
  static MAX_PAYLOAD_JSON_CACHE_ENTRIES = 512;
  static MAX_PAYLOAD_JSON_CACHE_CHARS = 256 * 1024;
  payloadJsonCache = /* @__PURE__ */ new Map();
  cacheKey(ns, id) {
    return `${ns}:${id}`;
  }
  getCachedPayloadJson(ns, id, payload) {
    const key = this.cacheKey(ns, id);
    const cached = this.payloadJsonCache.get(key);
    if (cached !== void 0) {
      this.payloadJsonCache.delete(key);
      this.payloadJsonCache.set(key, cached);
      return cached;
    }
    const serialized = JSON.stringify(payload);
    this.setCachedPayloadJson(ns, id, serialized);
    return serialized;
  }
  setCachedPayloadJson(ns, id, serialized) {
    const key = this.cacheKey(ns, id);
    if (serialized.length > _SyncStore.MAX_PAYLOAD_JSON_CACHE_CHARS) {
      this.payloadJsonCache.delete(key);
      return;
    }
    if (this.payloadJsonCache.has(key)) {
      this.payloadJsonCache.delete(key);
    } else if (this.payloadJsonCache.size >= _SyncStore.MAX_PAYLOAD_JSON_CACHE_ENTRIES) {
      const oldestKey = this.payloadJsonCache.keys().next().value;
      if (oldestKey !== void 0) {
        this.payloadJsonCache.delete(oldestKey);
      }
    }
    this.payloadJsonCache.set(key, serialized);
  }
  clearCachedPayloadJson(ns, id) {
    this.payloadJsonCache.delete(this.cacheKey(ns, id));
  }
  constructor(syncDir) {
    this.syncDir = path8.resolve(syncDir);
    this.stateFile = path8.join(this.syncDir, "state.json");
    this.blobsDir = path8.join(this.syncDir, "blobs");
    mkdirSync4(this.syncDir, { recursive: true });
    mkdirSync4(this.blobsDir, { recursive: true });
    this.state = this.loadState();
  }
  loadState() {
    if (!existsSync8(this.stateFile)) {
      return {
        schemaVersion: 1,
        cursor: 0,
        lastUpdatedAt: 0,
        records: emptyRecordsMap()
      };
    }
    try {
      const parsed = JSON.parse(readFileSync3(this.stateFile, "utf8"));
      const records = emptyRecordsMap();
      if (parsed.records && typeof parsed.records === "object") {
        for (const ns of SYNC_NAMESPACES) {
          const bucket = parsed.records[ns];
          if (isPlainObj(bucket)) {
            for (const [id, rec] of Object.entries(bucket)) {
              if (!id || FORBIDDEN_RECORD_IDS.has(id) || !isPlainObj(rec)) continue;
              const deletedAtVal = typeof rec.deletedAt === "number" && rec.deletedAt > 0 ? rec.deletedAt : rec.deleted === true ? typeof rec.updatedAt === "number" && rec.updatedAt > 0 ? rec.updatedAt : 1 : void 0;
              records[ns][id] = {
                id,
                namespace: ns,
                updatedAt: typeof rec.updatedAt === "number" ? rec.updatedAt : 0,
                ...deletedAtVal ? { deleted: true, deletedAt: deletedAtVal } : {},
                deviceId: typeof rec.deviceId === "string" ? rec.deviceId : "unknown",
                cursor: typeof rec.cursor === "number" ? rec.cursor : 0,
                payload: deletedAtVal ? null : rec.payload
              };
            }
          }
        }
      }
      return {
        schemaVersion: 1,
        cursor: typeof parsed.cursor === "number" && Number.isFinite(parsed.cursor) ? parsed.cursor : 0,
        lastUpdatedAt: typeof parsed.lastUpdatedAt === "number" && Number.isFinite(parsed.lastUpdatedAt) ? parsed.lastUpdatedAt : 0,
        records
      };
    } catch {
      try {
        if (existsSync8(this.stateFile)) {
          const backupPath = `${this.stateFile}.corrupt.${Date.now()}.bak`;
          copyFileSync(this.stateFile, backupPath);
        }
      } catch {
      }
      return {
        schemaVersion: 1,
        cursor: 0,
        lastUpdatedAt: 0,
        records: emptyRecordsMap()
      };
    }
  }
  persist() {
    mkdirSync4(this.syncDir, { recursive: true });
    const tmp = `${this.stateFile}.tmp`;
    writeFileSync3(tmp, JSON.stringify(this.state, null, 2), { encoding: "utf8", mode: 384 });
    renameSync4(tmp, this.stateFile);
  }
  subscribe(listener) {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }
  emit(event) {
    for (const fn of this.listeners) {
      try {
        fn(event);
      } catch {
      }
    }
  }
  getStatus() {
    const counts = {
      characters: 0,
      chats: 0,
      ltm: 0,
      presets: 0,
      galleryMeta: 0,
      risuData: 0,
      secrets: 0,
      blobs: 0
    };
    for (const ns of SYNC_NAMESPACES) {
      for (const rec of Object.values(this.state.records[ns])) {
        if (!rec.deletedAt) counts[ns] += 1;
      }
    }
    try {
      counts.blobs = readdirSync3(this.blobsDir).filter((n) => SHA256_RE.test(n)).length;
    } catch {
      counts.blobs = 0;
    }
    return {
      ok: true,
      cursor: this.state.cursor,
      lastUpdatedAt: this.state.lastUpdatedAt,
      counts
    };
  }
  pull(opts = {}) {
    const sinceCursor = typeof opts.sinceCursor === "number" && Number.isFinite(opts.sinceCursor) && opts.sinceCursor >= 0 ? Math.trunc(opts.sinceCursor) : 0;
    const nsList = Array.isArray(opts.namespaces) && opts.namespaces.length > 0 ? opts.namespaces.filter(isValidSyncNamespace) : [...SYNC_NAMESPACES];
    const records = [];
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
      records
    };
  }
  push(deviceId, changes) {
    const cleanDevice = (deviceId || "").trim() || "unknown";
    if (!Array.isArray(changes) || changes.length === 0) {
      return {
        ok: true,
        cursor: this.state.cursor,
        applied: 0,
        merged: 0,
        skipped: 0,
        records: []
      };
    }
    let applied = 0;
    let merged = 0;
    let skipped = 0;
    const touchedNamespaces = /* @__PURE__ */ new Set();
    const deletionEvents = [];
    const outRecords = [];
    const now = Date.now();
    const hasCustomPersonaInHub = () => Object.values(this.state.records.characters).some(
      (rec) => !rec.deletedAt && (rec.id.startsWith("persona:") || rec.id === "user-profile:active") && !isUnmodifiedDefaultPlaceholderRecord("characters", rec.id, rec.payload)
    );
    for (const raw of changes) {
      if (!raw || typeof raw !== "object") {
        skipped += 1;
        continue;
      }
      if (!isValidSyncNamespace(raw.namespace)) {
        skipped += 1;
        continue;
      }
      const id = typeof raw.id === "string" ? raw.id.trim() : "";
      if (!id || id.length > 256 || FORBIDDEN_RECORD_IDS.has(id)) {
        skipped += 1;
        continue;
      }
      const incomingUpdatedAt = typeof raw.updatedAt === "number" && Number.isFinite(raw.updatedAt) && raw.updatedAt > 0 ? Math.round(raw.updatedAt) : now;
      const incomingDeletedAt = typeof raw.deletedAt === "number" && Number.isFinite(raw.deletedAt) && raw.deletedAt > 0 ? Math.round(raw.deletedAt) : raw.deleted === true ? Math.max(incomingUpdatedAt, now) : void 0;
      const bucket = this.state.records[raw.namespace];
      const existing = bucket[id];
      if (incomingDeletedAt) {
        const existingIsPlaceholder2 = Boolean(
          existing && !existing.deletedAt && isUnmodifiedDefaultPlaceholderRecord(raw.namespace, id, existing.payload)
        );
        const canApplyDelete = !existing ? true : existing.deletedAt ? incomingDeletedAt >= existing.deletedAt : existingIsPlaceholder2 || incomingDeletedAt >= existing.updatedAt;
        if (canApplyDelete) {
          this.state.cursor += 1;
          const tombTs = existingIsPlaceholder2 ? Math.max(incomingDeletedAt, existing?.updatedAt || 0) : incomingDeletedAt;
          const tomb = {
            id,
            namespace: raw.namespace,
            updatedAt: tombTs,
            deleted: true,
            deletedAt: tombTs,
            deviceId: cleanDevice,
            cursor: this.state.cursor,
            payload: null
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
      if (existing?.deletedAt) {
        if (incomingUpdatedAt <= existing.deletedAt || incomingIsPlaceholder) {
          skipped += 1;
          continue;
        }
      }
      if (incomingIsPlaceholder) {
        if (existing && !existing.deletedAt && !isUnmodifiedDefaultPlaceholderRecord(raw.namespace, id, existing.payload)) {
          skipped += 1;
          continue;
        }
        if (raw.namespace === "characters" && (id.startsWith("persona:") || id === "user-profile:active") && hasCustomPersonaInHub()) {
          skipped += 1;
          continue;
        }
      }
      if (!existing) {
        this.state.cursor += 1;
        const created = {
          id,
          namespace: raw.namespace,
          updatedAt: incomingUpdatedAt,
          deviceId: cleanDevice,
          cursor: this.state.cursor,
          payload: raw.payload
        };
        bucket[id] = created;
        this.clearCachedPayloadJson(raw.namespace, id);
        touchedNamespaces.add(raw.namespace);
        outRecords.push(created);
        applied += 1;
        continue;
      }
      if (raw.namespace === "chats" && !existing.deletedAt) {
        if (existing.payload === raw.payload && incomingUpdatedAt <= existing.updatedAt) {
          skipped += 1;
          continue;
        }
        const existingJson = this.getCachedPayloadJson("chats", id, existing.payload);
        if (canChatPayloadsBeIdentical(existing.payload, raw.payload)) {
          const incomingJson = JSON.stringify(raw.payload);
          if (incomingJson === existingJson) {
            if (incomingUpdatedAt <= existing.updatedAt) {
              skipped += 1;
              continue;
            }
            this.state.cursor += 1;
            const bumpedRec = {
              id,
              namespace: "chats",
              updatedAt: incomingUpdatedAt,
              deviceId: cleanDevice,
              cursor: this.state.cursor,
              payload: existing.payload
            };
            bucket[id] = bumpedRec;
            this.setCachedPayloadJson("chats", id, existingJson);
            touchedNamespaces.add("chats");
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
        const nextRec = {
          id,
          namespace: "chats",
          updatedAt: Math.max(existing.updatedAt, incomingUpdatedAt),
          deviceId: cleanDevice,
          cursor: this.state.cursor,
          payload: mergedPayload
        };
        bucket[id] = nextRec;
        this.setCachedPayloadJson("chats", id, mergedJson);
        touchedNamespaces.add("chats");
        outRecords.push(nextRec);
        merged += 1;
        continue;
      }
      if (raw.namespace === "secrets" && !existing.deletedAt) {
        const existingJson = this.getCachedPayloadJson("secrets", id, existing.payload);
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
        const nextRec = {
          id,
          namespace: "secrets",
          updatedAt: Math.max(existing.updatedAt, incomingUpdatedAt),
          deviceId: cleanDevice,
          cursor: this.state.cursor,
          payload: mergedPayload
        };
        bucket[id] = nextRec;
        this.setCachedPayloadJson("secrets", id, mergedJson);
        touchedNamespaces.add("secrets");
        outRecords.push(nextRec);
        merged += 1;
        continue;
      }
      const existingIsPlaceholder = !existing.deletedAt && isUnmodifiedDefaultPlaceholderRecord(raw.namespace, id, existing.payload);
      let incomingJsonCache;
      const payloadDiffersAtSameTs = () => {
        if (existing.payload === raw.payload) return false;
        const exJson = this.getCachedPayloadJson(raw.namespace, id, existing.payload);
        incomingJsonCache = JSON.stringify(raw.payload);
        return exJson !== incomingJsonCache;
      };
      const shouldWinLww = Boolean(existing.deletedAt) || existingIsPlaceholder && !incomingIsPlaceholder || incomingUpdatedAt > existing.updatedAt || incomingUpdatedAt === existing.updatedAt && payloadDiffersAtSameTs();
      if (shouldWinLww) {
        this.state.cursor += 1;
        const nextRec = {
          id,
          namespace: raw.namespace,
          updatedAt: existingIsPlaceholder && !incomingIsPlaceholder ? Math.max(incomingUpdatedAt, existing.updatedAt) : incomingUpdatedAt,
          deviceId: cleanDevice,
          cursor: this.state.cursor,
          payload: raw.payload
        };
        bucket[id] = nextRec;
        if (incomingJsonCache !== void 0) {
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
        ...deletionEvents.length > 0 ? { deletions: deletionEvents } : {}
      });
    }
    return {
      ok: true,
      cursor: this.state.cursor,
      applied,
      merged,
      skipped,
      records: outRecords
    };
  }
  blobPath(sha256) {
    const clean = sha256.trim().toLowerCase();
    if (!isValidBlobHash(clean)) {
      throw new Error("\uC62C\uBC14\uB974\uC9C0 \uC54A\uC740 SHA-256 \uD574\uC2DC \uD615\uC2DD\uC785\uB2C8\uB2E4.");
    }
    return path8.join(this.blobsDir, clean);
  }
  hasBlob(sha256) {
    const clean = sha256.trim().toLowerCase();
    if (!isValidBlobHash(clean)) return { exists: false, sizeBytes: 0 };
    const file = path8.join(this.blobsDir, clean);
    if (!existsSync8(file)) return { exists: false, sizeBytes: 0 };
    try {
      const st = statSync8(file);
      return { exists: st.isFile(), sizeBytes: st.size };
    } catch {
      return { exists: false, sizeBytes: 0 };
    }
  }
  readBlob(sha256) {
    const clean = sha256.trim().toLowerCase();
    if (!isValidBlobHash(clean)) return null;
    const file = path8.join(this.blobsDir, clean);
    if (!existsSync8(file)) return null;
    const buffer = readFileSync3(file);
    let mimeType = "application/octet-stream";
    const metaFile = `${file}.meta.json`;
    if (existsSync8(metaFile)) {
      try {
        const meta = JSON.parse(readFileSync3(metaFile, "utf8"));
        if (meta.mimeType) mimeType = meta.mimeType;
      } catch {
      }
    }
    return { buffer, mimeType };
  }
  openBlobReadStream(sha256) {
    const clean = sha256.trim().toLowerCase();
    if (!isValidBlobHash(clean)) return null;
    const file = path8.join(this.blobsDir, clean);
    if (!existsSync8(file)) return null;
    const st = statSync8(file);
    if (!st.isFile()) return null;
    let mimeType = "application/octet-stream";
    const metaFile = `${file}.meta.json`;
    if (existsSync8(metaFile)) {
      try {
        const meta = JSON.parse(readFileSync3(metaFile, "utf8"));
        if (meta.mimeType) mimeType = meta.mimeType;
      } catch {
      }
    }
    return { stream: createReadStream2(file), mimeType, sizeBytes: st.size };
  }
  writeBlob(expectedSha256, data, mimeType = "application/octet-stream") {
    const clean = expectedSha256.trim().toLowerCase();
    if (!isValidBlobHash(clean)) {
      throw new Error("\uC62C\uBC14\uB974\uC9C0 \uC54A\uC740 SHA-256 \uD574\uC2DC \uD615\uC2DD\uC785\uB2C8\uB2E4.");
    }
    const actual = createHash3("sha256").update(data).digest("hex");
    if (actual !== clean) {
      throw new Error(`\uBC14\uC774\uB108\uB9AC SHA-256 \uBD88\uC77C\uCE58: \uAE30\uB300=${clean.slice(0, 12)}, \uC2E4\uC81C=${actual.slice(0, 12)}`);
    }
    mkdirSync4(this.blobsDir, { recursive: true });
    const file = path8.join(this.blobsDir, clean);
    if (existsSync8(file)) {
      return { ok: true, sha256: clean, deduplicated: true, sizeBytes: statSync8(file).size };
    }
    const tmp = `${file}.tmp`;
    writeFileSync3(tmp, data);
    renameSync4(tmp, file);
    writeFileSync3(`${file}.meta.json`, JSON.stringify({ sha256: clean, mimeType, sizeBytes: data.length }), "utf8");
    return { ok: true, sha256: clean, deduplicated: false, sizeBytes: data.length };
  }
  async writeBlobFromStream(expectedSha256, source, mimeType = "application/octet-stream") {
    const clean = expectedSha256.trim().toLowerCase();
    if (!isValidBlobHash(clean)) {
      throw new Error("\uC62C\uBC14\uB974\uC9C0 \uC54A\uC740 SHA-256 \uD574\uC2DC \uD615\uC2DD\uC785\uB2C8\uB2E4.");
    }
    mkdirSync4(this.blobsDir, { recursive: true });
    const file = path8.join(this.blobsDir, clean);
    const tmp = `${file}.${process.pid}.${Date.now()}.${Math.random().toString(36).slice(2, 6)}.tmp`;
    const hasher = createHash3("sha256");
    let sizeBytes = 0;
    const cleanupTmp = () => {
      try {
        if (existsSync8(tmp)) unlinkSync2(tmp);
      } catch {
      }
    };
    try {
      await new Promise((resolve, reject) => {
        const ws = createWriteStream3(tmp);
        let settled = false;
        const fail2 = (err) => {
          if (settled) return;
          settled = true;
          ws.destroy();
          reject(err instanceof Error ? err : new Error(String(err)));
        };
        ws.on("error", fail2);
        source.on("error", fail2);
        source.on("aborted", () => fail2(new Error("\uC5C5\uB85C\uB4DC \uC2A4\uD2B8\uB9BC\uC774 \uC911\uB2E8\uB418\uC5C8\uC2B5\uB2C8\uB2E4.")));
        source.on("data", (chunk) => {
          const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
          sizeBytes += buf.length;
          hasher.update(buf);
          if (!ws.write(buf)) {
            source.pause();
            ws.once("drain", () => source.resume());
          }
        });
        source.on("end", () => {
          ws.end();
        });
        ws.on("finish", () => {
          if (settled) return;
          settled = true;
          resolve();
        });
      });
      const actual = hasher.digest("hex");
      if (actual !== clean) {
        cleanupTmp();
        throw new Error(`\uBC14\uC774\uB108\uB9AC SHA-256 \uBD88\uC77C\uCE58: \uAE30\uB300=${clean.slice(0, 12)}, \uC2E4\uC81C=${actual.slice(0, 12)}`);
      }
      if (existsSync8(file)) {
        cleanupTmp();
        return { ok: true, sha256: clean, deduplicated: true, sizeBytes: statSync8(file).size };
      }
      renameSync4(tmp, file);
      const cleanMime = (mimeType || "application/octet-stream").split(";")[0]?.trim() || "application/octet-stream";
      writeFileSync3(`${file}.meta.json`, JSON.stringify({ sha256: clean, mimeType: cleanMime, sizeBytes }), "utf8");
      return { ok: true, sha256: clean, deduplicated: false, sizeBytes };
    } catch (err) {
      cleanupTmp();
      throw err;
    }
  }
};

// src/updater.ts
import { spawn as spawn3 } from "node:child_process";
import { createHash as createHash5 } from "node:crypto";
import { createWriteStream as createWriteStream5, existsSync as existsSync10, mkdirSync as mkdirSync6, readFileSync as readFileSync4, renameSync as renameSync5, rmSync as rmSync5 } from "node:fs";
import os4 from "node:os";
import path10 from "node:path";

// src/httpStatusMessage.ts
function describeHttpStatusKo(status) {
  switch (status) {
    case 400:
      return "\uC694\uCCAD \uD615\uC2DD\uC774 \uC62C\uBC14\uB974\uC9C0 \uC54A\uC2B5\uB2C8\uB2E4";
    case 401:
      return "\uC778\uC99D\uC5D0 \uC2E4\uD328\uD588\uC2B5\uB2C8\uB2E4";
    case 403:
      return "\uC811\uADFC \uAD8C\uD55C\uC774 \uC5C6\uC2B5\uB2C8\uB2E4";
    case 404:
      return "\uC694\uCCAD\uD55C \uACBD\uB85C \uB610\uB294 \uB9AC\uC18C\uC2A4\uB97C \uCC3E\uC744 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4";
    case 408:
    case 504:
      return "\uC751\uB2F5 \uC2DC\uAC04\uC774 \uCD08\uACFC\uB418\uC5C8\uC2B5\uB2C8\uB2E4";
    case 413:
      return "\uC694\uCCAD \uD06C\uAE30\uAC00 \uD5C8\uC6A9 \uD55C\uB3C4\uB97C \uCD08\uACFC\uD588\uC2B5\uB2C8\uB2E4";
    case 429:
      return "\uC694\uCCAD \uD55C\uB3C4\uB97C \uCD08\uACFC\uD588\uC2B5\uB2C8\uB2E4. \uC7A0\uC2DC \uD6C4 \uB2E4\uC2DC \uC2DC\uB3C4\uD574 \uC8FC\uC138\uC694";
    case 502:
    case 503:
      return "\uC6D0\uACA9 \uC11C\uBC84\uC5D0 \uC77C\uC2DC\uC801\uC73C\uB85C \uC5F0\uACB0\uD560 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4";
    default:
      if (status >= 500) return "\uC11C\uBC84 \uB0B4\uBD80 \uC624\uB958\uAC00 \uBC1C\uC0DD\uD588\uC2B5\uB2C8\uB2E4";
      if (status >= 400) return "\uC694\uCCAD\uC744 \uCC98\uB9AC\uD560 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4";
      return "\uC751\uB2F5 \uC624\uB958\uAC00 \uBC1C\uC0DD\uD588\uC2B5\uB2C8\uB2E4";
  }
}

// src/desktopUpdater.ts
import { spawn as spawn2 } from "node:child_process";
import { createHash as createHash4 } from "node:crypto";
import { appendFileSync, createReadStream as createReadStream3, createWriteStream as createWriteStream4, existsSync as existsSync9, mkdirSync as mkdirSync5, rmSync as rmSync4, writeFileSync as writeFileSync4 } from "node:fs";
import os3 from "node:os";
import path9 from "node:path";
var DESKTOP_VERSION_JSON_URL = "https://github.com/Yun9409/rona-pc-server/releases/download/desktop-latest/desktop-version.json";
var DESKTOP_LATEST_EXE_URL = "https://github.com/Yun9409/rona-pc-server/releases/download/desktop-latest/RONA-Desktop-Setup-latest.exe";
var DESKTOP_LATEST_SHA256_URL = "https://github.com/Yun9409/rona-pc-server/releases/download/desktop-latest/RONA-Desktop-Setup-latest.exe.sha256";
var DESKTOP_LATEST_SHASUMS_URL = "https://github.com/Yun9409/rona-pc-server/releases/download/desktop-latest/SHA256SUMS.txt";
var DESKTOP_RELEASE_API_URL = "https://api.github.com/repos/Yun9409/rona-pc-server/releases/tags/desktop-latest";
var DESKTOP_RELEASE_FALLBACK_URL = "https://github.com/Yun9409/rona-pc-server/releases/tag/desktop-latest";
var DESKTOP_RELEASE_LATEST_WEB_URL = "https://github.com/Yun9409/rona-pc-server/releases/latest";
var DESKTOP_RELEASE_EXPANDED_ASSETS_URL = "https://github.com/Yun9409/rona-pc-server/releases/expanded_assets/desktop-latest";
var DESKTOP_UPDATE_SKEW_MS = 2 * 60 * 1e3;
function normalizeDesktopVersion(raw) {
  return String(raw || "").trim().replace(/^desktop-v/i, "").replace(/^v/i, "");
}
function extractVersionFromDesktopAssetName(assetName, fallbackTag = "") {
  const m = String(assetName || "").match(/RONA-Desktop-Setup-([0-9]+\.[0-9]+\.[0-9]+(?:[-+][0-9A-Za-z.-]+)?)\.exe$/i);
  if (m && m[1]) return normalizeDesktopVersion(m[1]);
  const generic = String(assetName || "").match(/([0-9]+\.[0-9]+\.[0-9]+)/);
  if (generic && generic[1]) return normalizeDesktopVersion(generic[1]);
  return normalizeDesktopVersion(fallbackTag);
}
function parseDesktopSha256Sums(text) {
  const map = /* @__PURE__ */ new Map();
  for (const rawLine of String(text || "").split(/\r?\n/)) {
    const line2 = rawLine.trim();
    if (!line2 || line2.startsWith("#")) continue;
    const m = line2.match(/^([a-fA-F0-9]{64})\s+\*?(.+)$/);
    if (!m) continue;
    const hash = m[1].toLowerCase();
    const file = path9.basename(m[2].trim());
    if (file) map.set(file, hash);
  }
  return map;
}
function isTrustedDesktopDownloadUrl(rawUrl) {
  try {
    const u = new URL(rawUrl);
    if (u.protocol !== "https:") return false;
    const host = u.hostname.toLowerCase();
    if (host === "github.com") {
      return /^\/Yun9409\/rona-pc-server\/releases\/download\//i.test(u.pathname);
    }
    if (host === "objects.githubusercontent.com" || host === "release-assets.githubusercontent.com" || host === "github-releases.githubusercontent.com") {
      return true;
    }
    return false;
  } catch {
    return false;
  }
}
function resolveLatestPublishedAt(release, exeAsset) {
  const candidates = [exeAsset?.updated_at, release.published_at, release.created_at].filter((v) => typeof v === "string" && v.trim().length > 0);
  let bestStr = "";
  let bestMs = -Infinity;
  for (const c of candidates) {
    const ms = Date.parse(c);
    if (Number.isFinite(ms) && ms > bestMs) {
      bestMs = ms;
      bestStr = c;
    }
  }
  return bestStr;
}
function selectDesktopReleaseAssets(release) {
  const assets = Array.isArray(release.assets) ? release.assets : [];
  const exeCandidates = assets.filter(
    (a) => a && typeof a.name === "string" && /^RONA-Desktop-Setup-.*\.exe$/i.test(a.name) && typeof a.browser_download_url === "string"
  );
  exeCandidates.sort((a, b) => {
    const ta = Date.parse(a.updated_at || "") || 0;
    const tb = Date.parse(b.updated_at || "") || 0;
    return tb - ta;
  });
  const exeAsset = exeCandidates[0] || null;
  const shaSumsAsset = assets.find(
    (a) => a && typeof a.name === "string" && a.name.toLowerCase() === "sha256sums.txt" && typeof a.browser_download_url === "string"
  ) || null;
  const latestPublishedAt = resolveLatestPublishedAt(release, exeAsset);
  const latestVersion = exeAsset ? extractVersionFromDesktopAssetName(exeAsset.name, release.tag_name || "") : normalizeDesktopVersion(release.tag_name || "");
  return {
    exeAsset,
    shaSumsAsset,
    releaseUrl: release.html_url || DESKTOP_RELEASE_FALLBACK_URL,
    latestPublishedAt,
    latestVersion
  };
}
function compareDesktopVersions(a, b) {
  const pa = normalizeDesktopVersion(a).split("-")[0].split(".").map((n) => parseInt(n, 10) || 0);
  const pb = normalizeDesktopVersion(b).split("-")[0].split(".").map((n) => parseInt(n, 10) || 0);
  const len = Math.max(pa.length, pb.length);
  for (let i = 0; i < len; i += 1) {
    const va = pa[i] ?? 0;
    const vb = pb[i] ?? 0;
    if (va !== vb) return va > vb ? 1 : -1;
  }
  return 0;
}
function evaluateDesktopUpdate(input) {
  const curVer = normalizeDesktopVersion(input.currentVersion);
  const latVer = normalizeDesktopVersion(input.latestVersion);
  if (latVer && curVer) {
    const cmp = compareDesktopVersions(latVer, curVer);
    if (cmp > 0) {
      return { hasUpdate: true, reason: "version" };
    }
    if (cmp < 0) {
      return { hasUpdate: false, reason: "up_to_date" };
    }
  }
  const skewMs = typeof input.skewMs === "number" && Number.isFinite(input.skewMs) && input.skewMs >= 0 ? input.skewMs : DESKTOP_UPDATE_SKEW_MS;
  const curMs = Date.parse(input.currentBuiltAt || "");
  const latMs = Date.parse(input.latestPublishedAt || "");
  if (Number.isFinite(curMs) && Number.isFinite(latMs) && latMs > curMs + skewMs) {
    return { hasUpdate: true, reason: "timestamp" };
  }
  return { hasUpdate: false, reason: "up_to_date" };
}
async function verifyFileSha256(filePath, expectedSha256) {
  const expected = String(expectedSha256 || "").trim().toLowerCase();
  if (!/^[a-f0-9]{64}$/.test(expected)) {
    return { ok: false, actualSha256: "" };
  }
  const actualSha256 = await new Promise((resolve, reject) => {
    const hash = createHash4("sha256");
    const stream = createReadStream3(filePath);
    stream.on("data", (chunk) => hash.update(chunk));
    stream.on("error", reject);
    stream.on("end", () => resolve(hash.digest("hex").toLowerCase()));
  });
  return {
    ok: actualSha256 === expected,
    actualSha256
  };
}
function parseGitHubAssetSha256Digest(digest) {
  const m = String(digest || "").trim().match(/^sha256:([a-fA-F0-9]{64})$/i);
  return m ? m[1].toLowerCase() : "";
}
function appendCacheBustParam(rawUrl) {
  try {
    const u = new URL(rawUrl);
    u.searchParams.set("t", String(Date.now()));
    return u.toString();
  } catch {
    const sep = rawUrl.includes("?") ? "&" : "?";
    return `${rawUrl}${sep}t=${Date.now()}`;
  }
}
async function fetchSha256ForAsset(fetchFn, currentVersion, assetName, shaUrls) {
  for (const rawUrl of shaUrls) {
    if (!rawUrl) continue;
    try {
      const shaRes = await fetchFn(appendCacheBustParam(rawUrl), {
        headers: {
          "Cache-Control": "no-cache",
          Pragma: "no-cache",
          "User-Agent": `RONA-Desktop/${currentVersion || "1.0"}`
        },
        redirect: "follow"
      });
      if (!shaRes.ok) continue;
      const shaText = await shaRes.text();
      const map = parseDesktopSha256Sums(shaText);
      const exact = map.get(assetName) || map.get("RONA-Desktop-Setup-latest.exe");
      if (exact) return exact;
      const bareMatch = shaText.trim().match(/^([a-fA-F0-9]{64})\b/);
      if (bareMatch) return bareMatch[1].toLowerCase();
    } catch {
    }
  }
  return "";
}
function buildResultFromGitHubReleasePayload(release, currentVersion, currentBuiltAt, fetchFn) {
  return (async () => {
    const selected = selectDesktopReleaseAssets(release);
    if (!selected.exeAsset) {
      throw new Error("\uCD5C\uC2E0 \uB9B4\uB9AC\uC2A4\uC5D0\uC11C RONA-Desktop-Setup-*.exe \uC124\uCE58 \uD30C\uC77C\uC744 \uCC3E\uC9C0 \uBABB\uD588\uC2B5\uB2C8\uB2E4.");
    }
    let expectedSha256 = parseGitHubAssetSha256Digest(selected.exeAsset.digest);
    if (!expectedSha256 && selected.shaSumsAsset?.browser_download_url) {
      expectedSha256 = await fetchSha256ForAsset(fetchFn, currentVersion, selected.exeAsset.name, [
        selected.shaSumsAsset.browser_download_url
      ]);
    }
    const evalRes = evaluateDesktopUpdate({
      currentVersion,
      currentBuiltAt,
      latestVersion: selected.latestVersion,
      latestPublishedAt: selected.latestPublishedAt
    });
    return {
      ok: true,
      hasUpdate: evalRes.hasUpdate,
      reason: evalRes.reason,
      currentVersion,
      latestVersion: selected.latestVersion || currentVersion,
      currentBuiltAt,
      latestPublishedAt: selected.latestPublishedAt,
      assetName: selected.exeAsset.name,
      assetSize: Number(selected.exeAsset.size) || 0,
      downloadUrl: selected.exeAsset.browser_download_url,
      expectedSha256,
      releaseUrl: selected.releaseUrl
    };
  })();
}
async function resolveDesktopUpdateViaWebRedirectFallback(opts) {
  const { currentVersion, currentBuiltAt, fetchFn } = opts;
  const headers = {
    "Cache-Control": "no-cache",
    Pragma: "no-cache",
    "User-Agent": `RONA-Desktop/${currentVersion || "1.0"}`
  };
  let assetName = "";
  let expectedSha256 = "";
  let latestVersion = "";
  let downloadUrl = "";
  let latestPublishedAt = "";
  try {
    const sumsRes = await fetchFn(appendCacheBustParam(DESKTOP_LATEST_SHASUMS_URL), {
      headers,
      redirect: "follow"
    });
    if (sumsRes.ok) {
      const sumsText = await sumsRes.text();
      const map = parseDesktopSha256Sums(sumsText);
      for (const [name, hash] of map.entries()) {
        if (/^RONA-Desktop-Setup-[0-9]+\.[0-9]+\.[0-9]+.*\.exe$/i.test(name)) {
          assetName = name;
          expectedSha256 = hash;
          latestVersion = extractVersionFromDesktopAssetName(name);
          downloadUrl = `https://github.com/Yun9409/rona-pc-server/releases/download/desktop-latest/${name}`;
          break;
        }
      }
      if (!expectedSha256 && map.has("RONA-Desktop-Setup-latest.exe")) {
        assetName = "RONA-Desktop-Setup-latest.exe";
        expectedSha256 = map.get("RONA-Desktop-Setup-latest.exe") || "";
        downloadUrl = DESKTOP_LATEST_EXE_URL;
      }
    }
  } catch {
  }
  if (!latestVersion || !downloadUrl) {
    try {
      const expandedRes = await fetchFn(appendCacheBustParam(DESKTOP_RELEASE_EXPANDED_ASSETS_URL), {
        headers: { ...headers, Accept: "text/html" },
        redirect: "follow"
      });
      if (expandedRes.ok) {
        const html = await expandedRes.text();
        const verMatch = html.match(
          /\/Yun9409\/rona-pc-server\/releases\/download\/desktop-latest\/(RONA-Desktop-Setup-[0-9]+\.[0-9]+\.[0-9]+[^"'\s<>]*\.exe)/i
        );
        if (verMatch && verMatch[1]) {
          assetName = assetName || verMatch[1];
          latestVersion = latestVersion || extractVersionFromDesktopAssetName(verMatch[1]);
          downloadUrl = downloadUrl || `https://github.com/Yun9409/rona-pc-server/releases/download/desktop-latest/${verMatch[1]}`;
        }
        const dtMatch = html.match(/<relative-time[^>]*datetime="([^"]+)"/i);
        if (dtMatch && dtMatch[1]) {
          latestPublishedAt = dtMatch[1];
        }
      }
    } catch {
    }
  }
  if (!latestVersion) {
    try {
      const webRes = await fetchFn(DESKTOP_RELEASE_LATEST_WEB_URL, {
        headers: { ...headers, Accept: "text/html" },
        redirect: "follow"
      });
      const finalUrl = webRes.url || "";
      const tagMatch = finalUrl.match(/\/releases\/tag\/([^/?#]+)/i);
      if (tagMatch && tagMatch[1]) {
        latestVersion = normalizeDesktopVersion(decodeURIComponent(tagMatch[1]));
      }
      if (!latestVersion && webRes.ok) {
        const html = await webRes.text();
        const canonMatch = html.match(/\/releases\/tag\/(desktop-v[0-9.]+|v[0-9.]+)/i);
        if (canonMatch && canonMatch[1]) {
          latestVersion = normalizeDesktopVersion(canonMatch[1]);
        }
      }
    } catch {
    }
  }
  if (!downloadUrl && (latestVersion || expectedSha256)) {
    downloadUrl = DESKTOP_LATEST_EXE_URL;
    assetName = assetName || (latestVersion ? `RONA-Desktop-Setup-${latestVersion}.exe` : "RONA-Desktop-Setup-latest.exe");
  }
  if (!expectedSha256 && downloadUrl) {
    expectedSha256 = await fetchSha256ForAsset(fetchFn, currentVersion, assetName, [
      DESKTOP_LATEST_SHA256_URL,
      DESKTOP_LATEST_SHASUMS_URL
    ]);
  }
  if (!downloadUrl || !latestVersion) {
    return null;
  }
  const evalRes = evaluateDesktopUpdate({
    currentVersion,
    currentBuiltAt,
    latestVersion,
    latestPublishedAt
  });
  return {
    ok: true,
    hasUpdate: evalRes.hasUpdate,
    reason: evalRes.reason,
    currentVersion,
    latestVersion,
    currentBuiltAt,
    latestPublishedAt,
    assetName: assetName || `RONA-Desktop-Setup-${latestVersion}.exe`,
    assetSize: 0,
    downloadUrl,
    expectedSha256,
    releaseUrl: DESKTOP_RELEASE_FALLBACK_URL
  };
}
async function checkDesktopReleaseUpdate(opts) {
  const fetchFn = opts.fetchImpl ?? fetch;
  const manifestUrl = opts.versionManifestUrl || DESKTOP_VERSION_JSON_URL;
  const apiUrl = opts.releaseApiUrl || DESKTOP_RELEASE_API_URL;
  const currentVersion = normalizeDesktopVersion(opts.currentVersion);
  const currentBuiltAt = opts.currentBuiltAt || "";
  if (!opts.releaseApiUrl) {
    try {
      const staticRes = await fetchFn(appendCacheBustParam(manifestUrl), {
        headers: {
          Accept: "application/json",
          "Cache-Control": "no-cache",
          Pragma: "no-cache",
          "User-Agent": `RONA-Desktop/${currentVersion || "1.0"}`
        },
        redirect: "follow"
      });
      if (staticRes.ok) {
        const raw = await staticRes.json();
        if (raw && typeof raw.version === "string" && typeof raw.downloadUrl === "string" && raw.downloadUrl.trim()) {
          const latestVersion = normalizeDesktopVersion(raw.version);
          const assetName = typeof raw.assetName === "string" && raw.assetName.trim() ? raw.assetName.trim() : `RONA-Desktop-Setup-${latestVersion}.exe`;
          const latestPublishedAt = typeof raw.builtAt === "string" ? raw.builtAt : "";
          let expectedSha256 = typeof raw.sha256 === "string" && /^[a-fA-F0-9]{64}$/.test(raw.sha256.trim()) ? raw.sha256.trim().toLowerCase() : "";
          if (!expectedSha256) {
            expectedSha256 = await fetchSha256ForAsset(fetchFn, currentVersion, assetName, [
              DESKTOP_LATEST_SHA256_URL,
              DESKTOP_LATEST_SHASUMS_URL
            ]);
          }
          const evalRes = evaluateDesktopUpdate({
            currentVersion,
            currentBuiltAt,
            latestVersion,
            latestPublishedAt
          });
          return {
            ok: true,
            hasUpdate: evalRes.hasUpdate,
            reason: evalRes.reason,
            currentVersion,
            latestVersion: latestVersion || currentVersion,
            currentBuiltAt,
            latestPublishedAt,
            assetName,
            assetSize: Number(raw.assetSize) || 0,
            downloadUrl: raw.downloadUrl.trim(),
            expectedSha256,
            releaseUrl: DESKTOP_RELEASE_FALLBACK_URL
          };
        }
        if (raw && Array.isArray(raw.assets)) {
          return await buildResultFromGitHubReleasePayload(raw, currentVersion, currentBuiltAt, fetchFn);
        }
      }
    } catch {
    }
  }
  let apiStatus = 0;
  let apiStatusText = "";
  try {
    const res = await fetchFn(appendCacheBustParam(apiUrl), {
      headers: {
        Accept: "application/vnd.github+json",
        "Cache-Control": "no-cache",
        Pragma: "no-cache",
        "User-Agent": `RONA-Desktop/${currentVersion || "1.0"}`
      },
      redirect: "follow"
    });
    apiStatus = res.status;
    apiStatusText = res.statusText;
    if (res.ok) {
      const release = await res.json();
      return await buildResultFromGitHubReleasePayload(release, currentVersion, currentBuiltAt, fetchFn);
    }
  } catch {
  }
  const fallbackResult = await resolveDesktopUpdateViaWebRedirectFallback({
    currentVersion,
    currentBuiltAt,
    fetchFn
  });
  if (fallbackResult) {
    return fallbackResult;
  }
  throw new Error(
    apiStatus > 0 ? `\uB9B4\uB9AC\uC2A4 \uC870\uD68C \uC2E4\uD328 (${apiStatus} ${apiStatusText})` : "\uCD5C\uC2E0 \uB370\uC2A4\uD06C\uD1B1 \uB9B4\uB9AC\uC2A4 \uC815\uBCF4\uB97C \uC870\uD68C\uD558\uC9C0 \uBABB\uD588\uC2B5\uB2C8\uB2E4."
  );
}
async function downloadAndVerifyDesktopInstaller(opts) {
  const fetchFn = opts.fetchImpl ?? fetch;
  if (!opts.allowUntrustedUrlForTest && !isTrustedDesktopDownloadUrl(opts.downloadUrl)) {
    throw new Error("\uC2E0\uB8B0\uD560 \uC218 \uC5C6\uB294 \uC5C5\uB370\uC774\uD2B8 \uB2E4\uC6B4\uB85C\uB4DC \uC8FC\uC18C\uC785\uB2C8\uB2E4.");
  }
  const expected = String(opts.expectedSha256 || "").trim().toLowerCase();
  if (!/^[a-f0-9]{64}$/.test(expected)) {
    throw new Error("SHA256SUMS.txt \uD574\uC2DC \uC815\uBCF4\uAC00 \uC5C6\uC5B4 \uC124\uCE58\uB97C \uC911\uB2E8\uD588\uC2B5\uB2C8\uB2E4.");
  }
  const baseName = path9.basename(opts.assetName || "RONA-Desktop-Setup.exe").replace(/[^A-Za-z0-9._-]/g, "_");
  const safeName = baseName.toLowerCase().endsWith(".exe") ? baseName : `${baseName}.exe`;
  const targetDir = opts.destDir || os3.tmpdir();
  mkdirSync5(targetDir, { recursive: true });
  const destPath = path9.join(targetDir, `rona-update-${Date.now()}-${safeName}`);
  const removeIfExists = () => {
    try {
      if (existsSync9(destPath)) rmSync4(destPath, { force: true });
    } catch {
    }
  };
  try {
    const res = await fetchFn(opts.downloadUrl, {
      headers: { "User-Agent": "RONA-Desktop-Updater/1.0" },
      redirect: "follow"
    });
    if (!res.ok || !res.body) {
      throw new Error(`\uC124\uCE58 \uD30C\uC77C \uB2E4\uC6B4\uB85C\uB4DC \uC2E4\uD328 (${res.status} ${res.statusText})`);
    }
    const totalBytes = Number(res.headers.get("content-length") || "0") || 0;
    let receivedBytes = 0;
    let lastEmitAt = 0;
    const writer = createWriteStream4(destPath);
    let writerErr = null;
    writer.on("error", (err) => {
      writerErr = err;
    });
    const reader = res.body.getReader();
    try {
      while (true) {
        if (writerErr) throw writerErr;
        const { done, value } = await reader.read();
        if (done) break;
        if (value && value.byteLength > 0) {
          receivedBytes += value.byteLength;
          if (!writer.write(Buffer.from(value))) {
            await new Promise((resolve, reject) => {
              const onDrain = () => {
                writer.off("error", onErr);
                resolve();
              };
              const onErr = (err) => {
                writer.off("drain", onDrain);
                reject(err);
              };
              writer.once("drain", onDrain);
              writer.once("error", onErr);
            });
          }
          const now = Date.now();
          if (now - lastEmitAt >= 120 || totalBytes > 0 && receivedBytes >= totalBytes) {
            lastEmitAt = now;
            const pct = totalBytes > 0 ? Math.min(99, Math.round(receivedBytes / totalBytes * 100)) : 0;
            opts.onProgress?.({
              stage: "downloading",
              receivedBytes,
              totalBytes,
              percent: pct,
              message: totalBytes > 0 ? `\uC124\uCE58 \uD30C\uC77C \uB2E4\uC6B4\uB85C\uB4DC \uC911 (${pct}%)` : `\uC124\uCE58 \uD30C\uC77C \uB2E4\uC6B4\uB85C\uB4DC \uC911 (${(receivedBytes / (1024 * 1024)).toFixed(1)} MB)`
            });
          }
        }
      }
      await new Promise((resolve, reject) => {
        writer.once("error", reject);
        writer.end(() => resolve());
      });
    } catch (streamErr) {
      writer.destroy();
      throw streamErr;
    }
    opts.onProgress?.({
      stage: "verifying",
      receivedBytes,
      totalBytes: totalBytes || receivedBytes,
      percent: 99,
      message: "SHA-256 \uBB34\uACB0\uC131 \uAC80\uC99D \uC911..."
    });
    const verified = await verifyFileSha256(destPath, expected);
    if (!verified.ok) {
      removeIfExists();
      throw new Error(
        `SHA-256 \uBB34\uACB0\uC131 \uAC80\uC99D \uC2E4\uD328 (\uAE30\uB300=${expected.slice(0, 12)}..., \uC2E4\uC81C=${verified.actualSha256.slice(0, 12)}...)`
      );
    }
    return {
      filePath: destPath,
      actualSha256: verified.actualSha256,
      sizeBytes: receivedBytes
    };
  } catch (err) {
    removeIfExists();
    const message = err instanceof Error ? err.message : String(err);
    opts.onProgress?.({
      stage: "error",
      receivedBytes: 0,
      totalBytes: 0,
      percent: 0,
      message
    });
    throw err;
  }
}
function escapeCmdSetValue(value) {
  return String(value || "").replace(/[\r\n\0]/g, "").replace(/%/g, "%%");
}
function formatCmdRelaunchArgs(args) {
  if (!Array.isArray(args) || args.length === 0) return "";
  return args.map((raw) => String(raw || "").replace(/[\r\n\0"]/g, "").trim()).filter(Boolean).map((clean) => /[\s&()^|<>]/.test(clean) ? `"${clean}"` : clean).join(" ");
}
function isWindowsAbsolutePath(rawPath) {
  return /^[A-Za-z]:[\\/]|^\\\\/.test(String(rawPath || "").trim());
}
function resolveMaybeWinPath(rawPath) {
  const trimmed = String(rawPath || "").trim();
  if (!trimmed) return "";
  return isWindowsAbsolutePath(trimmed) ? path9.win32.resolve(trimmed) : path9.resolve(trimmed);
}
function dirnameMaybeWinPath(rawPath) {
  const trimmed = String(rawPath || "").trim();
  if (!trimmed) return "";
  return isWindowsAbsolutePath(trimmed) ? path9.win32.dirname(trimmed) : path9.dirname(trimmed);
}
function basenameMaybeWinPath(rawPath) {
  const trimmed = String(rawPath || "").trim();
  if (!trimmed) return "";
  return isWindowsAbsolutePath(trimmed) ? path9.win32.basename(trimmed) : path9.basename(trimmed);
}
function normalizeInstallDirForNsis(rawDir) {
  const trimmed = String(rawDir || "").trim();
  if (!trimmed) return "";
  const resolved = resolveMaybeWinPath(trimmed);
  if (/^[A-Za-z]:\\+$/.test(resolved)) {
    return `${resolved.slice(0, 2)}\\`;
  }
  return resolved.replace(/[\\/]+$/, "");
}
function defaultDesktopUpdateLogPath() {
  const localAppData = process.env.LOCALAPPDATA || path9.join(os3.homedir(), "AppData", "Local");
  return path9.join(localAppData, "rona-pc-server", "desktop-update.log");
}
function resolveSilentNsisParams(opts) {
  const installerPath = resolveMaybeWinPath(opts.installerPath);
  const targetExePath = opts.relaunchExePath ? resolveMaybeWinPath(opts.relaunchExePath) : "";
  const installDir = opts.installDir ? normalizeInstallDirForNsis(opts.installDir) : targetExePath ? normalizeInstallDirForNsis(dirnameMaybeWinPath(targetExePath)) : "";
  const targetImageName = targetExePath ? basenameMaybeWinPath(targetExePath) : "RONA Desktop.exe";
  const relaunchArgsStr = formatCmdRelaunchArgs(opts.relaunchArgs);
  const waitPid = typeof opts.waitPid === "number" && Number.isFinite(opts.waitPid) && opts.waitPid > 0 ? Math.trunc(opts.waitPid) : 0;
  const extraPids = Array.from(
    new Set(
      (opts.extraWaitPids || []).filter((p) => typeof p === "number" && Number.isFinite(p) && p > 0).map((p) => Math.trunc(p)).filter((p) => p !== waitPid)
    )
  );
  const maxWaitSeconds = typeof opts.maxWaitSeconds === "number" && Number.isFinite(opts.maxWaitSeconds) && opts.maxWaitSeconds >= 1 ? Math.min(120, Math.trunc(opts.maxWaitSeconds)) : 20;
  const logFilePath = opts.logFilePath ? path9.resolve(opts.logFilePath) : defaultDesktopUpdateLogPath();
  return {
    installerPath,
    installDir,
    targetExePath,
    targetImageName,
    relaunchArgsStr,
    waitPid,
    extraWaitPidsStr: extraPids.join(" "),
    maxWaitSeconds,
    logFilePath
  };
}
function buildSilentNsisUpdateScript(opts) {
  const p = resolveSilentNsisParams(opts);
  return [
    "@echo off",
    "chcp 65001 >nul 2>&1",
    "setlocal EnableExtensions DisableDelayedExpansion",
    "",
    `if not defined RONA_UPD_INSTALLER set "RONA_UPD_INSTALLER=${escapeCmdSetValue(p.installerPath)}"`,
    `if not defined RONA_UPD_INSTALL_DIR set "RONA_UPD_INSTALL_DIR=${escapeCmdSetValue(p.installDir)}"`,
    `if not defined RONA_UPD_TARGET_EXE set "RONA_UPD_TARGET_EXE=${escapeCmdSetValue(p.targetExePath)}"`,
    `if not defined RONA_UPD_TARGET_IMAGE set "RONA_UPD_TARGET_IMAGE=${escapeCmdSetValue(p.targetImageName)}"`,
    `if not defined RONA_UPD_RELAUNCH_ARGS set "RONA_UPD_RELAUNCH_ARGS=${escapeCmdSetValue(p.relaunchArgsStr)}"`,
    `if not defined RONA_UPD_WAIT_PID set "RONA_UPD_WAIT_PID=${p.waitPid}"`,
    `if not defined RONA_UPD_EXTRA_PIDS set "RONA_UPD_EXTRA_PIDS=${escapeCmdSetValue(p.extraWaitPidsStr)}"`,
    `if not defined RONA_UPD_MAX_WAIT_SEC set "RONA_UPD_MAX_WAIT_SEC=${p.maxWaitSeconds}"`,
    `if not defined RONA_UPD_LOG_FILE set "RONA_UPD_LOG_FILE=${escapeCmdSetValue(p.logFilePath)}"`,
    "",
    'if not defined RONA_UPD_LOG_FILE set "RONA_UPD_LOG_FILE=%LOCALAPPDATA%\\rona-pc-server\\desktop-update.log"',
    'if not defined RONA_UPD_INSTALL_DIR set "RONA_UPD_INSTALL_DIR=%LOCALAPPDATA%\\Programs\\RONA Desktop"',
    'if not defined RONA_UPD_TARGET_EXE set "RONA_UPD_TARGET_EXE=%RONA_UPD_INSTALL_DIR%\\RONA Desktop.exe"',
    'if not defined RONA_UPD_TARGET_IMAGE set "RONA_UPD_TARGET_IMAGE=RONA Desktop.exe"',
    'if not defined RONA_UPD_MAX_WAIT_SEC set "RONA_UPD_MAX_WAIT_SEC=20"',
    "",
    'for %%L in ("%RONA_UPD_LOG_FILE%") do set "RONA_UPD_LOG_DIR=%%~dpL"',
    'if defined RONA_UPD_LOG_DIR if not exist "%RONA_UPD_LOG_DIR%" mkdir "%RONA_UPD_LOG_DIR%" 2>nul',
    "",
    'set "SYS32=%SystemRoot%\\System32"',
    'set "TASKLIST_EXE=%SYS32%\\tasklist.exe"',
    'set "FINDSTR_EXE=%SYS32%\\findstr.exe"',
    'set "TASKKILL_EXE=%SYS32%\\taskkill.exe"',
    'set "PING_EXE=%SYS32%\\ping.exe"',
    'set "EXPLORER_EXE=%SystemRoot%\\explorer.exe"',
    'set "META_FILE=%RONA_UPD_INSTALL_DIR%\\resources\\public\\desktop\\desktop-build-meta.json"',
    'set "SELF_SCRIPT=%~f0"',
    'set "UPDATE_SUCCEEDED=0"',
    'set "FILE_CHANGED=0"',
    'set "NSIS_EXIT=-1"',
    'set "RELAUNCH_OK=0"',
    "",
    "setlocal EnableDelayedExpansion",
    '>> "!RONA_UPD_LOG_FILE!" echo ========================================================================',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [START] Detached .cmd updater started script=!SELF_SCRIPT!',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [CONFIG] installer=!RONA_UPD_INSTALLER!',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [CONFIG] installDir=!RONA_UPD_INSTALL_DIR!',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [CONFIG] targetExe=!RONA_UPD_TARGET_EXE!',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [CONFIG] targetImage=!RONA_UPD_TARGET_IMAGE! waitPid=!RONA_UPD_WAIT_PID! extraPids=[!RONA_UPD_EXTRA_PIDS!] maxWaitSec=!RONA_UPD_MAX_WAIT_SEC!',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [CONFIG] relaunchArgs=!RONA_UPD_RELAUNCH_ARGS!',
    "endlocal",
    "",
    "rem ---- STEP 1: Record pre-install file fingerprints ----",
    'call :fingerprint "%RONA_UPD_TARGET_EXE%" PRE_EXE_SIG',
    'call :fingerprint "%META_FILE%" PRE_META_SIG',
    "setlocal EnableDelayedExpansion",
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [PRE-CHECK] preExeSig=!PRE_EXE_SIG! preMetaSig=!PRE_META_SIG!',
    "endlocal",
    "",
    "rem ---- STEP 2: Poll until waitPid, all RONA Desktop.exe, and child server processes exit (max 20s) ----",
    "setlocal EnableDelayedExpansion",
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [WAIT] Polling waitPid=!RONA_UPD_WAIT_PID! image=!RONA_UPD_TARGET_IMAGE! extraPids=[!RONA_UPD_EXTRA_PIDS!] maxWaitSec=!RONA_UPD_MAX_WAIT_SEC!',
    "endlocal",
    "",
    'set /a "WAIT_ELAPSED=0"',
    ":wait_loop",
    "call :check_processes_running",
    'if "%PROC_STILL_RUNNING%"=="0" goto :wait_all_exited',
    "setlocal EnableDelayedExpansion",
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [WAIT] tick !WAIT_ELAPSED!/!RONA_UPD_MAX_WAIT_SEC!s alive waitPid=!WAIT_PID_ALIVE! targetImage=!TARGET_IMAGE_ALIVE! extraPids=!EXTRA_PID_ALIVE!',
    "endlocal",
    "if %WAIT_ELAPSED% GEQ %RONA_UPD_MAX_WAIT_SEC% goto :wait_timeout",
    'set /a "WAIT_ELAPSED+=1"',
    '"%PING_EXE%" -n 2 127.0.0.1 >nul 2>&1',
    "goto :wait_loop",
    "",
    ":wait_timeout",
    "setlocal EnableDelayedExpansion",
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [WARN] Wait timeout !RONA_UPD_MAX_WAIT_SEC!s reached with processes still running waitPid=!WAIT_PID_ALIVE! targetImage=!TARGET_IMAGE_ALIVE! extraPids=!EXTRA_PID_ALIVE! \u2014 force-closing remaining processes',
    'if "!WAIT_PID_ALIVE!"=="1" goto :kill_wait_pid',
    "goto :after_kill_wait_pid",
    ":kill_wait_pid",
    '>> "!RONA_UPD_LOG_FILE!" "!TASKLIST_EXE!" /FI "PID eq !RONA_UPD_WAIT_PID!" /FO CSV /NH 2>&1',
    '>> "!RONA_UPD_LOG_FILE!" "!TASKKILL_EXE!" /F /T /PID !RONA_UPD_WAIT_PID! 2>&1',
    ":after_kill_wait_pid",
    'if "!TARGET_IMAGE_ALIVE!"=="1" goto :kill_target_img',
    "goto :after_kill_target_img",
    ":kill_target_img",
    '>> "!RONA_UPD_LOG_FILE!" "!TASKLIST_EXE!" /FI "IMAGENAME eq !RONA_UPD_TARGET_IMAGE!" /FO CSV /NH 2>&1',
    "if defined USERNAME goto :kill_target_img_user",
    '>> "!RONA_UPD_LOG_FILE!" "!TASKKILL_EXE!" /F /IM "!RONA_UPD_TARGET_IMAGE!" 2>&1',
    "goto :after_kill_target_img",
    ":kill_target_img_user",
    '>> "!RONA_UPD_LOG_FILE!" "!TASKKILL_EXE!" /F /FI "USERNAME eq !USERNAME!" /IM "!RONA_UPD_TARGET_IMAGE!" 2>&1',
    ":after_kill_target_img",
    'if "!EXTRA_PID_ALIVE!"=="1" goto :kill_extra_pids',
    "goto :after_kill_extra_pids",
    ":kill_extra_pids",
    'for %%P in (!RONA_UPD_EXTRA_PIDS!) do >> "!RONA_UPD_LOG_FILE!" "!TASKKILL_EXE!" /F /T /PID %%P 2>&1',
    ":after_kill_extra_pids",
    "endlocal",
    '"%PING_EXE%" -n 3 127.0.0.1 >nul 2>&1',
    "call :check_processes_running",
    "setlocal EnableDelayedExpansion",
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [WAIT] Post-timeout check stillRunning=!PROC_STILL_RUNNING! waitPid=!WAIT_PID_ALIVE! targetImage=!TARGET_IMAGE_ALIVE! extraPids=!EXTRA_PID_ALIVE!',
    "endlocal",
    "goto :wait_done",
    "",
    ":wait_all_exited",
    "setlocal EnableDelayedExpansion",
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [WAIT] All target processes exited cleanly after !WAIT_ELAPSED!s. Settling 1s for OS file handle release...',
    "endlocal",
    '"%PING_EXE%" -n 2 127.0.0.1 >nul 2>&1',
    "",
    ":wait_done",
    "rem ---- STEP 3: Run NSIS silent installer (/S /currentuser /D=<installDir>) ----",
    'if not exist "%RONA_UPD_INSTALLER%" goto :installer_missing',
    "",
    "setlocal EnableDelayedExpansion",
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [NSIS] Executing: "!RONA_UPD_INSTALLER!" /S /currentuser /D=!RONA_UPD_INSTALL_DIR!',
    'start "" /wait "!RONA_UPD_INSTALLER!" /S /currentuser /D=!RONA_UPD_INSTALL_DIR!',
    'set "RC=!ERRORLEVEL!"',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [NSIS] Installer finished with exitCode=!RC!',
    'for /f "delims=" %%C in ("!RC!") do (',
    "  endlocal",
    '  set "NSIS_EXIT=%%C"',
    ")",
    "goto :post_install_check",
    "",
    ":installer_missing",
    'set "NSIS_EXIT=-2"',
    "setlocal EnableDelayedExpansion",
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [ERROR] Installer file missing: !RONA_UPD_INSTALLER!. Aborting install and recovering existing app.',
    "endlocal",
    "",
    ":post_install_check",
    '"%PING_EXE%" -n 2 127.0.0.1 >nul 2>&1',
    "call :resolve_relaunch_exe",
    "if not defined RELAUNCH_EXE goto :missing_target_exe",
    "",
    'call :fingerprint "%RELAUNCH_EXE%" POST_EXE_SIG',
    'call :fingerprint "%META_FILE%" POST_META_SIG',
    "",
    'set "FILE_CHANGED=0"',
    'if "%PRE_EXE_SIG%"=="MISSING" if not "%POST_EXE_SIG%"=="MISSING" set "FILE_CHANGED=1"',
    'if not "%PRE_EXE_SIG%"=="%POST_EXE_SIG%" if not "%POST_EXE_SIG%"=="MISSING" set "FILE_CHANGED=1"',
    'if not "%PRE_META_SIG%"=="%POST_META_SIG%" if not "%POST_META_SIG%"=="MISSING" set "FILE_CHANGED=1"',
    "",
    "setlocal EnableDelayedExpansion",
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [POST-CHECK] relaunchExe=!RELAUNCH_EXE! nsisExit=!NSIS_EXIT! fileChanged=!FILE_CHANGED! postExeSig=!POST_EXE_SIG! postMetaSig=!POST_META_SIG!',
    "endlocal",
    "",
    'if not "%NSIS_EXIT%"=="0" goto :nsis_failed',
    'if "%FILE_CHANGED%"=="0" goto :nsis_unchanged',
    'set "UPDATE_SUCCEEDED=1"',
    "setlocal EnableDelayedExpansion",
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [INFO] NSIS silent installation verified exitCode=0 fileChanged=1',
    "endlocal",
    "goto :relaunch_app",
    "",
    ":nsis_failed",
    'set "UPDATE_SUCCEEDED=0"',
    "setlocal EnableDelayedExpansion",
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [ERROR] NSIS silent install failed with exitCode=!NSIS_EXIT!. Retaining installer and immediately recovering existing app.',
    "endlocal",
    "goto :relaunch_app",
    "",
    ":nsis_unchanged",
    'set "UPDATE_SUCCEEDED=0"',
    "setlocal EnableDelayedExpansion",
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [WARN] NSIS exited 0 but neither target executable nor build metadata changed preExe=!PRE_EXE_SIG! postExe=!POST_EXE_SIG!. Treating install as unapplied and immediately recovering existing app.',
    "endlocal",
    "goto :relaunch_app",
    "",
    ":missing_target_exe",
    'set "UPDATE_SUCCEEDED=0"',
    "setlocal EnableDelayedExpansion",
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [ERROR] Could not locate RONA Desktop executable after NSIS run nsisExit=!NSIS_EXIT! targetExe=!RONA_UPD_TARGET_EXE! installDir=!RONA_UPD_INSTALL_DIR!',
    "endlocal",
    "goto :cleanup",
    "",
    "rem ---- STEP 4: Relaunch app into user interactive desktop session (with explorer.exe fallback) ----",
    ":relaunch_app",
    'for %%E in ("%RELAUNCH_EXE%") do (',
    '  set "RELAUNCH_DIR=%%~dpE"',
    '  set "RELAUNCH_IMAGE=%%~nxE"',
    ")",
    'if "%RELAUNCH_DIR:~-1%"=="\\" if not "%RELAUNCH_DIR:~-2%"==":\\" set "RELAUNCH_DIR=%RELAUNCH_DIR:~0,-1%"',
    "",
    "setlocal EnableDelayedExpansion",
    'if "!UPDATE_SUCCEEDED!"=="1" goto :log_relaunch_new',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [RECOVERY] Relaunching existing app to recover server: "!RELAUNCH_EXE!" cwd=!RELAUNCH_DIR! args=!RONA_UPD_RELAUNCH_ARGS!',
    "goto :do_primary_relaunch",
    ":log_relaunch_new",
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [RELAUNCH] Launching updated app: "!RELAUNCH_EXE!" cwd=!RELAUNCH_DIR! args=!RONA_UPD_RELAUNCH_ARGS!',
    ":do_primary_relaunch",
    "if defined RONA_UPD_RELAUNCH_ARGS goto :start_with_args",
    'start "" /D "!RELAUNCH_DIR!" "!RELAUNCH_EXE!"',
    "goto :after_primary_start",
    ":start_with_args",
    'start "" /D "!RELAUNCH_DIR!" "!RELAUNCH_EXE!" !RONA_UPD_RELAUNCH_ARGS!',
    ":after_primary_start",
    'set "START_RC=!ERRORLEVEL!"',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [RELAUNCH] Primary start /D dispatched exitCode=!START_RC!',
    'for /f "delims=" %%C in ("!START_RC!") do (',
    "  endlocal",
    '  set "START_RC=%%C"',
    ")",
    "",
    'if "%START_RC%"=="0" set "RELAUNCH_OK=1"',
    '"%PING_EXE%" -n 3 127.0.0.1 >nul 2>&1',
    'call :is_image_running "%RELAUNCH_IMAGE%" RELAUNCH_RUNNING',
    'if "%RELAUNCH_RUNNING%"=="1" goto :relaunch_verified',
    "",
    "setlocal EnableDelayedExpansion",
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [WARN] Process "!RELAUNCH_IMAGE!" not detected after start /D startExit=!START_RC!. Invoking explorer.exe desktop-session fallback: "!RELAUNCH_EXE!"',
    '"!EXPLORER_EXE!" "!RELAUNCH_EXE!"',
    'set "EXP_RC=!ERRORLEVEL!"',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [RELAUNCH] explorer.exe fallback dispatched exitCode=!EXP_RC!',
    "endlocal",
    '"%PING_EXE%" -n 3 127.0.0.1 >nul 2>&1',
    'call :is_image_running "%RELAUNCH_IMAGE%" RELAUNCH_RUNNING',
    'if "%RELAUNCH_RUNNING%"=="1" set "RELAUNCH_OK=1"',
    "setlocal EnableDelayedExpansion",
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [RELAUNCH] Post-fallback process check image=!RELAUNCH_IMAGE! running=!RELAUNCH_RUNNING!',
    "endlocal",
    "goto :cleanup",
    "",
    ":relaunch_verified",
    'set "RELAUNCH_OK=1"',
    "setlocal EnableDelayedExpansion",
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [RELAUNCH] Verified running process in user session: !RELAUNCH_IMAGE!',
    "endlocal",
    "",
    ":cleanup",
    'if "%UPDATE_SUCCEEDED%"=="1" goto :cleanup_success',
    "setlocal EnableDelayedExpansion",
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [DONE] Update failed or unapplied nsisExit=!NSIS_EXIT! fileChanged=!FILE_CHANGED! relaunchOk=!RELAUNCH_OK!. Installer retained for diagnostics: !RONA_UPD_INSTALLER!',
    "endlocal",
    "exit /b 1",
    "",
    ":cleanup_success",
    "setlocal EnableDelayedExpansion",
    'if not exist "!RONA_UPD_INSTALLER!" goto :after_del_installer',
    'del /f /q "!RONA_UPD_INSTALLER!" >> "!RONA_UPD_LOG_FILE!" 2>&1',
    'if exist "!RONA_UPD_INSTALLER!" goto :warn_del_installer',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [CLEANUP] Removed installer file: !RONA_UPD_INSTALLER!',
    "goto :after_del_installer",
    ":warn_del_installer",
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [WARN] Could not remove installer file: !RONA_UPD_INSTALLER!',
    ":after_del_installer",
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [DONE] Update completed successfully relaunchOk=!RELAUNCH_OK!',
    "endlocal",
    'if "%RONA_UPD_KEEP_SCRIPT%"=="1" exit /b 0',
    '(goto) 2>nul & del /f /q "%~f0" >nul 2>&1 & exit /b 0',
    "",
    "rem ---- Helper Subroutines ----",
    ":check_processes_running",
    'set "WAIT_PID_ALIVE=0"',
    'set "TARGET_IMAGE_ALIVE=0"',
    'set "EXTRA_PID_ALIVE=0"',
    'set "PROC_STILL_RUNNING=0"',
    'if "%RONA_UPD_WAIT_PID%"=="" goto :chk_img_step',
    'if "%RONA_UPD_WAIT_PID%"=="0" goto :chk_img_step',
    'for /f "usebackq tokens=1,2 delims=," %%A in (`tasklist.exe /FI "PID eq %RONA_UPD_WAIT_PID%" /FO CSV /NH 2^>nul`) do (',
    '  if "%%~B"=="%RONA_UPD_WAIT_PID%" set "WAIT_PID_ALIVE=1"',
    ")",
    ":chk_img_step",
    'call :is_image_running "%RONA_UPD_TARGET_IMAGE%" TARGET_IMAGE_ALIVE',
    "if not defined RONA_UPD_EXTRA_PIDS goto :chk_merge_step",
    "for %%P in (%RONA_UPD_EXTRA_PIDS%) do call :check_single_pid %%P",
    ":chk_merge_step",
    'if "%WAIT_PID_ALIVE%"=="1" set "PROC_STILL_RUNNING=1"',
    'if "%TARGET_IMAGE_ALIVE%"=="1" set "PROC_STILL_RUNNING=1"',
    'if "%EXTRA_PID_ALIVE%"=="1" set "PROC_STILL_RUNNING=1"',
    "exit /b 0",
    "",
    ":check_single_pid",
    'for /f "usebackq tokens=1,2 delims=," %%A in (`tasklist.exe /FI "PID eq %~1" /FO CSV /NH 2^>nul`) do (',
    '  if "%%~B"=="%~1" set "EXTRA_PID_ALIVE=1"',
    ")",
    "exit /b 0",
    "",
    ":is_image_running",
    "setlocal DisableDelayedExpansion",
    'set "CHK_IMG=%~1"',
    'set "CHK_RES=0"',
    'if "%CHK_IMG%"=="" goto :is_img_done',
    "if defined USERNAME goto :is_img_with_user",
    'for /f "usebackq tokens=1,2 delims=," %%A in (`tasklist.exe /FI "IMAGENAME eq %CHK_IMG%" /FO CSV /NH 2^>nul`) do (',
    '  if /i "%%~A"=="%CHK_IMG%" set "CHK_RES=1"',
    ")",
    "goto :is_img_done",
    ":is_img_with_user",
    'for /f "usebackq tokens=1,2 delims=," %%A in (`tasklist.exe /FI "USERNAME eq %USERNAME%" /FI "IMAGENAME eq %CHK_IMG%" /FO CSV /NH 2^>nul`) do (',
    '  if /i "%%~A"=="%CHK_IMG%" set "CHK_RES=1"',
    ")",
    ":is_img_done",
    'endlocal & set "%~2=%CHK_RES%"',
    "exit /b 0",
    "",
    ":resolve_relaunch_exe",
    "setlocal EnableDelayedExpansion",
    'set "CAND_EXE="',
    'if defined RONA_UPD_TARGET_EXE if exist "!RONA_UPD_TARGET_EXE!" set "CAND_EXE=!RONA_UPD_TARGET_EXE!"',
    'if not defined CAND_EXE if defined RONA_UPD_INSTALL_DIR if exist "!RONA_UPD_INSTALL_DIR!\\RONA Desktop.exe" set "CAND_EXE=!RONA_UPD_INSTALL_DIR!\\RONA Desktop.exe"',
    'if not defined CAND_EXE if exist "!LOCALAPPDATA!\\Programs\\RONA Desktop\\RONA Desktop.exe" set "CAND_EXE=!LOCALAPPDATA!\\Programs\\RONA Desktop\\RONA Desktop.exe"',
    'if not defined CAND_EXE if exist "!LOCALAPPDATA!\\Programs\\rona-pc-server\\RONA Desktop.exe" set "CAND_EXE=!LOCALAPPDATA!\\Programs\\rona-pc-server\\RONA Desktop.exe"',
    "if not defined CAND_EXE (",
    "  endlocal",
    '  set "RELAUNCH_EXE="',
    "  exit /b 0",
    ")",
    'for /f "delims=" %%R in ("!CAND_EXE!") do (',
    "  endlocal",
    '  set "RELAUNCH_EXE=%%R"',
    ")",
    "exit /b 0",
    "",
    ":fingerprint",
    "setlocal DisableDelayedExpansion",
    'set "FP_PATH=%~1"',
    "setlocal EnableDelayedExpansion",
    'set "FP_SIG=MISSING"',
    'if "!FP_PATH!"=="" goto :fingerprint_done',
    'if not exist "!FP_PATH!" goto :fingerprint_done',
    'set "FP_HASH="',
    'for /f "usebackq skip=1 tokens=*" %%H in (`certutil.exe -hashfile "!FP_PATH!" SHA256 2^>nul`) do (',
    '  if not defined FP_HASH set "FP_HASH=%%H"',
    ")",
    "if not defined FP_HASH goto :fingerprint_meta",
    'set "FP_HASH=!FP_HASH: =!"',
    'if /i "!FP_HASH:~0,8!"=="CertUtil" goto :fingerprint_meta',
    'set "FP_SIG=sha256:!FP_HASH!"',
    "goto :fingerprint_done",
    ":fingerprint_meta",
    'for %%I in ("!FP_PATH!") do set "FP_SIG=meta:%%~tI_%%~zI"',
    ":fingerprint_done",
    'for /f "delims=" %%R in ("!FP_SIG!") do (',
    "  endlocal",
    "  endlocal",
    '  set "%~2=%%R"',
    ")",
    "exit /b 0",
    ""
  ].join("\r\n");
}
function launchSilentNsisUpdateAndRelaunch(opts) {
  const effectiveOpts = {
    ...opts,
    waitPid: opts.waitPid ?? process.pid
  };
  const params = resolveSilentNsisParams(effectiveOpts);
  const dir = opts.tempDir || os3.tmpdir();
  mkdirSync5(dir, { recursive: true });
  mkdirSync5(path9.dirname(params.logFilePath), { recursive: true });
  const scriptPath = path9.join(dir, `rona-desktop-silent-update-${Date.now()}.cmd`);
  const scriptContent = buildSilentNsisUpdateScript(effectiveOpts);
  writeFileSync4(scriptPath, scriptContent, "utf8");
  try {
    appendFileSync(
      params.logFilePath,
      `[${(/* @__PURE__ */ new Date()).toISOString()}] [LAUNCHER] Spawning detached .cmd wrapper: script=${scriptPath}, installer=${params.installerPath}, installDir=${params.installDir}, targetExe=${params.targetExePath}, waitPid=${params.waitPid}, extraPids=[${params.extraWaitPidsStr}]\r
`,
      "utf8"
    );
  } catch {
  }
  const comspec = process.platform === "win32" ? path9.join(process.env.SystemRoot || "C:\\Windows", "System32", "cmd.exe") : "cmd.exe";
  const executable = existsSync9(comspec) ? comspec : process.env.ComSpec || "cmd.exe";
  const child = spawn2(executable, ["/d", "/c", `""${scriptPath}""`], {
    detached: true,
    stdio: "ignore",
    windowsHide: true,
    windowsVerbatimArguments: true,
    env: {
      ...process.env,
      RONA_UPD_INSTALLER: params.installerPath,
      RONA_UPD_INSTALL_DIR: params.installDir,
      RONA_UPD_TARGET_EXE: params.targetExePath,
      RONA_UPD_TARGET_IMAGE: params.targetImageName,
      RONA_UPD_RELAUNCH_ARGS: params.relaunchArgsStr,
      RONA_UPD_WAIT_PID: String(params.waitPid),
      RONA_UPD_EXTRA_PIDS: params.extraWaitPidsStr,
      RONA_UPD_MAX_WAIT_SEC: String(params.maxWaitSeconds),
      RONA_UPD_LOG_FILE: params.logFilePath
    }
  });
  child.unref();
  return { scriptPath, logFilePath: params.logFilePath };
}

// src/updater.ts
var UPDATE_PRESERVED_PATHS = [
  "config.json",
  "presets.json",
  "runtime\\cuda",
  "outputs",
  "logs"
];
var DEFAULT_REPO = "Yun9409/rona-pc-server";
var TRUSTED_HOSTS = /* @__PURE__ */ new Set([
  "github.com",
  "api.github.com",
  "objects.githubusercontent.com",
  "release-assets.githubusercontent.com",
  "codeload.github.com"
]);
function compareVersions(a, b) {
  const parse = (raw) => {
    const clean = String(raw || "").trim().replace(/^v/i, "");
    const [main2, pre = ""] = clean.split("-", 2);
    const nums = main2.split(".").map((p) => {
      const n = Number.parseInt(p, 10);
      return Number.isFinite(n) ? n : 0;
    });
    while (nums.length < 3) nums.push(0);
    return { nums, pre };
  };
  const pa = parse(a);
  const pb = parse(b);
  const len = Math.max(pa.nums.length, pb.nums.length);
  for (let i = 0; i < len; i += 1) {
    const da = pa.nums[i] ?? 0;
    const db = pb.nums[i] ?? 0;
    if (da !== db) return da - db;
  }
  if (pa.pre === pb.pre) return 0;
  if (!pa.pre && pb.pre) return 1;
  if (pa.pre && !pb.pre) return -1;
  return pa.pre.localeCompare(pb.pre);
}
function parseSha256Text(text, targetFileName) {
  const lines = String(text || "").split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  const targetLow = (targetFileName || "").trim().toLowerCase();
  let firstHash = null;
  for (const line2 of lines) {
    const m = line2.match(/^([a-fA-F0-9]{64})(?:\s+\*?(.+))?$/);
    if (!m) continue;
    const hash = m[1].toLowerCase();
    const file = (m[2] || "").trim().replace(/^\.\//, "").toLowerCase();
    if (!firstHash) firstHash = hash;
    if (targetLow && file && (file === targetLow || file.endsWith(`/${targetLow}`) || file.endsWith(`\\${targetLow}`))) {
      return hash;
    }
  }
  return lines.length === 1 ? firstHash : targetLow ? null : firstHash;
}
function isTrustedUpdateUrl(rawUrl, allowLoopback = false) {
  try {
    const u = new URL(rawUrl);
    const host = u.hostname.toLowerCase();
    if (allowLoopback && (host === "127.0.0.1" || host === "localhost" || host === "::1")) {
      return u.protocol === "http:" || u.protocol === "https:";
    }
    if (u.protocol !== "https:") return false;
    return TRUSTED_HOSTS.has(host) || host.endsWith(".githubusercontent.com");
  } catch {
    return false;
  }
}
function normalizeDigestSha256(digest) {
  if (!digest) return null;
  const m = String(digest).trim().match(/^(?:sha256:)?([a-fA-F0-9]{64})$/i);
  return m ? m[1].toLowerCase() : null;
}
function summarizeReleaseNotes(raw) {
  const text = String(raw || "").trim();
  if (!text) return "";
  return text.length > 3e3 ? `${text.slice(0, 3e3).trimEnd()}
...` : text;
}
function pickInstallerAndChecksum(assets) {
  const list = Array.isArray(assets) ? assets : [];
  const installer = list.find((a) => typeof a.name === "string" && /^RONA-PC-Server-Setup-.*\.exe$/i.test(a.name)) || list.find((a) => typeof a.name === "string" && /setup.*\.exe$/i.test(a.name)) || null;
  if (!installer || !installer.name) {
    return { installer: null, digestSha256: null, checksumAsset: null };
  }
  const digestSha256 = normalizeDigestSha256(installer.digest);
  const exactShaName = `${installer.name}.sha256`.toLowerCase();
  const checksumAsset = list.find((a) => typeof a.name === "string" && a.name.toLowerCase() === exactShaName) || list.find((a) => typeof a.name === "string" && /^sha256sums(\.txt)?$/i.test(a.name)) || null;
  return { installer, digestSha256, checksumAsset };
}
function sanitizeFileName(name) {
  const base = path10.basename(name).replace(/[^A-Za-z0-9._-]/g, "_");
  return base || "RONA-PC-Server-Setup.exe";
}
var ServerUpdater = class {
  repo;
  apiBaseUrl;
  allowLoopback;
  tempDir;
  appDir;
  platform;
  logger;
  launchInstaller;
  desktopMode;
  desktopBuiltAt;
  desktopExePath;
  desktopLaunchArgs;
  downloadedFilePath = null;
  state;
  constructor(opts) {
    this.repo = (opts.repo || process.env.RONA_UPDATE_REPO || DEFAULT_REPO).trim();
    this.apiBaseUrl = (opts.apiBaseUrl || process.env.RONA_UPDATE_API_BASE || "https://api.github.com").replace(/\/+$/, "");
    this.allowLoopback = opts.allowLoopback ?? Boolean(process.env.RONA_UPDATE_API_BASE);
    this.tempDir = opts.tempDir || path10.join(os4.tmpdir(), "rona-pc-server-update");
    this.appDir = opts.appDir || appRoot();
    this.platform = opts.platform || process.platform;
    this.logger = opts.logger ?? (() => void 0);
    this.launchInstaller = opts.launchInstaller;
    this.desktopMode = Boolean(opts.desktopMode);
    this.desktopBuiltAt = opts.desktopBuiltAt || "";
    this.desktopExePath = opts.desktopExePath || "";
    this.desktopLaunchArgs = opts.desktopLaunchArgs;
    this.state = {
      status: "idle",
      platformSupported: this.platform === "win32",
      currentVersion: opts.currentVersion,
      latestVersion: null,
      tagName: null,
      updateAvailable: false,
      releaseUrl: null,
      publishedAt: null,
      releaseNotes: "",
      assetName: null,
      assetSize: 0,
      downloadUrl: null,
      expectedSha256: null,
      actualSha256: null,
      downloadedReady: false,
      progressPercent: 0,
      downloadedBytes: 0,
      totalBytes: 0,
      message: "\uC5C5\uB370\uC774\uD2B8 \uD655\uC778 \uBC84\uD2BC\uC744 \uB20C\uB7EC \uCD5C\uC2E0 \uBC84\uC804\uC744 \uC870\uD68C\uD560 \uC218 \uC788\uC2B5\uB2C8\uB2E4.",
      error: null,
      checkedAt: null,
      preservedPaths: [...UPDATE_PRESERVED_PATHS]
    };
  }
  getStatus() {
    const ready = Boolean(this.downloadedFilePath && existsSync10(this.downloadedFilePath));
    return {
      ...this.state,
      downloadedReady: ready && (this.state.status === "ready" || this.state.status === "applying"),
      preservedPaths: [...UPDATE_PRESERVED_PATHS]
    };
  }
  /** 다운로드·검증 완료 후 활성 작업으로 자동 적용을 보류할 때 상태를 안전하게 유지합니다. */
  markDeferredForBusy(reason) {
    if (this.state.status === "ready") {
      this.state = {
        ...this.state,
        message: reason || "\uC124\uCE58 \uD30C\uC77C \uAC80\uC99D\uC774 \uC644\uB8CC\uB418\uC5C8\uC2B5\uB2C8\uB2E4. \uC9C4\uD589 \uC911\uC778 \uC791\uC5C5\uC774 \uB05D\uB098\uBA74 \uBC14\uB85C \uC801\uC6A9\uD560 \uC218 \uC788\uC2B5\uB2C8\uB2E4.",
        error: null
      };
    }
    return this.getStatus();
  }
  headers() {
    return {
      Accept: "application/vnd.github+json",
      "User-Agent": `rona-pc-server/${this.state.currentVersion}`
    };
  }
  async fetchWithRedirect(urlStr, timeoutMs, maxRedirects = 5) {
    let current = urlStr;
    for (let i = 0; i <= maxRedirects; i += 1) {
      if (!isTrustedUpdateUrl(current, this.allowLoopback)) {
        throw new Error("\uC2E0\uB8B0\uD560 \uC218 \uC5C6\uB294 \uC5C5\uB370\uC774\uD2B8 \uB2E4\uC6B4\uB85C\uB4DC \uC8FC\uC18C\uAC00 \uAC10\uC9C0\uB418\uC5B4 \uC694\uCCAD\uC744 \uC911\uB2E8\uD588\uC2B5\uB2C8\uB2E4.");
      }
      const res = await fetch(current, {
        headers: this.headers(),
        redirect: "manual",
        signal: AbortSignal.timeout(timeoutMs)
      });
      if (res.status >= 300 && res.status < 400) {
        const loc = res.headers.get("location");
        if (!loc) throw new Error("\uC5C5\uB370\uC774\uD2B8 \uB2E4\uC6B4\uB85C\uB4DC \uB9AC\uB2E4\uC774\uB809\uD2B8 \uC8FC\uC18C\uAC00 \uBE44\uC5B4 \uC788\uC2B5\uB2C8\uB2E4.");
        current = new URL(loc, current).toString();
        continue;
      }
      return res;
    }
    throw new Error("\uC5C5\uB370\uC774\uD2B8 \uB2E4\uC6B4\uB85C\uB4DC \uB9AC\uB2E4\uC774\uB809\uD2B8\uAC00 \uB108\uBB34 \uB9CE\uC544 \uC911\uB2E8\uD588\uC2B5\uB2C8\uB2E4.");
  }
  async check() {
    if (this.state.status === "downloading" || this.state.status === "verifying" || this.state.status === "applying") {
      return this.getStatus();
    }
    this.state = {
      ...this.state,
      status: "checking",
      error: null,
      message: "\uCD5C\uC2E0 \uB9B4\uB9AC\uC2A4 \uC815\uBCF4\uB97C \uD655\uC778\uD558\uB294 \uC911\uC785\uB2C8\uB2E4..."
    };
    if (this.desktopMode) {
      try {
        const checked = await checkDesktopReleaseUpdate({
          currentVersion: this.state.currentVersion,
          currentBuiltAt: this.desktopBuiltAt
        });
        const checkedAt = (/* @__PURE__ */ new Date()).toISOString();
        if (!checked.hasUpdate) {
          this.downloadedFilePath = null;
          this.state = {
            ...this.state,
            status: "up_to_date",
            latestVersion: checked.latestVersion,
            tagName: "desktop-latest",
            updateAvailable: false,
            releaseUrl: checked.releaseUrl,
            publishedAt: checked.latestPublishedAt || null,
            releaseNotes: "",
            assetName: checked.assetName || null,
            assetSize: checked.assetSize || 0,
            downloadUrl: checked.downloadUrl || null,
            expectedSha256: checked.expectedSha256 || null,
            actualSha256: null,
            downloadedReady: false,
            progressPercent: 0,
            downloadedBytes: 0,
            totalBytes: 0,
            message: `\uD604\uC7AC \uCD5C\uC2E0 \uBC84\uC804 v${this.state.currentVersion}\uC744 \uC0AC\uC6A9 \uC911\uC785\uB2C8\uB2E4.`,
            error: null,
            checkedAt
          };
          return this.getStatus();
        }
        this.state = {
          ...this.state,
          status: "available",
          latestVersion: checked.latestVersion,
          tagName: "desktop-latest",
          updateAvailable: true,
          releaseUrl: checked.releaseUrl,
          publishedAt: checked.latestPublishedAt || null,
          releaseNotes: "",
          assetName: checked.assetName || null,
          assetSize: checked.assetSize || 0,
          downloadUrl: checked.downloadUrl || null,
          expectedSha256: checked.expectedSha256 || null,
          actualSha256: null,
          downloadedReady: false,
          progressPercent: 0,
          downloadedBytes: 0,
          totalBytes: checked.assetSize || 0,
          message: `\uC0C8 \uBC84\uC804 v${checked.latestVersion}\uC744 \uBB34\uC778 \uC0AC\uC77C\uB7F0\uD2B8 \uC124\uCE58\uD560 \uC218 \uC788\uC2B5\uB2C8\uB2E4.`,
          error: null,
          checkedAt
        };
        return this.getStatus();
      } catch (err) {
        const detail = err instanceof Error ? err.message : String(err);
        const msg = `\uC5C5\uB370\uC774\uD2B8 \uD655\uC778 \uC911 \uC624\uB958\uAC00 \uBC1C\uC0DD\uD588\uC2B5\uB2C8\uB2E4: ${detail}`;
        this.logger(`\uB370\uC2A4\uD06C\uD1B1 \uC5C5\uB370\uC774\uD2B8 \uD655\uC778 \uC2E4\uD328: ${detail}`);
        this.state = {
          ...this.state,
          status: "error",
          error: msg,
          message: msg,
          checkedAt: (/* @__PURE__ */ new Date()).toISOString()
        };
        return this.getStatus();
      }
    }
    const url = `${this.apiBaseUrl}/repos/${this.repo}/releases/latest`;
    try {
      const res = await this.fetchWithRedirect(url, 15e3);
      if (res.status === 403 || res.status === 429) {
        if (!this.allowLoopback && this.apiBaseUrl === "https://api.github.com") {
          try {
            const webRes = await fetch(`https://github.com/${this.repo}/releases/latest`, {
              headers: {
                Accept: "text/html",
                "User-Agent": `rona-pc-server/${this.state.currentVersion}`
              },
              redirect: "follow",
              signal: AbortSignal.timeout(15e3)
            });
            const tagMatch = (webRes.url || "").match(/\/releases\/tag\/([^/?#]+)/i);
            const tagName2 = tagMatch?.[1] ? decodeURIComponent(tagMatch[1]) : "";
            if (tagName2) {
              const latestVersion2 = tagName2.replace(/^v/i, "");
              const updateAvailable2 = compareVersions(latestVersion2, this.state.currentVersion) > 0;
              const assetName = `RONA-PC-Server-Setup-${latestVersion2}.exe`;
              const downloadUrl = `https://github.com/${this.repo}/releases/download/${encodeURIComponent(tagName2)}/${assetName}`;
              let expectedSha2562 = null;
              try {
                const shaRes = await this.fetchWithRedirect(`${downloadUrl}.sha256`, 15e3);
                if (shaRes.ok) {
                  expectedSha2562 = parseSha256Text(await shaRes.text(), assetName);
                }
              } catch {
              }
              const checkedAt2 = (/* @__PURE__ */ new Date()).toISOString();
              this.state = {
                ...this.state,
                status: updateAvailable2 ? "available" : "up_to_date",
                latestVersion: latestVersion2,
                tagName: tagName2,
                updateAvailable: updateAvailable2,
                releaseUrl: `https://github.com/${this.repo}/releases/tag/${encodeURIComponent(tagName2)}`,
                publishedAt: null,
                releaseNotes: "",
                assetName,
                assetSize: 0,
                downloadUrl,
                expectedSha256: expectedSha2562,
                actualSha256: null,
                downloadedReady: false,
                progressPercent: 0,
                downloadedBytes: 0,
                totalBytes: 0,
                message: updateAvailable2 ? `\uC0C8 \uBC84\uC804 v${latestVersion2}\uC744 \uC124\uCE58\uD560 \uC218 \uC788\uC2B5\uB2C8\uB2E4.` : `\uD604\uC7AC \uCD5C\uC2E0 \uBC84\uC804 v${this.state.currentVersion}\uC744 \uC0AC\uC6A9 \uC911\uC785\uB2C8\uB2E4.`,
                error: null,
                checkedAt: checkedAt2
              };
              return this.getStatus();
            }
          } catch {
          }
        }
        const remaining = res.headers.get("x-ratelimit-remaining");
        const msg = remaining === "0" || res.status === 429 ? "GitHub \uC5C5\uB370\uC774\uD2B8 \uC870\uD68C \uD69F\uC218 \uC81C\uD55C\uC5D0 \uB3C4\uB2EC\uD588\uC2B5\uB2C8\uB2E4. \uC7A0\uC2DC \uD6C4 \uB2E4\uC2DC \uC2DC\uB3C4\uD574 \uC8FC\uC138\uC694." : "GitHub \uB9B4\uB9AC\uC2A4 \uC815\uBCF4\uB97C \uC870\uD68C\uD560 \uAD8C\uD55C\uC774 \uC5C6\uAC70\uB098 \uC77C\uC2DC\uC801\uC73C\uB85C \uCC28\uB2E8\uB418\uC5C8\uC2B5\uB2C8\uB2E4.";
        this.state = { ...this.state, status: "error", error: msg, message: msg, checkedAt: (/* @__PURE__ */ new Date()).toISOString() };
        return this.getStatus();
      }
      if (res.status === 404) {
        const msg = "\uACF5\uAC1C\uB41C \uCD5C\uC2E0 \uB9B4\uB9AC\uC2A4\uB97C \uCC3E\uC9C0 \uBABB\uD588\uC2B5\uB2C8\uB2E4.";
        this.state = { ...this.state, status: "error", error: msg, message: msg, checkedAt: (/* @__PURE__ */ new Date()).toISOString() };
        return this.getStatus();
      }
      if (!res.ok) {
        this.logger(`\uCD5C\uC2E0 \uB9B4\uB9AC\uC2A4 \uC870\uD68C \uC2E4\uD328: status=${res.status}`);
        const msg = `\uCD5C\uC2E0 \uB9B4\uB9AC\uC2A4 \uC870\uD68C\uC5D0 \uC2E4\uD328\uD588\uC2B5\uB2C8\uB2E4: ${describeHttpStatusKo(res.status)}.`;
        this.state = { ...this.state, status: "error", error: msg, message: msg, checkedAt: (/* @__PURE__ */ new Date()).toISOString() };
        return this.getStatus();
      }
      const rel = await res.json();
      const tagName = String(rel.tag_name || "").trim();
      if (!tagName) {
        const msg = "\uB9B4\uB9AC\uC2A4 \uBC84\uC804 \uC815\uBCF4\uB97C \uC77D\uC9C0 \uBABB\uD588\uC2B5\uB2C8\uB2E4.";
        this.state = { ...this.state, status: "error", error: msg, message: msg, checkedAt: (/* @__PURE__ */ new Date()).toISOString() };
        return this.getStatus();
      }
      const latestVersion = tagName.replace(/^v/i, "");
      const updateAvailable = compareVersions(latestVersion, this.state.currentVersion) > 0;
      const { installer, digestSha256, checksumAsset } = pickInstallerAndChecksum(rel.assets || []);
      let expectedSha256 = digestSha256;
      if (!expectedSha256 && checksumAsset?.browser_download_url && installer?.name) {
        try {
          const shaRes = await this.fetchWithRedirect(checksumAsset.browser_download_url, 15e3);
          if (shaRes.ok) {
            const shaText = await shaRes.text();
            expectedSha256 = parseSha256Text(shaText, installer.name);
          }
        } catch {
        }
      }
      const checkedAt = (/* @__PURE__ */ new Date()).toISOString();
      if (!updateAvailable) {
        this.downloadedFilePath = null;
        this.state = {
          ...this.state,
          status: "up_to_date",
          latestVersion,
          tagName,
          updateAvailable: false,
          releaseUrl: rel.html_url || null,
          publishedAt: rel.published_at || null,
          releaseNotes: summarizeReleaseNotes(rel.body),
          assetName: installer?.name || null,
          assetSize: Number(installer?.size || 0),
          downloadUrl: installer?.browser_download_url || null,
          expectedSha256,
          actualSha256: null,
          downloadedReady: false,
          progressPercent: 0,
          downloadedBytes: 0,
          totalBytes: 0,
          message: `\uD604\uC7AC \uCD5C\uC2E0 \uBC84\uC804 v${this.state.currentVersion}\uC744 \uC0AC\uC6A9 \uC911\uC785\uB2C8\uB2E4.`,
          error: null,
          checkedAt
        };
        return this.getStatus();
      }
      const hasInstaller = Boolean(installer?.browser_download_url);
      this.state = {
        ...this.state,
        status: "available",
        latestVersion,
        tagName,
        updateAvailable: true,
        releaseUrl: rel.html_url || null,
        publishedAt: rel.published_at || null,
        releaseNotes: summarizeReleaseNotes(rel.body),
        assetName: installer?.name || null,
        assetSize: Number(installer?.size || 0),
        downloadUrl: installer?.browser_download_url || null,
        expectedSha256,
        actualSha256: null,
        downloadedReady: false,
        progressPercent: 0,
        downloadedBytes: 0,
        totalBytes: Number(installer?.size || 0),
        message: hasInstaller ? `\uC0C8 \uBC84\uC804 v${latestVersion}\uC744 \uC124\uCE58\uD560 \uC218 \uC788\uC2B5\uB2C8\uB2E4.` : `\uC0C8 \uBC84\uC804 v${latestVersion}\uC774 \uC788\uC9C0\uB9CC Windows \uC124\uCE58 \uD30C\uC77C\uC774 \uC544\uC9C1 \uCCA8\uBD80\uB418\uC9C0 \uC54A\uC558\uC2B5\uB2C8\uB2E4.`,
        error: null,
        checkedAt
      };
      return this.getStatus();
    } catch (err) {
      const detail = err instanceof Error ? err.message : String(err);
      const msg = `\uC5C5\uB370\uC774\uD2B8 \uD655\uC778 \uC911 \uB124\uD2B8\uC6CC\uD06C \uC624\uB958\uAC00 \uBC1C\uC0DD\uD588\uC2B5\uB2C8\uB2E4: ${detail}`;
      this.logger(`\uC5C5\uB370\uC774\uD2B8 \uD655\uC778 \uC2E4\uD328: ${detail}`);
      this.state = {
        ...this.state,
        status: "error",
        error: msg,
        message: msg,
        checkedAt: (/* @__PURE__ */ new Date()).toISOString()
      };
      return this.getStatus();
    }
  }
  startDownload(opts = {}) {
    if (this.state.status === "downloading" || this.state.status === "verifying" || this.state.status === "applying") {
      return this.getStatus();
    }
    this.state = {
      ...this.state,
      status: "downloading",
      error: null,
      progressPercent: 0,
      downloadedBytes: 0,
      message: "\uC5C5\uB370\uC774\uD2B8 \uC124\uCE58 \uD30C\uC77C\uC744 \uC900\uBE44\uD558\uB294 \uC911\uC785\uB2C8\uB2E4..."
    };
    void this.runDownload(opts);
    return this.getStatus();
  }
  async runDownload(opts) {
    let partFile = "";
    try {
      if (this.desktopMode) {
        const checked = await checkDesktopReleaseUpdate({
          currentVersion: this.state.currentVersion,
          currentBuiltAt: this.desktopBuiltAt
        });
        if (!checked.downloadUrl || !checked.assetName || !checked.expectedSha256) {
          throw new Error("\uCD5C\uC2E0 Desktop \uC124\uCE58 \uD30C\uC77C \uB610\uB294 SHA-256 \uC815\uBCF4\uB97C \uD655\uC778\uD558\uC9C0 \uBABB\uD588\uC2B5\uB2C8\uB2E4.");
        }
        const verified = await downloadAndVerifyDesktopInstaller({
          downloadUrl: checked.downloadUrl,
          assetName: checked.assetName,
          expectedSha256: checked.expectedSha256,
          destDir: this.tempDir,
          onProgress: (p) => {
            this.state = {
              ...this.state,
              status: p.stage === "verifying" ? "verifying" : "downloading",
              downloadedBytes: p.receivedBytes,
              totalBytes: p.totalBytes || checked.assetSize || 0,
              progressPercent: p.percent,
              message: p.message
            };
          }
        });
        this.downloadedFilePath = verified.filePath;
        this.state = {
          ...this.state,
          status: "ready",
          latestVersion: checked.latestVersion,
          assetName: checked.assetName,
          assetSize: checked.assetSize || verified.sizeBytes,
          downloadUrl: checked.downloadUrl,
          expectedSha256: checked.expectedSha256,
          actualSha256: verified.actualSha256,
          downloadedReady: true,
          progressPercent: 100,
          downloadedBytes: verified.sizeBytes,
          totalBytes: verified.sizeBytes,
          message: `v${checked.latestVersion} \uC124\uCE58 \uD30C\uC77C \uAC80\uC99D\uC774 \uC644\uB8CC\uB418\uC5C8\uC2B5\uB2C8\uB2E4.`,
          error: null
        };
        this.logger(`\uB370\uC2A4\uD06C\uD1B1 \uC5C5\uB370\uC774\uD2B8 \uD30C\uC77C \uAC80\uC99D \uC644\uB8CC: ${checked.assetName} (SHA256 \uC77C\uCE58)`);
        if (opts.autoApply && opts.onReady) {
          opts.onReady();
        }
        return;
      }
      if (!this.state.downloadUrl || !this.state.updateAvailable) {
        this.state = { ...this.state, status: "idle" };
        const checked = await this.check();
        if (checked.status === "error") return;
        if (!checked.updateAvailable) return;
      }
      if (!this.state.platformSupported && !this.launchInstaller) {
        throw new Error("\uC778\uC571 \uC790\uB3D9 \uC5C5\uB370\uC774\uD2B8 \uC124\uCE58\uB294 Windows \uD658\uACBD\uC5D0\uC11C\uB9CC \uC9C0\uC6D0\uD569\uB2C8\uB2E4.");
      }
      const downloadUrl = this.state.downloadUrl;
      const assetName = this.state.assetName;
      const expectedSha256 = this.state.expectedSha256;
      if (!downloadUrl || !assetName) {
        throw new Error("\uC774\uBC88 \uB9B4\uB9AC\uC2A4\uC5D0\uC11C Windows \uC124\uCE58 \uD30C\uC77C\uC744 \uCC3E\uC744 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4.");
      }
      if (!expectedSha256) {
        throw new Error("\uC5C5\uB370\uC774\uD2B8 \uD30C\uC77C\uC758 SHA256 \uCCB4\uD06C\uC12C \uC815\uBCF4\uB97C \uD655\uC778\uD560 \uC218 \uC5C6\uC5B4 \uC548\uC804\uC744 \uC704\uD574 \uC911\uB2E8\uD588\uC2B5\uB2C8\uB2E4.");
      }
      this.state = {
        ...this.state,
        status: "downloading",
        error: null,
        progressPercent: 0,
        downloadedBytes: 0,
        totalBytes: this.state.assetSize || 0,
        message: `${assetName} \uB0B4\uB824\uBC1B\uB294 \uC911...`
      };
      mkdirSync6(this.tempDir, { recursive: true });
      const safeName = sanitizeFileName(assetName);
      const finalFile = path10.join(this.tempDir, safeName);
      partFile = `${finalFile}.part`;
      rmSync5(partFile, { force: true });
      const res = await this.fetchWithRedirect(downloadUrl, 10 * 60 * 1e3);
      if (!res.ok || !res.body) {
        this.logger(`\uC124\uCE58 \uD30C\uC77C \uB2E4\uC6B4\uB85C\uB4DC \uC2E4\uD328: status=${res.status}`);
        throw new Error(`\uC124\uCE58 \uD30C\uC77C\uC744 \uB0B4\uB824\uBC1B\uC9C0 \uBABB\uD588\uC2B5\uB2C8\uB2E4: ${describeHttpStatusKo(res.status)}.`);
      }
      const headerTotal = Number(res.headers.get("content-length") || 0);
      const totalBytes = headerTotal > 0 ? headerTotal : this.state.assetSize || 0;
      const hasher = createHash5("sha256");
      const ws = createWriteStream5(partFile);
      let wsErr = null;
      ws.on("error", (err) => {
        wsErr = err;
      });
      let downloaded = 0;
      try {
        const reader = res.body.getReader();
        for (; ; ) {
          if (wsErr) throw wsErr;
          const { done, value } = await reader.read();
          if (done) break;
          const chunk = Buffer.from(value);
          hasher.update(chunk);
          downloaded += chunk.length;
          if (!ws.write(chunk)) {
            await new Promise((resolve, reject) => {
              const onDrain = () => {
                ws.off("error", onErr);
                resolve();
              };
              const onErr = (err) => {
                ws.off("drain", onDrain);
                reject(err);
              };
              ws.once("drain", onDrain);
              ws.once("error", onErr);
            });
          }
          const pct = totalBytes > 0 ? Math.min(99, Math.round(downloaded / totalBytes * 100)) : 0;
          this.state = {
            ...this.state,
            status: "downloading",
            downloadedBytes: downloaded,
            totalBytes,
            progressPercent: pct,
            message: totalBytes > 0 ? `\uC124\uCE58 \uD30C\uC77C \uB0B4\uB824\uBC1B\uB294 \uC911 (${pct}%)` : `\uC124\uCE58 \uD30C\uC77C \uB0B4\uB824\uBC1B\uB294 \uC911 (${Math.round(downloaded / 1048576)}MB)`
          };
        }
        await new Promise((resolve, reject) => {
          ws.once("error", reject);
          ws.end(() => resolve());
        });
      } catch (streamErr) {
        ws.destroy();
        throw streamErr;
      }
      this.state = {
        ...this.state,
        status: "verifying",
        downloadedBytes: downloaded,
        totalBytes: totalBytes || downloaded,
        progressPercent: 99,
        message: "\uB2E4\uC6B4\uB85C\uB4DC\uD55C \uC124\uCE58 \uD30C\uC77C\uC758 \uBB34\uACB0\uC131(SHA256)\uC744 \uAC80\uC99D\uD558\uB294 \uC911\uC785\uB2C8\uB2E4..."
      };
      const actualSha256 = hasher.digest("hex").toLowerCase();
      if (actualSha256 !== expectedSha256.toLowerCase()) {
        rmSync5(partFile, { force: true });
        throw new Error("\uB2E4\uC6B4\uB85C\uB4DC\uD55C \uC124\uCE58 \uD30C\uC77C\uC758 SHA256 \uAC80\uC99D\uC5D0 \uC2E4\uD328\uD574 \uC5C5\uB370\uC774\uD2B8\uB97C \uC911\uB2E8\uD588\uC2B5\uB2C8\uB2E4.");
      }
      rmSync5(finalFile, { force: true });
      renameSync5(partFile, finalFile);
      partFile = "";
      this.downloadedFilePath = finalFile;
      this.state = {
        ...this.state,
        status: "ready",
        actualSha256,
        downloadedReady: true,
        progressPercent: 100,
        message: `v${this.state.latestVersion} \uC124\uCE58 \uD30C\uC77C \uAC80\uC99D\uC774 \uC644\uB8CC\uB418\uC5C8\uC2B5\uB2C8\uB2E4.`,
        error: null
      };
      this.logger(`\uC5C5\uB370\uC774\uD2B8 \uD30C\uC77C \uAC80\uC99D \uC644\uB8CC: ${safeName} (SHA256 \uC77C\uCE58)`);
      if (opts.autoApply && opts.onReady) {
        opts.onReady();
      }
    } catch (err) {
      if (partFile) rmSync5(partFile, { force: true });
      const msg = err instanceof Error ? err.message : String(err);
      this.logger(`\uC5C5\uB370\uC774\uD2B8 \uB2E4\uC6B4\uB85C\uB4DC \uC2E4\uD328: ${msg}`);
      this.state = {
        ...this.state,
        status: "error",
        error: msg,
        message: msg,
        downloadedReady: false
      };
    }
  }
  async apply(opts) {
    if (this.state.status === "applying") return this.getStatus();
    if (!this.state.platformSupported && !this.launchInstaller) {
      throw new Error("\uC778\uC571 \uC790\uB3D9 \uC5C5\uB370\uC774\uD2B8 \uC124\uCE58\uB294 Windows \uD658\uACBD\uC5D0\uC11C\uB9CC \uC9C0\uC6D0\uD569\uB2C8\uB2E4.");
    }
    const filePath = this.downloadedFilePath;
    if (this.state.status !== "ready" || !filePath || !existsSync10(filePath)) {
      throw new Error("\uBA3C\uC800 \uC5C5\uB370\uC774\uD2B8 \uC124\uCE58 \uD30C\uC77C\uC744 \uB0B4\uB824\uBC1B\uACE0 \uAC80\uC99D\uC744 \uC644\uB8CC\uD574 \uC8FC\uC138\uC694.");
    }
    if (!this.state.expectedSha256) {
      throw new Error("\uAC80\uC99D \uAE30\uC900 SHA256 \uAC12\uC774 \uC5C6\uC5B4 \uC124\uCE58\uB97C \uC2DC\uC791\uD560 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4.");
    }
    const recheck = createHash5("sha256").update(readFileSync4(filePath)).digest("hex").toLowerCase();
    if (recheck !== this.state.expectedSha256.toLowerCase()) {
      rmSync5(filePath, { force: true });
      this.downloadedFilePath = null;
      const msg = "\uC124\uCE58 \uC9C1\uC804 \uD30C\uC77C \uBB34\uACB0\uC131 \uC7AC\uAC80\uC99D\uC5D0 \uC2E4\uD328\uD574 \uC5C5\uB370\uC774\uD2B8\uB97C \uC911\uB2E8\uD588\uC2B5\uB2C8\uB2E4.";
      this.state = { ...this.state, status: "error", error: msg, message: msg, downloadedReady: false };
      throw new Error(msg);
    }
    this.state = {
      ...this.state,
      status: "applying",
      error: null,
      message: this.desktopMode ? "\uBB34\uC778 \uC0AC\uC77C\uB7F0\uD2B8 \uC5C5\uB370\uC774\uD2B8(/S)\uB97C \uC2E4\uD589\uD558\uACE0 RONA Desktop\uC744 \uC790\uB3D9 \uC7AC\uC2DC\uC791\uD569\uB2C8\uB2E4..." : "\uC5C5\uB370\uC774\uD2B8 \uC124\uCE58 \uD504\uB85C\uADF8\uB7A8\uC744 \uC2E4\uD589\uD558\uACE0 \uC11C\uBC84\uB97C \uC548\uC804\uD558\uAC8C \uC7AC\uC2DC\uC791\uD569\uB2C8\uB2E4..."
    };
    const installerArgs = this.desktopMode ? ["/S"] : [
      "/VERYSILENT",
      "/SUPPRESSMSGBOXES",
      "/NORESTART",
      "/SP-",
      `/DIR=${this.appDir}`,
      "/LAUNCHSERVER"
    ];
    setTimeout(() => {
      void (async () => {
        try {
          this.logger("\uC5C5\uB370\uC774\uD2B8 \uC801\uC6A9\uC744 \uC704\uD574 \uC2E4\uD589 \uC911\uC778 \uC5D4\uC9C4\uC744 \uC815\uB9AC\uD569\uB2C8\uB2E4.");
          await opts.unloadAll();
        } catch (e) {
          this.logger(`\uC5C5\uB370\uC774\uD2B8 \uC804 \uC5D4\uC9C4 \uC885\uB8CC \uC911 \uACBD\uACE0: ${e instanceof Error ? e.message : String(e)}`);
        }
        try {
          this.logger(`\uAC80\uC99D\uB41C \uC124\uCE58 \uD504\uB85C\uADF8\uB7A8\uC744 \uC2E4\uD589\uD569\uB2C8\uB2E4: ${path10.basename(filePath)}`);
          if (this.launchInstaller) {
            this.launchInstaller(filePath, installerArgs);
          } else if (this.desktopMode) {
            launchSilentNsisUpdateAndRelaunch({
              installerPath: filePath,
              relaunchExePath: this.desktopExePath || void 0,
              relaunchArgs: this.desktopLaunchArgs?.() || [],
              waitPid: process.pid,
              tempDir: this.tempDir
            });
          } else {
            const child = spawn3(filePath, installerArgs, {
              detached: true,
              stdio: "ignore",
              windowsHide: false
            });
            child.on("error", (err) => {
              this.logger(`\uC124\uCE58 \uD504\uB85C\uADF8\uB7A8 \uD504\uB85C\uC138\uC2A4 \uC624\uB958: ${err.message}`);
            });
            child.unref();
          }
        } catch (err) {
          const msg = `\uC124\uCE58 \uD504\uB85C\uADF8\uB7A8\uC744 \uC2E4\uD589\uD558\uC9C0 \uBABB\uD588\uC2B5\uB2C8\uB2E4: ${err instanceof Error ? err.message : String(err)}`;
          this.logger(msg);
          this.state = { ...this.state, status: "error", error: msg, message: msg };
          return;
        }
        if (opts.shutdownServer) {
          await opts.shutdownServer();
        }
      })();
    }, 250);
    return this.getStatus();
  }
};

// src/vramManager.ts
import { execFile as execFile7, spawn as spawn5 } from "node:child_process";
import { createHash as createHash6, randomBytes as randomBytes3, randomInt } from "node:crypto";
import { EventEmitter } from "node:events";
import { copyFileSync as copyFileSync3, existsSync as existsSync15, linkSync, mkdirSync as mkdirSync10, readdirSync as readdirSync6, rmSync as rmSync9, statSync as statSync12, writeFileSync as writeFileSync8 } from "node:fs";
import http from "node:http";
import net from "node:net";
import os7 from "node:os";
import path15 from "node:path";

// src/audioRuntime.ts
import { execFile as execFile5, spawn as spawn4 } from "node:child_process";
import {
  createWriteStream as createWriteStream6,
  existsSync as existsSync12,
  mkdirSync as mkdirSync8,
  mkdtempSync as mkdtempSync2,
  readdirSync as readdirSync5,
  readFileSync as readFileSync6,
  renameSync as renameSync7,
  rmSync as rmSync7,
  statSync as statSync9,
  writeFileSync as writeFileSync6
} from "node:fs";
import os6 from "node:os";
import path12 from "node:path";
import { Readable as Readable3 } from "node:stream";
import { pipeline as pipeline2 } from "node:stream/promises";
import { promisify as promisify2 } from "node:util";

// src/koreanSpeechNormalizer.ts
var EXPRESSIVE_TAG_TOKENS = {
  laugh: "__RONA_EXPR_LAUGH__",
  sigh: "__RONA_EXPR_SIGH__",
  breath: "__RONA_EXPR_BREATH__"
};
var EXPRESSIVE_TAG_RESTORE = {
  __RONA_EXPR_LAUGH__: "<laugh>",
  __RONA_EXPR_SIGH__: "<sigh>",
  __RONA_EXPR_BREATH__: "<breath>"
};
function stripNestedParens(input) {
  let prev = input;
  for (let i = 0; i < 6; i++) {
    const next = prev.replace(/\([^()]*\)/g, " ").replace(/（[^（）]*）/g, " ");
    if (next === prev) break;
    prev = next;
  }
  return prev;
}
function stripAsteriskNarration(input) {
  return input.replace(/\*\*([^*\n]+?)\*\*/g, "$1").replace(/\*([^*\r\n]+?)\*/g, " ").replace(/\*([^*]+?)\*/g, " ");
}
function normalizeEllipsisForTts(rawText) {
  if (typeof rawText !== "string" || !rawText) return "";
  let text = rawText;
  const MARKER = "__RONA_ELLIPSIS__";
  text = text.replace(/(?:[…⋯]+|\.{2,})(?:\s*(?:[…⋯]+|\.{2,}))*/g, MARKER);
  if (!text.includes(MARKER)) return rawText;
  text = text.replace(new RegExp(`(^|\\n)([ \\t]*["'\u201C\u201D\u2018\u2019(\\[\\s]*)${MARKER}[ \\t]*`, "g"), "$1$2");
  text = text.replace(new RegExp(`[ \\t]*${MARKER}[ \\t]*([!?]+)`, "g"), "$1");
  text = text.replace(new RegExp(`[ \\t]*${MARKER}(?=[ \\t]*["'\u201D\u2019)\\]]*(?:\\r?\\n|$))`, "g"), ".");
  text = text.replace(new RegExp(`[,;][ \\t]*${MARKER}[ \\t]*`, "g"), ", ");
  text = text.replace(new RegExp(`[ \\t]*${MARKER}[ \\t]*[,;]`, "g"), ", ");
  text = text.replace(new RegExp(`[ \\t]*${MARKER}[ \\t]*`, "g"), ", ");
  text = text.replace(/([.!?])[ \t]*,[ \t]*/g, "$1 ");
  text = text.replace(/[ \t]+([.,!?])/g, "$1");
  text = text.replace(/,[ \t]*,+/g, ", ");
  text = text.replace(/^[ \t]*,[ \t]*/gm, "");
  text = text.replace(/[ \t]{2,}/g, " ");
  return text.trim();
}
function cleanupPunctuationAndWhitespace(input) {
  let s = input;
  s = normalizeEllipsisForTts(s);
  s = s.replace(/[~～]{2,}/g, "~");
  s = s.replace(/([!?])\1{2,}/g, "$1$1");
  s = s.replace(/[ \t]+/g, " ");
  s = s.replace(/\s*,\s*,+/g, ", ");
  s = s.replace(/\r?\n{2,}/g, "\n");
  s = s.replace(/[ \t]*\n[ \t]*/g, "\n");
  return s.trim();
}
function hasSpeakableContent(text) {
  const withoutTags = text.replace(/<(?:laugh|sigh|breath)>/gi, "").replace(/__RONA_EXPR_[A-Z]+__/g, "");
  return /[가-힣a-zA-Z0-9]/.test(withoutTags);
}
function splitKoreanIntoChunks(text, maxChunkChars) {
  const limit = Math.max(20, Math.min(1e3, Math.trunc(maxChunkChars)));
  const paragraphs = text.split(/\n+/).map((p) => p.trim()).filter(Boolean);
  const sentences = [];
  for (const para of paragraphs) {
    const parts = [];
    let start = 0;
    const boundaryRe = /([.!?~…]+|[요다죠네까](?=[.!?"'”’\s]|$))(["'”’)\]]*)(?:\s+|$)/g;
    let m;
    while ((m = boundaryRe.exec(para)) !== null) {
      const end = m.index + m[0].length;
      const candidate = para.slice(start, end).trim();
      const isSyllableEnding = /^[요다죠네까]$/.test(m[1]);
      if (isSyllableEnding) {
        const nextChar = para[m.index + 1] ?? "";
        const followedBySpaceOrEnd = nextChar === "" || /[\s.!?"'”’]/.test(nextChar);
        if (!followedBySpaceOrEnd || candidate.length < 6) {
          continue;
        }
      }
      if (candidate) {
        parts.push(candidate);
        start = end;
      }
    }
    const tail = para.slice(start).trim();
    if (tail) parts.push(tail);
    if (parts.length === 0 && para) parts.push(para);
    sentences.push(...parts);
  }
  const chunks = [];
  let current = "";
  const pushOversized = (seg) => {
    let rest = seg.trim();
    while (rest.length > limit) {
      const slice = rest.slice(0, limit);
      let cut = -1;
      for (const re of [/[.!?~…]\s+/g, /,\s+/g, /[요다죠네까]\s+/g, /\s+/g]) {
        let lastEnd = -1;
        let match;
        while ((match = re.exec(slice)) !== null) {
          lastEnd = match.index + match[0].length;
        }
        if (lastEnd >= Math.floor(limit * 0.45)) {
          cut = lastEnd;
          break;
        }
      }
      if (cut <= 0) cut = limit;
      const head = rest.slice(0, cut).trim();
      if (head) chunks.push(head);
      rest = rest.slice(cut).trim();
    }
    if (rest) {
      current = rest;
    }
  };
  for (const sentence of sentences) {
    if (!sentence) continue;
    if (!current) {
      if (sentence.length <= limit) {
        current = sentence;
      } else {
        pushOversized(sentence);
      }
      continue;
    }
    if (current.length + 1 + sentence.length <= limit) {
      current = `${current} ${sentence}`;
    } else {
      chunks.push(current);
      current = "";
      if (sentence.length <= limit) {
        current = sentence;
      } else {
        pushOversized(sentence);
      }
    }
  }
  if (current) chunks.push(current);
  return chunks.map((c) => c.trim()).filter((c) => c.length > 0 && hasSpeakableContent(c));
}
function prepareKoreanTtsChunks(rawText, opts = {}) {
  if (typeof rawText !== "string" || !rawText.trim()) return [];
  const readNarration = opts.readNarration === true;
  const preserveExpressiveTags = opts.preserveExpressiveTags === true;
  const maxChunkChars = typeof opts.maxChunkChars === "number" && Number.isFinite(opts.maxChunkChars) && opts.maxChunkChars > 0 ? Math.trunc(opts.maxChunkChars) : 200;
  let text = rawText.normalize("NFC");
  text = text.replace(/\[\[\s*EMO\s*:\s*[a-zA-Z0-9가-힣_-]{1,36}(?:\s*:\s*[0-9]*\.?[0-9]+)?\s*\]\]/gi, " ");
  text = text.replace(/<think>[\s\S]*?<\/think>/gi, " ");
  text = text.replace(/<think>[\s\S]*$/gi, " ");
  text = text.replace(/<tool_call>[\s\S]*?<\/tool_call>/gi, " ");
  text = text.replace(/<tool_call>[\s\S]*$/gi, " ");
  text = text.replace(/```[\s\S]*?```/g, " ");
  text = text.replace(/`([^`\n]+)`/g, "$1");
  text = text.replace(/!\[[^\]]*\]\([^)]*\)/g, " ");
  text = text.replace(/\[([^\]]+)\]\((?:https?:\/\/|\/|#)[^)]*\)/g, "$1");
  text = text.replace(/https?:\/\/[^\s<>()]+/gi, " ");
  if (preserveExpressiveTags) {
    text = text.replace(/<(laugh|sigh|breath)>/gi, (_m, tag) => {
      const key = tag.toLowerCase();
      return ` ${EXPRESSIVE_TAG_TOKENS[key] || ""} `;
    });
  } else {
    text = text.replace(/<(?:laugh|sigh|breath)>/gi, ", ");
  }
  text = text.replace(/<[^>]+>/g, " ");
  text = text.replace(/^[ \t]*(?:#{1,6}|>|[-•])+[ \t]+/gm, "");
  const beforeNarrationStrip = text;
  if (!readNarration) {
    const stripped = stripAsteriskNarration(stripNestedParens(text));
    if (hasSpeakableContent(stripped)) {
      text = stripped;
    } else {
      text = beforeNarrationStrip.replace(/[()*（）]/g, " ");
    }
  } else {
    text = text.replace(/\*+/g, " ");
  }
  text = cleanupPunctuationAndWhitespace(text);
  if (preserveExpressiveTags) {
    for (const [placeholder, tag] of Object.entries(EXPRESSIVE_TAG_RESTORE)) {
      text = text.split(placeholder).join(tag);
    }
    text = text.replace(/[ \t]+/g, " ").trim();
  }
  if (!text || !hasSpeakableContent(text)) return [];
  return splitKoreanIntoChunks(text, maxChunkChars);
}
var KOREAN_HALLUCINATION_EXACT_PATTERNS = [
  /^mbc\s*뉴스(?:\s*[가-힣]{1,6}(?:입니다)?)?$/i,
  /^시청\s*해\s*주셔서\s*감사합니다$/,
  /^구독과\s*좋아요(?:\s*(?:부탁드립니다|눌러주세요|감사합니다|알림\s*설정까지))?$/,
  /^자막\s*제공(?:\s*(?:및\s*광고\s*문의|배달의민족|한국어))?$/,
  /^진행에\s*[가-힣\s]{0,12}$/,
  /^영상\s*편집\s*[가-힣\s]{0,12}$/
];
function filterKoreanSttHallucinations(transcript) {
  if (typeof transcript !== "string") return "";
  let text = transcript.normalize("NFC");
  text = text.replace(/<\|[^|>]+\|>/g, " ");
  text = text.replace(/\s+/g, " ").trim();
  if (!text) return "";
  const segments = text.split(/(?<=[.!?…])\s+|\n+/).map((seg) => seg.replace(/^["'“”‘’(\[\s]+|["'“”‘’)\]\s.!?,~…]+$/g, "").trim()).filter(Boolean);
  if (segments.length === 0) return "";
  const allHallucination = segments.every(
    (seg) => KOREAN_HALLUCINATION_EXACT_PATTERNS.some((re) => re.test(seg))
  );
  if (allHallucination) {
    return "";
  }
  return text;
}

// src/voiceBankStore.ts
import { execFile as execFile4 } from "node:child_process";
import { randomBytes as randomBytes2 } from "node:crypto";
import {
  copyFileSync as copyFileSync2,
  existsSync as existsSync11,
  mkdirSync as mkdirSync7,
  mkdtempSync,
  readdirSync as readdirSync4,
  readFileSync as readFileSync5,
  renameSync as renameSync6,
  rmSync as rmSync6,
  writeFileSync as writeFileSync5
} from "node:fs";
import os5 from "node:os";
import path11 from "node:path";
import { promisify } from "node:util";
var execFileAsync = promisify(execFile4);
var TARGET_VOICE_SAMPLE_RATE = 44100;
var STT_SAMPLE_RATE = 16e3;
var SILENCE_RMS_THRESHOLD = Math.pow(10, -40 / 20);
var TARGET_RMS_LEVEL = Math.pow(10, -20 / 20);
var MAX_GAIN_LINEAR = Math.pow(10, 12 / 20);
var PEAK_CEILING_LINEAR = Math.pow(10, -3 / 20);
var MIN_DURATION_SEC = 0.8;
var MAX_DURATION_SEC = 15;
var CROP_SEARCH_START_SEC = 6;
var LEADING_PAD_MS = 60;
var TRAILING_PAD_MS = 180;
var FRAME_MS = 20;
function voicesDir(customRoot) {
  return path11.join(customRoot || appRoot(), "voices");
}
function voicesIndexFile(dir) {
  return path11.join(dir, "index.json");
}
function promptTextFile(dir) {
  return path11.join(dir, "prompt_text");
}
function isValidVoiceId(id) {
  return /^[a-zA-Z0-9_-]{1,64}$/.test(id);
}
function sanitizeVoiceId(raw) {
  if (raw) {
    const cleaned = raw.trim().replace(/[^a-zA-Z0-9_-]+/g, "_").replace(/^_+|_+$/g, "").slice(0, 48);
    if (cleaned && isValidVoiceId(cleaned)) return cleaned;
  }
  return `v_${Date.now().toString(36)}_${randomBytes2(4).toString("hex")}`;
}
function atomicWriteFile(filePath, data) {
  mkdirSync7(path11.dirname(filePath), { recursive: true });
  const tmp = `${filePath}.${process.pid}.${randomBytes2(4).toString("hex")}.tmp`;
  writeFileSync5(tmp, data);
  renameSync6(tmp, filePath);
}
function parseWavBuffer(buf) {
  if (buf.length < 44) return null;
  if (buf.toString("ascii", 0, 4) !== "RIFF" || buf.toString("ascii", 8, 12) !== "WAVE") {
    return null;
  }
  let audioFormat = 0;
  let numChannels = 0;
  let sampleRate = 0;
  let bitsPerSample = 0;
  let dataOffset = -1;
  let dataSize = 0;
  let offset = 12;
  while (offset + 8 <= buf.length) {
    const chunkId = buf.toString("ascii", offset, offset + 4);
    const chunkSize = buf.readUInt32LE(offset + 4);
    const bodyStart = offset + 8;
    const bodyEnd = Math.min(buf.length, bodyStart + chunkSize);
    if (chunkId === "fmt " && chunkSize >= 16 && bodyStart + 16 <= buf.length) {
      audioFormat = buf.readUInt16LE(bodyStart);
      numChannels = buf.readUInt16LE(bodyStart + 2);
      sampleRate = buf.readUInt32LE(bodyStart + 4);
      bitsPerSample = buf.readUInt16LE(bodyStart + 14);
      if (audioFormat === 65534 && chunkSize >= 40 && bodyStart + 40 <= buf.length) {
        audioFormat = buf.readUInt16LE(bodyStart + 24);
      }
    } else if (chunkId === "data") {
      dataOffset = bodyStart;
      dataSize = bodyEnd - bodyStart;
      break;
    }
    offset = bodyStart + chunkSize + chunkSize % 2;
  }
  if (dataOffset < 0 || dataSize <= 0 || numChannels <= 0 || sampleRate <= 0 || bitsPerSample <= 0) {
    return null;
  }
  const bytesPerSample = Math.floor(bitsPerSample / 8);
  const frameStride = bytesPerSample * numChannels;
  if (frameStride <= 0) return null;
  const totalFrames = Math.floor(dataSize / frameStride);
  const mono = new Float32Array(totalFrames);
  for (let i = 0; i < totalFrames; i++) {
    let sum = 0;
    const frameBase = dataOffset + i * frameStride;
    for (let ch = 0; ch < numChannels; ch++) {
      const pos = frameBase + ch * bytesPerSample;
      let val = 0;
      if (audioFormat === 1) {
        if (bitsPerSample === 16) {
          val = buf.readInt16LE(pos) / 32768;
        } else if (bitsPerSample === 24) {
          const b0 = buf[pos];
          const b1 = buf[pos + 1];
          const b2 = buf[pos + 2];
          let raw = b0 | b1 << 8 | b2 << 16;
          if (raw & 8388608) raw |= ~16777215;
          val = raw / 8388608;
        } else if (bitsPerSample === 32) {
          val = buf.readInt32LE(pos) / 2147483648;
        } else if (bitsPerSample === 8) {
          val = (buf[pos] - 128) / 128;
        }
      } else if (audioFormat === 3) {
        if (bitsPerSample === 32) {
          val = buf.readFloatLE(pos);
        } else if (bitsPerSample === 64) {
          val = buf.readDoubleLE(pos);
        }
      } else {
        return null;
      }
      sum += Number.isFinite(val) ? val : 0;
    }
    mono[i] = Math.max(-1, Math.min(1, sum / numChannels));
  }
  return { samples: mono, sampleRate };
}
function encodeWav16BitMono(samples, sampleRate) {
  const numSamples = samples.length;
  const dataBytes = numSamples * 2;
  const buf = Buffer.alloc(44 + dataBytes);
  buf.write("RIFF", 0, 4, "ascii");
  buf.writeUInt32LE(36 + dataBytes, 4);
  buf.write("WAVE", 8, 4, "ascii");
  buf.write("fmt ", 12, 4, "ascii");
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write("data", 36, 4, "ascii");
  buf.writeUInt32LE(dataBytes, 40);
  for (let i = 0; i < numSamples; i++) {
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    const int16 = clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);
    buf.writeInt16LE(Math.max(-32768, Math.min(32767, int16)), 44 + i * 2);
  }
  return buf;
}
function resampleFloat32(samples, fromRate, toRate) {
  if (fromRate === toRate || samples.length === 0) {
    return new Float32Array(samples);
  }
  const ratio = fromRate / toRate;
  const outLen = Math.max(1, Math.round(samples.length / ratio));
  const out = new Float32Array(outLen);
  const lastIdx = samples.length - 1;
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = samples[Math.min(idx, lastIdx)];
    const s1 = samples[Math.min(idx + 1, lastIdx)];
    out[i] = s0 + (s1 - s0) * frac;
  }
  return out;
}
function mergeWavBuffersWithSilence(wavBuffers, gapMs = 120, targetSampleRate) {
  const decoded = [];
  for (const buf of wavBuffers) {
    const parsed = parseWavBuffer(buf);
    if (parsed && parsed.samples.length > 0) decoded.push(parsed);
  }
  if (decoded.length === 0) {
    return encodeWav16BitMono(new Float32Array(0), targetSampleRate || TARGET_VOICE_SAMPLE_RATE);
  }
  const sr = targetSampleRate || decoded[0].sampleRate;
  const resampled = decoded.map(
    (d) => d.sampleRate === sr ? d.samples : resampleFloat32(d.samples, d.sampleRate, sr)
  );
  const gapSamples = Math.max(0, Math.round(sr * gapMs / 1e3));
  const totalLen = resampled.reduce((acc, s) => acc + s.length, 0) + gapSamples * Math.max(0, resampled.length - 1);
  const merged = new Float32Array(totalLen);
  let cursor = 0;
  for (let i = 0; i < resampled.length; i++) {
    merged.set(resampled[i], cursor);
    cursor += resampled[i].length;
    if (i < resampled.length - 1) {
      cursor += gapSamples;
    }
  }
  return encodeWav16BitMono(merged, sr);
}
function mergeWavBuffersWithVariableSilence(wavBuffers, gapMsList, targetSampleRate) {
  const decoded = [];
  const keptGaps = [];
  for (let i = 0; i < wavBuffers.length; i++) {
    const parsed = parseWavBuffer(wavBuffers[i]);
    if (parsed && parsed.samples.length > 0) {
      decoded.push(parsed);
      keptGaps.push(typeof gapMsList[i] === "number" && Number.isFinite(gapMsList[i]) ? gapMsList[i] : 120);
    }
  }
  if (decoded.length === 0) {
    return encodeWav16BitMono(new Float32Array(0), targetSampleRate || TARGET_VOICE_SAMPLE_RATE);
  }
  const sr = targetSampleRate || decoded[0].sampleRate;
  const resampled = decoded.map(
    (d) => d.sampleRate === sr ? d.samples : resampleFloat32(d.samples, d.sampleRate, sr)
  );
  const gapSamplesPerBoundary = [];
  let totalGapSamples = 0;
  for (let i = 0; i < resampled.length - 1; i++) {
    const gapMs = Math.max(0, Math.min(1200, keptGaps[i] ?? 120));
    const samples = Math.round(sr * gapMs / 1e3);
    gapSamplesPerBoundary.push(samples);
    totalGapSamples += samples;
  }
  const totalLen = resampled.reduce((acc, s) => acc + s.length, 0) + totalGapSamples;
  const merged = new Float32Array(totalLen);
  let cursor = 0;
  for (let i = 0; i < resampled.length; i++) {
    merged.set(resampled[i], cursor);
    cursor += resampled[i].length;
    if (i < resampled.length - 1) {
      cursor += gapSamplesPerBoundary[i];
    }
  }
  return encodeWav16BitMono(merged, sr);
}
function compressExcessiveWavSilence(wavBuffer, options = {}) {
  const parsed = parseWavBuffer(wavBuffer);
  if (!parsed || parsed.samples.length === 0 || parsed.sampleRate <= 0) {
    return wavBuffer;
  }
  const sr = parsed.sampleRate;
  const samples = parsed.samples;
  const threshold = typeof options.silenceThresholdLinear === "number" && Number.isFinite(options.silenceThresholdLinear) ? Math.max(5e-4, options.silenceThresholdLinear) : 8e-3;
  const frameMs = Math.max(5, Math.min(50, Math.round(options.frameMs ?? 20)));
  const frameSize = Math.max(1, Math.round(sr * frameMs / 1e3));
  const maxLeadSamples = Math.max(0, Math.round(sr * (options.maxLeadingSilenceMs ?? 80) / 1e3));
  const maxTrailSamples = Math.max(0, Math.round(sr * (options.maxTrailingSilenceMs ?? 220) / 1e3));
  const triggerInternalSamples = Math.max(
    frameSize,
    Math.round(sr * (options.internalSilenceTriggerMs ?? 550) / 1e3)
  );
  const maxInternalSamples = Math.max(
    0,
    Math.min(triggerInternalSamples, Math.round(sr * (options.maxInternalSilenceMs ?? 360) / 1e3))
  );
  const fadeSamples = Math.max(0, Math.round(sr * (options.fadeMs ?? 8) / 1e3));
  const frameCount = Math.ceil(samples.length / frameSize);
  const isSilentFrame = new Uint8Array(frameCount);
  let firstActiveFrame = -1;
  let lastActiveFrame = -1;
  for (let f2 = 0; f2 < frameCount; f2++) {
    const start = f2 * frameSize;
    const end = Math.min(samples.length, start + frameSize);
    let sumSq = 0;
    const count = end - start;
    for (let i = start; i < end; i++) {
      const v = samples[i];
      sumSq += v * v;
    }
    const rms = count > 0 ? Math.sqrt(sumSq / count) : 0;
    if (rms < threshold) {
      isSilentFrame[f2] = 1;
    } else {
      if (firstActiveFrame === -1) firstActiveFrame = f2;
      lastActiveFrame = f2;
    }
  }
  if (firstActiveFrame === -1) {
    if (samples.length <= maxTrailSamples) return wavBuffer;
    return encodeWav16BitMono(samples.subarray(0, maxTrailSamples), sr);
  }
  const activeStart = Math.max(0, firstActiveFrame * frameSize - maxLeadSamples);
  const activeEnd = Math.min(samples.length, (lastActiveFrame + 1) * frameSize + maxTrailSamples);
  let modified = activeStart > 0 || activeEnd < samples.length;
  const keptRanges = [];
  let cursor = activeStart;
  let f = firstActiveFrame;
  while (f <= lastActiveFrame) {
    if (!isSilentFrame[f]) {
      f++;
      continue;
    }
    const runStartFrame = f;
    while (f <= lastActiveFrame && isSilentFrame[f]) f++;
    const runEndFrame = f;
    const silStart = Math.max(activeStart, runStartFrame * frameSize);
    const silEnd = Math.min(activeEnd, runEndFrame * frameSize);
    const silLen = silEnd - silStart;
    if (silLen > triggerInternalSamples) {
      modified = true;
      const keepHead = Math.floor(maxInternalSamples / 2);
      const keepTail = maxInternalSamples - keepHead;
      const cutStart = silStart + keepHead;
      const cutEnd = silEnd - keepTail;
      if (cutStart > cursor) {
        keptRanges.push({ start: cursor, end: cutStart });
      }
      cursor = cutEnd;
    }
  }
  if (activeEnd > cursor) {
    keptRanges.push({ start: cursor, end: activeEnd });
  }
  if (!modified) {
    return wavBuffer;
  }
  const totalOut = keptRanges.reduce((acc, r) => acc + (r.end - r.start), 0);
  const out = new Float32Array(totalOut);
  let writePos = 0;
  for (let rIdx = 0; rIdx < keptRanges.length; rIdx++) {
    const { start, end } = keptRanges[rIdx];
    const len = end - start;
    const seg = samples.subarray(start, end);
    out.set(seg, writePos);
    if (fadeSamples > 0 && len > 2) {
      const fLen = Math.min(fadeSamples, Math.floor(len / 2));
      if (rIdx > 0 || start > 0) {
        for (let i = 0; i < fLen; i++) {
          out[writePos + i] *= i / fLen;
        }
      }
      if (rIdx < keptRanges.length - 1 || end < samples.length) {
        for (let i = 0; i < fLen; i++) {
          out[writePos + len - 1 - i] *= i / fLen;
        }
      }
    }
    writePos += len;
  }
  return encodeWav16BitMono(out, sr);
}
function detectRawPcmSampleRate(mimeType, fileName, explicitRate) {
  if (typeof explicitRate === "number" && Number.isFinite(explicitRate) && explicitRate >= 8e3 && explicitRate <= 192e3) {
    return Math.round(explicitRate);
  }
  const combined = `${mimeType || ""} ${fileName || ""}`.toLowerCase();
  const explicitMatch = combined.match(/pcm[_-]?(\d{4,6})/);
  if (explicitMatch) {
    const r = Number.parseInt(explicitMatch[1], 10);
    if (r >= 8e3 && r <= 192e3) return r;
  }
  const rateParam = combined.match(/rate=(\d{4,6})/);
  if (rateParam) {
    const r = Number.parseInt(rateParam[1], 10);
    if (r >= 8e3 && r <= 192e3) return r;
  }
  if (combined.includes(".pcm") || combined.includes("audio/pcm") || combined.includes("audio/l16") || combined.includes("audio/x-raw")) {
    return 44100;
  }
  return null;
}
function decodeRawPcmS16Le(buf, sampleRate) {
  const numSamples = Math.floor(buf.length / 2);
  const samples = new Float32Array(numSamples);
  for (let i = 0; i < numSamples; i++) {
    samples[i] = buf.readInt16LE(i * 2) / 32768;
  }
  return { samples, sampleRate };
}
function findFfmpegBinary(runtimeDir) {
  const exe = process.platform === "win32" ? ".exe" : "";
  const candidates = [];
  if (runtimeDir) {
    candidates.push(
      path11.join(runtimeDir, `ffmpeg${exe}`),
      path11.join(runtimeDir, "ffmpeg", `ffmpeg${exe}`),
      path11.join(runtimeDir, "ffmpeg", "bin", `ffmpeg${exe}`),
      path11.join(runtimeDir, "audio-cpp", `ffmpeg${exe}`)
    );
  }
  for (const c of candidates) {
    if (c && existsSync11(c)) return c;
  }
  const envPath = String(process.env.PATH || process.env.Path || "");
  for (const dir of envPath.split(path11.delimiter)) {
    if (!dir) continue;
    const candidate = path11.join(dir, `ffmpeg${exe}`);
    if (existsSync11(candidate)) return candidate;
  }
  return "";
}
async function decodeWithFfmpegIfAvailable(buffer, fileName, runtimeDir) {
  const ffmpegBin = findFfmpegBinary(runtimeDir);
  if (!ffmpegBin) return null;
  const tmpDir = mkdtempSync(path11.join(os5.tmpdir(), "rona-voice-ffmpeg-"));
  try {
    const ext = path11.extname(fileName || "") || ".bin";
    const inFile = path11.join(tmpDir, `in${ext}`);
    const outFile = path11.join(tmpDir, "out.wav");
    writeFileSync5(inFile, buffer);
    await execFileAsync(
      ffmpegBin,
      ["-y", "-i", inFile, "-ac", "1", "-ar", String(TARGET_VOICE_SAMPLE_RATE), "-sample_fmt", "s16", "-f", "wav", outFile],
      { timeout: 3e4, windowsHide: true, maxBuffer: 4 * 1024 * 1024 }
    );
    if (!existsSync11(outFile)) return null;
    return parseWavBuffer(readFileSync5(outFile));
  } finally {
    rmSync6(tmpDir, { recursive: true, force: true });
  }
}
function computeFrameRms(samples, start, len) {
  const end = Math.min(samples.length, start + len);
  if (end <= start) return 0;
  let sumSq = 0;
  for (let i = start; i < end; i++) {
    const s = samples[i];
    sumSq += s * s;
  }
  return Math.sqrt(sumSq / (end - start));
}
function computeWaveformPeaks(samples, bins = 64) {
  if (samples.length === 0) return [];
  const count = Math.min(bins, samples.length);
  const step = samples.length / count;
  const peaks = [];
  for (let i = 0; i < count; i++) {
    const s = Math.floor(i * step);
    const e = Math.min(samples.length, Math.max(s + 1, Math.floor((i + 1) * step)));
    let maxAbs = 0;
    for (let j = s; j < e; j++) {
      const v = Math.abs(samples[j]);
      if (v > maxAbs) maxAbs = v;
    }
    peaks.push(Number(maxAbs.toFixed(4)));
  }
  return peaks;
}
async function conditionReferenceAudioToWav(input) {
  if (!input.buffer || input.buffer.length === 0) {
    throw new Error("\uC624\uB514\uC624 \uB370\uC774\uD130\uAC00 \uBE44\uC5B4 \uC788\uC2B5\uB2C8\uB2E4.");
  }
  let decoded = parseWavBuffer(input.buffer);
  if (!decoded) {
    const pcmRate = detectRawPcmSampleRate(input.mimeType, input.fileName, input.pcmSampleRate);
    if (pcmRate) {
      decoded = decodeRawPcmS16Le(input.buffer, pcmRate);
    } else {
      decoded = await decodeWithFfmpegIfAvailable(input.buffer, input.fileName, input.runtimeDir);
      if (!decoded) {
        throw new Error(
          "\uBE0C\uB77C\uC6B0\uC800 \uC624\uB514\uC624 \uBCC0\uD658(WebAudio)\uC744 \uAC70\uCE58\uC9C0 \uC54A\uC740 \uC555\uCD95 \uC624\uB514\uC624(.mp3/.m4a/.ogg)\uB97C \uC11C\uBC84\uC5D0\uC11C \uC9C1\uC811 \uB514\uCF54\uB529\uD558\uB824\uBA74 ffmpeg\uAC00 \uD544\uC694\uD569\uB2C8\uB2E4. RONA \uC571\uC5D0\uC11C \uBCF4\uC774\uC2A4 \uD30C\uC77C\uC744 \uC120\uD0DD\uD558\uBA74 \uBCC4\uB3C4 \uC124\uCE58 \uC5C6\uC774 \uC790\uB3D9\uC73C\uB85C WAV\uB85C \uBCC0\uD658\uB418\uC5B4 \uB4F1\uB85D\uB429\uB2C8\uB2E4."
        );
      }
    }
  }
  let samples = decoded.sampleRate === TARGET_VOICE_SAMPLE_RATE ? new Float32Array(decoded.samples) : resampleFloat32(decoded.samples, decoded.sampleRate, TARGET_VOICE_SAMPLE_RATE);
  const sr = TARGET_VOICE_SAMPLE_RATE;
  const originalDurationSec = samples.length / sr;
  const hasStart = typeof input.trimStartSec === "number" && Number.isFinite(input.trimStartSec) && input.trimStartSec > 0;
  const hasEnd = typeof input.trimEndSec === "number" && Number.isFinite(input.trimEndSec) && input.trimEndSec > 0;
  if (hasStart || hasEnd) {
    const startIdx = hasStart ? Math.max(0, Math.min(samples.length, Math.round(input.trimStartSec * sr))) : 0;
    const endIdx = hasEnd ? Math.max(startIdx, Math.min(samples.length, Math.round(input.trimEndSec * sr))) : samples.length;
    samples = samples.subarray(startIdx, endIdx);
  }
  const frameLen = Math.round(sr * FRAME_MS / 1e3);
  const frameCount = Math.ceil(samples.length / frameLen);
  let firstActiveFrame = -1;
  let lastActiveFrame = -1;
  for (let f = 0; f < frameCount; f++) {
    const rms = computeFrameRms(samples, f * frameLen, frameLen);
    if (rms >= SILENCE_RMS_THRESHOLD) {
      if (firstActiveFrame < 0) firstActiveFrame = f;
      lastActiveFrame = f;
    }
  }
  let trimmedLeadingSec = 0;
  let trimmedTrailingSec = 0;
  let activeSlice;
  if (firstActiveFrame >= 0 && lastActiveFrame >= firstActiveFrame) {
    const startSample = firstActiveFrame * frameLen;
    const endSample = Math.min(samples.length, (lastActiveFrame + 1) * frameLen);
    trimmedLeadingSec = startSample / sr;
    trimmedTrailingSec = (samples.length - endSample) / sr;
    activeSlice = new Float32Array(samples.subarray(startSample, endSample));
  } else {
    activeSlice = new Float32Array(samples);
  }
  const leadPadSamples = Math.round(sr * LEADING_PAD_MS / 1e3);
  const trailPadSamples = Math.round(sr * TRAILING_PAD_MS / 1e3);
  const maxTotalSamples = Math.round(MAX_DURATION_SEC * sr);
  const maxActiveSamples = maxTotalSamples - leadPadSamples - trailPadSamples;
  const rawConditionedSec = (activeSlice.length + leadPadSamples + trailPadSamples) / sr;
  if (rawConditionedSec < MIN_DURATION_SEC || activeSlice.length / sr < 0.55) {
    throw new Error("\uB808\uD37C\uB7F0\uC2A4 \uC74C\uC131\uC774 \uB108\uBB34 \uC9E7\uC2B5\uB2C8\uB2E4. \uCD5C\uC18C 0.8\uCD08 \uC774\uC0C1\uC758 \uB610\uB837\uD55C \uD55C\uAD6D\uC5B4 \uBC1C\uD654\uB97C \uC120\uD0DD\uD574 \uC8FC\uC138\uC694.");
  }
  if (activeSlice.length > maxActiveSamples) {
    const searchStartSample = Math.min(
      Math.max(0, Math.round(CROP_SEARCH_START_SEC * sr) - leadPadSamples),
      maxActiveSamples
    );
    const searchEndSample = maxActiveSamples;
    let bestCut = searchEndSample;
    let minRms = Number.POSITIVE_INFINITY;
    for (let pos = searchStartSample; pos + frameLen <= searchEndSample; pos += frameLen) {
      const rms = computeFrameRms(activeSlice, pos, frameLen);
      if (rms < minRms) {
        minRms = rms;
        bestCut = pos + Math.floor(frameLen / 2);
      }
    }
    activeSlice = new Float32Array(activeSlice.subarray(0, Math.min(bestCut, maxActiveSamples)));
    const fadeLen = Math.min(activeSlice.length, Math.round(sr * 0.015));
    for (let i = 0; i < fadeLen; i++) {
      const factor = (fadeLen - 1 - i) / Math.max(1, fadeLen);
      activeSlice[activeSlice.length - fadeLen + i] *= factor;
    }
  }
  const edgeFade = Math.min(Math.floor(activeSlice.length / 4), Math.round(sr * 5e-3));
  for (let i = 0; i < edgeFade; i++) {
    const f = i / Math.max(1, edgeFade);
    activeSlice[i] *= f;
    activeSlice[activeSlice.length - 1 - i] *= f;
  }
  const padded = new Float32Array(leadPadSamples + activeSlice.length + trailPadSamples);
  padded.set(activeSlice, leadPadSamples);
  let activeSumSq = 0;
  let activeCount = 0;
  let peak = 0;
  for (let i = 0; i < padded.length; i++) {
    const v = padded[i];
    const abs = Math.abs(v);
    if (abs > peak) peak = abs;
  }
  const activeFrames = Math.ceil(activeSlice.length / frameLen);
  for (let f = 0; f < activeFrames; f++) {
    const start = f * frameLen;
    const end = Math.min(activeSlice.length, start + frameLen);
    const rms = computeFrameRms(activeSlice, start, end - start);
    if (rms >= SILENCE_RMS_THRESHOLD) {
      for (let i = start; i < end; i++) {
        activeSumSq += activeSlice[i] * activeSlice[i];
      }
      activeCount += end - start;
    }
  }
  const effectiveRms = activeCount > 0 ? Math.sqrt(activeSumSq / activeCount) : computeFrameRms(activeSlice, 0, activeSlice.length);
  let gain = 1;
  if (effectiveRms > 1e-6) {
    gain = Math.min(MAX_GAIN_LINEAR, TARGET_RMS_LEVEL / effectiveRms);
  }
  if (peak > 1e-6 && peak * gain > PEAK_CEILING_LINEAR) {
    gain = PEAK_CEILING_LINEAR / peak;
  }
  let peakAfter = 0;
  for (let i = 0; i < padded.length; i++) {
    const scaled = Math.max(-1, Math.min(1, padded[i] * gain));
    padded[i] = scaled;
    const abs = Math.abs(scaled);
    if (abs > peakAfter) peakAfter = abs;
  }
  const gainDb = gain > 0 ? 20 * Math.log10(gain) : 0;
  const wav44k = encodeWav16BitMono(padded, sr);
  const resampled16k = resampleFloat32(padded, sr, STT_SAMPLE_RATE);
  const wav16k = encodeWav16BitMono(resampled16k, STT_SAMPLE_RATE);
  return {
    wav44k,
    wav16k,
    sampleRate: sr,
    durationSec: Number((padded.length / sr).toFixed(3)),
    originalDurationSec: Number(originalDurationSec.toFixed(3)),
    trimmedLeadingSec: Number(trimmedLeadingSec.toFixed(3)),
    trimmedTrailingSec: Number(trimmedTrailingSec.toFixed(3)),
    gainDb: Number(gainDb.toFixed(2)),
    peakLinear: Number(peakAfter.toFixed(4)),
    peaks: computeWaveformPeaks(padded, 64)
  };
}
function ensurePromptTextTerminalPunctuation(promptText) {
  const clean = promptText.normalize("NFC").replace(/\s+/g, " ").trim();
  if (!clean) return "";
  if (/[.!?。！？…]$/.test(clean)) return clean;
  return `${clean}.`;
}
var VoiceBankStore = class {
  dir;
  legacyDir;
  constructor(customRoot) {
    this.dir = voicesDir(customRoot);
    mkdirSync7(this.dir, { recursive: true });
    const cwdVoices = path11.resolve(process.cwd(), "voices");
    this.legacyDir = !customRoot && cwdVoices !== path11.resolve(this.dir) ? cwdVoices : null;
  }
  readPromptTextMap(dir) {
    const map = /* @__PURE__ */ new Map();
    const pf = promptTextFile(dir);
    if (!existsSync11(pf)) return map;
    try {
      const lines = readFileSync5(pf, "utf8").split(/\r?\n/);
      for (const line2 of lines) {
        const sep = line2.indexOf("|");
        if (sep <= 0) continue;
        const id = line2.slice(0, sep).trim();
        const prompt = line2.slice(sep + 1).trim();
        if (id && prompt) map.set(id, prompt);
      }
    } catch {
    }
    return map;
  }
  readOrRecoverEntriesFromDir(dir, persistIfRecovered) {
    const idxFile = voicesIndexFile(dir);
    let parsedEntries = [];
    if (existsSync11(idxFile)) {
      try {
        const parsed = JSON.parse(readFileSync5(idxFile, "utf8"));
        if (Array.isArray(parsed)) {
          parsedEntries = parsed.filter(
            (item) => Boolean(item && typeof item === "object" && typeof item.id === "string")
          ).map((entry) => {
            const embPath = path11.join(dir, `${entry.id}.embedding.npy`);
            const wavFile = entry.wavFile || `${entry.id}.wav`;
            return {
              ...entry,
              wavFile,
              savedFilePath: path11.join(dir, wavFile),
              hasEmbedding: existsSync11(embPath),
              embeddingFile: existsSync11(embPath) ? `${entry.id}.embedding.npy` : entry.embeddingFile
            };
          });
        }
      } catch {
        parsedEntries = [];
      }
    }
    const knownIds = new Set(parsedEntries.map((e) => e.id));
    const knownWavFiles = new Set(parsedEntries.map((e) => e.wavFile));
    const promptMap = this.readPromptTextMap(dir);
    let recovered = false;
    try {
      if (existsSync11(dir)) {
        const files = readdirSync4(dir);
        for (const file of files) {
          const lower = file.toLowerCase();
          if (!lower.endsWith(".wav") || lower.endsWith(".16k.wav") || lower.endsWith(".tmp")) {
            continue;
          }
          if (knownWavFiles.has(file)) continue;
          const stem = file.slice(0, -4);
          if (!isValidVoiceId(stem) || knownIds.has(stem)) continue;
          const fullWav = path11.join(dir, file);
          let sampleRate = TARGET_VOICE_SAMPLE_RATE;
          let durationSec = 0;
          try {
            const decoded = parseWavBuffer(readFileSync5(fullWav));
            if (decoded && decoded.sampleRate > 0) {
              sampleRate = decoded.sampleRate;
              durationSec = Number((decoded.samples.length / decoded.sampleRate).toFixed(3));
            }
          } catch {
          }
          const embPath = path11.join(dir, `${stem}.embedding.npy`);
          const wav16k = `${stem}.16k.wav`;
          const now = Date.now();
          parsedEntries.push({
            id: stem,
            name: stem,
            source: "other",
            sourceFileName: file,
            promptText: promptMap.get(stem) || "",
            language: "ko",
            sampleRate,
            durationSec,
            wavFile: file,
            savedFilePath: fullWav,
            ...existsSync11(path11.join(dir, wav16k)) ? { wav16kFile: wav16k } : {},
            ...existsSync11(embPath) ? { embeddingFile: `${stem}.embedding.npy` } : {},
            hasEmbedding: existsSync11(embPath),
            createdAt: now,
            updatedAt: now
          });
          knownIds.add(stem);
          knownWavFiles.add(file);
          recovered = true;
        }
      }
    } catch {
    }
    if (recovered && persistIfRecovered) {
      try {
        atomicWriteFile(idxFile, JSON.stringify(parsedEntries, null, 2));
        this.syncPromptTextFile(parsedEntries);
      } catch {
      }
    }
    return { entries: parsedEntries, recovered };
  }
  readEntries() {
    const primary = this.readOrRecoverEntriesFromDir(this.dir, true);
    if (primary.entries.length > 0) {
      return primary.entries;
    }
    if (this.legacyDir && existsSync11(this.legacyDir)) {
      const legacy = this.readOrRecoverEntriesFromDir(this.legacyDir, false);
      if (legacy.entries.length > 0) {
        const migrated = [];
        for (const entry of legacy.entries) {
          const srcWav = path11.join(this.legacyDir, entry.wavFile || `${entry.id}.wav`);
          const dstWavName = entry.wavFile || `${entry.id}.wav`;
          const dstWav = path11.join(this.dir, dstWavName);
          if (existsSync11(srcWav) && !existsSync11(dstWav)) {
            try {
              copyFileSync2(srcWav, dstWav);
            } catch {
            }
          }
          const src16k = path11.join(this.legacyDir, entry.wav16kFile || `${entry.id}.16k.wav`);
          const dst16kName = entry.wav16kFile || `${entry.id}.16k.wav`;
          const dst16k = path11.join(this.dir, dst16kName);
          if (existsSync11(src16k) && !existsSync11(dst16k)) {
            try {
              copyFileSync2(src16k, dst16k);
            } catch {
            }
          }
          const srcEmb = path11.join(this.legacyDir, `${entry.id}.embedding.npy`);
          const dstEmb = path11.join(this.dir, `${entry.id}.embedding.npy`);
          if (existsSync11(srcEmb) && !existsSync11(dstEmb)) {
            try {
              copyFileSync2(srcEmb, dstEmb);
            } catch {
            }
          }
          migrated.push({
            ...entry,
            wavFile: dstWavName,
            savedFilePath: dstWav,
            hasEmbedding: existsSync11(dstEmb),
            ...existsSync11(dstEmb) ? { embeddingFile: `${entry.id}.embedding.npy` } : {},
            ...existsSync11(dst16k) ? { wav16kFile: dst16kName } : {}
          });
        }
        try {
          this.writeEntries(migrated);
        } catch {
        }
        return migrated;
      }
    }
    return primary.entries;
  }
  writeEntries(entries) {
    mkdirSync7(this.dir, { recursive: true });
    atomicWriteFile(voicesIndexFile(this.dir), JSON.stringify(entries, null, 2));
    this.syncPromptTextFile(entries);
  }
  syncPromptTextFile(entries) {
    const list = entries ?? this.readEntries();
    const lines = [];
    for (const item of list) {
      const cleanPrompt = (item.promptText || "").replace(/\r?\n/g, " ").replace(/\|/g, " ").trim();
      if (cleanPrompt) {
        lines.push(`${item.id}|${cleanPrompt}`);
      }
    }
    atomicWriteFile(promptTextFile(this.dir), lines.length > 0 ? `${lines.join("\n")}
` : "");
  }
  list() {
    return this.readEntries().sort((a, b) => b.updatedAt - a.updatedAt);
  }
  get(id) {
    if (!isValidVoiceId(id)) return null;
    return this.readEntries().find((e) => e.id === id) ?? null;
  }
  wavPath(id) {
    return path11.join(this.dir, `${id}.wav`);
  }
  wav16kPath(id) {
    return path11.join(this.dir, `${id}.16k.wav`);
  }
  embeddingPath(id) {
    return path11.join(this.dir, `${id}.embedding.npy`);
  }
  promptTextPath() {
    return promptTextFile(this.dir);
  }
  async importVoice(params) {
    mkdirSync7(this.dir, { recursive: true });
    const conditioned = await conditionReferenceAudioToWav({
      buffer: params.audioBuffer,
      mimeType: params.mimeType,
      fileName: params.fileName,
      pcmSampleRate: params.pcmSampleRate,
      trimStartSec: params.trimStartSec,
      trimEndSec: params.trimEndSec,
      runtimeDir: params.runtimeDir
    });
    const entries = this.readEntries();
    let voiceId = sanitizeVoiceId(params.id);
    while (entries.some((e) => e.id === voiceId)) {
      voiceId = sanitizeVoiceId();
    }
    const wav44kFile = `${voiceId}.wav`;
    const wav16kFile = `${voiceId}.16k.wav`;
    const wav44kFull = path11.join(this.dir, wav44kFile);
    const wav16kFull = path11.join(this.dir, wav16kFile);
    const embFull = this.embeddingPath(voiceId);
    atomicWriteFile(wav44kFull, conditioned.wav44k);
    atomicWriteFile(wav16kFull, conditioned.wav16k);
    let promptText = (params.promptText || "").trim();
    if (!promptText && params.autoTranscribe) {
      try {
        const transcribed = await params.autoTranscribe(conditioned.wav16k);
        if (transcribed && transcribed.trim()) {
          promptText = transcribed.trim();
        }
      } catch {
      }
    }
    promptText = ensurePromptTextTerminalPunctuation(promptText);
    let hasEmbedding = false;
    if (params.cacheSpeakerEmbedding) {
      try {
        hasEmbedding = await params.cacheSpeakerEmbedding(wav44kFull, embFull);
      } catch {
        hasEmbedding = false;
      }
    }
    const now = Date.now();
    const entry = {
      id: voiceId,
      name: (params.name || params.fileName || "\uD55C\uAD6D\uC5B4 \uBCF4\uC774\uC2A4").trim().slice(0, 80),
      ...params.characterId?.trim() ? { characterId: params.characterId.trim() } : {},
      source: params.source ?? "upload",
      ...params.fileName?.trim() ? { sourceFileName: params.fileName.trim() } : {},
      ...params.elevenLabsVoiceId?.trim() ? { elevenLabsVoiceId: params.elevenLabsVoiceId.trim() } : {},
      ...params.elevenLabsHistoryItemId?.trim() ? { elevenLabsHistoryItemId: params.elevenLabsHistoryItemId.trim() } : {},
      promptText,
      language: (params.language || "ko").trim() || "ko",
      sampleRate: conditioned.sampleRate,
      durationSec: conditioned.durationSec,
      wavFile: wav44kFile,
      savedFilePath: wav44kFull,
      wav16kFile,
      ...hasEmbedding ? { embeddingFile: `${voiceId}.embedding.npy` } : {},
      hasEmbedding,
      peaks: conditioned.peaks,
      createdAt: now,
      updatedAt: now
    };
    entries.push(entry);
    this.writeEntries(entries);
    return {
      entry,
      conditioned: {
        sampleRate: conditioned.sampleRate,
        durationSec: conditioned.durationSec,
        originalDurationSec: conditioned.originalDurationSec,
        trimmedLeadingSec: conditioned.trimmedLeadingSec,
        trimmedTrailingSec: conditioned.trimmedTrailingSec,
        gainDb: conditioned.gainDb,
        peakLinear: conditioned.peakLinear,
        peaks: conditioned.peaks
      }
    };
  }
  update(id, patch) {
    if (!isValidVoiceId(id)) return null;
    const entries = this.readEntries();
    const idx = entries.findIndex((e) => e.id === id);
    if (idx < 0) return null;
    const cur = entries[idx];
    const nextPrompt = patch.promptText !== void 0 ? ensurePromptTextTerminalPunctuation(patch.promptText) : cur.promptText;
    const updated = {
      ...cur,
      ...patch.name !== void 0 && patch.name.trim() ? { name: patch.name.trim().slice(0, 80) } : {},
      ...patch.characterId !== void 0 ? patch.characterId.trim() ? { characterId: patch.characterId.trim() } : { characterId: void 0 } : {},
      ...patch.language !== void 0 && patch.language.trim() ? { language: patch.language.trim() } : {},
      promptText: nextPrompt,
      updatedAt: Date.now()
    };
    entries[idx] = updated;
    this.writeEntries(entries);
    return updated;
  }
  remove(id) {
    if (!isValidVoiceId(id)) return false;
    const entries = this.readEntries();
    const next = entries.filter((e) => e.id !== id);
    if (next.length === entries.length) return false;
    for (const file of [this.wavPath(id), this.wav16kPath(id), this.embeddingPath(id)]) {
      rmSync6(file, { force: true });
    }
    this.writeEntries(next);
    return true;
  }
  readAudioBuffer(id) {
    if (!isValidVoiceId(id)) return null;
    const file = this.wavPath(id);
    if (!existsSync11(file)) return null;
    return readFileSync5(file);
  }
};
async function extractZonosSpeakerEmbeddingWithCli(params) {
  if (!params.cliBinaryPath || !existsSync11(params.cliBinaryPath)) return false;
  if (!params.backboneModelPath || !existsSync11(params.backboneModelPath)) return false;
  if (!params.wavPath || !existsSync11(params.wavPath)) return false;
  const tmpOutDir = mkdtempSync(path11.join(os5.tmpdir(), "rona-zonos-emb-"));
  try {
    const args = [
      "--task",
      "clon",
      "--family",
      "zonos3",
      "--model",
      params.backboneModelPath,
      "--backend",
      params.backend || "cpu",
      "--voice-ref",
      params.wavPath,
      "--request-option",
      "encode_reference_only=true",
      "--out-dir",
      tmpOutDir
    ];
    await execFileAsync(params.cliBinaryPath, args, {
      timeout: 6e4,
      windowsHide: true,
      maxBuffer: 8 * 1024 * 1024,
      cwd: path11.dirname(params.cliBinaryPath)
    });
    const preferred = path11.join(tmpOutDir, "zonos3_speaker_embedding.npy");
    let source = existsSync11(preferred) ? preferred : "";
    if (!source) {
      const files = readdirSync4(tmpOutDir);
      const found = files.find((f) => f.toLowerCase().endsWith(".npy"));
      if (found) source = path11.join(tmpOutDir, found);
    }
    if (!source) return false;
    mkdirSync7(path11.dirname(params.targetEmbeddingPath), { recursive: true });
    copyFileSync2(source, params.targetEmbeddingPath);
    return existsSync11(params.targetEmbeddingPath);
  } finally {
    rmSync6(tmpOutDir, { recursive: true, force: true });
  }
}

// src/voiceEmotionProsody.ts
var EMO_TAG_GLOBAL_RE = /\[\[\s*EMO\s*:\s*([a-zA-Z0-9가-힣_-]{1,36})(?:\s*:\s*([0-9]*\.?[0-9]+))?\s*\]\]/gi;
var PC_EMOTION_SPEED_PROFILES = {
  neutral: { speedDelta: 0, pauseScale: 1 },
  happy: { speedDelta: 0.06, pauseScale: 0.9 },
  laugh: { speedDelta: 0.09, pauseScale: 0.85 },
  shy: { speedDelta: -0.07, pauseScale: 1.15 },
  love: { speedDelta: -0.05, pauseScale: 1.1 },
  teasing: { speedDelta: 0.05, pauseScale: 0.95 },
  sad: { speedDelta: -0.08, pauseScale: 1.2 },
  angry: { speedDelta: 0.07, pauseScale: 0.88 },
  contempt: { speedDelta: -0.05, pauseScale: 1.08 },
  surprised: { speedDelta: 0.09, pauseScale: 0.85 },
  serious: { speedDelta: -0.04, pauseScale: 1.05 },
  fear: { speedDelta: 0.06, pauseScale: 0.92 },
  sleepy: { speedDelta: -0.09, pauseScale: 1.22 },
  // Sensitive expansion (7)
  seductive: { speedDelta: -0.08, pauseScale: 1.18 },
  flirty: { speedDelta: -0.03, pauseScale: 1.04 },
  flustered: { speedDelta: 0.05, pauseScale: 1.08 },
  mesmerized: { speedDelta: -0.08, pauseScale: 1.2 },
  pleading: { speedDelta: -0.06, pauseScale: 1.15 },
  intimate: { speedDelta: -0.09, pauseScale: 1.2 },
  afterglow: { speedDelta: -0.1, pauseScale: 1.22 }
};
function clamp(v, min, max) {
  return Math.max(min, Math.min(max, v));
}
function stripEmotionTags(rawText) {
  if (typeof rawText !== "string" || !rawText) return "";
  return rawText.replace(EMO_TAG_GLOBAL_RE, "").replace(/^[ \t]+\n/gm, "\n").replace(/\n{3,}/g, "\n\n").trim();
}
function resolvePcEmotionSpeed(emotion, intensity, baseRate = 1) {
  const safeBase = Number.isFinite(baseRate) && baseRate > 0 ? clamp(baseRate, 0.5, 2) : 1;
  const normKey = String(emotion || "").trim().toLowerCase().replace(/\s+/g, "_").replace(/[^a-z0-9가-힣_-]+/g, "");
  const profile = PC_EMOTION_SPEED_PROFILES[normKey] || PC_EMOTION_SPEED_PROFILES.neutral;
  const safeIntensity = typeof intensity === "number" && Number.isFinite(intensity) ? clamp(intensity, 0.1, 1) : 0.72;
  const scale = 0.45 + safeIntensity * 0.55;
  const speedDeltaRatio = clamp(profile.speedDelta * scale, -0.1, 0.1);
  const effectiveRate = Number(clamp(safeBase * (1 + speedDeltaRatio), 0.5, 2).toFixed(3));
  const pauseScale = Number(clamp(1 + (profile.pauseScale - 1) * scale, 0.82, 1.25).toFixed(2));
  return {
    normalizedEmotion: normKey || "neutral",
    effectiveRate,
    speedDeltaRatio: Number(speedDeltaRatio.toFixed(4)),
    pauseScale
  };
}
function splitPcTextWithProsodyPauses(rawText, pauseScale = 1, options) {
  const cleaned = stripEmotionTags(rawText);
  if (!cleaned) return [];
  const shouldNormalizeEllipsis = options?.normalizeEllipsis !== false;
  const finalizeText = (t) => (shouldNormalizeEllipsis ? normalizeEllipsisForTts(t) : t).trim();
  const splitOnEllipsis = options?.splitOnEllipsis !== false;
  const maxChunkChars = typeof options?.maxChunkChars === "number" && Number.isFinite(options.maxChunkChars) && options.maxChunkChars > 0 ? Math.round(options.maxChunkChars) : 0;
  if (maxChunkChars > 0 && !splitOnEllipsis && cleaned.length <= maxChunkChars) {
    const normalized = finalizeText(cleaned);
    return normalized ? [{ text: normalized, pauseAfterMs: 0 }] : [];
  }
  const clampedScale = clamp(Number.isFinite(pauseScale) ? pauseScale : 1, 0.8, 1.25);
  const boundaryRe = splitOnEllipsis ? /(\.{3,}|…|—|--|[!?]{1,3})(["'”’)\]]*)(?=\s+\S|\S)/g : /(—|--|[!?]{1,3})(["'”’)\]]*)(?=\s+\S|\S)/g;
  const rawSegments = [];
  let cursor = 0;
  let match;
  while ((match = boundaryRe.exec(cleaned)) !== null) {
    const punct = match[1];
    const closingQuote = match[2] || "";
    const endIdx = match.index + punct.length + closingQuote.length;
    const ahead = cleaned.slice(endIdx);
    const hasTrailingText = /\S/.test(ahead);
    if (!hasTrailingText) continue;
    if (/^[!?]+$/.test(punct) && !/^\s+/.test(ahead)) {
      continue;
    }
    const segmentText = finalizeText(cleaned.slice(cursor, endIdx));
    if (!segmentText || !/[가-힣a-zA-Z0-9]/.test(segmentText)) {
      continue;
    }
    let basePause = 240;
    if (punct === "\u2026" || /^\.{3,}$/.test(punct)) {
      basePause = 360;
    } else if (punct === "\u2014" || punct === "--") {
      basePause = 310;
    } else if (/[!?]{2,}/.test(punct)) {
      basePause = 290;
    } else {
      basePause = 230;
    }
    const pauseAfterMs = Math.round(clamp(basePause * clampedScale, 200, 450));
    rawSegments.push({ text: segmentText, pauseAfterMs });
    const wsMatch = ahead.match(/^\s+/);
    cursor = endIdx + (wsMatch ? wsMatch[0].length : 0);
  }
  const tail = finalizeText(cleaned.slice(cursor));
  if (tail && /[가-힣a-zA-Z0-9]/.test(tail)) {
    rawSegments.push({ text: tail, pauseAfterMs: 0 });
  } else if (rawSegments.length > 0) {
    rawSegments[rawSegments.length - 1].pauseAfterMs = 0;
  }
  if (rawSegments.length === 0) {
    const normalized = finalizeText(cleaned);
    return normalized ? [{ text: normalized, pauseAfterMs: 0 }] : [];
  }
  return rawSegments;
}

// src/audioRuntime.ts
var execFileAsync2 = promisify2(execFile5);
var IS_WIN2 = process.platform === "win32";
var EXE = IS_WIN2 ? ".exe" : "";
var QWEN3_CUSTOM_VOICE_SPEAKERS = [
  { id: "Sohee", apiId: "sohee", label: "Sohee", language: "ko", gender: "\uC5EC\uC131", summary: "\uD55C\uAD6D\uC5B4 \uC5EC\uC131 \xB7 \uB530\uB73B\uD558\uACE0 \uC790\uC5F0\uC2A4\uB7EC\uC6B4 \uD1A4" },
  { id: "Serena", apiId: "serena", label: "Serena", language: "zh", gender: "\uC5EC\uC131", summary: "\uBD80\uB4DC\uB7FD\uACE0 \uCC28\uBD84\uD55C \uC5EC\uC131 \uD1A4" },
  { id: "Vivian", apiId: "vivian", label: "Vivian", language: "zh", gender: "\uC5EC\uC131", summary: "\uBC1D\uACE0 \uB610\uB837\uD55C \uC5EC\uC131 \uD1A4" },
  { id: "Ryan", apiId: "ryan", label: "Ryan", language: "en", gender: "\uB0A8\uC131", summary: "\uC548\uC815\uC801\uC774\uACE0 \uBA85\uB8CC\uD55C \uB0A8\uC131 \uD1A4" },
  { id: "Aiden", apiId: "aiden", label: "Aiden", language: "en", gender: "\uB0A8\uC131", summary: "\uCE5C\uADFC\uD558\uACE0 \uACBD\uCF8C\uD55C \uB0A8\uC131 \uD1A4" },
  { id: "Ono_Anna", apiId: "ono_anna", label: "Ono_Anna", language: "ja", gender: "\uC5EC\uC131", summary: "\uC12C\uC138\uD558\uACE0 \uB9D1\uC740 \uC5EC\uC131 \uD1A4" },
  { id: "Dylan", apiId: "dylan", label: "Dylan", language: "zh", gender: "\uB0A8\uC131", summary: "\uB2F4\uBC31\uD558\uACE0 \uD3B8\uC548\uD55C \uB0A8\uC131 \uD1A4" },
  { id: "Eric", apiId: "eric", label: "Eric", language: "zh", gender: "\uB0A8\uC131", summary: "\uD65C\uAE30\uCC28\uACE0 \uD798 \uC788\uB294 \uB0A8\uC131 \uD1A4" },
  { id: "Uncle_Fu", apiId: "uncle_fu", label: "Uncle_Fu", language: "zh", gender: "\uB0A8\uC131", summary: "\uC911\uD6C4\uD558\uACE0 \uAE4A\uC740 \uC800\uC74C \uB0A8\uC131 \uD1A4" }
];
function resolveQwen3CustomVoiceSpeaker(raw) {
  const clean = String(raw || "").trim().toLowerCase();
  if (!clean) return null;
  return QWEN3_CUSTOM_VOICE_SPEAKERS.find(
    (s) => s.id.toLowerCase() === clean || s.apiId === clean
  ) ?? null;
}
var KOREAN_AUDIO_ARTIFACTS = [
  {
    id: "runtime-audiocpp",
    name: "\uC74C\uC131 \uD569\uC131 \uC2E4\uD589 \uC5D4\uC9C4 \xB7 audio.cpp",
    category: "runtime",
    recommended: true,
    hiddenInUi: true,
    uiScope: "runtime",
    description: "Qwen3-TTS \uBCF4\uC774\uC2A4 \uD074\uB85C\uB2DD\uACFC \uBCF4\uC774\uC2A4 \uC81C\uC791 \uBAA8\uB378\uC744 \uC2E4\uD589\uD558\uB294 \uD544\uC218 \uC5D4\uC9C4\uC785\uB2C8\uB2E4.",
    sizeHint: "\uC57D 35 MB",
    kind: "archive",
    targetBase: "runtime",
    targetSubpath: "audio-cpp",
    archiveUrl: "https://github.com/0xShug0/audio.cpp/releases/download/v0.9.9/audio-v0.9.9-bin-windows-x64-cpu-portable.zip",
    requiredMarkers: [`audiocpp_server${EXE}`, `audiocpp_cli${EXE}`]
  },
  {
    id: "runtime-sherpa-onnx",
    name: "\uC74C\uC131 \uC778\uC2DD \uC2E4\uD589 \uC5D4\uC9C4 \xB7 sherpa-onnx",
    category: "runtime",
    recommended: true,
    hiddenInUi: true,
    uiScope: "runtime",
    description: "\uD55C\uAD6D\uC5B4 \uC74C\uC131 \uC778\uC2DD \uBAA8\uB378\uC744 \uC2E4\uD589\uD558\uB294 \uD544\uC218 \uC5D4\uC9C4\uC785\uB2C8\uB2E4.",
    sizeHint: "\uC57D 60 MB",
    kind: "archive",
    targetBase: "runtime",
    targetSubpath: "sherpa-onnx",
    archiveUrl: "https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.3/sherpa-onnx-v2.0.3-win-x64-shared-MT-Release.tar.bz2",
    requiredMarkers: [`sherpa-onnx-offline${EXE}`, `sherpa-onnx-offline-tts${EXE}`]
  },
  {
    id: "tts-qwen3-1.7b-base",
    name: "Qwen3-TTS 1.7B \uBCF4\uC774\uC2A4 \uD074\uB85C\uB2DD",
    category: "tts",
    recommended: true,
    hiddenInUi: false,
    uiScope: "main",
    description: "\uC9E7\uC740 \uBAA9\uC18C\uB9AC \uC0D8\uD50C\uC744 \uB4F1\uB85D\uD558\uBA74 \uCE90\uB9AD\uD130\uAC00 \uADF8 \uBAA9\uC18C\uB9AC\uB85C \uD55C\uAD6D\uC5B4 \uB300\uC0AC\uB97C \uC790\uC5F0\uC2A4\uB7FD\uAC8C \uBCF5\uC81C\uD569\uB2C8\uB2E4.",
    sizeHint: "\uC57D 2.4 GB",
    kind: "files",
    targetBase: "models",
    targetSubpath: path12.join("audio", "Qwen3-TTS-1.7B-Base"),
    files: [
      {
        url: "https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-q8_0_v2.gguf",
        relativeDest: "qwen3-tts-12hz-1.7b-base-q8_0_v2.gguf"
      }
    ],
    requiredMarkers: ["qwen3-tts-12hz-1.7b-base-q8_0_v2.gguf"]
  },
  {
    id: "tts-qwen3-1.7b-voicedesign",
    name: "Qwen3-TTS 1.7B \uBCF4\uC774\uC2A4 \uB514\uC790\uC778",
    category: "tts",
    recommended: false,
    hiddenInUi: true,
    uiScope: "voice_create",
    description: "\uAE00\uB85C \uC6D0\uD558\uB294 \uBAA9\uC18C\uB9AC \uD2B9\uC9D5\uC744 \uBB18\uC0AC\uD574 \uC0C8 \uCE90\uB9AD\uD130 \uC0D8\uD50C\uC744 \uC9C1\uC811 \uC0DD\uC131\uD569\uB2C8\uB2E4.",
    sizeHint: "\uC57D 2.4 GB",
    kind: "files",
    targetBase: "models",
    targetSubpath: path12.join("audio", "Qwen3-TTS-1.7B-VoiceDesign"),
    files: [
      {
        url: "https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF/qwen3-tts-12hz-1.7b-voicedesign-q8_0.gguf",
        relativeDest: "qwen3-tts-12hz-1.7b-voicedesign-q8_0.gguf"
      }
    ],
    requiredMarkers: ["qwen3-tts-12hz-1.7b-voicedesign-q8_0.gguf"]
  },
  {
    id: "tts-qwen3-1.7b-customvoice",
    name: "Qwen3-TTS 1.7B \uCEE4\uC2A4\uD140 \uBCF4\uC774\uC2A4",
    category: "tts",
    recommended: false,
    hiddenInUi: true,
    uiScope: "voice_create",
    description: "\uCC38\uC870 \uB179\uC74C \uC5C6\uC774 \uAE30\uBCF8 \uD654\uC790 9\uC885\uACFC \uAC10\uC815 \uC9C0\uC2DC\uB85C \uBC14\uB85C \uB300\uC0AC\uB97C \uD569\uC131\uD569\uB2C8\uB2E4.",
    sizeHint: "\uC57D 2.4 GB",
    kind: "files",
    targetBase: "models",
    targetSubpath: path12.join("audio", "Qwen3-TTS-1.7B-CustomVoice"),
    files: [
      {
        url: "https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF/qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf",
        relativeDest: "qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf"
      }
    ],
    requiredMarkers: ["qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf"]
  },
  {
    id: "stt-qwen3-asr-0.6b",
    name: "Qwen3-ASR 0.6B \uD55C\uAD6D\uC5B4 \uC74C\uC131 \uC778\uC2DD",
    category: "stt",
    recommended: true,
    hiddenInUi: false,
    uiScope: "main",
    description: "PC\uC5D0\uC11C \uB192\uC740 \uC815\uD655\uB3C4\uB85C \uD55C\uAD6D\uC5B4 \uC74C\uC131\uC744 \uD14D\uC2A4\uD2B8\uB85C \uBCC0\uD658\uD569\uB2C8\uB2E4.",
    sizeHint: "\uC57D 520 MB",
    kind: "files",
    targetBase: "models",
    targetSubpath: path12.join("audio", "qwen3-asr-0.6b"),
    files: [
      {
        url: "https://huggingface.co/csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/resolve/main/conv_frontend.onnx",
        relativeDest: "conv_frontend.onnx"
      },
      {
        url: "https://huggingface.co/csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/resolve/main/encoder.int8.onnx",
        relativeDest: "encoder.int8.onnx"
      },
      {
        url: "https://huggingface.co/csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/resolve/main/decoder.int8.onnx",
        relativeDest: "decoder.int8.onnx"
      },
      {
        url: "https://huggingface.co/csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/resolve/main/tokenizer/vocab.json",
        relativeDest: path12.join("tokenizer", "vocab.json")
      },
      {
        url: "https://huggingface.co/csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/resolve/main/tokenizer/merges.txt",
        relativeDest: path12.join("tokenizer", "merges.txt")
      },
      {
        url: "https://huggingface.co/csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/resolve/main/tokenizer/tokenizer_config.json",
        relativeDest: path12.join("tokenizer", "tokenizer_config.json")
      }
    ],
    requiredMarkers: ["conv_frontend.onnx", "encoder.int8.onnx", "decoder.int8.onnx"]
  },
  {
    id: "stt-whisper-ko-turbo",
    name: "Whisper Large v3 Turbo",
    category: "stt",
    recommended: false,
    hiddenInUi: false,
    uiScope: "main",
    description: "\uC678\uAD6D\uC5B4\uAC00 \uC11E\uC774\uAC70\uB098 \uC8FC\uBCC0 \uC18C\uC74C\uC774 \uC788\uB294 \uC74C\uC131\uC744 \uC548\uC815\uC801\uC73C\uB85C \uC778\uC2DD\uD569\uB2C8\uB2E4.",
    sizeHint: "\uC57D 547 MB",
    kind: "single_file",
    targetBase: "models",
    targetSubpath: path12.join("audio", "ggml-large-v3-turbo-q5_0.bin"),
    files: [
      {
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin",
        relativeDest: "ggml-large-v3-turbo-q5_0.bin"
      }
    ],
    requiredMarkers: ["ggml-large-v3-turbo-q5_0.bin"]
  }
];
function findFileRecursive(root, fileName, maxDepth = 3) {
  if (!root || !existsSync12(root)) return "";
  try {
    const st = statSync9(root);
    if (st.isFile()) {
      return path12.basename(root).toLowerCase() === fileName.toLowerCase() ? root : "";
    }
  } catch {
    return "";
  }
  const direct = path12.join(root, fileName);
  if (existsSync12(direct)) return direct;
  if (maxDepth <= 0) return "";
  let entries;
  try {
    entries = readdirSync5(root, { withFileTypes: true });
  } catch {
    return "";
  }
  for (const e of entries) {
    if (e.isDirectory()) {
      const hit = findFileRecursive(path12.join(root, e.name), fileName, maxDepth - 1);
      if (hit) return hit;
    }
  }
  return "";
}
function findMatchingFileRecursive(root, predicate, maxDepth = 3) {
  if (!root || !existsSync12(root)) return "";
  let entries;
  try {
    entries = readdirSync5(root, { withFileTypes: true });
  } catch {
    return "";
  }
  for (const e of entries) {
    if (e.isFile() && predicate(e.name)) {
      return path12.join(root, e.name);
    }
  }
  if (maxDepth <= 0) return "";
  for (const e of entries) {
    if (e.isDirectory()) {
      const hit = findMatchingFileRecursive(path12.join(root, e.name), predicate, maxDepth - 1);
      if (hit) return hit;
    }
  }
  return "";
}
function findFirstExisting(candidates) {
  for (const c of candidates) {
    if (c && existsSync12(c)) return c;
  }
  return "";
}
function resolveAudioModelsRoots(serverCfg) {
  const audio = getEffectiveAudioConfig(serverCfg);
  const rawRoots = [
    path12.join(appRoot(), "models", "audio"),
    path12.join(process.cwd(), "models", "audio")
  ];
  if (serverCfg.comfyui_models_root?.trim()) {
    rawRoots.push(path12.join(serverCfg.comfyui_models_root.trim(), "audio"));
  }
  if (serverCfg.runtime_dir?.trim()) {
    rawRoots.push(path12.join(path12.dirname(serverCfg.runtime_dir.trim()), "models", "audio"));
  }
  const configuredDirs = [
    audio.zonosModelDir,
    audio.supertonicModelDir,
    audio.sttModelDir
  ].filter((d) => Boolean(d && d.trim()));
  for (const dir of configuredDirs) {
    rawRoots.push(dir.trim());
    rawRoots.push(path12.dirname(dir.trim()));
  }
  const configuredFiles = [audio.sileroVadModelPath, audio.whisperModelPath].filter(
    (f) => Boolean(f && f.trim())
  );
  for (const file of configuredFiles) {
    rawRoots.push(path12.dirname(file.trim()));
  }
  return [...new Set(rawRoots.map((r) => path12.resolve(r)))];
}
function resolveArtifactTargetPath(serverCfg, spec) {
  if (spec.targetBase === "runtime") {
    return path12.join(serverCfg.runtime_dir, spec.targetSubpath);
  }
  return path12.join(appRoot(), "models", spec.targetSubpath);
}
function resolveArtifactCandidatePaths(serverCfg, spec) {
  const primary = resolveArtifactTargetPath(serverCfg, spec);
  if (spec.targetBase === "runtime") {
    return [primary];
  }
  const leaf = path12.basename(spec.targetSubpath);
  const candidates = [primary];
  for (const root of resolveAudioModelsRoots(serverCfg)) {
    candidates.push(path12.join(root, leaf));
    candidates.push(path12.join(root, spec.targetSubpath));
  }
  return [...new Set(candidates.map((c) => path12.resolve(c)))];
}
function getEffectiveAudioConfig(serverCfg) {
  return sanitizeAudioConfig(serverCfg.audio, defaultAudioConfig());
}
function detectSherpaBinary(cfg, runtimeDir, binaryBaseName) {
  const target = `${binaryBaseName}${EXE}`;
  const dirs = [
    cfg.sherpaBinaryDir,
    path12.join(runtimeDir, "sherpa-onnx"),
    path12.join(runtimeDir, "sherpa-onnx", "bin"),
    runtimeDir
  ].filter(Boolean);
  for (const dir of dirs) {
    const found = findFileRecursive(dir, target, 3);
    if (found) return found;
  }
  return "";
}
function detectZonosBinaries(cfg, runtimeDir) {
  const dirs = [
    cfg.zonosBinaryDir,
    path12.join(runtimeDir, "audio-cpp"),
    path12.join(runtimeDir, "audiocpp"),
    runtimeDir
  ].filter(Boolean);
  let serverPath = "";
  let cliPath = "";
  for (const dir of dirs) {
    if (!serverPath) serverPath = findFileRecursive(dir, `audiocpp_server${EXE}`, 3);
    if (!cliPath) cliPath = findFileRecursive(dir, `audiocpp_cli${EXE}`, 3);
  }
  return { serverPath, cliPath };
}
function detectQwen3TtsModel(serverCfg, variant) {
  const folderNames = variant === "base" ? ["Qwen3-TTS-1.7B-Base", "Qwen3-TTS-12Hz-1.7B-Base-GGUF"] : variant === "voicedesign" ? ["Qwen3-TTS-1.7B-VoiceDesign", "Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF"] : ["Qwen3-TTS-1.7B-CustomVoice", "Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF"];
  const preferredFile = variant === "base" ? "qwen3-tts-12hz-1.7b-base-q8_0_v2.gguf" : variant === "voicedesign" ? "qwen3-tts-12hz-1.7b-voicedesign-q8_0.gguf" : "qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf";
  const fallbackRe = variant === "base" ? /^qwen3-tts.*base.*\.gguf$/i : variant === "voicedesign" ? /^qwen3-tts.*voicedesign.*\.gguf$/i : /^qwen3-tts.*customvoice.*\.gguf$/i;
  const audioRoots = resolveAudioModelsRoots(serverCfg);
  const dirs = [];
  for (const r of audioRoots) {
    for (const folder of folderNames) {
      dirs.push(path12.join(r, folder));
    }
    dirs.push(r);
  }
  const uniqueDirs = [...new Set(dirs.map((d) => path12.resolve(d)))];
  for (const dir of uniqueDirs) {
    if (!existsSync12(dir)) continue;
    const exact = findFileRecursive(dir, preferredFile, 2);
    if (exact) {
      return { dir: path12.dirname(exact), modelPath: exact };
    }
    const matched = findMatchingFileRecursive(dir, (n) => fallbackRe.test(n), 2);
    if (matched) {
      return { dir: path12.dirname(matched), modelPath: matched };
    }
  }
  return { dir: "", modelPath: "" };
}
function detectZonosModels(cfg, serverCfg) {
  const roots = [
    cfg.zonosModelDir,
    ...resolveAudioModelsRoots(serverCfg).map((r) => path12.join(r, "ZONOS3-Mini-GGUF"))
  ].filter(Boolean);
  for (const dir of roots) {
    const backbonePath = findFileRecursive(dir, "backbone-ptq.gguf", 2);
    if (backbonePath) {
      const base = path12.dirname(backbonePath);
      const zacPath = findFileRecursive(dir, "zac-keep2.gguf", 2);
      const spkEncoderPath = findFileRecursive(dir, "spk-encoder.gguf", 2);
      return { dir: base, backbonePath, zacPath, spkEncoderPath };
    }
  }
  return { dir: "", backbonePath: "", zacPath: "", spkEncoderPath: "" };
}
function detectSupertonicModels(cfg, serverCfg) {
  const roots = [
    cfg.supertonicModelDir,
    ...resolveAudioModelsRoots(serverCfg).map((r) => path12.join(r, "supertonic-3-ko")),
    ...resolveAudioModelsRoots(serverCfg).map((r) => path12.join(r, "sherpa-onnx-supertonic-3-tts-int8-2026-05-11"))
  ].filter(Boolean);
  for (const dir of roots) {
    if (!existsSync12(dir)) continue;
    const durationPredictor = findFileRecursive(dir, "duration_predictor.int8.onnx", 2) || findFileRecursive(dir, "duration_predictor.onnx", 2);
    const textEncoder = findFileRecursive(dir, "text_encoder.int8.onnx", 2) || findFileRecursive(dir, "text_encoder.onnx", 2);
    const vectorEstimator = findFileRecursive(dir, "vector_estimator.int8.onnx", 2) || findFileRecursive(dir, "vector_estimator.onnx", 2);
    const vocoder = findFileRecursive(dir, "vocoder.int8.onnx", 2) || findFileRecursive(dir, "vocoder.onnx", 2);
    const ttsJson = findFileRecursive(dir, "tts.json", 2);
    const unicodeIndexer = findFileRecursive(dir, "unicode_indexer.bin", 2);
    const voiceStyle = findFileRecursive(dir, "voice.bin", 2);
    if (durationPredictor && textEncoder && vectorEstimator && vocoder && ttsJson && unicodeIndexer && voiceStyle) {
      return {
        dir: path12.dirname(ttsJson),
        durationPredictor,
        textEncoder,
        vectorEstimator,
        vocoder,
        ttsJson,
        unicodeIndexer,
        voiceStyle
      };
    }
  }
  return {
    dir: "",
    durationPredictor: "",
    textEncoder: "",
    vectorEstimator: "",
    vocoder: "",
    ttsJson: "",
    unicodeIndexer: "",
    voiceStyle: ""
  };
}
function detectQwen3AsrModels(cfg, serverCfg) {
  const roots = [
    cfg.sttProvider === "qwen3_asr_local" ? cfg.sttModelDir : "",
    ...resolveAudioModelsRoots(serverCfg).map((r) => path12.join(r, "qwen3-asr-0.6b")),
    ...resolveAudioModelsRoots(serverCfg).map((r) => path12.join(r, "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25"))
  ].filter(Boolean);
  for (const dir of roots) {
    if (!existsSync12(dir)) continue;
    const convFrontend = findFileRecursive(dir, "conv_frontend.onnx", 2);
    const encoder = findFileRecursive(dir, "encoder.int8.onnx", 2) || findFileRecursive(dir, "encoder.onnx", 2);
    const decoder = findFileRecursive(dir, "decoder.int8.onnx", 2) || findFileRecursive(dir, "decoder.onnx", 2);
    const vocab = findFileRecursive(dir, "vocab.json", 3);
    const tokenizerDir = vocab ? path12.dirname(vocab) : existsSync12(path12.join(dir, "tokenizer")) ? path12.join(dir, "tokenizer") : "";
    if (convFrontend && encoder && decoder && tokenizerDir) {
      return { dir: path12.dirname(convFrontend), convFrontend, encoder, decoder, tokenizerDir };
    }
  }
  return { dir: "", convFrontend: "", encoder: "", decoder: "", tokenizerDir: "" };
}
function detectZipformerKoModels(cfg, serverCfg) {
  const roots = [
    cfg.sttProvider === "zipformer_ko_local" ? cfg.sttModelDir : "",
    ...resolveAudioModelsRoots(serverCfg).map((r) => path12.join(r, "zipformer-ko")),
    ...resolveAudioModelsRoots(serverCfg).map((r) => path12.join(r, "sherpa-onnx-zipformer-korean-2024-06-24"))
  ].filter(Boolean);
  for (const dir of roots) {
    if (!existsSync12(dir)) continue;
    const encoder = findMatchingFileRecursive(dir, (n) => /^encoder.*\.int8\.onnx$/i.test(n), 2) || findMatchingFileRecursive(dir, (n) => /^encoder.*\.onnx$/i.test(n), 2);
    const decoder = findMatchingFileRecursive(dir, (n) => /^decoder.*\.int8\.onnx$/i.test(n), 2) || findMatchingFileRecursive(dir, (n) => /^decoder.*\.onnx$/i.test(n), 2);
    const joiner = findMatchingFileRecursive(dir, (n) => /^joiner.*\.int8\.onnx$/i.test(n), 2) || findMatchingFileRecursive(dir, (n) => /^joiner.*\.onnx$/i.test(n), 2);
    const tokens = findFileRecursive(dir, "tokens.txt", 2);
    if (encoder && decoder && joiner && tokens) {
      return { dir: path12.dirname(tokens), encoder, decoder, joiner, tokens };
    }
  }
  return { dir: "", encoder: "", decoder: "", joiner: "", tokens: "" };
}
function detectSenseVoiceKoModels(cfg, serverCfg) {
  const roots = [
    cfg.sttProvider === "sensevoice_ko_local" ? cfg.sttModelDir : "",
    ...resolveAudioModelsRoots(serverCfg).map((r) => path12.join(r, "sensevoice-ko-2024-07-17")),
    ...resolveAudioModelsRoots(serverCfg).map(
      (r) => path12.join(r, "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17")
    )
  ].filter(Boolean);
  for (const dir of roots) {
    if (!existsSync12(dir)) continue;
    if (/2025-09-09/i.test(dir)) {
      return { dir: "", model: "", tokens: "", blockedCorrupted: true };
    }
    const model = findFileRecursive(dir, "model.int8.onnx", 2) || findFileRecursive(dir, "model.onnx", 2);
    const tokens = findFileRecursive(dir, "tokens.txt", 2);
    if (model && tokens) {
      if (/2025-09-09/i.test(model)) {
        return { dir: "", model: "", tokens: "", blockedCorrupted: true };
      }
      return { dir: path12.dirname(model), model, tokens };
    }
  }
  return { dir: "", model: "", tokens: "" };
}
function detectSileroVadPath(cfg, serverCfg) {
  const candidates = [
    cfg.sileroVadModelPath,
    ...resolveAudioModelsRoots(serverCfg).map((r) => path12.join(r, "silero_vad.onnx"))
  ].filter(Boolean);
  return findFirstExisting(candidates);
}
function detectWhisperBinary(cfg, runtimeDir) {
  const candidates = [
    cfg.whisperBinaryPath,
    path12.join(runtimeDir, `whisper-cli${EXE}`),
    path12.join(runtimeDir, "whisper", `whisper-cli${EXE}`),
    path12.join(runtimeDir, `whisper-server${EXE}`),
    path12.join(runtimeDir, `main${EXE}`)
  ];
  return findFirstExisting(candidates);
}
function detectWhisperModel(cfg, serverCfg) {
  const candidates = [
    cfg.whisperModelPath,
    ...resolveAudioModelsRoots(serverCfg).map((r) => path12.join(r, "ggml-large-v3-turbo-q5_0.bin"))
  ].filter(Boolean);
  return findFirstExisting(candidates);
}
function detectLegacyTtsBinary(cfg, runtimeDir) {
  const candidates = [
    cfg.ttsBinaryPath,
    path12.join(runtimeDir, "piper", `piper${EXE}`),
    path12.join(runtimeDir, `piper${EXE}`)
  ];
  return findFirstExisting(candidates);
}
function buildBinaryEnv(binaryPath) {
  const binDir = path12.dirname(binaryPath);
  const parentLib = path12.resolve(binDir, "..", "lib");
  const existingPath = process.env.PATH || process.env.Path || "";
  const extraDirs = [binDir, existsSync12(parentLib) ? parentLib : ""].filter(Boolean);
  const merged = [...extraDirs, existingPath].filter(Boolean).join(path12.delimiter);
  return {
    ...process.env,
    PATH: merged,
    ...IS_WIN2 ? { Path: merged } : {}
  };
}
var activeAudioCppServer = null;
var audioCppStartPromise = null;
var zonosIdleTimer = null;
var zonosLastUsedAt = 0;
var DEFAULT_ZONOS_IDLE_UNLOAD_MS = 18e4;
function clearZonosIdleTimer() {
  if (zonosIdleTimer) {
    clearTimeout(zonosIdleTimer);
    zonosIdleTimer = null;
  }
}
function touchZonosActivity(idleUnloadMs = DEFAULT_ZONOS_IDLE_UNLOAD_MS) {
  zonosLastUsedAt = Date.now();
  clearZonosIdleTimer();
  if (idleUnloadMs <= 0 || !isZonosServerRunning()) return;
  zonosIdleTimer = setTimeout(() => {
    zonosIdleTimer = null;
    if (Date.now() - zonosLastUsedAt >= idleUnloadMs - 500) {
      void stopAudioCppServer();
    }
  }, idleUnloadMs);
  zonosIdleTimer.unref?.();
}
function isZonosServerRunning() {
  return Boolean(
    activeAudioCppServer && activeAudioCppServer.child.exitCode === null && !activeAudioCppServer.child.killed
  );
}
function getActiveAudioCppModelId() {
  if (!isZonosServerRunning() || !activeAudioCppServer) return null;
  return activeAudioCppServer.modelId;
}
function getActiveZonosServerBackend() {
  if (!isZonosServerRunning() || !activeAudioCppServer) return null;
  return activeAudioCppServer.backend;
}
async function stopAudioCppServer(opts) {
  clearZonosIdleTimer();
  const cur = activeAudioCppServer;
  activeAudioCppServer = null;
  if (!opts?.keepStartLock) {
    audioCppStartPromise = null;
  }
  if (!cur) return;
  try {
    if (cur.child.exitCode === null && !cur.child.killed) {
      if (IS_WIN2 && cur.child.pid) {
        await new Promise((resolve) => {
          execFile5("taskkill", ["/PID", String(cur.child.pid), "/T", "/F"], { windowsHide: true }, () => resolve());
        });
      }
      if (cur.child.exitCode === null && !cur.child.killed) {
        cur.child.kill("SIGTERM");
      }
      await new Promise((resolve) => {
        if (cur.child.exitCode !== null) {
          resolve();
          return;
        }
        const timer = setTimeout(() => {
          try {
            if (cur.child.exitCode === null) cur.child.kill("SIGKILL");
          } catch {
          }
          resolve();
        }, 2e3);
        cur.child.once("exit", () => {
          clearTimeout(timer);
          resolve();
        });
      });
    }
  } catch {
  }
  if (cur.configPath) {
    rmSync7(cur.configPath, { force: true });
  }
}
async function stopZonosServer(opts) {
  return stopAudioCppServer(opts);
}
process.once("exit", () => {
  if (activeAudioCppServer && activeAudioCppServer.child.exitCode === null && !activeAudioCppServer.child.killed) {
    try {
      activeAudioCppServer.child.kill();
    } catch {
    }
  }
});
async function waitForZonosHealth(baseUrl, child, timeoutMs = 25e3) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (child.exitCode !== null || child.killed) return false;
    try {
      const res = await fetch(`${baseUrl}/health`, { signal: AbortSignal.timeout(1500) });
      if (res.ok) return true;
    } catch {
    }
    await new Promise((r) => setTimeout(r, 350));
  }
  return false;
}
function buildZonosServerConfigPayload(params) {
  return {
    models: [
      {
        id: "zonos3",
        family: "zonos3",
        path: params.backbonePath,
        task: "clon",
        mode: "offline",
        backend: params.backend,
        session_options: {
          "zonos3.voice_cache_slots": 8,
          "zonos3.encoder_backend": "cpu"
        }
      }
    ]
  };
}
function buildQwen3TtsServerConfigPayload(params) {
  return {
    models: [
      {
        id: params.modelId,
        family: "qwen3_tts",
        path: params.modelPath,
        task: params.task,
        mode: "offline",
        backend: params.backend,
        session_options: {
          "qwen3_tts.voice_prompt_cache_slots": params.modelId === "qwen3_tts_base" ? 4 : 0
        }
      }
    ]
  };
}
function buildZonosServerArgs(params) {
  return [
    "--host",
    "127.0.0.1",
    "--port",
    String(params.port),
    "--no-ui",
    "--backend",
    params.backend,
    "--threads",
    "6",
    "--voice-dir",
    params.voicesDirPath,
    "--model",
    params.backbonePath,
    "--family",
    "zonos3",
    "--task",
    "clon",
    "--mode",
    "offline",
    "--config",
    params.configPath
  ];
}
function buildQwen3TtsServerArgs(params) {
  return [
    "--host",
    "127.0.0.1",
    "--port",
    String(params.port),
    "--no-ui",
    "--backend",
    params.backend,
    "--threads",
    "6",
    "--voice-dir",
    params.voicesDirPath,
    "--model",
    params.modelPath,
    "--family",
    "qwen3_tts",
    "--task",
    params.task,
    "--mode",
    "offline",
    "--config",
    params.configPath
  ];
}
async function ensureAudioCppServerRunning(params) {
  const baseUrl = `http://127.0.0.1:${params.port}`;
  while (audioCppStartPromise) {
    try {
      await audioCppStartPromise;
    } catch {
      break;
    }
  }
  if (activeAudioCppServer && activeAudioCppServer.child.exitCode === null && !activeAudioCppServer.child.killed && activeAudioCppServer.port === params.port && activeAudioCppServer.backend === params.backend && activeAudioCppServer.family === params.family && activeAudioCppServer.modelId === params.modelId && activeAudioCppServer.task === params.task && activeAudioCppServer.modelPath === params.modelPath) {
    try {
      const res = await fetch(`${baseUrl}/health`, { signal: AbortSignal.timeout(1200) });
      if (res.ok) {
        touchZonosActivity();
        return baseUrl;
      }
    } catch {
    }
  }
  audioCppStartPromise = (async () => {
    await stopZonosServer({ keepStartLock: true });
    mkdirSync8(params.voicesDirPath, { recursive: true });
    const cfgPath = path12.join(os6.tmpdir(), `rona-audiocpp-${params.modelId}-${params.port}.json`);
    const serverConfigPayload = params.family === "zonos3" ? buildZonosServerConfigPayload({
      backbonePath: params.modelPath,
      backend: params.backend
    }) : buildQwen3TtsServerConfigPayload({
      modelId: params.modelId,
      modelPath: params.modelPath,
      task: params.task,
      backend: params.backend
    });
    writeFileSync6(cfgPath, JSON.stringify(serverConfigPayload, null, 2), "utf8");
    const args = params.family === "zonos3" ? buildZonosServerArgs({
      backbonePath: params.modelPath,
      backend: params.backend,
      port: params.port,
      voicesDirPath: params.voicesDirPath,
      configPath: cfgPath
    }) : buildQwen3TtsServerArgs({
      modelPath: params.modelPath,
      task: params.task,
      backend: params.backend,
      port: params.port,
      voicesDirPath: params.voicesDirPath,
      configPath: cfgPath
    });
    const child = (params.spawnImpl ?? spawn4)(params.serverBinaryPath, args, {
      cwd: path12.dirname(params.serverBinaryPath),
      env: buildBinaryEnv(params.serverBinaryPath),
      windowsHide: true,
      stdio: "ignore"
    });
    const spawnErrBox = { error: null };
    child.on("error", (err) => {
      spawnErrBox.error = err;
      if (activeAudioCppServer?.child === child) {
        activeAudioCppServer = null;
      }
    });
    activeAudioCppServer = {
      child,
      port: params.port,
      backend: params.backend,
      family: params.family,
      modelId: params.modelId,
      task: params.task,
      modelPath: params.modelPath,
      voicesDir: params.voicesDirPath,
      configPath: cfgPath
    };
    child.once("exit", () => {
      if (activeAudioCppServer?.child === child) {
        activeAudioCppServer = null;
      }
      rmSync7(cfgPath, { force: true });
    });
    const healthy = spawnErrBox.error ? false : await waitForZonosHealth(baseUrl, child, 25e3);
    if (!healthy) {
      await stopAudioCppServer({ keepStartLock: true });
      const engineLabel = params.family === "zonos3" ? "ZONOS3-Mini" : "Qwen3-TTS";
      throw new Error(
        spawnErrBox.error ? `${engineLabel} \uC74C\uC131 \uC11C\uBC84\uB97C \uC2E4\uD589\uD558\uC9C0 \uBABB\uD588\uC2B5\uB2C8\uB2E4: ${spawnErrBox.error.message}` : `${engineLabel} \uC74C\uC131 \uC11C\uBC84\uAC00 \uC900\uBE44 \uC2DC\uAC04 \uB0B4\uC5D0 \uC751\uB2F5\uD558\uC9C0 \uC54A\uC558\uC2B5\uB2C8\uB2E4.`
      );
    }
    touchZonosActivity();
    return baseUrl;
  })().finally(() => {
    audioCppStartPromise = null;
  });
  return audioCppStartPromise;
}
async function ensureZonosServerRunning(params) {
  return ensureAudioCppServerRunning({
    serverBinaryPath: params.serverBinaryPath,
    family: "zonos3",
    modelId: "zonos3",
    task: "clon",
    modelPath: params.backbonePath,
    backend: params.backend,
    port: params.port,
    voicesDirPath: params.voicesDirPath,
    spawnImpl: params.spawnImpl
  });
}
var audioInstallState = {
  running: false,
  artifactId: "",
  artifactName: "",
  queue: [],
  completed: [],
  percent: 0,
  message: "",
  error: null,
  cancelled: false,
  finishedAt: null
};
var audioInstallAbort = null;
function getAudioInstallStatus() {
  return {
    ...audioInstallState,
    queue: [...audioInstallState.queue],
    completed: [...audioInstallState.completed]
  };
}
function cancelAudioInstall() {
  if (audioInstallAbort) {
    audioInstallState.cancelled = true;
    audioInstallState.message = "\uB2E4\uC6B4\uB85C\uB4DC \uCDE8\uC18C \uC911...";
    audioInstallAbort.abort();
  }
  return getAudioInstallStatus();
}
function isSafeArchiveEntryPath(entryPath) {
  const normalized = entryPath.replace(/\\/g, "/").trim();
  if (!normalized || normalized.includes("\0")) return false;
  if (normalized.startsWith("/")) return false;
  if (/^[a-zA-Z]:/.test(normalized)) return false;
  const parts = normalized.split("/");
  if (parts.some((p) => p === "..")) return false;
  return true;
}
async function validateArchiveEntriesSafe(archivePath) {
  const { stdout: listOut } = await execFileAsync2("tar", ["-tf", archivePath], {
    windowsHide: true,
    maxBuffer: 16 * 1024 * 1024
  });
  const lines = listOut.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  for (const entry of lines) {
    if (!isSafeArchiveEntryPath(entry)) {
      throw new Error(`\uC555\uCD95 \uD30C\uC77C\uC5D0 \uC548\uC804\uD558\uC9C0 \uC54A\uC740 \uACBD\uB85C\uAC00 \uD3EC\uD568\uB418\uC5B4 \uC788\uC2B5\uB2C8\uB2E4: ${entry}`);
    }
  }
  const { stdout: verboseOut } = await execFileAsync2("tar", ["-tvf", archivePath], {
    windowsHide: true,
    maxBuffer: 16 * 1024 * 1024
  });
  for (const rawLine of verboseOut.split(/\r?\n/)) {
    const line2 = rawLine.trim();
    if (!line2) continue;
    if (/^[lh]/i.test(line2) || /\s+->\s+/.test(line2) || /\s+link to\s+/i.test(line2)) {
      throw new Error(`\uC555\uCD95 \uD30C\uC77C\uC5D0 \uD5C8\uC6A9\uB418\uC9C0 \uC54A\uC740 \uB9C1\uD06C \uD56D\uBAA9\uC774 \uD3EC\uD568\uB418\uC5B4 \uC788\uC2B5\uB2C8\uB2E4: ${line2.slice(0, 120)}`);
    }
  }
}
async function extractArchiveSafely(archivePath, destDir) {
  await validateArchiveEntriesSafe(archivePath);
  mkdirSync8(destDir, { recursive: true });
  await execFileAsync2("tar", ["-xf", archivePath, "-C", destDir], {
    windowsHide: true,
    maxBuffer: 16 * 1024 * 1024
  });
}
async function downloadFileWithProgress(url, destPath, signal, onProgress) {
  mkdirSync8(path12.dirname(destPath), { recursive: true });
  const tmpPath = `${destPath}.part`;
  const res = await fetch(url, {
    headers: { "User-Agent": "rona-pc-server" },
    redirect: "follow",
    signal
  });
  if (!res.ok || !res.body) {
    throw new Error(`\uD30C\uC77C \uB0B4\uB824\uBC1B\uAE30 \uC2E4\uD328 (${res.status}): ${path12.basename(destPath)}`);
  }
  const total = Number(res.headers.get("content-length") || 0);
  let received = 0;
  const out = createWriteStream6(tmpPath);
  const nodeStream = Readable3.fromWeb(res.body);
  nodeStream.on("data", (chunk) => {
    received += chunk.length;
    if (total > 0) onProgress(Math.min(1, received / total));
  });
  try {
    await pipeline2(nodeStream, out);
    renameSync7(tmpPath, destPath);
  } catch (err) {
    rmSync7(tmpPath, { force: true });
    throw err;
  }
}
function computePathDiskBytes(targetPath, maxDepth = 4) {
  if (!targetPath || !existsSync12(targetPath)) return 0;
  try {
    const st = statSync9(targetPath);
    if (st.isFile()) return st.size;
    if (!st.isDirectory() || maxDepth <= 0) return 0;
    let total = 0;
    for (const entry of readdirSync5(targetPath, { withFileTypes: true })) {
      const full = path12.join(targetPath, entry.name);
      if (entry.isFile()) {
        try {
          total += statSync9(full).size;
        } catch {
        }
      } else if (entry.isDirectory()) {
        total += computePathDiskBytes(full, maxDepth - 1);
      }
    }
    return total;
  } catch {
    return 0;
  }
}
function resolveInstalledArtifactInfo(serverCfg, spec) {
  const defaultTarget = resolveArtifactTargetPath(serverCfg, spec);
  const audio = getEffectiveAudioConfig(serverCfg);
  const runtimeDir = serverCfg.runtime_dir;
  if (spec.id === "runtime-audiocpp") {
    const zBins = detectZonosBinaries(audio, runtimeDir);
    if (zBins.serverPath || zBins.cliPath) {
      return { installed: true, path: path12.dirname(zBins.serverPath || zBins.cliPath) };
    }
  } else if (spec.id === "runtime-sherpa-onnx") {
    const sOff = detectSherpaBinary(audio, runtimeDir, "sherpa-onnx-offline");
    const sTts = detectSherpaBinary(audio, runtimeDir, "sherpa-onnx-offline-tts");
    if (sOff || sTts) {
      return { installed: true, path: path12.dirname(sOff || sTts) };
    }
  } else if (spec.id === "tts-qwen3-1.7b-base") {
    const q = detectQwen3TtsModel(serverCfg, "base");
    if (q.modelPath) {
      return { installed: true, path: q.dir || path12.dirname(q.modelPath) };
    }
  } else if (spec.id === "tts-qwen3-1.7b-voicedesign") {
    const q = detectQwen3TtsModel(serverCfg, "voicedesign");
    if (q.modelPath) {
      return { installed: true, path: q.dir || path12.dirname(q.modelPath) };
    }
  } else if (spec.id === "tts-qwen3-1.7b-customvoice") {
    const q = detectQwen3TtsModel(serverCfg, "customvoice");
    if (q.modelPath) {
      return { installed: true, path: q.dir || path12.dirname(q.modelPath) };
    }
  } else if (spec.id === "stt-qwen3-asr-0.6b") {
    const qm = detectQwen3AsrModels(audio, serverCfg);
    if (qm.dir) {
      return { installed: true, path: qm.dir };
    }
  } else if (spec.id === "stt-whisper-ko-turbo") {
    const wm = detectWhisperModel(audio, serverCfg);
    if (wm) {
      return { installed: true, path: wm };
    }
  }
  for (const candidate of resolveArtifactCandidatePaths(serverCfg, spec)) {
    if (spec.kind === "single_file") {
      if (existsSync12(candidate)) {
        return { installed: true, path: candidate };
      }
      continue;
    }
    if (!existsSync12(candidate)) continue;
    if (spec.requiredMarkers.some((marker) => Boolean(findFileRecursive(candidate, marker, 3)))) {
      return { installed: true, path: candidate };
    }
  }
  return { installed: false, path: defaultTarget };
}
function isArtifactInstalled(serverCfg, spec) {
  return resolveInstalledArtifactInfo(serverCfg, spec).installed;
}
function getAudioCatalog(serverCfg) {
  return {
    ok: true,
    artifacts: KOREAN_AUDIO_ARTIFACTS.map((spec) => {
      const info = resolveInstalledArtifactInfo(serverCfg, spec);
      return {
        id: spec.id,
        name: spec.name,
        category: spec.category,
        recommended: spec.recommended,
        hiddenInUi: Boolean(spec.hiddenInUi),
        uiScope: spec.uiScope,
        description: spec.description,
        sizeHint: spec.sizeHint,
        sizeBytes: info.installed ? computePathDiskBytes(info.path) : 0,
        installed: info.installed,
        targetPath: info.path
      };
    }),
    installStatus: getAudioInstallStatus()
  };
}
function buildOptimalPcAudioConfigForInstalledArtifacts(currentAudio, completedIds, _serverCfg) {
  const next = {
    ...currentAudio,
    koreanTextNormalize: true
  };
  const idSet = new Set(completedIds);
  if (idSet.has("tts-qwen3-1.7b-base") || idSet.has("tts-qwen3-1.7b-voicedesign") || idSet.has("tts-qwen3-1.7b-customvoice") || idSet.has("tts-zonos3-mini") || idSet.has("tts-supertonic3-ko")) {
    next.ttsProvider = "qwen3_tts_clone";
    next.zonosBackend = currentAudio.zonosBackend || "cpu";
  }
  if (idSet.has("stt-qwen3-asr-0.6b")) {
    next.sttProvider = "qwen3_asr_local";
  } else if (idSet.has("stt-whisper-ko-turbo")) {
    next.sttProvider = "whisper_local";
  }
  return next;
}
var QWEN3_TTS_ARTIFACT_IDS = /* @__PURE__ */ new Set([
  "tts-qwen3-1.7b-base",
  "tts-qwen3-1.7b-voicedesign",
  "tts-qwen3-1.7b-customvoice"
]);
function resolveInstallQueueWithDependencies(serverCfg, artifactIds) {
  const uniqueIds = [...new Set(artifactIds.map((s) => s.trim()).filter(Boolean))];
  const resolvedSpecs = [];
  const added = /* @__PURE__ */ new Set();
  const pushSpecById = (id) => {
    if (added.has(id)) return;
    const spec = KOREAN_AUDIO_ARTIFACTS.find((a) => a.id === id);
    if (!spec) return;
    added.add(spec.id);
    resolvedSpecs.push(spec);
  };
  for (const rawId of uniqueIds) {
    const spec = KOREAN_AUDIO_ARTIFACTS.find((a) => a.id === rawId);
    if (!spec) continue;
    if (QWEN3_TTS_ARTIFACT_IDS.has(spec.id)) {
      const audioCppSpec = KOREAN_AUDIO_ARTIFACTS.find((a) => a.id === "runtime-audiocpp");
      if (audioCppSpec && !isArtifactInstalled(serverCfg, audioCppSpec)) {
        pushSpecById("runtime-audiocpp");
      }
    } else if (spec.id === "stt-qwen3-asr-0.6b") {
      const sherpaSpec = KOREAN_AUDIO_ARTIFACTS.find((a) => a.id === "runtime-sherpa-onnx");
      if (sherpaSpec && !isArtifactInstalled(serverCfg, sherpaSpec)) {
        pushSpecById("runtime-sherpa-onnx");
      }
    }
    pushSpecById(spec.id);
  }
  return resolvedSpecs;
}
function startAudioArtifactInstall(serverCfg, artifactIds, options) {
  if (audioInstallState.running) {
    return {
      accepted: false,
      status: getAudioInstallStatus(),
      error: "\uC774\uBBF8 \uC74C\uC131 \uBAA8\uB378 \uB610\uB294 \uC2E4\uD589 \uC5D4\uC9C4\uC744 \uC124\uCE58\uD558\uACE0 \uC788\uC2B5\uB2C8\uB2E4."
    };
  }
  const specs = resolveInstallQueueWithDependencies(serverCfg, artifactIds);
  if (specs.length === 0) {
    return {
      accepted: false,
      status: getAudioInstallStatus(),
      error: "\uC124\uCE58\uD560 \uC720\uD6A8\uD55C \uD55C\uAD6D\uC5B4 \uC74C\uC131 \uD56D\uBAA9\uC744 \uC120\uD0DD\uD574 \uC8FC\uC138\uC694."
    };
  }
  audioInstallAbort = new AbortController();
  Object.assign(audioInstallState, {
    running: true,
    artifactId: specs[0].id,
    artifactName: specs[0].name,
    queue: specs.map((s) => s.id),
    completed: [],
    percent: 0,
    message: `${specs[0].name} \uC124\uCE58\uB97C \uC900\uBE44\uD558\uB294 \uC911...`,
    error: null,
    cancelled: false,
    finishedAt: null
  });
  const signal = audioInstallAbort.signal;
  void (async () => {
    const dlRoot = path12.join(serverCfg.runtime_dir, "_audio_downloads");
    mkdirSync8(dlRoot, { recursive: true });
    try {
      for (let i = 0; i < specs.length; i++) {
        if (signal.aborted) throw new Error("\uC0AC\uC6A9\uC790\uAC00 \uC124\uCE58\uB97C \uCDE8\uC18C\uD588\uC2B5\uB2C8\uB2E4.");
        const spec = specs[i];
        const target = resolveArtifactTargetPath(serverCfg, spec);
        audioInstallState.artifactId = spec.id;
        audioInstallState.artifactName = spec.name;
        const basePct = i / specs.length * 100;
        const slicePct = 100 / specs.length;
        if (spec.kind === "archive" && spec.archiveUrl) {
          const archiveName = path12.basename(new URL(spec.archiveUrl).pathname) || `${spec.id}.tar.bz2`;
          const archivePath = path12.join(dlRoot, archiveName);
          audioInstallState.message = `${spec.name} \uB0B4\uB824\uBC1B\uB294 \uC911...`;
          await downloadFileWithProgress(spec.archiveUrl, archivePath, signal, (ratio) => {
            audioInstallState.percent = Math.round(basePct + ratio * slicePct * 0.85);
          });
          audioInstallState.message = `${spec.name} \uC555\uCD95 \uD574\uC81C \uC911...`;
          await extractArchiveSafely(archivePath, target);
          rmSync7(archivePath, { force: true });
        } else if (spec.kind === "single_file" && spec.files?.[0]) {
          audioInstallState.message = `${spec.name} \uB0B4\uB824\uBC1B\uB294 \uC911...`;
          await downloadFileWithProgress(spec.files[0].url, target, signal, (ratio) => {
            audioInstallState.percent = Math.round(basePct + ratio * slicePct);
          });
        } else if (spec.kind === "files" && spec.files?.length) {
          mkdirSync8(target, { recursive: true });
          for (let fIdx = 0; fIdx < spec.files.length; fIdx++) {
            if (signal.aborted) throw new Error("\uC0AC\uC6A9\uC790\uAC00 \uC124\uCE58\uB97C \uCDE8\uC18C\uD588\uC2B5\uB2C8\uB2E4.");
            const fileSpec = spec.files[fIdx];
            const destFile = path12.join(target, fileSpec.relativeDest);
            audioInstallState.message = `${spec.name} (${fIdx + 1}/${spec.files.length}) \uB0B4\uB824\uBC1B\uB294 \uC911...`;
            await downloadFileWithProgress(fileSpec.url, destFile, signal, (ratio) => {
              const subRatio = (fIdx + ratio) / spec.files.length;
              audioInstallState.percent = Math.round(basePct + subRatio * slicePct);
            });
          }
        }
        audioInstallState.completed.push(spec.id);
        audioInstallState.percent = Math.round((i + 1) / specs.length * 100);
      }
      audioInstallState.percent = 100;
      if (audioInstallState.completed.length > 0 && options?.onComplete) {
        try {
          options.onComplete([...audioInstallState.completed]);
        } catch {
        }
      }
      audioInstallState.message = "\uC124\uCE58 \uC644\uB8CC \xB7 PC \uD658\uACBD\uC5D0 \uB9DE\uB294 \uCD5C\uC801 \uC124\uC815\uC774 \uC790\uB3D9 \uC801\uC6A9\uB418\uC5C8\uC2B5\uB2C8\uB2E4.";
      audioInstallState.finishedAt = Date.now();
    } catch (err) {
      const aborted = signal.aborted || audioInstallState.cancelled;
      audioInstallState.error = aborted ? null : err instanceof Error ? err.message : String(err);
      audioInstallState.message = aborted ? "\uC124\uCE58\uAC00 \uCDE8\uC18C\uB418\uC5C8\uC2B5\uB2C8\uB2E4." : `\uC124\uCE58 \uC2E4\uD328: ${audioInstallState.error}`;
      audioInstallState.finishedAt = Date.now();
    } finally {
      audioInstallState.running = false;
      audioInstallAbort = null;
      rmSync7(dlRoot, { recursive: true, force: true });
    }
  })();
  return { accepted: true, status: getAudioInstallStatus() };
}
var AUDIO_ARTIFACT_ALIAS_MAP = {
  "runtime-audiocpp": "runtime-audiocpp",
  "audio-cpp": "runtime-audiocpp",
  "audiocpp": "runtime-audiocpp",
  "runtime-sherpa-onnx": "runtime-sherpa-onnx",
  "sherpa-onnx": "runtime-sherpa-onnx",
  "tts-qwen3-1.7b-base": "tts-qwen3-1.7b-base",
  "qwen3-tts-1.7b-base": "tts-qwen3-1.7b-base",
  "qwen3-tts-base": "tts-qwen3-1.7b-base",
  "tts-qwen3-1.7b-voicedesign": "tts-qwen3-1.7b-voicedesign",
  "qwen3-tts-1.7b-voicedesign": "tts-qwen3-1.7b-voicedesign",
  "qwen3-tts-voicedesign": "tts-qwen3-1.7b-voicedesign",
  "tts-qwen3-1.7b-customvoice": "tts-qwen3-1.7b-customvoice",
  "qwen3-tts-1.7b-customvoice": "tts-qwen3-1.7b-customvoice",
  "qwen3-tts-customvoice": "tts-qwen3-1.7b-customvoice",
  "stt-qwen3-asr-0.6b": "stt-qwen3-asr-0.6b",
  "qwen3-asr-0.6b": "stt-qwen3-asr-0.6b",
  "stt-whisper-ko-turbo": "stt-whisper-ko-turbo",
  "whisper-ko-turbo": "stt-whisper-ko-turbo",
  "whisper": "stt-whisper-ko-turbo"
};
function isStrictChildPath(parentDir, targetPath) {
  if (!parentDir || !targetPath) return false;
  const normParent = path12.resolve(parentDir);
  const normTarget = path12.resolve(targetPath);
  const rel = path12.relative(normParent, normTarget);
  return Boolean(rel && rel !== "." && !rel.startsWith("..") && !path12.isAbsolute(rel));
}
async function removePathWithRetry(targetPath, retries = 5) {
  for (let attempt = 0; attempt < retries; attempt++) {
    if (!existsSync12(targetPath)) return true;
    try {
      rmSync7(targetPath, { recursive: true, force: true });
      if (!existsSync12(targetPath)) return true;
    } catch {
    }
    if (attempt < retries - 1) {
      await new Promise((r) => setTimeout(r, 120 * (attempt + 1)));
    }
  }
  return !existsSync12(targetPath);
}
async function uninstallAudioArtifact(serverCfg, rawArtifactId, env) {
  const cleanKey = String(rawArtifactId || "").trim().toLowerCase();
  const canonicalId = AUDIO_ARTIFACT_ALIAS_MAP[cleanKey];
  const spec = canonicalId ? KOREAN_AUDIO_ARTIFACTS.find((a) => a.id === canonicalId) : void 0;
  if (!spec) {
    return {
      ok: false,
      id: rawArtifactId,
      deleted: false,
      freedBytes: 0,
      removedPaths: [],
      error: `\uC0AD\uC81C\uD560 \uC218 \uC5C6\uB294 \uC74C\uC131 \uBAA8\uB378 \uD56D\uBAA9\uC785\uB2C8\uB2E4: ${rawArtifactId}`
    };
  }
  if (audioInstallState.running && (audioInstallState.artifactId === spec.id || audioInstallState.queue.includes(spec.id))) {
    return {
      ok: false,
      id: spec.id,
      name: spec.name,
      deleted: false,
      freedBytes: 0,
      removedPaths: [],
      error: "\uD604\uC7AC \uC124\uCE58\uAC00 \uC9C4\uD589 \uC911\uC778 \uC74C\uC131 \uBAA8\uB378\uC740 \uC0AD\uC81C\uD560 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4. \uC124\uCE58\uB97C \uBA3C\uC800 \uCDE8\uC18C\uD574 \uC8FC\uC138\uC694."
    };
  }
  if (spec.id === "runtime-audiocpp" || spec.id === "tts-qwen3-1.7b-base" || spec.id === "tts-qwen3-1.7b-voicedesign" || spec.id === "tts-qwen3-1.7b-customvoice") {
    await stopAudioCppServer();
  }
  const allowedParents = spec.targetBase === "runtime" ? [path12.resolve(serverCfg.runtime_dir)] : [...resolveAudioModelsRoots(serverCfg), path12.resolve(appRoot(), "models")];
  const installedInfo = resolveInstalledArtifactInfo(serverCfg, spec);
  const rawCandidates = [
    ...installedInfo.installed && installedInfo.path ? [installedInfo.path] : [],
    ...resolveArtifactCandidatePaths(serverCfg, spec)
  ];
  const uniqueExisting = [...new Set(rawCandidates.map((p) => path12.resolve(p)))].filter((p) => {
    if (!existsSync12(p)) return false;
    return allowedParents.some((parent) => isStrictChildPath(parent, p));
  });
  if (spec.targetBase === "runtime") {
    const canonicalTarget = path12.resolve(resolveArtifactTargetPath(serverCfg, spec));
    if (existsSync12(canonicalTarget) && allowedParents.some((parent) => isStrictChildPath(parent, canonicalTarget)) && !uniqueExisting.includes(canonicalTarget)) {
      uniqueExisting.push(canonicalTarget);
    }
  }
  let freedBytes = 0;
  const removedPaths = [];
  for (const targetPath of uniqueExisting) {
    if (!existsSync12(targetPath)) continue;
    const sizeBefore = computePathDiskBytes(targetPath, 6);
    const removed = await removePathWithRetry(targetPath);
    if (removed) {
      freedBytes += sizeBefore;
      removedPaths.push(targetPath);
    } else {
      return {
        ok: false,
        id: spec.id,
        name: spec.name,
        deleted: removedPaths.length > 0,
        freedBytes,
        removedPaths,
        error: `\uD30C\uC77C\uC774 \uC0AC\uC6A9 \uC911\uC774\uC5B4\uC11C \uC0AD\uC81C\uD558\uC9C0 \uBABB\uD588\uC2B5\uB2C8\uB2E4: ${path12.basename(targetPath)}`,
        status: getAudioStatus(serverCfg, env),
        catalog: getAudioCatalog(serverCfg)
      };
    }
  }
  return {
    ok: true,
    id: spec.id,
    name: spec.name,
    deleted: removedPaths.length > 0,
    freedBytes,
    removedPaths,
    status: getAudioStatus(serverCfg, env),
    catalog: getAudioCatalog(serverCfg)
  };
}
function getAudioStatus(serverCfg, env) {
  const audio = getEffectiveAudioConfig(serverCfg);
  const runtimeDir = serverCfg.runtime_dir;
  const sherpaOfflineBin = detectSherpaBinary(audio, runtimeDir, "sherpa-onnx-offline");
  const sherpaTtsBin = detectSherpaBinary(audio, runtimeDir, "sherpa-onnx-offline-tts");
  const sileroVadPath = detectSileroVadPath(audio, serverCfg);
  const qwenModels = detectQwen3AsrModels(audio, serverCfg);
  const zipModels = detectZipformerKoModels(audio, serverCfg);
  const senseModels = detectSenseVoiceKoModels(audio, serverCfg);
  const whisperBin = detectWhisperBinary(audio, runtimeDir);
  const whisperModel = detectWhisperModel(audio, serverCfg);
  const sttEngines = {
    qwen3_asr_local: {
      available: Boolean(sherpaOfflineBin && qwenModels.convFrontend && qwenModels.encoder && qwenModels.decoder),
      binaryPath: sherpaOfflineBin,
      modelPath: qwenModels.dir,
      ...!sherpaOfflineBin ? { reason: "sherpa-onnx \uB7F0\uD0C0\uC784\uC774 \uD544\uC694\uD569\uB2C8\uB2E4." } : !qwenModels.dir ? { reason: "Qwen3-ASR 0.6B \uBAA8\uB378\uC774 \uC124\uCE58\uB418\uC9C0 \uC54A\uC558\uC2B5\uB2C8\uB2E4." } : {}
    },
    zipformer_ko_local: {
      available: Boolean(sherpaOfflineBin && zipModels.encoder && zipModels.decoder && zipModels.joiner && zipModels.tokens),
      binaryPath: sherpaOfflineBin,
      modelPath: zipModels.dir,
      ...!sherpaOfflineBin ? { reason: "sherpa-onnx \uB7F0\uD0C0\uC784\uC774 \uD544\uC694\uD569\uB2C8\uB2E4." } : !zipModels.dir ? { reason: "Zipformer \uD55C\uAD6D\uC5B4 \uBAA8\uB378\uC774 \uC124\uCE58\uB418\uC9C0 \uC54A\uC558\uC2B5\uB2C8\uB2E4." } : {}
    },
    whisper_local: {
      available: Boolean(whisperBin && whisperModel),
      binaryPath: whisperBin,
      modelPath: whisperModel,
      ...!whisperBin ? { reason: "whisper-cli \uBC14\uC774\uB108\uB9AC\uAC00 \uC5C6\uC2B5\uB2C8\uB2E4." } : !whisperModel ? { reason: "Whisper \uBAA8\uB378 \uD30C\uC77C\uC774 \uC5C6\uC2B5\uB2C8\uB2E4." } : {}
    },
    sensevoice_ko_local: {
      available: Boolean(sherpaOfflineBin && senseModels.model && senseModels.tokens && !senseModels.blockedCorrupted),
      binaryPath: sherpaOfflineBin,
      modelPath: senseModels.dir,
      ...senseModels.blockedCorrupted ? { reason: "\uD55C\uAD6D\uC5B4 \uC190\uC0C1\uC774 \uD655\uC778\uB41C 2025-09-09 \uCCB4\uD06C\uD3EC\uC778\uD2B8\uB294 \uCC28\uB2E8\uB429\uB2C8\uB2E4. 2024-07-17 \uBC84\uC804\uC744 \uC0AC\uC6A9\uD574 \uC8FC\uC138\uC694." } : !sherpaOfflineBin ? { reason: "sherpa-onnx \uB7F0\uD0C0\uC784\uC774 \uD544\uC694\uD569\uB2C8\uB2E4." } : !senseModels.dir ? { reason: "SenseVoice \uD55C\uAD6D\uC5B4 \uBAA8\uB378\uC774 \uC124\uCE58\uB418\uC9C0 \uC54A\uC558\uC2B5\uB2C8\uB2E4." } : {}
    }
  };
  const zonosBins = detectZonosBinaries(audio, runtimeDir);
  const qwenBaseModel = detectQwen3TtsModel(serverCfg, "base");
  const qwenVoiceDesignModel = detectQwen3TtsModel(serverCfg, "voicedesign");
  const qwenCustomVoiceModel = detectQwen3TtsModel(serverCfg, "customvoice");
  const zonosModels = detectZonosModels(audio, serverCfg);
  const supertonicModels = detectSupertonicModels(audio, serverCfg);
  const legacyTtsBin = detectLegacyTtsBinary(audio, runtimeDir);
  const hasExternalUrl = Boolean(audio.externalCloneApiUrl && /^https?:\/\//i.test(audio.externalCloneApiUrl));
  const windowsSapiAvailable = IS_WIN2 && audio.ttsProvider === "local_tts";
  const audioCppBin = zonosBins.serverPath || zonosBins.cliPath;
  const qwen3BaseAvailable = Boolean(audioCppBin && qwenBaseModel.modelPath);
  const qwen3VoiceDesignAvailable = Boolean(audioCppBin && qwenVoiceDesignModel.modelPath);
  const qwen3CustomVoiceAvailable = Boolean(audioCppBin && qwenCustomVoiceModel.modelPath);
  const ttsEngines = {
    qwen3_tts_clone: {
      available: Boolean(qwen3BaseAvailable || qwen3CustomVoiceAvailable),
      binaryPath: audioCppBin,
      modelPath: qwenBaseModel.modelPath || qwenCustomVoiceModel.modelPath,
      ...!audioCppBin ? { reason: "audio.cpp \uC2E4\uD589 \uC5D4\uC9C4\uC774 \uC124\uCE58\uB418\uC9C0 \uC54A\uC558\uC2B5\uB2C8\uB2E4." } : !qwenBaseModel.modelPath && !qwenCustomVoiceModel.modelPath ? { reason: "Qwen3-TTS 1.7B \uBAA8\uB378\uC774 \uC124\uCE58\uB418\uC9C0 \uC54A\uC558\uC2B5\uB2C8\uB2E4." } : {}
    },
    zonos3_clone: {
      available: Boolean(audioCppBin && zonosModels.backbonePath && zonosModels.zacPath),
      binaryPath: audioCppBin,
      modelPath: zonosModels.dir,
      ...!audioCppBin ? { reason: "audio.cpp \uC2E4\uD589 \uC5D4\uC9C4\uC774 \uC124\uCE58\uB418\uC9C0 \uC54A\uC558\uC2B5\uB2C8\uB2E4." } : !zonosModels.backbonePath ? { reason: "ZONOS3-Mini GGUF \uBAA8\uB378\uC774 \uC124\uCE58\uB418\uC9C0 \uC54A\uC558\uC2B5\uB2C8\uB2E4." } : {}
    },
    supertonic3_ko: {
      available: Boolean(sherpaTtsBin && supertonicModels.dir),
      binaryPath: sherpaTtsBin,
      modelPath: supertonicModels.dir,
      ...!sherpaTtsBin ? { reason: "sherpa-onnx \uC2E4\uD589 \uC5D4\uC9C4\uC774 \uD544\uC694\uD569\uB2C8\uB2E4." } : !supertonicModels.dir ? { reason: "Supertonic-3 \uD55C\uAD6D\uC5B4 \uBAA8\uB378\uC774 \uC124\uCE58\uB418\uC9C0 \uC54A\uC558\uC2B5\uB2C8\uB2E4." } : {}
    },
    external_clone_api: {
      available: hasExternalUrl,
      binaryPath: "",
      modelPath: audio.externalCloneApiUrl,
      ...!hasExternalUrl ? { reason: "\uC678\uBD80 \uBCF4\uC774\uC2A4 \uD074\uB85C\uB2DD API \uC8FC\uC18C\uAC00 \uC124\uC815\uB418\uC9C0 \uC54A\uC558\uC2B5\uB2C8\uB2E4." } : {}
    },
    local_tts: {
      available: Boolean(legacyTtsBin || windowsSapiAvailable),
      binaryPath: legacyTtsBin,
      modelPath: audio.ttsVoice
    }
  };
  const sttOrder = [
    "qwen3_asr_local",
    "zipformer_ko_local",
    "whisper_local",
    "sensevoice_ko_local"
  ];
  let activeStt = "browser_fallback";
  if (audio.sttProvider !== "browser_fallback" && sttEngines[audio.sttProvider]?.available) {
    activeStt = audio.sttProvider;
  } else if (audio.sttProvider !== "browser_fallback") {
    const firstReady = sttOrder.find((p) => sttEngines[p].available);
    if (firstReady) activeStt = firstReady;
  }
  const activeSttInfo = activeStt !== "browser_fallback" ? sttEngines[activeStt] : null;
  const sttAvailable = Boolean(activeSttInfo?.available);
  const ttsOrder = [
    "qwen3_tts_clone",
    "zonos3_clone",
    "supertonic3_ko",
    "external_clone_api",
    "local_tts"
  ];
  let activeTts = "browser_fallback";
  if (audio.ttsProvider !== "browser_fallback" && ttsEngines[audio.ttsProvider]?.available) {
    activeTts = audio.ttsProvider;
  } else if (audio.ttsProvider !== "browser_fallback") {
    const firstReady = ttsOrder.find((p) => ttsEngines[p].available);
    if (firstReady) activeTts = firstReady;
  }
  let ttsEngine = "browser_fallback";
  let ttsBinaryPath = "";
  let ttsModelPath = "";
  if (activeTts === "qwen3_tts_clone") {
    ttsEngine = zonosBins.serverPath ? "qwen3_tts_server" : "qwen3_tts_cli";
    ttsBinaryPath = audioCppBin;
    ttsModelPath = qwenBaseModel.modelPath || qwenCustomVoiceModel.modelPath;
  } else if (activeTts === "zonos3_clone") {
    ttsEngine = zonosBins.serverPath ? "zonos3_server" : "zonos3_cli";
    ttsBinaryPath = audioCppBin;
    ttsModelPath = zonosModels.dir;
  } else if (activeTts === "supertonic3_ko") {
    ttsEngine = "supertonic3_ko";
    ttsBinaryPath = sherpaTtsBin;
    ttsModelPath = supertonicModels.dir;
  } else if (activeTts === "external_clone_api") {
    ttsEngine = "external_clone_api";
    ttsModelPath = audio.externalCloneApiUrl;
  } else if (activeTts === "local_tts") {
    ttsEngine = legacyTtsBin ? "binary" : "windows_sapi";
    ttsBinaryPath = legacyTtsBin;
    ttsModelPath = audio.ttsVoice;
  }
  const ttsAvailable = activeTts !== "browser_fallback";
  let voiceBankCount = 0;
  try {
    voiceBankCount = new VoiceBankStore().list().length;
  } catch {
    voiceBankCount = 0;
  }
  const recommendedStt = sttOrder.find((p) => sttEngines[p].available) ?? "qwen3_asr_local";
  const recommendedTts = ttsEngines.qwen3_tts_clone.available ? "qwen3_tts_clone" : ttsEngines.zonos3_clone.available ? "zonos3_clone" : "qwen3_tts_clone";
  const zonosRunning = isZonosServerRunning();
  const activeModelId = getActiveAudioCppModelId();
  const voiceBankDirPath = voicesDir();
  const cpus = os6.cpus();
  const device = {
    audioBackend: audio.zonosBackend,
    gpuBackend: String(env?.gpu?.backend || "cpu"),
    gpuDeviceName: String(env?.gpu?.deviceName || ""),
    vramTotalMb: Number(env?.gpu?.vramTotalMb) || 0,
    vramUsedMb: Number(env?.gpu?.vramUsedMb) || 0,
    vramFreeMb: Number(env?.gpu?.vramFreeMb) || 0,
    cudaVersion: String(env?.cuda?.version || ""),
    cudaSource: String(env?.cuda?.source || "none"),
    cpuModel: String(env?.cpu?.model || cpus?.[0]?.model || ""),
    cpuCores: Number(env?.cpu?.logicalCores) || cpus?.length || 0
  };
  const models = KOREAN_AUDIO_ARTIFACTS.map((spec) => {
    const info = resolveInstalledArtifactInfo(serverCfg, spec);
    const targetPath = info.path;
    const installed = info.installed;
    const isQwenBase = spec.id === "tts-qwen3-1.7b-base";
    const isQwenVoiceDesign = spec.id === "tts-qwen3-1.7b-voicedesign";
    const isQwenCustomVoice = spec.id === "tts-qwen3-1.7b-customvoice";
    const isRunningThis = zonosRunning && (isQwenBase && activeModelId === "qwen3_tts_base" || isQwenVoiceDesign && activeModelId === "qwen3_tts_voicedesign" || isQwenCustomVoice && activeModelId === "qwen3_tts_customvoice");
    const isActiveModel = isQwenBase && activeTts === "qwen3_tts_clone" || isQwenVoiceDesign && activeModelId === "qwen3_tts_voicedesign" || isQwenCustomVoice && activeModelId === "qwen3_tts_customvoice" || spec.id === "stt-qwen3-asr-0.6b" && activeStt === "qwen3_asr_local" || spec.id === "stt-whisper-ko-turbo" && activeStt === "whisper_local";
    const statusLabel = !installed ? "not_installed" : isRunningThis ? "running" : "ready";
    return {
      id: spec.id,
      name: spec.name,
      category: spec.category,
      hiddenInUi: Boolean(spec.hiddenInUi),
      uiScope: spec.uiScope,
      installed,
      active: isActiveModel && installed,
      status: statusLabel,
      sizeHint: spec.sizeHint,
      sizeBytes: installed ? computePathDiskBytes(targetPath) : 0,
      path: targetPath
    };
  });
  return {
    ok: true,
    stt: {
      provider: activeStt,
      configuredProvider: audio.sttProvider,
      available: sttAvailable,
      binaryPath: activeSttInfo?.binaryPath || "",
      modelPath: activeSttInfo?.modelPath || "",
      sileroVadPath,
      fallback: sttAvailable ? null : "browser",
      message: sttAvailable ? `\uD55C\uAD6D\uC5B4 \uB85C\uCEEC \uC74C\uC131 \uC778\uC2DD(${activeStt})\uC774 \uC900\uBE44\uB418\uC5C8\uC2B5\uB2C8\uB2E4.` : "\uC124\uCE58\uB41C \uB85C\uCEEC \uD55C\uAD6D\uC5B4 \uC74C\uC131 \uC778\uC2DD \uC5D4\uC9C4\uC774 \uC5C6\uC5B4 \uBE0C\uB77C\uC6B0\uC800 \uD3F4\uBC31\uC744 \uC548\uB0B4\uD569\uB2C8\uB2E4."
    },
    tts: {
      provider: activeTts,
      configuredProvider: audio.ttsProvider,
      available: ttsAvailable,
      engine: ttsEngine,
      binaryPath: ttsBinaryPath,
      modelPath: ttsModelPath,
      voice: audio.ttsVoice || "",
      fallback: ttsAvailable ? null : "browser",
      message: ttsAvailable ? `\uD55C\uAD6D\uC5B4 \uB85C\uCEEC \uC74C\uC131 \uD569\uC131(${activeTts})\uC774 \uC900\uBE44\uB418\uC5C8\uC2B5\uB2C8\uB2E4.` : "\uC124\uCE58\uB41C \uB85C\uCEEC \uD55C\uAD6D\uC5B4 \uC74C\uC131 \uD569\uC131 \uC5D4\uC9C4\uC774 \uC5C6\uC5B4 \uBE0C\uB77C\uC6B0\uC800 \uD3F4\uBC31\uC744 \uC548\uB0B4\uD569\uB2C8\uB2E4."
    },
    engines: {
      stt: sttEngines,
      tts: ttsEngines
    },
    recommendedStt,
    recommendedTts,
    voiceBankCount,
    zonosServerRunning: zonosRunning,
    zonosBackend: audio.zonosBackend,
    activeAudioCppModelId: activeModelId,
    qwen3Tts: {
      runtimeInstalled: Boolean(audioCppBin),
      baseInstalled: Boolean(qwenBaseModel.modelPath),
      voiceDesignInstalled: Boolean(qwenVoiceDesignModel.modelPath),
      customVoiceInstalled: Boolean(qwenCustomVoiceModel.modelPath),
      activeModelId
    },
    voiceBankDir: voiceBankDirPath,
    device,
    models
  };
}
function decodeBase64Payload(raw) {
  const clean = raw.trim();
  const commaIdx = clean.indexOf(",");
  const b64 = commaIdx >= 0 ? clean.slice(commaIdx + 1) : clean;
  return Buffer.from(b64, "base64");
}
function parseSherpaOfflineTranscript(stdout, stderr) {
  const combined = `${stdout}
${stderr}`;
  const lines = combined.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  for (let i = lines.length - 1; i >= 0; i--) {
    const line2 = lines[i];
    if (line2.startsWith("{") && line2.endsWith("}")) {
      try {
        const parsed = JSON.parse(line2);
        if (typeof parsed.text === "string") return parsed.text.trim();
      } catch {
      }
    }
  }
  const textMatch = combined.match(/"text"\s*:\s*"((?:\\.|[^"\\])*)"/);
  if (textMatch) {
    try {
      return JSON.parse(`"${textMatch[1]}"`).trim();
    } catch {
      return textMatch[1].trim();
    }
  }
  const cleanStdout = stdout.split(/\r?\n/).map((l) => l.trim()).filter((l) => l && !l.startsWith("----") && !l.endsWith(".wav") && !/^Elapsed seconds/i.test(l));
  return cleanStdout[cleanStdout.length - 1] || "";
}
function ensure16kMonoWavBuffer(rawBuf, mimeType) {
  const parsed = parseWavBuffer(rawBuf);
  if (parsed) {
    const resampled = parsed.sampleRate === STT_SAMPLE_RATE ? parsed.samples : resampleFloat32(parsed.samples, parsed.sampleRate, STT_SAMPLE_RATE);
    return encodeWav16BitMono(resampled, STT_SAMPLE_RATE);
  }
  if ((mimeType || "").toLowerCase().includes("pcm")) {
    const numSamples = Math.floor(rawBuf.length / 2);
    const samples = new Float32Array(numSamples);
    for (let i = 0; i < numSamples; i++) {
      samples[i] = rawBuf.readInt16LE(i * 2) / 32768;
    }
    return encodeWav16BitMono(samples, STT_SAMPLE_RATE);
  }
  return null;
}
async function runLocalStt(serverCfg, body) {
  const audio = getEffectiveAudioConfig(serverCfg);
  const status = getAudioStatus(serverCfg);
  const requestedProvider = body.provider || status.stt.provider;
  const effectiveProvider = requestedProvider !== "browser_fallback" && status.engines.stt[requestedProvider]?.available ? requestedProvider : status.stt.available ? status.stt.provider : "browser_fallback";
  if (effectiveProvider === "browser_fallback") {
    return {
      ok: true,
      provider: "browser_fallback",
      fallback: "browser",
      message: status.stt.message
    };
  }
  const rawAudio = (body.audioBase64 || "").trim();
  if (!rawAudio) {
    return {
      ok: false,
      provider: effectiveProvider,
      message: "\uC778\uC2DD\uD560 \uC624\uB514\uC624 \uB370\uC774\uD130(audioBase64)\uAC00 \uBE44\uC5B4 \uC788\uC2B5\uB2C8\uB2E4."
    };
  }
  const rawBuf = decodeBase64Payload(rawAudio);
  const tmpDir = mkdtempSync2(path12.join(os6.tmpdir(), "rona-stt-"));
  try {
    const wav16k = ensure16kMonoWavBuffer(rawBuf, body.mimeType);
    let inFile;
    if (wav16k) {
      inFile = path12.join(tmpDir, "input_16k.wav");
      writeFileSync6(inFile, wav16k);
    } else {
      const ext = (body.mimeType || "").includes("wav") ? ".wav" : (body.mimeType || "").includes("mp3") || (body.mimeType || "").includes("mpeg") ? ".mp3" : (body.mimeType || "").includes("ogg") ? ".ogg" : ".webm";
      inFile = path12.join(tmpDir, `input${ext}`);
      writeFileSync6(inFile, rawBuf);
    }
    const lang = (body.language || "ko").trim().toLowerCase().split(/[-_]/)[0] || "ko";
    let rawText = "";
    if (effectiveProvider === "qwen3_asr_local") {
      const bin = status.engines.stt.qwen3_asr_local.binaryPath;
      const m = detectQwen3AsrModels(audio, serverCfg);
      const args = [
        `--qwen3-asr-conv-frontend=${m.convFrontend}`,
        `--qwen3-asr-encoder=${m.encoder}`,
        `--qwen3-asr-decoder=${m.decoder}`,
        `--qwen3-asr-tokenizer=${m.tokenizerDir}`,
        "--num-threads=4",
        inFile
      ];
      const { stdout, stderr } = await execFileAsync2(bin, args, {
        timeout: 9e4,
        windowsHide: true,
        maxBuffer: 8 * 1024 * 1024,
        env: buildBinaryEnv(bin)
      });
      rawText = parseSherpaOfflineTranscript(stdout, stderr);
    } else if (effectiveProvider === "zipformer_ko_local") {
      const bin = status.engines.stt.zipformer_ko_local.binaryPath;
      const m = detectZipformerKoModels(audio, serverCfg);
      const args = [
        `--encoder=${m.encoder}`,
        `--decoder=${m.decoder}`,
        `--joiner=${m.joiner}`,
        `--tokens=${m.tokens}`,
        "--num-threads=4",
        inFile
      ];
      const { stdout, stderr } = await execFileAsync2(bin, args, {
        timeout: 6e4,
        windowsHide: true,
        maxBuffer: 8 * 1024 * 1024,
        env: buildBinaryEnv(bin)
      });
      rawText = parseSherpaOfflineTranscript(stdout, stderr);
    } else if (effectiveProvider === "sensevoice_ko_local") {
      const bin = status.engines.stt.sensevoice_ko_local.binaryPath;
      const m = detectSenseVoiceKoModels(audio, serverCfg);
      if (m.blockedCorrupted) {
        return {
          ok: false,
          provider: "sensevoice_ko_local",
          message: "\uC190\uC0C1\uB41C 2025-09-09 SenseVoice \uBAA8\uB378\uC740 \uD55C\uAD6D\uC5B4 \uC778\uC2DD\uC774 \uAE68\uC9C0\uBBC0\uB85C 2024-07-17 \uCCB4\uD06C\uD3EC\uC778\uD2B8\uB85C \uAD50\uCCB4\uD574 \uC8FC\uC138\uC694."
        };
      }
      const args = [
        `--sense-voice-model=${m.model}`,
        `--tokens=${m.tokens}`,
        "--sense-voice-language=ko",
        "--sense-voice-use-itn=1",
        "--num-threads=4",
        inFile
      ];
      const { stdout, stderr } = await execFileAsync2(bin, args, {
        timeout: 6e4,
        windowsHide: true,
        maxBuffer: 8 * 1024 * 1024,
        env: buildBinaryEnv(bin)
      });
      rawText = parseSherpaOfflineTranscript(stdout, stderr);
    } else if (effectiveProvider === "whisper_local") {
      const bin = status.engines.stt.whisper_local.binaryPath;
      const modelPath = status.engines.stt.whisper_local.modelPath;
      const outPrefix = path12.join(tmpDir, "transcript");
      const args = ["-m", modelPath, "-f", inFile, "-otxt", "-of", outPrefix, "--no-timestamps", "-l", lang];
      if (status.stt.sileroVadPath && existsSync12(status.stt.sileroVadPath)) {
        args.push("--vad", "--vad-model", status.stt.sileroVadPath);
      }
      const { stdout } = await execFileAsync2(bin, args, {
        timeout: 9e4,
        windowsHide: true,
        maxBuffer: 8 * 1024 * 1024,
        env: buildBinaryEnv(bin)
      });
      const txtFile = `${outPrefix}.txt`;
      rawText = existsSync12(txtFile) ? readFileSync6(txtFile, "utf8").trim() : stdout.trim();
    }
    const cleaned = filterKoreanSttHallucinations(rawText);
    return {
      ok: true,
      provider: effectiveProvider,
      text: cleaned
    };
  } catch (err) {
    return {
      ok: true,
      provider: "browser_fallback",
      fallback: "browser",
      message: `\uB85C\uCEEC \uC74C\uC131 \uC778\uC2DD \uC2E4\uD589 \uC2E4\uD328\uB85C \uBE0C\uB77C\uC6B0\uC800 \uD3F4\uBC31\uC744 \uC548\uB0B4\uD569\uB2C8\uB2E4: ${err instanceof Error ? err.message : String(err)}`
    };
  } finally {
    rmSync7(tmpDir, { recursive: true, force: true });
  }
}
var QWEN3_TTS_SAMPLE_RATE = 24e3;
function timeScaleWavPreservingPitch(wavBuffer, speed) {
  if (typeof speed !== "number" || !Number.isFinite(speed) || Math.abs(speed - 1) < 0.02) {
    return wavBuffer;
  }
  const clampedSpeed = Math.max(0.5, Math.min(2, speed));
  const parsed = parseWavBuffer(wavBuffer);
  if (!parsed || parsed.samples.length < 1024 || parsed.sampleRate <= 0) {
    return wavBuffer;
  }
  const sr = parsed.sampleRate;
  const input = parsed.samples;
  const winLen = Math.max(256, Math.round(sr * 0.024));
  const synHop = Math.max(128, Math.floor(winLen / 2));
  const anaHop = Math.max(64, Math.round(synHop * clampedSpeed));
  const searchRadius = Math.max(32, Math.round(sr * 8e-3));
  const hann = new Float32Array(winLen);
  for (let i = 0; i < winLen; i++) {
    hann[i] = 0.5 * (1 - Math.cos(2 * Math.PI * i / (winLen - 1)));
  }
  const outLen = Math.max(winLen, Math.round(input.length / clampedSpeed) + winLen);
  const out = new Float32Array(outLen);
  const norm = new Float32Array(outLen);
  let inPos = 0;
  let outPos = 0;
  let prevEndInPos = 0;
  while (inPos + winLen < input.length && outPos + winLen < outLen) {
    let bestInPos = inPos;
    if (outPos > 0) {
      const targetStart = prevEndInPos;
      const searchStart = Math.max(0, inPos - searchRadius);
      const searchEnd = Math.min(input.length - winLen, inPos + searchRadius);
      let bestCorr = -Infinity;
      const corrLen = Math.min(synHop, winLen);
      if (targetStart + corrLen <= input.length) {
        for (let cand = searchStart; cand <= searchEnd; cand += 4) {
          let corr = 0;
          for (let k = 0; k < corrLen; k += 2) {
            corr += input[cand + k] * input[targetStart + k];
          }
          if (corr > bestCorr) {
            bestCorr = corr;
            bestInPos = cand;
          }
        }
      }
    }
    for (let i = 0; i < winLen; i++) {
      const w = hann[i];
      out[outPos + i] += input[bestInPos + i] * w;
      norm[outPos + i] += w;
    }
    prevEndInPos = bestInPos + synHop;
    inPos += anaHop;
    outPos += synHop;
  }
  const finalLen = Math.max(1, Math.min(outLen, outPos + synHop));
  const trimmed = new Float32Array(finalLen);
  for (let i = 0; i < finalLen; i++) {
    const n = norm[i];
    trimmed[i] = n > 1e-4 ? Math.max(-1, Math.min(1, out[i] / n)) : 0;
  }
  return encodeWav16BitMono(trimmed, sr);
}
function ensure24kMonoWav(wavBuffer) {
  const parsed = parseWavBuffer(wavBuffer);
  if (!parsed || parsed.samples.length === 0) {
    return { wav: wavBuffer, durationSec: 0, sampleRate: QWEN3_TTS_SAMPLE_RATE };
  }
  const samples24k = parsed.sampleRate === QWEN3_TTS_SAMPLE_RATE ? parsed.samples : resampleFloat32(parsed.samples, parsed.sampleRate, QWEN3_TTS_SAMPLE_RATE);
  const wav = parsed.sampleRate === QWEN3_TTS_SAMPLE_RATE ? wavBuffer : encodeWav16BitMono(samples24k, QWEN3_TTS_SAMPLE_RATE);
  const durationSec = Number((samples24k.length / QWEN3_TTS_SAMPLE_RATE).toFixed(2));
  return { wav, durationSec, sampleRate: QWEN3_TTS_SAMPLE_RATE };
}
function buildQwen3TtsBaseSpeechPayload(params) {
  const lang = params.language || "ko";
  const refText = (params.referenceText || "").trim();
  const options = {
    language: lang,
    ...refText ? { reference_text: refText } : { x_vector_only_mode: true }
  };
  return {
    model: "qwen3_tts_base",
    input: params.chunk,
    language: lang,
    response_format: "wav",
    ...params.voiceRefPath ? { voice_ref: params.voiceRefPath } : {},
    ...refText ? { reference_text: refText } : {},
    options
  };
}
function buildQwen3TtsVoiceDesignSpeechPayload(params) {
  const lang = params.language || "ko";
  const instruct = params.description.trim();
  return {
    model: "qwen3_tts_voicedesign",
    input: params.chunk,
    language: lang,
    ...instruct ? { instruct } : {},
    response_format: "wav",
    options: {
      language: lang
    }
  };
}
function buildQwen3TtsCustomVoiceSpeechPayload(params) {
  const lang = params.language || "ko";
  const instruct = (params.instruction || "").trim();
  return {
    model: "qwen3_tts_customvoice",
    input: params.chunk,
    language: lang,
    ...instruct ? { instruct } : {},
    response_format: "wav",
    options: {
      language: lang,
      voice_id: params.speakerApiId
    }
  };
}
function buildQwen3TtsCliArgs(params) {
  const task = params.variant === "base" ? "clon" : params.variant === "voicedesign" ? "vdes" : "tts";
  const args = [
    "--task",
    task,
    "--family",
    "qwen3_tts",
    "--model",
    params.modelPath,
    "--backend",
    params.backend,
    "--text",
    params.chunk,
    "--language",
    params.language || "ko",
    "--out-dir",
    params.outDir
  ];
  if (params.variant === "base") {
    if (params.voiceRefPath && existsSync12(params.voiceRefPath)) {
      args.push("--voice-ref", params.voiceRefPath);
    }
    const refText = (params.referenceText || "").trim();
    if (refText) {
      args.push("--reference-text", refText);
    } else {
      args.push("--request-option", "x_vector_only_mode=true");
    }
  } else if (params.variant === "voicedesign") {
    const instruct = (params.description || "").trim();
    if (instruct) {
      args.push("--instruct", instruct);
    }
  } else if (params.variant === "customvoice") {
    if (params.speakerApiId) {
      args.push("--request-option", `voice_id=${params.speakerApiId}`);
    }
    const instruct = (params.instruction || "").trim();
    if (instruct) {
      args.push("--instruct", instruct);
    }
  }
  return args;
}
async function synthesizeQwen3TtsViaServer(params) {
  const fetchFn = params.fetchImpl ?? fetch;
  let res = await fetchFn(`${params.baseUrl}/v1/audio/speech`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params.payload),
    signal: AbortSignal.timeout(18e4)
  });
  if (res.status === 404) {
    res = await fetchFn(`${params.baseUrl}/synthesize`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params.payload),
      signal: AbortSignal.timeout(18e4)
    });
  }
  if (!res.ok) {
    const errText = await res.text().catch(() => "");
    throw new Error(`Qwen3-TTS \uC11C\uBC84 \uD569\uC131 \uC624\uB958 (${res.status}): ${errText.slice(0, 200)}`);
  }
  const ct = (res.headers.get("content-type") || "").toLowerCase();
  if (ct.includes("application/json")) {
    const j = await res.json();
    const b64 = j.audioBase64 || j.audio || "";
    if (!b64) throw new Error("Qwen3-TTS \uC11C\uBC84\uAC00 \uC624\uB514\uC624 \uB370\uC774\uD130\uB97C \uBC18\uD658\uD558\uC9C0 \uC54A\uC558\uC2B5\uB2C8\uB2E4.");
    return decodeBase64Payload(b64);
  }
  return Buffer.from(await res.arrayBuffer());
}
async function synthesizeQwen3TtsViaCli(params) {
  const outDir = path12.join(params.tmpDir, `qwen3_${params.variant}_${params.chunkIndex}`);
  mkdirSync8(outDir, { recursive: true });
  const args = buildQwen3TtsCliArgs({
    variant: params.variant,
    modelPath: params.modelPath,
    backend: params.backend,
    chunk: params.chunk,
    language: params.language,
    outDir,
    voiceRefPath: params.voiceRefPath,
    referenceText: params.referenceText,
    description: params.description,
    speakerApiId: params.speakerApiId,
    instruction: params.instruction
  });
  await execFileAsync2(params.cliBinaryPath, args, {
    timeout: 18e4,
    windowsHide: true,
    maxBuffer: 8 * 1024 * 1024,
    cwd: path12.dirname(params.cliBinaryPath),
    env: buildBinaryEnv(params.cliBinaryPath)
  });
  const files = readdirSync5(outDir);
  const wavName = files.find((f) => f.toLowerCase().endsWith(".wav"));
  if (!wavName) throw new Error("Qwen3-TTS CLI\uAC00 WAV \uCD9C\uB825 \uD30C\uC77C\uC744 \uC0DD\uC131\uD558\uC9C0 \uC54A\uC558\uC2B5\uB2C8\uB2E4.");
  return readFileSync6(path12.join(outDir, wavName));
}
async function runVoiceDesign(serverCfg, body) {
  const description = (body.description || "").trim();
  const rawText = (body.text || "").trim();
  if (!description) {
    return { ok: false, statusCode: 400, error: "\uBAA9\uC18C\uB9AC \uBB18\uC0AC\uB97C \uC785\uB825\uD574 \uC8FC\uC138\uC694.", message: "\uBAA9\uC18C\uB9AC \uBB18\uC0AC\uB97C \uC785\uB825\uD574 \uC8FC\uC138\uC694." };
  }
  if (!rawText) {
    return { ok: false, statusCode: 400, error: "\uC0DD\uC131\uD560 \uC0D8\uD50C \uB300\uC0AC\uB97C \uC785\uB825\uD574 \uC8FC\uC138\uC694.", message: "\uC0DD\uC131\uD560 \uC0D8\uD50C \uB300\uC0AC\uB97C \uC785\uB825\uD574 \uC8FC\uC138\uC694." };
  }
  const audio = getEffectiveAudioConfig(serverCfg);
  const bins = detectZonosBinaries(audio, serverCfg.runtime_dir);
  const modelInfo = detectQwen3TtsModel(serverCfg, "voicedesign");
  if (!bins.serverPath && !bins.cliPath) {
    return {
      ok: false,
      statusCode: 400,
      error: "\uC74C\uC131 \uD569\uC131 \uC2E4\uD589 \uC5D4\uC9C4\uC774 \uC544\uC9C1 \uC900\uBE44\uB418\uC9C0 \uC54A\uC558\uC2B5\uB2C8\uB2E4. \uBCF4\uC774\uC2A4 \uB514\uC790\uC778 \uBAA8\uB378\uC744 \uBA3C\uC800 \uC124\uCE58\uD574 \uC8FC\uC138\uC694.",
      message: "\uC74C\uC131 \uD569\uC131 \uC2E4\uD589 \uC5D4\uC9C4\uC774 \uC544\uC9C1 \uC900\uBE44\uB418\uC9C0 \uC54A\uC558\uC2B5\uB2C8\uB2E4."
    };
  }
  if (!modelInfo.modelPath) {
    return {
      ok: false,
      statusCode: 400,
      error: "Qwen3-TTS 1.7B \uBCF4\uC774\uC2A4 \uB514\uC790\uC778 \uBAA8\uB378\uC774 \uC124\uCE58\uB418\uC9C0 \uC54A\uC558\uC2B5\uB2C8\uB2E4.",
      message: "Qwen3-TTS 1.7B \uBCF4\uC774\uC2A4 \uB514\uC790\uC778 \uBAA8\uB378\uC774 \uC124\uCE58\uB418\uC9C0 \uC54A\uC558\uC2B5\uB2C8\uB2E4."
    };
  }
  const language = (body.language || "ko").trim().toLowerCase().split(/[-_]/)[0] || "ko";
  const speed = typeof body.speed === "number" && Number.isFinite(body.speed) ? Math.max(0.8, Math.min(1.2, body.speed)) : 1;
  const chunks = prepareKoreanTtsChunks(stripEmotionTags(rawText), {
    readNarration: true,
    preserveExpressiveTags: false,
    maxChunkChars: 180
  });
  if (chunks.length === 0) {
    return { ok: false, statusCode: 400, error: "\uD569\uC131\uD560 \uC0D8\uD50C \uB300\uC0AC\uAC00 \uBE44\uC5B4 \uC788\uC2B5\uB2C8\uB2E4.", message: "\uD569\uC131\uD560 \uC0D8\uD50C \uB300\uC0AC\uAC00 \uBE44\uC5B4 \uC788\uC2B5\uB2C8\uB2E4." };
  }
  const voiceStore = new VoiceBankStore();
  const tmpDir = mkdtempSync2(path12.join(os6.tmpdir(), "rona-qwen3-vdes-"));
  try {
    const chunkWavs = [];
    let usedEngine = "qwen3_voicedesign_cli";
    if (bins.serverPath) {
      try {
        const baseUrl = await ensureAudioCppServerRunning({
          serverBinaryPath: bins.serverPath,
          family: "qwen3_tts",
          modelId: "qwen3_tts_voicedesign",
          task: "vdes",
          modelPath: modelInfo.modelPath,
          backend: audio.zonosBackend,
          port: audio.zonosPort,
          voicesDirPath: voiceStore.dir
        });
        usedEngine = "qwen3_voicedesign_server";
        for (const chunk of chunks) {
          const payload = buildQwen3TtsVoiceDesignSpeechPayload({
            chunk,
            description,
            language
          });
          const wav = await synthesizeQwen3TtsViaServer({ baseUrl, payload });
          chunkWavs.push(compressExcessiveWavSilence(wav));
        }
      } catch (serverErr) {
        if (!bins.cliPath) throw serverErr;
        chunkWavs.length = 0;
        usedEngine = "qwen3_voicedesign_cli";
      }
    }
    if (chunkWavs.length === 0 && bins.cliPath) {
      usedEngine = "qwen3_voicedesign_cli";
      for (let i = 0; i < chunks.length; i++) {
        const wav = await synthesizeQwen3TtsViaCli({
          cliBinaryPath: bins.cliPath,
          variant: "voicedesign",
          modelPath: modelInfo.modelPath,
          backend: audio.zonosBackend,
          chunk: chunks[i],
          language,
          tmpDir,
          chunkIndex: i,
          description
        });
        chunkWavs.push(compressExcessiveWavSilence(wav));
      }
    }
    const merged = compressExcessiveWavSilence(
      chunkWavs.length === 1 ? chunkWavs[0] : mergeWavBuffersWithSilence(chunkWavs, 120, QWEN3_TTS_SAMPLE_RATE)
    );
    const speedAdjusted = timeScaleWavPreservingPitch(merged, speed);
    const normalized = ensure24kMonoWav(speedAdjusted);
    return {
      ok: true,
      audioBase64: normalized.wav.toString("base64"),
      mimeType: "audio/wav",
      durationSec: normalized.durationSec,
      sampleRate: normalized.sampleRate,
      engine: usedEngine
    };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return {
      ok: false,
      statusCode: 500,
      error: `\uBCF4\uC774\uC2A4 \uB514\uC790\uC778 \uC0DD\uC131\uC5D0 \uC2E4\uD328\uD588\uC2B5\uB2C8\uB2E4: ${msg}`,
      message: `\uBCF4\uC774\uC2A4 \uB514\uC790\uC778 \uC0DD\uC131\uC5D0 \uC2E4\uD328\uD588\uC2B5\uB2C8\uB2E4: ${msg}`
    };
  } finally {
    rmSync7(tmpDir, { recursive: true, force: true });
  }
}
async function runCustomVoice(serverCfg, body) {
  const rawSpeaker = (body.speaker || body.customSpeaker || "").trim();
  const speakerInfo = resolveQwen3CustomVoiceSpeaker(rawSpeaker);
  if (!speakerInfo) {
    return {
      ok: false,
      statusCode: 400,
      error: `\uC9C0\uC6D0\uD558\uB294 \uAE30\uBCF8 \uD654\uC790 9\uC885 \uC911 \uD558\uB098\uB97C \uC120\uD0DD\uD574 \uC8FC\uC138\uC694: ${QWEN3_CUSTOM_VOICE_SPEAKERS.map((s) => s.id).join(", ")}`,
      message: "\uC62C\uBC14\uB978 \uAE30\uBCF8 \uD654\uC790\uB97C \uC120\uD0DD\uD574 \uC8FC\uC138\uC694."
    };
  }
  const rawText = (body.text || "").trim();
  if (!rawText) {
    return { ok: false, statusCode: 400, error: "\uD569\uC131\uD560 \uB300\uC0AC\uAC00 \uBE44\uC5B4 \uC788\uC2B5\uB2C8\uB2E4.", message: "\uD569\uC131\uD560 \uB300\uC0AC\uAC00 \uBE44\uC5B4 \uC788\uC2B5\uB2C8\uB2E4." };
  }
  const audio = getEffectiveAudioConfig(serverCfg);
  const bins = detectZonosBinaries(audio, serverCfg.runtime_dir);
  const modelInfo = detectQwen3TtsModel(serverCfg, "customvoice");
  if (!bins.serverPath && !bins.cliPath) {
    return {
      ok: false,
      statusCode: 400,
      error: "\uC74C\uC131 \uD569\uC131 \uC2E4\uD589 \uC5D4\uC9C4\uC774 \uC544\uC9C1 \uC900\uBE44\uB418\uC9C0 \uC54A\uC558\uC2B5\uB2C8\uB2E4. \uCEE4\uC2A4\uD140 \uBCF4\uC774\uC2A4 \uBAA8\uB378\uC744 \uBA3C\uC800 \uC124\uCE58\uD574 \uC8FC\uC138\uC694.",
      message: "\uC74C\uC131 \uD569\uC131 \uC2E4\uD589 \uC5D4\uC9C4\uC774 \uC544\uC9C1 \uC900\uBE44\uB418\uC9C0 \uC54A\uC558\uC2B5\uB2C8\uB2E4."
    };
  }
  if (!modelInfo.modelPath) {
    return {
      ok: false,
      statusCode: 400,
      error: "Qwen3-TTS 1.7B \uCEE4\uC2A4\uD140 \uBCF4\uC774\uC2A4 \uBAA8\uB378\uC774 \uC124\uCE58\uB418\uC9C0 \uC54A\uC558\uC2B5\uB2C8\uB2E4.",
      message: "Qwen3-TTS 1.7B \uCEE4\uC2A4\uD140 \uBCF4\uC774\uC2A4 \uBAA8\uB378\uC774 \uC124\uCE58\uB418\uC9C0 \uC54A\uC558\uC2B5\uB2C8\uB2E4."
    };
  }
  const instruction = (body.instruction || body.customInstruction || "").trim();
  const language = (body.language || "ko").trim().toLowerCase().split(/[-_]/)[0] || "ko";
  const readNarration = typeof body.readNarration === "boolean" ? body.readNarration : audio.readNarration;
  const rawSpeed = typeof body.speed === "number" ? body.speed : body.rate;
  const speed = typeof rawSpeed === "number" && Number.isFinite(rawSpeed) && rawSpeed > 0 ? Math.max(0.5, Math.min(2, rawSpeed)) : 1;
  const chunks = prepareKoreanTtsChunks(stripEmotionTags(rawText), {
    readNarration,
    preserveExpressiveTags: false,
    maxChunkChars: 180
  });
  if (chunks.length === 0) {
    return { ok: false, statusCode: 400, error: "\uBC1C\uD654\uD560 \uB300\uC0AC\uAC00 \uBE44\uC5B4 \uC788\uC2B5\uB2C8\uB2E4.", message: "\uBC1C\uD654\uD560 \uB300\uC0AC\uAC00 \uBE44\uC5B4 \uC788\uC2B5\uB2C8\uB2E4." };
  }
  const voiceStore = new VoiceBankStore();
  const tmpDir = mkdtempSync2(path12.join(os6.tmpdir(), "rona-qwen3-custom-"));
  try {
    const chunkWavs = [];
    let usedEngine = "qwen3_customvoice_cli";
    if (bins.serverPath) {
      try {
        const baseUrl = await ensureAudioCppServerRunning({
          serverBinaryPath: bins.serverPath,
          family: "qwen3_tts",
          modelId: "qwen3_tts_customvoice",
          task: "tts",
          modelPath: modelInfo.modelPath,
          backend: audio.zonosBackend,
          port: audio.zonosPort,
          voicesDirPath: voiceStore.dir
        });
        usedEngine = "qwen3_customvoice_server";
        for (const chunk of chunks) {
          const payload = buildQwen3TtsCustomVoiceSpeechPayload({
            chunk,
            speakerApiId: speakerInfo.apiId,
            instruction,
            language
          });
          const wav = await synthesizeQwen3TtsViaServer({ baseUrl, payload });
          chunkWavs.push(compressExcessiveWavSilence(wav));
        }
      } catch (serverErr) {
        if (!bins.cliPath) throw serverErr;
        chunkWavs.length = 0;
        usedEngine = "qwen3_customvoice_cli";
      }
    }
    if (chunkWavs.length === 0 && bins.cliPath) {
      usedEngine = "qwen3_customvoice_cli";
      for (let i = 0; i < chunks.length; i++) {
        const wav = await synthesizeQwen3TtsViaCli({
          cliBinaryPath: bins.cliPath,
          variant: "customvoice",
          modelPath: modelInfo.modelPath,
          backend: audio.zonosBackend,
          chunk: chunks[i],
          language,
          tmpDir,
          chunkIndex: i,
          speakerApiId: speakerInfo.apiId,
          instruction
        });
        chunkWavs.push(compressExcessiveWavSilence(wav));
      }
    }
    const merged = compressExcessiveWavSilence(
      chunkWavs.length === 1 ? chunkWavs[0] : mergeWavBuffersWithSilence(chunkWavs, 120, QWEN3_TTS_SAMPLE_RATE)
    );
    const speedAdjusted = timeScaleWavPreservingPitch(merged, speed);
    const normalized = ensure24kMonoWav(speedAdjusted);
    return {
      ok: true,
      provider: "qwen3_tts_clone",
      engine: usedEngine,
      speaker: speakerInfo.id,
      audioBase64: normalized.wav.toString("base64"),
      mimeType: "audio/wav",
      durationSec: normalized.durationSec,
      sampleRate: normalized.sampleRate,
      chunksSynthesized: chunks.length
    };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return {
      ok: false,
      statusCode: 500,
      error: `\uCEE4\uC2A4\uD140 \uBCF4\uC774\uC2A4 \uD569\uC131\uC5D0 \uC2E4\uD328\uD588\uC2B5\uB2C8\uB2E4: ${msg}`,
      message: `\uCEE4\uC2A4\uD140 \uBCF4\uC774\uC2A4 \uD569\uC131\uC5D0 \uC2E4\uD328\uD588\uC2B5\uB2C8\uB2E4: ${msg}`
    };
  } finally {
    rmSync7(tmpDir, { recursive: true, force: true });
  }
}
function buildZonosServerSpeechPayload(params) {
  const options = {
    language: params.language || "ko",
    text_normalization: Boolean(params.textNormalization)
  };
  const hasEmbedding = Boolean(params.embeddingPath && existsSync12(params.embeddingPath));
  const hasVoiceRef = !hasEmbedding && Boolean(params.voiceRefPath && existsSync12(params.voiceRefPath));
  const trimmedVoiceId = params.voiceId?.trim() || "";
  const payload = {
    model: "zonos3",
    input: params.chunk,
    text: params.chunk,
    response_format: "wav",
    ...typeof params.speed === "number" ? { speed: params.speed } : {},
    options
  };
  if (hasEmbedding && params.embeddingPath) {
    options.speaker_embedding_file = params.embeddingPath;
  } else if (hasVoiceRef && params.voiceRefPath) {
    payload.voice_ref = params.voiceRefPath;
  } else if (trimmedVoiceId) {
    payload.voice = trimmedVoiceId;
  }
  return payload;
}
async function synthesizeZonosChunkViaServer(params) {
  const payload = buildZonosServerSpeechPayload(params);
  let res = await fetch(`${params.baseUrl}/v1/audio/speech`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal: AbortSignal.timeout(12e4)
  });
  if (res.status === 404) {
    res = await fetch(`${params.baseUrl}/synthesize`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: AbortSignal.timeout(12e4)
    });
  }
  if (!res.ok) {
    const errText = await res.text().catch(() => "");
    throw new Error(`ZONOS3-Mini \uC11C\uBC84 \uD569\uC131 \uC624\uB958 (${res.status}): ${errText.slice(0, 200)}`);
  }
  const ct = (res.headers.get("content-type") || "").toLowerCase();
  if (ct.includes("application/json")) {
    const j = await res.json();
    const b64 = j.audioBase64 || j.audio || "";
    if (!b64) throw new Error("ZONOS3-Mini \uC11C\uBC84\uAC00 \uC624\uB514\uC624 \uB370\uC774\uD130\uB97C \uBC18\uD658\uD558\uC9C0 \uC54A\uC558\uC2B5\uB2C8\uB2E4.");
    return decodeBase64Payload(b64);
  }
  return Buffer.from(await res.arrayBuffer());
}
async function synthesizeZonosChunkViaCli(params) {
  const outDir = path12.join(params.tmpDir, `zonos_chunk_${params.chunkIndex}`);
  mkdirSync8(outDir, { recursive: true });
  const args = [
    "--task",
    "clon",
    "--family",
    "zonos3",
    "--model",
    params.backbonePath,
    "--backend",
    params.backend,
    "--text",
    params.chunk,
    "--request-option",
    `language=${params.language || "ko"}`,
    "--request-option",
    `text_normalization=${params.textNormalization ? "true" : "false"}`,
    "--out-dir",
    outDir
  ];
  if (params.embeddingPath && existsSync12(params.embeddingPath)) {
    args.push("--request-option", `speaker_embedding_file=${params.embeddingPath}`);
  } else if (params.voiceRefPath && existsSync12(params.voiceRefPath)) {
    args.push("--voice-ref", params.voiceRefPath);
  }
  await execFileAsync2(params.cliBinaryPath, args, {
    timeout: 12e4,
    windowsHide: true,
    maxBuffer: 8 * 1024 * 1024,
    cwd: path12.dirname(params.cliBinaryPath),
    env: buildBinaryEnv(params.cliBinaryPath)
  });
  const files = readdirSync5(outDir);
  const wavName = files.find((f) => f.toLowerCase().endsWith(".wav"));
  if (!wavName) throw new Error("ZONOS3-Mini CLI\uAC00 WAV \uCD9C\uB825 \uD30C\uC77C\uC744 \uC0DD\uC131\uD558\uC9C0 \uC54A\uC558\uC2B5\uB2C8\uB2E4.");
  return readFileSync6(path12.join(outDir, wavName));
}
async function synthesizeExternalCloneApi(params) {
  let payload;
  if (params.format === "gpt_sovits_v2") {
    payload = {
      text: params.text,
      text_lang: params.language || "ko",
      ...params.referenceAudioPath ? { ref_audio_path: params.referenceAudioPath } : {},
      ...params.referenceAudioBase64 ? { ref_audio_base64: params.referenceAudioBase64 } : {},
      prompt_text: params.promptText || "",
      prompt_lang: params.language || "ko",
      speed_factor: typeof params.rate === "number" && params.rate > 0 ? params.rate : 1
    };
  } else if (params.format === "cosyvoice") {
    payload = {
      text: params.text,
      language: params.language || "ko",
      voice: params.voice || "default",
      ...params.promptText ? { prompt_text: params.promptText } : {},
      ...params.referenceAudioBase64 ? { prompt_audio_base64: params.referenceAudioBase64 } : {},
      speed: typeof params.rate === "number" && params.rate > 0 ? params.rate : 1
    };
  } else {
    payload = {
      model: "tts-1",
      input: params.text,
      voice: params.voice || "alloy",
      language: params.language || "ko",
      ...params.referenceAudioBase64 ? { reference_audio: params.referenceAudioBase64 } : {},
      ...params.promptText ? { reference_text: params.promptText } : {},
      speed: typeof params.rate === "number" && params.rate > 0 ? params.rate : 1
    };
  }
  const res = await fetch(params.url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal: AbortSignal.timeout(12e4)
  });
  if (!res.ok) {
    const errBody = await res.text().catch(() => "");
    throw new Error(`\uC678\uBD80 \uBCF4\uC774\uC2A4 \uD074\uB85C\uB2DD \uC11C\uBC84 \uC751\uB2F5 \uC624\uB958 (${res.status}): ${errBody.slice(0, 200)}`);
  }
  const ct = (res.headers.get("content-type") || "audio/wav").toLowerCase();
  if (ct.includes("application/json")) {
    const j = await res.json();
    const b64 = j.audioBase64 || j.audio || "";
    if (!b64) throw new Error("\uC678\uBD80 \uBCF4\uC774\uC2A4 \uD074\uB85C\uB2DD \uC11C\uBC84\uAC00 \uC624\uB514\uC624 \uB370\uC774\uD130\uB97C \uBC18\uD658\uD558\uC9C0 \uC54A\uC558\uC2B5\uB2C8\uB2E4.");
    return { audioBase64: b64, mimeType: j.mimeType || "audio/wav" };
  }
  const buf = Buffer.from(await res.arrayBuffer());
  return {
    audioBase64: buf.toString("base64"),
    mimeType: ct.split(";")[0] || "audio/wav"
  };
}
async function runLocalTts(serverCfg, body) {
  const rawText = (body.text || "").trim();
  if (!rawText) {
    return {
      ok: false,
      provider: "browser_fallback",
      message: "\uD569\uC131\uD560 \uD14D\uC2A4\uD2B8\uAC00 \uBE44\uC5B4 \uC788\uC2B5\uB2C8\uB2E4."
    };
  }
  const audio = getEffectiveAudioConfig(serverCfg);
  const status = getAudioStatus(serverCfg);
  const readNarration = typeof body.readNarration === "boolean" ? body.readNarration : audio.readNarration;
  const language = (body.language || "ko").trim().toLowerCase().split(/[-_]/)[0] || "ko";
  const customSpeakerRaw = (body.customSpeaker || "").trim();
  if (customSpeakerRaw) {
    const customOut = await runCustomVoice(serverCfg, {
      speaker: customSpeakerRaw,
      instruction: body.customInstruction,
      text: rawText,
      speed: body.speed ?? body.rate,
      language,
      readNarration
    });
    if (customOut.ok) {
      return {
        ok: true,
        provider: "qwen3_tts_clone",
        engine: customOut.engine,
        audioBase64: customOut.audioBase64,
        mimeType: customOut.mimeType,
        chunksSynthesized: customOut.chunksSynthesized
      };
    }
    return {
      ok: false,
      statusCode: customOut.statusCode ?? 400,
      provider: "qwen3_tts_clone",
      message: customOut.message || customOut.error
    };
  }
  const requestedVoiceId = (body.voiceId || "").trim();
  const voiceStore = new VoiceBankStore();
  const voiceEntry = requestedVoiceId ? voiceStore.get(requestedVoiceId) : null;
  const hasInlineRef = Boolean(body.referenceAudioBase64 && body.referenceAudioBase64.trim());
  if (requestedVoiceId && !voiceEntry && !hasInlineRef) {
    return {
      ok: false,
      statusCode: 404,
      provider: body.provider || "qwen3_tts_clone",
      message: "\uC120\uD0DD\uD55C \uC74C\uC131 \uB808\uD37C\uB7F0\uC2A4\uB97C PC \uC11C\uBC84\uC5D0\uC11C \uCC3E\uC744 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4."
    };
  }
  const hasVoiceRef = Boolean(voiceEntry || hasInlineRef);
  const normalizedReqProvider = body.provider === "zonos3_clone" || body.provider === "supertonic3_ko" ? status.engines.tts[body.provider]?.available ? body.provider : "qwen3_tts_clone" : body.provider;
  let effectiveProvider = "browser_fallback";
  if (normalizedReqProvider && normalizedReqProvider !== "browser_fallback" && status.engines.tts[normalizedReqProvider]?.available) {
    effectiveProvider = normalizedReqProvider;
  } else if (hasVoiceRef && status.engines.tts.qwen3_tts_clone.available) {
    effectiveProvider = "qwen3_tts_clone";
  } else if (hasVoiceRef && status.engines.tts.zonos3_clone.available) {
    effectiveProvider = "zonos3_clone";
  } else if (hasVoiceRef && status.engines.tts.external_clone_api.available) {
    effectiveProvider = "external_clone_api";
  } else if (!hasVoiceRef && status.engines.tts.supertonic3_ko.available && (!body.provider || body.provider === "supertonic3_ko")) {
    effectiveProvider = "supertonic3_ko";
  } else if (status.tts.available) {
    effectiveProvider = status.tts.provider;
  }
  if (effectiveProvider === "browser_fallback") {
    return {
      ok: true,
      provider: "browser_fallback",
      engine: "browser_fallback",
      fallback: "browser",
      message: status.tts.message
    };
  }
  const preserveExpressiveTags = effectiveProvider === "supertonic3_ko";
  const cleanedRawText = stripEmotionTags(rawText);
  const requestedRate = typeof body.speed === "number" && body.speed > 0 ? body.speed : typeof body.rate === "number" && body.rate > 0 ? body.rate : 1;
  const prosodyMod = resolvePcEmotionSpeed(body.emotion, body.emotionIntensity, requestedRate);
  const effectiveSpeed = body.emotion ? prosodyMod.effectiveRate : typeof body.speed === "number" && body.speed > 0 ? body.speed : typeof body.rate === "number" && body.rate > 0 ? body.rate : void 0;
  const chunks = [];
  const chunkGapsMs = [];
  const maxSingleChunkChars = effectiveProvider === "qwen3_tts_clone" || effectiveProvider === "zonos3_clone" ? 160 : 200;
  if (body.prosodyPause !== false) {
    const prosodySegments = splitPcTextWithProsodyPauses(cleanedRawText, prosodyMod.pauseScale, {
      maxChunkChars: maxSingleChunkChars,
      splitOnEllipsis: false,
      normalizeEllipsis: true
    });
    for (const seg of prosodySegments) {
      const subChunks = prepareKoreanTtsChunks(seg.text, {
        readNarration,
        preserveExpressiveTags,
        maxChunkChars: maxSingleChunkChars
      });
      for (let idx = 0; idx < subChunks.length; idx++) {
        chunks.push(subChunks[idx]);
        const isLastOfSeg = idx === subChunks.length - 1;
        chunkGapsMs.push(isLastOfSeg && seg.pauseAfterMs > 0 ? seg.pauseAfterMs : 120);
      }
    }
  }
  if (chunks.length === 0) {
    const fallbackChunks = prepareKoreanTtsChunks(cleanedRawText, {
      readNarration,
      preserveExpressiveTags,
      maxChunkChars: maxSingleChunkChars
    });
    for (const c of fallbackChunks) {
      chunks.push(c);
      chunkGapsMs.push(120);
    }
  }
  if (chunks.length === 0) {
    return {
      ok: false,
      provider: effectiveProvider,
      message: "\uC9C0\uBB38 \uBC0F \uD2B9\uC218 \uD0DC\uADF8\uB97C \uC81C\uC678\uD55C \uBC1C\uD654 \uD14D\uC2A4\uD2B8\uAC00 \uBE44\uC5B4 \uC788\uC2B5\uB2C8\uB2E4."
    };
  }
  const tmpDir = mkdtempSync2(path12.join(os6.tmpdir(), "rona-tts-"));
  try {
    if (effectiveProvider === "qwen3_tts_clone") {
      const bins = detectZonosBinaries(audio, serverCfg.runtime_dir);
      const qwenBase = detectQwen3TtsModel(serverCfg, "base");
      if (!qwenBase.modelPath) {
        return {
          ok: false,
          statusCode: 400,
          provider: "qwen3_tts_clone",
          message: "Qwen3-TTS 1.7B \uBCF4\uC774\uC2A4 \uD074\uB85C\uB2DD \uBAA8\uB378\uC774 \uC124\uCE58\uB418\uC9C0 \uC54A\uC558\uC2B5\uB2C8\uB2E4."
        };
      }
      let refWavPath = voiceEntry ? voiceStore.wavPath(voiceEntry.id) : "";
      if (refWavPath && !existsSync12(refWavPath)) {
        refWavPath = "";
      }
      if (!refWavPath && hasInlineRef && body.referenceAudioBase64) {
        const refBuf = decodeBase64Payload(body.referenceAudioBase64);
        const conditioned = await conditionReferenceAudioToWav({
          buffer: refBuf,
          runtimeDir: serverCfg.runtime_dir
        });
        refWavPath = path12.join(tmpDir, "inline_ref.wav");
        writeFileSync6(refWavPath, conditioned.wav44k);
      }
      if (!refWavPath) {
        return {
          ok: false,
          statusCode: 404,
          provider: "qwen3_tts_clone",
          message: "\uC120\uD0DD\uD55C \uC74C\uC131 \uB808\uD37C\uB7F0\uC2A4\uB97C PC \uC11C\uBC84\uC5D0\uC11C \uCC3E\uC744 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4."
        };
      }
      const referenceText = (body.promptText || voiceEntry?.promptText || "").trim();
      const chunkWavs = [];
      let usedEngine = "qwen3_tts_cli";
      if (bins.serverPath) {
        try {
          const baseUrl = await ensureAudioCppServerRunning({
            serverBinaryPath: bins.serverPath,
            family: "qwen3_tts",
            modelId: "qwen3_tts_base",
            task: "clon",
            modelPath: qwenBase.modelPath,
            backend: audio.zonosBackend,
            port: audio.zonosPort,
            voicesDirPath: voiceStore.dir
          });
          usedEngine = "qwen3_tts_server";
          for (const chunk of chunks) {
            const payload = buildQwen3TtsBaseSpeechPayload({
              chunk,
              voiceRefPath: refWavPath,
              referenceText,
              language
            });
            const wav = await synthesizeQwen3TtsViaServer({ baseUrl, payload });
            chunkWavs.push(compressExcessiveWavSilence(wav));
          }
        } catch (serverErr) {
          const reason = serverErr instanceof Error ? serverErr.message : String(serverErr);
          if (!bins.cliPath) {
            console.warn(`[audioRuntime] Qwen3-TTS \uC11C\uBC84 \uD569\uC131 \uC2E4\uD328 (CLI \uD3F4\uBC31 \uC5C6\uC74C): ${reason}`);
            throw serverErr;
          }
          console.warn(`[audioRuntime] Qwen3-TTS \uC11C\uBC84 \uD569\uC131 \uC2E4\uD328, audiocpp_cli\uB85C \uD3F4\uBC31\uD569\uB2C8\uB2E4: ${reason}`);
          chunkWavs.length = 0;
          usedEngine = "qwen3_tts_cli";
        }
      }
      if (chunkWavs.length === 0 && bins.cliPath) {
        usedEngine = "qwen3_tts_cli";
        for (let i = 0; i < chunks.length; i++) {
          const wav = await synthesizeQwen3TtsViaCli({
            cliBinaryPath: bins.cliPath,
            variant: "base",
            modelPath: qwenBase.modelPath,
            backend: audio.zonosBackend,
            chunk: chunks[i],
            language,
            tmpDir,
            chunkIndex: i,
            voiceRefPath: refWavPath,
            referenceText
          });
          chunkWavs.push(compressExcessiveWavSilence(wav));
        }
      }
      const rawMerged = chunkWavs.length === 1 ? chunkWavs[0] : mergeWavBuffersWithVariableSilence(chunkWavs, chunkGapsMs, QWEN3_TTS_SAMPLE_RATE);
      const compressed = compressExcessiveWavSilence(rawMerged);
      const speedAdjusted = timeScaleWavPreservingPitch(compressed, effectiveSpeed);
      const normalized = ensure24kMonoWav(speedAdjusted);
      return {
        ok: true,
        provider: "qwen3_tts_clone",
        engine: usedEngine,
        audioBase64: normalized.wav.toString("base64"),
        mimeType: "audio/wav",
        chunksSynthesized: chunks.length
      };
    }
    if (effectiveProvider === "zonos3_clone") {
      const zonosBins = detectZonosBinaries(audio, serverCfg.runtime_dir);
      const zonosModels = detectZonosModels(audio, serverCfg);
      let refWavPath = voiceEntry ? voiceStore.wavPath(voiceEntry.id) : "";
      let embPath = voiceEntry && voiceEntry.hasEmbedding ? voiceStore.embeddingPath(voiceEntry.id) : "";
      if (refWavPath && !existsSync12(refWavPath)) {
        refWavPath = "";
      }
      if (embPath && !existsSync12(embPath)) {
        embPath = "";
      }
      if (!refWavPath && hasInlineRef && body.referenceAudioBase64) {
        const refBuf = decodeBase64Payload(body.referenceAudioBase64);
        const conditioned = await conditionReferenceAudioToWav({
          buffer: refBuf,
          runtimeDir: serverCfg.runtime_dir
        });
        refWavPath = path12.join(tmpDir, "inline_ref.wav");
        writeFileSync6(refWavPath, conditioned.wav44k);
      }
      if (requestedVoiceId && !refWavPath && !embPath) {
        return {
          ok: false,
          statusCode: 404,
          provider: "zonos3_clone",
          message: "\uC120\uD0DD\uD55C \uC74C\uC131 \uB808\uD37C\uB7F0\uC2A4\uB97C PC \uC11C\uBC84\uC5D0\uC11C \uCC3E\uC744 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4."
        };
      }
      const chunkWavs = [];
      let usedEngine = "zonos3_cli";
      if (zonosBins.serverPath) {
        try {
          const baseUrl = await ensureZonosServerRunning({
            serverBinaryPath: zonosBins.serverPath,
            backbonePath: zonosModels.backbonePath,
            backend: audio.zonosBackend,
            port: audio.zonosPort,
            voicesDirPath: voiceStore.dir
          });
          usedEngine = "zonos3_server";
          for (const chunk of chunks) {
            const wav = await synthesizeZonosChunkViaServer({
              baseUrl,
              chunk,
              voiceId: voiceEntry?.id,
              voiceRefPath: refWavPath || void 0,
              embeddingPath: embPath || void 0,
              language,
              textNormalization: audio.koreanTextNormalize !== false,
              speed: effectiveSpeed
            });
            chunkWavs.push(compressExcessiveWavSilence(wav));
          }
        } catch (serverErr) {
          const reason = serverErr instanceof Error ? serverErr.message : String(serverErr);
          if (!zonosBins.cliPath) {
            console.warn(`[audioRuntime] ZONOS3-Mini \uC11C\uBC84 \uD569\uC131 \uC2E4\uD328 (CLI \uD3F4\uBC31 \uC5C6\uC74C): ${reason}`);
            throw serverErr;
          }
          console.warn(`[audioRuntime] ZONOS3-Mini \uC11C\uBC84 \uD569\uC131 \uC2E4\uD328, zonos3_cli\uB85C \uD3F4\uBC31\uD569\uB2C8\uB2E4: ${reason}`);
          chunkWavs.length = 0;
          usedEngine = "zonos3_cli";
        }
      }
      if (chunkWavs.length === 0 && zonosBins.cliPath) {
        usedEngine = "zonos3_cli";
        for (let i = 0; i < chunks.length; i++) {
          const wav = await synthesizeZonosChunkViaCli({
            cliBinaryPath: zonosBins.cliPath,
            backbonePath: zonosModels.backbonePath,
            backend: audio.zonosBackend,
            chunk: chunks[i],
            voiceRefPath: refWavPath || void 0,
            embeddingPath: embPath || void 0,
            language,
            textNormalization: audio.koreanTextNormalize !== false,
            tmpDir,
            chunkIndex: i
          });
          chunkWavs.push(compressExcessiveWavSilence(wav));
        }
      }
      const rawMerged = chunkWavs.length === 1 ? chunkWavs[0] : mergeWavBuffersWithVariableSilence(chunkWavs, chunkGapsMs, 44100);
      const merged = compressExcessiveWavSilence(rawMerged);
      return {
        ok: true,
        provider: "zonos3_clone",
        engine: usedEngine,
        audioBase64: merged.toString("base64"),
        mimeType: "audio/wav",
        chunksSynthesized: chunks.length
      };
    }
    if (effectiveProvider === "supertonic3_ko") {
      const bin = status.engines.tts.supertonic3_ko.binaryPath;
      const m = detectSupertonicModels(audio, serverCfg);
      const sid = Math.max(
        0,
        Math.min(9, Math.round(typeof body.speakerId === "number" ? body.speakerId : audio.supertonicSpeakerId))
      );
      const steps = Math.max(
        4,
        Math.min(12, Math.round(typeof body.steps === "number" ? body.steps : audio.supertonicSteps))
      );
      const speed = typeof effectiveSpeed === "number" && Number.isFinite(effectiveSpeed) && effectiveSpeed >= 0.5 && effectiveSpeed <= 2 ? effectiveSpeed : 1;
      const chunkWavs = [];
      for (let i = 0; i < chunks.length; i++) {
        const outWav2 = path12.join(tmpDir, `supertonic_${i}.wav`);
        const args = [
          `--supertonic-duration-predictor=${m.durationPredictor}`,
          `--supertonic-text-encoder=${m.textEncoder}`,
          `--supertonic-vector-estimator=${m.vectorEstimator}`,
          `--supertonic-vocoder=${m.vocoder}`,
          `--supertonic-tts-json=${m.ttsJson}`,
          `--supertonic-unicode-indexer=${m.unicodeIndexer}`,
          `--supertonic-voice-style=${m.voiceStyle}`,
          `--lang=${language}`,
          `--sid=${sid}`,
          `--num-steps=${steps}`,
          `--speed=${speed}`,
          `--output-filename=${outWav2}`,
          "--",
          chunks[i]
        ];
        await execFileAsync2(bin, args, {
          timeout: 6e4,
          windowsHide: true,
          maxBuffer: 8 * 1024 * 1024,
          env: buildBinaryEnv(bin)
        });
        if (!existsSync12(outWav2)) {
          throw new Error("Supertonic-3 \uC74C\uC131 \uD30C\uC77C\uC774 \uC0DD\uC131\uB418\uC9C0 \uC54A\uC558\uC2B5\uB2C8\uB2E4.");
        }
        chunkWavs.push(compressExcessiveWavSilence(readFileSync6(outWav2)));
      }
      const rawMerged = chunkWavs.length === 1 ? chunkWavs[0] : mergeWavBuffersWithVariableSilence(chunkWavs, chunkGapsMs);
      const merged = compressExcessiveWavSilence(rawMerged);
      return {
        ok: true,
        provider: "supertonic3_ko",
        engine: "supertonic3_ko",
        audioBase64: merged.toString("base64"),
        mimeType: "audio/wav",
        chunksSynthesized: chunks.length
      };
    }
    if (effectiveProvider === "external_clone_api") {
      let refB64 = body.referenceAudioBase64;
      let refPath;
      let promptText = body.promptText;
      if (voiceEntry) {
        refPath = voiceStore.wavPath(voiceEntry.id);
        const buf = voiceStore.readAudioBuffer(voiceEntry.id);
        if (buf && !refB64) refB64 = buf.toString("base64");
        if (!promptText) promptText = voiceEntry.promptText;
      }
      const joinedText = chunks.join(" ");
      const extOut = await synthesizeExternalCloneApi({
        url: audio.externalCloneApiUrl,
        format: audio.externalCloneApiFormat,
        text: joinedText,
        voice: body.voice || voiceEntry?.name || audio.ttsVoice,
        referenceAudioBase64: refB64,
        referenceAudioPath: refPath,
        promptText,
        language,
        rate: body.rate
      });
      return {
        ok: true,
        provider: "external_clone_api",
        engine: "external_clone_api",
        audioBase64: extOut.audioBase64,
        mimeType: extOut.mimeType,
        chunksSynthesized: chunks.length
      };
    }
    const text = chunks.join(" ");
    const outWav = path12.join(tmpDir, "speech.wav");
    const legacyBin = status.engines.tts.local_tts.binaryPath;
    if (legacyBin) {
      const args = ["--output_file", outWav];
      const requestedModel = (body.voice || audio.ttsVoice || "").trim();
      if (requestedModel) {
        if (requestedModel.includes("\0") || requestedModel.startsWith("-")) {
          throw new Error("\uD5C8\uC6A9\uB418\uC9C0 \uC54A\uC740 \uB85C\uCEEC TTS \uBAA8\uB378 \uACBD\uB85C\uC785\uB2C8\uB2E4.");
        }
        const resolvedModel = path12.resolve(requestedModel);
        const allowedRoots = [
          path12.resolve(serverCfg.runtime_dir),
          path12.resolve(voicesDir()),
          path12.resolve(path12.dirname(legacyBin))
        ].map((r) => IS_WIN2 ? r.toLowerCase() : r);
        const normModel = IS_WIN2 ? resolvedModel.toLowerCase() : resolvedModel;
        const isAllowedPath = allowedRoots.some((r) => normModel === r || normModel.startsWith(r + path12.sep));
        const isSafeSimpleName = /^[A-Za-z0-9._-]+$/.test(requestedModel) && !requestedModel.includes("..");
        if (!isSafeSimpleName && (!isAllowedPath || !/\.(onnx|json)$/i.test(resolvedModel))) {
          throw new Error("\uD5C8\uC6A9\uB41C \uBAA8\uB378 \uD3F4\uB354 \uC678\uBD80\uC758 \uB85C\uCEEC TTS \uBAA8\uB378 \uACBD\uB85C\uB294 \uC0AC\uC6A9\uD560 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4.");
        }
        args.push("--model", isSafeSimpleName ? requestedModel : resolvedModel);
      }
      await new Promise((resolve, reject) => {
        const child = execFile5(
          legacyBin,
          args,
          { timeout: 3e4, windowsHide: true },
          (err) => err ? reject(err) : resolve()
        );
        child.stdin?.end(text, "utf8");
      });
      if (existsSync12(outWav)) {
        return {
          ok: true,
          provider: "local_tts",
          engine: "binary",
          audioBase64: readFileSync6(outWav).toString("base64"),
          mimeType: "audio/wav",
          chunksSynthesized: chunks.length
        };
      }
    } else if (IS_WIN2) {
      const voice = (body.voice || audio.ttsVoice || "").trim();
      const rate = typeof body.rate === "number" && Number.isFinite(body.rate) ? Math.max(-10, Math.min(10, Math.round(body.rate))) : 0;
      const textFile = path12.join(tmpDir, "input.txt");
      writeFileSync6(textFile, text, "utf8");
      const psScript = [
        "Add-Type -AssemblyName System.Speech;",
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;",
        voice ? "try { $s.SelectVoice($env:RONA_TTS_VOICE) } catch {};" : "",
        `$s.Rate = ${rate};`,
        "$s.SetOutputToWaveFile($env:RONA_TTS_OUT);",
        "$txt = Get-Content -LiteralPath $env:RONA_TTS_IN -Raw -Encoding UTF8;",
        "$s.Speak($txt);",
        "$s.Dispose();"
      ].filter(Boolean).join(" ");
      await execFileAsync2("powershell.exe", ["-NoProfile", "-NonInteractive", "-Command", psScript], {
        timeout: 25e3,
        windowsHide: true,
        env: {
          ...process.env,
          RONA_TTS_IN: textFile,
          RONA_TTS_OUT: outWav,
          ...voice ? { RONA_TTS_VOICE: voice } : {}
        }
      });
      if (existsSync12(outWav)) {
        return {
          ok: true,
          provider: "local_tts",
          engine: "windows_sapi",
          audioBase64: readFileSync6(outWav).toString("base64"),
          mimeType: "audio/wav",
          chunksSynthesized: chunks.length
        };
      }
    }
    return {
      ok: true,
      provider: "browser_fallback",
      engine: "browser_fallback",
      fallback: "browser",
      message: "\uB85C\uCEEC \uC74C\uC131 \uCD9C\uB825 \uD30C\uC77C\uC774 \uC0DD\uC131\uB418\uC9C0 \uC54A\uC544 \uBE0C\uB77C\uC6B0\uC800 \uD3F4\uBC31\uC744 \uC548\uB0B4\uD569\uB2C8\uB2E4."
    };
  } catch (err) {
    return {
      ok: true,
      provider: "browser_fallback",
      engine: "browser_fallback",
      fallback: "browser",
      message: `\uB85C\uCEEC TTS \uC2E4\uD589 \uC2E4\uD328\uB85C \uBE0C\uB77C\uC6B0\uC800 \uD3F4\uBC31\uC744 \uC548\uB0B4\uD569\uB2C8\uB2E4: ${err instanceof Error ? err.message : String(err)}`
    };
  } finally {
    rmSync7(tmpDir, { recursive: true, force: true });
  }
}
async function importVoiceIntoBank(serverCfg, params) {
  const audioCfg = getEffectiveAudioConfig(serverCfg);
  const store = new VoiceBankStore();
  const audioBuffer = decodeBase64Payload(params.audioBase64);
  const zonosBins = detectZonosBinaries(audioCfg, serverCfg.runtime_dir);
  const zonosModels = detectZonosModels(audioCfg, serverCfg);
  const status = getAudioStatus(serverCfg);
  return store.importVoice({
    id: params.id,
    name: params.name,
    audioBuffer,
    mimeType: params.mimeType,
    fileName: params.fileName,
    pcmSampleRate: params.pcmSampleRate,
    trimStartSec: params.trimStartSec,
    trimEndSec: params.trimEndSec,
    characterId: params.characterId,
    source: params.source ?? "upload",
    elevenLabsVoiceId: params.elevenLabsVoiceId,
    elevenLabsHistoryItemId: params.elevenLabsHistoryItemId,
    promptText: params.promptText,
    language: params.language || "ko",
    runtimeDir: serverCfg.runtime_dir,
    autoTranscribe: status.stt.available ? async (wav16k) => {
      const stt = await runLocalStt(serverCfg, {
        audioBase64: wav16k.toString("base64"),
        mimeType: "audio/wav",
        language: params.language || "ko"
      });
      return stt.ok && stt.text ? stt.text : null;
    } : void 0,
    cacheSpeakerEmbedding: zonosBins.cliPath && zonosModels.backbonePath && zonosModels.spkEncoderPath ? async (wavPath, targetEmbPath) => extractZonosSpeakerEmbeddingWithCli({
      cliBinaryPath: zonosBins.cliPath,
      backboneModelPath: zonosModels.backbonePath,
      wavPath,
      targetEmbeddingPath: targetEmbPath,
      backend: "cpu"
    }) : void 0
  });
}
async function pullElevenLabsToVoiceBank(serverCfg, params, fetchFn = fetch) {
  const apiKey = (params.apiKey || "").trim();
  const historyItemId = (params.historyItemId || "").trim();
  const voiceId = (params.voiceId || "").trim();
  if (!apiKey) {
    throw new Error("ElevenLabs API \uD0A4\uB97C \uC785\uB825\uD574 \uC8FC\uC138\uC694.");
  }
  if (!historyItemId && !voiceId) {
    throw new Error("\uAC00\uC838\uC62C ElevenLabs History Item ID \uB610\uB294 Voice ID\uB97C \uC785\uB825\uD574 \uC8FC\uC138\uC694.");
  }
  let audioBuffer;
  let mimeType = "audio/mpeg";
  let fileName = "elevenlabs.mp3";
  let promptText = "";
  let resolvedName = (params.name || "").trim();
  let resolvedVoiceId = voiceId;
  if (historyItemId) {
    const safeId = encodeURIComponent(historyItemId);
    const metaRes = await fetchFn(`https://api.elevenlabs.io/v1/history/${safeId}`, {
      method: "GET",
      headers: { "xi-api-key": apiKey, Accept: "application/json" },
      signal: AbortSignal.timeout(3e4)
    });
    if (!metaRes.ok) {
      throw new Error(`ElevenLabs \uAE30\uB85D \uC870\uD68C \uC2E4\uD328 (${metaRes.status})`);
    }
    const meta = await metaRes.json();
    promptText = typeof meta.text === "string" ? meta.text.trim() : "";
    if (!resolvedName) resolvedName = (meta.voice_name || `ElevenLabs ${historyItemId.slice(0, 8)}`).trim();
    if (!resolvedVoiceId && typeof meta.voice_id === "string") resolvedVoiceId = meta.voice_id;
    const audioRes = await fetchFn(`https://api.elevenlabs.io/v1/history/${safeId}/audio`, {
      method: "GET",
      headers: { "xi-api-key": apiKey },
      signal: AbortSignal.timeout(6e4)
    });
    if (!audioRes.ok) {
      throw new Error(`ElevenLabs \uAE30\uB85D \uC624\uB514\uC624 \uB0B4\uB824\uBC1B\uAE30 \uC2E4\uD328 (${audioRes.status})`);
    }
    mimeType = (audioRes.headers.get("content-type") || "audio/mpeg").split(";")[0].trim();
    fileName = mimeType.includes("wav") ? `${historyItemId}.wav` : `${historyItemId}.mp3`;
    audioBuffer = Buffer.from(await audioRes.arrayBuffer());
  } else {
    const safeId = encodeURIComponent(voiceId);
    const voiceRes = await fetchFn(`https://api.elevenlabs.io/v1/voices/${safeId}`, {
      method: "GET",
      headers: { "xi-api-key": apiKey, Accept: "application/json" },
      signal: AbortSignal.timeout(3e4)
    });
    if (!voiceRes.ok) {
      throw new Error(`ElevenLabs \uBCF4\uC774\uC2A4 \uC870\uD68C \uC2E4\uD328 (${voiceRes.status})`);
    }
    const meta = await voiceRes.json();
    if (!resolvedName) resolvedName = (meta.name || `ElevenLabs ${voiceId.slice(0, 8)}`).trim();
    let audioUrl = typeof meta.preview_url === "string" ? meta.preview_url.trim() : "";
    const sampleId = meta.samples?.[0]?.sample_id;
    let needsAuthHeader = false;
    if (!audioUrl && sampleId) {
      audioUrl = `https://api.elevenlabs.io/v1/voices/${safeId}/samples/${encodeURIComponent(sampleId)}/audio`;
      needsAuthHeader = true;
    }
    if (!audioUrl) {
      throw new Error("\uD574\uB2F9 ElevenLabs \uBCF4\uC774\uC2A4\uC5D0 \uBBF8\uB9AC\uB4E3\uAE30 \uB610\uB294 \uC0D8\uD50C \uC624\uB514\uC624\uAC00 \uC5C6\uC2B5\uB2C8\uB2E4.");
    }
    const audioRes = await fetchFn(audioUrl, {
      method: "GET",
      headers: needsAuthHeader ? { "xi-api-key": apiKey } : {},
      signal: AbortSignal.timeout(6e4)
    });
    if (!audioRes.ok) {
      throw new Error(`ElevenLabs \uBCF4\uC774\uC2A4 \uC624\uB514\uC624 \uB0B4\uB824\uBC1B\uAE30 \uC2E4\uD328 (${audioRes.status})`);
    }
    mimeType = (audioRes.headers.get("content-type") || "audio/mpeg").split(";")[0].trim();
    fileName = mimeType.includes("wav") ? `${voiceId}.wav` : `${voiceId}.mp3`;
    audioBuffer = Buffer.from(await audioRes.arrayBuffer());
  }
  return importVoiceIntoBank(serverCfg, {
    name: resolvedName || "ElevenLabs \uBCF4\uC774\uC2A4",
    audioBase64: audioBuffer.toString("base64"),
    mimeType,
    fileName,
    trimStartSec: params.trimStartSec,
    trimEndSec: params.trimEndSec,
    characterId: params.characterId,
    source: "elevenlabs_pull",
    elevenLabsVoiceId: resolvedVoiceId || void 0,
    elevenLabsHistoryItemId: historyItemId || void 0,
    promptText,
    language: params.language || "ko"
  });
}

// src/flagGuard.ts
import { execFile as execFile6 } from "node:child_process";
import { existsSync as existsSync13, statSync as statSync10 } from "node:fs";
import path13 from "node:path";
var V_CACHE_FA_FREE = /* @__PURE__ */ new Set(["f16", "f32", "bf16"]);
function applyLlmSafetyGuards(input) {
  const preset = { ...input };
  const warnings = [];
  if (!V_CACHE_FA_FREE.has(preset.cache_type_v) && preset.flash_attn === "off") {
    preset.flash_attn = "on";
    warnings.push("V \uCE90\uC2DC \uC591\uC790\uD654\uB294 Flash Attention\uC774 \uD544\uC694\uD574 Flash Attention\uC744 \uC790\uB3D9\uC73C\uB85C \uCF30\uC2B5\uB2C8\uB2E4.");
  }
  const mtpOn = preset.speculative_mode === "draft-mtp" || preset.specMtpEnabled === true;
  if (mtpOn) {
    preset.speculative_mode = "draft-mtp";
    preset.specMtpEnabled = true;
    if (preset.parallel !== 1) {
      preset.parallel = 1;
      warnings.push("MTP \uD22C\uAE30\uC801 \uB514\uCF54\uB529 \uC0AC\uC6A9 \uC2DC \uBCD1\uB82C \uC2AC\uB86F\uC744 1\uB85C \uACE0\uC815\uD569\uB2C8\uB2E4.");
    }
    warnings.push("MTP \uD22C\uAE30\uC801 \uB514\uCF54\uB529\uC744 \uCF1C\uBA74 \uCD94\uAC00 VRAM/\uBA54\uBAA8\uB9AC(\uC57D 2~2.5 GB)\uAC00 \uD544\uC694\uD569\uB2C8\uB2E4.");
  }
  return { preset, warnings };
}
var probeCache = /* @__PURE__ */ new Map();
function parseHelpFlags(text) {
  const flags = /* @__PURE__ */ new Set();
  const expanded = text.replace(/--\[no-\]([A-Za-z0-9][\w-]*)/g, (_m, name) => `--${name} --no-${name}`);
  const re = /(?:^|[\s,\[|(])(--?[A-Za-z][\w-]*)/g;
  let m;
  while ((m = re.exec(expanded)) !== null) flags.add(m[1]);
  return flags;
}
function parseBmoeDescribeParamsFlags(jsonText) {
  const flags = /* @__PURE__ */ new Set();
  const trimmed = (jsonText || "").trim();
  if (!trimmed) return flags;
  try {
    const parsed = JSON.parse(trimmed);
    const list = Array.isArray(parsed) ? parsed : parsed && typeof parsed === "object" && Array.isArray(parsed.params) ? parsed.params : [];
    for (const item of list) {
      if (!item || typeof item !== "object") continue;
      const rec = item;
      if (typeof rec.flag === "string" && rec.flag.trim().startsWith("-")) {
        flags.add(rec.flag.trim());
      }
      if (typeof rec.short === "string" && rec.short.trim().startsWith("-")) {
        flags.add(rec.short.trim());
      }
      if (Array.isArray(rec.switches)) {
        for (const sw of rec.switches) {
          if (sw && typeof sw === "object" && typeof sw.flag === "string") {
            const f = sw.flag.trim();
            if (f.startsWith("-")) flags.add(f);
          }
        }
      }
    }
  } catch {
  }
  return flags;
}
function resolveSiblingBmoeCli(binary) {
  const base = path13.basename(binary).toLowerCase();
  if (!base.startsWith("bmoe-server")) return null;
  const ext = path13.extname(binary);
  const candidate = path13.join(path13.dirname(binary), `bmoe-cli${ext}`);
  return existsSync13(candidate) ? candidate : null;
}
async function probeSupportedFlags(binary, prefixArgs, env) {
  let mtime = 0;
  try {
    mtime = statSync10(binary).mtimeMs;
  } catch {
  }
  const siblingBmoeCli = resolveSiblingBmoeCli(binary);
  let siblingMtime = 0;
  if (siblingBmoeCli) {
    try {
      siblingMtime = statSync10(siblingBmoeCli).mtimeMs;
    } catch {
      siblingMtime = 0;
    }
  }
  const key = `${binary}|${prefixArgs.join(" ")}|${mtime}|${siblingMtime}`;
  const cached = probeCache.get(key);
  if (cached) return cached;
  const result = await new Promise((resolve) => {
    try {
      execFile6(
        binary,
        [...prefixArgs, "--help"],
        { env, timeout: 2e4, windowsHide: true, maxBuffer: 8 * 1024 * 1024 },
        (err, stdout, stderr) => {
          const text = `${stdout || ""}
${stderr || ""}`;
          const flags = parseHelpFlags(text);
          resolve({ flags, text, ok: flags.size > 3 || !err });
        }
      );
    } catch {
      resolve({ flags: /* @__PURE__ */ new Set(), text: "", ok: false });
    }
  });
  if (siblingBmoeCli) {
    const extraFlags = await new Promise((resolve) => {
      try {
        execFile6(
          siblingBmoeCli,
          ["--describe-params"],
          { env, timeout: 15e3, windowsHide: true, maxBuffer: 8 * 1024 * 1024 },
          (_err, stdout) => {
            resolve(parseBmoeDescribeParamsFlags(String(stdout || "")));
          }
        );
      } catch {
        resolve(/* @__PURE__ */ new Set());
      }
    });
    for (const f of extraFlags) result.flags.add(f);
    if (extraFlags.size > 0) result.ok = true;
  }
  if (result.ok) probeCache.set(key, result);
  return result;
}
function filterArgsByHelp(groups, probe) {
  const args = [];
  const droppedFlags = [];
  for (const g of groups) {
    if (g.length === 0) continue;
    const flag = g[0];
    if (probe && probe.ok && flag.startsWith("-") && !probe.flags.has(flag)) {
      droppedFlags.push(flag);
      continue;
    }
    args.push(...g);
  }
  return { args, droppedFlags };
}
function pickFlag(probe, aliases) {
  if (!probe || !probe.ok) return aliases[0] ?? null;
  for (const a of aliases) if (probe.flags.has(a)) return a;
  return null;
}
function probeLlamaMtpCapabilities(probe) {
  const bestDraftModelFlag = pickFlag(probe, ["--spec-draft-model", "--model-draft", "-md"]);
  const bestDraftMaxFlag = pickFlag(probe, ["--spec-draft-n-max", "--draft-max", "--draft", "--draft-n"]);
  if (!probe || !probe.ok) {
    return {
      mtpSupported: true,
      bestMtpSpecType: "draft-mtp",
      bestDraftModelFlag,
      bestDraftMaxFlag
    };
  }
  const hasSpecType = probe.flags.has("--spec-type");
  if (!hasSpecType) {
    return {
      mtpSupported: false,
      bestMtpSpecType: "",
      bestDraftModelFlag,
      bestDraftMaxFlag
    };
  }
  let bestMtpSpecType = "draft-mtp";
  if (probe.text.includes("draft-mtp")) {
    bestMtpSpecType = "draft-mtp";
  } else if (/(?<![A-Za-z0-9_-])mtp(?![A-Za-z0-9_-])/.test(probe.text)) {
    bestMtpSpecType = "mtp";
  } else if (/ngram-(?:mod|simple|cache)/i.test(probe.text)) {
    bestMtpSpecType = "";
  }
  return {
    mtpSupported: bestMtpSpecType !== "",
    bestMtpSpecType,
    bestDraftModelFlag,
    bestDraftMaxFlag
  };
}
function tokenizeArgs(input) {
  const out = [];
  let cur = "";
  let quote = null;
  let has = false;
  for (let i = 0; i < input.length; i += 1) {
    const ch = input[i];
    if (quote) {
      if (ch === quote) {
        quote = null;
      } else if (ch === "\\" && quote === '"' && i + 1 < input.length && (input[i + 1] === '"' || input[i + 1] === "\\")) {
        cur += input[i + 1];
        i += 1;
      } else {
        cur += ch;
      }
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
      has = true;
      continue;
    }
    if (/\s/.test(ch)) {
      if (has || cur) out.push(cur);
      cur = "";
      has = false;
      continue;
    }
    cur += ch;
    has = true;
  }
  if (has || cur) out.push(cur);
  return out;
}
var NEGATIVE_NUMBER = /^-\d+(\.\d+)?$/;
function groupExtraArgs(extra) {
  const tokens = tokenizeArgs(extra || "");
  const groups = [];
  for (const t of tokens) {
    const isFlag = t.startsWith("-") && !NEGATIVE_NUMBER.test(t) && t.length > 1;
    if (isFlag || groups.length === 0) groups.push([t]);
    else groups[groups.length - 1].push(t);
  }
  return groups;
}

// src/llmArgs.ts
function kvBytesPer1kTokensMb(kvType) {
  const t = String(kvType || "q8_0").toLowerCase();
  if (t === "q4_0" || t === "q4_1" || t === "iq4_nl") return 7.5;
  if (t === "q5_0" || t === "q5_1") return 9.5;
  if (t === "q8_0" || t === "f8_e4m3") return 14.5;
  if (t === "f32") return 56;
  return 26;
}
function planLlamaMoeGpuCache(opts) {
  const p = opts.preset;
  const fallback = {
    enabled: false,
    moeCacheMib: p.moe_cache_mb ?? 0,
    cacheTypeK: p.cache_type_k,
    cacheTypeV: p.cache_type_v,
    batchSize: p.batch_size,
    ubatchSize: p.ubatch_size
  };
  if (!opts.isMoeModel) return fallback;
  if (!opts.probe?.ok || !opts.probe.flags.has("--moe-cache-mib")) return fallback;
  if (p.n_gpu_layers === 0) return fallback;
  if (opts.hasExplicitMoeFlags) return fallback;
  if (p.n_cpu_moe > 0 || (p.moe_cache_mb ?? 0) > 0 || Array.isArray(p.override_tensor) && p.override_tensor.length > 0) {
    return fallback;
  }
  const totalVramMb = typeof opts.gpuVramTotalMb === "number" && Number.isFinite(opts.gpuVramTotalMb) ? opts.gpuVramTotalMb : 0;
  const modelBytes = typeof opts.modelSizeBytes === "number" && Number.isFinite(opts.modelSizeBytes) ? opts.modelSizeBytes : 0;
  if (totalVramMb <= 0 || modelBytes <= totalVramMb * 1024 * 1024 * 1.1) {
    return fallback;
  }
  const cacheTypeK = p.cache_type_k === "f16" || p.cache_type_k === "bf16" || p.cache_type_k === "f32" ? "q8_0" : p.cache_type_k;
  const cacheTypeV = p.cache_type_v === "f16" || p.cache_type_v === "bf16" || p.cache_type_v === "f32" ? "q8_0" : p.cache_type_v;
  const isVramTight = totalVramMb <= 12288;
  const batchSize = isVramTight ? Math.min(p.batch_size, 512) : p.batch_size;
  const ubatchSize = isVramTight ? Math.min(p.ubatch_size, 256) : p.ubatch_size;
  const modelSizeMb = modelBytes / (1024 * 1024);
  const denseBaseMb = Math.min(4096, Math.max(1400, Math.round(modelSizeMb * 0.142)));
  const kvPer1k = (kvBytesPer1kTokensMb(cacheTypeK) + kvBytesPer1kTokensMb(cacheTypeV)) / 2;
  const kvMb = Math.round(Math.max(1024, p.ctx_size) / 1024 * kvPer1k);
  const mtpMb = opts.mtpEnabled ? 430 : 0;
  const freeVramMb = typeof opts.gpuVramFreeMb === "number" && opts.gpuVramFreeMb > 1024 ? opts.gpuVramFreeMb : 0;
  const usableTargetMb = freeVramMb > 0 ? Math.min(totalVramMb - 440, freeVramMb - 260) : totalVramMb - 440;
  const rawBudget = usableTargetMb - denseBaseMb - kvMb - mtpMb;
  if (rawBudget < 512) {
    return fallback;
  }
  const moeCacheMib = Math.max(512, Math.floor(rawBudget / 100) * 100);
  return {
    enabled: true,
    moeCacheMib,
    cacheTypeK,
    cacheTypeV,
    batchSize,
    ubatchSize,
    note: `MoE \uC790\uB3D9 \uACE0\uC18D\uD654: GPU \uC804\uBB38\uAC00 \uCE90\uC2DC ${moeCacheMib} MiB \xB7 KV ${cacheTypeK}/${cacheTypeV} \xB7 \uBC30\uCE58 ${batchSize}/${ubatchSize}`
  };
}
function flashAttnValueStyle(probe) {
  if (!probe || !probe.ok) return true;
  return /--flash-attn[^\n]*\[?\s*on\s*\|\s*off\s*\|\s*auto/i.test(probe.text) || /--flash-attn\s+\[on/i.test(probe.text);
}
var BMOE_SUPPORTED_KV_TYPES = /* @__PURE__ */ new Set([
  "f32",
  "f16",
  "bf16",
  "q8_0",
  "q4_0",
  "q4_1",
  "q5_0",
  "q5_1",
  "iq4_nl"
]);
function buildBmoeArgs(input) {
  const p = input.preset;
  const probe = input.probe;
  const g = [];
  const warnings = [];
  const unsupported = [];
  const add = (aliases, ...values) => {
    const flag = pickFlag(probe, aliases);
    if (flag) g.push([flag, ...values.map(String)]);
    else unsupported.push(aliases[0]);
  };
  const extraGroups = groupExtraArgs(p.extra_args);
  const hasExtraBmoeFlag = (flags) => extraGroups.some((grp) => {
    const f = (grp[0] || "").toLowerCase();
    return flags.some((t) => f === t.toLowerCase() || f.startsWith(`${t.toLowerCase()}=`));
  });
  if (p.bmoe_auto_plan !== false) add(["--auto"]);
  else add(["--no-auto"]);
  add(["--no-api-key"]);
  g.push(["--host", input.host]);
  g.push(["--port", String(input.port)]);
  add(["--ctx-size", "-c"], p.ctx_size);
  g.push(["-m", input.modelPath]);
  if (input.dataDir) add(["--data-dir"], input.dataDir);
  if (input.modelsDir) add(["--models-dir"], input.modelsDir);
  if (probe?.ok && probe.flags.has("--chat-only")) add(["--chat-only"]);
  if (p.threads > 0) add(["--threads", "-t"], p.threads);
  if (p.threads_batch > 0) add(["--threads-batch"], p.threads_batch);
  if ((!probe || !probe.ok || probe.flags.has("--cache-type-k") || probe.flags.has("-ctk")) && !hasExtraBmoeFlag(["--cache-type-k", "-ctk"])) {
    if (BMOE_SUPPORTED_KV_TYPES.has(p.cache_type_k)) {
      add(["--cache-type-k", "-ctk"], p.cache_type_k);
    } else {
      add(["--cache-type-k", "-ctk"], "q8_0");
      warnings.push(
        `BigMoeOnEdge\uAC00 K \uCE90\uC2DC \uC591\uC790\uD654 '${p.cache_type_k}' \uD615\uC2DD\uC744 \uC9C0\uC6D0\uD558\uC9C0 \uC54A\uC544 q8_0\uC73C\uB85C \uB300\uCCB4\uD588\uC2B5\uB2C8\uB2E4.`
      );
    }
  }
  if ((!probe || !probe.ok || probe.flags.has("--cache-type-v") || probe.flags.has("-ctv")) && !hasExtraBmoeFlag(["--cache-type-v", "-ctv"])) {
    if (BMOE_SUPPORTED_KV_TYPES.has(p.cache_type_v)) {
      add(["--cache-type-v", "-ctv"], p.cache_type_v);
    } else {
      add(["--cache-type-v", "-ctv"], "q8_0");
      warnings.push(
        `BigMoeOnEdge\uAC00 V \uCE90\uC2DC \uC591\uC790\uD654 '${p.cache_type_v}' \uD615\uC2DD\uC744 \uC9C0\uC6D0\uD558\uC9C0 \uC54A\uC544 q8_0\uC73C\uB85C \uB300\uCCB4\uD588\uC2B5\uB2C8\uB2E4.`
      );
    }
  }
  const fixedCacheMb = typeof p.bmoe_cache_mb === "number" && p.bmoe_cache_mb > 0 ? Math.round(p.bmoe_cache_mb) : 0;
  if (fixedCacheMb > 0) {
    if (!hasExtraBmoeFlag(["--cache-mb"])) {
      add(["--cache-mb"], fixedCacheMb);
    }
  } else if ((!probe || !probe.ok || probe.flags.has("--cache-ceil-mb")) && !hasExtraBmoeFlag(["--cache-ceil-mb"])) {
    const rawCeil = typeof p.bmoe_cache_ceil_mb === "number" && Number.isFinite(p.bmoe_cache_ceil_mb) ? Math.round(p.bmoe_cache_ceil_mb) : 0;
    if (rawCeil > 0) {
      add(["--cache-ceil-mb"], rawCeil);
    }
  }
  if (p.bmoe_auto_plan === false && p.ubatch_size > 0 && (!probe || !probe.ok || probe.flags.has("--ubatch")) && !hasExtraBmoeFlag(["--ubatch"])) {
    add(["--ubatch"], Math.round(p.ubatch_size));
  }
  if (p.bmoe_row_stream === true && (!probe || !probe.ok || probe.flags.has("--row-stream")) && !hasExtraBmoeFlag(["--row-stream"])) {
    add(["--row-stream"]);
  }
  if (p.bmoe_prefill_device === "cpu") {
    add(["--prefill-device"], "cpu");
  }
  if (p.n_gpu_layers === 0) {
    add(["--devices"], "cpu");
  }
  if (probe?.ok && probe.flags.has("--parent-pid") && !hasExtraBmoeFlag(["--parent-pid"])) {
    add(["--parent-pid"], process.pid);
  }
  const rawBmoeCtxCp = typeof p.bmoe_ctx_checkpoints === "number" && Number.isFinite(p.bmoe_ctx_checkpoints) ? Math.min(64, Math.max(0, Math.round(p.bmoe_ctx_checkpoints))) : 16;
  if (rawBmoeCtxCp > 0 && probe?.ok && probe.flags.has("--ctx-checkpoints") && !hasExtraBmoeFlag(["--ctx-checkpoints"])) {
    add(["--ctx-checkpoints"], rawBmoeCtxCp);
  }
  const mtpEnabled = input.specMtpEnabled !== void 0 ? Boolean(input.specMtpEnabled) : p.specMtpEnabled === true || p.speculative_mode === "draft-mtp";
  const hasExplicitSpecMode = hasExtraBmoeFlag(["--mtp", "--drafter", "--ngram"]);
  const addBmoeDraftWidth = (useMtpDefault) => {
    if (hasExtraBmoeFlag(["--draft"])) return;
    let clampedDraft;
    if (useMtpDefault && typeof input.specMtpDraftMax === "number" && Number.isFinite(input.specMtpDraftMax)) {
      clampedDraft = Math.max(1, Math.min(8, Math.round(input.specMtpDraftMax)));
    } else if (useMtpDefault && p.spec_draft_n_max === 16) {
      const fallbackDraft = typeof p.specMtpDraftMax === "number" && Number.isFinite(p.specMtpDraftMax) ? p.specMtpDraftMax : 4;
      clampedDraft = Math.max(1, Math.min(8, Math.round(fallbackDraft)));
    } else {
      const rawDraft = typeof p.spec_draft_n_max === "number" && Number.isFinite(p.spec_draft_n_max) ? Math.round(p.spec_draft_n_max) : 4;
      clampedDraft = Math.max(1, Math.min(8, rawDraft));
      if (rawDraft > 8) {
        warnings.push(
          `BigMoeOnEdge\uC758 --draft \uCD5C\uB300\uAC12\uC740 8\uC774\uC5B4\uC11C \uC124\uC815\uAC12(${rawDraft})\uC744 8\uB85C \uC81C\uD55C\uD588\uC2B5\uB2C8\uB2E4.`
        );
      }
    }
    add(["--draft"], clampedDraft);
  };
  const addBmoePMin = () => {
    if (typeof p.spec_draft_p_min === "number" && Number.isFinite(p.spec_draft_p_min) && p.spec_draft_p_min > 0 && !hasExtraBmoeFlag(["--mtp-p-min"])) {
      const clampedPMin = Math.max(0, Math.min(1, p.spec_draft_p_min));
      add(["--mtp-p-min"], clampedPMin);
    }
  };
  if (mtpEnabled) {
    if (!hasExplicitSpecMode) {
      add(["--mtp"]);
    }
    const externalMtpPath = (input.specMtpModelPath || input.draftModelPath || "").trim();
    if (externalMtpPath) {
      if (!hasExtraBmoeFlag(["--mtp-head"])) {
        add(["--mtp-head"], externalMtpPath);
      }
      const lowVramGuard = typeof input.gpuVramTotalMb === "number" && input.gpuVramTotalMb > 0 && input.gpuVramTotalMb <= 9e3 && typeof input.modelSizeBytes === "number" && input.modelSizeBytes > input.gpuVramTotalMb * 1024 * 1024;
      if (input.cudaAvailable === true && !lowVramGuard && p.n_gpu_layers !== 0 && (!probe || !probe.ok || probe.flags.has("--mtp-head-on-devices")) && !hasExtraBmoeFlag(["--mtp-head-on-devices", "--no-mtp-head-on-devices"])) {
        add(["--mtp-head-on-devices"]);
      } else if (lowVramGuard && probe?.ok && probe.flags.has("--no-mtp-head-on-devices") && !hasExtraBmoeFlag(["--mtp-head-on-devices", "--no-mtp-head-on-devices"])) {
        add(["--no-mtp-head-on-devices"]);
      }
    }
    addBmoeDraftWidth(true);
    addBmoePMin();
  } else if (p.speculative_mode === "draft-model") {
    const drafterPath = (input.draftModelPath || "").trim();
    if (drafterPath) {
      if (!hasExplicitSpecMode) {
        add(["--drafter"]);
      }
      if (!hasExtraBmoeFlag(["--drafter-file"])) {
        add(["--drafter-file"], drafterPath);
      }
      if (input.cudaAvailable === true && p.n_gpu_layers !== 0 && (!probe || !probe.ok || probe.flags.has("--drafter-on-devices")) && !hasExtraBmoeFlag(["--drafter-on-devices", "--no-drafter-on-devices"])) {
        add(["--drafter-on-devices"]);
      }
      addBmoeDraftWidth(false);
      addBmoePMin();
    }
  }
  for (const group of extraGroups) {
    const flag = (group[0] || "").toLowerCase();
    if (flag === "--host" || flag === "--port" || flag === "-m" || flag === "--model") continue;
    g.push(group);
  }
  const filtered = filterArgsByHelp(g, probe);
  const droppedFlags = [...unsupported, ...filtered.droppedFlags];
  const uniqueDropped = [...new Set(droppedFlags)];
  if (uniqueDropped.length > 0) {
    warnings.push(`\uD604\uC7AC bmoe-server\uAC00 \uC9C0\uC6D0\uD558\uC9C0 \uC54A\uC544 \uC81C\uC678\uD55C \uC635\uC158: ${uniqueDropped.join(", ")}`);
  }
  return { args: filtered.args, warnings, droppedFlags, preset: p };
}
function buildLlamaArgs(input) {
  const { preset: guarded, warnings } = applyLlmSafetyGuards(input.preset);
  const p = guarded;
  const probe = input.probe;
  const g = [];
  const unsupported = [];
  const add = (aliases, ...values) => {
    const flag = pickFlag(probe, aliases);
    if (flag) g.push([flag, ...values.map(String)]);
    else unsupported.push(aliases[0]);
  };
  const extraGroups = groupExtraArgs(p.extra_args);
  const hasExtraFlag = (flags) => extraGroups.some((grp) => {
    const f = (grp[0] || "").toLowerCase();
    return flags.some((t) => f === t.toLowerCase() || f.startsWith(`${t.toLowerCase()}=`));
  });
  const mtpEnabledForPlan = input.specMtpEnabled !== void 0 ? Boolean(input.specMtpEnabled) : p.specMtpEnabled === true || p.speculative_mode === "draft-mtp";
  const hasExplicitMoeFlags = hasExtraFlag(["--cpu-moe", "-cmoe", "--n-cpu-moe", "-ncmoe", "--moe-cache-mib", "--override-tensor", "-ot"]);
  const moeAutoPlan = planLlamaMoeGpuCache({
    preset: p,
    probe,
    isMoeModel: input.isMoeModel,
    modelSizeBytes: input.modelSizeBytes,
    gpuVramTotalMb: input.gpuVramTotalMb,
    gpuVramFreeMb: input.gpuVramFreeMb,
    mtpEnabled: mtpEnabledForPlan,
    hasExplicitMoeFlags
  });
  g.push(["-m", input.modelPath]);
  g.push(["--host", input.host]);
  g.push(["--port", String(input.port)]);
  add(["--no-webui"]);
  if (moeAutoPlan.enabled) {
    add(["--fit"], "off");
    add(["-ngl", "--gpu-layers", "--n-gpu-layers"], 99);
    add(["--cpu-moe", "-cmoe"]);
    add(["--moe-cache-mib"], moeAutoPlan.moeCacheMib);
  } else {
    add(["--fit"], p.fit);
    if (p.fit === "on") add(["--fitc", "--fit-ctx"], p.fit_ctx);
    if (typeof p.n_gpu_layers === "number") add(["-ngl", "--gpu-layers", "--n-gpu-layers"], p.n_gpu_layers);
    if (p.cpu_moe) add(["--cpu-moe", "-cmoe"]);
    else if (p.n_cpu_moe > 0) add(["--n-cpu-moe", "-ncmoe"], p.n_cpu_moe);
    if (typeof p.moe_cache_mb === "number" && p.moe_cache_mb > 0 && (!probe || !probe.ok || probe.flags.has("--moe-cache-mib")) && !hasExtraFlag(["--moe-cache-mib"])) {
      add(["--moe-cache-mib"], Math.round(p.moe_cache_mb));
    }
  }
  for (const ot of p.override_tensor) {
    if (ot.trim()) add(["--override-tensor", "-ot"], ot.trim());
  }
  if (!p.kv_offload) add(["--no-kv-offload", "-nkvo"]);
  else add(["--kv-offload", "-kvo"]);
  const effectiveLoadMode = moeAutoPlan.enabled && p.load_mode === "mmap" ? "no-mmap" : p.load_mode;
  const hasLoadMode = !probe || !probe.ok || probe.flags.has("--load-mode") || probe.flags.has("-lm");
  if (hasLoadMode) {
    add(["--load-mode", "-lm"], effectiveLoadMode === "no-mmap" ? "none" : effectiveLoadMode);
  } else if (effectiveLoadMode === "no-mmap") {
    add(["--no-mmap"]);
  } else if (effectiveLoadMode === "mlock") {
    add(["--mlock"]);
  } else {
    add(["--mmap"]);
  }
  const hasEngramCpuOverride = Array.isArray(p.override_tensor) && p.override_tensor.some((s) => /per_layer_token_embd/i.test(s));
  const explicitLazyMode = p.lazy_mode === "on" || p.lazy_mode === "off";
  const effectiveLazyMode = explicitLazyMode ? p.lazy_mode : hasEngramCpuOverride ? "on" : "auto";
  if ((effectiveLazyMode === "on" || effectiveLazyMode === "off") && !hasExtraFlag(["--lazy-mode"])) {
    const canInjectLazyMode = explicitLazyMode ? !probe || !probe.ok || probe.flags.has("--lazy-mode") : Boolean(probe?.ok && probe.flags.has("--lazy-mode"));
    if (canInjectLazyMode) {
      add(["--lazy-mode"], effectiveLazyMode);
    }
  }
  add(["--split-mode", "-sm"], p.split_mode);
  add(["--main-gpu", "-mg"], p.main_gpu);
  const effectiveFlashAttn = moeAutoPlan.enabled ? "on" : p.flash_attn;
  const faFlag = pickFlag(probe, ["--flash-attn", "-fa"]);
  if (faFlag) {
    if (flashAttnValueStyle(probe)) g.push([faFlag, effectiveFlashAttn]);
    else if (effectiveFlashAttn === "on") g.push([faFlag]);
  }
  add(["--cache-type-k", "-ctk"], moeAutoPlan.enabled ? moeAutoPlan.cacheTypeK : p.cache_type_k);
  add(["--cache-type-v", "-ctv"], moeAutoPlan.enabled ? moeAutoPlan.cacheTypeV : p.cache_type_v);
  if (p.swa_full) add(["--swa-full"]);
  add(["--ctx-size", "-c"], p.ctx_size);
  add(["--batch-size", "-b"], moeAutoPlan.enabled ? moeAutoPlan.batchSize : p.batch_size);
  add(["--ubatch-size", "-ub"], moeAutoPlan.enabled ? moeAutoPlan.ubatchSize : p.ubatch_size);
  add(["--parallel", "-np"], p.parallel);
  if (p.threads > 0) add(["--threads", "-t"], p.threads);
  if (p.threads_batch > 0) add(["--threads-batch", "-tb"], p.threads_batch);
  if (p.prio !== 0) add(["--prio"], p.prio);
  if (probe?.ok && probe.flags.has("--no-warmup") && !hasExtraFlag(["--no-warmup"])) {
    add(["--no-warmup"]);
  }
  const autoLlamaCtxCp = p.ctx_size >= 262144 ? 4 : p.ctx_size >= 65536 ? 8 : 32;
  if (probe?.ok && (probe.flags.has("--ctx-checkpoints") || probe.flags.has("-ctxcp")) && !hasExtraFlag(["--ctx-checkpoints", "-ctxcp"])) {
    add(["--ctx-checkpoints", "-ctxcp"], autoLlamaCtxCp);
  }
  if (input.slotSaveDir && probe?.ok && probe.flags.has("--slot-save-path") && !hasExtraFlag(["--slot-save-path"])) {
    add(["--slot-save-path"], input.slotSaveDir);
  }
  const mtpEnabled = input.specMtpEnabled !== void 0 ? Boolean(input.specMtpEnabled) : p.specMtpEnabled === true || p.speculative_mode === "draft-mtp";
  const mtpCaps = probeLlamaMtpCapabilities(probe);
  if (mtpEnabled) {
    if (mtpCaps.mtpSupported && mtpCaps.bestMtpSpecType) {
      if (!hasExtraFlag(["--spec-type"])) {
        add(["--spec-type"], mtpCaps.bestMtpSpecType);
      }
      const externalMtpPath = (input.specMtpModelPath || input.draftModelPath || "").trim();
      if (externalMtpPath && !hasExtraFlag(["--spec-draft-model", "--model-draft", "-md"])) {
        add(["--spec-draft-model", "--model-draft", "-md"], externalMtpPath);
      }
      const rawDraftMax = input.specMtpDraftMax !== void 0 ? Math.max(1, Math.min(4, Math.round(input.specMtpDraftMax))) : p.specMtpEnabled && p.specMtpDraftMax !== void 0 && p.spec_draft_n_max === 16 ? Math.max(1, Math.min(4, Math.round(p.specMtpDraftMax))) : p.spec_draft_n_max;
      if (!hasExtraFlag(["--spec-draft-n-max", "--draft-max", "--draft", "--draft-n"])) {
        add(["--spec-draft-n-max", "--draft-max", "--draft", "--draft-n"], rawDraftMax);
      }
      if (!hasExtraFlag(["--spec-draft-p-min", "--draft-p-min"])) {
        add(["--spec-draft-p-min", "--draft-p-min"], p.spec_draft_p_min);
      }
    } else {
      warnings.push("\uD604\uC7AC llama-server \uBC14\uC774\uB108\uB9AC\uAC00 MTP \uCD94\uCE21 \uB514\uCF54\uB529\uC744 \uC9C0\uC6D0\uD558\uC9C0 \uC54A\uC544 \uC81C\uC678\uD588\uC2B5\uB2C8\uB2E4.");
    }
  } else if (p.speculative_mode !== "none") {
    if (input.draftModelPath && !hasExtraFlag(["--spec-draft-model", "--model-draft", "-md"])) {
      add(["--spec-draft-model", "--model-draft", "-md"], input.draftModelPath);
    }
    if (!hasExtraFlag(["--spec-draft-n-max", "--draft-max", "--draft", "--draft-n"])) {
      add(["--spec-draft-n-max", "--draft-max", "--draft", "--draft-n"], p.spec_draft_n_max);
    }
    if (!hasExtraFlag(["--spec-draft-p-min", "--draft-p-min"])) {
      add(["--spec-draft-p-min", "--draft-p-min"], p.spec_draft_p_min);
    }
  }
  if (p.jinja) add(["--jinja"]);
  else add(["--no-jinja"]);
  if (p.enable_thinking === "on" || p.enable_thinking === "off") {
    add(["--chat-template-kwargs"], JSON.stringify({ enable_thinking: p.enable_thinking === "on" }));
  }
  const strippedHexagon = [];
  for (const group of extraGroups) {
    const flag = (group[0] || "").toLowerCase();
    const joined = group.join(" ").toLowerCase();
    const isHexagonOnly = flag.includes("hexagon") || flag.includes("htp") || (flag === "--device" || flag === "-dev" || flag === "--backend") && /hexagon|htp|cdsp/.test(joined);
    if (isHexagonOnly) {
      strippedHexagon.push(group[0]);
      continue;
    }
    g.push(group);
  }
  const filtered = filterArgsByHelp(g, probe);
  const args = filtered.args;
  const droppedFlags = [...unsupported, ...filtered.droppedFlags, ...strippedHexagon];
  if (strippedHexagon.length > 0) {
    warnings.push(`PC CUDA \uACBD\uB85C\uC5D0\uC11C Android Hexagon \uC804\uC6A9 \uC635\uC158\uC744 \uC81C\uC678\uD588\uC2B5\uB2C8\uB2E4: ${[...new Set(strippedHexagon)].join(", ")}`);
  }
  const nonHex = [.../* @__PURE__ */ new Set([...unsupported, ...filtered.droppedFlags])];
  if (nonHex.length > 0) {
    warnings.push(`\uD604\uC7AC llama-server\uAC00 \uC9C0\uC6D0\uD558\uC9C0 \uC54A\uC544 \uC81C\uC678\uD55C \uC635\uC158: ${nonHex.join(", ")}`);
  }
  return { args, warnings, droppedFlags, preset: p };
}
var INT32_MAX = 2147483647;
var UINT32_MAX = 4294967295;
function toFiniteNumber(value) {
  if (typeof value === "number" && Number.isFinite(value)) return value;
  if (typeof value === "string" && value.trim() !== "") {
    const parsed = Number(value);
    if (Number.isFinite(parsed)) return parsed;
  }
  return null;
}
function sanitizeChatCompletionBody(body, preset) {
  const out = { ...body };
  const clampOrDropInt = (key, min, max) => {
    if (!(key in out)) return;
    if (out[key] === void 0 || out[key] === null) {
      delete out[key];
      return;
    }
    const n = toFiniteNumber(out[key]);
    if (n === null || n < min) {
      delete out[key];
      return;
    }
    out[key] = Math.min(max, Math.round(n));
  };
  const clampOrDropFloat = (key, min, max) => {
    if (!(key in out)) return;
    if (out[key] === void 0 || out[key] === null) {
      delete out[key];
      return;
    }
    const n = toFiniteNumber(out[key]);
    if (n === null || n < min) {
      delete out[key];
      return;
    }
    out[key] = Math.min(max, n);
  };
  clampOrDropInt("repeat_last_n", 0, INT32_MAX);
  clampOrDropInt("dry_penalty_last_n", 0, INT32_MAX);
  clampOrDropInt("dry_allowed_length", 0, INT32_MAX);
  clampOrDropInt("min_keep", 0, INT32_MAX);
  clampOrDropInt("n_indent", 0, INT32_MAX);
  clampOrDropInt("n_discard", 0, INT32_MAX);
  clampOrDropInt("n_cache_reuse", 0, INT32_MAX);
  const maxParallel = Math.max(1, Math.round(preset?.parallel ?? 1));
  clampOrDropInt("n_cmpl", 1, maxParallel);
  clampOrDropInt("n", 1, maxParallel);
  clampOrDropFloat("adaptive_decay", 0, 0.99);
  if ("reasoning_budget" in out) {
    if (out.reasoning_budget_tokens === void 0 || out.reasoning_budget_tokens === null) {
      out.reasoning_budget_tokens = out.reasoning_budget;
    }
    delete out.reasoning_budget;
  }
  clampOrDropInt("n_predict", -1, INT32_MAX);
  clampOrDropInt("n_keep", -1, INT32_MAX);
  clampOrDropInt("reasoning_budget_tokens", -1, INT32_MAX);
  clampOrDropInt("sse_ping_interval", -1, INT32_MAX);
  clampOrDropInt("t_max_predict_ms", -1, INT32_MAX);
  clampOrDropInt("max_tokens", 1, INT32_MAX);
  clampOrDropInt("max_completion_tokens", 1, INT32_MAX);
  clampOrDropInt("top_k", 0, INT32_MAX);
  clampOrDropFloat("top_p", 0, 1);
  clampOrDropFloat("min_p", 0, 1);
  clampOrDropFloat("xtc_probability", 0, 1);
  clampOrDropFloat("xtc_threshold", 0, 1);
  clampOrDropFloat("temperature", 0, 100);
  clampOrDropFloat("repeat_penalty", 0, 100);
  clampOrDropFloat("repetition_penalty", 0, 100);
  clampOrDropFloat("dynatemp_range", 0, 100);
  clampOrDropFloat("dry_multiplier", 0, 100);
  clampOrDropInt("mirostat", 0, 2);
  clampOrDropInt("seed", -1, UINT32_MAX);
  if ("dry_sequence_breakers" in out) {
    const breakers = out.dry_sequence_breakers;
    if (!Array.isArray(breakers) || breakers.length === 0) delete out.dry_sequence_breakers;
  }
  return out;
}
function mergeSamplingBody(body, preset, opts) {
  const out = sanitizeChatCompletionBody(body, preset);
  const fill = (key, value) => {
    if (out[key] === void 0 || out[key] === null) out[key] = value;
  };
  fill("temperature", preset.temperature);
  fill("top_p", preset.top_p);
  fill("top_k", preset.top_k);
  fill("min_p", preset.min_p);
  fill("repeat_penalty", preset.repeat_penalty);
  fill("presence_penalty", preset.presence_penalty);
  fill("frequency_penalty", preset.frequency_penalty);
  if (preset.seed >= 0) fill("seed", preset.seed);
  if (preset.max_tokens > 0 && out.max_tokens === void 0 && out.max_completion_tokens === void 0) {
    out.max_tokens = preset.max_tokens;
  }
  if (preset.enable_thinking === "off") {
    if (out.chat_template_kwargs === void 0) {
      out.chat_template_kwargs = { enable_thinking: false };
    }
    if (out.reasoning_budget_tokens === void 0 || out.reasoning_budget_tokens === null) {
      out.reasoning_budget_tokens = 0;
    }
  } else if (preset.enable_thinking === "on" && out.chat_template_kwargs === void 0) {
    out.chat_template_kwargs = { enable_thinking: true };
  }
  if (opts?.engineKind === "llama" && out.cache_prompt === void 0) {
    out.cache_prompt = true;
  }
  if (opts?.engineKind === "bmoe") {
    delete out.tools;
    delete out.tool_choice;
  } else if (opts?.engineKind === "llama") {
    if (!Array.isArray(out.tools) || out.tools.length === 0) {
      delete out.tools;
      delete out.tool_choice;
    }
  }
  return sanitizeChatCompletionBody(out, preset);
}

// src/sdArgs.ts
var VALID_PREDICTIONS = /* @__PURE__ */ new Set([
  "eps",
  "v",
  "edm_v",
  "flow",
  "flux_flow",
  "sefi_flow",
  "minit2i_flow",
  "sensenova_u1_flow",
  "flux3_flow",
  "h3_av_flow",
  "ming_image_flow"
]);
var VALID_VAE_FORMATS = /* @__PURE__ */ new Set(["flux", "sd3", "flux2", "wan"]);
var VALID_RNG_TYPES = /* @__PURE__ */ new Set(["std_default", "cuda", "cpu"]);
var VALID_LORA_APPLY_MODES = /* @__PURE__ */ new Set(["auto", "immediately", "at_runtime", "merge", "forward"]);
function normalizePrediction(raw) {
  const clean = (raw || "").trim().toLowerCase();
  if (!clean || clean === "default") return "";
  if (clean === "sd3_flow" || clean === "flux2_flow") return "flow";
  return VALID_PREDICTIONS.has(clean) ? clean : "";
}
function normalizeVaeFormat(raw) {
  const clean = (raw || "").trim().toLowerCase();
  if (!clean || clean === "default" || clean === "auto") return "";
  return VALID_VAE_FORMATS.has(clean) ? clean : "";
}
function normalizeRng(raw) {
  const clean = (raw || "").trim().toLowerCase();
  if (!clean || clean === "default") return "";
  return VALID_RNG_TYPES.has(clean) ? clean : "";
}
function normalizeLoraApplyMode(raw) {
  const clean = (raw || "").trim().toLowerCase();
  if (!clean || clean === "default" || clean === "auto") return "auto";
  return VALID_LORA_APPLY_MODES.has(clean) ? clean : "auto";
}
function isBlackwellGpu(gpu) {
  if (!gpu) return false;
  const smMatch = String(gpu.smArch || "").match(/(\d+)/);
  if (smMatch && Number.parseInt(smMatch[1], 10) >= 100) return true;
  const ccMatch = String(gpu.computeCap || "").match(/^(\d+)(?:\.(\d+))?/);
  if (ccMatch && Number.parseInt(ccMatch[1], 10) >= 10) return true;
  if (/\bRTX\s*50\d{2}\b|\bB[12]00\b|\bBlackwell\b/i.test(String(gpu.deviceName || ""))) return true;
  return false;
}
var ADVANCED_ATTN_TOKEN_RE = /(?:^|[=,])(sage(?:\d+(?:\+\+)?)?|int8|i8|sol|spark)(?=$|,)/i;
var SAGE3_TOKEN_RE = /(^|[=,])sage3(?=$|,)/gi;
function sanitizeAttnTypeExpr(raw, gpu, guardWarnings) {
  const clean = raw.trim();
  if (!clean) return "";
  if (SAGE3_TOKEN_RE.test(clean) && !isBlackwellGpu(gpu)) {
    SAGE3_TOKEN_RE.lastIndex = 0;
    const downgraded = clean.replace(SAGE3_TOKEN_RE, "$1sage2");
    guardWarnings.push(
      "\uBE44-Blackwell GPU\uC5D0\uC11C\uB294 sage3\uAC00 \uC9C0\uC6D0\uB418\uC9C0 \uC54A\uC544 sage2\uB85C \uC790\uB3D9 \uC870\uC815\uD588\uC2B5\uB2C8\uB2E4."
    );
    return downgraded;
  }
  SAGE3_TOKEN_RE.lastIndex = 0;
  return clean;
}
function resolveFlashAttnValue(p) {
  const explicitMode = (p.flash_attn_mode || "").trim();
  if (explicitMode) return explicitMode;
  if (typeof p.flash_attn === "string") {
    const clean = p.flash_attn.trim();
    const low = clean.toLowerCase();
    if (!clean || low === "false" || low === "0") return "";
    if (low === "true" || low === "1") return "off,diffusion=on,vae=on";
    return clean;
  }
  if (p.flash_attn === true) return "off,diffusion=on,vae=on";
  return "";
}
function resolveEffectiveLoraApplyMode(args, preset) {
  for (let i = args.length - 1; i >= 0; i -= 1) {
    if (args[i] === "--lora-apply-mode" && i + 1 < args.length) return args[i + 1];
  }
  return normalizeLoraApplyMode(preset.lora_apply_mode);
}
function buildSdArgs(input) {
  const p = input.preset;
  const probe = input.probe;
  const g = [];
  const unsupported = [];
  const attnWarnings = [];
  const extraGroups = groupExtraArgs(p.extra_args);
  const extraFlags = new Set(extraGroups.map((grp) => grp[0]).filter((f) => typeof f === "string" && f.startsWith("-")));
  const add = (aliases, ...values) => {
    const flag = pickFlag(probe, aliases);
    if (flag) g.push([flag, ...values.map(String)]);
    else unsupported.push(aliases[0]);
  };
  const addOptional = (aliases, ...values) => {
    const flag = pickFlag(probe, aliases);
    if (flag) g.push([flag, ...values.map(String)]);
  };
  const addPath = (aliases, raw) => {
    const clean = raw ? normalizeFsPath(raw) : "";
    if (clean) add(aliases, clean);
  };
  add(["--listen-ip"], input.host);
  add(["--listen-port"], input.port);
  addPath(["-m", "--model"], input.checkpointPath);
  addPath(["--diffusion-model"], input.diffusionModelPath);
  addPath(["--high-noise-diffusion-model"], input.highNoiseDiffusionModelPath);
  addPath(["--vae"], input.vaePath);
  addPath(["--tae"], input.taePath);
  const cleanVaePath = input.vaePath ? normalizeFsPath(input.vaePath) : "";
  const cleanTaePath = input.taePath ? normalizeFsPath(input.taePath) : "";
  if (cleanTaePath && cleanVaePath && input.taePreviewOnly !== false && !extraFlags.has("--taesd-preview-only")) {
    addOptional(["--taesd-preview-only"]);
  }
  addPath(["--clip_l"], input.clipLPath);
  addPath(["--clip_g"], input.clipGPath);
  addPath(["--t5xxl"], input.t5xxlPath);
  addPath(["--llm"], input.llmEncoderPath);
  addPath(["--clip_vision"], input.clipVisionPath);
  addPath(["--tokenizer"], input.tokenizerPath);
  addPath(["--upscale-model"], input.upscalerModelPath);
  const cleanHiresUpscalersDir = input.hiresUpscalersDir ? normalizeFsPath(input.hiresUpscalersDir) : "";
  if (cleanHiresUpscalersDir) addOptional(["--hires-upscalers-dir"], cleanHiresUpscalersDir);
  addPath(["--lora-model-dir"], input.loraDir);
  if (!input.loraDir && Array.isArray(input.modelDirs) && input.modelDirs.length > 0) {
    const seen = /* @__PURE__ */ new Set();
    for (const rawDir of input.modelDirs) {
      const clean = normalizeFsPath(rawDir);
      if (!clean) continue;
      const key = process.platform === "win32" ? clean.toLowerCase() : clean;
      if (seen.has(key)) continue;
      seen.add(key);
      add(["--model-dir"], clean);
    }
  }
  const hasExtraAttn = extraFlags.has("--flash-attn") || extraFlags.has("--attn-type") || extraFlags.has("--diffusion-fa") || extraFlags.has("--fa");
  const explicitAttnType = (p.attn_type || "").trim();
  const explicitFlashMode = (p.flash_attn_mode || "").trim();
  const flashAttnVal = resolveFlashAttnValue(p);
  const flashExplicitlyOff = p.flash_attn === false || p.flash_attn === "false" || p.flash_attn === "0" || typeof p.flash_attn === "string" && p.flash_attn.trim().toLowerCase() === "off" || flashAttnVal.toLowerCase() === "off";
  if (!hasExtraAttn) {
    if (explicitAttnType) {
      const guardedAttn = sanitizeAttnTypeExpr(explicitAttnType, input.gpu, attnWarnings);
      if (input.gpu?.backend === "cpu" && ADVANCED_ATTN_TOKEN_RE.test(guardedAttn)) {
        if (guardedAttn.toLowerCase() !== "sage") {
          attnWarnings.push(
            `CPU \uD658\uACBD\uC5D0\uC11C\uB294 ${guardedAttn} \uC5B4\uD150\uC158\uC744 \uC0AC\uC6A9\uD560 \uC218 \uC5C6\uC5B4 \uAE30\uBCF8 \uC5B4\uD150\uC158\uC73C\uB85C \uD3F4\uBC31\uD588\uC2B5\uB2C8\uB2E4.`
          );
        }
      } else {
        const attnTypeFlag = probe && probe.ok ? pickFlag(probe, ["--attn-type"]) : "--attn-type";
        if (attnTypeFlag) {
          g.push([attnTypeFlag, guardedAttn]);
        } else if (guardedAttn.toLowerCase() === "off") {
          const modernFlag = pickFlag(probe, ["--flash-attn"]);
          if (modernFlag) g.push([modernFlag, "off"]);
        } else {
          attnWarnings.push(
            `\uD604\uC7AC sd-server\uAC00 --attn-type(${guardedAttn})\uC744 \uC9C0\uC6D0\uD558\uC9C0 \uC54A\uC544 --flash-attn\uC73C\uB85C \uD3F4\uBC31\uD588\uC2B5\uB2C8\uB2E4.`
          );
          const modernFlag = pickFlag(probe, ["--flash-attn"]);
          if (modernFlag) {
            g.push([modernFlag, "off,diffusion=on,vae=on"]);
          } else {
            add(["--diffusion-fa", "--fa"]);
          }
        }
      }
    } else if (flashExplicitlyOff) {
      const attnTypeFlag = probe && probe.ok ? pickFlag(probe, ["--attn-type"]) : null;
      if (attnTypeFlag) {
        g.push([attnTypeFlag, "off"]);
      } else {
        const modernFlag = pickFlag(probe, ["--flash-attn"]);
        if (modernFlag) g.push([modernFlag, "off"]);
      }
    } else if (explicitFlashMode) {
      if (ADVANCED_ATTN_TOKEN_RE.test(explicitFlashMode)) {
        const guardedAttn = sanitizeAttnTypeExpr(explicitFlashMode, input.gpu, attnWarnings);
        if (input.gpu?.backend === "cpu" && ADVANCED_ATTN_TOKEN_RE.test(guardedAttn)) {
          if (guardedAttn.toLowerCase() !== "sage") {
            attnWarnings.push(
              `CPU \uD658\uACBD\uC5D0\uC11C\uB294 ${guardedAttn} \uC5B4\uD150\uC158\uC744 \uC0AC\uC6A9\uD560 \uC218 \uC5C6\uC5B4 \uAE30\uBCF8 \uC5B4\uD150\uC158\uC73C\uB85C \uD3F4\uBC31\uD588\uC2B5\uB2C8\uB2E4.`
            );
          }
        } else {
          const attnTypeFlag = pickFlag(probe, ["--attn-type"]);
          if (attnTypeFlag) {
            g.push([attnTypeFlag, guardedAttn]);
          } else {
            const modernFlag = pickFlag(probe, ["--flash-attn"]);
            if (modernFlag) g.push([modernFlag, "off,diffusion=on,vae=on"]);
            else add(["--diffusion-fa", "--fa"]);
          }
        }
      } else {
        const modernFlag = pickFlag(probe, ["--flash-attn"]);
        if (modernFlag) {
          g.push([modernFlag, explicitFlashMode]);
        } else if (explicitFlashMode.toLowerCase() !== "off") {
          add(["--diffusion-fa", "--fa"]);
        }
      }
    } else if (flashAttnVal) {
      if (ADVANCED_ATTN_TOKEN_RE.test(flashAttnVal)) {
        const guardedAttn = sanitizeAttnTypeExpr(flashAttnVal, input.gpu, attnWarnings);
        if (input.gpu?.backend === "cpu" && ADVANCED_ATTN_TOKEN_RE.test(guardedAttn)) {
          if (guardedAttn.toLowerCase() !== "sage") {
            attnWarnings.push(
              `CPU \uD658\uACBD\uC5D0\uC11C\uB294 ${guardedAttn} \uC5B4\uD150\uC158\uC744 \uC0AC\uC6A9\uD560 \uC218 \uC5C6\uC5B4 \uAE30\uBCF8 \uC5B4\uD150\uC158\uC73C\uB85C \uD3F4\uBC31\uD588\uC2B5\uB2C8\uB2E4.`
            );
          }
        } else {
          const attnTypeFlag = probe && probe.ok ? pickFlag(probe, ["--attn-type"]) : "--attn-type";
          if (attnTypeFlag) {
            g.push([attnTypeFlag, guardedAttn]);
          } else {
            const modernFlag = pickFlag(probe, ["--flash-attn"]);
            if (modernFlag) g.push([modernFlag, "off,diffusion=on,vae=on"]);
            else add(["--diffusion-fa", "--fa"]);
          }
        }
      } else if (input.gpu?.backend !== "cpu") {
        const attnTypeFlag = probe && probe.ok ? pickFlag(probe, ["--attn-type"]) : "--attn-type";
        if (attnTypeFlag) {
          g.push([attnTypeFlag, "sage"]);
        } else {
          const modernFlag = pickFlag(probe, ["--flash-attn"]);
          if (modernFlag) {
            g.push([modernFlag, flashAttnVal]);
          } else if (flashAttnVal.toLowerCase() !== "off") {
            add(["--diffusion-fa", "--fa"]);
          }
        }
      }
    }
  }
  if (p.offload_to_cpu) add(["--offload-to-cpu"]);
  if (p.clip_on_cpu) add(["--clip-on-cpu"]);
  if (p.vae_on_cpu) add(["--vae-on-cpu"]);
  if (p.vae_tiling) {
    add(["--vae-tiling"]);
    if (p.vae_tile_size > 0) add(["--vae-tile-size"], `${p.vae_tile_size}x${p.vae_tile_size}`);
    if (!extraFlags.has("--vae-tile-overlap")) {
      const overlap = typeof p.vae_tile_overlap === "number" && Number.isFinite(p.vae_tile_overlap) ? p.vae_tile_overlap : 0.125;
      addOptional(["--vae-tile-overlap"], overlap);
    }
  }
  if (p.weight_type) add(["--type"], p.weight_type);
  const normPrediction = normalizePrediction(p.prediction);
  if (normPrediction && !extraFlags.has("--prediction")) add(["--prediction"], normPrediction);
  const normVaeFormat = normalizeVaeFormat(p.vae_format);
  if (normVaeFormat && !extraFlags.has("--vae-format")) add(["--vae-format"], normVaeFormat);
  const normRng = normalizeRng(p.rng);
  if (normRng && !extraFlags.has("--rng")) add(["--rng"], normRng);
  const tensorRules = (p.tensor_type_rules || "").trim();
  if (tensorRules && !extraFlags.has("--tensor-type-rules")) add(["--tensor-type-rules"], tensorRules);
  if (!extraFlags.has("--conditioning-cache-size")) {
    const cacheSize = typeof p.conditioning_cache_size === "number" && Number.isFinite(p.conditioning_cache_size) ? Math.max(0, Math.round(p.conditioning_cache_size)) : 8;
    addOptional(["--conditioning-cache-size"], cacheSize);
  }
  if (!extraFlags.has("--batched-cfg")) {
    const batchedCfg = p.batched_cfg === "on" ? "on" : "off";
    addOptional(["--batched-cfg"], batchedCfg);
  }
  if (!extraFlags.has("--lora-apply-mode")) {
    const loraMode = normalizeLoraApplyMode(p.lora_apply_mode);
    if (loraMode === "auto") addOptional(["--lora-apply-mode"], loraMode);
    else add(["--lora-apply-mode"], loraMode);
  }
  if (p.threads > 0) add(["--threads", "-t"], p.threads);
  const strippedHexagon = [];
  for (const group of extraGroups) {
    const flag = (group[0] || "").toLowerCase();
    const joined = group.join(" ").toLowerCase();
    const isHexagonOnly = flag.includes("hexagon") || flag.includes("htp") || flag === "--cdsp" || (flag === "--backend" || flag === "--device" || flag === "-dev") && /hexagon|htp|cdsp/.test(joined);
    if (isHexagonOnly) {
      strippedHexagon.push(group[0]);
      continue;
    }
    if ((flag === "--attn-type" || flag === "--flash-attn") && group.length >= 2) {
      const guarded = sanitizeAttnTypeExpr(group[1], input.gpu, attnWarnings);
      g.push([group[0], guarded, ...group.slice(2)]);
      continue;
    }
    g.push(group);
  }
  const filtered = filterArgsByHelp(g, probe);
  const args = filtered.args;
  const droppedFlags = [...unsupported, ...filtered.droppedFlags, ...strippedHexagon];
  const warnings = [...attnWarnings];
  if (strippedHexagon.length > 0) {
    warnings.push(`PC CUDA \uACBD\uB85C\uC5D0\uC11C Android Hexagon \uC804\uC6A9 \uC635\uC158\uC744 \uC81C\uC678\uD588\uC2B5\uB2C8\uB2E4: ${[...new Set(strippedHexagon)].join(", ")}`);
  }
  if (droppedFlags.length > strippedHexagon.length) {
    const nonHex = [.../* @__PURE__ */ new Set([...unsupported, ...filtered.droppedFlags])];
    if (nonHex.length > 0) {
      warnings.push(`\uD604\uC7AC sd-server\uAC00 \uC9C0\uC6D0\uD558\uC9C0 \uC54A\uC544 \uC81C\uC678\uD55C \uC635\uC158: ${nonHex.join(", ")}`);
    }
  }
  return { args, warnings, droppedFlags };
}

// src/sdTokenizer.ts
import { closeSync as closeSync3, existsSync as existsSync14, fstatSync as fstatSync2, mkdirSync as mkdirSync9, openSync as openSync3, readFileSync as readFileSync7, readSync as readSync3, renameSync as renameSync8, rmSync as rmSync8, statSync as statSync11, writeFileSync as writeFileSync7 } from "node:fs";
import path14 from "node:path";
var QWEN35_PRE_REGEX = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
var QWEN35_HF_URL = "https://huggingface.co/Qwen/Qwen3.5-9B/resolve/main/tokenizer.json";
var GGUF_SCALAR_SIZE2 = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };
var MOSS_MODEL_RE = /\bmoss\b|moss[-_ ]?image/i;
var QWEN35_ENCODER_RE = /\bmoss\b|qwen[-_ .]?3[._-]?5/i;
var GgufReader = class {
  fd;
  fileSize;
  filePos = 0;
  buf = Buffer.alloc(0);
  off = 0;
  chunkSize = 4 * 1024 * 1024;
  constructor(filePath) {
    this.fd = openSync3(filePath, "r");
    this.fileSize = fstatSync2(this.fd).size;
  }
  close() {
    try {
      closeSync3(this.fd);
    } catch {
    }
  }
  ensure(n) {
    if (n < 0 || n > 128 * 1024 * 1024) throw new Error("GGUF \uD544\uB4DC \uD06C\uAE30 \uCD08\uACFC");
    if (this.buf.length - this.off >= n) return;
    const rem = this.buf.subarray(this.off);
    const need = Math.max(this.chunkSize, n - rem.length);
    const toRead = Math.min(need, this.fileSize - this.filePos);
    if (rem.length + toRead < n) throw new Error("GGUF EOF");
    const chunk = Buffer.alloc(toRead);
    const got = readSync3(this.fd, chunk, 0, toRead, this.filePos);
    this.filePos += got;
    this.buf = Buffer.concat([rem, chunk.subarray(0, got)]);
    this.off = 0;
    if (this.buf.length < n) throw new Error("GGUF EOF");
  }
  readBytes(n) {
    this.ensure(n);
    const slice = this.buf.subarray(this.off, this.off + n);
    this.off += n;
    return slice;
  }
  readU8() {
    this.ensure(1);
    const v = this.buf.readUInt8(this.off);
    this.off += 1;
    return v;
  }
  readU32() {
    this.ensure(4);
    const v = this.buf.readUInt32LE(this.off);
    this.off += 4;
    return v;
  }
  readI32() {
    this.ensure(4);
    const v = this.buf.readInt32LE(this.off);
    this.off += 4;
    return v;
  }
  readU64() {
    this.ensure(8);
    const v = Number(this.buf.readBigUInt64LE(this.off));
    this.off += 8;
    return v;
  }
  readString() {
    const len = this.readU64();
    if (len > 16 * 1024 * 1024) throw new Error("GGUF \uBB38\uC790\uC5F4 \uAE38\uC774 \uCD08\uACFC");
    this.ensure(len);
    const s = this.buf.toString("utf8", this.off, this.off + len);
    this.off += len;
    return s;
  }
  skip(n) {
    if (n <= 0) return;
    const avail = this.buf.length - this.off;
    if (n <= avail) {
      this.off += n;
      return;
    }
    this.filePos += n - avail;
    if (this.filePos > this.fileSize) throw new Error("GGUF EOF");
    this.buf = Buffer.alloc(0);
    this.off = 0;
  }
  skipValue(type) {
    if (type === 8) {
      this.skip(this.readU64());
      return;
    }
    if (type === 9) {
      const et = this.readU32();
      const count = this.readU64();
      const sz2 = GGUF_SCALAR_SIZE2[et];
      if (sz2) {
        this.skip(count * sz2);
      } else if (et === 8) {
        for (let i = 0; i < count; i += 1) this.skip(this.readU64());
      } else {
        throw new Error(`\uC9C0\uC6D0\uD558\uC9C0 \uC54A\uB294 GGUF \uBC30\uC5F4 \uD0C0\uC785: ${et}`);
      }
      return;
    }
    const sz = GGUF_SCALAR_SIZE2[type];
    if (!sz) throw new Error(`\uC9C0\uC6D0\uD558\uC9C0 \uC54A\uB294 GGUF \uD0C0\uC785: ${type}`);
    this.skip(sz);
  }
};
function isQwen35Gguf(filePath) {
  if (!filePath.toLowerCase().endsWith(".gguf") || !existsSync14(filePath)) return false;
  let r = null;
  try {
    if (statSync11(filePath).size < 64) return false;
    r = new GgufReader(filePath);
    if (r.readBytes(4).toString("utf8") !== "GGUF") return false;
    const ver = r.readU32();
    if (ver < 2 || ver > 3) return false;
    r.readU64();
    const nKv = Math.min(r.readU64(), 256);
    for (let i = 0; i < nKv; i += 1) {
      const key = r.readString();
      const type = r.readU32();
      if (type === 8 && (key === "general.architecture" || key === "tokenizer.ggml.pre")) {
        const val = r.readString().toLowerCase();
        if (val === "qwen35" || val.startsWith("qwen3.5") || val.startsWith("qwen35")) return true;
      } else {
        r.skipValue(type);
      }
    }
    return false;
  } catch {
    return false;
  } finally {
    r?.close();
  }
}
function extractQwen35TokenizerFromGguf(ggufPath, outPath) {
  if (!ggufPath.toLowerCase().endsWith(".gguf") || !existsSync14(ggufPath)) return false;
  let r = null;
  try {
    if (statSync11(ggufPath).size < 1024) return false;
    r = new GgufReader(ggufPath);
    if (r.readBytes(4).toString("utf8") !== "GGUF") return false;
    const ver = r.readU32();
    if (ver < 2 || ver > 3) return false;
    r.readU64();
    const nKv = r.readU64();
    let arch = "";
    let pre = "";
    let nfc = 1;
    let tokens = null;
    let tokenTypes = null;
    let merges = null;
    for (let i = 0; i < nKv; i += 1) {
      const key = r.readString();
      const type = r.readU32();
      if (type === 8 && (key === "general.architecture" || key === "tokenizer.ggml.pre")) {
        const val = r.readString();
        if (key === "general.architecture") arch = val.toLowerCase();
        else pre = val.toLowerCase();
      } else if (type === 9 && key === "tokenizer.ggml.tokens") {
        const et = r.readU32();
        const count = r.readU64();
        if (et !== 8 || count < 1e3) return false;
        tokens = new Array(count);
        for (let j = 0; j < count; j += 1) tokens[j] = r.readString();
      } else if (type === 9 && key === "tokenizer.ggml.merges") {
        const et = r.readU32();
        const count = r.readU64();
        if (et !== 8 || count < 1e3) return false;
        merges = new Array(count);
        for (let j = 0; j < count; j += 1) merges[j] = r.readString();
      } else if (type === 9 && key === "tokenizer.ggml.token_type") {
        const et = r.readU32();
        const count = r.readU64();
        if (et !== 5) {
          const sz = GGUF_SCALAR_SIZE2[et];
          if (sz) r.skip(count * sz);
          else return false;
        } else {
          tokenTypes = new Int32Array(count);
          for (let j = 0; j < count; j += 1) tokenTypes[j] = r.readI32();
        }
      } else if (key === "tokenizer.ggml.normalizer.nfc" && GGUF_SCALAR_SIZE2[type] === 1) {
        nfc = r.readU8();
      } else {
        r.skipValue(type);
      }
    }
    if (!tokens || !merges) return false;
    if (arch && pre && !arch.startsWith("qwen35") && !pre.startsWith("qwen35")) return false;
    const vocab = /* @__PURE__ */ Object.create(null);
    const added_tokens = [];
    for (let i = 0; i < tokens.length; i += 1) {
      const tt = tokenTypes ? tokenTypes[i] : 1;
      if (tt === 3 || tt === 4) {
        added_tokens.push({
          id: i,
          content: tokens[i],
          single_word: false,
          lstrip: false,
          rstrip: false,
          normalized: false,
          special: tt === 3
        });
      } else if (tt === 1) {
        vocab[tokens[i]] = i;
      }
    }
    if (Object.keys(vocab).length < 1e3) return false;
    const doc = {
      version: "1.0",
      truncation: null,
      padding: null,
      added_tokens,
      normalizer: nfc ? { type: "NFC" } : null,
      pre_tokenizer: {
        type: "Sequence",
        pretokenizers: [
          { type: "Split", pattern: { Regex: QWEN35_PRE_REGEX }, behavior: "Isolated", invert: false },
          { type: "ByteLevel", add_prefix_space: false, trim_offsets: true, use_regex: false }
        ]
      },
      post_processor: { type: "ByteLevel", add_prefix_space: false, trim_offsets: false, use_regex: false },
      decoder: { type: "ByteLevel", add_prefix_space: true, trim_offsets: true, use_regex: true },
      model: {
        type: "BPE",
        dropout: null,
        unk_token: null,
        continuing_subword_prefix: "",
        end_of_word_suffix: "",
        fuse_unk: false,
        byte_fallback: false,
        ignore_merges: false,
        vocab,
        merges: merges.map((m) => {
          const sp = m.indexOf(" ");
          return sp >= 0 ? [m.slice(0, sp), m.slice(sp + 1)] : m;
        })
      }
    };
    mkdirSync9(path14.dirname(outPath), { recursive: true });
    const tmp = `${outPath}.tmp.${process.pid}.${Date.now()}`;
    writeFileSync7(tmp, JSON.stringify(doc), "utf8");
    renameSync8(tmp, outPath);
    return true;
  } catch {
    return false;
  } finally {
    r?.close();
  }
}
function isValidQwen35TokenizerFile(filePath) {
  try {
    if (!existsSync14(filePath) || statSync11(filePath).size < 1024 * 1024) return false;
    const j = JSON.parse(readFileSync7(filePath, "utf8"));
    return j?.model?.type === "BPE" && Boolean(j.model.vocab) && Object.keys(j.model.vocab).length >= 2e5;
  } catch {
    return false;
  }
}
async function downloadQwen35Tokenizer(outPath, signal) {
  const ac = new AbortController();
  const timer = setTimeout(() => ac.abort(), 45e3);
  const onAbort = () => ac.abort();
  signal?.addEventListener("abort", onAbort, { once: true });
  const tmp = `${outPath}.dl.${process.pid}.${Date.now()}`;
  try {
    const res = await fetch(QWEN35_HF_URL, {
      headers: { "User-Agent": "rona-pc-server" },
      redirect: "follow",
      signal: ac.signal
    });
    if (!res.ok) return false;
    const text = await res.text();
    const parsed = JSON.parse(text);
    if (parsed?.model?.type !== "BPE" || !parsed.model.vocab || Object.keys(parsed.model.vocab).length < 2e5) {
      return false;
    }
    mkdirSync9(path14.dirname(outPath), { recursive: true });
    writeFileSync7(tmp, text, "utf8");
    renameSync8(tmp, outPath);
    return true;
  } catch {
    rmSync8(tmp, { force: true });
    return false;
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", onAbort);
  }
}
function needsQwen35Tokenizer(model, llmEncoder) {
  if (!llmEncoder) return false;
  const modelHay = `${model.displayName} ${model.filename} ${model.relativePath}`;
  if (MOSS_MODEL_RE.test(modelHay)) return true;
  const encHay = `${llmEncoder.displayName} ${llmEncoder.filename} ${llmEncoder.relativePath}`;
  if (QWEN35_ENCODER_RE.test(encHay)) return true;
  if (llmEncoder.absolutePath.toLowerCase().endsWith(".gguf") && isQwen35Gguf(llmEncoder.absolutePath)) return true;
  return false;
}
async function resolveAutoSdTokenizer(opts) {
  if (opts.extraArgs && /(?:^|\s)--tokenizer(?:\s|=|$)/.test(opts.extraArgs)) return {};
  if (!needsQwen35Tokenizer(opts.model, opts.llmEncoder)) return {};
  const jsonCandidates = opts.catalog.models.filter((m) => m.category === "text_encoders" && m.filename.toLowerCase().endsWith(".json")).sort((a, b) => {
    const score = (x) => (/qwen.*3[._-]?5|moss/i.test(x.filename) ? 2 : 0) + (/^tokenizer\.json$/i.test(x.filename) ? 1 : 0);
    return score(b) - score(a);
  });
  for (const cand of jsonCandidates) {
    if (isValidQwen35TokenizerFile(cand.absolutePath)) {
      return { path: cand.absolutePath };
    }
  }
  const cached = path14.join(opts.runtimeDir, "tokenizers", "qwen35-tokenizer.json");
  if (isValidQwen35TokenizerFile(cached)) {
    return { path: cached };
  }
  const ggufSources = [];
  if (opts.llmEncoder?.absolutePath.toLowerCase().endsWith(".gguf")) {
    ggufSources.push(opts.llmEncoder.absolutePath);
  }
  for (const m of opts.catalog.models) {
    if (m.category === "text_encoders" && m.absolutePath.toLowerCase().endsWith(".gguf") && !ggufSources.includes(m.absolutePath) && (QWEN35_ENCODER_RE.test(m.filename) || isQwen35Gguf(m.absolutePath))) {
      ggufSources.push(m.absolutePath);
    }
  }
  for (const src of ggufSources) {
    if (extractQwen35TokenizerFromGguf(src, cached)) {
      opts.log?.(`Qwen3.5 \uD1A0\uD06C\uB098\uC774\uC800\uB97C GGUF\uC5D0\uC11C \uC790\uB3D9 \uCD94\uCD9C\uD574 \uCE90\uC2DC\uD588\uC2B5\uB2C8\uB2E4: ${cached}`);
      return { path: cached };
    }
  }
  opts.log?.("MOSS-Image\uC6A9 Qwen3.5 tokenizer.json\uC744 \uB0B4\uB824\uBC1B\uC544 \uCE90\uC2DC\uD558\uB294 \uC911\uC785\uB2C8\uB2E4.");
  if (await downloadQwen35Tokenizer(cached, opts.signal)) {
    invalidateModelScanCache();
    opts.log?.(`Qwen3.5 \uD1A0\uD06C\uB098\uC774\uC800 \uC900\uBE44 \uC644\uB8CC: ${cached}`);
    return { path: cached };
  }
  return {
    warning: "MOSS-Image \uBAA8\uB378\uC5D0\uB294 Qwen3.5 tokenizer.json\uC774 \uD544\uC694\uD569\uB2C8\uB2E4. \uD14D\uC2A4\uD2B8 \uC778\uCF54\uB354 \uD3F4\uB354\uC5D0 tokenizer.json\uC744 \uB450\uAC70\uB098 \uB124\uD2B8\uC6CC\uD06C \uC5F0\uACB0\uC744 \uD655\uC778\uD574 \uC8FC\uC138\uC694."
  };
}

// src/vramManager.ts
var SD_SEED_MIN = 1;
var SD_SEED_MAX = 2147483647;
function resolveUniqueSdSeed(rawSeed, previousSeed) {
  const seedIn = Number(rawSeed);
  if (Number.isFinite(seedIn) && seedIn >= 0) {
    return Math.min(SD_SEED_MAX, Math.floor(seedIn));
  }
  const prev = typeof previousSeed === "number" && Number.isFinite(previousSeed) ? Math.floor(previousSeed) : null;
  let candidate = randomInt(SD_SEED_MIN, SD_SEED_MAX + 1);
  if (prev !== null && candidate === prev) {
    candidate = candidate >= SD_SEED_MAX ? SD_SEED_MIN : candidate + 1;
  }
  return candidate;
}
function buildSdcppGuidance(opts) {
  const guidanceObj = {
    txt_cfg: opts.cfgScale
  };
  if (opts.hasInputImage && typeof opts.imgCfg === "number" && Number.isFinite(opts.imgCfg)) {
    guidanceObj.img_cfg = opts.imgCfg;
  }
  if (typeof opts.distilledGuidance === "number" && Number.isFinite(opts.distilledGuidance)) {
    guidanceObj.distilled_guidance = opts.distilledGuidance;
  } else if (typeof opts.guidance === "number" && Number.isFinite(opts.guidance)) {
    guidanceObj.distilled_guidance = opts.guidance;
  }
  return guidanceObj;
}
var HttpError = class extends Error {
  status;
  code;
  constructor(status, message, code) {
    super(message);
    this.status = status;
    this.code = code;
  }
};
var STATE_LABELS = {
  IDLE: "\uB300\uAE30 \uC911",
  LLM_LOADING: "LLM \uB85C\uB4DC \uC911",
  LLM_READY: "LLM \uC900\uBE44\uB428",
  LLM_GENERATING: "LLM \uC751\uB2F5 \uC911",
  SD_LOADING: "\uC774\uBBF8\uC9C0 \uBAA8\uB378 \uB85C\uB4DC \uC911",
  SD_GENERATING: "\uC774\uBBF8\uC9C0 \uC0DD\uC131 \uC911",
  VIDEO_LOADING: "\uC601\uC0C1 \uBAA8\uB378 \uB85C\uB4DC \uC911",
  VIDEO_GENERATING: "\uC601\uC0C1 \uC0DD\uC131 \uC911",
  UNLOADING: "\uBA54\uBAA8\uB9AC \uC815\uB9AC \uC911"
};
function isSwaOrHybridLlamaModel(model) {
  const combined = `${model.gguf?.architecture || ""} ${model.filename || ""} ${model.displayName || ""}`.toLowerCase();
  return /gemma[-_.\s]?4|\bring\b|ring\d|\bswa\b/.test(combined);
}
function pruneSlotCacheDir(slotSaveDir, maxFiles = 2) {
  if (!slotSaveDir || !existsSync15(slotSaveDir)) return;
  try {
    const bins = readdirSync6(slotSaveDir, { withFileTypes: true }).filter((d) => d.isFile() && d.name.toLowerCase().endsWith(".bin")).map((d) => {
      const full = path15.join(slotSaveDir, d.name);
      let mtimeMs = 0;
      try {
        mtimeMs = statSync12(full).mtimeMs;
      } catch {
        mtimeMs = 0;
      }
      return { full, mtimeMs };
    }).sort((a, b) => b.mtimeMs - a.mtimeMs);
    for (let i = Math.max(0, maxFiles); i < bins.length; i += 1) {
      try {
        rmSync9(bins[i].full, { force: true });
      } catch {
      }
    }
  } catch {
  }
}
function normalizeSlashPath(p) {
  return p.replace(/\\/g, "/").replace(/\/+/g, "/").replace(/\/+$/, "");
}
function computeSdServerRootId(dirPath) {
  const norm = normalizeSlashPath(normalizeFsPath(dirPath));
  const key = process.platform === "win32" ? norm.toLowerCase() : norm;
  const bytes = Buffer.from(key, "utf8");
  let hash = 14695981039346656037n;
  const prime = 1099511628211n;
  const mask = 0xffffffffffffffffn;
  for (const b of bytes) {
    hash ^= BigInt(b);
    hash = hash * prime & mask;
  }
  return `@${hash.toString(16).padStart(16, "0")}`;
}
var INLINE_LORA_TAG_RE = /<lora:([^:>]+)(?::([+-]?\d+(?:\.\d+)?))?>/gi;
function extractInlinePromptLoraTags(prompt) {
  const raw = String(prompt || "");
  if (!raw || !/<lora:/i.test(raw)) {
    return { cleanedPrompt: raw.trim(), tags: [] };
  }
  const tags = [];
  const re = new RegExp(INLINE_LORA_TAG_RE.source, "gi");
  let m;
  while ((m = re.exec(raw)) !== null) {
    const name = String(m[1] || "").trim();
    const weight = m[2] !== void 0 ? Number(m[2]) : 1;
    if (name && Number.isFinite(weight) && weight !== 0) {
      tags.push({ name, weight });
    }
  }
  const cleanedPrompt = raw.replace(new RegExp(INLINE_LORA_TAG_RE.source, "gi"), "").replace(/(?:\s*,\s*){2,}/g, ", ").replace(/\s{2,}/g, " ").replace(/^[,\s]+|[,\s]+$/g, "").trim();
  return { cleanedPrompt, tags };
}
function normalizePcTaeDecodeMode(raw) {
  return typeof raw === "string" && raw.trim().toLowerCase() === "fast_decode" ? "fast_decode" : "preview_only";
}
function isPcTaeCandidate(entry) {
  const text = `${entry.relativePath} ${entry.filename} ${entry.displayName}`.toLowerCase();
  return /(?:^|[\s._\-/])(?:taesd|taef[12]|taew2(?:_1)?|taeqi2(?:_1)?|tiny_?klein\d*|tae)(?:$|[\s._\-/0-9])/i.test(text);
}
function resolveCatalogTaeRef(catalog, ref) {
  const trimmed = ref.trim();
  if (!trimmed) return null;
  const direct = resolveModelRef(catalog, trimmed, ["vae"]);
  if (direct) return direct;
  const base = path15.basename(trimmed.replace(/\\/g, "/")).toLowerCase();
  if (!base) return null;
  const baseNoExt = base.replace(/\.[^.]+$/, "");
  return catalog.models.find(
    (m) => m.category === "vae" && (m.filename.toLowerCase() === base || m.displayName.toLowerCase() === baseNoExt)
  ) ?? null;
}
function autoMatchFamilyTae(model, catalog, vae) {
  const modelText = [
    model.filename,
    model.relativePath,
    model.displayName,
    model.ontology?.architecture || "",
    model.ontology?.architectureLabel || ""
  ].join(" ").toLowerCase();
  const vaePool = catalog.models.filter(
    (m) => m.category === "vae" && m.id !== vae?.id && isPcTaeCandidate(m)
  );
  if (vaePool.length === 0) return null;
  const findByPatterns = (patterns) => {
    for (const re of patterns) {
      const hit = vaePool.find(
        (m) => re.test(`${m.relativePath} ${m.filename} ${m.displayName}`.toLowerCase())
      );
      if (hit) return hit;
    }
    return null;
  };
  if (/qwen[-_.\s]*image|anima/.test(modelText)) {
    return findByPatterns([/taeqi2[_.-]?1/, /taew2[_.-]?1/, /taeqi/]);
  }
  if (/\bwan\b|wan2|wan[-_.\s]?2/.test(modelText)) {
    return findByPatterns([/taew2[_.-]?1/, /taeqi2[_.-]?1/, /taew2/]);
  }
  if (/klein/.test(modelText)) {
    return findByPatterns([/tiny[_.-]?klein3/, /tiny[_.-]?klein/, /taef2/, /taef1/]);
  }
  if (/flux2|flux[-_.\s]?2|moss/.test(modelText)) {
    return findByPatterns([/tiny[_.-]?klein3/, /taef2/, /taef1/]);
  }
  if (/flux|chroma|z[-_.\s]?image|lumina/.test(modelText)) {
    return findByPatterns([/taef2/, /taef1/, /tiny[_.-]?klein3/]);
  }
  if (/sd3|stable[-_.\s]?diffusion[-_.\s]?3/.test(modelText)) {
    return findByPatterns([/taesd3/]);
  }
  if (/sdxl|pony|illustrious|noobai/.test(modelText)) {
    return findByPatterns([/taesdxl/]);
  }
  return null;
}
var SDCPP_SUPPORTED_CACHE_MODES = /* @__PURE__ */ new Set([
  "disabled",
  "easycache",
  "ucache",
  "dbcache",
  "taylorseer",
  "cache-dit",
  "spectrum"
]);
var SDCPP_LOW_STEP_CACHE_LIMIT = 8;
function normalizePcStepCacheMode(raw) {
  const clean = typeof raw === "string" ? raw.trim().toLowerCase() : "";
  if (!clean || clean === "default") return "";
  if (clean === "cache_dit") return "cache-dit";
  return SDCPP_SUPPORTED_CACHE_MODES.has(clean) ? clean : "";
}
function fmtOptNum(v) {
  return String(Number(v.toFixed(6)));
}
function normOptRatio(raw) {
  const n = typeof raw === "number" ? raw : typeof raw === "string" && raw.trim() !== "" ? Number(raw) : NaN;
  if (!Number.isFinite(n) || n < 0) return void 0;
  if (n <= 1) return n;
  if (n <= 100) return n / 100;
  return void 0;
}
function numVal(raw) {
  const n = typeof raw === "number" ? raw : typeof raw === "string" && raw.trim() !== "" ? Number(raw) : NaN;
  return Number.isFinite(n) ? n : void 0;
}
function serializePcStepCacheOption(sc, mode) {
  if (!mode || mode === "disabled") return void 0;
  const explicit = typeof sc.cache_option === "string" && sc.cache_option.trim() ? sc.cache_option.trim() : typeof sc.cacheOption === "string" && sc.cacheOption.trim() ? sc.cacheOption.trim() : "";
  if (explicit) return explicit;
  const parts = [];
  if (mode === "easycache" || mode === "ucache") {
    const threshold = numVal(sc.reuseThreshold ?? sc.reuse_threshold ?? sc.threshold);
    if (threshold !== void 0 && threshold >= 0) parts.push(`threshold=${fmtOptNum(threshold)}`);
    const rawStart = normOptRatio(sc.startPercent ?? sc.start_percent ?? sc.start);
    const rawEnd = normOptRatio(sc.endPercent ?? sc.end_percent ?? sc.end);
    const start = rawStart !== void 0 && rawStart >= 0 && rawStart < 1 ? rawStart : void 0;
    const end = rawEnd !== void 0 && rawEnd > 0 && rawEnd <= 1 ? rawEnd : void 0;
    if (start !== void 0 && end !== void 0) {
      if (start < end) {
        parts.push(`start=${fmtOptNum(start)}`);
        parts.push(`end=${fmtOptNum(end)}`);
      }
    } else if (start !== void 0) {
      parts.push(`start=${fmtOptNum(start)}`);
    } else if (end !== void 0) {
      parts.push(`end=${fmtOptNum(end)}`);
    }
    const decay = numVal(sc.errorDecayRate ?? sc.error_decay_rate ?? sc.decay);
    if (decay !== void 0 && decay >= 0) parts.push(`decay=${fmtOptNum(decay)}`);
    const relative = numVal(sc.relativeL1Threshold ?? sc.relative_l1_threshold ?? sc.relative);
    if (relative !== void 0 && relative >= 0) parts.push(`relative=${fmtOptNum(relative)}`);
  } else if (mode === "dbcache" || mode === "taylorseer" || mode === "cache-dit") {
    const fn = numVal(sc.fnComputeBlocks ?? sc.fn_compute_blocks ?? sc.Fn);
    if (fn !== void 0 && fn >= 0) parts.push(`Fn=${Math.round(fn)}`);
    const bn = numVal(sc.bnComputeBlocks ?? sc.bn_compute_blocks ?? sc.Bn);
    if (bn !== void 0 && bn >= 0) parts.push(`Bn=${Math.round(bn)}`);
    const threshold = numVal(sc.residualDiffThreshold ?? sc.residual_diff_threshold ?? sc.threshold);
    if (threshold !== void 0 && threshold >= 0) parts.push(`threshold=${fmtOptNum(threshold)}`);
    const warmup = numVal(sc.maxWarmupSteps ?? sc.max_warmup_steps ?? sc.warmup);
    if (warmup !== void 0 && warmup >= 0) parts.push(`warmup=${Math.round(warmup)}`);
  } else if (mode === "spectrum") {
    const w = numVal(sc.spectrumW ?? sc.spectrum_w ?? sc.w);
    if (w !== void 0) parts.push(`w=${fmtOptNum(w)}`);
    const m = numVal(sc.spectrumM ?? sc.spectrum_m ?? sc.m);
    if (m !== void 0 && m >= 0) parts.push(`m=${Math.round(m)}`);
    const lam = numVal(sc.spectrumLam ?? sc.spectrum_lam ?? sc.lam);
    if (lam !== void 0) parts.push(`lam=${fmtOptNum(lam)}`);
    const win = numVal(sc.spectrumWindow ?? sc.spectrum_window ?? sc.window);
    if (win !== void 0 && win >= 0) parts.push(`window=${Math.round(win)}`);
    const flex = numVal(sc.spectrumFlex ?? sc.spectrum_flex ?? sc.flex);
    if (flex !== void 0) parts.push(`flex=${fmtOptNum(flex)}`);
    const warmup = numVal(sc.maxWarmupSteps ?? sc.max_warmup_steps ?? sc.warmup);
    if (warmup !== void 0 && warmup >= 0) parts.push(`warmup=${Math.round(warmup)}`);
    const stop = normOptRatio(sc.spectrumStopPercent ?? sc.spectrum_stop_percent ?? sc.stop);
    if (stop !== void 0 && stop > 0 && stop <= 1) parts.push(`stop=${fmtOptNum(stop)}`);
  }
  return parts.length > 0 ? parts.join(",") : void 0;
}
var QWEN_IMAGE_2_1_TURBO_CUSTOM_SIGMAS = Object.freeze([
  1,
  0.978453,
  0.95418,
  0.926626,
  0.89508,
  0.845148,
  0.704534,
  0.414568,
  0
]);
function isBackslashEscaped(str2, index) {
  let count = 0;
  for (let i = index - 1; i >= 0 && str2[i] === "\\"; i--) {
    count++;
  }
  return count % 2 === 1;
}
function sanitizeSdCppPromptAttention(prompt) {
  const src = typeof prompt === "string" ? prompt : String(prompt ?? "");
  if (!src || !src.includes("(") || !src.includes(":")) return src;
  const openStack = [];
  const escapePositions = /* @__PURE__ */ new Set();
  for (let i = 0; i < src.length; i++) {
    const ch = src[i];
    if (ch === "\\") {
      i++;
      continue;
    }
    if (ch === "(") {
      openStack.push(i);
    } else if (ch === ")") {
      if (openStack.length === 0) continue;
      const openIdx = openStack.pop();
      const inner = src.slice(openIdx + 1, i);
      const tailMatch = /:(\s*)([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*$/.exec(inner);
      if (!tailMatch) continue;
      const colonIdx = tailMatch.index;
      if (isBackslashEscaped(inner, colonIdx)) continue;
      const beforeColon = inner.slice(0, colonIdx);
      const wsAfterColon = tailMatch[1] || "";
      const weight = Number(tailMatch[2]);
      const isNumericRatioOrTime = /(?:^|[^A-Za-z0-9_])\d+(?:\.\d+)?\s*$/.test(beforeColon);
      const hasSpaceAfterColon = wsAfterColon.length > 0;
      const isOutOfSafeWeightRange = !Number.isFinite(weight) || weight < 0 || weight > 5;
      const hasEmptySubject = beforeColon.trim().length === 0;
      if (isNumericRatioOrTime || hasSpaceAfterColon || isOutOfSafeWeightRange || hasEmptySubject) {
        escapePositions.add(openIdx);
        escapePositions.add(i);
      }
    }
  }
  if (escapePositions.size === 0) return src;
  let out = "";
  for (let i = 0; i < src.length; i++) {
    out += escapePositions.has(i) ? `\\${src[i]}` : src[i];
  }
  return out;
}
function isQwenImage21TurboModelName(name) {
  const raw = String(name || "").toLowerCase();
  if (!raw) return false;
  if (/qwen[-_.\s]?image[-_.\s]?2[._-]?1[-_.\s]?turbo/.test(raw)) return true;
  const norm = raw.replace(/[-_/\\]+/g, " ");
  const hasQwen = /\bqwen/.test(norm);
  const has21 = /(?:^|[^0-9])2[.\s]1(?:[^0-9]|$)/.test(norm);
  const hasTurbo = /\bturbo\b/.test(norm);
  return hasQwen && has21 && hasTurbo;
}
function isFlowMatchingDitModelName(name) {
  const raw = String(name || "").toLowerCase();
  if (!raw) return false;
  if (/\b(sdxl|sd15|sd1\.5|illustrious|noobai|pony)\b/i.test(raw)) return false;
  return /\b(flux|moss|qwen|anima|z[_-]?image|sd3(?:\.5)?|wan|chroma|dit|lumina|hidream)\b/i.test(
    raw.replace(/[_\-./\\]+/g, " ")
  );
}
function computeAdaptiveDitFlowShift(width, height) {
  const safeW = Number.isFinite(width) && width > 0 ? width : 1024;
  const safeH = Number.isFinite(height) && height > 0 ? height : 1024;
  const seqLen = Math.max(64, Math.round(safeW / 16) * Math.round(safeH / 16));
  const baseSeq = 256;
  const maxSeq = 4096;
  const baseShift = 0.5;
  const maxShift = 1.15;
  const slope = (maxShift - baseShift) / (maxSeq - baseSeq);
  const raw = baseShift + (seqLen - baseSeq) * slope;
  const clamped = Math.min(1.35, Math.max(0.5, raw));
  return Number(clamped.toFixed(4));
}
function parseCustomSigmasList(raw) {
  if (typeof raw === "string" && raw.trim()) {
    const normalizedPreset = raw.trim().toLowerCase().replace(/[\s_]+/g, "-");
    if (normalizedPreset === "qwen-image-2.1-turbo" || normalizedPreset === "qwen-image-2-1-turbo") {
      return [...QWEN_IMAGE_2_1_TURBO_CUSTOM_SIGMAS];
    }
  }
  const nums = parseNumberList(raw, false);
  return nums && nums.length >= 2 ? nums : void 0;
}
function parseNumberList(raw, integersOnly = false) {
  if (Array.isArray(raw)) {
    const nums = raw.map((v) => Number(v)).filter((n) => Number.isFinite(n) && n >= 0 && (!integersOnly || Number.isInteger(n)));
    return nums.length > 0 ? nums : void 0;
  }
  if (typeof raw === "string" && raw.trim()) {
    const nums = raw.trim().split(/[,\s]+/).map((s) => Number(s.trim())).filter((n) => Number.isFinite(n) && n >= 0 && (!integersOnly || Number.isInteger(n)));
    return nums.length > 0 ? nums : void 0;
  }
  return void 0;
}
var BUILTIN_HIRES_UPSCALERS = {
  lanczos: "Lanczos",
  nearest: "Nearest",
  latent: "Latent",
  "latent (nearest)": "Latent (nearest)",
  "latent (nearest-exact)": "Latent (nearest-exact)",
  "latent (antialiased)": "Latent (antialiased)",
  "latent (bicubic)": "Latent (bicubic)",
  "latent (bicubic antialiased)": "Latent (bicubic antialiased)"
};
var NON_MODEL_CAP_UPSCALER_RE = /^(none|null|off|disabled|default|model|lanczos|nearest|bilinear|bicubic|latent(\s*\(.*\))?)$/i;
var INVALID_DIFFUSION_NON_UPSCALER_RE = /^(?:diffusion_pytorch_model|pytorch_model|model|unet|vae|ae|taesd|clip[_-]?[lg]?|t5[_-]?xxl|lora|adapter_model)(?:[._-].*)?$/i;
function isNonModelCapabilityUpscalerName(raw) {
  const trimmed = String(raw || "").trim();
  if (!trimmed) return true;
  if (NON_MODEL_CAP_UPSCALER_RE.test(trimmed)) return true;
  const stem = stripFileExt(trimmed);
  if (!stem || NON_MODEL_CAP_UPSCALER_RE.test(stem)) return true;
  if (INVALID_DIFFUSION_NON_UPSCALER_RE.test(stem)) return true;
  return false;
}
function stripFileExt(nameOrPath) {
  const base = nameOrPath.split(/[\\/]/).pop() || nameOrPath;
  return base.replace(/\.(safetensors|gguf|ckpt|pt|pth|bin|sft)$/i, "").trim() || base;
}
function inferUpscalerNativeScale(nameOrPath) {
  const s = String(nameOrPath || "").toLowerCase();
  if (/(?:^|[^0-9])(2x|x2)(?:[^0-9]|$)/.test(s)) return 2;
  if (/(?:^|[^0-9])(8x|x8)(?:[^0-9]|$)/.test(s)) return 8;
  return 4;
}
function resolveHiresUpscalerName(raw, catalog, mountedEntries) {
  const fallback = "Latent (bicubic antialiased)";
  const clean = (raw || "").trim();
  const cleanLow = clean.toLowerCase();
  if (!clean || cleanLow === "default" || cleanLow === "none" || cleanLow === "null" || cleanLow === "off" || cleanLow === "disabled") {
    return "";
  }
  const builtin = BUILTIN_HIRES_UPSCALERS[cleanLow];
  if (builtin) return builtin;
  if (isNonModelCapabilityUpscalerName(clean)) {
    return mountedEntries.length > 0 ? mountedEntries[0].stem : fallback;
  }
  const wantStem = stripFileExt(clean).toLowerCase();
  const wantLow = clean.toLowerCase();
  const mountedHit = mountedEntries.find(
    (m) => m.entry.id === clean || m.stem.toLowerCase() === wantStem || m.fileName.toLowerCase() === wantLow || m.entry.displayName.toLowerCase() === wantStem || m.entry.filename.toLowerCase() === wantLow
  );
  if (mountedHit) return mountedHit.stem;
  const catHit = resolveModelRef(catalog, clean, ["upscalers"]);
  if (catHit && !isNonModelCapabilityUpscalerName(catHit.filename)) {
    const stem = stripFileExt(catHit.filename);
    if (stem && !/[\\/]/.test(stem) && !/\.[a-z0-9]{2,12}$/i.test(stem)) return stem;
  }
  if (mountedEntries.length > 0) return mountedEntries[0].stem;
  return fallback;
}
function stripRedundantLoraTags(prompt, entries) {
  if (!prompt || entries.length === 0 || !/<lora:/i.test(prompt)) return prompt.trim();
  const keys = /* @__PURE__ */ new Set();
  const addKey = (raw) => {
    const clean = normalizeSlashPath(raw.trim()).replace(/^(?:\.\/)+/, "").toLowerCase();
    if (!clean) return;
    keys.add(clean);
    const noExt = clean.replace(/\.[^/.]+$/, "");
    if (noExt) keys.add(noExt);
    const base = clean.split("/").pop() || "";
    if (base) {
      keys.add(base);
      const baseNoExt = base.replace(/\.[^/.]+$/, "");
      if (baseNoExt) keys.add(baseNoExt);
    }
  };
  for (const e of entries) {
    addKey(e.displayName);
    addKey(e.filename);
    addKey(e.relativePath);
  }
  const cleaned = prompt.replace(/<lora:([^:>]+):[^>]*>/gi, (full, rawName) => {
    const norm = normalizeSlashPath(String(rawName || "").trim()).replace(/^(?:\.\/)+/, "").toLowerCase();
    const normNoExt = norm.replace(/\.[^/.]+$/, "");
    return keys.has(norm) || keys.has(normNoExt) ? "" : full;
  });
  return cleaned.replace(/\s*,\s*,+/g, ", ").replace(/\s{2,}/g, " ").replace(/^,\s*|\s*,$/g, "").trim();
}
var sleep = (ms) => new Promise((r) => setTimeout(r, ms));
function findFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.once("error", reject);
    srv.listen(0, "127.0.0.1", () => {
      const addr = srv.address();
      const port = typeof addr === "object" && addr ? addr.port : 0;
      srv.close(() => resolve(port));
    });
  });
}
function httpRequest(opts) {
  return new Promise((resolve, reject) => {
    if (opts.signal?.aborted) {
      reject(new DOMException("Aborted", "AbortError"));
      return;
    }
    const payload = opts.body === void 0 ? void 0 : Buffer.from(JSON.stringify(opts.body));
    const req = http.request(
      {
        host: "127.0.0.1",
        port: opts.port,
        method: opts.method,
        path: opts.path,
        agent: false,
        headers: payload ? { "Content-Type": "application/json", "Content-Length": payload.length } : {},
        ...opts.timeoutMs !== void 0 ? { timeout: opts.timeoutMs } : {}
      },
      (res) => {
        const chunks = [];
        res.on("data", (c) => chunks.push(c));
        res.on("end", () => resolve({ status: res.statusCode || 0, text: Buffer.concat(chunks).toString("utf8") }));
        res.on("error", reject);
      }
    );
    req.setTimeout(opts.timeoutMs ?? 0);
    const onAbort = () => req.destroy(new DOMException("Aborted", "AbortError"));
    opts.signal?.addEventListener("abort", onAbort, { once: true });
    req.on("timeout", () => req.destroy(new Error("\uC694\uCCAD \uC2DC\uAC04\uC774 \uCD08\uACFC\uB418\uC5C8\uC2B5\uB2C8\uB2E4.")));
    req.on("error", (err) => {
      opts.signal?.removeEventListener("abort", onAbort);
      reject(err);
    });
    req.on("close", () => opts.signal?.removeEventListener("abort", onAbort));
    if (payload) req.write(payload);
    req.end();
  });
}
function tcpReady(port) {
  return new Promise((resolve) => {
    const s = net.connect({ host: "127.0.0.1", port });
    s.once("connect", () => {
      s.destroy();
      resolve(true);
    });
    s.once("error", () => resolve(false));
    s.setTimeout(1500, () => {
      s.destroy();
      resolve(false);
    });
  });
}
var VramManager = class extends EventEmitter {
  constructor(deps) {
    super();
    this.deps = deps;
  }
  state = "IDLE";
  mutexTail = Promise.resolve();
  llm = null;
  parkedBmoe = null;
  parkedBmoeIdleTimer = null;
  parkedBmoeIdleDeadline = 0;
  preloadInFlight = null;
  sd = null;
  video = null;
  sdTimer = null;
  sdResidentUntil = 0;
  idleTimer = null;
  idleDeadline = 0;
  current = null;
  activeRequests = 0;
  lastLlmWarnings = [];
  lastSdWarnings = [];
  lastLlmLogs = [];
  lastSdLogs = [];
  lastLlmEngineKind = "llama";
  lastLlmActiveBackend = "";
  lastLlmRoutingReason = "";
  lastRandomSeed = null;
  jobs = /* @__PURE__ */ new Map();
  videoJobs = /* @__PURE__ */ new Map();
  // ───────────── 기본 유틸 ─────────────
  log(msg) {
    this.deps.log?.(msg);
  }
  pushLlmLog(line2) {
    const t = line2.trim();
    if (!t) return;
    this.lastLlmLogs.push(t);
    if (this.lastLlmLogs.length > 400) this.lastLlmLogs.shift();
  }
  pushSdLog(line2) {
    const t = line2.trim();
    if (!t) return;
    this.lastSdLogs.push(t);
    if (this.lastSdLogs.length > 400) this.lastSdLogs.shift();
  }
  setState(next) {
    if (this.state === next) return;
    this.state = next;
    this.emit("state", next);
    this.log(`\uC0C1\uD0DC: ${next} (${STATE_LABELS[next]})`);
  }
  acquire() {
    let release;
    const next = new Promise((r) => {
      release = r;
    });
    const prev = this.mutexTail;
    this.mutexTail = prev.then(() => next);
    return prev.then(() => release);
  }
  spawnManaged(opts) {
    const child = spawn5(opts.binary, [...opts.prefixArgs, ...opts.args], {
      env: opts.env,
      windowsHide: true,
      stdio: ["ignore", "pipe", "pipe"],
      cwd: path15.dirname(opts.binary)
    });
    let resolveExit;
    const exitPromise = new Promise((r) => {
      resolveExit = r;
    });
    const proc = {
      kind: opts.kind,
      engineKind: opts.engineKind,
      child,
      pid: child.pid || 0,
      port: opts.port,
      key: opts.key,
      args: [...opts.args],
      modelId: opts.modelId,
      modelName: opts.modelName,
      startedAt: Date.now(),
      logs: [],
      exited: false,
      exitPromise,
      lineListeners: /* @__PURE__ */ new Set()
    };
    const onData = (buf) => {
      for (const line2 of buf.toString("utf8").split(/[\r\n]+/)) {
        const t = line2.trim();
        if (!t) continue;
        proc.logs.push(t);
        if (proc.logs.length > 400) proc.logs.shift();
        if (opts.kind === "llm") this.pushLlmLog(t);
        if (opts.kind === "sd") this.pushSdLog(t);
        for (const l of proc.lineListeners) l(t);
      }
    };
    child.stdout?.on("data", onData);
    child.stderr?.on("data", onData);
    child.once("error", (err) => {
      const errLine = `\uD504\uB85C\uC138\uC2A4 \uC624\uB958: ${err.message}`;
      proc.logs.push(errLine);
      if (opts.kind === "llm") this.pushLlmLog(errLine);
      if (opts.kind === "sd") this.pushSdLog(errLine);
      if (!proc.exited) {
        proc.exited = true;
        resolveExit();
      }
    });
    child.once("exit", () => {
      proc.exited = true;
      resolveExit();
    });
    return proc;
  }
  async stopProc(proc) {
    if (!proc || proc.exited) return;
    const waitExit = async (ms) => {
      await Promise.race([proc.exitPromise, sleep(ms)]);
      return proc.exited;
    };
    if (process.platform === "win32" && proc.pid) {
      await new Promise((resolve) => {
        execFile7("taskkill", ["/PID", String(proc.pid), "/T", "/F"], { windowsHide: true }, () => resolve());
      });
      if (await waitExit(3e3)) return;
      try {
        proc.child.kill();
      } catch {
      }
      await waitExit(5e3);
      return;
    }
    try {
      proc.child.kill("SIGTERM");
    } catch {
    }
    if (await waitExit(3e3)) return;
    try {
      proc.child.kill("SIGKILL");
    } catch {
    }
    await waitExit(5e3);
  }
  tail(proc, n = 8) {
    return proc.logs.slice(-n).join("\n");
  }
  async waitReady(proc, check, timeoutMs, signal, label) {
    const start = Date.now();
    for (; ; ) {
      if (signal.aborted) throw new DOMException("Aborted", "AbortError");
      if (proc.exited) throw new Error(`${label} \uD504\uB85C\uC138\uC2A4\uAC00 \uC2DC\uC791 \uC911 \uC885\uB8CC\uB418\uC5C8\uC2B5\uB2C8\uB2E4.
${this.tail(proc)}`);
      if (await check()) return;
      if (Date.now() - start > timeoutMs) throw new Error(`${label} \uB85C\uB4DC \uC2DC\uAC04\uC774 \uCD08\uACFC\uB418\uC5C8\uC2B5\uB2C8\uB2E4.`);
      await sleep(250);
    }
  }
  llmBinary() {
    const cfg = this.deps.getConfig();
    const rt = this.deps.getRuntime();
    const binary = cfg.llama_binary_path || rt.llamaServerPath;
    if (!binary || !existsSync15(binary)) {
      throw new HttpError(503, "llama-server\uB97C \uCC3E\uC744 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4. \uC124\uC815 \uD654\uBA74\uC5D0\uC11C [\uB7F0\uD0C0\uC784 \uC900\uBE44]\uB97C \uBA3C\uC800 \uC2E4\uD589\uD574 \uC8FC\uC138\uC694.");
    }
    return { binary, prefix: cfg.llama_binary_prefix_args, env: buildRuntimeEnv(process.env, rt, binary) };
  }
  bmoeBinary() {
    const cfg = this.deps.getConfig();
    const rt = this.deps.getRuntime();
    const binary = cfg.bmoe_binary_path || rt.bmoeServerPath;
    if (!binary || !existsSync15(binary)) return null;
    return { binary, prefix: cfg.bmoe_binary_prefix_args ?? [], env: buildRuntimeEnv(process.env, rt, binary) };
  }
  sdBinary() {
    const cfg = this.deps.getConfig();
    const rt = this.deps.getRuntime();
    const binary = cfg.sd_binary_path || rt.sdServerPath;
    if (!binary || !existsSync15(binary)) {
      throw new HttpError(503, "sd-server\uB97C \uCC3E\uC744 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4. \uC124\uC815 \uD654\uBA74\uC5D0\uC11C [\uB7F0\uD0C0\uC784 \uC900\uBE44]\uB97C \uBA3C\uC800 \uC2E4\uD589\uD574 \uC8FC\uC138\uC694.");
    }
    return { binary, prefix: cfg.sd_binary_prefix_args, env: buildRuntimeEnv(process.env, rt, binary) };
  }
  // ───────────── LLM ─────────────
  resolveLlmModel(ref) {
    const catalog = this.deps.getCatalog();
    if (ref && ref.trim()) {
      const hit = resolveModelRef(catalog, ref, ["llm"]);
      if (!hit) throw new HttpError(404, `LLM \uBAA8\uB378\uC744 \uCC3E\uC744 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4: ${ref}`);
      return hit;
    }
    if (this.llm && !this.llm.exited) {
      const resident = catalog.models.find((m) => m.id === this.llm?.modelId);
      if (resident) return resident;
    }
    const first = catalog.models.find((m) => m.category === "llm");
    if (!first) throw new HttpError(404, "\uC0AC\uC6A9\uD560 \uC218 \uC788\uB294 LLM \uBAA8\uB378\uC774 \uC5C6\uC2B5\uB2C8\uB2E4. \uBAA8\uB378 \uD3F4\uB354\uB97C \uC124\uC815\uD574 \uC8FC\uC138\uC694.");
    return first;
  }
  llmPresetFor(model) {
    const store = this.deps.getPresets();
    return store.llm[model.id] ?? store.llm_default;
  }
  clearIdleTimer() {
    if (this.idleTimer) clearTimeout(this.idleTimer);
    this.idleTimer = null;
    this.idleDeadline = 0;
  }
  clearParkedBmoeIdleTimer() {
    if (this.parkedBmoeIdleTimer) clearTimeout(this.parkedBmoeIdleTimer);
    this.parkedBmoeIdleTimer = null;
    this.parkedBmoeIdleDeadline = 0;
  }
  scheduleParkedBmoeIdle() {
    this.clearParkedBmoeIdleTimer();
    const sec = this.deps.getConfig().llm_idle_timeout_sec;
    if (sec < 0 || !this.parkedBmoe || this.parkedBmoe.exited) return;
    const ms = Math.max(200, Math.round(sec * 1e3));
    this.parkedBmoeIdleDeadline = Date.now() + ms;
    this.parkedBmoeIdleTimer = setTimeout(() => void this.idleTerminateParkedBmoe(), ms);
  }
  async idleTerminateParkedBmoe() {
    const release = await this.acquire();
    try {
      if (!this.parkedBmoe) return;
      if (this.current || this.hasQueuedOrRunningSdWork() || this.hasActiveVideoWork()) return;
      const remain = this.parkedBmoeIdleDeadline - Date.now();
      if (remain > 50) {
        if (this.parkedBmoeIdleTimer) clearTimeout(this.parkedBmoeIdleTimer);
        this.parkedBmoeIdleTimer = setTimeout(() => void this.idleTerminateParkedBmoe(), remain);
        return;
      }
      this.clearParkedBmoeIdleTimer();
      const parked = this.parkedBmoe;
      this.parkedBmoe = null;
      await this.stopProc(parked);
      this.log("[bmoe] \uC720\uD734 \uC2DC\uAC04 \uACBD\uACFC \u2014 \uB300\uAE30 \uC911\uC778 bmoe-server \uD504\uB85C\uC138\uC2A4 \uC885\uB8CC");
    } finally {
      release();
    }
  }
  abortPreloadIfActive() {
    if (this.preloadInFlight && !this.preloadInFlight.ac.signal.aborted) {
      this.preloadInFlight.ac.abort();
    }
  }
  hasQueuedOrRunningSdWork() {
    if (this.state === "SD_LOADING" || this.state === "SD_GENERATING") return true;
    for (const r of this.jobs.values()) {
      if (r.job.status === "queued" || r.job.status === "running") return true;
    }
    return false;
  }
  async tryParkBmoeDaemon(proc) {
    if (proc.exited) return false;
    try {
      const unloadRes = await httpRequest({
        port: proc.port,
        method: "POST",
        path: "/api/session/unload",
        body: {},
        timeoutMs: 1e4
      });
      if (unloadRes.status < 200 || unloadRes.status >= 300) {
        this.log(`[bmoe] session/unload \uC751\uB2F5 \uC624\uB958(${unloadRes.status}) \u2014 \uD504\uB85C\uC138\uC2A4 \uC885\uB8CC \uD3F4\uBC31`);
        return false;
      }
      for (let attempt = 0; attempt < 5; attempt += 1) {
        if (proc.exited) return false;
        try {
          const infoRes = await httpRequest({
            port: proc.port,
            method: "GET",
            path: "/api/info",
            timeoutMs: 3e3
          });
          if (infoRes.status >= 200 && infoRes.status < 300) {
            const parsed = JSON.parse(infoRes.text);
            if (String(parsed?.state || "").toLowerCase() === "empty") {
              this.log(`[bmoe] session/unload \uC644\uB8CC(state=empty) \u2014 \uBE48 \uB370\uBAAC \uB300\uAE30 \uBCF4\uAD00 (pid=${proc.pid})`);
              return true;
            }
          }
        } catch {
        }
        if (attempt < 4) await sleep(150);
      }
      this.log("[bmoe] /api/info state=empty \uBBF8\uD655\uC778 \u2014 \uD504\uB85C\uC138\uC2A4 \uC885\uB8CC \uD3F4\uBC31");
      return false;
    } catch (err) {
      this.log(`[bmoe] session/unload \uC2E4\uD328(${err instanceof Error ? err.message : String(err)}) \u2014 \uD504\uB85C\uC138\uC2A4 \uC885\uB8CC \uD3F4\uBC31`);
      return false;
    }
  }
  async tryRestoreParkedBmoe(proc, model, timeoutMs, signal) {
    if (proc.exited) return false;
    const norm = (v) => typeof v === "string" ? normalizeSlashPath(v.trim()).toLowerCase() : "";
    const targetAbs = norm(model.absolutePath);
    const targetBase = path15.basename(targetAbs);
    const waitHealth = () => this.waitReady(
      proc,
      async () => {
        try {
          const r = await httpRequest({ port: proc.port, method: "GET", path: "/health", timeoutMs: 3e3 });
          return r.status === 200;
        } catch {
          return false;
        }
      },
      timeoutMs,
      signal,
      "BigMoeOnEdge"
    );
    try {
      const runsRes = await httpRequest({
        port: proc.port,
        method: "GET",
        path: "/api/runs",
        signal,
        timeoutMs: 5e3
      });
      if (runsRes.status >= 200 && runsRes.status < 300) {
        const parsed = JSON.parse(runsRes.text);
        const list = Array.isArray(parsed) ? parsed : Array.isArray(parsed?.runs) ? parsed.runs : [];
        const loadable = list.filter((r) => r && r.loadable === true && r.id !== void 0 && r.id !== null);
        const matchesModel = (r) => {
          const candidates = [r.model, r.model_path, r.modelPath, r.filename, r.name].map(norm).filter(Boolean);
          if (candidates.length === 0) return false;
          return candidates.some((c) => c === targetAbs || c === targetBase || c.endsWith(`/${targetBase}`));
        };
        const matched = loadable.filter(matchesModel);
        const pool = matched.length > 0 ? matched : loadable.filter((r) => !r.model && !r.model_path && !r.modelPath);
        if (pool.length > 0) {
          const score = (r, idx) => {
            const ts = Number(r.updated_at ?? r.created_at ?? r.timestamp ?? 0);
            return Number.isFinite(ts) && ts > 0 ? ts : idx;
          };
          let best = pool[0];
          let bestScore = score(best, 0);
          for (let i = 1; i < pool.length; i += 1) {
            const sc = score(pool[i], i);
            if (sc >= bestScore) {
              bestScore = sc;
              best = pool[i];
            }
          }
          const loadRes = await httpRequest({
            port: proc.port,
            method: "POST",
            path: "/api/runs/load",
            body: { id: best.id },
            signal,
            timeoutMs: 15e3
          });
          if (loadRes.status >= 200 && loadRes.status < 300) {
            await waitHealth();
            this.log(`[bmoe] runs/load \uC989\uC2DC \uBCF5\uC6D0 \uC644\uB8CC (id=${String(best.id)}, pid=${proc.pid})`);
            return true;
          }
        }
      }
    } catch (err) {
      if (signal.aborted) throw err;
      this.log(`[bmoe] runs/load \uC2DC\uB3C4 \uC2E4\uD328(${err instanceof Error ? err.message : String(err)}) \u2014 session/load \uC2DC\uB3C4`);
    }
    try {
      const sesRes = await httpRequest({
        port: proc.port,
        method: "POST",
        path: "/api/session/load",
        body: { model: model.absolutePath },
        signal,
        timeoutMs: 15e3
      });
      if (sesRes.status >= 200 && sesRes.status < 300) {
        await waitHealth();
        this.log(`[bmoe] session/load \uBCF5\uC6D0 \uC644\uB8CC (pid=${proc.pid})`);
        return true;
      }
    } catch (err) {
      if (signal.aborted) throw err;
      this.log(`[bmoe] session/load \uC2E4\uD328(${err instanceof Error ? err.message : String(err)}) \u2014 \uC2E0\uADDC \uAE30\uB3D9 \uD3F4\uBC31`);
    }
    return false;
  }
  async trySaveLlamaSlotSnapshot(proc) {
    if (proc.engineKind !== "llama" || proc.exited || !proc.slotSnapshotEnabled || !proc.slotSaveDir) {
      return;
    }
    const filename = `${proc.key}.bin`;
    try {
      mkdirSync10(proc.slotSaveDir, { recursive: true });
      const res = await httpRequest({
        port: proc.port,
        method: "POST",
        path: "/slots/0?action=save",
        body: { filename },
        timeoutMs: 8e3
      });
      if (res.status >= 200 && res.status < 300) {
        this.log(`[llama] NVMe KV \uC2AC\uB86F \uC2A4\uB0C5\uC0F7 \uC800\uC7A5 \uC644\uB8CC (${filename})`);
      } else {
        this.log(`[llama] KV \uC2AC\uB86F \uC2A4\uB0C5\uC0F7 \uC800\uC7A5 \uAC74\uB108\uB700 (HTTP ${res.status})`);
      }
      pruneSlotCacheDir(proc.slotSaveDir, 2);
    } catch (err) {
      this.log(`[llama] KV \uC2AC\uB86F \uC2A4\uB0C5\uC0F7 \uC800\uC7A5 \uC2E4\uD328(\uBB34\uC2DC): ${err instanceof Error ? err.message : String(err)}`);
    }
  }
  async tryRestoreLlamaSlotSnapshot(proc, signal) {
    if (proc.engineKind !== "llama" || proc.exited || !proc.slotSnapshotEnabled || !proc.slotSaveDir) {
      return;
    }
    const filename = `${proc.key}.bin`;
    const fullPath = path15.join(proc.slotSaveDir, filename);
    if (!existsSync15(fullPath)) return;
    try {
      const res = await httpRequest({
        port: proc.port,
        method: "POST",
        path: "/slots/0?action=restore",
        body: { filename },
        signal,
        timeoutMs: 8e3
      });
      if (res.status >= 200 && res.status < 300) {
        this.log(`[llama] NVMe KV \uC2AC\uB86F \uC2A4\uB0C5\uC0F7 \uBCF5\uC6D0 \uC644\uB8CC (${filename})`);
      } else {
        this.log(`[llama] KV \uC2AC\uB86F \uC2A4\uB0C5\uC0F7 \uBCF5\uC6D0 \uC2E4\uD328(\uBB34\uC2DC, HTTP ${res.status})`);
      }
    } catch (err) {
      if (signal.aborted) throw err;
      this.log(`[llama] KV \uC2AC\uB86F \uC2A4\uB0C5\uC0F7 \uBCF5\uC6D0 \uC2E4\uD328(\uBB34\uC2DC): ${err instanceof Error ? err.message : String(err)}`);
    }
  }
  async unloadLlmForMediaSwitch() {
    if (!this.llm) return;
    this.clearIdleTimer();
    this.setState("UNLOADING");
    const proc = this.llm;
    this.llm = null;
    this.lastLlmWarnings = [];
    if (proc.engineKind === "bmoe" && !proc.exited) {
      const parked = await this.tryParkBmoeDaemon(proc);
      if (parked) {
        if (this.parkedBmoe && this.parkedBmoe !== proc) {
          this.clearParkedBmoeIdleTimer();
          const stale = this.parkedBmoe;
          this.parkedBmoe = null;
          await this.stopProc(stale);
        }
        this.parkedBmoe = proc;
        this.scheduleParkedBmoeIdle();
        return;
      }
      await this.stopProc(proc);
      return;
    }
    if (proc.engineKind === "llama" && !proc.exited) {
      await this.trySaveLlamaSlotSnapshot(proc);
    }
    await this.stopProc(proc);
  }
  scheduleIdle() {
    this.clearIdleTimer();
    const sec = this.deps.getConfig().llm_idle_timeout_sec;
    if (sec < 0 || !this.llm) return;
    const ms = sec * 1e3;
    this.idleDeadline = Date.now() + ms;
    this.idleTimer = setTimeout(() => void this.idleUnload(), ms);
  }
  /** 설정 변경 후 남은 대기 시간을 다시 계산합니다. */
  rescheduleIdle() {
    if (this.llm && this.state === "LLM_READY") this.scheduleIdle();
  }
  /**
   * 원격/로컬 엔진 설정 변경 직후 유휴 캐시를 안전하게 무효화합니다.
   * 진행 중인 생성·채팅 스트림은 절대 중단하지 않습니다.
   */
  notifyEngineSettingsUpdated(opts) {
    let sdInvalidated = false;
    if (opts.sdChanged && this.sd && !this.sd.exited) {
      this.sd.key = "";
      sdInvalidated = true;
      if (this.state === "IDLE" && !this.current) {
        this.clearSdTimer();
        void this.unloadIdleSdSafely();
      }
    }
    const llmAlive = Boolean(this.llm && !this.llm.exited);
    if (opts.llmChanged && this.parkedBmoe && !this.parkedBmoe.exited) {
      this.parkedBmoe.key = "";
    }
    const llmBusy = this.state === "LLM_GENERATING" || this.state === "LLM_LOADING" || this.activeRequests > 0;
    const llmReloadOnNextRequest = Boolean(opts.llmChanged && llmAlive);
    return {
      sdInvalidated,
      llmRunning: llmAlive,
      llmBusy,
      llmReloadOnNextRequest
    };
  }
  async unloadIdleSdSafely() {
    const release = await this.acquire();
    try {
      if (!this.sd || this.sd.exited || this.state !== "IDLE" || this.current) return;
      this.clearSdTimer();
      this.setState("UNLOADING");
      const proc = this.sd;
      this.sd = null;
      this.lastSdWarnings = [];
      await this.stopProc(proc);
      this.setState("IDLE");
    } finally {
      release();
    }
  }
  async idleUnload() {
    const release = await this.acquire();
    try {
      if (this.llm && this.state === "LLM_READY") {
        const remain = this.idleDeadline - Date.now();
        if (remain > 50) {
          this.idleTimer = setTimeout(() => void this.idleUnload(), remain);
          return;
        }
        this.setState("UNLOADING");
        const proc = this.llm;
        this.llm = null;
        this.lastLlmWarnings = [];
        this.idleDeadline = 0;
        if (proc.engineKind === "llama" && !proc.exited) {
          await this.trySaveLlamaSlotSnapshot(proc);
        }
        await this.stopProc(proc);
        if (this.parkedBmoe) {
          this.clearParkedBmoeIdleTimer();
          const parked = this.parkedBmoe;
          this.parkedBmoe = null;
          await this.stopProc(parked);
        }
        this.setState("IDLE");
        return;
      }
      if (!this.llm && this.parkedBmoe && !this.current) {
        this.clearParkedBmoeIdleTimer();
        const parked = this.parkedBmoe;
        this.parkedBmoe = null;
        await this.stopProc(parked);
      }
    } finally {
      release();
    }
  }
  resolveExternalMtpPath(catalog, preset, mainModelPath) {
    const rawMtpRef = (preset.specMtpModelPath || "").trim();
    const rawDraftRef = (preset.draft_model_id || "").trim();
    const candidateRef = rawMtpRef || rawDraftRef;
    if (!candidateRef) return {};
    const fromCatalog = resolveModelRef(catalog, candidateRef, ["draft_mtp", "llm"]);
    if (fromCatalog) {
      if (fromCatalog.absolutePath.toLowerCase() === mainModelPath.toLowerCase()) {
        return { warning: "\uC678\uBD80 MTP/\uB4DC\uB798\uD504\uD2B8 \uBAA8\uB378\uC774 \uBA54\uC778 \uBAA8\uB378\uACFC \uB3D9\uC77C\uD574 \uC81C\uC678\uD588\uC2B5\uB2C8\uB2E4." };
      }
      return { resolvedPath: fromCatalog.absolutePath };
    }
    if (rawMtpRef && !rawMtpRef.includes("\0")) {
      const normalized = normalizeFsPath(rawMtpRef);
      if (normalized && normalized.toLowerCase().endsWith(".gguf") && existsSync15(normalized)) {
        try {
          if (statSync12(normalized).isFile()) {
            if (path15.resolve(normalized).toLowerCase() === path15.resolve(mainModelPath).toLowerCase()) {
              return { warning: "\uC678\uBD80 MTP \uBAA8\uB378\uC774 \uBA54\uC778 \uBAA8\uB378\uACFC \uB3D9\uC77C\uD574 \uC81C\uC678\uD588\uC2B5\uB2C8\uB2E4." };
            }
            return { resolvedPath: path15.resolve(normalized) };
          }
        } catch {
        }
      }
      return { warning: `\uC678\uBD80 MTP \uBAA8\uB378 \uD30C\uC77C\uC744 \uCC3E\uC744 \uC218 \uC5C6\uC5B4 \uB0B4\uC7A5 MTP/\uB2E8\uB3C5 \uBAA8\uB4DC\uB85C \uC804\uD658\uD569\uB2C8\uB2E4: ${rawMtpRef}` };
    }
    return {};
  }
  async releaseGpuAudioForVram(targetLabel) {
    const zonosBackend = getActiveZonosServerBackend();
    if (zonosBackend && zonosBackend !== "cpu") {
      this.log(`[vram] ${targetLabel} \uC2E4\uD589 \uC804 GPU \uC810\uC720 \uC74C\uC131 \uC5D4\uC9C4(${zonosBackend})\uC744 \uC790\uB3D9 \uD574\uC81C\uD569\uB2C8\uB2E4.`);
      await stopZonosServer().catch(() => void 0);
    }
  }
  async ensureLlm(model, preset, signal) {
    const cfg = this.deps.getConfig();
    const catalog = this.deps.getCatalog();
    const rt = this.deps.getRuntime();
    const store = this.deps.getPresets();
    const hasModelOverride = Boolean(store.llm[model.id]?.llm_engine);
    const requestedMode = hasModelOverride ? preset.llm_engine ?? "auto" : preset.llm_engine ?? cfg.llm_engine ?? "auto";
    const bmoe = this.bmoeBinary();
    const gpuInfo = this.deps.getGpu?.();
    const gpuVramTotalMb = gpuInfo && gpuInfo.backend !== "cpu" ? gpuInfo.vramTotalMb : 0;
    const gpuVramFreeMb = gpuInfo && gpuInfo.backend !== "cpu" ? gpuInfo.vramFreeMb : 0;
    const hostTotalRamMb = Math.round(os7.totalmem() / (1024 * 1024));
    let preProbedLlama = null;
    if (requestedMode === "auto" && gpuVramTotalMb > 0 && gpuVramTotalMb <= 12288 && model.sizeBytes >= gpuVramTotalMb * 1024 * 1024 * 1.15 && model.sizeBytes <= hostTotalRamMb * 1024 * 1024 * 0.78) {
      try {
        const llamaBin = this.llmBinary();
        const llamaProbe = await probeSupportedFlags(llamaBin.binary, llamaBin.prefix, llamaBin.env);
        preProbedLlama = { ...llamaBin, probe: llamaProbe };
      } catch {
        preProbedLlama = null;
      }
    }
    const decision = resolveLlmEngineForModel({
      mode: requestedMode,
      model,
      bmoeAvailable: Boolean(bmoe),
      gpuVramTotalMb,
      hostTotalRamMb,
      modelSizeBytes: model.sizeBytes,
      llamaSupportsMoeCache: Boolean(preProbedLlama?.probe.ok && preProbedLlama.probe.flags.has("--moe-cache-mib"))
    });
    const extraResolutionWarnings = [];
    if (decision.warning) extraResolutionWarnings.push(decision.warning);
    this.log(`LLM \uB77C\uC6B0\uD305 \uACB0\uC815: ${decision.activeEngine} (${decision.reason}) \u2014 \uBAA8\uB378: ${model.displayName}`);
    const mtpRequested = preset.specMtpEnabled === true || preset.speculative_mode === "draft-mtp";
    let draftModelPath;
    let specMtpModelPath;
    if (mtpRequested) {
      const mtpResolved = this.resolveExternalMtpPath(catalog, preset, model.absolutePath);
      specMtpModelPath = mtpResolved.resolvedPath;
      if (mtpResolved.warning) extraResolutionWarnings.push(mtpResolved.warning);
      if (!specMtpModelPath && !preset.specMtpModelPath && preset.draft_model_id) {
        throw new HttpError(404, `\uB4DC\uB798\uD504\uD2B8/MTP \uBAA8\uB378\uC744 \uCC3E\uC744 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4: ${preset.draft_model_id}`);
      }
    } else if (preset.speculative_mode !== "none" && preset.draft_model_id) {
      const draft = resolveModelRef(catalog, preset.draft_model_id, ["draft_mtp", "llm"]);
      if (!draft) {
        throw new HttpError(404, `\uB4DC\uB798\uD504\uD2B8/MTP \uBAA8\uB378\uC744 \uCC3E\uC744 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4: ${preset.draft_model_id}`);
      }
      draftModelPath = draft.absolutePath;
    }
    const specMtpDraftMax = mtpRequested && preset.specMtpEnabled && preset.specMtpDraftMax !== void 0 && preset.spec_draft_n_max === 16 ? Math.max(1, Math.min(4, Math.round(preset.specMtpDraftMax))) : void 0;
    const bmoeSpecMtpDraftMax = mtpRequested && preset.spec_draft_n_max === 16 ? Math.max(1, Math.min(8, Math.round(preset.specMtpDraftMax ?? 4))) : void 0;
    if (decision.activeEngine === "bmoe" && bmoe) {
      const probe2 = await probeSupportedFlags(bmoe.binary, bmoe.prefix, bmoe.env);
      const dataDir = bmoeDataDirFor(cfg.runtime_dir);
      mkdirSync10(dataDir, { recursive: true });
      const modelsDir = path15.dirname(model.absolutePath);
      const bmoeCudaAvailable = rt.backend === "cuda" && rt.bmoeCudaPackReady;
      const probeArgs2 = buildBmoeArgs({
        modelPath: model.absolutePath,
        draftModelPath,
        specMtpEnabled: mtpRequested,
        specMtpModelPath,
        specMtpDraftMax: bmoeSpecMtpDraftMax,
        cudaAvailable: bmoeCudaAvailable,
        host: "127.0.0.1",
        port: 0,
        dataDir,
        modelsDir,
        preset,
        probe: probe2,
        hostTotalRamMb,
        modelSizeBytes: model.sizeBytes,
        gpuVramTotalMb
      });
      const key2 = createHash6("sha1").update(`bmoe:${JSON.stringify(probeArgs2.args)}`).digest("hex");
      const activeBackend2 = rt.bmoeCudaPackReady && rt.backend === "cuda" ? "BigMoeOnEdge CUDA" : "BigMoeOnEdge";
      this.lastLlmEngineKind = "bmoe";
      this.lastLlmActiveBackend = activeBackend2;
      this.lastLlmRoutingReason = decision.reason;
      if (this.llm && !this.llm.exited && this.llm.key === key2 && this.llm.engineKind === "bmoe") {
        return { port: this.llm.port, preset: probeArgs2.preset, reused: true };
      }
      const bmoeWarnings = [...extraResolutionWarnings, ...probeArgs2.warnings];
      if (rt.backend === "cuda" && !rt.bmoeCudaPackReady) {
        bmoeWarnings.push(
          "BigMoeOnEdge CUDA \uD329(ggml-cuda.dll)\uC774 \uAC10\uC9C0\uB418\uC9C0 \uC54A\uC558\uC2B5\uB2C8\uB2E4. [BigMoeOnEdge CUDA \uC124\uCE58]\uB97C \uC2E4\uD589\uD558\uBA74 CUDA \uAC00\uC18D\uC744 \uC0AC\uC6A9\uD560 \uC218 \uC788\uC2B5\uB2C8\uB2E4."
        );
      }
      this.lastLlmWarnings = bmoeWarnings;
      if (this.llm) {
        this.setState("UNLOADING");
        const old = this.llm;
        this.llm = null;
        if (old.engineKind === "llama" && !old.exited) {
          await this.trySaveLlamaSlotSnapshot(old);
        }
        await this.stopProc(old);
      }
      if (signal.aborted) throw new DOMException("Aborted", "AbortError");
      if (this.parkedBmoe && !this.parkedBmoe.exited && this.parkedBmoe.key === key2) {
        this.clearParkedBmoeIdleTimer();
        const parked = this.parkedBmoe;
        this.parkedBmoe = null;
        this.setState("LLM_LOADING");
        try {
          const restored = await this.tryRestoreParkedBmoe(parked, model, cfg.llm_load_timeout_sec * 1e3, signal);
          if (restored) {
            this.llm = parked;
            return { port: parked.port, preset: probeArgs2.preset, reused: false };
          }
          await this.stopProc(parked);
        } catch (err) {
          await this.stopProc(parked);
          throw err;
        }
      } else if (this.parkedBmoe) {
        this.clearParkedBmoeIdleTimer();
        const staleParked = this.parkedBmoe;
        this.parkedBmoe = null;
        await this.stopProc(staleParked);
      }
      if (signal.aborted) throw new DOMException("Aborted", "AbortError");
      this.setState("LLM_LOADING");
      const port2 = await findFreePort();
      const built2 = buildBmoeArgs({
        modelPath: model.absolutePath,
        draftModelPath,
        specMtpEnabled: mtpRequested,
        specMtpModelPath,
        specMtpDraftMax: bmoeSpecMtpDraftMax,
        cudaAvailable: bmoeCudaAvailable,
        host: "127.0.0.1",
        port: port2,
        dataDir,
        modelsDir,
        preset,
        probe: probe2,
        hostTotalRamMb,
        modelSizeBytes: model.sizeBytes,
        gpuVramTotalMb
      });
      const startMsg2 = `[rona] ${activeBackend2} \uC2DC\uC791 (port=${port2}, model=${model.displayName}, ${decision.reason})`;
      this.log(`bmoe-server \uC2E4\uD589 \uC778\uC790: ${built2.args.join(" ")}`);
      this.pushLlmLog(startMsg2);
      const proc2 = this.spawnManaged({
        kind: "llm",
        engineKind: "bmoe",
        binary: bmoe.binary,
        prefixArgs: bmoe.prefix,
        args: built2.args,
        env: bmoe.env,
        port: port2,
        key: key2,
        modelId: model.id,
        modelName: model.displayName
      });
      proc2.logs.push(startMsg2);
      this.llm = proc2;
      try {
        await this.waitReady(
          proc2,
          async () => {
            try {
              const r = await httpRequest({ port: port2, method: "GET", path: "/health", timeoutMs: 3e3 });
              return r.status === 200;
            } catch {
              return false;
            }
          },
          cfg.llm_load_timeout_sec * 1e3,
          signal,
          "BigMoeOnEdge"
        );
        return { port: port2, preset: built2.preset, reused: false };
      } catch (err) {
        await this.stopProc(proc2);
        if (this.llm === proc2) this.llm = null;
        if ((mtpRequested || preset.speculative_mode !== "none") && !signal.aborted) {
          const hadExternalSpec = Boolean(specMtpModelPath || draftModelPath);
          const fallbackNote = hadExternalSpec ? "BigMoeOnEdge \uC678\uBD80 MTP/\uB4DC\uB798\uD504\uD2B8 \uBAA8\uB378 \uBD88\uC77C\uCE58 \uB610\uB294 \uBA54\uBAA8\uB9AC \uC624\uB958\uB85C \uBA54\uC778 \uBAA8\uB378 \uB2E8\uB3C5 \uC2E4\uD589\uC73C\uB85C \uD3F4\uBC31\uD588\uC2B5\uB2C8\uB2E4." : "BigMoeOnEdge MTP/\uD22C\uAE30\uC801 \uB514\uCF54\uB529 \uBD80\uD305 \uC2E4\uD328\uB85C \uBA54\uC778 \uBAA8\uB378 \uB2E8\uB3C5 \uC2E4\uD589\uC73C\uB85C \uD3F4\uBC31\uD588\uC2B5\uB2C8\uB2E4.";
          this.log(
            `BigMoeOnEdge \uD22C\uAE30\uC801 \uB514\uCF54\uB529 \uC2E4\uD589 \uC2E4\uD328 \uAC10\uC9C0 \u2192 \uBA54\uC778 \uBAA8\uB378 \uB2E8\uB3C5 \uC2E4\uD589\uC73C\uB85C 1\uD68C \uC7AC\uC2DC\uB3C4: ${err instanceof Error ? err.message : String(err)}`
          );
          const standalonePreset = {
            ...preset,
            speculative_mode: "none",
            specMtpEnabled: false,
            specMtpModelPath: "",
            draft_model_id: ""
          };
          const fallbackPort = await findFreePort();
          const fallbackBuilt = buildBmoeArgs({
            modelPath: model.absolutePath,
            specMtpEnabled: false,
            cudaAvailable: bmoeCudaAvailable,
            host: "127.0.0.1",
            port: fallbackPort,
            dataDir,
            modelsDir,
            preset: standalonePreset,
            probe: probe2,
            hostTotalRamMb,
            modelSizeBytes: model.sizeBytes,
            gpuVramTotalMb
          });
          const fallbackStartMsg = `[rona] ${activeBackend2} \uB2E8\uB3C5 \uD3F4\uBC31 \uC2DC\uC791 (port=${fallbackPort}, model=${model.displayName})`;
          this.log(`bmoe-server \uB2E8\uB3C5 \uD3F4\uBC31 \uC2E4\uD589 \uC778\uC790: ${fallbackBuilt.args.join(" ")}`);
          this.pushLlmLog(fallbackStartMsg);
          const fallbackProc = this.spawnManaged({
            kind: "llm",
            engineKind: "bmoe",
            binary: bmoe.binary,
            prefixArgs: bmoe.prefix,
            args: fallbackBuilt.args,
            env: bmoe.env,
            port: fallbackPort,
            key: key2,
            modelId: model.id,
            modelName: model.displayName
          });
          fallbackProc.logs.push(fallbackStartMsg);
          this.llm = fallbackProc;
          try {
            await this.waitReady(
              fallbackProc,
              async () => {
                try {
                  const r = await httpRequest({ port: fallbackPort, method: "GET", path: "/health", timeoutMs: 3e3 });
                  return r.status === 200;
                } catch {
                  return false;
                }
              },
              cfg.llm_load_timeout_sec * 1e3,
              signal,
              "BigMoeOnEdge"
            );
            const fallbackWarnings = [...extraResolutionWarnings, ...fallbackBuilt.warnings, fallbackNote];
            if (rt.backend === "cuda" && !rt.bmoeCudaPackReady) {
              fallbackWarnings.push(
                "BigMoeOnEdge CUDA \uD329(ggml-cuda.dll)\uC774 \uAC10\uC9C0\uB418\uC9C0 \uC54A\uC558\uC2B5\uB2C8\uB2E4. [BigMoeOnEdge CUDA \uC124\uCE58]\uB97C \uC2E4\uD589\uD558\uBA74 CUDA \uAC00\uC18D\uC744 \uC0AC\uC6A9\uD560 \uC218 \uC788\uC2B5\uB2C8\uB2E4."
              );
            }
            this.lastLlmWarnings = fallbackWarnings;
            return { port: fallbackPort, preset: fallbackBuilt.preset, reused: false };
          } catch (fallbackErr) {
            await this.stopProc(fallbackProc);
            if (this.llm === fallbackProc) this.llm = null;
            throw fallbackErr;
          }
        }
        throw err;
      }
    }
    const { binary, prefix, env } = preProbedLlama ?? this.llmBinary();
    const probe = preProbedLlama ? preProbedLlama.probe : await probeSupportedFlags(binary, prefix, env);
    const slotSnapshotEnabled = Boolean(
      probe?.ok && probe.flags.has("--slot-save-path") && !isSwaOrHybridLlamaModel(model)
    );
    const slotSaveDir = slotSnapshotEnabled ? path15.join(cfg.runtime_dir, "slot-cache") : void 0;
    if (slotSaveDir) {
      mkdirSync10(slotSaveDir, { recursive: true });
    }
    const probeArgs = buildLlamaArgs({
      modelPath: model.absolutePath,
      draftModelPath,
      specMtpEnabled: mtpRequested,
      specMtpModelPath,
      specMtpDraftMax,
      slotSaveDir,
      host: "127.0.0.1",
      port: 0,
      preset,
      probe,
      isMoeModel: decision.isMoe,
      modelSizeBytes: model.sizeBytes,
      gpuVramTotalMb,
      gpuVramFreeMb
    });
    const key = createHash6("sha1").update(`llama:${JSON.stringify(probeArgs.args)}`).digest("hex");
    const activeBackend = rt.backend === "cuda" ? "llama.cpp CUDA" : "llama.cpp";
    this.lastLlmEngineKind = "llama";
    this.lastLlmActiveBackend = activeBackend;
    this.lastLlmRoutingReason = decision.reason;
    if (this.llm && !this.llm.exited && this.llm.key === key && this.llm.engineKind === "llama") {
      return { port: this.llm.port, preset: probeArgs.preset, reused: true };
    }
    this.lastLlmWarnings = [...extraResolutionWarnings, ...probeArgs.warnings];
    if (this.parkedBmoe) {
      this.clearParkedBmoeIdleTimer();
      const staleParked = this.parkedBmoe;
      this.parkedBmoe = null;
      await this.stopProc(staleParked);
    }
    if (this.llm) {
      this.setState("UNLOADING");
      const old = this.llm;
      this.llm = null;
      if (old.engineKind === "llama" && !old.exited) {
        await this.trySaveLlamaSlotSnapshot(old);
      }
      await this.stopProc(old);
    }
    if (signal.aborted) throw new DOMException("Aborted", "AbortError");
    this.setState("LLM_LOADING");
    const port = await findFreePort();
    const built = buildLlamaArgs({
      modelPath: model.absolutePath,
      draftModelPath,
      specMtpEnabled: mtpRequested,
      specMtpModelPath,
      specMtpDraftMax,
      slotSaveDir,
      host: "127.0.0.1",
      port,
      preset,
      probe,
      isMoeModel: decision.isMoe,
      modelSizeBytes: model.sizeBytes,
      gpuVramTotalMb,
      gpuVramFreeMb
    });
    const startMsg = `[rona] ${activeBackend} \uC2DC\uC791 (port=${port}, model=${model.displayName}, ${decision.reason})`;
    this.log(`llama-server \uC2E4\uD589 \uC778\uC790: ${built.args.join(" ")}`);
    this.pushLlmLog(startMsg);
    const proc = this.spawnManaged({
      kind: "llm",
      engineKind: "llama",
      binary,
      prefixArgs: prefix,
      args: built.args,
      env,
      port,
      key,
      modelId: model.id,
      modelName: model.displayName
    });
    proc.slotSaveDir = slotSaveDir ?? null;
    proc.slotSnapshotEnabled = slotSnapshotEnabled;
    proc.logs.push(startMsg);
    this.llm = proc;
    try {
      await this.waitReady(
        proc,
        async () => {
          try {
            const r = await httpRequest({ port, method: "GET", path: "/health", timeoutMs: 3e3 });
            return r.status === 200;
          } catch {
            return false;
          }
        },
        cfg.llm_load_timeout_sec * 1e3,
        signal,
        "LLM"
      );
      await this.tryRestoreLlamaSlotSnapshot(proc, signal);
      return { port, preset: built.preset, reused: false };
    } catch (err) {
      await this.stopProc(proc);
      if (this.llm === proc) this.llm = null;
      if (mtpRequested && !signal.aborted) {
        const hadExternalMtp = Boolean(specMtpModelPath);
        const fallbackNote = hadExternalMtp ? "\uC678\uBD80 MTP \uC5B4\uC2DC\uC2A4\uD134\uD2B8 \uBAA8\uB378 \uBD88\uC77C\uCE58 \uB610\uB294 \uBA54\uBAA8\uB9AC \uC624\uB958\uB85C \uBA54\uC778 \uBAA8\uB378 \uB2E8\uB3C5 \uC2E4\uD589\uC73C\uB85C \uD3F4\uBC31\uD588\uC2B5\uB2C8\uB2E4." : "MTP \uCD94\uCE21 \uB514\uCF54\uB529 \uBD80\uD305 \uC2E4\uD328\uB85C \uBA54\uC778 \uBAA8\uB378 \uB2E8\uB3C5 \uC2E4\uD589\uC73C\uB85C \uD3F4\uBC31\uD588\uC2B5\uB2C8\uB2E4.";
        this.log(`MTP \uC2E4\uD589 \uC2E4\uD328 \uAC10\uC9C0 \u2192 \uBA54\uC778 \uBAA8\uB378 \uB2E8\uB3C5 \uC2E4\uD589\uC73C\uB85C 1\uD68C \uC7AC\uC2DC\uB3C4: ${err instanceof Error ? err.message : String(err)}`);
        const standalonePreset = {
          ...preset,
          speculative_mode: "none",
          specMtpEnabled: false,
          specMtpModelPath: "",
          draft_model_id: ""
        };
        const fallbackPort = await findFreePort();
        const fallbackBuilt = buildLlamaArgs({
          modelPath: model.absolutePath,
          specMtpEnabled: false,
          slotSaveDir,
          host: "127.0.0.1",
          port: fallbackPort,
          preset: standalonePreset,
          probe,
          isMoeModel: decision.isMoe,
          modelSizeBytes: model.sizeBytes,
          gpuVramTotalMb,
          gpuVramFreeMb
        });
        this.log(`llama-server \uB2E8\uB3C5 \uD3F4\uBC31 \uC2E4\uD589 \uC778\uC790: ${fallbackBuilt.args.join(" ")}`);
        const fallbackProc = this.spawnManaged({
          kind: "llm",
          engineKind: "llama",
          binary,
          prefixArgs: prefix,
          args: fallbackBuilt.args,
          env,
          port: fallbackPort,
          key,
          modelId: model.id,
          modelName: model.displayName
        });
        fallbackProc.slotSaveDir = slotSaveDir ?? null;
        fallbackProc.slotSnapshotEnabled = slotSnapshotEnabled;
        this.llm = fallbackProc;
        try {
          await this.waitReady(
            fallbackProc,
            async () => {
              try {
                const r = await httpRequest({ port: fallbackPort, method: "GET", path: "/health", timeoutMs: 3e3 });
                return r.status === 200;
              } catch {
                return false;
              }
            },
            cfg.llm_load_timeout_sec * 1e3,
            signal,
            "LLM"
          );
          await this.tryRestoreLlamaSlotSnapshot(fallbackProc, signal);
          this.lastLlmWarnings = [...extraResolutionWarnings, ...fallbackBuilt.warnings, fallbackNote];
          return { port: fallbackPort, preset: fallbackBuilt.preset, reused: false };
        } catch (fallbackErr) {
          await this.stopProc(fallbackProc);
          if (this.llm === fallbackProc) this.llm = null;
          throw fallbackErr;
        }
      }
      throw err;
    }
  }
  /** 채팅방 진입용 단일 플라이트 백그라운드 LLM 프리로드 (SD/Video 보호 + 유휴 언로드 유지). */
  async preloadLlm(modelRef) {
    let model;
    try {
      model = this.resolveLlmModel(modelRef);
    } catch {
      return { ok: false, skipped: "no_model", state: this.state };
    }
    if (this.preloadInFlight && this.preloadInFlight.modelId === model.id) {
      return this.preloadInFlight.promise;
    }
    if (this.current !== null || this.state === "SD_LOADING" || this.state === "SD_GENERATING" || this.state === "VIDEO_LOADING" || this.state === "VIDEO_GENERATING" || this.hasQueuedOrRunningSdWork() || this.hasActiveVideoWork()) {
      return { ok: false, skipped: "busy", state: this.state };
    }
    const ac = new AbortController();
    let entry;
    const promise = (async () => {
      const release = await this.acquire();
      try {
        if (ac.signal.aborted || this.hasQueuedOrRunningSdWork() || this.hasActiveVideoWork()) {
          return { ok: false, skipped: ac.signal.aborted ? "aborted" : "busy", state: this.state };
        }
        this.current = { kind: "llm", isPreload: true, abort: () => ac.abort() };
        this.clearIdleTimer();
        if (this.sd) {
          this.clearSdTimer();
          this.setState("UNLOADING");
          const sdProc = this.sd;
          this.sd = null;
          await this.stopProc(sdProc);
        }
        await this.releaseGpuAudioForVram("LLM \uD504\uB9AC\uB85C\uB4DC");
        if (ac.signal.aborted) {
          return { ok: false, skipped: "aborted", state: this.state };
        }
        const preset = this.llmPresetFor(model);
        const { reused } = await this.ensureLlm(model, preset, ac.signal);
        const engineKind = this.llm?.engineKind ?? this.lastLlmEngineKind;
        return { ok: true, alreadyReady: reused, modelId: model.id, engineKind };
      } catch (err) {
        if (ac.signal.aborted || err instanceof DOMException && err.name === "AbortError") {
          return { ok: false, skipped: "aborted", state: this.state };
        }
        this.log(`[preload] LLM \uD504\uB9AC\uB85C\uB4DC \uC2E4\uD328(\uBB34\uC2DC): ${err instanceof Error ? err.message : String(err)}`);
        return { ok: false, skipped: "error", state: this.state };
      } finally {
        if (this.current?.isPreload) {
          this.current = null;
        }
        if (this.preloadInFlight === entry) {
          this.preloadInFlight = null;
        }
        if (this.llm && !this.llm.exited) {
          this.setState("LLM_READY");
          this.scheduleIdle();
        } else {
          this.llm = null;
          this.lastLlmWarnings = [];
          if (!this.hasQueuedOrRunningSdWork() && !this.hasActiveVideoWork()) {
            this.setState("IDLE");
          }
        }
        release();
      }
    })();
    entry = { modelId: model.id, ac, promise };
    this.preloadInFlight = entry;
    return promise;
  }
  /** LLM 요청 실행: SD가 떠 있으면 먼저 종료하고, 모델이 바뀌면 재기동합니다. 영상 생성 중에는 409로 차단합니다. */
  async withLlm(opts, fn) {
    if (this.hasActiveVideoWork()) {
      throw new HttpError(409, "\uC601\uC0C1 \uC0DD\uC131\uC774 \uC9C4\uD589 \uC911\uC785\uB2C8\uB2E4. \uC644\uB8CC\uB418\uAC70\uB098 \uC911\uB2E8\uD55C \uB4A4 \uB2E4\uC2DC \uC2DC\uB3C4\uD574 \uC8FC\uC138\uC694.", "ENGINE_BUSY");
    }
    const model = this.resolveLlmModel(opts.modelRef);
    const ac = new AbortController();
    const onExternalAbort = () => ac.abort();
    if (opts.signal?.aborted) ac.abort();
    else opts.signal?.addEventListener("abort", onExternalAbort, { once: true });
    this.activeRequests += 1;
    const release = await this.acquire();
    try {
      if (ac.signal.aborted) throw new DOMException("Aborted", "AbortError");
      this.current = { kind: "llm", abort: () => ac.abort() };
      this.clearIdleTimer();
      if (this.sd) {
        this.clearSdTimer();
        this.setState("UNLOADING");
        const sdProc = this.sd;
        this.sd = null;
        await this.stopProc(sdProc);
      }
      await this.releaseGpuAudioForVram("LLM");
      const preset = this.llmPresetFor(model);
      const { port, preset: effective } = await this.ensureLlm(model, preset, ac.signal);
      const engineKind = this.llm?.engineKind ?? this.lastLlmEngineKind;
      this.setState("LLM_GENERATING");
      return await fn({
        port,
        preset: effective,
        model,
        signal: ac.signal,
        warnings: this.lastLlmWarnings,
        engineKind
      });
    } finally {
      this.current = null;
      this.activeRequests -= 1;
      opts.signal?.removeEventListener("abort", onExternalAbort);
      if (this.llm && !this.llm.exited) {
        this.setState("LLM_READY");
        this.scheduleIdle();
      } else {
        this.llm = null;
        this.lastLlmWarnings = [];
        this.setState("IDLE");
      }
      release();
    }
  }
  // ───────────── 이미지(SD) ─────────────
  clearSdTimer() {
    if (this.sdTimer) clearTimeout(this.sdTimer);
    this.sdTimer = null;
    this.sdResidentUntil = 0;
  }
  sdPresetFor(model, override) {
    const store = this.deps.getPresets();
    const base = store.sd[model.id] ?? store.sd_default ?? defaultSdPreset();
    return override ? sanitizeSdPreset({ ...base, ...override }, base) : base;
  }
  createSdJob(req) {
    if (this.hasActiveVideoWork()) {
      throw new HttpError(409, "\uC601\uC0C1 \uC0DD\uC131\uC774 \uC9C4\uD589 \uC911\uC785\uB2C8\uB2E4. \uC644\uB8CC\uB418\uAC70\uB098 \uC911\uB2E8\uD55C \uB4A4 \uB2E4\uC2DC \uC2DC\uB3C4\uD574 \uC8FC\uC138\uC694.", "ENGINE_BUSY");
    }
    if (!req || typeof req.prompt !== "string" || !req.prompt.trim()) {
      throw new HttpError(400, "\uD504\uB86C\uD504\uD2B8\uAC00 \uBE44\uC5B4 \uC788\uC2B5\uB2C8\uB2E4.");
    }
    const catalog = this.deps.getCatalog();
    const need = (ref, cats, label, required = false) => {
      if (!ref || !String(ref).trim()) {
        if (required) throw new HttpError(400, `${label}\uC744(\uB97C) \uC120\uD0DD\uD574 \uC8FC\uC138\uC694.`);
        return null;
      }
      const hit = resolveModelRef(catalog, ref, cats);
      if (!hit) throw new HttpError(404, `${label}\uC744(\uB97C) \uCC3E\uC744 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4: ${ref}`);
      return hit;
    };
    const model = need(req.model, ["checkpoints", "diffusion_models"], "\uC774\uBBF8\uC9C0 \uBAA8\uB378", true);
    const vae = need(req.vae, ["vae"], "VAE");
    const clipL = need(req.clip_l, ["text_encoders"], "CLIP-L");
    const clipG = need(req.clip_g, ["text_encoders"], "CLIP-G");
    const t5xxl = need(req.t5xxl, ["text_encoders"], "T5-XXL");
    const llmEncoder = need(req.llm_encoder, ["text_encoders", "llm"], "LLM \uC778\uCF54\uB354");
    const tokenizer = need(req.tokenizer, ["text_encoders"], "Tokenizer");
    const loras = [];
    const initialWarnings = [];
    const explicitLoraIds = /* @__PURE__ */ new Set();
    const activeLoraIds = /* @__PURE__ */ new Set();
    for (const l of req.loras || []) {
      const candidates = [l.id, l.path, l.name].map((v) => typeof v === "string" ? v.trim() : "").filter(Boolean);
      let entry = null;
      for (const ref of candidates) {
        const hit = resolveModelRef(catalog, ref, ["loras"]);
        if (hit) {
          entry = hit;
          break;
        }
      }
      if (entry) explicitLoraIds.add(entry.id);
      if (l.enabled === false) continue;
      const weight = typeof l.weight === "number" && Number.isFinite(l.weight) ? l.weight : 1;
      if (weight === 0) {
        const zeroLabel = l.name || l.path || l.id || "(\uC774\uB984 \uC5C6\uC74C)";
        this.log(`LoRA \uAC00\uC911\uCE58\uAC00 0\uC774\uC5B4\uC11C \uC801\uC6A9\uC744 \uAC74\uB108\uB701\uB2C8\uB2E4: ${zeroLabel}`);
        continue;
      }
      if (!entry) {
        const label = l.name || l.path || l.id || "(\uC2DD\uBCC4\uC790 \uC5C6\uC74C)";
        const msg = `\uD65C\uC131 LoRA\uB97C \uCC3E\uC744 \uC218 \uC5C6\uC5B4 \uC801\uC6A9\uD558\uC9C0 \uBABB\uD588\uC2B5\uB2C8\uB2E4: ${label}`;
        this.log(`\uACBD\uACE0: ${msg}`);
        initialWarnings.push(msg);
        continue;
      }
      if (!existsSync15(entry.absolutePath)) {
        const msg = `\uD65C\uC131 LoRA \uD30C\uC77C\uC774 \uB514\uC2A4\uD06C\uC5D0 \uC5C6\uC5B4 \uC801\uC6A9\uD558\uC9C0 \uBABB\uD588\uC2B5\uB2C8\uB2E4: ${entry.relativePath}`;
        this.log(`\uACBD\uACE0: ${msg}`);
        initialWarnings.push(msg);
        continue;
      }
      if (!activeLoraIds.has(entry.id)) {
        activeLoraIds.add(entry.id);
        loras.push({ entry, weight });
      }
    }
    const inlineExtracted = extractInlinePromptLoraTags(req.prompt);
    const cleanedReqPrompt = inlineExtracted.cleanedPrompt || req.prompt.trim();
    if (inlineExtracted.tags.length > 0) {
      for (const tag of inlineExtracted.tags) {
        const tagNorm = stripFileExt(tag.name).toLowerCase();
        const hit = resolveModelRef(catalog, tag.name, ["loras"]) ?? catalog.models.find(
          (m) => m.category === "loras" && (m.filename.toLowerCase() === tag.name.toLowerCase() || m.displayName.toLowerCase() === tagNorm || stripFileExt(m.filename).toLowerCase() === tagNorm)
        ) ?? null;
        if (!hit) {
          this.log(`\uACBD\uACE0: \uD504\uB86C\uD504\uD2B8 \uC778\uB77C\uC778 LoRA\uB97C \uCE74\uD0C8\uB85C\uADF8\uC5D0\uC11C \uCC3E\uC744 \uC218 \uC5C6\uC5B4 \uAC74\uB108\uB701\uB2C8\uB2E4: ${tag.name}`);
          continue;
        }
        if (explicitLoraIds.has(hit.id) || activeLoraIds.has(hit.id)) {
          continue;
        }
        if (!existsSync15(hit.absolutePath)) {
          this.log(`\uACBD\uACE0: \uD504\uB86C\uD504\uD2B8 \uC778\uB77C\uC778 LoRA \uD30C\uC77C\uC774 \uB514\uC2A4\uD06C\uC5D0 \uC5C6\uC5B4 \uAC74\uB108\uB701\uB2C8\uB2E4: ${hit.relativePath}`);
          continue;
        }
        activeLoraIds.add(hit.id);
        loras.push({ entry: hit, weight: tag.weight });
      }
    }
    const normalizedReq = {
      ...req,
      prompt: cleanedReqPrompt
    };
    const effectiveSdPreset = this.sdPresetFor(model, req.sd);
    const sdcppExtInit = (req.sdcpp_ext && typeof req.sdcpp_ext === "object" ? req.sdcpp_ext : null) || (req.sdcppExt && typeof req.sdcppExt === "object" ? req.sdcppExt : null);
    const sdcppLoadInit = sdcppExtInit && typeof sdcppExtInit.load === "object" && sdcppExtInit.load !== null ? sdcppExtInit.load : null;
    const rawExplicitTae = typeof req.tae === "string" ? req.tae.trim() : "";
    const taeDisabled = /^(none|off|disabled)$/i.test(rawExplicitTae);
    let tae = null;
    if (!taeDisabled) {
      if (rawExplicitTae) {
        tae = need(rawExplicitTae, ["vae"], "TAE");
      } else {
        const extTaeRef = typeof sdcppLoadInit?.taePath === "string" ? sdcppLoadInit.taePath.trim() : "";
        const presetTaeRef = typeof effectiveSdPreset.tae === "string" ? effectiveSdPreset.tae.trim() : "";
        if (extTaeRef && !/^(none|off|disabled)$/i.test(extTaeRef)) {
          tae = resolveCatalogTaeRef(catalog, extTaeRef);
        }
        if (!tae && presetTaeRef && !/^(none|off|disabled)$/i.test(presetTaeRef)) {
          tae = resolveCatalogTaeRef(catalog, presetTaeRef);
        }
        if (!tae) {
          tae = autoMatchFamilyTae(model, catalog, vae);
        }
      }
    }
    const taeDecodeMode = normalizePcTaeDecodeMode(
      req.tae_decode_mode ?? sdcppLoadInit?.taeDecodeMode ?? sdcppLoadInit?.tae_decode_mode ?? effectiveSdPreset.tae_decode_mode
    );
    const ontologyAdviceEnabled = this.deps.getConfig().ontologyAdviceEnabled !== false;
    const ontologyEval = evaluateSdGenerationOntology({
      model,
      vae,
      clipL,
      clipG,
      t5xxl,
      llmEncoder,
      loras,
      request: req,
      sdPreset: effectiveSdPreset,
      gpu: this.deps.getGpu?.() ?? null,
      enabled: ontologyAdviceEnabled
    });
    for (const w of ontologyEval.warnings) {
      if (!initialWarnings.includes(w)) {
        this.log(`\uC628\uD1A8\uB85C\uC9C0 \uC548\uB0B4: ${w}`);
        initialWarnings.push(w);
      }
    }
    const clampInt = (v, d, lo, hi) => {
      const n = Number(v);
      return Number.isFinite(n) ? Math.min(hi, Math.max(lo, Math.round(n))) : d;
    };
    const seed = resolveUniqueSdSeed(req.seed, this.lastRandomSeed);
    if (!(Number.isFinite(Number(req.seed)) && Number(req.seed) >= 0)) {
      this.lastRandomSeed = seed;
    }
    const id = `sd-${Date.now().toString(36)}-${randomBytes3(3).toString("hex")}`;
    const job = {
      id,
      status: "queued",
      stage: "queued",
      stageLabel: SD_STAGE_LABELS.queued,
      percent: 0,
      step: 0,
      totalSteps: clampInt(req.steps, 28, 1, 300),
      phase: SD_STAGE_LABELS.queued,
      createdAt: Date.now(),
      startedAt: null,
      finishedAt: null,
      elapsedMs: 0,
      stageStartedAt: null,
      stageElapsedMs: 0,
      stageTeMs: 0,
      stageDitMs: 0,
      stageHiresMs: 0,
      stageVaeMs: 0,
      previewDataUrl: null,
      previewStep: -1,
      error: null,
      seed,
      width: clampInt(req.width, 1024, 64, 4096),
      height: clampInt(req.height, 1024, 64, 4096),
      model: model.displayName,
      outputFile: null,
      warnings: [...initialWarnings],
      loras: []
    };
    const rec = {
      job,
      req: normalizedReq,
      ac: new AbortController(),
      cancelled: false,
      model,
      vae,
      tae,
      taeDecodeMode,
      clipL,
      clipG,
      t5xxl,
      llmEncoder,
      tokenizer,
      loras,
      imagePath: null,
      upstreamJobId: null,
      upstreamPort: 0,
      stageStartedAt: null,
      teStartedAt: null,
      ditStartedAt: null,
      hiresStartedAt: null,
      vaeStartedAt: null,
      stageTeMs: 0,
      stageDitMs: 0,
      stageHiresMs: 0,
      stageVaeMs: 0,
      hiresEnabled: false,
      pass1TotalSteps: 0,
      pass1PeakStep: 0,
      inHiresPass: false,
      hiresPassPeakStep: 0,
      previewDataUrl: null,
      previewStep: -1
    };
    this.jobs.set(id, rec);
    this.pruneJobs();
    this.abortPreloadIfActive();
    void this.processSdJob(rec);
    return job;
  }
  pruneJobs() {
    if (this.jobs.size <= 120) return;
    for (const [id, rec] of this.jobs) {
      if (this.jobs.size <= 100) break;
      if (rec.job.status === "done" || rec.job.status === "error" || rec.job.status === "cancelled") this.jobs.delete(id);
    }
  }
  getJob(id) {
    return this.jobs.get(id) ?? null;
  }
  syncJobTimers(rec, now = Date.now()) {
    const running = rec.job.status === "running";
    if (rec.job.startedAt) {
      rec.job.elapsedMs = running ? now - rec.job.startedAt : (rec.job.finishedAt || now) - rec.job.startedAt;
    }
    rec.job.stageStartedAt = rec.stageStartedAt;
    rec.job.stageElapsedMs = rec.stageStartedAt && running ? Math.max(0, now - rec.stageStartedAt) : rec.job.stageElapsedMs || 0;
    rec.job.stageTeMs = rec.stageTeMs + (running && rec.teStartedAt ? Math.max(0, now - rec.teStartedAt) : 0);
    rec.job.stageDitMs = rec.stageDitMs + (running && rec.ditStartedAt ? Math.max(0, now - rec.ditStartedAt) : 0);
    rec.job.stageHiresMs = (rec.stageHiresMs || 0) + (running && rec.hiresStartedAt ? Math.max(0, now - rec.hiresStartedAt) : 0);
    rec.job.stageVaeMs = rec.stageVaeMs + (running && rec.vaeStartedAt ? Math.max(0, now - rec.vaeStartedAt) : 0);
    rec.job.previewDataUrl = rec.previewDataUrl;
    rec.job.previewStep = rec.previewStep;
  }
  closeOpenPhaseTimers(rec, now = Date.now()) {
    if (rec.teStartedAt) {
      rec.stageTeMs += Math.max(0, now - rec.teStartedAt);
      rec.teStartedAt = null;
    }
    if (rec.ditStartedAt) {
      rec.stageDitMs += Math.max(0, now - rec.ditStartedAt);
      rec.ditStartedAt = null;
    }
    if (rec.hiresStartedAt) {
      rec.stageHiresMs = (rec.stageHiresMs || 0) + Math.max(0, now - rec.hiresStartedAt);
      rec.hiresStartedAt = null;
    }
    if (rec.vaeStartedAt) {
      rec.stageVaeMs += Math.max(0, now - rec.vaeStartedAt);
      rec.vaeStartedAt = null;
    }
  }
  enterJobPhase(rec, phase, now = Date.now()) {
    if (phase === "conditioning") {
      if (!rec.teStartedAt) {
        this.closeOpenPhaseTimers(rec, now);
        rec.teStartedAt = now;
        rec.stageStartedAt = now;
        rec.job.subStage = "conditioning";
      }
      return;
    }
    if (phase === "sampling") {
      if (!rec.ditStartedAt) {
        this.closeOpenPhaseTimers(rec, now);
        rec.ditStartedAt = now;
        rec.stageStartedAt = now;
        rec.job.subStage = "sampling";
      }
      return;
    }
    if (phase === "hires_fix") {
      if (!rec.hiresStartedAt) {
        this.closeOpenPhaseTimers(rec, now);
        rec.hiresStartedAt = now;
        rec.stageStartedAt = now;
        rec.job.stage = "hires_fix";
        rec.job.stageLabel = SD_STAGE_LABELS.hires_fix;
        rec.job.subStage = "hires_fix";
      }
      return;
    }
    if (phase === "vae_decode") {
      if (!rec.vaeStartedAt) {
        this.closeOpenPhaseTimers(rec, now);
        rec.vaeStartedAt = now;
        rec.stageStartedAt = now;
        rec.job.subStage = "vae_decode";
      }
    }
  }
  updateSdStepProgress(rec, step, total, now = Date.now()) {
    if (!(total > 0)) return;
    if (rec.hiresEnabled && !rec.inHiresPass) {
      const peak = rec.pass1PeakStep || 0;
      const totalChanged = Boolean(rec.pass1TotalSteps && total > 0 && total !== rec.pass1TotalSteps);
      if (peak > 0 && (step < peak || totalChanged)) {
        rec.inHiresPass = true;
        rec.hiresPassPeakStep = 0;
      }
    }
    if (rec.inHiresPass) {
      this.enterJobPhase(rec, "hires_fix", now);
      rec.hiresPassPeakStep = Math.max(rec.hiresPassPeakStep || 0, step);
      rec.job.step = Math.min(rec.hiresPassPeakStep, total);
      rec.job.totalSteps = total;
      const hiresPct = Math.min(90, 45 + Math.round(rec.job.step / total * 45));
      rec.job.percent = Math.max(rec.job.percent, hiresPct);
      rec.job.phase = `Hires.fix (${rec.job.step}/${total})`;
      return;
    }
    this.enterJobPhase(rec, "sampling", now);
    rec.pass1PeakStep = Math.max(rec.pass1PeakStep || 0, step);
    rec.job.step = Math.max(rec.job.step, step);
    rec.job.totalSteps = total;
    const pct = rec.hiresEnabled ? Math.min(45, 10 + Math.round(rec.job.step / total * 35)) : Math.min(93, 25 + Math.round(rec.job.step / total * 68));
    rec.job.percent = Math.max(rec.job.percent, pct);
    rec.job.phase = `\uC0D8\uD50C\uB9C1 \uC911 (${rec.job.step}/${total})`;
  }
  getJobSnapshot(id, opts) {
    const rec = this.jobs.get(id);
    if (!rec) return null;
    this.syncJobTimers(rec);
    const out = { ...rec.job };
    if (typeof opts?.lastPreviewStep === "number" && opts.lastPreviewStep >= 0 && out.previewStep === opts.lastPreviewStep) {
      out.previewDataUrl = null;
    }
    return out;
  }
  setStage(rec, stage, percent) {
    const now = Date.now();
    if (rec.job.stage !== stage) {
      if (stage === "conditioning" || stage === "sampling" || stage === "hires_fix" || stage === "vae_decode") {
        this.enterJobPhase(rec, stage, now);
      } else {
        if (stage === "cleanup" || stage === "done" || stage === "error" || stage === "cancelled") {
          this.closeOpenPhaseTimers(rec, now);
        }
        rec.stageStartedAt = now;
        rec.job.stage = stage;
        rec.job.stageLabel = SD_STAGE_LABELS[stage];
      }
    }
    rec.job.phase = SD_STAGE_LABELS[stage];
    if (percent !== void 0) rec.job.percent = percent;
    this.syncJobTimers(rec, now);
    this.emit("job", { ...rec.job });
  }
  async cancelSdJob(id) {
    const rec = this.jobs.get(id);
    if (!rec) return null;
    const st = rec.job.status;
    if (st === "done" || st === "error" || st === "cancelled") return rec.job;
    rec.cancelled = true;
    if (rec.upstreamJobId && rec.upstreamPort > 0) {
      void httpRequest({
        port: rec.upstreamPort,
        method: "POST",
        path: `/sdcpp/v1/jobs/${encodeURIComponent(rec.upstreamJobId)}/cancel`,
        body: {},
        timeoutMs: 3e3
      }).catch(() => void 0);
    }
    rec.ac.abort();
    if (st === "queued") {
      rec.job.status = "cancelled";
      rec.job.finishedAt = Date.now();
      this.setStage(rec, "cancelled", 0);
    }
    return rec.job;
  }
  prepareLoraMount(rec, workDir, probe) {
    const warnings = [];
    const normKey = (p) => {
      const n = normalizeFsPath(p);
      return process.platform === "win32" ? n.toLowerCase() : n;
    };
    const validRequested = [];
    for (const item of rec.loras) {
      if (!existsSync15(item.entry.absolutePath)) {
        const msg = `\uD65C\uC131 LoRA \uD30C\uC77C\uC774 \uB514\uC2A4\uD06C\uC5D0 \uC5C6\uC5B4 \uC801\uC6A9\uD558\uC9C0 \uBABB\uD588\uC2B5\uB2C8\uB2E4: ${item.entry.relativePath}`;
        this.log(`\uACBD\uACE0: ${msg}`);
        warnings.push(msg);
        continue;
      }
      validRequested.push(item);
    }
    const catalog = this.deps.getCatalog();
    const mountEntries = [];
    const seenAbs = /* @__PURE__ */ new Set();
    for (const m of catalog.models) {
      if (m.category !== "loras" || !m.absolutePath || !existsSync15(m.absolutePath)) continue;
      const k = normKey(m.absolutePath);
      if (seenAbs.has(k)) continue;
      seenAbs.add(k);
      mountEntries.push(m);
    }
    for (const { entry } of validRequested) {
      const k = normKey(entry.absolutePath);
      if (seenAbs.has(k)) continue;
      seenAbs.add(k);
      mountEntries.push(entry);
    }
    if (mountEntries.length === 0) {
      return { loraDir: null, modelDirs: [], stagedDir: null, items: [], warnings };
    }
    const uniqueRoots = [];
    const seenRoots = /* @__PURE__ */ new Set();
    for (const entry of mountEntries) {
      const root = normalizeFsPath(entry.rootPath || path15.dirname(entry.absolutePath));
      const key = normKey(root);
      if (!seenRoots.has(key)) {
        seenRoots.add(key);
        uniqueRoots.push(root);
      }
    }
    if (uniqueRoots.length === 1) {
      const loraDir = uniqueRoots[0];
      const items2 = validRequested.map(({ entry, weight }) => {
        const rel = normalizeSlashPath(path15.relative(loraDir, normalizeFsPath(entry.absolutePath)));
        return { entry, weight, sdPath: rel, relativePath: rel };
      });
      return { loraDir, modelDirs: [], stagedDir: null, items: items2, warnings };
    }
    const canUseMultiModelDir = (!probe || !probe.ok || probe.flags.has("--model-dir")) && uniqueRoots.every((r) => {
      const base = path15.basename(r).toLowerCase();
      const parent = normalizeFsPath(path15.dirname(r));
      return (base === "loras" || base === "lora") && parent !== "" && normKey(parent) !== normKey(r);
    });
    if (canUseMultiModelDir) {
      const modelDirs = [];
      const seenParents = /* @__PURE__ */ new Set();
      for (const r of uniqueRoots) {
        const parent = normalizeFsPath(path15.dirname(r));
        const pk = normKey(parent);
        if (!seenParents.has(pk)) {
          seenParents.add(pk);
          modelDirs.push(parent);
        }
      }
      const primaryParentKey = normKey(modelDirs[0]);
      const items2 = validRequested.map(({ entry, weight }) => {
        const root = normalizeFsPath(entry.rootPath || path15.dirname(entry.absolutePath));
        const rel = normalizeSlashPath(path15.relative(root, normalizeFsPath(entry.absolutePath)));
        const isPrimary = normKey(path15.dirname(root)) === primaryParentKey && path15.basename(root).toLowerCase() === "loras";
        const sdPath = isPrimary ? rel : `${computeSdServerRootId(root)}/${rel}`;
        return { entry, weight, sdPath, relativePath: rel };
      });
      return { loraDir: null, modelDirs, stagedDir: null, items: items2, warnings };
    }
    const sortedMount = [...mountEntries].sort(
      (a, b) => normKey(a.absolutePath).localeCompare(normKey(b.absolutePath))
    );
    const sigItems = sortedMount.map((entry) => {
      const absNorm = normKey(entry.absolutePath);
      let size = entry.sizeBytes || 0;
      let mtimeMs = entry.modifiedAt || 0;
      try {
        const st = statSync12(entry.absolutePath);
        size = st.size;
        mtimeMs = Math.round(st.mtimeMs);
      } catch {
      }
      return [absNorm, size, mtimeMs];
    });
    const setHash = createHash6("sha1").update(JSON.stringify(sigItems)).digest("hex");
    const stagedDir = normalizeFsPath(path15.join(workDir, "lora-links", setHash.slice(0, 16)));
    mkdirSync10(stagedDir, { recursive: true });
    const stagedNameByAbs = /* @__PURE__ */ new Map();
    const usedNames = /* @__PURE__ */ new Set();
    let stagedCount = 0;
    for (const entry of sortedMount) {
      const ext = path15.extname(entry.filename);
      const baseStem = path15.basename(entry.filename, ext);
      let stem = baseStem;
      let n = 1;
      while (usedNames.has(`${stem}${ext}`.toLowerCase())) {
        n += 1;
        stem = `${baseStem}_${n}`;
      }
      const fileName = `${stem}${ext}`;
      usedNames.add(fileName.toLowerCase());
      const dest = path15.join(stagedDir, fileName);
      let ok = false;
      try {
        const srcStat = statSync12(entry.absolutePath);
        if (existsSync15(dest)) {
          const dstStat = statSync12(dest);
          if (dstStat.isFile() && dstStat.size === srcStat.size) {
            ok = true;
          } else {
            rmSync9(dest, { force: true });
          }
        }
      } catch {
      }
      if (!ok) {
        try {
          linkSync(entry.absolutePath, dest);
          ok = true;
        } catch {
          try {
            copyFileSync3(entry.absolutePath, dest);
            ok = true;
          } catch (err) {
            const msg = `LoRA \uD30C\uC77C \uC900\uBE44\uC5D0 \uC2E4\uD328\uD588\uC2B5\uB2C8\uB2E4: ${entry.relativePath} (${err instanceof Error ? err.message : String(err)})`;
            this.log(`\uACBD\uACE0: ${msg}`);
            warnings.push(msg);
          }
        }
      }
      if (ok) {
        stagedCount += 1;
        stagedNameByAbs.set(normKey(entry.absolutePath), fileName);
      }
    }
    const items = [];
    for (const { entry, weight } of validRequested) {
      const fileName = stagedNameByAbs.get(normKey(entry.absolutePath));
      if (fileName) {
        items.push({ entry, weight, sdPath: fileName, relativePath: entry.relativePath });
      }
    }
    return { loraDir: stagedCount > 0 ? stagedDir : null, modelDirs: [], stagedDir, items, warnings };
  }
  prepareHiresUpscalersDir(catalog, workDir) {
    const valid = catalog.models.filter(
      (m) => m.category === "upscalers" && Boolean(m.absolutePath) && existsSync15(m.absolutePath) && !isNonModelCapabilityUpscalerName(m.filename)
    );
    if (valid.length === 0) {
      return { dir: null, stagedDir: null, entries: [] };
    }
    const normKey = (p) => {
      const n = normalizeFsPath(p);
      return process.platform === "win32" ? n.toLowerCase() : n;
    };
    const uniqueParents = [];
    const seenParents = /* @__PURE__ */ new Set();
    for (const entry of valid) {
      const parent = normalizeFsPath(path15.dirname(entry.absolutePath));
      const pk = normKey(parent);
      if (!seenParents.has(pk)) {
        seenParents.add(pk);
        uniqueParents.push(parent);
      }
    }
    if (uniqueParents.length === 1) {
      return {
        dir: uniqueParents[0],
        stagedDir: null,
        entries: valid.map((entry) => ({
          entry,
          stem: stripFileExt(entry.filename),
          fileName: entry.filename
        }))
      };
    }
    const sorted = [...valid].sort(
      (a, b) => normKey(a.absolutePath).localeCompare(normKey(b.absolutePath))
    );
    const sigItems = sorted.map((entry) => {
      let size = entry.sizeBytes || 0;
      let mtimeMs = entry.modifiedAt || 0;
      try {
        const st = statSync12(entry.absolutePath);
        size = st.size;
        mtimeMs = Math.round(st.mtimeMs);
      } catch {
      }
      return [normKey(entry.absolutePath), size, mtimeMs];
    });
    const setHash = createHash6("sha1").update(JSON.stringify(sigItems)).digest("hex");
    const stagedDir = normalizeFsPath(path15.join(workDir, "upscaler-links", setHash.slice(0, 16)));
    mkdirSync10(stagedDir, { recursive: true });
    const entries = [];
    const usedNames = /* @__PURE__ */ new Set();
    for (const entry of sorted) {
      const ext = path15.extname(entry.filename);
      const baseStem = path15.basename(entry.filename, ext);
      let stem = baseStem;
      let n = 1;
      while (usedNames.has(`${stem}${ext}`.toLowerCase())) {
        n += 1;
        stem = `${baseStem}_${n}`;
      }
      const fileName = `${stem}${ext}`;
      usedNames.add(fileName.toLowerCase());
      const dest = path15.join(stagedDir, fileName);
      let ok = false;
      try {
        const srcStat = statSync12(entry.absolutePath);
        if (existsSync15(dest)) {
          const dstStat = statSync12(dest);
          if (dstStat.isFile() && dstStat.size === srcStat.size) ok = true;
          else rmSync9(dest, { force: true });
        }
      } catch {
      }
      if (!ok) {
        try {
          linkSync(entry.absolutePath, dest);
          ok = true;
        } catch {
          try {
            copyFileSync3(entry.absolutePath, dest);
            ok = true;
          } catch {
            ok = false;
          }
        }
      }
      if (ok) entries.push({ entry, stem, fileName });
    }
    return { dir: entries.length > 0 ? stagedDir : null, stagedDir: entries.length > 0 ? stagedDir : null, entries };
  }
  pruneStagedPoolDirs(workDir, maxKeep = 8) {
    const normKey = (p) => {
      const n = normalizeFsPath(p);
      return process.platform === "win32" ? n.toLowerCase() : n;
    };
    const activeSet = /* @__PURE__ */ new Set();
    if (this.sd?.stagedLoraDir) activeSet.add(normKey(this.sd.stagedLoraDir));
    if (this.sd?.stagedUpscalersDir) activeSet.add(normKey(this.sd.stagedUpscalersDir));
    for (const poolName of ["lora-links", "upscaler-links"]) {
      const poolDir = path15.join(workDir, poolName);
      if (!existsSync15(poolDir)) continue;
      try {
        const subdirs = readdirSync6(poolDir, { withFileTypes: true }).filter((d) => d.isDirectory()).map((d) => {
          const full = normalizeFsPath(path15.join(poolDir, d.name));
          let mtimeMs = 0;
          try {
            mtimeMs = statSync12(full).mtimeMs;
          } catch {
            mtimeMs = 0;
          }
          return { full, key: normKey(full), mtimeMs };
        }).sort((a, b) => b.mtimeMs - a.mtimeMs);
        for (let i = maxKeep; i < subdirs.length; i += 1) {
          if (activeSet.has(subdirs[i].key)) continue;
          try {
            rmSync9(subdirs[i].full, { recursive: true, force: true });
          } catch {
          }
        }
      } catch {
      }
    }
  }
  async verifyLorasWithSdServer(sdProc, mount, signal) {
    const warnings = [];
    if (mount.items.length === 0) return { items: [], warnings };
    const mountSig = JSON.stringify({
      loraDir: mount.loraDir || "",
      modelDirs: mount.modelDirs,
      stagedDir: mount.stagedDir || ""
    });
    let serverLoras = null;
    if (!sdProc.exited && sdProc.cachedServerLorasSig === mountSig && Array.isArray(sdProc.cachedServerLoras)) {
      serverLoras = sdProc.cachedServerLoras;
    } else {
      try {
        const res = await httpRequest({ port: sdProc.port, method: "GET", path: "/sdapi/v1/loras", signal, timeoutMs: 5e3 });
        if (res.status >= 200 && res.status < 300) {
          const parsed = JSON.parse(res.text);
          if (Array.isArray(parsed)) {
            serverLoras = parsed.filter((x) => Boolean(x && typeof x === "object"));
            if (!sdProc.exited) {
              sdProc.cachedServerLorasSig = mountSig;
              sdProc.cachedServerLoras = serverLoras;
            }
          }
        }
      } catch {
        serverLoras = null;
      }
    }
    if (!serverLoras) {
      return { items: mount.items, warnings };
    }
    const verified = [];
    const formatServerLorasSummary = () => {
      if (!serverLoras || serverLoras.length === 0) return "\uBAA9\uB85D \uBE44\uC5B4 \uC788\uC74C(0\uAC1C)";
      const preview = serverLoras.slice(0, 15).map((s) => s.path || s.display_path || s.name || "(\uC54C \uC218 \uC5C6\uC74C)").join(", ");
      return `${serverLoras.length}\uAC1C [${preview}${serverLoras.length > 15 ? ", ..." : ""}]`;
    };
    const normStr = (v) => typeof v === "string" ? normalizeSlashPath(v).toLowerCase() : "";
    for (const item of mount.items) {
      const targetNorm = normalizeSlashPath(item.sdPath).toLowerCase();
      const absNorm = normalizeSlashPath(item.entry.absolutePath).toLowerCase();
      const relNorm = normalizeSlashPath(item.relativePath).toLowerCase();
      let matched;
      if (mount.stagedDir) {
        matched = serverLoras.find((s) => typeof s.path === "string" && s.path === item.sdPath) || serverLoras.find((s) => normStr(s.path) === targetNorm) || serverLoras.find((s) => normStr(s.display_path) === targetNorm) || serverLoras.find((s) => normStr(s.display_path) === absNorm);
      } else if (mount.modelDirs.length > 0) {
        matched = serverLoras.find((s) => normStr(s.display_path) === absNorm);
        if (!matched) {
          const byDisp = serverLoras.filter((s) => normStr(s.display_path) === relNorm);
          if (byDisp.length === 1) matched = byDisp[0];
        }
        if (!matched) {
          const bySuffix = serverLoras.filter((s) => {
            const p = normStr(s.path);
            return p === relNorm || p.endsWith(`/${relNorm}`);
          });
          if (bySuffix.length === 1) matched = bySuffix[0];
        }
        if (!matched) {
          matched = serverLoras.find((s) => typeof s.path === "string" && s.path === item.sdPath) || serverLoras.find((s) => normStr(s.path) === targetNorm);
        }
      } else {
        matched = serverLoras.find((s) => typeof s.path === "string" && s.path === item.sdPath) || serverLoras.find((s) => normStr(s.path) === targetNorm) || serverLoras.find((s) => normStr(s.display_path) === absNorm) || serverLoras.find((s) => normStr(s.display_path) === relNorm);
      }
      if (matched && typeof matched.path === "string" && matched.path) {
        verified.push({ ...item, sdPath: matched.path });
      } else {
        const msg = `sd-server\uAC00 LoRA\uB97C \uC778\uC2DD\uD558\uC9C0 \uBABB\uD574 \uC81C\uC678\uD588\uC2B5\uB2C8\uB2E4: ${item.entry.relativePath} (\uC6D0\uBCF8: ${item.entry.absolutePath}, \uC694\uCCAD: ${item.sdPath}, \uC11C\uBC84 \uC751\uB2F5: ${formatServerLorasSummary()})`;
        this.log(`\uACBD\uACE0: ${msg}`);
        warnings.push(msg);
      }
    }
    return { items: verified, warnings };
  }
  normalizePreviewDataUrl(rawB64, mimeHint) {
    const clean = String(rawB64 || "").trim();
    if (!clean) return null;
    if (clean.startsWith("data:image/")) return clean;
    const b64 = clean.replace(/^data:[^;]+;base64,/i, "");
    if (!b64) return null;
    let mime = (mimeHint || "").trim();
    if (!mime) {
      if (b64.startsWith("/9j/")) mime = "image/jpeg";
      else if (b64.startsWith("UklGR")) mime = "image/webp";
      else mime = "image/png";
    }
    return `data:${mime};base64,${b64}`;
  }
  parseSdProgress(rec, line2) {
    const now = Date.now();
    const m = line2.match(/(\d+)\s*\/\s*(\d+)\s*-\s*[\d.]+\s*(?:s\/it|it\/s)/);
    if (m) {
      const step = Number(m[1]);
      const total = Number(m[2]);
      if (!(total > 0)) return;
      this.updateSdStepProgress(rec, step, total, now);
      this.syncJobTimers(rec, now);
      this.emit("job", { ...rec.job });
      return;
    }
    if (rec.hiresEnabled && !rec.inHiresPass && (rec.ditStartedAt || (rec.pass1PeakStep || 0) > 0) && /hires|second\s+pass|high[\s-]?res|upscal(?:ing|e)\s+latent/i.test(line2)) {
      rec.inHiresPass = true;
      rec.hiresPassPeakStep = 0;
      this.enterJobPhase(rec, "hires_fix", now);
      rec.job.percent = Math.max(rec.job.percent, 46);
      rec.job.phase = "Hires.fix \uC801\uC6A9 \uC911...";
      this.syncJobTimers(rec, now);
      this.emit("job", { ...rec.job });
      return;
    }
    if (/get_learned_condition|conditioning|encode_prompt|text_encoder/i.test(line2) && !rec.ditStartedAt && !rec.inHiresPass) {
      this.enterJobPhase(rec, "conditioning", now);
      rec.job.percent = Math.max(rec.job.percent, rec.hiresEnabled ? 8 : 20);
      rec.job.phase = "\uD504\uB86C\uD504\uD2B8 \uC778\uCF54\uB529 \uC911...";
      this.syncJobTimers(rec, now);
      this.emit("job", { ...rec.job });
      return;
    }
    if (/decode_first_stage|vae\s*decode|decoding\s+latent/i.test(line2)) {
      this.enterJobPhase(rec, "vae_decode", now);
      rec.job.percent = Math.max(rec.job.percent, rec.hiresEnabled ? 92 : 94);
      rec.job.phase = "VAE \uB514\uCF54\uB529 \uC911...";
      this.syncJobTimers(rec, now);
      this.emit("job", { ...rec.job });
    }
  }
  async processSdJob(rec) {
    const release = await this.acquire();
    const job = rec.job;
    const cfg = this.deps.getConfig();
    if (rec.cancelled) {
      if (job.status !== "cancelled") {
        job.status = "cancelled";
        job.finishedAt = Date.now();
        this.setStage(rec, "cancelled", 0);
      }
      release();
      return;
    }
    let stagedLoraDir = null;
    let succeeded = false;
    let outcome = "done";
    try {
      this.current = { kind: "sd", abort: () => rec.ac.abort() };
      job.status = "running";
      job.startedAt = Date.now();
      const signal = rec.ac.signal;
      if (this.llm) {
        this.setStage(rec, "unloading_llm", 3);
        await this.unloadLlmForMediaSwitch();
      }
      await this.releaseGpuAudioForVram("\uC774\uBBF8\uC9C0 \uC0DD\uC131");
      if (signal.aborted) throw new DOMException("Aborted", "AbortError");
      const { binary, prefix, env } = this.sdBinary();
      const probe = await probeSupportedFlags(binary, prefix, env);
      const preset = this.sdPresetFor(rec.model, rec.req.sd);
      let tokenizerPath = rec.tokenizer?.absolutePath;
      if (!tokenizerPath) {
        const autoTok = await resolveAutoSdTokenizer({
          model: rec.model,
          llmEncoder: rec.llmEncoder,
          catalog: this.deps.getCatalog(),
          runtimeDir: cfg.runtime_dir,
          extraArgs: preset.extra_args,
          signal,
          log: (m) => this.log(m)
        });
        if (autoTok.path) tokenizerPath = autoTok.path;
        if (autoTok.warning) job.warnings.push(autoTok.warning);
      }
      const lora = this.prepareLoraMount(rec, cfg.runtime_dir, probe);
      const upscalerMount = this.prepareHiresUpscalersDir(this.deps.getCatalog(), cfg.runtime_dir);
      stagedLoraDir = lora.stagedDir;
      job.warnings.push(...lora.warnings);
      const isCheckpoint = rec.model.category === "checkpoints";
      const argInput = {
        host: "127.0.0.1",
        port: 0,
        checkpointPath: isCheckpoint ? rec.model.absolutePath : void 0,
        diffusionModelPath: isCheckpoint ? void 0 : rec.model.absolutePath,
        vaePath: rec.vae?.absolutePath,
        taePath: rec.tae?.absolutePath,
        taePreviewOnly: rec.taeDecodeMode !== "fast_decode",
        clipLPath: rec.clipL?.absolutePath,
        clipGPath: rec.clipG?.absolutePath,
        t5xxlPath: rec.t5xxl?.absolutePath,
        llmEncoderPath: rec.llmEncoder?.absolutePath,
        tokenizerPath,
        hiresUpscalersDir: upscalerMount.dir || void 0,
        loraDir: lora.loraDir || void 0,
        modelDirs: lora.modelDirs.length > 0 ? lora.modelDirs : void 0,
        gpu: this.deps.getGpu?.() ?? null,
        preset,
        probe
      };
      const keyArgs = buildSdArgs(argInput);
      const key = createHash6("sha1").update(JSON.stringify(keyArgs.args)).digest("hex");
      this.lastSdWarnings = keyArgs.warnings;
      job.warnings.push(...keyArgs.warnings);
      if (this.sd && !this.sd.exited && this.sd.key === key) {
        this.clearSdTimer();
        if (lora.stagedDir) this.sd.stagedLoraDir = lora.stagedDir;
        if (upscalerMount.dir) this.sd.hiresUpscalersDir = upscalerMount.dir;
        if (upscalerMount.stagedDir) this.sd.stagedUpscalersDir = upscalerMount.stagedDir;
      } else {
        if (this.sd) {
          this.clearSdTimer();
          this.setState("UNLOADING");
          const old = this.sd;
          this.sd = null;
          await this.stopProc(old);
        }
        this.setStage(rec, "loading_sd", 10);
        this.setState("SD_LOADING");
        const port = await findFreePort();
        const built = buildSdArgs({ ...argInput, port });
        this.log(`sd-server \uC2E4\uD589 \uC778\uC790: ${built.args.join(" ")}`);
        const proc = this.spawnManaged({
          kind: "sd",
          binary,
          prefixArgs: prefix,
          args: built.args,
          env,
          port,
          key,
          modelId: rec.model.id,
          modelName: rec.model.displayName
        });
        proc.stagedLoraDir = lora.stagedDir;
        proc.hiresUpscalersDir = upscalerMount.dir;
        proc.stagedUpscalersDir = upscalerMount.stagedDir;
        this.sd = proc;
        try {
          await this.waitReady(proc, () => tcpReady(port), cfg.sd_load_timeout_sec * 1e3, signal, "\uC774\uBBF8\uC9C0 \uBAA8\uB378");
        } catch (err) {
          await this.stopProc(proc);
          if (this.sd === proc) this.sd = null;
          throw err;
        }
      }
      const sdProc = this.sd;
      if (signal.aborted) throw new DOMException("Aborted", "AbortError");
      this.setStage(rec, "generating", 25);
      this.setState("SD_GENERATING");
      let lastLoggedStep = -1;
      const onLine = (line2) => {
        this.parseSdProgress(rec, line2);
        const stepMatch = line2.match(/(\d+)\s*\/\s*(\d+)\s*-\s*[\d.]+\s*(?:s\/it|it\/s)/);
        if (stepMatch) {
          const stepNum = Number(stepMatch[1]);
          if (stepNum !== lastLoggedStep) {
            lastLoggedStep = stepNum;
            this.log(`sd-server: ${line2}`);
          }
          return;
        }
        if (/lora|sampl|step|generat|decode|condition|completed|taking|elapsed|\[W\]|\[E\]|\b(?:ms|s\/it|it\/s)\b/i.test(line2)) {
          this.log(`sd-server: ${line2}`);
        }
      };
      sdProc.lineListeners.add(onLine);
      let body;
      try {
        const verifiedLoras = await this.verifyLorasWithSdServer(sdProc, lora, signal);
        job.warnings.push(...verifiedLoras.warnings);
        const activeLoras = verifiedLoras.items;
        const prompt = sanitizeSdCppPromptAttention(
          stripRedundantLoraTags(
            rec.req.prompt.trim(),
            activeLoras.map((l) => l.entry)
          )
        );
        const negativePrompt = sanitizeSdCppPromptAttention(rec.req.negative_prompt || "");
        body = {
          prompt,
          negative_prompt: negativePrompt,
          width: job.width,
          height: job.height,
          steps: job.totalSteps,
          cfg_scale: typeof rec.req.cfg_scale === "number" ? rec.req.cfg_scale : 6.5,
          seed: job.seed,
          batch_size: 1
        };
        if (activeLoras.length > 0) {
          body.lora = activeLoras.map((l) => ({
            path: l.sdPath,
            multiplier: l.weight,
            is_high_noise: false
          }));
          const appliedSummary = activeLoras.map((l) => ({
            id: l.entry.id,
            name: l.entry.displayName,
            path: l.sdPath,
            relativePath: l.entry.relativePath,
            weight: l.weight
          }));
          job.loras = appliedSummary;
          const dirDesc = lora.loraDir ? `--lora-model-dir=${lora.loraDir}` : lora.modelDirs.map((d) => `--model-dir=${d}`).join(" ");
          this.log(
            `SD LoRA \uC801\uC6A9 (${activeLoras.length}\uAC1C, ${dirDesc}): ${activeLoras.map((l) => `${l.sdPath}=${l.weight}`).join(", ")}`
          );
        }
        if (rec.req.sampler) body.sampler_name = rec.req.sampler;
        if (rec.req.scheduler) body.scheduler = rec.req.scheduler;
        if (typeof rec.req.clip_skip === "number" && rec.req.clip_skip > 0) body.clip_skip = rec.req.clip_skip;
        if (typeof rec.req.flow_shift === "number" && Number.isFinite(rec.req.flow_shift)) body.flow_shift = rec.req.flow_shift;
        if (typeof rec.req.guidance === "number" && Number.isFinite(rec.req.guidance)) body.guidance = rec.req.guidance;
        if (typeof rec.req.distilled_guidance === "number" && Number.isFinite(rec.req.distilled_guidance)) {
          body.distilled_guidance = rec.req.distilled_guidance;
        }
        let endpoint = "/sdapi/v1/txt2img";
        if (rec.req.init_image) {
          endpoint = "/sdapi/v1/img2img";
          body.init_images = [String(rec.req.init_image).replace(/^data:image\/[a-z]+;base64,/i, "")];
          body.denoising_strength = typeof rec.req.denoising_strength === "number" ? rec.req.denoising_strength : 0.65;
        }
        const effLoraMode = resolveEffectiveLoraApplyMode(sdProc.args, preset);
        const guidanceDesc = body.guidance !== void 0 ? String(body.guidance) : body.distilled_guidance !== void 0 ? String(body.distilled_guidance) : "default";
        const distilledExtra = body.guidance !== void 0 && body.distilled_guidance !== void 0 ? `, distilled_guidance=${body.distilled_guidance}` : "";
        this.log(
          `SD \uC0DD\uC131 \uD30C\uB77C\uBBF8\uD130: steps=${body.steps}, cfg_scale=${body.cfg_scale}, sampler=${body.sampler_name ?? "default"}, scheduler=${body.scheduler ?? "default"}, clip_skip=${body.clip_skip ?? "default"}, flow_shift=${body.flow_shift ?? "auto"}, guidance=${guidanceDesc}${distilledExtra}, lora_apply_mode=${effLoraMode}`
        );
        rec.upstreamPort = sdProc.port;
        this.enterJobPhase(rec, "conditioning");
        let b64 = "";
        const sdcppExtRaw = (rec.req.sdcpp_ext && typeof rec.req.sdcpp_ext === "object" ? rec.req.sdcpp_ext : null) || (rec.req.sdcppExt && typeof rec.req.sdcppExt === "object" ? rec.req.sdcppExt : null);
        const sdcppGenExt = sdcppExtRaw && typeof sdcppExtRaw.generate === "object" && sdcppExtRaw.generate !== null ? sdcppExtRaw.generate : null;
        let useLegacyTxt2Img = false;
        const hasRefImages = Array.isArray(rec.req.ref_images) && rec.req.ref_images.length > 0;
        const hasInputImage = Boolean(rec.req.init_image) || hasRefImages;
        const guidanceObj = buildSdcppGuidance({
          cfgScale: Number(body.cfg_scale),
          distilledGuidance: typeof body.distilled_guidance === "number" ? body.distilled_guidance : void 0,
          guidance: typeof body.guidance === "number" ? body.guidance : void 0,
          hasInputImage,
          imgCfg: typeof rec.req.img_cfg === "number" ? rec.req.img_cfg : void 0
        });
        const rawSlg = (sdcppGenExt?.slg && typeof sdcppGenExt.slg === "object" ? sdcppGenExt.slg : null) || (rec.req.slg && typeof rec.req.slg === "object" ? rec.req.slg : null);
        if (rawSlg) {
          const slgScale = numVal(rawSlg.scale);
          if (slgScale !== void 0 && slgScale > 0) {
            const slgOut = { scale: slgScale };
            const layers = parseNumberList(rawSlg.layers ?? rawSlg.skipLayers ?? rawSlg.skip_layers, true);
            if (layers && layers.length > 0) slgOut.layers = layers;
            const layerStart = numVal(rawSlg.layer_start ?? rawSlg.layerStart);
            if (layerStart !== void 0) slgOut.layer_start = layerStart;
            const layerEnd = numVal(rawSlg.layer_end ?? rawSlg.layerEnd);
            if (layerEnd !== void 0) slgOut.layer_end = layerEnd;
            guidanceObj.slg = slgOut;
          }
        }
        const sampleParamsObj = {
          sample_steps: job.totalSteps,
          guidance: guidanceObj
        };
        if (typeof body.sampler_name === "string" && body.sampler_name) {
          sampleParamsObj.sample_method = body.sampler_name;
        }
        if (typeof body.scheduler === "string" && body.scheduler) {
          sampleParamsObj.scheduler = body.scheduler;
        }
        const activeModelHint = `${rec.model.displayName} ${rec.model.filename} ${rec.model.relativePath}`;
        const explicitFlowShift = numVal(
          body.flow_shift ?? sdcppGenExt?.flowShift ?? sdcppGenExt?.flow_shift
        );
        const wantsAutoFlowShift = rec.req.auto_flow_shift === true || sdcppGenExt?.autoFlowShift === true || sdcppGenExt?.auto_flow_shift === true;
        const isFlowMatchingModel = rec.model.category === "diffusion_models" ? !/\b(sdxl|sd15|sd1\.5|illustrious|noobai|pony)\b/i.test(activeModelHint) : isFlowMatchingDitModelName(activeModelHint);
        const effFlowShift = explicitFlowShift !== void 0 ? explicitFlowShift : wantsAutoFlowShift && isFlowMatchingModel ? computeAdaptiveDitFlowShift(job.width, job.height) : void 0;
        if (effFlowShift !== void 0) {
          sampleParamsObj.flow_shift = effFlowShift;
          body.flow_shift = effFlowShift;
        }
        const effEta = numVal(rec.req.eta ?? sdcppGenExt?.eta);
        if (effEta !== void 0) {
          sampleParamsObj.eta = effEta;
        }
        const effTimestepShift = numVal(
          rec.req.shifted_timestep ?? rec.req.timestep_shift ?? sdcppGenExt?.timestepShift ?? sdcppGenExt?.shifted_timestep
        );
        if (effTimestepShift !== void 0) {
          sampleParamsObj.shifted_timestep = Math.round(effTimestepShift);
        }
        const rawCustomSigmasInput = rec.req.custom_sigmas ?? sdcppGenExt?.customSigmas ?? sdcppGenExt?.custom_sigmas;
        const hasManualCustomSigmas = typeof rawCustomSigmasInput === "string" && rawCustomSigmasInput.trim().length > 0 || Array.isArray(rawCustomSigmasInput) && rawCustomSigmasInput.length > 0;
        const effCustomSigmas = parseCustomSigmasList(rawCustomSigmasInput) || (!hasManualCustomSigmas && job.totalSteps === 8 && isQwenImage21TurboModelName(activeModelHint) ? [...QWEN_IMAGE_2_1_TURBO_CUSTOM_SIGMAS] : void 0);
        if (effCustomSigmas && effCustomSigmas.length >= 2) {
          sampleParamsObj.custom_sigmas = effCustomSigmas;
        }
        const batchCount = typeof rec.req.batch_count === "number" && Number.isFinite(rec.req.batch_count) ? Math.max(1, Math.min(8, Math.round(rec.req.batch_count))) : 1;
        const previewExplicit = typeof rec.req.preview === "string" ? rec.req.preview.trim().toLowerCase() : "";
        const previewDisabled = previewExplicit === "none" || sdcppGenExt?.showDiffusionProcess === false;
        const effectivePreview = previewDisabled ? "none" : rec.tae?.absolutePath ? "tae" : previewExplicit === "tae" || previewExplicit === "proj" ? previewExplicit : "proj";
        const rawPreviewInterval = numVal(
          rec.req.preview_interval ?? sdcppGenExt?.previewInterval ?? sdcppGenExt?.preview_interval
        );
        const effectivePreviewInterval = rawPreviewInterval !== void 0 && rawPreviewInterval >= 1 ? Math.round(rawPreviewInterval) : job.totalSteps >= 16 ? 4 : 2;
        const imgGenBody = {
          prompt,
          negative_prompt: negativePrompt,
          width: job.width,
          height: job.height,
          seed: job.seed,
          batch_count: batchCount,
          embed_image_metadata: true,
          output_format: "png",
          output_compression: 100,
          preview: effectivePreview,
          preview_interval: effectivePreviewInterval,
          sample_params: sampleParamsObj
        };
        if (typeof body.clip_skip === "number") {
          imgGenBody.clip_skip = body.clip_skip;
        }
        if (Array.isArray(body.lora) && body.lora.length > 0) {
          imgGenBody.lora = body.lora;
        }
        if (rec.req.init_image) {
          imgGenBody.init_image = String(rec.req.init_image).replace(/^data:image\/[a-zA-Z0-9+.-]+;base64,/i, "");
          imgGenBody.strength = typeof rec.req.denoising_strength === "number" ? rec.req.denoising_strength : 0.65;
        }
        if (hasRefImages && Array.isArray(rec.req.ref_images)) {
          imgGenBody.ref_images = rec.req.ref_images.filter((x) => typeof x === "string" && x.trim().length > 0).map((x) => x.replace(/^data:image\/[a-zA-Z0-9+.-]+;base64,/i, ""));
        }
        const rawSc = (sdcppGenExt?.stepCache && typeof sdcppGenExt.stepCache === "object" ? sdcppGenExt.stepCache : null) || (rec.req.stepCache && typeof rec.req.stepCache === "object" ? rec.req.stepCache : null);
        const mergedSc = {
          ...rawSc || {},
          ...rec.req.cache_mode !== void 0 ? { mode: rec.req.cache_mode } : {},
          ...rec.req.cache_option !== void 0 ? { cache_option: rec.req.cache_option } : {},
          ...rec.req.scm_mask !== void 0 ? { scmMask: rec.req.scm_mask } : {},
          ...rec.req.scm_policy_dynamic !== void 0 ? { scmPolicyDynamic: rec.req.scm_policy_dynamic } : {}
        };
        const normCacheMode = normalizePcStepCacheMode(mergedSc.mode);
        const allowLowStepCache = mergedSc.allowLowStepCache === true || mergedSc.allow_low_step_cache === true;
        const lowStepGuarded = Boolean(normCacheMode) && normCacheMode !== "disabled" && job.totalSteps <= SDCPP_LOW_STEP_CACHE_LIMIT && !allowLowStepCache;
        if (normCacheMode && !lowStepGuarded) {
          imgGenBody.cache_mode = normCacheMode;
          if (normCacheMode !== "disabled") {
            const cacheOption = serializePcStepCacheOption(mergedSc, normCacheMode);
            if (cacheOption) imgGenBody.cache_option = cacheOption;
            const scmMask = typeof mergedSc.scmMask === "string" && mergedSc.scmMask.trim() ? mergedSc.scmMask.trim() : typeof mergedSc.scm_mask === "string" && mergedSc.scm_mask.trim() ? mergedSc.scm_mask.trim() : "";
            if (scmMask) imgGenBody.scm_mask = scmMask;
            if (typeof mergedSc.scmPolicyDynamic === "boolean") {
              imgGenBody.scm_policy_dynamic = mergedSc.scmPolicyDynamic;
            } else if (typeof mergedSc.scm_policy_dynamic === "boolean") {
              imgGenBody.scm_policy_dynamic = mergedSc.scm_policy_dynamic;
            } else if (mergedSc.scmPolicy === "dynamic") {
              imgGenBody.scm_policy_dynamic = true;
            } else if (mergedSc.scmPolicy === "static") {
              imgGenBody.scm_policy_dynamic = false;
            }
          }
        }
        const rawHires = (sdcppGenExt?.hiresFix && typeof sdcppGenExt.hiresFix === "object" ? sdcppGenExt.hiresFix : null) || (rec.req.hires && typeof rec.req.hires === "object" ? rec.req.hires : null) || (rec.req.hiresFix && typeof rec.req.hiresFix === "object" ? rec.req.hiresFix : null);
        const hiresEnabledFlag = rawHires?.enabled === true || rawHires?.enabled === "on" || rawHires?.enabled === void 0 && rec.req.enable_hr === true;
        let hiresTargetLongEdge = 0;
        if (hiresEnabledFlag) {
          rec.hiresEnabled = true;
          rec.pass1TotalSteps = job.totalSteps;
          rec.pass1PeakStep = 0;
          rec.inHiresPass = false;
          rec.hiresPassPeakStep = 0;
          const hiresObj = { enabled: true };
          const explicitMode = typeof rawHires?.upscaler === "string" ? rawHires.upscaler.trim() : "";
          const modelField = typeof rawHires?.upscalerModel === "string" ? rawHires.upscalerModel.trim() : "";
          const legacyHrUp = typeof rec.req.hr_upscaler === "string" ? rec.req.hr_upscaler.trim() : "";
          let rawUp = "";
          if (explicitMode && !/^(default|none|null|off|disabled)$/i.test(explicitMode)) {
            if (/^(esrgan|model)$/i.test(explicitMode)) {
              rawUp = modelField || "Latent (bicubic antialiased)";
            } else {
              rawUp = explicitMode;
            }
          } else if (!explicitMode || explicitMode.toLowerCase() === "default") {
            rawUp = modelField || legacyHrUp || "Latent (bicubic antialiased)";
          }
          const resolvedUp = resolveHiresUpscalerName(rawUp, this.deps.getCatalog(), upscalerMount.entries);
          if (resolvedUp) hiresObj.upscaler = resolvedUp;
          const hrScale = numVal(rawHires?.scale ?? rec.req.hr_scale);
          if (hrScale !== void 0 && hrScale > 0) hiresObj.scale = hrScale;
          const hrW = numVal(rawHires?.target_width ?? rawHires?.width ?? rec.req.hr_resize_x);
          if (hrW !== void 0 && hrW > 0) hiresObj.target_width = Math.round(hrW);
          const hrH = numVal(rawHires?.target_height ?? rawHires?.height ?? rec.req.hr_resize_y);
          if (hrH !== void 0 && hrH > 0) hiresObj.target_height = Math.round(hrH);
          const hrSteps = numVal(rawHires?.steps ?? rec.req.hr_steps ?? rec.req.hr_second_pass_steps);
          if (hrSteps !== void 0 && hrSteps > 0) hiresObj.steps = Math.round(hrSteps);
          const hrDenoise = numVal(rawHires?.denoising_strength ?? rawHires?.denoisingStrength);
          if (hrDenoise !== void 0 && hrDenoise >= 0 && hrDenoise <= 1) {
            hiresObj.denoising_strength = hrDenoise;
          }
          const hrTile = numVal(rawHires?.upscale_tile_size ?? rawHires?.tileSize ?? rec.req.hr_tile_size);
          if (hrTile !== void 0 && hrTile > 0) {
            hiresObj.upscale_tile_size = Math.round(hrTile);
          }
          const hrSigmas = parseCustomSigmasList(rawHires?.custom_sigmas ?? rawHires?.customSigmas);
          if (hrSigmas && hrSigmas.length >= 2) {
            hiresObj.custom_sigmas = hrSigmas;
          }
          const effHrW = typeof hiresObj.target_width === "number" ? hiresObj.target_width : typeof hiresObj.scale === "number" ? Math.round(job.width * hiresObj.scale) : job.width;
          const effHrH = typeof hiresObj.target_height === "number" ? hiresObj.target_height : typeof hiresObj.scale === "number" ? Math.round(job.height * hiresObj.scale) : job.height;
          hiresTargetLongEdge = Math.max(effHrW, effHrH);
          imgGenBody.hires = hiresObj;
        }
        const rawVt = (sdcppGenExt?.vaeTiling && typeof sdcppGenExt.vaeTiling === "object" ? sdcppGenExt.vaeTiling : null) || (rec.req.vae_tiling_params && typeof rec.req.vae_tiling_params === "object" ? rec.req.vae_tiling_params : null) || (rec.req.vaeTiling && typeof rec.req.vaeTiling === "object" ? rec.req.vaeTiling : null);
        const explicitVtEnabled = typeof rawVt?.enabled === "boolean" ? rawVt.enabled : rawVt?.enabled === "on" ? true : rawVt?.enabled === "off" ? false : void 0;
        const effectiveLongEdge = Math.max(job.width, job.height, hiresTargetLongEdge);
        const autoVaeTile = effectiveLongEdge >= 1280 || Boolean(preset.vae_tiling);
        const vaeTilingEnabled = explicitVtEnabled === false ? false : explicitVtEnabled === true ? true : autoVaeTile;
        const vtTileW = numVal(rawVt?.tile_size_w ?? rawVt?.tileSizeX);
        const vtTileH = numVal(rawVt?.tile_size_h ?? rawVt?.tileSizeY);
        const vtOverlap = numVal(rawVt?.target_overlap ?? rawVt?.targetOverlap);
        const vtRelW = numVal(rawVt?.rel_size_w ?? rawVt?.relSizeX);
        const vtRelH = numVal(rawVt?.rel_size_h ?? rawVt?.relSizeY);
        const vaeTilingParams = { enabled: vaeTilingEnabled };
        if (vaeTilingEnabled) {
          const defaultTilePx = preset.vae_tile_size > 0 ? preset.vae_tile_size : 512;
          if (vtTileW !== void 0 && vtTileW > 0) vaeTilingParams.tile_size_w = Math.round(vtTileW);
          else if (!(vtRelW !== void 0 && vtRelW > 0)) vaeTilingParams.tile_size_w = defaultTilePx;
          if (vtTileH !== void 0 && vtTileH > 0) vaeTilingParams.tile_size_h = Math.round(vtTileH);
          else if (!(vtRelH !== void 0 && vtRelH > 0)) vaeTilingParams.tile_size_h = defaultTilePx;
          if (vtOverlap !== void 0 && vtOverlap > 0) {
            vaeTilingParams.target_overlap = vtOverlap;
          } else {
            vaeTilingParams.target_overlap = typeof preset.vae_tile_overlap === "number" && Number.isFinite(preset.vae_tile_overlap) ? preset.vae_tile_overlap : 0.125;
          }
          if (vtRelW !== void 0 && vtRelW > 0) vaeTilingParams.rel_size_w = vtRelW;
          if (vtRelH !== void 0 && vtRelH > 0) vaeTilingParams.rel_size_h = vtRelH;
        }
        imgGenBody.vae_tiling_params = vaeTilingParams;
        const submitRes = await httpRequest({
          port: sdProc.port,
          method: "POST",
          path: "/sdcpp/v1/img_gen",
          body: imgGenBody,
          signal,
          timeoutMs: 1e4
        }).catch(() => null);
        if (!submitRes || submitRes.status === 404 || submitRes.status === 405 || submitRes.status === 501) {
          useLegacyTxt2Img = true;
        } else if (submitRes.status < 200 || submitRes.status >= 300) {
          const errDetail = sdProc.logs.slice(-20).filter((l) => /\[E\]/i.test(l) && !/generate failed:/i.test(l)).pop();
          const detailSuffix = errDetail ? ` (${errDetail.replace(/^\[E\]\s*/i, "").replace(/\s*---\s*[\w./\\-]+:\d+$/, "").trim()})` : "";
          throw new Error(`\uC774\uBBF8\uC9C0 \uC0DD\uC131 \uC11C\uBC84 \uC624\uB958(${submitRes.status}): ${submitRes.text.slice(0, 300)}${detailSuffix}`);
        } else {
          const submitJson = JSON.parse(submitRes.text);
          const upstreamId = (submitJson.id || "").trim();
          if (!upstreamId) {
            useLegacyTxt2Img = true;
          } else {
            rec.upstreamJobId = upstreamId;
            const pollPath = (submitJson.poll_url || `/sdcpp/v1/jobs/${encodeURIComponent(upstreamId)}`).trim();
            for (; ; ) {
              if (signal.aborted) throw new DOMException("Aborted", "AbortError");
              if (sdProc.exited) throw new Error(`\uC774\uBBF8\uC9C0 \uC0DD\uC131 \uD504\uB85C\uC138\uC2A4\uAC00 \uC608\uAE30\uCE58 \uC54A\uAC8C \uC885\uB8CC\uB418\uC5C8\uC2B5\uB2C8\uB2E4.
${this.tail(sdProc)}`);
              const pollRes = await httpRequest({ port: sdProc.port, method: "GET", path: pollPath, signal, timeoutMs: 25e3 });
              if (pollRes.status < 200 || pollRes.status >= 300) {
                throw new Error(`\uC774\uBBF8\uC9C0 \uC791\uC5C5 \uC0C1\uD0DC \uC870\uD68C \uC2E4\uD328(${pollRes.status}): ${pollRes.text.slice(0, 240)}`);
              }
              const polled = JSON.parse(pollRes.text);
              const now = Date.now();
              let updatedPreviewOrStep = false;
              if (polled.preview) {
                const pStep = typeof polled.preview.step === "number" ? polled.preview.step : -1;
                const pTotal = typeof polled.preview.total_steps === "number" && polled.preview.total_steps > 0 ? polled.preview.total_steps : job.totalSteps;
                if (pStep >= 0 && pTotal > 0) {
                  this.updateSdStepProgress(rec, pStep, pTotal, now);
                  updatedPreviewOrStep = true;
                }
                if (polled.preview.b64_json) {
                  const previewUrl = this.normalizePreviewDataUrl(polled.preview.b64_json, polled.preview.mime_type);
                  if (previewUrl) {
                    rec.previewDataUrl = previewUrl;
                    rec.previewStep = pStep >= 0 ? pStep : job.step;
                    updatedPreviewOrStep = true;
                  }
                }
              }
              if (updatedPreviewOrStep) {
                this.syncJobTimers(rec, now);
                this.emit("job", { ...job });
              }
              if (polled.status === "completed") {
                const rawImg = polled.result?.images?.[0]?.b64_json || polled.result?.b64_json || "";
                b64 = rawImg.replace(/^data:image\/[a-zA-Z0-9+.-]+;base64,/i, "");
                break;
              }
              if (polled.status === "cancelled") {
                throw new DOMException("Aborted", "AbortError");
              }
              if (polled.status === "failed") {
                throw new Error(polled.error?.message || "\uC774\uBBF8\uC9C0 \uC0DD\uC131\uC5D0 \uC2E4\uD328\uD588\uC2B5\uB2C8\uB2E4.");
              }
              await sleep(120);
            }
          }
        }
        if (useLegacyTxt2Img) {
          let legacyDone = false;
          const legacyPreviewLoop = (async () => {
            while (!legacyDone && !signal.aborted && !sdProc.exited) {
              await sleep(500);
              if (legacyDone || signal.aborted || sdProc.exited) break;
              try {
                const pr = await httpRequest({
                  port: sdProc.port,
                  method: "GET",
                  path: "/sdapi/v1/progress",
                  signal,
                  timeoutMs: 3e3
                });
                if (pr.status >= 200 && pr.status < 300 && pr.text) {
                  const pj = JSON.parse(pr.text);
                  if (pj.current_image) {
                    const previewUrl = this.normalizePreviewDataUrl(pj.current_image);
                    if (previewUrl) {
                      rec.previewDataUrl = previewUrl;
                      rec.previewStep = pj.state?.sampling_step ?? job.step;
                      this.syncJobTimers(rec);
                      this.emit("job", { ...job });
                    }
                  }
                }
              } catch {
              }
            }
          })();
          try {
            const res = await httpRequest({ port: sdProc.port, method: "POST", path: endpoint, body, signal });
            if (res.status < 200 || res.status >= 300) {
              const errDetail = sdProc.logs.slice(-20).filter((l) => /\[E\]/i.test(l) && !/generate failed:/i.test(l)).pop();
              const detailSuffix = errDetail ? ` (${errDetail.replace(/^\[E\]\s*/i, "").replace(/\s*---\s*[\w./\\-]+:\d+$/, "").trim()})` : "";
              throw new Error(`\uC774\uBBF8\uC9C0 \uC0DD\uC131 \uC11C\uBC84 \uC624\uB958(${res.status}): ${res.text.slice(0, 300)}${detailSuffix}`);
            }
            const parsed = JSON.parse(res.text);
            b64 = parsed.images?.[0] || "";
          } finally {
            legacyDone = true;
            await legacyPreviewLoop.catch(() => void 0);
          }
        }
        if (!b64) throw new Error("\uC774\uBBF8\uC9C0 \uC0DD\uC131 \uACB0\uACFC\uAC00 \uBE44\uC5B4 \uC788\uC2B5\uB2C8\uB2E4.");
        mkdirSync10(cfg.outputs_dir, { recursive: true });
        const stamp = (/* @__PURE__ */ new Date()).toISOString().replace(/[-:T]/g, "").slice(0, 14);
        const file = `rona-${stamp}-${job.id.slice(-6)}.png`;
        const full = path15.join(cfg.outputs_dir, file);
        writeFileSync8(full, Buffer.from(b64, "base64"));
        writeFileSync8(
          `${full}.json`,
          JSON.stringify(
            {
              prompt: rec.req.prompt,
              negative_prompt: rec.req.negative_prompt || "",
              seed: job.seed,
              width: job.width,
              height: job.height,
              steps: job.totalSteps,
              cfg_scale: body.cfg_scale,
              sampler: rec.req.sampler || "",
              scheduler: rec.req.scheduler || "",
              model: rec.model.displayName,
              ...job.loras && job.loras.length > 0 ? { loras: job.loras } : {},
              createdAt: (/* @__PURE__ */ new Date()).toISOString()
            },
            null,
            2
          ),
          "utf8"
        );
        rec.imagePath = full;
        job.outputFile = file;
        job.step = job.totalSteps;
        succeeded = true;
      } finally {
        sdProc.lineListeners.delete(onLine);
      }
    } catch (err) {
      const aborted = rec.cancelled || err instanceof DOMException && err.name === "AbortError" || rec.ac.signal.aborted;
      if (aborted) {
        outcome = "cancelled";
      } else {
        outcome = "error";
        job.error = err instanceof Error ? err.message : String(err);
        this.log(`\uC774\uBBF8\uC9C0 \uC791\uC5C5 \uC2E4\uD328: ${job.error}`);
      }
    } finally {
      try {
        const grace = cfg.sd_unload_grace_sec;
        const keepResident = succeeded && grace > 0 && this.sd && !this.sd.exited;
        if (this.sd && !keepResident) {
          this.setStage(rec, "cleanup", 97);
          this.setState("UNLOADING");
          const proc = this.sd;
          this.sd = null;
          this.clearSdTimer();
          await this.stopProc(proc);
        } else if (keepResident) {
          this.sdResidentUntil = Date.now() + grace * 1e3;
          this.sdTimer = setTimeout(() => void this.sdGraceUnload(), grace * 1e3);
        }
      } catch (e) {
        this.log(`SD \uC815\uB9AC \uC911 \uC624\uB958: ${e instanceof Error ? e.message : String(e)}`);
      }
      try {
        if (stagedLoraDir) {
          const activeLoraDir = this.sd?.stagedLoraDir || null;
          if (activeLoraDir !== stagedLoraDir) {
            this.pruneStagedPoolDirs(cfg.runtime_dir, 8);
          }
        } else {
          this.pruneStagedPoolDirs(cfg.runtime_dir, 8);
        }
        job.status = outcome;
        job.finishedAt = Date.now();
        if (job.startedAt) job.elapsedMs = job.finishedAt - job.startedAt;
        if (outcome === "done") this.setStage(rec, "done", 100);
        else if (outcome === "error") this.setStage(rec, "error", job.percent);
        else this.setStage(rec, "cancelled", job.percent);
        this.current = null;
        if (this.llm && !this.llm.exited) this.setState("LLM_READY");
        else this.setState("IDLE");
        if (this.parkedBmoe && !this.parkedBmoe.exited) {
          this.scheduleParkedBmoeIdle();
        }
      } finally {
        release();
      }
    }
  }
  async sdGraceUnload() {
    const release = await this.acquire();
    try {
      if (!this.sd) return;
      if (Date.now() < this.sdResidentUntil - 50) return;
      this.setState("UNLOADING");
      const proc = this.sd;
      this.sd = null;
      this.sdResidentUntil = 0;
      await this.stopProc(proc);
      this.setState("IDLE");
    } finally {
      release();
    }
  }
  // ───────────── 영상(VIDEO, sd-server vid_gen) ─────────────
  hasActiveVideoWork() {
    if (this.state === "VIDEO_LOADING" || this.state === "VIDEO_GENERATING") return true;
    for (const r of this.videoJobs.values()) {
      if (r.job.status === "queued" || r.job.status === "running") return true;
    }
    return false;
  }
  getVideoModelsSummary() {
    const cfg = this.deps.getConfig();
    const rt = this.deps.getRuntime();
    const binary = cfg.sd_binary_path || rt.sdServerPath;
    const runtimeReady = Boolean(binary && existsSync15(binary));
    const candidates = scanVideoModelBundles(this.deps.getCatalog());
    const models = candidates.map((c) => c.info);
    const detectedModels = Array.from(
      new Set(models.map((m) => m.modelKey).filter((k) => k !== "other"))
    );
    const readyModel = models.find((m) => m.ready);
    const partialModel = models.find((m) => !m.ready);
    const missingComponents = readyModel ? [] : partialModel?.missingComponents || [];
    const ready = Boolean(runtimeReady && readyModel);
    let message = "";
    if (!runtimeReady) {
      message = "PC \uC11C\uBC84\uC5D0 sd-server \uB7F0\uD0C0\uC784\uC774 \uC124\uCE58\uB418\uC5B4 \uC788\uC9C0 \uC54A\uC2B5\uB2C8\uB2E4. \uC124\uC815\uC5D0\uC11C \uB7F0\uD0C0\uC784\uC744 \uBA3C\uC800 \uC900\uBE44\uD574 \uC8FC\uC138\uC694.";
    } else if (ready && readyModel) {
      message = `${readyModel.name} \uC601\uC0C1 \uBAA8\uB378\uC774 \uC900\uBE44\uB418\uC5B4 \uBC14\uB85C \uC0DD\uC131\uD560 \uC218 \uC788\uC2B5\uB2C8\uB2E4.`;
    } else if (partialModel) {
      message = `${partialModel.name} \uBAA8\uB378\uC774 \uAC10\uC9C0\uB418\uC5C8\uC73C\uB098 \uAD6C\uC131 \uD30C\uC77C\uC774 \uBD80\uC871\uD569\uB2C8\uB2E4. \uB204\uB77D: ${partialModel.missingComponents.join(", ")}`;
    } else {
      message = "\uC124\uCE58\uB41C \uC601\uC0C1 \uBAA8\uB378\uC774 \uC5C6\uC2B5\uB2C8\uB2E4. \uBAA8\uB378 \uD3F4\uB354\uC5D0 Wan 2.2 TI2V 5B GGUF, Wan2.2_VAE, umt5-xxl \uC778\uCF54\uB354\uB97C \uBC30\uCE58\uD574 \uC8FC\uC138\uC694.";
    }
    return {
      ok: true,
      ready,
      runtimeReady,
      models,
      detectedModels,
      missingComponents,
      message
    };
  }
  setVideoStage(rec, stage, percent, phaseOverride) {
    rec.job.stage = stage;
    rec.job.stageLabel = VIDEO_STAGE_LABELS[stage];
    rec.job.phase = phaseOverride || VIDEO_STAGE_LABELS[stage];
    if (percent !== void 0) rec.job.percent = percent;
    if (rec.job.startedAt) rec.job.elapsedMs = Date.now() - rec.job.startedAt;
    this.emit("videoJob", rec.job);
  }
  getVideoJob(id) {
    return this.videoJobs.get(id) ?? null;
  }
  createVideoJob(req) {
    if (this.preloadInFlight && this.activeRequests === 0) {
      this.abortPreloadIfActive();
    }
    const activeWork = this.getActiveWorkStatus();
    if (activeWork.busy) {
      throw new HttpError(409, activeWork.reason || "\uB2E4\uB978 \uC5D4\uC9C4 \uC791\uC5C5\uC774 \uC9C4\uD589 \uC911\uC785\uB2C8\uB2E4. \uC644\uB8CC \uD6C4 \uB2E4\uC2DC \uC2DC\uB3C4\uD574 \uC8FC\uC138\uC694.", "ENGINE_BUSY");
    }
    const inputMode = req.inputMode === "i2v" || Boolean(req.init_image) ? "i2v" : "t2v";
    const prompt = typeof req.prompt === "string" ? req.prompt.trim() : "";
    if (inputMode === "t2v" && !prompt) {
      throw new HttpError(400, "\uC601\uC0C1 \uD504\uB86C\uD504\uD2B8\uB97C \uC785\uB825\uD574 \uC8FC\uC138\uC694.");
    }
    if (inputMode === "i2v" && (!req.init_image || !String(req.init_image).trim())) {
      throw new HttpError(400, "\uC774\uBBF8\uC9C0 \uAE30\uBC18 \uC601\uC0C1 \uC0DD\uC131\uC744 \uC704\uD574 \uCC38\uC870 \uC774\uBBF8\uC9C0\uB97C \uBA3C\uC800 \uC120\uD0DD\uD574 \uC8FC\uC138\uC694.");
    }
    const catalog = this.deps.getCatalog();
    const candidates = scanVideoModelBundles(catalog);
    let chosen = candidates[0] ?? null;
    if (req.model && req.model.trim()) {
      const explicitModel = resolveModelRef(catalog, req.model, ["diffusion_models", "checkpoints"]);
      if (!explicitModel) throw new HttpError(404, `\uC601\uC0C1 \uBAA8\uB378\uC744 \uCC3E\uC744 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4: ${req.model}`);
      const hit = candidates.find((c) => c.model.id === explicitModel.id);
      chosen = hit ?? {
        info: {
          id: explicitModel.id,
          name: explicitModel.displayName,
          modelKey: "other",
          ready: true,
          missingComponents: []
        },
        model: explicitModel,
        highNoise: null,
        vae: null,
        t5xxl: null,
        llmEncoder: null,
        clipVision: null
      };
    } else if (req.modelPreset && req.modelPreset.trim()) {
      const wantKey = req.modelPreset.trim();
      const matched = candidates.find((c) => c.info.modelKey === wantKey && c.info.ready) ?? candidates.find((c) => c.info.modelKey === wantKey);
      if (matched) {
        chosen = matched;
      } else if (wantKey === "neodragon") {
        throw new HttpError(422, "Neodragon\uC740 \uBAA8\uBC14\uC77C NPU \uC804\uC6A9 \uBAA8\uB378\uB85C PC \uC11C\uBC84\uC5D0\uC11C\uB294 Wan 2.2 \uBAA8\uB378\uC744 \uC0AC\uC6A9\uD574 \uC8FC\uC138\uC694.");
      } else {
        throw new HttpError(404, `\uC694\uCCAD\uD55C \uC601\uC0C1 \uBAA8\uB378(${wantKey})\uC774 PC \uC11C\uBC84 \uBAA8\uB378 \uD3F4\uB354\uC5D0 \uC124\uCE58\uB418\uC5B4 \uC788\uC9C0 \uC54A\uC2B5\uB2C8\uB2E4.`);
      }
    }
    if (!chosen) {
      throw new HttpError(
        404,
        "\uC124\uCE58\uB41C \uC601\uC0C1 \uBAA8\uB378\uC774 \uC5C6\uC2B5\uB2C8\uB2E4. \uBAA8\uB378 \uD3F4\uB354(diffusion_models)\uC5D0 Wan2.2-TI2V-5B GGUF\uB97C \uBC30\uCE58\uD574 \uC8FC\uC138\uC694."
      );
    }
    const resolveOpt = (ref, cats, fallback) => {
      if (ref && ref.trim()) {
        return resolveModelRef(catalog, ref, cats);
      }
      return fallback;
    };
    const vae = resolveOpt(req.vae, ["vae"], chosen.vae);
    const t5xxl = resolveOpt(req.t5xxl, ["text_encoders"], chosen.t5xxl);
    const llmEncoder = resolveOpt(req.llm_encoder, ["text_encoders", "llm"], chosen.llmEncoder);
    const highNoise = resolveOpt(req.high_noise_model, ["diffusion_models", "checkpoints"], chosen.highNoise);
    const clipVision = resolveOpt(req.clip_vision, ["text_encoders"], chosen.clipVision);
    const missing = [];
    if (chosen.info.modelKey === "minimax_h3") {
      if (!vae) missing.push("MiniMax-H3 Visual VAE");
      if (!llmEncoder) missing.push("Qwen3-VL \uD14D\uC2A4\uD2B8 \uC778\uCF54\uB354");
    } else {
      if (!vae) missing.push(chosen.info.modelKey === "wan22_5b" ? "Wan2.2_VAE.safetensors" : "wan_2.1_vae.safetensors");
      if (!t5xxl && !llmEncoder) missing.push("umt5-xxl \uC778\uCF54\uB354(GGUF/Safetensors)");
    }
    if (missing.length > 0) {
      throw new HttpError(422, `\uC601\uC0C1 \uC0DD\uC131\uC5D0 \uD544\uC694\uD55C \uAD6C\uC131 \uD30C\uC77C\uC774 \uBD80\uC871\uD569\uB2C8\uB2E4: ${missing.join(", ")}`);
    }
    this.sdBinary();
    const snap16 = (v, d, lo, hi) => {
      const n = Number(v);
      const clamped = Number.isFinite(n) ? Math.min(hi, Math.max(lo, n)) : d;
      return Math.max(lo, Math.round(clamped / 16) * 16);
    };
    const gpuInfo = this.deps.getGpu?.();
    const vramMb = gpuInfo && gpuInfo.backend !== "cpu" ? Math.max(0, Number(gpuInfo.vramTotalMb) || 0) : 0;
    const isLowVramOrCpu = Boolean(gpuInfo) && (gpuInfo.backend === "cpu" || vramMb > 0 && vramMb < 6500);
    const maxEdge = isLowVramOrCpu ? 640 : 1280;
    const maxFrames = isLowVramOrCpu ? 33 : 121;
    const reqWidth = snap16(req.width, isLowVramOrCpu ? 640 : 832, 256, 1280);
    const reqHeight = snap16(req.height, isLowVramOrCpu ? 384 : 480, 256, 1280);
    let width = Math.min(maxEdge, reqWidth);
    let height = Math.min(maxEdge, reqHeight);
    width = snap16(width, 640, 256, maxEdge);
    height = snap16(height, 384, 256, maxEdge);
    const fpsRaw = Number(req.fps);
    const fps = Number.isFinite(fpsRaw) ? Math.min(30, Math.max(8, Math.round(fpsRaw))) : 16;
    const rawFrames = typeof req.video_frames === "number" && Number.isFinite(req.video_frames) ? Math.round(req.video_frames) : Math.round(Math.min(8, Math.max(1, Number(req.durationSec) || 3)) * fps) + 1;
    const clampedFrames = Math.min(maxFrames, Math.max(5, rawFrames));
    const frameCount = Math.max(5, Math.floor((clampedFrames - 1) / 4) * 4 + 1);
    const stepsRaw = Number(req.steps);
    const totalSteps = Number.isFinite(stepsRaw) ? Math.min(80, Math.max(4, Math.round(stepsRaw))) : 20;
    const seed = resolveUniqueSdSeed(req.seed, this.lastRandomSeed);
    if (!(Number.isFinite(Number(req.seed)) && Number(req.seed) >= 0)) {
      this.lastRandomSeed = seed;
    }
    const initialWarnings = [];
    if (isLowVramOrCpu && (width < reqWidth || height < reqHeight || frameCount < rawFrames)) {
      initialWarnings.push(
        `\uD604\uC7AC PC GPU \uBA54\uBAA8\uB9AC \uD658\uACBD\uC5D0 \uB9DE\uCDB0 \uC548\uC804 \uBC94\uC704(${width}\xD7${height}, ${frameCount}\uD504\uB808\uC784)\uB85C \uC790\uB3D9 \uC870\uC815\uD588\uC2B5\uB2C8\uB2E4.`
      );
    } else if (vramMb > 0 && vramMb < 11500 && (chosen.info.modelKey === "wan22_14b" || chosen.info.modelKey === "minimax_h3")) {
      initialWarnings.push(
        `\uAC10\uC9C0\uB41C VRAM(${(vramMb / 1024).toFixed(1)}GB) \uB300\uBE44 \uB300\uD615 \uC601\uC0C1 \uBAA8\uB378\uC785\uB2C8\uB2E4. CPU \uC624\uD504\uB85C\uB4DC\uC640 VAE \uD0C0\uC77C\uB9C1\uC73C\uB85C \uC2E4\uD589\uB418\uBA70 \uC0DD\uC131 \uC2DC\uAC04\uC774 \uAE38\uC5B4\uC9C8 \uC218 \uC788\uC2B5\uB2C8\uB2E4.`
      );
    }
    const id = `vid-${Date.now().toString(36)}-${randomBytes3(3).toString("hex")}`;
    const job = {
      id,
      status: "queued",
      stage: "queued",
      stageLabel: VIDEO_STAGE_LABELS.queued,
      percent: 0,
      step: 0,
      totalSteps,
      phase: VIDEO_STAGE_LABELS.queued,
      createdAt: Date.now(),
      startedAt: null,
      finishedAt: null,
      elapsedMs: 0,
      error: null,
      seed,
      width,
      height,
      fps,
      frameCount,
      durationSec: Number((frameCount / fps).toFixed(2)),
      model: chosen.model.displayName,
      modelKey: chosen.info.modelKey,
      outputFile: null,
      outputUrl: null,
      mimeType: null,
      warnings: initialWarnings
    };
    const rec = {
      job,
      req: { ...req, prompt, inputMode },
      ac: new AbortController(),
      cancelled: false,
      model: chosen.model,
      highNoise,
      vae,
      t5xxl,
      llmEncoder,
      clipVision,
      upstreamJobId: null,
      upstreamPort: 0,
      filePath: null
    };
    this.videoJobs.set(id, rec);
    this.pruneVideoJobs();
    void this.processVideoJob(rec);
    return job;
  }
  pruneVideoJobs() {
    if (this.videoJobs.size <= 60) return;
    for (const [id, rec] of this.videoJobs) {
      if (this.videoJobs.size <= 40) break;
      if (rec.job.status === "done" || rec.job.status === "error" || rec.job.status === "cancelled") {
        this.videoJobs.delete(id);
      }
    }
  }
  async cancelVideoJob(id) {
    const rec = this.videoJobs.get(id);
    if (!rec) return null;
    const st = rec.job.status;
    if (st === "done" || st === "error" || st === "cancelled") return rec.job;
    rec.cancelled = true;
    if (rec.upstreamJobId && rec.upstreamPort > 0) {
      void httpRequest({
        port: rec.upstreamPort,
        method: "POST",
        path: `/sdcpp/v1/jobs/${encodeURIComponent(rec.upstreamJobId)}/cancel`,
        body: {},
        timeoutMs: 3e3
      }).catch(() => void 0);
    }
    rec.ac.abort();
    if (st === "queued") {
      rec.job.status = "cancelled";
      rec.job.finishedAt = Date.now();
      this.setVideoStage(rec, "cancelled", 0);
    }
    return rec.job;
  }
  async processVideoJob(rec) {
    const release = await this.acquire();
    const job = rec.job;
    const cfg = this.deps.getConfig();
    if (rec.cancelled) {
      if (job.status !== "cancelled") {
        job.status = "cancelled";
        job.finishedAt = Date.now();
        this.setVideoStage(rec, "cancelled", 0);
      }
      release();
      return;
    }
    let outcome = "done";
    try {
      this.current = { kind: "video", abort: () => rec.ac.abort() };
      job.status = "running";
      job.startedAt = Date.now();
      const signal = rec.ac.signal;
      if (this.llm || this.sd) {
        this.setVideoStage(rec, "unloading_engines", 4);
        this.clearSdTimer();
        const oldSd = this.sd;
        this.sd = null;
        this.lastSdWarnings = [];
        if (this.llm) {
          await this.unloadLlmForMediaSwitch();
        } else {
          this.setState("UNLOADING");
        }
        if (oldSd) {
          await this.stopProc(oldSd);
        }
      }
      await this.releaseGpuAudioForVram("\uC601\uC0C1 \uC0DD\uC131");
      if (signal.aborted) throw new DOMException("Aborted", "AbortError");
      const { binary, prefix, env } = this.sdBinary();
      const probe = await probeSupportedFlags(binary, prefix, env);
      const basePreset = this.sdPresetFor(rec.model, rec.req.sd);
      const gpu = this.deps.getGpu?.();
      const lowVram = Boolean(gpu && gpu.vramTotalMb > 0 && gpu.vramTotalMb <= 12288);
      const videoPreset = {
        ...basePreset,
        vae_tiling: true,
        offload_to_cpu: basePreset.offload_to_cpu || lowVram,
        clip_on_cpu: basePreset.clip_on_cpu || lowVram
      };
      this.setVideoStage(rec, "loading_video", 12);
      this.setState("VIDEO_LOADING");
      const port = await findFreePort();
      const built = buildSdArgs({
        host: "127.0.0.1",
        port,
        diffusionModelPath: rec.model.absolutePath,
        highNoiseDiffusionModelPath: rec.highNoise?.absolutePath,
        vaePath: rec.vae?.absolutePath,
        t5xxlPath: rec.t5xxl?.absolutePath,
        llmEncoderPath: rec.llmEncoder?.absolutePath,
        clipVisionPath: rec.clipVision?.absolutePath,
        preset: videoPreset,
        probe
      });
      job.warnings.push(...built.warnings);
      this.log(`sd-server(\uC601\uC0C1) \uC2E4\uD589 \uC778\uC790: ${built.args.join(" ")}`);
      const proc = this.spawnManaged({
        kind: "video",
        binary,
        prefixArgs: prefix,
        args: built.args,
        env,
        port,
        key: `video:${job.id}`,
        modelId: rec.model.id,
        modelName: rec.model.displayName
      });
      this.video = proc;
      rec.upstreamPort = port;
      await this.waitReady(proc, () => tcpReady(port), Math.max(cfg.sd_load_timeout_sec, 300) * 1e3, signal, "\uC601\uC0C1 \uBAA8\uB378");
      if (signal.aborted) throw new DOMException("Aborted", "AbortError");
      let outputFormat = rec.req.output_format || "webm";
      try {
        const capRes = await httpRequest({ port, method: "GET", path: "/sdcpp/v1/capabilities", signal, timeoutMs: 5e3 });
        if (capRes.status >= 200 && capRes.status < 300) {
          const capJson = JSON.parse(capRes.text);
          const supported = capJson?.output_formats_by_mode?.vid_gen;
          if (Array.isArray(supported) && supported.length > 0 && !supported.includes(outputFormat)) {
            outputFormat = supported.includes("webm") ? "webm" : supported.includes("avi") ? "avi" : supported[0];
          }
        }
      } catch {
      }
      this.setVideoStage(rec, "generating", 22);
      this.setState("VIDEO_GENERATING");
      const onLine = (line2) => {
        const m = line2.match(/(\d+)\s*\/\s*(\d+)\s*-\s*[\d.]+\s*(?:s\/it|it\/s)/);
        if (m) {
          const step = Number(m[1]);
          const total = Number(m[2]);
          if (total > 0) {
            job.step = step;
            job.totalSteps = total;
            const pct = Math.min(92, Math.max(job.percent, 22 + Math.round(step / total * 68)));
            this.setVideoStage(rec, "generating", pct, `\uC601\uC0C1 \uC0D8\uD50C\uB9C1 \uC911 (${step}/${total})`);
          }
        }
        if (/vid_gen|video|sampl|decode|completed|\[W\]|\[E\]/i.test(line2)) {
          this.log(`sd-server(\uC601\uC0C1): ${line2}`);
        }
      };
      proc.lineListeners.add(onLine);
      try {
        const cfgScale = typeof rec.req.cfg_scale === "number" && Number.isFinite(rec.req.cfg_scale) ? rec.req.cfg_scale : 5;
        const flowShift = typeof rec.req.flow_shift === "number" && Number.isFinite(rec.req.flow_shift) ? rec.req.flow_shift : 3;
        const vidGuidance = buildSdcppGuidance({
          cfgScale,
          hasInputImage: Boolean(rec.req.init_image),
          imgCfg: typeof rec.req.img_cfg === "number" ? rec.req.img_cfg : void 0
        });
        const body = {
          prompt: rec.req.prompt,
          negative_prompt: rec.req.negative_prompt || "",
          width: job.width,
          height: job.height,
          seed: job.seed,
          video_frames: job.frameCount,
          fps: job.fps,
          sample_params: {
            scheduler: "discrete",
            sample_method: "euler",
            sample_steps: job.totalSteps,
            flow_shift: flowShift,
            guidance: vidGuidance
          },
          vae_tiling_params: {
            enabled: true,
            temporal_tiling: true,
            target_overlap: 0.5,
            extra_tiling_args: "temporal_decode_frames=1"
          },
          preview: "none",
          output_format: outputFormat,
          output_compression: 90
        };
        if (rec.req.init_image) {
          body.init_image = String(rec.req.init_image).replace(/^data:image\/[a-zA-Z0-9+.-]+;base64,/i, "");
        }
        const submitRes = await httpRequest({ port, method: "POST", path: "/sdcpp/v1/vid_gen", body, signal, timeoutMs: 3e4 });
        if (submitRes.status < 200 || submitRes.status >= 300) {
          throw new Error(`\uC601\uC0C1 \uC0DD\uC131 \uC11C\uBC84 \uC624\uB958(${submitRes.status}): ${submitRes.text.slice(0, 300)}`);
        }
        const submitJson = JSON.parse(submitRes.text);
        const upstreamId = (submitJson.id || "").trim();
        if (!upstreamId) throw new Error("sd-server\uAC00 \uC601\uC0C1 \uC791\uC5C5 ID\uB97C \uBC18\uD658\uD558\uC9C0 \uC54A\uC558\uC2B5\uB2C8\uB2E4.");
        rec.upstreamJobId = upstreamId;
        const pollPath = (submitJson.poll_url || `/sdcpp/v1/jobs/${encodeURIComponent(upstreamId)}`).trim();
        for (; ; ) {
          if (signal.aborted) throw new DOMException("Aborted", "AbortError");
          if (proc.exited) throw new Error(`\uC601\uC0C1 \uC0DD\uC131 \uD504\uB85C\uC138\uC2A4\uAC00 \uC608\uAE30\uCE58 \uC54A\uAC8C \uC885\uB8CC\uB418\uC5C8\uC2B5\uB2C8\uB2E4.
${this.tail(proc)}`);
          const pollRes = await httpRequest({ port, method: "GET", path: pollPath, signal, timeoutMs: 25e3 });
          if (pollRes.status < 200 || pollRes.status >= 300) {
            throw new Error(`\uC601\uC0C1 \uC791\uC5C5 \uC0C1\uD0DC \uC870\uD68C \uC2E4\uD328(${pollRes.status}): ${pollRes.text.slice(0, 240)}`);
          }
          const polled = JSON.parse(pollRes.text);
          if (polled.preview && typeof polled.preview.step === "number" && polled.preview.total_steps) {
            job.step = polled.preview.step;
            job.totalSteps = polled.preview.total_steps;
            const pct = Math.min(92, 22 + Math.round(job.step / job.totalSteps * 68));
            this.setVideoStage(rec, "generating", pct, `\uC601\uC0C1 \uC0D8\uD50C\uB9C1 \uC911 (${job.step}/${job.totalSteps})`);
          }
          if (polled.status === "completed") {
            const b64 = polled.result?.b64_json || "";
            if (!b64) throw new Error("\uC601\uC0C1 \uC0DD\uC131 \uACB0\uACFC\uAC00 \uBE44\uC5B4 \uC788\uC2B5\uB2C8\uB2E4.");
            this.setVideoStage(rec, "encoding", 95);
            const buf = Buffer.from(b64.replace(/^data:[^;]+;base64,/i, ""), "base64");
            let ext = ".webm";
            let mimeType = polled.result?.mime_type || "video/webm";
            if (buf.length >= 4 && buf[0] === 26 && buf[1] === 69 && buf[2] === 223 && buf[3] === 163) {
              ext = ".webm";
              mimeType = "video/webm";
            } else if (buf.length >= 12 && buf.subarray(4, 8).toString("ascii") === "ftyp") {
              ext = ".mp4";
              mimeType = "video/mp4";
            } else if (buf.length >= 12 && buf.subarray(0, 4).toString("ascii") === "RIFF" && buf.subarray(8, 12).toString("ascii") === "AVI ") {
              ext = ".avi";
              mimeType = "video/x-msvideo";
            } else if (polled.result?.output_format === "webp") {
              ext = ".webp";
              mimeType = "image/webp";
            }
            mkdirSync10(cfg.outputs_dir, { recursive: true });
            const stamp = (/* @__PURE__ */ new Date()).toISOString().replace(/[-:T]/g, "").slice(0, 14);
            const file = `rona-vid-${stamp}-${job.id.slice(-6)}${ext}`;
            const full = path15.join(cfg.outputs_dir, file);
            writeFileSync8(full, buf);
            if (polled.result?.fps && polled.result.fps > 0) job.fps = polled.result.fps;
            if (polled.result?.frame_count && polled.result.frame_count > 0) job.frameCount = polled.result.frame_count;
            job.durationSec = Number((job.frameCount / Math.max(1, job.fps)).toFixed(2));
            writeFileSync8(
              `${full}.json`,
              JSON.stringify(
                {
                  mediaType: "video",
                  mimeType,
                  prompt: rec.req.prompt,
                  negative_prompt: rec.req.negative_prompt || "",
                  seed: job.seed,
                  width: job.width,
                  height: job.height,
                  fps: job.fps,
                  frameCount: job.frameCount,
                  durationSec: job.durationSec,
                  steps: job.totalSteps,
                  model: rec.model.displayName,
                  createdAt: (/* @__PURE__ */ new Date()).toISOString()
                },
                null,
                2
              ),
              "utf8"
            );
            rec.filePath = full;
            job.outputFile = file;
            job.outputUrl = `/outputs/${encodeURIComponent(file)}`;
            job.mimeType = mimeType;
            job.step = job.totalSteps;
            break;
          }
          if (polled.status === "cancelled") {
            throw new DOMException("Aborted", "AbortError");
          }
          if (polled.status === "failed") {
            throw new Error(polled.error?.message || "\uC601\uC0C1 \uC0DD\uC131\uC5D0 \uC2E4\uD328\uD588\uC2B5\uB2C8\uB2E4.");
          }
          await sleep(400);
        }
      } finally {
        proc.lineListeners.delete(onLine);
      }
    } catch (err) {
      const aborted = rec.cancelled || err instanceof DOMException && err.name === "AbortError" || rec.ac.signal.aborted;
      if (aborted) {
        outcome = "cancelled";
      } else {
        outcome = "error";
        job.error = err instanceof Error ? err.message : String(err);
        this.log(`\uC601\uC0C1 \uC791\uC5C5 \uC2E4\uD328: ${job.error}`);
      }
    } finally {
      try {
        if (this.video) {
          this.setVideoStage(rec, "cleanup", 98);
          this.setState("UNLOADING");
          const proc = this.video;
          this.video = null;
          await this.stopProc(proc);
        }
      } catch (e) {
        this.log(`\uC601\uC0C1 \uD504\uB85C\uC138\uC2A4 \uC815\uB9AC \uC911 \uC624\uB958: ${e instanceof Error ? e.message : String(e)}`);
      }
      try {
        job.status = outcome;
        job.finishedAt = Date.now();
        if (job.startedAt) job.elapsedMs = job.finishedAt - job.startedAt;
        if (outcome === "done") this.setVideoStage(rec, "done", 100);
        else if (outcome === "error") this.setVideoStage(rec, "error", job.percent);
        else this.setVideoStage(rec, "cancelled", job.percent);
        this.current = null;
        this.setState("IDLE");
        if (this.parkedBmoe && !this.parkedBmoe.exited) {
          this.scheduleParkedBmoeIdle();
        }
      } finally {
        release();
      }
    }
  }
  /** PC CUDA sd-server를 통해 이미지를 업스케일합니다 (POST /sdcpp/v1/upscale). */
  async upscaleImage(req, outerSignal) {
    const rawImg = (req.image || "").trim();
    if (!rawImg) throw new HttpError(400, "\uC5C5\uC2A4\uCF00\uC77C\uD560 \uC6D0\uBCF8 \uC774\uBBF8\uC9C0(image)\uAC00 \uD544\uC694\uD569\uB2C8\uB2E4.");
    const commaIdx = rawImg.indexOf(",");
    const imgB64 = commaIdx >= 0 ? rawImg.slice(commaIdx + 1) : rawImg;
    this.abortPreloadIfActive();
    const release = await this.acquire();
    const ac = new AbortController();
    const onOuterAbort = () => ac.abort();
    const startedAt = Date.now();
    const cfg = this.deps.getConfig();
    let reusedExistingSd = false;
    let builtWarnings = [];
    try {
      if (outerSignal) {
        if (outerSignal.aborted) ac.abort();
        else outerSignal.addEventListener("abort", onOuterAbort, { once: true });
      }
      const catalog = this.deps.getCatalog();
      const upscalerRef = (req.upscaler_model || "").trim();
      const upscalerEntry = upscalerRef ? resolveModelRef(catalog, upscalerRef, ["upscalers"]) : catalog.models.find((m) => m.category === "upscalers") ?? null;
      const upscalerMount = this.prepareHiresUpscalersDir(catalog, cfg.runtime_dir);
      this.current = { kind: "sd", abort: () => ac.abort() };
      if (this.llm) {
        await this.unloadLlmForMediaSwitch();
      }
      if (ac.signal.aborted) throw new DOMException("Aborted", "AbortError");
      const wantStem = upscalerEntry ? stripFileExt(upscalerEntry.filename) : upscalerRef ? stripFileExt(upscalerRef) : "";
      const wantFile = upscalerEntry?.filename || upscalerRef;
      let resolvedUpscalerName = wantStem || wantFile;
      if (this.sd && !this.sd.exited) {
        let capsUpscalers = [];
        try {
          const capRes = await httpRequest({
            port: this.sd.port,
            method: "GET",
            path: "/sdcpp/v1/capabilities",
            signal: ac.signal,
            timeoutMs: 3e3
          });
          if (capRes.status >= 200 && capRes.status < 300) {
            const capJson = JSON.parse(capRes.text);
            if (Array.isArray(capJson?.upscalers)) {
              capsUpscalers = capJson.upscalers.map((item) => {
                if (typeof item === "string") return { name: item.trim(), model: true };
                if (item && typeof item === "object") {
                  const obj = item;
                  const isRealModel = obj.model !== false && obj.image_upscale !== false;
                  return {
                    name: typeof obj.name === "string" ? obj.name.trim() : "",
                    model: isRealModel
                  };
                }
                return { name: "", model: false };
              }).filter((u) => Boolean(u.name) && u.model !== false && !isNonModelCapabilityUpscalerName(u.name));
            }
          }
        } catch {
          capsUpscalers = [];
        }
        const modelCapsUpscalers = capsUpscalers.filter((u) => u.model !== false);
        const capMatch = wantStem ? modelCapsUpscalers.find(
          (u) => u.name.toLowerCase() === wantStem.toLowerCase() || u.name.toLowerCase() === wantFile.toLowerCase() || stripFileExt(u.name).toLowerCase() === wantStem.toLowerCase()
        ) : modelCapsUpscalers[0];
        const mountedDir = this.sd.hiresUpscalersDir || "";
        const hasMountedInDir = Boolean(
          mountedDir && existsSync15(mountedDir) && (upscalerEntry ? existsSync15(path15.join(mountedDir, upscalerEntry.filename)) || upscalerMount.entries.some(
            (e) => e.entry.id === upscalerEntry.id && existsSync15(path15.join(mountedDir, e.fileName))
          ) : upscalerMount.entries.some((e) => existsSync15(path15.join(mountedDir, e.fileName))))
        );
        const hasMatchingUpscaleArg = Boolean(
          upscalerEntry && this.sd.args.some(
            (a, idx) => a === "--upscale-model" && idx + 1 < this.sd.args.length && normalizeFsPath(this.sd.args[idx + 1]).toLowerCase() === normalizeFsPath(upscalerEntry.absolutePath).toLowerCase()
          )
        );
        if (capMatch || hasMountedInDir || hasMatchingUpscaleArg) {
          reusedExistingSd = true;
          this.clearSdTimer();
          if (capMatch?.name) resolvedUpscalerName = capMatch.name;
          this.log(
            `\uC2E4\uD589 \uC911\uC778 sd-server(PID=${this.sd.pid}, \uD3EC\uD2B8=${this.sd.port})\uB97C \uC720\uC9C0\uD55C \uCC44 \uB2E8\uB3C5 \uC5C5\uC2A4\uCF00\uC77C\uC744 \uC2E4\uD589\uD569\uB2C8\uB2E4 (${resolvedUpscalerName || "\uAE30\uBCF8 \uC5C5\uC2A4\uCF00\uC77C\uB7EC"}).`
          );
        }
      }
      if (!reusedExistingSd) {
        const { binary, prefix, env } = this.sdBinary();
        const probe = await probeSupportedFlags(binary, prefix, env);
        const preset = sanitizeSdPreset(req.sd, this.deps.getPresets().sd_default);
        const argInput = {
          host: "127.0.0.1",
          port: 0,
          upscalerModelPath: upscalerEntry?.absolutePath,
          hiresUpscalersDir: upscalerMount.dir || void 0,
          gpu: this.deps.getGpu?.() ?? null,
          preset,
          probe
        };
        const builtKey = buildSdArgs(argInput);
        builtWarnings = builtKey.warnings;
        const key = createHash6("sha1").update(`upscale:${JSON.stringify(builtKey.args)}`).digest("hex");
        if (!this.sd || this.sd.exited || this.sd.key !== key) {
          if (this.sd) {
            this.clearSdTimer();
            this.setState("UNLOADING");
            const oldSd = this.sd;
            this.sd = null;
            await this.stopProc(oldSd);
          }
          this.setState("SD_LOADING");
          const port = await findFreePort();
          const built = buildSdArgs({ ...argInput, port });
          this.log(`sd-server \uC5C5\uC2A4\uCF00\uC77C \uC2E4\uD589 \uC778\uC790: ${built.args.join(" ")}`);
          const proc = this.spawnManaged({
            kind: "sd",
            binary,
            prefixArgs: prefix,
            args: built.args,
            env,
            port,
            key,
            modelId: upscalerEntry?.id || "upscaler",
            modelName: upscalerEntry?.displayName || upscalerRef || "upscaler"
          });
          proc.hiresUpscalersDir = upscalerMount.dir;
          proc.stagedUpscalersDir = upscalerMount.stagedDir;
          this.sd = proc;
          try {
            await this.waitReady(proc, () => tcpReady(port), cfg.sd_load_timeout_sec * 1e3, ac.signal, "\uC5C5\uC2A4\uCF00\uC77C \uC5D4\uC9C4");
          } catch (err) {
            await this.stopProc(proc);
            if (this.sd === proc) this.sd = null;
            throw err;
          }
        }
      }
      const sdProc = this.sd;
      this.setState("SD_GENERATING");
      const requestedFactor = typeof req.upscale_factor === "number" && Number.isFinite(req.upscale_factor) && req.upscale_factor > 0 ? req.upscale_factor : 2;
      const nativeScale = inferUpscalerNativeScale(resolvedUpscalerName || wantFile);
      const repeats = typeof req.repeats === "number" && Number.isFinite(req.repeats) ? Math.max(1, Math.min(4, Math.round(req.repeats))) : nativeScale === 2 && requestedFactor >= 4 ? Math.max(1, Math.min(4, Math.round(requestedFactor / 2))) : 1;
      const tileSize = typeof req.tile_size === "number" && Number.isFinite(req.tile_size) && req.tile_size > 0 ? Math.round(req.tile_size) : 256;
      const payload = {
        image: imgB64,
        upscaler: resolvedUpscalerName || "",
        repeats,
        tile_size: tileSize,
        output_format: "png",
        output_compression: 100,
        upscale_factor: requestedFactor
      };
      if (wantFile) {
        payload.upscaler_model = wantFile;
      }
      const upRes = await httpRequest({
        port: sdProc.port,
        method: "POST",
        path: "/sdcpp/v1/upscale",
        body: payload,
        signal: ac.signal,
        timeoutMs: 3e5
      });
      if (upRes.status < 200 || upRes.status >= 300) {
        const detail = upRes.text.trim().slice(0, 240);
        throw new HttpError(
          upRes.status,
          detail ? `PC \uC5C5\uC2A4\uCF00\uC77C \uC694\uCCAD \uC2E4\uD328(${describeHttpStatusKo(upRes.status)}): ${detail}` : `PC \uC5C5\uC2A4\uCF00\uC77C \uC694\uCCAD \uC2E4\uD328: ${describeHttpStatusKo(upRes.status)}.`
        );
      }
      let parsed = JSON.parse(upRes.text);
      const jobId = String(parsed.job_id || parsed.id || "").trim();
      if (jobId) {
        const pollPath = String(parsed.poll_url || `/sdcpp/v1/jobs/${encodeURIComponent(jobId)}`);
        for (; ; ) {
          if (ac.signal.aborted) throw new DOMException("Aborted", "AbortError");
          const pollRes = await httpRequest({ port: sdProc.port, method: "GET", path: pollPath, signal: ac.signal, timeoutMs: 15e3 });
          if (pollRes.status < 200 || pollRes.status >= 300) {
            throw new HttpError(pollRes.status, `\uC5C5\uC2A4\uCF00\uC77C \uC0C1\uD0DC \uC870\uD68C \uC2E4\uD328: ${describeHttpStatusKo(pollRes.status)}.`);
          }
          parsed = JSON.parse(pollRes.text);
          const st = String(parsed.status || "").toLowerCase();
          if (st === "completed" || st === "done" || st === "succeeded") break;
          if (st === "failed" || st === "error" || st === "cancelled") {
            throw new HttpError(500, "PC \uC5C5\uC2A4\uCF00\uC77C \uC791\uC5C5\uC774 \uC2E4\uD328\uD588\uC2B5\uB2C8\uB2E4.");
          }
          await new Promise((r) => setTimeout(r, 300));
        }
      }
      const resultObj = parsed.result && typeof parsed.result === "object" ? parsed.result : null;
      const imgsArr = Array.isArray(resultObj?.images) ? resultObj.images : [];
      const dataArr = Array.isArray(parsed.data) ? parsed.data : [];
      const b64 = String(
        resultObj?.b64_json || imgsArr[0]?.b64_json || parsed.b64_json || dataArr[0]?.b64_json || ""
      ).trim();
      if (!b64) {
        throw new HttpError(502, "\uC5C5\uC2A4\uCF00\uC77C \uACB0\uACFC \uC774\uBBF8\uC9C0 \uB370\uC774\uD130\uB97C \uBC1B\uC9C0 \uBABB\uD588\uC2B5\uB2C8\uB2E4.");
      }
      return {
        ok: true,
        b64_json: b64,
        dataUrl: `data:image/png;base64,${b64}`,
        mimeType: "image/png",
        width: typeof parsed.width === "number" ? parsed.width : void 0,
        height: typeof parsed.height === "number" ? parsed.height : void 0,
        model: upscalerEntry?.displayName || upscalerRef || "sd-server-upscale",
        elapsedMs: Date.now() - startedAt,
        warnings: builtWarnings
      };
    } finally {
      try {
        outerSignal?.removeEventListener("abort", onOuterAbort);
        if (this.sd && cfg.sd_unload_grace_sec <= 0 && !reusedExistingSd) {
          const proc = this.sd;
          this.sd = null;
          await this.stopProc(proc).catch(() => void 0);
        } else if (this.sd && cfg.sd_unload_grace_sec > 0) {
          this.clearSdTimer();
          this.sdResidentUntil = Date.now() + cfg.sd_unload_grace_sec * 1e3;
          this.sdTimer = setTimeout(() => void this.sdGraceUnload(), cfg.sd_unload_grace_sec * 1e3);
        }
        this.pruneStagedPoolDirs(cfg.runtime_dir, 8);
        this.current = null;
        this.setState("IDLE");
        if (this.parkedBmoe && !this.parkedBmoe.exited) {
          this.scheduleParkedBmoeIdle();
        }
      } finally {
        release();
      }
    }
  }
  // ───────────── 수동 제어 / 상태 ─────────────
  /** BigMoeOnEdge 플랜 캐시를 초기화합니다(실행 중인 bmoe-server가 유휴 상태면 안전 종료 후 초기화). */
  async resetBmoePlan() {
    const work = this.getActiveWorkStatus();
    if (work.llmBusy) {
      throw new HttpError(
        409,
        "\uD604\uC7AC AI \uB300\uD654 \uC751\uB2F5\uC744 \uCC98\uB9AC \uC911\uC785\uB2C8\uB2E4. \uC751\uB2F5\uC774 \uB05D\uB09C \uB4A4 \uD50C\uB79C \uC7AC\uCE21\uC815\uC744 \uC2E4\uD589\uD574 \uC8FC\uC138\uC694.",
        "ENGINE_BUSY"
      );
    }
    const release = await this.acquire();
    try {
      let stoppedRunningBmoe = false;
      if (this.llm && !this.llm.exited && this.llm.engineKind === "bmoe") {
        this.clearIdleTimer();
        this.setState("UNLOADING");
        const old = this.llm;
        this.llm = null;
        await this.stopProc(old);
        this.setState("IDLE");
        stoppedRunningBmoe = true;
      }
      if (this.parkedBmoe && !this.parkedBmoe.exited) {
        this.clearParkedBmoeIdleTimer();
        const oldParked = this.parkedBmoe;
        this.parkedBmoe = null;
        await this.stopProc(oldParked);
        stoppedRunningBmoe = true;
      }
      const cfg = this.deps.getConfig();
      const cleared = clearBmoePlanCache(cfg.runtime_dir);
      const msg = `[rona] BigMoeOnEdge \uD50C\uB79C \uCE90\uC2DC \uCD08\uAE30\uD654 (${cleared.clearedPaths.length}\uAC1C \uD56D\uBAA9 \uC815\uB9AC)`;
      this.log(msg);
      this.pushLlmLog(msg);
      return {
        ok: true,
        clearedPaths: cleared.clearedPaths,
        stoppedRunningBmoe,
        dataDir: cleared.dataDir
      };
    } finally {
      release();
    }
  }
  /** 실시간 LLM 엔진(stdout/stderr 링버퍼) 로그를 반환합니다. */
  getLlmLogs(limit = 120) {
    const safeLimit = Math.min(400, Math.max(10, Math.round(limit || 120)));
    const llm = this.llm && !this.llm.exited ? this.llm : null;
    const cfg = this.deps.getConfig();
    const presets = this.deps.getPresets();
    const engineMode = presets.llm_default.llm_engine ?? cfg.llm_engine ?? "auto";
    const lines = (llm ? llm.logs : this.lastLlmLogs).slice(-safeLimit);
    return {
      running: Boolean(llm),
      engineKind: llm?.engineKind ?? this.lastLlmEngineKind,
      engineMode,
      activeBackend: llm ? this.lastLlmActiveBackend : "",
      routingReason: llm ? this.lastLlmRoutingReason : "",
      modelName: llm?.modelName ?? "",
      pid: llm?.pid ?? 0,
      lines
    };
  }
  /** 실시간 SD 엔진(stdout/stderr 링버퍼) 로그를 반환합니다. */
  getSdLogs(limit = 120) {
    const safeLimit = Math.min(400, Math.max(10, Math.round(limit || 120)));
    const sd = this.sd && !this.sd.exited ? this.sd : null;
    const lines = (sd ? sd.logs : this.lastSdLogs).slice(-safeLimit);
    return {
      running: Boolean(sd),
      modelName: sd?.modelName ?? "",
      pid: sd?.pid ?? 0,
      lines
    };
  }
  /** 진행 중인 작업을 중단하고 LLM·대기 BMoE·SD·영상 프로세스를 모두 종료합니다. */
  async unloadAll(opts) {
    this.abortPreloadIfActive();
    this.current?.abort();
    for (const r of this.jobs.values()) {
      if (r.job.status === "queued" || r.job.status === "running") {
        r.cancelled = true;
        try {
          r.ac.abort();
        } catch {
        }
      }
    }
    for (const r of this.videoJobs.values()) {
      if (r.job.status === "queued" || r.job.status === "running") {
        r.cancelled = true;
        try {
          r.ac.abort();
        } catch {
        }
      }
    }
    const timeoutMs = typeof opts?.timeoutMs === "number" && Number.isFinite(opts.timeoutMs) && opts.timeoutMs > 0 ? Math.max(500, Math.round(opts.timeoutMs)) : 0;
    let release = null;
    if (timeoutMs > 0) {
      let acquireResolved = false;
      const acquirePromise = this.acquire().then((rel) => {
        acquireResolved = true;
        return rel;
      });
      const raced = await Promise.race([
        acquirePromise,
        sleep(timeoutMs).then(() => null)
      ]);
      if (raced) {
        release = raced;
      } else {
        this.log(
          `[unloadAll] \uC5D4\uC9C4 \uB77D \uB300\uAE30(${timeoutMs}ms) \uC2DC\uAC04 \uCD08\uACFC \u2014 \uC2E4\uD589 \uC911\uC778 \uD558\uC704 \uD504\uB85C\uC138\uC2A4\uB97C \uAC15\uC81C \uC815\uB9AC\uD569\uB2C8\uB2E4.`
        );
        void acquirePromise.then((rel) => {
          if (acquireResolved) rel();
        });
      }
    } else {
      release = await this.acquire();
    }
    try {
      this.clearIdleTimer();
      this.clearParkedBmoeIdleTimer();
      this.clearSdTimer();
      if (this.llm || this.parkedBmoe || this.sd || this.video) this.setState("UNLOADING");
      const procs = [this.llm, this.parkedBmoe, this.sd, this.video];
      this.llm = null;
      this.parkedBmoe = null;
      this.sd = null;
      this.video = null;
      this.lastLlmWarnings = [];
      this.lastSdWarnings = [];
      await Promise.allSettled(procs.map((p) => this.stopProc(p)));
      await this.releaseGpuAudioForVram("\uC804\uCCB4 \uC5B8\uB85C\uB4DC");
      this.setState("IDLE");
    } finally {
      release?.();
    }
  }
  /** 현재 진행 중인 LLM·이미지·영상 생성 작업 유무를 반환합니다(원격 업데이트·상호배제 차단용). */
  getActiveWorkStatus() {
    let sdQueued = 0;
    let sdRunning = 0;
    for (const r of this.jobs.values()) {
      if (r.job.status === "queued") sdQueued += 1;
      else if (r.job.status === "running") sdRunning += 1;
    }
    let videoQueued = 0;
    let videoRunning = 0;
    for (const r of this.videoJobs.values()) {
      if (r.job.status === "queued") videoQueued += 1;
      else if (r.job.status === "running") videoRunning += 1;
    }
    const llmBusy = this.activeRequests > 0 || (this.state === "LLM_LOADING" || this.state === "LLM_GENERATING") && !this.preloadInFlight;
    const sdBusy = this.state === "SD_LOADING" || this.state === "SD_GENERATING" || sdQueued > 0 || sdRunning > 0;
    const videoBusy = this.state === "VIDEO_LOADING" || this.state === "VIDEO_GENERATING" || videoQueued > 0 || videoRunning > 0;
    const busy = llmBusy || sdBusy || videoBusy;
    let reason = "";
    if (videoBusy) {
      reason = "\uD604\uC7AC \uC601\uC0C1 \uC0DD\uC131 \uC791\uC5C5\uC774 \uC9C4\uD589 \uC911\uC785\uB2C8\uB2E4. \uC0DD\uC131\uC774 \uB05D\uB09C \uB4A4 \uB2E4\uC2DC \uC2DC\uB3C4\uD574 \uC8FC\uC138\uC694.";
    } else if (llmBusy && sdBusy) {
      reason = "\uD604\uC7AC \uB300\uD654 \uC751\uB2F5\uACFC \uC774\uBBF8\uC9C0 \uC0DD\uC131 \uC791\uC5C5\uC774 \uC9C4\uD589 \uC911\uC785\uB2C8\uB2E4. \uC791\uC5C5\uC774 \uB05D\uB09C \uB4A4 \uB2E4\uC2DC \uC2DC\uB3C4\uD574 \uC8FC\uC138\uC694.";
    } else if (sdBusy) {
      reason = "\uD604\uC7AC \uC774\uBBF8\uC9C0 \uC0DD\uC131 \uC791\uC5C5\uC774 \uC9C4\uD589 \uC911\uC785\uB2C8\uB2E4. \uC0DD\uC131\uC774 \uB05D\uB09C \uB4A4 \uC5C5\uB370\uC774\uD2B8\uB97C \uC2E4\uD589\uD574 \uC8FC\uC138\uC694.";
    } else if (llmBusy) {
      reason = "\uD604\uC7AC AI \uB300\uD654 \uC751\uB2F5\uC744 \uCC98\uB9AC \uC911\uC785\uB2C8\uB2E4. \uC751\uB2F5\uC774 \uB05D\uB09C \uB4A4 \uC5C5\uB370\uC774\uD2B8\uB97C \uC2E4\uD589\uD574 \uC8FC\uC138\uC694.";
    }
    return {
      busy,
      llmBusy,
      sdBusy,
      videoBusy,
      state: this.state,
      stateLabel: STATE_LABELS[this.state],
      activeLlmRequests: this.activeRequests,
      sdQueued,
      sdRunning,
      videoQueued,
      videoRunning,
      reason
    };
  }
  snapshot(withLogs = false) {
    const now = Date.now();
    const llm = this.llm && !this.llm.exited ? this.llm : null;
    const sd = this.sd && !this.sd.exited ? this.sd : null;
    const video = this.video && !this.video.exited ? this.video : null;
    const queued = [...this.jobs.values()].filter((r) => r.job.status === "queued").length;
    const running = [...this.jobs.values()].filter((r) => r.job.status === "running").length;
    const videoQueued = [...this.videoJobs.values()].filter((r) => r.job.status === "queued").length;
    const videoRunning = [...this.videoJobs.values()].filter((r) => r.job.status === "running").length;
    const cfg = this.deps.getConfig();
    const rt = this.deps.getRuntime();
    const presets = this.deps.getPresets();
    const engineMode = presets.llm_default.llm_engine ?? cfg.llm_engine ?? "auto";
    const activeLlmPreset = llm ? presets.llm[llm.modelId] ?? presets.llm_default : null;
    const activeLlmMtp = Boolean(activeLlmPreset?.speculative_mode === "draft-mtp" || activeLlmPreset?.specMtpEnabled);
    const llmWarnings = llm ? this.lastLlmWarnings.filter((w) => activeLlmMtp || !w.includes("MTP \uD22C\uAE30\uC801 \uB514\uCF54\uB529")) : [];
    const sdWarnings = sd ? this.lastSdWarnings : [];
    const activeBackend = llm ? llm.engineKind === "bmoe" ? rt.bmoeCudaPackReady && rt.backend === "cuda" ? "BigMoeOnEdge CUDA" : "BigMoeOnEdge" : rt.backend === "cuda" ? "llama.cpp CUDA" : "llama.cpp" : "";
    return {
      state: this.state,
      stateLabel: STATE_LABELS[this.state],
      llm: {
        running: Boolean(llm),
        engineKind: llm?.engineKind ?? this.lastLlmEngineKind,
        engineMode,
        activeBackend,
        routingReason: llm ? this.lastLlmRoutingReason : "",
        modelId: llm?.modelId ?? "",
        modelName: llm?.modelName ?? "",
        pid: llm?.pid ?? 0,
        startedAt: llm?.startedAt ?? 0,
        activeRequests: this.activeRequests,
        idleRemainingSec: llm && this.idleDeadline > 0 ? Math.max(0, Math.ceil((this.idleDeadline - now) / 1e3)) : null,
        warnings: llmWarnings,
        ...withLogs ? { logs: (llm ? llm.logs : this.lastLlmLogs).slice(-120) } : {}
      },
      sd: {
        running: Boolean(sd),
        modelName: sd?.modelName ?? "",
        pid: sd?.pid ?? 0,
        residentRemainingSec: sd && this.sdResidentUntil > 0 ? Math.max(0, Math.ceil((this.sdResidentUntil - now) / 1e3)) : null,
        warnings: sdWarnings,
        ...withLogs && sd ? { logs: sd.logs.slice(-60) } : {}
      },
      video: {
        running: Boolean(video),
        modelName: video?.modelName ?? "",
        pid: video?.pid ?? 0,
        ...withLogs && video ? { logs: video.logs.slice(-60) } : {}
      },
      queue: { sdQueued: queued, sdRunning: running, videoQueued, videoRunning }
    };
  }
};

// src/app.ts
var SERVER_VERSION = "1.0.75";
function resolvePublicDir() {
  if (process.env.RONA_PC_SERVER_PUBLIC) return path16.resolve(process.env.RONA_PC_SERVER_PUBLIC);
  const here = path16.dirname(fileURLToPath(import.meta.url));
  const candidates = [path16.resolve(here, "..", "public"), path16.resolve(here, "public"), path16.join(appRoot(), "public")];
  return candidates.find((c) => existsSync16(c)) || candidates[0];
}
async function createContext(opts = {}) {
  const rawLogger = opts.logger ?? ((m) => console.log(`[rona-pc-server] ${m}`));
  const recentServerLogs = [];
  const logger = (msg) => {
    const ts = (/* @__PURE__ */ new Date()).toISOString();
    recentServerLogs.push(`[${ts}] ${msg}`);
    if (recentServerLogs.length > 300) {
      recentServerLogs.splice(0, recentServerLogs.length - 300);
    }
    rawLogger(msg);
  };
  let gpuRefreshInFlight = null;
  let lastGpuRefreshAttemptAt = 0;
  const effectiveVersion = (opts.appVersion || opts.updaterOptions?.currentVersion || SERVER_VERSION).trim();
  let config = loadConfig();
  if (opts.configOverride) config = sanitizeConfig({ ...config, ...opts.configOverride }, config);
  let presets = loadPresets();
  const gpu = await detectGpu();
  const attnMigration = migrateLegacySdAttentionDefault(
    config,
    presets,
    readRawStoredSdDefault(),
    gpu.backend
  );
  if (attnMigration.flagUpdated || attnMigration.migrated) {
    config = attnMigration.config;
    presets = attnMigration.presets;
    saveConfig(config, attnMigration.migrated ? { sd_default: presets.sd_default } : void 0);
    if (attnMigration.migrated) {
      savePresets(presets);
      logger("[config] \uAE30\uC874 \uC124\uC815\uC758 \uC774\uBBF8\uC9C0 \uC5B4\uD150\uC158 \uAE30\uBCF8\uAC12\uC744 SageAttention(sage)\uC73C\uB85C \uB9C8\uC774\uADF8\uB808\uC774\uC158\uD588\uC2B5\uB2C8\uB2E4.");
    }
  }
  const cpu = detectCpu();
  mkdirSync11(config.outputs_dir, { recursive: true });
  const syncDir = path16.join(path16.dirname(config.outputs_dir), "sync");
  const syncStore = new SyncStore(syncDir);
  const ctx = {
    appVersion: effectiveVersion,
    config,
    presets,
    catalog: scanModels(config),
    gpu,
    cpu,
    runtime: probeRuntime(config.runtime_dir, gpu.backend, {
      llama: config.llama_binary_path,
      bmoe: config.bmoe_binary_path,
      sd: config.sd_binary_path,
      sdCli: config.sd_cli_binary_path
    }),
    manager: void 0,
    sdConverter: void 0,
    modelDownloader: void 0,
    syncStore,
    updater: new ServerUpdater({
      currentVersion: effectiveVersion,
      logger,
      ...opts.updaterOptions || {}
    }),
    requestShutdown: opts.requestShutdown,
    openFolder: opts.openFolder,
    startedAt: Date.now(),
    publicDir: resolvePublicDir(),
    logger,
    rescan() {
      invalidateModelScanCache();
      ctx.catalog = getCachedModels(ctx.config, { forceRefresh: true });
      return ctx.catalog;
    },
    getModelsCatalog(forceRefresh = false) {
      ctx.catalog = getCachedModels(ctx.config, {
        ttlMs: MODEL_SCAN_CACHE_TTL_MS,
        forceRefresh
      });
      return ctx.catalog;
    },
    invalidateModelCache() {
      invalidateModelScanCache();
    },
    refreshRuntime() {
      ctx.runtime = probeRuntime(ctx.config.runtime_dir, ctx.gpu.backend, {
        llama: ctx.config.llama_binary_path,
        bmoe: ctx.config.bmoe_binary_path,
        sd: ctx.config.sd_binary_path,
        sdCli: ctx.config.sd_cli_binary_path
      });
      return ctx.runtime;
    },
    async refreshGpu() {
      if (gpuRefreshInFlight) return gpuRefreshInFlight;
      lastGpuRefreshAttemptAt = Date.now();
      gpuRefreshInFlight = refreshVram(ctx.gpu).then((nextGpu) => {
        ctx.gpu = nextGpu;
        return nextGpu;
      }).catch(() => ctx.gpu).finally(() => {
        gpuRefreshInFlight = null;
      });
      return gpuRefreshInFlight;
    },
    triggerGpuRefresh() {
      if (gpuRefreshInFlight) return;
      if (Date.now() - lastGpuRefreshAttemptAt < 2500) return;
      void ctx.refreshGpu();
    },
    getRecentServerLogs(limit = 120) {
      const safeLimit = Math.min(300, Math.max(10, Math.round(limit || 120)));
      return recentServerLogs.slice(-safeLimit);
    },
    applyConfig(next) {
      const prev = ctx.config;
      const merged = sanitizeConfig({ ...prev, ...next }, prev);
      ctx.config = merged;
      saveConfig(merged);
      mkdirSync11(merged.outputs_dir, { recursive: true });
      ctx.rescan();
      ctx.refreshRuntime();
      ctx.manager.rescheduleIdle();
      return { config: merged, restartRequired: merged.host !== prev.host || merged.port !== prev.port };
    },
    applyPresets(nextStore) {
      ctx.presets = nextStore;
      savePresets(nextStore);
      saveConfig(ctx.config, { llm_default: nextStore.llm_default, sd_default: nextStore.sd_default });
    },
    recommended() {
      return { llm: recommendedLlmPreset(ctx.cpu, ctx.gpu), sd: recommendedSdPreset(ctx.cpu, ctx.gpu) };
    }
  };
  ctx.manager = new VramManager({
    getConfig: () => ctx.config,
    getCatalog: () => ctx.catalog,
    getPresets: () => ctx.presets,
    getRuntime: () => ctx.runtime,
    getGpu: () => ctx.gpu,
    log: (m) => logger(m)
  });
  ctx.sdConverter = new SdModelConverter({
    getConfig: () => ctx.config,
    getCatalog: () => ctx.getModelsCatalog(false),
    getRuntime: () => ctx.runtime,
    getRecommendedThreads: () => ctx.cpu.recommendedThreads,
    rescanModels: () => ctx.rescan(),
    unloadActiveEngines: () => ctx.manager.unloadAll(),
    log: (m) => logger(m)
  });
  ctx.modelDownloader = new ModelHubDownloadManager({
    getConfig: () => ctx.config,
    applyConfig: (patch) => ctx.applyConfig(patch),
    rescanModels: () => ctx.rescan(),
    getSdConverter: () => ctx.sdConverter,
    log: (m) => logger(m)
  });
  return ctx;
}

// src/embeddingRuntime.ts
import { execFile as execFile8, spawn as spawn6 } from "node:child_process";
import {
  createWriteStream as createWriteStream7,
  existsSync as existsSync17,
  mkdirSync as mkdirSync12,
  readdirSync as readdirSync7,
  renameSync as renameSync9,
  rmSync as rmSync10,
  statSync as statSync13
} from "node:fs";
import path17 from "node:path";
import { Readable as Readable4 } from "node:stream";
import { pipeline as pipeline3 } from "node:stream/promises";
var KOREAN_EMBEDDING_ARTIFACTS = [
  {
    id: "bge-m3-q8_0",
    name: "BGE-M3 \uD55C\uAD6D\uC5B4 \uC2DC\uB9E8\uD2F1 \uC784\uBCA0\uB529 Q8_0",
    recommended: true,
    rank: 1,
    dimensions: 1024,
    contextLength: 8192,
    license: "MIT",
    queryPrefixRequired: false,
    description: "1024\uCC28\uC6D0 \uB2E4\uAD6D\uC5B4\xB7\uD55C\uAD6D\uC5B4 1\uC21C\uC704 \uC784\uBCA0\uB529 \uBAA8\uB378. \uCFFC\uB9AC \uC811\uB450\uC0AC \uC5C6\uC774 RisuAI HypaMemory\uC640 \uC989\uC2DC \uD638\uD658\uB429\uB2C8\uB2E4.",
    sizeHint: "\uC57D 635 MB",
    fileName: "bge-m3-q8_0.gguf",
    url: "https://huggingface.co/ggml-org/bge-m3-Q8_0-GGUF/resolve/main/bge-m3-q8_0.gguf"
  },
  {
    id: "bge-m3-q4_k_m",
    name: "BGE-M3 \uD55C\uAD6D\uC5B4 \uACBD\uB7C9 \uC784\uBCA0\uB529 Q4_K_M",
    recommended: true,
    rank: 2,
    dimensions: 1024,
    contextLength: 8192,
    license: "MIT",
    queryPrefixRequired: false,
    description: "\uBA54\uBAA8\uB9AC \uC810\uC720\uB97C \uC904\uC778 1024\uCC28\uC6D0 \uD55C\uAD6D\uC5B4 \uACBD\uB7C9 BGE-M3 \uBAA8\uB378. CPU \uC804\uC6A9\uC73C\uB85C \uAC00\uBCCD\uAC8C \uB3D9\uC791\uD569\uB2C8\uB2E4.",
    sizeHint: "\uC57D 435 MB",
    fileName: "bge-m3-Q4_K_M.gguf",
    url: "https://huggingface.co/gpustack/bge-m3-GGUF/resolve/main/bge-m3-Q4_K_M.gguf"
  }
];
var EmbeddingRuntimeError = class extends Error {
  status;
  code;
  constructor(status, message, code = "embedding_runtime_error") {
    super(message);
    this.name = "EmbeddingRuntimeError";
    this.status = status;
    this.code = code;
  }
};
function primaryEmbeddingsDir() {
  return path17.join(appRoot(), "models", "embeddings");
}
function resolveEmbeddingsDirs(serverCfg) {
  const dirs = [primaryEmbeddingsDir()];
  if (serverCfg.comfyui_models_root?.trim()) {
    dirs.push(path17.join(serverCfg.comfyui_models_root.trim(), "embeddings"));
  }
  return [...new Set(dirs.map((d) => path17.resolve(d)))];
}
function getEffectiveEmbeddingConfig(serverCfg) {
  return sanitizeEmbeddingConfig(serverCfg.embedding, defaultEmbeddingConfig());
}
function inferEmbeddingPooling(modelPathOrName, configuredPooling = "cls") {
  const name = path17.basename(modelPathOrName || "").toLowerCase();
  if (!name) return configuredPooling;
  if (name.includes("qwen3-embedding")) return "last";
  if (name.includes("nomic-embed") || name.includes("e5-") || name.includes("embeddinggemma")) return "mean";
  if (name.includes("bge-m3") || name.includes("arctic-embed")) return "cls";
  return configuredPooling;
}
function applyEmbeddingInputPrefix(rawText, modelPathOrName, inputRole) {
  const nfc = String(rawText ?? "").normalize("NFC");
  const name = path17.basename(modelPathOrName || "").toLowerCase();
  if (!inputRole || !name || name.includes("bge-m3")) {
    return nfc;
  }
  if (name.includes("arctic-embed")) {
    if (inputRole === "query" && !/^query:\s*/i.test(nfc)) {
      return `query: ${nfc}`;
    }
    return nfc;
  }
  if (name.includes("nomic-embed")) {
    if (inputRole === "query" && !/^search_query:\s*/i.test(nfc)) {
      return `search_query: ${nfc}`;
    }
    if (inputRole === "document" && !/^search_document:\s*/i.test(nfc)) {
      return `search_document: ${nfc}`;
    }
    return nfc;
  }
  return nfc;
}
function estimateDimensionsFromName(fileName) {
  const low = fileName.toLowerCase();
  if (low.includes("bge-m3")) return 1024;
  if (low.includes("embeddinggemma")) return 768;
  if (low.includes("nomic-embed")) return 768;
  if (low.includes("qwen3-embedding-0.6b")) return 1024;
  if (low.includes("arctic-embed")) return 768;
  return 1024;
}
function embeddingModelPriority(fileName) {
  const low = fileName.toLowerCase();
  if (low === "bge-m3-q8_0.gguf") return 0;
  if (low === "bge-m3-q4_k_m.gguf") return 1;
  if (low.includes("bge-m3")) return 2;
  return 10;
}
function makeEmbeddingModelEntry(filePath, configuredPooling) {
  if (!filePath || !existsSync17(filePath)) return null;
  try {
    const st = statSync13(filePath);
    if (!st.isFile()) return null;
    const filename = path17.basename(filePath);
    const id = filename.replace(/\.gguf$/i, "");
    return {
      id,
      filename,
      displayName: id,
      absolutePath: path17.resolve(filePath),
      sizeBytes: st.size,
      modifiedAt: Math.round(st.mtimeMs),
      pooling: inferEmbeddingPooling(filename, configuredPooling),
      dimensions: estimateDimensionsFromName(filename)
    };
  } catch {
    return null;
  }
}
function listInstalledEmbeddingModels(serverCfg) {
  const emb = getEffectiveEmbeddingConfig(serverCfg);
  const seen = /* @__PURE__ */ new Set();
  const results = [];
  const pushFile = (filePath) => {
    const abs = path17.resolve(filePath);
    const key = process.platform === "win32" ? abs.toLowerCase() : abs;
    if (seen.has(key)) return;
    const entry = makeEmbeddingModelEntry(abs, emb.pooling);
    if (!entry) return;
    seen.add(key);
    results.push(entry);
  };
  if (emb.modelPath && existsSync17(emb.modelPath)) {
    pushFile(emb.modelPath);
  }
  for (const dir of resolveEmbeddingsDirs(serverCfg)) {
    if (!existsSync17(dir)) continue;
    let entries;
    try {
      entries = readdirSync7(dir, { withFileTypes: true });
    } catch {
      continue;
    }
    for (const ent of entries) {
      const full = path17.join(dir, ent.name);
      if (ent.isFile() && /\.gguf$/i.test(ent.name)) {
        pushFile(full);
      } else if (ent.isDirectory()) {
        try {
          for (const sub of readdirSync7(full, { withFileTypes: true })) {
            if (sub.isFile() && /\.gguf$/i.test(sub.name)) {
              pushFile(path17.join(full, sub.name));
            }
          }
        } catch {
        }
      }
    }
  }
  results.sort((a, b) => {
    const pa = embeddingModelPriority(a.filename);
    const pb = embeddingModelPriority(b.filename);
    if (pa !== pb) return pa - pb;
    return a.filename.localeCompare(b.filename);
  });
  return results;
}
function resolveActiveEmbeddingModel(serverCfg, requestedModel) {
  const emb = getEffectiveEmbeddingConfig(serverCfg);
  const installed = listInstalledEmbeddingModels(serverCfg);
  const req = (requestedModel || "").trim().toLowerCase();
  if (req) {
    const exact = installed.find(
      (m) => m.id.toLowerCase() === req || m.filename.toLowerCase() === req || m.absolutePath.toLowerCase() === req
    );
    if (exact) return exact;
  }
  if (emb.modelPath && existsSync17(emb.modelPath)) {
    const configured = makeEmbeddingModelEntry(emb.modelPath, emb.pooling);
    if (configured) return configured;
  }
  return installed[0] ?? null;
}
function buildEmbeddingServerArgs(params) {
  const safeCtx = Math.max(512, Math.min(8192, Math.round(params.contextSize)));
  const safeUbatch = Math.max(256, Math.min(safeCtx, Math.round(params.ubatchSize)));
  const safeThreads = Math.max(1, Math.min(32, Math.round(params.threads)));
  const safePort = Math.max(1024, Math.min(65535, Math.round(params.port)));
  return [
    "-m",
    params.modelPath,
    "--embedding",
    "--pooling",
    params.pooling,
    "-ngl",
    "0",
    "-c",
    String(safeCtx),
    "-b",
    String(safeUbatch),
    "-ub",
    String(safeUbatch),
    "-t",
    String(safeThreads),
    "--host",
    "127.0.0.1",
    "--port",
    String(safePort)
  ];
}
var activeEmbeddingServer = null;
var embeddingStartPromise = null;
var embeddingIdleTimer = null;
var inFlightEmbeddingRequests = 0;
function clearIdleTimer() {
  if (embeddingIdleTimer) {
    clearTimeout(embeddingIdleTimer);
    embeddingIdleTimer = null;
  }
}
function scheduleIdleUnload(idleUnloadSec, logger) {
  clearIdleTimer();
  if (!activeEmbeddingServer || idleUnloadSec <= 0 || inFlightEmbeddingRequests > 0) return;
  embeddingIdleTimer = setTimeout(() => {
    embeddingIdleTimer = null;
    if (inFlightEmbeddingRequests > 0) return;
    logger?.(`\uC784\uBCA0\uB529 \uC11C\uBE0C \uC11C\uBC84\uAC00 ${idleUnloadSec}\uCD08 \uC720\uD734 \uC0C1\uD0DC\uC5EC\uC11C \uC885\uB8CC\uD569\uB2C8\uB2E4.`);
    void stopEmbeddingServer();
  }, idleUnloadSec * 1e3);
  embeddingIdleTimer.unref?.();
}
function isEmbeddingServerRunning() {
  return Boolean(
    activeEmbeddingServer && activeEmbeddingServer.child.exitCode === null && !activeEmbeddingServer.child.killed
  );
}
async function stopEmbeddingServer() {
  clearIdleTimer();
  const current = activeEmbeddingServer;
  activeEmbeddingServer = null;
  if (!current) return;
  const child = current.child;
  if (child.exitCode !== null || child.killed) return;
  if (process.platform === "win32" && child.pid) {
    await new Promise((resolve) => {
      execFile8("taskkill", ["/PID", String(child.pid), "/T", "/F"], { windowsHide: true }, () => resolve());
    });
    if (child.exitCode !== null || child.killed) return;
  }
  await new Promise((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      resolve();
    };
    const timer = setTimeout(() => {
      try {
        child.kill("SIGKILL");
      } catch {
      }
      finish();
    }, 2500);
    timer.unref?.();
    child.once("exit", () => {
      clearTimeout(timer);
      finish();
    });
    try {
      child.kill("SIGTERM");
    } catch {
      clearTimeout(timer);
      finish();
    }
  });
}
function resolveLlamaBinary(serverCfg, runtime) {
  if (serverCfg.llama_binary_path && existsSync17(serverCfg.llama_binary_path)) {
    return serverCfg.llama_binary_path;
  }
  if (runtime?.llamaServerPath && existsSync17(runtime.llamaServerPath)) {
    return runtime.llamaServerPath;
  }
  const probed = probeRuntime(serverCfg.runtime_dir, runtime?.backend ?? "cpu", {
    llama: serverCfg.llama_binary_path
  });
  return probed.llamaServerPath;
}
async function waitForEmbeddingHealth(baseUrl, child, timeoutMs) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (child.exitCode !== null) return false;
    try {
      const res = await fetch(`${baseUrl}/health`, { signal: AbortSignal.timeout(1500) });
      if (res.ok) return true;
    } catch {
    }
    await new Promise((r) => setTimeout(r, 150));
  }
  return false;
}
async function ensureEmbeddingServer(serverCfg, runtime, model, logger) {
  const emb = getEffectiveEmbeddingConfig(serverCfg);
  const pooling = inferEmbeddingPooling(model.filename, emb.pooling);
  const baseUrl = `http://127.0.0.1:${emb.port}`;
  if (activeEmbeddingServer && activeEmbeddingServer.child.exitCode === null && !activeEmbeddingServer.child.killed && activeEmbeddingServer.modelPath === model.absolutePath && activeEmbeddingServer.pooling === pooling && activeEmbeddingServer.port === emb.port && activeEmbeddingServer.threads === emb.threads && activeEmbeddingServer.contextSize === emb.contextSize && activeEmbeddingServer.ubatchSize === emb.ubatchSize) {
    clearIdleTimer();
    return baseUrl;
  }
  if (embeddingStartPromise) {
    return embeddingStartPromise;
  }
  const binary = resolveLlamaBinary(serverCfg, runtime);
  if (!binary) {
    throw new EmbeddingRuntimeError(
      503,
      "llama-server \uC2E4\uD589 \uD30C\uC77C\uC774 \uC900\uBE44\uB418\uC9C0 \uC54A\uC558\uC2B5\uB2C8\uB2E4. PC \uC11C\uBC84 \uB7F0\uD0C0\uC784 \uC900\uBE44\uB97C \uBA3C\uC800 \uC644\uB8CC\uD574 \uC8FC\uC138\uC694.",
      "llama_binary_missing"
    );
  }
  const prefixArgs = Array.isArray(serverCfg.llama_binary_prefix_args) ? serverCfg.llama_binary_prefix_args : [];
  const serverArgs = buildEmbeddingServerArgs({
    modelPath: model.absolutePath,
    pooling,
    port: emb.port,
    threads: emb.threads,
    contextSize: emb.contextSize,
    ubatchSize: emb.ubatchSize
  });
  embeddingStartPromise = (async () => {
    await stopEmbeddingServer();
    logger?.(
      `CPU \uC804\uC6A9 \uC784\uBCA0\uB529 \uC11C\uBE0C \uC11C\uBC84 \uAE30\uB3D9: ${model.filename} (pooling=${pooling}, ngl=0, port=${emb.port}, threads=${emb.threads})`
    );
    const runtimeInfo = runtime ?? probeRuntime(serverCfg.runtime_dir, "cpu", {
      llama: serverCfg.llama_binary_path
    });
    const env = buildRuntimeEnv(process.env, runtimeInfo, binary);
    const child = spawn6(binary, [...prefixArgs, ...serverArgs], {
      cwd: path17.dirname(binary),
      env,
      windowsHide: true,
      stdio: ["ignore", "pipe", "pipe"]
    });
    child.on("error", (err) => {
      stderrTail.push(`spawn error: ${err.message}`);
      if (activeEmbeddingServer?.child === child) {
        activeEmbeddingServer = null;
      }
    });
    const stderrTail = [];
    const collect = (chunk) => {
      const text = chunk.toString("utf8").trim();
      if (!text) return;
      for (const line2 of text.split(/\r?\n/)) {
        if (!line2.trim()) continue;
        stderrTail.push(line2.trim());
        if (stderrTail.length > 20) stderrTail.shift();
      }
    };
    child.stdout?.on("data", collect);
    child.stderr?.on("data", collect);
    activeEmbeddingServer = {
      child,
      modelPath: model.absolutePath,
      modelId: model.id,
      pooling,
      port: emb.port,
      threads: emb.threads,
      contextSize: emb.contextSize,
      ubatchSize: emb.ubatchSize,
      stderrTail
    };
    child.once("exit", () => {
      if (activeEmbeddingServer?.child === child) {
        activeEmbeddingServer = null;
        clearIdleTimer();
      }
    });
    const healthy = await waitForEmbeddingHealth(baseUrl, child, 45e3);
    if (!healthy) {
      const tail = stderrTail.slice(-4).join(" | ");
      await stopEmbeddingServer();
      throw new EmbeddingRuntimeError(
        503,
        `\uC784\uBCA0\uB529 \uC11C\uBE0C \uC11C\uBC84\uAC00 \uC900\uBE44 \uC2DC\uAC04 \uB0B4\uC5D0 \uC751\uB2F5\uD558\uC9C0 \uC54A\uC558\uC2B5\uB2C8\uB2E4.${tail ? ` (${tail})` : ""}`,
        "embedding_server_timeout"
      );
    }
    return baseUrl;
  })().finally(() => {
    embeddingStartPromise = null;
  });
  return embeddingStartPromise;
}
function estimateTokenCount(texts) {
  let total = 0;
  for (const t of texts) {
    total += Math.max(1, Math.ceil(t.length / 2.5));
  }
  return total;
}
function normalizeUpstreamVectors(payload, expectedCount) {
  if (payload && typeof payload === "object" && !Array.isArray(payload)) {
    const rec = payload;
    if (Array.isArray(rec.data)) {
      const indexed = rec.data.map((item, idx) => {
        const obj = item && typeof item === "object" ? item : {};
        const rawEmb = obj.embedding;
        const vec = Array.isArray(rawEmb) ? Array.isArray(rawEmb[0]) ? rawEmb[0].map(Number) : rawEmb.map(Number) : [];
        const index = typeof obj.index === "number" && Number.isFinite(obj.index) ? obj.index : idx;
        return { index, vec };
      }).sort((a, b) => a.index - b.index);
      const usage = rec.usage && typeof rec.usage === "object" ? rec.usage : void 0;
      return {
        vectors: indexed.map((i) => i.vec),
        promptTokens: typeof usage?.prompt_tokens === "number" ? usage.prompt_tokens : void 0,
        totalTokens: typeof usage?.total_tokens === "number" ? usage.total_tokens : void 0
      };
    }
    if (Array.isArray(rec.embedding)) {
      const raw = rec.embedding;
      const vec = Array.isArray(raw[0]) ? raw[0].map(Number) : raw.map(Number);
      return { vectors: [vec] };
    }
  }
  if (Array.isArray(payload)) {
    const indexed = payload.map((item, idx) => {
      const obj = item && typeof item === "object" ? item : {};
      const rawEmb = obj.embedding;
      const vec = Array.isArray(rawEmb) ? Array.isArray(rawEmb[0]) ? rawEmb[0].map(Number) : rawEmb.map(Number) : [];
      const index = typeof obj.index === "number" && Number.isFinite(obj.index) ? obj.index : idx;
      return { index, vec };
    }).sort((a, b) => a.index - b.index);
    return { vectors: indexed.map((i) => i.vec) };
  }
  if (expectedCount > 0) {
    throw new EmbeddingRuntimeError(502, "\uC784\uBCA0\uB529 \uC11C\uBE0C \uC11C\uBC84 \uC751\uB2F5 \uD615\uC2DD\uC744 \uD574\uC11D\uD560 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4.");
  }
  return { vectors: [] };
}
async function runEmbeddings(serverCfg, runtime, req, logger) {
  const emb = getEffectiveEmbeddingConfig(serverCfg);
  if (!emb.enabled) {
    throw new EmbeddingRuntimeError(
      503,
      "PC \uC11C\uBC84 \uD55C\uAD6D\uC5B4 \uC784\uBCA0\uB529 \uAE30\uB2A5\uC774 \uBE44\uD65C\uC131\uD654\uB418\uC5B4 \uC788\uC2B5\uB2C8\uB2E4. \uC124\uC815\uC5D0\uC11C \uC784\uBCA0\uB529\uC744 \uCF1C \uC8FC\uC138\uC694.",
      "embedding_disabled"
    );
  }
  const rawInputs = Array.isArray(req.input) ? req.input : [req.input];
  if (rawInputs.length === 0) {
    throw new EmbeddingRuntimeError(400, "\uC784\uBCA0\uB529\uD560 \uC785\uB825 \uD14D\uC2A4\uD2B8(input)\uAC00 \uBE44\uC5B4 \uC788\uC2B5\uB2C8\uB2E4.", "empty_input");
  }
  const inputs = rawInputs.map((item) => {
    if (typeof item !== "string") {
      throw new EmbeddingRuntimeError(400, "\uC784\uBCA0\uB529 \uC785\uB825\uC740 \uBB38\uC790\uC5F4 \uB610\uB294 \uBB38\uC790\uC5F4 \uBC30\uC5F4\uC774\uC5B4\uC57C \uD569\uB2C8\uB2E4.", "invalid_input");
    }
    return item;
  });
  const model = resolveActiveEmbeddingModel(serverCfg, req.model);
  if (!model) {
    throw new EmbeddingRuntimeError(
      503,
      "\uC124\uCE58\uB41C \uD55C\uAD6D\uC5B4 \uC784\uBCA0\uB529 \uBAA8\uB378\uC774 \uC5C6\uC2B5\uB2C8\uB2E4. BGE-M3 GGUF \uBAA8\uB378\uC744 \uC124\uCE58\uD55C \uB4A4 \uB2E4\uC2DC \uC2DC\uB3C4\uD574 \uC8FC\uC138\uC694.",
      "embedding_model_missing"
    );
  }
  const preparedInputs = inputs.map(
    (text) => applyEmbeddingInputPrefix(text, model.filename, req.inputRole)
  );
  inFlightEmbeddingRequests += 1;
  clearIdleTimer();
  try {
    const baseUrl = await ensureEmbeddingServer(serverCfg, runtime, model, logger);
    const bodyPayload = {
      model: model.id,
      input: preparedInputs.length === 1 ? preparedInputs[0] : preparedInputs
    };
    if (req.encodingFormat) {
      bodyPayload.encoding_format = req.encodingFormat;
    }
    let upstreamRes = await fetch(`${baseUrl}/v1/embeddings`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(bodyPayload),
      signal: AbortSignal.timeout(12e4)
    });
    if (upstreamRes.status === 404) {
      upstreamRes = await fetch(`${baseUrl}/embedding`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content: preparedInputs }),
        signal: AbortSignal.timeout(12e4)
      });
    }
    if (!upstreamRes.ok) {
      const detail = await upstreamRes.text().catch(() => "");
      throw new EmbeddingRuntimeError(
        upstreamRes.status >= 500 ? 502 : upstreamRes.status,
        `\uC784\uBCA0\uB529 \uC0DD\uC131\uC5D0 \uC2E4\uD328\uD588\uC2B5\uB2C8\uB2E4 (${upstreamRes.status})${detail ? `: ${detail.slice(0, 240)}` : ""}`,
        "embedding_upstream_error"
      );
    }
    const upstreamJson = await upstreamRes.json();
    const normalized = normalizeUpstreamVectors(upstreamJson, preparedInputs.length);
    if (normalized.vectors.length !== preparedInputs.length || normalized.vectors.some((v) => v.length === 0)) {
      throw new EmbeddingRuntimeError(
        502,
        `\uC784\uBCA0\uB529 \uBCA1\uD130 \uAC1C\uC218\uAC00 \uC77C\uCE58\uD558\uC9C0 \uC54A\uC2B5\uB2C8\uB2E4 (\uC694\uCCAD ${preparedInputs.length}\uAC74, \uC751\uB2F5 ${normalized.vectors.length}\uAC74).`,
        "embedding_count_mismatch"
      );
    }
    const estTokens = estimateTokenCount(preparedInputs);
    const promptTokens = normalized.promptTokens ?? estTokens;
    const totalTokens = normalized.totalTokens ?? promptTokens;
    return {
      object: "list",
      data: normalized.vectors.map((embedding, index) => ({
        object: "embedding",
        index,
        embedding
      })),
      model: model.id,
      usage: {
        prompt_tokens: promptTokens,
        total_tokens: totalTokens
      }
    };
  } finally {
    inFlightEmbeddingRequests = Math.max(0, inFlightEmbeddingRequests - 1);
    scheduleIdleUnload(emb.idleUnloadSec, logger);
  }
}
var embeddingInstallState = {
  running: false,
  artifactId: "",
  artifactName: "",
  queue: [],
  completed: [],
  percent: 0,
  message: "",
  error: null,
  cancelled: false,
  finishedAt: null
};
var embeddingInstallAbort = null;
function getEmbeddingInstallStatus() {
  return {
    ...embeddingInstallState,
    queue: [...embeddingInstallState.queue],
    completed: [...embeddingInstallState.completed]
  };
}
function cancelEmbeddingInstall() {
  if (embeddingInstallAbort) {
    embeddingInstallState.cancelled = true;
    embeddingInstallState.message = "\uC784\uBCA0\uB529 \uBAA8\uB378 \uB2E4\uC6B4\uB85C\uB4DC \uCDE8\uC18C \uC911...";
    embeddingInstallAbort.abort();
  }
  return getEmbeddingInstallStatus();
}
function resolveEmbeddingArtifactPath(spec) {
  return path17.join(primaryEmbeddingsDir(), spec.fileName);
}
function isEmbeddingArtifactInstalled(serverCfg, spec) {
  const installed = listInstalledEmbeddingModels(serverCfg);
  return installed.some((m) => m.filename.toLowerCase() === spec.fileName.toLowerCase());
}
function getEmbeddingCatalog(serverCfg) {
  return {
    ok: true,
    artifacts: KOREAN_EMBEDDING_ARTIFACTS.map((spec) => ({
      id: spec.id,
      name: spec.name,
      recommended: spec.recommended,
      rank: spec.rank,
      dimensions: spec.dimensions,
      contextLength: spec.contextLength,
      license: spec.license,
      queryPrefixRequired: spec.queryPrefixRequired,
      description: spec.description,
      sizeHint: spec.sizeHint,
      fileName: spec.fileName,
      installed: isEmbeddingArtifactInstalled(serverCfg, spec),
      targetPath: resolveEmbeddingArtifactPath(spec)
    })),
    installStatus: getEmbeddingInstallStatus(),
    embeddingsDir: primaryEmbeddingsDir()
  };
}
async function downloadEmbeddingFile(url, destPath, signal, onProgress) {
  mkdirSync12(path17.dirname(destPath), { recursive: true });
  const tmpPath = `${destPath}.part`;
  const res = await fetch(url, {
    headers: { "User-Agent": "rona-pc-server" },
    redirect: "follow",
    signal
  });
  if (!res.ok || !res.body) {
    throw new Error(`\uC784\uBCA0\uB529 \uBAA8\uB378 \uB0B4\uB824\uBC1B\uAE30 \uC2E4\uD328 (${res.status}): ${path17.basename(destPath)}`);
  }
  const total = Number(res.headers.get("content-length") || 0);
  let received = 0;
  const out = createWriteStream7(tmpPath);
  const nodeStream = Readable4.fromWeb(
    res.body
  );
  nodeStream.on("data", (chunk) => {
    received += chunk.length;
    if (total > 0) onProgress(Math.min(1, received / total));
  });
  try {
    await pipeline3(nodeStream, out);
    renameSync9(tmpPath, destPath);
  } catch (err) {
    rmSync10(tmpPath, { force: true });
    throw err;
  }
}
function startEmbeddingArtifactInstall(artifactIds) {
  if (embeddingInstallState.running) {
    return {
      accepted: false,
      status: getEmbeddingInstallStatus(),
      error: "\uC774\uBBF8 \uC784\uBCA0\uB529 \uBAA8\uB378\uC744 \uC124\uCE58\uD558\uACE0 \uC788\uC2B5\uB2C8\uB2E4."
    };
  }
  const requested = artifactIds.length > 0 ? artifactIds : ["bge-m3-q8_0"];
  const uniqueIds = [...new Set(requested.map((s) => s.trim()).filter(Boolean))];
  const specs = uniqueIds.map((id) => KOREAN_EMBEDDING_ARTIFACTS.find((a) => a.id === id)).filter((a) => Boolean(a));
  if (specs.length === 0) {
    return {
      accepted: false,
      status: getEmbeddingInstallStatus(),
      error: "\uC124\uCE58\uD560 \uC720\uD6A8\uD55C \uD55C\uAD6D\uC5B4 \uC784\uBCA0\uB529 \uBAA8\uB378\uC744 \uC120\uD0DD\uD574 \uC8FC\uC138\uC694."
    };
  }
  embeddingInstallAbort = new AbortController();
  Object.assign(embeddingInstallState, {
    running: true,
    artifactId: specs[0].id,
    artifactName: specs[0].name,
    queue: specs.map((s) => s.id),
    completed: [],
    percent: 0,
    message: `${specs[0].name} \uB0B4\uB824\uBC1B\uAE30\uB97C \uC900\uBE44\uD558\uB294 \uC911...`,
    error: null,
    cancelled: false,
    finishedAt: null
  });
  const signal = embeddingInstallAbort.signal;
  void (async () => {
    try {
      for (let i = 0; i < specs.length; i++) {
        if (signal.aborted) throw new Error("\uC0AC\uC6A9\uC790\uAC00 \uC124\uCE58\uB97C \uCDE8\uC18C\uD588\uC2B5\uB2C8\uB2E4.");
        const spec = specs[i];
        const dest = resolveEmbeddingArtifactPath(spec);
        embeddingInstallState.artifactId = spec.id;
        embeddingInstallState.artifactName = spec.name;
        const basePct = i / specs.length * 100;
        const slicePct = 100 / specs.length;
        embeddingInstallState.message = `${spec.name} \uB0B4\uB824\uBC1B\uB294 \uC911...`;
        await downloadEmbeddingFile(spec.url, dest, signal, (ratio) => {
          embeddingInstallState.percent = Math.round(basePct + ratio * slicePct);
        });
        embeddingInstallState.completed.push(spec.id);
        embeddingInstallState.percent = Math.round((i + 1) / specs.length * 100);
      }
      embeddingInstallState.percent = 100;
      embeddingInstallState.message = "\uD55C\uAD6D\uC5B4 \uC784\uBCA0\uB529 \uBAA8\uB378 \uC124\uCE58\uAC00 \uC644\uB8CC\uB418\uC5C8\uC2B5\uB2C8\uB2E4.";
      embeddingInstallState.finishedAt = Date.now();
    } catch (err) {
      const aborted = signal.aborted || embeddingInstallState.cancelled;
      embeddingInstallState.error = aborted ? null : err instanceof Error ? err.message : String(err);
      embeddingInstallState.message = aborted ? "\uC124\uCE58\uAC00 \uCDE8\uC18C\uB418\uC5C8\uC2B5\uB2C8\uB2E4." : `\uC124\uCE58 \uC2E4\uD328: ${embeddingInstallState.error}`;
      embeddingInstallState.finishedAt = Date.now();
    } finally {
      embeddingInstallState.running = false;
      embeddingInstallAbort = null;
    }
  })();
  return { accepted: true, status: getEmbeddingInstallStatus() };
}
function getEmbeddingStatus(serverCfg, runtime) {
  const emb = getEffectiveEmbeddingConfig(serverCfg);
  const binaryPath = resolveLlamaBinary(serverCfg, runtime);
  const installed = listInstalledEmbeddingModels(serverCfg);
  const active = resolveActiveEmbeddingModel(serverCfg);
  const resolvedPooling = active ? inferEmbeddingPooling(active.filename, emb.pooling) : emb.pooling;
  const available = Boolean(emb.enabled && binaryPath && active);
  let message = "\uC81C\uB85C VRAM CPU \uC784\uBCA0\uB529\uC774 \uC900\uBE44\uB418\uC5C8\uC2B5\uB2C8\uB2E4.";
  if (!emb.enabled) {
    message = "\uC784\uBCA0\uB529 \uAE30\uB2A5\uC774 \uBE44\uD65C\uC131\uD654\uB418\uC5B4 \uC788\uC2B5\uB2C8\uB2E4.";
  } else if (!binaryPath) {
    message = "llama-server \uB7F0\uD0C0\uC784\uC774 \uD544\uC694\uD569\uB2C8\uB2E4.";
  } else if (!active) {
    message = "BGE-M3 \uD55C\uAD6D\uC5B4 \uC784\uBCA0\uB529 \uBAA8\uB378\uC774 \uC124\uCE58\uB418\uC9C0 \uC54A\uC558\uC2B5\uB2C8\uB2E4.";
  } else if (isEmbeddingServerRunning()) {
    message = `${active.id} \uBAA8\uB378\uC774 CPU \uC804\uC6A9\uC73C\uB85C \uC2E4\uD589 \uC911\uC785\uB2C8\uB2E4.`;
  }
  return {
    ok: true,
    enabled: emb.enabled,
    available,
    running: isEmbeddingServerRunning(),
    zeroVramCpuOnly: true,
    nGpuLayers: 0,
    port: emb.port,
    threads: emb.threads,
    contextSize: emb.contextSize,
    ubatchSize: emb.ubatchSize,
    idleUnloadSec: emb.idleUnloadSec,
    binaryPath,
    activeModelId: active?.id ?? "",
    activeModelPath: active?.absolutePath ?? "",
    resolvedPooling,
    installedModels: installed.map(({ absolutePath: _abs, ...pub }) => pub),
    embeddingsDir: primaryEmbeddingsDir(),
    message
  };
}

// src/httpServer.ts
import { spawn as spawn7 } from "node:child_process";
import { timingSafeEqual } from "node:crypto";
import { createReadStream as createReadStream4, existsSync as existsSync19, mkdirSync as mkdirSync14, readdirSync as readdirSync9, readFileSync as readFileSync9, statSync as statSync15 } from "node:fs";
import http3 from "node:http";
import path19 from "node:path";

// src/koreanDocumentParser.ts
import zlib from "node:zlib";
var MAX_PDF_INFLATE_BYTES = 32 * 1024 * 1024;
var DEFAULT_CHUNK_CHARS = 420;
var DEFAULT_OVERLAP_CHARS = 60;
function decodeKoreanTextBuffer(buf) {
  if (buf.length === 0) return "";
  if (buf.length >= 3 && buf[0] === 239 && buf[1] === 187 && buf[2] === 191) {
    return normalizeDecodedText(buf.subarray(3).toString("utf8"));
  }
  if (buf.length >= 2 && buf[0] === 255 && buf[1] === 254) {
    return normalizeDecodedText(buf.subarray(2).toString("utf16le"));
  }
  if (buf.length >= 2 && buf[0] === 254 && buf[1] === 255) {
    const body = Buffer.from(buf.subarray(2));
    if (body.length % 2 === 1) body.subarray(0, body.length - 1);
    const even = body.length % 2 === 0 ? body : body.subarray(0, body.length - 1);
    even.swap16();
    return normalizeDecodedText(even.toString("utf16le"));
  }
  let decoded = "";
  try {
    decoded = new TextDecoder("utf-8", { fatal: true }).decode(buf);
  } catch {
    try {
      decoded = new TextDecoder("euc-kr", { fatal: false }).decode(buf);
    } catch {
      decoded = new TextDecoder("utf-8", { fatal: false }).decode(buf);
    }
  }
  return normalizeDecodedText(decoded);
}
function normalizeDecodedText(raw) {
  return raw.replace(/\uFEFF/g, "").replace(/\u0000/g, "").replace(/\r\n/g, "\n").replace(/\r/g, "\n").normalize("NFC");
}
function createEmptyCMap() {
  return { byLen: /* @__PURE__ */ new Map(), lengthsDesc: [] };
}
function addCMapEntry(cmap, srcHexRaw, unicodeStr) {
  const srcHex = srcHexRaw.replace(/\s+/g, "").toUpperCase();
  if (!srcHex || srcHex.length % 2 !== 0 || !unicodeStr) return;
  let bucket = cmap.byLen.get(srcHex.length);
  if (!bucket) {
    bucket = /* @__PURE__ */ new Map();
    cmap.byLen.set(srcHex.length, bucket);
    cmap.lengthsDesc = [...cmap.byLen.keys()].sort((a, b) => b - a);
  }
  bucket.set(srcHex, unicodeStr);
}
function mergeCMaps(cmaps) {
  const merged = createEmptyCMap();
  for (const cm of cmaps) {
    for (const [, bucket] of cm.byLen) {
      for (const [k, v] of bucket) {
        addCMapEntry(merged, k, v);
      }
    }
  }
  return merged;
}
function decodeUtf16BeHex(hexRaw) {
  const clean = hexRaw.replace(/\s+/g, "");
  if (!clean) return "";
  const padded = clean.length % 2 === 0 ? clean : `${clean}0`;
  const raw = Buffer.from(padded, "hex");
  if (raw.length === 1) {
    return String.fromCharCode(raw[0]);
  }
  const start = raw.length >= 2 && raw[0] === 254 && raw[1] === 255 ? 2 : 0;
  const slice = Buffer.from(raw.subarray(start));
  const evenLen = slice.length - slice.length % 2;
  if (evenLen <= 0) return "";
  const even = slice.subarray(0, evenLen);
  even.swap16();
  return even.toString("utf16le");
}
function incrementHexCode(baseHex, offset) {
  const clean = baseHex.replace(/\s+/g, "").toUpperCase();
  const val = parseInt(clean, 16) + offset;
  return val.toString(16).toUpperCase().padStart(clean.length, "0");
}
var MAX_CMAP_TOTAL_ENTRIES = 65536;
function parseToUnicodeCMap(cmapText) {
  const cmap = createEmptyCMap();
  let totalAdded = 0;
  const bfCharRe = /beginbfchar([\s\S]*?)endbfchar/g;
  let match;
  while ((match = bfCharRe.exec(cmapText)) !== null && totalAdded < MAX_CMAP_TOTAL_ENTRIES) {
    const body = match[1];
    const pairRe = /<([0-9A-Fa-f\s]+)>\s*<([0-9A-Fa-f\s]+)>/g;
    let p;
    while ((p = pairRe.exec(body)) !== null && totalAdded < MAX_CMAP_TOTAL_ENTRIES) {
      const dst = decodeUtf16BeHex(p[2]);
      if (dst) {
        addCMapEntry(cmap, p[1], dst);
        totalAdded += 1;
      }
    }
  }
  const bfRangeRe = /beginbfrange([\s\S]*?)endbfrange/g;
  while ((match = bfRangeRe.exec(cmapText)) !== null && totalAdded < MAX_CMAP_TOTAL_ENTRIES) {
    const body = match[1];
    const entryRe = /<([0-9A-Fa-f\s]+)>\s*<([0-9A-Fa-f\s]+)>\s*(?:\[([\s\S]*?)\]|<([0-9A-Fa-f\s]+)>)/g;
    let r;
    while ((r = entryRe.exec(body)) !== null && totalAdded < MAX_CMAP_TOTAL_ENTRIES) {
      const startHex = r[1].replace(/\s+/g, "").toUpperCase();
      const endHex = r[2].replace(/\s+/g, "").toUpperCase();
      const startCode = parseInt(startHex, 16);
      const endCode = parseInt(endHex, 16);
      if (!Number.isFinite(startCode) || !Number.isFinite(endCode) || endCode < startCode) continue;
      const remaining = MAX_CMAP_TOTAL_ENTRIES - totalAdded;
      const count = Math.min(endCode - startCode + 1, remaining, 65536);
      if (r[3] !== void 0) {
        const arrItems = [...r[3].matchAll(/<([0-9A-Fa-f\s]+)>/g)];
        for (let i = 0; i < Math.min(count, arrItems.length); i++) {
          const srcKey = (startCode + i).toString(16).toUpperCase().padStart(startHex.length, "0");
          const dst = decodeUtf16BeHex(arrItems[i][1]);
          if (dst) {
            addCMapEntry(cmap, srcKey, dst);
            totalAdded += 1;
          }
        }
      } else if (r[4] !== void 0) {
        const dstBaseHex = r[4].replace(/\s+/g, "").toUpperCase();
        for (let i = 0; i < count; i++) {
          const srcKey = (startCode + i).toString(16).toUpperCase().padStart(startHex.length, "0");
          const dstHex = incrementHexCode(dstBaseHex, i);
          const dst = decodeUtf16BeHex(dstHex);
          if (dst) {
            addCMapEntry(cmap, srcKey, dst);
            totalAdded += 1;
          }
        }
      }
    }
  }
  return cmap;
}
function decodeHexWithCMap(hexClean, cmap) {
  if (!hexClean || cmap.lengthsDesc.length === 0) return { text: "", hitRatio: 0 };
  const upper = hexClean.toUpperCase();
  let pos = 0;
  let hits = 0;
  let total = 0;
  let out = "";
  while (pos < upper.length) {
    let matched = false;
    for (const len of cmap.lengthsDesc) {
      if (pos + len > upper.length) continue;
      const key = upper.slice(pos, pos + len);
      const mapped = cmap.byLen.get(len)?.get(key);
      if (mapped !== void 0) {
        out += mapped;
        pos += len;
        hits += 1;
        total += 1;
        matched = true;
        break;
      }
    }
    if (!matched) {
      const step = Math.min(2, upper.length - pos);
      const byteVal = parseInt(upper.slice(pos, pos + step), 16);
      if (Number.isFinite(byteVal) && byteVal >= 32 && byteVal <= 126) {
        out += String.fromCharCode(byteVal);
      }
      pos += step;
      total += 1;
    }
  }
  return { text: out, hitRatio: total > 0 ? hits / total : 0 };
}
function looksLikeUtf16BeHex(hexClean) {
  if (hexClean.length < 4 || hexClean.length % 4 !== 0) return false;
  let unicodeLikeUnits = 0;
  const totalUnits = hexClean.length / 4;
  for (let i = 0; i < hexClean.length; i += 4) {
    const code = parseInt(hexClean.slice(i, i + 4), 16);
    const isAscii16 = code === 10 || code === 13 || code === 9 || code >= 32 && code <= 126;
    const isHangul = code >= 44032 && code <= 55203 || code >= 4352 && code <= 4607 || code >= 12592 && code <= 12687;
    const isCjkOrPunct = code >= 12288 && code <= 12351 || code >= 19968 && code <= 40959 || code >= 65280 && code <= 65519 || code >= 8192 && code <= 8303;
    if (isAscii16 || isHangul || isCjkOrPunct) {
      unicodeLikeUnits += 1;
    }
  }
  return unicodeLikeUnits / totalUnits >= 0.7;
}
function decodePdfHexString(hexRaw, primaryCMap, fallbackCMap) {
  const clean = hexRaw.replace(/\s+/g, "");
  if (!clean) return "";
  if (clean.toUpperCase().startsWith("FEFF")) {
    return decodeUtf16BeHex(clean);
  }
  if (primaryCMap && primaryCMap.lengthsDesc.length > 0) {
    const res = decodeHexWithCMap(clean, primaryCMap);
    if (res.hitRatio >= 0.45) return res.text;
  }
  if (fallbackCMap && fallbackCMap.lengthsDesc.length > 0) {
    const res = decodeHexWithCMap(clean, fallbackCMap);
    if (res.hitRatio >= 0.45) return res.text;
  }
  if (looksLikeUtf16BeHex(clean)) {
    return decodeUtf16BeHex(clean);
  }
  const padded = clean.length % 2 === 0 ? clean : `${clean}0`;
  const bytes = Buffer.from(padded, "hex");
  try {
    return new TextDecoder("utf-8", { fatal: true }).decode(bytes);
  } catch {
    return bytes.toString("latin1");
  }
}
function unescapePdfLiteralBytes(rawLiteral) {
  const out = [];
  for (let i = 0; i < rawLiteral.length; i++) {
    const ch = rawLiteral.charCodeAt(i);
    if (ch !== 92) {
      out.push(ch & 255);
      continue;
    }
    i += 1;
    if (i >= rawLiteral.length) break;
    const next = rawLiteral[i];
    if (next === "n") out.push(10);
    else if (next === "r") out.push(13);
    else if (next === "t") out.push(9);
    else if (next === "b") out.push(8);
    else if (next === "f") out.push(12);
    else if (next === "(" || next === ")" || next === "\\") out.push(next.charCodeAt(0));
    else if (next === "\r") {
      if (rawLiteral[i + 1] === "\n") i += 1;
    } else if (next === "\n") {
    } else if (next >= "0" && next <= "7") {
      let oct = next;
      if (i + 1 < rawLiteral.length && rawLiteral[i + 1] >= "0" && rawLiteral[i + 1] <= "7") {
        oct += rawLiteral[++i];
      }
      if (i + 1 < rawLiteral.length && rawLiteral[i + 1] >= "0" && rawLiteral[i + 1] <= "7") {
        oct += rawLiteral[++i];
      }
      out.push(parseInt(oct, 8) & 255);
    } else {
      out.push(next.charCodeAt(0) & 255);
    }
  }
  return Buffer.from(out);
}
function decodePdfLiteralString(rawLiteral, primaryCMap, fallbackCMap) {
  const bytes = unescapePdfLiteralBytes(rawLiteral);
  if (bytes.length === 0) return "";
  if (bytes.length >= 2 && bytes[0] === 254 && bytes[1] === 255) {
    return decodeUtf16BeHex(bytes.toString("hex"));
  }
  if (primaryCMap && primaryCMap.lengthsDesc.length > 0) {
    const res = decodeHexWithCMap(bytes.toString("hex"), primaryCMap);
    if (res.hitRatio >= 0.5) return res.text;
  }
  if (fallbackCMap && fallbackCMap.lengthsDesc.length > 0) {
    const res = decodeHexWithCMap(bytes.toString("hex"), fallbackCMap);
    if (res.hitRatio >= 0.5) return res.text;
  }
  try {
    return new TextDecoder("utf-8", { fatal: true }).decode(bytes);
  } catch {
    return bytes.toString("latin1");
  }
}
function tokenizePdfContentStream(src) {
  const tokens = [];
  const len = src.length;
  let i = 0;
  const skipWsAndComments = () => {
    while (i < len) {
      const c = src[i];
      if (c === "%") {
        while (i < len && src[i] !== "\n" && src[i] !== "\r") i += 1;
      } else if (c === " " || c === "	" || c === "\n" || c === "\r" || c === "\f" || c === "\0") {
        i += 1;
      } else {
        break;
      }
    }
  };
  const MAX_PDF_ARRAY_DEPTH = 64;
  const readOne = (arrayDepth = 0) => {
    skipWsAndComments();
    if (i >= len) return null;
    const c = src[i];
    if (c === "(") {
      i += 1;
      let depth = 1;
      let out = "";
      while (i < len && depth > 0) {
        const ch = src[i];
        if (ch === "\\" && i + 1 < len) {
          out += ch + src[i + 1];
          i += 2;
          continue;
        }
        if (ch === "(") depth += 1;
        else if (ch === ")") {
          depth -= 1;
          if (depth === 0) {
            i += 1;
            break;
          }
        }
        out += ch;
        i += 1;
      }
      return { kind: "literal", value: out };
    }
    if (c === "<" && src[i + 1] === "<") {
      i += 2;
      let depth = 1;
      while (i < len && depth > 0) {
        if (src[i] === "<" && src[i + 1] === "<") {
          depth += 1;
          i += 2;
        } else if (src[i] === ">" && src[i + 1] === ">") {
          depth -= 1;
          i += 2;
        } else {
          i += 1;
        }
      }
      return { kind: "op", value: "<<>>" };
    }
    if (c === "<") {
      i += 1;
      const start2 = i;
      while (i < len && src[i] !== ">") i += 1;
      const hex = src.slice(start2, i);
      if (i < len && src[i] === ">") i += 1;
      return { kind: "hex", value: hex };
    }
    if (c === "[") {
      i += 1;
      if (arrayDepth >= MAX_PDF_ARRAY_DEPTH) {
        let skipped = 1;
        while (i < len && skipped > 0) {
          if (src[i] === "[") skipped += 1;
          else if (src[i] === "]") skipped -= 1;
          i += 1;
        }
        return { kind: "array", items: [] };
      }
      const items = [];
      while (i < len) {
        skipWsAndComments();
        if (i >= len) break;
        if (src[i] === "]") {
          i += 1;
          break;
        }
        const item = readOne(arrayDepth + 1);
        if (!item) break;
        items.push(item);
      }
      return { kind: "array", items };
    }
    if (c === "/") {
      i += 1;
      const start2 = i;
      while (i < len && !/[\s()<>[\]{}/%]/.test(src[i])) i += 1;
      return { kind: "name", value: src.slice(start2, i) };
    }
    if (c === "'" || c === '"') {
      i += 1;
      return { kind: "op", value: c };
    }
    const start = i;
    while (i < len && !/[\s()<>[\]{}/%"]/.test(src[i])) {
      if (src[i] === "'") break;
      i += 1;
    }
    const word = src.slice(start, i);
    if (!word) {
      i += 1;
      return null;
    }
    if (/^[+-]?(?:\d+\.?\d*|\.\d+)$/.test(word)) {
      return { kind: "number", value: Number(word) };
    }
    return { kind: "op", value: word };
  };
  while (i < len) {
    const tok = readOne();
    if (!tok) break;
    tokens.push(tok);
  }
  return tokens;
}
function extractTextFromContentStream(streamText, fontCMapByName, globalCMap) {
  if (!streamText.includes("BT") && !streamText.includes("Tj") && !streamText.includes("TJ")) {
    return "";
  }
  const tokens = tokenizePdfContentStream(streamText);
  const operands = [];
  let inText = false;
  let currentFont = "";
  let lastY = null;
  let out = "";
  const appendText = (s) => {
    if (!s) return;
    out += s;
  };
  const appendNewline = () => {
    if (out.length > 0 && !out.endsWith("\n")) {
      out += "\n";
    }
  };
  const decodeStringToken = (tok) => {
    const fontCMap = currentFont ? fontCMapByName.get(currentFont) : void 0;
    if (tok.kind === "hex") return decodePdfHexString(tok.value, fontCMap, globalCMap);
    if (tok.kind === "literal") return decodePdfLiteralString(tok.value, fontCMap, globalCMap);
    return "";
  };
  for (const tok of tokens) {
    if (tok.kind !== "op") {
      operands.push(tok);
      continue;
    }
    const op = tok.value;
    if (op === "BT") {
      inText = true;
      lastY = null;
      operands.length = 0;
      continue;
    }
    if (op === "ET") {
      if (inText) appendNewline();
      inText = false;
      operands.length = 0;
      continue;
    }
    if (op === "Tf") {
      const fontTok = operands.length >= 2 ? operands[operands.length - 2] : void 0;
      if (fontTok?.kind === "name") {
        currentFont = fontTok.value;
      }
      operands.length = 0;
      continue;
    }
    if (!inText) {
      operands.length = 0;
      continue;
    }
    if (op === "Td" || op === "TD") {
      const tyTok = operands[operands.length - 1];
      if (tyTok?.kind === "number" && Math.abs(tyTok.value) > 0.5) {
        appendNewline();
      }
      operands.length = 0;
      continue;
    }
    if (op === "Tm") {
      const yTok = operands[operands.length - 1];
      if (yTok?.kind === "number") {
        if (lastY !== null && Math.abs(yTok.value - lastY) > 1.5) {
          appendNewline();
        }
        lastY = yTok.value;
      }
      operands.length = 0;
      continue;
    }
    if (op === "T*") {
      appendNewline();
      operands.length = 0;
      continue;
    }
    if (op === "Tj") {
      const strTok = operands[operands.length - 1];
      if (strTok) appendText(decodeStringToken(strTok));
      operands.length = 0;
      continue;
    }
    if (op === "'" || op === '"') {
      appendNewline();
      const strTok = operands[operands.length - 1];
      if (strTok) appendText(decodeStringToken(strTok));
      operands.length = 0;
      continue;
    }
    if (op === "TJ") {
      const arrTok = operands[operands.length - 1];
      if (arrTok?.kind === "array") {
        for (const item of arrTok.items) {
          if (item.kind === "hex" || item.kind === "literal") {
            appendText(decodeStringToken(item));
          } else if (item.kind === "number" && item.value < -180) {
            if (out.length > 0 && !/\s$/.test(out)) out += " ";
          }
        }
      }
      operands.length = 0;
      continue;
    }
    operands.length = 0;
  }
  return cleanExtractedPageText(out);
}
function cleanExtractedPageText(raw) {
  return raw.replace(/[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]/g, "").replace(/[ \t]+\n/g, "\n").replace(/\n[ \t]+/g, "\n").replace(/[ \t]{2,}/g, " ").replace(/\n{3,}/g, "\n\n").normalize("NFC").trim();
}
function inflateFlateSafely(raw, maxBytes) {
  const candidates = [raw];
  let trimmedEnd = raw.length;
  while (trimmedEnd > 0 && (raw[trimmedEnd - 1] === 10 || raw[trimmedEnd - 1] === 13)) {
    trimmedEnd -= 1;
  }
  if (trimmedEnd !== raw.length) {
    candidates.push(raw.subarray(0, trimmedEnd));
  }
  let lastErr = null;
  for (const cand of candidates) {
    try {
      return zlib.inflateSync(cand, { maxOutputLength: maxBytes });
    } catch (err) {
      if (isInflateLimitError(err)) {
        throw new Error(`PDF \uC555\uCD95 \uD574\uC81C \uD06C\uAE30\uAC00 \uC548\uC804 \uD55C\uB3C4(${Math.round(MAX_PDF_INFLATE_BYTES / (1024 * 1024))}MB)\uB97C \uCD08\uACFC\uD588\uC2B5\uB2C8\uB2E4.`);
      }
      lastErr = err;
    }
    try {
      return zlib.inflateRawSync(cand, { maxOutputLength: maxBytes });
    } catch (err) {
      if (isInflateLimitError(err)) {
        throw new Error(`PDF \uC555\uCD95 \uD574\uC81C \uD06C\uAE30\uAC00 \uC548\uC804 \uD55C\uB3C4(${Math.round(MAX_PDF_INFLATE_BYTES / (1024 * 1024))}MB)\uB97C \uCD08\uACFC\uD588\uC2B5\uB2C8\uB2E4.`);
      }
      lastErr = err;
    }
  }
  throw lastErr instanceof Error ? lastErr : new Error("FlateDecode \uC2A4\uD2B8\uB9BC \uD574\uC81C\uC5D0 \uC2E4\uD328\uD588\uC2B5\uB2C8\uB2E4.");
}
function isInflateLimitError(err) {
  if (!err || typeof err !== "object") return false;
  const e = err;
  return e.code === "ERR_BUFFER_TOO_LARGE" || typeof e.message === "string" && /maxOutputLength|cannot create a buffer larger/i.test(e.message);
}
function extractOuterDict(text) {
  const start = text.indexOf("<<");
  if (start < 0) return "";
  let depth = 0;
  for (let i = start; i < text.length - 1; i++) {
    if (text[i] === "<" && text[i + 1] === "<") {
      depth += 1;
      i += 1;
    } else if (text[i] === ">" && text[i + 1] === ">") {
      depth -= 1;
      i += 1;
      if (depth === 0) return text.slice(start, i + 1);
    }
  }
  return text.slice(start);
}
function parsePdfObjects(pdfBuffer) {
  const latin1 = pdfBuffer.toString("latin1");
  const objects = /* @__PURE__ */ new Map();
  const ordered = [];
  let remainingBudget = MAX_PDF_INFLATE_BYTES;
  const objHeaderRe = /(?:^|[\r\n\s])(\d+)\s+\d+\s+obj\b/g;
  let match;
  while ((match = objHeaderRe.exec(latin1)) !== null) {
    const objId = Number(match[1]);
    const bodyStart = match.index + match[0].length;
    const endObjIdx = latin1.indexOf("endobj", bodyStart);
    if (endObjIdx < 0) break;
    const body = latin1.slice(bodyStart, endObjIdx);
    const streamKwIdx = body.indexOf("stream");
    let dict = "";
    let streamRaw;
    let streamDecoded;
    let isFlate = false;
    if (streamKwIdx >= 0) {
      const beforeStream = body.slice(0, streamKwIdx);
      dict = extractOuterDict(beforeStream);
      let dataOffsetInBody = streamKwIdx + "stream".length;
      if (body[dataOffsetInBody] === "\r" && body[dataOffsetInBody + 1] === "\n") {
        dataOffsetInBody += 2;
      } else if (body[dataOffsetInBody] === "\n" || body[dataOffsetInBody] === "\r") {
        dataOffsetInBody += 1;
      }
      const endStreamIdx = body.lastIndexOf("endstream");
      if (endStreamIdx > dataOffsetInBody) {
        let absStart = bodyStart + dataOffsetInBody;
        let absEnd = bodyStart + endStreamIdx;
        if (absEnd > absStart && pdfBuffer[absEnd - 1] === 10) absEnd -= 1;
        if (absEnd > absStart && pdfBuffer[absEnd - 1] === 13) absEnd -= 1;
        streamRaw = pdfBuffer.subarray(absStart, absEnd);
        const isImage = /\/Subtype\s*\/Image\b/i.test(dict);
        const isFontStream = /\/Length1\b|\/Subtype\s*\/(?:Type1C|CIDFontType0C|OpenType)\b/i.test(dict);
        const isMetadata = /\/Type\s*\/Metadata\b/i.test(dict);
        isFlate = /\/FlateDecode\b|\/Fl\b/.test(dict);
        if (!isImage && !isFontStream && !isMetadata) {
          if (isFlate) {
            if (remainingBudget <= 0) {
              throw new Error(
                `PDF \uC555\uCD95 \uD574\uC81C \uCD1D \uD06C\uAE30\uAC00 \uC548\uC804 \uD55C\uB3C4(${Math.round(MAX_PDF_INFLATE_BYTES / (1024 * 1024))}MB)\uB97C \uCD08\uACFC\uD588\uC2B5\uB2C8\uB2E4.`
              );
            }
            try {
              const inflated = inflateFlateSafely(streamRaw, remainingBudget);
              remainingBudget -= inflated.length;
              streamDecoded = inflated;
            } catch (err) {
              if (err instanceof Error && err.message.includes("\uC548\uC804 \uD55C\uB3C4")) {
                throw err;
              }
              streamDecoded = void 0;
            }
          } else {
            streamDecoded = streamRaw;
          }
        }
      }
    } else {
      dict = extractOuterDict(body);
    }
    const obj = { id: objId, dict, body, streamRaw, streamDecoded, isFlate };
    objects.set(objId, obj);
    ordered.push(obj);
    objHeaderRe.lastIndex = endObjIdx + "endobj".length;
  }
  return { objects, ordered };
}
function extractTextFromPdfBuffer(pdfBuffer) {
  if (!pdfBuffer || pdfBuffer.length < 8) {
    return {
      ok: false,
      pages: [],
      text: "",
      pageCount: 0,
      scannedOrEmpty: true,
      warning: "\uC720\uD6A8\uD558\uC9C0 \uC54A\uAC70\uB098 \uBE44\uC5B4 \uC788\uB294 PDF \uD30C\uC77C\uC785\uB2C8\uB2E4."
    };
  }
  const { objects, ordered } = parsePdfObjects(pdfBuffer);
  const cmapByObjId = /* @__PURE__ */ new Map();
  const cmapStreamIds = /* @__PURE__ */ new Set();
  for (const obj of ordered) {
    if (!obj.streamDecoded) continue;
    const asLatin1 = obj.streamDecoded.toString("latin1");
    if (asLatin1.includes("begincmap") || asLatin1.includes("beginbfchar") || asLatin1.includes("beginbfrange")) {
      const parsed = parseToUnicodeCMap(asLatin1);
      if (parsed.lengthsDesc.length > 0) {
        cmapByObjId.set(obj.id, parsed);
        cmapStreamIds.add(obj.id);
      }
    }
  }
  const globalCMap = mergeCMaps([...cmapByObjId.values()]);
  const fontObjToCMap = /* @__PURE__ */ new Map();
  for (const obj of ordered) {
    const m = obj.dict.match(/\/ToUnicode\s+(\d+)\s+\d+\s+R/);
    if (m) {
      const cmap = cmapByObjId.get(Number(m[1]));
      if (cmap) fontObjToCMap.set(obj.id, cmap);
    }
  }
  const fontCMapByName = /* @__PURE__ */ new Map();
  for (const obj of ordered) {
    const fontRefRe = /\/([A-Za-z0-9_+-]+)\s+(\d+)\s+\d+\s+R/g;
    let fm;
    while ((fm = fontRefRe.exec(obj.dict)) !== null) {
      const cmap = fontObjToCMap.get(Number(fm[2]));
      if (cmap) fontCMapByName.set(fm[1], cmap);
    }
  }
  const pageTexts = [];
  const usedContentStreamIds = /* @__PURE__ */ new Set();
  for (const obj of ordered) {
    if (!/\/Type\s*\/Page\b/.test(obj.dict) || /\/Type\s*\/Pages\b/.test(obj.dict)) continue;
    const contentIds = [];
    const single = obj.dict.match(/\/Contents\s+(\d+)\s+\d+\s+R/);
    if (single) {
      contentIds.push(Number(single[1]));
    } else {
      const arr = obj.dict.match(/\/Contents\s*\[([\s\S]*?)\]/);
      if (arr) {
        for (const ref of arr[1].matchAll(/(\d+)\s+\d+\s+R/g)) {
          contentIds.push(Number(ref[1]));
        }
      }
    }
    if (contentIds.length === 0) continue;
    const parts = [];
    for (const cid of contentIds) {
      usedContentStreamIds.add(cid);
      const streamObj = objects.get(cid);
      if (!streamObj?.streamDecoded || cmapStreamIds.has(cid)) continue;
      const extracted = extractTextFromContentStream(
        streamObj.streamDecoded.toString("latin1"),
        fontCMapByName,
        globalCMap
      );
      if (extracted) parts.push(extracted);
    }
    pageTexts.push(parts.join("\n").trim());
  }
  if (pageTexts.length === 0 || pageTexts.every((p) => p.length === 0)) {
    pageTexts.length = 0;
    for (const obj of ordered) {
      if (!obj.streamDecoded || cmapStreamIds.has(obj.id)) continue;
      const streamText = obj.streamDecoded.toString("latin1");
      if (!streamText.includes("BT")) continue;
      const extracted = extractTextFromContentStream(streamText, fontCMapByName, globalCMap);
      if (extracted) pageTexts.push(extracted);
    }
  }
  const nonEmptyPages = pageTexts.filter((p) => p.trim().length > 0);
  const fullText = nonEmptyPages.join("\n\n").normalize("NFC").trim();
  const meaningfulLen = fullText.replace(/\s+/g, "").length;
  if (meaningfulLen < 4) {
    return {
      ok: false,
      pages: [],
      text: "",
      pageCount: pageTexts.length,
      scannedOrEmpty: true,
      warning: "\uD14D\uC2A4\uD2B8 \uB808\uC774\uC5B4\uAC00 \uC5C6\uB294 \uC2A4\uCE94 \uC774\uBBF8\uC9C0 PDF\uC774\uAC70\uB098 \uD14D\uC2A4\uD2B8\uB97C \uCD94\uCD9C\uD560 \uC218 \uC5C6\uB294 \uD615\uC2DD\uC785\uB2C8\uB2E4. \uD14D\uC2A4\uD2B8\uAC00 \uD3EC\uD568\uB41C PDF, TXT \uB610\uB294 MD \uD30C\uC77C\uC744 \uC0AC\uC6A9\uD574 \uC8FC\uC138\uC694."
    };
  }
  return {
    ok: true,
    pages: pageTexts.length > 0 ? pageTexts : [fullText],
    text: fullText,
    pageCount: pageTexts.length > 0 ? pageTexts.length : 1
  };
}
function normalizeHeaderFooterSignature(line2) {
  return line2.normalize("NFC").trim().replace(/\d+/g, "#").replace(/\s+/g, " ").toLowerCase();
}
function removeRepeatedHeadersAndFooters(pages) {
  if (pages.length < 3) {
    return { pages: pages.map((p) => p.normalize("NFC").trim()), removedCount: 0 };
  }
  const pageLines = pages.map(
    (p) => p.normalize("NFC").split(/\r?\n/).map((l) => l.trim()).filter((l) => l.length > 0)
  );
  const nonEmptyPageCount = pageLines.filter((lines) => lines.length > 0).length;
  if (nonEmptyPageCount < 3) {
    return { pages: pages.map((p) => p.normalize("NFC").trim()), removedCount: 0 };
  }
  const topCounts = /* @__PURE__ */ new Map();
  const bottomCounts = /* @__PURE__ */ new Map();
  for (const lines of pageLines) {
    if (lines.length === 0) continue;
    const top = lines[0];
    if (top.length <= 120) {
      const sig = normalizeHeaderFooterSignature(top);
      topCounts.set(sig, (topCounts.get(sig) ?? 0) + 1);
    }
    if (lines.length >= 2) {
      const bottom = lines[lines.length - 1];
      if (bottom.length <= 120) {
        const sig = normalizeHeaderFooterSignature(bottom);
        bottomCounts.set(sig, (bottomCounts.get(sig) ?? 0) + 1);
      }
    }
  }
  const threshold = Math.ceil(nonEmptyPageCount * 0.6);
  const repeatedTop = /* @__PURE__ */ new Set();
  for (const [sig, count] of topCounts) {
    if (count >= threshold) repeatedTop.add(sig);
  }
  const repeatedBottom = /* @__PURE__ */ new Set();
  for (const [sig, count] of bottomCounts) {
    if (count >= threshold) repeatedBottom.add(sig);
  }
  let removedCount = 0;
  const cleanedPages = pageLines.map((lines) => {
    const next = [...lines];
    if (next.length > 1 && next[0].length <= 120 && repeatedTop.has(normalizeHeaderFooterSignature(next[0]))) {
      next.shift();
      removedCount += 1;
    }
    if (next.length > 1 && next[next.length - 1].length <= 120 && repeatedBottom.has(normalizeHeaderFooterSignature(next[next.length - 1]))) {
      next.pop();
      removedCount += 1;
    }
    return next.join("\n").trim();
  });
  return { pages: cleanedPages, removedCount };
}
function splitKoreanSentences(text) {
  const clean = text.normalize("NFC").trim();
  if (!clean) return [];
  const rawParts = clean.split(/(?<=[.!?。！？])\s+|\n+/).map((s) => s.trim()).filter(Boolean);
  return rawParts.length > 0 ? rawParts : [clean];
}
function takeOverlapTail(text, overlapChars) {
  if (overlapChars <= 0 || text.length <= overlapChars) return text;
  const slice = text.slice(text.length - overlapChars);
  const spaceIdx = slice.indexOf(" ");
  if (spaceIdx > 0 && spaceIdx < Math.floor(overlapChars * 0.45)) {
    return slice.slice(spaceIdx + 1).trim();
  }
  return slice.trim();
}
function splitOverlongSegment(text, maxChars, overlapChars) {
  const out = [];
  let cursor = 0;
  while (cursor < text.length) {
    let end = Math.min(text.length, cursor + maxChars);
    if (end < text.length) {
      const windowStr = text.slice(cursor, end);
      const lastBoundary = Math.max(
        windowStr.lastIndexOf(". "),
        windowStr.lastIndexOf("! "),
        windowStr.lastIndexOf("? "),
        windowStr.lastIndexOf("\uB2E4."),
        windowStr.lastIndexOf("\uC694."),
        windowStr.lastIndexOf(" ")
      );
      if (lastBoundary > Math.floor(maxChars * 0.55)) {
        end = cursor + lastBoundary + 1;
      }
    }
    const piece = text.slice(cursor, end).trim();
    if (piece) out.push(piece);
    if (end >= text.length) break;
    const nextCursor = Math.max(cursor + 1, end - overlapChars);
    cursor = nextCursor;
  }
  return out;
}
function chunkKoreanDocument(input, opts) {
  const chunkChars = Math.max(
    120,
    Math.min(2e3, Math.round(opts?.chunkChars ?? DEFAULT_CHUNK_CHARS))
  );
  const overlapChars = Math.max(
    0,
    Math.min(Math.floor(chunkChars / 2), Math.round(opts?.overlapChars ?? DEFAULT_OVERLAP_CHARS))
  );
  const rawPages = Array.isArray(input.pages) && input.pages.length > 0 ? input.pages : input.text ? [input.text] : [];
  let currentTitle = (input.defaultTitle || "").normalize("NFC").trim();
  const segments = [];
  for (let pIdx = 0; pIdx < rawPages.length; pIdx++) {
    const pageNum = pIdx + 1;
    const pageText = rawPages[pIdx].normalize("NFC");
    const lines = pageText.split(/\r?\n/);
    let paragraphBuf = [];
    const flushParagraph = (isHeadingStart = false) => {
      const joined = paragraphBuf.join("\n").trim();
      paragraphBuf = [];
      if (!joined) return;
      for (const sent of splitKoreanSentences(joined)) {
        segments.push({ title: currentTitle, text: sent, page: pageNum, isHeadingStart });
        isHeadingStart = false;
      }
    };
    for (const rawLine of lines) {
      const line2 = rawLine.trim();
      const headingMatch = line2.match(/^(#{1,3})\s+(.+)$/);
      if (headingMatch) {
        flushParagraph();
        currentTitle = headingMatch[2].trim();
        segments.push({
          title: currentTitle,
          text: `${headingMatch[1]} ${currentTitle}`,
          page: pageNum,
          isHeadingStart: true
        });
        continue;
      }
      if (!line2) {
        flushParagraph();
        continue;
      }
      paragraphBuf.push(line2);
    }
    flushParagraph();
  }
  if (segments.length === 0) return [];
  const chunks = [];
  let bufText = "";
  let bufTitle = segments[0].title;
  let bufPageStart = segments[0].page;
  let bufPageEnd = segments[0].page;
  const pushChunk = () => {
    const content = bufText.normalize("NFC").trim();
    if (!content) return;
    chunks.push({
      index: chunks.length,
      title: bufTitle,
      content,
      pageStart: bufPageStart,
      pageEnd: bufPageEnd,
      charCount: content.length
    });
  };
  for (const seg of segments) {
    if (seg.isHeadingStart && bufText.length >= Math.floor(chunkChars * 0.45)) {
      pushChunk();
      bufText = seg.text;
      bufTitle = seg.title;
      bufPageStart = seg.page;
      bufPageEnd = seg.page;
      continue;
    }
    if (seg.text.length > chunkChars) {
      if (bufText.trim()) {
        pushChunk();
        bufText = "";
      }
      const pieces = splitOverlongSegment(seg.text, chunkChars, overlapChars);
      for (const piece of pieces) {
        chunks.push({
          index: chunks.length,
          title: seg.title,
          content: piece.normalize("NFC"),
          pageStart: seg.page,
          pageEnd: seg.page,
          charCount: piece.normalize("NFC").length
        });
      }
      bufTitle = seg.title;
      bufPageStart = seg.page;
      bufPageEnd = seg.page;
      continue;
    }
    const candidate = bufText ? `${bufText}
${seg.text}` : seg.text;
    if (candidate.length <= chunkChars) {
      if (!bufText) {
        bufTitle = seg.title;
        bufPageStart = seg.page;
      }
      bufText = candidate;
      bufPageEnd = seg.page;
    } else {
      const prevContent = bufText;
      pushChunk();
      const overlap = takeOverlapTail(prevContent, overlapChars);
      bufTitle = seg.title || bufTitle;
      bufPageStart = seg.page;
      bufPageEnd = seg.page;
      bufText = overlap && overlap.length + seg.text.length + 1 <= chunkChars ? `${overlap}
${seg.text}` : seg.text;
    }
  }
  if (bufText.trim()) {
    pushChunk();
  }
  return chunks;
}
function detectDocumentFormat(fileName, mimeType) {
  const lowerName = (fileName || "").toLowerCase();
  const lowerMime = (mimeType || "").toLowerCase();
  if (lowerName.endsWith(".pdf") || lowerMime.includes("pdf")) return "pdf";
  if (lowerName.endsWith(".md") || lowerName.endsWith(".markdown") || lowerMime.includes("markdown")) return "md";
  return "txt";
}
function parseKoreanDocument(input) {
  const fileName = (input.fileName || "document.txt").trim();
  const format = detectDocumentFormat(fileName, input.mimeType);
  const defaultTitle = fileName.replace(/\.(pdf|txt|md|markdown)$/i, "").normalize("NFC");
  let rawPages = [];
  if (format === "pdf") {
    if (!input.contentBase64) {
      return {
        ok: false,
        fileName,
        format,
        pageCount: 0,
        totalChars: 0,
        removedRepeatedLines: 0,
        scannedOrEmpty: true,
        warning: "PDF \uD30C\uC77C \uB370\uC774\uD130(contentBase64)\uAC00 \uBE44\uC5B4 \uC788\uC2B5\uB2C8\uB2E4.",
        chunks: []
      };
    }
    const cleanB64 = input.contentBase64.replace(/^data:[^;]+;base64,/i, "").trim();
    const buf = Buffer.from(cleanB64, "base64");
    const extracted = extractTextFromPdfBuffer(buf);
    if (!extracted.ok) {
      return {
        ok: false,
        fileName,
        format,
        pageCount: extracted.pageCount,
        totalChars: 0,
        removedRepeatedLines: 0,
        scannedOrEmpty: extracted.scannedOrEmpty,
        warning: extracted.warning,
        chunks: []
      };
    }
    rawPages = extracted.pages;
  } else {
    let text = "";
    if (typeof input.contentBase64 === "string" && input.contentBase64.trim()) {
      const cleanB64 = input.contentBase64.replace(/^data:[^;]+;base64,/i, "").trim();
      text = decodeKoreanTextBuffer(Buffer.from(cleanB64, "base64"));
    } else if (typeof input.text === "string") {
      text = normalizeDecodedText(input.text);
    }
    if (!text.trim()) {
      return {
        ok: false,
        fileName,
        format,
        pageCount: 0,
        totalChars: 0,
        removedRepeatedLines: 0,
        scannedOrEmpty: true,
        warning: "\uBB38\uC11C \uBCF8\uBB38\uC774 \uBE44\uC5B4 \uC788\uC2B5\uB2C8\uB2E4.",
        chunks: []
      };
    }
    rawPages = text.includes("\f") ? text.split("\f") : [text];
  }
  const { pages: cleanedPages, removedCount } = removeRepeatedHeadersAndFooters(rawPages);
  const chunks = chunkKoreanDocument(
    { pages: cleanedPages, defaultTitle },
    { chunkChars: input.chunkChars, overlapChars: input.overlapChars }
  );
  const totalChars = cleanedPages.reduce((sum, p) => sum + p.length, 0);
  return {
    ok: chunks.length > 0,
    fileName,
    format,
    pageCount: cleanedPages.length,
    totalChars,
    removedRepeatedLines: removedCount,
    chunks,
    ...chunks.length === 0 ? { scannedOrEmpty: true, warning: "\uCD94\uCD9C \uAC00\uB2A5\uD55C \uBB38\uC11C \uD14D\uC2A4\uD2B8\uAC00 \uC5C6\uC2B5\uB2C8\uB2E4." } : {}
  };
}

// src/mobileNodeClient.ts
import http2 from "node:http";
import https from "node:https";
function normalizeMobileNodeUrl(raw) {
  const trimmed = (raw || "").trim().replace(/\/+$/, "");
  if (!trimmed) return "";
  if (/^https?:\/\//i.test(trimmed)) return trimmed;
  return `http://${trimmed}`;
}
function assertConfigured(cfg) {
  const baseUrl = normalizeMobileNodeUrl(cfg?.baseUrl || "");
  if (!baseUrl) {
    throw new HttpError(400, "\uBAA8\uBC14\uC77C \uB178\uB4DC \uC8FC\uC18C\uAC00 \uC124\uC815\uB418\uC5B4 \uC788\uC9C0 \uC54A\uC2B5\uB2C8\uB2E4.");
  }
  try {
    const parsed = new URL(baseUrl);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      throw new Error("unsupported protocol");
    }
  } catch {
    throw new HttpError(400, "\uBAA8\uBC14\uC77C \uB178\uB4DC \uC8FC\uC18C \uD615\uC2DD\uC774 \uC62C\uBC14\uB974\uC9C0 \uC54A\uC2B5\uB2C8\uB2E4.");
  }
  return { baseUrl, token: (cfg?.token || "").trim() };
}
function rawRequest(baseUrl, token, method, reqPath, opts = {}) {
  return new Promise((resolve, reject) => {
    const fullUrl = new URL(reqPath, `${baseUrl}/`);
    const isHttps = fullUrl.protocol === "https:";
    const transport = isHttps ? https : http2;
    const payload = opts.body !== void 0 ? Buffer.from(typeof opts.body === "string" ? opts.body : JSON.stringify(opts.body), "utf8") : null;
    const headers = {};
    if (opts.requireAuth !== false && token) {
      headers.Authorization = `Bearer ${token}`;
    }
    if (payload) {
      headers["Content-Type"] = "application/json; charset=utf-8";
      headers["Content-Length"] = String(payload.length);
    }
    if (opts.signal?.aborted) {
      reject(new DOMException("Aborted", "AbortError"));
      return;
    }
    const req = transport.request(
      fullUrl,
      {
        method,
        headers,
        timeout: opts.timeoutMs ?? 6e4
      },
      (res) => {
        const chunks = [];
        res.on("data", (c) => chunks.push(c));
        res.on("end", () => {
          resolve({
            status: res.statusCode || 502,
            contentType: String(res.headers["content-type"] || "application/json; charset=utf-8"),
            buf: Buffer.concat(chunks)
          });
        });
        res.on("error", reject);
      }
    );
    const onAbort = () => req.destroy(new DOMException("Aborted", "AbortError"));
    req.on("timeout", () => {
      req.destroy(new HttpError(504, "\uBAA8\uBC14\uC77C \uB178\uB4DC \uC751\uB2F5 \uC2DC\uAC04\uC774 \uCD08\uACFC\uB418\uC5C8\uC2B5\uB2C8\uB2E4."));
    });
    req.on("error", (err) => {
      if (opts.signal) opts.signal.removeEventListener("abort", onAbort);
      if (err instanceof HttpError) {
        reject(err);
        return;
      }
      if (err instanceof DOMException && err.name === "AbortError") {
        reject(err);
        return;
      }
      reject(new HttpError(502, `\uBAA8\uBC14\uC77C \uB178\uB4DC\uC5D0 \uC5F0\uACB0\uD558\uC9C0 \uBABB\uD588\uC2B5\uB2C8\uB2E4: ${err.message}`));
    });
    req.on("close", () => {
      if (opts.signal) opts.signal.removeEventListener("abort", onAbort);
    });
    if (opts.signal) {
      opts.signal.addEventListener("abort", onAbort, { once: true });
    }
    if (payload) req.write(payload);
    req.end();
  });
}
function parseJsonOrThrow(status, buf, fallbackMsg) {
  const text = buf.toString("utf8");
  let parsed = null;
  try {
    const v = text ? JSON.parse(text) : null;
    if (v && typeof v === "object" && !Array.isArray(v)) parsed = v;
  } catch {
    parsed = null;
  }
  if (status < 200 || status >= 300) {
    const errObj = parsed?.error && typeof parsed.error === "object" ? parsed.error : null;
    const msg = typeof errObj?.message === "string" && errObj.message || typeof parsed?.message === "string" && parsed.message || (status === 401 ? "\uBAA8\uBC14\uC77C \uB178\uB4DC \uC778\uC99D\uC5D0 \uC2E4\uD328\uD588\uC2B5\uB2C8\uB2E4. Bearer \uD1A0\uD070\uC744 \uD655\uC778\uD574 \uC8FC\uC138\uC694." : `${fallbackMsg}: ${describeHttpStatusKo(status)}.`);
    const code = typeof errObj?.code === "string" ? errObj.code : void 0;
    throw new HttpError(status, msg, code);
  }
  return parsed ?? { ok: true };
}
async function pingMobileNode(cfg, opts = {}) {
  const baseUrl = normalizeMobileNodeUrl(cfg?.baseUrl || "");
  if (!baseUrl) {
    return {
      ok: false,
      reachable: false,
      latencyMs: 0,
      baseUrl: "",
      error: "\uBAA8\uBC14\uC77C \uB178\uB4DC \uC8FC\uC18C\uAC00 \uC124\uC815\uB418\uC5B4 \uC788\uC9C0 \uC54A\uC2B5\uB2C8\uB2E4."
    };
  }
  const t0 = Date.now();
  try {
    const res = await rawRequest(baseUrl, (cfg?.token || "").trim(), "GET", "/api/node/ping", {
      timeoutMs: opts.timeoutMs ?? 5e3,
      signal: opts.signal,
      requireAuth: false
    });
    const parsed = parseJsonOrThrow(res.status, res.buf, "\uBAA8\uBC14\uC77C \uB178\uB4DC \uC0C1\uD0DC \uC870\uD68C \uC2E4\uD328");
    const caps = parsed.capabilities && typeof parsed.capabilities === "object" ? parsed.capabilities : {};
    const runObj = parsed.running && typeof parsed.running === "object" ? parsed.running : {};
    return {
      ok: Boolean(parsed.ok ?? true),
      reachable: true,
      latencyMs: Date.now() - t0,
      baseUrl,
      deviceName: typeof parsed.deviceName === "string" ? parsed.deviceName : void 0,
      soc: typeof parsed.soc === "string" ? parsed.soc : void 0,
      port: typeof parsed.port === "number" ? parsed.port : void 0,
      tokenRequired: typeof parsed.tokenRequired === "boolean" ? parsed.tokenRequired : true,
      batteryPercent: typeof parsed.batteryPercent === "number" ? parsed.batteryPercent : void 0,
      thermalStatus: typeof parsed.thermalStatus === "number" ? parsed.thermalStatus : void 0,
      capabilities: {
        llm: Boolean(caps.llm),
        sd: Boolean(caps.sd),
        upscale: Boolean(caps.upscale),
        aiCore: Boolean(caps.aiCore)
      },
      running: {
        llm: Boolean(runObj.llm),
        sd: Boolean(runObj.sd)
      }
    };
  } catch (err) {
    return {
      ok: false,
      reachable: false,
      latencyMs: Date.now() - t0,
      baseUrl,
      error: err instanceof Error ? err.message : String(err)
    };
  }
}
async function fetchMobileNodeModels(cfg, opts = {}) {
  const { baseUrl, token } = assertConfigured(cfg);
  const res = await rawRequest(baseUrl, token, "GET", "/api/node/models", {
    timeoutMs: opts.timeoutMs ?? 12e3,
    signal: opts.signal
  });
  return parseJsonOrThrow(res.status, res.buf, "\uBAA8\uBC14\uC77C \uB178\uB4DC \uBAA8\uB378 \uBAA9\uB85D \uC870\uD68C \uC2E4\uD328");
}
async function generateMobileNodeAiCore(cfg, body, opts = {}) {
  const { baseUrl, token } = assertConfigured(cfg);
  const res = await rawRequest(baseUrl, token, "POST", "/api/node/aicore/generate", {
    body,
    timeoutMs: opts.timeoutMs ?? 12e4,
    signal: opts.signal
  });
  return parseJsonOrThrow(res.status, res.buf, "\uBAA8\uBC14\uC77C AI Core \uC694\uCCAD \uC2E4\uD328");
}
async function generateMobileNodeSd(cfg, body, opts = {}) {
  const { baseUrl, token } = assertConfigured(cfg);
  const res = await rawRequest(baseUrl, token, "POST", "/api/node/sd/generate", {
    body,
    timeoutMs: opts.timeoutMs ?? 3e5,
    signal: opts.signal
  });
  return parseJsonOrThrow(res.status, res.buf, "\uBAA8\uBC14\uC77C SD \uC0DD\uC131 \uC2E4\uD328");
}
async function upscaleMobileNodeSd(cfg, body, opts = {}) {
  const { baseUrl, token } = assertConfigured(cfg);
  const res = await rawRequest(baseUrl, token, "POST", "/api/node/sd/upscale", {
    body,
    timeoutMs: opts.timeoutMs ?? 3e5,
    signal: opts.signal
  });
  return parseJsonOrThrow(res.status, res.buf, "\uBAA8\uBC14\uC77C \uC5C5\uC2A4\uCF00\uC77C \uC2E4\uD328");
}
async function cancelMobileNode(cfg) {
  const { baseUrl, token } = assertConfigured(cfg);
  const res = await rawRequest(baseUrl, token, "POST", "/api/node/cancel", {
    body: {},
    timeoutMs: 8e3
  });
  return parseJsonOrThrow(res.status, res.buf, "\uBAA8\uBC14\uC77C \uC791\uC5C5 \uCDE8\uC18C \uC2E4\uD328");
}
async function proxyMobileNodeLlmChat(cfg, body, res, signal) {
  const { baseUrl, token } = assertConfigured(cfg);
  const stream = body.stream === true;
  const fullUrl = new URL("/api/node/llm/chat", `${baseUrl}/`);
  const transport = fullUrl.protocol === "https:" ? https : http2;
  const payload = Buffer.from(JSON.stringify(body), "utf8");
  await new Promise((resolve, reject) => {
    const headers = {
      "Content-Type": "application/json; charset=utf-8",
      "Content-Length": String(payload.length)
    };
    if (token) headers.Authorization = `Bearer ${token}`;
    const upReq = transport.request(
      fullUrl,
      { method: "POST", headers, timeout: 3e5 },
      (upRes) => {
        const status = upRes.statusCode || 502;
        const ok = status >= 200 && status < 300;
        if (!ok || !stream) {
          const chunks = [];
          upRes.on("data", (c) => chunks.push(c));
          upRes.on("end", () => {
            const buf = Buffer.concat(chunks);
            if (!res.headersSent) {
              res.writeHead(status, {
                "Content-Type": String(upRes.headers["content-type"] || "application/json; charset=utf-8"),
                "Content-Length": buf.length,
                "Cache-Control": "no-store"
              });
            }
            if (!res.writableEnded) res.end(buf);
            resolve();
          });
          upRes.on("error", reject);
          return;
        }
        if (!res.headersSent) {
          res.writeHead(200, {
            "Content-Type": "text/event-stream; charset=utf-8",
            "Cache-Control": "no-cache, no-transform",
            Connection: "keep-alive"
          });
        }
        upRes.on("data", (c) => {
          if (!res.writableEnded) res.write(c);
        });
        upRes.on("end", () => {
          if (!res.writableEnded) res.end();
          resolve();
        });
        upRes.on("error", reject);
      }
    );
    const onAbort = () => {
      upReq.destroy(new DOMException("Aborted", "AbortError"));
      void cancelMobileNode(cfg).catch(() => void 0);
    };
    upReq.on("timeout", () => upReq.destroy(new HttpError(504, "\uBAA8\uBC14\uC77C LLM \uC751\uB2F5 \uC2DC\uAC04\uC774 \uCD08\uACFC\uB418\uC5C8\uC2B5\uB2C8\uB2E4.")));
    upReq.on("error", (err) => {
      if (signal) signal.removeEventListener("abort", onAbort);
      if (err instanceof DOMException && err.name === "AbortError") {
        reject(err);
        return;
      }
      reject(err instanceof HttpError ? err : new HttpError(502, `\uBAA8\uBC14\uC77C LLM \uC5F0\uACB0 \uC2E4\uD328: ${err.message}`));
    });
    upReq.on("close", () => {
      if (signal) signal.removeEventListener("abort", onAbort);
    });
    if (signal) {
      if (signal.aborted) {
        onAbort();
        return;
      }
      signal.addEventListener("abort", onAbort, { once: true });
    }
    upReq.write(payload);
    upReq.end();
  });
}

// src/risuRuntime.ts
import { createHash as createHash7 } from "node:crypto";
import {
  createWriteStream as createWriteStream8,
  existsSync as existsSync18,
  mkdirSync as mkdirSync13,
  readdirSync as readdirSync8,
  readFileSync as readFileSync8,
  renameSync as renameSync10,
  rmSync as rmSync11,
  statSync as statSync14,
  writeFileSync as writeFileSync9
} from "node:fs";
import path18 from "node:path";
import { inflateRawSync } from "node:zlib";
var DEFAULT_RISU_MANIFEST_URL = "https://github.com/Yun9409/rona-mod-risu-bridge/releases/download/risu-latest/risu-version.json";
var TRUSTED_RISU_HOSTS = /* @__PURE__ */ new Set([
  "github.com",
  "objects.githubusercontent.com",
  "release-assets.githubusercontent.com",
  "raw.githubusercontent.com",
  "codeload.github.com"
]);
var RISU_META_FILENAME = "kora-risu-meta.json";
var MAX_RISU_ZIP_BYTES = 256 * 1024 * 1024;
var MAX_RISU_EXTRACTED_BYTES = 512 * 1024 * 1024;
var risuInstallInFlight = false;
var risuProgress = {
  active: false,
  stage: "",
  percent: 0,
  downloadedBytes: 0,
  totalBytes: 0,
  message: "",
  component: "risu"
};
function resetProgress() {
  risuProgress = {
    active: false,
    stage: "",
    percent: 0,
    downloadedBytes: 0,
    totalBytes: 0,
    message: "",
    component: "risu"
  };
}
function updateProgress(patch) {
  risuProgress = { ...risuProgress, ...patch, component: "risu" };
}
function getRisuInstallProgress() {
  return { ...risuProgress };
}
function resolveRisuMiniAppsRoot(baseRoot) {
  const root = baseRoot ? path18.resolve(baseRoot) : appRoot();
  return path18.join(root, "miniapps");
}
function resolveRisuInstallDir(baseRoot) {
  return path18.join(resolveRisuMiniAppsRoot(baseRoot), "risu");
}
function isTrustedRisuDownloadUrl(rawUrl, allowLoopback = false) {
  const trimmed = (rawUrl || "").trim();
  if (!trimmed) return false;
  let parsed;
  try {
    parsed = new URL(trimmed);
  } catch {
    return false;
  }
  const host = parsed.hostname.toLowerCase();
  if (allowLoopback && (host === "127.0.0.1" || host === "localhost" || host === "::1")) {
    return parsed.protocol === "http:" || parsed.protocol === "https:";
  }
  if (parsed.protocol !== "https:") return false;
  if (TRUSTED_RISU_HOSTS.has(host)) return true;
  if (host.endsWith(".githubusercontent.com")) return true;
  return false;
}
function normalizeOptionalSha256(raw) {
  const s = typeof raw === "string" ? raw.trim().toLowerCase() : "";
  if (!s) return "";
  if (/^[a-f0-9]{64}$/.test(s)) return s;
  throw new Error("\uC720\uD6A8\uD558\uC9C0 \uC54A\uC740 SHA-256 \uD574\uC2DC \uD615\uC2DD\uC785\uB2C8\uB2E4.");
}
function computeDirSizeBytes(dirPath) {
  if (!existsSync18(dirPath)) return 0;
  let total = 0;
  const stack = [dirPath];
  while (stack.length > 0) {
    const cur = stack.pop();
    let entries;
    try {
      entries = readdirSync8(cur, { withFileTypes: true });
    } catch {
      continue;
    }
    for (const ent of entries) {
      const full = path18.join(cur, ent.name);
      if (ent.isDirectory()) {
        stack.push(full);
      } else if (ent.isFile()) {
        try {
          total += statSync14(full).size;
        } catch {
        }
      }
    }
  }
  return total;
}
function getRisuInstallStatus(opts) {
  const installDir = resolveRisuInstallDir(opts?.baseRoot);
  const indexPath = path18.join(installDir, "index.html");
  const installed = existsSync18(indexPath) && statSync14(indexPath).isFile();
  let sha = "";
  let shortSha = "";
  let commitDate = "";
  let commitMessage = "";
  let builtAt = "";
  let installedAt = "";
  if (installed) {
    const metaCandidates = [
      path18.join(installDir, RISU_META_FILENAME),
      path18.join(installDir, "risu-version.json")
    ];
    for (const metaPath of metaCandidates) {
      if (!existsSync18(metaPath)) continue;
      try {
        const parsed = JSON.parse(readFileSync8(metaPath, "utf8"));
        sha = typeof parsed.sha === "string" ? parsed.sha.trim() : sha;
        shortSha = typeof parsed.shortSha === "string" && parsed.shortSha.trim() ? parsed.shortSha.trim() : sha ? sha.slice(0, 7) : shortSha;
        commitDate = typeof parsed.commitDate === "string" ? parsed.commitDate : commitDate;
        commitMessage = typeof parsed.commitMessage === "string" ? parsed.commitMessage : commitMessage;
        builtAt = typeof parsed.builtAt === "string" ? parsed.builtAt : builtAt;
        installedAt = typeof parsed.installedAt === "string" ? parsed.installedAt : installedAt;
        if (sha || builtAt) break;
      } catch {
      }
    }
  }
  return {
    installed,
    hasOtaOverride: installed,
    installDir,
    sha,
    shortSha: shortSha || (sha ? sha.slice(0, 7) : ""),
    commitDate,
    commitMessage,
    builtAt,
    installedAt,
    sizeBytes: installed ? computeDirSizeBytes(installDir) : 0
  };
}
function extractRisuZipSafely(zipBuf, outDir) {
  let eocdPos = -1;
  const minPos = Math.max(0, zipBuf.length - 65557);
  for (let i = zipBuf.length - 22; i >= minPos; i -= 1) {
    if (zipBuf.readUInt32LE(i) === 101010256) {
      eocdPos = i;
      break;
    }
  }
  if (eocdPos < 0) {
    throw new Error("\uC720\uD6A8\uD55C RisuAI ZIP \uC544\uCE74\uC774\uBE0C(EOCD)\uAC00 \uC544\uB2D9\uB2C8\uB2E4.");
  }
  const totalEntries = zipBuf.readUInt16LE(eocdPos + 10);
  let pos = zipBuf.readUInt32LE(eocdPos + 16);
  const baseOut = path18.resolve(outDir);
  mkdirSync13(baseOut, { recursive: true });
  let fileCount = 0;
  let extractedBytes = 0;
  for (let idx = 0; idx < totalEntries; idx += 1) {
    if (pos + 46 > zipBuf.length || zipBuf.readUInt32LE(pos) !== 33639248) {
      throw new Error("ZIP \uC911\uC559 \uB514\uB809\uD130\uB9AC \uC2DC\uADF8\uB2C8\uCC98\uAC00 \uC190\uC0C1\uB418\uC5C8\uC2B5\uB2C8\uB2E4.");
    }
    const method = zipBuf.readUInt16LE(pos + 10);
    const compSize = zipBuf.readUInt32LE(pos + 20);
    const uncompSize = zipBuf.readUInt32LE(pos + 24);
    const nameLen = zipBuf.readUInt16LE(pos + 28);
    const extraLen = zipBuf.readUInt16LE(pos + 30);
    const commentLen = zipBuf.readUInt16LE(pos + 32);
    const externalAttrs = zipBuf.readUInt32LE(pos + 38);
    const localHeaderOffset = zipBuf.readUInt32LE(pos + 42);
    const rawName = zipBuf.subarray(pos + 46, pos + 46 + nameLen).toString("utf8").replace(/\\/g, "/");
    pos += 46 + nameLen + extraLen + commentLen;
    const unixMode = externalAttrs >>> 16 & 61440;
    if (unixMode === 40960) continue;
    if (!rawName || rawName.endsWith("/")) continue;
    if (rawName.includes("\0") || rawName.startsWith("/") || /^[A-Za-z]:/.test(rawName)) {
      throw new Error(`\uC548\uC804\uD558\uC9C0 \uC54A\uC740 ZIP \uACBD\uB85C\uAC00 \uAC10\uC9C0\uB418\uC5C8\uC2B5\uB2C8\uB2E4: ${rawName}`);
    }
    const segments = rawName.split("/");
    if (segments.some((seg) => seg === "..")) {
      throw new Error(`\uACBD\uB85C \uC774\uD0C8 ZIP \uD56D\uBAA9\uC774 \uAC10\uC9C0\uB418\uC5C8\uC2B5\uB2C8\uB2E4: ${rawName}`);
    }
    const target = path18.resolve(baseOut, rawName);
    if (target !== baseOut && !target.startsWith(baseOut + path18.sep)) {
      throw new Error(`\uCD9C\uB825 \uB514\uB809\uD130\uB9AC \uC678\uBD80 \uACBD\uB85C\uAC00 \uCC28\uB2E8\uB418\uC5C8\uC2B5\uB2C8\uB2E4: ${rawName}`);
    }
    if (localHeaderOffset + 30 > zipBuf.length || zipBuf.readUInt32LE(localHeaderOffset) !== 67324752) {
      throw new Error(`ZIP \uB85C\uCEEC \uD5E4\uB354\uAC00 \uC190\uC0C1\uB418\uC5C8\uC2B5\uB2C8\uB2E4: ${rawName}`);
    }
    const lNameLen = zipBuf.readUInt16LE(localHeaderOffset + 26);
    const lExtraLen = zipBuf.readUInt16LE(localHeaderOffset + 28);
    const dataStart = localHeaderOffset + 30 + lNameLen + lExtraLen;
    if (dataStart + compSize > zipBuf.length) {
      throw new Error(`ZIP \uD56D\uBAA9 \uB370\uC774\uD130\uAC00 \uC798\uB824 \uC788\uC2B5\uB2C8\uB2E4: ${rawName}`);
    }
    const compSlice = zipBuf.subarray(dataStart, dataStart + compSize);
    let data;
    if (method === 0) {
      data = compSlice;
    } else if (method === 8) {
      const remaining = MAX_RISU_EXTRACTED_BYTES - extractedBytes;
      if (uncompSize > remaining) {
        throw new Error("\uC555\uCD95 \uD574\uC81C \uC6A9\uB7C9 \uD55C\uB3C4\uB97C \uCD08\uACFC\uD588\uC2B5\uB2C8\uB2E4.");
      }
      data = inflateRawSync(compSlice, { maxOutputLength: Math.max(1024, remaining) });
    } else {
      throw new Error(`\uC9C0\uC6D0\uD558\uC9C0 \uC54A\uB294 ZIP \uC555\uCD95 \uBC29\uC2DD(${method}): ${rawName}`);
    }
    extractedBytes += data.length;
    if (extractedBytes > MAX_RISU_EXTRACTED_BYTES) {
      throw new Error("\uC555\uCD95 \uD574\uC81C \uCD1D \uC6A9\uB7C9 \uD55C\uB3C4\uB97C \uCD08\uACFC\uD588\uC2B5\uB2C8\uB2E4.");
    }
    mkdirSync13(path18.dirname(target), { recursive: true });
    writeFileSync9(target, data);
    fileCount += 1;
  }
  return { fileCount, extractedBytes };
}
async function fetchWithTrustedRedirects(url, allowLoopback, timeoutMs = 3e4) {
  let currentUrl = url;
  for (let hops = 0; hops < 8; hops += 1) {
    if (!isTrustedRisuDownloadUrl(currentUrl, allowLoopback)) {
      throw new Error(`\uC2E0\uB8B0\uD560 \uC218 \uC5C6\uB294 RisuAI \uB2E4\uC6B4\uB85C\uB4DC \uC8FC\uC18C\uC785\uB2C8\uB2E4: ${currentUrl}`);
    }
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), timeoutMs);
    let res;
    try {
      res = await fetch(currentUrl, {
        method: "GET",
        redirect: "manual",
        signal: ctrl.signal,
        headers: {
          "User-Agent": "RONA-Desktop/1.0",
          Accept: "*/*"
        }
      });
    } finally {
      clearTimeout(timer);
    }
    if (res.status >= 300 && res.status < 400) {
      const loc = res.headers.get("location");
      if (!loc) throw new Error(`\uB9AC\uB2E4\uC774\uB809\uD2B8 \uB300\uC0C1\uC774 \uC5C6\uC2B5\uB2C8\uB2E4 (${res.status}).`);
      currentUrl = new URL(loc, currentUrl).toString();
      continue;
    }
    if (!res.ok) {
      throw new Error(`\uB2E4\uC6B4\uB85C\uB4DC \uC2E4\uD328 (${res.status} ${res.statusText})`);
    }
    return res;
  }
  throw new Error("\uB2E4\uC6B4\uB85C\uB4DC \uB9AC\uB2E4\uC774\uB809\uD2B8 \uD69F\uC218 \uD55C\uB3C4\uB97C \uCD08\uACFC\uD588\uC2B5\uB2C8\uB2E4.");
}
async function downloadBundleToFile(bundleUrl, destFile, allowLoopback) {
  const res = await fetchWithTrustedRedirects(bundleUrl, allowLoopback, 12e4);
  const contentLength = Number(res.headers.get("content-length") || "0");
  const expectedTotal = Number.isFinite(contentLength) && contentLength > 0 ? contentLength : 0;
  if (expectedTotal > MAX_RISU_ZIP_BYTES) {
    throw new Error("RisuAI \uBC88\uB4E4 \uD06C\uAE30\uAC00 \uD5C8\uC6A9 \uD55C\uB3C4\uB97C \uCD08\uACFC\uD588\uC2B5\uB2C8\uB2E4.");
  }
  mkdirSync13(path18.dirname(destFile), { recursive: true });
  const hash = createHash7("sha256");
  const ws = createWriteStream8(destFile);
  let wsErr = null;
  ws.on("error", (err) => {
    wsErr = err;
  });
  let downloaded = 0;
  try {
    if (!res.body) {
      const buf = Buffer.from(await res.arrayBuffer());
      if (buf.length > MAX_RISU_ZIP_BYTES) {
        throw new Error("RisuAI \uBC88\uB4E4 \uD06C\uAE30\uAC00 \uD5C8\uC6A9 \uD55C\uB3C4\uB97C \uCD08\uACFC\uD588\uC2B5\uB2C8\uB2E4.");
      }
      hash.update(buf);
      ws.write(buf);
      downloaded = buf.length;
    } else {
      const reader = res.body.getReader();
      while (true) {
        if (wsErr) throw wsErr;
        const { done, value } = await reader.read();
        if (done) break;
        if (!value || value.byteLength === 0) continue;
        downloaded += value.byteLength;
        if (downloaded > MAX_RISU_ZIP_BYTES) {
          await reader.cancel();
          throw new Error("RisuAI \uBC88\uB4E4 \uD06C\uAE30\uAC00 \uD5C8\uC6A9 \uD55C\uB3C4\uB97C \uCD08\uACFC\uD588\uC2B5\uB2C8\uB2E4.");
        }
        const chunk = Buffer.from(value.buffer, value.byteOffset, value.byteLength);
        hash.update(chunk);
        if (!ws.write(chunk)) {
          await new Promise((resolve, reject) => {
            const onDrain = () => {
              ws.off("error", onErr);
              resolve();
            };
            const onErr = (err) => {
              ws.off("drain", onDrain);
              reject(err);
            };
            ws.once("drain", onDrain);
            ws.once("error", onErr);
          });
        }
        const pct = expectedTotal > 0 ? Math.min(84, Math.max(5, Math.round(5 + downloaded / expectedTotal * 79))) : Math.min(80, Math.max(10, Math.round(10 + downloaded / (58 * 1024 * 1024) * 70)));
        const mbDone = (downloaded / (1024 * 1024)).toFixed(1);
        const mbTotal = expectedTotal > 0 ? ` / ${(expectedTotal / (1024 * 1024)).toFixed(1)} MB` : " MB";
        updateProgress({
          stage: "downloading",
          percent: pct,
          downloadedBytes: downloaded,
          totalBytes: expectedTotal,
          message: `RisuAI \uB2E4\uC6B4\uB85C\uB4DC \uC911 (${mbDone}${mbTotal})...`
        });
      }
    }
    await new Promise((resolve, reject) => {
      ws.on("finish", resolve);
      ws.on("error", reject);
      ws.end();
    });
  } catch (err) {
    ws.destroy();
    rmSync11(destFile, { force: true });
    throw err;
  }
  return { sha256: hash.digest("hex"), totalBytes: downloaded };
}
async function installRisuFromManifest(opts = {}) {
  const manifestUrl = (opts.manifestUrl || DEFAULT_RISU_MANIFEST_URL).trim();
  const allowLoopback = Boolean(opts.allowLoopback);
  const log = opts.logger ?? (() => {
  });
  if (!isTrustedRisuDownloadUrl(manifestUrl, allowLoopback)) {
    throw new Error("\uBCF4\uC548\uC0C1 \uC2E0\uB8B0\uB41C HTTPS RisuAI \uC124\uCE58 \uC8FC\uC18C\uB9CC \uC9C0\uC6D0\uD569\uB2C8\uB2E4.");
  }
  if (risuInstallInFlight) {
    throw new Error("\uC774\uBBF8 RisuAI \uC124\uCE58\uAC00 \uC9C4\uD589 \uC911\uC785\uB2C8\uB2E4.");
  }
  risuInstallInFlight = true;
  const miniAppsRoot = resolveRisuMiniAppsRoot(opts.baseRoot);
  const targetDir = resolveRisuInstallDir(opts.baseRoot);
  const stagingDir = path18.join(miniAppsRoot, "risu_staging");
  const backupDir = path18.join(miniAppsRoot, "risu_prev");
  const tempZipPath = path18.join(miniAppsRoot, `risu_download_${Date.now()}.zip`);
  updateProgress({
    active: true,
    stage: "manifest",
    percent: 2,
    downloadedBytes: 0,
    totalBytes: 0,
    message: "RisuAI \uCD5C\uC2E0 \uBC84\uC804 \uC815\uBCF4\uB97C \uD655\uC778\uD558\uB294 \uC911..."
  });
  try {
    mkdirSync13(miniAppsRoot, { recursive: true });
    const manifestRes = await fetchWithTrustedRedirects(manifestUrl, allowLoopback, 2e4);
    const manifest = await manifestRes.json();
    const remoteSha = (manifest.sha || "").trim();
    const shortSha = (manifest.shortSha || (remoteSha ? remoteSha.slice(0, 7) : "")).trim();
    const commitDate = (manifest.commitDate || "").trim();
    const commitMessage = (manifest.commitMessage || "").trim();
    const builtAt = (manifest.builtAt || "").trim();
    const expectedSha256 = normalizeOptionalSha256(manifest.sha256);
    let bundleUrl = (manifest.bundleUrl || "").trim();
    if (!bundleUrl) {
      const slashIdx = manifestUrl.lastIndexOf("/");
      if (slashIdx > 0) {
        bundleUrl = `${manifestUrl.slice(0, slashIdx + 1)}risu-bundle.zip`;
      }
    }
    if (!isTrustedRisuDownloadUrl(bundleUrl, allowLoopback)) {
      throw new Error("\uC2E0\uB8B0\uB41C RisuAI \uBC88\uB4E4 \uB2E4\uC6B4\uB85C\uB4DC \uC8FC\uC18C\uAC00 \uC544\uB2D9\uB2C8\uB2E4.");
    }
    const existing = getRisuInstallStatus({ baseRoot: opts.baseRoot });
    const currentSha = (opts.currentSha || existing.sha || "").trim();
    const currentBuiltAt = (opts.currentBuiltAt || existing.builtAt || "").trim();
    const sameSha = Boolean(remoteSha && currentSha && remoteSha.toLowerCase() === currentSha.toLowerCase());
    const sameBuild = !builtAt || !currentBuiltAt || builtAt === currentBuiltAt;
    if (!opts.force && existing.installed && sameSha && sameBuild) {
      return {
        ok: true,
        updated: false,
        upToDate: true,
        sha: remoteSha,
        shortSha,
        commitDate,
        commitMessage,
        builtAt,
        installDir: targetDir,
        message: "\uC774\uBBF8 \uCD5C\uC2E0 \uBC84\uC804\uC758 RisuAI\uAC00 \uC124\uCE58\uB418\uC5B4 \uC788\uC2B5\uB2C8\uB2E4."
      };
    }
    log(`[RisuAI] PC \uB85C\uCEEC \uC124\uCE58 \uC2DC\uC791: ${bundleUrl}`);
    const dl = await downloadBundleToFile(bundleUrl, tempZipPath, allowLoopback);
    updateProgress({
      stage: "verifying",
      percent: 88,
      downloadedBytes: dl.totalBytes,
      totalBytes: dl.totalBytes,
      message: "\uB2E4\uC6B4\uB85C\uB4DC \uBB34\uACB0\uC131 \uAC80\uC99D \uC911..."
    });
    if (expectedSha256 && dl.sha256.toLowerCase() !== expectedSha256) {
      throw new Error("RisuAI \uBC88\uB4E4\uC758 SHA-256 \uBB34\uACB0\uC131 \uAC80\uC99D\uC5D0 \uC2E4\uD328\uD588\uC2B5\uB2C8\uB2E4.");
    }
    updateProgress({
      stage: "extracting",
      percent: 93,
      message: "RisuAI \uBC88\uB4E4 \uC555\uCD95 \uD574\uC81C \uC911..."
    });
    rmSync11(stagingDir, { recursive: true, force: true });
    mkdirSync13(stagingDir, { recursive: true });
    const zipBuf = readFileSync8(tempZipPath);
    extractRisuZipSafely(zipBuf, stagingDir);
    const stagedIndex = path18.join(stagingDir, "index.html");
    if (!existsSync18(stagedIndex) || !statSync14(stagedIndex).isFile()) {
      throw new Error("\uB2E4\uC6B4\uB85C\uB4DC\uD55C RisuAI \uBC88\uB4E4\uC5D0 index.html\uC774 \uC5C6\uC2B5\uB2C8\uB2E4.");
    }
    const metaToSave = {
      sha: remoteSha,
      shortSha,
      commitDate,
      commitMessage,
      builtAt,
      bundleUrl,
      installedAt: (/* @__PURE__ */ new Date()).toISOString()
    };
    writeFileSync9(path18.join(stagingDir, RISU_META_FILENAME), JSON.stringify(metaToSave, null, 2), "utf8");
    rmSync11(backupDir, { recursive: true, force: true });
    if (existsSync18(targetDir)) {
      try {
        renameSync10(targetDir, backupDir);
      } catch {
        rmSync11(targetDir, { recursive: true, force: true });
      }
    }
    try {
      renameSync10(stagingDir, targetDir);
    } catch (swapErr) {
      if (existsSync18(backupDir) && !existsSync18(targetDir)) {
        try {
          renameSync10(backupDir, targetDir);
        } catch {
        }
      }
      throw swapErr;
    }
    rmSync11(backupDir, { recursive: true, force: true });
    updateProgress({
      stage: "done",
      percent: 100,
      message: "RisuAI \uC124\uCE58\uAC00 \uC644\uB8CC\uB418\uC5C8\uC2B5\uB2C8\uB2E4."
    });
    log(`[RisuAI] PC \uB85C\uCEEC \uC124\uCE58 \uC644\uB8CC: ${targetDir} (${shortSha || "latest"})`);
    return {
      ok: true,
      updated: true,
      upToDate: false,
      sha: remoteSha,
      shortSha,
      commitDate,
      commitMessage,
      builtAt,
      installDir: targetDir,
      message: shortSha ? `RisuAI (${shortSha}) \uC124\uCE58\uB97C \uC644\uB8CC\uD588\uC2B5\uB2C8\uB2E4.` : "RisuAI \uC124\uCE58\uB97C \uC644\uB8CC\uD588\uC2B5\uB2C8\uB2E4."
    };
  } catch (err) {
    rmSync11(stagingDir, { recursive: true, force: true });
    throw err;
  } finally {
    rmSync11(tempZipPath, { force: true });
    risuInstallInFlight = false;
    resetProgress();
  }
}
function uninstallRisuBundle(opts) {
  if (risuInstallInFlight) {
    throw new Error("RisuAI \uC124\uCE58\uAC00 \uC9C4\uD589 \uC911\uC774\uC5B4\uC11C \uC81C\uAC70\uD560 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4.");
  }
  const miniAppsRoot = resolveRisuMiniAppsRoot(opts?.baseRoot);
  const targetDir = resolveRisuInstallDir(opts?.baseRoot);
  const existed = existsSync18(targetDir);
  rmSync11(targetDir, { recursive: true, force: true });
  rmSync11(path18.join(miniAppsRoot, "risu_staging"), { recursive: true, force: true });
  rmSync11(path18.join(miniAppsRoot, "risu_prev"), { recursive: true, force: true });
  opts?.logger?.(`[RisuAI] PC \uC2E4\uD589 \uBC88\uB4E4 \uC81C\uAC70 \uC644\uB8CC (\uC138\uC774\uBE0C \uB370\uC774\uD130 \uBCF4\uC874): ${targetDir}`);
  return {
    ok: true,
    removed: existed,
    preservedSaveData: true,
    installDir: targetDir
  };
}

// src/externalHttpProxy.ts
import net2 from "node:net";
var ALLOWED_EXTERNAL_PROXY_DOMAINS = [
  "huggingface.co",
  "hf.co",
  "civitai.com",
  "github.com",
  "githubusercontent.com",
  "openrouter.ai",
  "openai.com",
  "googleapis.com",
  "anthropic.com",
  "novelai.net",
  "elevenlabs.io"
];
function isPrivateIpv4(ip) {
  const parts = ip.split(".").map((p) => Number(p));
  if (parts.length !== 4 || parts.some((n) => !Number.isInteger(n) || n < 0 || n > 255)) return true;
  if (parts[0] === 127 || parts[0] === 10 || parts[0] === 0) return true;
  if (parts[0] === 100 && parts[1] >= 64 && parts[1] <= 127) return true;
  if (parts[0] === 169 && parts[1] === 254) return true;
  if (parts[0] === 192 && parts[1] === 168) return true;
  if (parts[0] === 172 && parts[1] >= 16 && parts[1] <= 31) return true;
  return false;
}
function isPrivateOrBlockedIp(hostname) {
  const clean = hostname.replace(/^\[|\]$/g, "").toLowerCase();
  if (!clean || clean === "localhost" || clean === "::1" || clean === "::" || clean.endsWith(".local") || clean.endsWith(".internal")) {
    return true;
  }
  const ipVer = net2.isIP(clean);
  if (ipVer === 4) {
    return isPrivateIpv4(clean);
  }
  if (ipVer === 6) {
    if (clean === "::1" || clean === "::" || /^0+:0+:0+:0+:0+:0+:0+:[01]$/.test(clean) || clean.startsWith("fc") || clean.startsWith("fd") || /^fe[89ab][0-9a-f]?:/i.test(clean)) {
      return true;
    }
    const v4MappedDotted = clean.match(/^::ffff:(\d+\.\d+\.\d+\.\d+)$/i);
    if (v4MappedDotted) {
      return isPrivateIpv4(v4MappedDotted[1]);
    }
    const v4MappedHex = clean.match(/^::ffff:([0-9a-f]{1,4}):([0-9a-f]{1,4})$/i);
    if (v4MappedHex) {
      const hi = parseInt(v4MappedHex[1], 16);
      const lo = parseInt(v4MappedHex[2], 16);
      const ipv4 = `${hi >> 8 & 255}.${hi & 255}.${lo >> 8 & 255}.${lo & 255}`;
      return isPrivateIpv4(ipv4);
    }
  }
  return false;
}
function isAllowedExternalProxyUrl(rawUrl) {
  let parsed;
  try {
    parsed = new URL(String(rawUrl || "").trim());
  } catch {
    return { ok: false, reason: "\uC62C\uBC14\uB978 URL \uD615\uC2DD\uC774 \uC544\uB2D9\uB2C8\uB2E4." };
  }
  if (parsed.protocol !== "https:") {
    return { ok: false, reason: "\uC678\uBD80 \uBAA8\uB378 \uD5C8\uBE0C \uD504\uB85D\uC2DC\uB294 HTTPS \uC8FC\uC18C\uB9CC \uD5C8\uC6A9\uD569\uB2C8\uB2E4." };
  }
  const host = parsed.hostname.toLowerCase();
  if (!host || isPrivateOrBlockedIp(host)) {
    return { ok: false, reason: "\uB85C\uCEEC \uB610\uB294 \uC0AC\uC124 \uB124\uD2B8\uC6CC\uD06C \uC8FC\uC18C\uB294 \uD504\uB85D\uC2DC\uD560 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4." };
  }
  const allowed = ALLOWED_EXTERNAL_PROXY_DOMAINS.some(
    (domain) => host === domain || host.endsWith(`.${domain}`)
  );
  if (!allowed) {
    return {
      ok: false,
      reason: `\uD5C8\uC6A9\uB418\uC9C0 \uC54A\uC740 \uC678\uBD80 \uB3C4\uBA54\uC778\uC785\uB2C8\uB2E4: ${host}`
    };
  }
  return { ok: true, parsed };
}
function sanitizeOutgoingHeaders(rawHeaders) {
  const out = {};
  if (!rawHeaders || typeof rawHeaders !== "object") return out;
  for (const [k, v] of Object.entries(rawHeaders)) {
    if (typeof v !== "string") continue;
    const low = k.toLowerCase().trim();
    if (!low || low === "host" || low === "origin" || low === "connection" || low === "content-length" || low === "transfer-encoding") {
      continue;
    }
    out[k.trim()] = v;
  }
  return out;
}
var MAX_PROXY_RESPONSE_BYTES = 24 * 1024 * 1024;
var SENSITIVE_REDIRECT_HEADERS = /* @__PURE__ */ new Set([
  "authorization",
  "proxy-authorization",
  "x-api-key",
  "xi-api-key",
  "x-goog-api-key",
  "cookie"
]);
async function readResponseWithByteLimit(response, maxBytes) {
  const declaredLen = Number(response.headers.get("content-length") || "0");
  if (Number.isFinite(declaredLen) && declaredLen > maxBytes) {
    try {
      await response.body?.cancel();
    } catch {
    }
    return { ok: false };
  }
  if (!response.body) {
    const rawBuf = Buffer.from(await response.arrayBuffer());
    if (rawBuf.byteLength > maxBytes) return { ok: false };
    return { ok: true, buf: rawBuf };
  }
  const reader = response.body.getReader();
  const chunks = [];
  let total = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (!value || value.byteLength === 0) continue;
      total += value.byteLength;
      if (total > maxBytes) {
        try {
          await reader.cancel();
        } catch {
        }
        return { ok: false };
      }
      chunks.push(Buffer.from(value.buffer, value.byteOffset, value.byteLength));
    }
    return { ok: true, buf: Buffer.concat(chunks, total) };
  } finally {
    try {
      reader.releaseLock();
    } catch {
    }
  }
}
async function executeExternalHttpFetch(req, fetchImpl = fetch) {
  const check = isAllowedExternalProxyUrl(req.url);
  if (!check.ok || !check.parsed) {
    return {
      ok: false,
      status: 403,
      statusText: "Forbidden",
      contentType: "application/json",
      headers: {},
      isBinary: false,
      error: check.reason || "\uD5C8\uC6A9\uB418\uC9C0 \uC54A\uC740 \uC694\uCCAD \uC8FC\uC18C\uC785\uB2C8\uB2E4."
    };
  }
  const method = req.method === "POST" ? "POST" : req.method === "HEAD" ? "HEAD" : "GET";
  const headers = sanitizeOutgoingHeaders(req.headers);
  if (!Object.keys(headers).some((k) => k.toLowerCase() === "user-agent")) {
    headers["User-Agent"] = "RONA-Desktop/1.0";
  }
  const timeoutMs = typeof req.timeoutMs === "number" && Number.isFinite(req.timeoutMs) && req.timeoutMs > 0 ? Math.min(req.timeoutMs, 18e4) : 3e4;
  try {
    let currentUrl = check.parsed.toString();
    let response = null;
    for (let hop = 0; hop <= 5; hop += 1) {
      const hopCheck = isAllowedExternalProxyUrl(currentUrl);
      if (!hopCheck.ok || !hopCheck.parsed) {
        return {
          ok: false,
          status: 403,
          statusText: "Forbidden",
          contentType: "application/json",
          headers: {},
          isBinary: false,
          error: "\uB9AC\uB2E4\uC774\uB809\uD2B8 \uB300\uC0C1\uC774 \uC548\uC804\uD558\uC9C0 \uC54A\uC544 \uC694\uCCAD\uC744 \uC911\uB2E8\uD588\uC2B5\uB2C8\uB2E4."
        };
      }
      const hopParsed = hopCheck.parsed;
      const hopHeaders = hop > 0 && hopParsed.origin.toLowerCase() !== check.parsed.origin.toLowerCase() ? Object.fromEntries(
        Object.entries(headers).filter(([k]) => !SENSITIVE_REDIRECT_HEADERS.has(k.toLowerCase()))
      ) : headers;
      response = await fetchImpl(currentUrl, {
        method,
        headers: hopHeaders,
        body: method === "POST" ? req.body : void 0,
        redirect: "manual",
        signal: AbortSignal.timeout(timeoutMs)
      });
      if (response.status >= 300 && response.status < 400) {
        const loc = response.headers.get("location");
        try {
          await response.body?.cancel();
        } catch {
        }
        if (!loc) break;
        currentUrl = new URL(loc, currentUrl).toString();
        continue;
      }
      break;
    }
    if (!response) {
      return {
        ok: false,
        status: 502,
        statusText: "Bad Gateway",
        contentType: "application/json",
        headers: {},
        isBinary: false,
        error: "\uC678\uBD80 \uC11C\uBC84 \uC751\uB2F5\uC744 \uBC1B\uC9C0 \uBABB\uD588\uC2B5\uB2C8\uB2E4."
      };
    }
    const resHeaders = {};
    response.headers.forEach((v, k) => {
      resHeaders[k.toLowerCase()] = v;
    });
    const contentType = resHeaders["content-type"] || "";
    const isBinary = Boolean(req.expectBinary) || contentType.includes("zip") || contentType.includes("octet-stream") || contentType.startsWith("image/");
    if (method === "HEAD") {
      return {
        ok: response.ok,
        status: response.status,
        statusText: response.statusText || "",
        contentType,
        headers: resHeaders,
        isBinary: false,
        text: ""
      };
    }
    const readResult = await readResponseWithByteLimit(response, MAX_PROXY_RESPONSE_BYTES);
    if (!readResult.ok) {
      return {
        ok: false,
        status: 413,
        statusText: "Payload Too Large",
        contentType: "application/json",
        headers: resHeaders,
        isBinary: false,
        error: "\uC678\uBD80 \uC751\uB2F5 \uD06C\uAE30\uAC00 \uD5C8\uC6A9 \uD55C\uB3C4\uB97C \uCD08\uACFC\uD588\uC2B5\uB2C8\uB2E4."
      };
    }
    const rawBuf = readResult.buf;
    if (isBinary) {
      return {
        ok: response.ok,
        status: response.status,
        statusText: response.statusText || "",
        contentType: contentType || "application/octet-stream",
        headers: resHeaders,
        base64: rawBuf.toString("base64"),
        isBinary: true
      };
    }
    return {
      ok: response.ok,
      status: response.status,
      statusText: response.statusText || "",
      contentType: contentType || "application/json",
      headers: resHeaders,
      text: rawBuf.toString("utf8"),
      isBinary: false
    };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return {
      ok: false,
      status: 502,
      statusText: "Bad Gateway",
      contentType: "application/json",
      headers: {},
      isBinary: false,
      error: msg
    };
  }
}
async function executeImageProxyRequest(body, fetchImpl = fetch) {
  const targetUrl = typeof body.targetUrl === "string" ? body.targetUrl.trim() : "";
  if (!targetUrl) {
    return { status: 400, json: { error: "\uC694\uCCAD \uB300\uC0C1 URL(targetUrl)\uC774 \uD544\uC694\uD569\uB2C8\uB2E4." } };
  }
  const method = body.method === "GET" ? "GET" : "POST";
  const headers = {
    Accept: body.expectBinary ? "*/*" : "application/json",
    ...method === "POST" ? { "Content-Type": "application/json" } : {},
    ...sanitizeOutgoingHeaders(body.extraHeaders)
  };
  const cleanToken = typeof body.token === "string" ? body.token.trim().replace(/^Bearer\s+/i, "").trim() : "";
  if (cleanToken) {
    headers.Authorization = `Bearer ${cleanToken}`;
  }
  if (targetUrl.toLowerCase().includes("openrouter.ai")) {
    headers["HTTP-Referer"] = "https://kora-studio.local";
    headers["X-Title"] = "Kora Studio";
  }
  const out = await executeExternalHttpFetch(
    {
      url: targetUrl,
      method,
      headers,
      body: method === "POST" && body.payload !== void 0 ? JSON.stringify(body.payload) : void 0,
      expectBinary: Boolean(body.expectBinary),
      timeoutMs: body.timeoutMs ?? 6e4
    },
    fetchImpl
  );
  if (out.error && out.status >= 400 && !out.text && !out.base64) {
    return { status: out.status, json: { error: out.error } };
  }
  if (!out.ok) {
    const preview = (out.text || out.error || out.statusText || "").slice(0, 260);
    return {
      status: out.status || 502,
      json: { error: `HTTP ${out.status}${preview ? `: ${preview}` : ""}` }
    };
  }
  if (out.isBinary && out.base64 !== void 0) {
    return {
      status: 200,
      json: {
        isBinary: true,
        contentType: out.contentType || "application/octet-stream",
        base64: out.base64
      }
    };
  }
  let parsedData = out.text ?? "";
  if (typeof out.text === "string" && out.text.trim()) {
    try {
      parsedData = JSON.parse(out.text);
    } catch {
      parsedData = out.text;
    }
  } else {
    parsedData = {};
  }
  return {
    status: 200,
    json: {
      isBinary: false,
      contentType: out.contentType || "application/json",
      data: parsedData,
      ...out.headers.link ? { linkHeader: out.headers.link } : {}
    }
  };
}

// src/webSearchTool.ts
import { lookup as nodeDnsLookup } from "node:dns/promises";
import net3 from "node:net";
var WebSearchToolError = class extends Error {
  status;
  code;
  constructor(status, message, code = "WEB_TOOL_ERROR") {
    super(message);
    this.name = "WebSearchToolError";
    this.status = status;
    this.code = code;
  }
};
var MAX_REDIRECT_HOPS = 4;
var MAX_READ_BYTES = 2 * 1024 * 1024;
var SEARCH_TIMEOUT_MS = 1e4;
var READ_TIMEOUT_MS = 12e3;
var DEFAULT_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";
var ALLOWED_READ_MIME_TYPES = /* @__PURE__ */ new Set([
  "text/html",
  "text/plain",
  "application/json",
  "application/xhtml+xml",
  "text/markdown"
]);
var REDIRECT_STATUS_CODES = /* @__PURE__ */ new Set([301, 302, 303, 307, 308]);
function isBlockedIpv4Tuple(a, b, c, d) {
  if (![a, b, c, d].every((n) => Number.isInteger(n) && n >= 0 && n <= 255)) return true;
  if (a === 0) return true;
  if (a === 10) return true;
  if (a === 100 && b >= 64 && b <= 127) return true;
  if (a === 127) return true;
  if (a === 169 && b === 254) return true;
  if (a === 172 && b >= 16 && b <= 31) return true;
  if (a === 192 && b === 0 && c === 0) return true;
  if (a === 192 && b === 0 && c === 2) return true;
  if (a === 192 && b === 168) return true;
  if (a === 198 && (b === 18 || b === 19)) return true;
  if (a === 198 && b === 51 && c === 100) return true;
  if (a === 203 && b === 0 && c === 113) return true;
  if (a >= 224) return true;
  return false;
}
function parseIpv6Groups(raw) {
  const clean = raw.replace(/^\[|\]$/g, "").split("%")[0].toLowerCase().trim();
  if (!clean) return null;
  let headStr = clean;
  let embeddedIpv4Groups = [];
  const lastColon = clean.lastIndexOf(":");
  if (lastColon !== -1 && clean.slice(lastColon + 1).includes(".")) {
    const v4Part = clean.slice(lastColon + 1);
    const octets = v4Part.split(".");
    if (octets.length !== 4) return null;
    const nums = octets.map((o) => /^\d+$/.test(o) ? Number(o) : -1);
    if (!nums.every((n) => n >= 0 && n <= 255)) return null;
    embeddedIpv4Groups = [nums[0] << 8 | nums[1], nums[2] << 8 | nums[3]];
    headStr = clean.slice(0, lastColon);
    if (headStr.endsWith(":")) {
      headStr = `${headStr}:`;
    }
  }
  const targetLen = 8 - embeddedIpv4Groups.length;
  const doubleColonParts = headStr.split("::");
  if (doubleColonParts.length > 2) return null;
  const parseSegment = (seg) => {
    if (!seg) return [];
    const parts = seg.split(":");
    const out = [];
    for (const p of parts) {
      if (!/^[0-9a-f]{1,4}$/.test(p)) return null;
      out.push(parseInt(p, 16));
    }
    return out;
  };
  let groups;
  if (doubleColonParts.length === 2) {
    const left = parseSegment(doubleColonParts[0]);
    const right = parseSegment(doubleColonParts[1]);
    if (!left || !right) return null;
    const missing = targetLen - (left.length + right.length);
    if (missing < 0) return null;
    groups = [...left, ...new Array(missing).fill(0), ...right, ...embeddedIpv4Groups];
  } else {
    const parts = parseSegment(headStr);
    if (!parts || parts.length !== targetLen) return null;
    groups = [...parts, ...embeddedIpv4Groups];
  }
  return groups.length === 8 ? groups : null;
}
function isBlockedIpAddress(rawIp) {
  const clean = rawIp.replace(/^\[|\]$/g, "").split("%")[0].toLowerCase().trim();
  const ver = net3.isIP(clean);
  if (ver === 4) {
    const [a, b, c, d] = clean.split(".").map((n) => Number(n));
    return isBlockedIpv4Tuple(a, b, c, d);
  }
  if (ver === 6) {
    const g = parseIpv6Groups(clean);
    if (!g) return true;
    const allZero = g.every((x) => x === 0);
    if (allZero) return true;
    const isLoopback = g[0] === 0 && g[1] === 0 && g[2] === 0 && g[3] === 0 && g[4] === 0 && g[5] === 0 && g[6] === 0 && g[7] === 1;
    if (isLoopback) return true;
    if ((g[0] & 65024) === 64512) return true;
    if ((g[0] & 65472) === 65152) return true;
    if ((g[0] & 65472) === 65216) return true;
    if ((g[0] & 65280) === 65280) return true;
    if (g[0] === 0 && g[1] === 0 && g[2] === 0 && g[3] === 0 && g[4] === 0 && g[5] === 65535) {
      const a = g[6] >> 8 & 255;
      const b = g[6] & 255;
      const c = g[7] >> 8 & 255;
      const d = g[7] & 255;
      return isBlockedIpv4Tuple(a, b, c, d);
    }
    if (g[0] === 0 && g[1] === 0 && g[2] === 0 && g[3] === 0 && g[4] === 0 && g[5] === 0) {
      const a = g[6] >> 8 & 255;
      const b = g[6] & 255;
      const c = g[7] >> 8 & 255;
      const d = g[7] & 255;
      return isBlockedIpv4Tuple(a, b, c, d);
    }
    if (g[0] === 100 && g[1] === 65435 && g[2] === 0 && g[3] === 0 && g[4] === 0 && g[5] === 0) {
      const a = g[6] >> 8 & 255;
      const b = g[6] & 255;
      const c = g[7] >> 8 & 255;
      const d = g[7] & 255;
      return isBlockedIpv4Tuple(a, b, c, d);
    }
    return false;
  }
  return false;
}
function isBlockedHostnameLiteral(hostname) {
  const clean = hostname.replace(/^\[|\]$/g, "").replace(/\.+$/, "").toLowerCase().trim();
  if (!clean) return true;
  if (clean === "localhost" || clean === "0.0.0.0" || clean.endsWith(".local") || clean.endsWith(".internal") || clean.endsWith(".localhost") || clean.endsWith(".lan")) {
    return true;
  }
  if (net3.isIP(clean) !== 0) {
    return isBlockedIpAddress(clean);
  }
  return false;
}
async function assertSafePublicHttpUrl(rawUrl, opts) {
  const trimmed = String(rawUrl || "").trim();
  if (!trimmed) {
    throw new WebSearchToolError(400, "\uC694\uCCAD URL\uC774 \uBE44\uC5B4 \uC788\uC2B5\uB2C8\uB2E4.", "INVALID_URL");
  }
  let parsed;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new WebSearchToolError(400, "\uC62C\uBC14\uB978 HTTP(S) URL \uD615\uC2DD\uC774 \uC544\uB2D9\uB2C8\uB2E4.", "INVALID_URL");
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new WebSearchToolError(400, "\uD5C8\uC6A9\uB418\uC9C0 \uC54A\uB294 \uD504\uB85C\uD1A0\uCF5C\uC785\uB2C8\uB2E4. http \uB610\uB294 https\uB9CC \uC0AC\uC6A9\uD560 \uC218 \uC788\uC2B5\uB2C8\uB2E4.", "SSRF_BLOCKED");
  }
  const cleanHost = parsed.hostname.replace(/^\[|\]$/g, "").replace(/\.+$/, "").toLowerCase().trim();
  if (isBlockedHostnameLiteral(cleanHost)) {
    throw new WebSearchToolError(400, `\uBCF4\uC548 \uC815\uCC45\uC5D0 \uB530\uB77C \uB0B4\uBD80 \uB610\uB294 \uC0AC\uC124 \uC8FC\uC18C(${cleanHost}) \uC811\uADFC\uC774 \uCC28\uB2E8\uB418\uC5C8\uC2B5\uB2C8\uB2E4.`, "SSRF_BLOCKED");
  }
  if (net3.isIP(cleanHost) === 0) {
    const lookupFn = opts?.lookup ?? ((host, options) => nodeDnsLookup(host, options));
    let records;
    try {
      records = await lookupFn(cleanHost, { all: true });
    } catch {
      throw new WebSearchToolError(400, `\uD638\uC2A4\uD2B8 DNS \uC870\uD68C\uC5D0 \uC2E4\uD328\uD588\uC2B5\uB2C8\uB2E4: ${cleanHost}`, "DNS_LOOKUP_FAILED");
    }
    if (!Array.isArray(records) || records.length === 0) {
      throw new WebSearchToolError(400, `\uD638\uC2A4\uD2B8 IP \uC8FC\uC18C\uB97C \uD655\uC778\uD560 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4: ${cleanHost}`, "DNS_LOOKUP_FAILED");
    }
    for (const rec of records) {
      if (!rec?.address || isBlockedIpAddress(rec.address)) {
        throw new WebSearchToolError(
          400,
          `\uBCF4\uC548 \uC815\uCC45\uC5D0 \uB530\uB77C \uB0B4\uBD80 \uB610\uB294 \uC0AC\uC124 \uB124\uD2B8\uC6CC\uD06C\uB85C \uD574\uC11D\uB418\uB294 \uC8FC\uC18C(${cleanHost}) \uC811\uADFC\uC774 \uCC28\uB2E8\uB418\uC5C8\uC2B5\uB2C8\uB2E4.`,
          "SSRF_BLOCKED"
        );
      }
    }
  }
  return parsed;
}
function createTimeoutController(timeoutMs, externalSignal) {
  const controller = new AbortController();
  const timer = setTimeout(() => {
    controller.abort(new WebSearchToolError(504, "\uC694\uCCAD \uC2DC\uAC04\uC774 \uCD08\uACFC\uB418\uC5C8\uC2B5\uB2C8\uB2E4.", "TIMEOUT"));
  }, timeoutMs);
  const onExternalAbort = () => {
    controller.abort(externalSignal?.reason ?? new DOMException("Aborted", "AbortError"));
  };
  if (externalSignal) {
    if (externalSignal.aborted) {
      onExternalAbort();
    } else {
      externalSignal.addEventListener("abort", onExternalAbort, { once: true });
    }
  }
  return {
    signal: controller.signal,
    cleanup: () => {
      clearTimeout(timer);
      if (externalSignal) externalSignal.removeEventListener("abort", onExternalAbort);
    }
  };
}
async function safePublicFetch(rawUrl, init, opts = {}) {
  const fetchImpl = opts.fetchImpl ?? fetch;
  const maxRedirects = opts.maxRedirects ?? MAX_REDIRECT_HOPS;
  let currentUrl = rawUrl;
  let method = (init.method || "GET").toUpperCase();
  let body = init.body;
  for (let hop = 0; hop <= maxRedirects; hop += 1) {
    const safeUrl = await assertSafePublicHttpUrl(currentUrl, { lookup: opts.lookup });
    const response = await fetchImpl(safeUrl.toString(), {
      method,
      headers: init.headers,
      body: method === "GET" || method === "HEAD" ? void 0 : body,
      redirect: "manual",
      signal: init.signal
    });
    if (REDIRECT_STATUS_CODES.has(response.status)) {
      const loc = response.headers.get("location");
      if (!loc) {
        return { response, finalUrl: safeUrl.toString() };
      }
      if (hop >= maxRedirects) {
        throw new WebSearchToolError(400, `\uB9AC\uB2E4\uC774\uB809\uD2B8 \uD69F\uC218\uAC00 \uCD5C\uB300 \uD55C\uB3C4(${maxRedirects}\uD68C)\uB97C \uCD08\uACFC\uD588\uC2B5\uB2C8\uB2E4.`, "TOO_MANY_REDIRECTS");
      }
      let nextUrl;
      try {
        nextUrl = new URL(loc, safeUrl).toString();
      } catch {
        throw new WebSearchToolError(400, "\uB9AC\uB2E4\uC774\uB809\uD2B8 \uB300\uC0C1 URL\uC774 \uC62C\uBC14\uB974\uC9C0 \uC54A\uC2B5\uB2C8\uB2E4.", "INVALID_REDIRECT");
      }
      if (response.status === 303 || (response.status === 301 || response.status === 302) && method === "POST") {
        method = "GET";
        body = void 0;
      }
      currentUrl = nextUrl;
      continue;
    }
    return { response, finalUrl: safeUrl.toString() };
  }
  throw new WebSearchToolError(400, `\uB9AC\uB2E4\uC774\uB809\uD2B8 \uD69F\uC218\uAC00 \uCD5C\uB300 \uD55C\uB3C4(${maxRedirects}\uD68C)\uB97C \uCD08\uACFC\uD588\uC2B5\uB2C8\uB2E4.`, "TOO_MANY_REDIRECTS");
}
function decodeHtmlEntities(input) {
  if (!input) return "";
  const named = {
    nbsp: " ",
    amp: "&",
    lt: "<",
    gt: ">",
    quot: '"',
    apos: "'",
    "#39": "'",
    mdash: "\u2014",
    ndash: "\u2013",
    hellip: "\u2026",
    middot: "\xB7",
    bull: "\u2022",
    copy: "\xA9",
    reg: "\xAE",
    trade: "\u2122",
    laquo: "\xAB",
    raquo: "\xBB",
    lsquo: "\u2018",
    rsquo: "\u2019",
    ldquo: "\u201C",
    rdquo: "\u201D"
  };
  return input.replace(/&(#x[0-9a-fA-F]+|#\d+|[a-zA-Z]+);/g, (full, entity) => {
    const low = entity.toLowerCase();
    if (low in named) return named[low];
    if (low.startsWith("#x")) {
      const cp = parseInt(low.slice(2), 16);
      if (Number.isFinite(cp) && cp > 0 && cp <= 1114111) {
        try {
          return String.fromCodePoint(cp);
        } catch {
          return full;
        }
      }
    } else if (low.startsWith("#")) {
      const cp = parseInt(low.slice(1), 10);
      if (Number.isFinite(cp) && cp > 0 && cp <= 1114111) {
        try {
          return String.fromCodePoint(cp);
        } catch {
          return full;
        }
      }
    }
    return full;
  });
}
function stripTagsAndNormalize(html) {
  return decodeHtmlEntities(html.replace(/<[^>]+>/g, " ")).replace(/\s+/g, " ").trim();
}
function unwrapDuckDuckGoResultUrl(rawHref) {
  const decodedHref = decodeHtmlEntities(String(rawHref || "").trim());
  if (!decodedHref) return null;
  if (/ad_provider=/i.test(decodedHref) || /(?:^|\/)y\.js(?:\?|$)/i.test(decodedHref)) {
    return null;
  }
  let candidate = decodedHref;
  if (candidate.startsWith("//")) {
    candidate = `https:${candidate}`;
  } else if (candidate.startsWith("/")) {
    candidate = `https://duckduckgo.com${candidate}`;
  }
  let parsed;
  try {
    parsed = new URL(candidate);
  } catch {
    return null;
  }
  const host = parsed.hostname.toLowerCase();
  if (host === "duckduckgo.com" || host.endsWith(".duckduckgo.com")) {
    if (parsed.pathname.includes("/y.js") || parsed.searchParams.has("ad_provider") || parsed.searchParams.has("ad_domain") || parsed.searchParams.has("ad_type")) {
      return null;
    }
    const uddg = parsed.searchParams.get("uddg");
    if (!uddg) return null;
    let target = uddg.trim();
    try {
      if (/^https?%3a/i.test(target)) {
        target = decodeURIComponent(target);
      } else {
        try {
          const reDecoded = decodeURIComponent(target);
          if (/^https?:\/\//i.test(reDecoded)) target = reDecoded;
        } catch {
        }
      }
    } catch {
    }
    try {
      parsed = new URL(target);
    } catch {
      return null;
    }
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return null;
  if (/ad_provider=/i.test(parsed.search) || parsed.hostname.toLowerCase().endsWith("duckduckgo.com")) {
    if (parsed.pathname.includes("/y.js") || parsed.pathname.startsWith("/l/")) return null;
  }
  if (isBlockedHostnameLiteral(parsed.hostname)) return null;
  return parsed.toString();
}
function parseDuckDuckGoHtmlResults(html, maxResults = 5, source = "duckduckgo") {
  const limit = Math.max(1, Math.min(8, Math.trunc(Number(maxResults) || 5)));
  const src = String(html || "");
  if (!src.trim()) return [];
  const results = [];
  const seenUrls = /* @__PURE__ */ new Set();
  const pushResult = (rawHref, rawTitle, rawSnippet, itemSource) => {
    if (results.length >= limit) return;
    const url = unwrapDuckDuckGoResultUrl(rawHref);
    if (!url || seenUrls.has(url)) return;
    const title = stripTagsAndNormalize(rawTitle);
    if (!title) return;
    const snippet = stripTagsAndNormalize(rawSnippet);
    seenUrls.add(url);
    results.push({ title, url, snippet, source: itemSource });
  };
  const anchorRegex = /<a\b([^>]*\bclass\s*=\s*["'][^"']*\bresult__a\b[^"']*["'][^>]*)>([\s\S]*?)<\/a>/gi;
  const anchorMatches = [];
  let match;
  while ((match = anchorRegex.exec(src)) !== null) {
    anchorMatches.push({
      index: match.index,
      attrs: match[1] || "",
      titleHtml: match[2] || "",
      endIndex: match.index + match[0].length
    });
  }
  for (let i = 0; i < anchorMatches.length && results.length < limit; i += 1) {
    const cur = anchorMatches[i];
    const prevClose = src.lastIndexOf("</div>", cur.index);
    const localStart = Math.max(prevClose >= 0 ? prevClose + 6 : 0, cur.index - 260);
    const prevChunk = src.slice(localStart, cur.index);
    if (/\bresult--ad\b|\bbadge--ad\b/i.test(prevChunk)) continue;
    const hrefMatch = cur.attrs.match(/\bhref\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))/i);
    const rawHref = hrefMatch ? hrefMatch[1] ?? hrefMatch[2] ?? hrefMatch[3] ?? "" : "";
    const nextBoundary = i + 1 < anchorMatches.length ? anchorMatches[i + 1].index : Math.min(src.length, cur.endIndex + 2500);
    const tail = src.slice(cur.endIndex, nextBoundary);
    if (/\bbadge--ad\b/i.test(tail.slice(0, 600))) continue;
    const snippetMatch = tail.match(
      /<(?:a|div|span)\b[^>]*\bclass\s*=\s*["'][^"']*\bresult__snippet\b[^"']*["'][^>]*>([\s\S]*?)<\/(?:a|div|span)>/i
    );
    pushResult(rawHref, cur.titleHtml, snippetMatch ? snippetMatch[1] : "", source);
  }
  if (results.length > 0) return results;
  const liteRegex = /<a\b([^>]*\bclass\s*=\s*["'][^"']*\bresult-link\b[^"']*["'][^>]*)>([\s\S]*?)<\/a>/gi;
  const liteMatches = [];
  while ((match = liteRegex.exec(src)) !== null) {
    liteMatches.push({
      index: match.index,
      attrs: match[1] || "",
      titleHtml: match[2] || "",
      endIndex: match.index + match[0].length
    });
  }
  for (let i = 0; i < liteMatches.length && results.length < limit; i += 1) {
    const cur = liteMatches[i];
    const prevChunk = src.slice(Math.max(0, cur.index - 200), cur.index);
    if (/\bresult-sponsored\b/i.test(prevChunk)) continue;
    const hrefMatch = cur.attrs.match(/\bhref\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))/i);
    const rawHref = hrefMatch ? hrefMatch[1] ?? hrefMatch[2] ?? hrefMatch[3] ?? "" : "";
    const nextBoundary = i + 1 < liteMatches.length ? liteMatches[i + 1].index : Math.min(src.length, cur.endIndex + 2e3);
    const tail = src.slice(cur.endIndex, nextBoundary);
    const snippetMatch = tail.match(
      /<td\b[^>]*\bclass\s*=\s*["'][^"']*\bresult-snippet\b[^"']*["'][^>]*>([\s\S]*?)<\/td>/i
    );
    pushResult(rawHref, cur.titleHtml, snippetMatch ? snippetMatch[1] : "", source === "duckduckgo" ? "duckduckgo-lite" : source);
  }
  return results;
}
function looksLikeCaptchaOrBlock(html) {
  const low = html.toLowerCase();
  return low.includes("anomaly-modal") || low.includes("bots use duckduckgo") || low.includes("challenge-form") || low.includes("please complete the following challenge");
}
async function readResponseTextWithLimit(response, maxBytes) {
  if (response.body && typeof response.body.getReader === "function") {
    const reader = response.body.getReader();
    const chunks = [];
    let total = 0;
    let byteLimitHit2 = false;
    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (!value || value.byteLength === 0) continue;
        if (total + value.byteLength > maxBytes) {
          const remain = maxBytes - total;
          if (remain > 0) chunks.push(value.subarray(0, remain));
          byteLimitHit2 = true;
          await reader.cancel().catch(() => {
          });
          break;
        }
        chunks.push(value);
        total += value.byteLength;
      }
    } finally {
      reader.releaseLock();
    }
    const merged = Buffer.concat(chunks.map((c) => Buffer.from(c.buffer, c.byteOffset, c.byteLength)));
    return { text: new TextDecoder("utf-8", { fatal: false }).decode(merged), byteLimitHit: byteLimitHit2 };
  }
  const rawBuf = Buffer.from(await response.arrayBuffer());
  const byteLimitHit = rawBuf.byteLength > maxBytes;
  const sliced = byteLimitHit ? rawBuf.subarray(0, maxBytes) : rawBuf;
  return { text: new TextDecoder("utf-8", { fatal: false }).decode(sliced), byteLimitHit };
}
async function queryWikipediaFallback(query, maxResults, signal, opts) {
  const langs = /[가-힣]/.test(query) ? ["ko", "en"] : ["en", "ko"];
  const settled = await Promise.allSettled(
    langs.map(async (lang) => {
      const apiUrl = `https://${lang}.wikipedia.org/w/api.php?action=query&list=search&format=json&utf8=1&srlimit=${maxResults}&srsearch=${encodeURIComponent(query)}`;
      const { response } = await safePublicFetch(
        apiUrl,
        {
          method: "GET",
          headers: {
            "User-Agent": "RONA-WebSearch/1.0 (+https://github.com/Yun9409)",
            Accept: "application/json"
          },
          signal
        },
        opts
      );
      if (!response.ok) return [];
      const { text } = await readResponseTextWithLimit(response, 512 * 1024);
      const json = JSON.parse(text);
      const items = Array.isArray(json?.query?.search) ? json.query.search : [];
      const mapped = [];
      for (const item of items) {
        const title = String(item?.title || "").trim();
        if (!title) continue;
        const pageUrl = `https://${lang}.wikipedia.org/wiki/${encodeURIComponent(title.replace(/\s+/g, "_"))}`;
        const snippet = stripTagsAndNormalize(String(item?.snippet || ""));
        mapped.push({
          title,
          url: pageUrl,
          snippet,
          source: `wikipedia-${lang}`
        });
      }
      return mapped;
    })
  );
  const out = [];
  const seen = /* @__PURE__ */ new Set();
  for (const res of settled) {
    if (res.status !== "fulfilled") continue;
    for (const item of res.value) {
      if (seen.has(item.url)) continue;
      seen.add(item.url);
      out.push(item);
      if (out.length >= maxResults) return out;
    }
  }
  return out;
}
async function executeWebSearch(input) {
  const query = String(input?.query || "").trim();
  if (!query) {
    return { ok: true, query: "", results: [] };
  }
  const maxResults = Math.max(1, Math.min(8, Math.trunc(Number(input?.maxResults) || 5)));
  const { signal, cleanup } = createTimeoutController(SEARCH_TIMEOUT_MS, input?.signal);
  const fetchOpts = { fetchImpl: input?.fetchImpl, lookup: input?.lookup };
  const commonHeaders = {
    "User-Agent": DEFAULT_USER_AGENT,
    Accept: "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.8,en;q=0.7"
  };
  try {
    try {
      const ddgHtmlUrl = `https://html.duckduckgo.com/html/?q=${encodeURIComponent(query)}`;
      const { response } = await safePublicFetch(ddgHtmlUrl, { method: "GET", headers: commonHeaders, signal }, fetchOpts);
      if (response.ok) {
        const { text } = await readResponseTextWithLimit(response, 1024 * 1024);
        if (!looksLikeCaptchaOrBlock(text)) {
          const parsed = parseDuckDuckGoHtmlResults(text, maxResults, "duckduckgo");
          if (parsed.length > 0) {
            return { ok: true, query, results: parsed.slice(0, maxResults) };
          }
        }
      }
    } catch {
    }
    if (!signal.aborted) {
      try {
        const ddgLiteUrl = `https://lite.duckduckgo.com/lite/?q=${encodeURIComponent(query)}`;
        const { response } = await safePublicFetch(ddgLiteUrl, { method: "GET", headers: commonHeaders, signal }, fetchOpts);
        if (response.ok) {
          const { text } = await readResponseTextWithLimit(response, 1024 * 1024);
          if (!looksLikeCaptchaOrBlock(text)) {
            const parsed = parseDuckDuckGoHtmlResults(text, maxResults, "duckduckgo-lite");
            if (parsed.length > 0) {
              return { ok: true, query, results: parsed.slice(0, maxResults) };
            }
          }
        }
      } catch {
      }
    }
    if (!signal.aborted) {
      try {
        const wikiResults = await queryWikipediaFallback(query, maxResults, signal, fetchOpts);
        if (wikiResults.length > 0) {
          return { ok: true, query, results: wikiResults.slice(0, maxResults) };
        }
      } catch {
      }
    }
    return { ok: true, query, results: [] };
  } finally {
    cleanup();
  }
}
var STRIP_BLOCK_TAGS = [
  "script",
  "style",
  "noscript",
  "svg",
  "nav",
  "footer",
  "header",
  "aside",
  "iframe"
];
function stripHtmlBlockTagsLinear(html) {
  let out = "";
  let pos = 0;
  const len = html.length;
  while (pos < len) {
    const start = html.indexOf("<!--", pos);
    if (start < 0) {
      out += html.slice(pos);
      break;
    }
    out += html.slice(pos, start) + " ";
    const end = html.indexOf("-->", start + 4);
    if (end < 0) break;
    pos = end + 3;
  }
  let cur = out;
  for (const tag of STRIP_BLOCK_TAGS) {
    const lower = cur.toLowerCase();
    const openNeedle = `<${tag}`;
    const closeNeedle = `</${tag}`;
    let next = "";
    let i = 0;
    while (i < cur.length) {
      const openIdx = lower.indexOf(openNeedle, i);
      if (openIdx < 0) {
        next += cur.slice(i);
        break;
      }
      const afterName = lower[openIdx + openNeedle.length] || "";
      if (afterName && !/[\s/>]/.test(afterName)) {
        next += cur.slice(i, openIdx + openNeedle.length);
        i = openIdx + openNeedle.length;
        continue;
      }
      next += cur.slice(i, openIdx) + " ";
      const openEnd = cur.indexOf(">", openIdx + openNeedle.length);
      if (openEnd < 0) break;
      const selfClosed = cur.slice(openIdx, openEnd).trimEnd().endsWith("/");
      if (selfClosed) {
        i = openEnd + 1;
        continue;
      }
      const closeIdx = lower.indexOf(closeNeedle, openEnd + 1);
      if (closeIdx < 0) {
        i = openEnd + 1;
        continue;
      }
      const closeEnd = cur.indexOf(">", closeIdx + closeNeedle.length);
      i = closeEnd >= 0 ? closeEnd + 1 : cur.length;
    }
    cur = next;
  }
  return cur;
}
function extractCleanTextFromHtml(html) {
  const titleMatch = html.match(/<title\b[^>]*>([\s\S]*?)<\/title>/i);
  const title = titleMatch ? stripTagsAndNormalize(titleMatch[1]) : "";
  let cleaned = stripHtmlBlockTagsLinear(html);
  cleaned = cleaned.replace(
    /<\/?(?:p|br|li|h[1-6]|tr|div|section|article|blockquote|pre|dt|dd)\b[^>]*>/gi,
    "\n"
  );
  cleaned = decodeHtmlEntities(cleaned.replace(/<[^>]+>/g, " "));
  const lines = cleaned.replace(/\r\n?/g, "\n").split("\n").map((line2) => line2.replace(/[ \t\f\v]+/g, " ").trim()).filter((line2) => line2.length > 0);
  return { title, text: lines.join("\n") };
}
async function executeWebRead(input) {
  const rawUrl = String(input?.url || "").trim();
  const maxChars = Math.max(500, Math.min(16e3, Math.trunc(Number(input?.maxChars) || 6e3)));
  const { signal, cleanup } = createTimeoutController(READ_TIMEOUT_MS, input?.signal);
  try {
    const { response, finalUrl } = await safePublicFetch(
      rawUrl,
      {
        method: "GET",
        headers: {
          "User-Agent": DEFAULT_USER_AGENT,
          Accept: "text/html,application/xhtml+xml,text/plain,text/markdown,application/json;q=0.9,*/*;q=0.5",
          "Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.8,en;q=0.7"
        },
        signal
      },
      {
        fetchImpl: input?.fetchImpl,
        lookup: input?.lookup,
        maxRedirects: MAX_REDIRECT_HOPS
      }
    );
    if (!response.ok) {
      const status = response.status >= 400 && response.status < 500 ? 400 : 502;
      throw new WebSearchToolError(status, `\uC6F9\uD398\uC774\uC9C0 \uC694\uCCAD\uC774 \uC2E4\uD328\uD588\uC2B5\uB2C8\uB2E4 \xB7 \uC0C1\uD0DC \uCF54\uB4DC ${response.status}`, "UPSTREAM_HTTP_ERROR");
    }
    const rawContentType = (response.headers.get("content-type") || "").toLowerCase();
    const mime = rawContentType.split(";")[0].trim();
    if (!mime || !ALLOWED_READ_MIME_TYPES.has(mime)) {
      throw new WebSearchToolError(
        400,
        `\uC77D\uAE30 \uC9C0\uC6D0 \uD615\uC2DD\uC774 \uC544\uB2D9\uB2C8\uB2E4 \xB7 ${mime || "unknown"}. \uD14D\uC2A4\uD2B8 \uB610\uB294 HTML \uBB38\uC11C\uB9CC \uC77D\uC744 \uC218 \uC788\uC2B5\uB2C8\uB2E4.`,
        "UNSUPPORTED_CONTENT_TYPE"
      );
    }
    const { text: rawText, byteLimitHit } = await readResponseTextWithLimit(response, MAX_READ_BYTES);
    let title = "";
    let bodyText = "";
    if (mime === "text/html" || mime === "application/xhtml+xml") {
      const extracted = extractCleanTextFromHtml(rawText);
      title = extracted.title;
      bodyText = extracted.text;
    } else {
      bodyText = rawText.replace(/\r\n?/g, "\n").trim();
    }
    const truncated = byteLimitHit || bodyText.length > maxChars;
    const content = bodyText.length > maxChars ? bodyText.slice(0, maxChars).trimEnd() : bodyText;
    return {
      ok: true,
      url: finalUrl,
      title,
      content,
      truncated
    };
  } finally {
    cleanup();
  }
}

// src/httpServer.ts
var MAX_BODY = 128 * 1024 * 1024;
var SYNC_MAX_JSON_BODY = 200 * 1024 * 1024;
var DEFAULT_BODY_IDLE_TIMEOUT_MS = 3e4;
var STREAM_BODY_IDLE_TIMEOUT_MS = 12e4;
var DEFAULT_SHORT_REQUEST_TIMEOUT_MS = 3e4;
var RUNTIME_DIR_SIZE_CACHE_TTL_MS = 3e4;
var MAX_SYNC_SSE_CONNECTIONS = 8;
var MAX_JOB_SSE_CONNECTIONS = 16;
var serverSseRegistries = /* @__PURE__ */ new WeakMap();
var runtimeDirSizeCache = /* @__PURE__ */ new Map();
function getSseRegistry(server) {
  if (!server) {
    return { syncClients: /* @__PURE__ */ new Set(), jobClients: /* @__PURE__ */ new Set() };
  }
  let reg = serverSseRegistries.get(server);
  if (!reg) {
    reg = { syncClients: /* @__PURE__ */ new Set(), jobClients: /* @__PURE__ */ new Set() };
    serverSseRegistries.set(server, reg);
  }
  return reg;
}
function registerSseClient(set, maxClients, handle) {
  while (set.size >= maxClients) {
    const oldest = set.values().next().value;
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
      }
    }
  }
  set.add(handle);
}
function safeSseWrite(res, chunk, onDead) {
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
    }
    return false;
  }
}
function getCachedRuntimeDirSize(runtimeDir) {
  const now = Date.now();
  const cached = runtimeDirSizeCache.get(runtimeDir);
  if (cached && now - cached.cachedAt < RUNTIME_DIR_SIZE_CACHE_TTL_MS) {
    return cached.bytes;
  }
  const bytes = runtimeDirSize(runtimeDir);
  runtimeDirSizeCache.set(runtimeDir, { bytes, cachedAt: now });
  return bytes;
}
function isLongRunningRoute(pathname) {
  return pathname === "/v1/chat/completions" || pathname.startsWith("/api/sync/") || pathname.startsWith("/api/audio/models/") || pathname.startsWith("/api/audio/install") || pathname.startsWith("/api/cuda/") || pathname.startsWith("/api/update/") || pathname.startsWith("/api/sd/jobs/") || pathname.startsWith("/api/sd/upscale") || pathname.startsWith("/api/sd/generate") || pathname.startsWith("/api/sd/convert") || pathname.startsWith("/api/video/") || pathname.startsWith("/api/audio/tts") || pathname.startsWith("/api/audio/voice-design") || pathname.startsWith("/api/audio/custom-voice") || pathname.startsWith("/api/audio/stt") || pathname.startsWith("/api/audio/voices/import") || pathname.startsWith("/api/audio/elevenlabs/pull") || pathname.startsWith("/v1/audio/tts") || pathname.startsWith("/v1/audio/voice-design") || pathname.startsWith("/v1/audio/custom-voice") || pathname.startsWith("/v1/audio/stt") || pathname.startsWith("/v1/audio/voices/import") || pathname.startsWith("/v1/audio/elevenlabs/pull") || pathname.startsWith("/api/mobile-node/") || pathname === "/api/auxiliary/generate" || pathname === "/api/miniapps/risu/install" || pathname === "/api/models/rescan" || pathname === "/api/models/download" || pathname === "/api/rag/parse-document" || pathname === "/v1/embeddings" || pathname === "/api/tools/web-search" || pathname === "/api/tools/web-read" || pathname === "/api/image/proxy" || pathname === "/api/hub/proxy" || pathname === "/api/llm/preload" || pathname === "/api/engine/unload" || pathname === "/api/engine/bmoe/reset-plan" || pathname === "/api/bmoe/reset-plan";
}
var MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
  ".avif": "image/avif",
  ".gif": "image/gif",
  ".mp3": "audio/mpeg",
  ".wav": "audio/wav",
  ".ogg": "audio/ogg",
  ".webm": "video/webm",
  ".mp4": "video/mp4",
  ".avi": "video/x-msvideo",
  ".svg": "image/svg+xml",
  ".ico": "image/x-icon",
  ".woff": "font/woff",
  ".woff2": "font/woff2",
  ".ttf": "font/ttf",
  ".otf": "font/otf",
  ".wasm": "application/wasm",
  ".lua": "text/plain; charset=utf-8",
  ".md": "text/markdown; charset=utf-8",
  ".map": "application/json",
  ".txt": "text/plain; charset=utf-8"
};
var DEFAULT_CORS_ALLOW_HEADERS = "Authorization, Content-Type, Accept, X-Requested-With, Cache-Control, Pragma, X-Title, HTTP-Referer, x-api-key, anthropic-version";
var TRUSTED_APP_EXACT_ORIGINS = /* @__PURE__ */ new Set([
  "rona-desktop://app",
  "capacitor://localhost",
  "ionic://localhost"
]);
function isAllowedCorsOrigin(rawOrigin, req) {
  const origin = String(rawOrigin || "").trim();
  if (!origin || origin === "null") return false;
  const lower = origin.toLowerCase();
  if (TRUSTED_APP_EXACT_ORIGINS.has(lower)) return true;
  let parsed;
  try {
    parsed = new URL(origin);
  } catch {
    return false;
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return false;
  const host = parsed.hostname.toLowerCase();
  if (host === "localhost" || host === "127.0.0.1" || host === "::1" || host === "[::1]") {
    return true;
  }
  const reqHost = typeof req?.headers?.host === "string" ? req.headers.host.trim().toLowerCase() : "";
  if (reqHost && parsed.host.toLowerCase() === reqHost) {
    return true;
  }
  return false;
}
function setCors(res, req) {
  const rawOrigin = typeof req?.headers?.origin === "string" ? req.headers.origin.trim() : "";
  const allowedOrigin = rawOrigin && isAllowedCorsOrigin(rawOrigin, req) ? rawOrigin : "";
  res.setHeader("Vary", "Origin");
  if (allowedOrigin) {
    res.setHeader("Access-Control-Allow-Origin", allowedOrigin);
    res.setHeader("Access-Control-Allow-Private-Network", "true");
  }
  res.setHeader("Access-Control-Allow-Methods", "GET,HEAD,POST,PUT,PATCH,DELETE,OPTIONS");
  const reqHeaders = typeof req?.headers?.["access-control-request-headers"] === "string" ? req.headers["access-control-request-headers"].trim() : "";
  res.setHeader(
    "Access-Control-Allow-Headers",
    reqHeaders ? `${DEFAULT_CORS_ALLOW_HEADERS}, ${reqHeaders}` : DEFAULT_CORS_ALLOW_HEADERS
  );
  res.setHeader("Access-Control-Expose-Headers", "Content-Type, Content-Length");
  res.setHeader("Access-Control-Max-Age", "600");
}
function sendJson(res, status, body) {
  if (res.headersSent) return;
  const text = JSON.stringify(body);
  res.writeHead(status, { "Content-Type": "application/json; charset=utf-8", "Content-Length": Buffer.byteLength(text), "Cache-Control": "no-store" });
  res.end(text);
}
function sendError(res, status, message, field, code) {
  sendJson(res, status, {
    error: {
      message,
      type: status >= 500 ? "server_error" : status === 409 ? "conflict_error" : "invalid_request_error",
      ...field ? { field } : {},
      ...code ? { code } : {}
    }
  });
}
function readBody(req, maxBytes = MAX_BODY, idleTimeoutMs = DEFAULT_BODY_IDLE_TIMEOUT_MS) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    let settled = false;
    let idleTimer = null;
    const clearTimer = () => {
      if (idleTimer) {
        clearTimeout(idleTimer);
        idleTimer = null;
      }
    };
    const fail2 = (err) => {
      if (settled) return;
      settled = true;
      clearTimer();
      reject(err);
    };
    const armIdleTimer = () => {
      clearTimer();
      if (idleTimeoutMs <= 0) return;
      idleTimer = setTimeout(() => {
        fail2(new HttpError(408, "\uC694\uCCAD \uBCF8\uBB38 \uC218\uC2E0 \uC2DC\uAC04\uC774 \uCD08\uACFC\uB418\uC5C8\uC2B5\uB2C8\uB2E4."));
        req.destroy();
      }, idleTimeoutMs);
    };
    armIdleTimer();
    req.on("data", (c) => {
      if (settled) return;
      size += c.length;
      if (maxBytes > 0 && size > maxBytes) {
        fail2(
          new HttpError(
            413,
            `\uC694\uCCAD \uD06C\uAE30\uAC00 \uD5C8\uC6A9 \uD55C\uB3C4(${Math.round(maxBytes / (1024 * 1024))}MB)\uB97C \uCD08\uACFC\uD588\uC2B5\uB2C8\uB2E4.`
          )
        );
        req.destroy();
        return;
      }
      chunks.push(c);
      armIdleTimer();
    });
    req.on("end", () => {
      if (settled) return;
      settled = true;
      clearTimer();
      resolve(Buffer.concat(chunks));
    });
    req.on("aborted", () => {
      fail2(new HttpError(499, "\uD074\uB77C\uC774\uC5B8\uD2B8 \uC5F0\uACB0\uC774 \uC911\uB2E8\uB418\uC5C8\uC2B5\uB2C8\uB2E4."));
    });
    req.on("error", (err) => fail2(err));
  });
}
async function readJson(req, maxBytes = MAX_BODY) {
  const buf = await readBody(req, maxBytes);
  if (buf.length === 0) return {};
  try {
    const parsed = JSON.parse(buf.toString("utf8"));
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) return parsed;
    throw new Error("object expected");
  } catch {
    throw new HttpError(400, "JSON \uD615\uC2DD\uC774 \uC62C\uBC14\uB974\uC9C0 \uC54A\uC2B5\uB2C8\uB2E4.");
  }
}
function isLocalRequest(req) {
  const addr = req.socket.remoteAddress || "";
  const local = addr === "127.0.0.1" || addr === "::1" || addr === "::ffff:127.0.0.1";
  return local && !req.headers["x-forwarded-for"];
}
function tokenEquals(a, b) {
  const ab = Buffer.from(a);
  const bb = Buffer.from(b);
  return ab.length === bb.length && timingSafeEqual(ab, bb);
}
function isAuthorized(ctx, req, url) {
  const cfg = ctx.config;
  if (!cfg.auth_enabled) return true;
  const rawOrigin = typeof req.headers.origin === "string" ? req.headers.origin.trim() : "";
  const untrustedCrossOrigin = Boolean(rawOrigin) && !isAllowedCorsOrigin(rawOrigin, req);
  if (cfg.allow_localhost_without_auth && isLocalRequest(req) && !untrustedCrossOrigin) return true;
  const header = String(req.headers.authorization || "");
  const m = header.match(/^Bearer\s+(.+)$/i);
  const provided = m ? m[1].trim() : url.searchParams.get("token") || "";
  return Boolean(provided) && tokenEquals(provided, cfg.auth_token);
}
function pickString(obj, ...keys) {
  for (const k of keys) {
    const v = obj[k];
    if (typeof v === "string" && v.trim()) return v;
  }
  return void 0;
}
function pickNumber(obj, ...keys) {
  for (const k of keys) {
    const v = obj[k];
    if (typeof v === "number" && Number.isFinite(v)) return v;
    if (typeof v === "string" && v.trim() !== "" && Number.isFinite(Number(v))) return Number(v);
  }
  return void 0;
}
function pickBool(obj, ...keys) {
  for (const k of keys) {
    const v = obj[k];
    if (typeof v === "boolean") return v;
  }
  return void 0;
}
function pickRecord(obj, ...keys) {
  for (const k of keys) {
    const v = obj[k];
    if (v && typeof v === "object" && !Array.isArray(v)) return v;
  }
  return void 0;
}
function normalizeSdBody(body) {
  const lorasRaw = Array.isArray(body.loras) ? body.loras : [];
  const rawSigmas = body.custom_sigmas ?? body.customSigmas;
  const custom_sigmas = typeof rawSigmas === "string" ? rawSigmas : Array.isArray(rawSigmas) ? rawSigmas.filter((n) => typeof n === "number" && Number.isFinite(n)) : void 0;
  return {
    prompt: pickString(body, "prompt") || "",
    negative_prompt: pickString(body, "negative_prompt", "negativePrompt"),
    width: pickNumber(body, "width"),
    height: pickNumber(body, "height"),
    steps: pickNumber(body, "steps"),
    cfg_scale: pickNumber(body, "cfg_scale", "cfgScale"),
    seed: pickNumber(body, "seed"),
    sampler: pickString(body, "sampler", "sampler_name"),
    scheduler: pickString(body, "scheduler"),
    clip_skip: pickNumber(body, "clip_skip", "clipSkip"),
    flow_shift: pickNumber(body, "flow_shift", "flowShift"),
    auto_flow_shift: pickBool(body, "auto_flow_shift", "autoFlowShift"),
    eta: pickNumber(body, "eta"),
    timestep_shift: pickNumber(body, "timestep_shift", "timestepShift", "shifted_timestep"),
    shifted_timestep: pickNumber(body, "shifted_timestep", "timestep_shift", "timestepShift"),
    custom_sigmas,
    batch_count: pickNumber(body, "batch_count", "batchCount", "n_iter"),
    guidance: pickNumber(body, "guidance"),
    distilled_guidance: pickNumber(body, "distilled_guidance", "distilledGuidance", "imgDistilledCfg"),
    model: pickString(body, "model", "model_id", "modelId"),
    vae: pickString(body, "vae", "vae_id", "vaeId"),
    tae: pickString(body, "tae", "tae_id", "taeId", "taePath", "tae_path"),
    tae_decode_mode: (() => {
      const raw = pickString(body, "tae_decode_mode", "taeDecodeMode")?.trim().toLowerCase();
      return raw === "fast_decode" || raw === "preview_only" ? raw : void 0;
    })(),
    preview: (() => {
      const raw = pickString(body, "preview", "preview_mode", "previewMode")?.trim().toLowerCase();
      return raw === "tae" || raw === "proj" || raw === "none" ? raw : void 0;
    })(),
    clip_l: pickString(body, "clip_l", "clipL", "clip_l_id"),
    clip_g: pickString(body, "clip_g", "clipG", "clip_g_id"),
    t5xxl: pickString(body, "t5xxl", "t5xxl_id"),
    llm_encoder: pickString(body, "llm_encoder", "llmEncoder", "llm_encoder_id"),
    tokenizer: pickString(body, "tokenizer", "tokenizer_id", "tokenizerId", "tokenizer_path"),
    loras: lorasRaw.filter((l) => Boolean(l) && typeof l === "object").map((l) => ({
      id: pickString(l, "id"),
      name: pickString(l, "name"),
      path: pickString(l, "path", "filePath", "relativePath", "filename"),
      weight: pickNumber(l, "weight", "strength", "multiplier"),
      enabled: typeof l.enabled === "boolean" ? l.enabled : void 0
    })),
    init_image: pickString(body, "init_image", "initImage", "init_image_data_url"),
    ref_images: Array.isArray(body.ref_images) ? body.ref_images.filter((x) => typeof x === "string" && x.trim().length > 0) : Array.isArray(body.refImages) ? body.refImages.filter((x) => typeof x === "string" && x.trim().length > 0) : void 0,
    img_cfg: pickNumber(body, "img_cfg", "imgCfg"),
    denoising_strength: pickNumber(body, "denoising_strength", "denoisingStrength"),
    cache_mode: pickString(body, "cache_mode", "cacheMode"),
    cache_option: pickString(body, "cache_option", "cacheOption"),
    scm_mask: pickString(body, "scm_mask", "scmMask"),
    scm_policy_dynamic: pickBool(body, "scm_policy_dynamic", "scmPolicyDynamic"),
    stepCache: pickRecord(body, "stepCache", "step_cache"),
    enable_hr: pickBool(body, "enable_hr", "enableHr"),
    hr_upscaler: pickString(body, "hr_upscaler", "hrUpscaler"),
    hr_scale: pickNumber(body, "hr_scale", "hrScale"),
    hr_resize_x: pickNumber(body, "hr_resize_x", "hrResizeX"),
    hr_resize_y: pickNumber(body, "hr_resize_y", "hrResizeY"),
    hr_steps: pickNumber(body, "hr_steps", "hrSteps"),
    hr_second_pass_steps: pickNumber(body, "hr_second_pass_steps", "hrSecondPassSteps"),
    hr_tile_size: pickNumber(body, "hr_tile_size", "hrTileSize"),
    hires: pickRecord(body, "hires"),
    hiresFix: pickRecord(body, "hiresFix", "hires_fix"),
    slg: pickRecord(body, "slg"),
    vae_tiling_params: pickRecord(body, "vae_tiling_params", "vaeTilingParams"),
    vaeTiling: pickRecord(body, "vaeTiling", "vae_tiling"),
    sdcpp_ext: pickRecord(body, "sdcpp_ext"),
    sdcppExt: pickRecord(body, "sdcppExt"),
    sd: body.sd && typeof body.sd === "object" ? body.sd : void 0
  };
}
function normalizeVideoBody(body) {
  const rawInput = pickString(body, "inputMode", "input_mode");
  const rawFormat = pickString(body, "output_format", "outputFormat");
  return {
    inputMode: rawInput === "i2v" ? "i2v" : "t2v",
    prompt: pickString(body, "prompt") || "",
    negative_prompt: pickString(body, "negative_prompt", "negativePrompt"),
    model: pickString(body, "model", "model_id", "modelId"),
    modelPreset: pickString(body, "modelPreset", "model_preset"),
    vae: pickString(body, "vae", "vae_id", "vaeId"),
    t5xxl: pickString(body, "t5xxl", "t5xxl_id"),
    llm_encoder: pickString(body, "llm_encoder", "llmEncoder", "llm_encoder_id"),
    high_noise_model: pickString(body, "high_noise_model", "highNoiseModel"),
    clip_vision: pickString(body, "clip_vision", "clipVision"),
    width: pickNumber(body, "width"),
    height: pickNumber(body, "height"),
    durationSec: pickNumber(body, "durationSec", "duration_sec"),
    video_frames: pickNumber(body, "video_frames", "videoFrames", "frameCount"),
    fps: pickNumber(body, "fps"),
    steps: pickNumber(body, "steps"),
    cfg_scale: pickNumber(body, "cfg_scale", "cfgScale"),
    flow_shift: pickNumber(body, "flow_shift", "flowShift"),
    seed: pickNumber(body, "seed"),
    init_image: pickString(body, "init_image", "initImage", "initImageDataUrl", "init_image_data_url"),
    output_format: rawFormat === "avi" || rawFormat === "webp" || rawFormat === "webm" ? rawFormat : void 0,
    sd: body.sd && typeof body.sd === "object" ? body.sd : void 0
  };
}
async function buildStatus(ctx, withLogs) {
  const gpu = ctx.gpu;
  ctx.triggerGpuRefresh();
  const rt = ctx.runtime;
  const counts = {};
  for (const m of ctx.catalog.models) counts[m.category] = (counts[m.category] || 0) + 1;
  const snap = ctx.manager.snapshot(withLogs);
  return {
    ok: true,
    name: "rona-pc-server",
    version: ctx.appVersion || SERVER_VERSION,
    uptimeSec: Math.round((Date.now() - ctx.startedAt) / 1e3),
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
      detectedBy: gpu.detectedBy
    },
    cuda: {
      source: rt.cuda.source,
      path: rt.cuda.path,
      version: rt.cuda.version,
      dlls: rt.cuda.dlls,
      notes: rt.cuda.notes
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
      bmoeVersion: rt.bmoeVersion || rt.manifest?.bmoe?.tag || "",
      sdReady: Boolean(ctx.config.sd_binary_path || rt.sdServerPath),
      sdCliReady: ctx.sdConverter.hasSdCliBinary(),
      manifest: rt.manifest,
      sizeBytes: withLogs ? getCachedRuntimeDirSize(rt.runtimeDir) : void 0,
      notes: rt.notes,
      install: { ...installState }
    },
    cpu: ctx.cpu,
    engine: { llm: snap.llm, sd: snap.sd, video: snap.video, queue: snap.queue },
    models: { counts, scannedAt: ctx.catalog.scannedAt, warnings: ctx.catalog.warnings },
    settings: {
      llmIdleTimeoutSec: ctx.config.llm_idle_timeout_sec,
      sdUnloadGraceSec: ctx.config.sd_unload_grace_sec,
      authEnabled: ctx.config.auth_enabled,
      ontologyAdviceEnabled: ctx.config.ontologyAdviceEnabled !== false,
      llmEngine: ctx.presets.llm_default.llm_engine || ctx.config.llm_engine || "auto"
    }
  };
}
function writeSseHeaders(res) {
  res.writeHead(200, {
    "Content-Type": "text/event-stream; charset=utf-8",
    "Cache-Control": "no-cache, no-transform",
    Connection: "keep-alive",
    "X-Accel-Buffering": "no"
  });
}
async function handleChat(ctx, req, res) {
  const body = await readJson(req);
  const stream = body.stream === true;
  const modelRef = typeof body.model === "string" ? body.model : void 0;
  const clientAbort = new AbortController();
  res.on("close", () => {
    if (!res.writableEnded) clientAbort.abort();
  });
  try {
    await ctx.manager.withLlm({ modelRef, signal: clientAbort.signal }, async ({ port, preset, model, signal, engineKind }) => {
      const payload = mergeSamplingBody({ ...body, model: model.displayName }, preset, { engineKind });
      const hasLlamaTools = engineKind === "llama" && Array.isArray(payload.tools) && payload.tools.length > 0;
      const forwardOnce = (reqPayload, allowRetryWithoutTools) => new Promise((resolve, reject) => {
        const data = Buffer.from(JSON.stringify(reqPayload));
        const up = http3.request(
          {
            host: "127.0.0.1",
            port,
            method: "POST",
            path: "/v1/chat/completions",
            agent: false,
            headers: { "Content-Type": "application/json", "Content-Length": data.length }
          },
          (upRes) => {
            const upStatus = upRes.statusCode || 200;
            const upOk = upStatus >= 200 && upStatus < 300;
            if (!upOk) {
              const errChunks = [];
              upRes.on("data", (c) => errChunks.push(c));
              upRes.on("end", () => {
                if (allowRetryWithoutTools && (upStatus === 400 || upStatus === 422)) {
                  ctx.logger(
                    `llama-server\uAC00 tools \uD3EC\uD568 \uC694\uCCAD\uC5D0 HTTP ${upStatus}\uC744 \uBC18\uD658\uD574 tools/tool_choice\uB97C \uC81C\uAC70\uD558\uACE0 1\uD68C \uC790\uB3D9 \uC7AC\uC2DC\uB3C4\uD569\uB2C8\uB2E4.`
                  );
                  resolve("retry_without_tools");
                  return;
                }
                const rawBuf = Buffer.concat(errChunks);
                const buf = rawBuf.length > 0 ? rawBuf : Buffer.from(
                  JSON.stringify({
                    error: {
                      message: "LLM \uC11C\uBC84 \uC624\uB958",
                      type: upStatus >= 500 ? "server_error" : "invalid_request_error",
                      code: upStatus
                    }
                  }),
                  "utf8"
                );
                if (!res.headersSent) {
                  res.writeHead(upStatus, {
                    "Content-Type": String(upRes.headers["content-type"] || "application/json; charset=utf-8"),
                    "Content-Length": buf.length,
                    "Cache-Control": "no-store"
                  });
                }
                if (!res.writableEnded) res.end(buf);
                resolve("done");
              });
              upRes.on("error", reject);
              return;
            }
            if (stream) {
              if (!res.headersSent) writeSseHeaders(res);
              upRes.on("data", (c) => {
                if (!res.writableEnded) res.write(c);
              });
              upRes.on("end", () => {
                if (!res.writableEnded) res.end();
                resolve("done");
              });
              upRes.on("error", reject);
            } else {
              const chunks = [];
              upRes.on("data", (c) => chunks.push(c));
              upRes.on("end", () => {
                const buf = Buffer.concat(chunks);
                res.writeHead(upStatus, {
                  "Content-Type": String(upRes.headers["content-type"] || "application/json"),
                  "Content-Length": buf.length
                });
                res.end(buf);
                resolve("done");
              });
              upRes.on("error", reject);
            }
          }
        );
        const onAbort = () => up.destroy(new DOMException("Aborted", "AbortError"));
        signal.addEventListener("abort", onAbort, { once: true });
        up.on("error", (e) => {
          signal.removeEventListener("abort", onAbort);
          reject(e);
        });
        up.setTimeout(0);
        up.on("close", () => signal.removeEventListener("abort", onAbort));
        up.write(data);
        up.end();
      });
      const firstOutcome = await forwardOnce(payload, hasLlamaTools);
      if (firstOutcome === "retry_without_tools") {
        const retryPayload = { ...payload };
        delete retryPayload.tools;
        delete retryPayload.tool_choice;
        await forwardOnce(retryPayload, false);
      }
    });
    if (stream && res.headersSent && !res.writableEnded) res.end();
  } catch (err) {
    const aborted = err instanceof DOMException && err.name === "AbortError";
    if (aborted) {
      if (!res.writableEnded) res.end();
      return;
    }
    const status = err instanceof HttpError ? err.status : 502;
    const message = err instanceof Error ? err.message : String(err);
    if (res.headersSent) {
      if (!res.writableEnded) {
        res.write(`data: ${JSON.stringify({ error: { message, code: status } })}

`);
        res.write("data: [DONE]\n\n");
        res.end();
      }
    } else {
      sendError(res, status, message);
    }
  }
}
function safeJoin(root, rel) {
  let decoded;
  try {
    decoded = decodeURIComponent(rel);
  } catch {
    return null;
  }
  if (decoded.includes("\0")) return null;
  const target = path19.resolve(root, `.${decoded.startsWith("/") ? decoded : `/${decoded}`}`);
  const base = path19.resolve(root);
  if (target !== base && !target.startsWith(base + path19.sep)) return null;
  return target;
}
function pipeFileStreamSafely(file, res, req, opts) {
  const stream = createReadStream4(file, opts);
  const cleanup = () => {
    if (!stream.destroyed) stream.destroy();
  };
  req?.on("close", cleanup);
  stream.on("error", () => {
    cleanup();
    if (!res.headersSent) {
      sendError(res, 404, "\uD30C\uC77C\uC744 \uC77D\uC9C0 \uBABB\uD588\uC2B5\uB2C8\uB2E4.");
    } else if (!res.writableEnded) {
      res.end();
    }
  });
  stream.pipe(res);
}
function serveFile(res, file, extraHeaders = {}, req) {
  const ext = path19.extname(file).toLowerCase();
  let st;
  try {
    st = statSync15(file);
  } catch {
    sendError(res, 404, "\uD30C\uC77C\uC744 \uCC3E\uC744 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4.");
    return;
  }
  if (!st.isFile()) {
    sendError(res, 404, "\uD30C\uC77C\uC744 \uCC3E\uC744 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4.");
    return;
  }
  const contentType = MIME[ext] || "application/octet-stream";
  const rangeHeader = req?.headers.range;
  if (typeof rangeHeader === "string" && rangeHeader.startsWith("bytes=")) {
    const m = rangeHeader.match(/^bytes=(\d*)-(\d*)$/);
    if (m) {
      const start = m[1] ? Number(m[1]) : 0;
      const end = m[2] ? Math.min(st.size - 1, Number(m[2])) : st.size - 1;
      if (Number.isFinite(start) && Number.isFinite(end) && start >= 0 && start <= end && start < st.size) {
        const chunkLen = end - start + 1;
        res.writeHead(206, {
          "Content-Type": contentType,
          "Content-Length": chunkLen,
          "Content-Range": `bytes ${start}-${end}/${st.size}`,
          "Accept-Ranges": "bytes",
          "Cache-Control": ext === ".html" ? "no-store" : "public, max-age=300",
          ...extraHeaders
        });
        pipeFileStreamSafely(file, res, req, { start, end });
        return;
      }
    }
  }
  res.writeHead(200, {
    "Content-Type": contentType,
    "Content-Length": st.size,
    "Accept-Ranges": "bytes",
    "Cache-Control": ext === ".html" ? "no-store" : "public, max-age=300",
    ...extraHeaders
  });
  pipeFileStreamSafely(file, res, req);
}
var BRIDGE_TAG = '<script src="/bridge/pc-rona-bridge.js"></script>';
function serveLanaIndex(res, file) {
  let html = readFileSync9(file, "utf8");
  if (!html.includes("pc-rona-bridge.js")) {
    html = /<head[^>]*>/i.test(html) ? html.replace(/<head[^>]*>/i, (m) => `${m}
    ${BRIDGE_TAG}`) : `${BRIDGE_TAG}
${html}`;
  }
  const buf = Buffer.from(html, "utf8");
  res.writeHead(200, { "Content-Type": MIME[".html"], "Content-Length": buf.length, "Cache-Control": "no-store" });
  res.end(buf);
}
function serveStatic(ctx, url, res) {
  const pathname = url.pathname;
  if (pathname === "/settings" || pathname === "/settings/") {
    const f2 = path19.join(ctx.publicDir, "settings", "index.html");
    if (existsSync19(f2)) {
      serveFile(res, f2);
      return true;
    }
    return false;
  }
  if (pathname === "/desktop" || pathname === "/desktop/" || pathname.startsWith("/desktop/")) {
    const desktopRoot = path19.join(ctx.publicDir, "desktop");
    const rel = pathname === "/desktop" || pathname === "/desktop/" ? "/index.html" : pathname.slice("/desktop".length);
    let f2 = safeJoin(desktopRoot, rel);
    if (f2 && existsSync19(f2) && statSync15(f2).isDirectory()) {
      f2 = path19.join(f2, "index.html");
    }
    if (f2 && existsSync19(f2) && statSync15(f2).isFile()) {
      serveFile(res, f2);
      return true;
    }
    return false;
  }
  if (pathname === "/risu" || pathname === "/risu/" || pathname.startsWith("/risu/")) {
    const rel = pathname === "/risu" || pathname === "/risu/" ? "/index.html" : pathname.slice("/risu".length);
    const risuRoots = [resolveRisuInstallDir(), path19.join(ctx.publicDir, "desktop", "risu")];
    for (const risuRoot of risuRoots) {
      let f2 = safeJoin(risuRoot, rel);
      if (f2 && existsSync19(f2) && statSync15(f2).isDirectory()) {
        f2 = path19.join(f2, "index.html");
      }
      if (f2 && existsSync19(f2) && statSync15(f2).isFile()) {
        const ext = path19.extname(f2).toLowerCase();
        const extra = ext === ".html" || path19.basename(f2) === "kora-risu-bridge.js" ? { "Cache-Control": "no-store" } : void 0;
        serveFile(res, f2, extra);
        return true;
      }
    }
    return false;
  }
  if (pathname.startsWith("/bridge/")) {
    const f2 = safeJoin(path19.join(ctx.publicDir, "bridge"), pathname.slice("/bridge".length));
    if (f2 && existsSync19(f2) && statSync15(f2).isFile()) {
      serveFile(res, f2, { "Cache-Control": "no-store" });
      return true;
    }
    return false;
  }
  const lanaRoot = path19.join(ctx.publicDir, "lana");
  if (pathname === "/" || pathname === "/index.html") {
    const f2 = path19.join(lanaRoot, "index.html");
    if (existsSync19(f2)) {
      serveLanaIndex(res, f2);
      return true;
    }
    const page = Buffer.from(
      '<!doctype html><meta charset="utf-8"><title>RONA PC \uC11C\uBC84</title><body style="font-family:sans-serif;padding:24px"><h2>\uB77C\uB098 \uD654\uBA74\uC774 \uC544\uC9C1 \uC900\uBE44\uB418\uC9C0 \uC54A\uC558\uC2B5\uB2C8\uB2E4.</h2><p><code>npm run sync:lana</code> \uB85C \uB77C\uB098 \uBE4C\uB4DC\uB97C \uAC00\uC838\uC628 \uB4A4 \uB2E4\uC2DC \uC5F4\uC5B4 \uC8FC\uC138\uC694.</p><p><a href="/settings">\uC11C\uBC84 \uC124\uC815 \uC5F4\uAE30</a></p>',
      "utf8"
    );
    res.writeHead(200, { "Content-Type": MIME[".html"], "Content-Length": page.length });
    res.end(page);
    return true;
  }
  const f = safeJoin(lanaRoot, pathname);
  if (f && existsSync19(f) && statSync15(f).isFile()) {
    serveFile(res, f);
    return true;
  }
  return false;
}
var OUTPUT_NAME = /^[A-Za-z0-9._ \-()\uAC00-\uD7A3]+\.(png|jpg|jpeg|webp|webm|mp4|avi)$/i;
function listOutputs(ctx, limit, offset) {
  const dir = ctx.config.outputs_dir;
  if (!existsSync19(dir)) return { total: 0, items: [] };
  const files = readdirSync9(dir).filter((n) => OUTPUT_NAME.test(n)).map((n) => {
    const st = statSync15(path19.join(dir, n));
    return { name: n, mtime: st.mtimeMs, size: st.size };
  }).sort((a, b) => b.mtime - a.mtime);
  const items = files.slice(offset, offset + limit).map((f) => {
    let meta = {};
    try {
      meta = JSON.parse(readFileSync9(path19.join(dir, `${f.name}.json`), "utf8"));
    } catch {
    }
    return { file: f.name, url: `/outputs/${encodeURIComponent(f.name)}`, sizeBytes: f.size, createdAt: new Date(f.mtime).toISOString(), ...meta };
  });
  return { total: files.length, items };
}
async function route(ctx, req, res, sseRegistry) {
  req.socket?.setNoDelay?.(true);
  const url = new URL(req.url || "/", "http://localhost");
  const method = (req.method || "GET").toUpperCase();
  const p = url.pathname;
  setCors(res, req);
  if (method === "OPTIONS") {
    res.writeHead(204);
    res.end();
    return;
  }
  if (p === "/api/ping") {
    sendJson(res, 200, { ok: true, name: "rona-pc-server", version: ctx.appVersion || SERVER_VERSION, authRequired: ctx.config.auth_enabled });
    return;
  }
  if (isLongRunningRoute(p)) {
    req.setTimeout?.(0);
    res.setTimeout?.(0);
  } else {
    res.setTimeout?.(DEFAULT_SHORT_REQUEST_TIMEOUT_MS, () => {
      if (!res.headersSent) {
        sendError(res, 504, "PC \uC11C\uBC84 \uC694\uCCAD \uCC98\uB9AC \uC2DC\uAC04\uC774 \uCD08\uACFC\uB418\uC5C8\uC2B5\uB2C8\uB2E4.");
      } else if (!res.writableEnded) {
        res.destroy();
      }
    });
  }
  const protectedPath = p.startsWith("/api/") || p.startsWith("/v1/") || p.startsWith("/outputs/");
  if (protectedPath && !isAuthorized(ctx, req, url)) {
    res.setHeader("WWW-Authenticate", 'Bearer realm="rona-pc-server"');
    sendError(res, 401, "\uC778\uC99D\uC774 \uD544\uC694\uD569\uB2C8\uB2E4. \uC11C\uBC84 \uD1A0\uD070\uC744 \uD655\uC778\uD574 \uC8FC\uC138\uC694.");
    return;
  }
  if (method === "GET" && p === "/api/status") {
    sendJson(res, 200, await buildStatus(ctx, url.searchParams.get("logs") === "1"));
    return;
  }
  if (method === "GET" && p === "/api/models") {
    const cat = url.searchParams.get("category");
    const forceRefresh = url.searchParams.get("refresh") === "1";
    const catalog = ctx.getModelsCatalog(forceRefresh);
    const pub = publicCatalog(catalog);
    sendJson(res, 200, cat ? { ...pub, models: pub.models.filter((m) => m.category === cat) } : pub);
    return;
  }
  if (method === "POST" && p === "/api/models/rescan") {
    const fresh = ctx.rescan();
    sendJson(res, 200, publicCatalog(fresh));
    return;
  }
  if (method === "POST" && p === "/api/models/download") {
    const body = await readJson(req);
    try {
      const job = ctx.modelDownloader.startDownload({
        url: pickString(body, "url", "downloadUrl") || "",
        fileName: pickString(body, "fileName", "filename") || "",
        displayName: pickString(body, "displayName", "name"),
        category: pickString(body, "category", "targetCategory", "targetRole", "sdCategory"),
        authToken: pickString(body, "authToken"),
        authProvider: pickString(body, "authProvider") || "",
        autoConvertGguf: pickBool(body, "autoConvertGguf", "autoConvert") === true,
        convertWeightType: pickString(body, "convertWeightType", "weightType"),
        deleteSourceAfterConvert: pickBool(body, "deleteSourceAfterConvert", "deleteSource") === true
      });
      sendJson(res, 202, { ok: true, job });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "\uBAA8\uB378 \uB2E4\uC6B4\uB85C\uB4DC \uC2DC\uC791\uC5D0 \uC2E4\uD328\uD588\uC2B5\uB2C8\uB2E4.";
      const status = /이미 다른 모델/.test(msg) ? 409 : 400;
      sendError(res, status, msg);
    }
    return;
  }
  if (method === "GET" && p === "/api/models/download/status") {
    const dlStatus = ctx.modelDownloader.getStatus();
    const convStatus = ctx.sdConverter.getStatus(dlStatus.active?.convertJobId || dlStatus.latest?.convertJobId || void 0);
    sendJson(res, 200, {
      ok: true,
      ...dlStatus,
      convert: convStatus.job,
      sdCliReady: convStatus.sdCliReady
    });
    return;
  }
  if (method === "POST" && p === "/api/models/download/cancel") {
    const result = ctx.modelDownloader.cancelDownload();
    sendJson(res, 200, result);
    return;
  }
  if (method === "GET" && p === "/api/ontology/catalog") {
    sendJson(res, 200, {
      ok: true,
      catalog: getOntologyCatalog(),
      gpu: {
        backend: ctx.gpu.backend,
        deviceName: ctx.gpu.deviceName,
        vramTotalMb: ctx.gpu.vramTotalMb
      }
    });
    return;
  }
  if (p === "/api/config") {
    if (method === "GET") {
      sendJson(res, 200, {
        ...ctx.config,
        auth_token_custom: Boolean(ctx.config.auth_token_custom)
      });
      return;
    }
    if (method === "PUT" || method === "PATCH" || method === "POST") {
      const body = await readJson(req);
      const nextBody = { ...body };
      const rawCustomPw = typeof body.server_password === "string" ? body.server_password : typeof body.auth_token === "string" && body.auth_token.trim() !== ctx.config.auth_token ? body.auth_token : void 0;
      if (rawCustomPw !== void 0 && rawCustomPw.trim().length > 0) {
        const check = validateServerPassword(rawCustomPw);
        if (!check.ok) {
          throw new HttpError(400, check.error);
        }
        nextBody.auth_token = check.value;
        if (typeof body.auth_token_custom !== "boolean") {
          nextBody.auth_token_custom = true;
        }
      } else if (typeof body.server_password === "string" && body.server_password.trim().length === 0) {
        throw new HttpError(400, "\uC11C\uBC84 \uBE44\uBC00\uBC88\uD638\uB294 4\uC790 \uC774\uC0C1 \uC785\uB825\uD574 \uC8FC\uC138\uC694.");
      }
      delete nextBody.server_password;
      const out = ctx.applyConfig(nextBody);
      if ("llm_engine" in body && body.llm_engine !== void 0 && out.config.llm_engine) {
        ctx.applyPresets({
          ...ctx.presets,
          llm_default: sanitizeLlmPreset({ ...ctx.presets.llm_default, llm_engine: out.config.llm_engine }, ctx.presets.llm_default)
        });
        ctx.manager.notifyEngineSettingsUpdated({ llmChanged: true });
      }
      sendJson(res, 200, {
        config: {
          ...out.config,
          auth_token_custom: Boolean(out.config.auth_token_custom)
        },
        restartRequired: out.restartRequired,
        models: publicCatalog(ctx.catalog).counts
      });
      return;
    }
  }
  if (p === "/api/presets") {
    if (method === "GET") {
      sendJson(res, 200, { ...ctx.presets, recommended: ctx.recommended(), cpu: ctx.cpu });
      return;
    }
    if (method === "PUT" || method === "PATCH") {
      const body = await readJson(req);
      const merged = mergePresetPayload(ctx.presets, body).store;
      const warnings = {};
      const guardedLlm = {};
      const touched = body.llm && typeof body.llm === "object" ? Object.keys(body.llm) : [];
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
        llmChanged: Boolean(body.llm_default || body.llm)
      });
      sendJson(res, 200, { ...finalStore, warnings, ...impact });
      return;
    }
  }
  if (p === "/api/engine/settings") {
    const buildPayload = (sdModelId, llmModelId, extra) => {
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
          llm_engine: ctx.presets.llm_default.llm_engine ?? ctx.config.llm_engine ?? "auto"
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
          sdModelName: snap.sd.modelName
        },
        ...extra ?? {}
      };
    };
    if (method === "GET") {
      const sdModelId = (url.searchParams.get("sdModel") || "").trim();
      const llmModelId = (url.searchParams.get("llmModel") || "").trim();
      sendJson(res, 200, buildPayload(sdModelId, llmModelId));
      return;
    }
    if (method === "PATCH" || method === "POST" || method === "PUT") {
      const body = await readJson(req);
      const sdModelId = typeof body.sdModelId === "string" ? body.sdModelId.trim() : "";
      const llmModelId = typeof body.llmModelId === "string" ? body.llmModelId.trim() : "";
      const resetSdModel = body.resetSdModel === true;
      const resetLlmModel = body.resetLlmModel === true;
      const serverRaw = body.server && typeof body.server === "object" && !Array.isArray(body.server) ? { ...body.server } : {};
      if ("llm_idle_timeout_sec" in body && body.llm_idle_timeout_sec !== void 0) {
        serverRaw.llm_idle_timeout_sec = body.llm_idle_timeout_sec;
      }
      if ("sd_unload_grace_sec" in body && body.sd_unload_grace_sec !== void 0) {
        serverRaw.sd_unload_grace_sec = body.sd_unload_grace_sec;
      }
      if ("ontologyAdviceEnabled" in body && body.ontologyAdviceEnabled !== void 0) {
        serverRaw.ontologyAdviceEnabled = body.ontologyAdviceEnabled;
      }
      if ("llm_engine" in body && body.llm_engine !== void 0) {
        serverRaw.llm_engine = body.llm_engine;
      }
      let sdRaw;
      if ("sd" in body && body.sd !== void 0) {
        if (!body.sd || typeof body.sd !== "object" || Array.isArray(body.sd)) {
          sendError(res, 400, "\uC774\uBBF8\uC9C0 \uC5D4\uC9C4 \uC124\uC815 \uD615\uC2DD\uC774 \uC62C\uBC14\uB974\uC9C0 \uC54A\uC2B5\uB2C8\uB2E4.", "sd");
          return;
        }
        sdRaw = { ...body.sd };
        if ("sd_unload_grace_sec" in sdRaw && sdRaw.sd_unload_grace_sec !== void 0) {
          serverRaw.sd_unload_grace_sec = sdRaw.sd_unload_grace_sec;
          delete sdRaw.sd_unload_grace_sec;
        }
        if ("ontologyAdviceEnabled" in sdRaw && sdRaw.ontologyAdviceEnabled !== void 0) {
          serverRaw.ontologyAdviceEnabled = sdRaw.ontologyAdviceEnabled;
          delete sdRaw.ontologyAdviceEnabled;
        }
      }
      let llmRaw;
      if ("llm" in body && body.llm !== void 0) {
        if (!body.llm || typeof body.llm !== "object" || Array.isArray(body.llm)) {
          sendError(res, 400, "LLM \uC5D4\uC9C4 \uC124\uC815 \uD615\uC2DD\uC774 \uC62C\uBC14\uB974\uC9C0 \uC54A\uC2B5\uB2C8\uB2E4.", "llm");
          return;
        }
        llmRaw = { ...body.llm };
        if ("llm_idle_timeout_sec" in llmRaw && llmRaw.llm_idle_timeout_sec !== void 0) {
          serverRaw.llm_idle_timeout_sec = llmRaw.llm_idle_timeout_sec;
          delete llmRaw.llm_idle_timeout_sec;
        }
      }
      if (!llmModelId) {
        if (llmRaw && "llm_engine" in llmRaw && llmRaw.llm_engine !== void 0 && serverRaw.llm_engine === void 0) {
          serverRaw.llm_engine = llmRaw.llm_engine;
        } else if (serverRaw.llm_engine !== void 0) {
          llmRaw = { ...llmRaw ?? {}, llm_engine: serverRaw.llm_engine };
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
        sd: { ...ctx.presets.sd }
      };
      const warnings = [];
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
        const base = llmModelId ? nextPresets.llm[llmModelId] ?? nextPresets.llm_default : nextPresets.llm_default;
        const sanitized = sanitizeLlmPreset({ ...base, ...llmCheck.value }, base);
        const guarded = applyLlmSafetyGuards(sanitized);
        if (guarded.warnings.length > 0) warnings.push(...guarded.warnings);
        if (llmModelId) nextPresets.llm[llmModelId] = guarded.preset;
        else nextPresets.llm_default = guarded.preset;
        llmChanged = true;
      }
      if (srvCheck && srvCheck.ok && Object.keys(srvCheck.value).length > 0) {
        ctx.applyConfig(srvCheck.value);
        if (srvCheck.value.sd_unload_grace_sec !== void 0) sdChanged = true;
        if (srvCheck.value.llm_idle_timeout_sec !== void 0 || srvCheck.value.llm_engine !== void 0) {
          llmChanged = true;
        }
      }
      if (sdChanged || llmChanged) {
        ctx.applyPresets(nextPresets);
      }
      const impact = ctx.manager.notifyEngineSettingsUpdated({ sdChanged, llmChanged });
      let appliedMessage = "\uC124\uC815\uC774 \uC800\uC7A5\uB418\uC5C8\uC2B5\uB2C8\uB2E4.";
      if (sdChanged && llmChanged) {
        appliedMessage = impact.llmReloadOnNextRequest ? "\uC800\uC7A5\uB428 \u2014 \uB2E4\uC74C \uC774\uBBF8\uC9C0 \uC0DD\uC131 \uBC0F \uB2E4\uC74C \uB300\uD654 \uC694\uCCAD \uC2DC \uC0C8 \uC124\uC815\uC73C\uB85C \uB2E4\uC2DC \uBD88\uB7EC\uC635\uB2C8\uB2E4." : "\uC800\uC7A5\uB428 \u2014 \uB2E4\uC74C \uC774\uBBF8\uC9C0 \uC0DD\uC131 \uBC0F \uB300\uD654 \uB85C\uB4DC\uBD80\uD130 \uC801\uC6A9\uB429\uB2C8\uB2E4.";
      } else if (sdChanged) {
        appliedMessage = "\uC800\uC7A5\uB428 \u2014 \uB2E4\uC74C \uC774\uBBF8\uC9C0 \uC0DD\uC131\uBD80\uD130 \uC801\uC6A9\uB429\uB2C8\uB2E4.";
      } else if (llmChanged) {
        appliedMessage = impact.llmReloadOnNextRequest ? "\uC800\uC7A5\uB428 \u2014 \uB2E4\uC74C \uB300\uD654 \uC694\uCCAD \uC2DC \uC0C8 \uC124\uC815\uC73C\uB85C LLM\uC744 \uB2E4\uC2DC \uBD88\uB7EC\uC635\uB2C8\uB2E4." : "\uC800\uC7A5\uB428 \u2014 \uB2E4\uC74C \uB300\uD654 \uB85C\uB4DC\uBD80\uD130 \uC801\uC6A9\uB429\uB2C8\uB2E4.";
      }
      sendJson(res, 200, buildPayload(sdModelId, llmModelId, { warnings, ...impact, appliedMessage }));
      return;
    }
  }
  if (method === "POST" && p === "/api/engine/unload") {
    await ctx.manager.unloadAll();
    sendJson(res, 200, { ok: true, ...ctx.manager.snapshot() });
    return;
  }
  if (method === "POST" && (p === "/api/engine/bmoe/reset-plan" || p === "/api/bmoe/reset-plan")) {
    const result = await ctx.manager.resetBmoePlan();
    sendJson(res, 200, result);
    return;
  }
  if (method === "GET" && p === "/api/engine/logs") {
    const limit = Number(url.searchParams.get("limit") || 120);
    const safeLimit = Number.isFinite(limit) ? limit : 120;
    const scope = (url.searchParams.get("scope") || "").trim().toLowerCase();
    const logs = ctx.manager.getLlmLogs(safeLimit);
    const sdLogs = ctx.manager.getSdLogs(safeLimit);
    const serverLogs = ctx.getRecentServerLogs(safeLimit);
    sendJson(res, 200, {
      ok: true,
      state: ctx.manager.state,
      stateLabel: STATE_LABELS[ctx.manager.state],
      ...logs,
      ...scope === "sd" ? { lines: sdLogs.lines } : {},
      ...scope === "all" ? { lines: [...serverLogs, ...sdLogs.lines, ...logs.lines].slice(-safeLimit) } : {},
      sdLogs: sdLogs.lines,
      serverLogs
    });
    return;
  }
  if (method === "GET" && p === "/api/sd/logs") {
    const limit = Number(url.searchParams.get("limit") || 120);
    const safeLimit = Number.isFinite(limit) ? limit : 120;
    const sdLogs = ctx.manager.getSdLogs(safeLimit);
    const serverLogs = ctx.getRecentServerLogs(safeLimit);
    sendJson(res, 200, {
      ok: true,
      state: ctx.manager.state,
      stateLabel: STATE_LABELS[ctx.manager.state],
      ...sdLogs,
      serverLogs
    });
    return;
  }
  if (p === "/api/runtime") {
    sendJson(res, 200, {
      runtime: { ...ctx.runtime, manifest: ctx.runtime.manifest },
      install: { ...installState }
    });
    return;
  }
  if (method === "POST" && (p === "/api/runtime/ensure" || p === "/api/runtime/ensure-bmoe")) {
    if (installState.running) {
      sendJson(res, 202, { ok: true, install: { ...installState } });
      return;
    }
    const body = await readJson(req).catch(() => ({}));
    const wantBmoe = p === "/api/runtime/ensure-bmoe" || body.target === "bmoe";
    const job = wantBmoe ? ensureBmoeRuntimeBinary(ctx.config.runtime_dir, ctx.gpu.backend, { force: body.force === true }) : ensureRuntimeBinaries(ctx.config.runtime_dir, ctx.gpu.backend, { force: body.force === true });
    void job.then(() => ctx.refreshRuntime()).catch((e) => ctx.logger(`\uB7F0\uD0C0\uC784 \uC900\uBE44 \uC2E4\uD328: ${e instanceof Error ? e.message : String(e)}`));
    sendJson(res, 202, { ok: true, install: { ...installState, running: true } });
    return;
  }
  if (method === "GET" && p === "/api/update/status") {
    sendJson(res, 200, {
      ok: true,
      update: ctx.updater.getStatus(),
      activeWork: ctx.manager.getActiveWorkStatus(),
      preservedPaths: [...UPDATE_PRESERVED_PATHS]
    });
    return;
  }
  if (method === "POST" && p === "/api/update/check") {
    const update = await ctx.updater.check();
    sendJson(res, 200, {
      ok: update.status !== "error",
      update,
      activeWork: ctx.manager.getActiveWorkStatus(),
      preservedPaths: [...UPDATE_PRESERVED_PATHS]
    });
    return;
  }
  if (method === "POST" && p === "/api/update/download") {
    const body = await readJson(req).catch(() => ({}));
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
          type: "conflict_error",
          code: "ENGINE_BUSY"
        }
      });
      return;
    }
    const update = ctx.updater.startDownload({
      autoApply,
      onReady: autoApply ? () => {
        const latestWork = ctx.manager.getActiveWorkStatus();
        if (latestWork.busy) {
          ctx.updater.markDeferredForBusy(latestWork.reason);
          ctx.logger(`\uC790\uB3D9 \uC5C5\uB370\uC774\uD2B8 \uC801\uC6A9 \uBCF4\uB958: ${latestWork.reason}`);
          return;
        }
        void ctx.updater.apply({
          unloadAll: () => ctx.manager.unloadAll(),
          shutdownServer: ctx.requestShutdown
        }).catch((e) => ctx.logger(`\uC790\uB3D9 \uC5C5\uB370\uC774\uD2B8 \uC801\uC6A9 \uC2E4\uD328: ${e instanceof Error ? e.message : String(e)}`));
      } : void 0
    });
    sendJson(res, 202, {
      ok: true,
      update,
      activeWork,
      preservedPaths: [...UPDATE_PRESERVED_PATHS]
    });
    return;
  }
  if (method === "POST" && p === "/api/update/apply") {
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
          type: "conflict_error",
          code: "ENGINE_BUSY"
        }
      });
      return;
    }
    try {
      const update = await ctx.updater.apply({
        unloadAll: () => ctx.manager.unloadAll(),
        shutdownServer: ctx.requestShutdown
      });
      sendJson(res, 202, {
        ok: true,
        update,
        activeWork,
        preservedPaths: [...UPDATE_PRESERVED_PATHS]
      });
    } catch (err) {
      throw new HttpError(400, err instanceof Error ? err.message : String(err));
    }
    return;
  }
  if (method === "GET" && p === "/v1/models") {
    const llms = ctx.getModelsCatalog(false).models.filter((m) => m.category === "llm").map(toPublic);
    const seenIds = /* @__PURE__ */ new Set();
    const modelData = [];
    for (const m of llms) {
      seenIds.add(m.id);
      modelData.push({
        id: m.id,
        object: "model",
        created: Math.floor(m.modifiedAt / 1e3),
        owned_by: "rona-pc-server",
        name: m.displayName,
        filename: m.filename,
        size: m.sizeBytes,
        is_moe: Boolean(m.gguf?.isMoe),
        expert_count: m.gguf?.expertCount ?? 0,
        architecture: m.gguf?.architecture ?? ""
      });
    }
    const embeddingModels = listInstalledEmbeddingModels(ctx.config);
    for (const em of embeddingModels) {
      if (seenIds.has(em.id)) continue;
      seenIds.add(em.id);
      modelData.push({
        id: em.id,
        object: "model",
        created: Math.floor(em.modifiedAt / 1e3),
        owned_by: "rona-pc-server",
        name: em.displayName,
        filename: em.filename,
        size: em.sizeBytes,
        capability: "embedding",
        is_embedding: true,
        pooling: em.pooling,
        dimensions: em.dimensions
      });
    }
    sendJson(res, 200, {
      object: "list",
      data: modelData
    });
    return;
  }
  if (method === "POST" && p === "/v1/embeddings") {
    const body = await readJson(req);
    const rawInput = body.input;
    const isValidInput = typeof rawInput === "string" || Array.isArray(rawInput) && rawInput.length > 0 && rawInput.every((item) => typeof item === "string");
    if (!isValidInput || typeof rawInput === "string" && rawInput.length === 0) {
      sendError(res, 400, "\uC784\uBCA0\uB529 \uC694\uCCAD\uC758 input \uD544\uB4DC\uB294 \uBE44\uC5B4 \uC788\uC9C0 \uC54A\uC740 \uBB38\uC790\uC5F4 \uB610\uB294 \uBB38\uC790\uC5F4 \uBC30\uC5F4\uC774\uC5B4\uC57C \uD569\uB2C8\uB2E4.", "input");
      return;
    }
    const rawRole = pickString(body, "input_role", "inputRole");
    const inputRole = rawRole === "query" || rawRole === "document" ? rawRole : void 0;
    const rawFormat = pickString(body, "encoding_format", "encodingFormat");
    const encodingFormat = rawFormat === "base64" ? "base64" : rawFormat === "float" ? "float" : void 0;
    try {
      const result = await runEmbeddings(
        ctx.config,
        ctx.runtime,
        {
          model: pickString(body, "model"),
          input: rawInput,
          encodingFormat,
          inputRole
        },
        ctx.logger
      );
      sendJson(res, 200, result);
    } catch (err) {
      if (err instanceof EmbeddingRuntimeError) {
        sendError(res, err.status, err.message, void 0, err.code);
      } else {
        sendError(res, 500, err instanceof Error ? err.message : String(err));
      }
    }
    return;
  }
  if (method === "POST" && p === "/v1/chat/completions") {
    await handleChat(ctx, req, res);
    return;
  }
  if (method === "POST" && p === "/api/llm/preload") {
    const body = await readJson(req);
    const modelRef = typeof body.model === "string" && body.model.trim() ? body.model.trim() : void 0;
    const result = await ctx.manager.preloadLlm(modelRef);
    sendJson(res, 200, result);
    return;
  }
  if (method === "POST" && p === "/api/sd/generate") {
    const body = await readJson(req);
    const job = ctx.manager.createSdJob(normalizeSdBody(body));
    sendJson(res, 202, { id: job.id, job });
    return;
  }
  if (method === "POST" && p === "/api/sd/upscale") {
    const body = await readJson(req);
    const clientAbort = new AbortController();
    res.on("close", () => {
      if (!res.writableEnded) clientAbort.abort();
    });
    const upReq = {
      image: pickString(body, "image", "image_b64", "dataUrl") || "",
      upscaler_model: pickString(body, "upscaler_model", "upscalerModel", "upscaler", "model"),
      upscale_factor: pickNumber(body, "upscale_factor", "upscaleFactor", "scale"),
      repeats: pickNumber(body, "repeats"),
      tile_size: pickNumber(body, "tile_size", "tileSize"),
      sd: body.sd && typeof body.sd === "object" ? body.sd : void 0
    };
    const result = await ctx.manager.upscaleImage(upReq, clientAbort.signal);
    sendJson(res, 200, result);
    return;
  }
  if (method === "POST" && p === "/api/sd/convert") {
    const body = await readJson(req);
    try {
      const job = ctx.sdConverter.startConversion({
        modelId: pickString(body, "modelId", "id"),
        modelRef: pickString(body, "modelRef", "model", "modelPath", "relativePath", "fileName"),
        weightType: pickString(body, "weightType", "weight_type", "grade", "quant") || "q8_0",
        deleteSource: pickBool(body, "deleteSource", "delete_source") === true,
        overwrite: pickBool(body, "overwrite") === true,
        tensorTypeRules: pickString(body, "tensorTypeRules", "tensor_type_rules"),
        threads: pickNumber(body, "threads", "cpuThreads")
      });
      sendJson(res, 202, { ok: true, id: job.id, job });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "GGUF \uC591\uC790\uD654 \uBCC0\uD658\uC744 \uC2DC\uC791\uD558\uC9C0 \uBABB\uD588\uC2B5\uB2C8\uB2E4.";
      const status = /이미 다른 체크포인트/.test(msg) ? 409 : /sd-cli/.test(msg) ? 503 : /찾지 못했습니다|찾을 수 없습니다/.test(msg) ? 404 : 400;
      sendError(res, status, msg);
    }
    return;
  }
  if (method === "GET" && p === "/api/sd/convert/status") {
    const jobId = url.searchParams.get("id") || void 0;
    sendJson(res, 200, { ok: true, ...ctx.sdConverter.getStatus(jobId) });
    return;
  }
  if (method === "POST" && p === "/api/sd/convert/cancel") {
    const body = await readJson(req).catch(() => ({}));
    const jobId = pickString(body, "id", "jobId");
    const result = await ctx.sdConverter.cancelConversion(jobId);
    sendJson(res, 200, result);
    return;
  }
  const sdConvJobMatch = p.match(/^\/api\/sd\/convert\/jobs\/([^/]+)(\/cancel)?$/);
  if (sdConvJobMatch) {
    const jobId = decodeURIComponent(sdConvJobMatch[1]);
    if (sdConvJobMatch[2] === "/cancel" && method === "POST") {
      const result = await ctx.sdConverter.cancelConversion(jobId);
      sendJson(res, 200, result);
      return;
    }
    if (!sdConvJobMatch[2] && method === "GET") {
      const st = ctx.sdConverter.getStatus(jobId);
      if (!st.job) {
        sendError(res, 404, "\uBCC0\uD658 \uC791\uC5C5\uC744 \uCC3E\uC744 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4.");
        return;
      }
      sendJson(res, 200, { ok: true, ...st });
      return;
    }
  }
  if (method === "GET" && p === "/api/mobile-node/status") {
    const mobileCfg = sanitizeMobileNodeConfig(ctx.config.mobileNode, defaultMobileNodeConfig());
    const pingAbort = new AbortController();
    const onClose = () => {
      if (!res.writableEnded) pingAbort.abort();
    };
    res.on("close", onClose);
    const ping = mobileCfg.baseUrl ? await pingMobileNode(mobileCfg, { timeoutMs: 3500, signal: pingAbort.signal }).finally(() => {
      res.off("close", onClose);
    }) : { ok: false, reachable: false, latencyMs: 0, baseUrl: "", error: "\uBAA8\uBC14\uC77C \uB178\uB4DC \uC8FC\uC18C\uAC00 \uC124\uC815\uB418\uC5B4 \uC788\uC9C0 \uC54A\uC2B5\uB2C8\uB2E4." };
    if (!mobileCfg.baseUrl) res.off("close", onClose);
    if (res.writableEnded || res.destroyed) return;
    sendJson(res, 200, {
      ok: true,
      config: {
        enabled: mobileCfg.enabled,
        baseUrl: mobileCfg.baseUrl,
        label: mobileCfg.label,
        preferMobileAiCore: mobileCfg.preferMobileAiCore,
        hasToken: Boolean(mobileCfg.token)
      },
      ping,
      auxiliary: sanitizeAuxiliaryConfig(ctx.config.auxiliary, defaultAuxiliaryConfig())
    });
    return;
  }
  if (method === "POST" && p === "/api/mobile-node/config") {
    const body = await readJson(req);
    const prevMobile = sanitizeMobileNodeConfig(ctx.config.mobileNode, defaultMobileNodeConfig());
    const nextMobile = sanitizeMobileNodeConfig(
      {
        ...prevMobile,
        ...body.mobileNode && typeof body.mobileNode === "object" ? body.mobileNode : body
      },
      prevMobile
    );
    const patch = { mobileNode: nextMobile };
    if (body.auxiliary && typeof body.auxiliary === "object") {
      const prevAux = sanitizeAuxiliaryConfig(ctx.config.auxiliary, defaultAuxiliaryConfig());
      patch.auxiliary = sanitizeAuxiliaryConfig(body.auxiliary, prevAux);
    }
    if (body.audio && typeof body.audio === "object") {
      const prevAudio = sanitizeAudioConfig(ctx.config.audio, defaultAudioConfig());
      patch.audio = sanitizeAudioConfig(body.audio, prevAudio);
    }
    ctx.applyConfig(patch);
    const ping = nextMobile.baseUrl ? await pingMobileNode(nextMobile, { timeoutMs: 5e3 }) : { ok: false, reachable: false, latencyMs: 0, baseUrl: "" };
    sendJson(res, 200, {
      ok: true,
      config: {
        enabled: nextMobile.enabled,
        baseUrl: nextMobile.baseUrl,
        label: nextMobile.label,
        preferMobileAiCore: nextMobile.preferMobileAiCore,
        hasToken: Boolean(nextMobile.token)
      },
      ping,
      auxiliary: ctx.config.auxiliary,
      audio: ctx.config.audio
    });
    return;
  }
  if (method === "GET" && p === "/api/mobile-node/models") {
    const data = await fetchMobileNodeModels(ctx.config.mobileNode);
    sendJson(res, 200, data);
    return;
  }
  if (method === "POST" && p === "/api/mobile-node/llm/chat") {
    const body = await readJson(req);
    const clientAbort = new AbortController();
    res.on("close", () => {
      if (!res.writableEnded) clientAbort.abort();
    });
    await proxyMobileNodeLlmChat(ctx.config.mobileNode, body, res, clientAbort.signal);
    return;
  }
  if (method === "POST" && p === "/api/mobile-node/aicore/generate") {
    const body = await readJson(req);
    const clientAbort = new AbortController();
    res.on("close", () => {
      if (!res.writableEnded) clientAbort.abort();
    });
    const data = await generateMobileNodeAiCore(ctx.config.mobileNode, body, { signal: clientAbort.signal });
    sendJson(res, 200, data);
    return;
  }
  if (method === "POST" && p === "/api/mobile-node/sd/generate") {
    const body = await readJson(req);
    const clientAbort = new AbortController();
    res.on("close", () => {
      if (!res.writableEnded) clientAbort.abort();
    });
    const data = await generateMobileNodeSd(ctx.config.mobileNode, body, { signal: clientAbort.signal });
    sendJson(res, 200, data);
    return;
  }
  if (method === "POST" && p === "/api/mobile-node/sd/upscale") {
    const body = await readJson(req);
    const clientAbort = new AbortController();
    res.on("close", () => {
      if (!res.writableEnded) clientAbort.abort();
    });
    const data = await upscaleMobileNodeSd(ctx.config.mobileNode, body, { signal: clientAbort.signal });
    sendJson(res, 200, data);
    return;
  }
  if (method === "POST" && p === "/api/mobile-node/cancel") {
    const data = await cancelMobileNode(ctx.config.mobileNode);
    sendJson(res, 200, data);
    return;
  }
  if (method === "POST" && p === "/api/auxiliary/generate") {
    const body = await readJson(req);
    const auxCfg = sanitizeAuxiliaryConfig(ctx.config.auxiliary, defaultAuxiliaryConfig());
    const mobileCfg = sanitizeMobileNodeConfig(ctx.config.mobileNode, defaultMobileNodeConfig());
    const reqMode = pickString(body, "mode");
    const effMode = reqMode === "local_cuda" || reqMode === "mobile_node" || reqMode === "same_as_main" ? reqMode : auxCfg.mode;
    const clientAbort = new AbortController();
    res.on("close", () => {
      if (!res.writableEnded) clientAbort.abort();
    });
    let fallbackFrom;
    if (effMode === "mobile_node" && mobileCfg.enabled && mobileCfg.baseUrl && mobileCfg.preferMobileAiCore) {
      try {
        const aiCoreRes = await generateMobileNodeAiCore(mobileCfg, body, {
          signal: clientAbort.signal,
          timeoutMs: 9e4
        });
        sendJson(res, 200, {
          ok: true,
          provider: "mobile_aicore",
          text: typeof aiCoreRes.text === "string" ? aiCoreRes.text : "",
          thinking: typeof aiCoreRes.thinking === "string" ? aiCoreRes.thinking : "",
          model: typeof aiCoreRes.model === "string" ? aiCoreRes.model : "mobile-aicore"
        });
        return;
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") {
          if (!res.writableEnded) res.end();
          return;
        }
        fallbackFrom = err instanceof Error ? err.message : String(err);
        ctx.logger(`\uBAA8\uBC14\uC77C AI Core \uC704\uC784 \uC2E4\uD328\uB85C PC \uB85C\uCEEC CUDA LLM\uC73C\uB85C \uD3F4\uBC31\uD569\uB2C8\uB2E4: ${fallbackFrom}`);
      }
    }
    const rawMsgs = Array.isArray(body.messages) ? body.messages : [];
    const messages = [];
    const sys = pickString(body, "systemInstruction", "system");
    if (sys) messages.push({ role: "system", content: sys });
    for (const m of rawMsgs) {
      if (m && typeof m.role === "string" && typeof m.content === "string") {
        messages.push({ role: m.role, content: m.content });
      }
    }
    const prompt = pickString(body, "prompt");
    if (messages.length === 0 && prompt) {
      messages.push({ role: "user", content: prompt });
    }
    if (messages.length === 0) {
      sendError(res, 400, "\uBCF4\uC870 \uC791\uC5C5\uC5D0 \uC804\uB2EC\uD560 \uBA54\uC2DC\uC9C0 \uB610\uB294 \uD504\uB86C\uD504\uD2B8\uAC00 \uBE44\uC5B4 \uC788\uC2B5\uB2C8\uB2E4.");
      return;
    }
    const modelRef = effMode === "local_cuda" ? pickString(body, "model", "modelId") || auxCfg.modelId || void 0 : pickString(body, "model", "modelId") || void 0;
    await ctx.manager.withLlm({ modelRef, signal: clientAbort.signal }, async ({ port, preset, model, signal, engineKind }) => {
      const chatPayload = mergeSamplingBody(
        {
          model: model.displayName,
          messages,
          stream: false,
          ...typeof body.temperature === "number" ? { temperature: body.temperature } : {},
          ...typeof body.max_tokens === "number" ? { max_tokens: body.max_tokens } : typeof body.maxOutputTokens === "number" ? { max_tokens: body.maxOutputTokens } : {},
          ...body.jsonMode === true ? { response_format: { type: "json_object" } } : {}
        },
        preset,
        { engineKind }
      );
      const dataBuf = Buffer.from(JSON.stringify(chatPayload), "utf8");
      const llmJson = await new Promise((resolve, reject) => {
        const up = http3.request(
          {
            host: "127.0.0.1",
            port,
            method: "POST",
            path: "/v1/chat/completions",
            agent: false,
            headers: { "Content-Type": "application/json", "Content-Length": dataBuf.length }
          },
          (upRes) => {
            const chunks = [];
            upRes.on("data", (c) => chunks.push(c));
            upRes.on("end", () => {
              const rawText = Buffer.concat(chunks).toString("utf8");
              const code = upRes.statusCode || 502;
              if (code < 200 || code >= 300) {
                const detail = rawText.trim().slice(0, 200);
                reject(
                  new HttpError(
                    code,
                    detail ? `\uBCF4\uC870 LLM \uC2E4\uD589 \uC624\uB958(${describeHttpStatusKo(code)}): ${detail}` : `\uBCF4\uC870 LLM \uC2E4\uD589 \uC624\uB958: ${describeHttpStatusKo(code)}.`
                  )
                );
                return;
              }
              try {
                resolve(JSON.parse(rawText));
              } catch {
                reject(new HttpError(502, "\uBCF4\uC870 LLM \uC751\uB2F5 JSON\uC744 \uD574\uC11D\uD558\uC9C0 \uBABB\uD588\uC2B5\uB2C8\uB2E4."));
              }
            });
            upRes.on("error", reject);
          }
        );
        const onAbort = () => up.destroy(new DOMException("Aborted", "AbortError"));
        signal.addEventListener("abort", onAbort, { once: true });
        up.on("error", (e) => {
          signal.removeEventListener("abort", onAbort);
          reject(e);
        });
        up.on("close", () => signal.removeEventListener("abort", onAbort));
        up.write(dataBuf);
        up.end();
      });
      const choices = Array.isArray(llmJson.choices) ? llmJson.choices : [];
      const firstMsg = choices[0]?.message && typeof choices[0].message === "object" ? choices[0].message : {};
      sendJson(res, 200, {
        ok: true,
        provider: "pc_local_cuda",
        text: typeof firstMsg.content === "string" ? firstMsg.content : "",
        thinking: typeof firstMsg.reasoning_content === "string" ? firstMsg.reasoning_content : "",
        model: model.displayName,
        ...fallbackFrom ? { fallbackFrom } : {}
      });
    });
    return;
  }
  if (method === "POST" && p === "/api/image/proxy") {
    const body = await readJson(req);
    const proxied = await executeImageProxyRequest(body);
    sendJson(res, proxied.status, proxied.json);
    return;
  }
  if (method === "POST" && p === "/api/hub/proxy") {
    const body = await readJson(req);
    const proxied = await executeExternalHttpFetch(body);
    sendJson(res, proxied.status || 200, proxied);
    return;
  }
  if (method === "POST" && p === "/api/tools/web-search") {
    const body = await readJson(req);
    const query = typeof body.query === "string" ? body.query : "";
    const maxResults = pickNumber(body, "maxResults", "max_results");
    const abortCtrl = new AbortController();
    res.on("close", () => {
      if (!res.writableEnded) abortCtrl.abort();
    });
    try {
      const result = await executeWebSearch({ query, maxResults, signal: abortCtrl.signal });
      sendJson(res, 200, result);
    } catch (err) {
      if (err instanceof WebSearchToolError) {
        sendError(res, err.status, err.message, void 0, err.code);
      } else {
        sendError(res, 502, err instanceof Error ? err.message : String(err));
      }
    }
    return;
  }
  if (method === "POST" && p === "/api/tools/web-read") {
    const body = await readJson(req);
    const targetUrl = typeof body.url === "string" ? body.url : "";
    const maxChars = pickNumber(body, "maxChars", "max_chars");
    const abortCtrl = new AbortController();
    res.on("close", () => {
      if (!res.writableEnded) abortCtrl.abort();
    });
    try {
      const result = await executeWebRead({ url: targetUrl, maxChars, signal: abortCtrl.signal });
      sendJson(res, 200, result);
    } catch (err) {
      if (err instanceof WebSearchToolError) {
        sendError(res, err.status, err.message, void 0, err.code);
      } else {
        sendError(res, 400, err instanceof Error ? err.message : String(err));
      }
    }
    return;
  }
  if (method === "GET" && p === "/api/sync/status") {
    const syncCfg = sanitizeSyncConfig(ctx.config.sync, defaultSyncConfig());
    sendJson(res, 200, {
      ...ctx.syncStore.getStatus(),
      config: syncCfg
    });
    return;
  }
  if (method === "POST" && p === "/api/sync/pull") {
    const body = await readJson(req);
    const sinceCursor = pickNumber(body, "sinceCursor", "since_cursor") ?? 0;
    const namespaces = Array.isArray(body.namespaces) ? body.namespaces.filter(isValidSyncNamespace) : void 0;
    sendJson(res, 200, ctx.syncStore.pull({ sinceCursor, namespaces }));
    return;
  }
  if (method === "POST" && p === "/api/sync/push") {
    const body = await readJson(req, SYNC_MAX_JSON_BODY);
    const deviceId = pickString(body, "deviceId", "device_id") || "unknown";
    const changes = Array.isArray(body.changes) ? body.changes : [];
    const result = ctx.syncStore.push(deviceId, changes);
    sendJson(res, 200, result);
    return;
  }
  if (method === "GET" && p === "/api/sync/events") {
    const reg = sseRegistry ?? getSseRegistry(null);
    req.socket?.setTimeout?.(0);
    req.socket?.setNoDelay?.(true);
    req.socket?.setKeepAlive?.(true, 15e3);
    writeSseHeaders(res);
    res.flushHeaders?.();
    const st = ctx.syncStore.getStatus();
    let cleaned = false;
    let heartbeat = null;
    let unsub = null;
    const handle = {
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
        req.off("close", handle.cleanup);
        req.off("aborted", handle.cleanup);
        req.off("error", handle.cleanup);
        res.off("close", handle.cleanup);
        res.off("error", handle.cleanup);
        res.off("finish", handle.cleanup);
      }
    };
    registerSseClient(reg.syncClients, MAX_SYNC_SSE_CONNECTIONS, handle);
    if (!safeSseWrite(res, `event: ready
data: ${JSON.stringify({ cursor: st.cursor, lastUpdatedAt: st.lastUpdatedAt })}

`, handle.cleanup)) {
      return;
    }
    unsub = ctx.syncStore.subscribe((ev) => {
      safeSseWrite(res, `event: sync
data: ${JSON.stringify(ev)}

`, handle.cleanup);
    });
    heartbeat = setInterval(() => {
      safeSseWrite(res, ": ping\n\n", handle.cleanup);
    }, 25e3);
    heartbeat.unref?.();
    req.on("close", handle.cleanup);
    req.on("aborted", handle.cleanup);
    req.on("error", handle.cleanup);
    res.on("close", handle.cleanup);
    res.on("error", handle.cleanup);
    res.on("finish", handle.cleanup);
    return;
  }
  const blobMatch = p.match(/^\/api\/sync\/blobs\/([a-fA-F0-9]{64})$/);
  if (blobMatch) {
    const sha256 = blobMatch[1].toLowerCase();
    if (!isValidBlobHash(sha256)) {
      sendError(res, 400, "\uC62C\uBC14\uB974\uC9C0 \uC54A\uC740 SHA-256 \uD574\uC2DC\uC785\uB2C8\uB2E4.");
      return;
    }
    if (method === "HEAD") {
      const info = ctx.syncStore.hasBlob(sha256);
      if (!info.exists) {
        res.writeHead(404);
        res.end();
        return;
      }
      res.writeHead(200, { "Content-Length": info.sizeBytes, "Cache-Control": "public, max-age=31536000, immutable" });
      res.end();
      return;
    }
    if (method === "GET") {
      const opened = ctx.syncStore.openBlobReadStream(sha256);
      if (!opened) {
        sendError(res, 404, "\uC694\uCCAD\uD55C \uBC14\uC774\uB108\uB9AC \uC560\uC14B\uC744 \uCC3E\uC744 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4.");
        return;
      }
      res.writeHead(200, {
        "Content-Type": opened.mimeType,
        "Content-Length": opened.sizeBytes,
        "Cache-Control": "public, max-age=31536000, immutable",
        "Cross-Origin-Resource-Policy": "cross-origin"
      });
      const cleanupStream = () => {
        if (!opened.stream.destroyed) opened.stream.destroy();
      };
      req.on("close", cleanupStream);
      opened.stream.on("error", () => {
        cleanupStream();
        if (!res.writableEnded) res.end();
      });
      opened.stream.pipe(res);
      return;
    }
    if (method === "PUT") {
      const rawContentType = String(req.headers["content-type"] || "application/octet-stream").trim();
      if (/^application\/json\b/i.test(rawContentType)) {
        const rawBuf = await readBody(req, SYNC_MAX_JSON_BODY, STREAM_BODY_IDLE_TIMEOUT_MS);
        let parsed;
        try {
          parsed = JSON.parse(rawBuf.toString("utf8"));
        } catch {
          sendError(res, 400, "JSON \uBC14\uC774\uB108\uB9AC \uC5C5\uB85C\uB4DC \uBCF8\uBB38\uC774 \uC62C\uBC14\uB974\uC9C0 \uC54A\uC2B5\uB2C8\uB2E4.");
          return;
        }
        const b64 = typeof parsed.base64 === "string" ? parsed.base64.trim() : "";
        if (!b64) {
          sendError(res, 400, "base64 \uD544\uB4DC\uAC00 \uBE44\uC5B4 \uC788\uC2B5\uB2C8\uB2E4.");
          return;
        }
        const payloadBuf = Buffer.from(b64, "base64");
        const mimeType2 = typeof parsed.mimeType === "string" && parsed.mimeType.trim() ? parsed.mimeType.trim() : "application/octet-stream";
        try {
          const saved = ctx.syncStore.writeBlob(sha256, payloadBuf, mimeType2);
          sendJson(res, 200, saved);
        } catch (err) {
          sendError(res, 400, err instanceof Error ? err.message : String(err));
        }
        return;
      }
      const mimeType = rawContentType.split(";")[0]?.trim() || "application/octet-stream";
      try {
        const saved = await ctx.syncStore.writeBlobFromStream(sha256, req, mimeType);
        sendJson(res, 200, saved);
      } catch (err) {
        sendError(res, 400, err instanceof Error ? err.message : String(err));
      }
      return;
    }
  }
  const audioPath = p.startsWith("/v1/audio/") ? `/api/audio/${p.slice("/v1/audio/".length)}` : p;
  if (method === "GET" && audioPath === "/api/audio/status") {
    sendJson(
      res,
      200,
      getAudioStatus(ctx.config, { gpu: ctx.gpu, cpu: ctx.cpu, cuda: ctx.runtime.cuda })
    );
    return;
  }
  if (method === "PUT" && audioPath === "/api/audio/config") {
    const body = await readJson(req);
    const prevAudio = sanitizeAudioConfig(ctx.config.audio, defaultAudioConfig());
    const nextAudio = sanitizeAudioConfig(body, prevAudio);
    ctx.applyConfig({ audio: nextAudio });
    sendJson(res, 200, {
      ok: true,
      audio: ctx.config.audio,
      status: getAudioStatus(ctx.config, { gpu: ctx.gpu, cpu: ctx.cpu, cuda: ctx.runtime.cuda })
    });
    return;
  }
  if (method === "GET" && audioPath === "/api/audio/catalog") {
    sendJson(res, 200, getAudioCatalog(ctx.config));
    return;
  }
  if (method === "POST" && audioPath === "/api/audio/install") {
    const body = await readJson(req);
    const idsRaw = Array.isArray(body.ids) ? body.ids.filter((v) => typeof v === "string") : typeof body.id === "string" ? [body.id] : [];
    const result = startAudioArtifactInstall(ctx.config, idsRaw, {
      onComplete: (completedIds) => {
        const prevAudio = sanitizeAudioConfig(ctx.config.audio, defaultAudioConfig());
        const optimalAudio = buildOptimalPcAudioConfigForInstalledArtifacts(
          prevAudio,
          completedIds,
          ctx.config
        );
        ctx.applyConfig({ audio: optimalAudio });
      }
    });
    sendJson(res, result.accepted ? 202 : 400, result);
    return;
  }
  if (method === "GET" && audioPath === "/api/audio/install/status") {
    sendJson(res, 200, { ok: true, ...getAudioInstallStatus() });
    return;
  }
  if (method === "POST" && audioPath === "/api/audio/install/cancel") {
    sendJson(res, 200, { ok: true, ...cancelAudioInstall() });
    return;
  }
  const audioModelDeleteMatch = method === "DELETE" ? audioPath.match(/^\/api\/audio\/models\/([^/]+)$/) : null;
  if (audioModelDeleteMatch || method === "POST" && audioPath === "/api/audio/uninstall") {
    let targetIds = [];
    if (audioModelDeleteMatch) {
      targetIds = [decodeURIComponent(audioModelDeleteMatch[1])];
    } else {
      const body = await readJson(req);
      if (Array.isArray(body.ids)) {
        targetIds = body.ids.filter((v) => typeof v === "string" && v.trim().length > 0);
      } else if (typeof body.id === "string" && body.id.trim()) {
        targetIds = [body.id.trim()];
      } else if (typeof body.modelId === "string" && body.modelId.trim()) {
        targetIds = [body.modelId.trim()];
      }
    }
    if (targetIds.length === 0) {
      sendError(res, 400, "\uC0AD\uC81C\uD560 \uC74C\uC131 \uBAA8\uB378 ID\uAC00 \uD544\uC694\uD569\uB2C8\uB2E4.");
      return;
    }
    const env = { gpu: ctx.gpu, cpu: ctx.cpu, cuda: ctx.runtime.cuda };
    const results = [];
    let totalFreedBytes = 0;
    const removedAll = [];
    let anyFailed = false;
    let firstError = "";
    for (const id of targetIds) {
      const r = await uninstallAudioArtifact(ctx.config, id, env);
      results.push({ id: r.id, ok: r.ok, deleted: r.deleted, freedBytes: r.freedBytes, error: r.error });
      totalFreedBytes += r.freedBytes;
      removedAll.push(...r.removedPaths);
      if (!r.ok && !anyFailed) {
        anyFailed = true;
        firstError = r.error || "\uC74C\uC131 \uBAA8\uB378 \uC0AD\uC81C\uC5D0 \uC2E4\uD328\uD588\uC2B5\uB2C8\uB2E4.";
      }
    }
    if (removedAll.length > 0) {
      runtimeDirSizeCache.delete(ctx.config.runtime_dir);
      const prevAudio = sanitizeAudioConfig(ctx.config.audio, defaultAudioConfig());
      const nextAudio = { ...prevAudio };
      let audioChanged = false;
      for (const key of [
        "zonosBinaryDir",
        "zonosModelDir",
        "sherpaBinaryDir",
        "supertonicModelDir",
        "sttModelDir",
        "sileroVadModelPath",
        "whisperModelPath"
      ]) {
        if (nextAudio[key] && !existsSync19(nextAudio[key])) {
          nextAudio[key] = "";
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
        catalog
      });
      return;
    }
    sendJson(res, 200, {
      ok: !anyFailed,
      id: results.length === 1 ? results[0].id : void 0,
      deleted: removedAll.length > 0,
      freedBytes: totalFreedBytes,
      removedPaths: removedAll,
      results,
      ...firstError ? { error: firstError } : {},
      status,
      catalog
    });
    return;
  }
  if (method === "GET" && audioPath === "/api/audio/voices") {
    const store = new VoiceBankStore();
    sendJson(res, 200, { ok: true, folderPath: store.dir, voices: store.list() });
    return;
  }
  if (method === "POST" && audioPath === "/api/audio/voices/open-folder") {
    const dir = voicesDir();
    mkdirSync14(dir, { recursive: true });
    if (process.env.RONA_NO_OPEN_FOLDER === "1") {
      sendJson(res, 200, { ok: true, folderPath: dir });
      return;
    }
    try {
      if (ctx.openFolder) {
        const opened = await ctx.openFolder(dir);
        if (!opened.ok) {
          sendError(res, 500, opened.error || "\uBCF4\uC774\uC2A4 \uC800\uC7A5 \uD3F4\uB354\uB97C \uC5F4\uC9C0 \uBABB\uD588\uC2B5\uB2C8\uB2E4.");
          return;
        }
        sendJson(res, 200, { ok: true, folderPath: dir });
        return;
      }
      const cmd = process.platform === "win32" ? "explorer.exe" : process.platform === "darwin" ? "open" : "xdg-open";
      const child = spawn7(cmd, [dir], { detached: true, stdio: "ignore" });
      child.on("error", (err) => {
        ctx.logger(`\uD3F4\uB354 \uC5F4\uAE30 \uD504\uB85C\uC138\uC2A4 \uC2E4\uD589 \uC2E4\uD328: ${err.message}`);
      });
      child.unref();
      sendJson(res, 200, { ok: true, folderPath: dir });
    } catch (err) {
      sendError(res, 500, err instanceof Error ? err.message : String(err));
    }
    return;
  }
  if (method === "POST" && audioPath === "/api/audio/voices/import") {
    const body = await readJson(req);
    const audioBase64 = pickString(body, "audioBase64", "audio");
    if (!audioBase64) {
      sendError(res, 400, "\uB4F1\uB85D\uD560 \uC74C\uC131 \uB370\uC774\uD130(audioBase64)\uAC00 \uBE44\uC5B4 \uC788\uC2B5\uB2C8\uB2E4.");
      return;
    }
    try {
      const imported = await importVoiceIntoBank(ctx.config, {
        id: pickString(body, "id"),
        name: pickString(body, "name") || pickString(body, "fileName") || "\uD55C\uAD6D\uC5B4 \uBCF4\uC774\uC2A4",
        audioBase64,
        mimeType: pickString(body, "mimeType"),
        fileName: pickString(body, "fileName"),
        pcmSampleRate: pickNumber(body, "pcmSampleRate"),
        trimStartSec: pickNumber(body, "trimStartSec"),
        trimEndSec: pickNumber(body, "trimEndSec"),
        characterId: pickString(body, "characterId"),
        promptText: pickString(body, "promptText"),
        language: pickString(body, "language") || "ko",
        elevenLabsVoiceId: pickString(body, "elevenLabsVoiceId"),
        elevenLabsHistoryItemId: pickString(body, "elevenLabsHistoryItemId")
      });
      sendJson(res, 200, {
        ok: true,
        voice: imported.entry,
        savedFilePath: imported.entry.savedFilePath,
        conditioned: imported.conditioned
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
      sendError(res, 400, "\uC62C\uBC14\uB974\uC9C0 \uC54A\uC740 \uBCF4\uC774\uC2A4 ID\uC785\uB2C8\uB2E4.");
      return;
    }
    const store = new VoiceBankStore();
    if (subAction === "audio" && method === "GET") {
      const wavBuf = store.readAudioBuffer(voiceId);
      if (!wavBuf) {
        sendError(res, 404, "\uBCF4\uC774\uC2A4 \uC624\uB514\uC624 \uD30C\uC77C\uC744 \uCC3E\uC744 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4.");
        return;
      }
      res.writeHead(200, {
        "Content-Type": "audio/wav",
        "Content-Length": wavBuf.length,
        "Cache-Control": "no-store"
      });
      res.end(wavBuf);
      return;
    }
    if (!subAction && method === "PATCH") {
      const body = await readJson(req);
      const updated = store.update(voiceId, {
        ...typeof body.name === "string" ? { name: body.name } : {},
        ...typeof body.promptText === "string" ? { promptText: body.promptText } : {},
        ...typeof body.characterId === "string" ? { characterId: body.characterId } : {},
        ...typeof body.language === "string" ? { language: body.language } : {}
      });
      if (!updated) {
        sendError(res, 404, "\uD574\uB2F9 \uBCF4\uC774\uC2A4\uB97C \uCC3E\uC744 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4.");
        return;
      }
      sendJson(res, 200, { ok: true, voice: updated });
      return;
    }
    if (!subAction && method === "DELETE") {
      const removed = store.remove(voiceId);
      if (!removed) {
        sendError(res, 404, "\uD574\uB2F9 \uBCF4\uC774\uC2A4\uB97C \uCC3E\uC744 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4.");
        return;
      }
      sendJson(res, 200, { ok: true, id: voiceId });
      return;
    }
  }
  if (method === "POST" && audioPath === "/api/audio/elevenlabs/pull") {
    const body = await readJson(req);
    try {
      const imported = await pullElevenLabsToVoiceBank(ctx.config, {
        apiKey: pickString(body, "apiKey") || "",
        historyItemId: pickString(body, "historyItemId"),
        voiceId: pickString(body, "voiceId"),
        name: pickString(body, "name"),
        characterId: pickString(body, "characterId"),
        trimStartSec: pickNumber(body, "trimStartSec"),
        trimEndSec: pickNumber(body, "trimEndSec"),
        language: pickString(body, "language") || "ko"
      });
      sendJson(res, 200, {
        ok: true,
        voice: imported.entry,
        savedFilePath: imported.entry.savedFilePath,
        conditioned: imported.conditioned
      });
    } catch (err) {
      sendError(res, 400, err instanceof Error ? err.message : String(err));
    }
    return;
  }
  if (method === "POST" && audioPath === "/api/audio/stt") {
    const body = await readJson(req);
    const out = await runLocalStt(ctx.config, {
      audioBase64: pickString(body, "audioBase64", "audio"),
      mimeType: pickString(body, "mimeType"),
      language: pickString(body, "language") || "ko",
      provider: pickString(body, "provider")
    });
    sendJson(res, out.ok ? 200 : 400, out);
    return;
  }
  if (method === "POST" && audioPath === "/api/audio/voice-design") {
    const body = await readJson(req);
    const out = await runVoiceDesign(ctx.config, {
      description: pickString(body, "description", "instruct"),
      text: pickString(body, "text"),
      speed: pickNumber(body, "speed"),
      language: pickString(body, "language") || "ko"
    });
    sendJson(res, out.ok ? 200 : out.statusCode ?? 400, out);
    return;
  }
  if (method === "POST" && audioPath === "/api/audio/custom-voice") {
    const body = await readJson(req);
    const out = await runCustomVoice(ctx.config, {
      speaker: pickString(body, "speaker", "customSpeaker"),
      instruction: pickString(body, "instruction", "customInstruction", "instruct"),
      text: pickString(body, "text"),
      speed: pickNumber(body, "speed"),
      rate: pickNumber(body, "rate"),
      language: pickString(body, "language") || "ko",
      readNarration: pickBool(body, "readNarration")
    });
    sendJson(res, out.ok ? 200 : out.statusCode ?? 400, out);
    return;
  }
  if (method === "POST" && audioPath === "/api/audio/tts") {
    const body = await readJson(req);
    const out = await runLocalTts(ctx.config, {
      text: pickString(body, "text"),
      voice: pickString(body, "voice"),
      voiceId: pickString(body, "voiceId"),
      referenceAudioBase64: pickString(body, "referenceAudioBase64"),
      promptText: pickString(body, "promptText"),
      provider: pickString(body, "provider"),
      rate: pickNumber(body, "rate"),
      speed: pickNumber(body, "speed"),
      speakerId: pickNumber(body, "speakerId"),
      steps: pickNumber(body, "steps"),
      readNarration: pickBool(body, "readNarration"),
      language: pickString(body, "language") || "ko",
      emotion: pickString(body, "emotion"),
      emotionIntensity: pickNumber(body, "emotionIntensity"),
      prosodyPause: pickBool(body, "prosodyPause"),
      customSpeaker: pickString(body, "customSpeaker", "speaker"),
      customInstruction: pickString(body, "customInstruction", "instruction")
    });
    sendJson(res, out.ok ? 200 : out.statusCode ?? 400, out);
    return;
  }
  if (method === "GET" && p === "/api/embeddings/status") {
    sendJson(res, 200, getEmbeddingStatus(ctx.config, ctx.runtime));
    return;
  }
  if (method === "PUT" && p === "/api/embeddings/config") {
    const body = await readJson(req);
    const prevEmb = sanitizeEmbeddingConfig(ctx.config.embedding, defaultEmbeddingConfig());
    const nextEmb = sanitizeEmbeddingConfig(body, prevEmb);
    ctx.applyConfig({ embedding: nextEmb });
    sendJson(res, 200, { ok: true, embedding: ctx.config.embedding, status: getEmbeddingStatus(ctx.config, ctx.runtime) });
    return;
  }
  if (method === "GET" && p === "/api/embeddings/catalog") {
    sendJson(res, 200, getEmbeddingCatalog(ctx.config));
    return;
  }
  if (method === "POST" && p === "/api/embeddings/install") {
    const body = await readJson(req);
    const idsRaw = Array.isArray(body.ids) ? body.ids.filter((v) => typeof v === "string") : typeof body.id === "string" ? [body.id] : ["bge-m3-q8_0"];
    const result = startEmbeddingArtifactInstall(idsRaw);
    sendJson(res, result.accepted ? 202 : 400, result);
    return;
  }
  if (method === "GET" && p === "/api/embeddings/install/status") {
    sendJson(res, 200, { ok: true, ...getEmbeddingInstallStatus() });
    return;
  }
  if (method === "POST" && p === "/api/embeddings/install/cancel") {
    sendJson(res, 200, { ok: true, ...cancelEmbeddingInstall() });
    return;
  }
  if (method === "POST" && p === "/api/embeddings/unload") {
    await stopEmbeddingServer();
    sendJson(res, 200, { ok: true, running: false });
    return;
  }
  if (method === "POST" && p === "/api/rag/parse-document") {
    const body = await readJson(req);
    const fileName = pickString(body, "fileName", "filename", "name");
    const contentBase64 = pickString(body, "contentBase64", "base64", "data");
    const text = typeof body.text === "string" ? body.text : void 0;
    if (!fileName) {
      sendError(res, 400, "\uBB38\uC11C \uD30C\uC77C \uC774\uB984(fileName)\uC774 \uD544\uC694\uD569\uB2C8\uB2E4.", "fileName");
      return;
    }
    if (!contentBase64 && !text) {
      sendError(res, 400, "\uBB38\uC11C \uB370\uC774\uD130(contentBase64 \uB610\uB294 text)\uAC00 \uD544\uC694\uD569\uB2C8\uB2E4.", "contentBase64");
      return;
    }
    try {
      const parsed = parseKoreanDocument({
        fileName,
        mimeType: pickString(body, "mimeType", "mime_type"),
        contentBase64,
        text,
        chunkChars: pickNumber(body, "chunkChars", "chunk_chars"),
        overlapChars: pickNumber(body, "overlapChars", "overlap_chars")
      });
      if (!parsed.ok) {
        sendJson(res, 422, {
          ...parsed,
          error: {
            message: parsed.warning || "\uBB38\uC11C\uC5D0\uC11C \uD14D\uC2A4\uD2B8\uB97C \uCD94\uCD9C\uD558\uC9C0 \uBABB\uD588\uC2B5\uB2C8\uB2E4.",
            type: "unprocessable_document"
          }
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
      sendError(res, 404, "\uC791\uC5C5\uC744 \uCC3E\uC744 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4.");
      return;
    }
    const action = jobMatch[2];
    if (!action && method === "GET") {
      const lastPreviewRaw = url.searchParams.get("lastPreviewStep");
      const lastPreviewStep = lastPreviewRaw !== null && lastPreviewRaw.trim() !== "" && Number.isFinite(Number(lastPreviewRaw)) ? Math.trunc(Number(lastPreviewRaw)) : void 0;
      const snapJob = ctx.manager.getJobSnapshot(rec.job.id, { lastPreviewStep }) || rec.job;
      sendJson(res, 200, {
        ...snapJob,
        stageLabels: SD_STAGE_LABELS,
        engineState: ctx.manager.state,
        engineStateLabel: STATE_LABELS[ctx.manager.state]
      });
      return;
    }
    if (action === "events" && method === "GET") {
      const reg = sseRegistry ?? getSseRegistry(null);
      req.socket?.setTimeout?.(0);
      req.socket?.setNoDelay?.(true);
      req.socket?.setKeepAlive?.(true, 15e3);
      writeSseHeaders(res);
      res.flushHeaders?.();
      let lastSentPreviewStep = -1;
      let cleaned = false;
      let ticker = null;
      const onJob = (updated) => {
        if (updated && updated.id === rec.job.id) writeSnapshot();
      };
      const handle = {
        res,
        cleanup: () => {
          if (cleaned) return;
          cleaned = true;
          if (ticker) {
            clearInterval(ticker);
            ticker = null;
          }
          ctx.manager.off("job", onJob);
          reg.jobClients.delete(handle);
          req.off("close", handle.cleanup);
          req.off("aborted", handle.cleanup);
          req.off("error", handle.cleanup);
          res.off("close", handle.cleanup);
          res.off("error", handle.cleanup);
          res.off("finish", handle.cleanup);
        }
      };
      const writeSnapshot = () => {
        if (cleaned || res.writableEnded || res.destroyed) {
          handle.cleanup();
          return;
        }
        const snapJob = ctx.manager.getJobSnapshot(rec.job.id, { lastPreviewStep: lastSentPreviewStep }) || rec.job;
        if (snapJob.previewDataUrl && typeof snapJob.previewStep === "number" && snapJob.previewStep >= 0) {
          lastSentPreviewStep = snapJob.previewStep;
        }
        const wrote = safeSseWrite(
          res,
          `event: job
data: ${JSON.stringify({
            ...snapJob,
            stageLabels: SD_STAGE_LABELS,
            engineState: ctx.manager.state,
            engineStateLabel: STATE_LABELS[ctx.manager.state]
          })}

`,
          handle.cleanup
        );
        if (!wrote) return;
        if (snapJob.status === "done" || snapJob.status === "error" || snapJob.status === "cancelled") {
          handle.cleanup();
          if (!res.writableEnded) res.end();
        }
      };
      registerSseClient(reg.jobClients, MAX_JOB_SSE_CONNECTIONS, handle);
      ticker = setInterval(writeSnapshot, 800);
      ticker.unref?.();
      ctx.manager.on("job", onJob);
      req.on("close", handle.cleanup);
      req.on("aborted", handle.cleanup);
      req.on("error", handle.cleanup);
      res.on("close", handle.cleanup);
      res.on("error", handle.cleanup);
      res.on("finish", handle.cleanup);
      writeSnapshot();
      return;
    }
    if (action === "image" && method === "GET") {
      if (rec.job.status !== "done" || !rec.imagePath || !existsSync19(rec.imagePath)) {
        sendError(res, 404, "\uC544\uC9C1 \uC0DD\uC131\uB41C \uC774\uBBF8\uC9C0\uAC00 \uC5C6\uC2B5\uB2C8\uB2E4.");
        return;
      }
      serveFile(res, rec.imagePath, { "Cache-Control": "no-store" });
      return;
    }
    if (action === "cancel" && method === "POST") {
      const job = await ctx.manager.cancelSdJob(rec.job.id);
      sendJson(res, 200, { ok: true, job });
      return;
    }
  }
  if (method === "GET" && p === "/api/video/models") {
    sendJson(res, 200, ctx.manager.getVideoModelsSummary());
    return;
  }
  if (method === "POST" && p === "/api/video/generate") {
    const body = await readJson(req);
    const job = ctx.manager.createVideoJob(normalizeVideoBody(body));
    sendJson(res, 202, { id: job.id, job });
    return;
  }
  const vidJobMatch = p.match(/^\/api\/video\/jobs\/([\w-]+)(?:\/(file|cancel))?$/);
  if (vidJobMatch) {
    const rec = ctx.manager.getVideoJob(vidJobMatch[1]);
    if (!rec) {
      sendError(res, 404, "\uC601\uC0C1 \uC791\uC5C5\uC744 \uCC3E\uC744 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4.");
      return;
    }
    const action = vidJobMatch[2];
    if (!action && method === "GET") {
      sendJson(res, 200, {
        ...rec.job,
        stageLabels: VIDEO_STAGE_LABELS,
        engineState: ctx.manager.state,
        engineStateLabel: STATE_LABELS[ctx.manager.state]
      });
      return;
    }
    if (action === "file" && method === "GET") {
      if (rec.job.status !== "done" || !rec.filePath || !existsSync19(rec.filePath)) {
        sendError(res, 404, "\uC544\uC9C1 \uC0DD\uC131\uB41C \uC601\uC0C1 \uD30C\uC77C\uC774 \uC5C6\uC2B5\uB2C8\uB2E4.");
        return;
      }
      serveFile(res, rec.filePath, { "Cache-Control": "no-store" }, req);
      return;
    }
    if (action === "cancel" && method === "POST") {
      const job = await ctx.manager.cancelVideoJob(rec.job.id);
      sendJson(res, 200, { ok: true, job });
      return;
    }
  }
  if (method === "GET" && p === "/api/miniapps/risu/status") {
    sendJson(res, 200, getRisuInstallStatus());
    return;
  }
  if (method === "GET" && p === "/api/miniapps/risu/progress") {
    sendJson(res, 200, getRisuInstallProgress());
    return;
  }
  if (method === "POST" && p === "/api/miniapps/risu/install") {
    const body = await readJson(req);
    const manifestUrl = pickString(body, "manifestUrl", "manifest_url");
    const currentSha = pickString(body, "currentSha", "current_sha");
    const currentBuiltAt = pickString(body, "currentBuiltAt", "current_built_at");
    const force = Boolean(body.force);
    try {
      const result = await installRisuFromManifest({
        manifestUrl: manifestUrl || void 0,
        currentSha: currentSha || void 0,
        currentBuiltAt: currentBuiltAt || void 0,
        force,
        allowLoopback: process.env.RONA_RISU_ALLOW_LOOPBACK === "1",
        logger: ctx.logger
      });
      sendJson(res, 200, result);
    } catch (err) {
      sendError(res, 400, err instanceof Error ? err.message : "RisuAI \uC124\uCE58\uC5D0 \uC2E4\uD328\uD588\uC2B5\uB2C8\uB2E4.");
    }
    return;
  }
  if (method === "POST" && p === "/api/miniapps/risu/uninstall" || method === "DELETE" && p === "/api/miniapps/risu") {
    try {
      const result = uninstallRisuBundle({ logger: ctx.logger });
      sendJson(res, 200, result);
    } catch (err) {
      sendError(res, 409, err instanceof Error ? err.message : "RisuAI \uC81C\uAC70\uC5D0 \uC2E4\uD328\uD588\uC2B5\uB2C8\uB2E4.");
    }
    return;
  }
  if (method === "GET" && p === "/api/outputs") {
    const limit = Math.min(200, Math.max(1, Number(url.searchParams.get("limit")) || 60));
    const offset = Math.max(0, Number(url.searchParams.get("offset")) || 0);
    sendJson(res, 200, listOutputs(ctx, limit, offset));
    return;
  }
  const outMatch = p.match(/^\/outputs\/([^/]+)$/);
  if (method === "GET" && outMatch) {
    let name = "";
    try {
      name = decodeURIComponent(outMatch[1]);
    } catch {
      name = "";
    }
    const full = path19.join(ctx.config.outputs_dir, name);
    let isRegularFile = false;
    try {
      isRegularFile = OUTPUT_NAME.test(name) && existsSync19(full) && statSync15(full).isFile();
    } catch {
      isRegularFile = false;
    }
    if (!isRegularFile) {
      sendError(res, 404, "\uD30C\uC77C\uC744 \uCC3E\uC744 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4.");
      return;
    }
    serveFile(res, full, { "Cache-Control": "public, max-age=3600" }, req);
    return;
  }
  if (method === "GET" && serveStatic(ctx, url, res)) return;
  sendError(res, 404, "\uC694\uCCAD\uD55C \uACBD\uB85C\uB97C \uCC3E\uC744 \uC218 \uC5C6\uC2B5\uB2C8\uB2E4.");
}
function createHttpServer(ctx) {
  const sseRegistry = {
    syncClients: /* @__PURE__ */ new Set(),
    jobClients: /* @__PURE__ */ new Set()
  };
  const server = http3.createServer((req, res) => {
    route(ctx, req, res, sseRegistry).catch((err) => {
      if (err instanceof HttpError) {
        sendError(res, err.status, err.message, void 0, err.code);
        return;
      }
      ctx.logger(`\uC694\uCCAD \uCC98\uB9AC \uC624\uB958: ${err instanceof Error ? err.message : String(err)}`);
      if (!res.headersSent) sendError(res, 500, "\uC11C\uBC84 \uB0B4\uBD80 \uC624\uB958\uAC00 \uBC1C\uC0DD\uD588\uC2B5\uB2C8\uB2E4.");
      else if (!res.writableEnded) res.end();
    });
  });
  serverSseRegistries.set(server, sseRegistry);
  server.on("close", () => {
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
        }
      }
    }
    sseRegistry.syncClients.clear();
    sseRegistry.jobClients.clear();
  });
  server.requestTimeout = 0;
  server.keepAliveTimeout = 15e3;
  server.headersTimeout = 3e4;
  return server;
}

// src/index.ts
function line(label, value) {
  console.log(`  ${label.padEnd(14)} ${value}`);
}
async function main() {
  const ctx = await createContext();
  const server = createHttpServer(ctx);
  const { host, port } = ctx.config;
  await new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(port, host, () => resolve());
  });
  const gpu = ctx.gpu;
  const rt = ctx.runtime;
  console.log("");
  console.log(`RONA PC \uC11C\uBC84 v${SERVER_VERSION}`);
  console.log("\u2500".repeat(52));
  line("GPU", `${gpu.deviceName} (${gpu.backend.toUpperCase()}${gpu.smArch ? `, ${gpu.smArch}` : ""})`);
  if (gpu.vramTotalMb > 0) line("VRAM", `\uC804\uCCB4 ${gpu.vramTotalMb}MB / \uC0AC\uC6A9 \uAC00\uB2A5 ${gpu.vramFreeMb}MB`);
  line("CPU", `${ctx.cpu.model} \xB7 \uAD8C\uC7A5 \uC2A4\uB808\uB4DC ${ctx.cpu.recommendedThreads}/${ctx.cpu.recommendedThreadsBatch}`);
  if (gpu.backend === "cuda") {
    const src = rt.cuda.source === "system" ? `\uC2DC\uC2A4\uD15C CUDA ${rt.cuda.version || "12.x"}` : rt.cuda.source === "bundled" ? `\uBC88\uB4E4 CUDA ${rt.cuda.version || "12.x"} \uB7F0\uD0C0\uC784 \uC0AC\uC6A9 \uC911 (\uC2DC\uC2A4\uD15C CUDA\uC640 \uB3C5\uB9BD \uC2E4\uD589)` : "\uC5C6\uC74C";
    line("CUDA \uB7F0\uD0C0\uC784", `${src}${rt.cuda.path ? ` \xB7 ${rt.cuda.path}` : ""}`);
  }
  line("llama-server", rt.llamaServerPath || ctx.config.llama_binary_path || "\uC5C6\uC74C (\uC124\uC815 \uD654\uBA74\uC5D0\uC11C \uB7F0\uD0C0\uC784 \uC900\uBE44)");
  line("sd-server", rt.sdServerPath || ctx.config.sd_binary_path || "\uC5C6\uC74C (\uC124\uC815 \uD654\uBA74\uC5D0\uC11C \uB7F0\uD0C0\uC784 \uC900\uBE44)");
  line("\uBAA8\uB378", `${ctx.catalog.models.length}\uAC1C \uC778\uC2DD`);
  line("\uC8FC\uC18C", `http://127.0.0.1:${port}/  (\uC124\uC815: /settings)`);
  if (ctx.config.auth_enabled) line("API \uD1A0\uD070", ctx.config.auth_token);
  console.log("\u2500".repeat(52));
  for (const w of [...ctx.catalog.warnings, ...rt.notes]) console.log(`  ! ${w}`);
  const autoRuntime = process.argv.includes("--auto-runtime") || process.env.RONA_AUTO_RUNTIME === "1";
  const missing = !(ctx.config.llama_binary_path || rt.llamaServerPath) || !(ctx.config.sd_binary_path || rt.sdServerPath);
  if (autoRuntime && missing) {
    console.log("  \uB7F0\uD0C0\uC784(llama-server \xB7 sd-server \xB7 CUDA)\uC744 \uB0B4\uB824\uBC1B\uB294 \uC911\uC785\uB2C8\uB2E4. \uC124\uC815 \uD654\uBA74\uC5D0\uC11C \uC9C4\uD589\uB960\uC744 \uBCFC \uC218 \uC788\uC2B5\uB2C8\uB2E4.");
    let lastPct = -10;
    const watcher = setInterval(() => {
      if (installState.running && installState.percent - lastPct >= 10) {
        lastPct = installState.percent;
        console.log(`  [${String(installState.percent).padStart(3)}%] ${installState.message}`);
      }
    }, 1500);
    ensureRuntimeBinaries(ctx.config.runtime_dir, ctx.gpu.backend === "rocm" ? "vulkan" : ctx.gpu.backend).then(() => {
      const next = ctx.refreshRuntime();
      console.log(`  \uB7F0\uD0C0\uC784 \uC900\uBE44 \uC644\uB8CC (CUDA: ${next.cuda.source === "system" ? "\uC2DC\uC2A4\uD15C" : next.cuda.source === "bundled" ? "\uBC88\uB4E4" : "\uC5C6\uC74C"})`);
    }).catch((e) => console.log(`  ! \uB7F0\uD0C0\uC784 \uC900\uBE44 \uC2E4\uD328: ${e instanceof Error ? e.message : e}`)).finally(() => clearInterval(watcher));
  }
  let closing = false;
  const shutdown = async (signal) => {
    if (closing) return;
    closing = true;
    console.log(`
${signal} \uC218\uC2E0: \uC5D4\uC9C4\uC744 \uC885\uB8CC\uD558\uACE0 VRAM\uC744 \uBC18\uD658\uD569\uB2C8\uB2E4.`);
    try {
      try {
        ctx.sdConverter.cancelConversion();
      } catch {
      }
      try {
        ctx.modelDownloader.cancelDownload();
      } catch {
      }
      await stopEmbeddingServer();
      await stopZonosServer();
      await ctx.manager.unloadAll();
    } catch {
    }
    server.close(() => process.exit(0));
    setTimeout(() => process.exit(0), 2e3).unref();
  };
  ctx.requestShutdown = () => shutdown("UPDATE");
  process.on("SIGINT", () => void shutdown("SIGINT"));
  process.on("SIGTERM", () => void shutdown("SIGTERM"));
}
main().catch((err) => {
  console.error("\uC11C\uBC84\uB97C \uC2DC\uC791\uD558\uC9C0 \uBABB\uD588\uC2B5\uB2C8\uB2E4:", err instanceof Error ? err.message : err);
  process.exit(1);
});
