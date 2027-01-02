import type { ModelOntologyMatch } from './ontology/types';

export type EngineState =
  | 'IDLE'
  | 'LLM_LOADING'
  | 'LLM_READY'
  | 'LLM_GENERATING'
  | 'SD_LOADING'
  | 'SD_GENERATING'
  | 'VIDEO_LOADING'
  | 'VIDEO_GENERATING'
  | 'UNLOADING';

export type ModelCategory =
  | 'llm'
  | 'checkpoints'
  | 'diffusion_models'
  | 'loras'
  | 'vae'
  | 'text_encoders'
  | 'draft_mtp'
  | 'upscalers';

export const MODEL_CATEGORIES: ModelCategory[] = [
  'llm',
  'checkpoints',
  'diffusion_models',
  'loras',
  'vae',
  'text_encoders',
  'draft_mtp',
  'upscalers',
];

export interface GgufMoeInfo {
  isMoe: boolean;
  architecture: string;
  expertCount: number;
  expertUsedCount: number;
  detectionSource: 'gguf_metadata' | 'filename' | 'none';
  isDraftOrMtpCompanion?: boolean;
  hasMtpHead?: boolean;
}

export interface ModelEntry {
  id: string;
  filename: string;
  displayName: string;
  category: ModelCategory;
  relativePath: string;
  sizeBytes: number;
  modifiedAt: number;
  /** GGUF 헤더 기반 MoE 메타데이터(LLM 전용 선택 필드) */
  gguf?: GgufMoeInfo;
  /** 경량 온톨로지 매칭 결과(비파괴 선택 필드) */
  ontology?: ModelOntologyMatch;
  /** 서버 내부 전용. 공개 JSON에는 포함하지 않습니다. */
  absolutePath: string;
  /** 서버 내부 전용. 스캔 루트 폴더 */
  rootPath: string;
}

export type PublicModelEntry = Omit<ModelEntry, 'absolutePath' | 'rootPath'>;

export interface ModelCatalog {
  scannedAt: number;
  models: ModelEntry[];
  warnings: string[];
}

export type KvCacheType =
  | 'f32'
  | 'f16'
  | 'bf16'
  | 'q8_0'
  | 'q4_0'
  | 'q4_1'
  | 'q5_0'
  | 'q5_1'
  | 'iq4_nl'
  | 'f8_e4m3';

export const KV_CACHE_TYPES: KvCacheType[] = [
  'f32',
  'f16',
  'bf16',
  'q8_0',
  'q4_0',
  'q4_1',
  'q5_0',
  'q5_1',
  'iq4_nl',
  'f8_e4m3',
];

export type LlmEngineMode = 'auto' | 'llama' | 'bmoe';
export type ActiveLlmEngineKind = 'llama' | 'bmoe';
export type LlmEngineKind = LlmEngineMode;

export interface LlmPreset {
  /** LLM 추론 엔진 모드: auto (MoE 자동 BigMoeOnEdge, Dense llama.cpp) | llama | bmoe */
  llm_engine?: LlmEngineMode;
  /** BigMoeOnEdge 전문가 LRU 캐시 크기(MiB, 0 = auto) */
  bmoe_cache_mb?: number;
  /** BigMoeOnEdge 자동 전문가 캐시 상한(MiB, 0 = 자동 보호, -1 = 상한 해제) */
  bmoe_cache_ceil_mb?: number;
  /** BigMoeOnEdge 프리필 가속 장치 (auto | cpu | gpu) */
  bmoe_prefill_device?: 'auto' | 'cpu' | 'gpu';
  /** BigMoeOnEdge 자동 하드웨어 플래닝 (--auto) */
  bmoe_auto_plan?: boolean;
  /** BigMoeOnEdge 행 조회 테이블 SSD 직독 (--row-stream, true | false | 'auto') */
  bmoe_row_stream?: boolean | 'auto';
  /** BigMoeOnEdge SWA 장문 컨텍스트 체크포인트 수 (-1 = 자동, 0 = 끄기, 1~64, 기본 16=적응형) */
  bmoe_ctx_checkpoints?: number;
  // 오프로드 / 메모리 배치
  fit: 'on' | 'off';
  fit_ctx: number;
  n_gpu_layers: 'auto' | number;
  cpu_moe: boolean;
  n_cpu_moe: number;
  /** llama.cpp GPU 전문가 캐시 크기(MiB, 0 = 끄기) */
  moe_cache_mb?: number;
  override_tensor: string[];
  kv_offload: boolean;
  load_mode: 'mmap' | 'no-mmap' | 'mlock';
  /** llama.cpp SSD 지연 로딩 모드 (--lazy-mode) */
  lazy_mode?: 'auto' | 'on' | 'off';
  split_mode: 'none' | 'layer' | 'row' | 'tensor';
  main_gpu: number;
  // 어텐션 / KV 캐시
  flash_attn: 'auto' | 'on' | 'off';
  cache_type_k: KvCacheType;
  cache_type_v: KvCacheType;
  swa_full: boolean;
  // 컨텍스트 / 배치 / 스레드
  ctx_size: number;
  batch_size: number;
  ubatch_size: number;
  parallel: number;
  threads: number;
  threads_batch: number;
  prio: number;
  // MTP / 투기적 디코딩
  speculative_mode: 'none' | 'draft-mtp' | 'draft-model';
  draft_model_id: string;
  spec_draft_n_max: number;
  spec_draft_p_min: number;
  specMtpEnabled?: boolean;
  specMtpModelPath?: string;
  specMtpDraftMax?: number;
  // 템플릿 / 샘플링 / 고급
  jinja: boolean;
  enable_thinking: 'auto' | 'on' | 'off';
  temperature: number;
  top_p: number;
  top_k: number;
  min_p: number;
  repeat_penalty: number;
  presence_penalty: number;
  frequency_penalty: number;
  seed: number;
  max_tokens: number;
  extra_args: string;
}

export type SdLoraApplyMode = 'auto' | 'immediately' | 'at_runtime' | 'merge' | 'forward';
export type SdTaeDecodeMode = 'preview_only' | 'fast_decode' | 'full' | 'draft_decode' | 'tae_only';

export interface SdPreset {
  flash_attn: boolean | string;
  flash_attn_mode?: string;
  attn_type?: string;
  offload_to_cpu: boolean;
  clip_on_cpu: boolean;
  vae_on_cpu: boolean;
  vae_tiling: boolean;
  vae_tile_size: number;
  vae_tile_overlap?: number;
  weight_type: string;
  lora_apply_mode?: SdLoraApplyMode;
  prediction?: string;
  vae_format?: string;
  rng?: string;
  tensor_type_rules?: string;
  conditioning_cache_size?: number;
  batched_cfg?: 'on' | 'off';
  tae?: string;
  tae_decode_mode?: SdTaeDecodeMode;
  threads: number;
  extra_args: string;
}

export interface PresetStore {
  llm_default: LlmPreset;
  sd_default: SdPreset;
  llm: Record<string, LlmPreset>;
  sd: Record<string, SdPreset>;
}

export interface EngineSettingsServerFields {
  llm_idle_timeout_sec: number;
  sd_unload_grace_sec: number;
  ontologyAdviceEnabled: boolean;
  llm_engine?: LlmEngineMode;
}

export interface DesktopWindowBounds {
  x?: number;
  y?: number;
  width: number;
  height: number;
  maximized?: boolean;
}

export interface CompanionOverlayBounds {
  x?: number;
  y?: number;
  width: number;
  height: number;
}

export interface CompanionOverlaySettings {
  alwaysOnTop: boolean;
  roaming: boolean;
  clickThroughLocked?: boolean;
  bounds?: CompanionOverlayBounds;
}

export interface DesktopSettings {
  closeToTray: boolean;
  releaseWindowOnTrayMinimize?: boolean;
  startMinimizedToTray: boolean;
  launchAtLogin: boolean;
  trayNoticeShown?: boolean;
  windowBounds?: DesktopWindowBounds;
  companionOverlay?: CompanionOverlaySettings;
}

export interface MobileNodeConfig {
  enabled: boolean;
  baseUrl: string;
  token: string;
  label: string;
  preferMobileAiCore: boolean;
}

export type AuxiliaryMode = 'local_cuda' | 'mobile_node' | 'same_as_main';

export interface AuxiliaryConfig {
  mode: AuxiliaryMode;
  modelId: string;
}

export type SttProvider =
  | 'qwen3_asr_local'
  | 'zipformer_ko_local'
  | 'whisper_local'
  | 'sensevoice_ko_local'
  | 'browser_fallback';

export type TtsProvider =
  | 'voxcpm2_tts'
  | 'qwen3_tts_clone'
  | 'zonos3_clone'
  | 'supertonic3_ko'
  | 'external_clone_api'
  | 'local_tts'
  | 'browser_fallback';

export type ZonosBackend = 'cpu' | 'vulkan' | 'cuda';
export type ExternalCloneApiFormat = 'openai_speech' | 'gpt_sovits_v2' | 'cosyvoice';

export type EmbeddingPooling = 'cls' | 'mean' | 'last';

export interface EmbeddingConfig {
  enabled: boolean;
  modelPath: string;
  pooling: EmbeddingPooling;
  port: number;
  threads: number;
  contextSize: number;
  ubatchSize: number;
  idleUnloadSec: number;
}

export interface AudioConfig {
  sttProvider: SttProvider;
  whisperBinaryPath: string;
  whisperModelPath: string;
  ttsProvider: TtsProvider;
  ttsBinaryPath: string;
  ttsVoice: string;
  sherpaBinaryDir: string;
  sttModelDir: string;
  sileroVadModelPath: string;
  zonosBinaryDir: string;
  zonosModelDir: string;
  zonosBackend: ZonosBackend;
  zonosPort: number;
  supertonicModelDir: string;
  supertonicSpeakerId: number;
  supertonicSteps: number;
  externalCloneApiUrl: string;
  externalCloneApiFormat: ExternalCloneApiFormat;
  koreanTextNormalize: boolean;
  readNarration: boolean;
  voxcpm2FastCache?: boolean;
}

export interface SdUpscaleRequest {
  image: string;
  upscaler_model?: string;
  upscale_factor?: number;
  repeats?: number;
  tile_size?: number;
  sd?: Partial<SdPreset>;
}

export interface SdUpscaleResult {
  ok: boolean;
  b64_json: string;
  dataUrl: string;
  mimeType: string;
  width?: number;
  height?: number;
  model: string;
  elapsedMs: number;
  warnings: string[];
}

export type SyncNamespace =
  | 'characters'
  | 'chats'
  | 'ltm'
  | 'presets'
  | 'galleryMeta'
  | 'risuData'
  | 'companion'
  | 'secrets';

export const SYNC_NAMESPACES: readonly SyncNamespace[] = [
  'characters',
  'chats',
  'ltm',
  'presets',
  'galleryMeta',
  'risuData',
  'companion',
  'secrets',
];

export interface SyncConfig {
  enabled: boolean;
  namespaces: SyncNamespace[];
  syncGalleryBlobs: boolean;
}

export interface SyncRecord {
  id: string;
  namespace: SyncNamespace;
  updatedAt: number;
  deleted?: boolean;
  deletedAt?: number;
  deviceId: string;
  cursor: number;
  payload: unknown;
}

export interface SyncPushChange {
  id: string;
  namespace: SyncNamespace;
  updatedAt: number;
  deleted?: boolean;
  deletedAt?: number;
  payload?: unknown;
}

export interface SyncDeletionEvent {
  namespace: SyncNamespace;
  id: string;
  deletedAt: number;
}

export interface SyncEventPayload {
  cursor: number;
  namespaces: SyncNamespace[];
  deviceId: string;
  updatedAt: number;
  deletions?: SyncDeletionEvent[];
}

export interface ServerConfig {
  host: string;
  port: number;
  auth_enabled: boolean;
  auth_token: string;
  /** true이면 사용자가 직접 지정한 고정 서버 비밀번호(재시작·업데이트 시 영구 유지) */
  auth_token_custom?: boolean;
  allow_localhost_without_auth: boolean;
  llm_idle_timeout_sec: number;
  sd_unload_grace_sec: number;
  ontologyAdviceEnabled: boolean;
  comfyui_models_root: string;
  llm_dirs: string[];
  checkpoint_dirs: string[];
  diffusion_dirs: string[];
  lora_dirs: string[];
  vae_dirs: string[];
  text_encoder_dirs: string[];
  draft_mtp_dirs: string[];
  upscaler_dirs?: string[];
  outputs_dir: string;
  runtime_dir: string;
  /** 기본 LLM 엔진 모드 ('auto' | 'llama' | 'bmoe') */
  llm_engine?: LlmEngineMode;
  llama_binary_path: string;
  bmoe_binary_path?: string;
  sd_binary_path: string;
  sd_cli_binary_path?: string;
  /** 고급: 실행 파일 앞에 붙는 인자(래퍼 스크립트용) */
  llama_binary_prefix_args: string[];
  bmoe_binary_prefix_args?: string[];
  sd_binary_prefix_args: string[];
  sd_cli_binary_prefix_args?: string[];
  llm_load_timeout_sec: number;
  sd_load_timeout_sec: number;
  sd_attn_default_migrated?: boolean;
  sd_vae_gpu_default_migrated?: boolean;
  desktop?: DesktopSettings;
  mobileNode?: MobileNodeConfig;
  auxiliary?: AuxiliaryConfig;
  audio?: AudioConfig;
  embedding?: EmbeddingConfig;
  sync?: SyncConfig;
}

export type GpuBackend = 'cuda' | 'rocm' | 'vulkan' | 'cpu';

export interface GpuInfo {
  backend: GpuBackend;
  deviceName: string;
  vramTotalMb: number;
  vramFreeMb: number;
  vramUsedMb: number;
  driverVersion: string;
  computeCap: string;
  smArch: string;
  detectedBy: string;
}

export interface CpuInfo {
  model: string;
  logicalCores: number;
  performanceCores: number;
  efficiencyCores: number;
  hybrid: boolean;
  recommendedThreads: number;
  recommendedThreadsBatch: number;
  totalRamMb: number;
}

export type SdJobStage =
  | 'queued'
  | 'unloading_llm'
  | 'loading_sd'
  | 'conditioning'
  | 'sampling'
  | 'hires_fix'
  | 'generating'
  | 'vae_decode'
  | 'cleanup'
  | 'done'
  | 'error'
  | 'cancelled';

export const SD_STAGE_LABELS: Record<SdJobStage, string> = {
  queued: '대기 중',
  unloading_llm: 'LLM 종료 중',
  loading_sd: '이미지 모델 로드 중',
  conditioning: '프롬프트 인코딩 중',
  sampling: '샘플링 중',
  hires_fix: 'Hires.fix',
  generating: '생성 중',
  vae_decode: 'VAE 디코딩 중',
  cleanup: '메모리 정리 중',
  done: '완료',
  error: '오류',
  cancelled: '취소됨',
};

export interface SdLoraRef {
  id?: string;
  name?: string;
  path?: string;
  weight?: number;
  enabled?: boolean;
}

export interface SdAppliedLora {
  id: string;
  name: string;
  path: string;
  relativePath: string;
  weight: number;
}

export interface SdGenerateRequest {
  prompt: string;
  negative_prompt?: string;
  width?: number;
  height?: number;
  steps?: number;
  cfg_scale?: number;
  seed?: number;
  sampler?: string;
  scheduler?: string;
  clip_skip?: number;
  flow_shift?: number;
  auto_flow_shift?: boolean;
  eta?: number;
  timestep_shift?: number;
  shifted_timestep?: number;
  custom_sigmas?: string | number[];
  batch_count?: number;
  guidance?: number;
  distilled_guidance?: number;
  model?: string;
  vae?: string;
  tae?: string;
  tae_decode_mode?: SdTaeDecodeMode;
  preview?: 'tae' | 'proj' | 'none';
  preview_interval?: number;
  clip_l?: string;
  clip_g?: string;
  t5xxl?: string;
  llm_encoder?: string;
  tokenizer?: string;
  loras?: SdLoraRef[];
  init_image?: string;
  ref_images?: string[];
  img_cfg?: number;
  denoising_strength?: number;
  cache_mode?: string;
  cache_option?: string;
  scm_mask?: string;
  scm_policy_dynamic?: boolean;
  stepCache?: Record<string, unknown>;
  enable_hr?: boolean;
  hr_upscaler?: string;
  hr_scale?: number;
  hr_resize_x?: number;
  hr_resize_y?: number;
  hr_steps?: number;
  hr_second_pass_steps?: number;
  hr_tile_size?: number;
  hires?: Record<string, unknown>;
  hiresFix?: Record<string, unknown>;
  slg?: Record<string, unknown>;
  vae_tiling_params?: Record<string, unknown>;
  vaeTiling?: Record<string, unknown>;
  sdcpp_ext?: Record<string, unknown>;
  sdcppExt?: Record<string, unknown>;
  sd?: Partial<SdPreset>;
}

export interface SdJob {
  id: string;
  status: 'queued' | 'running' | 'done' | 'error' | 'cancelled';
  stage: SdJobStage;
  subStage?: 'conditioning' | 'sampling' | 'hires_fix' | 'vae_decode';
  stageLabel: string;
  percent: number;
  step: number;
  totalSteps: number;
  phase: string;
  createdAt: number;
  startedAt: number | null;
  finishedAt: number | null;
  elapsedMs: number;
  stageStartedAt?: number | null;
  stageElapsedMs?: number;
  stageTeMs?: number;
  stageDitMs?: number;
  stageHiresMs?: number;
  stageVaeMs?: number;
  previewDataUrl?: string | null;
  previewStep?: number;
  error: string | null;
  seed: number;
  width: number;
  height: number;
  model: string;
  outputFile: string | null;
  warnings: string[];
  loras?: SdAppliedLora[];
}

export type VideoJobStage =
  | 'queued'
  | 'unloading_engines'
  | 'loading_video'
  | 'generating'
  | 'encoding'
  | 'cleanup'
  | 'done'
  | 'error'
  | 'cancelled';

export const VIDEO_STAGE_LABELS: Record<VideoJobStage, string> = {
  queued: '대기 중',
  unloading_engines: '기존 엔진 VRAM 해제 중',
  loading_video: '영상 모델 로드 중',
  generating: '영상 프레임 생성 중',
  encoding: '영상 파일 저장 중',
  cleanup: 'VRAM 정리 중',
  done: '완료',
  error: '오류',
  cancelled: '취소됨',
};

export interface VideoModelBundleInfo {
  id: string;
  name: string;
  modelKey: 'wan22_5b' | 'wan22_14b' | 'minimax_h3' | 'other';
  ready: boolean;
  missingComponents: string[];
  vaeId?: string;
  t5xxlId?: string;
  llmEncoderId?: string;
  highNoiseId?: string;
  clipVisionId?: string;
}

export interface VideoGenerateRequest {
  inputMode?: 't2v' | 'i2v';
  prompt: string;
  negative_prompt?: string;
  model?: string;
  modelPreset?: string;
  vae?: string;
  t5xxl?: string;
  llm_encoder?: string;
  high_noise_model?: string;
  clip_vision?: string;
  width?: number;
  height?: number;
  durationSec?: number;
  video_frames?: number;
  fps?: number;
  steps?: number;
  cfg_scale?: number;
  flow_shift?: number;
  seed?: number;
  init_image?: string;
  output_format?: 'webm' | 'avi' | 'webp';
  sd?: Partial<SdPreset>;
}

export interface VideoJob {
  id: string;
  status: 'queued' | 'running' | 'done' | 'error' | 'cancelled';
  stage: VideoJobStage;
  stageLabel: string;
  percent: number;
  step: number;
  totalSteps: number;
  phase: string;
  createdAt: number;
  startedAt: number | null;
  finishedAt: number | null;
  elapsedMs: number;
  error: string | null;
  seed: number;
  width: number;
  height: number;
  fps: number;
  frameCount: number;
  durationSec: number;
  model: string;
  modelKey: string;
  outputFile: string | null;
  outputUrl: string | null;
  mimeType: string | null;
  warnings: string[];
}
