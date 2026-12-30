import { statSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  applyLlmSafetyGuards,
  filterArgsByHelp,
  groupExtraArgs,
  pickFlag,
  probeLlamaMtpCapabilities,
  type ArgGroup,
  type HelpProbe,
} from './flagGuard';
import { detectCpu } from './gpu';
import type { ActiveLlmEngineKind, CpuInfo, LlmPreset } from './types';

let cachedLlmCpuInfo: CpuInfo | null = null;

function resolveAutoLlmThreads(cpu?: Partial<CpuInfo>): { threads: number; threadsBatch: number } {
  const info =
    cpu && typeof cpu.recommendedThreads === 'number' && cpu.recommendedThreads > 0
      ? cpu
      : (cachedLlmCpuInfo ?? (cachedLlmCpuInfo = detectCpu()));
  const logical = Math.max(1, Math.round(info.logicalCores || os.cpus().length || 4));
  const rawThreads = Math.round(info.recommendedThreads || info.performanceCores || Math.max(2, Math.floor(logical / 2)));
  const threads = Math.max(1, Math.min(logical, rawThreads));
  const rawBatch = Math.round(info.recommendedThreadsBatch || threads);
  const threadsBatch = Math.max(threads, Math.min(logical, rawBatch));
  return { threads, threadsBatch };
}

function isSwaOrHybridModelPath(modelPath: string): boolean {
  const name = path.basename(modelPath || '').toLowerCase();
  return /gemma[-_.\s]?[234]|\bring\b|ring\d|\bswa\b|mamba|rwkv|jamba|qwen[-_.\s]?3\.[56]|qwen[-_.\s]?4|hybrid/.test(name);
}

function resolveAdaptiveLlamaCtxCheckpoints(ctxSize: number): number {
  if (ctxSize >= 262144) return 4;
  if (ctxSize >= 65536) return 8;
  if (ctxSize <= 8192) return 4;
  if (ctxSize <= 16384) return 8;
  if (ctxSize <= 32768) return 12;
  return 16;
}

function resolveAdaptiveBmoeCtxCheckpoints(ctxSize: number, hostRamMb: number, modelSizeBytes: number): number {
  let cp: number;
  if (ctxSize > 131072) cp = 4;
  else if (ctxSize > 65536) cp = 8;
  else if (ctxSize <= 8192) cp = 4;
  else if (ctxSize <= 16384) cp = 8;
  else if (ctxSize <= 32768) cp = 12;
  else cp = 16;

  if (hostRamMb > 0 && hostRamMb <= 16384) {
    cp = Math.min(cp, 4);
  } else if (hostRamMb > 0 && modelSizeBytes > 0) {
    const remainingRamMb = hostRamMb - modelSizeBytes / (1024 * 1024);
    if (remainingRamMb < 4096) cp = Math.min(cp, 4);
    else if (remainingRamMb < 8192) cp = Math.min(cp, 6);
  }
  return Math.max(1, cp);
}

function estimateBmoeMtpHeadMb(externalMtpPath: string, mtpHeadSizeBytes?: number, modelSizeBytes = 0): number {
  let bytes = typeof mtpHeadSizeBytes === 'number' && Number.isFinite(mtpHeadSizeBytes) && mtpHeadSizeBytes > 0
    ? mtpHeadSizeBytes
    : 0;
  if (bytes <= 0 && externalMtpPath) {
    try {
      const st = statSync(externalMtpPath);
      if (st.size > 0) bytes = st.size;
    } catch {
      /* file may not exist on disk in synthetic tests */
    }
  }
  if (bytes > 0) {
    return Math.round((bytes / (1024 * 1024)) * 1.15) + 128;
  }
  return modelSizeBytes > 40 * 1024 * 1024 * 1024 ? 768 : 512;
}

export interface LlamaArgsInput {
  modelPath: string;
  draftModelPath?: string;
  specMtpEnabled?: boolean;
  specMtpModelPath?: string;
  specMtpDraftMax?: number;
  modelHasMtpHead?: boolean;
  slotSaveDir?: string;
  host: string;
  port: number;
  preset: LlmPreset;
  probe: HelpProbe | null;
  isMoeModel?: boolean;
  isSwaModel?: boolean;
  modelSizeBytes?: number;
  gpuVramTotalMb?: number;
  gpuVramFreeMb?: number;
  cpu?: Partial<CpuInfo>;
}

export interface LlamaMoeAutoPlan {
  enabled: boolean;
  moeCacheMib: number;
  cacheTypeK: LlmPreset['cache_type_k'];
  cacheTypeV: LlmPreset['cache_type_v'];
  batchSize: number;
  ubatchSize: number;
  note?: string;
}

function kvBytesPer1kTokensMb(kvType: string): number {
  const t = String(kvType || 'q8_0').toLowerCase();
  if (t === 'q4_0' || t === 'q4_1' || t === 'iq4_nl') return 7.5;
  if (t === 'q5_0' || t === 'q5_1') return 9.5;
  if (t === 'q8_0' || t === 'f8_e4m3') return 14.5;
  if (t === 'f32') return 56;
  return 26; // f16 / bf16
}

/**
 * VRAM을 초과하는 중대형 MoE 모델(예: 26B-A4B Q5_K_M on 8GB GPU)을 llama-server로 실행할 때
 * `--fit on`의 정적 오프로드(26~28 tok/s) 대신 `--fit off -ngl 99 --cpu-moe --moe-cache-mib` LRU 캐시 경로(45~52+ tok/s)를
 * 안전 VRAM 여유분 내에서 자동 계획합니다.
 */
export function planLlamaMoeGpuCache(opts: {
  preset: LlmPreset;
  probe: HelpProbe | null;
  isMoeModel?: boolean;
  modelSizeBytes?: number;
  gpuVramTotalMb?: number;
  gpuVramFreeMb?: number;
  mtpEnabled?: boolean;
  hasExplicitMoeFlags?: boolean;
  hasExplicitTensorSplit?: boolean;
}): LlamaMoeAutoPlan {
  const p = opts.preset;
  const fallback: LlamaMoeAutoPlan = {
    enabled: false,
    moeCacheMib: p.moe_cache_mb ?? 0,
    cacheTypeK: p.cache_type_k,
    cacheTypeV: p.cache_type_v,
    batchSize: p.batch_size,
    ubatchSize: p.ubatch_size,
  };
  if (!opts.isMoeModel) return fallback;
  if (!opts.probe?.ok || !opts.probe.flags.has('--moe-cache-mib')) return fallback;
  if (p.n_gpu_layers === 0) return fallback;
  if (opts.hasExplicitMoeFlags) return fallback;
  const hasMultiGpuTs =
    Boolean(opts.hasExplicitTensorSplit) ||
    groupExtraArgs(p.extra_args).some((grp) => {
      const f = (grp[0] || '').toLowerCase();
      return (
        f === '--ts' ||
        f === '-ts' ||
        f === '--tensor-split' ||
        f.startsWith('--ts=') ||
        f.startsWith('-ts=') ||
        f.startsWith('--tensor-split=')
      );
    });
  if (hasMultiGpuTs) return fallback;
  if (p.cpu_moe || p.n_cpu_moe > 0 || (p.moe_cache_mb ?? 0) > 0 || (Array.isArray(p.override_tensor) && p.override_tensor.length > 0)) {
    return fallback;
  }
  const totalVramMb = typeof opts.gpuVramTotalMb === 'number' && Number.isFinite(opts.gpuVramTotalMb) ? opts.gpuVramTotalMb : 0;
  const modelBytes = typeof opts.modelSizeBytes === 'number' && Number.isFinite(opts.modelSizeBytes) ? opts.modelSizeBytes : 0;
  if (totalVramMb <= 0 || modelBytes <= totalVramMb * 1024 * 1024 * 1.1) {
    return fallback;
  }

  // MoE 모델에서는 f16/bf16 KV 캐시가 GPU 전문가 캐시 공간을 잠식하므로 q8_0으로 자동 절감
  const cacheTypeK = p.cache_type_k === 'f16' || p.cache_type_k === 'bf16' || p.cache_type_k === 'f32' ? 'q8_0' : p.cache_type_k;
  const cacheTypeV = p.cache_type_v === 'f16' || p.cache_type_v === 'bf16' || p.cache_type_v === 'f32' ? 'q8_0' : p.cache_type_v;

  const modelSizeMb = modelBytes / (1024 * 1024);
  // 비전문가(어텐션·임베딩·출력) + 컴퓨트 버퍼 기본 점유량 (26B Q5_K_M b=512/ub=256 실측 ~2580 MiB = 모델 크기의 ~14.2%)
  const denseBaseMb = Math.min(4096, Math.max(1400, Math.round(modelSizeMb * 0.142)));
  const kvPer1k = (kvBytesPer1kTokensMb(cacheTypeK) + kvBytesPer1kTokensMb(cacheTypeV)) / 2;
  const kvMb = Math.round((Math.max(1024, p.ctx_size) / 1024) * kvPer1k);
  const mtpMb = opts.mtpEnabled ? 430 : 0;
  // Windows WDDM 스필 방지를 위한 안전 여유분(260~440 MiB 확보)
  const freeVramMb = typeof opts.gpuVramFreeMb === 'number' && opts.gpuVramFreeMb > 1024 ? opts.gpuVramFreeMb : 0;
  const usableTargetMb =
    freeVramMb > 0
      ? Math.min(totalVramMb - 440, freeVramMb - 260)
      : totalVramMb - 440;
  const baseRawBudget = usableTargetMb - denseBaseMb - kvMb - mtpMb;
  if (baseRawBudget < 512) {
    return fallback;
  }

  // OPT-01 가드레일: 8~12GB GPU(totalVramMb <= 12288)는 --moe-cache-mib 잠식과 Windows WDDM 스필을 막기 위해 512/256 유지.
  // 16GB 이상(totalVramMb > 12288)이면서 여유 VRAM 마진(baseRawBudget >= 3072 MiB)이 충분할 때만 배치/마이크로배치 상한 상향.
  let batchSize = Math.min(p.batch_size, 512);
  let ubatchSize = Math.min(p.ubatch_size, 256);
  let extraBatchComputeMb = 0;
  if (totalVramMb > 12288 && baseRawBudget >= 3072) {
    if (totalVramMb >= 24000 && baseRawBudget >= 6144) {
      batchSize = Math.min(4096, Math.max(p.batch_size, 2048));
      ubatchSize = Math.min(batchSize, Math.max(p.ubatch_size, 1024));
      extraBatchComputeMb = batchSize > 1024 || ubatchSize > 512 ? 384 : 256;
    } else {
      batchSize = Math.min(2048, Math.max(p.batch_size, 1024));
      ubatchSize = Math.min(batchSize, Math.max(p.ubatch_size, 512));
      extraBatchComputeMb = batchSize > 512 || ubatchSize > 256 ? 256 : 0;
    }
  }
  const rawBudget = baseRawBudget - extraBatchComputeMb;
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
    note: `MoE 자동 고속화: GPU 전문가 캐시 ${moeCacheMib} MiB · KV ${cacheTypeK}/${cacheTypeV} · 배치 ${batchSize}/${ubatchSize}`,
  };
}

export interface LlamaArgsResult {
  args: string[];
  warnings: string[];
  droppedFlags: string[];
  preset: LlmPreset;
}

function flashAttnValueStyle(probe: HelpProbe | null): boolean {
  if (!probe || !probe.ok) return true;
  return /--flash-attn[^\n]*\[?\s*on\s*\|\s*off\s*\|\s*auto/i.test(probe.text) || /--flash-attn\s+\[on/i.test(probe.text);
}

export interface BmoeArgsInput {
  modelPath: string;
  draftModelPath?: string;
  specMtpEnabled?: boolean;
  specMtpModelPath?: string;
  specMtpDraftMax?: number;
  mtpHeadSizeBytes?: number;
  modelHasMtpHead?: boolean;
  cudaAvailable?: boolean;
  host: string;
  port: number;
  dataDir: string;
  modelsDir: string;
  preset: LlmPreset;
  probe: HelpProbe | null;
  hostTotalRamMb?: number;
  modelSizeBytes?: number;
  gpuVramTotalMb?: number;
  gpuVramFreeMb?: number;
  cpu?: Partial<CpuInfo>;
  disableAutoRowStream?: boolean;
  platform?: NodeJS.Platform;
}

const BMOE_SUPPORTED_KV_TYPES = new Set([
  'f32',
  'f16',
  'bf16',
  'q8_0',
  'q4_0',
  'q4_1',
  'q5_0',
  'q5_1',
  'iq4_nl',
]);

/** BigMoeOnEdge (bmoe-server v0.59.0+) 실행 인자를 구성합니다. */
export function buildBmoeArgs(input: BmoeArgsInput): LlamaArgsResult {
  const p = input.preset;
  const probe = input.probe;
  const g: ArgGroup[] = [];
  const warnings: string[] = [];
  const unsupported: string[] = [];
  const add = (aliases: string[], ...values: Array<string | number>) => {
    const flag = pickFlag(probe, aliases);
    if (flag) g.push([flag, ...values.map(String)]);
    else unsupported.push(aliases[0]);
  };
  /** 자동 최적화 플래그: 구버전 바이너리·최소 프로브가 미지원이면 경고 없이 생략합니다. */
  const addAuto = (aliases: string[], ...values: Array<string | number>) => {
    const flag = pickFlag(probe, aliases);
    if (flag) g.push([flag, ...values.map(String)]);
  };
  const extraGroups = groupExtraArgs(p.extra_args);
  const hasExtraBmoeFlag = (flags: string[]) =>
    extraGroups.some((grp) => {
      const f = (grp[0] || '').toLowerCase();
      return flags.some((t) => f === t.toLowerCase() || f.startsWith(`${t.toLowerCase()}=`));
    });
  const autoThreads = resolveAutoLlmThreads(input.cpu);
  const hostRamMb =
    typeof input.hostTotalRamMb === 'number' && Number.isFinite(input.hostTotalRamMb) && input.hostTotalRamMb > 0
      ? input.hostTotalRamMb
      : Math.round(os.totalmem() / (1024 * 1024));
  const modelBytes =
    typeof input.modelSizeBytes === 'number' && Number.isFinite(input.modelSizeBytes) && input.modelSizeBytes > 0
      ? input.modelSizeBytes
      : 0;

  const targetPlatform = input.platform ?? process.platform;
  const gpuVramMb =
    typeof input.gpuVramTotalMb === 'number' && Number.isFinite(input.gpuVramTotalMb) && input.gpuVramTotalMb > 0
      ? Math.round(input.gpuVramTotalMb)
      : 0;
  let effectiveCtxSize = p.ctx_size;
  if (
    targetPlatform === 'win32' &&
    p.bmoe_auto_plan !== false &&
    gpuVramMb >= 6500 &&
    gpuVramMb <= 12800 &&
    p.ctx_size >= 65536
  ) {
    effectiveCtxSize = 32768;
    warnings.push(
      `Windows ${Math.round(gpuVramMb / 1024)}GB VRAM --auto 환경에서 대형 컨텍스트(${p.ctx_size})는 WDDM 스왑 크래시를 유발할 수 있어 안전 상한 32768로 제한했습니다.`
    );
  }
  const effectivePreset: LlmPreset = effectiveCtxSize === p.ctx_size ? p : { ...p, ctx_size: effectiveCtxSize };

  if (p.bmoe_auto_plan !== false) add(['--auto']);
  else add(['--no-auto']);
  add(['--no-api-key']);
  g.push(['--host', input.host]);
  g.push(['--port', String(input.port)]);
  add(['--ctx-size', '-c'], effectiveCtxSize);
  g.push(['-m', input.modelPath]);
  if (input.dataDir) add(['--data-dir'], input.dataDir);
  if (input.modelsDir) add(['--models-dir'], input.modelsDir);
  if (probe?.ok && probe.flags.has('--chat-only')) add(['--chat-only']);
  if (p.threads > 0) {
    add(['--threads', '-t'], p.threads);
  } else if (!hasExtraBmoeFlag(['--threads', '-t'])) {
    addAuto(['--threads', '-t'], autoThreads.threads);
  }
  if (p.threads_batch > 0) {
    add(['--threads-batch'], p.threads_batch);
  } else if (!hasExtraBmoeFlag(['--threads-batch'])) {
    addAuto(['--threads-batch'], autoThreads.threadsBatch);
  }

  // KV 캐시 양자화 전달 복구 (미지원 타입은 q8_0으로 안전 폴백)
  if (
    (!probe || !probe.ok || probe.flags.has('--cache-type-k') || probe.flags.has('-ctk')) &&
    !hasExtraBmoeFlag(['--cache-type-k', '-ctk'])
  ) {
    if (BMOE_SUPPORTED_KV_TYPES.has(p.cache_type_k)) {
      add(['--cache-type-k', '-ctk'], p.cache_type_k);
    } else {
      add(['--cache-type-k', '-ctk'], 'q8_0');
      warnings.push(
        `BigMoeOnEdge가 K 캐시 양자화 '${p.cache_type_k}' 형식을 지원하지 않아 q8_0으로 대체했습니다.`
      );
    }
  }
  if (
    (!probe || !probe.ok || probe.flags.has('--cache-type-v') || probe.flags.has('-ctv')) &&
    !hasExtraBmoeFlag(['--cache-type-v', '-ctv'])
  ) {
    if (BMOE_SUPPORTED_KV_TYPES.has(p.cache_type_v)) {
      add(['--cache-type-v', '-ctv'], p.cache_type_v);
    } else {
      add(['--cache-type-v', '-ctv'], 'q8_0');
      warnings.push(
        `BigMoeOnEdge가 V 캐시 양자화 '${p.cache_type_v}' 형식을 지원하지 않아 q8_0으로 대체했습니다.`
      );
    }
  }

  // 전문가 고정 캐시 vs 명시적 전문가 캐시 상한(--cache-ceil-mb)
  // 기본값(0) 또는 해제(-1)일 때는 물리 RAM 50% 강제 상한을 자동 주입하지 않고 bmoe --auto 자체 플래너에 위임합니다.
  const fixedCacheMb = typeof p.bmoe_cache_mb === 'number' && p.bmoe_cache_mb > 0 ? Math.round(p.bmoe_cache_mb) : 0;
  if (fixedCacheMb > 0) {
    if (!hasExtraBmoeFlag(['--cache-mb'])) {
      add(['--cache-mb'], fixedCacheMb);
    }
  } else if ((!probe || !probe.ok || probe.flags.has('--cache-ceil-mb')) && !hasExtraBmoeFlag(['--cache-ceil-mb'])) {
    const rawCeil =
      typeof p.bmoe_cache_ceil_mb === 'number' && Number.isFinite(p.bmoe_cache_ceil_mb)
        ? Math.round(p.bmoe_cache_ceil_mb)
        : 0;
    if (rawCeil > 0) {
      add(['--cache-ceil-mb'], rawCeil);
    }
  }

  // 프리필 마이크로배치 폭(--ubatch):
  // - 8GB~12GB VRAM --auto 모드에서는 CUDA0 MoE 캐시 잠식을 막기 위해 bmoe 자체 플래너에 위임합니다.
  // - 16GB 이상 VRAM(여유 VRAM 충분)에서 수동 오버라이드가 없으면 안전한 프리필 최적화 --ubatch(최대 512)를 전달합니다.
  // - 수동 플래닝(--no-auto) 시에는 preset.ubatch_size를 그대로 전달합니다.
  if (!hasExtraBmoeFlag(['--ubatch'])) {
    if (
      p.bmoe_auto_plan === false &&
      p.ubatch_size > 0 &&
      (!probe || !probe.ok || probe.flags.has('--ubatch'))
    ) {
      add(['--ubatch'], Math.round(p.ubatch_size));
    } else if (
      p.bmoe_auto_plan !== false &&
      p.n_gpu_layers !== 0 &&
      typeof input.gpuVramTotalMb === 'number' &&
      input.gpuVramTotalMb >= 15500 &&
      !(typeof input.gpuVramFreeMb === 'number' && input.gpuVramFreeMb > 0 && input.gpuVramFreeMb < 12288) &&
      probe?.ok &&
      probe.flags.has('--ubatch')
    ) {
      const safeHighVramUbatch =
        p.ubatch_size > 0 && p.ubatch_size <= 512 ? Math.round(p.ubatch_size) : 512;
      add(['--ubatch'], safeHighVramUbatch);
    }
  }

  // 행 조회 테이블 SSD 직독(--row-stream):
  // 명시적 활성화 또는 모델 크기가 물리 RAM 85% 초과 시 자동 활성화(OS 스왑 스래싱 방지)
  const exceedsHostRam = modelBytes > 0 && hostRamMb > 0 && modelBytes > hostRamMb * 1024 * 1024 * 0.85;
  const explicitRowStreamOn = p.bmoe_row_stream === true;
  const autoRowStreamOn =
    !explicitRowStreamOn &&
    !input.disableAutoRowStream &&
    (p.bmoe_row_stream === 'auto' || p.bmoe_auto_plan !== false) &&
    exceedsHostRam;
  if (!hasExtraBmoeFlag(['--row-stream', '--no-row-stream'])) {
    if (explicitRowStreamOn && (!probe || !probe.ok || probe.flags.has('--row-stream'))) {
      add(['--row-stream']);
    } else if (autoRowStreamOn && probe?.ok && probe.flags.has('--row-stream')) {
      add(['--row-stream']);
    }
  }

  // bmoe_prefill_device === 'gpu' is treated as 'auto' (never pass unsupported '--prefill-device gpu')
  // n_gpu_layers === 0일 때는 --devices cpu만 전달하고 중복 --prefill-device cpu 전달을 생략
  if (p.n_gpu_layers === 0) {
    add(['--devices'], 'cpu');
  } else if (p.bmoe_prefill_device === 'cpu') {
    add(['--prefill-device'], 'cpu');
  }

  if (probe?.ok && probe.flags.has('--parent-pid') && !hasExtraBmoeFlag(['--parent-pid'])) {
    add(['--parent-pid'], process.pid);
  }
  const rawBmoeCtxCp =
    typeof p.bmoe_ctx_checkpoints === 'number' && Number.isFinite(p.bmoe_ctx_checkpoints)
      ? Math.min(64, Math.max(-1, Math.round(p.bmoe_ctx_checkpoints)))
      : -1;
  const effectiveBmoeCtxCp =
    rawBmoeCtxCp === 0
      ? 0
      : rawBmoeCtxCp < 0 || rawBmoeCtxCp === 16
        ? resolveAdaptiveBmoeCtxCheckpoints(effectiveCtxSize, hostRamMb, modelBytes)
        : rawBmoeCtxCp;
  if (effectiveBmoeCtxCp > 0 && probe?.ok && probe.flags.has('--ctx-checkpoints') && !hasExtraBmoeFlag(['--ctx-checkpoints'])) {
    add(['--ctx-checkpoints'], effectiveBmoeCtxCp);
  }

  // 투기적 디코딩 (MTP / 외부 드래프트 모델)
  const mtpEnabled =
    input.specMtpEnabled !== undefined
      ? Boolean(input.specMtpEnabled)
      : p.specMtpEnabled === true || p.speculative_mode === 'draft-mtp';
  const hasExplicitSpecMode = hasExtraBmoeFlag(['--mtp', '--drafter', '--ngram']);

  const addBmoeDraftWidth = (useMtpDefault: boolean) => {
    if (hasExtraBmoeFlag(['--draft'])) return;
    let clampedDraft: number;
    if (useMtpDefault && typeof input.specMtpDraftMax === 'number' && Number.isFinite(input.specMtpDraftMax)) {
      clampedDraft = Math.max(1, Math.min(8, Math.round(input.specMtpDraftMax)));
    } else if (useMtpDefault && p.spec_draft_n_max === 16) {
      const fallbackDraft =
        typeof p.specMtpDraftMax === 'number' && Number.isFinite(p.specMtpDraftMax)
          ? p.specMtpDraftMax
          : 4;
      clampedDraft = Math.max(1, Math.min(8, Math.round(fallbackDraft)));
    } else {
      const rawDraft =
        typeof p.spec_draft_n_max === 'number' && Number.isFinite(p.spec_draft_n_max)
          ? Math.round(p.spec_draft_n_max)
          : 4;
      clampedDraft = Math.max(1, Math.min(8, rawDraft));
      if (rawDraft > 8) {
        warnings.push(
          `BigMoeOnEdge의 --draft 최대값은 8이어서 설정값(${rawDraft})을 8로 제한했습니다.`
        );
      }
    }
    add(['--draft'], clampedDraft);
  };

  const addBmoePMin = () => {
    if (
      typeof p.spec_draft_p_min === 'number' &&
      Number.isFinite(p.spec_draft_p_min) &&
      p.spec_draft_p_min > 0 &&
      !hasExtraBmoeFlag(['--mtp-p-min'])
    ) {
      const clampedPMin = Math.max(0, Math.min(1, p.spec_draft_p_min));
      add(['--mtp-p-min'], clampedPMin);
    }
  };

  const computeBmoeSpecLowVramGuard = (specPath: string, explicitSizeBytes?: number): boolean => {
    const hasFreeVramTelemetry =
      typeof input.gpuVramFreeMb === 'number' && Number.isFinite(input.gpuVramFreeMb) && input.gpuVramFreeMb > 0;
    if (hasFreeVramTelemetry) {
      const modelMb = modelBytes / (1024 * 1024);
      const estDenseMb = modelMb > 0 ? Math.min(3584, Math.max(1200, Math.round(modelMb * 0.14))) : 1536;
      const kvPer1k = (kvBytesPer1kTokensMb(p.cache_type_k) + kvBytesPer1kTokensMb(p.cache_type_v)) / 2;
      const estKvMb = Math.round((Math.max(1024, p.ctx_size) / 1024) * kvPer1k);
      const estSpecMb = estimateBmoeMtpHeadMb(specPath, explicitSizeBytes, modelBytes);
      const requiredFreeMb = estDenseMb + estKvMb + estSpecMb + 1536;
      const totalTooSmall =
        typeof input.gpuVramTotalMb === 'number' && input.gpuVramTotalMb > 0 && input.gpuVramTotalMb < 6000;
      return totalTooSmall || input.gpuVramFreeMb! < requiredFreeMb;
    }
    return (
      typeof input.gpuVramTotalMb === 'number' &&
      input.gpuVramTotalMb > 0 &&
      input.gpuVramTotalMb <= 9000 &&
      modelBytes > input.gpuVramTotalMb * 1024 * 1024
    );
  };

  if (mtpEnabled) {
    const externalMtpPath = (input.specMtpModelPath || input.draftModelPath || '').trim();
    const missingBuiltinMtpHead = !externalMtpPath && input.modelHasMtpHead === false;
    if (missingBuiltinMtpHead) {
      warnings.push('모델 메타데이터에서 MTP 헤드 텐서가 확인되지 않아 --mtp 자동 활성화를 건너뛰었습니다.');
    } else {
      if (!hasExplicitSpecMode) {
        add(['--mtp']);
      }
      if (externalMtpPath) {
        if (!hasExtraBmoeFlag(['--mtp-head'])) {
          add(['--mtp-head'], externalMtpPath);
        }
        const lowVramGuard = computeBmoeSpecLowVramGuard(externalMtpPath, input.mtpHeadSizeBytes);
        if (
          input.cudaAvailable === true &&
          !lowVramGuard &&
          p.n_gpu_layers !== 0 &&
          (!probe || !probe.ok || probe.flags.has('--mtp-head-on-devices')) &&
          !hasExtraBmoeFlag(['--mtp-head-on-devices', '--no-mtp-head-on-devices'])
        ) {
          add(['--mtp-head-on-devices']);
        } else if (
          lowVramGuard &&
          probe?.ok &&
          probe.flags.has('--no-mtp-head-on-devices') &&
          !hasExtraBmoeFlag(['--mtp-head-on-devices', '--no-mtp-head-on-devices'])
        ) {
          add(['--no-mtp-head-on-devices']);
        }
      }
      addBmoeDraftWidth(true);
      addBmoePMin();
    }
  } else if (p.speculative_mode === 'draft-model') {
    const drafterPath = (input.draftModelPath || '').trim();
    if (drafterPath) {
      if (!hasExplicitSpecMode) {
        add(['--drafter']);
      }
      if (!hasExtraBmoeFlag(['--drafter-file'])) {
        add(['--drafter-file'], drafterPath);
      }
      const lowVramGuard = computeBmoeSpecLowVramGuard(drafterPath);
      if (
        input.cudaAvailable === true &&
        !lowVramGuard &&
        p.n_gpu_layers !== 0 &&
        (!probe || !probe.ok || probe.flags.has('--drafter-on-devices')) &&
        !hasExtraBmoeFlag(['--drafter-on-devices', '--no-drafter-on-devices'])
      ) {
        add(['--drafter-on-devices']);
      } else if (
        lowVramGuard &&
        probe?.ok &&
        probe.flags.has('--no-drafter-on-devices') &&
        !hasExtraBmoeFlag(['--drafter-on-devices', '--no-drafter-on-devices'])
      ) {
        add(['--no-drafter-on-devices']);
      }
      addBmoeDraftWidth(false);
      addBmoePMin();
    }
  }

  const strippedHexagon: string[] = [];
  for (const group of extraGroups) {
    const flag = (group[0] || '').toLowerCase();
    const joined = group.join(' ').toLowerCase();
    if (flag === '--host' || flag === '--port' || flag === '-m' || flag === '--model') continue;
    const isHexagonOnly =
      flag.includes('hexagon') ||
      flag.includes('htp') ||
      flag === '--cdsp' ||
      ((flag === '--device' || flag === '-dev' || flag === '--backend') && /hexagon|htp|cdsp/.test(joined));
    if (isHexagonOnly) {
      strippedHexagon.push(group[0]);
      continue;
    }
    g.push(group);
  }

  const filtered = filterArgsByHelp(g, probe);
  const droppedFlags = [...unsupported, ...filtered.droppedFlags, ...strippedHexagon];
  if (strippedHexagon.length > 0) {
    warnings.push(`PC CUDA 경로에서 Android Hexagon 전용 옵션을 제외했습니다: ${[...new Set(strippedHexagon)].join(', ')}`);
  }
  const uniqueDropped = [...new Set([...unsupported, ...filtered.droppedFlags])];
  if (uniqueDropped.length > 0) {
    warnings.push(`현재 bmoe-server가 지원하지 않아 제외한 옵션: ${uniqueDropped.join(', ')}`);
  }
  return { args: filtered.args, warnings, droppedFlags, preset: effectivePreset };
}

/** llama-server 실행 인자를 만듭니다. 현재 바이너리가 지원하는 플래그만 남깁니다. */
export function buildLlamaArgs(input: LlamaArgsInput): LlamaArgsResult {
  const { preset: guarded, warnings } = applyLlmSafetyGuards(input.preset);
  const p = guarded;
  const probe = input.probe;
  const g: ArgGroup[] = [];
  const unsupported: string[] = [];
  const add = (aliases: string[], ...values: Array<string | number>) => {
    const flag = pickFlag(probe, aliases);
    if (flag) g.push([flag, ...values.map(String)]);
    else unsupported.push(aliases[0]);
  };
  /** 자동 최적화 플래그: 구버전 바이너리·최소 프로브가 미지원이면 경고 없이 생략합니다. */
  const addAuto = (aliases: string[], ...values: Array<string | number>) => {
    const flag = pickFlag(probe, aliases);
    if (flag) g.push([flag, ...values.map(String)]);
  };
  const extraGroups = groupExtraArgs(p.extra_args);
  const hasExtraFlag = (flags: string[]) =>
    extraGroups.some((grp) => {
      const f = (grp[0] || '').toLowerCase();
      return flags.some((t) => f === t.toLowerCase() || f.startsWith(`${t.toLowerCase()}=`));
    });
  const autoThreads = resolveAutoLlmThreads(input.cpu);

  const mtpEnabledForPlan =
    input.specMtpEnabled !== undefined
      ? Boolean(input.specMtpEnabled)
      : p.specMtpEnabled === true || p.speculative_mode === 'draft-mtp';
  const hasExplicitMoeFlags = hasExtraFlag(['--cpu-moe', '-cmoe', '--n-cpu-moe', '-ncmoe', '--moe-cache-mib', '--override-tensor', '-ot']);
  const hasExplicitTensorSplit = hasExtraFlag(['--ts', '-ts', '--tensor-split']);
  const moeAutoPlan = planLlamaMoeGpuCache({
    preset: p,
    probe,
    isMoeModel: input.isMoeModel,
    modelSizeBytes: input.modelSizeBytes,
    gpuVramTotalMb: input.gpuVramTotalMb,
    gpuVramFreeMb: input.gpuVramFreeMb,
    mtpEnabled: mtpEnabledForPlan,
    hasExplicitMoeFlags,
    hasExplicitTensorSplit,
  });

  g.push(['-m', input.modelPath]);
  g.push(['--host', input.host]);
  g.push(['--port', String(input.port)]);
  add(['--no-webui']);

  // 오프로드 / 메모리 배치 (VRAM 초과 MoE 모델은 --fit on 대신 --fit off -ngl 999 --cpu-moe --moe-cache-mib 자동 적용)
  if (moeAutoPlan.enabled) {
    add(['--fit'], 'off');
    add(['-ngl', '--gpu-layers', '--n-gpu-layers'], 999);
    add(['--cpu-moe', '-cmoe']);
    add(['--moe-cache-mib'], moeAutoPlan.moeCacheMib);
  } else {
    add(['--fit'], p.fit);
    if (p.fit === 'on') add(['--fitc', '--fit-ctx'], p.fit_ctx);
    if (typeof p.n_gpu_layers === 'number') add(['-ngl', '--gpu-layers', '--n-gpu-layers'], p.n_gpu_layers);
    if (p.cpu_moe) add(['--cpu-moe', '-cmoe']);
    else if (p.n_cpu_moe > 0) add(['--n-cpu-moe', '-ncmoe'], p.n_cpu_moe);
    if (
      typeof p.moe_cache_mb === 'number' &&
      p.moe_cache_mb > 0 &&
      (!probe || !probe.ok || probe.flags.has('--moe-cache-mib')) &&
      !hasExtraFlag(['--moe-cache-mib'])
    ) {
      add(['--moe-cache-mib'], Math.round(p.moe_cache_mb));
    }
  }
  for (const ot of p.override_tensor) {
    if (ot.trim()) add(['--override-tensor', '-ot'], ot.trim());
  }
  if (!p.kv_offload) add(['--no-kv-offload', '-nkvo']);
  else add(['--kv-offload', '-kvo']);
  // 로딩 방식: 최신 빌드는 --load-mode, 이전 빌드는 --mmap / --no-mmap / --mlock
  // --cpu-moe 자동 고속화 시 mmap은 CPU 전문가 텐서 페이지폴트 병목(경고: consider using --load-mode none)을 유발하므로 none으로 전환
  const effectiveLoadMode =
    moeAutoPlan.enabled && p.load_mode === 'mmap' ? 'no-mmap' : p.load_mode;
  const hasLoadMode = !probe || !probe.ok || probe.flags.has('--load-mode') || probe.flags.has('-lm');
  if (hasLoadMode) {
    add(['--load-mode', '-lm'], effectiveLoadMode === 'no-mmap' ? 'none' : effectiveLoadMode);
  } else if (effectiveLoadMode === 'no-mmap') {
    add(['--no-mmap']);
  } else if (effectiveLoadMode === 'mlock') {
    add(['--mlock']);
  } else {
    add(['--mmap']);
  }
  // SSD 지연 로딩(--lazy-mode): 명시 설정 또는 Qwen4 Engram(per_layer_token_embd) 자동 승격
  const hasEngramCpuOverride =
    Array.isArray(p.override_tensor) && p.override_tensor.some((s) => /per_layer_token_embd/i.test(s));
  const explicitLazyMode = p.lazy_mode === 'on' || p.lazy_mode === 'off';
  const effectiveLazyMode = explicitLazyMode ? p.lazy_mode : hasEngramCpuOverride ? 'on' : 'auto';
  if ((effectiveLazyMode === 'on' || effectiveLazyMode === 'off') && !hasExtraFlag(['--lazy-mode'])) {
    const canInjectLazyMode = explicitLazyMode
      ? !probe || !probe.ok || probe.flags.has('--lazy-mode')
      : Boolean(probe?.ok && probe.flags.has('--lazy-mode'));
    if (canInjectLazyMode) {
      add(['--lazy-mode'], effectiveLazyMode);
    }
  }
  add(['--split-mode', '-sm'], p.split_mode);
  add(['--main-gpu', '-mg'], p.main_gpu);

  // 어텐션 / KV 캐시
  const effectiveFlashAttn = moeAutoPlan.enabled ? 'on' : p.flash_attn;
  const faFlag = pickFlag(probe, ['--flash-attn', '-fa']);
  if (faFlag) {
    if (flashAttnValueStyle(probe)) g.push([faFlag, effectiveFlashAttn]);
    else if (effectiveFlashAttn === 'on') g.push([faFlag]);
  }
  add(['--cache-type-k', '-ctk'], moeAutoPlan.enabled ? moeAutoPlan.cacheTypeK : p.cache_type_k);
  add(['--cache-type-v', '-ctv'], moeAutoPlan.enabled ? moeAutoPlan.cacheTypeV : p.cache_type_v);
  if (p.swa_full) add(['--swa-full']);

  // 컨텍스트 / 배치 / 스레드
  add(['--ctx-size', '-c'], p.ctx_size);
  add(['--batch-size', '-b'], moeAutoPlan.enabled ? moeAutoPlan.batchSize : p.batch_size);
  add(['--ubatch-size', '-ub'], moeAutoPlan.enabled ? moeAutoPlan.ubatchSize : p.ubatch_size);
  add(['--parallel', '-np'], p.parallel);
  if (p.threads > 0) {
    add(['--threads', '-t'], p.threads);
  } else if (!hasExtraFlag(['--threads', '-t'])) {
    addAuto(['--threads', '-t'], autoThreads.threads);
  }
  if (p.threads_batch > 0) {
    add(['--threads-batch', '-tb'], p.threads_batch);
  } else if (!hasExtraFlag(['--threads-batch', '-tb'])) {
    addAuto(['--threads-batch', '-tb'], autoThreads.threadsBatch);
  }
  if (p.prio !== 0) {
    add(['--prio'], p.prio);
  } else if (process.platform === 'win32' && probe?.ok && probe.flags.has('--prio') && !hasExtraFlag(['--prio'])) {
    addAuto(['--prio'], 1);
  }

  // 부팅 가속 · 컨텍스트 적응형 체크포인트 · 비-SWA 캐시 재사용 · NVMe KV 슬롯 캐시
  if (probe?.ok && probe.flags.has('--no-warmup') && !hasExtraFlag(['--no-warmup'])) {
    add(['--no-warmup']);
  }
  const autoLlamaCtxCp = resolveAdaptiveLlamaCtxCheckpoints(p.ctx_size);
  if (
    probe?.ok &&
    (probe.flags.has('--ctx-checkpoints') || probe.flags.has('-ctxcp')) &&
    !hasExtraFlag(['--ctx-checkpoints', '-ctxcp'])
  ) {
    add(['--ctx-checkpoints', '-ctxcp'], autoLlamaCtxCp);
  }
  const isSwaModel =
    typeof input.isSwaModel === 'boolean' ? input.isSwaModel : isSwaOrHybridModelPath(input.modelPath);
  if (
    !isSwaModel &&
    probe?.ok &&
    probe.flags.has('--cache-reuse') &&
    !hasExtraFlag(['--cache-reuse'])
  ) {
    add(['--cache-reuse'], 256);
  }
  if (
    input.slotSaveDir &&
    probe?.ok &&
    probe.flags.has('--slot-save-path') &&
    !hasExtraFlag(['--slot-save-path'])
  ) {
    add(['--slot-save-path'], input.slotSaveDir);
  }

  // MTP / 투기적 디코딩
  const mtpEnabled =
    input.specMtpEnabled !== undefined
      ? Boolean(input.specMtpEnabled)
      : p.specMtpEnabled === true || p.speculative_mode === 'draft-mtp';
  const mtpCaps = probeLlamaMtpCapabilities(probe);
  if (mtpEnabled) {
    const externalMtpPath = (input.specMtpModelPath || input.draftModelPath || '').trim();
    const missingBuiltinMtpHead = !externalMtpPath && input.modelHasMtpHead === false;
    if (missingBuiltinMtpHead) {
      warnings.push('모델 메타데이터에서 MTP 헤드 텐서가 확인되지 않아 --mtp 자동 활성화를 건너뛰었습니다.');
    } else if (mtpCaps.mtpSupported && mtpCaps.bestMtpSpecType) {
      if (!hasExtraFlag(['--spec-type'])) {
        add(['--spec-type'], mtpCaps.bestMtpSpecType);
      }
      if (externalMtpPath && !hasExtraFlag(['--spec-draft-model', '--model-draft', '-md'])) {
        add(['--spec-draft-model', '--model-draft', '-md'], externalMtpPath);
      }
      const candidateDraftMax =
        input.specMtpDraftMax !== undefined
          ? input.specMtpDraftMax
          : p.specMtpEnabled && p.specMtpDraftMax !== undefined && p.spec_draft_n_max === 16
            ? p.specMtpDraftMax
            : p.spec_draft_n_max;
      const rawDraftMax = Number.isFinite(candidateDraftMax)
        ? Math.max(1, Math.min(4, Math.round(candidateDraftMax)))
        : 2;
      if (!hasExtraFlag(['--spec-draft-n-max', '--draft-max', '--draft', '--draft-n'])) {
        add(['--spec-draft-n-max', '--draft-max', '--draft', '--draft-n'], rawDraftMax);
      }
      if (!hasExtraFlag(['--spec-draft-p-min', '--draft-p-min'])) {
        add(['--spec-draft-p-min', '--draft-p-min'], p.spec_draft_p_min);
      }
    } else {
      warnings.push('현재 llama-server 바이너리가 MTP 추측 디코딩을 지원하지 않아 제외했습니다.');
    }
  } else if (p.speculative_mode !== 'none') {
    if (input.draftModelPath && !hasExtraFlag(['--spec-draft-model', '--model-draft', '-md'])) {
      add(['--spec-draft-model', '--model-draft', '-md'], input.draftModelPath);
    }
    if (!hasExtraFlag(['--spec-draft-n-max', '--draft-max', '--draft', '--draft-n'])) {
      add(['--spec-draft-n-max', '--draft-max', '--draft', '--draft-n'], p.spec_draft_n_max);
    }
    if (!hasExtraFlag(['--spec-draft-p-min', '--draft-p-min'])) {
      add(['--spec-draft-p-min', '--draft-p-min'], p.spec_draft_p_min);
    }
  }

  // 템플릿
  if (p.jinja) add(['--jinja']);
  else add(['--no-jinja']);
  if (p.enable_thinking === 'on' || p.enable_thinking === 'off') {
    add(['--chat-template-kwargs'], JSON.stringify({ enable_thinking: p.enable_thinking === 'on' }));
  }

  // 사용자 추가 인자 (PC CUDA 경로에서 Android Hexagon 전용 플래그 차단)
  const strippedHexagon: string[] = [];
  for (const group of extraGroups) {
    const flag = (group[0] || '').toLowerCase();
    const joined = group.join(' ').toLowerCase();
    const isHexagonOnly =
      flag.includes('hexagon') ||
      flag.includes('htp') ||
      ((flag === '--device' || flag === '-dev' || flag === '--backend') && /hexagon|htp|cdsp/.test(joined));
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
    warnings.push(`PC CUDA 경로에서 Android Hexagon 전용 옵션을 제외했습니다: ${[...new Set(strippedHexagon)].join(', ')}`);
  }
  const nonHex = [...new Set([...unsupported, ...filtered.droppedFlags])];
  if (nonHex.length > 0) {
    warnings.push(`현재 llama-server가 지원하지 않아 제외한 옵션: ${nonHex.join(', ')}`);
  }
  return { args, warnings, droppedFlags, preset: p };
}

const INT32_MAX = 2147483647;
const UINT32_MAX = 4294967295;

function toFiniteNumber(value: unknown): number | null {
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  if (typeof value === 'string' && value.trim() !== '') {
    const parsed = Number(value);
    if (Number.isFinite(parsed)) return parsed;
  }
  return null;
}

/**
 * 최신 llama-server 스키마 제약(server-schema.cpp)에 맞춰 요청 본문의 샘플링·제어 필드를 정규화합니다.
 * - repeat_last_n / dry_penalty_last_n 등 음수 센티넬(-1 등)을 허용하지 않는 필드는 음수·비정상 값이면 제거해 서버 기본값을 사용합니다.
 */
export function sanitizeChatCompletionBody(
  body: Record<string, unknown>,
  preset?: Pick<LlmPreset, 'parallel'>
): Record<string, unknown> {
  const out: Record<string, unknown> = { ...body };

  const clampOrDropInt = (key: string, min: number, max: number) => {
    if (!(key in out)) return;
    if (out[key] === undefined || out[key] === null) {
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

  const clampOrDropFloat = (key: string, min: number, max: number) => {
    if (!(key in out)) return;
    if (out[key] === undefined || out[key] === null) {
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

  // llama-server hard_limits(0, INT32_MAX): 음수 센티넬(-1 등) 전송 시 400 오류 발생
  clampOrDropInt('repeat_last_n', 0, INT32_MAX);
  clampOrDropInt('dry_penalty_last_n', 0, INT32_MAX);
  clampOrDropInt('dry_allowed_length', 0, INT32_MAX);
  clampOrDropInt('min_keep', 0, INT32_MAX);
  clampOrDropInt('n_indent', 0, INT32_MAX);
  clampOrDropInt('n_discard', 0, INT32_MAX);
  clampOrDropInt('n_cache_reuse', 0, INT32_MAX);

  // hard_limits(1, n_parallel)
  const maxParallel = Math.max(1, Math.round(preset?.parallel ?? 1));
  clampOrDropInt('n_cmpl', 1, maxParallel);
  clampOrDropInt('n', 1, maxParallel);

  // hard_limits(0.0, 0.99)
  clampOrDropFloat('adaptive_decay', 0, 0.99);

  // 구형 reasoning_budget 키는 reasoning_budget_tokens로 이관하고 삭제해 llama-server 400 오류 방지
  if ('reasoning_budget' in out) {
    if (out.reasoning_budget_tokens === undefined || out.reasoning_budget_tokens === null) {
      out.reasoning_budget_tokens = out.reasoning_budget;
    }
    delete out.reasoning_budget;
  }

  // hard_limits(-1, INT32_MAX)
  clampOrDropInt('n_predict', -1, INT32_MAX);
  clampOrDropInt('n_keep', -1, INT32_MAX);
  clampOrDropInt('reasoning_budget_tokens', -1, INT32_MAX);
  clampOrDropInt('sse_ping_interval', -1, INT32_MAX);
  clampOrDropInt('t_max_predict_ms', -1, INT32_MAX);

  // OpenAI 호환 max_tokens / max_completion_tokens: 0 이하(-1 포함)는 제거해 무제한 기본값 유지
  clampOrDropInt('max_tokens', 1, INT32_MAX);
  clampOrDropInt('max_completion_tokens', 1, INT32_MAX);

  // 기타 샘플링 필드 범위 검증 (음수 센티넬 방어)
  clampOrDropInt('top_k', 0, INT32_MAX);
  clampOrDropFloat('top_p', 0, 1);
  clampOrDropFloat('min_p', 0, 1);
  clampOrDropFloat('xtc_probability', 0, 1);
  clampOrDropFloat('xtc_threshold', 0, 1);
  clampOrDropFloat('temperature', 0, 100);
  clampOrDropFloat('repeat_penalty', 0, 100);
  clampOrDropFloat('repetition_penalty', 0, 100);
  clampOrDropFloat('dynatemp_range', 0, 100);
  clampOrDropFloat('dry_multiplier', 0, 100);
  clampOrDropInt('mirostat', 0, 2);
  clampOrDropInt('seed', -1, UINT32_MAX);

  // dry_sequence_breakers는 빈 배열이면 llama-server가 400 반환
  if ('dry_sequence_breakers' in out) {
    const breakers = out.dry_sequence_breakers;
    if (!Array.isArray(breakers) || breakers.length === 0) delete out.dry_sequence_breakers;
  }

  return out;
}

/** 요청별 샘플링 값 병합 (요청 > 프리셋) + 단일 패스 llama-server 스키마 정규화 */
export function mergeSamplingBody(
  body: Record<string, unknown>,
  preset: LlmPreset,
  opts?: { engineKind?: ActiveLlmEngineKind }
): Record<string, unknown> {
  const out: Record<string, unknown> = { ...body };
  const fillNumeric = (key: string, value: unknown, minValid?: number) => {
    const cur = out[key];
    if (cur === undefined || cur === null) {
      out[key] = value;
      return;
    }
    if (minValid !== undefined) {
      const n = toFiniteNumber(cur);
      if (n === null || n < minValid) {
        out[key] = value;
      }
    }
  };
  fillNumeric('temperature', preset.temperature, 0);
  fillNumeric('top_p', preset.top_p, 0);
  fillNumeric('top_k', preset.top_k, 0);
  fillNumeric('min_p', preset.min_p, 0);
  fillNumeric('repeat_penalty', preset.repeat_penalty, 0);
  fillNumeric('presence_penalty', preset.presence_penalty);
  fillNumeric('frequency_penalty', preset.frequency_penalty);
  if (preset.seed >= 0) fillNumeric('seed', preset.seed, -1);

  const curMaxTokens = toFiniteNumber(out.max_tokens);
  const curMaxCompletionTokens = toFiniteNumber(out.max_completion_tokens);
  const hasValidMaxTokens =
    (curMaxTokens !== null && curMaxTokens >= 1) ||
    (curMaxCompletionTokens !== null && curMaxCompletionTokens >= 1);
  if (preset.max_tokens > 0 && !hasValidMaxTokens) {
    out.max_tokens = preset.max_tokens;
  }

  // 구형 reasoning_budget 키를 reasoning_budget_tokens로 우선 이관
  if ('reasoning_budget' in out) {
    if (out.reasoning_budget_tokens === undefined || out.reasoning_budget_tokens === null) {
      out.reasoning_budget_tokens = out.reasoning_budget;
    }
    delete out.reasoning_budget;
  }

  if (preset.enable_thinking === 'off') {
    if (out.chat_template_kwargs === undefined) {
      out.chat_template_kwargs = { enable_thinking: false };
    }
    const curBudget = toFiniteNumber(out.reasoning_budget_tokens);
    if (curBudget === null || curBudget < -1) {
      out.reasoning_budget_tokens = 0;
    }
  } else if (preset.enable_thinking === 'on' && out.chat_template_kwargs === undefined) {
    out.chat_template_kwargs = { enable_thinking: true };
  }
  if ((opts?.engineKind === 'llama' || opts?.engineKind === 'bmoe') && out.cache_prompt === undefined) {
    out.cache_prompt = true;
  }
  if (opts?.engineKind === 'bmoe') {
    delete out.tools;
    delete out.tool_choice;
  } else if (opts?.engineKind === 'llama') {
    if (!Array.isArray(out.tools) || out.tools.length === 0) {
      delete out.tools;
      delete out.tool_choice;
    }
  }
  return sanitizeChatCompletionBody(out, preset);
}
