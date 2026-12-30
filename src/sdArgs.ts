import os from 'node:os';
import { normalizeFsPath } from './config';
import { filterArgsByHelp, groupExtraArgs, pickFlag, type ArgGroup, type HelpProbe } from './flagGuard';
import { detectCpu } from './gpu';
import type { CpuInfo, GpuInfo, SdLoraApplyMode, SdPreset } from './types';

let cachedSdCpuInfo: CpuInfo | null = null;

function resolveAutoSdThreads(cpu?: Partial<CpuInfo>): number {
  const info =
    cpu && typeof cpu.recommendedThreads === 'number' && cpu.recommendedThreads > 0
      ? cpu
      : (cachedSdCpuInfo ?? (cachedSdCpuInfo = detectCpu()));
  const logical = Math.max(1, Math.round(info.logicalCores || os.cpus().length || 4));
  const raw = Math.round(info.recommendedThreads || info.performanceCores || Math.max(2, Math.floor(logical / 2)));
  return Math.max(1, Math.min(logical, raw));
}

export interface SdArgsInput {
  host: string;
  port: number;
  checkpointPath?: string;
  diffusionModelPath?: string;
  highNoiseDiffusionModelPath?: string;
  vaePath?: string;
  taePath?: string;
  taePreviewOnly?: boolean;
  clipLPath?: string;
  clipGPath?: string;
  t5xxlPath?: string;
  llmEncoderPath?: string;
  clipVisionPath?: string;
  tokenizerPath?: string;
  upscalerModelPath?: string;
  hiresUpscalersDir?: string;
  loraDir?: string;
  modelDirs?: string[];
  gpu?: (Pick<GpuInfo, 'backend' | 'computeCap' | 'smArch' | 'deviceName'> & Partial<Pick<GpuInfo, 'vramTotalMb' | 'vramFreeMb'>>) | null;
  cpu?: Partial<CpuInfo>;
  cfgScale?: number;
  forceBatchedCfgOff?: boolean;
  isVideo?: boolean;
  textEncoderBytes?: number;
  forceVaeOnCpu?: boolean;
  forceClipOnCpu?: boolean;
  forceOffloadToCpu?: boolean;
  logger?: (msg: string) => void;
  preset: SdPreset;
  probe: HelpProbe | null;
}

export function resolveEffectiveSdBatchedCfg(opts: {
  preset: SdPreset;
  gpu?: SdArgsInput['gpu'];
  cfgScale?: number;
  forceOff?: boolean;
}): 'on' | 'off' {
  if (opts.forceOff) return 'off';
  const hasCfg = typeof opts.cfgScale === 'number' && Number.isFinite(opts.cfgScale);
  if (hasCfg && opts.cfgScale! <= 1.0) return 'off';
  if (opts.preset.batched_cfg === 'on') return 'on';
  if (opts.preset.offload_to_cpu) return 'off';
  if (!opts.gpu || opts.gpu.backend === 'cpu') return 'off';
  const totalVramMb = typeof opts.gpu.vramTotalMb === 'number' && Number.isFinite(opts.gpu.vramTotalMb) ? opts.gpu.vramTotalMb : 0;
  const freeVramMb = typeof opts.gpu.vramFreeMb === 'number' && Number.isFinite(opts.gpu.vramFreeMb) ? opts.gpu.vramFreeMb : 0;
  if (totalVramMb < 12288) return 'off';
  if (freeVramMb > 0 && freeVramMb < 9216) return 'off';
  return hasCfg && opts.cfgScale! > 1.0 ? 'on' : 'off';
}

export interface SdArgsResult {
  args: string[];
  warnings: string[];
  droppedFlags: string[];
}

const VALID_PREDICTIONS = new Set([
  'eps',
  'v',
  'edm_v',
  'flow',
  'flux_flow',
  'sefi_flow',
  'minit2i_flow',
  'sensenova_u1_flow',
  'flux3_flow',
  'h3_av_flow',
  'ming_image_flow',
]);
const VALID_VAE_FORMATS = new Set(['flux', 'sd3', 'flux2', 'wan']);
const VALID_RNG_TYPES = new Set(['std_default', 'cuda', 'cpu']);
const VALID_LORA_APPLY_MODES = new Set<SdLoraApplyMode>(['auto', 'immediately', 'at_runtime', 'merge', 'forward']);

function normalizePrediction(raw?: string): string {
  const clean = (raw || '').trim().toLowerCase();
  if (!clean || clean === 'default') return '';
  if (clean === 'sd3_flow' || clean === 'flux2_flow') return 'flow';
  return VALID_PREDICTIONS.has(clean) ? clean : '';
}

function normalizeVaeFormat(raw?: string): string {
  const clean = (raw || '').trim().toLowerCase();
  if (!clean || clean === 'default' || clean === 'auto') return '';
  return VALID_VAE_FORMATS.has(clean) ? clean : '';
}

function normalizeRng(raw?: string): string {
  const clean = (raw || '').trim().toLowerCase();
  if (!clean || clean === 'default') return '';
  return VALID_RNG_TYPES.has(clean) ? clean : '';
}

export function normalizeLoraApplyMode(raw?: string): SdLoraApplyMode {
  const clean = (raw || '').trim().toLowerCase() as SdLoraApplyMode | '' | 'default';
  if (!clean || clean === 'default' || clean === 'auto') return 'auto';
  return VALID_LORA_APPLY_MODES.has(clean) ? clean : 'auto';
}

function parseGpuSmVersion(gpu?: SdArgsInput['gpu']): number {
  if (!gpu) return 0;
  const smMatch = String(gpu.smArch || '').match(/(\d+)/);
  if (smMatch) {
    const n = Number.parseInt(smMatch[1], 10);
    if (Number.isFinite(n) && n > 0) return n;
  }
  const ccMatch = String(gpu.computeCap || '').match(/^(\d+)(?:\.(\d+))?/);
  if (ccMatch) {
    const major = Number.parseInt(ccMatch[1], 10);
    const minor = ccMatch[2] ? Number.parseInt(ccMatch[2], 10) : 0;
    if (Number.isFinite(major) && Number.isFinite(minor)) return major * 10 + minor;
  }
  return 0;
}

function isBlackwellGpu(gpu?: SdArgsInput['gpu']): boolean {
  if (!gpu) return false;
  if (parseGpuSmVersion(gpu) >= 100) return true;
  if (/\bRTX\s*50\d{2}\b|\bB[12]00\b|\bBlackwell\b/i.test(String(gpu.deviceName || ''))) return true;
  return false;
}

function isAdaOrHopperGpu(gpu?: SdArgsInput['gpu']): boolean {
  if (!gpu) return false;
  const sm = parseGpuSmVersion(gpu);
  if (sm >= 89 && sm < 100) return true;
  if (/\bRTX\s*40\d{2}\b|\bL40S?\b|\bL4\b|\bH100\b|\bH200\b|\bAda\b|\bHopper\b/i.test(String(gpu.deviceName || ''))) {
    return true;
  }
  return false;
}

function probeSupportsAttnToken(probe: HelpProbe | null, token: 'sage2' | 'sage3'): boolean {
  if (!probe || !probe.ok || !probe.flags.has('--attn-type')) return false;
  const re =
    token === 'sage3'
      ? /(?<![A-Za-z0-9_+-])sage3(?![A-Za-z0-9_+-])/i
      : /(?<![A-Za-z0-9_+-])sage2(?![A-Za-z0-9_+-])/i;
  return re.test(probe.text || '');
}

function resolveAutoSageAttn(
  raw: string,
  gpu: SdArgsInput['gpu'],
  probe: HelpProbe | null
): string {
  const low = raw.trim().toLowerCase();
  if (low !== 'sage' && low !== 'auto') return raw;
  if (!gpu || gpu.backend !== 'cuda') return low === 'auto' ? 'sage' : raw;
  if (isBlackwellGpu(gpu)) {
    if (probeSupportsAttnToken(probe, 'sage3')) return 'sage3';
    if (probeSupportsAttnToken(probe, 'sage2')) return 'sage2';
    return 'sage';
  }
  if (isAdaOrHopperGpu(gpu)) {
    if (probeSupportsAttnToken(probe, 'sage2')) return 'sage2';
    return 'sage';
  }
  return 'sage';
}

const ADVANCED_ATTN_TOKEN_RE = /(?:^|[=,])(sage(?:\d+(?:\+\+)?)?|int8|i8|sol|spark)(?=$|,)/i;
const SAGE3_TOKEN_RE = /(^|[=,])sage3(?=$|,)/gi;

function sanitizeAttnTypeExpr(
  raw: string,
  gpu: SdArgsInput['gpu'],
  guardWarnings: string[]
): string {
  const clean = raw.trim();
  if (!clean) return '';
  if (SAGE3_TOKEN_RE.test(clean) && !isBlackwellGpu(gpu)) {
    SAGE3_TOKEN_RE.lastIndex = 0;
    const downgraded = clean.replace(SAGE3_TOKEN_RE, '$1sage2');
    guardWarnings.push(
      '비-Blackwell GPU에서는 sage3가 지원되지 않아 sage2로 자동 조정했습니다.'
    );
    return downgraded;
  }
  SAGE3_TOKEN_RE.lastIndex = 0;
  return clean;
}

function resolveFlashAttnValue(p: SdPreset): string {
  const explicitMode = (p.flash_attn_mode || '').trim();
  if (explicitMode) return explicitMode;
  if (typeof p.flash_attn === 'string') {
    const clean = p.flash_attn.trim();
    const low = clean.toLowerCase();
    if (!clean || low === 'false' || low === '0') return '';
    if (low === 'true' || low === '1') return 'off,diffusion=on,vae=on';
    return clean;
  }
  if (p.flash_attn === true) return 'off,diffusion=on,vae=on';
  return '';
}

export function resolveEffectiveLoraApplyMode(args: string[], preset: SdPreset): string {
  for (let i = args.length - 1; i >= 0; i -= 1) {
    if (args[i] === '--lora-apply-mode' && i + 1 < args.length) return args[i + 1];
  }
  return normalizeLoraApplyMode(preset.lora_apply_mode);
}

export function buildSdArgs(input: SdArgsInput): SdArgsResult {
  const p = input.preset;
  const probe = input.probe;
  const g: ArgGroup[] = [];
  const unsupported: string[] = [];
  const attnWarnings: string[] = [];
  const extraGroups = groupExtraArgs(p.extra_args);
  const extraFlags = new Set(extraGroups.map((grp) => grp[0]).filter((f) => typeof f === 'string' && f.startsWith('-')));

  const add = (aliases: string[], ...values: Array<string | number>) => {
    const flag = pickFlag(probe, aliases);
    if (flag) g.push([flag, ...values.map(String)]);
    else unsupported.push(aliases[0]);
  };
  /** 기본 호환성/안전 플래그: 구형 sd-server가 미지원이면 경고 없이 생략합니다. */
  const addOptional = (aliases: string[], ...values: Array<string | number>) => {
    const flag = pickFlag(probe, aliases);
    if (flag) g.push([flag, ...values.map(String)]);
  };
  const addPath = (aliases: string[], raw?: string) => {
    const clean = raw ? normalizeFsPath(raw) : '';
    if (clean) add(aliases, clean);
  };

  add(['--listen-ip'], input.host);
  add(['--listen-port'], input.port);
  addPath(['-m', '--model'], input.checkpointPath);
  addPath(['--diffusion-model'], input.diffusionModelPath);
  addPath(['--high-noise-diffusion-model'], input.highNoiseDiffusionModelPath);
  const cleanVaePath = input.vaePath ? normalizeFsPath(input.vaePath) : '';
  const cleanTaePath = input.taePath ? normalizeFsPath(input.taePath) : '';
  const rawTaeMode = (p.tae_decode_mode || 'preview_only').trim().toLowerCase();
  const isTaeOnlyMode = rawTaeMode === 'tae_only' && Boolean(cleanTaePath);
  const isFastOrDraftDecode =
    rawTaeMode === 'fast_decode' || rawTaeMode === 'draft_decode' || rawTaeMode === 'tae_only';
  const effectiveTaePreviewOnly =
    input.taePreviewOnly === false ? false : !isFastOrDraftDecode;
  if (!isTaeOnlyMode) {
    addPath(['--vae'], input.vaePath);
  }
  addPath(['--tae'], input.taePath);
  if (cleanTaePath && cleanVaePath && !isTaeOnlyMode && effectiveTaePreviewOnly && !extraFlags.has('--taesd-preview-only')) {
    addOptional(['--taesd-preview-only']);
  }
  addPath(['--clip_l'], input.clipLPath);
  addPath(['--clip_g'], input.clipGPath);
  addPath(['--t5xxl'], input.t5xxlPath);
  addPath(['--llm'], input.llmEncoderPath);
  addPath(['--clip_vision'], input.clipVisionPath);
  addPath(['--tokenizer'], input.tokenizerPath);
  addPath(['--upscale-model'], input.upscalerModelPath);
  const cleanHiresUpscalersDir = input.hiresUpscalersDir ? normalizeFsPath(input.hiresUpscalersDir) : '';
  if (cleanHiresUpscalersDir) addOptional(['--hires-upscalers-dir'], cleanHiresUpscalersDir);
  addPath(['--lora-model-dir'], input.loraDir);
  if (!input.loraDir && Array.isArray(input.modelDirs) && input.modelDirs.length > 0) {
    const seen = new Set<string>();
    for (const rawDir of input.modelDirs) {
      const clean = normalizeFsPath(rawDir);
      if (!clean) continue;
      const key = process.platform === 'win32' ? clean.toLowerCase() : clean;
      if (seen.has(key)) continue;
      seen.add(key);
      add(['--model-dir'], clean);
    }
  }

  // 최신 sd-server --attn-type (SageAttention 우선) 지원, 미지원 실행 파일 또는 CPU 환경에서만 내부 안전 폴백
  const hasExtraAttn =
    extraFlags.has('--flash-attn') ||
    extraFlags.has('--attn-type') ||
    extraFlags.has('--diffusion-fa') ||
    extraFlags.has('--fa');
  const explicitAttnType = (p.attn_type || '').trim();
  const explicitFlashMode = (p.flash_attn_mode || '').trim();
  const flashAttnVal = resolveFlashAttnValue(p);
  const flashExplicitlyOff =
    p.flash_attn === false ||
    p.flash_attn === 'false' ||
    p.flash_attn === '0' ||
    (typeof p.flash_attn === 'string' && p.flash_attn.trim().toLowerCase() === 'off') ||
    flashAttnVal.toLowerCase() === 'off';

  if (!hasExtraAttn) {
    if (explicitAttnType) {
      const upgradedAttn = resolveAutoSageAttn(explicitAttnType, input.gpu, probe);
      const guardedAttn = sanitizeAttnTypeExpr(upgradedAttn, input.gpu, attnWarnings);
      if (input.gpu?.backend === 'cpu' && ADVANCED_ATTN_TOKEN_RE.test(guardedAttn)) {
        if (guardedAttn.toLowerCase() !== 'sage') {
          attnWarnings.push(
            `CPU 환경에서는 ${guardedAttn} 어텐션을 사용할 수 없어 기본 어텐션으로 폴백했습니다.`
          );
        }
      } else {
        const attnTypeFlag = probe && probe.ok ? pickFlag(probe, ['--attn-type']) : '--attn-type';
        if (attnTypeFlag) {
          g.push([attnTypeFlag, guardedAttn]);
        } else if (guardedAttn.toLowerCase() === 'off') {
          const modernFlag = pickFlag(probe, ['--flash-attn']);
          if (modernFlag) g.push([modernFlag, 'off']);
        } else {
          attnWarnings.push(
            `현재 sd-server가 --attn-type(${guardedAttn})을 지원하지 않아 --flash-attn으로 폴백했습니다.`
          );
          const modernFlag = pickFlag(probe, ['--flash-attn']);
          if (modernFlag) {
            g.push([modernFlag, 'off,diffusion=on,vae=on']);
          } else {
            add(['--diffusion-fa', '--fa']);
          }
        }
      }
    } else if (flashExplicitlyOff) {
      const attnTypeFlag = probe && probe.ok ? pickFlag(probe, ['--attn-type']) : null;
      if (attnTypeFlag) {
        g.push([attnTypeFlag, 'off']);
      } else {
        const modernFlag = pickFlag(probe, ['--flash-attn']);
        if (modernFlag) g.push([modernFlag, 'off']);
      }
    } else if (explicitFlashMode) {
      if (ADVANCED_ATTN_TOKEN_RE.test(explicitFlashMode)) {
        const guardedAttn = sanitizeAttnTypeExpr(explicitFlashMode, input.gpu, attnWarnings);
        if (input.gpu?.backend === 'cpu' && ADVANCED_ATTN_TOKEN_RE.test(guardedAttn)) {
          if (guardedAttn.toLowerCase() !== 'sage') {
            attnWarnings.push(
              `CPU 환경에서는 ${guardedAttn} 어텐션을 사용할 수 없어 기본 어텐션으로 폴백했습니다.`
            );
          }
        } else {
          const attnTypeFlag = probe && probe.ok ? pickFlag(probe, ['--attn-type']) : '--attn-type';
          if (attnTypeFlag) {
            g.push([attnTypeFlag, guardedAttn]);
          } else {
            const modernFlag = pickFlag(probe, ['--flash-attn']);
            if (modernFlag) g.push([modernFlag, 'off,diffusion=on,vae=on']);
            else add(['--diffusion-fa', '--fa']);
          }
        }
      } else {
        const modernFlag = pickFlag(probe, ['--flash-attn']);
        if (modernFlag) {
          g.push([modernFlag, explicitFlashMode]);
        } else if (explicitFlashMode.toLowerCase() !== 'off') {
          add(['--diffusion-fa', '--fa']);
        }
      }
    } else if (flashAttnVal) {
      if (ADVANCED_ATTN_TOKEN_RE.test(flashAttnVal)) {
        const guardedAttn = sanitizeAttnTypeExpr(flashAttnVal, input.gpu, attnWarnings);
        if (input.gpu?.backend === 'cpu' && ADVANCED_ATTN_TOKEN_RE.test(guardedAttn)) {
          if (guardedAttn.toLowerCase() !== 'sage') {
            attnWarnings.push(
              `CPU 환경에서는 ${guardedAttn} 어텐션을 사용할 수 없어 기본 어텐션으로 폴백했습니다.`
            );
          }
        } else {
          const attnTypeFlag = probe && probe.ok ? pickFlag(probe, ['--attn-type']) : '--attn-type';
          if (attnTypeFlag) {
            g.push([attnTypeFlag, guardedAttn]);
          } else {
            const modernFlag = pickFlag(probe, ['--flash-attn']);
            if (modernFlag) g.push([modernFlag, 'off,diffusion=on,vae=on']);
            else add(['--diffusion-fa', '--fa']);
          }
        }
      } else if (input.gpu?.backend === 'cuda') {
        const attnTypeFlag = probe && probe.ok ? pickFlag(probe, ['--attn-type']) : '--attn-type';
        if (attnTypeFlag) {
          g.push([attnTypeFlag, resolveAutoSageAttn('sage', input.gpu, probe)]);
        } else {
          const modernFlag = pickFlag(probe, ['--flash-attn']);
          if (modernFlag) {
            g.push([modernFlag, flashAttnVal]);
          } else if (flashAttnVal.toLowerCase() !== 'off') {
            add(['--diffusion-fa', '--fa']);
          }
        }
      } else if (input.gpu?.backend !== 'cpu') {
        const modernFlag = pickFlag(probe, ['--flash-attn']);
        if (modernFlag) {
          g.push([modernFlag, flashAttnVal]);
        } else if (flashAttnVal.toLowerCase() !== 'off') {
          add(['--diffusion-fa', '--fa']);
        }
      }
    }
  }

  const gpuVramMb =
    input.gpu && input.gpu.backend !== 'cpu'
      ? Math.max(0, Number(input.gpu.vramTotalMb) || 0)
      : 0;
  const gpuFreeVramMb =
    input.gpu &&
    input.gpu.backend !== 'cpu' &&
    typeof input.gpu.vramFreeMb === 'number' &&
    Number.isFinite(input.gpu.vramFreeMb) &&
    input.gpu.vramFreeMb > 0
      ? input.gpu.vramFreeMb
      : 0;
  const isVideoReq = Boolean(input.isVideo || input.highNoiseDiffusionModelPath || input.clipVisionPath);
  const teMb =
    typeof input.textEncoderBytes === 'number' &&
    Number.isFinite(input.textEncoderBytes) &&
    input.textEncoderBytes > 0
      ? input.textEncoderBytes / (1024 * 1024)
      : 0;
  const osReserveMb = input.gpu?.backend === 'cuda' && process.platform === 'win32' ? 1024 : 768;
  const effectiveFreeVramMb = gpuFreeVramMb > 0 ? gpuFreeVramMb : Math.max(0, gpuVramMb - osReserveMb);
  const teSafetyMarginMb = 2048;
  const isHexagonOnlyGroup = (group: ArgGroup): boolean => {
    const flag = (group[0] || '').toLowerCase();
    const joined = group.join(' ').toLowerCase();
    return (
      flag.includes('hexagon') ||
      flag.includes('htp') ||
      flag === '--cdsp' ||
      ((flag === '--backend' || flag === '--device' || flag === '-dev') && /hexagon|htp|cdsp/.test(joined))
    );
  };
  const nonHexExtraGroups = extraGroups.filter((group) => !isHexagonOnlyGroup(group));
  const nonHexExtraFlags = new Set(
    nonHexExtraGroups.map((group) => group[0]).filter((f) => typeof f === 'string' && f.startsWith('-'))
  );
  const extraBackendExpr = nonHexExtraGroups
    .filter((group) => (group[0] || '').toLowerCase() === '--backend' && group.length >= 2)
    .map((group) => group[1])
    .join(',');
  const hasExtraBackendFlag = nonHexExtraFlags.has('--backend');
  const hasExtraParamsBackendFlag = nonHexExtraFlags.has('--params-backend');
  const extraSpecifiesTe =
    nonHexExtraFlags.has('--clip-on-cpu') || /(?:^|,)\s*te\s*=/i.test(extraBackendExpr);
  const extraSpecifiesVae =
    nonHexExtraFlags.has('--vae-on-cpu') || /(?:^|,)\s*vae\s*=/i.test(extraBackendExpr);
  const extraSpecifiesOffload =
    nonHexExtraFlags.has('--offload-to-cpu') || hasExtraParamsBackendFlag;

  const supportsBackendFlag = Boolean(probe && probe.ok && probe.flags.has('--backend'));
  const supportsParamsBackendFlag = Boolean(probe && probe.ok && probe.flags.has('--params-backend'));

  let effectiveClipOnCpu = p.clip_on_cpu;
  if (gpuVramMb >= 6500 && teMb > 0 && !extraSpecifiesTe) {
    const teFitsOnGpu = teMb + teSafetyMarginMb <= effectiveFreeVramMb;
    if (!p.clip_on_cpu && !teFitsOnGpu) {
      effectiveClipOnCpu = true;
      const targetMode = supportsBackendFlag ? '--backend te=cpu' : '--clip-on-cpu';
      const diagMsg =
        `[SD-VRAM-DIAG] 여유 VRAM(${Math.round(effectiveFreeVramMb)} MiB)이 텍스트 인코더(${Math.round(teMb)} MiB)와 안전 마진(${teSafetyMarginMb} MiB)을 수용하기 부족해 ${targetMode}로 자동 전환했습니다 ` +
        `(effectiveFreeVramMb=${Math.round(effectiveFreeVramMb)}, teMb=${Math.round(teMb)}, teSafetyMarginMb=${teSafetyMarginMb}).`;
      attnWarnings.push(diagMsg);
      input.logger?.(diagMsg);
    } else if (p.clip_on_cpu && !input.forceClipOnCpu && teFitsOnGpu) {
      effectiveClipOnCpu = false;
    }
  }

  let effectiveVaeOnCpu = p.vae_on_cpu;
  if (p.vae_on_cpu && gpuVramMb >= 6500 && !input.forceVaeOnCpu && !extraSpecifiesVae) {
    effectiveVaeOnCpu = false;
    attnWarnings.push(
      `VRAM ${Math.round(gpuVramMb)} MiB 환경에서는 VAE CPU 강제 오프로드(--vae-on-cpu)를 자동 해제해 GPU 디코딩을 우선 사용합니다.`
    );
  }

  // 8GB+ GPU에서는 --params-backend *=cpu가 sd-server 기본 --auto-fit 자동 메모리 배치를 비활성화하므로
  // 현대적 sd-server(--params-backend 지원)에서 명시적 요청(forceOffloadToCpu)이 아닌 한 생략해 자동 배치를 유지합니다.
  let effectiveOffloadToCpu = p.offload_to_cpu;
  if (
    p.offload_to_cpu &&
    supportsParamsBackendFlag &&
    gpuVramMb >= 6500 &&
    !input.forceOffloadToCpu &&
    !extraSpecifiesOffload
  ) {
    effectiveOffloadToCpu = false;
    attnWarnings.push(
      `VRAM ${Math.round(gpuVramMb)} MiB 환경에서는 자동 메모리 배치(--auto-fit)를 유지하기 위해 강제 전체 CPU 오프로드(--params-backend *=cpu)를 생략합니다.`
    );
  }

  if (effectiveOffloadToCpu && !extraSpecifiesOffload) {
    if (supportsParamsBackendFlag) {
      add(['--params-backend'], '*=cpu');
    } else {
      add(['--offload-to-cpu']);
    }
  }

  const autoBackendParts: string[] = [];
  if (supportsBackendFlag) {
    if (effectiveClipOnCpu && !extraSpecifiesTe) autoBackendParts.push('te=cpu');
    if (effectiveVaeOnCpu && !extraSpecifiesVae) autoBackendParts.push('vae=cpu');
    if (autoBackendParts.length > 0 && !hasExtraBackendFlag) {
      add(['--backend'], autoBackendParts.join(','));
    }
  } else {
    if (effectiveClipOnCpu && !extraSpecifiesTe) add(['--clip-on-cpu']);
    if (effectiveVaeOnCpu && !extraSpecifiesVae) add(['--vae-on-cpu']);
  }
  if (p.vae_tiling) {
    if (isVideoReq) {
      attnWarnings.push(
        '비디오 생성 안정성(stable-diffusion.cpp #1284)을 위해 --vae-tiling 옵션을 자동으로 제외했습니다.'
      );
    } else {
      add(['--vae-tiling']);
      if (p.vae_tile_size > 0) add(['--vae-tile-size'], `${p.vae_tile_size}x${p.vae_tile_size}`);
      if (!extraFlags.has('--vae-tile-overlap')) {
        const overlap = typeof p.vae_tile_overlap === 'number' && Number.isFinite(p.vae_tile_overlap) ? p.vae_tile_overlap : 0.125;
        addOptional(['--vae-tile-overlap'], overlap);
      }
    }
  }
  if (p.weight_type) add(['--type'], p.weight_type);

  const normPrediction = normalizePrediction(p.prediction);
  if (normPrediction && !extraFlags.has('--prediction')) add(['--prediction'], normPrediction);
  const normVaeFormat = normalizeVaeFormat(p.vae_format);
  if (normVaeFormat && !extraFlags.has('--vae-format')) add(['--vae-format'], normVaeFormat);
  const normRng = normalizeRng(p.rng);
  if (normRng && !extraFlags.has('--rng')) add(['--rng'], normRng);
  const tensorRules = (p.tensor_type_rules || '').trim();
  if (tensorRules && !extraFlags.has('--tensor-type-rules')) add(['--tensor-type-rules'], tensorRules);

  if (!extraFlags.has('--conditioning-cache-size')) {
    const cacheSize =
      typeof p.conditioning_cache_size === 'number' && Number.isFinite(p.conditioning_cache_size)
        ? Math.max(0, Math.round(p.conditioning_cache_size))
        : 8;
    addOptional(['--conditioning-cache-size'], cacheSize);
  }
  if (!extraFlags.has('--batched-cfg')) {
    const batchedCfg = resolveEffectiveSdBatchedCfg({
      preset: p,
      gpu: input.gpu,
      cfgScale: input.cfgScale,
      forceOff: input.forceBatchedCfgOff,
    });
    addOptional(['--batched-cfg'], batchedCfg);
  }
  if (!extraFlags.has('--lora-apply-mode')) {
    const loraMode = normalizeLoraApplyMode(p.lora_apply_mode);
    if (loraMode === 'auto') addOptional(['--lora-apply-mode'], loraMode);
    else add(['--lora-apply-mode'], loraMode);
  }

  if (p.threads > 0) {
    add(['--threads', '-t'], p.threads);
  } else if (
    (effectiveClipOnCpu || effectiveVaeOnCpu || effectiveOffloadToCpu) &&
    !extraFlags.has('--threads') &&
    !extraFlags.has('-t')
  ) {
    addOptional(['--threads', '-t'], resolveAutoSdThreads(input.cpu));
  }

  const strippedHexagon: string[] = [];
  let mergedExtraBackend = false;
  let seenExtraParamsBackend = false;
  for (const group of extraGroups) {
    const flag = (group[0] || '').toLowerCase();
    if (isVideoReq && (flag === '--vae-tiling' || flag === '--vae-tile-size' || flag === '--vae-tile-overlap')) {
      attnWarnings.push(
        `비디오 생성 안정성(stable-diffusion.cpp #1284)을 위해 추가 인자 ${group[0]}를 제외했습니다.`
      );
      continue;
    }
    if (isHexagonOnlyGroup(group)) {
      strippedHexagon.push(group[0]);
      continue;
    }
    if (flag === '--backend' && group.length >= 2) {
      if (mergedExtraBackend) continue;
      mergedExtraBackend = true;
      const mergedExpr =
        supportsBackendFlag && autoBackendParts.length > 0
          ? `${group[1]},${autoBackendParts.join(',')}`
          : group[1];
      g.push([group[0], mergedExpr, ...group.slice(2)]);
      continue;
    }
    if (flag === '--params-backend') {
      if (seenExtraParamsBackend) continue;
      seenExtraParamsBackend = true;
    }
    if ((flag === '--attn-type' || flag === '--flash-attn') && group.length >= 2) {
      const guarded = sanitizeAttnTypeExpr(group[1], input.gpu, attnWarnings);
      g.push([group[0], guarded, ...group.slice(2)]);
      continue;
    }
    g.push(group);
  }

  const filtered = filterArgsByHelp(g, probe);
  const args = filtered.args;
  const droppedFlags = [...unsupported, ...filtered.droppedFlags, ...strippedHexagon];
  const warnings: string[] = [...attnWarnings];
  if (strippedHexagon.length > 0) {
    warnings.push(`PC CUDA 경로에서 Android Hexagon 전용 옵션을 제외했습니다: ${[...new Set(strippedHexagon)].join(', ')}`);
  }
  if (droppedFlags.length > strippedHexagon.length) {
    const nonHex = [...new Set([...unsupported, ...filtered.droppedFlags])];
    if (nonHex.length > 0) {
      warnings.push(`현재 sd-server가 지원하지 않아 제외한 옵션: ${nonHex.join(', ')}`);
    }
  }
  return { args, warnings, droppedFlags };
}
