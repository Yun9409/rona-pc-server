import { execFile, spawn, type ChildProcess } from 'node:child_process';
import { createHash, randomBytes, randomInt } from 'node:crypto';
import { EventEmitter } from 'node:events';
import { existsSync, statSync, type Stats } from 'node:fs';
import * as fsp from 'node:fs/promises';
import http from 'node:http';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { StringDecoder } from 'node:string_decoder';
import { bmoeDataDirFor, buildRuntimeEnv, clearBmoePlanCache, type RuntimeInfo } from './cudaRuntime';
import {
  getActiveAudioCppLeaseCount,
  getActiveZonosServerBackend,
  isZonosServerRunning,
  stopAudioCppServer,
} from './audioRuntime';
import {
  getActiveEmbeddingRequestCount,
  isEmbeddingServerRunning,
  stopEmbeddingServer,
} from './embeddingRuntime';
import { probeSupportedFlags, type HelpProbe } from './flagGuard';
import { resolveLlmEngineForModel } from './ggufMeta';
import { describeHttpStatusKo } from './httpStatusMessage';
import { buildBmoeArgs, buildLlamaArgs } from './llmArgs';
import { resolveModelRef, scanVideoModelBundles } from './modelScanner';
import { evaluateSdGenerationOntology } from './ontology/matcher';
import { buildSdArgs, resolveEffectiveLoraApplyMode, resolveEffectiveSdBatchedCfg } from './sdArgs';
import { resolveAutoSdTokenizer } from './sdTokenizer';
import {
  SD_STAGE_LABELS,
  VIDEO_STAGE_LABELS,
  type ActiveLlmEngineKind,
  type EngineState,
  type GpuInfo,
  type LlmEngineKind,
  type LlmEngineMode,
  type LlmPreset,
  type ModelCatalog,
  type ModelEntry,
  type PresetStore,
  type SdAppliedLora,
  type SdGenerateRequest,
  type SdJob,
  type SdJobStage,
  type SdPreset,
  type SdTaeDecodeMode,
  type SdUpscaleRequest,
  type SdUpscaleResult,
  type ServerConfig,
  type VideoGenerateRequest,
  type VideoJob,
  type VideoJobStage,
  type VideoModelBundleInfo,
} from './types';
import { defaultSdPreset, normalizeFsPath, sanitizeSdPreset } from './config';

export const SD_SEED_MIN = 1;
export const SD_SEED_MAX = 2147483647;

export function resolveUniqueSdSeed(rawSeed: unknown, previousSeed?: number | null): number {
  const seedIn = Number(rawSeed);
  if (Number.isFinite(seedIn) && seedIn >= 0) {
    return Math.min(SD_SEED_MAX, Math.floor(seedIn));
  }
  const prev =
    typeof previousSeed === 'number' && Number.isFinite(previousSeed)
      ? Math.floor(previousSeed)
      : null;
  let candidate = randomInt(SD_SEED_MIN, SD_SEED_MAX + 1);
  if (prev !== null && candidate === prev) {
    candidate = candidate >= SD_SEED_MAX ? SD_SEED_MIN : candidate + 1;
  }
  return candidate;
}

export function buildSdcppGuidance(opts: {
  cfgScale: number;
  distilledGuidance?: number;
  guidance?: number;
  hasInputImage: boolean;
  imgCfg?: number;
}): Record<string, unknown> {
  const guidanceObj: Record<string, unknown> = {
    txt_cfg: opts.cfgScale,
  };
  if (
    opts.hasInputImage &&
    typeof opts.imgCfg === 'number' &&
    Number.isFinite(opts.imgCfg)
  ) {
    guidanceObj.img_cfg = opts.imgCfg;
  }
  if (typeof opts.distilledGuidance === 'number' && Number.isFinite(opts.distilledGuidance)) {
    guidanceObj.distilled_guidance = opts.distilledGuidance;
  } else if (typeof opts.guidance === 'number' && Number.isFinite(opts.guidance)) {
    guidanceObj.distilled_guidance = opts.guidance;
  }
  return guidanceObj;
}

export function detectImageBufferExt(buf: Buffer): 'png' | 'jpg' | 'webp' {
  if (buf.length >= 8 && buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4e && buf[3] === 0x47) {
    return 'png';
  }
  if (buf.length >= 3 && buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff) {
    return 'jpg';
  }
  if (
    buf.length >= 12 &&
    buf.toString('ascii', 0, 4) === 'RIFF' &&
    buf.toString('ascii', 8, 12) === 'WEBP'
  ) {
    return 'webp';
  }
  return 'png';
}

export function readImageBufferDimensions(buf: Buffer): { width: number; height: number } | null {
  if (!buf || buf.length < 16) return null;
  // PNG IHDR: signature(8) + length(4) + 'IHDR'(4) + width(4 BE) + height(4 BE)
  if (
    buf.length >= 24 &&
    buf[0] === 0x89 &&
    buf[1] === 0x50 &&
    buf[2] === 0x4e &&
    buf[3] === 0x47 &&
    buf.toString('ascii', 12, 16) === 'IHDR'
  ) {
    const width = buf.readUInt32BE(16);
    const height = buf.readUInt32BE(20);
    return width > 0 && height > 0 ? { width, height } : null;
  }
  // JPEG SOF0/SOF1/SOF2/SOF3 markers
  if (buf.length >= 4 && buf[0] === 0xff && buf[1] === 0xd8) {
    let offset = 2;
    while (offset + 8 < buf.length) {
      if (buf[offset] !== 0xff) {
        offset += 1;
        continue;
      }
      const marker = buf[offset + 1];
      if (marker === 0xd8 || marker === 0xd9 || marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) {
        offset += 2;
        continue;
      }
      const segLen = buf.readUInt16BE(offset + 2);
      if (segLen < 2 || offset + 2 + segLen > buf.length) break;
      if (
        (marker >= 0xc0 && marker <= 0xc3) ||
        (marker >= 0xc5 && marker <= 0xc7) ||
        (marker >= 0xc9 && marker <= 0xcb) ||
        (marker >= 0xcd && marker <= 0xcf)
      ) {
        if (offset + 9 <= buf.length) {
          const height = buf.readUInt16BE(offset + 5);
          const width = buf.readUInt16BE(offset + 7);
          return width > 0 && height > 0 ? { width, height } : null;
        }
        break;
      }
      offset += 2 + segLen;
    }
    return null;
  }
  // WebP VP8 / VP8L / VP8X
  if (
    buf.length >= 30 &&
    buf.toString('ascii', 0, 4) === 'RIFF' &&
    buf.toString('ascii', 8, 12) === 'WEBP'
  ) {
    const chunk = buf.toString('ascii', 12, 16);
    if (chunk === 'VP8X' && buf.length >= 30) {
      const width = 1 + (buf[24] | (buf[25] << 8) | (buf[26] << 16));
      const height = 1 + (buf[27] | (buf[28] << 8) | (buf[29] << 16));
      return width > 0 && height > 0 ? { width, height } : null;
    }
    if (chunk === 'VP8 ' && buf.length >= 30) {
      const width = buf.readUInt16LE(26) & 0x3fff;
      const height = buf.readUInt16LE(28) & 0x3fff;
      return width > 0 && height > 0 ? { width, height } : null;
    }
    if (chunk === 'VP8L' && buf.length >= 25) {
      const bits = buf.readUInt32LE(21);
      const width = (bits & 0x3fff) + 1;
      const height = ((bits >> 14) & 0x3fff) + 1;
      return width > 0 && height > 0 ? { width, height } : null;
    }
  }
  return null;
}

export class HttpError extends Error {
  status: number;
  code?: string;
  constructor(status: number, message: string, code?: string) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

export const STATE_LABELS: Record<EngineState, string> = {
  IDLE: '대기 중',
  LLM_LOADING: 'LLM 로드 중',
  LLM_READY: 'LLM 준비됨',
  LLM_GENERATING: 'LLM 응답 중',
  SD_LOADING: '이미지 모델 로드 중',
  SD_GENERATING: '이미지 생성 중',
  VIDEO_LOADING: '영상 모델 로드 중',
  VIDEO_GENERATING: '영상 생성 중',
  UNLOADING: '메모리 정리 중',
};

export interface IdleAuxiliaryRuntimeControls {
  isAudioRunning(): boolean;
  getAudioLeaseCount(): number;
  getAudioBackend(): string | null;
  stopAudio(): Promise<void>;
  isEmbeddingRunning(): boolean;
  getEmbeddingInFlightCount(): number;
  stopEmbedding(): Promise<void>;
}

export async function reclaimIdleAuxiliaryRuntimes(
  targetLabel: string,
  controls: IdleAuxiliaryRuntimeControls,
  log?: (msg: string) => void
): Promise<{ stoppedAudio: boolean; stoppedEmbedding: boolean }> {
  let stoppedAudio = false;
  let stoppedEmbedding = false;

  const audioRunning = controls.isAudioRunning();
  const audioLeases = controls.getAudioLeaseCount();
  if (audioRunning && audioLeases <= 0) {
    const backend = controls.getAudioBackend();
    log?.(
      `[vram] ${targetLabel} 로드 전 유휴 audio.cpp 서버(${backend || 'active'}, leases=0)를 선제 종료합니다.`
    );
    await controls.stopAudio().catch(() => undefined);
    stoppedAudio = true;
  } else if (audioRunning && audioLeases > 0) {
    log?.(
      `[vram] ${targetLabel} 로드 전 audio.cpp 서버가 활성 리스(${audioLeases})를 사용 중이므로 종료를 건너뜁니다.`
    );
  }

  const embRunning = controls.isEmbeddingRunning();
  const embInFlight = controls.getEmbeddingInFlightCount();
  if (embRunning && embInFlight <= 0) {
    log?.(`[vram] ${targetLabel} 로드 전 유휴 embedding-server(inFlight=0)를 선제 종료합니다.`);
    await controls.stopEmbedding().catch(() => undefined);
    stoppedEmbedding = true;
  } else if (embRunning && embInFlight > 0) {
    log?.(
      `[vram] ${targetLabel} 로드 전 embedding-server가 진행 중 요청(${embInFlight})을 처리 중이므로 종료를 건너뜁니다.`
    );
  }

  return { stoppedAudio, stoppedEmbedding };
}

export const PARKED_BMOE_SD_MIN_FREE_VRAM_MB = 4096;
export const PARKED_BMOE_SD_LOW_TOTAL_VRAM_MB = 12288;
export const PARKED_BMOE_SD_MIN_MODEL_MB = 256;

export function shouldDiscardParkedBmoeForSdSwitch(opts: {
  gpu?: Pick<GpuInfo, 'backend' | 'vramTotalMb' | 'vramFreeMb'> | null;
  requiredSdBytes?: number;
}): boolean {
  const gpu = opts.gpu;
  if (!gpu || gpu.backend === 'cpu') return false;
  const totalMb = Number(gpu.vramTotalMb) || 0;
  const freeMb = Number(gpu.vramFreeMb) || 0;
  const reqMb =
    typeof opts.requiredSdBytes === 'number' && Number.isFinite(opts.requiredSdBytes) && opts.requiredSdBytes > 0
      ? opts.requiredSdBytes / (1024 * 1024)
      : 0;
  // Tiny synthetic models (< 256 MiB) only trigger immediate discard when VRAM is critically low (< 1 GiB)
  if (reqMb > 0 && reqMb < PARKED_BMOE_SD_MIN_MODEL_MB) {
    return freeMb > 0 && freeMb < 1024;
  }
  if (freeMb > 0 && freeMb < PARKED_BMOE_SD_MIN_FREE_VRAM_MB) {
    return true;
  }
  if (reqMb > 0 && freeMb > 0 && freeMb - reqMb < 2048) {
    return true;
  }
  if (totalMb > 0 && totalMb <= PARKED_BMOE_SD_LOW_TOTAL_VRAM_MB && reqMb >= 6144) {
    return true;
  }
  return false;
}

export interface ManagerDeps {
  getConfig(): ServerConfig;
  getCatalog(): ModelCatalog;
  getPresets(): PresetStore;
  getRuntime(): RuntimeInfo;
  getGpu?(): GpuInfo;
  auxRuntimes?: Partial<IdleAuxiliaryRuntimeControls>;
  log?(message: string): void;
}

export const SD_FAST_LOSSLESS_PNG_COMPRESSION = 25;

export const SD_SERVER_FATAL_LOAD_RE =
  /failed to load|cannot open|invalid model|model load failed|out of memory|outofdevicememory|cudaerroroutofmemory|failed to create context|sd_new_ctx failed|unable to load|unsupported model/i;

export const VULKAN_DEVICE_LOST_RE = /VK_ERROR_DEVICE_LOST|\bdevice\s+lost\b/i;

export const ZOMBIE_LLM_HTTP500_THRESHOLD = 3;

export function isVulkanDeviceLostLogLine(line: string): boolean {
  return VULKAN_DEVICE_LOST_RE.test(String(line || ''));
}

export function findSdServerFatalLoadLine(lines: readonly string[]): string | null {
  for (let i = lines.length - 1; i >= 0; i -= 1) {
    const line = (lines[i] || '').trim();
    if (!line) continue;
    if (SD_SERVER_FATAL_LOAD_RE.test(line)) {
      return line;
    }
  }
  return null;
}

const READY_LOG_HINT_RE =
  /http server listening|server is listening|server listening|listening on|serving on|starting the main loop|\bready\b/i;

const OOM_ERROR_RE =
  /out of memory|outofdevicememory|cudaerroroutofmemory|failed to allocate|bad_alloc|\boom\b/i;

const SD_CLI_ERROR_LINE_RE = /\[(?:ERROR|E)\]/i;
const SD_CLI_PROGRESS_BAR_ONLY_RE = /^\|[=>\s-]*\|\s*\d+\s*\/\s*\d+/;
const SD_CLI_RETRYABLE_UPSCALE_ERR_RE =
  /out of memory|outofdevicememory|cudaerroroutofmemory|cuda\s*error|ggml_cuda|cublas|failed to allocate|bad_alloc|\boom\b|cannot make enough memory|device memory|memory precheck|tile|upscal(?:e|er|ing).*fail|esrgan.*fail|sd_upscaler_create failed/i;

function appendRollingTail(prev: string, chunk: string, maxChars = 32768): string {
  const next = prev + chunk;
  return next.length > maxChars ? next.slice(next.length - maxChars) : next;
}

/**
 * Extracts actionable error details from sd-cli stderr/stdout:
 * 1) Prioritizes lines containing [ERROR] or [E] (so leading ggml_cuda_init banners never hide failures).
 * 2) Otherwise returns the last `maxTailChars` (default 400) characters of combined stderr + stdout.
 */
export function extractSdCliErrorDetail(
  stderr: string,
  stdout: string,
  maxTailChars = 400
): string {
  const limit = Math.max(64, Math.floor(maxTailChars || 400));
  const normalizeText = (raw: string): string =>
    String(raw || '')
      .replace(/\r\n/g, '\n')
      .replace(/\r/g, '\n');
  const combinedNorm = [normalizeText(stderr), normalizeText(stdout)].filter(Boolean).join('\n');
  if (!combinedNorm.trim()) return '';

  const rawLines = combinedNorm
    .split('\n')
    .map((line) => line.trim())
    .filter(Boolean);

  const errorLines: string[] = [];
  for (const line of rawLines) {
    if (SD_CLI_ERROR_LINE_RE.test(line)) {
      if (errorLines[errorLines.length - 1] !== line) {
        errorLines.push(line);
      }
    }
  }
  if (errorLines.length > 0) {
    const joined = errorLines.join(' | ');
    return joined.length > limit ? joined.slice(joined.length - limit) : joined;
  }

  const meaningfulLines = rawLines.filter((line) => !SD_CLI_PROGRESS_BAR_ONLY_RE.test(line));
  const fallbackJoined = (meaningfulLines.length > 0 ? meaningfulLines : rawLines).join('\n').trim();
  return fallbackJoined.length > limit
    ? fallbackJoined.slice(fallbackJoined.length - limit)
    : fallbackJoined;
}

export function isSdCliUpscaleRetryableError(stderr: string, stdout: string): boolean {
  const combined = `${stderr || ''}\n${stdout || ''}`;
  return OOM_ERROR_RE.test(combined) || SD_CLI_RETRYABLE_UPSCALE_ERR_RE.test(combined);
}

export function buildSdCliUpscaleArgs(opts: {
  prefix?: string[];
  upscalerModelPath: string;
  inputPath: string;
  outputPath: string;
  repeats: number;
  tileSize: number;
  backend?: 'cpu' | 'cuda';
  useGpu?: boolean;
  supportedFlags?: ReadonlySet<string> | null;
  helpOk?: boolean;
}): string[] {
  const hasProbedFlags = Boolean(opts.helpOk && opts.supportedFlags && opts.supportedFlags.size > 0);
  const supports = (flag: string): boolean => !hasProbedFlags || Boolean(opts.supportedFlags?.has(flag));

  const args: string[] = [...(opts.prefix ?? [])];
  if (!hasProbedFlags || opts.supportedFlags!.has('-M')) {
    args.push('-M', 'upscale');
  } else if (opts.supportedFlags!.has('--mode')) {
    args.push('--mode', 'upscale');
  } else {
    args.push('-M', 'upscale');
  }

  args.push('--upscale-model', opts.upscalerModelPath);

  if (!hasProbedFlags || opts.supportedFlags!.has('-i')) {
    args.push('-i', opts.inputPath);
  } else if (opts.supportedFlags!.has('--init-img')) {
    args.push('--init-img', opts.inputPath);
  } else {
    args.push('-i', opts.inputPath);
  }

  if (!hasProbedFlags || opts.supportedFlags!.has('-o')) {
    args.push('-o', opts.outputPath);
  } else if (opts.supportedFlags!.has('--output')) {
    args.push('--output', opts.outputPath);
  } else {
    args.push('-o', opts.outputPath);
  }

  if (supports('--upscale-repeats')) {
    args.push('--upscale-repeats', String(Math.max(1, Math.round(opts.repeats))));
  }
  if (supports('--upscale-tile-size')) {
    args.push('--upscale-tile-size', String(Math.max(32, Math.round(opts.tileSize))));
  }
  if (opts.backend && supports('--backend')) {
    args.push('--backend', opts.backend);
  }
  const isGpuUpscale = opts.backend !== 'cpu' && opts.useGpu !== false;
  if (isGpuUpscale && hasProbedFlags && opts.supportedFlags!.has('--conv-direct')) {
    args.push('--conv-direct', 'on');
  }
  return args;
}

export class LogRingBuffer {
  private readonly buf: string[];
  private head = 0;
  private count = 0;

  constructor(private readonly capacity = 400) {
    this.buf = new Array<string>(Math.max(1, Math.floor(capacity)));
  }

  push(line: string): void {
    if (this.count < this.capacity) {
      this.buf[(this.head + this.count) % this.capacity] = line;
      this.count += 1;
    } else {
      this.buf[this.head] = line;
      this.head = (this.head + 1) % this.capacity;
    }
  }

  get length(): number {
    return this.count;
  }

  tail(limit?: number): string[] {
    if (this.count === 0) return [];
    const n = limit === undefined ? this.count : Math.max(0, Math.min(this.count, Math.floor(limit)));
    if (n === 0) return [];
    const out = new Array<string>(n);
    const start = (this.head + (this.count - n)) % this.capacity;
    for (let i = 0; i < n; i += 1) {
      out[i] = this.buf[(start + i) % this.capacity];
    }
    return out;
  }

  slice(start?: number): string[] {
    if (start !== undefined && start < 0) {
      return this.tail(-start);
    }
    const all = this.tail();
    return start === undefined ? all : all.slice(start);
  }
}

interface ServerLoraEntry {
  name?: string;
  path?: string;
  display_path?: string;
}

interface ServerLoraLookupIndex {
  byExactPath: Map<string, ServerLoraEntry>;
  byNormPath: Map<string, ServerLoraEntry>;
  byNormDisp: Map<string, ServerLoraEntry[]>;
  byPathSuffix: Map<string, ServerLoraEntry[]>;
}

function replaceArgFlagValue(args: readonly string[], flag: string, nextValue: string): string[] {
  const out = [...args];
  for (let i = 0; i < out.length - 1; i += 1) {
    if (out[i] === flag) {
      out[i + 1] = nextValue;
      break;
    }
  }
  return out;
}

const BMOE_NON_CORE_VALUE_FLAGS = new Set([
  '--host',
  '--port',
  '--parent-pid',
  '--temp',
  '--temperature',
  '--top-p',
  '--top-k',
  '--min-p',
  '--repeat-penalty',
  '--repeat-last-n',
  '--presence-penalty',
  '--frequency-penalty',
  '--seed',
  '--n-predict',
  '--max-tokens',
  '--timeout',
  '--alias',
  '--verbosity',
]);

const BMOE_NON_CORE_BOOL_FLAGS = new Set([
  '--no-api-key',
  '--chat-only',
  '--log-disable',
  '--verbose',
  '--log-verbose',
  '--metrics',
  '--props',
  '--slots',
]);

export function computeBmoeCoreRuntimeKey(args: readonly string[]): string {
  const core: string[] = [];
  for (let i = 0; i < args.length; i += 1) {
    const token = args[i];
    const eqIdx = token.indexOf('=');
    const flag = (eqIdx >= 0 ? token.slice(0, eqIdx) : token).toLowerCase();
    if (BMOE_NON_CORE_BOOL_FLAGS.has(flag)) {
      continue;
    }
    if (BMOE_NON_CORE_VALUE_FLAGS.has(flag)) {
      if (eqIdx < 0 && i + 1 < args.length && !args[i + 1].startsWith('-')) {
        i += 1;
      }
      continue;
    }
    core.push(token);
  }
  return createHash('sha1').update(`bmoe-core:${JSON.stringify(core)}`).digest('hex');
}

export function resolveAutoVaeTilingThresholdPx(
  gpu?: Pick<GpuInfo, 'backend' | 'vramTotalMb'> | null
): number {
  if (!gpu || gpu.backend === 'cpu') return 1280;
  const vramMb = typeof gpu.vramTotalMb === 'number' && Number.isFinite(gpu.vramTotalMb) ? gpu.vramTotalMb : 0;
  if (vramMb >= 15872) return 2048;
  if (vramMb >= 10000) return 1536;
  return 1280;
}

const AUTO_STEP_CACHE_TURBO_RE =
  /(?:^|[\s._\-/])(?:turbo|lightning|lcm|dmd2?|hyper|schnell|4step|8step|distill(?:ed)?)(?:$|[\s._\-/0-9])/i;

export function resolveAutoSdStepCache(opts: {
  modelHint: string;
  effectiveSteps: number;
  probe: HelpProbe | null;
  hasExplicitMode: boolean;
  explicitlyDisabled: boolean;
  disabledOnProc?: boolean;
}): { mode: string; option: string } | null {
  if (opts.hasExplicitMode || opts.explicitlyDisabled || opts.disabledOnProc) return null;
  if (!(opts.effectiveSteps >= 12)) return null;
  if (!opts.probe?.ok) return null;
  const binarySupportsCache =
    opts.probe.flags.has('--cache-mode') ||
    opts.probe.flags.has('--easycache') ||
    opts.probe.flags.has('--cache-option');
  if (!binarySupportsCache) return null;
  if (!isFlowMatchingDitModelName(opts.modelHint)) return null;
  if (AUTO_STEP_CACHE_TURBO_RE.test(opts.modelHint)) return null;
  return {
    mode: 'easycache',
    option: 'threshold=0.18,start=0.15,end=0.95',
  };
}

function sleepWithSignal(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) return Promise.resolve();
  return new Promise<void>((resolve) => {
    const onAbort = () => {
      clearTimeout(timer);
      resolve();
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

async function fileExistsAsync(p: string): Promise<boolean> {
  try {
    await fsp.access(p);
    return true;
  } catch {
    return false;
  }
}

async function stageFileAsync(
  src: string,
  dest: string,
  srcStat: Stats,
  opts: { allowSymlink: boolean }
): Promise<boolean> {
  try {
    const dstStat = await fsp.stat(dest);
    if (
      dstStat.isFile() &&
      dstStat.size === srcStat.size &&
      (dstStat.ino === srcStat.ino || Math.abs(dstStat.mtimeMs - srcStat.mtimeMs) < 2000)
    ) {
      return true;
    }
    await fsp.rm(dest, { force: true });
  } catch {
    // target does not exist yet
  }
  try {
    await fsp.link(src, dest);
    return true;
  } catch {
    // cross-volume or filesystem without hardlink support
  }
  if (opts.allowSymlink) {
    try {
      await fsp.symlink(src, dest);
      return true;
    } catch {
      // fallback to async copy
    }
  }
  try {
    await fsp.copyFile(src, dest);
    await fsp.utimes(dest, srcStat.atime, srcStat.mtime).catch(() => undefined);
    return true;
  } catch {
    return false;
  }
}

interface ManagedProc {
  kind: 'llm' | 'sd' | 'video';
  engineKind?: ActiveLlmEngineKind;
  child: ChildProcess;
  pid: number;
  port: number;
  key: string;
  bmoeCoreKey?: string;
  hasInferenceActivity?: boolean;
  args: string[];
  modelId: string;
  modelName: string;
  slotSaveDir?: string | null;
  slotSnapshotEnabled?: boolean;
  stagedLoraDir?: string | null;
  hiresUpscalersDir?: string | null;
  stagedUpscalersDir?: string | null;
  imgGenEndpointMode?: 'unknown' | 'modern' | 'legacy';
  sdAutoStepCacheDisabled?: boolean;
  cachedServerLorasSig?: string;
  cachedServerLoras?: ServerLoraEntry[];
  cachedServerLorasIndex?: ServerLoraLookupIndex;
  launchGpuInfo?: GpuInfo | null;
  deviceLostDetected?: boolean;
  deviceLostLine?: string;
  consecutiveHttp500Count?: number;
  zombieReason?: string;
  startedAt: number;
  logs: LogRingBuffer;
  exited: boolean;
  exitPromise: Promise<void>;
  lineListeners: Set<(line: string) => void>;
}

export interface LlmPreloadResult {
  ok: boolean;
  alreadyReady?: boolean;
  skipped?: string;
  state?: EngineState;
  modelId?: string;
  engineKind?: ActiveLlmEngineKind;
}

export function isSwaOrHybridLlamaModel(
  model: Pick<ModelEntry, 'filename' | 'displayName' | 'gguf'>
): boolean {
  const combined = `${model.gguf?.architecture || ''} ${model.filename || ''} ${model.displayName || ''}`.toLowerCase();
  return /gemma[-_.\s]?4|\bring\b|ring\d|\bswa\b/.test(combined);
}

export async function pruneSlotCacheDir(slotSaveDir: string, maxFiles = 2): Promise<void> {
  if (!slotSaveDir) return;
  try {
    const entries = await fsp.readdir(slotSaveDir, { withFileTypes: true });
    const binEntries = entries.filter((d) => d.isFile() && d.name.toLowerCase().endsWith('.bin'));
    const bins = await Promise.all(
      binEntries.map(async (d) => {
        const full = path.join(slotSaveDir, d.name);
        let mtimeMs = 0;
        try {
          mtimeMs = (await fsp.stat(full)).mtimeMs;
        } catch {
          mtimeMs = 0;
        }
        return { full, mtimeMs };
      })
    );
    bins.sort((a, b) => b.mtimeMs - a.mtimeMs);
    const toRemove = bins.slice(Math.max(0, maxFiles));
    await Promise.all(
      toRemove.map((item) => fsp.rm(item.full, { force: true }).catch(() => undefined))
    );
  } catch {
    // ignore missing dir or read error
  }
}

interface VideoJobRecord {
  job: VideoJob;
  req: VideoGenerateRequest;
  ac: AbortController;
  cancelled: boolean;
  model: ModelEntry;
  highNoise: ModelEntry | null;
  vae: ModelEntry | null;
  t5xxl: ModelEntry | null;
  llmEncoder: ModelEntry | null;
  clipVision: ModelEntry | null;
  upstreamJobId: string | null;
  upstreamPort: number;
  filePath: string | null;
}

interface JobRecord {
  job: SdJob;
  req: SdGenerateRequest;
  ac: AbortController;
  cancelled: boolean;
  model: ModelEntry;
  vae: ModelEntry | null;
  tae: ModelEntry | null;
  taeDecodeMode: SdTaeDecodeMode;
  clipL: ModelEntry | null;
  clipG: ModelEntry | null;
  t5xxl: ModelEntry | null;
  llmEncoder: ModelEntry | null;
  tokenizer: ModelEntry | null;
  loras: Array<{ entry: ModelEntry; weight: number }>;
  imagePath: string | null;
  upstreamJobId: string | null;
  upstreamPort: number;
  stageStartedAt: number | null;
  teStartedAt: number | null;
  ditStartedAt: number | null;
  hiresStartedAt?: number | null;
  vaeStartedAt: number | null;
  stageTeMs: number;
  stageDitMs: number;
  stageHiresMs?: number;
  stageVaeMs: number;
  hiresEnabled?: boolean;
  pass1TotalSteps?: number;
  pass1PeakStep?: number;
  inHiresPass?: boolean;
  hiresPassPeakStep?: number;
  previewDataUrl: string | null;
  previewStep: number;
}

interface PreparedLoraItem {
  entry: ModelEntry;
  weight: number;
  sdPath: string;
  relativePath: string;
}

interface PreparedLoraMount {
  loraDir: string | null;
  modelDirs: string[];
  stagedDir: string | null;
  items: PreparedLoraItem[];
  warnings: string[];
}

function normalizeSlashPath(p: string): string {
  return p.replace(/\\/g, '/').replace(/\/+/g, '/').replace(/\/+$/, '');
}

/** sd-server(model_catalog.cpp)와 동일한 FNV-1a 64-bit 루트 식별자(@<16hex>) */
function computeSdServerRootId(dirPath: string): string {
  const norm = normalizeSlashPath(normalizeFsPath(dirPath));
  const key = process.platform === 'win32' ? norm.toLowerCase() : norm;
  const bytes = Buffer.from(key, 'utf8');
  let hash = 14695981039346656037n;
  const prime = 1099511628211n;
  const mask = 0xffffffffffffffffn;
  for (const b of bytes) {
    hash ^= BigInt(b);
    hash = (hash * prime) & mask;
  }
  return `@${hash.toString(16).padStart(16, '0')}`;
}

const INLINE_LORA_TAG_RE = /<lora:([^:>]+)(?::([+-]?\d+(?:\.\d+)?))?>/gi;

function extractInlinePromptLoraTags(prompt: string): {
  cleanedPrompt: string;
  tags: Array<{ name: string; weight: number }>;
} {
  const raw = String(prompt || '');
  if (!raw || !/<lora:/i.test(raw)) {
    return { cleanedPrompt: raw.trim(), tags: [] };
  }
  const tags: Array<{ name: string; weight: number }> = [];
  const re = new RegExp(INLINE_LORA_TAG_RE.source, 'gi');
  let m: RegExpExecArray | null;
  while ((m = re.exec(raw)) !== null) {
    const name = String(m[1] || '').trim();
    const weight = m[2] !== undefined ? Number(m[2]) : 1;
    if (name && Number.isFinite(weight) && weight !== 0) {
      tags.push({ name, weight });
    }
  }
  const cleanedPrompt = raw
    .replace(new RegExp(INLINE_LORA_TAG_RE.source, 'gi'), '')
    .replace(/(?:\s*,\s*){2,}/g, ', ')
    .replace(/\s{2,}/g, ' ')
    .replace(/^[,\s]+|[,\s]+$/g, '')
    .trim();
  return { cleanedPrompt, tags };
}

function normalizePcTaeDecodeMode(raw: unknown): SdTaeDecodeMode {
  return typeof raw === 'string' && raw.trim().toLowerCase() === 'fast_decode'
    ? 'fast_decode'
    : 'preview_only';
}

function isPcTaeCandidate(entry: ModelEntry): boolean {
  const text = `${entry.relativePath} ${entry.filename} ${entry.displayName}`.toLowerCase();
  return /(?:^|[\s._\-/])(?:taesd|taef[12]|taew2(?:_1)?|taeqi2(?:_1)?|tiny_?klein\d*|tae)(?:$|[\s._\-/0-9])/i.test(text);
}

function resolveCatalogTaeRef(catalog: ModelCatalog, ref: string): ModelEntry | null {
  const trimmed = ref.trim();
  if (!trimmed) return null;
  const direct = resolveModelRef(catalog, trimmed, ['vae']);
  if (direct) return direct;
  const base = path.basename(trimmed.replace(/\\/g, '/')).toLowerCase();
  if (!base) return null;
  const baseNoExt = base.replace(/\.[^.]+$/, '');
  return (
    catalog.models.find(
      (m) =>
        m.category === 'vae' &&
        (m.filename.toLowerCase() === base || m.displayName.toLowerCase() === baseNoExt)
    ) ?? null
  );
}

function autoMatchFamilyTae(model: ModelEntry, catalog: ModelCatalog, vae: ModelEntry | null): ModelEntry | null {
  const modelText = [
    model.filename,
    model.relativePath,
    model.displayName,
    model.ontology?.architecture || '',
    model.ontology?.architectureLabel || '',
  ]
    .join(' ')
    .toLowerCase();

  const vaePool = catalog.models.filter(
    (m) => m.category === 'vae' && m.id !== vae?.id && isPcTaeCandidate(m)
  );
  if (vaePool.length === 0) return null;

  const findByPatterns = (patterns: RegExp[]): ModelEntry | null => {
    for (const re of patterns) {
      const hit = vaePool.find((m) =>
        re.test(`${m.relativePath} ${m.filename} ${m.displayName}`.toLowerCase())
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

const SDCPP_SUPPORTED_CACHE_MODES = new Set([
  'disabled',
  'easycache',
  'ucache',
  'dbcache',
  'taylorseer',
  'cache-dit',
  'spectrum',
]);

const SDCPP_LOW_STEP_CACHE_LIMIT = 8;

function normalizePcStepCacheMode(raw: unknown): string {
  const clean = typeof raw === 'string' ? raw.trim().toLowerCase() : '';
  if (!clean || clean === 'default') return '';
  if (clean === 'cache_dit') return 'cache-dit';
  return SDCPP_SUPPORTED_CACHE_MODES.has(clean) ? clean : '';
}

function fmtOptNum(v: number): string {
  return String(Number(v.toFixed(6)));
}

function normOptRatio(raw: unknown): number | undefined {
  const n = typeof raw === 'number' ? raw : typeof raw === 'string' && raw.trim() !== '' ? Number(raw) : NaN;
  if (!Number.isFinite(n) || n < 0) return undefined;
  if (n <= 1) return n;
  if (n <= 100) return n / 100;
  return undefined;
}

function numVal(raw: unknown): number | undefined {
  const n = typeof raw === 'number' ? raw : typeof raw === 'string' && raw.trim() !== '' ? Number(raw) : NaN;
  return Number.isFinite(n) ? n : undefined;
}

function serializePcStepCacheOption(sc: Record<string, unknown>, mode: string): string | undefined {
  if (!mode || mode === 'disabled') return undefined;
  const explicit =
    typeof sc.cache_option === 'string' && sc.cache_option.trim()
      ? sc.cache_option.trim()
      : typeof sc.cacheOption === 'string' && sc.cacheOption.trim()
        ? sc.cacheOption.trim()
        : '';
  if (explicit) return explicit;
  const parts: string[] = [];
  if (mode === 'easycache' || mode === 'ucache') {
    const threshold = numVal(sc.reuseThreshold ?? sc.reuse_threshold ?? sc.threshold);
    if (threshold !== undefined && threshold >= 0) parts.push(`threshold=${fmtOptNum(threshold)}`);
    const rawStart = normOptRatio(sc.startPercent ?? sc.start_percent ?? sc.start);
    const rawEnd = normOptRatio(sc.endPercent ?? sc.end_percent ?? sc.end);
    const start = rawStart !== undefined && rawStart >= 0 && rawStart < 1 ? rawStart : undefined;
    const end = rawEnd !== undefined && rawEnd > 0 && rawEnd <= 1 ? rawEnd : undefined;
    if (start !== undefined && end !== undefined) {
      if (start < end) {
        parts.push(`start=${fmtOptNum(start)}`);
        parts.push(`end=${fmtOptNum(end)}`);
      }
    } else if (start !== undefined) {
      parts.push(`start=${fmtOptNum(start)}`);
    } else if (end !== undefined) {
      parts.push(`end=${fmtOptNum(end)}`);
    }
    const decay = numVal(sc.errorDecayRate ?? sc.error_decay_rate ?? sc.decay);
    if (decay !== undefined && decay >= 0) parts.push(`decay=${fmtOptNum(decay)}`);
    const relative = numVal(sc.relativeL1Threshold ?? sc.relative_l1_threshold ?? sc.relative);
    if (relative !== undefined && relative >= 0) parts.push(`relative=${fmtOptNum(relative)}`);
  } else if (mode === 'dbcache' || mode === 'taylorseer' || mode === 'cache-dit') {
    const fn = numVal(sc.fnComputeBlocks ?? sc.fn_compute_blocks ?? sc.Fn);
    if (fn !== undefined && fn >= 0) parts.push(`Fn=${Math.round(fn)}`);
    const bn = numVal(sc.bnComputeBlocks ?? sc.bn_compute_blocks ?? sc.Bn);
    if (bn !== undefined && bn >= 0) parts.push(`Bn=${Math.round(bn)}`);
    const threshold = numVal(sc.residualDiffThreshold ?? sc.residual_diff_threshold ?? sc.threshold);
    if (threshold !== undefined && threshold >= 0) parts.push(`threshold=${fmtOptNum(threshold)}`);
    const warmup = numVal(sc.maxWarmupSteps ?? sc.max_warmup_steps ?? sc.warmup);
    if (warmup !== undefined && warmup >= 0) parts.push(`warmup=${Math.round(warmup)}`);
  } else if (mode === 'spectrum') {
    const w = numVal(sc.spectrumW ?? sc.spectrum_w ?? sc.w);
    if (w !== undefined) parts.push(`w=${fmtOptNum(w)}`);
    const m = numVal(sc.spectrumM ?? sc.spectrum_m ?? sc.m);
    if (m !== undefined && m >= 0) parts.push(`m=${Math.round(m)}`);
    const lam = numVal(sc.spectrumLam ?? sc.spectrum_lam ?? sc.lam);
    if (lam !== undefined) parts.push(`lam=${fmtOptNum(lam)}`);
    const win = numVal(sc.spectrumWindow ?? sc.spectrum_window ?? sc.window);
    if (win !== undefined && win >= 0) parts.push(`window=${Math.round(win)}`);
    const flex = numVal(sc.spectrumFlex ?? sc.spectrum_flex ?? sc.flex);
    if (flex !== undefined) parts.push(`flex=${fmtOptNum(flex)}`);
    const warmup = numVal(sc.maxWarmupSteps ?? sc.max_warmup_steps ?? sc.warmup);
    if (warmup !== undefined && warmup >= 0) parts.push(`warmup=${Math.round(warmup)}`);
    const stop = normOptRatio(sc.spectrumStopPercent ?? sc.spectrum_stop_percent ?? sc.stop);
    if (stop !== undefined && stop > 0 && stop <= 1) parts.push(`stop=${fmtOptNum(stop)}`);
  }
  return parts.length > 0 ? parts.join(',') : undefined;
}

export const QWEN_IMAGE_2_1_TURBO_CUSTOM_SIGMAS: readonly number[] = Object.freeze([
  1.0,
  0.978453,
  0.95418,
  0.926626,
  0.89508,
  0.845148,
  0.704534,
  0.414568,
  0.0,
]);

function isBackslashEscaped(str: string, index: number): boolean {
  let count = 0;
  for (let i = index - 1; i >= 0 && str[i] === '\\'; i--) {
    count++;
  }
  return count % 2 === 1;
}

export function sanitizeSdCppPromptAttention(prompt: string): string {
  const src = typeof prompt === 'string' ? prompt : String(prompt ?? '');
  if (!src || !src.includes('(') || !src.includes(':')) return src;

  const openStack: number[] = [];
  const escapePositions = new Set<number>();

  for (let i = 0; i < src.length; i++) {
    const ch = src[i];
    if (ch === '\\') {
      i++;
      continue;
    }
    if (ch === '(') {
      openStack.push(i);
    } else if (ch === ')') {
      if (openStack.length === 0) continue;
      const openIdx = openStack.pop()!;
      const inner = src.slice(openIdx + 1, i);
      const tailMatch = /:(\s*)([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*$/.exec(inner);
      if (!tailMatch) continue;
      const colonIdx = tailMatch.index;
      if (isBackslashEscaped(inner, colonIdx)) continue;

      const beforeColon = inner.slice(0, colonIdx);
      const wsAfterColon = tailMatch[1] || '';
      const weight = Number(tailMatch[2]);

      const isNumericRatioOrTime = /(?:^|[^A-Za-z0-9_])\d+(?:\.\d+)?\s*$/.test(beforeColon);
      const hasSpaceAfterColon = wsAfterColon.length > 0;
      const isOutOfSafeWeightRange = !Number.isFinite(weight) || weight < 0 || weight > 5;
      const hasEmptySubject = beforeColon.trim().length === 0;

      if (
        isNumericRatioOrTime ||
        hasSpaceAfterColon ||
        isOutOfSafeWeightRange ||
        hasEmptySubject
      ) {
        escapePositions.add(openIdx);
        escapePositions.add(i);
      }
    }
  }

  if (escapePositions.size === 0) return src;
  let out = '';
  for (let i = 0; i < src.length; i++) {
    out += escapePositions.has(i) ? `\\${src[i]}` : src[i];
  }
  return out;
}

export function isQwenImage21TurboModelName(name?: string): boolean {
  const raw = String(name || '').toLowerCase();
  if (!raw) return false;
  if (/qwen[-_.\s]?image[-_.\s]?2[._-]?1[-_.\s]?turbo/.test(raw)) return true;
  const norm = raw.replace(/[-_/\\]+/g, ' ');
  const hasQwen = /\bqwen/.test(norm);
  const has21 = /(?:^|[^0-9])2[.\s]1(?:[^0-9]|$)/.test(norm);
  const hasTurbo = /\bturbo\b/.test(norm);
  return hasQwen && has21 && hasTurbo;
}

export function isFlowMatchingDitModelName(name?: string): boolean {
  const raw = String(name || '');
  if (!raw) return false;
  const norm = raw
    .replace(/([A-Z]+)([A-Z][a-z])/g, '$1 $2')
    .replace(/([a-z])([A-Z])/g, '$1 $2')
    .replace(/[_\-./\\]+/g, ' ')
    .toLowerCase();
  if (/(?:^|[^a-z0-9])(sdxl|sd15|sd1\.5|illustrious|noobai|pony)(?:[^a-z]|$)/i.test(norm)) return false;
  return /(?:^|[^a-z0-9])(flux|moss(?:\s*image)?|qwen(?:\s*image)?|anima|z[\s_-]*image|sd\s*3(?:\s*\.?\s*5)?|wan|chroma|dit|lumina|hidream|ltx)(?:[^a-z]|$)/i.test(
    norm
  );
}

export function computeAdaptiveDitFlowShift(width: number, height: number): number {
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

export function parseCustomSigmasList(raw: unknown): number[] | undefined {
  if (typeof raw === 'string' && raw.trim()) {
    const normalizedPreset = raw.trim().toLowerCase().replace(/[\s_]+/g, '-');
    if (
      normalizedPreset === 'qwen-image-2.1-turbo' ||
      normalizedPreset === 'qwen-image-2-1-turbo'
    ) {
      return [...QWEN_IMAGE_2_1_TURBO_CUSTOM_SIGMAS];
    }
  }
  const nums = parseNumberList(raw, false);
  return nums && nums.length >= 2 ? nums : undefined;
}

function parseNumberList(raw: unknown, integersOnly = false): number[] | undefined {
  if (Array.isArray(raw)) {
    const nums = raw
      .map((v) => Number(v))
      .filter((n) => Number.isFinite(n) && n >= 0 && (!integersOnly || Number.isInteger(n)));
    return nums.length > 0 ? nums : undefined;
  }
  if (typeof raw === 'string' && raw.trim()) {
    const nums = raw
      .trim()
      .split(/[,\s]+/)
      .map((s) => Number(s.trim()))
      .filter((n) => Number.isFinite(n) && n >= 0 && (!integersOnly || Number.isInteger(n)));
    return nums.length > 0 ? nums : undefined;
  }
  return undefined;
}

const BUILTIN_HIRES_UPSCALERS: Record<string, string> = {
  lanczos: 'Lanczos',
  nearest: 'Nearest',
  latent: 'Latent',
  'latent (nearest)': 'Latent (nearest)',
  'latent (nearest-exact)': 'Latent (nearest-exact)',
  'latent (antialiased)': 'Latent (antialiased)',
  'latent (bicubic)': 'Latent (bicubic)',
  'latent (bicubic antialiased)': 'Latent (bicubic antialiased)',
};

const NON_MODEL_CAP_UPSCALER_RE =
  /^(none|null|off|disabled|default|model|lanczos|nearest|bilinear|bicubic|latent(\s*\(.*\))?)$/i;

const INVALID_DIFFUSION_NON_UPSCALER_RE =
  /^(?:diffusion_pytorch_model|pytorch_model|model|unet|vae|ae|taesd|clip[_-]?[lg]?|t5[_-]?xxl|lora|adapter_model)(?:[._-].*)?$/i;

function isNonModelCapabilityUpscalerName(raw: string): boolean {
  const trimmed = String(raw || '').trim();
  if (!trimmed) return true;
  if (NON_MODEL_CAP_UPSCALER_RE.test(trimmed)) return true;
  const stem = stripFileExt(trimmed);
  if (!stem || NON_MODEL_CAP_UPSCALER_RE.test(stem)) return true;
  if (INVALID_DIFFUSION_NON_UPSCALER_RE.test(stem)) return true;
  return false;
}

function stripFileExt(nameOrPath: string): string {
  const base = nameOrPath.split(/[\\/]/).pop() || nameOrPath;
  return base.replace(/\.(safetensors|gguf|ckpt|pt|pth|bin|sft)$/i, '').trim() || base;
}

function inferUpscalerNativeScale(nameOrPath?: string): number {
  const s = String(nameOrPath || '').toLowerCase();
  if (/(?:^|[^0-9])(2x|x2)(?:[^0-9]|$)/.test(s)) return 2;
  if (/(?:^|[^0-9])(8x|x8)(?:[^0-9]|$)/.test(s)) return 8;
  return 4;
}

export interface RequestedHiresUpscalerPlan {
  needsUpscalerDir: boolean;
  hiresEnabled: boolean;
  requestedRef: string;
}

export function resolveRequestedHiresUpscalerPlan(req: SdGenerateRequest): RequestedHiresUpscalerPlan {
  const sdcppExtRaw =
    (req.sdcpp_ext && typeof req.sdcpp_ext === 'object' ? req.sdcpp_ext : null) ||
    (req.sdcppExt && typeof req.sdcppExt === 'object' ? req.sdcppExt : null);
  const sdcppGenExt =
    sdcppExtRaw && typeof sdcppExtRaw.generate === 'object' && sdcppExtRaw.generate !== null
      ? (sdcppExtRaw.generate as Record<string, unknown>)
      : null;
  const rawHires =
    (sdcppGenExt?.hiresFix && typeof sdcppGenExt.hiresFix === 'object'
      ? (sdcppGenExt.hiresFix as Record<string, unknown>)
      : null) ||
    (req.hires && typeof req.hires === 'object' ? req.hires : null) ||
    (req.hiresFix && typeof req.hiresFix === 'object' ? req.hiresFix : null);
  const hiresEnabled =
    rawHires?.enabled === true ||
    rawHires?.enabled === 'on' ||
    (rawHires?.enabled === undefined && req.enable_hr === true);
  if (!hiresEnabled) {
    return { needsUpscalerDir: false, hiresEnabled: false, requestedRef: '' };
  }
  const explicitMode = typeof rawHires?.upscaler === 'string' ? rawHires.upscaler.trim() : '';
  const modelField = typeof rawHires?.upscalerModel === 'string' ? rawHires.upscalerModel.trim() : '';
  const legacyHrUp = typeof req.hr_upscaler === 'string' ? req.hr_upscaler.trim() : '';
  let rawUp = '';
  if (explicitMode && !/^(default|none|null|off|disabled)$/i.test(explicitMode)) {
    if (/^(esrgan|model)$/i.test(explicitMode)) {
      rawUp = modelField;
    } else {
      rawUp = explicitMode;
    }
  } else if (!explicitMode || explicitMode.toLowerCase() === 'default') {
    rawUp = modelField || legacyHrUp;
  }
  const cleanUp = rawUp.trim();
  const cleanLow = cleanUp.toLowerCase();
  if (!cleanUp || BUILTIN_HIRES_UPSCALERS[cleanLow]) {
    if (/^(esrgan|model)$/i.test(explicitMode)) {
      return { needsUpscalerDir: true, hiresEnabled: true, requestedRef: '' };
    }
    return { needsUpscalerDir: false, hiresEnabled: true, requestedRef: '' };
  }
  if (isNonModelCapabilityUpscalerName(cleanUp)) {
    return { needsUpscalerDir: false, hiresEnabled: true, requestedRef: '' };
  }
  return { needsUpscalerDir: true, hiresEnabled: true, requestedRef: cleanUp };
}

function resolveHiresUpscalerName(
  raw: string | undefined,
  catalog: ModelCatalog,
  mountedEntries: Array<{ entry: ModelEntry; stem: string; fileName: string }>
): string {
  const fallback = 'Latent (bicubic antialiased)';
  const clean = (raw || '').trim();
  const cleanLow = clean.toLowerCase();
  if (!clean || cleanLow === 'default' || cleanLow === 'none' || cleanLow === 'null' || cleanLow === 'off' || cleanLow === 'disabled') {
    return '';
  }
  const builtin = BUILTIN_HIRES_UPSCALERS[cleanLow];
  if (builtin) return builtin;
  if (isNonModelCapabilityUpscalerName(clean)) {
    return mountedEntries.length > 0 ? mountedEntries[0].stem : fallback;
  }
  const wantStem = stripFileExt(clean).toLowerCase();
  const wantLow = clean.toLowerCase();
  const mountedHit = mountedEntries.find(
    (m) =>
      m.entry.id === clean ||
      m.stem.toLowerCase() === wantStem ||
      m.fileName.toLowerCase() === wantLow ||
      m.entry.displayName.toLowerCase() === wantStem ||
      m.entry.filename.toLowerCase() === wantLow
  );
  if (mountedHit) return mountedHit.stem;
  const catHit = resolveModelRef(catalog, clean, ['upscalers']);
  if (catHit && !isNonModelCapabilityUpscalerName(catHit.filename)) {
    const stem = stripFileExt(catHit.filename);
    if (stem && !/[\\/]/.test(stem) && !/\.[a-z0-9]{2,12}$/i.test(stem)) return stem;
  }
  if (mountedEntries.length > 0) return mountedEntries[0].stem;
  return fallback;
}

/** sd-server는 구조화 `lora` 필드로만 LoRA를 적용하므로 활성 LoRA와 중복되는 프롬프트 `<lora:...>` 태그를 정리합니다. */
function stripRedundantLoraTags(prompt: string, entries: ModelEntry[]): string {
  if (!prompt || entries.length === 0 || !/<lora:/i.test(prompt)) return prompt.trim();
  const keys = new Set<string>();
  const addKey = (raw: string) => {
    const clean = normalizeSlashPath(raw.trim()).replace(/^(?:\.\/)+/, '').toLowerCase();
    if (!clean) return;
    keys.add(clean);
    const noExt = clean.replace(/\.[^/.]+$/, '');
    if (noExt) keys.add(noExt);
    const base = clean.split('/').pop() || '';
    if (base) {
      keys.add(base);
      const baseNoExt = base.replace(/\.[^/.]+$/, '');
      if (baseNoExt) keys.add(baseNoExt);
    }
  };
  for (const e of entries) {
    addKey(e.displayName);
    addKey(e.filename);
    addKey(e.relativePath);
  }
  const cleaned = prompt.replace(/<lora:([^:>]+):[^>]*>/gi, (full, rawName: string) => {
    const norm = normalizeSlashPath(String(rawName || '').trim()).replace(/^(?:\.\/)+/, '').toLowerCase();
    const normNoExt = norm.replace(/\.[^/.]+$/, '');
    return keys.has(norm) || keys.has(normNoExt) ? '' : full;
  });
  return cleaned
    .replace(/\s*,\s*,+/g, ', ')
    .replace(/\s{2,}/g, ' ')
    .replace(/^,\s*|\s*,$/g, '')
    .trim();
}

const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));

function findFreePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.once('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address();
      const port = typeof addr === 'object' && addr ? addr.port : 0;
      srv.close(() => resolve(port));
    });
  });
}

export const DEFAULT_INTERNAL_HTTP_MAX_RESPONSE_BYTES = 256 * 1024 * 1024;

export function createManagedLineSplitter(onLine: (line: string) => void, maxPendingBytes = 64 * 1024) {
  const decoder = new StringDecoder('utf8');
  let pending = '';
  const emitTrimmed = (raw: string) => {
    const t = raw.trim();
    if (t) onLine(t);
  };
  const drain = () => {
    let idx = pending.search(/[\r\n]/);
    while (idx !== -1) {
      const line = pending.slice(0, idx);
      const nextIdx = pending[idx] === '\r' && pending[idx + 1] === '\n' ? idx + 2 : idx + 1;
      pending = pending.slice(nextIdx);
      emitTrimmed(line);
      idx = pending.search(/[\r\n]/);
    }
    if (pending.length > maxPendingBytes) {
      emitTrimmed(pending);
      pending = '';
    }
  };
  return {
    push(chunk: Buffer | string) {
      const text = typeof chunk === 'string' ? chunk : decoder.write(chunk);
      if (!text) return;
      pending += text;
      drain();
    },
    flush() {
      const tail = decoder.end();
      if (tail) pending += tail;
      if (pending) {
        const rem = pending;
        pending = '';
        for (const seg of rem.split(/[\r\n]+/)) {
          emitTrimmed(seg);
        }
      }
    },
  };
}

export const INTERNAL_LOOPBACK_HTTP_AGENT = new http.Agent({
  keepAlive: true,
  maxSockets: 24,
  keepAliveMsecs: 30_000,
});

export function httpRequest(opts: {
  port: number;
  method: string;
  path: string;
  body?: unknown;
  signal?: AbortSignal;
  timeoutMs?: number;
  maxResponseBytes?: number;
  agent?: http.Agent | false;
}): Promise<{ status: number; text: string }> {
  return new Promise((resolve, reject) => {
    if (opts.signal?.aborted) {
      reject(new DOMException('Aborted', 'AbortError'));
      return;
    }
    const maxBytes =
      typeof opts.maxResponseBytes === 'number' && opts.maxResponseBytes > 0
        ? Math.floor(opts.maxResponseBytes)
        : DEFAULT_INTERNAL_HTTP_MAX_RESPONSE_BYTES;
    let settled = false;
    const cleanup = () => {
      opts.signal?.removeEventListener('abort', onAbort);
    };
    const finishResolve = (val: { status: number; text: string }) => {
      if (settled) return;
      settled = true;
      cleanup();
      resolve(val);
    };
    const finishReject = (err: unknown) => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(err);
    };
    const payload = opts.body === undefined ? undefined : Buffer.from(JSON.stringify(opts.body));
    const req = http.request(
      {
        host: '127.0.0.1',
        port: opts.port,
        method: opts.method,
        path: opts.path,
        agent: opts.agent ?? INTERNAL_LOOPBACK_HTTP_AGENT,
        headers: payload ? { 'Content-Type': 'application/json', 'Content-Length': payload.length } : {},
        ...(opts.timeoutMs !== undefined ? { timeout: opts.timeoutMs } : {}),
      },
      (res) => {
        const chunks: Buffer[] = [];
        let totalBytes = 0;
        res.on('data', (c: Buffer) => {
          if (settled) return;
          totalBytes += c.length;
          if (totalBytes > maxBytes) {
            const limitErr = new Error(`내부 HTTP 응답 크기 제한 ${maxBytes} 바이트를 초과했습니다.`);
            finishReject(limitErr);
            res.destroy(limitErr);
            req.destroy(limitErr);
            return;
          }
          chunks.push(c);
        });
        res.on('end', () => finishResolve({ status: res.statusCode || 0, text: Buffer.concat(chunks).toString('utf8') }));
        res.on('aborted', () => {
          req.destroy();
          finishReject(new Error('내부 HTTP 응답이 중단되었습니다.'));
        });
        res.on('error', (err) => {
          req.destroy();
          finishReject(err);
        });
      }
    );
    req.setTimeout(opts.timeoutMs ?? 0);
    const onAbort = () => req.destroy(new DOMException('Aborted', 'AbortError'));
    opts.signal?.addEventListener('abort', onAbort, { once: true });
    req.on('timeout', () => req.destroy(new Error('요청 시간이 초과되었습니다.')));
    req.on('error', (err) => finishReject(err));
    req.on('close', () => cleanup());
    if (payload) req.write(payload);
    req.end();
  });
}

function tcpReady(port: number): Promise<boolean> {
  return new Promise((resolve) => {
    const s = net.connect({ host: '127.0.0.1', port });
    s.once('connect', () => {
      s.destroy();
      resolve(true);
    });
    s.once('error', () => resolve(false));
    s.setTimeout(1500, () => {
      s.destroy();
      resolve(false);
    });
  });
}

export class VramManager extends EventEmitter {
  state: EngineState = 'IDLE';
  private mutexTail: Promise<void> = Promise.resolve();
  private llm: ManagedProc | null = null;
  private parkedBmoe: ManagedProc | null = null;
  private parkedBmoeIdleTimer: NodeJS.Timeout | null = null;
  private parkedBmoeIdleDeadline = 0;
  private preloadInFlight: {
    modelId: string;
    ac: AbortController;
    promise: Promise<LlmPreloadResult>;
  } | null = null;
  private sd: ManagedProc | null = null;
  private video: ManagedProc | null = null;
  private sdTimer: NodeJS.Timeout | null = null;
  private sdResidentUntil = 0;
  private idleTimer: NodeJS.Timeout | null = null;
  private idleDeadline = 0;
  private current: { kind: 'llm' | 'sd' | 'video'; isPreload?: boolean; abort: () => void } | null = null;
  private activeRequests = 0;
  private lastLlmWarnings: string[] = [];
  private lastSdWarnings: string[] = [];
  private lastLlmLogs = new LogRingBuffer(400);
  private lastSdLogs = new LogRingBuffer(400);
  private lastLlmEngineKind: ActiveLlmEngineKind = 'llama';
  private lastLlmActiveBackend = '';
  private lastLlmRoutingReason = '';
  private lastRandomSeed: number | null = null;
  private sdBatchedCfgOomFallback = false;
  readonly jobs = new Map<string, JobRecord>();
  readonly videoJobs = new Map<string, VideoJobRecord>();

  constructor(private deps: ManagerDeps) {
    super();
  }

  // ───────────── 기본 유틸 ─────────────

  private log(msg: string) {
    this.deps.log?.(msg);
  }

  private pushLlmLog(line: string) {
    const t = line.trim();
    if (!t) return;
    this.lastLlmLogs.push(t);
  }

  private pushSdLog(line: string) {
    const t = line.trim();
    if (!t) return;
    this.lastSdLogs.push(t);
  }

  private setState(next: EngineState) {
    if (this.state === next) return;
    this.state = next;
    this.emit('state', next);
    this.log(`상태: ${next} (${STATE_LABELS[next]})`);
  }

  private acquire(): Promise<() => void> {
    let release!: () => void;
    const next = new Promise<void>((r) => {
      release = r;
    });
    const prev = this.mutexTail;
    this.mutexTail = prev.then(() => next);
    return prev.then(() => release);
  }

  private spawnManaged(opts: {
    kind: 'llm' | 'sd' | 'video';
    engineKind?: ActiveLlmEngineKind;
    binary: string;
    prefixArgs: string[];
    args: string[];
    env: NodeJS.ProcessEnv;
    port: number;
    key: string;
    modelId: string;
    modelName: string;
  }): ManagedProc {
    const child = spawn(opts.binary, [...opts.prefixArgs, ...opts.args], {
      env: opts.env,
      windowsHide: true,
      stdio: ['ignore', 'pipe', 'pipe'],
      cwd: path.dirname(opts.binary),
    });
    let resolveExit!: () => void;
    const exitPromise = new Promise<void>((r) => {
      resolveExit = r;
    });
    const proc: ManagedProc = {
      kind: opts.kind,
      engineKind: opts.engineKind,
      child,
      pid: child.pid || 0,
      port: opts.port,
      key: opts.key,
      args: [...opts.args],
      modelId: opts.modelId,
      modelName: opts.modelName,
      imgGenEndpointMode: 'unknown',
      startedAt: Date.now(),
      logs: new LogRingBuffer(400),
      exited: false,
      exitPromise,
      lineListeners: new Set(),
    };
    const emitLine = (t: string) => {
      proc.logs.push(t);
      if (opts.kind === 'llm') {
        this.pushLlmLog(t);
        if (!proc.deviceLostDetected && VULKAN_DEVICE_LOST_RE.test(t)) {
          proc.deviceLostDetected = true;
          proc.deviceLostLine = t;
          proc.zombieReason = 'Vulkan device lost 감지';
          this.log(
            `[${opts.engineKind || 'llm'}] Vulkan device lost 감지 — 좀비 프로세스(pid=${proc.pid})를 종료하고 다음 요청 시 자동 재기동합니다: ${t.slice(0, 180)}`
          );
          void this.terminateZombieLlm(proc, 'vulkan_device_lost');
        }
      }
      if (opts.kind === 'sd') this.pushSdLog(t);
      for (const l of proc.lineListeners) l(t);
    };
    const stdoutSplitter = createManagedLineSplitter(emitLine);
    const stderrSplitter = createManagedLineSplitter(emitLine);
    child.stdout?.on('data', (buf: Buffer) => stdoutSplitter.push(buf));
    child.stdout?.once('end', () => stdoutSplitter.flush());
    child.stderr?.on('data', (buf: Buffer) => stderrSplitter.push(buf));
    child.stderr?.once('end', () => stderrSplitter.flush());
    child.once('error', (err) => {
      stdoutSplitter.flush();
      stderrSplitter.flush();
      const errLine = `프로세스 오류: ${err.message}`;
      proc.logs.push(errLine);
      if (opts.kind === 'llm') this.pushLlmLog(errLine);
      if (opts.kind === 'sd') this.pushSdLog(errLine);
      if (!proc.exited) {
        proc.exited = true;
        resolveExit();
      }
    });
    child.once('close', () => {
      stdoutSplitter.flush();
      stderrSplitter.flush();
    });
    child.once('exit', () => {
      proc.exited = true;
      resolveExit();
    });
    return proc;
  }

  private async stopProc(proc: ManagedProc | null): Promise<void> {
    if (!proc || proc.exited) return;
    const waitExit = async (ms: number) => {
      let timer: NodeJS.Timeout | undefined;
      try {
        await Promise.race([
          proc.exitPromise,
          new Promise<void>((r) => {
            timer = setTimeout(r, ms);
          }),
        ]);
      } finally {
        if (timer) clearTimeout(timer);
      }
      return proc.exited;
    };
    if (process.platform === 'win32' && proc.pid) {
      try {
        proc.child.kill();
      } catch {
        /* 이미 종료됨 */
      }
      if (await waitExit(500)) return;
      await new Promise<void>((resolve) => {
        execFile('taskkill', ['/PID', String(proc.pid), '/T', '/F'], { windowsHide: true }, () => resolve());
      });
      if (await waitExit(3000)) return;
      try {
        proc.child.kill('SIGKILL');
      } catch {
        /* 이미 종료됨 */
      }
      await waitExit(3000);
      return;
    }
    try {
      proc.child.kill('SIGTERM');
    } catch {
      /* 이미 종료됨 */
    }
    if (await waitExit(3000)) return;
    try {
      proc.child.kill('SIGKILL');
    } catch {
      /* 이미 종료됨 */
    }
    await waitExit(5000);
  }

  private isZombieLlm(proc: ManagedProc | null): boolean {
    if (!proc || proc.exited) return true;
    return Boolean(proc.deviceLostDetected || (proc.consecutiveHttp500Count ?? 0) >= ZOMBIE_LLM_HTTP500_THRESHOLD);
  }

  private async terminateZombieLlm(proc: ManagedProc, reason: string): Promise<void> {
    if (!proc) return;
    if (this.llm === proc) {
      this.llm = null;
    }
    if (this.parkedBmoe === proc) {
      this.clearParkedBmoeIdleTimer();
      this.parkedBmoe = null;
    }
    try {
      await this.stopProc(proc);
    } catch {
      /* ignore zombie kill error */
    }
    if (!this.llm && !this.sd && !this.video && this.activeRequests === 0) {
      this.setState('IDLE');
    }
    this.log(`[watchdog] 좀비 LLM 프로세스 종료 완료 (${reason}, pid=${proc.pid})`);
  }

  reportLlmInferenceStatus(
    port: number,
    status: number,
    errorDetail?: string
  ): { zombieKilled: boolean; reason?: string } {
    const proc = this.llm && this.llm.port === port ? this.llm : null;
    if (!proc || proc.exited) {
      return { zombieKilled: false };
    }
    if (status >= 200 && status < 300) {
      proc.consecutiveHttp500Count = 0;
      return { zombieKilled: false };
    }
    if (errorDetail && VULKAN_DEVICE_LOST_RE.test(errorDetail)) {
      proc.deviceLostDetected = true;
      proc.deviceLostLine = errorDetail.slice(0, 200);
      proc.zombieReason = 'Vulkan device lost 감지';
      this.log(
        `[${proc.engineKind || 'llm'}] 응답 오류에서 Vulkan device lost 감지 — 좀비 프로세스를 종료하고 자동 재기동 대기합니다.`
      );
      void this.terminateZombieLlm(proc, 'vulkan_device_lost');
      return { zombieKilled: true, reason: 'vulkan_device_lost' };
    }
    if (status >= 500) {
      const nextCount = (proc.consecutiveHttp500Count ?? 0) + 1;
      proc.consecutiveHttp500Count = nextCount;
      if (nextCount >= ZOMBIE_LLM_HTTP500_THRESHOLD) {
        proc.zombieReason = `연속 HTTP 500 오류(${nextCount}회)`;
        this.log(
          `[${proc.engineKind || 'llm'}] 연속 HTTP ${status} 오류 ${nextCount}회 누적 — 좀비 프로세스(pid=${proc.pid})를 종료하고 다음 요청 시 자동 재기동합니다.`
        );
        void this.terminateZombieLlm(proc, 'consecutive_http_500');
        return { zombieKilled: true, reason: 'consecutive_http_500' };
      }
    }
    return { zombieKilled: false };
  }

  private async waitSdServerReady(
    proc: ManagedProc,
    port: number,
    timeoutMs: number,
    signal: AbortSignal,
    label: string
  ): Promise<void> {
    await this.waitReady(
      proc,
      async () => {
        const fatalLine = findSdServerFatalLoadLine(proc.logs.tail(30));
        if (fatalLine) {
          throw new Error(`${label} 초기화 중 치명적 로드 실패가 감지되었습니다: ${fatalLine}`);
        }
        if (!(await tcpReady(port))) {
          return false;
        }
        try {
          const probeRes = await httpRequest({
            port,
            method: 'GET',
            path: '/sdcpp/v1/capabilities',
            signal,
            timeoutMs: 2500,
          });
          const fatalAfterProbe = findSdServerFatalLoadLine(proc.logs.tail(30));
          if (fatalAfterProbe) {
            throw new Error(`${label} 초기화 중 치명적 로드 실패가 감지되었습니다: ${fatalAfterProbe}`);
          }
          if (probeRes.status >= 500) {
            return false;
          }
          return probeRes.status > 0;
        } catch (err) {
          if (err instanceof Error && err.message.includes('치명적 로드 실패')) {
            throw err;
          }
          return false;
        }
      },
      timeoutMs,
      signal,
      label
    );
  }

  private tail(proc: ManagedProc, n = 8): string {
    return proc.logs.tail(n).join('\n');
  }

  private async waitReady(
    proc: ManagedProc,
    check: () => Promise<boolean>,
    timeoutMs: number,
    signal: AbortSignal,
    label: string
  ): Promise<void> {
    const start = Date.now();
    const pollSchedule = [25, 25, 50, 50, 100, 100, 200];
    let pollIdx = 0;
    let wakeWaiter: (() => void) | null = null;
    const wakeNow = () => {
      const w = wakeWaiter;
      wakeWaiter = null;
      w?.();
    };
    const onLine = (line: string) => {
      if (READY_LOG_HINT_RE.test(line)) {
        pollIdx = 0;
        wakeNow();
      }
    };
    proc.lineListeners.add(onLine);
    signal.addEventListener('abort', wakeNow, { once: true });
    void proc.exitPromise.then(wakeNow);
    try {
      for (;;) {
        if (signal.aborted) throw new DOMException('Aborted', 'AbortError');
        if (proc.exited) throw new Error(`${label} 프로세스가 시작 중 종료되었습니다.\n${this.tail(proc)}`);
        if (await check()) return;
        const remaining = timeoutMs - (Date.now() - start);
        if (remaining <= 0) throw new Error(`${label} 로드 시간이 초과되었습니다.`);
        const delayMs = Math.min(remaining, pollSchedule[Math.min(pollIdx, pollSchedule.length - 1)]);
        pollIdx += 1;
        await new Promise<void>((resolve) => {
          let done = false;
          let timer: NodeJS.Timeout | undefined;
          const finish = () => {
            if (done) return;
            done = true;
            if (timer) clearTimeout(timer);
            if (wakeWaiter === finish) wakeWaiter = null;
            resolve();
          };
          wakeWaiter = finish;
          timer = setTimeout(finish, delayMs);
        });
      }
    } finally {
      wakeWaiter = null;
      signal.removeEventListener('abort', wakeNow);
      proc.lineListeners.delete(onLine);
    }
  }

  private llmBinary(): { binary: string; prefix: string[]; env: NodeJS.ProcessEnv } {
    const cfg = this.deps.getConfig();
    const rt = this.deps.getRuntime();
    const binary = cfg.llama_binary_path || rt.llamaServerPath;
    if (!binary || !existsSync(binary)) {
      throw new HttpError(503, 'llama-server를 찾을 수 없습니다. 설정 화면에서 [런타임 준비]를 먼저 실행해 주세요.');
    }
    return { binary, prefix: cfg.llama_binary_prefix_args, env: buildRuntimeEnv(process.env, rt, binary) };
  }

  private bmoeBinary(): { binary: string; prefix: string[]; env: NodeJS.ProcessEnv } | null {
    const cfg = this.deps.getConfig();
    const rt = this.deps.getRuntime();
    const binary = cfg.bmoe_binary_path || rt.bmoeServerPath;
    if (!binary || !existsSync(binary)) return null;
    return { binary, prefix: cfg.bmoe_binary_prefix_args ?? [], env: buildRuntimeEnv(process.env, rt, binary) };
  }

  private sdBinary(): { binary: string; prefix: string[]; env: NodeJS.ProcessEnv } {
    const cfg = this.deps.getConfig();
    const rt = this.deps.getRuntime();
    const binary = cfg.sd_binary_path || rt.sdServerPath;
    if (!binary || !existsSync(binary)) {
      throw new HttpError(503, 'sd-server를 찾을 수 없습니다. 설정 화면에서 [런타임 준비]를 먼저 실행해 주세요.');
    }
    return { binary, prefix: cfg.sd_binary_prefix_args, env: buildRuntimeEnv(process.env, rt, binary) };
  }

  private sdCliBinary(): { binary: string; prefix: string[]; env: NodeJS.ProcessEnv } | null {
    const cfg = this.deps.getConfig();
    const rt = this.deps.getRuntime();
    const explicit = (cfg.sd_cli_binary_path || '').trim();
    if (explicit && existsSync(explicit)) {
      return {
        binary: explicit,
        prefix: cfg.sd_cli_binary_prefix_args ?? [],
        env: buildRuntimeEnv(process.env, rt, explicit),
      };
    }
    if (rt.sdCliPath && existsSync(rt.sdCliPath)) {
      return {
        binary: rt.sdCliPath,
        prefix: [],
        env: buildRuntimeEnv(process.env, rt, rt.sdCliPath),
      };
    }
    const sdServerPath = (cfg.sd_binary_path || rt.sdServerPath || '').trim();
    if (sdServerPath && existsSync(sdServerPath)) {
      const siblingDir = path.dirname(sdServerPath);
      const exeExt = process.platform === 'win32' ? '.exe' : '';
      const candidates = [`sd-cli${exeExt}`, `sd${exeExt}`];
      for (const name of candidates) {
        const candidate = path.join(siblingDir, name);
        if (existsSync(candidate) && path.resolve(candidate).toLowerCase() !== path.resolve(sdServerPath).toLowerCase()) {
          return {
            binary: candidate,
            prefix: [],
            env: buildRuntimeEnv(process.env, rt, candidate),
          };
        }
      }
    }
    return null;
  }

  // ───────────── LLM ─────────────

  resolveLlmModel(ref?: string | null): ModelEntry {
    const catalog = this.deps.getCatalog();
    if (ref && ref.trim()) {
      const hit = resolveModelRef(catalog, ref, ['llm']);
      if (!hit) throw new HttpError(404, `LLM 모델을 찾을 수 없습니다: ${ref}`);
      return hit;
    }
    if (this.llm && !this.llm.exited) {
      const resident = catalog.models.find((m) => m.id === this.llm?.modelId);
      if (resident) return resident;
    }
    const first = catalog.models.find((m) => m.category === 'llm');
    if (!first) throw new HttpError(404, '사용할 수 있는 LLM 모델이 없습니다. 모델 폴더를 설정해 주세요.');
    return first;
  }

  llmPresetFor(model: ModelEntry): LlmPreset {
    const store = this.deps.getPresets();
    return store.llm[model.id] ?? store.llm_default;
  }

  private clearIdleTimer() {
    if (this.idleTimer) clearTimeout(this.idleTimer);
    this.idleTimer = null;
    this.idleDeadline = 0;
  }

  private clearParkedBmoeIdleTimer() {
    if (this.parkedBmoeIdleTimer) clearTimeout(this.parkedBmoeIdleTimer);
    this.parkedBmoeIdleTimer = null;
    this.parkedBmoeIdleDeadline = 0;
  }

  private scheduleParkedBmoeIdle() {
    this.clearParkedBmoeIdleTimer();
    const sec = this.deps.getConfig().llm_idle_timeout_sec;
    if (sec < 0 || !this.parkedBmoe || this.parkedBmoe.exited) return;
    const ms = Math.max(200, Math.round(sec * 1000));
    this.parkedBmoeIdleDeadline = Date.now() + ms;
    this.parkedBmoeIdleTimer = setTimeout(() => void this.idleTerminateParkedBmoe(), ms);
  }

  private async idleTerminateParkedBmoe(): Promise<void> {
    const release = await this.acquire();
    try {
      if (!this.parkedBmoe) return;
      if (this.current || this.hasQueuedOrRunningSdWork() || this.hasActiveVideoWork()) {
        this.scheduleParkedBmoeIdle();
        return;
      }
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
      this.log('[bmoe] 유휴 시간 경과 — 대기 중인 bmoe-server 프로세스 종료');
    } finally {
      release();
    }
  }

  private abortPreloadIfActive(): void {
    if (this.preloadInFlight && !this.preloadInFlight.ac.signal.aborted) {
      this.preloadInFlight.ac.abort();
    }
  }

  private hasQueuedOrRunningSdWork(): boolean {
    if (this.state === 'SD_LOADING' || this.state === 'SD_GENERATING') return true;
    for (const r of this.jobs.values()) {
      if (r.job.status === 'queued' || r.job.status === 'running') return true;
    }
    return false;
  }

  private async tryParkBmoeDaemon(proc: ManagedProc): Promise<boolean> {
    if (proc.exited) return false;
    try {
      const unloadRes = await httpRequest({
        port: proc.port,
        method: 'POST',
        path: '/api/session/unload',
        body: {},
        timeoutMs: 10000,
      });
      if (unloadRes.status < 200 || unloadRes.status >= 300) {
        this.log(`[bmoe] session/unload 응답 오류(${unloadRes.status}) — 프로세스 종료 폴백`);
        return false;
      }
      const parkPollDelays = [50, 50, 100, 150, 200];
      for (let attempt = 0; attempt <= parkPollDelays.length; attempt += 1) {
        if (proc.exited) return false;
        try {
          const infoRes = await httpRequest({
            port: proc.port,
            method: 'GET',
            path: '/api/info',
            timeoutMs: 3000,
          });
          if (infoRes.status >= 200 && infoRes.status < 300) {
            const parsed = JSON.parse(infoRes.text) as { state?: string };
            if (String(parsed?.state || '').toLowerCase() === 'empty') {
              this.log(`[bmoe] session/unload 완료(state=empty) — 빈 데몬 대기 보관 (pid=${proc.pid})`);
              return true;
            }
          }
        } catch {
          // retry briefly
        }
        if (attempt < parkPollDelays.length) await sleep(parkPollDelays[attempt]);
      }
      this.log('[bmoe] /api/info state=empty 미확인 — 프로세스 종료 폴백');
      return false;
    } catch (err) {
      this.log(`[bmoe] session/unload 실패(${err instanceof Error ? err.message : String(err)}) — 프로세스 종료 폴백`);
      return false;
    }
  }

  private async tryRestoreParkedBmoe(
    proc: ManagedProc,
    model: ModelEntry,
    timeoutMs: number,
    signal: AbortSignal
  ): Promise<boolean> {
    if (proc.exited) return false;
    const norm = (v: unknown) =>
      typeof v === 'string' ? normalizeSlashPath(v.trim()).toLowerCase() : '';
    const targetAbs = norm(model.absolutePath);
    const targetBase = path.basename(targetAbs);

    const waitHealth = () =>
      this.waitReady(
        proc,
        async () => {
          try {
            const r = await httpRequest({ port: proc.port, method: 'GET', path: '/health', signal, timeoutMs: 3000 });
            return r.status === 200;
          } catch {
            return false;
          }
        },
        timeoutMs,
        signal,
        'BigMoeOnEdge'
      );

    try {
      const runsRes = await httpRequest({
        port: proc.port,
        method: 'GET',
        path: '/api/runs',
        signal,
        timeoutMs: 5000,
      });
      if (runsRes.status >= 200 && runsRes.status < 300) {
        const parsed = JSON.parse(runsRes.text) as unknown;
        const list: Array<Record<string, unknown>> = Array.isArray(parsed)
          ? parsed
          : Array.isArray((parsed as { runs?: unknown[] })?.runs)
            ? ((parsed as { runs: Array<Record<string, unknown>> }).runs)
            : [];
        const loadable = list.filter((r) => r && r.loadable === true && r.id !== undefined && r.id !== null);
        const matchesModel = (r: Record<string, unknown>) => {
          const candidates = [r.model, r.model_path, r.modelPath, r.filename, r.name]
            .map(norm)
            .filter(Boolean);
          if (candidates.length === 0) return false;
          return candidates.some((c) => c === targetAbs || c === targetBase || c.endsWith(`/${targetBase}`));
        };
        const matched = loadable.filter(matchesModel);
        const pool = matched.length > 0 ? matched : loadable.filter((r) => !r.model && !r.model_path && !r.modelPath);
        if (pool.length > 0) {
          const score = (r: Record<string, unknown>, idx: number) => {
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
            method: 'POST',
            path: '/api/runs/load',
            body: { id: best.id },
            signal,
            timeoutMs: 15000,
          });
          if (loadRes.status >= 200 && loadRes.status < 300) {
            await waitHealth();
            this.log(`[bmoe] runs/load 즉시 복원 완료 (id=${String(best.id)}, pid=${proc.pid})`);
            return true;
          }
        }
      }
    } catch (err) {
      if (signal.aborted) throw err;
      this.log(`[bmoe] runs/load 시도 실패(${err instanceof Error ? err.message : String(err)}) — session/load 시도`);
    }

    try {
      const sesRes = await httpRequest({
        port: proc.port,
        method: 'POST',
        path: '/api/session/load',
        body: { model: model.absolutePath },
        signal,
        timeoutMs: 15000,
      });
      if (sesRes.status >= 200 && sesRes.status < 300) {
        await waitHealth();
        this.log(`[bmoe] session/load 복원 완료 (pid=${proc.pid})`);
        return true;
      }
    } catch (err) {
      if (signal.aborted) throw err;
      this.log(`[bmoe] session/load 실패(${err instanceof Error ? err.message : String(err)}) — 신규 기동 폴백`);
    }
    return false;
  }

  private async isLlamaSlot0ConfirmedEmpty(proc: ManagedProc): Promise<boolean> {
    try {
      const res = await httpRequest({
        port: proc.port,
        method: 'GET',
        path: '/slots',
        timeoutMs: 400,
      });
      if (res.status < 200 || res.status >= 300 || !res.text) return false;
      const parsed = JSON.parse(res.text) as unknown;
      if (!Array.isArray(parsed) || parsed.length === 0) return false;
      const slot0 =
        parsed.find((s): s is Record<string, unknown> => Boolean(s && typeof s === 'object' && (s as { id?: unknown }).id === 0)) ??
        (typeof parsed[0] === 'object' && parsed[0] !== null ? (parsed[0] as Record<string, unknown>) : null);
      if (!slot0) return false;
      if (slot0.is_processing === true) return false;
      if (typeof slot0.n_past === 'number' && slot0.n_past === 0) return true;
      if (typeof slot0.n_cached === 'number' && slot0.n_cached === 0 && !(typeof slot0.n_past === 'number' && slot0.n_past > 0)) {
        return true;
      }
      if (Array.isArray(slot0.cache_tokens) && slot0.cache_tokens.length === 0 && !(typeof slot0.n_past === 'number' && slot0.n_past > 0)) {
        return true;
      }
      return false;
    } catch {
      return false;
    }
  }

  private async trySaveLlamaSlotSnapshot(proc: ManagedProc): Promise<void> {
    if (proc.engineKind !== 'llama' || proc.exited || !proc.slotSnapshotEnabled || !proc.slotSaveDir) {
      return;
    }
    if (!proc.hasInferenceActivity) {
      this.log('[llama] 활성 대화가 없어 KV 스냅샷 저장을 건너뜁니다.');
      return;
    }
    if (await this.isLlamaSlot0ConfirmedEmpty(proc)) {
      this.log('[llama] 캐시된 KV 상태가 비어 있어 스냅샷 저장을 건너뜁니다.');
      return;
    }
    const filename = `${proc.key}.bin`;
    try {
      await fsp.mkdir(proc.slotSaveDir, { recursive: true });
      const res = await httpRequest({
        port: proc.port,
        method: 'POST',
        path: '/slots/0?action=save',
        body: { filename },
        timeoutMs: 2500,
      });
      if (res.status >= 200 && res.status < 300) {
        this.log(`[llama] NVMe KV 스냅샷 저장 완료: ${filename}`);
        await pruneSlotCacheDir(proc.slotSaveDir, 2);
      } else {
        this.log(`[llama] KV 스냅샷 저장 건너뜀: 상태 ${res.status}`);
      }
    } catch (err) {
      this.log(`[llama] KV 스냅샷 저장 실패로 건너뜀: ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  private async tryRestoreLlamaSlotSnapshot(proc: ManagedProc, signal: AbortSignal): Promise<void> {
    if (proc.engineKind !== 'llama' || proc.exited || !proc.slotSnapshotEnabled || !proc.slotSaveDir) {
      return;
    }
    const filename = `${proc.key}.bin`;
    const fullPath = path.join(proc.slotSaveDir, filename);
    try {
      const st = await fsp.stat(fullPath);
      if (!st.isFile() || st.size <= 0) return;
    } catch {
      return;
    }
    try {
      const res = await httpRequest({
        port: proc.port,
        method: 'POST',
        path: '/slots/0?action=restore',
        body: { filename },
        signal,
        timeoutMs: 3500,
      });
      if (res.status >= 200 && res.status < 300) {
        this.log(`[llama] NVMe KV 스냅샷 복원 완료: ${filename}`);
      } else {
        this.log(`[llama] KV 스냅샷 복원 건너뜀: 상태 ${res.status}`);
      }
    } catch (err) {
      if (signal.aborted) throw err;
      this.log(`[llama] KV 스냅샷 복원 실패로 건너뜀: ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  private async unloadLlmForMediaSwitch(opts?: { discardParkedBmoe?: boolean }): Promise<void> {
    if (!this.llm) return;
    this.clearIdleTimer();
    this.setState('UNLOADING');
    const proc = this.llm;
    this.llm = null;
    this.lastLlmWarnings = [];

    if (proc.engineKind === 'bmoe' && !proc.exited) {
      if (opts?.discardParkedBmoe) {
        this.log('[bmoe] SD/미디어 전환 시 VRAM 여유 부족 — 대기 데몬을 유지하지 않고 즉시 종료합니다.');
        await this.stopProc(proc);
        if (this.parkedBmoe) {
          this.clearParkedBmoeIdleTimer();
          const stale = this.parkedBmoe;
          this.parkedBmoe = null;
          await this.stopProc(stale);
        }
        return;
      }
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

    if (proc.engineKind === 'llama' && !proc.exited) {
      await this.trySaveLlamaSlotSnapshot(proc);
    }
    await this.stopProc(proc);
  }

  private async discardParkedBmoeIfPresent(reason: string): Promise<boolean> {
    if (!this.parkedBmoe) return false;
    this.clearParkedBmoeIdleTimer();
    const parked = this.parkedBmoe;
    this.parkedBmoe = null;
    this.log(`[bmoe] ${reason} — 대기 중인 bmoe-server(pid=${parked.pid})를 즉시 종료합니다.`);
    await this.stopProc(parked);
    return true;
  }

  private scheduleIdle() {
    this.clearIdleTimer();
    const sec = this.deps.getConfig().llm_idle_timeout_sec;
    if (sec < 0 || !this.llm) return;
    const ms = sec * 1000;
    this.idleDeadline = Date.now() + ms;
    this.idleTimer = setTimeout(() => void this.idleUnload(), ms);
  }

  /** 설정 변경 후 남은 대기 시간을 다시 계산합니다. */
  rescheduleIdle() {
    if (this.llm && this.state === 'LLM_READY') this.scheduleIdle();
  }

  /**
   * 원격/로컬 엔진 설정 변경 직후 유휴 캐시를 안전하게 무효화합니다.
   * 진행 중인 생성·채팅 스트림은 절대 중단하지 않습니다.
   */
  notifyEngineSettingsUpdated(opts: { sdChanged?: boolean; llmChanged?: boolean }): {
    sdInvalidated: boolean;
    llmRunning: boolean;
    llmBusy: boolean;
    llmReloadOnNextRequest: boolean;
  } {
    let sdInvalidated = false;
    if (opts.sdChanged && this.sd && !this.sd.exited) {
      this.sd.key = '';
      sdInvalidated = true;
      if (this.state === 'IDLE' && !this.current) {
        this.clearSdTimer();
        void this.unloadIdleSdSafely();
      }
    }
    const llmAlive = Boolean(this.llm && !this.llm.exited);
    if (opts.llmChanged && this.parkedBmoe && !this.parkedBmoe.exited) {
      // PB-11: 전체 키만 무효화하고 핵심 런타임 키(bmoeCoreKey)는 유지해 샘플링·사소 설정 변경 시 파킹 데몬을 재사용합니다.
      this.parkedBmoe.key = '';
    }
    const llmBusy = this.state === 'LLM_GENERATING' || this.state === 'LLM_LOADING' || this.activeRequests > 0;
    const llmReloadOnNextRequest = Boolean(opts.llmChanged && llmAlive);
    return {
      sdInvalidated,
      llmRunning: llmAlive,
      llmBusy,
      llmReloadOnNextRequest,
    };
  }

  private async unloadIdleSdSafely(): Promise<void> {
    const release = await this.acquire();
    try {
      if (!this.sd || this.sd.exited || this.state !== 'IDLE' || this.current) return;
      this.clearSdTimer();
      this.setState('UNLOADING');
      const proc = this.sd;
      this.sd = null;
      this.lastSdWarnings = [];
      await this.stopProc(proc);
      this.setState('IDLE');
    } finally {
      release();
    }
  }

  private async idleUnload() {
    const release = await this.acquire();
    try {
      if (this.llm && this.state === 'LLM_READY') {
        const remain = this.idleDeadline - Date.now();
        if (remain > 50) {
          this.idleTimer = setTimeout(() => void this.idleUnload(), remain);
          return;
        }
        this.setState('UNLOADING');
        const proc = this.llm;
        this.llm = null;
        this.lastLlmWarnings = [];
        this.idleDeadline = 0;
        if (proc.engineKind === 'llama' && !proc.exited) {
          await this.trySaveLlamaSlotSnapshot(proc);
        }
        await this.stopProc(proc);
        if (this.parkedBmoe) {
          this.clearParkedBmoeIdleTimer();
          const parked = this.parkedBmoe;
          this.parkedBmoe = null;
          await this.stopProc(parked);
        }
        this.setState('IDLE');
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

  private resolveExternalMtpPath(
    catalog: ModelCatalog,
    preset: LlmPreset,
    mainModelPath: string
  ): { resolvedPath?: string; warning?: string } {
    const rawMtpRef = (preset.specMtpModelPath || '').trim();
    const rawDraftRef = (preset.draft_model_id || '').trim();
    const candidateRef = rawMtpRef || rawDraftRef;
    if (!candidateRef) return {};
    const fromCatalog = resolveModelRef(catalog, candidateRef, ['draft_mtp', 'llm']);
    if (fromCatalog) {
      if (fromCatalog.absolutePath.toLowerCase() === mainModelPath.toLowerCase()) {
        return { warning: '외부 MTP/드래프트 모델이 메인 모델과 동일해 제외했습니다.' };
      }
      return { resolvedPath: fromCatalog.absolutePath };
    }
    if (rawMtpRef && !rawMtpRef.includes('\0')) {
      const normalized = normalizeFsPath(rawMtpRef);
      if (normalized && normalized.toLowerCase().endsWith('.gguf') && existsSync(normalized)) {
        try {
          if (statSync(normalized).isFile()) {
            if (path.resolve(normalized).toLowerCase() === path.resolve(mainModelPath).toLowerCase()) {
              return { warning: '외부 MTP 모델이 메인 모델과 동일해 제외했습니다.' };
            }
            return { resolvedPath: path.resolve(normalized) };
          }
        } catch {
          /* fall through */
        }
      }
      return { warning: `외부 MTP 모델 파일을 찾을 수 없어 내장 MTP/단독 모드로 전환합니다: ${rawMtpRef}` };
    }
    return {};
  }

  private getAuxiliaryRuntimeControls(): IdleAuxiliaryRuntimeControls {
    const ov = this.deps.auxRuntimes;
    return {
      isAudioRunning: ov?.isAudioRunning ?? isZonosServerRunning,
      getAudioLeaseCount: ov?.getAudioLeaseCount ?? getActiveAudioCppLeaseCount,
      getAudioBackend: ov?.getAudioBackend ?? getActiveZonosServerBackend,
      stopAudio: ov?.stopAudio ?? (() => stopAudioCppServer()),
      isEmbeddingRunning: ov?.isEmbeddingRunning ?? isEmbeddingServerRunning,
      getEmbeddingInFlightCount: ov?.getEmbeddingInFlightCount ?? getActiveEmbeddingRequestCount,
      stopEmbedding: ov?.stopEmbedding ?? stopEmbeddingServer,
    };
  }

  private async reclaimIdleAuxiliaryForModelLoad(targetLabel: string): Promise<void> {
    await reclaimIdleAuxiliaryRuntimes(
      targetLabel,
      this.getAuxiliaryRuntimeControls(),
      (m) => this.log(m)
    );
  }

  private async releaseGpuAudioForVram(targetLabel: string): Promise<void> {
    const controls = this.getAuxiliaryRuntimeControls();
    const zonosBackend = controls.getAudioBackend();
    if (zonosBackend && zonosBackend !== 'cpu' && controls.getAudioLeaseCount() <= 0) {
      this.log(`[vram] ${targetLabel} 실행 전 GPU 점유 음성 엔진(${zonosBackend})을 자동 해제합니다.`);
      await controls.stopAudio().catch(() => undefined);
    }
  }

  private async ensureLlm(
    model: ModelEntry,
    preset: LlmPreset,
    signal: AbortSignal
  ): Promise<{ port: number; preset: LlmPreset; reused: boolean }> {
    const cfg = this.deps.getConfig();
    const catalog = this.deps.getCatalog();
    const rt = this.deps.getRuntime();
    const store = this.deps.getPresets();
    const hasModelOverride = Boolean(store.llm[model.id]?.llm_engine);
    const requestedMode: LlmEngineMode = hasModelOverride
      ? (preset.llm_engine ?? 'auto')
      : (preset.llm_engine ?? cfg.llm_engine ?? 'auto');
    const bmoe = this.bmoeBinary();
    const gpuInfo = this.deps.getGpu?.();
    const gpuVramTotalMb = gpuInfo && gpuInfo.backend !== 'cpu' ? gpuInfo.vramTotalMb : 0;
    const gpuVramFreeMb = gpuInfo && gpuInfo.backend !== 'cpu' ? gpuInfo.vramFreeMb : 0;
    const hostTotalRamMb = Math.round(os.totalmem() / (1024 * 1024));
    // PB-10 / PL-11: 바이너리 프로브 전에 엔진 라우팅 후보를 먼저 판별해 BMoE 모델이나 일반 모델에서 불필요한 llama-server 선행 프로브를 차단합니다.
    const prelimDecision = resolveLlmEngineForModel({
      mode: requestedMode,
      model,
      bmoeAvailable: Boolean(bmoe),
      gpuVramTotalMb,
      hostTotalRamMb,
      modelSizeBytes: model.sizeBytes,
      llamaSupportsMoeCache: false,
    });
    let preProbedLlama: { binary: string; prefix: string[]; env: NodeJS.ProcessEnv; probe: HelpProbe } | null = null;
    const shouldCheckLlamaMoeCache =
      requestedMode === 'auto' &&
      prelimDecision.activeEngine === 'bmoe' &&
      prelimDecision.isMoe &&
      Boolean(bmoe) &&
      gpuVramTotalMb > 0 &&
      gpuVramTotalMb <= 25600 &&
      model.sizeBytes >= gpuVramTotalMb * 1024 * 1024 * 1.15 &&
      model.sizeBytes <= hostTotalRamMb * 1024 * 1024 * 0.78;
    let decision = prelimDecision;
    if (shouldCheckLlamaMoeCache) {
      try {
        const llamaBin = this.llmBinary();
        const llamaProbe = await probeSupportedFlags(llamaBin.binary, llamaBin.prefix, llamaBin.env);
        preProbedLlama = { ...llamaBin, probe: llamaProbe };
        if (llamaProbe.ok && llamaProbe.flags.has('--moe-cache-mib')) {
          decision = resolveLlmEngineForModel({
            mode: requestedMode,
            model,
            bmoeAvailable: Boolean(bmoe),
            gpuVramTotalMb,
            hostTotalRamMb,
            modelSizeBytes: model.sizeBytes,
            llamaSupportsMoeCache: true,
          });
        }
      } catch {
        preProbedLlama = null;
      }
    }
    const extraResolutionWarnings: string[] = [];
    if (decision.warning) extraResolutionWarnings.push(decision.warning);
    this.log(`LLM 라우팅 결정: ${decision.activeEngine} (${decision.reason}) — 모델: ${model.displayName}`);

    const mtpRequested = preset.specMtpEnabled === true || preset.speculative_mode === 'draft-mtp';
    let draftModelPath: string | undefined;
    let specMtpModelPath: string | undefined;

    if (mtpRequested) {
      const mtpResolved = this.resolveExternalMtpPath(catalog, preset, model.absolutePath);
      specMtpModelPath = mtpResolved.resolvedPath;
      if (mtpResolved.warning) extraResolutionWarnings.push(mtpResolved.warning);
      if (!specMtpModelPath && !preset.specMtpModelPath && preset.draft_model_id) {
        throw new HttpError(404, `드래프트/MTP 모델을 찾을 수 없습니다: ${preset.draft_model_id}`);
      }
    } else if (preset.speculative_mode !== 'none' && preset.draft_model_id) {
      const draft = resolveModelRef(catalog, preset.draft_model_id, ['draft_mtp', 'llm']);
      if (!draft) {
        throw new HttpError(404, `드래프트/MTP 모델을 찾을 수 없습니다: ${preset.draft_model_id}`);
      }
      draftModelPath = draft.absolutePath;
    }

    const specMtpDraftMax =
      mtpRequested && preset.specMtpEnabled && preset.specMtpDraftMax !== undefined && preset.spec_draft_n_max === 16
        ? Math.max(1, Math.min(4, Math.round(preset.specMtpDraftMax)))
        : undefined;
    const bmoeSpecMtpDraftMax =
      mtpRequested && preset.spec_draft_n_max === 16
        ? Math.max(1, Math.min(8, Math.round(preset.specMtpDraftMax ?? 4)))
        : undefined;

    const modelHasMtpHead =
      model.gguf?.detectionSource === 'gguf_metadata'
        ? Boolean(model.gguf.hasMtpHead)
        : undefined;

    if (decision.activeEngine === 'bmoe' && bmoe) {
      const probe = await probeSupportedFlags(bmoe.binary, bmoe.prefix, bmoe.env);
      const dataDir = bmoeDataDirFor(cfg.runtime_dir);
      await fsp.mkdir(dataDir, { recursive: true });
      const modelsDir = path.dirname(model.absolutePath);
      const bmoeCudaAvailable = rt.backend === 'cuda' && rt.bmoeCudaPackReady;
      const probeArgs = buildBmoeArgs({
        modelPath: model.absolutePath,
        draftModelPath,
        specMtpEnabled: mtpRequested,
        specMtpModelPath,
        specMtpDraftMax: bmoeSpecMtpDraftMax,
        modelHasMtpHead,
        cudaAvailable: bmoeCudaAvailable,
        host: '127.0.0.1',
        port: 0,
        dataDir,
        modelsDir,
        preset,
        probe,
        hostTotalRamMb,
        modelSizeBytes: model.sizeBytes,
        gpuVramTotalMb,
        gpuVramFreeMb,
      });
      const key = createHash('sha1').update(`bmoe:${JSON.stringify(probeArgs.args)}`).digest('hex');
      const bmoeCoreKey = computeBmoeCoreRuntimeKey(probeArgs.args);
      const activeBackend = rt.bmoeCudaPackReady && rt.backend === 'cuda' ? 'BigMoeOnEdge CUDA' : 'BigMoeOnEdge';
      this.lastLlmEngineKind = 'bmoe';
      this.lastLlmActiveBackend = activeBackend;
      this.lastLlmRoutingReason = decision.reason;

      if (
        this.llm &&
        !this.isZombieLlm(this.llm) &&
        this.llm.engineKind === 'bmoe' &&
        (this.llm.key === key || (this.llm.bmoeCoreKey && this.llm.bmoeCoreKey === bmoeCoreKey))
      ) {
        this.llm.key = key;
        return { port: this.llm.port, preset: probeArgs.preset, reused: true };
      }
      const bmoeWarnings = [...extraResolutionWarnings, ...probeArgs.warnings];
      if (rt.backend === 'cuda' && !rt.bmoeCudaPackReady) {
        bmoeWarnings.push(
          'BigMoeOnEdge CUDA 팩(ggml-cuda.dll)이 감지되지 않았습니다. [BigMoeOnEdge CUDA 설치]를 실행하면 CUDA 가속을 사용할 수 있습니다.'
        );
      }
      this.lastLlmWarnings = bmoeWarnings;
      if (this.llm) {
        this.setState('UNLOADING');
        const old = this.llm;
        this.llm = null;
        if (old.engineKind === 'llama' && !old.exited) {
          await this.trySaveLlamaSlotSnapshot(old);
        }
        await this.stopProc(old);
      }
      if (signal.aborted) throw new DOMException('Aborted', 'AbortError');
      await this.reclaimIdleAuxiliaryForModelLoad(`LLM(${model.displayName})`);
      if (signal.aborted) throw new DOMException('Aborted', 'AbortError');

      // SD/Video 전환 후 빈 상태로 보관된 동일 핵심 런타임 설정 bmoe-server가 있으면 runs/load로 즉시 복원
      if (
        this.parkedBmoe &&
        !this.isZombieLlm(this.parkedBmoe) &&
        (this.parkedBmoe.key === key || (this.parkedBmoe.bmoeCoreKey && this.parkedBmoe.bmoeCoreKey === bmoeCoreKey))
      ) {
        this.clearParkedBmoeIdleTimer();
        const parked = this.parkedBmoe;
        this.parkedBmoe = null;
        this.setState('LLM_LOADING');
        try {
          const restored = await this.tryRestoreParkedBmoe(parked, model, cfg.llm_load_timeout_sec * 1000, signal);
          if (restored) {
            parked.key = key;
            parked.bmoeCoreKey = bmoeCoreKey;
            this.llm = parked;
            return { port: parked.port, preset: probeArgs.preset, reused: false };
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

      if (signal.aborted) throw new DOMException('Aborted', 'AbortError');
      this.setState('LLM_LOADING');
      const port = await findFreePort();
      const launchArgs = replaceArgFlagValue(probeArgs.args, '--port', String(port));
      const startMsg = `[rona] ${activeBackend} 시작 (port=${port}, model=${model.displayName}, ${decision.reason})`;
      this.log(`bmoe-server 실행 인자: ${launchArgs.join(' ')}`);
      this.pushLlmLog(startMsg);
      const proc = this.spawnManaged({
        kind: 'llm',
        engineKind: 'bmoe',
        binary: bmoe.binary,
        prefixArgs: bmoe.prefix,
        args: launchArgs,
        env: bmoe.env,
        port,
        key,
        modelId: model.id,
        modelName: model.displayName,
      });
      proc.bmoeCoreKey = bmoeCoreKey;
      proc.logs.push(startMsg);
      this.llm = proc;
      try {
        await this.waitReady(
          proc,
          async () => {
            try {
              const r = await httpRequest({ port, method: 'GET', path: '/health', signal, timeoutMs: 3000 });
              return r.status === 200;
            } catch {
              return false;
            }
          },
          cfg.llm_load_timeout_sec * 1000,
          signal,
          'BigMoeOnEdge'
        );
        return { port, preset: probeArgs.preset, reused: false };
      } catch (err) {
        await this.stopProc(proc);
        if (this.llm === proc) this.llm = null;

        // MTP/드래프트 부팅 실패 시 투기적 디코딩 옵션을 해제하고 메인 모델 단독으로 1회 폴백 재시도
        if ((mtpRequested || preset.speculative_mode !== 'none') && !signal.aborted) {
          const hadExternalSpec = Boolean(specMtpModelPath || draftModelPath);
          const fallbackNote = hadExternalSpec
            ? 'BigMoeOnEdge 외부 MTP/드래프트 모델 불일치 또는 메모리 오류로 메인 모델 단독 실행으로 폴백했습니다.'
            : 'BigMoeOnEdge MTP/투기적 디코딩 부팅 실패로 메인 모델 단독 실행으로 폴백했습니다.';
          this.log(
            `BigMoeOnEdge 투기적 디코딩 실행 실패 감지 → 메인 모델 단독 실행으로 1회 재시도: ${err instanceof Error ? err.message : String(err)}`
          );
          const standalonePreset: LlmPreset = {
            ...preset,
            speculative_mode: 'none',
            specMtpEnabled: false,
            specMtpModelPath: '',
            draft_model_id: '',
          };
          const fallbackProbeArgs = buildBmoeArgs({
            modelPath: model.absolutePath,
            specMtpEnabled: false,
            cudaAvailable: bmoeCudaAvailable,
            host: '127.0.0.1',
            port: 0,
            dataDir,
            modelsDir,
            preset: standalonePreset,
            probe,
            hostTotalRamMb,
            modelSizeBytes: model.sizeBytes,
            gpuVramTotalMb,
          });
          const fallbackKey = createHash('sha1').update(`bmoe:${JSON.stringify(fallbackProbeArgs.args)}`).digest('hex');
          const fallbackCoreKey = computeBmoeCoreRuntimeKey(fallbackProbeArgs.args);
          const fallbackPort = await findFreePort();
          const fallbackArgs = replaceArgFlagValue(fallbackProbeArgs.args, '--port', String(fallbackPort));
          const fallbackStartMsg = `[rona] ${activeBackend} 단독 폴백 시작 (port=${fallbackPort}, model=${model.displayName})`;
          this.log(`bmoe-server 단독 폴백 실행 인자: ${fallbackArgs.join(' ')}`);
          this.pushLlmLog(fallbackStartMsg);
          const fallbackProc = this.spawnManaged({
            kind: 'llm',
            engineKind: 'bmoe',
            binary: bmoe.binary,
            prefixArgs: bmoe.prefix,
            args: fallbackArgs,
            env: bmoe.env,
            port: fallbackPort,
            key: fallbackKey,
            modelId: model.id,
            modelName: model.displayName,
          });
          fallbackProc.bmoeCoreKey = fallbackCoreKey;
          fallbackProc.logs.push(fallbackStartMsg);
          this.llm = fallbackProc;
          try {
            await this.waitReady(
              fallbackProc,
              async () => {
                try {
                  const r = await httpRequest({ port: fallbackPort, method: 'GET', path: '/health', signal, timeoutMs: 3000 });
                  return r.status === 200;
                } catch {
                  return false;
                }
              },
              cfg.llm_load_timeout_sec * 1000,
              signal,
              'BigMoeOnEdge'
            );
            const fallbackWarnings = [...extraResolutionWarnings, ...fallbackProbeArgs.warnings, fallbackNote];
            if (rt.backend === 'cuda' && !rt.bmoeCudaPackReady) {
              fallbackWarnings.push(
                'BigMoeOnEdge CUDA 팩(ggml-cuda.dll)이 감지되지 않았습니다. [BigMoeOnEdge CUDA 설치]를 실행하면 CUDA 가속을 사용할 수 있습니다.'
              );
            }
            this.lastLlmWarnings = fallbackWarnings;
            return { port: fallbackPort, preset: fallbackProbeArgs.preset, reused: false };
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
      probe?.ok && probe.flags.has('--slot-save-path') && !isSwaOrHybridLlamaModel(model)
    );
    const slotSaveDir = slotSnapshotEnabled ? path.join(cfg.runtime_dir, 'slot-cache') : undefined;
    if (slotSaveDir) {
      await fsp.mkdir(slotSaveDir, { recursive: true });
    }

    const probeArgs = buildLlamaArgs({
      modelPath: model.absolutePath,
      draftModelPath,
      specMtpEnabled: mtpRequested,
      specMtpModelPath,
      specMtpDraftMax,
      modelHasMtpHead,
      slotSaveDir,
      host: '127.0.0.1',
      port: 0,
      preset,
      probe,
      isMoeModel: decision.isMoe,
      modelSizeBytes: model.sizeBytes,
      gpuVramTotalMb,
      gpuVramFreeMb,
    });
    const key = createHash('sha1').update(`llama:${JSON.stringify(probeArgs.args)}`).digest('hex');
    const activeBackend = rt.backend === 'cuda' ? 'llama.cpp CUDA' : 'llama.cpp';
    this.lastLlmEngineKind = 'llama';
    this.lastLlmActiveBackend = activeBackend;
    this.lastLlmRoutingReason = decision.reason;

    if (this.llm && !this.isZombieLlm(this.llm) && this.llm.key === key && this.llm.engineKind === 'llama') {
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
      this.setState('UNLOADING');
      const old = this.llm;
      this.llm = null;
      if (old.engineKind === 'llama' && !old.exited) {
        await this.trySaveLlamaSlotSnapshot(old);
      }
      await this.stopProc(old);
    }
    if (signal.aborted) throw new DOMException('Aborted', 'AbortError');
    await this.reclaimIdleAuxiliaryForModelLoad(`LLM(${model.displayName})`);
    if (signal.aborted) throw new DOMException('Aborted', 'AbortError');
    this.setState('LLM_LOADING');
    const port = await findFreePort();
    const launchArgs = replaceArgFlagValue(probeArgs.args, '--port', String(port));
    const startMsg = `[rona] ${activeBackend} 시작 (port=${port}, model=${model.displayName}, ${decision.reason})`;
    this.log(`llama-server 실행 인자: ${launchArgs.join(' ')}`);
    this.pushLlmLog(startMsg);
    const proc = this.spawnManaged({
      kind: 'llm',
      engineKind: 'llama',
      binary,
      prefixArgs: prefix,
      args: launchArgs,
      env,
      port,
      key,
      modelId: model.id,
      modelName: model.displayName,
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
            const r = await httpRequest({ port, method: 'GET', path: '/health', signal, timeoutMs: 3000 });
            return r.status === 200;
          } catch {
            return false;
          }
        },
        cfg.llm_load_timeout_sec * 1000,
        signal,
        'LLM'
      );
      await this.tryRestoreLlamaSlotSnapshot(proc, signal);
      return { port, preset: probeArgs.preset, reused: false };
    } catch (err) {
      await this.stopProc(proc);
      if (this.llm === proc) this.llm = null;

      // MTP 부팅 실패 시 MTP(및 외부 MTP 모델)를 해제하고 메인 모델 단독으로 1회 폴백 재시도
      if (mtpRequested && !signal.aborted) {
        const hadExternalMtp = Boolean(specMtpModelPath);
        const fallbackNote = hadExternalMtp
          ? '외부 MTP 어시스턴트 모델 불일치 또는 메모리 오류로 메인 모델 단독 실행으로 폴백했습니다.'
          : 'MTP 추측 디코딩 부팅 실패로 메인 모델 단독 실행으로 폴백했습니다.';
        this.log(`MTP 실행 실패 감지 → 메인 모델 단독 실행으로 1회 재시도: ${err instanceof Error ? err.message : String(err)}`);
        const standalonePreset: LlmPreset = {
          ...preset,
          speculative_mode: 'none',
          specMtpEnabled: false,
          specMtpModelPath: '',
          draft_model_id: '',
        };
        const fallbackProbeArgs = buildLlamaArgs({
          modelPath: model.absolutePath,
          specMtpEnabled: false,
          slotSaveDir,
          host: '127.0.0.1',
          port: 0,
          preset: standalonePreset,
          probe,
          isMoeModel: decision.isMoe,
          modelSizeBytes: model.sizeBytes,
          gpuVramTotalMb,
          gpuVramFreeMb,
        });
        const fallbackKey = createHash('sha1').update(`llama:${JSON.stringify(fallbackProbeArgs.args)}`).digest('hex');
        const fallbackPort = await findFreePort();
        const fallbackArgs = replaceArgFlagValue(fallbackProbeArgs.args, '--port', String(fallbackPort));
        this.log(`llama-server 단독 폴백 실행 인자: ${fallbackArgs.join(' ')}`);
        const fallbackProc = this.spawnManaged({
          kind: 'llm',
          engineKind: 'llama',
          binary,
          prefixArgs: prefix,
          args: fallbackArgs,
          env,
          port: fallbackPort,
          key: fallbackKey,
          modelId: model.id,
          modelName: model.displayName,
        });
        fallbackProc.slotSaveDir = slotSaveDir ?? null;
        fallbackProc.slotSnapshotEnabled = slotSnapshotEnabled;
        this.llm = fallbackProc;
        try {
          await this.waitReady(
            fallbackProc,
            async () => {
              try {
                const r = await httpRequest({ port: fallbackPort, method: 'GET', path: '/health', signal, timeoutMs: 3000 });
                return r.status === 200;
              } catch {
                return false;
              }
            },
            cfg.llm_load_timeout_sec * 1000,
            signal,
            'LLM'
          );
          await this.tryRestoreLlamaSlotSnapshot(fallbackProc, signal);
          this.lastLlmWarnings = [...extraResolutionWarnings, ...fallbackProbeArgs.warnings, fallbackNote];
          return { port: fallbackPort, preset: fallbackProbeArgs.preset, reused: false };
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
  async preloadLlm(modelRef?: string | null): Promise<LlmPreloadResult> {
    let model: ModelEntry;
    try {
      model = this.resolveLlmModel(modelRef);
    } catch {
      return { ok: false, skipped: 'no_model', state: this.state };
    }

    if (this.preloadInFlight && this.preloadInFlight.modelId === model.id) {
      return this.preloadInFlight.promise;
    }

    if (
      (this.current !== null && !this.current.isPreload) ||
      this.state === 'SD_LOADING' ||
      this.state === 'SD_GENERATING' ||
      this.state === 'VIDEO_LOADING' ||
      this.state === 'VIDEO_GENERATING' ||
      this.hasQueuedOrRunningSdWork() ||
      this.hasActiveVideoWork()
    ) {
      return { ok: false, skipped: 'busy', state: this.state };
    }

    if (this.preloadInFlight) {
      if (!this.preloadInFlight.ac.signal.aborted) {
        this.preloadInFlight.ac.abort();
      }
      this.preloadInFlight = null;
    }

    const ac = new AbortController();
    let entry!: { modelId: string; ac: AbortController; promise: Promise<LlmPreloadResult> };
    const promise = (async (): Promise<LlmPreloadResult> => {
      const release = await this.acquire();
      try {
        if (
          ac.signal.aborted ||
          this.hasQueuedOrRunningSdWork() ||
          this.hasActiveVideoWork()
        ) {
          return { ok: false, skipped: ac.signal.aborted ? 'aborted' : 'busy', state: this.state };
        }
        this.current = { kind: 'llm', isPreload: true, abort: () => ac.abort() };
        this.clearIdleTimer();
        if (this.sd) {
          this.clearSdTimer();
          this.setState('UNLOADING');
          const sdProc = this.sd;
          this.sd = null;
          await Promise.all([
            this.stopProc(sdProc),
            this.releaseGpuAudioForVram('LLM 프리로드'),
          ]);
        } else {
          await this.releaseGpuAudioForVram('LLM 프리로드');
        }
        if (ac.signal.aborted) {
          return { ok: false, skipped: 'aborted', state: this.state };
        }
        const preset = this.llmPresetFor(model);
        const { reused } = await this.ensureLlm(model, preset, ac.signal);
        const engineKind = this.llm?.engineKind ?? this.lastLlmEngineKind;
        return { ok: true, alreadyReady: reused, modelId: model.id, engineKind };
      } catch (err) {
        if (ac.signal.aborted || (err instanceof DOMException && err.name === 'AbortError')) {
          return { ok: false, skipped: 'aborted', state: this.state };
        }
        this.log(`[preload] LLM 프리로드 실패(무시): ${err instanceof Error ? err.message : String(err)}`);
        return { ok: false, skipped: 'error', state: this.state };
      } finally {
        if (this.current?.isPreload) {
          this.current = null;
        }
        if (this.preloadInFlight === entry) {
          this.preloadInFlight = null;
        }
        if (this.llm && !this.llm.exited) {
          this.setState('LLM_READY');
          this.scheduleIdle();
        } else {
          this.llm = null;
          this.lastLlmWarnings = [];
          if (!this.hasQueuedOrRunningSdWork() && !this.hasActiveVideoWork()) {
            this.setState('IDLE');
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
  async withLlm<T>(
    opts: { modelRef?: string | null; signal?: AbortSignal },
    fn: (ctx: {
      port: number;
      preset: LlmPreset;
      model: ModelEntry;
      signal: AbortSignal;
      warnings: string[];
      engineKind: ActiveLlmEngineKind;
    }) => Promise<T>
  ): Promise<T> {
    if (this.hasActiveVideoWork()) {
      throw new HttpError(409, '영상 생성이 진행 중입니다. 완료되거나 중단한 뒤 다시 시도해 주세요.', 'ENGINE_BUSY');
    }
    const model = this.resolveLlmModel(opts.modelRef);
    const ac = new AbortController();
    const onExternalAbort = () => ac.abort();
    if (opts.signal?.aborted) ac.abort();
    else opts.signal?.addEventListener('abort', onExternalAbort, { once: true });
    this.activeRequests += 1;
    const release = await this.acquire();
    try {
      if (ac.signal.aborted) throw new DOMException('Aborted', 'AbortError');
      this.current = { kind: 'llm', abort: () => ac.abort() };
      this.clearIdleTimer();
      if (this.sd) {
        this.clearSdTimer();
        this.setState('UNLOADING');
        const sdProc = this.sd;
        this.sd = null;
        await Promise.all([
          this.stopProc(sdProc),
          this.releaseGpuAudioForVram('LLM'),
        ]);
      } else {
        await this.releaseGpuAudioForVram('LLM');
      }
      const preset = this.llmPresetFor(model);
      const { port, preset: effective } = await this.ensureLlm(model, preset, ac.signal);
      if (this.llm) this.llm.hasInferenceActivity = true;
      const engineKind = this.llm?.engineKind ?? this.lastLlmEngineKind;
      this.setState('LLM_GENERATING');
      return await fn({
        port,
        preset: effective,
        model,
        signal: ac.signal,
        warnings: this.lastLlmWarnings,
        engineKind,
      });
    } finally {
      this.current = null;
      this.activeRequests -= 1;
      opts.signal?.removeEventListener('abort', onExternalAbort);
      if (this.llm && !this.llm.exited) {
        this.setState('LLM_READY');
        this.scheduleIdle();
      } else {
        this.llm = null;
        this.lastLlmWarnings = [];
        this.setState('IDLE');
      }
      release();
    }
  }

  // ───────────── 이미지(SD) ─────────────

  private clearSdTimer() {
    if (this.sdTimer) clearTimeout(this.sdTimer);
    this.sdTimer = null;
    this.sdResidentUntil = 0;
  }

  private sdPresetFor(model: ModelEntry, override?: Partial<SdPreset>): SdPreset {
    const store = this.deps.getPresets();
    const base = store.sd[model.id] ?? store.sd_default ?? defaultSdPreset();
    return override ? sanitizeSdPreset({ ...base, ...override }, base) : base;
  }

  createSdJob(req: SdGenerateRequest): SdJob {
    if (this.hasActiveVideoWork()) {
      throw new HttpError(409, '영상 생성이 진행 중입니다. 완료되거나 중단한 뒤 다시 시도해 주세요.', 'ENGINE_BUSY');
    }
    if (!req || typeof req.prompt !== 'string' || !req.prompt.trim()) {
      throw new HttpError(400, '프롬프트가 비어 있습니다.');
    }
    const catalog = this.deps.getCatalog();
    const need = (ref: string | undefined, cats: Array<ModelEntry['category']>, label: string, required = false): ModelEntry | null => {
      if (!ref || !String(ref).trim()) {
        if (required) throw new HttpError(400, `${label}을(를) 선택해 주세요.`);
        return null;
      }
      const hit = resolveModelRef(catalog, ref, cats);
      if (!hit) throw new HttpError(404, `${label}을(를) 찾을 수 없습니다: ${ref}`);
      return hit;
    };
    const model = need(req.model, ['checkpoints', 'diffusion_models'], '이미지 모델', true) as ModelEntry;
    const vae = need(req.vae, ['vae'], 'VAE');
    const clipL = need(req.clip_l, ['text_encoders'], 'CLIP-L');
    const clipG = need(req.clip_g, ['text_encoders'], 'CLIP-G');
    const t5xxl = need(req.t5xxl, ['text_encoders'], 'T5-XXL');
    const llmEncoder = need(req.llm_encoder, ['text_encoders', 'llm'], 'LLM 인코더');
    const tokenizer = need(req.tokenizer, ['text_encoders'], 'Tokenizer');
    const loras: JobRecord['loras'] = [];
    const initialWarnings: string[] = [];
    const explicitLoraIds = new Set<string>();
    const activeLoraIds = new Set<string>();
    for (const l of req.loras || []) {
      const candidates = [l.id, l.path, l.name]
        .map((v) => (typeof v === 'string' ? v.trim() : ''))
        .filter(Boolean);
      let entry: ModelEntry | null = null;
      for (const ref of candidates) {
        const hit = resolveModelRef(catalog, ref, ['loras']);
        if (hit) {
          entry = hit;
          break;
        }
      }
      if (entry) explicitLoraIds.add(entry.id);
      if (l.enabled === false) continue;
      const weight = typeof l.weight === 'number' && Number.isFinite(l.weight) ? l.weight : 1;
      if (weight === 0) {
        const zeroLabel = l.name || l.path || l.id || '(이름 없음)';
        this.log(`LoRA 가중치가 0이어서 적용을 건너뜁니다: ${zeroLabel}`);
        continue;
      }
      if (!entry) {
        const label = l.name || l.path || l.id || '(식별자 없음)';
        const msg = `활성 LoRA를 찾을 수 없어 적용하지 못했습니다: ${label}`;
        this.log(`경고: ${msg}`);
        initialWarnings.push(msg);
        continue;
      }
      if (!existsSync(entry.absolutePath)) {
        const msg = `활성 LoRA 파일이 디스크에 없어 적용하지 못했습니다: ${entry.relativePath}`;
        this.log(`경고: ${msg}`);
        initialWarnings.push(msg);
        continue;
      }
      if (!activeLoraIds.has(entry.id)) {
        activeLoraIds.add(entry.id);
        loras.push({ entry, weight });
      }
    }

    // 프롬프트 내 인라인 <lora:이름:가중치> 태그 자동 추출 → 카탈로그 매칭 후 구조화 LoRA로 병합
    const inlineExtracted = extractInlinePromptLoraTags(req.prompt);
    const cleanedReqPrompt = inlineExtracted.cleanedPrompt || req.prompt.trim();
    if (inlineExtracted.tags.length > 0) {
      for (const tag of inlineExtracted.tags) {
        const tagNorm = stripFileExt(tag.name).toLowerCase();
        const hit =
          resolveModelRef(catalog, tag.name, ['loras']) ??
          catalog.models.find(
            (m) =>
              m.category === 'loras' &&
              (m.filename.toLowerCase() === tag.name.toLowerCase() ||
                m.displayName.toLowerCase() === tagNorm ||
                stripFileExt(m.filename).toLowerCase() === tagNorm)
          ) ??
          null;
        if (!hit) {
          this.log(`경고: 프롬프트 인라인 LoRA를 카탈로그에서 찾을 수 없어 건너뜁니다: ${tag.name}`);
          continue;
        }
        if (explicitLoraIds.has(hit.id) || activeLoraIds.has(hit.id)) {
          continue;
        }
        if (!existsSync(hit.absolutePath)) {
          this.log(`경고: 프롬프트 인라인 LoRA 파일이 디스크에 없어 건너뜁니다: ${hit.relativePath}`);
          continue;
        }
        activeLoraIds.add(hit.id);
        loras.push({ entry: hit, weight: tag.weight });
      }
    }
    const normalizedReq: SdGenerateRequest = {
      ...req,
      prompt: cleanedReqPrompt,
    };

    const effectiveSdPreset = this.sdPresetFor(model, req.sd);
    const sdcppExtInit =
      (req.sdcpp_ext && typeof req.sdcpp_ext === 'object' ? req.sdcpp_ext : null) ||
      (req.sdcppExt && typeof req.sdcppExt === 'object' ? req.sdcppExt : null);
    const sdcppLoadInit =
      sdcppExtInit && typeof sdcppExtInit.load === 'object' && sdcppExtInit.load !== null
        ? (sdcppExtInit.load as Record<string, unknown>)
        : null;
    const rawExplicitTae = typeof req.tae === 'string' ? req.tae.trim() : '';
    const taeDisabled = /^(none|off|disabled)$/i.test(rawExplicitTae);
    let tae: ModelEntry | null = null;
    if (!taeDisabled) {
      if (rawExplicitTae) {
        tae = need(rawExplicitTae, ['vae'], 'TAE');
      } else {
        const extTaeRef = typeof sdcppLoadInit?.taePath === 'string' ? sdcppLoadInit.taePath.trim() : '';
        const presetTaeRef = typeof effectiveSdPreset.tae === 'string' ? effectiveSdPreset.tae.trim() : '';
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
    const taeDecodeMode: SdTaeDecodeMode = normalizePcTaeDecodeMode(
      req.tae_decode_mode ??
        sdcppLoadInit?.taeDecodeMode ??
        sdcppLoadInit?.tae_decode_mode ??
        effectiveSdPreset.tae_decode_mode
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
      enabled: ontologyAdviceEnabled,
    });
    for (const w of ontologyEval.warnings) {
      if (!initialWarnings.includes(w)) {
        this.log(`온톨로지 안내: ${w}`);
        initialWarnings.push(w);
      }
    }

    const clampInt = (v: unknown, d: number, lo: number, hi: number) => {
      const n = Number(v);
      return Number.isFinite(n) ? Math.min(hi, Math.max(lo, Math.round(n))) : d;
    };
    const seed = resolveUniqueSdSeed(req.seed, this.lastRandomSeed);
    if (!(Number.isFinite(Number(req.seed)) && Number(req.seed) >= 0)) {
      this.lastRandomSeed = seed;
    }
    const id = `sd-${Date.now().toString(36)}-${randomBytes(3).toString('hex')}`;
    const job: SdJob = {
      id,
      status: 'queued',
      stage: 'queued',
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
      loras: [],
    };
    const rec: JobRecord = {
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
      previewStep: -1,
    };
    this.jobs.set(id, rec);
    this.pruneJobs();
    this.abortPreloadIfActive();
    void this.processSdJob(rec);
    return job;
  }

  private pruneJobs() {
    if (this.jobs.size <= 120) return;
    for (const [id, rec] of this.jobs) {
      if (this.jobs.size <= 100) break;
      if (rec.job.status === 'done' || rec.job.status === 'error' || rec.job.status === 'cancelled') this.jobs.delete(id);
    }
  }

  getJob(id: string): JobRecord | null {
    return this.jobs.get(id) ?? null;
  }

  private syncJobTimers(rec: JobRecord, now = Date.now()): void {
    const running = rec.job.status === 'running';
    if (rec.job.startedAt) {
      rec.job.elapsedMs = running ? now - rec.job.startedAt : (rec.job.finishedAt || now) - rec.job.startedAt;
    }
    rec.job.stageStartedAt = rec.stageStartedAt;
    rec.job.stageElapsedMs =
      rec.stageStartedAt && running ? Math.max(0, now - rec.stageStartedAt) : rec.job.stageElapsedMs || 0;
    rec.job.stageTeMs =
      rec.stageTeMs + (running && rec.teStartedAt ? Math.max(0, now - rec.teStartedAt) : 0);
    rec.job.stageDitMs =
      rec.stageDitMs + (running && rec.ditStartedAt ? Math.max(0, now - rec.ditStartedAt) : 0);
    rec.job.stageHiresMs =
      (rec.stageHiresMs || 0) + (running && rec.hiresStartedAt ? Math.max(0, now - rec.hiresStartedAt) : 0);
    rec.job.stageVaeMs =
      rec.stageVaeMs + (running && rec.vaeStartedAt ? Math.max(0, now - rec.vaeStartedAt) : 0);
    rec.job.previewDataUrl = rec.previewDataUrl;
    rec.job.previewStep = rec.previewStep;
  }

  private closeOpenPhaseTimers(rec: JobRecord, now = Date.now()): void {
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

  private enterJobPhase(
    rec: JobRecord,
    phase: 'conditioning' | 'sampling' | 'hires_fix' | 'vae_decode',
    now = Date.now()
  ): void {
    if (phase === 'conditioning') {
      if (!rec.teStartedAt) {
        this.closeOpenPhaseTimers(rec, now);
        rec.teStartedAt = now;
        rec.stageStartedAt = now;
        rec.job.subStage = 'conditioning';
      }
      return;
    }
    if (phase === 'sampling') {
      if (!rec.ditStartedAt) {
        this.closeOpenPhaseTimers(rec, now);
        rec.ditStartedAt = now;
        rec.stageStartedAt = now;
        rec.job.subStage = 'sampling';
      }
      return;
    }
    if (phase === 'hires_fix') {
      if (!rec.hiresStartedAt) {
        this.closeOpenPhaseTimers(rec, now);
        rec.hiresStartedAt = now;
        rec.stageStartedAt = now;
        rec.job.stage = 'hires_fix';
        rec.job.stageLabel = SD_STAGE_LABELS.hires_fix;
        rec.job.subStage = 'hires_fix';
      }
      return;
    }
    if (phase === 'vae_decode') {
      if (!rec.vaeStartedAt) {
        this.closeOpenPhaseTimers(rec, now);
        rec.vaeStartedAt = now;
        rec.stageStartedAt = now;
        rec.job.subStage = 'vae_decode';
      }
    }
  }

  private updateSdStepProgress(rec: JobRecord, step: number, total: number, now = Date.now()): void {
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
      this.enterJobPhase(rec, 'hires_fix', now);
      rec.hiresPassPeakStep = Math.max(rec.hiresPassPeakStep || 0, step);
      rec.job.step = Math.min(rec.hiresPassPeakStep, total);
      rec.job.totalSteps = total;
      const hiresPct = Math.min(90, 45 + Math.round((rec.job.step / total) * 45));
      rec.job.percent = Math.max(rec.job.percent, hiresPct);
      rec.job.phase = `Hires.fix (${rec.job.step}/${total})`;
      return;
    }
    this.enterJobPhase(rec, 'sampling', now);
    rec.pass1PeakStep = Math.max(rec.pass1PeakStep || 0, step);
    rec.job.step = Math.max(rec.job.step, step);
    rec.job.totalSteps = total;
    const pct = rec.hiresEnabled
      ? Math.min(45, 10 + Math.round((rec.job.step / total) * 35))
      : Math.min(93, 25 + Math.round((rec.job.step / total) * 68));
    rec.job.percent = Math.max(rec.job.percent, pct);
    rec.job.phase = `샘플링 중 (${rec.job.step}/${total})`;
  }

  getJobSnapshot(id: string, opts?: { lastPreviewStep?: number }): SdJob | null {
    const rec = this.jobs.get(id);
    if (!rec) return null;
    this.syncJobTimers(rec);
    const out: SdJob = { ...rec.job };
    if (
      typeof opts?.lastPreviewStep === 'number' &&
      opts.lastPreviewStep >= 0 &&
      out.previewStep === opts.lastPreviewStep
    ) {
      out.previewDataUrl = null;
    }
    return out;
  }

  private setStage(rec: JobRecord, stage: SdJobStage, percent?: number) {
    const now = Date.now();
    if (rec.job.stage !== stage) {
      if (stage === 'conditioning' || stage === 'sampling' || stage === 'hires_fix' || stage === 'vae_decode') {
        this.enterJobPhase(rec, stage, now);
      } else {
        if (stage === 'cleanup' || stage === 'done' || stage === 'error' || stage === 'cancelled') {
          this.closeOpenPhaseTimers(rec, now);
        }
        rec.stageStartedAt = now;
        rec.job.stage = stage;
        rec.job.stageLabel = SD_STAGE_LABELS[stage];
      }
    }
    rec.job.phase = SD_STAGE_LABELS[stage];
    if (percent !== undefined) rec.job.percent = percent;
    this.syncJobTimers(rec, now);
    this.emit('job', { ...rec.job });
  }

  async cancelSdJob(id: string): Promise<SdJob | null> {
    const rec = this.jobs.get(id);
    if (!rec) return null;
    const st = rec.job.status;
    if (st === 'done' || st === 'error' || st === 'cancelled') return rec.job;
    rec.cancelled = true;
    if (rec.upstreamJobId && rec.upstreamPort > 0) {
      void httpRequest({
        port: rec.upstreamPort,
        method: 'POST',
        path: `/sdcpp/v1/jobs/${encodeURIComponent(rec.upstreamJobId)}/cancel`,
        body: {},
        timeoutMs: 3000,
      }).catch(() => undefined);
    }
    rec.ac.abort();
    if (st === 'queued') {
      rec.job.status = 'cancelled';
      rec.job.finishedAt = Date.now();
      this.setStage(rec, 'cancelled', 0);
    }
    return rec.job;
  }

  private async prepareLoraMount(rec: JobRecord, workDir: string, probe: HelpProbe | null): Promise<PreparedLoraMount> {
    const warnings: string[] = [];
    const normKey = (p: string) => {
      const n = normalizeFsPath(p);
      return process.platform === 'win32' ? n.toLowerCase() : n;
    };

    const validRequested: Array<{ entry: ModelEntry; weight: number }> = [];
    if (rec.loras.length > 0) {
      const existence = await Promise.all(rec.loras.map((item) => fileExistsAsync(item.entry.absolutePath)));
      for (let i = 0; i < rec.loras.length; i += 1) {
        const item = rec.loras[i];
        if (!existence[i]) {
          const msg = `활성 LoRA 파일이 디스크에 없어 적용하지 못했습니다: ${item.entry.relativePath}`;
          this.log(`경고: ${msg}`);
          warnings.push(msg);
          continue;
        }
        validRequested.push(item);
      }
    }

    const catalog = this.deps.getCatalog();

    // PS-16: 요청 LoRA 목록이 비어 있으면 카탈로그 전체 existsSync/stat/스테이징 디스크 스캔을 즉시 생략합니다.
    // 단일 루트 및 표준 다중 loras 폴더는 메모리상 카탈로그 메타데이터만으로 루트를 확정해 0 <-> 1+ LoRA 토글 시 sd-server PID 재사용을 유지합니다.
    if (validRequested.length === 0) {
      const uniqueRoots: string[] = [];
      const seenRoots = new Set<string>();
      for (const m of catalog.models) {
        if (m.category !== 'loras' || !m.absolutePath) continue;
        const root = normalizeFsPath(m.rootPath || path.dirname(m.absolutePath));
        const rk = normKey(root);
        if (!seenRoots.has(rk)) {
          seenRoots.add(rk);
          uniqueRoots.push(root);
        }
      }
      if (uniqueRoots.length === 1) {
        return { loraDir: uniqueRoots[0], modelDirs: [], stagedDir: null, items: [], warnings };
      }
      if (uniqueRoots.length > 1) {
        const canUseMultiModelDir =
          (!probe || !probe.ok || probe.flags.has('--model-dir')) &&
          uniqueRoots.every((r) => {
            const base = path.basename(r).toLowerCase();
            const parent = normalizeFsPath(path.dirname(r));
            return (base === 'loras' || base === 'lora') && parent !== '' && normKey(parent) !== normKey(r);
          });
        if (canUseMultiModelDir) {
          const modelDirs: string[] = [];
          const seenParents = new Set<string>();
          for (const r of uniqueRoots) {
            const parent = normalizeFsPath(path.dirname(r));
            const pk = normKey(parent);
            if (!seenParents.has(pk)) {
              seenParents.add(pk);
              modelDirs.push(parent);
            }
          }
          return { loraDir: null, modelDirs, stagedDir: null, items: [], warnings };
        }
        if (this.sd && !this.sd.exited && this.sd.stagedLoraDir) {
          return {
            loraDir: this.sd.stagedLoraDir,
            modelDirs: [],
            stagedDir: this.sd.stagedLoraDir,
            items: [],
            warnings,
          };
        }
      }
      return { loraDir: null, modelDirs: [], stagedDir: null, items: [], warnings };
    }

    // 카탈로그의 전체 LoRA 메타데이터를 수집해 단일/다중 루트 모드를 먼저 판별하고,
    // 커스텀 다중 폴더 스테이징이 필요할 때만 비동기 stat + 하드링크 우선 캐시로 스테이징합니다.
    const candidateEntries: ModelEntry[] = [];
    const seenAbs = new Set<string>();
    for (const m of catalog.models) {
      if (m.category !== 'loras' || !m.absolutePath) continue;
      const k = normKey(m.absolutePath);
      if (seenAbs.has(k)) continue;
      seenAbs.add(k);
      candidateEntries.push(m);
    }
    for (const { entry } of validRequested) {
      const k = normKey(entry.absolutePath);
      if (seenAbs.has(k)) continue;
      seenAbs.add(k);
      candidateEntries.push(entry);
    }
    if (candidateEntries.length === 0) {
      return { loraDir: null, modelDirs: [], stagedDir: null, items: [], warnings };
    }

    const uniqueRoots: string[] = [];
    const seenRoots = new Set<string>();
    for (const entry of candidateEntries) {
      const root = normalizeFsPath(entry.rootPath || path.dirname(entry.absolutePath));
      const key = normKey(root);
      if (!seenRoots.has(key)) {
        seenRoots.add(key);
        uniqueRoots.push(root);
      }
    }

    // 1) 모든 카탈로그 LoRA가 한 루트 폴더 아래(하위 폴더 포함)에 있으면 링크·복사 없이 --lora-model-dir 직접 지정
    if (uniqueRoots.length === 1) {
      const loraDir = uniqueRoots[0];
      const items: PreparedLoraItem[] = validRequested.map(({ entry, weight }) => {
        const rel = normalizeSlashPath(path.relative(loraDir, normalizeFsPath(entry.absolutePath)));
        return { entry, weight, sdPath: rel, relativePath: rel };
      });
      return { loraDir, modelDirs: [], stagedDir: null, items, warnings };
    }

    // 2) 서로 다른 루트가 모두 표준 loras/lora 하위 폴더이고 --model-dir 을 지원하면 반복 --model-dir 사용(무복사)
    const canUseMultiModelDir =
      (!probe || !probe.ok || probe.flags.has('--model-dir')) &&
      uniqueRoots.every((r) => {
        const base = path.basename(r).toLowerCase();
        const parent = normalizeFsPath(path.dirname(r));
        return (base === 'loras' || base === 'lora') && parent !== '' && normKey(parent) !== normKey(r);
      });
    if (canUseMultiModelDir) {
      const modelDirs: string[] = [];
      const seenParents = new Set<string>();
      for (const r of uniqueRoots) {
        const parent = normalizeFsPath(path.dirname(r));
        const pk = normKey(parent);
        if (!seenParents.has(pk)) {
          seenParents.add(pk);
          modelDirs.push(parent);
        }
      }
      const primaryParentKey = normKey(modelDirs[0]);
      const items: PreparedLoraItem[] = validRequested.map(({ entry, weight }) => {
        const root = normalizeFsPath(entry.rootPath || path.dirname(entry.absolutePath));
        const rel = normalizeSlashPath(path.relative(root, normalizeFsPath(entry.absolutePath)));
        const isPrimary =
          normKey(path.dirname(root)) === primaryParentKey && path.basename(root).toLowerCase() === 'loras';
        const sdPath = isPrimary ? rel : `${computeSdServerRootId(root)}/${rel}`;
        return { entry, weight, sdPath, relativePath: rel };
      });
      return { loraDir: null, modelDirs, stagedDir: null, items, warnings };
    }

    // 3) 그 외 다중 폴더: 비동기 stat으로 유효 파일 확인 후 정렬된 (경로, 크기, mtime) SHA-1 해시로 스테이징 폴더 고정 재사용
    const statResults = await Promise.all(
      candidateEntries.map(async (entry) => {
        try {
          const st = await fsp.stat(entry.absolutePath);
          return st.isFile() ? { entry, st } : null;
        } catch {
          return null;
        }
      })
    );
    const sortedMount = statResults
      .filter((x): x is { entry: ModelEntry; st: Stats } => x !== null)
      .sort((a, b) => normKey(a.entry.absolutePath).localeCompare(normKey(b.entry.absolutePath)));
    if (sortedMount.length === 0) {
      return { loraDir: null, modelDirs: [], stagedDir: null, items: [], warnings };
    }
    const sigItems = sortedMount.map(({ entry, st }) => [
      normKey(entry.absolutePath),
      st.size,
      Math.round(st.mtimeMs),
    ]);
    const setHash = createHash('sha1').update(JSON.stringify(sigItems)).digest('hex');
    const stagedDir = normalizeFsPath(path.join(workDir, 'lora-links', setHash.slice(0, 16)));
    await fsp.mkdir(stagedDir, { recursive: true });
    const stagedNameByAbs = new Map<string, string>();
    const usedNames = new Set<string>();
    const stageTasks: Array<{ entry: ModelEntry; st: Stats; fileName: string; dest: string }> = [];
    for (const { entry, st } of sortedMount) {
      const ext = path.extname(entry.filename);
      const baseStem = path.basename(entry.filename, ext);
      let stem = baseStem;
      let n = 1;
      while (usedNames.has(`${stem}${ext}`.toLowerCase())) {
        n += 1;
        stem = `${baseStem}_${n}`;
      }
      const fileName = `${stem}${ext}`;
      usedNames.add(fileName.toLowerCase());
      stageTasks.push({ entry, st, fileName, dest: path.join(stagedDir, fileName) });
    }
    // sd-server는 루트 밖을 가리키는 심볼릭 링크를 거부하므로 LoRA 스테이징은 하드링크 우선, 교차 볼륨 시 비동기 복사로 폴백합니다.
    const stagedResults = await Promise.all(
      stageTasks.map(async (t) => {
        const ok = await stageFileAsync(t.entry.absolutePath, t.dest, t.st, { allowSymlink: false });
        return { ...t, ok };
      })
    );
    let stagedCount = 0;
    for (const res of stagedResults) {
      if (res.ok) {
        stagedCount += 1;
        stagedNameByAbs.set(normKey(res.entry.absolutePath), res.fileName);
      } else {
        const msg = `LoRA 파일 준비에 실패했습니다: ${res.entry.relativePath}`;
        this.log(`경고: ${msg}`);
        warnings.push(msg);
      }
    }
    const items: PreparedLoraItem[] = [];
    for (const { entry, weight } of validRequested) {
      const fileName = stagedNameByAbs.get(normKey(entry.absolutePath));
      if (fileName) {
        items.push({ entry, weight, sdPath: fileName, relativePath: entry.relativePath });
      }
    }
    return { loraDir: stagedCount > 0 ? stagedDir : null, modelDirs: [], stagedDir, items, warnings };
  }

  private async prepareHiresUpscalersDir(
    catalog: ModelCatalog,
    workDir: string,
    requestedRef?: string
  ): Promise<{
    dir: string | null;
    stagedDir: string | null;
    entries: Array<{ entry: ModelEntry; stem: string; fileName: string }>;
  }> {
    const allCandidates = catalog.models.filter(
      (m) =>
        m.category === 'upscalers' &&
        Boolean(m.absolutePath) &&
        !isNonModelCapabilityUpscalerName(m.filename)
    );
    if (allCandidates.length === 0) {
      return { dir: null, stagedDir: null, entries: [] };
    }
    const normKey = (p: string) => {
      const n = normalizeFsPath(p);
      return process.platform === 'win32' ? n.toLowerCase() : n;
    };
    const cleanRef = (requestedRef || '').trim();
    let selectedCandidates = allCandidates;
    if (cleanRef && !/^(default|none|null|off|disabled|esrgan|model)$/i.test(cleanRef) && !BUILTIN_HIRES_UPSCALERS[cleanRef.toLowerCase()]) {
      const refHit = resolveModelRef(catalog, cleanRef, ['upscalers']);
      const wantLow = cleanRef.toLowerCase();
      const wantStem = stripFileExt(cleanRef).toLowerCase();
      const matched =
        (refHit && !isNonModelCapabilityUpscalerName(refHit.filename)
          ? allCandidates.find((c) => c.id === refHit.id || normKey(c.absolutePath) === normKey(refHit.absolutePath))
          : undefined) ||
        allCandidates.find(
          (c) =>
            c.id === cleanRef ||
            c.filename.toLowerCase() === wantLow ||
            stripFileExt(c.filename).toLowerCase() === wantStem ||
            c.displayName.toLowerCase() === wantStem ||
            c.displayName.toLowerCase() === wantLow ||
            normKey(c.absolutePath) === normKey(cleanRef)
        );
      selectedCandidates = matched ? [matched] : [allCandidates[0]];
    } else if (allCandidates.length > 1) {
      // 특정 모델 미지정 업스케일 요청 시에도 폴더 전체를 마운트하지 않고 유효 모델 1건만 선별해 스테이징합니다.
      const preferred =
        allCandidates.find((c) => {
          const probe = `${c.filename} ${c.displayName}`.toLowerCase();
          return /(anime_6b|[_-]6b\b|fast|small|compact|tiny)/i.test(probe) && !/x2plus/i.test(probe);
        }) || allCandidates[0];
      selectedCandidates = [preferred];
    }
    const statResults = await Promise.all(
      selectedCandidates.map(async (entry) => {
        try {
          const st = await fsp.stat(entry.absolutePath);
          return st.isFile() ? { entry, st } : null;
        } catch {
          return null;
        }
      })
    );
    const valid = statResults.filter((x): x is { entry: ModelEntry; st: Stats } => x !== null);
    if (valid.length === 0) {
      return { dir: null, stagedDir: null, entries: [] };
    }

    // 원본 부모 폴더 전체를 직접 마운트하면 무관한 파일까지 sd-server가 스캔·로딩하므로
    // 요청된 업스케일러 파일만 upscaler-links 하위에 격리 링크 스테이징해 전달합니다.
    const sorted = [...valid].sort((a, b) =>
      normKey(a.entry.absolutePath).localeCompare(normKey(b.entry.absolutePath))
    );
    const sigItems = sorted.map(({ entry, st }) => [
      normKey(entry.absolutePath),
      st.size,
      Math.round(st.mtimeMs),
    ]);
    const setHash = createHash('sha1').update(JSON.stringify(sigItems)).digest('hex');
    const stagedDir = normalizeFsPath(path.join(workDir, 'upscaler-links', setHash.slice(0, 16)));
    await fsp.mkdir(stagedDir, { recursive: true });
    const usedNames = new Set<string>();
    const stageTasks: Array<{ entry: ModelEntry; st: Stats; stem: string; fileName: string; dest: string }> = [];
    for (const { entry, st } of sorted) {
      const ext = path.extname(entry.filename);
      const baseStem = path.basename(entry.filename, ext);
      let stem = baseStem;
      let n = 1;
      while (usedNames.has(`${stem}${ext}`.toLowerCase())) {
        n += 1;
        stem = `${baseStem}_${n}`;
      }
      const fileName = `${stem}${ext}`;
      usedNames.add(fileName.toLowerCase());
      stageTasks.push({ entry, st, stem, fileName, dest: path.join(stagedDir, fileName) });
    }
    const stagedResults = await Promise.all(
      stageTasks.map(async (t) => {
        const ok = await stageFileAsync(t.entry.absolutePath, t.dest, t.st, { allowSymlink: true });
        return { ...t, ok };
      })
    );
    const entries: Array<{ entry: ModelEntry; stem: string; fileName: string }> = [];
    for (const res of stagedResults) {
      if (res.ok) entries.push({ entry: res.entry, stem: res.stem, fileName: res.fileName });
    }
    return { dir: entries.length > 0 ? stagedDir : null, stagedDir: entries.length > 0 ? stagedDir : null, entries };
  }

  private async pruneStagedPoolDirs(workDir: string, maxKeep = 2): Promise<void> {
    const normKey = (p: string) => {
      const n = normalizeFsPath(p);
      return process.platform === 'win32' ? n.toLowerCase() : n;
    };
    const activeSet = new Set<string>();
    if (this.sd?.stagedLoraDir) activeSet.add(normKey(this.sd.stagedLoraDir));
    if (this.sd?.stagedUpscalersDir) activeSet.add(normKey(this.sd.stagedUpscalersDir));

    await Promise.all(
      ['lora-links', 'upscaler-links'].map(async (poolName) => {
        const poolDir = path.join(workDir, poolName);
        try {
          const dirents = await fsp.readdir(poolDir, { withFileTypes: true });
          const dirEnts = dirents.filter((d) => d.isDirectory());
          const subdirs = await Promise.all(
            dirEnts.map(async (d) => {
              const full = normalizeFsPath(path.join(poolDir, d.name));
              let mtimeMs = 0;
              try {
                mtimeMs = (await fsp.stat(full)).mtimeMs;
              } catch {
                mtimeMs = 0;
              }
              return { full, key: normKey(full), mtimeMs };
            })
          );
          subdirs.sort((a, b) => b.mtimeMs - a.mtimeMs);
          const toRemove = subdirs.slice(Math.max(0, maxKeep)).filter((d) => !activeSet.has(d.key));
          await Promise.all(
            toRemove.map((d) => fsp.rm(d.full, { recursive: true, force: true }).catch(() => undefined))
          );
        } catch {
          // ignore missing dir or read error
        }
      })
    );
  }

  private buildServerLoraLookupIndex(serverLoras: ServerLoraEntry[]): ServerLoraLookupIndex {
    const byExactPath = new Map<string, ServerLoraEntry>();
    const byNormPath = new Map<string, ServerLoraEntry>();
    const byNormDisp = new Map<string, ServerLoraEntry[]>();
    const byPathSuffix = new Map<string, ServerLoraEntry[]>();
    const normStr = (v?: string) => (typeof v === 'string' ? normalizeSlashPath(v).toLowerCase() : '');
    const pushMap = (map: Map<string, ServerLoraEntry[]>, key: string, entry: ServerLoraEntry) => {
      if (!key) return;
      const arr = map.get(key);
      if (arr) arr.push(entry);
      else map.set(key, [entry]);
    };
    for (const s of serverLoras) {
      if (typeof s.path === 'string' && s.path) {
        if (!byExactPath.has(s.path)) byExactPath.set(s.path, s);
        const np = normStr(s.path);
        if (np) {
          if (!byNormPath.has(np)) byNormPath.set(np, s);
          pushMap(byPathSuffix, np, s);
          let slashIdx = np.indexOf('/');
          while (slashIdx !== -1 && slashIdx + 1 < np.length) {
            pushMap(byPathSuffix, np.slice(slashIdx + 1), s);
            slashIdx = np.indexOf('/', slashIdx + 1);
          }
        }
      }
      const nd = normStr(s.display_path);
      if (nd) {
        pushMap(byNormDisp, nd, s);
      }
    }
    return { byExactPath, byNormPath, byNormDisp, byPathSuffix };
  }

  private async verifyLorasWithSdServer(
    sdProc: ManagedProc,
    mount: PreparedLoraMount,
    signal: AbortSignal
  ): Promise<{ items: PreparedLoraItem[]; warnings: string[] }> {
    const warnings: string[] = [];
    if (mount.items.length === 0) return { items: [], warnings };
    const mountSig = JSON.stringify({
      loraDir: mount.loraDir || '',
      modelDirs: mount.modelDirs,
      stagedDir: mount.stagedDir || '',
    });
    let serverLoras: ServerLoraEntry[] | null = null;
    let index: ServerLoraLookupIndex | null = null;
    if (
      !sdProc.exited &&
      sdProc.cachedServerLorasSig === mountSig &&
      Array.isArray(sdProc.cachedServerLoras)
    ) {
      serverLoras = sdProc.cachedServerLoras;
      index = sdProc.cachedServerLorasIndex ?? this.buildServerLoraLookupIndex(serverLoras);
      sdProc.cachedServerLorasIndex = index;
    } else {
      try {
        const res = await httpRequest({ port: sdProc.port, method: 'GET', path: '/sdapi/v1/loras', signal, timeoutMs: 5000 });
        if (res.status >= 200 && res.status < 300) {
          const parsed = JSON.parse(res.text) as unknown;
          if (Array.isArray(parsed)) {
            serverLoras = parsed.filter((x): x is ServerLoraEntry => Boolean(x && typeof x === 'object'));
            index = this.buildServerLoraLookupIndex(serverLoras);
            if (!sdProc.exited) {
              sdProc.cachedServerLorasSig = mountSig;
              sdProc.cachedServerLoras = serverLoras;
              sdProc.cachedServerLorasIndex = index;
            }
          }
        }
      } catch {
        serverLoras = null;
        index = null;
      }
    }
    if (!serverLoras || !index) {
      return { items: mount.items, warnings };
    }
    const verified: PreparedLoraItem[] = [];
    const formatServerLorasSummary = () => {
      if (!serverLoras || serverLoras.length === 0) return '목록 비어 있음(0개)';
      const preview = serverLoras
        .slice(0, 15)
        .map((s) => s.path || s.display_path || s.name || '(알 수 없음)')
        .join(', ');
      return `${serverLoras.length}개 [${preview}${serverLoras.length > 15 ? ', ...' : ''}]`;
    };

    for (const item of mount.items) {
      const targetNorm = normalizeSlashPath(item.sdPath).toLowerCase();
      const absNorm = normalizeSlashPath(item.entry.absolutePath).toLowerCase();
      const relNorm = normalizeSlashPath(item.relativePath).toLowerCase();
      let matched: ServerLoraEntry | undefined;

      if (mount.stagedDir) {
        // stagedDir 모드: 스테이징된 파일명(path/display_path) O(1) 매칭 우선
        matched =
          index.byExactPath.get(item.sdPath) ||
          index.byNormPath.get(targetNorm) ||
          index.byNormDisp.get(targetNorm)?.[0] ||
          index.byNormDisp.get(absNorm)?.[0];
      } else if (mount.modelDirs.length > 0) {
        // 다중 루트 환경: computeSdServerRootId() 해시 추측보다 display_path / 실제 상대 경로 O(1) 매칭 우선 점검
        matched = index.byNormDisp.get(absNorm)?.[0];
        if (!matched) {
          const byDisp = index.byNormDisp.get(relNorm);
          if (byDisp && byDisp.length === 1) matched = byDisp[0];
        }
        if (!matched) {
          const bySuffix = index.byPathSuffix.get(relNorm);
          if (bySuffix && bySuffix.length === 1) matched = bySuffix[0];
        }
        if (!matched) {
          // 동일 상대 경로가 여러 루트에 공존할 때만 해시 경로(item.sdPath)로 식별
          matched = index.byExactPath.get(item.sdPath) || index.byNormPath.get(targetNorm);
        }
      } else {
        // 단일 루트(--lora-model-dir): path 및 display_path 기준 O(1) 매칭
        matched =
          index.byExactPath.get(item.sdPath) ||
          index.byNormPath.get(targetNorm) ||
          index.byNormDisp.get(absNorm)?.[0] ||
          index.byNormDisp.get(relNorm)?.[0];
      }

      if (matched && typeof matched.path === 'string' && matched.path) {
        verified.push({ ...item, sdPath: matched.path });
      } else {
        const msg = `sd-server가 LoRA를 인식하지 못해 제외했습니다: ${item.entry.relativePath} (원본: ${item.entry.absolutePath}, 요청: ${item.sdPath}, 서버 응답: ${formatServerLorasSummary()})`;
        this.log(`경고: ${msg}`);
        warnings.push(msg);
      }
    }
    return { items: verified, warnings };
  }

  private normalizePreviewDataUrl(rawB64?: string | null, mimeHint?: string): string | null {
    const clean = String(rawB64 || '').trim();
    if (!clean) return null;
    if (clean.startsWith('data:image/')) return clean;
    const b64 = clean.replace(/^data:[^;]+;base64,/i, '');
    if (!b64) return null;
    let mime = (mimeHint || '').trim();
    if (!mime) {
      if (b64.startsWith('/9j/')) mime = 'image/jpeg';
      else if (b64.startsWith('UklGR')) mime = 'image/webp';
      else mime = 'image/png';
    }
    return `data:${mime};base64,${b64}`;
  }

  private parseSdProgress(rec: JobRecord, line: string) {
    const now = Date.now();
    const m = line.match(/(\d+)\s*\/\s*(\d+)\s*-\s*[\d.]+\s*(?:s\/it|it\/s)/);
    if (m) {
      const step = Number(m[1]);
      const total = Number(m[2]);
      if (!(total > 0)) return;
      this.updateSdStepProgress(rec, step, total, now);
      this.syncJobTimers(rec, now);
      this.emit('job', { ...rec.job });
      return;
    }
    if (
      rec.hiresEnabled &&
      !rec.inHiresPass &&
      (rec.ditStartedAt || (rec.pass1PeakStep || 0) > 0) &&
      /hires|second\s+pass|high[\s-]?res|upscal(?:ing|e)\s+latent/i.test(line)
    ) {
      rec.inHiresPass = true;
      rec.hiresPassPeakStep = 0;
      this.enterJobPhase(rec, 'hires_fix', now);
      rec.job.percent = Math.max(rec.job.percent, 46);
      rec.job.phase = 'Hires.fix 적용 중...';
      this.syncJobTimers(rec, now);
      this.emit('job', { ...rec.job });
      return;
    }
    if (/get_learned_condition|conditioning|encode_prompt|text_encoder/i.test(line) && !rec.ditStartedAt && !rec.inHiresPass) {
      this.enterJobPhase(rec, 'conditioning', now);
      rec.job.percent = Math.max(rec.job.percent, rec.hiresEnabled ? 8 : 20);
      rec.job.phase = '프롬프트 인코딩 중...';
      this.syncJobTimers(rec, now);
      this.emit('job', { ...rec.job });
      return;
    }
    if (/decode_first_stage|vae\s*decode|decoding\s+latent/i.test(line)) {
      this.enterJobPhase(rec, 'vae_decode', now);
      rec.job.percent = Math.max(rec.job.percent, rec.hiresEnabled ? 92 : 94);
      rec.job.phase = 'VAE 디코딩 중...';
      this.syncJobTimers(rec, now);
      this.emit('job', { ...rec.job });
    }
  }

  private async processSdJob(rec: JobRecord): Promise<void> {
    const release = await this.acquire();
    const job = rec.job;
    const cfg = this.deps.getConfig();
    if (rec.cancelled) {
      // 대기 중 취소된 작업은 엔진을 건드리지 않고 건너뜁니다.
      if (job.status !== 'cancelled') {
        job.status = 'cancelled';
        job.finishedAt = Date.now();
        this.setStage(rec, 'cancelled', 0);
      }
      release();
      return;
    }
    let stagedLoraDir: string | null = null;
    let stagedUpscalersDir: string | null = null;
    let succeeded = false;
    let effectiveBatchedCfg: 'on' | 'off' = 'off';
    let outcome: 'done' | 'error' | 'cancelled' = 'done';
    try {
      this.current = { kind: 'sd', abort: () => rec.ac.abort() };
      job.status = 'running';
      job.startedAt = Date.now();
      const signal = rec.ac.signal;

      // 1) LLM 언로드 (BMoE는 VRAM 여유가 충분할 때만 session/unload 대기 보관, 부족하면 즉시 종료)
      const preSdTextEncoderBytes = [rec.clipL, rec.clipG, rec.t5xxl, rec.llmEncoder].reduce(
        (sum, entry) => sum + Math.max(0, Number(entry?.sizeBytes) || 0),
        0
      );
      const estimatedSdBundleBytes =
        Math.max(0, Number(rec.model.sizeBytes) || 0) +
        Math.max(0, Number(rec.vae?.sizeBytes) || 0) +
        preSdTextEncoderBytes;
      const discardParkedBmoeForSd = shouldDiscardParkedBmoeForSdSwitch({
        gpu: this.deps.getGpu?.() ?? null,
        requiredSdBytes: estimatedSdBundleBytes,
      });
      if (this.llm) {
        this.setStage(rec, 'unloading_llm', 3);
        await this.unloadLlmForMediaSwitch({ discardParkedBmoe: discardParkedBmoeForSd });
      }
      if (this.parkedBmoe && discardParkedBmoeForSd) {
        await this.discardParkedBmoeIfPresent('SD 전환 시 VRAM 여유 부족');
      }
      await this.releaseGpuAudioForVram('이미지 생성');
      if (signal.aborted) throw new DOMException('Aborted', 'AbortError');

      // 2) sd-server 준비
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
          log: (m) => this.log(m),
        });
        if (autoTok.path) tokenizerPath = autoTok.path;
        if (autoTok.warning) job.warnings.push(autoTok.warning);
      }
      const hiresUpscalerPlan = resolveRequestedHiresUpscalerPlan(rec.req);
      const [lora, upscalerMount] = await Promise.all([
        this.prepareLoraMount(rec, cfg.runtime_dir, probe),
        hiresUpscalerPlan.needsUpscalerDir
          ? this.prepareHiresUpscalersDir(
              this.deps.getCatalog(),
              cfg.runtime_dir,
              hiresUpscalerPlan.requestedRef || undefined
            )
          : Promise.resolve({ dir: null, stagedDir: null, entries: [] }),
      ]);
      stagedLoraDir = lora.stagedDir;
      stagedUpscalersDir = upscalerMount.stagedDir;
      job.warnings.push(...lora.warnings);
      const isCheckpoint = rec.model.category === 'checkpoints';
      const gpuInfo = this.deps.getGpu?.() ?? null;
      // 상주 sd-server 자체가 점유한 VRAM 때문에 vramFreeMb가 급감해 keyArgs 해시가 흔들리고 재기동되는 현상을 방지합니다.
      const stableGpuInfo =
        gpuInfo && this.sd && !this.sd.exited && this.sd.launchGpuInfo
          ? {
              ...gpuInfo,
              vramFreeMb: Math.max(
                Number(gpuInfo.vramFreeMb) || 0,
                Number(this.sd.launchGpuInfo.vramFreeMb) || 0
              ),
            }
          : gpuInfo;
      const textEncoderBytes = [rec.clipL, rec.clipG, rec.t5xxl, rec.llmEncoder].reduce(
        (sum, entry) => sum + Math.max(0, Number(entry?.sizeBytes) || 0),
        0
      );
      const explicitVaeOnCpu =
        rec.req.sd?.vae_on_cpu === true || Boolean(cfg.sd_vae_gpu_default_migrated && preset.vae_on_cpu);
      const explicitClipOnCpu = rec.req.sd?.clip_on_cpu === true;
      const explicitOffloadToCpu = rec.req.sd?.offload_to_cpu === true;
      const reqCfgScale =
        typeof rec.req.cfg_scale === 'number' && Number.isFinite(rec.req.cfg_scale)
          ? rec.req.cfg_scale
          : undefined;
      const buildArgInput = (forceBatchedCfgOff: boolean) => ({
        host: '127.0.0.1',
        port: 0,
        checkpointPath: isCheckpoint ? rec.model.absolutePath : undefined,
        diffusionModelPath: isCheckpoint ? undefined : rec.model.absolutePath,
        vaePath: rec.vae?.absolutePath,
        taePath: rec.tae?.absolutePath,
        taePreviewOnly: rec.taeDecodeMode !== 'fast_decode',
        clipLPath: rec.clipL?.absolutePath,
        clipGPath: rec.clipG?.absolutePath,
        t5xxlPath: rec.t5xxl?.absolutePath,
        llmEncoderPath: rec.llmEncoder?.absolutePath,
        tokenizerPath,
        hiresUpscalersDir: upscalerMount.dir || undefined,
        loraDir: lora.loraDir || undefined,
        modelDirs: lora.modelDirs.length > 0 ? lora.modelDirs : undefined,
        gpu: stableGpuInfo,
        cfgScale: reqCfgScale,
        forceBatchedCfgOff,
        textEncoderBytes: textEncoderBytes > 0 ? textEncoderBytes : undefined,
        forceVaeOnCpu: explicitVaeOnCpu,
        forceClipOnCpu: explicitClipOnCpu,
        forceOffloadToCpu: explicitOffloadToCpu,
        preset,
        probe,
      });
      effectiveBatchedCfg = resolveEffectiveSdBatchedCfg({
        preset,
        gpu: stableGpuInfo,
        cfgScale: reqCfgScale,
        forceOff: this.sdBatchedCfgOomFallback,
      });
      const argInput = buildArgInput(this.sdBatchedCfgOomFallback);
      const keyArgs = buildSdArgs(argInput);
      const key = createHash('sha1').update(JSON.stringify(keyArgs.args)).digest('hex');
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
          this.setState('UNLOADING');
          const old = this.sd;
          this.sd = null;
          await this.stopProc(old);
        }
        await this.reclaimIdleAuxiliaryForModelLoad(`SD(${rec.model.displayName})`);
        if (signal.aborted) throw new DOMException('Aborted', 'AbortError');
        this.setStage(rec, 'loading_sd', 10);
        this.setState('SD_LOADING');
        const port = await findFreePort();
        const launchArgs = replaceArgFlagValue(keyArgs.args, '--listen-port', String(port));
        this.log(`sd-server 실행 인자: ${launchArgs.join(' ')}`);
        const proc = this.spawnManaged({
          kind: 'sd',
          binary,
          prefixArgs: prefix,
          args: launchArgs,
          env,
          port,
          key,
          modelId: rec.model.id,
          modelName: rec.model.displayName,
        });
        proc.stagedLoraDir = lora.stagedDir;
        proc.hiresUpscalersDir = upscalerMount.dir;
        proc.stagedUpscalersDir = upscalerMount.stagedDir;
        proc.launchGpuInfo = stableGpuInfo ? { ...stableGpuInfo } : null;
        this.sd = proc;
        try {
          await this.waitSdServerReady(proc, port, cfg.sd_load_timeout_sec * 1000, signal, '이미지 모델');
        } catch (err) {
          await this.stopProc(proc);
          if (this.sd === proc) this.sd = null;
          const errText = err instanceof Error ? err.message : String(err);
          const isOomBoot = OOM_ERROR_RE.test(errText);
          if (isOomBoot && this.parkedBmoe) {
            await this.discardParkedBmoeIfPresent('SD 로드 OOM 감지');
          }
          if (effectiveBatchedCfg === 'on' && !this.sdBatchedCfgOomFallback && isOomBoot && !signal.aborted) {
            this.sdBatchedCfgOomFallback = true;
            effectiveBatchedCfg = 'off';
            this.log('SD 메모리 부족 감지 — batched-cfg를 끄고 안전 모드로 1회 재시작합니다.');
            const fallbackArgInput = buildArgInput(true);
            const fallbackKeyArgs = buildSdArgs(fallbackArgInput);
            const fallbackKey = createHash('sha1').update(JSON.stringify(fallbackKeyArgs.args)).digest('hex');
            const fallbackPort = await findFreePort();
            const fallbackArgs = replaceArgFlagValue(fallbackKeyArgs.args, '--listen-port', String(fallbackPort));
            const fallbackProc = this.spawnManaged({
              kind: 'sd',
              binary,
              prefixArgs: prefix,
              args: fallbackArgs,
              env,
              port: fallbackPort,
              key: fallbackKey,
              modelId: rec.model.id,
              modelName: rec.model.displayName,
            });
            fallbackProc.stagedLoraDir = lora.stagedDir;
            fallbackProc.hiresUpscalersDir = upscalerMount.dir;
            fallbackProc.stagedUpscalersDir = upscalerMount.stagedDir;
            fallbackProc.launchGpuInfo = stableGpuInfo ? { ...stableGpuInfo } : null;
            this.sd = fallbackProc;
            try {
              await this.waitSdServerReady(fallbackProc, fallbackPort, cfg.sd_load_timeout_sec * 1000, signal, '이미지 모델');
            } catch (fallbackErr) {
              await this.stopProc(fallbackProc);
              if (this.sd === fallbackProc) this.sd = null;
              throw fallbackErr;
            }
          } else {
            throw err;
          }
        }
      }
      const sdProc = this.sd as ManagedProc;
      if (signal.aborted) throw new DOMException('Aborted', 'AbortError');

      // 3) 생성
      this.setStage(rec, 'generating', 25);
      this.setState('SD_GENERATING');
      let lastLoggedStep = -1;
      const onLine = (line: string) => {
        this.parseSdProgress(rec, line);
        const stepMatch = line.match(/(\d+)\s*\/\s*(\d+)\s*-\s*[\d.]+\s*(?:s\/it|it\/s)/);
        if (stepMatch) {
          const stepNum = Number(stepMatch[1]);
          if (stepNum !== lastLoggedStep) {
            lastLoggedStep = stepNum;
            this.log(`sd-server: ${line}`);
          }
          return;
        }
        if (/lora|sampl|step|generat|decode|condition|completed|taking|elapsed|\[W\]|\[E\]|\b(?:ms|s\/it|it\/s)\b/i.test(line)) {
          this.log(`sd-server: ${line}`);
        }
      };
      sdProc.lineListeners.add(onLine);
      let body: Record<string, unknown>;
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
        const negativePrompt = sanitizeSdCppPromptAttention(rec.req.negative_prompt || '');
        body = {
          prompt,
          negative_prompt: negativePrompt,
          width: job.width,
          height: job.height,
          steps: job.totalSteps,
          cfg_scale: typeof rec.req.cfg_scale === 'number' ? rec.req.cfg_scale : 6.5,
          seed: job.seed,
          batch_size: 1,
        };
        if (activeLoras.length > 0) {
          body.lora = activeLoras.map((l) => ({
            path: l.sdPath,
            multiplier: l.weight,
            is_high_noise: false,
          }));
          const appliedSummary: SdAppliedLora[] = activeLoras.map((l) => ({
            id: l.entry.id,
            name: l.entry.displayName,
            path: l.sdPath,
            relativePath: l.entry.relativePath,
            weight: l.weight,
          }));
          job.loras = appliedSummary;
          const dirDesc = lora.loraDir
            ? `--lora-model-dir=${lora.loraDir}`
            : lora.modelDirs.map((d) => `--model-dir=${d}`).join(' ');
          this.log(
            `SD LoRA 적용 (${activeLoras.length}개, ${dirDesc}): ${activeLoras.map((l) => `${l.sdPath}=${l.weight}`).join(', ')}`
          );
        }
        if (rec.req.sampler) body.sampler_name = rec.req.sampler;
        if (rec.req.scheduler) body.scheduler = rec.req.scheduler;
        if (typeof rec.req.clip_skip === 'number' && rec.req.clip_skip > 0) body.clip_skip = rec.req.clip_skip;
        if (typeof rec.req.flow_shift === 'number' && Number.isFinite(rec.req.flow_shift)) body.flow_shift = rec.req.flow_shift;
        if (typeof rec.req.guidance === 'number' && Number.isFinite(rec.req.guidance)) body.guidance = rec.req.guidance;
        if (typeof rec.req.distilled_guidance === 'number' && Number.isFinite(rec.req.distilled_guidance)) {
          body.distilled_guidance = rec.req.distilled_guidance;
        }
        let endpoint = '/sdapi/v1/txt2img';
        if (rec.req.init_image) {
          endpoint = '/sdapi/v1/img2img';
          body.init_images = [String(rec.req.init_image).replace(/^data:image\/[a-z]+;base64,/i, '')];
          body.denoising_strength = typeof rec.req.denoising_strength === 'number' ? rec.req.denoising_strength : 0.65;
        }
        const effLoraMode = resolveEffectiveLoraApplyMode(sdProc.args, preset);
        const guidanceDesc =
          body.guidance !== undefined
            ? String(body.guidance)
            : body.distilled_guidance !== undefined
              ? String(body.distilled_guidance)
              : 'default';
        const distilledExtra =
          body.guidance !== undefined && body.distilled_guidance !== undefined
            ? `, distilled_guidance=${body.distilled_guidance}`
            : '';
        this.log(
          `SD 생성 파라미터: steps=${body.steps}, cfg_scale=${body.cfg_scale}, sampler=${body.sampler_name ?? 'default'}, scheduler=${body.scheduler ?? 'default'}, clip_skip=${body.clip_skip ?? 'default'}, flow_shift=${body.flow_shift ?? 'auto'}, guidance=${guidanceDesc}${distilledExtra}, lora_apply_mode=${effLoraMode}`
        );

        rec.upstreamPort = sdProc.port;
        this.enterJobPhase(rec, 'conditioning');
        let b64 = '';

        const sdcppExtRaw =
          (rec.req.sdcpp_ext && typeof rec.req.sdcpp_ext === 'object' ? rec.req.sdcpp_ext : null) ||
          (rec.req.sdcppExt && typeof rec.req.sdcppExt === 'object' ? rec.req.sdcppExt : null);
        const sdcppGenExt =
          sdcppExtRaw && typeof sdcppExtRaw.generate === 'object' && sdcppExtRaw.generate !== null
            ? (sdcppExtRaw.generate as Record<string, unknown>)
            : null;

        // 우선 현대식 sd-server 비동기 API(/sdcpp/v1/img_gen + /sdcpp/v1/jobs/:id)를 시도해
        // 실시간 중간 스텝 미리보기(preview: 'proj')와 정확한 단계별 DiT 타이머를 수집합니다.
        let useLegacyTxt2Img = false;
        const hasRefImages = Array.isArray(rec.req.ref_images) && rec.req.ref_images.length > 0;
        const hasInputImage = Boolean(rec.req.init_image) || hasRefImages;
        const guidanceObj = buildSdcppGuidance({
          cfgScale: Number(body.cfg_scale),
          distilledGuidance: typeof body.distilled_guidance === 'number' ? body.distilled_guidance : undefined,
          guidance: typeof body.guidance === 'number' ? body.guidance : undefined,
          hasInputImage,
          imgCfg: typeof rec.req.img_cfg === 'number' ? rec.req.img_cfg : undefined,
        });

        // SLG (Skip Layer Guidance)
        const rawSlg =
          (sdcppGenExt?.slg && typeof sdcppGenExt.slg === 'object'
            ? (sdcppGenExt.slg as Record<string, unknown>)
            : null) ||
          (rec.req.slg && typeof rec.req.slg === 'object' ? rec.req.slg : null);
        if (rawSlg) {
          const slgScale = numVal(rawSlg.scale);
          if (slgScale !== undefined && slgScale > 0) {
            const slgOut: Record<string, unknown> = { scale: slgScale };
            const layers = parseNumberList(rawSlg.layers ?? rawSlg.skipLayers ?? rawSlg.skip_layers, true);
            if (layers && layers.length > 0) slgOut.layers = layers;
            const layerStart = numVal(rawSlg.layer_start ?? rawSlg.layerStart);
            if (layerStart !== undefined) slgOut.layer_start = layerStart;
            const layerEnd = numVal(rawSlg.layer_end ?? rawSlg.layerEnd);
            if (layerEnd !== undefined) slgOut.layer_end = layerEnd;
            guidanceObj.slg = slgOut;
          }
        }

        const sampleParamsObj: Record<string, unknown> = {
          sample_steps: job.totalSteps,
          guidance: guidanceObj,
        };
        if (typeof body.sampler_name === 'string' && body.sampler_name) {
          sampleParamsObj.sample_method = body.sampler_name;
        }
        if (typeof body.scheduler === 'string' && body.scheduler) {
          sampleParamsObj.scheduler = body.scheduler;
        }
        const activeModelHint = `${rec.model.displayName} ${rec.model.filename} ${rec.model.relativePath}`;
        const explicitFlowShift = numVal(
          body.flow_shift ?? sdcppGenExt?.flowShift ?? sdcppGenExt?.flow_shift
        );
        const wantsAutoFlowShift =
          rec.req.auto_flow_shift === true ||
          sdcppGenExt?.autoFlowShift === true ||
          sdcppGenExt?.auto_flow_shift === true;
        const isFlowMatchingModel =
          rec.model.category === 'diffusion_models'
            ? !/\b(sdxl|sd15|sd1\.5|illustrious|noobai|pony)\b/i.test(activeModelHint)
            : isFlowMatchingDitModelName(activeModelHint);
        const effFlowShift =
          explicitFlowShift !== undefined
            ? explicitFlowShift
            : wantsAutoFlowShift && isFlowMatchingModel
              ? computeAdaptiveDitFlowShift(job.width, job.height)
              : undefined;
        if (effFlowShift !== undefined) {
          sampleParamsObj.flow_shift = effFlowShift;
          body.flow_shift = effFlowShift;
        }
        const effEta = numVal(rec.req.eta ?? sdcppGenExt?.eta);
        if (effEta !== undefined) {
          sampleParamsObj.eta = effEta;
        }
        const effTimestepShift = numVal(
          rec.req.shifted_timestep ?? rec.req.timestep_shift ?? sdcppGenExt?.timestepShift ?? sdcppGenExt?.shifted_timestep
        );
        if (effTimestepShift !== undefined) {
          sampleParamsObj.shifted_timestep = Math.round(effTimestepShift);
        }
        const rawCustomSigmasInput =
          rec.req.custom_sigmas ?? sdcppGenExt?.customSigmas ?? sdcppGenExt?.custom_sigmas;
        const hasManualCustomSigmas =
          (typeof rawCustomSigmasInput === 'string' && rawCustomSigmasInput.trim().length > 0) ||
          (Array.isArray(rawCustomSigmasInput) && rawCustomSigmasInput.length > 0);
        const effCustomSigmas =
          parseCustomSigmasList(rawCustomSigmasInput) ||
          (!hasManualCustomSigmas &&
          job.totalSteps === 8 &&
          isQwenImage21TurboModelName(activeModelHint)
            ? [...QWEN_IMAGE_2_1_TURBO_CUSTOM_SIGMAS]
            : undefined);
        if (effCustomSigmas && effCustomSigmas.length >= 2) {
          sampleParamsObj.custom_sigmas = effCustomSigmas;
        }

        const batchCount =
          typeof rec.req.batch_count === 'number' && Number.isFinite(rec.req.batch_count)
            ? Math.max(1, Math.min(8, Math.round(rec.req.batch_count)))
            : 1;
        const previewExplicit = typeof rec.req.preview === 'string' ? rec.req.preview.trim().toLowerCase() : '';
        const previewDisabled =
          previewExplicit === 'none' || sdcppGenExt?.showDiffusionProcess === false;
        const rawPreviewInterval = numVal(
          rec.req.preview_interval ?? sdcppGenExt?.previewInterval ?? sdcppGenExt?.preview_interval
        );
        const effectivePreview = previewDisabled
          ? 'none'
          : rec.tae?.absolutePath
            ? 'tae'
            : previewExplicit === 'tae' || previewExplicit === 'proj'
              ? previewExplicit
              : 'proj';
        const effectivePreviewInterval =
          rawPreviewInterval !== undefined && rawPreviewInterval >= 1
            ? Math.round(rawPreviewInterval)
            : job.totalSteps <= 4
              ? Math.max(1, job.totalSteps)
              : job.totalSteps <= 8
                ? Math.max(3, Math.ceil(job.totalSteps / 2))
                : job.totalSteps >= 16
                  ? 4
                  : 2;
        const imgGenBody: Record<string, unknown> = {
          prompt,
          negative_prompt: negativePrompt,
          width: job.width,
          height: job.height,
          seed: job.seed,
          batch_count: batchCount,
          embed_image_metadata: true,
          output_format: 'png',
          output_compression: SD_FAST_LOSSLESS_PNG_COMPRESSION,
          preview: effectivePreview,
          preview_interval: effectivePreviewInterval,
          sample_params: sampleParamsObj,
        };
        if (typeof body.clip_skip === 'number') {
          imgGenBody.clip_skip = body.clip_skip;
        }
        if (Array.isArray(body.lora) && body.lora.length > 0) {
          imgGenBody.lora = body.lora;
        }
        if (rec.req.init_image) {
          imgGenBody.init_image = String(rec.req.init_image).replace(/^data:image\/[a-zA-Z0-9+.-]+;base64,/i, '');
          imgGenBody.strength = typeof rec.req.denoising_strength === 'number' ? rec.req.denoising_strength : 0.65;
        }
        if (hasRefImages && Array.isArray(rec.req.ref_images)) {
          imgGenBody.ref_images = rec.req.ref_images
            .filter((x): x is string => typeof x === 'string' && x.trim().length > 0)
            .map((x) => x.replace(/^data:image\/[a-zA-Z0-9+.-]+;base64,/i, ''));
        }

        // Step Cache (cache_mode, cache_option, scm_mask, scm_policy_dynamic + 저스텝 보호 + PS-02 조건부 자동 활성화)
        const rawSc =
          (sdcppGenExt?.stepCache && typeof sdcppGenExt.stepCache === 'object'
            ? (sdcppGenExt.stepCache as Record<string, unknown>)
            : null) ||
          (rec.req.stepCache && typeof rec.req.stepCache === 'object' ? rec.req.stepCache : null);
        const mergedSc: Record<string, unknown> = {
          ...(rawSc || {}),
          ...(rec.req.cache_mode !== undefined ? { mode: rec.req.cache_mode } : {}),
          ...(rec.req.cache_option !== undefined ? { cache_option: rec.req.cache_option } : {}),
          ...(rec.req.scm_mask !== undefined ? { scmMask: rec.req.scm_mask } : {}),
          ...(rec.req.scm_policy_dynamic !== undefined
            ? { scmPolicyDynamic: rec.req.scm_policy_dynamic }
            : {}),
        };
        const rawCacheModeStr =
          typeof mergedSc.mode === 'string' ? mergedSc.mode.trim().toLowerCase() : '';
        const cacheExplicitlyDisabled =
          mergedSc.enabled === false ||
          rawCacheModeStr === 'disabled' ||
          rawCacheModeStr === 'off' ||
          rawCacheModeStr === 'none';
        const normCacheMode = normalizePcStepCacheMode(mergedSc.mode);
        const allowLowStepCache =
          mergedSc.allowLowStepCache === true || mergedSc.allow_low_step_cache === true;
        const lowStepGuarded =
          Boolean(normCacheMode) &&
          normCacheMode !== 'disabled' &&
          job.totalSteps <= SDCPP_LOW_STEP_CACHE_LIMIT &&
          !allowLowStepCache;
        let autoStepCacheApplied = false;
        if (normCacheMode && !lowStepGuarded) {
          imgGenBody.cache_mode = normCacheMode;
          if (normCacheMode !== 'disabled') {
            const cacheOption = serializePcStepCacheOption(mergedSc, normCacheMode);
            if (cacheOption) imgGenBody.cache_option = cacheOption;
            const scmMask =
              typeof mergedSc.scmMask === 'string' && mergedSc.scmMask.trim()
                ? mergedSc.scmMask.trim()
                : typeof mergedSc.scm_mask === 'string' && mergedSc.scm_mask.trim()
                  ? mergedSc.scm_mask.trim()
                  : '';
            if (scmMask) imgGenBody.scm_mask = scmMask;
            if (typeof mergedSc.scmPolicyDynamic === 'boolean') {
              imgGenBody.scm_policy_dynamic = mergedSc.scmPolicyDynamic;
            } else if (typeof mergedSc.scm_policy_dynamic === 'boolean') {
              imgGenBody.scm_policy_dynamic = mergedSc.scm_policy_dynamic;
            } else if (mergedSc.scmPolicy === 'dynamic') {
              imgGenBody.scm_policy_dynamic = true;
            } else if (mergedSc.scmPolicy === 'static') {
              imgGenBody.scm_policy_dynamic = false;
            }
          }
        } else if (!normCacheMode && !cacheExplicitlyDisabled) {
          const effStepsForCache = rec.req.init_image
            ? Math.round(
                job.totalSteps *
                  (typeof rec.req.denoising_strength === 'number' && Number.isFinite(rec.req.denoising_strength)
                    ? rec.req.denoising_strength
                    : 0.65)
              )
            : job.totalSteps;
          const autoCache = resolveAutoSdStepCache({
            modelHint: activeModelHint,
            effectiveSteps: effStepsForCache,
            probe,
            hasExplicitMode: false,
            explicitlyDisabled: cacheExplicitlyDisabled,
            disabledOnProc: sdProc.sdAutoStepCacheDisabled,
          });
          if (autoCache) {
            imgGenBody.cache_mode = autoCache.mode;
            imgGenBody.cache_option = autoCache.option;
            autoStepCacheApplied = true;
          }
        }

        // Native Hires.fix
        const rawHires =
          (sdcppGenExt?.hiresFix && typeof sdcppGenExt.hiresFix === 'object'
            ? (sdcppGenExt.hiresFix as Record<string, unknown>)
            : null) ||
          (rec.req.hires && typeof rec.req.hires === 'object' ? rec.req.hires : null) ||
          (rec.req.hiresFix && typeof rec.req.hiresFix === 'object' ? rec.req.hiresFix : null);
        const hiresEnabledFlag =
          rawHires?.enabled === true ||
          rawHires?.enabled === 'on' ||
          (rawHires?.enabled === undefined && rec.req.enable_hr === true);
        let hiresTargetLongEdge = 0;
        if (hiresEnabledFlag) {
          rec.hiresEnabled = true;
          rec.pass1TotalSteps = job.totalSteps;
          rec.pass1PeakStep = 0;
          rec.inHiresPass = false;
          rec.hiresPassPeakStep = 0;
          const hiresObj: Record<string, unknown> = { enabled: true };
          const explicitMode = typeof rawHires?.upscaler === 'string' ? rawHires.upscaler.trim() : '';
          const modelField = typeof rawHires?.upscalerModel === 'string' ? rawHires.upscalerModel.trim() : '';
          const legacyHrUp = typeof rec.req.hr_upscaler === 'string' ? rec.req.hr_upscaler.trim() : '';
          let rawUp = '';
          if (explicitMode && !/^(default|none|null|off|disabled)$/i.test(explicitMode)) {
            if (/^(esrgan|model)$/i.test(explicitMode)) {
              rawUp = modelField || 'Latent (bicubic antialiased)';
            } else {
              rawUp = explicitMode;
            }
          } else if (!explicitMode || explicitMode.toLowerCase() === 'default') {
            rawUp = modelField || legacyHrUp || 'Latent (bicubic antialiased)';
          }
          const resolvedUp = resolveHiresUpscalerName(rawUp, this.deps.getCatalog(), upscalerMount.entries);
          if (resolvedUp) hiresObj.upscaler = resolvedUp;
          const hrScale = numVal(rawHires?.scale ?? rec.req.hr_scale);
          if (hrScale !== undefined && hrScale > 0) hiresObj.scale = hrScale;
          const hrW = numVal(rawHires?.target_width ?? rawHires?.width ?? rec.req.hr_resize_x);
          if (hrW !== undefined && hrW > 0) hiresObj.target_width = Math.round(hrW);
          const hrH = numVal(rawHires?.target_height ?? rawHires?.height ?? rec.req.hr_resize_y);
          if (hrH !== undefined && hrH > 0) hiresObj.target_height = Math.round(hrH);
          const hrSteps = numVal(rawHires?.steps ?? rec.req.hr_steps ?? rec.req.hr_second_pass_steps);
          if (hrSteps !== undefined && hrSteps > 0) hiresObj.steps = Math.round(hrSteps);
          const hrDenoise = numVal(rawHires?.denoising_strength ?? rawHires?.denoisingStrength);
          if (hrDenoise !== undefined && hrDenoise >= 0 && hrDenoise <= 1) {
            hiresObj.denoising_strength = hrDenoise;
          }
          const hrTile = numVal(rawHires?.upscale_tile_size ?? rawHires?.tileSize ?? rec.req.hr_tile_size);
          if (hrTile !== undefined && hrTile > 0) {
            hiresObj.upscale_tile_size = Math.round(hrTile);
          }
          const hrSigmas = parseCustomSigmasList(rawHires?.custom_sigmas ?? rawHires?.customSigmas);
          if (hrSigmas && hrSigmas.length >= 2) {
            hiresObj.custom_sigmas = hrSigmas;
          }
          const effHrW =
            typeof hiresObj.target_width === 'number'
              ? hiresObj.target_width
              : typeof hiresObj.scale === 'number'
                ? Math.round(job.width * hiresObj.scale)
                : job.width;
          const effHrH =
            typeof hiresObj.target_height === 'number'
              ? hiresObj.target_height
              : typeof hiresObj.scale === 'number'
                ? Math.round(job.height * hiresObj.scale)
                : job.height;
          hiresTargetLongEdge = Math.max(effHrW, effHrH);
          imgGenBody.hires = hiresObj;
        }

        // VAE Tiling (PS-03: GPU VRAM 용량별 자동 타일링 임계치 <10GB 1280px, 10~15GB 1536px, >=16GB 2048px + OOM 시 자동 재시도)
        const rawVt =
          (sdcppGenExt?.vaeTiling && typeof sdcppGenExt.vaeTiling === 'object'
            ? (sdcppGenExt.vaeTiling as Record<string, unknown>)
            : null) ||
          (rec.req.vae_tiling_params && typeof rec.req.vae_tiling_params === 'object'
            ? rec.req.vae_tiling_params
            : null) ||
          (rec.req.vaeTiling && typeof rec.req.vaeTiling === 'object' ? rec.req.vaeTiling : null);
        const explicitVtEnabled =
          typeof rawVt?.enabled === 'boolean'
            ? rawVt.enabled
            : rawVt?.enabled === 'on'
              ? true
              : rawVt?.enabled === 'off'
                ? false
                : undefined;
        const effectiveLongEdge = Math.max(job.width, job.height, hiresTargetLongEdge);
        const vaeTileThresholdPx = resolveAutoVaeTilingThresholdPx(gpuInfo);
        const autoVaeTile = effectiveLongEdge >= vaeTileThresholdPx || Boolean(preset.vae_tiling);
        const vaeTilingEnabled =
          explicitVtEnabled === false ? false : explicitVtEnabled === true ? true : autoVaeTile;
        const vtTileW = numVal(rawVt?.tile_size_w ?? rawVt?.tileSizeX);
        const vtTileH = numVal(rawVt?.tile_size_h ?? rawVt?.tileSizeY);
        const vtOverlap = numVal(rawVt?.target_overlap ?? rawVt?.targetOverlap);
        const vtRelW = numVal(rawVt?.rel_size_w ?? rawVt?.relSizeX);
        const vtRelH = numVal(rawVt?.rel_size_h ?? rawVt?.relSizeY);
        const applyVaeTilingParams = (enabled: boolean): Record<string, unknown> => {
          const out: Record<string, unknown> = { enabled };
          if (enabled) {
            const defaultTilePx = preset.vae_tile_size > 0 ? preset.vae_tile_size : 512;
            if (vtTileW !== undefined && vtTileW > 0) out.tile_size_w = Math.round(vtTileW);
            else if (!(vtRelW !== undefined && vtRelW > 0)) out.tile_size_w = defaultTilePx;
            if (vtTileH !== undefined && vtTileH > 0) out.tile_size_h = Math.round(vtTileH);
            else if (!(vtRelH !== undefined && vtRelH > 0)) out.tile_size_h = defaultTilePx;
            if (vtOverlap !== undefined && vtOverlap > 0) {
              out.target_overlap = vtOverlap;
            } else {
              out.target_overlap =
                typeof preset.vae_tile_overlap === 'number' && Number.isFinite(preset.vae_tile_overlap)
                  ? preset.vae_tile_overlap
                  : 0.125;
            }
            if (vtRelW !== undefined && vtRelW > 0) out.rel_size_w = vtRelW;
            if (vtRelH !== undefined && vtRelH > 0) out.rel_size_h = vtRelH;
          }
          return out;
        };
        let vaeTilingParams = applyVaeTilingParams(vaeTilingEnabled);
        imgGenBody.vae_tiling_params = vaeTilingParams;

        // PS-11: 구형 sd-server 엔드포인트 판별 결과를 프로세스 인스턴스별로 캐시해 불필요한 반복 프로브를 제거합니다.
        if (sdProc.imgGenEndpointMode === 'legacy') {
          useLegacyTxt2Img = true;
        } else {
          let autoStepCacheFallbackDone = false;
          let vaeTilingOomRetryDone = false;
          const resetProgressForRetry = () => {
            rec.job.step = 0;
            rec.pass1PeakStep = 0;
            rec.inHiresPass = false;
            rec.hiresPassPeakStep = 0;
            rec.upstreamJobId = null;
          };
          for (let attempt = 0; attempt < 3; attempt += 1) {
            if (signal.aborted) throw new DOMException('Aborted', 'AbortError');
            // 구형 Mock/sd-server에서 /sdcpp/v1/img_gen 미지원 시 즉시 /sdapi/v1/txt2img 폴백하도록 짧은 타임아웃 적용
            const submitRes = await httpRequest({
              port: sdProc.port,
              method: 'POST',
              path: '/sdcpp/v1/img_gen',
              body: imgGenBody,
              signal,
              timeoutMs: 10000,
            }).catch((err) => {
              if (signal.aborted || (err instanceof DOMException && err.name === 'AbortError')) throw err;
              return null;
            });

            if (!submitRes || submitRes.status === 404 || submitRes.status === 405 || submitRes.status === 501) {
              if (submitRes && (submitRes.status === 404 || submitRes.status === 405 || submitRes.status === 501)) {
                sdProc.imgGenEndpointMode = 'legacy';
              }
              useLegacyTxt2Img = true;
              break;
            }
            if (submitRes.status < 200 || submitRes.status >= 300) {
              const errDetail = sdProc.logs
                .tail(20)
                .filter((l) => /\[E\]/i.test(l) && !/generate failed:/i.test(l))
                .pop();
              const detailSuffix = errDetail
                ? ` (${errDetail.replace(/^\[E\]\s*/i, '').replace(/\s*---\s*[\w./\\-]+:\d+$/, '').trim()})`
                : '';
              const submitErrMsg = `이미지 생성 서버 오류(${submitRes.status}): ${submitRes.text.slice(0, 300)}${detailSuffix}`;
              if (autoStepCacheApplied && !autoStepCacheFallbackDone && !sdProc.exited) {
                autoStepCacheFallbackDone = true;
                autoStepCacheApplied = false;
                sdProc.sdAutoStepCacheDisabled = true;
                delete imgGenBody.cache_mode;
                delete imgGenBody.cache_option;
                this.log('자동 스텝 캐시 적용 중 오류가 발생해 기본 생성 모드로 재시도합니다.');
                resetProgressForRetry();
                continue;
              }
              if (
                vaeTilingParams.enabled !== true &&
                !vaeTilingOomRetryDone &&
                !sdProc.exited &&
                OOM_ERROR_RE.test(submitErrMsg)
              ) {
                vaeTilingOomRetryDone = true;
                vaeTilingParams = applyVaeTilingParams(true);
                imgGenBody.vae_tiling_params = vaeTilingParams;
                this.log('이미지 디코딩 메모리 부족을 감지해 VAE 타일링을 켜고 다시 시도합니다.');
                resetProgressForRetry();
                continue;
              }
              throw new Error(submitErrMsg);
            }

            const submitJson = JSON.parse(submitRes.text) as { id?: string; poll_url?: string };
            const upstreamId = (submitJson.id || '').trim();
            if (!upstreamId) {
              sdProc.imgGenEndpointMode = 'legacy';
              useLegacyTxt2Img = true;
              break;
            }
            sdProc.imgGenEndpointMode = 'modern';
            rec.upstreamJobId = upstreamId;
            const pollPath = (submitJson.poll_url || `/sdcpp/v1/jobs/${encodeURIComponent(upstreamId)}`).trim();
            let pollAttempt = 0;
            let lastPolledStep = -1;
            let lastPreviewStep = -1;
            let lastPreviewLen = -1;
            let lastPreviewHead = '';
            let lastPreviewTail = '';
            let shouldRetryAttempt = false;

            for (;;) {
              if (signal.aborted) throw new DOMException('Aborted', 'AbortError');
              if (sdProc.exited) throw new Error(`이미지 생성 프로세스가 예기치 않게 종료되었습니다.\n${this.tail(sdProc)}`);
              const pollRes = await httpRequest({ port: sdProc.port, method: 'GET', path: pollPath, signal, timeoutMs: 25000 });
              if (pollRes.status < 200 || pollRes.status >= 300) {
                throw new Error(`이미지 작업 상태 조회 실패(${pollRes.status}): ${pollRes.text.slice(0, 240)}`);
              }
              const polled = JSON.parse(pollRes.text) as {
                status?: string;
                preview?: { step?: number; total_steps?: number; b64_json?: string; mime_type?: string };
                result?: { images?: Array<{ b64_json?: string }>; b64_json?: string } | null;
                error?: { message?: string } | null;
              };
              const now = Date.now();
              let updatedPreviewOrStep = false;
              if (polled.preview) {
                const pStep = typeof polled.preview.step === 'number' ? polled.preview.step : -1;
                const pTotal =
                  typeof polled.preview.total_steps === 'number' && polled.preview.total_steps > 0
                    ? polled.preview.total_steps
                    : job.totalSteps;
                if (pStep >= 0 && pTotal > 0 && (pStep !== lastPolledStep || pTotal !== job.totalSteps)) {
                  lastPolledStep = pStep;
                  this.updateSdStepProgress(rec, pStep, pTotal, now);
                  updatedPreviewOrStep = true;
                }
                const rawPreviewB64 = typeof polled.preview.b64_json === 'string' ? polled.preview.b64_json : '';
                if (rawPreviewB64) {
                  const effPreviewStep = pStep >= 0 ? pStep : job.step;
                  const sameStep = lastPreviewStep >= 0 && effPreviewStep === lastPreviewStep;
                  const samePayload =
                    rawPreviewB64.length === lastPreviewLen &&
                    rawPreviewB64.slice(0, 32) === lastPreviewHead &&
                    rawPreviewB64.slice(-32) === lastPreviewTail;
                  if (!sameStep && !samePayload) {
                    const previewUrl = this.normalizePreviewDataUrl(rawPreviewB64, polled.preview.mime_type);
                    if (previewUrl) {
                      rec.previewDataUrl = previewUrl;
                      rec.previewStep = effPreviewStep;
                      lastPreviewStep = effPreviewStep;
                      lastPreviewLen = rawPreviewB64.length;
                      lastPreviewHead = rawPreviewB64.slice(0, 32);
                      lastPreviewTail = rawPreviewB64.slice(-32);
                      updatedPreviewOrStep = true;
                    }
                  }
                }
              }
              if (updatedPreviewOrStep) {
                this.syncJobTimers(rec, now);
                this.emit('job', { ...job });
              }
              if (polled.status === 'completed') {
                const rawImg = polled.result?.images?.[0]?.b64_json || polled.result?.b64_json || '';
                b64 = rawImg.replace(/^data:image\/[a-zA-Z0-9+.-]+;base64,/i, '');
                break;
              }
              if (polled.status === 'cancelled') {
                throw new DOMException('Aborted', 'AbortError');
              }
              if (polled.status === 'failed') {
                const failMsg = polled.error?.message || '이미지 생성에 실패했습니다.';
                if (autoStepCacheApplied && !autoStepCacheFallbackDone && !sdProc.exited) {
                  autoStepCacheFallbackDone = true;
                  autoStepCacheApplied = false;
                  sdProc.sdAutoStepCacheDisabled = true;
                  delete imgGenBody.cache_mode;
                  delete imgGenBody.cache_option;
                  this.log('자동 스텝 캐시 적용 중 오류가 발생해 기본 생성 모드로 재시도합니다.');
                  resetProgressForRetry();
                  shouldRetryAttempt = true;
                  break;
                }
                if (
                  vaeTilingParams.enabled !== true &&
                  !vaeTilingOomRetryDone &&
                  !sdProc.exited &&
                  OOM_ERROR_RE.test(failMsg)
                ) {
                  vaeTilingOomRetryDone = true;
                  vaeTilingParams = applyVaeTilingParams(true);
                  imgGenBody.vae_tiling_params = vaeTilingParams;
                  this.log('이미지 디코딩 메모리 부족을 감지해 VAE 타일링을 켜고 다시 시도합니다.');
                  resetProgressForRetry();
                  shouldRetryAttempt = true;
                  break;
                }
                throw new Error(failMsg);
              }
              // PS-06: 초기·마무리 구간은 빠르게, 중간 스텝 구간은 여유 있게 적응형 폴링합니다.
              const nearFinish =
                job.totalSteps > 0 && (job.step >= job.totalSteps - 1 || job.percent >= 88);
              const pollDelayMs =
                pollAttempt < 3
                  ? 80
                  : nearFinish
                    ? 100
                    : job.step === 0
                      ? 200
                      : effectivePreview === 'none'
                        ? 300
                        : 250;
              pollAttempt += 1;
              await sleepWithSignal(pollDelayMs, signal);
            }
            if (!shouldRetryAttempt) break;
          }
        }

        if (useLegacyTxt2Img) {
          // 구형 sd-server 폴백: /sdapi/v1/txt2img + 병렬 /sdapi/v1/progress 미리보기 폴링
          let legacyDone = false;
          const legacyPreviewLoop = (async () => {
            let lastLegacyStep = -1;
            let lastLegacyLen = -1;
            let lastLegacyHead = '';
            while (!legacyDone && !signal.aborted && !sdProc.exited) {
              await sleepWithSignal(500, signal);
              if (legacyDone || signal.aborted || sdProc.exited) break;
              try {
                const pr = await httpRequest({
                  port: sdProc.port,
                  method: 'GET',
                  path: '/sdapi/v1/progress',
                  signal,
                  timeoutMs: 3000,
                });
                if (pr.status >= 200 && pr.status < 300 && pr.text) {
                  const pj = JSON.parse(pr.text) as {
                    current_image?: string | null;
                    state?: { sampling_step?: number; sampling_steps?: number };
                  };
                  if (pj.current_image) {
                    const pStep = pj.state?.sampling_step ?? job.step;
                    const sameStep = lastLegacyStep >= 0 && pStep === lastLegacyStep;
                    const sameImg =
                      pj.current_image.length === lastLegacyLen &&
                      pj.current_image.slice(0, 32) === lastLegacyHead;
                    if (!sameStep && !sameImg) {
                      const previewUrl = this.normalizePreviewDataUrl(pj.current_image);
                      if (previewUrl) {
                        rec.previewDataUrl = previewUrl;
                        rec.previewStep = pStep;
                        lastLegacyStep = pStep;
                        lastLegacyLen = pj.current_image.length;
                        lastLegacyHead = pj.current_image.slice(0, 32);
                        this.syncJobTimers(rec);
                        this.emit('job', { ...job });
                      }
                    }
                  }
                }
              } catch {
                /* /sdapi/v1/progress 미지원 시 무시 */
              }
            }
          })();
          try {
            const res = await httpRequest({ port: sdProc.port, method: 'POST', path: endpoint, body, signal });
            if (res.status < 200 || res.status >= 300) {
              const errDetail = sdProc.logs
                .tail(20)
                .filter((l) => /\[E\]/i.test(l) && !/generate failed:/i.test(l))
                .pop();
              const detailSuffix = errDetail ? ` (${errDetail.replace(/^\[E\]\s*/i, '').replace(/\s*---\s*[\w./\\-]+:\d+$/, '').trim()})` : '';
              throw new Error(`이미지 생성 서버 오류(${res.status}): ${res.text.slice(0, 300)}${detailSuffix}`);
            }
            const parsed = JSON.parse(res.text) as { images?: string[] };
            b64 = parsed.images?.[0] || '';
          } finally {
            legacyDone = true;
            await legacyPreviewLoop.catch(() => undefined);
          }
        }

        if (!b64) throw new Error('이미지 생성 결과가 비어 있습니다.');
        await fsp.mkdir(cfg.outputs_dir, { recursive: true });
        const stamp = new Date().toISOString().replace(/[-:T]/g, '').slice(0, 14);
        const file = `rona-${stamp}-${job.id.slice(-6)}.png`;
        const full = path.join(cfg.outputs_dir, file);
        const metaJson = JSON.stringify(
          {
            prompt: rec.req.prompt,
            negative_prompt: rec.req.negative_prompt || '',
            seed: job.seed,
            width: job.width,
            height: job.height,
            steps: job.totalSteps,
            cfg_scale: body.cfg_scale,
            sampler: rec.req.sampler || '',
            scheduler: rec.req.scheduler || '',
            model: rec.model.displayName,
            ...(job.loras && job.loras.length > 0 ? { loras: job.loras } : {}),
            createdAt: new Date().toISOString(),
          },
          null,
          2
        );
        await Promise.all([
          fsp.writeFile(full, Buffer.from(b64, 'base64')),
          fsp.writeFile(`${full}.json`, metaJson, 'utf8'),
        ]);
        rec.imagePath = full;
        job.outputFile = file;
        job.step = job.totalSteps;
        succeeded = true;
      } finally {
        sdProc.lineListeners.delete(onLine);
      }
    } catch (err) {
      const aborted = rec.cancelled || (err instanceof DOMException && err.name === 'AbortError') || rec.ac.signal.aborted;
      if (aborted) {
        outcome = 'cancelled';
      } else {
        outcome = 'error';
        job.error = err instanceof Error ? err.message : String(err);
        if (
          effectiveBatchedCfg === 'on' &&
          !this.sdBatchedCfgOomFallback &&
          OOM_ERROR_RE.test(job.error)
        ) {
          this.sdBatchedCfgOomFallback = true;
          this.log('SD 생성 중 메모리 부족 감지 — 이후 실행에서 batched-cfg를 off로 자동 전환합니다.');
        }
        this.log(`이미지 작업 실패: ${job.error}`);
      }
    } finally {
      // 4) 성공·실패·취소와 관계없이 SD 프로세스 정리(유지 시간 설정 시 LoRA 포함 재사용)
      try {
        const grace = cfg.sd_unload_grace_sec;
        const keepResident = succeeded && grace > 0 && this.sd && !this.sd.exited;
        if (this.sd && !keepResident) {
          this.setStage(rec, 'cleanup', 97);
          this.setState('UNLOADING');
          const proc = this.sd;
          this.sd = null;
          this.clearSdTimer();
          await this.stopProc(proc);
        } else if (keepResident) {
          this.sdResidentUntil = Date.now() + grace * 1000;
          this.sdTimer = setTimeout(() => void this.sdGraceUnload(), grace * 1000);
        }
      } catch (e) {
        this.log(`SD 정리 중 오류: ${e instanceof Error ? e.message : String(e)}`);
      }
      try {
        // PS-17 / PS-11: 스테이징 디렉터리가 실제로 생성된 경우에만 비동기 정리(최근 2개 유지)
        const shouldPruneLora =
          stagedLoraDir !== null && (this.sd?.stagedLoraDir || null) !== stagedLoraDir;
        const shouldPruneUpscalers =
          stagedUpscalersDir !== null && (this.sd?.stagedUpscalersDir || null) !== stagedUpscalersDir;
        if (shouldPruneLora || shouldPruneUpscalers) {
          await this.pruneStagedPoolDirs(cfg.runtime_dir, 2);
        }
        job.status = outcome;
        job.finishedAt = Date.now();
        if (job.startedAt) job.elapsedMs = job.finishedAt - job.startedAt;
        if (outcome === 'done') this.setStage(rec, 'done', 100);
        else if (outcome === 'error') this.setStage(rec, 'error', job.percent);
        else this.setStage(rec, 'cancelled', job.percent);
        this.current = null;
        if (this.llm && !this.llm.exited) this.setState('LLM_READY');
        else this.setState('IDLE');
        if (this.parkedBmoe && !this.parkedBmoe.exited) {
          this.scheduleParkedBmoeIdle();
        }
      } finally {
        release();
      }
    }
  }

  private async sdGraceUnload() {
    const release = await this.acquire();
    try {
      if (!this.sd) return;
      if (Date.now() < this.sdResidentUntil - 50) return;
      this.setState('UNLOADING');
      const proc = this.sd;
      this.sd = null;
      this.sdResidentUntil = 0;
      await this.stopProc(proc);
      this.setState('IDLE');
    } finally {
      release();
    }
  }

  // ───────────── 영상(VIDEO, sd-server vid_gen) ─────────────

  hasActiveVideoWork(): boolean {
    if (this.state === 'VIDEO_LOADING' || this.state === 'VIDEO_GENERATING') return true;
    for (const r of this.videoJobs.values()) {
      if (r.job.status === 'queued' || r.job.status === 'running') return true;
    }
    return false;
  }

  getVideoModelsSummary(): {
    ok: boolean;
    ready: boolean;
    runtimeReady: boolean;
    models: VideoModelBundleInfo[];
    detectedModels: string[];
    missingComponents: string[];
    message: string;
  } {
    const cfg = this.deps.getConfig();
    const rt = this.deps.getRuntime();
    const binary = cfg.sd_binary_path || rt.sdServerPath;
    const runtimeReady = Boolean(binary && existsSync(binary));
    const candidates = scanVideoModelBundles(this.deps.getCatalog());
    const models = candidates.map((c) => c.info);
    const detectedModels = Array.from(
      new Set(models.map((m) => m.modelKey).filter((k) => k !== 'other'))
    );
    const readyModel = models.find((m) => m.ready);
    const partialModel = models.find((m) => !m.ready);
    const missingComponents = readyModel ? [] : partialModel?.missingComponents || [];
    const ready = Boolean(runtimeReady && readyModel);

    let message = '';
    if (!runtimeReady) {
      message = 'PC 서버에 sd-server 런타임이 설치되어 있지 않습니다. 설정에서 런타임을 먼저 준비해 주세요.';
    } else if (ready && readyModel) {
      message = `${readyModel.name} 영상 모델이 준비되어 바로 생성할 수 있습니다.`;
    } else if (partialModel) {
      message = `${partialModel.name} 모델이 감지되었으나 구성 파일이 부족합니다. 누락: ${partialModel.missingComponents.join(', ')}`;
    } else {
      message = '설치된 영상 모델이 없습니다. 모델 폴더에 Wan 2.2 TI2V 5B GGUF, Wan2.2_VAE, umt5-xxl 인코더를 배치해 주세요.';
    }

    return {
      ok: true,
      ready,
      runtimeReady,
      models,
      detectedModels,
      missingComponents,
      message,
    };
  }

  private setVideoStage(rec: VideoJobRecord, stage: VideoJobStage, percent?: number, phaseOverride?: string) {
    rec.job.stage = stage;
    rec.job.stageLabel = VIDEO_STAGE_LABELS[stage];
    rec.job.phase = phaseOverride || VIDEO_STAGE_LABELS[stage];
    if (percent !== undefined) rec.job.percent = percent;
    if (rec.job.startedAt) rec.job.elapsedMs = Date.now() - rec.job.startedAt;
    this.emit('videoJob', rec.job);
  }

  getVideoJob(id: string): VideoJobRecord | null {
    return this.videoJobs.get(id) ?? null;
  }

  createVideoJob(req: VideoGenerateRequest): VideoJob {
    if (this.preloadInFlight && this.activeRequests === 0) {
      this.abortPreloadIfActive();
    }
    const activeWork = this.getActiveWorkStatus();
    if (activeWork.busy) {
      throw new HttpError(409, activeWork.reason || '다른 엔진 작업이 진행 중입니다. 완료 후 다시 시도해 주세요.', 'ENGINE_BUSY');
    }

    const inputMode = req.inputMode === 'i2v' || Boolean(req.init_image) ? 'i2v' : 't2v';
    const prompt = typeof req.prompt === 'string' ? req.prompt.trim() : '';
    if (inputMode === 't2v' && !prompt) {
      throw new HttpError(400, '영상 프롬프트를 입력해 주세요.');
    }
    if (inputMode === 'i2v' && (!req.init_image || !String(req.init_image).trim())) {
      throw new HttpError(400, '이미지 기반 영상 생성을 위해 참조 이미지를 먼저 선택해 주세요.');
    }

    const catalog = this.deps.getCatalog();
    const candidates = scanVideoModelBundles(catalog);
    let chosen = candidates[0] ?? null;
    if (req.model && req.model.trim()) {
      const explicitModel = resolveModelRef(catalog, req.model, ['diffusion_models', 'checkpoints']);
      if (!explicitModel) throw new HttpError(404, `영상 모델을 찾을 수 없습니다: ${req.model}`);
      const hit = candidates.find((c) => c.model.id === explicitModel.id);
      chosen = hit ?? {
        info: {
          id: explicitModel.id,
          name: explicitModel.displayName,
          modelKey: 'other',
          ready: true,
          missingComponents: [],
        },
        model: explicitModel,
        highNoise: null,
        vae: null,
        t5xxl: null,
        llmEncoder: null,
        clipVision: null,
      };
    } else if (req.modelPreset && req.modelPreset.trim()) {
      const wantKey = req.modelPreset.trim();
      const matched = candidates.find((c) => c.info.modelKey === wantKey && c.info.ready)
        ?? candidates.find((c) => c.info.modelKey === wantKey);
      if (matched) {
        chosen = matched;
      } else if (wantKey === 'neodragon') {
        throw new HttpError(422, 'Neodragon은 모바일 NPU 전용 모델로 PC 서버에서는 Wan 2.2 모델을 사용해 주세요.');
      } else {
        throw new HttpError(404, `요청한 영상 모델(${wantKey})이 PC 서버 모델 폴더에 설치되어 있지 않습니다.`);
      }
    }

    if (!chosen) {
      throw new HttpError(
        404,
        '설치된 영상 모델이 없습니다. 모델 폴더(diffusion_models)에 Wan2.2-TI2V-5B GGUF를 배치해 주세요.'
      );
    }

    const resolveOpt = (ref: string | undefined, cats: Array<ModelEntry['category']>, fallback: ModelEntry | null): ModelEntry | null => {
      if (ref && ref.trim()) {
        return resolveModelRef(catalog, ref, cats);
      }
      return fallback;
    };

    const vae = resolveOpt(req.vae, ['vae'], chosen.vae);
    const t5xxl = resolveOpt(req.t5xxl, ['text_encoders'], chosen.t5xxl);
    const llmEncoder = resolveOpt(req.llm_encoder, ['text_encoders', 'llm'], chosen.llmEncoder);
    const highNoise = resolveOpt(req.high_noise_model, ['diffusion_models', 'checkpoints'], chosen.highNoise);
    const clipVision = resolveOpt(req.clip_vision, ['text_encoders'], chosen.clipVision);

    const missing: string[] = [];
    if (chosen.info.modelKey === 'minimax_h3') {
      if (!vae) missing.push('MiniMax-H3 Visual VAE');
      if (!llmEncoder) missing.push('Qwen3-VL 텍스트 인코더');
    } else {
      if (!vae) missing.push(chosen.info.modelKey === 'wan22_5b' ? 'Wan2.2_VAE.safetensors' : 'wan_2.1_vae.safetensors');
      if (!t5xxl && !llmEncoder) missing.push('umt5-xxl 인코더(GGUF/Safetensors)');
    }
    if (missing.length > 0) {
      throw new HttpError(422, `영상 생성에 필요한 구성 파일이 부족합니다: ${missing.join(', ')}`);
    }

    // Ensure sd-server binary exists before creating job
    this.sdBinary();

    const snap16 = (v: unknown, d: number, lo: number, hi: number) => {
      const n = Number(v);
      const clamped = Number.isFinite(n) ? Math.min(hi, Math.max(lo, n)) : d;
      return Math.max(lo, Math.round(clamped / 16) * 16);
    };
    const gpuInfo = this.deps.getGpu?.();
    const vramMb = gpuInfo && gpuInfo.backend !== 'cpu' ? Math.max(0, Number(gpuInfo.vramTotalMb) || 0) : 0;
    const isLowVramOrCpu = Boolean(gpuInfo) && (gpuInfo!.backend === 'cpu' || (vramMb > 0 && vramMb < 6500));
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
    const rawFrames =
      typeof req.video_frames === 'number' && Number.isFinite(req.video_frames)
        ? Math.round(req.video_frames)
        : Math.round((Math.min(8, Math.max(1, Number(req.durationSec) || 3))) * fps) + 1;
    const clampedFrames = Math.min(maxFrames, Math.max(5, rawFrames));
    const frameCount = Math.max(5, Math.floor((clampedFrames - 1) / 4) * 4 + 1);
    const stepsRaw = Number(req.steps);
    const totalSteps = Number.isFinite(stepsRaw) ? Math.min(80, Math.max(4, Math.round(stepsRaw))) : 20;
    const seed = resolveUniqueSdSeed(req.seed, this.lastRandomSeed);
    if (!(Number.isFinite(Number(req.seed)) && Number(req.seed) >= 0)) {
      this.lastRandomSeed = seed;
    }
    const initialWarnings: string[] = [];
    if (isLowVramOrCpu && (width < reqWidth || height < reqHeight || frameCount < rawFrames)) {
      initialWarnings.push(
        `현재 PC GPU 메모리 환경에 맞춰 안전 범위(${width}×${height}, ${frameCount}프레임)로 자동 조정했습니다.`
      );
    } else if (
      vramMb > 0 &&
      vramMb < 11500 &&
      (chosen.info.modelKey === 'wan22_14b' || chosen.info.modelKey === 'minimax_h3')
    ) {
      initialWarnings.push(
        `감지된 VRAM(${(vramMb / 1024).toFixed(1)}GB) 대비 대형 영상 모델입니다. CPU 오프로드와 VAE 타일링으로 실행되며 생성 시간이 길어질 수 있습니다.`
      );
    }

    const id = `vid-${Date.now().toString(36)}-${randomBytes(3).toString('hex')}`;
    const job: VideoJob = {
      id,
      status: 'queued',
      stage: 'queued',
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
      warnings: initialWarnings,
    };
    const rec: VideoJobRecord = {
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
      filePath: null,
    };
    this.videoJobs.set(id, rec);
    this.pruneVideoJobs();
    void this.processVideoJob(rec);
    return job;
  }

  private pruneVideoJobs() {
    if (this.videoJobs.size <= 60) return;
    for (const [id, rec] of this.videoJobs) {
      if (this.videoJobs.size <= 40) break;
      if (rec.job.status === 'done' || rec.job.status === 'error' || rec.job.status === 'cancelled') {
        this.videoJobs.delete(id);
      }
    }
  }

  async cancelVideoJob(id: string): Promise<VideoJob | null> {
    const rec = this.videoJobs.get(id);
    if (!rec) return null;
    const st = rec.job.status;
    if (st === 'done' || st === 'error' || st === 'cancelled') return rec.job;
    rec.cancelled = true;
    if (rec.upstreamJobId && rec.upstreamPort > 0) {
      void httpRequest({
        port: rec.upstreamPort,
        method: 'POST',
        path: `/sdcpp/v1/jobs/${encodeURIComponent(rec.upstreamJobId)}/cancel`,
        body: {},
        timeoutMs: 3000,
      }).catch(() => undefined);
    }
    rec.ac.abort();
    if (st === 'queued') {
      rec.job.status = 'cancelled';
      rec.job.finishedAt = Date.now();
      this.setVideoStage(rec, 'cancelled', 0);
    }
    return rec.job;
  }

  private async processVideoJob(rec: VideoJobRecord): Promise<void> {
    const release = await this.acquire();
    const job = rec.job;
    const cfg = this.deps.getConfig();
    if (rec.cancelled) {
      if (job.status !== 'cancelled') {
        job.status = 'cancelled';
        job.finishedAt = Date.now();
        this.setVideoStage(rec, 'cancelled', 0);
      }
      release();
      return;
    }

    let outcome: 'done' | 'error' | 'cancelled' = 'done';
    try {
      this.current = { kind: 'video', abort: () => rec.ac.abort() };
      job.status = 'running';
      job.startedAt = Date.now();
      const signal = rec.ac.signal;

      // 1) 기존 LLM / SD 프로세스 언로드 (VRAM 상호 배제)
      const videoBundleBytes = [rec.model, rec.highNoise, rec.vae, rec.t5xxl, rec.llmEncoder, rec.clipVision].reduce(
        (sum, entry) => sum + Math.max(0, Number(entry?.sizeBytes) || 0),
        0
      );
      const discardParkedBmoeForVideo = shouldDiscardParkedBmoeForSdSwitch({
        gpu: this.deps.getGpu?.() ?? null,
        requiredSdBytes: videoBundleBytes,
      });
      if (this.llm || this.sd) {
        this.setVideoStage(rec, 'unloading_engines', 4);
        this.clearSdTimer();
        const oldSd = this.sd;
        this.sd = null;
        this.lastSdWarnings = [];
        if (this.llm) {
          await this.unloadLlmForMediaSwitch({ discardParkedBmoe: discardParkedBmoeForVideo });
        } else {
          this.setState('UNLOADING');
        }
        if (oldSd) {
          await this.stopProc(oldSd);
        }
      }
      if (this.parkedBmoe && discardParkedBmoeForVideo) {
        await this.discardParkedBmoeIfPresent('영상 전환 시 VRAM 여유 부족');
      }
      await this.releaseGpuAudioForVram('영상 생성');
      await this.reclaimIdleAuxiliaryForModelLoad(`영상(${rec.model.displayName})`);
      if (signal.aborted) throw new DOMException('Aborted', 'AbortError');

      // 2) sd-server 영상 전용 프로세스 기동
      const { binary, prefix, env } = this.sdBinary();
      const probe = await probeSupportedFlags(binary, prefix, env);
      const basePreset = this.sdPresetFor(rec.model, rec.req.sd);
      const gpu = this.deps.getGpu?.();
      const lowVram = Boolean(gpu && gpu.vramTotalMb > 0 && gpu.vramTotalMb <= 12288);
      const videoPreset: SdPreset = {
        ...basePreset,
        // stable-diffusion.cpp #1284: 비디오 생성 시 --vae-tiling은 GGML_ASSERT 크래시를 유발하므로 자동 제외
        vae_tiling: false,
        offload_to_cpu: basePreset.offload_to_cpu || lowVram,
        clip_on_cpu: basePreset.clip_on_cpu || lowVram,
      };

      this.setVideoStage(rec, 'loading_video', 12);
      this.setState('VIDEO_LOADING');
      const port = await findFreePort();
      const built = buildSdArgs({
        host: '127.0.0.1',
        port,
        diffusionModelPath: rec.model.absolutePath,
        highNoiseDiffusionModelPath: rec.highNoise?.absolutePath,
        vaePath: rec.vae?.absolutePath,
        t5xxlPath: rec.t5xxl?.absolutePath,
        llmEncoderPath: rec.llmEncoder?.absolutePath,
        clipVisionPath: rec.clipVision?.absolutePath,
        gpu: gpu ?? null,
        isVideo: true,
        preset: videoPreset,
        probe,
      });
      job.warnings.push(...built.warnings);
      this.log(`sd-server(영상) 실행 인자: ${built.args.join(' ')}`);

      const proc = this.spawnManaged({
        kind: 'video',
        binary,
        prefixArgs: prefix,
        args: built.args,
        env,
        port,
        key: `video:${job.id}`,
        modelId: rec.model.id,
        modelName: rec.model.displayName,
      });
      this.video = proc;
      rec.upstreamPort = port;
      await this.waitSdServerReady(proc, port, Math.max(cfg.sd_load_timeout_sec, 300) * 1000, signal, '영상 모델');
      if (signal.aborted) throw new DOMException('Aborted', 'AbortError');

      // 3) 지원 출력 포맷(webm 우선, 미지원 시 avi) 확인
      let outputFormat: 'webm' | 'avi' | 'webp' = rec.req.output_format || 'webm';
      try {
        const capRes = await httpRequest({ port, method: 'GET', path: '/sdcpp/v1/capabilities', signal, timeoutMs: 5000 });
        if (capRes.status >= 200 && capRes.status < 300) {
          const capJson = JSON.parse(capRes.text) as { output_formats_by_mode?: { vid_gen?: string[] } };
          const supported = capJson?.output_formats_by_mode?.vid_gen;
          if (Array.isArray(supported) && supported.length > 0 && !supported.includes(outputFormat)) {
            outputFormat = supported.includes('webm') ? 'webm' : supported.includes('avi') ? 'avi' : (supported[0] as 'webm' | 'avi' | 'webp');
          }
        }
      } catch {
        /* 기본값 유지 */
      }

      // 4) POST /sdcpp/v1/vid_gen 제출 및 폴링
      this.setVideoStage(rec, 'generating', 22);
      this.setState('VIDEO_GENERATING');
      const onLine = (line: string) => {
        const m = line.match(/(\d+)\s*\/\s*(\d+)\s*-\s*[\d.]+\s*(?:s\/it|it\/s)/);
        if (m) {
          const step = Number(m[1]);
          const total = Number(m[2]);
          if (total > 0) {
            job.step = step;
            job.totalSteps = total;
            const pct = Math.min(92, Math.max(job.percent, 22 + Math.round((step / total) * 68)));
            this.setVideoStage(rec, 'generating', pct, `영상 샘플링 중 (${step}/${total})`);
          }
        }
        if (/vid_gen|video|sampl|decode|completed|\[W\]|\[E\]/i.test(line)) {
          this.log(`sd-server(영상): ${line}`);
        }
      };
      proc.lineListeners.add(onLine);

      try {
        const cfgScale = typeof rec.req.cfg_scale === 'number' && Number.isFinite(rec.req.cfg_scale) ? rec.req.cfg_scale : 5.0;
        const flowShift = typeof rec.req.flow_shift === 'number' && Number.isFinite(rec.req.flow_shift) ? rec.req.flow_shift : 3.0;
        const vidGuidance = buildSdcppGuidance({
          cfgScale,
          hasInputImage: Boolean(rec.req.init_image),
          imgCfg:
            typeof (rec.req as { img_cfg?: number }).img_cfg === 'number'
              ? (rec.req as { img_cfg?: number }).img_cfg
              : undefined,
        });
        const body: Record<string, unknown> = {
          prompt: rec.req.prompt,
          negative_prompt: rec.req.negative_prompt || '',
          width: job.width,
          height: job.height,
          seed: job.seed,
          video_frames: job.frameCount,
          fps: job.fps,
          sample_params: {
            scheduler: 'discrete',
            sample_method: 'euler',
            sample_steps: job.totalSteps,
            flow_shift: flowShift,
            guidance: vidGuidance,
          },
          vae_tiling_params: {
            enabled: true,
            temporal_tiling: true,
            target_overlap: 0.5,
            extra_tiling_args: 'temporal_decode_frames=1',
          },
          preview: 'none',
          output_format: outputFormat,
          output_compression: 90,
        };
        if (rec.req.init_image) {
          body.init_image = String(rec.req.init_image).replace(/^data:image\/[a-zA-Z0-9+.-]+;base64,/i, '');
        }

        const submitRes = await httpRequest({ port, method: 'POST', path: '/sdcpp/v1/vid_gen', body, signal, timeoutMs: 30000 });
        if (submitRes.status < 200 || submitRes.status >= 300) {
          throw new Error(`영상 생성 서버 오류(${submitRes.status}): ${submitRes.text.slice(0, 300)}`);
        }
        const submitJson = JSON.parse(submitRes.text) as { id?: string; poll_url?: string };
        const upstreamId = (submitJson.id || '').trim();
        if (!upstreamId) throw new Error('sd-server가 영상 작업 ID를 반환하지 않았습니다.');
        rec.upstreamJobId = upstreamId;
        const pollPath = (submitJson.poll_url || `/sdcpp/v1/jobs/${encodeURIComponent(upstreamId)}`).trim();

        for (;;) {
          if (signal.aborted) throw new DOMException('Aborted', 'AbortError');
          if (proc.exited) throw new Error(`영상 생성 프로세스가 예기치 않게 종료되었습니다.\n${this.tail(proc)}`);
          const pollRes = await httpRequest({ port, method: 'GET', path: pollPath, signal, timeoutMs: 25000 });
          if (pollRes.status < 200 || pollRes.status >= 300) {
            throw new Error(`영상 작업 상태 조회 실패(${pollRes.status}): ${pollRes.text.slice(0, 240)}`);
          }
          const polled = JSON.parse(pollRes.text) as {
            status?: string;
            preview?: { step?: number; total_steps?: number };
            result?: {
              output_format?: string;
              mime_type?: string;
              fps?: number;
              frame_count?: number;
              b64_json?: string;
            } | null;
            error?: { message?: string } | null;
          };

          if (polled.preview && typeof polled.preview.step === 'number' && polled.preview.total_steps) {
            job.step = polled.preview.step;
            job.totalSteps = polled.preview.total_steps;
            const pct = Math.min(92, 22 + Math.round((job.step / job.totalSteps) * 68));
            this.setVideoStage(rec, 'generating', pct, `영상 샘플링 중 (${job.step}/${job.totalSteps})`);
          }

          if (polled.status === 'completed') {
            const b64 = polled.result?.b64_json || '';
            if (!b64) throw new Error('영상 생성 결과가 비어 있습니다.');
            this.setVideoStage(rec, 'encoding', 95);
            const buf = Buffer.from(b64.replace(/^data:[^;]+;base64,/i, ''), 'base64');
            let ext = '.webm';
            let mimeType = polled.result?.mime_type || 'video/webm';
            if (buf.length >= 4 && buf[0] === 0x1a && buf[1] === 0x45 && buf[2] === 0xdf && buf[3] === 0xa3) {
              ext = '.webm';
              mimeType = 'video/webm';
            } else if (buf.length >= 12 && buf.subarray(4, 8).toString('ascii') === 'ftyp') {
              ext = '.mp4';
              mimeType = 'video/mp4';
            } else if (buf.length >= 12 && buf.subarray(0, 4).toString('ascii') === 'RIFF' && buf.subarray(8, 12).toString('ascii') === 'AVI ') {
              ext = '.avi';
              mimeType = 'video/x-msvideo';
            } else if (polled.result?.output_format === 'webp') {
              ext = '.webp';
              mimeType = 'image/webp';
            }
            await fsp.mkdir(cfg.outputs_dir, { recursive: true });
            const stamp = new Date().toISOString().replace(/[-:T]/g, '').slice(0, 14);
            const file = `rona-vid-${stamp}-${job.id.slice(-6)}${ext}`;
            const full = path.join(cfg.outputs_dir, file);
            if (polled.result?.fps && polled.result.fps > 0) job.fps = polled.result.fps;
            if (polled.result?.frame_count && polled.result.frame_count > 0) job.frameCount = polled.result.frame_count;
            job.durationSec = Number((job.frameCount / Math.max(1, job.fps)).toFixed(2));
            const videoMetaJson = JSON.stringify(
              {
                mediaType: 'video',
                mimeType,
                prompt: rec.req.prompt,
                negative_prompt: rec.req.negative_prompt || '',
                seed: job.seed,
                width: job.width,
                height: job.height,
                fps: job.fps,
                frameCount: job.frameCount,
                durationSec: job.durationSec,
                steps: job.totalSteps,
                model: rec.model.displayName,
                createdAt: new Date().toISOString(),
              },
              null,
              2
            );
            await Promise.all([
              fsp.writeFile(full, buf),
              fsp.writeFile(`${full}.json`, videoMetaJson, 'utf8'),
            ]);
            rec.filePath = full;
            job.outputFile = file;
            job.outputUrl = `/outputs/${encodeURIComponent(file)}`;
            job.mimeType = mimeType;
            job.step = job.totalSteps;
            break;
          }
          if (polled.status === 'cancelled') {
            throw new DOMException('Aborted', 'AbortError');
          }
          if (polled.status === 'failed') {
            throw new Error(polled.error?.message || '영상 생성에 실패했습니다.');
          }
          await sleep(400);
        }
      } finally {
        proc.lineListeners.delete(onLine);
      }
    } catch (err) {
      const aborted = rec.cancelled || (err instanceof DOMException && err.name === 'AbortError') || rec.ac.signal.aborted;
      if (aborted) {
        outcome = 'cancelled';
      } else {
        outcome = 'error';
        job.error = err instanceof Error ? err.message : String(err);
        this.log(`영상 작업 실패: ${job.error}`);
      }
    } finally {
      // 5) 성공·실패·취소와 관계없이 영상 프로세스 즉시 종료 및 VRAM 해제
      try {
        if (this.video) {
          this.setVideoStage(rec, 'cleanup', 98);
          this.setState('UNLOADING');
          const proc = this.video;
          this.video = null;
          await this.stopProc(proc);
        }
      } catch (e) {
        this.log(`영상 프로세스 정리 중 오류: ${e instanceof Error ? e.message : String(e)}`);
      }
      try {
        job.status = outcome;
        job.finishedAt = Date.now();
        if (job.startedAt) job.elapsedMs = job.finishedAt - job.startedAt;
        if (outcome === 'done') this.setVideoStage(rec, 'done', 100);
        else if (outcome === 'error') this.setVideoStage(rec, 'error', job.percent);
        else this.setVideoStage(rec, 'cancelled', job.percent);
        this.current = null;
        this.setState('IDLE');
        if (this.parkedBmoe && !this.parkedBmoe.exited) {
          this.scheduleParkedBmoeIdle();
        }
      } finally {
        release();
      }
    }
  }

  /** PNG, JPEG, WebP, BMP, GIF 매직 바이트 사전 검증 */
  private isSupportedImageMagicBytes(buf: Buffer): boolean {
    if (buf.length < 12) return false;
    // PNG: 89 50 4E 47 0D 0A 1A 0A
    if (
      buf[0] === 0x89 &&
      buf[1] === 0x50 &&
      buf[2] === 0x4e &&
      buf[3] === 0x47 &&
      buf[4] === 0x0d &&
      buf[5] === 0x0a &&
      buf[6] === 0x1a &&
      buf[7] === 0x0a
    ) {
      return true;
    }
    // JPEG: FF D8 FF
    if (buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff) {
      return true;
    }
    // WebP: RIFF....WEBP
    if (
      buf[0] === 0x52 &&
      buf[1] === 0x49 &&
      buf[2] === 0x46 &&
      buf[3] === 0x46 &&
      buf[8] === 0x57 &&
      buf[9] === 0x45 &&
      buf[10] === 0x42 &&
      buf[11] === 0x50
    ) {
      return true;
    }
    // BMP: 'BM'
    if (buf[0] === 0x42 && buf[1] === 0x4d) {
      return true;
    }
    // GIF: 'GIF87a' or 'GIF89a'
    if (
      buf[0] === 0x47 &&
      buf[1] === 0x49 &&
      buf[2] === 0x46 &&
      buf[3] === 0x38 &&
      (buf[4] === 0x37 || buf[4] === 0x39) &&
      buf[5] === 0x61
    ) {
      return true;
    }
    return false;
  }

  /** PC CUDA sd-cli(-M upscale) 우선 경로로 이미지를 실제 배율(2x·4x) 업스케일합니다. */
  async upscaleImage(req: SdUpscaleRequest, outerSignal?: AbortSignal): Promise<SdUpscaleResult> {
    const rawImg = (req.image || '').trim();
    if (!rawImg) throw new HttpError(400, '업스케일할 원본 이미지(image)가 필요합니다.');
    if (/^(?:blob:|https?:\/\/)/i.test(rawImg)) {
      throw new HttpError(
        400,
        '업스케일 입력은 blob: 또는 http(s):// 주소가 아니라 data:image/... 또는 Base64 이미지 데이터여야 합니다.'
      );
    }
    const commaIdx = rawImg.indexOf(',');
    const imgB64 = (commaIdx >= 0 ? rawImg.slice(commaIdx + 1) : rawImg).trim();
    const imgBuf = Buffer.from(imgB64, 'base64');
    if (imgBuf.length < 16 || !this.isSupportedImageMagicBytes(imgBuf)) {
      throw new HttpError(
        400,
        '업스케일할 이미지 데이터가 올바르지 않거나 지원하지 않는 이미지 형식(PNG/JPEG/WebP/BMP/GIF)입니다.'
      );
    }
    const inDims = readImageBufferDimensions(imgBuf);

    this.abortPreloadIfActive();
    const release = await this.acquire();
    const ac = new AbortController();
    const onOuterAbort = () => ac.abort();
    const startedAt = Date.now();
    const cfg = this.deps.getConfig();
    let reusedExistingSd = false;
    let builtWarnings: string[] = [];
    let stagedUpscalersDir: string | null = null;
    let cliTmpDir: string | null = null;
    let activeCliProc: ChildProcess | null = null;

    try {
      if (outerSignal) {
        if (outerSignal.aborted) ac.abort();
        else outerSignal.addEventListener('abort', onOuterAbort, { once: true });
      }
      const catalog = this.deps.getCatalog();
      const upscalerRef = (req.upscaler_model || '').trim();
      const upscalerEntry = upscalerRef
        ? resolveModelRef(catalog, upscalerRef, ['upscalers'])
        : catalog.models.find((m) => m.category === 'upscalers') ?? null;
      const upscalerMount = await this.prepareHiresUpscalersDir(
        catalog,
        cfg.runtime_dir,
        upscalerEntry?.id || upscalerRef || undefined
      );
      stagedUpscalersDir = upscalerMount.stagedDir;

      this.current = {
        kind: 'sd',
        abort: () => {
          ac.abort();
          if (activeCliProc && activeCliProc.exitCode === null) {
            try {
              activeCliProc.kill('SIGTERM');
            } catch {
              /* ignore */
            }
          }
        },
      };
      if (this.llm) {
        await this.unloadLlmForMediaSwitch();
      }
      await this.releaseGpuAudioForVram('이미지 업스케일');
      if (ac.signal.aborted) throw new DOMException('Aborted', 'AbortError');

      const wantStem = upscalerEntry
        ? stripFileExt(upscalerEntry.filename)
        : upscalerRef
          ? stripFileExt(upscalerRef)
          : '';
      const wantFile = upscalerEntry?.filename || upscalerRef;
      let resolvedUpscalerName = wantStem || wantFile;
      const requestedFactor =
        typeof req.upscale_factor === 'number' && Number.isFinite(req.upscale_factor) && req.upscale_factor > 0
          ? req.upscale_factor
          : 2;
      const nativeScale = inferUpscalerNativeScale(resolvedUpscalerName || wantFile);
      const repeats =
        typeof req.repeats === 'number' && Number.isFinite(req.repeats)
          ? Math.max(1, Math.min(4, Math.round(req.repeats)))
          : nativeScale === 2 && requestedFactor >= 4
            ? Math.max(1, Math.min(4, Math.round(requestedFactor / 2)))
            : 1;
      const requestedTileSize =
        typeof req.tile_size === 'number' && Number.isFinite(req.tile_size) && req.tile_size > 0
          ? Math.max(64, Math.min(512, Math.round(req.tile_size)))
          : 256;

      // 1) 원본 stable-diffusion.cpp sd-server는 단독 /sdcpp/v1/upscale 및 --upscale-model을 지원하지 않거나 무시하므로
      //    같은 디렉터리의 sd-cli -M upscale --upscale-model <모델경로> 경로를 최우선 실행합니다.
      const sdCli = this.sdCliBinary();
      if (sdCli) {
        if (!upscalerEntry || !existsSync(upscalerEntry.absolutePath)) {
          throw new HttpError(
            404,
            upscalerRef
              ? `요청한 업스케일 모델을 찾을 수 없습니다: ${upscalerRef}`
              : '사용할 수 있는 업스케일 모델(RealESRGAN 등)이 설치되어 있지 않습니다.'
          );
        }

        const gpu = this.deps.getGpu?.() ?? null;
        const vramTotalMb = gpu && gpu.backend !== 'cpu' ? gpu.vramTotalMb : 0;
        const vramFreeMb = gpu && gpu.backend !== 'cpu' ? gpu.vramFreeMb : 0;

        // 9.7GB급 DiT 등 대형 이미지 모델이 VRAM을 점유 중이면 업스케일 OOM 방지를 위해 안전하게 해제
        if (this.sd && !this.sd.exited) {
          const loadedModel = catalog.models.find((m) => m.id === this.sd?.modelId);
          const loadedBytes = loadedModel?.sizeBytes ?? 0;
          const shouldUnloadResidentSd =
            loadedBytes >= 2.5 * 1024 * 1024 * 1024 ||
            (vramTotalMb > 0 && vramTotalMb <= 12288) ||
            (vramFreeMb > 0 && vramFreeMb < 4096);
          if (shouldUnloadResidentSd) {
            this.log(
              `업스케일 OOM 방지를 위해 상주 이미지 모델(${this.sd.modelName})을 먼저 해제합니다.`
            );
            this.clearSdTimer();
            this.setState('UNLOADING');
            const oldSd = this.sd;
            this.sd = null;
            await this.stopProc(oldSd);
          }
        }

        if (ac.signal.aborted) throw new DOMException('Aborted', 'AbortError');
        this.setState('SD_GENERATING');

        cliTmpDir = await fsp.mkdtemp(path.join(os.tmpdir(), 'rona-sd-upscale-'));
        const inExt = detectImageBufferExt(imgBuf);
        const inPath = path.join(cliTmpDir, `input.${inExt}`);
        const outPath = path.join(cliTmpDir, 'output.png');
        await fsp.writeFile(inPath, imgBuf);

        const initialTileSize =
          (vramTotalMb > 0 && vramTotalMb <= 9000 && requestedFactor >= 4) ||
          (vramFreeMb > 0 && vramFreeMb < 3500)
            ? Math.min(requestedTileSize, 128)
            : requestedTileSize;

        const cliHelpProbe = await probeSupportedFlags(sdCli.binary, sdCli.prefix, sdCli.env).catch(
          (): HelpProbe => ({ flags: new Set<string>(), text: '', ok: false })
        );
        if (ac.signal.aborted) throw new DOMException('Aborted', 'AbortError');

        const runCliUpscaleOnce = async (
          tileSz: number,
          backendOverride?: 'cpu' | 'cuda'
        ): Promise<{ code: number; stderr: string; stdout: string }> => {
          const cliArgs = buildSdCliUpscaleArgs({
            prefix: sdCli.prefix,
            upscalerModelPath: normalizeFsPath(upscalerEntry.absolutePath),
            inputPath: inPath,
            outputPath: outPath,
            repeats,
            tileSize: tileSz,
            backend: backendOverride,
            useGpu: gpu?.backend !== 'cpu' && backendOverride !== 'cpu',
            supportedFlags: cliHelpProbe.flags,
            helpOk: cliHelpProbe.ok,
          });
          this.log(`sd-cli 업스케일 실행: ${sdCli.binary} ${cliArgs.join(' ')}`);
          return await new Promise((resolve, reject) => {
            const child = spawn(sdCli.binary, cliArgs, {
              cwd: path.dirname(sdCli.binary),
              env: sdCli.env,
              windowsHide: true,
              stdio: ['ignore', 'pipe', 'pipe'],
            });
            activeCliProc = child;
            let stdoutTail = '';
            let stderrTail = '';
            const capturedErrorLines: string[] = [];
            const captureErrorLinesFromChunk = (chunkText: string) => {
              for (const rawLine of chunkText.replace(/\r\n/g, '\n').replace(/\r/g, '\n').split('\n')) {
                const trimmed = rawLine.trim();
                if (trimmed && SD_CLI_ERROR_LINE_RE.test(trimmed)) {
                  if (capturedErrorLines.length < 40 && capturedErrorLines[capturedErrorLines.length - 1] !== trimmed) {
                    capturedErrorLines.push(trimmed);
                  }
                }
              }
            };
            const timer = setTimeout(() => {
              try {
                child.kill('SIGTERM');
              } catch {
                /* ignore */
              }
            }, 300_000);
            const onAbort = () => {
              try {
                child.kill('SIGTERM');
              } catch {
                /* ignore */
              }
            };
            ac.signal.addEventListener('abort', onAbort, { once: true });
            child.stdout?.on('data', (chunk: Buffer | string) => {
              const str = String(chunk);
              captureErrorLinesFromChunk(str);
              stdoutTail = appendRollingTail(stdoutTail, str);
            });
            child.stderr?.on('data', (chunk: Buffer | string) => {
              const str = String(chunk);
              captureErrorLinesFromChunk(str);
              stderrTail = appendRollingTail(stderrTail, str);
            });
            child.on('error', (err) => {
              clearTimeout(timer);
              ac.signal.removeEventListener('abort', onAbort);
              if (activeCliProc === child) activeCliProc = null;
              reject(err);
            });
            child.on('close', (code) => {
              clearTimeout(timer);
              ac.signal.removeEventListener('abort', onAbort);
              if (activeCliProc === child) activeCliProc = null;
              const mergedStderr =
                capturedErrorLines.length > 0 && !SD_CLI_ERROR_LINE_RE.test(stderrTail)
                  ? `${stderrTail}\n${capturedErrorLines.join('\n')}`
                  : stderrTail;
              resolve({ code: code ?? 1, stderr: mergedStderr, stdout: stdoutTail });
            });
          });
        };

        let cliRun = await runCliUpscaleOnce(initialTileSize);
        if (ac.signal.aborted) throw new DOMException('Aborted', 'AbortError');
        if (cliRun.code !== 0 || !existsSync(outPath)) {
          const retryableErr = isSdCliUpscaleRetryableError(cliRun.stderr, cliRun.stdout);
          const firstBrief = extractSdCliErrorDetail(cliRun.stderr, cliRun.stdout, 240);
          if (retryableErr || initialTileSize > 64) {
            if (this.sd && !this.sd.exited) {
              this.clearSdTimer();
              const oldSd = this.sd;
              this.sd = null;
              await this.stopProc(oldSd);
            }
            const retryTile = Math.min(64, initialTileSize);
            this.log(`sd-cli 업스케일 재시도(저메모리 타일 ${retryTile}): ${firstBrief}`);
            await fsp.rm(outPath, { force: true }).catch(() => undefined);
            cliRun = await runCliUpscaleOnce(retryTile);
            if (ac.signal.aborted) throw new DOMException('Aborted', 'AbortError');
          }
        }

        const canCpuFallback =
          gpu?.backend !== 'cpu' && (!cliHelpProbe.ok || cliHelpProbe.flags.has('--backend'));
        if ((cliRun.code !== 0 || !existsSync(outPath)) && canCpuFallback) {
          const secondBrief = extractSdCliErrorDetail(cliRun.stderr, cliRun.stdout, 240);
          this.log(`sd-cli CUDA 업스케일 실패 — CPU 안전 폴백(--backend cpu, 타일 64)으로 재시도합니다: ${secondBrief}`);
          await fsp.rm(outPath, { force: true }).catch(() => undefined);
          cliRun = await runCliUpscaleOnce(64, 'cpu');
          if (ac.signal.aborted) throw new DOMException('Aborted', 'AbortError');
        }

        if (cliRun.code !== 0 || !existsSync(outPath)) {
          const detail = extractSdCliErrorDetail(cliRun.stderr, cliRun.stdout, 400);
          throw new HttpError(
            502,
            detail
              ? `PC 업스케일(sd-cli) 실행에 실패했습니다 (종료 코드 ${cliRun.code}): ${detail}`
              : `PC 업스케일(sd-cli) 실행에 실패했습니다 (종료 코드 ${cliRun.code}).`
          );
        }

        const outBuf = await fsp.readFile(outPath);
        if (outBuf.length < 32) {
          throw new HttpError(502, '업스케일 출력 이미지 파일이 비어 있습니다.');
        }
        const outDims = readImageBufferDimensions(outBuf);
        if (!outDims || outDims.width <= 0 || outDims.height <= 0) {
          throw new HttpError(502, '업스케일 출력 이미지의 해상도를 확인할 수 없습니다.');
        }
        if (inDims && inDims.width > 0 && inDims.height > 0) {
          const minExpectedW = Math.max(inDims.width + 1, Math.round(inDims.width * requestedFactor * 0.98));
          const minExpectedH = Math.max(inDims.height + 1, Math.round(inDims.height * requestedFactor * 0.98));
          if (outDims.width < minExpectedW || outDims.height < minExpectedH) {
            throw new HttpError(
              502,
              `업스케일 결과 해상도(${outDims.width}×${outDims.height})가 요청 배율(×${requestedFactor}, 예상 최소 ${minExpectedW}×${minExpectedH})과 일치하지 않습니다.`
            );
          }
        }

        const outB64 = outBuf.toString('base64');
        this.log(
          `sd-cli 업스케일 완료: ${inDims ? `${inDims.width}×${inDims.height} → ` : ''}${outDims.width}×${outDims.height} (${upscalerEntry.displayName})`
        );
        return {
          ok: true,
          b64_json: outB64,
          dataUrl: `data:image/png;base64,${outB64}`,
          mimeType: 'image/png',
          width: outDims.width,
          height: outDims.height,
          model: upscalerEntry.displayName,
          elapsedMs: Date.now() - startedAt,
          warnings: builtWarnings,
        };
      }

      // 2) sd-cli가 없는 환경(사용자 지정 서버·테스트 모의 환경)에서만 기존 sd-server /sdcpp/v1/upscale 폴백 사용
      if (this.sd && !this.sd.exited) {
        let capsUpscalers: Array<{ name: string; model?: boolean }> = [];
        try {
          const capRes = await httpRequest({
            port: this.sd.port,
            method: 'GET',
            path: '/sdcpp/v1/capabilities',
            signal: ac.signal,
            timeoutMs: 3000,
          });
          if (capRes.status >= 200 && capRes.status < 300) {
            const capJson = JSON.parse(capRes.text) as { upscalers?: unknown };
            if (Array.isArray(capJson?.upscalers)) {
              capsUpscalers = capJson.upscalers
                .map((item) => {
                  if (typeof item === 'string') return { name: item.trim(), model: true };
                  if (item && typeof item === 'object') {
                    const obj = item as { name?: unknown; model?: unknown; image_upscale?: unknown };
                    const isRealModel = obj.model !== false && obj.image_upscale !== false;
                    return {
                      name: typeof obj.name === 'string' ? obj.name.trim() : '',
                      model: isRealModel,
                    };
                  }
                  return { name: '', model: false };
                })
                .filter((u) => Boolean(u.name) && u.model !== false && !isNonModelCapabilityUpscalerName(u.name));
            }
          }
        } catch {
          capsUpscalers = [];
        }

        const modelCapsUpscalers = capsUpscalers.filter((u) => u.model !== false);
        const capMatch = wantStem
          ? modelCapsUpscalers.find(
              (u) =>
                u.name.toLowerCase() === wantStem.toLowerCase() ||
                u.name.toLowerCase() === wantFile.toLowerCase() ||
                stripFileExt(u.name).toLowerCase() === wantStem.toLowerCase()
            )
          : modelCapsUpscalers[0];

        const mountedDir = this.sd.hiresUpscalersDir || '';
        const hasMountedInDir = Boolean(
          mountedDir &&
            existsSync(mountedDir) &&
            (upscalerEntry
              ? existsSync(path.join(mountedDir, upscalerEntry.filename)) ||
                upscalerMount.entries.some(
                  (e) =>
                    e.entry.id === upscalerEntry.id &&
                    existsSync(path.join(mountedDir, e.fileName))
                )
              : upscalerMount.entries.some((e) => existsSync(path.join(mountedDir, e.fileName))))
        );
        const hasMatchingUpscaleArg = Boolean(
          upscalerEntry &&
            this.sd.args.some(
              (a, idx) =>
                a === '--upscale-model' &&
                idx + 1 < this.sd!.args.length &&
                normalizeFsPath(this.sd!.args[idx + 1]).toLowerCase() ===
                  normalizeFsPath(upscalerEntry.absolutePath).toLowerCase()
            )
        );

        if (capMatch || hasMountedInDir || hasMatchingUpscaleArg) {
          reusedExistingSd = true;
          this.clearSdTimer();
          if (capMatch?.name) resolvedUpscalerName = capMatch.name;
          this.log(
            `실행 중인 sd-server(PID=${this.sd.pid}, 포트=${this.sd.port})를 유지한 채 단독 업스케일을 실행합니다 (${resolvedUpscalerName || '기본 업스케일러'}).`
          );
        }
      }

      if (!reusedExistingSd) {
        const { binary, prefix, env } = this.sdBinary();
        const probe = await probeSupportedFlags(binary, prefix, env);
        const preset = sanitizeSdPreset(req.sd, this.deps.getPresets().sd_default);
        const argInput = {
          host: '127.0.0.1',
          port: 0,
          upscalerModelPath: upscalerEntry?.absolutePath,
          hiresUpscalersDir: upscalerMount.dir || undefined,
          gpu: this.deps.getGpu?.() ?? null,
          preset,
          probe,
        };
        const builtKey = buildSdArgs(argInput);
        builtWarnings = builtKey.warnings;
        const key = createHash('sha1').update(`upscale:${JSON.stringify(builtKey.args)}`).digest('hex');

        if (!this.sd || this.sd.exited || this.sd.key !== key) {
          if (this.sd) {
            this.clearSdTimer();
            this.setState('UNLOADING');
            const oldSd = this.sd;
            this.sd = null;
            await this.stopProc(oldSd);
          }
          this.setState('SD_LOADING');
          const port = await findFreePort();
          const launchArgs = replaceArgFlagValue(builtKey.args, '--listen-port', String(port));
          this.log(`sd-server 업스케일 실행 인자: ${launchArgs.join(' ')}`);
          const proc = this.spawnManaged({
            kind: 'sd',
            binary,
            prefixArgs: prefix,
            args: launchArgs,
            env,
            port,
            key,
            modelId: upscalerEntry?.id || 'upscaler',
            modelName: upscalerEntry?.displayName || upscalerRef || 'upscaler',
          });
          proc.hiresUpscalersDir = upscalerMount.dir;
          proc.stagedUpscalersDir = upscalerMount.stagedDir;
          this.sd = proc;
          try {
            await this.waitSdServerReady(proc, port, cfg.sd_load_timeout_sec * 1000, ac.signal, '업스케일 엔진');
          } catch (err) {
            await this.stopProc(proc);
            if (this.sd === proc) this.sd = null;
            throw err;
          }
        }
      }

      const sdProc = this.sd as ManagedProc;
      this.setState('SD_GENERATING');
      const payload: Record<string, unknown> = {
        image: imgB64,
        upscaler: resolvedUpscalerName || '',
        repeats,
        tile_size: requestedTileSize,
        output_format: 'png',
        output_compression: SD_FAST_LOSSLESS_PNG_COMPRESSION,
        upscale_factor: requestedFactor,
      };
      if (wantFile) {
        payload.upscaler_model = wantFile;
      }

      const upRes = await httpRequest({
        port: sdProc.port,
        method: 'POST',
        path: '/sdcpp/v1/upscale',
        body: payload,
        signal: ac.signal,
        timeoutMs: 300_000,
      });
      if (upRes.status < 200 || upRes.status >= 300) {
        const detail = upRes.text.trim().slice(0, 240);
        throw new HttpError(
          upRes.status,
          detail
            ? `PC 업스케일 요청 실패(${describeHttpStatusKo(upRes.status)}): ${detail}`
            : `PC 업스케일 요청 실패: ${describeHttpStatusKo(upRes.status)}.`
        );
      }
      let parsed = JSON.parse(upRes.text) as Record<string, unknown>;
      const jobId = String(parsed.job_id || parsed.id || '').trim();
      if (jobId) {
        const pollPath = String(parsed.poll_url || `/sdcpp/v1/jobs/${encodeURIComponent(jobId)}`);
        for (;;) {
          if (ac.signal.aborted) throw new DOMException('Aborted', 'AbortError');
          const pollRes = await httpRequest({ port: sdProc.port, method: 'GET', path: pollPath, signal: ac.signal, timeoutMs: 15_000 });
          if (pollRes.status < 200 || pollRes.status >= 300) {
            throw new HttpError(pollRes.status, `업스케일 상태 조회 실패: ${describeHttpStatusKo(pollRes.status)}.`);
          }
          parsed = JSON.parse(pollRes.text) as Record<string, unknown>;
          const st = String(parsed.status || '').toLowerCase();
          if (st === 'completed' || st === 'done' || st === 'succeeded') break;
          if (st === 'failed' || st === 'error' || st === 'cancelled') {
            throw new HttpError(500, 'PC 업스케일 작업이 실패했습니다.');
          }
          await new Promise((r) => setTimeout(r, 300));
        }
      }

      const resultObj = parsed.result && typeof parsed.result === 'object' ? (parsed.result as Record<string, unknown>) : null;
      const imgsArr = Array.isArray(resultObj?.images) ? (resultObj.images as Array<Record<string, unknown>>) : [];
      const dataArr = Array.isArray(parsed.data) ? (parsed.data as Array<Record<string, unknown>>) : [];
      const b64 = String(
        resultObj?.b64_json ||
          imgsArr[0]?.b64_json ||
          parsed.b64_json ||
          dataArr[0]?.b64_json ||
          ''
      ).trim();
      if (!b64) {
        throw new HttpError(502, '업스케일 결과 이미지 데이터를 받지 못했습니다.');
      }

      const outBuf = Buffer.from(b64, 'base64');
      const actualOutDims = readImageBufferDimensions(outBuf);
      const outW = actualOutDims?.width ?? (typeof parsed.width === 'number' ? parsed.width : undefined);
      const outH = actualOutDims?.height ?? (typeof parsed.height === 'number' ? parsed.height : undefined);
      if (inDims && inDims.width > 0 && inDims.height > 0 && outW && outH) {
        const minExpectedW = Math.max(inDims.width + 1, Math.round(inDims.width * requestedFactor * 0.98));
        const minExpectedH = Math.max(inDims.height + 1, Math.round(inDims.height * requestedFactor * 0.98));
        if (outW < minExpectedW || outH < minExpectedH) {
          throw new HttpError(
            502,
            `업스케일 결과 해상도(${outW}×${outH})가 요청 배율(×${requestedFactor}, 예상 최소 ${minExpectedW}×${minExpectedH})과 일치하지 않습니다.`
          );
        }
      }

      return {
        ok: true,
        b64_json: b64,
        dataUrl: `data:image/png;base64,${b64}`,
        mimeType: 'image/png',
        width: outW,
        height: outH,
        model: upscalerEntry?.displayName || upscalerRef || 'sd-server-upscale',
        elapsedMs: Date.now() - startedAt,
        warnings: builtWarnings,
      };
    } finally {
      try {
        outerSignal?.removeEventListener('abort', onOuterAbort);
        if (cliTmpDir) {
          await fsp.rm(cliTmpDir, { recursive: true, force: true }).catch(() => undefined);
        }
        if (this.sd && cfg.sd_unload_grace_sec <= 0 && !reusedExistingSd) {
          const proc = this.sd;
          this.sd = null;
          await this.stopProc(proc).catch(() => undefined);
        } else if (this.sd && cfg.sd_unload_grace_sec > 0) {
          this.clearSdTimer();
          this.sdResidentUntil = Date.now() + cfg.sd_unload_grace_sec * 1000;
          this.sdTimer = setTimeout(() => void this.sdGraceUnload(), cfg.sd_unload_grace_sec * 1000);
        }
        if (stagedUpscalersDir !== null) {
          await this.pruneStagedPoolDirs(cfg.runtime_dir, 2);
        }
        this.current = null;
        this.setState('IDLE');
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
  async resetBmoePlan(): Promise<{
    ok: boolean;
    clearedPaths: string[];
    stoppedRunningBmoe: boolean;
    dataDir: string;
  }> {
    const work = this.getActiveWorkStatus();
    if (work.llmBusy) {
      throw new HttpError(
        409,
        '현재 AI 대화 응답을 처리 중입니다. 응답이 끝난 뒤 플랜 재측정을 실행해 주세요.',
        'ENGINE_BUSY'
      );
    }
    const release = await this.acquire();
    try {
      let stoppedRunningBmoe = false;
      if (this.llm && !this.llm.exited && this.llm.engineKind === 'bmoe') {
        this.clearIdleTimer();
        this.setState('UNLOADING');
        const old = this.llm;
        this.llm = null;
        await this.stopProc(old);
        this.setState('IDLE');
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
      const msg = `[rona] BigMoeOnEdge 플랜 캐시 초기화 (${cleared.clearedPaths.length}개 항목 정리)`;
      this.log(msg);
      this.pushLlmLog(msg);
      return {
        ok: true,
        clearedPaths: cleared.clearedPaths,
        stoppedRunningBmoe,
        dataDir: cleared.dataDir,
      };
    } finally {
      release();
    }
  }

  /** 실시간 LLM 엔진(stdout/stderr 링버퍼) 로그를 반환합니다. */
  getLlmLogs(limit = 120): {
    running: boolean;
    engineKind: ActiveLlmEngineKind;
    engineMode: LlmEngineMode;
    activeBackend: string;
    routingReason: string;
    modelName: string;
    pid: number;
    lines: string[];
  } {
    const safeLimit = Math.min(400, Math.max(10, Math.round(limit || 120)));
    const llm = this.llm && !this.llm.exited ? this.llm : null;
    const cfg = this.deps.getConfig();
    const presets = this.deps.getPresets();
    const engineMode: LlmEngineMode = presets.llm_default.llm_engine ?? cfg.llm_engine ?? 'auto';
    const lines = (llm ? llm.logs : this.lastLlmLogs).tail(safeLimit);
    return {
      running: Boolean(llm),
      engineKind: llm?.engineKind ?? this.lastLlmEngineKind,
      engineMode,
      activeBackend: llm ? this.lastLlmActiveBackend : '',
      routingReason: llm ? this.lastLlmRoutingReason : '',
      modelName: llm?.modelName ?? '',
      pid: llm?.pid ?? 0,
      lines,
    };
  }

  /** 실시간 SD 엔진(stdout/stderr 링버퍼) 로그를 반환합니다. */
  getSdLogs(limit = 120): {
    running: boolean;
    modelName: string;
    pid: number;
    lines: string[];
  } {
    const safeLimit = Math.min(400, Math.max(10, Math.round(limit || 120)));
    const sd = this.sd && !this.sd.exited ? this.sd : null;
    const lines = (sd ? sd.logs : this.lastSdLogs).tail(safeLimit);
    return {
      running: Boolean(sd),
      modelName: sd?.modelName ?? '',
      pid: sd?.pid ?? 0,
      lines,
    };
  }

  /** 진행 중인 작업을 중단하고 LLM·대기 BMoE·SD·영상 프로세스를 모두 종료합니다. */
  async unloadAll(opts?: { timeoutMs?: number }): Promise<void> {
    this.abortPreloadIfActive();
    this.current?.abort();
    for (const r of this.jobs.values()) {
      if (r.job.status === 'queued' || r.job.status === 'running') {
        r.cancelled = true;
        try {
          r.ac.abort();
        } catch {
          /* 무시 */
        }
      }
    }
    for (const r of this.videoJobs.values()) {
      if (r.job.status === 'queued' || r.job.status === 'running') {
        r.cancelled = true;
        try {
          r.ac.abort();
        } catch {
          /* 무시 */
        }
      }
    }

    const timeoutMs =
      typeof opts?.timeoutMs === 'number' && Number.isFinite(opts.timeoutMs) && opts.timeoutMs > 0
        ? Math.max(500, Math.round(opts.timeoutMs))
        : 0;

    let release: (() => void) | null = null;
    if (timeoutMs > 0) {
      let acquireResolved = false;
      const acquirePromise = this.acquire().then((rel) => {
        acquireResolved = true;
        return rel;
      });
      const raced = await Promise.race([
        acquirePromise,
        sleep(timeoutMs).then(() => null),
      ]);
      if (raced) {
        release = raced;
      } else {
        this.log(
          `[unloadAll] 엔진 락 대기(${timeoutMs}ms) 시간 초과 — 실행 중인 하위 프로세스를 강제 정리합니다.`
        );
        // 락이 뒤늦게 풀리면 즉시 반환하여 영구 점유 방지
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
      if (this.llm || this.parkedBmoe || this.sd || this.video) this.setState('UNLOADING');
      const procs = [this.llm, this.parkedBmoe, this.sd, this.video];
      this.llm = null;
      this.parkedBmoe = null;
      this.sd = null;
      this.video = null;
      this.lastLlmWarnings = [];
      this.lastSdWarnings = [];
      await Promise.allSettled(procs.map((p) => this.stopProc(p)));
      await this.releaseGpuAudioForVram('전체 언로드');
      await this.reclaimIdleAuxiliaryForModelLoad('전체 언로드');
      this.setState('IDLE');
    } finally {
      release?.();
    }
  }

  /** 현재 진행 중인 LLM·이미지·영상 생성 작업 유무를 반환합니다(원격 업데이트·상호배제 차단용). */
  getActiveWorkStatus(): {
    busy: boolean;
    llmBusy: boolean;
    sdBusy: boolean;
    videoBusy: boolean;
    state: EngineState;
    stateLabel: string;
    activeLlmRequests: number;
    sdQueued: number;
    sdRunning: number;
    videoQueued: number;
    videoRunning: number;
    reason: string;
  } {
    let sdQueued = 0;
    let sdRunning = 0;
    for (const r of this.jobs.values()) {
      if (r.job.status === 'queued') sdQueued += 1;
      else if (r.job.status === 'running') sdRunning += 1;
    }
    let videoQueued = 0;
    let videoRunning = 0;
    for (const r of this.videoJobs.values()) {
      if (r.job.status === 'queued') videoQueued += 1;
      else if (r.job.status === 'running') videoRunning += 1;
    }
    const llmBusy =
      this.activeRequests > 0 ||
      ((this.state === 'LLM_LOADING' || this.state === 'LLM_GENERATING') && !this.preloadInFlight);
    const sdBusy =
      this.state === 'SD_LOADING' ||
      this.state === 'SD_GENERATING' ||
      sdQueued > 0 ||
      sdRunning > 0;
    const videoBusy =
      this.state === 'VIDEO_LOADING' ||
      this.state === 'VIDEO_GENERATING' ||
      videoQueued > 0 ||
      videoRunning > 0;
    const busy = llmBusy || sdBusy || videoBusy;
    let reason = '';
    if (videoBusy) {
      reason = '현재 영상 생성 작업이 진행 중입니다. 생성이 끝난 뒤 다시 시도해 주세요.';
    } else if (llmBusy && sdBusy) {
      reason = '현재 대화 응답과 이미지 생성 작업이 진행 중입니다. 작업이 끝난 뒤 다시 시도해 주세요.';
    } else if (sdBusy) {
      reason = '현재 이미지 생성 작업이 진행 중입니다. 생성이 끝난 뒤 업데이트를 실행해 주세요.';
    } else if (llmBusy) {
      reason = '현재 AI 대화 응답을 처리 중입니다. 응답이 끝난 뒤 업데이트를 실행해 주세요.';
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
      reason,
    };
  }

  snapshot(withLogs = false) {
    const now = Date.now();
    const llm = this.llm && !this.llm.exited ? this.llm : null;
    const sd = this.sd && !this.sd.exited ? this.sd : null;
    const video = this.video && !this.video.exited ? this.video : null;
    const queued = [...this.jobs.values()].filter((r) => r.job.status === 'queued').length;
    const running = [...this.jobs.values()].filter((r) => r.job.status === 'running').length;
    const videoQueued = [...this.videoJobs.values()].filter((r) => r.job.status === 'queued').length;
    const videoRunning = [...this.videoJobs.values()].filter((r) => r.job.status === 'running').length;
    const cfg = this.deps.getConfig();
    const rt = this.deps.getRuntime();
    const presets = this.deps.getPresets();
    const engineMode: LlmEngineMode = presets.llm_default.llm_engine ?? cfg.llm_engine ?? 'auto';
    const activeLlmPreset = llm ? (presets.llm[llm.modelId] ?? presets.llm_default) : null;
    const activeLlmMtp = Boolean(activeLlmPreset?.speculative_mode === 'draft-mtp' || activeLlmPreset?.specMtpEnabled);
    const llmWarnings = llm
      ? this.lastLlmWarnings.filter((w) => activeLlmMtp || !w.includes('MTP 투기적 디코딩'))
      : [];
    const sdWarnings = sd ? this.lastSdWarnings : [];
    const activeBackend = llm
      ? llm.engineKind === 'bmoe'
        ? rt.bmoeCudaPackReady && rt.backend === 'cuda'
          ? 'BigMoeOnEdge CUDA'
          : 'BigMoeOnEdge'
        : rt.backend === 'cuda'
          ? 'llama.cpp CUDA'
          : 'llama.cpp'
      : '';
    return {
      state: this.state,
      stateLabel: STATE_LABELS[this.state],
      llm: {
        running: Boolean(llm),
        engineKind: llm?.engineKind ?? this.lastLlmEngineKind,
        engineMode,
        activeBackend,
        routingReason: llm ? this.lastLlmRoutingReason : '',
        modelId: llm?.modelId ?? '',
        modelName: llm?.modelName ?? '',
        pid: llm?.pid ?? 0,
        startedAt: llm?.startedAt ?? 0,
        activeRequests: this.activeRequests,
        idleRemainingSec:
          llm && this.idleDeadline > 0 ? Math.max(0, Math.ceil((this.idleDeadline - now) / 1000)) : null,
        warnings: llmWarnings,
        ...(withLogs ? { logs: (llm ? llm.logs : this.lastLlmLogs).tail(120) } : {}),
      },
      sd: {
        running: Boolean(sd),
        modelName: sd?.modelName ?? '',
        pid: sd?.pid ?? 0,
        residentRemainingSec: sd && this.sdResidentUntil > 0 ? Math.max(0, Math.ceil((this.sdResidentUntil - now) / 1000)) : null,
        warnings: sdWarnings,
        ...(withLogs && sd ? { logs: sd.logs.tail(60) } : {}),
      },
      video: {
        running: Boolean(video),
        modelName: video?.modelName ?? '',
        pid: video?.pid ?? 0,
        ...(withLogs && video ? { logs: video.logs.tail(60) } : {}),
      },
      queue: { sdQueued: queued, sdRunning: running, videoQueued, videoRunning },
    };
  }
}
