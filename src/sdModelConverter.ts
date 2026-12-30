import { execFile, spawn, type ChildProcess } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { existsSync, openSync, readSync, closeSync, renameSync, rmSync, statSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { buildRuntimeEnv, type RuntimeInfo } from './cudaRuntime';
import { resolveModelRef } from './modelScanner';
import {
  DequantCancelledError,
  dequantizeSafetensorsInt8ToBf16,
  getAvailableDiskBytesForDir,
  inspectSafetensorsInt8,
  isSafetensorsPath,
} from './safetensorsInt8Dequantizer';
import type { ModelCatalog, ModelCategory, ModelEntry, ServerConfig } from './types';

export type SdConvertGradePreset = 'q8_0' | 'q6_K' | 'q4_K_M' | 'q4_0';

export type SdConvertStage =
  | 'queued'
  | 'inspecting'
  | 'unloading'
  | 'dequantizing'
  | 'quantizing'
  | 'verifying'
  | 'rescanning'
  | 'done'
  | 'error'
  | 'cancelled';

export const SD_CONVERT_STAGE_LABELS: Record<SdConvertStage, string> = {
  queued: '변환 대기 중',
  inspecting: '모델 형식 확인 중',
  unloading: '실행 중인 엔진 정리 중',
  dequantizing: '역양자화 전처리 중',
  quantizing: 'GGUF 양자화 변환 중',
  verifying: '변환 결과 검증 중',
  rescanning: '모델 목록 반영 중',
  done: '완료',
  error: '오류',
  cancelled: '취소됨',
};

export interface SdConvertGradeSpec {
  id: SdConvertGradePreset;
  label: string;
  cliType: string;
  summary: string;
  approxSizeLabel: string;
  recommended?: boolean;
  mobileShared?: boolean;
}

export const PC_SD_CONVERT_GRADES: readonly SdConvertGradeSpec[] = [
  {
    id: 'q8_0',
    label: 'Q8_0',
    cliType: 'q8_0',
    summary: '고화질 권장 · 약 5~6GB',
    approxSizeLabel: '약 5~6GB',
    recommended: true,
  },
  {
    id: 'q6_K',
    label: 'Q6_K',
    cliType: 'q6_K',
    summary: '화질·용량 균형 · 약 4.5GB',
    approxSizeLabel: '약 4.5GB',
  },
  {
    id: 'q4_K_M',
    label: 'Q4_K_M',
    cliType: 'q4_K',
    summary: '저VRAM 멀티태스킹 · 약 3~3.5GB',
    approxSizeLabel: '약 3~3.5GB',
  },
  {
    id: 'q4_0',
    label: 'Q4_0',
    cliType: 'q4_0',
    summary: '저VRAM · 모바일 공용 · 약 3~3.5GB',
    approxSizeLabel: '약 3~3.5GB',
    mobileShared: true,
  },
];

export interface NormalizedSdWeightType {
  /** Canonical label used in output filename suffix (e.g., q8_0, q6_K, q4_K_M, q4_0) */
  label: string;
  /** Exact ggml_type_name passed to sd-cli --type (e.g., q8_0, q6_K, q4_K, q4_0) */
  cliType: string;
  quantized: boolean;
}

export function normalizeSdConvertWeightType(raw?: string | null): NormalizedSdWeightType | null {
  const clean = String(raw || '').trim();
  const lower = clean.toLowerCase();
  if (!lower) return { label: 'q8_0', cliType: 'q8_0', quantized: true };
  switch (lower) {
    case 'q8_0':
    case 'q8':
      return { label: 'q8_0', cliType: 'q8_0', quantized: true };
    case 'q6_k':
      return { label: 'q6_K', cliType: 'q6_K', quantized: true };
    case 'q5_k':
      return { label: 'q5_K', cliType: 'q5_K', quantized: true };
    case 'q5_1':
      return { label: 'q5_1', cliType: 'q5_1', quantized: true };
    case 'q5_0':
      return { label: 'q5_0', cliType: 'q5_0', quantized: true };
    case 'q4_k_m':
      return { label: 'q4_K_M', cliType: 'q4_K', quantized: true };
    case 'q4_k':
      return { label: 'q4_K', cliType: 'q4_K', quantized: true };
    case 'q4_1':
      return { label: 'q4_1', cliType: 'q4_1', quantized: true };
    case 'q4_0':
    case 'q4':
      return { label: 'q4_0', cliType: 'q4_0', quantized: true };
    case 'q3_k':
      return { label: 'q3_K', cliType: 'q3_K', quantized: true };
    case 'q2_k':
      return { label: 'q2_K', cliType: 'q2_K', quantized: true };
    case 'iq4_xs':
      return { label: 'iq4_xs', cliType: 'iq4_xs', quantized: true };
    case 'iq4_nl':
      return { label: 'iq4_nl', cliType: 'iq4_nl', quantized: true };
    case 'f16':
    case 'fp16':
      return { label: 'f16', cliType: 'f16', quantized: false };
    case 'bf16':
      return { label: 'bf16', cliType: 'bf16', quantized: false };
    case 'f32':
    case 'fp32':
      return { label: 'f32', cliType: 'f32', quantized: false };
    default:
      return null;
  }
}

export function isConvertibleCheckpointFilename(filePathOrName?: string | null): boolean {
  const lower = String(filePathOrName || '').trim().toLowerCase();
  if (!lower || lower.endsWith('.gguf')) return false;
  return /\.(safetensors|sft|ckpt|pt|pth|bin)$/i.test(lower);
}

/**
 * Identical sensitive-layer preservation rules to Android KoraOnDevicePlugin.java
 * so PC-generated Q4_0 GGUF files match Android Lana standard format 1:1.
 */
export function buildDefaultSdConvertTensorRules(normalized: NormalizedSdWeightType): string {
  if (!normalized.quantized) return '';
  const rules = [
    '(^|\\.)time_embedding\\.=f32',
    '(^|\\.)video_embedder\\.=f16',
    '(^|\\.)final_linear_video\\.=f16',
    '(^|\\.)shared_block_modulation\\.=f16',
    '(^|\\.)video_head_modulation\\.=f16',
    '(^|\\.)text_embedder\\.proj\\.=f16',
    '(^|\\.)emb_in\\.=f16',
    '(^|\\.)ref_time_in\\.=f16',
    '(^|\\.)stream_modulation\\.=f16',
    '(^|\\.)adaLN_modulation\\.=f16',
    '(^|\\.)llm_adapter\\.=f16',
    '(^|\\.)t_embedder\\.=f16',
    '(^|\\.)final_layer\\.=f16',
  ];
  const cliLower = String(normalized.cliType || '').trim().toLowerCase();
  const labelLower = String(normalized.label || '').trim().toLowerCase();
  if (
    cliLower === 'q4_0' ||
    cliLower === 'q4_k' ||
    labelLower === 'q4_0' ||
    labelLower === 'q4_k' ||
    labelLower === 'q4_k_m'
  ) {
    rules.push(
      '(^|\\.)layers\\..*\\.proj\\.ffn_down\\.weight$=q8_0',
      '(^|\\.)layers\\.(0|1|40|41)\\.proj\\.(q|k|v|qkv|o|ffn_up_gate)\\.weight$=q8_0'
    );
  }
  return rules.join(',');
}

export function parseSdConvertPercent(line: string): number {
  if (!line) return -1;
  const pctMatch = line.match(/(\d{1,3})(?:\.\d+)?\s*%/);
  if (pctMatch) {
    const v = Number.parseInt(pctMatch[1], 10);
    if (Number.isFinite(v) && v >= 0 && v <= 100) return v;
  }
  const fracMatch = line.match(/\b(\d{1,5})\s*\/\s*(\d{1,5})\b/);
  if (fracMatch) {
    const cur = Number.parseInt(fracMatch[1], 10);
    const total = Number.parseInt(fracMatch[2], 10);
    if (Number.isFinite(cur) && Number.isFinite(total) && total > 0 && cur >= 0 && cur <= total) {
      return Math.min(100, Math.max(0, Math.round((cur * 100) / total)));
    }
  }
  return -1;
}

export function validateConvertedGgufFile(ggufPath: string, minBytes: number): boolean {
  if (!ggufPath || !existsSync(ggufPath)) return false;
  let st;
  try {
    st = statSync(ggufPath);
  } catch {
    return false;
  }
  const floor = Math.max(24, minBytes);
  if (!st.isFile() || st.size < floor || st.size < 24) return false;

  const hdr = Buffer.allocUnsafe(24);
  let fd: number | null = null;
  try {
    fd = openSync(ggufPath, 'r');
    const n = readSync(fd, hdr, 0, 24, 0);
    if (n < 24) return false;
  } catch {
    return false;
  } finally {
    if (fd !== null) {
      try {
        closeSync(fd);
      } catch {
        // ignore
      }
    }
  }

  // GGUF magic: 'G' 'G' 'U' 'F'
  if (hdr[0] !== 0x47 || hdr[1] !== 0x47 || hdr[2] !== 0x55 || hdr[3] !== 0x46) {
    return false;
  }
  const version = hdr.readUInt32LE(4);
  if (version < 2 || version > 3) return false;
  const tensorCount = hdr.readBigUInt64LE(8);
  const kvCount = hdr.readBigUInt64LE(16);
  return tensorCount > 0n && tensorCount < 1_000_000n && kvCount < 1_000_000n;
}

function sanitizeTempToken(raw: string): string {
  const clean = raw.replace(/[^a-zA-Z0-9._-]+/g, '_').replace(/^[._-]+/, '').slice(0, 64);
  return clean || 'model';
}

export function buildConvertedGgufPath(srcAbsolutePath: string, weightLabel: string): string {
  const dir = path.dirname(srcAbsolutePath);
  const base = path.basename(srcAbsolutePath);
  const ext = path.extname(base);
  const rawStem = ext ? base.slice(0, -ext.length) : base;
  const suffix = `-${weightLabel}`;
  const stem = rawStem.toLowerCase().endsWith(suffix.toLowerCase()) ? rawStem : `${rawStem}${suffix}`;
  return path.join(dir, `${stem}.gguf`);
}

export interface SdConvertRequest {
  modelId?: string;
  modelRef?: string;
  /** Internal only: pre-verified absolute path from PC download manager */
  internalAbsolutePath?: string;
  internalCategory?: ModelCategory;
  weightType?: string;
  deleteSource?: boolean;
  overwrite?: boolean;
  tensorTypeRules?: string;
  threads?: number;
}

export interface SdConvertJob {
  id: string;
  status: 'queued' | 'running' | 'done' | 'error' | 'cancelled';
  stage: SdConvertStage;
  stageLabel: string;
  percent: number;
  message: string;
  sourceModelId: string;
  sourceDisplayName: string;
  sourceFileName: string;
  sourceCategory: ModelCategory;
  weightType: string;
  cliType: string;
  deleteSource: boolean;
  usedInt8Preprocess: boolean;
  detectedInt8Formats: string[];
  outputModelId: string;
  outputDisplayName: string;
  outputFileName: string;
  outputRelativePath: string;
  outputSizeBytes: number;
  reusedExisting: boolean;
  sourceDeleted: boolean;
  freedSourceBytes: number;
  createdAt: number;
  startedAt: number | null;
  finishedAt: number | null;
  elapsedMs: number;
  error: string | null;
  logTail: string;
}

export interface SdModelConverterDeps {
  getConfig: () => ServerConfig;
  getCatalog: () => ModelCatalog;
  getRuntime: () => RuntimeInfo;
  getRecommendedThreads: () => number;
  rescanModels: () => ModelCatalog;
  unloadActiveEngines: () => Promise<void>;
  log: (msg: string) => void;
  /** Optional override for minimum valid GGUF size floor (useful in unit tests with small synthetic GGUFs) */
  minValidGgufBytes?: number;
}

function killProcessTree(proc: ChildProcess): Promise<void> {
  return new Promise((resolve) => {
    if (!proc.pid || proc.killed || proc.exitCode !== null) {
      resolve();
      return;
    }
    if (process.platform === 'win32') {
      execFile('taskkill', ['/PID', String(proc.pid), '/T', '/F'], { windowsHide: true }, () => resolve());
      return;
    }
    try {
      proc.kill('SIGKILL');
    } catch {
      // ignore
    }
    resolve();
  });
}

export class SdModelConverter {
  private activeJob: SdConvertJob | null = null;
  private latestJob: SdConvertJob | null = null;
  private jobs = new Map<string, SdConvertJob>();
  private activeAbort: AbortController | null = null;
  private activeChild: ChildProcess | null = null;

  constructor(private readonly deps: SdModelConverterDeps) {}

  resolveSdCliBinary(): { binary: string; prefix: string[]; env: NodeJS.ProcessEnv } {
    const cfg = this.deps.getConfig();
    const rt = this.deps.getRuntime();
    const binary = (cfg.sd_cli_binary_path && existsSync(cfg.sd_cli_binary_path) ? cfg.sd_cli_binary_path : '') || rt.sdCliPath;
    if (!binary || !existsSync(binary)) {
      throw new Error('sd-cli 변환 도구를 찾을 수 없습니다. 설정 화면에서 [런타임 준비]를 먼저 실행해 주세요.');
    }
    return {
      binary,
      prefix: cfg.sd_cli_binary_prefix_args ?? [],
      env: buildRuntimeEnv(process.env, rt, binary),
    };
  }

  hasSdCliBinary(): boolean {
    const cfg = this.deps.getConfig();
    const rt = this.deps.getRuntime();
    const binary = (cfg.sd_cli_binary_path && existsSync(cfg.sd_cli_binary_path) ? cfg.sd_cli_binary_path : '') || rt.sdCliPath;
    return Boolean(binary && existsSync(binary));
  }

  isBusy(): boolean {
    return Boolean(this.activeJob && (this.activeJob.status === 'queued' || this.activeJob.status === 'running'));
  }

  getStatus(jobId?: string): {
    sdCliReady: boolean;
    busy: boolean;
    active: SdConvertJob | null;
    latest: SdConvertJob | null;
    job: SdConvertJob | null;
    grades: readonly SdConvertGradeSpec[];
  } {
    const target = jobId ? this.jobs.get(jobId) ?? null : this.activeJob ?? this.latestJob;
    return {
      sdCliReady: this.hasSdCliBinary(),
      busy: this.isBusy(),
      active: this.activeJob ? { ...this.activeJob } : null,
      latest: this.latestJob ? { ...this.latestJob } : null,
      job: target ? { ...target } : null,
      grades: PC_SD_CONVERT_GRADES,
    };
  }

  private resolveSourceEntry(req: SdConvertRequest): {
    entry: ModelEntry | null;
    absolutePath: string;
    fileName: string;
    displayName: string;
    category: ModelCategory;
    modelId: string;
  } {
    const catalog = this.deps.getCatalog();
    const ref = (req.modelId || req.modelRef || '').trim();
    if (ref) {
      const hit = resolveModelRef(catalog, ref, ['checkpoints', 'diffusion_models']);
      if (!hit) {
        throw new Error(`변환할 이미지 모델을 PC 모델 목록에서 찾지 못했습니다: ${ref}`);
      }
      return {
        entry: hit,
        absolutePath: hit.absolutePath,
        fileName: hit.filename,
        displayName: hit.displayName,
        category: hit.category,
        modelId: hit.id,
      };
    }
    if (req.internalAbsolutePath && existsSync(req.internalAbsolutePath)) {
      const abs = path.resolve(req.internalAbsolutePath);
      const normAbs = process.platform === 'win32' ? abs.toLowerCase() : abs;
      const hit = catalog.models.find(
        (m) => (process.platform === 'win32' ? m.absolutePath.toLowerCase() : m.absolutePath) === normAbs
      );
      if (hit) {
        return {
          entry: hit,
          absolutePath: hit.absolutePath,
          fileName: hit.filename,
          displayName: hit.displayName,
          category: hit.category,
          modelId: hit.id,
        };
      }
      const fileName = path.basename(abs);
      const ext = path.extname(fileName);
      return {
        entry: null,
        absolutePath: abs,
        fileName,
        displayName: ext ? fileName.slice(0, -ext.length) : fileName,
        category: req.internalCategory || 'checkpoints',
        modelId: '',
      };
    }
    throw new Error('변환할 모델을 지정해 주세요.');
  }

  startConversion(req: SdConvertRequest): SdConvertJob {
    if (this.isBusy()) {
      throw new Error('이미 다른 체크포인트 GGUF 변환 작업이 진행 중입니다.');
    }

    const normalized = normalizeSdConvertWeightType(req.weightType || 'q8_0');
    if (!normalized) {
      throw new Error(`지원하지 않는 GGUF 양자화 등급입니다: ${String(req.weightType || '')}`);
    }

    const resolved = this.resolveSourceEntry(req);
    if (!isConvertibleCheckpointFilename(resolved.fileName)) {
      throw new Error(
        `이미 GGUF 파일이거나 변환할 수 없는 형식입니다: ${resolved.fileName} (.safetensors/.ckpt 파일만 변환 가능)`
      );
    }
    if (!existsSync(resolved.absolutePath)) {
      throw new Error(`원본 모델 파일을 찾을 수 없습니다: ${resolved.fileName}`);
    }

    // Check sd-cli upfront before allocating job
    this.resolveSdCliBinary();

    const now = Date.now();
    const job: SdConvertJob = {
      id: `sdconv-${randomUUID().slice(0, 12)}`,
      status: 'queued',
      stage: 'queued',
      stageLabel: SD_CONVERT_STAGE_LABELS.queued,
      percent: 0,
      message: `${resolved.displayName} (${normalized.label}) GGUF 변환을 준비하는 중...`,
      sourceModelId: resolved.modelId,
      sourceDisplayName: resolved.displayName,
      sourceFileName: resolved.fileName,
      sourceCategory: resolved.category,
      weightType: normalized.label,
      cliType: normalized.cliType,
      deleteSource: req.deleteSource === true,
      usedInt8Preprocess: false,
      detectedInt8Formats: [],
      outputModelId: '',
      outputDisplayName: '',
      outputFileName: path.basename(buildConvertedGgufPath(resolved.absolutePath, normalized.label)),
      outputRelativePath: '',
      outputSizeBytes: 0,
      reusedExisting: false,
      sourceDeleted: false,
      freedSourceBytes: 0,
      createdAt: now,
      startedAt: null,
      finishedAt: null,
      elapsedMs: 0,
      error: null,
      logTail: '',
    };

    this.activeJob = job;
    this.latestJob = job;
    this.jobs.set(job.id, job);
    // Keep job map bounded
    if (this.jobs.size > 20) {
      const oldestKey = this.jobs.keys().next().value;
      if (oldestKey && oldestKey !== job.id) this.jobs.delete(oldestKey);
    }

    const ac = new AbortController();
    this.activeAbort = ac;

    void this.runConversionJob(job, resolved.absolutePath, normalized, req, ac).catch((err) => {
      this.deps.log(`GGUF 변환 작업 예외: ${err instanceof Error ? err.message : String(err)}`);
    });

    return { ...job };
  }

  async cancelConversion(jobId?: string): Promise<{ ok: boolean; cancelled: boolean; job: SdConvertJob | null }> {
    const job = this.activeJob;
    if (!job || (jobId && job.id !== jobId)) {
      return { ok: true, cancelled: false, job: jobId ? this.jobs.get(jobId) ?? null : this.latestJob };
    }
    if (job.status !== 'queued' && job.status !== 'running') {
      return { ok: true, cancelled: false, job: { ...job } };
    }
    this.activeAbort?.abort();
    if (this.activeChild) {
      await killProcessTree(this.activeChild);
    }
    return { ok: true, cancelled: true, job: { ...job } };
  }

  private setStage(job: SdConvertJob, stage: SdConvertStage, percent?: number, message?: string): void {
    job.stage = stage;
    job.stageLabel = SD_CONVERT_STAGE_LABELS[stage];
    if (typeof percent === 'number' && Number.isFinite(percent)) {
      job.percent = Math.min(100, Math.max(0, Math.round(percent)));
    }
    if (message !== undefined) {
      job.message = message;
    }
    if (job.startedAt) {
      job.elapsedMs = Date.now() - job.startedAt;
    }
  }

  private async runConversionJob(
    job: SdConvertJob,
    inputAbsPath: string,
    normalized: NormalizedSdWeightType,
    req: SdConvertRequest,
    ac: AbortController
  ): Promise<void> {
    job.status = 'running';
    job.startedAt = Date.now();

    const outputPath = buildConvertedGgufPath(inputAbsPath, normalized.label);
    const workDir = path.dirname(outputPath);
    const startTs = Date.now();
    const safeStem = sanitizeTempToken(path.basename(inputAbsPath, path.extname(inputAbsPath)));
    const tmpOutPath = path.join(workDir, `.rona_convert_${startTs}_${safeStem}-${normalized.label}.tmp.gguf`);
    let dequantTmpPath: string | null = null;

    const logs: string[] = [];
    const pushLog = (line: string) => {
      const clean = line.trim();
      if (!clean) return;
      logs.push(clean);
      if (logs.length > 80) logs.shift();
      job.logTail = logs.slice(-15).join('\n');
    };

    try {
      const srcSize = statSync(inputAbsPath).size;
      const defaultFloor = Math.max(1024 * 1024, Math.min(16 * 1024 * 1024, Math.floor(srcSize / 16)));
      const minValidBytes =
        typeof this.deps.minValidGgufBytes === 'number' ? this.deps.minValidGgufBytes : defaultFloor;

      // Reuse already-converted valid GGUF unless overwrite requested
      if (!req.overwrite && existsSync(outputPath)) {
        if (validateConvertedGgufFile(outputPath, minValidBytes)) {
          this.setStage(job, 'rescanning', 96, `기존 변환 GGUF 재사용: ${path.basename(outputPath)}`);
          if (req.deleteSource && path.resolve(inputAbsPath) !== path.resolve(outputPath)) {
            await this.deps.unloadActiveEngines();
            try {
              const freed = statSync(inputAbsPath).size;
              rmSync(inputAbsPath, { force: true });
              job.sourceDeleted = true;
              job.freedSourceBytes = freed;
            } catch {
              // ignore if locked
            }
          }
          const finalEntry = this.rescanAndFindOutput(outputPath);
          job.reusedExisting = true;
          this.finalizeSuccess(job, outputPath, finalEntry);
          return;
        }
        rmSync(outputPath, { force: true });
      }

      // 1) Inspect header for INT8 / FP8 SafeTensors
      this.setStage(job, 'inspecting', 2, `Safetensors 헤더 확인 중: ${job.sourceFileName}`);
      if (ac.signal.aborted) throw new DequantCancelledError();

      let inspection = null;
      if (isSafetensorsPath(inputAbsPath)) {
        inspection = await inspectSafetensorsInt8(inputAbsPath);
      }
      const needsInt8Preprocess = Boolean(inspection && inspection.hasDequantTensors);
      job.usedInt8Preprocess = needsInt8Preprocess;
      job.detectedInt8Formats = inspection?.detectedFormats ?? [];

      // 2) Unload running LLM/SD servers before heavy conversion / optional source delete
      this.setStage(job, 'unloading', 4, '실행 중인 AI 엔진 메모리 정리 중...');
      await this.deps.unloadActiveEngines();
      if (ac.signal.aborted) throw new DequantCancelledError();

      // 3) Streaming INT8 / FP8 -> BF16 dequantization preprocessor (0% ~ 50%)
      let effectiveInputPath = inputAbsPath;
      if (needsInt8Preprocess && inspection) {
        const dequantLabel =
          inspection.hasInt8Tensors && inspection.hasFp8Tensors
            ? 'INT8/FP8'
            : inspection.hasFp8Tensors
              ? 'FP8'
              : 'INT8';
        dequantTmpPath = path.join(workDir, `.${safeStem}_${startTs}.dequant_bf16.tmp.safetensors`);
        effectiveInputPath = dequantTmpPath;
        this.setStage(
          job,
          'dequantizing',
          5,
          `${dequantLabel} 모델 감지 (${inspection.detectedFormats.join(', ')}) — 역양자화 전처리 시작`
        );
        this.deps.log(
          `${dequantLabel} Safetensors 감지 (${job.sourceFileName}, ${inspection.dequantTensorCount}개 텐서, ${inspection.detectedFormats.join(', ')}) → BF16 스트리밍 역양자화 시작`
        );
        const availBytes = getAvailableDiskBytesForDir(workDir);
        const preSummary = await dequantizeSafetensorsInt8ToBf16(inputAbsPath, dequantTmpPath, {
          inspection,
          availableDiskBytes: availBytes,
          signal: ac.signal,
          onProgress: (p) => {
            const mapped = Math.min(50, Math.max(5, Math.round(p.percent * 0.5)));
            this.setStage(job, 'dequantizing', mapped, p.status);
          },
        });
        pushLog(
          `${dequantLabel} → BF16 역양자화 완료 (${preSummary.dequantTensorCount}개 텐서, ${preSummary.detectedFormats.join(', ')})`
        );
        this.setStage(
          job,
          'quantizing',
          50,
          `역양자화 완료 — GGUF(${normalized.label}) 양자화 변환 시작`
        );
      } else {
        this.setStage(job, 'quantizing', 8, `GGUF(${normalized.label}) 양자화 변환 시작: ${job.sourceFileName}`);
      }

      if (ac.signal.aborted) throw new DequantCancelledError();

      // 4) Run sd-cli -M convert
      const { binary, prefix, env } = this.resolveSdCliBinary();
      const threads =
        typeof req.threads === 'number' && Number.isFinite(req.threads) && req.threads > 0
          ? Math.min(32, Math.max(1, Math.round(req.threads)))
          : Math.min(16, Math.max(2, this.deps.getRecommendedThreads() || Math.max(2, Math.floor(os.cpus().length / 2))));
      const effRules =
        typeof req.tensorTypeRules === 'string' && req.tensorTypeRules.trim()
          ? req.tensorTypeRules.trim()
          : buildDefaultSdConvertTensorRules(normalized);

      const args = [
        ...prefix,
        '-M',
        'convert',
        '-m',
        effectiveInputPath,
        '--type',
        normalized.cliType,
        '-o',
        tmpOutPath,
        '-t',
        String(threads),
      ];
      if (effRules) {
        args.push('--tensor-type-rules', effRules);
      }

      this.deps.log(`sd-cli GGUF 변환 실행: ${binary} ${args.join(' ')}`);

      await new Promise<void>((resolve, reject) => {
        const child = spawn(binary, args, {
          cwd: workDir,
          env,
          windowsHide: true,
          stdio: ['ignore', 'pipe', 'pipe'],
        });
        this.activeChild = child;

        const handleData = (chunk: Buffer) => {
          const text = chunk.toString('utf8');
          const parts = text.split(/[\r\n]+/);
          for (const rawLine of parts) {
            const line = rawLine.trim();
            if (!line) continue;
            pushLog(line);
            const rawPct = parseSdConvertPercent(line);
            const mappedPct =
              rawPct >= 0
                ? needsInt8Preprocess
                  ? Math.min(98, 50 + Math.round(rawPct * 0.48))
                  : Math.min(98, Math.max(8, Math.round(rawPct * 0.96)))
                : undefined;
            if (
              mappedPct !== undefined ||
              /convert|tensor|quant|saving|writing|error|warn/i.test(line)
            ) {
              this.setStage(job, 'quantizing', mappedPct, `GGUF 양자화 변환 중: ${line.slice(0, 140)}`);
            }
          }
        };

        child.stdout?.on('data', handleData);
        child.stderr?.on('data', handleData);

        const onAbort = () => {
          void killProcessTree(child);
        };
        ac.signal.addEventListener('abort', onAbort, { once: true });

        child.once('error', (err) => {
          ac.signal.removeEventListener('abort', onAbort);
          if (this.activeChild === child) this.activeChild = null;
          reject(err);
        });

        child.once('close', (code, signalName) => {
          ac.signal.removeEventListener('abort', onAbort);
          if (this.activeChild === child) this.activeChild = null;
          if (ac.signal.aborted) {
            reject(new DequantCancelledError('GGUF 양자화 변환이 취소되었습니다.'));
            return;
          }
          if (code !== 0) {
            const tail = logs.slice(-6).join(' | ');
            reject(
              new Error(
                `GGUF 양자화 변환 실패 (코드 ${code ?? signalName ?? 'unknown'})${tail ? `: ${tail}` : ''}`
              )
            );
            return;
          }
          resolve();
        });
      });

      if (ac.signal.aborted) throw new DequantCancelledError('GGUF 양자화 변환이 취소되었습니다.');

      // 5) Verify GGUF header & atomic rename
      this.setStage(job, 'verifying', 98, '생성된 GGUF 파일 무결성 검증 중...');
      if (!validateConvertedGgufFile(tmpOutPath, minValidBytes)) {
        throw new Error('변환된 GGUF 출력 파일이 비어 있거나 GGUF 헤더 검증에 실패했습니다.');
      }

      if (existsSync(outputPath)) {
        rmSync(outputPath, { force: true });
      }
      renameSync(tmpOutPath, outputPath);

      // 6) Optional original source deletion ONLY after verified GGUF rename succeeded
      if (req.deleteSource && path.resolve(inputAbsPath) !== path.resolve(outputPath)) {
        if (validateConvertedGgufFile(outputPath, minValidBytes)) {
          try {
            const freed = statSync(inputAbsPath).size;
            rmSync(inputAbsPath, { force: true });
            job.sourceDeleted = true;
            job.freedSourceBytes = freed;
          } catch (delErr) {
            this.deps.log(
              `변환 후 원본 파일 삭제 건너뜀 (${job.sourceFileName}): ${delErr instanceof Error ? delErr.message : String(delErr)}`
            );
          }
        }
      }

      // 7) Immediate model catalog rescan so PC Lana sees the new GGUF immediately
      this.setStage(job, 'rescanning', 99, 'PC 모델 목록에 새 GGUF를 반영하는 중...');
      const finalEntry = this.rescanAndFindOutput(outputPath);
      this.finalizeSuccess(job, outputPath, finalEntry);
      this.deps.log(
        `GGUF 변환 완료: ${job.sourceFileName} → ${job.outputFileName} (${normalized.label}, ${(job.outputSizeBytes / (1024 * 1024)).toFixed(1)} MB)`
      );
    } catch (err) {
      const cancelled = ac.signal.aborted || err instanceof DequantCancelledError;
      job.finishedAt = Date.now();
      job.elapsedMs = job.startedAt ? job.finishedAt - job.startedAt : 0;
      if (cancelled) {
        job.status = 'cancelled';
        this.setStage(job, 'cancelled', job.percent, 'GGUF 양자화 변환이 취소되었습니다.');
        job.error = null;
      } else {
        const msg = err instanceof Error ? err.message : String(err);
        job.status = 'error';
        this.setStage(job, 'error', job.percent, msg);
        job.error = msg;
      }
    } finally {
      if (dequantTmpPath && existsSync(dequantTmpPath)) {
        try {
          rmSync(dequantTmpPath, { force: true });
        } catch {
          // ignore
        }
      }
      if (existsSync(tmpOutPath)) {
        try {
          rmSync(tmpOutPath, { force: true });
        } catch {
          // ignore
        }
      }
      if (this.activeAbort === ac) this.activeAbort = null;
      if (this.activeJob?.id === job.id) {
        this.latestJob = { ...job };
        this.activeJob = null;
      }
    }
  }

  private rescanAndFindOutput(outputPath: string): ModelEntry | null {
    const freshCatalog = this.deps.rescanModels();
    const normOut = process.platform === 'win32' ? path.resolve(outputPath).toLowerCase() : path.resolve(outputPath);
    return (
      freshCatalog.models.find((m) => {
        const cand = process.platform === 'win32' ? path.resolve(m.absolutePath).toLowerCase() : path.resolve(m.absolutePath);
        return cand === normOut;
      }) ?? null
    );
  }

  private finalizeSuccess(job: SdConvertJob, outputPath: string, entry: ModelEntry | null): void {
    const outStat = existsSync(outputPath) ? statSync(outputPath) : null;
    job.outputModelId = entry?.id || '';
    job.outputDisplayName = entry?.displayName || path.basename(outputPath, '.gguf');
    job.outputFileName = entry?.filename || path.basename(outputPath);
    job.outputRelativePath = entry?.relativePath || job.outputFileName;
    job.outputSizeBytes = entry?.sizeBytes || outStat?.size || 0;
    job.status = 'done';
    job.error = null;
    job.finishedAt = Date.now();
    job.elapsedMs = job.startedAt ? job.finishedAt - job.startedAt : 0;
    const deletedNote = job.sourceDeleted ? ' · 원본 정리됨' : '';
    this.setStage(
      job,
      'done',
      100,
      `GGUF(${job.weightType}) 변환 완료: ${job.outputFileName}${deletedNote}`
    );
  }
}
