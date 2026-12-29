import { closeSync, existsSync, fstatSync, openSync, readSync, statSync } from 'node:fs';
import path from 'node:path';
import type { ActiveLlmEngineKind, GgufMoeInfo, LlmEngineMode, ModelEntry } from './types';

const GGUF_SCALAR_SIZE: Record<number, number> = {
  0: 1,  // UINT8
  1: 1,  // INT8
  2: 2,  // UINT16
  3: 2,  // INT16
  4: 4,  // UINT32
  5: 4,  // INT32
  6: 4,  // FLOAT32
  7: 1,  // BOOL
  10: 8, // UINT64
  11: 8, // INT64
  12: 8, // FLOAT64
};

class GgufHeaderReader {
  private fd: number;
  private fileSize: number;
  private filePos = 0;
  private buf = Buffer.alloc(0);
  private off = 0;
  private readonly chunkSize = 256 * 1024;

  constructor(filePath: string) {
    this.fd = openSync(filePath, 'r');
    this.fileSize = fstatSync(this.fd).size;
  }

  close(): void {
    try {
      closeSync(this.fd);
    } catch {
      /* ignore */
    }
  }

  private ensure(n: number): void {
    if (n < 0 || n > 64 * 1024 * 1024) throw new Error('GGUF field too large');
    if (this.buf.length - this.off >= n) return;
    const rem = this.buf.subarray(this.off);
    const need = Math.max(this.chunkSize, n - rem.length);
    const toRead = Math.min(need, this.fileSize - this.filePos);
    if (rem.length + toRead < n) throw new Error('GGUF EOF');
    const chunk = Buffer.alloc(toRead);
    const got = readSync(this.fd, chunk, 0, toRead, this.filePos);
    this.filePos += got;
    this.buf = Buffer.concat([rem, chunk.subarray(0, got)]);
    this.off = 0;
    if (this.buf.length < n) throw new Error('GGUF EOF');
  }

  readBytes(n: number): Buffer {
    this.ensure(n);
    const slice = this.buf.subarray(this.off, this.off + n);
    this.off += n;
    return slice;
  }

  readU8(): number {
    this.ensure(1);
    const v = this.buf.readUInt8(this.off);
    this.off += 1;
    return v;
  }

  readI8(): number {
    this.ensure(1);
    const v = this.buf.readInt8(this.off);
    this.off += 1;
    return v;
  }

  readU16(): number {
    this.ensure(2);
    const v = this.buf.readUInt16LE(this.off);
    this.off += 2;
    return v;
  }

  readI16(): number {
    this.ensure(2);
    const v = this.buf.readInt16LE(this.off);
    this.off += 2;
    return v;
  }

  readU32(): number {
    this.ensure(4);
    const v = this.buf.readUInt32LE(this.off);
    this.off += 4;
    return v;
  }

  readI32(): number {
    this.ensure(4);
    const v = this.buf.readInt32LE(this.off);
    this.off += 4;
    return v;
  }

  readU64(): number {
    this.ensure(8);
    const v = Number(this.buf.readBigUInt64LE(this.off));
    this.off += 8;
    return v;
  }

  readI64(): number {
    this.ensure(8);
    const v = Number(this.buf.readBigInt64LE(this.off));
    this.off += 8;
    return v;
  }

  readString(): string {
    const len = this.readU64();
    if (len > 8 * 1024 * 1024) throw new Error('GGUF string too long');
    this.ensure(len);
    const s = this.buf.toString('utf8', this.off, this.off + len);
    this.off += len;
    return s;
  }

  readIntValue(type: number): number | null {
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

  skip(n: number): void {
    if (n <= 0) return;
    const avail = this.buf.length - this.off;
    if (n <= avail) {
      this.off += n;
      return;
    }
    this.filePos += n - avail;
    if (this.filePos > this.fileSize) throw new Error('GGUF EOF');
    this.buf = Buffer.alloc(0);
    this.off = 0;
  }

  skipValue(type: number): void {
    if (type === 8) {
      this.skip(this.readU64());
      return;
    }
    if (type === 9) {
      const et = this.readU32();
      const count = this.readU64();
      const sz = GGUF_SCALAR_SIZE[et];
      if (sz) {
        this.skip(count * sz);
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
}

const MOE_NAME_PATTERNS: readonly RegExp[] = [
  /\d+(?:\.\d+)?b[-_. ]?a\d+(?:\.\d+)?b/i,
  /(?:^|[-_. /\s])a\d+(?:\.\d+)?b(?:[-_. /\s]|$)/i,
  /(?:^|[-_. /\s])moe(?:[-_. /\s]|$)/i,
  /qwen[234][._-]?moe/i,
  /gemma[-_.]?4[-_.].*a\d+(?:\.\d+)?b/i,
  /mixtral/i,
  /(?:^|[-_. /\s])\d+x\d+(?:\.\d+)?b(?:[-_. /\s]|$)/i,
  /gpt[-_. ]?oss[-_. ]?(?:20b|120b)/i,
  /llama[-_. ]?4[-_. ]?(?:scout|maverick)/i,
];

const DEEPSEEK_MOE_RE = /deepseek[-_. ]?(?:v2|v3|r1)(?:[-_. /\s]|$)/i;
const DISTILL_RE = /distill/i;

/** 파일명·모델명 휴리스틱으로 MoE 모델 여부를 판별합니다(GGUF 메타데이터가 없을 때의 폴백). */
export function isMoeModelName(name: string): boolean {
  const clean = (name || '').trim();
  if (!clean) return false;
  if (MOE_NAME_PATTERNS.some((re) => re.test(clean))) return true;
  if (DEEPSEEK_MOE_RE.test(clean) && !DISTILL_RE.test(clean)) return true;
  return false;
}

const DRAFT_MTP_FILENAME_PREFIXES = ['mtp-', 'dflash-', 'draft-'] as const;

function isDraftOrMtpCompanionFilename(name: string): boolean {
  const base = (name || '').replace(/\\/g, '/').split('/').pop()?.trim().toLowerCase() ?? '';
  if (!base) return false;
  return DRAFT_MTP_FILENAME_PREFIXES.some((prefix) => base.startsWith(prefix));
}

/**
 * GGUF v2/v3 헤더 KV 테이블에서 `general.architecture`, `general.type`, `*.expert_count`, `*.expert_used_count`,
 * `*.block_count`, `*.nextn_predict_layers`, `*.target_layers`를 빠르게 읽어
 * MoE 모델 여부 및 보조 드래프트/MTP 파일 여부를 판별합니다. 유효한 GGUF 헤더가 없는 경우에만 파일명 휴리스틱으로 폴백합니다.
 */
export function inspectGgufMoeMetadata(filePath: string, fallbackName?: string): GgufMoeInfo {
  const nameForFallback = fallbackName || path.basename(filePath || '');
  const isCompanionByFilename = isDraftOrMtpCompanionFilename(nameForFallback);
  const fallbackResult = (): GgufMoeInfo => {
    const byName = isMoeModelName(nameForFallback);
    return {
      isMoe: byName,
      architecture: '',
      expertCount: 0,
      expertUsedCount: 0,
      detectionSource: byName ? 'filename' : 'none',
      isDraftOrMtpCompanion: isCompanionByFilename,
    };
  };

  if (!filePath || !filePath.toLowerCase().endsWith('.gguf') || !existsSync(filePath)) {
    return fallbackResult();
  }

  let reader: GgufHeaderReader | null = null;
  try {
    if (statSync(filePath).size < 24) return fallbackResult();
    reader = new GgufHeaderReader(filePath);
    if (reader.readBytes(4).toString('utf8') !== 'GGUF') return fallbackResult();
    const version = reader.readU32();
    if (version < 2 || version > 3) return fallbackResult();
    reader.readU64(); // tensor count
    const nKv = Math.min(reader.readU64(), 512);

    let architecture = '';
    let expertCount = 0;
    let expertUsedCount = 0;
    let blockCount = 0;
    let nextnPredictLayers = 0;
    let hasTargetLayers = false;

    for (let i = 0; i < nKv; i += 1) {
      const key = reader.readString();
      const type = reader.readU32();
      if (key === 'general.architecture' && type === 8) {
        architecture = reader.readString().trim();
      } else if (key === 'general.type' && type === 8) {
        reader.readString();
      } else if (key === 'expert_count' || key.endsWith('.expert_count')) {
        const v = reader.readIntValue(type);
        if (typeof v === 'number' && Number.isFinite(v) && v > 0) {
          expertCount = Math.max(expertCount, Math.round(v));
        }
      } else if (key === 'expert_used_count' || key.endsWith('.expert_used_count')) {
        const v = reader.readIntValue(type);
        if (typeof v === 'number' && Number.isFinite(v) && v > 0) {
          expertUsedCount = Math.max(expertUsedCount, Math.round(v));
        }
      } else if (key === 'block_count' || key.endsWith('.block_count')) {
        const v = reader.readIntValue(type);
        if (typeof v === 'number' && Number.isFinite(v) && v > 0) {
          blockCount = Math.max(blockCount, Math.round(v));
        }
      } else if (key === 'nextn_predict_layers' || key.endsWith('.nextn_predict_layers')) {
        const v = reader.readIntValue(type);
        if (typeof v === 'number' && Number.isFinite(v) && v > 0) {
          nextnPredictLayers = Math.max(nextnPredictLayers, Math.round(v));
        }
      } else if (key === 'target_layers' || key.endsWith('.target_layers')) {
        hasTargetLayers = true;
        reader.skipValue(type);
      } else {
        // 토크나이저 대형 문자열 배열 구간에 도달했고 이미 핵심 아키텍처를 확인했다면 조기 종료
        if (architecture && (key === 'tokenizer.ggml.tokens' || key === 'tokenizer.ggml.merges')) {
          break;
        }
        reader.skipValue(type);
      }
    }

    const archLower = architecture.toLowerCase();
    const isMoe = expertCount > 0 || archLower.includes('moe');
    const isDraftOrMtpCompanion =
      archLower.endsWith('-assistant') ||
      archLower === 'dflash' ||
      archLower.endsWith('dflash') ||
      hasTargetLayers ||
      (blockCount > 0 && nextnPredictLayers >= blockCount) ||
      isCompanionByFilename;
    const hasMtpHead = nextnPredictLayers > 0;
    return {
      isMoe,
      architecture,
      expertCount,
      expertUsedCount,
      detectionSource: 'gguf_metadata',
      isDraftOrMtpCompanion,
      hasMtpHead,
    };
  } catch {
    return fallbackResult();
  } finally {
    reader?.close();
  }
}

export interface LlmEngineRoutingDecision {
  mode: LlmEngineMode;
  activeEngine: ActiveLlmEngineKind;
  isMoe: boolean;
  gguf: GgufMoeInfo;
  reason: string;
  warning?: string;
}

/**
 * PC LLM 엔진 모드(`auto` | `llama` | `bmoe`)와 모델의 GGUF MoE 메타데이터를 기반으로
 * 실제 구동할 백엔드 엔진(`llama` 또는 `bmoe`)을 결정합니다.
 */
export function resolveLlmEngineForModel(opts: {
  mode?: LlmEngineMode | null;
  model: Pick<ModelEntry, 'filename' | 'displayName' | 'absolutePath' | 'gguf'> & { sizeBytes?: number };
  bmoeAvailable: boolean;
  gpuVramTotalMb?: number;
  hostTotalRamMb?: number;
  modelSizeBytes?: number;
  llamaSupportsMoeCache?: boolean;
}): LlmEngineRoutingDecision {
  const mode: LlmEngineMode =
    opts.mode === 'llama' || opts.mode === 'bmoe' || opts.mode === 'auto' ? opts.mode : 'auto';
  const gguf: GgufMoeInfo =
    opts.model.gguf ??
    inspectGgufMoeMetadata(opts.model.absolutePath, opts.model.filename || opts.model.displayName);

  if (mode === 'llama') {
    return {
      mode,
      activeEngine: 'llama',
      isMoe: gguf.isMoe,
      gguf,
      reason: '수동 선택: llama.cpp',
    };
  }

  if (mode === 'bmoe') {
    if (opts.bmoeAvailable) {
      return {
        mode,
        activeEngine: 'bmoe',
        isMoe: gguf.isMoe,
        gguf,
        reason: '수동 선택: BigMoeOnEdge',
      };
    }
    return {
      mode,
      activeEngine: 'llama',
      isMoe: gguf.isMoe,
      gguf,
      reason: 'BigMoeOnEdge 미설치로 llama.cpp 폴백',
      warning:
        'bmoe-server 바이너리가 설치되지 않아 llama-server로 자동 폴백했습니다. [BigMoeOnEdge CUDA 설치]를 실행해 주세요.',
    };
  }

  // mode === 'auto'
  if (gguf.isMoe) {
    const vramMb = typeof opts.gpuVramTotalMb === 'number' && Number.isFinite(opts.gpuVramTotalMb) ? opts.gpuVramTotalMb : 0;
    const ramMb = typeof opts.hostTotalRamMb === 'number' && Number.isFinite(opts.hostTotalRamMb) ? opts.hostTotalRamMb : 0;
    const modelBytes =
      typeof opts.modelSizeBytes === 'number' && opts.modelSizeBytes > 0
        ? opts.modelSizeBytes
        : typeof opts.model.sizeBytes === 'number' && opts.model.sizeBytes > 0
          ? opts.model.sizeBytes
          : 0;
    // 8~24GB VRAM GPU에서 시스템 RAM(78% 이내)에 상주 가능한 중대형 MoE 모델은
    // llama-server --cpu-moe --moe-cache-mib 경로가 더 큰 GPU 전문가 캐시와
    // 무중단 MTP를 제공하므로 자동 우선 라우팅합니다.
    // (모델 크기가 호스트 RAM 78%를 넘어 SSD 스트리밍이 필요한 초대형 MoE는 기존대로 BigMoeOnEdge 유지)
    const exceedsVram = vramMb > 0 && vramMb <= 25600 && modelBytes >= vramMb * 1024 * 1024 * 1.15;
    const fitsInSystemRam = ramMb > 0 && modelBytes <= ramMb * 1024 * 1024 * 0.78;
    if (opts.llamaSupportsMoeCache === true && exceedsVram && fitsInSystemRam) {
      const detail =
        gguf.expertCount > 0
          ? `자동 감지: RAM 상주 MoE 모델(expert_count=${gguf.expertCount}) → llama.cpp GPU 전문가 캐시 고속 경로`
          : '자동 감지: RAM 상주 MoE 모델 → llama.cpp GPU 전문가 캐시 고속 경로';
      return {
        mode,
        activeEngine: 'llama',
        isMoe: true,
        gguf,
        reason: detail,
      };
    }

    if (opts.bmoeAvailable) {
      const detail =
        gguf.expertCount > 0
          ? `자동 감지: MoE 모델(expert_count=${gguf.expertCount}) → BigMoeOnEdge`
          : '자동 감지: MoE 모델 → BigMoeOnEdge';
      return {
        mode,
        activeEngine: 'bmoe',
        isMoe: true,
        gguf,
        reason: detail,
      };
    }
    return {
      mode,
      activeEngine: 'llama',
      isMoe: true,
      gguf,
      reason: '자동 감지: MoE 모델(BigMoeOnEdge 미설치로 llama.cpp 폴백)',
      warning:
        'MoE 모델이 감지되었으나 bmoe-server가 설치되지 않아 llama-server로 실행합니다. [BigMoeOnEdge CUDA 설치]를 실행하면 MoE 가속을 사용할 수 있습니다.',
    };
  }

  return {
    mode,
    activeEngine: 'llama',
    isMoe: false,
    gguf,
    reason: '자동 감지: 일반 Dense 모델 → llama.cpp',
  };
}
