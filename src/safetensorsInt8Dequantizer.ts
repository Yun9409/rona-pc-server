import { existsSync, statSync, statfsSync, unlinkSync } from 'node:fs';
import { mkdir, open, type FileHandle } from 'node:fs/promises';
import path from 'node:path';

/**
 * Low-memory streaming preprocessor that inspects Safetensors headers for INT8 ("I8") tensors
 * and dequantizes supported scaled INT8 formats (tensorwise, per-row/channel, per-column,
 * blockwise, and INT8 ConvRot) into a temporary BF16 Safetensors file before handing off to sd-cli.
 *
 * Ported 1:1 from Android's verified SafetensorsInt8Dequantizer (commit 4dcbba2).
 */

export const MAX_HEADER_BYTES = 128 * 1024 * 1024;
export const MAX_COMFY_QUANT_BYTES = 64 * 1024;
export const MAX_SCALE_ELEMENTS = 64_000_000;
export const IO_CHUNK_BYTES = 1024 * 1024; // 1 MiB streaming buffer
export const DEQUANT_CHUNK_ELEMS = 512 * 1024; // 512 KiB I8 -> 1 MiB BF16

const SUPPORTED_INT8_FORMATS = new Set<string>([
  'int8',
  'int8_tensorwise',
  'int8_blockwise',
  'int8_rowwise',
  'int8_channelwise',
  'int8_per_row',
  'int8_per_channel',
  'int8_per_tensor',
]);

const SUPPORTED_FP8_FORMATS = new Set<string>([
  'fp8',
  'fp8_e4m3',
  'fp8_e4m3fn',
  'fp8_e5m2',
  'fp8_scaled',
  'scaled_fp8',
  'float8_e4m3fn',
  'float8_e4m3',
  'float8_e5m2',
  'fp8_tensorwise',
  'fp8_blockwise',
  'fp8_rowwise',
  'fp8_channelwise',
  'fp8_per_row',
  'fp8_per_channel',
  'fp8_per_tensor',
  'float8_e4m3fn_tensorwise',
  'float8_e4m3fn_blockwise',
  'float8_e4m3fn_rowwise',
  'float8_e4m3fn_channelwise',
  'float8_e5m2_tensorwise',
  'float8_e5m2_blockwise',
  'float8_e5m2_rowwise',
  'float8_e5m2_channelwise',
]);

export type DequantSourceDtype = 'I8' | 'F8_E4M3' | 'F8_E5M2';

export function isFp8Dtype(dtype: string | null | undefined): dtype is 'F8_E4M3' | 'F8_E5M2' {
  return dtype === 'F8_E4M3' || dtype === 'F8_E5M2';
}

export function isDequantizableDtype(dtype: string | null | undefined): dtype is DequantSourceDtype {
  return dtype === 'I8' || dtype === 'F8_E4M3' || dtype === 'F8_E5M2';
}

function isScaledFp8MarkerTensor(name: string, elements: number): boolean {
  return (name === 'scaled_fp8' || name.endsWith('.scaled_fp8')) && elements <= 4;
}

const FORBIDDEN_COMPANION_SUFFIXES = [
  '.weight_s_rel',
  '.weight_s_channel',
  '.weight_codebook',
  '.weight_zero_point',
  '.zero_point',
  '.qzeros',
  '.weight_scale_2',
  '.pre_quant_scale',
] as const;

const NON_WEIGHT_FORBIDDEN_SUFFIXES = ['_zero_point', '_s_rel', '_s_channel', '_codebook'] as const;

export class UnsupportedInt8FormatError extends Error {
  readonly code = 'UNSUPPORTED_INT8_FORMAT';
  constructor(message: string) {
    super(message);
    this.name = 'UnsupportedInt8FormatError';
  }
}

export class InsufficientDiskSpaceError extends Error {
  readonly code = 'INSUFFICIENT_DISK_SPACE';
  readonly requiredBytes: number;
  readonly availableBytes: number;
  constructor(requiredBytes: number, availableBytes: number, message: string) {
    super(message);
    this.name = 'InsufficientDiskSpaceError';
    this.requiredBytes = requiredBytes;
    this.availableBytes = availableBytes;
  }
}

export class DequantCancelledError extends Error {
  readonly code = 'DEQUANT_CANCELLED';
  constructor(message = 'INT8 역양자화 전처리가 취소되었습니다.') {
    super(message);
    this.name = 'DequantCancelledError';
  }
}

export type Int8ScaleMode = 'NONE' | 'SCALAR' | 'PER_ROW' | 'PER_COL' | 'BLOCKWISE_2D';

export interface SafetensorsTensorInfo {
  name: string;
  dtype: string;
  shape: number[];
  elements: number;
  begin: number;
  end: number;
  byteLength: number;
}

export interface ComfyQuantMeta {
  format: string;
  convrot: boolean;
  convrotGroupSize: number;
  blockSize: number;
}

export interface Int8TensorPlan {
  sourceDtype: DequantSourceDtype;
  weight: SafetensorsTensorInfo;
  scale: SafetensorsTensorInfo | null;
  scaleMode: Int8ScaleMode;
  formatLabel: string;
  convrot: boolean;
  convrotGroupSize: number;
  outerCount: number;
  rowWidth: number;
  cols: number;
  blockRows: number;
  blockCols: number;
  scaleCols: number;
}

export interface OutputTensorPlan {
  name: string;
  outputDtype: string;
  shape: number[];
  outputByteLength: number;
  sourceTensor: SafetensorsTensorInfo;
  int8Plan: Int8TensorPlan | null;
  outputOffset: number;
}

export interface SafetensorsInt8InspectionResult {
  isSafetensors: boolean;
  hasInt8Tensors: boolean;
  hasFp8Tensors: boolean;
  hasDequantTensors: boolean;
  inputFileSize: number;
  inputDataStart: number;
  int8TensorCount: number;
  fp8TensorCount: number;
  dequantTensorCount: number;
  copiedTensorCount: number;
  droppedAuxTensorCount: number;
  detectedFormats: string[];
  estimatedOutputFileSize: number;
  requiredDiskBytes: number;
  preservedMetadata: Record<string, string>;
  outputTensors: OutputTensorPlan[];
  paddedOutputHeaderBytes: Buffer;
}

export interface SafetensorsDequantProgress {
  percent: number;
  doneTensors: number;
  totalTensors: number;
  writtenBytes: number;
  totalBytes: number;
  status: string;
}

export interface SafetensorsDequantizeSummary {
  outputPath: string;
  int8TensorCount: number;
  fp8TensorCount: number;
  dequantTensorCount: number;
  copiedTensorCount: number;
  droppedAuxTensorCount: number;
  outputFileSize: number;
  detectedFormats: string[];
}

export interface DequantizeToBf16Options {
  inspection?: SafetensorsInt8InspectionResult | null;
  availableDiskBytes?: number;
  signal?: AbortSignal;
  onProgress?: (progress: SafetensorsDequantProgress) => void;
}

// Reusable scratch typed arrays for zero-allocation IEEE-754 bit conversions
const SCRATCH_F32 = new Float32Array(1);
const SCRATCH_U32 = new Uint32Array(SCRATCH_F32.buffer);
const SCRATCH_F64 = new Float64Array(1);
const SCRATCH_F64_DV = new DataView(SCRATCH_F64.buffer);

export function isSafetensorsPath(filePath: string | null | undefined): boolean {
  if (!filePath) return false;
  const lower = filePath.trim().toLowerCase();
  return lower.endsWith('.safetensors') || lower.endsWith('.sft');
}

export function isValidConvrotGroupSize(group: number): boolean {
  return group === 1 || group === 4 || group === 16 || group === 64 || group === 256;
}

export function dtypeElementBytes(dtype: string | null | undefined): number {
  switch (dtype) {
    case 'F64':
    case 'I64':
    case 'U64':
      return 8;
    case 'F32':
    case 'I32':
    case 'U32':
      return 4;
    case 'F16':
    case 'BF16':
    case 'I16':
    case 'U16':
      return 2;
    case 'BOOL':
    case 'U8':
    case 'I8':
    case 'F8_E4M3':
    case 'F8_E5M2':
    default:
      return 1;
  }
}

/**
 * IEEE-754 Round-to-Nearest-Even float32 -> bfloat16 conversion (returns unsigned 16-bit pattern).
 */
export function floatToBf16Bits(value: number): number {
  SCRATCH_F32[0] = value;
  const bits = SCRATCH_U32[0];
  if ((bits & 0x7fffffff) > 0x7f800000) {
    return ((bits >>> 16) | 0x0040) & 0xffff;
  }
  const lsb = (bits >>> 16) & 1;
  const roundingBias = 0x7fff + lsb;
  return (((bits + roundingBias) >>> 0) >>> 16) & 0xffff;
}

export function bf16ToFloat(bf16Unsigned: number): number {
  SCRATCH_U32[0] = ((bf16Unsigned & 0xffff) << 16) >>> 0;
  return SCRATCH_F32[0];
}

/**
 * Precomputed 256-entry lookup tables for OCP FP8 E4M3FN ("F8_E4M3") and IEEE FP8 E5M2 ("F8_E5M2").
 * E4M3FN: 1 sign, 4 exp (bias 7), 3 mantissa, no Inf (0x7F/0xFF = NaN, max = +/-448.0).
 * E5M2: 1 sign, 5 exp (bias 15), 2 mantissa, IEEE Inf/NaN (max = +/-57344.0).
 */
const FP8_E4M3_LUT = (() => {
  const lut = new Float32Array(256);
  for (let u = 0; u < 256; u += 1) {
    const sign = (u & 0x80) !== 0 ? -1 : 1;
    const exp = (u >>> 3) & 0x0f;
    const mant = u & 0x07;
    if (exp === 15 && mant === 7) {
      lut[u] = Number.NaN;
    } else if (exp === 0) {
      lut[u] = mant === 0 ? (sign < 0 ? -0 : 0) : Math.fround(sign * (mant / 8) * Math.pow(2, -6));
    } else {
      lut[u] = Math.fround(sign * (1 + mant / 8) * Math.pow(2, exp - 7));
    }
  }
  return lut;
})();

const FP8_E5M2_LUT = (() => {
  const lut = new Float32Array(256);
  for (let u = 0; u < 256; u += 1) {
    const sign = (u & 0x80) !== 0 ? -1 : 1;
    const exp = (u >>> 2) & 0x1f;
    const mant = u & 0x03;
    if (exp === 31) {
      lut[u] = mant === 0 ? sign * Number.POSITIVE_INFINITY : Number.NaN;
    } else if (exp === 0) {
      lut[u] = mant === 0 ? (sign < 0 ? -0 : 0) : Math.fround(sign * (mant / 4) * Math.pow(2, -14));
    } else {
      lut[u] = Math.fround(sign * (1 + mant / 4) * Math.pow(2, exp - 15));
    }
  }
  return lut;
})();

export function f8E4M3ToFloat(u8: number): number {
  return FP8_E4M3_LUT[u8 & 0xff];
}

export function f8E5M2ToFloat(u8: number): number {
  return FP8_E5M2_LUT[u8 & 0xff];
}

export function f16ToFloat(halfUnsigned: number): number {
  const h = halfUnsigned & 0xffff;
  const sign = ((h & 0x8000) << 16) >>> 0;
  const exp = (h >>> 10) & 0x1f;
  let mant = h & 0x03ff;
  if (exp === 0) {
    if (mant === 0) {
      SCRATCH_U32[0] = sign;
      return SCRATCH_F32[0];
    }
    let shift = 0;
    while ((mant & 0x0400) === 0) {
      mant <<= 1;
      shift += 1;
    }
    mant &= 0x03ff;
    const fExp = ((127 - 15 - shift) << 23) >>> 0;
    SCRATCH_U32[0] = (sign | fExp | (mant << 13)) >>> 0;
    return SCRATCH_F32[0];
  }
  if (exp === 31) {
    const fMant = mant === 0 ? 0 : (((mant << 13) | 0x00400000) >>> 0);
    SCRATCH_U32[0] = (sign | 0x7f800000 | fMant) >>> 0;
    return SCRATCH_F32[0];
  }
  const fExp = ((exp + (127 - 15)) << 23) >>> 0;
  SCRATCH_U32[0] = (sign | fExp | (mant << 13)) >>> 0;
  return SCRATCH_F32[0];
}

/**
 * Exact TypeScript equivalent of stable-diffusion.cpp's sd_ggml_rotate_convrot for a single
 * contiguous group of length group in {1, 4, 16, 64, 256}.
 * Self-inverse because H4 is symmetric orthogonal: H4 * H4 = I.
 */
export function rotateConvrotInPlace(values: Float32Array, group: number): void {
  if (group <= 1) return;
  const scale = Math.fround(1.0 / Math.sqrt(group));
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

export function getAvailableDiskBytesForDir(dirPath: string): number {
  let current = path.resolve(dirPath);
  for (let depth = 0; depth < 32; depth += 1) {
    if (existsSync(current)) {
      try {
        const st = statfsSync(current);
        const avail = Number(st.bavail) * Number(st.bsize);
        if (Number.isFinite(avail) && avail >= 0) return avail;
      } catch {
        return -1;
      }
      return -1;
    }
    const parent = path.dirname(current);
    if (parent === current) break;
    current = parent;
  }
  return -1;
}

function noInt8FastPath(isSafetensors: boolean, inputFileSize: number): SafetensorsInt8InspectionResult {
  return {
    isSafetensors,
    hasInt8Tensors: false,
    hasFp8Tensors: false,
    hasDequantTensors: false,
    inputFileSize,
    inputDataStart: 0,
    int8TensorCount: 0,
    fp8TensorCount: 0,
    dequantTensorCount: 0,
    copiedTensorCount: 0,
    droppedAuxTensorCount: 0,
    detectedFormats: [],
    estimatedOutputFileSize: 0,
    requiredDiskBytes: 0,
    preservedMetadata: {},
    outputTensors: [],
    paddedOutputHeaderBytes: Buffer.alloc(0),
  };
}

function isPlainRecord(v: unknown): v is Record<string, unknown> {
  return Boolean(v && typeof v === 'object' && !Array.isArray(v));
}

function asNonNegativeSafeInt(value: unknown, fieldName: string): number {
  if (typeof value === 'number' && Number.isInteger(value) && value >= 0 && value <= Number.MAX_SAFE_INTEGER) {
    return value;
  }
  throw new Error(`Safetensors 정수 필드 오류: ${fieldName}=${String(value)}`);
}

function parseTensorEntry(name: string, rawValue: unknown, dataSize: number): SafetensorsTensorInfo {
  if (!isPlainRecord(rawValue)) {
    throw new Error(`잘못된 Safetensors 텐서 헤더 항목: ${name}`);
  }
  const dtype = rawValue.dtype;
  const shapeList = rawValue.shape;
  const offsetList = rawValue.data_offsets;
  if (typeof dtype !== 'string' || !Array.isArray(shapeList) || !Array.isArray(offsetList)) {
    throw new Error(`Safetensors 텐서 메타데이터 누락: ${name}`);
  }
  if (offsetList.length !== 2) {
    throw new Error(`Safetensors data_offsets 형식 오류: ${name}`);
  }
  const begin = asNonNegativeSafeInt(offsetList[0], `${name}.data_offsets[0]`);
  const end = asNonNegativeSafeInt(offsetList[1], `${name}.data_offsets[1]`);
  if (begin > end || end > dataSize) {
    throw new Error(`Safetensors data_offsets 범위 초과: ${name} [${begin}, ${end}] / ${dataSize}`);
  }
  const shape: number[] = new Array(shapeList.length);
  let elements = 1;
  for (let i = 0; i < shapeList.length; i += 1) {
    const d = asNonNegativeSafeInt(shapeList[i], `${name}.shape[${i}]`);
    shape[i] = d;
    if (d === 0) {
      elements = 0;
    } else if (elements > 0) {
      if (d > Math.floor(Number.MAX_SAFE_INTEGER / elements)) {
        throw new Error(`Safetensors 텐서 차원 곱 오버플로우: ${name}`);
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
    byteLength: end - begin,
  };
}

function readStringProp(
  primary: Record<string, unknown>,
  fallback: Record<string, unknown> | null,
  key: string,
  defVal: string
): string {
  const v1 = primary[key];
  if (typeof v1 === 'string') return v1;
  if (fallback && typeof fallback[key] === 'string') return fallback[key] as string;
  return defVal;
}

function readBoolProp(
  primary: Record<string, unknown>,
  fallback: Record<string, unknown> | null,
  key: string,
  defVal: boolean
): boolean {
  const v1 = primary[key];
  if (typeof v1 === 'boolean') return v1;
  if (fallback && typeof fallback[key] === 'boolean') return fallback[key] as boolean;
  return defVal;
}

function readIntProp(
  primary: Record<string, unknown>,
  fallback: Record<string, unknown> | null,
  key: string,
  defVal: number
): number {
  const v1 = primary[key];
  if (typeof v1 === 'number' && Number.isFinite(v1)) return Math.trunc(v1);
  if (fallback && typeof fallback[key] === 'number' && Number.isFinite(fallback[key])) {
    return Math.trunc(fallback[key] as number);
  }
  return defVal;
}

function extractComfyQuantMeta(root: Record<string, unknown>): ComfyQuantMeta {
  const params = isPlainRecord(root.params) ? root.params : null;
  const format = readStringProp(root, params, 'format', '');
  const convrot = readBoolProp(root, params, 'convrot', false);
  let convrotGroupSize = readIntProp(root, params, 'convrot_groupsize', 0);
  if (convrotGroupSize <= 0) {
    convrotGroupSize = readIntProp(root, params, 'convrot_group_size', 0);
  }
  let blockSize = readIntProp(root, params, 'block_size', 0);
  if (blockSize <= 0) {
    blockSize = readIntProp(root, params, 'group_size', 0);
  }
  return { format, convrot, convrotGroupSize, blockSize };
}

function parseComfyQuantJson(tensorName: string, jsonText: string): ComfyQuantMeta {
  let parsed: unknown;
  try {
    parsed = JSON.parse(jsonText);
  } catch (err) {
    throw new UnsupportedInt8FormatError(
      `comfy_quant JSON 파싱 실패 (${tensorName}): ${err instanceof Error ? err.message : String(err)}`
    );
  }
  if (!isPlainRecord(parsed)) {
    throw new UnsupportedInt8FormatError(`comfy_quant JSON 루트가 객체가 아닙니다: ${tensorName}`);
  }
  return extractComfyQuantMeta(parsed);
}

function parseFileQuantizationMetadata(jsonText: string, out: Map<string, ComfyQuantMeta>): void {
  try {
    const parsed = JSON.parse(jsonText) as unknown;
    if (!isPlainRecord(parsed) || !isPlainRecord(parsed.layers)) return;
    for (const [k, v] of Object.entries(parsed.layers)) {
      if (isPlainRecord(v)) {
        out.set(k, extractComfyQuantMeta(v));
      }
    }
  } catch {
    // Ignore malformed optional _quantization_metadata if per-module comfy_quant is used
  }
}

function modulePrefixForTensor(tensorName: string): string {
  if (tensorName.endsWith('.weight')) {
    return tensorName.slice(0, -'.weight'.length);
  }
  return tensorName;
}

function isSupportedScaleDtype(dtype: string): boolean {
  return dtype === 'F32' || dtype === 'F16' || dtype === 'BF16' || dtype === 'F64';
}

function findScaleTensor(
  weightName: string,
  prefix: string,
  tensors: Map<string, SafetensorsTensorInfo>
): SafetensorsTensorInfo | null {
  const candidates = weightName.endsWith('.weight')
    ? [
        `${prefix}.weight_scale`,
        `${prefix}.scale_weight`,
        `${prefix}.weight_scale_inv`,
        `${prefix}.scale`,
        `${prefix}.scales`,
      ]
    : [
        `${weightName}_scale`,
        `${weightName}.weight_scale`,
        `${weightName}.scale_weight`,
        `${weightName}.weight_scale_inv`,
        `${weightName}.scale`,
      ];
  for (const cand of candidates) {
    const hit = tensors.get(cand);
    if (hit) return hit;
  }
  return null;
}

function isLeadingShapeWithTrailingOnes(shape: number[], dim0: number): boolean {
  if (shape.length === 0 || shape[0] !== dim0) return false;
  for (let i = 1; i < shape.length; i += 1) {
    if (shape[i] !== 1) return false;
  }
  return true;
}

function isTwoDimWithTrailingOnes(shape: number[], dim0: number, dim1: number): boolean {
  if (shape.length < 2 || shape[0] !== dim0 || shape[1] !== dim1) return false;
  for (let i = 2; i < shape.length; i += 1) {
    if (shape[i] !== 1) return false;
  }
  return true;
}

function ceilDiv(a: number, b: number): number {
  return Math.floor((a + b - 1) / b);
}

function formatShape(shape: number[]): string {
  return `[${shape.join(', ')}]`;
}

function resolveScaleLayout(
  sourceDtype: DequantSourceDtype,
  weight: SafetensorsTensorInfo,
  scale: SafetensorsTensorInfo,
  rawFmt: string,
  convrot: boolean,
  convrotGroupSize: number,
  blockSizeHint: number
): Int8TensorPlan {
  const ws = weight.shape;
  const ss = scale.shape;
  const wRank = ws.length;
  const sRank = ss.length;
  const fmtPrefix =
    sourceDtype === 'F8_E4M3' ? 'fp8_e4m3' : sourceDtype === 'F8_E5M2' ? 'fp8_e5m2' : 'int8';
  const explicitBlockwise = rawFmt.endsWith('_blockwise') || rawFmt === 'int8_blockwise';

  // Case 1: Scalar scale ([], [1], [1, 1], ...)
  if (scale.elements === 1) {
    if (explicitBlockwise && blockSizeHint > 0) {
      if (wRank !== 2 || ceilDiv(ws[0], blockSizeHint) !== 1 || ceilDiv(ws[1], blockSizeHint) !== 1) {
        throw new UnsupportedInt8FormatError(
          `${fmtPrefix}_blockwise(block_size=${blockSizeHint}) 텐서 '${weight.name}'의 스케일이 스칼라(1개)로 shape ${formatShape(ws)}와 일치하지 않습니다.`
        );
      }
    }
    const k = wRank >= 2 ? ws[wRank - 1] : weight.elements;
    const formatLabel = convrot
      ? `${fmtPrefix}_convrot_h${convrotGroupSize}`
      : explicitBlockwise
        ? `${fmtPrefix}_blockwise`
        : `${fmtPrefix}_tensorwise`;
    return {
      sourceDtype,
      weight,
      scale,
      scaleMode: 'SCALAR',
      formatLabel,
      convrot,
      convrotGroupSize,
      outerCount: 1,
      rowWidth: weight.elements,
      cols: k,
      blockRows: 0,
      blockCols: 0,
      scaleCols: 0,
    };
  }

  // Case 2: 3D MoE bank [E, N, K] per-expert or per-expert-row
  if (wRank === 3 && !explicitBlockwise) {
    const [e, n, k] = ws;
    if (isLeadingShapeWithTrailingOnes(ss, e)) {
      return {
        sourceDtype,
        weight,
        scale,
        scaleMode: 'PER_ROW',
        formatLabel: convrot ? `${fmtPrefix}_convrot_h${convrotGroupSize}` : `${fmtPrefix}_per_channel`,
        convrot,
        convrotGroupSize,
        outerCount: e,
        rowWidth: n * k,
        cols: k,
        blockRows: 0,
        blockCols: 0,
        scaleCols: 0,
      };
    }
    if (isTwoDimWithTrailingOnes(ss, e, n)) {
      return {
        sourceDtype,
        weight,
        scale,
        scaleMode: 'PER_ROW',
        formatLabel: convrot ? `${fmtPrefix}_convrot_h${convrotGroupSize}` : `${fmtPrefix}_rowwise`,
        convrot,
        convrotGroupSize,
        outerCount: e * n,
        rowWidth: k,
        cols: k,
        blockRows: 0,
        blockCols: 0,
        scaleCols: 0,
      };
    }
  }

  // Case 3: Per-row / per-channel along axis 0: [N], [N, 1], [N, 1, ..., 1]
  if (wRank >= 1 && !explicitBlockwise) {
    const n = ws[0];
    if (n > 0 && isLeadingShapeWithTrailingOnes(ss, n) && (sRank === 1 || sRank === 2 || sRank === wRank)) {
      const inner = Math.floor(weight.elements / n);
      const k = wRank >= 2 ? ws[wRank - 1] : inner;
      const formatLabel = convrot
        ? `${fmtPrefix}_convrot_h${convrotGroupSize}`
        : wRank === 2
          ? `${fmtPrefix}_rowwise`
          : `${fmtPrefix}_per_channel`;
      return {
        sourceDtype,
        weight,
        scale,
        scaleMode: 'PER_ROW',
        formatLabel,
        convrot,
        convrotGroupSize,
        outerCount: n,
        rowWidth: inner,
        cols: k,
        blockRows: 0,
        blockCols: 0,
        scaleCols: 0,
      };
    }
  }

  // Case 4: 2D weight [N, K] per-column [1, K] (non-convrot, non-blockwise)
  if (wRank === 2 && !convrot && !explicitBlockwise && sRank === 2 && ss[0] === 1 && ss[1] === ws[1]) {
    return {
      sourceDtype,
      weight,
      scale,
      scaleMode: 'PER_COL',
      formatLabel: `${fmtPrefix}_per_column`,
      convrot: false,
      convrotGroupSize: 0,
      outerCount: ws[0],
      rowWidth: ws[1],
      cols: ws[1],
      blockRows: 0,
      blockCols: 0,
      scaleCols: 0,
    };
  }

  // Case 5: 2D Blockwise / 1D Row-Groupwise (non-convrot)
  if (wRank === 2 && !convrot) {
    const [n, k] = ws;
    if (n > 0 && k > 0) {
      if (sRank === 2 && ss[0] > 0 && ss[1] > 0) {
        const [s0, s1] = ss;
        if (blockSizeHint > 0) {
          if (s0 === ceilDiv(n, blockSizeHint) && s1 === ceilDiv(k, blockSizeHint)) {
            return {
              sourceDtype,
              weight,
              scale,
              scaleMode: 'BLOCKWISE_2D',
              formatLabel: `${fmtPrefix}_blockwise`,
              convrot: false,
              convrotGroupSize: 0,
              outerCount: n,
              rowWidth: k,
              cols: k,
              blockRows: blockSizeHint,
              blockCols: blockSizeHint,
              scaleCols: s1,
            };
          }
          if (s0 === n && s1 === ceilDiv(k, blockSizeHint)) {
            return {
              sourceDtype,
              weight,
              scale,
              scaleMode: 'BLOCKWISE_2D',
              formatLabel: `${fmtPrefix}_blockwise`,
              convrot: false,
              convrotGroupSize: 0,
              outerCount: n,
              rowWidth: k,
              cols: k,
              blockRows: 1,
              blockCols: blockSizeHint,
              scaleCols: s1,
            };
          }
          if (s0 === ceilDiv(n, blockSizeHint) && s1 === k) {
            return {
              sourceDtype,
              weight,
              scale,
              scaleMode: 'BLOCKWISE_2D',
              formatLabel: `${fmtPrefix}_blockwise`,
              convrot: false,
              convrotGroupSize: 0,
              outerCount: n,
              rowWidth: k,
              cols: k,
              blockRows: blockSizeHint,
              blockCols: 1,
              scaleCols: s1,
            };
          }
          throw new UnsupportedInt8FormatError(
            `${fmtPrefix}_blockwise(block_size=${blockSizeHint}) 스케일 shape 불일치: weight=${weight.name}${formatShape(ws)}, scale=${scale.name}${formatShape(ss)}`
          );
        } else if (n % s0 === 0 && k % s1 === 0) {
          const br = Math.floor(n / s0);
          const bc = Math.floor(k / s1);
          const validBlock =
            (br === 1 && bc > 1) ||
            (br > 1 && bc === br) ||
            (explicitBlockwise && br >= 1 && bc >= 1);
          if (validBlock && br <= 0x7fffffff && bc <= 0x7fffffff && s1 <= 0x7fffffff) {
            return {
              sourceDtype,
              weight,
              scale,
              scaleMode: 'BLOCKWISE_2D',
              formatLabel: `${fmtPrefix}_blockwise`,
              convrot: false,
              convrotGroupSize: 0,
              outerCount: n,
              rowWidth: k,
              cols: k,
              blockRows: br,
              blockCols: bc,
              scaleCols: s1,
            };
          }
        }
      } else if (explicitBlockwise && blockSizeHint > 0 && sRank === 1) {
        const g0 = ceilDiv(n, blockSizeHint);
        const g1 = ceilDiv(k, blockSizeHint);
        if (scale.elements === g0 * g1 && g1 <= 0x7fffffff) {
          return {
            sourceDtype,
            weight,
            scale,
            scaleMode: 'BLOCKWISE_2D',
            formatLabel: `${fmtPrefix}_blockwise`,
            convrot: false,
            convrotGroupSize: 0,
            outerCount: n,
            rowWidth: k,
            cols: k,
            blockRows: blockSizeHint,
            blockCols: blockSizeHint,
            scaleCols: g1,
          };
        }
        if (scale.elements === n * g1 && g1 <= 0x7fffffff) {
          return {
            sourceDtype,
            weight,
            scale,
            scaleMode: 'BLOCKWISE_2D',
            formatLabel: `${fmtPrefix}_blockwise`,
            convrot: false,
            convrotGroupSize: 0,
            outerCount: n,
            rowWidth: k,
            cols: k,
            blockRows: 1,
            blockCols: blockSizeHint,
            scaleCols: g1,
          };
        }
      }
    }
  }

  throw new UnsupportedInt8FormatError(
    `지원되지 않는 ${fmtPrefix.toUpperCase()} 스케일 shape 조합입니다: weight=${weight.name}${formatShape(ws)}, scale=${scale.name}${formatShape(ss)}${
      rawFmt ? `, format=${rawFmt}` : ''
    }${convrot ? ', convrot=true' : ''}`
  );
}

const MODEL_DIFFUSION_PREFIX = 'model.diffusion_model.';

function lookupQuantMeta(
  map: Map<string, ComfyQuantMeta>,
  prefix: string,
  name: string
): ComfyQuantMeta | undefined {
  if (!map || map.size === 0) return undefined;
  let meta = map.get(prefix);
  if (meta) return meta;
  if (prefix !== name) {
    meta = map.get(name);
    if (meta) return meta;
  }
  if (prefix.startsWith(MODEL_DIFFUSION_PREFIX)) {
    const strippedPrefix = prefix.slice(MODEL_DIFFUSION_PREFIX.length);
    meta = map.get(strippedPrefix);
    if (meta) return meta;
    if (prefix !== name && name.startsWith(MODEL_DIFFUSION_PREFIX)) {
      meta = map.get(name.slice(MODEL_DIFFUSION_PREFIX.length));
      if (meta) return meta;
    }
  } else {
    meta = map.get(MODEL_DIFFUSION_PREFIX + prefix);
    if (meta) return meta;
    if (prefix !== name) {
      meta = map.get(MODEL_DIFFUSION_PREFIX + name);
      if (meta) return meta;
    }
  }
  return undefined;
}

function buildDequantTensorPlan(
  weight: SafetensorsTensorInfo,
  tensors: Map<string, SafetensorsTensorInfo>,
  comfyQuantByModule: Map<string, ComfyQuantMeta>,
  fileLevelQuantMeta: Map<string, ComfyQuantMeta>
): Int8TensorPlan {
  const sourceDtype = weight.dtype as DequantSourceDtype;
  const isFp8 = isFp8Dtype(sourceDtype);
  const dtypeTag = isFp8 ? (sourceDtype === 'F8_E4M3' ? 'FP8(E4M3)' : 'FP8(E5M2)') : 'INT8';
  const name = weight.name;
  const prefix = modulePrefixForTensor(name);

  // 1. Reject forbidden asymmetric / sub-byte / smoothquant companion tensors
  for (const suffix of FORBIDDEN_COMPANION_SUFFIXES) {
    const cand = prefix + suffix;
    if (tensors.has(cand)) {
      throw new UnsupportedInt8FormatError(
        `지원되지 않는 ${dtypeTag} 양자화 보조 텐서가 감지되었습니다 (${cand}). 서브바이트(w6a8/w4a8/w4a4) 또는 비대칭(zero_point/pre_quant_scale) 모델은 GGUF 변환 시 노이즈를 유발하므로 차단됩니다.`
      );
    }
  }
  if (!name.endsWith('.weight')) {
    for (const extra of NON_WEIGHT_FORBIDDEN_SUFFIXES) {
      if (tensors.has(name + extra)) {
        throw new UnsupportedInt8FormatError(
          `지원되지 않는 ${dtypeTag} 양자화 보조 텐서가 감지되었습니다: ${name + extra}`
        );
      }
    }
  }

  // 2. Validate byte length matches element count (I8 / F8_E4M3 / F8_E5M2 = 1 byte per element)
  if (weight.elements !== weight.byteLength) {
    throw new UnsupportedInt8FormatError(
      `${sourceDtype} 텐서 바이트 크기와 shape 요소 수가 일치하지 않습니다: ${name} (elements=${weight.elements}, bytes=${weight.byteLength})`
    );
  }

  // 3. Look up comfy_quant metadata (per-module takes precedence over file-level, with model.diffusion_model. fallback)
  let meta = lookupQuantMeta(comfyQuantByModule, prefix, name);
  if (!meta) {
    meta = lookupQuantMeta(fileLevelQuantMeta, prefix, name);
  }

  const rawFmt = meta ? meta.format.trim().toLowerCase() : '';
  const fmtAllowed = isFp8
    ? !rawFmt || SUPPORTED_FP8_FORMATS.has(rawFmt)
    : !rawFmt || SUPPORTED_INT8_FORMATS.has(rawFmt);
  if (!fmtAllowed) {
    throw new UnsupportedInt8FormatError(
      `지원되지 않는 ${dtypeTag} 양자화 포맷입니다: format='${meta?.format}' (tensor='${name}'). 패킹/서브바이트 포맷은 GGUF 변환을 지원하지 않습니다.`
    );
  }

  const convrot = Boolean(meta && meta.convrot);
  const convrotGroupSize = convrot
    ? meta && meta.convrotGroupSize > 0
      ? meta.convrotGroupSize
      : 256
    : 0;
  const blockSizeHint = meta ? meta.blockSize : 0;

  if (convrot) {
    if (rawFmt.endsWith('_blockwise')) {
      throw new UnsupportedInt8FormatError(`ConvRot + blockwise 조합은 지원되지 않습니다: ${name}`);
    }
    if (!isValidConvrotGroupSize(convrotGroupSize)) {
      throw new UnsupportedInt8FormatError(
        `지원되지 않는 ConvRot 그룹 크기입니다 (convrot_groupsize=${convrotGroupSize}, 허용값: 1, 4, 16, 64, 256): ${name}`
      );
    }
    if (weight.shape.length < 2 || weight.shape.length > 3) {
      throw new UnsupportedInt8FormatError(
        `ConvRot 텐서는 2D/3D 가중치만 지원합니다 (rank=${weight.shape.length}): ${name}`
      );
    }
    const k = weight.shape[weight.shape.length - 1];
    if (k <= 0 || k % convrotGroupSize !== 0) {
      throw new UnsupportedInt8FormatError(
        `ConvRot 입력 차원 K(${k})가 convrot_groupsize(${convrotGroupSize})의 배수가 아닙니다: ${name}`
      );
    }
  }

  // 4. Find companion scale tensor (required for I8, optional for F8_E4M3 / F8_E5M2)
  const scale = findScaleTensor(name, prefix, tensors);
  if (!scale) {
    if (isFp8) {
      const k = weight.shape.length >= 2 ? weight.shape[weight.shape.length - 1] : weight.elements;
      return {
        sourceDtype,
        weight,
        scale: null,
        scaleMode: 'NONE',
        formatLabel: sourceDtype === 'F8_E4M3' ? 'fp8_e4m3_unscaled' : 'fp8_e5m2_unscaled',
        convrot,
        convrotGroupSize,
        outerCount: 1,
        rowWidth: weight.elements,
        cols: k,
        blockRows: 0,
        blockCols: 0,
        scaleCols: 0,
      };
    }
    throw new UnsupportedInt8FormatError(
      `INT8 텐서에 대응하는 스케일 텐서(weight_scale / scale_weight / weight_scale_inv)가 누락되었습니다: ${name}`
    );
  }
  if (!isSupportedScaleDtype(scale.dtype)) {
    throw new UnsupportedInt8FormatError(
      `지원되지 않는 ${dtypeTag} 스케일 dtype입니다 (${scale.name}: ${scale.dtype}, 지원: F32/F16/BF16/F64)`
    );
  }
  const expectedScaleBytes = scale.elements * dtypeElementBytes(scale.dtype);
  if (expectedScaleBytes !== scale.byteLength) {
    throw new UnsupportedInt8FormatError(
      `${dtypeTag} 스케일 텐서 바이트 크기가 일치하지 않습니다: ${scale.name} (expected=${expectedScaleBytes}, actual=${scale.byteLength})`
    );
  }
  if (scale.elements <= 0 || scale.elements > MAX_SCALE_ELEMENTS) {
    throw new UnsupportedInt8FormatError(
      `${dtypeTag} 스케일 텐서 요소 수가 비정상입니다: ${scale.name} (elements=${scale.elements})`
    );
  }

  return resolveScaleLayout(sourceDtype, weight, scale, rawFmt, convrot, convrotGroupSize, blockSizeHint);
}

function buildPaddedSafetensorsHeader(
  preservedMeta: Record<string, string>,
  tensors: OutputTensorPlan[]
): Buffer {
  const headerObj: Record<string, unknown> = {};
  if (Object.keys(preservedMeta).length > 0) {
    headerObj.__metadata__ = preservedMeta;
  }
  for (const tp of tensors) {
    headerObj[tp.name] = {
      dtype: tp.outputDtype,
      shape: tp.shape,
      data_offsets: [tp.outputOffset, tp.outputOffset + tp.outputByteLength],
    };
  }
  const raw = Buffer.from(JSON.stringify(headerObj), 'utf8');
  const rem = (8 + raw.length) & 7;
  if (rem === 0) return raw;
  const pad = 8 - rem;
  const padded = Buffer.allocUnsafe(raw.length + pad);
  raw.copy(padded, 0);
  padded.fill(0x20, raw.length);
  return padded;
}

async function readExactAt(fh: FileHandle, buf: Buffer, length: number, position: number): Promise<void> {
  let offset = 0;
  while (offset < length) {
    const { bytesRead } = await fh.read(buf, offset, length - offset, position + offset);
    if (bytesRead <= 0) {
      throw new Error('Safetensors 파일 읽기 중 예기치 않은 EOF가 발생했습니다.');
    }
    offset += bytesRead;
  }
}

async function writeAll(fh: FileHandle, buf: Buffer, length: number): Promise<void> {
  let offset = 0;
  while (offset < length) {
    const { bytesWritten } = await fh.write(buf, offset, length - offset);
    if (bytesWritten <= 0) {
      throw new Error('임시 BF16 Safetensors 파일 쓰기에 실패했습니다.');
    }
    offset += bytesWritten;
  }
}

class BufferedFileWriter {
  private readonly buf: Buffer;
  private used = 0;

  constructor(private readonly fh: FileHandle, capacity = IO_CHUNK_BYTES) {
    this.buf = Buffer.allocUnsafe(capacity);
  }

  async write(src: Buffer, length = src.length): Promise<void> {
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

  async flush(): Promise<void> {
    if (this.used > 0) {
      await writeAll(this.fh, this.buf, this.used);
      this.used = 0;
    }
  }
}

function checkAborted(signal?: AbortSignal): void {
  if (signal?.aborted) {
    throw new DequantCancelledError();
  }
}

/**
 * Parses ONLY the Safetensors header (first 8 bytes LE uint64 length + UTF-8 JSON).
 * Zero overhead when no "I8" tensors exist; validates every INT8 tensor format, comfy_quant
 * metadata, and companion scale tensor up front before creating any temporary files.
 */
export async function inspectSafetensorsInt8(inputPath: string): Promise<SafetensorsInt8InspectionResult> {
  let st;
  try {
    st = statSync(inputPath);
  } catch {
    throw new Error(`입력 Safetensors 파일을 읽을 수 없습니다: ${inputPath}`);
  }
  if (!st.isFile()) {
    throw new Error(`입력 Safetensors 파일을 읽을 수 없습니다: ${inputPath}`);
  }
  const fileSize = st.size;
  if (fileSize < 10) {
    return noInt8FastPath(false, fileSize);
  }

  const fh = await open(inputPath, 'r');
  try {
    const lenBuf = Buffer.allocUnsafe(8);
    await readExactAt(fh, lenBuf, 8, 0);
    const headerLenBig = lenBuf.readBigUInt64LE(0);
    if (
      headerLenBig <= 1n ||
      headerLenBig > BigInt(MAX_HEADER_BYTES) ||
      headerLenBig > BigInt(fileSize) - 8n
    ) {
      return noInt8FastPath(false, fileSize);
    }
    const headerLen = Number(headerLenBig);
    const headerBytes = Buffer.allocUnsafe(headerLen);
    await readExactAt(fh, headerBytes, headerLen, 8);

    let parsedRoot: unknown;
    try {
      parsedRoot = JSON.parse(headerBytes.toString('utf8'));
    } catch {
      return noInt8FastPath(false, fileSize);
    }
    if (!isPlainRecord(parsedRoot)) {
      return noInt8FastPath(false, fileSize);
    }

    const dataStart = 8 + headerLen;
    const dataSize = fileSize - dataStart;

    let hasAnyI8 = false;
    let hasAnyFp8 = false;
    for (const [key, val] of Object.entries(parsedRoot)) {
      if (key === '__metadata__') continue;
      if (!isPlainRecord(val)) continue;
      if (val.dtype === 'I8') {
        hasAnyI8 = true;
      } else if (isFp8Dtype(val.dtype as string)) {
        const shp = Array.isArray(val.shape) ? val.shape : [];
        let elems = 1;
        for (const d of shp) {
          if (typeof d === 'number') elems *= d;
        }
        if (!isScaledFp8MarkerTensor(key, elems)) {
          hasAnyFp8 = true;
        }
      }
      if (hasAnyI8 && hasAnyFp8) break;
    }
    if (!hasAnyI8 && !hasAnyFp8) {
      return noInt8FastPath(true, fileSize);
    }

    // Parse __metadata__ & optional _quantization_metadata
    const preservedMeta: Record<string, string> = {};
    const fileLevelQuantMeta = new Map<string, ComfyQuantMeta>();
    const rawMeta = parsedRoot.__metadata__;
    if (isPlainRecord(rawMeta)) {
      for (const [mk, mv] of Object.entries(rawMeta)) {
        if (typeof mv !== 'string') continue;
        if (mk === '_quantization_metadata') {
          parseFileQuantizationMetadata(mv, fileLevelQuantMeta);
        } else {
          preservedMeta[mk] = mv;
        }
      }
    }

    const tensors = new Map<string, SafetensorsTensorInfo>();
    for (const [name, val] of Object.entries(parsedRoot)) {
      if (name === '__metadata__') continue;
      tensors.set(name, parseTensorEntry(name, val, dataSize));
    }

    // Read per-module *.comfy_quant U8 JSON tensors
    const comfyQuantByModule = new Map<string, ComfyQuantMeta>();
    const allComfyQuantTensorNames = new Set<string>();
    for (const ti of tensors.values()) {
      if (!ti.name.endsWith('.comfy_quant')) continue;
      allComfyQuantTensorNames.add(ti.name);
      if (ti.dtype !== 'U8') {
        throw new UnsupportedInt8FormatError(
          `양자화 모델의 comfy_quant 메타데이터 dtype이 U8이 아닙니다: ${ti.name} (${ti.dtype})`
        );
      }
      if (ti.byteLength <= 0 || ti.byteLength > MAX_COMFY_QUANT_BYTES) {
        throw new UnsupportedInt8FormatError(
          `양자화 모델의 comfy_quant 메타데이터 크기가 올바르지 않습니다: ${ti.name} (${ti.byteLength} bytes)`
        );
      }
      const jsonBytes = Buffer.allocUnsafe(ti.byteLength);
      await readExactAt(fh, jsonBytes, ti.byteLength, dataStart + ti.begin);
      const meta = parseComfyQuantJson(ti.name, jsonBytes.toString('utf8'));
      const modulePrefix = ti.name.slice(0, -'.comfy_quant'.length);
      comfyQuantByModule.set(modulePrefix, meta);
    }

    // Plan every I8 and FP8 (F8_E4M3 / F8_E5M2) tensor
    const dequantPlans = new Map<string, Int8TensorPlan>();
    const consumedAuxTensors = new Set<string>();
    const detectedFormatsSet = new Set<string>();
    let int8TensorCount = 0;
    let fp8TensorCount = 0;

    const markOptionalAuxDrop = (candidate: string) => {
      if (tensors.has(candidate)) consumedAuxTensors.add(candidate);
    };

    for (const ti of tensors.values()) {
      if (hasAnyFp8 && isScaledFp8MarkerTensor(ti.name, ti.elements)) {
        consumedAuxTensors.add(ti.name);
        continue;
      }
      if (!isDequantizableDtype(ti.dtype)) continue;
      const plan = buildDequantTensorPlan(ti, tensors, comfyQuantByModule, fileLevelQuantMeta);
      dequantPlans.set(ti.name, plan);
      if (ti.dtype === 'I8') {
        int8TensorCount += 1;
      } else {
        fp8TensorCount += 1;
      }
      detectedFormatsSet.add(plan.formatLabel);
      if (plan.scale) {
        consumedAuxTensors.add(plan.scale.name);
      }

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

    // Build output tensor list
    const outputList: OutputTensorPlan[] = [];
    let copiedCount = 0;
    for (const ti of tensors.values()) {
      if (consumedAuxTensors.has(ti.name)) continue;
      const dqPlan = dequantPlans.get(ti.name) ?? null;
      if (dqPlan) {
        if (ti.elements > Math.floor(Number.MAX_SAFE_INTEGER / 2)) {
          throw new UnsupportedInt8FormatError(`BF16 출력 크기 오버플로우: ${ti.name}`);
        }
        const bf16Bytes = ti.elements * 2;
        outputList.push({
          name: ti.name,
          outputDtype: 'BF16',
          shape: ti.shape,
          outputByteLength: bf16Bytes,
          sourceTensor: ti,
          int8Plan: dqPlan,
          outputOffset: 0,
        });
      } else {
        outputList.push({
          name: ti.name,
          outputDtype: ti.dtype,
          shape: ti.shape,
          outputByteLength: ti.byteLength,
          sourceTensor: ti,
          int8Plan: null,
          outputOffset: 0,
        });
        copiedCount += 1;
      }
    }

    // Stable-sort output tensors by element size descending (8 -> 4 -> 2 -> 1) for natural 8-byte mmap alignment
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
      hasInt8Tensors: int8TensorCount > 0,
      hasFp8Tensors: fp8TensorCount > 0,
      hasDequantTensors: int8TensorCount + fp8TensorCount > 0,
      inputFileSize: fileSize,
      inputDataStart: dataStart,
      int8TensorCount,
      fp8TensorCount,
      dequantTensorCount: int8TensorCount + fp8TensorCount,
      copiedTensorCount: copiedCount,
      droppedAuxTensorCount: consumedAuxTensors.size,
      detectedFormats: Array.from(detectedFormatsSet),
      estimatedOutputFileSize: estimatedOutputSize,
      requiredDiskBytes,
      preservedMetadata: preservedMeta,
      outputTensors: outputList,
      paddedOutputHeaderBytes: paddedHeader,
    };
  } finally {
    await fh.close();
  }
}

async function readScaleTensorAsFloat(
  fh: FileHandle,
  dataStart: number,
  scale: SafetensorsTensorInfo
): Promise<Float32Array> {
  const count = scale.elements;
  const elemBytes = dtypeElementBytes(scale.dtype);
  const raw = Buffer.allocUnsafe(count * elemBytes);
  await readExactAt(fh, raw, raw.length, dataStart + scale.begin);

  const out = new Float32Array(count);
  const checkFinite = (idx: number, v: number) => {
    if (!Number.isFinite(v)) {
      throw new UnsupportedInt8FormatError(
        `INT8 스케일 텐서에 비정상(NaN/Inf) 값이 포함되어 있습니다: ${scale.name}[${idx}]=${v}`
      );
    }
  };

  switch (scale.dtype) {
    case 'F32':
      for (let i = 0; i < count; i += 1) {
        const v = raw.readFloatLE(i * 4);
        checkFinite(i, v);
        out[i] = v;
      }
      break;
    case 'BF16':
      for (let i = 0; i < count; i += 1) {
        const h = raw.readUInt16LE(i * 2);
        const v = bf16ToFloat(h);
        checkFinite(i, v);
        out[i] = v;
      }
      break;
    case 'F16':
      for (let i = 0; i < count; i += 1) {
        const h = raw.readUInt16LE(i * 2);
        const v = f16ToFloat(h);
        checkFinite(i, v);
        out[i] = v;
      }
      break;
    case 'F64':
      for (let i = 0; i < count; i += 1) {
        SCRATCH_F64_DV.setFloat64(0, raw.readDoubleLE(i * 8), true);
        const v = Math.fround(SCRATCH_F64[0]);
        checkFinite(i, v);
        out[i] = v;
      }
      break;
    default:
      throw new UnsupportedInt8FormatError(`지원되지 않는 스케일 dtype: ${scale.dtype}`);
  }
  return out;
}

async function streamCopyExact(
  fh: FileHandle,
  srcOffset: number,
  totalBytes: number,
  writer: BufferedFileWriter,
  copyBuf: Buffer,
  signal?: AbortSignal
): Promise<void> {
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

async function streamDequantizeConvrot(
  fh: FileHandle,
  startPos: number,
  plan: Int8TensorPlan,
  scales: Float32Array | null,
  writer: BufferedFileWriter,
  i8Buf: Buffer,
  i8View: Int8Array,
  bf16Buf: Buffer,
  groupBuf: Float32Array,
  signal?: AbortSignal
): Promise<void> {
  const group = plan.convrotGroupSize;
  const k = plan.cols;
  const totalRows = Math.floor(plan.weight.elements / k);
  const maxChunkElems = Math.floor(i8Buf.length / group) * group;
  const fp8Lut =
    plan.sourceDtype === 'F8_E4M3'
      ? FP8_E4M3_LUT
      : plan.sourceDtype === 'F8_E5M2'
        ? FP8_E5M2_LUT
        : null;
  let pos = startPos;

  for (let row = 0; row < totalRows; row += 1) {
    if ((row & 127) === 0) checkAborted(signal);
    const s =
      plan.scaleMode === 'NONE' || !scales
        ? 1.0
        : plan.scaleMode === 'SCALAR'
          ? scales[0]
          : scales[Math.floor((row * k) / plan.rowWidth)];

    let col = 0;
    while (col < k) {
      const n = Math.min(maxChunkElems, k - col);
      await readExactAt(fh, i8Buf, n, pos);
      pos += n;
      if (group <= 1) {
        for (let i = 0; i < n; i += 1) {
          const rawVal = fp8Lut ? fp8Lut[i8Buf[i]] : i8View[i];
          const bf = floatToBf16Bits(plan.scaleMode === 'NONE' ? rawVal : Math.fround(rawVal * s));
          const p = i << 1;
          bf16Buf[p] = bf & 0xff;
          bf16Buf[p + 1] = (bf >>> 8) & 0xff;
        }
      } else {
        for (let base = 0; base < n; base += group) {
          for (let g = 0; g < group; g += 1) {
            const rawVal = fp8Lut ? fp8Lut[i8Buf[base + g]] : i8View[base + g];
            groupBuf[g] = plan.scaleMode === 'NONE' ? rawVal : Math.fround(rawVal * s);
          }
          rotateConvrotInPlace(groupBuf, group);
          for (let g = 0; g < group; g += 1) {
            const bf = floatToBf16Bits(groupBuf[g]);
            const p = (base + g) << 1;
            bf16Buf[p] = bf & 0xff;
            bf16Buf[p + 1] = (bf >>> 8) & 0xff;
          }
        }
      }
      await writer.write(bf16Buf, n << 1);
      col += n;
    }
  }
}

async function streamDequantizeInt8Tensor(
  fh: FileHandle,
  dataStart: number,
  plan: Int8TensorPlan,
  scales: Float32Array | null,
  writer: BufferedFileWriter,
  i8Buf: Buffer,
  i8View: Int8Array,
  bf16Buf: Buffer,
  convrotBuf: Float32Array,
  signal?: AbortSignal
): Promise<void> {
  const totalElems = plan.weight.elements;
  if (totalElems <= 0) return;

  let pos = dataStart + plan.weight.begin;

  if (plan.convrot) {
    await streamDequantizeConvrot(fh, pos, plan, scales, writer, i8Buf, i8View, bf16Buf, convrotBuf, signal);
    return;
  }

  const fp8Lut =
    plan.sourceDtype === 'F8_E4M3'
      ? FP8_E4M3_LUT
      : plan.sourceDtype === 'F8_E5M2'
        ? FP8_E5M2_LUT
        : null;

  switch (plan.scaleMode) {
    case 'NONE': {
      let remaining = totalElems;
      while (remaining > 0) {
        checkAborted(signal);
        const n = Math.min(i8Buf.length, remaining);
        await readExactAt(fh, i8Buf, n, pos);
        pos += n;
        for (let i = 0; i < n; i += 1) {
          const val = fp8Lut ? fp8Lut[i8Buf[i]] : i8View[i];
          const bf = floatToBf16Bits(val);
          const p = i << 1;
          bf16Buf[p] = bf & 0xff;
          bf16Buf[p + 1] = (bf >>> 8) & 0xff;
        }
        await writer.write(bf16Buf, n << 1);
        remaining -= n;
      }
      break;
    }
    case 'SCALAR': {
      const s = scales![0];
      let remaining = totalElems;
      while (remaining > 0) {
        checkAborted(signal);
        const n = Math.min(i8Buf.length, remaining);
        await readExactAt(fh, i8Buf, n, pos);
        pos += n;
        if (fp8Lut) {
          for (let i = 0; i < n; i += 1) {
            const bf = floatToBf16Bits(Math.fround(fp8Lut[i8Buf[i]] * s));
            const p = i << 1;
            bf16Buf[p] = bf & 0xff;
            bf16Buf[p + 1] = (bf >>> 8) & 0xff;
          }
        } else {
          for (let i = 0; i < n; i += 1) {
            const bf = floatToBf16Bits(Math.fround(i8View[i] * s));
            const p = i << 1;
            bf16Buf[p] = bf & 0xff;
            bf16Buf[p + 1] = (bf >>> 8) & 0xff;
          }
        }
        await writer.write(bf16Buf, n << 1);
        remaining -= n;
      }
      break;
    }
    case 'PER_ROW': {
      const outerCount = plan.outerCount;
      const rowWidth = plan.rowWidth;
      for (let row = 0; row < outerCount; row += 1) {
        if ((row & 255) === 0) checkAborted(signal);
        const s = scales![row];
        let rem = rowWidth;
        while (rem > 0) {
          const n = Math.min(i8Buf.length, rem);
          await readExactAt(fh, i8Buf, n, pos);
          pos += n;
          if (fp8Lut) {
            for (let i = 0; i < n; i += 1) {
              const bf = floatToBf16Bits(Math.fround(fp8Lut[i8Buf[i]] * s));
              const p = i << 1;
              bf16Buf[p] = bf & 0xff;
              bf16Buf[p + 1] = (bf >>> 8) & 0xff;
            }
          } else {
            for (let i = 0; i < n; i += 1) {
              const bf = floatToBf16Bits(Math.fround(i8View[i] * s));
              const p = i << 1;
              bf16Buf[p] = bf & 0xff;
              bf16Buf[p + 1] = (bf >>> 8) & 0xff;
            }
          }
          await writer.write(bf16Buf, n << 1);
          rem -= n;
        }
      }
      break;
    }
    case 'PER_COL': {
      const rows = plan.outerCount;
      const cols = plan.cols;
      for (let row = 0; row < rows; row += 1) {
        if ((row & 255) === 0) checkAborted(signal);
        let col = 0;
        while (col < cols) {
          const n = Math.min(i8Buf.length, cols - col);
          await readExactAt(fh, i8Buf, n, pos);
          pos += n;
          if (fp8Lut) {
            for (let i = 0; i < n; i += 1) {
              const bf = floatToBf16Bits(Math.fround(fp8Lut[i8Buf[i]] * scales![col + i]));
              const p = i << 1;
              bf16Buf[p] = bf & 0xff;
              bf16Buf[p + 1] = (bf >>> 8) & 0xff;
            }
          } else {
            for (let i = 0; i < n; i += 1) {
              const bf = floatToBf16Bits(Math.fround(i8View[i] * scales![col + i]));
              const p = i << 1;
              bf16Buf[p] = bf & 0xff;
              bf16Buf[p + 1] = (bf >>> 8) & 0xff;
            }
          }
          await writer.write(bf16Buf, n << 1);
          col += n;
        }
      }
      break;
    }
    case 'BLOCKWISE_2D': {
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
            const run = Math.min(n - idx, bc - offsetInBlk);
            const s = scales![scaleRowBase + blkCol];
            const end = idx + run;
            if (fp8Lut) {
              for (let i = idx; i < end; i += 1) {
                const bf = floatToBf16Bits(Math.fround(fp8Lut[i8Buf[i]] * s));
                const p = i << 1;
                bf16Buf[p] = bf & 0xff;
                bf16Buf[p + 1] = (bf >>> 8) & 0xff;
              }
            } else {
              for (let i = idx; i < end; i += 1) {
                const bf = floatToBf16Bits(Math.fround(i8View[i] * s));
                const p = i << 1;
                bf16Buf[p] = bf & 0xff;
                bf16Buf[p + 1] = (bf >>> 8) & 0xff;
              }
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

/**
 * Streams dequantization of all INT8 and FP8 (F8_E4M3 / F8_E5M2) tensors in inputPath to BF16 in outputPath.
 * Checks availableDiskBytes BEFORE creating outputPath and deletes partial outputPath on any failure or cancellation.
 */
export async function dequantizeSafetensorsInt8ToBf16(
  inputPath: string,
  outputPath: string,
  opts: DequantizeToBf16Options = {}
): Promise<SafetensorsDequantizeSummary> {
  const inspection = opts.inspection ?? (await inspectSafetensorsInt8(inputPath));
  if (!inspection.hasDequantTensors) {
    throw new Error(`입력 파일에 INT8/FP8 역양자화 대상 텐서가 없습니다: ${inputPath}`);
  }

  const labelTag =
    inspection.hasInt8Tensors && inspection.hasFp8Tensors
      ? 'INT8/FP8'
      : inspection.hasFp8Tensors
        ? 'FP8'
        : 'INT8';

  const outParent = path.dirname(outputPath);
  const availBytes =
    typeof opts.availableDiskBytes === 'number'
      ? opts.availableDiskBytes
      : getAvailableDiskBytesForDir(outParent);
  if (availBytes >= 0 && availBytes < inspection.requiredDiskBytes) {
    const reqGb = (inspection.requiredDiskBytes / (1024 * 1024 * 1024)).toFixed(2);
    const availGb = (availBytes / (1024 * 1024 * 1024)).toFixed(2);
    throw new InsufficientDiskSpaceError(
      inspection.requiredDiskBytes,
      availBytes,
      `${labelTag} → BF16 역양자화 임시 공간이 부족합니다 (필요 약 ${reqGb} GB, 여유 ${availGb} GB). 저장 공간을 확보한 뒤 다시 시도해 주세요.`
    );
  }

  await mkdir(outParent, { recursive: true });
  if (existsSync(outputPath)) {
    try {
      unlinkSync(outputPath);
    } catch {
      // Overwrite below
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

  let inFh: FileHandle | null = null;
  let outFh: FileHandle | null = null;

  try {
    inFh = await open(inputPath, 'r');
    outFh = await open(outputPath, 'w');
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
        status: `${labelTag} → BF16 역양자화 전처리 시작 (${inspection.dequantTensorCount}개 텐서, ${inspection.detectedFormats.join(', ')})`,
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
        const scales = plan.int8Plan.scale
          ? await readScaleTensorAsFloat(inFh, inspection.inputDataStart, plan.int8Plan.scale)
          : null;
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
      const pct = Math.min(100, Math.floor((writtenDataBytes * 100) / totalDataBytes));
      if (opts.onProgress && (pct > lastReportedPct || tIdx + 1 === totalTensors)) {
        lastReportedPct = pct;
        opts.onProgress({
          percent: pct,
          doneTensors: tIdx + 1,
          totalTensors,
          writtenBytes: writtenDataBytes,
          totalBytes: totalDataBytes,
          status: `${labelTag} → BF16 역양자화 전처리 중 (${tIdx + 1}/${totalTensors})`,
        });
      }
    }

    await writer.flush();
    completed = true;
  } finally {
    if (outFh) {
      await outFh.close().catch(() => undefined);
    }
    if (inFh) {
      await inFh.close().catch(() => undefined);
    }
    if (!completed && existsSync(outputPath)) {
      try {
        unlinkSync(outputPath);
      } catch {
        // Ignore cleanup failure
      }
    }
  }

  const actualLen = statSync(outputPath).size;
  if (actualLen !== inspection.estimatedOutputFileSize) {
    try {
      unlinkSync(outputPath);
    } catch {
      // Ignore cleanup failure
    }
    throw new Error(
      `임시 BF16 Safetensors 출력 크기 불일치: actual=${actualLen}, expected=${inspection.estimatedOutputFileSize}`
    );
  }

  return {
    outputPath,
    int8TensorCount: inspection.int8TensorCount,
    fp8TensorCount: inspection.fp8TensorCount,
    dequantTensorCount: inspection.dequantTensorCount,
    copiedTensorCount: inspection.copiedTensorCount,
    droppedAuxTensorCount: inspection.droppedAuxTensorCount,
    outputFileSize: actualLen,
    detectedFormats: inspection.detectedFormats,
  };
}

export const inspectSafetensorsDequant = inspectSafetensorsInt8;
export const dequantizeSafetensorsToBf16 = dequantizeSafetensorsInt8ToBf16;
