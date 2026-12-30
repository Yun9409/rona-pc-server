import { execFile } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import {
  copyFileSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  renameSync,
  rmSync,
  writeFileSync,
} from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { promisify } from 'node:util';
import { appRoot } from './config';

const execFileAsync = promisify(execFile);

export const TARGET_VOICE_SAMPLE_RATE = 24000;
export const STT_SAMPLE_RATE = 16000;
const LEGACY_MIGRATION_MARKER_FILE = '.legacy-migrated-v1';
const ALLOWED_FFMPEG_EXTENSIONS = new Set([
  '.wav',
  '.mp3',
  '.m4a',
  '.ogg',
  '.opus',
  '.flac',
  '.webm',
  '.aac',
  '.mp4',
  '.wma',
]);
const IS_WIN_FS = process.platform === 'win32';
const voiceBankDirLocks = new Map<string, Promise<void>>();
const voiceBankInFlightIds = new Map<string, Set<string>>();

function normalizeVoiceBankLockKey(dir: string): string {
  const resolved = path.resolve(dir);
  return IS_WIN_FS ? resolved.toLowerCase() : resolved;
}

function getInFlightVoiceIdSet(dir: string): Set<string> {
  const key = normalizeVoiceBankLockKey(dir);
  let set = voiceBankInFlightIds.get(key);
  if (!set) {
    set = new Set<string>();
    voiceBankInFlightIds.set(key, set);
  }
  return set;
}

function withVoiceBankDirLock<T>(dir: string, fn: () => Promise<T> | T): Promise<T> {
  const key = normalizeVoiceBankLockKey(dir);
  const prev = voiceBankDirLocks.get(key) ?? Promise.resolve();
  let releaseLock!: () => void;
  const next = new Promise<void>((resolve) => {
    releaseLock = resolve;
  });
  const chained = prev.then(() => next);
  voiceBankDirLocks.set(key, chained);
  return prev
    .then(fn)
    .finally(() => {
      releaseLock();
      if (voiceBankDirLocks.get(key) === chained) {
        voiceBankDirLocks.delete(key);
      }
    });
}

function legacyMigrationMarkerFile(dir: string): string {
  return path.join(dir, LEGACY_MIGRATION_MARKER_FILE);
}

export function sanitizeAudioExtension(fileName?: string): string {
  const rawExt = path.extname(String(fileName || '').trim()).toLowerCase();
  return ALLOWED_FFMPEG_EXTENSIONS.has(rawExt) ? rawExt : '.bin';
}
const SILENCE_RMS_THRESHOLD = Math.pow(10, -40 / 20); // -40 dBFS = 0.01
const TARGET_RMS_LEVEL = Math.pow(10, -20 / 20); // -20 dBFS = 0.1
const MAX_GAIN_LINEAR = Math.pow(10, 12 / 20); // +12 dB
const PEAK_CEILING_LINEAR = Math.pow(10, -3 / 20); // -3 dBFS ≈ 0.70794578
const MIN_DURATION_SEC = 0.8;
const MAX_DURATION_SEC = 15.0;
const CROP_SEARCH_START_SEC = 6.0;
const LEADING_PAD_MS = 60;
const TRAILING_PAD_MS = 180;
const FRAME_MS = 20;

export interface VoiceBankTombstone {
  id: string;
  deletedAt: number;
  name?: string;
  elevenLabsVoiceId?: string;
}

const VOICE_BANK_TOMBSTONE_TTL_MS = 90 * 24 * 60 * 60 * 1000;

export interface VoiceBankEntry {
  id: string;
  name: string;
  characterId?: string;
  source: 'upload' | 'elevenlabs_pull' | 'recorded' | 'other';
  sourceFileName?: string;
  elevenLabsVoiceId?: string;
  elevenLabsHistoryItemId?: string;
  promptText: string;
  language: string;
  sampleRate: number;
  durationSec: number;
  wavFile: string;
  savedFilePath?: string;
  wav16kFile?: string;
  embeddingFile?: string;
  hasEmbedding: boolean;
  peaks?: number[];
  createdAt: number;
  updatedAt: number;
}

export interface ConditionReferenceAudioInput {
  buffer: Buffer;
  mimeType?: string;
  fileName?: string;
  pcmSampleRate?: number;
  trimStartSec?: number;
  trimEndSec?: number;
  runtimeDir?: string;
}

export interface ConditionReferenceAudioResult {
  wav44k: Buffer;
  wav16k: Buffer;
  sampleRate: number;
  durationSec: number;
  originalDurationSec: number;
  trimmedLeadingSec: number;
  trimmedTrailingSec: number;
  gainDb: number;
  peakLinear: number;
  peaks: number[];
}

export interface DecodedAudio {
  samples: Float32Array;
  sampleRate: number;
}

export function voicesDir(customRoot?: string): string {
  return path.join(customRoot || appRoot(), 'voices');
}

function voicesIndexFile(dir: string): string {
  return path.join(dir, 'index.json');
}

function voicesTombstonesFile(dir: string): string {
  return path.join(dir, 'tombstones.json');
}

function promptTextFile(dir: string): string {
  return path.join(dir, 'prompt_text');
}

export function isValidVoiceId(id: string): boolean {
  return /^[a-zA-Z0-9_-]{1,64}$/.test(id);
}

function sanitizeVoiceId(raw?: string): string {
  if (raw) {
    const cleaned = raw.trim().replace(/[^a-zA-Z0-9_-]+/g, '_').replace(/^_+|_+$/g, '').slice(0, 48);
    if (cleaned && isValidVoiceId(cleaned)) return cleaned;
  }
  return `v_${Date.now().toString(36)}_${randomBytes(4).toString('hex')}`;
}

function atomicWriteFile(filePath: string, data: string | Buffer): void {
  mkdirSync(path.dirname(filePath), { recursive: true });
  const tmp = `${filePath}.${process.pid}.${randomBytes(4).toString('hex')}.tmp`;
  writeFileSync(tmp, data);
  renameSync(tmp, filePath);
}

export type WavParseFailureCode =
  | 'buffer_too_short'
  | 'invalid_riff_wave_header'
  | 'missing_fmt_chunk'
  | 'invalid_fmt_chunk'
  | 'missing_data_chunk'
  | 'unsupported_audio_format'
  | 'unsupported_bit_depth'
  | 'zero_audio_samples';

export class WavParseError extends Error {
  readonly code: WavParseFailureCode;

  constructor(code: WavParseFailureCode, message: string) {
    super(message);
    this.name = 'WavParseError';
    this.code = code;
  }
}

export type WavHeaderInfo =
  | {
      ok: true;
      audioFormat: number;
      channels: number;
      sampleRate: number;
      bitsPerSample: number;
      dataOffset: number;
      dataSize: number;
      bytesPerSample: number;
      frameStride: number;
      totalFrames: number;
    }
  | {
      ok: false;
      code: WavParseFailureCode;
      reason: string;
      isWavHeader: boolean;
    };

export type ParseWavResult =
  | {
      ok: true;
      audio: DecodedAudio;
      audioFormat: number;
      channels: number;
      bitsPerSample: number;
    }
  | {
      ok: false;
      code: WavParseFailureCode;
      reason: string;
      isWavHeader: boolean;
    };

export function inspectWavHeader(buf: Buffer): WavHeaderInfo {
  if (!buf || buf.length < 44) {
    return {
      ok: false,
      code: 'buffer_too_short',
      reason: 'WAV 데이터 길이가 최소 헤더 크기인 44바이트보다 짧습니다.',
      isWavHeader: false,
    };
  }
  if (buf.toString('ascii', 0, 4) !== 'RIFF' || buf.toString('ascii', 8, 12) !== 'WAVE') {
    return {
      ok: false,
      code: 'invalid_riff_wave_header',
      reason: '유효한 RIFF/WAVE 헤더가 아닙니다.',
      isWavHeader: false,
    };
  }

  let foundFmt = false;
  let foundData = false;
  let audioFormat = 0;
  let numChannels = 0;
  let sampleRate = 0;
  let bitsPerSample = 0;
  let dataOffset = -1;
  let dataSize = 0;

  let offset = 12;
  while (offset + 8 <= buf.length) {
    const chunkId = buf.toString('ascii', offset, offset + 4);
    const chunkSize = buf.readUInt32LE(offset + 4);
    const bodyStart = offset + 8;
    const bodyEnd = Math.min(buf.length, bodyStart + chunkSize);

    if (chunkId === 'fmt ') {
      if (chunkSize < 16 || bodyStart + 16 > buf.length) {
        return {
          ok: false,
          code: 'invalid_fmt_chunk',
          reason: 'WAV 포맷 청크가 손상되었거나 크기가 부족합니다.',
          isWavHeader: true,
        };
      }
      foundFmt = true;
      audioFormat = buf.readUInt16LE(bodyStart);
      numChannels = buf.readUInt16LE(bodyStart + 2);
      sampleRate = buf.readUInt32LE(bodyStart + 4);
      bitsPerSample = buf.readUInt16LE(bodyStart + 14);
      if (audioFormat === 0xfffe && chunkSize >= 40 && bodyStart + 40 <= buf.length) {
        // WAVE_FORMAT_EXTENSIBLE: subFormat GUID 첫 2바이트 확인
        audioFormat = buf.readUInt16LE(bodyStart + 24);
      }
    } else if (chunkId === 'data') {
      foundData = true;
      dataOffset = bodyStart;
      dataSize = bodyEnd - bodyStart;
    }

    if (foundFmt && foundData) break;
    const nextOffset = bodyStart + chunkSize + (chunkSize % 2);
    if (nextOffset <= offset) break;
    offset = nextOffset;
  }

  if (!foundFmt) {
    return {
      ok: false,
      code: 'missing_fmt_chunk',
      reason: 'WAV 포맷 청크가 없습니다.',
      isWavHeader: true,
    };
  }
  if (numChannels <= 0 || sampleRate <= 0 || bitsPerSample <= 0) {
    return {
      ok: false,
      code: 'invalid_fmt_chunk',
      reason: 'WAV 채널 수, 샘플레이트 또는 비트 심도 값이 올바르지 않습니다.',
      isWavHeader: true,
    };
  }
  if (audioFormat === 1) {
    if (bitsPerSample !== 8 && bitsPerSample !== 16 && bitsPerSample !== 24 && bitsPerSample !== 32) {
      return {
        ok: false,
        code: 'unsupported_bit_depth',
        reason: `지원하지 않는 PCM 비트 심도입니다: ${bitsPerSample}bit`,
        isWavHeader: true,
      };
    }
  } else if (audioFormat === 3) {
    if (bitsPerSample !== 32 && bitsPerSample !== 64) {
      return {
        ok: false,
        code: 'unsupported_bit_depth',
        reason: `지원하지 않는 IEEE Float 비트 심도입니다: ${bitsPerSample}bit`,
        isWavHeader: true,
      };
    }
  } else {
    return {
      ok: false,
      code: 'unsupported_audio_format',
      reason: `지원하지 않는 WAV 오디오 포맷 코드입니다: ${audioFormat}`,
      isWavHeader: true,
    };
  }

  if (!foundData || dataOffset < 0) {
    return {
      ok: false,
      code: 'missing_data_chunk',
      reason: 'WAV 오디오 데이터 청크가 없습니다.',
      isWavHeader: true,
    };
  }

  const bytesPerSample = Math.floor(bitsPerSample / 8);
  const frameStride = bytesPerSample * numChannels;
  if (frameStride <= 0) {
    return {
      ok: false,
      code: 'invalid_fmt_chunk',
      reason: 'WAV 프레임 크기를 계산할 수 없습니다.',
      isWavHeader: true,
    };
  }

  const totalFrames = Math.floor(dataSize / frameStride);
  if (dataSize <= 0 || totalFrames <= 0) {
    return {
      ok: false,
      code: 'zero_audio_samples',
      reason: 'WAV 파일에 유효한 오디오 샘플이 없습니다.',
      isWavHeader: true,
    };
  }

  return {
    ok: true,
    audioFormat,
    channels: numChannels,
    sampleRate,
    bitsPerSample,
    dataOffset,
    dataSize,
    bytesPerSample,
    frameStride,
    totalFrames,
  };
}

export function parseWavBufferDetailed(buf: Buffer): ParseWavResult {
  const header = inspectWavHeader(buf);
  if (!header.ok) {
    return header;
  }

  const {
    audioFormat,
    channels: numChannels,
    sampleRate,
    bitsPerSample,
    dataOffset,
    bytesPerSample,
    frameStride,
    totalFrames,
  } = header;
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
          let raw = b0 | (b1 << 8) | (b2 << 16);
          if (raw & 0x800000) raw |= ~0xffffff;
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
      }
      sum += Number.isFinite(val) ? val : 0;
    }
    mono[i] = Math.max(-1, Math.min(1, sum / numChannels));
  }

  return {
    ok: true,
    audio: { samples: mono, sampleRate },
    audioFormat,
    channels: numChannels,
    bitsPerSample,
  };
}

export function parseWavBuffer(buf: Buffer): DecodedAudio {
  const result = parseWavBufferDetailed(buf);
  if (!result.ok) {
    throw new WavParseError(result.code, result.reason);
  }
  return result.audio;
}

export function encodeWav16BitMono(samples: Float32Array, sampleRate: number): Buffer {
  const numSamples = samples.length;
  const dataBytes = numSamples * 2;
  const buf = Buffer.alloc(44 + dataBytes);

  buf.write('RIFF', 0, 4, 'ascii');
  buf.writeUInt32LE(36 + dataBytes, 4);
  buf.write('WAVE', 8, 4, 'ascii');
  buf.write('fmt ', 12, 4, 'ascii');
  buf.writeUInt32LE(16, 16); // PCM fmt chunk size
  buf.writeUInt16LE(1, 20); // PCM format
  buf.writeUInt16LE(1, 22); // mono
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * 2, 28); // byteRate
  buf.writeUInt16LE(2, 32); // blockAlign
  buf.writeUInt16LE(16, 34); // bitsPerSample
  buf.write('data', 36, 4, 'ascii');
  buf.writeUInt32LE(dataBytes, 40);

  for (let i = 0; i < numSamples; i++) {
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    const int16 = clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);
    buf.writeInt16LE(Math.max(-32768, Math.min(32767, int16)), 44 + i * 2);
  }
  return buf;
}

export function resampleFloat32(samples: Float32Array, fromRate: number, toRate: number): Float32Array {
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

export function mergeWavBuffersWithSilence(
  wavBuffers: Buffer[],
  gapMs = 120,
  targetSampleRate?: number
): Buffer {
  const decoded: DecodedAudio[] = [];
  for (const buf of wavBuffers) {
    const parsed = parseWavBufferDetailed(buf);
    if (parsed.ok && parsed.audio.samples.length > 0) decoded.push(parsed.audio);
  }
  if (decoded.length === 0) {
    return encodeWav16BitMono(new Float32Array(0), targetSampleRate || TARGET_VOICE_SAMPLE_RATE);
  }
  const sr = targetSampleRate || decoded[0].sampleRate;
  const resampled = decoded.map((d) =>
    d.sampleRate === sr ? d.samples : resampleFloat32(d.samples, d.sampleRate, sr)
  );
  const gapSamples = Math.max(0, Math.round((sr * gapMs) / 1000));
  const totalLen =
    resampled.reduce((acc, s) => acc + s.length, 0) + gapSamples * Math.max(0, resampled.length - 1);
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

export function mergeWavBuffersWithVariableSilence(
  wavBuffers: Buffer[],
  gapMsList: number[],
  targetSampleRate?: number
): Buffer {
  const decoded: DecodedAudio[] = [];
  const keptGaps: number[] = [];
  for (let i = 0; i < wavBuffers.length; i++) {
    const parsed = parseWavBufferDetailed(wavBuffers[i]);
    if (parsed.ok && parsed.audio.samples.length > 0) {
      decoded.push(parsed.audio);
      keptGaps.push(typeof gapMsList[i] === 'number' && Number.isFinite(gapMsList[i]) ? gapMsList[i] : 120);
    }
  }
  if (decoded.length === 0) {
    return encodeWav16BitMono(new Float32Array(0), targetSampleRate || TARGET_VOICE_SAMPLE_RATE);
  }
  const sr = targetSampleRate || decoded[0].sampleRate;
  const resampled = decoded.map((d) =>
    d.sampleRate === sr ? d.samples : resampleFloat32(d.samples, d.sampleRate, sr)
  );
  const gapSamplesPerBoundary: number[] = [];
  let totalGapSamples = 0;
  for (let i = 0; i < resampled.length - 1; i++) {
    const gapMs = Math.max(0, Math.min(1200, keptGaps[i] ?? 120));
    const samples = Math.round((sr * gapMs) / 1000);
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

export interface CompressWavSilenceOptions {
  silenceThresholdLinear?: number;
  frameMs?: number;
  maxLeadingSilenceMs?: number;
  maxTrailingSilenceMs?: number;
  internalSilenceTriggerMs?: number;
  maxInternalSilenceMs?: number;
  fadeMs?: number;
}

/**
 * ZONOS3-Mini 등 TTS 모델이 생성한 WAV PCM 버퍼의 과도한 앞뒤 꼬리 무음과
 * 내부의 550ms 초과 연속 무음 구간을 탐지해 360ms(기본 350~400ms 이내)로 안전 압축합니다.
 * - 짧은 호흡(<= 550ms) 및 이미 짧은 앞뒤 여백은 건드리지 않습니다.
 * - 절단 경계에 짧은 페이드(기본 8ms)를 적용해 클릭/팝 잡음을 방지합니다.
 */
export function compressExcessiveWavSilence(
  wavBuffer: Buffer,
  options: CompressWavSilenceOptions = {}
): Buffer {
  const parsedRes = parseWavBufferDetailed(wavBuffer);
  if (!parsedRes.ok || parsedRes.audio.samples.length === 0 || parsedRes.audio.sampleRate <= 0) {
    return wavBuffer;
  }
  const parsed = parsedRes.audio;

  const sr = parsed.sampleRate;
  const samples = parsed.samples;
  const threshold =
    typeof options.silenceThresholdLinear === 'number' && Number.isFinite(options.silenceThresholdLinear)
      ? Math.max(0.0005, options.silenceThresholdLinear)
      : 0.008; // ≈ -42 dBFS
  const frameMs = Math.max(5, Math.min(50, Math.round(options.frameMs ?? 20)));
  const frameSize = Math.max(1, Math.round((sr * frameMs) / 1000));
  const maxLeadSamples = Math.max(0, Math.round((sr * (options.maxLeadingSilenceMs ?? 80)) / 1000));
  const maxTrailSamples = Math.max(0, Math.round((sr * (options.maxTrailingSilenceMs ?? 220)) / 1000));
  const triggerInternalSamples = Math.max(
    frameSize,
    Math.round((sr * (options.internalSilenceTriggerMs ?? 550)) / 1000)
  );
  const maxInternalSamples = Math.max(
    0,
    Math.min(triggerInternalSamples, Math.round((sr * (options.maxInternalSilenceMs ?? 360)) / 1000))
  );
  const fadeSamples = Math.max(0, Math.round((sr * (options.fadeMs ?? 8)) / 1000));

  const frameCount = Math.ceil(samples.length / frameSize);
  const isSilentFrame = new Uint8Array(frameCount);
  let firstActiveFrame = -1;
  let lastActiveFrame = -1;

  for (let f = 0; f < frameCount; f++) {
    const start = f * frameSize;
    const end = Math.min(samples.length, start + frameSize);
    let sumSq = 0;
    const count = end - start;
    for (let i = start; i < end; i++) {
      const v = samples[i];
      sumSq += v * v;
    }
    const rms = count > 0 ? Math.sqrt(sumSq / count) : 0;
    if (rms < threshold) {
      isSilentFrame[f] = 1;
    } else {
      if (firstActiveFrame === -1) firstActiveFrame = f;
      lastActiveFrame = f;
    }
  }

  // 전체가 무음인 경우 과도한 꼬리 무음 길이만 안전하게 축소
  if (firstActiveFrame === -1) {
    if (samples.length <= maxTrailSamples) return wavBuffer;
    return encodeWav16BitMono(samples.subarray(0, maxTrailSamples), sr);
  }

  const activeStart = Math.max(0, firstActiveFrame * frameSize - maxLeadSamples);
  const activeEnd = Math.min(samples.length, (lastActiveFrame + 1) * frameSize + maxTrailSamples);
  let modified = activeStart > 0 || activeEnd < samples.length;

  const keptRanges: Array<{ start: number; end: number }> = [];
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

    // 절단 경계 클릭 노이즈 방지 페이드 인/아웃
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

function detectRawPcmSampleRate(mimeType?: string, fileName?: string, explicitRate?: number): number | null {
  if (typeof explicitRate === 'number' && Number.isFinite(explicitRate) && explicitRate >= 8000 && explicitRate <= 192000) {
    return Math.round(explicitRate);
  }
  const combined = `${mimeType || ''} ${fileName || ''}`.toLowerCase();
  const explicitMatch = combined.match(/pcm[_-]?(\d{4,6})/);
  if (explicitMatch) {
    const r = Number.parseInt(explicitMatch[1], 10);
    if (r >= 8000 && r <= 192000) return r;
  }
  const rateParam = combined.match(/rate=(\d{4,6})/);
  if (rateParam) {
    const r = Number.parseInt(rateParam[1], 10);
    if (r >= 8000 && r <= 192000) return r;
  }
  if (
    combined.includes('.pcm') ||
    combined.includes('audio/pcm') ||
    combined.includes('audio/l16') ||
    combined.includes('audio/x-raw')
  ) {
    return TARGET_VOICE_SAMPLE_RATE;
  }
  return null;
}

function decodeRawPcmS16Le(buf: Buffer, sampleRate: number): DecodedAudio {
  const numSamples = Math.floor(buf.length / 2);
  const samples = new Float32Array(numSamples);
  for (let i = 0; i < numSamples; i++) {
    samples[i] = buf.readInt16LE(i * 2) / 32768;
  }
  return { samples, sampleRate };
}

function findFfmpegBinary(runtimeDir?: string): string {
  const exe = process.platform === 'win32' ? '.exe' : '';
  const candidates: string[] = [];
  if (runtimeDir) {
    candidates.push(
      path.join(runtimeDir, `ffmpeg${exe}`),
      path.join(runtimeDir, 'ffmpeg', `ffmpeg${exe}`),
      path.join(runtimeDir, 'ffmpeg', 'bin', `ffmpeg${exe}`),
      path.join(runtimeDir, 'audio-cpp', `ffmpeg${exe}`)
    );
  }
  for (const c of candidates) {
    if (c && existsSync(c)) return c;
  }
  const envPath = String(process.env.PATH || process.env.Path || '');
  for (const dir of envPath.split(path.delimiter)) {
    if (!dir) continue;
    const candidate = path.join(dir, `ffmpeg${exe}`);
    if (existsSync(candidate)) return candidate;
  }
  return '';
}

async function decodeWithFfmpegIfAvailable(
  buffer: Buffer,
  fileName?: string,
  runtimeDir?: string
): Promise<DecodedAudio | null> {
  const ffmpegBin = findFfmpegBinary(runtimeDir);
  if (!ffmpegBin) return null;
  const tmpDir = mkdtempSync(path.join(os.tmpdir(), 'rona-voice-ffmpeg-'));
  try {
    const ext = sanitizeAudioExtension(fileName);
    const inFile = path.join(tmpDir, `in${ext}`);
    const outFile = path.join(tmpDir, 'out.wav');
    writeFileSync(inFile, buffer);
    await execFileAsync(
      ffmpegBin,
      ['-y', '-i', inFile, '-ac', '1', '-ar', String(TARGET_VOICE_SAMPLE_RATE), '-sample_fmt', 's16', '-f', 'wav', outFile],
      { timeout: 30_000, windowsHide: true, maxBuffer: 4 * 1024 * 1024 }
    );
    if (!existsSync(outFile)) return null;
    const decoded = parseWavBufferDetailed(readFileSync(outFile));
    return decoded.ok ? decoded.audio : null;
  } finally {
    rmSync(tmpDir, { recursive: true, force: true });
  }
}

function computeFrameRms(samples: Float32Array, start: number, len: number): number {
  const end = Math.min(samples.length, start + len);
  if (end <= start) return 0;
  let sumSq = 0;
  for (let i = start; i < end; i++) {
    const s = samples[i];
    sumSq += s * s;
  }
  return Math.sqrt(sumSq / (end - start));
}

function computeWaveformPeaks(samples: Float32Array, bins = 64): number[] {
  if (samples.length === 0) return [];
  const count = Math.min(bins, samples.length);
  const step = samples.length / count;
  const peaks: number[] = [];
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

export async function conditionReferenceAudioToWav(
  input: ConditionReferenceAudioInput
): Promise<ConditionReferenceAudioResult> {
  if (!input.buffer || input.buffer.length === 0) {
    throw new Error('오디오 데이터가 비어 있습니다.');
  }

  const wavParse = parseWavBufferDetailed(input.buffer);
  let decoded: DecodedAudio | null = wavParse.ok ? wavParse.audio : null;
  if (!decoded) {
    const pcmRate = !wavParse.ok && !wavParse.isWavHeader
      ? detectRawPcmSampleRate(input.mimeType, input.fileName, input.pcmSampleRate)
      : null;
    if (pcmRate) {
      decoded = decodeRawPcmS16Le(input.buffer, pcmRate);
    } else {
      decoded = await decodeWithFfmpegIfAvailable(input.buffer, input.fileName, input.runtimeDir);
      if (!decoded) {
        const isWavInput =
          (!wavParse.ok && wavParse.isWavHeader) ||
          path.extname(input.fileName || '').toLowerCase() === '.wav' ||
          (input.mimeType || '').toLowerCase().includes('wav');
        if (!wavParse.ok && isWavInput) {
          throw new WavParseError(
            wavParse.code,
            `손상되었거나 지원하지 않는 WAV 파일입니다: ${wavParse.reason}`
          );
        }
        throw new Error(
          '압축 오디오 파일을 PC 서버에서 직접 디코딩하려면 ffmpeg가 필요합니다. RONA 앱에서 보이스 파일을 선택하면 별도 설치 없이 자동으로 WAV로 변환되어 등록됩니다.'
        );
      }
    }
  }

  let samples =
    decoded.sampleRate === TARGET_VOICE_SAMPLE_RATE
      ? new Float32Array(decoded.samples)
      : resampleFloat32(decoded.samples, decoded.sampleRate, TARGET_VOICE_SAMPLE_RATE);

  const sr = TARGET_VOICE_SAMPLE_RATE;
  const originalDurationSec = samples.length / sr;

  // 1) 사용자 지정 trimStartSec ~ trimEndSec 우선 적용
  const hasStart = typeof input.trimStartSec === 'number' && Number.isFinite(input.trimStartSec) && input.trimStartSec > 0;
  const hasEnd = typeof input.trimEndSec === 'number' && Number.isFinite(input.trimEndSec) && input.trimEndSec > 0;
  if (hasStart || hasEnd) {
    const startIdx = hasStart ? Math.max(0, Math.min(samples.length, Math.round(input.trimStartSec! * sr))) : 0;
    const endIdx = hasEnd ? Math.max(startIdx, Math.min(samples.length, Math.round(input.trimEndSec! * sr))) : samples.length;
    samples = samples.subarray(startIdx, endIdx);
  }

  // 2) 앞뒤 -40 dB RMS (20ms 프레임) 무음 트림 + 앞 60ms / 뒤 180ms 패딩
  const frameLen = Math.round((sr * FRAME_MS) / 1000);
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
  let activeSlice: Float32Array;
  if (firstActiveFrame >= 0 && lastActiveFrame >= firstActiveFrame) {
    const startSample = firstActiveFrame * frameLen;
    const endSample = Math.min(samples.length, (lastActiveFrame + 1) * frameLen);
    trimmedLeadingSec = startSample / sr;
    trimmedTrailingSec = (samples.length - endSample) / sr;
    activeSlice = new Float32Array(samples.subarray(startSample, endSample));
  } else {
    activeSlice = new Float32Array(samples);
  }

  const leadPadSamples = Math.round((sr * LEADING_PAD_MS) / 1000);
  const trailPadSamples = Math.round((sr * TRAILING_PAD_MS) / 1000);
  const maxTotalSamples = Math.round(MAX_DURATION_SEC * sr);
  const maxActiveSamples = maxTotalSamples - leadPadSamples - trailPadSamples;

  // 3) 길이 검증 (0.8초 미만 거부, 15초 초과 시 6~15초 사이 최저 에너지 지점 자동 크롭)
  const rawConditionedSec = (activeSlice.length + leadPadSamples + trailPadSamples) / sr;
  if (rawConditionedSec < MIN_DURATION_SEC || activeSlice.length / sr < 0.55) {
    throw new Error('레퍼런스 음성이 너무 짧습니다. 최소 0.8초 이상의 또렷한 한국어 발화를 선택해 주세요.');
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
    // 크롭 경계 15ms 부드러운 페이드 아웃
    const fadeLen = Math.min(activeSlice.length, Math.round(sr * 0.015));
    for (let i = 0; i < fadeLen; i++) {
      const factor = (fadeLen - 1 - i) / Math.max(1, fadeLen);
      activeSlice[activeSlice.length - fadeLen + i] *= factor;
    }
  }

  // 앞/뒤 짧은 5ms 클릭 방지 페이드 적용 후 60ms / 180ms 무음 패딩 결합
  const edgeFade = Math.min(Math.floor(activeSlice.length / 4), Math.round(sr * 0.005));
  for (let i = 0; i < edgeFade; i++) {
    const f = i / Math.max(1, edgeFade);
    activeSlice[i] *= f;
    activeSlice[activeSlice.length - 1 - i] *= f;
  }

  const padded = new Float32Array(leadPadSamples + activeSlice.length + trailPadSamples);
  padded.set(activeSlice, leadPadSamples);

  // 4) RMS -20 dBFS 목표 (최대 +12 dB 제한) 및 피크 -3 dBFS(0.7079) 이하 정규화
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
  const effectiveRms =
    activeCount > 0
      ? Math.sqrt(activeSumSq / activeCount)
      : computeFrameRms(activeSlice, 0, activeSlice.length);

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
    peaks: computeWaveformPeaks(padded, 64),
  };
}

export function ensurePromptTextTerminalPunctuation(promptText: string): string {
  const clean = promptText.normalize('NFC').replace(/\s+/g, ' ').trim();
  if (!clean) return '';
  if (/[.!?。！？…]$/.test(clean)) return clean;
  return `${clean}.`;
}

export class VoiceBankStore {
  readonly dir: string;
  private readonly legacyDir: string | null;

  constructor(customRoot?: string) {
    this.dir = voicesDir(customRoot);
    mkdirSync(this.dir, { recursive: true });
    const cwdVoices = path.resolve(process.cwd(), 'voices');
    this.legacyDir =
      !customRoot && cwdVoices !== path.resolve(this.dir) ? cwdVoices : null;
  }

  private readPromptTextMap(dir: string): Map<string, string> {
    const map = new Map<string, string>();
    const pf = promptTextFile(dir);
    if (!existsSync(pf)) return map;
    try {
      const lines = readFileSync(pf, 'utf8').split(/\r?\n/);
      for (const line of lines) {
        const sep = line.indexOf('|');
        if (sep <= 0) continue;
        const id = line.slice(0, sep).trim();
        const prompt = line.slice(sep + 1).trim();
        if (id && prompt) map.set(id, prompt);
      }
    } catch {
      /* ignore malformed prompt_text */
    }
    return map;
  }

  private readOrRecoverEntriesFromDir(
    dir: string,
    persistIfRecovered: boolean
  ): { entries: VoiceBankEntry[]; recovered: boolean } {
    const idxFile = voicesIndexFile(dir);
    let parsedEntries: VoiceBankEntry[] = [];
    if (existsSync(idxFile)) {
      try {
        const parsed = JSON.parse(readFileSync(idxFile, 'utf8')) as unknown;
        if (Array.isArray(parsed)) {
          parsedEntries = parsed
            .filter((item): item is VoiceBankEntry =>
              Boolean(item && typeof item === 'object' && typeof (item as VoiceBankEntry).id === 'string')
            )
            .map((entry) => {
              const embPath = path.join(dir, `${entry.id}.embedding.npy`);
              const wavFile = entry.wavFile || `${entry.id}.wav`;
              return {
                ...entry,
                wavFile,
                savedFilePath: path.join(dir, wavFile),
                hasEmbedding: existsSync(embPath),
                embeddingFile: existsSync(embPath) ? `${entry.id}.embedding.npy` : entry.embeddingFile,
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

    const inFlightIds = getInFlightVoiceIdSet(dir);
    try {
      if (existsSync(dir)) {
        const files = readdirSync(dir);
        for (const file of files) {
          const lower = file.toLowerCase();
          if (!lower.endsWith('.wav') || lower.endsWith('.16k.wav') || lower.endsWith('.tmp')) {
            continue;
          }
          if (knownWavFiles.has(file)) continue;
          const stem = file.slice(0, -4);
          if (!isValidVoiceId(stem) || knownIds.has(stem) || inFlightIds.has(stem)) continue;
          const fullWav = path.join(dir, file);
          let sampleRate = TARGET_VOICE_SAMPLE_RATE;
          let durationSec = 0;
          try {
            const decoded = parseWavBufferDetailed(readFileSync(fullWav));
            if (decoded.ok && decoded.audio.sampleRate > 0) {
              sampleRate = decoded.audio.sampleRate;
              durationSec = Number((decoded.audio.samples.length / decoded.audio.sampleRate).toFixed(3));
            }
          } catch {
            /* keep defaults for unreadable wav */
          }
          const embPath = path.join(dir, `${stem}.embedding.npy`);
          const wav16k = `${stem}.16k.wav`;
          const now = Date.now();
          parsedEntries.push({
            id: stem,
            name: stem,
            source: 'other',
            sourceFileName: file,
            promptText: promptMap.get(stem) || '',
            language: 'ko',
            sampleRate,
            durationSec,
            wavFile: file,
            savedFilePath: fullWav,
            ...(existsSync(path.join(dir, wav16k)) ? { wav16kFile: wav16k } : {}),
            ...(existsSync(embPath) ? { embeddingFile: `${stem}.embedding.npy` } : {}),
            hasEmbedding: existsSync(embPath),
            createdAt: now,
            updatedAt: now,
          });
          knownIds.add(stem);
          knownWavFiles.add(file);
          recovered = true;
        }
      }
    } catch {
      /* ignore directory scan error */
    }

    if (recovered && persistIfRecovered) {
      try {
        atomicWriteFile(idxFile, JSON.stringify(parsedEntries, null, 2));
        this.syncPromptTextFile(parsedEntries);
      } catch {
        /* ignore write failure during read recovery */
      }
    }

    return { entries: parsedEntries, recovered };
  }

  private markLegacyMigrated(count = 0): void {
    try {
      const markerPath = legacyMigrationMarkerFile(this.dir);
      if (!existsSync(markerPath)) {
        atomicWriteFile(
          markerPath,
          JSON.stringify({ version: 1, migratedAt: Date.now(), count })
        );
      }
    } catch {
      /* ignore marker persist error */
    }
  }

  private readEntries(): VoiceBankEntry[] {
    const primary = this.readOrRecoverEntriesFromDir(this.dir, true);
    if (primary.entries.length > 0) {
      return primary.entries;
    }
    if (existsSync(legacyMigrationMarkerFile(this.dir))) {
      return primary.entries;
    }
    if (this.legacyDir && existsSync(this.legacyDir)) {
      const legacy = this.readOrRecoverEntriesFromDir(this.legacyDir, false);
      if (legacy.entries.length > 0) {
        const migrated: VoiceBankEntry[] = [];
        for (const entry of legacy.entries) {
          const srcWav = path.join(this.legacyDir, entry.wavFile || `${entry.id}.wav`);
          const dstWavName = entry.wavFile || `${entry.id}.wav`;
          const dstWav = path.join(this.dir, dstWavName);
          if (existsSync(srcWav) && !existsSync(dstWav)) {
            try {
              copyFileSync(srcWav, dstWav);
            } catch {
              /* ignore copy failure */
            }
          }
          const src16k = path.join(this.legacyDir, entry.wav16kFile || `${entry.id}.16k.wav`);
          const dst16kName = entry.wav16kFile || `${entry.id}.16k.wav`;
          const dst16k = path.join(this.dir, dst16kName);
          if (existsSync(src16k) && !existsSync(dst16k)) {
            try {
              copyFileSync(src16k, dst16k);
            } catch {
              /* ignore copy failure */
            }
          }
          const srcEmb = path.join(this.legacyDir, `${entry.id}.embedding.npy`);
          const dstEmb = path.join(this.dir, `${entry.id}.embedding.npy`);
          if (existsSync(srcEmb) && !existsSync(dstEmb)) {
            try {
              copyFileSync(srcEmb, dstEmb);
            } catch {
              /* ignore copy failure */
            }
          }
          migrated.push({
            ...entry,
            wavFile: dstWavName,
            savedFilePath: dstWav,
            hasEmbedding: existsSync(dstEmb),
            ...(existsSync(dstEmb) ? { embeddingFile: `${entry.id}.embedding.npy` } : {}),
            ...(existsSync(dst16k) ? { wav16kFile: dst16kName } : {}),
          });
        }
        try {
          this.writeEntries(migrated);
        } catch {
          /* ignore index persist error */
        }
        this.markLegacyMigrated(migrated.length);
        return migrated;
      }
      this.markLegacyMigrated(0);
    }
    return primary.entries;
  }

  private writeEntries(entries: VoiceBankEntry[]): void {
    mkdirSync(this.dir, { recursive: true });
    atomicWriteFile(voicesIndexFile(this.dir), JSON.stringify(entries, null, 2));
    this.syncPromptTextFile(entries);
    this.markLegacyMigrated(entries.length);
  }

  syncPromptTextFile(entries?: VoiceBankEntry[]): void {
    const list = entries ?? this.readEntries();
    const lines: string[] = [];
    for (const item of list) {
      const cleanPrompt = (item.promptText || '').replace(/\r?\n/g, ' ').replace(/\|/g, ' ').trim();
      if (cleanPrompt) {
        lines.push(`${item.id}|${cleanPrompt}`);
      }
    }
    atomicWriteFile(promptTextFile(this.dir), lines.length > 0 ? `${lines.join('\n')}\n` : '');
  }

  private readTombstonesMap(): Record<string, VoiceBankTombstone> {
    const file = voicesTombstonesFile(this.dir);
    if (!existsSync(file)) return {};
    try {
      const parsed = JSON.parse(readFileSync(file, 'utf8')) as unknown;
      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return {};
      const cutoff = Date.now() - VOICE_BANK_TOMBSTONE_TTL_MS;
      const out: Record<string, VoiceBankTombstone> = {};
      let pruned = false;
      for (const [key, raw] of Object.entries(parsed as Record<string, unknown>)) {
        if (!isValidVoiceId(key) || !raw || typeof raw !== 'object' || Array.isArray(raw)) {
          pruned = true;
          continue;
        }
        const rec = raw as Record<string, unknown>;
        const deletedAt =
          typeof rec.deletedAt === 'number' && Number.isFinite(rec.deletedAt) && rec.deletedAt > 0
            ? Math.round(rec.deletedAt)
            : 0;
        if (deletedAt <= 0 || deletedAt < cutoff) {
          pruned = true;
          continue;
        }
        out[key] = {
          id: key,
          deletedAt,
          ...(typeof rec.name === 'string' && rec.name.trim() ? { name: rec.name.trim() } : {}),
          ...(typeof rec.elevenLabsVoiceId === 'string' && rec.elevenLabsVoiceId.trim()
            ? { elevenLabsVoiceId: rec.elevenLabsVoiceId.trim() }
            : {}),
        };
      }
      if (pruned) {
        try {
          this.writeTombstonesMap(out);
        } catch {
          /* ignore prune write error */
        }
      }
      return out;
    } catch {
      return {};
    }
  }

  private writeTombstonesMap(map: Record<string, VoiceBankTombstone>): void {
    mkdirSync(this.dir, { recursive: true });
    atomicWriteFile(voicesTombstonesFile(this.dir), JSON.stringify(map, null, 2));
  }

  listTombstones(): VoiceBankTombstone[] {
    return Object.values(this.readTombstonesMap()).sort((a, b) => b.deletedAt - a.deletedAt);
  }

  getTombstone(id: string): VoiceBankTombstone | null {
    if (!isValidVoiceId(id)) return null;
    const map = this.readTombstonesMap();
    return map[id] ?? null;
  }

  recordTombstone(info: {
    id: string;
    name?: string;
    elevenLabsVoiceId?: string;
    deletedAt?: number;
  }): VoiceBankTombstone | null {
    if (!isValidVoiceId(info.id)) return null;
    const map = this.readTombstonesMap();
    const deletedAt =
      typeof info.deletedAt === 'number' && Number.isFinite(info.deletedAt) && info.deletedAt > 0
        ? Math.round(info.deletedAt)
        : Date.now();
    const tomb: VoiceBankTombstone = {
      id: info.id,
      deletedAt,
      ...(info.name?.trim() ? { name: info.name.trim() } : {}),
      ...(info.elevenLabsVoiceId?.trim() ? { elevenLabsVoiceId: info.elevenLabsVoiceId.trim() } : {}),
    };
    map[info.id] = tomb;
    this.writeTombstonesMap(map);
    return tomb;
  }

  clearTombstone(id: string): boolean {
    if (!isValidVoiceId(id)) return false;
    const map = this.readTombstonesMap();
    if (!(id in map)) return false;
    delete map[id];
    this.writeTombstonesMap(map);
    return true;
  }

  list(): VoiceBankEntry[] {
    return this.readEntries().sort((a, b) => b.updatedAt - a.updatedAt);
  }

  get(id: string): VoiceBankEntry | null {
    if (!isValidVoiceId(id)) return null;
    return this.readEntries().find((e) => e.id === id) ?? null;
  }

  wavPath(id: string): string {
    return path.join(this.dir, `${id}.wav`);
  }

  wav16kPath(id: string): string {
    return path.join(this.dir, `${id}.16k.wav`);
  }

  embeddingPath(id: string): string {
    return path.join(this.dir, `${id}.embedding.npy`);
  }

  promptTextPath(): string {
    return promptTextFile(this.dir);
  }

  async importVoice(params: {
    id?: string;
    name: string;
    audioBuffer: Buffer;
    mimeType?: string;
    fileName?: string;
    pcmSampleRate?: number;
    trimStartSec?: number;
    trimEndSec?: number;
    characterId?: string;
    source?: VoiceBankEntry['source'];
    elevenLabsVoiceId?: string;
    elevenLabsHistoryItemId?: string;
    promptText?: string;
    language?: string;
    runtimeDir?: string;
    autoTranscribe?: (wav16k: Buffer) => Promise<string | null>;
    cacheSpeakerEmbedding?: (wav44kPath: string, targetEmbeddingPath: string) => Promise<boolean>;
  }): Promise<{ entry: VoiceBankEntry; conditioned: Omit<ConditionReferenceAudioResult, 'wav44k' | 'wav16k'> }> {
    mkdirSync(this.dir, { recursive: true });
    const conditioned = await conditionReferenceAudioToWav({
      buffer: params.audioBuffer,
      mimeType: params.mimeType,
      fileName: params.fileName,
      pcmSampleRate: params.pcmSampleRate,
      trimStartSec: params.trimStartSec,
      trimEndSec: params.trimEndSec,
      runtimeDir: params.runtimeDir,
    });

    const inFlightSet = getInFlightVoiceIdSet(this.dir);
    const voiceId = await withVoiceBankDirLock(this.dir, () => {
      const existingEntries = this.readEntries();
      let candidate = sanitizeVoiceId(params.id);
      while (
        existingEntries.some((e) => e.id === candidate) ||
        inFlightSet.has(candidate) ||
        existsSync(this.wavPath(candidate))
      ) {
        candidate = sanitizeVoiceId();
      }
      inFlightSet.add(candidate);
      return candidate;
    });

    const wavFile = `${voiceId}.wav`;
    const wav16kFile = `${voiceId}.16k.wav`;
    const wavFull = path.join(this.dir, wavFile);
    const wav16kFull = path.join(this.dir, wav16kFile);
    const embFull = this.embeddingPath(voiceId);

    try {
      atomicWriteFile(wavFull, conditioned.wav44k);
      atomicWriteFile(wav16kFull, conditioned.wav16k);

      let promptText = (params.promptText || '').trim();
      if (!promptText && params.autoTranscribe) {
        try {
          const transcribed = await params.autoTranscribe(conditioned.wav16k);
          if (transcribed && transcribed.trim()) {
            promptText = transcribed.trim();
          }
        } catch {
          /* 자동 전사 실패는 보이스 등록을 막지 않음 */
        }
      }
      promptText = ensurePromptTextTerminalPunctuation(promptText);

      let hasEmbedding = false;
      if (params.cacheSpeakerEmbedding) {
        try {
          hasEmbedding = await params.cacheSpeakerEmbedding(wavFull, embFull);
        } catch {
          hasEmbedding = false;
        }
      }

      const now = Date.now();
      const entry: VoiceBankEntry = {
        id: voiceId,
        name: (params.name || params.fileName || '한국어 보이스').trim().slice(0, 80),
        ...(params.characterId?.trim() ? { characterId: params.characterId.trim() } : {}),
        source: params.source ?? 'upload',
        ...(params.fileName?.trim() ? { sourceFileName: params.fileName.trim() } : {}),
        ...(params.elevenLabsVoiceId?.trim() ? { elevenLabsVoiceId: params.elevenLabsVoiceId.trim() } : {}),
        ...(params.elevenLabsHistoryItemId?.trim() ? { elevenLabsHistoryItemId: params.elevenLabsHistoryItemId.trim() } : {}),
        promptText,
        language: (params.language || 'ko').trim() || 'ko',
        sampleRate: conditioned.sampleRate,
        durationSec: conditioned.durationSec,
        wavFile,
        savedFilePath: wavFull,
        wav16kFile,
        ...(hasEmbedding ? { embeddingFile: `${voiceId}.embedding.npy` } : {}),
        hasEmbedding,
        peaks: conditioned.peaks,
        createdAt: now,
        updatedAt: now,
      };

      // 느린 오디오 디코딩/STT/임베딩 작업 완료 후 최신 index.json을 다시 읽어 병합(TOCTOU 방지)
      await withVoiceBankDirLock(this.dir, () => {
        const latestEntries = this.readEntries();
        const existingIdx = latestEntries.findIndex((e) => e.id === voiceId);
        if (existingIdx >= 0) {
          latestEntries[existingIdx] = entry;
        } else {
          latestEntries.push(entry);
        }
        this.writeEntries(latestEntries);
        this.clearTombstone(voiceId);
      });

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
          peaks: conditioned.peaks,
        },
      };
    } catch (err) {
      for (const f of [wavFull, wav16kFull, embFull]) {
        rmSync(f, { force: true });
      }
      throw err;
    } finally {
      inFlightSet.delete(voiceId);
    }
  }

  update(
    id: string,
    patch: Partial<Pick<VoiceBankEntry, 'name' | 'promptText' | 'characterId' | 'language'>>
  ): VoiceBankEntry | null {
    if (!isValidVoiceId(id)) return null;
    const entries = this.readEntries();
    const idx = entries.findIndex((e) => e.id === id);
    if (idx < 0) return null;
    const cur = entries[idx];
    const nextPrompt =
      patch.promptText !== undefined ? ensurePromptTextTerminalPunctuation(patch.promptText) : cur.promptText;
    const updated: VoiceBankEntry = {
      ...cur,
      ...(patch.name !== undefined && patch.name.trim() ? { name: patch.name.trim().slice(0, 80) } : {}),
      ...(patch.characterId !== undefined
        ? patch.characterId.trim()
          ? { characterId: patch.characterId.trim() }
          : { characterId: undefined }
        : {}),
      ...(patch.language !== undefined && patch.language.trim() ? { language: patch.language.trim() } : {}),
      promptText: nextPrompt,
      updatedAt: Date.now(),
    };
    entries[idx] = updated;
    this.writeEntries(entries);
    return updated;
  }

  removeWithTombstone(id: string): { removed: boolean; deletedAt?: number } {
    if (!isValidVoiceId(id)) return { removed: false };
    const entries = this.readEntries();
    const target = entries.find((e) => e.id === id);
    if (!target) return { removed: false };
    const next = entries.filter((e) => e.id !== id);
    for (const file of [this.wavPath(id), this.wav16kPath(id), this.embeddingPath(id)]) {
      rmSync(file, { force: true });
    }
    this.writeEntries(next);
    const tomb = this.recordTombstone({
      id,
      name: target.name,
      elevenLabsVoiceId: target.elevenLabsVoiceId,
      deletedAt: Date.now(),
    });
    return { removed: true, deletedAt: tomb?.deletedAt };
  }

  remove(id: string): boolean {
    return this.removeWithTombstone(id).removed;
  }

  readAudioBuffer(id: string): Buffer | null {
    if (!isValidVoiceId(id)) return null;
    const file = this.wavPath(id);
    if (!existsSync(file)) return null;
    return readFileSync(file);
  }
}

export async function extractZonosSpeakerEmbeddingWithCli(params: {
  cliBinaryPath: string;
  backboneModelPath: string;
  wavPath: string;
  targetEmbeddingPath: string;
  backend?: 'cpu' | 'vulkan' | 'cuda';
}): Promise<boolean> {
  if (!params.cliBinaryPath || !existsSync(params.cliBinaryPath)) return false;
  if (!params.backboneModelPath || !existsSync(params.backboneModelPath)) return false;
  if (!params.wavPath || !existsSync(params.wavPath)) return false;

  const tmpOutDir = mkdtempSync(path.join(os.tmpdir(), 'rona-zonos-emb-'));
  try {
    const args = [
      '--task',
      'clon',
      '--family',
      'zonos3',
      '--model',
      params.backboneModelPath,
      '--backend',
      params.backend || 'cpu',
      '--voice-ref',
      params.wavPath,
      '--request-option',
      'encode_reference_only=true',
      '--out-dir',
      tmpOutDir,
    ];
    await execFileAsync(params.cliBinaryPath, args, {
      timeout: 60_000,
      windowsHide: true,
      maxBuffer: 8 * 1024 * 1024,
      cwd: path.dirname(params.cliBinaryPath),
    });

    const preferred = path.join(tmpOutDir, 'zonos3_speaker_embedding.npy');
    let source = existsSync(preferred) ? preferred : '';
    if (!source) {
      const files = readdirSync(tmpOutDir);
      const found = files.find((f) => f.toLowerCase().endsWith('.npy'));
      if (found) source = path.join(tmpOutDir, found);
    }
    if (!source) return false;
    mkdirSync(path.dirname(params.targetEmbeddingPath), { recursive: true });
    copyFileSync(source, params.targetEmbeddingPath);
    return existsSync(params.targetEmbeddingPath);
  } finally {
    rmSync(tmpOutDir, { recursive: true, force: true });
  }
}
