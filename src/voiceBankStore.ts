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

export const TARGET_VOICE_SAMPLE_RATE = 44100;
export const STT_SAMPLE_RATE = 16000;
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

export function parseWavBuffer(buf: Buffer): DecodedAudio | null {
  if (buf.length < 44) return null;
  if (buf.toString('ascii', 0, 4) !== 'RIFF' || buf.toString('ascii', 8, 12) !== 'WAVE') {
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
    const chunkId = buf.toString('ascii', offset, offset + 4);
    const chunkSize = buf.readUInt32LE(offset + 4);
    const bodyStart = offset + 8;
    const bodyEnd = Math.min(buf.length, bodyStart + chunkSize);

    if (chunkId === 'fmt ' && chunkSize >= 16 && bodyStart + 16 <= buf.length) {
      audioFormat = buf.readUInt16LE(bodyStart);
      numChannels = buf.readUInt16LE(bodyStart + 2);
      sampleRate = buf.readUInt32LE(bodyStart + 4);
      bitsPerSample = buf.readUInt16LE(bodyStart + 14);
      if (audioFormat === 0xfffe && chunkSize >= 40 && bodyStart + 40 <= buf.length) {
        // WAVE_FORMAT_EXTENSIBLE: subFormat GUID 첫 2바이트 확인
        audioFormat = buf.readUInt16LE(bodyStart + 24);
      }
    } else if (chunkId === 'data') {
      dataOffset = bodyStart;
      dataSize = bodyEnd - bodyStart;
      break;
    }

    offset = bodyStart + chunkSize + (chunkSize % 2);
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
      } else {
        return null;
      }
      sum += Number.isFinite(val) ? val : 0;
    }
    mono[i] = Math.max(-1, Math.min(1, sum / numChannels));
  }

  return { samples: mono, sampleRate };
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
    const parsed = parseWavBuffer(buf);
    if (parsed && parsed.samples.length > 0) decoded.push(parsed);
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
    const parsed = parseWavBuffer(wavBuffers[i]);
    if (parsed && parsed.samples.length > 0) {
      decoded.push(parsed);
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
  const parsed = parseWavBuffer(wavBuffer);
  if (!parsed || parsed.samples.length === 0 || parsed.sampleRate <= 0) {
    return wavBuffer;
  }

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
    return 44100;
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
    const ext = path.extname(fileName || '') || '.bin';
    const inFile = path.join(tmpDir, `in${ext}`);
    const outFile = path.join(tmpDir, 'out.wav');
    writeFileSync(inFile, buffer);
    await execFileAsync(
      ffmpegBin,
      ['-y', '-i', inFile, '-ac', '1', '-ar', String(TARGET_VOICE_SAMPLE_RATE), '-sample_fmt', 's16', '-f', 'wav', outFile],
      { timeout: 30_000, windowsHide: true, maxBuffer: 4 * 1024 * 1024 }
    );
    if (!existsSync(outFile)) return null;
    return parseWavBuffer(readFileSync(outFile));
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

  let decoded = parseWavBuffer(input.buffer);
  if (!decoded) {
    const pcmRate = detectRawPcmSampleRate(input.mimeType, input.fileName, input.pcmSampleRate);
    if (pcmRate) {
      decoded = decodeRawPcmS16Le(input.buffer, pcmRate);
    } else {
      decoded = await decodeWithFfmpegIfAvailable(input.buffer, input.fileName, input.runtimeDir);
      if (!decoded) {
        throw new Error(
          '브라우저 오디오 변환(WebAudio)을 거치지 않은 압축 오디오(.mp3/.m4a/.ogg)를 서버에서 직접 디코딩하려면 ffmpeg가 필요합니다. RONA 앱에서 보이스 파일을 선택하면 별도 설치 없이 자동으로 WAV로 변환되어 등록됩니다.'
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
          if (!isValidVoiceId(stem) || knownIds.has(stem)) continue;
          const fullWav = path.join(dir, file);
          let sampleRate = TARGET_VOICE_SAMPLE_RATE;
          let durationSec = 0;
          try {
            const decoded = parseWavBuffer(readFileSync(fullWav));
            if (decoded && decoded.sampleRate > 0) {
              sampleRate = decoded.sampleRate;
              durationSec = Number((decoded.samples.length / decoded.sampleRate).toFixed(3));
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

  private readEntries(): VoiceBankEntry[] {
    const primary = this.readOrRecoverEntriesFromDir(this.dir, true);
    if (primary.entries.length > 0) {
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
        return migrated;
      }
    }
    return primary.entries;
  }

  private writeEntries(entries: VoiceBankEntry[]): void {
    mkdirSync(this.dir, { recursive: true });
    atomicWriteFile(voicesIndexFile(this.dir), JSON.stringify(entries, null, 2));
    this.syncPromptTextFile(entries);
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

    const entries = this.readEntries();
    let voiceId = sanitizeVoiceId(params.id);
    while (entries.some((e) => e.id === voiceId)) {
      voiceId = sanitizeVoiceId();
    }

    const wav44kFile = `${voiceId}.wav`;
    const wav16kFile = `${voiceId}.16k.wav`;
    const wav44kFull = path.join(this.dir, wav44kFile);
    const wav16kFull = path.join(this.dir, wav16kFile);
    const embFull = this.embeddingPath(voiceId);

    atomicWriteFile(wav44kFull, conditioned.wav44k);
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
        hasEmbedding = await params.cacheSpeakerEmbedding(wav44kFull, embFull);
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
      wavFile: wav44kFile,
      savedFilePath: wav44kFull,
      wav16kFile,
      ...(hasEmbedding ? { embeddingFile: `${voiceId}.embedding.npy` } : {}),
      hasEmbedding,
      peaks: conditioned.peaks,
      createdAt: now,
      updatedAt: now,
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
        peaks: conditioned.peaks,
      },
    };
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

  remove(id: string): boolean {
    if (!isValidVoiceId(id)) return false;
    const entries = this.readEntries();
    const next = entries.filter((e) => e.id !== id);
    if (next.length === entries.length) return false;
    for (const file of [this.wavPath(id), this.wav16kPath(id), this.embeddingPath(id)]) {
      rmSync(file, { force: true });
    }
    this.writeEntries(next);
    return true;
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
