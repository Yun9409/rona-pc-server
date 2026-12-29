import { execFile, spawn, type ChildProcess } from 'node:child_process';
import {
  createWriteStream,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  renameSync,
  rmSync,
  statSync,
  writeFileSync,
} from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { promisify } from 'node:util';
import { appRoot, defaultAudioConfig, sanitizeAudioConfig } from './config';
import { filterKoreanSttHallucinations, prepareKoreanTtsChunks } from './koreanSpeechNormalizer';
import type {
  AudioConfig,
  CpuInfo,
  ExternalCloneApiFormat,
  GpuInfo,
  ServerConfig,
  SttProvider,
  TtsProvider,
  ZonosBackend,
} from './types';
import {
  conditionReferenceAudioToWav,
  encodeWav16BitMono,
  extractZonosSpeakerEmbeddingWithCli,
  compressExcessiveWavSilence,
  mergeWavBuffersWithSilence,
  mergeWavBuffersWithVariableSilence,
  parseWavBuffer,
  resampleFloat32,
  STT_SAMPLE_RATE,
  VoiceBankStore,
  voicesDir,
  type VoiceBankEntry,
} from './voiceBankStore';
import {
  resolvePcEmotionSpeed,
  splitPcTextWithProsodyPauses,
  stripEmotionTags,
} from './voiceEmotionProsody';

const execFileAsync = promisify(execFile);
const IS_WIN = process.platform === 'win32';
const EXE = IS_WIN ? '.exe' : '';

export interface AudioArtifactFileSpec {
  url: string;
  relativeDest: string;
}

export interface KoreanAudioArtifactSpec {
  id:
    | 'runtime-audiocpp'
    | 'runtime-sherpa-onnx'
    | 'tts-zonos3-mini'
    | 'tts-supertonic3-ko'
    | 'stt-qwen3-asr-0.6b'
    | 'stt-zipformer-ko'
    | 'vad-silero'
    | 'stt-whisper-ko-turbo';
  name: string;
  category: 'runtime' | 'stt' | 'tts' | 'vad';
  recommended: boolean;
  description: string;
  sizeHint: string;
  kind: 'archive' | 'files' | 'single_file';
  targetBase: 'runtime' | 'models';
  targetSubpath: string;
  archiveUrl?: string;
  files?: AudioArtifactFileSpec[];
  requiredMarkers: string[];
}

export const KOREAN_AUDIO_ARTIFACTS: readonly KoreanAudioArtifactSpec[] = [
  {
    id: 'runtime-audiocpp',
    name: '목소리 복제 실행 엔진 · audio.cpp',
    category: 'runtime',
    recommended: true,
    description: 'ZONOS3-Mini 목소리 복제를 PC에서 가볍게 실행하는 필수 엔진입니다.',
    sizeHint: '약 35 MB',
    kind: 'archive',
    targetBase: 'runtime',
    targetSubpath: 'audio-cpp',
    archiveUrl:
      'https://github.com/0xShug0/audio.cpp/releases/download/v0.9.9/audio-v0.9.9-bin-windows-x64-cpu-portable.zip',
    requiredMarkers: [`audiocpp_server${EXE}`, `audiocpp_cli${EXE}`],
  },
  {
    id: 'runtime-sherpa-onnx',
    name: '한국어 음성·인식 실행 엔진 · sherpa-onnx',
    category: 'runtime',
    recommended: true,
    description: '기본 한국어 목소리 10종과 내 말 받아쓰기 모델을 실행하는 필수 엔진입니다.',
    sizeHint: '약 60 MB',
    kind: 'archive',
    targetBase: 'runtime',
    targetSubpath: 'sherpa-onnx',
    archiveUrl:
      'https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.3/sherpa-onnx-v2.0.3-win-x64-shared-MT-Release.tar.bz2',
    requiredMarkers: [`sherpa-onnx-offline${EXE}`, `sherpa-onnx-offline-tts${EXE}`],
  },
  {
    id: 'tts-zonos3-mini',
    name: 'ZONOS3-Mini 보이스 클로닝 모델',
    category: 'tts',
    recommended: true,
    description: '목소리 복제용 · 짧은 목소리 샘플만 등록하면 캐릭터가 그 목소리로 한국어 대사를 말합니다.',
    sizeHint: '약 1.4 GB',
    kind: 'files',
    targetBase: 'models',
    targetSubpath: path.join('audio', 'ZONOS3-Mini-GGUF'),
    files: [
      {
        url: 'https://huggingface.co/Zyphra/ZONOS3-Mini/resolve/main/gguf/backbone-ptq.gguf',
        relativeDest: 'backbone-ptq.gguf',
      },
      {
        url: 'https://huggingface.co/Zyphra/ZONOS3-Mini/resolve/main/gguf/zac-keep2.gguf',
        relativeDest: 'zac-keep2.gguf',
      },
      {
        url: 'https://huggingface.co/Zyphra/ZONOS3-Mini/resolve/main/gguf/spk-encoder.gguf',
        relativeDest: 'spk-encoder.gguf',
      },
      {
        url: 'https://raw.githubusercontent.com/0xShug0/audio.cpp/main/model_specs/zonos3.json',
        relativeDest: 'zonos3.json',
      },
    ],
    requiredMarkers: ['backbone-ptq.gguf', 'zac-keep2.gguf', 'spk-encoder.gguf'],
  },
  {
    id: 'tts-supertonic3-ko',
    name: 'Supertonic-3 한국어 기본 음성',
    category: 'tts',
    recommended: true,
    description: '기본 한국어 목소리 10종용 · 별도 녹음 없이 바로 쓸 수 있는 빠르고 자연스러운 한국어 목소리입니다.',
    sizeHint: '약 145 MB',
    kind: 'files',
    targetBase: 'models',
    targetSubpath: path.join('audio', 'supertonic-3-ko'),
    files: [
      {
        url: 'https://huggingface.co/csukuangfj2/sherpa-onnx-supertonic-3-tts-int8-2026-05-11/resolve/main/duration_predictor.int8.onnx',
        relativeDest: 'duration_predictor.int8.onnx',
      },
      {
        url: 'https://huggingface.co/csukuangfj2/sherpa-onnx-supertonic-3-tts-int8-2026-05-11/resolve/main/text_encoder.int8.onnx',
        relativeDest: 'text_encoder.int8.onnx',
      },
      {
        url: 'https://huggingface.co/csukuangfj2/sherpa-onnx-supertonic-3-tts-int8-2026-05-11/resolve/main/vector_estimator.int8.onnx',
        relativeDest: 'vector_estimator.int8.onnx',
      },
      {
        url: 'https://huggingface.co/csukuangfj2/sherpa-onnx-supertonic-3-tts-int8-2026-05-11/resolve/main/vocoder.int8.onnx',
        relativeDest: 'vocoder.int8.onnx',
      },
      {
        url: 'https://huggingface.co/csukuangfj2/sherpa-onnx-supertonic-3-tts-int8-2026-05-11/resolve/main/voice.bin',
        relativeDest: 'voice.bin',
      },
      {
        url: 'https://huggingface.co/csukuangfj2/sherpa-onnx-supertonic-3-tts-int8-2026-05-11/resolve/main/tts.json',
        relativeDest: 'tts.json',
      },
      {
        url: 'https://huggingface.co/csukuangfj2/sherpa-onnx-supertonic-3-tts-int8-2026-05-11/resolve/main/unicode_indexer.bin',
        relativeDest: 'unicode_indexer.bin',
      },
    ],
    requiredMarkers: ['duration_predictor.int8.onnx', 'vocoder.int8.onnx', 'tts.json', 'voice.bin'],
  },
  {
    id: 'stt-qwen3-asr-0.6b',
    name: 'Qwen3-ASR 0.6B 한국어 음성 인식',
    category: 'stt',
    recommended: true,
    description: '내 말 받아쓰기용(추천 1순위) · PC에서 가장 높은 정확도로 한국어 음성을 글자로 바꿔줍니다.',
    sizeHint: '약 520 MB',
    kind: 'files',
    targetBase: 'models',
    targetSubpath: path.join('audio', 'qwen3-asr-0.6b'),
    files: [
      {
        url: 'https://huggingface.co/csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/resolve/main/conv_frontend.onnx',
        relativeDest: 'conv_frontend.onnx',
      },
      {
        url: 'https://huggingface.co/csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/resolve/main/encoder.int8.onnx',
        relativeDest: 'encoder.int8.onnx',
      },
      {
        url: 'https://huggingface.co/csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/resolve/main/decoder.int8.onnx',
        relativeDest: 'decoder.int8.onnx',
      },
      {
        url: 'https://huggingface.co/csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/resolve/main/tokenizer/vocab.json',
        relativeDest: path.join('tokenizer', 'vocab.json'),
      },
      {
        url: 'https://huggingface.co/csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/resolve/main/tokenizer/merges.txt',
        relativeDest: path.join('tokenizer', 'merges.txt'),
      },
      {
        url: 'https://huggingface.co/csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/resolve/main/tokenizer/tokenizer_config.json',
        relativeDest: path.join('tokenizer', 'tokenizer_config.json'),
      },
    ],
    requiredMarkers: ['conv_frontend.onnx', 'encoder.int8.onnx', 'decoder.int8.onnx'],
  },
  {
    id: 'stt-zipformer-ko',
    name: 'Zipformer 한국어 경량 음성 인식',
    category: 'stt',
    recommended: true,
    description: '빠른 받아쓰기용 · 용량이 작고 반응 속도가 빨라 가볍게 한국어 말하기 입력을 쓸 때 좋습니다.',
    sizeHint: '약 73 MB',
    kind: 'archive',
    targetBase: 'models',
    targetSubpath: path.join('audio', 'zipformer-ko'),
    archiveUrl:
      'https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-zipformer-korean-2024-06-24.tar.bz2',
    requiredMarkers: ['tokens.txt'],
  },
  {
    id: 'vad-silero',
    name: 'Silero VAD 무음 감지기',
    category: 'vad',
    recommended: true,
    description: '말끝 자동 감지용 · 침묵 구간을 자동으로 걸러 받아쓰기 정확도와 속도를 높여줍니다.',
    sizeHint: '약 2 MB',
    kind: 'single_file',
    targetBase: 'models',
    targetSubpath: path.join('audio', 'silero_vad.onnx'),
    files: [
      {
        url: 'https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx',
        relativeDest: 'silero_vad.onnx',
      },
    ],
    requiredMarkers: ['silero_vad.onnx'],
  },
  {
    id: 'stt-whisper-ko-turbo',
    name: 'Whisper Large v3 Turbo',
    category: 'stt',
    recommended: false,
    description: '다국어·소음 환경 받아쓰기용 · 외국어가 섞이거나 주변 소음이 있는 음성을 안정적으로 인식합니다.',
    sizeHint: '약 547 MB',
    kind: 'single_file',
    targetBase: 'models',
    targetSubpath: path.join('audio', 'ggml-large-v3-turbo-q5_0.bin'),
    files: [
      {
        url: 'https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin',
        relativeDest: 'ggml-large-v3-turbo-q5_0.bin',
      },
    ],
    requiredMarkers: ['ggml-large-v3-turbo-q5_0.bin'],
  },
];

export interface AudioEngineProbeStatus {
  available: boolean;
  binaryPath: string;
  modelPath: string;
  reason?: string;
}

export interface AudioDeviceEnvInfo {
  audioBackend: ZonosBackend;
  gpuBackend: string;
  gpuDeviceName: string;
  vramTotalMb: number;
  vramUsedMb: number;
  vramFreeMb: number;
  cudaVersion: string;
  cudaSource: string;
  cpuModel: string;
  cpuCores: number;
}

export interface AudioModelRuntimeInfo {
  id: KoreanAudioArtifactSpec['id'];
  name: string;
  category: KoreanAudioArtifactSpec['category'];
  installed: boolean;
  active: boolean;
  status: 'running' | 'ready' | 'not_installed';
  sizeHint: string;
  sizeBytes: number;
  path: string;
}

export interface AudioRuntimeStatusEnv {
  gpu?: Partial<GpuInfo>;
  cpu?: Partial<CpuInfo>;
  cuda?: { source?: string; version?: string; path?: string };
}

export interface AudioRuntimeStatus {
  ok: true;
  stt: {
    provider: SttProvider;
    configuredProvider: SttProvider;
    available: boolean;
    binaryPath: string;
    modelPath: string;
    sileroVadPath: string;
    fallback: 'browser' | null;
    message: string;
  };
  tts: {
    provider: TtsProvider;
    configuredProvider: TtsProvider;
    available: boolean;
    engine:
      | 'zonos3_server'
      | 'zonos3_cli'
      | 'supertonic3_ko'
      | 'external_clone_api'
      | 'binary'
      | 'windows_sapi'
      | 'browser_fallback';
    binaryPath: string;
    modelPath: string;
    voice: string;
    fallback: 'browser' | null;
    message: string;
  };
  engines: {
    stt: Record<Exclude<SttProvider, 'browser_fallback'>, AudioEngineProbeStatus>;
    tts: Record<Exclude<TtsProvider, 'browser_fallback'>, AudioEngineProbeStatus>;
  };
  recommendedStt: SttProvider;
  recommendedTts: TtsProvider;
  voiceBankCount: number;
  zonosServerRunning: boolean;
  zonosBackend: ZonosBackend;
  voiceBankDir: string;
  device: AudioDeviceEnvInfo;
  models: AudioModelRuntimeInfo[];
}

export interface SttRequestBody {
  audioBase64?: string;
  mimeType?: string;
  language?: string;
  provider?: SttProvider;
}

export interface SttResponse {
  ok: boolean;
  provider: SttProvider;
  text?: string;
  fallback?: 'browser';
  message?: string;
}

export interface TtsRequestBody {
  text?: string;
  voice?: string;
  voiceId?: string;
  referenceAudioBase64?: string;
  promptText?: string;
  provider?: TtsProvider;
  rate?: number;
  speakerId?: number;
  steps?: number;
  readNarration?: boolean;
  language?: string;
  emotion?: string;
  emotionIntensity?: number;
  prosodyPause?: boolean;
}

export interface TtsResponse {
  ok: boolean;
  statusCode?: number;
  provider: TtsProvider;
  engine?: AudioRuntimeStatus['tts']['engine'];
  audioBase64?: string;
  mimeType?: string;
  fallback?: 'browser';
  message?: string;
  chunksSynthesized?: number;
}

export interface AudioInstallStatus {
  running: boolean;
  artifactId: string;
  artifactName: string;
  queue: string[];
  completed: string[];
  percent: number;
  message: string;
  error: string | null;
  cancelled: boolean;
  finishedAt: number | null;
}

export interface AudioCatalogEntry {
  id: KoreanAudioArtifactSpec['id'];
  name: string;
  category: KoreanAudioArtifactSpec['category'];
  recommended: boolean;
  description: string;
  sizeHint: string;
  sizeBytes: number;
  installed: boolean;
  targetPath: string;
}

type AudioServerCfg = Pick<ServerConfig, 'audio' | 'runtime_dir'> & {
  comfyui_models_root?: string;
};

function findFileRecursive(root: string, fileName: string, maxDepth = 3): string {
  if (!root || !existsSync(root)) return '';
  try {
    const st = statSync(root);
    if (st.isFile()) {
      return path.basename(root).toLowerCase() === fileName.toLowerCase() ? root : '';
    }
  } catch {
    return '';
  }
  const direct = path.join(root, fileName);
  if (existsSync(direct)) return direct;
  if (maxDepth <= 0) return '';
  let entries;
  try {
    entries = readdirSync(root, { withFileTypes: true });
  } catch {
    return '';
  }
  for (const e of entries) {
    if (e.isDirectory()) {
      const hit = findFileRecursive(path.join(root, e.name), fileName, maxDepth - 1);
      if (hit) return hit;
    }
  }
  return '';
}

function findMatchingFileRecursive(root: string, predicate: (name: string) => boolean, maxDepth = 3): string {
  if (!root || !existsSync(root)) return '';
  let entries;
  try {
    entries = readdirSync(root, { withFileTypes: true });
  } catch {
    return '';
  }
  for (const e of entries) {
    if (e.isFile() && predicate(e.name)) {
      return path.join(root, e.name);
    }
  }
  if (maxDepth <= 0) return '';
  for (const e of entries) {
    if (e.isDirectory()) {
      const hit = findMatchingFileRecursive(path.join(root, e.name), predicate, maxDepth - 1);
      if (hit) return hit;
    }
  }
  return '';
}

function findFirstExisting(candidates: string[]): string {
  for (const c of candidates) {
    if (c && existsSync(c)) return c;
  }
  return '';
}

export function resolveAudioModelsRoots(serverCfg: AudioServerCfg): string[] {
  const audio = getEffectiveAudioConfig(serverCfg);
  const rawRoots: string[] = [
    path.join(appRoot(), 'models', 'audio'),
    path.join(process.cwd(), 'models', 'audio'),
  ];
  if (serverCfg.comfyui_models_root?.trim()) {
    rawRoots.push(path.join(serverCfg.comfyui_models_root.trim(), 'audio'));
  }
  if (serverCfg.runtime_dir?.trim()) {
    rawRoots.push(path.join(path.dirname(serverCfg.runtime_dir.trim()), 'models', 'audio'));
  }
  const configuredDirs = [
    audio.zonosModelDir,
    audio.supertonicModelDir,
    audio.sttModelDir,
  ].filter((d): d is string => Boolean(d && d.trim()));
  for (const dir of configuredDirs) {
    rawRoots.push(dir.trim());
    rawRoots.push(path.dirname(dir.trim()));
  }
  const configuredFiles = [audio.sileroVadModelPath, audio.whisperModelPath].filter(
    (f): f is string => Boolean(f && f.trim())
  );
  for (const file of configuredFiles) {
    rawRoots.push(path.dirname(file.trim()));
  }
  return [...new Set(rawRoots.map((r) => path.resolve(r)))];
}

export function primaryAudioModelsDir(): string {
  return path.join(appRoot(), 'models', 'audio');
}

function resolveArtifactTargetPath(serverCfg: AudioServerCfg, spec: KoreanAudioArtifactSpec): string {
  if (spec.targetBase === 'runtime') {
    return path.join(serverCfg.runtime_dir, spec.targetSubpath);
  }
  return path.join(appRoot(), 'models', spec.targetSubpath);
}

function resolveArtifactCandidatePaths(serverCfg: AudioServerCfg, spec: KoreanAudioArtifactSpec): string[] {
  const primary = resolveArtifactTargetPath(serverCfg, spec);
  if (spec.targetBase === 'runtime') {
    return [primary];
  }
  const leaf = path.basename(spec.targetSubpath);
  const candidates: string[] = [primary];
  for (const root of resolveAudioModelsRoots(serverCfg)) {
    candidates.push(path.join(root, leaf));
    candidates.push(path.join(root, spec.targetSubpath));
  }
  return [...new Set(candidates.map((c) => path.resolve(c)))];
}

function getEffectiveAudioConfig(serverCfg: AudioServerCfg): AudioConfig {
  return sanitizeAudioConfig(serverCfg.audio, defaultAudioConfig());
}

function detectSherpaBinary(cfg: AudioConfig, runtimeDir: string, binaryBaseName: string): string {
  const target = `${binaryBaseName}${EXE}`;
  const dirs = [
    cfg.sherpaBinaryDir,
    path.join(runtimeDir, 'sherpa-onnx'),
    path.join(runtimeDir, 'sherpa-onnx', 'bin'),
    runtimeDir,
  ].filter(Boolean);
  for (const dir of dirs) {
    const found = findFileRecursive(dir, target, 3);
    if (found) return found;
  }
  return '';
}

function detectZonosBinaries(cfg: AudioConfig, runtimeDir: string): { serverPath: string; cliPath: string } {
  const dirs = [
    cfg.zonosBinaryDir,
    path.join(runtimeDir, 'audio-cpp'),
    path.join(runtimeDir, 'audiocpp'),
    runtimeDir,
  ].filter(Boolean);
  let serverPath = '';
  let cliPath = '';
  for (const dir of dirs) {
    if (!serverPath) serverPath = findFileRecursive(dir, `audiocpp_server${EXE}`, 3);
    if (!cliPath) cliPath = findFileRecursive(dir, `audiocpp_cli${EXE}`, 3);
  }
  return { serverPath, cliPath };
}

function detectZonosModels(cfg: AudioConfig, serverCfg: AudioServerCfg): {
  dir: string;
  backbonePath: string;
  zacPath: string;
  spkEncoderPath: string;
} {
  const roots = [
    cfg.zonosModelDir,
    ...resolveAudioModelsRoots(serverCfg).map((r) => path.join(r, 'ZONOS3-Mini-GGUF')),
  ].filter(Boolean);
  for (const dir of roots) {
    const backbonePath = findFileRecursive(dir, 'backbone-ptq.gguf', 2);
    if (backbonePath) {
      const base = path.dirname(backbonePath);
      const zacPath = findFileRecursive(dir, 'zac-keep2.gguf', 2);
      const spkEncoderPath = findFileRecursive(dir, 'spk-encoder.gguf', 2);
      return { dir: base, backbonePath, zacPath, spkEncoderPath };
    }
  }
  return { dir: '', backbonePath: '', zacPath: '', spkEncoderPath: '' };
}

function detectSupertonicModels(cfg: AudioConfig, serverCfg: AudioServerCfg): {
  dir: string;
  durationPredictor: string;
  textEncoder: string;
  vectorEstimator: string;
  vocoder: string;
  ttsJson: string;
  unicodeIndexer: string;
  voiceStyle: string;
} {
  const roots = [
    cfg.supertonicModelDir,
    ...resolveAudioModelsRoots(serverCfg).map((r) => path.join(r, 'supertonic-3-ko')),
    ...resolveAudioModelsRoots(serverCfg).map((r) => path.join(r, 'sherpa-onnx-supertonic-3-tts-int8-2026-05-11')),
  ].filter(Boolean);

  for (const dir of roots) {
    if (!existsSync(dir)) continue;
    const durationPredictor =
      findFileRecursive(dir, 'duration_predictor.int8.onnx', 2) ||
      findFileRecursive(dir, 'duration_predictor.onnx', 2);
    const textEncoder =
      findFileRecursive(dir, 'text_encoder.int8.onnx', 2) || findFileRecursive(dir, 'text_encoder.onnx', 2);
    const vectorEstimator =
      findFileRecursive(dir, 'vector_estimator.int8.onnx', 2) ||
      findFileRecursive(dir, 'vector_estimator.onnx', 2);
    const vocoder = findFileRecursive(dir, 'vocoder.int8.onnx', 2) || findFileRecursive(dir, 'vocoder.onnx', 2);
    const ttsJson = findFileRecursive(dir, 'tts.json', 2);
    const unicodeIndexer = findFileRecursive(dir, 'unicode_indexer.bin', 2);
    const voiceStyle = findFileRecursive(dir, 'voice.bin', 2);
    if (durationPredictor && textEncoder && vectorEstimator && vocoder && ttsJson && unicodeIndexer && voiceStyle) {
      return {
        dir: path.dirname(ttsJson),
        durationPredictor,
        textEncoder,
        vectorEstimator,
        vocoder,
        ttsJson,
        unicodeIndexer,
        voiceStyle,
      };
    }
  }
  return {
    dir: '',
    durationPredictor: '',
    textEncoder: '',
    vectorEstimator: '',
    vocoder: '',
    ttsJson: '',
    unicodeIndexer: '',
    voiceStyle: '',
  };
}

function detectQwen3AsrModels(cfg: AudioConfig, serverCfg: AudioServerCfg): {
  dir: string;
  convFrontend: string;
  encoder: string;
  decoder: string;
  tokenizerDir: string;
} {
  const roots = [
    cfg.sttProvider === 'qwen3_asr_local' ? cfg.sttModelDir : '',
    ...resolveAudioModelsRoots(serverCfg).map((r) => path.join(r, 'qwen3-asr-0.6b')),
    ...resolveAudioModelsRoots(serverCfg).map((r) => path.join(r, 'sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25')),
  ].filter(Boolean);

  for (const dir of roots) {
    if (!existsSync(dir)) continue;
    const convFrontend = findFileRecursive(dir, 'conv_frontend.onnx', 2);
    const encoder = findFileRecursive(dir, 'encoder.int8.onnx', 2) || findFileRecursive(dir, 'encoder.onnx', 2);
    const decoder = findFileRecursive(dir, 'decoder.int8.onnx', 2) || findFileRecursive(dir, 'decoder.onnx', 2);
    const vocab = findFileRecursive(dir, 'vocab.json', 3);
    const tokenizerDir = vocab ? path.dirname(vocab) : existsSync(path.join(dir, 'tokenizer')) ? path.join(dir, 'tokenizer') : '';
    if (convFrontend && encoder && decoder && tokenizerDir) {
      return { dir: path.dirname(convFrontend), convFrontend, encoder, decoder, tokenizerDir };
    }
  }
  return { dir: '', convFrontend: '', encoder: '', decoder: '', tokenizerDir: '' };
}

function detectZipformerKoModels(cfg: AudioConfig, serverCfg: AudioServerCfg): {
  dir: string;
  encoder: string;
  decoder: string;
  joiner: string;
  tokens: string;
} {
  const roots = [
    cfg.sttProvider === 'zipformer_ko_local' ? cfg.sttModelDir : '',
    ...resolveAudioModelsRoots(serverCfg).map((r) => path.join(r, 'zipformer-ko')),
    ...resolveAudioModelsRoots(serverCfg).map((r) => path.join(r, 'sherpa-onnx-zipformer-korean-2024-06-24')),
  ].filter(Boolean);

  for (const dir of roots) {
    if (!existsSync(dir)) continue;
    const encoder = findMatchingFileRecursive(dir, (n) => /^encoder.*\.int8\.onnx$/i.test(n), 2) ||
      findMatchingFileRecursive(dir, (n) => /^encoder.*\.onnx$/i.test(n), 2);
    const decoder = findMatchingFileRecursive(dir, (n) => /^decoder.*\.int8\.onnx$/i.test(n), 2) ||
      findMatchingFileRecursive(dir, (n) => /^decoder.*\.onnx$/i.test(n), 2);
    const joiner = findMatchingFileRecursive(dir, (n) => /^joiner.*\.int8\.onnx$/i.test(n), 2) ||
      findMatchingFileRecursive(dir, (n) => /^joiner.*\.onnx$/i.test(n), 2);
    const tokens = findFileRecursive(dir, 'tokens.txt', 2);
    if (encoder && decoder && joiner && tokens) {
      return { dir: path.dirname(tokens), encoder, decoder, joiner, tokens };
    }
  }
  return { dir: '', encoder: '', decoder: '', joiner: '', tokens: '' };
}

function detectSenseVoiceKoModels(cfg: AudioConfig, serverCfg: AudioServerCfg): {
  dir: string;
  model: string;
  tokens: string;
  blockedCorrupted?: boolean;
} {
  const roots = [
    cfg.sttProvider === 'sensevoice_ko_local' ? cfg.sttModelDir : '',
    ...resolveAudioModelsRoots(serverCfg).map((r) => path.join(r, 'sensevoice-ko-2024-07-17')),
    ...resolveAudioModelsRoots(serverCfg).map((r) =>
      path.join(r, 'sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17')
    ),
  ].filter(Boolean);

  for (const dir of roots) {
    if (!existsSync(dir)) continue;
    // 한국어가 광둥어 오염으로 깨진 2025-09-09 체크포인트는 절대 사용하지 않음
    if (/2025-09-09/i.test(dir)) {
      return { dir: '', model: '', tokens: '', blockedCorrupted: true };
    }
    const model = findFileRecursive(dir, 'model.int8.onnx', 2) || findFileRecursive(dir, 'model.onnx', 2);
    const tokens = findFileRecursive(dir, 'tokens.txt', 2);
    if (model && tokens) {
      if (/2025-09-09/i.test(model)) {
        return { dir: '', model: '', tokens: '', blockedCorrupted: true };
      }
      return { dir: path.dirname(model), model, tokens };
    }
  }
  return { dir: '', model: '', tokens: '' };
}

function detectSileroVadPath(cfg: AudioConfig, serverCfg: AudioServerCfg): string {
  const candidates = [
    cfg.sileroVadModelPath,
    ...resolveAudioModelsRoots(serverCfg).map((r) => path.join(r, 'silero_vad.onnx')),
  ].filter(Boolean);
  return findFirstExisting(candidates);
}

function detectWhisperBinary(cfg: AudioConfig, runtimeDir: string): string {
  const candidates = [
    cfg.whisperBinaryPath,
    path.join(runtimeDir, `whisper-cli${EXE}`),
    path.join(runtimeDir, 'whisper', `whisper-cli${EXE}`),
    path.join(runtimeDir, `whisper-server${EXE}`),
    path.join(runtimeDir, `main${EXE}`),
  ];
  return findFirstExisting(candidates);
}

function detectWhisperModel(cfg: AudioConfig, serverCfg: AudioServerCfg): string {
  const candidates = [
    cfg.whisperModelPath,
    ...resolveAudioModelsRoots(serverCfg).map((r) => path.join(r, 'ggml-large-v3-turbo-q5_0.bin')),
  ].filter(Boolean);
  return findFirstExisting(candidates);
}

function detectLegacyTtsBinary(cfg: AudioConfig, runtimeDir: string): string {
  const candidates = [
    cfg.ttsBinaryPath,
    path.join(runtimeDir, 'piper', `piper${EXE}`),
    path.join(runtimeDir, `piper${EXE}`),
  ];
  return findFirstExisting(candidates);
}

function buildBinaryEnv(binaryPath: string): NodeJS.ProcessEnv {
  const binDir = path.dirname(binaryPath);
  const parentLib = path.resolve(binDir, '..', 'lib');
  const existingPath = process.env.PATH || process.env.Path || '';
  const extraDirs = [binDir, existsSync(parentLib) ? parentLib : ''].filter(Boolean);
  const merged = [...extraDirs, existingPath].filter(Boolean).join(path.delimiter);
  return {
    ...process.env,
    PATH: merged,
    ...(IS_WIN ? { Path: merged } : {}),
  };
}

// ───────────────────── 상주형 ZONOS3-Mini 서버 매니저 ─────────────────────

interface ManagedZonosServer {
  child: ChildProcess;
  port: number;
  backend: ZonosBackend;
  modelPath: string;
  voicesDir: string;
  configPath: string;
}

let activeZonosServer: ManagedZonosServer | null = null;
let zonosStartPromise: Promise<string> | null = null;
let zonosIdleTimer: NodeJS.Timeout | null = null;
let zonosLastUsedAt = 0;

/** 유휴 상태의 ZONOS3-Mini 음성 엔진이 RAM/VRAM을 장시간 점유하지 않도록 자동 해제합니다 (기본 3분). */
export const DEFAULT_ZONOS_IDLE_UNLOAD_MS = 180_000;

function clearZonosIdleTimer(): void {
  if (zonosIdleTimer) {
    clearTimeout(zonosIdleTimer);
    zonosIdleTimer = null;
  }
}

export function touchZonosActivity(idleUnloadMs = DEFAULT_ZONOS_IDLE_UNLOAD_MS): void {
  zonosLastUsedAt = Date.now();
  clearZonosIdleTimer();
  if (idleUnloadMs <= 0 || !isZonosServerRunning()) return;
  zonosIdleTimer = setTimeout(() => {
    zonosIdleTimer = null;
    if (Date.now() - zonosLastUsedAt >= idleUnloadMs - 500) {
      void stopZonosServer();
    }
  }, idleUnloadMs);
  zonosIdleTimer.unref?.();
}

export function isZonosServerRunning(): boolean {
  return Boolean(activeZonosServer && activeZonosServer.child.exitCode === null && !activeZonosServer.child.killed);
}

export function getActiveZonosServerBackend(): ZonosBackend | null {
  if (!isZonosServerRunning() || !activeZonosServer) return null;
  return activeZonosServer.backend;
}

export async function stopZonosServer(opts?: { keepStartLock?: boolean }): Promise<void> {
  clearZonosIdleTimer();
  const cur = activeZonosServer;
  activeZonosServer = null;
  if (!opts?.keepStartLock) {
    zonosStartPromise = null;
  }
  if (!cur) return;
  try {
    if (cur.child.exitCode === null && !cur.child.killed) {
      if (IS_WIN && cur.child.pid) {
        await new Promise<void>((resolve) => {
          execFile('taskkill', ['/PID', String(cur.child.pid), '/T', '/F'], { windowsHide: true }, () => resolve());
        });
      }
      if (cur.child.exitCode === null && !cur.child.killed) {
        cur.child.kill('SIGTERM');
      }
      await new Promise<void>((resolve) => {
        if (cur.child.exitCode !== null) {
          resolve();
          return;
        }
        const timer = setTimeout(() => {
          try {
            if (cur.child.exitCode === null) cur.child.kill('SIGKILL');
          } catch {
            /* 무시 */
          }
          resolve();
        }, 2000);
        cur.child.once('exit', () => {
          clearTimeout(timer);
          resolve();
        });
      });
    }
  } catch {
    /* 종료 오류 무시 */
  }
  if (cur.configPath) {
    rmSync(cur.configPath, { force: true });
  }
}

process.once('exit', () => {
  if (activeZonosServer && activeZonosServer.child.exitCode === null && !activeZonosServer.child.killed) {
    try {
      activeZonosServer.child.kill();
    } catch {
      /* 무시 */
    }
  }
});

async function waitForZonosHealth(baseUrl: string, child: ChildProcess, timeoutMs = 25_000): Promise<boolean> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (child.exitCode !== null || child.killed) return false;
    try {
      const res = await fetch(`${baseUrl}/health`, { signal: AbortSignal.timeout(1500) });
      if (res.ok) return true;
    } catch {
      /* 준비 대기 */
    }
    await new Promise((r) => setTimeout(r, 350));
  }
  return false;
}

export function buildZonosServerConfigPayload(params: {
  backbonePath: string;
  backend: ZonosBackend;
}) {
  return {
    models: [
      {
        id: 'zonos3',
        family: 'zonos3',
        path: params.backbonePath,
        task: 'clon',
        mode: 'offline',
        backend: params.backend,
        session_options: {
          'zonos3.voice_cache_slots': 8,
          'zonos3.encoder_backend': 'cpu',
        },
      },
    ],
  };
}

export function buildZonosServerArgs(params: {
  backbonePath: string;
  backend: ZonosBackend;
  port: number;
  voicesDirPath: string;
  configPath: string;
}): string[] {
  return [
    '--host',
    '127.0.0.1',
    '--port',
    String(params.port),
    '--no-ui',
    '--backend',
    params.backend,
    '--threads',
    '6',
    '--voice-dir',
    params.voicesDirPath,
    '--model',
    params.backbonePath,
    '--family',
    'zonos3',
    '--task',
    'clon',
    '--mode',
    'offline',
    '--config',
    params.configPath,
  ];
}

export async function ensureZonosServerRunning(params: {
  serverBinaryPath: string;
  backbonePath: string;
  backend: ZonosBackend;
  port: number;
  voicesDirPath: string;
  spawnImpl?: typeof spawn;
}): Promise<string> {
  const baseUrl = `http://127.0.0.1:${params.port}`;
  if (
    activeZonosServer &&
    activeZonosServer.child.exitCode === null &&
    !activeZonosServer.child.killed &&
    activeZonosServer.port === params.port &&
    activeZonosServer.backend === params.backend &&
    activeZonosServer.modelPath === params.backbonePath
  ) {
    try {
      const res = await fetch(`${baseUrl}/health`, { signal: AbortSignal.timeout(1200) });
      if (res.ok) {
        touchZonosActivity();
        return baseUrl;
      }
    } catch {
      /* 재기동 */
    }
  }

  if (zonosStartPromise) return zonosStartPromise;

  zonosStartPromise = (async () => {
    await stopZonosServer({ keepStartLock: true });
    mkdirSync(params.voicesDirPath, { recursive: true });
    const cfgPath = path.join(os.tmpdir(), `rona-zonos3-server-${params.port}.json`);
    const serverConfigPayload = buildZonosServerConfigPayload({
      backbonePath: params.backbonePath,
      backend: params.backend,
    });
    writeFileSync(cfgPath, JSON.stringify(serverConfigPayload, null, 2), 'utf8');

    const args = buildZonosServerArgs({
      backbonePath: params.backbonePath,
      backend: params.backend,
      port: params.port,
      voicesDirPath: params.voicesDirPath,
      configPath: cfgPath,
    });

    const child = (params.spawnImpl ?? spawn)(params.serverBinaryPath, args, {
      cwd: path.dirname(params.serverBinaryPath),
      env: buildBinaryEnv(params.serverBinaryPath),
      windowsHide: true,
      stdio: 'ignore',
    });
    const spawnErrBox: { error: Error | null } = { error: null };
    child.on('error', (err) => {
      spawnErrBox.error = err;
      if (activeZonosServer?.child === child) {
        activeZonosServer = null;
      }
    });

    activeZonosServer = {
      child,
      port: params.port,
      backend: params.backend,
      modelPath: params.backbonePath,
      voicesDir: params.voicesDirPath,
      configPath: cfgPath,
    };

    child.once('exit', () => {
      if (activeZonosServer?.child === child) {
        activeZonosServer = null;
      }
      rmSync(cfgPath, { force: true });
    });

    const healthy = spawnErrBox.error ? false : await waitForZonosHealth(baseUrl, child, 25_000);
    if (!healthy) {
      await stopZonosServer({ keepStartLock: true });
      throw new Error(
        spawnErrBox.error
          ? `ZONOS3-Mini 음성 서버를 실행하지 못했습니다: ${spawnErrBox.error.message}`
          : 'ZONOS3-Mini 음성 서버가 준비 시간 내에 응답하지 않았습니다.'
      );
    }
    touchZonosActivity();
    return baseUrl;
  })().finally(() => {
    zonosStartPromise = null;
  });

  return zonosStartPromise;
}

// ───────────────────── 한국어 음성 아티팩트 설치기 ─────────────────────

const audioInstallState: AudioInstallStatus = {
  running: false,
  artifactId: '',
  artifactName: '',
  queue: [],
  completed: [],
  percent: 0,
  message: '',
  error: null,
  cancelled: false,
  finishedAt: null,
};

let audioInstallAbort: AbortController | null = null;

export function getAudioInstallStatus(): AudioInstallStatus {
  return {
    ...audioInstallState,
    queue: [...audioInstallState.queue],
    completed: [...audioInstallState.completed],
  };
}

export function cancelAudioInstall(): AudioInstallStatus {
  if (audioInstallAbort) {
    audioInstallState.cancelled = true;
    audioInstallState.message = '다운로드 취소 중...';
    audioInstallAbort.abort();
  }
  return getAudioInstallStatus();
}

export function isSafeArchiveEntryPath(entryPath: string): boolean {
  const normalized = entryPath.replace(/\\/g, '/').trim();
  if (!normalized || normalized.includes('\0')) return false;
  if (normalized.startsWith('/')) return false;
  if (/^[a-zA-Z]:/.test(normalized)) return false;
  const parts = normalized.split('/');
  if (parts.some((p) => p === '..')) return false;
  return true;
}

export async function validateArchiveEntriesSafe(archivePath: string): Promise<void> {
  const { stdout: listOut } = await execFileAsync('tar', ['-tf', archivePath], {
    windowsHide: true,
    maxBuffer: 16 * 1024 * 1024,
  });
  const lines = listOut.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  for (const entry of lines) {
    if (!isSafeArchiveEntryPath(entry)) {
      throw new Error(`압축 파일에 안전하지 않은 경로가 포함되어 있습니다: ${entry}`);
    }
  }
  // 심볼릭 링크/하드링크 탈출 차단
  const { stdout: verboseOut } = await execFileAsync('tar', ['-tvf', archivePath], {
    windowsHide: true,
    maxBuffer: 16 * 1024 * 1024,
  });
  for (const rawLine of verboseOut.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line) continue;
    if (/^[lh]/i.test(line) || /\s+->\s+/.test(line) || /\s+link to\s+/i.test(line)) {
      throw new Error(`압축 파일에 허용되지 않은 링크 항목이 포함되어 있습니다: ${line.slice(0, 120)}`);
    }
  }
}

async function extractArchiveSafely(archivePath: string, destDir: string): Promise<void> {
  await validateArchiveEntriesSafe(archivePath);
  mkdirSync(destDir, { recursive: true });
  await execFileAsync('tar', ['-xf', archivePath, '-C', destDir], {
    windowsHide: true,
    maxBuffer: 16 * 1024 * 1024,
  });
}

async function downloadFileWithProgress(
  url: string,
  destPath: string,
  signal: AbortSignal,
  onProgress: (ratio: number) => void
): Promise<void> {
  mkdirSync(path.dirname(destPath), { recursive: true });
  const tmpPath = `${destPath}.part`;
  const res = await fetch(url, {
    headers: { 'User-Agent': 'rona-pc-server' },
    redirect: 'follow',
    signal,
  });
  if (!res.ok || !res.body) {
    throw new Error(`파일 내려받기 실패 (${res.status}): ${path.basename(destPath)}`);
  }
  const total = Number(res.headers.get('content-length') || 0);
  let received = 0;
  const out = createWriteStream(tmpPath);
  const nodeStream = Readable.fromWeb(res.body as unknown as import('node:stream/web').ReadableStream<Uint8Array>);
  nodeStream.on('data', (chunk: Buffer) => {
    received += chunk.length;
    if (total > 0) onProgress(Math.min(1, received / total));
  });
  try {
    await pipeline(nodeStream, out);
    renameSync(tmpPath, destPath);
  } catch (err) {
    rmSync(tmpPath, { force: true });
    throw err;
  }
}

function computePathDiskBytes(targetPath: string, maxDepth = 4): number {
  if (!targetPath || !existsSync(targetPath)) return 0;
  try {
    const st = statSync(targetPath);
    if (st.isFile()) return st.size;
    if (!st.isDirectory() || maxDepth <= 0) return 0;
    let total = 0;
    for (const entry of readdirSync(targetPath, { withFileTypes: true })) {
      const full = path.join(targetPath, entry.name);
      if (entry.isFile()) {
        try {
          total += statSync(full).size;
        } catch {
          /* 무시 */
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

function resolveInstalledArtifactInfo(
  serverCfg: AudioServerCfg,
  spec: KoreanAudioArtifactSpec
): { installed: boolean; path: string } {
  const defaultTarget = resolveArtifactTargetPath(serverCfg, spec);
  const audio = getEffectiveAudioConfig(serverCfg);
  const runtimeDir = serverCfg.runtime_dir;

  if (spec.id === 'runtime-audiocpp') {
    const zBins = detectZonosBinaries(audio, runtimeDir);
    if (zBins.serverPath || zBins.cliPath) {
      return { installed: true, path: path.dirname(zBins.serverPath || zBins.cliPath) };
    }
  } else if (spec.id === 'runtime-sherpa-onnx') {
    const sOff = detectSherpaBinary(audio, runtimeDir, 'sherpa-onnx-offline');
    const sTts = detectSherpaBinary(audio, runtimeDir, 'sherpa-onnx-offline-tts');
    if (sOff || sTts) {
      return { installed: true, path: path.dirname(sOff || sTts) };
    }
  } else if (spec.id === 'tts-zonos3-mini') {
    const zm = detectZonosModels(audio, serverCfg);
    if (zm.backbonePath) {
      return { installed: true, path: zm.dir || path.dirname(zm.backbonePath) };
    }
  } else if (spec.id === 'tts-supertonic3-ko') {
    const sm = detectSupertonicModels(audio, serverCfg);
    if (sm.dir) {
      return { installed: true, path: sm.dir };
    }
  } else if (spec.id === 'stt-qwen3-asr-0.6b') {
    const qm = detectQwen3AsrModels(audio, serverCfg);
    if (qm.dir) {
      return { installed: true, path: qm.dir };
    }
  } else if (spec.id === 'stt-zipformer-ko') {
    const zfm = detectZipformerKoModels(audio, serverCfg);
    if (zfm.dir) {
      return { installed: true, path: zfm.dir };
    }
  } else if (spec.id === 'vad-silero') {
    const vadPath = detectSileroVadPath(audio, serverCfg);
    if (vadPath) {
      return { installed: true, path: vadPath };
    }
  } else if (spec.id === 'stt-whisper-ko-turbo') {
    const wm = detectWhisperModel(audio, serverCfg);
    if (wm) {
      return { installed: true, path: wm };
    }
  }

  for (const candidate of resolveArtifactCandidatePaths(serverCfg, spec)) {
    if (spec.kind === 'single_file') {
      if (existsSync(candidate)) {
        return { installed: true, path: candidate };
      }
      continue;
    }
    if (!existsSync(candidate)) continue;
    if (spec.requiredMarkers.some((marker) => Boolean(findFileRecursive(candidate, marker, 3)))) {
      return { installed: true, path: candidate };
    }
  }
  return { installed: false, path: defaultTarget };
}

function isArtifactInstalled(serverCfg: AudioServerCfg, spec: KoreanAudioArtifactSpec): boolean {
  return resolveInstalledArtifactInfo(serverCfg, spec).installed;
}

export function getAudioCatalog(serverCfg: AudioServerCfg): {
  ok: true;
  artifacts: AudioCatalogEntry[];
  installStatus: AudioInstallStatus;
} {
  return {
    ok: true,
    artifacts: KOREAN_AUDIO_ARTIFACTS.map((spec) => {
      const info = resolveInstalledArtifactInfo(serverCfg, spec);
      return {
        id: spec.id,
        name: spec.name,
        category: spec.category,
        recommended: spec.recommended,
        description: spec.description,
        sizeHint: spec.sizeHint,
        sizeBytes: info.installed ? computePathDiskBytes(info.path) : 0,
        installed: info.installed,
        targetPath: info.path,
      };
    }),
    installStatus: getAudioInstallStatus(),
  };
}

/**
 * Computes PC-optimal AudioConfig immediately after voice/ASR/VAD artifacts finish installing.
 */
export function buildOptimalPcAudioConfigForInstalledArtifacts(
  currentAudio: AudioConfig,
  completedIds: readonly string[],
  serverCfg: AudioServerCfg
): AudioConfig {
  const next: AudioConfig = {
    ...currentAudio,
    koreanTextNormalize: true,
  };
  const idSet = new Set(completedIds);

  if (idSet.has('tts-zonos3-mini')) {
    next.ttsProvider = 'zonos3_clone';
    next.zonosBackend = currentAudio.zonosBackend || 'cpu';
  } else if (idSet.has('tts-supertonic3-ko')) {
    if (next.ttsProvider !== 'zonos3_clone') {
      next.ttsProvider = 'supertonic3_ko';
    }
    next.supertonicSteps = Math.max(8, Number(currentAudio.supertonicSteps) || 8);
  }

  if (idSet.has('stt-qwen3-asr-0.6b')) {
    next.sttProvider = 'qwen3_asr_local';
  } else if (idSet.has('stt-zipformer-ko')) {
    next.sttProvider = 'zipformer_ko_local';
  } else if (idSet.has('stt-whisper-ko-turbo')) {
    next.sttProvider = 'whisper_local';
  }

  if (idSet.has('vad-silero')) {
    const vadSpec = KOREAN_AUDIO_ARTIFACTS.find((a) => a.id === 'vad-silero');
    if (vadSpec) {
      next.sileroVadModelPath = resolveArtifactTargetPath(serverCfg, vadSpec);
    }
  }

  return next;
}

export function startAudioArtifactInstall(
  serverCfg: AudioServerCfg,
  artifactIds: string[],
  options?: { onComplete?: (completedIds: string[]) => void }
): { accepted: boolean; status: AudioInstallStatus; error?: string } {
  if (audioInstallState.running) {
    return {
      accepted: false,
      status: getAudioInstallStatus(),
      error: '이미 음성 모델 또는 런타임을 설치하고 있습니다.',
    };
  }
  const uniqueIds = [...new Set(artifactIds.map((s) => s.trim()).filter(Boolean))];
  const specs = uniqueIds
    .map((id) => KOREAN_AUDIO_ARTIFACTS.find((a) => a.id === id))
    .filter((a): a is KoreanAudioArtifactSpec => Boolean(a));

  if (specs.length === 0) {
    return {
      accepted: false,
      status: getAudioInstallStatus(),
      error: '설치할 유효한 한국어 음성 항목을 선택해 주세요.',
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
    message: `${specs[0].name} 설치를 준비하는 중...`,
    error: null,
    cancelled: false,
    finishedAt: null,
  });

  const signal = audioInstallAbort.signal;
  void (async () => {
    const dlRoot = path.join(serverCfg.runtime_dir, '_audio_downloads');
    mkdirSync(dlRoot, { recursive: true });
    try {
      for (let i = 0; i < specs.length; i++) {
        if (signal.aborted) throw new Error('사용자가 설치를 취소했습니다.');
        const spec = specs[i];
        const target = resolveArtifactTargetPath(serverCfg, spec);
        audioInstallState.artifactId = spec.id;
        audioInstallState.artifactName = spec.name;
        const basePct = (i / specs.length) * 100;
        const slicePct = 100 / specs.length;

        if (spec.kind === 'archive' && spec.archiveUrl) {
          const archiveName = path.basename(new URL(spec.archiveUrl).pathname) || `${spec.id}.tar.bz2`;
          const archivePath = path.join(dlRoot, archiveName);
          audioInstallState.message = `${spec.name} 내려받는 중...`;
          await downloadFileWithProgress(spec.archiveUrl, archivePath, signal, (ratio) => {
            audioInstallState.percent = Math.round(basePct + ratio * slicePct * 0.85);
          });
          audioInstallState.message = `${spec.name} 압축 해제 중...`;
          await extractArchiveSafely(archivePath, target);
          rmSync(archivePath, { force: true });
        } else if (spec.kind === 'single_file' && spec.files?.[0]) {
          audioInstallState.message = `${spec.name} 내려받는 중...`;
          await downloadFileWithProgress(spec.files[0].url, target, signal, (ratio) => {
            audioInstallState.percent = Math.round(basePct + ratio * slicePct);
          });
        } else if (spec.kind === 'files' && spec.files?.length) {
          mkdirSync(target, { recursive: true });
          for (let fIdx = 0; fIdx < spec.files.length; fIdx++) {
            if (signal.aborted) throw new Error('사용자가 설치를 취소했습니다.');
            const fileSpec = spec.files[fIdx];
            const destFile = path.join(target, fileSpec.relativeDest);
            audioInstallState.message = `${spec.name} (${fIdx + 1}/${spec.files.length}) 내려받는 중...`;
            await downloadFileWithProgress(fileSpec.url, destFile, signal, (ratio) => {
              const subRatio = (fIdx + ratio) / spec.files!.length;
              audioInstallState.percent = Math.round(basePct + subRatio * slicePct);
            });
          }
        }
        audioInstallState.completed.push(spec.id);
        audioInstallState.percent = Math.round(((i + 1) / specs.length) * 100);
      }

      audioInstallState.percent = 100;
      if (audioInstallState.completed.length > 0 && options?.onComplete) {
        try {
          options.onComplete([...audioInstallState.completed]);
        } catch {
          // Ignore callback errors
        }
      }
      audioInstallState.message = '설치 완료 · PC 환경에 맞는 최적 설정이 자동 적용되었습니다.';
      audioInstallState.finishedAt = Date.now();
    } catch (err) {
      const aborted = signal.aborted || audioInstallState.cancelled;
      audioInstallState.error = aborted ? null : err instanceof Error ? err.message : String(err);
      audioInstallState.message = aborted
        ? '설치가 취소되었습니다.'
        : `설치 실패: ${audioInstallState.error}`;
      audioInstallState.finishedAt = Date.now();
    } finally {
      audioInstallState.running = false;
      audioInstallAbort = null;
      rmSync(dlRoot, { recursive: true, force: true });
    }
  })();

  return { accepted: true, status: getAudioInstallStatus() };
}

const AUDIO_ARTIFACT_ALIAS_MAP: Record<string, KoreanAudioArtifactSpec['id']> = {
  'runtime-audiocpp': 'runtime-audiocpp',
  'audio-cpp': 'runtime-audiocpp',
  'audiocpp': 'runtime-audiocpp',
  'runtime-sherpa-onnx': 'runtime-sherpa-onnx',
  'sherpa-onnx': 'runtime-sherpa-onnx',
  'tts-zonos3-mini': 'tts-zonos3-mini',
  'zonos3-mini': 'tts-zonos3-mini',
  'zonos3': 'tts-zonos3-mini',
  'tts-supertonic3-ko': 'tts-supertonic3-ko',
  'supertonic-3-ko': 'tts-supertonic3-ko',
  'supertonic3': 'tts-supertonic3-ko',
  'stt-qwen3-asr-0.6b': 'stt-qwen3-asr-0.6b',
  'qwen3-asr-0.6b': 'stt-qwen3-asr-0.6b',
  'stt-zipformer-ko': 'stt-zipformer-ko',
  'zipformer-ko': 'stt-zipformer-ko',
  'vad-silero': 'vad-silero',
  'silero_vad.onnx': 'vad-silero',
  'silero-vad': 'vad-silero',
  'stt-whisper-ko-turbo': 'stt-whisper-ko-turbo',
  'whisper-ko-turbo': 'stt-whisper-ko-turbo',
  'whisper': 'stt-whisper-ko-turbo',
};

export interface AudioArtifactUninstallResult {
  ok: boolean;
  id: string;
  name?: string;
  deleted: boolean;
  freedBytes: number;
  removedPaths: string[];
  error?: string;
  status?: AudioRuntimeStatus;
  catalog?: ReturnType<typeof getAudioCatalog>;
}

function isStrictChildPath(parentDir: string, targetPath: string): boolean {
  if (!parentDir || !targetPath) return false;
  const normParent = path.resolve(parentDir);
  const normTarget = path.resolve(targetPath);
  const rel = path.relative(normParent, normTarget);
  return Boolean(rel && rel !== '.' && !rel.startsWith('..') && !path.isAbsolute(rel));
}

async function removePathWithRetry(targetPath: string, retries = 5): Promise<boolean> {
  for (let attempt = 0; attempt < retries; attempt++) {
    if (!existsSync(targetPath)) return true;
    try {
      rmSync(targetPath, { recursive: true, force: true });
      if (!existsSync(targetPath)) return true;
    } catch {
      /* 파일 핸들 해제 대기 후 재시도 */
    }
    if (attempt < retries - 1) {
      await new Promise((r) => setTimeout(r, 120 * (attempt + 1)));
    }
  }
  return !existsSync(targetPath);
}

/**
 * 설치된 PC 음성 모델 또는 음성 실행 엔진을 안전하게 중지·삭제하고 최신 상태와 확보 용량을 반환합니다.
 */
export async function uninstallAudioArtifact(
  serverCfg: AudioServerCfg,
  rawArtifactId: string,
  env?: AudioRuntimeStatusEnv
): Promise<AudioArtifactUninstallResult> {
  const cleanKey = String(rawArtifactId || '').trim().toLowerCase();
  const canonicalId = AUDIO_ARTIFACT_ALIAS_MAP[cleanKey];
  const spec = canonicalId ? KOREAN_AUDIO_ARTIFACTS.find((a) => a.id === canonicalId) : undefined;
  if (!spec) {
    return {
      ok: false,
      id: rawArtifactId,
      deleted: false,
      freedBytes: 0,
      removedPaths: [],
      error: `삭제할 수 없는 음성 모델 항목입니다: ${rawArtifactId}`,
    };
  }

  if (
    audioInstallState.running &&
    (audioInstallState.artifactId === spec.id || audioInstallState.queue.includes(spec.id))
  ) {
    return {
      ok: false,
      id: spec.id,
      name: spec.name,
      deleted: false,
      freedBytes: 0,
      removedPaths: [],
      error: '현재 설치가 진행 중인 음성 모델은 삭제할 수 없습니다. 설치를 먼저 취소해 주세요.',
    };
  }

  // 점유 중인 오디오 프로세스 안전 중지
  if (spec.id === 'runtime-audiocpp' || spec.id === 'tts-zonos3-mini') {
    await stopZonosServer();
  }

  const allowedParents =
    spec.targetBase === 'runtime'
      ? [path.resolve(serverCfg.runtime_dir)]
      : [...resolveAudioModelsRoots(serverCfg), path.resolve(appRoot(), 'models')];

  const installedInfo = resolveInstalledArtifactInfo(serverCfg, spec);
  const rawCandidates = [
    ...(installedInfo.installed && installedInfo.path ? [installedInfo.path] : []),
    ...resolveArtifactCandidatePaths(serverCfg, spec),
  ];

  const uniqueExisting = [...new Set(rawCandidates.map((p) => path.resolve(p)))].filter((p) => {
    if (!existsSync(p)) return false;
    return allowedParents.some((parent) => isStrictChildPath(parent, p));
  });

  // runtime 아카이브가 서브폴더(bin 등) 내부로 감지된 경우 상위 대상 폴더(audio-cpp / sherpa-onnx)를 함께 정리
  if (spec.targetBase === 'runtime') {
    const canonicalTarget = path.resolve(resolveArtifactTargetPath(serverCfg, spec));
    if (
      existsSync(canonicalTarget) &&
      allowedParents.some((parent) => isStrictChildPath(parent, canonicalTarget)) &&
      !uniqueExisting.includes(canonicalTarget)
    ) {
      uniqueExisting.push(canonicalTarget);
    }
  }

  let freedBytes = 0;
  const removedPaths: string[] = [];
  for (const targetPath of uniqueExisting) {
    if (!existsSync(targetPath)) continue;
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
        error: `파일이 사용 중이어서 삭제하지 못했습니다: ${path.basename(targetPath)}`,
        status: getAudioStatus(serverCfg, env),
        catalog: getAudioCatalog(serverCfg),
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
    catalog: getAudioCatalog(serverCfg),
  };
}

// ───────────────────── 상태 점검 ─────────────────────

export function getAudioStatus(
  serverCfg: AudioServerCfg,
  env?: AudioRuntimeStatusEnv
): AudioRuntimeStatus {
  const audio = getEffectiveAudioConfig(serverCfg);
  const runtimeDir = serverCfg.runtime_dir;

  const sherpaOfflineBin = detectSherpaBinary(audio, runtimeDir, 'sherpa-onnx-offline');
  const sherpaTtsBin = detectSherpaBinary(audio, runtimeDir, 'sherpa-onnx-offline-tts');
  const sileroVadPath = detectSileroVadPath(audio, serverCfg);

  const qwenModels = detectQwen3AsrModels(audio, serverCfg);
  const zipModels = detectZipformerKoModels(audio, serverCfg);
  const senseModels = detectSenseVoiceKoModels(audio, serverCfg);
  const whisperBin = detectWhisperBinary(audio, runtimeDir);
  const whisperModel = detectWhisperModel(audio, serverCfg);

  const sttEngines: AudioRuntimeStatus['engines']['stt'] = {
    qwen3_asr_local: {
      available: Boolean(sherpaOfflineBin && qwenModels.convFrontend && qwenModels.encoder && qwenModels.decoder),
      binaryPath: sherpaOfflineBin,
      modelPath: qwenModels.dir,
      ...(!sherpaOfflineBin
        ? { reason: 'sherpa-onnx 런타임이 필요합니다.' }
        : !qwenModels.dir
          ? { reason: 'Qwen3-ASR 0.6B 모델이 설치되지 않았습니다.' }
          : {}),
    },
    zipformer_ko_local: {
      available: Boolean(sherpaOfflineBin && zipModels.encoder && zipModels.decoder && zipModels.joiner && zipModels.tokens),
      binaryPath: sherpaOfflineBin,
      modelPath: zipModels.dir,
      ...(!sherpaOfflineBin
        ? { reason: 'sherpa-onnx 런타임이 필요합니다.' }
        : !zipModels.dir
          ? { reason: 'Zipformer 한국어 모델이 설치되지 않았습니다.' }
          : {}),
    },
    whisper_local: {
      available: Boolean(whisperBin && whisperModel),
      binaryPath: whisperBin,
      modelPath: whisperModel,
      ...(!whisperBin
        ? { reason: 'whisper-cli 바이너리가 없습니다.' }
        : !whisperModel
          ? { reason: 'Whisper 모델 파일이 없습니다.' }
          : {}),
    },
    sensevoice_ko_local: {
      available: Boolean(sherpaOfflineBin && senseModels.model && senseModels.tokens && !senseModels.blockedCorrupted),
      binaryPath: sherpaOfflineBin,
      modelPath: senseModels.dir,
      ...(senseModels.blockedCorrupted
        ? { reason: '한국어 손상이 확인된 2025-09-09 체크포인트는 차단됩니다. 2024-07-17 버전을 사용해 주세요.' }
        : !sherpaOfflineBin
          ? { reason: 'sherpa-onnx 런타임이 필요합니다.' }
          : !senseModels.dir
            ? { reason: 'SenseVoice 한국어 모델이 설치되지 않았습니다.' }
            : {}),
    },
  };

  const zonosBins = detectZonosBinaries(audio, runtimeDir);
  const zonosModels = detectZonosModels(audio, serverCfg);
  const supertonicModels = detectSupertonicModels(audio, serverCfg);
  const legacyTtsBin = detectLegacyTtsBinary(audio, runtimeDir);
  const hasExternalUrl = Boolean(audio.externalCloneApiUrl && /^https?:\/\//i.test(audio.externalCloneApiUrl));
  const windowsSapiAvailable = IS_WIN && audio.ttsProvider === 'local_tts';

  const ttsEngines: AudioRuntimeStatus['engines']['tts'] = {
    zonos3_clone: {
      available: Boolean((zonosBins.serverPath || zonosBins.cliPath) && zonosModels.backbonePath && zonosModels.zacPath),
      binaryPath: zonosBins.serverPath || zonosBins.cliPath,
      modelPath: zonosModels.dir,
      ...(!(zonosBins.serverPath || zonosBins.cliPath)
        ? { reason: 'audio.cpp 런타임이 설치되지 않았습니다.' }
        : !zonosModels.backbonePath
          ? { reason: 'ZONOS3-Mini GGUF 모델이 설치되지 않았습니다.' }
          : {}),
    },
    supertonic3_ko: {
      available: Boolean(sherpaTtsBin && supertonicModels.dir),
      binaryPath: sherpaTtsBin,
      modelPath: supertonicModels.dir,
      ...(!sherpaTtsBin
        ? { reason: 'sherpa-onnx 음성 합성 런타임이 필요합니다.' }
        : !supertonicModels.dir
          ? { reason: 'Supertonic-3 한국어 모델이 설치되지 않았습니다.' }
          : {}),
    },
    external_clone_api: {
      available: hasExternalUrl,
      binaryPath: '',
      modelPath: audio.externalCloneApiUrl,
      ...(!hasExternalUrl ? { reason: '외부 보이스 클로닝 API 주소가 설정되지 않았습니다.' } : {}),
    },
    local_tts: {
      available: Boolean(legacyTtsBin || windowsSapiAvailable),
      binaryPath: legacyTtsBin,
      modelPath: audio.ttsVoice,
    },
  };

  // STT 우선순위 선택
  const sttOrder: Array<Exclude<SttProvider, 'browser_fallback'>> = [
    'qwen3_asr_local',
    'zipformer_ko_local',
    'whisper_local',
    'sensevoice_ko_local',
  ];
  let activeStt: SttProvider = 'browser_fallback';
  if (audio.sttProvider !== 'browser_fallback' && sttEngines[audio.sttProvider]?.available) {
    activeStt = audio.sttProvider;
  } else if (audio.sttProvider !== 'browser_fallback') {
    const firstReady = sttOrder.find((p) => sttEngines[p].available);
    if (firstReady) activeStt = firstReady;
  }
  const activeSttInfo = activeStt !== 'browser_fallback' ? sttEngines[activeStt] : null;
  const sttAvailable = Boolean(activeSttInfo?.available);

  // TTS 우선순위 선택
  const ttsOrder: Array<Exclude<TtsProvider, 'browser_fallback'>> = [
    'zonos3_clone',
    'supertonic3_ko',
    'external_clone_api',
    'local_tts',
  ];
  let activeTts: TtsProvider = 'browser_fallback';
  if (audio.ttsProvider !== 'browser_fallback' && ttsEngines[audio.ttsProvider]?.available) {
    activeTts = audio.ttsProvider;
  } else if (audio.ttsProvider !== 'browser_fallback') {
    const firstReady = ttsOrder.find((p) => ttsEngines[p].available);
    if (firstReady) activeTts = firstReady;
  }

  let ttsEngine: AudioRuntimeStatus['tts']['engine'] = 'browser_fallback';
  let ttsBinaryPath = '';
  let ttsModelPath = '';
  if (activeTts === 'zonos3_clone') {
    ttsEngine = zonosBins.serverPath ? 'zonos3_server' : 'zonos3_cli';
    ttsBinaryPath = zonosBins.serverPath || zonosBins.cliPath;
    ttsModelPath = zonosModels.dir;
  } else if (activeTts === 'supertonic3_ko') {
    ttsEngine = 'supertonic3_ko';
    ttsBinaryPath = sherpaTtsBin;
    ttsModelPath = supertonicModels.dir;
  } else if (activeTts === 'external_clone_api') {
    ttsEngine = 'external_clone_api';
    ttsModelPath = audio.externalCloneApiUrl;
  } else if (activeTts === 'local_tts') {
    ttsEngine = legacyTtsBin ? 'binary' : 'windows_sapi';
    ttsBinaryPath = legacyTtsBin;
    ttsModelPath = audio.ttsVoice;
  }
  const ttsAvailable = activeTts !== 'browser_fallback';

  let voiceBankCount = 0;
  try {
    voiceBankCount = new VoiceBankStore().list().length;
  } catch {
    voiceBankCount = 0;
  }

  const recommendedStt: SttProvider = sttOrder.find((p) => sttEngines[p].available) ?? 'qwen3_asr_local';
  const recommendedTts: TtsProvider =
    ttsEngines.zonos3_clone.available
      ? 'zonos3_clone'
      : ttsEngines.supertonic3_ko.available
        ? 'supertonic3_ko'
        : 'zonos3_clone';

  const zonosRunning = isZonosServerRunning();
  const voiceBankDirPath = voicesDir();
  const cpus = os.cpus();
  const device: AudioDeviceEnvInfo = {
    audioBackend: audio.zonosBackend,
    gpuBackend: String(env?.gpu?.backend || 'cpu'),
    gpuDeviceName: String(env?.gpu?.deviceName || ''),
    vramTotalMb: Number(env?.gpu?.vramTotalMb) || 0,
    vramUsedMb: Number(env?.gpu?.vramUsedMb) || 0,
    vramFreeMb: Number(env?.gpu?.vramFreeMb) || 0,
    cudaVersion: String(env?.cuda?.version || ''),
    cudaSource: String(env?.cuda?.source || 'none'),
    cpuModel: String(env?.cpu?.model || cpus?.[0]?.model || ''),
    cpuCores: Number(env?.cpu?.logicalCores) || cpus?.length || 0,
  };

  const models: AudioModelRuntimeInfo[] = KOREAN_AUDIO_ARTIFACTS.map((spec) => {
    const info = resolveInstalledArtifactInfo(serverCfg, spec);
    const targetPath = info.path;
    const installed = info.installed;
    const isZonosSpec = spec.id === 'tts-zonos3-mini';
    const isSupertonicSpec = spec.id === 'tts-supertonic3-ko';
    const isActiveModel =
      (isZonosSpec && activeTts === 'zonos3_clone') ||
      (isSupertonicSpec && activeTts === 'supertonic3_ko') ||
      (spec.id === 'stt-qwen3-asr-0.6b' && activeStt === 'qwen3_asr_local') ||
      (spec.id === 'stt-zipformer-ko' && activeStt === 'zipformer_ko_local') ||
      (spec.id === 'stt-whisper-ko-turbo' && activeStt === 'whisper_local') ||
      (spec.id === 'vad-silero' && Boolean(sileroVadPath));
    const statusLabel: 'running' | 'ready' | 'not_installed' = !installed
      ? 'not_installed'
      : isZonosSpec && zonosRunning
        ? 'running'
        : 'ready';
    return {
      id: spec.id,
      name: spec.name,
      category: spec.category,
      installed,
      active: isActiveModel && installed,
      status: statusLabel,
      sizeHint: spec.sizeHint,
      sizeBytes: installed ? computePathDiskBytes(targetPath) : 0,
      path: targetPath,
    };
  });

  return {
    ok: true,
    stt: {
      provider: activeStt,
      configuredProvider: audio.sttProvider,
      available: sttAvailable,
      binaryPath: activeSttInfo?.binaryPath || '',
      modelPath: activeSttInfo?.modelPath || '',
      sileroVadPath,
      fallback: sttAvailable ? null : 'browser',
      message: sttAvailable
        ? `한국어 로컬 음성 인식(${activeStt})이 준비되었습니다.`
        : '설치된 로컬 한국어 음성 인식 엔진이 없어 브라우저 폴백을 안내합니다.',
    },
    tts: {
      provider: activeTts,
      configuredProvider: audio.ttsProvider,
      available: ttsAvailable,
      engine: ttsEngine,
      binaryPath: ttsBinaryPath,
      modelPath: ttsModelPath,
      voice: audio.ttsVoice || '',
      fallback: ttsAvailable ? null : 'browser',
      message: ttsAvailable
        ? `한국어 로컬 음성 합성(${activeTts})이 준비되었습니다.`
        : '설치된 로컬 한국어 음성 합성 엔진이 없어 브라우저 폴백을 안내합니다.',
    },
    engines: {
      stt: sttEngines,
      tts: ttsEngines,
    },
    recommendedStt,
    recommendedTts,
    voiceBankCount,
    zonosServerRunning: zonosRunning,
    zonosBackend: audio.zonosBackend,
    voiceBankDir: voiceBankDirPath,
    device,
    models,
  };
}

// ───────────────────── 멀티 엔진 한국어 STT 실행 ─────────────────────

function decodeBase64Payload(raw: string): Buffer {
  const clean = raw.trim();
  const commaIdx = clean.indexOf(',');
  const b64 = commaIdx >= 0 ? clean.slice(commaIdx + 1) : clean;
  return Buffer.from(b64, 'base64');
}

function parseSherpaOfflineTranscript(stdout: string, stderr: string): string {
  const combined = `${stdout}\n${stderr}`;
  // sherpa-onnx-offline 출력은 JSON 라인({"text": "..."}) 또는 마지막 비어있지 않은 텍스트 라인 포함
  const lines = combined
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  for (let i = lines.length - 1; i >= 0; i--) {
    const line = lines[i];
    if (line.startsWith('{') && line.endsWith('}')) {
      try {
        const parsed = JSON.parse(line) as { text?: string };
        if (typeof parsed.text === 'string') return parsed.text.trim();
      } catch {
        /* 다음 줄 확인 */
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
  const cleanStdout = stdout
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l && !l.startsWith('----') && !l.endsWith('.wav') && !/^Elapsed seconds/i.test(l));
  return cleanStdout[cleanStdout.length - 1] || '';
}

function ensure16kMonoWavBuffer(rawBuf: Buffer, mimeType?: string): Buffer | null {
  const parsed = parseWavBuffer(rawBuf);
  if (parsed) {
    const resampled =
      parsed.sampleRate === STT_SAMPLE_RATE
        ? parsed.samples
        : resampleFloat32(parsed.samples, parsed.sampleRate, STT_SAMPLE_RATE);
    return encodeWav16BitMono(resampled, STT_SAMPLE_RATE);
  }
  if ((mimeType || '').toLowerCase().includes('pcm')) {
    const numSamples = Math.floor(rawBuf.length / 2);
    const samples = new Float32Array(numSamples);
    for (let i = 0; i < numSamples; i++) {
      samples[i] = rawBuf.readInt16LE(i * 2) / 32768;
    }
    return encodeWav16BitMono(samples, STT_SAMPLE_RATE);
  }
  return null;
}

export async function runLocalStt(
  serverCfg: AudioServerCfg,
  body: SttRequestBody
): Promise<SttResponse> {
  const audio = getEffectiveAudioConfig(serverCfg);
  const status = getAudioStatus(serverCfg);
  const requestedProvider = body.provider || status.stt.provider;
  const effectiveProvider: SttProvider =
    requestedProvider !== 'browser_fallback' && status.engines.stt[requestedProvider]?.available
      ? requestedProvider
      : status.stt.available
        ? status.stt.provider
        : 'browser_fallback';

  if (effectiveProvider === 'browser_fallback') {
    return {
      ok: true,
      provider: 'browser_fallback',
      fallback: 'browser',
      message: status.stt.message,
    };
  }

  const rawAudio = (body.audioBase64 || '').trim();
  if (!rawAudio) {
    return {
      ok: false,
      provider: effectiveProvider,
      message: '인식할 오디오 데이터(audioBase64)가 비어 있습니다.',
    };
  }

  const rawBuf = decodeBase64Payload(rawAudio);
  const tmpDir = mkdtempSync(path.join(os.tmpdir(), 'rona-stt-'));
  try {
    const wav16k = ensure16kMonoWavBuffer(rawBuf, body.mimeType);
    let inFile: string;
    if (wav16k) {
      inFile = path.join(tmpDir, 'input_16k.wav');
      writeFileSync(inFile, wav16k);
    } else {
      const ext = (body.mimeType || '').includes('wav')
        ? '.wav'
        : (body.mimeType || '').includes('mp3') || (body.mimeType || '').includes('mpeg')
          ? '.mp3'
          : (body.mimeType || '').includes('ogg')
            ? '.ogg'
            : '.webm';
      inFile = path.join(tmpDir, `input${ext}`);
      writeFileSync(inFile, rawBuf);
    }

    const lang = (body.language || 'ko').trim().toLowerCase().split(/[-_]/)[0] || 'ko';
    let rawText = '';

    if (effectiveProvider === 'qwen3_asr_local') {
      const bin = status.engines.stt.qwen3_asr_local.binaryPath;
      const m = detectQwen3AsrModels(audio, serverCfg);
      const args = [
        `--qwen3-asr-conv-frontend=${m.convFrontend}`,
        `--qwen3-asr-encoder=${m.encoder}`,
        `--qwen3-asr-decoder=${m.decoder}`,
        `--qwen3-asr-tokenizer=${m.tokenizerDir}`,
        '--num-threads=4',
        inFile,
      ];
      const { stdout, stderr } = await execFileAsync(bin, args, {
        timeout: 90_000,
        windowsHide: true,
        maxBuffer: 8 * 1024 * 1024,
        env: buildBinaryEnv(bin),
      });
      rawText = parseSherpaOfflineTranscript(stdout, stderr);
    } else if (effectiveProvider === 'zipformer_ko_local') {
      const bin = status.engines.stt.zipformer_ko_local.binaryPath;
      const m = detectZipformerKoModels(audio, serverCfg);
      const args = [
        `--encoder=${m.encoder}`,
        `--decoder=${m.decoder}`,
        `--joiner=${m.joiner}`,
        `--tokens=${m.tokens}`,
        '--num-threads=4',
        inFile,
      ];
      const { stdout, stderr } = await execFileAsync(bin, args, {
        timeout: 60_000,
        windowsHide: true,
        maxBuffer: 8 * 1024 * 1024,
        env: buildBinaryEnv(bin),
      });
      rawText = parseSherpaOfflineTranscript(stdout, stderr);
    } else if (effectiveProvider === 'sensevoice_ko_local') {
      const bin = status.engines.stt.sensevoice_ko_local.binaryPath;
      const m = detectSenseVoiceKoModels(audio, serverCfg);
      if (m.blockedCorrupted) {
        return {
          ok: false,
          provider: 'sensevoice_ko_local',
          message: '손상된 2025-09-09 SenseVoice 모델은 한국어 인식이 깨지므로 2024-07-17 체크포인트로 교체해 주세요.',
        };
      }
      const args = [
        `--sense-voice-model=${m.model}`,
        `--tokens=${m.tokens}`,
        '--sense-voice-language=ko',
        '--sense-voice-use-itn=1',
        '--num-threads=4',
        inFile,
      ];
      const { stdout, stderr } = await execFileAsync(bin, args, {
        timeout: 60_000,
        windowsHide: true,
        maxBuffer: 8 * 1024 * 1024,
        env: buildBinaryEnv(bin),
      });
      rawText = parseSherpaOfflineTranscript(stdout, stderr);
    } else if (effectiveProvider === 'whisper_local') {
      const bin = status.engines.stt.whisper_local.binaryPath;
      const modelPath = status.engines.stt.whisper_local.modelPath;
      const outPrefix = path.join(tmpDir, 'transcript');
      const args = ['-m', modelPath, '-f', inFile, '-otxt', '-of', outPrefix, '--no-timestamps', '-l', lang];
      if (status.stt.sileroVadPath && existsSync(status.stt.sileroVadPath)) {
        args.push('--vad', '--vad-model', status.stt.sileroVadPath);
      }
      const { stdout } = await execFileAsync(bin, args, {
        timeout: 90_000,
        windowsHide: true,
        maxBuffer: 8 * 1024 * 1024,
        env: buildBinaryEnv(bin),
      });
      const txtFile = `${outPrefix}.txt`;
      rawText = existsSync(txtFile) ? readFileSync(txtFile, 'utf8').trim() : stdout.trim();
    }

    const cleaned = filterKoreanSttHallucinations(rawText);
    return {
      ok: true,
      provider: effectiveProvider,
      text: cleaned,
    };
  } catch (err) {
    return {
      ok: true,
      provider: 'browser_fallback',
      fallback: 'browser',
      message: `로컬 음성 인식 실행 실패로 브라우저 폴백을 안내합니다: ${err instanceof Error ? err.message : String(err)}`,
    };
  } finally {
    rmSync(tmpDir, { recursive: true, force: true });
  }
}

// ───────────────────── 멀티 엔진 한국어 TTS & 클로닝 실행 ─────────────────────

export function buildZonosServerSpeechPayload(params: {
  chunk: string;
  voiceId?: string;
  voiceRefPath?: string;
  embeddingPath?: string;
  language: string;
  textNormalization: boolean;
  speed?: number;
}): Record<string, unknown> {
  const options: Record<string, string | boolean> = {
    language: params.language || 'ko',
    text_normalization: Boolean(params.textNormalization),
  };

  const hasEmbedding = Boolean(params.embeddingPath && existsSync(params.embeddingPath));
  const hasVoiceRef = !hasEmbedding && Boolean(params.voiceRefPath && existsSync(params.voiceRefPath));
  const trimmedVoiceId = params.voiceId?.trim() || '';

  const payload: Record<string, unknown> = {
    model: 'zonos3',
    input: params.chunk,
    text: params.chunk,
    response_format: 'wav',
    ...(typeof params.speed === 'number' ? { speed: params.speed } : {}),
    options,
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

export async function synthesizeZonosChunkViaServer(params: {
  baseUrl: string;
  chunk: string;
  voiceId?: string;
  voiceRefPath?: string;
  embeddingPath?: string;
  language: string;
  textNormalization: boolean;
  speed?: number;
}): Promise<Buffer> {
  const payload = buildZonosServerSpeechPayload(params);

  let res = await fetch(`${params.baseUrl}/v1/audio/speech`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal: AbortSignal.timeout(120_000),
  });
  if (res.status === 404) {
    res = await fetch(`${params.baseUrl}/synthesize`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal: AbortSignal.timeout(120_000),
    });
  }
  if (!res.ok) {
    const errText = await res.text().catch(() => '');
    throw new Error(`ZONOS3-Mini 서버 합성 오류 (${res.status}): ${errText.slice(0, 200)}`);
  }
  const ct = (res.headers.get('content-type') || '').toLowerCase();
  if (ct.includes('application/json')) {
    const j = (await res.json()) as { audioBase64?: string; audio?: string };
    const b64 = j.audioBase64 || j.audio || '';
    if (!b64) throw new Error('ZONOS3-Mini 서버가 오디오 데이터를 반환하지 않았습니다.');
    return decodeBase64Payload(b64);
  }
  return Buffer.from(await res.arrayBuffer());
}

async function synthesizeZonosChunkViaCli(params: {
  cliBinaryPath: string;
  backbonePath: string;
  backend: ZonosBackend;
  chunk: string;
  voiceRefPath?: string;
  embeddingPath?: string;
  language: string;
  textNormalization: boolean;
  tmpDir: string;
  chunkIndex: number;
}): Promise<Buffer> {
  const outDir = path.join(params.tmpDir, `zonos_chunk_${params.chunkIndex}`);
  mkdirSync(outDir, { recursive: true });
  const args = [
    '--task',
    'clon',
    '--family',
    'zonos3',
    '--model',
    params.backbonePath,
    '--backend',
    params.backend,
    '--text',
    params.chunk,
    '--request-option',
    `language=${params.language || 'ko'}`,
    '--request-option',
    `text_normalization=${params.textNormalization ? 'true' : 'false'}`,
    '--out-dir',
    outDir,
  ];
  if (params.embeddingPath && existsSync(params.embeddingPath)) {
    args.push('--request-option', `speaker_embedding_file=${params.embeddingPath}`);
  } else if (params.voiceRefPath && existsSync(params.voiceRefPath)) {
    args.push('--voice-ref', params.voiceRefPath);
  }

  await execFileAsync(params.cliBinaryPath, args, {
    timeout: 120_000,
    windowsHide: true,
    maxBuffer: 8 * 1024 * 1024,
    cwd: path.dirname(params.cliBinaryPath),
    env: buildBinaryEnv(params.cliBinaryPath),
  });

  const files = readdirSync(outDir);
  const wavName = files.find((f) => f.toLowerCase().endsWith('.wav'));
  if (!wavName) throw new Error('ZONOS3-Mini CLI가 WAV 출력 파일을 생성하지 않았습니다.');
  return readFileSync(path.join(outDir, wavName));
}

async function synthesizeExternalCloneApi(params: {
  url: string;
  format: ExternalCloneApiFormat;
  text: string;
  voice?: string;
  referenceAudioBase64?: string;
  referenceAudioPath?: string;
  promptText?: string;
  language: string;
  rate?: number;
}): Promise<{ audioBase64: string; mimeType: string }> {
  let payload: Record<string, unknown>;
  if (params.format === 'gpt_sovits_v2') {
    payload = {
      text: params.text,
      text_lang: params.language || 'ko',
      ...(params.referenceAudioPath ? { ref_audio_path: params.referenceAudioPath } : {}),
      ...(params.referenceAudioBase64 ? { ref_audio_base64: params.referenceAudioBase64 } : {}),
      prompt_text: params.promptText || '',
      prompt_lang: params.language || 'ko',
      speed_factor: typeof params.rate === 'number' && params.rate > 0 ? params.rate : 1.0,
    };
  } else if (params.format === 'cosyvoice') {
    payload = {
      text: params.text,
      language: params.language || 'ko',
      voice: params.voice || 'default',
      ...(params.promptText ? { prompt_text: params.promptText } : {}),
      ...(params.referenceAudioBase64 ? { prompt_audio_base64: params.referenceAudioBase64 } : {}),
      speed: typeof params.rate === 'number' && params.rate > 0 ? params.rate : 1.0,
    };
  } else {
    payload = {
      model: 'tts-1',
      input: params.text,
      voice: params.voice || 'alloy',
      language: params.language || 'ko',
      ...(params.referenceAudioBase64 ? { reference_audio: params.referenceAudioBase64 } : {}),
      ...(params.promptText ? { reference_text: params.promptText } : {}),
      speed: typeof params.rate === 'number' && params.rate > 0 ? params.rate : 1.0,
    };
  }

  const res = await fetch(params.url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal: AbortSignal.timeout(120_000),
  });
  if (!res.ok) {
    const errBody = await res.text().catch(() => '');
    throw new Error(`외부 보이스 클로닝 서버 응답 오류 (${res.status}): ${errBody.slice(0, 200)}`);
  }
  const ct = (res.headers.get('content-type') || 'audio/wav').toLowerCase();
  if (ct.includes('application/json')) {
    const j = (await res.json()) as { audioBase64?: string; audio?: string; mimeType?: string };
    const b64 = j.audioBase64 || j.audio || '';
    if (!b64) throw new Error('외부 보이스 클로닝 서버가 오디오 데이터를 반환하지 않았습니다.');
    return { audioBase64: b64, mimeType: j.mimeType || 'audio/wav' };
  }
  const buf = Buffer.from(await res.arrayBuffer());
  return {
    audioBase64: buf.toString('base64'),
    mimeType: ct.split(';')[0] || 'audio/wav',
  };
}

export async function runLocalTts(
  serverCfg: AudioServerCfg,
  body: TtsRequestBody
): Promise<TtsResponse> {
  const rawText = (body.text || '').trim();
  if (!rawText) {
    return {
      ok: false,
      provider: 'browser_fallback',
      message: '합성할 텍스트가 비어 있습니다.',
    };
  }

  const audio = getEffectiveAudioConfig(serverCfg);
  const status = getAudioStatus(serverCfg);
  const readNarration = typeof body.readNarration === 'boolean' ? body.readNarration : audio.readNarration;
  const language = (body.language || 'ko').trim().toLowerCase().split(/[-_]/)[0] || 'ko';

  const requestedVoiceId = (body.voiceId || '').trim();
  const voiceStore = new VoiceBankStore();
  const voiceEntry = requestedVoiceId ? voiceStore.get(requestedVoiceId) : null;
  const hasInlineRef = Boolean(body.referenceAudioBase64 && body.referenceAudioBase64.trim());
  if (requestedVoiceId && !voiceEntry && !hasInlineRef) {
    return {
      ok: false,
      statusCode: 404,
      provider: body.provider || 'zonos3_clone',
      message: '선택한 음성 레퍼런스를 PC 서버에서 찾을 수 없습니다.',
    };
  }
  const hasVoiceRef = Boolean(voiceEntry || hasInlineRef);

  // 요청 provider 우선, 없으면 레퍼런스 유무에 따라 zonos3_clone / supertonic3_ko / 가용 엔진 자동 선택
  let effectiveProvider: TtsProvider = 'browser_fallback';
  if (body.provider && body.provider !== 'browser_fallback' && status.engines.tts[body.provider]?.available) {
    effectiveProvider = body.provider;
  } else if (hasVoiceRef && status.engines.tts.zonos3_clone.available) {
    effectiveProvider = 'zonos3_clone';
  } else if (hasVoiceRef && status.engines.tts.external_clone_api.available) {
    effectiveProvider = 'external_clone_api';
  } else if (!hasVoiceRef && status.engines.tts.supertonic3_ko.available && (!body.provider || body.provider === 'supertonic3_ko' || audio.ttsProvider === 'zonos3_clone' || audio.ttsProvider === 'supertonic3_ko')) {
    effectiveProvider = 'supertonic3_ko';
  } else if (status.tts.available) {
    effectiveProvider = status.tts.provider;
  }

  if (effectiveProvider === 'browser_fallback') {
    return {
      ok: true,
      provider: 'browser_fallback',
      engine: 'browser_fallback',
      fallback: 'browser',
      message: status.tts.message,
    };
  }

  const preserveExpressiveTags = effectiveProvider === 'supertonic3_ko';
  const cleanedRawText = stripEmotionTags(rawText);
  const prosodyMod = resolvePcEmotionSpeed(
    body.emotion,
    body.emotionIntensity,
    typeof body.rate === 'number' && body.rate > 0 ? body.rate : 1.0
  );
  const effectiveSpeed: number | undefined = body.emotion
    ? prosodyMod.effectiveRate
    : typeof body.rate === 'number' && body.rate > 0
      ? body.rate
      : undefined;

  const chunks: string[] = [];
  const chunkGapsMs: number[] = [];
  const maxSingleChunkChars = effectiveProvider === 'zonos3_clone' ? 160 : 200;
  if (body.prosodyPause !== false) {
    const prosodySegments = splitPcTextWithProsodyPauses(cleanedRawText, prosodyMod.pauseScale, {
      maxChunkChars: maxSingleChunkChars,
      splitOnEllipsis: false,
      normalizeEllipsis: true,
    });
    for (const seg of prosodySegments) {
      const subChunks = prepareKoreanTtsChunks(seg.text, {
        readNarration,
        preserveExpressiveTags,
        maxChunkChars: maxSingleChunkChars,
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
      maxChunkChars: maxSingleChunkChars,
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
      message: '지문 및 특수 태그를 제외한 발화 텍스트가 비어 있습니다.',
    };
  }

  const tmpDir = mkdtempSync(path.join(os.tmpdir(), 'rona-tts-'));
  try {
    if (effectiveProvider === 'zonos3_clone') {
      const zonosBins = detectZonosBinaries(audio, serverCfg.runtime_dir);
      const zonosModels = detectZonosModels(audio, serverCfg);
      let refWavPath = voiceEntry ? voiceStore.wavPath(voiceEntry.id) : '';
      let embPath = voiceEntry && voiceEntry.hasEmbedding ? voiceStore.embeddingPath(voiceEntry.id) : '';
      if (refWavPath && !existsSync(refWavPath)) {
        refWavPath = '';
      }
      if (embPath && !existsSync(embPath)) {
        embPath = '';
      }

      if (!refWavPath && hasInlineRef && body.referenceAudioBase64) {
        const refBuf = decodeBase64Payload(body.referenceAudioBase64);
        const conditioned = await conditionReferenceAudioToWav({
          buffer: refBuf,
          runtimeDir: serverCfg.runtime_dir,
        });
        refWavPath = path.join(tmpDir, 'inline_ref.wav');
        writeFileSync(refWavPath, conditioned.wav44k);
      }

      if (requestedVoiceId && !refWavPath && !embPath) {
        return {
          ok: false,
          statusCode: 404,
          provider: 'zonos3_clone',
          message: '선택한 음성 레퍼런스를 PC 서버에서 찾을 수 없습니다.',
        };
      }

      const chunkWavs: Buffer[] = [];
      let usedEngine: 'zonos3_server' | 'zonos3_cli' = 'zonos3_cli';

      if (zonosBins.serverPath) {
        try {
          const baseUrl = await ensureZonosServerRunning({
            serverBinaryPath: zonosBins.serverPath,
            backbonePath: zonosModels.backbonePath,
            backend: audio.zonosBackend,
            port: audio.zonosPort,
            voicesDirPath: voiceStore.dir,
          });
          usedEngine = 'zonos3_server';
          for (const chunk of chunks) {
            const wav = await synthesizeZonosChunkViaServer({
              baseUrl,
              chunk,
              voiceId: voiceEntry?.id,
              voiceRefPath: refWavPath || undefined,
              embeddingPath: embPath || undefined,
              language,
              textNormalization: audio.koreanTextNormalize !== false,
              speed: effectiveSpeed,
            });
            chunkWavs.push(compressExcessiveWavSilence(wav));
          }
        } catch (serverErr) {
          const reason = serverErr instanceof Error ? serverErr.message : String(serverErr);
          if (!zonosBins.cliPath) {
            console.warn(`[audioRuntime] ZONOS3-Mini 서버 합성 실패 (CLI 폴백 없음): ${reason}`);
            throw serverErr;
          }
          console.warn(`[audioRuntime] ZONOS3-Mini 서버 합성 실패, zonos3_cli로 폴백합니다: ${reason}`);
          chunkWavs.length = 0;
          usedEngine = 'zonos3_cli';
        }
      }

      if (chunkWavs.length === 0 && zonosBins.cliPath) {
        usedEngine = 'zonos3_cli';
        for (let i = 0; i < chunks.length; i++) {
          const wav = await synthesizeZonosChunkViaCli({
            cliBinaryPath: zonosBins.cliPath,
            backbonePath: zonosModels.backbonePath,
            backend: audio.zonosBackend,
            chunk: chunks[i],
            voiceRefPath: refWavPath || undefined,
            embeddingPath: embPath || undefined,
            language,
            textNormalization: audio.koreanTextNormalize !== false,
            tmpDir,
            chunkIndex: i,
          });
          chunkWavs.push(compressExcessiveWavSilence(wav));
        }
      }

      const rawMerged =
        chunkWavs.length === 1
          ? chunkWavs[0]
          : mergeWavBuffersWithVariableSilence(chunkWavs, chunkGapsMs, 44100);
      const merged = compressExcessiveWavSilence(rawMerged);
      return {
        ok: true,
        provider: 'zonos3_clone',
        engine: usedEngine,
        audioBase64: merged.toString('base64'),
        mimeType: 'audio/wav',
        chunksSynthesized: chunks.length,
      };
    }

    if (effectiveProvider === 'supertonic3_ko') {
      const bin = status.engines.tts.supertonic3_ko.binaryPath;
      const m = detectSupertonicModels(audio, serverCfg);
      const sid = Math.max(
        0,
        Math.min(9, Math.round(typeof body.speakerId === 'number' ? body.speakerId : audio.supertonicSpeakerId))
      );
      const steps = Math.max(
        4,
        Math.min(12, Math.round(typeof body.steps === 'number' ? body.steps : audio.supertonicSteps))
      );
      const speed =
        typeof effectiveSpeed === 'number' && Number.isFinite(effectiveSpeed) && effectiveSpeed >= 0.5 && effectiveSpeed <= 2.0
          ? effectiveSpeed
          : 1.0;

      const chunkWavs: Buffer[] = [];
      for (let i = 0; i < chunks.length; i++) {
        const outWav = path.join(tmpDir, `supertonic_${i}.wav`);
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
          `--output-filename=${outWav}`,
          '--',
          chunks[i],
        ];
        await execFileAsync(bin, args, {
          timeout: 60_000,
          windowsHide: true,
          maxBuffer: 8 * 1024 * 1024,
          env: buildBinaryEnv(bin),
        });
        if (!existsSync(outWav)) {
          throw new Error('Supertonic-3 음성 파일이 생성되지 않았습니다.');
        }
        chunkWavs.push(compressExcessiveWavSilence(readFileSync(outWav)));
      }
      const rawMerged =
        chunkWavs.length === 1
          ? chunkWavs[0]
          : mergeWavBuffersWithVariableSilence(chunkWavs, chunkGapsMs);
      const merged = compressExcessiveWavSilence(rawMerged);
      return {
        ok: true,
        provider: 'supertonic3_ko',
        engine: 'supertonic3_ko',
        audioBase64: merged.toString('base64'),
        mimeType: 'audio/wav',
        chunksSynthesized: chunks.length,
      };
    }

    if (effectiveProvider === 'external_clone_api') {
      let refB64 = body.referenceAudioBase64;
      let refPath: string | undefined;
      let promptText = body.promptText;
      if (voiceEntry) {
        refPath = voiceStore.wavPath(voiceEntry.id);
        const buf = voiceStore.readAudioBuffer(voiceEntry.id);
        if (buf && !refB64) refB64 = buf.toString('base64');
        if (!promptText) promptText = voiceEntry.promptText;
      }
      const joinedText = chunks.join(' ');
      const extOut = await synthesizeExternalCloneApi({
        url: audio.externalCloneApiUrl,
        format: audio.externalCloneApiFormat,
        text: joinedText,
        voice: body.voice || voiceEntry?.name || audio.ttsVoice,
        referenceAudioBase64: refB64,
        referenceAudioPath: refPath,
        promptText,
        language,
        rate: body.rate,
      });
      return {
        ok: true,
        provider: 'external_clone_api',
        engine: 'external_clone_api',
        audioBase64: extOut.audioBase64,
        mimeType: extOut.mimeType,
        chunksSynthesized: chunks.length,
      };
    }

    // 기존 local_tts (piper / Windows SAPI) 하위 호환
    const text = chunks.join(' ');
    const outWav = path.join(tmpDir, 'speech.wav');
    const legacyBin = status.engines.tts.local_tts.binaryPath;
    if (legacyBin) {
      const args = ['--output_file', outWav];
      const requestedModel = (body.voice || audio.ttsVoice || '').trim();
      if (requestedModel) {
        if (requestedModel.includes('\0') || requestedModel.startsWith('-')) {
          throw new Error('허용되지 않은 로컬 TTS 모델 경로입니다.');
        }
        const resolvedModel = path.resolve(requestedModel);
        const allowedRoots = [
          path.resolve(serverCfg.runtime_dir),
          path.resolve(voicesDir()),
          path.resolve(path.dirname(legacyBin)),
        ].map((r) => (IS_WIN ? r.toLowerCase() : r));
        const normModel = IS_WIN ? resolvedModel.toLowerCase() : resolvedModel;
        const isAllowedPath = allowedRoots.some((r) => normModel === r || normModel.startsWith(r + path.sep));
        const isSafeSimpleName = /^[A-Za-z0-9._-]+$/.test(requestedModel) && !requestedModel.includes('..');
        if (!isSafeSimpleName && (!isAllowedPath || !/\.(onnx|json)$/i.test(resolvedModel))) {
          throw new Error('허용된 모델 폴더 외부의 로컬 TTS 모델 경로는 사용할 수 없습니다.');
        }
        args.push('--model', isSafeSimpleName ? requestedModel : resolvedModel);
      }
      await new Promise<void>((resolve, reject) => {
        const child = execFile(
          legacyBin,
          args,
          { timeout: 30_000, windowsHide: true },
          (err) => (err ? reject(err) : resolve())
        );
        child.stdin?.end(text, 'utf8');
      });
      if (existsSync(outWav)) {
        return {
          ok: true,
          provider: 'local_tts',
          engine: 'binary',
          audioBase64: readFileSync(outWav).toString('base64'),
          mimeType: 'audio/wav',
          chunksSynthesized: chunks.length,
        };
      }
    } else if (IS_WIN) {
      const voice = (body.voice || audio.ttsVoice || '').trim();
      const rate =
        typeof body.rate === 'number' && Number.isFinite(body.rate)
          ? Math.max(-10, Math.min(10, Math.round(body.rate)))
          : 0;
      const textFile = path.join(tmpDir, 'input.txt');
      writeFileSync(textFile, text, 'utf8');
      const psScript = [
        'Add-Type -AssemblyName System.Speech;',
        '$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;',
        voice ? 'try { $s.SelectVoice($env:RONA_TTS_VOICE) } catch {};' : '',
        `$s.Rate = ${rate};`,
        '$s.SetOutputToWaveFile($env:RONA_TTS_OUT);',
        '$txt = Get-Content -LiteralPath $env:RONA_TTS_IN -Raw -Encoding UTF8;',
        '$s.Speak($txt);',
        '$s.Dispose();',
      ]
        .filter(Boolean)
        .join(' ');
      await execFileAsync('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', psScript], {
        timeout: 25_000,
        windowsHide: true,
        env: {
          ...process.env,
          RONA_TTS_IN: textFile,
          RONA_TTS_OUT: outWav,
          ...(voice ? { RONA_TTS_VOICE: voice } : {}),
        },
      });
      if (existsSync(outWav)) {
        return {
          ok: true,
          provider: 'local_tts',
          engine: 'windows_sapi',
          audioBase64: readFileSync(outWav).toString('base64'),
          mimeType: 'audio/wav',
          chunksSynthesized: chunks.length,
        };
      }
    }

    return {
      ok: true,
      provider: 'browser_fallback',
      engine: 'browser_fallback',
      fallback: 'browser',
      message: '로컬 음성 출력 파일이 생성되지 않아 브라우저 폴백을 안내합니다.',
    };
  } catch (err) {
    return {
      ok: true,
      provider: 'browser_fallback',
      engine: 'browser_fallback',
      fallback: 'browser',
      message: `로컬 TTS 실행 실패로 브라우저 폴백을 안내합니다: ${err instanceof Error ? err.message : String(err)}`,
    };
  } finally {
    rmSync(tmpDir, { recursive: true, force: true });
  }
}

// ───────────────────── 보이스 뱅크 임포트 & ElevenLabs Pull 헬퍼 ─────────────────────

export async function importVoiceIntoBank(
  serverCfg: AudioServerCfg,
  params: {
    id?: string;
    name: string;
    audioBase64: string;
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
  }
) {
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
    source: params.source ?? 'upload',
    elevenLabsVoiceId: params.elevenLabsVoiceId,
    elevenLabsHistoryItemId: params.elevenLabsHistoryItemId,
    promptText: params.promptText,
    language: params.language || 'ko',
    runtimeDir: serverCfg.runtime_dir,
    autoTranscribe: status.stt.available
      ? async (wav16k) => {
          const stt = await runLocalStt(serverCfg, {
            audioBase64: wav16k.toString('base64'),
            mimeType: 'audio/wav',
            language: params.language || 'ko',
          });
          return stt.ok && stt.text ? stt.text : null;
        }
      : undefined,
    cacheSpeakerEmbedding:
      zonosBins.cliPath && zonosModels.backbonePath && zonosModels.spkEncoderPath
        ? async (wavPath, targetEmbPath) =>
            extractZonosSpeakerEmbeddingWithCli({
              cliBinaryPath: zonosBins.cliPath,
              backboneModelPath: zonosModels.backbonePath,
              wavPath,
              targetEmbeddingPath: targetEmbPath,
              backend: 'cpu',
            })
        : undefined,
  });
}

export async function pullElevenLabsToVoiceBank(
  serverCfg: AudioServerCfg,
  params: {
    apiKey: string;
    historyItemId?: string;
    voiceId?: string;
    name?: string;
    characterId?: string;
    trimStartSec?: number;
    trimEndSec?: number;
    language?: string;
  },
  fetchFn: typeof fetch = fetch
) {
  const apiKey = (params.apiKey || '').trim();
  const historyItemId = (params.historyItemId || '').trim();
  const voiceId = (params.voiceId || '').trim();
  if (!apiKey) {
    throw new Error('ElevenLabs API 키를 입력해 주세요.');
  }
  if (!historyItemId && !voiceId) {
    throw new Error('가져올 ElevenLabs History Item ID 또는 Voice ID를 입력해 주세요.');
  }

  let audioBuffer: Buffer;
  let mimeType = 'audio/mpeg';
  let fileName = 'elevenlabs.mp3';
  let promptText = '';
  let resolvedName = (params.name || '').trim();
  let resolvedVoiceId = voiceId;

  if (historyItemId) {
    const safeId = encodeURIComponent(historyItemId);
    const metaRes = await fetchFn(`https://api.elevenlabs.io/v1/history/${safeId}`, {
      method: 'GET',
      headers: { 'xi-api-key': apiKey, Accept: 'application/json' },
      signal: AbortSignal.timeout(30_000),
    });
    if (!metaRes.ok) {
      throw new Error(`ElevenLabs 기록 조회 실패 (${metaRes.status})`);
    }
    const meta = (await metaRes.json()) as {
      text?: string;
      voice_name?: string;
      voice_id?: string;
    };
    promptText = typeof meta.text === 'string' ? meta.text.trim() : '';
    if (!resolvedName) resolvedName = (meta.voice_name || `ElevenLabs ${historyItemId.slice(0, 8)}`).trim();
    if (!resolvedVoiceId && typeof meta.voice_id === 'string') resolvedVoiceId = meta.voice_id;

    const audioRes = await fetchFn(`https://api.elevenlabs.io/v1/history/${safeId}/audio`, {
      method: 'GET',
      headers: { 'xi-api-key': apiKey },
      signal: AbortSignal.timeout(60_000),
    });
    if (!audioRes.ok) {
      throw new Error(`ElevenLabs 기록 오디오 내려받기 실패 (${audioRes.status})`);
    }
    mimeType = (audioRes.headers.get('content-type') || 'audio/mpeg').split(';')[0].trim();
    fileName = mimeType.includes('wav') ? `${historyItemId}.wav` : `${historyItemId}.mp3`;
    audioBuffer = Buffer.from(await audioRes.arrayBuffer());
  } else {
    const safeId = encodeURIComponent(voiceId);
    const voiceRes = await fetchFn(`https://api.elevenlabs.io/v1/voices/${safeId}`, {
      method: 'GET',
      headers: { 'xi-api-key': apiKey, Accept: 'application/json' },
      signal: AbortSignal.timeout(30_000),
    });
    if (!voiceRes.ok) {
      throw new Error(`ElevenLabs 보이스 조회 실패 (${voiceRes.status})`);
    }
    const meta = (await voiceRes.json()) as {
      name?: string;
      preview_url?: string;
      samples?: Array<{ sample_id?: string; file_name?: string }>;
    };
    if (!resolvedName) resolvedName = (meta.name || `ElevenLabs ${voiceId.slice(0, 8)}`).trim();

    let audioUrl = typeof meta.preview_url === 'string' ? meta.preview_url.trim() : '';
    const sampleId = meta.samples?.[0]?.sample_id;
    let needsAuthHeader = false;
    if (!audioUrl && sampleId) {
      audioUrl = `https://api.elevenlabs.io/v1/voices/${safeId}/samples/${encodeURIComponent(sampleId)}/audio`;
      needsAuthHeader = true;
    }
    if (!audioUrl) {
      throw new Error('해당 ElevenLabs 보이스에 미리듣기 또는 샘플 오디오가 없습니다.');
    }
    const audioRes = await fetchFn(audioUrl, {
      method: 'GET',
      headers: needsAuthHeader ? { 'xi-api-key': apiKey } : {},
      signal: AbortSignal.timeout(60_000),
    });
    if (!audioRes.ok) {
      throw new Error(`ElevenLabs 보이스 오디오 내려받기 실패 (${audioRes.status})`);
    }
    mimeType = (audioRes.headers.get('content-type') || 'audio/mpeg').split(';')[0].trim();
    fileName = mimeType.includes('wav') ? `${voiceId}.wav` : `${voiceId}.mp3`;
    audioBuffer = Buffer.from(await audioRes.arrayBuffer());
  }

  return importVoiceIntoBank(serverCfg, {
    name: resolvedName || 'ElevenLabs 보이스',
    audioBase64: audioBuffer.toString('base64'),
    mimeType,
    fileName,
    trimStartSec: params.trimStartSec,
    trimEndSec: params.trimEndSec,
    characterId: params.characterId,
    source: 'elevenlabs_pull',
    elevenLabsVoiceId: resolvedVoiceId || undefined,
    elevenLabsHistoryItemId: historyItemId || undefined,
    promptText,
    language: params.language || 'ko',
  });
}
