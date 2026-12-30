import { execFile, spawn, type ChildProcess } from 'node:child_process';
import { randomBytes } from 'node:crypto';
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
  inspectWavHeader,
  mergeWavBuffersWithSilence,
  mergeWavBuffersWithVariableSilence,
  parseWavBufferDetailed,
  resampleFloat32,
  STT_SAMPLE_RATE,
  TARGET_VOICE_SAMPLE_RATE,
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

export type AudioArtifactUiScope = 'main' | 'voice_create' | 'runtime';

export interface KoreanAudioArtifactSpec {
  id:
    | 'runtime-audiocpp'
    | 'runtime-sherpa-onnx'
    | 'tts-voxcpm2-q8'
    | 'tts-qwen3-1.7b-base'
    | 'tts-qwen3-1.7b-voicedesign'
    | 'tts-qwen3-1.7b-customvoice'
    | 'stt-qwen3-asr-0.6b'
    | 'stt-whisper-ko-turbo';
  name: string;
  category: 'runtime' | 'stt' | 'tts' | 'vad';
  recommended: boolean;
  hiddenInUi?: boolean;
  uiScope: AudioArtifactUiScope;
  description: string;
  sizeHint: string;
  kind: 'archive' | 'files' | 'single_file';
  targetBase: 'runtime' | 'models';
  targetSubpath: string;
  archiveUrl?: string;
  files?: AudioArtifactFileSpec[];
  requiredMarkers: string[];
}

export const QWEN3_CUSTOM_VOICE_SPEAKERS = [
  { id: 'Sohee', apiId: 'sohee', label: 'Sohee', language: 'ko', gender: '여성', summary: '한국어 여성 · 따뜻하고 자연스러운 톤' },
  { id: 'Serena', apiId: 'serena', label: 'Serena', language: 'zh', gender: '여성', summary: '부드럽고 차분한 여성 톤' },
  { id: 'Vivian', apiId: 'vivian', label: 'Vivian', language: 'zh', gender: '여성', summary: '밝고 또렷한 여성 톤' },
  { id: 'Ryan', apiId: 'ryan', label: 'Ryan', language: 'en', gender: '남성', summary: '안정적이고 명료한 남성 톤' },
  { id: 'Aiden', apiId: 'aiden', label: 'Aiden', language: 'en', gender: '남성', summary: '친근하고 경쾌한 남성 톤' },
  { id: 'Ono_Anna', apiId: 'ono_anna', label: 'Ono_Anna', language: 'ja', gender: '여성', summary: '섬세하고 맑은 여성 톤' },
  { id: 'Dylan', apiId: 'dylan', label: 'Dylan', language: 'zh', gender: '남성', summary: '담백하고 편안한 남성 톤' },
  { id: 'Eric', apiId: 'eric', label: 'Eric', language: 'zh', gender: '남성', summary: '활기차고 힘 있는 남성 톤' },
  { id: 'Uncle_Fu', apiId: 'uncle_fu', label: 'Uncle_Fu', language: 'zh', gender: '남성', summary: '중후하고 깊은 저음 남성 톤' },
] as const;

export type Qwen3CustomVoiceSpeakerId = (typeof QWEN3_CUSTOM_VOICE_SPEAKERS)[number]['id'];

export function resolveQwen3CustomVoiceSpeaker(
  raw?: string | null
): (typeof QWEN3_CUSTOM_VOICE_SPEAKERS)[number] | null {
  const clean = String(raw || '').trim().toLowerCase();
  if (!clean) return null;
  return (
    QWEN3_CUSTOM_VOICE_SPEAKERS.find(
      (s) => s.id.toLowerCase() === clean || s.apiId === clean
    ) ?? null
  );
}

export const KOREAN_AUDIO_ARTIFACTS: readonly KoreanAudioArtifactSpec[] = [
  {
    id: 'runtime-audiocpp',
    name: '음성 합성 실행 엔진 · audio.cpp',
    category: 'runtime',
    recommended: true,
    hiddenInUi: true,
    uiScope: 'runtime',
    description: 'Qwen3-TTS 보이스 클로닝과 보이스 제작 모델을 실행하는 필수 엔진입니다.',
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
    name: '음성 인식 실행 엔진 · sherpa-onnx',
    category: 'runtime',
    recommended: true,
    hiddenInUi: true,
    uiScope: 'runtime',
    description: '한국어 음성 인식 모델을 실행하는 필수 엔진입니다.',
    sizeHint: '약 60 MB',
    kind: 'archive',
    targetBase: 'runtime',
    targetSubpath: 'sherpa-onnx',
    archiveUrl:
      'https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.3/sherpa-onnx-v2.0.3-win-x64-shared-MT-Release.tar.bz2',
    requiredMarkers: [`sherpa-onnx-offline${EXE}`, `sherpa-onnx-offline-tts${EXE}`],
  },
  {
    id: 'tts-voxcpm2-q8',
    name: 'VoxCPM2 한국어 자연 음성',
    category: 'tts',
    recommended: true,
    hiddenInUi: false,
    uiScope: 'main',
    description: '48 kHz 고음질 한국어 자연 음성과 보이스 클로닝·보이스 디자인을 단일 모델로 지원합니다.',
    sizeHint: '약 3.0 GB',
    kind: 'files',
    targetBase: 'models',
    targetSubpath: path.join('audio', 'VoxCPM2'),
    files: [
      {
        url: 'https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/VoxCPM2-GGUF/voxcpm2-q8_0.gguf',
        relativeDest: 'voxcpm2-q8_0.gguf',
      },
    ],
    requiredMarkers: ['voxcpm2-q8_0.gguf'],
  },
  {
    id: 'tts-qwen3-1.7b-base',
    name: 'Qwen3-TTS 1.7B 보이스 클로닝',
    category: 'tts',
    recommended: true,
    hiddenInUi: false,
    uiScope: 'main',
    description: '짧은 목소리 샘플을 등록하면 캐릭터가 그 목소리로 한국어 대사를 자연스럽게 복제합니다.',
    sizeHint: '약 2.4 GB',
    kind: 'files',
    targetBase: 'models',
    targetSubpath: path.join('audio', 'Qwen3-TTS-1.7B-Base'),
    files: [
      {
        url: 'https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-q8_0_v2.gguf',
        relativeDest: 'qwen3-tts-12hz-1.7b-base-q8_0_v2.gguf',
      },
    ],
    requiredMarkers: ['qwen3-tts-12hz-1.7b-base-q8_0_v2.gguf'],
  },
  {
    id: 'tts-qwen3-1.7b-voicedesign',
    name: 'Qwen3-TTS 1.7B 보이스 디자인',
    category: 'tts',
    recommended: false,
    hiddenInUi: true,
    uiScope: 'voice_create',
    description: '글로 원하는 목소리 특징을 묘사해 새 캐릭터 샘플을 직접 생성합니다.',
    sizeHint: '약 2.4 GB',
    kind: 'files',
    targetBase: 'models',
    targetSubpath: path.join('audio', 'Qwen3-TTS-1.7B-VoiceDesign'),
    files: [
      {
        url: 'https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF/qwen3-tts-12hz-1.7b-voicedesign-q8_0.gguf',
        relativeDest: 'qwen3-tts-12hz-1.7b-voicedesign-q8_0.gguf',
      },
    ],
    requiredMarkers: ['qwen3-tts-12hz-1.7b-voicedesign-q8_0.gguf'],
  },
  {
    id: 'tts-qwen3-1.7b-customvoice',
    name: 'Qwen3-TTS 1.7B 커스텀 보이스',
    category: 'tts',
    recommended: false,
    hiddenInUi: true,
    uiScope: 'voice_create',
    description: '참조 녹음 없이 기본 화자 9종과 감정 지시로 바로 대사를 합성합니다.',
    sizeHint: '약 2.4 GB',
    kind: 'files',
    targetBase: 'models',
    targetSubpath: path.join('audio', 'Qwen3-TTS-1.7B-CustomVoice'),
    files: [
      {
        url: 'https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF/qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf',
        relativeDest: 'qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf',
      },
    ],
    requiredMarkers: ['qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf'],
  },
  {
    id: 'stt-qwen3-asr-0.6b',
    name: 'Qwen3-ASR 0.6B 한국어 음성 인식',
    category: 'stt',
    recommended: true,
    hiddenInUi: false,
    uiScope: 'main',
    description: 'PC에서 높은 정확도로 한국어 음성을 텍스트로 변환합니다.',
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
    id: 'stt-whisper-ko-turbo',
    name: 'Whisper Large v3 Turbo',
    category: 'stt',
    recommended: false,
    hiddenInUi: false,
    uiScope: 'main',
    description: '외국어가 섞이거나 주변 소음이 있는 음성을 안정적으로 인식합니다.',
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
  hiddenInUi: boolean;
  uiScope: AudioArtifactUiScope;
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
      | 'voxcpm2_server'
      | 'voxcpm2_cli'
      | 'qwen3_tts_server'
      | 'qwen3_tts_cli'
      | 'qwen3_customvoice_server'
      | 'qwen3_customvoice_cli'
      | 'qwen3_voicedesign_server'
      | 'qwen3_voicedesign_cli'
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
  activeAudioCppModelId?: string | null;
  voxcpm2?: {
    runtimeInstalled: boolean;
    installed: boolean;
    modelPath: string;
    active: boolean;
    fastCache?: boolean;
    promptCacheSlots?: number;
    memSaver?: boolean;
  };
  qwen3Tts?: {
    runtimeInstalled: boolean;
    baseInstalled: boolean;
    voiceDesignInstalled: boolean;
    customVoiceInstalled: boolean;
    activeModelId: string | null;
  };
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
  voiceRefPath?: string;
  referenceAudioBase64?: string;
  promptText?: string;
  referenceTextVerified?: boolean;
  provider?: TtsProvider;
  rate?: number;
  speed?: number;
  pitch?: number;
  speakerId?: number;
  steps?: number;
  readNarration?: boolean;
  language?: string;
  emotion?: string;
  emotionIntensity?: number;
  prosodyPause?: boolean;
  customSpeaker?: string;
  customInstruction?: string;
}

export interface VoiceDesignRequestBody {
  description?: string;
  text?: string;
  speed?: number;
  pitch?: number;
  language?: string;
  provider?: TtsProvider;
}

export interface VoiceDesignResponse {
  ok: boolean;
  statusCode?: number;
  audioBase64?: string;
  mimeType?: string;
  durationSec?: number;
  sampleRate?: number;
  engine?: 'voxcpm2_server' | 'voxcpm2_cli' | 'qwen3_voicedesign_server' | 'qwen3_voicedesign_cli';
  error?: string;
  message?: string;
}

export interface CustomVoiceRequestBody {
  speaker?: string;
  customSpeaker?: string;
  instruction?: string;
  customInstruction?: string;
  text?: string;
  speed?: number;
  rate?: number;
  pitch?: number;
  language?: string;
  readNarration?: boolean;
}

export interface CustomVoiceResponse {
  ok: boolean;
  statusCode?: number;
  provider?: TtsProvider;
  engine?: 'qwen3_customvoice_server' | 'qwen3_customvoice_cli';
  speaker?: string;
  audioBase64?: string;
  mimeType?: string;
  durationSec?: number;
  sampleRate?: number;
  chunksSynthesized?: number;
  error?: string;
  message?: string;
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
  hiddenInUi: boolean;
  uiScope: AudioArtifactUiScope;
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

function detectVoxCpm2Model(serverCfg: AudioServerCfg): { dir: string; modelPath: string } {
  const folderNames = ['VoxCPM2', 'VoxCPM2-GGUF'];
  const preferredFile = 'voxcpm2-q8_0.gguf';
  const fallbackRe = /^voxcpm2.*\.gguf$/i;
  const audioRoots = resolveAudioModelsRoots(serverCfg);
  const dirs: string[] = [];
  for (const r of audioRoots) {
    for (const folder of folderNames) {
      dirs.push(path.join(r, folder));
    }
    dirs.push(r);
  }
  const uniqueDirs = [...new Set(dirs.map((d) => path.resolve(d)))];
  for (const dir of uniqueDirs) {
    if (!existsSync(dir)) continue;
    const exact = findFileRecursive(dir, preferredFile, 2);
    if (exact) {
      return { dir: path.dirname(exact), modelPath: exact };
    }
    const matched = findMatchingFileRecursive(dir, (n) => fallbackRe.test(n), 2);
    if (matched) {
      return { dir: path.dirname(matched), modelPath: matched };
    }
  }
  return { dir: '', modelPath: '' };
}

function detectQwen3TtsModel(
  serverCfg: AudioServerCfg,
  variant: 'base' | 'voicedesign' | 'customvoice'
): { dir: string; modelPath: string } {
  const folderNames =
    variant === 'base'
      ? ['Qwen3-TTS-1.7B-Base', 'Qwen3-TTS-12Hz-1.7B-Base-GGUF']
      : variant === 'voicedesign'
        ? ['Qwen3-TTS-1.7B-VoiceDesign', 'Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF']
        : ['Qwen3-TTS-1.7B-CustomVoice', 'Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF'];
  const preferredFile =
    variant === 'base'
      ? 'qwen3-tts-12hz-1.7b-base-q8_0_v2.gguf'
      : variant === 'voicedesign'
        ? 'qwen3-tts-12hz-1.7b-voicedesign-q8_0.gguf'
        : 'qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf';
  const fallbackRe =
    variant === 'base'
      ? /^qwen3-tts.*base.*\.gguf$/i
      : variant === 'voicedesign'
        ? /^qwen3-tts.*voicedesign.*\.gguf$/i
        : /^qwen3-tts.*customvoice.*\.gguf$/i;

  const audioRoots = resolveAudioModelsRoots(serverCfg);
  const dirs: string[] = [];
  for (const r of audioRoots) {
    for (const folder of folderNames) {
      dirs.push(path.join(r, folder));
    }
    dirs.push(r);
  }
  const uniqueDirs = [...new Set(dirs.map((d) => path.resolve(d)))];
  for (const dir of uniqueDirs) {
    if (!existsSync(dir)) continue;
    const exact = findFileRecursive(dir, preferredFile, 2);
    if (exact) {
      return { dir: path.dirname(exact), modelPath: exact };
    }
    const matched = findMatchingFileRecursive(dir, (n) => fallbackRe.test(n), 2);
    if (matched) {
      return { dir: path.dirname(matched), modelPath: matched };
    }
  }
  return { dir: '', modelPath: '' };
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

// ───────────────────── 상주형 audio.cpp 서버 매니저 (Qwen3-TTS / ZONOS3 단일 점유) ─────────────────────

export type AudioCppManagedModelId =
  | 'voxcpm2'
  | 'qwen3_tts_base'
  | 'qwen3_tts_voicedesign'
  | 'qwen3_tts_customvoice'
  | 'zonos3';

const AUDIO_CPP_LOG_RING_LIMIT = 60;

function createBoundedLineRingBuffer(maxLines = AUDIO_CPP_LOG_RING_LIMIT) {
  const lines: string[] = [];
  let partial = '';
  const pushChunk = (chunk: Buffer | string) => {
    const text = partial + (typeof chunk === 'string' ? chunk : chunk.toString('utf8'));
    const parts = text.split(/\r?\n/);
    partial = parts.pop() ?? '';
    for (const raw of parts) {
      const line = raw.trim();
      if (!line) continue;
      lines.push(line.slice(0, 400));
      if (lines.length > maxLines) lines.shift();
    }
  };
  const getTail = (limit = 10): string => {
    const all = partial.trim() ? [...lines, partial.trim().slice(0, 400)] : [...lines];
    return all.slice(-limit).join(' | ');
  };
  return { pushChunk, getTail, lines };
}

interface ManagedAudioCppServer {
  child: ChildProcess;
  port: number;
  backend: ZonosBackend;
  family: 'voxcpm2' | 'qwen3_tts' | 'zonos3';
  modelId: AudioCppManagedModelId;
  task: 'clon' | 'vdes' | 'tts';
  modelPath: string;
  voicesDir: string;
  configPath: string;
  sessionSignature?: string;
  getRecentStderr: () => string;
  getRecentStdout: () => string;
}

export interface AudioCppServerParams {
  serverBinaryPath: string;
  family: 'voxcpm2' | 'qwen3_tts' | 'zonos3';
  modelId: AudioCppManagedModelId;
  task: 'clon' | 'vdes' | 'tts';
  modelPath: string;
  backend: ZonosBackend;
  port: number;
  voicesDirPath: string;
  voxcpm2FastCache?: boolean;
  vramFreeMb?: number;
  vramTotalMb?: number;
  spawnImpl?: typeof spawn;
  signal?: AbortSignal;
  waitTimeoutMs?: number;
}

let activeAudioCppServer: ManagedAudioCppServer | null = null;
let audioCppStartPromise: Promise<string> | null = null;
let audioCppOpQueue: Promise<void> = Promise.resolve();
let activeAudioCppLeases = 0;
const audioCppLeaseDrainWaiters: Array<() => void> = [];
let lastAudioCppStderrTail = '';
let zonosIdleTimer: NodeJS.Timeout | null = null;
let zonosLastUsedAt = 0;

function runSerializedAudioCppOp<T>(fn: () => Promise<T>): Promise<T> {
  const prev = audioCppOpQueue;
  let releaseQueue!: () => void;
  audioCppOpQueue = new Promise<void>((resolve) => {
    releaseQueue = resolve;
  });
  return prev.then(fn).finally(() => {
    releaseQueue();
  });
}

function notifyAudioCppLeaseDrainWaiters(): void {
  if (activeAudioCppLeases > 0 || audioCppLeaseDrainWaiters.length === 0) return;
  const waiters = audioCppLeaseDrainWaiters.splice(0, audioCppLeaseDrainWaiters.length);
  for (const resolve of waiters) {
    resolve();
  }
}

function waitForAudioCppLeasesToDrain(signal?: AbortSignal, timeoutMs?: number): Promise<void> {
  if (activeAudioCppLeases <= 0) return Promise.resolve();
  if (signal?.aborted) {
    const abortErr = new Error('요청이 취소되었습니다.');
    abortErr.name = 'AbortError';
    return Promise.reject(abortErr);
  }
  return new Promise<void>((resolve, reject) => {
    let settled = false;
    let timer: NodeJS.Timeout | null = null;

    const cleanup = () => {
      if (timer) {
        clearTimeout(timer);
        timer = null;
      }
      signal?.removeEventListener('abort', onAbort);
      const idx = audioCppLeaseDrainWaiters.indexOf(onDrained);
      if (idx >= 0) audioCppLeaseDrainWaiters.splice(idx, 1);
    };

    const onDrained = () => {
      if (settled) return;
      settled = true;
      cleanup();
      resolve();
    };

    const onAbort = () => {
      if (settled) return;
      settled = true;
      cleanup();
      const abortErr = new Error('요청이 취소되었습니다.');
      abortErr.name = 'AbortError';
      reject(abortErr);
    };

    audioCppLeaseDrainWaiters.push(onDrained);
    if (signal) {
      signal.addEventListener('abort', onAbort, { once: true });
    }
    if (typeof timeoutMs === 'number' && Number.isFinite(timeoutMs) && timeoutMs > 0) {
      timer = setTimeout(() => {
        if (settled) return;
        settled = true;
        cleanup();
        reject(new Error('진행 중인 음성 합성 작업 완료 대기 시간이 초과되었습니다.'));
      }, Math.max(100, Math.floor(timeoutMs)));
    }
  });
}

export function getActiveAudioCppLeaseCount(): number {
  return activeAudioCppLeases;
}

export function getLastAudioCppStderrTail(): string {
  return activeAudioCppServer?.getRecentStderr() || lastAudioCppStderrTail;
}

/** 유휴 상태의 audio.cpp 음성 엔진이 RAM/VRAM을 장시간 점유하지 않도록 자동 해제합니다 (기본 3분). */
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
    if (activeAudioCppLeases > 0) {
      touchZonosActivity(idleUnloadMs);
      return;
    }
    if (Date.now() - zonosLastUsedAt >= idleUnloadMs - 500) {
      void stopAudioCppServer();
    }
  }, idleUnloadMs);
  zonosIdleTimer.unref?.();
}

export function isZonosServerRunning(): boolean {
  return Boolean(
    activeAudioCppServer && activeAudioCppServer.child.exitCode === null && !activeAudioCppServer.child.killed
  );
}

export function getActiveAudioCppModelId(): AudioCppManagedModelId | null {
  if (!isZonosServerRunning() || !activeAudioCppServer) return null;
  return activeAudioCppServer.modelId;
}

export function getActiveZonosServerBackend(): ZonosBackend | null {
  if (!isZonosServerRunning() || !activeAudioCppServer) return null;
  return activeAudioCppServer.backend;
}

export async function stopAudioCppServer(opts?: { keepStartLock?: boolean }): Promise<void> {
  clearZonosIdleTimer();
  const cur = activeAudioCppServer;
  activeAudioCppServer = null;
  if (!opts?.keepStartLock) {
    audioCppStartPromise = null;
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

export async function stopZonosServer(opts?: { keepStartLock?: boolean }): Promise<void> {
  return stopAudioCppServer(opts);
}

process.once('exit', () => {
  if (activeAudioCppServer && activeAudioCppServer.child.exitCode === null && !activeAudioCppServer.child.killed) {
    try {
      activeAudioCppServer.child.kill();
    } catch {
      /* 무시 */
    }
  }
});

async function waitForZonosHealth(
  baseUrl: string,
  child: ChildProcess,
  timeoutMs = 25_000,
  signal?: AbortSignal
): Promise<boolean> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (signal?.aborted) return false;
    if (child.exitCode !== null || child.killed) return false;
    try {
      const probe = buildBoundedAbortSignal(1500, signal);
      try {
        const res = await fetch(`${baseUrl}/health`, { signal: probe.signal });
        if (res.ok) return true;
      } finally {
        probe.cleanup();
      }
    } catch {
      /* 준비 대기 */
    }
    if (signal?.aborted || child.exitCode !== null || child.killed) return false;
    await new Promise<void>((resolve) => {
      const timer = setTimeout(() => {
        signal?.removeEventListener('abort', onAbort);
        resolve();
      }, 350);
      const onAbort = () => {
        clearTimeout(timer);
        resolve();
      };
      signal?.addEventListener('abort', onAbort, { once: true });
    });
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

export const VOXCPM2_FAST_CACHE_PROMPT_SLOTS = 4;
export const VOXCPM2_MEM_SAVER_OFF_MIN_FREE_VRAM_MB = 6144;
export const VOXCPM2_MEM_SAVER_OFF_MIN_TOTAL_VRAM_MB = 10240;

export function resolveVoxCpm2SessionOptions(params?: {
  fastCache?: boolean;
  backend?: ZonosBackend;
  vramFreeMb?: number;
  vramTotalMb?: number;
}): { memSaver: boolean; promptCacheSlots: number } {
  if (params?.fastCache !== true) {
    return { memSaver: true, promptCacheSlots: 0 };
  }
  const freeMb =
    typeof params.vramFreeMb === 'number' && Number.isFinite(params.vramFreeMb) ? params.vramFreeMb : 0;
  const totalMb =
    typeof params.vramTotalMb === 'number' && Number.isFinite(params.vramTotalMb) ? params.vramTotalMb : 0;
  const hasRoomyVram =
    params.backend === 'cpu'
      ? false
      : freeMb > 0
        ? freeMb >= VOXCPM2_MEM_SAVER_OFF_MIN_FREE_VRAM_MB
        : totalMb >= VOXCPM2_MEM_SAVER_OFF_MIN_TOTAL_VRAM_MB;
  return {
    memSaver: !hasRoomyVram,
    promptCacheSlots: VOXCPM2_FAST_CACHE_PROMPT_SLOTS,
  };
}

export function buildVoxCpm2ServerConfigPayload(params: {
  modelPath: string;
  backend: ZonosBackend;
  task?: 'clon' | 'vdes' | 'tts';
  fastCache?: boolean;
  vramFreeMb?: number;
  vramTotalMb?: number;
}) {
  const session = resolveVoxCpm2SessionOptions({
    fastCache: params.fastCache,
    backend: params.backend,
    vramFreeMb: params.vramFreeMb,
    vramTotalMb: params.vramTotalMb,
  });
  return {
    models: [
      {
        id: 'voxcpm2',
        family: 'voxcpm2',
        path: params.modelPath,
        task: params.task ?? 'clon',
        mode: 'offline',
        backend: params.backend,
        session_options: {
          'voxcpm2.mem_saver': session.memSaver,
          'voxcpm2.prompt_cache_slots': session.promptCacheSlots,
        },
      },
    ],
  };
}

export function buildVoxCpm2ServerArgs(params: {
  modelPath: string;
  backend: ZonosBackend;
  port: number;
  voicesDirPath: string;
  configPath: string;
  task?: 'clon' | 'vdes' | 'tts';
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
    params.modelPath,
    '--family',
    'voxcpm2',
    '--task',
    params.task ?? 'clon',
    '--mode',
    'offline',
    '--config',
    params.configPath,
  ];
}

export function buildQwen3TtsServerConfigPayload(params: {
  modelId: 'qwen3_tts_base' | 'qwen3_tts_voicedesign' | 'qwen3_tts_customvoice';
  modelPath: string;
  task: 'clon' | 'vdes' | 'tts';
  backend: ZonosBackend;
}) {
  return {
    models: [
      {
        id: params.modelId,
        family: 'qwen3_tts',
        path: params.modelPath,
        task: params.task,
        mode: 'offline',
        backend: params.backend,
        session_options: {
          // 요청 간 음성 프롬프트/토커 상태 잔류를 차단해 이전 문장 오염과 억양 드리프트를 방지
          'qwen3_tts.voice_prompt_cache_slots': 0,
          'qwen3_tts.mem_saver': true,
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

export function buildQwen3TtsServerArgs(params: {
  modelPath: string;
  task: 'clon' | 'vdes' | 'tts';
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
    params.modelPath,
    '--family',
    'qwen3_tts',
    '--task',
    params.task,
    '--mode',
    'offline',
    '--config',
    params.configPath,
  ];
}

async function ensureAudioCppServerInternal(
  params: AudioCppServerParams,
  acquireLease: boolean
): Promise<string> {
  if (params.signal?.aborted) {
    const abortErr = new Error('요청이 취소되었습니다.');
    abortErr.name = 'AbortError';
    throw abortErr;
  }

  const voxSessionOpts =
    params.family === 'voxcpm2'
      ? resolveVoxCpm2SessionOptions({
          fastCache: params.voxcpm2FastCache,
          backend: params.backend,
          vramFreeMb: params.vramFreeMb,
          vramTotalMb: params.vramTotalMb,
        })
      : null;
  const sessionSignature = voxSessionOpts
    ? `voxcpm2:${voxSessionOpts.memSaver ? 1 : 0}:${voxSessionOpts.promptCacheSlots}`
    : '';

  const baseUrl = `http://127.0.0.1:${params.port}`;
  if (
    activeAudioCppServer &&
    activeAudioCppServer.child.exitCode === null &&
    !activeAudioCppServer.child.killed &&
    activeAudioCppServer.port === params.port &&
    activeAudioCppServer.backend === params.backend &&
    activeAudioCppServer.family === params.family &&
    activeAudioCppServer.modelId === params.modelId &&
    activeAudioCppServer.task === params.task &&
    activeAudioCppServer.modelPath === params.modelPath &&
    (activeAudioCppServer.sessionSignature || '') === sessionSignature
  ) {
    try {
      const probe = buildBoundedAbortSignal(1200, params.signal);
      try {
        const res = await fetch(`${baseUrl}/health`, { signal: probe.signal });
        if (res.ok) {
          if (acquireLease) {
            activeAudioCppLeases += 1;
          }
          touchZonosActivity();
          return baseUrl;
        }
      } finally {
        probe.cleanup();
      }
    } catch {
      if (params.signal?.aborted) {
        const abortErr = new Error('요청이 취소되었습니다.');
        abortErr.name = 'AbortError';
        throw abortErr;
      }
      /* 재기동 */
    }
  }

  // 진행 중인 합성 요청이 끝날 때까지 대기해 모델 전환 TOCTOU 경합과 중도 강제 종료를 방지합니다.
  await waitForAudioCppLeasesToDrain(params.signal, params.waitTimeoutMs);
  if (params.signal?.aborted) {
    const abortErr = new Error('요청이 취소되었습니다.');
    abortErr.name = 'AbortError';
    throw abortErr;
  }

  const startPromise = (async () => {
    // 다른 audio.cpp 모델로 전환 시 VRAM이 겹치지 않도록 이전 상주 프로세스를 완전히 정리합니다.
    await stopZonosServer({ keepStartLock: true });
    mkdirSync(params.voicesDirPath, { recursive: true });
    const cfgUnique = `${process.pid}-${Date.now()}-${randomBytes(4).toString('hex')}`;
    const cfgPath = path.join(
      os.tmpdir(),
      `rona-audiocpp-${params.modelId}-${params.port}-${cfgUnique}.json`
    );
    const serverConfigPayload =
      params.family === 'zonos3'
        ? buildZonosServerConfigPayload({
            backbonePath: params.modelPath,
            backend: params.backend,
          })
        : params.family === 'voxcpm2'
          ? buildVoxCpm2ServerConfigPayload({
              modelPath: params.modelPath,
              backend: params.backend,
              task: params.task,
              fastCache: params.voxcpm2FastCache,
              vramFreeMb: params.vramFreeMb,
              vramTotalMb: params.vramTotalMb,
            })
          : buildQwen3TtsServerConfigPayload({
              modelId: params.modelId as 'qwen3_tts_base' | 'qwen3_tts_voicedesign' | 'qwen3_tts_customvoice',
              modelPath: params.modelPath,
              task: params.task,
              backend: params.backend,
            });
    writeFileSync(cfgPath, JSON.stringify(serverConfigPayload, null, 2), 'utf8');

    const args =
      params.family === 'zonos3'
        ? buildZonosServerArgs({
            backbonePath: params.modelPath,
            backend: params.backend,
            port: params.port,
            voicesDirPath: params.voicesDirPath,
            configPath: cfgPath,
          })
        : params.family === 'voxcpm2'
          ? buildVoxCpm2ServerArgs({
              modelPath: params.modelPath,
              backend: params.backend,
              port: params.port,
              voicesDirPath: params.voicesDirPath,
              configPath: cfgPath,
              task: params.task,
            })
          : buildQwen3TtsServerArgs({
              modelPath: params.modelPath,
              task: params.task,
              backend: params.backend,
              port: params.port,
              voicesDirPath: params.voicesDirPath,
              configPath: cfgPath,
            });

    const child = (params.spawnImpl ?? spawn)(params.serverBinaryPath, args, {
      cwd: path.dirname(params.serverBinaryPath),
      env: buildBinaryEnv(params.serverBinaryPath),
      windowsHide: true,
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    const stderrRing = createBoundedLineRingBuffer(AUDIO_CPP_LOG_RING_LIMIT);
    const stdoutRing = createBoundedLineRingBuffer(AUDIO_CPP_LOG_RING_LIMIT);
    child.stderr?.on('data', (chunk: Buffer | string) => {
      stderrRing.pushChunk(chunk);
    });
    child.stdout?.on('data', (chunk: Buffer | string) => {
      stdoutRing.pushChunk(chunk);
    });

    const spawnErrBox: { error: Error | null } = { error: null };
    const exitInfoBox: { code: number | null; signal: NodeJS.Signals | null; exited: boolean } = {
      code: null,
      signal: null,
      exited: false,
    };
    child.on('error', (err) => {
      spawnErrBox.error = err;
      if (activeAudioCppServer?.child === child) {
        activeAudioCppServer = null;
      }
    });

    activeAudioCppServer = {
      child,
      port: params.port,
      backend: params.backend,
      family: params.family,
      modelId: params.modelId,
      task: params.task,
      modelPath: params.modelPath,
      voicesDir: params.voicesDirPath,
      configPath: cfgPath,
      sessionSignature,
      getRecentStderr: () => stderrRing.getTail(12),
      getRecentStdout: () => stdoutRing.getTail(8),
    };

    child.once('exit', (code, sig) => {
      exitInfoBox.code = code;
      exitInfoBox.signal = sig;
      exitInfoBox.exited = true;
      const tail = stderrRing.getTail(12) || stdoutRing.getTail(8);
      if (tail) {
        lastAudioCppStderrTail = tail;
      }
      if (activeAudioCppServer?.child === child) {
        activeAudioCppServer = null;
      }
      rmSync(cfgPath, { force: true });
    });

    const healthTimeout =
      typeof params.waitTimeoutMs === 'number' && Number.isFinite(params.waitTimeoutMs) && params.waitTimeoutMs > 0
        ? Math.min(25_000, Math.max(1500, Math.floor(params.waitTimeoutMs)))
        : 25_000;
    const healthy = spawnErrBox.error
      ? false
      : await waitForZonosHealth(baseUrl, child, healthTimeout, params.signal);
    if (!healthy) {
      await stopAudioCppServer({ keepStartLock: true });
      if (params.signal?.aborted) {
        const abortErr = new Error('요청이 취소되었습니다.');
        abortErr.name = 'AbortError';
        throw abortErr;
      }
      const engineLabel =
        params.family === 'zonos3'
          ? 'ZONOS3-Mini'
          : params.family === 'voxcpm2'
            ? 'VoxCPM2'
            : 'Qwen3-TTS';
      const stderrTail = stderrRing.getTail(12) || stdoutRing.getTail(8);
      if (spawnErrBox.error) {
        throw new Error(`${engineLabel} 음성 서버를 실행하지 못했습니다: ${spawnErrBox.error.message}`);
      }
      if (exitInfoBox.exited) {
        const exitDesc = exitInfoBox.code !== null ? String(exitInfoBox.code) : String(exitInfoBox.signal ?? '알 수 없음');
        throw new Error(
          `${engineLabel} 음성 서버가 준비 도중 종료되었습니다. 종료 코드 ${exitDesc}${stderrTail ? ` — ${stderrTail}` : ''}`
        );
      }
      throw new Error(
        `${engineLabel} 음성 서버가 준비 시간 내에 응답하지 않았습니다.${stderrTail ? ` 최근 로그: ${stderrTail}` : ''}`
      );
    }

    if (acquireLease) {
      activeAudioCppLeases += 1;
    }
    touchZonosActivity();
    return baseUrl;
  })().finally(() => {
    if (audioCppStartPromise === startPromise) {
      audioCppStartPromise = null;
    }
  });

  audioCppStartPromise = startPromise;
  return startPromise;
}

export async function acquireAudioCppServerLease(
  params: AudioCppServerParams
): Promise<{ baseUrl: string; release: () => void }> {
  const baseUrl = await runSerializedAudioCppOp(() => ensureAudioCppServerInternal(params, true));
  let released = false;
  const release = () => {
    if (released) return;
    released = true;
    activeAudioCppLeases = Math.max(0, activeAudioCppLeases - 1);
    touchZonosActivity();
    notifyAudioCppLeaseDrainWaiters();
  };
  return { baseUrl, release };
}

let qwen3RequestIsolationQueue: Promise<void> = Promise.resolve();

function runIsolatedQwen3Request<T>(fn: () => Promise<T>): Promise<T> {
  const prev = qwen3RequestIsolationQueue;
  let release!: () => void;
  qwen3RequestIsolationQueue = new Promise<void>((resolve) => {
    release = resolve;
  });
  return prev.then(fn, fn).finally(() => release());
}

export async function withAudioCppServerLease<T>(
  params: AudioCppServerParams,
  fn: (baseUrl: string) => Promise<T>
): Promise<T> {
  const execLease = async (): Promise<T> => {
    const lease = await acquireAudioCppServerLease(params);
    let failedNonAbort = false;
    try {
      return await fn(lease.baseUrl);
    } catch (err) {
      if ((params.family === 'qwen3_tts' || params.family === 'voxcpm2') && !isAbortError(err, params.signal)) {
        failedNonAbort = true;
      }
      throw err;
    } finally {
      lease.release();
      if (failedNonAbort) {
        // 합성 실패나 비정상 출력 감지 시 상주 프로세스를 즉시 종료해 다음 요청에서 깨끗한 세션으로 재시작
        await stopAudioCppServer().catch(() => undefined);
      }
    }
  };
  if (params.family === 'qwen3_tts' || params.family === 'voxcpm2') {
    return runIsolatedQwen3Request(execLease);
  }
  return execLease();
}

export async function ensureAudioCppServerRunning(params: AudioCppServerParams): Promise<string> {
  return runSerializedAudioCppOp(() => ensureAudioCppServerInternal(params, false));
}

export async function ensureZonosServerRunning(params: {
  serverBinaryPath: string;
  backbonePath: string;
  backend: ZonosBackend;
  port: number;
  voicesDirPath: string;
  spawnImpl?: typeof spawn;
  signal?: AbortSignal;
  waitTimeoutMs?: number;
}): Promise<string> {
  return ensureAudioCppServerRunning({
    serverBinaryPath: params.serverBinaryPath,
    family: 'zonos3',
    modelId: 'zonos3',
    task: 'clon',
    modelPath: params.backbonePath,
    backend: params.backend,
    port: params.port,
    voicesDirPath: params.voicesDirPath,
    spawnImpl: params.spawnImpl,
    signal: params.signal,
    waitTimeoutMs: params.waitTimeoutMs,
  });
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
  } else if (spec.id === 'tts-voxcpm2-q8') {
    const v = detectVoxCpm2Model(serverCfg);
    if (v.modelPath) {
      return { installed: true, path: v.dir || path.dirname(v.modelPath) };
    }
  } else if (spec.id === 'tts-qwen3-1.7b-base') {
    const q = detectQwen3TtsModel(serverCfg, 'base');
    if (q.modelPath) {
      return { installed: true, path: q.dir || path.dirname(q.modelPath) };
    }
  } else if (spec.id === 'tts-qwen3-1.7b-voicedesign') {
    const q = detectQwen3TtsModel(serverCfg, 'voicedesign');
    if (q.modelPath) {
      return { installed: true, path: q.dir || path.dirname(q.modelPath) };
    }
  } else if (spec.id === 'tts-qwen3-1.7b-customvoice') {
    const q = detectQwen3TtsModel(serverCfg, 'customvoice');
    if (q.modelPath) {
      return { installed: true, path: q.dir || path.dirname(q.modelPath) };
    }
  } else if (spec.id === 'stt-qwen3-asr-0.6b') {
    const qm = detectQwen3AsrModels(audio, serverCfg);
    if (qm.dir) {
      return { installed: true, path: qm.dir };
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
        hiddenInUi: Boolean(spec.hiddenInUi),
        uiScope: spec.uiScope,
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
 * Computes PC-optimal AudioConfig immediately after voice/ASR artifacts finish installing.
 */
export function buildOptimalPcAudioConfigForInstalledArtifacts(
  currentAudio: AudioConfig,
  completedIds: readonly string[],
  _serverCfg: AudioServerCfg
): AudioConfig {
  const next: AudioConfig = {
    ...currentAudio,
    koreanTextNormalize: true,
  };
  const idSet = new Set(completedIds);

  if (idSet.has('tts-voxcpm2-q8')) {
    next.ttsProvider = 'voxcpm2_tts';
    next.zonosBackend = currentAudio.zonosBackend || 'cpu';
  } else if (
    idSet.has('tts-qwen3-1.7b-base') ||
    idSet.has('tts-qwen3-1.7b-voicedesign') ||
    idSet.has('tts-qwen3-1.7b-customvoice') ||
    idSet.has('tts-zonos3-mini') ||
    idSet.has('tts-supertonic3-ko')
  ) {
    next.ttsProvider = 'qwen3_tts_clone';
    next.zonosBackend = currentAudio.zonosBackend || 'cpu';
  }

  if (idSet.has('stt-qwen3-asr-0.6b')) {
    next.sttProvider = 'qwen3_asr_local';
  } else if (idSet.has('stt-whisper-ko-turbo')) {
    next.sttProvider = 'whisper_local';
  }

  return next;
}

const QWEN3_TTS_ARTIFACT_IDS = new Set<KoreanAudioArtifactSpec['id']>([
  'tts-voxcpm2-q8',
  'tts-qwen3-1.7b-base',
  'tts-qwen3-1.7b-voicedesign',
  'tts-qwen3-1.7b-customvoice',
]);

/**
 * Qwen3-TTS 3종 또는 Qwen3-ASR 설치 요청 시 필수 실행 엔진이 미설치 상태라면
 * 백그라운드 설치 큐 맨 앞에 자동으로 추가합니다.
 */
export function resolveInstallQueueWithDependencies(
  serverCfg: AudioServerCfg,
  artifactIds: readonly string[]
): KoreanAudioArtifactSpec[] {
  const uniqueIds = [...new Set(artifactIds.map((s) => s.trim()).filter(Boolean))];
  const resolvedSpecs: KoreanAudioArtifactSpec[] = [];
  const added = new Set<string>();

  const pushSpecById = (id: KoreanAudioArtifactSpec['id']) => {
    if (added.has(id)) return;
    const spec = KOREAN_AUDIO_ARTIFACTS.find((a) => a.id === id);
    if (!spec) return;
    added.add(spec.id);
    resolvedSpecs.push(spec);
  };

  for (const rawId of uniqueIds) {
    const spec = KOREAN_AUDIO_ARTIFACTS.find((a) => a.id === rawId);
    if (!spec) continue;
    if (QWEN3_TTS_ARTIFACT_IDS.has(spec.id)) {
      const audioCppSpec = KOREAN_AUDIO_ARTIFACTS.find((a) => a.id === 'runtime-audiocpp');
      if (audioCppSpec && !isArtifactInstalled(serverCfg, audioCppSpec)) {
        pushSpecById('runtime-audiocpp');
      }
    } else if (spec.id === 'stt-qwen3-asr-0.6b') {
      const sherpaSpec = KOREAN_AUDIO_ARTIFACTS.find((a) => a.id === 'runtime-sherpa-onnx');
      if (sherpaSpec && !isArtifactInstalled(serverCfg, sherpaSpec)) {
        pushSpecById('runtime-sherpa-onnx');
      }
    }
    pushSpecById(spec.id);
  }
  return resolvedSpecs;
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
      error: '이미 음성 모델 또는 실행 엔진을 설치하고 있습니다.',
    };
  }
  const specs = resolveInstallQueueWithDependencies(serverCfg, artifactIds);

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
  'tts-voxcpm2-q8': 'tts-voxcpm2-q8',
  'voxcpm2-q8': 'tts-voxcpm2-q8',
  'voxcpm2': 'tts-voxcpm2-q8',
  'tts-qwen3-1.7b-base': 'tts-qwen3-1.7b-base',
  'qwen3-tts-1.7b-base': 'tts-qwen3-1.7b-base',
  'qwen3-tts-base': 'tts-qwen3-1.7b-base',
  'tts-qwen3-1.7b-voicedesign': 'tts-qwen3-1.7b-voicedesign',
  'qwen3-tts-1.7b-voicedesign': 'tts-qwen3-1.7b-voicedesign',
  'qwen3-tts-voicedesign': 'tts-qwen3-1.7b-voicedesign',
  'tts-qwen3-1.7b-customvoice': 'tts-qwen3-1.7b-customvoice',
  'qwen3-tts-1.7b-customvoice': 'tts-qwen3-1.7b-customvoice',
  'qwen3-tts-customvoice': 'tts-qwen3-1.7b-customvoice',
  'stt-qwen3-asr-0.6b': 'stt-qwen3-asr-0.6b',
  'qwen3-asr-0.6b': 'stt-qwen3-asr-0.6b',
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
  if (
    spec.id === 'runtime-audiocpp' ||
    spec.id === 'tts-voxcpm2-q8' ||
    spec.id === 'tts-qwen3-1.7b-base' ||
    spec.id === 'tts-qwen3-1.7b-voicedesign' ||
    spec.id === 'tts-qwen3-1.7b-customvoice'
  ) {
    await stopAudioCppServer();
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
  const voxCpm2Model = detectVoxCpm2Model(serverCfg);
  const qwenBaseModel = detectQwen3TtsModel(serverCfg, 'base');
  const qwenVoiceDesignModel = detectQwen3TtsModel(serverCfg, 'voicedesign');
  const qwenCustomVoiceModel = detectQwen3TtsModel(serverCfg, 'customvoice');
  const zonosModels = detectZonosModels(audio, serverCfg);
  const supertonicModels = detectSupertonicModels(audio, serverCfg);
  const legacyTtsBin = detectLegacyTtsBinary(audio, runtimeDir);
  const hasExternalUrl = Boolean(audio.externalCloneApiUrl && /^https?:\/\//i.test(audio.externalCloneApiUrl));
  const windowsSapiAvailable = IS_WIN && audio.ttsProvider === 'local_tts';
  const audioCppBin = zonosBins.serverPath || zonosBins.cliPath;
  const voxCpm2Available = Boolean(audioCppBin && voxCpm2Model.modelPath);
  const qwen3BaseAvailable = Boolean(audioCppBin && qwenBaseModel.modelPath);
  const qwen3VoiceDesignAvailable = Boolean(audioCppBin && qwenVoiceDesignModel.modelPath);
  const qwen3CustomVoiceAvailable = Boolean(audioCppBin && qwenCustomVoiceModel.modelPath);

  const ttsEngines: AudioRuntimeStatus['engines']['tts'] = {
    voxcpm2_tts: {
      available: voxCpm2Available,
      binaryPath: audioCppBin,
      modelPath: voxCpm2Model.modelPath,
      ...(!audioCppBin
        ? { reason: 'audio.cpp 실행 엔진이 설치되지 않았습니다.' }
        : !voxCpm2Model.modelPath
          ? { reason: 'VoxCPM2 한국어 자연 음성 모델이 설치되지 않았습니다.' }
          : {}),
    },
    qwen3_tts_clone: {
      available: Boolean(qwen3BaseAvailable || qwen3CustomVoiceAvailable),
      binaryPath: audioCppBin,
      modelPath: qwenBaseModel.modelPath || qwenCustomVoiceModel.modelPath,
      ...(!audioCppBin
        ? { reason: 'audio.cpp 실행 엔진이 설치되지 않았습니다.' }
        : !qwenBaseModel.modelPath && !qwenCustomVoiceModel.modelPath
          ? { reason: 'Qwen3-TTS 1.7B 모델이 설치되지 않았습니다.' }
          : {}),
    },
    zonos3_clone: {
      available: Boolean(audioCppBin && zonosModels.backbonePath && zonosModels.zacPath),
      binaryPath: audioCppBin,
      modelPath: zonosModels.dir,
      ...(!audioCppBin
        ? { reason: 'audio.cpp 실행 엔진이 설치되지 않았습니다.' }
        : !zonosModels.backbonePath
          ? { reason: 'ZONOS3-Mini GGUF 모델이 설치되지 않았습니다.' }
          : {}),
    },
    supertonic3_ko: {
      available: Boolean(sherpaTtsBin && supertonicModels.dir),
      binaryPath: sherpaTtsBin,
      modelPath: supertonicModels.dir,
      ...(!sherpaTtsBin
        ? { reason: 'sherpa-onnx 실행 엔진이 필요합니다.' }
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

  // TTS 우선순위 선택 (VoxCPM2 최우선 -> Qwen3-TTS)
  const ttsOrder: Array<Exclude<TtsProvider, 'browser_fallback'>> = [
    'voxcpm2_tts',
    'qwen3_tts_clone',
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
  if (activeTts === 'voxcpm2_tts') {
    ttsEngine = zonosBins.serverPath ? 'voxcpm2_server' : 'voxcpm2_cli';
    ttsBinaryPath = audioCppBin;
    ttsModelPath = voxCpm2Model.modelPath;
  } else if (activeTts === 'qwen3_tts_clone') {
    ttsEngine = zonosBins.serverPath ? 'qwen3_tts_server' : 'qwen3_tts_cli';
    ttsBinaryPath = audioCppBin;
    ttsModelPath = qwenBaseModel.modelPath || qwenCustomVoiceModel.modelPath;
  } else if (activeTts === 'zonos3_clone') {
    ttsEngine = zonosBins.serverPath ? 'zonos3_server' : 'zonos3_cli';
    ttsBinaryPath = audioCppBin;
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
    ttsEngines.voxcpm2_tts.available
      ? 'voxcpm2_tts'
      : ttsEngines.qwen3_tts_clone.available
        ? 'qwen3_tts_clone'
        : ttsEngines.zonos3_clone.available
          ? 'zonos3_clone'
          : 'voxcpm2_tts';

  const zonosRunning = isZonosServerRunning();
  const activeModelId = getActiveAudioCppModelId();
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
    const isVoxCpm2 = spec.id === 'tts-voxcpm2-q8';
    const isQwenBase = spec.id === 'tts-qwen3-1.7b-base';
    const isQwenVoiceDesign = spec.id === 'tts-qwen3-1.7b-voicedesign';
    const isQwenCustomVoice = spec.id === 'tts-qwen3-1.7b-customvoice';
    const isRunningThis =
      zonosRunning &&
      ((isVoxCpm2 && activeModelId === 'voxcpm2') ||
        (isQwenBase && activeModelId === 'qwen3_tts_base') ||
        (isQwenVoiceDesign && activeModelId === 'qwen3_tts_voicedesign') ||
        (isQwenCustomVoice && activeModelId === 'qwen3_tts_customvoice'));
    const isActiveModel =
      (isVoxCpm2 && activeTts === 'voxcpm2_tts') ||
      (isQwenBase && activeTts === 'qwen3_tts_clone') ||
      (isQwenVoiceDesign && activeModelId === 'qwen3_tts_voicedesign') ||
      (isQwenCustomVoice && activeModelId === 'qwen3_tts_customvoice') ||
      (spec.id === 'stt-qwen3-asr-0.6b' && activeStt === 'qwen3_asr_local') ||
      (spec.id === 'stt-whisper-ko-turbo' && activeStt === 'whisper_local');
    const statusLabel: 'running' | 'ready' | 'not_installed' = !installed
      ? 'not_installed'
      : isRunningThis
        ? 'running'
        : 'ready';
    return {
      id: spec.id,
      name: spec.name,
      category: spec.category,
      hiddenInUi: Boolean(spec.hiddenInUi),
      uiScope: spec.uiScope,
      installed,
      active: isActiveModel && installed,
      status: statusLabel,
      sizeHint: spec.sizeHint,
      sizeBytes: installed ? computePathDiskBytes(targetPath) : 0,
      path: targetPath,
    };
  });

  const voxSessionForStatus = resolveVoxCpm2SessionOptions({
    fastCache: Boolean(audio.voxcpm2FastCache),
    backend: audio.zonosBackend,
    vramFreeMb: Number(env?.gpu?.vramFreeMb) || 0,
    vramTotalMb: Number(env?.gpu?.vramTotalMb) || 0,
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
    activeAudioCppModelId: activeModelId,
    voxcpm2: {
      runtimeInstalled: Boolean(audioCppBin),
      installed: Boolean(voxCpm2Model.modelPath),
      modelPath: voxCpm2Model.modelPath,
      active: activeModelId === 'voxcpm2' || activeTts === 'voxcpm2_tts',
      fastCache: Boolean(audio.voxcpm2FastCache),
      promptCacheSlots: voxSessionForStatus.promptCacheSlots,
      memSaver: voxSessionForStatus.memSaver,
    },
    qwen3Tts: {
      runtimeInstalled: Boolean(audioCppBin),
      baseInstalled: Boolean(qwenBaseModel.modelPath),
      voiceDesignInstalled: Boolean(qwenVoiceDesignModel.modelPath),
      customVoiceInstalled: Boolean(qwenCustomVoiceModel.modelPath),
      activeModelId,
    },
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
  const parsedRes = parseWavBufferDetailed(rawBuf);
  if (parsedRes.ok) {
    const parsed = parsedRes.audio;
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

// ───────────────────── Qwen3-TTS 24kHz WAV 속도·피치 보정 & 합성 헬퍼 ─────────────────────

const QWEN3_TTS_SAMPLE_RATE = TARGET_VOICE_SAMPLE_RATE;
export const QWEN3_TTS_TOTAL_TIMEOUT_MS = 150_000;
const QWEN3_TTS_MIN_CLI_FALLBACK_BUDGET_MS = 10_000;

function clampPitch(raw?: number): number {
  if (typeof raw === 'number' && Number.isFinite(raw)) {
    return Math.max(0.5, Math.min(1.5, raw));
  }
  return 1.0;
}

function buildBoundedAbortSignal(
  timeoutMs: number,
  callerSignal?: AbortSignal
): { signal: AbortSignal; cleanup: () => void } {
  const safeTimeout = Math.max(1, Math.floor(timeoutMs));
  if (typeof AbortSignal.any === 'function') {
    const signals: AbortSignal[] = [AbortSignal.timeout(safeTimeout)];
    if (callerSignal) signals.push(callerSignal);
    return { signal: AbortSignal.any(signals), cleanup: () => {} };
  }
  const ctrl = new AbortController();
  if (callerSignal?.aborted) {
    ctrl.abort(callerSignal.reason);
    return { signal: ctrl.signal, cleanup: () => {} };
  }
  const timer = setTimeout(() => {
    ctrl.abort(new Error('요청 제한 시간을 초과했습니다.'));
  }, safeTimeout);
  const onCallerAbort = () => ctrl.abort(callerSignal?.reason);
  if (callerSignal) {
    callerSignal.addEventListener('abort', onCallerAbort, { once: true });
  }
  return {
    signal: ctrl.signal,
    cleanup: () => {
      clearTimeout(timer);
      callerSignal?.removeEventListener('abort', onCallerAbort);
    },
  };
}

function isAbortError(err: unknown, callerSignal?: AbortSignal): boolean {
  if (callerSignal?.aborted) return true;
  if (!err || typeof err !== 'object') return false;
  const e = err as { name?: string; code?: string };
  return e.name === 'AbortError' || e.code === 'ABORT_ERR';
}

/**
 * 피치를 유지하면서 모노 WAV 버퍼의 재생 속도를 0.5x~2.0x 범위로 부드럽게 조절합니다(WSOLA).
 */
export function timeScaleWavPreservingPitch(wavBuffer: Buffer, speed?: number): Buffer {
  if (typeof speed !== 'number' || !Number.isFinite(speed) || Math.abs(speed - 1.0) < 0.02) {
    return wavBuffer;
  }
  const clampedSpeed = Math.max(0.5, Math.min(2.0, speed));
  const parsedRes = parseWavBufferDetailed(wavBuffer);
  if (!parsedRes.ok || parsedRes.audio.samples.length < 1024 || parsedRes.audio.sampleRate <= 0) {
    return wavBuffer;
  }
  const sr = parsedRes.audio.sampleRate;
  const input = parsedRes.audio.samples;
  const winLen = Math.max(256, Math.round(sr * 0.024)); // 24ms Hann window
  const synHop = Math.max(128, Math.floor(winLen / 2));
  const anaHop = Math.max(64, Math.round(synHop * clampedSpeed));
  const searchRadius = Math.max(32, Math.round(sr * 0.008));

  const hann = new Float32Array(winLen);
  for (let i = 0; i < winLen; i++) {
    hann[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (winLen - 1)));
  }

  const outLen = Math.max(winLen, Math.round(input.length / clampedSpeed) + winLen);
  const out = new Float32Array(outLen);
  const norm = new Float32Array(outLen);

  let inPos = 0;
  let outPos = 0;
  let prevEndInPos = 0;

  while (inPos + winLen < input.length && outPos + winLen < outLen) {
    let bestInPos = inPos;
    if (outPos > 0) {
      const targetStart = prevEndInPos;
      const searchStart = Math.max(0, inPos - searchRadius);
      const searchEnd = Math.min(input.length - winLen, inPos + searchRadius);
      let bestCorr = -Infinity;
      const corrLen = Math.min(synHop, winLen);
      if (targetStart + corrLen <= input.length) {
        let energyB = 0;
        for (let k = 0; k < corrLen; k += 2) {
          const b = input[targetStart + k];
          energyB += b * b;
        }
        if (energyB > 1e-12) {
          for (let cand = searchStart; cand <= searchEnd; cand += 4) {
            let corr = 0;
            let energyA = 0;
            for (let k = 0; k < corrLen; k += 2) {
              const a = input[cand + k];
              const b = input[targetStart + k];
              corr += a * b;
              energyA += a * a;
            }
            const normCorr = corr / Math.sqrt(energyA * energyB + 1e-12);
            if (normCorr > bestCorr) {
              bestCorr = normCorr;
              bestInPos = cand;
            }
          }
        }
      }
    }

    for (let i = 0; i < winLen; i++) {
      const w = hann[i];
      out[outPos + i] += input[bestInPos + i] * w;
      norm[outPos + i] += w;
    }

    prevEndInPos = bestInPos + synHop;
    inPos += anaHop;
    outPos += synHop;
  }

  const finalLen = Math.max(1, Math.min(outLen, outPos + synHop));
  const trimmed = new Float32Array(finalLen);
  for (let i = 0; i < finalLen; i++) {
    const n = norm[i];
    trimmed[i] = n > 1e-4 ? Math.max(-1, Math.min(1, out[i] / n)) : 0;
  }
  return encodeWav16BitMono(trimmed, sr);
}

/**
 * 요청된 재생 속도(0.5~2.0)와 피치(0.5~1.5)를 WAV 버퍼에 결합 적용합니다.
 * 피치 이동 시 WSOLA 시간 보정과 리샘플링을 조합해 요청한 재생 길이를 유지합니다.
 */
export function applySpeedAndPitchToWav(wavBuffer: Buffer, speed?: number, pitch?: number): Buffer {
  const effSpeed =
    typeof speed === 'number' && Number.isFinite(speed) && speed > 0
      ? Math.max(0.5, Math.min(2.0, speed))
      : 1.0;
  const effPitch = clampPitch(pitch);
  const needsPitch = Math.abs(effPitch - 1.0) > 0.02;
  const needsSpeed = Math.abs(effSpeed - 1.0) >= 0.02;

  if (!needsPitch && !needsSpeed) {
    return wavBuffer;
  }
  if (!needsPitch) {
    return timeScaleWavPreservingPitch(wavBuffer, effSpeed);
  }

  const combinedWsola = effSpeed / effPitch;
  let timeAdjusted: Buffer;
  if (combinedWsola >= 0.5 && combinedWsola <= 2.0) {
    timeAdjusted =
      Math.abs(combinedWsola - 1.0) >= 0.02
        ? timeScaleWavPreservingPitch(wavBuffer, combinedWsola)
        : wavBuffer;
  } else {
    const speedScaled = needsSpeed ? timeScaleWavPreservingPitch(wavBuffer, effSpeed) : wavBuffer;
    timeAdjusted = timeScaleWavPreservingPitch(speedScaled, 1.0 / effPitch);
  }

  const parsedRes = parseWavBufferDetailed(timeAdjusted);
  if (!parsedRes.ok || parsedRes.audio.samples.length === 0 || parsedRes.audio.sampleRate <= 0) {
    return timeAdjusted;
  }
  const sr = parsedRes.audio.sampleRate;
  const shifted = resampleFloat32(parsedRes.audio.samples, sr * effPitch, sr);
  return encodeWav16BitMono(shifted, sr);
}

export function pitchShiftWav(wavBuffer: Buffer, pitch?: number): Buffer {
  return applySpeedAndPitchToWav(wavBuffer, 1.0, pitch);
}

export const VOXCPM2_TTS_SAMPLE_RATE = 48000;
export const VOXCPM2_REF_TRAILING_SILENCE_SEC = 0.75;

/**
 * OpenBMB/VoxCPM #272 대응: 보이스 클로닝 참조 WAV 끝에 무음(기본 0.75초)을 추가해 앞부분 틱·잡음 누수를 방지합니다.
 */
export function appendTrailingSilenceToWav(
  wavBuffer: Buffer,
  silenceSec = VOXCPM2_REF_TRAILING_SILENCE_SEC
): Buffer {
  const safeSec = Number.isFinite(silenceSec) && silenceSec > 0 ? Math.min(5.0, silenceSec) : 0;
  if (safeSec <= 0) return wavBuffer;
  const parsedRes = parseWavBufferDetailed(wavBuffer);
  if (!parsedRes.ok || parsedRes.audio.samples.length === 0 || parsedRes.audio.sampleRate <= 0) {
    return wavBuffer;
  }
  const { samples, sampleRate } = parsedRes.audio;
  const padSamples = Math.max(1, Math.round(sampleRate * safeSec));
  const padded = new Float32Array(samples.length + padSamples);
  padded.set(samples, 0);
  return encodeWav16BitMono(padded, sampleRate);
}

export function ensure48kMonoWav(wavBuffer: Buffer): { wav: Buffer; durationSec: number; sampleRate: number } {
  const header = inspectWavHeader(wavBuffer);
  if (!header.ok) {
    return { wav: wavBuffer, durationSec: 0, sampleRate: VOXCPM2_TTS_SAMPLE_RATE };
  }
  if (
    header.sampleRate === VOXCPM2_TTS_SAMPLE_RATE &&
    header.channels === 1 &&
    header.bitsPerSample === 16 &&
    header.audioFormat === 1 &&
    header.totalFrames > 0
  ) {
    const durationSec = Number((header.totalFrames / VOXCPM2_TTS_SAMPLE_RATE).toFixed(2));
    return { wav: wavBuffer, durationSec, sampleRate: VOXCPM2_TTS_SAMPLE_RATE };
  }
  const parsedRes = parseWavBufferDetailed(wavBuffer);
  if (!parsedRes.ok || parsedRes.audio.samples.length === 0) {
    return { wav: wavBuffer, durationSec: 0, sampleRate: VOXCPM2_TTS_SAMPLE_RATE };
  }
  const parsed = parsedRes.audio;
  const samples48k =
    parsed.sampleRate === VOXCPM2_TTS_SAMPLE_RATE
      ? parsed.samples
      : resampleFloat32(parsed.samples, parsed.sampleRate, VOXCPM2_TTS_SAMPLE_RATE);
  const wav = encodeWav16BitMono(samples48k, VOXCPM2_TTS_SAMPLE_RATE);
  const durationSec = Number((samples48k.length / VOXCPM2_TTS_SAMPLE_RATE).toFixed(2));
  return { wav, durationSec, sampleRate: VOXCPM2_TTS_SAMPLE_RATE };
}

/** VoxCPM2 공식 규격대로 스타일 묘사가 있을 때 "(스타일 묘사)대사 본문" 형식으로 조합합니다. */
export function formatVoxCpm2VoiceDesignText(styleDescription: string | undefined, text: string): string {
  const cleanText = String(text || '').trim();
  const rawStyle = String(styleDescription || '').trim();
  if (!rawStyle) return cleanText;
  const unwrappedStyle =
    rawStyle.startsWith('(') && rawStyle.endsWith(')')
      ? rawStyle.slice(1, -1).trim()
      : rawStyle;
  if (!unwrappedStyle) return cleanText;
  return `(${unwrappedStyle})${cleanText}`;
}

/** 합성된 VoxCPM2 48kHz WAV의 헤더·무음·손상·폭주 여부를 검증합니다. */
export function validateVoxCpm2WavOutput(
  wavBuffer: Buffer,
  textLength: number
): { ok: true; sampleRate: number; durationSec: number; rms: number; peak: number } | { ok: false; reason: string } {
  const header = inspectWavHeader(wavBuffer);
  if (!header.ok) {
    return { ok: false, reason: `유효한 VoxCPM2 48kHz WAV 헤더가 아닙니다: ${header.reason}` };
  }
  if (header.sampleRate !== VOXCPM2_TTS_SAMPLE_RATE) {
    return {
      ok: false,
      reason: `VoxCPM2 출력 샘플레이트가 48000Hz가 아닙니다 (${header.sampleRate}Hz).`,
    };
  }
  const baseCheck = validateQwen3TtsWavOutput(wavBuffer, textLength);
  if (!baseCheck.ok) {
    return baseCheck;
  }
  return {
    ok: true,
    sampleRate: header.sampleRate,
    durationSec: baseCheck.durationSec,
    rms: baseCheck.rms,
    peak: baseCheck.peak,
  };
}

export function buildVoxCpm2SpeechPayload(params: {
  chunk: string;
  voiceRefPath?: string;
  referenceText?: string;
  referenceTextVerified?: boolean;
  styleDescription?: string;
}): Record<string, unknown> {
  const inputText = formatVoxCpm2VoiceDesignText(params.styleDescription, params.chunk);
  const rawRefText = (params.referenceText || '').trim();
  const hasVoiceRef = Boolean(params.voiceRefPath && params.voiceRefPath.trim());
  const useUltimateClone =
    hasVoiceRef && isReliableQwen3ReferenceText(rawRefText, params.referenceTextVerified);
  const options: Record<string, string | number | boolean> = {
    guidance_scale: 2.0,
    num_inference_steps: 10,
    retry_badcase: true,
    retry_badcase_max_times: 3,
    retry_badcase_ratio_threshold: 6,
    chunk_strategy: 'continuation',
    ...(hasVoiceRef
      ? { ultimate_clone: useUltimateClone }
      : {}),
  };
  return {
    model: 'voxcpm2',
    input: inputText,
    response_format: 'wav',
    ...(hasVoiceRef ? { voice_ref: params.voiceRefPath } : {}),
    ...(useUltimateClone ? { reference_text: rawRefText } : {}),
    options,
  };
}

export const DEFAULT_AUDIOCPP_CLI_OUT_WAV = 'output.wav';

export function resolveGeneratedCliWavPath(outDir: string): string | null {
  const preferredPath = path.join(outDir, DEFAULT_AUDIOCPP_CLI_OUT_WAV);
  if (existsSync(preferredPath)) {
    try {
      const st = statSync(preferredPath);
      if (st.isFile() && st.size >= 44) {
        return preferredPath;
      }
    } catch {
      // Fall back to directory scan
    }
  }
  const files = readdirSync(outDir);
  const wavName = files.find((f) => f.toLowerCase().endsWith('.wav'));
  return wavName ? path.join(outDir, wavName) : null;
}

export function buildZonosCliArgs(params: {
  backbonePath: string;
  backend: ZonosBackend;
  chunk: string;
  language: string;
  textNormalization: boolean;
  outDir: string;
  voiceRefPath?: string;
  embeddingPath?: string;
}): string[] {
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
    '--out',
    path.join(params.outDir, DEFAULT_AUDIOCPP_CLI_OUT_WAV),
    '--out-dir',
    params.outDir,
  ];
  if (params.embeddingPath && existsSync(params.embeddingPath)) {
    args.push('--request-option', `speaker_embedding_file=${params.embeddingPath}`);
  } else if (params.voiceRefPath && existsSync(params.voiceRefPath)) {
    args.push('--voice-ref', params.voiceRefPath);
  }
  return args;
}

export function buildVoxCpm2CliArgs(params: {
  modelPath: string;
  backend: ZonosBackend;
  chunk: string;
  outDir: string;
  voiceRefPath?: string;
  referenceText?: string;
  referenceTextVerified?: boolean;
  styleDescription?: string;
  fastCache?: boolean;
  vramFreeMb?: number;
  vramTotalMb?: number;
}): string[] {
  const hasVoiceRef = Boolean(params.voiceRefPath && params.voiceRefPath.trim());
  if (hasVoiceRef && !existsSync(params.voiceRefPath!.trim())) {
    throw new Error('VoxCPM2 보이스 클로닝에 필요한 참조 음성 파일이 없거나 접근할 수 없습니다.');
  }
  const inputText = formatVoxCpm2VoiceDesignText(params.styleDescription, params.chunk);
  const session = resolveVoxCpm2SessionOptions({
    fastCache: params.fastCache,
    backend: params.backend,
    vramFreeMb: params.vramFreeMb,
    vramTotalMb: params.vramTotalMb,
  });
  const args = [
    '--task',
    hasVoiceRef ? 'clon' : 'tts',
    '--family',
    'voxcpm2',
    '--model',
    params.modelPath,
    '--backend',
    params.backend,
    '--session-option',
    `voxcpm2.mem_saver=${session.memSaver ? 'true' : 'false'}`,
    '--session-option',
    `voxcpm2.prompt_cache_slots=${session.promptCacheSlots}`,
    '--guidance-scale',
    '2.0',
    '--num-inference-steps',
    '10',
    '--request-option',
    'retry_badcase=true',
    '--request-option',
    'retry_badcase_max_times=3',
    '--request-option',
    'retry_badcase_ratio_threshold=6',
    '--request-option',
    'chunk_strategy=continuation',
    '--text',
    inputText,
    '--out-format',
    'pcm16',
    '--out',
    path.join(params.outDir, DEFAULT_AUDIOCPP_CLI_OUT_WAV),
    '--out-dir',
    params.outDir,
  ];
  if (hasVoiceRef) {
    args.push('--voice-ref', params.voiceRefPath!.trim());
    const rawRefText = (params.referenceText || '').trim();
    const useUltimateClone = isReliableQwen3ReferenceText(rawRefText, params.referenceTextVerified);
    if (useUltimateClone) {
      args.push('--request-option', 'ultimate_clone=true', '--reference-text', rawRefText);
    } else {
      args.push('--request-option', 'ultimate_clone=false');
    }
  }
  return args;
}

async function synthesizeVoxCpm2ViaCli(params: {
  cliBinaryPath: string;
  modelPath: string;
  backend: ZonosBackend;
  chunk: string;
  tmpDir: string;
  chunkIndex: number;
  voiceRefPath?: string;
  referenceText?: string;
  referenceTextVerified?: boolean;
  styleDescription?: string;
  fastCache?: boolean;
  vramFreeMb?: number;
  vramTotalMb?: number;
  signal?: AbortSignal;
  timeoutMs?: number;
}): Promise<Buffer> {
  if (params.signal?.aborted) {
    const abortErr = new Error('요청이 취소되었습니다.');
    abortErr.name = 'AbortError';
    throw abortErr;
  }
  const outDir = path.join(params.tmpDir, `voxcpm2_${params.chunkIndex}`);
  mkdirSync(outDir, { recursive: true });
  const args = buildVoxCpm2CliArgs({
    modelPath: params.modelPath,
    backend: params.backend,
    chunk: params.chunk,
    outDir,
    voiceRefPath: params.voiceRefPath,
    referenceText: params.referenceText,
    referenceTextVerified: params.referenceTextVerified,
    styleDescription: params.styleDescription,
    fastCache: params.fastCache,
    vramFreeMb: params.vramFreeMb,
    vramTotalMb: params.vramTotalMb,
  });

  const effectiveTimeout =
    typeof params.timeoutMs === 'number' && Number.isFinite(params.timeoutMs) && params.timeoutMs > 0
      ? Math.max(1000, Math.floor(params.timeoutMs))
      : QWEN3_TTS_TOTAL_TIMEOUT_MS;

  await execFileAsync(params.cliBinaryPath, args, {
    timeout: effectiveTimeout,
    windowsHide: true,
    maxBuffer: 8 * 1024 * 1024,
    cwd: path.dirname(params.cliBinaryPath),
    env: buildBinaryEnv(params.cliBinaryPath),
    ...(params.signal ? { signal: params.signal } : {}),
  });

  const wavPath = resolveGeneratedCliWavPath(outDir);
  if (!wavPath) throw new Error('VoxCPM2 CLI가 WAV 출력 파일을 생성하지 않았습니다.');
  return readFileSync(wavPath);
}

export function ensure24kMonoWav(wavBuffer: Buffer): { wav: Buffer; durationSec: number; sampleRate: number } {
  const header = inspectWavHeader(wavBuffer);
  if (!header.ok) {
    return { wav: wavBuffer, durationSec: 0, sampleRate: QWEN3_TTS_SAMPLE_RATE };
  }
  // 이미 24kHz 모노 PCM16 WAV인 경우 불필요한 디코딩과 재인코딩을 건너뜁니다.
  if (
    header.sampleRate === QWEN3_TTS_SAMPLE_RATE &&
    header.channels === 1 &&
    header.bitsPerSample === 16 &&
    header.audioFormat === 1 &&
    header.totalFrames > 0
  ) {
    const durationSec = Number((header.totalFrames / QWEN3_TTS_SAMPLE_RATE).toFixed(2));
    return { wav: wavBuffer, durationSec, sampleRate: QWEN3_TTS_SAMPLE_RATE };
  }
  const parsedRes = parseWavBufferDetailed(wavBuffer);
  if (!parsedRes.ok || parsedRes.audio.samples.length === 0) {
    return { wav: wavBuffer, durationSec: 0, sampleRate: QWEN3_TTS_SAMPLE_RATE };
  }
  const parsed = parsedRes.audio;
  const samples24k =
    parsed.sampleRate === QWEN3_TTS_SAMPLE_RATE
      ? parsed.samples
      : resampleFloat32(parsed.samples, parsed.sampleRate, QWEN3_TTS_SAMPLE_RATE);
  const wav = encodeWav16BitMono(samples24k, QWEN3_TTS_SAMPLE_RATE);
  const durationSec = Number((samples24k.length / QWEN3_TTS_SAMPLE_RATE).toFixed(2));
  return { wav, durationSec, sampleRate: QWEN3_TTS_SAMPLE_RATE };
}

const QWEN3_TTS_LANGUAGE_ALIASES: Record<string, string> = {
  ko: 'korean',
  kor: 'korean',
  korean: 'korean',
  한국어: 'korean',
  한글: 'korean',
  en: 'english',
  eng: 'english',
  english: 'english',
  ja: 'japanese',
  jp: 'japanese',
  jpn: 'japanese',
  japanese: 'japanese',
  zh: 'chinese',
  zho: 'chinese',
  cn: 'chinese',
  chinese: 'chinese',
  de: 'german',
  deu: 'german',
  german: 'german',
  fr: 'french',
  fra: 'french',
  french: 'french',
  ru: 'russian',
  rus: 'russian',
  russian: 'russian',
  pt: 'portuguese',
  por: 'portuguese',
  portuguese: 'portuguese',
  es: 'spanish',
  spa: 'spanish',
  spanish: 'spanish',
  it: 'italian',
  ita: 'italian',
  italian: 'italian',
};

/** audio.cpp Qwen3-TTS(talker.cpp codec_language_id) 규격에 맞게 언어 지시 값을 정규화합니다. */
export function normalizeQwen3TtsLanguage(raw?: string): string {
  const trimmed = String(raw || '').trim().toLowerCase();
  if (!trimmed) return 'korean';
  if (QWEN3_TTS_LANGUAGE_ALIASES[trimmed]) return QWEN3_TTS_LANGUAGE_ALIASES[trimmed];
  const base = trimmed.split(/[-_\s]/)[0] || '';
  if (QWEN3_TTS_LANGUAGE_ALIASES[base]) return QWEN3_TTS_LANGUAGE_ALIASES[base];
  return 'korean';
}

const UNCERTAIN_REF_TEXT_PLACEHOLDER_RE =
  /^(?:sample|test|voice|ref|reference|audio|clip|default|untitled|테스트|샘플|기본|음성|목소리|참조)(?:[\s_-]*\d+)?$/i;

/** 참조 전사문이 Qwen3-TTS ICL 모드에 안전하게 사용할 수 있을 만큼 확실한지 판별합니다. */
export function isReliableQwen3ReferenceText(raw?: string, verified?: boolean): boolean {
  if (verified === false) return false;
  const trimmed = String(raw || '').trim();
  if (!trimmed) return false;
  if (/\.(?:wav|mp3|m4a|ogg|flac|aac|webm)$/i.test(trimmed)) return false;
  if (UNCERTAIN_REF_TEXT_PLACEHOLDER_RE.test(trimmed)) return false;
  const meaningful = trimmed.replace(/[\s\p{P}\p{S}]+/gu, '');
  return meaningful.length >= 4;
}

/** 합성된 Qwen3-TTS WAV의 무음·손상·폭주 여부를 RMS/Peak/길이로 검증합니다. */
export function validateQwen3TtsWavOutput(
  wavBuffer: Buffer,
  textLength: number
): { ok: true; durationSec: number; rms: number; peak: number } | { ok: false; reason: string } {
  const parsed = parseWavBufferDetailed(wavBuffer);
  if (!parsed.ok || parsed.audio.samples.length === 0 || parsed.audio.sampleRate <= 0) {
    return { ok: false, reason: '유효한 WAV PCM 오디오 데이터가 아닙니다.' };
  }
  const { samples, sampleRate } = parsed.audio;
  const durationSec = samples.length / sampleRate;
  if (!Number.isFinite(durationSec) || durationSec < 0.08) {
    return { ok: false, reason: `합성 오디오 길이가 너무 짧습니다 (${durationSec.toFixed(2)}초).` };
  }
  const maxReasonableSec = Math.max(30, Math.min(180, Math.max(1, textLength) * 0.75 + 15));
  if (durationSec > maxReasonableSec) {
    return {
      ok: false,
      reason: `합성 오디오 길이가 비정상적으로 깁니다 (${durationSec.toFixed(1)}초 > ${maxReasonableSec.toFixed(0)}초).`,
    };
  }
  let peak = 0;
  let sumSq = 0;
  for (let i = 0; i < samples.length; i += 1) {
    const s = samples[i];
    if (!Number.isFinite(s)) {
      return { ok: false, reason: '합성 오디오에 비정상 샘플(NaN/Inf)이 포함되었습니다.' };
    }
    const a = Math.abs(s);
    if (a > peak) peak = a;
    sumSq += s * s;
  }
  const rms = Math.sqrt(sumSq / samples.length);
  if (peak < 0.015 || rms < 0.002) {
    return {
      ok: false,
      reason: `합성 오디오가 무음 수준입니다 (peak=${peak.toFixed(4)}, rms=${rms.toFixed(4)}).`,
    };
  }
  return { ok: true, durationSec, rms, peak };
}

export function buildQwen3TtsBaseSpeechPayload(params: {
  chunk: string;
  voiceRefPath?: string;
  referenceText?: string;
  referenceTextVerified?: boolean;
  language: string;
  sessionId?: string;
}): Record<string, unknown> {
  const lang = normalizeQwen3TtsLanguage(params.language);
  const rawRefText = (params.referenceText || '').trim();
  const useIcl = isReliableQwen3ReferenceText(rawRefText, params.referenceTextVerified);
  const options: Record<string, string | boolean> = {
    language: lang,
    ...(useIcl
      ? { reference_text: rawRefText }
      : { x_vector_only_mode: true, text_conditioning_mode: 'incremental' }),
  };
  return {
    model: 'qwen3_tts_base',
    input: params.chunk,
    language: lang,
    response_format: 'wav',
    ...(params.voiceRefPath ? { voice_ref: params.voiceRefPath } : {}),
    ...(useIcl ? { reference_text: rawRefText } : {}),
    options,
  };
}

export function buildQwen3TtsVoiceDesignSpeechPayload(params: {
  chunk: string;
  description: string;
  language: string;
}): Record<string, unknown> {
  const lang = normalizeQwen3TtsLanguage(params.language);
  const instruct = params.description.trim();
  return {
    model: 'qwen3_tts_voicedesign',
    input: params.chunk,
    language: lang,
    ...(instruct ? { instruct } : {}),
    response_format: 'wav',
    options: {
      language: lang,
    },
  };
}

export function buildQwen3TtsCustomVoiceSpeechPayload(params: {
  chunk: string;
  speakerApiId: string;
  instruction?: string;
  language: string;
}): Record<string, unknown> {
  const lang = normalizeQwen3TtsLanguage(params.language);
  const instruct = (params.instruction || '').trim();
  return {
    model: 'qwen3_tts_customvoice',
    input: params.chunk,
    language: lang,
    ...(instruct ? { instruct } : {}),
    response_format: 'wav',
    options: {
      language: lang,
      voice_id: params.speakerApiId,
    },
  };
}

export function buildQwen3TtsCliArgs(params: {
  variant: 'base' | 'voicedesign' | 'customvoice';
  modelPath: string;
  backend: ZonosBackend;
  chunk: string;
  language: string;
  outDir: string;
  voiceRefPath?: string;
  referenceText?: string;
  referenceTextVerified?: boolean;
  description?: string;
  speakerApiId?: string;
  instruction?: string;
}): string[] {
  const task =
    params.variant === 'base' ? 'clon' : params.variant === 'voicedesign' ? 'vdes' : 'tts';
  const lang = normalizeQwen3TtsLanguage(params.language);
  const args = [
    '--task',
    task,
    '--family',
    'qwen3_tts',
    '--model',
    params.modelPath,
    '--backend',
    params.backend,
    '--text',
    params.chunk,
    '--language',
    lang,
    '--out-format',
    'pcm16',
    '--out',
    path.join(params.outDir, DEFAULT_AUDIOCPP_CLI_OUT_WAV),
    '--out-dir',
    params.outDir,
  ];
  if (params.variant === 'base') {
    const refPath = (params.voiceRefPath || '').trim();
    if (!refPath || !existsSync(refPath)) {
      throw new Error('Qwen3-TTS Base 클로닝에 필요한 참조 음성 파일이 없거나 접근할 수 없습니다.');
    }
    args.push('--voice-ref', refPath);
    const refText = (params.referenceText || '').trim();
    if (isReliableQwen3ReferenceText(refText, params.referenceTextVerified)) {
      args.push('--reference-text', refText);
    } else {
      args.push(
        '--request-option',
        'x_vector_only_mode=true',
        '--request-option',
        'text_conditioning_mode=incremental'
      );
    }
  } else if (params.variant === 'voicedesign') {
    const instruct = (params.description || '').trim();
    if (instruct) {
      args.push('--instruct', instruct);
    }
  } else if (params.variant === 'customvoice') {
    if (params.speakerApiId) {
      args.push('--request-option', `voice_id=${params.speakerApiId}`);
    }
    const instruct = (params.instruction || '').trim();
    if (instruct) {
      args.push('--instruct', instruct);
    }
  }
  return args;
}

export async function synthesizeQwen3TtsViaServer(params: {
  baseUrl: string;
  payload: Record<string, unknown>;
  fetchImpl?: typeof fetch;
  signal?: AbortSignal;
  timeoutMs?: number;
}): Promise<Buffer> {
  const fetchFn = params.fetchImpl ?? fetch;
  const totalBudget =
    typeof params.timeoutMs === 'number' && Number.isFinite(params.timeoutMs) && params.timeoutMs > 0
      ? Math.floor(params.timeoutMs)
      : QWEN3_TTS_TOTAL_TIMEOUT_MS;
  const deadline = Date.now() + totalBudget;
  const requestId = `qwen3-${Date.now()}-${randomBytes(4).toString('hex')}`;
  const reqHeaders = {
    'Content-Type': 'application/json',
    'X-Request-Id': requestId,
    Connection: 'close',
  };

  const firstSignal = buildBoundedAbortSignal(Math.max(1000, deadline - Date.now()), params.signal);
  let res: Response;
  try {
    res = await fetchFn(`${params.baseUrl}/v1/audio/speech`, {
      method: 'POST',
      headers: reqHeaders,
      body: JSON.stringify(params.payload),
      signal: firstSignal.signal,
    });
  } finally {
    firstSignal.cleanup();
  }

  if (res.status === 404) {
    const remaining = deadline - Date.now();
    if (remaining <= 0) {
      throw new Error('Qwen3-TTS 음성 합성 제한 시간을 초과했습니다.');
    }
    const retrySignal = buildBoundedAbortSignal(remaining, params.signal);
    try {
      res = await fetchFn(`${params.baseUrl}/synthesize`, {
        method: 'POST',
        headers: reqHeaders,
        body: JSON.stringify(params.payload),
        signal: retrySignal.signal,
      });
    } finally {
      retrySignal.cleanup();
    }
  }
  if (!res.ok) {
    const errText = await res.text().catch(() => '');
    throw new Error(`Qwen3-TTS 서버 합성 오류 HTTP ${res.status}: ${errText.slice(0, 200)}`);
  }
  const ct = (res.headers.get('content-type') || '').toLowerCase();
  if (ct.includes('application/json')) {
    const j = (await res.json()) as { audioBase64?: string; audio?: string };
    const b64 = j.audioBase64 || j.audio || '';
    if (!b64) throw new Error('Qwen3-TTS 서버가 오디오 데이터를 반환하지 않았습니다.');
    return decodeBase64Payload(b64);
  }
  return Buffer.from(await res.arrayBuffer());
}

async function synthesizeQwen3TtsViaCli(params: {
  cliBinaryPath: string;
  variant: 'base' | 'voicedesign' | 'customvoice';
  modelPath: string;
  backend: ZonosBackend;
  chunk: string;
  language: string;
  tmpDir: string;
  chunkIndex: number;
  voiceRefPath?: string;
  referenceText?: string;
  description?: string;
  speakerApiId?: string;
  instruction?: string;
  signal?: AbortSignal;
  timeoutMs?: number;
}): Promise<Buffer> {
  if (params.signal?.aborted) {
    const abortErr = new Error('요청이 취소되었습니다.');
    abortErr.name = 'AbortError';
    throw abortErr;
  }
  const outDir = path.join(params.tmpDir, `qwen3_${params.variant}_${params.chunkIndex}`);
  mkdirSync(outDir, { recursive: true });
  const args = buildQwen3TtsCliArgs({
    variant: params.variant,
    modelPath: params.modelPath,
    backend: params.backend,
    chunk: params.chunk,
    language: params.language,
    outDir,
    voiceRefPath: params.voiceRefPath,
    referenceText: params.referenceText,
    description: params.description,
    speakerApiId: params.speakerApiId,
    instruction: params.instruction,
  });

  const effectiveTimeout =
    typeof params.timeoutMs === 'number' && Number.isFinite(params.timeoutMs) && params.timeoutMs > 0
      ? Math.max(1000, Math.floor(params.timeoutMs))
      : QWEN3_TTS_TOTAL_TIMEOUT_MS;

  await execFileAsync(params.cliBinaryPath, args, {
    timeout: effectiveTimeout,
    windowsHide: true,
    maxBuffer: 8 * 1024 * 1024,
    cwd: path.dirname(params.cliBinaryPath),
    env: buildBinaryEnv(params.cliBinaryPath),
    ...(params.signal ? { signal: params.signal } : {}),
  });

  const wavPath = resolveGeneratedCliWavPath(outDir);
  if (!wavPath) throw new Error('Qwen3-TTS CLI가 WAV 출력 파일을 생성하지 않았습니다.');
  return readFileSync(wavPath);
}

export async function runVoiceDesign(
  serverCfg: AudioServerCfg,
  body: VoiceDesignRequestBody,
  signal?: AbortSignal,
  env?: { gpu?: Pick<GpuInfo, 'backend' | 'vramTotalMb' | 'vramFreeMb'> }
): Promise<VoiceDesignResponse> {
  const description = (body.description || '').trim();
  const rawText = (body.text || '').trim();
  if (!description) {
    return { ok: false, statusCode: 400, error: '목소리 묘사를 입력해 주세요.', message: '목소리 묘사를 입력해 주세요.' };
  }
  if (!rawText) {
    return { ok: false, statusCode: 400, error: '생성할 샘플 대사를 입력해 주세요.', message: '생성할 샘플 대사를 입력해 주세요.' };
  }

  const audio = getEffectiveAudioConfig(serverCfg);
  const bins = detectZonosBinaries(audio, serverCfg.runtime_dir);
  const voxCpm2Model = detectVoxCpm2Model(serverCfg);
  const modelInfo = detectQwen3TtsModel(serverCfg, 'voicedesign');
  const useVoxCpm2Design =
    Boolean(voxCpm2Model.modelPath) &&
    (body.provider === 'voxcpm2_tts' ||
      (body.provider !== 'qwen3_tts_clone' && (!modelInfo.modelPath || audio.ttsProvider === 'voxcpm2_tts')));
  if (!bins.serverPath && !bins.cliPath) {
    return {
      ok: false,
      statusCode: 400,
      error: '음성 합성 실행 엔진이 아직 준비되지 않았습니다. 음성 모델을 먼저 설치해 주세요.',
      message: '음성 합성 실행 엔진이 아직 준비되지 않았습니다.',
    };
  }
  if (!useVoxCpm2Design && !modelInfo.modelPath) {
    return {
      ok: false,
      statusCode: 400,
      error: '보이스 디자인 모델(VoxCPM2 또는 Qwen3-TTS 1.7B 보이스 디자인)이 설치되지 않았습니다.',
      message: '보이스 디자인 모델이 설치되지 않았습니다.',
    };
  }

  const language = (body.language || 'ko').trim().toLowerCase().split(/[-_]/)[0] || 'ko';
  const speed =
    typeof body.speed === 'number' && Number.isFinite(body.speed)
      ? Math.max(0.8, Math.min(1.2, body.speed))
      : 1.0;
  const pitch = clampPitch(body.pitch);

  const chunks = prepareKoreanTtsChunks(stripEmotionTags(rawText), {
    readNarration: true,
    preserveExpressiveTags: false,
    maxChunkChars: 180,
  });
  if (chunks.length === 0) {
    return { ok: false, statusCode: 400, error: '합성할 샘플 대사가 비어 있습니다.', message: '합성할 샘플 대사가 비어 있습니다.' };
  }

  const deadlineMs = Date.now() + QWEN3_TTS_TOTAL_TIMEOUT_MS;
  const remainingBudgetMs = () => deadlineMs - Date.now();
  const voiceStore = new VoiceBankStore();
  if (useVoxCpm2Design) {
    const tmpDir = mkdtempSync(path.join(os.tmpdir(), 'rona-voxcpm2-vdes-'));
    try {
      const chunkWavs: Buffer[] = [];
      let usedEngine: 'voxcpm2_server' | 'voxcpm2_cli' = 'voxcpm2_cli';

      if (bins.serverPath) {
        try {
          await withAudioCppServerLease(
            {
              serverBinaryPath: bins.serverPath,
              family: 'voxcpm2',
              modelId: 'voxcpm2',
              task: 'clon',
              modelPath: voxCpm2Model.modelPath,
              backend: audio.zonosBackend,
              port: audio.zonosPort,
              voicesDirPath: voiceStore.dir,
              voxcpm2FastCache: Boolean(audio.voxcpm2FastCache),
              vramFreeMb: env?.gpu?.vramFreeMb,
              vramTotalMb: env?.gpu?.vramTotalMb,
              signal,
              waitTimeoutMs: Math.max(1000, remainingBudgetMs()),
            },
            async (baseUrl) => {
              usedEngine = 'voxcpm2_server';
              for (const chunk of chunks) {
                if (signal?.aborted) {
                  const abortErr = new Error('요청이 취소되었습니다.');
                  abortErr.name = 'AbortError';
                  throw abortErr;
                }
                const rem = remainingBudgetMs();
                if (rem <= 0) {
                  throw new Error('VoxCPM2 음성 합성 제한 시간을 초과했습니다.');
                }
                const payload = buildVoxCpm2SpeechPayload({
                  chunk,
                  styleDescription: description,
                });
                const wav = await synthesizeQwen3TtsViaServer({
                  baseUrl,
                  payload,
                  signal,
                  timeoutMs: rem,
                });
                const check = validateVoxCpm2WavOutput(wav, chunk.length);
                if (!check.ok) {
                  throw new Error(`VoxCPM2 보이스 디자인 비정상 출력 감지: ${check.reason}`);
                }
                chunkWavs.push(compressExcessiveWavSilence(wav));
              }
            }
          );
        } catch (serverErr) {
          if (signal?.aborted || isAbortError(serverErr, signal)) {
            throw serverErr;
          }
          const remForCli = remainingBudgetMs();
          if (!bins.cliPath || remForCli < QWEN3_TTS_MIN_CLI_FALLBACK_BUDGET_MS) {
            throw serverErr;
          }
          chunkWavs.length = 0;
          usedEngine = 'voxcpm2_cli';
        }
      }

      if (chunkWavs.length === 0 && bins.cliPath) {
        usedEngine = 'voxcpm2_cli';
        for (let i = 0; i < chunks.length; i++) {
          if (signal?.aborted) {
            const abortErr = new Error('요청이 취소되었습니다.');
            abortErr.name = 'AbortError';
            throw abortErr;
          }
          const rem = remainingBudgetMs();
          if (rem < 1000) {
            throw new Error('VoxCPM2 CLI 합성 제한 시간을 초과했습니다.');
          }
          const wav = await synthesizeVoxCpm2ViaCli({
            cliBinaryPath: bins.cliPath,
            modelPath: voxCpm2Model.modelPath,
            backend: audio.zonosBackend,
            chunk: chunks[i],
            tmpDir,
            chunkIndex: i,
            styleDescription: description,
            fastCache: Boolean(audio.voxcpm2FastCache),
            vramFreeMb: env?.gpu?.vramFreeMb,
            vramTotalMb: env?.gpu?.vramTotalMb,
            signal,
            timeoutMs: rem,
          });
          const check = validateVoxCpm2WavOutput(wav, chunks[i].length);
          if (!check.ok) {
            throw new Error(`VoxCPM2 CLI 보이스 디자인 비정상 출력 감지: ${check.reason}`);
          }
          chunkWavs.push(compressExcessiveWavSilence(wav));
        }
      }

      const merged = compressExcessiveWavSilence(
        chunkWavs.length === 1
          ? chunkWavs[0]
          : mergeWavBuffersWithSilence(chunkWavs, 120, VOXCPM2_TTS_SAMPLE_RATE)
      );
      const adjusted = applySpeedAndPitchToWav(merged, speed, pitch);
      const normalized = ensure48kMonoWav(adjusted);

      return {
        ok: true,
        audioBase64: normalized.wav.toString('base64'),
        mimeType: 'audio/wav',
        durationSec: normalized.durationSec,
        sampleRate: normalized.sampleRate,
        engine: usedEngine,
      };
    } catch (err) {
      if (signal?.aborted || isAbortError(err, signal)) {
        return {
          ok: false,
          statusCode: 499,
          error: '요청이 취소되었습니다.',
          message: '요청이 취소되었습니다.',
        };
      }
      const msg = err instanceof Error ? err.message : String(err);
      return {
        ok: false,
        statusCode: 500,
        error: `보이스 디자인 생성에 실패했습니다: ${msg}`,
        message: `보이스 디자인 생성에 실패했습니다: ${msg}`,
      };
    } finally {
      rmSync(tmpDir, { recursive: true, force: true });
    }
  }
  const tmpDir = mkdtempSync(path.join(os.tmpdir(), 'rona-qwen3-vdes-'));
  try {
    const chunkWavs: Buffer[] = [];
    let usedEngine: 'qwen3_voicedesign_server' | 'qwen3_voicedesign_cli' = 'qwen3_voicedesign_cli';

    if (bins.serverPath) {
      try {
        await withAudioCppServerLease(
          {
            serverBinaryPath: bins.serverPath,
            family: 'qwen3_tts',
            modelId: 'qwen3_tts_voicedesign',
            task: 'vdes',
            modelPath: modelInfo.modelPath,
            backend: audio.zonosBackend,
            port: audio.zonosPort,
            voicesDirPath: voiceStore.dir,
            signal,
            waitTimeoutMs: Math.max(1000, remainingBudgetMs()),
          },
          async (baseUrl) => {
            usedEngine = 'qwen3_voicedesign_server';
            for (const chunk of chunks) {
              if (signal?.aborted) {
                const abortErr = new Error('요청이 취소되었습니다.');
                abortErr.name = 'AbortError';
                throw abortErr;
              }
              const rem = remainingBudgetMs();
              if (rem <= 0) {
                throw new Error('Qwen3-TTS 음성 합성 제한 시간을 초과했습니다.');
              }
              const payload = buildQwen3TtsVoiceDesignSpeechPayload({
                chunk,
                description,
                language,
              });
              const wav = await synthesizeQwen3TtsViaServer({
                baseUrl,
                payload,
                signal,
                timeoutMs: rem,
              });
              const check = validateQwen3TtsWavOutput(wav, chunk.length);
              if (!check.ok) {
                throw new Error(`Qwen3-TTS 보이스 디자인 비정상 출력 감지: ${check.reason}`);
              }
              chunkWavs.push(compressExcessiveWavSilence(wav));
            }
          }
        );
      } catch (serverErr) {
        if (signal?.aborted || isAbortError(serverErr, signal)) {
          throw serverErr;
        }
        const remForCli = remainingBudgetMs();
        if (!bins.cliPath || remForCli < QWEN3_TTS_MIN_CLI_FALLBACK_BUDGET_MS) {
          throw serverErr;
        }
        chunkWavs.length = 0;
        usedEngine = 'qwen3_voicedesign_cli';
      }
    }

    if (chunkWavs.length === 0 && bins.cliPath) {
      usedEngine = 'qwen3_voicedesign_cli';
      for (let i = 0; i < chunks.length; i++) {
        if (signal?.aborted) {
          const abortErr = new Error('요청이 취소되었습니다.');
          abortErr.name = 'AbortError';
          throw abortErr;
        }
        const rem = remainingBudgetMs();
        if (rem < 1000) {
          throw new Error('Qwen3-TTS CLI 합성 제한 시간을 초과했습니다.');
        }
        const wav = await synthesizeQwen3TtsViaCli({
          cliBinaryPath: bins.cliPath,
          variant: 'voicedesign',
          modelPath: modelInfo.modelPath,
          backend: audio.zonosBackend,
          chunk: chunks[i],
          language,
          tmpDir,
          chunkIndex: i,
          description,
          signal,
          timeoutMs: rem,
        });
        chunkWavs.push(compressExcessiveWavSilence(wav));
      }
    }

    const merged = compressExcessiveWavSilence(
      chunkWavs.length === 1
        ? chunkWavs[0]
        : mergeWavBuffersWithSilence(chunkWavs, 120, QWEN3_TTS_SAMPLE_RATE)
    );
    const adjusted = applySpeedAndPitchToWav(merged, speed, pitch);
    const normalized = ensure24kMonoWav(adjusted);

    return {
      ok: true,
      audioBase64: normalized.wav.toString('base64'),
      mimeType: 'audio/wav',
      durationSec: normalized.durationSec,
      sampleRate: normalized.sampleRate,
      engine: usedEngine,
    };
  } catch (err) {
    if (signal?.aborted || isAbortError(err, signal)) {
      return {
        ok: false,
        statusCode: 499,
        error: '요청이 취소되었습니다.',
        message: '요청이 취소되었습니다.',
      };
    }
    const msg = err instanceof Error ? err.message : String(err);
    return {
      ok: false,
      statusCode: 500,
      error: `보이스 디자인 생성에 실패했습니다: ${msg}`,
      message: `보이스 디자인 생성에 실패했습니다: ${msg}`,
    };
  } finally {
    rmSync(tmpDir, { recursive: true, force: true });
  }
}

export async function runCustomVoice(
  serverCfg: AudioServerCfg,
  body: CustomVoiceRequestBody,
  signal?: AbortSignal
): Promise<CustomVoiceResponse> {
  const rawSpeaker = (body.speaker || body.customSpeaker || '').trim();
  const speakerInfo = resolveQwen3CustomVoiceSpeaker(rawSpeaker);
  if (!speakerInfo) {
    return {
      ok: false,
      statusCode: 400,
      error: `지원하는 기본 화자 9종 중 하나를 선택해 주세요: ${QWEN3_CUSTOM_VOICE_SPEAKERS.map((s) => s.id).join(', ')}`,
      message: '올바른 기본 화자를 선택해 주세요.',
    };
  }
  const rawText = (body.text || '').trim();
  if (!rawText) {
    return { ok: false, statusCode: 400, error: '합성할 대사가 비어 있습니다.', message: '합성할 대사가 비어 있습니다.' };
  }

  const audio = getEffectiveAudioConfig(serverCfg);
  const bins = detectZonosBinaries(audio, serverCfg.runtime_dir);
  const modelInfo = detectQwen3TtsModel(serverCfg, 'customvoice');
  if (!bins.serverPath && !bins.cliPath) {
    return {
      ok: false,
      statusCode: 400,
      error: '음성 합성 실행 엔진이 아직 준비되지 않았습니다. 커스텀 보이스 모델을 먼저 설치해 주세요.',
      message: '음성 합성 실행 엔진이 아직 준비되지 않았습니다.',
    };
  }
  if (!modelInfo.modelPath) {
    return {
      ok: false,
      statusCode: 400,
      error: 'Qwen3-TTS 1.7B 커스텀 보이스 모델이 설치되지 않았습니다.',
      message: 'Qwen3-TTS 1.7B 커스텀 보이스 모델이 설치되지 않았습니다.',
    };
  }

  const instruction = (body.instruction || body.customInstruction || '').trim();
  const language = (body.language || 'ko').trim().toLowerCase().split(/[-_]/)[0] || 'ko';
  const readNarration = typeof body.readNarration === 'boolean' ? body.readNarration : audio.readNarration;
  const rawSpeed = typeof body.speed === 'number' ? body.speed : body.rate;
  const speed =
    typeof rawSpeed === 'number' && Number.isFinite(rawSpeed) && rawSpeed > 0
      ? Math.max(0.5, Math.min(2.0, rawSpeed))
      : 1.0;
  const pitch = clampPitch(body.pitch);

  const chunks = prepareKoreanTtsChunks(stripEmotionTags(rawText), {
    readNarration,
    preserveExpressiveTags: false,
    maxChunkChars: 180,
  });
  if (chunks.length === 0) {
    return { ok: false, statusCode: 400, error: '발화할 대사가 비어 있습니다.', message: '발화할 대사가 비어 있습니다.' };
  }

  const deadlineMs = Date.now() + QWEN3_TTS_TOTAL_TIMEOUT_MS;
  const remainingBudgetMs = () => deadlineMs - Date.now();
  const voiceStore = new VoiceBankStore();
  const tmpDir = mkdtempSync(path.join(os.tmpdir(), 'rona-qwen3-custom-'));
  try {
    const chunkWavs: Buffer[] = [];
    let usedEngine: 'qwen3_customvoice_server' | 'qwen3_customvoice_cli' = 'qwen3_customvoice_cli';

    if (bins.serverPath) {
      try {
        await withAudioCppServerLease(
          {
            serverBinaryPath: bins.serverPath,
            family: 'qwen3_tts',
            modelId: 'qwen3_tts_customvoice',
            task: 'tts',
            modelPath: modelInfo.modelPath,
            backend: audio.zonosBackend,
            port: audio.zonosPort,
            voicesDirPath: voiceStore.dir,
            signal,
            waitTimeoutMs: Math.max(1000, remainingBudgetMs()),
          },
          async (baseUrl) => {
            usedEngine = 'qwen3_customvoice_server';
            for (const chunk of chunks) {
              if (signal?.aborted) {
                const abortErr = new Error('요청이 취소되었습니다.');
                abortErr.name = 'AbortError';
                throw abortErr;
              }
              const rem = remainingBudgetMs();
              if (rem <= 0) {
                throw new Error('Qwen3-TTS 음성 합성 제한 시간을 초과했습니다.');
              }
              const payload = buildQwen3TtsCustomVoiceSpeechPayload({
                chunk,
                speakerApiId: speakerInfo.apiId,
                instruction,
                language,
              });
              const wav = await synthesizeQwen3TtsViaServer({
                baseUrl,
                payload,
                signal,
                timeoutMs: rem,
              });
              const check = validateQwen3TtsWavOutput(wav, chunk.length);
              if (!check.ok) {
                throw new Error(`Qwen3-TTS 커스텀 보이스 비정상 출력 감지: ${check.reason}`);
              }
              chunkWavs.push(compressExcessiveWavSilence(wav));
            }
          }
        );
      } catch (serverErr) {
        if (signal?.aborted || isAbortError(serverErr, signal)) {
          throw serverErr;
        }
        const remForCli = remainingBudgetMs();
        if (!bins.cliPath || remForCli < QWEN3_TTS_MIN_CLI_FALLBACK_BUDGET_MS) {
          throw serverErr;
        }
        chunkWavs.length = 0;
        usedEngine = 'qwen3_customvoice_cli';
      }
    }

    if (chunkWavs.length === 0 && bins.cliPath) {
      usedEngine = 'qwen3_customvoice_cli';
      for (let i = 0; i < chunks.length; i++) {
        if (signal?.aborted) {
          const abortErr = new Error('요청이 취소되었습니다.');
          abortErr.name = 'AbortError';
          throw abortErr;
        }
        const rem = remainingBudgetMs();
        if (rem < 1000) {
          throw new Error('Qwen3-TTS CLI 합성 제한 시간을 초과했습니다.');
        }
        const wav = await synthesizeQwen3TtsViaCli({
          cliBinaryPath: bins.cliPath,
          variant: 'customvoice',
          modelPath: modelInfo.modelPath,
          backend: audio.zonosBackend,
          chunk: chunks[i],
          language,
          tmpDir,
          chunkIndex: i,
          speakerApiId: speakerInfo.apiId,
          instruction,
          signal,
          timeoutMs: rem,
        });
        chunkWavs.push(compressExcessiveWavSilence(wav));
      }
    }

    const merged = compressExcessiveWavSilence(
      chunkWavs.length === 1
        ? chunkWavs[0]
        : mergeWavBuffersWithSilence(chunkWavs, 120, QWEN3_TTS_SAMPLE_RATE)
    );
    const adjusted = applySpeedAndPitchToWav(merged, speed, pitch);
    const normalized = ensure24kMonoWav(adjusted);

    return {
      ok: true,
      provider: 'qwen3_tts_clone',
      engine: usedEngine,
      speaker: speakerInfo.id,
      audioBase64: normalized.wav.toString('base64'),
      mimeType: 'audio/wav',
      durationSec: normalized.durationSec,
      sampleRate: normalized.sampleRate,
      chunksSynthesized: chunks.length,
    };
  } catch (err) {
    if (signal?.aborted || isAbortError(err, signal)) {
      return {
        ok: false,
        statusCode: 499,
        error: '요청이 취소되었습니다.',
        message: '요청이 취소되었습니다.',
      };
    }
    const msg = err instanceof Error ? err.message : String(err);
    return {
      ok: false,
      statusCode: 500,
      error: `커스텀 보이스 합성에 실패했습니다: ${msg}`,
      message: `커스텀 보이스 합성에 실패했습니다: ${msg}`,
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
  const args = buildZonosCliArgs({
    backbonePath: params.backbonePath,
    backend: params.backend,
    chunk: params.chunk,
    language: params.language,
    textNormalization: params.textNormalization,
    outDir,
    voiceRefPath: params.voiceRefPath,
    embeddingPath: params.embeddingPath,
  });

  await execFileAsync(params.cliBinaryPath, args, {
    timeout: 120_000,
    windowsHide: true,
    maxBuffer: 8 * 1024 * 1024,
    cwd: path.dirname(params.cliBinaryPath),
    env: buildBinaryEnv(params.cliBinaryPath),
  });

  const wavPath = resolveGeneratedCliWavPath(outDir);
  if (!wavPath) throw new Error('ZONOS3-Mini CLI가 WAV 출력 파일을 생성하지 않았습니다.');
  return readFileSync(wavPath);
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
  body: TtsRequestBody,
  signal?: AbortSignal,
  env?: { gpu?: Pick<GpuInfo, 'backend' | 'vramTotalMb' | 'vramFreeMb'> }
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
  const effectivePitch = clampPitch(body.pitch);

  // 커스텀 보이스 화자가 지정된 경우 Qwen3-TTS 1.7B CustomVoice 경로로 즉시 합성
  const customSpeakerRaw = (body.customSpeaker || '').trim();
  if (customSpeakerRaw) {
    const customOut = await runCustomVoice(
      serverCfg,
      {
        speaker: customSpeakerRaw,
        instruction: body.customInstruction,
        text: rawText,
        speed: body.speed ?? body.rate,
        pitch: effectivePitch,
        language,
        readNarration,
      },
      signal
    );
    if (customOut.ok) {
      return {
        ok: true,
        provider: 'qwen3_tts_clone',
        engine: customOut.engine,
        audioBase64: customOut.audioBase64,
        mimeType: customOut.mimeType,
        chunksSynthesized: customOut.chunksSynthesized,
      };
    }
    return {
      ok: false,
      statusCode: customOut.statusCode ?? 400,
      provider: 'qwen3_tts_clone',
      message: customOut.message || customOut.error,
    };
  }

  const requestedVoiceId = (body.voiceId || '').trim();
  const requestedVoiceRefPath = (body.voiceRefPath || '').trim();
  const voiceStore = new VoiceBankStore();
  const voiceEntry = requestedVoiceId ? voiceStore.get(requestedVoiceId) : null;
  const hasInlineRef = Boolean(body.referenceAudioBase64 && body.referenceAudioBase64.trim());
  const hasExistingVoiceRefPath = Boolean(
    requestedVoiceRefPath && existsSync(requestedVoiceRefPath) && statSync(requestedVoiceRefPath).isFile()
  );
  if (requestedVoiceId && !voiceEntry && !hasInlineRef && !hasExistingVoiceRefPath) {
    return {
      ok: false,
      statusCode: 404,
      provider: body.provider || 'qwen3_tts_clone',
      message: '선택한 음성 레퍼런스를 PC 서버에서 찾을 수 없습니다.',
    };
  }
  if (requestedVoiceRefPath && !hasExistingVoiceRefPath && !voiceEntry && !hasInlineRef) {
    return {
      ok: false,
      statusCode: 404,
      provider: body.provider || 'qwen3_tts_clone',
      message: '지정한 참조 음성 파일을 PC 서버에서 찾을 수 없습니다.',
    };
  }
  const hasVoiceRef = Boolean(voiceEntry || hasInlineRef || hasExistingVoiceRefPath);
  const hasStyleInstruction = Boolean((body.customInstruction || '').trim());
  const requestedProvider = body.provider;
  const isCloneProviderRequested =
    requestedProvider === 'voxcpm2_tts' ||
    requestedProvider === 'qwen3_tts_clone' ||
    requestedProvider === 'zonos3_clone';
  const isCloneRequest =
    hasVoiceRef ||
    isCloneProviderRequested ||
    Boolean(requestedVoiceId) ||
    Boolean(requestedVoiceRefPath);

  // 요청 provider 우선(구 zonos3_clone/supertonic3_ko 요청은 qwen3_tts_clone으로 안전 폴백)
  const normalizedReqProvider: TtsProvider | undefined =
    body.provider === 'zonos3_clone' || body.provider === 'supertonic3_ko'
      ? status.engines.tts[body.provider]?.available
        ? body.provider
        : isCloneRequest
          ? 'qwen3_tts_clone'
          : body.provider
      : body.provider;

  if (isCloneProviderRequested && !hasVoiceRef && !hasStyleInstruction) {
    return {
      ok: false,
      statusCode: 404,
      provider: requestedProvider,
      message: '선택한 음성 레퍼런스를 PC 서버에서 찾을 수 없습니다.',
    };
  }

  let effectiveProvider: TtsProvider = 'browser_fallback';
  if (isCloneRequest) {
    const isCloneEngine = (
      p: TtsProvider | undefined
    ): p is 'voxcpm2_tts' | 'qwen3_tts_clone' | 'zonos3_clone' | 'external_clone_api' =>
      p === 'voxcpm2_tts' ||
      p === 'qwen3_tts_clone' ||
      p === 'zonos3_clone' ||
      p === 'external_clone_api';

    if (
      isCloneEngine(normalizedReqProvider) &&
      status.engines.tts[normalizedReqProvider]?.available
    ) {
      effectiveProvider = normalizedReqProvider;
    } else if (status.engines.tts.voxcpm2_tts.available) {
      effectiveProvider = 'voxcpm2_tts';
    } else if (status.engines.tts.qwen3_tts_clone.available) {
      effectiveProvider = 'qwen3_tts_clone';
    } else if (status.engines.tts.zonos3_clone.available) {
      effectiveProvider = 'zonos3_clone';
    } else if (status.engines.tts.external_clone_api.available) {
      effectiveProvider = 'external_clone_api';
    } else {
      return {
        ok: false,
        statusCode: 400,
        provider: requestedProvider || normalizedReqProvider || 'qwen3_tts_clone',
        message:
          '클론 보이스 합성 엔진(VoxCPM2 · Qwen3-TTS)이 PC 서버에 준비되지 않아 기본 음성으로 대체하지 않고 중단했습니다. 보이스 스튜디오에서 클론 음성 엔진 설치 상태를 확인해 주세요.',
      };
    }
  } else if (
    normalizedReqProvider &&
    normalizedReqProvider !== 'browser_fallback' &&
    status.engines.tts[normalizedReqProvider]?.available
  ) {
    effectiveProvider = normalizedReqProvider;
  } else if (
    status.engines.tts.supertonic3_ko.available &&
    (!body.provider || body.provider === 'supertonic3_ko')
  ) {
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
  const requestedRate =
    typeof body.speed === 'number' && body.speed > 0
      ? body.speed
      : typeof body.rate === 'number' && body.rate > 0
        ? body.rate
        : 1.0;
  const prosodyMod = resolvePcEmotionSpeed(body.emotion, body.emotionIntensity, requestedRate);
  const effectiveSpeed: number | undefined = body.emotion
    ? prosodyMod.effectiveRate
    : typeof body.speed === 'number' && body.speed > 0
      ? body.speed
      : typeof body.rate === 'number' && body.rate > 0
        ? body.rate
        : undefined;

  const chunks: string[] = [];
  const chunkGapsMs: number[] = [];
  const maxSingleChunkChars =
    effectiveProvider === 'voxcpm2_tts' ||
    effectiveProvider === 'qwen3_tts_clone' ||
    effectiveProvider === 'zonos3_clone'
      ? 160
      : 200;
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
    if (effectiveProvider === 'voxcpm2_tts') {
      const bins = detectZonosBinaries(audio, serverCfg.runtime_dir);
      const voxCpm2 = detectVoxCpm2Model(serverCfg);
      if (!voxCpm2.modelPath) {
        return {
          ok: false,
          statusCode: 400,
          provider: 'voxcpm2_tts',
          message: 'VoxCPM2 한국어 자연 음성 모델이 설치되지 않았습니다.',
        };
      }

      let rawRefWavBuf: Buffer | null = null;
      const storedRefPath = voiceEntry ? voiceStore.wavPath(voiceEntry.id) : '';
      if (storedRefPath && existsSync(storedRefPath)) {
        rawRefWavBuf = readFileSync(storedRefPath);
      } else if (hasExistingVoiceRefPath) {
        rawRefWavBuf = readFileSync(requestedVoiceRefPath);
      } else if (hasInlineRef && body.referenceAudioBase64) {
        const refBuf = decodeBase64Payload(body.referenceAudioBase64);
        const conditioned = await conditionReferenceAudioToWav({
          buffer: refBuf,
          runtimeDir: serverCfg.runtime_dir,
        });
        rawRefWavBuf = conditioned.wav44k;
      }

      // OpenBMB/VoxCPM #272 대응: 참조 WAV 끝에 0.75초 무음 패딩 자동 추가
      let paddedRefWavPath = '';
      if (rawRefWavBuf) {
        const paddedRefBuf = appendTrailingSilenceToWav(rawRefWavBuf, VOXCPM2_REF_TRAILING_SILENCE_SEC);
        paddedRefWavPath = path.join(tmpDir, 'voxcpm2_ref_padded.wav');
        writeFileSync(paddedRefWavPath, paddedRefBuf);
      }

      const referenceText = (body.promptText || voiceEntry?.promptText || '').trim();
      const referenceTextVerified =
        typeof body.referenceTextVerified === 'boolean' ? body.referenceTextVerified : undefined;
      const styleDescription = (body.customInstruction || '').trim() || undefined;
      if (!styleDescription && !paddedRefWavPath) {
        return {
          ok: false,
          statusCode: 404,
          provider: 'voxcpm2_tts',
          message: '선택한 음성 레퍼런스를 PC 서버에서 찾을 수 없습니다.',
        };
      }
      const deadlineMs = Date.now() + QWEN3_TTS_TOTAL_TIMEOUT_MS;
      const remainingBudgetMs = () => deadlineMs - Date.now();
      const chunkWavs: Buffer[] = [];
      let usedEngine: 'voxcpm2_server' | 'voxcpm2_cli' = 'voxcpm2_cli';

      if (bins.serverPath) {
        try {
          await withAudioCppServerLease(
            {
              serverBinaryPath: bins.serverPath,
              family: 'voxcpm2',
              modelId: 'voxcpm2',
              task: 'clon',
              modelPath: voxCpm2.modelPath,
              backend: audio.zonosBackend,
              port: audio.zonosPort,
              voicesDirPath: voiceStore.dir,
              voxcpm2FastCache: Boolean(audio.voxcpm2FastCache),
              vramFreeMb: env?.gpu?.vramFreeMb,
              vramTotalMb: env?.gpu?.vramTotalMb,
              signal,
              waitTimeoutMs: Math.max(1000, remainingBudgetMs()),
            },
            async (baseUrl) => {
              usedEngine = 'voxcpm2_server';
              for (const chunk of chunks) {
                if (signal?.aborted) {
                  const abortErr = new Error('요청이 취소되었습니다.');
                  abortErr.name = 'AbortError';
                  throw abortErr;
                }
                const rem = remainingBudgetMs();
                if (rem <= 0) {
                  throw new Error('VoxCPM2 음성 합성 제한 시간을 초과했습니다.');
                }
                const payload = buildVoxCpm2SpeechPayload({
                  chunk,
                  voiceRefPath: paddedRefWavPath || undefined,
                  referenceText,
                  ...(referenceTextVerified !== undefined ? { referenceTextVerified } : {}),
                  styleDescription: paddedRefWavPath ? undefined : styleDescription,
                });
                const wav = await synthesizeQwen3TtsViaServer({
                  baseUrl,
                  payload,
                  signal,
                  timeoutMs: rem,
                });
                const check = validateVoxCpm2WavOutput(wav, chunk.length);
                if (!check.ok) {
                  throw new Error(`VoxCPM2 서버 비정상 출력 감지: ${check.reason}`);
                }
                chunkWavs.push(compressExcessiveWavSilence(wav));
              }
            }
          );
        } catch (serverErr) {
          if (signal?.aborted || isAbortError(serverErr, signal)) {
            throw serverErr;
          }
          const reason = serverErr instanceof Error ? serverErr.message : String(serverErr);
          const remForCli = remainingBudgetMs();
          if (!bins.cliPath || remForCli < QWEN3_TTS_MIN_CLI_FALLBACK_BUDGET_MS) {
            throw serverErr;
          }
          console.warn(`[audioRuntime] VoxCPM2 서버 합성 실패, audiocpp_cli로 폴백합니다: ${reason}`);
          chunkWavs.length = 0;
          usedEngine = 'voxcpm2_cli';
        }
      }

      if (chunkWavs.length === 0 && bins.cliPath) {
        usedEngine = 'voxcpm2_cli';
        for (let i = 0; i < chunks.length; i++) {
          if (signal?.aborted) {
            const abortErr = new Error('요청이 취소되었습니다.');
            abortErr.name = 'AbortError';
            throw abortErr;
          }
          const rem = remainingBudgetMs();
          if (rem < 1000) {
            throw new Error('VoxCPM2 CLI 합성 제한 시간을 초과했습니다.');
          }
          const wav = await synthesizeVoxCpm2ViaCli({
            cliBinaryPath: bins.cliPath,
            modelPath: voxCpm2.modelPath,
            backend: audio.zonosBackend,
            chunk: chunks[i],
            tmpDir,
            chunkIndex: i,
            voiceRefPath: paddedRefWavPath || undefined,
            referenceText,
            ...(referenceTextVerified !== undefined ? { referenceTextVerified } : {}),
            styleDescription: paddedRefWavPath ? undefined : styleDescription,
            fastCache: Boolean(audio.voxcpm2FastCache),
            vramFreeMb: env?.gpu?.vramFreeMb,
            vramTotalMb: env?.gpu?.vramTotalMb,
            signal,
            timeoutMs: rem,
          });
          const check = validateVoxCpm2WavOutput(wav, chunks[i].length);
          if (!check.ok) {
            throw new Error(`VoxCPM2 CLI 비정상 출력 감지: ${check.reason}`);
          }
          chunkWavs.push(compressExcessiveWavSilence(wav));
        }
      }

      const rawMerged =
        chunkWavs.length === 1
          ? chunkWavs[0]
          : mergeWavBuffersWithVariableSilence(chunkWavs, chunkGapsMs, VOXCPM2_TTS_SAMPLE_RATE);
      const compressed = compressExcessiveWavSilence(rawMerged);
      const adjusted = applySpeedAndPitchToWav(compressed, effectiveSpeed, effectivePitch);
      const normalized = ensure48kMonoWav(adjusted);

      return {
        ok: true,
        provider: 'voxcpm2_tts',
        engine: usedEngine,
        audioBase64: normalized.wav.toString('base64'),
        mimeType: 'audio/wav',
        chunksSynthesized: chunks.length,
      };
    }

    if (effectiveProvider === 'qwen3_tts_clone') {
      const bins = detectZonosBinaries(audio, serverCfg.runtime_dir);
      const qwenBase = detectQwen3TtsModel(serverCfg, 'base');
      if (!qwenBase.modelPath) {
        return {
          ok: false,
          statusCode: 400,
          provider: 'qwen3_tts_clone',
          message: 'Qwen3-TTS 1.7B 보이스 클로닝 모델이 설치되지 않았습니다.',
        };
      }

      let refWavPath = voiceEntry ? voiceStore.wavPath(voiceEntry.id) : '';
      if (refWavPath && !existsSync(refWavPath)) {
        refWavPath = '';
      }
      if (!refWavPath && hasExistingVoiceRefPath) {
        refWavPath = requestedVoiceRefPath;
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

      if (!refWavPath) {
        return {
          ok: false,
          statusCode: 404,
          provider: 'qwen3_tts_clone',
          message: '선택한 음성 레퍼런스를 PC 서버에서 찾을 수 없습니다.',
        };
      }

      const referenceText = (body.promptText || voiceEntry?.promptText || '').trim();
      const deadlineMs = Date.now() + QWEN3_TTS_TOTAL_TIMEOUT_MS;
      const remainingBudgetMs = () => deadlineMs - Date.now();
      const chunkWavs: Buffer[] = [];
      let usedEngine: 'qwen3_tts_server' | 'qwen3_tts_cli' = 'qwen3_tts_cli';

      if (bins.serverPath) {
        try {
          await withAudioCppServerLease(
            {
              serverBinaryPath: bins.serverPath,
              family: 'qwen3_tts',
              modelId: 'qwen3_tts_base',
              task: 'clon',
              modelPath: qwenBase.modelPath,
              backend: audio.zonosBackend,
              port: audio.zonosPort,
              voicesDirPath: voiceStore.dir,
              signal,
              waitTimeoutMs: Math.max(1000, remainingBudgetMs()),
            },
            async (baseUrl) => {
              usedEngine = 'qwen3_tts_server';
              for (const chunk of chunks) {
                if (signal?.aborted) {
                  const abortErr = new Error('요청이 취소되었습니다.');
                  abortErr.name = 'AbortError';
                  throw abortErr;
                }
                const rem = remainingBudgetMs();
                if (rem <= 0) {
                  throw new Error('Qwen3-TTS 음성 합성 제한 시간을 초과했습니다.');
                }
                const payload = buildQwen3TtsBaseSpeechPayload({
                  chunk,
                  voiceRefPath: refWavPath,
                  referenceText,
                  language,
                });
                const wav = await synthesizeQwen3TtsViaServer({
                  baseUrl,
                  payload,
                  signal,
                  timeoutMs: rem,
                });
                const check = validateQwen3TtsWavOutput(wav, chunk.length);
                if (!check.ok) {
                  throw new Error(`Qwen3-TTS 서버 비정상 출력 감지: ${check.reason}`);
                }
                chunkWavs.push(compressExcessiveWavSilence(wav));
              }
            }
          );
        } catch (serverErr) {
          if (signal?.aborted || isAbortError(serverErr, signal)) {
            throw serverErr;
          }
          const reason = serverErr instanceof Error ? serverErr.message : String(serverErr);
          const remForCli = remainingBudgetMs();
          if (!bins.cliPath) {
            console.warn(`[audioRuntime] Qwen3-TTS 서버 합성 실패 CLI 폴백 없음: ${reason}`);
            throw serverErr;
          }
          if (remForCli < QWEN3_TTS_MIN_CLI_FALLBACK_BUDGET_MS) {
            console.warn(`[audioRuntime] Qwen3-TTS 서버 합성 실패, 남은 제한 시간 부족으로 CLI 폴백 생략: ${reason}`);
            throw serverErr;
          }
          console.warn(`[audioRuntime] Qwen3-TTS 서버 합성 실패, audiocpp_cli로 폴백합니다: ${reason}`);
          chunkWavs.length = 0;
          usedEngine = 'qwen3_tts_cli';
        }
      }

      if (chunkWavs.length === 0 && bins.cliPath) {
        usedEngine = 'qwen3_tts_cli';
        for (let i = 0; i < chunks.length; i++) {
          if (signal?.aborted) {
            const abortErr = new Error('요청이 취소되었습니다.');
            abortErr.name = 'AbortError';
            throw abortErr;
          }
          const rem = remainingBudgetMs();
          if (rem < 1000) {
            throw new Error('Qwen3-TTS CLI 합성 제한 시간을 초과했습니다.');
          }
          const wav = await synthesizeQwen3TtsViaCli({
            cliBinaryPath: bins.cliPath,
            variant: 'base',
            modelPath: qwenBase.modelPath,
            backend: audio.zonosBackend,
            chunk: chunks[i],
            language,
            tmpDir,
            chunkIndex: i,
            voiceRefPath: refWavPath,
            referenceText,
            signal,
            timeoutMs: rem,
          });
          chunkWavs.push(compressExcessiveWavSilence(wav));
        }
      }

      const rawMerged =
        chunkWavs.length === 1
          ? chunkWavs[0]
          : mergeWavBuffersWithVariableSilence(chunkWavs, chunkGapsMs, QWEN3_TTS_SAMPLE_RATE);
      const compressed = compressExcessiveWavSilence(rawMerged);
      const adjusted = applySpeedAndPitchToWav(compressed, effectiveSpeed, effectivePitch);
      const normalized = ensure24kMonoWav(adjusted);

      return {
        ok: true,
        provider: 'qwen3_tts_clone',
        engine: usedEngine,
        audioBase64: normalized.wav.toString('base64'),
        mimeType: 'audio/wav',
        chunksSynthesized: chunks.length,
      };
    }

    if (effectiveProvider === 'zonos3_clone') {
      const zonosBins = detectZonosBinaries(audio, serverCfg.runtime_dir);
      const zonosModels = detectZonosModels(audio, serverCfg);
      let refWavPath = voiceEntry ? voiceStore.wavPath(voiceEntry.id) : '';
      let embPath = voiceEntry && voiceEntry.hasEmbedding ? voiceStore.embeddingPath(voiceEntry.id) : '';
      if (refWavPath && !existsSync(refWavPath)) {
        refWavPath = '';
      }
      if (!refWavPath && hasExistingVoiceRefPath) {
        refWavPath = requestedVoiceRefPath;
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

      if (!refWavPath && !embPath) {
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
          await withAudioCppServerLease(
            {
              serverBinaryPath: zonosBins.serverPath,
              family: 'zonos3',
              modelId: 'zonos3',
              task: 'clon',
              modelPath: zonosModels.backbonePath,
              backend: audio.zonosBackend,
              port: audio.zonosPort,
              voicesDirPath: voiceStore.dir,
              signal,
            },
            async (baseUrl) => {
              usedEngine = 'zonos3_server';
              for (const chunk of chunks) {
                if (signal?.aborted) {
                  const abortErr = new Error('요청이 취소되었습니다.');
                  abortErr.name = 'AbortError';
                  throw abortErr;
                }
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
            }
          );
        } catch (serverErr) {
          if (signal?.aborted || isAbortError(serverErr, signal)) {
            throw serverErr;
          }
          const reason = serverErr instanceof Error ? serverErr.message : String(serverErr);
          if (!zonosBins.cliPath) {
            console.warn(`[audioRuntime] ZONOS3-Mini 서버 합성 실패 CLI 폴백 없음: ${reason}`);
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
      const merged = pitchShiftWav(compressExcessiveWavSilence(rawMerged), effectivePitch);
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
      const merged = pitchShiftWav(compressExcessiveWavSilence(rawMerged), effectivePitch);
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
      let audioBase64 = extOut.audioBase64;
      if (Math.abs(effectivePitch - 1.0) > 0.02 && extOut.mimeType.toLowerCase().includes('wav')) {
        const shifted = pitchShiftWav(decodeBase64Payload(extOut.audioBase64), effectivePitch);
        audioBase64 = shifted.toString('base64');
      }
      return {
        ok: true,
        provider: 'external_clone_api',
        engine: 'external_clone_api',
        audioBase64,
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
        const wavOut = pitchShiftWav(readFileSync(outWav), effectivePitch);
        return {
          ok: true,
          provider: 'local_tts',
          engine: 'binary',
          audioBase64: wavOut.toString('base64'),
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
        const wavOut = pitchShiftWav(readFileSync(outWav), effectivePitch);
        return {
          ok: true,
          provider: 'local_tts',
          engine: 'windows_sapi',
          audioBase64: wavOut.toString('base64'),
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
    if (signal?.aborted || isAbortError(err, signal)) {
      return {
        ok: false,
        statusCode: 499,
        provider: effectiveProvider,
        message: '요청이 취소되었습니다.',
      };
    }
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
    skipAutoTranscribe?: boolean;
  }
) {
  const audioCfg = getEffectiveAudioConfig(serverCfg);
  const store = new VoiceBankStore();
  const audioBuffer = decodeBase64Payload(params.audioBase64);
  const language = params.language || 'ko';

  // 핫 임포트 경로에서는 동기 STT 및 레거시 ZONOS3 임베딩 추출을 분리해 즉시 반환합니다.
  const imported = await store.importVoice({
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
    language,
    runtimeDir: serverCfg.runtime_dir,
  });

  const voiceId = imported.entry.id;

  // 대본이 비어 있고 로컬 STT가 준비된 경우 비동기 백그라운드로 자동 전사를 보강합니다.
  if (!params.skipAutoTranscribe && !imported.entry.promptText.trim()) {
    const sttAvailable = getAudioStatus(serverCfg).stt.available;
    if (sttAvailable) {
      const wav16kPath = store.wav16kPath(voiceId);
      void (async () => {
        try {
          if (!existsSync(wav16kPath)) return;
          const wav16k = readFileSync(wav16kPath);
          const stt = await runLocalStt(serverCfg, {
            audioBase64: wav16k.toString('base64'),
            mimeType: 'audio/wav',
            language,
          });
          const transcribed = stt.ok && stt.text ? stt.text.trim() : '';
          if (!transcribed) return;
          const current = store.get(voiceId);
          if (current && !current.promptText.trim()) {
            store.update(voiceId, { promptText: transcribed });
          }
        } catch {
          /* 비동기 자동 전사 실패는 보이스 등록 결과에 영향을 주지 않음 */
        }
      })();
    }
  }

  // 레거시 ZONOS3 엔진이 실제로 선택·설치된 경우에만 비동기 백그라운드로 화자 임베딩을 캐시합니다.
  if (audioCfg.ttsProvider === 'zonos3_clone') {
    const zonosBins = detectZonosBinaries(audioCfg, serverCfg.runtime_dir);
    const zonosModels = detectZonosModels(audioCfg, serverCfg);
    if (zonosBins.cliPath && zonosModels.backbonePath && zonosModels.spkEncoderPath) {
      const wavPath = store.wavPath(voiceId);
      const embPath = store.embeddingPath(voiceId);
      void (async () => {
        try {
          if (!existsSync(wavPath) || !store.get(voiceId)) return;
          const ok = await extractZonosSpeakerEmbeddingWithCli({
            cliBinaryPath: zonosBins.cliPath,
            backboneModelPath: zonosModels.backbonePath,
            wavPath,
            targetEmbeddingPath: embPath,
            backend: 'cpu',
          });
          if (ok && !store.get(voiceId)) {
            rmSync(embPath, { force: true });
          }
        } catch {
          /* 비동기 임베딩 추출 실패 무시 */
        }
      })();
    }
  }

  return imported;
}

interface ElevenLabsVoiceSampleMeta {
  sample_id?: string;
  file_name?: string;
  mime_type?: string;
  size_bytes?: number;
  duration_secs?: number;
}

function selectPrioritizedElevenLabsSamples(
  samples: ElevenLabsVoiceSampleMeta[] | undefined,
  requestedSampleId?: string
): ElevenLabsVoiceSampleMeta[] {
  const valid = Array.isArray(samples)
    ? samples.filter((s): s is ElevenLabsVoiceSampleMeta & { sample_id: string } =>
        Boolean(s && typeof s.sample_id === 'string' && s.sample_id.trim().length > 0)
      )
    : [];

  const isLosslessSample = (s: ElevenLabsVoiceSampleMeta): number => {
    const name = String(s.file_name || '').toLowerCase();
    const mime = String(s.mime_type || '').toLowerCase();
    return name.endsWith('.wav') || name.endsWith('.flac') || mime.includes('wav') || mime.includes('flac') ? 1 : 0;
  };

  const sorted = [...valid].sort((a, b) => {
    const durA = typeof a.duration_secs === 'number' && Number.isFinite(a.duration_secs) ? a.duration_secs : -1;
    const durB = typeof b.duration_secs === 'number' && Number.isFinite(b.duration_secs) ? b.duration_secs : -1;
    if (durA !== durB) return durB - durA;
    const lossDiff = isLosslessSample(b) - isLosslessSample(a);
    if (lossDiff !== 0) return lossDiff;
    const sizeA = typeof a.size_bytes === 'number' && Number.isFinite(a.size_bytes) ? a.size_bytes : 0;
    const sizeB = typeof b.size_bytes === 'number' && Number.isFinite(b.size_bytes) ? b.size_bytes : 0;
    return sizeB - sizeA;
  });

  const reqId = (requestedSampleId || '').trim();
  if (!reqId) return sorted;

  const matched = sorted.find((s) => s.sample_id.trim() === reqId);
  const rest = sorted.filter((s) => s.sample_id.trim() !== reqId);
  return [matched ?? { sample_id: reqId }, ...rest];
}

export async function pullElevenLabsToVoiceBank(
  serverCfg: AudioServerCfg,
  params: {
    apiKey: string;
    historyItemId?: string;
    voiceId?: string;
    sampleId?: string;
    promptText?: string;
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
  const requestedSampleId = (params.sampleId || '').trim();
  if (!apiKey) {
    throw new Error('ElevenLabs API 키를 입력해 주세요.');
  }
  if (!historyItemId && !voiceId) {
    throw new Error('가져올 ElevenLabs History Item ID 또는 Voice ID를 입력해 주세요.');
  }

  let audioBuffer: Buffer | null = null;
  let mimeType = 'audio/mpeg';
  let fileName = 'elevenlabs.mp3';
  let promptText = (params.promptText || '').trim();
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
      throw new Error(`ElevenLabs 기록 조회 실패 HTTP ${metaRes.status}`);
    }
    const meta = (await metaRes.json()) as {
      text?: string;
      voice_name?: string;
      voice_id?: string;
    };
    if (!promptText && typeof meta.text === 'string') {
      promptText = meta.text.trim();
    }
    if (!resolvedName) resolvedName = (meta.voice_name || `ElevenLabs ${historyItemId.slice(0, 8)}`).trim();
    if (!resolvedVoiceId && typeof meta.voice_id === 'string') resolvedVoiceId = meta.voice_id;

    const audioRes = await fetchFn(`https://api.elevenlabs.io/v1/history/${safeId}/audio`, {
      method: 'GET',
      headers: { 'xi-api-key': apiKey },
      signal: AbortSignal.timeout(60_000),
    });
    if (!audioRes.ok) {
      throw new Error(`ElevenLabs 기록 오디오 내려받기 실패 HTTP ${audioRes.status}`);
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
      throw new Error(`ElevenLabs 보이스 조회 실패 HTTP ${voiceRes.status}`);
    }
    const meta = (await voiceRes.json()) as {
      name?: string;
      preview_url?: string;
      samples?: ElevenLabsVoiceSampleMeta[];
    };
    if (!resolvedName) resolvedName = (meta.name || `ElevenLabs ${voiceId.slice(0, 8)}`).trim();

    // 요청한 sampleId -> 원본 사용자 클론 샘플(긴/고음질 우선) -> preview_url 순으로 우선 다운로드합니다.
    const prioritizedSamples = selectPrioritizedElevenLabsSamples(meta.samples, requestedSampleId);
    const candidates: Array<{ url: string; needsAuth: boolean; fileNameHint?: string }> = [];
    for (const sample of prioritizedSamples) {
      if (!sample.sample_id) continue;
      candidates.push({
        url: `https://api.elevenlabs.io/v1/voices/${safeId}/samples/${encodeURIComponent(sample.sample_id.trim())}/audio`,
        needsAuth: true,
        fileNameHint: sample.file_name,
      });
    }
    const previewUrl = typeof meta.preview_url === 'string' ? meta.preview_url.trim() : '';
    if (previewUrl) {
      candidates.push({
        url: previewUrl,
        needsAuth: false,
      });
    }
    if (candidates.length === 0) {
      throw new Error('해당 ElevenLabs 보이스에 원본 샘플 또는 미리듣기 오디오가 없습니다.');
    }

    let lastStatus = 0;
    for (const candidate of candidates) {
      const audioRes = await fetchFn(candidate.url, {
        method: 'GET',
        headers: candidate.needsAuth ? { 'xi-api-key': apiKey } : {},
        signal: AbortSignal.timeout(60_000),
      });
      if (!audioRes.ok) {
        lastStatus = audioRes.status;
        continue;
      }
      mimeType = (audioRes.headers.get('content-type') || 'audio/mpeg').split(';')[0].trim();
      const hintExt = candidate.fileNameHint ? path.extname(candidate.fileNameHint).toLowerCase() : '';
      fileName = hintExt
        ? `${voiceId}${hintExt}`
        : mimeType.includes('wav')
          ? `${voiceId}.wav`
          : `${voiceId}.mp3`;
      audioBuffer = Buffer.from(await audioRes.arrayBuffer());
      break;
    }

    if (!audioBuffer) {
      throw new Error(`ElevenLabs 보이스 오디오 내려받기 실패 HTTP ${lastStatus || 400}`);
    }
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
