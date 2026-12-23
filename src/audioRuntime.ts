import { execFile } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { promisify } from 'node:util';
import type { AudioConfig, ServerConfig } from './types';

const execFileAsync = promisify(execFile);

export interface AudioRuntimeStatus {
  ok: true;
  stt: {
    provider: 'whisper_local' | 'browser_fallback';
    available: boolean;
    binaryPath: string;
    modelPath: string;
    fallback: 'browser' | null;
    message: string;
  };
  tts: {
    provider: 'local_tts' | 'browser_fallback';
    available: boolean;
    engine: 'binary' | 'windows_sapi' | 'browser_fallback';
    binaryPath: string;
    voice: string;
    fallback: 'browser' | null;
    message: string;
  };
}

export interface SttRequestBody {
  audioBase64?: string;
  mimeType?: string;
  language?: string;
}

export interface SttResponse {
  ok: boolean;
  provider: 'whisper_local' | 'browser_fallback';
  text?: string;
  fallback?: 'browser';
  message?: string;
}

export interface TtsRequestBody {
  text?: string;
  voice?: string;
  rate?: number;
}

export interface TtsResponse {
  ok: boolean;
  provider: 'local_tts' | 'browser_fallback';
  engine?: 'binary' | 'windows_sapi' | 'browser_fallback';
  audioBase64?: string;
  mimeType?: string;
  fallback?: 'browser';
  message?: string;
}

function findFirstExisting(candidates: string[]): string {
  for (const c of candidates) {
    if (c && existsSync(c)) return c;
  }
  return '';
}

function detectWhisperBinary(cfg: AudioConfig, runtimeDir: string): string {
  const exe = process.platform === 'win32' ? '.exe' : '';
  const candidates = [
    cfg.whisperBinaryPath,
    path.join(runtimeDir, `whisper-cli${exe}`),
    path.join(runtimeDir, 'whisper', `whisper-cli${exe}`),
    path.join(runtimeDir, `whisper-server${exe}`),
    path.join(runtimeDir, `main${exe}`),
  ];
  return findFirstExisting(candidates);
}

function detectTtsBinary(cfg: AudioConfig, runtimeDir: string): string {
  const exe = process.platform === 'win32' ? '.exe' : '';
  const candidates = [
    cfg.ttsBinaryPath,
    path.join(runtimeDir, 'piper', `piper${exe}`),
    path.join(runtimeDir, `piper${exe}`),
    path.join(runtimeDir, 'sherpa-onnx', `sherpa-onnx-offline-tts${exe}`),
    path.join(runtimeDir, `sherpa-onnx-offline-tts${exe}`),
  ];
  return findFirstExisting(candidates);
}

export function getAudioStatus(serverCfg: Pick<ServerConfig, 'audio' | 'runtime_dir'>): AudioRuntimeStatus {
  const audio: AudioConfig = serverCfg.audio ?? {
    sttProvider: 'browser_fallback',
    whisperBinaryPath: '',
    whisperModelPath: '',
    ttsProvider: 'browser_fallback',
    ttsBinaryPath: '',
    ttsVoice: '',
  };
  const whisperBin = detectWhisperBinary(audio, serverCfg.runtime_dir);
  const whisperModel = audio.whisperModelPath && existsSync(audio.whisperModelPath) ? audio.whisperModelPath : '';
  const sttAvailable = Boolean(whisperBin && whisperModel);

  const ttsBin = detectTtsBinary(audio, serverCfg.runtime_dir);
  const windowsSapiAvailable = process.platform === 'win32' && audio.ttsProvider === 'local_tts';
  const ttsEngine: 'binary' | 'windows_sapi' | 'browser_fallback' = ttsBin
    ? 'binary'
    : windowsSapiAvailable
      ? 'windows_sapi'
      : 'browser_fallback';
  const ttsAvailable = ttsEngine !== 'browser_fallback';

  return {
    ok: true,
    stt: {
      provider: sttAvailable && audio.sttProvider === 'whisper_local' ? 'whisper_local' : 'browser_fallback',
      available: sttAvailable,
      binaryPath: whisperBin,
      modelPath: whisperModel,
      fallback: sttAvailable ? null : 'browser',
      message: sttAvailable
        ? '로컬 Whisper 음성 인식 바이너리가 준비되었습니다.'
        : '로컬 Whisper 바이너리 또는 모델이 설정되지 않아 브라우저 Web Speech API 폴백을 사용합니다.',
    },
    tts: {
      provider: ttsAvailable && audio.ttsProvider === 'local_tts' ? 'local_tts' : 'browser_fallback',
      available: ttsAvailable,
      engine: ttsEngine,
      binaryPath: ttsBin,
      voice: audio.ttsVoice || '',
      fallback: ttsAvailable ? null : 'browser',
      message:
        ttsEngine === 'binary'
          ? '로컬 TTS 바이너리가 준비되었습니다.'
          : ttsEngine === 'windows_sapi'
            ? 'Windows 내장 음성 합성(SAPI)을 사용합니다.'
            : '로컬 TTS 미설정 상태여서 브라우저 Web Speech API 폴백을 사용합니다.',
    },
  };
}

export async function runLocalStt(
  serverCfg: Pick<ServerConfig, 'audio' | 'runtime_dir'>,
  body: SttRequestBody
): Promise<SttResponse> {
  const status = getAudioStatus(serverCfg);
  if (!status.stt.available || status.stt.provider !== 'whisper_local') {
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
      provider: 'whisper_local',
      message: '인식할 오디오 데이터(audioBase64)가 비어 있습니다.',
    };
  }
  const commaIdx = rawAudio.indexOf(',');
  const b64 = commaIdx >= 0 ? rawAudio.slice(commaIdx + 1) : rawAudio;
  const tmpDir = mkdtempSync(path.join(os.tmpdir(), 'rona-stt-'));
  try {
    const ext = (body.mimeType || '').includes('wav') ? '.wav' : '.webm';
    const inFile = path.join(tmpDir, `input${ext}`);
    const outPrefix = path.join(tmpDir, 'transcript');
    writeFileSync(inFile, Buffer.from(b64, 'base64'));
    const args = ['-m', status.stt.modelPath, '-f', inFile, '-otxt', '-of', outPrefix, '--no-timestamps'];
    if (body.language && /^[a-z]{2,5}$/i.test(body.language.trim())) {
      args.push('-l', body.language.trim());
    }
    const { stdout } = await execFileAsync(status.stt.binaryPath, args, {
      timeout: 60_000,
      windowsHide: true,
      maxBuffer: 4 * 1024 * 1024,
    });
    const txtFile = `${outPrefix}.txt`;
    const text = existsSync(txtFile) ? readFileSync(txtFile, 'utf8').trim() : stdout.trim();
    return {
      ok: true,
      provider: 'whisper_local',
      text,
    };
  } catch (err) {
    return {
      ok: true,
      provider: 'browser_fallback',
      fallback: 'browser',
      message: `로컬 Whisper 실행 실패로 브라우저 폴백을 안내합니다: ${err instanceof Error ? err.message : String(err)}`,
    };
  } finally {
    rmSync(tmpDir, { recursive: true, force: true });
  }
}

export async function runLocalTts(
  serverCfg: Pick<ServerConfig, 'audio' | 'runtime_dir'>,
  body: TtsRequestBody
): Promise<TtsResponse> {
  const text = (body.text || '').trim();
  if (!text) {
    return {
      ok: false,
      provider: 'browser_fallback',
      message: '합성할 텍스트가 비어 있습니다.',
    };
  }
  const status = getAudioStatus(serverCfg);
  if (!status.tts.available || status.tts.provider !== 'local_tts') {
    return {
      ok: true,
      provider: 'browser_fallback',
      engine: 'browser_fallback',
      fallback: 'browser',
      message: status.tts.message,
    };
  }

  const tmpDir = mkdtempSync(path.join(os.tmpdir(), 'rona-tts-'));
  try {
    const outWav = path.join(tmpDir, 'speech.wav');
    if (status.tts.engine === 'binary' && status.tts.binaryPath) {
      const args = ['--output_file', outWav];
      if (body.voice || status.tts.voice) {
        args.push('--model', (body.voice || status.tts.voice).trim());
      }
      await new Promise<void>((resolve, reject) => {
        const child = execFile(
          status.tts.binaryPath,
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
        };
      }
    } else if (status.tts.engine === 'windows_sapi' && process.platform === 'win32') {
      const voice = (body.voice || status.tts.voice || '').trim();
      const rate = typeof body.rate === 'number' && Number.isFinite(body.rate) ? Math.max(-10, Math.min(10, Math.round(body.rate))) : 0;
      const textFile = path.join(tmpDir, 'input.txt');
      writeFileSync(textFile, text, 'utf8');
      const psScript = [
        'Add-Type -AssemblyName System.Speech;',
        '$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;',
        voice ? `try { $s.SelectVoice($env:RONA_TTS_VOICE) } catch {};` : '',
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
