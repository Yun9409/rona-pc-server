import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { describe, it } from 'node:test';
import {
  VoiceBankStore,
  buildOptimalPcAudioConfigForInstalledArtifacts,
  defaultConfig,
  encodeWav16BitMono,
  getAudioCatalog,
  getAudioStatus,
} from '../dist/lib.mjs';

describe('PC 음성 실행 환경 및 모델 메타데이터 API 검증', () => {
  it('getAudioStatus가 PC GPU/CUDA/CPU 장치 정보와 음성 모델 목록·보이스 폴더 경로를 반환한다', () => {
    const cfg = defaultConfig();
    const status = getAudioStatus(cfg, {
      gpu: {
        backend: 'cuda',
        deviceName: 'NVIDIA GeForce RTX 4090',
        vramTotalMb: 24576,
        vramUsedMb: 4096,
        vramFreeMb: 20480,
      },
      cpu: {
        model: 'AMD Ryzen 9 7950X',
        logicalCores: 32,
      },
      cuda: {
        source: 'bundled',
        version: '12.8',
        path: 'C:\\cuda',
      },
    });

    assert.equal(status.ok, true);
    assert.equal(status.device.gpuBackend, 'cuda');
    assert.equal(status.device.gpuDeviceName, 'NVIDIA GeForce RTX 4090');
    assert.equal(status.device.vramTotalMb, 24576);
    assert.equal(status.device.cudaVersion, '12.8');
    assert.equal(status.device.cpuModel, 'AMD Ryzen 9 7950X');
    assert.equal(status.device.cpuCores, 32);
    assert.equal(status.zonosBackend, cfg.audio.zonosBackend);
    assert.ok(typeof status.voiceBankDir === 'string' && status.voiceBankDir.length > 0);
    assert.ok(Array.isArray(status.models) && status.models.length >= 6);

    const zonosModel = status.models.find((m) => m.id === 'tts-zonos3-mini');
    assert.ok(zonosModel, 'ZONOS3-Mini 모델 항목이 포함되어야 합니다.');
    assert.ok(zonosModel.path.includes('ZONOS3-Mini-GGUF'));
    assert.ok(['running', 'ready', 'not_installed'].includes(zonosModel.status));
    assert.equal(typeof zonosModel.sizeBytes, 'number');

    const catalog = getAudioCatalog(cfg);
    assert.equal(catalog.ok, true);
    for (const art of catalog.artifacts) {
      assert.equal(typeof art.sizeBytes, 'number');
      assert.ok(typeof art.targetPath === 'string' && art.targetPath.length > 0);
    }
  });

  it('buildOptimalPcAudioConfigForInstalledArtifacts가 모델 설치 완료 시 PC 최적 TTS·STT·VAD 설정을 자동 적용한다', () => {
    const cfg = defaultConfig();
    const afterZonos = buildOptimalPcAudioConfigForInstalledArtifacts(
      cfg.audio,
      ['runtime-audiocpp', 'tts-zonos3-mini'],
      cfg
    );
    assert.equal(afterZonos.ttsProvider, 'zonos3_clone');
    assert.equal(afterZonos.koreanTextNormalize, true);

    const afterSupertonic = buildOptimalPcAudioConfigForInstalledArtifacts(
      { ...cfg.audio, ttsProvider: 'browser_fallback', supertonicSteps: 6 },
      ['runtime-sherpa-onnx', 'tts-supertonic3-ko'],
      cfg
    );
    assert.equal(afterSupertonic.ttsProvider, 'supertonic3_ko');
    assert.equal(afterSupertonic.supertonicSteps, 8);

    const afterSttVad = buildOptimalPcAudioConfigForInstalledArtifacts(
      cfg.audio,
      ['stt-qwen3-asr-0.6b', 'vad-silero'],
      cfg
    );
    assert.equal(afterSttVad.sttProvider, 'qwen3_asr_local');
    assert.ok(afterSttVad.sileroVadModelPath.includes('silero_vad.onnx'));
  });

  it('comfyui_models_root/audio 아래 ZONOS3-Mini 모델 설치를 상태와 카탈로그가 모두 인식한다', () => {
    const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'rona-audio-scan-'));
    try {
      const zonosDir = path.join(tmpRoot, 'audio', 'ZONOS3-Mini-GGUF');
      fs.mkdirSync(zonosDir, { recursive: true });
      fs.writeFileSync(path.join(zonosDir, 'backbone-ptq.gguf'), Buffer.alloc(16, 1));
      fs.writeFileSync(path.join(zonosDir, 'zac-keep2.gguf'), Buffer.alloc(16, 1));
      fs.writeFileSync(path.join(zonosDir, 'spk-encoder.gguf'), Buffer.alloc(16, 1));

      const cfg = { ...defaultConfig(), comfyui_models_root: tmpRoot };
      const status = getAudioStatus(cfg);
      const catalog = getAudioCatalog(cfg);

      const stModel = status.models.find((m) => m.id === 'tts-zonos3-mini');
      const catArt = catalog.artifacts.find((a) => a.id === 'tts-zonos3-mini');
      assert.ok(stModel);
      assert.ok(catArt);
      assert.equal(stModel.installed, true);
      assert.equal(catArt.installed, true);
      assert.equal(path.resolve(stModel.path), path.resolve(zonosDir));
      assert.equal(path.resolve(catArt.targetPath), path.resolve(zonosDir));
    } finally {
      fs.rmSync(tmpRoot, { recursive: true, force: true });
    }
  });

  it('index.json이 없는 보이스 폴더의 유효한 .wav 파일을 자동 복구하고 .16k.wav는 제외한다', () => {
    const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'rona-voice-recover-'));
    try {
      const voicesDir = path.join(tmpRoot, 'voices');
      fs.mkdirSync(voicesDir, { recursive: true });
      const samples = new Float32Array(44100);
      for (let i = 0; i < samples.length; i += 1) {
        samples[i] = Math.sin((2 * Math.PI * 440 * i) / 44100) * 0.25;
      }
      const wavBuf = encodeWav16BitMono(samples, 44100);
      fs.writeFileSync(path.join(voicesDir, 'alice_sample.wav'), wavBuf);
      fs.writeFileSync(path.join(voicesDir, 'alice_sample.16k.wav'), wavBuf);

      const store = new VoiceBankStore(tmpRoot);
      const entries = store.list();
      assert.equal(entries.length, 1);
      assert.equal(entries[0].id, 'alice_sample');
      assert.equal(entries[0].sampleRate, 44100);
      assert.ok(entries[0].durationSec >= 0.9 && entries[0].durationSec <= 1.1);
      assert.equal(fs.existsSync(path.join(voicesDir, 'index.json')), true);
    } finally {
      fs.rmSync(tmpRoot, { recursive: true, force: true });
    }
  });
});
