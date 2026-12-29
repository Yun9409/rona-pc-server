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
    assert.ok(Array.isArray(status.models) && status.models.length >= 5);

    const qwenBaseModel = status.models.find((m) => m.id === 'tts-qwen3-1.7b-base');
    assert.ok(qwenBaseModel, 'Qwen3-TTS 1.7B 보이스 클로닝 모델 항목이 포함되어야 합니다.');
    assert.ok(qwenBaseModel.path.includes('Qwen3-TTS-1.7B-Base'));
    assert.equal(qwenBaseModel.hiddenInUi, false);
    assert.ok(['running', 'ready', 'not_installed'].includes(qwenBaseModel.status));
    assert.equal(typeof qwenBaseModel.sizeBytes, 'number');

    const mainVisibleModels = status.models.filter((m) => !m.hiddenInUi && m.category !== 'runtime');
    assert.deepEqual(
      mainVisibleModels.map((m) => m.id),
      ['tts-voxcpm2-q8', 'tts-qwen3-1.7b-base', 'stt-qwen3-asr-0.6b', 'stt-whisper-ko-turbo']
    );

    const catalog = getAudioCatalog(cfg);
    assert.equal(catalog.ok, true);
    for (const art of catalog.artifacts) {
      assert.equal(typeof art.sizeBytes, 'number');
      assert.ok(typeof art.targetPath === 'string' && art.targetPath.length > 0);
    }
  });

  it('buildOptimalPcAudioConfigForInstalledArtifacts가 모델 설치 완료 시 PC 최적 TTS·STT 설정을 자동 적용한다', () => {
    const cfg = defaultConfig();
    const afterQwenBase = buildOptimalPcAudioConfigForInstalledArtifacts(
      cfg.audio,
      ['runtime-audiocpp', 'tts-qwen3-1.7b-base'],
      cfg
    );
    assert.equal(afterQwenBase.ttsProvider, 'qwen3_tts_clone');
    assert.equal(afterQwenBase.koreanTextNormalize, true);

    const afterVoiceDesign = buildOptimalPcAudioConfigForInstalledArtifacts(
      { ...cfg.audio, ttsProvider: 'browser_fallback' },
      ['runtime-audiocpp', 'tts-qwen3-1.7b-voicedesign'],
      cfg
    );
    assert.equal(afterVoiceDesign.ttsProvider, 'qwen3_tts_clone');

    const afterStt = buildOptimalPcAudioConfigForInstalledArtifacts(
      cfg.audio,
      ['stt-qwen3-asr-0.6b'],
      cfg
    );
    assert.equal(afterStt.sttProvider, 'qwen3_asr_local');
  });

  it('comfyui_models_root/audio 아래 Qwen3-TTS 1.7B Base 모델 설치를 상태와 카탈로그가 모두 인식한다', () => {
    const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'rona-audio-scan-'));
    try {
      const qwenDir = path.join(tmpRoot, 'audio', 'Qwen3-TTS-1.7B-Base');
      fs.mkdirSync(qwenDir, { recursive: true });
      fs.writeFileSync(path.join(qwenDir, 'qwen3-tts-12hz-1.7b-base-q8_0_v2.gguf'), Buffer.alloc(16, 1));

      const cfg = { ...defaultConfig(), comfyui_models_root: tmpRoot };
      const status = getAudioStatus(cfg);
      const catalog = getAudioCatalog(cfg);

      const stModel = status.models.find((m) => m.id === 'tts-qwen3-1.7b-base');
      const catArt = catalog.artifacts.find((a) => a.id === 'tts-qwen3-1.7b-base');
      assert.ok(stModel);
      assert.ok(catArt);
      assert.equal(stModel.installed, true);
      assert.equal(catArt.installed, true);
      assert.equal(path.resolve(stModel.path), path.resolve(qwenDir));
      assert.equal(path.resolve(catArt.targetPath), path.resolve(qwenDir));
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
