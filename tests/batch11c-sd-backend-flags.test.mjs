import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import {
  buildSdArgs,
  defaultSdPreset,
  parseHelpFlags,
  recommendedSdPreset,
} from '../dist/lib.mjs';

const CPU_SAMPLE = {
  model: 'Intel Core Ultra 7 265K',
  logicalCores: 20,
  performanceCores: 8,
  efficiencyCores: 12,
  hybrid: true,
  recommendedThreads: 8,
  recommendedThreadsBatch: 14,
  totalRamMb: 32768,
};

function makeProbe(helpText) {
  return { flags: parseHelpFlags(helpText), text: helpText, ok: true };
}

describe('Batch 11-C: SD --backend / --params-backend migration, legacy fallback, and 8GB GPU diagnostics', () => {
  const modernHelp = [
    '--listen-ip IP',
    '--listen-port PORT',
    '--diffusion-model PATH',
    '--backend EXPR',
    '--params-backend EXPR',
    '--clip-on-cpu',
    '--vae-on-cpu',
    '--offload-to-cpu',
    '--attn-type TYPE',
    '--threads N',
  ].join('\n');

  const legacyHelp = [
    '--listen-ip IP',
    '--listen-port PORT',
    '--diffusion-model PATH',
    '--clip-on-cpu',
    '--vae-on-cpu',
    '--offload-to-cpu',
    '--attn-type TYPE',
    '--threads N',
  ].join('\n');

  it('1. Modern sd-server probe emits combined --backend te=cpu,vae=cpu and --params-backend *=cpu without deprecated flags', () => {
    const built = buildSdArgs({
      host: '127.0.0.1',
      port: 8188,
      diffusionModelPath: 'C:\\models\\dit.gguf',
      gpu: { backend: 'cuda', deviceName: 'GTX 1650', computeCap: '7.5', smArch: 'sm_75', vramTotalMb: 4096, vramFreeMb: 3500 },
      preset: { ...defaultSdPreset(), offload_to_cpu: true, clip_on_cpu: true, vae_on_cpu: true },
      probe: makeProbe(modernHelp),
      cpu: CPU_SAMPLE,
    });

    const backendIdx = built.args.indexOf('--backend');
    const paramsBackendIdx = built.args.indexOf('--params-backend');
    assert.ok(backendIdx >= 0, 'modern binary should receive --backend');
    assert.equal(built.args[backendIdx + 1], 'te=cpu,vae=cpu');
    assert.ok(paramsBackendIdx >= 0, 'modern binary should receive --params-backend');
    assert.equal(built.args[paramsBackendIdx + 1], '*=cpu');

    assert.equal(built.args.includes('--clip-on-cpu'), false);
    assert.equal(built.args.includes('--vae-on-cpu'), false);
    assert.equal(built.args.includes('--offload-to-cpu'), false);
    assert.equal(built.args.filter((a) => a === '--backend').length, 1);
    assert.equal(built.args.filter((a) => a === '--params-backend').length, 1);
  });

  it('2. Legacy sd-server probe without --backend/--params-backend safely falls back to legacy CPU flags', () => {
    const built = buildSdArgs({
      host: '127.0.0.1',
      port: 8188,
      diffusionModelPath: 'C:\\models\\dit.gguf',
      gpu: { backend: 'cuda', deviceName: 'GTX 1650', computeCap: '7.5', smArch: 'sm_75', vramTotalMb: 4096, vramFreeMb: 3500 },
      preset: { ...defaultSdPreset(), offload_to_cpu: true, clip_on_cpu: true, vae_on_cpu: true },
      probe: makeProbe(legacyHelp),
      cpu: CPU_SAMPLE,
    });

    assert.equal(built.args.includes('--backend'), false);
    assert.equal(built.args.includes('--params-backend'), false);
    assert.equal(built.args.includes('--offload-to-cpu'), true);
    assert.equal(built.args.includes('--clip-on-cpu'), true);
    assert.equal(built.args.includes('--vae-on-cpu'), true);
  });

  it('3. 8GB GPU keeps --vae-on-cpu auto-unlock, preserves --auto-fit by skipping --params-backend *=cpu, switches TE to --backend te=cpu with 2048 MiB safety margin, and avoids duplicate flags', () => {
    const sdLogs = [];
    const built = buildSdArgs({
      host: '127.0.0.1',
      port: 8188,
      diffusionModelPath: 'C:\\models\\flux.gguf',
      gpu: { backend: 'cuda', deviceName: 'RTX 4060', computeCap: '8.9', smArch: 'sm_89', vramTotalMb: 8192, vramFreeMb: 4800 },
      textEncoderBytes: 4.5 * 1024 * 1024 * 1024,
      preset: { ...defaultSdPreset(), offload_to_cpu: true, clip_on_cpu: false, vae_on_cpu: true },
      probe: makeProbe(modernHelp),
      cpu: CPU_SAMPLE,
      logger: (msg) => sdLogs.push(msg),
    });

    const backendIdx = built.args.indexOf('--backend');
    assert.ok(backendIdx >= 0);
    assert.equal(built.args[backendIdx + 1], 'te=cpu', 'VAE auto-unlock must keep vae=cpu off on 8GB GPU');
    assert.equal(built.args.includes('--vae-on-cpu'), false);
    assert.equal(
      built.args.includes('--params-backend'),
      false,
      '8GB GPU must not emit --params-backend *=cpu by default so --auto-fit remains active'
    );
    assert.ok(built.warnings.some((w) => w.includes('--vae-on-cpu')));
    assert.ok(built.warnings.some((w) => w.includes('--auto-fit')));

    const diagWarning = built.warnings.find((w) => w.includes('effectiveFreeVramMb=') && w.includes('teMb=') && w.includes('teSafetyMarginMb='));
    assert.ok(diagWarning, 'sdArgs warning must report effectiveFreeVramMb, teMb, teSafetyMarginMb');
    assert.match(diagWarning, /effectiveFreeVramMb=4800/);
    assert.match(diagWarning, /teMb=4608/);
    assert.match(diagWarning, /teSafetyMarginMb=2048/);
    assert.equal(sdLogs.length, 1);

    // Extra args deduplication: merging into existing --backend and skipping duplicate --params-backend
    const deduped = buildSdArgs({
      host: '127.0.0.1',
      port: 8188,
      diffusionModelPath: 'C:\\models\\flux.gguf',
      gpu: { backend: 'cuda', deviceName: 'RTX 4060', computeCap: '8.9', smArch: 'sm_89', vramTotalMb: 8192, vramFreeMb: 4800 },
      textEncoderBytes: 4.5 * 1024 * 1024 * 1024,
      preset: {
        ...defaultSdPreset(),
        offload_to_cpu: true,
        clip_on_cpu: true,
        vae_on_cpu: false,
        extra_args: '--backend diffusion=cuda --params-backend *=cpu',
      },
      probe: makeProbe(modernHelp),
      cpu: CPU_SAMPLE,
    });
    assert.equal(deduped.args.filter((a) => a === '--backend').length, 1);
    assert.equal(deduped.args[deduped.args.indexOf('--backend') + 1], 'diffusion=cuda,te=cpu');
    assert.equal(deduped.args.filter((a) => a === '--params-backend').length, 1);
    assert.equal(deduped.args.includes('--offload-to-cpu'), false);
    assert.equal(deduped.args.includes('--clip-on-cpu'), false);
  });

  it('4. gpu.ts recommendedSdPreset logs effectiveFreeVramMb, teMb, teSafetyMarginMb (2048 MiB) when 8GB GPU auto-switches te=cpu and keeps offload_to_cpu=false + vae_tiling=true', () => {
    const gpuLogs = [];
    const tightPreset = recommendedSdPreset(
      CPU_SAMPLE,
      { backend: 'cuda', vramTotalMb: 8192, vramFreeMb: 4800 },
      { estimatedTextEncoderBytes: 4.5 * 1024 * 1024 * 1024, logger: (m) => gpuLogs.push(m) }
    );
    assert.equal(tightPreset.clip_on_cpu, true);
    assert.equal(tightPreset.vae_on_cpu, false);
    assert.equal(tightPreset.offload_to_cpu, false);
    assert.equal(tightPreset.vae_tiling, true);
    assert.equal(gpuLogs.length, 1);
    assert.match(gpuLogs[0], /te=cpu/);
    assert.match(gpuLogs[0], /effectiveFreeVramMb=4800/);
    assert.match(gpuLogs[0], /teMb=4608/);
    assert.match(gpuLogs[0], /teSafetyMarginMb=2048/);

    const fitsLogs = [];
    const fitsPreset = recommendedSdPreset(
      CPU_SAMPLE,
      { backend: 'cuda', vramTotalMb: 8192, vramFreeMb: 7000 },
      { estimatedTextEncoderBytes: 4.2 * 1024 * 1024 * 1024, logger: (m) => fitsLogs.push(m) }
    );
    assert.equal(fitsPreset.clip_on_cpu, false);
    assert.equal(fitsPreset.offload_to_cpu, false);
    assert.equal(fitsPreset.vae_tiling, true);
    assert.equal(fitsLogs.length, 0);
  });
});
