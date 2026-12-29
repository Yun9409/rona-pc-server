import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  buildSdArgs,
  defaultLlmPreset,
  defaultSdPreset,
  parseHelpFlags,
  planLlamaMoeGpuCache,
  resolveEffectiveSdBatchedCfg,
  resolveLlmEngineForModel,
} from '../dist/lib.mjs';

function flagValue(args, flag) {
  const idx = args.indexOf(flag);
  return idx >= 0 && idx + 1 < args.length ? args[idx + 1] : null;
}

describe('Batch 10 Step 2 PC Speed Optimizations with Safety Guardrails (OPT-01, OPT-02, OPT-08)', () => {
  const moeProbe = {
    ok: true,
    flags: new Set(['--moe-cache-mib', '--cpu-moe', '--fit']),
    text: '--moe-cache-mib --cpu-moe --fit',
  };

  it('OPT-01: raises Llama batch/ubatch ceiling only when totalVramMb > 12288 and free VRAM margin is ample', () => {
    const basePreset = { ...defaultLlmPreset(), batch_size: 2048, ubatch_size: 512, ctx_size: 8192 };

    // 8GB & 12GB boundary -> strictly capped to 512 / 256 to protect --moe-cache-mib and prevent WDDM spill
    for (const vramMb of [8188, 12288]) {
      const tightPlan = planLlamaMoeGpuCache({
        preset: basePreset,
        probe: moeProbe,
        isMoeModel: true,
        modelSizeBytes: 18 * 1024 * 1024 * 1024,
        gpuVramTotalMb: vramMb,
        gpuVramFreeMb: vramMb - 500,
      });
      assert.equal(tightPlan.enabled, true);
      assert.equal(tightPlan.batchSize, 512, `VRAM=${vramMb} must cap batchSize at 512`);
      assert.equal(tightPlan.ubatchSize, 256, `VRAM=${vramMb} must cap ubatchSize at 256`);
    }

    // 16GB GPU with ample free VRAM -> raises batch/ubatch ceiling above 512/256
    const plan16Roomy = planLlamaMoeGpuCache({
      preset: basePreset,
      probe: moeProbe,
      isMoeModel: true,
      modelSizeBytes: 24 * 1024 * 1024 * 1024,
      gpuVramTotalMb: 16384,
      gpuVramFreeMb: 15200,
    });
    assert.equal(plan16Roomy.enabled, true);
    assert.equal(plan16Roomy.batchSize, 2048);
    assert.equal(plan16Roomy.ubatchSize, 512);

    // 16GB GPU under background VRAM pressure (low free VRAM -> baseRawBudget < 3072) -> stays conservative 512/256
    const plan16TightFree = planLlamaMoeGpuCache({
      preset: basePreset,
      probe: moeProbe,
      isMoeModel: true,
      modelSizeBytes: 24 * 1024 * 1024 * 1024,
      gpuVramTotalMb: 16384,
      gpuVramFreeMb: 5200,
    });
    assert.equal(plan16TightFree.enabled, true);
    assert.equal(plan16TightFree.batchSize, 512);
    assert.equal(plan16TightFree.ubatchSize, 256);

    // 24GB GPU with ample free VRAM -> raises ubatch to 1024
    const plan24Roomy = planLlamaMoeGpuCache({
      preset: basePreset,
      probe: moeProbe,
      isMoeModel: true,
      modelSizeBytes: 34 * 1024 * 1024 * 1024,
      gpuVramTotalMb: 24576,
      gpuVramFreeMb: 23000,
    });
    assert.equal(plan24Roomy.enabled, true);
    assert.equal(plan24Roomy.batchSize, 2048);
    assert.equal(plan24Roomy.ubatchSize, 1024);
  });

  it('OPT-02: expands llama --cpu-moe routing to 16GB~24GB GPUs only when modelBytes <= hostTotalRamMb * 0.78', () => {
    const moeModel = {
      filename: 'Qwen-35B-A3B-MoE.gguf',
      displayName: 'Qwen-35B-A3B-MoE',
      absolutePath: '/models/Qwen-35B-A3B-MoE.gguf',
      gguf: { isMoe: true, architecture: 'qwen', expertCount: 128, expertUsedCount: 8, detectionSource: 'gguf_metadata' },
    };

    const ram64Mb = 65536;
    const ram64LimitBytes = Math.floor(ram64Mb * 1024 * 1024 * 0.78);

    // 16GB GPU + 64GB RAM + 28GB MoE (within 78% RAM) -> llama --cpu-moe fast path
    const res16Fits = resolveLlmEngineForModel({
      mode: 'auto',
      model: moeModel,
      bmoeAvailable: true,
      gpuVramTotalMb: 16384,
      hostTotalRamMb: ram64Mb,
      modelSizeBytes: 28 * 1024 * 1024 * 1024,
      llamaSupportsMoeCache: true,
    });
    assert.equal(res16Fits.activeEngine, 'llama');

    // 24GB GPU + 64GB RAM + exact 78% boundary -> llama
    const res24AtBoundary = resolveLlmEngineForModel({
      mode: 'auto',
      model: moeModel,
      bmoeAvailable: true,
      gpuVramTotalMb: 24576,
      hostTotalRamMb: ram64Mb,
      modelSizeBytes: ram64LimitBytes,
      llamaSupportsMoeCache: true,
    });
    assert.equal(res24AtBoundary.activeEngine, 'llama');

    // 24GB GPU + 64GB RAM + exceeds 78% RAM by 10 MiB -> stays on bmoe --row-stream
    const res24ExceedsRam = resolveLlmEngineForModel({
      mode: 'auto',
      model: moeModel,
      bmoeAvailable: true,
      gpuVramTotalMb: 24576,
      hostTotalRamMb: ram64Mb,
      modelSizeBytes: ram64LimitBytes + 10 * 1024 * 1024,
      llamaSupportsMoeCache: true,
    });
    assert.equal(res24ExceedsRam.activeEngine, 'bmoe');
  });

  it('OPT-08: enables PC SD --batched-cfg on only when cfgScale > 1.0, VRAM >= 12GB, non-offload, and not OOM-fallback', () => {
    const help = '--listen-ip --listen-port -m --batched-cfg --offload-to-cpu';
    const probe = { flags: parseHelpFlags(help), text: help, ok: true };
    const basePreset = { ...defaultSdPreset(), batched_cfg: 'off', offload_to_cpu: false };
    const gpu12 = { backend: 'cuda', deviceName: 'RTX 4070 12GB', computeCap: '8.9', smArch: 'SM89', vramTotalMb: 12288, vramFreeMb: 11200 };
    const gpu8 = { backend: 'cuda', deviceName: 'RTX 4060 8GB', computeCap: '8.9', smArch: 'SM89', vramTotalMb: 8188, vramFreeMb: 7500 };

    // 12GB non-offload + cfgScale > 1.0 -> on
    const on12 = buildSdArgs({ host: '127.0.0.1', port: 8188, checkpointPath: 'sd.safetensors', gpu: gpu12, cfgScale: 7.0, preset: basePreset, probe });
    assert.equal(flagValue(on12.args, '--batched-cfg'), 'on');

    // cfgScale <= 1.0 -> off even on 12GB+ GPU
    assert.equal(resolveEffectiveSdBatchedCfg({ preset: basePreset, gpu: gpu12, cfgScale: 1.0 }), 'off');

    // offload_to_cpu enabled -> off
    assert.equal(
      resolveEffectiveSdBatchedCfg({ preset: { ...basePreset, offload_to_cpu: true }, gpu: gpu12, cfgScale: 7.0 }),
      'off'
    );

    // 8GB GPU -> off
    assert.equal(resolveEffectiveSdBatchedCfg({ preset: basePreset, gpu: gpu8, cfgScale: 7.0 }), 'off');

    // OOM fallback active -> forces off even if preset requested on
    assert.equal(
      resolveEffectiveSdBatchedCfg({ preset: { ...basePreset, batched_cfg: 'on' }, gpu: gpu12, cfgScale: 7.0, forceOff: true }),
      'off'
    );
  });
});
