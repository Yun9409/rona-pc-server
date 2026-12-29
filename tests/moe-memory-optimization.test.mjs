import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  buildBmoeArgs,
  buildLlamaArgs,
  defaultLlmPreset,
  isMoeModelName,
  parseHelpFlags,
  sanitizeLlmPreset,
  validateLlmPresetPatch,
} from '../dist/lib.mjs';

const BMOE_HELP_FULL = [
  'usage: bmoe-server [options]',
  '  --auto',
  '  --no-auto',
  '  --no-api-key',
  '  --host HOST',
  '  --port PORT',
  '  -c, --ctx-size N',
  '  -m, --model FILE',
  '  --data-dir DIR',
  '  --models-dir DIR',
  '  --cache-mb N',
  '  --cache-ceil-mb N',
  '  --ubatch N',
  '  --row-stream',
  '  -ctk, --cache-type-k TYPE',
  '  -ctv, --cache-type-v TYPE',
  '  --prefill-device MODE',
  '  --parent-pid PID',
  '  --ctx-checkpoints N',
  '  --release-mmap',
].join('\n');

const LLAMA_HELP_FULL = [
  'usage: llama-server [options]',
  '  -m, --model FILE',
  '  --host HOST',
  '  --port PORT',
  '  --no-webui',
  '  --fit [on|off]',
  '  -fitc, --fit-ctx N',
  '  --cpu-moe',
  '  --n-cpu-moe N',
  '  --moe-cache-mib N',
  '  -ot, --override-tensor PATTERN',
  '  --kv-offload, --no-kv-offload',
  '  --load-mode MODE',
  '  --lazy-mode [auto|on|off]',
  '  -sm, --split-mode MODE',
  '  -mg, --main-gpu N',
  '  -fa, --flash-attn [on|off|auto]',
  '  -ctk, --cache-type-k TYPE',
  '  -ctv, --cache-type-v TYPE',
  '  -c, --ctx-size N',
  '  -b, --batch-size N',
  '  -ub, --ubatch-size N',
  '  -np, --parallel N',
  '  --no-warmup',
  '  --ctx-checkpoints N',
  '  --jinja, --no-jinja',
].join('\n');

function makeProbe(text) {
  return { flags: parseHelpFlags(text), text, ok: true };
}

function flagValue(args, flag) {
  const idx = args.indexOf(flag);
  return idx >= 0 ? args[idx + 1] : undefined;
}

describe('PC 서버 MoE · Qwen4 Engram SSD 스트리밍 및 장문 메모리 포화 방지 회귀 검증', () => {
  it('buildBmoeArgs가 앞 10개 고정 인자를 유지하고 --release-mmap 없이 KV·명시적 cache-ceil·row-stream을 전달한다', () => {
    const probe = makeProbe(BMOE_HELP_FULL);
    const preset = sanitizeLlmPreset({
      llm_engine: 'bmoe',
      bmoe_auto_plan: true,
      ctx_size: 131072,
      cache_type_k: 'q4_0',
      cache_type_v: 'q4_0',
      ubatch_size: 2048,
      bmoe_row_stream: true,
      bmoe_cache_mb: 0,
      bmoe_cache_ceil_mb: 12288,
    });

    const res = buildBmoeArgs({
      modelPath: 'C:\\models\\Qwen4-MoE-A3B.gguf',
      host: '127.0.0.1',
      port: 19101,
      dataDir: 'C:\\rt\\bmoe-data',
      modelsDir: 'C:\\models',
      preset,
      probe,
      hostTotalRamMb: 32768,
    });

    assert.deepEqual(res.args.slice(0, 10), [
      '--auto',
      '--no-api-key',
      '--host',
      '127.0.0.1',
      '--port',
      '19101',
      '--ctx-size',
      '131072',
      '-m',
      'C:\\models\\Qwen4-MoE-A3B.gguf',
    ]);
    assert.equal(res.args.includes('--release-mmap'), false);
    assert.equal(flagValue(res.args, '--cache-type-k'), 'q4_0');
    assert.equal(flagValue(res.args, '--cache-type-v'), 'q4_0');
    // --auto 모드에서는 8GB VRAM MoE 캐시 잠식을 막기 위해 기본/대형 ubatch_size를 강제 주입하지 않는다
    assert.equal(res.args.includes('--ubatch'), false);
    assert.equal(res.args.includes('--row-stream'), true);
    assert.equal(flagValue(res.args, '--cache-ceil-mb'), '12288');
    assert.equal(res.warnings.length, 0);
  });

  it('buildBmoeArgs가 기본 프리셋에서 --cache-ceil-mb / --ubatch 강제 주입을 생략하고 명시 설정 시에만 전달한다', () => {
    const probe = makeProbe(BMOE_HELP_FULL);
    const runWith = (patch, hostTotalRamMb = 32768) =>
      buildBmoeArgs({
        modelPath: 'C:\\models\\Gemma-4-26B-A4B.gguf',
        host: '127.0.0.1',
        port: 19102,
        dataDir: 'C:\\rt\\bmoe-data',
        modelsDir: 'C:\\models',
        preset: sanitizeLlmPreset({
          llm_engine: 'bmoe',
          bmoe_cache_mb: 0,
          bmoe_cache_ceil_mb: 0,
          ...patch,
        }),
        probe,
        ...(typeof hostTotalRamMb === 'number' ? { hostTotalRamMb } : {}),
      });

    // 기본값(bmoe_cache_ceil_mb=0, bmoe_auto_plan=true)에서는 32GB PC에서도 --cache-ceil-mb 및 --ubatch 강제 주입 생략
    const defAuto = runWith({ ctx_size: 16384, ubatch_size: 2048 });
    assert.equal(defAuto.args.includes('--cache-ceil-mb'), false);
    assert.equal(defAuto.args.includes('--ubatch'), false);

    const longAuto = runWith({ ctx_size: 120000, ubatch_size: 512 });
    assert.equal(longAuto.args.includes('--cache-ceil-mb'), false);
    assert.equal(longAuto.args.includes('--ubatch'), false);

    // 명시적 양수 bmoe_cache_ceil_mb 설정 시 정상 전달
    const explicitCeil = runWith({ ctx_size: 120000, bmoe_cache_ceil_mb: 16384 });
    assert.equal(flagValue(explicitCeil.args, '--cache-ceil-mb'), '16384');

    // 수동 플래닝(--no-auto) 시 preset.ubatch_size 정상 전달
    const manualPlan = runWith({ bmoe_auto_plan: false, ubatch_size: 512 });
    assert.equal(manualPlan.args.includes('--no-auto'), true);
    assert.equal(flagValue(manualPlan.args, '--ubatch'), '512');

    // --auto 모드에서도 extra_args에 --ubatch를 명시한 경우 그대로 전달
    const extraUbatch = runWith({ bmoe_auto_plan: true, extra_args: '--ubatch 256' });
    assert.equal(flagValue(extraUbatch.args, '--ubatch'), '256');

    // 상한 해제(-1) 시 생략
    const uncapped = runWith({ ctx_size: 120000, bmoe_cache_ceil_mb: -1 });
    assert.equal(uncapped.args.includes('--cache-ceil-mb'), false);

    // 고정 전문가 캐시(--cache-mb) 지정 시 --cache-ceil-mb 생략
    const fixed = runWith({ ctx_size: 120000, bmoe_cache_mb: 8192, bmoe_cache_ceil_mb: 12288 });
    assert.equal(flagValue(fixed.args, '--cache-mb'), '8192');
    assert.equal(fixed.args.includes('--cache-ceil-mb'), false);
  });

  it('buildBmoeArgs에서 f8_e4m3 KV 선택 시 q8_0으로 안전 폴백되고 경고가 기록된다', () => {
    const probe = makeProbe(BMOE_HELP_FULL);
    const res = buildBmoeArgs({
      modelPath: 'C:\\models\\Qwen4-MoE.gguf',
      host: '127.0.0.1',
      port: 19103,
      dataDir: 'C:\\rt\\bmoe-data',
      modelsDir: 'C:\\models',
      preset: sanitizeLlmPreset({
        llm_engine: 'bmoe',
        cache_type_k: 'f8_e4m3',
        cache_type_v: 'f8_e4m3',
      }),
      probe,
    });

    assert.equal(flagValue(res.args, '--cache-type-k'), 'q8_0');
    assert.equal(flagValue(res.args, '--cache-type-v'), 'q8_0');
    assert.ok(res.warnings.some((w) => w.includes('f8_e4m3') && w.includes('q8_0') && w.includes('K 캐시')));
    assert.ok(res.warnings.some((w) => w.includes('f8_e4m3') && w.includes('q8_0') && w.includes('V 캐시')));
    assert.equal(isMoeModelName('Qwen4-MoE-35B-A3B.gguf'), true);
    assert.equal(isMoeModelName('qwen4_moe_test.gguf'), true);
  });

  it('buildLlamaArgs가 --moe-cache-mib, --lazy-mode, Engram 자동 승격 및 ctx_size 구간별 --ctx-checkpoints를 정확히 생성한다', () => {
    const fullProbe = makeProbe(LLAMA_HELP_FULL);

    // 1) 명시적 --moe-cache-mib + --lazy-mode on + ctx_size=8192 -> adaptive checkpoints=4 (PL-09)
    const basic = buildLlamaArgs({
      modelPath: 'C:\\models\\qwen4.gguf',
      host: '127.0.0.1',
      port: 19201,
      preset: sanitizeLlmPreset({
        ctx_size: 8192,
        moe_cache_mb: 4096,
        lazy_mode: 'on',
      }),
      probe: fullProbe,
    });
    assert.equal(flagValue(basic.args, '--moe-cache-mib'), '4096');
    assert.equal(flagValue(basic.args, '--lazy-mode'), 'on');
    assert.equal(flagValue(basic.args, '--ctx-checkpoints'), '4');

    // 2) lazy_mode='auto' + per_layer_token_embd=CPU -> --lazy-mode on 자동 승격 + ctx_size=120000 -> checkpoints=8
    const engramAuto = buildLlamaArgs({
      modelPath: 'C:\\models\\qwen4-engram.gguf',
      host: '127.0.0.1',
      port: 19202,
      preset: sanitizeLlmPreset({
        ctx_size: 120000,
        lazy_mode: 'auto',
        override_tensor: ['per_layer_token_embd=CPU'],
      }),
      probe: fullProbe,
    });
    assert.equal(flagValue(engramAuto.args, '--lazy-mode'), 'on');
    assert.equal(flagValue(engramAuto.args, '--ctx-checkpoints'), '8');
    assert.equal(engramAuto.args.includes('--moe-cache-mib'), false);

    // 3) ctx_size=262144 -> checkpoints=4 + 명시적 lazy_mode='off'는 Engram이 있어도 off 유지
    const longCtx = buildLlamaArgs({
      modelPath: 'C:\\models\\qwen4-engram.gguf',
      host: '127.0.0.1',
      port: 19203,
      preset: sanitizeLlmPreset({
        ctx_size: 262144,
        lazy_mode: 'off',
        override_tensor: ['per_layer_token_embd=CPU'],
      }),
      probe: fullProbe,
    });
    assert.equal(flagValue(longCtx.args, '--lazy-mode'), 'off');
    assert.equal(flagValue(longCtx.args, '--ctx-checkpoints'), '4');

    // 4) 구형 바이너리(--lazy-mode 미지원)에서 lazy_mode='auto' + Engram 자동 승격은 경고 없이 생략
    const legacyProbe = makeProbe(LLAMA_HELP_FULL.replace('  --lazy-mode [auto|on|off]\n', ''));
    const legacyRes = buildLlamaArgs({
      modelPath: 'C:\\models\\qwen4-engram.gguf',
      host: '127.0.0.1',
      port: 19204,
      preset: sanitizeLlmPreset({
        ctx_size: 16384,
        lazy_mode: 'auto',
        override_tensor: ['per_layer_token_embd=CPU'],
      }),
      probe: legacyProbe,
    });
    assert.equal(legacyRes.args.includes('--lazy-mode'), false);
    assert.equal(legacyRes.droppedFlags.includes('--lazy-mode'), false);
  });

  it('sanitizeLlmPreset 및 validateLlmPresetPatch가 신규 4개 필드의 정상값·경계값·오류값을 정확히 처리한다', () => {
    const def = defaultLlmPreset();
    assert.equal(def.bmoe_cache_ceil_mb, 0);
    assert.equal(def.bmoe_row_stream, false);
    assert.equal(def.moe_cache_mb, 0);
    assert.equal(def.lazy_mode, 'auto');

    // sanitize 경계값 클램프
    const clampedLow = sanitizeLlmPreset({
      bmoe_cache_ceil_mb: -50,
      bmoe_row_stream: 'true',
      moe_cache_mb: -10,
      lazy_mode: 'unknown',
    });
    assert.equal(clampedLow.bmoe_cache_ceil_mb, -1);
    assert.equal(clampedLow.bmoe_row_stream, true);
    assert.equal(clampedLow.moe_cache_mb, 0);
    assert.equal(clampedLow.lazy_mode, 'auto');

    const clampedHigh = sanitizeLlmPreset({
      bmoe_cache_ceil_mb: 999999,
      bmoe_row_stream: false,
      moe_cache_mb: 999999,
      lazy_mode: 'on',
    });
    assert.equal(clampedHigh.bmoe_cache_ceil_mb, 524288);
    assert.equal(clampedHigh.bmoe_row_stream, false);
    assert.equal(clampedHigh.moe_cache_mb, 524288);
    assert.equal(clampedHigh.lazy_mode, 'on');

    // validate 정상값·경계값
    const okPatch = validateLlmPresetPatch({
      bmoe_cache_ceil_mb: -1,
      bmoe_row_stream: true,
      moe_cache_mb: 3072,
      lazy_mode: 'on',
    });
    assert.equal(okPatch.ok, true);
    if (okPatch.ok) {
      assert.equal(okPatch.value.bmoe_cache_ceil_mb, -1);
      assert.equal(okPatch.value.bmoe_row_stream, true);
      assert.equal(okPatch.value.moe_cache_mb, 3072);
      assert.equal(okPatch.value.lazy_mode, 'on');
    }

    const okMax = validateLlmPresetPatch({
      bmoe_cache_ceil_mb: 524288,
      moe_cache_mb: 0,
      lazy_mode: 'off',
    });
    assert.equal(okMax.ok, true);

    // validate 오류값
    assert.equal(validateLlmPresetPatch({ bmoe_cache_ceil_mb: -2 }).ok, false);
    assert.equal(validateLlmPresetPatch({ bmoe_cache_ceil_mb: 524289 }).ok, false);
    assert.equal(validateLlmPresetPatch({ bmoe_cache_ceil_mb: 1024.5 }).ok, false);
    assert.equal(validateLlmPresetPatch({ bmoe_row_stream: 'yes' }).ok, false);
    assert.equal(validateLlmPresetPatch({ moe_cache_mb: -1 }).ok, false);
    assert.equal(validateLlmPresetPatch({ moe_cache_mb: 524289 }).ok, false);
    assert.equal(validateLlmPresetPatch({ moe_cache_mb: 512.5 }).ok, false);
    assert.equal(validateLlmPresetPatch({ lazy_mode: 'force' }).ok, false);
  });
});
