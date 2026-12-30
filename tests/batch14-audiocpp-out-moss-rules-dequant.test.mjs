import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, utimesSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, '..');
const libUrl = new URL(`file:///${path.join(repoRoot, 'dist', 'lib.mjs').replace(/\\/g, '/')}`).href;
const lib = await import(libUrl);

function floatsToLeBytes(values) {
  const buf = Buffer.alloc(values.length * 4);
  for (let i = 0; i < values.length; i += 1) {
    buf.writeFloatLE(values[i], i * 4);
  }
  return buf;
}

function bf16BytesToFloats(buf) {
  const out = [];
  for (let i = 0; i < buf.length; i += 2) {
    out.push(lib.bf16ToFloat(buf.readUInt16LE(i)));
  }
  return out;
}

function writeSyntheticSafetensors(dir, fileName, metadata, tensors) {
  const headerObj = {};
  if (metadata && Object.keys(metadata).length > 0) {
    headerObj.__metadata__ = metadata;
  }
  let cursor = 0;
  for (const t of tensors) {
    headerObj[t.name] = {
      dtype: t.dtype,
      shape: t.shape,
      data_offsets: [cursor, cursor + t.data.length],
    };
    cursor += t.data.length;
  }
  const headerBytes = Buffer.from(JSON.stringify(headerObj), 'utf8');
  const lenBuf = Buffer.alloc(8);
  lenBuf.writeBigUInt64LE(BigInt(headerBytes.length), 0);
  const full = Buffer.concat([lenBuf, headerBytes, ...tensors.map((t) => t.data)]);
  const outPath = path.join(dir, fileName);
  writeFileSync(outPath, full);
  return outPath;
}

function readSafetensorsParsed(filePath) {
  const buf = readFileSync(filePath);
  const headerLen = Number(buf.readBigUInt64LE(0));
  const header = JSON.parse(buf.subarray(8, 8 + headerLen).toString('utf8'));
  const dataStart = 8 + headerLen;
  const getBytes = (name) => {
    const entry = header[name];
    assert.ok(entry, `Missing tensor ${name}`);
    return buf.subarray(dataStart + entry.data_offsets[0], dataStart + entry.data_offsets[1]);
  };
  return { header, getBytes };
}

function argValue(args, flag) {
  const idx = args.indexOf(flag);
  return idx >= 0 && idx + 1 < args.length ? args[idx + 1] : null;
}

describe('Batch 14 (PC Server): audiocpp --out, MOSS q8_0 tensor rules & dequantizer prefix normalization', () => {
  it('1. voxcpm2, qwen3_tts (base/voicedesign/customvoice), and zonos3 CLI args all pass --out <outDir>/output.wav', () => {
    const tmpDir = mkdtempSync(path.join(os.tmpdir(), 'rona-b14-cli-'));
    try {
      const refWav = path.join(tmpDir, 'ref.wav');
      writeFileSync(refWav, Buffer.alloc(128, 1));
      const outDir = path.join(tmpDir, 'out');
      const expectedOut = path.join(outDir, 'output.wav');

      const voxArgs = lib.buildVoxCpm2CliArgs({
        modelPath: 'C:\\models\\voxcpm2-q8_0.gguf',
        backend: 'cuda',
        chunk: '안녕하세요 테스트입니다.',
        outDir,
        voiceRefPath: refWav,
        referenceText: '참조 음성 대사입니다.',
      });
      assert.equal(argValue(voxArgs, '--out'), expectedOut);
      assert.equal(argValue(voxArgs, '--out-dir'), outDir);

      for (const variant of ['base', 'voicedesign', 'customvoice']) {
        const qwenArgs = lib.buildQwen3TtsCliArgs({
          variant,
          modelPath: `C:\\models\\qwen3-${variant}.gguf`,
          backend: 'cuda',
          chunk: '테스트 문장입니다.',
          language: 'ko',
          outDir,
          voiceRefPath: variant === 'base' ? refWav : undefined,
          referenceText: variant === 'base' ? '참조 문장입니다.' : undefined,
          description: variant === 'voicedesign' ? '차분한 목소리' : undefined,
          speakerApiId: variant === 'customvoice' ? 'sohee' : undefined,
        });
        assert.equal(argValue(qwenArgs, '--out'), expectedOut, `qwen3_tts ${variant} must pass --out`);
        assert.equal(argValue(qwenArgs, '--out-dir'), outDir, `qwen3_tts ${variant} must pass --out-dir`);
      }

      const zonosArgs = lib.buildZonosCliArgs({
        backbonePath: 'C:\\models\\zonos3.gguf',
        backend: 'cuda',
        chunk: '조노스 테스트입니다.',
        language: 'ko',
        textNormalization: true,
        outDir,
        voiceRefPath: refWav,
      });
      assert.equal(argValue(zonosArgs, '--out'), expectedOut);
      assert.equal(argValue(zonosArgs, '--out-dir'), outDir);
    } finally {
      rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('2. resolveGeneratedCliWavPath prioritizes valid output.wav and falls back to scanning outDir', () => {
    const outDir = mkdtempSync(path.join(os.tmpdir(), 'rona-b14-wav-'));
    try {
      const otherWav = path.join(outDir, '0000_generated.wav');
      const outputWav = path.join(outDir, 'output.wav');
      writeFileSync(otherWav, Buffer.alloc(128, 2));
      writeFileSync(outputWav, Buffer.alloc(128, 3));
      const future = new Date(Date.now() + 10_000);
      utimesSync(otherWav, future, future);

      assert.equal(lib.resolveGeneratedCliWavPath(outDir), outputWav);

      // Truncated output.wav (< 44 bytes) must fall back to other .wav
      writeFileSync(outputWav, Buffer.alloc(16, 0));
      assert.equal(lib.resolveGeneratedCliWavPath(outDir), otherWav);

      // Missing output.wav falls back cleanly
      rmSync(outputWav, { force: true });
      assert.equal(lib.resolveGeneratedCliWavPath(outDir), otherWav);
    } finally {
      rmSync(outDir, { recursive: true, force: true });
    }
  });

  it('3. buildDefaultSdConvertTensorRules adds MOSS sensitive-layer q8_0 rules only for q4_0 / q4_K / q4_K_M', () => {
    const ffnDownRule = '(^|\\.)layers\\..*\\.proj\\.ffn_down\\.weight$=q8_0';
    const edgeLayersRule = '(^|\\.)layers\\.(0|1|40|41)\\.proj\\.(q|k|v|qkv|o|ffn_up_gate)\\.weight$=q8_0';

    for (const grade of ['q4_0', 'q4_K', 'q4_K_M']) {
      const rules = lib.buildDefaultSdConvertTensorRules(lib.normalizeSdConvertWeightType(grade));
      assert.ok(rules.includes('(^|\\.)time_embedding\\.=f32'), `${grade} missing f32 base rule`);
      assert.ok(rules.includes('(^|\\.)video_embedder\\.=f16'), `${grade} missing f16 base rule`);
      assert.ok(rules.includes(ffnDownRule), `${grade} missing MOSS ffn_down q8_0 rule`);
      assert.ok(rules.includes(edgeLayersRule), `${grade} missing MOSS edge layers q8_0 rule`);
    }

    for (const higher of ['q8_0', 'q6_K', 'q5_K']) {
      const rules = lib.buildDefaultSdConvertTensorRules(lib.normalizeSdConvertWeightType(higher));
      assert.ok(rules.includes('(^|\\.)time_embedding\\.=f32'), `${higher} missing base rule`);
      assert.equal(rules.includes('=q8_0'), false, `${higher} must not include downward =q8_0 rules`);
    }

    assert.equal(lib.buildDefaultSdConvertTensorRules(lib.normalizeSdConvertWeightType('f16')), '');
  });

  it('4. safetensorsInt8Dequantizer matches _quantization_metadata keys with or without model.diffusion_model. prefix', async () => {
    const dir = mkdtempSync(path.join(os.tmpdir(), 'rona-b14-prefix-'));
    try {
      const convrotI8 = Buffer.from([2, 2, 2, -2 & 0xff]);
      const blockI8 = Buffer.from([2, 4, 6, 8, -2 & 0xff, -4 & 0xff, -6 & 0xff, -8 & 0xff]);
      const quantMetaJson = JSON.stringify({
        format_version: '1.0',
        layers: {
          'layers.0.proj.qkv': { format: 'int8_tensorwise', convrot: true, convrot_groupsize: 4 },
          'model.diffusion_model.layers.1.proj.ffn_down': { format: 'int8_blockwise', block_size: 2 },
        },
      });

      const inPath = writeSyntheticSafetensors(
        dir,
        'moss_prefix_meta.safetensors',
        { _quantization_metadata: quantMetaJson },
        [
          { name: 'model.diffusion_model.layers.0.proj.qkv.weight', dtype: 'I8', shape: [1, 4], data: convrotI8 },
          { name: 'model.diffusion_model.layers.0.proj.qkv.weight_scale', dtype: 'F32', shape: [], data: floatsToLeBytes([0.5]) },
          { name: 'layers.1.proj.ffn_down.weight', dtype: 'I8', shape: [2, 4], data: blockI8 },
          { name: 'layers.1.proj.ffn_down.weight_scale', dtype: 'F32', shape: [1, 2], data: floatsToLeBytes([0.5, 0.25]) },
        ]
      );

      const insp = await lib.inspectSafetensorsInt8(inPath);
      assert.equal(insp.hasInt8Tensors, true);
      assert.equal(insp.int8TensorCount, 2);
      assert.ok(insp.detectedFormats.includes('int8_convrot_h4'));
      assert.ok(insp.detectedFormats.includes('int8_blockwise'));

      const outPath = path.join(dir, 'moss_prefix_meta.bf16.safetensors');
      await lib.dequantizeSafetensorsInt8ToBf16(inPath, outPath, { inspection: insp });

      const parsed = readSafetensorsParsed(outPath);
      assert.deepEqual(
        bf16BytesToFloats(parsed.getBytes('model.diffusion_model.layers.0.proj.qkv.weight')),
        [2, 0, 0, 0]
      );
      assert.deepEqual(
        bf16BytesToFloats(parsed.getBytes('layers.1.proj.ffn_down.weight')),
        [1, 2, 1.5, 2, -1, -2, -1.5, -2]
      );
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('5. package.json version and SERVER_VERSION are synchronized (>= 1.0.84)', () => {
    const pkg = JSON.parse(readFileSync(path.join(repoRoot, 'package.json'), 'utf8'));
    assert.equal(lib.SERVER_VERSION, pkg.version);
    const patch = Number(String(pkg.version).split('.')[2] || 0);
    assert.ok(patch >= 84, `expected version >= 1.0.84, got ${pkg.version}`);
  });
});
