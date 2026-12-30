import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { describe, it } from 'node:test';

const lib = await import('../dist/lib.mjs');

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
    assert.ok(entry, `Expected tensor ${name} in output safetensors`);
    return buf.subarray(dataStart + entry.data_offsets[0], dataStart + entry.data_offsets[1]);
  };
  return { header, getBytes };
}

function comfyQuantTensor(prefix, jsonStr) {
  const bytes = Buffer.from(jsonStr, 'utf8');
  return {
    name: `${prefix}.comfy_quant`,
    dtype: 'U8',
    shape: [bytes.length],
    data: bytes,
  };
}

function makeDummyWavBase64() {
  const buf = Buffer.alloc(44 + 320);
  buf.write('RIFF', 0, 'ascii');
  buf.writeUInt32LE(36 + 320, 4);
  buf.write('WAVE', 8, 'ascii');
  buf.write('fmt ', 12, 'ascii');
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(24000, 24);
  buf.writeUInt32LE(48000, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36, 'ascii');
  buf.writeUInt32LE(320, 40);
  for (let i = 0; i < 160; i += 1) {
    buf.writeInt16LE(Math.round(Math.sin(i * 0.25) * 12000), 44 + i * 2);
  }
  return buf.toString('base64');
}

describe('Batch 13 (PC Server): Clone voice fallback block & FP8 streaming BF16 dequantizer', () => {
  it('1. runLocalTts blocks fallback to supertonic3_ko/local_tts when clone engine is unavailable even if local_tts is ready', async () => {
    const tmpDir = mkdtempSync(path.join(os.tmpdir(), 'rona-clone-guard-'));
    try {
      const fakeTtsBin = path.join(tmpDir, process.platform === 'win32' ? 'fake-tts.exe' : 'fake-tts');
      writeFileSync(fakeTtsBin, 'dummy');
      const fakeRefWav = path.join(tmpDir, 'ref.wav');
      writeFileSync(fakeRefWav, Buffer.from(makeDummyWavBase64(), 'base64'));

      const cfg = {
        runtime_dir: path.join(tmpDir, 'empty-runtime'),
        audio: {
          enabled: true,
          ttsProvider: 'local_tts',
          localTtsBinary: fakeTtsBin,
          zonosServerBinary: '',
          zonosCliBinary: '',
          externalCloneApiUrl: '',
        },
      };

      // Case A: inline referenceAudioBase64 without clone engine -> 400 error, never local_tts/supertonic
      const resInline = await lib.runLocalTts(cfg, {
        text: '테스트 문장입니다.',
        referenceAudioBase64: makeDummyWavBase64(),
      });
      assert.equal(resInline.ok, false);
      assert.equal(resInline.statusCode, 400);
      assert.notEqual(resInline.provider, 'supertonic3_ko');
      assert.notEqual(resInline.provider, 'local_tts');

      // Case B: existing voiceRefPath without clone engine -> 400 error, never default voice
      const resRefPath = await lib.runLocalTts(cfg, {
        text: '테스트 문장입니다.',
        voiceRefPath: fakeRefWav,
      });
      assert.equal(resRefPath.ok, false);
      assert.equal(resRefPath.statusCode, 400);

      // Case C: missing voiceRefPath -> 404 error
      const resMissingPath = await lib.runLocalTts(cfg, {
        text: '테스트 문장입니다.',
        voiceRefPath: path.join(tmpDir, 'does_not_exist.wav'),
      });
      assert.equal(resMissingPath.ok, false);
      assert.equal(resMissingPath.statusCode, 404);

      // Case D: missing voiceId -> 404 error
      const resMissingVoiceId = await lib.runLocalTts(cfg, {
        text: '테스트 문장입니다.',
        voiceId: 'nonexistent-voice-id-batch13',
      });
      assert.equal(resMissingVoiceId.ok, false);
      assert.equal(resMissingVoiceId.statusCode, 404);

      // Case E: explicit clone providers without ref -> 404 error
      for (const provider of ['voxcpm2_tts', 'qwen3_tts_clone', 'zonos3_clone']) {
        const resProv = await lib.runLocalTts(cfg, {
          text: '테스트 문장입니다.',
          provider,
        });
        assert.equal(resProv.ok, false, `Expected failure for provider=${provider}`);
        assert.ok(
          resProv.statusCode === 400 || resProv.statusCode === 404,
          `Expected 400/404 for provider=${provider}, got ${resProv.statusCode}`
        );
      }

      // Case F: explicit clone provider WITH valid voiceRefPath when clone engine absent -> 400 (never fallback)
      const resProvWithRef = await lib.runLocalTts(cfg, {
        text: '테스트 문장입니다.',
        provider: 'qwen3_tts_clone',
        voiceRefPath: fakeRefWav,
      });
      assert.equal(resProvWithRef.ok, false);
      assert.equal(resProvWithRef.statusCode, 400);
    } finally {
      rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('2. FP8 E4M3FN and E5M2 decoders match IEEE/OCP exact values across normals, subnormals, signs, and edge cases', () => {
    // E4M3FN
    assert.equal(lib.f8E4M3ToFloat(0x00), 0);
    assert.equal(Object.is(lib.f8E4M3ToFloat(0x80), -0), true);
    assert.equal(lib.f8E4M3ToFloat(0x38), 1.0);
    assert.equal(lib.f8E4M3ToFloat(0x3c), 1.5);
    assert.equal(lib.f8E4M3ToFloat(0x40), 2.0);
    assert.equal(lib.f8E4M3ToFloat(0xb8), -1.0);
    assert.equal(lib.f8E4M3ToFloat(0x7e), 448.0);
    assert.equal(lib.f8E4M3ToFloat(0xfe), -448.0);
    assert.equal(lib.f8E4M3ToFloat(0x01), Math.pow(2, -9));
    assert.equal(Number.isNaN(lib.f8E4M3ToFloat(0x7f)), true);
    assert.equal(Number.isNaN(lib.f8E4M3ToFloat(0xff)), true);

    // E5M2
    assert.equal(lib.f8E5M2ToFloat(0x00), 0);
    assert.equal(lib.f8E5M2ToFloat(0x3c), 1.0);
    assert.equal(lib.f8E5M2ToFloat(0x3e), 1.5);
    assert.equal(lib.f8E5M2ToFloat(0x40), 2.0);
    assert.equal(lib.f8E5M2ToFloat(0xbc), -1.0);
    assert.equal(lib.f8E5M2ToFloat(0x7b), 57344.0);
    assert.equal(lib.f8E5M2ToFloat(0x01), Math.pow(2, -16));
    assert.equal(lib.f8E5M2ToFloat(0x7c), Number.POSITIVE_INFINITY);
    assert.equal(lib.f8E5M2ToFloat(0xfc), Number.NEGATIVE_INFINITY);
    assert.equal(Number.isNaN(lib.f8E5M2ToFloat(0x7f)), true);
  });

  it('3. Dequantizes scaled F8_E4M3 (.weight_scale, .scale_weight, per-row) & F8_E5M2 + unscaled FP8 -> BF16 cleanly', async () => {
    const dir = mkdtempSync(path.join(os.tmpdir(), 'rona-fp8-dequant-'));
    try {
      // E4M3 values: [1.0, 1.5, -2.0, 0.5] = [0x38, 0x3C, 0xC0, 0x30]
      const e4m3Bytes = Buffer.from([0x38, 0x3c, 0xc0, 0x30]);
      // E5M2 values: [1.0, -1.5, 2.0, 0.5] = [0x3C, 0xBE, 0x40, 0x38]
      const e5m2Bytes = Buffer.from([0x3c, 0xbe, 0x40, 0x38]);
      const biasRaw = floatsToLeBytes([0.25, -0.5]);

      const inPath = writeSyntheticSafetensors(
        dir,
        'moss_v2_fp8.safetensors',
        { format: 'pt' },
        [
          // 1) Scaled E4M3 with .weight_scale (scalar 0.5) + .input_scale + .comfy_quant
          { name: 'blk.0.attn.weight', dtype: 'F8_E4M3', shape: [2, 2], data: e4m3Bytes },
          { name: 'blk.0.attn.weight_scale', dtype: 'F32', shape: [], data: floatsToLeBytes([0.5]) },
          { name: 'blk.0.attn.input_scale', dtype: 'F32', shape: [], data: floatsToLeBytes([2.0]) },
          comfyQuantTensor('blk.0.attn', '{"format":"float8_e4m3fn"}'),

          // 2) Scaled E5M2 with .scale_weight (per-row [2, 1]: row0=2.0, row1=0.25)
          { name: 'blk.1.mlp.weight', dtype: 'F8_E5M2', shape: [2, 2], data: e5m2Bytes },
          { name: 'blk.1.mlp.scale_weight', dtype: 'F32', shape: [2, 1], data: floatsToLeBytes([2.0, 0.25]) },

          // 3) Unscaled E4M3 (no companion scale tensor)
          { name: 'blk.2.unscaled_e4.weight', dtype: 'F8_E4M3', shape: [2, 2], data: e4m3Bytes },

          // 4) Unscaled E5M2 (no companion scale tensor)
          { name: 'blk.3.unscaled_e5.weight', dtype: 'F8_E5M2', shape: [2, 2], data: e5m2Bytes },

          // 5) ComfyUI scaled_fp8 dummy marker tensor (should be stripped)
          { name: 'scaled_fp8', dtype: 'F8_E4M3', shape: [2], data: Buffer.from([0x00, 0x00]) },

          // 6) Non-quantized F32 bias (should be copied verbatim)
          { name: 'blk.0.attn.bias', dtype: 'F32', shape: [2], data: biasRaw },
        ]
      );

      const insp = await lib.inspectSafetensorsInt8(inPath);
      assert.equal(insp.isSafetensors, true);
      assert.equal(insp.hasInt8Tensors, false);
      assert.equal(insp.hasFp8Tensors, true);
      assert.equal(insp.hasDequantTensors, true);
      assert.equal(insp.fp8TensorCount, 4);
      assert.equal(insp.dequantTensorCount, 4);
      assert.equal(insp.copiedTensorCount, 1);

      const outPath = path.join(dir, 'moss_v2_bf16.tmp.safetensors');
      const summary = await lib.dequantizeSafetensorsInt8ToBf16(inPath, outPath, { inspection: insp });
      assert.equal(summary.fp8TensorCount, 4);
      assert.equal(summary.dequantTensorCount, 4);

      const parsed = readSafetensorsParsed(outPath);
      // Auxiliary tensors stripped
      assert.equal(parsed.header['blk.0.attn.weight_scale'], undefined);
      assert.equal(parsed.header['blk.0.attn.input_scale'], undefined);
      assert.equal(parsed.header['blk.0.attn.comfy_quant'], undefined);
      assert.equal(parsed.header['blk.1.mlp.scale_weight'], undefined);
      assert.equal(parsed.header['scaled_fp8'], undefined);

      // Output dtypes converted to BF16
      assert.equal(parsed.header['blk.0.attn.weight'].dtype, 'BF16');
      assert.equal(parsed.header['blk.1.mlp.weight'].dtype, 'BF16');
      assert.equal(parsed.header['blk.2.unscaled_e4.weight'].dtype, 'BF16');
      assert.equal(parsed.header['blk.3.unscaled_e5.weight'].dtype, 'BF16');
      assert.equal(parsed.header['blk.0.attn.bias'].dtype, 'F32');

      // Verify exact dequantized values
      assert.deepEqual(bf16BytesToFloats(parsed.getBytes('blk.0.attn.weight')), [0.5, 0.75, -1.0, 0.25]);
      assert.deepEqual(bf16BytesToFloats(parsed.getBytes('blk.1.mlp.weight')), [2.0, -3.0, 0.5, 0.125]);
      assert.deepEqual(bf16BytesToFloats(parsed.getBytes('blk.2.unscaled_e4.weight')), [1.0, 1.5, -2.0, 0.5]);
      assert.deepEqual(bf16BytesToFloats(parsed.getBytes('blk.3.unscaled_e5.weight')), [1.0, -1.5, 2.0, 0.5]);
      assert.equal(Buffer.compare(parsed.getBytes('blk.0.attn.bias'), biasRaw), 0);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('4. SdModelConverter runs FP8 -> BF16 preprocess before sd-cli convert and cleans temp file in finally', async () => {
    const dir = mkdtempSync(path.join(os.tmpdir(), 'rona-fp8-convert-'));
    try {
      const inPath = writeSyntheticSafetensors(
        dir,
        'mossImage_fp8.safetensors',
        null,
        [
          { name: 'double_blocks.0.proj.weight', dtype: 'F8_E4M3', shape: [2, 2], data: Buffer.from([0x38, 0x3c, 0xc0, 0x30]) },
          { name: 'double_blocks.0.proj.scale_weight', dtype: 'F32', shape: [], data: floatsToLeBytes([0.5]) },
        ]
      );

      // Mock sd-cli script that verifies the received -m file is BF16 safetensors and emits a valid GGUF header
      const mockCliPath = path.join(dir, 'mock-sd-cli.mjs');
      const capturedArgsPath = path.join(dir, 'captured-args.json');
      writeFileSync(
        mockCliPath,
        [
          "import { readFileSync, writeFileSync } from 'node:fs';",
          'const argv = process.argv.slice(2);',
          'const mIdx = argv.indexOf("-m");',
          'const oIdx = argv.indexOf("-o");',
          'const inFile = argv[mIdx + 1];',
          'const outFile = argv[oIdx + 1];',
          'const raw = readFileSync(inFile);',
          'const hLen = Number(raw.readBigUInt64LE(0));',
          'const hdr = JSON.parse(raw.subarray(8, 8 + hLen).toString("utf8"));',
          `writeFileSync(${JSON.stringify(capturedArgsPath)}, JSON.stringify({ inFile, outFile, dtype: hdr['double_blocks.0.proj.weight']?.dtype, hasScale: Boolean(hdr['double_blocks.0.proj.scale_weight']) }));`,
          'const gguf = Buffer.alloc(1024);',
          'gguf.write("GGUF", 0, "ascii");',
          'gguf.writeUInt32LE(3, 4);',
          'gguf.writeBigUInt64LE(1n, 8);',
          'writeFileSync(outFile, gguf);',
        ].join('\n')
      );

      const entry = {
        id: 'diffusion_models:mossImage_fp8.safetensors',
        category: 'diffusion_models',
        filename: 'mossImage_fp8.safetensors',
        relativePath: 'mossImage_fp8.safetensors',
        absolutePath: inPath,
        displayName: 'mossImage_fp8',
        sizeBytes: readFileSync(inPath).length,
      };

      const converter = new lib.SdModelConverter({
        getConfig: () => ({
          runtime_dir: dir,
          diffusion_dirs: [dir],
          sd_dirs: [],
          sd_cli_binary_path: process.execPath,
          sd_cli_binary_prefix_args: [mockCliPath],
        }),
        getRuntime: () => ({
          sdCliPath: process.execPath,
          dllDirs: [],
          cuda: { available: false, source: 'none', binDirs: [] },
        }),
        getCatalog: () => ({ models: [entry], counts: { diffusion_models: 1 } }),
        rescanModels: () => ({ models: [entry], counts: { diffusion_models: 1 } }),
        unloadActiveEngines: async () => undefined,
        getRecommendedThreads: () => 2,
        log: () => undefined,
        minValidGgufBytes: 256,
      });

      const started = converter.startConversion({
        modelId: entry.id,
        weightType: 'q4_0',
      });
      assert.ok(started.id);

      const deadline = Date.now() + 15000;
      let status = converter.getStatus();
      while (status.active && Date.now() < deadline) {
        await new Promise((r) => setTimeout(r, 40));
        status = converter.getStatus();
      }

      assert.equal(status.latest?.status, 'done', `Unexpected convert status: ${JSON.stringify(status.latest)}`);
      assert.equal(status.latest?.usedInt8Preprocess, true);
      const captured = JSON.parse(readFileSync(capturedArgsPath, 'utf8'));
      assert.equal(captured.dtype, 'BF16');
      assert.equal(captured.hasScale, false);
      assert.equal(existsSync(captured.inFile), false, 'Temp BF16 safetensors must be deleted in finally');

      const leftovers = readdirSync(dir).filter((f) => f.includes('.dequant_bf16.tmp.'));
      assert.equal(leftovers.length, 0);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('5. isFlowMatchingDitModelName detects MOSS underscore & camelCase filenames cleanly', () => {
    assert.equal(lib.isFlowMatchingDitModelName('moss_v2_fp8.safetensors'), true);
    assert.equal(lib.isFlowMatchingDitModelName('mossImage_int8.safetensors'), true);
    assert.equal(lib.isFlowMatchingDitModelName('MOSS-Image-FP16.safetensors'), true);
    assert.equal(lib.isFlowMatchingDitModelName('animagineXL_v31.safetensors'), false);
    assert.equal(lib.isFlowMatchingDitModelName('illustrious_v1.safetensors'), false);
  });
});
