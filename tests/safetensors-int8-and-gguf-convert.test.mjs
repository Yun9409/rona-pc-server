import assert from 'node:assert/strict';
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const repo = path.resolve(here, '..');
const libUrl = new URL(`file:///${path.join(repo, 'dist', 'lib.mjs').replace(/\\/g, '/')}`).href;
const lib = await import(libUrl);

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function writeSyntheticSafetensors(dir, fileName, metadata, tensors) {
  const headerObj = {};
  if (metadata && Object.keys(metadata).length > 0) {
    headerObj.__metadata__ = metadata;
  }
  let offset = 0;
  for (const t of tensors) {
    headerObj[t.name] = {
      dtype: t.dtype,
      shape: t.shape,
      data_offsets: [offset, offset + t.data.length],
    };
    offset += t.data.length;
  }
  const headerBuf = Buffer.from(JSON.stringify(headerObj), 'utf8');
  const lenBuf = Buffer.alloc(8);
  lenBuf.writeBigUInt64LE(BigInt(headerBuf.length), 0);
  const full = Buffer.concat([lenBuf, headerBuf, ...tensors.map((t) => Buffer.from(t.data))]);
  const outPath = path.join(dir, fileName);
  writeFileSync(outPath, full);
  return outPath;
}

function readSafetensors(filePath) {
  const raw = readFileSync(filePath);
  const headerLen = Number(raw.readBigUInt64LE(0));
  const header = JSON.parse(raw.subarray(8, 8 + headerLen).toString('utf8'));
  const dataStart = 8 + headerLen;
  return {
    headerLen,
    header,
    dataStart,
    raw,
    tensorBytes(name) {
      const m = header[name];
      assert.ok(m, `Missing tensor in output: ${name}`);
      const [start, end] = m.data_offsets;
      return raw.subarray(dataStart + start, dataStart + end);
    },
    tensorBf16AsFloat(name) {
      const m = header[name];
      assert.ok(m, `Missing tensor in output: ${name}`);
      assert.equal(m.dtype, 'BF16');
      const b = this.tensorBytes(name);
      assert.equal(b.length % 2, 0);
      const out = new Float32Array(b.length / 2);
      for (let i = 0; i < out.length; i += 1) {
        const bits = b[i * 2] | (b[i * 2 + 1] << 8);
        out[i] = lib.bf16ToFloat(bits);
      }
      return out;
    },
  };
}

function floatsToLeBytes(vals) {
  const buf = Buffer.alloc(vals.length * 4);
  for (let i = 0; i < vals.length; i += 1) {
    buf.writeFloatLE(vals[i], i * 4);
  }
  return buf;
}

function doublesToLeBytes(vals) {
  const buf = Buffer.alloc(vals.length * 8);
  for (let i = 0; i < vals.length; i += 1) {
    buf.writeDoubleLE(vals[i], i * 8);
  }
  return buf;
}

function floatsToBf16Bytes(vals) {
  const buf = Buffer.alloc(vals.length * 2);
  for (let i = 0; i < vals.length; i += 1) {
    const bf = lib.floatToBf16Bits(vals[i]);
    buf[i * 2] = bf & 0xff;
    buf[i * 2 + 1] = (bf >>> 8) & 0xff;
  }
  return buf;
}

function f16PatternsToLeBytes(halfBits) {
  const buf = Buffer.alloc(halfBits.length * 2);
  for (let i = 0; i < halfBits.length; i += 1) {
    buf[i * 2] = halfBits[i] & 0xff;
    buf[i * 2 + 1] = (halfBits[i] >>> 8) & 0xff;
  }
  return buf;
}

function comfyQuantTensor(modulePrefix, json) {
  const bytes = Buffer.from(json, 'utf8');
  return {
    name: `${modulePrefix}.comfy_quant`,
    dtype: 'U8',
    shape: [bytes.length],
    data: bytes,
  };
}

// Independent Kronecker H4 oracle for ConvRot verification (never calls production rotate code)
function buildReferenceRegularHadamard(groupSize) {
  if (groupSize === 1) return [[1.0]];
  const h4 = [
    [0.5, 0.5, 0.5, -0.5],
    [0.5, 0.5, -0.5, 0.5],
    [0.5, -0.5, 0.5, 0.5],
    [-0.5, 0.5, 0.5, 0.5],
  ];
  let cur = h4;
  while (cur.length < groupSize) {
    const n = cur.length;
    const next = Array.from({ length: n * 4 }, () => new Array(n * 4).fill(0));
    for (let r0 = 0; r0 < 4; r0 += 1) {
      for (let c0 = 0; c0 < 4; c0 += 1) {
        const factor = h4[r0][c0];
        for (let r1 = 0; r1 < n; r1 += 1) {
          for (let c1 = 0; c1 < n; c1 += 1) {
            next[r0 * n + r1][c0 * n + c1] = factor * cur[r1][c1];
          }
        }
      }
    }
    cur = next;
  }
  return cur;
}

function referenceMultiplyRowByBlockDiag(row, hBlock) {
  const g = hBlock.length;
  const out = new Float32Array(row.length);
  for (let base = 0; base < row.length; base += g) {
    for (let c = 0; c < g; c += 1) {
      let sum = 0;
      for (let r = 0; r < g; r += 1) {
        sum += row[base + r] * hBlock[r][c];
      }
      out[base + c] = sum;
    }
  }
  return out;
}

function makeSeededRng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(1664525, s) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function makeConvrot8Safetensors(dir, fileName, groupSize = 16) {
  const rows = 4;
  const cols = groupSize * 2;
  const hRef = buildReferenceRegularHadamard(groupSize);
  const qRot = Buffer.alloc(rows * cols);
  const rowScales = new Float32Array(rows);
  const origW = new Float32Array(rows * cols);
  const rand = makeSeededRng(1337 + groupSize);

  for (let r = 0; r < rows; r += 1) {
    const row = new Float32Array(cols);
    for (let c = 0; c < cols; c += 1) {
      let v = (rand() * 2 - 1) * 0.75;
      if (c === 0) v = 6.0 * (r + 1);
      row[c] = v;
      origW[r * cols + c] = v;
    }
    const rotated = referenceMultiplyRowByBlockDiag(row, hRef);
    let amax = 0;
    for (let c = 0; c < cols; c += 1) amax = Math.max(amax, Math.abs(rotated[c]));
    const scale = amax / 127.0;
    rowScales[r] = scale;
    for (let c = 0; c < cols; c += 1) {
      const q = Math.max(-127, Math.min(127, Math.round(rotated[c] / scale)));
      qRot.writeInt8(q, r * cols + c);
    }
  }

  const comfyJson =
    groupSize === 256
      ? '{"format":"int8_tensorwise","convrot":true}'
      : `{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":${groupSize}}`;

  const filePath = writeSyntheticSafetensors(
    dir,
    fileName,
    { format: 'pt' },
    [
      { name: 'dit.attn.weight', dtype: 'I8', shape: [rows, cols], data: qRot },
      { name: 'dit.attn.weight_scale', dtype: 'F32', shape: [rows, 1], data: floatsToLeBytes(rowScales) },
      comfyQuantTensor('dit.attn', comfyJson),
      { name: 'dit.attn.bias', dtype: 'F16', shape: [rows], data: f16PatternsToLeBytes([0x3c00, 0x4000, 0xbc00, 0x3800]) },
    ]
  );

  return { filePath, rows, cols, origW, qRot, rowScales };
}

function req(port, method, reqPath, { body, headers = {} } = {}) {
  return new Promise((resolve, reject) => {
    const data = body === undefined ? null : Buffer.from(JSON.stringify(body));
    const r = http.request(
      {
        host: '127.0.0.1',
        port,
        method,
        path: reqPath,
        headers: {
          ...(data ? { 'Content-Type': 'application/json', 'Content-Length': data.length } : {}),
          ...headers,
        },
      },
      (res) => {
        const chunks = [];
        res.on('data', (c) => chunks.push(c));
        res.on('end', () => {
          const text = Buffer.concat(chunks).toString('utf8');
          let json = null;
          try {
            json = JSON.parse(text);
          } catch {}
          resolve({ status: res.statusCode, headers: res.headers, text, json });
        });
      }
    );
    r.on('error', reject);
    if (data) r.write(data);
    r.end();
  });
}

async function waitFor(fn, timeoutMs = 15000, step = 40) {
  const start = Date.now();
  for (;;) {
    const v = await fn();
    if (v) return v;
    if (Date.now() - start > timeoutMs) throw new Error('waitFor timeout');
    await sleep(step);
  }
}

describe('PC 스트리밍 INT8 -> BF16 역양자화 전처리기 단위 검증 (Android 4dcbba2 1:1 이식)', () => {
  it('1. 비-INT8 Safetensors(F16/F32)는 빠른 헤더 검사만으로 전처리 없이 우회한다', async () => {
    const dir = mkdtempSync(path.join(os.tmpdir(), 'rona-st-fastpath-'));
    try {
      const inPath = writeSyntheticSafetensors(dir, 'fp16_model.safetensors', null, [
        {
          name: 'blk.0.weight',
          dtype: 'F16',
          shape: [2, 4],
          data: f16PatternsToLeBytes([0x3c00, 0x4000, 0x4200, 0x4400, 0xbc00, 0xc000, 0x0000, 0x3800]),
        },
        { name: 'blk.0.bias', dtype: 'F32', shape: [2], data: floatsToLeBytes([0.5, -0.25]) },
      ]);
      const res = await lib.inspectSafetensorsInt8(inPath);
      assert.equal(res.isSafetensors, true);
      assert.equal(res.hasInt8Tensors, false);
      assert.equal(res.int8TensorCount, 0);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('2. Tensorwise INT8 역양자화, 혼합 F16/BF16/F32 원본 보존, 보조 텐서 및 _quantization_metadata 제거', async () => {
    const dir = mkdtempSync(path.join(os.tmpdir(), 'rona-st-tensorwise-'));
    try {
      const qVals = [-127, -64, -1, 0, 1, 42, 100, 127];
      const qBuf = Buffer.from(Int8Array.from(qVals).buffer);
      const scaleVal = 0.03125;
      const f16Raw = f16PatternsToLeBytes([0x3c00, 0xc000, 0x3800, 0x4500]);
      const bf16Raw = floatsToBf16Bytes([1.5, -3.25]);
      const f32Raw = floatsToLeBytes([0.125, -0.75, 2.5, 4.0]);

      const inPath = writeSyntheticSafetensors(
        dir,
        'tensorwise.safetensors',
        {
          format: 'pt',
          _quantization_metadata: '{"format_version":"1.0","layers":{"blk.0.proj":{"format":"int8_tensorwise"}}}',
        },
        [
          { name: 'blk.0.proj.weight', dtype: 'I8', shape: [2, 4], data: qBuf },
          { name: 'blk.0.proj.weight_scale', dtype: 'F32', shape: [], data: floatsToLeBytes([scaleVal]) },
          { name: 'blk.0.proj.input_scale', dtype: 'F32', shape: [], data: floatsToLeBytes([1.0]) },
          comfyQuantTensor('blk.0.proj', '{"format":"int8_tensorwise"}'),
          { name: 'blk.0.bias_f16', dtype: 'F16', shape: [4], data: f16Raw },
          { name: 'blk.0.norm_bf16', dtype: 'BF16', shape: [2], data: bf16Raw },
          { name: 'blk.0.time_f32', dtype: 'F32', shape: [4], data: f32Raw },
        ]
      );
      const outPath = path.join(dir, 'tensorwise.dequant_bf16.tmp.safetensors');

      const insp = await lib.inspectSafetensorsInt8(inPath);
      assert.equal(insp.hasInt8Tensors, true);
      assert.equal(insp.int8TensorCount, 1);
      assert.equal(insp.copiedTensorCount, 3);
      assert.equal(insp.droppedAuxTensorCount, 3);
      assert.ok(insp.detectedFormats.includes('int8_tensorwise'));

      const progressPcts = [];
      const summary = await lib.dequantizeSafetensorsInt8ToBf16(inPath, outPath, {
        inspection: insp,
        availableDiskBytes: insp.requiredDiskBytes + 1024 * 1024,
        onProgress: (p) => progressPcts.push(p.percent),
      });
      assert.equal(existsSync(outPath), true);
      assert.equal(summary.int8TensorCount, 1);
      assert.equal(summary.copiedTensorCount, 3);
      assert.equal(summary.droppedAuxTensorCount, 3);
      assert.ok(progressPcts.length > 0);
      assert.equal(progressPcts[progressPcts.length - 1], 100);

      const parsed = readSafetensors(outPath);
      assert.equal((8 + parsed.headerLen) % 8, 0);
      assert.equal('blk.0.proj.weight_scale' in parsed.header, false);
      assert.equal('blk.0.proj.comfy_quant' in parsed.header, false);
      assert.equal('blk.0.proj.input_scale' in parsed.header, false);
      assert.equal(parsed.header.__metadata__.format, 'pt');
      assert.equal('_quantization_metadata' in parsed.header.__metadata__, false);

      const got = parsed.tensorBf16AsFloat('blk.0.proj.weight');
      assert.equal(got.length, qVals.length);
      for (let i = 0; i < qVals.length; i += 1) {
        const expected = lib.bf16ToFloat(lib.floatToBf16Bits(qVals[i] * scaleVal));
        assert.equal(got[i], expected);
      }
      assert.deepEqual(parsed.tensorBytes('blk.0.bias_f16'), f16Raw);
      assert.deepEqual(parsed.tensorBytes('blk.0.norm_bf16'), bf16Raw);
      assert.deepEqual(parsed.tensorBytes('blk.0.time_f32'), f32Raw);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('3. Per-row / Per-channel / Per-col / 3D MoE 및 F32/F16/BF16/F64 스케일 변형을 정확히 역양자화한다', async () => {
    const dir = mkdtempSync(path.join(os.tmpdir(), 'rona-st-rowwise-'));
    try {
      const w1 = Int8Array.from([10, -20, 30, -40, 50, -60, 70, -80, -127, 0, 64, 127]);
      const s1 = [0.01, 0.02, 0.005];

      const w2 = Int8Array.from([-100, 25, -50, 125, 12, -12, 60, -60]);
      const s2 = [0.0625, 0.25];

      const w3 = Int8Array.from([2, -4, 6, -8, 12, -16, 20, -24]);
      const s3Half = [0x3800, 0x3400]; // 0.5, 0.25
      const s3 = [0.5, 0.25];

      // 2D per-column [2, 3] with F64 scale [1, 3]
      const w4 = Int8Array.from([4, -8, 12, -16, 20, -24]);
      const s4 = [0.25, 0.125, 0.5];

      // 3D MoE [2, 2, 3] with scale [2, 2, 1]
      const w5 = Int8Array.from([1, 2, 3, -4, -5, -6, 7, 8, 9, -10, -11, -12]);
      const s5 = [0.5, 0.25, 0.125, 0.0625];

      const inPath = writeSyntheticSafetensors(dir, 'rowwise.safetensors', null, [
        { name: 'layer1.weight', dtype: 'I8', shape: [3, 4], data: Buffer.from(w1.buffer) },
        { name: 'layer1.scale_weight', dtype: 'F32', shape: [3, 1], data: floatsToLeBytes(s1) },
        { name: 'layer2.weight', dtype: 'I8', shape: [2, 4], data: Buffer.from(w2.buffer) },
        { name: 'layer2.weight_scale_inv', dtype: 'BF16', shape: [2], data: floatsToBf16Bytes(s2) },
        { name: 'conv.weight', dtype: 'I8', shape: [2, 1, 2, 2], data: Buffer.from(w3.buffer) },
        { name: 'conv.weight_scale', dtype: 'F16', shape: [2, 1, 1, 1], data: f16PatternsToLeBytes(s3Half) },
        { name: 'col.weight', dtype: 'I8', shape: [2, 3], data: Buffer.from(w4.buffer) },
        { name: 'col.weight_scale', dtype: 'F64', shape: [1, 3], data: doublesToLeBytes(s4) },
        { name: 'moe.weight', dtype: 'I8', shape: [2, 2, 3], data: Buffer.from(w5.buffer) },
        { name: 'moe.weight_scale', dtype: 'F32', shape: [2, 2, 1], data: floatsToLeBytes(s5) },
      ]);
      const outPath = path.join(dir, 'rowwise.dequant_bf16.tmp.safetensors');

      const insp = await lib.inspectSafetensorsInt8(inPath);
      assert.equal(insp.int8TensorCount, 5);
      assert.equal(insp.droppedAuxTensorCount, 5);
      await lib.dequantizeSafetensorsInt8ToBf16(inPath, outPath, {
        inspection: insp,
        availableDiskBytes: 100 * 1024 * 1024,
      });

      const parsed = readSafetensors(outPath);
      const g1 = parsed.tensorBf16AsFloat('layer1.weight');
      for (let r = 0; r < 3; r += 1) {
        for (let c = 0; c < 4; c += 1) {
          const idx = r * 4 + c;
          assert.equal(g1[idx], lib.bf16ToFloat(lib.floatToBf16Bits(w1[idx] * s1[r])));
        }
      }
      const g2 = parsed.tensorBf16AsFloat('layer2.weight');
      for (let r = 0; r < 2; r += 1) {
        for (let c = 0; c < 4; c += 1) {
          const idx = r * 4 + c;
          assert.equal(g2[idx], lib.bf16ToFloat(lib.floatToBf16Bits(w2[idx] * s2[r])));
        }
      }
      const g3 = parsed.tensorBf16AsFloat('conv.weight');
      for (let ch = 0; ch < 2; ch += 1) {
        for (let j = 0; j < 4; j += 1) {
          const idx = ch * 4 + j;
          assert.equal(g3[idx], lib.bf16ToFloat(lib.floatToBf16Bits(w3[idx] * s3[ch])));
        }
      }
      const g4 = parsed.tensorBf16AsFloat('col.weight');
      for (let r = 0; r < 2; r += 1) {
        for (let c = 0; c < 3; c += 1) {
          const idx = r * 3 + c;
          assert.equal(g4[idx], lib.bf16ToFloat(lib.floatToBf16Bits(w4[idx] * s4[c])));
        }
      }
      const g5 = parsed.tensorBf16AsFloat('moe.weight');
      for (let r = 0; r < 4; r += 1) {
        for (let c = 0; c < 3; c += 1) {
          const idx = r * 3 + c;
          assert.equal(g5[idx], lib.bf16ToFloat(lib.floatToBf16Bits(w5[idx] * s5[r])));
        }
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('4. 2D Blockwise, Ceil Tile, 1D Row-Groupwise 역양자화를 정확히 수행한다', async () => {
    const dir = mkdtempSync(path.join(os.tmpdir(), 'rona-st-blockwise-'));
    try {
      const rand = makeSeededRng(42);
      const fillI8 = (len) => {
        const arr = new Int8Array(len);
        for (let i = 0; i < len; i += 1) arr[i] = Math.floor(rand() * 255) - 127;
        return arr;
      };

      const n1 = 16, k1 = 24, bs1 = 8;
      const w1 = fillI8(n1 * k1);
      const s1 = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06];

      const n2 = 10, k2 = 18, bs2 = 8;
      const w2 = fillI8(n2 * k2);
      const s2 = [0.015, 0.025, 0.035, 0.045, 0.055, 0.065];

      const n3 = 4, k3 = 16, g3 = 4;
      const w3 = fillI8(n3 * k3);
      const s3 = Array.from({ length: n3 * (k3 / g3) }, (_, i) => 0.005 * (i + 1));

      const inPath = writeSyntheticSafetensors(dir, 'blockwise.safetensors', null, [
        { name: 'b2d.weight', dtype: 'I8', shape: [n1, k1], data: Buffer.from(w1.buffer) },
        { name: 'b2d.weight_scale', dtype: 'F32', shape: [2, 3], data: floatsToLeBytes(s1) },
        comfyQuantTensor('b2d', '{"format":"int8_blockwise","group_size":8}'),
        { name: 'bceil.weight', dtype: 'I8', shape: [n2, k2], data: Buffer.from(w2.buffer) },
        { name: 'bceil.weight_scale', dtype: 'F32', shape: [2, 3], data: floatsToLeBytes(s2) },
        comfyQuantTensor('bceil', '{"format":"int8_blockwise","block_size":8}'),
        { name: 'b1d.weight', dtype: 'I8', shape: [n3, k3], data: Buffer.from(w3.buffer) },
        { name: 'b1d.weight_scale', dtype: 'F32', shape: [n3, k3 / g3], data: floatsToLeBytes(s3) },
      ]);
      const outPath = path.join(dir, 'blockwise.dequant_bf16.tmp.safetensors');

      const insp = await lib.inspectSafetensorsInt8(inPath);
      assert.ok(insp.detectedFormats.includes('int8_blockwise'));
      await lib.dequantizeSafetensorsInt8ToBf16(inPath, outPath, {
        inspection: insp,
        availableDiskBytes: 100 * 1024 * 1024,
      });

      const parsed = readSafetensors(outPath);
      const out1 = parsed.tensorBf16AsFloat('b2d.weight');
      for (let r = 0; r < n1; r += 1) {
        for (let c = 0; c < k1; c += 1) {
          const scale = s1[Math.floor(r / bs1) * 3 + Math.floor(c / bs1)];
          assert.equal(out1[r * k1 + c], lib.bf16ToFloat(lib.floatToBf16Bits(w1[r * k1 + c] * scale)));
        }
      }
      const out2 = parsed.tensorBf16AsFloat('bceil.weight');
      for (let r = 0; r < n2; r += 1) {
        for (let c = 0; c < k2; c += 1) {
          const scale = s2[Math.floor(r / bs2) * 3 + Math.floor(c / bs2)];
          assert.equal(out2[r * k2 + c], lib.bf16ToFloat(lib.floatToBf16Bits(w2[r * k2 + c] * scale)));
        }
      }
      const out3 = parsed.tensorBf16AsFloat('b1d.weight');
      for (let r = 0; r < n3; r += 1) {
        for (let c = 0; c < k3; c += 1) {
          const scale = s3[r * (k3 / g3) + Math.floor(c / g3)];
          assert.equal(out3[r * k3 + c], lib.bf16ToFloat(lib.floatToBf16Bits(w3[r * k3 + c] * scale)));
        }
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('5. INT8 ConvRot 역회전이 그룹 크기 {4, 16, 64, 256} 모두에서 독립 Hadamard 오라클과 일치한다', async () => {
    const dir = mkdtempSync(path.join(os.tmpdir(), 'rona-st-convrot-'));
    try {
      for (const g of [4, 16, 64, 256]) {
        const { filePath, cols, origW, qRot, rowScales } = makeConvrot8Safetensors(dir, `convrot_h${g}.safetensors`, g);
        const outPath = path.join(dir, `convrot_h${g}.dequant_bf16.tmp.safetensors`);

        const insp = await lib.inspectSafetensorsInt8(filePath);
        assert.ok(insp.detectedFormats.includes(`int8_convrot_h${g}`));
        await lib.dequantizeSafetensorsInt8ToBf16(filePath, outPath, {
          inspection: insp,
          availableDiskBytes: 100 * 1024 * 1024,
        });

        const parsed = readSafetensors(outPath);
        assert.equal('dit.attn.comfy_quant' in parsed.header, false);
        assert.equal('dit.attn.weight_scale' in parsed.header, false);

        const restored = parsed.tensorBf16AsFloat('dit.attn.weight');
        assert.equal(restored.length, origW.length);
        let dot = 0, normA = 0, normB = 0, sqErr = 0, rawRotSqErr = 0;
        for (let i = 0; i < origW.length; i += 1) {
          const a = origW[i];
          const b = restored[i];
          dot += a * b;
          normA += a * a;
          normB += b * b;
          sqErr += (a - b) * (a - b);
          const rawDeq = qRot.readInt8(i) * rowScales[Math.floor(i / cols)];
          rawRotSqErr += (a - rawDeq) * (a - rawDeq);
        }
        const cosSim = dot / (Math.sqrt(normA) * Math.sqrt(normB));
        const relRmse = Math.sqrt(sqErr / normA);
        const rawRelRmse = Math.sqrt(rawRotSqErr / normA);
        assert.ok(cosSim > 0.999, `ConvRot H${g} cosine sim too low: ${cosSim}`);
        assert.ok(relRmse < 0.03, `ConvRot H${g} relRMSE too high: ${relRmse}`);
        assert.ok(rawRelRmse > 0.5, `Expected unrotated error >> restored error for H${g}`);
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('6. 미지원 INT8 포맷(w6a8, convrot_w4a4, 스케일 누락, zero_point, 잘못된 convrot_groupsize, shape 불일치)을 거부한다', async () => {
    const dir = mkdtempSync(path.join(os.tmpdir(), 'rona-st-reject-'));
    try {
      const assertReject = async (fileName, tensors, expectedFragment) => {
        const p = writeSyntheticSafetensors(dir, fileName, null, tensors);
        await assert.rejects(
          () => lib.inspectSafetensorsInt8(p),
          (err) => {
            assert.equal(err.code, 'UNSUPPORTED_INT8_FORMAT');
            assert.ok(
              err.message.toLowerCase().includes(expectedFragment.toLowerCase()),
              `Expected '${expectedFragment}' in: ${err.message}`
            );
            return true;
          }
        );
      };

      await assertReject(
        'w6a8.safetensors',
        [
          { name: 'm.weight', dtype: 'I8', shape: [4, 24], data: Buffer.alloc(96) },
          { name: 'm.weight_s_channel', dtype: 'F32', shape: [4], data: floatsToLeBytes([1, 1, 1, 1]) },
          { name: 'm.weight_s_rel', dtype: 'F32', shape: [4, 2], data: floatsToLeBytes(new Array(8).fill(1)) },
          comfyQuantTensor('m', '{"format":"w6a8_int8","group_size":16}'),
        ],
        'w6a8'
      );

      await assertReject(
        'w4a4.safetensors',
        [
          { name: 'm.weight', dtype: 'I8', shape: [4, 32], data: Buffer.alloc(128) },
          { name: 'm.weight_scale', dtype: 'F32', shape: [4], data: floatsToLeBytes([1, 1, 1, 1]) },
          comfyQuantTensor('m', '{"format":"convrot_w4a4"}'),
        ],
        'convrot_w4a4'
      );

      await assertReject(
        'missing_scale.safetensors',
        [{ name: 'm.weight', dtype: 'I8', shape: [4, 8], data: Buffer.alloc(32) }],
        '누락'
      );

      await assertReject(
        'asym.safetensors',
        [
          { name: 'm.weight', dtype: 'I8', shape: [4, 8], data: Buffer.alloc(32) },
          { name: 'm.weight_scale', dtype: 'F32', shape: [4], data: floatsToLeBytes([1, 1, 1, 1]) },
          { name: 'm.weight_zero_point', dtype: 'I8', shape: [4], data: Buffer.alloc(4) },
        ],
        'zero_point'
      );

      await assertReject(
        'bad_convrot.safetensors',
        [
          { name: 'm.weight', dtype: 'I8', shape: [2, 128], data: Buffer.alloc(256) },
          { name: 'm.weight_scale', dtype: 'F32', shape: [2], data: floatsToLeBytes([1, 1]) },
          comfyQuantTensor('m', '{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":128}'),
        ],
        'convrot_groupsize'
      );

      await assertReject(
        'bad_shape.safetensors',
        [
          { name: 'm.weight', dtype: 'I8', shape: [4, 8], data: Buffer.alloc(32) },
          { name: 'm.weight_scale', dtype: 'F32', shape: [3, 3], data: floatsToLeBytes(new Array(9).fill(1)) },
        ],
        'shape'
      );
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('7. 디스크 공간 부족, NaN 스케일, AbortSignal 취소 시 임시 파일을 남기지 않고 안전하게 정리한다', async () => {
    const dir = mkdtempSync(path.join(os.tmpdir(), 'rona-st-cleanup-'));
    try {
      const inPath = writeSyntheticSafetensors(dir, 'space.safetensors', null, [
        { name: 'm.weight', dtype: 'I8', shape: [8, 16], data: Buffer.alloc(128) },
        { name: 'm.weight_scale', dtype: 'F32', shape: [], data: floatsToLeBytes([0.05]) },
      ]);
      const outPath = path.join(dir, 'space.dequant_bf16.tmp.safetensors');
      const insp = await lib.inspectSafetensorsInt8(inPath);

      await assert.rejects(
        () =>
          lib.dequantizeSafetensorsInt8ToBf16(inPath, outPath, {
            inspection: insp,
            availableDiskBytes: insp.requiredDiskBytes - 1,
          }),
        (err) => err.code === 'INSUFFICIENT_DISK_SPACE' && err.message.includes('공간이 부족')
      );
      assert.equal(existsSync(outPath), false);

      const nanIn = writeSyntheticSafetensors(dir, 'nan.safetensors', null, [
        { name: 'm.weight', dtype: 'I8', shape: [4, 8], data: Buffer.alloc(32) },
        { name: 'm.weight_scale', dtype: 'F32', shape: [], data: floatsToLeBytes([Number.NaN]) },
      ]);
      const nanOut = path.join(dir, 'nan.dequant_bf16.tmp.safetensors');
      await assert.rejects(
        () =>
          lib.dequantizeSafetensorsInt8ToBf16(nanIn, nanOut, {
            availableDiskBytes: 100 * 1024 * 1024,
          }),
        (err) => err.code === 'UNSUPPORTED_INT8_FORMAT' && err.message.includes('NaN')
      );
      assert.equal(existsSync(nanOut), false);

      const cancelOut = path.join(dir, 'cancel.dequant_bf16.tmp.safetensors');
      const ac = new AbortController();
      ac.abort();
      await assert.rejects(
        () =>
          lib.dequantizeSafetensorsInt8ToBf16(inPath, cancelOut, {
            inspection: insp,
            availableDiskBytes: 100 * 1024 * 1024,
            signal: ac.signal,
          }),
        (err) => err.code === 'DEQUANT_CANCELLED' && err.message.includes('취소')
      );
      assert.equal(existsSync(cancelOut), false);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('8. 대용량 멀티청크 텐서(>524,288), 중첩 ComfyUI params, 파일 레벨 _quantization_metadata를 스트리밍 처리한다', async () => {
    const dir = mkdtempSync(path.join(os.tmpdir(), 'rona-st-large-'));
    try {
      const rows = 16;
      const cols = 40960; // 655,360 > DEQUANT_CHUNK_ELEMS (524,288)
      const bigW = new Int8Array(rows * cols);
      for (let i = 0; i < bigW.length; i += 1) bigW[i] = (i % 251) - 125;
      const bigScale = 0.015625;

      const crRows = 2, crCols = 32;
      const h16 = buildReferenceRegularHadamard(16);
      const origCr = new Float32Array(crRows * crCols);
      const qCr = new Int8Array(crRows * crCols);
      const sCr = new Float32Array(crRows);
      for (let r = 0; r < crRows; r += 1) {
        const row = new Float32Array(crCols);
        for (let c = 0; c < crCols; c += 1) {
          row[c] = (c === 0 ? 5.0 : (c - 16) * 0.1) * (r === 0 ? 1.0 : -1.0);
          origCr[r * crCols + c] = row[c];
        }
        const rot = referenceMultiplyRowByBlockDiag(row, h16);
        let amax = 0;
        for (let c = 0; c < crCols; c += 1) amax = Math.max(amax, Math.abs(rot[c]));
        sCr[r] = amax / 127.0;
        for (let c = 0; c < crCols; c += 1) {
          qCr[r * crCols + c] = Math.max(-127, Math.min(127, Math.round(rot[c] / sCr[r])));
        }
      }

      const blkW = new Int8Array(12 * 12);
      for (let i = 0; i < blkW.length; i += 1) blkW[i] = (i % 100) - 50;
      const blkS = [0.02, 0.04, 0.06, 0.08];

      const inPath = writeSyntheticSafetensors(
        dir,
        'large_multi.safetensors',
        {
          _quantization_metadata:
            '{"format_version":"1.0","layers":{"meta_blk":{"format":"int8_blockwise","group_size":8}}}',
        },
        [
          { name: 'big.weight', dtype: 'I8', shape: [rows, cols], data: Buffer.from(bigW.buffer) },
          { name: 'big.weight_scale', dtype: 'F32', shape: [1], data: floatsToLeBytes([bigScale]) },
          { name: 'nested_cr.weight', dtype: 'I8', shape: [crRows, crCols], data: Buffer.from(qCr.buffer) },
          { name: 'nested_cr.weight_scale', dtype: 'F32', shape: [crRows, 1], data: floatsToLeBytes(sCr) },
          comfyQuantTensor(
            'nested_cr',
            '{"format":"int8_tensorwise","params":{"convrot":true,"convrot_groupsize":16}}'
          ),
          { name: 'meta_blk.weight', dtype: 'I8', shape: [12, 12], data: Buffer.from(blkW.buffer) },
          { name: 'meta_blk.weight_scale', dtype: 'F32', shape: [2, 2], data: floatsToLeBytes(blkS) },
        ]
      );
      const outPath = path.join(dir, 'large_multi.dequant_bf16.tmp.safetensors');

      const insp = await lib.inspectSafetensorsInt8(inPath);
      assert.equal(insp.int8TensorCount, 3);
      await lib.dequantizeSafetensorsInt8ToBf16(inPath, outPath, {
        inspection: insp,
        availableDiskBytes: insp.requiredDiskBytes + 1024 * 1024,
      });

      const parsed = readSafetensors(outPath);
      const gotBig = parsed.tensorBf16AsFloat('big.weight');
      assert.equal(gotBig.length, bigW.length);
      for (const idx of [0, 1, 524287, 524288, 524289, bigW.length - 1]) {
        assert.equal(gotBig[idx], lib.bf16ToFloat(lib.floatToBf16Bits(bigW[idx] * bigScale)));
      }
      const gotCr = parsed.tensorBf16AsFloat('nested_cr.weight');
      for (let i = 0; i < origCr.length; i += 1) {
        assert.ok(Math.abs(origCr[i] - gotCr[i]) < 0.15, `Nested convrot mismatch at ${i}`);
      }
      const gotBlk = parsed.tensorBf16AsFloat('meta_blk.weight');
      for (let r = 0; r < 12; r += 1) {
        for (let c = 0; c < 12; c += 1) {
          const s = blkS[Math.floor(r / 8) * 2 + Math.floor(c / 8)];
          assert.equal(gotBlk[r * 12 + c], lib.bf16ToFloat(lib.floatToBf16Bits(blkW[r * 12 + c] * s)));
        }
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe('PC GGUF 양자화 변환 · CONVROT8 자동 전처리 · 모델 허브 자동 변환 HTTP API 통합 검증', () => {
  const prevHome = process.env.RONA_PC_SERVER_HOME;
  const prevLoopback = process.env.RONA_MODEL_DOWNLOAD_ALLOW_LOOPBACK;
  let tmpHome;
  let modelsRoot;
  let mockCliLogPath;
  let mockSdCliPath;
  let ctx;
  let server;
  let port;
  let mockHubServer;
  let mockHubPort;

  before(async () => {
    tmpHome = mkdtempSync(path.join(os.tmpdir(), 'rona-pc-gguf-api-'));
    modelsRoot = path.join(tmpHome, 'models');
    mkdirSync(path.join(modelsRoot, 'comfy', 'checkpoints'), { recursive: true });
    mkdirSync(path.join(modelsRoot, 'comfy', 'diffusion_models'), { recursive: true });
    mockCliLogPath = path.join(tmpHome, 'sd-cli-invocations.jsonl');
    mockSdCliPath = path.join(tmpHome, 'mock-sd-cli.mjs');

    // Mock sd-cli script: records arguments, inspects input safetensors header to prove NO I8 remains,
    // emits progress lines, optionally sleeps on slow-cancel file, and writes a valid GGUF v3 file.
    writeFileSync(
      mockSdCliPath,
      `import { appendFileSync, readFileSync, writeFileSync } from 'node:fs';
const args = process.argv.slice(2);
const getArg = (flag) => {
  const idx = args.indexOf(flag);
  return idx >= 0 ? args[idx + 1] : '';
};
const inputPath = getArg('-m');
const outputPath = getArg('-o');
const cliType = getArg('--type');
const rules = getArg('--tensor-type-rules');
let inputDtypes = [];
if (inputPath && (inputPath.endsWith('.safetensors') || inputPath.endsWith('.sft'))) {
  const raw = readFileSync(inputPath);
  const hLen = Number(raw.readBigUInt64LE(0));
  const hdr = JSON.parse(raw.subarray(8, 8 + hLen).toString('utf8'));
  for (const [k, v] of Object.entries(hdr)) {
    if (k === '__metadata__') continue;
    inputDtypes.push({ name: k, dtype: v.dtype });
  }
}
appendFileSync(${JSON.stringify(mockCliLogPath)}, JSON.stringify({
  args,
  inputPath,
  outputPath,
  cliType,
  rules,
  inputDtypes,
}) + '\\n');

if (inputPath.includes('slow_cancel')) {
  process.stderr.write('converting tensor 1/100\\n');
  setTimeout(() => process.exit(0), 60000);
} else {
  process.stderr.write('converting tensor 25/100\\n');
  process.stderr.write('converting tensor 75/100\\n');
  process.stderr.write('converting tensor 100/100\\n');
  // Write valid GGUF v3 binary (>= 1 MiB production floor: magic 'GGUF' + version 3 + tensor_count 1 + kv_count 0)
  const gguf = Buffer.alloc(1024 * 1024 + 64, 0);
  gguf.write('GGUF', 0, 'ascii');
  gguf.writeUInt32LE(3, 4);
  gguf.writeBigUInt64LE(1n, 8);
  gguf.writeBigUInt64LE(0n, 16);
  writeFileSync(outputPath, gguf);
  process.exit(0);
}
`,
      'utf8'
    );

    // Prepare local checkpoint models: CONVROT8 INT8 + BF16 + slow_cancel
    makeConvrot8Safetensors(path.join(modelsRoot, 'comfy', 'checkpoints'), 'CONVROT8.safetensors', 16);
    makeConvrot8Safetensors(path.join(modelsRoot, 'comfy', 'checkpoints'), 'delete_me_int8.safetensors', 16);
    writeSyntheticSafetensors(path.join(modelsRoot, 'comfy', 'checkpoints'), 'slow_cancel.safetensors', null, [
      { name: 'w', dtype: 'F16', shape: [2, 2], data: f16PatternsToLeBytes([0x3c00, 0x3c00, 0x3c00, 0x3c00]) },
    ]);

    // Prepare mock remote hub file (INT8 CONVROT8)
    const remoteDir = path.join(tmpHome, 'remote-hub');
    mkdirSync(remoteDir, { recursive: true });
    const remoteConvrot = makeConvrot8Safetensors(remoteDir, 'hub_convrot8.safetensors', 16);
    const remoteBuf = readFileSync(remoteConvrot.filePath);

    mockHubServer = http.createServer((reqIn, resOut) => {
      if (reqIn.url === '/hub_convrot8.safetensors') {
        resOut.writeHead(200, {
          'Content-Type': 'application/octet-stream',
          'Content-Length': remoteBuf.length,
        });
        resOut.end(remoteBuf);
        return;
      }
      if (reqIn.url === '/slow_download.safetensors') {
        resOut.writeHead(200, {
          'Content-Type': 'application/octet-stream',
          'Content-Length': 1024 * 1024 * 4,
        });
        const chunk = Buffer.alloc(8192, 7);
        const timer = setInterval(() => {
          if (!resOut.writableEnded) resOut.write(chunk);
        }, 25);
        reqIn.on('close', () => clearInterval(timer));
        return;
      }
      resOut.writeHead(404);
      resOut.end('not found');
    });
    await new Promise((r) => mockHubServer.listen(0, '127.0.0.1', r));
    mockHubPort = mockHubServer.address().port;

    process.env.RONA_PC_SERVER_HOME = tmpHome;
    process.env.RONA_MODEL_DOWNLOAD_ALLOW_LOOPBACK = '1';

    ctx = await lib.createContext({
      logger: () => {},
      configOverride: {
        host: '127.0.0.1',
        port: 0,
        comfyui_models_root: path.join(modelsRoot, 'comfy'),
        sd_binary_path: process.execPath,
        sd_binary_prefix_args: [path.join(here, 'mock', 'sd-mock.mjs')],
        sd_cli_binary_path: process.execPath,
        sd_cli_binary_prefix_args: [mockSdCliPath],
        outputs_dir: path.join(tmpHome, 'outputs'),
        runtime_dir: path.join(tmpHome, 'runtime'),
        auth_enabled: false,
      },
    });
    ctx.rescan();
    server = lib.createHttpServer(ctx);
    await new Promise((r) => server.listen(0, '127.0.0.1', r));
    port = server.address().port;
  });

  after(async () => {
    try {
      await ctx.manager.unloadAll();
    } catch {}
    if (server) await new Promise((r) => server.close(r));
    if (mockHubServer) await new Promise((r) => mockHubServer.close(r));
    if (prevHome === undefined) delete process.env.RONA_PC_SERVER_HOME;
    else process.env.RONA_PC_SERVER_HOME = prevHome;
    if (prevLoopback === undefined) delete process.env.RONA_MODEL_DOWNLOAD_ALLOW_LOOPBACK;
    else process.env.RONA_MODEL_DOWNLOAD_ALLOW_LOOPBACK = prevLoopback;
    rmSync(tmpHome, { recursive: true, force: true });
  });

  it('Q8_0 / Q6_K / Q4_K_M / Q4_0 등급별 변환과 CONVROT8 자동 INT8->BF16 역양자화·임시파일 정리·카탈로그 즉시 반영을 검증한다', async () => {
    // Verify /api/status exposes sdCliReady
    const stRes = await req(port, 'GET', '/api/status');
    assert.equal(stRes.status, 200);
    assert.equal(stRes.json.runtime.sdCliReady, true);

    const cases = [
      { grade: 'q8_0', expectedCliType: 'q8_0', expectedSuffix: '-q8_0.gguf' },
      { grade: 'q6_K', expectedCliType: 'q6_K', expectedSuffix: '-q6_K.gguf' },
      { grade: 'q4_K_M', expectedCliType: 'q4_K', expectedSuffix: '-q4_K_M.gguf' },
      { grade: 'q4_0', expectedCliType: 'q4_0', expectedSuffix: '-q4_0.gguf' },
    ];

    const ckptsBefore = (await req(port, 'GET', '/api/models')).json.models.filter(
      (m) => m.category === 'checkpoints'
    );
    const convrotEntry = ckptsBefore.find((m) => m.filename === 'CONVROT8.safetensors');
    assert.ok(convrotEntry, 'CONVROT8.safetensors must exist in /api/models');

    for (const tc of cases) {
      const startRes = await req(port, 'POST', '/api/sd/convert', {
        body: {
          modelId: convrotEntry.id,
          weightType: tc.grade,
          deleteSource: false,
        },
      });
      assert.equal(startRes.status, 202, `Failed to start ${tc.grade}: ${startRes.text}`);
      const jobId = startRes.json.id;

      const doneJob = await waitFor(async () => {
        const poll = await req(port, 'GET', `/api/sd/convert/status?id=${encodeURIComponent(jobId)}`);
        const j = poll.json?.job;
        if (j && (j.status === 'done' || j.status === 'error' || j.status === 'cancelled')) return j;
        return null;
      });

      assert.equal(doneJob.status, 'done', `Convert ${tc.grade} failed: ${doneJob.error}`);
      assert.equal(doneJob.usedInt8Preprocess, true);
      assert.equal(doneJob.cliType, tc.expectedCliType);
      assert.equal(doneJob.weightType, tc.grade);
      assert.ok(doneJob.outputFileName.endsWith(tc.expectedSuffix), `Unexpected filename: ${doneJob.outputFileName}`);
      const expectedOutPath = path.join(modelsRoot, 'comfy', 'checkpoints', doneJob.outputFileName);
      assert.equal(existsSync(expectedOutPath), true);
      assert.equal(doneJob.sourceDeleted, false);
      assert.ok(doneJob.outputModelId, 'Converted GGUF must be registered in catalog with outputModelId');

      // Verify converted file appears immediately in /api/models for PC Lana
      const modelsRes = await req(port, 'GET', '/api/models');
      const ckpts = modelsRes.json.models.filter((m) => m.category === 'checkpoints');
      assert.ok(
        ckpts.some((m) => m.id === doneJob.outputModelId && m.filename.endsWith(tc.expectedSuffix)),
        `Converted ${tc.grade} GGUF missing in /api/models`
      );
    }

    // Inspect mock sd-cli invocation log:
    // Every invocation must have received a BF16 dequantized temp file (0 I8 tensors) and exact Android-compatible rules!
    const invocations = readFileSync(mockCliLogPath, 'utf8')
      .trim()
      .split(/\r?\n/)
      .map((l) => JSON.parse(l));
    assert.equal(invocations.length, 4);

    for (let i = 0; i < cases.length; i += 1) {
      const inv = invocations[i];
      const tc = cases[i];
      assert.equal(inv.cliType, tc.expectedCliType);
      assert.ok(inv.inputPath.endsWith('.dequant_bf16.tmp.safetensors'));
      assert.ok(inv.inputDtypes.length > 0);
      assert.equal(
        inv.inputDtypes.some((t) => t.dtype === 'I8'),
        false,
        `Mock sd-cli must never receive raw I8 tensors for ${tc.grade}`
      );
      assert.ok(
        inv.inputDtypes.some((t) => t.name === 'dit.attn.weight' && t.dtype === 'BF16'),
        'Dequantized weight must be BF16'
      );
      assert.equal(
        inv.rules,
        lib.buildDefaultSdConvertTensorRules(lib.normalizeSdConvertWeightType(tc.grade)),
        `Tensor type rules must match Android/standard rules for ${tc.grade}`
      );
    }

    // Verify all temp files (.dequant_bf16.tmp.safetensors / .tmp) are cleaned up and original CONVROT8.safetensors kept
    const filesInCkpt = readdirSync(path.join(modelsRoot, 'comfy', 'checkpoints'));
    assert.ok(filesInCkpt.includes('CONVROT8.safetensors'));
    assert.equal(
      filesInCkpt.some((f) => f.includes('.dequant_bf16.tmp') || f.endsWith('.tmp')),
      false,
      `Leftover temp files found: ${filesInCkpt.join(', ')}`
    );
  });

  it('deleteSource=true 지정 시 변환·검증 완료 후 원본 safetensors 파일을 안전하게 삭제한다', async () => {
    const srcPath = path.join(modelsRoot, 'comfy', 'checkpoints', 'delete_me_int8.safetensors');
    assert.equal(existsSync(srcPath), true);

    const startRes = await req(port, 'POST', '/api/sd/convert', {
      body: {
        modelRef: 'delete_me_int8.safetensors',
        weightType: 'q4_0',
        deleteSource: true,
      },
    });
    assert.equal(startRes.status, 202, startRes.text);
    const doneJob = await waitFor(async () => {
      const poll = await req(port, 'GET', `/api/sd/convert/status?id=${encodeURIComponent(startRes.json.id)}`);
      const j = poll.json?.job;
      if (j && (j.status === 'done' || j.status === 'error')) return j;
      return null;
    });

    assert.equal(doneJob.status, 'done', doneJob.error || '');
    assert.equal(doneJob.sourceDeleted, true);
    assert.equal(existsSync(srcPath), false);
    assert.equal(existsSync(path.join(modelsRoot, 'comfy', 'checkpoints', doneJob.outputFileName)), true);
  });

  it('변환 진행 중 /api/sd/convert/cancel 요청 시 실행 프로세스를 종료하고 임시 파일을 정리한다', async () => {
    const startRes = await req(port, 'POST', '/api/sd/convert', {
      body: {
        modelRef: 'slow_cancel.safetensors',
        weightType: 'q8_0',
      },
    });
    assert.equal(startRes.status, 202);
    const jobId = startRes.json.id;

    await waitFor(async () => {
      const poll = await req(port, 'GET', `/api/sd/convert/status?id=${encodeURIComponent(jobId)}`);
      return poll.json?.job?.stage === 'quantizing';
    });

    const cancelRes = await req(port, 'POST', '/api/sd/convert/cancel', { body: { id: jobId } });
    assert.equal(cancelRes.status, 200);
    assert.equal(cancelRes.json.ok, true);

    const finalJob = await waitFor(async () => {
      const poll = await req(port, 'GET', `/api/sd/convert/status?id=${encodeURIComponent(jobId)}`);
      const j = poll.json?.job;
      return j && (j.status === 'cancelled' || j.status === 'error') ? j : null;
    });
    assert.equal(finalJob.status, 'cancelled');

    const files = readdirSync(path.join(modelsRoot, 'comfy', 'checkpoints'));
    assert.equal(files.some((f) => f.includes('slow_cancel') && f.endsWith('.tmp')), false);
  });

  it('/api/models/download로 INT8 safetensors 다운로드 후 autoConvertGguf=true 시 자동으로 역양자화+GGUF 변환까지 완료한다', async () => {
    const dlStart = await req(port, 'POST', '/api/models/download', {
      body: {
        url: `http://127.0.0.1:${mockHubPort}/hub_convrot8.safetensors`,
        fileName: 'hub_convrot8.safetensors',
        displayName: 'Hub ConvRot8',
        category: 'checkpoints',
        autoConvertGguf: true,
        convertWeightType: 'q6_K',
        deleteSourceAfterConvert: true,
      },
    });
    assert.equal(dlStart.status, 202, dlStart.text);

    const finalState = await waitFor(async () => {
      const st = await req(port, 'GET', '/api/models/download/status');
      const dl = st.json?.latest;
      const conv = st.json?.convert;
      if (!dl) return null;
      if (dl.status === 'error') return { dl, conv };
      if (dl.status === 'done' && conv && (conv.status === 'done' || conv.status === 'error')) {
        return { dl, conv };
      }
      return null;
    });

    assert.equal(finalState.dl.status, 'done', finalState.dl.error || '');
    assert.ok(finalState.dl.convertJobId);
    assert.equal(finalState.conv.status, 'done', finalState.conv.error || '');
    assert.equal(finalState.conv.usedInt8Preprocess, true);
    assert.equal(finalState.conv.weightType, 'q6_K');
    assert.equal(finalState.conv.sourceDeleted, true);
    const convertedHubPath = path.join(modelsRoot, 'comfy', 'checkpoints', finalState.conv.outputFileName);
    assert.equal(existsSync(convertedHubPath), true);
    assert.equal(existsSync(path.join(modelsRoot, 'comfy', 'checkpoints', 'hub_convrot8.safetensors')), false);

    // Also test download cancel cleans up .part file
    const slowDl = await req(port, 'POST', '/api/models/download', {
      body: {
        url: `http://127.0.0.1:${mockHubPort}/slow_download.safetensors`,
        fileName: 'slow_download.safetensors',
        category: 'checkpoints',
      },
    });
    assert.equal(slowDl.status, 202);
    await sleep(100);
    const cancelDl = await req(port, 'POST', '/api/models/download/cancel');
    assert.equal(cancelDl.status, 200);
    await waitFor(async () => {
      const st = await req(port, 'GET', '/api/models/download/status');
      return st.json?.latest?.status === 'cancelled';
    });
    const ckptFiles = readdirSync(path.join(modelsRoot, 'comfy', 'checkpoints'));
    assert.equal(ckptFiles.some((f) => f.endsWith('.part')), false);
  });
});
