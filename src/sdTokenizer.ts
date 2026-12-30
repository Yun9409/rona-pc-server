import { closeSync, existsSync, fstatSync, mkdirSync, openSync, readFileSync, readSync, renameSync, rmSync, statSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { invalidateModelScanCache } from './modelScanner';
import type { ModelCatalog, ModelEntry } from './types';

const QWEN35_PRE_REGEX =
  "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
const QWEN35_HF_URL = 'https://huggingface.co/Qwen/Qwen3.5-9B/resolve/main/tokenizer.json';
const GGUF_SCALAR_SIZE: Record<number, number> = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };

const MOSS_MODEL_RE = /(?:^|[^a-z0-9])moss(?:image|[-_ ]?image)?(?:[^a-z]|$)/i;
const QWEN35_ENCODER_RE = /(?:^|[^a-z0-9])moss(?:image|[-_ ]?image)?(?:[^a-z]|$)|qwen[-_ .]?3[._-]?5/i;

class GgufReader {
  private fd: number;
  private fileSize: number;
  private filePos = 0;
  private buf = Buffer.alloc(0);
  private off = 0;
  private readonly chunkSize = 4 * 1024 * 1024;

  constructor(filePath: string) {
    this.fd = openSync(filePath, 'r');
    this.fileSize = fstatSync(this.fd).size;
  }

  close() {
    try {
      closeSync(this.fd);
    } catch {
      /* 무시 */
    }
  }

  private ensure(n: number) {
    if (n < 0 || n > 128 * 1024 * 1024) throw new Error('GGUF 필드 크기 초과');
    if (this.buf.length - this.off >= n) return;
    const rem = this.buf.subarray(this.off);
    const need = Math.max(this.chunkSize, n - rem.length);
    const toRead = Math.min(need, this.fileSize - this.filePos);
    if (rem.length + toRead < n) throw new Error('GGUF EOF');
    const chunk = Buffer.alloc(toRead);
    const got = readSync(this.fd, chunk, 0, toRead, this.filePos);
    this.filePos += got;
    this.buf = Buffer.concat([rem, chunk.subarray(0, got)]);
    this.off = 0;
    if (this.buf.length < n) throw new Error('GGUF EOF');
  }

  readBytes(n: number): Buffer {
    this.ensure(n);
    const slice = this.buf.subarray(this.off, this.off + n);
    this.off += n;
    return slice;
  }

  readU8(): number {
    this.ensure(1);
    const v = this.buf.readUInt8(this.off);
    this.off += 1;
    return v;
  }

  readU32(): number {
    this.ensure(4);
    const v = this.buf.readUInt32LE(this.off);
    this.off += 4;
    return v;
  }

  readI32(): number {
    this.ensure(4);
    const v = this.buf.readInt32LE(this.off);
    this.off += 4;
    return v;
  }

  readU64(): number {
    this.ensure(8);
    const v = Number(this.buf.readBigUInt64LE(this.off));
    this.off += 8;
    return v;
  }

  readString(): string {
    const len = this.readU64();
    if (len > 16 * 1024 * 1024) throw new Error('GGUF 문자열 길이 초과');
    this.ensure(len);
    const s = this.buf.toString('utf8', this.off, this.off + len);
    this.off += len;
    return s;
  }

  skip(n: number) {
    if (n <= 0) return;
    const avail = this.buf.length - this.off;
    if (n <= avail) {
      this.off += n;
      return;
    }
    this.filePos += n - avail;
    if (this.filePos > this.fileSize) throw new Error('GGUF EOF');
    this.buf = Buffer.alloc(0);
    this.off = 0;
  }

  skipValue(type: number) {
    if (type === 8) {
      this.skip(this.readU64());
      return;
    }
    if (type === 9) {
      const et = this.readU32();
      const count = this.readU64();
      const sz = GGUF_SCALAR_SIZE[et];
      if (sz) {
        this.skip(count * sz);
      } else if (et === 8) {
        for (let i = 0; i < count; i += 1) this.skip(this.readU64());
      } else {
        throw new Error(`지원하지 않는 GGUF 배열 타입: ${et}`);
      }
      return;
    }
    const sz = GGUF_SCALAR_SIZE[type];
    if (!sz) throw new Error(`지원하지 않는 GGUF 타입: ${type}`);
    this.skip(sz);
  }
}

/** GGUF 헤더에서 Qwen3.5 아키텍처 또는 Qwen3.5 토크나이저 메타데이터 포함 여부를 빠르게 확인합니다. */
export function isQwen35Gguf(filePath: string): boolean {
  if (!filePath.toLowerCase().endsWith('.gguf') || !existsSync(filePath)) return false;
  let r: GgufReader | null = null;
  try {
    if (statSync(filePath).size < 64) return false;
    r = new GgufReader(filePath);
    if (r.readBytes(4).toString('utf8') !== 'GGUF') return false;
    const ver = r.readU32();
    if (ver < 2 || ver > 3) return false;
    r.readU64(); // nTensors
    const nKv = Math.min(r.readU64(), 256);
    for (let i = 0; i < nKv; i += 1) {
      const key = r.readString();
      const type = r.readU32();
      if (type === 8 && (key === 'general.architecture' || key === 'tokenizer.ggml.pre')) {
        const val = r.readString().toLowerCase();
        if (val === 'qwen35' || val.startsWith('qwen3.5') || val.startsWith('qwen35')) return true;
      } else {
        r.skipValue(type);
      }
    }
    return false;
  } catch {
    return false;
  } finally {
    r?.close();
  }
}

/** Qwen3.5 GGUF 내장 메타데이터(tokens · token_type · merges)에서 HuggingFace tokenizer.json을 추출합니다. */
export function extractQwen35TokenizerFromGguf(ggufPath: string, outPath: string): boolean {
  if (!ggufPath.toLowerCase().endsWith('.gguf') || !existsSync(ggufPath)) return false;
  let r: GgufReader | null = null;
  try {
    if (statSync(ggufPath).size < 1024) return false;
    r = new GgufReader(ggufPath);
    if (r.readBytes(4).toString('utf8') !== 'GGUF') return false;
    const ver = r.readU32();
    if (ver < 2 || ver > 3) return false;
    r.readU64(); // nTensors
    const nKv = r.readU64();
    let arch = '';
    let pre = '';
    let nfc = 1;
    let tokens: string[] | null = null;
    let tokenTypes: Int32Array | null = null;
    let merges: string[] | null = null;

    for (let i = 0; i < nKv; i += 1) {
      const key = r.readString();
      const type = r.readU32();
      if (type === 8 && (key === 'general.architecture' || key === 'tokenizer.ggml.pre')) {
        const val = r.readString();
        if (key === 'general.architecture') arch = val.toLowerCase();
        else pre = val.toLowerCase();
      } else if (type === 9 && key === 'tokenizer.ggml.tokens') {
        const et = r.readU32();
        const count = r.readU64();
        if (et !== 8 || count < 1000) return false;
        tokens = new Array<string>(count);
        for (let j = 0; j < count; j += 1) tokens[j] = r.readString();
      } else if (type === 9 && key === 'tokenizer.ggml.merges') {
        const et = r.readU32();
        const count = r.readU64();
        if (et !== 8 || count < 1000) return false;
        merges = new Array<string>(count);
        for (let j = 0; j < count; j += 1) merges[j] = r.readString();
      } else if (type === 9 && key === 'tokenizer.ggml.token_type') {
        const et = r.readU32();
        const count = r.readU64();
        if (et !== 5) {
          const sz = GGUF_SCALAR_SIZE[et];
          if (sz) r.skip(count * sz);
          else return false;
        } else {
          tokenTypes = new Int32Array(count);
          for (let j = 0; j < count; j += 1) tokenTypes[j] = r.readI32();
        }
      } else if (key === 'tokenizer.ggml.normalizer.nfc' && GGUF_SCALAR_SIZE[type] === 1) {
        nfc = r.readU8();
      } else {
        r.skipValue(type);
      }
    }
    if (!tokens || !merges) return false;
    if (arch && pre && !arch.startsWith('qwen35') && !pre.startsWith('qwen35')) return false;

    const vocab: Record<string, number> = Object.create(null);
    const added_tokens: Array<{
      id: number;
      content: string;
      single_word: boolean;
      lstrip: boolean;
      rstrip: boolean;
      normalized: boolean;
      special: boolean;
    }> = [];
    for (let i = 0; i < tokens.length; i += 1) {
      const tt = tokenTypes ? tokenTypes[i] : 1;
      if (tt === 3 || tt === 4) {
        added_tokens.push({
          id: i,
          content: tokens[i],
          single_word: false,
          lstrip: false,
          rstrip: false,
          normalized: false,
          special: tt === 3,
        });
      } else if (tt === 1) {
        vocab[tokens[i]] = i;
      }
    }
    if (Object.keys(vocab).length < 1000) return false;

    const doc = {
      version: '1.0',
      truncation: null,
      padding: null,
      added_tokens,
      normalizer: nfc ? { type: 'NFC' } : null,
      pre_tokenizer: {
        type: 'Sequence',
        pretokenizers: [
          { type: 'Split', pattern: { Regex: QWEN35_PRE_REGEX }, behavior: 'Isolated', invert: false },
          { type: 'ByteLevel', add_prefix_space: false, trim_offsets: true, use_regex: false },
        ],
      },
      post_processor: { type: 'ByteLevel', add_prefix_space: false, trim_offsets: false, use_regex: false },
      decoder: { type: 'ByteLevel', add_prefix_space: true, trim_offsets: true, use_regex: true },
      model: {
        type: 'BPE',
        dropout: null,
        unk_token: null,
        continuing_subword_prefix: '',
        end_of_word_suffix: '',
        fuse_unk: false,
        byte_fallback: false,
        ignore_merges: false,
        vocab,
        merges: merges.map((m) => {
          const sp = m.indexOf(' ');
          return sp >= 0 ? [m.slice(0, sp), m.slice(sp + 1)] : m;
        }),
      },
    };

    mkdirSync(path.dirname(outPath), { recursive: true });
    const tmp = `${outPath}.tmp.${process.pid}.${Date.now()}`;
    writeFileSync(tmp, JSON.stringify(doc), 'utf8');
    renameSync(tmp, outPath);
    return true;
  } catch {
    return false;
  } finally {
    r?.close();
  }
}

export function isValidQwen35TokenizerFile(filePath: string): boolean {
  try {
    if (!existsSync(filePath) || statSync(filePath).size < 1024 * 1024) return false;
    const j = JSON.parse(readFileSync(filePath, 'utf8')) as {
      model?: { type?: string; vocab?: Record<string, unknown> };
    };
    return j?.model?.type === 'BPE' && Boolean(j.model.vocab) && Object.keys(j.model.vocab as Record<string, unknown>).length >= 200000;
  } catch {
    return false;
  }
}

async function downloadQwen35Tokenizer(outPath: string, signal?: AbortSignal): Promise<boolean> {
  const ac = new AbortController();
  const timer = setTimeout(() => ac.abort(), 45000);
  const onAbort = () => ac.abort();
  signal?.addEventListener('abort', onAbort, { once: true });
  const tmp = `${outPath}.dl.${process.pid}.${Date.now()}`;
  try {
    const res = await fetch(QWEN35_HF_URL, {
      headers: { 'User-Agent': 'rona-pc-server' },
      redirect: 'follow',
      signal: ac.signal,
    });
    if (!res.ok) return false;
    const text = await res.text();
    const parsed = JSON.parse(text) as { model?: { type?: string; vocab?: Record<string, unknown> } };
    if (parsed?.model?.type !== 'BPE' || !parsed.model.vocab || Object.keys(parsed.model.vocab).length < 200000) {
      return false;
    }
    mkdirSync(path.dirname(outPath), { recursive: true });
    writeFileSync(tmp, text, 'utf8');
    renameSync(tmp, outPath);
    return true;
  } catch {
    rmSync(tmp, { force: true });
    return false;
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener('abort', onAbort);
  }
}

export function needsQwen35Tokenizer(model: ModelEntry, llmEncoder: ModelEntry | null): boolean {
  if (!llmEncoder) return false;
  const modelHay = `${model.displayName} ${model.filename} ${model.relativePath}`;
  if (MOSS_MODEL_RE.test(modelHay)) return true;
  const encHay = `${llmEncoder.displayName} ${llmEncoder.filename} ${llmEncoder.relativePath}`;
  if (QWEN35_ENCODER_RE.test(encHay)) return true;
  if (llmEncoder.absolutePath.toLowerCase().endsWith('.gguf') && isQwen35Gguf(llmEncoder.absolutePath)) return true;
  return false;
}

/**
 * MOSS-Image / Qwen3.5 텍스트 인코더에 필요한 tokenizer.json 경로를 자동으로 준비합니다.
 * 우선순위: 스캔된 토크나이저 파일 -> runtime/tokenizers 캐시 -> GGUF 오프라인 추출 -> 공식 HuggingFace 내려받기.
 */
export async function resolveAutoSdTokenizer(opts: {
  model: ModelEntry;
  llmEncoder: ModelEntry | null;
  catalog: ModelCatalog;
  runtimeDir: string;
  extraArgs?: string;
  signal?: AbortSignal;
  log?: (msg: string) => void;
}): Promise<{ path?: string; warning?: string }> {
  if (opts.extraArgs && /(?:^|\s)--tokenizer(?:\s|=|$)/.test(opts.extraArgs)) return {};
  if (!needsQwen35Tokenizer(opts.model, opts.llmEncoder)) return {};

  // 1) 모델 폴더에서 스캔된 Qwen3.5 / MOSS 토크나이저 JSON 탐색
  const jsonCandidates = opts.catalog.models
    .filter((m) => m.category === 'text_encoders' && m.filename.toLowerCase().endsWith('.json'))
    .sort((a, b) => {
      const score = (x: ModelEntry) =>
        (/qwen.*3[._-]?5|moss/i.test(x.filename) ? 2 : 0) + (/^tokenizer\.json$/i.test(x.filename) ? 1 : 0);
      return score(b) - score(a);
    });
  for (const cand of jsonCandidates) {
    if (isValidQwen35TokenizerFile(cand.absolutePath)) {
      return { path: cand.absolutePath };
    }
  }

  // 2) runtime/tokenizers 캐시 확인
  const cached = path.join(opts.runtimeDir, 'tokenizers', 'qwen35-tokenizer.json');
  if (isValidQwen35TokenizerFile(cached)) {
    return { path: cached };
  }

  // 3) 선택된 LLM 인코더(GGUF) 또는 같은 폴더의 Qwen3.5 GGUF에서 오프라인 추출
  const ggufSources: string[] = [];
  if (opts.llmEncoder?.absolutePath.toLowerCase().endsWith('.gguf')) {
    ggufSources.push(opts.llmEncoder.absolutePath);
  }
  for (const m of opts.catalog.models) {
    if (
      m.category === 'text_encoders' &&
      m.absolutePath.toLowerCase().endsWith('.gguf') &&
      !ggufSources.includes(m.absolutePath) &&
      (QWEN35_ENCODER_RE.test(m.filename) || isQwen35Gguf(m.absolutePath))
    ) {
      ggufSources.push(m.absolutePath);
    }
  }
  for (const src of ggufSources) {
    if (extractQwen35TokenizerFromGguf(src, cached)) {
      opts.log?.(`Qwen3.5 토크나이저를 GGUF에서 자동 추출해 캐시했습니다: ${cached}`);
      return { path: cached };
    }
  }

  // 4) safetensors 전용 환경: 공식 Qwen3.5 tokenizer.json 자동 내려받기 후 캐시
  opts.log?.('MOSS-Image용 Qwen3.5 tokenizer.json을 내려받아 캐시하는 중입니다.');
  if (await downloadQwen35Tokenizer(cached, opts.signal)) {
    invalidateModelScanCache();
    opts.log?.(`Qwen3.5 토크나이저 준비 완료: ${cached}`);
    return { path: cached };
  }

  return {
    warning:
      'MOSS-Image 모델에는 Qwen3.5 tokenizer.json이 필요합니다. 텍스트 인코더 폴더에 tokenizer.json을 두거나 네트워크 연결을 확인해 주세요.',
  };
}
