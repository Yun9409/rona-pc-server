import zlib from 'node:zlib';

export const MAX_PDF_INFLATE_BYTES = 32 * 1024 * 1024;
export const DEFAULT_CHUNK_CHARS = 420;
export const DEFAULT_OVERLAP_CHARS = 60;

export interface KoreanDocumentChunk {
  index: number;
  title: string;
  content: string;
  pageStart: number;
  pageEnd: number;
  charCount: number;
}

export interface PdfExtractionResult {
  ok: boolean;
  pages: string[];
  text: string;
  pageCount: number;
  scannedOrEmpty?: boolean;
  warning?: string;
}

export interface ParsedKoreanDocumentResult {
  ok: boolean;
  fileName: string;
  format: 'pdf' | 'txt' | 'md';
  pageCount: number;
  totalChars: number;
  removedRepeatedLines: number;
  scannedOrEmpty?: boolean;
  warning?: string;
  chunks: KoreanDocumentChunk[];
}

export interface ParseKoreanDocumentInput {
  fileName: string;
  mimeType?: string;
  contentBase64?: string;
  text?: string;
  chunkChars?: number;
  overlapChars?: number;
}

/**
 * UTF-8(BOM 제거) / UTF-16 / EUC-KR(CP949) 자동 감지 디코딩 후
 * 분리된 한글 자모(NFD)를 NFC로 정규화합니다.
 */
export function decodeKoreanTextBuffer(buf: Buffer): string {
  if (buf.length === 0) return '';

  // UTF-8 BOM
  if (buf.length >= 3 && buf[0] === 0xef && buf[1] === 0xbb && buf[2] === 0xbf) {
    return normalizeDecodedText(buf.subarray(3).toString('utf8'));
  }
  // UTF-16LE BOM
  if (buf.length >= 2 && buf[0] === 0xff && buf[1] === 0xfe) {
    return normalizeDecodedText(buf.subarray(2).toString('utf16le'));
  }
  // UTF-16BE BOM
  if (buf.length >= 2 && buf[0] === 0xfe && buf[1] === 0xff) {
    const body = Buffer.from(buf.subarray(2));
    if (body.length % 2 === 1) body.subarray(0, body.length - 1);
    const even = body.length % 2 === 0 ? body : body.subarray(0, body.length - 1);
    even.swap16();
    return normalizeDecodedText(even.toString('utf16le'));
  }

  let decoded = '';
  try {
    decoded = new TextDecoder('utf-8', { fatal: true }).decode(buf);
  } catch {
    try {
      decoded = new TextDecoder('euc-kr', { fatal: false }).decode(buf);
    } catch {
      decoded = new TextDecoder('utf-8', { fatal: false }).decode(buf);
    }
  }
  return normalizeDecodedText(decoded);
}

function normalizeDecodedText(raw: string): string {
  return raw
    .replace(/\uFEFF/g, '')
    .replace(/\u0000/g, '')
    .replace(/\r\n/g, '\n')
    .replace(/\r/g, '\n')
    .normalize('NFC');
}

// ───────────────────── 순수 TS PDF 텍스트 추출기 (node:zlib) ─────────────────────

interface ToUnicodeCMap {
  byLen: Map<number, Map<string, string>>;
  lengthsDesc: number[];
}

function createEmptyCMap(): ToUnicodeCMap {
  return { byLen: new Map(), lengthsDesc: [] };
}

function addCMapEntry(cmap: ToUnicodeCMap, srcHexRaw: string, unicodeStr: string): void {
  const srcHex = srcHexRaw.replace(/\s+/g, '').toUpperCase();
  if (!srcHex || srcHex.length % 2 !== 0 || !unicodeStr) return;
  let bucket = cmap.byLen.get(srcHex.length);
  if (!bucket) {
    bucket = new Map();
    cmap.byLen.set(srcHex.length, bucket);
    cmap.lengthsDesc = [...cmap.byLen.keys()].sort((a, b) => b - a);
  }
  bucket.set(srcHex, unicodeStr);
}

function mergeCMaps(cmaps: ToUnicodeCMap[]): ToUnicodeCMap {
  const merged = createEmptyCMap();
  for (const cm of cmaps) {
    for (const [, bucket] of cm.byLen) {
      for (const [k, v] of bucket) {
        addCMapEntry(merged, k, v);
      }
    }
  }
  return merged;
}

function decodeUtf16BeHex(hexRaw: string): string {
  const clean = hexRaw.replace(/\s+/g, '');
  if (!clean) return '';
  const padded = clean.length % 2 === 0 ? clean : `${clean}0`;
  const raw = Buffer.from(padded, 'hex');
  if (raw.length === 1) {
    return String.fromCharCode(raw[0]);
  }
  const start = raw.length >= 2 && raw[0] === 0xfe && raw[1] === 0xff ? 2 : 0;
  const slice = Buffer.from(raw.subarray(start));
  const evenLen = slice.length - (slice.length % 2);
  if (evenLen <= 0) return '';
  const even = slice.subarray(0, evenLen);
  even.swap16();
  return even.toString('utf16le');
}

function incrementHexCode(baseHex: string, offset: number): string {
  const clean = baseHex.replace(/\s+/g, '').toUpperCase();
  const val = parseInt(clean, 16) + offset;
  return val.toString(16).toUpperCase().padStart(clean.length, '0');
}

const MAX_CMAP_TOTAL_ENTRIES = 65_536;

function parseToUnicodeCMap(cmapText: string): ToUnicodeCMap {
  const cmap = createEmptyCMap();
  let totalAdded = 0;

  const bfCharRe = /beginbfchar([\s\S]*?)endbfchar/g;
  let match: RegExpExecArray | null;
  while ((match = bfCharRe.exec(cmapText)) !== null && totalAdded < MAX_CMAP_TOTAL_ENTRIES) {
    const body = match[1];
    const pairRe = /<([0-9A-Fa-f\s]+)>\s*<([0-9A-Fa-f\s]+)>/g;
    let p: RegExpExecArray | null;
    while ((p = pairRe.exec(body)) !== null && totalAdded < MAX_CMAP_TOTAL_ENTRIES) {
      const dst = decodeUtf16BeHex(p[2]);
      if (dst) {
        addCMapEntry(cmap, p[1], dst);
        totalAdded += 1;
      }
    }
  }

  const bfRangeRe = /beginbfrange([\s\S]*?)endbfrange/g;
  while ((match = bfRangeRe.exec(cmapText)) !== null && totalAdded < MAX_CMAP_TOTAL_ENTRIES) {
    const body = match[1];
    const entryRe = /<([0-9A-Fa-f\s]+)>\s*<([0-9A-Fa-f\s]+)>\s*(?:\[([\s\S]*?)\]|<([0-9A-Fa-f\s]+)>)/g;
    let r: RegExpExecArray | null;
    while ((r = entryRe.exec(body)) !== null && totalAdded < MAX_CMAP_TOTAL_ENTRIES) {
      const startHex = r[1].replace(/\s+/g, '').toUpperCase();
      const endHex = r[2].replace(/\s+/g, '').toUpperCase();
      const startCode = parseInt(startHex, 16);
      const endCode = parseInt(endHex, 16);
      if (!Number.isFinite(startCode) || !Number.isFinite(endCode) || endCode < startCode) continue;
      const remaining = MAX_CMAP_TOTAL_ENTRIES - totalAdded;
      const count = Math.min(endCode - startCode + 1, remaining, 65536);

      if (r[3] !== undefined) {
        const arrItems = [...r[3].matchAll(/<([0-9A-Fa-f\s]+)>/g)];
        for (let i = 0; i < Math.min(count, arrItems.length); i++) {
          const srcKey = (startCode + i).toString(16).toUpperCase().padStart(startHex.length, '0');
          const dst = decodeUtf16BeHex(arrItems[i][1]);
          if (dst) {
            addCMapEntry(cmap, srcKey, dst);
            totalAdded += 1;
          }
        }
      } else if (r[4] !== undefined) {
        const dstBaseHex = r[4].replace(/\s+/g, '').toUpperCase();
        for (let i = 0; i < count; i++) {
          const srcKey = (startCode + i).toString(16).toUpperCase().padStart(startHex.length, '0');
          const dstHex = incrementHexCode(dstBaseHex, i);
          const dst = decodeUtf16BeHex(dstHex);
          if (dst) {
            addCMapEntry(cmap, srcKey, dst);
            totalAdded += 1;
          }
        }
      }
    }
  }

  return cmap;
}

function decodeHexWithCMap(hexClean: string, cmap: ToUnicodeCMap): { text: string; hitRatio: number } {
  if (!hexClean || cmap.lengthsDesc.length === 0) return { text: '', hitRatio: 0 };
  const upper = hexClean.toUpperCase();
  let pos = 0;
  let hits = 0;
  let total = 0;
  let out = '';

  while (pos < upper.length) {
    let matched = false;
    for (const len of cmap.lengthsDesc) {
      if (pos + len > upper.length) continue;
      const key = upper.slice(pos, pos + len);
      const mapped = cmap.byLen.get(len)?.get(key);
      if (mapped !== undefined) {
        out += mapped;
        pos += len;
        hits += 1;
        total += 1;
        matched = true;
        break;
      }
    }
    if (!matched) {
      const step = Math.min(2, upper.length - pos);
      const byteVal = parseInt(upper.slice(pos, pos + step), 16);
      if (Number.isFinite(byteVal) && byteVal >= 0x20 && byteVal <= 0x7e) {
        out += String.fromCharCode(byteVal);
      }
      pos += step;
      total += 1;
    }
  }
  return { text: out, hitRatio: total > 0 ? hits / total : 0 };
}

function looksLikeUtf16BeHex(hexClean: string): boolean {
  if (hexClean.length < 4 || hexClean.length % 4 !== 0) return false;
  let unicodeLikeUnits = 0;
  const totalUnits = hexClean.length / 4;
  for (let i = 0; i < hexClean.length; i += 4) {
    const code = parseInt(hexClean.slice(i, i + 4), 16);
    const isAscii16 = code === 0x000a || code === 0x000d || code === 0x0009 || (code >= 0x0020 && code <= 0x007e);
    const isHangul =
      (code >= 0xac00 && code <= 0xd7a3) ||
      (code >= 0x1100 && code <= 0x11ff) ||
      (code >= 0x3130 && code <= 0x318f);
    const isCjkOrPunct =
      (code >= 0x3000 && code <= 0x303f) ||
      (code >= 0x4e00 && code <= 0x9fff) ||
      (code >= 0xff00 && code <= 0xffef) ||
      (code >= 0x2000 && code <= 0x206f);
    if (isAscii16 || isHangul || isCjkOrPunct) {
      unicodeLikeUnits += 1;
    }
  }
  return unicodeLikeUnits / totalUnits >= 0.7;
}

function decodePdfHexString(hexRaw: string, primaryCMap?: ToUnicodeCMap, fallbackCMap?: ToUnicodeCMap): string {
  const clean = hexRaw.replace(/\s+/g, '');
  if (!clean) return '';
  if (clean.toUpperCase().startsWith('FEFF')) {
    return decodeUtf16BeHex(clean);
  }
  if (primaryCMap && primaryCMap.lengthsDesc.length > 0) {
    const res = decodeHexWithCMap(clean, primaryCMap);
    if (res.hitRatio >= 0.45) return res.text;
  }
  if (fallbackCMap && fallbackCMap.lengthsDesc.length > 0) {
    const res = decodeHexWithCMap(clean, fallbackCMap);
    if (res.hitRatio >= 0.45) return res.text;
  }
  if (looksLikeUtf16BeHex(clean)) {
    return decodeUtf16BeHex(clean);
  }
  const padded = clean.length % 2 === 0 ? clean : `${clean}0`;
  const bytes = Buffer.from(padded, 'hex');
  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(bytes);
  } catch {
    return bytes.toString('latin1');
  }
}

function unescapePdfLiteralBytes(rawLiteral: string): Buffer {
  const out: number[] = [];
  for (let i = 0; i < rawLiteral.length; i++) {
    const ch = rawLiteral.charCodeAt(i);
    if (ch !== 0x5c /* \ */) {
      out.push(ch & 0xff);
      continue;
    }
    i += 1;
    if (i >= rawLiteral.length) break;
    const next = rawLiteral[i];
    if (next === 'n') out.push(0x0a);
    else if (next === 'r') out.push(0x0d);
    else if (next === 't') out.push(0x09);
    else if (next === 'b') out.push(0x08);
    else if (next === 'f') out.push(0x0c);
    else if (next === '(' || next === ')' || next === '\\') out.push(next.charCodeAt(0));
    else if (next === '\r') {
      if (rawLiteral[i + 1] === '\n') i += 1;
    } else if (next === '\n') {
      /* 줄 연결 이스케이프 */
    } else if (next >= '0' && next <= '7') {
      let oct = next;
      if (i + 1 < rawLiteral.length && rawLiteral[i + 1] >= '0' && rawLiteral[i + 1] <= '7') {
        oct += rawLiteral[++i];
      }
      if (i + 1 < rawLiteral.length && rawLiteral[i + 1] >= '0' && rawLiteral[i + 1] <= '7') {
        oct += rawLiteral[++i];
      }
      out.push(parseInt(oct, 8) & 0xff);
    } else {
      out.push(next.charCodeAt(0) & 0xff);
    }
  }
  return Buffer.from(out);
}

function decodePdfLiteralString(
  rawLiteral: string,
  primaryCMap?: ToUnicodeCMap,
  fallbackCMap?: ToUnicodeCMap
): string {
  const bytes = unescapePdfLiteralBytes(rawLiteral);
  if (bytes.length === 0) return '';
  if (bytes.length >= 2 && bytes[0] === 0xfe && bytes[1] === 0xff) {
    return decodeUtf16BeHex(bytes.toString('hex'));
  }
  if (primaryCMap && primaryCMap.lengthsDesc.length > 0) {
    const res = decodeHexWithCMap(bytes.toString('hex'), primaryCMap);
    if (res.hitRatio >= 0.5) return res.text;
  }
  if (fallbackCMap && fallbackCMap.lengthsDesc.length > 0) {
    const res = decodeHexWithCMap(bytes.toString('hex'), fallbackCMap);
    if (res.hitRatio >= 0.5) return res.text;
  }
  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(bytes);
  } catch {
    return bytes.toString('latin1');
  }
}

type PdfToken =
  | { kind: 'literal'; value: string }
  | { kind: 'hex'; value: string }
  | { kind: 'name'; value: string }
  | { kind: 'number'; value: number }
  | { kind: 'array'; items: PdfToken[] }
  | { kind: 'op'; value: string };

function tokenizePdfContentStream(src: string): PdfToken[] {
  const tokens: PdfToken[] = [];
  const len = src.length;
  let i = 0;

  const skipWsAndComments = () => {
    while (i < len) {
      const c = src[i];
      if (c === '%') {
        while (i < len && src[i] !== '\n' && src[i] !== '\r') i += 1;
      } else if (c === ' ' || c === '\t' || c === '\n' || c === '\r' || c === '\f' || c === '\0') {
        i += 1;
      } else {
        break;
      }
    }
  };

  const MAX_PDF_ARRAY_DEPTH = 64;

  const readOne = (arrayDepth = 0): PdfToken | null => {
    skipWsAndComments();
    if (i >= len) return null;
    const c = src[i];

    // 리터럴 문자열 (...)
    if (c === '(') {
      i += 1;
      let depth = 1;
      let out = '';
      while (i < len && depth > 0) {
        const ch = src[i];
        if (ch === '\\' && i + 1 < len) {
          out += ch + src[i + 1];
          i += 2;
          continue;
        }
        if (ch === '(') depth += 1;
        else if (ch === ')') {
          depth -= 1;
          if (depth === 0) {
            i += 1;
            break;
          }
        }
        out += ch;
        i += 1;
      }
      return { kind: 'literal', value: out };
    }

    // 딕셔너리 << ... >> 는 텍스트 연산자가 아니므로 건너뜀
    if (c === '<' && src[i + 1] === '<') {
      i += 2;
      let depth = 1;
      while (i < len && depth > 0) {
        if (src[i] === '<' && src[i + 1] === '<') {
          depth += 1;
          i += 2;
        } else if (src[i] === '>' && src[i + 1] === '>') {
          depth -= 1;
          i += 2;
        } else {
          i += 1;
        }
      }
      return { kind: 'op', value: '<<>>' };
    }

    // Hex 문자열 <...>
    if (c === '<') {
      i += 1;
      const start = i;
      while (i < len && src[i] !== '>') i += 1;
      const hex = src.slice(start, i);
      if (i < len && src[i] === '>') i += 1;
      return { kind: 'hex', value: hex };
    }

    // 배열 [...]
    if (c === '[') {
      i += 1;
      if (arrayDepth >= MAX_PDF_ARRAY_DEPTH) {
        let skipped = 1;
        while (i < len && skipped > 0) {
          if (src[i] === '[') skipped += 1;
          else if (src[i] === ']') skipped -= 1;
          i += 1;
        }
        return { kind: 'array', items: [] };
      }
      const items: PdfToken[] = [];
      while (i < len) {
        skipWsAndComments();
        if (i >= len) break;
        if (src[i] === ']') {
          i += 1;
          break;
        }
        const item = readOne(arrayDepth + 1);
        if (!item) break;
        items.push(item);
      }
      return { kind: 'array', items };
    }

    // 이름 /FontName
    if (c === '/') {
      i += 1;
      const start = i;
      while (i < len && !/[\s()<>[\]{}/%]/.test(src[i])) i += 1;
      return { kind: 'name', value: src.slice(start, i) };
    }

    // 단일 문자 연산자 ' 또는 "
    if (c === "'" || c === '"') {
      i += 1;
      return { kind: 'op', value: c };
    }

    // 숫자 또는 일반 연산자
    const start = i;
    while (i < len && !/[\s()<>[\]{}/%"]/.test(src[i])) {
      if (src[i] === "'") break;
      i += 1;
    }
    const word = src.slice(start, i);
    if (!word) {
      i += 1;
      return null;
    }
    if (/^[+-]?(?:\d+\.?\d*|\.\d+)$/.test(word)) {
      return { kind: 'number', value: Number(word) };
    }
    return { kind: 'op', value: word };
  };

  while (i < len) {
    const tok = readOne();
    if (!tok) break;
    tokens.push(tok);
  }
  return tokens;
}

function extractTextFromContentStream(
  streamText: string,
  fontCMapByName: Map<string, ToUnicodeCMap>,
  globalCMap: ToUnicodeCMap
): string {
  if (!streamText.includes('BT') && !streamText.includes('Tj') && !streamText.includes('TJ')) {
    return '';
  }
  const tokens = tokenizePdfContentStream(streamText);
  const operands: PdfToken[] = [];
  let inText = false;
  let currentFont = '';
  let lastY: number | null = null;
  let out = '';

  const appendText = (s: string) => {
    if (!s) return;
    out += s;
  };
  const appendNewline = () => {
    if (out.length > 0 && !out.endsWith('\n')) {
      out += '\n';
    }
  };
  const decodeStringToken = (tok: PdfToken): string => {
    const fontCMap = currentFont ? fontCMapByName.get(currentFont) : undefined;
    if (tok.kind === 'hex') return decodePdfHexString(tok.value, fontCMap, globalCMap);
    if (tok.kind === 'literal') return decodePdfLiteralString(tok.value, fontCMap, globalCMap);
    return '';
  };

  for (const tok of tokens) {
    if (tok.kind !== 'op') {
      operands.push(tok);
      continue;
    }

    const op = tok.value;
    if (op === 'BT') {
      inText = true;
      lastY = null;
      operands.length = 0;
      continue;
    }
    if (op === 'ET') {
      if (inText) appendNewline();
      inText = false;
      operands.length = 0;
      continue;
    }
    if (op === 'Tf') {
      const fontTok = operands.length >= 2 ? operands[operands.length - 2] : undefined;
      if (fontTok?.kind === 'name') {
        currentFont = fontTok.value;
      }
      operands.length = 0;
      continue;
    }
    if (!inText) {
      operands.length = 0;
      continue;
    }

    if (op === 'Td' || op === 'TD') {
      const tyTok = operands[operands.length - 1];
      if (tyTok?.kind === 'number' && Math.abs(tyTok.value) > 0.5) {
        appendNewline();
      }
      operands.length = 0;
      continue;
    }
    if (op === 'Tm') {
      const yTok = operands[operands.length - 1];
      if (yTok?.kind === 'number') {
        if (lastY !== null && Math.abs(yTok.value - lastY) > 1.5) {
          appendNewline();
        }
        lastY = yTok.value;
      }
      operands.length = 0;
      continue;
    }
    if (op === 'T*') {
      appendNewline();
      operands.length = 0;
      continue;
    }
    if (op === 'Tj') {
      const strTok = operands[operands.length - 1];
      if (strTok) appendText(decodeStringToken(strTok));
      operands.length = 0;
      continue;
    }
    if (op === "'" || op === '"') {
      appendNewline();
      const strTok = operands[operands.length - 1];
      if (strTok) appendText(decodeStringToken(strTok));
      operands.length = 0;
      continue;
    }
    if (op === 'TJ') {
      const arrTok = operands[operands.length - 1];
      if (arrTok?.kind === 'array') {
        for (const item of arrTok.items) {
          if (item.kind === 'hex' || item.kind === 'literal') {
            appendText(decodeStringToken(item));
          } else if (item.kind === 'number' && item.value < -180) {
            if (out.length > 0 && !/\s$/.test(out)) out += ' ';
          }
        }
      }
      operands.length = 0;
      continue;
    }

    operands.length = 0;
  }

  return cleanExtractedPageText(out);
}

function cleanExtractedPageText(raw: string): string {
  return raw
    .replace(/[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]/g, '')
    .replace(/[ \t]+\n/g, '\n')
    .replace(/\n[ \t]+/g, '\n')
    .replace(/[ \t]{2,}/g, ' ')
    .replace(/\n{3,}/g, '\n\n')
    .normalize('NFC')
    .trim();
}

interface PdfIndirectObject {
  id: number;
  dict: string;
  body: string;
  streamRaw?: Buffer;
  streamDecoded?: Buffer;
  isFlate?: boolean;
}

function inflateFlateSafely(raw: Buffer, maxBytes: number): Buffer {
  const candidates = [raw];
  let trimmedEnd = raw.length;
  while (trimmedEnd > 0 && (raw[trimmedEnd - 1] === 0x0a || raw[trimmedEnd - 1] === 0x0d)) {
    trimmedEnd -= 1;
  }
  if (trimmedEnd !== raw.length) {
    candidates.push(raw.subarray(0, trimmedEnd));
  }

  let lastErr: unknown = null;
  for (const cand of candidates) {
    try {
      return zlib.inflateSync(cand, { maxOutputLength: maxBytes });
    } catch (err) {
      if (isInflateLimitError(err)) {
        throw new Error(`PDF 압축 해제 크기가 안전 한도(${Math.round(MAX_PDF_INFLATE_BYTES / (1024 * 1024))}MB)를 초과했습니다.`);
      }
      lastErr = err;
    }
    try {
      return zlib.inflateRawSync(cand, { maxOutputLength: maxBytes });
    } catch (err) {
      if (isInflateLimitError(err)) {
        throw new Error(`PDF 압축 해제 크기가 안전 한도(${Math.round(MAX_PDF_INFLATE_BYTES / (1024 * 1024))}MB)를 초과했습니다.`);
      }
      lastErr = err;
    }
  }
  throw lastErr instanceof Error ? lastErr : new Error('FlateDecode 스트림 해제에 실패했습니다.');
}

function isInflateLimitError(err: unknown): boolean {
  if (!err || typeof err !== 'object') return false;
  const e = err as { code?: string; message?: string };
  return (
    e.code === 'ERR_BUFFER_TOO_LARGE' ||
    (typeof e.message === 'string' && /maxOutputLength|cannot create a buffer larger/i.test(e.message))
  );
}

function extractOuterDict(text: string): string {
  const start = text.indexOf('<<');
  if (start < 0) return '';
  let depth = 0;
  for (let i = start; i < text.length - 1; i++) {
    if (text[i] === '<' && text[i + 1] === '<') {
      depth += 1;
      i += 1;
    } else if (text[i] === '>' && text[i + 1] === '>') {
      depth -= 1;
      i += 1;
      if (depth === 0) return text.slice(start, i + 1);
    }
  }
  return text.slice(start);
}

function parsePdfObjects(pdfBuffer: Buffer): {
  objects: Map<number, PdfIndirectObject>;
  ordered: PdfIndirectObject[];
} {
  const latin1 = pdfBuffer.toString('latin1');
  const objects = new Map<number, PdfIndirectObject>();
  const ordered: PdfIndirectObject[] = [];
  let remainingBudget = MAX_PDF_INFLATE_BYTES;

  const objHeaderRe = /(?:^|[\r\n\s])(\d+)\s+\d+\s+obj\b/g;
  let match: RegExpExecArray | null;
  while ((match = objHeaderRe.exec(latin1)) !== null) {
    const objId = Number(match[1]);
    const bodyStart = match.index + match[0].length;
    const endObjIdx = latin1.indexOf('endobj', bodyStart);
    if (endObjIdx < 0) break;

    const body = latin1.slice(bodyStart, endObjIdx);
    const streamKwIdx = body.indexOf('stream');
    let dict = '';
    let streamRaw: Buffer | undefined;
    let streamDecoded: Buffer | undefined;
    let isFlate = false;

    if (streamKwIdx >= 0) {
      const beforeStream = body.slice(0, streamKwIdx);
      dict = extractOuterDict(beforeStream);
      let dataOffsetInBody = streamKwIdx + 'stream'.length;
      if (body[dataOffsetInBody] === '\r' && body[dataOffsetInBody + 1] === '\n') {
        dataOffsetInBody += 2;
      } else if (body[dataOffsetInBody] === '\n' || body[dataOffsetInBody] === '\r') {
        dataOffsetInBody += 1;
      }
      const endStreamIdx = body.lastIndexOf('endstream');
      if (endStreamIdx > dataOffsetInBody) {
        let absStart = bodyStart + dataOffsetInBody;
        let absEnd = bodyStart + endStreamIdx;
        if (absEnd > absStart && pdfBuffer[absEnd - 1] === 0x0a) absEnd -= 1;
        if (absEnd > absStart && pdfBuffer[absEnd - 1] === 0x0d) absEnd -= 1;
        streamRaw = pdfBuffer.subarray(absStart, absEnd);

        const isImage = /\/Subtype\s*\/Image\b/i.test(dict);
        const isFontStream = /\/Length1\b|\/Subtype\s*\/(?:Type1C|CIDFontType0C|OpenType)\b/i.test(dict);
        const isMetadata = /\/Type\s*\/Metadata\b/i.test(dict);
        isFlate = /\/FlateDecode\b|\/Fl\b/.test(dict);

        if (!isImage && !isFontStream && !isMetadata) {
          if (isFlate) {
            if (remainingBudget <= 0) {
              throw new Error(
                `PDF 압축 해제 총 크기가 안전 한도(${Math.round(MAX_PDF_INFLATE_BYTES / (1024 * 1024))}MB)를 초과했습니다.`
              );
            }
            try {
              const inflated = inflateFlateSafely(streamRaw, remainingBudget);
              remainingBudget -= inflated.length;
              streamDecoded = inflated;
            } catch (err) {
              if (err instanceof Error && err.message.includes('안전 한도')) {
                throw err;
              }
              streamDecoded = undefined;
            }
          } else {
            streamDecoded = streamRaw;
          }
        }
      }
    } else {
      dict = extractOuterDict(body);
    }

    const obj: PdfIndirectObject = { id: objId, dict, body, streamRaw, streamDecoded, isFlate };
    objects.set(objId, obj);
    ordered.push(obj);
    objHeaderRe.lastIndex = endObjIdx + 'endobj'.length;
  }

  return { objects, ordered };
}

/**
 * 외부 npm 패키지 없이(Node 내장 node:zlib) PDF 버퍼에서 한국어/유니코드 텍스트를 페이지별로 추출합니다.
 * FlateDecode 해제 시 32MB 폭탄 방지 한도를 적용합니다.
 */
export function extractTextFromPdfBuffer(pdfBuffer: Buffer): PdfExtractionResult {
  if (!pdfBuffer || pdfBuffer.length < 8) {
    return {
      ok: false,
      pages: [],
      text: '',
      pageCount: 0,
      scannedOrEmpty: true,
      warning: '유효하지 않거나 비어 있는 PDF 파일입니다.',
    };
  }

  const { objects, ordered } = parsePdfObjects(pdfBuffer);

  // 1) ToUnicode CMap 스트림 수집
  const cmapByObjId = new Map<number, ToUnicodeCMap>();
  const cmapStreamIds = new Set<number>();
  for (const obj of ordered) {
    if (!obj.streamDecoded) continue;
    const asLatin1 = obj.streamDecoded.toString('latin1');
    if (
      asLatin1.includes('begincmap') ||
      asLatin1.includes('beginbfchar') ||
      asLatin1.includes('beginbfrange')
    ) {
      const parsed = parseToUnicodeCMap(asLatin1);
      if (parsed.lengthsDesc.length > 0) {
        cmapByObjId.set(obj.id, parsed);
        cmapStreamIds.add(obj.id);
      }
    }
  }
  const globalCMap = mergeCMaps([...cmapByObjId.values()]);

  // 2) 폰트 객체 -> ToUnicode CMap 매핑
  const fontObjToCMap = new Map<number, ToUnicodeCMap>();
  for (const obj of ordered) {
    const m = obj.dict.match(/\/ToUnicode\s+(\d+)\s+\d+\s+R/);
    if (m) {
      const cmap = cmapByObjId.get(Number(m[1]));
      if (cmap) fontObjToCMap.set(obj.id, cmap);
    }
  }

  const fontCMapByName = new Map<string, ToUnicodeCMap>();
  for (const obj of ordered) {
    const fontRefRe = /\/([A-Za-z0-9_+-]+)\s+(\d+)\s+\d+\s+R/g;
    let fm: RegExpExecArray | null;
    while ((fm = fontRefRe.exec(obj.dict)) !== null) {
      const cmap = fontObjToCMap.get(Number(fm[2]));
      if (cmap) fontCMapByName.set(fm[1], cmap);
    }
  }

  // 3) /Type /Page 객체 기준으로 페이지별 텍스트 추출
  const pageTexts: string[] = [];
  const usedContentStreamIds = new Set<number>();

  for (const obj of ordered) {
    if (!/\/Type\s*\/Page\b/.test(obj.dict) || /\/Type\s*\/Pages\b/.test(obj.dict)) continue;
    const contentIds: number[] = [];
    const single = obj.dict.match(/\/Contents\s+(\d+)\s+\d+\s+R/);
    if (single) {
      contentIds.push(Number(single[1]));
    } else {
      const arr = obj.dict.match(/\/Contents\s*\[([\s\S]*?)\]/);
      if (arr) {
        for (const ref of arr[1].matchAll(/(\d+)\s+\d+\s+R/g)) {
          contentIds.push(Number(ref[1]));
        }
      }
    }
    if (contentIds.length === 0) continue;

    const parts: string[] = [];
    for (const cid of contentIds) {
      usedContentStreamIds.add(cid);
      const streamObj = objects.get(cid);
      if (!streamObj?.streamDecoded || cmapStreamIds.has(cid)) continue;
      const extracted = extractTextFromContentStream(
        streamObj.streamDecoded.toString('latin1'),
        fontCMapByName,
        globalCMap
      );
      if (extracted) parts.push(extracted);
    }
    pageTexts.push(parts.join('\n').trim());
  }

  // 4) /Page 객체에서 스트림을 찾지 못한 경우 문서 내 모든 텍스트 콘텐츠 스트림을 순서대로 추출
  if (pageTexts.length === 0 || pageTexts.every((p) => p.length === 0)) {
    pageTexts.length = 0;
    for (const obj of ordered) {
      if (!obj.streamDecoded || cmapStreamIds.has(obj.id)) continue;
      const streamText = obj.streamDecoded.toString('latin1');
      if (!streamText.includes('BT')) continue;
      const extracted = extractTextFromContentStream(streamText, fontCMapByName, globalCMap);
      if (extracted) pageTexts.push(extracted);
    }
  }

  const nonEmptyPages = pageTexts.filter((p) => p.trim().length > 0);
  const fullText = nonEmptyPages.join('\n\n').normalize('NFC').trim();
  const meaningfulLen = fullText.replace(/\s+/g, '').length;

  if (meaningfulLen < 4) {
    return {
      ok: false,
      pages: [],
      text: '',
      pageCount: pageTexts.length,
      scannedOrEmpty: true,
      warning:
        '텍스트 레이어가 없는 스캔 이미지 PDF이거나 텍스트를 추출할 수 없는 형식입니다. 텍스트가 포함된 PDF, TXT 또는 MD 파일을 사용해 주세요.',
    };
  }

  return {
    ok: true,
    pages: pageTexts.length > 0 ? pageTexts : [fullText],
    text: fullText,
    pageCount: pageTexts.length > 0 ? pageTexts.length : 1,
  };
}

// ───────────────────── 반복 머리글·바닥글 제거 및 한국어 문장 경계 청킹 ─────────────────────

function normalizeHeaderFooterSignature(line: string): string {
  return line
    .normalize('NFC')
    .trim()
    .replace(/\d+/g, '#')
    .replace(/\s+/g, ' ')
    .toLowerCase();
}

/**
 * 3페이지 이상 문서에서 전체 페이지의 60% 이상 동일하게 반복되는
 * 상단 첫 줄(머리글)과 하단 끝 줄(바닥글·페이지 번호)을 제거합니다.
 */
export function removeRepeatedHeadersAndFooters(pages: string[]): {
  pages: string[];
  removedCount: number;
} {
  if (pages.length < 3) {
    return { pages: pages.map((p) => p.normalize('NFC').trim()), removedCount: 0 };
  }

  const pageLines = pages.map((p) =>
    p
      .normalize('NFC')
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter((l) => l.length > 0)
  );

  const nonEmptyPageCount = pageLines.filter((lines) => lines.length > 0).length;
  if (nonEmptyPageCount < 3) {
    return { pages: pages.map((p) => p.normalize('NFC').trim()), removedCount: 0 };
  }

  const topCounts = new Map<string, number>();
  const bottomCounts = new Map<string, number>();

  for (const lines of pageLines) {
    if (lines.length === 0) continue;
    const top = lines[0];
    if (top.length <= 120) {
      const sig = normalizeHeaderFooterSignature(top);
      topCounts.set(sig, (topCounts.get(sig) ?? 0) + 1);
    }
    if (lines.length >= 2) {
      const bottom = lines[lines.length - 1];
      if (bottom.length <= 120) {
        const sig = normalizeHeaderFooterSignature(bottom);
        bottomCounts.set(sig, (bottomCounts.get(sig) ?? 0) + 1);
      }
    }
  }

  const threshold = Math.ceil(nonEmptyPageCount * 0.6);
  const repeatedTop = new Set<string>();
  for (const [sig, count] of topCounts) {
    if (count >= threshold) repeatedTop.add(sig);
  }
  const repeatedBottom = new Set<string>();
  for (const [sig, count] of bottomCounts) {
    if (count >= threshold) repeatedBottom.add(sig);
  }

  let removedCount = 0;
  const cleanedPages = pageLines.map((lines) => {
    const next = [...lines];
    if (next.length > 1 && next[0].length <= 120 && repeatedTop.has(normalizeHeaderFooterSignature(next[0]))) {
      next.shift();
      removedCount += 1;
    }
    if (
      next.length > 1 &&
      next[next.length - 1].length <= 120 &&
      repeatedBottom.has(normalizeHeaderFooterSignature(next[next.length - 1]))
    ) {
      next.pop();
      removedCount += 1;
    }
    return next.join('\n').trim();
  });

  return { pages: cleanedPages, removedCount };
}

function splitKoreanSentences(text: string): string[] {
  const clean = text.normalize('NFC').trim();
  if (!clean) return [];
  const rawParts = clean
    .split(/(?<=[.!?。！？])\s+|\n+/)
    .map((s) => s.trim())
    .filter(Boolean);
  return rawParts.length > 0 ? rawParts : [clean];
}

function takeOverlapTail(text: string, overlapChars: number): string {
  if (overlapChars <= 0 || text.length <= overlapChars) return text;
  const slice = text.slice(text.length - overlapChars);
  const spaceIdx = slice.indexOf(' ');
  if (spaceIdx > 0 && spaceIdx < Math.floor(overlapChars * 0.45)) {
    return slice.slice(spaceIdx + 1).trim();
  }
  return slice.trim();
}

function splitOverlongSegment(text: string, maxChars: number, overlapChars: number): string[] {
  const out: string[] = [];
  let cursor = 0;
  while (cursor < text.length) {
    let end = Math.min(text.length, cursor + maxChars);
    if (end < text.length) {
      const windowStr = text.slice(cursor, end);
      const lastBoundary = Math.max(
        windowStr.lastIndexOf('. '),
        windowStr.lastIndexOf('! '),
        windowStr.lastIndexOf('? '),
        windowStr.lastIndexOf('다.'),
        windowStr.lastIndexOf('요.'),
        windowStr.lastIndexOf(' ')
      );
      if (lastBoundary > Math.floor(maxChars * 0.55)) {
        end = cursor + lastBoundary + 1;
      }
    }
    const piece = text.slice(cursor, end).trim();
    if (piece) out.push(piece);
    if (end >= text.length) break;
    const nextCursor = Math.max(cursor + 1, end - overlapChars);
    cursor = nextCursor;
  }
  return out;
}

interface TextSegment {
  title: string;
  text: string;
  page: number;
  isHeadingStart?: boolean;
}

/**
 * 마크다운 제목(#, ##, ###)과 페이지 번호 문맥을 유지하며 한국어 문장 경계 기준으로 청킹합니다.
 */
export function chunkKoreanDocument(
  input: { pages?: string[]; text?: string; defaultTitle?: string },
  opts?: { chunkChars?: number; overlapChars?: number }
): KoreanDocumentChunk[] {
  const chunkChars = Math.max(
    120,
    Math.min(2000, Math.round(opts?.chunkChars ?? DEFAULT_CHUNK_CHARS))
  );
  const overlapChars = Math.max(
    0,
    Math.min(Math.floor(chunkChars / 2), Math.round(opts?.overlapChars ?? DEFAULT_OVERLAP_CHARS))
  );

  const rawPages =
    Array.isArray(input.pages) && input.pages.length > 0
      ? input.pages
      : input.text
        ? [input.text]
        : [];

  let currentTitle = (input.defaultTitle || '').normalize('NFC').trim();
  const segments: TextSegment[] = [];

  for (let pIdx = 0; pIdx < rawPages.length; pIdx++) {
    const pageNum = pIdx + 1;
    const pageText = rawPages[pIdx].normalize('NFC');
    const lines = pageText.split(/\r?\n/);
    let paragraphBuf: string[] = [];

    const flushParagraph = (isHeadingStart = false) => {
      const joined = paragraphBuf.join('\n').trim();
      paragraphBuf = [];
      if (!joined) return;
      for (const sent of splitKoreanSentences(joined)) {
        segments.push({ title: currentTitle, text: sent, page: pageNum, isHeadingStart });
        isHeadingStart = false;
      }
    };

    for (const rawLine of lines) {
      const line = rawLine.trim();
      const headingMatch = line.match(/^(#{1,3})\s+(.+)$/);
      if (headingMatch) {
        flushParagraph();
        currentTitle = headingMatch[2].trim();
        segments.push({
          title: currentTitle,
          text: `${headingMatch[1]} ${currentTitle}`,
          page: pageNum,
          isHeadingStart: true,
        });
        continue;
      }
      if (!line) {
        flushParagraph();
        continue;
      }
      paragraphBuf.push(line);
    }
    flushParagraph();
  }

  if (segments.length === 0) return [];

  const chunks: KoreanDocumentChunk[] = [];
  let bufText = '';
  let bufTitle = segments[0].title;
  let bufPageStart = segments[0].page;
  let bufPageEnd = segments[0].page;

  const pushChunk = () => {
    const content = bufText.normalize('NFC').trim();
    if (!content) return;
    chunks.push({
      index: chunks.length,
      title: bufTitle,
      content,
      pageStart: bufPageStart,
      pageEnd: bufPageEnd,
      charCount: content.length,
    });
  };

  for (const seg of segments) {
    // 새 마크다운 제목 섹션이 시작되고 기존 버퍼에 충분한 본문이 있으면 자연스럽게 구분
    if (seg.isHeadingStart && bufText.length >= Math.floor(chunkChars * 0.45)) {
      pushChunk();
      bufText = seg.text;
      bufTitle = seg.title;
      bufPageStart = seg.page;
      bufPageEnd = seg.page;
      continue;
    }

    if (seg.text.length > chunkChars) {
      if (bufText.trim()) {
        pushChunk();
        bufText = '';
      }
      const pieces = splitOverlongSegment(seg.text, chunkChars, overlapChars);
      for (const piece of pieces) {
        chunks.push({
          index: chunks.length,
          title: seg.title,
          content: piece.normalize('NFC'),
          pageStart: seg.page,
          pageEnd: seg.page,
          charCount: piece.normalize('NFC').length,
        });
      }
      bufTitle = seg.title;
      bufPageStart = seg.page;
      bufPageEnd = seg.page;
      continue;
    }

    const candidate = bufText ? `${bufText}\n${seg.text}` : seg.text;
    if (candidate.length <= chunkChars) {
      if (!bufText) {
        bufTitle = seg.title;
        bufPageStart = seg.page;
      }
      bufText = candidate;
      bufPageEnd = seg.page;
    } else {
      const prevContent = bufText;
      pushChunk();
      const overlap = takeOverlapTail(prevContent, overlapChars);
      bufTitle = seg.title || bufTitle;
      bufPageStart = seg.page;
      bufPageEnd = seg.page;
      bufText =
        overlap && overlap.length + seg.text.length + 1 <= chunkChars
          ? `${overlap}\n${seg.text}`
          : seg.text;
    }
  }

  if (bufText.trim()) {
    pushChunk();
  }

  return chunks;
}

function detectDocumentFormat(fileName: string, mimeType?: string): 'pdf' | 'txt' | 'md' {
  const lowerName = (fileName || '').toLowerCase();
  const lowerMime = (mimeType || '').toLowerCase();
  if (lowerName.endsWith('.pdf') || lowerMime.includes('pdf')) return 'pdf';
  if (lowerName.endsWith('.md') || lowerName.endsWith('.markdown') || lowerMime.includes('markdown')) return 'md';
  return 'txt';
}

export function parseKoreanDocument(input: ParseKoreanDocumentInput): ParsedKoreanDocumentResult {
  const fileName = (input.fileName || 'document.txt').trim();
  const format = detectDocumentFormat(fileName, input.mimeType);
  const defaultTitle = fileName.replace(/\.(pdf|txt|md|markdown)$/i, '').normalize('NFC');

  let rawPages: string[] = [];
  if (format === 'pdf') {
    if (!input.contentBase64) {
      return {
        ok: false,
        fileName,
        format,
        pageCount: 0,
        totalChars: 0,
        removedRepeatedLines: 0,
        scannedOrEmpty: true,
        warning: 'PDF 파일 데이터(contentBase64)가 비어 있습니다.',
        chunks: [],
      };
    }
    const cleanB64 = input.contentBase64.replace(/^data:[^;]+;base64,/i, '').trim();
    const buf = Buffer.from(cleanB64, 'base64');
    const extracted = extractTextFromPdfBuffer(buf);
    if (!extracted.ok) {
      return {
        ok: false,
        fileName,
        format,
        pageCount: extracted.pageCount,
        totalChars: 0,
        removedRepeatedLines: 0,
        scannedOrEmpty: extracted.scannedOrEmpty,
        warning: extracted.warning,
        chunks: [],
      };
    }
    rawPages = extracted.pages;
  } else {
    let text = '';
    if (typeof input.contentBase64 === 'string' && input.contentBase64.trim()) {
      const cleanB64 = input.contentBase64.replace(/^data:[^;]+;base64,/i, '').trim();
      text = decodeKoreanTextBuffer(Buffer.from(cleanB64, 'base64'));
    } else if (typeof input.text === 'string') {
      text = normalizeDecodedText(input.text);
    }
    if (!text.trim()) {
      return {
        ok: false,
        fileName,
        format,
        pageCount: 0,
        totalChars: 0,
        removedRepeatedLines: 0,
        scannedOrEmpty: true,
        warning: '문서 본문이 비어 있습니다.',
        chunks: [],
      };
    }
    rawPages = text.includes('\f') ? text.split('\f') : [text];
  }

  const { pages: cleanedPages, removedCount } = removeRepeatedHeadersAndFooters(rawPages);
  const chunks = chunkKoreanDocument(
    { pages: cleanedPages, defaultTitle },
    { chunkChars: input.chunkChars, overlapChars: input.overlapChars }
  );
  const totalChars = cleanedPages.reduce((sum, p) => sum + p.length, 0);

  return {
    ok: chunks.length > 0,
    fileName,
    format,
    pageCount: cleanedPages.length,
    totalChars,
    removedRepeatedLines: removedCount,
    chunks,
    ...(chunks.length === 0 ? { scannedOrEmpty: true, warning: '추출 가능한 문서 텍스트가 없습니다.' } : {}),
  };
}
