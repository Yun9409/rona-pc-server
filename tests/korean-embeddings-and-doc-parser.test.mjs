import assert from 'node:assert/strict';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import http from 'node:http';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import zlib from 'node:zlib';

const here = path.dirname(fileURLToPath(import.meta.url));
const lib = await import('../dist/lib.mjs');

async function httpReq(port, method, urlPath, { body } = {}) {
  return new Promise((resolve, reject) => {
    const payload = body !== undefined ? Buffer.from(JSON.stringify(body), 'utf8') : null;
    const req = http.request(
      {
        hostname: '127.0.0.1',
        port,
        path: urlPath,
        method,
        headers: payload
          ? { 'Content-Type': 'application/json', 'Content-Length': payload.length }
          : {},
      },
      (res) => {
        const chunks = [];
        res.on('data', (c) => chunks.push(c));
        res.on('end', () => {
          const buf = Buffer.concat(chunks);
          let json = null;
          try {
            json = JSON.parse(buf.toString('utf8'));
          } catch {
            /* binary */
          }
          resolve({ status: res.statusCode, headers: res.headers, buf, json });
        });
      }
    );
    req.on('error', reject);
    if (payload) req.write(payload);
    req.end();
  });
}

function encodeUtf16BeHex(text) {
  const buf = Buffer.from(text, 'utf16le');
  buf.swap16();
  return `FEFF${buf.toString('hex').toUpperCase()}`;
}

/**
 * 테스트용 FlateDecode 압축 + UTF-16BE + ToUnicode CMap 한국어 다중 페이지 PDF 생성기
 */
function buildSyntheticKoreanPdf(pages, { useCMap = false, compress = true } = {}) {
  const parts = [Buffer.from('%PDF-1.4\n', 'latin1')];
  let objId = 1;
  const pageIds = [];

  let cmapObjId = 0;
  let fontObjId = 0;

  if (useCMap) {
    // 0001 -> 한 (D55C), 0002 -> 국 (AD6D), 0003 -> 어 (C5B4)
    const cmapContent = [
      '/CIDInit /ProcSet findresource begin',
      '12 dict begin',
      'begincmap',
      '2 beginbfchar',
      '<0001> <D55C>',
      '<0002> <AD6D>',
      'endbfchar',
      '1 beginbfrange',
      '<0003> <0004> [<C5B4> <0020>]',
      'endbfrange',
      'endcmap',
      'end',
      'end',
    ].join('\n');
    const cmapStream = compress ? zlib.deflateSync(Buffer.from(cmapContent, 'latin1')) : Buffer.from(cmapContent, 'latin1');
    cmapObjId = objId++;
    parts.push(
      Buffer.from(
        `${cmapObjId} 0 obj\n<< /Length ${cmapStream.length}${compress ? ' /Filter /FlateDecode' : ''} >>\nstream\n`,
        'latin1'
      ),
      cmapStream,
      Buffer.from('\nendstream\nendobj\n', 'latin1')
    );

    fontObjId = objId++;
    parts.push(
      Buffer.from(
        `${fontObjId} 0 obj\n<< /Type /Font /Subtype /Type0 /BaseFont /KoreanMock /ToUnicode ${cmapObjId} 0 R >>\nendobj\n`,
        'latin1'
      )
    );
  }

  for (const pageLines of pages) {
    const contentLines = ['BT', fontObjId ? '/F1 12 Tf' : '/F0 12 Tf', '72 720 Td'];
    for (let i = 0; i < pageLines.length; i++) {
      const line = pageLines[i];
      if (i > 0) contentLines.push('0 -18 Td');
      if (typeof line === 'object' && line.rawHex) {
        contentLines.push(`<${line.rawHex}> Tj`);
      } else {
        contentLines.push(`<${encodeUtf16BeHex(String(line))}> Tj`);
      }
    }
    contentLines.push('ET');
    const rawStream = Buffer.from(contentLines.join('\n'), 'latin1');
    const encoded = compress ? zlib.deflateSync(rawStream) : rawStream;

    const contentObjId = objId++;
    parts.push(
      Buffer.from(
        `${contentObjId} 0 obj\n<< /Length ${encoded.length}${compress ? ' /Filter /FlateDecode' : ''} >>\nstream\n`,
        'latin1'
      ),
      encoded,
      Buffer.from('\nendstream\nendobj\n', 'latin1')
    );

    const pageObjId = objId++;
    pageIds.push(pageObjId);
    const resDict = fontObjId ? ` /Resources << /Font << /F1 ${fontObjId} 0 R >> >>` : '';
    parts.push(
      Buffer.from(
        `${pageObjId} 0 obj\n<< /Type /Page /Contents ${contentObjId} 0 R${resDict} >>\nendobj\n`,
        'latin1'
      )
    );
  }

  const pagesObjId = objId++;
  parts.push(
    Buffer.from(
      `${pagesObjId} 0 obj\n<< /Type /Pages /Count ${pageIds.length} /Kids [${pageIds.map((id) => `${id} 0 R`).join(' ')}] >>\nendobj\n%%EOF\n`,
      'latin1'
    )
  );
  return Buffer.concat(parts);
}

describe('임베딩 설정, 풀링 추론 및 -ngl 0 강제 검증', () => {
  it('defaultEmbeddingConfig 기본값과 sanitizeEmbeddingConfig 클램핑이 규격과 일치함', () => {
    const def = lib.defaultEmbeddingConfig();
    assert.equal(def.enabled, true);
    assert.equal(def.modelPath, '');
    assert.equal(def.pooling, 'cls');
    assert.equal(def.port, 48732);
    assert.equal(def.threads, 4);
    assert.equal(def.contextSize, 2048);
    assert.equal(def.ubatchSize, 2048);
    assert.equal(def.idleUnloadSec, 180);

    const clamped = lib.sanitizeEmbeddingConfig({
      port: 80,
      threads: 99,
      contextSize: 16384,
      ubatchSize: 12000,
      pooling: 'invalid_pool',
      idleUnloadSec: -5,
    });
    assert.equal(clamped.port, 1024);
    assert.equal(clamped.threads, 32);
    assert.equal(clamped.contextSize, 8192);
    assert.equal(clamped.ubatchSize, 8192);
    assert.equal(clamped.pooling, 'cls');
    assert.equal(clamped.idleUnloadSec, 0);
  });

  it('모델 파일명별 --pooling 전략을 정확히 자동 추론함', () => {
    assert.equal(lib.inferEmbeddingPooling('bge-m3-q8_0.gguf'), 'cls');
    assert.equal(lib.inferEmbeddingPooling('bge-m3-Q4_K_M.gguf'), 'cls');
    assert.equal(lib.inferEmbeddingPooling('snowflake-arctic-embed-m-v2.0.gguf'), 'cls');
    assert.equal(lib.inferEmbeddingPooling('Qwen3-Embedding-0.6B-Q8_0.gguf'), 'last');
    assert.equal(lib.inferEmbeddingPooling('nomic-embed-text-v1.5.Q8_0.gguf'), 'mean');
    assert.equal(lib.inferEmbeddingPooling('multilingual-e5-large-q8_0.gguf'), 'mean');
    assert.equal(lib.inferEmbeddingPooling('embeddinggemma-300m-q8_0.gguf'), 'mean');
    assert.equal(lib.inferEmbeddingPooling('custom-unknown-embed.gguf', 'mean'), 'mean');
  });

  it('buildEmbeddingServerArgs가 -ngl 0 및 -b/-ub 동기화를 강제 고정함', () => {
    const args = lib.buildEmbeddingServerArgs({
      modelPath: '/models/embeddings/bge-m3-q8_0.gguf',
      pooling: 'cls',
      port: 48732,
      threads: 4,
      contextSize: 2048,
      ubatchSize: 2048,
    });
    const nglIdx = args.indexOf('-ngl');
    assert.ok(nglIdx >= 0, '-ngl 인자가 반드시 존재해야 함');
    assert.equal(args[nglIdx + 1], '0', 'VRAM 점유 0MB를 위해 -ngl 0이어야 함');
    assert.ok(args.includes('--embedding'));
    assert.equal(args[args.indexOf('--pooling') + 1], 'cls');
    assert.equal(args[args.indexOf('-c') + 1], '2048');
    assert.equal(args[args.indexOf('-b') + 1], '2048');
    assert.equal(args[args.indexOf('-ub') + 1], '2048');
    assert.equal(args[args.indexOf('-t') + 1], '4');
    assert.equal(args[args.indexOf('--host') + 1], '127.0.0.1');
    assert.equal(args[args.indexOf('--port') + 1], '48732');
  });

  it('applyEmbeddingInputPrefix가 NFC 정규화 및 모델별 접두사 규칙을 준수함', () => {
    const nfd = '한국어 검색'.normalize('NFD');
    // bge-m3는 접두사 없이 NFC 원문만 전달
    assert.equal(lib.applyEmbeddingInputPrefix(nfd, 'bge-m3-q8_0.gguf', 'query'), '한국어 검색');
    assert.equal(lib.applyEmbeddingInputPrefix(nfd, 'bge-m3-q8_0.gguf', 'document'), '한국어 검색');
    // arctic-embed는 query에만 'query: ' 접두사
    assert.equal(lib.applyEmbeddingInputPrefix(nfd, 'arctic-embed-m.gguf', 'query'), 'query: 한국어 검색');
    assert.equal(lib.applyEmbeddingInputPrefix(nfd, 'arctic-embed-m.gguf', 'document'), '한국어 검색');
    // nomic-embed는 query/document 각각 접두사 적용
    assert.equal(lib.applyEmbeddingInputPrefix(nfd, 'nomic-embed-text.gguf', 'query'), 'search_query: 한국어 검색');
    assert.equal(lib.applyEmbeddingInputPrefix(nfd, 'nomic-embed-text.gguf', 'document'), 'search_document: 한국어 검색');
  });
});

describe('무설치 한국어 PDF/TXT/MD 파서 및 청킹 (koreanDocumentParser)', () => {
  it('NFD 분리 한글 자모를 NFC로 정규화하고 마크다운 제목을 유지하며 420자 청킹함', () => {
    const nfdTitle = '한국어 세계관 설정집'.normalize('NFD');
    const nfdBody = '에테리아 왕국의 수도는 하늘 성채이며, 마법 탑에는 고대 서고가 보관되어 있습니다. '.normalize('NFD');
    const md = `# ${nfdTitle}\n\n${nfdBody.repeat(12)}\n\n## 금지된 마법\n\n시간 역행 마법은 왕실 칙령으로 엄격히 금지되어 있습니다.`;
    const res = lib.parseKoreanDocument({
      fileName: 'world.md',
      contentBase64: Buffer.from(md, 'utf8').toString('base64'),
      chunkChars: 420,
      overlapChars: 60,
    });
    assert.equal(res.ok, true);
    assert.equal(res.format, 'md');
    assert.ok(res.chunks.length >= 2);
    assert.equal(res.chunks[0].title, '한국어 세계관 설정집');
    assert.ok(res.chunks[0].content.includes('에테리아 왕국'));
    assert.ok(!res.chunks[0].content.includes('\u1100'));
    assert.ok(res.chunks.some((c) => c.title === '금지된 마법' && c.content.includes('시간 역행 마법')));
  });

  it('FlateDecode 압축 UTF-16BE + ToUnicode CMap 한국어 PDF를 추출하고 60% 이상 반복 머리글/바닥글을 제거함', () => {
    const pdfBuf = buildSyntheticKoreanPdf(
      [
        ['기밀 문서 머리말', '첫 번째 페이지 본문입니다. 루나의 비밀 서재 기록입니다.', '- 1 -'],
        ['기밀 문서 머리말', '두 번째 페이지 본문입니다. 에테리아 마법사의 맹세가 적혀 있습니다.', '- 2 -'],
        ['기밀 문서 머리말', '세 번째 페이지 본문입니다. 고대 용족의 조약 내용입니다.', '- 3 -'],
        ['기밀 문서 머리말', { rawHex: '000100020003' }, '- 4 -'],
      ],
      { useCMap: true, compress: true }
    );
    const extracted = lib.extractTextFromPdfBuffer(pdfBuf);
    assert.equal(extracted.ok, true);
    assert.equal(extracted.pageCount, 4);
    assert.ok(extracted.pages[0].includes('루나의 비밀 서재'));
    assert.ok(extracted.pages[3].includes('한국어'));

    const parsed = lib.parseKoreanDocument({
      fileName: 'lore.pdf',
      mimeType: 'application/pdf',
      contentBase64: pdfBuf.toString('base64'),
    });
    assert.equal(parsed.ok, true);
    assert.equal(parsed.format, 'pdf');
    assert.equal(parsed.pageCount, 4);
    assert.ok(parsed.removedRepeatedLines >= 6, `반복 머리글/바닥글 제거 수 부족: ${parsed.removedRepeatedLines}`);
    const joined = parsed.chunks.map((c) => c.content).join('\n');
    assert.ok(!joined.includes('기밀 문서 머리말'), '반복 머리글이 제거되어야 함');
    assert.ok(!joined.includes('- 1 -'), '반복 페이지 번호 바닥글이 제거되어야 함');
    assert.ok(joined.includes('루나의 비밀 서재'));
    assert.ok(joined.includes('한국어'));
  });

  it('텍스트 레이어가 없는 스캔 이미지 전용 PDF는 명확한 안내 사유를 반환함', () => {
    const imageOnlyPdf = Buffer.from(
      '%PDF-1.4\n1 0 obj\n<< /Type /XObject /Subtype /Image /Length 4 >>\nstream\nABCD\nendstream\nendobj\n%%EOF\n',
      'latin1'
    );
    const res = lib.extractTextFromPdfBuffer(imageOnlyPdf);
    assert.equal(res.ok, false);
    assert.equal(res.scannedOrEmpty, true);
    assert.ok(res.warning && res.warning.includes('스캔 이미지'));
  });
});

describe('PC 서버 HTTP 엔드포인트 (/v1/embeddings, /v1/models, /api/embeddings/*, /api/rag/parse-document)', () => {
  let tmpHome = '';
  let logDir = '';
  let server = null;
  let port = 0;
  let embPort = 0;
  let prevHome;
  let prevMockLogDir;
  let prevLoadMs;

  before(async () => {
    prevHome = process.env.RONA_PC_SERVER_HOME;
    prevMockLogDir = process.env.MOCK_LOG_DIR;
    prevLoadMs = process.env.MOCK_LLAMA_LOAD_MS;

    tmpHome = mkdtempSync(path.join(os.tmpdir(), 'rona-emb-test-'));
    logDir = path.join(tmpHome, 'mock-logs');
    mkdirSync(logDir, { recursive: true });

    process.env.RONA_PC_SERVER_HOME = tmpHome;
    process.env.MOCK_LOG_DIR = logDir;
    process.env.MOCK_LLAMA_LOAD_MS = '50';

    embPort = await new Promise((resolve, reject) => {
      const probe = net.createServer();
      probe.once('error', reject);
      probe.listen(0, '127.0.0.1', () => {
        const addr = probe.address();
        const freePort = typeof addr === 'object' && addr ? addr.port : 0;
        probe.close(() => resolve(freePort));
      });
    });
    const ctx = await lib.createContext({
      logger: () => {},
      configOverride: {
        auth_enabled: false,
        llama_binary_path: process.execPath,
        llama_binary_prefix_args: [path.join(here, 'mock', 'llama-mock.mjs')],
        embedding: {
          enabled: true,
          modelPath: '',
          pooling: 'cls',
          port: embPort,
          threads: 4,
          contextSize: 2048,
          ubatchSize: 2048,
          idleUnloadSec: 600,
        },
      },
    });
    server = lib.createHttpServer(ctx);
    await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
    port = server.address().port;
  });

  after(async () => {
    await lib.stopEmbeddingServer();
    if (server) {
      await new Promise((resolve) => server.close(resolve));
    }
    if (prevHome === undefined) delete process.env.RONA_PC_SERVER_HOME;
    else process.env.RONA_PC_SERVER_HOME = prevHome;
    if (prevMockLogDir === undefined) delete process.env.MOCK_LOG_DIR;
    else process.env.MOCK_LOG_DIR = prevMockLogDir;
    if (prevLoadMs === undefined) delete process.env.MOCK_LLAMA_LOAD_MS;
    else process.env.MOCK_LLAMA_LOAD_MS = prevLoadMs;
    rmSync(tmpHome, { recursive: true, force: true });
  });

  it('임베딩 모델 미설치 시 POST /v1/embeddings가 503과 명확한 한국어 안내를 반환함', async () => {
    const res = await httpReq(port, 'POST', '/v1/embeddings', {
      body: { input: '테스트 문장' },
    });
    assert.equal(res.status, 503);
    assert.ok(res.json?.error?.message?.includes('임베딩 모델'));

    const catalog = await httpReq(port, 'GET', '/api/embeddings/catalog');
    assert.equal(catalog.status, 200);
    assert.equal(catalog.json.ok, true);
    assert.equal(catalog.json.artifacts.length, 2);
    assert.equal(catalog.json.artifacts[0].id, 'bge-m3-q8_0');
    assert.equal(catalog.json.artifacts[1].id, 'bge-m3-q4_k_m');
  });

  it('bge-m3-q8_0 설치 후 /v1/models 노출, -ngl 0 지연 기동, /v1/embeddings 배치 응답 및 언로드가 동작함', async () => {
    const embDir = path.join(tmpHome, 'models', 'embeddings');
    mkdirSync(embDir, { recursive: true });
    writeFileSync(path.join(embDir, 'bge-m3-q8_0.gguf'), Buffer.from('GGUF_MOCK_BGE_M3'));

    const modelsRes = await httpReq(port, 'GET', '/v1/models');
    assert.equal(modelsRes.status, 200);
    const embModel = modelsRes.json.data.find((m) => m.id === 'bge-m3-q8_0');
    assert.ok(embModel, '/v1/models에 설치된 임베딩 모델이 노출되어야 함');
    assert.equal(embModel.is_embedding, true);

    const nfdQuery = '한국어 시맨틱 검색'.normalize('NFD');
    const embRes = await httpReq(port, 'POST', '/v1/embeddings', {
      body: {
        model: 'bge-m3-q8_0',
        input: [nfdQuery, '두 번째 지식 문서 청크'],
        input_role: 'query',
      },
    });
    assert.equal(embRes.status, 200, `unexpected status ${embRes.status}: ${JSON.stringify(embRes.json)}`);
    assert.equal(embRes.json.object, 'list');
    assert.equal(embRes.json.model, 'bge-m3-q8_0');
    assert.equal(embRes.json.data.length, 2);
    assert.equal(embRes.json.data[0].object, 'embedding');
    assert.equal(embRes.json.data[0].index, 0);
    assert.ok(Array.isArray(embRes.json.data[0].embedding) && embRes.json.data[0].embedding.length > 0);
    assert.ok(embRes.json.usage.prompt_tokens > 0);
    assert.ok(embRes.json.usage.total_tokens > 0);

    // 실제 기동된 llama-server 인자에 -ngl 0과 --pooling cls가 강제되었는지 확인
    const argsFile = path.join(logDir, 'llama-embedding-args.json');
    assert.ok(existsSync(argsFile), '임베딩 llama-server가 실제로 기동되어야 함');
    const spawnedArgs = JSON.parse(readFileSync(argsFile, 'utf8'));
    assert.equal(spawnedArgs[spawnedArgs.indexOf('-ngl') + 1], '0');
    assert.equal(spawnedArgs[spawnedArgs.indexOf('--pooling') + 1], 'cls');
    assert.ok(spawnedArgs.includes('--embedding'));

    // 업스트림 전달 텍스트가 NFC 정규화되었고 bge-m3라 불필요한 접두사가 붙지 않았는지 확인
    const lastBody = JSON.parse(readFileSync(path.join(logDir, 'llama-embedding-last-body.json'), 'utf8'));
    assert.equal(lastBody.input[0], '한국어 시맨틱 검색');

    const statusRes = await httpReq(port, 'GET', '/api/embeddings/status');
    assert.equal(statusRes.status, 200);
    assert.equal(statusRes.json.running, true);
    assert.equal(statusRes.json.zeroVramCpuOnly, true);
    assert.equal(statusRes.json.nGpuLayers, 0);

    const unloadRes = await httpReq(port, 'POST', '/api/embeddings/unload');
    assert.equal(unloadRes.status, 200);
    assert.equal(unloadRes.json.running, false);
  });

  it('POST /api/rag/parse-document가 한국어 PDF 업로드 파싱과 스캔 PDF 422 응답을 처리함', async () => {
    const pdfBuf = buildSyntheticKoreanPdf([
      ['사내 규정집', '재택근무 신청은 전날 오후 5시까지 팀장 승인을 받아야 합니다.', '1'],
      ['사내 규정집', '보안 문서는 외부 저장장치 반출이 금지됩니다.', '2'],
      ['사내 규정집', '연차 휴가는 최소 3영업일 전에 신청하는 것을 권장합니다.', '3'],
    ]);
    const okRes = await httpReq(port, 'POST', '/api/rag/parse-document', {
      body: {
        fileName: 'policy.pdf',
        mimeType: 'application/pdf',
        contentBase64: pdfBuf.toString('base64'),
        chunkChars: 420,
        overlapChars: 60,
      },
    });
    assert.equal(okRes.status, 200);
    assert.equal(okRes.json.ok, true);
    assert.ok(okRes.json.chunks.length >= 1);
    assert.ok(okRes.json.chunks[0].content.includes('재택근무 신청'));

    const emptyPdf = Buffer.from('%PDF-1.4\n%%EOF\n', 'latin1');
    const failRes = await httpReq(port, 'POST', '/api/rag/parse-document', {
      body: {
        fileName: 'scanned.pdf',
        mimeType: 'application/pdf',
        contentBase64: emptyPdf.toString('base64'),
      },
    });
    assert.equal(failRes.status, 422);
    assert.equal(failRes.json.ok, false);
    assert.equal(failRes.json.scannedOrEmpty, true);
  });
});
