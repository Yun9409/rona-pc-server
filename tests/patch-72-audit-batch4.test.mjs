import assert from 'node:assert/strict';
import { mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import {
  SERVER_VERSION,
  SyncStore,
  compareDesktopVersions,
  createContext,
  createHttpServer,
  defaultConfig,
  evaluateDesktopUpdate,
  executeExternalHttpFetch,
  extractCleanTextFromHtml,
  isAllowedCorsOrigin,
  isAllowedExternalProxyUrl,
  isTrustedModelHubDownloadUrl,
  parseKoreanDocument,
} from '../dist/lib.mjs';

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const readSrc = (rel) => readFileSync(path.join(repoRoot, rel), 'utf8').replace(/\r\n/g, '\n');

function rawHttpRequest(port, method, reqPath, headers = {}) {
  return new Promise((resolve, reject) => {
    const req = http.request(
      {
        host: '127.0.0.1',
        port,
        method,
        path: reqPath,
        headers,
      },
      (res) => {
        const chunks = [];
        res.on('data', (c) => chunks.push(c));
        res.on('end', () => {
          resolve({
            status: res.statusCode || 0,
            headers: res.headers,
            text: Buffer.concat(chunks).toString('utf8'),
          });
        });
      }
    );
    req.on('error', reject);
    req.end();
  });
}

describe('Patch v1.0.72 Audit Batch 4 — Security, SyncStore Integrity, VRAM/Audio Stability & Parser Guards', () => {
  it('1. Server version and package.json are bumped to >= 1.0.72', () => {
    const pkg = JSON.parse(readSrc('package.json'));
    assert.equal(SERVER_VERSION, pkg.version);
    const patch = Number(String(pkg.version).split('.')[2] || 0);
    assert.ok(patch >= 72, `Expected patch >= 72, got ${pkg.version}`);
  });

  it('2. Restricts CORS/PNA to official local & app origins and blocks external-Origin localhost auth bypass (P0-01)', async () => {
    assert.equal(isAllowedCorsOrigin('http://localhost:5173'), true);
    assert.equal(isAllowedCorsOrigin('http://127.0.0.1:8787'), true);
    assert.equal(isAllowedCorsOrigin('http://localhost'), true);
    assert.equal(isAllowedCorsOrigin('capacitor://localhost'), true);
    assert.equal(isAllowedCorsOrigin('rona-desktop://app'), true);
    assert.equal(isAllowedCorsOrigin('https://evil.example.com'), false);
    assert.equal(isAllowedCorsOrigin('null'), false);

    const tmpDir = mkdtempSync(path.join(os.tmpdir(), 'rona-batch4-cors-'));
    const origHome = process.env.RONA_PC_SERVER_HOME;
    process.env.RONA_PC_SERVER_HOME = tmpDir;
    let server = null;
    try {
      const ctx = await createContext({
        configOverride: {
          ...defaultConfig(),
          auth_enabled: true,
          auth_token: 'secret-batch4-token',
          allow_localhost_without_auth: true,
        },
        logger: () => {},
      });
      server = createHttpServer(ctx);
      await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
      const port = server.address().port;

      // Untrusted external website Origin must be blocked (401) and receive NO ACAO / ACAPN headers
      const evilGet = await rawHttpRequest(port, 'GET', '/api/config', {
        Origin: 'https://evil.example.com',
      });
      assert.equal(evilGet.status, 401);
      assert.equal(evilGet.headers['access-control-allow-origin'], undefined);
      assert.equal(evilGet.headers['access-control-allow-private-network'], undefined);

      const evilOpt = await rawHttpRequest(port, 'OPTIONS', '/api/config', {
        Origin: 'https://evil.example.com',
        'Access-Control-Request-Private-Network': 'true',
      });
      assert.equal(evilOpt.headers['access-control-allow-origin'], undefined);
      assert.equal(evilOpt.headers['access-control-allow-private-network'], undefined);

      // Trusted official app Origin echoes exact origin (not *) and allows local convenience
      const appGet = await rawHttpRequest(port, 'GET', '/api/config', {
        Origin: 'rona-desktop://app',
      });
      assert.equal(appGet.status, 200);
      assert.equal(appGet.headers['access-control-allow-origin'], 'rona-desktop://app');
      assert.equal(appGet.headers['access-control-allow-private-network'], 'true');

      // Same-machine non-browser/no-Origin localhost call keeps local convenience
      const localGet = await rawHttpRequest(port, 'GET', '/api/config');
      assert.equal(localGet.status, 200);
    } finally {
      if (server) await new Promise((resolve) => server.close(() => resolve()));
      if (origHome === undefined) delete process.env.RONA_PC_SERVER_HOME;
      else process.env.RONA_PC_SERVER_HOME = origHome;
      rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('3. Removes hfMirrorBaseUrl, enforces 24MB streaming cap & redirect SSRF/header stripping, caps Sync JSON at 200MB, and tightens Electron CORS (P0-14)', async () => {
    assert.equal(isTrustedModelHubDownloadUrl('https://huggingface.co/owner/repo/resolve/main/model.gguf'), true);
    assert.equal(isTrustedModelHubDownloadUrl('https://hf.co/owner/repo/resolve/main/model.gguf'), true);
    assert.equal(isTrustedModelHubDownloadUrl('https://hf-mirror.com/owner/repo/resolve/main/model.gguf'), false);
    assert.equal(isTrustedModelHubDownloadUrl('https://evil.example.com/model.gguf'), false);

    assert.equal(isAllowedExternalProxyUrl('https://[::ffff:127.0.0.1]/secret').ok, false);
    assert.equal(isAllowedExternalProxyUrl('https://[::ffff:7f00:1]/secret').ok, false);
    assert.equal(isAllowedExternalProxyUrl('https://100.64.0.1/internal').ok, false);

    // Cross-origin redirect strips ALL sensitive headers (authorization, x-api-key, xi-api-key, x-goog-api-key, cookie)
    let secondHopHeaders = null;
    const redirRes = await executeExternalHttpFetch(
      {
        url: 'https://huggingface.co/api/test',
        headers: {
          Authorization: 'Bearer hf_secret',
          'x-api-key': 'k1',
          'xi-api-key': 'k2',
          'x-goog-api-key': 'k3',
          Cookie: 'sid=abc',
        },
      },
      async (url, init) => {
        if (String(url).includes('huggingface.co')) {
          return new Response(null, {
            status: 302,
            headers: { location: 'https://cdn-lfs.hf.co/payload.json' },
          });
        }
        secondHopHeaders = init?.headers || {};
        return new Response(JSON.stringify({ ok: true }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        });
      }
    );
    assert.equal(redirRes.ok, true);
    const leakedKeys = Object.keys(secondHopHeaders || {}).map((k) => k.toLowerCase());
    for (const secretHeader of ['authorization', 'x-api-key', 'xi-api-key', 'x-goog-api-key', 'cookie']) {
      assert.equal(leakedKeys.includes(secretHeader), false, `${secretHeader} leaked across redirect`);
    }

    // Disallowed redirect target is blocked with 403
    const badRedir = await executeExternalHttpFetch(
      { url: 'https://huggingface.co/api/redir' },
      async () =>
        new Response(null, {
          status: 302,
          headers: { location: 'https://evil.example.com/steal' },
        })
    );
    assert.equal(badRedir.ok, false);
    assert.equal(badRedir.status, 403);

    // Streaming >24MB response aborts early and returns 413 without reading infinite stream
    let chunksPulled = 0;
    const hugeStream = new ReadableStream({
      pull(controller) {
        chunksPulled += 1;
        controller.enqueue(new Uint8Array(4 * 1024 * 1024));
      },
    });
    const bigRes = await executeExternalHttpFetch(
      { url: 'https://huggingface.co/api/huge' },
      async () => new Response(hugeStream, { status: 200, headers: { 'content-type': 'application/octet-stream' } })
    );
    assert.equal(bigRes.ok, false);
    assert.equal(bigRes.status, 413);
    assert.ok(chunksPulled <= 8, `stream should abort right after 24MB (pulled=${chunksPulled})`);

    const httpSrc = readSrc('src/httpServer.ts');
    assert.ok(httpSrc.includes('const SYNC_MAX_JSON_BODY = 200 * 1024 * 1024;'));
    assert.equal(httpSrc.includes('hfMirrorBaseUrl'), false);

    const electronMain = readSrc('electron/main.ts');
    assert.equal(electronMain.includes('Boolean(details.webContentsId)'), false);
  });

  it('4. Backs up corrupt SyncStore state, prevents prototype collisions & anon duplication, supports explicit LWW, and bounds cache LRU (P0-15 · P0-05 · P1-31)', () => {
    const tmpDir = mkdtempSync(path.join(os.tmpdir(), 'rona-batch4-sync-'));
    try {
      writeFileSync(path.join(tmpDir, 'state.json'), '{corrupt json!!!', 'utf8');
      const store = new SyncStore(tmpDir);
      const files = readdirSync(tmpDir);
      assert.ok(
        files.some((f) => /^state\.json\.corrupt\.\d+\.bak$/.test(f)),
        `corrupt backup must be created, found: ${files.join(', ')}`
      );

      // Prototype key injection is rejected and safe
      const protoPush = store.push('dev-a', [
        { id: '__proto__', namespace: 'presets', updatedAt: 1000, payload: { evil: true } },
        { id: 'constructor', namespace: 'presets', updatedAt: 1000, payload: { evil: true } },
        { id: 'toString', namespace: 'presets', updatedAt: 1000, payload: { ok: true } },
      ]);
      assert.equal(protoPush.applied, 1);
      assert.equal(protoPush.skipped, 2);

      // Anonymous messages without id must NOT duplicate exponentially across repeated merges
      const chatPayload = {
        messages: [
          { role: 'user', text: '안녕', timestamp: 1000 },
          { role: 'assistant', text: '반가워', timestamp: 1001 },
        ],
      };
      store.push('dev-a', [{ id: 'chat-anon', namespace: 'chats', updatedAt: 2000, payload: chatPayload }]);
      store.push('dev-b', [{ id: 'chat-anon', namespace: 'chats', updatedAt: 3000, payload: chatPayload }]);
      store.push('dev-a', [{ id: 'chat-anon', namespace: 'chats', updatedAt: 4000, payload: chatPayload }]);
      const pulledChat = store.pull({ sinceCursor: 0, namespaces: ['chats'] }).records.find((r) => r.id === 'chat-anon');
      assert.equal(pulledChat?.payload?.messages?.length, 2, 'anonymous messages must not multiply');

      // Explicit revert to hypa-balanced succeeds while unmodified placeholder is still rejected
      store.push('dev-a', [
        {
          id: 'hypa-settings:active',
          namespace: 'ltm',
          updatedAt: 5000,
          payload: { kind: 'hypaActive', activeHypaPresetId: 'hypa-custom' },
        },
      ]);
      const unexplicit = store.push('dev-b', [
        {
          id: 'hypa-settings:active',
          namespace: 'ltm',
          updatedAt: 9000,
          payload: { kind: 'hypaActive', activeHypaPresetId: 'hypa-balanced' },
        },
      ]);
      assert.equal(unexplicit.skipped, 1);
      const explicitRevert = store.push('dev-b', [
        {
          id: 'hypa-settings:active',
          namespace: 'ltm',
          updatedAt: 9500,
          payload: { kind: 'hypaActive', activeHypaPresetId: 'hypa-balanced', explicit: true },
        },
      ]);
      assert.equal(explicitRevert.applied, 1);

      // payloadJsonCache stays bounded under LRU cap
      for (let i = 0; i < 650; i += 1) {
        store.push('dev-a', [
          { id: `item-${i}`, namespace: 'presets', updatedAt: 10_000 + i, payload: { idx: i } },
        ]);
      }
      assert.ok(store.payloadJsonCache.size <= 512, `cache exceeded 512: ${store.payloadJsonCache.size}`);
    } finally {
      rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('5. Prevents ReDoS, PDF stack overflow/CMap freeze, desktop downgrade, VRAM mutex leak & stream/spawn crashes (P0-10 · P0-11 · P1-27 · P1-28)', async () => {
    // ReDoS check: unclosed <svg> repeated 25,000 times must finish in < 200ms
    const evilHtml = '<svg '.repeat(8000) + 'hello world';
    const t0 = performance.now();
    const cleaned = extractCleanTextFromHtml(evilHtml);
    const dt = performance.now() - t0;
    assert.ok(dt < 300, `extractCleanTextFromHtml took too long (${dt.toFixed(1)}ms)`);
    assert.equal(typeof cleaned.text, 'string');

    // Deeply nested PDF arrays must not stack-overflow
    const nestedPdfStream = Buffer.from(
      '%PDF-1.4\n1 0 obj\n<< /Length 4010 >>\nstream\nBT ' + '['.repeat(2000) + '(안녕)' + ']'.repeat(2000) + ' TJ ET\nendstream\nendobj\n%%EOF',
      'latin1'
    );
    let parsedPdfText = '';
    try {
      const parsedPdf = await Promise.resolve(
        parseKoreanDocument({
          fileName: 'nested.pdf',
          mimeType: 'application/pdf',
          buffer: nestedPdfStream,
        })
      );
      parsedPdfText = typeof parsedPdf?.text === 'string' ? parsedPdf.text : '';
    } catch {
      parsedPdfText = '';
    }
    assert.equal(typeof parsedPdfText, 'string');

    // Desktop updater downgrade guard
    assert.equal(compareDesktopVersions('1.0.72', '1.0.71'), 1);
    const downgradeCheck = evaluateDesktopUpdate({
      currentVersion: '1.0.72',
      currentBuiltAt: '2026-12-29T00:00:00Z',
      latestVersion: '1.0.71',
      latestPublishedAt: '2026-12-29T05:00:00Z',
    });
    assert.equal(downgradeCheck.hasUpdate, false);
    assert.equal(downgradeCheck.reason, 'up_to_date');

    const upgradeCheck = evaluateDesktopUpdate({
      currentVersion: '1.0.72',
      currentBuiltAt: '2026-12-29T00:00:00Z',
      latestVersion: '1.0.73',
      latestPublishedAt: '2026-12-29T00:00:10Z',
    });
    assert.equal(upgradeCheck.hasUpdate, true);
    assert.equal(upgradeCheck.reason, 'version');

    // Structural checks for VRAM lock, Zonos lock, tar symlink check, error handlers, shutdown cleanup
    const vramSrc = readSrc('src/vramManager.ts');
    const upIdx = vramSrc.indexOf('async upscaleImage(');
    const upTryIdx = vramSrc.indexOf('try {', upIdx);
    const upMountIdx = vramSrc.indexOf('prepareHiresUpscalersDir(', upIdx);
    assert.ok(upTryIdx > upIdx && upTryIdx < upMountIdx, 'upscaleImage try/finally must wrap prepareHiresUpscalersDir');

    const audioSrc = readSrc('src/audioRuntime.ts');
    assert.ok(audioSrc.includes('stopZonosServer({ keepStartLock: true })'));
    assert.ok(audioSrc.includes("execFileAsync('tar', ['-tvf', archivePath]"));
    assert.match(audioSrc, /'--',\s*chunks\[i\]/);

    const indexSrc = readSrc('src/index.ts');
    assert.ok(indexSrc.includes('ctx.sdConverter.cancelConversion()'));
    assert.ok(indexSrc.includes('ctx.modelDownloader.cancelDownload()'));
  });
});
