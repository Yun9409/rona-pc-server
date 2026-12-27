import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { createHash } from 'node:crypto';
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { deflateRawSync } from 'node:zlib';

import {
  createContext,
  createHttpServer,
  extractRisuZipSafely,
  isTrustedRisuDownloadUrl,
  resolveRisuInstallDir,
} from '../dist/lib.mjs';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const repoRoot = path.resolve(__dirname, '..');

const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i += 1) {
    let c = i;
    for (let k = 0; k < 8; k += 1) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[i] = c >>> 0;
  }
  return table;
})();

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i += 1) {
    c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function buildTestZip(entries) {
  const localParts = [];
  const centralParts = [];
  let offset = 0;

  for (const entry of entries) {
    const nameBuf = Buffer.from(entry.name, 'utf8');
    const raw = Buffer.isBuffer(entry.data) ? entry.data : Buffer.from(entry.data, 'utf8');
    const compressed = deflateRawSync(raw);
    const useDeflate = compressed.length < raw.length;
    const payload = useDeflate ? compressed : raw;
    const method = useDeflate ? 8 : 0;
    const crc = crc32(raw);

    const local = Buffer.alloc(30);
    local.writeUInt32LE(0x04034b50, 0);
    local.writeUInt16LE(20, 4);
    local.writeUInt16LE(0x0800, 6);
    local.writeUInt16LE(method, 8);
    local.writeUInt32LE(crc, 14);
    local.writeUInt32LE(payload.length, 18);
    local.writeUInt32LE(raw.length, 22);
    local.writeUInt16LE(nameBuf.length, 26);
    localParts.push(local, nameBuf, payload);

    const central = Buffer.alloc(46);
    central.writeUInt32LE(0x02014b50, 0);
    central.writeUInt16LE(20, 4);
    central.writeUInt16LE(20, 6);
    central.writeUInt16LE(0x0800, 8);
    central.writeUInt16LE(method, 10);
    central.writeUInt32LE(crc, 16);
    central.writeUInt32LE(payload.length, 20);
    central.writeUInt32LE(raw.length, 24);
    central.writeUInt16LE(nameBuf.length, 28);
    central.writeUInt32LE(offset, 42);
    centralParts.push(central, nameBuf);

    offset += local.length + nameBuf.length + payload.length;
  }

  const centralBuf = Buffer.concat(centralParts);
  const eocd = Buffer.alloc(22);
  eocd.writeUInt32LE(0x06054b50, 0);
  eocd.writeUInt16LE(entries.length, 8);
  eocd.writeUInt16LE(entries.length, 10);
  eocd.writeUInt32LE(centralBuf.length, 12);
  eocd.writeUInt32LE(offset, 16);

  return Buffer.concat([...localParts, centralBuf, eocd]);
}

test('PC RisuAI 온디맨드 설치·로컬 서빙·제거(세이브 데이터 100% 보존) 및 보안 검증', async () => {
  const prevHome = process.env.RONA_PC_SERVER_HOME;
  const prevLoopback = process.env.RONA_RISU_ALLOW_LOOPBACK;
  const tmpHome = mkdtempSync(path.join(os.tmpdir(), 'rona-pc-risu-test-'));
  const tmpPublic = mkdtempSync(path.join(os.tmpdir(), 'rona-pc-risu-pub-'));

  process.env.RONA_PC_SERVER_HOME = tmpHome;
  process.env.RONA_RISU_ALLOW_LOOPBACK = '1';

  // 1) Prepare mock release server hosting risu-version.json + risu-bundle.zip
  const bundleZip = buildTestZip([
    {
      name: 'index.html',
      data: '<!doctype html><html><head><script src="/risu/kora-risu-bridge.js"></script></head><body>Loading Risuai</body></html>',
    },
    {
      name: 'kora-risu-bridge.js',
      data: 'window.__KORA_RISU_BRIDGE_INSTALLED__ = true;',
    },
    {
      name: 'assets/app.js',
      data: 'console.log("risu-pc-ok");',
    },
  ]);
  const bundleSha256 = createHash('sha256').update(bundleZip).digest('hex');

  let mockBaseUrl = '';
  const releaseServer = http.createServer((req, res) => {
    const u = (req.url || '/').split('?')[0];
    if (u === '/risu-version.json') {
      const payload = JSON.stringify({
        sha: 'abcdef1234567890abcdef1234567890abcdef12',
        shortSha: 'abcdef1',
        builtAt: '2026-12-27T13:00:00Z',
        commitDate: '2026-12-27',
        commitMessage: 'test risu build',
        bundleUrl: `${mockBaseUrl}/risu-bundle.zip`,
        sha256: bundleSha256,
      });
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(payload);
      return;
    }
    if (u === '/risu-bundle.zip') {
      res.writeHead(200, {
        'Content-Type': 'application/zip',
        'Content-Length': String(bundleZip.length),
      });
      res.end(bundleZip);
      return;
    }
    res.writeHead(404);
    res.end('not found');
  });

  await new Promise((resolve) => releaseServer.listen(0, '127.0.0.1', resolve));
  const releasePort = releaseServer.address().port;
  mockBaseUrl = `http://127.0.0.1:${releasePort}`;

  const ctx = await createContext({
    logger: () => {},
    configOverride: {
      host: '127.0.0.1',
      port: 0,
      auth_enabled: false,
      outputs_dir: path.join(tmpHome, 'outputs'),
    },
  });
  ctx.publicDir = tmpPublic;

  // Seed PC↔mobile RisuAI sync save data BEFORE install/uninstall
  ctx.syncStore.push('pc-test-device', [
    {
      namespace: 'risuData',
      id: 'main:database.bin',
      payload: {
        kind: 'risuEntry',
        store: 'main',
        storageKey: 'database.bin',
        valueType: 'binary',
        blobSha256: 'a'.repeat(64),
        mimeType: 'application/octet-stream',
        sizeBytes: 128,
        updatedAt: Date.now(),
      },
      updatedAt: new Date().toISOString(),
    },
  ]);

  const server = createHttpServer(ctx);
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const pcPort = server.address().port;
  const pcBase = `http://127.0.0.1:${pcPort}`;

  try {
    // URL security checks
    assert.equal(
      isTrustedRisuDownloadUrl(
        'https://github.com/Yun9409/rona-mod-risu-bridge/releases/download/risu-latest/risu-version.json'
      ),
      true
    );
    assert.equal(isTrustedRisuDownloadUrl('http://evil.example.com/risu.zip'), false);
    assert.equal(isTrustedRisuDownloadUrl('https://evil.example.com/risu.zip'), false);

    // Zip Slip rejection check
    const evilZip = buildTestZip([{ name: '../escape.txt', data: 'bad' }]);
    assert.throws(() => extractRisuZipSafely(evilZip, path.join(tmpHome, 'zipslip-check')), /경로 이탈/);

    // Before install: status=false, /risu/index.html=404
    const statusBefore = await (await fetch(`${pcBase}/api/miniapps/risu/status`)).json();
    assert.equal(statusBefore.installed, false);
    assert.equal(statusBefore.hasOtaOverride, false);
    const risuMissing = await fetch(`${pcBase}/risu/index.html`);
    assert.equal(risuMissing.status, 404);

    // Install RisuAI on-demand via PC server API
    const installRes = await fetch(`${pcBase}/api/miniapps/risu/install`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        manifestUrl: `${mockBaseUrl}/risu-version.json`,
        force: true,
      }),
    });
    assert.equal(installRes.status, 200);
    const installJson = await installRes.json();
    assert.equal(installJson.ok, true);
    assert.equal(installJson.updated, true);
    assert.equal(installJson.shortSha, 'abcdef1');
    assert.equal(installJson.installDir, path.join(tmpHome, 'miniapps', 'risu'));
    assert.equal(existsSync(path.join(resolveRisuInstallDir(), 'index.html')), true);

    // After install: status=true and local HTTP serves /risu/* with no-store on HTML & bridge
    const statusAfter = await (await fetch(`${pcBase}/api/miniapps/risu/status`)).json();
    assert.equal(statusAfter.installed, true);
    assert.equal(statusAfter.hasOtaOverride, true);
    assert.equal(statusAfter.shortSha, 'abcdef1');

    const indexResp = await fetch(`${pcBase}/risu/index.html`);
    assert.equal(indexResp.status, 200);
    assert.equal(indexResp.headers.get('cache-control'), 'no-store');
    assert.ok((await indexResp.text()).includes('kora-risu-bridge.js'));

    const bridgeResp = await fetch(`${pcBase}/risu/kora-risu-bridge.js`);
    assert.equal(bridgeResp.status, 200);
    assert.equal(bridgeResp.headers.get('cache-control'), 'no-store');
    assert.ok((await bridgeResp.text()).includes('__KORA_RISU_BRIDGE_INSTALLED__'));

    const assetResp = await fetch(`${pcBase}/risu/assets/app.js`);
    assert.equal(assetResp.status, 200);
    assert.ok((await assetResp.text()).includes('risu-pc-ok'));

    // Re-check with force=false returns upToDate=true
    const upToDateJson = await (
      await fetch(`${pcBase}/api/miniapps/risu/install`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          manifestUrl: `${mockBaseUrl}/risu-version.json`,
          force: false,
        }),
      })
    ).json();
    assert.equal(upToDateJson.ok, true);
    assert.equal(upToDateJson.updated, false);
    assert.equal(upToDateJson.upToDate, true);

    // Uninstall RisuAI -> removes bundle ONLY, preserves SyncStore risuData 100%
    const uninstallRes = await fetch(`${pcBase}/api/miniapps/risu/uninstall`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: '{}',
    });
    assert.equal(uninstallRes.status, 200);
    const uninstallJson = await uninstallRes.json();
    assert.equal(uninstallJson.ok, true);
    assert.equal(uninstallJson.removed, true);
    assert.equal(uninstallJson.preservedSaveData, true);

    const statusRemoved = await (await fetch(`${pcBase}/api/miniapps/risu/status`)).json();
    assert.equal(statusRemoved.installed, false);
    assert.equal((await fetch(`${pcBase}/risu/index.html`)).status, 404);

    // SyncStore risuData MUST remain 100% intact!
    const pulled = ctx.syncStore.pull({ sinceCursor: 0, namespaces: ['risuData'] });
    assert.equal(pulled.records.length, 1);
    assert.equal(pulled.records[0].id, 'main:database.bin');

    // Electron same-origin protocol wiring check
    const electronMainSrc = readFileSync(path.join(repoRoot, 'electron', 'main.ts'), 'utf8');
    assert.ok(electronMainSrc.includes('resolveRisuInstallDir'));
    assert.ok(electronMainSrc.includes("decodedPath.startsWith('/risu/')"));
  } finally {
    await new Promise((resolve) => server.close(resolve));
    await new Promise((resolve) => releaseServer.close(resolve));
    if (prevHome === undefined) delete process.env.RONA_PC_SERVER_HOME;
    else process.env.RONA_PC_SERVER_HOME = prevHome;
    if (prevLoopback === undefined) delete process.env.RONA_RISU_ALLOW_LOOPBACK;
    else process.env.RONA_RISU_ALLOW_LOOPBACK = prevLoopback;
    rmSync(tmpHome, { recursive: true, force: true });
    rmSync(tmpPublic, { recursive: true, force: true });
  }
});
