import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';

import { SERVER_VERSION, buildSilentNsisUpdateScript } from '../dist/lib.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '..');

function readNormalized(relPath) {
  return readFileSync(path.join(repoRoot, relPath), 'utf8').replace(/\r\n/g, '\n');
}

describe('Patch v1.0.73 Audit Batch 5 — Sync Timeout, Web OTA SHA-256 & Cross-Platform Updater', () => {
  it('1. Bumps SERVER_VERSION and package.json to 1.0.73', () => {
    const pkg = JSON.parse(readNormalized('package.json'));
    assert.equal(SERVER_VERSION, pkg.version);
    const patch = Number(String(pkg.version).split('.')[2] || 0);
    assert.ok(patch >= 73, `Expected patch >= 73, got ${pkg.version}`);
  });

  it('2. Aligns httpServer long-running route timeout with /api/sync/*, audio install & update routes (P1-26)', () => {
    const src = readNormalized('src/httpServer.ts');
    assert.match(src, /isLongRunningRoute/);
    assert.match(src, /pathname\.startsWith\('\/api\/sync\/'\)/);
    assert.match(src, /pathname\.startsWith\('\/api\/audio\/models\/'\)/);
    assert.match(src, /pathname\.startsWith\('\/api\/update\/'\)/);
  });

  it('3. Verifies Web OTA bundle SHA-256 before extraction in Electron main process (P0-13)', () => {
    const src = readNormalized('electron/main.ts');
    assert.match(src, /createHash/);
    assert.match(src, /zipSha256/);
    assert.match(src, /createHash\('sha256'\)\.update\(zipBuf\)\.digest\('hex'\)/);
  });

  it('4. Produces consistent Windows NSIS script paths regardless of host OS (Batch 4 QA #2)', () => {
    const script = buildSilentNsisUpdateScript({
      installerPath: 'C:\\Temp\\RONA-Desktop-Setup-1.0.73.exe',
      installDir: 'C:\\Users\\tester\\AppData\\Local\\Programs\\RONA Desktop',
      relaunchExePath: 'C:\\Users\\tester\\AppData\\Local\\Programs\\RONA Desktop\\RONA Desktop.exe',
      waitPid: 4321,
    });
    const norm = script.replace(/\r\n/g, '\n');
    assert.match(norm, /set "RONA_UPD_INSTALLER=C:\\Temp\\RONA-Desktop-Setup-1\.0\.73\.exe"/);
    assert.match(
      norm,
      /set "RONA_UPD_INSTALL_DIR=C:\\Users\\tester\\AppData\\Local\\Programs\\RONA Desktop"/
    );
    assert.match(norm, /set "RONA_UPD_TARGET_IMAGE=RONA Desktop\.exe"/);
  });
});
