import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';

import {
  SERVER_VERSION,
  configBackupFilePath,
  configFilePath,
  createContext,
  createHttpServer,
  loadConfig,
  sanitizeConfig,
  saveConfig,
  validateServerPassword,
} from '../dist/lib.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '..');

function readNormalized(relPath) {
  return readFileSync(path.join(repoRoot, relPath), 'utf8').replace(/\r\n/g, '\n');
}

function getFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address();
      const port = typeof addr === 'object' && addr ? addr.port : 0;
      srv.close(() => resolve(port));
    });
  });
}

describe('Patch v1.0.74 Audit Batch 6 — Custom Fixed Server Password Persistence & UI', () => {
  it('1. Bumps SERVER_VERSION and package.json to >= 1.0.74', () => {
    const pkg = JSON.parse(readNormalized('package.json'));
    assert.equal(SERVER_VERSION, pkg.version);
    const patch = Number(String(pkg.version).split('.')[2] || 0);
    assert.ok(patch >= 74, `Expected patch >= 74, got ${pkg.version}`);
  });

  it('2. Validates custom fixed server passwords safely for HTTP Bearer headers', () => {
    assert.deepEqual(validateServerPassword('MyRonaPass!2026'), {
      ok: true,
      value: 'MyRonaPass!2026',
    });
    assert.equal(validateServerPassword('abc').ok, false);
    assert.equal(validateServerPassword('   ').ok, false);
    assert.equal(validateServerPassword('has space').ok, false);
    assert.equal(validateServerPassword('line\nbreak').ok, false);
    assert.equal(validateServerPassword('한글비밀번호').ok, false);
  });

  it('3. Persists custom server password permanently across restarts, updates, empty patches & backup recovery', async () => {
    const tmpHome = mkdtempSync(path.join(os.tmpdir(), 'rona-pc-batch6-'));
    const prevHome = process.env.RONA_PC_SERVER_HOME;
    process.env.RONA_PC_SERVER_HOME = tmpHome;
    let server = null;
    try {
      const port = await getFreePort();
      const ctx = await createContext({
        configOverride: { host: '127.0.0.1', port, allow_localhost_without_auth: true },
        logger: () => {},
      });
      server = createHttpServer(ctx);
      await new Promise((resolve) => server.listen(port, '127.0.0.1', resolve));

      // Save user-defined fixed password via PUT /api/config
      const putRes = await fetch(`http://127.0.0.1:${port}/api/config`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          server_password: 'RonaFixed#2026',
          allow_localhost_without_auth: false,
        }),
      });
      assert.equal(putRes.status, 200);
      const putJson = await putRes.json();
      assert.equal(putJson.config.auth_token, 'RonaFixed#2026');
      assert.equal(putJson.config.auth_token_custom, true);

      // Invalid short password returns HTTP 400
      const badRes = await fetch(`http://127.0.0.1:${port}/api/config`, {
        method: 'PUT',
        headers: {
          'Content-Type': 'application/json',
          Authorization: 'Bearer RonaFixed#2026',
        },
        body: JSON.stringify({ server_password: '12' }),
      });
      assert.equal(badRes.status, 400);

      // Request without token is rejected once allow_localhost_without_auth is false
      const unauthRes = await fetch(`http://127.0.0.1:${port}/api/config`);
      assert.equal(unauthRes.status, 401);

      // Request with custom fixed password succeeds
      const authRes = await fetch(`http://127.0.0.1:${port}/api/config`, {
        headers: { Authorization: 'Bearer RonaFixed#2026' },
      });
      assert.equal(authRes.status, 200);
      const authJson = await authRes.json();
      assert.equal(authJson.auth_token, 'RonaFixed#2026');
      assert.equal(authJson.auth_token_custom, true);

      // Empty auth_token patch must never wipe or overwrite the custom password
      const sanitizedEmpty = sanitizeConfig({ auth_token: '' }, ctx.config);
      assert.equal(sanitizedEmpty.auth_token, 'RonaFixed#2026');
      assert.equal(sanitizedEmpty.auth_token_custom, true);

      // Simulated server restart/update: loadConfig() preserves custom fixed password without randomizing
      const reloaded = loadConfig();
      assert.equal(reloaded.auth_token, 'RonaFixed#2026');
      assert.equal(reloaded.auth_token_custom, true);

      // Simulated corrupted config.json on crash/update: recovers custom password from config.json.bak
      saveConfig(reloaded);
      writeFileSync(configFilePath(), '{corrupted-json', 'utf8');
      const recovered = loadConfig();
      assert.equal(recovered.auth_token, 'RonaFixed#2026');
      assert.equal(recovered.auth_token_custom, true);
      assert.ok(readFileSync(configBackupFilePath(), 'utf8').includes('RonaFixed#2026'));
    } finally {
      if (server) {
        await new Promise((resolve) => server.close(resolve));
      }
      if (prevHome === undefined) delete process.env.RONA_PC_SERVER_HOME;
      else process.env.RONA_PC_SERVER_HOME = prevHome;
      rmSync(tmpHome, { recursive: true, force: true });
    }
  });

  it('4. PC Server settings UI provides masked custom password input with show/hide toggle', () => {
    const html = readNormalized('public/settings/index.html');
    assert.match(html, /고정 서버 비밀번호 \(접속 토큰\)/);
    assert.match(html, /type:\s*'password'/);
    assert.match(html, /auth_token_custom/);
    assert.match(html, /사용자 지정 비밀번호 고정 중/);
    assert.match(html, /숨기기/);
  });
});
