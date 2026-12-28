import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync } from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';

const here = path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1'));
const repo = path.resolve(here, '..');
const home = mkdtempSync(path.join(os.tmpdir(), 'rona-pc-sse-test-'));
mkdirSync(home, { recursive: true });
process.env.RONA_PC_SERVER_HOME = home;
process.env.RONA_PC_SERVER_PUBLIC = path.join(repo, 'public');

const libHref = new URL(`file:///${path.join(repo, 'dist', 'lib.mjs').replace(/\\/g, '/')}`).href;
const lib = await import(libHref);

function openSse(port, reqPath) {
  return new Promise((resolve, reject) => {
    const req = http.request(
      { host: '127.0.0.1', port, path: reqPath, method: 'GET', headers: { Accept: 'text/event-stream' } },
      (res) => {
        let ended = false;
        let firstData = '';
        res.on('data', (chunk) => {
          firstData += chunk.toString('utf8');
          if (firstData.includes('event: ready')) {
            resolve({ req, res, isEnded: () => ended, firstData });
          }
        });
        res.on('end', () => {
          ended = true;
        });
        res.on('close', () => {
          ended = true;
        });
      }
    );
    req.on('error', reject);
    req.end();
  });
}

describe('HTTP concurrency, timeouts, and SSE lifecycle', () => {
  let ctx;
  let server;
  let port;

  before(async () => {
    ctx = await lib.createContext({
      configOverride: { host: '127.0.0.1', port: 0, auth_enabled: false },
      logger: () => {},
    });
    server = lib.createHttpServer(ctx);
    await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
    port = server.address().port;
  });

  after(async () => {
    await new Promise((resolve) => server.close(resolve));
    await ctx?.manager?.unloadAll?.().catch(() => undefined);
    rmSync(home, { recursive: true, force: true });
  });

  it('keeps headersTimeout strictly greater than keepAliveTimeout', () => {
    assert.ok(
      server.headersTimeout > server.keepAliveTimeout,
      `Expected headersTimeout (${server.headersTimeout}) > keepAliveTimeout (${server.keepAliveTimeout})`
    );
    assert.equal(server.requestTimeout, 0);
  });

  it('serves /api/ping and /api/status swiftly under 10 concurrent SSE connections (evicting oldest > cap)', async () => {
    const streams = [];
    try {
      for (let i = 0; i < 10; i += 1) {
        streams.push(await openSse(port, '/api/sync/events'));
      }
      await new Promise((r) => setTimeout(r, 80));

      // Oldest 2 streams should have been evicted due to MAX_SYNC_SSE_CONNECTIONS = 8
      assert.equal(streams[0].isEnded(), true, 'oldest SSE stream #0 should be evicted');
      assert.equal(streams[1].isEnded(), true, 'oldest SSE stream #1 should be evicted');
      assert.equal(streams[9].isEnded(), false, 'newest SSE stream #9 should stay open');

      const t0 = Date.now();
      const [pingRes, statusRes] = await Promise.all([
        fetch(`http://127.0.0.1:${port}/api/ping`, { signal: AbortSignal.timeout(3000) }),
        fetch(`http://127.0.0.1:${port}/api/status`, { signal: AbortSignal.timeout(3000) }),
      ]);
      const elapsed = Date.now() - t0;
      assert.equal(pingRes.status, 200);
      assert.equal(statusRes.status, 200);
      const pingJson = await pingRes.json();
      const statusJson = await statusRes.json();
      assert.equal(pingJson.ok, true);
      assert.equal(statusJson.ok, true);
      assert.ok(elapsed < 2000, `Expected fast ping/status under SSE load, got ${elapsed}ms`);
    } finally {
      for (const s of streams) {
        s.req.destroy();
      }
    }
  });

  it('remains responsive after burst concurrent /api/ping + /api/status calls', async () => {
    const tasks = [];
    for (let i = 0; i < 20; i += 1) {
      const endpoint = i % 2 === 0 ? '/api/ping' : '/api/status';
      tasks.push(
        fetch(`http://127.0.0.1:${port}${endpoint}`, { signal: AbortSignal.timeout(3000) }).then((r) => r.status)
      );
    }
    const statuses = await Promise.all(tasks);
    assert.ok(statuses.every((s) => s === 200), `Expected all 200, got ${JSON.stringify(statuses)}`);
  });
});
