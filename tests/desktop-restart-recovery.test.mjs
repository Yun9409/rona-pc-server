import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  SERVER_VERSION,
  bindPortWithRecovery,
  createContext,
  createDesktopDiagLogBuffer,
  createHttpServer,
  runWithTimeout,
} from '../dist/lib.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '..');

describe('PC Server Status Non-Blocking, Version Sync & Port 8787 Recovery', () => {
  it('SERVER_VERSION 상수가 package.json 버전과 일치한다', () => {
    const pkg = JSON.parse(fs.readFileSync(path.join(repoRoot, 'package.json'), 'utf8'));
    assert.equal(SERVER_VERSION, pkg.version);
  });

  it('runWithTimeout은 멈춘 unloadAll 작업을 지정 시간 안에 해제해 영구 잠금을 방지한다', async () => {
    const t0 = Date.now();
    const res = await runWithTimeout(
      () => new Promise(() => {
        /* never resolves */
      }),
      150,
      'unloadAll-hang'
    );
    const elapsed = Date.now() - t0;
    assert.equal(res.timedOut, true);
    assert.ok(elapsed < 1000, `타임아웃 해제가 지연됨: ${elapsed}ms`);
  });

  it('bindPortWithRecovery는 EADDRINUSE 시 기본 포트(8787)를 재시도해 복구한다', async () => {
    const calls = [];
    const logs = createDesktopDiagLogBuffer(50);
    let attempts = 0;
    const res = await bindPortWithRecovery({
      targetPort: 8787,
      host: '0.0.0.0',
      primaryRetryDelaysMs: [10, 10, 10],
      listenOn: async (port) => {
        calls.push(port);
        attempts += 1;
        if (attempts < 3) {
          const e = new Error('in use');
          e.code = 'EADDRINUSE';
          throw e;
        }
        return port;
      },
      onLog: (stage, msg) => logs.record(stage, msg),
    });
    assert.equal(res.boundPort, 8787);
    assert.equal(res.requestedPort, 8787);
    assert.equal(res.portConflict, false);
    assert.deepEqual(calls, [8787, 8787, 8787]);
    assert.ok(logs.getLines().some((l) => l.includes('재시도')));
  });

  it('bindPortWithRecovery는 8787이 계속 점유 중일 때 랜덤 포트(0)로 조용히 넘어가지 않고 순차 포트와 충돌 안내를 반환한다', async () => {
    const attemptedPorts = [];
    const logs = createDesktopDiagLogBuffer(50);
    const res = await bindPortWithRecovery({
      targetPort: 8787,
      host: '0.0.0.0',
      primaryRetryDelaysMs: [10, 10],
      fallbackRange: 5,
      inspectOwner: async () => ({ pid: 43210, processName: 'RONA Desktop.exe' }),
      listenOn: async (port) => {
        attemptedPorts.push(port);
        if (port === 8787) {
          const e = new Error('in use');
          e.code = 'EADDRINUSE';
          throw e;
        }
        return port;
      },
      onLog: (stage, msg) => logs.record(stage, msg),
    });

    assert.ok(!attemptedPorts.includes(0), '조용히 랜덤 포트(0)를 바인딩하면 안 됨');
    assert.equal(res.requestedPort, 8787);
    assert.equal(res.boundPort, 8788);
    assert.equal(res.portConflict, true);
    assert.ok(res.portConflictMessage.includes('8787'));
    assert.ok(res.portConflictMessage.includes('8788'));
    assert.ok(res.portConflictMessage.includes('43210'));
    assert.ok(logs.getLines().some((l) => l.includes('[port-conflict]') && l.includes('8787')));
  });

  it('httpServer buildStatus는 refreshGpu를 동기 대기하지 않고 triggerGpuRefresh로 백그라운드 갱신한다', () => {
    const httpSrc = fs.readFileSync(path.join(repoRoot, 'src/httpServer.ts'), 'utf8');
    const buildStatusSlice = httpSrc.slice(
      httpSrc.indexOf('async function buildStatus'),
      httpSrc.indexOf('async function buildStatus') + 300
    );
    assert.ok(!buildStatusSlice.includes('await ctx.refreshGpu()'));
    assert.ok(buildStatusSlice.includes('ctx.triggerGpuRefresh()'));
    assert.ok(httpSrc.includes("p === '/api/sd/logs'"));
  });

  it('GET /api/status는 GPU 갱신이 지연되어도 캐시 값으로 즉시 응답하고 백그라운드 갱신을 트리거한다', async () => {
    const ctx = await createContext({
      logger: () => {},
      configOverride: { host: '127.0.0.1', port: 0, access_token: '' },
    });
    let triggerCount = 0;
    ctx.refreshGpu = async () => {
      await new Promise((r) => setTimeout(r, 3000));
      return ctx.gpu;
    };
    ctx.triggerGpuRefresh = () => {
      triggerCount += 1;
    };
    const server = createHttpServer(ctx);
    await new Promise((resolve, reject) => {
      server.once('error', reject);
      server.listen(0, '127.0.0.1', resolve);
    });
    try {
      const addr = server.address();
      const port = typeof addr === 'object' && addr ? addr.port : 0;
      const t0 = Date.now();
      const res = await fetch(`http://127.0.0.1:${port}/api/status`);
      const elapsed = Date.now() - t0;
      assert.equal(res.status, 200);
      const body = await res.json();
      assert.equal(body.ok, true);
      assert.equal(body.version, SERVER_VERSION);
      assert.ok(elapsed < 1000, `GET /api/status가 GPU 갱신을 블로킹함: ${elapsed}ms`);
      assert.equal(triggerCount, 1);

      const logRes = await fetch(`http://127.0.0.1:${port}/api/sd/logs`);
      assert.equal(logRes.status, 200);
      const logBody = await logRes.json();
      assert.equal(logBody.ok, true);
      assert.equal(Array.isArray(logBody.lines), true);
      assert.equal(Array.isArray(logBody.serverLogs), true);
    } finally {
      await new Promise((resolve) => server.close(resolve));
    }
  });
});
