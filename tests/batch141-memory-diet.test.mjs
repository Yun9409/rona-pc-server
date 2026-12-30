import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, '..');
const libUrl = new URL(`file:///${path.join(repoRoot, 'dist', 'lib.mjs').replace(/\\/g, '/')}`).href;
const lib = await import(libUrl);

function readNorm(relPath) {
  return readFileSync(path.join(repoRoot, relPath), 'utf8').replace(/\r\n/g, '\n');
}

function makeMockSdServerScript() {
  return `
import http from 'node:http';
import { appendFileSync } from 'node:fs';

const args = process.argv.slice(2);
if (args.includes('--help')) {
  console.log('Usage: sd-server --listen-ip <ip> --listen-port <port> --model <path> --hires-upscalers-dir <dir> --batched-cfg <on|off>');
  process.exit(0);
}
const logFile = process.env.MOCK_SD_ARGS_LOG;
if (logFile) {
  appendFileSync(logFile, JSON.stringify(args) + '\\n');
}
const portIdx = args.indexOf('--listen-port');
const port = portIdx >= 0 ? Number(args[portIdx + 1]) : 18999;

const PNG_1X1_B64 = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';

const srv = http.createServer((req, res) => {
  if (req.url === '/health' || req.url === '/sdcpp/v1/capabilities') {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ ok: true, upscalers: [{ name: '4x-UltraSharp', model: true }] }));
    return;
  }
  if (req.url === '/sdcpp/v1/img_gen' && req.method === 'POST') {
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ job_id: 'mock-job-1', poll_url: '/sdcpp/v1/jobs/mock-job-1' }));
    });
    return;
  }
  if (req.url === '/sdcpp/v1/jobs/mock-job-1' && req.method === 'GET') {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ status: 'completed', result: { data: [{ b64_json: PNG_1X1_B64 }] } }));
    return;
  }
  if (req.url === '/sdapi/v1/txt2img' && req.method === 'POST') {
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ images: [PNG_1X1_B64] }));
    });
    return;
  }
  res.writeHead(404);
  res.end('not found');
});
srv.listen(port, '127.0.0.1', () => {
  console.log('mock sd-server listening on ' + port);
});
process.on('SIGTERM', () => srv.close(() => process.exit(0)));
`;
}

describe('Batch 14.1 (PC Server & Desktop Shell): memory diet for hires upscalers and tray cache clear', () => {
  it('1. resolveRequestedHiresUpscalerPlan disables upscaler dir for normal generation and builtin Latent/Lanczos hires', () => {
    assert.deepEqual(lib.resolveRequestedHiresUpscalerPlan({ prompt: 'a cat' }), {
      needsUpscalerDir: false,
      hiresEnabled: false,
      requestedRef: '',
    });

    assert.deepEqual(
      lib.resolveRequestedHiresUpscalerPlan({
        prompt: 'a cat',
        hiresFix: { enabled: 'off', upscaler: 'esrgan', upscalerModel: '4x-UltraSharp' },
      }),
      {
        needsUpscalerDir: false,
        hiresEnabled: false,
        requestedRef: '',
      }
    );

    assert.deepEqual(
      lib.resolveRequestedHiresUpscalerPlan({
        prompt: 'a cat',
        hiresFix: { enabled: 'on', upscaler: 'Latent (bicubic antialiased)' },
      }),
      {
        needsUpscalerDir: false,
        hiresEnabled: true,
        requestedRef: '',
      }
    );

    assert.deepEqual(
      lib.resolveRequestedHiresUpscalerPlan({
        prompt: 'a cat',
        hiresFix: { enabled: 'on', upscaler: 'Lanczos' },
      }),
      {
        needsUpscalerDir: false,
        hiresEnabled: true,
        requestedRef: '',
      }
    );

    assert.deepEqual(
      lib.resolveRequestedHiresUpscalerPlan({
        prompt: 'a cat',
        hiresFix: { enabled: 'on', upscaler: 'esrgan', upscalerModel: '4x-UltraSharp' },
      }),
      {
        needsUpscalerDir: true,
        hiresEnabled: true,
        requestedRef: '4x-UltraSharp',
      }
    );

    assert.deepEqual(
      lib.resolveRequestedHiresUpscalerPlan({
        prompt: 'a cat',
        enable_hr: true,
        hr_upscaler: 'RealESRGAN_x4plus_anime_6B.pth',
      }),
      {
        needsUpscalerDir: true,
        hiresEnabled: true,
        requestedRef: 'RealESRGAN_x4plus_anime_6B.pth',
      }
    );
  });

  it('2. prepareHiresUpscalersDir isolates only the requested upscaler inside upscaler-links instead of mounting parent dir', async () => {
    const tmpDir = mkdtempSync(path.join(os.tmpdir(), 'rona-b141-upstage-'));
    try {
      const upscalersParent = path.join(tmpDir, 'shared_upscalers');
      const runtimeDir = path.join(tmpDir, 'runtime');
      mkdirSync(upscalersParent, { recursive: true });
      mkdirSync(runtimeDir, { recursive: true });

      const ultraSharpPath = path.join(upscalersParent, '4x-UltraSharp.pth');
      const anime6bPath = path.join(upscalersParent, 'RealESRGAN_x4plus_anime_6B.pth');
      const unrelatedFile = path.join(upscalersParent, 'unrelated_large_blob.safetensors');
      writeFileSync(ultraSharpPath, Buffer.from('ultra-sharp-weights'));
      writeFileSync(anime6bPath, Buffer.from('anime-6b-weights'));
      writeFileSync(unrelatedFile, Buffer.from('unrelated-file-must-not-be-mounted'));

      const catalog = {
        scannedAt: Date.now(),
        warnings: [],
        models: [
          {
            id: 'up-ultrasharp',
            category: 'upscalers',
            filename: '4x-UltraSharp.pth',
            displayName: '4x-UltraSharp',
            relativePath: 'upscalers/4x-UltraSharp.pth',
            absolutePath: ultraSharpPath,
            sizeBytes: 19,
            mtimeMs: Date.now(),
          },
          {
            id: 'up-anime6b',
            category: 'upscalers',
            filename: 'RealESRGAN_x4plus_anime_6B.pth',
            displayName: 'RealESRGAN_x4plus_anime_6B',
            relativePath: 'upscalers/RealESRGAN_x4plus_anime_6B.pth',
            absolutePath: anime6bPath,
            sizeBytes: 16,
            mtimeMs: Date.now(),
          },
        ],
      };

      const mgr = new lib.VramManager({
        getConfig: () => ({ ...lib.defaultConfig(), runtime_dir: runtimeDir }),
        getCatalog: () => catalog,
        getPresets: () => ({
          llm_default: lib.defaultLlmPreset(),
          sd_default: lib.defaultSdPreset(),
          llm: {},
          sd: {},
        }),
        getRuntime: () => ({
          backend: 'cpu',
          cuda: { source: 'none', version: '', path: '' },
          llamaServerPath: '',
          bmoeServerPath: '',
          bmoeCudaPackReady: false,
          bmoeVersion: '',
          sdServerPath: '',
          sdCliPath: '',
        }),
        logger: () => {},
      });

      const staged = await mgr.prepareHiresUpscalersDir(catalog, runtimeDir, '4x-UltraSharp');
      assert.ok(staged.dir, 'staged dir must be returned');
      assert.ok(staged.stagedDir, 'stagedDir must be non-null (never direct parent mount)');
      assert.notEqual(
        path.resolve(staged.dir).toLowerCase(),
        path.resolve(upscalersParent).toLowerCase(),
        'must not directly mount raw parent folder'
      );
      assert.ok(
        path.resolve(staged.dir).toLowerCase().includes(path.join('upscaler-links').toLowerCase()),
        `expected staged dir under upscaler-links, got ${staged.dir}`
      );
      const filesInStaged = readdirSync(staged.dir);
      assert.deepEqual(filesInStaged, ['4x-UltraSharp.pth']);
      assert.equal(staged.entries.length, 1);
      assert.equal(staged.entries[0].stem, '4x-UltraSharp');
    } finally {
      rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('3. VramManager omits --hires-upscalers-dir for normal image generation and passes isolated upscaler-links dir when Hires Fix ESRGAN is requested', async () => {
    const tmpDir = mkdtempSync(path.join(os.tmpdir(), 'rona-b141-sdrun-'));
    const origEnvLog = process.env.MOCK_SD_ARGS_LOG;
    try {
      const runtimeDir = path.join(tmpDir, 'runtime');
      const modelsDir = path.join(tmpDir, 'models');
      const upscalersDir = path.join(tmpDir, 'upscalers');
      const outputDir = path.join(tmpDir, 'out');
      mkdirSync(runtimeDir, { recursive: true });
      mkdirSync(modelsDir, { recursive: true });
      mkdirSync(upscalersDir, { recursive: true });
      mkdirSync(outputDir, { recursive: true });

      const ckptPath = path.join(modelsDir, 'test-ckpt.safetensors');
      const ultraPath = path.join(upscalersDir, '4x-UltraSharp.pth');
      const otherUpPath = path.join(upscalersDir, 'OtherUpscaler.pth');
      writeFileSync(ckptPath, Buffer.from('stub-checkpoint'));
      writeFileSync(ultraPath, Buffer.from('stub-ultrasharp'));
      writeFileSync(otherUpPath, Buffer.from('stub-other'));

      const mockScript = path.join(tmpDir, 'mock-sd-server.mjs');
      const argsLogFile = path.join(tmpDir, 'sd-args.jsonl');
      writeFileSync(mockScript, makeMockSdServerScript(), 'utf8');
      process.env.MOCK_SD_ARGS_LOG = argsLogFile;

      const cfg = {
        ...lib.defaultConfig(),
        runtime_dir: runtimeDir,
        output_dir: outputDir,
        sd_unload_grace_sec: 0,
        sd_binary_path: process.execPath,
        sd_binary_prefix_args: [mockScript],
      };
      const catalog = {
        scannedAt: Date.now(),
        warnings: [],
        models: [
          {
            id: 'ckpt-1',
            category: 'checkpoints',
            filename: 'test-ckpt.safetensors',
            displayName: 'test-ckpt',
            relativePath: 'checkpoints/test-ckpt.safetensors',
            absolutePath: ckptPath,
            sizeBytes: 15,
            mtimeMs: Date.now(),
          },
          {
            id: 'up-1',
            category: 'upscalers',
            filename: '4x-UltraSharp.pth',
            displayName: '4x-UltraSharp',
            relativePath: 'upscalers/4x-UltraSharp.pth',
            absolutePath: ultraPath,
            sizeBytes: 15,
            mtimeMs: Date.now(),
          },
          {
            id: 'up-2',
            category: 'upscalers',
            filename: 'OtherUpscaler.pth',
            displayName: 'OtherUpscaler',
            relativePath: 'upscalers/OtherUpscaler.pth',
            absolutePath: otherUpPath,
            sizeBytes: 10,
            mtimeMs: Date.now(),
          },
        ],
      };

      const mgr = new lib.VramManager({
        getConfig: () => cfg,
        getCatalog: () => catalog,
        getPresets: () => ({
          llm_default: lib.defaultLlmPreset(),
          sd_default: lib.defaultSdPreset(),
          llm: {},
          sd: {},
        }),
        getRuntime: () => ({
          backend: 'cpu',
          cuda: { source: 'none', version: '', path: '' },
          llamaServerPath: '',
          bmoeServerPath: '',
          bmoeCudaPackReady: false,
          bmoeVersion: '',
          sdServerPath: process.execPath,
          sdCliPath: '',
        }),
        logger: () => {},
      });

      const waitForJob = async (id, timeoutMs = 15000) => {
        const deadline = Date.now() + timeoutMs;
        while (Date.now() < deadline) {
          const snap = mgr.getJobSnapshot(id);
          if (snap && (snap.status === 'done' || snap.status === 'error' || snap.status === 'cancelled')) {
            return snap;
          }
          await new Promise((r) => setTimeout(r, 25));
        }
        throw new Error(`Timed out waiting for job ${id}`);
      };

      try {
        // Run 1: Normal image generation -> MUST NOT pass --hires-upscalers-dir
        const job1 = mgr.createSdJob({
          model: 'ckpt-1',
          prompt: 'plain portrait',
          width: 512,
          height: 512,
          steps: 4,
        });
        const done1 = await waitForJob(job1.id);
        assert.equal(done1?.status, 'done', `job1 failed: ${done1?.error}`);

        // Run 2: Hires Fix ESRGAN requesting 4x-UltraSharp -> MUST pass isolated upscaler-links dir with ONLY 4x-UltraSharp.pth
        const job2 = mgr.createSdJob({
          model: 'ckpt-1',
          prompt: 'hires portrait',
          width: 512,
          height: 512,
          steps: 4,
          hiresFix: {
            enabled: 'on',
            upscaler: 'esrgan',
            upscalerModel: '4x-UltraSharp',
            scale: 1.5,
          },
        });
        const done2 = await waitForJob(job2.id);
        assert.equal(done2?.status, 'done', `job2 failed: ${done2?.error}`);

        const lines = readFileSync(argsLogFile, 'utf8')
          .trim()
          .split(/\r?\n/)
          .map((l) => JSON.parse(l));
        assert.equal(lines.length, 2, `expected 2 sd-server launches, got ${lines.length}`);

        const normalArgs = lines[0];
        assert.equal(
          normalArgs.includes('--hires-upscalers-dir'),
          false,
          `normal generation must omit --hires-upscalers-dir, got: ${normalArgs.join(' ')}`
        );

        const hiresArgs = lines[1];
        const upDirFlagIdx = hiresArgs.indexOf('--hires-upscalers-dir');
        assert.ok(upDirFlagIdx >= 0 && upDirFlagIdx + 1 < hiresArgs.length, 'hires run must pass --hires-upscalers-dir');
        const passedUpDir = hiresArgs[upDirFlagIdx + 1];
        assert.notEqual(
          path.resolve(passedUpDir).toLowerCase(),
          path.resolve(upscalersDir).toLowerCase(),
          'must not mount raw upscalers parent directory'
        );
        assert.ok(passedUpDir.toLowerCase().includes('upscaler-links'));
        assert.deepEqual(readdirSync(passedUpDir), ['4x-UltraSharp.pth']);
      } finally {
        await mgr.unloadAll().catch(() => undefined);
      }
    } finally {
      if (origEnvLog === undefined) delete process.env.MOCK_SD_ARGS_LOG;
      else process.env.MOCK_SD_ARGS_LOG = origEnvLog;
      rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('4. vramManager prunes stagedUpscalersDir on cleanup & electron/main.ts clears Chromium cache on tray minimize', () => {
    const vramSrc = readNorm('src/vramManager.ts');
    assert.match(vramSrc, /let stagedUpscalersDir:\s*string \| null = null;/);
    assert.match(vramSrc, /stagedUpscalersDir = upscalerMount\.stagedDir;/);
    assert.match(vramSrc, /shouldPruneUpscalers[\s\S]*?pruneStagedPoolDirs\(cfg\.runtime_dir,\s*2\)/);

    const electronSrc = readNorm('electron/main.ts');
    assert.match(
      electronSrc,
      /function minimizeMainWindowToTray[\s\S]*?session\.defaultSession\.clearCache\(\)\.catch\(\(\) => undefined\)/
    );
  });

  it('5. package.json, package-lock.json, and SERVER_VERSION remain synchronized (>= 1.0.85)', () => {
    const pkg = JSON.parse(readNorm('package.json'));
    const lock = JSON.parse(readNorm('package-lock.json'));
    assert.equal(lock.version, pkg.version);
    assert.equal(lock.packages?.['']?.version, pkg.version);
    assert.equal(lib.SERVER_VERSION, pkg.version);
    assert.ok(lib.compareVersions(pkg.version, '1.0.85') >= 0);
  });
});
