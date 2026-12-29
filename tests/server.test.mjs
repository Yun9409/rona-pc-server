import assert from 'node:assert/strict';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const repo = path.resolve(here, '..');
const home = mkdtempSync(path.join(os.tmpdir(), 'rona-pc-server-test-'));
const logDir = path.join(home, 'mocklogs');
mkdirSync(logDir, { recursive: true });
process.env.RONA_PC_SERVER_HOME = home;
process.env.RONA_PC_SERVER_PUBLIC = path.join(repo, 'public');
process.env.MOCK_LOG_DIR = logDir;

const lib = await import(pathToFileURLHref(path.join(repo, 'dist', 'lib.mjs')));
function pathToFileURLHref(p) {
  return new URL(`file:///${p.replace(/\\/g, '/')}`).href;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const alive = (pid) => {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
};
const readPid = (name) => Number(readFileSync(path.join(logDir, name), 'utf8'));

function req(port, method, p, { body, headers = {}, raw = false } = {}) {
  return new Promise((resolve, reject) => {
    const data = body === undefined ? null : Buffer.from(JSON.stringify(body));
    const r = http.request(
      { host: '127.0.0.1', port, method, path: p, headers: { ...(data ? { 'Content-Type': 'application/json', 'Content-Length': data.length } : {}), ...headers } },
      (res) => {
        const chunks = [];
        res.on('data', (c) => chunks.push(c));
        res.on('end', () => {
          const buf = Buffer.concat(chunks);
          const text = buf.toString('utf8');
          let json = null;
          if (!raw) {
            try {
              json = JSON.parse(text);
            } catch {}
          }
          resolve({ status: res.statusCode, headers: res.headers, text, json, buf });
        });
      }
    );
    r.on('error', reject);
    if (data) r.write(data);
    r.end();
  });
}

async function waitFor(fn, timeoutMs = 8000, step = 50) {
  const start = Date.now();
  for (;;) {
    const v = await fn();
    if (v) return v;
    if (Date.now() - start > timeoutMs) throw new Error('waitFor 시간 초과');
    await sleep(step);
  }
}

let ctx;
let server;
let port;
const serverLogs = [];
const modelsRoot = path.join(home, 'models');

before(async () => {
  const touch = (rel, size = 16) => {
    const f = path.join(modelsRoot, rel);
    mkdirSync(path.dirname(f), { recursive: true });
    writeFileSync(f, Buffer.alloc(size, 1));
    return f;
  };
  touch('llm/test-model-q4.gguf');
  touch('llm/other-model.gguf');
  touch('llm/draft/mtp-draft.gguf');
  touch('comfy/checkpoints/sdxl-base.safetensors');
  touch('comfy/checkpoints/old.ckpt');
  touch('comfy/diffusion_models/flux-dev.safetensors');
  touch('comfy/unet/z-image.safetensors');
  touch('comfy/loras/style-a.safetensors');
  touch('comfy/loras/sub/nested/detail-b.safetensors');
  touch('comfy/loras/off-c.safetensors');
  touch('comfy/vae/sdxl-vae.safetensors');
  touch('comfy/clip/clip_l.safetensors');
  touch('comfy/text_encoders/t5xxl.safetensors');
  touch('comfy/notes.txt');
  writeFileSync(path.join(modelsRoot, 'secret.gguf'), 'secret');

  ctx = await lib.createContext({
    logger: (msg) => serverLogs.push(msg),
    configOverride: {
      host: '127.0.0.1',
      port: 0,
      comfyui_models_root: path.join(modelsRoot, 'comfy'),
      llm_dirs: [path.join(modelsRoot, 'llm')],
      draft_mtp_dirs: [path.join(modelsRoot, 'llm', 'draft')],
      llama_binary_path: process.execPath,
      llama_binary_prefix_args: [path.join(here, 'mock', 'llama-mock.mjs')],
      sd_binary_path: process.execPath,
      sd_binary_prefix_args: [path.join(here, 'mock', 'sd-mock.mjs')],
      llm_idle_timeout_sec: 1.8,
      sd_unload_grace_sec: 0,
      outputs_dir: path.join(home, 'outputs'),
      runtime_dir: path.join(home, 'runtime'),
      auth_enabled: true,
      auth_token: 'test-token-1234',
    },
  });
  ctx.rescan();
  server = lib.createHttpServer(ctx);
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  port = server.address().port;
});

after(async () => {
  try {
    await ctx.manager.unloadAll();
  } catch {}
  await new Promise((r) => server.close(r));
  rmSync(home, { recursive: true, force: true });
});

describe('하드웨어·CUDA 런타임', () => {
  it('nvidia-smi 출력 파싱 (8GB CUDA GPU, sm_89)', () => {
    const gpu = lib.parseNvidiaSmiCsv('NVIDIA GeForce Desktop GPU 8GB, 8192, 7775, 100, 621.47, 8.9\n');
    assert.equal(gpu.backend, 'cuda');
    assert.equal(gpu.vramTotalMb, 8192);
    assert.equal(gpu.smArch, 'sm_89');
  });

  it('실제 PC GPU 감지', async (t) => {
    const gpu = await lib.detectGpu();
    t.diagnostic(`감지된 장치: ${gpu.deviceName} · ${gpu.backend} · ${gpu.vramTotalMb}MB`);
    if (process.env.RONA_EXPECT_GPU) {
      assert.equal(gpu.backend, 'cuda');
      assert.ok(gpu.deviceName.includes(process.env.RONA_EXPECT_GPU), `장치 이름에 ${process.env.RONA_EXPECT_GPU} 포함 필요: ${gpu.deviceName}`);
      assert.ok(gpu.vramTotalMb > 7000);
    } else {
      assert.ok(['cuda', 'rocm', 'vulkan', 'cpu'].includes(gpu.backend));
    }
  });

  it('하이브리드 CPU 권장 스레드 및 VRAM별 동적 프리셋', () => {
    const cpu = lib.detectCpu();
    assert.ok(cpu.logicalCores > 0);
    const pre = lib.recommendedLlmPreset8gb({ ...cpu, recommendedThreads: 6, recommendedThreadsBatch: 10 });
    assert.equal(pre.threads, 6);
    assert.equal(pre.threads_batch, 10);
    assert.equal(pre.cache_type_k, 'q8_0');
    assert.equal(pre.ubatch_size, 256);
    assert.equal(pre.parallel, 1);
    const lowPre = lib.recommendedLlmPreset(cpu, { backend: 'cuda', vramTotalMb: 4096 });
    assert.equal(lowPre.ctx_size, 4096);
    const highPre = lib.recommendedLlmPreset(cpu, { backend: 'cuda', vramTotalMb: 24576 });
    assert.equal(highPre.ctx_size, 16384);
    const lowSd = lib.recommendedSdPreset(cpu, { backend: 'cpu', vramTotalMb: 0 });
    assert.equal(lowSd.vae_on_cpu, true);
    assert.equal(lowSd.vae_tile_size, 256);
    assert.equal(lowSd.attn_type, 'off');
    const highSd = lib.recommendedSdPreset(cpu, { backend: 'cuda', vramTotalMb: 24576 });
    assert.equal(highSd.offload_to_cpu, false);
    assert.equal(highSd.vae_tiling, false);
    assert.equal(highSd.attn_type, 'sage');
  });

  it('CUDA: 시스템 12.x 우선, 없으면 번들 DLL을 PATH 앞에 배치', { skip: process.platform !== 'win32' }, () => {
    const rt = path.join(home, 'rt-probe');
    const dlls = ['cudart64_12.dll', 'cublas64_12.dll', 'cublasLt64_12.dll'];
    const bundled = path.join(rt, 'cuda');
    mkdirSync(bundled, { recursive: true });
    for (const d of dlls) writeFileSync(path.join(bundled, d), 'x');
    const emptyEnv = { PATH: '', Path: '', ProgramFiles: path.join(home, 'no-program-files') };
    const none = lib.probeCuda(path.join(home, 'rt-empty'), emptyEnv);
    assert.equal(none.source, 'none');
    const b = lib.probeCuda(rt, emptyEnv);
    assert.equal(b.source, 'bundled');
    assert.equal(b.path, bundled);
    assert.deepEqual(b.notes, [], '번들 CUDA 정상 동작 시 경고 notes를 남기지 않음');

    const sysRoot = path.join(home, 'CUDA', 'v12.6');
    mkdirSync(path.join(sysRoot, 'bin'), { recursive: true });
    for (const d of dlls) writeFileSync(path.join(sysRoot, 'bin', d), 'x');
    const s = lib.probeCuda(rt, { ...emptyEnv, CUDA_PATH: sysRoot });
    assert.equal(s.source, 'system');
    assert.equal(s.version, '12.6');

    // 버전 불일치(13.x DLL 이름)면 시스템을 쓰지 않고 번들 사용
    const mismatch = path.join(home, 'CUDA', 'v13.0');
    mkdirSync(path.join(mismatch, 'bin'), { recursive: true });
    for (const d of ['cudart64_13.dll', 'cublas64_13.dll', 'cublasLt64_13.dll']) writeFileSync(path.join(mismatch, 'bin', d), 'x');
    const m = lib.probeCuda(rt, { ...emptyEnv, CUDA_PATH: mismatch });
    assert.equal(m.source, 'bundled');

    const info = { backend: 'cuda', runtimeDir: rt, cuda: b, llamaServerPath: '', sdServerPath: '', manifest: null, notes: [] };
    const env = lib.buildRuntimeEnv({ PATH: 'C:\\Windows' }, info, path.join(rt, 'llama', 'llama-server.exe'));
    const first = String(env.PATH || env.Path).split(path.delimiter);
    assert.equal(first[0], path.join(rt, 'llama'));
    assert.equal(first[1], bundled);
  });

  it('릴리스 자산 선택: b* 태그의 CUDA 12 빌드와 cudart를 함께 고름', () => {
    const rel = (tag, names) => ({ tag_name: tag, draft: false, prerelease: false, assets: names.map((name) => ({ name, size: 1, browser_download_url: `https://x/${name}`, digest: 'sha256:abc' })) });
    const releases = [
      rel('v1.2.0', ['something.zip']),
      rel('b2', ['llama-b2-bin-win-cuda-12.4-x64.zip', 'cudart-llama-bin-win-cuda-12.4-x64.zip', 'llama-b2-bin-win-vulkan-x64.zip']),
      rel('b1', ['llama-b1-bin-win-cuda-12.4-x64.zip']),
    ];
    const picks = lib.pickLlamaAssets(releases, 'cuda', 'win32');
    assert.deepEqual(picks.map((p) => p.asset.name).sort(), ['cudart-llama-bin-win-cuda-12.4-x64.zip', 'llama-b2-bin-win-cuda-12.4-x64.zip']);
    const sd = lib.pickSdAssets([rel('master-1', ['sd-master-abc-bin-win-cuda12-x64.zip', 'sd-master-abc-bin-win-vulkan-x64.zip'])], 'cuda', 'win32');
    assert.equal(sd[0].asset.name, 'sd-master-abc-bin-win-cuda12-x64.zip');
  });
});

describe('모델 폴더 (무복사 스캔)', () => {
  it('ComfyUI 표준 폴더와 직접 지정 폴더를 분류', () => {
    const cat = lib.publicCatalog(ctx.catalog);
    assert.equal(cat.counts.llm, 2); // llm/draft/mtp-draft.gguf는 draft_mtp로 자동 재분류되어 llm 오염 방지
    assert.equal(cat.counts.draft_mtp, 1);
    assert.equal(cat.counts.checkpoints, 2);
    assert.equal(cat.counts.diffusion_models, 2); // diffusion_models + unet
    assert.equal(cat.counts.loras, 3);
    assert.equal(cat.counts.vae, 1);
    assert.equal(cat.counts.text_encoders, 2); // clip + text_encoders
    for (const m of cat.models) {
      assert.ok(!('absolutePath' in m), '절대 경로는 공개하지 않음');
      assert.ok(m.id && m.filename && m.displayName && m.relativePath && typeof m.sizeBytes === 'number' && typeof m.modifiedAt === 'number');
    }
  });

  it('경로 이탈 차단', () => {
    assert.equal(lib.isSafeRelativePath('../secret.gguf'), false);
    assert.equal(lib.isSafeRelativePath('a/../../b.gguf'), false);
    assert.equal(lib.isSafeRelativePath('C:\\Windows\\x.gguf'), false);
    assert.equal(lib.isSafeRelativePath('/etc/passwd'), false);
    assert.equal(lib.isSafeRelativePath('sub/ok.gguf'), true);
    assert.equal(lib.resolveModelRef(ctx.catalog, '../secret.gguf', ['llm']), null);
    assert.equal(lib.resolveModelRef(ctx.catalog, path.join(modelsRoot, 'secret.gguf'), ['llm']), null);
    assert.ok(lib.resolveModelRef(ctx.catalog, 'test-model-q4.gguf', ['llm']));
  });

  it('루트 밖으로 나가는 심볼릭 링크는 제외', (t) => {
    const outside = path.join(home, 'outside');
    mkdirSync(outside, { recursive: true });
    writeFileSync(path.join(outside, 'leak.gguf'), 'leak');
    const link = path.join(modelsRoot, 'llm', 'leak.gguf');
    try {
      symlinkSync(path.join(outside, 'leak.gguf'), link, 'file');
    } catch {
      t.skip('심볼릭 링크를 만들 수 없는 환경');
      return;
    }
    const cat = lib.scanModels(ctx.config);
    assert.ok(!cat.models.some((m) => m.filename === 'leak.gguf'));
    rmSync(link, { force: true });
  });

  it('POST /api/models/rescan', async () => {
    writeFileSync(path.join(modelsRoot, 'llm', 'late-added.gguf'), 'x');
    const auth = { Authorization: 'Bearer test-token-1234' };
    const r = await req(port, 'POST', '/api/models/rescan', { headers: auth });
    assert.equal(r.status, 200);
    assert.equal(r.json.counts.llm, 3);
    rmSync(path.join(modelsRoot, 'llm', 'late-added.gguf'));
    await req(port, 'POST', '/api/models/rescan', { headers: auth });
  });
});

describe('안전 가드와 플래그 필터', () => {
  it('(c) V 캐시 양자화 + Flash Attention off → on 강제', () => {
    const p = { ...lib.defaultLlmPreset(), cache_type_v: 'q8_0', flash_attn: 'off' };
    const g = lib.applyLlmSafetyGuards(p);
    assert.equal(g.preset.flash_attn, 'on');
    assert.ok(g.warnings.some((w) => w.includes('Flash Attention')));
    const ok = lib.applyLlmSafetyGuards({ ...p, cache_type_v: 'f16' });
    assert.equal(ok.preset.flash_attn, 'off');
  });

  it('(d) MTP + parallel>1 → parallel=1 강제와 VRAM 안내', () => {
    const p = { ...lib.defaultLlmPreset(), speculative_mode: 'draft-mtp', parallel: 4 };
    const g = lib.applyLlmSafetyGuards(p);
    assert.equal(g.preset.parallel, 1);
    assert.ok(g.warnings.some((w) => w.includes('병렬 슬롯')));
    assert.ok(g.warnings.some((w) => w.includes('VRAM')));
  });

  it('--help 기준으로 지원하지 않는 플래그를 제외', () => {
    const help = '  -m, --model FILE\n  --port PORT\n  --host HOST\n  -c, --ctx-size N\n  -ngl, --n-gpu-layers N\n  -fa, --flash-attn [on|off|auto]\n  --jinja\n';
    const probe = { flags: lib.parseHelpFlags(help), text: help, ok: true };
    const built = lib.buildLlamaArgs({
      modelPath: 'x.gguf',
      host: '127.0.0.1',
      port: 1234,
      preset: { ...lib.defaultLlmPreset(), n_gpu_layers: 20, cpu_moe: true, swa_full: true, extra_args: '--bogus-flag 1 --jinja' },
      probe,
    });
    assert.ok(!built.args.includes('--cpu-moe'));
    assert.ok(!built.args.includes('--swa-full'));
    assert.ok(!built.args.includes('--bogus-flag'));
    assert.ok(built.args.includes('-ngl') || built.args.includes('--n-gpu-layers'));
    assert.ok(built.droppedFlags.includes('--cpu-moe'));
    assert.ok(built.warnings.some((w) => w.includes('지원하지 않아')));
  });

  it('추가 인자 토큰화는 셸을 거치지 않음', () => {
    assert.deepEqual(lib.tokenizeArgs('--a "b c" \'d e\' -f'), ['--a', 'b c', 'd e', '-f']);
    assert.deepEqual(lib.groupExtraArgs('--x 1 2 --y -1').map((g) => g.join(' ')), ['--x 1 2', '--y -1']);
  });

  it('GET/PUT /api/presets: 모델별 프리셋 저장·복원과 가드 경고', async () => {
    const auth = { Authorization: 'Bearer test-token-1234' };
    const model = ctx.catalog.models.find((m) => m.category === 'llm' && m.filename === 'test-model-q4.gguf');
    const put = await req(port, 'PUT', '/api/presets', {
      headers: auth,
      body: { llm: { [model.id]: { cache_type_v: 'q4_0', flash_attn: 'off', ctx_size: 4096 } } },
    });
    assert.equal(put.status, 200);
    assert.equal(put.json.llm[model.id].flash_attn, 'on');
    assert.ok(put.json.warnings[model.id].length > 0);
    const get = await req(port, 'GET', '/api/presets', { headers: auth });
    assert.equal(get.json.llm[model.id].ctx_size, 4096);
    assert.equal(get.json.recommended.llm.cache_type_k, 'q8_0');
    // 원래대로 되돌림
    await req(port, 'PUT', '/api/presets', { headers: auth, body: { llm: { [model.id]: null } } });
  });
});

describe('인증', () => {
  it('원격 요청은 토큰 없으면 401, 올바른 토큰이면 200', async () => {
    const remote = { 'X-Forwarded-For': '10.0.0.5' };
    const no = await req(port, 'GET', '/api/status', { headers: remote });
    assert.equal(no.status, 401);
    const bad = await req(port, 'GET', '/api/status', { headers: { ...remote, Authorization: 'Bearer wrong' } });
    assert.equal(bad.status, 401);
    const ok = await req(port, 'GET', '/api/status', { headers: { ...remote, Authorization: 'Bearer test-token-1234' } });
    assert.equal(ok.status, 200);
    assert.equal(ok.json.ok, true);
    assert.ok('gpu' in ok.json && 'cuda' in ok.json && 'engine' in ok.json);
  });

  it('로컬 요청은 토큰 없이 허용하고 /api/ping은 공개', async () => {
    assert.equal((await req(port, 'GET', '/api/status')).status, 200);
    const ping = await req(port, 'GET', '/api/ping', { headers: { 'X-Forwarded-For': '10.0.0.5' } });
    assert.equal(ping.status, 200);
  });

  it('정적 경로 이탈 차단', async () => {
    const r1 = await req(port, 'GET', '/bridge/..%2f..%2fpackage.json');
    assert.equal(r1.status, 404);
    const r2 = await req(port, 'GET', '/outputs/..%2f..%2fconfig.json');
    assert.equal(r2.status, 404);
  });
});

describe('실제 번들 런타임 (있을 때만 실행)', () => {
  const rtDir = path.join(repo, 'runtime');
  const has = existsSync(path.join(rtDir, 'manifest.json'));

  it('번들 CUDA DLL만으로 llama-server가 RTX GPU를 인식', { skip: !has || process.platform !== 'win32' }, async () => {
    const { execFileSync } = await import('node:child_process');
    const gpu = await lib.detectGpu();
    const rt = lib.probeRuntime(rtDir, gpu.backend);
    // 시스템 PATH에서 CUDA 경로를 제외해 "수동 설치 없음" 환경을 흉내 냄
    const cleanPath = String(process.env.PATH || '').split(path.delimiter).filter((p) => !/cuda/i.test(p)).join(path.delimiter);
    const env = lib.buildRuntimeEnv({ ...process.env, PATH: cleanPath, CUDA_PATH: '' }, { ...rt, cuda: lib.probeCuda(rtDir, { PATH: '', ProgramFiles: path.join(home, 'none') }) }, rt.llamaServerPath);
    assert.ok(rt.llamaServerPath && rt.sdServerPath, '실행 파일 경로 확인');
    const out = execFileSync(rt.llamaServerPath, ['--list-devices'], { env, encoding: 'utf8', timeout: 60000 });
    assert.match(out, /CUDA0/);
    if (process.env.RONA_EXPECT_GPU) assert.ok(out.includes(process.env.RONA_EXPECT_GPU));
  });

  it('실제 --help 기준으로 플래그가 선택됨 (--load-mode 사용)', { skip: !has }, async () => {
    const gpu = await lib.detectGpu();
    const rt = lib.probeRuntime(rtDir, gpu.backend);
    const { execFileSync } = await import('node:child_process');
    const env = lib.buildRuntimeEnv(process.env, rt, rt.llamaServerPath);
    const text = execFileSync(rt.llamaServerPath, ['--help'], { env, encoding: 'utf8', maxBuffer: 16 * 1024 * 1024 });
    const probe = { flags: lib.parseHelpFlags(text), text, ok: true };
    const built = lib.buildLlamaArgs({ modelPath: 'x.gguf', host: '127.0.0.1', port: 1, preset: { ...lib.defaultLlmPreset(), load_mode: 'no-mmap', cache_type_v: 'q8_0', flash_attn: 'off' }, probe });
    const i = built.args.findIndex((a) => a === '--load-mode' || a === '-lm');
    assert.ok(i >= 0 && built.args[i + 1] === 'none');
    assert.ok(!built.args.includes('--no-mmap'));
    const fa = built.args.findIndex((a) => a === '--flash-attn' || a === '-fa');
    assert.equal(built.args[fa + 1], 'on'); // V 캐시 양자화 가드
    assert.ok(built.args.includes('--fit'));
  });

  it('실제 sd-server.exe가 정규화된 --lora-model-dir의 루트·하위폴더 LoRA를 /sdapi/v1/loras로 인식', { skip: !has }, async () => {
    const { spawn } = await import('node:child_process');
    const net = await import('node:net');
    const gpu = await lib.detectGpu();
    const rt = lib.probeRuntime(rtDir, gpu.backend);
    const env = lib.buildRuntimeEnv(process.env, rt, rt.sdServerPath);
    const probeLoraRoot = path.join(home, 'real-sd-loras');
    mkdirSync(path.join(probeLoraRoot, 'anime', 'sub'), { recursive: true });
    writeFileSync(path.join(probeLoraRoot, 'root-style.safetensors'), Buffer.alloc(64));
    writeFileSync(path.join(probeLoraRoot, 'anime', 'sub', 'nested-style.safetensors'), Buffer.alloc(64));
    const freePort = await new Promise((resolve, reject) => {
      const s = net.createServer();
      s.once('error', reject);
      s.listen(0, '127.0.0.1', () => {
        const p = s.address().port;
        s.close(() => resolve(p));
      });
    });
    const normLoraDir = lib.normalizeFsPath(probeLoraRoot);
    assert.ok(!normLoraDir.includes('\\\\'), `중복 역슬래시 없음: ${normLoraDir}`);
    const child = spawn(
      rt.sdServerPath,
      ['--listen-ip', '127.0.0.1', '--listen-port', String(freePort), '--lora-model-dir', normLoraDir],
      { env, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] }
    );
    try {
      const lorasRes = await waitFor(async () => {
        try {
          const r = await req(freePort, 'GET', '/sdapi/v1/loras');
          return r.status === 200 ? r.json : null;
        } catch {
          return null;
        }
      }, 10000, 150);
      const paths = lorasRes.map((x) => x.path).sort();
      assert.deepEqual(paths, ['anime/sub/nested-style.safetensors', 'root-style.safetensors']);
    } finally {
      child.kill();
    }
  });
});

describe('VRAM 상호배타 수명주기', () => {
  const auth = { Authorization: 'Bearer test-token-1234' };

  it('(a) LLM 요청 시 자동 로드 → 응답 후 미사용 시간이 지나면 프로세스 종료', async () => {
    const model = ctx.catalog.models.find((m) => m.filename === 'test-model-q4.gguf');
    const r = await req(port, 'POST', '/v1/chat/completions', {
      headers: auth,
      body: { model: model.id, messages: [{ role: 'user', content: '안녕' }], stream: false },
    });
    assert.equal(r.status, 200);
    assert.ok(r.json.choices[0].message.content.includes('테스트'));
    const pid = readPid('llama-pid.txt');
    assert.ok(alive(pid), 'llama-server가 실행 중이어야 함');
    const st = (await req(port, 'GET', '/api/status', { headers: auth })).json;
    assert.equal(st.engine.llm.running, true);
    assert.ok(['LLM_READY', 'UNLOADING', 'IDLE'].includes(st.state));
    await waitFor(() => ctx.manager.state === 'IDLE', 8000);
    await waitFor(() => !alive(pid), 3000);
    const st2 = (await req(port, 'GET', '/api/status', { headers: auth })).json;
    assert.equal(st2.engine.llm.running, false);
    assert.equal(st2.state, 'IDLE');
  });

  it('SSE 스트리밍 응답과 샘플링 값 병합', async () => {
    const model = ctx.catalog.models.find((m) => m.filename === 'test-model-q4.gguf');
    const r = await req(port, 'POST', '/v1/chat/completions', {
      headers: auth,
      raw: true,
      body: { model: model.displayName, messages: [{ role: 'user', content: '스트림' }], stream: true, temperature: 0.11 },
    });
    assert.equal(r.status, 200);
    assert.ok(r.headers['content-type'].includes('text/event-stream'));
    assert.ok(r.text.includes('안녕') && r.text.includes('[DONE]'));
    const sent = JSON.parse(readFileSync(path.join(logDir, 'llama-last-body.json'), 'utf8'));
    assert.equal(sent.temperature, 0.11); // 요청값 우선
    assert.equal(sent.top_k, 40); // 프리셋 값 병합
    await ctx.manager.unloadAll();
  });

  it('repeat_last_n: -1 및 음수 센티넬 요청도 400 없이 정상 SSE 스트리밍 응답', async () => {
    const model = ctx.catalog.models.find((m) => m.filename === 'test-model-q4.gguf');
    const r = await req(port, 'POST', '/v1/chat/completions', {
      headers: auth,
      raw: true,
      body: {
        model: model.id,
        messages: [{ role: 'user', content: 'repeat_last_n 회귀 테스트' }],
        stream: true,
        repeat_last_n: -1,
        dry_penalty_last_n: -1,
        dry_allowed_length: -1,
        min_keep: -1,
        max_tokens: -1,
        dry_sequence_breakers: [],
      },
    });
    assert.equal(r.status, 200);
    assert.ok(r.headers['content-type'].includes('text/event-stream'));
    assert.ok(!r.text.includes('Value must be between'), `400 오류 본문이 스트림에 없어야 함: ${r.text}`);
    assert.ok(r.text.includes('안녕') && r.text.includes('[DONE]'));
    const sent = JSON.parse(readFileSync(path.join(logDir, 'llama-last-body.json'), 'utf8'));
    assert.equal('repeat_last_n' in sent, false);
    assert.equal('dry_penalty_last_n' in sent, false);
    assert.equal('dry_allowed_length' in sent, false);
    assert.equal('min_keep' in sent, false);
    assert.equal('max_tokens' in sent, false);
    assert.equal('dry_sequence_breakers' in sent, false);

    // 정상 범위 repeat_last_n 값은 유지되고 상한 클램프됨
    const ok = await req(port, 'POST', '/v1/chat/completions', {
      headers: auth,
      body: { model: model.id, messages: [{ role: 'user', content: 'ok' }], repeat_last_n: 128, dry_penalty_last_n: 64 },
    });
    assert.equal(ok.status, 200);
    const sentOk = JSON.parse(readFileSync(path.join(logDir, 'llama-last-body.json'), 'utf8'));
    assert.equal(sentOk.repeat_last_n, 128);
    assert.equal(sentOk.dry_penalty_last_n, 64);
    await ctx.manager.unloadAll();
  });

  it('스트리밍 요청에서 llama-server가 400(exceed_context_size) 반환 시 200 SSE가 아닌 실제 HTTP 400 + JSON 오류 전달', async () => {
    const model = ctx.catalog.models.find((m) => m.filename === 'test-model-q4.gguf');
    const r = await req(port, 'POST', '/v1/chat/completions', {
      headers: auth,
      body: {
        model: model.id,
        messages: [{ role: 'user', content: '__TRIGGER_EXCEED_CTX__' }],
        stream: true,
      },
    });
    assert.equal(r.status, 400, `200 SSE가 아닌 실제 400 상태 코드여야 함 (실제: ${r.status})`);
    assert.ok(
      String(r.headers['content-type'] || '').includes('application/json'),
      `Content-Type이 application/json이어야 함 (실제: ${r.headers['content-type']})`
    );
    assert.equal(r.json?.error?.type, 'exceed_context_size_error');
    assert.ok(String(r.json?.error?.message || '').includes('exceeds the available context size'));
    await ctx.manager.unloadAll();
  });

  it('경로 중복 역슬래시 정규화 및 sdArgs --tokenizer 전달', () => {
    if (process.platform === 'win32') {
      assert.equal(lib.normalizeFsPath('C:\\\\Users\\\\trace\\\\models\\\\'), 'C:\\Users\\trace\\models');
      assert.equal(lib.normalizeFsPath('"C:\\\\Users\\\\trace\\\\models\\\\"'), 'C:\\Users\\trace\\models');
      assert.equal(lib.normalizeFsPath('\\\\server\\share\\models\\'), '\\\\server\\share\\models');
    }
    const built = lib.buildSdArgs({
      host: '127.0.0.1',
      port: 1234,
      diffusionModelPath: 'C:\\\\models\\\\[MOSS] test.safetensors',
      llmEncoderPath: 'C:\\\\models\\\\MOSS-Image-Text-Encoder-Heretic.Q4_K_M.gguf',
      tokenizerPath: 'C:\\\\models\\\\qwen35-tokenizer.json',
      preset: lib.defaultSdPreset(),
      probe: { flags: new Set(['--listen-ip', '--listen-port', '--diffusion-model', '--llm', '--tokenizer']), text: '', ok: true },
    });
    const tokIdx = built.args.indexOf('--tokenizer');
    assert.ok(tokIdx >= 0, '--tokenizer 플래그 포함');
    if (process.platform === 'win32') {
      assert.equal(built.args[tokIdx + 1], 'C:\\models\\qwen35-tokenizer.json');
      assert.equal(built.args[built.args.indexOf('--llm') + 1], 'C:\\models\\MOSS-Image-Text-Encoder-Heretic.Q4_K_M.gguf');
    }
  });

  it('MTP 경고는 LLM이 꺼져 있거나 MTP 비활성일 때 /api/status에 노출되지 않음', async () => {
    const model = ctx.catalog.models.find((m) => m.filename === 'test-model-q4.gguf');
    await req(port, 'PUT', '/api/presets', {
      headers: auth,
      body: { llm: { [model.id]: { speculative_mode: 'draft-mtp' } } },
    });
    await req(port, 'POST', '/v1/chat/completions', { headers: auth, body: { model: model.id, messages: [{ role: 'user', content: 'mtp' }] } });
    const stOn = (await req(port, 'GET', '/api/status', { headers: auth })).json;
    assert.ok(stOn.engine.llm.warnings.some((w) => w.includes('MTP 투기적 디코딩')));
    await req(port, 'PUT', '/api/presets', {
      headers: auth,
      body: { llm: { [model.id]: { speculative_mode: 'none' } } },
    });
    const stOff = (await req(port, 'GET', '/api/status', { headers: auth })).json;
    assert.equal(stOff.engine.llm.warnings.some((w) => w.includes('MTP 투기적 디코딩')), false);
    await ctx.manager.unloadAll();
    const stIdle = (await req(port, 'GET', '/api/status', { headers: auth })).json;
    assert.deepEqual(stIdle.engine.llm.warnings, []);
    await req(port, 'PUT', '/api/presets', { headers: auth, body: { llm: { [model.id]: null } } });
  });

  it('모델이 바뀌면 기존 프로세스를 종료하고 재기동', async () => {
    const a = ctx.catalog.models.find((m) => m.filename === 'test-model-q4.gguf');
    const b = ctx.catalog.models.find((m) => m.filename === 'other-model.gguf');
    await req(port, 'POST', '/v1/chat/completions', { headers: auth, body: { model: a.id, messages: [{ role: 'user', content: 'a' }] } });
    const pidA = readPid('llama-pid.txt');
    await req(port, 'POST', '/v1/chat/completions', { headers: auth, body: { model: b.id, messages: [{ role: 'user', content: 'b' }] } });
    const pidB = readPid('llama-pid.txt');
    assert.notEqual(pidA, pidB);
    assert.ok(!alive(pidA), '이전 모델 프로세스 종료');
    const args = JSON.parse(readFileSync(path.join(logDir, 'llama-args.json'), 'utf8'));
    assert.ok(args.some((x) => x.endsWith('other-model.gguf')));
    await ctx.manager.unloadAll();
  });

  it('(b) LLM 활성 중 이미지 생성 → LLM 종료 확인 → SD 로드 → 생성 → 완료 즉시 SD 종료', async () => {
    const model = ctx.catalog.models.find((m) => m.filename === 'test-model-q4.gguf');
    const ckpt = ctx.catalog.models.find((m) => m.filename === 'sdxl-base.safetensors');
    const lora = ctx.catalog.models.find((m) => m.filename === 'style-a.safetensors');
    const vae = ctx.catalog.models.find((m) => m.category === 'vae');
    // 유휴 종료 전에 이미지 요청이 들어오도록 시간을 넉넉히 둠
    ctx.applyConfig({ llm_idle_timeout_sec: 300 });
    await req(port, 'POST', '/v1/chat/completions', { headers: auth, body: { model: model.id, messages: [{ role: 'user', content: '준비' }] } });
    const llmPid = readPid('llama-pid.txt');
    assert.ok(alive(llmPid));
    assert.equal(ctx.manager.state, 'LLM_READY');

    process.env.MOCK_SD_STEP_MS = '120';
    const gen = await req(port, 'POST', '/api/sd/generate', {
      headers: auth,
      body: {
        prompt: '1girl, test',
        negative_prompt: 'bad',
        width: 512,
        height: 768,
        steps: 4,
        model: ckpt.id,
        vae: vae.id,
        loras: [{ id: lora.id, weight: 0.8 }],
        sd: { vae_tiling: true, offload_to_cpu: true, flash_attn: true },
      },
    });
    assert.equal(gen.status, 202);
    const id = gen.json.id;

    const stagesSeen = new Set();
    let llmGoneBeforeSd = null;
    let job;
    await waitFor(async () => {
      job = (await req(port, 'GET', `/api/sd/jobs/${id}`, { headers: auth })).json;
      stagesSeen.add(job.stageLabel);
      if (job.stage === 'loading_sd' && llmGoneBeforeSd === null) llmGoneBeforeSd = !alive(llmPid);
      return job.status === 'done' || job.status === 'error';
    }, 15000, 20);
    assert.equal(job.status, 'done', job.error || '');
    assert.equal(llmGoneBeforeSd, true, 'SD 로드 전에 LLM이 종료되어야 함');
    for (const label of ['LLM 종료 중', '이미지 모델 로드 중', '생성 중', '메모리 정리 중']) {
      assert.ok(stagesSeen.has(label) || label === '메모리 정리 중', `단계 ${label} 확인`);
    }
    assert.ok(job.outputFile && existsSync(path.join(home, 'outputs', job.outputFile)));

    const img = await req(port, 'GET', `/api/sd/jobs/${id}/image`, { headers: auth, raw: true });
    assert.equal(img.status, 200);
    assert.equal(img.headers['content-type'], 'image/png');
    assert.equal(img.buf.subarray(1, 4).toString(), 'PNG');

    const sdPid = readPid('sd-pid.txt');
    await waitFor(() => !alive(sdPid), 3000);
    await waitFor(() => ctx.manager.state === 'IDLE', 3000);
    const sdArgs = JSON.parse(readFileSync(path.join(logDir, 'sd-args.json'), 'utf8'));
    assert.ok(sdArgs.includes('--vae-tiling'));
    assert.ok(sdArgs.includes('--offload-to-cpu'));
    const loraDirIdx = sdArgs.indexOf('--lora-model-dir');
    assert.ok(loraDirIdx >= 0);
    assert.ok(!sdArgs[loraDirIdx + 1].includes('\\\\'), `중복 역슬래시 없음: ${sdArgs[loraDirIdx + 1]}`);
    assert.ok(sdArgs.some((x) => x.endsWith('sdxl-base.safetensors')));
    const body = JSON.parse(readFileSync(path.join(logDir, 'sd-last-body.json'), 'utf8'));
    assert.deepEqual(body.lora, [{ path: 'style-a.safetensors', multiplier: 0.8, is_high_noise: false }]);
    assert.ok(!body.prompt.includes('<lora:'), 'sd-server 프롬프트에는 <lora:...> 태그를 주입하지 않음');
    assert.deepEqual(
      job.loras.map((x) => ({ path: x.path, weight: x.weight })),
      [{ path: 'style-a.safetensors', weight: 0.8 }]
    );
    const st = (await req(port, 'GET', '/api/status', { headers: auth })).json;
    assert.equal(st.engine.sd.running, false);
    assert.equal(st.engine.llm.running, false);

    const outs = await req(port, 'GET', '/api/outputs', { headers: auth });
    assert.ok(outs.json.items.some((i) => i.file === job.outputFile));
    const file = await req(port, 'GET', `/outputs/${encodeURIComponent(job.outputFile)}?token=test-token-1234`, { raw: true, headers: { 'X-Forwarded-For': '10.0.0.7' } });
    assert.equal(file.status, 200);
    delete process.env.MOCK_SD_STEP_MS;
    ctx.applyConfig({ llm_idle_timeout_sec: 1.8 });
  });

  it('취소: POST /api/sd/jobs/{id}/cancel 이 SD 프로세스를 종료하고 IDLE로 복귀', async () => {
    const ckpt = ctx.catalog.models.find((m) => m.filename === 'sdxl-base.safetensors');
    process.env.MOCK_SD_STEP_MS = '600';
    const gen = await req(port, 'POST', '/api/sd/generate', { headers: auth, body: { prompt: 'slow', steps: 20, model: ckpt.id } });
    const id = gen.json.id;
    await waitFor(async () => (await req(port, 'GET', `/api/sd/jobs/${id}`, { headers: auth })).json.stage === 'generating', 10000, 30);
    const sdPid = readPid('sd-pid.txt');
    assert.ok(alive(sdPid));
    const c = await req(port, 'POST', `/api/sd/jobs/${id}/cancel`, { headers: auth });
    assert.equal(c.status, 200);
    const job = await waitFor(async () => {
      const j = (await req(port, 'GET', `/api/sd/jobs/${id}`, { headers: auth })).json;
      return j.status === 'cancelled' ? j : null;
    }, 8000);
    assert.equal(job.status, 'cancelled');
    await waitFor(() => !alive(sdPid), 3000);
    await waitFor(() => ctx.manager.state === 'IDLE', 3000);
    delete process.env.MOCK_SD_STEP_MS;
  });

  it('POST /api/engine/unload 수동 언로드', async () => {
    const model = ctx.catalog.models.find((m) => m.filename === 'test-model-q4.gguf');
    ctx.applyConfig({ llm_idle_timeout_sec: 300 });
    await req(port, 'POST', '/v1/chat/completions', { headers: auth, body: { model: model.id, messages: [{ role: 'user', content: 'x' }] } });
    const pid = readPid('llama-pid.txt');
    assert.ok(alive(pid));
    const r = await req(port, 'POST', '/api/engine/unload', { headers: auth });
    assert.equal(r.status, 200);
    assert.ok(!alive(pid));
    assert.equal(ctx.manager.state, 'IDLE');
    ctx.applyConfig({ llm_idle_timeout_sec: 1.8 });
  });

  it('존재하지 않는 모델 요청은 404, 이미지 모델 누락은 400', async () => {
    const r = await req(port, 'POST', '/v1/chat/completions', { headers: auth, body: { model: 'nope.gguf', messages: [] } });
    assert.equal(r.status, 404);
    const g = await req(port, 'POST', '/api/sd/generate', { headers: auth, body: { prompt: 'x' } });
    assert.equal(g.status, 400);
  });

  it('다중 LoRA(하위 폴더·음수·소수점 가중치) ON + OFF 혼합 시 ON만 순서대로 적용되고 중복 <lora:...> 정리됨', async () => {
    const ckpt = ctx.catalog.models.find((m) => m.filename === 'sdxl-base.safetensors');
    const loraRoot = ctx.catalog.models.find((m) => m.filename === 'style-a.safetensors');
    const loraOff = ctx.catalog.models.find((m) => m.filename === 'off-c.safetensors');
    const gen = await req(port, 'POST', '/api/sd/generate', {
      headers: auth,
      body: {
        prompt: '1girl, <lora:style-a:0.5>, masterpiece',
        steps: 2,
        model: ckpt.id,
        loras: [
          { id: 'ui-random-1', path: './sub\\nested//detail-b.safetensors', name: 'detail-b', weight: -0.35, enabled: true },
          { id: loraOff.id, path: loraOff.id, name: 'off-c', weight: 1.0, enabled: false },
          { id: loraRoot.id, path: loraRoot.id, name: 'style-a', weight: 0.75, enabled: true },
        ],
      },
    });
    assert.equal(gen.status, 202);
    const job = await waitFor(async () => {
      const j = (await req(port, 'GET', `/api/sd/jobs/${gen.json.id}`, { headers: auth })).json;
      return j.status === 'done' || j.status === 'error' ? j : null;
    }, 25000, 30);
    assert.equal(job.status, 'done', job.error || '');
    await ctx.manager.unloadAll();
    assert.deepEqual(job.warnings, []);
    const sdArgs = JSON.parse(readFileSync(path.join(logDir, 'sd-args.json'), 'utf8'));
    const loraDirIdx = sdArgs.indexOf('--lora-model-dir');
    assert.ok(loraDirIdx >= 0);
    assert.equal(sdArgs[loraDirIdx + 1], lib.normalizeFsPath(path.join(modelsRoot, 'comfy', 'loras')));
    const body = JSON.parse(readFileSync(path.join(logDir, 'sd-last-body.json'), 'utf8'));
    assert.deepEqual(body.lora, [
      { path: 'sub/nested/detail-b.safetensors', multiplier: -0.35, is_high_noise: false },
      { path: 'style-a.safetensors', multiplier: 0.75, is_high_noise: false },
    ]);
    assert.equal(body.prompt, '1girl, masterpiece');
    assert.deepEqual(
      job.loras.map((x) => ({ path: x.path, weight: x.weight })),
      [
        { path: 'sub/nested/detail-b.safetensors', weight: -0.35 },
        { path: 'style-a.safetensors', weight: 0.75 },
      ]
    );
  });

  it('활성 LoRA를 찾지 못하면 조용히 무시하지 않고 경고 로그와 Job warnings에 기록(OFF LoRA는 무시)', async () => {
    const ckpt = ctx.catalog.models.find((m) => m.filename === 'sdxl-base.safetensors');
    const loraRoot = ctx.catalog.models.find((m) => m.filename === 'style-a.safetensors');
    const beforeLogCount = serverLogs.length;
    const gen = await req(port, 'POST', '/api/sd/generate', {
      headers: auth,
      body: {
        prompt: '1girl, warning test',
        steps: 2,
        model: ckpt.id,
        loras: [
          { id: 'loras:nonexistent', path: 'missing/ghost.safetensors', name: 'ghost-lora', weight: 0.9, enabled: true },
          { id: 'loras:off-missing', path: 'missing/off.safetensors', name: 'off-ghost', weight: 1.0, enabled: false },
          { id: loraRoot.id, path: loraRoot.id, name: 'style-a', weight: 0.6, enabled: true },
        ],
      },
    });
    assert.equal(gen.status, 202);
    assert.ok(gen.json.job.warnings.some((w) => w.includes('ghost-lora')));
    assert.equal(gen.json.job.warnings.some((w) => w.includes('off-ghost')), false);
    const job = await waitFor(async () => {
      const j = (await req(port, 'GET', `/api/sd/jobs/${gen.json.id}`, { headers: auth })).json;
      return j.status === 'done' || j.status === 'error' ? j : null;
    }, 25000, 30);
    assert.equal(job.status, 'done', job.error || '');
    await ctx.manager.unloadAll();
    assert.ok(job.warnings.some((w) => w.includes('ghost-lora')));
    const newLogs = serverLogs.slice(beforeLogCount);
    assert.ok(newLogs.some((l) => l.includes('ghost-lora') && l.includes('경고')));
    const body = JSON.parse(readFileSync(path.join(logDir, 'sd-last-body.json'), 'utf8'));
    assert.deepEqual(body.lora, [{ path: 'style-a.safetensors', multiplier: 0.6, is_high_noise: false }]);
  });

  it('서로 다른 LoRA 폴더 2개(하위 폴더 포함)의 활성 LoRA를 외부 심볼릭 링크 없이 동시 적용', async () => {
    const extraDirA = path.join(modelsRoot, 'extra-adapters-a');
    const extraDirB = path.join(modelsRoot, 'extra-adapters-b', 'nested');
    mkdirSync(extraDirA, { recursive: true });
    mkdirSync(extraDirB, { recursive: true });
    writeFileSync(path.join(extraDirA, 'multi-1.safetensors'), Buffer.alloc(32, 2));
    writeFileSync(path.join(extraDirB, 'multi-2.safetensors'), Buffer.alloc(32, 3));
    ctx.applyConfig({ lora_dirs: [extraDirA, path.join(modelsRoot, 'extra-adapters-b')] });
    const ckpt = ctx.catalog.models.find((m) => m.filename === 'sdxl-base.safetensors');
    const m1 = ctx.catalog.models.find((m) => m.filename === 'multi-1.safetensors');
    const m2 = ctx.catalog.models.find((m) => m.filename === 'multi-2.safetensors');
    assert.ok(m1 && m2);
    const gen = await req(port, 'POST', '/api/sd/generate', {
      headers: auth,
      body: {
        prompt: '1girl, multi dir lora',
        steps: 2,
        model: ckpt.id,
        loras: [
          { id: m1.id, weight: 0.5, enabled: true },
          { id: m2.id, weight: -0.25, enabled: true },
        ],
      },
    });
    assert.equal(gen.status, 202);
    const job = await waitFor(async () => {
      const j = (await req(port, 'GET', `/api/sd/jobs/${gen.json.id}`, { headers: auth })).json;
      return j.status === 'done' || j.status === 'error' ? j : null;
    }, 25000, 30);
    assert.equal(job.status, 'done', job.error || '');
    await ctx.manager.unloadAll();
    assert.deepEqual(job.warnings, []);
    const body = JSON.parse(readFileSync(path.join(logDir, 'sd-last-body.json'), 'utf8'));
    assert.deepEqual(body.lora, [
      { path: 'multi-1.safetensors', multiplier: 0.5, is_high_noise: false },
      { path: 'multi-2.safetensors', multiplier: -0.25, is_high_noise: false },
    ]);

    // 서로 다른 표준 loras/ 루트 2개는 반복 --model-dir 무복사 경로로 동시 적용
    const root2Loras = path.join(modelsRoot, 'comfy2', 'loras', 'char');
    mkdirSync(root2Loras, { recursive: true });
    writeFileSync(path.join(root2Loras, 'second-root.safetensors'), Buffer.alloc(32, 4));
    ctx.applyConfig({ lora_dirs: [path.join(modelsRoot, 'comfy2', 'loras')] });
    const l1 = ctx.catalog.models.find((m) => m.filename === 'style-a.safetensors');
    const l2 = ctx.catalog.models.find((m) => m.filename === 'second-root.safetensors');
    assert.ok(l1 && l2);
    const gen2 = await req(port, 'POST', '/api/sd/generate', {
      headers: auth,
      body: {
        prompt: '1girl, two standard roots',
        steps: 2,
        model: ckpt.id,
        loras: [
          { id: l1.id, weight: 0.85, enabled: true },
          { id: l2.id, weight: -0.4, enabled: true },
        ],
      },
    });
    assert.equal(gen2.status, 202);
    const job2 = await waitFor(async () => {
      const j = (await req(port, 'GET', `/api/sd/jobs/${gen2.json.id}`, { headers: auth })).json;
      return j.status === 'done' || j.status === 'error' ? j : null;
    }, 10000, 30);
    assert.equal(job2.status, 'done', job2.error || '');
    assert.deepEqual(job2.warnings, []);
    const sdArgs2 = JSON.parse(readFileSync(path.join(logDir, 'sd-args.json'), 'utf8'));
    assert.equal(sdArgs2.filter((a) => a === '--model-dir').length, 2);
    assert.equal(sdArgs2.includes('--lora-model-dir'), false);
    const body2 = JSON.parse(readFileSync(path.join(logDir, 'sd-last-body.json'), 'utf8'));
    assert.equal(body2.lora.length, 2);
    assert.equal(body2.lora[0].path, 'style-a.safetensors');
    assert.equal(body2.lora[0].multiplier, 0.85);
    assert.ok(body2.lora[1].path.endsWith('/char/second-root.safetensors'));
    assert.equal(body2.lora[1].multiplier, -0.4);
    ctx.applyConfig({ lora_dirs: [] });
  });

  it('sdArgs 안드로이드 플래그 동기화(--lora-apply-mode, --flash-attn, --vae-tile-overlap 등) 및 레거시 폴백', () => {
    const modernProbe = {
      flags: new Set([
        '--listen-ip',
        '--listen-port',
        '--model',
        '--flash-attn',
        '--vae-tiling',
        '--vae-tile-size',
        '--vae-tile-overlap',
        '--lora-apply-mode',
        '--prediction',
        '--vae-format',
        '--rng',
        '--tensor-type-rules',
        '--conditioning-cache-size',
        '--batched-cfg',
      ]),
      text: '',
      ok: true,
    };
    const modern = lib.buildSdArgs({
      host: '127.0.0.1',
      port: 1234,
      checkpointPath: 'x.safetensors',
      preset: {
        ...lib.defaultSdPreset(),
        attn_type: '',
        flash_attn: true,
        vae_tiling: true,
        vae_tile_size: 512,
        prediction: 'sd3_flow',
        vae_format: 'flux',
        rng: 'cuda',
        tensor_type_rules: '^model\\.=q4_K',
      },
      probe: modernProbe,
    });
    assert.equal(modern.args[modern.args.indexOf('--lora-apply-mode') + 1], 'auto');
    assert.equal(modern.args[modern.args.indexOf('--flash-attn') + 1], 'off,diffusion=on,vae=on');
    assert.equal(modern.args[modern.args.indexOf('--vae-tile-overlap') + 1], '0.125');
    assert.equal(modern.args[modern.args.indexOf('--conditioning-cache-size') + 1], '8');
    assert.equal(modern.args[modern.args.indexOf('--batched-cfg') + 1], 'off');
    assert.equal(modern.args[modern.args.indexOf('--prediction') + 1], 'flow');
    assert.equal(modern.args[modern.args.indexOf('--vae-format') + 1], 'flux');
    assert.equal(modern.args[modern.args.indexOf('--rng') + 1], 'cuda');
    assert.equal(modern.args[modern.args.indexOf('--tensor-type-rules') + 1], '^model\\.=q4_K');
    assert.deepEqual(modern.warnings, []);

    const legacy = lib.buildSdArgs({
      host: '127.0.0.1',
      port: 1234,
      checkpointPath: 'x.safetensors',
      preset: { ...lib.defaultSdPreset(), attn_type: '', flash_attn: true },
      probe: { flags: new Set(['--listen-ip', '--listen-port', '--model', '--diffusion-fa']), text: '', ok: true },
    });
    assert.ok(legacy.args.includes('--diffusion-fa'));
    assert.ok(!legacy.args.includes('--flash-attn'));
    assert.deepEqual(legacy.warnings, []);
  });

  it('txt2img에 flow_shift·guidance·distilled_guidance 전달 및 10줄 초과 LoRA·샘플링 진행·파라미터 로그 출력', async () => {
    const ckpt = ctx.catalog.models.find((m) => m.filename === 'sdxl-base.safetensors');
    const loraRoot = ctx.catalog.models.find((m) => m.filename === 'style-a.safetensors');
    process.env.MOCK_SD_VERBOSE_LORA = '1';
    const beforeLogCount = serverLogs.length;
    try {
      const gen = await req(port, 'POST', '/api/sd/generate', {
        headers: auth,
        body: {
          prompt: '1girl, crisp detail',
          steps: 3,
          cfg_scale: 4.5,
          sampler: 'euler',
          scheduler: 'sgm_uniform',
          clip_skip: 2,
          flow_shift: 3.0,
          guidance: 3.5,
          distilled_guidance: 3.5,
          model: ckpt.id,
          loras: [{ id: loraRoot.id, weight: 0.9, enabled: true }],
        },
      });
      assert.equal(gen.status, 202);
      const job = await waitFor(async () => {
        const j = (await req(port, 'GET', `/api/sd/jobs/${gen.json.id}`, { headers: auth })).json;
        return j.status === 'done' || j.status === 'error' ? j : null;
      }, 10000, 30);
      assert.equal(job.status, 'done', job.error || '');
      const body = JSON.parse(readFileSync(path.join(logDir, 'sd-last-body.json'), 'utf8'));
      assert.equal(body.flow_shift, 3.0);
      assert.equal(body.guidance, 3.5);
      assert.equal(body.distilled_guidance, 3.5);

      const newLogs = serverLogs.slice(beforeLogCount);
      assert.ok(
        newLogs.some(
          (l) =>
            l.includes('SD 생성 파라미터:') &&
            l.includes('steps=3') &&
            l.includes('cfg_scale=4.5') &&
            l.includes('sampler=euler') &&
            l.includes('scheduler=sgm_uniform') &&
            l.includes('flow_shift=3') &&
            l.includes('guidance=3.5') &&
            l.includes('lora_apply_mode=auto')
        ),
        '생성 파라미터 요약 한 줄 로그 확인'
      );
      const loraLines = newLogs.filter((l) => l.includes('lora tensor group'));
      assert.equal(loraLines.length, 12, '10줄 제한 없이 모든 LoRA 로그가 출력되어야 함');
      assert.ok(newLogs.some((l) => l.includes('sampling completed')), '샘플링 완료 시간 로그 통과 확인');
    } finally {
      delete process.env.MOCK_SD_VERBOSE_LORA;
    }
  });
});

describe('인앱 자동 업데이트', () => {
  it('버전 비교와 SHA256 체크섬 파싱', () => {
    assert.ok(lib.compareVersions('1.0.4', '1.0.3') > 0);
    assert.ok(lib.compareVersions('v2.0.0', 'v1.9.9') > 0);
    assert.equal(lib.compareVersions('v1.0.3', '1.0.3'), 0);
    assert.ok(lib.compareVersions('1.0.3', '1.0.4') < 0);
    const sampleHash = 'a'.repeat(64);
    assert.equal(
      lib.parseSha256Text(`${sampleHash}  RONA-PC-Server-Setup-1.0.4.exe\n`, 'RONA-PC-Server-Setup-1.0.4.exe'),
      sampleHash
    );
  });

  it('최신 릴리스 확인, 다운로드, SHA256 검증 통과/실패 및 설치 실행 트리거', async () => {
    const { createHash } = await import('node:crypto');
    const payloadBuf = Buffer.from('mock-setup-exe-binary-payload-v1.0.9');
    const validHash = createHash('sha256').update(payloadBuf).digest('hex');
    const badHash = '0'.repeat(64);
    let mode = 'valid';
    let mockPort = 0;

    const mockGh = http.createServer((rq, rs) => {
      if (rq.url === '/repos/Yun9409/rona-pc-server/releases/latest') {
        if (mode === 'ratelimit') {
          rs.writeHead(403, { 'Content-Type': 'application/json', 'X-RateLimit-Remaining': '0' });
          rs.end(JSON.stringify({ message: 'API rate limit exceeded' }));
          return;
        }
        const sha = mode === 'badhash' ? badHash : validHash;
        rs.writeHead(200, { 'Content-Type': 'application/json' });
        rs.end(
          JSON.stringify({
            tag_name: 'v1.0.9',
            html_url: 'https://github.com/Yun9409/rona-pc-server/releases/tag/v1.0.9',
            published_at: '2026-12-18T00:00:00Z',
            body: '- LoRA 호환성 개선\n- Windows Setup.exe 추가',
            assets: [
              {
                name: 'RONA-PC-Server-Setup-1.0.9.exe',
                size: payloadBuf.length,
                browser_download_url: `http://127.0.0.1:${mockPort}/download/RONA-PC-Server-Setup-1.0.9.exe`,
              },
              {
                name: 'RONA-PC-Server-Setup-1.0.9.exe.sha256',
                size: 100,
                browser_download_url: `http://127.0.0.1:${mockPort}/download/RONA-PC-Server-Setup-1.0.9.exe.sha256`,
              },
            ],
          })
        );
        return;
      }
      if (rq.url === '/download/RONA-PC-Server-Setup-1.0.9.exe.sha256') {
        const sha = mode === 'badhash' ? badHash : validHash;
        rs.writeHead(200, { 'Content-Type': 'text/plain' });
        rs.end(`${sha}  RONA-PC-Server-Setup-1.0.9.exe\n`);
        return;
      }
      if (rq.url === '/download/RONA-PC-Server-Setup-1.0.9.exe') {
        rs.writeHead(200, { 'Content-Type': 'application/octet-stream', 'Content-Length': payloadBuf.length });
        rs.end(payloadBuf);
        return;
      }
      rs.writeHead(404);
      rs.end();
    });
    await new Promise((r) => mockGh.listen(0, '127.0.0.1', r));
    mockPort = mockGh.address().port;

    try {
      const launched = [];
      let unloaded = false;
      let shutDown = false;
      const tempUpdateDir = path.join(home, 'update-tmp');
      const updater = new lib.ServerUpdater({
        currentVersion: '1.0.3',
        apiBaseUrl: `http://127.0.0.1:${mockPort}`,
        allowLoopback: true,
        tempDir: tempUpdateDir,
        appDir: home,
        platform: 'win32',
        launchInstaller: (file, args) => launched.push({ file, args }),
      });

      // 1) GitHub API 호출 제한 시 서버 장애 없이 오류 메시지 반환
      mode = 'ratelimit';
      const rl = await updater.check();
      assert.equal(rl.status, 'error');
      assert.ok(rl.error.includes('제한'));

      // 2) 체크섬 불일치 시 즉시 중단 및 임시 파일 정리
      mode = 'badhash';
      const badCheck = await updater.check();
      assert.equal(badCheck.status, 'available');
      updater.startDownload();
      const badEnd = await waitFor(() => {
        const s = updater.getStatus();
        return s.status === 'error' || s.status === 'ready' ? s : null;
      }, 5000, 30);
      assert.equal(badEnd.status, 'error');
      assert.ok(badEnd.error.includes('SHA256'));
      assert.equal(existsSync(path.join(tempUpdateDir, 'RONA-PC-Server-Setup-1.0.9.exe')), false);

      // 3) 정상 다운로드 + SHA256 검증 통과 + 설치 적용 트리거
      mode = 'valid';
      const okCheck = await updater.check();
      assert.equal(okCheck.status, 'available');
      assert.equal(okCheck.latestVersion, '1.0.9');
      assert.equal(okCheck.expectedSha256, validHash);
      updater.startDownload();
      const ready = await waitFor(() => {
        const s = updater.getStatus();
        return s.status === 'ready' || s.status === 'error' ? s : null;
      }, 5000, 30);
      assert.equal(ready.status, 'ready', ready.error || '');
      assert.equal(ready.downloadedReady, true);
      assert.equal(ready.actualSha256, validHash);

      await updater.apply({
        unloadAll: async () => {
          unloaded = true;
        },
        shutdownServer: async () => {
          shutDown = true;
        },
      });
      await waitFor(() => launched.length === 1 && unloaded && shutDown, 5000, 30);
      assert.ok(launched[0].args.includes('/VERYSILENT'));
      assert.ok(launched[0].args.includes(`/DIR=${home}`));
      assert.ok(launched[0].args.includes('/LAUNCHSERVER'));
    } finally {
      await new Promise((r) => mockGh.close(r));
    }
  });
});

describe('원격 PC 엔진 설정 API (/api/engine/settings)', () => {
  const auth = { Authorization: 'Bearer test-token-1234' };

  it('CORS OPTIONS에 PATCH 허용 및 잘못된 SD/LLM 값 전송 시 400 한국어 오류 반환', async () => {
    const preflight = await req(port, 'OPTIONS', '/api/engine/settings');
    assert.equal(preflight.status, 204);
    assert.ok(String(preflight.headers['access-control-allow-methods'] || '').includes('PATCH'));

    const badLora = await req(port, 'PATCH', '/api/engine/settings', {
      headers: auth,
      body: { sd: { lora_apply_mode: 'invalid_mode' } },
    });
    assert.equal(badLora.status, 400);
    assert.ok(badLora.json.error.message.includes('LoRA 적용 방식'));

    const badOverlap = await req(port, 'PATCH', '/api/engine/settings', {
      headers: auth,
      body: { sd: { vae_tile_overlap: 1.5 } },
    });
    assert.equal(badOverlap.status, 400);
    assert.ok(badOverlap.json.error.message.includes('겹침 비율'));

    const badFa = await req(port, 'PATCH', '/api/engine/settings', {
      headers: auth,
      body: { sd: { flash_attn_mode: 'bogus_module=nope' } },
    });
    assert.equal(badFa.status, 400);
    assert.ok(badFa.json.error.message.includes('Flash Attention'));

    const badCtx = await req(port, 'PATCH', '/api/engine/settings', {
      headers: auth,
      body: { llm: { ctx_size: 32 } },
    });
    assert.equal(badCtx.status, 400);
    assert.ok(badCtx.json.error.message.includes('컨텍스트 길이'));

    const badIdle = await req(port, 'PATCH', '/api/engine/settings', {
      headers: auth,
      body: { llm: { llm_idle_timeout_sec: -5 } },
    });
    assert.equal(badIdle.status, 400);
    assert.ok(badIdle.json.error.message.includes('언로드 시간'));
  });

  it('SD·LLM 설정 PATCH → config.json 즉시 영속화(기존 키 보존) 및 다음 기동 인자 반영', async () => {
    const ckpt = ctx.catalog.models.find((m) => m.filename === 'sdxl-base.safetensors');
    const llmModel = ctx.catalog.models.find((m) => m.filename === 'test-model-q4.gguf');
    const cfgFile = lib.configFilePath();

    // 기존 사용자 config.json 커스텀 키가 조회(loadConfig) 및 저장 시 보존되는지 확인
    const beforeCfg = JSON.parse(readFileSync(cfgFile, 'utf8'));
    writeFileSync(cfgFile, JSON.stringify({ ...beforeCfg, custom_user_note: 'keep-me' }, null, 2), 'utf8');
    lib.loadConfig();
    assert.equal(JSON.parse(readFileSync(cfgFile, 'utf8')).custom_user_note, 'keep-me');

    const getRes = await req(port, 'GET', '/api/engine/settings', { headers: auth });
    assert.equal(getRes.status, 200);
    assert.equal(getRes.json.ok, true);
    assert.equal(typeof getRes.json.sd.vae_tiling, 'boolean');
    assert.equal(typeof getRes.json.llm.ctx_size, 'number');

    const patchRes = await req(port, 'PATCH', '/api/engine/settings', {
      headers: auth,
      body: {
        sd: {
          vae_tiling: true,
          vae_tile_overlap: 0.125,
          vae_on_cpu: true,
          clip_on_cpu: true,
          offload_to_cpu: true,
          lora_apply_mode: 'forward',
          flash_attn: true,
          flash_attn_mode: 'off,diffusion=on,vae=on',
          conditioning_cache_size: 4,
          batched_cfg: 'on',
        },
        llm: {
          ctx_size: 16384,
          n_gpu_layers: 24,
          threads: 6,
          threads_batch: 10,
          batch_size: 1024,
          ubatch_size: 256,
          flash_attn: 'on',
          cache_type_k: 'q8_0',
          cache_type_v: 'q8_0',
          load_mode: 'mlock',
          temperature: 0.45,
          llm_idle_timeout_sec: 120,
        },
      },
    });
    assert.equal(patchRes.status, 200, patchRes.text);
    assert.equal(patchRes.json.sd.vae_tiling, true);
    assert.equal(patchRes.json.sd.vae_tile_overlap, 0.125);
    assert.equal(patchRes.json.sd.clip_on_cpu, true);
    assert.equal(patchRes.json.sd.vae_on_cpu, true);
    assert.equal(patchRes.json.sd.offload_to_cpu, true);
    assert.equal(patchRes.json.sd.lora_apply_mode, 'forward');
    assert.equal(patchRes.json.sd.conditioning_cache_size, 4);
    assert.equal(patchRes.json.sd.batched_cfg, 'on');
    assert.equal(patchRes.json.llm.ctx_size, 16384);
    assert.equal(patchRes.json.llm.threads, 6);
    assert.equal(patchRes.json.llm.llm_idle_timeout_sec, 120);

    // config.json 영속화 및 기존 커스텀 키 보존 확인
    const savedCfg = JSON.parse(readFileSync(cfgFile, 'utf8'));
    assert.equal(savedCfg.custom_user_note, 'keep-me');
    assert.equal(savedCfg.llm_idle_timeout_sec, 120);
    assert.equal(savedCfg.sd_default.vae_tiling, true);
    assert.equal(savedCfg.sd_default.vae_tile_overlap, 0.125);
    assert.equal(savedCfg.sd_default.clip_on_cpu, true);
    assert.equal(savedCfg.sd_default.vae_on_cpu, true);
    assert.equal(savedCfg.sd_default.offload_to_cpu, true);
    assert.equal(savedCfg.sd_default.lora_apply_mode, 'forward');
    assert.equal(savedCfg.llm_default.ctx_size, 16384);
    assert.equal(savedCfg.llm_default.threads, 6);

    // 다음 이미지 생성 시 새 SD 인자 반영 및 로그 출력 확인
    const logIdxBeforeSd = serverLogs.length;
    const gen = await req(port, 'POST', '/api/sd/generate', {
      headers: auth,
      body: { prompt: '1girl, tiling check', steps: 2, model: ckpt.id },
    });
    assert.equal(gen.status, 202);
    const job = await waitFor(async () => {
      const j = (await req(port, 'GET', `/api/sd/jobs/${gen.json.id}`, { headers: auth })).json;
      return j.status === 'done' || j.status === 'error' ? j : null;
    }, 25000, 30);
    assert.equal(job.status, 'done', job.error || '');
    await ctx.manager.unloadAll();
    const sdArgs = JSON.parse(readFileSync(path.join(logDir, 'sd-args.json'), 'utf8'));
    assert.ok(sdArgs.includes('--vae-tiling'));
    assert.equal(sdArgs[sdArgs.indexOf('--vae-tile-overlap') + 1], '0.125');
    assert.ok(sdArgs.includes('--clip-on-cpu'));
    assert.ok(sdArgs.includes('--vae-on-cpu'));
    assert.ok(sdArgs.includes('--offload-to-cpu'));
    assert.equal(sdArgs[sdArgs.indexOf('--lora-apply-mode') + 1], 'forward');
    assert.equal(sdArgs[sdArgs.indexOf('--flash-attn') + 1], 'off,diffusion=on,vae=on');
    assert.equal(sdArgs[sdArgs.indexOf('--conditioning-cache-size') + 1], '4');
    assert.equal(sdArgs[sdArgs.indexOf('--batched-cfg') + 1], 'on');
    const sdLogLines = serverLogs.slice(logIdxBeforeSd);
    assert.ok(sdLogLines.some((l) => l.includes('--vae-tiling') && l.includes('--vae-tile-overlap 0.125')));

    // 다음 채팅 요청 시 새 LLM 인자 반영 확인 + 유휴 LLM 상태에서 재로드 안내 확인
    const chat1 = await req(port, 'POST', '/v1/chat/completions', {
      headers: auth,
      body: { model: llmModel.id, messages: [{ role: 'user', content: '첫 요청' }], stream: false },
    });
    assert.equal(chat1.status, 200);
    const pid1 = readPid('llama-pid.txt');
    const llamaArgs1 = JSON.parse(readFileSync(path.join(logDir, 'llama-args.json'), 'utf8'));
    assert.equal(llamaArgs1[llamaArgs1.indexOf('--ctx-size') + 1], '16384');
    assert.equal(llamaArgs1[llamaArgs1.indexOf('--threads') + 1], '6');
    assert.equal(llamaArgs1[llamaArgs1.indexOf('--threads-batch') + 1], '10');
    assert.equal(llamaArgs1[llamaArgs1.indexOf('-ngl') + 1], '24');
    assert.equal(llamaArgs1[llamaArgs1.indexOf('--cache-type-k') + 1], 'q8_0');
    assert.ok(llamaArgs1.includes('--mlock'));

    // LLM 유휴 상주 중 ctx_size 변경 → llmReloadOnNextRequest true 반환, 다음 요청 시 재로드
    const patch2 = await req(port, 'PATCH', '/api/engine/settings', {
      headers: auth,
      body: { llm: { ctx_size: 4096 } },
    });
    assert.equal(patch2.status, 200);
    assert.equal(patch2.json.llmReloadOnNextRequest, true);
    const chat2 = await req(port, 'POST', '/v1/chat/completions', {
      headers: auth,
      body: { model: llmModel.id, messages: [{ role: 'user', content: '두 번째 요청' }], stream: false },
    });
    assert.equal(chat2.status, 200);
    const pid2 = readPid('llama-pid.txt');
    assert.notEqual(pid1, pid2);
    const llamaArgs2 = JSON.parse(readFileSync(path.join(logDir, 'llama-args.json'), 'utf8'));
    assert.equal(llamaArgs2[llamaArgs2.indexOf('--ctx-size') + 1], '4096');

    // 테스트 종료 후 기본값 복구
    await ctx.manager.unloadAll();
    await req(port, 'PATCH', '/api/engine/settings', {
      headers: auth,
      body: {
        sd: lib.defaultSdPreset(),
        llm: { ...lib.defaultLlmPreset(), llm_idle_timeout_sec: 1.8 },
      },
    });
  });
});

describe('경량 온톨로지 카탈로그 · 호환 안내', () => {
  it('GET /api/ontology/catalog 및 /api/models 온톨로지 매칭 필드 반환', async () => {
    const auth = { Authorization: 'Bearer test-token-1234' };
    const catRes = await req(port, 'GET', '/api/ontology/catalog', { headers: auth });
    assert.equal(catRes.status, 200);
    assert.equal(catRes.json.ok, true);
    assert.equal(catRes.json.catalog['@type'], 'rona:OntologyCatalog');
    assert.ok(Array.isArray(catRes.json.catalog.architectures));
    assert.ok(catRes.json.catalog.architectures.some((a) => a.id === 'moss'));
    assert.ok(catRes.json.catalog.architectures.some((a) => a.id === 'sdxl'));

    const modelsRes = await req(port, 'GET', '/api/models', { headers: auth });
    assert.equal(modelsRes.status, 200);
    assert.ok(typeof modelsRes.json.ontologyVersion === 'string');
    const sdxl = modelsRes.json.models.find((m) => m.displayName === 'sdxl-base');
    assert.equal(sdxl?.ontology?.architecture, 'sdxl');
    assert.equal(sdxl?.ontology?.variant, 'base');
    assert.equal(sdxl?.ontology?.tier, 'page');
    assert.equal(sdxl?.ontology?.status, 'published');
  });

  it('MOSS + Lodestones-8-steps-dmd2 + 일반 LoRA 2개 + 8GB VRAM 조건에서 터보 권장값·CFG·vae_tiling 경고 생성 및 정상 생성 통과', async () => {
    const auth = { Authorization: 'Bearer test-token-1234' };
    const touch = (rel, size = 16) => {
      const f = path.join(modelsRoot, rel);
      mkdirSync(path.dirname(f), { recursive: true });
      writeFileSync(f, Buffer.alloc(size, 1));
      return f;
    };
    touch('comfy/diffusion_models/moss-image-q8.gguf');
    touch('comfy/loras/Lodestones-8-steps-dmd2.safetensors');
    touch('comfy/loras/moss-style-one.safetensors');
    touch('comfy/loras/moss-detail-two.safetensors');
    touch('comfy/text_encoders/qwen3-4b-encoder.gguf');
    touch('comfy/text_encoders/mock-qwen35-tokenizer.json');
    touch('comfy/vae/moss-vae.safetensors');
    ctx.rescan();

    // 1) 순수 단위 평가 (4.6GB+ 인코더 + 8GB VRAM)
    const mossModel = lib.resolveModelRef(ctx.catalog, 'moss-image-q8.gguf', ['diffusion_models']);
    const dmd2Lora = lib.resolveModelRef(ctx.catalog, 'Lodestones-8-steps-dmd2.safetensors', ['loras']);
    const regLora1 = lib.resolveModelRef(ctx.catalog, 'moss-style-one.safetensors', ['loras']);
    const regLora2 = lib.resolveModelRef(ctx.catalog, 'moss-detail-two.safetensors', ['loras']);
    const qwenEnc = lib.resolveModelRef(ctx.catalog, 'qwen3-4b-encoder.gguf', ['text_encoders']);
    const mossVae = lib.resolveModelRef(ctx.catalog, 'moss-vae.safetensors', ['vae']);
    const mockTok = lib.resolveModelRef(ctx.catalog, 'mock-qwen35-tokenizer.json', ['text_encoders']);
    assert.ok(mossModel && dmd2Lora && regLora1 && regLora2 && qwenEnc && mossVae && mockTok);

    const evalRes = lib.evaluateSdGenerationOntology({
      model: mossModel,
      vae: mossVae,
      llmEncoder: { ...qwenEnc, sizeBytes: 4_800_000_000 },
      loras: [
        { entry: dmd2Lora, weight: 1.0 },
        { entry: regLora1, weight: 0.7 },
        { entry: regLora2, weight: 0.5 },
      ],
      request: { steps: 28, cfg_scale: 6.5 },
      sdPreset: { vae_tiling: false, clip_on_cpu: false, vae_on_cpu: false },
      gpu: { backend: 'cuda', deviceName: 'NVIDIA GeForce GPU 8GB', vramTotalMb: 8192 },
    });
    assert.equal(evalRes.matchedArchitecture, 'moss');
    assert.equal(evalRes.recommendedPreset?.steps, 8);
    assert.deepEqual(evalRes.recommendedPreset?.cfg_range, [1.0, 2.0]);
    assert.equal(evalRes.recommendedSdPreset?.vae_tiling, true);
    assert.equal(evalRes.recommendedSdPreset?.vae_tile_overlap, 0.125);
    assert.ok(evalRes.advisories.some((a) => a.code === 'turbo_lora_preset'));
    assert.ok(evalRes.advisories.some((a) => a.code === 'turbo_with_regular_lora_cfg'));
    assert.ok(evalRes.advisories.some((a) => a.code === 'low_vram_vae_tiling'));

    // 2) HTTP /api/sd/generate 경로에서 하드 차단 없이 job.warnings 포함 후 완료 확인
    const prevGpu = ctx.gpu;
    ctx.gpu = { ...prevGpu, backend: 'cuda', deviceName: 'NVIDIA GeForce GPU 8GB', vramTotalMb: 8192 };
    try {
      const gen = await req(port, 'POST', '/api/sd/generate', {
        headers: auth,
        body: {
          prompt: 'moss turbo test',
          model: mossModel.id,
          vae: mossVae.id,
          llm_encoder: qwenEnc.id,
          tokenizer: mockTok.id,
          steps: 28,
          cfg_scale: 6.5,
          loras: [
            { id: dmd2Lora.id, weight: 1.0 },
            { id: regLora1.id, weight: 0.7 },
            { id: regLora2.id, weight: 0.5 },
          ],
          sd: { vae_tiling: false, clip_on_cpu: false, vae_on_cpu: false },
        },
      });
      assert.equal(gen.status, 202);
      assert.ok(gen.json.job.warnings.some((w) => w.includes('터보 LoRA')));
      assert.ok(gen.json.job.warnings.some((w) => w.includes('VAE 타일링') && w.includes('0.125')));
      const job = await waitFor(async () => {
        const j = (await req(port, 'GET', `/api/sd/jobs/${gen.json.id}`, { headers: auth })).json;
        return j.status === 'done' || j.status === 'error' ? j : null;
      }, 25000, 30);
      assert.equal(job.status, 'done', job.error || '');
      assert.ok(job.warnings.some((w) => w.includes('터보 LoRA')));
      assert.ok(job.warnings.some((w) => w.includes('VAE 타일링')));
    } finally {
      ctx.gpu = prevGpu;
      await ctx.manager.unloadAll();
    }
  });

  it('카탈로그 미등록 커스텀 모델과 LoRA는 에러 없이 기존 경로로 통과', async () => {
    const auth = { Authorization: 'Bearer test-token-1234' };
    const touch = (rel) => {
      const f = path.join(modelsRoot, rel);
      mkdirSync(path.dirname(f), { recursive: true });
      writeFileSync(f, Buffer.alloc(16, 1));
      return f;
    };
    touch('comfy/checkpoints/my-custom-brandnew-v9.safetensors');
    touch('comfy/loras/my-unlisted-character-lora.safetensors');
    ctx.rescan();

    const customModel = lib.resolveModelRef(ctx.catalog, 'my-custom-brandnew-v9.safetensors', ['checkpoints']);
    const customLora = lib.resolveModelRef(ctx.catalog, 'my-unlisted-character-lora.safetensors', ['loras']);
    assert.ok(customModel && customLora);
    assert.equal(customModel.ontology?.matched, false);
    assert.equal(customLora.ontology?.matched, false);

    const evalRes = lib.evaluateSdGenerationOntology({
      model: customModel,
      loras: [{ entry: customLora, weight: 0.8 }],
      request: { steps: 24, cfg_scale: 6.0 },
      gpu: { backend: 'cuda', deviceName: 'NVIDIA GeForce GPU 8GB', vramTotalMb: 8192 },
    });
    assert.deepEqual(evalRes.warnings, []);
    assert.deepEqual(evalRes.advisories, []);

    const gen = await req(port, 'POST', '/api/sd/generate', {
      headers: auth,
      body: {
        prompt: 'unlisted custom model test',
        model: customModel.id,
        steps: 24,
        cfg_scale: 6.0,
        loras: [{ id: customLora.id, weight: 0.8 }],
      },
    });
    assert.equal(gen.status, 202);
    const job = await waitFor(async () => {
      const j = (await req(port, 'GET', `/api/sd/jobs/${gen.json.id}`, { headers: auth })).json;
      return j.status === 'done' || j.status === 'error' ? j : null;
    }, 25000, 30);
    assert.equal(job.status, 'done', job.error || '');
    await ctx.manager.unloadAll();
  });

  it('ontologyAdviceEnabled 기본값 호환, /api/engine/settings 저장 및 false 시 알림/제안 비활성화', async () => {
    const auth = { Authorization: 'Bearer test-token-1234' };
    const cfgFile = lib.configFilePath();

    // 1) 구버전 config.json(ontologyAdviceEnabled 미포함) 하위 호환: 기본값 true
    const legacyCfg = JSON.parse(readFileSync(cfgFile, 'utf8'));
    delete legacyCfg.ontologyAdviceEnabled;
    writeFileSync(cfgFile, JSON.stringify(legacyCfg, null, 2), 'utf8');
    const loadedLegacy = lib.loadConfig();
    assert.equal(loadedLegacy.ontologyAdviceEnabled, true);

    const getBefore = await req(port, 'GET', '/api/engine/settings', { headers: auth });
    assert.equal(getBefore.status, 200);
    assert.equal(getBefore.json.ontologyAdviceEnabled, true);
    assert.equal(getBefore.json.server.ontologyAdviceEnabled, true);

    // 2) 잘못된 타입 거부(400)
    const badPatch = await req(port, 'PATCH', '/api/engine/settings', {
      headers: auth,
      body: { server: { ontologyAdviceEnabled: 'yes' } },
    });
    assert.equal(badPatch.status, 400);

    // 3) false 설정 저장 및 config.json 영속화
    const patchOff = await req(port, 'PATCH', '/api/engine/settings', {
      headers: auth,
      body: { server: { ontologyAdviceEnabled: false } },
    });
    assert.equal(patchOff.status, 200);
    assert.equal(patchOff.json.ontologyAdviceEnabled, false);
    assert.equal(patchOff.json.server.ontologyAdviceEnabled, false);
    assert.equal(JSON.parse(readFileSync(cfgFile, 'utf8')).ontologyAdviceEnabled, false);

    // 4) matcher 직접 호출 시 enabled: false 비활성화 확인
    const mossModel = lib.resolveModelRef(ctx.catalog, 'moss-image-q8.gguf', ['diffusion_models']);
    const dmd2Lora = lib.resolveModelRef(ctx.catalog, 'Lodestones-8-steps-dmd2.safetensors', ['loras']);
    assert.ok(mossModel && dmd2Lora);
    const disabledEval = lib.evaluateSdGenerationOntology({
      model: mossModel,
      loras: [{ entry: dmd2Lora, weight: 1.0 }],
      request: { steps: 28, cfg_scale: 6.5 },
      sdPreset: { vae_tiling: false },
      gpu: { backend: 'cuda', deviceName: 'NVIDIA GeForce GPU 8GB', vramTotalMb: 8192 },
      enabled: false,
    });
    assert.deepEqual(disabledEval.warnings, []);
    assert.deepEqual(disabledEval.advisories, []);
    assert.equal(disabledEval.recommendedPreset, undefined);
    assert.equal(disabledEval.recommendedSdPreset, undefined);

    // 5) /api/sd/generate 호출 시 ontologyAdviceEnabled === false면 온톨로지 경고 미생성
    const prevGpu = ctx.gpu;
    ctx.gpu = { ...prevGpu, backend: 'cuda', deviceName: 'NVIDIA GeForce GPU 8GB', vramTotalMb: 8192 };
    try {
      const gen = await req(port, 'POST', '/api/sd/generate', {
        headers: auth,
        body: {
          prompt: 'moss advice off test',
          model: mossModel.id,
          steps: 28,
          cfg_scale: 6.5,
          loras: [{ id: dmd2Lora.id, weight: 1.0 }],
          sd: { vae_tiling: false },
        },
      });
      assert.equal(gen.status, 202);
      assert.equal(
        gen.json.job.warnings.some((w) => w.includes('터보 LoRA') || w.includes('VAE 타일링')),
        false,
        `알림 꺼짐 상태에서 온톨로지 경고가 포함되면 안 됨: ${JSON.stringify(gen.json.job.warnings)}`
      );
      const job = await waitFor(async () => {
        const j = (await req(port, 'GET', `/api/sd/jobs/${gen.json.id}`, { headers: auth })).json;
        return j.status === 'done' || j.status === 'error' ? j : null;
      }, 25000, 30);
      assert.equal(job.status, 'done', job.error || '');
    } finally {
      ctx.gpu = prevGpu;
      await ctx.manager.unloadAll();
      await req(port, 'PATCH', '/api/engine/settings', {
        headers: auth,
        body: { ontologyAdviceEnabled: true },
      });
    }
  });
});

describe('원격 PC 서버 업데이트 API (인증·작업 중 차단·상태 전환·보존 검증)', () => {
  it('원격 미인증 요청 차단(401), 활성 작업 중 차단(409), 정상 업데이트 상태 전환 및 보존 경로 확인', async () => {
    const { createHash } = await import('node:crypto');
    const auth = { Authorization: 'Bearer test-token-1234', 'X-Forwarded-For': '192.168.0.77' };
    const remoteNoAuth = { 'X-Forwarded-For': '192.168.0.77' };

    // 1) 원격 인증 없는 요청은 모두 401 차단
    for (const [method, endpoint] of [
      ['GET', '/api/update/status'],
      ['POST', '/api/update/check'],
      ['POST', '/api/update/download'],
      ['POST', '/api/update/apply'],
    ]) {
      const r = await req(port, method, endpoint, { headers: remoteNoAuth, body: method === 'POST' ? {} : undefined });
      assert.equal(r.status, 401, `${method} ${endpoint} 은 원격 미인증 시 401이어야 함`);
    }

    // 2) 보존 대상 메타데이터 및 Inno Setup 스크립트 검증(config.json, presets.json, runtime\cuda, outputs, logs 미덮어쓰기)
    const statusRes = await req(port, 'GET', '/api/update/status', { headers: auth });
    assert.equal(statusRes.status, 200);
    assert.deepEqual(statusRes.json.preservedPaths, ['config.json', 'presets.json', 'runtime\\cuda', 'outputs', 'logs']);
    assert.equal(statusRes.json.activeWork.busy, false);

    const issText = readFileSync(path.join(repo, 'installer', 'rona-pc-server.iss'), 'utf8');
    const filesSection = issText.split('[Files]')[1]?.split('[Icons]')[0] || '';
    for (const protectedItem of ['config.json', 'presets.json', 'runtime\\cuda', 'outputs', 'logs']) {
      assert.equal(
        filesSection.toLowerCase().includes(`source: "{#stagedir}\\${protectedItem.toLowerCase()}`),
        false,
        `인스톨러 [Files]에 보존 대상(${protectedItem})이 포함되면 안 됨`
      );
    }

    // 3) 모의 릴리스 서버로 원격 확인 → 작업 중 차단(409) → 다운로드·검증 → 적용(applying) 검증
    const payloadBuf = Buffer.from('mock-remote-setup-payload-v1.0.99');
    const validHash = createHash('sha256').update(payloadBuf).digest('hex');
    let mockPort = 0;
    const mockGh = http.createServer((rq, rs) => {
      if (rq.url === '/repos/Yun9409/rona-pc-server/releases/latest') {
        rs.writeHead(200, { 'Content-Type': 'application/json' });
        rs.end(
          JSON.stringify({
            tag_name: 'v1.0.99',
            html_url: 'https://github.com/Yun9409/rona-pc-server/releases/tag/v1.0.99',
            published_at: '2026-12-19T00:00:00Z',
            body: '원격 업데이트 테스트',
            assets: [
              {
                name: 'RONA-PC-Server-Setup-1.0.99.exe',
                size: payloadBuf.length,
                browser_download_url: `http://127.0.0.1:${mockPort}/dl/RONA-PC-Server-Setup-1.0.99.exe`,
              },
              {
                name: 'RONA-PC-Server-Setup-1.0.99.exe.sha256',
                size: 100,
                browser_download_url: `http://127.0.0.1:${mockPort}/dl/RONA-PC-Server-Setup-1.0.99.exe.sha256`,
              },
            ],
          })
        );
        return;
      }
      if (rq.url === '/dl/RONA-PC-Server-Setup-1.0.99.exe.sha256') {
        rs.writeHead(200, { 'Content-Type': 'text/plain' });
        rs.end(`${validHash}  RONA-PC-Server-Setup-1.0.99.exe\n`);
        return;
      }
      if (rq.url === '/dl/RONA-PC-Server-Setup-1.0.99.exe') {
        rs.writeHead(200, { 'Content-Type': 'application/octet-stream', 'Content-Length': payloadBuf.length });
        rs.end(payloadBuf);
        return;
      }
      rs.writeHead(404);
      rs.end();
    });
    await new Promise((r) => mockGh.listen(0, '127.0.0.1', r));
    mockPort = mockGh.address().port;

    const launched = [];
    let shutDownCalled = false;
    const prevUpdater = ctx.updater;
    const prevShutdown = ctx.requestShutdown;
    const tempUpdateDir = path.join(home, 'remote-update-tmp');
    ctx.updater = new lib.ServerUpdater({
      currentVersion: '1.0.7',
      apiBaseUrl: `http://127.0.0.1:${mockPort}`,
      allowLoopback: true,
      tempDir: tempUpdateDir,
      appDir: home,
      platform: 'win32',
      launchInstaller: (file, args) => launched.push({ file, args }),
    });
    ctx.requestShutdown = async () => {
      shutDownCalled = true;
    };

    try {
      const checkRes = await req(port, 'POST', '/api/update/check', { headers: auth, body: {} });
      assert.equal(checkRes.status, 200);
      assert.equal(checkRes.json.update.status, 'available');
      assert.equal(checkRes.json.update.latestVersion, '1.0.99');

      // 활성 SD 작업 시뮬레이션 → autoApply 다운로드 및 apply 모두 409 차단
      const prevState = ctx.manager.state;
      ctx.manager.state = 'SD_GENERATING';
      try {
        const busyDl = await req(port, 'POST', '/api/update/download', {
          headers: auth,
          body: { autoApply: true },
        });
        assert.equal(busyDl.status, 409);
        assert.equal(busyDl.json.busy, true);
        assert.equal(busyDl.json.error.code, 'ENGINE_BUSY');
        assert.ok(busyDl.json.error.message.includes('이미지 생성'));

        const busyApply = await req(port, 'POST', '/api/update/apply', {
          headers: auth,
          body: {},
        });
        assert.equal(busyApply.status, 409);
        assert.equal(busyApply.json.busy, true);
      } finally {
        ctx.manager.state = prevState;
      }

      // 유휴 상태에서 다운로드(검증) → ready → apply → applying + 인스톨러 실행
      const dlRes = await req(port, 'POST', '/api/update/download', {
        headers: auth,
        body: { autoApply: false },
      });
      assert.equal(dlRes.status, 202);
      const readyState = await waitFor(async () => {
        const st = await req(port, 'GET', '/api/update/status', { headers: auth });
        return st.json.update.status === 'ready' || st.json.update.status === 'error' ? st.json.update : null;
      }, 5000, 30);
      assert.equal(readyState.status, 'ready', readyState.error || '');
      assert.equal(readyState.actualSha256, validHash);

      const applyRes = await req(port, 'POST', '/api/update/apply', {
        headers: auth,
        body: {},
      });
      assert.equal(applyRes.status, 202);
      assert.equal(applyRes.json.update.status, 'applying');
      await waitFor(() => launched.length === 1 && shutDownCalled, 5000, 30);
      assert.ok(launched[0].args.includes('/LAUNCHSERVER'));
    } finally {
      ctx.updater = prevUpdater;
      ctx.requestShutdown = prevShutdown;
      await new Promise((r) => mockGh.close(r));
    }
  });
});

describe('PC 서버 실제 영상 생성 백엔드 (VIDEO 상호배제 · 인증 · 취소 · 스트리밍)', () => {
  it('원격 미인증 요청 차단(401) 및 Wan 2.2 TI2V 5B 모델·필수 구성 파일(VAE·UMT5) 스캔', async () => {
    const auth = { Authorization: 'Bearer test-token-1234', 'X-Forwarded-For': '192.168.0.88' };
    const remoteNoAuth = { 'X-Forwarded-For': '192.168.0.88' };

    const unauthModels = await req(port, 'GET', '/api/video/models', { headers: remoteNoAuth });
    assert.equal(unauthModels.status, 401);
    const unauthGen = await req(port, 'POST', '/api/video/generate', {
      headers: remoteNoAuth,
      body: { prompt: 'unauth test' },
    });
    assert.equal(unauthGen.status, 401);

    // 영상 모델 없이 조회 시 정직하게 미설치 안내
    const before = await req(port, 'GET', '/api/video/models', { headers: auth });
    assert.equal(before.status, 200);
    assert.equal(before.json.ok, true);

    const touch = (rel) => {
      const f = path.join(modelsRoot, rel);
      mkdirSync(path.dirname(f), { recursive: true });
      writeFileSync(f, Buffer.alloc(32, 2));
      return f;
    };
    touch('comfy/diffusion_models/Wan2.2-TI2V-5B-Q4_K_M.gguf');
    ctx.rescan();

    // 모델만 있고 VAE/UMT5 없을 때 ready=false 및 누락 파일 명시
    const partial = await req(port, 'GET', '/api/video/models', { headers: auth });
    assert.equal(partial.status, 200);
    assert.equal(partial.json.ready, false);
    assert.ok(partial.json.detectedModels.includes('wan22_5b'));
    assert.ok(partial.json.missingComponents.some((m) => /vae/i.test(m)));
    assert.ok(partial.json.missingComponents.some((m) => /umt5/i.test(m)));

    const partialGen = await req(port, 'POST', '/api/video/generate', {
      headers: auth,
      body: { prompt: 'missing vae test', modelPreset: 'wan22_5b' },
    });
    assert.equal(partialGen.status, 422);

    // VAE + UMT5 추가 후 ready=true 확인
    touch('comfy/vae/Wan2.2_VAE.safetensors');
    touch('comfy/text_encoders/umt5-xxl-encoder-Q4_K_M.gguf');
    ctx.rescan();

    const readyRes = await req(port, 'GET', '/api/video/models', { headers: auth });
    assert.equal(readyRes.status, 200);
    assert.equal(readyRes.json.ready, true);
    const wan5b = readyRes.json.models.find((m) => m.modelKey === 'wan22_5b');
    assert.ok(wan5b && wan5b.ready === true);
    assert.ok(wan5b.vaeId && wan5b.t5xxlId);
  });

  it('LLM 언로드 → VIDEO 생성 중 409(ENGINE_BUSY) 차단 → WebM 저장·Range 스트리밍 → 종료 즉시 VRAM 해제', async () => {
    const auth = { Authorization: 'Bearer test-token-1234', 'X-Forwarded-For': '192.168.0.88' };
    const llmModel = ctx.catalog.models.find((m) => m.category === 'llm');
    assert.ok(llmModel);

    // 1) 먼저 LLM을 활성화해 상주 상태로 만듦
    const chat = await req(port, 'POST', '/v1/chat/completions', {
      headers: auth,
      body: { model: llmModel.id, messages: [{ role: 'user', content: 'video mutex prep' }], stream: false },
    });
    assert.equal(chat.status, 200);
    assert.equal(ctx.manager.state, 'LLM_READY');
    const llmPid = readPid('llama-pid.txt');
    assert.ok(alive(llmPid));

    // 2) 영상 생성 시작 (T2V, Wan 2.2 TI2V 5B)
    const statesSeen = [];
    const onState = (s) => statesSeen.push(s);
    ctx.manager.on('state', onState);
    try {
      const start = await req(port, 'POST', '/api/video/generate', {
        headers: auth,
        body: {
          inputMode: 't2v',
          prompt: 'a cat walking through neon rain',
          modelPreset: 'wan22_5b',
          width: 640,
          height: 384,
          durationSec: 2,
          fps: 16,
          steps: 4,
        },
      });
      assert.equal(start.status, 202, start.text);
      const vidId = start.json.id;

      // 3) 작업 진행 중 동시 영상·SD·LLM 요청은 409 ENGINE_BUSY로 차단
      const dupVid = await req(port, 'POST', '/api/video/generate', {
        headers: auth,
        body: { prompt: 'concurrent video', modelPreset: 'wan22_5b' },
      });
      assert.equal(dupVid.status, 409);
      assert.equal(dupVid.json.error.code, 'ENGINE_BUSY');

      const busySd = await req(port, 'POST', '/api/sd/generate', {
        headers: auth,
        body: { prompt: 'concurrent sd', model: 'sdxl-base.safetensors' },
      });
      assert.equal(busySd.status, 409);
      assert.equal(busySd.json.error.code, 'ENGINE_BUSY');

      // 4) 완료 대기 및 결과 검증
      const doneJob = await waitFor(async () => {
        const j = (await req(port, 'GET', `/api/video/jobs/${vidId}`, { headers: auth })).json;
        return j.status === 'done' || j.status === 'error' ? j : null;
      }, 15000, 40);
      assert.equal(doneJob.status, 'done', doneJob.error || '');
      assert.equal(doneJob.mimeType, 'video/webm');
      assert.ok(doneJob.outputFile && doneJob.outputFile.endsWith('.webm'));
      assert.ok(doneJob.outputUrl && doneJob.outputUrl.startsWith('/outputs/'));

      // LLM이 종료되고 VIDEO 상태 전환을 거쳐 완료 직후 IDLE로 복귀했는지 확인
      assert.equal(alive(llmPid), false, '영상 생성 시작 시 LLM 프로세스가 언로드되어야 함');
      assert.ok(statesSeen.includes('VIDEO_LOADING'));
      assert.ok(statesSeen.includes('VIDEO_GENERATING'));
      await waitFor(() => ctx.manager.state === 'IDLE', 5000, 30);
      assert.equal(ctx.manager.snapshot().video.running, false);

      // 5) /api/video/jobs/:id/file 및 /outputs/:file Range 스트리밍 검증
      const fileRes = await req(port, 'GET', `/api/video/jobs/${vidId}/file`, {
        headers: { ...auth, Range: 'bytes=0-15' },
      });
      assert.equal(fileRes.status, 206);
      assert.equal(fileRes.headers['content-type'], 'video/webm');
      assert.equal(fileRes.headers['accept-ranges'], 'bytes');

      const outRes = await req(port, 'GET', doneJob.outputUrl, { headers: auth });
      assert.equal(outRes.status, 200);
      assert.equal(outRes.headers['content-type'], 'video/webm');

      // 6) sd-server에 전달된 vid_gen 인자 검증 (4k+1 프레임 정렬, flow_shift=3.0)
      const vidBody = JSON.parse(readFileSync(path.join(logDir, 'sd-last-vid-body.json'), 'utf8'));
      assert.equal((vidBody.video_frames - 1) % 4, 0);
      assert.equal(vidBody.sample_params.flow_shift, 3.0);
    } finally {
      ctx.manager.off('state', onState);
    }
  });

  it('POST /api/video/jobs/:id/cancel 로 실행 중인 영상 생성을 중단하고 IDLE로 복귀', async () => {
    const auth = { Authorization: 'Bearer test-token-1234', 'X-Forwarded-For': '192.168.0.88' };
    const start = await req(port, 'POST', '/api/video/generate', {
      headers: auth,
      body: {
        inputMode: 'i2v',
        prompt: 'cancel video test',
        initImageDataUrl:
          'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
        modelPreset: 'wan22_5b',
        width: 480,
        height: 320,
        steps: 40,
      },
    });
    assert.equal(start.status, 202, start.text);
    const vidId = start.json.id;

    // 생성 상태로 진입할 때까지 잠시 대기 후 취소
    await waitFor(
      () => ctx.manager.state === 'VIDEO_LOADING' || ctx.manager.state === 'VIDEO_GENERATING',
      5000,
      20
    );
    const cancelRes = await req(port, 'POST', `/api/video/jobs/${vidId}/cancel`, { headers: auth, body: {} });
    assert.equal(cancelRes.status, 200);
    assert.equal(cancelRes.json.ok, true);

    const finalJob = await waitFor(async () => {
      const j = (await req(port, 'GET', `/api/video/jobs/${vidId}`, { headers: auth })).json;
      return j.status === 'cancelled' || j.status === 'done' || j.status === 'error' ? j : null;
    }, 10000, 30);
    assert.equal(finalJob.status, 'cancelled');
    await waitFor(() => ctx.manager.state === 'IDLE', 5000, 30);
    assert.equal(ctx.manager.snapshot().video.running, false);
  });

  it('/sdcpp/v1/img_gen txt2img 요청(CFG=2.0 / 6.5) 시 guidance.img_cfg를 보내지 않으며, img_cfg는 init_image/ref_images + 명시적 값일 때만 포함', async () => {
    // 1) 순수 헬퍼 검증
    const g2 = lib.buildSdcppGuidance({ cfgScale: 2.0, hasInputImage: false });
    assert.equal(g2.txt_cfg, 2.0);
    assert.equal('img_cfg' in g2, false);

    const g65 = lib.buildSdcppGuidance({ cfgScale: 6.5, distilledGuidance: 3.5, hasInputImage: false });
    assert.equal(g65.txt_cfg, 6.5);
    assert.equal(g65.distilled_guidance, 3.5);
    assert.equal('img_cfg' in g65, false);

    // init_image가 있어도 img_cfg가 명시되지 않으면 생략
    const gInitNoImgCfg = lib.buildSdcppGuidance({ cfgScale: 6.5, hasInputImage: true });
    assert.equal('img_cfg' in gInitNoImgCfg, false);

    // init_image/ref_images가 있고 img_cfg가 명시된 경우에만 포함
    const gInitWithImgCfg = lib.buildSdcppGuidance({ cfgScale: 6.5, hasInputImage: true, imgCfg: 1.5 });
    assert.equal(gInitWithImgCfg.txt_cfg, 6.5);
    assert.equal(gInitWithImgCfg.img_cfg, 1.5);

    // 2) 실제 /sdcpp/v1/img_gen 엔드포인트 통합 검증 (CFG=2.0 및 CFG=6.5)
    const prevFlag = process.env.MOCK_SD_ENABLE_IMG_GEN;
    process.env.MOCK_SD_ENABLE_IMG_GEN = '1';
    try {
      await ctx.manager.unloadAll();
      const auth = { Authorization: 'Bearer test-token-1234', 'X-Forwarded-For': '192.168.0.88' };
      for (const cfg of [2.0, 6.5]) {
        const res = await req(port, 'POST', '/api/sd/generate', {
          headers: auth,
          body: { prompt: `cfg test ${cfg}`, model: 'sdxl-base.safetensors', cfg_scale: cfg, steps: 2 },
        });
        assert.equal(res.status, 202, res.text);
        const done = await waitFor(async () => {
          const j = (await req(port, 'GET', `/api/sd/jobs/${res.json.id}`, { headers: auth })).json;
          return j.status === 'done' || j.status === 'error' ? j : null;
        }, 12000, 40);
        assert.equal(done.status, 'done', done.error || '');
        const sent = JSON.parse(readFileSync(path.join(logDir, 'sd-last-img-gen-body.json'), 'utf8'));
        assert.equal(sent.sample_params?.guidance?.txt_cfg, cfg);
        assert.equal('img_cfg' in (sent.sample_params?.guidance || {}), false);
      }
    } finally {
      if (prevFlag === undefined) delete process.env.MOCK_SD_ENABLE_IMG_GEN;
      else process.env.MOCK_SD_ENABLE_IMG_GEN = prevFlag;
      await ctx.manager.unloadAll();
    }
  });

  it('MTP 추측 디코딩 프로브·인자 생성(내장 MTP + Gemma 4 외부 MTP) 및 부팅 실패 시 단독 폴백', async () => {
    // 1) --help 프로브: draft-mtp / --spec-draft-model / --spec-draft-n-max 우선, 미지원 시 mtp / --model-draft / --draft-max 폴백
    const modernHelp = `
      -m, --model FILE
      --host HOST
      --port PORT
      --spec-type TYPE (draft-mtp, ngram-mod)
      --spec-draft-model FILE
      --model-draft FILE
      --spec-draft-n-max N
      --draft-max N
    `;
    const modernProbe = { flags: lib.parseHelpFlags(modernHelp), text: modernHelp, ok: true };
    const modernCaps = lib.probeLlamaMtpCapabilities(modernProbe);
    assert.equal(modernCaps.mtpSupported, true);
    assert.equal(modernCaps.bestMtpSpecType, 'draft-mtp');
    assert.equal(modernCaps.bestDraftModelFlag, '--spec-draft-model');
    assert.equal(modernCaps.bestDraftMaxFlag, '--spec-draft-n-max');

    const legacyHelp = `
      -m, --model FILE
      --host HOST
      --port PORT
      --spec-type TYPE (mtp, ngram-simple)
      -md, --model-draft FILE
      --draft-max N
    `;
    const legacyProbe = { flags: lib.parseHelpFlags(legacyHelp), text: legacyHelp, ok: true };
    const legacyCaps = lib.probeLlamaMtpCapabilities(legacyProbe);
    assert.equal(legacyCaps.mtpSupported, true);
    assert.equal(legacyCaps.bestMtpSpecType, 'mtp');
    assert.equal(legacyCaps.bestDraftModelFlag, '--model-draft');
    assert.equal(legacyCaps.bestDraftMaxFlag, '--draft-max');

    // 2) 외부 Gemma 4 MTP 어시스턴트 경로 전달 및 extra_args 우선순위 확인
    const extBuilt = lib.buildLlamaArgs({
      modelPath: '/models/gemma-4-26b-a4b.gguf',
      specMtpEnabled: true,
      specMtpModelPath: '/models/gemma-4-26b-a4b-MTP.gguf',
      specMtpDraftMax: 3,
      host: '127.0.0.1',
      port: 8080,
      preset: lib.defaultLlmPreset(),
      probe: modernProbe,
    });
    assert.ok(extBuilt.args.includes('--spec-type'));
    assert.equal(extBuilt.args[extBuilt.args.indexOf('--spec-type') + 1], 'draft-mtp');
    assert.equal(extBuilt.args[extBuilt.args.indexOf('--spec-draft-model') + 1], '/models/gemma-4-26b-a4b-MTP.gguf');
    assert.equal(extBuilt.args[extBuilt.args.indexOf('--spec-draft-n-max') + 1], '3');

    const legacyBuilt = lib.buildLlamaArgs({
      modelPath: '/models/gemma-4-26b-a4b.gguf',
      specMtpEnabled: true,
      specMtpModelPath: '/models/gemma-4-26b-a4b-MTP.gguf',
      specMtpDraftMax: 2,
      host: '127.0.0.1',
      port: 8080,
      preset: lib.defaultLlmPreset(),
      probe: legacyProbe,
    });
    assert.equal(legacyBuilt.args[legacyBuilt.args.indexOf('--spec-type') + 1], 'mtp');
    assert.equal(legacyBuilt.args[legacyBuilt.args.indexOf('--model-draft') + 1], '/models/gemma-4-26b-a4b-MTP.gguf');
    assert.equal(legacyBuilt.args[legacyBuilt.args.indexOf('--draft-max') + 1], '2');

    // 사용자 extra_args에 --spec-type이 명시된 경우 중복 추가하지 않음
    const overrideBuilt = lib.buildLlamaArgs({
      modelPath: '/models/qwen3-next.gguf',
      specMtpEnabled: true,
      specMtpDraftMax: 2,
      host: '127.0.0.1',
      port: 8080,
      preset: { ...lib.defaultLlmPreset(), extra_args: '--spec-type mtp' },
      probe: modernProbe,
    });
    assert.equal(overrideBuilt.args.filter((a) => a === '--spec-type').length, 1);

    // 3) 통합 검증: 잘못된 외부 MTP 어시스턴트로 부팅 실패 시 메인 모델 단독 실행으로 1회 폴백
    const auth = { Authorization: 'Bearer test-token-1234' };
    const badMtpPath = path.join(modelsRoot, 'llm', 'draft', 'gemma-4-fail-mtp-assistant.gguf');
    writeFileSync(badMtpPath, Buffer.alloc(16, 9));
    const model = ctx.catalog.models.find((m) => m.category === 'llm' && m.filename === 'test-model-q4.gguf');
    const prevIdleTimeout = ctx.config.llm_idle_timeout_sec;
    try {
      ctx.applyConfig({ llm_idle_timeout_sec: 300 });
      await ctx.manager.unloadAll();
      const saveRes = await req(port, 'PATCH', '/api/engine/settings', {
        headers: auth,
        body: {
          llmModelId: model.id,
          llm: {
            specMtpEnabled: true,
            specMtpModelPath: badMtpPath,
            specMtpDraftMax: 2,
          },
        },
      });
      assert.equal(saveRes.status, 200, saveRes.text);
      const chatRes = await req(port, 'POST', '/v1/chat/completions', {
        headers: auth,
        body: { model: model.id, messages: [{ role: 'user', content: 'mtp fallback check' }] },
      });
      assert.equal(chatRes.status, 200, chatRes.text);
      const launchedArgs = JSON.parse(readFileSync(path.join(logDir, 'llama-args.json'), 'utf8'));
      assert.equal(launchedArgs.includes('--spec-type'), false);
      assert.equal(launchedArgs.includes('--spec-draft-model'), false);
      const st = (await req(port, 'GET', '/api/status', { headers: auth })).json;
      assert.ok(
        st.engine.llm.warnings.some((w) => w.includes('메인 모델 단독 실행으로 폴백')),
        `폴백 경고가 포함되어야 함: ${JSON.stringify(st.engine.llm.warnings)}`
      );
    } finally {
      await req(port, 'PATCH', '/api/engine/settings', {
        headers: auth,
        body: {
          llmModelId: model.id,
          llm: { speculative_mode: 'none', specMtpEnabled: false, specMtpModelPath: '' },
        },
      });
      await ctx.manager.unloadAll();
      ctx.applyConfig({ llm_idle_timeout_sec: prevIdleTimeout });
    }
  });
});
