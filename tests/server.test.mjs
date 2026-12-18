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
  it('nvidia-smi 출력 파싱 (RTX 4070 Laptop, sm_89)', () => {
    const gpu = lib.parseNvidiaSmiCsv('NVIDIA GeForce RTX 4070 Laptop GPU, 8188, 7775, 100, 621.47, 8.9\n');
    assert.equal(gpu.backend, 'cuda');
    assert.equal(gpu.vramTotalMb, 8188);
    assert.equal(gpu.smArch, 'sm_89');
  });

  it('실제 PC GPU 감지', async () => {
    const gpu = await lib.detectGpu();
    console.log(`  감지된 장치: ${gpu.deviceName} · ${gpu.backend} · ${gpu.vramTotalMb}MB`);
    if (process.env.RONA_EXPECT_GPU) {
      assert.equal(gpu.backend, 'cuda');
      assert.ok(gpu.deviceName.includes(process.env.RONA_EXPECT_GPU), `장치 이름에 ${process.env.RONA_EXPECT_GPU} 포함 필요: ${gpu.deviceName}`);
      assert.ok(gpu.vramTotalMb > 7000);
    } else {
      assert.ok(['cuda', 'rocm', 'vulkan', 'cpu'].includes(gpu.backend));
    }
  });

  it('i9-13900H 권장 스레드 (P코어 6 / 배치 10)', () => {
    const cpu = lib.detectCpu();
    assert.ok(cpu.logicalCores > 0);
    const pre = lib.recommendedLlmPreset8gb({ ...cpu, recommendedThreads: 6, recommendedThreadsBatch: 10 });
    assert.equal(pre.threads, 6);
    assert.equal(pre.threads_batch, 10);
    assert.equal(pre.cache_type_k, 'q8_0');
    assert.equal(pre.ubatch_size, 256);
    assert.equal(pre.parallel, 1);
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
    assert.equal(cat.counts.llm, 3); // llm 폴더 하위의 draft 폴더도 함께 인식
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
    assert.equal(r.json.counts.llm, 4);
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
    }, 10000, 30);
    assert.equal(job.status, 'done', job.error || '');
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
    }, 10000, 30);
    assert.equal(job.status, 'done', job.error || '');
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
    }, 10000, 30);
    assert.equal(job.status, 'done', job.error || '');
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
});
