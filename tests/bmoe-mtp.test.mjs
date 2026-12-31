import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import {
  buildBmoeArgs,
  createContext,
  createHttpServer,
  defaultConfig,
  defaultLlmPreset,
  inspectGgufMoeMetadata,
  parseHelpFlags,
  sanitizeLlmPreset,
  scanModels,
} from '../dist/lib.mjs';

const MOCK_LLAMA = path.resolve(process.cwd(), 'tests', 'mock', 'llama-mock.mjs');
const MOCK_BMOE = path.resolve(process.cwd(), 'tests', 'mock', 'bmoe-mock.mjs');

const BMOE_HELP_WITH_MTP = [
  'usage: bmoe-server [options]',
  '  --auto',
  '  --no-auto',
  '  --no-api-key',
  '  --host HOST',
  '  --port PORT',
  '  -c, --ctx-size N',
  '  -m, --model FILE',
  '  --data-dir DIR',
  '  --models-dir DIR',
  '  --cache-mb N',
  '  --cache-ceil-mb N',
  '  --ubatch N',
  '  --row-stream',
  '  -ctk, --cache-type-k TYPE',
  '  -ctv, --cache-type-v TYPE',
  '  --prefill-device MODE',
  '  --devices LIST',
  '  --parent-pid PID',
  '  --ctx-checkpoints N',
  '  --mtp',
  '  --mtp-head FILE',
  '  --[no-]mtp-head-on-devices',
  '  --drafter',
  '  --drafter-file FILE',
  '  --[no-]drafter-on-devices',
  '  --ngram',
  '  --draft N',
  '  --mtp-p-min P',
].join('\n');

function makeProbe(text) {
  return { flags: parseHelpFlags(text), text, ok: true };
}

function flagValue(args, flag) {
  const idx = args.indexOf(flag);
  return idx >= 0 ? args[idx + 1] : undefined;
}

/** 테스트용 최소 유효 GGUF v3 바이너리 헤더(문자열·u32·u32 배열 KV 지원)를 생성합니다. */
function makeSyntheticGguf(kvs) {
  const parts = [];
  const pushU32 = (n) => {
    const b = Buffer.alloc(4);
    b.writeUInt32LE(n, 0);
    parts.push(b);
  };
  const pushU64 = (n) => {
    const b = Buffer.alloc(8);
    b.writeBigUInt64LE(BigInt(n), 0);
    parts.push(b);
  };
  const pushStr = (s) => {
    const buf = Buffer.from(s, 'utf8');
    pushU64(buf.length);
    parts.push(buf);
  };

  parts.push(Buffer.from('GGUF', 'utf8'));
  pushU32(3); // version 3
  pushU64(0); // tensor count
  pushU64(kvs.length); // kv count

  for (const kv of kvs) {
    pushStr(kv.key);
    if (kv.type === 'string') {
      pushU32(8);
      pushStr(String(kv.value));
    } else if (kv.type === 'u32') {
      pushU32(4);
      pushU32(Number(kv.value));
    } else if (kv.type === 'u32_array') {
      pushU32(9); // GGUF_TYPE_ARRAY
      pushU32(4); // element type: UINT32
      pushU64(kv.value.length);
      for (const item of kv.value) pushU32(Number(item));
    }
  }
  return Buffer.concat(parts);
}

async function req(port, method, p, { headers = {}, body } = {}) {
  const init = { method, headers: { ...headers } };
  if (body !== undefined) {
    init.body = JSON.stringify(body);
    init.headers['Content-Type'] = 'application/json';
  }
  const res = await fetch(`http://127.0.0.1:${port}${p}`, init);
  const text = await res.text();
  let json = null;
  try {
    json = JSON.parse(text);
  } catch {
    /* ignore */
  }
  return { status: res.status, text, json };
}

describe('BigMoeOnEdge MTP · 드래프트 투기적 디코딩 및 스캐너 자동 분류 검증', () => {
  it('buildBmoeArgs가 draft-mtp + 외부 MTP 경로 + CUDA 가용 시 --mtp, --mtp-head, --mtp-head-on-devices, --draft, --mtp-p-min을 정확히 생성한다', () => {
    const probe = makeProbe(BMOE_HELP_WITH_MTP);
    const mtpPath = 'C:\\models\\draft_mtp\\mtp-gemma-4-26B-A4B-it.gguf';
    const preset = sanitizeLlmPreset({
      llm_engine: 'bmoe',
      ctx_size: 65536,
      cache_type_k: 'q4_0',
      cache_type_v: 'q4_0',
      ubatch_size: 512,
      bmoe_row_stream: true,
      speculative_mode: 'draft-mtp',
      specMtpEnabled: true,
      specMtpDraftMax: 4,
      spec_draft_p_min: 0.75,
    });

    const res = buildBmoeArgs({
      modelPath: 'C:\\models\\Gemma-4-26B-A4B-it.gguf',
      specMtpEnabled: true,
      specMtpModelPath: mtpPath,
      specMtpDraftMax: 4,
      cudaAvailable: true,
      host: '127.0.0.1',
      port: 19301,
      dataDir: 'C:\\rt\\bmoe-data',
      modelsDir: 'C:\\models',
      preset,
      probe,
      hostTotalRamMb: 32768,
    });

    assert.equal(res.args.includes('--mtp'), true);
    assert.equal(flagValue(res.args, '--mtp-head'), mtpPath);
    assert.equal(res.args.includes('--mtp-head-on-devices'), true);
    assert.equal(flagValue(res.args, '--draft'), '4');
    assert.equal(flagValue(res.args, '--mtp-p-min'), '0.75');
    // 기존 KV·row-stream 옵션 보존 및 --auto 기본값에서 과도한 --ubatch/--cache-ceil-mb 자동 주입 제거 확인
    assert.equal(flagValue(res.args, '--cache-type-k'), 'q4_0');
    assert.equal(flagValue(res.args, '--cache-type-v'), 'q4_0');
    assert.equal(res.args.includes('--ubatch'), false);
    assert.equal(res.args.includes('--row-stream'), true);
    assert.equal(res.args.includes('--cache-ceil-mb'), false);
    assert.equal(res.warnings.length, 0);

    // CUDA 미가용 또는 n_gpu_layers === 0 시 --mtp-head-on-devices 제외
    const cpuRes = buildBmoeArgs({
      modelPath: 'C:\\models\\Gemma-4-26B-A4B-it.gguf',
      specMtpEnabled: true,
      specMtpModelPath: mtpPath,
      cudaAvailable: false,
      host: '127.0.0.1',
      port: 19302,
      dataDir: 'C:\\rt\\bmoe-data',
      modelsDir: 'C:\\models',
      preset,
      probe,
    });
    assert.equal(cpuRes.args.includes('--mtp'), true);
    assert.equal(flagValue(cpuRes.args, '--mtp-head'), mtpPath);
    assert.equal(cpuRes.args.includes('--mtp-head-on-devices'), false);

    // extra_args 사용자 직접 지정 시 중복 주입 방지
    const extraRes = buildBmoeArgs({
      modelPath: 'C:\\models\\Gemma-4-26B-A4B-it.gguf',
      specMtpEnabled: true,
      specMtpModelPath: mtpPath,
      cudaAvailable: true,
      host: '127.0.0.1',
      port: 19303,
      dataDir: 'C:\\rt\\bmoe-data',
      modelsDir: 'C:\\models',
      preset: {
        ...preset,
        extra_args: '--mtp --no-mtp-head-on-devices --draft 3 --mtp-p-min 0.5',
      },
      probe,
    });
    assert.equal(extraRes.args.filter((a) => a === '--mtp').length, 1);
    assert.equal(extraRes.args.includes('--mtp-head-on-devices'), false);
    assert.equal(extraRes.args.includes('--no-mtp-head-on-devices'), true);
    assert.equal(extraRes.args.filter((a) => a === '--draft').length, 1);
    assert.equal(flagValue(extraRes.args, '--draft'), '3');
    assert.equal(extraRes.args.filter((a) => a === '--mtp-p-min').length, 1);
    assert.equal(flagValue(extraRes.args, '--mtp-p-min'), '0.5');
  });

  it('buildBmoeArgs가 spec_draft_n_max 16(기본값) 또는 32 입력 시 --draft를 1..8 범위로 안전하게 클램프하고 drafter 모드도 지원한다', () => {
    const probe = makeProbe(BMOE_HELP_WITH_MTP);

    // 1) spec_draft_n_max: 16 (기본값), specMtpDraftMax 미지정 -> 4로 자동 변환(경고 없음)
    const def16Preset = {
      ...defaultLlmPreset(),
      llm_engine: 'bmoe',
      speculative_mode: 'draft-mtp',
      specMtpEnabled: true,
      spec_draft_n_max: 16,
      specMtpDraftMax: undefined,
    };
    const res16 = buildBmoeArgs({
      modelPath: 'C:\\models\\Gemma-4-26B-A4B-it.gguf',
      host: '127.0.0.1',
      port: 19311,
      dataDir: 'C:\\rt\\bmoe-data',
      modelsDir: 'C:\\models',
      preset: def16Preset,
      probe,
    });
    assert.equal(flagValue(res16.args, '--draft'), '4');
    assert.equal(res16.warnings.length, 0);

    // 2) spec_draft_n_max: 32 -> 8로 클램프 + 경고 기록
    const res32 = buildBmoeArgs({
      modelPath: 'C:\\models\\Gemma-4-26B-A4B-it.gguf',
      host: '127.0.0.1',
      port: 19312,
      dataDir: 'C:\\rt\\bmoe-data',
      modelsDir: 'C:\\models',
      preset: {
        ...defaultLlmPreset(),
        llm_engine: 'bmoe',
        speculative_mode: 'draft-mtp',
        specMtpEnabled: true,
        spec_draft_n_max: 32,
      },
      probe,
    });
    assert.equal(flagValue(res32.args, '--draft'), '8');
    assert.ok(res32.warnings.some((w) => w.includes('--draft') && w.includes('8')));

    // 3) input.specMtpDraftMax가 8을 넘어도 8 이하로 클램프
    const resHighInput = buildBmoeArgs({
      modelPath: 'C:\\models\\Gemma-4-26B-A4B-it.gguf',
      specMtpEnabled: true,
      specMtpDraftMax: 16,
      host: '127.0.0.1',
      port: 19313,
      dataDir: 'C:\\rt\\bmoe-data',
      modelsDir: 'C:\\models',
      preset: def16Preset,
      probe,
    });
    assert.equal(flagValue(resHighInput.args, '--draft'), '8');

    // 4) draft-model 모드 -> --drafter, --drafter-file, --drafter-on-devices, --draft(<=8), --mtp-p-min
    const drafterPath = 'C:\\models\\draft_mtp\\draft-gemma-1b.gguf';
    const drafterRes = buildBmoeArgs({
      modelPath: 'C:\\models\\Gemma-4-26B-A4B-it.gguf',
      draftModelPath: drafterPath,
      specMtpEnabled: false,
      cudaAvailable: true,
      host: '127.0.0.1',
      port: 19314,
      dataDir: 'C:\\rt\\bmoe-data',
      modelsDir: 'C:\\models',
      preset: {
        ...defaultLlmPreset(),
        llm_engine: 'bmoe',
        speculative_mode: 'draft-model',
        specMtpEnabled: false,
        spec_draft_n_max: 24,
        spec_draft_p_min: 0.6,
      },
      probe,
    });
    assert.equal(drafterRes.args.includes('--drafter'), true);
    assert.equal(flagValue(drafterRes.args, '--drafter-file'), drafterPath);
    assert.equal(drafterRes.args.includes('--drafter-on-devices'), true);
    assert.equal(flagValue(drafterRes.args, '--draft'), '8');
    assert.equal(flagValue(drafterRes.args, '--mtp-p-min'), '0.6');
    assert.equal(drafterRes.args.includes('--mtp'), false);
  });

  it('gemma4-assistant 등 보조 MTP/드래프트 GGUF가 llm 폴더에 있어도 scanModels에서 draft_mtp로 자동 분류된다', () => {
    const tmp = mkdtempSync(path.join(os.tmpdir(), 'rona-mtp-scan-'));
    try {
      const llmDir = path.join(tmp, 'llm');
      mkdirSync(llmDir, { recursive: true });

      // 메인 MoE LLM (내장 MTP 1레이어 < 전체 42블록 -> 메인 llm 유지)
      const mainPath = path.join(llmDir, 'Gemma-4-26B-A4B-it-Q4_K_M.gguf');
      writeFileSync(
        mainPath,
        makeSyntheticGguf([
          { key: 'general.architecture', type: 'string', value: 'gemma4' },
          { key: 'gemma4.expert_count', type: 'u32', value: 128 },
          { key: 'gemma4.expert_used_count', type: 'u32', value: 8 },
          { key: 'gemma4.block_count', type: 'u32', value: 42 },
          { key: 'gemma4.nextn_predict_layers', type: 'u32', value: 1 },
        ])
      );

      // (a) general.architecture = gemma4-assistant (일반 파일명이어도 메타데이터로 감지)
      const assistantPath = path.join(llmDir, 'gemma-4-26B-A4B-companion.gguf');
      writeFileSync(
        assistantPath,
        makeSyntheticGguf([
          { key: 'general.architecture', type: 'string', value: 'gemma4-assistant' },
          { key: 'gemma4-assistant.block_count', type: 'u32', value: 4 },
        ])
      );

      // (b) <arch>.target_layers 키 존재
      const targetLayersPath = path.join(llmDir, 'qwen3-spec-head.gguf');
      writeFileSync(
        targetLayersPath,
        makeSyntheticGguf([
          { key: 'general.architecture', type: 'string', value: 'qwen3' },
          { key: 'qwen3.block_count', type: 'u32', value: 4 },
          { key: 'qwen3.target_layers', type: 'u32_array', value: [8, 16, 24, 32] },
        ])
      );

      // (c) block_count > 0 && nextn_predict_layers >= block_count
      const nextnOnlyPath = path.join(llmDir, 'standalone-nextn-head.gguf');
      writeFileSync(
        nextnOnlyPath,
        makeSyntheticGguf([
          { key: 'general.architecture', type: 'string', value: 'gemma4' },
          { key: 'gemma4.expert_count', type: 'u32', value: 128 },
          { key: 'gemma4.expert_used_count', type: 'u32', value: 8 },
          { key: 'gemma4.block_count', type: 'u32', value: 4 },
          { key: 'gemma4.nextn_predict_layers', type: 'u32', value: 4 },
        ])
      );

      // (d) 파일명 접두사 mtp- / dflash- / draft-
      const prefixPath = path.join(llmDir, 'mtp-gemma-4-26B-A4B-it.gguf');
      writeFileSync(prefixPath, Buffer.alloc(16, 1));

      assert.equal(inspectGgufMoeMetadata(mainPath).isDraftOrMtpCompanion, false);
      assert.equal(inspectGgufMoeMetadata(assistantPath).isDraftOrMtpCompanion, true);
      assert.equal(inspectGgufMoeMetadata(targetLayersPath).isDraftOrMtpCompanion, true);
      assert.equal(inspectGgufMoeMetadata(nextnOnlyPath).isDraftOrMtpCompanion, true);
      assert.equal(inspectGgufMoeMetadata(prefixPath).isDraftOrMtpCompanion, true);

      const cfg = {
        ...defaultConfig(tmp),
        comfyui_models_root: '',
        llm_dirs: [llmDir],
        draft_mtp_dirs: [llmDir], // 중복 스캔 시 seen 중복 제거 검증
      };
      const catalog = scanModels(cfg);

      const llmModels = catalog.models.filter((m) => m.category === 'llm');
      const draftModels = catalog.models.filter((m) => m.category === 'draft_mtp');

      assert.equal(llmModels.length, 1);
      assert.equal(llmModels[0].filename, 'Gemma-4-26B-A4B-it-Q4_K_M.gguf');

      const assistantEntry = draftModels.find((m) => m.filename === 'gemma-4-26B-A4B-companion.gguf');
      assert.ok(assistantEntry, 'gemma4-assistant GGUF는 draft_mtp로 분류되어야 함');
      assert.ok(assistantEntry.id.startsWith('draft_mtp:'));
      assert.equal(
        draftModels.filter((m) => m.filename === 'gemma-4-26B-A4B-companion.gguf').length,
        1,
        '동일 파일이 draft_mtp_dirs와 중복 등록되지 않아야 함'
      );
      assert.ok(draftModels.some((m) => m.filename === 'qwen3-spec-head.gguf'));
      assert.ok(draftModels.some((m) => m.filename === 'standalone-nextn-head.gguf'));
      assert.ok(draftModels.some((m) => m.filename === 'mtp-gemma-4-26B-A4B-it.gguf'));
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });

  describe('BigMoeOnEdge 외부 MTP 경로 연결 및 부팅 실패 단독 폴백 E2E 검증', () => {
    let tmpDir;
    let prevHome;
    let prevBmoeLogDir;
    let ctx;
    let server;
    let port;
    let moeEntry;
    let okMtpEntry;
    let failMtpPath;

    before(async () => {
      tmpDir = mkdtempSync(path.join(os.tmpdir(), 'rona-bmoe-mtp-e2e-'));
      prevHome = process.env.RONA_PC_SERVER_HOME;
      prevBmoeLogDir = process.env.MOCK_BMOE_LOG_DIR;
      process.env.RONA_PC_SERVER_HOME = tmpDir;
      process.env.MOCK_BMOE_LOG_DIR = tmpDir;

      const llmDir = path.join(tmpDir, 'models', 'llm');
      mkdirSync(llmDir, { recursive: true });
      writeFileSync(
        path.join(llmDir, 'Gemma-4-26B-A4B-Q4_K_M.gguf'),
        makeSyntheticGguf([
          { key: 'general.architecture', type: 'string', value: 'gemma4' },
          { key: 'gemma4.expert_count', type: 'u32', value: 128 },
          { key: 'gemma4.expert_used_count', type: 'u32', value: 8 },
          { key: 'gemma4.block_count', type: 'u32', value: 42 },
        ])
      );
      writeFileSync(
        path.join(llmDir, 'mtp-gemma-4-26B-A4B-it.gguf'),
        makeSyntheticGguf([
          { key: 'general.architecture', type: 'string', value: 'gemma4-assistant' },
          { key: 'gemma4-assistant.block_count', type: 'u32', value: 4 },
        ])
      );
      failMtpPath = path.join(llmDir, 'mtp-gemma-4-fail-mtp-assistant.gguf');
      writeFileSync(
        failMtpPath,
        makeSyntheticGguf([
          { key: 'general.architecture', type: 'string', value: 'gemma4-assistant' },
          { key: 'gemma4-assistant.block_count', type: 'u32', value: 4 },
        ])
      );

      ctx = await createContext({
        logger: () => {},
        configOverride: {
          host: '127.0.0.1',
          port: 0,
          auth_enabled: false,
          llm_dirs: [llmDir],
          runtime_dir: path.join(tmpDir, 'runtime'),
          outputs_dir: path.join(tmpDir, 'outputs'),
          llama_binary_path: process.execPath,
          llama_binary_prefix_args: [MOCK_LLAMA],
          bmoe_binary_path: process.execPath,
          bmoe_binary_prefix_args: [MOCK_BMOE],
        },
      });
      // CUDA 팩 및 충분한 VRAM(24GB) 상태를 시뮬레이션해 호스트 실 GPU(8GB) 상태와 무관하게 --mtp-head-on-devices 전달 경로를 검증
      ctx.gpu = {
        ...ctx.gpu,
        backend: 'cuda',
        deviceName: 'Mock RTX 4090 24GB',
        vramTotalMb: 24576,
        vramFreeMb: 20480,
        vramUsedMb: 4096,
      };
      ctx.refreshGpu = async () => ctx.gpu;
      ctx.runtime.backend = 'cuda';
      ctx.runtime.bmoeCudaPackReady = true;

      moeEntry = ctx.catalog.models.find((m) => m.category === 'llm');
      okMtpEntry = ctx.catalog.models.find(
        (m) => m.category === 'draft_mtp' && m.filename === 'mtp-gemma-4-26B-A4B-it.gguf'
      );

      server = createHttpServer(ctx);
      await new Promise((r) => server.listen(0, '127.0.0.1', r));
      port = server.address().port;
    });

    after(async () => {
      await ctx?.manager.unloadAll();
      await new Promise((r) => server?.close(r));
      if (prevHome === undefined) delete process.env.RONA_PC_SERVER_HOME;
      else process.env.RONA_PC_SERVER_HOME = prevHome;
      if (prevBmoeLogDir === undefined) delete process.env.MOCK_BMOE_LOG_DIR;
      else process.env.MOCK_BMOE_LOG_DIR = prevBmoeLogDir;
      rmSync(tmpDir, { recursive: true, force: true });
    });

    it('MoE 모델이 bmoe-server로 라우팅될 때 외부 MTP 인자(--mtp/--mtp-head/--mtp-head-on-devices/--draft)가 전달되고 실패 시 단독 폴백된다', async () => {
      assert.ok(moeEntry, '메인 MoE LLM이 스캔되어야 함');
      assert.ok(okMtpEntry, 'llm 폴더의 gemma4-assistant 파일이 draft_mtp로 자동 분류되어야 함');
      assert.equal(ctx.catalog.models.filter((m) => m.category === 'llm').length, 1);

      // 1) 정상 외부 MTP 연결 검증
      const saveOk = await req(port, 'PATCH', '/api/engine/settings', {
        body: {
          llmModelId: moeEntry.id,
          llm: {
            speculative_mode: 'draft-mtp',
            specMtpEnabled: true,
            specMtpModelPath: okMtpEntry.id,
            specMtpDraftMax: 4,
          },
        },
      });
      assert.equal(saveOk.status, 200, saveOk.text);

      const chatOk = await req(port, 'POST', '/v1/chat/completions', {
        body: { model: moeEntry.id, messages: [{ role: 'user', content: 'hi bmoe mtp' }], stream: false },
      });
      assert.equal(chatOk.status, 200, chatOk.text);
      const argsOk = JSON.parse(readFileSync(path.join(tmpDir, 'bmoe-args.json'), 'utf8'));
      assert.equal(argsOk.includes('--mtp'), true);
      assert.equal(flagValue(argsOk, '--mtp-head'), okMtpEntry.absolutePath);
      assert.equal(argsOk.includes('--mtp-head-on-devices'), true);
      assert.equal(flagValue(argsOk, '--draft'), '4');
      assert.equal(flagValue(argsOk, '--mtp-p-min'), '0.75');

      // 2) 부팅 실패하는 외부 MTP로 변경 시 캐시 키가 갱신되고, bmoe-server 단독 실행으로 1회 자동 폴백
      const saveFail = await req(port, 'PATCH', '/api/engine/settings', {
        body: {
          llmModelId: moeEntry.id,
          llm: {
            speculative_mode: 'draft-mtp',
            specMtpEnabled: true,
            specMtpModelPath: failMtpPath,
            specMtpDraftMax: 4,
          },
        },
      });
      assert.equal(saveFail.status, 200, saveFail.text);

      const chatFallback = await req(port, 'POST', '/v1/chat/completions', {
        body: { model: moeEntry.id, messages: [{ role: 'user', content: 'hi bmoe fallback' }], stream: false },
      });
      assert.equal(chatFallback.status, 200, chatFallback.text);
      const argsFallback = JSON.parse(readFileSync(path.join(tmpDir, 'bmoe-args.json'), 'utf8'));
      assert.equal(argsFallback.includes('--mtp'), false);
      assert.equal(argsFallback.includes('--mtp-head'), false);
      assert.equal(argsFallback.includes('--mtp-head-on-devices'), false);

      const st = await req(port, 'GET', '/api/status');
      assert.equal(st.status, 200);
      assert.equal(st.json.engine.llm.engineKind, 'bmoe');
      assert.ok(
        st.json.engine.llm.warnings.some((w) => w.includes('메인 모델 단독 실행으로 폴백')),
        `폴백 경고가 기록되어야 함: ${JSON.stringify(st.json.engine.llm.warnings)}`
      );
    });
  });
});
