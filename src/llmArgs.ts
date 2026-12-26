import {
  applyLlmSafetyGuards,
  filterArgsByHelp,
  groupExtraArgs,
  pickFlag,
  probeLlamaMtpCapabilities,
  type ArgGroup,
  type HelpProbe,
} from './flagGuard';
import type { ActiveLlmEngineKind, LlmPreset } from './types';

export interface LlamaArgsInput {
  modelPath: string;
  draftModelPath?: string;
  specMtpEnabled?: boolean;
  specMtpModelPath?: string;
  specMtpDraftMax?: number;
  slotSaveDir?: string;
  host: string;
  port: number;
  preset: LlmPreset;
  probe: HelpProbe | null;
}

export interface LlamaArgsResult {
  args: string[];
  warnings: string[];
  droppedFlags: string[];
  preset: LlmPreset;
}

function flashAttnValueStyle(probe: HelpProbe | null): boolean {
  if (!probe || !probe.ok) return true;
  return /--flash-attn[^\n]*\[?\s*on\s*\|\s*off\s*\|\s*auto/i.test(probe.text) || /--flash-attn\s+\[on/i.test(probe.text);
}

export interface BmoeArgsInput {
  modelPath: string;
  draftModelPath?: string;
  specMtpEnabled?: boolean;
  specMtpModelPath?: string;
  specMtpDraftMax?: number;
  cudaAvailable?: boolean;
  host: string;
  port: number;
  dataDir: string;
  modelsDir: string;
  preset: LlmPreset;
  probe: HelpProbe | null;
  hostTotalRamMb?: number;
  modelSizeBytes?: number;
}

const BMOE_SUPPORTED_KV_TYPES = new Set([
  'f32',
  'f16',
  'bf16',
  'q8_0',
  'q4_0',
  'q4_1',
  'q5_0',
  'q5_1',
  'iq4_nl',
]);

/** BigMoeOnEdge (bmoe-server v0.59.0+) 실행 인자를 구성합니다. */
export function buildBmoeArgs(input: BmoeArgsInput): LlamaArgsResult {
  const p = input.preset;
  const probe = input.probe;
  const g: ArgGroup[] = [];
  const warnings: string[] = [];
  const unsupported: string[] = [];
  const add = (aliases: string[], ...values: Array<string | number>) => {
    const flag = pickFlag(probe, aliases);
    if (flag) g.push([flag, ...values.map(String)]);
    else unsupported.push(aliases[0]);
  };
  const extraGroups = groupExtraArgs(p.extra_args);
  const hasExtraBmoeFlag = (flags: string[]) =>
    extraGroups.some((grp) => {
      const f = (grp[0] || '').toLowerCase();
      return flags.some((t) => f === t.toLowerCase() || f.startsWith(`${t.toLowerCase()}=`));
    });

  if (p.bmoe_auto_plan !== false) add(['--auto']);
  else add(['--no-auto']);
  add(['--no-api-key']);
  g.push(['--host', input.host]);
  g.push(['--port', String(input.port)]);
  add(['--ctx-size', '-c'], p.ctx_size);
  g.push(['-m', input.modelPath]);
  if (input.dataDir) add(['--data-dir'], input.dataDir);
  if (input.modelsDir) add(['--models-dir'], input.modelsDir);
  if (probe?.ok && probe.flags.has('--chat-only')) add(['--chat-only']);
  if (p.threads > 0) add(['--threads', '-t'], p.threads);
  if (p.threads_batch > 0) add(['--threads-batch'], p.threads_batch);

  // KV 캐시 양자화 전달 복구 (미지원 타입은 q8_0으로 안전 폴백)
  if (
    (!probe || !probe.ok || probe.flags.has('--cache-type-k') || probe.flags.has('-ctk')) &&
    !hasExtraBmoeFlag(['--cache-type-k', '-ctk'])
  ) {
    if (BMOE_SUPPORTED_KV_TYPES.has(p.cache_type_k)) {
      add(['--cache-type-k', '-ctk'], p.cache_type_k);
    } else {
      add(['--cache-type-k', '-ctk'], 'q8_0');
      warnings.push(
        `BigMoeOnEdge가 K 캐시 양자화 '${p.cache_type_k}' 형식을 지원하지 않아 q8_0으로 대체했습니다.`
      );
    }
  }
  if (
    (!probe || !probe.ok || probe.flags.has('--cache-type-v') || probe.flags.has('-ctv')) &&
    !hasExtraBmoeFlag(['--cache-type-v', '-ctv'])
  ) {
    if (BMOE_SUPPORTED_KV_TYPES.has(p.cache_type_v)) {
      add(['--cache-type-v', '-ctv'], p.cache_type_v);
    } else {
      add(['--cache-type-v', '-ctv'], 'q8_0');
      warnings.push(
        `BigMoeOnEdge가 V 캐시 양자화 '${p.cache_type_v}' 형식을 지원하지 않아 q8_0으로 대체했습니다.`
      );
    }
  }

  // 전문가 고정 캐시 vs 자동 전문가 캐시 상한(--cache-ceil-mb) 보호
  const fixedCacheMb = typeof p.bmoe_cache_mb === 'number' && p.bmoe_cache_mb > 0 ? Math.round(p.bmoe_cache_mb) : 0;
  if (fixedCacheMb > 0) {
    if (!hasExtraBmoeFlag(['--cache-mb'])) {
      add(['--cache-mb'], fixedCacheMb);
    }
  } else if ((!probe || !probe.ok || probe.flags.has('--cache-ceil-mb')) && !hasExtraBmoeFlag(['--cache-ceil-mb'])) {
    const rawCeil =
      typeof p.bmoe_cache_ceil_mb === 'number' && Number.isFinite(p.bmoe_cache_ceil_mb)
        ? Math.round(p.bmoe_cache_ceil_mb)
        : 0;
    if (rawCeil > 0) {
      add(['--cache-ceil-mb'], rawCeil);
    } else if (rawCeil === 0 && typeof input.hostTotalRamMb === 'number' && input.hostTotalRamMb > 0) {
      const ratio = p.ctx_size >= 196608 ? 0.32 : p.ctx_size >= 65536 ? 0.40 : 0.50;
      const autoCeilMb = Math.max(3072, Math.floor(input.hostTotalRamMb * ratio));
      add(['--cache-ceil-mb'], autoCeilMb);
    }
  }

  // 프리필 마이크로배치 폭(--ubatch) 전달
  if (p.ubatch_size > 0 && (!probe || !probe.ok || probe.flags.has('--ubatch')) && !hasExtraBmoeFlag(['--ubatch'])) {
    add(['--ubatch'], Math.round(p.ubatch_size));
  }

  // 행 조회 테이블 SSD 직독(--row-stream)
  if (
    p.bmoe_row_stream === true &&
    (!probe || !probe.ok || probe.flags.has('--row-stream')) &&
    !hasExtraBmoeFlag(['--row-stream'])
  ) {
    add(['--row-stream']);
  }

  // bmoe_prefill_device === 'gpu' is treated as 'auto' (never pass unsupported '--prefill-device gpu')
  if (p.bmoe_prefill_device === 'cpu') {
    add(['--prefill-device'], 'cpu');
  }
  if (p.n_gpu_layers === 0) {
    add(['--devices'], 'cpu');
  }

  if (probe?.ok && probe.flags.has('--parent-pid') && !hasExtraBmoeFlag(['--parent-pid'])) {
    add(['--parent-pid'], process.pid);
  }
  const rawBmoeCtxCp =
    typeof p.bmoe_ctx_checkpoints === 'number' && Number.isFinite(p.bmoe_ctx_checkpoints)
      ? Math.min(64, Math.max(0, Math.round(p.bmoe_ctx_checkpoints)))
      : 16;
  if (rawBmoeCtxCp > 0 && probe?.ok && probe.flags.has('--ctx-checkpoints') && !hasExtraBmoeFlag(['--ctx-checkpoints'])) {
    add(['--ctx-checkpoints'], rawBmoeCtxCp);
  }

  // 투기적 디코딩 (MTP / 외부 드래프트 모델)
  const mtpEnabled =
    input.specMtpEnabled !== undefined
      ? Boolean(input.specMtpEnabled)
      : p.specMtpEnabled === true || p.speculative_mode === 'draft-mtp';
  const hasExplicitSpecMode = hasExtraBmoeFlag(['--mtp', '--drafter', '--ngram']);

  const addBmoeDraftWidth = (useMtpDefault: boolean) => {
    if (hasExtraBmoeFlag(['--draft'])) return;
    let clampedDraft: number;
    if (useMtpDefault && typeof input.specMtpDraftMax === 'number' && Number.isFinite(input.specMtpDraftMax)) {
      clampedDraft = Math.max(1, Math.min(8, Math.round(input.specMtpDraftMax)));
    } else if (useMtpDefault && p.spec_draft_n_max === 16) {
      const fallbackDraft =
        typeof p.specMtpDraftMax === 'number' && Number.isFinite(p.specMtpDraftMax)
          ? p.specMtpDraftMax
          : 4;
      clampedDraft = Math.max(1, Math.min(8, Math.round(fallbackDraft)));
    } else {
      const rawDraft =
        typeof p.spec_draft_n_max === 'number' && Number.isFinite(p.spec_draft_n_max)
          ? Math.round(p.spec_draft_n_max)
          : 4;
      clampedDraft = Math.max(1, Math.min(8, rawDraft));
      if (rawDraft > 8) {
        warnings.push(
          `BigMoeOnEdge의 --draft 최대값은 8이어서 설정값(${rawDraft})을 8로 제한했습니다.`
        );
      }
    }
    add(['--draft'], clampedDraft);
  };

  const addBmoePMin = () => {
    if (
      typeof p.spec_draft_p_min === 'number' &&
      Number.isFinite(p.spec_draft_p_min) &&
      p.spec_draft_p_min > 0 &&
      !hasExtraBmoeFlag(['--mtp-p-min'])
    ) {
      const clampedPMin = Math.max(0, Math.min(1, p.spec_draft_p_min));
      add(['--mtp-p-min'], clampedPMin);
    }
  };

  if (mtpEnabled) {
    if (!hasExplicitSpecMode) {
      add(['--mtp']);
    }
    const externalMtpPath = (input.specMtpModelPath || input.draftModelPath || '').trim();
    if (externalMtpPath) {
      if (!hasExtraBmoeFlag(['--mtp-head'])) {
        add(['--mtp-head'], externalMtpPath);
      }
      if (
        input.cudaAvailable === true &&
        p.n_gpu_layers !== 0 &&
        (!probe || !probe.ok || probe.flags.has('--mtp-head-on-devices')) &&
        !hasExtraBmoeFlag(['--mtp-head-on-devices', '--no-mtp-head-on-devices'])
      ) {
        add(['--mtp-head-on-devices']);
      }
    }
    addBmoeDraftWidth(true);
    addBmoePMin();
  } else if (p.speculative_mode === 'draft-model') {
    const drafterPath = (input.draftModelPath || '').trim();
    if (drafterPath) {
      if (!hasExplicitSpecMode) {
        add(['--drafter']);
      }
      if (!hasExtraBmoeFlag(['--drafter-file'])) {
        add(['--drafter-file'], drafterPath);
      }
      if (
        input.cudaAvailable === true &&
        p.n_gpu_layers !== 0 &&
        (!probe || !probe.ok || probe.flags.has('--drafter-on-devices')) &&
        !hasExtraBmoeFlag(['--drafter-on-devices', '--no-drafter-on-devices'])
      ) {
        add(['--drafter-on-devices']);
      }
      addBmoeDraftWidth(false);
      addBmoePMin();
    }
  }

  for (const group of extraGroups) {
    const flag = (group[0] || '').toLowerCase();
    if (flag === '--host' || flag === '--port' || flag === '-m' || flag === '--model') continue;
    g.push(group);
  }

  const filtered = filterArgsByHelp(g, probe);
  const droppedFlags = [...unsupported, ...filtered.droppedFlags];
  const uniqueDropped = [...new Set(droppedFlags)];
  if (uniqueDropped.length > 0) {
    warnings.push(`현재 bmoe-server가 지원하지 않아 제외한 옵션: ${uniqueDropped.join(', ')}`);
  }
  return { args: filtered.args, warnings, droppedFlags, preset: p };
}

/** llama-server 실행 인자를 만듭니다. 현재 바이너리가 지원하는 플래그만 남깁니다. */
export function buildLlamaArgs(input: LlamaArgsInput): LlamaArgsResult {
  const { preset: guarded, warnings } = applyLlmSafetyGuards(input.preset);
  const p = guarded;
  const probe = input.probe;
  const g: ArgGroup[] = [];
  const unsupported: string[] = [];
  const add = (aliases: string[], ...values: Array<string | number>) => {
    const flag = pickFlag(probe, aliases);
    if (flag) g.push([flag, ...values.map(String)]);
    else unsupported.push(aliases[0]);
  };
  const extraGroups = groupExtraArgs(p.extra_args);
  const hasExtraFlag = (flags: string[]) =>
    extraGroups.some((grp) => {
      const f = (grp[0] || '').toLowerCase();
      return flags.some((t) => f === t.toLowerCase() || f.startsWith(`${t.toLowerCase()}=`));
    });

  g.push(['-m', input.modelPath]);
  g.push(['--host', input.host]);
  g.push(['--port', String(input.port)]);
  add(['--no-webui']);

  // 오프로드 / 메모리 배치
  add(['--fit'], p.fit);
  if (p.fit === 'on') add(['--fitc', '--fit-ctx'], p.fit_ctx);
  if (typeof p.n_gpu_layers === 'number') add(['-ngl', '--gpu-layers', '--n-gpu-layers'], p.n_gpu_layers);
  if (p.cpu_moe) add(['--cpu-moe', '-cmoe']);
  else if (p.n_cpu_moe > 0) add(['--n-cpu-moe', '-ncmoe'], p.n_cpu_moe);
  if (
    typeof p.moe_cache_mb === 'number' &&
    p.moe_cache_mb > 0 &&
    (!probe || !probe.ok || probe.flags.has('--moe-cache-mib')) &&
    !hasExtraFlag(['--moe-cache-mib'])
  ) {
    add(['--moe-cache-mib'], Math.round(p.moe_cache_mb));
  }
  for (const ot of p.override_tensor) {
    if (ot.trim()) add(['--override-tensor', '-ot'], ot.trim());
  }
  if (!p.kv_offload) add(['--no-kv-offload', '-nkvo']);
  else add(['--kv-offload', '-kvo']);
  // 로딩 방식: 최신 빌드는 --load-mode, 이전 빌드는 --mmap / --no-mmap / --mlock
  const hasLoadMode = !probe || !probe.ok || probe.flags.has('--load-mode') || probe.flags.has('-lm');
  if (hasLoadMode) {
    add(['--load-mode', '-lm'], p.load_mode === 'no-mmap' ? 'none' : p.load_mode);
  } else if (p.load_mode === 'no-mmap') {
    add(['--no-mmap']);
  } else if (p.load_mode === 'mlock') {
    add(['--mlock']);
  } else {
    add(['--mmap']);
  }
  // SSD 지연 로딩(--lazy-mode): 명시 설정 또는 Qwen4 Engram(per_layer_token_embd) 자동 승격
  const hasEngramCpuOverride =
    Array.isArray(p.override_tensor) && p.override_tensor.some((s) => /per_layer_token_embd/i.test(s));
  const explicitLazyMode = p.lazy_mode === 'on' || p.lazy_mode === 'off';
  const effectiveLazyMode = explicitLazyMode ? p.lazy_mode : hasEngramCpuOverride ? 'on' : 'auto';
  if ((effectiveLazyMode === 'on' || effectiveLazyMode === 'off') && !hasExtraFlag(['--lazy-mode'])) {
    const canInjectLazyMode = explicitLazyMode
      ? !probe || !probe.ok || probe.flags.has('--lazy-mode')
      : Boolean(probe?.ok && probe.flags.has('--lazy-mode'));
    if (canInjectLazyMode) {
      add(['--lazy-mode'], effectiveLazyMode);
    }
  }
  add(['--split-mode', '-sm'], p.split_mode);
  add(['--main-gpu', '-mg'], p.main_gpu);

  // 어텐션 / KV 캐시
  const faFlag = pickFlag(probe, ['--flash-attn', '-fa']);
  if (faFlag) {
    if (flashAttnValueStyle(probe)) g.push([faFlag, p.flash_attn]);
    else if (p.flash_attn === 'on') g.push([faFlag]);
  }
  add(['--cache-type-k', '-ctk'], p.cache_type_k);
  add(['--cache-type-v', '-ctv'], p.cache_type_v);
  if (p.swa_full) add(['--swa-full']);

  // 컨텍스트 / 배치 / 스레드
  add(['--ctx-size', '-c'], p.ctx_size);
  add(['--batch-size', '-b'], p.batch_size);
  add(['--ubatch-size', '-ub'], p.ubatch_size);
  add(['--parallel', '-np'], p.parallel);
  if (p.threads > 0) add(['--threads', '-t'], p.threads);
  if (p.threads_batch > 0) add(['--threads-batch', '-tb'], p.threads_batch);
  if (p.prio !== 0) add(['--prio'], p.prio);

  // 부팅 가속 · 장문 컨텍스트 체크포인트 자동 축소 · NVMe KV 슬롯 캐시
  if (probe?.ok && probe.flags.has('--no-warmup') && !hasExtraFlag(['--no-warmup'])) {
    add(['--no-warmup']);
  }
  const autoLlamaCtxCp = p.ctx_size >= 262144 ? 4 : p.ctx_size >= 65536 ? 8 : 32;
  if (
    probe?.ok &&
    (probe.flags.has('--ctx-checkpoints') || probe.flags.has('-ctxcp')) &&
    !hasExtraFlag(['--ctx-checkpoints', '-ctxcp'])
  ) {
    add(['--ctx-checkpoints', '-ctxcp'], autoLlamaCtxCp);
  }
  if (
    input.slotSaveDir &&
    probe?.ok &&
    probe.flags.has('--slot-save-path') &&
    !hasExtraFlag(['--slot-save-path'])
  ) {
    add(['--slot-save-path'], input.slotSaveDir);
  }

  // MTP / 투기적 디코딩
  const mtpEnabled =
    input.specMtpEnabled !== undefined
      ? Boolean(input.specMtpEnabled)
      : p.specMtpEnabled === true || p.speculative_mode === 'draft-mtp';
  const mtpCaps = probeLlamaMtpCapabilities(probe);
  if (mtpEnabled) {
    if (mtpCaps.mtpSupported && mtpCaps.bestMtpSpecType) {
      if (!hasExtraFlag(['--spec-type'])) {
        add(['--spec-type'], mtpCaps.bestMtpSpecType);
      }
      const externalMtpPath = (input.specMtpModelPath || input.draftModelPath || '').trim();
      if (externalMtpPath && !hasExtraFlag(['--spec-draft-model', '--model-draft', '-md'])) {
        add(['--spec-draft-model', '--model-draft', '-md'], externalMtpPath);
      }
      const rawDraftMax =
        input.specMtpDraftMax !== undefined
          ? Math.max(1, Math.min(4, Math.round(input.specMtpDraftMax)))
          : p.specMtpEnabled && p.specMtpDraftMax !== undefined && p.spec_draft_n_max === 16
            ? Math.max(1, Math.min(4, Math.round(p.specMtpDraftMax)))
            : p.spec_draft_n_max;
      if (!hasExtraFlag(['--spec-draft-n-max', '--draft-max', '--draft', '--draft-n'])) {
        add(['--spec-draft-n-max', '--draft-max', '--draft', '--draft-n'], rawDraftMax);
      }
      if (!hasExtraFlag(['--spec-draft-p-min', '--draft-p-min'])) {
        add(['--spec-draft-p-min', '--draft-p-min'], p.spec_draft_p_min);
      }
    } else {
      warnings.push('현재 llama-server 바이너리가 MTP 추측 디코딩을 지원하지 않아 제외했습니다.');
    }
  } else if (p.speculative_mode !== 'none') {
    if (input.draftModelPath && !hasExtraFlag(['--spec-draft-model', '--model-draft', '-md'])) {
      add(['--spec-draft-model', '--model-draft', '-md'], input.draftModelPath);
    }
    if (!hasExtraFlag(['--spec-draft-n-max', '--draft-max', '--draft', '--draft-n'])) {
      add(['--spec-draft-n-max', '--draft-max', '--draft', '--draft-n'], p.spec_draft_n_max);
    }
    if (!hasExtraFlag(['--spec-draft-p-min', '--draft-p-min'])) {
      add(['--spec-draft-p-min', '--draft-p-min'], p.spec_draft_p_min);
    }
  }

  // 템플릿
  if (p.jinja) add(['--jinja']);
  else add(['--no-jinja']);
  if (p.enable_thinking === 'on' || p.enable_thinking === 'off') {
    add(['--chat-template-kwargs'], JSON.stringify({ enable_thinking: p.enable_thinking === 'on' }));
  }

  // 사용자 추가 인자 (PC CUDA 경로에서 Android Hexagon 전용 플래그 차단)
  const strippedHexagon: string[] = [];
  for (const group of extraGroups) {
    const flag = (group[0] || '').toLowerCase();
    const joined = group.join(' ').toLowerCase();
    const isHexagonOnly =
      flag.includes('hexagon') ||
      flag.includes('htp') ||
      ((flag === '--device' || flag === '-dev' || flag === '--backend') && /hexagon|htp|cdsp/.test(joined));
    if (isHexagonOnly) {
      strippedHexagon.push(group[0]);
      continue;
    }
    g.push(group);
  }

  const filtered = filterArgsByHelp(g, probe);
  const args = filtered.args;
  const droppedFlags = [...unsupported, ...filtered.droppedFlags, ...strippedHexagon];
  if (strippedHexagon.length > 0) {
    warnings.push(`PC CUDA 경로에서 Android Hexagon 전용 옵션을 제외했습니다: ${[...new Set(strippedHexagon)].join(', ')}`);
  }
  const nonHex = [...new Set([...unsupported, ...filtered.droppedFlags])];
  if (nonHex.length > 0) {
    warnings.push(`현재 llama-server가 지원하지 않아 제외한 옵션: ${nonHex.join(', ')}`);
  }
  return { args, warnings, droppedFlags, preset: p };
}

const INT32_MAX = 2147483647;
const UINT32_MAX = 4294967295;

function toFiniteNumber(value: unknown): number | null {
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  if (typeof value === 'string' && value.trim() !== '') {
    const parsed = Number(value);
    if (Number.isFinite(parsed)) return parsed;
  }
  return null;
}

/**
 * 최신 llama-server 스키마 제약(server-schema.cpp)에 맞춰 요청 본문의 샘플링·제어 필드를 정규화합니다.
 * - repeat_last_n / dry_penalty_last_n 등 음수 센티넬(-1 등)을 허용하지 않는 필드는 음수·비정상 값이면 제거해 서버 기본값을 사용합니다.
 */
export function sanitizeChatCompletionBody(
  body: Record<string, unknown>,
  preset?: Pick<LlmPreset, 'parallel'>
): Record<string, unknown> {
  const out: Record<string, unknown> = { ...body };

  const clampOrDropInt = (key: string, min: number, max: number) => {
    if (!(key in out)) return;
    if (out[key] === undefined || out[key] === null) {
      delete out[key];
      return;
    }
    const n = toFiniteNumber(out[key]);
    if (n === null || n < min) {
      delete out[key];
      return;
    }
    out[key] = Math.min(max, Math.round(n));
  };

  const clampOrDropFloat = (key: string, min: number, max: number) => {
    if (!(key in out)) return;
    if (out[key] === undefined || out[key] === null) {
      delete out[key];
      return;
    }
    const n = toFiniteNumber(out[key]);
    if (n === null || n < min) {
      delete out[key];
      return;
    }
    out[key] = Math.min(max, n);
  };

  // llama-server hard_limits(0, INT32_MAX): 음수 센티넬(-1 등) 전송 시 400 오류 발생
  clampOrDropInt('repeat_last_n', 0, INT32_MAX);
  clampOrDropInt('dry_penalty_last_n', 0, INT32_MAX);
  clampOrDropInt('dry_allowed_length', 0, INT32_MAX);
  clampOrDropInt('min_keep', 0, INT32_MAX);
  clampOrDropInt('n_indent', 0, INT32_MAX);
  clampOrDropInt('n_discard', 0, INT32_MAX);
  clampOrDropInt('n_cache_reuse', 0, INT32_MAX);

  // hard_limits(1, n_parallel)
  const maxParallel = Math.max(1, Math.round(preset?.parallel ?? 1));
  clampOrDropInt('n_cmpl', 1, maxParallel);
  clampOrDropInt('n', 1, maxParallel);

  // hard_limits(0.0, 0.99)
  clampOrDropFloat('adaptive_decay', 0, 0.99);

  // 구형 reasoning_budget 키는 reasoning_budget_tokens로 이관하고 삭제해 llama-server 400 오류 방지
  if ('reasoning_budget' in out) {
    if (out.reasoning_budget_tokens === undefined || out.reasoning_budget_tokens === null) {
      out.reasoning_budget_tokens = out.reasoning_budget;
    }
    delete out.reasoning_budget;
  }

  // hard_limits(-1, INT32_MAX)
  clampOrDropInt('n_predict', -1, INT32_MAX);
  clampOrDropInt('n_keep', -1, INT32_MAX);
  clampOrDropInt('reasoning_budget_tokens', -1, INT32_MAX);
  clampOrDropInt('sse_ping_interval', -1, INT32_MAX);
  clampOrDropInt('t_max_predict_ms', -1, INT32_MAX);

  // OpenAI 호환 max_tokens / max_completion_tokens: 0 이하(-1 포함)는 제거해 무제한 기본값 유지
  clampOrDropInt('max_tokens', 1, INT32_MAX);
  clampOrDropInt('max_completion_tokens', 1, INT32_MAX);

  // 기타 샘플링 필드 범위 검증 (음수 센티넬 방어)
  clampOrDropInt('top_k', 0, INT32_MAX);
  clampOrDropFloat('top_p', 0, 1);
  clampOrDropFloat('min_p', 0, 1);
  clampOrDropFloat('xtc_probability', 0, 1);
  clampOrDropFloat('xtc_threshold', 0, 1);
  clampOrDropFloat('temperature', 0, 100);
  clampOrDropFloat('repeat_penalty', 0, 100);
  clampOrDropFloat('repetition_penalty', 0, 100);
  clampOrDropFloat('dynatemp_range', 0, 100);
  clampOrDropFloat('dry_multiplier', 0, 100);
  clampOrDropInt('mirostat', 0, 2);
  clampOrDropInt('seed', -1, UINT32_MAX);

  // dry_sequence_breakers는 빈 배열이면 llama-server가 400 반환
  if ('dry_sequence_breakers' in out) {
    const breakers = out.dry_sequence_breakers;
    if (!Array.isArray(breakers) || breakers.length === 0) delete out.dry_sequence_breakers;
  }

  return out;
}

/** 요청별 샘플링 값 병합 (요청 > 프리셋) + llama-server 스키마 정규화 */
export function mergeSamplingBody(
  body: Record<string, unknown>,
  preset: LlmPreset,
  opts?: { engineKind?: ActiveLlmEngineKind }
): Record<string, unknown> {
  const out = sanitizeChatCompletionBody(body, preset);
  const fill = (key: string, value: unknown) => {
    if (out[key] === undefined || out[key] === null) out[key] = value;
  };
  fill('temperature', preset.temperature);
  fill('top_p', preset.top_p);
  fill('top_k', preset.top_k);
  fill('min_p', preset.min_p);
  fill('repeat_penalty', preset.repeat_penalty);
  fill('presence_penalty', preset.presence_penalty);
  fill('frequency_penalty', preset.frequency_penalty);
  if (preset.seed >= 0) fill('seed', preset.seed);
  if (preset.max_tokens > 0 && out.max_tokens === undefined && out.max_completion_tokens === undefined) {
    out.max_tokens = preset.max_tokens;
  }
  if (preset.enable_thinking === 'off') {
    if (out.chat_template_kwargs === undefined) {
      out.chat_template_kwargs = { enable_thinking: false };
    }
    if (out.reasoning_budget_tokens === undefined || out.reasoning_budget_tokens === null) {
      out.reasoning_budget_tokens = 0;
    }
  } else if (preset.enable_thinking === 'on' && out.chat_template_kwargs === undefined) {
    out.chat_template_kwargs = { enable_thinking: true };
  }
  if (opts?.engineKind === 'llama' && out.cache_prompt === undefined) {
    out.cache_prompt = true;
  }
  if (opts?.engineKind === 'bmoe') {
    delete out.tools;
    delete out.tool_choice;
  } else if (opts?.engineKind === 'llama') {
    if (!Array.isArray(out.tools) || out.tools.length === 0) {
      delete out.tools;
      delete out.tool_choice;
    }
  }
  return sanitizeChatCompletionBody(out, preset);
}
