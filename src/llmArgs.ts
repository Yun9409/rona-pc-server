import { applyLlmSafetyGuards, filterArgsByHelp, groupExtraArgs, pickFlag, type ArgGroup, type HelpProbe } from './flagGuard';
import type { LlmPreset } from './types';

export interface LlamaArgsInput {
  modelPath: string;
  draftModelPath?: string;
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

  // MTP / 투기적 디코딩
  if (p.speculative_mode === 'draft-mtp') {
    add(['--spec-type'], 'draft-mtp');
  }
  if (p.speculative_mode !== 'none') {
    if (input.draftModelPath) add(['--model-draft', '-md'], input.draftModelPath);
    add(['--spec-draft-n-max', '--draft-max', '--draft', '--draft-n'], p.spec_draft_n_max);
    add(['--spec-draft-p-min', '--draft-p-min'], p.spec_draft_p_min);
  }

  // 템플릿
  if (p.jinja) add(['--jinja']);
  else add(['--no-jinja']);
  if (p.enable_thinking === 'on' || p.enable_thinking === 'off') {
    add(['--chat-template-kwargs'], JSON.stringify({ enable_thinking: p.enable_thinking === 'on' }));
  }

  // 사용자 추가 인자
  for (const group of groupExtraArgs(p.extra_args)) g.push(group);

  const filtered = filterArgsByHelp(g, probe);
  const args = filtered.args;
  const droppedFlags = [...unsupported, ...filtered.droppedFlags];
  if (droppedFlags.length > 0) {
    warnings.push(`현재 llama-server가 지원하지 않아 제외한 옵션: ${[...new Set(droppedFlags)].join(', ')}`);
  }
  return { args, warnings, droppedFlags, preset: p };
}

/** 요청별 샘플링 값 병합 (요청 > 프리셋) */
export function mergeSamplingBody(body: Record<string, unknown>, preset: LlmPreset): Record<string, unknown> {
  const out: Record<string, unknown> = { ...body };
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
  if (preset.enable_thinking !== 'auto' && out.chat_template_kwargs === undefined) {
    out.chat_template_kwargs = { enable_thinking: preset.enable_thinking === 'on' };
  }
  return out;
}
