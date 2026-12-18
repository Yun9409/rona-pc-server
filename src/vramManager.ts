import { execFile, spawn, type ChildProcess } from 'node:child_process';
import { createHash, randomBytes } from 'node:crypto';
import { EventEmitter } from 'node:events';
import { existsSync, linkSync, mkdirSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import http from 'node:http';
import net from 'node:net';
import path from 'node:path';
import { buildRuntimeEnv, type RuntimeInfo } from './cudaRuntime';
import { probeSupportedFlags } from './flagGuard';
import { buildLlamaArgs } from './llmArgs';
import { resolveModelRef } from './modelScanner';
import { buildSdArgs } from './sdArgs';
import { resolveAutoSdTokenizer } from './sdTokenizer';
import {
  SD_STAGE_LABELS,
  type EngineState,
  type LlmPreset,
  type ModelCatalog,
  type ModelEntry,
  type PresetStore,
  type SdGenerateRequest,
  type SdJob,
  type SdJobStage,
  type SdPreset,
  type ServerConfig,
} from './types';
import { defaultSdPreset, sanitizeSdPreset } from './config';

export class HttpError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

export const STATE_LABELS: Record<EngineState, string> = {
  IDLE: '대기 중',
  LLM_LOADING: 'LLM 로드 중',
  LLM_READY: 'LLM 준비됨',
  LLM_GENERATING: 'LLM 응답 중',
  SD_LOADING: '이미지 모델 로드 중',
  SD_GENERATING: '이미지 생성 중',
  UNLOADING: '메모리 정리 중',
};

export interface ManagerDeps {
  getConfig(): ServerConfig;
  getCatalog(): ModelCatalog;
  getPresets(): PresetStore;
  getRuntime(): RuntimeInfo;
  log?(message: string): void;
}

interface ManagedProc {
  kind: 'llm' | 'sd';
  child: ChildProcess;
  pid: number;
  port: number;
  key: string;
  modelId: string;
  modelName: string;
  startedAt: number;
  logs: string[];
  exited: boolean;
  exitPromise: Promise<void>;
  lineListeners: Set<(line: string) => void>;
}

interface JobRecord {
  job: SdJob;
  req: SdGenerateRequest;
  ac: AbortController;
  cancelled: boolean;
  model: ModelEntry;
  vae: ModelEntry | null;
  clipL: ModelEntry | null;
  clipG: ModelEntry | null;
  t5xxl: ModelEntry | null;
  llmEncoder: ModelEntry | null;
  tokenizer: ModelEntry | null;
  loras: Array<{ entry: ModelEntry; weight: number }>;
  imagePath: string | null;
}

const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));

function findFreePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.once('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address();
      const port = typeof addr === 'object' && addr ? addr.port : 0;
      srv.close(() => resolve(port));
    });
  });
}

function httpRequest(opts: {
  port: number;
  method: string;
  path: string;
  body?: unknown;
  signal?: AbortSignal;
  timeoutMs?: number;
}): Promise<{ status: number; text: string }> {
  return new Promise((resolve, reject) => {
    if (opts.signal?.aborted) {
      reject(new DOMException('Aborted', 'AbortError'));
      return;
    }
    const payload = opts.body === undefined ? undefined : Buffer.from(JSON.stringify(opts.body));
    const req = http.request(
      {
        host: '127.0.0.1',
        port: opts.port,
        method: opts.method,
        path: opts.path,
        agent: false,
        headers: payload ? { 'Content-Type': 'application/json', 'Content-Length': payload.length } : {},
        ...(opts.timeoutMs !== undefined ? { timeout: opts.timeoutMs } : {}),
      },
      (res) => {
        const chunks: Buffer[] = [];
        res.on('data', (c: Buffer) => chunks.push(c));
        res.on('end', () => resolve({ status: res.statusCode || 0, text: Buffer.concat(chunks).toString('utf8') }));
        res.on('error', reject);
      }
    );
    req.setTimeout(opts.timeoutMs ?? 0);
    const onAbort = () => req.destroy(new DOMException('Aborted', 'AbortError'));
    opts.signal?.addEventListener('abort', onAbort, { once: true });
    req.on('timeout', () => req.destroy(new Error('요청 시간이 초과되었습니다.')));
    req.on('error', (err) => {
      opts.signal?.removeEventListener('abort', onAbort);
      reject(err);
    });
    req.on('close', () => opts.signal?.removeEventListener('abort', onAbort));
    if (payload) req.write(payload);
    req.end();
  });
}

function tcpReady(port: number): Promise<boolean> {
  return new Promise((resolve) => {
    const s = net.connect({ host: '127.0.0.1', port });
    s.once('connect', () => {
      s.destroy();
      resolve(true);
    });
    s.once('error', () => resolve(false));
    s.setTimeout(1500, () => {
      s.destroy();
      resolve(false);
    });
  });
}

export class VramManager extends EventEmitter {
  state: EngineState = 'IDLE';
  private mutexTail: Promise<void> = Promise.resolve();
  private llm: ManagedProc | null = null;
  private sd: ManagedProc | null = null;
  private sdTimer: NodeJS.Timeout | null = null;
  private sdResidentUntil = 0;
  private idleTimer: NodeJS.Timeout | null = null;
  private idleDeadline = 0;
  private current: { kind: 'llm' | 'sd'; abort: () => void } | null = null;
  private activeRequests = 0;
  private lastLlmWarnings: string[] = [];
  private lastSdWarnings: string[] = [];
  readonly jobs = new Map<string, JobRecord>();

  constructor(private deps: ManagerDeps) {
    super();
  }

  // ───────────── 기본 유틸 ─────────────

  private log(msg: string) {
    this.deps.log?.(msg);
  }

  private setState(next: EngineState) {
    if (this.state === next) return;
    this.state = next;
    this.emit('state', next);
    this.log(`상태: ${next} (${STATE_LABELS[next]})`);
  }

  private acquire(): Promise<() => void> {
    let release!: () => void;
    const next = new Promise<void>((r) => {
      release = r;
    });
    const prev = this.mutexTail;
    this.mutexTail = prev.then(() => next);
    return prev.then(() => release);
  }

  private spawnManaged(opts: {
    kind: 'llm' | 'sd';
    binary: string;
    prefixArgs: string[];
    args: string[];
    env: NodeJS.ProcessEnv;
    port: number;
    key: string;
    modelId: string;
    modelName: string;
  }): ManagedProc {
    const child = spawn(opts.binary, [...opts.prefixArgs, ...opts.args], {
      env: opts.env,
      windowsHide: true,
      stdio: ['ignore', 'pipe', 'pipe'],
      cwd: path.dirname(opts.binary),
    });
    let resolveExit!: () => void;
    const exitPromise = new Promise<void>((r) => {
      resolveExit = r;
    });
    const proc: ManagedProc = {
      kind: opts.kind,
      child,
      pid: child.pid || 0,
      port: opts.port,
      key: opts.key,
      modelId: opts.modelId,
      modelName: opts.modelName,
      startedAt: Date.now(),
      logs: [],
      exited: false,
      exitPromise,
      lineListeners: new Set(),
    };
    const onData = (buf: Buffer) => {
      for (const line of buf.toString('utf8').split(/[\r\n]+/)) {
        const t = line.trim();
        if (!t) continue;
        proc.logs.push(t);
        if (proc.logs.length > 300) proc.logs.shift();
        for (const l of proc.lineListeners) l(t);
      }
    };
    child.stdout?.on('data', onData);
    child.stderr?.on('data', onData);
    child.once('error', (err) => {
      proc.logs.push(`프로세스 오류: ${err.message}`);
      if (!proc.exited) {
        proc.exited = true;
        resolveExit();
      }
    });
    child.once('exit', () => {
      proc.exited = true;
      resolveExit();
    });
    return proc;
  }

  private async stopProc(proc: ManagedProc | null): Promise<void> {
    if (!proc || proc.exited) return;
    const waitExit = async (ms: number) => {
      await Promise.race([proc.exitPromise, sleep(ms)]);
      return proc.exited;
    };
    if (process.platform === 'win32' && proc.pid) {
      await new Promise<void>((resolve) => {
        execFile('taskkill', ['/PID', String(proc.pid), '/T', '/F'], { windowsHide: true }, () => resolve());
      });
      if (await waitExit(3000)) return;
      try {
        proc.child.kill();
      } catch {
        /* 이미 종료됨 */
      }
      await waitExit(5000);
      return;
    }
    try {
      proc.child.kill('SIGTERM');
    } catch {
      /* 이미 종료됨 */
    }
    if (await waitExit(3000)) return;
    try {
      proc.child.kill('SIGKILL');
    } catch {
      /* 이미 종료됨 */
    }
    await waitExit(5000);
  }

  private tail(proc: ManagedProc, n = 8): string {
    return proc.logs.slice(-n).join('\n');
  }

  private async waitReady(
    proc: ManagedProc,
    check: () => Promise<boolean>,
    timeoutMs: number,
    signal: AbortSignal,
    label: string
  ): Promise<void> {
    const start = Date.now();
    for (;;) {
      if (signal.aborted) throw new DOMException('Aborted', 'AbortError');
      if (proc.exited) throw new Error(`${label} 프로세스가 시작 중 종료되었습니다.\n${this.tail(proc)}`);
      if (await check()) return;
      if (Date.now() - start > timeoutMs) throw new Error(`${label} 로드 시간이 초과되었습니다.`);
      await sleep(250);
    }
  }

  private llmBinary(): { binary: string; prefix: string[]; env: NodeJS.ProcessEnv } {
    const cfg = this.deps.getConfig();
    const rt = this.deps.getRuntime();
    const binary = cfg.llama_binary_path || rt.llamaServerPath;
    if (!binary || !existsSync(binary)) {
      throw new HttpError(503, 'llama-server를 찾을 수 없습니다. 설정 화면에서 [런타임 준비]를 먼저 실행해 주세요.');
    }
    return { binary, prefix: cfg.llama_binary_prefix_args, env: buildRuntimeEnv(process.env, rt, binary) };
  }

  private sdBinary(): { binary: string; prefix: string[]; env: NodeJS.ProcessEnv } {
    const cfg = this.deps.getConfig();
    const rt = this.deps.getRuntime();
    const binary = cfg.sd_binary_path || rt.sdServerPath;
    if (!binary || !existsSync(binary)) {
      throw new HttpError(503, 'sd-server를 찾을 수 없습니다. 설정 화면에서 [런타임 준비]를 먼저 실행해 주세요.');
    }
    return { binary, prefix: cfg.sd_binary_prefix_args, env: buildRuntimeEnv(process.env, rt, binary) };
  }

  // ───────────── LLM ─────────────

  resolveLlmModel(ref?: string | null): ModelEntry {
    const catalog = this.deps.getCatalog();
    if (ref && ref.trim()) {
      const hit = resolveModelRef(catalog, ref, ['llm']);
      if (!hit) throw new HttpError(404, `LLM 모델을 찾을 수 없습니다: ${ref}`);
      return hit;
    }
    if (this.llm && !this.llm.exited) {
      const resident = catalog.models.find((m) => m.id === this.llm?.modelId);
      if (resident) return resident;
    }
    const first = catalog.models.find((m) => m.category === 'llm');
    if (!first) throw new HttpError(404, '사용할 수 있는 LLM 모델이 없습니다. 모델 폴더를 설정해 주세요.');
    return first;
  }

  llmPresetFor(model: ModelEntry): LlmPreset {
    const store = this.deps.getPresets();
    return store.llm[model.id] ?? store.llm_default;
  }

  private clearIdleTimer() {
    if (this.idleTimer) clearTimeout(this.idleTimer);
    this.idleTimer = null;
    this.idleDeadline = 0;
  }

  private scheduleIdle() {
    this.clearIdleTimer();
    const sec = this.deps.getConfig().llm_idle_timeout_sec;
    if (sec < 0 || !this.llm) return;
    const ms = sec * 1000;
    this.idleDeadline = Date.now() + ms;
    this.idleTimer = setTimeout(() => void this.idleUnload(), ms);
  }

  /** 설정 변경 후 남은 대기 시간을 다시 계산합니다. */
  rescheduleIdle() {
    if (this.llm && this.state === 'LLM_READY') this.scheduleIdle();
  }

  private async idleUnload() {
    const release = await this.acquire();
    try {
      if (!this.llm || this.state !== 'LLM_READY') return;
      const remain = this.idleDeadline - Date.now();
      if (remain > 50) {
        this.idleTimer = setTimeout(() => void this.idleUnload(), remain);
        return;
      }
      this.setState('UNLOADING');
      const proc = this.llm;
      this.llm = null;
      this.lastLlmWarnings = [];
      this.idleDeadline = 0;
      await this.stopProc(proc);
      this.setState('IDLE');
    } finally {
      release();
    }
  }

  private async ensureLlm(model: ModelEntry, preset: LlmPreset, signal: AbortSignal): Promise<{ port: number; preset: LlmPreset }> {
    const cfg = this.deps.getConfig();
    const catalog = this.deps.getCatalog();
    const { binary, prefix, env } = this.llmBinary();
    const probe = await probeSupportedFlags(binary, prefix, env);
    const draft =
      preset.speculative_mode !== 'none' && preset.draft_model_id
        ? resolveModelRef(catalog, preset.draft_model_id, ['draft_mtp', 'llm'])
        : null;
    if (preset.speculative_mode !== 'none' && preset.draft_model_id && !draft) {
      throw new HttpError(404, `드래프트/MTP 모델을 찾을 수 없습니다: ${preset.draft_model_id}`);
    }
    const probeArgs = buildLlamaArgs({
      modelPath: model.absolutePath,
      draftModelPath: draft?.absolutePath,
      host: '127.0.0.1',
      port: 0,
      preset,
      probe,
    });
    const key = createHash('sha1').update(JSON.stringify(probeArgs.args)).digest('hex');
    this.lastLlmWarnings = probeArgs.warnings;
    if (this.llm && !this.llm.exited && this.llm.key === key) {
      return { port: this.llm.port, preset: probeArgs.preset };
    }
    if (this.llm) {
      this.setState('UNLOADING');
      const old = this.llm;
      this.llm = null;
      await this.stopProc(old);
    }
    if (signal.aborted) throw new DOMException('Aborted', 'AbortError');
    this.setState('LLM_LOADING');
    const port = await findFreePort();
    const built = buildLlamaArgs({
      modelPath: model.absolutePath,
      draftModelPath: draft?.absolutePath,
      host: '127.0.0.1',
      port,
      preset,
      probe,
    });
    const proc = this.spawnManaged({
      kind: 'llm',
      binary,
      prefixArgs: prefix,
      args: built.args,
      env,
      port,
      key,
      modelId: model.id,
      modelName: model.displayName,
    });
    this.llm = proc;
    try {
      await this.waitReady(
        proc,
        async () => {
          try {
            const r = await httpRequest({ port, method: 'GET', path: '/health', timeoutMs: 3000 });
            return r.status === 200;
          } catch {
            return false;
          }
        },
        cfg.llm_load_timeout_sec * 1000,
        signal,
        'LLM'
      );
    } catch (err) {
      await this.stopProc(proc);
      if (this.llm === proc) this.llm = null;
      throw err;
    }
    return { port, preset: built.preset };
  }

  /** LLM 요청 실행: SD가 떠 있으면 먼저 종료하고, 모델이 바뀌면 재기동합니다. */
  async withLlm<T>(
    opts: { modelRef?: string | null; signal?: AbortSignal },
    fn: (ctx: { port: number; preset: LlmPreset; model: ModelEntry; signal: AbortSignal; warnings: string[] }) => Promise<T>
  ): Promise<T> {
    const model = this.resolveLlmModel(opts.modelRef);
    const ac = new AbortController();
    const onExternalAbort = () => ac.abort();
    if (opts.signal?.aborted) ac.abort();
    else opts.signal?.addEventListener('abort', onExternalAbort, { once: true });
    this.activeRequests += 1;
    const release = await this.acquire();
    try {
      if (ac.signal.aborted) throw new DOMException('Aborted', 'AbortError');
      this.current = { kind: 'llm', abort: () => ac.abort() };
      this.clearIdleTimer();
      if (this.sd) {
        this.clearSdTimer();
        this.setState('UNLOADING');
        const sdProc = this.sd;
        this.sd = null;
        await this.stopProc(sdProc);
      }
      const preset = this.llmPresetFor(model);
      const { port, preset: effective } = await this.ensureLlm(model, preset, ac.signal);
      this.setState('LLM_GENERATING');
      return await fn({ port, preset: effective, model, signal: ac.signal, warnings: this.lastLlmWarnings });
    } finally {
      this.current = null;
      this.activeRequests -= 1;
      opts.signal?.removeEventListener('abort', onExternalAbort);
      if (this.llm && !this.llm.exited) {
        this.setState('LLM_READY');
        this.scheduleIdle();
      } else {
        this.llm = null;
        this.lastLlmWarnings = [];
        this.setState('IDLE');
      }
      release();
    }
  }

  // ───────────── 이미지(SD) ─────────────

  private clearSdTimer() {
    if (this.sdTimer) clearTimeout(this.sdTimer);
    this.sdTimer = null;
    this.sdResidentUntil = 0;
  }

  private sdPresetFor(model: ModelEntry, override?: Partial<SdPreset>): SdPreset {
    const store = this.deps.getPresets();
    const base = store.sd[model.id] ?? store.sd_default ?? defaultSdPreset();
    return override ? sanitizeSdPreset({ ...base, ...override }, base) : base;
  }

  createSdJob(req: SdGenerateRequest): SdJob {
    if (!req || typeof req.prompt !== 'string' || !req.prompt.trim()) {
      throw new HttpError(400, '프롬프트가 비어 있습니다.');
    }
    const catalog = this.deps.getCatalog();
    const need = (ref: string | undefined, cats: Array<ModelEntry['category']>, label: string, required = false): ModelEntry | null => {
      if (!ref || !String(ref).trim()) {
        if (required) throw new HttpError(400, `${label}을(를) 선택해 주세요.`);
        return null;
      }
      const hit = resolveModelRef(catalog, ref, cats);
      if (!hit) throw new HttpError(404, `${label}을(를) 찾을 수 없습니다: ${ref}`);
      return hit;
    };
    const model = need(req.model, ['checkpoints', 'diffusion_models'], '이미지 모델', true) as ModelEntry;
    const vae = need(req.vae, ['vae'], 'VAE');
    const clipL = need(req.clip_l, ['text_encoders'], 'CLIP-L');
    const clipG = need(req.clip_g, ['text_encoders'], 'CLIP-G');
    const t5xxl = need(req.t5xxl, ['text_encoders'], 'T5-XXL');
    const llmEncoder = need(req.llm_encoder, ['text_encoders', 'llm'], 'LLM 인코더');
    const tokenizer = need(req.tokenizer, ['text_encoders'], 'Tokenizer');
    const loras: JobRecord['loras'] = [];
    for (const l of req.loras || []) {
      const ref = l.id || l.path || l.name;
      const entry = need(ref, ['loras'], 'LoRA');
      if (entry) loras.push({ entry, weight: typeof l.weight === 'number' && Number.isFinite(l.weight) ? l.weight : 1 });
    }

    const clampInt = (v: unknown, d: number, lo: number, hi: number) => {
      const n = Number(v);
      return Number.isFinite(n) ? Math.min(hi, Math.max(lo, Math.round(n))) : d;
    };
    const seedIn = Number(req.seed);
    const seed = Number.isFinite(seedIn) && seedIn >= 0 ? Math.floor(seedIn) : Math.floor(Math.random() * 2 ** 31);
    const id = `sd-${Date.now().toString(36)}-${randomBytes(3).toString('hex')}`;
    const job: SdJob = {
      id,
      status: 'queued',
      stage: 'queued',
      stageLabel: SD_STAGE_LABELS.queued,
      percent: 0,
      step: 0,
      totalSteps: clampInt(req.steps, 28, 1, 300),
      phase: SD_STAGE_LABELS.queued,
      createdAt: Date.now(),
      startedAt: null,
      finishedAt: null,
      elapsedMs: 0,
      error: null,
      seed,
      width: clampInt(req.width, 1024, 64, 4096),
      height: clampInt(req.height, 1024, 64, 4096),
      model: model.displayName,
      outputFile: null,
      warnings: [],
    };
    const rec: JobRecord = {
      job,
      req,
      ac: new AbortController(),
      cancelled: false,
      model,
      vae,
      clipL,
      clipG,
      t5xxl,
      llmEncoder,
      tokenizer,
      loras,
      imagePath: null,
    };
    this.jobs.set(id, rec);
    this.pruneJobs();
    void this.processSdJob(rec);
    return job;
  }

  private pruneJobs() {
    if (this.jobs.size <= 120) return;
    for (const [id, rec] of this.jobs) {
      if (this.jobs.size <= 100) break;
      if (rec.job.status === 'done' || rec.job.status === 'error' || rec.job.status === 'cancelled') this.jobs.delete(id);
    }
  }

  getJob(id: string): JobRecord | null {
    return this.jobs.get(id) ?? null;
  }

  private setStage(rec: JobRecord, stage: SdJobStage, percent?: number) {
    rec.job.stage = stage;
    rec.job.stageLabel = SD_STAGE_LABELS[stage];
    rec.job.phase = SD_STAGE_LABELS[stage];
    if (percent !== undefined) rec.job.percent = percent;
    if (rec.job.startedAt) rec.job.elapsedMs = Date.now() - rec.job.startedAt;
    this.emit('job', rec.job);
  }

  async cancelSdJob(id: string): Promise<SdJob | null> {
    const rec = this.jobs.get(id);
    if (!rec) return null;
    const st = rec.job.status;
    if (st === 'done' || st === 'error' || st === 'cancelled') return rec.job;
    rec.cancelled = true;
    rec.ac.abort();
    if (st === 'queued') {
      rec.job.status = 'cancelled';
      rec.job.finishedAt = Date.now();
      this.setStage(rec, 'cancelled', 0);
    }
    return rec.job;
  }

  private async prepareLoraDir(rec: JobRecord, workDir: string): Promise<{ dir: string | null; names: string[]; warnings: string[] }> {
    const warnings: string[] = [];
    if (rec.loras.length === 0) return { dir: null, names: [], warnings };
    const dir = path.join(workDir, 'lora-links', rec.job.id);
    mkdirSync(dir, { recursive: true });
    const names: string[] = [];
    const usedStems = new Set<string>();
    let linked = 0;
    for (const { entry } of rec.loras) {
      let stem = path.basename(entry.filename, path.extname(entry.filename));
      let n = 1;
      while (usedStems.has(stem.toLowerCase())) {
        n += 1;
        stem = `${path.basename(entry.filename, path.extname(entry.filename))}_${n}`;
      }
      usedStems.add(stem.toLowerCase());
      const dest = path.join(dir, `${stem}${path.extname(entry.filename)}`);
      let ok = false;
      try {
        symlinkSync(entry.absolutePath, dest, 'file');
        ok = true;
      } catch {
        try {
          linkSync(entry.absolutePath, dest);
          ok = true;
        } catch {
          ok = false;
        }
      }
      if (ok) {
        linked += 1;
        names.push(stem);
      } else {
        names.push('');
        warnings.push(`LoRA 연결에 실패했습니다: ${entry.filename}`);
      }
    }
    if (linked === 0) {
      // 링크 생성이 불가능한 환경: 첫 LoRA가 있는 폴더를 그대로 사용 (복사 없음)
      const first = rec.loras[0].entry;
      const sameDir = rec.loras.map((l) => path.dirname(l.entry.absolutePath) === path.dirname(first.absolutePath));
      rmSync(dir, { recursive: true, force: true });
      rec.loras.forEach((l, i) => {
        names[i] = sameDir[i] ? path.basename(l.entry.filename, path.extname(l.entry.filename)) : '';
      });
      if (sameDir.some((s) => !s)) warnings.push('서로 다른 폴더의 LoRA 일부는 연결할 수 없어 제외했습니다.');
      return { dir: path.dirname(first.absolutePath), names, warnings };
    }
    return { dir, names, warnings };
  }

  private parseSdProgress(rec: JobRecord, line: string) {
    const m = line.match(/(\d+)\s*\/\s*(\d+)\s*-\s*[\d.]+\s*(?:s\/it|it\/s)/);
    if (!m) return;
    const step = Number(m[1]);
    const total = Number(m[2]);
    if (!(total > 0)) return;
    rec.job.step = step;
    rec.job.totalSteps = total;
    rec.job.percent = Math.max(rec.job.percent, 25 + Math.round((step / total) * 70));
    rec.job.phase = `샘플링 중 (${step}/${total})`;
    if (rec.job.startedAt) rec.job.elapsedMs = Date.now() - rec.job.startedAt;
    this.emit('job', rec.job);
  }

  private async processSdJob(rec: JobRecord): Promise<void> {
    const release = await this.acquire();
    const job = rec.job;
    const cfg = this.deps.getConfig();
    if (rec.cancelled) {
      // 대기 중 취소된 작업은 엔진을 건드리지 않고 건너뜁니다.
      if (job.status !== 'cancelled') {
        job.status = 'cancelled';
        job.finishedAt = Date.now();
        this.setStage(rec, 'cancelled', 0);
      }
      release();
      return;
    }
    let loraWorkDir: string | null = null;
    let succeeded = false;
    let outcome: 'done' | 'error' | 'cancelled' = 'done';
    try {
      this.current = { kind: 'sd', abort: () => rec.ac.abort() };
      job.status = 'running';
      job.startedAt = Date.now();
      const signal = rec.ac.signal;

      // 1) LLM 종료(VRAM 반환 확인)
      if (this.llm) {
        this.setStage(rec, 'unloading_llm', 3);
        this.clearIdleTimer();
        this.setState('UNLOADING');
        const proc = this.llm;
        this.llm = null;
        this.lastLlmWarnings = [];
        await this.stopProc(proc);
      }
      if (signal.aborted) throw new DOMException('Aborted', 'AbortError');

      // 2) sd-server 준비
      const { binary, prefix, env } = this.sdBinary();
      const probe = await probeSupportedFlags(binary, prefix, env);
      const preset = this.sdPresetFor(rec.model, rec.req.sd);
      let tokenizerPath = rec.tokenizer?.absolutePath;
      if (!tokenizerPath) {
        const autoTok = await resolveAutoSdTokenizer({
          model: rec.model,
          llmEncoder: rec.llmEncoder,
          catalog: this.deps.getCatalog(),
          runtimeDir: cfg.runtime_dir,
          extraArgs: preset.extra_args,
          signal,
          log: (m) => this.log(m),
        });
        if (autoTok.path) tokenizerPath = autoTok.path;
        if (autoTok.warning) job.warnings.push(autoTok.warning);
      }
      loraWorkDir = cfg.runtime_dir;
      const lora = await this.prepareLoraDir(rec, loraWorkDir);
      job.warnings.push(...lora.warnings);
      const isCheckpoint = rec.model.category === 'checkpoints';
      const argInput = {
        host: '127.0.0.1',
        port: 0,
        checkpointPath: isCheckpoint ? rec.model.absolutePath : undefined,
        diffusionModelPath: isCheckpoint ? undefined : rec.model.absolutePath,
        vaePath: rec.vae?.absolutePath,
        clipLPath: rec.clipL?.absolutePath,
        clipGPath: rec.clipG?.absolutePath,
        t5xxlPath: rec.t5xxl?.absolutePath,
        llmEncoderPath: rec.llmEncoder?.absolutePath,
        tokenizerPath,
        loraDir: lora.dir || undefined,
        preset,
        probe,
      };
      const keyArgs = buildSdArgs(argInput);
      const key = createHash('sha1').update(JSON.stringify(keyArgs.args)).digest('hex');
      this.lastSdWarnings = keyArgs.warnings;
      job.warnings.push(...keyArgs.warnings);

      if (this.sd && !this.sd.exited && this.sd.key === key) {
        this.clearSdTimer();
      } else {
        if (this.sd) {
          this.clearSdTimer();
          this.setState('UNLOADING');
          const old = this.sd;
          this.sd = null;
          await this.stopProc(old);
        }
        this.setStage(rec, 'loading_sd', 10);
        this.setState('SD_LOADING');
        const port = await findFreePort();
        const built = buildSdArgs({ ...argInput, port });
        const proc = this.spawnManaged({
          kind: 'sd',
          binary,
          prefixArgs: prefix,
          args: built.args,
          env,
          port,
          key,
          modelId: rec.model.id,
          modelName: rec.model.displayName,
        });
        this.sd = proc;
        try {
          await this.waitReady(proc, () => tcpReady(port), cfg.sd_load_timeout_sec * 1000, signal, '이미지 모델');
        } catch (err) {
          await this.stopProc(proc);
          if (this.sd === proc) this.sd = null;
          throw err;
        }
      }
      const sdProc = this.sd as ManagedProc;
      if (signal.aborted) throw new DOMException('Aborted', 'AbortError');

      // 3) 생성
      this.setStage(rec, 'generating', 25);
      this.setState('SD_GENERATING');
      const onLine = (line: string) => this.parseSdProgress(rec, line);
      sdProc.lineListeners.add(onLine);
      let body: Record<string, unknown>;
      try {
        const loraTags = rec.loras
          .map((l, i) => (lora.names[i] ? `<lora:${lora.names[i]}:${l.weight}>` : ''))
          .filter(Boolean)
          .join(' ');
        const prompt = loraTags ? `${rec.req.prompt.trim()} ${loraTags}` : rec.req.prompt.trim();
        body = {
          prompt,
          negative_prompt: rec.req.negative_prompt || '',
          width: job.width,
          height: job.height,
          steps: job.totalSteps,
          cfg_scale: typeof rec.req.cfg_scale === 'number' ? rec.req.cfg_scale : 6.5,
          seed: job.seed,
          batch_size: 1,
        };
        if (rec.req.sampler) body.sampler_name = rec.req.sampler;
        if (rec.req.scheduler) body.scheduler = rec.req.scheduler;
        if (typeof rec.req.clip_skip === 'number' && rec.req.clip_skip > 0) body.clip_skip = rec.req.clip_skip;
        let endpoint = '/sdapi/v1/txt2img';
        if (rec.req.init_image) {
          endpoint = '/sdapi/v1/img2img';
          body.init_images = [String(rec.req.init_image).replace(/^data:image\/[a-z]+;base64,/i, '')];
          body.denoising_strength = typeof rec.req.denoising_strength === 'number' ? rec.req.denoising_strength : 0.65;
        }
        const res = await httpRequest({ port: sdProc.port, method: 'POST', path: endpoint, body, signal });
        if (res.status < 200 || res.status >= 300) {
          const errDetail = sdProc.logs
            .slice(-20)
            .filter((l) => /\[E\]/i.test(l) && !/generate failed:/i.test(l))
            .pop();
          const detailSuffix = errDetail ? ` (${errDetail.replace(/^\[E\]\s*/i, '').replace(/\s*---\s*[\w./\\-]+:\d+$/, '').trim()})` : '';
          throw new Error(`이미지 생성 서버 오류(${res.status}): ${res.text.slice(0, 300)}${detailSuffix}`);
        }
        const parsed = JSON.parse(res.text) as { images?: string[] };
        const b64 = parsed.images?.[0];
        if (!b64) throw new Error('이미지 생성 결과가 비어 있습니다.');
        mkdirSync(cfg.outputs_dir, { recursive: true });
        const stamp = new Date().toISOString().replace(/[-:T]/g, '').slice(0, 14);
        const file = `rona-${stamp}-${job.id.slice(-6)}.png`;
        const full = path.join(cfg.outputs_dir, file);
        writeFileSync(full, Buffer.from(b64, 'base64'));
        writeFileSync(
          `${full}.json`,
          JSON.stringify(
            {
              prompt: rec.req.prompt,
              negative_prompt: rec.req.negative_prompt || '',
              seed: job.seed,
              width: job.width,
              height: job.height,
              steps: job.totalSteps,
              cfg_scale: body.cfg_scale,
              sampler: rec.req.sampler || '',
              scheduler: rec.req.scheduler || '',
              model: rec.model.displayName,
              createdAt: new Date().toISOString(),
            },
            null,
            2
          ),
          'utf8'
        );
        rec.imagePath = full;
        job.outputFile = file;
        job.step = job.totalSteps;
        succeeded = true;
      } finally {
        sdProc.lineListeners.delete(onLine);
      }
    } catch (err) {
      const aborted = rec.cancelled || (err instanceof DOMException && err.name === 'AbortError') || rec.ac.signal.aborted;
      if (aborted) {
        outcome = 'cancelled';
      } else {
        outcome = 'error';
        job.error = err instanceof Error ? err.message : String(err);
        this.log(`이미지 작업 실패: ${job.error}`);
      }
    } finally {
      // 4) 성공·실패·취소와 관계없이 SD 프로세스 정리(기본 즉시)
      try {
        const grace = cfg.sd_unload_grace_sec;
        const keepResident = succeeded && grace > 0 && this.sd && !this.sd.exited && rec.loras.length === 0;
        if (this.sd && !keepResident) {
          this.setStage(rec, 'cleanup', 97);
          this.setState('UNLOADING');
          const proc = this.sd;
          this.sd = null;
          this.clearSdTimer();
          await this.stopProc(proc);
        } else if (keepResident) {
          this.sdResidentUntil = Date.now() + grace * 1000;
          this.sdTimer = setTimeout(() => void this.sdGraceUnload(), grace * 1000);
        }
      } catch (e) {
        this.log(`SD 정리 중 오류: ${e instanceof Error ? e.message : String(e)}`);
      }
      if (loraWorkDir) rmSync(path.join(loraWorkDir, 'lora-links', rec.job.id), { recursive: true, force: true });
      job.status = outcome;
      job.finishedAt = Date.now();
      if (job.startedAt) job.elapsedMs = job.finishedAt - job.startedAt;
      if (outcome === 'done') this.setStage(rec, 'done', 100);
      else if (outcome === 'error') this.setStage(rec, 'error', job.percent);
      else this.setStage(rec, 'cancelled', job.percent);
      this.current = null;
      if (this.llm && !this.llm.exited) this.setState('LLM_READY');
      else this.setState('IDLE');
      release();
    }
  }

  private async sdGraceUnload() {
    const release = await this.acquire();
    try {
      if (!this.sd) return;
      if (Date.now() < this.sdResidentUntil - 50) return;
      this.setState('UNLOADING');
      const proc = this.sd;
      this.sd = null;
      this.sdResidentUntil = 0;
      await this.stopProc(proc);
      this.setState('IDLE');
    } finally {
      release();
    }
  }

  // ───────────── 수동 제어 / 상태 ─────────────

  /** 진행 중인 작업을 중단하고 LLM·SD 프로세스를 모두 종료합니다. */
  async unloadAll(): Promise<void> {
    this.current?.abort();
    const release = await this.acquire();
    try {
      this.clearIdleTimer();
      this.clearSdTimer();
      if (this.llm || this.sd) this.setState('UNLOADING');
      const procs = [this.llm, this.sd];
      this.llm = null;
      this.sd = null;
      this.lastLlmWarnings = [];
      this.lastSdWarnings = [];
      await Promise.all(procs.map((p) => this.stopProc(p)));
      this.setState('IDLE');
    } finally {
      release();
    }
  }

  snapshot(withLogs = false) {
    const now = Date.now();
    const llm = this.llm && !this.llm.exited ? this.llm : null;
    const sd = this.sd && !this.sd.exited ? this.sd : null;
    const queued = [...this.jobs.values()].filter((r) => r.job.status === 'queued').length;
    const running = [...this.jobs.values()].filter((r) => r.job.status === 'running').length;
    const presets = this.deps.getPresets();
    const activeLlmPreset = llm ? (presets.llm[llm.modelId] ?? presets.llm_default) : null;
    const llmWarnings = llm
      ? this.lastLlmWarnings.filter((w) => activeLlmPreset?.speculative_mode === 'draft-mtp' || !w.includes('MTP 투기적 디코딩'))
      : [];
    const sdWarnings = sd ? this.lastSdWarnings : [];
    return {
      state: this.state,
      stateLabel: STATE_LABELS[this.state],
      llm: {
        running: Boolean(llm),
        modelId: llm?.modelId ?? '',
        modelName: llm?.modelName ?? '',
        pid: llm?.pid ?? 0,
        startedAt: llm?.startedAt ?? 0,
        activeRequests: this.activeRequests,
        idleRemainingSec:
          llm && this.idleDeadline > 0 ? Math.max(0, Math.ceil((this.idleDeadline - now) / 1000)) : null,
        warnings: llmWarnings,
        ...(withLogs && llm ? { logs: llm.logs.slice(-60) } : {}),
      },
      sd: {
        running: Boolean(sd),
        modelName: sd?.modelName ?? '',
        pid: sd?.pid ?? 0,
        residentRemainingSec: sd && this.sdResidentUntil > 0 ? Math.max(0, Math.ceil((this.sdResidentUntil - now) / 1000)) : null,
        warnings: sdWarnings,
        ...(withLogs && sd ? { logs: sd.logs.slice(-60) } : {}),
      },
      queue: { sdQueued: queued, sdRunning: running },
    };
  }
}
