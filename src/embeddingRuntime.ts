import { execFile, spawn, type ChildProcess } from 'node:child_process';
import {
  createWriteStream,
  existsSync,
  mkdirSync,
  readdirSync,
  renameSync,
  rmSync,
  statSync,
} from 'node:fs';
import path from 'node:path';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { appRoot, defaultEmbeddingConfig, sanitizeEmbeddingConfig } from './config';
import { buildRuntimeEnv, probeRuntime, type RuntimeInfo } from './cudaRuntime';
import type { EmbeddingConfig, EmbeddingPooling, ServerConfig } from './types';

export interface KoreanEmbeddingArtifactSpec {
  id: 'bge-m3-q8_0' | 'bge-m3-q4_k_m';
  name: string;
  recommended: boolean;
  rank: number;
  dimensions: number;
  contextLength: number;
  license: string;
  queryPrefixRequired: boolean;
  description: string;
  sizeHint: string;
  fileName: string;
  url: string;
}

export const KOREAN_EMBEDDING_ARTIFACTS: readonly KoreanEmbeddingArtifactSpec[] = [
  {
    id: 'bge-m3-q8_0',
    name: 'BGE-M3 한국어 시맨틱 임베딩 Q8_0',
    recommended: true,
    rank: 1,
    dimensions: 1024,
    contextLength: 8192,
    license: 'MIT',
    queryPrefixRequired: false,
    description: '1024차원 다국어·한국어 1순위 임베딩 모델. 쿼리 접두사 없이 RisuAI HypaMemory와 즉시 호환됩니다.',
    sizeHint: '약 635 MB',
    fileName: 'bge-m3-q8_0.gguf',
    url: 'https://huggingface.co/ggml-org/bge-m3-Q8_0-GGUF/resolve/main/bge-m3-q8_0.gguf',
  },
  {
    id: 'bge-m3-q4_k_m',
    name: 'BGE-M3 한국어 경량 임베딩 Q4_K_M',
    recommended: true,
    rank: 2,
    dimensions: 1024,
    contextLength: 8192,
    license: 'MIT',
    queryPrefixRequired: false,
    description: '메모리 점유를 줄인 1024차원 한국어 경량 BGE-M3 모델. CPU 전용으로 가볍게 동작합니다.',
    sizeHint: '약 435 MB',
    fileName: 'bge-m3-Q4_K_M.gguf',
    url: 'https://huggingface.co/gpustack/bge-m3-GGUF/resolve/main/bge-m3-Q4_K_M.gguf',
  },
];

export interface InstalledEmbeddingModel {
  id: string;
  filename: string;
  displayName: string;
  absolutePath: string;
  sizeBytes: number;
  modifiedAt: number;
  pooling: EmbeddingPooling;
  dimensions: number;
}

export interface EmbeddingInstallStatus {
  running: boolean;
  artifactId: string;
  artifactName: string;
  queue: string[];
  completed: string[];
  percent: number;
  message: string;
  error: string | null;
  cancelled: boolean;
  finishedAt: number | null;
}

export interface EmbeddingCatalogEntry {
  id: KoreanEmbeddingArtifactSpec['id'];
  name: string;
  recommended: boolean;
  rank: number;
  dimensions: number;
  contextLength: number;
  license: string;
  queryPrefixRequired: boolean;
  description: string;
  sizeHint: string;
  fileName: string;
  installed: boolean;
  targetPath: string;
}

export interface EmbeddingRuntimeStatus {
  ok: true;
  enabled: boolean;
  available: boolean;
  running: boolean;
  zeroVramCpuOnly: true;
  nGpuLayers: 0;
  port: number;
  threads: number;
  contextSize: number;
  ubatchSize: number;
  idleUnloadSec: number;
  binaryPath: string;
  activeModelId: string;
  activeModelPath: string;
  resolvedPooling: EmbeddingPooling;
  installedModels: Array<Omit<InstalledEmbeddingModel, 'absolutePath'>>;
  embeddingsDir: string;
  message: string;
}

export type EmbeddingInputRole = 'query' | 'document';

export interface OpenAiEmbeddingRequest {
  model?: string;
  input: string | string[];
  encodingFormat?: 'float' | 'base64';
  inputRole?: EmbeddingInputRole;
}

export interface OpenAiEmbeddingResponse {
  object: 'list';
  data: Array<{
    object: 'embedding';
    index: number;
    embedding: number[];
  }>;
  model: string;
  usage: {
    prompt_tokens: number;
    total_tokens: number;
  };
}

export class EmbeddingRuntimeError extends Error {
  status: number;
  code: string;
  constructor(status: number, message: string, code = 'embedding_runtime_error') {
    super(message);
    this.name = 'EmbeddingRuntimeError';
    this.status = status;
    this.code = code;
  }
}

type EmbeddingModelsCfg = Pick<ServerConfig, 'embedding'> & {
  comfyui_models_root?: string;
};

type EmbeddingServerCfg = EmbeddingModelsCfg &
  Pick<ServerConfig, 'runtime_dir' | 'llama_binary_path' | 'llama_binary_prefix_args'>;

export function primaryEmbeddingsDir(): string {
  return path.join(appRoot(), 'models', 'embeddings');
}

export function resolveEmbeddingsDirs(serverCfg: { comfyui_models_root?: string }): string[] {
  const dirs: string[] = [primaryEmbeddingsDir()];
  if (serverCfg.comfyui_models_root?.trim()) {
    dirs.push(path.join(serverCfg.comfyui_models_root.trim(), 'embeddings'));
  }
  return [...new Set(dirs.map((d) => path.resolve(d)))];
}

export function getEffectiveEmbeddingConfig(serverCfg: Pick<ServerConfig, 'embedding'>): EmbeddingConfig {
  return sanitizeEmbeddingConfig(serverCfg.embedding, defaultEmbeddingConfig());
}

/**
 * 모델 파일명으로부터 권장 풀링 전략을 자동 추론합니다.
 * - qwen3-embedding -> 'last'
 * - nomic-embed / e5- / embeddinggemma -> 'mean'
 * - bge-m3 / arctic-embed -> 'cls'
 */
export function inferEmbeddingPooling(
  modelPathOrName: string,
  configuredPooling: EmbeddingPooling = 'cls'
): EmbeddingPooling {
  const name = path.basename(modelPathOrName || '').toLowerCase();
  if (!name) return configuredPooling;
  if (name.includes('qwen3-embedding')) return 'last';
  if (name.includes('nomic-embed') || name.includes('e5-') || name.includes('embeddinggemma')) return 'mean';
  if (name.includes('bge-m3') || name.includes('arctic-embed')) return 'cls';
  return configuredPooling;
}

/**
 * 모델별 쿼리/문서 접두사를 보정하고 한글 자모를 NFC로 정규화합니다.
 * 기본 bge-m3는 접두사 없이 원문(NFC) 그대로 전달해 /risu/ HypaMemory와 1:1 호환됩니다.
 */
export function applyEmbeddingInputPrefix(
  rawText: string,
  modelPathOrName: string,
  inputRole?: EmbeddingInputRole
): string {
  const nfc = String(rawText ?? '').normalize('NFC');
  const name = path.basename(modelPathOrName || '').toLowerCase();
  if (!inputRole || !name || name.includes('bge-m3')) {
    return nfc;
  }
  if (name.includes('arctic-embed')) {
    if (inputRole === 'query' && !/^query:\s*/i.test(nfc)) {
      return `query: ${nfc}`;
    }
    return nfc;
  }
  if (name.includes('nomic-embed')) {
    if (inputRole === 'query' && !/^search_query:\s*/i.test(nfc)) {
      return `search_query: ${nfc}`;
    }
    if (inputRole === 'document' && !/^search_document:\s*/i.test(nfc)) {
      return `search_document: ${nfc}`;
    }
    return nfc;
  }
  return nfc;
}

function estimateDimensionsFromName(fileName: string): number {
  const low = fileName.toLowerCase();
  if (low.includes('bge-m3')) return 1024;
  if (low.includes('embeddinggemma')) return 768;
  if (low.includes('nomic-embed')) return 768;
  if (low.includes('qwen3-embedding-0.6b')) return 1024;
  if (low.includes('arctic-embed')) return 768;
  return 1024;
}

function embeddingModelPriority(fileName: string): number {
  const low = fileName.toLowerCase();
  if (low === 'bge-m3-q8_0.gguf') return 0;
  if (low === 'bge-m3-q4_k_m.gguf') return 1;
  if (low.includes('bge-m3')) return 2;
  return 10;
}

function makeEmbeddingModelEntry(filePath: string, configuredPooling: EmbeddingPooling): InstalledEmbeddingModel | null {
  if (!filePath || !existsSync(filePath)) return null;
  try {
    const st = statSync(filePath);
    if (!st.isFile()) return null;
    const filename = path.basename(filePath);
    const id = filename.replace(/\.gguf$/i, '');
    return {
      id,
      filename,
      displayName: id,
      absolutePath: path.resolve(filePath),
      sizeBytes: st.size,
      modifiedAt: Math.round(st.mtimeMs),
      pooling: inferEmbeddingPooling(filename, configuredPooling),
      dimensions: estimateDimensionsFromName(filename),
    };
  } catch {
    return null;
  }
}

export function listInstalledEmbeddingModels(
  serverCfg: EmbeddingModelsCfg
): InstalledEmbeddingModel[] {
  const emb = getEffectiveEmbeddingConfig(serverCfg);
  const seen = new Set<string>();
  const results: InstalledEmbeddingModel[] = [];

  const pushFile = (filePath: string) => {
    const abs = path.resolve(filePath);
    const key = process.platform === 'win32' ? abs.toLowerCase() : abs;
    if (seen.has(key)) return;
    const entry = makeEmbeddingModelEntry(abs, emb.pooling);
    if (!entry) return;
    seen.add(key);
    results.push(entry);
  };

  if (emb.modelPath && existsSync(emb.modelPath)) {
    pushFile(emb.modelPath);
  }

  for (const dir of resolveEmbeddingsDirs(serverCfg)) {
    if (!existsSync(dir)) continue;
    let entries;
    try {
      entries = readdirSync(dir, { withFileTypes: true });
    } catch {
      continue;
    }
    for (const ent of entries) {
      const full = path.join(dir, ent.name);
      if (ent.isFile() && /\.gguf$/i.test(ent.name)) {
        pushFile(full);
      } else if (ent.isDirectory()) {
        try {
          for (const sub of readdirSync(full, { withFileTypes: true })) {
            if (sub.isFile() && /\.gguf$/i.test(sub.name)) {
              pushFile(path.join(full, sub.name));
            }
          }
        } catch {
          /* 하위 폴더 스캔 실패 무시 */
        }
      }
    }
  }

  results.sort((a, b) => {
    const pa = embeddingModelPriority(a.filename);
    const pb = embeddingModelPriority(b.filename);
    if (pa !== pb) return pa - pb;
    return a.filename.localeCompare(b.filename);
  });

  return results;
}

export function resolveActiveEmbeddingModel(
  serverCfg: EmbeddingModelsCfg,
  requestedModel?: string
): InstalledEmbeddingModel | null {
  const emb = getEffectiveEmbeddingConfig(serverCfg);
  const installed = listInstalledEmbeddingModels(serverCfg);
  const req = (requestedModel || '').trim().toLowerCase();

  if (req) {
    const exact = installed.find(
      (m) =>
        m.id.toLowerCase() === req ||
        m.filename.toLowerCase() === req ||
        m.absolutePath.toLowerCase() === req
    );
    if (exact) return exact;
  }

  if (emb.modelPath && existsSync(emb.modelPath)) {
    const configured = makeEmbeddingModelEntry(emb.modelPath, emb.pooling);
    if (configured) return configured;
  }

  return installed[0] ?? null;
}

/**
 * 제로 VRAM(`-ngl 0`) CPU 전용 llama-server 임베딩 실행 인자를 생성합니다.
 * RTX 4070 등 CUDA GPU VRAM을 단 1MB도 점유하지 않도록 `-ngl 0`을 강제 고정합니다.
 */
export function buildEmbeddingServerArgs(params: {
  modelPath: string;
  pooling: EmbeddingPooling;
  port: number;
  threads: number;
  contextSize: number;
  ubatchSize: number;
}): string[] {
  const safeCtx = Math.max(512, Math.min(8192, Math.round(params.contextSize)));
  const safeUbatch = Math.max(256, Math.min(safeCtx, Math.round(params.ubatchSize)));
  const safeThreads = Math.max(1, Math.min(32, Math.round(params.threads)));
  const safePort = Math.max(1024, Math.min(65535, Math.round(params.port)));
  return [
    '-m',
    params.modelPath,
    '--embedding',
    '--pooling',
    params.pooling,
    '-ngl',
    '0',
    '-c',
    String(safeCtx),
    '-b',
    String(safeUbatch),
    '-ub',
    String(safeUbatch),
    '-t',
    String(safeThreads),
    '--host',
    '127.0.0.1',
    '--port',
    String(safePort),
  ];
}

// ───────────────────── CPU 전용 임베딩 서브 프로세스 관리 ─────────────────────

interface ActiveEmbeddingServer {
  child: ChildProcess;
  modelPath: string;
  modelId: string;
  pooling: EmbeddingPooling;
  port: number;
  threads: number;
  contextSize: number;
  ubatchSize: number;
  stderrTail: string[];
}

let activeEmbeddingServer: ActiveEmbeddingServer | null = null;
let embeddingStartPromise: Promise<string> | null = null;
let embeddingIdleTimer: ReturnType<typeof setTimeout> | null = null;
let inFlightEmbeddingRequests = 0;

function clearIdleTimer(): void {
  if (embeddingIdleTimer) {
    clearTimeout(embeddingIdleTimer);
    embeddingIdleTimer = null;
  }
}

function scheduleIdleUnload(idleUnloadSec: number, logger?: (msg: string) => void): void {
  clearIdleTimer();
  if (!activeEmbeddingServer || idleUnloadSec <= 0 || inFlightEmbeddingRequests > 0) return;
  embeddingIdleTimer = setTimeout(() => {
    embeddingIdleTimer = null;
    if (inFlightEmbeddingRequests > 0) return;
    logger?.(`임베딩 서브 서버가 ${idleUnloadSec}초 유휴 상태여서 종료합니다.`);
    void stopEmbeddingServer();
  }, idleUnloadSec * 1000);
  embeddingIdleTimer.unref?.();
}

export function getActiveEmbeddingRequestCount(): number {
  return inFlightEmbeddingRequests;
}

export function isEmbeddingServerRunning(): boolean {
  return Boolean(
    activeEmbeddingServer &&
      activeEmbeddingServer.child.exitCode === null &&
      !activeEmbeddingServer.child.killed
  );
}

export async function stopEmbeddingServer(): Promise<void> {
  clearIdleTimer();
  const current = activeEmbeddingServer;
  activeEmbeddingServer = null;
  if (!current) return;

  const child = current.child;
  if (child.exitCode !== null || child.killed) return;

  if (process.platform === 'win32' && child.pid) {
    await new Promise<void>((resolve) => {
      execFile('taskkill', ['/PID', String(child.pid), '/T', '/F'], { windowsHide: true }, () => resolve());
    });
    if (child.exitCode !== null || child.killed) return;
  }

  await new Promise<void>((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      resolve();
    };
    const timer = setTimeout(() => {
      try {
        child.kill('SIGKILL');
      } catch {
        /* 무시 */
      }
      finish();
    }, 2500);
    timer.unref?.();

    child.once('exit', () => {
      clearTimeout(timer);
      finish();
    });
    try {
      child.kill('SIGTERM');
    } catch {
      clearTimeout(timer);
      finish();
    }
  });
}

function resolveLlamaBinary(serverCfg: EmbeddingServerCfg, runtime?: RuntimeInfo): string {
  if (serverCfg.llama_binary_path && existsSync(serverCfg.llama_binary_path)) {
    return serverCfg.llama_binary_path;
  }
  if (runtime?.llamaServerPath && existsSync(runtime.llamaServerPath)) {
    return runtime.llamaServerPath;
  }
  const probed = probeRuntime(serverCfg.runtime_dir, runtime?.backend ?? 'cpu', {
    llama: serverCfg.llama_binary_path,
  });
  return probed.llamaServerPath;
}

async function waitForEmbeddingHealth(
  baseUrl: string,
  child: ChildProcess,
  timeoutMs: number
): Promise<boolean> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (child.exitCode !== null) return false;
    try {
      const res = await fetch(`${baseUrl}/health`, { signal: AbortSignal.timeout(1500) });
      if (res.ok) return true;
    } catch {
      /* 준비 대기 */
    }
    await new Promise((r) => setTimeout(r, 150));
  }
  return false;
}

async function ensureEmbeddingServer(
  serverCfg: EmbeddingServerCfg,
  runtime: RuntimeInfo | undefined,
  model: InstalledEmbeddingModel,
  logger?: (msg: string) => void
): Promise<string> {
  const emb = getEffectiveEmbeddingConfig(serverCfg);
  const pooling = inferEmbeddingPooling(model.filename, emb.pooling);
  const baseUrl = `http://127.0.0.1:${emb.port}`;

  if (
    activeEmbeddingServer &&
    activeEmbeddingServer.child.exitCode === null &&
    !activeEmbeddingServer.child.killed &&
    activeEmbeddingServer.modelPath === model.absolutePath &&
    activeEmbeddingServer.pooling === pooling &&
    activeEmbeddingServer.port === emb.port &&
    activeEmbeddingServer.threads === emb.threads &&
    activeEmbeddingServer.contextSize === emb.contextSize &&
    activeEmbeddingServer.ubatchSize === emb.ubatchSize
  ) {
    clearIdleTimer();
    return baseUrl;
  }

  if (embeddingStartPromise) {
    return embeddingStartPromise;
  }

  const binary = resolveLlamaBinary(serverCfg, runtime);
  if (!binary) {
    throw new EmbeddingRuntimeError(
      503,
      'llama-server 실행 파일이 준비되지 않았습니다. PC 서버 런타임 준비를 먼저 완료해 주세요.',
      'llama_binary_missing'
    );
  }

  const prefixArgs = Array.isArray(serverCfg.llama_binary_prefix_args)
    ? serverCfg.llama_binary_prefix_args
    : [];
  const serverArgs = buildEmbeddingServerArgs({
    modelPath: model.absolutePath,
    pooling,
    port: emb.port,
    threads: emb.threads,
    contextSize: emb.contextSize,
    ubatchSize: emb.ubatchSize,
  });

  embeddingStartPromise = (async () => {
    await stopEmbeddingServer();
    logger?.(
      `CPU 전용 임베딩 서브 서버 기동: ${model.filename} (pooling=${pooling}, ngl=0, port=${emb.port}, threads=${emb.threads})`
    );
    const runtimeInfo =
      runtime ??
      probeRuntime(serverCfg.runtime_dir, 'cpu', {
        llama: serverCfg.llama_binary_path,
      });
    const env = buildRuntimeEnv(process.env, runtimeInfo, binary);
    const stderrTail: string[] = [];
    const child = spawn(binary, [...prefixArgs, ...serverArgs], {
      cwd: path.dirname(binary),
      env,
      windowsHide: true,
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    child.on('error', (err) => {
      stderrTail.push(`spawn error: ${err.message}`);
      if (activeEmbeddingServer?.child === child) {
        activeEmbeddingServer = null;
      }
    });

    const collect = (chunk: Buffer) => {
      const text = chunk.toString('utf8').trim();
      if (!text) return;
      for (const line of text.split(/\r?\n/)) {
        if (!line.trim()) continue;
        stderrTail.push(line.trim());
        if (stderrTail.length > 20) stderrTail.shift();
      }
    };
    child.stdout?.on('data', collect);
    child.stderr?.on('data', collect);

    activeEmbeddingServer = {
      child,
      modelPath: model.absolutePath,
      modelId: model.id,
      pooling,
      port: emb.port,
      threads: emb.threads,
      contextSize: emb.contextSize,
      ubatchSize: emb.ubatchSize,
      stderrTail,
    };

    child.once('exit', () => {
      if (activeEmbeddingServer?.child === child) {
        activeEmbeddingServer = null;
        clearIdleTimer();
      }
    });

    const healthy = await waitForEmbeddingHealth(baseUrl, child, 45_000);
    if (!healthy) {
      const tail = stderrTail.slice(-4).join(' | ');
      await stopEmbeddingServer();
      throw new EmbeddingRuntimeError(
        503,
        `임베딩 서브 서버가 준비 시간 내에 응답하지 않았습니다.${tail ? ` (${tail})` : ''}`,
        'embedding_server_timeout'
      );
    }
    return baseUrl;
  })().finally(() => {
    embeddingStartPromise = null;
  });

  return embeddingStartPromise;
}

function estimateSingleTextTokens(text: string): number {
  if (!text) return 1;
  let nonAscii = 0;
  for (let i = 0; i < text.length; i += 1) {
    if (text.charCodeAt(i) > 0x7f) nonAscii += 1;
  }
  const ascii = text.length - nonAscii;
  // 한국어/CJK BPE·SentencePiece 확장을 고려한 보수적 토큰 수 추정 (+BOS/EOS 여유)
  return Math.max(1, Math.ceil(nonAscii * 0.9 + ascii / 3.2) + 8);
}

function estimateTokenCount(texts: string[]): number {
  let total = 0;
  for (const t of texts) {
    total += estimateSingleTextTokens(t);
  }
  return total;
}

export function splitOversizedEmbeddingText(text: string, ubatchSize: number, contextSize = ubatchSize): string[] {
  const safeTokenLimit = Math.max(32, Math.min(ubatchSize, contextSize) - 24);
  if (estimateSingleTextTokens(text) <= safeTokenLimit) {
    return [text];
  }
  // 최악의 한국어/특수문자 토큰 밀도(문자당 ~1토큰) 기준으로 안전 분할 길이 산정
  const maxChunkChars = Math.max(64, Math.floor(safeTokenLimit * 0.9));
  const chunks: string[] = [];
  let cursor = 0;
  while (cursor < text.length) {
    let end = Math.min(text.length, cursor + maxChunkChars);
    if (end < text.length) {
      const slice = text.slice(cursor, end);
      const breakIdx = Math.max(slice.lastIndexOf('\n'), slice.lastIndexOf('. '), slice.lastIndexOf(' '));
      if (breakIdx >= Math.floor(maxChunkChars * 0.5)) {
        end = cursor + breakIdx + 1;
      }
    }
    const piece = text.slice(cursor, end).trim();
    if (piece) chunks.push(piece);
    if (end <= cursor) break;
    cursor = end;
  }
  return chunks.length > 0 ? chunks : [text.slice(0, maxChunkChars)];
}

function poolNormalizedVectors(vectors: number[][], weights: number[]): number[] {
  if (vectors.length === 0) return [];
  if (vectors.length === 1) return vectors[0];
  const dims = vectors[0].length;
  const sum = new Array<number>(dims).fill(0);
  let totalWeight = 0;
  for (let i = 0; i < vectors.length; i += 1) {
    const vec = vectors[i];
    if (vec.length !== dims) continue;
    const w = Math.max(1, weights[i] || 1);
    totalWeight += w;
    for (let d = 0; d < dims; d += 1) {
      sum[d] += vec[d] * w;
    }
  }
  if (totalWeight <= 0) return vectors[0];
  let normSq = 0;
  for (let d = 0; d < dims; d += 1) {
    sum[d] /= totalWeight;
    normSq += sum[d] * sum[d];
  }
  const norm = Math.sqrt(normSq);
  if (norm > 1e-12) {
    for (let d = 0; d < dims; d += 1) {
      sum[d] /= norm;
    }
  }
  return sum;
}

function normalizeUpstreamVectors(payload: unknown, expectedCount: number): {
  vectors: number[][];
  promptTokens?: number;
  totalTokens?: number;
} {
  // 표준 OpenAI 형식: { object: 'list', data: [{ index, embedding: number[] }], usage? }
  if (payload && typeof payload === 'object' && !Array.isArray(payload)) {
    const rec = payload as Record<string, unknown>;
    if (Array.isArray(rec.data)) {
      const indexed = rec.data
        .map((item, idx) => {
          const obj = item && typeof item === 'object' ? (item as Record<string, unknown>) : {};
          const rawEmb = obj.embedding;
          const vec = Array.isArray(rawEmb)
            ? Array.isArray(rawEmb[0])
              ? (rawEmb[0] as unknown[]).map(Number)
              : rawEmb.map(Number)
            : [];
          const index = typeof obj.index === 'number' && Number.isFinite(obj.index) ? obj.index : idx;
          return { index, vec };
        })
        .sort((a, b) => a.index - b.index);
      const usage =
        rec.usage && typeof rec.usage === 'object' ? (rec.usage as Record<string, unknown>) : undefined;
      return {
        vectors: indexed.map((i) => i.vec),
        promptTokens: typeof usage?.prompt_tokens === 'number' ? usage.prompt_tokens : undefined,
        totalTokens: typeof usage?.total_tokens === 'number' ? usage.total_tokens : undefined,
      };
    }
    if (Array.isArray(rec.embedding)) {
      const raw = rec.embedding;
      const vec = Array.isArray(raw[0]) ? (raw[0] as unknown[]).map(Number) : raw.map(Number);
      return { vectors: [vec] };
    }
  }
  // llama.cpp 레거시 배열 응답: [{ index, embedding: number[][] | number[] }]
  if (Array.isArray(payload)) {
    const indexed = payload
      .map((item, idx) => {
        const obj = item && typeof item === 'object' ? (item as Record<string, unknown>) : {};
        const rawEmb = obj.embedding;
        const vec = Array.isArray(rawEmb)
          ? Array.isArray(rawEmb[0])
            ? (rawEmb[0] as unknown[]).map(Number)
            : rawEmb.map(Number)
          : [];
        const index = typeof obj.index === 'number' && Number.isFinite(obj.index) ? obj.index : idx;
        return { index, vec };
      })
      .sort((a, b) => a.index - b.index);
    return { vectors: indexed.map((i) => i.vec) };
  }
  if (expectedCount > 0) {
    throw new EmbeddingRuntimeError(502, '임베딩 서브 서버 응답 형식을 해석할 수 없습니다.');
  }
  return { vectors: [] };
}

export async function runEmbeddings(
  serverCfg: EmbeddingServerCfg,
  runtime: RuntimeInfo | undefined,
  req: OpenAiEmbeddingRequest,
  logger?: (msg: string) => void
): Promise<OpenAiEmbeddingResponse> {
  const emb = getEffectiveEmbeddingConfig(serverCfg);
  if (!emb.enabled) {
    throw new EmbeddingRuntimeError(
      503,
      'PC 서버 한국어 임베딩 기능이 비활성화되어 있습니다. 설정에서 임베딩을 켜 주세요.',
      'embedding_disabled'
    );
  }

  const rawInputs = Array.isArray(req.input) ? req.input : [req.input];
  if (rawInputs.length === 0) {
    throw new EmbeddingRuntimeError(400, '임베딩할 입력 텍스트(input)가 비어 있습니다.', 'empty_input');
  }
  const inputs = rawInputs.map((item) => {
    if (typeof item !== 'string') {
      throw new EmbeddingRuntimeError(400, '임베딩 입력은 문자열 또는 문자열 배열이어야 합니다.', 'invalid_input');
    }
    return item;
  });

  const model = resolveActiveEmbeddingModel(serverCfg, req.model);
  if (!model) {
    throw new EmbeddingRuntimeError(
      503,
      '설치된 한국어 임베딩 모델이 없습니다. BGE-M3 GGUF 모델을 설치한 뒤 다시 시도해 주세요.',
      'embedding_model_missing'
    );
  }

  const preparedInputs = inputs.map((text) =>
    applyEmbeddingInputPrefix(text, model.filename, req.inputRole)
  );

  inFlightEmbeddingRequests += 1;
  clearIdleTimer();
  try {
    const baseUrl = await ensureEmbeddingServer(serverCfg, runtime, model, logger);
    const requestUpstreamBatch = async (
      batchTexts: string[]
    ): Promise<{
      ok: true;
      vectors: number[][];
      promptTokens?: number;
      totalTokens?: number;
    } | { ok: false; status: number; detail: string }> => {
      const bodyPayload: Record<string, unknown> = {
        model: model.id,
        input: batchTexts.length === 1 ? batchTexts[0] : batchTexts,
      };
      if (req.encodingFormat) {
        bodyPayload.encoding_format = req.encodingFormat;
      }
      let upstreamRes = await fetch(`${baseUrl}/v1/embeddings`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(bodyPayload),
        signal: AbortSignal.timeout(120_000),
      });
      if (upstreamRes.status === 404) {
        upstreamRes = await fetch(`${baseUrl}/embedding`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ content: batchTexts }),
          signal: AbortSignal.timeout(120_000),
        });
      }
      if (!upstreamRes.ok) {
        const detail = await upstreamRes.text().catch(() => '');
        return { ok: false, status: upstreamRes.status, detail };
      }
      const upstreamJson = (await upstreamRes.json()) as unknown;
      const normalized = normalizeUpstreamVectors(upstreamJson, batchTexts.length);
      if (normalized.vectors.length !== batchTexts.length || normalized.vectors.some((v) => v.length === 0)) {
        throw new EmbeddingRuntimeError(
          502,
          `임베딩 벡터 개수가 일치하지 않습니다 (요청 ${batchTexts.length}건, 응답 ${normalized.vectors.length}건).`,
          'embedding_count_mismatch'
        );
      }
      return {
        ok: true,
        vectors: normalized.vectors,
        promptTokens: normalized.promptTokens,
        totalTokens: normalized.totalTokens,
      };
    };

    const embedSingleWithSplitRetry = async (text: string, depth = 0): Promise<number[]> => {
      const attempt = await requestUpstreamBatch([text]);
      if (attempt.ok) {
        return attempt.vectors[0];
      }
      if (attempt.status === 500 && text.length > 48 && depth < 4) {
        const mid = Math.floor(text.length / 2);
        const left = text.slice(0, mid).trim();
        const right = text.slice(mid).trim();
        const subParts = [left, right].filter((s) => s.length > 0);
        if (subParts.length >= 2) {
          logger?.(
            `[embedding] 단건 HTTP 500 감지 — 텍스트(${text.length}자)를 ${subParts.length}개 안전 구간으로 분할 재시도합니다 (depth=${depth + 1}).`
          );
          const subVecs: number[][] = [];
          const subWeights: number[] = [];
          for (const part of subParts) {
            subVecs.push(await embedSingleWithSplitRetry(part, depth + 1));
            subWeights.push(part.length);
          }
          return poolNormalizedVectors(subVecs, subWeights);
        }
        const truncated = text.slice(0, Math.max(32, Math.floor(text.length * 0.6)));
        return embedSingleWithSplitRetry(truncated, depth + 1);
      }
      throw new EmbeddingRuntimeError(
        attempt.status >= 500 ? 502 : attempt.status,
        `임베딩 생성에 실패했습니다 (${attempt.status})${attempt.detail ? `: ${attempt.detail.slice(0, 240)}` : ''}`,
        'embedding_upstream_error'
      );
    };

    // 1) ubatchSize 초과 긴 청크는 사전 분할해 llama-server HTTP 500(batch overflow)을 예방
    const splitPlan = preparedInputs.map((text) =>
      splitOversizedEmbeddingText(text, emb.ubatchSize, emb.contextSize)
    );
    const hasOversized = splitPlan.some((chunks) => chunks.length > 1);
    let finalVectors: number[][] = [];
    let promptTokens: number | undefined;
    let totalTokens: number | undefined;

    if (!hasOversized) {
      const batchAttempt = await requestUpstreamBatch(preparedInputs);
      if (batchAttempt.ok) {
        finalVectors = batchAttempt.vectors;
        promptTokens = batchAttempt.promptTokens;
        totalTokens = batchAttempt.totalTokens;
      } else if (batchAttempt.status === 500) {
        logger?.(
          `[embedding] 배치 요청(${preparedInputs.length}건) HTTP 500 감지 — 단건 분할 재시도로 복구합니다.`
        );
        for (const text of preparedInputs) {
          finalVectors.push(await embedSingleWithSplitRetry(text, 0));
        }
      } else {
        throw new EmbeddingRuntimeError(
          batchAttempt.status >= 500 ? 502 : batchAttempt.status,
          `임베딩 생성에 실패했습니다 (${batchAttempt.status})${batchAttempt.detail ? `: ${batchAttempt.detail.slice(0, 240)}` : ''}`,
          'embedding_upstream_error'
        );
      }
    } else {
      logger?.(
        `[embedding] ubatchSize(${emb.ubatchSize}) 초과 긴 입력 감지 — 안전 길이로 분할해 풀링 임베딩을 생성합니다.`
      );
      for (const chunks of splitPlan) {
        if (chunks.length === 1) {
          finalVectors.push(await embedSingleWithSplitRetry(chunks[0], 0));
        } else {
          const subVecs: number[][] = [];
          const subWeights: number[] = [];
          for (const chunk of chunks) {
            subVecs.push(await embedSingleWithSplitRetry(chunk, 0));
            subWeights.push(chunk.length);
          }
          finalVectors.push(poolNormalizedVectors(subVecs, subWeights));
        }
      }
    }

    const estTokens = estimateTokenCount(preparedInputs);
    const resolvedPromptTokens = promptTokens ?? estTokens;
    const resolvedTotalTokens = totalTokens ?? resolvedPromptTokens;

    return {
      object: 'list',
      data: finalVectors.map((embedding, index) => ({
        object: 'embedding',
        index,
        embedding,
      })),
      model: model.id,
      usage: {
        prompt_tokens: resolvedPromptTokens,
        total_tokens: resolvedTotalTokens,
      },
    };
  } finally {
    inFlightEmbeddingRequests = Math.max(0, inFlightEmbeddingRequests - 1);
    scheduleIdleUnload(emb.idleUnloadSec, logger);
  }
}

// ───────────────────── 한국어 임베딩 아티팩트 원클릭 설치기 ─────────────────────

const embeddingInstallState: EmbeddingInstallStatus = {
  running: false,
  artifactId: '',
  artifactName: '',
  queue: [],
  completed: [],
  percent: 0,
  message: '',
  error: null,
  cancelled: false,
  finishedAt: null,
};

let embeddingInstallAbort: AbortController | null = null;

export function getEmbeddingInstallStatus(): EmbeddingInstallStatus {
  return {
    ...embeddingInstallState,
    queue: [...embeddingInstallState.queue],
    completed: [...embeddingInstallState.completed],
  };
}

export function cancelEmbeddingInstall(): EmbeddingInstallStatus {
  if (embeddingInstallAbort) {
    embeddingInstallState.cancelled = true;
    embeddingInstallState.message = '임베딩 모델 다운로드 취소 중...';
    embeddingInstallAbort.abort();
  }
  return getEmbeddingInstallStatus();
}

function resolveEmbeddingArtifactPath(spec: KoreanEmbeddingArtifactSpec): string {
  return path.join(primaryEmbeddingsDir(), spec.fileName);
}

function isEmbeddingArtifactInstalled(
  serverCfg: EmbeddingModelsCfg,
  spec: KoreanEmbeddingArtifactSpec
): boolean {
  const installed = listInstalledEmbeddingModels(serverCfg);
  return installed.some((m) => m.filename.toLowerCase() === spec.fileName.toLowerCase());
}

export function getEmbeddingCatalog(
  serverCfg: EmbeddingModelsCfg
): {
  ok: true;
  artifacts: EmbeddingCatalogEntry[];
  installStatus: EmbeddingInstallStatus;
  embeddingsDir: string;
} {
  return {
    ok: true,
    artifacts: KOREAN_EMBEDDING_ARTIFACTS.map((spec) => ({
      id: spec.id,
      name: spec.name,
      recommended: spec.recommended,
      rank: spec.rank,
      dimensions: spec.dimensions,
      contextLength: spec.contextLength,
      license: spec.license,
      queryPrefixRequired: spec.queryPrefixRequired,
      description: spec.description,
      sizeHint: spec.sizeHint,
      fileName: spec.fileName,
      installed: isEmbeddingArtifactInstalled(serverCfg, spec),
      targetPath: resolveEmbeddingArtifactPath(spec),
    })),
    installStatus: getEmbeddingInstallStatus(),
    embeddingsDir: primaryEmbeddingsDir(),
  };
}

async function downloadEmbeddingFile(
  url: string,
  destPath: string,
  signal: AbortSignal,
  onProgress: (ratio: number) => void
): Promise<void> {
  mkdirSync(path.dirname(destPath), { recursive: true });
  const tmpPath = `${destPath}.part`;
  const res = await fetch(url, {
    headers: { 'User-Agent': 'rona-pc-server' },
    redirect: 'follow',
    signal,
  });
  if (!res.ok || !res.body) {
    throw new Error(`임베딩 모델 내려받기 실패 (${res.status}): ${path.basename(destPath)}`);
  }
  const total = Number(res.headers.get('content-length') || 0);
  let received = 0;
  const out = createWriteStream(tmpPath);
  const nodeStream = Readable.fromWeb(
    res.body as unknown as import('node:stream/web').ReadableStream<Uint8Array>
  );
  nodeStream.on('data', (chunk: Buffer) => {
    received += chunk.length;
    if (total > 0) onProgress(Math.min(1, received / total));
  });
  try {
    await pipeline(nodeStream, out);
    renameSync(tmpPath, destPath);
  } catch (err) {
    rmSync(tmpPath, { force: true });
    throw err;
  }
}

export function startEmbeddingArtifactInstall(
  artifactIds: string[]
): { accepted: boolean; status: EmbeddingInstallStatus; error?: string } {
  if (embeddingInstallState.running) {
    return {
      accepted: false,
      status: getEmbeddingInstallStatus(),
      error: '이미 임베딩 모델을 설치하고 있습니다.',
    };
  }
  const requested = artifactIds.length > 0 ? artifactIds : ['bge-m3-q8_0'];
  const uniqueIds = [...new Set(requested.map((s) => s.trim()).filter(Boolean))];
  const specs = uniqueIds
    .map((id) => KOREAN_EMBEDDING_ARTIFACTS.find((a) => a.id === id))
    .filter((a): a is KoreanEmbeddingArtifactSpec => Boolean(a));

  if (specs.length === 0) {
    return {
      accepted: false,
      status: getEmbeddingInstallStatus(),
      error: '설치할 유효한 한국어 임베딩 모델을 선택해 주세요.',
    };
  }

  embeddingInstallAbort = new AbortController();
  Object.assign(embeddingInstallState, {
    running: true,
    artifactId: specs[0].id,
    artifactName: specs[0].name,
    queue: specs.map((s) => s.id),
    completed: [],
    percent: 0,
    message: `${specs[0].name} 내려받기를 준비하는 중...`,
    error: null,
    cancelled: false,
    finishedAt: null,
  });

  const signal = embeddingInstallAbort.signal;
  void (async () => {
    try {
      for (let i = 0; i < specs.length; i++) {
        if (signal.aborted) throw new Error('사용자가 설치를 취소했습니다.');
        const spec = specs[i];
        const dest = resolveEmbeddingArtifactPath(spec);
        embeddingInstallState.artifactId = spec.id;
        embeddingInstallState.artifactName = spec.name;
        const basePct = (i / specs.length) * 100;
        const slicePct = 100 / specs.length;

        embeddingInstallState.message = `${spec.name} 내려받는 중...`;
        await downloadEmbeddingFile(spec.url, dest, signal, (ratio) => {
          embeddingInstallState.percent = Math.round(basePct + ratio * slicePct);
        });
        embeddingInstallState.completed.push(spec.id);
        embeddingInstallState.percent = Math.round(((i + 1) / specs.length) * 100);
      }

      embeddingInstallState.percent = 100;
      embeddingInstallState.message = '한국어 임베딩 모델 설치가 완료되었습니다.';
      embeddingInstallState.finishedAt = Date.now();
    } catch (err) {
      const aborted = signal.aborted || embeddingInstallState.cancelled;
      embeddingInstallState.error = aborted ? null : err instanceof Error ? err.message : String(err);
      embeddingInstallState.message = aborted
        ? '설치가 취소되었습니다.'
        : `설치 실패: ${embeddingInstallState.error}`;
      embeddingInstallState.finishedAt = Date.now();
    } finally {
      embeddingInstallState.running = false;
      embeddingInstallAbort = null;
    }
  })();

  return { accepted: true, status: getEmbeddingInstallStatus() };
}

export function getEmbeddingStatus(
  serverCfg: EmbeddingServerCfg,
  runtime?: RuntimeInfo
): EmbeddingRuntimeStatus {
  const emb = getEffectiveEmbeddingConfig(serverCfg);
  const binaryPath = resolveLlamaBinary(serverCfg, runtime);
  const installed = listInstalledEmbeddingModels(serverCfg);
  const active = resolveActiveEmbeddingModel(serverCfg);
  const resolvedPooling = active ? inferEmbeddingPooling(active.filename, emb.pooling) : emb.pooling;
  const available = Boolean(emb.enabled && binaryPath && active);

  let message = '제로 VRAM CPU 임베딩이 준비되었습니다.';
  if (!emb.enabled) {
    message = '임베딩 기능이 비활성화되어 있습니다.';
  } else if (!binaryPath) {
    message = 'llama-server 런타임이 필요합니다.';
  } else if (!active) {
    message = 'BGE-M3 한국어 임베딩 모델이 설치되지 않았습니다.';
  } else if (isEmbeddingServerRunning()) {
    message = `${active.id} 모델이 CPU 전용으로 실행 중입니다.`;
  }

  return {
    ok: true,
    enabled: emb.enabled,
    available,
    running: isEmbeddingServerRunning(),
    zeroVramCpuOnly: true,
    nGpuLayers: 0,
    port: emb.port,
    threads: emb.threads,
    contextSize: emb.contextSize,
    ubatchSize: emb.ubatchSize,
    idleUnloadSec: emb.idleUnloadSec,
    binaryPath,
    activeModelId: active?.id ?? '',
    activeModelPath: active?.absolutePath ?? '',
    resolvedPooling,
    installedModels: installed.map(({ absolutePath: _abs, ...pub }) => pub),
    embeddingsDir: primaryEmbeddingsDir(),
    message,
  };
}
