import { randomUUID } from 'node:crypto';
import { createWriteStream, existsSync, mkdirSync, renameSync, rmSync, statSync } from 'node:fs';
import path from 'node:path';
import { Readable } from 'node:stream';
import { appRoot, normalizeFsPath } from './config';
import {
  isConvertibleCheckpointFilename,
  normalizeSdConvertWeightType,
  type SdModelConverter,
} from './sdModelConverter';
import type { ModelCatalog, ModelCategory, ModelEntry, ServerConfig } from './types';

export interface ModelHubDownloadRequest {
  url: string;
  fileName: string;
  displayName?: string;
  category?: ModelCategory | string;
  authToken?: string;
  authProvider?: 'huggingface' | 'civitai' | '';
  autoConvertGguf?: boolean;
  convertWeightType?: string;
  deleteSourceAfterConvert?: boolean;
}

export interface ModelHubDownloadJob {
  id: string;
  status: 'queued' | 'downloading' | 'converting' | 'done' | 'error' | 'cancelled';
  fileName: string;
  displayName: string;
  category: ModelCategory;
  downloadedBytes: number;
  totalBytes: number;
  percent: number;
  speedBytesPerSec: number;
  savedModelId: string;
  savedRelativePath: string;
  savedSizeBytes: number;
  autoConvertGguf: boolean;
  convertWeightType: string;
  deleteSourceAfterConvert: boolean;
  convertJobId: string;
  convertError: string | null;
  message: string;
  error: string | null;
  httpStatus?: number;
  createdAt: number;
  startedAt: number | null;
  finishedAt: number | null;
}

export interface ModelHubDownloadManagerDeps {
  getConfig: () => ServerConfig;
  applyConfig: (patch: Partial<ServerConfig>) => { config: ServerConfig; restartRequired: boolean };
  rescanModels: () => ModelCatalog;
  getSdConverter: () => SdModelConverter;
  log: (msg: string) => void;
}

const MAX_REDIRECTS = 8;

const CATEGORY_DIR_MAP: Record<
  ModelCategory,
  {
    configKey:
      | 'llm_dirs'
      | 'checkpoint_dirs'
      | 'diffusion_dirs'
      | 'lora_dirs'
      | 'vae_dirs'
      | 'text_encoder_dirs'
      | 'draft_mtp_dirs'
      | 'upscaler_dirs';
    subdir: string;
  }
> = {
  checkpoints: { configKey: 'checkpoint_dirs', subdir: 'checkpoints' },
  diffusion_models: { configKey: 'diffusion_dirs', subdir: 'diffusion_models' },
  loras: { configKey: 'lora_dirs', subdir: 'loras' },
  vae: { configKey: 'vae_dirs', subdir: 'vae' },
  text_encoders: { configKey: 'text_encoder_dirs', subdir: 'text_encoders' },
  upscalers: { configKey: 'upscaler_dirs', subdir: 'upscale_models' },
  llm: { configKey: 'llm_dirs', subdir: 'llm' },
  draft_mtp: { configKey: 'draft_mtp_dirs', subdir: 'draft_mtp' },
};

export function normalizeDownloadCategory(raw?: string | null): ModelCategory {
  const low = String(raw || '').trim().toLowerCase();
  if (low === 'diffusion_models' || low === 'sd_dit' || low === 'dit' || low === 'unet') {
    return 'diffusion_models';
  }
  if (low === 'loras' || low === 'lora' || low === 'sd_lora') return 'loras';
  if (low === 'vae' || low === 'sd_vae') return 'vae';
  if (low === 'text_encoders' || low === 'encoders' || low === 'encoder' || low === 'sd_encoder' || low === 'clip' || low === 'mmproj') {
    return 'text_encoders';
  }
  if (low === 'upscalers' || low === 'upscaler' || low === 'sd_upscaler' || low === 'upscale_models') {
    return 'upscalers';
  }
  if (low === 'draft_mtp' || low === 'draft' || low === 'mtp') return 'draft_mtp';
  if (low === 'llm' || low === 'llm_models') return 'llm';
  return 'checkpoints';
}

export function sanitizeDownloadFileName(raw: string): string {
  const base = path.basename(String(raw || '').trim().replace(/\\/g, '/'));
  const cleaned = base
    .replace(/[\u0000-\u001f<>:"/\\|?*]+/g, '_')
    .replace(/^\.+/, '')
    .trim();
  if (!cleaned || cleaned === '.' || cleaned === '..') {
    return 'model.safetensors';
  }
  return cleaned;
}

function isLoopbackHost(hostname: string): boolean {
  const h = hostname.toLowerCase();
  return h === '127.0.0.1' || h === 'localhost' || h === '::1' || h === '[::1]';
}

export function isTrustedModelHubDownloadUrl(rawUrl: string): boolean {
  let u: URL;
  try {
    u = new URL(rawUrl);
  } catch {
    return false;
  }
  const allowLoopback = process.env.RONA_MODEL_DOWNLOAD_ALLOW_LOOPBACK === '1';
  if (u.protocol === 'http:') {
    return allowLoopback && isLoopbackHost(u.hostname);
  }
  if (u.protocol !== 'https:') return false;
  const host = u.hostname.toLowerCase();
  if (allowLoopback && isLoopbackHost(host)) return true;

  if (
    host === 'huggingface.co' ||
    host.endsWith('.huggingface.co') ||
    host === 'hf.co' ||
    host.endsWith('.hf.co') ||
    host === 'civitai.com' ||
    host.endsWith('.civitai.com') ||
    host === 'github.com' ||
    host === 'objects.githubusercontent.com' ||
    host === 'release-assets.githubusercontent.com' ||
    host === 'github-releases.githubusercontent.com'
  ) {
    return true;
  }
  return false;
}

function isRedirectUrlSafe(rawUrl: string): boolean {
  let u: URL;
  try {
    u = new URL(rawUrl);
  } catch {
    return false;
  }
  const allowLoopback = process.env.RONA_MODEL_DOWNLOAD_ALLOW_LOOPBACK === '1';
  if (u.protocol === 'http:') {
    return allowLoopback && isLoopbackHost(u.hostname);
  }
  if (u.protocol !== 'https:') return false;
  const h = u.hostname.replace(/^\[|\]$/g, '').toLowerCase();
  if (!h) return false;
  if (
    !allowLoopback &&
    (isLoopbackHost(h) ||
      h === '::' ||
      h.endsWith('.local') ||
      h.endsWith('.internal') ||
      /^0\.|^10\.|^100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.|^127\.|^192\.168\.|^172\.(1[6-9]|2\d|3[01])\.|^169\.254\./.test(h) ||
      /^::ffff:/i.test(h) ||
      /^f[cd][0-9a-f]{2}:/i.test(h) ||
      /^fe[89ab][0-9a-f]?:/i.test(h))
  ) {
    return false;
  }
  return true;
}

async function fetchFollowingRedirectsWithIsolatedAuth(
  initialUrl: string,
  authHeaderValue: string,
  signal: AbortSignal
): Promise<Response> {
  const initialOrigin = new URL(initialUrl).origin;
  let currentUrl = initialUrl;

  for (let hop = 0; hop <= MAX_REDIRECTS; hop += 1) {
    const curOrigin = new URL(currentUrl).origin;
    const headers: Record<string, string> = {
      'User-Agent': 'RONA-Desktop-ModelHub/1.0',
    };
    if (authHeaderValue && curOrigin === initialOrigin) {
      headers.Authorization = authHeaderValue;
    }

    const res = await fetch(currentUrl, {
      method: 'GET',
      headers,
      redirect: 'manual',
      signal,
    });

    if (res.status >= 300 && res.status < 400) {
      const loc = res.headers.get('location');
      if (!loc) return res;
      const nextUrl = new URL(loc, currentUrl).toString();
      if (!isRedirectUrlSafe(nextUrl)) {
        throw new Error('허용되지 않은 다운로드 리디렉션 대상이 차단되었습니다.');
      }
      currentUrl = nextUrl;
      continue;
    }
    return res;
  }
  throw new Error('다운로드 리디렉션 횟수가 너무 많습니다.');
}

export class ModelHubDownloadManager {
  private activeJob: ModelHubDownloadJob | null = null;
  private latestJob: ModelHubDownloadJob | null = null;
  private activeAbort: AbortController | null = null;

  constructor(private readonly deps: ModelHubDownloadManagerDeps) {}

  isBusy(): boolean {
    return Boolean(
      this.activeJob &&
        (this.activeJob.status === 'queued' || this.activeJob.status === 'downloading')
    );
  }

  getStatus(): {
    busy: boolean;
    active: ModelHubDownloadJob | null;
    latest: ModelHubDownloadJob | null;
  } {
    return {
      busy: this.isBusy(),
      active: this.activeJob ? { ...this.activeJob } : null,
      latest: this.latestJob ? { ...this.latestJob } : null,
    };
  }

  private resolveTargetDir(category: ModelCategory): string {
    const cfg = this.deps.getConfig();
    const spec = CATEGORY_DIR_MAP[category];
    const configuredDirs = cfg[spec.configKey] ?? [];
    for (const d of configuredDirs) {
      const norm = normalizeFsPath(d);
      if (norm) {
        mkdirSync(norm, { recursive: true });
        return norm;
      }
    }
    const comfy = normalizeFsPath(cfg.comfyui_models_root);
    if (comfy) {
      const sub = path.join(comfy, spec.subdir);
      mkdirSync(sub, { recursive: true });
      return sub;
    }
    // Create default PC model directory under appRoot()/models/<subdir> and register in config
    const defaultDir = normalizeFsPath(path.join(appRoot(), 'models', spec.subdir));
    mkdirSync(defaultDir, { recursive: true });
    this.deps.applyConfig({
      [spec.configKey]: [...configuredDirs, defaultDir],
    } as Partial<ServerConfig>);
    return defaultDir;
  }

  startDownload(req: ModelHubDownloadRequest): ModelHubDownloadJob {
    if (this.isBusy()) {
      throw new Error('이미 다른 모델을 다운로드하는 중입니다.');
    }
    const rawUrl = String(req.url || '').trim();
    if (!rawUrl || !isTrustedModelHubDownloadUrl(rawUrl)) {
      throw new Error('허용된 공식 모델 허브(HTTPS) 다운로드 주소가 아닙니다.');
    }
    const fileName = sanitizeDownloadFileName(req.fileName || '');
    const category = normalizeDownloadCategory(req.category);
    const autoConvert = Boolean(
      req.autoConvertGguf &&
        (category === 'checkpoints' || category === 'diffusion_models') &&
        isConvertibleCheckpointFilename(fileName)
    );
    const normWt = autoConvert ? normalizeSdConvertWeightType(req.convertWeightType || 'q8_0') : null;
    if (autoConvert && !normWt) {
      throw new Error(`지원하지 않는 GGUF 양자화 등급입니다: ${String(req.convertWeightType || '')}`);
    }

    const displayName =
      String(req.displayName || '').trim() || path.basename(fileName, path.extname(fileName));

    const job: ModelHubDownloadJob = {
      id: `pcmdl-${randomUUID().slice(0, 12)}`,
      status: 'downloading',
      fileName,
      displayName,
      category,
      downloadedBytes: 0,
      totalBytes: 0,
      percent: 0,
      speedBytesPerSec: 0,
      savedModelId: '',
      savedRelativePath: '',
      savedSizeBytes: 0,
      autoConvertGguf: autoConvert,
      convertWeightType: normWt?.label || '',
      deleteSourceAfterConvert: Boolean(req.deleteSourceAfterConvert),
      convertJobId: '',
      convertError: null,
      message: `${fileName} 다운로드를 시작하는 중...`,
      error: null,
      createdAt: Date.now(),
      startedAt: Date.now(),
      finishedAt: null,
    };

    this.activeJob = job;
    this.latestJob = job;

    const ac = new AbortController();
    this.activeAbort = ac;

    void this.runDownload(job, rawUrl, req, ac).catch((err) => {
      this.deps.log(`PC 모델 다운로드 예외: ${err instanceof Error ? err.message : String(err)}`);
    });

    return { ...job };
  }

  cancelDownload(): { ok: boolean; cancelled: boolean; job: ModelHubDownloadJob | null } {
    if (!this.activeJob || (this.activeJob.status !== 'queued' && this.activeJob.status !== 'downloading')) {
      return { ok: true, cancelled: false, job: this.latestJob ? { ...this.latestJob } : null };
    }
    this.activeAbort?.abort();
    return { ok: true, cancelled: true, job: { ...this.activeJob } };
  }

  private async runDownload(
    job: ModelHubDownloadJob,
    rawUrl: string,
    req: ModelHubDownloadRequest,
    ac: AbortController
  ): Promise<void> {
    const targetDir = this.resolveTargetDir(job.category);
    const finalPath = path.join(targetDir, job.fileName);
    const partPath = path.join(targetDir, `.${job.fileName}.${job.id}.part`);

    try {
      const token = String(req.authToken || '').trim();
      const authHeader = token ? `Bearer ${token}` : '';
      const res = await fetchFollowingRedirectsWithIsolatedAuth(rawUrl, authHeader, ac.signal);
      if (!res.ok || !res.body) {
        job.httpStatus = res.status;
        if (res.status === 401 || res.status === 403) {
          throw new Error(`접근 토큰이 필요한 모델입니다 (HTTP ${res.status}). 설정에서 토큰을 확인해 주세요.`);
        }
        throw new Error(`모델 다운로드 실패 (HTTP ${res.status} ${res.statusText})`);
      }

      const contentLen = Number(res.headers.get('content-length') || 0);
      if (Number.isFinite(contentLen) && contentLen > 0) {
        job.totalBytes = contentLen;
      }

      const out = createWriteStream(partPath);
      const nodeStream = Readable.fromWeb(
        res.body as unknown as import('node:stream/web').ReadableStream<Uint8Array>
      );

      let lastTickAt = Date.now();
      let lastTickBytes = 0;

      await new Promise<void>((resolve, reject) => {
        const cleanup = () => {
          nodeStream.destroy();
          out.destroy();
        };
        const onAbort = () => {
          cleanup();
          reject(new DOMException('Aborted', 'AbortError'));
        };
        if (ac.signal.aborted) {
          onAbort();
          return;
        }
        ac.signal.addEventListener('abort', onAbort, { once: true });

        nodeStream.on('data', (chunk: Buffer) => {
          job.downloadedBytes += chunk.length;
          if (job.totalBytes > 0) {
            job.percent = Math.min(99, Math.round((job.downloadedBytes * 100) / job.totalBytes));
          }
          const now = Date.now();
          const dt = now - lastTickAt;
          if (dt >= 400) {
            job.speedBytesPerSec = Math.round(((job.downloadedBytes - lastTickBytes) * 1000) / dt);
            lastTickAt = now;
            lastTickBytes = job.downloadedBytes;
          }
          job.message = `다운로드 중: ${job.fileName}${job.totalBytes > 0 ? ` (${job.percent}%)` : ''}`;
        });

        nodeStream.on('error', (err) => {
          ac.signal.removeEventListener('abort', onAbort);
          out.destroy();
          reject(err);
        });
        out.on('error', (err) => {
          ac.signal.removeEventListener('abort', onAbort);
          nodeStream.destroy();
          reject(err);
        });
        out.on('finish', () => {
          ac.signal.removeEventListener('abort', onAbort);
          resolve();
        });

        nodeStream.pipe(out);
      });

      if (ac.signal.aborted) {
        throw new DOMException('Aborted', 'AbortError');
      }
      if (job.totalBytes > 0 && job.downloadedBytes < job.totalBytes) {
        throw new Error(`다운로드가 완료되지 않았습니다 (${job.downloadedBytes} / ${job.totalBytes} bytes).`);
      }

      if (existsSync(finalPath)) {
        rmSync(finalPath, { force: true });
      }
      renameSync(partPath, finalPath);

      const finalStat = statSync(finalPath);
      job.savedSizeBytes = finalStat.size;
      job.downloadedBytes = finalStat.size;
      job.totalBytes = Math.max(job.totalBytes, finalStat.size);
      job.percent = 100;

      // Rescan model catalog immediately
      const freshCatalog = this.deps.rescanModels();
      const normFinal = process.platform === 'win32' ? path.resolve(finalPath).toLowerCase() : path.resolve(finalPath);
      const matched: ModelEntry | undefined = freshCatalog.models.find((m) => {
        const cand = process.platform === 'win32' ? path.resolve(m.absolutePath).toLowerCase() : path.resolve(m.absolutePath);
        return cand === normFinal;
      });
      job.savedModelId = matched?.id || '';
      job.savedRelativePath = matched?.relativePath || job.fileName;

      // Chain automatic GGUF conversion if requested
      if (job.autoConvertGguf) {
        try {
          const converter = this.deps.getSdConverter();
          const convJob = converter.startConversion({
            modelId: job.savedModelId || undefined,
            internalAbsolutePath: finalPath,
            internalCategory: job.category,
            weightType: job.convertWeightType || 'q8_0',
            deleteSource: job.deleteSourceAfterConvert,
          });
          job.convertJobId = convJob.id;
          job.status = 'done';
          job.message = `다운로드 완료 — GGUF(${job.convertWeightType}) 자동 변환을 시작했습니다.`;
        } catch (convErr) {
          const cMsg = convErr instanceof Error ? convErr.message : String(convErr);
          job.convertError = cMsg;
          job.status = 'done';
          job.message = `다운로드 완료 (${job.fileName}) · 자동 GGUF 변환 건너뜀: ${cMsg}`;
        }
      } else {
        job.status = 'done';
        job.message = `다운로드 및 모델 등록 완료: ${job.fileName}`;
      }

      job.finishedAt = Date.now();
      this.deps.log(
        `PC 모델 허브 다운로드 완료: ${job.fileName} (${(job.savedSizeBytes / (1024 * 1024)).toFixed(1)} MB, id=${job.savedModelId || 'unindexed'}${
          job.convertJobId ? `, convertJobId=${job.convertJobId}` : ''
        })`
      );
    } catch (err) {
      if (existsSync(partPath)) {
        try {
          rmSync(partPath, { force: true });
        } catch {
          // ignore
        }
      }
      const isAbort =
        ac.signal.aborted || (err instanceof Error && err.name === 'AbortError');
      job.finishedAt = Date.now();
      if (isAbort) {
        job.status = 'cancelled';
        job.message = '다운로드가 취소되었으며 임시 파일을 정리했습니다.';
        job.error = null;
      } else {
        const msg = err instanceof Error ? err.message : String(err);
        job.status = 'error';
        job.error = msg;
        job.message = msg;
      }
    } finally {
      if (this.activeAbort === ac) this.activeAbort = null;
      if (this.activeJob?.id === job.id) {
        this.latestJob = { ...job };
        this.activeJob = null;
      }
    }
  }
}
