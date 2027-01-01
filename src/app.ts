import { existsSync, mkdirSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  appRoot,
  loadConfig,
  loadPresets,
  migrateLegacySdAttentionDefault,
  migrateLegacySdVaeOnCpuDefault,
  readRawStoredSdDefault,
  saveConfig,
  savePresets,
  sanitizeConfig,
} from './config';
import { probeRuntime, type RuntimeInfo } from './cudaRuntime';
import { detectCpu, detectGpu, recommendedLlmPreset, recommendedSdPreset, refreshVram } from './gpu';
import { getCachedModels, invalidateModelScanCache, MODEL_SCAN_CACHE_TTL_MS, scanModels } from './modelScanner';
import { ModelHubDownloadManager } from './modelHubDownloadManager';
import { SdModelConverter } from './sdModelConverter';
import { SyncStore } from './syncStore';
import type { CpuInfo, GpuInfo, ModelCatalog, PresetStore, ServerConfig } from './types';
import { ServerUpdater, type UpdaterOptions } from './updater';
import { VramManager } from './vramManager';

export const SERVER_VERSION = '1.0.106';

export interface AppContext {
  appVersion: string;
  config: ServerConfig;
  presets: PresetStore;
  catalog: ModelCatalog;
  gpu: GpuInfo;
  cpu: CpuInfo;
  runtime: RuntimeInfo;
  manager: VramManager;
  sdConverter: SdModelConverter;
  modelDownloader: ModelHubDownloadManager;
  syncStore: SyncStore;
  updater: ServerUpdater;
  requestShutdown?: () => Promise<void>;
  openFolder?: (dirPath: string) => Promise<{ ok: boolean; error?: string }>;
  startedAt: number;
  publicDir: string;
  logger: (msg: string) => void;
  rescan(): ModelCatalog;
  getModelsCatalog(forceRefresh?: boolean): ModelCatalog;
  invalidateModelCache(): void;
  refreshRuntime(): RuntimeInfo;
  refreshGpu(): Promise<GpuInfo>;
  triggerGpuRefresh(): void;
  getRecentServerLogs(limit?: number): string[];
  applyConfig(next: Partial<ServerConfig>): { config: ServerConfig; restartRequired: boolean };
  applyPresets(next: PresetStore): void;
  recommended(): { llm: ReturnType<typeof recommendedLlmPreset>; sd: ReturnType<typeof recommendedSdPreset> };
}

export function resolvePublicDir(): string {
  if (process.env.RONA_PC_SERVER_PUBLIC) return path.resolve(process.env.RONA_PC_SERVER_PUBLIC);
  const here = path.dirname(fileURLToPath(import.meta.url));
  const candidates = [path.resolve(here, '..', 'public'), path.resolve(here, 'public'), path.join(appRoot(), 'public')];
  return candidates.find((c) => existsSync(c)) || candidates[0];
}

export async function createContext(
  opts: {
    logger?: (msg: string) => void;
    configOverride?: Partial<ServerConfig>;
    updaterOptions?: Partial<UpdaterOptions>;
    requestShutdown?: () => Promise<void>;
    openFolder?: (dirPath: string) => Promise<{ ok: boolean; error?: string }>;
    appVersion?: string;
  } = {}
): Promise<AppContext> {
  const rawLogger = opts.logger ?? ((m: string) => console.log(`[rona-pc-server] ${m}`));
  const recentServerLogs: string[] = [];
  const logger = (msg: string) => {
    const ts = new Date().toISOString();
    recentServerLogs.push(`[${ts}] ${msg}`);
    if (recentServerLogs.length > 300) {
      recentServerLogs.splice(0, recentServerLogs.length - 300);
    }
    rawLogger(msg);
  };
  let gpuRefreshInFlight: Promise<GpuInfo> | null = null;
  let lastGpuRefreshAttemptAt = 0;
  const effectiveVersion = (opts.appVersion || opts.updaterOptions?.currentVersion || SERVER_VERSION).trim();
  let config = loadConfig();
  if (opts.configOverride) config = sanitizeConfig({ ...config, ...opts.configOverride }, config);
  let presets = loadPresets();
  const gpu = await detectGpu();
  const attnMigration = migrateLegacySdAttentionDefault(
    config,
    presets,
    readRawStoredSdDefault(),
    gpu.backend
  );
  if (attnMigration.flagUpdated || attnMigration.migrated) {
    config = attnMigration.config;
    presets = attnMigration.presets;
    saveConfig(config, attnMigration.migrated ? { sd_default: presets.sd_default } : undefined);
    if (attnMigration.migrated) {
      savePresets(presets);
      logger('[config] 기존 설정의 이미지 어텐션 기본값을 SageAttention(sage)으로 마이그레이션했습니다.');
    }
  }
  const vaeMigration = migrateLegacySdVaeOnCpuDefault(config, presets, gpu);
  if (vaeMigration.flagUpdated || vaeMigration.migrated) {
    config = vaeMigration.config;
    presets = vaeMigration.presets;
    saveConfig(config, vaeMigration.migrated ? { sd_default: presets.sd_default } : undefined);
    if (vaeMigration.migrated) {
      savePresets(presets);
      logger('[config] 6.5GB+ VRAM GPU 환경에 맞춰 기존 프리셋의 vae_on_cpu를 false로 보정했습니다.');
    }
  }
  const cpu = detectCpu();
  mkdirSync(config.outputs_dir, { recursive: true });

  const syncDir = path.join(path.dirname(config.outputs_dir), 'sync');
  const syncStore = new SyncStore(syncDir);

  const ctx: AppContext = {
    appVersion: effectiveVersion,
    config,
    presets,
    catalog: scanModels(config),
    gpu,
    cpu,
    runtime: probeRuntime(config.runtime_dir, gpu.backend, {
      llama: config.llama_binary_path,
      bmoe: config.bmoe_binary_path,
      sd: config.sd_binary_path,
      sdCli: config.sd_cli_binary_path,
    }),
    manager: undefined as unknown as VramManager,
    sdConverter: undefined as unknown as SdModelConverter,
    modelDownloader: undefined as unknown as ModelHubDownloadManager,
    syncStore,
    updater: new ServerUpdater({
      currentVersion: effectiveVersion,
      logger,
      ...(opts.updaterOptions || {}),
    }),
    requestShutdown: opts.requestShutdown,
    openFolder: opts.openFolder,
    startedAt: Date.now(),
    publicDir: resolvePublicDir(),
    logger,
    rescan() {
      invalidateModelScanCache();
      ctx.catalog = getCachedModels(ctx.config, { forceRefresh: true });
      return ctx.catalog;
    },
    getModelsCatalog(forceRefresh = false) {
      ctx.catalog = getCachedModels(ctx.config, {
        ttlMs: MODEL_SCAN_CACHE_TTL_MS,
        forceRefresh,
      });
      return ctx.catalog;
    },
    invalidateModelCache() {
      invalidateModelScanCache();
    },
    refreshRuntime() {
      ctx.runtime = probeRuntime(ctx.config.runtime_dir, ctx.gpu.backend, {
        llama: ctx.config.llama_binary_path,
        bmoe: ctx.config.bmoe_binary_path,
        sd: ctx.config.sd_binary_path,
        sdCli: ctx.config.sd_cli_binary_path,
      });
      return ctx.runtime;
    },
    async refreshGpu() {
      if (gpuRefreshInFlight) return gpuRefreshInFlight;
      lastGpuRefreshAttemptAt = Date.now();
      gpuRefreshInFlight = refreshVram(ctx.gpu)
        .then((nextGpu) => {
          ctx.gpu = nextGpu;
          return nextGpu;
        })
        .catch(() => ctx.gpu)
        .finally(() => {
          gpuRefreshInFlight = null;
        });
      return gpuRefreshInFlight;
    },
    triggerGpuRefresh() {
      if (gpuRefreshInFlight) return;
      if (Date.now() - lastGpuRefreshAttemptAt < 2500) return;
      void ctx.refreshGpu();
    },
    getRecentServerLogs(limit = 120) {
      const safeLimit = Math.min(300, Math.max(10, Math.round(limit || 120)));
      return recentServerLogs.slice(-safeLimit);
    },
    applyConfig(next) {
      const prev = ctx.config;
      const merged = sanitizeConfig({ ...prev, ...next }, prev);
      ctx.config = merged;
      saveConfig(merged);
      mkdirSync(merged.outputs_dir, { recursive: true });
      ctx.rescan();
      ctx.refreshRuntime();
      ctx.manager.rescheduleIdle();
      return { config: merged, restartRequired: merged.host !== prev.host || merged.port !== prev.port };
    },
    applyPresets(nextStore) {
      ctx.presets = nextStore;
      savePresets(nextStore);
      saveConfig(ctx.config, { llm_default: nextStore.llm_default, sd_default: nextStore.sd_default });
    },
    recommended() {
      return {
        llm: recommendedLlmPreset(ctx.cpu, ctx.gpu),
        sd: recommendedSdPreset(ctx.cpu, ctx.gpu, { logger }),
      };
    },
  };

  ctx.manager = new VramManager({
    getConfig: () => ctx.config,
    getCatalog: () => ctx.catalog,
    getPresets: () => ctx.presets,
    getRuntime: () => ctx.runtime,
    getGpu: () => ctx.gpu,
    log: (m) => logger(m),
  });
  ctx.sdConverter = new SdModelConverter({
    getConfig: () => ctx.config,
    getCatalog: () => ctx.getModelsCatalog(false),
    getRuntime: () => ctx.runtime,
    getRecommendedThreads: () => ctx.cpu.recommendedThreads,
    rescanModels: () => ctx.rescan(),
    unloadActiveEngines: () => ctx.manager.unloadAll(),
    log: (m) => logger(m),
  });
  ctx.modelDownloader = new ModelHubDownloadManager({
    getConfig: () => ctx.config,
    applyConfig: (patch) => ctx.applyConfig(patch),
    rescanModels: () => ctx.rescan(),
    getSdConverter: () => ctx.sdConverter,
    log: (m) => logger(m),
  });
  return ctx;
}
