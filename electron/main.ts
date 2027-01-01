import {
  app,
  BrowserWindow,
  clipboard,
  dialog,
  ipcMain,
  Menu,
  nativeImage,
  Notification,
  protocol,
  screen,
  session,
  shell,
  Tray,
} from 'electron';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, renameSync, rmSync, statSync, writeFileSync } from 'node:fs';
import type http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { inflateRawSync } from 'node:zlib';
import type { AppContext } from '../src/app';
import {
  bindPortWithRecovery,
  createDesktopDiagLogBuffer,
  runWithTimeout,
  waitUntilPortReleased,
} from '../src/desktopLifecycle';
import {
  EMBEDDED_WATCHDOG_FAILURE_THRESHOLD,
  EMBEDDED_WATCHDOG_PING_TIMEOUT_MS,
  createEmbeddedWatchdogController,
  isServerWorkBusy,
} from '../src/watchdogPolicy';
import {
  checkDesktopReleaseUpdate,
  downloadAndVerifyDesktopInstaller,
  launchSilentNsisUpdateAndRelaunch,
  verifyFileSha256,
  type DesktopBuildMeta,
  type DesktopUpdateCheckResult,
  type DesktopUpdateProgress,
} from '../src/desktopUpdater';
import {
  executeExternalHttpFetch,
  executeImageProxyRequest,
  type ExternalHttpFetchRequest,
  type ImageProxyRequestBody,
} from '../src/externalHttpProxy';
import {
  COMPANION_OVERLAY_DEFAULT_HEIGHT,
  COMPANION_OVERLAY_DEFAULT_WIDTH,
  COMPANION_OVERLAY_MIN_HEIGHT,
  COMPANION_OVERLAY_MIN_WIDTH,
  buildCompanionOverlayHostHtml,
  clampOverlayBoundsToWorkArea,
  defaultCompanionOverlaySettings,
  isAllowedCompanionOverlayAction,
  sanitizeCompanionOverlaySettings,
  stepCompanionRoaming,
  validateCompanionOverlayPayload,
  type CompanionOverlayAction,
  type CompanionOverlaySyncedState,
} from '../src/companionOverlayPolicy';
import type { CompanionOverlayBounds, DesktopSettings, DesktopWindowBounds, ServerConfig } from '../src/types';
import type { UpdaterOptions } from '../src/updater';
import type {
  DesktopPickDirectoryOptions,
  DesktopPickFileFilter,
  DesktopPickFileOptions,
  DesktopServerInfo,
} from './preload';

const APP_SCHEME = 'rona-desktop';
const APP_ORIGIN = `${APP_SCHEME}://app`;
const DEFAULT_WIDTH = 1280;
const DEFAULT_HEIGHT = 860;
const MIN_WIDTH = 960;
const MIN_HEIGHT = 680;
const IS_SMOKE_TEST = process.env.RONA_DESKTOP_SMOKE_TEST === '1';

const STATIC_MIME: Record<string, string> = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.avif': 'image/avif',
  '.gif': 'image/gif',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon',
  '.woff': 'font/woff',
  '.woff2': 'font/woff2',
  '.ttf': 'font/ttf',
  '.otf': 'font/otf',
  '.mp3': 'audio/mpeg',
  '.wav': 'audio/wav',
  '.ogg': 'audio/ogg',
  '.mp4': 'video/mp4',
  '.webm': 'video/webm',
  '.lua': 'text/plain; charset=utf-8',
  '.md': 'text/markdown; charset=utf-8',
  '.zip': 'application/zip',
  '.csv': 'text/csv; charset=utf-8',
  '.txt': 'text/plain; charset=utf-8',
  '.wasm': 'application/wasm',
};

interface ServerLibModule {
  SERVER_VERSION: string;
  createContext: (opts?: {
    logger?: (msg: string) => void;
    configOverride?: Partial<ServerConfig>;
    updaterOptions?: Partial<UpdaterOptions>;
    requestShutdown?: () => Promise<void>;
    openFolder?: (dirPath: string) => Promise<{ ok: boolean; error?: string }>;
    appVersion?: string;
  }) => Promise<AppContext>;
  createHttpServer: (ctx: AppContext) => http.Server;
  publicCatalog: (catalog: AppContext['catalog']) => {
    scannedAt: number;
    counts: Record<string, number>;
    warnings: string[];
    models: Array<{
      id: string;
      filename: string;
      displayName: string;
      category: string;
      relativePath: string;
      sizeBytes: number;
    }>;
  };
  defaultDesktopSettings: () => DesktopSettings;
  sanitizeDesktopSettings: (input: unknown, base?: DesktopSettings) => DesktopSettings;
  saveConfig: (cfg: ServerConfig) => void;
  voicesDir?: (customRoot?: string) => string;
  resolveRisuInstallDir?: (baseRoot?: string) => string;
  stopZonosServer?: () => Promise<void>;
  stopEmbeddingServer?: () => Promise<void>;
}

protocol.registerSchemesAsPrivileged([
  {
    scheme: APP_SCHEME,
    privileges: {
      standard: true,
      secure: true,
      supportFetchAPI: true,
      corsEnabled: true,
      stream: true,
    },
  },
]);

let mainWindow: BrowserWindow | null = null;
let companionOverlayWindow: BrowserWindow | null = null;
let tray: Tray | null = null;
let serverCtx: AppContext | null = null;
let httpServer: http.Server | null = null;
let serverLib: ServerLibModule | null = null;
let activePort = 8787;
let requestedPort = 8787;
let portConflict = false;
let portConflictMessage = '';
let lastStartupError = '';
const desktopDiagLogs = createDesktopDiagLogBuffer(300);

function logDesktopDiag(stage: string, message: string, level: 'info' | 'warn' | 'error' = 'info'): void {
  const line = desktopDiagLogs.record(stage, message);
  if (level === 'error') console.error(`[RONA Desktop] ${line}`);
  else if (level === 'warn') console.warn(`[RONA Desktop] ${line}`);
  else console.log(`[RONA Desktop] ${line}`);
}
let desktopSettings: DesktopSettings = {
  closeToTray: true,
  releaseWindowOnTrayMinimize: true,
  startMinimizedToTray: false,
  launchAtLogin: false,
  trayNoticeShown: false,
};
let isQuitting = false;
let shutdownPromise: Promise<void> | null = null;
let boundsSaveTimer: NodeJS.Timeout | null = null;
let companionOverlayBoundsSaveTimer: NodeJS.Timeout | null = null;
let companionOverlayRoamingTimer: NodeJS.Timeout | null = null;
let companionOverlayClickThroughTimer: NodeJS.Timeout | null = null;
let companionOverlayLastTickAt = 0;

const companionOverlayState: {
  alwaysOnTop: boolean;
  roaming: boolean;
  roamingPaused: boolean;
  clickThroughLocked: boolean;
  clickThroughIgnored: boolean;
  roamingDirection: 1 | -1;
  bounds: CompanionOverlayBounds;
  syncedState: CompanionOverlaySyncedState;
} = {
  alwaysOnTop: true,
  roaming: false,
  roamingPaused: false,
  clickThroughLocked: false,
  clickThroughIgnored: true,
  roamingDirection: 1,
  bounds: {
    width: COMPANION_OVERLAY_DEFAULT_WIDTH,
    height: COMPANION_OVERLAY_DEFAULT_HEIGHT,
  },
  syncedState: {},
};
let activeWebOtaDir: string | null = null;
let webOtaCheckTimer: NodeJS.Timeout | null = null;
let webOtaCheckInFlight = false;
let lastPublicDir = '';
let serverRestartInFlight: Promise<DesktopServerInfo> | null = null;
let embeddedServerWatchdogTimer: NodeJS.Timeout | null = null;
let watchdogConsecutiveFailures = 0;
const EMBEDDED_WATCHDOG_INTERVAL_MS = 15_000;
const RENDERER_RECOVERY_WINDOW_MS = 30_000;
const RENDERER_RECOVERY_MAX_ATTEMPTS = 3;
const UNRESPONSIVE_RELOAD_GRACE_MS = 8_000;
const rendererRecoveryTimestamps: number[] = [];
let rendererRecoveryTimer: NodeJS.Timeout | null = null;
let childProcessGoneListenerRegistered = false;

const WEB_OTA_COMPONENTS_URL =
  'https://github.com/Yun9409/RONA-AI/releases/download/kora-latest/kora-components.json';
const WEB_OTA_CHECK_INTERVAL_MS = 6 * 60 * 60 * 1000;

interface WebOtaState {
  sha: string;
  shortSha: string;
  appVersion: string;
  builtAt: string;
  bundledBuiltAt: string;
  appliedAt: string;
}

function resolveWebOtaRoot(): string {
  const localAppData = process.env.LOCALAPPDATA || path.join(os.homedir(), 'AppData', 'Local');
  return path.join(localAppData, 'rona-pc-server', 'web_ota');
}

function readWebOtaState(rootDir = resolveWebOtaRoot()): WebOtaState | null {
  const statePath = path.join(rootDir, 'state.json');
  if (!existsSync(statePath)) return null;
  try {
    const parsed = JSON.parse(readFileSync(statePath, 'utf8')) as Partial<WebOtaState>;
    if (parsed && typeof parsed.sha === 'string' && parsed.sha.trim()) {
      return {
        sha: parsed.sha.trim(),
        shortSha: typeof parsed.shortSha === 'string' ? parsed.shortSha.trim() : parsed.sha.trim().slice(0, 7),
        appVersion: typeof parsed.appVersion === 'string' ? parsed.appVersion : '',
        builtAt: typeof parsed.builtAt === 'string' ? parsed.builtAt : '',
        bundledBuiltAt: typeof parsed.bundledBuiltAt === 'string' ? parsed.bundledBuiltAt : '',
        appliedAt: typeof parsed.appliedAt === 'string' ? parsed.appliedAt : '',
      };
    }
  } catch {
    /* 손상된 상태 무시 */
  }
  return null;
}

function resolveActiveWebOtaDir(bundledMeta: DesktopBuildMeta): string | null {
  if (IS_SMOKE_TEST) return null;
  const rootDir = resolveWebOtaRoot();
  const currentDir = path.join(rootDir, 'current');
  const currentIndex = path.join(currentDir, 'index.html');
  if (!existsSync(currentIndex)) return null;
  const state = readWebOtaState(rootDir);
  if (!state) return null;
  // 새 .exe가 설치되어 내장 웹 번들이 기존 OTA보다 더 최신이면 이전 OTA 캐시를 무시합니다.
  const bundledMs = Date.parse(bundledMeta.builtAt || '');
  const otaMs = Date.parse(state.builtAt || '');
  if (Number.isFinite(bundledMs) && Number.isFinite(otaMs) && otaMs < bundledMs - 60_000) {
    return null;
  }
  return currentDir;
}

function isTrustedWebOtaBundleUrl(rawUrl: string): boolean {
  try {
    const u = new URL(rawUrl);
    if (u.protocol !== 'https:') return false;
    const host = u.hostname.toLowerCase();
    if (host === 'github.com') {
      return /^\/Yun9409\/RONA-AI\/releases\/download\//i.test(u.pathname);
    }
    return (
      host === 'objects.githubusercontent.com' ||
      host === 'release-assets.githubusercontent.com' ||
      host === 'github-releases.githubusercontent.com'
    );
  } catch {
    return false;
  }
}

function extractWebOtaZipToDir(zipBuf: Buffer, outDir: string): void {
  let eocdPos = -1;
  const minPos = Math.max(0, zipBuf.length - 65557);
  for (let i = zipBuf.length - 22; i >= minPos; i--) {
    if (zipBuf.readUInt32LE(i) === 0x06054b50) {
      eocdPos = i;
      break;
    }
  }
  if (eocdPos < 0) throw new Error('유효한 웹 업데이트 ZIP 아카이브가 아닙니다.');

  const totalEntries = zipBuf.readUInt16LE(eocdPos + 10);
  let pos = zipBuf.readUInt32LE(eocdPos + 16);
  const baseOut = path.resolve(outDir);

  for (let idx = 0; idx < totalEntries; idx++) {
    if (zipBuf.readUInt32LE(pos) !== 0x02014b50) {
      throw new Error('ZIP 중앙 디렉터리 시그니처 오류');
    }
    const method = zipBuf.readUInt16LE(pos + 10);
    const compSize = zipBuf.readUInt32LE(pos + 20);
    const nameLen = zipBuf.readUInt16LE(pos + 28);
    const extraLen = zipBuf.readUInt16LE(pos + 30);
    const commentLen = zipBuf.readUInt16LE(pos + 32);
    const localHeaderOffset = zipBuf.readUInt32LE(pos + 42);
    const rawName = zipBuf.subarray(pos + 46, pos + 46 + nameLen).toString('utf8').replace(/\\/g, '/');
    pos += 46 + nameLen + extraLen + commentLen;

    if (!rawName || rawName.endsWith('/')) continue;
    const cleanRel = rawName.replace(/^\/+/, '');
    if (cleanRel.includes('\0') || cleanRel.split('/').some((seg) => seg === '..')) continue;

    const target = path.resolve(baseOut, cleanRel);
    if (target !== baseOut && !target.startsWith(baseOut + path.sep)) continue;

    const lNameLen = zipBuf.readUInt16LE(localHeaderOffset + 26);
    const lExtraLen = zipBuf.readUInt16LE(localHeaderOffset + 28);
    const dataStart = localHeaderOffset + 30 + lNameLen + lExtraLen;
    const compSlice = zipBuf.subarray(dataStart, dataStart + compSize);
    const data = method === 0 ? compSlice : method === 8 ? inflateRawSync(compSlice) : null;
    if (!data) throw new Error(`지원하지 않는 ZIP 압축 방식(${method}): ${rawName}`);

    mkdirSync(path.dirname(target), { recursive: true });
    writeFileSync(target, data);
  }
}

async function checkAndApplyWebOtaInBackground(bundledMeta: DesktopBuildMeta): Promise<void> {
  if (IS_SMOKE_TEST || webOtaCheckInFlight || isQuitting) return;
  webOtaCheckInFlight = true;
  try {
    const manifestUrl = `${WEB_OTA_COMPONENTS_URL}?t=${Date.now()}`;
    const res = await fetch(manifestUrl, {
      headers: {
        Accept: 'application/json',
        'Cache-Control': 'no-cache',
        Pragma: 'no-cache',
        'User-Agent': `RONA-Desktop/${bundledMeta.appVersion || '1.0'}`,
      },
      redirect: 'follow',
      signal: AbortSignal.timeout(15_000),
    });
    if (!res.ok) return;
    const manifest = (await res.json()) as {
      appVersion?: string;
      builtAt?: string;
      webBundle?: { sha?: string; shortSha?: string; builtAt?: string; bundleUrl?: string; sha256?: string; zipSha256?: string };
    };
    const remoteSha = String(manifest?.webBundle?.sha || '').trim();
    const remoteBuiltAt = String(manifest?.webBundle?.builtAt || manifest?.builtAt || '').trim();
    const bundleUrl = String(manifest?.webBundle?.bundleUrl || '').trim();
    const expectedZipSha256 = String(
      manifest?.webBundle?.zipSha256 || manifest?.webBundle?.sha256 || ''
    )
      .trim()
      .toLowerCase();
    if (!remoteSha || !bundleUrl || !isTrustedWebOtaBundleUrl(bundleUrl)) return;

    const rootDir = resolveWebOtaRoot();
    const existingState = readWebOtaState(rootDir);
    if (existingState && existingState.sha === remoteSha && existsSync(path.join(rootDir, 'current', 'index.html'))) {
      return;
    }

    // 내장 번들이 이미 원격 웹 번들보다 최신이면 불필요한 다운로드를 건너뜁니다.
    const bundledMs = Date.parse(bundledMeta.builtAt || '');
    const remoteMs = Date.parse(remoteBuiltAt || '');
    if (Number.isFinite(bundledMs) && Number.isFinite(remoteMs) && remoteMs <= bundledMs + 60_000) {
      return;
    }

    const zipRes = await fetch(`${bundleUrl}${bundleUrl.includes('?') ? '&' : '?'}t=${Date.now()}`, {
      headers: {
        'Cache-Control': 'no-cache',
        'User-Agent': `RONA-Desktop/${bundledMeta.appVersion || '1.0'}`,
      },
      redirect: 'follow',
      signal: AbortSignal.timeout(60_000),
    });
    if (!zipRes.ok) return;
    const zipBuf = Buffer.from(await zipRes.arrayBuffer());
    if (expectedZipSha256) {
      if (!/^[0-9a-f]{64}$/.test(expectedZipSha256)) {
        throw new Error('웹 업데이트 매니페스트의 SHA-256 형식이 올바르지 않습니다.');
      }
      const actualZipSha256 = createHash('sha256').update(zipBuf).digest('hex');
      if (actualZipSha256 !== expectedZipSha256) {
        throw new Error(
          `웹 업데이트 번들 SHA-256 검증 실패 (기대=${expectedZipSha256.slice(0, 12)}, 실제=${actualZipSha256.slice(0, 12)})`
        );
      }
    }

    mkdirSync(rootDir, { recursive: true });
    const stagingDir = path.join(rootDir, `staging-${Date.now()}`);
    const currentDir = path.join(rootDir, 'current');
    const prevDir = path.join(rootDir, `prev-${Date.now()}`);
    try {
      mkdirSync(stagingDir, { recursive: true });
      extractWebOtaZipToDir(zipBuf, stagingDir);
      if (!existsSync(path.join(stagingDir, 'index.html'))) {
        throw new Error('웹 업데이트 번들에 index.html이 없습니다.');
      }
      if (existsSync(currentDir)) {
        renameSync(currentDir, prevDir);
      }
      renameSync(stagingDir, currentDir);
      if (existsSync(prevDir)) {
        rmSync(prevDir, { recursive: true, force: true });
      }
      const nextState: WebOtaState = {
        sha: remoteSha,
        shortSha: String(manifest?.webBundle?.shortSha || remoteSha.slice(0, 7)),
        appVersion: String(manifest?.appVersion || ''),
        builtAt: remoteBuiltAt,
        bundledBuiltAt: bundledMeta.builtAt || '',
        appliedAt: new Date().toISOString(),
      };
      writeFileSync(path.join(rootDir, 'state.json'), JSON.stringify(nextState, null, 2), 'utf8');
      activeWebOtaDir = currentDir;
      console.log(`[RONA Desktop] 백그라운드 웹 UI OTA 핫업데이트 완료: v${nextState.appVersion} (${nextState.shortSha})`);
      if (mainWindow && !mainWindow.isDestroyed()) {
        mainWindow.webContents.send('desktop:web-ota-updated', nextState);
      }
    } catch (swapErr) {
      rmSync(stagingDir, { recursive: true, force: true });
      if (!existsSync(currentDir) && existsSync(prevDir)) {
        try {
          renameSync(prevDir, currentDir);
        } catch {
          /* 롤백 실패 무시 */
        }
      }
      throw swapErr;
    }
  } catch (err) {
    console.warn('[RONA Desktop] 백그라운드 웹 UI OTA 확인 건너뜀:', err instanceof Error ? err.message : err);
  } finally {
    webOtaCheckInFlight = false;
  }
}

function startBackgroundWebOtaSync(bundledMeta: DesktopBuildMeta): void {
  if (IS_SMOKE_TEST) return;
  setTimeout(() => {
    void checkAndApplyWebOtaInBackground(bundledMeta);
  }, 5_000).unref();
  if (webOtaCheckTimer) clearInterval(webOtaCheckTimer);
  webOtaCheckTimer = setInterval(() => {
    void checkAndApplyWebOtaInBackground(bundledMeta);
  }, WEB_OTA_CHECK_INTERVAL_MS);
  webOtaCheckTimer.unref();
}

function resolveRepoRoot(): string {
  return path.resolve(__dirname, '..');
}

function readDesktopBuildMeta(): DesktopBuildMeta {
  const candidates = [
    path.join(resolvePublicDirForDesktop(), 'desktop', 'desktop-build-meta.json'),
    path.join(resolvePublicDirForDesktop(), 'desktop', 'desktop-ui', 'desktop-build-meta.json'),
    path.join(__dirname, 'desktop-ui', 'desktop-build-meta.json'),
    path.join(resolveRepoRoot(), 'desktop-ui', 'desktop-build-meta.json'),
  ];
  for (const p of candidates) {
    if (!existsSync(p)) continue;
    try {
      const parsed = JSON.parse(readFileSync(p, 'utf8')) as Partial<DesktopBuildMeta>;
      if (parsed && typeof parsed.appVersion === 'string') {
        return {
          appVersion: parsed.appVersion,
          builtAt: typeof parsed.builtAt === 'string' ? parsed.builtAt : '',
          releaseTag: typeof parsed.releaseTag === 'string' ? parsed.releaseTag : 'desktop-latest',
          webBundleSha256: typeof parsed.webBundleSha256 === 'string' ? parsed.webBundleSha256 : '',
        };
      }
    } catch {
      /* 다음 후보 시도 */
    }
  }
  const fallbackVersion = serverLib?.SERVER_VERSION || app.getVersion() || '1.0.0';
  let fallbackBuiltAt = '';
  try {
    const exePath = app.getPath('exe');
    if (exePath && existsSync(exePath)) {
      fallbackBuiltAt = statSync(exePath).mtime.toISOString();
    }
  } catch {
    /* 무시 */
  }
  return {
    appVersion: fallbackVersion,
    builtAt: fallbackBuiltAt,
    releaseTag: 'desktop-latest',
    webBundleSha256: '',
  };
}

function sendDesktopUpdateProgress(progress: DesktopUpdateProgress): void {
  if (mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.webContents.send('desktop:update-progress', progress);
  }
}

let updateInstallInFlight = false;

function resolvePublicDirForDesktop(): string {
  if (process.env.RONA_PC_SERVER_PUBLIC) {
    return path.resolve(process.env.RONA_PC_SERVER_PUBLIC);
  }
  const candidates = [
    app.isPackaged ? path.join(process.resourcesPath, 'public') : '',
    path.join(resolveRepoRoot(), 'public'),
  ].filter(Boolean);
  return candidates.find((p) => existsSync(p)) || candidates[0];
}

function resolveIconPath(): string {
  const repo = resolveRepoRoot();
  const candidates = [
    app.isPackaged ? path.join(process.resourcesPath, 'public', 'desktop', 'icon-512.png') : '',
    path.join(repo, 'electron', 'assets', 'icon.ico'),
    path.join(repo, 'electron', 'assets', 'icon.png'),
    path.join(resolvePublicDirForDesktop(), 'desktop', 'icon-512.png'),
    path.join(resolvePublicDirForDesktop(), 'desktop', 'icon-192.png'),
    path.join(repo, '..', 'RONA-AI', 'public', 'icon-512.png'),
  ].filter(Boolean);
  return candidates.find((p) => existsSync(p)) || '';
}

function createAppIconImage(): Electron.NativeImage {
  const iconPath = resolveIconPath();
  if (iconPath) {
    const img = nativeImage.createFromPath(iconPath);
    if (!img.isEmpty()) return img;
  }
  return nativeImage.createEmpty();
}

function createTrayIconImage(): Electron.NativeImage {
  const repo = resolveRepoRoot();
  const pngCandidates = [
    path.join(repo, 'electron', 'assets', 'icon.png'),
    path.join(resolvePublicDirForDesktop(), 'desktop', 'favicon-32.png'),
    path.join(resolvePublicDirForDesktop(), 'desktop', 'icon-192.png'),
    path.join(repo, 'electron', 'assets', 'icon.ico'),
    path.join(repo, '..', 'RONA-AI', 'public', 'icon-192.png'),
  ];
  for (const p of pngCandidates) {
    if (!existsSync(p)) continue;
    const img = nativeImage.createFromPath(p);
    if (!img.isEmpty()) {
      return process.platform === 'win32' ? img.resize({ width: 16, height: 16 }) : img.resize({ width: 22, height: 22 });
    }
  }
  return createAppIconImage();
}

function detectLanIp(): string {
  const ifaces = os.networkInterfaces();
  for (const entries of Object.values(ifaces)) {
    if (!entries) continue;
    for (const info of entries) {
      if (info.family === 'IPv4' && !info.internal && !info.address.startsWith('169.254.')) {
        return info.address;
      }
    }
  }
  return '127.0.0.1';
}

function getLocalBaseUrl(): string {
  return `http://127.0.0.1:${activePort}`;
}

function getLanBaseUrl(): string {
  const ip = detectLanIp();
  return `http://${ip}:${activePort}`;
}

function persistDesktopSettings(patch: Partial<DesktopSettings>): DesktopSettings {
  if (!serverLib) {
    desktopSettings = { ...desktopSettings, ...patch };
    return desktopSettings;
  }
  const next = serverLib.sanitizeDesktopSettings({ ...desktopSettings, ...patch }, desktopSettings);
  desktopSettings = next;
  if (serverCtx) {
    serverCtx.config = { ...serverCtx.config, desktop: next };
    serverLib.saveConfig(serverCtx.config);
  }
  applyLoginItemSettings(next);
  rebuildTrayMenu();
  broadcastDesktopSettings();
  return next;
}

function applyLoginItemSettings(settings: DesktopSettings): void {
  if (IS_SMOKE_TEST) return;
  if (process.platform !== 'win32' && process.platform !== 'darwin') return;
  try {
    const args: string[] = [];
    if (!app.isPackaged) {
      args.push(resolveRepoRoot());
    }
    if (settings.startMinimizedToTray) {
      args.push('--minimized');
    }
    app.setLoginItemSettings({
      openAtLogin: Boolean(settings.launchAtLogin),
      args,
    });
  } catch (err) {
    console.warn('[RONA Desktop] 자동 실행 설정 적용 실패:', err instanceof Error ? err.message : err);
  }
}

function broadcastDesktopSettings(): void {
  if (mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.webContents.send('desktop:settings-changed', desktopSettings);
  }
}

function showTrayBalloonOrNotice(title: string, content: string): void {
  if (IS_SMOKE_TEST) return;
  try {
    if (process.platform === 'win32' && tray && !tray.isDestroyed()) {
      tray.displayBalloon({
        title,
        content,
        iconType: 'info',
        noSound: true,
      });
      return;
    }
    if (Notification.isSupported()) {
      new Notification({ title, body: content }).show();
    }
  } catch {
    /* 알림 미지원 환경 무시 */
  }
}

function minimizeMainWindowToTray(targetWin?: BrowserWindow | null): void {
  const win = targetWin ?? mainWindow;
  if (!win || win.isDestroyed()) return;
  try {
    captureAndSaveWindowBounds();
  } catch {
    /* 창 좌표 저장 실패 무시 */
  }
  try {
    void session.defaultSession.clearCache().catch(() => undefined);
  } catch {
    /* Chromium 캐시 정리 실패 무시 */
  }
  if (desktopSettings.releaseWindowOnTrayMinimize !== false) {
    if (mainWindow === win) {
      mainWindow = null;
    }
    // Chromium 렌더러·GPU 프로세스 메모리를 즉시 반환하고 내장 서버·동기화·트레이는 유지합니다.
    win.destroy();
    return;
  }
  win.hide();
}

function showAndFocusMainWindow(): void {
  if (!mainWindow || mainWindow.isDestroyed()) {
    createMainWindow(true);
    return;
  }
  const wasHiddenOrMinimized = !mainWindow.isVisible() || mainWindow.isMinimized();
  if (mainWindow.isMinimized()) mainWindow.restore();
  mainWindow.show();
  mainWindow.focus();
  if (wasHiddenOrMinimized && !mainWindow.isDestroyed()) {
    mainWindow.webContents.send('desktop:window-restored');
  }
}

function isCompanionOverlayOpen(): boolean {
  return Boolean(companionOverlayWindow && !companionOverlayWindow.isDestroyed());
}

function getWorkAreaForPoint(x?: number, y?: number): Electron.Rectangle {
  try {
    if (typeof x === 'number' && Number.isFinite(x) && typeof y === 'number' && Number.isFinite(y)) {
      return screen.getDisplayNearestPoint({ x: Math.round(x), y: Math.round(y) }).workArea;
    }
    return screen.getPrimaryDisplay().workArea;
  } catch {
    return { x: 0, y: 0, width: 1280, height: 720 };
  }
}

function syncCompanionOverlayFromDesktopSettings(): void {
  const saved = sanitizeCompanionOverlaySettings(
    desktopSettings.companionOverlay,
    defaultCompanionOverlaySettings()
  );
  companionOverlayState.alwaysOnTop = saved.alwaysOnTop;
  companionOverlayState.roaming = saved.roaming;
  companionOverlayState.clickThroughLocked = Boolean(saved.clickThroughLocked);
  if (saved.bounds) {
    companionOverlayState.bounds = { ...saved.bounds };
  }
}

function buildCompanionOverlayStatePayload() {
  return {
    open: isCompanionOverlayOpen(),
    alwaysOnTop: companionOverlayState.alwaysOnTop,
    roaming: companionOverlayState.roaming,
    roamingPaused: companionOverlayState.roamingPaused,
    clickThroughLocked: companionOverlayState.clickThroughLocked,
    bounds: { ...companionOverlayState.bounds },
    syncedState: { ...companionOverlayState.syncedState },
  };
}

function broadcastCompanionOverlayState(): void {
  const snapshot = buildCompanionOverlayStatePayload();
  if (mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.webContents.send('desktop:companion-overlay:state-changed', snapshot);
  }
  if (companionOverlayWindow && !companionOverlayWindow.isDestroyed()) {
    companionOverlayWindow.webContents.send('desktop:companion-overlay:state-changed', snapshot);
  }
}

function broadcastCompanionOverlaySyncedState(): void {
  const synced = { ...companionOverlayState.syncedState };
  if (companionOverlayWindow && !companionOverlayWindow.isDestroyed()) {
    companionOverlayWindow.webContents.send('desktop:companion-overlay:synced-state', synced);
  }
}

function scheduleSaveCompanionOverlaySettings(): void {
  if (companionOverlayBoundsSaveTimer) clearTimeout(companionOverlayBoundsSaveTimer);
  companionOverlayBoundsSaveTimer = setTimeout(() => {
    companionOverlayBoundsSaveTimer = null;
    persistDesktopSettings({
      companionOverlay: {
        alwaysOnTop: companionOverlayState.alwaysOnTop,
        roaming: companionOverlayState.roaming,
        clickThroughLocked: companionOverlayState.clickThroughLocked,
        bounds: { ...companionOverlayState.bounds },
      },
    });
  }, 350);
}

function stopCompanionOverlayRoamingLoop(): void {
  if (companionOverlayRoamingTimer) {
    clearInterval(companionOverlayRoamingTimer);
    companionOverlayRoamingTimer = null;
  }
}

function startCompanionOverlayRoamingLoop(): void {
  stopCompanionOverlayRoamingLoop();
  if (!isCompanionOverlayOpen() || !companionOverlayState.roaming) return;
  companionOverlayLastTickAt = Date.now();
  companionOverlayRoamingTimer = setInterval(() => {
    if (isQuitting || !isCompanionOverlayOpen() || !companionOverlayState.roaming) {
      stopCompanionOverlayRoamingLoop();
      return;
    }
    const now = Date.now();
    const dtMs = Math.max(16, Math.min(120, now - companionOverlayLastTickAt));
    companionOverlayLastTickAt = now;
    if (companionOverlayState.roamingPaused) return;

    const win = companionOverlayWindow!;
    const curBounds = win.getBounds();
    const wa = getWorkAreaForPoint(
      curBounds.x + Math.round(curBounds.width / 2),
      curBounds.y + Math.round(curBounds.height / 2)
    );
    const step = stepCompanionRoaming(
      {
        x: curBounds.x,
        y: curBounds.y,
        width: curBounds.width,
        height: curBounds.height,
        direction: companionOverlayState.roamingDirection,
        enabled: companionOverlayState.roaming,
        paused: companionOverlayState.roamingPaused,
      },
      wa,
      dtMs
    );
    companionOverlayState.roamingDirection = step.direction;
    if (step.moved && !win.isDestroyed()) {
      win.setBounds(
        { x: step.x, y: step.y, width: curBounds.width, height: curBounds.height },
        false
      );
      companionOverlayState.bounds = {
        x: step.x,
        y: step.y,
        width: curBounds.width,
        height: curBounds.height,
      };
    }
  }, 33);
  companionOverlayRoamingTimer.unref();
}

function applyCompanionOverlayClickThrough(ignore: boolean, locked?: boolean): void {
  if (typeof locked === 'boolean') {
    companionOverlayState.clickThroughLocked = locked;
    scheduleSaveCompanionOverlaySettings();
  }
  const effectiveIgnore = companionOverlayState.clickThroughLocked ? false : ignore;

  if (companionOverlayClickThroughTimer) {
    clearTimeout(companionOverlayClickThroughTimer);
    companionOverlayClickThroughTimer = null;
  }

  const commit = (val: boolean) => {
    companionOverlayState.clickThroughIgnored = val;
    if (companionOverlayWindow && !companionOverlayWindow.isDestroyed()) {
      companionOverlayWindow.setIgnoreMouseEvents(val, val ? { forward: true } : undefined);
    }
  };

  if (!effectiveIgnore) {
    commit(false);
    return;
  }
  // Small debounce returning to click-through prevents border hover flicker
  companionOverlayClickThroughTimer = setTimeout(() => {
    companionOverlayClickThroughTimer = null;
    if (!companionOverlayState.clickThroughLocked) {
      commit(true);
    }
  }, 85);
}

function setCompanionOverlayBoundsClamped(nextBounds: Partial<CompanionOverlayBounds>): void {
  const cur = isCompanionOverlayOpen() ? companionOverlayWindow!.getBounds() : companionOverlayState.bounds;
  const merged = {
    x: nextBounds.x ?? cur.x,
    y: nextBounds.y ?? cur.y,
    width: nextBounds.width ?? cur.width,
    height: nextBounds.height ?? cur.height,
  };
  const wa = getWorkAreaForPoint(
    (merged.x ?? 0) + Math.round((merged.width ?? COMPANION_OVERLAY_DEFAULT_WIDTH) / 2),
    (merged.y ?? 0) + Math.round((merged.height ?? COMPANION_OVERLAY_DEFAULT_HEIGHT) / 2)
  );
  const clamped = clampOverlayBoundsToWorkArea(merged, wa);
  companionOverlayState.bounds = clamped;
  if (companionOverlayWindow && !companionOverlayWindow.isDestroyed()) {
    companionOverlayWindow.setBounds(clamped, false);
  }
  scheduleSaveCompanionOverlaySettings();
}

function openCompanionOverlayWindow(opts?: {
  syncState?: CompanionOverlaySyncedState;
  bounds?: Partial<CompanionOverlayBounds>;
}): void {
  if (opts?.syncState) {
    companionOverlayState.syncedState = {
      ...companionOverlayState.syncedState,
      ...opts.syncState,
    };
  }
  if (opts?.bounds) {
    companionOverlayState.bounds = {
      ...companionOverlayState.bounds,
      ...opts.bounds,
    };
  }

  if (companionOverlayWindow && !companionOverlayWindow.isDestroyed()) {
    if (opts?.bounds) {
      setCompanionOverlayBoundsClamped(opts.bounds);
    }
    companionOverlayWindow.showInactive();
    broadcastCompanionOverlaySyncedState();
    broadcastCompanionOverlayState();
    rebuildTrayMenu();
    return;
  }

  const targetCenterX =
    typeof companionOverlayState.bounds.x === 'number'
      ? companionOverlayState.bounds.x + Math.round(companionOverlayState.bounds.width / 2)
      : undefined;
  const targetCenterY =
    typeof companionOverlayState.bounds.y === 'number'
      ? companionOverlayState.bounds.y + Math.round(companionOverlayState.bounds.height / 2)
      : undefined;
  const wa = getWorkAreaForPoint(targetCenterX, targetCenterY);
  const clamped = clampOverlayBoundsToWorkArea(companionOverlayState.bounds, wa);
  companionOverlayState.bounds = clamped;

  const win = new BrowserWindow({
    title: 'RONA 동반자',
    x: clamped.x,
    y: clamped.y,
    width: clamped.width,
    height: clamped.height,
    minWidth: COMPANION_OVERLAY_MIN_WIDTH,
    minHeight: COMPANION_OVERLAY_MIN_HEIGHT,
    transparent: true,
    frame: false,
    thickFrame: false,
    alwaysOnTop: companionOverlayState.alwaysOnTop,
    skipTaskbar: true,
    hasShadow: false,
    resizable: false,
    backgroundColor: '#00000000',
    show: false,
    webPreferences: {
      preload: path.join(__dirname, 'companionOverlayPreload.cjs'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      spellcheck: false,
    },
  });

  win.setBackgroundColor('#00000000');
  win.setAlwaysOnTop(companionOverlayState.alwaysOnTop, 'floating');
  win.setIgnoreMouseEvents(
    !companionOverlayState.clickThroughLocked,
    !companionOverlayState.clickThroughLocked ? { forward: true } : undefined
  );
  companionOverlayState.clickThroughIgnored = !companionOverlayState.clickThroughLocked;

  win.webContents.setWindowOpenHandler(() => ({ action: 'deny' }));
  win.webContents.on('will-navigate', (event, url) => {
    if (url !== `${APP_ORIGIN}/__companion-overlay__`) {
      event.preventDefault();
    }
  });

  win.once('ready-to-show', () => {
    if (win.isDestroyed()) return;
    if (!IS_SMOKE_TEST) {
      win.showInactive();
    }
    if (companionOverlayState.roaming) {
      startCompanionOverlayRoamingLoop();
    }
    broadcastCompanionOverlayState();
  });

  const captureOverlayBounds = () => {
    if (win.isDestroyed()) return;
    const b = win.getBounds();
    const displayWa = getWorkAreaForPoint(
      b.x + Math.round(b.width / 2),
      b.y + Math.round(b.height / 2)
    );
    companionOverlayState.bounds = clampOverlayBoundsToWorkArea(b, displayWa);
    scheduleSaveCompanionOverlaySettings();
  };
  win.on('move', captureOverlayBounds);
  win.on('resize', captureOverlayBounds);
  win.on('closed', () => {
    if (companionOverlayWindow === win) {
      companionOverlayWindow = null;
    }
    stopCompanionOverlayRoamingLoop();
    if (companionOverlayClickThroughTimer) {
      clearTimeout(companionOverlayClickThroughTimer);
      companionOverlayClickThroughTimer = null;
    }
    broadcastCompanionOverlayState();
    rebuildTrayMenu();
  });

  companionOverlayWindow = win;
  void win.loadURL(`${APP_ORIGIN}/__companion-overlay__`);
  broadcastCompanionOverlayState();
  rebuildTrayMenu();
}

function closeCompanionOverlayWindow(): void {
  stopCompanionOverlayRoamingLoop();
  if (companionOverlayClickThroughTimer) {
    clearTimeout(companionOverlayClickThroughTimer);
    companionOverlayClickThroughTimer = null;
  }
  const win = companionOverlayWindow;
  companionOverlayWindow = null;
  if (win && !win.isDestroyed()) {
    win.close();
  }
  broadcastCompanionOverlayState();
  rebuildTrayMenu();
}

function handleCompanionOverlayInvoke(
  rawAction: unknown,
  rawPayload: unknown
): { ok: boolean; data?: unknown; error?: string } {
  if (!isAllowedCompanionOverlayAction(rawAction)) {
    return { ok: false, error: '허용되지 않은 컴패니언 오버레이 액션입니다.' };
  }
  const action: CompanionOverlayAction = rawAction;
  const check = validateCompanionOverlayPayload(action, rawPayload);
  if (!check.ok) {
    return { ok: false, error: check.error };
  }
  const payload = check.payload ?? {};

  switch (action) {
    case 'ping':
      return {
        ok: true,
        data: {
          supported: true,
          state: buildCompanionOverlayStatePayload(),
        },
      };
    case 'get-state':
      return { ok: true, data: buildCompanionOverlayStatePayload() };
    case 'open':
      openCompanionOverlayWindow({
        syncState: payload.syncState as CompanionOverlaySyncedState | undefined,
        bounds: payload.bounds as Partial<CompanionOverlayBounds> | undefined,
      });
      return { ok: true, data: buildCompanionOverlayStatePayload() };
    case 'close':
      closeCompanionOverlayWindow();
      return { ok: true, data: buildCompanionOverlayStatePayload() };
    case 'set-bounds':
      setCompanionOverlayBoundsClamped(payload as Partial<CompanionOverlayBounds>);
      broadcastCompanionOverlayState();
      return { ok: true, data: buildCompanionOverlayStatePayload() };
    case 'move-by': {
      const dx = Number(payload.dx || 0);
      const dy = Number(payload.dy || 0);
      const cur = isCompanionOverlayOpen()
        ? companionOverlayWindow!.getBounds()
        : clampOverlayBoundsToWorkArea(companionOverlayState.bounds, getWorkAreaForPoint());
      setCompanionOverlayBoundsClamped({
        x: cur.x + dx,
        y: cur.y + dy,
        width: cur.width,
        height: cur.height,
      });
      return { ok: true, data: buildCompanionOverlayStatePayload() };
    }
    case 'set-always-on-top': {
      const alwaysOnTop = Boolean(payload.alwaysOnTop);
      companionOverlayState.alwaysOnTop = alwaysOnTop;
      if (companionOverlayWindow && !companionOverlayWindow.isDestroyed()) {
        companionOverlayWindow.setAlwaysOnTop(alwaysOnTop, alwaysOnTop ? 'floating' : 'normal');
      }
      scheduleSaveCompanionOverlaySettings();
      broadcastCompanionOverlayState();
      return { ok: true, data: buildCompanionOverlayStatePayload() };
    }
    case 'set-click-through': {
      const ignore = Boolean(payload.ignore);
      const locked = typeof payload.locked === 'boolean' ? payload.locked : undefined;
      applyCompanionOverlayClickThrough(ignore, locked);
      if (locked !== undefined) {
        broadcastCompanionOverlayState();
      }
      return { ok: true, data: buildCompanionOverlayStatePayload() };
    }
    case 'set-roaming': {
      const enabled = Boolean(payload.enabled);
      const paused = typeof payload.paused === 'boolean' ? payload.paused : false;
      const changedMode = companionOverlayState.roaming !== enabled;
      companionOverlayState.roaming = enabled;
      companionOverlayState.roamingPaused = paused;
      if (enabled && isCompanionOverlayOpen()) {
        startCompanionOverlayRoamingLoop();
      } else if (!enabled) {
        stopCompanionOverlayRoamingLoop();
      }
      if (changedMode) {
        scheduleSaveCompanionOverlaySettings();
        rebuildTrayMenu();
      }
      broadcastCompanionOverlayState();
      return { ok: true, data: buildCompanionOverlayStatePayload() };
    }
    case 'sync-state': {
      companionOverlayState.syncedState = {
        ...companionOverlayState.syncedState,
        ...(payload as CompanionOverlaySyncedState),
      };
      broadcastCompanionOverlaySyncedState();
      return { ok: true, data: buildCompanionOverlayStatePayload() };
    }
    case 'focus-main':
      showAndFocusMainWindow();
      return { ok: true, data: buildCompanionOverlayStatePayload() };
  }
}

function readZipBundleForOverlayFallback(zipPath: string): {
  entryPath: string;
  entryHtml: string;
  files: Record<string, { path: string; mime: string; content: string }>;
} | null {
  if (!existsSync(zipPath)) return null;
  try {
    const zipBuf = readFileSync(zipPath);
    let eocdPos = -1;
    const minPos = Math.max(0, zipBuf.length - 65557);
    for (let i = zipBuf.length - 22; i >= minPos; i--) {
      if (zipBuf.readUInt32LE(i) === 0x06054b50) {
        eocdPos = i;
        break;
      }
    }
    if (eocdPos < 0) return null;
    const totalEntries = zipBuf.readUInt16LE(eocdPos + 10);
    let pos = zipBuf.readUInt32LE(eocdPos + 16);
    let entryHtml = '';
    const files: Record<string, { path: string; mime: string; content: string }> = {};

    for (let idx = 0; idx < totalEntries; idx++) {
      if (zipBuf.readUInt32LE(pos) !== 0x02014b50) break;
      const method = zipBuf.readUInt16LE(pos + 10);
      const compSize = zipBuf.readUInt32LE(pos + 20);
      const nameLen = zipBuf.readUInt16LE(pos + 28);
      const extraLen = zipBuf.readUInt16LE(pos + 30);
      const commentLen = zipBuf.readUInt16LE(pos + 32);
      const localHeaderOffset = zipBuf.readUInt32LE(pos + 42);
      const rawName = zipBuf.subarray(pos + 46, pos + 46 + nameLen).toString('utf8').replace(/\\/g, '/').replace(/^\/+/, '');
      pos += 46 + nameLen + extraLen + commentLen;
      if (!rawName || rawName.endsWith('/')) continue;

      const lNameLen = zipBuf.readUInt16LE(localHeaderOffset + 26);
      const lExtraLen = zipBuf.readUInt16LE(localHeaderOffset + 28);
      const dataStart = localHeaderOffset + 30 + lNameLen + lExtraLen;
      const compSlice = zipBuf.subarray(dataStart, dataStart + compSize);
      const data = method === 0 ? compSlice : method === 8 ? inflateRawSync(compSlice) : null;
      if (!data) continue;

      const lower = rawName.toLowerCase();
      if (lower === 'index.html') {
        entryHtml = data.toString('utf8');
      } else if (lower.endsWith('.js') || lower.endsWith('.mjs') || lower.endsWith('.css') || lower.endsWith('.json')) {
        const ext = path.extname(lower);
        files[rawName] = {
          path: rawName,
          mime: STATIC_MIME[ext] || 'text/plain',
          content: data.toString('utf8'),
        };
      }
    }
    if (!entryHtml) return null;
    return { entryPath: 'index.html', entryHtml, files };
  } catch {
    return null;
  }
}

function buildTrayTooltip(): string {
  const backend = (serverCtx?.gpu.backend || 'cuda').toUpperCase();
  const label = backend === 'CUDA' ? 'CUDA' : backend;
  return `RONA Desktop · ${label} 서버 실행 중 (포트 ${activePort})`;
}

function rebuildTrayMenu(): void {
  if (!tray || tray.isDestroyed()) return;
  tray.setToolTip(buildTrayTooltip());
  const overlayOpen = isCompanionOverlayOpen();
  const menu = Menu.buildFromTemplate([
    {
      label: 'RONA 열기',
      click: () => showAndFocusMainWindow(),
    },
    {
      label: overlayOpen ? '플로팅 컴패니언 닫기' : '플로팅 컴패니언 열기',
      click: () => {
        if (isCompanionOverlayOpen()) {
          closeCompanionOverlayWindow();
        } else {
          openCompanionOverlayWindow();
        }
      },
    },
    {
      label: '컴패니언 로밍 모드',
      type: 'checkbox',
      checked: companionOverlayState.roaming,
      click: (menuItem) => {
        handleCompanionOverlayInvoke('set-roaming', {
          enabled: menuItem.checked,
          paused: false,
        });
      },
    },
    {
      label: 'RONA 창으로 복귀',
      click: () => {
        closeCompanionOverlayWindow();
        showAndFocusMainWindow();
      },
    },
    { type: 'separator' },
    {
      label: 'PC 서버 주소 복사',
      click: () => {
        const url = getLanBaseUrl();
        clipboard.writeText(url);
        showTrayBalloonOrNotice('PC 서버 주소 복사됨', `${url}\n모바일 RONA 설정에서 이 주소로 연결할 수 있습니다.`);
      },
    },
    { type: 'separator' },
    {
      label: '트레이 상주 유지',
      type: 'checkbox',
      checked: desktopSettings.closeToTray,
      click: (menuItem) => {
        persistDesktopSettings({ closeToTray: menuItem.checked });
      },
    },
    { type: 'separator' },
    {
      label: '앱 종료',
      click: () => {
        void performFullQuit();
      },
    },
  ]);
  tray.setContextMenu(menu);
}

function setupTray(): void {
  if (tray && !tray.isDestroyed()) {
    rebuildTrayMenu();
    return;
  }
  const icon = createTrayIconImage();
  tray = new Tray(icon);
  tray.setToolTip(buildTrayTooltip());
  tray.on('click', () => showAndFocusMainWindow());
  tray.on('double-click', () => showAndFocusMainWindow());
  rebuildTrayMenu();
}

function resolveInitialWindowBounds(): DesktopWindowBounds {
  const saved = desktopSettings.windowBounds;
  const width = Math.max(MIN_WIDTH, Math.min(saved?.width ?? DEFAULT_WIDTH, 4096));
  const height = Math.max(MIN_HEIGHT, Math.min(saved?.height ?? DEFAULT_HEIGHT, 2400));
  if (typeof saved?.x === 'number' && typeof saved?.y === 'number') {
    const displays = screen.getAllDisplays();
    const visibleOnAny = displays.some((d) => {
      const wa = d.workArea;
      return (
        saved.x! + 80 >= wa.x &&
        saved.x! <= wa.x + wa.width - 80 &&
        saved.y! + 40 >= wa.y &&
        saved.y! <= wa.y + wa.height - 40
      );
    });
    if (visibleOnAny) {
      return {
        x: saved.x,
        y: saved.y,
        width,
        height,
        maximized: Boolean(saved.maximized),
      };
    }
  }
  return { width, height, maximized: Boolean(saved?.maximized) };
}

function captureAndSaveWindowBounds(): void {
  if (!mainWindow || mainWindow.isDestroyed()) return;
  const maximized = mainWindow.isMaximized();
  const bounds = maximized ? mainWindow.getNormalBounds() : mainWindow.getBounds();
  if (bounds.width < MIN_WIDTH || bounds.height < MIN_HEIGHT) return;
  persistDesktopSettings({
    windowBounds: {
      x: bounds.x,
      y: bounds.y,
      width: bounds.width,
      height: bounds.height,
      maximized,
    },
  });
}

function scheduleSaveWindowBounds(): void {
  if (boundsSaveTimer) clearTimeout(boundsSaveTimer);
  boundsSaveTimer = setTimeout(() => {
    boundsSaveTimer = null;
    captureAndSaveWindowBounds();
  }, 450);
}

function isExternalHttpUrl(rawUrl: string): boolean {
  try {
    const parsed = new URL(rawUrl);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return false;
    const isLoopbackServer =
      (parsed.hostname === '127.0.0.1' || parsed.hostname === 'localhost') &&
      Number(parsed.port || (parsed.protocol === 'https:' ? 443 : 80)) === activePort;
    return !isLoopbackServer;
  } catch {
    return false;
  }
}

function resolveMainWindowEntryUrl(): string {
  const desktopIndex = path.join(resolvePublicDirForDesktop(), 'desktop', 'index.html');
  return existsSync(desktopIndex) ? `${APP_ORIGIN}/` : `${getLocalBaseUrl()}/`;
}

function scheduleMainWindowRecovery(win: BrowserWindow, cause: string): void {
  if (isQuitting || win.isDestroyed()) return;
  const now = Date.now();
  while (
    rendererRecoveryTimestamps.length > 0 &&
    now - rendererRecoveryTimestamps[0] > RENDERER_RECOVERY_WINDOW_MS
  ) {
    rendererRecoveryTimestamps.shift();
  }
  if (rendererRecoveryTimestamps.length >= RENDERER_RECOVERY_MAX_ATTEMPTS) {
    logDesktopDiag(
      'renderer-recovery',
      `자동 복구 한도(${RENDERER_RECOVERY_MAX_ATTEMPTS}회/${RENDERER_RECOVERY_WINDOW_MS / 1000}초) 초과로 무한 재시작을 중단합니다 (${cause})`,
      'error'
    );
    return;
  }
  if (rendererRecoveryTimer) {
    clearTimeout(rendererRecoveryTimer);
    rendererRecoveryTimer = null;
  }
  rendererRecoveryTimestamps.push(now);
  const attempt = rendererRecoveryTimestamps.length;
  logDesktopDiag(
    'renderer-recovery',
    `화면 비정상 종료(${cause}) 감지 — ${attempt}/${RENDERER_RECOVERY_MAX_ATTEMPTS}차 안전 리로드를 예약합니다.`,
    'warn'
  );
  rendererRecoveryTimer = setTimeout(() => {
    rendererRecoveryTimer = null;
    if (isQuitting || win.isDestroyed()) return;
    try {
      const targetUrl = resolveMainWindowEntryUrl();
      logDesktopDiag('renderer-recovery', `메인 창 안전 리로드 실행: ${targetUrl} (${cause})`, 'warn');
      void win.loadURL(targetUrl).catch((err) => {
        logDesktopDiag(
          'renderer-recovery',
          `안전 리로드 실패: ${err instanceof Error ? err.message : String(err)}`,
          'error'
        );
      });
    } catch (err) {
      logDesktopDiag(
        'renderer-recovery',
        `안전 리로드 중 예외: ${err instanceof Error ? err.message : String(err)}`,
        'error'
      );
    }
  }, 500);
}

function createMainWindow(forceShow = false): BrowserWindow {
  const initialBounds = resolveInitialWindowBounds();
  const startHidden = !forceShow && (desktopSettings.startMinimizedToTray || process.argv.includes('--minimized'));
  const appIcon = createAppIconImage();

  const win = new BrowserWindow({
    title: 'RONA Desktop',
    width: initialBounds.width,
    height: initialBounds.height,
    ...(initialBounds.x !== undefined ? { x: initialBounds.x } : {}),
    ...(initialBounds.y !== undefined ? { y: initialBounds.y } : {}),
    minWidth: MIN_WIDTH,
    minHeight: MIN_HEIGHT,
    show: false,
    autoHideMenuBar: true,
    backgroundColor: '#0F1117',
    ...(appIcon.isEmpty() ? {} : { icon: appIcon }),
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      spellcheck: false,
    },
  });

  let unresponsiveReloadTimer: NodeJS.Timeout | null = null;
  const clearUnresponsiveTimer = () => {
    if (unresponsiveReloadTimer) {
      clearTimeout(unresponsiveReloadTimer);
      unresponsiveReloadTimer = null;
    }
  };

  win.webContents.on('render-process-gone', (_event, details) => {
    clearUnresponsiveTimer();
    const reason = details?.reason || 'unknown';
    const exitCode = typeof details?.exitCode === 'number' ? details.exitCode : -1;
    logDesktopDiag(
      'render-process-gone',
      `렌더러 프로세스 종료 감지 (reason=${reason}, exitCode=${exitCode})`,
      reason === 'clean-exit' ? 'info' : 'error'
    );
    if (reason === 'clean-exit' || isQuitting) return;
    scheduleMainWindowRecovery(win, `render-process-gone:${reason}`);
  });

  win.on('unresponsive', () => {
    logDesktopDiag(
      'window-unresponsive',
      `메인 창 응답 없음 감지 — ${UNRESPONSIVE_RELOAD_GRACE_MS / 1000}초 내 미복구 시 자동 리로드합니다.`,
      'warn'
    );
    clearUnresponsiveTimer();
    unresponsiveReloadTimer = setTimeout(() => {
      unresponsiveReloadTimer = null;
      if (isQuitting || win.isDestroyed()) return;
      scheduleMainWindowRecovery(win, 'window-unresponsive');
    }, UNRESPONSIVE_RELOAD_GRACE_MS);
  });

  win.on('responsive', () => {
    if (unresponsiveReloadTimer) {
      clearUnresponsiveTimer();
      logDesktopDiag('window-unresponsive', '메인 창 응답이 정상 복구되어 자동 리로드를 취소했습니다.', 'info');
    }
  });

  if (!childProcessGoneListenerRegistered) {
    childProcessGoneListenerRegistered = true;
    app.on('child-process-gone', (_event, details) => {
      const procType = details?.type || 'unknown';
      const reason = details?.reason || 'unknown';
      const exitCode = typeof details?.exitCode === 'number' ? details.exitCode : -1;
      const serviceName = details?.serviceName ? `, service=${details.serviceName}` : '';
      logDesktopDiag(
        'child-process-gone',
        `하위 프로세스 종료 감지 (type=${procType}, reason=${reason}, exitCode=${exitCode}${serviceName})`,
        reason === 'clean-exit' ? 'info' : 'error'
      );
      if (reason === 'clean-exit' || isQuitting) return;
      if (
        (procType === 'GPU' || procType === 'Utility') &&
        mainWindow &&
        !mainWindow.isDestroyed()
      ) {
        scheduleMainWindowRecovery(mainWindow, `child-process-gone:${procType}:${reason}`);
      }
    });
  }

  Menu.setApplicationMenu(null);

  win.once('ready-to-show', () => {
    if (startHidden) return;
    if (initialBounds.maximized) {
      win.maximize();
    }
    win.show();
    if (!IS_SMOKE_TEST) {
      win.focus();
    }
  });

  win.on('resize', scheduleSaveWindowBounds);
  win.on('move', scheduleSaveWindowBounds);
  win.on('maximize', scheduleSaveWindowBounds);
  win.on('unmaximize', scheduleSaveWindowBounds);
  win.on('restore', () => {
    if (!win.isDestroyed()) {
      win.webContents.send('desktop:window-restored');
    }
  });

  win.on('close', (event) => {
    captureAndSaveWindowBounds();
    if (!isQuitting && desktopSettings.closeToTray) {
      event.preventDefault();
      if (!desktopSettings.trayNoticeShown) {
        persistDesktopSettings({ trayNoticeShown: true });
        showTrayBalloonOrNotice(
          'RONA Desktop이 시스템 트레이에서 실행 중입니다',
          '로컬 CUDA 서버와 모바일 연동이 유지됩니다. 종료하려면 트레이 아이콘 우클릭 메뉴에서 앱 종료를 선택하세요.'
        );
      }
      minimizeMainWindowToTray(win);
    }
  });

  win.on('closed', () => {
    clearUnresponsiveTimer();
    if (mainWindow === win) mainWindow = null;
  });

  win.webContents.setWindowOpenHandler(({ url }) => {
    if (isExternalHttpUrl(url)) {
      void shell.openExternal(url);
    }
    return { action: 'deny' };
  });

  win.webContents.on('will-navigate', (event, url) => {
    if (url.startsWith(`${APP_ORIGIN}/`) || url === APP_ORIGIN) return;
    if (isExternalHttpUrl(url)) {
      event.preventDefault();
      void shell.openExternal(url);
    }
  });

  mainWindow = win;

  void win.loadURL(resolveMainWindowEntryUrl());

  return win;
}

function registerDesktopCorsHeaders(): void {
  const trackedRequests = new Map<number, { origin: string; reqHeaders: string; isOptions: boolean }>();
  const defaultAllowHeaders =
    'Authorization, Content-Type, Accept, X-Requested-With, Cache-Control, Pragma, User-Agent, Range, X-Title, HTTP-Referer';

  const isLocalServerUrl = (rawUrl: string): boolean => {
    try {
      const u = new URL(rawUrl);
      if (u.protocol !== 'http:' && u.protocol !== 'https:') return true;
      const h = u.hostname.toLowerCase();
      return h === '127.0.0.1' || h === 'localhost' || h === '::1';
    } catch {
      return true;
    }
  };

  const isRendererOrigin = (originVal?: string | null): boolean => {
    if (!originVal) return false;
    return originVal === APP_ORIGIN || originVal.startsWith(`${APP_ORIGIN}/`) || originVal === 'null';
  };

  session.defaultSession.webRequest.onBeforeSendHeaders(
    { urls: ['http://*/*', 'https://*/*'] },
    (details, callback) => {
      if (isLocalServerUrl(details.url)) {
        callback({ requestHeaders: details.requestHeaders });
        return;
      }
      const headers = { ...details.requestHeaders };
      let originKey: string | undefined;
      let originVal = '';
      let acrhVal = '';
      for (const [k, v] of Object.entries(headers)) {
        const low = k.toLowerCase();
        if (low === 'origin') {
          originKey = k;
          originVal = String(v || '');
        } else if (low === 'access-control-request-headers') {
          acrhVal = String(v || '');
        }
      }
      const initiator = details.referrer || '';
      const fromApp = isRendererOrigin(originVal) || initiator.startsWith(APP_ORIGIN);

      if (fromApp) {
        if (trackedRequests.size > 512) trackedRequests.clear();
        const resolvedOrigin =
          originVal && originVal !== 'null' && isRendererOrigin(originVal) ? originVal : APP_ORIGIN;
        trackedRequests.set(details.id, {
          origin: resolvedOrigin,
          reqHeaders: acrhVal,
          isOptions: details.method.toUpperCase() === 'OPTIONS',
        });
        // Strip custom-scheme Origin header so external APIs (HuggingFace, Civitai, GitHub) do not reject it.
        if (originKey && isRendererOrigin(originVal)) {
          delete headers[originKey];
        }
      }
      callback({ requestHeaders: headers });
    }
  );

  session.defaultSession.webRequest.onHeadersReceived(
    { urls: ['http://*/*', 'https://*/*'] },
    (details, callback) => {
      if (isLocalServerUrl(details.url)) {
        callback({ responseHeaders: details.responseHeaders });
        return;
      }
      const meta = trackedRequests.get(details.id);
      trackedRequests.delete(details.id);
      const fromApp = Boolean(meta) || (details.referrer || '').startsWith(APP_ORIGIN);
      if (!fromApp) {
        callback({ responseHeaders: details.responseHeaders });
        return;
      }

      const nextHeaders: Record<string, string[]> = {};
      for (const [k, v] of Object.entries(details.responseHeaders || {})) {
        const low = k.toLowerCase();
        if (
          low === 'access-control-allow-origin' ||
          low === 'access-control-allow-headers' ||
          low === 'access-control-allow-methods' ||
          low === 'access-control-allow-credentials' ||
          low === 'access-control-expose-headers' ||
          low === 'access-control-max-age'
        ) {
          continue;
        }
        nextHeaders[k] = v;
      }

      const allowOrigin = meta?.origin || APP_ORIGIN;
      const allowHeaders = meta?.reqHeaders
        ? `${defaultAllowHeaders}, ${meta.reqHeaders}`
        : defaultAllowHeaders;
      nextHeaders['Access-Control-Allow-Origin'] = [allowOrigin];
      if (allowOrigin === APP_ORIGIN) {
        nextHeaders['Access-Control-Allow-Credentials'] = ['true'];
      }
      nextHeaders['Access-Control-Allow-Methods'] = ['GET, HEAD, POST, PUT, PATCH, DELETE, OPTIONS'];
      nextHeaders['Access-Control-Allow-Headers'] = [allowHeaders];
      nextHeaders['Access-Control-Expose-Headers'] = ['*'];
      nextHeaders['Access-Control-Max-Age'] = ['600'];

      const isPreflight = meta?.isOptions || details.method.toUpperCase() === 'OPTIONS';
      if (isPreflight && details.statusCode >= 400 && details.statusCode < 500) {
        callback({
          responseHeaders: nextHeaders,
          statusLine: 'HTTP/1.1 204 No Content',
        });
        return;
      }
      callback({ responseHeaders: nextHeaders });
    }
  );

  session.defaultSession.webRequest.onErrorOccurred(
    { urls: ['http://*/*', 'https://*/*'] },
    (details) => {
      trackedRequests.delete(details.id);
    }
  );
}

function registerDesktopProtocol(publicDir: string): void {
  const desktopRoot = path.resolve(publicDir, 'desktop');
  const resolveStaticCandidate = (baseDir: string, relPath: string): string | null => {
    const resolvedBase = path.resolve(baseDir);
    const target = path.resolve(resolvedBase, `.${relPath.startsWith('/') ? relPath : `/${relPath}`}`);
    const inside = target === resolvedBase || target.startsWith(resolvedBase + path.sep);
    if (!inside) return null;
    let candidate = target;
    if (existsSync(candidate) && statSync(candidate).isDirectory()) {
      const dirIndex = path.join(candidate, 'index.html');
      if (existsSync(dirIndex) && statSync(dirIndex).isFile()) {
        candidate = dirIndex;
      }
    }
    if (existsSync(candidate) && statSync(candidate).isFile()) {
      return candidate;
    }
    return null;
  };

  protocol.handle(APP_SCHEME, async (request) => {
    try {
      const parsed = new URL(request.url);
      let decodedPath = decodeURIComponent(parsed.pathname || '/');
      if (decodedPath.includes('\0')) {
        return new Response('Bad Request', { status: 400 });
      }
      // 외부 모델 허브·토큰 검증 프록시 요청은 Electron 메인 프로세스 Node fetch로 직접 수행 (CORS 완전 우회)
      if (request.method.toUpperCase() === 'POST' && decodedPath === '/api/image/proxy') {
        let proxyBody: ImageProxyRequestBody = {};
        try {
          proxyBody = (await request.json()) as ImageProxyRequestBody;
        } catch {
          return new Response(JSON.stringify({ error: '잘못된 프록시 요청 JSON입니다.' }), {
            status: 400,
            headers: { 'Content-Type': 'application/json; charset=utf-8' },
          });
        }
        const proxied = await executeImageProxyRequest(proxyBody);
        return new Response(JSON.stringify(proxied.json), {
          status: proxied.status,
          headers: {
            'Content-Type': 'application/json; charset=utf-8',
            'Cache-Control': 'no-store',
          },
        });
      }
      if (request.method.toUpperCase() === 'POST' && decodedPath === '/api/hub/proxy') {
        let fetchReq: ExternalHttpFetchRequest | null = null;
        try {
          fetchReq = (await request.json()) as ExternalHttpFetchRequest;
        } catch {
          return new Response(JSON.stringify({ ok: false, error: '잘못된 요청 JSON입니다.' }), {
            status: 400,
            headers: { 'Content-Type': 'application/json; charset=utf-8' },
          });
        }
        const proxied = await executeExternalHttpFetch(fetchReq);
        return new Response(JSON.stringify(proxied), {
          status: 200,
          headers: {
            'Content-Type': 'application/json; charset=utf-8',
            'Cache-Control': 'no-store',
          },
        });
      }
      if (decodedPath === '/__companion-overlay__' || decodedPath === '/__companion-overlay__/') {
        return new Response(buildCompanionOverlayHostHtml(), {
          status: 200,
          headers: {
            'Content-Type': 'text/html; charset=utf-8',
            'Cache-Control': 'no-store',
          },
        });
      }
      if (decodedPath === '/__companion-overlay__/fallback-bundle.json') {
        const bundledZipCandidates = [
          path.join(desktopRoot, 'desktop-modules', 'rona-mod-companion.zip'),
          activeWebOtaDir ? path.join(activeWebOtaDir, 'desktop-modules', 'rona-mod-companion.zip') : '',
        ].filter(Boolean);
        let parsedBundle = null;
        for (const candidateZip of bundledZipCandidates) {
          parsedBundle = readZipBundleForOverlayFallback(candidateZip);
          if (parsedBundle) break;
        }
        if (!parsedBundle) {
          return new Response(JSON.stringify({ ok: false, error: 'Companion fallback bundle unavailable' }), {
            status: 404,
            headers: {
              'Content-Type': 'application/json; charset=utf-8',
              'Cache-Control': 'no-store',
            },
          });
        }
        return new Response(JSON.stringify(parsedBundle), {
          status: 200,
          headers: {
            'Content-Type': 'application/json; charset=utf-8',
            'Cache-Control': 'no-store',
          },
        });
      }
      if (decodedPath === '/' || decodedPath === '') {
        decodedPath = '/index.html';
      }

      // RisuAI 온디맨드 로컬 설치 번들(server-data/miniapps/risu) 우선 서빙 (동일 오리진 IndexedDB/Sync 일관성 유지)
      if (decodedPath === '/risu' || decodedPath === '/risu/' || decodedPath.startsWith('/risu/')) {
        const risuRel =
          decodedPath === '/risu' || decodedPath === '/risu/'
            ? '/index.html'
            : decodedPath.slice('/risu'.length);
        const risuInstalledDir = serverLib?.resolveRisuInstallDir
          ? serverLib.resolveRisuInstallDir()
          : path.join(
              process.env.RONA_PC_SERVER_HOME || path.join(app.getPath('userData'), 'server-data'),
              'miniapps',
              'risu'
            );
        let risuFile = resolveStaticCandidate(risuInstalledDir, risuRel);
        if (!risuFile) {
          risuFile = resolveStaticCandidate(path.join(desktopRoot, 'risu'), risuRel);
        }
        if (!risuFile) {
          return new Response('Not Found', { status: 404, headers: { 'Cache-Control': 'no-store' } });
        }
        const risuExt = path.extname(risuFile).toLowerCase();
        const risuBody = readFileSync(risuFile);
        const noStoreRisu = risuExt === '.html' || path.basename(risuFile) === 'kora-risu-bridge.js';
        return new Response(risuBody, {
          status: 200,
          headers: {
            'Content-Type': STATIC_MIME[risuExt] || 'application/octet-stream',
            'Cache-Control': noStoreRisu ? 'no-store' : 'public, max-age=300',
          },
        });
      }

      // 백그라운드 웹 UI OTA(%LOCALAPPDATA%\rona-pc-server\web_ota\current) 우선 제공, 미포함 내장 자산(/desktop-modules/* 등)은 public/desktop 폴백
      let finalFile: string | null = null;
      const otaDir = activeWebOtaDir;
      if (otaDir && existsSync(otaDir)) {
        finalFile = resolveStaticCandidate(otaDir, decodedPath);
      }
      if (!finalFile) {
        finalFile = resolveStaticCandidate(desktopRoot, decodedPath);
      }
      if (!finalFile && !path.extname(decodedPath)) {
        const otaIndex = otaDir ? path.join(otaDir, 'index.html') : '';
        if (otaIndex && existsSync(otaIndex)) {
          finalFile = otaIndex;
        } else {
          const bundledIndex = path.join(desktopRoot, 'index.html');
          if (existsSync(bundledIndex)) {
            finalFile = bundledIndex;
          }
        }
      }
      if (!finalFile) {
        return new Response('Not Found', { status: 404 });
      }
      const ext = path.extname(finalFile).toLowerCase();
      const body = readFileSync(finalFile);
      return new Response(body, {
        status: 200,
        headers: {
          'Content-Type': STATIC_MIME[ext] || 'application/octet-stream',
          'Cache-Control': ext === '.html' ? 'no-store' : 'public, max-age=300',
        },
      });
    } catch (err) {
      return new Response(err instanceof Error ? err.message : 'Internal Error', { status: 500 });
    }
  });
}

async function buildServerInfoPayload(): Promise<DesktopServerInfo> {
  if (!serverCtx || !serverLib) {
    const detail = lastStartupError ? ` (${lastStartupError})` : '';
    throw new Error(`로컬 PC 서버가 아직 준비되지 않았습니다.${detail}`);
  }
  const gpu = serverCtx.gpu;
  serverCtx.triggerGpuRefresh();
  const snap = serverCtx.manager.snapshot(false);
  const pub = serverLib.publicCatalog(serverCtx.catalog);
  const rt = serverCtx.runtime;
  const meta = readDesktopBuildMeta();
  const recentLogs = [
    ...desktopDiagLogs.getLines(80),
    ...(serverCtx.getRecentServerLogs?.(60) || []),
  ].slice(-120);

  let httpReachable = false;
  let httpPingLatencyMs: number | undefined;
  let httpPingError: string | undefined;
  if (httpServer && httpServer.listening) {
    const pingStart = Date.now();
    try {
      const pingRes = await fetch(`${getLocalBaseUrl()}/api/ping`, {
        method: 'GET',
        headers: { 'Cache-Control': 'no-cache' },
        signal: AbortSignal.timeout(2500),
      });
      httpPingLatencyMs = Date.now() - pingStart;
      httpReachable = pingRes.ok;
      if (!pingRes.ok) {
        httpPingError = `HTTP ${pingRes.status}`;
      }
    } catch (err) {
      httpPingLatencyMs = Date.now() - pingStart;
      httpReachable = false;
      httpPingError = err instanceof Error ? err.message : '응답 시간 초과';
    }
  } else {
    httpPingError = 'HTTP 서버가 대기 중이 아닙니다.';
  }

  return {
    ok: true,
    version: meta.appVersion || serverLib.SERVER_VERSION,
    baseUrl: getLocalBaseUrl(),
    lanUrl: getLanBaseUrl(),
    port: activePort,
    requestedPort,
    portConflict,
    portConflictMessage,
    lastStartupError,
    httpReachable,
    ...(httpPingLatencyMs !== undefined ? { httpPingLatencyMs } : {}),
    ...(httpPingError ? { httpPingError } : {}),
    diagnosticLogs: recentLogs,
    authEnabled: serverCtx.config.auth_enabled,
    authToken: serverCtx.config.auth_token,
    state: snap.state,
    stateLabel: snap.stateLabel,
    gpu: {
      backend: gpu.backend,
      deviceName: gpu.deviceName,
      vramTotalMb: gpu.vramTotalMb,
      vramFreeMb: gpu.vramFreeMb,
      vramUsedMb: gpu.vramUsedMb,
      driverVersion: gpu.driverVersion,
      computeCap: gpu.computeCap,
      smArch: gpu.smArch,
    },
    cpu: {
      model: serverCtx.cpu.model,
      logicalCores: serverCtx.cpu.logicalCores,
      totalRamMb: serverCtx.cpu.totalRamMb,
    },
    runtime: {
      llamaReady: Boolean(serverCtx.config.llama_binary_path || rt.llamaServerPath),
      sdReady: Boolean(serverCtx.config.sd_binary_path || rt.sdServerPath),
      sdCliReady: Boolean(serverCtx.config.sd_cli_binary_path || rt.sdCliPath),
      llamaServer: serverCtx.config.llama_binary_path || rt.llamaServerPath,
      sdServer: serverCtx.config.sd_binary_path || rt.sdServerPath,
      sdCli: serverCtx.config.sd_cli_binary_path || rt.sdCliPath,
      cudaSource: rt.cuda.source,
      cudaVersion: rt.cuda.version,
    },
    engine: {
      llmRunning: Boolean(snap.llm.running),
      llmModelName: snap.llm.modelName || '',
      sdRunning: Boolean(snap.sd.running),
      sdModelName: snap.sd.modelName || '',
    },
    models: {
      counts: pub.counts,
      total: pub.models.length,
      items: pub.models.map((m) => ({
        id: m.id,
        filename: m.filename,
        displayName: m.displayName,
        category: m.category,
        relativePath: m.relativePath,
        sizeBytes: m.sizeBytes,
      })),
    },
  };
}

function defaultFiltersForCategory(category?: DesktopPickFileOptions['category']): DesktopPickFileFilter[] {
  switch (category) {
    case 'llm':
      return [
        { name: 'GGUF 모델', extensions: ['gguf'] },
        { name: '모든 파일', extensions: ['*'] },
      ];
    case 'checkpoints':
    case 'loras':
    case 'vae':
    case 'encoders':
      return [
        { name: 'AI 모델 파일', extensions: ['safetensors', 'ckpt', 'gguf', 'pt', 'pth', 'bin', 'json'] },
        { name: '모든 파일', extensions: ['*'] },
      ];
    case 'upscalers':
      return [
        { name: '업스케일러 모델', extensions: ['pth', 'pt', 'safetensors', 'bin'] },
        { name: '모든 파일', extensions: ['*'] },
      ];
    case 'media':
      return [
        { name: '미디어 파일', extensions: ['mp4', 'mkv', 'webm', 'avi', 'mov', 'mp3', 'wav', 'flac', 'm4a', 'zip', 'cbz'] },
        { name: '모든 파일', extensions: ['*'] },
      ];
    default:
      return [{ name: '모든 파일', extensions: ['*'] }];
  }
}

function registerIpcHandlers(): void {
  ipcMain.handle('desktop:get-settings', () => desktopSettings);

  ipcMain.handle('desktop:update-settings', (_event, patch: Partial<DesktopSettings>) => {
    const safePatch: Partial<DesktopSettings> = {};
    if (patch && typeof patch === 'object') {
      if (typeof patch.closeToTray === 'boolean') safePatch.closeToTray = patch.closeToTray;
      if (typeof patch.releaseWindowOnTrayMinimize === 'boolean') {
        safePatch.releaseWindowOnTrayMinimize = patch.releaseWindowOnTrayMinimize;
      }
      if (typeof patch.startMinimizedToTray === 'boolean') safePatch.startMinimizedToTray = patch.startMinimizedToTray;
      if (typeof patch.launchAtLogin === 'boolean') safePatch.launchAtLogin = patch.launchAtLogin;
    }
    return persistDesktopSettings(safePatch);
  });

  ipcMain.handle('desktop:hide-to-tray', () => {
    minimizeMainWindowToTray(mainWindow);
  });

  ipcMain.handle('desktop:show-window', () => {
    showAndFocusMainWindow();
  });

  ipcMain.handle('desktop:quit-app', async () => {
    await performFullQuit();
  });

  ipcMain.handle(
    'desktop:companion-overlay:invoke',
    (_event, req: { action?: unknown; payload?: unknown } | undefined) => {
      return handleCompanionOverlayInvoke(req?.action, req?.payload);
    }
  );

  ipcMain.handle('desktop:pick-file', async (_event, options?: DesktopPickFileOptions) => {
    const owner = mainWindow && !mainWindow.isDestroyed() ? mainWindow : undefined;
    const properties: Array<'openFile' | 'multiSelections'> = ['openFile'];
    if (options?.multiple) properties.push('multiSelections');
    const dialogOpts: Electron.OpenDialogOptions = {
      title: options?.title || '파일 선택',
      defaultPath: options?.defaultPath,
      filters: options?.filters?.length ? options.filters : defaultFiltersForCategory(options?.category),
      properties,
    };
    const res = owner ? await dialog.showOpenDialog(owner, dialogOpts) : await dialog.showOpenDialog(dialogOpts);
    if (res.canceled || !res.filePaths.length) {
      return { cancelled: true, files: [] };
    }
    const files = res.filePaths.map((filePath) => {
      let sizeBytes = 0;
      try {
        sizeBytes = statSync(filePath).size;
      } catch {
        /* 무시 */
      }
      return {
        path: filePath,
        name: path.basename(filePath),
        sizeBytes,
      };
    });
    return { cancelled: false, files };
  });

  ipcMain.handle('desktop:pick-directory', async (_event, options?: DesktopPickDirectoryOptions) => {
    const owner = mainWindow && !mainWindow.isDestroyed() ? mainWindow : undefined;
    const dialogOpts: Electron.OpenDialogOptions = {
      title: options?.title || '폴더 선택',
      defaultPath: options?.defaultPath,
      properties: ['openDirectory'],
    };
    const res = owner ? await dialog.showOpenDialog(owner, dialogOpts) : await dialog.showOpenDialog(dialogOpts);
    if (res.canceled || !res.filePaths.length) {
      return { cancelled: true, path: '' };
    }
    return { cancelled: false, path: res.filePaths[0] };
  });

  ipcMain.handle('desktop:get-server-info', () => buildServerInfoPayload());
  ipcMain.handle('desktop:get-diagnostic-logs', () => [
    ...desktopDiagLogs.getLines(160),
    ...(serverCtx?.getRecentServerLogs?.(120) || []),
  ].slice(-200));

  ipcMain.handle('desktop:restart-server', async () => restartEmbeddedPcServer('renderer-request'));

  ipcMain.handle('desktop:rescan-models', async () => {
    if (!serverCtx) throw new Error('로컬 PC 서버가 준비되지 않았습니다.');
    serverCtx.rescan();
    const info = await buildServerInfoPayload();
    return info.models;
  });

  ipcMain.handle('desktop:copy-server-address', () => {
    const url = getLanBaseUrl();
    clipboard.writeText(url);
    return { ok: true, url };
  });

  ipcMain.handle('desktop:open-voices-folder', async () => {
    try {
      const dir = serverLib?.voicesDir
        ? serverLib.voicesDir()
        : path.join(process.env.RONA_PC_SERVER_HOME || app.getPath('userData'), 'voices');
      mkdirSync(dir, { recursive: true });
      const errMsg = await shell.openPath(dir);
      return { ok: !errMsg, folderPath: dir, ...(errMsg ? { error: errMsg } : {}) };
    } catch (err) {
      return { ok: false, error: err instanceof Error ? err.message : String(err) };
    }
  });

  ipcMain.handle('desktop:open-external', async (_event, rawUrl: string) => {
    if (typeof rawUrl !== 'string') return { ok: false };
    try {
      const parsed = new URL(rawUrl);
      if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return { ok: false };
      await shell.openExternal(parsed.toString());
      return { ok: true };
    } catch {
      return { ok: false };
    }
  });

  ipcMain.handle('desktop:http-fetch', async (_event, req: ExternalHttpFetchRequest) => {
    return executeExternalHttpFetch(req || { url: '' });
  });

  ipcMain.handle('desktop:check-update', async (): Promise<DesktopUpdateCheckResult> => {
    const meta = readDesktopBuildMeta();
    const currentVersion = meta.appVersion || serverLib?.SERVER_VERSION || app.getVersion() || '1.0.0';
    try {
      return await checkDesktopReleaseUpdate({
        currentVersion,
        currentBuiltAt: meta.builtAt,
      });
    } catch (err) {
      return {
        ok: false,
        hasUpdate: false,
        currentVersion,
        latestVersion: currentVersion,
        currentBuiltAt: meta.builtAt,
        latestPublishedAt: '',
        assetName: '',
        assetSize: 0,
        downloadUrl: '',
        expectedSha256: '',
        releaseUrl: 'https://github.com/Yun9409/rona-pc-server/releases/tag/desktop-latest',
        error: err instanceof Error ? err.message : String(err),
      };
    }
  });

  ipcMain.handle(
    'desktop:download-and-install-update',
    async (
      _event,
      _opts?: { downloadUrl?: string; assetName?: string; expectedSha256?: string }
    ): Promise<{ ok: boolean; installerPath?: string; error?: string }> => {
      if (updateInstallInFlight) {
        return { ok: false, error: '업데이트 다운로드가 이미 진행 중입니다.' };
      }
      updateInstallInFlight = true;
      try {
        // UI가 전달한 이전 해시/URL을 그대로 신뢰하지 않고 항상 최신 릴리스 메타를 1회 재조회해 쌍을 일치시킵니다.
        const meta = readDesktopBuildMeta();
        const checked = await checkDesktopReleaseUpdate({
          currentVersion: meta.appVersion || serverLib?.SERVER_VERSION || app.getVersion() || '1.0.0',
          currentBuiltAt: meta.builtAt,
        });
        const downloadUrl = checked.downloadUrl;
        const assetName = checked.assetName;
        const expectedSha256 = checked.expectedSha256;

        const verified = await downloadAndVerifyDesktopInstaller({
          downloadUrl,
          assetName,
          expectedSha256,
          destDir: os.tmpdir(),
          onProgress: (p) => sendDesktopUpdateProgress(p),
        });

        // 설치 파일 실행 직전에도 최종 해시를 1회 재확인해 위변조·손상을 차단합니다.
        const preLaunchCheck = await verifyFileSha256(verified.filePath, expectedSha256);
        if (!preLaunchCheck.ok) {
          try {
            if (existsSync(verified.filePath)) rmSync(verified.filePath, { force: true });
          } catch {
            /* 정리 실패 무시 */
          }
          throw new Error(
            `설치 직전 SHA-256 재검증 실패 (기대=${expectedSha256.slice(0, 12)}..., 실제=${preLaunchCheck.actualSha256.slice(0, 12)}...)`
          );
        }

        sendDesktopUpdateProgress({
          stage: 'launching',
          receivedBytes: verified.sizeBytes,
          totalBytes: verified.sizeBytes,
          percent: 100,
          message: '검증 통과 · 무인 사일런트 업데이트(/S)를 시작하고 앱을 자동 재실행합니다...',
        });

        const currentExePath = app.getPath('exe');
        const currentInstallDir = path.dirname(currentExePath);
        const engineSnap = serverCtx?.manager.snapshot(false);
        const extraWaitPids = [engineSnap?.llm?.pid, engineSnap?.sd?.pid, engineSnap?.video?.pid].filter(
          (pid): pid is number => typeof pid === 'number' && Number.isFinite(pid) && pid > 0
        );

        const launched = launchSilentNsisUpdateAndRelaunch({
          installerPath: verified.filePath,
          installDir: currentInstallDir,
          relaunchExePath: currentExePath,
          relaunchArgs: desktopSettings.startMinimizedToTray ? ['--minimized'] : [],
          waitPid: process.pid,
          extraWaitPids,
        });
        console.log(`[RONA Desktop] 무인 업데이트 래퍼 실행됨: ${launched.scriptPath} (로그: ${launched.logFilePath})`);

        setTimeout(() => {
          void performFullQuit();
        }, 350);

        return { ok: true, installerPath: verified.filePath };
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        sendDesktopUpdateProgress({
          stage: 'error',
          receivedBytes: 0,
          totalBytes: 0,
          percent: 0,
          message: msg,
        });
        return { ok: false, error: msg };
      } finally {
        updateInstallInFlight = false;
      }
    }
  );
}

const STOP_SUBSYSTEM_TIMEOUT_MS = 6000;

async function stopEmbeddedPcServerOnly(): Promise<void> {
  const prevPort = activePort;
  const prevHost = serverCtx?.config.host || '127.0.0.1';
  logDesktopDiag('stop', `로컬 엔진 및 HTTP 서버(포트 ${prevPort}) 정리 시작`);

  if (serverLib?.stopEmbeddingServer) {
    const res = await runWithTimeout(() => serverLib!.stopEmbeddingServer!(), STOP_SUBSYSTEM_TIMEOUT_MS, 'stopEmbeddingServer');
    if (res.timedOut) logDesktopDiag('stop', `임베딩 엔진 종료 시간 초과(${STOP_SUBSYSTEM_TIMEOUT_MS}ms) — 다음 단계로 계속 진행합니다.`, 'warn');
    else if (res.error) logDesktopDiag('stop', `임베딩 엔진 종료 오류: ${res.error.message}`, 'warn');
  }
  if (serverLib?.stopZonosServer) {
    const res = await runWithTimeout(() => serverLib!.stopZonosServer!(), STOP_SUBSYSTEM_TIMEOUT_MS, 'stopZonosServer');
    if (res.timedOut) logDesktopDiag('stop', `음성 엔진 종료 시간 초과(${STOP_SUBSYSTEM_TIMEOUT_MS}ms) — 다음 단계로 계속 진행합니다.`, 'warn');
    else if (res.error) logDesktopDiag('stop', `음성 엔진 종료 오류: ${res.error.message}`, 'warn');
  }
  if (serverCtx) {
    const ctxRef = serverCtx;
    try {
      ctxRef.sdConverter?.cancelConversion();
    } catch {
      /* ignore */
    }
    try {
      ctxRef.modelDownloader?.cancelDownload();
    } catch {
      /* ignore */
    }
    try {
      await runWithTimeout(() => ctxRef.syncStore.flush(), 2000, 'syncStore.flush');
      ctxRef.syncStore.dispose();
    } catch {
      /* ignore */
    }
    const res = await runWithTimeout(
      () => ctxRef.manager.unloadAll({ timeoutMs: 4500 }),
      STOP_SUBSYSTEM_TIMEOUT_MS,
      'manager.unloadAll'
    );
    if (res.timedOut) {
      logDesktopDiag('stop', `VRAM 엔진 unloadAll 시간 초과(${STOP_SUBSYSTEM_TIMEOUT_MS}ms) — HTTP 서버 강제 정리를 계속 진행합니다.`, 'warn');
    } else if (res.error) {
      logDesktopDiag('stop', `VRAM 엔진 unloadAll 오류: ${res.error.message}`, 'warn');
    }
  }

  const srv = httpServer;
  httpServer = null;
  serverCtx = null;
  if (srv) {
    try {
      srv.closeIdleConnections?.();
      srv.closeAllConnections?.();
      await new Promise<void>((resolve) => {
        const timer = setTimeout(() => {
          logDesktopDiag('stop', `HTTP 서버 close 타임아웃(2500ms) — 소켓 강제 해제`, 'warn');
          resolve();
        }, 2500);
        srv.close(() => {
          clearTimeout(timer);
          resolve();
        });
      });
    } catch (err) {
      logDesktopDiag('stop', `HTTP 서버 종료 중 오류: ${err instanceof Error ? err.message : String(err)}`, 'warn');
    }
  }

  if (prevPort > 0) {
    const released = await waitUntilPortReleased(prevPort, prevHost, 2000);
    if (released) {
      logDesktopDiag('stop', `포트 ${prevPort} 반환 확인 완료`);
    } else {
      logDesktopDiag('stop', `포트 ${prevPort}가 아직 점유 상태입니다(잔여 소켓 또는 외부 프로세스).`, 'warn');
    }
  }
}

async function restartEmbeddedPcServer(reason: string): Promise<DesktopServerInfo> {
  if (serverRestartInFlight) return serverRestartInFlight;
  serverRestartInFlight = (async () => {
    logDesktopDiag('restart', `로컬 엔진 자동 복구/재시작 실행 (${reason})`, 'warn');
    const targetPublicDir = lastPublicDir || resolvePublicDirForDesktop();
    const maxAttempts = 2;
    let lastErr: unknown = null;

    for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
      await stopEmbeddedPcServerOnly();
      try {
        await startEmbeddedPcServer(targetPublicDir);
        rebuildTrayMenu();
        watchdogConsecutiveFailures = 0;
        const info = await buildServerInfoPayload();
        if (mainWindow && !mainWindow.isDestroyed()) {
          mainWindow.webContents.send('desktop:server-restarted', info);
        }
        logDesktopDiag(
          'restart',
          `로컬 엔진 재시작 완료 (시도 ${attempt}/${maxAttempts}, 포트 ${info.port}${info.portConflict ? `, 요청 포트 ${info.requestedPort} 충돌` : ''})`
        );
        return info;
      } catch (err) {
        lastErr = err;
        const errMsg = err instanceof Error ? err.message : String(err);
        lastStartupError = errMsg;
        logDesktopDiag(
          'restart-error',
          `로컬 엔진 재시작 시도 ${attempt}/${maxAttempts} 실패: ${errMsg}`,
          'error'
        );
        if (attempt < maxAttempts) {
          await new Promise((r) => setTimeout(r, 800));
        }
      }
    }

    rebuildTrayMenu();
    const finalMsg =
      lastErr instanceof Error ? lastErr.message : String(lastErr || '알 수 없는 서버 재시작 오류');
    throw new Error(`로컬 엔진 재시작에 실패했습니다: ${finalMsg}`);
  })();
  try {
    return await serverRestartInFlight;
  } finally {
    serverRestartInFlight = null;
  }
}

function startEmbeddedServerWatchdog(): void {
  if (IS_SMOKE_TEST) return;
  if (embeddedServerWatchdogTimer) {
    clearInterval(embeddedServerWatchdogTimer);
  }
  const controller = createEmbeddedWatchdogController({
    pingTimeoutMs: EMBEDDED_WATCHDOG_PING_TIMEOUT_MS,
    failureThreshold: EMBEDDED_WATCHDOG_FAILURE_THRESHOLD,
    shouldSkip: () => Boolean(isQuitting || serverRestartInFlight),
    isBusy: () => {
      try {
        return isServerWorkBusy(serverCtx?.manager?.getActiveWorkStatus?.());
      } catch {
        return false;
      }
    },
    isListening: () => Boolean(httpServer && httpServer.listening && serverCtx),
    ping: async (timeoutMs) => {
      const res = await fetch(`${getLocalBaseUrl()}/api/ping`, {
        headers: { 'Cache-Control': 'no-cache' },
        signal: AbortSignal.timeout(timeoutMs),
      });
      return { ok: res.ok, status: res.status };
    },
    restart: (reason) => {
      watchdogConsecutiveFailures = 0;
      return restartEmbeddedPcServer(reason).catch((err) => {
        console.warn('[RONA Desktop] 워치독 재시작 실패:', err instanceof Error ? err.message : err);
      });
    },
  });
  embeddedServerWatchdogTimer = setInterval(() => {
    void controller.tick().then(() => {
      watchdogConsecutiveFailures = controller.getConsecutiveFailures();
    });
  }, EMBEDDED_WATCHDOG_INTERVAL_MS);
  embeddedServerWatchdogTimer.unref();
}

async function startEmbeddedPcServer(publicDir: string): Promise<void> {
  lastPublicDir = publicDir;
  portConflict = false;
  portConflictMessage = '';
  logDesktopDiag('startup', `로컬 PC 서버 기동 시작 (publicDir=${publicDir})`);
  if (!process.env.RONA_PC_SERVER_HOME) {
    process.env.RONA_PC_SERVER_HOME = app.isPackaged
      ? path.join(app.getPath('userData'), 'server-data')
      : resolveRepoRoot();
  }
  mkdirSync(process.env.RONA_PC_SERVER_HOME, { recursive: true });
  process.env.RONA_PC_SERVER_PUBLIC = publicDir;

  const libPath = path.join(resolveRepoRoot(), 'dist', 'lib.mjs');
  if (!existsSync(libPath)) {
    const errMsg = `서버 라이브러리를 찾을 수 없습니다: ${libPath} (npm run desktop:build 를 먼저 실행해 주세요)`;
    lastStartupError = errMsg;
    logDesktopDiag('startup-error', errMsg, 'error');
    throw new Error(errMsg);
  }

  let localCtx: AppContext | null = null;
  let localHttpServer: http.Server | null = null;
  try {
    serverLib = (await import(pathToFileURL(libPath).href)) as ServerLibModule;

    const portEnv = process.env.RONA_DESKTOP_PORT ? Number(process.env.RONA_DESKTOP_PORT) : undefined;
    const hostEnv = process.env.RONA_DESKTOP_HOST;
    const configOverride: Partial<ServerConfig> = {
      ...(typeof portEnv === 'number' && Number.isFinite(portEnv) && portEnv >= 0 ? { port: Math.trunc(portEnv) } : {}),
      ...(hostEnv ? { host: hostEnv } : {}),
    };

    const desktopMeta = readDesktopBuildMeta();
    const effectiveDesktopVersion = desktopMeta.appVersion || serverLib.SERVER_VERSION;
    localCtx = await serverLib.createContext({
      logger: (msg) => logDesktopDiag('server', msg),
      configOverride: Object.keys(configOverride).length > 0 ? configOverride : undefined,
      appVersion: effectiveDesktopVersion,
      updaterOptions: {
        desktopMode: true,
        currentVersion: effectiveDesktopVersion,
        desktopBuiltAt: desktopMeta.builtAt,
        desktopExePath: app.getPath('exe'),
        desktopLaunchArgs: () => (desktopSettings.startMinimizedToTray ? ['--minimized'] : []),
      },
      requestShutdown: () => performFullQuit(),
      openFolder: async (dirPath: string) => {
        mkdirSync(dirPath, { recursive: true });
        const errMsg = await shell.openPath(dirPath);
        return { ok: !errMsg, ...(errMsg ? { error: errMsg } : {}) };
      },
    });

    desktopSettings = serverLib.sanitizeDesktopSettings(
      localCtx.config.desktop,
      serverLib.defaultDesktopSettings()
    );
    syncCompanionOverlayFromDesktopSettings();

    localHttpServer = serverLib.createHttpServer(localCtx);
    const targetHost = localCtx.config.host || '0.0.0.0';
    const targetPort = typeof portEnv === 'number' && Number.isFinite(portEnv) ? Math.trunc(portEnv) : localCtx.config.port;
    requestedPort = targetPort;

    const listenOn = (port: number, host: string) =>
      new Promise<number>((resolve, reject) => {
        if (!localHttpServer) return reject(new Error('HTTP 서버 인스턴스가 없습니다.'));
        const onError = (err: NodeJS.ErrnoException) => {
          localHttpServer?.off('listening', onListening);
          reject(err);
        };
        const onListening = () => {
          localHttpServer?.off('error', onError);
          const addr = localHttpServer?.address();
          const boundPort = typeof addr === 'object' && addr ? addr.port : port;
          resolve(boundPort);
        };
        localHttpServer.once('error', onError);
        localHttpServer.once('listening', onListening);
        localHttpServer.listen(port, host);
      });

    const bindRes = await bindPortWithRecovery({
      targetPort,
      host: targetHost,
      listenOn,
      onLog: (stage, message) =>
        logDesktopDiag(
          stage,
          message,
          stage === 'port-error' ? 'error' : stage === 'port-conflict' || stage === 'port-retry' ? 'warn' : 'info'
        ),
    });

    serverCtx = localCtx;
    httpServer = localHttpServer;
    activePort = bindRes.boundPort;
    requestedPort = bindRes.requestedPort;
    portConflict = bindRes.portConflict;
    portConflictMessage = bindRes.portConflictMessage;
    lastStartupError = '';

    const currentHttpServer = httpServer;
    currentHttpServer.on('close', () => {
      if (!isQuitting && !serverRestartInFlight && httpServer === currentHttpServer) {
        logDesktopDiag('http-close', '로컬 HTTP 서버 예기치 않은 종료 감지 — 자동 복구 실행', 'warn');
        void restartEmbeddedPcServer('http-unexpected-close').catch((err) => {
          logDesktopDiag('http-close-error', `서버 비정상 종료 복구 실패: ${err instanceof Error ? err.message : String(err)}`, 'error');
        });
      }
    });
    currentHttpServer.on('error', (err) => {
      if (!isQuitting && !serverRestartInFlight && httpServer === currentHttpServer) {
        logDesktopDiag('http-error', `로컬 HTTP 서버 오류 감지: ${err instanceof Error ? err.message : String(err)}`, 'error');
        void restartEmbeddedPcServer('http-error').catch((restartErr) => {
          logDesktopDiag('http-error-recovery', `서버 오류 복구 실패: ${restartErr instanceof Error ? restartErr.message : String(restartErr)}`, 'error');
        });
      }
    });

    logDesktopDiag(
      'startup-ready',
      `로컬 PC 서버 기동 완료: ${getLocalBaseUrl()} (LAN: ${getLanBaseUrl()}, 요청 포트: ${requestedPort}, 실제 포트: ${activePort}, GPU: ${serverCtx.gpu.deviceName} · ${serverCtx.gpu.backend.toUpperCase()})`
    );
  } catch (err) {
    const errMsg = err instanceof Error ? err.message : String(err);
    lastStartupError = errMsg;
    logDesktopDiag('startup-error', `로컬 PC 서버 기동 실패: ${errMsg}`, 'error');
    if (localHttpServer) {
      try {
        localHttpServer.closeAllConnections?.();
        localHttpServer.close();
      } catch {
        /* 무시 */
      }
    }
    if (localCtx) {
      await runWithTimeout(() => localCtx!.manager.unloadAll({ timeoutMs: 3000 }), 4000, 'cleanup-failed-start');
    }
    httpServer = null;
    serverCtx = null;
    throw err;
  }
}

async function performFullQuit(): Promise<void> {
  if (shutdownPromise) return shutdownPromise;
  isQuitting = true;
  shutdownPromise = (async () => {
    if (boundsSaveTimer) {
      clearTimeout(boundsSaveTimer);
      boundsSaveTimer = null;
    }
    if (companionOverlayBoundsSaveTimer) {
      clearTimeout(companionOverlayBoundsSaveTimer);
      companionOverlayBoundsSaveTimer = null;
    }
    if (companionOverlayClickThroughTimer) {
      clearTimeout(companionOverlayClickThroughTimer);
      companionOverlayClickThroughTimer = null;
    }
    stopCompanionOverlayRoamingLoop();
    try {
      if (companionOverlayWindow && !companionOverlayWindow.isDestroyed()) {
        companionOverlayWindow.destroy();
      }
      companionOverlayWindow = null;
    } catch {
      /* 무시 */
    }
    if (webOtaCheckTimer) {
      clearInterval(webOtaCheckTimer);
      webOtaCheckTimer = null;
    }
    if (embeddedServerWatchdogTimer) {
      clearInterval(embeddedServerWatchdogTimer);
      embeddedServerWatchdogTimer = null;
    }
    try {
      captureAndSaveWindowBounds();
    } catch {
      /* 무시 */
    }
    await stopEmbeddedPcServerOnly();
    try {
      if (tray && !tray.isDestroyed()) {
        tray.destroy();
      }
      tray = null;
    } catch {
      /* 무시 */
    }
    try {
      for (const win of BrowserWindow.getAllWindows()) {
        if (!win.isDestroyed()) {
          win.destroy();
        }
      }
    } catch {
      /* 무시 */
    }
    try {
      app.releaseSingleInstanceLock();
    } catch {
      /* 무시 */
    }
    app.quit();
    if (!IS_SMOKE_TEST) {
      setTimeout(() => {
        app.exit(0);
      }, 2500).unref();
    }
  })();
  return shutdownPromise;
}

async function runSmokeVerificationIfRequested(): Promise<void> {
  const reportPath = process.env.RONA_DESKTOP_SMOKE_REPORT;
  if (!IS_SMOKE_TEST || !reportPath) return;

  const waitForLoad = () =>
    new Promise<void>((resolve, reject) => {
      if (!mainWindow || mainWindow.isDestroyed()) return reject(new Error('mainWindow missing'));
      if (!mainWindow.webContents.isLoading()) return resolve();
      const timer = setTimeout(() => reject(new Error('page load timeout')), 15000);
      mainWindow.webContents.once('did-finish-load', () => {
        clearTimeout(timer);
        resolve();
      });
    });

  try {
    await waitForLoad();
    // 1. 내장 HTTP 서버 /api/ping 헬스체크
    const pingRes = await fetch(`${getLocalBaseUrl()}/api/ping`);
    const pingJson = (await pingRes.json()) as { ok?: boolean; name?: string };

    // 2. 렌더러 window.ronaDesktop IPC & React 루트 + 4대 미니앱 동기화 확인
    await new Promise((r) => setTimeout(r, 1200));
    const rendererCheck = await mainWindow!.webContents.executeJavaScript(
      `(async () => {
        const api = window.ronaDesktop;
        if (!api || !api.isDesktop) return { hasBridge: false };
        const settings = await api.getDesktopSettings();
        const serverInfo = await api.getServerInfo();
        const updated = await api.updateDesktopSettings({ startMinimizedToTray: true });
        await api.updateDesktopSettings({ startMinimizedToTray: settings.startMinimizedToTray });
        const rawMods = localStorage.getItem('rona_installed_modules_registry_v1');
        let installedModuleIds = [];
        try {
          const parsed = rawMods ? JSON.parse(rawMods) : [];
          if (Array.isArray(parsed)) installedModuleIds = parsed.map((m) => m.moduleId);
        } catch {}
        const probeIpc = async (url, headers) => {
          try {
            const r = await api.httpFetch({ url, method: 'GET', headers, timeoutMs: 12000 });
            return { ok: true, status: r.status, ipcPassed: r.status > 0 && !r.error, error: r.error || '' };
          } catch (e) {
            return { ok: false, status: 0, ipcPassed: false, error: e && e.message ? e.message : String(e) };
          }
        };
        const probeProxy = async (targetUrl, token) => {
          try {
            const r = await fetch('/api/image/proxy', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ targetUrl, method: 'GET', token }),
            });
            return { ok: true, status: r.status, proxyPassed: r.status > 0 };
          } catch (e) {
            return { ok: false, status: 0, proxyPassed: false, error: e && e.message ? e.message : String(e) };
          }
        };
        const corsChecks = {
          hfWhoamiIpc: await probeIpc('https://huggingface.co/api/whoami-v2', { Authorization: 'Bearer hf_invalid_smoke_probe' }),
          hfModelsIpc: await probeIpc('https://huggingface.co/api/models?limit=2', {}),
          civitaiMeIpc: await probeIpc('https://civitai.com/api/v1/me', { Authorization: 'Bearer invalid_smoke_probe' }),
          civitaiModelsProxy: await probeProxy('https://civitai.com/api/v1/models?limit=2', ''),
          hfModelsProxy: await probeProxy('https://huggingface.co/api/models?limit=2', ''),
        };
        const risuCheck = await (async () => {
          const res = await fetch('/risu/index.html?smoke=1', { cache: 'no-store' });
          const html = res.ok ? await res.text() : '';
          const indexOk = res.ok && html.includes('kora-risu-bridge.js');
          let iframeOrigin = '';
          let bridgeInstalled = false;
          let hasUserScriptFetch = false;
          let sameOriginIdbOk = false;
          let idbError = '';
          let idbDatabases = [];
          let opfsOk = false;
          let opfsError = '';
          if (indexOk) {
            await new Promise((resolve) => {
              const iframe = document.createElement('iframe');
              iframe.src = '/risu/index.html?smoke=1';
              iframe.style.cssText = 'position:fixed;left:-9999px;top:0;width:320px;height:240px;';
              const timer = setTimeout(() => {
                try { iframe.remove(); } catch {}
                resolve();
              }, 8000);
              iframe.onload = async () => {
                try {
                  const cw = iframe.contentWindow;
                  iframeOrigin = cw ? cw.location.origin : '';
                  bridgeInstalled = Boolean(cw && cw.__KORA_RISU_BRIDGE_INSTALLED__);
                  hasUserScriptFetch = Boolean(cw && typeof cw.userScriptFetch === 'function');
                  // 1) Test same-origin IndexedDB ('risuai'/'keyvaluepairs') between iframe & parent
                  try {
                    if (cw && cw.indexedDB && window.indexedDB) {
                      if (typeof window.indexedDB.databases === 'function') {
                        idbDatabases = (await window.indexedDB.databases()).map((d) => ({ name: d.name, version: d.version }));
                      }
                      const testKey = '__smoke_risu_sync_probe__';
                      const payload = new Uint8Array([1, 2, 3, 4]);
                      const openStoreDb = (idb, dbName, storeName) =>
                        new Promise((resDb, rejDb) => {
                          const req = idb.open(dbName);
                          req.onupgradeneeded = () => {
                            if (!req.result.objectStoreNames.contains(storeName)) {
                              req.result.createObjectStore(storeName);
                            }
                          };
                          req.onsuccess = () => {
                            const db = req.result;
                            if (db.objectStoreNames.contains(storeName)) return resDb(db);
                            const nextVer = db.version + 1;
                            db.close();
                            const up = idb.open(dbName, nextVer);
                            up.onupgradeneeded = () => {
                              if (!up.result.objectStoreNames.contains(storeName)) {
                                up.result.createObjectStore(storeName);
                              }
                            };
                            up.onsuccess = () => resDb(up.result);
                            up.onerror = () => rejDb(up.error);
                          };
                          req.onerror = () => rejDb(req.error);
                        });
                      const wDb = await openStoreDb(cw.indexedDB, 'risuai', 'keyvaluepairs');
                      await new Promise((resW, rejW) => {
                        const tx = wDb.transaction('keyvaluepairs', 'readwrite');
                        tx.objectStore('keyvaluepairs').put(payload, testKey);
                        tx.oncomplete = () => { wDb.close(); resW(); };
                        tx.onerror = () => { wDb.close(); rejW(tx.error); };
                      });
                      const rDb = await openStoreDb(window.indexedDB, 'risuai', 'keyvaluepairs');
                      const readBack = await new Promise((resR, rejR) => {
                        const tx = rDb.transaction('keyvaluepairs', 'readwrite');
                        const getReq = tx.objectStore('keyvaluepairs').get(testKey);
                        getReq.onsuccess = () => {
                          const val = getReq.result;
                          tx.objectStore('keyvaluepairs').delete(testKey);
                          tx.oncomplete = () => { rDb.close(); resR(val); };
                        };
                        getReq.onerror = () => { rDb.close(); rejR(getReq.error); };
                      });
                      sameOriginIdbOk = Boolean(readBack && readBack.length === 4 && readBack[0] === 1 && readBack[3] === 4);
                    }
                  } catch (eIdb) {
                    idbError = eIdb && eIdb.message ? eIdb.message : String(eIdb);
                  }
                  // 2) Test same-origin OPFS (navigator.storage.getDirectory) between parent & iframe
                  try {
                    if (navigator.storage && typeof navigator.storage.getDirectory === 'function') {
                      const rootDir = await navigator.storage.getDirectory();
                      const fh = await rootDir.getFileHandle('__smoke_opfs_probe__', { create: true });
                      const w = await fh.createWritable();
                      await w.write(new Uint8Array([9, 8, 7]));
                      await w.close();
                      const cwDir = await cw.navigator.storage.getDirectory();
                      const fh2 = await cwDir.getFileHandle('__smoke_opfs_probe__', { create: false });
                      const f2 = await fh2.getFile();
                      const b2 = new Uint8Array(await f2.arrayBuffer());
                      opfsOk = b2.length === 3 && b2[0] === 9 && b2[2] === 7;
                      await rootDir.removeEntry('__smoke_opfs_probe__');
                    } else {
                      opfsError = 'navigator.storage.getDirectory unavailable';
                    }
                  } catch (eOpfs) {
                    opfsError = eOpfs && eOpfs.message ? eOpfs.message : String(eOpfs);
                  }
                } finally {
                  clearTimeout(timer);
                  try { iframe.remove(); } catch {}
                  resolve();
                }
              };
              document.body.appendChild(iframe);
            });
          }
          return {
            indexOk,
            iframeOrigin,
            sameOrigin: iframeOrigin === location.origin,
            bridgeInstalled,
            hasUserScriptFetch,
            sameOriginIdbOk,
            idbError,
            idbDatabases,
            opfsOk,
            opfsError,
          };
        })();
        const companionOverlayPing =
          api.companionOverlay && typeof api.companionOverlay.ping === 'function'
            ? await api.companionOverlay.ping()
            : { ok: false };
        const overlayRouteRes = await fetch('/__companion-overlay__', { cache: 'no-store' });
        const overlayRouteHtml = overlayRouteRes.ok ? await overlayRouteRes.text() : '';
        return {
          hasBridge: true,
          companionOverlayPingOk: Boolean(companionOverlayPing && companionOverlayPing.ok && companionOverlayPing.data && companionOverlayPing.data.supported === true),
          overlayRouteOk: overlayRouteRes.ok && overlayRouteHtml.includes('ronaCompanionOverlay'),
          closeToTrayDefault: settings.closeToTray,
          updatedStartMin: updated.startMinimizedToTray,
          serverPort: serverInfo.port,
          serverOk: serverInfo.ok,
          gpuBackend: serverInfo.gpu.backend,
          gpuName: serverInfo.gpu.deviceName,
          hasRoot: Boolean(document.getElementById('root')),
          rootRendered: Boolean(document.getElementById('root')?.children.length),
          datasetDesktop: document.documentElement.dataset.ronaDesktop === 'true',
          installedModuleIds,
          origin: location.origin,
          corsChecks,
          risuCheck,
        };
      })()`
    );

    // 2.5. 실제 companionOverlayWindow 로드·콘솔 오류 0건·iframe 마운트·.overlay-fallback 미노출·synced-state 말풍선 전달 검증
    const overlayConsoleErrors: string[] = [];
    let overlayLoadFailed = '';
    const syncedSmokeBubble = '오버레이 스모크 실시간 말풍선 동기화';
    openCompanionOverlayWindow({
      syncState: {
        characterName: '아로나',
        mood: 'happy',
        moodIntensity: 0.85,
        theme: 'dark',
        palette: 'arona',
        bubbleText: '초기 오버레이 말풍선',
        isGenerating: false,
      },
    });
    const ovWin = companionOverlayWindow;
    if (!ovWin || ovWin.isDestroyed()) {
      throw new Error('companionOverlayWindow creation failed');
    }
    ovWin.webContents.on('console-message', (details) => {
      if (details?.level === 'error') {
        const msg =
          typeof details.message === 'string' && details.message
            ? details.message
            : 'unknown console error';
        overlayConsoleErrors.push(msg);
      }
    });
    ovWin.webContents.on('did-fail-load', (_event, errorCode, errorDescription) => {
      overlayLoadFailed = `${errorCode}: ${errorDescription}`;
    });

    await new Promise<void>((resolve, reject) => {
      if (ovWin.isDestroyed()) return reject(new Error('companionOverlayWindow destroyed before load'));
      if (!ovWin.webContents.isLoading()) return resolve();
      const timer = setTimeout(() => reject(new Error('companionOverlayWindow load timeout')), 15000);
      ovWin.webContents.once('did-finish-load', () => {
        clearTimeout(timer);
        resolve();
      });
    });

    let overlayDomCheck: {
      iframeMounted: boolean;
      fallbackVisible: boolean;
      transparentBgOk: boolean;
      hostBg?: Record<string, string>;
      hostColorScheme?: string;
      innerColorScheme?: string;
      colorSchemeMatched: boolean;
      innerRootRendered: boolean;
      innerOverlayAttr: boolean;
      innerBgTransparent: boolean;
      syncedBubbleDelivered: boolean;
    } = {
      iframeMounted: false,
      fallbackVisible: true,
      transparentBgOk: false,
      colorSchemeMatched: false,
      innerRootRendered: false,
      innerOverlayAttr: false,
      innerBgTransparent: false,
      syncedBubbleDelivered: false,
    };

    const overlayDeadline = Date.now() + 10000;
    let syncedPushSent = false;
    while (Date.now() < overlayDeadline && !ovWin.isDestroyed()) {
      const hostProbe = (await ovWin.webContents.executeJavaScript(`(() => {
        const mount = document.getElementById('overlay-mount');
        const iframe = mount ? mount.querySelector('iframe') : null;
        const fallback = document.querySelector('.overlay-fallback');
        const htmlStyle = getComputedStyle(document.documentElement);
        const htmlBg = htmlStyle.backgroundColor;
        const hostColorScheme = htmlStyle.colorScheme;
        const bodyBg = getComputedStyle(document.body).backgroundColor;
        const mountBg = mount ? getComputedStyle(mount).backgroundColor : '';
        const iframeBg = iframe ? getComputedStyle(iframe).backgroundColor : '';
        const iframeColorScheme = iframe ? getComputedStyle(iframe).colorScheme : '';
        return {
          iframeMounted: Boolean(iframe),
          fallbackVisible: Boolean(fallback),
          transparentBgOk:
            htmlBg === 'rgba(0, 0, 0, 0)' &&
            bodyBg === 'rgba(0, 0, 0, 0)' &&
            mountBg === 'rgba(0, 0, 0, 0)' &&
            (!iframe || iframeBg === 'rgba(0, 0, 0, 0)'),
          hostColorScheme,
          iframeColorScheme,
          hostBg: { htmlBg, bodyBg, mountBg, iframeBg },
        };
      })()`)) as {
        iframeMounted: boolean;
        fallbackVisible: boolean;
        transparentBgOk: boolean;
        hostColorScheme: string;
        iframeColorScheme: string;
        hostBg: Record<string, string>;
      };

      overlayDomCheck.iframeMounted = hostProbe.iframeMounted;
      overlayDomCheck.fallbackVisible = hostProbe.fallbackVisible;
      overlayDomCheck.transparentBgOk = hostProbe.transparentBgOk;
      overlayDomCheck.hostBg = hostProbe.hostBg;
      overlayDomCheck.hostColorScheme = hostProbe.hostColorScheme;

      const childFrame = ovWin.webContents.mainFrame.frames[0];
      if (hostProbe.iframeMounted && childFrame) {
        try {
          const innerProbe = (await childFrame.executeJavaScript(`(() => {
            const root = document.getElementById('root');
            const rootRendered = Boolean(root && root.children.length > 0);
            const overlayAttr = document.documentElement.dataset.companionOverlay === 'true';
            const innerHtmlStyle = getComputedStyle(document.documentElement);
            const innerHtmlBg = innerHtmlStyle.backgroundColor;
            const innerColorScheme = innerHtmlStyle.colorScheme;
            const innerBodyBg = getComputedStyle(document.body).backgroundColor;
            const text = document.body ? document.body.innerText : '';
            return {
              innerRootRendered: rootRendered,
              innerOverlayAttr: overlayAttr,
              innerColorScheme,
              innerBgTransparent: innerHtmlBg === 'rgba(0, 0, 0, 0)' && innerBodyBg === 'rgba(0, 0, 0, 0)',
              hasSyncedBubble: text.includes(${JSON.stringify(syncedSmokeBubble)}),
            };
          })()`)) as {
            innerRootRendered: boolean;
            innerOverlayAttr: boolean;
            innerColorScheme: string;
            innerBgTransparent: boolean;
            hasSyncedBubble: boolean;
          };

          overlayDomCheck.innerRootRendered = innerProbe.innerRootRendered;
          overlayDomCheck.innerOverlayAttr = innerProbe.innerOverlayAttr;
          overlayDomCheck.innerColorScheme = innerProbe.innerColorScheme;
          overlayDomCheck.colorSchemeMatched =
            hostProbe.hostColorScheme === 'normal' &&
            hostProbe.iframeColorScheme === 'normal' &&
            innerProbe.innerColorScheme === 'normal' &&
            hostProbe.hostColorScheme === innerProbe.innerColorScheme;
          overlayDomCheck.innerBgTransparent = innerProbe.innerBgTransparent;
          overlayDomCheck.syncedBubbleDelivered = innerProbe.hasSyncedBubble;

          if (innerProbe.innerRootRendered && !syncedPushSent) {
            syncedPushSent = true;
            handleCompanionOverlayInvoke('sync-state', {
              characterName: '아로나',
              mood: 'happy',
              moodIntensity: 0.9,
              theme: 'dark',
              palette: 'arona',
              bubbleText: syncedSmokeBubble,
              isGenerating: false,
            });
          }

          if (
            hostProbe.iframeMounted &&
            !hostProbe.fallbackVisible &&
            hostProbe.transparentBgOk &&
            overlayDomCheck.colorSchemeMatched &&
            innerProbe.innerRootRendered &&
            innerProbe.innerOverlayAttr &&
            innerProbe.innerBgTransparent &&
            innerProbe.hasSyncedBubble
          ) {
            break;
          }
        } catch {
          // Wait for sandboxed srcdoc iframe to finish booting
        }
      }
      await new Promise((r) => setTimeout(r, 150));
    }

    closeCompanionOverlayWindow();
    await new Promise((r) => setTimeout(r, 150));

    const companionOverlayWindowCheck = {
      ok:
        overlayConsoleErrors.length === 0 &&
        !overlayLoadFailed &&
        overlayDomCheck.iframeMounted &&
        !overlayDomCheck.fallbackVisible &&
        overlayDomCheck.transparentBgOk &&
        overlayDomCheck.colorSchemeMatched &&
        overlayDomCheck.innerRootRendered &&
        overlayDomCheck.innerOverlayAttr &&
        overlayDomCheck.innerBgTransparent &&
        overlayDomCheck.syncedBubbleDelivered,
      consoleErrorCount: overlayConsoleErrors.length,
      consoleErrors: overlayConsoleErrors,
      loadFailed: overlayLoadFailed || null,
      ...overlayDomCheck,
    };

    // 3. closeToTray 창 닫기 가로채기 동작 확인 (releaseWindowOnTrayMinimize=true면 창 파괴 후 트레이 유지·복원 가능)
    mainWindow!.show();
    const visibleBeforeClose = mainWindow!.isVisible();
    const shouldRelease = desktopSettings.releaseWindowOnTrayMinimize !== false;
    mainWindow!.close();
    await new Promise((r) => setTimeout(r, 250));
    const aliveAfterClose = Boolean(mainWindow && !mainWindow.isDestroyed());
    const hiddenAfterClose = shouldRelease ? !aliveAfterClose : aliveAfterClose ? !mainWindow!.isVisible() : false;
    if (shouldRelease) {
      showAndFocusMainWindow();
      await new Promise((r) => setTimeout(r, 200));
    }
    const restoredAfterTrayOpen = Boolean(mainWindow && !mainWindow.isDestroyed());

    const report = {
      ok:
        pingRes.status === 200 &&
        Boolean(pingJson.ok) &&
        Boolean(rendererCheck?.hasBridge) &&
        Boolean(rendererCheck?.companionOverlayPingOk) &&
        Boolean(rendererCheck?.overlayRouteOk) &&
        companionOverlayWindowCheck.ok &&
        rendererCheck?.closeToTrayDefault === true &&
        rendererCheck?.updatedStartMin === true &&
        rendererCheck?.serverOk === true &&
        visibleBeforeClose === true &&
        hiddenAfterClose === true &&
        restoredAfterTrayOpen === true &&
        Boolean(tray && !tray.isDestroyed()),
      pingStatus: pingRes.status,
      pingJson,
      rendererCheck,
      companionOverlayWindowCheck,
      closeToTrayCheck: {
        visibleBeforeClose,
        shouldRelease,
        aliveAfterClose,
        hiddenAfterClose,
        restoredAfterTrayOpen,
      },
      trayCreated: Boolean(tray && !tray.isDestroyed()),
      activePort,
    };

    mkdirSync(path.dirname(reportPath), { recursive: true });
    writeFileSync(reportPath, JSON.stringify(report, null, 2), 'utf8');
  } catch (err) {
    mkdirSync(path.dirname(reportPath), { recursive: true });
    writeFileSync(
      reportPath,
      JSON.stringify({ ok: false, error: err instanceof Error ? err.stack || err.message : String(err) }, null, 2),
      'utf8'
    );
  } finally {
    await performFullQuit();
  }
}

const gotSingleInstanceLock = IS_SMOKE_TEST ? true : app.requestSingleInstanceLock();

if (!gotSingleInstanceLock) {
  app.quit();
} else {
  app.on('second-instance', () => {
    showAndFocusMainWindow();
  });

  app.on('before-quit', (event) => {
    if (!isQuitting) {
      event.preventDefault();
      void performFullQuit();
    }
  });

  for (const sig of ['SIGINT', 'SIGTERM'] as const) {
    process.on(sig, () => {
      if (!isQuitting) {
        logDesktopDiag('signal', `${sig} 수신 — 서버 및 포트 정리 후 종료합니다.`, 'warn');
        void performFullQuit();
      }
    });
  }

  app.on('window-all-closed', () => {
    if (isQuitting || !desktopSettings.closeToTray) {
      void performFullQuit();
    }
  });

  app.on('activate', () => {
    showAndFocusMainWindow();
  });

  app
    .whenReady()
    .then(async () => {
      const publicDir = resolvePublicDirForDesktop();
      const bundledMeta = readDesktopBuildMeta();
      activeWebOtaDir = resolveActiveWebOtaDir(bundledMeta);
      registerDesktopCorsHeaders();
      registerDesktopProtocol(publicDir);
      await startEmbeddedPcServer(publicDir);
      startEmbeddedServerWatchdog();
      registerIpcHandlers();
      applyLoginItemSettings(desktopSettings);
      setupTray();
      startBackgroundWebOtaSync(bundledMeta);
      const startMinimized =
        !IS_SMOKE_TEST &&
        desktopSettings.closeToTray &&
        desktopSettings.releaseWindowOnTrayMinimize !== false &&
        (desktopSettings.startMinimizedToTray || process.argv.includes('--minimized'));
      if (!startMinimized) {
        createMainWindow(false);
      }
      if (IS_SMOKE_TEST) {
        void runSmokeVerificationIfRequested();
      }
    })
    .catch((err) => {
      console.error('[RONA Desktop] 시작 실패:', err instanceof Error ? err.stack || err.message : err);
      if (!IS_SMOKE_TEST) {
        dialog.showErrorBox(
          'RONA Desktop 시작 오류',
          err instanceof Error ? err.message : String(err)
        );
      }
      void performFullQuit();
    });
}
