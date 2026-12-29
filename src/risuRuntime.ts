import { createHash } from 'node:crypto';
import {
  createWriteStream,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  renameSync,
  rmSync,
  statSync,
  writeFileSync,
} from 'node:fs';
import path from 'node:path';
import { inflateRawSync } from 'node:zlib';
import { appRoot } from './config';

export const DEFAULT_RISU_MANIFEST_URL =
  'https://github.com/Yun9409/rona-mod-risu-bridge/releases/download/risu-latest/risu-version.json';

const TRUSTED_RISU_HOSTS = new Set([
  'github.com',
  'objects.githubusercontent.com',
  'release-assets.githubusercontent.com',
  'raw.githubusercontent.com',
  'codeload.github.com',
]);

const RISU_META_FILENAME = 'kora-risu-meta.json';
const MAX_RISU_ZIP_BYTES = 256 * 1024 * 1024;
const MAX_RISU_EXTRACTED_BYTES = 512 * 1024 * 1024;

export interface RisuInstallStatus {
  installed: boolean;
  hasOtaOverride: boolean;
  installDir: string;
  sha: string;
  shortSha: string;
  commitDate: string;
  commitMessage: string;
  builtAt: string;
  installedAt: string;
  sizeBytes: number;
}

export interface RisuInstallProgress {
  active: boolean;
  stage: string;
  percent: number;
  downloadedBytes: number;
  totalBytes: number;
  message: string;
  component: string;
}

export interface RisuInstallOptions {
  manifestUrl?: string;
  currentSha?: string;
  currentBuiltAt?: string;
  force?: boolean;
  baseRoot?: string;
  allowLoopback?: boolean;
  logger?: (msg: string) => void;
}

export interface RisuInstallResult {
  ok: boolean;
  updated: boolean;
  upToDate: boolean;
  sha: string;
  shortSha: string;
  commitDate: string;
  commitMessage: string;
  builtAt: string;
  installDir: string;
  message: string;
}

export interface RisuUninstallResult {
  ok: boolean;
  removed: boolean;
  preservedSaveData: boolean;
  installDir: string;
}

interface RisuManifestPayload {
  sha?: string;
  shortSha?: string;
  commitDate?: string;
  commitMessage?: string;
  builtAt?: string;
  bundleUrl?: string;
  sha256?: string;
}

let risuInstallInFlight = false;
let risuProgress: RisuInstallProgress = {
  active: false,
  stage: '',
  percent: 0,
  downloadedBytes: 0,
  totalBytes: 0,
  message: '',
  component: 'risu',
};

function resetProgress(): void {
  risuProgress = {
    active: false,
    stage: '',
    percent: 0,
    downloadedBytes: 0,
    totalBytes: 0,
    message: '',
    component: 'risu',
  };
}

function updateProgress(patch: Partial<RisuInstallProgress>): void {
  risuProgress = { ...risuProgress, ...patch, component: 'risu' };
}

export function getRisuInstallProgress(): RisuInstallProgress {
  return { ...risuProgress };
}

export function resolveRisuMiniAppsRoot(baseRoot?: string): string {
  const root = baseRoot ? path.resolve(baseRoot) : appRoot();
  return path.join(root, 'miniapps');
}

export function resolveRisuInstallDir(baseRoot?: string): string {
  return path.join(resolveRisuMiniAppsRoot(baseRoot), 'risu');
}

export function isTrustedRisuDownloadUrl(rawUrl: string, allowLoopback = false): boolean {
  const trimmed = (rawUrl || '').trim();
  if (!trimmed) return false;
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    return false;
  }
  const host = parsed.hostname.toLowerCase();
  if (allowLoopback && (host === '127.0.0.1' || host === 'localhost' || host === '::1')) {
    return parsed.protocol === 'http:' || parsed.protocol === 'https:';
  }
  if (parsed.protocol !== 'https:') return false;
  if (TRUSTED_RISU_HOSTS.has(host)) return true;
  if (host.endsWith('.githubusercontent.com')) return true;
  return false;
}

function normalizeOptionalSha256(raw: unknown): string {
  const s = typeof raw === 'string' ? raw.trim().toLowerCase() : '';
  if (!s) return '';
  if (/^[a-f0-9]{64}$/.test(s)) return s;
  throw new Error('유효하지 않은 SHA-256 해시 형식입니다.');
}

function computeDirSizeBytes(dirPath: string): number {
  if (!existsSync(dirPath)) return 0;
  let total = 0;
  const stack = [dirPath];
  while (stack.length > 0) {
    const cur = stack.pop()!;
    let entries;
    try {
      entries = readdirSync(cur, { withFileTypes: true });
    } catch {
      continue;
    }
    for (const ent of entries) {
      const full = path.join(cur, ent.name);
      if (ent.isDirectory()) {
        stack.push(full);
      } else if (ent.isFile()) {
        try {
          total += statSync(full).size;
        } catch {
          /* ignore */
        }
      }
    }
  }
  return total;
}

export function getRisuInstallStatus(opts?: { baseRoot?: string }): RisuInstallStatus {
  const installDir = resolveRisuInstallDir(opts?.baseRoot);
  const indexPath = path.join(installDir, 'index.html');
  const installed = existsSync(indexPath) && statSync(indexPath).isFile();

  let sha = '';
  let shortSha = '';
  let commitDate = '';
  let commitMessage = '';
  let builtAt = '';
  let installedAt = '';

  if (installed) {
    const metaCandidates = [
      path.join(installDir, RISU_META_FILENAME),
      path.join(installDir, 'risu-version.json'),
    ];
    for (const metaPath of metaCandidates) {
      if (!existsSync(metaPath)) continue;
      try {
        const parsed = JSON.parse(readFileSync(metaPath, 'utf8')) as Record<string, unknown>;
        sha = typeof parsed.sha === 'string' ? parsed.sha.trim() : sha;
        shortSha =
          typeof parsed.shortSha === 'string' && parsed.shortSha.trim()
            ? parsed.shortSha.trim()
            : sha
              ? sha.slice(0, 7)
              : shortSha;
        commitDate = typeof parsed.commitDate === 'string' ? parsed.commitDate : commitDate;
        commitMessage = typeof parsed.commitMessage === 'string' ? parsed.commitMessage : commitMessage;
        builtAt = typeof parsed.builtAt === 'string' ? parsed.builtAt : builtAt;
        installedAt = typeof parsed.installedAt === 'string' ? parsed.installedAt : installedAt;
        if (sha || builtAt) break;
      } catch {
        /* ignore malformed meta */
      }
    }
  }

  return {
    installed,
    hasOtaOverride: installed,
    installDir,
    sha,
    shortSha: shortSha || (sha ? sha.slice(0, 7) : ''),
    commitDate,
    commitMessage,
    builtAt,
    installedAt,
    sizeBytes: installed ? computeDirSizeBytes(installDir) : 0,
  };
}

/**
 * 순수 Node.js ZIP 안전 해제기 (외부 바이너리 의존성 없음, Zip Slip 차단).
 */
export function extractRisuZipSafely(zipBuf: Buffer, outDir: string): { fileCount: number; extractedBytes: number } {
  let eocdPos = -1;
  const minPos = Math.max(0, zipBuf.length - 65557);
  for (let i = zipBuf.length - 22; i >= minPos; i -= 1) {
    if (zipBuf.readUInt32LE(i) === 0x06054b50) {
      eocdPos = i;
      break;
    }
  }
  if (eocdPos < 0) {
    throw new Error('유효한 RisuAI ZIP 아카이브(EOCD)가 아닙니다.');
  }

  const totalEntries = zipBuf.readUInt16LE(eocdPos + 10);
  let pos = zipBuf.readUInt32LE(eocdPos + 16);
  const baseOut = path.resolve(outDir);
  mkdirSync(baseOut, { recursive: true });

  let fileCount = 0;
  let extractedBytes = 0;

  for (let idx = 0; idx < totalEntries; idx += 1) {
    if (pos + 46 > zipBuf.length || zipBuf.readUInt32LE(pos) !== 0x02014b50) {
      throw new Error('ZIP 중앙 디렉터리 시그니처가 손상되었습니다.');
    }
    const method = zipBuf.readUInt16LE(pos + 10);
    const compSize = zipBuf.readUInt32LE(pos + 20);
    const uncompSize = zipBuf.readUInt32LE(pos + 24);
    const nameLen = zipBuf.readUInt16LE(pos + 28);
    const extraLen = zipBuf.readUInt16LE(pos + 30);
    const commentLen = zipBuf.readUInt16LE(pos + 32);
    const externalAttrs = zipBuf.readUInt32LE(pos + 38);
    const localHeaderOffset = zipBuf.readUInt32LE(pos + 42);
    const rawName = zipBuf
      .subarray(pos + 46, pos + 46 + nameLen)
      .toString('utf8')
      .replace(/\\/g, '/');
    pos += 46 + nameLen + extraLen + commentLen;

    // Skip Unix symlinks (mode 0120000)
    const unixMode = (externalAttrs >>> 16) & 0xf000;
    if (unixMode === 0xa000) continue;

    if (!rawName || rawName.endsWith('/')) continue;
    if (rawName.includes('\0') || rawName.startsWith('/') || /^[A-Za-z]:/.test(rawName)) {
      throw new Error(`안전하지 않은 ZIP 경로가 감지되었습니다: ${rawName}`);
    }
    const segments = rawName.split('/');
    if (segments.some((seg) => seg === '..')) {
      throw new Error(`경로 이탈 ZIP 항목이 감지되었습니다: ${rawName}`);
    }

    const target = path.resolve(baseOut, rawName);
    if (target !== baseOut && !target.startsWith(baseOut + path.sep)) {
      throw new Error(`출력 디렉터리 외부 경로가 차단되었습니다: ${rawName}`);
    }

    if (localHeaderOffset + 30 > zipBuf.length || zipBuf.readUInt32LE(localHeaderOffset) !== 0x04034b50) {
      throw new Error(`ZIP 로컬 헤더가 손상되었습니다: ${rawName}`);
    }
    const lNameLen = zipBuf.readUInt16LE(localHeaderOffset + 26);
    const lExtraLen = zipBuf.readUInt16LE(localHeaderOffset + 28);
    const dataStart = localHeaderOffset + 30 + lNameLen + lExtraLen;
    if (dataStart + compSize > zipBuf.length) {
      throw new Error(`ZIP 항목 데이터가 잘려 있습니다: ${rawName}`);
    }

    const compSlice = zipBuf.subarray(dataStart, dataStart + compSize);
    let data: Buffer;
    if (method === 0) {
      data = compSlice;
    } else if (method === 8) {
      const remaining = MAX_RISU_EXTRACTED_BYTES - extractedBytes;
      if (uncompSize > remaining) {
        throw new Error('압축 해제 용량 한도를 초과했습니다.');
      }
      data = inflateRawSync(compSlice, { maxOutputLength: Math.max(1024, remaining) });
    } else {
      throw new Error(`지원하지 않는 ZIP 압축 방식(${method}): ${rawName}`);
    }

    extractedBytes += data.length;
    if (extractedBytes > MAX_RISU_EXTRACTED_BYTES) {
      throw new Error('압축 해제 총 용량 한도를 초과했습니다.');
    }

    mkdirSync(path.dirname(target), { recursive: true });
    writeFileSync(target, data);
    fileCount += 1;
  }

  return { fileCount, extractedBytes };
}

async function fetchWithTrustedRedirects(
  url: string,
  allowLoopback: boolean,
  timeoutMs = 30_000
): Promise<Response> {
  let currentUrl = url;
  for (let hops = 0; hops < 8; hops += 1) {
    if (!isTrustedRisuDownloadUrl(currentUrl, allowLoopback)) {
      throw new Error(`신뢰할 수 없는 RisuAI 다운로드 주소입니다: ${currentUrl}`);
    }
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), timeoutMs);
    let res: Response;
    try {
      res = await fetch(currentUrl, {
        method: 'GET',
        redirect: 'manual',
        signal: ctrl.signal,
        headers: {
          'User-Agent': 'RONA-Desktop/1.0',
          Accept: '*/*',
        },
      });
    } finally {
      clearTimeout(timer);
    }

    if (res.status >= 300 && res.status < 400) {
      const loc = res.headers.get('location');
      if (!loc) throw new Error(`리다이렉트 대상이 없습니다 (${res.status}).`);
      currentUrl = new URL(loc, currentUrl).toString();
      continue;
    }
    if (!res.ok) {
      throw new Error(`다운로드 실패 (${res.status} ${res.statusText})`);
    }
    return res;
  }
  throw new Error('다운로드 리다이렉트 횟수 한도를 초과했습니다.');
}

async function downloadBundleToFile(
  bundleUrl: string,
  destFile: string,
  allowLoopback: boolean
): Promise<{ sha256: string; totalBytes: number }> {
  const res = await fetchWithTrustedRedirects(bundleUrl, allowLoopback, 120_000);
  const contentLength = Number(res.headers.get('content-length') || '0');
  const expectedTotal = Number.isFinite(contentLength) && contentLength > 0 ? contentLength : 0;

  if (expectedTotal > MAX_RISU_ZIP_BYTES) {
    throw new Error('RisuAI 번들 크기가 허용 한도를 초과했습니다.');
  }

  mkdirSync(path.dirname(destFile), { recursive: true });
  const hash = createHash('sha256');
  const ws = createWriteStream(destFile);
  let wsErr: Error | null = null;
  ws.on('error', (err) => {
    wsErr = err;
  });

  let downloaded = 0;
  try {
    if (!res.body) {
      const buf = Buffer.from(await res.arrayBuffer());
      if (buf.length > MAX_RISU_ZIP_BYTES) {
        throw new Error('RisuAI 번들 크기가 허용 한도를 초과했습니다.');
      }
      hash.update(buf);
      ws.write(buf);
      downloaded = buf.length;
    } else {
      const reader = res.body.getReader();
      while (true) {
        if (wsErr) throw wsErr;
        const { done, value } = await reader.read();
        if (done) break;
        if (!value || value.byteLength === 0) continue;
        downloaded += value.byteLength;
        if (downloaded > MAX_RISU_ZIP_BYTES) {
          await reader.cancel();
          throw new Error('RisuAI 번들 크기가 허용 한도를 초과했습니다.');
        }
        const chunk = Buffer.from(value.buffer, value.byteOffset, value.byteLength);
        hash.update(chunk);
        if (!ws.write(chunk)) {
          await new Promise<void>((resolve, reject) => {
            const onDrain = () => {
              ws.off('error', onErr);
              resolve();
            };
            const onErr = (err: Error) => {
              ws.off('drain', onDrain);
              reject(err);
            };
            ws.once('drain', onDrain);
            ws.once('error', onErr);
          });
        }
        const pct =
          expectedTotal > 0
            ? Math.min(84, Math.max(5, Math.round(5 + (downloaded / expectedTotal) * 79)))
            : Math.min(80, Math.max(10, Math.round(10 + (downloaded / (58 * 1024 * 1024)) * 70)));
        const mbDone = (downloaded / (1024 * 1024)).toFixed(1);
        const mbTotal = expectedTotal > 0 ? ` / ${(expectedTotal / (1024 * 1024)).toFixed(1)} MB` : ' MB';
        updateProgress({
          stage: 'downloading',
          percent: pct,
          downloadedBytes: downloaded,
          totalBytes: expectedTotal,
          message: `RisuAI 다운로드 중 (${mbDone}${mbTotal})...`,
        });
      }
    }
    await new Promise<void>((resolve, reject) => {
      ws.on('finish', resolve);
      ws.on('error', reject);
      ws.end();
    });
  } catch (err) {
    ws.destroy();
    rmSync(destFile, { force: true });
    throw err;
  }

  return { sha256: hash.digest('hex'), totalBytes: downloaded };
}

export async function installRisuFromManifest(
  opts: RisuInstallOptions = {}
): Promise<RisuInstallResult> {
  const manifestUrl = (opts.manifestUrl || DEFAULT_RISU_MANIFEST_URL).trim();
  const allowLoopback = Boolean(opts.allowLoopback);
  const log = opts.logger ?? (() => {});

  if (!isTrustedRisuDownloadUrl(manifestUrl, allowLoopback)) {
    throw new Error('보안상 신뢰된 HTTPS RisuAI 설치 주소만 지원합니다.');
  }
  if (risuInstallInFlight) {
    throw new Error('이미 RisuAI 설치가 진행 중입니다.');
  }

  risuInstallInFlight = true;
  const miniAppsRoot = resolveRisuMiniAppsRoot(opts.baseRoot);
  const targetDir = resolveRisuInstallDir(opts.baseRoot);
  const stagingDir = path.join(miniAppsRoot, 'risu_staging');
  const backupDir = path.join(miniAppsRoot, 'risu_prev');
  const tempZipPath = path.join(miniAppsRoot, `risu_download_${Date.now()}.zip`);

  updateProgress({
    active: true,
    stage: 'manifest',
    percent: 2,
    downloadedBytes: 0,
    totalBytes: 0,
    message: 'RisuAI 최신 버전 정보를 확인하는 중...',
  });

  try {
    mkdirSync(miniAppsRoot, { recursive: true });
    const manifestRes = await fetchWithTrustedRedirects(manifestUrl, allowLoopback, 20_000);
    const manifest = (await manifestRes.json()) as RisuManifestPayload;

    const remoteSha = (manifest.sha || '').trim();
    const shortSha = (manifest.shortSha || (remoteSha ? remoteSha.slice(0, 7) : '')).trim();
    const commitDate = (manifest.commitDate || '').trim();
    const commitMessage = (manifest.commitMessage || '').trim();
    const builtAt = (manifest.builtAt || '').trim();
    const expectedSha256 = normalizeOptionalSha256(manifest.sha256);

    let bundleUrl = (manifest.bundleUrl || '').trim();
    if (!bundleUrl) {
      const slashIdx = manifestUrl.lastIndexOf('/');
      if (slashIdx > 0) {
        bundleUrl = `${manifestUrl.slice(0, slashIdx + 1)}risu-bundle.zip`;
      }
    }
    if (!isTrustedRisuDownloadUrl(bundleUrl, allowLoopback)) {
      throw new Error('신뢰된 RisuAI 번들 다운로드 주소가 아닙니다.');
    }

    const existing = getRisuInstallStatus({ baseRoot: opts.baseRoot });
    const currentSha = (opts.currentSha || existing.sha || '').trim();
    const currentBuiltAt = (opts.currentBuiltAt || existing.builtAt || '').trim();
    const sameSha = Boolean(remoteSha && currentSha && remoteSha.toLowerCase() === currentSha.toLowerCase());
    const sameBuild = !builtAt || !currentBuiltAt || builtAt === currentBuiltAt;

    if (!opts.force && existing.installed && sameSha && sameBuild) {
      return {
        ok: true,
        updated: false,
        upToDate: true,
        sha: remoteSha,
        shortSha,
        commitDate,
        commitMessage,
        builtAt,
        installDir: targetDir,
        message: '이미 최신 버전의 RisuAI가 설치되어 있습니다.',
      };
    }

    log(`[RisuAI] PC 로컬 설치 시작: ${bundleUrl}`);
    const dl = await downloadBundleToFile(bundleUrl, tempZipPath, allowLoopback);

    updateProgress({
      stage: 'verifying',
      percent: 88,
      downloadedBytes: dl.totalBytes,
      totalBytes: dl.totalBytes,
      message: '다운로드 무결성 검증 중...',
    });

    if (expectedSha256 && dl.sha256.toLowerCase() !== expectedSha256) {
      throw new Error('RisuAI 번들의 SHA-256 무결성 검증에 실패했습니다.');
    }

    updateProgress({
      stage: 'extracting',
      percent: 93,
      message: 'RisuAI 번들 압축 해제 중...',
    });

    rmSync(stagingDir, { recursive: true, force: true });
    mkdirSync(stagingDir, { recursive: true });
    const zipBuf = readFileSync(tempZipPath);
    extractRisuZipSafely(zipBuf, stagingDir);

    const stagedIndex = path.join(stagingDir, 'index.html');
    if (!existsSync(stagedIndex) || !statSync(stagedIndex).isFile()) {
      throw new Error('다운로드한 RisuAI 번들에 index.html이 없습니다.');
    }

    const metaToSave = {
      sha: remoteSha,
      shortSha,
      commitDate,
      commitMessage,
      builtAt,
      bundleUrl,
      installedAt: new Date().toISOString(),
    };
    writeFileSync(path.join(stagingDir, RISU_META_FILENAME), JSON.stringify(metaToSave, null, 2), 'utf8');

    // Atomic directory swap (preserves save data in IndexedDB & SyncStore)
    rmSync(backupDir, { recursive: true, force: true });
    if (existsSync(targetDir)) {
      try {
        renameSync(targetDir, backupDir);
      } catch {
        rmSync(targetDir, { recursive: true, force: true });
      }
    }
    try {
      renameSync(stagingDir, targetDir);
    } catch (swapErr) {
      if (existsSync(backupDir) && !existsSync(targetDir)) {
        try {
          renameSync(backupDir, targetDir);
        } catch {
          /* ignore rollback failure */
        }
      }
      throw swapErr;
    }
    rmSync(backupDir, { recursive: true, force: true });

    updateProgress({
      stage: 'done',
      percent: 100,
      message: 'RisuAI 설치가 완료되었습니다.',
    });
    log(`[RisuAI] PC 로컬 설치 완료: ${targetDir} (${shortSha || 'latest'})`);

    return {
      ok: true,
      updated: true,
      upToDate: false,
      sha: remoteSha,
      shortSha,
      commitDate,
      commitMessage,
      builtAt,
      installDir: targetDir,
      message: shortSha
        ? `RisuAI (${shortSha}) 설치를 완료했습니다.`
        : 'RisuAI 설치를 완료했습니다.',
    };
  } catch (err) {
    rmSync(stagingDir, { recursive: true, force: true });
    throw err;
  } finally {
    rmSync(tempZipPath, { force: true });
    risuInstallInFlight = false;
    resetProgress();
  }
}

/**
 * RisuAI 실행 번들 파일(miniapps/risu)만 깔끔하게 제거합니다.
 * Electron IndexedDB('risuai'/'inlay') 및 PC↔모바일 SyncStore(sync/risuData)의 세이브 데이터는 100% 보존됩니다.
 */
export function uninstallRisuBundle(opts?: { baseRoot?: string; logger?: (msg: string) => void }): RisuUninstallResult {
  if (risuInstallInFlight) {
    throw new Error('RisuAI 설치가 진행 중이어서 제거할 수 없습니다.');
  }
  const miniAppsRoot = resolveRisuMiniAppsRoot(opts?.baseRoot);
  const targetDir = resolveRisuInstallDir(opts?.baseRoot);
  const existed = existsSync(targetDir);

  rmSync(targetDir, { recursive: true, force: true });
  rmSync(path.join(miniAppsRoot, 'risu_staging'), { recursive: true, force: true });
  rmSync(path.join(miniAppsRoot, 'risu_prev'), { recursive: true, force: true });

  opts?.logger?.(`[RisuAI] PC 실행 번들 제거 완료 (세이브 데이터 보존): ${targetDir}`);

  return {
    ok: true,
    removed: existed,
    preservedSaveData: true,
    installDir: targetDir,
  };
}
