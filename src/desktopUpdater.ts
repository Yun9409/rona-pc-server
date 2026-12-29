import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { appendFileSync, createReadStream, createWriteStream, existsSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';

export const DESKTOP_VERSION_JSON_URL =
  'https://github.com/Yun9409/rona-pc-server/releases/download/desktop-latest/desktop-version.json';
export const DESKTOP_LATEST_EXE_URL =
  'https://github.com/Yun9409/rona-pc-server/releases/download/desktop-latest/RONA-Desktop-Setup-latest.exe';
export const DESKTOP_LATEST_SHA256_URL =
  'https://github.com/Yun9409/rona-pc-server/releases/download/desktop-latest/RONA-Desktop-Setup-latest.exe.sha256';
export const DESKTOP_LATEST_SHASUMS_URL =
  'https://github.com/Yun9409/rona-pc-server/releases/download/desktop-latest/SHA256SUMS.txt';
export const DESKTOP_RELEASE_API_URL =
  'https://api.github.com/repos/Yun9409/rona-pc-server/releases/tags/desktop-latest';
export const DESKTOP_RELEASE_FALLBACK_URL =
  'https://github.com/Yun9409/rona-pc-server/releases/tag/desktop-latest';
export const DESKTOP_RELEASE_LATEST_WEB_URL =
  'https://github.com/Yun9409/rona-pc-server/releases/latest';
export const DESKTOP_RELEASE_EXPANDED_ASSETS_URL =
  'https://github.com/Yun9409/rona-pc-server/releases/expanded_assets/desktop-latest';
export const DESKTOP_UPDATE_SKEW_MS = 2 * 60 * 1000;

export interface DesktopVersionManifest {
  version: string;
  tagName?: string;
  builtAt?: string;
  assetName?: string;
  assetSize?: number;
  downloadUrl: string;
  versionedDownloadUrl?: string;
  sha256?: string;
  webBundleSha256?: string;
}

export interface DesktopBuildMeta {
  appVersion: string;
  builtAt: string;
  releaseTag: string;
  webBundleSha256: string;
}

export interface DesktopReleaseAsset {
  name: string;
  size: number;
  browser_download_url: string;
  updated_at?: string;
  digest?: string;
}

export interface DesktopReleasePayload {
  tag_name?: string;
  html_url?: string;
  published_at?: string;
  created_at?: string;
  assets?: DesktopReleaseAsset[];
}

export interface DesktopUpdateCheckResult {
  ok: boolean;
  hasUpdate: boolean;
  currentVersion: string;
  latestVersion: string;
  currentBuiltAt: string;
  latestPublishedAt: string;
  assetName: string;
  assetSize: number;
  downloadUrl: string;
  expectedSha256: string;
  releaseUrl: string;
  reason?: 'version' | 'timestamp' | 'up_to_date';
  error?: string;
}

export interface DesktopUpdateProgress {
  stage: 'downloading' | 'verifying' | 'launching' | 'error';
  receivedBytes: number;
  totalBytes: number;
  percent: number;
  message: string;
}

export function normalizeDesktopVersion(raw: string): string {
  return String(raw || '')
    .trim()
    .replace(/^desktop-v/i, '')
    .replace(/^v/i, '');
}

export function extractVersionFromDesktopAssetName(
  assetName: string,
  fallbackTag = ''
): string {
  const m = String(assetName || '').match(/RONA-Desktop-Setup-([0-9]+\.[0-9]+\.[0-9]+(?:[-+][0-9A-Za-z.-]+)?)\.exe$/i);
  if (m && m[1]) return normalizeDesktopVersion(m[1]);
  const generic = String(assetName || '').match(/([0-9]+\.[0-9]+\.[0-9]+)/);
  if (generic && generic[1]) return normalizeDesktopVersion(generic[1]);
  return normalizeDesktopVersion(fallbackTag);
}

export function parseDesktopSha256Sums(text: string): Map<string, string> {
  const map = new Map<string, string>();
  for (const rawLine of String(text || '').split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#')) continue;
    const m = line.match(/^([a-fA-F0-9]{64})\s+\*?(.+)$/);
    if (!m) continue;
    const hash = m[1].toLowerCase();
    const file = path.basename(m[2].trim());
    if (file) map.set(file, hash);
  }
  return map;
}

export function isTrustedDesktopDownloadUrl(rawUrl: string): boolean {
  try {
    const u = new URL(rawUrl);
    if (u.protocol !== 'https:') return false;
    const host = u.hostname.toLowerCase();
    if (host === 'github.com') {
      return /^\/Yun9409\/rona-pc-server\/releases\/download\//i.test(u.pathname);
    }
    if (
      host === 'objects.githubusercontent.com' ||
      host === 'release-assets.githubusercontent.com' ||
      host === 'github-releases.githubusercontent.com'
    ) {
      return true;
    }
    return false;
  } catch {
    return false;
  }
}

export function resolveLatestPublishedAt(
  release: DesktopReleasePayload,
  exeAsset?: DesktopReleaseAsset | null
): string {
  const candidates = [exeAsset?.updated_at, release.published_at, release.created_at]
    .filter((v): v is string => typeof v === 'string' && v.trim().length > 0);
  let bestStr = '';
  let bestMs = -Infinity;
  for (const c of candidates) {
    const ms = Date.parse(c);
    if (Number.isFinite(ms) && ms > bestMs) {
      bestMs = ms;
      bestStr = c;
    }
  }
  return bestStr;
}

export function selectDesktopReleaseAssets(release: DesktopReleasePayload): {
  exeAsset: DesktopReleaseAsset | null;
  shaSumsAsset: DesktopReleaseAsset | null;
  releaseUrl: string;
  latestPublishedAt: string;
  latestVersion: string;
} {
  const assets = Array.isArray(release.assets) ? release.assets : [];
  const exeCandidates = assets.filter(
    (a) =>
      a &&
      typeof a.name === 'string' &&
      /^RONA-Desktop-Setup-.*\.exe$/i.test(a.name) &&
      typeof a.browser_download_url === 'string'
  );
  exeCandidates.sort((a, b) => {
    const ta = Date.parse(a.updated_at || '') || 0;
    const tb = Date.parse(b.updated_at || '') || 0;
    return tb - ta;
  });
  const exeAsset = exeCandidates[0] || null;
  const shaSumsAsset =
    assets.find(
      (a) =>
        a &&
        typeof a.name === 'string' &&
        a.name.toLowerCase() === 'sha256sums.txt' &&
        typeof a.browser_download_url === 'string'
    ) || null;
  const latestPublishedAt = resolveLatestPublishedAt(release, exeAsset);
  const latestVersion = exeAsset
    ? extractVersionFromDesktopAssetName(exeAsset.name, release.tag_name || '')
    : normalizeDesktopVersion(release.tag_name || '');

  return {
    exeAsset,
    shaSumsAsset,
    releaseUrl: release.html_url || DESKTOP_RELEASE_FALLBACK_URL,
    latestPublishedAt,
    latestVersion,
  };
}

export function compareDesktopVersions(a: string, b: string): number {
  const pa = normalizeDesktopVersion(a).split('-')[0].split('.').map((n) => parseInt(n, 10) || 0);
  const pb = normalizeDesktopVersion(b).split('-')[0].split('.').map((n) => parseInt(n, 10) || 0);
  const len = Math.max(pa.length, pb.length);
  for (let i = 0; i < len; i += 1) {
    const va = pa[i] ?? 0;
    const vb = pb[i] ?? 0;
    if (va !== vb) return va > vb ? 1 : -1;
  }
  return 0;
}

export function evaluateDesktopUpdate(input: {
  currentVersion: string;
  currentBuiltAt: string;
  latestVersion: string;
  latestPublishedAt: string;
  skewMs?: number;
}): { hasUpdate: boolean; reason: 'version' | 'timestamp' | 'up_to_date' } {
  const curVer = normalizeDesktopVersion(input.currentVersion);
  const latVer = normalizeDesktopVersion(input.latestVersion);
  if (latVer && curVer) {
    const cmp = compareDesktopVersions(latVer, curVer);
    if (cmp > 0) {
      return { hasUpdate: true, reason: 'version' };
    }
    if (cmp < 0) {
      return { hasUpdate: false, reason: 'up_to_date' };
    }
  }

  const skewMs =
    typeof input.skewMs === 'number' && Number.isFinite(input.skewMs) && input.skewMs >= 0
      ? input.skewMs
      : DESKTOP_UPDATE_SKEW_MS;
  const curMs = Date.parse(input.currentBuiltAt || '');
  const latMs = Date.parse(input.latestPublishedAt || '');
  if (Number.isFinite(curMs) && Number.isFinite(latMs) && latMs > curMs + skewMs) {
    return { hasUpdate: true, reason: 'timestamp' };
  }

  return { hasUpdate: false, reason: 'up_to_date' };
}

export async function verifyFileSha256(
  filePath: string,
  expectedSha256: string
): Promise<{ ok: boolean; actualSha256: string }> {
  const expected = String(expectedSha256 || '').trim().toLowerCase();
  if (!/^[a-f0-9]{64}$/.test(expected)) {
    return { ok: false, actualSha256: '' };
  }
  const actualSha256 = await new Promise<string>((resolve, reject) => {
    const hash = createHash('sha256');
    const stream = createReadStream(filePath);
    stream.on('data', (chunk) => hash.update(chunk));
    stream.on('error', reject);
    stream.on('end', () => resolve(hash.digest('hex').toLowerCase()));
  });
  return {
    ok: actualSha256 === expected,
    actualSha256,
  };
}

export function parseGitHubAssetSha256Digest(digest?: string | null): string {
  const m = String(digest || '').trim().match(/^sha256:([a-fA-F0-9]{64})$/i);
  return m ? m[1].toLowerCase() : '';
}

function appendCacheBustParam(rawUrl: string): string {
  try {
    const u = new URL(rawUrl);
    u.searchParams.set('t', String(Date.now()));
    return u.toString();
  } catch {
    const sep = rawUrl.includes('?') ? '&' : '?';
    return `${rawUrl}${sep}t=${Date.now()}`;
  }
}

async function fetchSha256ForAsset(
  fetchFn: typeof fetch,
  currentVersion: string,
  assetName: string,
  shaUrls: string[]
): Promise<string> {
  for (const rawUrl of shaUrls) {
    if (!rawUrl) continue;
    try {
      const shaRes = await fetchFn(appendCacheBustParam(rawUrl), {
        headers: {
          'Cache-Control': 'no-cache',
          Pragma: 'no-cache',
          'User-Agent': `RONA-Desktop/${currentVersion || '1.0'}`,
        },
        redirect: 'follow',
      });
      if (!shaRes.ok) continue;
      const shaText = await shaRes.text();
      const map = parseDesktopSha256Sums(shaText);
      const exact = map.get(assetName) || map.get('RONA-Desktop-Setup-latest.exe');
      if (exact) return exact;
      const bareMatch = shaText.trim().match(/^([a-fA-F0-9]{64})\b/);
      if (bareMatch) return bareMatch[1].toLowerCase();
    } catch {
      /* 다음 후보 URL 시도 */
    }
  }
  return '';
}

function buildResultFromGitHubReleasePayload(
  release: DesktopReleasePayload,
  currentVersion: string,
  currentBuiltAt: string,
  fetchFn: typeof fetch
): Promise<DesktopUpdateCheckResult> {
  return (async () => {
    const selected = selectDesktopReleaseAssets(release);
    if (!selected.exeAsset) {
      throw new Error('최신 릴리스에서 RONA-Desktop-Setup-*.exe 설치 파일을 찾지 못했습니다.');
    }

    let expectedSha256 = parseGitHubAssetSha256Digest(selected.exeAsset.digest);
    if (!expectedSha256 && selected.shaSumsAsset?.browser_download_url) {
      expectedSha256 = await fetchSha256ForAsset(fetchFn, currentVersion, selected.exeAsset.name, [
        selected.shaSumsAsset.browser_download_url,
      ]);
    }

    const evalRes = evaluateDesktopUpdate({
      currentVersion,
      currentBuiltAt,
      latestVersion: selected.latestVersion,
      latestPublishedAt: selected.latestPublishedAt,
    });

    return {
      ok: true,
      hasUpdate: evalRes.hasUpdate,
      reason: evalRes.reason,
      currentVersion,
      latestVersion: selected.latestVersion || currentVersion,
      currentBuiltAt,
      latestPublishedAt: selected.latestPublishedAt,
      assetName: selected.exeAsset.name,
      assetSize: Number(selected.exeAsset.size) || 0,
      downloadUrl: selected.exeAsset.browser_download_url,
      expectedSha256,
      releaseUrl: selected.releaseUrl,
    };
  })();
}

async function resolveDesktopUpdateViaWebRedirectFallback(opts: {
  currentVersion: string;
  currentBuiltAt: string;
  fetchFn: typeof fetch;
}): Promise<DesktopUpdateCheckResult | null> {
  const { currentVersion, currentBuiltAt, fetchFn } = opts;
  const headers = {
    'Cache-Control': 'no-cache',
    Pragma: 'no-cache',
    'User-Agent': `RONA-Desktop/${currentVersion || '1.0'}`,
  };

  let assetName = '';
  let expectedSha256 = '';
  let latestVersion = '';
  let downloadUrl = '';
  let latestPublishedAt = '';

  // 1) 레이트 리밋이 없는 GitHub 정적 체크섬 파일(SHA256SUMS.txt / -latest.exe.sha256) 조회
  try {
    const sumsRes = await fetchFn(appendCacheBustParam(DESKTOP_LATEST_SHASUMS_URL), {
      headers,
      redirect: 'follow',
    });
    if (sumsRes.ok) {
      const sumsText = await sumsRes.text();
      const map = parseDesktopSha256Sums(sumsText);
      for (const [name, hash] of map.entries()) {
        if (/^RONA-Desktop-Setup-[0-9]+\.[0-9]+\.[0-9]+.*\.exe$/i.test(name)) {
          assetName = name;
          expectedSha256 = hash;
          latestVersion = extractVersionFromDesktopAssetName(name);
          downloadUrl = `https://github.com/Yun9409/rona-pc-server/releases/download/desktop-latest/${name}`;
          break;
        }
      }
      if (!expectedSha256 && map.has('RONA-Desktop-Setup-latest.exe')) {
        assetName = 'RONA-Desktop-Setup-latest.exe';
        expectedSha256 = map.get('RONA-Desktop-Setup-latest.exe') || '';
        downloadUrl = DESKTOP_LATEST_EXE_URL;
      }
    }
  } catch {
    /* 다음 폴백 시도 */
  }

  // 2) expanded_assets HTML 또는 releases/latest 웹 리다이렉트 파싱 (api.github.com 미사용)
  if (!latestVersion || !downloadUrl) {
    try {
      const expandedRes = await fetchFn(appendCacheBustParam(DESKTOP_RELEASE_EXPANDED_ASSETS_URL), {
        headers: { ...headers, Accept: 'text/html' },
        redirect: 'follow',
      });
      if (expandedRes.ok) {
        const html = await expandedRes.text();
        const verMatch = html.match(
          /\/Yun9409\/rona-pc-server\/releases\/download\/desktop-latest\/(RONA-Desktop-Setup-[0-9]+\.[0-9]+\.[0-9]+[^"'\s<>]*\.exe)/i
        );
        if (verMatch && verMatch[1]) {
          assetName = assetName || verMatch[1];
          latestVersion = latestVersion || extractVersionFromDesktopAssetName(verMatch[1]);
          downloadUrl =
            downloadUrl ||
            `https://github.com/Yun9409/rona-pc-server/releases/download/desktop-latest/${verMatch[1]}`;
        }
        const dtMatch = html.match(/<relative-time[^>]*datetime="([^"]+)"/i);
        if (dtMatch && dtMatch[1]) {
          latestPublishedAt = dtMatch[1];
        }
      }
    } catch {
      /* 다음 폴백 시도 */
    }
  }

  if (!latestVersion) {
    try {
      const webRes = await fetchFn(DESKTOP_RELEASE_LATEST_WEB_URL, {
        headers: { ...headers, Accept: 'text/html' },
        redirect: 'follow',
      });
      const finalUrl = webRes.url || '';
      const tagMatch = finalUrl.match(/\/releases\/tag\/([^/?#]+)/i);
      if (tagMatch && tagMatch[1]) {
        latestVersion = normalizeDesktopVersion(decodeURIComponent(tagMatch[1]));
      }
      if (!latestVersion && webRes.ok) {
        const html = await webRes.text();
        const canonMatch = html.match(/\/releases\/tag\/(desktop-v[0-9.]+|v[0-9.]+)/i);
        if (canonMatch && canonMatch[1]) {
          latestVersion = normalizeDesktopVersion(canonMatch[1]);
        }
      }
    } catch {
      /* 무시 */
    }
  }

  if (!downloadUrl && (latestVersion || expectedSha256)) {
    downloadUrl = DESKTOP_LATEST_EXE_URL;
    assetName = assetName || (latestVersion ? `RONA-Desktop-Setup-${latestVersion}.exe` : 'RONA-Desktop-Setup-latest.exe');
  }

  if (!expectedSha256 && downloadUrl) {
    expectedSha256 = await fetchSha256ForAsset(fetchFn, currentVersion, assetName, [
      DESKTOP_LATEST_SHA256_URL,
      DESKTOP_LATEST_SHASUMS_URL,
    ]);
  }

  if (!downloadUrl || !latestVersion) {
    return null;
  }

  const evalRes = evaluateDesktopUpdate({
    currentVersion,
    currentBuiltAt,
    latestVersion,
    latestPublishedAt,
  });

  return {
    ok: true,
    hasUpdate: evalRes.hasUpdate,
    reason: evalRes.reason,
    currentVersion,
    latestVersion,
    currentBuiltAt,
    latestPublishedAt,
    assetName: assetName || `RONA-Desktop-Setup-${latestVersion}.exe`,
    assetSize: 0,
    downloadUrl,
    expectedSha256,
    releaseUrl: DESKTOP_RELEASE_FALLBACK_URL,
  };
}

export async function checkDesktopReleaseUpdate(opts: {
  currentVersion: string;
  currentBuiltAt: string;
  versionManifestUrl?: string;
  releaseApiUrl?: string;
  fetchImpl?: typeof fetch;
}): Promise<DesktopUpdateCheckResult> {
  const fetchFn = opts.fetchImpl ?? fetch;
  const manifestUrl = opts.versionManifestUrl || DESKTOP_VERSION_JSON_URL;
  const apiUrl = opts.releaseApiUrl || DESKTOP_RELEASE_API_URL;
  const currentVersion = normalizeDesktopVersion(opts.currentVersion);
  const currentBuiltAt = opts.currentBuiltAt || '';

  // 1) 최우선: GitHub API 레이트 리밋(시간당 60회) 영향을 받지 않는 정적 desktop-version.json 조회
  if (!opts.releaseApiUrl) {
    try {
      const staticRes = await fetchFn(appendCacheBustParam(manifestUrl), {
        headers: {
          Accept: 'application/json',
          'Cache-Control': 'no-cache',
          Pragma: 'no-cache',
          'User-Agent': `RONA-Desktop/${currentVersion || '1.0'}`,
        },
        redirect: 'follow',
      });
      if (staticRes.ok) {
        const raw = (await staticRes.json()) as Partial<DesktopVersionManifest> & DesktopReleasePayload;
        if (raw && typeof raw.version === 'string' && typeof raw.downloadUrl === 'string' && raw.downloadUrl.trim()) {
          const latestVersion = normalizeDesktopVersion(raw.version);
          const assetName =
            typeof raw.assetName === 'string' && raw.assetName.trim()
              ? raw.assetName.trim()
              : `RONA-Desktop-Setup-${latestVersion}.exe`;
          const latestPublishedAt = typeof raw.builtAt === 'string' ? raw.builtAt : '';
          let expectedSha256 =
            typeof raw.sha256 === 'string' && /^[a-fA-F0-9]{64}$/.test(raw.sha256.trim())
              ? raw.sha256.trim().toLowerCase()
              : '';
          if (!expectedSha256) {
            expectedSha256 = await fetchSha256ForAsset(fetchFn, currentVersion, assetName, [
              DESKTOP_LATEST_SHA256_URL,
              DESKTOP_LATEST_SHASUMS_URL,
            ]);
          }
          const evalRes = evaluateDesktopUpdate({
            currentVersion,
            currentBuiltAt,
            latestVersion,
            latestPublishedAt,
          });
          return {
            ok: true,
            hasUpdate: evalRes.hasUpdate,
            reason: evalRes.reason,
            currentVersion,
            latestVersion: latestVersion || currentVersion,
            currentBuiltAt,
            latestPublishedAt,
            assetName,
            assetSize: Number(raw.assetSize) || 0,
            downloadUrl: raw.downloadUrl.trim(),
            expectedSha256,
            releaseUrl: DESKTOP_RELEASE_FALLBACK_URL,
          };
        }
        // 테스트 mock 등이 GitHub Release API 페이로드({ assets: [...] })를 반환한 경우 호환 처리
        if (raw && Array.isArray(raw.assets)) {
          return await buildResultFromGitHubReleasePayload(raw, currentVersion, currentBuiltAt, fetchFn);
        }
      }
    } catch {
      /* 정적 JSON 미배포·일시 오류 시 아래 폴백 경로로 진행 */
    }
  }

  // 2) 폴백: GitHub Release API 조회 (403/429 발생 시 즉시 웹 리다이렉트·정적 체크섬 파싱으로 우회)
  let apiStatus = 0;
  let apiStatusText = '';
  try {
    const res = await fetchFn(appendCacheBustParam(apiUrl), {
      headers: {
        Accept: 'application/vnd.github+json',
        'Cache-Control': 'no-cache',
        Pragma: 'no-cache',
        'User-Agent': `RONA-Desktop/${currentVersion || '1.0'}`,
      },
      redirect: 'follow',
    });
    apiStatus = res.status;
    apiStatusText = res.statusText;
    if (res.ok) {
      const release = (await res.json()) as DesktopReleasePayload;
      return await buildResultFromGitHubReleasePayload(release, currentVersion, currentBuiltAt, fetchFn);
    }
  } catch {
    /* 네트워크/API 실패 시 웹 리다이렉트 폴백 시도 */
  }

  // 3) 403 rate limit exceeded 등 API 제한 우회: GitHub 웹 리다이렉트 및 정적 SHA256 파일 파싱
  const fallbackResult = await resolveDesktopUpdateViaWebRedirectFallback({
    currentVersion,
    currentBuiltAt,
    fetchFn,
  });
  if (fallbackResult) {
    return fallbackResult;
  }

  throw new Error(
    apiStatus > 0
      ? `릴리스 조회 실패 (${apiStatus} ${apiStatusText})`
      : '최신 데스크톱 릴리스 정보를 조회하지 못했습니다.'
  );
}

export async function downloadAndVerifyDesktopInstaller(opts: {
  downloadUrl: string;
  assetName: string;
  expectedSha256: string;
  destDir?: string;
  fetchImpl?: typeof fetch;
  allowUntrustedUrlForTest?: boolean;
  onProgress?: (progress: DesktopUpdateProgress) => void;
}): Promise<{ filePath: string; actualSha256: string; sizeBytes: number }> {
  const fetchFn = opts.fetchImpl ?? fetch;
  if (!opts.allowUntrustedUrlForTest && !isTrustedDesktopDownloadUrl(opts.downloadUrl)) {
    throw new Error('신뢰할 수 없는 업데이트 다운로드 주소입니다.');
  }
  const expected = String(opts.expectedSha256 || '').trim().toLowerCase();
  if (!/^[a-f0-9]{64}$/.test(expected)) {
    throw new Error('SHA256SUMS.txt 해시 정보가 없어 설치를 중단했습니다.');
  }

  const baseName = path.basename(opts.assetName || 'RONA-Desktop-Setup.exe').replace(/[^A-Za-z0-9._-]/g, '_');
  const safeName = baseName.toLowerCase().endsWith('.exe') ? baseName : `${baseName}.exe`;
  const targetDir = opts.destDir || os.tmpdir();
  mkdirSync(targetDir, { recursive: true });
  const destPath = path.join(targetDir, `rona-update-${Date.now()}-${safeName}`);

  const removeIfExists = () => {
    try {
      if (existsSync(destPath)) rmSync(destPath, { force: true });
    } catch {
      /* 정리 실패 무시 */
    }
  };

  try {
    const res = await fetchFn(opts.downloadUrl, {
      headers: { 'User-Agent': 'RONA-Desktop-Updater/1.0' },
      redirect: 'follow',
    });
    if (!res.ok || !res.body) {
      throw new Error(`설치 파일 다운로드 실패 (${res.status} ${res.statusText})`);
    }
    const totalBytes = Number(res.headers.get('content-length') || '0') || 0;
    let receivedBytes = 0;
    let lastEmitAt = 0;

    const writer = createWriteStream(destPath);
    let writerErr: Error | null = null;
    writer.on('error', (err) => {
      writerErr = err;
    });
    const reader = res.body.getReader();

    try {
      while (true) {
        if (writerErr) throw writerErr;
        const { done, value } = await reader.read();
        if (done) break;
        if (value && value.byteLength > 0) {
          receivedBytes += value.byteLength;
          if (!writer.write(Buffer.from(value))) {
            await new Promise<void>((resolve, reject) => {
              const onDrain = () => {
                writer.off('error', onErr);
                resolve();
              };
              const onErr = (err: Error) => {
                writer.off('drain', onDrain);
                reject(err);
              };
              writer.once('drain', onDrain);
              writer.once('error', onErr);
            });
          }
          const now = Date.now();
          if (now - lastEmitAt >= 120 || (totalBytes > 0 && receivedBytes >= totalBytes)) {
            lastEmitAt = now;
            const pct = totalBytes > 0 ? Math.min(99, Math.round((receivedBytes / totalBytes) * 100)) : 0;
            opts.onProgress?.({
              stage: 'downloading',
              receivedBytes,
              totalBytes,
              percent: pct,
              message:
                totalBytes > 0
                  ? `설치 파일 다운로드 중 (${pct}%)`
                  : `설치 파일 다운로드 중 (${(receivedBytes / (1024 * 1024)).toFixed(1)} MB)`,
            });
          }
        }
      }
      await new Promise<void>((resolve, reject) => {
        writer.once('error', reject);
        writer.end(() => resolve());
      });
    } catch (streamErr) {
      writer.destroy();
      throw streamErr;
    }

    opts.onProgress?.({
      stage: 'verifying',
      receivedBytes,
      totalBytes: totalBytes || receivedBytes,
      percent: 99,
      message: 'SHA-256 무결성 검증 중...',
    });

    const verified = await verifyFileSha256(destPath, expected);
    if (!verified.ok) {
      removeIfExists();
      throw new Error(
        `SHA-256 무결성 검증 실패 (기대=${expected.slice(0, 12)}..., 실제=${verified.actualSha256.slice(0, 12)}...)`
      );
    }

    return {
      filePath: destPath,
      actualSha256: verified.actualSha256,
      sizeBytes: receivedBytes,
    };
  } catch (err) {
    removeIfExists();
    const message = err instanceof Error ? err.message : String(err);
    opts.onProgress?.({
      stage: 'error',
      receivedBytes: 0,
      totalBytes: 0,
      percent: 0,
      message,
    });
    throw err;
  }
}

function escapeCmdSetValue(value: string): string {
  return String(value || '')
    .replace(/[\r\n\0]/g, '')
    .replace(/%/g, '%%');
}

function formatCmdRelaunchArgs(args?: string[]): string {
  if (!Array.isArray(args) || args.length === 0) return '';
  return args
    .map((raw) => String(raw || '').replace(/[\r\n\0"]/g, '').trim())
    .filter(Boolean)
    .map((clean) => (/[\s&()^|<>]/.test(clean) ? `"${clean}"` : clean))
    .join(' ');
}

function isWindowsAbsolutePath(rawPath: string): boolean {
  return /^[A-Za-z]:[\\/]|^\\\\/.test(String(rawPath || '').trim());
}

function resolveMaybeWinPath(rawPath: string): string {
  const trimmed = String(rawPath || '').trim();
  if (!trimmed) return '';
  return isWindowsAbsolutePath(trimmed) ? path.win32.resolve(trimmed) : path.resolve(trimmed);
}

function dirnameMaybeWinPath(rawPath: string): string {
  const trimmed = String(rawPath || '').trim();
  if (!trimmed) return '';
  return isWindowsAbsolutePath(trimmed) ? path.win32.dirname(trimmed) : path.dirname(trimmed);
}

function basenameMaybeWinPath(rawPath: string): string {
  const trimmed = String(rawPath || '').trim();
  if (!trimmed) return '';
  return isWindowsAbsolutePath(trimmed) ? path.win32.basename(trimmed) : path.basename(trimmed);
}

function normalizeInstallDirForNsis(rawDir: string): string {
  const trimmed = String(rawDir || '').trim();
  if (!trimmed) return '';
  const resolved = resolveMaybeWinPath(trimmed);
  // NSIS /D= 규칙: 마지막 인자, 따옴표 없음, 드라이브 루트(C:\)를 제외하고 후행 역슬래시 제거
  if (/^[A-Za-z]:\\+$/.test(resolved)) {
    return `${resolved.slice(0, 2)}\\`;
  }
  return resolved.replace(/[\\/]+$/, '');
}

export function defaultDesktopUpdateLogPath(): string {
  const localAppData =
    process.env.LOCALAPPDATA || path.join(os.homedir(), 'AppData', 'Local');
  return path.join(localAppData, 'rona-pc-server', 'desktop-update.log');
}

export interface SilentNsisLaunchOptions {
  installerPath: string;
  installDir?: string;
  relaunchExePath?: string;
  relaunchArgs?: string[];
  waitPid?: number;
  extraWaitPids?: number[];
  maxWaitSeconds?: number;
  logFilePath?: string;
  tempDir?: string;
}

interface ResolvedSilentNsisParams {
  installerPath: string;
  installDir: string;
  targetExePath: string;
  targetImageName: string;
  relaunchArgsStr: string;
  waitPid: number;
  extraWaitPidsStr: string;
  maxWaitSeconds: number;
  logFilePath: string;
}

function resolveSilentNsisParams(opts: SilentNsisLaunchOptions): ResolvedSilentNsisParams {
  const installerPath = resolveMaybeWinPath(opts.installerPath);
  const targetExePath = opts.relaunchExePath ? resolveMaybeWinPath(opts.relaunchExePath) : '';
  const installDir = opts.installDir
    ? normalizeInstallDirForNsis(opts.installDir)
    : targetExePath
      ? normalizeInstallDirForNsis(dirnameMaybeWinPath(targetExePath))
      : '';
  const targetImageName = targetExePath ? basenameMaybeWinPath(targetExePath) : 'RONA Desktop.exe';
  const relaunchArgsStr = formatCmdRelaunchArgs(opts.relaunchArgs);
  const waitPid =
    typeof opts.waitPid === 'number' && Number.isFinite(opts.waitPid) && opts.waitPid > 0
      ? Math.trunc(opts.waitPid)
      : 0;
  const extraPids = Array.from(
    new Set(
      (opts.extraWaitPids || [])
        .filter((p) => typeof p === 'number' && Number.isFinite(p) && p > 0)
        .map((p) => Math.trunc(p))
        .filter((p) => p !== waitPid)
    )
  );
  const maxWaitSeconds =
    typeof opts.maxWaitSeconds === 'number' && Number.isFinite(opts.maxWaitSeconds) && opts.maxWaitSeconds >= 1
      ? Math.min(120, Math.trunc(opts.maxWaitSeconds))
      : 20;
  const logFilePath = opts.logFilePath
    ? path.resolve(opts.logFilePath)
    : defaultDesktopUpdateLogPath();

  return {
    installerPath,
    installDir,
    targetExePath,
    targetImageName,
    relaunchArgsStr,
    waitPid,
    extraWaitPidsStr: extraPids.join(' '),
    maxWaitSeconds,
    logFilePath,
  };
}

/**
 * PowerShell 실행 정책 / AMSI 영향을 받지 않는 순수 Windows detached .cmd 래퍼를 생성합니다.
 * - 매 단계를 %LOCALAPPDATA%\rona-pc-server\desktop-update.log에 기록
 * - waitPid + 설치 경로의 모든 RONA Desktop.exe + 자식 서버 PID 종료까지 최대 20초 폴링 대기
 * - NSIS 사일런트 실행: "<installer>" /S /currentuser /D=<installDir> (종료 코드 + 파일 변경 검증)
 * - 설치 성공 시 새 앱 재실행, 실패/미변경 시 즉시 기존 앱 복구 재실행 (explorer.exe 폴백 포함)
 */
export function buildSilentNsisUpdateScript(opts: SilentNsisLaunchOptions): string {
  const p = resolveSilentNsisParams(opts);

  return [
    '@echo off',
    'chcp 65001 >nul 2>&1',
    'setlocal EnableExtensions DisableDelayedExpansion',
    '',
    `if not defined RONA_UPD_INSTALLER set "RONA_UPD_INSTALLER=${escapeCmdSetValue(p.installerPath)}"`,
    `if not defined RONA_UPD_INSTALL_DIR set "RONA_UPD_INSTALL_DIR=${escapeCmdSetValue(p.installDir)}"`,
    `if not defined RONA_UPD_TARGET_EXE set "RONA_UPD_TARGET_EXE=${escapeCmdSetValue(p.targetExePath)}"`,
    `if not defined RONA_UPD_TARGET_IMAGE set "RONA_UPD_TARGET_IMAGE=${escapeCmdSetValue(p.targetImageName)}"`,
    `if not defined RONA_UPD_RELAUNCH_ARGS set "RONA_UPD_RELAUNCH_ARGS=${escapeCmdSetValue(p.relaunchArgsStr)}"`,
    `if not defined RONA_UPD_WAIT_PID set "RONA_UPD_WAIT_PID=${p.waitPid}"`,
    `if not defined RONA_UPD_EXTRA_PIDS set "RONA_UPD_EXTRA_PIDS=${escapeCmdSetValue(p.extraWaitPidsStr)}"`,
    `if not defined RONA_UPD_MAX_WAIT_SEC set "RONA_UPD_MAX_WAIT_SEC=${p.maxWaitSeconds}"`,
    `if not defined RONA_UPD_LOG_FILE set "RONA_UPD_LOG_FILE=${escapeCmdSetValue(p.logFilePath)}"`,
    '',
    'if not defined RONA_UPD_LOG_FILE set "RONA_UPD_LOG_FILE=%LOCALAPPDATA%\\rona-pc-server\\desktop-update.log"',
    'if not defined RONA_UPD_INSTALL_DIR set "RONA_UPD_INSTALL_DIR=%LOCALAPPDATA%\\Programs\\RONA Desktop"',
    'if not defined RONA_UPD_TARGET_EXE set "RONA_UPD_TARGET_EXE=%RONA_UPD_INSTALL_DIR%\\RONA Desktop.exe"',
    'if not defined RONA_UPD_TARGET_IMAGE set "RONA_UPD_TARGET_IMAGE=RONA Desktop.exe"',
    'if not defined RONA_UPD_MAX_WAIT_SEC set "RONA_UPD_MAX_WAIT_SEC=20"',
    '',
    'for %%L in ("%RONA_UPD_LOG_FILE%") do set "RONA_UPD_LOG_DIR=%%~dpL"',
    'if defined RONA_UPD_LOG_DIR if not exist "%RONA_UPD_LOG_DIR%" mkdir "%RONA_UPD_LOG_DIR%" 2>nul',
    '',
    'set "SYS32=%SystemRoot%\\System32"',
    'set "TASKLIST_EXE=%SYS32%\\tasklist.exe"',
    'set "FINDSTR_EXE=%SYS32%\\findstr.exe"',
    'set "TASKKILL_EXE=%SYS32%\\taskkill.exe"',
    'set "PING_EXE=%SYS32%\\ping.exe"',
    'set "EXPLORER_EXE=%SystemRoot%\\explorer.exe"',
    'set "META_FILE=%RONA_UPD_INSTALL_DIR%\\resources\\public\\desktop\\desktop-build-meta.json"',
    'set "SELF_SCRIPT=%~f0"',
    'set "UPDATE_SUCCEEDED=0"',
    'set "FILE_CHANGED=0"',
    'set "NSIS_EXIT=-1"',
    'set "RELAUNCH_OK=0"',
    '',
    'setlocal EnableDelayedExpansion',
    '>> "!RONA_UPD_LOG_FILE!" echo ========================================================================',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [START] Detached .cmd updater started script=!SELF_SCRIPT!',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [CONFIG] installer=!RONA_UPD_INSTALLER!',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [CONFIG] installDir=!RONA_UPD_INSTALL_DIR!',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [CONFIG] targetExe=!RONA_UPD_TARGET_EXE!',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [CONFIG] targetImage=!RONA_UPD_TARGET_IMAGE! waitPid=!RONA_UPD_WAIT_PID! extraPids=[!RONA_UPD_EXTRA_PIDS!] maxWaitSec=!RONA_UPD_MAX_WAIT_SEC!',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [CONFIG] relaunchArgs=!RONA_UPD_RELAUNCH_ARGS!',
    'endlocal',
    '',
    'rem ---- STEP 1: Record pre-install file fingerprints ----',
    'call :fingerprint "%RONA_UPD_TARGET_EXE%" PRE_EXE_SIG',
    'call :fingerprint "%META_FILE%" PRE_META_SIG',
    'setlocal EnableDelayedExpansion',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [PRE-CHECK] preExeSig=!PRE_EXE_SIG! preMetaSig=!PRE_META_SIG!',
    'endlocal',
    '',
    'rem ---- STEP 2: Poll until waitPid, all RONA Desktop.exe, and child server processes exit (max 20s) ----',
    'setlocal EnableDelayedExpansion',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [WAIT] Polling waitPid=!RONA_UPD_WAIT_PID! image=!RONA_UPD_TARGET_IMAGE! extraPids=[!RONA_UPD_EXTRA_PIDS!] maxWaitSec=!RONA_UPD_MAX_WAIT_SEC!',
    'endlocal',
    '',
    'set /a "WAIT_ELAPSED=0"',
    ':wait_loop',
    'call :check_processes_running',
    'if "%PROC_STILL_RUNNING%"=="0" goto :wait_all_exited',
    'setlocal EnableDelayedExpansion',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [WAIT] tick !WAIT_ELAPSED!/!RONA_UPD_MAX_WAIT_SEC!s alive waitPid=!WAIT_PID_ALIVE! targetImage=!TARGET_IMAGE_ALIVE! extraPids=!EXTRA_PID_ALIVE!',
    'endlocal',
    'if %WAIT_ELAPSED% GEQ %RONA_UPD_MAX_WAIT_SEC% goto :wait_timeout',
    'set /a "WAIT_ELAPSED+=1"',
    '"%PING_EXE%" -n 2 127.0.0.1 >nul 2>&1',
    'goto :wait_loop',
    '',
    ':wait_timeout',
    'setlocal EnableDelayedExpansion',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [WARN] Wait timeout !RONA_UPD_MAX_WAIT_SEC!s reached with processes still running waitPid=!WAIT_PID_ALIVE! targetImage=!TARGET_IMAGE_ALIVE! extraPids=!EXTRA_PID_ALIVE! — force-closing remaining processes',
    'if "!WAIT_PID_ALIVE!"=="1" goto :kill_wait_pid',
    'goto :after_kill_wait_pid',
    ':kill_wait_pid',
    '>> "!RONA_UPD_LOG_FILE!" "!TASKLIST_EXE!" /FI "PID eq !RONA_UPD_WAIT_PID!" /FO CSV /NH 2>&1',
    '>> "!RONA_UPD_LOG_FILE!" "!TASKKILL_EXE!" /F /T /PID !RONA_UPD_WAIT_PID! 2>&1',
    ':after_kill_wait_pid',
    'if "!TARGET_IMAGE_ALIVE!"=="1" goto :kill_target_img',
    'goto :after_kill_target_img',
    ':kill_target_img',
    '>> "!RONA_UPD_LOG_FILE!" "!TASKLIST_EXE!" /FI "IMAGENAME eq !RONA_UPD_TARGET_IMAGE!" /FO CSV /NH 2>&1',
    'if defined USERNAME goto :kill_target_img_user',
    '>> "!RONA_UPD_LOG_FILE!" "!TASKKILL_EXE!" /F /IM "!RONA_UPD_TARGET_IMAGE!" 2>&1',
    'goto :after_kill_target_img',
    ':kill_target_img_user',
    '>> "!RONA_UPD_LOG_FILE!" "!TASKKILL_EXE!" /F /FI "USERNAME eq !USERNAME!" /IM "!RONA_UPD_TARGET_IMAGE!" 2>&1',
    ':after_kill_target_img',
    'if "!EXTRA_PID_ALIVE!"=="1" goto :kill_extra_pids',
    'goto :after_kill_extra_pids',
    ':kill_extra_pids',
    'for %%P in (!RONA_UPD_EXTRA_PIDS!) do >> "!RONA_UPD_LOG_FILE!" "!TASKKILL_EXE!" /F /T /PID %%P 2>&1',
    ':after_kill_extra_pids',
    'endlocal',
    '"%PING_EXE%" -n 3 127.0.0.1 >nul 2>&1',
    'call :check_processes_running',
    'setlocal EnableDelayedExpansion',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [WAIT] Post-timeout check stillRunning=!PROC_STILL_RUNNING! waitPid=!WAIT_PID_ALIVE! targetImage=!TARGET_IMAGE_ALIVE! extraPids=!EXTRA_PID_ALIVE!',
    'endlocal',
    'goto :wait_done',
    '',
    ':wait_all_exited',
    'setlocal EnableDelayedExpansion',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [WAIT] All target processes exited cleanly after !WAIT_ELAPSED!s. Settling 1s for OS file handle release...',
    'endlocal',
    '"%PING_EXE%" -n 2 127.0.0.1 >nul 2>&1',
    '',
    ':wait_done',
    'rem ---- STEP 3: Run NSIS silent installer (/S /currentuser /D=<installDir>) ----',
    'if not exist "%RONA_UPD_INSTALLER%" goto :installer_missing',
    '',
    'setlocal EnableDelayedExpansion',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [NSIS] Executing: "!RONA_UPD_INSTALLER!" /S /currentuser /D=!RONA_UPD_INSTALL_DIR!',
    'start "" /wait "!RONA_UPD_INSTALLER!" /S /currentuser /D=!RONA_UPD_INSTALL_DIR!',
    'set "RC=!ERRORLEVEL!"',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [NSIS] Installer finished with exitCode=!RC!',
    'for /f "delims=" %%C in ("!RC!") do (',
    '  endlocal',
    '  set "NSIS_EXIT=%%C"',
    ')',
    'goto :post_install_check',
    '',
    ':installer_missing',
    'set "NSIS_EXIT=-2"',
    'setlocal EnableDelayedExpansion',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [ERROR] Installer file missing: !RONA_UPD_INSTALLER!. Aborting install and recovering existing app.',
    'endlocal',
    '',
    ':post_install_check',
    '"%PING_EXE%" -n 2 127.0.0.1 >nul 2>&1',
    'call :resolve_relaunch_exe',
    'if not defined RELAUNCH_EXE goto :missing_target_exe',
    '',
    'call :fingerprint "%RELAUNCH_EXE%" POST_EXE_SIG',
    'call :fingerprint "%META_FILE%" POST_META_SIG',
    '',
    'set "FILE_CHANGED=0"',
    'if "%PRE_EXE_SIG%"=="MISSING" if not "%POST_EXE_SIG%"=="MISSING" set "FILE_CHANGED=1"',
    'if not "%PRE_EXE_SIG%"=="%POST_EXE_SIG%" if not "%POST_EXE_SIG%"=="MISSING" set "FILE_CHANGED=1"',
    'if not "%PRE_META_SIG%"=="%POST_META_SIG%" if not "%POST_META_SIG%"=="MISSING" set "FILE_CHANGED=1"',
    '',
    'setlocal EnableDelayedExpansion',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [POST-CHECK] relaunchExe=!RELAUNCH_EXE! nsisExit=!NSIS_EXIT! fileChanged=!FILE_CHANGED! postExeSig=!POST_EXE_SIG! postMetaSig=!POST_META_SIG!',
    'endlocal',
    '',
    'if not "%NSIS_EXIT%"=="0" goto :nsis_failed',
    'if "%FILE_CHANGED%"=="0" goto :nsis_unchanged',
    'set "UPDATE_SUCCEEDED=1"',
    'setlocal EnableDelayedExpansion',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [INFO] NSIS silent installation verified exitCode=0 fileChanged=1',
    'endlocal',
    'goto :relaunch_app',
    '',
    ':nsis_failed',
    'set "UPDATE_SUCCEEDED=0"',
    'setlocal EnableDelayedExpansion',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [ERROR] NSIS silent install failed with exitCode=!NSIS_EXIT!. Retaining installer and immediately recovering existing app.',
    'endlocal',
    'goto :relaunch_app',
    '',
    ':nsis_unchanged',
    'set "UPDATE_SUCCEEDED=0"',
    'setlocal EnableDelayedExpansion',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [WARN] NSIS exited 0 but neither target executable nor build metadata changed preExe=!PRE_EXE_SIG! postExe=!POST_EXE_SIG!. Treating install as unapplied and immediately recovering existing app.',
    'endlocal',
    'goto :relaunch_app',
    '',
    ':missing_target_exe',
    'set "UPDATE_SUCCEEDED=0"',
    'setlocal EnableDelayedExpansion',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [ERROR] Could not locate RONA Desktop executable after NSIS run nsisExit=!NSIS_EXIT! targetExe=!RONA_UPD_TARGET_EXE! installDir=!RONA_UPD_INSTALL_DIR!',
    'endlocal',
    'goto :cleanup',
    '',
    'rem ---- STEP 4: Relaunch app into user interactive desktop session (with explorer.exe fallback) ----',
    ':relaunch_app',
    'for %%E in ("%RELAUNCH_EXE%") do (',
    '  set "RELAUNCH_DIR=%%~dpE"',
    '  set "RELAUNCH_IMAGE=%%~nxE"',
    ')',
    'if "%RELAUNCH_DIR:~-1%"=="\\" if not "%RELAUNCH_DIR:~-2%"==":\\" set "RELAUNCH_DIR=%RELAUNCH_DIR:~0,-1%"',
    '',
    'setlocal EnableDelayedExpansion',
    'if "!UPDATE_SUCCEEDED!"=="1" goto :log_relaunch_new',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [RECOVERY] Relaunching existing app to recover server: "!RELAUNCH_EXE!" cwd=!RELAUNCH_DIR! args=!RONA_UPD_RELAUNCH_ARGS!',
    'goto :do_primary_relaunch',
    ':log_relaunch_new',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [RELAUNCH] Launching updated app: "!RELAUNCH_EXE!" cwd=!RELAUNCH_DIR! args=!RONA_UPD_RELAUNCH_ARGS!',
    ':do_primary_relaunch',
    'if defined RONA_UPD_RELAUNCH_ARGS goto :start_with_args',
    'start "" /D "!RELAUNCH_DIR!" "!RELAUNCH_EXE!"',
    'goto :after_primary_start',
    ':start_with_args',
    'start "" /D "!RELAUNCH_DIR!" "!RELAUNCH_EXE!" !RONA_UPD_RELAUNCH_ARGS!',
    ':after_primary_start',
    'set "START_RC=!ERRORLEVEL!"',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [RELAUNCH] Primary start /D dispatched exitCode=!START_RC!',
    'for /f "delims=" %%C in ("!START_RC!") do (',
    '  endlocal',
    '  set "START_RC=%%C"',
    ')',
    '',
    'if "%START_RC%"=="0" set "RELAUNCH_OK=1"',
    '"%PING_EXE%" -n 3 127.0.0.1 >nul 2>&1',
    'call :is_image_running "%RELAUNCH_IMAGE%" RELAUNCH_RUNNING',
    'if "%RELAUNCH_RUNNING%"=="1" goto :relaunch_verified',
    '',
    'setlocal EnableDelayedExpansion',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [WARN] Process "!RELAUNCH_IMAGE!" not detected after start /D startExit=!START_RC!. Invoking explorer.exe desktop-session fallback: "!RELAUNCH_EXE!"',
    '"!EXPLORER_EXE!" "!RELAUNCH_EXE!"',
    'set "EXP_RC=!ERRORLEVEL!"',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [RELAUNCH] explorer.exe fallback dispatched exitCode=!EXP_RC!',
    'endlocal',
    '"%PING_EXE%" -n 3 127.0.0.1 >nul 2>&1',
    'call :is_image_running "%RELAUNCH_IMAGE%" RELAUNCH_RUNNING',
    'if "%RELAUNCH_RUNNING%"=="1" set "RELAUNCH_OK=1"',
    'setlocal EnableDelayedExpansion',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [RELAUNCH] Post-fallback process check image=!RELAUNCH_IMAGE! running=!RELAUNCH_RUNNING!',
    'endlocal',
    'goto :cleanup',
    '',
    ':relaunch_verified',
    'set "RELAUNCH_OK=1"',
    'setlocal EnableDelayedExpansion',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [RELAUNCH] Verified running process in user session: !RELAUNCH_IMAGE!',
    'endlocal',
    '',
    ':cleanup',
    'if "%UPDATE_SUCCEEDED%"=="1" goto :cleanup_success',
    'setlocal EnableDelayedExpansion',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [DONE] Update failed or unapplied nsisExit=!NSIS_EXIT! fileChanged=!FILE_CHANGED! relaunchOk=!RELAUNCH_OK!. Installer retained for diagnostics: !RONA_UPD_INSTALLER!',
    'endlocal',
    'exit /b 1',
    '',
    ':cleanup_success',
    'setlocal EnableDelayedExpansion',
    'if not exist "!RONA_UPD_INSTALLER!" goto :after_del_installer',
    'del /f /q "!RONA_UPD_INSTALLER!" >> "!RONA_UPD_LOG_FILE!" 2>&1',
    'if exist "!RONA_UPD_INSTALLER!" goto :warn_del_installer',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [CLEANUP] Removed installer file: !RONA_UPD_INSTALLER!',
    'goto :after_del_installer',
    ':warn_del_installer',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [WARN] Could not remove installer file: !RONA_UPD_INSTALLER!',
    ':after_del_installer',
    '>> "!RONA_UPD_LOG_FILE!" echo [!DATE! !TIME!] [DONE] Update completed successfully relaunchOk=!RELAUNCH_OK!',
    'endlocal',
    'if "%RONA_UPD_KEEP_SCRIPT%"=="1" exit /b 0',
    '(goto) 2>nul & del /f /q "%~f0" >nul 2>&1 & exit /b 0',
    '',
    'rem ---- Helper Subroutines ----',
    ':check_processes_running',
    'set "WAIT_PID_ALIVE=0"',
    'set "TARGET_IMAGE_ALIVE=0"',
    'set "EXTRA_PID_ALIVE=0"',
    'set "PROC_STILL_RUNNING=0"',
    'if "%RONA_UPD_WAIT_PID%"=="" goto :chk_img_step',
    'if "%RONA_UPD_WAIT_PID%"=="0" goto :chk_img_step',
    'for /f "usebackq tokens=1,2 delims=," %%A in (`tasklist.exe /FI "PID eq %RONA_UPD_WAIT_PID%" /FO CSV /NH 2^>nul`) do (',
    '  if "%%~B"=="%RONA_UPD_WAIT_PID%" set "WAIT_PID_ALIVE=1"',
    ')',
    ':chk_img_step',
    'call :is_image_running "%RONA_UPD_TARGET_IMAGE%" TARGET_IMAGE_ALIVE',
    'if not defined RONA_UPD_EXTRA_PIDS goto :chk_merge_step',
    'for %%P in (%RONA_UPD_EXTRA_PIDS%) do call :check_single_pid %%P',
    ':chk_merge_step',
    'if "%WAIT_PID_ALIVE%"=="1" set "PROC_STILL_RUNNING=1"',
    'if "%TARGET_IMAGE_ALIVE%"=="1" set "PROC_STILL_RUNNING=1"',
    'if "%EXTRA_PID_ALIVE%"=="1" set "PROC_STILL_RUNNING=1"',
    'exit /b 0',
    '',
    ':check_single_pid',
    'for /f "usebackq tokens=1,2 delims=," %%A in (`tasklist.exe /FI "PID eq %~1" /FO CSV /NH 2^>nul`) do (',
    '  if "%%~B"=="%~1" set "EXTRA_PID_ALIVE=1"',
    ')',
    'exit /b 0',
    '',
    ':is_image_running',
    'setlocal DisableDelayedExpansion',
    'set "CHK_IMG=%~1"',
    'set "CHK_RES=0"',
    'if "%CHK_IMG%"=="" goto :is_img_done',
    'if defined USERNAME goto :is_img_with_user',
    'for /f "usebackq tokens=1,2 delims=," %%A in (`tasklist.exe /FI "IMAGENAME eq %CHK_IMG%" /FO CSV /NH 2^>nul`) do (',
    '  if /i "%%~A"=="%CHK_IMG%" set "CHK_RES=1"',
    ')',
    'goto :is_img_done',
    ':is_img_with_user',
    'for /f "usebackq tokens=1,2 delims=," %%A in (`tasklist.exe /FI "USERNAME eq %USERNAME%" /FI "IMAGENAME eq %CHK_IMG%" /FO CSV /NH 2^>nul`) do (',
    '  if /i "%%~A"=="%CHK_IMG%" set "CHK_RES=1"',
    ')',
    ':is_img_done',
    'endlocal & set "%~2=%CHK_RES%"',
    'exit /b 0',
    '',
    ':resolve_relaunch_exe',
    'setlocal EnableDelayedExpansion',
    'set "CAND_EXE="',
    'if defined RONA_UPD_TARGET_EXE if exist "!RONA_UPD_TARGET_EXE!" set "CAND_EXE=!RONA_UPD_TARGET_EXE!"',
    'if not defined CAND_EXE if defined RONA_UPD_INSTALL_DIR if exist "!RONA_UPD_INSTALL_DIR!\\RONA Desktop.exe" set "CAND_EXE=!RONA_UPD_INSTALL_DIR!\\RONA Desktop.exe"',
    'if not defined CAND_EXE if exist "!LOCALAPPDATA!\\Programs\\RONA Desktop\\RONA Desktop.exe" set "CAND_EXE=!LOCALAPPDATA!\\Programs\\RONA Desktop\\RONA Desktop.exe"',
    'if not defined CAND_EXE if exist "!LOCALAPPDATA!\\Programs\\rona-pc-server\\RONA Desktop.exe" set "CAND_EXE=!LOCALAPPDATA!\\Programs\\rona-pc-server\\RONA Desktop.exe"',
    'if not defined CAND_EXE (',
    '  endlocal',
    '  set "RELAUNCH_EXE="',
    '  exit /b 0',
    ')',
    'for /f "delims=" %%R in ("!CAND_EXE!") do (',
    '  endlocal',
    '  set "RELAUNCH_EXE=%%R"',
    ')',
    'exit /b 0',
    '',
    ':fingerprint',
    'setlocal DisableDelayedExpansion',
    'set "FP_PATH=%~1"',
    'setlocal EnableDelayedExpansion',
    'set "FP_SIG=MISSING"',
    'if "!FP_PATH!"=="" goto :fingerprint_done',
    'if not exist "!FP_PATH!" goto :fingerprint_done',
    'set "FP_HASH="',
    'for /f "usebackq skip=1 tokens=*" %%H in (`certutil.exe -hashfile "!FP_PATH!" SHA256 2^>nul`) do (',
    '  if not defined FP_HASH set "FP_HASH=%%H"',
    ')',
    'if not defined FP_HASH goto :fingerprint_meta',
    'set "FP_HASH=!FP_HASH: =!"',
    'if /i "!FP_HASH:~0,8!"=="CertUtil" goto :fingerprint_meta',
    'set "FP_SIG=sha256:!FP_HASH!"',
    'goto :fingerprint_done',
    ':fingerprint_meta',
    'for %%I in ("!FP_PATH!") do set "FP_SIG=meta:%%~tI_%%~zI"',
    ':fingerprint_done',
    'for /f "delims=" %%R in ("!FP_SIG!") do (',
    '  endlocal',
    '  endlocal',
    '  set "%~2=%%R"',
    ')',
    'exit /b 0',
    '',
  ].join('\r\n');
}

export function launchSilentNsisUpdateAndRelaunch(opts: SilentNsisLaunchOptions): {
  scriptPath: string;
  logFilePath: string;
} {
  const effectiveOpts: SilentNsisLaunchOptions = {
    ...opts,
    waitPid: opts.waitPid ?? process.pid,
  };
  const params = resolveSilentNsisParams(effectiveOpts);
  const dir = opts.tempDir || os.tmpdir();
  mkdirSync(dir, { recursive: true });
  mkdirSync(path.dirname(params.logFilePath), { recursive: true });

  const scriptPath = path.join(dir, `rona-desktop-silent-update-${Date.now()}.cmd`);
  const scriptContent = buildSilentNsisUpdateScript(effectiveOpts);
  // UTF-8 without BOM: cmd.exe treats UTF-8 BOM bytes as an invalid command on line 1.
  writeFileSync(scriptPath, scriptContent, 'utf8');

  try {
    appendFileSync(
      params.logFilePath,
      `[${new Date().toISOString()}] [LAUNCHER] Spawning detached .cmd wrapper: script=${scriptPath}, installer=${params.installerPath}, installDir=${params.installDir}, targetExe=${params.targetExePath}, waitPid=${params.waitPid}, extraPids=[${params.extraWaitPidsStr}]\r\n`,
      'utf8'
    );
  } catch {
    // 로그 초기 기록 실패 시에도 래퍼 자체 로그 기록 시도 유지
  }

  const comspec =
    process.platform === 'win32'
      ? path.join(process.env.SystemRoot || 'C:\\Windows', 'System32', 'cmd.exe')
      : 'cmd.exe';
  const executable = existsSync(comspec) ? comspec : process.env.ComSpec || 'cmd.exe';

  const child = spawn(executable, ['/d', '/c', `""${scriptPath}""`], {
    detached: true,
    stdio: 'ignore',
    windowsHide: true,
    windowsVerbatimArguments: true,
    env: {
      ...process.env,
      RONA_UPD_INSTALLER: params.installerPath,
      RONA_UPD_INSTALL_DIR: params.installDir,
      RONA_UPD_TARGET_EXE: params.targetExePath,
      RONA_UPD_TARGET_IMAGE: params.targetImageName,
      RONA_UPD_RELAUNCH_ARGS: params.relaunchArgsStr,
      RONA_UPD_WAIT_PID: String(params.waitPid),
      RONA_UPD_EXTRA_PIDS: params.extraWaitPidsStr,
      RONA_UPD_MAX_WAIT_SEC: String(params.maxWaitSeconds),
      RONA_UPD_LOG_FILE: params.logFilePath,
    },
  });
  child.unref();
  return { scriptPath, logFilePath: params.logFilePath };
}
