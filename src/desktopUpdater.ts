import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { createReadStream, createWriteStream, existsSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';

export const DESKTOP_RELEASE_API_URL =
  'https://api.github.com/repos/Yun9409/rona-pc-server/releases/tags/desktop-latest';
export const DESKTOP_RELEASE_FALLBACK_URL =
  'https://github.com/Yun9409/rona-pc-server/releases/tag/desktop-latest';
export const DESKTOP_UPDATE_SKEW_MS = 2 * 60 * 1000;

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

export function evaluateDesktopUpdate(input: {
  currentVersion: string;
  currentBuiltAt: string;
  latestVersion: string;
  latestPublishedAt: string;
  skewMs?: number;
}): { hasUpdate: boolean; reason: 'version' | 'timestamp' | 'up_to_date' } {
  const curVer = normalizeDesktopVersion(input.currentVersion);
  const latVer = normalizeDesktopVersion(input.latestVersion);
  if (latVer && curVer && latVer !== curVer) {
    return { hasUpdate: true, reason: 'version' };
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

export async function checkDesktopReleaseUpdate(opts: {
  currentVersion: string;
  currentBuiltAt: string;
  releaseApiUrl?: string;
  fetchImpl?: typeof fetch;
}): Promise<DesktopUpdateCheckResult> {
  const fetchFn = opts.fetchImpl ?? fetch;
  const apiUrl = opts.releaseApiUrl || DESKTOP_RELEASE_API_URL;
  const currentVersion = normalizeDesktopVersion(opts.currentVersion);
  const currentBuiltAt = opts.currentBuiltAt || '';

  const res = await fetchFn(appendCacheBustParam(apiUrl), {
    headers: {
      Accept: 'application/vnd.github+json',
      'Cache-Control': 'no-cache',
      Pragma: 'no-cache',
      'User-Agent': `RONA-Desktop/${currentVersion || '1.0'}`,
    },
    redirect: 'follow',
  });
  if (!res.ok) {
    throw new Error(`릴리스 조회 실패 (${res.status} ${res.statusText})`);
  }
  const release = (await res.json()) as DesktopReleasePayload;
  const selected = selectDesktopReleaseAssets(release);
  if (!selected.exeAsset) {
    throw new Error('최신 릴리스에서 RONA-Desktop-Setup-*.exe 설치 파일을 찾지 못했습니다.');
  }

  let expectedSha256 = parseGitHubAssetSha256Digest(selected.exeAsset.digest);
  if (!expectedSha256 && selected.shaSumsAsset?.browser_download_url) {
    const shaRes = await fetchFn(appendCacheBustParam(selected.shaSumsAsset.browser_download_url), {
      headers: {
        'Cache-Control': 'no-cache',
        Pragma: 'no-cache',
        'User-Agent': `RONA-Desktop/${currentVersion || '1.0'}`,
      },
      redirect: 'follow',
    });
    if (shaRes.ok) {
      const shaText = await shaRes.text();
      const map = parseDesktopSha256Sums(shaText);
      expectedSha256 = map.get(selected.exeAsset.name) || '';
    }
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
    const reader = res.body.getReader();

    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (value && value.byteLength > 0) {
          receivedBytes += value.byteLength;
          if (!writer.write(Buffer.from(value))) {
            await new Promise<void>((resolve) => writer.once('drain', resolve));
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

function psSingleQuote(value: string): string {
  return `'${String(value || '').replace(/'/g, "''")}'`;
}

export interface SilentNsisLaunchOptions {
  installerPath: string;
  relaunchExePath?: string;
  relaunchArgs?: string[];
  waitPid?: number;
  tempDir?: string;
}

/**
 * Windows NSIS 무인 사일런트 업데이트(/S) 실행 후 설치 완료 직후 RONA Desktop.exe를 자동 재실행하는
 * PowerShell 래퍼 스크립트를 생성합니다.
 */
export function buildSilentNsisUpdateScript(opts: SilentNsisLaunchOptions): string {
  const installerQuoted = psSingleQuote(path.resolve(opts.installerPath));
  const relaunchQuoted = opts.relaunchExePath ? psSingleQuote(path.resolve(opts.relaunchExePath)) : "''";
  const argItems = (opts.relaunchArgs || []).filter((a) => typeof a === 'string' && a.length > 0).map(psSingleQuote);
  const argsExpr = argItems.length > 0 ? `@(${argItems.join(', ')})` : '@()';
  const waitPid =
    typeof opts.waitPid === 'number' && Number.isFinite(opts.waitPid) && opts.waitPid > 0
      ? Math.trunc(opts.waitPid)
      : 0;

  return [
    "$ErrorActionPreference = 'SilentlyContinue'",
    `$installer = ${installerQuoted}`,
    `$preferredExe = ${relaunchQuoted}`,
    `$relaunchArgs = ${argsExpr}`,
    `$waitPid = ${waitPid}`,
    'if ($waitPid -gt 0) {',
    '  try { Wait-Process -Id $waitPid -Timeout 25 -ErrorAction SilentlyContinue } catch {}',
    '}',
    'Start-Sleep -Milliseconds 900',
    'if (Test-Path -LiteralPath $installer) {',
    "  $proc = Start-Process -FilePath $installer -ArgumentList '/S' -Wait -PassThru",
    '  Start-Sleep -Milliseconds 1200',
    '}',
    '$candidates = @(',
    '  $preferredExe,',
    "  (Join-Path $env:LOCALAPPDATA 'Programs\\RONA Desktop\\RONA Desktop.exe'),",
    "  (Join-Path $env:LOCALAPPDATA 'Programs\\rona-pc-server\\RONA Desktop.exe')",
    ') | Where-Object { $_ -and (Test-Path -LiteralPath $_) }',
    '$targetExe = $candidates | Select-Object -First 1',
    'if ($targetExe) {',
    '  $workDir = Split-Path -Parent $targetExe',
    '  if ($relaunchArgs.Count -gt 0) {',
    '    Start-Process -FilePath $targetExe -ArgumentList $relaunchArgs -WorkingDirectory $workDir',
    '  } else {',
    '    Start-Process -FilePath $targetExe -WorkingDirectory $workDir',
    '  }',
    '}',
    'if (Test-Path -LiteralPath $installer) {',
    '  Remove-Item -LiteralPath $installer -Force -ErrorAction SilentlyContinue',
    '}',
    'if ($MyInvocation.MyCommand.Path) {',
    '  Remove-Item -LiteralPath $MyInvocation.MyCommand.Path -Force -ErrorAction SilentlyContinue',
    '}',
    '',
  ].join('\r\n');
}

export function launchSilentNsisUpdateAndRelaunch(opts: SilentNsisLaunchOptions): {
  scriptPath: string;
} {
  const dir = opts.tempDir || os.tmpdir();
  mkdirSync(dir, { recursive: true });
  const scriptPath = path.join(dir, `rona-desktop-silent-update-${Date.now()}.ps1`);
  const scriptContent = buildSilentNsisUpdateScript({
    ...opts,
    waitPid: opts.waitPid ?? process.pid,
  });
  writeFileSync(scriptPath, `\uFEFF${scriptContent}`, 'utf8');

  const psExe =
    process.platform === 'win32'
      ? path.join(process.env.SystemRoot || 'C:\\Windows', 'System32', 'WindowsPowerShell', 'v1.0', 'powershell.exe')
      : 'powershell.exe';
  const executable = existsSync(psExe) ? psExe : 'powershell.exe';

  const child = spawn(
    executable,
    ['-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-WindowStyle', 'Hidden', '-File', scriptPath],
    {
      detached: true,
      stdio: 'ignore',
      windowsHide: true,
    }
  );
  child.unref();
  return { scriptPath };
}
