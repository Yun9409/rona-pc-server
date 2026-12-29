import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { createWriteStream, existsSync, mkdirSync, readFileSync, renameSync, rmSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { appRoot } from './config';
import { describeHttpStatusKo } from './httpStatusMessage';
import {
  checkDesktopReleaseUpdate,
  downloadAndVerifyDesktopInstaller,
  launchSilentNsisUpdateAndRelaunch,
} from './desktopUpdater';

export type UpdateStage =
  | 'idle'
  | 'checking'
  | 'up_to_date'
  | 'available'
  | 'downloading'
  | 'verifying'
  | 'ready'
  | 'applying'
  | 'error';

export const UPDATE_PRESERVED_PATHS = [
  'config.json',
  'presets.json',
  'runtime\\cuda',
  'outputs',
  'logs',
] as const;

export interface UpdateState {
  status: UpdateStage;
  platformSupported: boolean;
  currentVersion: string;
  latestVersion: string | null;
  tagName: string | null;
  updateAvailable: boolean;
  releaseUrl: string | null;
  publishedAt: string | null;
  releaseNotes: string;
  assetName: string | null;
  assetSize: number;
  downloadUrl: string | null;
  expectedSha256: string | null;
  actualSha256: string | null;
  downloadedReady: boolean;
  progressPercent: number;
  downloadedBytes: number;
  totalBytes: number;
  message: string;
  error: string | null;
  checkedAt: string | null;
  preservedPaths: string[];
}

interface GithubAsset {
  name?: string;
  size?: number;
  browser_download_url?: string;
  digest?: string | null;
}

interface GithubRelease {
  tag_name?: string;
  name?: string;
  body?: string;
  html_url?: string;
  published_at?: string;
  draft?: boolean;
  prerelease?: boolean;
  assets?: GithubAsset[];
}

export interface UpdaterOptions {
  currentVersion: string;
  repo?: string;
  apiBaseUrl?: string;
  allowLoopback?: boolean;
  tempDir?: string;
  appDir?: string;
  platform?: NodeJS.Platform;
  logger?: (msg: string) => void;
  launchInstaller?: (filePath: string, args: string[]) => void;
  desktopMode?: boolean;
  desktopBuiltAt?: string;
  desktopExePath?: string;
  desktopLaunchArgs?: () => string[];
}

const DEFAULT_REPO = 'Yun9409/rona-pc-server';
const TRUSTED_HOSTS = new Set([
  'github.com',
  'api.github.com',
  'objects.githubusercontent.com',
  'release-assets.githubusercontent.com',
  'codeload.github.com',
]);

/** 시맨틱 버전 문자열(예: v1.0.4 vs 1.0.3)을 비교합니다. a > b 이면 양수, 같으면 0, 작으면 음수. */
export function compareVersions(a: string, b: string): number {
  const parse = (raw: string) => {
    const clean = String(raw || '').trim().replace(/^v/i, '');
    const [main, pre = ''] = clean.split('-', 2);
    const nums = main.split('.').map((p) => {
      const n = Number.parseInt(p, 10);
      return Number.isFinite(n) ? n : 0;
    });
    while (nums.length < 3) nums.push(0);
    return { nums, pre };
  };
  const pa = parse(a);
  const pb = parse(b);
  const len = Math.max(pa.nums.length, pb.nums.length);
  for (let i = 0; i < len; i += 1) {
    const da = pa.nums[i] ?? 0;
    const db = pb.nums[i] ?? 0;
    if (da !== db) return da - db;
  }
  if (pa.pre === pb.pre) return 0;
  if (!pa.pre && pb.pre) return 1;
  if (pa.pre && !pb.pre) return -1;
  return pa.pre.localeCompare(pb.pre);
}

/** .sha256 또는 SHA256SUMS 텍스트에서 대상 파일의 64자리 SHA256 해시를 추출합니다. */
export function parseSha256Text(text: string, targetFileName?: string): string | null {
  const lines = String(text || '')
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  const targetLow = (targetFileName || '').trim().toLowerCase();
  let firstHash: string | null = null;
  for (const line of lines) {
    const m = line.match(/^([a-fA-F0-9]{64})(?:\s+\*?(.+))?$/);
    if (!m) continue;
    const hash = m[1].toLowerCase();
    const file = (m[2] || '').trim().replace(/^\.\//, '').toLowerCase();
    if (!firstHash) firstHash = hash;
    if (targetLow && file && (file === targetLow || file.endsWith(`/${targetLow}`) || file.endsWith(`\\${targetLow}`))) {
      return hash;
    }
  }
  return lines.length === 1 ? firstHash : targetLow ? null : firstHash;
}

export function isTrustedUpdateUrl(rawUrl: string, allowLoopback = false): boolean {
  try {
    const u = new URL(rawUrl);
    const host = u.hostname.toLowerCase();
    if (allowLoopback && (host === '127.0.0.1' || host === 'localhost' || host === '::1')) {
      return u.protocol === 'http:' || u.protocol === 'https:';
    }
    if (u.protocol !== 'https:') return false;
    return TRUSTED_HOSTS.has(host) || host.endsWith('.githubusercontent.com');
  } catch {
    return false;
  }
}

function normalizeDigestSha256(digest?: string | null): string | null {
  if (!digest) return null;
  const m = String(digest).trim().match(/^(?:sha256:)?([a-fA-F0-9]{64})$/i);
  return m ? m[1].toLowerCase() : null;
}

function summarizeReleaseNotes(raw?: string): string {
  const text = String(raw || '').trim();
  if (!text) return '';
  return text.length > 3000 ? `${text.slice(0, 3000).trimEnd()}\n...` : text;
}

function pickInstallerAndChecksum(assets: GithubAsset[]): {
  installer: GithubAsset | null;
  digestSha256: string | null;
  checksumAsset: GithubAsset | null;
} {
  const list = Array.isArray(assets) ? assets : [];
  const installer =
    list.find((a) => typeof a.name === 'string' && /^RONA-PC-Server-Setup-.*\.exe$/i.test(a.name)) ||
    list.find((a) => typeof a.name === 'string' && /setup.*\.exe$/i.test(a.name)) ||
    null;
  if (!installer || !installer.name) {
    return { installer: null, digestSha256: null, checksumAsset: null };
  }
  const digestSha256 = normalizeDigestSha256(installer.digest);
  const exactShaName = `${installer.name}.sha256`.toLowerCase();
  const checksumAsset =
    list.find((a) => typeof a.name === 'string' && a.name.toLowerCase() === exactShaName) ||
    list.find((a) => typeof a.name === 'string' && /^sha256sums(\.txt)?$/i.test(a.name)) ||
    null;
  return { installer, digestSha256, checksumAsset };
}

function sanitizeFileName(name: string): string {
  const base = path.basename(name).replace(/[^A-Za-z0-9._-]/g, '_');
  return base || 'RONA-PC-Server-Setup.exe';
}

export class ServerUpdater {
  private readonly repo: string;
  private readonly apiBaseUrl: string;
  private readonly allowLoopback: boolean;
  private readonly tempDir: string;
  private readonly appDir: string;
  private readonly platform: NodeJS.Platform;
  private readonly logger: (msg: string) => void;
  private readonly launchInstaller?: (filePath: string, args: string[]) => void;
  private readonly desktopMode: boolean;
  private readonly desktopBuiltAt: string;
  private readonly desktopExePath: string;
  private readonly desktopLaunchArgs?: () => string[];

  private downloadedFilePath: string | null = null;
  private state: UpdateState;

  constructor(opts: UpdaterOptions) {
    this.repo = (opts.repo || process.env.RONA_UPDATE_REPO || DEFAULT_REPO).trim();
    this.apiBaseUrl = (opts.apiBaseUrl || process.env.RONA_UPDATE_API_BASE || 'https://api.github.com').replace(/\/+$/, '');
    this.allowLoopback = opts.allowLoopback ?? Boolean(process.env.RONA_UPDATE_API_BASE);
    this.tempDir = opts.tempDir || path.join(os.tmpdir(), 'rona-pc-server-update');
    this.appDir = opts.appDir || appRoot();
    this.platform = opts.platform || process.platform;
    this.logger = opts.logger ?? (() => undefined);
    this.launchInstaller = opts.launchInstaller;
    this.desktopMode = Boolean(opts.desktopMode);
    this.desktopBuiltAt = opts.desktopBuiltAt || '';
    this.desktopExePath = opts.desktopExePath || '';
    this.desktopLaunchArgs = opts.desktopLaunchArgs;

    this.state = {
      status: 'idle',
      platformSupported: this.platform === 'win32',
      currentVersion: opts.currentVersion,
      latestVersion: null,
      tagName: null,
      updateAvailable: false,
      releaseUrl: null,
      publishedAt: null,
      releaseNotes: '',
      assetName: null,
      assetSize: 0,
      downloadUrl: null,
      expectedSha256: null,
      actualSha256: null,
      downloadedReady: false,
      progressPercent: 0,
      downloadedBytes: 0,
      totalBytes: 0,
      message: '업데이트 확인 버튼을 눌러 최신 버전을 조회할 수 있습니다.',
      error: null,
      checkedAt: null,
      preservedPaths: [...UPDATE_PRESERVED_PATHS],
    };
  }

  getStatus(): UpdateState {
    const ready = Boolean(this.downloadedFilePath && existsSync(this.downloadedFilePath));
    return {
      ...this.state,
      downloadedReady: ready && (this.state.status === 'ready' || this.state.status === 'applying'),
      preservedPaths: [...UPDATE_PRESERVED_PATHS],
    };
  }

  /** 다운로드·검증 완료 후 활성 작업으로 자동 적용을 보류할 때 상태를 안전하게 유지합니다. */
  markDeferredForBusy(reason: string): UpdateState {
    if (this.state.status === 'ready') {
      this.state = {
        ...this.state,
        message: reason || '설치 파일 검증이 완료되었습니다. 진행 중인 작업이 끝나면 바로 적용할 수 있습니다.',
        error: null,
      };
    }
    return this.getStatus();
  }

  private headers(): Record<string, string> {
    return {
      Accept: 'application/vnd.github+json',
      'User-Agent': `rona-pc-server/${this.state.currentVersion}`,
    };
  }

  private async fetchWithRedirect(urlStr: string, timeoutMs: number, maxRedirects = 5): Promise<Response> {
    let current = urlStr;
    for (let i = 0; i <= maxRedirects; i += 1) {
      if (!isTrustedUpdateUrl(current, this.allowLoopback)) {
        throw new Error('신뢰할 수 없는 업데이트 다운로드 주소가 감지되어 요청을 중단했습니다.');
      }
      const res = await fetch(current, {
        headers: this.headers(),
        redirect: 'manual',
        signal: AbortSignal.timeout(timeoutMs),
      });
      if (res.status >= 300 && res.status < 400) {
        const loc = res.headers.get('location');
        if (!loc) throw new Error('업데이트 다운로드 리다이렉트 주소가 비어 있습니다.');
        current = new URL(loc, current).toString();
        continue;
      }
      return res;
    }
    throw new Error('업데이트 다운로드 리다이렉트가 너무 많아 중단했습니다.');
  }

  async check(): Promise<UpdateState> {
    if (this.state.status === 'downloading' || this.state.status === 'verifying' || this.state.status === 'applying') {
      return this.getStatus();
    }
    this.state = {
      ...this.state,
      status: 'checking',
      error: null,
      message: '최신 릴리스 정보를 확인하는 중입니다...',
    };
    if (this.desktopMode) {
      try {
        const checked = await checkDesktopReleaseUpdate({
          currentVersion: this.state.currentVersion,
          currentBuiltAt: this.desktopBuiltAt,
        });
        const checkedAt = new Date().toISOString();
        if (!checked.hasUpdate) {
          this.downloadedFilePath = null;
          this.state = {
            ...this.state,
            status: 'up_to_date',
            latestVersion: checked.latestVersion,
            tagName: 'desktop-latest',
            updateAvailable: false,
            releaseUrl: checked.releaseUrl,
            publishedAt: checked.latestPublishedAt || null,
            releaseNotes: '',
            assetName: checked.assetName || null,
            assetSize: checked.assetSize || 0,
            downloadUrl: checked.downloadUrl || null,
            expectedSha256: checked.expectedSha256 || null,
            actualSha256: null,
            downloadedReady: false,
            progressPercent: 0,
            downloadedBytes: 0,
            totalBytes: 0,
            message: `현재 최신 버전 v${this.state.currentVersion}을 사용 중입니다.`,
            error: null,
            checkedAt,
          };
          return this.getStatus();
        }
        this.state = {
          ...this.state,
          status: 'available',
          latestVersion: checked.latestVersion,
          tagName: 'desktop-latest',
          updateAvailable: true,
          releaseUrl: checked.releaseUrl,
          publishedAt: checked.latestPublishedAt || null,
          releaseNotes: '',
          assetName: checked.assetName || null,
          assetSize: checked.assetSize || 0,
          downloadUrl: checked.downloadUrl || null,
          expectedSha256: checked.expectedSha256 || null,
          actualSha256: null,
          downloadedReady: false,
          progressPercent: 0,
          downloadedBytes: 0,
          totalBytes: checked.assetSize || 0,
          message: `새 버전 v${checked.latestVersion}을 무인 사일런트 설치할 수 있습니다.`,
          error: null,
          checkedAt,
        };
        return this.getStatus();
      } catch (err) {
        const detail = err instanceof Error ? err.message : String(err);
        const msg = `업데이트 확인 중 오류가 발생했습니다: ${detail}`;
        this.logger(`데스크톱 업데이트 확인 실패: ${detail}`);
        this.state = {
          ...this.state,
          status: 'error',
          error: msg,
          message: msg,
          checkedAt: new Date().toISOString(),
        };
        return this.getStatus();
      }
    }
    const url = `${this.apiBaseUrl}/repos/${this.repo}/releases/latest`;
    try {
      const res = await this.fetchWithRedirect(url, 15000);
      if (res.status === 403 || res.status === 429) {
        // GitHub API 403/429 제한 시 웹 리다이렉트(releases/latest -> /releases/tag/vX.Y.Z) 파싱으로 우회 (로컬 목 서버 테스트 제외)
        if (!this.allowLoopback && this.apiBaseUrl === 'https://api.github.com') {
        try {
          const webRes = await fetch(`https://github.com/${this.repo}/releases/latest`, {
            headers: {
              Accept: 'text/html',
              'User-Agent': `rona-pc-server/${this.state.currentVersion}`,
            },
            redirect: 'follow',
            signal: AbortSignal.timeout(15000),
          });
          const tagMatch = (webRes.url || '').match(/\/releases\/tag\/([^/?#]+)/i);
          const tagName = tagMatch?.[1] ? decodeURIComponent(tagMatch[1]) : '';
          if (tagName) {
            const latestVersion = tagName.replace(/^v/i, '');
            const updateAvailable = compareVersions(latestVersion, this.state.currentVersion) > 0;
            const assetName = `RONA-PC-Server-Setup-${latestVersion}.exe`;
            const downloadUrl = `https://github.com/${this.repo}/releases/download/${encodeURIComponent(tagName)}/${assetName}`;
            let expectedSha256: string | null = null;
            try {
              const shaRes = await this.fetchWithRedirect(`${downloadUrl}.sha256`, 15000);
              if (shaRes.ok) {
                expectedSha256 = parseSha256Text(await shaRes.text(), assetName);
              }
            } catch {
              /* 체크섬 조회 실패 시 null 유지 */
            }
            const checkedAt = new Date().toISOString();
            this.state = {
              ...this.state,
              status: updateAvailable ? 'available' : 'up_to_date',
              latestVersion,
              tagName,
              updateAvailable,
              releaseUrl: `https://github.com/${this.repo}/releases/tag/${encodeURIComponent(tagName)}`,
              publishedAt: null,
              releaseNotes: '',
              assetName,
              assetSize: 0,
              downloadUrl,
              expectedSha256,
              actualSha256: null,
              downloadedReady: false,
              progressPercent: 0,
              downloadedBytes: 0,
              totalBytes: 0,
              message: updateAvailable
                ? `새 버전 v${latestVersion}을 설치할 수 있습니다.`
                : `현재 최신 버전 v${this.state.currentVersion}을 사용 중입니다.`,
              error: null,
              checkedAt,
            };
            return this.getStatus();
          }
        } catch {
          /* 웹 리다이렉트 폴백 실패 시 아래 기존 에러 반환 */
        }
        }
        const remaining = res.headers.get('x-ratelimit-remaining');
        const msg =
          remaining === '0' || res.status === 429
            ? 'GitHub 업데이트 조회 횟수 제한에 도달했습니다. 잠시 후 다시 시도해 주세요.'
            : 'GitHub 릴리스 정보를 조회할 권한이 없거나 일시적으로 차단되었습니다.';
        this.state = { ...this.state, status: 'error', error: msg, message: msg, checkedAt: new Date().toISOString() };
        return this.getStatus();
      }
      if (res.status === 404) {
        const msg = '공개된 최신 릴리스를 찾지 못했습니다.';
        this.state = { ...this.state, status: 'error', error: msg, message: msg, checkedAt: new Date().toISOString() };
        return this.getStatus();
      }
      if (!res.ok) {
        this.logger(`최신 릴리스 조회 실패: status=${res.status}`);
        const msg = `최신 릴리스 조회에 실패했습니다: ${describeHttpStatusKo(res.status)}.`;
        this.state = { ...this.state, status: 'error', error: msg, message: msg, checkedAt: new Date().toISOString() };
        return this.getStatus();
      }
      const rel = (await res.json()) as GithubRelease;
      const tagName = String(rel.tag_name || '').trim();
      if (!tagName) {
        const msg = '릴리스 버전 정보를 읽지 못했습니다.';
        this.state = { ...this.state, status: 'error', error: msg, message: msg, checkedAt: new Date().toISOString() };
        return this.getStatus();
      }
      const latestVersion = tagName.replace(/^v/i, '');
      const updateAvailable = compareVersions(latestVersion, this.state.currentVersion) > 0;
      const { installer, digestSha256, checksumAsset } = pickInstallerAndChecksum(rel.assets || []);

      let expectedSha256 = digestSha256;
      if (!expectedSha256 && checksumAsset?.browser_download_url && installer?.name) {
        try {
          const shaRes = await this.fetchWithRedirect(checksumAsset.browser_download_url, 15000);
          if (shaRes.ok) {
            const shaText = await shaRes.text();
            expectedSha256 = parseSha256Text(shaText, installer.name);
          }
        } catch {
          /* 체크섬 파일 조회 실패 시 null 유지 -> 다운로드 단계에서 안전 차단 */
        }
      }

      const checkedAt = new Date().toISOString();
      if (!updateAvailable) {
        this.downloadedFilePath = null;
        this.state = {
          ...this.state,
          status: 'up_to_date',
          latestVersion,
          tagName,
          updateAvailable: false,
          releaseUrl: rel.html_url || null,
          publishedAt: rel.published_at || null,
          releaseNotes: summarizeReleaseNotes(rel.body),
          assetName: installer?.name || null,
          assetSize: Number(installer?.size || 0),
          downloadUrl: installer?.browser_download_url || null,
          expectedSha256,
          actualSha256: null,
          downloadedReady: false,
          progressPercent: 0,
          downloadedBytes: 0,
          totalBytes: 0,
          message: `현재 최신 버전 v${this.state.currentVersion}을 사용 중입니다.`,
          error: null,
          checkedAt,
        };
        return this.getStatus();
      }

      const hasInstaller = Boolean(installer?.browser_download_url);
      this.state = {
        ...this.state,
        status: 'available',
        latestVersion,
        tagName,
        updateAvailable: true,
        releaseUrl: rel.html_url || null,
        publishedAt: rel.published_at || null,
        releaseNotes: summarizeReleaseNotes(rel.body),
        assetName: installer?.name || null,
        assetSize: Number(installer?.size || 0),
        downloadUrl: installer?.browser_download_url || null,
        expectedSha256,
        actualSha256: null,
        downloadedReady: false,
        progressPercent: 0,
        downloadedBytes: 0,
        totalBytes: Number(installer?.size || 0),
        message: hasInstaller
          ? `새 버전 v${latestVersion}을 설치할 수 있습니다.`
          : `새 버전 v${latestVersion}이 있지만 Windows 설치 파일이 아직 첨부되지 않았습니다.`,
        error: null,
        checkedAt,
      };
      return this.getStatus();
    } catch (err) {
      const detail = err instanceof Error ? err.message : String(err);
      const msg = `업데이트 확인 중 네트워크 오류가 발생했습니다: ${detail}`;
      this.logger(`업데이트 확인 실패: ${detail}`);
      this.state = {
        ...this.state,
        status: 'error',
        error: msg,
        message: msg,
        checkedAt: new Date().toISOString(),
      };
      return this.getStatus();
    }
  }

  startDownload(opts: { autoApply?: boolean; onReady?: () => void } = {}): UpdateState {
    if (this.state.status === 'downloading' || this.state.status === 'verifying' || this.state.status === 'applying') {
      return this.getStatus();
    }
    this.state = {
      ...this.state,
      status: 'downloading',
      error: null,
      progressPercent: 0,
      downloadedBytes: 0,
      message: '업데이트 설치 파일을 준비하는 중입니다...',
    };
    void this.runDownload(opts);
    return this.getStatus();
  }

  private async runDownload(opts: { autoApply?: boolean; onReady?: () => void }): Promise<void> {
    let partFile = '';
    try {
      if (this.desktopMode) {
        const checked = await checkDesktopReleaseUpdate({
          currentVersion: this.state.currentVersion,
          currentBuiltAt: this.desktopBuiltAt,
        });
        if (!checked.downloadUrl || !checked.assetName || !checked.expectedSha256) {
          throw new Error('최신 Desktop 설치 파일 또는 SHA-256 정보를 확인하지 못했습니다.');
        }
        const verified = await downloadAndVerifyDesktopInstaller({
          downloadUrl: checked.downloadUrl,
          assetName: checked.assetName,
          expectedSha256: checked.expectedSha256,
          destDir: this.tempDir,
          onProgress: (p) => {
            this.state = {
              ...this.state,
              status: p.stage === 'verifying' ? 'verifying' : 'downloading',
              downloadedBytes: p.receivedBytes,
              totalBytes: p.totalBytes || checked.assetSize || 0,
              progressPercent: p.percent,
              message: p.message,
            };
          },
        });
        this.downloadedFilePath = verified.filePath;
        this.state = {
          ...this.state,
          status: 'ready',
          latestVersion: checked.latestVersion,
          assetName: checked.assetName,
          assetSize: checked.assetSize || verified.sizeBytes,
          downloadUrl: checked.downloadUrl,
          expectedSha256: checked.expectedSha256,
          actualSha256: verified.actualSha256,
          downloadedReady: true,
          progressPercent: 100,
          downloadedBytes: verified.sizeBytes,
          totalBytes: verified.sizeBytes,
          message: `v${checked.latestVersion} 설치 파일 검증이 완료되었습니다.`,
          error: null,
        };
        this.logger(`데스크톱 업데이트 파일 검증 완료: ${checked.assetName} (SHA256 일치)`);
        if (opts.autoApply && opts.onReady) {
          opts.onReady();
        }
        return;
      }

      if (!this.state.downloadUrl || !this.state.updateAvailable) {
        this.state = { ...this.state, status: 'idle' };
        const checked = await this.check();
        if (checked.status === 'error') return;
        if (!checked.updateAvailable) return;
      }
      if (!this.state.platformSupported && !this.launchInstaller) {
        throw new Error('인앱 자동 업데이트 설치는 Windows 환경에서만 지원합니다.');
      }
      const downloadUrl = this.state.downloadUrl;
      const assetName = this.state.assetName;
      const expectedSha256 = this.state.expectedSha256;
      if (!downloadUrl || !assetName) {
        throw new Error('이번 릴리스에서 Windows 설치 파일을 찾을 수 없습니다.');
      }
      if (!expectedSha256) {
        throw new Error('업데이트 파일의 SHA256 체크섬 정보를 확인할 수 없어 안전을 위해 중단했습니다.');
      }

      this.state = {
        ...this.state,
        status: 'downloading',
        error: null,
        progressPercent: 0,
        downloadedBytes: 0,
        totalBytes: this.state.assetSize || 0,
        message: `${assetName} 내려받는 중...`,
      };

      mkdirSync(this.tempDir, { recursive: true });
      const safeName = sanitizeFileName(assetName);
      const finalFile = path.join(this.tempDir, safeName);
      partFile = `${finalFile}.part`;
      rmSync(partFile, { force: true });

      const res = await this.fetchWithRedirect(downloadUrl, 10 * 60 * 1000);
      if (!res.ok || !res.body) {
        this.logger(`설치 파일 다운로드 실패: status=${res.status}`);
        throw new Error(`설치 파일을 내려받지 못했습니다: ${describeHttpStatusKo(res.status)}.`);
      }
      const headerTotal = Number(res.headers.get('content-length') || 0);
      const totalBytes = headerTotal > 0 ? headerTotal : this.state.assetSize || 0;
      const hasher = createHash('sha256');
      const ws = createWriteStream(partFile);
      let wsErr: Error | null = null;
      ws.on('error', (err) => {
        wsErr = err;
      });
      let downloaded = 0;

      try {
        const reader = res.body.getReader();
        for (;;) {
          if (wsErr) throw wsErr;
          const { done, value } = await reader.read();
          if (done) break;
          const chunk = Buffer.from(value);
          hasher.update(chunk);
          downloaded += chunk.length;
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
          const pct = totalBytes > 0 ? Math.min(99, Math.round((downloaded / totalBytes) * 100)) : 0;
          this.state = {
            ...this.state,
            status: 'downloading',
            downloadedBytes: downloaded,
            totalBytes,
            progressPercent: pct,
            message: totalBytes > 0 ? `설치 파일 내려받는 중 (${pct}%)` : `설치 파일 내려받는 중 (${Math.round(downloaded / 1048576)}MB)`,
          };
        }
        await new Promise<void>((resolve, reject) => {
          ws.once('error', reject);
          ws.end(() => resolve());
        });
      } catch (streamErr) {
        ws.destroy();
        throw streamErr;
      }

      this.state = {
        ...this.state,
        status: 'verifying',
        downloadedBytes: downloaded,
        totalBytes: totalBytes || downloaded,
        progressPercent: 99,
        message: '다운로드한 설치 파일의 무결성(SHA256)을 검증하는 중입니다...',
      };
      const actualSha256 = hasher.digest('hex').toLowerCase();
      if (actualSha256 !== expectedSha256.toLowerCase()) {
        rmSync(partFile, { force: true });
        throw new Error('다운로드한 설치 파일의 SHA256 검증에 실패해 업데이트를 중단했습니다.');
      }

      rmSync(finalFile, { force: true });
      renameSync(partFile, finalFile);
      partFile = '';
      this.downloadedFilePath = finalFile;
      this.state = {
        ...this.state,
        status: 'ready',
        actualSha256,
        downloadedReady: true,
        progressPercent: 100,
        message: `v${this.state.latestVersion} 설치 파일 검증이 완료되었습니다.`,
        error: null,
      };
      this.logger(`업데이트 파일 검증 완료: ${safeName} (SHA256 일치)`);

      if (opts.autoApply && opts.onReady) {
        opts.onReady();
      }
    } catch (err) {
      if (partFile) rmSync(partFile, { force: true });
      const msg = err instanceof Error ? err.message : String(err);
      this.logger(`업데이트 다운로드 실패: ${msg}`);
      this.state = {
        ...this.state,
        status: 'error',
        error: msg,
        message: msg,
        downloadedReady: false,
      };
    }
  }

  async apply(opts: { unloadAll: () => Promise<void>; shutdownServer?: () => Promise<void> }): Promise<UpdateState> {
    if (this.state.status === 'applying') return this.getStatus();
    if (!this.state.platformSupported && !this.launchInstaller) {
      throw new Error('인앱 자동 업데이트 설치는 Windows 환경에서만 지원합니다.');
    }
    const filePath = this.downloadedFilePath;
    if (this.state.status !== 'ready' || !filePath || !existsSync(filePath)) {
      throw new Error('먼저 업데이트 설치 파일을 내려받고 검증을 완료해 주세요.');
    }
    if (!this.state.expectedSha256) {
      throw new Error('검증 기준 SHA256 값이 없어 설치를 시작할 수 없습니다.');
    }

    // 실행 직전 무결성 재확인
    const recheck = createHash('sha256').update(readFileSync(filePath)).digest('hex').toLowerCase();
    if (recheck !== this.state.expectedSha256.toLowerCase()) {
      rmSync(filePath, { force: true });
      this.downloadedFilePath = null;
      const msg = '설치 직전 파일 무결성 재검증에 실패해 업데이트를 중단했습니다.';
      this.state = { ...this.state, status: 'error', error: msg, message: msg, downloadedReady: false };
      throw new Error(msg);
    }

    this.state = {
      ...this.state,
      status: 'applying',
      error: null,
      message: this.desktopMode
        ? '무인 사일런트 업데이트(/S)를 실행하고 RONA Desktop을 자동 재시작합니다...'
        : '업데이트 설치 프로그램을 실행하고 서버를 안전하게 재시작합니다...',
    };

    const installerArgs = this.desktopMode
      ? ['/S']
      : [
          '/VERYSILENT',
          '/SUPPRESSMSGBOXES',
          '/NORESTART',
          '/SP-',
          `/DIR=${this.appDir}`,
          '/LAUNCHSERVER',
        ];

    setTimeout(() => {
      void (async () => {
        try {
          this.logger('업데이트 적용을 위해 실행 중인 엔진을 정리합니다.');
          await opts.unloadAll();
        } catch (e) {
          this.logger(`업데이트 전 엔진 종료 중 경고: ${e instanceof Error ? e.message : String(e)}`);
        }
        try {
          this.logger(`검증된 설치 프로그램을 실행합니다: ${path.basename(filePath)}`);
          if (this.launchInstaller) {
            this.launchInstaller(filePath, installerArgs);
          } else if (this.desktopMode) {
            launchSilentNsisUpdateAndRelaunch({
              installerPath: filePath,
              relaunchExePath: this.desktopExePath || undefined,
              relaunchArgs: this.desktopLaunchArgs?.() || [],
              waitPid: process.pid,
              tempDir: this.tempDir,
            });
          } else {
            const child = spawn(filePath, installerArgs, {
              detached: true,
              stdio: 'ignore',
              windowsHide: false,
            });
            child.on('error', (err) => {
              this.logger(`설치 프로그램 프로세스 오류: ${err.message}`);
            });
            child.unref();
          }
        } catch (err) {
          const msg = `설치 프로그램을 실행하지 못했습니다: ${err instanceof Error ? err.message : String(err)}`;
          this.logger(msg);
          this.state = { ...this.state, status: 'error', error: msg, message: msg };
          return;
        }
        if (opts.shutdownServer) {
          await opts.shutdownServer();
        }
      })();
    }, 250);

    return this.getStatus();
  }
}
