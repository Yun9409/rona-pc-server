import { createHash } from 'node:crypto';
import { createReadStream, createWriteStream, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { execFile } from 'node:child_process';
import path from 'node:path';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import type { GpuBackend } from './types';

const IS_WIN = process.platform === 'win32';
export const CUDA_MAJOR = 12;
export const CUDA_DLLS = [`cudart64_${CUDA_MAJOR}.dll`, `cublas64_${CUDA_MAJOR}.dll`, `cublasLt64_${CUDA_MAJOR}.dll`];
export const MIN_RECOMMENDED_LLAMA_BUILD = 13701;
export const TARGET_LLAMA_TAG = 'b13733';
export const TARGET_SD_TAG = 'master-1348-d0c29f3';
export const BMOE_TARGET_VERSION = 'v0.59.0';
export const BMOE_RELEASE_REPOS = ['Helldez/BigMoeOnEdge', 'Yun9409/BigMoeOnEdge'] as const;
export const BMOE_CUDA_PACK_MARKER_WIN = 'ggml-cuda.dll';
export const BMOE_CUDA_PACK_MARKER_LINUX = 'libggml-cuda.so';

export function parseLlamaBuildNumber(tag?: string | null): number {
  const m = String(tag || '').trim().match(/^b(\d+)$/i);
  return m ? Number.parseInt(m[1], 10) : 0;
}

export interface CudaProbe {
  source: 'system' | 'bundled' | 'none';
  path: string;
  version: string;
  dlls: string[];
  notes: string[];
}

export interface RuntimeInfo {
  backend: GpuBackend;
  runtimeDir: string;
  cuda: CudaProbe;
  llamaServerPath: string;
  bmoeServerPath: string;
  bmoeCliPath: string;
  bmoeCudaPackReady: boolean;
  bmoeVersion: string;
  sdServerPath: string;
  sdCliPath: string;
  manifest: RuntimeManifest | null;
  notes: string[];
}

export interface RuntimeManifest {
  createdAt: string;
  backend: GpuBackend;
  llama?: { tag: string; assets: Array<{ name: string; sha256: string; size: number }> };
  bmoe?: {
    tag: string;
    repo?: string;
    cudaPackInstalled?: boolean;
    installDir?: string;
    assets: Array<{ name: string; sha256: string; size: number }>;
  };
  sd?: { tag: string; assets: Array<{ name: string; sha256: string; size: number }> };
}

function dirHasAll(dir: string, names: string[]): boolean {
  return names.every((n) => existsSync(path.join(dir, n)));
}

function listSystemCudaDirs(env: NodeJS.ProcessEnv): Array<{ dir: string; version: string }> {
  const out: Array<{ dir: string; version: string }> = [];
  const push = (dir: string | undefined, version = '') => {
    if (!dir) return;
    if (!out.some((o) => o.dir.toLowerCase() === dir.toLowerCase())) out.push({ dir, version });
  };
  const versionOf = (p: string) => {
    const m = p.match(/v?(\d+\.\d+)/i);
    return m ? m[1] : '';
  };
  // 12.x 변수를 우선 확인
  for (const [k, v] of Object.entries(env)) {
    if (/^CUDA_PATH_V12_\d+$/i.test(k) && v) push(path.join(v, 'bin'), versionOf(v));
  }
  if (env.CUDA_PATH) push(path.join(env.CUDA_PATH, 'bin'), versionOf(env.CUDA_PATH));
  if (IS_WIN) {
    const pf = env['ProgramFiles'] || 'C:\\Program Files';
    const base = path.join(pf, 'NVIDIA GPU Computing Toolkit', 'CUDA');
    try {
      for (const name of readdirSync(base)) {
        if (/^v12\.\d+$/i.test(name)) push(path.join(base, name, 'bin'), versionOf(name));
      }
    } catch {
      /* 설치되지 않음 */
    }
  } else {
    try {
      for (const name of readdirSync('/usr/local')) {
        if (/^cuda-12\.\d+$/i.test(name)) push(path.join('/usr/local', name, 'lib64'), versionOf(name));
      }
    } catch {
      /* 설치되지 않음 */
    }
    push('/usr/local/cuda/lib64');
  }
  for (const entry of String(env.PATH || env.Path || '').split(path.delimiter)) {
    if (entry) push(entry);
  }
  return out;
}

/**
 * 호환 CUDA 런타임 선택: PC에 설치된 12.x → 없거나 불일치하면 번들(runtime/cuda).
 */
export function probeCuda(runtimeDir: string, env: NodeJS.ProcessEnv = process.env): CudaProbe {
  const notes: string[] = [];
  if (!IS_WIN) {
    // 리눅스는 라이브러리 이름이 다르므로 번들 폴더만 PATH 대상으로 사용
    const bundledLinux = path.join(runtimeDir, 'cuda');
    return existsSync(bundledLinux)
      ? { source: 'bundled', path: bundledLinux, version: '', dlls: [], notes }
      : { source: 'none', path: '', version: '', dlls: [], notes };
  }
  for (const cand of listSystemCudaDirs(env)) {
    if (existsSync(cand.dir) && dirHasAll(cand.dir, CUDA_DLLS)) {
      return { source: 'system', path: cand.dir, version: cand.version || `${CUDA_MAJOR}.x`, dlls: CUDA_DLLS, notes };
    }
  }
  const bundleDirs = [path.join(runtimeDir, 'cuda'), path.join(runtimeDir, 'llama'), path.join(runtimeDir, 'sd')];
  for (const dir of bundleDirs) {
    if (existsSync(dir) && dirHasAll(dir, CUDA_DLLS)) {
      return { source: 'bundled', path: dir, version: `${CUDA_MAJOR}.x`, dlls: CUDA_DLLS, notes };
    }
    const nested = findDirContaining(dir, CUDA_DLLS, 3);
    if (nested) return { source: 'bundled', path: nested, version: `${CUDA_MAJOR}.x`, dlls: CUDA_DLLS, notes };
  }
  notes.push('호환 CUDA 런타임을 찾지 못했습니다. [런타임 준비]를 실행해 주세요.');
  return { source: 'none', path: '', version: '', dlls: [], notes };
}

function findDirContaining(root: string, names: string[], depth: number): string | null {
  if (!existsSync(root)) return null;
  if (dirHasAll(root, names)) return root;
  if (depth <= 0) return null;
  let entries;
  try {
    entries = readdirSync(root, { withFileTypes: true });
  } catch {
    return null;
  }
  for (const e of entries) {
    if (e.isDirectory()) {
      const hit = findDirContaining(path.join(root, e.name), names, depth - 1);
      if (hit) return hit;
    }
  }
  return null;
}

export function findBinary(root: string, baseName: string, depth = 3): string {
  const exe = IS_WIN ? `${baseName}.exe` : baseName;
  const walk = (dir: string, d: number): string => {
    if (!existsSync(dir)) return '';
    const direct = path.join(dir, exe);
    if (existsSync(direct)) return direct;
    if (d <= 0) return '';
    let entries;
    try {
      entries = readdirSync(dir, { withFileTypes: true });
    } catch {
      return '';
    }
    for (const e of entries) {
      if (e.isDirectory()) {
        const hit = walk(path.join(dir, e.name), d - 1);
        if (hit) return hit;
      }
    }
    return '';
  };
  return walk(root, depth);
}

export function readManifest(runtimeDir: string): RuntimeManifest | null {
  try {
    return JSON.parse(readFileSync(path.join(runtimeDir, 'manifest.json'), 'utf8')) as RuntimeManifest;
  } catch {
    return null;
  }
}

function findSystemBmoeBinary(baseName: 'bmoe-server' | 'bmoe-cli', env: NodeJS.ProcessEnv): string {
  const exe = IS_WIN ? `${baseName}.exe` : baseName;
  const dirs: string[] = [];
  if (IS_WIN) {
    const localAppData = env.LOCALAPPDATA || '';
    const userProfile = env.USERPROFILE || '';
    if (localAppData) {
      dirs.push(
        path.join(localAppData, 'BigMoeOnEdge'),
        path.join(localAppData, 'Programs', 'BigMoeOnEdge'),
        path.join(localAppData, 'bmoe', 'bin')
      );
    }
    if (userProfile) {
      dirs.push(path.join(userProfile, '.local', 'bin'));
    }
  } else {
    const home = env.HOME || '';
    if (home) dirs.push(path.join(home, '.local', 'bin'));
    dirs.push('/usr/local/bin');
  }
  const pathVal = String(env.PATH || env.Path || '');
  for (const entry of pathVal.split(path.delimiter)) {
    if (entry) dirs.push(entry);
  }
  for (const dir of dirs) {
    const candidate = path.join(dir, exe);
    if (existsSync(candidate)) return candidate;
  }
  return '';
}

export function bmoeDataDirFor(runtimeDir: string): string {
  return path.join(runtimeDir, 'bmoe-data');
}

/** BigMoeOnEdge 플랜/측정 캐시를 정리해 다음 실행 시 하드웨어 플랜을 재측정하도록 유도합니다. */
export function clearBmoePlanCache(runtimeDir: string): { clearedPaths: string[]; dataDir: string } {
  const dataDir = bmoeDataDirFor(runtimeDir);
  const clearedPaths: string[] = [];
  if (!existsSync(dataDir)) {
    mkdirSync(dataDir, { recursive: true });
    return { clearedPaths, dataDir };
  }
  const fixedTargets = [
    'runs.json',
    'calibration.json',
    'plan.json',
    'plans.json',
    'bench.json',
    'records',
    'plans',
    'model_records',
    'measurements',
    'cache',
  ];
  for (const rel of fixedTargets) {
    const full = path.join(dataDir, rel);
    if (existsSync(full)) {
      rmSync(full, { recursive: true, force: true });
      clearedPaths.push(rel);
    }
  }
  try {
    for (const ent of readdirSync(dataDir, { withFileTypes: true })) {
      if (/(?:^plan|plan\.json$|\.plan\.json$|calibration.*\.json$|bench.*\.json$)/i.test(ent.name)) {
        const full = path.join(dataDir, ent.name);
        if (existsSync(full)) {
          rmSync(full, { recursive: true, force: true });
          if (!clearedPaths.includes(ent.name)) clearedPaths.push(ent.name);
        }
      }
    }
  } catch {
    /* ignore */
  }
  mkdirSync(dataDir, { recursive: true });
  return { clearedPaths, dataDir };
}

export function hasBmoeCudaPack(bmoeServerPath: string, runtimeDir: string): boolean {
  const marker = IS_WIN ? BMOE_CUDA_PACK_MARKER_WIN : BMOE_CUDA_PACK_MARKER_LINUX;
  const dirs: string[] = [];
  if (bmoeServerPath) dirs.push(path.dirname(bmoeServerPath));
  dirs.push(
    path.join(runtimeDir, 'bmoe'),
    path.join(bmoeDataDirFor(runtimeDir), 'backends', 'cuda')
  );
  for (const dir of dirs) {
    if (dir && existsSync(path.join(dir, marker))) return true;
  }
  if (bmoeServerPath && findDirContaining(path.dirname(bmoeServerPath), [marker], 2)) {
    return true;
  }
  return false;
}

export function probeRuntime(
  runtimeDir: string,
  backend: GpuBackend,
  overrides: { llama?: string; bmoe?: string; sd?: string; sdCli?: string } = {},
  env: NodeJS.ProcessEnv = process.env
): RuntimeInfo {
  const cuda = backend === 'cuda' ? probeCuda(runtimeDir, env) : { source: 'none' as const, path: '', version: '', dlls: [], notes: [] };
  const llamaServerPath =
    overrides.llama && existsSync(overrides.llama) ? overrides.llama : findBinary(path.join(runtimeDir, 'llama'), 'llama-server');
  const altEnginesBmoeDir = path.join(path.dirname(runtimeDir), 'engines', 'bmoe');
  const bmoeServerPath =
    overrides.bmoe && existsSync(overrides.bmoe)
      ? overrides.bmoe
      : findBinary(path.join(runtimeDir, 'bmoe'), 'bmoe-server', 4) ||
        findBinary(altEnginesBmoeDir, 'bmoe-server', 4) ||
        findSystemBmoeBinary('bmoe-server', env);
  const bmoeCliPath =
    findBinary(path.join(runtimeDir, 'bmoe'), 'bmoe-cli', 4) ||
    findBinary(altEnginesBmoeDir, 'bmoe-cli', 4) ||
    findSystemBmoeBinary('bmoe-cli', env);
  const bmoeCudaPackReady = Boolean(bmoeServerPath && hasBmoeCudaPack(bmoeServerPath, runtimeDir));
  const sdServerPath =
    overrides.sd && existsSync(overrides.sd) ? overrides.sd : findBinary(path.join(runtimeDir, 'sd'), 'sd-server');
  const sdSiblingDir = sdServerPath ? path.dirname(sdServerPath) : '';
  const sdCliPath =
    overrides.sdCli && existsSync(overrides.sdCli)
      ? overrides.sdCli
      : (sdSiblingDir ? findBinary(sdSiblingDir, 'sd-cli', 1) || findBinary(sdSiblingDir, 'sd', 1) : '') ||
        findBinary(path.join(runtimeDir, 'sd'), 'sd-cli') ||
        findBinary(path.join(runtimeDir, 'sd'), 'sd');
  const manifest = readManifest(runtimeDir);
  const bmoeVersion = manifest?.bmoe?.tag || '';
  const notes = [...cuda.notes];
  if (!llamaServerPath) notes.push('llama-server 실행 파일이 없습니다.');
  if (!sdServerPath) notes.push('sd-server 실행 파일이 없습니다.');
  if (backend === 'cuda' && bmoeServerPath && !bmoeCudaPackReady) {
    notes.push('BigMoeOnEdge CUDA 팩(ggml-cuda.dll)이 감지되지 않았습니다. [BigMoeOnEdge CUDA 설치]로 CUDA 팩을 함께 설치해 주세요.');
  }
  const installedLlamaBuild = parseLlamaBuildNumber(manifest?.llama?.tag);
  if (installedLlamaBuild >= 1000 && installedLlamaBuild < MIN_RECOMMENDED_LLAMA_BUILD) {
    notes.push(`설치된 llama-server(${manifest?.llama?.tag})가 이전 빌드입니다. 런타임 준비로 최신 빌드(${TARGET_LLAMA_TAG} 이상)를 적용해 주세요.`);
  }
  return {
    backend,
    runtimeDir,
    cuda,
    llamaServerPath,
    bmoeServerPath,
    bmoeCliPath,
    bmoeCudaPackReady,
    bmoeVersion,
    sdServerPath,
    sdCliPath,
    manifest,
    notes,
  };
}

/** 하위 프로세스가 번들 CUDA DLL을 먼저 찾도록 PATH를 구성합니다. */
export function buildRuntimeEnv(base: NodeJS.ProcessEnv, info: RuntimeInfo, binary: string): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = { ...base };
  const pathKey = IS_WIN ? Object.keys(env).find((k) => k.toLowerCase() === 'path') || 'Path' : 'PATH';
  const extras: string[] = [];
  if (binary) extras.push(path.dirname(binary));
  if (info.cuda.source !== 'none' && info.cuda.path) extras.push(info.cuda.path);
  const current = env[pathKey] || '';
  env[pathKey] = [...extras, current].filter(Boolean).join(path.delimiter);
  if (!IS_WIN && info.cuda.path) {
    env.LD_LIBRARY_PATH = [info.cuda.path, path.dirname(binary), env.LD_LIBRARY_PATH || ''].filter(Boolean).join(':');
  }
  const hasCudaModuleLoading = Object.keys(env).some(
    (k) => k.toLowerCase() === 'cuda_module_loading' && String(env[k] || '').trim().length > 0
  );
  if (!hasCudaModuleLoading) {
    env.CUDA_MODULE_LOADING = 'LAZY';
  }
  return env;
}

// ───────────────────────── 런타임 내려받기 / 번들 ─────────────────────────

interface GhAsset {
  name: string;
  size: number;
  browser_download_url: string;
  digest?: string | null;
}
interface GhRelease {
  tag_name: string;
  draft: boolean;
  prerelease: boolean;
  assets: GhAsset[];
}

export interface AssetPick {
  repo: 'llama' | 'sd' | 'bmoe';
  tag: string;
  asset: GhAsset;
  sourceRepo?: string;
  role?: 'core' | 'cuda_pack';
}

export function pickBmoeAssets(
  releases: GhRelease[],
  platform: NodeJS.Platform = process.platform,
  arch: string = process.arch,
  backend: GpuBackend = 'cpu'
): AssetPick[] {
  let coreRe: RegExp;
  let cudaRe: RegExp | null = null;
  if (platform === 'win32') {
    coreRe = arch === 'arm64' ? /^bmoe-cli-v[\d.]+-windows-arm64\.zip$/i : /^bmoe-cli-v[\d.]+-windows-x86_64\.zip$/i;
    if (backend === 'cuda' && arch !== 'arm64') {
      cudaRe = /^bmoe-(?:pack-)?cuda-v[\d.]+-windows-x86_64\.zip$/i;
    }
  } else if (platform === 'darwin') {
    coreRe = /^bmoe-cli-v[\d.]+-macos-arm64\.tar\.gz$/i;
  } else {
    coreRe = arch === 'arm64' ? /^bmoe-cli-v[\d.]+-linux-aarch64\.tar\.gz$/i : /^bmoe-cli-v[\d.]+-linux-x86_64\.tar\.gz$/i;
    if (backend === 'cuda' && arch !== 'arm64') {
      cudaRe = /^bmoe-(?:pack-)?cuda-v[\d.]+-linux-x86_64\.tar\.gz$/i;
    }
  }
  for (const rel of releases) {
    if (rel.draft) continue;
    const assets = rel.assets || [];
    const core = assets.find((a) => coreRe.test(a.name));
    if (!core) continue;
    const picks: AssetPick[] = [{ repo: 'bmoe', tag: rel.tag_name, asset: core, role: 'core' }];
    if (cudaRe) {
      const cudaPack = assets.find((a) => cudaRe!.test(a.name));
      if (cudaPack) {
        picks.push({ repo: 'bmoe', tag: rel.tag_name, asset: cudaPack, role: 'cuda_pack' });
      }
    }
    return picks;
  }
  return [];
}

export function pickLlamaAssets(releases: GhRelease[], backend: GpuBackend, platform = process.platform): AssetPick[] {
  const patterns: RegExp[] = [];
  const extra: RegExp[] = [];
  if (platform === 'win32') {
    if (backend === 'cuda') {
      patterns.push(/^llama-.*-bin-win-cuda-12\.\d+-x64\.zip$/);
      extra.push(/^cudart-llama-bin-win-cuda-12\.\d+-x64\.zip$/);
    } else if (backend === 'cpu') {
      patterns.push(/^llama-.*-bin-win-cpu-x64\.zip$/);
    } else {
      patterns.push(/^llama-.*-bin-win-vulkan-x64\.zip$/);
    }
  } else {
    patterns.push(backend === 'cpu' ? /^llama-.*-bin-ubuntu-x64\.(zip|tar\.gz)$/ : /^llama-.*-bin-ubuntu-vulkan-x64\.(zip|tar\.gz)$/);
  }
  for (const rel of releases) {
    if (rel.draft || !/^b\d+$/.test(rel.tag_name)) continue;
    const main = patterns.map((re) => rel.assets.find((a) => re.test(a.name)));
    const sup = extra.map((re) => rel.assets.find((a) => re.test(a.name)));
    if (main.every(Boolean) && sup.every(Boolean)) {
      return [...main, ...sup].map((asset) => ({ repo: 'llama' as const, tag: rel.tag_name, asset: asset as GhAsset }));
    }
  }
  return [];
}

export function pickSdAssets(releases: GhRelease[], backend: GpuBackend, platform = process.platform): AssetPick[] {
  let re: RegExp;
  if (platform === 'win32') {
    re = backend === 'cuda' ? /^sd-.*-bin-win-cuda12-x64\.zip$/ : backend === 'cpu' ? /^sd-.*-bin-win-(avx2|noavx|avx512)-x64\.zip$/ : /^sd-.*-bin-win-vulkan-x64\.zip$/;
    if (backend === 'cpu') re = /^sd-.*-bin-win-avx2-x64\.zip$/;
  } else {
    re = backend === 'cpu' ? /^sd-.*-bin-Linux-Ubuntu-[\d.]+-x86_64\.zip$/ : /^sd-.*-bin-Linux-Ubuntu-[\d.]+-x86_64-vulkan\.zip$/;
  }
  for (const rel of releases) {
    if (rel.draft) continue;
    const asset = rel.assets.find((a) => re.test(a.name));
    if (asset) return [{ repo: 'sd', tag: rel.tag_name, asset }];
  }
  return [];
}

export interface InstallState {
  running: boolean;
  step: string;
  percent: number;
  message: string;
  error: string | null;
  finishedAt: number | null;
}

export const installState: InstallState = { running: false, step: '', percent: 0, message: '', error: null, finishedAt: null };

async function ghJson<T>(url: string): Promise<T> {
  const res = await fetch(url, { headers: { 'User-Agent': 'rona-pc-server', Accept: 'application/vnd.github+json' } });
  if (!res.ok) throw new Error(`GitHub 응답 오류 ${res.status}: ${url}`);
  return (await res.json()) as T;
}

async function sha256File(file: string): Promise<string> {
  const hash = createHash('sha256');
  await pipeline(createReadStream(file), hash);
  return hash.digest('hex');
}

async function downloadVerified(
  asset: GhAsset,
  destFile: string,
  onProgress: (pct: number) => void
): Promise<string> {
  const res = await fetch(asset.browser_download_url, { headers: { 'User-Agent': 'rona-pc-server' }, redirect: 'follow' });
  if (!res.ok || !res.body) throw new Error(`내려받기 실패 ${res.status}: ${asset.name}`);
  const total = Number(res.headers.get('content-length') || asset.size || 0);
  let received = 0;
  const hash = createHash('sha256');
  const out = createWriteStream(destFile);
  const nodeStream = Readable.fromWeb(res.body as unknown as import('node:stream/web').ReadableStream<Uint8Array>);
  nodeStream.on('data', (chunk: Buffer) => {
    received += chunk.length;
    hash.update(chunk);
    if (total > 0) onProgress(Math.min(100, Math.round((received / total) * 100)));
  });
  await pipeline(nodeStream, out);
  const digest = hash.digest('hex');
  const expected = (asset.digest || '').replace(/^sha256:/i, '').toLowerCase();
  if (expected && expected !== digest) {
    rmSync(destFile, { force: true });
    throw new Error(`SHA256 검증 실패: ${asset.name}`);
  }
  if (!expected) throw new Error(`SHA256 정보를 확인할 수 없어 설치를 중단합니다: ${asset.name}`);
  return digest;
}

function extractArchive(archive: string, dest: string): Promise<void> {
  mkdirSync(dest, { recursive: true });
  return new Promise((resolve, reject) => {
    const isTar = /\.tar\.gz$/i.test(archive);
    const [cmd, args] = IS_WIN || isTar ? ['tar', ['-xf', archive, '-C', dest]] : ['unzip', ['-o', archive, '-d', dest]];
    execFile(cmd, args, { windowsHide: true, maxBuffer: 16 * 1024 * 1024 }, (err, _o, stderr) => {
      if (err) reject(new Error(`압축 해제 실패: ${stderr || err.message}`));
      else resolve();
    });
  });
}

/** 런타임(llama-server, sd-server, CUDA DLL)을 내려받아 SHA256 검증 후 runtime/ 에 보관합니다. */
export async function ensureRuntimeBinaries(
  runtimeDir: string,
  backend: GpuBackend,
  opts: { force?: boolean } = {}
): Promise<RuntimeManifest> {
  if (installState.running) throw new Error('이미 런타임을 준비하는 중입니다.');
  Object.assign(installState, { running: true, step: 'query', percent: 0, message: '릴리스 정보를 확인하는 중', error: null });
  try {
    mkdirSync(runtimeDir, { recursive: true });
    const dl = path.join(runtimeDir, '_downloads');
    mkdirSync(dl, { recursive: true });
    const [llamaRels, sdRels] = await Promise.all([
      ghJson<GhRelease[]>('https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=12'),
      ghJson<GhRelease[]>('https://api.github.com/repos/leejet/stable-diffusion.cpp/releases?per_page=12'),
    ]);
    const llamaPicks = pickLlamaAssets(llamaRels, backend);
    const sdPicks = pickSdAssets(sdRels, backend);
    if (llamaPicks.length === 0) throw new Error('내려받을 수 있는 llama-server 빌드를 찾지 못했습니다.');
    if (sdPicks.length === 0) throw new Error('내려받을 수 있는 sd-server 빌드를 찾지 못했습니다.');

    const existing = readManifest(runtimeDir);
    const manifest: RuntimeManifest = {
      createdAt: new Date().toISOString(),
      backend,
      ...(existing?.bmoe ? { bmoe: existing.bmoe } : {}),
    };
    const jobs = [...llamaPicks, ...sdPicks];
    let idx = 0;
    for (const pick of jobs) {
      idx += 1;
      const isCudart = pick.asset.name.startsWith('cudart-');
      const targetDir = path.join(runtimeDir, pick.repo === 'sd' ? 'sd' : isCudart ? 'cuda' : 'llama');
      const file = path.join(dl, pick.asset.name);
      Object.assign(installState, { step: 'download', message: `${pick.asset.name} 내려받는 중 (${idx}/${jobs.length})` });
      const digest = await downloadVerified(pick.asset, file, (pct) => {
        installState.percent = Math.round(((idx - 1 + pct / 100) / jobs.length) * 90);
      });
      Object.assign(installState, { step: 'extract', message: `${pick.asset.name} 압축 해제 중` });
      if (opts.force) rmSync(targetDir, { recursive: true, force: true });
      await extractArchive(file, targetDir);
      rmSync(file, { force: true });
      const rec = { name: pick.asset.name, sha256: digest, size: pick.asset.size };
      const key = pick.repo === 'sd' ? 'sd' : 'llama';
      const slot = (manifest[key] ||= { tag: pick.tag, assets: [] });
      slot.assets.push(rec);
    }
    writeFileSync(path.join(runtimeDir, 'manifest.json'), JSON.stringify(manifest, null, 2), 'utf8');
    rmSync(dl, { recursive: true, force: true });
    Object.assign(installState, { step: 'done', percent: 100, message: '런타임 준비가 끝났습니다.', finishedAt: Date.now() });
    return manifest;
  } catch (err) {
    installState.error = err instanceof Error ? err.message : String(err);
    installState.message = installState.error;
    throw err;
  } finally {
    installState.running = false;
  }
}

/**
 * BigMoeOnEdge (bmoe-server / bmoe-cli) 및 NVIDIA CUDA 팩(ggml-cuda.dll)을
 * Helldez/BigMoeOnEdge 최신 릴리스에서 내려받아 SHA256 검증 후 runtime/bmoe/ 에 설치합니다.
 * CUDA 팩은 bmoe-server.exe와 동일한 디렉토리에 압축 해제해 CUDA 백엔드가 자동 인식되도록 구성합니다.
 */
export async function ensureBmoeRuntimeBinary(
  runtimeDir: string,
  backend: GpuBackend,
  opts: { force?: boolean } = {}
): Promise<RuntimeManifest> {
  if (installState.running) throw new Error('이미 런타임을 준비하는 중입니다.');
  Object.assign(installState, { running: true, step: 'query', percent: 0, message: 'BigMoeOnEdge 릴리스 확인 중', error: null });
  try {
    mkdirSync(runtimeDir, { recursive: true });
    const dl = path.join(runtimeDir, '_downloads');
    mkdirSync(dl, { recursive: true });

    let picks: AssetPick[] = [];
    let pickedRepo = '';
    for (const repo of BMOE_RELEASE_REPOS) {
      try {
        const rels = await ghJson<GhRelease[]>(`https://api.github.com/repos/${repo}/releases?per_page=8`);
        const found = pickBmoeAssets(rels, process.platform, process.arch, backend);
        if (found.length > 0) {
          picks = found.map((p) => ({ ...p, sourceRepo: repo }));
          pickedRepo = repo;
          break;
        }
      } catch {
        // 다음 저장소로 폴백
      }
    }
    if (picks.length === 0) {
      throw new Error(`BigMoeOnEdge (${BMOE_TARGET_VERSION}) 릴리스 자산을 찾지 못했습니다.`);
    }

    const corePick = picks.find((p) => p.role !== 'cuda_pack') ?? picks[0];
    const cudaPackPick = picks.find((p) => p.role === 'cuda_pack') ?? null;

    // GitHub 자산에 digest가 누락된 항목이 있으면 동일 릴리스의 feed.json(archives · packs)에서 SHA256 보완
    if (picks.some((p) => !p.asset.digest)) {
      try {
        const feedUrl = `https://github.com/${pickedRepo}/releases/download/${corePick.tag}/feed.json`;
        const feedRes = await fetch(feedUrl, { headers: { 'User-Agent': 'rona-pc-server' }, redirect: 'follow' });
        if (feedRes.ok) {
          const feed = (await feedRes.json()) as {
            archives?: Record<string, { url?: string; sha256?: string }>;
            packs?:
              | Array<{ url?: string; sha256?: string }>
              | Record<string, { url?: string; sha256?: string }>;
          };
          const entries: Array<{ url?: string; sha256?: string }> = [
            ...Object.values(feed.archives || {}),
            ...(Array.isArray(feed.packs) ? feed.packs : Object.values(feed.packs || {})),
          ];
          for (const pick of picks) {
            if (pick.asset.digest) continue;
            const hit = entries.find((e) => e?.url && e.url.endsWith(`/${pick.asset.name}`) && e.sha256);
            if (hit?.sha256) pick.asset = { ...pick.asset, digest: `sha256:${hit.sha256}` };
          }
        }
      } catch {
        /* ignore */
      }
    }

    const targetDir = path.join(runtimeDir, 'bmoe');
    const totalBytes = picks.reduce((sum, p) => sum + Math.max(1, p.asset.size || 1), 0);
    let completedBytes = 0;
    const installedAssets: Array<{ name: string; sha256: string; size: number }> = [];

    // 1) 코어 바이너리(bmoe-server.exe / bmoe-cli.exe) 내려받기·검증·압축 해제
    const coreFile = path.join(dl, corePick.asset.name);
    Object.assign(installState, {
      step: 'download',
      message: `${corePick.asset.name} 내려받는 중 (1/${picks.length})`,
    });
    const coreDigest = await downloadVerified(corePick.asset, coreFile, (pct) => {
      const done = completedBytes + (Math.max(1, corePick.asset.size || 1) * pct) / 100;
      installState.percent = Math.min(88, Math.round((done / totalBytes) * 88));
    });
    completedBytes += Math.max(1, corePick.asset.size || 1);

    Object.assign(installState, { step: 'extract', message: `${corePick.asset.name} 압축 해제 중` });
    if (opts.force) rmSync(targetDir, { recursive: true, force: true });
    await extractArchive(coreFile, targetDir);
    rmSync(coreFile, { force: true });
    installedAssets.push({ name: corePick.asset.name, sha256: coreDigest, size: corePick.asset.size });

    const installedServerPath = findBinary(targetDir, 'bmoe-server', 4);
    if (!installedServerPath) {
      throw new Error(`압축 해제 후 bmoe-server 실행 파일을 찾지 못했습니다: ${targetDir}`);
    }
    const bmoeBinaryDir = path.dirname(installedServerPath);

    // 2) NVIDIA CUDA 팩(ggml-cuda.dll + CUDA 런타임 DLL)을 bmoe-server.exe와 같은 폴더에 설치·검증
    let cudaPackInstalled = hasBmoeCudaPack(installedServerPath, runtimeDir);
    if (cudaPackPick) {
      const cudaFile = path.join(dl, cudaPackPick.asset.name);
      Object.assign(installState, {
        step: 'download',
        message: `${cudaPackPick.asset.name} (CUDA 팩) 내려받는 중 (2/${picks.length})`,
      });
      const cudaDigest = await downloadVerified(cudaPackPick.asset, cudaFile, (pct) => {
        const done = completedBytes + (Math.max(1, cudaPackPick.asset.size || 1) * pct) / 100;
        installState.percent = Math.min(92, Math.round((done / totalBytes) * 88));
      });
      Object.assign(installState, { step: 'extract', message: `${cudaPackPick.asset.name} 압축 해제 및 검증 중`, percent: 94 });
      await extractArchive(cudaFile, bmoeBinaryDir);
      rmSync(cudaFile, { force: true });
      installedAssets.push({ name: cudaPackPick.asset.name, sha256: cudaDigest, size: cudaPackPick.asset.size });

      cudaPackInstalled = hasBmoeCudaPack(installedServerPath, runtimeDir);
      if (!cudaPackInstalled) {
        const marker = IS_WIN ? BMOE_CUDA_PACK_MARKER_WIN : BMOE_CUDA_PACK_MARKER_LINUX;
        throw new Error(`CUDA 팩 압축 해제 후 ${marker} 검증에 실패했습니다: ${bmoeBinaryDir}`);
      }
    }

    rmSync(dl, { recursive: true, force: true });

    const prev = readManifest(runtimeDir);
    const manifest: RuntimeManifest = {
      createdAt: new Date().toISOString(),
      backend: prev?.backend ?? backend,
      ...(prev?.llama ? { llama: prev.llama } : {}),
      ...(prev?.sd ? { sd: prev.sd } : {}),
      bmoe: {
        tag: corePick.tag,
        repo: pickedRepo,
        cudaPackInstalled,
        installDir: bmoeBinaryDir,
        assets: installedAssets,
      },
    };
    writeFileSync(path.join(runtimeDir, 'manifest.json'), JSON.stringify(manifest, null, 2), 'utf8');
    Object.assign(installState, {
      step: 'done',
      percent: 100,
      message: cudaPackInstalled
        ? `BigMoeOnEdge CUDA (${corePick.tag}) 설치가 끝났습니다.`
        : `BigMoeOnEdge (${corePick.tag}) 설치가 끝났습니다.`,
      finishedAt: Date.now(),
    });
    return manifest;
  } catch (err) {
    installState.error = err instanceof Error ? err.message : String(err);
    installState.message = installState.error;
    throw err;
  } finally {
    installState.running = false;
  }
}

export function runtimeDirSize(dir: string): number {
  let total = 0;
  const walk = (d: string) => {
    let entries;
    try {
      entries = readdirSync(d, { withFileTypes: true });
    } catch {
      return;
    }
    for (const e of entries) {
      const p = path.join(d, e.name);
      if (e.isDirectory()) walk(p);
      else {
        try {
          total += statSync(p).size;
        } catch {
          /* 무시 */
        }
      }
    }
  };
  walk(dir);
  return total;
}
