// RONA-AI dist 및 4대 미니앱 번들을 RONA Desktop 정적 리소스(public/desktop)로 동기화합니다.
// 로컬 모드: node scripts/sync-desktop-ui.mjs [--ronai-dist <경로>]
// CI/원격 모드: node scripts/sync-desktop-ui.mjs --from-github [--web-bundle-url <url>] [--ota-catalog <url>]
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import {
  cpSync,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
} from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { deflateRawSync, inflateRawSync } from 'node:zlib';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const workspace = path.resolve(root, '..');
const dest = path.join(root, 'public', 'desktop');
const modulesDest = path.join(dest, 'desktop-modules');
const assetsDest = path.join(root, 'electron', 'assets');

const DEFAULT_WEB_BUNDLE_URL =
  process.env.RONA_WEB_BUNDLE_URL ||
  'https://github.com/Yun9409/RONA-AI/releases/download/kora-latest/kora-web-bundle.zip';
const DEFAULT_OTA_CATALOG_URL =
  process.env.RONA_OTA_CATALOG_URL ||
  'https://raw.githubusercontent.com/Yun9409/RONA-SDK/main/ota-modules.json';
const DEFAULT_RISU_RELEASE_API =
  process.env.RONA_RISU_RELEASE_API ||
  'https://api.github.com/repos/Yun9409/rona-mod-risu-bridge/releases/tags/risu-latest';
const DEFAULT_RISU_BUNDLE_URL =
  process.env.RONA_RISU_BUNDLE_URL ||
  'https://github.com/Yun9409/rona-mod-risu-bridge/releases/download/risu-latest/risu-bundle.zip';
const DEFAULT_RISU_VERSION_URL =
  process.env.RONA_RISU_VERSION_URL ||
  'https://github.com/Yun9409/rona-mod-risu-bridge/releases/download/risu-latest/risu-version.json';
const DEFAULT_RISU_BRIDGE_URL =
  process.env.RONA_RISU_BRIDGE_URL ||
  'https://github.com/Yun9409/rona-mod-risu-bridge/releases/download/risu-latest/kora-risu-bridge.js';

function parseArg(flag) {
  const idx = process.argv.indexOf(flag);
  if (idx >= 0 && process.argv[idx + 1]) return process.argv[idx + 1];
  return '';
}

const explicitDistArg = parseArg('--ronai-dist');
const fromGithub = process.argv.includes('--from-github') || process.env.RONA_SYNC_FROM_GITHUB === '1';
const webBundleUrl = parseArg('--web-bundle-url') || DEFAULT_WEB_BUNDLE_URL;
const otaCatalogUrl = parseArg('--ota-catalog') || DEFAULT_OTA_CATALOG_URL;
const risuBundleUrl = parseArg('--risu-bundle-url') || DEFAULT_RISU_BUNDLE_URL;
const risuVersionUrl = parseArg('--risu-version-url') || DEFAULT_RISU_VERSION_URL;
const risuBridgeUrl = parseArg('--risu-bridge-url') || DEFAULT_RISU_BRIDGE_URL;

const ronaAiRoot = path.join(workspace, 'RONA-AI');
const localRonaAiDist = explicitDistArg ? path.resolve(explicitDistArg) : path.join(ronaAiRoot, 'dist');

// ───────────── 순수 Node.js ZIP 작성기 & 해제기 (외부 의존성 없음) ─────────────

const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[i] = c >>> 0;
  }
  return table;
})();

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function buildZipBuffer(entries) {
  const localParts = [];
  const centralParts = [];
  let offset = 0;

  for (const entry of entries) {
    const nameBuf = Buffer.from(entry.name.replace(/\\/g, '/'), 'utf8');
    const raw = entry.data;
    const compressed = deflateRawSync(raw, { level: 6 });
    const useDeflate = compressed.length < raw.length;
    const payload = useDeflate ? compressed : raw;
    const method = useDeflate ? 8 : 0;
    const crc = crc32(raw);

    const local = Buffer.alloc(30);
    local.writeUInt32LE(0x04034b50, 0);
    local.writeUInt16LE(20, 4);
    local.writeUInt16LE(0x0800, 6);
    local.writeUInt16LE(method, 8);
    local.writeUInt16LE(0, 10);
    local.writeUInt16LE(0, 12);
    local.writeUInt32LE(crc, 14);
    local.writeUInt32LE(payload.length, 18);
    local.writeUInt32LE(raw.length, 22);
    local.writeUInt16LE(nameBuf.length, 26);
    local.writeUInt16LE(0, 28);
    localParts.push(local, nameBuf, payload);

    const central = Buffer.alloc(46);
    central.writeUInt32LE(0x02014b50, 0);
    central.writeUInt16LE(20, 4);
    central.writeUInt16LE(20, 6);
    central.writeUInt16LE(0x0800, 8);
    central.writeUInt16LE(method, 10);
    central.writeUInt16LE(0, 12);
    central.writeUInt16LE(0, 14);
    central.writeUInt32LE(crc, 16);
    central.writeUInt32LE(payload.length, 20);
    central.writeUInt32LE(raw.length, 24);
    central.writeUInt16LE(nameBuf.length, 28);
    central.writeUInt16LE(0, 30);
    central.writeUInt16LE(0, 32);
    central.writeUInt16LE(0, 34);
    central.writeUInt16LE(0, 36);
    central.writeUInt32LE(0, 38);
    central.writeUInt32LE(offset, 42);
    centralParts.push(central, nameBuf);

    offset += local.length + nameBuf.length + payload.length;
  }

  const centralBuf = Buffer.concat(centralParts);
  const eocd = Buffer.alloc(22);
  eocd.writeUInt32LE(0x06054b50, 0);
  eocd.writeUInt16LE(0, 4);
  eocd.writeUInt16LE(0, 6);
  eocd.writeUInt16LE(entries.length, 8);
  eocd.writeUInt16LE(entries.length, 10);
  eocd.writeUInt32LE(centralBuf.length, 12);
  eocd.writeUInt32LE(offset, 16);
  eocd.writeUInt16LE(0, 20);

  return Buffer.concat([...localParts, centralBuf, eocd]);
}

function extractZipToDir(zipBuf, outDir) {
  // Find End of Central Directory (EOCD)
  let eocdPos = -1;
  const minPos = Math.max(0, zipBuf.length - 65557);
  for (let i = zipBuf.length - 22; i >= minPos; i--) {
    if (zipBuf.readUInt32LE(i) === 0x06054b50) {
      eocdPos = i;
      break;
    }
  }
  if (eocdPos < 0) throw new Error('유효한 ZIP 아카이브(EOCD)가 아닙니다.');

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

function collectFilesRecursively(baseDir, relPrefix = '') {
  const out = [];
  for (const ent of readdirSync(baseDir, { withFileTypes: true })) {
    const full = path.join(baseDir, ent.name);
    const rel = relPrefix ? `${relPrefix}/${ent.name}` : ent.name;
    if (ent.isDirectory()) {
      out.push(...collectFilesRecursively(full, rel));
    } else if (ent.isFile()) {
      out.push({ name: rel, data: readFileSync(full) });
    }
  }
  return out;
}

function wrapPngAsIco(pngBuf, width = 0, height = 0) {
  const header = Buffer.alloc(6 + 16);
  header.writeUInt16LE(0, 0);
  header.writeUInt16LE(1, 2);
  header.writeUInt16LE(1, 4);
  header.writeUInt8(width >= 256 ? 0 : width, 6);
  header.writeUInt8(height >= 256 ? 0 : height, 7);
  header.writeUInt8(0, 8);
  header.writeUInt8(0, 9);
  header.writeUInt16LE(1, 10);
  header.writeUInt16LE(32, 12);
  header.writeUInt32LE(pngBuf.length, 14);
  header.writeUInt32LE(22, 18);
  return Buffer.concat([header, pngBuf]);
}

function syncAppIcons() {
  mkdirSync(assetsDest, { recursive: true });
  const pngCandidates = [
    path.join(ronaAiRoot, 'public', 'icon-512.png'),
    path.join(dest, 'icon-512.png'),
    path.join(localRonaAiDist, 'icon-512.png'),
    path.join(ronaAiRoot, 'public', 'icon-192.png'),
    path.join(dest, 'icon-192.png'),
  ];
  const srcPng = pngCandidates.find((p) => existsSync(p));
  if (!srcPng) return;
  const pngBuf = readFileSync(srcPng);
  writeFileSync(path.join(assetsDest, 'icon.png'), pngBuf);
  const width = pngBuf.length >= 24 ? pngBuf.readUInt32BE(16) : 256;
  const height = pngBuf.length >= 24 ? pngBuf.readUInt32BE(20) : 256;
  writeFileSync(path.join(assetsDest, 'icon.ico'), wrapPngAsIco(pngBuf, width, height));
}

async function fetchBuffer(url) {
  const headers = { 'User-Agent': 'rona-pc-server-sync/1.0' };
  const ghToken = process.env.GITHUB_TOKEN || process.env.GH_TOKEN || '';
  if (ghToken && /^https:\/\/(api\.)?github\.com\//i.test(url)) {
    headers.Authorization = `Bearer ${ghToken}`;
  }
  const res = await fetch(url, { headers, redirect: 'follow' });
  if (!res.ok) {
    throw new Error(`다운로드 실패 (${res.status} ${res.statusText}): ${url}`);
  }
  return Buffer.from(await res.arrayBuffer());
}

function sha256Hex(buf) {
  return createHash('sha256').update(buf).digest('hex');
}

// ───────────── 1. RONA-AI 웹 번들 동기화 ─────────────

rmSync(dest, { recursive: true, force: true });
mkdirSync(dest, { recursive: true });

const useLocalDist = Boolean(explicitDistArg || (!fromGithub && existsSync(path.join(localRonaAiDist, 'index.html'))));
if (useLocalDist) {
  if (!existsSync(path.join(localRonaAiDist, 'index.html'))) {
    console.error(`RONA-AI 빌드 산출물을 찾을 수 없습니다: ${localRonaAiDist}`);
    process.exit(1);
  }
  cpSync(localRonaAiDist, dest, { recursive: true });
  console.log(`[sync-desktop-ui] 로컬 RONA-AI dist 복사 완료: ${localRonaAiDist}`);
} else {
  console.log(`[sync-desktop-ui] GitHub 릴리스에서 RONA-AI 웹 번들 다운로드 중: ${webBundleUrl}`);
  const bundleZip = await fetchBuffer(webBundleUrl);
  extractZipToDir(bundleZip, dest);
  if (!existsSync(path.join(dest, 'index.html'))) {
    throw new Error('다운로드한 웹 번들에서 index.html을 찾지 못했습니다.');
  }
  console.log(`[sync-desktop-ui] GitHub RONA-AI 웹 번들 해제 완료 (${bundleZip.length} bytes)`);
}

syncAppIcons();

// ───────────── 1.5. RisuAI /risu/ 동일 origin 번들 동기화 ─────────────

async function fetchRisuReleaseDigests() {
  const digests = new Map();
  try {
    const raw = await fetchBuffer(DEFAULT_RISU_RELEASE_API);
    const parsed = JSON.parse(raw.toString('utf8'));
    if (Array.isArray(parsed?.assets)) {
      for (const a of parsed.assets) {
        if (a && typeof a.name === 'string' && typeof a.digest === 'string') {
          const m = a.digest.trim().match(/^sha256:([0-9a-f]{64})$/i);
          if (m) digests.set(a.name, m[1].toLowerCase());
        }
      }
    }
  } catch (err) {
    console.warn(
      `[sync-desktop-ui] RisuAI 릴리스 API 다이제스트 조회 생략: ${err instanceof Error ? err.message : String(err)}`
    );
  }
  return digests;
}

function assertRisuBundleComplete(baseDir) {
  const risuDir = path.join(baseDir, 'risu');
  const risuIndexPath = path.join(risuDir, 'index.html');
  const risuBridgePath = path.join(risuDir, 'kora-risu-bridge.js');
  if (!existsSync(risuIndexPath)) {
    throw new Error(`필수 RisuAI 번들이 누락되었습니다: ${risuIndexPath}`);
  }
  if (!existsSync(risuBridgePath)) {
    throw new Error(`필수 RisuAI 브릿지 스크립트가 누락되었습니다: ${risuBridgePath}`);
  }
  const indexHtml = readFileSync(risuIndexPath, 'utf8');
  if (!indexHtml.includes('kora-risu-bridge.js')) {
    throw new Error(`RisuAI index.html에 kora-risu-bridge.js 주입이 확인되지 않습니다: ${risuIndexPath}`);
  }
  if (!indexHtml.includes('Loading Risuai') && !indexHtml.includes('/risu/assets/')) {
    throw new Error(`RisuAI index.html 마커가 유효하지 않습니다: ${risuIndexPath}`);
  }
  const bridgeJs = readFileSync(risuBridgePath, 'utf8');
  if (!bridgeJs.includes('__KORA_RISU_BRIDGE_INSTALLED__')) {
    throw new Error(`RisuAI 브릿지 스크립트가 유효하지 않습니다: ${risuBridgePath}`);
  }
}

const risuDest = path.join(dest, 'risu');
const risuDestIndex = path.join(risuDest, 'index.html');

if (!existsSync(risuDestIndex)) {
  const localLockFetcher = path.join(ronaAiRoot, 'scripts', 'fetch-lockfile-artifacts.mjs');
  const localRisuDist = path.join(localRonaAiDist, 'risu');
  if (useLocalDist && !existsSync(path.join(localRisuDist, 'index.html')) && existsSync(localLockFetcher)) {
    console.log('[sync-desktop-ui] 로컬 RONA-AI dist/risu/ 스테이징 실행 중 (fetch-lockfile-artifacts --stage-dist)...');
    execFileSync(process.execPath, [localLockFetcher, '--stage-dist'], {
      cwd: ronaAiRoot,
      stdio: 'inherit',
    });
  }
  if (useLocalDist && existsSync(path.join(localRisuDist, 'index.html'))) {
    rmSync(risuDest, { recursive: true, force: true });
    cpSync(localRisuDist, risuDest, { recursive: true });
    const localRootBridge = path.join(localRonaAiDist, 'kora-risu-bridge.js');
    if (existsSync(localRootBridge)) {
      cpSync(localRootBridge, path.join(dest, 'kora-risu-bridge.js'));
    }
    console.log(`[sync-desktop-ui] 로컬 RONA-AI dist/risu/ 복사 완료: ${localRisuDist}`);
  } else {
    console.log(`[sync-desktop-ui] GitHub 릴리스에서 RisuAI /risu/ 번들 다운로드 중: ${risuBundleUrl}`);
    const digests = await fetchRisuReleaseDigests();
    const verifyDigest = (assetName, buf) => {
      const expected = digests.get(assetName);
      if (!expected) return;
      const actual = sha256Hex(buf);
      if (actual !== expected) {
        throw new Error(`RisuAI 에셋 SHA-256 검증 실패 (${assetName}): 기대=${expected}, 실제=${actual}`);
      }
    };
    const [risuZipBuf, risuVersionBuf, risuBridgeBuf] = await Promise.all([
      fetchBuffer(risuBundleUrl),
      fetchBuffer(risuVersionUrl),
      fetchBuffer(risuBridgeUrl),
    ]);
    verifyDigest('risu-bundle.zip', risuZipBuf);
    verifyDigest('risu-version.json', risuVersionBuf);
    verifyDigest('kora-risu-bridge.js', risuBridgeBuf);

    rmSync(risuDest, { recursive: true, force: true });
    mkdirSync(risuDest, { recursive: true });
    extractZipToDir(risuZipBuf, risuDest);
    writeFileSync(path.join(risuDest, 'kora-risu-meta.json'), risuVersionBuf);
    writeFileSync(path.join(risuDest, 'kora-risu-bridge.js'), risuBridgeBuf);
    writeFileSync(path.join(dest, 'kora-risu-bridge.js'), risuBridgeBuf);
    console.log(
      `[sync-desktop-ui] GitHub RisuAI /risu/ 번들 해제 및 검증 완료 (${risuZipBuf.length} bytes, sha256=${sha256Hex(risuZipBuf).slice(0, 12)}...)`
    );
  }
}

assertRisuBundleComplete(dest);

// ───────────── 2. 4대 미니앱 번들 동기화 ─────────────

const MINI_APPS = [
  { repo: 'rona-mod-lana', id: 'rona-mod-lana', slot: 'lana' },
  { repo: 'rona-mod-media', id: 'rona-mod-media', slot: 'media-player' },
  { repo: 'rona-mod-game', id: 'rona-mod-game', slot: 'game-player' },
  { repo: 'rona-mod-encoding', id: 'rona-mod-encoding', slot: 'encoding-fix' },
];

mkdirSync(modulesDest, { recursive: true });
const catalogModules = [];

const hasLocalMiniApps =
  !fromGithub && MINI_APPS.every((m) => existsSync(path.join(workspace, m.repo, 'dist', 'index.html')));

if (hasLocalMiniApps) {
  for (const mod of MINI_APPS) {
    const modRoot = path.join(workspace, mod.repo);
    const modDist = path.join(modRoot, 'dist');
    const manifestPath = path.join(modRoot, 'manifest.json');
    const entries = collectFilesRecursively(modDist);
    let manifest = {
      id: mod.id,
      name: mod.id,
      version: '1.0.0',
      mode: 'slot-override',
      slot: mod.slot,
      entry: 'index.html',
    };
    if (existsSync(manifestPath)) {
      const rawManifest = readFileSync(manifestPath);
      try {
        manifest = JSON.parse(rawManifest.toString('utf8'));
      } catch {}
      if (!entries.some((e) => e.name.toLowerCase() === 'manifest.json')) {
        entries.unshift({ name: 'manifest.json', data: rawManifest });
      }
    }
    const zipBuf = buildZipBuffer(entries);
    const zipFileName = `${mod.id}.zip`;
    writeFileSync(path.join(modulesDest, zipFileName), zipBuf);
    catalogModules.push({
      id: manifest.id || mod.id,
      name: manifest.name || mod.id,
      version: manifest.version || '1.0.0',
      slot: manifest.slot || mod.slot,
      mode: manifest.mode || 'slot-override',
      zipPath: `/desktop-modules/${zipFileName}`,
      sizeBytes: zipBuf.length,
      sha256: sha256Hex(zipBuf),
      manifest,
    });
  }
} else {
  console.log(`[sync-desktop-ui] RONA-SDK ota-modules.json 조회 중: ${otaCatalogUrl}`);
  const rawCat = await fetchBuffer(otaCatalogUrl);
  const otaCatalog = JSON.parse(rawCat.toString('utf8'));
  const remoteMods = Array.isArray(otaCatalog.modules) ? otaCatalog.modules : [];
  for (const target of MINI_APPS) {
    const item = remoteMods.find((m) => m && m.id === target.id);
    if (!item || !item.downloadUrl) {
      throw new Error(`ota-modules.json에서 모듈을 찾지 못했습니다: ${target.id}`);
    }
    const zipBuf = await fetchBuffer(item.downloadUrl);
    const actualSha = sha256Hex(zipBuf);
    if (item.sha256 && actualSha.toLowerCase() !== String(item.sha256).trim().toLowerCase()) {
      throw new Error(
        `모듈 SHA-256 검증 실패 (${target.id}): 기대=${item.sha256}, 실제=${actualSha}`
      );
    }
    const zipFileName = `${target.id}.zip`;
    writeFileSync(path.join(modulesDest, zipFileName), zipBuf);
    catalogModules.push({
      id: item.id,
      name: item.name || target.id,
      version: item.latestVersion || '1.0.0',
      slot: item.slot || target.slot,
      mode: item.mode || 'slot-override',
      zipPath: `/desktop-modules/${zipFileName}`,
      sizeBytes: zipBuf.length,
      sha256: actualSha,
      manifest: item,
    });
    console.log(
      `[sync-desktop-ui] OTA 모듈 검증 완료: ${item.name} v${item.latestVersion} (${actualSha.slice(0, 12)}...)`
    );
  }
}

const destIndexStat = statSync(path.join(dest, 'index.html'));
writeFileSync(
  path.join(modulesDest, 'catalog.json'),
  JSON.stringify(
    {
      schemaVersion: 1,
      syncedAt: new Date().toISOString(),
      sourceMtimeMs: Math.round(destIndexStat.mtimeMs),
      modules: catalogModules,
    },
    null,
    2
  ),
  'utf8'
);

function computeBundleSha256(baseDir) {
  const hash = createHash('sha256');
  const allFiles = collectFilesRecursively(baseDir)
    .filter((entry) => path.basename(entry.name) !== 'desktop-build-meta.json')
    .sort((a, b) => a.name.localeCompare(b.name));
  for (const entry of allFiles) {
    hash.update(entry.name);
    hash.update('\0');
    hash.update(entry.data);
  }
  return hash.digest('hex');
}

const pkgJson = JSON.parse(readFileSync(path.join(root, 'package.json'), 'utf8'));
const buildMeta = {
  appVersion: String(pkgJson.version || '1.0.0'),
  builtAt: new Date().toISOString(),
  releaseTag: 'desktop-latest',
  webBundleSha256: computeBundleSha256(dest),
};
const buildMetaJson = JSON.stringify(buildMeta, null, 2);
writeFileSync(path.join(dest, 'desktop-build-meta.json'), buildMetaJson, 'utf8');
mkdirSync(path.join(dest, 'desktop-ui'), { recursive: true });
writeFileSync(path.join(dest, 'desktop-ui', 'desktop-build-meta.json'), buildMetaJson, 'utf8');

console.log(
  `[sync-desktop-ui] RONA-AI 및 미니앱 ${catalogModules.length}개 동기화 완료: ${dest} (v${buildMeta.appVersion}, sha256=${buildMeta.webBundleSha256.slice(0, 12)}..., ${catalogModules
    .map((m) => `${m.name} v${m.version}`)
    .join(', ')})`
);
