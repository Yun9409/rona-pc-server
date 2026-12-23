// RONA-AI dist 및 4대 미니앱 번들을 RONA Desktop 정적 리소스(public/desktop)로 동기화합니다.
//   node scripts/sync-desktop-ui.mjs [--ronai-dist <경로>]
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
import { deflateRawSync } from 'node:zlib';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const workspace = path.resolve(root, '..');
const dest = path.join(root, 'public', 'desktop');
const modulesDest = path.join(dest, 'desktop-modules');
const assetsDest = path.join(root, 'electron', 'assets');

function parseArg(flag) {
  const idx = process.argv.indexOf(flag);
  if (idx >= 0 && process.argv[idx + 1]) return path.resolve(process.argv[idx + 1]);
  return '';
}

const ronaAiRoot = path.join(workspace, 'RONA-AI');
const ronaAiDist = parseArg('--ronai-dist') || path.join(ronaAiRoot, 'dist');

// ───────────── 순수 Node.js ZIP 작성기 (외부 의존성 없음) ─────────────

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
    local.writeUInt16LE(0x0800, 6); // UTF-8 filename flag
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

/** PNG 버퍼를 PNG-in-ICO(Windows Vista+ 표준 ICO) 파일로 감쌉니다. */
function wrapPngAsIco(pngBuf, width = 0, height = 0) {
  const header = Buffer.alloc(6 + 16);
  header.writeUInt16LE(0, 0); // reserved
  header.writeUInt16LE(1, 2); // ICO type
  header.writeUInt16LE(1, 4); // 1 image
  header.writeUInt8(width >= 256 ? 0 : width, 6);
  header.writeUInt8(height >= 256 ? 0 : height, 7);
  header.writeUInt8(0, 8); // color palette
  header.writeUInt8(0, 9); // reserved
  header.writeUInt16LE(1, 10); // color planes
  header.writeUInt16LE(32, 12); // bits per pixel
  header.writeUInt32LE(pngBuf.length, 14); // image size
  header.writeUInt32LE(22, 18); // offset to PNG data
  return Buffer.concat([header, pngBuf]);
}

function syncAppIcons() {
  mkdirSync(assetsDest, { recursive: true });
  const pngCandidates = [
    path.join(ronaAiRoot, 'public', 'icon-512.png'),
    path.join(ronaAiDist, 'icon-512.png'),
    path.join(ronaAiRoot, 'public', 'icon-192.png'),
    path.join(ronaAiDist, 'icon-192.png'),
  ];
  const srcPng = pngCandidates.find((p) => existsSync(p));
  if (!srcPng) return;
  const pngBuf = readFileSync(srcPng);
  writeFileSync(path.join(assetsDest, 'icon.png'), pngBuf);
  // PNG 헤더(IHDR)에서 실제 너비/높이 읽기
  const width = pngBuf.length >= 24 ? pngBuf.readUInt32BE(16) : 256;
  const height = pngBuf.length >= 24 ? pngBuf.readUInt32BE(20) : 256;
  writeFileSync(path.join(assetsDest, 'icon.ico'), wrapPngAsIco(pngBuf, width, height));
}

// ───────────── 1. RONA-AI dist 복사 ─────────────

if (!existsSync(path.join(ronaAiDist, 'index.html'))) {
  console.error(
    `RONA-AI 빌드 산출물을 찾을 수 없습니다: ${ronaAiDist}\n먼저 ../RONA-AI 에서 npm run build 를 실행해 주세요.`
  );
  process.exit(1);
}

rmSync(dest, { recursive: true, force: true });
mkdirSync(dest, { recursive: true });
cpSync(ronaAiDist, dest, { recursive: true });
syncAppIcons();

// ───────────── 2. 4대 미니앱 번들 패키징 ─────────────

const MINI_APPS = [
  { repo: 'rona-mod-lana', id: 'rona-mod-lana', slot: 'lana' },
  { repo: 'rona-mod-media', id: 'rona-mod-media', slot: 'media-player' },
  { repo: 'rona-mod-game', id: 'rona-mod-game', slot: 'game-player' },
  { repo: 'rona-mod-encoding', id: 'rona-mod-encoding', slot: 'encoding-fix' },
];

mkdirSync(modulesDest, { recursive: true });
const catalogModules = [];

for (const mod of MINI_APPS) {
  const modRoot = path.join(workspace, mod.repo);
  const modDist = path.join(modRoot, 'dist');
  const manifestPath = path.join(modRoot, 'manifest.json');
  if (!existsSync(path.join(modDist, 'index.html'))) {
    console.warn(`[sync-desktop-ui] 건너뜀 (dist 없음): ${mod.repo}`);
    continue;
  }
  const entries = collectFilesRecursively(modDist);
  let manifest = { id: mod.id, name: mod.id, version: '1.0.0', mode: 'slot-override', slot: mod.slot, entry: 'index.html' };
  if (existsSync(manifestPath)) {
    const rawManifest = readFileSync(manifestPath);
    try {
      manifest = JSON.parse(rawManifest.toString('utf8'));
    } catch {
      /* 기본 매니페스트 유지 */
    }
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
    manifest,
  });
}

const ronaDistStat = statSync(path.join(ronaAiDist, 'index.html'));
writeFileSync(
  path.join(modulesDest, 'catalog.json'),
  JSON.stringify(
    {
      schemaVersion: 1,
      syncedAt: new Date().toISOString(),
      sourceMtimeMs: Math.round(ronaDistStat.mtimeMs),
      modules: catalogModules,
    },
    null,
    2
  ),
  'utf8'
);

console.log(
  `[sync-desktop-ui] RONA-AI 및 미니앱 ${catalogModules.length}개 동기화 완료: ${dest} (${catalogModules
    .map((m) => `${m.name} v${m.version}`)
    .join(', ')})`
);
