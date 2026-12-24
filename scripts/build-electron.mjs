import { build } from 'esbuild';
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const outDir = path.join(root, 'dist-electron');
mkdirSync(outDir, { recursive: true });

// ../RONA-AI/dist 가 존재하고 public/desktop (또는 /risu/) 이 없거나 오래되었으면 자동 동기화합니다.
const ronaAiIndex = path.join(root, '..', 'RONA-AI', 'dist', 'index.html');
const desktopDir = path.join(root, 'public', 'desktop');
const desktopIndex = path.join(desktopDir, 'index.html');
const desktopRisuIndex = path.join(desktopDir, 'risu', 'index.html');
const desktopRisuBridge = path.join(desktopDir, 'risu', 'kora-risu-bridge.js');
const shouldSyncUi =
  existsSync(ronaAiIndex) &&
  (!existsSync(desktopIndex) ||
    !existsSync(desktopRisuIndex) ||
    statSync(ronaAiIndex).mtimeMs > statSync(desktopIndex).mtimeMs);

if (shouldSyncUi) {
  execFileSync(process.execPath, [path.join(root, 'scripts', 'sync-desktop-ui.mjs')], {
    cwd: root,
    stdio: 'inherit',
  });
}

if (existsSync(desktopIndex)) {
  if (!existsSync(desktopRisuIndex) || !existsSync(desktopRisuBridge)) {
    throw new Error(
      `RONA Desktop 웹 번들에 RisuAI(/risu/)가 누락되었습니다: ${desktopRisuIndex} (npm run sync:desktop-ui 를 실행해 주세요)`
    );
  }
}

function hashDesktopBundle(baseDir) {
  if (!existsSync(baseDir)) return '';
  const files = [];
  const walk = (dir, prefix = '') => {
    for (const ent of readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, ent.name);
      const rel = prefix ? `${prefix}/${ent.name}` : ent.name;
      if (ent.isDirectory()) {
        walk(full, rel);
      } else if (ent.isFile() && ent.name !== 'desktop-build-meta.json') {
        files.push({ rel, full });
      }
    }
  };
  walk(baseDir);
  files.sort((a, b) => a.rel.localeCompare(b.rel));
  const hash = createHash('sha256');
  for (const f of files) {
    hash.update(f.rel);
    hash.update('\0');
    hash.update(readFileSync(f.full));
  }
  return hash.digest('hex');
}

const pkgJson = JSON.parse(readFileSync(path.join(root, 'package.json'), 'utf8'));
const buildMeta = {
  appVersion: String(pkgJson.version || '1.0.0'),
  builtAt: new Date().toISOString(),
  releaseTag: 'desktop-latest',
  webBundleSha256: hashDesktopBundle(desktopDir),
};
const buildMetaJson = JSON.stringify(buildMeta, null, 2);
if (existsSync(desktopDir)) {
  writeFileSync(path.join(desktopDir, 'desktop-build-meta.json'), buildMetaJson, 'utf8');
  mkdirSync(path.join(desktopDir, 'desktop-ui'), { recursive: true });
  writeFileSync(path.join(desktopDir, 'desktop-ui', 'desktop-build-meta.json'), buildMetaJson, 'utf8');
}
mkdirSync(path.join(outDir, 'desktop-ui'), { recursive: true });
writeFileSync(path.join(outDir, 'desktop-ui', 'desktop-build-meta.json'), buildMetaJson, 'utf8');

const common = {
  bundle: true,
  platform: 'node',
  format: 'cjs',
  target: 'node20',
  external: ['electron'],
  logLevel: 'info',
};

await build({
  ...common,
  entryPoints: [path.join(root, 'electron', 'main.ts')],
  outfile: path.join(outDir, 'main.cjs'),
});

await build({
  ...common,
  entryPoints: [path.join(root, 'electron', 'preload.ts')],
  outfile: path.join(outDir, 'preload.cjs'),
});
