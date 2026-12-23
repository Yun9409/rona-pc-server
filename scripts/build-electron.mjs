import { build } from 'esbuild';
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, statSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const outDir = path.join(root, 'dist-electron');
mkdirSync(outDir, { recursive: true });

// ../RONA-AI/dist 가 존재하고 public/desktop 이 없거나 오래되었으면 자동 동기화합니다.
const ronaAiIndex = path.join(root, '..', 'RONA-AI', 'dist', 'index.html');
const desktopIndex = path.join(root, 'public', 'desktop', 'index.html');
const shouldSyncUi =
  existsSync(ronaAiIndex) &&
  (!existsSync(desktopIndex) || statSync(ronaAiIndex).mtimeMs > statSync(desktopIndex).mtimeMs);

if (shouldSyncUi) {
  execFileSync(process.execPath, [path.join(root, 'scripts', 'sync-desktop-ui.mjs')], {
    cwd: root,
    stdio: 'inherit',
  });
}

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
