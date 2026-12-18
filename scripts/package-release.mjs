// 배포 폴더(release/rona-pc-server-vX.Y.Z)를 만들고 zip 으로 묶습니다.
//   node scripts/package-release.mjs [--with-runtime]
import { execFileSync } from 'node:child_process';
import { cpSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const withRuntime = process.argv.includes('--with-runtime');
const pkg = JSON.parse(readFileSync(path.join(root, 'package.json'), 'utf8'));
const name = `rona-pc-server-v${pkg.version}${withRuntime ? '-win-cuda-bundle' : ''}`;
const outDir = path.join(root, 'release');
const stage = path.join(outDir, name);

if (!existsSync(path.join(root, 'dist', 'server.mjs'))) {
  console.error('dist/server.mjs 가 없습니다. npm run build 를 먼저 실행해 주세요.');
  process.exit(1);
}
rmSync(stage, { recursive: true, force: true });
mkdirSync(stage, { recursive: true });
for (const item of ['dist', 'public', 'scripts', 'start.bat', 'start.sh', 'README.md']) {
  const from = path.join(root, item);
  if (existsSync(from)) cpSync(from, path.join(stage, item), { recursive: true });
}
writeFileSync(
  path.join(stage, 'package.json'),
  JSON.stringify({ name: pkg.name, version: pkg.version, private: true, type: 'module', scripts: { start: 'node dist/server.mjs', 'runtime:setup': 'node scripts/bundle-runtime.mjs' } }, null, 2)
);
if (withRuntime) {
  const rt = path.join(root, 'runtime');
  if (!existsSync(path.join(rt, 'manifest.json'))) {
    console.error('runtime/manifest.json 이 없습니다. node scripts/bundle-runtime.mjs 를 먼저 실행해 주세요.');
    process.exit(1);
  }
  cpSync(rt, path.join(stage, 'runtime'), { recursive: true });
}

const zip = path.join(outDir, `${name}.zip`);
rmSync(zip, { force: true });
if (process.platform === 'win32') {
  execFileSync('tar', ['-a', '-c', '-f', zip, '-C', outDir, name], { stdio: 'inherit' });
} else {
  execFileSync('zip', ['-r', '-q', zip, name], { cwd: outDir, stdio: 'inherit' });
}
console.log(`패키지 생성: ${zip}`);
