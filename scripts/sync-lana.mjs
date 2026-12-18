// 라나 빌드 산출물(dist)을 public/lana 로 복사합니다.
//   node scripts/sync-lana.mjs [라나 dist 경로]
import { cpSync, existsSync, mkdirSync, readFileSync, rmSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const src = path.resolve(process.argv[2] || path.join(root, '..', 'rona-mod-lana', 'dist'));
const dest = path.join(root, 'public', 'lana');

if (!existsSync(path.join(src, 'index.html'))) {
  console.error(`라나 빌드 산출물을 찾을 수 없습니다: ${src}\nrona-mod-lana 에서 npm run build 를 먼저 실행해 주세요.`);
  process.exit(1);
}
rmSync(dest, { recursive: true, force: true });
mkdirSync(dest, { recursive: true });
cpSync(src, dest, { recursive: true });

let version = '';
const manifestSrc = path.join(src, '..', 'manifest.json');
try {
  const manifest = JSON.parse(readFileSync(manifestSrc, 'utf8'));
  version = manifest.version || '';
  cpSync(manifestSrc, path.join(dest, 'manifest.json'));
} catch {
  /* 매니페스트가 없어도 계속 진행 */
}
console.log(`라나 ${version ? `v${version} ` : ''}빌드를 복사했습니다: ${dest}`);
