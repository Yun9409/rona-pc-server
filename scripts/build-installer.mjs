// Windows Setup.exe 인스톨러(Inno Setup 6)와 SHA256 체크섬 파일을 생성합니다.
//   node scripts/build-installer.mjs
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const pkg = JSON.parse(readFileSync(path.join(root, 'package.json'), 'utf8'));
const version = String(pkg.version || '1.0.0');
const releaseDir = path.join(root, 'release');
const stageDir = path.join(releaseDir, `rona-pc-server-v${version}`);
const issPath = path.join(root, 'installer', 'rona-pc-server.iss');
const baseName = `RONA-PC-Server-Setup-${version}`;
const setupPath = path.join(releaseDir, `${baseName}.exe`);
const shaPath = `${setupPath}.sha256`;

if (process.platform !== 'win32') {
  console.error('Windows Setup.exe 인스톨러는 Windows 환경에서만 빌드할 수 있습니다.');
  process.exit(1);
}

if (!existsSync(path.join(root, 'dist', 'server.mjs'))) {
  console.error('dist/server.mjs 가 없습니다. npm run build 를 먼저 실행해 주세요.');
  process.exit(1);
}

// 최신 빌드 산출물로 스테이징 폴더를 항상 새로 생성합니다.
execFileSync(process.execPath, [path.join(root, 'scripts', 'package-release.mjs')], {
  cwd: root,
  stdio: 'inherit',
});

function findIscc() {
  const candidates = [
    process.env.ISCC_PATH,
    'C:\\Program Files (x86)\\Inno Setup 6\\ISCC.exe',
    'C:\\Program Files\\Inno Setup 6\\ISCC.exe',
    process.env.LOCALAPPDATA ? path.join(process.env.LOCALAPPDATA, 'Programs', 'Inno Setup 6', 'ISCC.exe') : '',
  ].filter(Boolean);
  for (const c of candidates) {
    if (existsSync(c)) return c;
  }
  try {
    const out = execFileSync('where', ['ISCC.exe'], { encoding: 'utf8', windowsHide: true }).trim();
    const first = out.split(/\r?\n/)[0]?.trim();
    if (first && existsSync(first)) return first;
  } catch {
    /* PATH에 없음 */
  }
  return '';
}

const iscc = findIscc();
if (!iscc) {
  console.error(
    'Inno Setup 6(ISCC.exe)을 찾을 수 없습니다. Inno Setup 6을 설치하거나 ISCC_PATH 환경변수를 지정해 주세요.'
  );
  process.exit(1);
}

mkdirSync(releaseDir, { recursive: true });
rmSync(setupPath, { force: true });
rmSync(shaPath, { force: true });

execFileSync(
  iscc,
  [
    `/DAppVersion=${version}`,
    `/DStageDir=${stageDir}`,
    `/DOutputDir=${releaseDir}`,
    `/DOutputBaseName=${baseName}`,
    issPath,
  ],
  { cwd: root, stdio: 'inherit' }
);

if (!existsSync(setupPath)) {
  console.error(`인스톨러 파일이 생성되지 않았습니다: ${setupPath}`);
  process.exit(1);
}

const hash = createHash('sha256').update(readFileSync(setupPath)).digest('hex');
writeFileSync(shaPath, `${hash}  ${path.basename(setupPath)}\n`, 'utf8');

console.log(`인스톨러 생성: ${setupPath}`);
console.log(`SHA256 체크섬: ${shaPath} (${hash})`);
