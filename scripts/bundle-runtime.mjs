// 런타임(llama-server · sd-server · CUDA DLL)을 내려받아 SHA256 검증 후 runtime/ 에 보관합니다.
//   node scripts/bundle-runtime.mjs [--backend=cuda|vulkan|cpu] [--dir=runtime] [--force] [--dry-run]
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const args = Object.fromEntries(
  process.argv.slice(2).map((a) => {
    const [k, v] = a.replace(/^--/, '').split('=');
    return [k, v === undefined ? true : v];
  })
);

const lib = await import(pathToFileURL(path.join(root, 'dist', 'lib.mjs')).href);

let backend = args.backend;
if (!backend || backend === 'auto') {
  const gpu = await lib.detectGpu();
  backend = gpu.backend === 'cuda' ? 'cuda' : gpu.backend === 'cpu' ? 'cpu' : 'vulkan';
  console.log(`감지된 GPU: ${gpu.deviceName} (${gpu.backend}) → ${backend} 런타임을 사용합니다.`);
}
const runtimeDir = path.resolve(root, typeof args.dir === 'string' ? args.dir : 'runtime');

if (args['dry-run']) {
  const get = async (url) => {
    const res = await fetch(url, { headers: { 'User-Agent': 'rona-pc-server', Accept: 'application/vnd.github+json' } });
    if (!res.ok) throw new Error(`GitHub 응답 오류 ${res.status}: ${url}`);
    return res.json();
  };
  const [llamaRels, sdRels] = await Promise.all([
    get('https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=12'),
    get('https://api.github.com/repos/leejet/stable-diffusion.cpp/releases?per_page=12'),
  ]);
  const picks = [...lib.pickLlamaAssets(llamaRels, backend), ...lib.pickSdAssets(sdRels, backend)];
  if (picks.length === 0) {
    console.error('내려받을 자산을 찾지 못했습니다.');
    process.exit(1);
  }
  let ok = true;
  for (const p of picks) {
    const digest = (p.asset.digest || '').replace(/^sha256:/i, '');
    const mb = (p.asset.size / 1048576).toFixed(0);
    console.log(`${p.repo.padEnd(5)} ${p.tag.padEnd(16)} ${p.asset.name} (${mb}MB) sha256=${digest ? digest.slice(0, 16) + '…' : '없음'}`);
    if (!digest) ok = false;
  }
  if (!ok) {
    console.error('SHA256 정보가 없는 자산이 있어 설치를 진행할 수 없습니다.');
    process.exit(1);
  }
  console.log('자산 확인 완료 (dry-run: 내려받지 않았습니다).');
  process.exit(0);
}

let lastPct = -1;
const timer = setInterval(() => {
  const s = lib.installState;
  if (s.running && s.percent !== lastPct) {
    lastPct = s.percent;
    console.log(`[${String(s.percent).padStart(3)}%] ${s.message}`);
  }
}, 1000);
try {
  const manifest = await lib.ensureRuntimeBinaries(runtimeDir, backend, { force: Boolean(args.force) });
  clearInterval(timer);
  console.log(`완료: ${runtimeDir}`);
  console.log(JSON.stringify(manifest, null, 2));
} catch (err) {
  clearInterval(timer);
  console.error(`실패: ${err instanceof Error ? err.message : err}`);
  process.exit(1);
}
