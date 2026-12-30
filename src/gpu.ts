import { execFile } from 'node:child_process';
import os from 'node:os';
import { defaultLlmPreset, defaultSdPreset } from './config';
import type { CpuInfo, GpuInfo, LlmPreset, SdPreset } from './types';

function run(cmd: string, args: string[], timeoutMs = 6000): Promise<{ ok: boolean; stdout: string; stderr: string }> {
  return new Promise((resolve) => {
    try {
      execFile(cmd, args, { timeout: timeoutMs, windowsHide: true, maxBuffer: 4 * 1024 * 1024 }, (err, stdout, stderr) => {
        resolve({ ok: !err, stdout: String(stdout || ''), stderr: String(stderr || '') });
      });
    } catch {
      resolve({ ok: false, stdout: '', stderr: '' });
    }
  });
}

function smFromCompute(cap: string): string {
  const m = cap.trim().match(/^(\d+)\.(\d+)$/);
  return m ? `sm_${m[1]}${m[2]}` : '';
}

export function parseNvidiaSmiCsv(text: string): GpuInfo | null {
  const line = text
    .split(/\r?\n/)
    .map((l) => l.trim())
    .find(Boolean);
  if (!line) return null;
  const parts = line.split(',').map((p) => p.trim());
  if (parts.length < 4) return null;
  const [name, total, free, used, driver = '', cap = ''] = parts;
  const totalMb = Number(total);
  if (!name || !Number.isFinite(totalMb)) return null;
  return {
    backend: 'cuda',
    deviceName: name,
    vramTotalMb: Math.round(totalMb),
    vramFreeMb: Math.round(Number(free) || 0),
    vramUsedMb: Math.round(Number(used) || 0),
    driverVersion: driver,
    computeCap: cap,
    smArch: smFromCompute(cap),
    detectedBy: 'nvidia-smi',
  };
}

const NVIDIA_QUERY = 'name,memory.total,memory.free,memory.used,driver_version,compute_cap';

export async function detectGpu(): Promise<GpuInfo> {
  const nv = await run('nvidia-smi', [`--query-gpu=${NVIDIA_QUERY}`, '--format=csv,noheader,nounits']);
  if (nv.ok) {
    const parsed = parseNvidiaSmiCsv(nv.stdout);
    if (parsed) return parsed;
  }
  // compute_cap을 지원하지 않는 구형 드라이버 대응
  const nv2 = await run('nvidia-smi', ['--query-gpu=name,memory.total,memory.free,memory.used,driver_version', '--format=csv,noheader,nounits']);
  if (nv2.ok) {
    const parsed = parseNvidiaSmiCsv(nv2.stdout);
    if (parsed) return parsed;
  }

  const rocm = await run('rocm-smi', ['--showproductname', '--showmeminfo', 'vram', '--json']);
  if (rocm.ok && rocm.stdout.trim().startsWith('{')) {
    try {
      const json = JSON.parse(rocm.stdout) as Record<string, Record<string, string>>;
      const card = Object.values(json)[0] || {};
      const total = Number(card['VRAM Total Memory (B)'] || 0) / 1048576;
      const used = Number(card['VRAM Total Used Memory (B)'] || 0) / 1048576;
      return {
        backend: 'rocm',
        deviceName: card['Card Series'] || card['Card series'] || 'AMD GPU',
        vramTotalMb: Math.round(total),
        vramFreeMb: Math.max(0, Math.round(total - used)),
        vramUsedMb: Math.round(used),
        driverVersion: '',
        computeCap: '',
        smArch: '',
        detectedBy: 'rocm-smi',
      };
    } catch {
      /* 다음 단계로 */
    }
  }

  const vk = await run('vulkaninfo', ['--summary']);
  if (vk.ok) {
    const m = vk.stdout.match(/deviceName\s*=\s*(.+)/);
    if (m) {
      return {
        backend: 'vulkan',
        deviceName: m[1].trim(),
        vramTotalMb: 0,
        vramFreeMb: 0,
        vramUsedMb: 0,
        driverVersion: '',
        computeCap: '',
        smArch: '',
        detectedBy: 'vulkaninfo',
      };
    }
  }

  return {
    backend: 'cpu',
    deviceName: 'CPU',
    vramTotalMb: 0,
    vramFreeMb: 0,
    vramUsedMb: 0,
    driverVersion: '',
    computeCap: '',
    smArch: '',
    detectedBy: 'fallback',
  };
}

let cachedVramSnapshot: { gpu: GpuInfo; ts: number } | null = null;
const VRAM_REFRESH_TTL_MS = 3000;

/** 실행 중 VRAM 가용량만 다시 읽습니다. (3초 TTL 캐시로 과도한 nvidia-smi 호출 방지) */
export async function refreshVram(gpu: GpuInfo): Promise<GpuInfo> {
  if (gpu.backend !== 'cuda') return gpu;
  const now = Date.now();
  if (cachedVramSnapshot && now - cachedVramSnapshot.ts < VRAM_REFRESH_TTL_MS) {
    return {
      ...gpu,
      vramTotalMb: cachedVramSnapshot.gpu.vramTotalMb,
      vramFreeMb: cachedVramSnapshot.gpu.vramFreeMb,
      vramUsedMb: cachedVramSnapshot.gpu.vramUsedMb,
    };
  }
  const nv = await run('nvidia-smi', ['--query-gpu=memory.total,memory.free,memory.used', '--format=csv,noheader,nounits']);
  if (!nv.ok) return gpu;
  const line = nv.stdout.split(/\r?\n/).map((l) => l.trim()).find(Boolean);
  if (!line) return gpu;
  const [total, free, used] = line.split(',').map((p) => Number(p.trim()));
  if (!Number.isFinite(total)) return gpu;
  const next: GpuInfo = {
    ...gpu,
    vramTotalMb: Math.round(total),
    vramFreeMb: Math.round(free || 0),
    vramUsedMb: Math.round(used || 0),
  };
  cachedVramSnapshot = { gpu: next, ts: now };
  return next;
}

interface KnownHybridSpec {
  re: RegExp;
  p: number;
  e: number;
  /** AMD Zen 4c/5c처럼 P-코어와 동일 ISA·SIMD 폭을 갖는 컴팩트 코어 여부 */
  sameIsaCompact?: boolean;
}

const KNOWN_HYBRID: KnownHybridSpec[] = [
  // Intel Core Ultra 200H / 200HX / 200V / 200S (Arrow Lake · Lunar Lake — 구체적 접미사 우선)
  { re: /Ultra\s+9\s+285H\b/i, p: 6, e: 10 },
  { re: /Ultra\s+7\s+(?:265H|255H)\b/i, p: 6, e: 10 },
  { re: /Ultra\s+5\s+(?:235H|225H)\b/i, p: 4, e: 10 },
  { re: /Ultra\s+[579]\s+2\d{2}V\b/i, p: 4, e: 4 },
  { re: /Ultra\s+9\s+(?:285(?:K|KF|T|HX)?|275HX)\b/i, p: 8, e: 16 },
  { re: /Ultra\s+7\s+(?:265(?:K|KF|F|T|HX)?|255HX)\b/i, p: 8, e: 12 },
  { re: /Ultra\s+5\s+(?:245(?:K|KF|T|HX)?|235(?:T|HX)?)\b/i, p: 6, e: 8 },
  { re: /Ultra\s+5\s+225(?:F|T)?\b/i, p: 6, e: 4 },
  // Intel Core Ultra 100H (Meteor Lake)
  { re: /Ultra\s+9\s+185H\b/i, p: 6, e: 10 },
  { re: /Ultra\s+7\s+(?:165H|155H)\b/i, p: 6, e: 10 },
  { re: /Ultra\s+5\s+(?:135H|125H)\b/i, p: 4, e: 10 },
  // Intel 12~14세대 하이브리드
  { re: /i9-1\d{3}0H(?!X)/i, p: 6, e: 8 },
  { re: /i7-1\d{3}0H(?!X)/i, p: 6, e: 8 },
  { re: /i5-1\d{3}0H(?!X)/i, p: 4, e: 8 },
  { re: /i9-1\d{3}0(?:HX|KS|KF|K|F)?\b/i, p: 8, e: 16 },
  { re: /i7-14700(?:KF|K|F|T)?\b/i, p: 8, e: 12 },
  { re: /i7-13700(?:KF|K|F|T)?\b/i, p: 8, e: 8 },
  { re: /i5-14600(?:KF|K|T)?\b/i, p: 6, e: 8 },
  { re: /i5-13600(?:KF|K|T)?\b/i, p: 6, e: 8 },
  { re: /i5-1[34]500\b/i, p: 6, e: 8 },
  { re: /i5-1[34]400F?\b/i, p: 6, e: 4 },
  // AMD Ryzen 비대칭 하이브리드 (Strix Point · Krackan Point · Phoenix 2: Zen 5+5c / Zen 4+4c)
  { re: /Ryzen\s+AI\s+9\s+HX\s+(?:PRO\s+)?37[05]\b/i, p: 4, e: 8, sameIsaCompact: true },
  { re: /Ryzen\s+AI\s+9\s+(?:PRO\s+)?365\b/i, p: 4, e: 6, sameIsaCompact: true },
  { re: /Ryzen\s+AI\s+7\s+(?:PRO\s+)?350\b/i, p: 4, e: 4, sameIsaCompact: true },
  { re: /Ryzen\s+AI\s+5\s+(?:PRO\s+)?340\b/i, p: 3, e: 3, sameIsaCompact: true },
  { re: /Ryzen\s+5\s+(?:8500GE?|8540U|7545U)\b/i, p: 2, e: 4, sameIsaCompact: true },
  { re: /Ryzen\s+3\s+(?:8300GE?|7440U)\b/i, p: 1, e: 3, sameIsaCompact: true },
];

export function detectCpu(override?: { model?: string; logicalCores?: number; totalRamMb?: number }): CpuInfo {
  const cpus = override ? [] : os.cpus();
  const model = (override?.model ?? cpus[0]?.model ?? 'CPU').replace(/\s+/g, ' ').trim();
  const logical = Math.max(1, Math.round(override?.logicalCores ?? (cpus.length || 4)));
  const totalRamMb = Math.round(override?.totalRamMb ?? os.totalmem() / 1048576);
  const known = KNOWN_HYBRID.find((k) => k.re.test(model));
  if (known) {
    const recThreads = known.sameIsaCompact
      ? Math.min(logical, Math.max(known.p, known.p + Math.ceil(known.e / 2)))
      : Math.min(logical, known.p);
    const recThreadsBatch = known.sameIsaCompact
      ? Math.min(logical, known.p + known.e)
      : Math.min(logical, known.p + Math.floor(known.e / 2));
    return {
      model,
      logicalCores: logical,
      performanceCores: known.p,
      efficiencyCores: known.e,
      hybrid: true,
      recommendedThreads: Math.max(1, recThreads),
      recommendedThreadsBatch: Math.max(1, recThreadsBatch),
      totalRamMb,
    };
  }
  const arrowLakeGuess = /Core(?:\(TM\))?\s+Ultra\s+[579]\s+2\d{2}/i.test(model);
  if (arrowLakeGuess) {
    // Arrow Lake (Core Ultra 200S/200H/200V)은 HT가 없어 logical = P + E
    const p = Math.max(4, Math.min(logical, Math.round(logical * 0.4)));
    const e = Math.max(0, logical - p);
    return {
      model,
      logicalCores: logical,
      performanceCores: p,
      efficiencyCores: e,
      hybrid: true,
      recommendedThreads: p,
      recommendedThreadsBatch: Math.min(logical, p + Math.floor(e / 2)),
      totalRamMb,
    };
  }
  const hybridGuess = /Core(?:\(TM\))?\s+(?:i[3579]-1[2-9]\d{3}|Ultra)/i.test(model);
  if (hybridGuess) {
    const p = Math.max(4, Math.min(logical, Math.round(logical / 3)));
    const e = Math.max(0, logical - p * 2);
    return {
      model,
      logicalCores: logical,
      performanceCores: p,
      efficiencyCores: e,
      hybrid: true,
      recommendedThreads: p,
      recommendedThreadsBatch: Math.min(logical, p + Math.floor(e / 2)),
      totalRamMb,
    };
  }
  const amdHybridGuess = /Ryzen\s+AI\s+[579]\b/i.test(model);
  if (amdHybridGuess) {
    const physical = Math.max(2, Math.floor(logical / 2));
    const p = Math.max(2, Math.min(4, Math.floor(physical / 2)));
    const e = Math.max(0, physical - p);
    return {
      model,
      logicalCores: logical,
      performanceCores: p,
      efficiencyCores: e,
      hybrid: true,
      recommendedThreads: Math.min(logical, p + Math.ceil(e / 2)),
      recommendedThreadsBatch: Math.min(logical, physical),
      totalRamMb,
    };
  }
  const physical = Math.max(2, Math.floor(logical / 2));
  return {
    model,
    logicalCores: logical,
    performanceCores: physical,
    efficiencyCores: 0,
    hybrid: false,
    recommendedThreads: Math.min(logical, physical),
    recommendedThreadsBatch: Math.min(logical, Math.max(physical, logical - 2)),
    totalRamMb,
  };
}

/** 감지된 GPU VRAM/백엔드와 시스템 RAM 기준 권장 LLM 프리셋 */
export function recommendedLlmPreset(cpu: CpuInfo, gpu?: Pick<GpuInfo, 'backend' | 'vramTotalMb'>): LlmPreset {
  const vramMb = gpu && gpu.backend !== 'cpu' ? Math.max(0, Number(gpu.vramTotalMb) || 0) : 0;
  const isCpuOnly = !gpu || gpu.backend === 'cpu' || vramMb <= 0;
  const lowVram = isCpuOnly || vramMb < 6500;
  const highVram = !isCpuOnly && vramMb >= 15500;
  const ultraVram = !isCpuOnly && vramMb >= 19500;
  const midHighVram = !isCpuOnly && vramMb >= 10500 && vramMb < 15500;
  const ctxSize = highVram ? 16384 : midHighVram ? 12288 : lowVram ? 4096 : 8192;
  const fitCtx = highVram ? 8192 : lowVram ? 2048 : 4096;
  const batchSize = ultraVram ? 2048 : highVram ? 1024 : lowVram ? 256 : 512;
  const ubatchSize = highVram ? 512 : lowVram ? 128 : 256;
  return {
    ...defaultLlmPreset(),
    fit: 'on',
    fit_ctx: fitCtx,
    n_gpu_layers: isCpuOnly ? 0 : 'auto',
    flash_attn: isCpuOnly ? 'auto' : 'on',
    cache_type_k: 'q8_0',
    cache_type_v: 'q8_0',
    ctx_size: ctxSize,
    batch_size: batchSize,
    ubatch_size: ubatchSize,
    parallel: 1,
    kv_offload: !isCpuOnly,
    load_mode: 'mmap',
    jinja: true,
    threads: cpu.recommendedThreads,
    threads_batch: cpu.recommendedThreadsBatch,
  };
}

/** 감지된 GPU VRAM/백엔드 기준 권장 이미지 프리셋 */
export function recommendedSdPreset(
  cpu: CpuInfo,
  gpu?: Pick<GpuInfo, 'backend' | 'vramTotalMb'> & Partial<Pick<GpuInfo, 'vramFreeMb'>>,
  opts?: { estimatedModelBytes?: number; estimatedTextEncoderBytes?: number; logger?: (msg: string) => void }
): SdPreset {
  const vramMb = gpu && gpu.backend !== 'cpu' ? Math.max(0, Number(gpu.vramTotalMb) || 0) : 0;
  const freeVramMb =
    gpu && gpu.backend !== 'cpu' && typeof gpu.vramFreeMb === 'number' && Number.isFinite(gpu.vramFreeMb) && gpu.vramFreeMb > 0
      ? gpu.vramFreeMb
      : 0;
  const isCpuOnly = !gpu || gpu.backend === 'cpu' || vramMb <= 0;
  const lowVram = isCpuOnly || vramMb < 6500;
  const highVram = !isCpuOnly && vramMb >= 15500;
  const midHighVram = !isCpuOnly && vramMb >= 10500 && vramMb < 15500;
  const estModelMb =
    typeof opts?.estimatedModelBytes === 'number' && Number.isFinite(opts.estimatedModelBytes) && opts.estimatedModelBytes > 0
      ? opts.estimatedModelBytes / (1024 * 1024)
      : 0;
  const estTeMb =
    typeof opts?.estimatedTextEncoderBytes === 'number' &&
    Number.isFinite(opts.estimatedTextEncoderBytes) &&
    opts.estimatedTextEncoderBytes > 0
      ? opts.estimatedTextEncoderBytes / (1024 * 1024)
      : 0;
  const midHighNeedsOffload =
    midHighVram &&
    ((estModelMb > 0 && estModelMb > vramMb * 0.65) || (freeVramMb > 0 && freeVramMb < 8500));
  const gpuCanKeepTeAndVae = highVram || (midHighVram && !midHighNeedsOffload);

  // 8GB+ GPU(vramTotalMb >= 6500)에서 DGL 순차 실행 시 여유 VRAM이 텍스트 인코더와 Windows CUDA 안전 마진을 수용할 수 있으면 GPU 우선
  const osReserveMb = gpu?.backend === 'cuda' && process.platform === 'win32' ? 1024 : 768;
  const effectiveFreeVramMb = freeVramMb > 0 ? freeVramMb : Math.max(0, vramMb - osReserveMb);
  const teSafetyMarginMb = 2048;
  const is8gbClassGpu = !isCpuOnly && vramMb >= 6500 && vramMb < 10500;
  let clipOnCpu: boolean;
  if (lowVram) {
    clipOnCpu = true;
  } else if (estTeMb > 0) {
    clipOnCpu = estTeMb + teSafetyMarginMb > effectiveFreeVramMb;
  } else if (gpuCanKeepTeAndVae) {
    clipOnCpu = false;
  } else if (midHighVram) {
    clipOnCpu = midHighNeedsOffload;
  } else {
    // 8GB급 GPU(6500~10499MB): DGL 순차 실행 기준 여유 VRAM이 충분하면 GPU 실행 우선, 실제 부족 시에만 CPU 폴백
    clipOnCpu = freeVramMb > 0 ? freeVramMb < 5500 : effectiveFreeVramMb < 5500;
  }

  if (is8gbClassGpu && clipOnCpu) {
    const diagLine =
      `[SD-VRAM-DIAG] 8GB GPU auto-switched te=cpu ` +
      `(effectiveFreeVramMb=${Math.round(effectiveFreeVramMb)}, teMb=${Math.round(estTeMb)}, teSafetyMarginMb=${teSafetyMarginMb}, vramTotalMb=${Math.round(vramMb)})`;
    if (opts?.logger) {
      opts.logger(diagLine);
    } else {
      console.warn(diagLine);
    }
  }

  return {
    ...defaultSdPreset(),
    flash_attn: !isCpuOnly,
    attn_type: isCpuOnly ? 'off' : 'sage',
    offload_to_cpu: lowVram,
    clip_on_cpu: clipOnCpu,
    vae_on_cpu: lowVram,
    vae_tiling: !gpuCanKeepTeAndVae,
    vae_tile_size: lowVram ? 256 : 512,
    threads: cpu.recommendedThreads,
  };
}

/** 8GB VRAM 기준 권장 LLM 프리셋 (하위 호환용 별칭) */
export function recommendedLlmPreset8gb(cpu: CpuInfo): LlmPreset {
  return recommendedLlmPreset(cpu, { backend: 'cuda', vramTotalMb: 8192 });
}

/** 8GB VRAM 기준 권장 이미지 프리셋 (하위 호환용 별칭) */
export function recommendedSdPreset8gb(cpu: CpuInfo): SdPreset {
  return recommendedSdPreset(cpu, { backend: 'cuda', vramTotalMb: 8192 });
}
