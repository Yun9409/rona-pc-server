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

const KNOWN_HYBRID: Array<{ re: RegExp; p: number; e: number }> = [
  { re: /i9-1\d{3}0H(?!X)/i, p: 6, e: 8 },
  { re: /i7-1\d{3}0H(?!X)/i, p: 6, e: 8 },
  { re: /i5-1\d{3}0H(?!X)/i, p: 4, e: 8 },
  { re: /i9-1\d{3}0(HX|K)/i, p: 8, e: 16 },
  { re: /i7-14700K/i, p: 8, e: 12 },
  { re: /i7-13700K/i, p: 8, e: 8 },
  { re: /i5-13600K/i, p: 6, e: 8 },
  { re: /Ultra 9 185H/i, p: 6, e: 10 },
  { re: /Ultra 7 155H/i, p: 6, e: 10 },
];

export function detectCpu(): CpuInfo {
  const cpus = os.cpus();
  const model = (cpus[0]?.model || 'CPU').replace(/\s+/g, ' ').trim();
  const logical = cpus.length || 4;
  const totalRamMb = Math.round(os.totalmem() / 1048576);
  const known = KNOWN_HYBRID.find((k) => k.re.test(model));
  if (known) {
    return {
      model,
      logicalCores: logical,
      performanceCores: known.p,
      efficiencyCores: known.e,
      hybrid: true,
      recommendedThreads: known.p,
      recommendedThreadsBatch: known.p + Math.floor(known.e / 2),
      totalRamMb,
    };
  }
  const hybridGuess = /Core\(TM\)\s+(i[3579]-1[2-9]\d{3}|Ultra)/i.test(model);
  if (hybridGuess) {
    const p = Math.max(4, Math.round(logical / 3));
    const e = Math.max(0, logical - p * 2);
    return {
      model,
      logicalCores: logical,
      performanceCores: p,
      efficiencyCores: e,
      hybrid: true,
      recommendedThreads: p,
      recommendedThreadsBatch: p + Math.floor(e / 2),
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
    recommendedThreads: physical,
    recommendedThreadsBatch: Math.max(4, logical - 2),
    totalRamMb,
  };
}

/** 감지된 GPU VRAM/백엔드와 시스템 RAM 기준 권장 LLM 프리셋 */
export function recommendedLlmPreset(cpu: CpuInfo, gpu?: Pick<GpuInfo, 'backend' | 'vramTotalMb'>): LlmPreset {
  const vramMb = gpu && gpu.backend !== 'cpu' ? Math.max(0, Number(gpu.vramTotalMb) || 0) : 0;
  const isCpuOnly = !gpu || gpu.backend === 'cpu' || vramMb <= 0;
  const lowVram = isCpuOnly || vramMb < 6500;
  const highVram = !isCpuOnly && vramMb >= 15500;
  const midHighVram = !isCpuOnly && vramMb >= 10500 && vramMb < 15500;
  const ctxSize = highVram ? 16384 : midHighVram ? 12288 : lowVram ? 4096 : 8192;
  const fitCtx = highVram ? 8192 : lowVram ? 2048 : 4096;
  return {
    ...defaultLlmPreset(),
    fit: 'on',
    fit_ctx: fitCtx,
    n_gpu_layers: isCpuOnly ? 0 : 'auto',
    flash_attn: isCpuOnly ? 'auto' : 'on',
    cache_type_k: highVram ? 'f16' : 'q8_0',
    cache_type_v: highVram ? 'f16' : 'q8_0',
    ctx_size: ctxSize,
    batch_size: lowVram ? 256 : 512,
    ubatch_size: lowVram ? 128 : 256,
    parallel: 1,
    kv_offload: !isCpuOnly,
    load_mode: 'mmap',
    jinja: true,
    threads: cpu.recommendedThreads,
    threads_batch: cpu.recommendedThreadsBatch,
  };
}

/** 감지된 GPU VRAM/백엔드 기준 권장 이미지 프리셋 */
export function recommendedSdPreset(cpu: CpuInfo, gpu?: Pick<GpuInfo, 'backend' | 'vramTotalMb'>): SdPreset {
  const vramMb = gpu && gpu.backend !== 'cpu' ? Math.max(0, Number(gpu.vramTotalMb) || 0) : 0;
  const isCpuOnly = !gpu || gpu.backend === 'cpu' || vramMb <= 0;
  const lowVram = isCpuOnly || vramMb < 6500;
  const highVram = !isCpuOnly && vramMb >= 15500;
  const midHighVram = !isCpuOnly && vramMb >= 10500 && vramMb < 15500;
  return {
    ...defaultSdPreset(),
    flash_attn: !isCpuOnly,
    attn_type: isCpuOnly ? 'off' : 'sage',
    offload_to_cpu: !highVram && !midHighVram,
    clip_on_cpu: !highVram,
    vae_on_cpu: lowVram,
    vae_tiling: !highVram,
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
