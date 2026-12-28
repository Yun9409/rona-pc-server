import { createHash } from 'node:crypto';
import { existsSync, readdirSync, realpathSync, statSync } from 'node:fs';
import path from 'node:path';
import { normalizeFsPath } from './config';
import { inspectGgufMoeMetadata } from './ggufMeta';
import { getOntologyCatalog, matchModelOntology } from './ontology/matcher';
import type { ModelCatalog, ModelCategory, ModelEntry, PublicModelEntry, ServerConfig, VideoModelBundleInfo } from './types';

const ALL_EXTS = new Set(['.gguf', '.safetensors', '.ckpt', '.pt', '.pth']);
const GGUF_ONLY: ModelCategory[] = ['llm', 'draft_mtp'];
const MAX_DEPTH = 6;
const MAX_FILES = 20000;
export const MODEL_SCAN_CACHE_TTL_MS = 30_000;

interface ModelScanCacheEntry {
  key: string;
  cachedAt: number;
  catalog: ModelCatalog;
}

let modelScanCache: ModelScanCacheEntry | null = null;
let modelScanExecutionCount = 0;

function buildModelScanCacheKey(config: ServerConfig): string {
  const norm = (p: string) => normalizeFsPath(p).toLowerCase();
  const normList = (arr?: string[]) => (arr ?? []).map(norm).filter(Boolean).join('|');
  return [
    norm(config.comfyui_models_root),
    normList(config.llm_dirs),
    normList(config.checkpoint_dirs),
    normList(config.diffusion_dirs),
    normList(config.lora_dirs),
    normList(config.vae_dirs),
    normList(config.text_encoder_dirs),
    normList(config.draft_mtp_dirs),
    normList(config.upscaler_dirs),
  ].join('::');
}

export function invalidateModelScanCache(): void {
  modelScanCache = null;
}

export function getModelScanCacheStats(): {
  hasEntry: boolean;
  cachedAt: number;
  scanCount: number;
} {
  return {
    hasEntry: modelScanCache !== null,
    cachedAt: modelScanCache?.cachedAt ?? 0,
    scanCount: modelScanExecutionCount,
  };
}

/**
 * 모델 폴더 스캔 결과를 메모리 캐시(기본 30초 TTL)로 재사용해
 * 디스크 및 OneDrive 경로의 반복 I/O를 억제합니다.
 */
export function getCachedModels(
  config: ServerConfig,
  opts: { ttlMs?: number; forceRefresh?: boolean; now?: number } = {}
): ModelCatalog {
  const ttlMs = typeof opts.ttlMs === 'number' && opts.ttlMs >= 0 ? opts.ttlMs : MODEL_SCAN_CACHE_TTL_MS;
  const now = typeof opts.now === 'number' ? opts.now : Date.now();
  const key = buildModelScanCacheKey(config);
  if (
    !opts.forceRefresh &&
    modelScanCache &&
    modelScanCache.key === key &&
    now - modelScanCache.cachedAt < ttlMs
  ) {
    return modelScanCache.catalog;
  }
  const fresh = scanModels(config);
  modelScanCache = { key, cachedAt: now, catalog: fresh };
  return fresh;
}

/** ComfyUI 표준 하위 폴더 → 서버 카테고리 */
const COMFY_SUBDIRS: Array<{ dir: string; category: ModelCategory }> = [
  { dir: 'checkpoints', category: 'checkpoints' },
  { dir: 'diffusion_models', category: 'diffusion_models' },
  { dir: 'unet', category: 'diffusion_models' },
  { dir: 'loras', category: 'loras' },
  { dir: 'vae', category: 'vae' },
  { dir: 'clip', category: 'text_encoders' },
  { dir: 'text_encoders', category: 'text_encoders' },
  { dir: 'tokenizers', category: 'text_encoders' },
  { dir: 'llm', category: 'llm' },
  { dir: 'LLM', category: 'llm' },
  { dir: 'draft_mtp', category: 'draft_mtp' },
  { dir: 'mtp', category: 'draft_mtp' },
  { dir: 'upscale_models', category: 'upscalers' },
  { dir: 'upscalers', category: 'upscalers' },
  { dir: 'esrgan', category: 'upscalers' },
];

function isAllowedModelFile(category: ModelCategory, filename: string, ext: string): boolean {
  if (ALL_EXTS.has(ext)) {
    return !(GGUF_ONLY.includes(category) && ext !== '.gguf');
  }
  if (category === 'text_encoders' && ext === '.json') {
    const lower = filename.toLowerCase();
    return lower.includes('tokenizer') && !lower.includes('tokenizer_config') && !lower.endsWith('.metadata.json');
  }
  return false;
}

interface ScanRoot {
  root: string;
  category: ModelCategory;
}

export function isSafeRelativePath(rel: string): boolean {
  if (typeof rel !== 'string' || rel.length === 0 || rel.length > 1024) return false;
  if (rel.includes('\0')) return false;
  const norm = rel.replace(/\\/g, '/');
  if (norm.startsWith('/') || /^[a-zA-Z]:/.test(norm)) return false;
  return !norm.split('/').some((seg) => seg === '..');
}

function isInside(root: string, target: string): boolean {
  const rel = path.relative(root, target);
  return rel !== '' && !rel.startsWith('..') && !path.isAbsolute(rel);
}

export function makeModelId(category: ModelCategory, realPath: string): string {
  const key = process.platform === 'win32' ? realPath.toLowerCase() : realPath;
  return `${category}:${createHash('sha256').update(key).digest('hex').slice(0, 12)}`;
}

function collectRoots(config: ServerConfig): { roots: ScanRoot[]; warnings: string[] } {
  const roots: ScanRoot[] = [];
  const warnings: string[] = [];
  const add = (dir: string, category: ModelCategory) => {
    const d = normalizeFsPath(dir);
    if (!d) return;
    roots.push({ root: d, category });
  };
  const comfy = normalizeFsPath(config.comfyui_models_root);
  if (comfy) {
    if (!existsSync(comfy)) {
      warnings.push(`공유 모델 루트 폴더를 찾을 수 없습니다: ${comfy}`);
    } else {
      for (const { dir, category } of COMFY_SUBDIRS) add(path.join(comfy, dir), category);
    }
  }
  config.llm_dirs.forEach((d) => add(d, 'llm'));
  config.checkpoint_dirs.forEach((d) => add(d, 'checkpoints'));
  config.diffusion_dirs.forEach((d) => add(d, 'diffusion_models'));
  config.lora_dirs.forEach((d) => add(d, 'loras'));
  config.vae_dirs.forEach((d) => add(d, 'vae'));
  config.text_encoder_dirs.forEach((d) => add(d, 'text_encoders'));
  config.draft_mtp_dirs.forEach((d) => add(d, 'draft_mtp'));
  (config.upscaler_dirs ?? []).forEach((d) => add(d, 'upscalers'));
  return { roots, warnings };
}

/** 파일을 복사하지 않고 폴더를 재귀 스캔합니다. */
export function scanModels(config: ServerConfig): ModelCatalog {
  modelScanExecutionCount += 1;
  const { roots, warnings } = collectRoots(config);
  const models: ModelEntry[] = [];
  const seen = new Set<string>();
  let fileCount = 0;

  for (const { root, category } of roots) {
    let realRoot: string;
    try {
      if (!existsSync(root) || !statSync(root).isDirectory()) continue;
      realRoot = realpathSync(root);
    } catch {
      warnings.push(`폴더를 읽을 수 없습니다: ${root}`);
      continue;
    }
    const visitedDirs = new Set<string>();

    const walk = (dir: string, depth: number) => {
      if (depth > MAX_DEPTH || fileCount > MAX_FILES) return;
      let realDir: string;
      try {
        realDir = realpathSync(dir);
      } catch {
        return;
      }
      if (realDir !== realRoot && !isInside(realRoot, realDir)) return;
      if (visitedDirs.has(realDir)) return;
      visitedDirs.add(realDir);
      let entries;
      try {
        entries = readdirSync(dir, { withFileTypes: true });
      } catch {
        return;
      }
      for (const ent of entries) {
        if (ent.name.startsWith('.') || ent.name === 'node_modules') continue;
        const full = path.join(dir, ent.name);
        if (ent.isDirectory() || ent.isSymbolicLink()) {
          let isDir = ent.isDirectory();
          if (ent.isSymbolicLink()) {
            try {
              isDir = statSync(full).isDirectory();
            } catch {
              continue;
            }
          }
          if (isDir) {
            walk(full, depth + 1);
            continue;
          }
        }
        const ext = path.extname(ent.name).toLowerCase();
        if (!isAllowedModelFile(category, ent.name, ext)) continue;
        let real: string;
        try {
          real = realpathSync(full);
        } catch {
          continue;
        }
        if (!isInside(realRoot, real)) continue; // 루트 밖으로 나가는 심볼릭 링크 차단
        let st;
        try {
          st = statSync(real);
        } catch {
          continue;
        }
        if (!st.isFile()) continue;
        const realKey = process.platform === 'win32' ? real.toLowerCase() : real;
        if (category === 'llm' && seen.has(`llm|${realKey}`)) continue;
        const gguf = category === 'llm' && ext === '.gguf' ? inspectGgufMoeMetadata(real, ent.name) : undefined;
        const finalCategory: ModelCategory =
          category === 'llm' && gguf?.isDraftOrMtpCompanion === true ? 'draft_mtp' : category;
        const key = `${finalCategory}|${realKey}`;
        if (seen.has(key)) continue;
        seen.add(key);
        fileCount += 1;
        const relativePath = path.relative(realRoot, path.join(realDir, ent.name)).replace(/\\/g, '/');
        const baseEntry = {
          id: makeModelId(finalCategory, real),
          filename: ent.name,
          displayName: path.basename(ent.name, ext),
          category: finalCategory,
          relativePath,
          sizeBytes: st.size,
          modifiedAt: Math.round(st.mtimeMs),
          absolutePath: real,
          rootPath: realRoot,
        };
        models.push({
          ...baseEntry,
          ...(gguf ? { gguf } : {}),
          ontology: matchModelOntology(baseEntry),
        });
      }
    };
    walk(root, 0);
  }

  models.sort((a, b) => a.category.localeCompare(b.category) || a.displayName.localeCompare(b.displayName));
  const catalog: ModelCatalog = { scannedAt: Date.now(), models, warnings };
  modelScanCache = {
    key: buildModelScanCacheKey(config),
    cachedAt: catalog.scannedAt,
    catalog,
  };
  return catalog;
}

export function toPublic(entry: ModelEntry): PublicModelEntry {
  const { absolutePath: _abs, rootPath: _root, ...rest } = entry;
  return rest;
}

export function publicCatalog(catalog: ModelCatalog): {
  scannedAt: number;
  warnings: string[];
  counts: Record<string, number>;
  ontologyVersion: string;
  models: PublicModelEntry[];
} {
  const counts: Record<string, number> = {};
  for (const m of catalog.models) counts[m.category] = (counts[m.category] || 0) + 1;
  return {
    scannedAt: catalog.scannedAt,
    warnings: catalog.warnings,
    counts,
    ontologyVersion: getOntologyCatalog().schemaVersion,
    models: catalog.models.map(toPublic),
  };
}

/**
 * 모델 참조(id / 상대경로 / 파일명 / 표시명)를 스캔된 목록 안에서만 찾습니다.
 * 임의 경로는 절대 받아들이지 않습니다.
 */
export function resolveModelRef(
  catalog: ModelCatalog,
  ref: string | undefined | null,
  categories: ModelCategory[]
): ModelEntry | null {
  if (!ref || typeof ref !== 'string') return null;
  const value = ref.trim();
  if (!value || value.includes('\0')) return null;
  const pool = catalog.models.filter((m) => categories.includes(m.category));
  const byId = pool.find((m) => m.id === value);
  if (byId) return byId;
  const stripExt = (p: string) => p.replace(/\.[^/.]+$/, '');
  if (!isSafeRelativePath(value)) {
    const rawNorm = value.replace(/\\/g, '/').replace(/\/+/g, '/').replace(/\/+$/, '');
    const segments = rawNorm.split('/');
    const isAbsoluteRef = rawNorm.startsWith('/') || /^[a-zA-Z]:\//.test(rawNorm);
    if (!isAbsoluteRef || segments.some((seg) => seg === '..')) return null;
    const loraPool = pool.filter((m) => m.category === 'loras');
    if (loraPool.length === 0) return null;
    const baseRaw = segments[segments.length - 1] || '';
    if (!baseRaw || baseRaw === '.' || baseRaw === '..' || !isSafeRelativePath(baseRaw)) return null;
    const baseLower = baseRaw.toLowerCase();
    const baseStem = stripExt(baseLower);
    const rawNormLower = rawNorm.toLowerCase();
    const byFile = loraPool.filter((m) => m.filename.toLowerCase() === baseLower);
    if (byFile.length === 1) return byFile[0];
    if (byFile.length > 1) {
      const bySuffix = byFile.find((m) => rawNormLower.endsWith(`/${m.relativePath.toLowerCase()}`));
      return bySuffix || byFile[0];
    }
    const byStem = loraPool.filter(
      (m) =>
        stripExt(m.filename).toLowerCase() === baseStem ||
        m.displayName.toLowerCase() === baseLower ||
        m.displayName.toLowerCase() === baseStem
    );
    if (byStem.length >= 1) return byStem[0];
    return null;
  }
  const norm = value
    .replace(/\\/g, '/')
    .replace(/^(?:\.\/)+/, '')
    .replace(/\/+/g, '/')
    .replace(/\/+$/, '')
    .toLowerCase();
  if (!norm) return null;
  const byRel = pool.find((m) => m.relativePath.toLowerCase() === norm);
  if (byRel) return byRel;
  const byRelStem = pool.find((m) => stripExt(m.relativePath).toLowerCase() === norm);
  if (byRelStem) return byRelStem;
  const base = norm.split('/').pop() || norm;
  const baseStem = stripExt(base);
  const byFile = pool.filter((m) => m.filename.toLowerCase() === base);
  if (byFile.length === 1) return byFile[0];
  const byDisplay = pool.filter(
    (m) =>
      m.displayName.toLowerCase() === norm ||
      m.displayName.toLowerCase() === base ||
      m.displayName.toLowerCase() === baseStem ||
      stripExt(m.filename).toLowerCase() === baseStem
  );
  if (byDisplay.length >= 1) return byDisplay[0];
  return null;
}

export interface ResolvedVideoModelCandidate {
  info: VideoModelBundleInfo;
  model: ModelEntry;
  highNoise: ModelEntry | null;
  vae: ModelEntry | null;
  t5xxl: ModelEntry | null;
  llmEncoder: ModelEntry | null;
  clipVision: ModelEntry | null;
}

function videoEntryText(m: ModelEntry): string {
  return `${m.displayName} ${m.filename} ${m.relativePath}`.toLowerCase();
}

export function inferVideoModelKey(entry: ModelEntry): VideoModelBundleInfo['modelKey'] | null {
  const txt = videoEntryText(entry);
  if (/vae|umt5|t5[-_. ]?xxl|clip[-_. ]?vision|audio[-_. ]?enc|wav2vec|lora/i.test(txt)) return null;
  if (/minimax[-_. ]?h3/i.test(txt)) return 'minimax_h3';
  if (/wan[-_. ]?2\.?2/i.test(txt)) {
    if (/(a14b|14b)/i.test(txt)) return 'wan22_14b';
    return 'wan22_5b';
  }
  if (/wan[-_. ]?2\.?1/i.test(txt) || /(ltx[-_. ]?video|hunyuan[-_. ]?video|ti2v|i2v|t2v)/i.test(txt)) {
    return 'other';
  }
  return null;
}

/** 스캔된 카탈로그에서 영상 확산 모델과 필수 동반 구성 요소(VAE·UMT5·Qwen3-VL)를 매칭합니다. */
export function scanVideoModelBundles(catalog: ModelCatalog): ResolvedVideoModelCandidate[] {
  const diffusionPool = catalog.models.filter(
    (m) => m.category === 'diffusion_models' || m.category === 'checkpoints'
  );
  const vaePool = catalog.models.filter((m) => m.category === 'vae');
  const encPool = catalog.models.filter((m) => m.category === 'text_encoders' || m.category === 'llm');

  const findVae = (re: RegExp) => vaePool.find((m) => re.test(videoEntryText(m))) ?? null;
  const findEnc = (re: RegExp) => encPool.find((m) => re.test(videoEntryText(m))) ?? null;

  const out: ResolvedVideoModelCandidate[] = [];
  for (const model of diffusionPool) {
    const key = inferVideoModelKey(model);
    if (!key) continue;
    // Wan 2.2 14B HighNoise는 단독 엔트리로 중복 노출하지 않고 LowNoise와 페어링
    if (key === 'wan22_14b' && /high[-_. ]?noise/i.test(videoEntryText(model))) {
      const hasLow = diffusionPool.some(
        (other) =>
          other.id !== model.id &&
          inferVideoModelKey(other) === 'wan22_14b' &&
          !/high[-_. ]?noise/i.test(videoEntryText(other))
      );
      if (hasLow) continue;
    }

    let highNoise: ModelEntry | null = null;
    let vae: ModelEntry | null = null;
    let t5xxl: ModelEntry | null = null;
    let llmEncoder: ModelEntry | null = null;
    let clipVision: ModelEntry | null = null;
    const missing: string[] = [];

    if (key === 'wan22_5b') {
      vae = findVae(/wan[-_. ]?2\.?2.*vae|vae.*wan[-_. ]?2\.?2/i) ?? findVae(/wan.*vae|vae.*wan|taew|taehv/i);
      t5xxl = findEnc(/umt5/i);
      if (!vae) missing.push('Wan2.2_VAE.safetensors');
      if (!t5xxl) missing.push('umt5-xxl 인코더(GGUF/Safetensors)');
    } else if (key === 'wan22_14b') {
      highNoise =
        diffusionPool.find(
          (other) =>
            other.id !== model.id &&
            inferVideoModelKey(other) === 'wan22_14b' &&
            /high[-_. ]?noise/i.test(videoEntryText(other))
        ) ?? null;
      vae = findVae(/wan[-_. ]?2\.?1.*vae|vae.*wan[-_. ]?2\.?1/i) ?? findVae(/wan.*vae|vae.*wan|taew|taehv/i);
      t5xxl = findEnc(/umt5/i);
      clipVision = findEnc(/clip[-_. ]?vision/i);
      if (!vae) missing.push('wan_2.1_vae.safetensors');
      if (!t5xxl) missing.push('umt5-xxl 인코더(GGUF/Safetensors)');
    } else if (key === 'minimax_h3') {
      vae = findVae(/minimax.*vae|visual[-_. ]?vae/i);
      llmEncoder = findEnc(/qwen3[-_. ]?vl|minimax.*(llm|text|encoder)/i);
      if (!vae) missing.push('MiniMax-H3 Visual VAE');
      if (!llmEncoder) missing.push('Qwen3-VL 텍스트 인코더');
    } else {
      vae = findVae(/wan.*vae|vae/i);
      t5xxl = findEnc(/umt5|t5[-_. ]?xxl/i);
      if (!vae) missing.push('영상 VAE');
      if (!t5xxl) missing.push('텍스트 인코더');
    }

    out.push({
      info: {
        id: model.id,
        name: model.displayName,
        modelKey: key,
        ready: missing.length === 0,
        missingComponents: missing,
        ...(vae ? { vaeId: vae.id } : {}),
        ...(t5xxl ? { t5xxlId: t5xxl.id } : {}),
        ...(llmEncoder ? { llmEncoderId: llmEncoder.id } : {}),
        ...(highNoise ? { highNoiseId: highNoise.id } : {}),
        ...(clipVision ? { clipVisionId: clipVision.id } : {}),
      },
      model,
      highNoise,
      vae,
      t5xxl,
      llmEncoder,
      clipVision,
    });
  }

  // Wan 2.2 5B 우선 정렬
  const rank = (k: VideoModelBundleInfo['modelKey']) =>
    k === 'wan22_5b' ? 0 : k === 'wan22_14b' ? 1 : k === 'minimax_h3' ? 2 : 3;
  out.sort((a, b) => rank(a.info.modelKey) - rank(b.info.modelKey) || a.info.name.localeCompare(b.info.name));
  return out;
}
