import { createHash } from 'node:crypto';
import { existsSync, readdirSync, realpathSync, statSync } from 'node:fs';
import path from 'node:path';
import { normalizeFsPath } from './config';
import { getOntologyCatalog, matchModelOntology } from './ontology/matcher';
import type { ModelCatalog, ModelCategory, ModelEntry, PublicModelEntry, ServerConfig } from './types';

const ALL_EXTS = new Set(['.gguf', '.safetensors', '.ckpt', '.pt']);
const GGUF_ONLY: ModelCategory[] = ['llm', 'draft_mtp'];
const MAX_DEPTH = 6;
const MAX_FILES = 20000;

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
  return { roots, warnings };
}

/** 파일을 복사하지 않고 폴더를 재귀 스캔합니다. */
export function scanModels(config: ServerConfig): ModelCatalog {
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
        const key = `${category}|${process.platform === 'win32' ? real.toLowerCase() : real}`;
        if (seen.has(key)) continue;
        seen.add(key);
        fileCount += 1;
        const relativePath = path.relative(realRoot, path.join(realDir, ent.name)).replace(/\\/g, '/');
        const baseEntry = {
          id: makeModelId(category, real),
          filename: ent.name,
          displayName: path.basename(ent.name, ext),
          category,
          relativePath,
          sizeBytes: st.size,
          modifiedAt: Math.round(st.mtimeMs),
          absolutePath: real,
          rootPath: realRoot,
        };
        models.push({
          ...baseEntry,
          ontology: matchModelOntology(baseEntry),
        });
      }
    };
    walk(root, 0);
  }

  models.sort((a, b) => a.category.localeCompare(b.category) || a.displayName.localeCompare(b.displayName));
  return { scannedAt: Date.now(), models, warnings };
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
  if (!isSafeRelativePath(value)) return null;
  const norm = value
    .replace(/\\/g, '/')
    .replace(/^(?:\.\/)+/, '')
    .replace(/\/+/g, '/')
    .replace(/\/+$/, '')
    .toLowerCase();
  if (!norm) return null;
  const stripExt = (p: string) => p.replace(/\.[^/.]+$/, '');
  const byRel = pool.find((m) => m.relativePath.toLowerCase() === norm);
  if (byRel) return byRel;
  const byRelStem = pool.find((m) => stripExt(m.relativePath).toLowerCase() === norm);
  if (byRelStem) return byRelStem;
  const base = norm.split('/').pop() || norm;
  const byFile = pool.filter((m) => m.filename.toLowerCase() === base);
  if (byFile.length === 1) return byFile[0];
  const byDisplay = pool.filter((m) => m.displayName.toLowerCase() === norm || m.displayName.toLowerCase() === base);
  if (byDisplay.length >= 1) return byDisplay[0];
  return null;
}
