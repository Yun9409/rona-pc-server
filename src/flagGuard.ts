import { execFile } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, renameSync, rmSync, statSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import type { LlmPreset } from './types';

export interface GuardResult {
  preset: LlmPreset;
  warnings: string[];
}

const V_CACHE_FA_FREE = new Set(['f16', 'f32', 'bf16']);

/** 로드 실패를 막기 위한 LLM 안전 가드 */
export function applyLlmSafetyGuards(input: LlmPreset): GuardResult {
  const preset: LlmPreset = { ...input };
  const warnings: string[] = [];

  if (!V_CACHE_FA_FREE.has(preset.cache_type_v) && preset.flash_attn === 'off') {
    preset.flash_attn = 'on';
    warnings.push('V 캐시 양자화는 Flash Attention이 필요해 Flash Attention을 자동으로 켰습니다.');
  }

  const mtpOn = preset.speculative_mode === 'draft-mtp' || preset.specMtpEnabled === true;
  if (mtpOn) {
    preset.speculative_mode = 'draft-mtp';
    preset.specMtpEnabled = true;
    if (preset.parallel !== 1) {
      preset.parallel = 1;
      warnings.push('MTP 투기적 디코딩 사용 시 병렬 슬롯을 1로 고정합니다.');
    }
    warnings.push('MTP 투기적 디코딩을 켜면 추가 VRAM/메모리(약 2~2.5 GB)가 필요합니다.');
  }
  return { preset, warnings };
}

export interface HelpProbe {
  flags: Set<string>;
  text: string;
  ok: boolean;
}

const probeCache = new Map<string, HelpProbe>();
const FLAG_GUARD_DISK_CACHE_VERSION = 1;
const FLAG_GUARD_DISK_CACHE_MAX_ENTRIES = 64;
const FLAG_GUARD_DISK_CACHE_MAX_TEXT_CHARS = 256 * 1024;

interface DiskProbeEntry {
  flags: string[];
  text: string;
  ok: true;
  updatedAt: number;
}

interface DiskProbeCacheFile {
  version: number;
  entries: Record<string, DiskProbeEntry>;
}

function getFlagGuardDiskCachePath(): string {
  const custom = (process.env.RONA_FLAG_GUARD_CACHE_PATH || '').trim();
  if (custom) return path.resolve(custom);
  return path.join(os.tmpdir(), 'rona-flag-guard-cache-v1.json');
}

function normalizePathKey(p: string): string {
  const resolved = path.resolve(p);
  return process.platform === 'win32' ? resolved.toLowerCase() : resolved;
}

function statFileStamp(p: string): { exists: boolean; size: number; mtimeMs: number } {
  try {
    const st = statSync(p);
    return { exists: true, size: st.size, mtimeMs: Math.round(st.mtimeMs) };
  } catch {
    return { exists: false, size: 0, mtimeMs: 0 };
  }
}

function readDiskProbeCache(): DiskProbeCacheFile {
  const empty: DiskProbeCacheFile = { version: FLAG_GUARD_DISK_CACHE_VERSION, entries: {} };
  try {
    const filePath = getFlagGuardDiskCachePath();
    if (!existsSync(filePath)) return empty;
    const raw = readFileSync(filePath, 'utf8');
    const parsed = JSON.parse(raw) as unknown;
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return empty;
    const obj = parsed as Partial<DiskProbeCacheFile>;
    if (obj.version !== FLAG_GUARD_DISK_CACHE_VERSION || !obj.entries || typeof obj.entries !== 'object') {
      return empty;
    }
    return { version: FLAG_GUARD_DISK_CACHE_VERSION, entries: { ...obj.entries } };
  } catch {
    return empty;
  }
}

function lookupDiskProbe(key: string): HelpProbe | null {
  try {
    const cache = readDiskProbeCache();
    const entry = cache.entries[key];
    if (!entry || entry.ok !== true || !Array.isArray(entry.flags) || typeof entry.text !== 'string') {
      return null;
    }
    const flags = new Set<string>();
    for (const f of entry.flags) {
      if (typeof f === 'string' && f.startsWith('-')) flags.add(f);
    }
    if (flags.size === 0) return null;
    return { flags, text: entry.text, ok: true };
  } catch {
    return null;
  }
}

function persistDiskProbe(key: string, probe: HelpProbe): void {
  if (!probe.ok) return;
  const filePath = getFlagGuardDiskCachePath();
  const tmpPath = `${filePath}.${process.pid}.${Date.now()}.${Math.random().toString(36).slice(2, 8)}.tmp`;
  try {
    const cache = readDiskProbeCache();
    cache.entries[key] = {
      flags: Array.from(probe.flags),
      text: probe.text.length > FLAG_GUARD_DISK_CACHE_MAX_TEXT_CHARS
        ? probe.text.slice(0, FLAG_GUARD_DISK_CACHE_MAX_TEXT_CHARS)
        : probe.text,
      ok: true,
      updatedAt: Date.now(),
    };
    const keys = Object.keys(cache.entries);
    if (keys.length > FLAG_GUARD_DISK_CACHE_MAX_ENTRIES) {
      keys.sort((a, b) => (cache.entries[b]?.updatedAt ?? 0) - (cache.entries[a]?.updatedAt ?? 0));
      for (const staleKey of keys.slice(FLAG_GUARD_DISK_CACHE_MAX_ENTRIES)) {
        delete cache.entries[staleKey];
      }
    }
    mkdirSync(path.dirname(filePath), { recursive: true });
    writeFileSync(tmpPath, JSON.stringify(cache), 'utf8');
    renameSync(tmpPath, filePath);
  } catch {
    try {
      rmSync(tmpPath, { force: true });
    } catch {
      /* ignore cleanup errors */
    }
  }
}

export function parseHelpFlags(text: string): Set<string> {
  const flags = new Set<string>();
  const expanded = text.replace(/--\[no-\]([A-Za-z0-9][\w-]*)/g, (_m, name: string) => `--${name} --no-${name}`);
  const re = /(?:^|[\s,\[|(])(--?[A-Za-z][\w-]*)/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(expanded)) !== null) flags.add(m[1]);
  return flags;
}

export function parseBmoeDescribeParamsFlags(jsonText: string): Set<string> {
  const flags = new Set<string>();
  const trimmed = (jsonText || '').trim();
  if (!trimmed) return flags;
  try {
    const parsed = JSON.parse(trimmed) as unknown;
    const list = Array.isArray(parsed)
      ? parsed
      : parsed && typeof parsed === 'object' && Array.isArray((parsed as { params?: unknown[] }).params)
        ? (parsed as { params: unknown[] }).params
        : [];
    for (const item of list) {
      if (!item || typeof item !== 'object') continue;
      const rec = item as { flag?: unknown; short?: unknown; switches?: unknown };
      if (typeof rec.flag === 'string' && rec.flag.trim().startsWith('-')) {
        flags.add(rec.flag.trim());
      }
      if (typeof rec.short === 'string' && rec.short.trim().startsWith('-')) {
        flags.add(rec.short.trim());
      }
      if (Array.isArray(rec.switches)) {
        for (const sw of rec.switches) {
          if (sw && typeof sw === 'object' && typeof (sw as { flag?: unknown }).flag === 'string') {
            const f = (sw as { flag: string }).flag.trim();
            if (f.startsWith('-')) flags.add(f);
          }
        }
      }
    }
  } catch {
    /* ignore malformed describe-params output */
  }
  return flags;
}

function resolveSiblingBmoeCli(binary: string): string | null {
  const base = path.basename(binary).toLowerCase();
  if (!base.startsWith('bmoe-server')) return null;
  const ext = path.extname(binary);
  const candidate = path.join(path.dirname(binary), `bmoe-cli${ext}`);
  return existsSync(candidate) ? candidate : null;
}

export async function probeSupportedFlags(binary: string, prefixArgs: string[], env: NodeJS.ProcessEnv): Promise<HelpProbe> {
  const binStamp = statFileStamp(binary);
  const siblingBmoeCli = resolveSiblingBmoeCli(binary);
  const siblingStamp = siblingBmoeCli ? statFileStamp(siblingBmoeCli) : { exists: false, size: 0, mtimeMs: 0 };
  const prefixKey = prefixArgs
    .map((arg) => {
      if (arg && !arg.startsWith('-') && existsSync(arg)) {
        const st = statFileStamp(arg);
        return `${normalizePathKey(arg)}@${st.size}:${st.mtimeMs}`;
      }
      return arg;
    })
    .join('\0');
  const normBin = binary ? normalizePathKey(binary) : '';
  const normSibling = siblingBmoeCli ? normalizePathKey(siblingBmoeCli) : '';
  const key = `${normBin}|${binStamp.size}|${binStamp.mtimeMs}|${prefixKey}|${normSibling}|${siblingStamp.size}|${siblingStamp.mtimeMs}`;

  const cached = probeCache.get(key);
  if (cached) return cached;

  if (binStamp.exists) {
    const diskCached = lookupDiskProbe(key);
    if (diskCached) {
      probeCache.set(key, diskCached);
      return diskCached;
    }
  }

  const runMainHelp = (): Promise<HelpProbe> =>
    new Promise<HelpProbe>((resolve) => {
      try {
        execFile(
          binary,
          [...prefixArgs, '--help'],
          { env, timeout: 20000, windowsHide: true, maxBuffer: 8 * 1024 * 1024 },
          (err, stdout, stderr) => {
            const text = `${stdout || ''}\n${stderr || ''}`;
            const flags = parseHelpFlags(text);
            // --help가 비정상 종료 코드를 반환하는 빌드도 있으므로 출력이 있으면 유효로 간주
            resolve({ flags, text, ok: flags.size > 3 || !err });
          }
        );
      } catch {
        resolve({ flags: new Set(), text: '', ok: false });
      }
    });

  // bmoe-server --help는 HTTP 래퍼 플래그만 출력하고 100+ 엔진 플래그는 sibling `bmoe-cli --describe-params` JSON으로 제공합니다.
  const runSiblingDescribe = (cliPath: string): Promise<Set<string>> =>
    new Promise<Set<string>>((resolve) => {
      try {
        execFile(
          cliPath,
          ['--describe-params'],
          { env, timeout: 15000, windowsHide: true, maxBuffer: 8 * 1024 * 1024 },
          (_err, stdout) => {
            resolve(parseBmoeDescribeParamsFlags(String(stdout || '')));
          }
        );
      } catch {
        resolve(new Set());
      }
    });

  const [result, extraFlags] = siblingBmoeCli
    ? await Promise.all([runMainHelp(), runSiblingDescribe(siblingBmoeCli)])
    : [await runMainHelp(), new Set<string>()];
  if (extraFlags.size > 0) {
    for (const f of extraFlags) result.flags.add(f);
    result.ok = true;
  }
  if (result.ok) {
    probeCache.set(key, result);
    if (binStamp.exists) {
      persistDiskProbe(key, result);
    }
  }
  return result;
}

export function clearProbeCache(opts?: { includeDisk?: boolean }): void {
  probeCache.clear();
  if (opts?.includeDisk) {
    try {
      rmSync(getFlagGuardDiskCachePath(), { force: true });
    } catch {
      /* ignore */
    }
  }
}

/** 인자 그룹: 첫 항목이 플래그, 나머지는 값 */
export type ArgGroup = string[];

export interface FilterResult {
  args: string[];
  droppedFlags: string[];
}

export function filterArgsByHelp(groups: ArgGroup[], probe: HelpProbe | null): FilterResult {
  const args: string[] = [];
  const droppedFlags: string[] = [];
  for (const g of groups) {
    if (g.length === 0) continue;
    const flag = g[0];
    if (probe && probe.ok && flag.startsWith('-') && !probe.flags.has(flag)) {
      droppedFlags.push(flag);
      continue;
    }
    args.push(...g);
  }
  return { args, droppedFlags };
}

/** 지원되는 첫 번째 별칭을 고릅니다. 정보가 없으면 첫 항목을 사용합니다. */
export function pickFlag(probe: HelpProbe | null, aliases: string[]): string | null {
  if (!probe || !probe.ok) return aliases[0] ?? null;
  for (const a of aliases) if (probe.flags.has(a)) return a;
  return null;
}

export interface LlamaMtpCapabilities {
  mtpSupported: boolean;
  bestMtpSpecType: '' | 'draft-mtp' | 'mtp';
  bestDraftModelFlag: string | null;
  bestDraftMaxFlag: string | null;
}

/** llama-server --help 출력을 분석해 MTP 타입·드래프트 모델·초안 토큰 수 플래그 지원 여부를 반환합니다. */
export function probeLlamaMtpCapabilities(probe: HelpProbe | null): LlamaMtpCapabilities {
  const bestDraftModelFlag = pickFlag(probe, ['--spec-draft-model', '--model-draft', '-md']);
  const bestDraftMaxFlag = pickFlag(probe, ['--spec-draft-n-max', '--draft-max', '--draft', '--draft-n']);
  if (!probe || !probe.ok) {
    return {
      mtpSupported: true,
      bestMtpSpecType: 'draft-mtp',
      bestDraftModelFlag,
      bestDraftMaxFlag,
    };
  }
  const hasSpecType = probe.flags.has('--spec-type');
  if (!hasSpecType) {
    return {
      mtpSupported: false,
      bestMtpSpecType: '',
      bestDraftModelFlag,
      bestDraftMaxFlag,
    };
  }
  let bestMtpSpecType: '' | 'draft-mtp' | 'mtp' = 'draft-mtp';
  if (probe.text.includes('draft-mtp')) {
    bestMtpSpecType = 'draft-mtp';
  } else if (/(?<![A-Za-z0-9_-])mtp(?![A-Za-z0-9_-])/.test(probe.text)) {
    bestMtpSpecType = 'mtp';
  } else if (/ngram-(?:mod|simple|cache)/i.test(probe.text)) {
    // --help explicitly lists spec types without draft-mtp or mtp
    bestMtpSpecType = '';
  }
  return {
    mtpSupported: bestMtpSpecType !== '',
    bestMtpSpecType,
    bestDraftModelFlag,
    bestDraftMaxFlag,
  };
}

/** 따옴표를 인식하는 안전한 인자 분리기 (셸을 거치지 않음) */
export function tokenizeArgs(input: string): string[] {
  const out: string[] = [];
  let cur = '';
  let quote: '"' | "'" | null = null;
  let has = false;
  for (let i = 0; i < input.length; i += 1) {
    const ch = input[i];
    if (quote) {
      if (ch === quote) {
        quote = null;
      } else if (ch === '\\' && quote === '"' && i + 1 < input.length && (input[i + 1] === '"' || input[i + 1] === '\\')) {
        cur += input[i + 1];
        i += 1;
      } else {
        cur += ch;
      }
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
      has = true;
      continue;
    }
    if (/\s/.test(ch)) {
      if (has || cur) out.push(cur);
      cur = '';
      has = false;
      continue;
    }
    cur += ch;
    has = true;
  }
  if (has || cur) out.push(cur);
  return out;
}

const NEGATIVE_NUMBER = /^-\d+(\.\d+)?$/;

/** 추가 인자를 `[플래그, 값...]` 그룹으로 나눕니다. */
export function groupExtraArgs(extra: string): ArgGroup[] {
  const tokens = tokenizeArgs(extra || '');
  const groups: ArgGroup[] = [];
  for (const t of tokens) {
    const isFlag = t.startsWith('-') && !NEGATIVE_NUMBER.test(t) && t.length > 1;
    if (isFlag || groups.length === 0) groups.push([t]);
    else groups[groups.length - 1].push(t);
  }
  return groups;
}
