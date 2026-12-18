import { normalizeFsPath } from './config';
import { filterArgsByHelp, groupExtraArgs, pickFlag, type ArgGroup, type HelpProbe } from './flagGuard';
import type { SdPreset } from './types';

export interface SdArgsInput {
  host: string;
  port: number;
  checkpointPath?: string;
  diffusionModelPath?: string;
  vaePath?: string;
  clipLPath?: string;
  clipGPath?: string;
  t5xxlPath?: string;
  llmEncoderPath?: string;
  tokenizerPath?: string;
  loraDir?: string;
  modelDirs?: string[];
  preset: SdPreset;
  probe: HelpProbe | null;
}

export interface SdArgsResult {
  args: string[];
  warnings: string[];
  droppedFlags: string[];
}

export function buildSdArgs(input: SdArgsInput): SdArgsResult {
  const p = input.preset;
  const probe = input.probe;
  const g: ArgGroup[] = [];
  const unsupported: string[] = [];
  const add = (aliases: string[], ...values: Array<string | number>) => {
    const flag = pickFlag(probe, aliases);
    if (flag) g.push([flag, ...values.map(String)]);
    else unsupported.push(aliases[0]);
  };
  const addPath = (aliases: string[], raw?: string) => {
    const clean = raw ? normalizeFsPath(raw) : '';
    if (clean) add(aliases, clean);
  };

  add(['--listen-ip'], input.host);
  add(['--listen-port'], input.port);
  addPath(['-m', '--model'], input.checkpointPath);
  addPath(['--diffusion-model'], input.diffusionModelPath);
  addPath(['--vae'], input.vaePath);
  addPath(['--clip_l'], input.clipLPath);
  addPath(['--clip_g'], input.clipGPath);
  addPath(['--t5xxl'], input.t5xxlPath);
  addPath(['--llm'], input.llmEncoderPath);
  addPath(['--tokenizer'], input.tokenizerPath);
  addPath(['--lora-model-dir'], input.loraDir);
  if (!input.loraDir && Array.isArray(input.modelDirs) && input.modelDirs.length > 0) {
    const seen = new Set<string>();
    for (const rawDir of input.modelDirs) {
      const clean = normalizeFsPath(rawDir);
      if (!clean) continue;
      const key = process.platform === 'win32' ? clean.toLowerCase() : clean;
      if (seen.has(key)) continue;
      seen.add(key);
      add(['--model-dir'], clean);
    }
  }

  if (p.flash_attn) add(['--diffusion-fa', '--fa']);
  if (p.offload_to_cpu) add(['--offload-to-cpu']);
  if (p.clip_on_cpu) add(['--clip-on-cpu']);
  if (p.vae_on_cpu) add(['--vae-on-cpu']);
  if (p.vae_tiling) {
    add(['--vae-tiling']);
    if (p.vae_tile_size > 0) add(['--vae-tile-size'], `${p.vae_tile_size}x${p.vae_tile_size}`);
  }
  if (p.weight_type) add(['--type'], p.weight_type);
  if (p.threads > 0) add(['--threads', '-t'], p.threads);

  for (const group of groupExtraArgs(p.extra_args)) g.push(group);

  const filtered = filterArgsByHelp(g, probe);
  const args = filtered.args;
  const droppedFlags = [...unsupported, ...filtered.droppedFlags];
  const warnings: string[] = [];
  if (droppedFlags.length > 0) {
    warnings.push(`현재 sd-server가 지원하지 않아 제외한 옵션: ${[...new Set(droppedFlags)].join(', ')}`);
  }
  return { args, warnings, droppedFlags };
}
