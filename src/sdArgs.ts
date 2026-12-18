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
  loraDir?: string;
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

  add(['--listen-ip'], input.host);
  add(['--listen-port'], input.port);
  if (input.checkpointPath) add(['-m', '--model'], input.checkpointPath);
  if (input.diffusionModelPath) add(['--diffusion-model'], input.diffusionModelPath);
  if (input.vaePath) add(['--vae'], input.vaePath);
  if (input.clipLPath) add(['--clip_l'], input.clipLPath);
  if (input.clipGPath) add(['--clip_g'], input.clipGPath);
  if (input.t5xxlPath) add(['--t5xxl'], input.t5xxlPath);
  if (input.llmEncoderPath) add(['--llm'], input.llmEncoderPath);
  if (input.loraDir) add(['--lora-model-dir'], input.loraDir);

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
