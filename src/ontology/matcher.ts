import catalogData from './catalog.json';
import type { GpuInfo, ModelCategory, ModelEntry, SdGenerateRequest, SdPreset } from '../types';

export type OntologyDomain = 'image-generation' | 'rag-memory';
export type OntologyTier = 'page' | 'snippet';
export type OntologyStatus = 'published' | 'draft';
export type OntologyEntityClass = 'Architecture' | 'Checkpoint' | 'TextEncoder' | 'Vae' | 'Lora';
export type OntologyRelationType = 'compatibleWith' | 'requiresAsset' | 'conflictsWith' | 'recommendsPreset';
export type OntologyVariantTag = 'base' | 'sft';

export interface OntologyRecommendedPreset {
  steps?: number;
  cfg_scale?: number;
  cfg_range?: [number, number];
  sampler?: string;
  scheduler?: string;
  flow_shift?: number;
  distilled_guidance?: number;
  min_vram_gb?: number;
}

export interface OntologyRecommendedSdPreset {
  vae_tiling?: boolean;
  vae_tile_size?: number;
  vae_tile_overlap?: number;
  clip_on_cpu?: boolean;
  vae_on_cpu?: boolean;
}

export interface OntologyAdvisory {
  code: string;
  severity: 'warn' | 'info';
  relation?: OntologyRelationType;
  title: string;
  message: string;
}

export interface ModelOntologyMatch {
  domain: OntologyDomain;
  tier: OntologyTier;
  status: OntologyStatus;
  entityClass: OntologyEntityClass;
  matched: boolean;
  architecture?: string;
  architectureLabel?: string;
  variant?: OntologyVariantTag;
  roleTags: string[];
  requiredAssets?: OntologyEntityClass[];
  recommendedPreset?: OntologyRecommendedPreset;
  isLargeTextEncoder?: boolean;
  notes?: string;
}

export interface OntologyCatalogDocument {
  '@context': Record<string, string>;
  '@type': string;
  schemaVersion: string;
  updatedAt: string;
  domains: Array<{
    id: string;
    label: string;
    description: string;
    tier: OntologyTier;
    status: OntologyStatus;
  }>;
  architectures: ArchitectureRule[];
  loraProfiles: LoraProfileRule[];
  relationships: Array<{
    type: OntologyRelationType;
    from: string;
    to: string | string[];
    description: string;
  }>;
  vramRules: {
    lowVramThresholdMb: number;
    largeTextEncoderBytes: number;
    recommendedVaeTileOverlap: number;
    recommendedVaeTileSize: number;
  };
}

interface ArchitectureRule {
  id: string;
  class: 'Architecture';
  domain: OntologyDomain;
  tier: OntologyTier;
  status: OntologyStatus;
  label: string;
  aliases: string[];
  matchPatterns: string[];
  requiresAsset: OntologyEntityClass[];
  largeTextEncoderRisk?: boolean;
  recommendedPreset: OntologyRecommendedPreset;
  turboRecommendedPreset?: OntologyRecommendedPreset;
  notes?: string;
}

interface LoraProfileRule {
  id: string;
  class: 'Lora';
  domain: OntologyDomain;
  tier: OntologyTier;
  status: OntologyStatus;
  roleTag: string;
  label: string;
  matchPatterns: string[];
  recommendedPreset: OntologyRecommendedPreset;
  maxSafeCfg?: number;
}

export type ScannedModelLike = Pick<
  ModelEntry,
  'id' | 'filename' | 'displayName' | 'category' | 'relativePath' | 'sizeBytes'
> & {
  ontology?: ModelOntologyMatch;
};

export interface OntologyEvaluationInput {
  model: ScannedModelLike;
  vae?: ScannedModelLike | null;
  clipL?: ScannedModelLike | null;
  clipG?: ScannedModelLike | null;
  t5xxl?: ScannedModelLike | null;
  llmEncoder?: ScannedModelLike | null;
  loras?: Array<{ entry: ScannedModelLike; weight: number }>;
  request?: Partial<
    Pick<
      SdGenerateRequest,
      'steps' | 'cfg_scale' | 'sampler' | 'scheduler' | 'flow_shift' | 'distilled_guidance'
    >
  >;
  sdPreset?: Partial<SdPreset>;
  gpu?: Pick<GpuInfo, 'backend' | 'deviceName' | 'vramTotalMb'> | null;
  /** false일 때 권장 설정 알림·제안 로직을 비활성화합니다(기본값 true). */
  enabled?: boolean;
}

export interface OntologyEvaluationResult {
  domain: OntologyDomain;
  matchedArchitecture?: string;
  matchedArchitectureLabel?: string;
  warnings: string[];
  advisories: OntologyAdvisory[];
  recommendedPreset?: OntologyRecommendedPreset;
  recommendedSdPreset?: OntologyRecommendedSdPreset;
}

const CATALOG = catalogData as unknown as OntologyCatalogDocument;

const COMPILED_ARCHS = CATALOG.architectures.map((arch) => ({
  rule: arch,
  regexes: arch.matchPatterns.map((p) => new RegExp(p, 'i')),
}));

const COMPILED_LORA_PROFILES = CATALOG.loraProfiles.map((prof) => ({
  rule: prof,
  regexes: prof.matchPatterns.map((p) => new RegExp(p, 'i')),
}));

const TURBO_MODEL_RE = /(?:^|[^a-z0-9])(turbo|lightning|dmd2|lcm|4-?steps?|8-?steps?)(?:$|[^a-z0-9])/i;
const LARGE_ENCODER_NAME_RE = /(?:^|[^a-z0-9])(qwen|t5xxl|t5-xxl|t5_xxl|gemma|llama|mistral|moss)(?:$|[^a-z0-9])/i;

function categoryToEntityClass(category: ModelCategory): OntologyEntityClass {
  if (category === 'loras') return 'Lora';
  if (category === 'vae') return 'Vae';
  if (category === 'text_encoders') return 'TextEncoder';
  return 'Checkpoint';
}

function buildSearchText(entry: Pick<ScannedModelLike, 'filename' | 'displayName' | 'relativePath'>): string {
  const parts = [entry.relativePath, entry.filename, entry.displayName]
    .filter((v): v is string => typeof v === 'string' && v.trim().length > 0)
    .map((v) => v.replace(/\.(safetensors|gguf|ckpt|pt|pth|bin|json)$/i, ''));
  return parts.join(' ');
}

export function inferVariantTagFromName(text: string): OntologyVariantTag | undefined {
  if (!text.trim()) return undefined;
  const hasSft = /(?:^|[\s._\-/(\[])sft(?:$|[\s._\-/)\]]|v?\d)/i.test(text);
  const hasBase = /(?:^|[\s._\-/(\[])base(?:$|[\s._\-/)\]]|v?\d)/i.test(text);
  if (hasSft && hasBase) return undefined;
  if (hasSft) return 'sft';
  if (hasBase) return 'base';
  return undefined;
}

function detectArchitectureRule(text: string): ArchitectureRule | undefined {
  for (const item of COMPILED_ARCHS) {
    if (item.regexes.some((re) => re.test(text))) {
      return item.rule;
    }
  }
  return undefined;
}

function detectLoraProfile(text: string): LoraProfileRule | undefined {
  for (const item of COMPILED_LORA_PROFILES) {
    if (item.regexes.some((re) => re.test(text))) {
      return item.rule;
    }
  }
  return undefined;
}

export function getOntologyCatalog(): OntologyCatalogDocument {
  return CATALOG;
}

export function matchModelOntology(entry: ScannedModelLike): ModelOntologyMatch {
  const entityClass = categoryToEntityClass(entry.category);
  const text = buildSearchText(entry);
  const archRule = detectArchitectureRule(text);
  const variant = inferVariantTagFromName(text);
  const roleTags: string[] = [];

  if (entry.category === 'loras') {
    const loraProf = detectLoraProfile(text);
    if (loraProf) {
      roleTags.push(loraProf.roleTag);
      if (/dmd2/i.test(text)) roleTags.push('dmd2');
      if (/8-?steps?/i.test(text)) roleTags.push('8-steps');
      if (/4-?steps?/i.test(text)) roleTags.push('4-steps');
      if (/lightning/i.test(text)) roleTags.push('lightning');
    }
    const matched = Boolean(archRule || loraProf || variant);
    return {
      domain: 'image-generation',
      tier: matched ? 'page' : 'snippet',
      status: matched ? 'published' : 'draft',
      entityClass,
      matched,
      ...(archRule ? { architecture: archRule.id, architectureLabel: archRule.label } : {}),
      ...(variant ? { variant } : {}),
      roleTags: Array.from(new Set(roleTags)),
      ...(loraProf ? { recommendedPreset: { ...loraProf.recommendedPreset }, notes: loraProf.label } : {}),
    };
  }

  if (entry.category === 'text_encoders') {
    const isLarge =
      entry.sizeBytes >= CATALOG.vramRules.largeTextEncoderBytes ||
      (entry.sizeBytes === 0 && LARGE_ENCODER_NAME_RE.test(text));
    if (isLarge) roleTags.push('large-encoder');
    const matched = Boolean(archRule || isLarge);
    return {
      domain: 'image-generation',
      tier: matched ? 'page' : 'snippet',
      status: matched ? 'published' : 'draft',
      entityClass,
      matched,
      ...(archRule ? { architecture: archRule.id, architectureLabel: archRule.label } : {}),
      roleTags,
      ...(isLarge ? { isLargeTextEncoder: true } : {}),
    };
  }

  if (entry.category === 'vae') {
    const matched = Boolean(archRule);
    return {
      domain: 'image-generation',
      tier: matched ? 'page' : 'snippet',
      status: matched ? 'published' : 'draft',
      entityClass,
      matched,
      ...(archRule ? { architecture: archRule.id, architectureLabel: archRule.label } : {}),
      roleTags,
    };
  }

  if (entry.category === 'llm' || entry.category === 'draft_mtp') {
    const looksLikeMtpAssistant = /(?:^|[-_.\s])(?:mtp|assistant)(?:[-_.\s.]|$)/i.test(entry.filename);
    const llmRoleTags =
      entry.category === 'draft_mtp'
        ? ['draft-mtp']
        : looksLikeMtpAssistant
          ? ['llm', 'draft-mtp']
          : ['llm'];
    return {
      domain: 'image-generation',
      tier: 'snippet',
      status: 'draft',
      entityClass: 'TextEncoder',
      matched: false,
      roleTags: llmRoleTags,
      ...(entry.sizeBytes >= CATALOG.vramRules.largeTextEncoderBytes ? { isLargeTextEncoder: true } : {}),
    };
  }

  // checkpoints / diffusion_models
  const isTurboModel = TURBO_MODEL_RE.test(text);
  if (isTurboModel) roleTags.push('turbo');
  if (entry.category === 'diffusion_models') roleTags.push('dit');
  else roleTags.push('checkpoint');

  if (!archRule) {
    return {
      domain: 'image-generation',
      tier: 'snippet',
      status: 'draft',
      entityClass,
      matched: false,
      ...(variant ? { variant } : {}),
      roleTags,
    };
  }

  const preset =
    isTurboModel && archRule.turboRecommendedPreset
      ? { ...archRule.turboRecommendedPreset }
      : { ...archRule.recommendedPreset };

  return {
    domain: 'image-generation',
    tier: 'page',
    status: 'published',
    entityClass,
    matched: true,
    architecture: archRule.id,
    architectureLabel: archRule.label,
    ...(variant ? { variant } : {}),
    roleTags,
    ...(archRule.requiresAsset.length > 0 ? { requiredAssets: [...archRule.requiresAsset] } : {}),
    recommendedPreset: preset,
    ...(archRule.notes ? { notes: archRule.notes } : {}),
  };
}

function formatCfgHint(preset: OntologyRecommendedPreset): string {
  if (preset.cfg_range) return `${preset.cfg_range[0]}~${preset.cfg_range[1]}`;
  if (typeof preset.cfg_scale === 'number') return String(preset.cfg_scale);
  return '1~2';
}

export function evaluateSdGenerationOntology(input: OntologyEvaluationInput): OntologyEvaluationResult {
  if (input.enabled === false) {
    return {
      domain: 'image-generation',
      warnings: [],
      advisories: [],
    };
  }
  const modelMeta = input.model.ontology ?? matchModelOntology(input.model);
  const archRule = modelMeta.architecture
    ? CATALOG.architectures.find((a) => a.id === modelMeta.architecture)
    : undefined;

  const advisories: OntologyAdvisory[] = [];
  const warnings: string[] = [];
  const pushAdvisory = (adv: OntologyAdvisory) => {
    if (advisories.some((a) => a.code === adv.code && a.message === adv.message)) return;
    advisories.push(adv);
    warnings.push(adv.message);
  };

  let recommendedPreset: OntologyRecommendedPreset | undefined = modelMeta.recommendedPreset
    ? { ...modelMeta.recommendedPreset }
    : undefined;
  let recommendedSdPreset: OntologyRecommendedSdPreset | undefined;

  const activeLoras = (input.loras || []).filter((l) => l && l.entry);
  const loraMetas = activeLoras.map((l) => ({
    ...l,
    meta: l.entry.ontology ?? matchModelOntology(l.entry),
    profile: detectLoraProfile(buildSearchText(l.entry)),
  }));

  // 1) 증류/터보/DMD2 LoRA 감지 및 일반 LoRA 병용 CFG 경고
  const turboLoras = loraMetas.filter((l) => l.meta.roleTags.includes('turbo') || Boolean(l.profile));
  const regularLoras = loraMetas.filter((l) => !l.meta.roleTags.includes('turbo') && !l.profile);

  if (turboLoras.length > 0) {
    const primaryTurbo = turboLoras[0];
    const turboPreset = primaryTurbo.profile?.recommendedPreset ?? primaryTurbo.meta.recommendedPreset;
    if (turboPreset) {
      recommendedPreset = {
        ...(recommendedPreset || {}),
        ...turboPreset,
      };
    }
    const recSteps = turboPreset?.steps ?? 8;
    const cfgHint = turboPreset ? formatCfgHint(turboPreset) : '1~2';
    const recSampler = turboPreset?.sampler || recommendedPreset?.sampler || 'euler';
    const recScheduler = turboPreset?.scheduler || recommendedPreset?.scheduler || 'simple';
    const names = turboLoras.map((l) => l.entry.displayName).join(', ');
    const reqSteps = input.request?.steps;
    const reqCfg = input.request?.cfg_scale;
    const maxSafeCfg = primaryTurbo.profile?.maxSafeCfg ?? 2.5;

    const currentMismatch =
      (typeof reqSteps === 'number' && reqSteps > recSteps + 4) ||
      (typeof reqCfg === 'number' && reqCfg > maxSafeCfg);

    pushAdvisory({
      code: 'turbo_lora_preset',
      severity: currentMismatch ? 'warn' : 'info',
      relation: 'recommendsPreset',
      title: `터보 LoRA 감지: 권장 스텝 ${recSteps} · CFG ${cfgHint}`,
      message:
        `증류/터보 LoRA(${names})가 활성화되어 있습니다. 권장 스텝 ${recSteps}, CFG ${cfgHint}, 샘플러 ${recSampler} · 스케줄러 ${recScheduler}를 권장합니다.` +
        (typeof reqSteps === 'number' || typeof reqCfg === 'number'
          ? ` (현재 설정: 스텝 ${reqSteps ?? '기본'}, CFG ${reqCfg ?? '기본'})`
          : ''),
    });

    if (regularLoras.length > 0 && (typeof reqCfg !== 'number' || reqCfg > maxSafeCfg)) {
      pushAdvisory({
        code: 'turbo_with_regular_lora_cfg',
        severity: 'warn',
        relation: 'conflictsWith',
        title: `터보 LoRA + 일반 LoRA(${regularLoras.length}개) 병용 CFG 주의`,
        message:
          `터보 LoRA와 일반 LoRA ${regularLoras.length}개를 함께 쓸 때 CFG(${reqCfg ?? '기본'})가 너무 높으면 색 번짐·과포화가 생길 수 있습니다. CFG를 ${cfgHint} 범위로 낮추는 것을 권장합니다.`,
      });
    }
  }

  // 2) 아키텍처 / base·sft 변형 불일치 경고
  for (const item of loraMetas) {
    if (modelMeta.architecture && item.meta.architecture && modelMeta.architecture !== item.meta.architecture) {
      pushAdvisory({
        code: `arch_mismatch:${item.entry.id}`,
        severity: 'warn',
        relation: 'conflictsWith',
        title: `LoRA 아키텍처 불일치 주의 (${item.entry.displayName})`,
        message: `메인 모델(${modelMeta.architectureLabel || modelMeta.architecture})과 LoRA '${item.entry.displayName}'(${item.meta.architectureLabel || item.meta.architecture})의 아키텍처가 다릅니다. 의도된 조합이 아니라면 비활성화를 권장합니다.`,
      });
    }
    if (modelMeta.variant && item.meta.variant && modelMeta.variant !== item.meta.variant) {
      pushAdvisory({
        code: `variant_mismatch:${item.entry.id}`,
        severity: 'warn',
        relation: 'conflictsWith',
        title: `LoRA 변형(${item.meta.variant.toUpperCase()}) 불일치 주의`,
        message: `메인 모델(${modelMeta.variant.toUpperCase()})과 LoRA '${item.entry.displayName}'(${item.meta.variant.toUpperCase()})의 변형이 다릅니다. 적용 강도를 낮추거나 호환 변형을 권장합니다.`,
      });
    }
  }

  // 3) DiT 필수 동반 자산(VAE / 텍스트 인코더) 누락 안내
  const encoders = [input.clipL, input.clipG, input.t5xxl, input.llmEncoder].filter(
    (e): e is ScannedModelLike => Boolean(e)
  );
  if (input.model.category === 'diffusion_models' && archRule && archRule.requiresAsset.length > 0) {
    if (archRule.requiresAsset.includes('Vae') && !input.vae) {
      pushAdvisory({
        code: 'missing_required_vae',
        severity: 'info',
        relation: 'requiresAsset',
        title: `${archRule.label} 모델에 별도 VAE 권장`,
        message: `${archRule.label} DiT 모델은 별도 VAE 선택이 필요할 수 있습니다. 이미지가 깨지거나 로드에 실패하면 호환 VAE를 지정해 주세요.`,
      });
    }
    if (archRule.requiresAsset.includes('TextEncoder') && encoders.length === 0) {
      pushAdvisory({
        code: 'missing_required_encoder',
        severity: 'info',
        relation: 'requiresAsset',
        title: `${archRule.label} 모델에 텍스트 인코더 권장`,
        message: `${archRule.label} DiT 모델은 텍스트 인코더(CLIP / T5-XXL / LLM 인코더) 선택이 필요할 수 있습니다.`,
      });
    }
  }

  // 4) 대용량 텍스트 인코더(4.6GB+) 또는 MOSS 등 + 8GB 이하 VRAM 안내
  const vramTotalMb = input.gpu?.vramTotalMb ?? 0;
  const isLowVram = vramTotalMb > 0 && vramTotalMb <= CATALOG.vramRules.lowVramThresholdMb;
  const largeEncoders = encoders.filter((enc) => {
    const encMeta = enc.ontology ?? matchModelOntology(enc);
    return Boolean(encMeta.isLargeTextEncoder) || enc.sizeBytes >= CATALOG.vramRules.largeTextEncoderBytes;
  });
  const hasLargeEncoderRisk =
    largeEncoders.length > 0 ||
    Boolean(archRule?.largeTextEncoderRisk) ||
    input.model.sizeBytes >= CATALOG.vramRules.largeTextEncoderBytes;

  if (isLowVram && hasLargeEncoderRisk) {
    const overlap = CATALOG.vramRules.recommendedVaeTileOverlap;
    const tileSize = CATALOG.vramRules.recommendedVaeTileSize;
    const currentTiling = input.sdPreset?.vae_tiling === true;
    const currentClipCpu = input.sdPreset?.clip_on_cpu === true;
    const currentVaeCpu = input.sdPreset?.vae_on_cpu === true;

    recommendedSdPreset = {
      vae_tiling: true,
      vae_tile_size: tileSize,
      vae_tile_overlap: overlap,
      clip_on_cpu: true,
      ...(currentVaeCpu ? { vae_on_cpu: true } : {}),
    };

    const encDesc =
      largeEncoders.length > 0
        ? `대용량 텍스트 인코더(${largeEncoders.map((e) => e.displayName).join(', ')})`
        : `${modelMeta.architectureLabel || input.model.displayName} 대용량 모델`;
    const vramGb = (vramTotalMb / 1024).toFixed(1);

    if (!currentTiling) {
      pushAdvisory({
        code: 'low_vram_vae_tiling',
        severity: 'warn',
        relation: 'recommendsPreset',
        title: `8GB 이하 VRAM 환경에서는 VAE 타일링(겹침 ${overlap})을 권장합니다`,
        message: `${encDesc}와 ${vramGb}GB VRAM 조합에서는 메모리 부족을 막기 위해 VAE 타일링(타일 ${tileSize}, 겹침 ${overlap}) 활성화를 권장합니다.${!currentClipCpu ? ' 필요 시 텍스트 인코더 CPU 유지(clip_on_cpu) 또는 VAE CPU 유지(vae_on_cpu)도 함께 고려해 주세요.' : ''}`,
      });
    } else if (!currentClipCpu && !currentVaeCpu) {
      pushAdvisory({
        code: 'low_vram_cpu_offload',
        severity: 'info',
        relation: 'recommendsPreset',
        title: '8GB 이하 VRAM 여유 확보 팁 (CPU 유지 옵션)',
        message: `${encDesc}와 ${vramGb}GB VRAM 조합에서 메모리 부족이 발생하면 텍스트 인코더 CPU 유지 또는 VAE CPU 유지 옵션을 선택적으로 켜 보세요.`,
      });
    }
  }

  return {
    domain: 'image-generation',
    ...(modelMeta.architecture ? { matchedArchitecture: modelMeta.architecture } : {}),
    ...(modelMeta.architectureLabel ? { matchedArchitectureLabel: modelMeta.architectureLabel } : {}),
    warnings,
    advisories,
    ...(recommendedPreset ? { recommendedPreset } : {}),
    ...(recommendedSdPreset ? { recommendedSdPreset } : {}),
  };
}
