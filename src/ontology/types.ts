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
