/**
 * PC Server Voice Emotion Prosody & Safe Dynamic Speed Modulation
 * Mirrors RONA-AI's voiceEmotionProsody.ts so local PC TTS (ZONOS3-Mini / Supertonic-3)
 * delivers consistent prosody pauses (200~450ms) and ±5~10% emotion speed adjustments.
 */

import { normalizeEllipsisForTts } from './koreanSpeechNormalizer';

const EMO_TAG_GLOBAL_RE = /\[\[\s*EMO\s*:\s*([a-zA-Z0-9가-힣_-]{1,36})(?:\s*:\s*([0-9]*\.?[0-9]+))?\s*\]\]/gi;

export interface PcEmotionSpeedResult {
  normalizedEmotion: string;
  effectiveRate: number;
  speedDeltaRatio: number;
  pauseScale: number;
}

export interface PcProsodySegment {
  text: string;
  pauseAfterMs: number;
}

interface EmotionSpeedProfile {
  speedDelta: number; // Strictly within [-0.10, +0.10]
  pauseScale: number;
}

const PC_EMOTION_SPEED_PROFILES: Record<string, EmotionSpeedProfile> = {
  neutral: { speedDelta: 0.0, pauseScale: 1.0 },
  happy: { speedDelta: 0.06, pauseScale: 0.9 },
  laugh: { speedDelta: 0.09, pauseScale: 0.85 },
  shy: { speedDelta: -0.07, pauseScale: 1.15 },
  love: { speedDelta: -0.05, pauseScale: 1.1 },
  teasing: { speedDelta: 0.05, pauseScale: 0.95 },
  sad: { speedDelta: -0.08, pauseScale: 1.2 },
  angry: { speedDelta: 0.07, pauseScale: 0.88 },
  contempt: { speedDelta: -0.05, pauseScale: 1.08 },
  surprised: { speedDelta: 0.09, pauseScale: 0.85 },
  serious: { speedDelta: -0.04, pauseScale: 1.05 },
  fear: { speedDelta: 0.06, pauseScale: 0.92 },
  sleepy: { speedDelta: -0.09, pauseScale: 1.22 },
  // Sensitive expansion (7)
  seductive: { speedDelta: -0.08, pauseScale: 1.18 },
  flirty: { speedDelta: -0.03, pauseScale: 1.04 },
  flustered: { speedDelta: 0.05, pauseScale: 1.08 },
  mesmerized: { speedDelta: -0.08, pauseScale: 1.2 },
  pleading: { speedDelta: -0.06, pauseScale: 1.15 },
  intimate: { speedDelta: -0.09, pauseScale: 1.2 },
  afterglow: { speedDelta: -0.1, pauseScale: 1.22 },
};

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

export function stripEmotionTags(rawText: string): string {
  if (typeof rawText !== 'string' || !rawText) return '';
  return rawText
    .replace(EMO_TAG_GLOBAL_RE, '')
    .replace(/^[ \t]+\n/gm, '\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

export function resolvePcEmotionSpeed(
  emotion?: string | null,
  intensity?: number,
  baseRate = 1.0
): PcEmotionSpeedResult {
  const safeBase = Number.isFinite(baseRate) && baseRate > 0 ? clamp(baseRate, 0.5, 2.0) : 1.0;
  const normKey = String(emotion || '')
    .trim()
    .toLowerCase()
    .replace(/\s+/g, '_')
    .replace(/[^a-z0-9가-힣_-]+/g, '');
  const profile = PC_EMOTION_SPEED_PROFILES[normKey] || PC_EMOTION_SPEED_PROFILES.neutral;
  const safeIntensity =
    typeof intensity === 'number' && Number.isFinite(intensity) ? clamp(intensity, 0.1, 1.0) : 0.72;
  const scale = 0.45 + safeIntensity * 0.55;
  const speedDeltaRatio = clamp(profile.speedDelta * scale, -0.1, 0.1);
  const effectiveRate = Number(clamp(safeBase * (1 + speedDeltaRatio), 0.5, 2.0).toFixed(3));
  const pauseScale = Number(clamp(1 + (profile.pauseScale - 1) * scale, 0.82, 1.25).toFixed(2));

  return {
    normalizedEmotion: normKey || 'neutral',
    effectiveRate,
    speedDeltaRatio: Number(speedDeltaRatio.toFixed(4)),
    pauseScale,
  };
}

/**
 * Splits text at expressive punctuation boundaries (`...`/`…`, `—`/`--`, `!`/`?` transitions)
 * and attaches natural prosody pause durations strictly within 200~450ms.
 * When `options.maxChunkChars` is provided with `splitOnEllipsis: false`, text fitting inside
 * a single chunk is NOT split on ellipsis or punctuation to avoid serial re-synthesis gaps.
 */
export function splitPcTextWithProsodyPauses(
  rawText: string,
  pauseScale = 1.0,
  options?: {
    maxChunkChars?: number;
    splitOnEllipsis?: boolean;
    normalizeEllipsis?: boolean;
  }
): PcProsodySegment[] {
  const cleaned = stripEmotionTags(rawText);
  if (!cleaned) return [];

  const shouldNormalizeEllipsis = options?.normalizeEllipsis !== false;
  const finalizeText = (t: string) =>
    (shouldNormalizeEllipsis ? normalizeEllipsisForTts(t) : t).trim();

  const splitOnEllipsis = options?.splitOnEllipsis !== false;
  const maxChunkChars =
    typeof options?.maxChunkChars === 'number' &&
    Number.isFinite(options.maxChunkChars) &&
    options.maxChunkChars > 0
      ? Math.round(options.maxChunkChars)
      : 0;

  if (maxChunkChars > 0 && !splitOnEllipsis && cleaned.length <= maxChunkChars) {
    const normalized = finalizeText(cleaned);
    return normalized ? [{ text: normalized, pauseAfterMs: 0 }] : [];
  }

  const clampedScale = clamp(Number.isFinite(pauseScale) ? pauseScale : 1.0, 0.8, 1.25);
  const boundaryRe = splitOnEllipsis
    ? /(\.{3,}|…|—|--|[!?]{1,3})(["'”’)\]]*)(?=\s+\S|\S)/g
    : /(—|--|[!?]{1,3})(["'”’)\]]*)(?=\s+\S|\S)/g;
  const rawSegments: PcProsodySegment[] = [];

  let cursor = 0;
  let match: RegExpExecArray | null;
  while ((match = boundaryRe.exec(cleaned)) !== null) {
    const punct = match[1];
    const closingQuote = match[2] || '';
    const endIdx = match.index + punct.length + closingQuote.length;
    const ahead = cleaned.slice(endIdx);
    const hasTrailingText = /\S/.test(ahead);
    if (!hasTrailingText) continue;

    // For !/? only split on sentence/clause boundary followed by whitespace
    if (/^[!?]+$/.test(punct) && !/^\s+/.test(ahead)) {
      continue;
    }

    const segmentText = finalizeText(cleaned.slice(cursor, endIdx));
    if (!segmentText || !/[가-힣a-zA-Z0-9]/.test(segmentText)) {
      continue;
    }

    let basePause = 240;
    if (punct === '…' || /^\.{3,}$/.test(punct)) {
      basePause = 360;
    } else if (punct === '—' || punct === '--') {
      basePause = 310;
    } else if (/[!?]{2,}/.test(punct)) {
      basePause = 290;
    } else {
      basePause = 230;
    }

    const pauseAfterMs = Math.round(clamp(basePause * clampedScale, 200, 450));
    rawSegments.push({ text: segmentText, pauseAfterMs });

    const wsMatch = ahead.match(/^\s+/);
    cursor = endIdx + (wsMatch ? wsMatch[0].length : 0);
  }

  const tail = finalizeText(cleaned.slice(cursor));
  if (tail && /[가-힣a-zA-Z0-9]/.test(tail)) {
    rawSegments.push({ text: tail, pauseAfterMs: 0 });
  } else if (rawSegments.length > 0) {
    rawSegments[rawSegments.length - 1].pauseAfterMs = 0;
  }

  if (rawSegments.length === 0) {
    const normalized = finalizeText(cleaned);
    return normalized ? [{ text: normalized, pauseAfterMs: 0 }] : [];
  }
  return rawSegments;
}
