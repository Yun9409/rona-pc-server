import test from 'node:test';
import assert from 'node:assert/strict';

import {
  encodeWav16BitMono,
  mergeWavBuffersWithVariableSilence,
  parseWavBuffer,
  prepareKoreanTtsChunks,
  resolvePcEmotionSpeed,
  splitPcTextWithProsodyPauses,
  stripEmotionTags,
} from '../dist/lib.mjs';

test('1. Hidden [[EMO:...]] tags are completely stripped before PC TTS chunking', () => {
  const raw = '[[EMO:contempt:0.85]] 흥, 겨우 그 정도야? [[EMO:serious:0.7]] 다시 해 봐.';
  assert.equal(stripEmotionTags(raw), '흥, 겨우 그 정도야?  다시 해 봐.');
  const chunks = prepareKoreanTtsChunks(raw, { readNarration: false });
  assert.ok(chunks.length >= 1);
  for (const c of chunks) {
    assert.equal(c.includes('EMO'), false, `chunk leaked emotion tag: ${c}`);
    assert.equal(c.includes('[['), false, `chunk leaked bracket: ${c}`);
  }
});

test('2. Prosody pause splitter divides at ..., —, !, ? transitions within 200~450ms', () => {
  const segs = splitPcTextWithProsodyPauses('잠깐만... 정말이야? — 아니, 말도 안 돼!', 1.0);
  assert.ok(segs.length >= 3, `expected >= 3 prosody segments, got ${segs.length}`);
  for (let i = 0; i < segs.length - 1; i += 1) {
    assert.ok(
      segs[i].pauseAfterMs >= 200 && segs[i].pauseAfterMs <= 450,
      `pause ${segs[i].pauseAfterMs}ms must stay in 200~450ms`
    );
  }
  assert.equal(segs[segs.length - 1].pauseAfterMs, 0);
});

test('3. Dynamic emotion speed modulation stays safely within ±10% of base rate', () => {
  const fast = resolvePcEmotionSpeed('laugh', 1.0, 1.0);
  assert.ok(fast.effectiveRate > 1.0 && fast.effectiveRate <= 1.1);

  const cool = resolvePcEmotionSpeed('contempt', 0.9, 1.0);
  assert.ok(cool.effectiveRate < 1.0 && cool.effectiveRate >= 0.9);

  const slow = resolvePcEmotionSpeed('intimate', 1.0, 1.0);
  assert.ok(slow.effectiveRate < 1.0 && slow.effectiveRate >= 0.9);

  const customBase = resolvePcEmotionSpeed('happy', 0.8, 1.2);
  assert.ok(customBase.effectiveRate > 1.2 && customBase.effectiveRate <= 1.32);
});

test('4. mergeWavBuffersWithVariableSilence inserts exact variable silence padding between chunks', () => {
  const sr = 16000;
  const toneA = new Float32Array(1600).fill(0.25); // 100ms
  const toneB = new Float32Array(1600).fill(-0.25); // 100ms
  const toneC = new Float32Array(1600).fill(0.15); // 100ms

  const wavA = encodeWav16BitMono(toneA, sr);
  const wavB = encodeWav16BitMono(toneB, sr);
  const wavC = encodeWav16BitMono(toneC, sr);

  // Gap A->B = 350ms (5600 samples), Gap B->C = 220ms (3520 samples)
  const merged = mergeWavBuffersWithVariableSilence([wavA, wavB, wavC], [350, 220, 0], sr);
  const decoded = parseWavBuffer(merged);
  assert.ok(decoded);
  assert.equal(decoded.sampleRate, sr);
  const expectedSamples = 1600 * 3 + 5600 + 3520;
  assert.equal(decoded.samples.length, expectedSamples);
  // Check silence inside gap 1
  assert.equal(decoded.samples[1600 + 1000], 0);
});
