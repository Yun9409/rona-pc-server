import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import {
  compareDesktopVersions,
  compressExcessiveWavSilence,
  encodeWav16BitMono,
  normalizeEllipsisForTts,
  parseWavBuffer,
  prepareKoreanTtsChunks,
  SERVER_VERSION,
  splitPcTextWithProsodyPauses,
} from '../dist/lib.mjs';

function makeTone(durationSec, sr, freq = 440, amp = 0.25) {
  const n = Math.round(durationSec * sr);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i += 1) {
    out[i] = Math.sin((2 * Math.PI * freq * i) / sr) * amp;
  }
  return out;
}

function concat(arrs) {
  const total = arrs.reduce((a, b) => a + b.length, 0);
  const out = new Float32Array(total);
  let pos = 0;
  for (const a of arrs) {
    out.set(a, pos);
    pos += a.length;
  }
  return out;
}

function findLongestSilenceMs(samples, sr, threshold = 0.008) {
  const frameSize = Math.round(sr * 0.02);
  let cur = 0;
  let maxFrames = 0;
  for (let s = 0; s + frameSize <= samples.length; s += frameSize) {
    let sumSq = 0;
    for (let i = 0; i < frameSize; i += 1) {
      const v = samples[s + i];
      sumSq += v * v;
    }
    if (Math.sqrt(sumSq / frameSize) < threshold) {
      cur += 1;
      if (cur > maxFrames) maxFrames = cur;
    } else {
      cur = 0;
    }
  }
  return maxFrames * 20;
}

describe('Patch v1.0.71 TTS ellipsis normalization & WAV silence compression', () => {
  it('1. Server version is at least 1.0.71', () => {
    assert.ok(compareDesktopVersions(SERVER_VERSION, '1.0.71') >= 0, `unexpected SERVER_VERSION=${SERVER_VERSION}`);
  });

  it('2. Normalizes mid-sentence and trailing ellipses and removes ellipsis from prepared chunks', () => {
    assert.equal(normalizeEllipsisForTts('잠깐만... 정말이야?'), '잠깐만, 정말이야?');
    assert.equal(normalizeEllipsisForTts('저기…… 있잖아.. 사실은...'), '저기, 있잖아, 사실은.');
    assert.equal(normalizeEllipsisForTts('설마…! 진짜야...?'), '설마! 진짜야?');
    assert.equal(normalizeEllipsisForTts('...그래, 미안해...'), '그래, 미안해.');
    assert.equal(normalizeEllipsisForTts('버전 1.0... 좋아'), '버전 1.0, 좋아');

    const chunks = prepareKoreanTtsChunks('음... 오늘 말이야…… 3.5도라서 꽤 춥네...', {
      maxChunkChars: 160,
    });
    assert.equal(chunks.length, 1);
    assert.equal(/\.\.|…/.test(chunks[0]), false, `ellipsis leaked: ${chunks[0]}`);
    assert.equal(chunks[0], '음, 오늘 말이야, 3.5도라서 꽤 춥네.');
  });

  it('3. Prevents unnecessary chunk splitting on ellipsis within single-chunk budget', () => {
    const text = '잠깐만... 정말이야? 그럼... 같이 걸어갈래... 아니면 카페에 갈래?';
    const segs = splitPcTextWithProsodyPauses(text, 1.0, {
      maxChunkChars: 160,
      splitOnEllipsis: false,
      normalizeEllipsis: true,
    });
    assert.equal(segs.length, 1);
    assert.equal(segs[0].pauseAfterMs, 0);
    assert.equal(/\.\.|…/.test(segs[0].text), false, `ellipsis leaked: ${segs[0].text}`);
    assert.equal(segs[0].text, '잠깐만, 정말이야? 그럼, 같이 걸어갈래, 아니면 카페에 갈래?');
  });

  it('4. Compresses excessive leading, trailing, and >550ms internal WAV silence to <= 400ms', () => {
    const sr = 24000;
    const leadSil = new Float32Array(Math.round(sr * 1.2));
    const speechA = makeTone(0.4, sr, 440, 0.25);
    const hugeInternalSil = new Float32Array(Math.round(sr * 10.0));
    const speechB = makeTone(0.4, sr, 520, 0.25);
    const trailSil = new Float32Array(Math.round(sr * 2.5));

    const inputWav = encodeWav16BitMono(
      concat([leadSil, speechA, hugeInternalSil, speechB, trailSil]),
      sr
    );
    const compressed = compressExcessiveWavSilence(inputWav);
    const decoded = parseWavBuffer(compressed);
    assert.ok(decoded);
    assert.equal(decoded.sampleRate, sr);

    const outSec = decoded.samples.length / sr;
    assert.ok(outSec < 1.6, `expected compressed duration < 1.6s, got ${outSec.toFixed(3)}s`);
    assert.ok(outSec > 1.2, `speech energy should be preserved, got ${outSec.toFixed(3)}s`);

    const longestSil = findLongestSilenceMs(decoded.samples, sr);
    assert.ok(longestSil <= 400, `expected longest silence <= 400ms, got ${longestSil}ms`);
    assert.ok(longestSil >= 320, `expected natural pause ~360ms preserved, got ${longestSil}ms`);
  });

  it('5. Leaves short natural internal pauses (<= 550ms) and compact edges untouched', () => {
    const sr = 24000;
    const wav = encodeWav16BitMono(
      concat([
        new Float32Array(Math.round(sr * 0.04)),
        makeTone(0.3, sr, 440, 0.25),
        new Float32Array(Math.round(sr * 0.3)),
        makeTone(0.3, sr, 440, 0.25),
        new Float32Array(Math.round(sr * 0.1)),
      ]),
      sr
    );
    const out = compressExcessiveWavSilence(wav);
    assert.equal(out.length, wav.length);
  });
});
