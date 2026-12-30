import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');

describe('Batch 14.2 (rona-pc-server): idle audio/embedding preemption, parkedBmoe VRAM guard & defaults', () => {
  it('1. defaultEmbeddingConfig uses idleUnloadSec=180 and defaultSdPreset uses conditioning_cache_size=4', async () => {
    const lib = await import('../dist/lib.mjs');
    const embDef = lib.defaultEmbeddingConfig();
    assert.equal(embDef.idleUnloadSec, 180);

    const sdDef = lib.defaultSdPreset();
    assert.equal(sdDef.conditioning_cache_size, 4);
  });

  it('2. reclaimIdleAuxiliaryRuntimes preemptively stops idle audio.cpp & embedding-server while protecting active leases/requests', async () => {
    const lib = await import('../dist/lib.mjs');

    // (a) Both idle (leases=0, inFlight=0) -> both stopped
    let audioStopped = 0;
    let embStopped = 0;
    const resIdle = await lib.reclaimIdleAuxiliaryRuntimes('SD(test)', {
      isAudioRunning: () => true,
      getAudioLeaseCount: () => 0,
      getAudioBackend: () => 'cpu',
      stopAudio: async () => {
        audioStopped += 1;
      },
      isEmbeddingRunning: () => true,
      getEmbeddingInFlightCount: () => 0,
      stopEmbedding: async () => {
        embStopped += 1;
      },
    });
    assert.equal(resIdle.stoppedAudio, true);
    assert.equal(resIdle.stoppedEmbedding, true);
    assert.equal(audioStopped, 1);
    assert.equal(embStopped, 1);

    // (b) Active audio lease (leases=1) and active embedding request (inFlight=2) -> NEITHER stopped
    let audioStoppedBusy = 0;
    let embStoppedBusy = 0;
    const resBusy = await lib.reclaimIdleAuxiliaryRuntimes('LLM(test)', {
      isAudioRunning: () => true,
      getAudioLeaseCount: () => 1,
      getAudioBackend: () => 'cuda',
      stopAudio: async () => {
        audioStoppedBusy += 1;
      },
      isEmbeddingRunning: () => true,
      getEmbeddingInFlightCount: () => 2,
      stopEmbedding: async () => {
        embStoppedBusy += 1;
      },
    });
    assert.equal(resBusy.stoppedAudio, false);
    assert.equal(resBusy.stoppedEmbedding, false);
    assert.equal(audioStoppedBusy, 0);
    assert.equal(embStoppedBusy, 0);

    // (c) Mixed: audio busy (leases=1), embedding idle (inFlight=0) -> only embedding stopped
    let audioStoppedMixed = 0;
    let embStoppedMixed = 0;
    const resMixed = await lib.reclaimIdleAuxiliaryRuntimes('SD(mixed)', {
      isAudioRunning: () => true,
      getAudioLeaseCount: () => 1,
      getAudioBackend: () => 'cpu',
      stopAudio: async () => {
        audioStoppedMixed += 1;
      },
      isEmbeddingRunning: () => true,
      getEmbeddingInFlightCount: () => 0,
      stopEmbedding: async () => {
        embStoppedMixed += 1;
      },
    });
    assert.equal(resMixed.stoppedAudio, false);
    assert.equal(resMixed.stoppedEmbedding, true);
    assert.equal(audioStoppedMixed, 0);
    assert.equal(embStoppedMixed, 1);
  });

  it('3. shouldDiscardParkedBmoeForSdSwitch discards parkedBmoe immediately when VRAM headroom is insufficient', async () => {
    const lib = await import('../dist/lib.mjs');

    // Low free VRAM (< 4096 MB) -> discard immediately
    assert.equal(
      lib.shouldDiscardParkedBmoeForSdSwitch({
        gpu: { backend: 'cuda', vramTotalMb: 12288, vramFreeMb: 3200 },
        requiredSdBytes: 2 * 1024 * 1024 * 1024,
      }),
      true
    );

    // Free VRAM minus SD bundle leaves < 2048 MB -> discard immediately
    assert.equal(
      lib.shouldDiscardParkedBmoeForSdSwitch({
        gpu: { backend: 'cuda', vramTotalMb: 12288, vramFreeMb: 7000 },
        requiredSdBytes: 5.5 * 1024 * 1024 * 1024,
      }),
      true
    );

    // <= 12 GB GPU with heavy >= 6 GB SD bundle -> discard immediately
    assert.equal(
      lib.shouldDiscardParkedBmoeForSdSwitch({
        gpu: { backend: 'cuda', vramTotalMb: 12288, vramFreeMb: 11000 },
        requiredSdBytes: 6.5 * 1024 * 1024 * 1024,
      }),
      true
    );

    // Ample 24 GB GPU with 18 GB free and 4 GB SD model -> safe to keep parked
    assert.equal(
      lib.shouldDiscardParkedBmoeForSdSwitch({
        gpu: { backend: 'cuda', vramTotalMb: 24576, vramFreeMb: 18000 },
        requiredSdBytes: 4 * 1024 * 1024 * 1024,
      }),
      false
    );

    // CPU backend -> false
    assert.equal(
      lib.shouldDiscardParkedBmoeForSdSwitch({
        gpu: { backend: 'cpu', vramTotalMb: 0, vramFreeMb: 0 },
        requiredSdBytes: 8 * 1024 * 1024 * 1024,
      }),
      false
    );
  });

  it('4. vramManager wires stopAudioCppServer, getActiveAudioCppLeaseCount, stopEmbeddingServer & parkedBmoe discard', () => {
    const vramSrc = readFileSync(path.join(ROOT, 'src', 'vramManager.ts'), 'utf8').replace(/\r\n/g, '\n');
    assert.match(vramSrc, /getActiveAudioCppLeaseCount/);
    assert.match(vramSrc, /stopAudioCppServer/);
    assert.match(vramSrc, /stopEmbeddingServer/);
    assert.match(vramSrc, /getActiveEmbeddingRequestCount/);
    assert.match(vramSrc, /reclaimIdleAuxiliaryForModelLoad\(/);
    assert.match(vramSrc, /shouldDiscardParkedBmoeForSdSwitch\(/);
    assert.match(vramSrc, /discardParkedBmoeIfPresent\(/);
  });

  it('5. package.json, package-lock.json, and SERVER_VERSION remain synchronized (>= 1.0.86)', async () => {
    const lib = await import('../dist/lib.mjs');
    const pkg = JSON.parse(readFileSync(path.join(ROOT, 'package.json'), 'utf8'));
    const lock = JSON.parse(readFileSync(path.join(ROOT, 'package-lock.json'), 'utf8'));
    assert.equal(lock.version, pkg.version);
    assert.equal(lock.packages?.['']?.version, pkg.version);
    assert.equal(lib.SERVER_VERSION, pkg.version);
    assert.ok(lib.compareVersions(pkg.version, '1.0.86') >= 0);
  });
});
