import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  EMBEDDED_WATCHDOG_FAILURE_THRESHOLD,
  EMBEDDED_WATCHDOG_PING_TIMEOUT_MS,
  createEmbeddedWatchdogController,
  isServerWorkBusy,
} from '../dist/lib.mjs';

describe('Electron Watchdog 작업 보호 가드 검증', () => {
  it('핑 타임아웃이 12000ms 이상이고 연속 실패 임계치가 4회 이상이다', () => {
    assert.equal(EMBEDDED_WATCHDOG_PING_TIMEOUT_MS, 12_000);
    assert.ok(EMBEDDED_WATCHDOG_FAILURE_THRESHOLD >= 4);
  });

  it('sdRunning 또는 llmBusy 상태에서 연속 핑 실패가 6회 발생해도 재시작이 차단된다', async () => {
    let restartCount = 0;
    const sdCtrl = createEmbeddedWatchdogController({
      isBusy: () => isServerWorkBusy({ sdRunning: 1, llmBusy: false }),
      isListening: () => true,
      ping: async () => {
        throw new Error('timeout');
      },
      restart: () => {
        restartCount += 1;
      },
    });
    for (let i = 0; i < 6; i += 1) {
      assert.equal(await sdCtrl.tick(), 'busy');
    }
    assert.equal(restartCount, 0);
    assert.equal(sdCtrl.getConsecutiveFailures(), 0);

    const llmCtrl = createEmbeddedWatchdogController({
      isBusy: () => isServerWorkBusy({ sdRunning: 0, llmBusy: true }),
      isListening: () => true,
      ping: async () => ({ ok: false, status: 503 }),
      restart: () => {
        restartCount += 1;
      },
    });
    for (let i = 0; i < 6; i += 1) {
      assert.equal(await llmCtrl.tick(), 'busy');
    }
    assert.equal(restartCount, 0);
  });

  it('유휴 상태에서는 3회 연속 실패까지 재시작하지 않고 4회째에 1회만 재시작한다', async () => {
    let restartCount = 0;
    const ctrl = createEmbeddedWatchdogController({
      isBusy: () => false,
      isListening: () => true,
      ping: async () => ({ ok: false, status: 504 }),
      restart: () => {
        restartCount += 1;
      },
    });

    assert.equal(await ctrl.tick(), 'failure');
    assert.equal(await ctrl.tick(), 'failure');
    assert.equal(await ctrl.tick(), 'failure');
    assert.equal(restartCount, 0);
    assert.equal(await ctrl.tick(), 'restarted');
    assert.equal(restartCount, 1);
    assert.equal(ctrl.getConsecutiveFailures(), 0);
  });
});
