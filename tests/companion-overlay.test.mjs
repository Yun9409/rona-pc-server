import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { after, describe, it } from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';
import vm from 'node:vm';

const here = path.dirname(fileURLToPath(import.meta.url));
const repo = path.resolve(here, '..');
const tmpHome = mkdtempSync(path.join(os.tmpdir(), 'rona-companion-overlay-test-'));
const prevHome = process.env.RONA_PC_SERVER_HOME;
process.env.RONA_PC_SERVER_HOME = tmpHome;

const lib = await import(pathToFileURL(path.join(repo, 'dist', 'lib.mjs')).href);

after(() => {
  if (prevHome === undefined) delete process.env.RONA_PC_SERVER_HOME;
  else process.env.RONA_PC_SERVER_HOME = prevHome;
  rmSync(tmpHome, { recursive: true, force: true });
});

describe('Stage 4 PC Desktop 플로팅 컴패니언 IPC 스키마 검증', () => {
  it('허용된 11종 액션만 통과하고 임의 URL·스크립트·알 수 없는 액션을 차단함', () => {
    const expectedActions = [
      'ping',
      'get-state',
      'open',
      'close',
      'set-bounds',
      'move-by',
      'set-always-on-top',
      'set-click-through',
      'set-roaming',
      'sync-state',
      'focus-main',
    ];
    assert.deepEqual([...lib.COMPANION_OVERLAY_ALLOWED_ACTIONS], expectedActions);

    assert.equal(
      lib.validateCompanionOverlayMessage({
        type: 'rona-desktop-companion:ping',
        requestId: 'req-1',
      }).ok,
      true
    );

    const openValid = lib.validateCompanionOverlayMessage({
      type: 'rona-desktop-companion:open',
      requestId: 'req-2',
      payload: {
        syncState: {
          characterId: 'char-1',
          characterName: '아로나',
          avatarPackId: 'pack-1',
          mood: 'happy',
          moodIntensity: 0.85,
          theme: 'dark',
          palette: 'arona',
          bubbleText: '안녕하세요!',
        },
        bounds: { x: 100, y: 120, width: 360, height: 480 },
      },
    });
    assert.equal(openValid.ok, true);

    // Unknown action blocked
    assert.equal(
      lib.validateCompanionOverlayMessage({
        type: 'rona-desktop-companion:open-external',
        requestId: 'req-3',
      }).ok,
      false
    );

    // Forbidden URL / script / command fields blocked anywhere in payload
    for (const badPayload of [
      { url: 'https://evil.example' },
      { href: 'javascript:alert(1)' },
      { script: 'process.exit(1)' },
      { code: 'require("child_process")' },
      { html: '<script>alert(1)</script>' },
      { command: 'calc.exe' },
      { syncState: { mood: 'happy', url: 'https://evil.example' } },
      { syncState: { eval: '1+1' } },
    ]) {
      const res = lib.validateCompanionOverlayMessage({
        type: 'rona-desktop-companion:open',
        requestId: 'req-bad',
        payload: badPayload,
      });
      assert.equal(res.ok, false);
    }

    // Wrong channel or missing requestId blocked
    assert.equal(
      lib.validateCompanionOverlayMessage({ type: 'other:ping', requestId: 'req-4' }).ok,
      false
    );
    assert.equal(
      lib.validateCompanionOverlayMessage({ type: 'rona-desktop-companion:ping', requestId: '' }).ok,
      false
    );

    // Invalid types rejected
    assert.equal(
      lib.validateCompanionOverlayPayload('move-by', { dx: Number.NaN, dy: 10 }).ok,
      false
    );
    assert.equal(
      lib.validateCompanionOverlayPayload('set-always-on-top', { alwaysOnTop: 'yes' }).ok,
      false
    );
    assert.equal(
      lib.validateCompanionOverlayPayload('set-click-through', { ignore: 1 }).ok,
      false
    );
    assert.equal(
      lib.validateCompanionOverlayPayload('set-roaming', { enabled: 'true' }).ok,
      false
    );
  });

  it('workArea 경계 클램핑이 최소 크기(220x280)와 다중 모니터 음수/양수 좌표를 안전하게 유지함', () => {
    const primaryWa = { x: 0, y: 0, width: 1920, height: 1040 };

    // Default size and bottom-right placement when x/y omitted
    const defBounds = lib.clampOverlayBoundsToWorkArea({}, primaryWa);
    assert.equal(defBounds.width, 360);
    assert.equal(defBounds.height, 480);
    assert.ok(defBounds.x >= 0 && defBounds.x + defBounds.width <= 1920);
    assert.ok(defBounds.y >= 0 && defBounds.y + defBounds.height <= 1040);

    // Oversized & out-of-bounds clamping
    const clampedHigh = lib.clampOverlayBoundsToWorkArea(
      { x: 5000, y: 3000, width: 120, height: 140 },
      primaryWa
    );
    assert.equal(clampedHigh.width, 220);
    assert.equal(clampedHigh.height, 280);
    assert.equal(clampedHigh.x, 1920 - 220);
    assert.equal(clampedHigh.y, 1040 - 280);

    // Negative secondary monitor coordinates
    const leftMonitorWa = { x: -1920, y: 0, width: 1920, height: 1040 };
    const clampedLeft = lib.clampOverlayBoundsToWorkArea(
      { x: -2400, y: -200, width: 360, height: 480 },
      leftMonitorWa
    );
    assert.equal(clampedLeft.x, -1920);
    assert.equal(clampedLeft.y, 0);
  });

  it('로밍 상태 머신이 경계에서 방향을 반전하고 일시 정지·고정 시 즉시 멈춤', () => {
    const wa = { x: 0, y: 0, width: 1000, height: 800 };

    // Moving right smoothly
    const s1 = lib.stepCompanionRoaming(
      { x: 200, y: 300, width: 360, height: 480, direction: 1, enabled: true, paused: false, speedPxPerSec: 60 },
      wa,
      100
    );
    assert.equal(s1.moved, true);
    assert.ok(s1.x > 200);
    assert.equal(s1.direction, 1);

    // Reaching right workArea edge flips direction to -1
    const sRight = lib.stepCompanionRoaming(
      { x: 620, y: 300, width: 360, height: 480, direction: 1, enabled: true, paused: false, speedPxPerSec: 120 },
      wa,
      100
    );
    assert.equal(sRight.x, 1000 - 360 - 16);
    assert.equal(sRight.direction, -1);

    // Reaching left workArea edge flips direction back to 1
    const sLeft = lib.stepCompanionRoaming(
      { x: 20, y: 300, width: 360, height: 480, direction: -1, enabled: true, paused: false, speedPxPerSec: 120 },
      wa,
      100
    );
    assert.equal(sLeft.x, 16);
    assert.equal(sLeft.direction, 1);

    // Hover / drag / bubble pause stops movement cleanly without changing direction
    const sPaused = lib.stepCompanionRoaming(
      { x: 240, y: 300, width: 360, height: 480, direction: 1, enabled: true, paused: true, speedPxPerSec: 60 },
      wa,
      100
    );
    assert.equal(sPaused.moved, false);
    assert.equal(sPaused.x, 240);
    assert.equal(sPaused.direction, 1);

    // Fixed toggle (enabled=false) stops movement immediately
    const sFixed = lib.stepCompanionRoaming(
      { x: 240, y: 300, width: 360, height: 480, direction: -1, enabled: false, paused: false, speedPxPerSec: 60 },
      wa,
      100
    );
    assert.equal(sFixed.moved, false);
    assert.equal(sFixed.x, 240);
  });

  it('companionOverlay 설정이 DesktopSettings에 영속화되고 호스트 HTML·버전·프리로드를 구성함', () => {
    assert.equal(lib.SERVER_VERSION, '1.0.109');
    const saved = lib.saveDesktopSettings({
      companionOverlay: {
        alwaysOnTop: false,
        roaming: true,
        clickThroughLocked: true,
        bounds: { x: 180, y: 220, width: 400, height: 520 },
      },
    });
    assert.equal(saved.companionOverlay?.alwaysOnTop, false);
    assert.equal(saved.companionOverlay?.roaming, true);
    assert.equal(saved.companionOverlay?.clickThroughLocked, true);
    assert.equal(saved.companionOverlay?.bounds?.width, 400);

    const reloaded = lib.loadDesktopSettings();
    assert.equal(reloaded.companionOverlay?.roaming, true);
    assert.equal(reloaded.companionOverlay?.bounds?.height, 520);

    const hostHtml = lib.buildCompanionOverlayHostHtml();
    assert.ok(hostHtml.includes('background: transparent !important'));
    assert.ok(hostHtml.includes('rona_extensions_v1'));
    assert.ok(hostHtml.includes('ronaCompanionOverlay'));
    assert.ok(hostHtml.includes('__RONA_COMPANION_OVERLAY__'));

    const mainSrc = readFileSync(path.join(repo, 'electron', 'main.ts'), 'utf8').replace(/\r\n/g, '\n');
    assert.ok(mainSrc.includes('/__companion-overlay__'));
    assert.ok(mainSrc.includes('companionOverlayPreload.cjs'));
    assert.ok(mainSrc.includes('컴패니언 로밍 모드'));
    assert.ok(mainSrc.includes('RONA 창으로 복귀'));

    const overlayPreloadOut = path.join(repo, 'dist-electron', 'companionOverlayPreload.cjs');
    if (existsSync(path.join(repo, 'dist-electron', 'main.cjs'))) {
      assert.ok(existsSync(overlayPreloadOut));
    }
  });

  it('buildCompanionOverlayHostHtml <script> 본문에 리터럴 닫는 태그가 0건이고 JS 구문 파싱이 100% 통과함', () => {
    const hostHtml = lib.buildCompanionOverlayHostHtml();
    const scriptMatches = [...hostHtml.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)];
    assert.equal(scriptMatches.length, 1, '오버레이 호스트 HTML에는 단일 <script> 블록만 존재해야 함');

    const scriptStart = hostHtml.indexOf('<script>');
    const lastScriptClose = hostHtml.lastIndexOf('</script>');
    assert.ok(scriptStart >= 0 && lastScriptClose > scriptStart);

    // Ensure the very first </script> after <script> IS the final closing tag (zero premature termination)
    const firstScriptClose = hostHtml.indexOf('</script>', scriptStart);
    assert.equal(
      firstScriptClose,
      lastScriptClose,
      '<script> 내부에 리터럴 </script>가 포함되어 조기 종료되면 안 됨'
    );

    const scriptBody = scriptMatches[0][1];
    assert.equal(/<\/script>/i.test(scriptBody), false, '스크립트 본문 내 리터럴 </script> 0건이어야 함');
    assert.equal(/<\/style>/i.test(scriptBody), false, '스크립트 본문 내 리터럴 </style> 0건이어야 함');
    assert.equal(scriptBody.includes('mount.innerHTML'), false, 'showFallbackNotice는 innerHTML 대신 DOM API를 사용해야 함');
    assert.ok(scriptBody.includes('document.createElement'));
    assert.ok(scriptBody.includes('textContent'));

    // Must parse cleanly with both vm.Script and Function constructor (0 syntax errors)
    assert.doesNotThrow(() => new vm.Script(scriptBody, { filename: 'companion-overlay-host.js' }));
    assert.doesNotThrow(() => new Function(scriptBody));
  });

  it('호스트 문서와 주입 CSS 모두 color-scheme: normal 을 통일 선언하고 Windows DWM 투명 옵션을 보장함', () => {
    const hostHtml = lib.buildCompanionOverlayHostHtml();

    // Host stylesheet must declare color-scheme: normal on html/body, #overlay-mount, and iframe
    const styleMatch = hostHtml.match(/<style>([\s\S]*?)<\/style>/i);
    assert.ok(styleMatch, '호스트 HTML에 <style> 블록이 존재해야 함');
    const hostCss = styleMatch[1];
    assert.match(hostCss, /html,\s*body\s*\{[\s\S]*?color-scheme:\s*normal;[\s\S]*?background:\s*transparent\s*!important;/i);
    assert.match(hostCss, /#overlay-mount\s*\{[\s\S]*?color-scheme:\s*normal;[\s\S]*?background:\s*transparent\s*!important;/i);
    assert.match(hostCss, /iframe\s*\{[\s\S]*?color-scheme:\s*normal;[\s\S]*?background:\s*transparent\s*!important;/i);
    assert.equal(/color-scheme:\s*dark/i.test(hostCss), false, '호스트 문서에 color-scheme: dark 불일치가 없어야 함');

    // Injected srcdoc CSS and bootstrap guard must also enforce color-scheme: normal !important
    assert.ok(
      hostHtml.includes('html,body,#root{color-scheme:normal!important;background:transparent!important;background-color:rgba(0,0,0,0)!important;}'),
      'inlineBundleSrcDoc 주입 CSS에 color-scheme:normal!important와 투명 배경이 포함되어야 함'
    );
    assert.ok(
      hostHtml.includes('setProperty("color-scheme","normal","important")'),
      '오버레이 부트스트랩 스크립트가 color-scheme: normal !important를 강제해야 함'
    );

    // Electron BrowserWindow options must stabilize Windows DWM alpha compositing
    const mainSrc = readFileSync(path.join(repo, 'electron', 'main.ts'), 'utf8').replace(/\r\n/g, '\n');
    assert.ok(mainSrc.includes('thickFrame: false'), 'companionOverlayWindow에 thickFrame: false가 선언되어야 함');
    assert.ok(mainSrc.includes("win.setBackgroundColor('#00000000')"), '창 생성 직후 투명 배경색이 강제 적용되어야 함');
    assert.ok(mainSrc.includes('colorSchemeMatched'), '스모크 검증에 호스트·iframe colorScheme 일치 검증이 포함되어야 함');
  });
});
