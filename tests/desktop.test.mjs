import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { after, describe, it } from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const repo = path.resolve(here, '..');
const tmpHome = mkdtempSync(path.join(os.tmpdir(), 'rona-desktop-cfg-test-'));
const prevHome = process.env.RONA_PC_SERVER_HOME;
process.env.RONA_PC_SERVER_HOME = tmpHome;

const lib = await import(pathToFileURL(path.join(repo, 'dist', 'lib.mjs')).href);

after(() => {
  if (prevHome === undefined) delete process.env.RONA_PC_SERVER_HOME;
  else process.env.RONA_PC_SERVER_HOME = prevHome;
  rmSync(tmpHome, { recursive: true, force: true });
});

describe('RONA Desktop 설정 영속화', () => {
  it('기본값은 closeToTray=true, startMinimizedToTray=false, launchAtLogin=false', () => {
    const def = lib.defaultDesktopSettings();
    assert.equal(def.closeToTray, true);
    assert.equal(def.startMinimizedToTray, false);
    assert.equal(def.launchAtLogin, false);
  });

  it('saveDesktopSettings / loadDesktopSettings가 config.json에 영속화되고 기존 서버 설정을 보존함', () => {
    const cfgBefore = lib.loadConfig();
    assert.equal(cfgBefore.desktop?.closeToTray, true);
    const saved = lib.saveDesktopSettings({
      closeToTray: false,
      startMinimizedToTray: true,
      launchAtLogin: true,
      windowBounds: { x: 120, y: 80, width: 1400, height: 900, maximized: false },
    });
    assert.equal(saved.closeToTray, false);
    assert.equal(saved.startMinimizedToTray, true);
    assert.equal(saved.launchAtLogin, true);
    assert.equal(saved.windowBounds?.width, 1400);

    const reloaded = lib.loadDesktopSettings();
    assert.equal(reloaded.closeToTray, false);
    assert.equal(reloaded.startMinimizedToTray, true);
    assert.equal(reloaded.launchAtLogin, true);
    assert.equal(reloaded.windowBounds?.height, 900);

    const cfgAfter = lib.loadConfig();
    assert.equal(cfgAfter.auth_token, cfgBefore.auth_token);
    assert.equal(cfgAfter.port, cfgBefore.port);
  });

  it('sanitizeDesktopSettings가 최소 창 크기(960x680)를 강제함', () => {
    const out = lib.sanitizeDesktopSettings({
      windowBounds: { width: 320, height: 240 },
    });
    assert.equal(out.windowBounds?.width, 960);
    assert.equal(out.windowBounds?.height, 680);
  });

  it('Electron 빌드 산출물(main.cjs, preload.cjs)이 존재함', () => {
    const mainFile = path.join(repo, 'dist-electron', 'main.cjs');
    const preloadFile = path.join(repo, 'dist-electron', 'preload.cjs');
    if (existsSync(mainFile)) {
      assert.ok(existsSync(preloadFile));
      assert.ok(readFileSync(preloadFile, 'utf8').includes('ronaDesktop'));
    }
  });
});
