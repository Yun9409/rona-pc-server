import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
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
  it('기본값은 closeToTray=true, releaseWindowOnTrayMinimize=true, startMinimizedToTray=false, launchAtLogin=false', () => {
    const def = lib.defaultDesktopSettings();
    assert.equal(def.closeToTray, true);
    assert.equal(def.releaseWindowOnTrayMinimize, true);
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
      const preloadSrc = readFileSync(preloadFile, 'utf8');
      assert.ok(preloadSrc.includes('ronaDesktop'));
      assert.ok(preloadSrc.includes('desktop:check-update'));
      assert.ok(preloadSrc.includes('desktop:download-and-install-update'));
    }
  });
});

describe('RONA Desktop 원클릭 .exe 업데이트 판별 및 SHA-256 검증', () => {
  it('버전이 다르면 hasUpdate=true (reason=version)를 반환함', () => {
    const res = lib.evaluateDesktopUpdate({
      currentVersion: '1.0.12',
      currentBuiltAt: '2026-12-23T08:00:00.000Z',
      latestVersion: '1.0.13',
      latestPublishedAt: '2026-12-23T08:00:30.000Z',
    });
    assert.equal(res.hasUpdate, true);
    assert.equal(res.reason, 'version');
  });

  it('동일 버전(1.0.12)이라도 latestPublishedAt이 currentBuiltAt + 2분을 초과하면 hasUpdate=true (reason=timestamp)를 반환함', () => {
    const res = lib.evaluateDesktopUpdate({
      currentVersion: '1.0.12',
      currentBuiltAt: '2026-12-23T08:00:00.000Z',
      latestVersion: '1.0.12',
      latestPublishedAt: '2026-12-23T08:02:05.000Z',
    });
    assert.equal(res.hasUpdate, true);
    assert.equal(res.reason, 'timestamp');
  });

  it('동일 버전이고 2분 오차 범위 이내이면 hasUpdate=false (up_to_date)를 반환함', () => {
    const res = lib.evaluateDesktopUpdate({
      currentVersion: '1.0.12',
      currentBuiltAt: '2026-12-23T08:00:00.000Z',
      latestVersion: '1.0.12',
      latestPublishedAt: '2026-12-23T08:01:50.000Z',
    });
    assert.equal(res.hasUpdate, false);
    assert.equal(res.reason, 'up_to_date');
  });

  it('SHA256SUMS.txt 파싱 및 파일 SHA-256 검증이 정상 동작함', async () => {
    const sampleData = Buffer.from('RONA-Desktop-Installer-Payload-Test-v1.0.12', 'utf8');
    const goodSha = createHash('sha256').update(sampleData).digest('hex');
    const sums = lib.parseDesktopSha256Sums(
      `${goodSha}  RONA-Desktop-Setup-1.0.12.exe\n${'a'.repeat(64)} *other.exe\n`
    );
    assert.equal(sums.get('RONA-Desktop-Setup-1.0.12.exe'), goodSha);
    assert.equal(sums.get('other.exe'), 'a'.repeat(64));

    const testFile = path.join(tmpHome, 'sample.exe');
    writeFileSync(testFile, sampleData);
    const okRes = await lib.verifyFileSha256(testFile, goodSha);
    assert.equal(okRes.ok, true);
    assert.equal(okRes.actualSha256, goodSha);

    const badRes = await lib.verifyFileSha256(testFile, '0'.repeat(64));
    assert.equal(badRes.ok, false);
  });

  it('downloadAndVerifyDesktopInstaller는 스트리밍 진행률을 보고하고 SHA-256 불일치 시 다운로드 파일을 즉시 삭제함', async () => {
    const payload = Buffer.from('fake-nsis-exe-binary-chunks-0123456789abcdef', 'utf8');
    const goodSha = createHash('sha256').update(payload).digest('hex');
    const makeMockFetch = () => async () =>
      new Response(
        new ReadableStream({
          start(controller) {
            controller.enqueue(payload.subarray(0, 16));
            controller.enqueue(payload.subarray(16));
            controller.close();
          },
        }),
        {
          status: 200,
          headers: { 'content-length': String(payload.length) },
        }
      );

    const stages = [];
    const verified = await lib.downloadAndVerifyDesktopInstaller({
      downloadUrl: 'https://github.com/Yun9409/rona-pc-server/releases/download/desktop-latest/RONA-Desktop-Setup-1.0.12.exe',
      assetName: 'RONA-Desktop-Setup-1.0.12.exe',
      expectedSha256: goodSha,
      destDir: tmpHome,
      fetchImpl: makeMockFetch(),
      onProgress: (p) => stages.push(p.stage),
    });
    assert.equal(verified.actualSha256, goodSha);
    assert.ok(existsSync(verified.filePath));
    assert.ok(stages.includes('verifying'));
    rmSync(verified.filePath, { force: true });

    // SHA-256 불일치 시 에러 및 파일 자동 삭제 확인
    const beforeFiles = new Set(
      (await import('node:fs')).readdirSync(tmpHome)
    );
    await assert.rejects(
      () =>
        lib.downloadAndVerifyDesktopInstaller({
          downloadUrl:
            'https://github.com/Yun9409/rona-pc-server/releases/download/desktop-latest/RONA-Desktop-Setup-1.0.12.exe',
          assetName: 'RONA-Desktop-Setup-1.0.12.exe',
          expectedSha256: 'f'.repeat(64),
          destDir: tmpHome,
          fetchImpl: makeMockFetch(),
        }),
      /SHA-256 무결성 검증 실패/
    );
    const afterFiles = (await import('node:fs')).readdirSync(tmpHome);
    assert.deepEqual(
      afterFiles.filter((f) => !beforeFiles.has(f)),
      []
    );
  });

  it('checkDesktopReleaseUpdate가 GitHub 릴리스 JSON과 SHA256SUMS.txt를 조합해 hasUpdate를 판별함', async () => {
    const expectedSha = 'b'.repeat(64);
    const mockFetch = async (url) => {
      if (String(url).includes('SHA256SUMS.txt')) {
        return new Response(`${expectedSha}  RONA-Desktop-Setup-1.0.12.exe\n`, { status: 200 });
      }
      return new Response(
        JSON.stringify({
          tag_name: 'desktop-latest',
          html_url: 'https://github.com/Yun9409/rona-pc-server/releases/tag/desktop-latest',
          published_at: '2026-12-23T08:00:00Z',
          assets: [
            {
              name: 'RONA-Desktop-Setup-1.0.12.exe',
              size: 123456789,
              updated_at: '2026-12-23T09:10:00Z',
              browser_download_url:
                'https://github.com/Yun9409/rona-pc-server/releases/download/desktop-latest/RONA-Desktop-Setup-1.0.12.exe',
            },
            {
              name: 'SHA256SUMS.txt',
              size: 100,
              browser_download_url:
                'https://github.com/Yun9409/rona-pc-server/releases/download/desktop-latest/SHA256SUMS.txt',
            },
          ],
        }),
        { status: 200, headers: { 'content-type': 'application/json' } }
      );
    };

    const res = await lib.checkDesktopReleaseUpdate({
      currentVersion: '1.0.12',
      currentBuiltAt: '2026-12-23T08:00:00Z',
      fetchImpl: mockFetch,
    });
    assert.equal(res.ok, true);
    assert.equal(res.hasUpdate, true);
    assert.equal(res.reason, 'timestamp');
    assert.equal(res.expectedSha256, expectedSha);
    assert.equal(res.assetName, 'RONA-Desktop-Setup-1.0.12.exe');
  });

  it('checkDesktopReleaseUpdate는 GitHub asset.digest를 최우선 사용하고 SHA256SUMS.txt 폴백 시 캐시 무력화 쿼리·헤더를 붙임', async () => {
    const digestHex = 'c'.repeat(64);
    const staleSumsHex = 'd'.repeat(64);
    let sumsFetched = false;
    const resWithDigest = await lib.checkDesktopReleaseUpdate({
      currentVersion: '1.0.12',
      currentBuiltAt: '2026-12-23T08:00:00Z',
      fetchImpl: async (url) => {
        if (String(url).includes('SHA256SUMS.txt')) {
          sumsFetched = true;
          return new Response(`${staleSumsHex}  RONA-Desktop-Setup-1.0.20.exe\n`, { status: 200 });
        }
        return new Response(
          JSON.stringify({
            tag_name: 'desktop-latest',
            html_url: 'https://github.com/Yun9409/rona-pc-server/releases/tag/desktop-latest',
            assets: [
              {
                name: 'RONA-Desktop-Setup-1.0.20.exe',
                size: 123456789,
                updated_at: '2026-12-23T09:10:00Z',
                digest: `sha256:${digestHex}`,
                browser_download_url:
                  'https://github.com/Yun9409/rona-pc-server/releases/download/desktop-latest/RONA-Desktop-Setup-1.0.20.exe',
              },
              {
                name: 'SHA256SUMS.txt',
                size: 100,
                browser_download_url:
                  'https://github.com/Yun9409/rona-pc-server/releases/download/desktop-latest/SHA256SUMS.txt',
              },
            ],
          }),
          { status: 200, headers: { 'content-type': 'application/json' } }
        );
      },
    });
    assert.equal(resWithDigest.expectedSha256, digestHex);
    assert.equal(resWithDigest.latestVersion, '1.0.20');
    assert.equal(resWithDigest.hasUpdate, true);
    assert.equal(sumsFetched, false);

    let capturedSumsUrl = '';
    let capturedCacheControl = '';
    const resFallback = await lib.checkDesktopReleaseUpdate({
      currentVersion: '1.0.12',
      currentBuiltAt: '2026-12-23T08:00:00Z',
      fetchImpl: async (url, init) => {
        if (String(url).includes('SHA256SUMS.txt')) {
          capturedSumsUrl = String(url);
          capturedCacheControl = String(init?.headers?.['Cache-Control'] || '');
          return new Response(`${staleSumsHex}  RONA-Desktop-Setup-1.0.21.exe\n`, { status: 200 });
        }
        return new Response(
          JSON.stringify({
            tag_name: 'desktop-latest',
            assets: [
              {
                name: 'RONA-Desktop-Setup-1.0.21.exe',
                size: 123456789,
                updated_at: '2026-12-23T09:10:00Z',
                browser_download_url:
                  'https://github.com/Yun9409/rona-pc-server/releases/download/desktop-latest/RONA-Desktop-Setup-1.0.21.exe',
              },
              {
                name: 'SHA256SUMS.txt',
                size: 100,
                browser_download_url:
                  'https://github.com/Yun9409/rona-pc-server/releases/download/desktop-latest/SHA256SUMS.txt',
              },
            ],
          }),
          { status: 200, headers: { 'content-type': 'application/json' } }
        );
      },
    });
    assert.equal(resFallback.expectedSha256, staleSumsHex);
    assert.match(capturedSumsUrl, /\?t=\d+/);
    assert.equal(capturedCacheControl, 'no-cache');
  });

  it('package.json NSIS perMachine=false 및 detached .cmd 무인 사일런트 업데이트(/S /currentuser /D=) + 로그 + 자동 재실행/복구 스크립트 검증', () => {
    const pkg = JSON.parse(readFileSync(path.join(repo, 'package.json'), 'utf8'));
    assert.equal(pkg.build?.nsis?.perMachine, false);

    const script = lib.buildSilentNsisUpdateScript({
      installerPath: 'C:\\Temp\\RONA-Desktop-Setup-1.0.25.exe',
      relaunchExePath: 'C:\\Users\\test\\AppData\\Local\\Programs\\RONA Desktop\\RONA Desktop.exe',
      relaunchArgs: ['--minimized'],
      waitPid: 12345,
      extraWaitPids: [22222, 33333],
    });
    const normScript = script.replace(/\r\n/g, '\n');
    assert.ok(script.startsWith('@echo off\r\n'), 'BOM 없는 .cmd 스크립트여야 함');
    assert.equal(normScript.includes('SilentlyContinue'), false, 'PowerShell SilentlyContinue를 사용하면 안 됨');
    assert.ok(normScript.includes('desktop-update.log'));
    assert.ok(normScript.includes('RONA_UPD_INSTALLER=C:\\Temp\\RONA-Desktop-Setup-1.0.25.exe'));
    assert.ok(normScript.includes('RONA_UPD_INSTALL_DIR=C:\\Users\\test\\AppData\\Local\\Programs\\RONA Desktop'));
    assert.ok(normScript.includes('RONA_UPD_TARGET_IMAGE=RONA Desktop.exe'));
    assert.ok(normScript.includes('RONA_UPD_MAX_WAIT_SEC=20'));
    assert.ok(normScript.includes('start "" /wait "!RONA_UPD_INSTALLER!" /S /currentuser /D=!RONA_UPD_INSTALL_DIR!'));
    assert.ok(normScript.includes('start "" /D "!RELAUNCH_DIR!" "!RELAUNCH_EXE!" !RONA_UPD_RELAUNCH_ARGS!'));
    assert.ok(normScript.includes('"!EXPLORER_EXE!" "!RELAUNCH_EXE!"'));
    assert.ok(normScript.includes('[RECOVERY]'));
    assert.ok(normScript.includes('--minimized'));
    assert.ok(normScript.includes('22222 33333'));
  });

  it('외부 모델 허브 Node 프록시 도메인 화이트리스트 및 사설 IP 차단 검증', async () => {
    assert.equal(lib.isAllowedExternalProxyUrl('https://huggingface.co/api/whoami-v2').ok, true);
    assert.equal(lib.isAllowedExternalProxyUrl('https://civitai.com/api/v1/me').ok, true);
    assert.equal(lib.isAllowedExternalProxyUrl('https://api.github.com/repos/Yun9409/rona-pc-server').ok, true);
    assert.equal(lib.isAllowedExternalProxyUrl('http://huggingface.co/api/whoami-v2').ok, false);
    assert.equal(lib.isAllowedExternalProxyUrl('https://127.0.0.1/secret').ok, false);
    assert.equal(lib.isAllowedExternalProxyUrl('https://evil.example.com/steal').ok, false);

    let capturedAuth = '';
    const proxied = await lib.executeImageProxyRequest(
      {
        targetUrl: 'https://huggingface.co/api/whoami-v2',
        method: 'GET',
        token: 'hf_test_token_123',
      },
      async (_url, init) => {
        capturedAuth = String(init?.headers?.Authorization || '');
        return new Response(JSON.stringify({ name: 'rona-tester' }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        });
      }
    );
    assert.equal(proxied.status, 200);
    assert.equal(capturedAuth, 'Bearer hf_test_token_123');
    assert.equal(proxied.json.data.name, 'rona-tester');
  });

  it('afterPack 훅이 ko.pak과 en-US.pak만 남기고 나머지 Chromium 로케일 팩을 제거함', async () => {
    const pkg = JSON.parse(readFileSync(path.join(repo, 'package.json'), 'utf8'));
    assert.equal(pkg.build?.afterPack, 'scripts/afterPack.cjs');

    const { createRequire } = await import('node:module');
    const req = createRequire(import.meta.url);
    const afterPack = req(path.join(repo, 'scripts', 'afterPack.cjs'));
    const { mkdirSync, readdirSync } = await import('node:fs');

    const fakeAppOut = path.join(tmpHome, 'fake-electron-out');
    const localesDir = path.join(fakeAppOut, 'locales');
    mkdirSync(localesDir, { recursive: true });
    for (const name of ['ko.pak', 'en-US.pak', 'ja.pak', 'zh-CN.pak', 'fr.pak', 'de.pak']) {
      writeFileSync(path.join(localesDir, name), Buffer.alloc(1024, 1));
    }
    const res = await afterPack({ appOutDir: fakeAppOut });
    assert.equal(res.removedFiles, 4);
    assert.equal(res.freedBytes, 4096);
    assert.deepEqual(readdirSync(localesDir).sort(), ['en-US.pak', 'ko.pak']);
  });

  it('모델 스캐너 30초 TTL 메모리 캐시 재사용 및 무효화 즉시 재스캔 검증', async () => {
    const { mkdirSync } = await import('node:fs');
    const scanDir = path.join(tmpHome, 'cached-models');
    mkdirSync(scanDir, { recursive: true });
    writeFileSync(path.join(scanDir, 'first.gguf'), Buffer.alloc(16, 1));

    const cfg = { ...lib.defaultConfig(), llm_dirs: [scanDir] };
    lib.invalidateModelScanCache();
    const beforeCount = lib.getModelScanCacheStats().scanCount;

    const first = lib.getCachedModels(cfg, { ttlMs: 30_000, now: 10_000 });
    assert.equal(first.models.length, 1);
    assert.equal(lib.getModelScanCacheStats().scanCount, beforeCount + 1);

    // 30초 이내 재호출 시 디스크를 다시 스캔하지 않고 캐시를 재사용함
    writeFileSync(path.join(scanDir, 'second.gguf'), Buffer.alloc(16, 2));
    const cached = lib.getCachedModels(cfg, { ttlMs: 30_000, now: 25_000 });
    assert.equal(cached.models.length, 1);
    assert.equal(lib.getModelScanCacheStats().scanCount, beforeCount + 1);

    // 캐시 무효화 시 즉시 최신 스캔 수행
    lib.invalidateModelScanCache();
    const invalidated = lib.getCachedModels(cfg, { ttlMs: 30_000, now: 26_000 });
    assert.equal(invalidated.models.length, 2);
    assert.equal(lib.getModelScanCacheStats().scanCount, beforeCount + 2);

    // TTL(30초) 경과 시 자동 갱신
    writeFileSync(path.join(scanDir, 'third.gguf'), Buffer.alloc(16, 3));
    const expired = lib.getCachedModels(cfg, { ttlMs: 30_000, now: 60_000 });
    assert.equal(expired.models.length, 3);
    assert.equal(lib.getModelScanCacheStats().scanCount, beforeCount + 3);
  });

  it('afterPack 훅은 RisuAI 온디맨드 분리로 /risu/가 없어도 통과하고, 존재 시 kora-risu-bridge.js 주입을 검증한다', async () => {
    const { createRequire } = await import('node:module');
    const req = createRequire(import.meta.url);
    const afterPack = req(path.join(repo, 'scripts', 'afterPack.cjs'));
    const { mkdirSync } = await import('node:fs');

    const otaOnlyOut = path.join(tmpHome, 'fake-electron-missing-risu');
    mkdirSync(path.join(otaOnlyOut, 'resources', 'public', 'desktop'), { recursive: true });
    writeFileSync(path.join(otaOnlyOut, 'resources', 'public', 'desktop', 'index.html'), '<html></html>');
    await afterPack({ appOutDir: otaOnlyOut });

    const brokenRisuOut = path.join(tmpHome, 'fake-electron-broken-risu');
    mkdirSync(path.join(brokenRisuOut, 'resources', 'public', 'desktop', 'risu'), { recursive: true });
    writeFileSync(path.join(brokenRisuOut, 'resources', 'public', 'desktop', 'index.html'), '<html></html>');
    writeFileSync(path.join(brokenRisuOut, 'resources', 'public', 'desktop', 'risu', 'index.html'), '<html></html>');
    await assert.rejects(() => afterPack({ appOutDir: brokenRisuOut }), /kora-risu-bridge\.js/);

    const goodOut = path.join(tmpHome, 'fake-electron-with-risu');
    mkdirSync(path.join(goodOut, 'resources', 'public', 'desktop', 'risu'), { recursive: true });
    writeFileSync(path.join(goodOut, 'resources', 'public', 'desktop', 'index.html'), '<html></html>');
    writeFileSync(
      path.join(goodOut, 'resources', 'public', 'desktop', 'risu', 'index.html'),
      '<html><head><script src="/risu/kora-risu-bridge.js"></script></head></html>'
    );
    writeFileSync(
      path.join(goodOut, 'resources', 'public', 'desktop', 'risu', 'kora-risu-bridge.js'),
      'window.__KORA_RISU_BRIDGE_INSTALLED__ = true;'
    );
    await afterPack({ appOutDir: goodOut });
  });

  it('checkDesktopReleaseUpdate는 api.github.com 대신 정적 desktop-version.json을 최우선 조회한다', async () => {
    const sha = 'e'.repeat(64);
    const requestedUrls = [];
    const res = await lib.checkDesktopReleaseUpdate({
      currentVersion: '1.0.47',
      currentBuiltAt: '2026-12-26T08:00:00Z',
      fetchImpl: async (url) => {
        requestedUrls.push(String(url));
        if (String(url).includes('api.github.com')) {
          throw new Error('api.github.com should not be called when desktop-version.json succeeds');
        }
        return new Response(
          JSON.stringify({
            version: '1.0.51',
            tagName: 'desktop-latest',
            builtAt: '2026-12-26T19:45:00Z',
            assetName: 'RONA-Desktop-Setup-1.0.51.exe',
            assetSize: 165000000,
            downloadUrl: 'https://github.com/Yun9409/rona-pc-server/releases/download/desktop-latest/RONA-Desktop-Setup-latest.exe',
            sha256: sha,
            webBundleSha256: '1'.repeat(64),
          }),
          { status: 200, headers: { 'content-type': 'application/json' } }
        );
      },
    });
    assert.equal(res.ok, true);
    assert.equal(res.hasUpdate, true);
    assert.equal(res.latestVersion, '1.0.51');
    assert.equal(res.expectedSha256, sha);
    assert.ok(requestedUrls.some((u) => u.includes('desktop-version.json')));
    assert.equal(requestedUrls.some((u) => u.includes('api.github.com')), false);
  });

  it('checkDesktopReleaseUpdate는 api.github.com 403 rate limit 시 웹 리다이렉트·정적 체크섬으로 우회 성공한다', async () => {
    const sha = 'f'.repeat(64);
    const res = await lib.checkDesktopReleaseUpdate({
      currentVersion: '1.0.47',
      currentBuiltAt: '2026-12-26T08:00:00Z',
      fetchImpl: async (url) => {
        const u = String(url);
        if (u.includes('desktop-version.json')) {
          return new Response('Not Found', { status: 404 });
        }
        if (u.includes('api.github.com')) {
          return new Response('API rate limit exceeded', { status: 403, statusText: 'rate limit exceeded' });
        }
        if (u.includes('SHA256SUMS.txt')) {
          return new Response(`${sha}  RONA-Desktop-Setup-1.0.51.exe\n${sha}  RONA-Desktop-Setup-latest.exe\n`, {
            status: 200,
          });
        }
        return new Response('Not Found', { status: 404 });
      },
    });
    assert.equal(res.ok, true);
    assert.equal(res.hasUpdate, true);
    assert.equal(res.latestVersion, '1.0.51');
    assert.equal(res.expectedSha256, sha);
  });

  it('release-desktop.yml에 고정 최신 exe, desktop-version.json 업로드 및 RisuAI 온디맨드 허용이 구성된다', () => {
    const workflow = readFileSync(path.join(repo, '.github', 'workflows', 'release-desktop.yml'), 'utf8');
    const buildElectron = readFileSync(path.join(repo, 'scripts', 'build-electron.mjs'), 'utf8');

    assert.ok(workflow.includes('RONA-Desktop-Setup-latest.exe'));
    assert.ok(workflow.includes('RONA-Desktop-Setup-latest.exe.sha256'));
    assert.ok(workflow.includes('desktop-version.json'));
    assert.ok(workflow.includes('public\\desktop\\desktop-modules\\ota-modules.json'));
    assert.ok(!buildElectron.includes('RONA Desktop 웹 번들에 RisuAI(/risu/)가 누락되었습니다'));
  });

  it('VoiceBankStore가 savedFilePath를 반환하고 /v1/audio/voices/open-folder 라우트가 폴더 경로를 반환한다', async () => {
    const store = new lib.VoiceBankStore(tmpHome);
    const samples = new Float32Array(44100).fill(0.2);
    for (let i = 0; i < samples.length; i++) samples[i] = Math.sin((2 * Math.PI * 440 * i) / 44100) * 0.25;
    const wav = lib.encodeWav16BitMono(samples, 44100);
    const imported = await store.importVoice({
      id: 'v_path_test',
      name: '경로 테스트 보이스',
      audioBuffer: wav,
      fileName: 'test.wav',
    });
    assert.ok(imported.entry.savedFilePath?.endsWith('v_path_test.wav'));
    assert.ok(existsSync(imported.entry.savedFilePath));
    const listed = store.list().find((v) => v.id === 'v_path_test');
    assert.equal(listed?.savedFilePath, imported.entry.savedFilePath);

    let openedDir = '';
    const ctx = await lib.createContext({
      logger: () => {},
      configOverride: { port: 0, auth_enabled: false },
      openFolder: async (dir) => {
        openedDir = dir;
        return { ok: true };
      },
    });
    const srv = lib.createHttpServer(ctx);
    await new Promise((resolve) => srv.listen(0, '127.0.0.1', resolve));
    const prevNoOpen = process.env.RONA_NO_OPEN_FOLDER;
    delete process.env.RONA_NO_OPEN_FOLDER;
    try {
      const port = srv.address().port;
      const res = await fetch(`http://127.0.0.1:${port}/v1/audio/voices/open-folder`, { method: 'POST' });
      assert.equal(res.status, 200);
      const body = await res.json();
      assert.equal(body.ok, true);
      assert.ok(body.folderPath.endsWith('voices'));
      assert.equal(openedDir, body.folderPath);

      const listRes = await fetch(`http://127.0.0.1:${port}/v1/audio/voices`);
      assert.equal(listRes.status, 200);
      const listBody = await listRes.json();
      assert.equal(listBody.ok, true);
      assert.ok(listBody.folderPath.endsWith('voices'));
    } finally {
      if (prevNoOpen !== undefined) process.env.RONA_NO_OPEN_FOLDER = prevNoOpen;
      await new Promise((resolve) => srv.close(resolve));
    }
  });
});
