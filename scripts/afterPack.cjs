'use strict';

const fs = require('node:fs');
const path = require('node:path');

const KEEP_LOCALES = new Set(['ko.pak', 'en-us.pak']);

/**
 * electron-builder afterPack hook:
 * Strips unused Chromium locale .pak files from the packaged app,
 * keeping only ko.pak and en-US.pak to shrink the Windows NSIS installer.
 */
async function afterPack(context) {
  const appOutDir = context && context.appOutDir;
  if (!appOutDir) return { removedFiles: 0, freedBytes: 0 };

  const packagedDesktopIndex = path.join(appOutDir, 'resources', 'public', 'desktop', 'index.html');
  if (fs.existsSync(packagedDesktopIndex)) {
    const packagedRisuIndex = path.join(appOutDir, 'resources', 'public', 'desktop', 'risu', 'index.html');
    const packagedRisuBridge = path.join(appOutDir, 'resources', 'public', 'desktop', 'risu', 'kora-risu-bridge.js');
    if (fs.existsSync(packagedRisuIndex)) {
      if (!fs.existsSync(packagedRisuBridge)) {
        throw new Error(
          `[afterPack] Packaged /risu/ bundle is missing kora-risu-bridge.js: ${packagedRisuBridge}`
        );
      }
      const risuHtml = fs.readFileSync(packagedRisuIndex, 'utf8');
      if (!risuHtml.includes('kora-risu-bridge.js')) {
        throw new Error(`[afterPack] Packaged /risu/index.html is missing kora-risu-bridge.js injection`);
      }
      console.log('[afterPack] Verified optional packaged resources/public/desktop/risu/index.html & kora-risu-bridge.js');
    } else {
      console.log('[afterPack] Verified packaged resources/public/desktop/index.html (RisuAI is on-demand OTA)');
    }
  }

  const localesDir = path.join(appOutDir, 'locales');
  if (!fs.existsSync(localesDir)) {
    return { removedFiles: 0, freedBytes: 0 };
  }

  let removedFiles = 0;
  let freedBytes = 0;
  const entries = fs.readdirSync(localesDir, { withFileTypes: true });
  for (const ent of entries) {
    if (!ent.isFile()) continue;
    const lower = ent.name.toLowerCase();
    if (!lower.endsWith('.pak')) continue;
    if (KEEP_LOCALES.has(lower)) continue;

    const fullPath = path.join(localesDir, ent.name);
    try {
      const st = fs.statSync(fullPath);
      fs.unlinkSync(fullPath);
      removedFiles += 1;
      freedBytes += st.size;
    } catch (err) {
      console.warn(`[afterPack] Failed to remove locale ${ent.name}:`, err && err.message ? err.message : err);
    }
  }

  const freedMb = (freedBytes / (1024 * 1024)).toFixed(2);
  console.log(
    `[afterPack] Kept ko.pak & en-US.pak; pruned ${removedFiles} unused locale packs (${freedMb} MB freed)`
  );
  return { removedFiles, freedBytes };
}

module.exports = afterPack;
module.exports.default = afterPack;
module.exports.KEEP_LOCALES = KEEP_LOCALES;
