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
