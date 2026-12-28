import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import { isSafeRelativePath, resolveModelRef } from '../dist/lib.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '..');

describe('Patch v1.0.70 Real-Device Bug Regressions — Web SD SageAttention & LoRA Absolute Path Safe Match', () => {
  it('1. Replaces legacy flash_attn / flash_attn_mode in public/settings/index.html SD_SECTIONS with single attn_type selector', () => {
    const html = readFileSync(path.join(root, 'public', 'settings', 'index.html'), 'utf8');
    const sdStart = html.indexOf('var SD_SECTIONS = [');
    const sdEnd = html.indexOf('// ───────── 폼 렌더러', sdStart);
    assert.ok(sdStart > 0 && sdEnd > sdStart, 'SD_SECTIONS block must exist');
    const sdBlock = html.slice(sdStart, sdEnd);

    assert.ok(sdBlock.includes("k: 'attn_type'"), 'SD_SECTIONS must expose attn_type selector');
    for (const mode of ['sage', 'sage2', 'sage2++', 'int8', 'off']) {
      assert.ok(sdBlock.includes(`'${mode}'`), `SD_SECTIONS attn_type must offer '${mode}'`);
    }
    assert.equal(sdBlock.includes("k: 'flash_attn'"), false, 'legacy flash_attn checkbox must be removed');
    assert.equal(sdBlock.includes("k: 'flash_attn_mode'"), false, 'legacy flash_attn_mode select must be removed');
    assert.ok(sdBlock.includes('이미지 생성 전용'), 'SD_SECTIONS attn_type must clarify image-generation-only scope');
  });

  it('2. resolveModelRef safely matches Android/Windows absolute LoRA paths by filename & stem against PC loras catalog while blocking traversal & arbitrary disk paths', () => {
    const catalog = {
      scannedAt: Date.now(),
      warnings: [],
      models: [
        {
          id: 'loras:112233445566',
          filename: 'AnimeStyleV2.safetensors',
          displayName: 'AnimeStyleV2',
          category: 'loras',
          relativePath: 'styles/AnimeStyleV2.safetensors',
          sizeBytes: 12345,
          modifiedAt: 1000,
          absolutePath: 'D:\\ComfyUI\\models\\loras\\styles\\AnimeStyleV2.safetensors',
          rootPath: 'D:\\ComfyUI\\models\\loras',
        },
        {
          id: 'loras:665544332211',
          filename: 'DetailEnhancer.safetensors',
          displayName: 'DetailEnhancer',
          category: 'loras',
          relativePath: 'DetailEnhancer.safetensors',
          sizeBytes: 23456,
          modifiedAt: 1000,
          absolutePath: 'D:\\ComfyUI\\models\\loras\\DetailEnhancer.safetensors',
          rootPath: 'D:\\ComfyUI\\models\\loras',
        },
        {
          id: 'llm:abcdef123456',
          filename: 'test-model-q4.gguf',
          displayName: 'test-model-q4',
          category: 'llm',
          relativePath: 'test-model-q4.gguf',
          sizeBytes: 99999,
          modifiedAt: 1000,
          absolutePath: 'D:\\ComfyUI\\models\\llm\\test-model-q4.gguf',
          rootPath: 'D:\\ComfyUI\\models\\llm',
        },
      ],
    };

    // Android absolute path -> matched by filename against registered PC loras catalog
    const androidHit = resolveModelRef(
      catalog,
      '/storage/emulated/0/Download/RONA/loras/AnimeStyleV2.safetensors',
      ['loras']
    );
    assert.equal(androidHit?.id, 'loras:112233445566');
    assert.equal(androidHit?.absolutePath, 'D:\\ComfyUI\\models\\loras\\styles\\AnimeStyleV2.safetensors');

    // Windows absolute path with different extension -> matched by stem against registered PC loras catalog
    const winStemHit = resolveModelRef(
      catalog,
      'C:\\Users\\phone\\Sync\\DetailEnhancer.pt',
      ['loras']
    );
    assert.equal(winStemHit?.id, 'loras:665544332211');

    // Direct loras: ID still takes top priority
    const directIdHit = resolveModelRef(catalog, 'loras:112233445566', ['loras']);
    assert.equal(directIdHit?.id, 'loras:112233445566');

    // Arbitrary unregistered absolute path must return null (never accesses disk)
    assert.equal(resolveModelRef(catalog, '/etc/passwd', ['loras']), null);
    assert.equal(resolveModelRef(catalog, 'C:\\Windows\\System32\\evil.safetensors', ['loras']), null);

    // Path traversal (..) must stay strictly blocked even if filename exists in loras catalog
    assert.equal(resolveModelRef(catalog, '../AnimeStyleV2.safetensors', ['loras']), null);
    assert.equal(resolveModelRef(catalog, '/storage/emulated/0/../AnimeStyleV2.safetensors', ['loras']), null);
    assert.equal(isSafeRelativePath('C:\\Users\\x\\AnimeStyleV2.safetensors'), false);

    // Non-lora categories keep strict absolute-path rejection
    assert.equal(resolveModelRef(catalog, 'C:\\other\\test-model-q4.gguf', ['llm']), null);
  });
});
