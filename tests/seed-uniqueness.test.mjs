import assert from 'node:assert/strict';
import path from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const repo = path.resolve(here, '..');
const lib = await import(new URL(`file:///${path.join(repo, 'dist', 'lib.mjs').replace(/\\/g, '/')}`).href);

describe('SD random seed resolution (seed < 0)', () => {
  it('assigns distinct positive seeds in 1..2147483647 for 3 consecutive negative-seed requests', () => {
    const seeds = [];
    let prev = null;
    for (let i = 0; i < 3; i++) {
      const s = lib.resolveUniqueSdSeed(-1, prev);
      assert.equal(Number.isInteger(s), true);
      assert.ok(s >= 1 && s <= 2147483647, `seed out of range: ${s}`);
      if (prev !== null) {
        assert.notEqual(s, prev, 'consecutive seed must not repeat previous seed');
      }
      seeds.push(s);
      prev = s;
    }
    assert.equal(new Set(seeds).size, 3, `expected 3 distinct seeds, got ${JSON.stringify(seeds)}`);
  });

  it('preserves explicit non-negative seed and handles undefined/NaN as random positive seed', () => {
    assert.equal(lib.resolveUniqueSdSeed(42, 42), 42);
    assert.equal(lib.resolveUniqueSdSeed(0, 0), 0);
    const s1 = lib.resolveUniqueSdSeed(undefined, null);
    const s2 = lib.resolveUniqueSdSeed(Number.NaN, s1);
    assert.ok(s1 >= 1 && s1 <= 2147483647);
    assert.ok(s2 >= 1 && s2 <= 2147483647);
    assert.notEqual(s1, s2);
  });
});
