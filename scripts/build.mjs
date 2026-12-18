import { build } from 'esbuild';
import { mkdirSync } from 'node:fs';

mkdirSync('dist', { recursive: true });
const common = {
  bundle: true,
  platform: 'node',
  format: 'esm',
  target: 'node20',
  banner: {
    js: "import { createRequire as __cr } from 'node:module'; const require = __cr(import.meta.url);",
  },
  logLevel: 'info',
};
await build({ ...common, entryPoints: ['src/index.ts'], outfile: 'dist/server.mjs' });
await build({ ...common, entryPoints: ['src/lib.ts'], outfile: 'dist/lib.mjs' });
