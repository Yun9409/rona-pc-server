// 테스트용 sd-server 대역: --help, TCP 대기, /sdapi/v1/loras, /sdapi/v1/txt2img(구조화 lora 검증·진행률 출력 포함)을 흉내 냅니다.
import http from 'node:http';
import { appendFileSync, existsSync, readdirSync, realpathSync, statSync, writeFileSync } from 'node:fs';
import path from 'node:path';

const argv = process.argv.slice(2);
const HELP = `
usage: sd-server [options]
  -m, --model PATH
  --diffusion-model PATH
  --high-noise-diffusion-model PATH
  --vae PATH
  --tae PATH
  --taesd-preview-only
  --clip_l PATH
  --clip_g PATH
  --t5xxl PATH
  --llm PATH
  --clip_vision PATH
  --tokenizer PATH
  --upscale-model PATH
  --hires-upscalers-dir DIR
  --lora-model-dir DIR
  --model-dir DIR
  --listen-ip IP
  --listen-port PORT
  --attn-type TYPE
  --flash-attn MODE
  --diffusion-fa
  --offload-to-cpu
  --clip-on-cpu
  --vae-on-cpu
  --vae-tiling
  --vae-tile-size [X]x[Y]
  --vae-tile-overlap FLOAT
  --type TYPE
  --prediction PRED
  --vae-format FMT
  --rng RNG
  --tensor-type-rules RULES
  --conditioning-cache-size N
  --batched-cfg MODE
  --lora-apply-mode MODE
  -t, --threads N
`;
if (argv.includes('--help')) {
  console.log(HELP);
  process.exit(0);
}
const get = (flag) => {
  const i = argv.indexOf(flag);
  return i >= 0 ? argv[i + 1] : undefined;
};
const getAll = (flag) => {
  const out = [];
  for (let i = 0; i < argv.length - 1; i += 1) {
    if (argv[i] === flag) out.push(argv[i + 1]);
  }
  return out;
};
const port = Number(get('--listen-port'));
const loraDirArg = get('--lora-model-dir');
const hiresUpscalersDirArg = get('--hires-upscalers-dir');
const modelDirArgs = getAll('--model-dir');
const logDir = process.env.MOCK_LOG_DIR;
if (logDir) {
  writeFileSync(`${logDir}/sd-args.json`, JSON.stringify(argv));
  writeFileSync(`${logDir}/sd-pid.txt`, String(process.pid));
  appendFileSync(`${logDir}/events.log`, `sd-start ${Date.now()}\n`);
  process.on('exit', () => {
    try {
      appendFileSync(`${logDir}/events.log`, `sd-exit ${Date.now()}\n`);
    } catch {}
  });
}

function isInside(root, target) {
  const rel = path.relative(root, target);
  return rel !== '' && !rel.startsWith('..') && !path.isAbsolute(rel);
}

function computeRootId(dirPath) {
  const norm = path.resolve(dirPath).replace(/\\/g, '/');
  const key = process.platform === 'win32' ? norm.toLowerCase() : norm;
  let hash = 14695981039346656037n;
  for (const b of Buffer.from(key, 'utf8')) {
    hash ^= BigInt(b);
    hash = (hash * 1099511628211n) & 0xffffffffffffffffn;
  }
  return `@${hash.toString(16).padStart(16, '0')}`;
}

function scanLoras() {
  const roots = [];
  if (loraDirArg) {
    roots.push({ dir: path.resolve(loraDirArg), primary: true });
  } else {
    modelDirArgs.forEach((md, idx) => {
      const absMd = path.resolve(md);
      if (!existsSync(absMd)) return;
      for (const ent of readdirSync(absMd, { withFileTypes: true })) {
        if (!ent.isDirectory()) continue;
        const low = ent.name.toLowerCase();
        if (low === 'loras' || low === 'lora') {
          roots.push({ dir: path.join(absMd, ent.name), primary: idx === 0 && low === 'loras' });
        }
      }
    });
  }
  const out = [];
  for (const { dir, primary } of roots) {
    if (!existsSync(dir)) continue;
    const realRoot = realpathSync(dir);
    const rootId = computeRootId(realRoot);
    const walk = (cur) => {
      for (const ent of readdirSync(cur, { withFileTypes: true })) {
        const full = path.join(cur, ent.name);
        let canonical;
        try {
          canonical = realpathSync(full);
        } catch {
          continue;
        }
        // 실제 sd-server(runtime.cpp:408)와 동일하게 루트 밖을 가리키는 심볼릭 링크를 거부합니다.
        if (!isInside(realRoot, canonical)) {
          process.stderr.write(`[W] skipping inaccessible LoRA or path outside LoRA directory: ${full}\n`);
          continue;
        }
        const st = statSync(canonical);
        if (st.isDirectory()) {
          walk(full);
          continue;
        }
        if (!st.isFile()) continue;
        const ext = path.extname(ent.name).toLowerCase();
        if (!['.safetensors', '.gguf', '.ckpt', '.pt', '.pth', '.sft'].includes(ext)) continue;
        const rel = path.relative(realRoot, full).replace(/\\/g, '/');
        out.push({
          name: path.basename(ent.name, ext),
          path: primary ? rel : `${rootId}/${rel}`,
          display_path: rel,
          fullpath: canonical,
        });
      }
    };
    walk(realRoot);
  }
  return out;
}

function scanUpscalers() {
  const out = [
    { name: 'None', model: false },
    { name: 'Lanczos', model: false },
    { name: 'Nearest', model: false },
    { name: 'Latent', model: false },
  ];
  if (hiresUpscalersDirArg && existsSync(hiresUpscalersDirArg)) {
    for (const ent of readdirSync(hiresUpscalersDirArg, { withFileTypes: true })) {
      if (!ent.isFile()) continue;
      const ext = path.extname(ent.name).toLowerCase();
      if (!['.pth', '.pt', '.safetensors', '.gguf', '.ckpt'].includes(ext)) continue;
      out.push({ name: path.basename(ent.name, ext), model: true });
    }
  }
  return out;
}

const PNG_1x1 =
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';
const PNG_2x2 =
  'iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAEElEQVR42mP8z8AARAwMDAwAABMABf6P8a0AAAAASUVORK5CYII=';
// Minimal EBML WebM header + segment stub for unit testing binary container handling
const WEBM_STUB_B64 = Buffer.from([
  0x1a, 0x45, 0xdf, 0xa3, 0x9f, 0x42, 0x86, 0x81, 0x01, 0x42, 0xf7, 0x81, 0x01, 0x42, 0xf2, 0x81,
  0x04, 0x42, 0xf3, 0x81, 0x08, 0x42, 0x82, 0x84, 0x77, 0x65, 0x62, 0x6d, 0x42, 0x87, 0x81, 0x04,
]).toString('base64');

const vidJobs = new Map();
let vidSeq = 0;

const loadMs = Number(process.env.MOCK_SD_LOAD_MS || 300);
setTimeout(() => {
  const server = http.createServer((req, res) => {
    if (req.method === 'GET' && req.url === '/sdcpp/v1/capabilities') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(
        JSON.stringify({
          supported_modes: ['img_gen', 'vid_gen'],
          upscalers: scanUpscalers(),
          output_formats_by_mode: {
            img_gen: ['png', 'jpeg', 'webp'],
            vid_gen: ['webm', 'avi', 'webp'],
          },
        })
      );
      return;
    }
    if (req.method === 'POST' && req.url === '/sdcpp/v1/img_gen' && process.env.MOCK_SD_ENABLE_IMG_GEN === '1') {
      const chunks = [];
      req.on('data', (c) => chunks.push(c));
      req.on('end', () => {
        const body = JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}');
        if (logDir) writeFileSync(`${logDir}/sd-last-img-gen-body.json`, JSON.stringify(body));
        const hasInputImg = Boolean(body.init_image) || (Array.isArray(body.ref_images) && body.ref_images.length > 0);
        const imgCfg = body.sample_params?.guidance?.img_cfg;
        if (!hasInputImg && imgCfg !== undefined && Number(imgCfg) !== 1) {
          res.writeHead(400, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ error: { message: 'sample.guidance.img_cfg is not supported by this model with these inputs' } }));
          return;
        }
        vidSeq += 1;
        const id = `job_mock_img_${vidSeq}`;
        vidJobs.set(id, {
          id,
          kind: 'img_gen',
          status: 'completed',
          cancel_requested: false,
          step: Number(body.sample_params?.sample_steps || 4),
          total: Number(body.sample_params?.sample_steps || 4),
          format: 'png',
          resultB64: PNG_1x1,
        });
        res.writeHead(202, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ id, kind: 'img_gen', status: 'queued', poll_url: `/sdcpp/v1/jobs/${id}` }));
      });
      return;
    }
    if (req.method === 'POST' && req.url === '/sdcpp/v1/vid_gen') {
      const chunks = [];
      req.on('data', (c) => chunks.push(c));
      req.on('end', () => {
        const body = JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}');
        if (logDir) writeFileSync(`${logDir}/sd-last-vid-body.json`, JSON.stringify(body));
        vidSeq += 1;
        const id = `job_mock_vid_${vidSeq}`;
        const total = Number(body.sample_params?.sample_steps || 4);
        const stepMs = Number(process.env.MOCK_SD_STEP_MS || 80);
        const job = {
          id,
          kind: 'vid_gen',
          status: 'generating',
          cancel_requested: false,
          step: 0,
          total,
          fps: Number(body.fps || 16),
          frames: Number(body.video_frames || 17),
          format: body.output_format || 'webm',
          timer: null,
        };
        job.timer = setInterval(() => {
          if (job.cancel_requested) {
            clearInterval(job.timer);
            job.status = 'cancelled';
            return;
          }
          job.step += 1;
          process.stdout.write(`  |==========| ${job.step}/${total} - 0.08s/it\r`);
          if (job.step >= total) {
            clearInterval(job.timer);
            job.status = 'completed';
            process.stdout.write(`[I] video sampling completed\n`);
          }
        }, stepMs);
        vidJobs.set(id, job);
        res.writeHead(202, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ id, kind: 'vid_gen', status: 'queued', poll_url: `/sdcpp/v1/jobs/${id}` }));
      });
      return;
    }
    const jobMatch = (req.url || '').match(/^\/sdcpp\/v1\/jobs\/([\w-]+)(\/cancel)?$/);
    if (jobMatch) {
      const job = vidJobs.get(jobMatch[1]);
      if (!job) {
        res.writeHead(404, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: { message: 'job not found' } }));
        return;
      }
      if (jobMatch[2] === '/cancel' && req.method === 'POST') {
        job.cancel_requested = true;
        if (job.timer) clearInterval(job.timer);
        job.status = 'cancelled';
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ id: job.id, status: job.status, cancel_requested: true }));
        return;
      }
      if (!jobMatch[2] && req.method === 'GET') {
        const payload =
          job.kind === 'img_gen'
            ? {
                id: job.id,
                kind: 'img_gen',
                status: job.status,
                result: {
                  output_format: 'png',
                  mime_type: 'image/png',
                  images: [{ b64_json: job.resultB64 || PNG_1x1 }],
                },
              }
            : {
                id: job.id,
                kind: 'vid_gen',
                status: job.status,
                cancel_requested: job.cancel_requested,
                preview: job.status === 'generating' ? { pass: 1, step: job.step, total_steps: job.total } : null,
                result:
                  job.status === 'completed'
                    ? {
                        output_format: job.format,
                        mime_type: job.format === 'webm' ? 'video/webm' : 'video/x-msvideo',
                        fps: job.fps,
                        frame_count: job.frames,
                        b64_json: WEBM_STUB_B64,
                      }
                    : null,
                error: job.status === 'cancelled' ? { code: 'cancelled', message: 'job cancelled by client' } : null,
              };
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify(payload));
        return;
      }
    }
    if (req.method === 'GET' && req.url === '/sdapi/v1/loras') {
      const list = scanLoras().map(({ name, path: p, display_path }) => ({ name, path: p, display_path }));
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify(list));
      return;
    }
    if (req.method === 'POST' && req.url === '/sdcpp/v1/upscale') {
      const chunks = [];
      req.on('data', (c) => chunks.push(c));
      req.on('end', () => {
        const body = JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}');
        if (logDir) {
          writeFileSync(`${logDir}/sd-upscale-body.json`, JSON.stringify(body));
          writeFileSync(`${logDir}/sd-upscale-pid.txt`, String(process.pid));
        }
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ b64_json: PNG_2x2, width: 2, height: 2 }));
      });
      return;
    }
    if (req.method === 'POST' && (req.url === '/sdapi/v1/txt2img' || req.url === '/sdapi/v1/img2img')) {
      const chunks = [];
      req.on('data', (c) => chunks.push(c));
      req.on('end', () => {
        const body = JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}');
        if (Array.isArray(body.lora) && body.lora.length > 0) {
          const known = scanLoras();
          for (const item of body.lora) {
            const hit = known.find((k) => k.path === item.path);
            if (!hit) {
              res.writeHead(400, { 'Content-Type': 'application/json' });
              res.end(JSON.stringify({ error: `invalid lora path: ${item.path}` }));
              return;
            }
            process.stdout.write(`[I] LoRA applied: ${hit.fullpath} (multiplier=${item.multiplier})\n`);
            if (process.env.MOCK_SD_VERBOSE_LORA === '1') {
              for (let k = 1; k <= 12; k += 1) {
                process.stdout.write(`[I] lora tensor group ${k}/12 applied for ${hit.name} (492 / 492)\n`);
              }
            }
          }
        }
        if (logDir) writeFileSync(`${logDir}/sd-last-body.json`, JSON.stringify(body));
        const total = Number(body.steps || 4);
        const stepMs = Number(process.env.MOCK_SD_STEP_MS || 60);
        let step = 0;
        const timer = setInterval(() => {
          step += 1;
          process.stdout.write(`  |==========| ${step}/${total} - 0.06s/it\r`);
          if (step >= total) {
            clearInterval(timer);
            process.stdout.write(`[I] sampling completed, taking 0.24s\n`);
            res.writeHead(200, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({ images: [PNG_1x1], info: '' }));
          }
        }, stepMs);
        res.on('close', () => clearInterval(timer));
      });
      return;
    }
    res.writeHead(404);
    res.end();
  });
  server.listen(port, '127.0.0.1');
}, loadMs);
process.on('SIGTERM', () => process.exit(0));
