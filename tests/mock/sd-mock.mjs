// 테스트용 sd-server 대역: --help, TCP 대기, /sdapi/v1/txt2img(진행률 출력 포함)을 흉내 냅니다.
import http from 'node:http';
import { appendFileSync, writeFileSync } from 'node:fs';

const argv = process.argv.slice(2);
const HELP = `
usage: sd-server [options]
  -m, --model PATH
  --diffusion-model PATH
  --vae PATH
  --clip_l PATH
  --clip_g PATH
  --t5xxl PATH
  --llm PATH
  --tokenizer PATH
  --lora-model-dir DIR
  --listen-ip IP
  --listen-port PORT
  --diffusion-fa
  --offload-to-cpu
  --clip-on-cpu
  --vae-on-cpu
  --vae-tiling
  --vae-tile-size [X]x[Y]
  --type TYPE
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
const port = Number(get('--listen-port'));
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
const PNG_1x1 =
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';

const loadMs = Number(process.env.MOCK_SD_LOAD_MS || 300);
setTimeout(() => {
  const server = http.createServer((req, res) => {
    if (req.method === 'POST' && (req.url === '/sdapi/v1/txt2img' || req.url === '/sdapi/v1/img2img')) {
      const chunks = [];
      req.on('data', (c) => chunks.push(c));
      req.on('end', () => {
        const body = JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}');
        if (logDir) writeFileSync(`${logDir}/sd-last-body.json`, JSON.stringify(body));
        const total = Number(body.steps || 4);
        const stepMs = Number(process.env.MOCK_SD_STEP_MS || 60);
        let step = 0;
        const timer = setInterval(() => {
          step += 1;
          process.stdout.write(`  |==========| ${step}/${total} - 0.06s/it\r`);
          if (step >= total) {
            clearInterval(timer);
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
