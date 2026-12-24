// 테스트용 bmoe-server 대역: v0.59.0 --help, /health, /v1/chat/completions 및 stdout/stderr 로그를 흉내 냅니다.
import http from 'node:http';
import { writeFileSync } from 'node:fs';

const argv = process.argv.slice(2);
const HELP = `
usage: bmoe-server [options]
  --auto
  --no-auto
  --no-api-key
  --host HOST
  --port PORT
  -c, --ctx-size N
  -m, --model FILE
  --data-dir DIR
  --models-dir DIR
  -t, --threads N
  --threads-batch N
  --cache-mb N
  --prefill-device MODE
  --devices LIST
`;

if (argv.includes('--help')) {
  console.log(HELP);
  process.exit(0);
}

const get = (flag) => {
  const i = argv.indexOf(flag);
  return i >= 0 ? argv[i + 1] : undefined;
};

const port = Number(get('--port'));
const logDir = process.env.MOCK_BMOE_LOG_DIR;
if (logDir) {
  writeFileSync(`${logDir}/bmoe-args.json`, JSON.stringify(argv));
}

console.log(`[bmoe-server] starting mock on port ${port}`);
console.error(`[bmoe-server] backend=cuda ready`);

const server = http.createServer((req, res) => {
  if (req.url === '/health') {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ status: 'ok', engine: 'bmoe' }));
    return;
  }
  if (req.method === 'POST' && req.url === '/v1/chat/completions') {
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      const body = JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}');
      console.log(`[bmoe-server] completion request model=${body.model || 'unknown'}`);
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(
        JSON.stringify({
          choices: [{ message: { role: 'assistant', content: 'bmoe-ok' } }],
        })
      );
    });
    return;
  }
  res.writeHead(404);
  res.end();
});

server.listen(port, '127.0.0.1');
process.on('SIGTERM', () => process.exit(0));
