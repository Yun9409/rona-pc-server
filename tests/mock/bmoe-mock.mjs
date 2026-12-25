// 테스트용 bmoe-server 대역: v0.59.0 --help, /health, /api/info, /api/runs, /api/runs/load, /api/session/unload, /api/session/load, /v1/chat/completions
import http from 'node:http';
import { appendFileSync, writeFileSync } from 'node:fs';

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
  --cache-ceil-mb N
  --ubatch N
  --row-stream
  -ctk, --cache-type-k TYPE
  -ctv, --cache-type-v TYPE
  --prefill-device MODE
  --devices LIST
  --parent-pid PID
  --ctx-checkpoints N
  --mtp
  --mtp-head FILE
  --mtp-head-on-devices
  --no-mtp-head-on-devices
  --drafter
  --drafter-file FILE
  --drafter-on-devices
  --no-drafter-on-devices
  --ngram
  --draft N
  --mtp-p-min P
`;

if (argv.includes('--help')) {
  console.log(HELP);
  process.exit(0);
}

const get = (flag) => {
  const i = argv.indexOf(flag);
  return i >= 0 ? argv[i + 1] : undefined;
};

const mtpHead = get('--mtp-head') || get('--drafter-file') || '';
if (mtpHead && mtpHead.toLowerCase().includes('fail-mtp')) {
  console.error('[bmoe-server] error: incompatible external MTP/drafter model');
  process.exit(1);
}

const port = Number(get('--port'));
const modelPath = get('-m') || get('--model') || '';
const logDir = process.env.MOCK_BMOE_LOG_DIR;
const logEvent = (ev) => {
  if (!logDir) return;
  try {
    appendFileSync(`${logDir}/bmoe-events.log`, `${ev} pid=${process.pid}\n`);
  } catch {}
};

if (logDir) {
  writeFileSync(`${logDir}/bmoe-args.json`, JSON.stringify(argv));
  writeFileSync(`${logDir}/bmoe-pid.txt`, String(process.pid));
  logEvent('bmoe-start');
}

let sessionState = 'loaded';
const loadMs = Number(process.env.MOCK_BMOE_LOAD_MS || 0);
let ready = loadMs <= 0;
if (!ready) {
  setTimeout(() => {
    ready = true;
  }, loadMs);
}

console.log(`[bmoe-server] starting mock on port ${port}`);
console.error(`[bmoe-server] backend=cuda ready`);

const server = http.createServer((req, res) => {
  if (req.url === '/health') {
    const ok = ready && sessionState === 'loaded';
    res.writeHead(ok ? 200 : 503, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ status: ok ? 'ok' : 'empty', engine: 'bmoe' }));
    return;
  }
  if (req.method === 'GET' && req.url === '/api/info') {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ state: sessionState, model: sessionState === 'loaded' ? modelPath : null }));
    return;
  }
  if (req.method === 'GET' && req.url === '/api/runs') {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(
      JSON.stringify([
        {
          id: 'run-latest-1',
          loadable: true,
          model: modelPath,
          updated_at: Date.now(),
        },
      ])
    );
    return;
  }
  if (req.method === 'POST' && req.url === '/api/session/unload') {
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      if (process.env.MOCK_BMOE_FAIL_UNLOAD === '1') {
        res.writeHead(500, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: 'simulated unload error' }));
        return;
      }
      sessionState = 'empty';
      logEvent('bmoe-session-unload');
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ ok: true, state: 'empty' }));
    });
    return;
  }
  if (req.method === 'POST' && req.url === '/api/runs/load') {
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      const body = JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}');
      sessionState = 'loaded';
      ready = true;
      logEvent(`bmoe-runs-load:${body.id || ''}`);
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ ok: true, id: body.id || 'run-latest-1' }));
    });
    return;
  }
  if (req.method === 'POST' && req.url === '/api/session/load') {
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      sessionState = 'loaded';
      ready = true;
      logEvent('bmoe-session-load');
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ ok: true }));
    });
    return;
  }
  if (req.method === 'POST' && req.url === '/v1/chat/completions') {
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      const body = JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}');
      if (logDir) writeFileSync(`${logDir}/bmoe-last-body.json`, JSON.stringify(body));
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
