// 테스트용 llama-server 대역: --help, /health, /v1/chat/completions(SSE 포함)만 흉내 냅니다.
import http from 'node:http';
import { appendFileSync, existsSync, mkdirSync, writeFileSync } from 'node:fs';
import path from 'node:path';

const argv = process.argv.slice(2);
const HELP = `
usage: llama-server [options]
  -m,    --model FILE
  --host HOST
  --port PORT
  --no-webui
  --fit [on|off]
  -fitc, --fit-ctx N
  -ngl,  --gpu-layers, --n-gpu-layers N
  --cpu-moe
  --n-cpu-moe N
  --moe-cache-mib N
  -ot,   --override-tensor PATTERN
  --kv-offload, --no-kv-offload
  --mmap, --no-mmap
  --mlock
  --lazy-mode [auto|on|off]
  -sm,   --split-mode MODE
  -mg,   --main-gpu N
  -fa,   --flash-attn [on|off|auto]
  -ctk,  --cache-type-k TYPE
  -ctv,  --cache-type-v TYPE
  --swa-full
  -c,    --ctx-size N
  -b,    --batch-size N
  -ub,   --ubatch-size N
  -np,   --parallel N
  -t,    --threads N
  -tb,   --threads-batch N
  --prio N
  --spec-type TYPE [draft-mtp|mtp|ngram-mod]
  --spec-draft-model FILE
  -md,   --model-draft FILE
  --spec-draft-n-max N
  --draft-max N
  --spec-draft-p-min P
  --jinja, --no-jinja
  --chat-template-kwargs JSON
  --no-warmup
  --ctx-checkpoints N
  --slot-save-path DIR
  --embedding
  --pooling [none|mean|cls|last|rank]
`;

if (argv.includes('--help')) {
  console.log(HELP);
  process.exit(0);
}

const get = (flag) => {
  const i = argv.indexOf(flag);
  return i >= 0 ? argv[i + 1] : undefined;
};
const specDraftModel = get('--spec-draft-model') || get('--model-draft') || get('-md');
if (specDraftModel && specDraftModel.toLowerCase().includes('fail-mtp')) {
  console.error('error: incompatible external MTP assistant model');
  process.exit(1);
}
const port = Number(get('--port'));
const slotSavePath = get('--slot-save-path') || '';
const logDir = process.env.MOCK_LOG_DIR;
const isEmbeddingMode = argv.includes('--embedding');
if (logDir) {
  writeFileSync(`${logDir}/${isEmbeddingMode ? 'llama-embedding-args.json' : 'llama-args.json'}`, JSON.stringify(argv));
  writeFileSync(`${logDir}/${isEmbeddingMode ? 'llama-embedding-pid.txt' : 'llama-pid.txt'}`, String(process.pid));
  appendFileSync(`${logDir}/events.log`, `${isEmbeddingMode ? 'llama-embedding-start' : 'llama-start'} ${Date.now()}\n`);
  process.on('exit', () => {
    try {
      appendFileSync(`${logDir}/events.log`, `${isEmbeddingMode ? 'llama-embedding-exit' : 'llama-exit'} ${Date.now()}\n`);
    } catch {}
  });
}

const loadMs = Number(process.env.MOCK_LLAMA_LOAD_MS || 300);
let ready = false;
setTimeout(() => {
  ready = true;
}, loadMs);

const server = http.createServer((req, res) => {
  if (req.url === '/health') {
    res.writeHead(ready ? 200 : 503, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ status: ready ? 'ok' : 'loading model' }));
    return;
  }
  if (req.method === 'POST' && req.url?.startsWith('/slots/0?action=save')) {
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      const body = JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}');
      if (slotSavePath && body.filename) {
        mkdirSync(slotSavePath, { recursive: true });
        writeFileSync(path.join(slotSavePath, path.basename(String(body.filename))), Buffer.from('KVSLOT'));
      }
      if (logDir) appendFileSync(`${logDir}/events.log`, `slot-save ${body.filename || ''}\n`);
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ id_slot: 0, filename: body.filename || '', n_saved: 128 }));
    });
    return;
  }
  if (req.method === 'POST' && req.url?.startsWith('/slots/0?action=restore')) {
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      const body = JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}');
      const target = slotSavePath && body.filename ? path.join(slotSavePath, path.basename(String(body.filename))) : '';
      if (target && existsSync(target)) {
        if (logDir) appendFileSync(`${logDir}/events.log`, `slot-restore ${body.filename}\n`);
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ id_slot: 0, filename: body.filename, n_restored: 128 }));
      } else {
        res.writeHead(404, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: 'slot file not found' }));
      }
    });
    return;
  }
  if (req.method === 'POST' && req.url === '/v1/embeddings') {
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      const body = JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}');
      if (logDir) writeFileSync(`${logDir}/llama-embedding-last-body.json`, JSON.stringify(body));
      const inputs = Array.isArray(body.input) ? body.input : [String(body.input ?? '')];
      const data = inputs.map((text, index) => {
        const vec = new Array(8).fill(0);
        const s = String(text);
        for (let i = 0; i < s.length; i++) {
          const code = s.charCodeAt(i);
          vec[i % 8] += (code % 97) / 97;
          vec[(code + i) % 8] += 0.25;
        }
        const norm = Math.hypot(...vec) || 1;
        return {
          object: 'embedding',
          index,
          embedding: vec.map((v) => Number((v / norm).toFixed(6))),
        };
      });
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(
        JSON.stringify({
          object: 'list',
          data,
          model: body.model || 'bge-m3-q8_0',
          usage: {
            prompt_tokens: inputs.reduce((acc, s) => acc + Math.max(1, Math.ceil(String(s).length / 3)), 0),
            total_tokens: inputs.reduce((acc, s) => acc + Math.max(1, Math.ceil(String(s).length / 3)), 0),
          },
        })
      );
    });
    return;
  }
  if (req.method === 'POST' && req.url === '/v1/chat/completions') {
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      const body = JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}');
      if (logDir) writeFileSync(`${logDir}/llama-last-body.json`, JSON.stringify(body));
      const joinedMsgs = Array.isArray(body.messages)
        ? body.messages.map((m) => (typeof m?.content === 'string' ? m.content : '')).join('\n')
        : '';
      if (joinedMsgs.includes('__TRIGGER_EXCEED_CTX__')) {
        res.writeHead(400, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            error: {
              code: 400,
              message: 'request (9123 tokens) exceeds the available context size (4096 tokens), try increasing it',
              type: 'exceed_context_size_error',
              n_prompt_tokens: 9123,
              n_ctx: 4096,
            },
          })
        );
        return;
      }
      for (const field of ['repeat_last_n', 'dry_penalty_last_n', 'dry_allowed_length', 'min_keep']) {
        if (field in body && body[field] !== null && body[field] !== undefined) {
          const val = Number(body[field]);
          if (!Number.isFinite(val) || val < 0 || val > 2147483647) {
            res.writeHead(400, { 'Content-Type': 'application/json' });
            res.end(
              JSON.stringify({
                error: {
                  message: `Field '${field}': Value must be between 0 <= value <= 2147483647, but got ${body[field]}`,
                  type: 'invalid_request_error',
                  code: 400,
                },
              })
            );
            return;
          }
        }
      }
      if (body.stream) {
        res.writeHead(200, { 'Content-Type': 'text/event-stream' });
        const words = ['안녕', '하세요', ' 테스트', '입니다'];
        let i = 0;
        const timer = setInterval(() => {
          if (i < words.length) {
            res.write(`data: ${JSON.stringify({ choices: [{ delta: { content: words[i] } }] })}\n\n`);
            i += 1;
          } else {
            clearInterval(timer);
            res.write('data: [DONE]\n\n');
            res.end();
          }
        }, 40);
        res.on('close', () => clearInterval(timer));
      } else {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ choices: [{ message: { role: 'assistant', content: '안녕하세요 테스트입니다' } }] }));
      }
    });
    return;
  }
  res.writeHead(404);
  res.end();
});
server.listen(port, '127.0.0.1');
process.on('SIGTERM', () => process.exit(0));
