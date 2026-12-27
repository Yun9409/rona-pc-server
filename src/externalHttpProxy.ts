import net from 'node:net';

export const ALLOWED_EXTERNAL_PROXY_DOMAINS = [
  'huggingface.co',
  'hf.co',
  'civitai.com',
  'github.com',
  'githubusercontent.com',
  'openrouter.ai',
  'openai.com',
  'googleapis.com',
  'anthropic.com',
  'novelai.net',
  'elevenlabs.io',
] as const;

export interface ExternalHttpFetchRequest {
  url: string;
  method?: 'GET' | 'HEAD' | 'POST';
  headers?: Record<string, string>;
  body?: string;
  timeoutMs?: number;
  expectBinary?: boolean;
}

export interface ExternalHttpFetchResponse {
  ok: boolean;
  status: number;
  statusText: string;
  contentType: string;
  headers: Record<string, string>;
  text?: string;
  base64?: string;
  isBinary: boolean;
  error?: string;
}

export interface ImageProxyRequestBody {
  targetUrl?: string;
  method?: 'GET' | 'POST';
  token?: string;
  extraHeaders?: Record<string, unknown>;
  payload?: Record<string, unknown>;
  expectBinary?: boolean;
  timeoutMs?: number;
}

function isPrivateOrBlockedIp(hostname: string): boolean {
  const clean = hostname.replace(/^\[|\]$/g, '').toLowerCase();
  if (
    clean === 'localhost' ||
    clean === '::1' ||
    clean.endsWith('.local') ||
    clean.endsWith('.internal')
  ) {
    return true;
  }
  const ipVer = net.isIP(clean);
  if (ipVer === 4) {
    const parts = clean.split('.').map((p) => Number(p));
    if (parts[0] === 127 || parts[0] === 10 || parts[0] === 0) return true;
    if (parts[0] === 169 && parts[1] === 254) return true;
    if (parts[0] === 192 && parts[1] === 168) return true;
    if (parts[0] === 172 && parts[1] >= 16 && parts[1] <= 31) return true;
    return false;
  }
  if (ipVer === 6) {
    if (clean === '::1' || clean.startsWith('fc') || clean.startsWith('fd') || clean.startsWith('fe80:')) {
      return true;
    }
  }
  return false;
}

export function isAllowedExternalProxyUrl(rawUrl: string): {
  ok: boolean;
  parsed?: URL;
  reason?: string;
} {
  let parsed: URL;
  try {
    parsed = new URL(String(rawUrl || '').trim());
  } catch {
    return { ok: false, reason: '올바른 URL 형식이 아닙니다.' };
  }
  if (parsed.protocol !== 'https:') {
    return { ok: false, reason: '외부 모델 허브 프록시는 HTTPS 주소만 허용합니다.' };
  }
  const host = parsed.hostname.toLowerCase();
  if (!host || isPrivateOrBlockedIp(host)) {
    return { ok: false, reason: '로컬 또는 사설 네트워크 주소는 프록시할 수 없습니다.' };
  }
  const allowed = ALLOWED_EXTERNAL_PROXY_DOMAINS.some(
    (domain) => host === domain || host.endsWith(`.${domain}`)
  );
  if (!allowed) {
    return {
      ok: false,
      reason: `허용되지 않은 외부 도메인입니다: ${host}`,
    };
  }
  return { ok: true, parsed };
}

function sanitizeOutgoingHeaders(
  rawHeaders?: Record<string, unknown>
): Record<string, string> {
  const out: Record<string, string> = {};
  if (!rawHeaders || typeof rawHeaders !== 'object') return out;
  for (const [k, v] of Object.entries(rawHeaders)) {
    if (typeof v !== 'string') continue;
    const low = k.toLowerCase().trim();
    if (
      !low ||
      low === 'host' ||
      low === 'origin' ||
      low === 'connection' ||
      low === 'content-length' ||
      low === 'transfer-encoding'
    ) {
      continue;
    }
    out[k.trim()] = v;
  }
  return out;
}

const MAX_PROXY_RESPONSE_BYTES = 24 * 1024 * 1024;

export async function executeExternalHttpFetch(
  req: ExternalHttpFetchRequest,
  fetchImpl: typeof fetch = fetch
): Promise<ExternalHttpFetchResponse> {
  const check = isAllowedExternalProxyUrl(req.url);
  if (!check.ok || !check.parsed) {
    return {
      ok: false,
      status: 403,
      statusText: 'Forbidden',
      contentType: 'application/json',
      headers: {},
      isBinary: false,
      error: check.reason || '허용되지 않은 요청 주소입니다.',
    };
  }

  const method = req.method === 'POST' ? 'POST' : req.method === 'HEAD' ? 'HEAD' : 'GET';
  const headers = sanitizeOutgoingHeaders(req.headers);
  if (!Object.keys(headers).some((k) => k.toLowerCase() === 'user-agent')) {
    headers['User-Agent'] = 'RONA-Desktop/1.0';
  }
  const timeoutMs =
    typeof req.timeoutMs === 'number' && Number.isFinite(req.timeoutMs) && req.timeoutMs > 0
      ? Math.min(req.timeoutMs, 180_000)
      : 30_000;

  try {
    let currentUrl = check.parsed.toString();
    let response: Response | null = null;
    for (let hop = 0; hop <= 5; hop += 1) {
      const hopParsed = new URL(currentUrl);
      if (hopParsed.protocol !== 'https:' || isPrivateOrBlockedIp(hopParsed.hostname)) {
        return {
          ok: false,
          status: 403,
          statusText: 'Forbidden',
          contentType: 'application/json',
          headers: {},
          isBinary: false,
          error: '리다이렉트 대상이 안전하지 않아 요청을 중단했습니다.',
        };
      }
      // Cross-origin 리다이렉트 시 Authorization 헤더 누출 차단
      const hopHeaders =
        hop > 0 && hopParsed.hostname.toLowerCase() !== check.parsed.hostname.toLowerCase()
          ? Object.fromEntries(
              Object.entries(headers).filter(([k]) => k.toLowerCase() !== 'authorization')
            )
          : headers;
      response = await fetchImpl(currentUrl, {
        method,
        headers: hopHeaders,
        body: method === 'POST' ? req.body : undefined,
        redirect: 'manual',
        signal: AbortSignal.timeout(timeoutMs),
      });
      if (response.status >= 300 && response.status < 400) {
        const loc = response.headers.get('location');
        if (!loc) break;
        currentUrl = new URL(loc, currentUrl).toString();
        continue;
      }
      break;
    }

    if (!response) {
      return {
        ok: false,
        status: 502,
        statusText: 'Bad Gateway',
        contentType: 'application/json',
        headers: {},
        isBinary: false,
        error: '외부 서버 응답을 받지 못했습니다.',
      };
    }

    const resHeaders: Record<string, string> = {};
    response.headers.forEach((v, k) => {
      resHeaders[k.toLowerCase()] = v;
    });
    const contentType = resHeaders['content-type'] || '';
    const isBinary =
      Boolean(req.expectBinary) ||
      contentType.includes('zip') ||
      contentType.includes('octet-stream') ||
      contentType.startsWith('image/');

    if (method === 'HEAD') {
      return {
        ok: response.ok,
        status: response.status,
        statusText: response.statusText || '',
        contentType,
        headers: resHeaders,
        isBinary: false,
        text: '',
      };
    }

    const rawBuf = Buffer.from(await response.arrayBuffer());
    if (rawBuf.byteLength > MAX_PROXY_RESPONSE_BYTES) {
      return {
        ok: false,
        status: 413,
        statusText: 'Payload Too Large',
        contentType: 'application/json',
        headers: resHeaders,
        isBinary: false,
        error: '외부 응답 크기가 허용 한도를 초과했습니다.',
      };
    }

    if (isBinary) {
      return {
        ok: response.ok,
        status: response.status,
        statusText: response.statusText || '',
        contentType: contentType || 'application/octet-stream',
        headers: resHeaders,
        base64: rawBuf.toString('base64'),
        isBinary: true,
      };
    }

    return {
      ok: response.ok,
      status: response.status,
      statusText: response.statusText || '',
      contentType: contentType || 'application/json',
      headers: resHeaders,
      text: rawBuf.toString('utf8'),
      isBinary: false,
    };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return {
      ok: false,
      status: 502,
      statusText: 'Bad Gateway',
      contentType: 'application/json',
      headers: {},
      isBinary: false,
      error: msg,
    };
  }
}

export async function executeImageProxyRequest(
  body: ImageProxyRequestBody,
  fetchImpl: typeof fetch = fetch
): Promise<{ status: number; json: Record<string, unknown> }> {
  const targetUrl = typeof body.targetUrl === 'string' ? body.targetUrl.trim() : '';
  if (!targetUrl) {
    return { status: 400, json: { error: '요청 대상 URL(targetUrl)이 필요합니다.' } };
  }
  const method = body.method === 'GET' ? 'GET' : 'POST';
  const headers: Record<string, string> = {
    Accept: body.expectBinary ? '*/*' : 'application/json',
    ...(method === 'POST' ? { 'Content-Type': 'application/json' } : {}),
    ...sanitizeOutgoingHeaders(body.extraHeaders),
  };
  const cleanToken = typeof body.token === 'string' ? body.token.trim().replace(/^Bearer\s+/i, '').trim() : '';
  if (cleanToken) {
    headers.Authorization = `Bearer ${cleanToken}`;
  }
  if (targetUrl.toLowerCase().includes('openrouter.ai')) {
    headers['HTTP-Referer'] = 'https://kora-studio.local';
    headers['X-Title'] = 'Kora Studio';
  }

  const out = await executeExternalHttpFetch(
    {
      url: targetUrl,
      method,
      headers,
      body: method === 'POST' && body.payload !== undefined ? JSON.stringify(body.payload) : undefined,
      expectBinary: Boolean(body.expectBinary),
      timeoutMs: body.timeoutMs ?? 60_000,
    },
    fetchImpl
  );

  if (out.error && out.status >= 400 && !out.text && !out.base64) {
    return { status: out.status, json: { error: out.error } };
  }
  if (!out.ok) {
    const preview = (out.text || out.error || out.statusText || '').slice(0, 260);
    return {
      status: out.status || 502,
      json: { error: `HTTP ${out.status}${preview ? `: ${preview}` : ''}` },
    };
  }
  if (out.isBinary && out.base64 !== undefined) {
    return {
      status: 200,
      json: {
        isBinary: true,
        contentType: out.contentType || 'application/octet-stream',
        base64: out.base64,
      },
    };
  }
  let parsedData: unknown = out.text ?? '';
  if (typeof out.text === 'string' && out.text.trim()) {
    try {
      parsedData = JSON.parse(out.text);
    } catch {
      parsedData = out.text;
    }
  } else {
    parsedData = {};
  }
  return {
    status: 200,
    json: {
      isBinary: false,
      contentType: out.contentType || 'application/json',
      data: parsedData,
      ...(out.headers.link ? { linkHeader: out.headers.link } : {}),
    },
  };
}
