import http, { type ServerResponse } from 'node:http';
import https from 'node:https';
import type { MobileNodeConfig } from './types';
import { describeHttpStatusKo } from './httpStatusMessage';
import { HttpError } from './vramManager';

export interface MobileNodePingInfo {
  ok: boolean;
  reachable: boolean;
  latencyMs: number;
  baseUrl: string;
  deviceName?: string;
  soc?: string;
  port?: number;
  tokenRequired?: boolean;
  batteryPercent?: number;
  thermalStatus?: number;
  capabilities?: {
    llm: boolean;
    sd: boolean;
    upscale: boolean;
    aiCore: boolean;
  };
  running?: {
    llm: boolean;
    sd: boolean;
  };
  error?: string;
}

export function normalizeMobileNodeUrl(raw: string): string {
  const trimmed = (raw || '').trim().replace(/\/+$/, '');
  if (!trimmed) return '';
  if (/^https?:\/\//i.test(trimmed)) return trimmed;
  return `http://${trimmed}`;
}

function assertConfigured(cfg?: MobileNodeConfig): { baseUrl: string; token: string } {
  const baseUrl = normalizeMobileNodeUrl(cfg?.baseUrl || '');
  if (!baseUrl) {
    throw new HttpError(400, '모바일 노드 주소가 설정되어 있지 않습니다.');
  }
  try {
    const parsed = new URL(baseUrl);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      throw new Error('unsupported protocol');
    }
  } catch {
    throw new HttpError(400, '모바일 노드 주소 형식이 올바르지 않습니다.');
  }
  return { baseUrl, token: (cfg?.token || '').trim() };
}

function rawRequest(
  baseUrl: string,
  token: string,
  method: string,
  reqPath: string,
  opts: { body?: unknown; timeoutMs?: number; signal?: AbortSignal; requireAuth?: boolean } = {}
): Promise<{ status: number; contentType: string; buf: Buffer }> {
  return new Promise((resolve, reject) => {
    const fullUrl = new URL(reqPath, `${baseUrl}/`);
    const isHttps = fullUrl.protocol === 'https:';
    const transport = isHttps ? https : http;
    const payload =
      opts.body !== undefined
        ? Buffer.from(typeof opts.body === 'string' ? opts.body : JSON.stringify(opts.body), 'utf8')
        : null;

    const headers: Record<string, string> = {};
    if (opts.requireAuth !== false && token) {
      headers.Authorization = `Bearer ${token}`;
    }
    if (payload) {
      headers['Content-Type'] = 'application/json; charset=utf-8';
      headers['Content-Length'] = String(payload.length);
    }

    if (opts.signal?.aborted) {
      reject(new DOMException('Aborted', 'AbortError'));
      return;
    }

    const req = transport.request(
      fullUrl,
      {
        method,
        headers,
        timeout: opts.timeoutMs ?? 60_000,
      },
      (res) => {
        const chunks: Buffer[] = [];
        res.on('data', (c: Buffer) => chunks.push(c));
        res.on('end', () => {
          resolve({
            status: res.statusCode || 502,
            contentType: String(res.headers['content-type'] || 'application/json; charset=utf-8'),
            buf: Buffer.concat(chunks),
          });
        });
        res.on('error', reject);
      }
    );

    const onAbort = () => req.destroy(new DOMException('Aborted', 'AbortError'));
    req.on('timeout', () => {
      req.destroy(new HttpError(504, '모바일 노드 응답 시간이 초과되었습니다.'));
    });
    req.on('error', (err) => {
      if (opts.signal) opts.signal.removeEventListener('abort', onAbort);
      if (err instanceof HttpError) {
        reject(err);
        return;
      }
      if (err instanceof DOMException && err.name === 'AbortError') {
        reject(err);
        return;
      }
      reject(new HttpError(502, `모바일 노드에 연결하지 못했습니다: ${err.message}`));
    });
    req.on('close', () => {
      if (opts.signal) opts.signal.removeEventListener('abort', onAbort);
    });

    if (opts.signal) {
      opts.signal.addEventListener('abort', onAbort, { once: true });
    }

    if (payload) req.write(payload);
    req.end();
  });
}

function parseJsonOrThrow(status: number, buf: Buffer, fallbackMsg: string): Record<string, unknown> {
  const text = buf.toString('utf8');
  let parsed: Record<string, unknown> | null = null;
  try {
    const v = text ? (JSON.parse(text) as unknown) : null;
    if (v && typeof v === 'object' && !Array.isArray(v)) parsed = v as Record<string, unknown>;
  } catch {
    parsed = null;
  }
  if (status < 200 || status >= 300) {
    const errObj = parsed?.error && typeof parsed.error === 'object' ? (parsed.error as Record<string, unknown>) : null;
    const msg =
      (typeof errObj?.message === 'string' && errObj.message) ||
      (typeof parsed?.message === 'string' && parsed.message) ||
      (status === 401
        ? '모바일 노드 인증에 실패했습니다. Bearer 토큰을 확인해 주세요.'
        : `${fallbackMsg}: ${describeHttpStatusKo(status)}.`);
    const code = typeof errObj?.code === 'string' ? errObj.code : undefined;
    throw new HttpError(status, msg, code);
  }
  return parsed ?? { ok: true };
}

export async function pingMobileNode(
  cfg?: MobileNodeConfig,
  opts: { timeoutMs?: number; signal?: AbortSignal } = {}
): Promise<MobileNodePingInfo> {
  const baseUrl = normalizeMobileNodeUrl(cfg?.baseUrl || '');
  if (!baseUrl) {
    return {
      ok: false,
      reachable: false,
      latencyMs: 0,
      baseUrl: '',
      error: '모바일 노드 주소가 설정되어 있지 않습니다.',
    };
  }
  const t0 = Date.now();
  try {
    const res = await rawRequest(baseUrl, (cfg?.token || '').trim(), 'GET', '/api/node/ping', {
      timeoutMs: opts.timeoutMs ?? 5000,
      signal: opts.signal,
      requireAuth: false,
    });
    const parsed = parseJsonOrThrow(res.status, res.buf, '모바일 노드 상태 조회 실패');
    const caps = parsed.capabilities && typeof parsed.capabilities === 'object'
      ? (parsed.capabilities as Record<string, unknown>)
      : {};
    const runObj = parsed.running && typeof parsed.running === 'object'
      ? (parsed.running as Record<string, unknown>)
      : {};
    return {
      ok: Boolean(parsed.ok ?? true),
      reachable: true,
      latencyMs: Date.now() - t0,
      baseUrl,
      deviceName: typeof parsed.deviceName === 'string' ? parsed.deviceName : undefined,
      soc: typeof parsed.soc === 'string' ? parsed.soc : undefined,
      port: typeof parsed.port === 'number' ? parsed.port : undefined,
      tokenRequired: typeof parsed.tokenRequired === 'boolean' ? parsed.tokenRequired : true,
      batteryPercent: typeof parsed.batteryPercent === 'number' ? parsed.batteryPercent : undefined,
      thermalStatus: typeof parsed.thermalStatus === 'number' ? parsed.thermalStatus : undefined,
      capabilities: {
        llm: Boolean(caps.llm),
        sd: Boolean(caps.sd),
        upscale: Boolean(caps.upscale),
        aiCore: Boolean(caps.aiCore),
      },
      running: {
        llm: Boolean(runObj.llm),
        sd: Boolean(runObj.sd),
      },
    };
  } catch (err) {
    return {
      ok: false,
      reachable: false,
      latencyMs: Date.now() - t0,
      baseUrl,
      error: err instanceof Error ? err.message : String(err),
    };
  }
}

export async function fetchMobileNodeModels(
  cfg?: MobileNodeConfig,
  opts: { timeoutMs?: number; signal?: AbortSignal } = {}
): Promise<Record<string, unknown>> {
  const { baseUrl, token } = assertConfigured(cfg);
  const res = await rawRequest(baseUrl, token, 'GET', '/api/node/models', {
    timeoutMs: opts.timeoutMs ?? 12_000,
    signal: opts.signal,
  });
  return parseJsonOrThrow(res.status, res.buf, '모바일 노드 모델 목록 조회 실패');
}

export async function generateMobileNodeAiCore(
  cfg: MobileNodeConfig | undefined,
  body: Record<string, unknown>,
  opts: { timeoutMs?: number; signal?: AbortSignal } = {}
): Promise<Record<string, unknown>> {
  const { baseUrl, token } = assertConfigured(cfg);
  const res = await rawRequest(baseUrl, token, 'POST', '/api/node/aicore/generate', {
    body,
    timeoutMs: opts.timeoutMs ?? 120_000,
    signal: opts.signal,
  });
  return parseJsonOrThrow(res.status, res.buf, '모바일 AI Core 요청 실패');
}

export async function generateMobileNodeSd(
  cfg: MobileNodeConfig | undefined,
  body: Record<string, unknown>,
  opts: { timeoutMs?: number; signal?: AbortSignal } = {}
): Promise<Record<string, unknown>> {
  const { baseUrl, token } = assertConfigured(cfg);
  const res = await rawRequest(baseUrl, token, 'POST', '/api/node/sd/generate', {
    body,
    timeoutMs: opts.timeoutMs ?? 300_000,
    signal: opts.signal,
  });
  return parseJsonOrThrow(res.status, res.buf, '모바일 SD 생성 실패');
}

export async function upscaleMobileNodeSd(
  cfg: MobileNodeConfig | undefined,
  body: Record<string, unknown>,
  opts: { timeoutMs?: number; signal?: AbortSignal } = {}
): Promise<Record<string, unknown>> {
  const { baseUrl, token } = assertConfigured(cfg);
  const res = await rawRequest(baseUrl, token, 'POST', '/api/node/sd/upscale', {
    body,
    timeoutMs: opts.timeoutMs ?? 300_000,
    signal: opts.signal,
  });
  return parseJsonOrThrow(res.status, res.buf, '모바일 업스케일 실패');
}

export async function cancelMobileNode(cfg?: MobileNodeConfig): Promise<Record<string, unknown>> {
  const { baseUrl, token } = assertConfigured(cfg);
  const res = await rawRequest(baseUrl, token, 'POST', '/api/node/cancel', {
    body: {},
    timeoutMs: 8_000,
  });
  return parseJsonOrThrow(res.status, res.buf, '모바일 작업 취소 실패');
}

/** 모바일 노드 LLM 채팅 프록시 (SSE 스트리밍 및 JSON 응답 모두 지원) */
export async function proxyMobileNodeLlmChat(
  cfg: MobileNodeConfig | undefined,
  body: Record<string, unknown>,
  res: ServerResponse,
  signal?: AbortSignal
): Promise<void> {
  const { baseUrl, token } = assertConfigured(cfg);
  const stream = body.stream === true;
  const fullUrl = new URL('/api/node/llm/chat', `${baseUrl}/`);
  const transport = fullUrl.protocol === 'https:' ? https : http;
  const payload = Buffer.from(JSON.stringify(body), 'utf8');

  await new Promise<void>((resolve, reject) => {
    const headers: Record<string, string> = {
      'Content-Type': 'application/json; charset=utf-8',
      'Content-Length': String(payload.length),
    };
    if (token) headers.Authorization = `Bearer ${token}`;

    const upReq = transport.request(
      fullUrl,
      { method: 'POST', headers, timeout: 300_000 },
      (upRes) => {
        const status = upRes.statusCode || 502;
        const ok = status >= 200 && status < 300;
        if (!ok || !stream) {
          const chunks: Buffer[] = [];
          upRes.on('data', (c: Buffer) => chunks.push(c));
          upRes.on('end', () => {
            const buf = Buffer.concat(chunks);
            if (!res.headersSent) {
              res.writeHead(status, {
                'Content-Type': String(upRes.headers['content-type'] || 'application/json; charset=utf-8'),
                'Content-Length': buf.length,
                'Cache-Control': 'no-store',
              });
            }
            if (!res.writableEnded) res.end(buf);
            resolve();
          });
          upRes.on('error', reject);
          return;
        }
        if (!res.headersSent) {
          res.writeHead(200, {
            'Content-Type': 'text/event-stream; charset=utf-8',
            'Cache-Control': 'no-cache, no-transform',
            Connection: 'keep-alive',
          });
        }
        upRes.on('data', (c: Buffer) => {
          if (!res.writableEnded) res.write(c);
        });
        upRes.on('end', () => {
          if (!res.writableEnded) res.end();
          resolve();
        });
        upRes.on('error', reject);
      }
    );

    const onAbort = () => {
      upReq.destroy(new DOMException('Aborted', 'AbortError'));
      void cancelMobileNode(cfg).catch(() => undefined);
    };
    upReq.on('timeout', () => upReq.destroy(new HttpError(504, '모바일 LLM 응답 시간이 초과되었습니다.')));
    upReq.on('error', (err) => {
      if (signal) signal.removeEventListener('abort', onAbort);
      if (err instanceof DOMException && err.name === 'AbortError') {
        reject(err);
        return;
      }
      reject(err instanceof HttpError ? err : new HttpError(502, `모바일 LLM 연결 실패: ${err.message}`));
    });
    upReq.on('close', () => {
      if (signal) signal.removeEventListener('abort', onAbort);
    });
    if (signal) {
      if (signal.aborted) {
        onAbort();
        return;
      }
      signal.addEventListener('abort', onAbort, { once: true });
    }
    upReq.write(payload);
    upReq.end();
  });
}
