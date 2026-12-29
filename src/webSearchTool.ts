import { lookup as nodeDnsLookup } from 'node:dns/promises';
import net from 'node:net';

export interface WebSearchResultItem {
  title: string;
  url: string;
  snippet: string;
  source: string;
}

export interface WebSearchOutput {
  ok: true;
  query: string;
  results: WebSearchResultItem[];
}

export interface WebReadOutput {
  ok: true;
  url: string;
  title: string;
  content: string;
  truncated: boolean;
}

export type DnsLookupEntry = { address: string; family?: number };
export type DnsLookupFn = (hostname: string, options: { all: true }) => Promise<DnsLookupEntry[]>;

export interface WebSearchInput {
  query: string;
  maxResults?: number;
  signal?: AbortSignal;
  fetchImpl?: typeof fetch;
  lookup?: DnsLookupFn;
}

export interface WebReadInput {
  url: string;
  maxChars?: number;
  signal?: AbortSignal;
  fetchImpl?: typeof fetch;
  lookup?: DnsLookupFn;
}

export class WebSearchToolError extends Error {
  readonly status: number;
  readonly code: string;

  constructor(status: number, message: string, code = 'WEB_TOOL_ERROR') {
    super(message);
    this.name = 'WebSearchToolError';
    this.status = status;
    this.code = code;
  }
}

const MAX_REDIRECT_HOPS = 4;
const MAX_READ_BYTES = 2 * 1024 * 1024;
const SEARCH_TIMEOUT_MS = 10_000;
const READ_TIMEOUT_MS = 12_000;
const DEFAULT_USER_AGENT =
  'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36';

const ALLOWED_READ_MIME_TYPES = new Set([
  'text/html',
  'text/plain',
  'application/json',
  'application/xhtml+xml',
  'text/markdown',
]);

const REDIRECT_STATUS_CODES = new Set([301, 302, 303, 307, 308]);

function isBlockedIpv4Tuple(a: number, b: number, c: number, d: number): boolean {
  if (![a, b, c, d].every((n) => Number.isInteger(n) && n >= 0 && n <= 255)) return true;
  if (a === 0) return true; // 0.0.0.0/8
  if (a === 10) return true; // 10.0.0.0/8 private
  if (a === 100 && b >= 64 && b <= 127) return true; // 100.64.0.0/10 CGNAT / shared
  if (a === 127) return true; // 127.0.0.0/8 loopback
  if (a === 169 && b === 254) return true; // 169.254.0.0/16 link-local & cloud metadata
  if (a === 172 && b >= 16 && b <= 31) return true; // 172.16.0.0/12 private
  if (a === 192 && b === 0 && c === 0) return true; // 192.0.0.0/24 IETF protocol
  if (a === 192 && b === 0 && c === 2) return true; // 192.0.2.0/24 TEST-NET-1
  if (a === 192 && b === 168) return true; // 192.168.0.0/16 private
  if (a === 198 && (b === 18 || b === 19)) return true; // 198.18.0.0/15 benchmark
  if (a === 198 && b === 51 && c === 100) return true; // 198.51.100.0/24 TEST-NET-2
  if (a === 203 && b === 0 && c === 113) return true; // 203.0.113.0/24 TEST-NET-3
  if (a >= 224) return true; // multicast & reserved & broadcast
  return false;
}

function parseIpv6Groups(raw: string): number[] | null {
  const clean = raw.replace(/^\[|\]$/g, '').split('%')[0].toLowerCase().trim();
  if (!clean) return null;

  let headStr = clean;
  let embeddedIpv4Groups: number[] = [];
  const lastColon = clean.lastIndexOf(':');
  if (lastColon !== -1 && clean.slice(lastColon + 1).includes('.')) {
    const v4Part = clean.slice(lastColon + 1);
    const octets = v4Part.split('.');
    if (octets.length !== 4) return null;
    const nums = octets.map((o) => (/^\d+$/.test(o) ? Number(o) : -1));
    if (!nums.every((n) => n >= 0 && n <= 255)) return null;
    embeddedIpv4Groups = [(nums[0] << 8) | nums[1], (nums[2] << 8) | nums[3]];
    headStr = clean.slice(0, lastColon);
    if (headStr.endsWith(':')) {
      // Preserve '::' when the embedded IPv4 directly follows '::' (e.g. '::127.0.0.1')
      headStr = `${headStr}:`;
    }
  }

  const targetLen = 8 - embeddedIpv4Groups.length;
  const doubleColonParts = headStr.split('::');
  if (doubleColonParts.length > 2) return null;

  const parseSegment = (seg: string): number[] | null => {
    if (!seg) return [];
    const parts = seg.split(':');
    const out: number[] = [];
    for (const p of parts) {
      if (!/^[0-9a-f]{1,4}$/.test(p)) return null;
      out.push(parseInt(p, 16));
    }
    return out;
  };

  let groups: number[];
  if (doubleColonParts.length === 2) {
    const left = parseSegment(doubleColonParts[0]);
    const right = parseSegment(doubleColonParts[1]);
    if (!left || !right) return null;
    const missing = targetLen - (left.length + right.length);
    if (missing < 0) return null;
    groups = [...left, ...new Array<number>(missing).fill(0), ...right, ...embeddedIpv4Groups];
  } else {
    const parts = parseSegment(headStr);
    if (!parts || parts.length !== targetLen) return null;
    groups = [...parts, ...embeddedIpv4Groups];
  }

  return groups.length === 8 ? groups : null;
}

export function isBlockedIpAddress(rawIp: string): boolean {
  const clean = rawIp.replace(/^\[|\]$/g, '').split('%')[0].toLowerCase().trim();
  const ver = net.isIP(clean);
  if (ver === 4) {
    const [a, b, c, d] = clean.split('.').map((n) => Number(n));
    return isBlockedIpv4Tuple(a, b, c, d);
  }
  if (ver === 6) {
    const g = parseIpv6Groups(clean);
    if (!g) return true;
    const allZero = g.every((x) => x === 0);
    if (allZero) return true; // ::
    const isLoopback = g[0] === 0 && g[1] === 0 && g[2] === 0 && g[3] === 0 && g[4] === 0 && g[5] === 0 && g[6] === 0 && g[7] === 1;
    if (isLoopback) return true; // ::1
    if ((g[0] & 0xfe00) === 0xfc00) return true; // fc00::/7 unique local
    if ((g[0] & 0xffc0) === 0xfe80) return true; // fe80::/10 link-local
    if ((g[0] & 0xffc0) === 0xfec0) return true; // fec0::/10 site-local (deprecated)
    if ((g[0] & 0xff00) === 0xff00) return true; // ff00::/8 multicast
    // ::ffff:0:0/96 IPv4-mapped IPv6
    if (g[0] === 0 && g[1] === 0 && g[2] === 0 && g[3] === 0 && g[4] === 0 && g[5] === 0xffff) {
      const a = (g[6] >> 8) & 0xff;
      const b = g[6] & 0xff;
      const c = (g[7] >> 8) & 0xff;
      const d = g[7] & 0xff;
      return isBlockedIpv4Tuple(a, b, c, d);
    }
    // ::/96 IPv4-compatible IPv6
    if (g[0] === 0 && g[1] === 0 && g[2] === 0 && g[3] === 0 && g[4] === 0 && g[5] === 0) {
      const a = (g[6] >> 8) & 0xff;
      const b = g[6] & 0xff;
      const c = (g[7] >> 8) & 0xff;
      const d = g[7] & 0xff;
      return isBlockedIpv4Tuple(a, b, c, d);
    }
    // 64:ff9b::/96 NAT64 well-known prefix
    if (g[0] === 0x0064 && g[1] === 0xff9b && g[2] === 0 && g[3] === 0 && g[4] === 0 && g[5] === 0) {
      const a = (g[6] >> 8) & 0xff;
      const b = g[6] & 0xff;
      const c = (g[7] >> 8) & 0xff;
      const d = g[7] & 0xff;
      return isBlockedIpv4Tuple(a, b, c, d);
    }
    return false;
  }
  return false;
}

function isBlockedHostnameLiteral(hostname: string): boolean {
  const clean = hostname.replace(/^\[|\]$/g, '').replace(/\.+$/, '').toLowerCase().trim();
  if (!clean) return true;
  if (
    clean === 'localhost' ||
    clean === '0.0.0.0' ||
    clean.endsWith('.local') ||
    clean.endsWith('.internal') ||
    clean.endsWith('.localhost') ||
    clean.endsWith('.lan')
  ) {
    return true;
  }
  if (net.isIP(clean) !== 0) {
    return isBlockedIpAddress(clean);
  }
  return false;
}

export async function assertSafePublicHttpUrl(
  rawUrl: string,
  opts?: { lookup?: DnsLookupFn }
): Promise<URL> {
  const trimmed = String(rawUrl || '').trim();
  if (!trimmed) {
    throw new WebSearchToolError(400, '요청 URL이 비어 있습니다.', 'INVALID_URL');
  }

  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new WebSearchToolError(400, '올바른 HTTP(S) URL 형식이 아닙니다.', 'INVALID_URL');
  }

  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new WebSearchToolError(400, '허용되지 않는 프로토콜입니다. http 또는 https만 사용할 수 있습니다.', 'SSRF_BLOCKED');
  }

  const cleanHost = parsed.hostname.replace(/^\[|\]$/g, '').replace(/\.+$/, '').toLowerCase().trim();
  if (isBlockedHostnameLiteral(cleanHost)) {
    throw new WebSearchToolError(400, `보안 정책에 따라 내부 또는 사설 주소(${cleanHost}) 접근이 차단되었습니다.`, 'SSRF_BLOCKED');
  }

  if (net.isIP(cleanHost) === 0) {
    const lookupFn: DnsLookupFn =
      opts?.lookup ?? ((host, options) => nodeDnsLookup(host, options));
    let records: DnsLookupEntry[];
    try {
      records = await lookupFn(cleanHost, { all: true });
    } catch {
      throw new WebSearchToolError(400, `호스트 DNS 조회에 실패했습니다: ${cleanHost}`, 'DNS_LOOKUP_FAILED');
    }
    if (!Array.isArray(records) || records.length === 0) {
      throw new WebSearchToolError(400, `호스트 IP 주소를 확인할 수 없습니다: ${cleanHost}`, 'DNS_LOOKUP_FAILED');
    }
    for (const rec of records) {
      if (!rec?.address || isBlockedIpAddress(rec.address)) {
        throw new WebSearchToolError(
          400,
          `보안 정책에 따라 내부 또는 사설 네트워크로 해석되는 주소(${cleanHost}) 접근이 차단되었습니다.`,
          'SSRF_BLOCKED'
        );
      }
    }
  }

  return parsed;
}

function createTimeoutController(timeoutMs: number, externalSignal?: AbortSignal): {
  signal: AbortSignal;
  cleanup: () => void;
} {
  const controller = new AbortController();
  const timer = setTimeout(() => {
    controller.abort(new WebSearchToolError(504, '요청 시간이 초과되었습니다.', 'TIMEOUT'));
  }, timeoutMs);
  const onExternalAbort = () => {
    controller.abort(externalSignal?.reason ?? new DOMException('Aborted', 'AbortError'));
  };
  if (externalSignal) {
    if (externalSignal.aborted) {
      onExternalAbort();
    } else {
      externalSignal.addEventListener('abort', onExternalAbort, { once: true });
    }
  }
  return {
    signal: controller.signal,
    cleanup: () => {
      clearTimeout(timer);
      if (externalSignal) externalSignal.removeEventListener('abort', onExternalAbort);
    },
  };
}

async function safePublicFetch(
  rawUrl: string,
  init: {
    method?: string;
    headers?: Record<string, string>;
    body?: string;
    signal?: AbortSignal;
  },
  opts: {
    fetchImpl?: typeof fetch;
    lookup?: DnsLookupFn;
    maxRedirects?: number;
  } = {}
): Promise<{ response: Response; finalUrl: string }> {
  const fetchImpl = opts.fetchImpl ?? fetch;
  const maxRedirects = opts.maxRedirects ?? MAX_REDIRECT_HOPS;
  let currentUrl = rawUrl;
  let method = (init.method || 'GET').toUpperCase();
  let body = init.body;

  for (let hop = 0; hop <= maxRedirects; hop += 1) {
    const safeUrl = await assertSafePublicHttpUrl(currentUrl, { lookup: opts.lookup });
    const response = await fetchImpl(safeUrl.toString(), {
      method,
      headers: init.headers,
      body: method === 'GET' || method === 'HEAD' ? undefined : body,
      redirect: 'manual',
      signal: init.signal,
    });

    if (REDIRECT_STATUS_CODES.has(response.status)) {
      const loc = response.headers.get('location');
      if (!loc) {
        return { response, finalUrl: safeUrl.toString() };
      }
      if (hop >= maxRedirects) {
        throw new WebSearchToolError(400, `리다이렉트 횟수가 최대 한도(${maxRedirects}회)를 초과했습니다.`, 'TOO_MANY_REDIRECTS');
      }
      let nextUrl: string;
      try {
        nextUrl = new URL(loc, safeUrl).toString();
      } catch {
        throw new WebSearchToolError(400, '리다이렉트 대상 URL이 올바르지 않습니다.', 'INVALID_REDIRECT');
      }
      if (response.status === 303 || ((response.status === 301 || response.status === 302) && method === 'POST')) {
        method = 'GET';
        body = undefined;
      }
      currentUrl = nextUrl;
      continue;
    }

    return { response, finalUrl: safeUrl.toString() };
  }

  throw new WebSearchToolError(400, `리다이렉트 횟수가 최대 한도(${maxRedirects}회)를 초과했습니다.`, 'TOO_MANY_REDIRECTS');
}

export function decodeHtmlEntities(input: string): string {
  if (!input) return '';
  const named: Record<string, string> = {
    nbsp: ' ',
    amp: '&',
    lt: '<',
    gt: '>',
    quot: '"',
    apos: "'",
    '#39': "'",
    mdash: '—',
    ndash: '–',
    hellip: '…',
    middot: '·',
    bull: '•',
    copy: '©',
    reg: '®',
    trade: '™',
    laquo: '«',
    raquo: '»',
    lsquo: '‘',
    rsquo: '’',
    ldquo: '“',
    rdquo: '”',
  };
  return input.replace(/&(#x[0-9a-fA-F]+|#\d+|[a-zA-Z]+);/g, (full, entity: string) => {
    const low = entity.toLowerCase();
    if (low in named) return named[low];
    if (low.startsWith('#x')) {
      const cp = parseInt(low.slice(2), 16);
      if (Number.isFinite(cp) && cp > 0 && cp <= 0x10ffff) {
        try {
          return String.fromCodePoint(cp);
        } catch {
          return full;
        }
      }
    } else if (low.startsWith('#')) {
      const cp = parseInt(low.slice(1), 10);
      if (Number.isFinite(cp) && cp > 0 && cp <= 0x10ffff) {
        try {
          return String.fromCodePoint(cp);
        } catch {
          return full;
        }
      }
    }
    return full;
  });
}

function stripTagsAndNormalize(html: string): string {
  return decodeHtmlEntities(html.replace(/<[^>]+>/g, ' '))
    .replace(/\s+/g, ' ')
    .trim();
}

function unwrapDuckDuckGoResultUrl(rawHref: string): string | null {
  const decodedHref = decodeHtmlEntities(String(rawHref || '').trim());
  if (!decodedHref) return null;
  if (/ad_provider=/i.test(decodedHref) || /(?:^|\/)y\.js(?:\?|$)/i.test(decodedHref)) {
    return null;
  }

  let candidate = decodedHref;
  if (candidate.startsWith('//')) {
    candidate = `https:${candidate}`;
  } else if (candidate.startsWith('/')) {
    candidate = `https://duckduckgo.com${candidate}`;
  }

  let parsed: URL;
  try {
    parsed = new URL(candidate);
  } catch {
    return null;
  }

  const host = parsed.hostname.toLowerCase();
  if (host === 'duckduckgo.com' || host.endsWith('.duckduckgo.com')) {
    if (
      parsed.pathname.includes('/y.js') ||
      parsed.searchParams.has('ad_provider') ||
      parsed.searchParams.has('ad_domain') ||
      parsed.searchParams.has('ad_type')
    ) {
      return null;
    }
    const uddg = parsed.searchParams.get('uddg');
    if (!uddg) return null;
    let target = uddg.trim();
    try {
      // URLSearchParams.get decodes once; unwrap once more if double-encoded
      if (/^https?%3a/i.test(target)) {
        target = decodeURIComponent(target);
      } else {
        // Explicit decodeURIComponent call for raw encoded query values when safe
        try {
          const reDecoded = decodeURIComponent(target);
          if (/^https?:\/\//i.test(reDecoded)) target = reDecoded;
        } catch {
          /* already decoded */
        }
      }
    } catch {
      /* keep as-is */
    }
    try {
      parsed = new URL(target);
    } catch {
      return null;
    }
  }

  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return null;
  if (/ad_provider=/i.test(parsed.search) || parsed.hostname.toLowerCase().endsWith('duckduckgo.com')) {
    if (parsed.pathname.includes('/y.js') || parsed.pathname.startsWith('/l/')) return null;
  }
  if (isBlockedHostnameLiteral(parsed.hostname)) return null;
  return parsed.toString();
}

export function parseDuckDuckGoHtmlResults(
  html: string,
  maxResults = 5,
  source = 'duckduckgo'
): WebSearchResultItem[] {
  const limit = Math.max(1, Math.min(8, Math.trunc(Number(maxResults) || 5)));
  const src = String(html || '');
  if (!src.trim()) return [];

  const results: WebSearchResultItem[] = [];
  const seenUrls = new Set<string>();

  const pushResult = (rawHref: string, rawTitle: string, rawSnippet: string, itemSource: string) => {
    if (results.length >= limit) return;
    const url = unwrapDuckDuckGoResultUrl(rawHref);
    if (!url || seenUrls.has(url)) return;
    const title = stripTagsAndNormalize(rawTitle);
    if (!title) return;
    const snippet = stripTagsAndNormalize(rawSnippet);
    seenUrls.add(url);
    results.push({ title, url, snippet, source: itemSource });
  };

  // 1) Standard DuckDuckGo HTML endpoint (<a class="result__a" ...> + <a|div class="result__snippet" ...>)
  const anchorRegex = /<a\b([^>]*\bclass\s*=\s*["'][^"']*\bresult__a\b[^"']*["'][^>]*)>([\s\S]*?)<\/a>/gi;
  const anchorMatches: Array<{ index: number; attrs: string; titleHtml: string; endIndex: number }> = [];
  let match: RegExpExecArray | null;
  while ((match = anchorRegex.exec(src)) !== null) {
    anchorMatches.push({
      index: match.index,
      attrs: match[1] || '',
      titleHtml: match[2] || '',
      endIndex: match.index + match[0].length,
    });
  }

  for (let i = 0; i < anchorMatches.length && results.length < limit; i += 1) {
    const cur = anchorMatches[i];
    const prevClose = src.lastIndexOf('</div>', cur.index);
    const localStart = Math.max(prevClose >= 0 ? prevClose + 6 : 0, cur.index - 260);
    const prevChunk = src.slice(localStart, cur.index);
    if (/\bresult--ad\b|\bbadge--ad\b/i.test(prevChunk)) continue;

    const hrefMatch = cur.attrs.match(/\bhref\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))/i);
    const rawHref = hrefMatch ? hrefMatch[1] ?? hrefMatch[2] ?? hrefMatch[3] ?? '' : '';
    const nextBoundary = i + 1 < anchorMatches.length ? anchorMatches[i + 1].index : Math.min(src.length, cur.endIndex + 2500);
    const tail = src.slice(cur.endIndex, nextBoundary);
    if (/\bbadge--ad\b/i.test(tail.slice(0, 600))) continue;

    const snippetMatch = tail.match(
      /<(?:a|div|span)\b[^>]*\bclass\s*=\s*["'][^"']*\bresult__snippet\b[^"']*["'][^>]*>([\s\S]*?)<\/(?:a|div|span)>/i
    );
    pushResult(rawHref, cur.titleHtml, snippetMatch ? snippetMatch[1] : '', source);
  }

  if (results.length > 0) return results;

  // 2) DuckDuckGo Lite endpoint (<a class="result-link" ...> + <td class="result-snippet">)
  const liteRegex = /<a\b([^>]*\bclass\s*=\s*["'][^"']*\bresult-link\b[^"']*["'][^>]*)>([\s\S]*?)<\/a>/gi;
  const liteMatches: Array<{ index: number; attrs: string; titleHtml: string; endIndex: number }> = [];
  while ((match = liteRegex.exec(src)) !== null) {
    liteMatches.push({
      index: match.index,
      attrs: match[1] || '',
      titleHtml: match[2] || '',
      endIndex: match.index + match[0].length,
    });
  }

  for (let i = 0; i < liteMatches.length && results.length < limit; i += 1) {
    const cur = liteMatches[i];
    const prevChunk = src.slice(Math.max(0, cur.index - 200), cur.index);
    if (/\bresult-sponsored\b/i.test(prevChunk)) continue;

    const hrefMatch = cur.attrs.match(/\bhref\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))/i);
    const rawHref = hrefMatch ? hrefMatch[1] ?? hrefMatch[2] ?? hrefMatch[3] ?? '' : '';
    const nextBoundary = i + 1 < liteMatches.length ? liteMatches[i + 1].index : Math.min(src.length, cur.endIndex + 2000);
    const tail = src.slice(cur.endIndex, nextBoundary);
    const snippetMatch = tail.match(
      /<td\b[^>]*\bclass\s*=\s*["'][^"']*\bresult-snippet\b[^"']*["'][^>]*>([\s\S]*?)<\/td>/i
    );
    pushResult(rawHref, cur.titleHtml, snippetMatch ? snippetMatch[1] : '', source === 'duckduckgo' ? 'duckduckgo-lite' : source);
  }

  return results;
}

function looksLikeCaptchaOrBlock(html: string): boolean {
  const low = html.toLowerCase();
  return (
    low.includes('anomaly-modal') ||
    low.includes('bots use duckduckgo') ||
    low.includes('challenge-form') ||
    low.includes('please complete the following challenge')
  );
}

async function readResponseTextWithLimit(response: Response, maxBytes: number): Promise<{ text: string; byteLimitHit: boolean }> {
  if (response.body && typeof response.body.getReader === 'function') {
    const reader = response.body.getReader();
    const chunks: Uint8Array[] = [];
    let total = 0;
    let byteLimitHit = false;
    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (!value || value.byteLength === 0) continue;
        if (total + value.byteLength > maxBytes) {
          const remain = maxBytes - total;
          if (remain > 0) chunks.push(value.subarray(0, remain));
          byteLimitHit = true;
          await reader.cancel().catch(() => {});
          break;
        }
        chunks.push(value);
        total += value.byteLength;
      }
    } finally {
      reader.releaseLock();
    }
    const merged = Buffer.concat(chunks.map((c) => Buffer.from(c.buffer, c.byteOffset, c.byteLength)));
    return { text: new TextDecoder('utf-8', { fatal: false }).decode(merged), byteLimitHit };
  }

  const rawBuf = Buffer.from(await response.arrayBuffer());
  const byteLimitHit = rawBuf.byteLength > maxBytes;
  const sliced = byteLimitHit ? rawBuf.subarray(0, maxBytes) : rawBuf;
  return { text: new TextDecoder('utf-8', { fatal: false }).decode(sliced), byteLimitHit };
}

async function queryWikipediaFallback(
  query: string,
  maxResults: number,
  signal: AbortSignal,
  opts: { fetchImpl?: typeof fetch; lookup?: DnsLookupFn }
): Promise<WebSearchResultItem[]> {
  const langs: Array<'ko' | 'en'> = /[가-힣]/.test(query) ? ['ko', 'en'] : ['en', 'ko'];
  const settled = await Promise.allSettled(
    langs.map(async (lang) => {
      const apiUrl = `https://${lang}.wikipedia.org/w/api.php?action=query&list=search&format=json&utf8=1&srlimit=${maxResults}&srsearch=${encodeURIComponent(query)}`;
      const { response } = await safePublicFetch(
        apiUrl,
        {
          method: 'GET',
          headers: {
            'User-Agent': 'RONA-WebSearch/1.0 (+https://github.com/Yun9409)',
            Accept: 'application/json',
          },
          signal,
        },
        opts
      );
      if (!response.ok) return [] as WebSearchResultItem[];
      const { text } = await readResponseTextWithLimit(response, 512 * 1024);
      const json = JSON.parse(text) as {
        query?: { search?: Array<{ title?: string; snippet?: string }> };
      };
      const items = Array.isArray(json?.query?.search) ? json.query.search : [];
      const mapped: WebSearchResultItem[] = [];
      for (const item of items) {
        const title = String(item?.title || '').trim();
        if (!title) continue;
        const pageUrl = `https://${lang}.wikipedia.org/wiki/${encodeURIComponent(title.replace(/\s+/g, '_'))}`;
        const snippet = stripTagsAndNormalize(String(item?.snippet || ''));
        mapped.push({
          title,
          url: pageUrl,
          snippet,
          source: `wikipedia-${lang}`,
        });
      }
      return mapped;
    })
  );

  const out: WebSearchResultItem[] = [];
  const seen = new Set<string>();
  for (const res of settled) {
    if (res.status !== 'fulfilled') continue;
    for (const item of res.value) {
      if (seen.has(item.url)) continue;
      seen.add(item.url);
      out.push(item);
      if (out.length >= maxResults) return out;
    }
  }
  return out;
}

export async function executeWebSearch(input: WebSearchInput): Promise<WebSearchOutput> {
  const query = String(input?.query || '').trim();
  if (!query) {
    return { ok: true, query: '', results: [] };
  }
  const maxResults = Math.max(1, Math.min(8, Math.trunc(Number(input?.maxResults) || 5)));
  const { signal, cleanup } = createTimeoutController(SEARCH_TIMEOUT_MS, input?.signal);
  const fetchOpts = { fetchImpl: input?.fetchImpl, lookup: input?.lookup };
  const commonHeaders = {
    'User-Agent': DEFAULT_USER_AGENT,
    Accept: 'text/html,application/xhtml+xml;q=0.9,*/*;q=0.8',
    'Accept-Language': 'ko-KR,ko;q=0.9,en-US;q=0.8,en;q=0.7',
  };

  try {
    // 1차 기본 검색: DuckDuckGo HTML
    try {
      const ddgHtmlUrl = `https://html.duckduckgo.com/html/?q=${encodeURIComponent(query)}`;
      const { response } = await safePublicFetch(ddgHtmlUrl, { method: 'GET', headers: commonHeaders, signal }, fetchOpts);
      if (response.ok) {
        const { text } = await readResponseTextWithLimit(response, 1024 * 1024);
        if (!looksLikeCaptchaOrBlock(text)) {
          const parsed = parseDuckDuckGoHtmlResults(text, maxResults, 'duckduckgo');
          if (parsed.length > 0) {
            return { ok: true, query, results: parsed.slice(0, maxResults) };
          }
        }
      }
    } catch {
      /* 폴백 진행 */
    }

    // 1차 폴백: DuckDuckGo Lite
    if (!signal.aborted) {
      try {
        const ddgLiteUrl = `https://lite.duckduckgo.com/lite/?q=${encodeURIComponent(query)}`;
        const { response } = await safePublicFetch(ddgLiteUrl, { method: 'GET', headers: commonHeaders, signal }, fetchOpts);
        if (response.ok) {
          const { text } = await readResponseTextWithLimit(response, 1024 * 1024);
          if (!looksLikeCaptchaOrBlock(text)) {
            const parsed = parseDuckDuckGoHtmlResults(text, maxResults, 'duckduckgo-lite');
            if (parsed.length > 0) {
              return { ok: true, query, results: parsed.slice(0, maxResults) };
            }
          }
        }
      } catch {
        /* 2차 폴백 진행 */
      }
    }

    // 2차 폴백: 한국어 · 영어 Wikipedia MediaWiki API
    if (!signal.aborted) {
      try {
        const wikiResults = await queryWikipediaFallback(query, maxResults, signal, fetchOpts);
        if (wikiResults.length > 0) {
          return { ok: true, query, results: wikiResults.slice(0, maxResults) };
        }
      } catch {
        /* 빈 결과 반환 */
      }
    }

    return { ok: true, query, results: [] };
  } finally {
    cleanup();
  }
}

const STRIP_BLOCK_TAGS = [
  'script',
  'style',
  'noscript',
  'svg',
  'nav',
  'footer',
  'header',
  'aside',
  'iframe',
] as const;

function stripHtmlBlockTagsLinear(html: string): string {
  // 선형 시간 HTML 주석 제거 (중첩/비닫힘 주석 ReDoS 차단)
  let out = '';
  let pos = 0;
  const len = html.length;
  while (pos < len) {
    const start = html.indexOf('<!--', pos);
    if (start < 0) {
      out += html.slice(pos);
      break;
    }
    out += html.slice(pos, start) + ' ';
    const end = html.indexOf('-->', start + 4);
    if (end < 0) break;
    pos = end + 3;
  }

  let cur = out;
  for (const tag of STRIP_BLOCK_TAGS) {
    const lower = cur.toLowerCase();
    const openNeedle = `<${tag}`;
    const closeNeedle = `</${tag}`;
    let next = '';
    let i = 0;
    while (i < cur.length) {
      const openIdx = lower.indexOf(openNeedle, i);
      if (openIdx < 0) {
        next += cur.slice(i);
        break;
      }
      const afterName = lower[openIdx + openNeedle.length] || '';
      if (afterName && !/[\s/>]/.test(afterName)) {
        next += cur.slice(i, openIdx + openNeedle.length);
        i = openIdx + openNeedle.length;
        continue;
      }
      next += cur.slice(i, openIdx) + ' ';
      const openEnd = cur.indexOf('>', openIdx + openNeedle.length);
      if (openEnd < 0) break;
      const selfClosed = cur.slice(openIdx, openEnd).trimEnd().endsWith('/');
      if (selfClosed) {
        i = openEnd + 1;
        continue;
      }
      const closeIdx = lower.indexOf(closeNeedle, openEnd + 1);
      if (closeIdx < 0) {
        // 비닫힘 태그는 여는 태그만 제거하고 잔여 본문 보존 (O(n))
        i = openEnd + 1;
        continue;
      }
      const closeEnd = cur.indexOf('>', closeIdx + closeNeedle.length);
      i = closeEnd >= 0 ? closeEnd + 1 : cur.length;
    }
    cur = next;
  }
  return cur;
}

export function extractCleanTextFromHtml(html: string): { title: string; text: string } {
  const titleMatch = html.match(/<title\b[^>]*>([\s\S]*?)<\/title>/i);
  const title = titleMatch ? stripTagsAndNormalize(titleMatch[1]) : '';

  let cleaned = stripHtmlBlockTagsLinear(html);

  // Replace block-level elements with line breaks
  cleaned = cleaned.replace(
    /<\/?(?:p|br|li|h[1-6]|tr|div|section|article|blockquote|pre|dt|dd)\b[^>]*>/gi,
    '\n'
  );

  // Strip remaining inline HTML tags and decode entities
  cleaned = decodeHtmlEntities(cleaned.replace(/<[^>]+>/g, ' '));

  const lines = cleaned
    .replace(/\r\n?/g, '\n')
    .split('\n')
    .map((line) => line.replace(/[ \t\f\v]+/g, ' ').trim())
    .filter((line) => line.length > 0);

  return { title, text: lines.join('\n') };
}

export async function executeWebRead(input: WebReadInput): Promise<WebReadOutput> {
  const rawUrl = String(input?.url || '').trim();
  const maxChars = Math.max(500, Math.min(16_000, Math.trunc(Number(input?.maxChars) || 6000)));
  const { signal, cleanup } = createTimeoutController(READ_TIMEOUT_MS, input?.signal);

  try {
    const { response, finalUrl } = await safePublicFetch(
      rawUrl,
      {
        method: 'GET',
        headers: {
          'User-Agent': DEFAULT_USER_AGENT,
          Accept: 'text/html,application/xhtml+xml,text/plain,text/markdown,application/json;q=0.9,*/*;q=0.5',
          'Accept-Language': 'ko-KR,ko;q=0.9,en-US;q=0.8,en;q=0.7',
        },
        signal,
      },
      {
        fetchImpl: input?.fetchImpl,
        lookup: input?.lookup,
        maxRedirects: MAX_REDIRECT_HOPS,
      }
    );

    if (!response.ok) {
      const status = response.status >= 400 && response.status < 500 ? 400 : 502;
      throw new WebSearchToolError(status, `웹페이지 요청이 실패했습니다 · 상태 코드 ${response.status}`, 'UPSTREAM_HTTP_ERROR');
    }

    const rawContentType = (response.headers.get('content-type') || '').toLowerCase();
    const mime = rawContentType.split(';')[0].trim();
    if (!mime || !ALLOWED_READ_MIME_TYPES.has(mime)) {
      throw new WebSearchToolError(
        400,
        `읽기 지원 형식이 아닙니다 · ${mime || 'unknown'}. 텍스트 또는 HTML 문서만 읽을 수 있습니다.`,
        'UNSUPPORTED_CONTENT_TYPE'
      );
    }

    const { text: rawText, byteLimitHit } = await readResponseTextWithLimit(response, MAX_READ_BYTES);
    let title = '';
    let bodyText = '';

    if (mime === 'text/html' || mime === 'application/xhtml+xml') {
      const extracted = extractCleanTextFromHtml(rawText);
      title = extracted.title;
      bodyText = extracted.text;
    } else {
      bodyText = rawText.replace(/\r\n?/g, '\n').trim();
    }

    const truncated = byteLimitHit || bodyText.length > maxChars;
    const content = bodyText.length > maxChars ? bodyText.slice(0, maxChars).trimEnd() : bodyText;

    return {
      ok: true,
      url: finalUrl,
      title,
      content,
      truncated,
    };
  } finally {
    cleanup();
  }
}
