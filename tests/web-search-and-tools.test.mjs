import assert from 'node:assert/strict';
import path from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const repo = path.resolve(here, '..');
const lib = await import(pathToFileURL(path.join(repo, 'dist', 'lib.mjs')).href);

const publicLookup = async (hostname) => {
  if (hostname === 'internal-rebind.example') {
    return [{ address: '10.0.0.5', family: 4 }];
  }
  return [{ address: '93.184.216.34', family: 4 }];
};

describe('Stage 1: SSRF 방어 웹 검색 · 본문 추출기 · 엔진별 tools 정규화', () => {
  it('1) 127.0.0.1, localhost, 사설망, 클라우드 메타데이터, [::1], 외부->내부 302 리다이렉트를 100% SSRF 차단한다', async () => {
    const blockedUrls = [
      'http://127.0.0.1:48720/api/status',
      'http://localhost:3000/secret',
      'http://0.0.0.0/admin',
      'http://192.168.0.10/router',
      'http://10.0.0.1/internal',
      'http://172.16.10.20/private',
      'http://169.254.169.254/latest/meta-data/',
      'http://100.64.0.1/cgnat',
      'http://[::1]:8080/loopback',
      'http://[::ffff:127.0.0.1]/mapped',
      'http://[::127.0.0.1]/compat',
      'http://[fe80::1]/link-local',
      'http://[fc00::1]/ula',
      'http://printer.local/status',
      'http://service.internal/metrics',
      'http://app.localhost/token',
      'http://nas.lan/files',
      'file:///etc/passwd',
      'ftp://example.com/file.txt',
      'https://internal-rebind.example/secret',
    ];

    for (const url of blockedUrls) {
      await assert.rejects(
        () => lib.assertSafePublicHttpUrl(url, { lookup: publicLookup }),
        (err) => err instanceof Error,
        `SSRF URL이 차단되어야 함: ${url}`
      );
    }

    // 정상 공개 URL 통과
    const okUrl = await lib.assertSafePublicHttpUrl('https://example.com/news', { lookup: publicLookup });
    assert.equal(okUrl.hostname, 'example.com');

    // 외부 -> 내부 302 리다이렉트 차단 검증
    const mockFetchRedirectToLoopback = async (url) => {
      if (String(url).startsWith('https://public.example.com/start')) {
        return new Response('', {
          status: 302,
          headers: { Location: 'http://127.0.0.1:48720/api/config' },
        });
      }
      throw new Error(`차단 대상 URL로 fetch가 호출됨: ${url}`);
    };

    await assert.rejects(
      () =>
        lib.executeWebRead({
          url: 'https://public.example.com/start',
          fetchImpl: mockFetchRedirectToLoopback,
          lookup: publicLookup,
        }),
      (err) => err instanceof Error && err.code === 'SSRF_BLOCKED'
    );
  });

  it('2) DuckDuckGo HTML에서 uddg 인코딩 URL · 제목 · 스니펫을 추출하고 광고 및 사설 링크를 제외한다', async () => {
    const sampleDdgHtml = `
      <html><body>
        <div class="result result--ad">
          <a class="result__a" href="https://duckduckgo.com/y.js?ad_provider=bingv7aa&amp;u3=https%3A%2F%2Fad.example.com">Sponsored Ad Title</a>
          <span class="badge--ad">Ad</span>
          <a class="result__snippet">Buy stuff now</a>
        </div>
        <div class="result results_links">
          <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fnews.example.org%2Farticle%3Fid%3D42%26lang%3Dko&amp;rut=abc">블루 아카이브 &amp; 최신 업데이트 안내</a>
          <a class="result__snippet">신규 이벤트 &quot;겨울 축제&quot; 일정과 패치 노트를 확인하세요.</a>
        </div>
        <div class="result results_links">
          <a class="result__a" href="//duckduckgo.com/l/?uddg=http%3A%2F%2F192.168.1.5%2Fprivate">사설 IP 링크</a>
          <a class="result__snippet">차단되어야 함</a>
        </div>
        <div class="result results_links">
          <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.example.net%2Fguide">개발자 가이드 &lt;2026&gt;</a>
          <div class="result__snippet">핵심 요약 본문입니다&#39;s.</div>
        </div>
      </body></html>
    `;

    const parsed = lib.parseDuckDuckGoHtmlResults(sampleDdgHtml, 5);
    assert.equal(parsed.length, 2);
    assert.equal(parsed[0].url, 'https://news.example.org/article?id=42&lang=ko');
    assert.equal(parsed[0].title, '블루 아카이브 & 최신 업데이트 안내');
    assert.equal(parsed[0].snippet, '신규 이벤트 "겨울 축제" 일정과 패치 노트를 확인하세요.');
    assert.equal(parsed[0].source, 'duckduckgo');
    assert.equal(parsed[1].url, 'https://docs.example.net/guide');
    assert.equal(parsed[1].title, '개발자 가이드 <2026>');
    assert.equal(parsed[1].snippet, "핵심 요약 본문입니다's.");

    // CAPTCHA 반환 시 Wikipedia 폴백 동작 확인
    const mockFallbackFetch = async (url) => {
      const s = String(url);
      if (s.includes('duckduckgo.com')) {
        return new Response('<div class="anomaly-modal">Please complete the following challenge</div>', {
          status: 200,
          headers: { 'content-type': 'text/html; charset=utf-8' },
        });
      }
      if (s.includes('ko.wikipedia.org')) {
        return new Response(
          JSON.stringify({
            query: {
              search: [
                {
                  title: '양자 컴퓨팅',
                  snippet: '<span class="searchmatch">양자</span> 역학을 활용한 계산 방식입니다.',
                },
              ],
            },
          }),
          { status: 200, headers: { 'content-type': 'application/json; charset=utf-8' } }
        );
      }
      return new Response(JSON.stringify({ query: { search: [] } }), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      });
    };

    const fallbackOut = await lib.executeWebSearch({
      query: '양자 컴퓨팅',
      maxResults: 3,
      fetchImpl: mockFallbackFetch,
      lookup: publicLookup,
    });
    assert.equal(fallbackOut.ok, true);
    assert.equal(fallbackOut.results.length, 1);
    assert.equal(fallbackOut.results[0].source, 'wikipedia-ko');
    assert.equal(fallbackOut.results[0].title, '양자 컴퓨팅');
    assert.ok(fallbackOut.results[0].url.startsWith('https://ko.wikipedia.org/wiki/'));
  });

  it('3) executeWebRead가 script/style/nav를 제거하고 제목과 본문을 maxChars 한도 내로 정제한다', async () => {
    const longParagraph = '본문 문단 내용입니다. '.repeat(80);
    const sampleHtml = `
      <!doctype html>
      <html>
        <head>
          <title>테스트 기사 &amp; 요약</title>
          <style>body { color: red; }</style>
          <script>window.__secret = "SHOULD_NOT_APPEAR";</script>
        </head>
        <body>
          <header><nav>메뉴1 메뉴2 네비게이션 숨김</nav></header>
          <aside>사이드바 광고</aside>
          <main>
            <h1>첫 번째 헤딩</h1>
            <p>안녕하세요 &nbsp; RONA&nbsp;&quot;테스트&quot; 본문입니다.</p>
            <div>${longParagraph}</div>
          </main>
          <footer>저작권 푸터 숨김</footer>
          <noscript>스크립트 비활성 안내</noscript>
          <svg><text>SVG 숨김</text></svg>
          <iframe>프레임 숨김</iframe>
        </body>
      </html>
    `;

    const mockFetch = async () =>
      new Response(sampleHtml, {
        status: 200,
        headers: { 'content-type': 'text/html; charset=utf-8' },
      });

    const out = await lib.executeWebRead({
      url: 'https://article.example.com/post/1',
      maxChars: 550,
      fetchImpl: mockFetch,
      lookup: publicLookup,
    });

    assert.equal(out.ok, true);
    assert.equal(out.title, '테스트 기사 & 요약');
    assert.equal(out.truncated, true);
    assert.ok(out.content.length <= 550);
    assert.ok(out.content.includes('첫 번째 헤딩'));
    assert.ok(out.content.includes('RONA "테스트" 본문입니다.'));
    assert.equal(out.content.includes('SHOULD_NOT_APPEAR'), false);
    assert.equal(out.content.includes('color: red'), false);
    assert.equal(out.content.includes('네비게이션 숨김'), false);
    assert.equal(out.content.includes('저작권 푸터 숨김'), false);
    assert.equal(out.content.includes('사이드바 광고'), false);
    assert.equal(out.content.includes('SVG 숨김'), false);
  });

  it('4) mergeSamplingBody가 engineKind=bmoe에서 tools를 제거하고 engineKind=llama에서 tools를 유지한다', () => {
    const preset = lib.defaultLlmPreset();
    const tools = [
      {
        type: 'function',
        function: {
          name: 'web_search',
          description: '웹 검색',
          parameters: { type: 'object', properties: { query: { type: 'string' } }, required: ['query'] },
        },
      },
    ];

    const bmoeBody = lib.mergeSamplingBody(
      { model: 'test-moe', messages: [{ role: 'user', content: 'hi' }], tools, tool_choice: 'auto' },
      preset,
      { engineKind: 'bmoe' }
    );
    assert.equal('tools' in bmoeBody, false);
    assert.equal('tool_choice' in bmoeBody, false);

    const llamaBody = lib.mergeSamplingBody(
      { model: 'test-llama', messages: [{ role: 'user', content: 'hi' }], tools, tool_choice: 'auto' },
      preset,
      { engineKind: 'llama' }
    );
    assert.ok(Array.isArray(llamaBody.tools));
    assert.equal(llamaBody.tools.length, 1);
    assert.equal(llamaBody.tool_choice, 'auto');

    // 빈 tools 배열은 llama에서도 깔끔히 제거
    const llamaEmptyTools = lib.mergeSamplingBody(
      { model: 'test-llama', messages: [{ role: 'user', content: 'hi' }], tools: [], tool_choice: 'auto' },
      preset,
      { engineKind: 'llama' }
    );
    assert.equal('tools' in llamaEmptyTools, false);
    assert.equal('tool_choice' in llamaEmptyTools, false);
  });
});
