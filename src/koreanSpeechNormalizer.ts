export interface KoreanTtsChunkOptions {
  readNarration?: boolean;
  preserveExpressiveTags?: boolean;
  maxChunkChars?: number;
}

const EXPRESSIVE_TAG_TOKENS: Record<string, string> = {
  laugh: '__RONA_EXPR_LAUGH__',
  sigh: '__RONA_EXPR_SIGH__',
  breath: '__RONA_EXPR_BREATH__',
};

const EXPRESSIVE_TAG_RESTORE: Record<string, string> = {
  __RONA_EXPR_LAUGH__: '<laugh>',
  __RONA_EXPR_SIGH__: '<sigh>',
  __RONA_EXPR_BREATH__: '<breath>',
};

function stripNestedParens(input: string): string {
  let prev = input;
  for (let i = 0; i < 6; i++) {
    const next = prev.replace(/\([^()]*\)/g, ' ').replace(/（[^（）]*）/g, ' ');
    if (next === prev) break;
    prev = next;
  }
  return prev;
}

function stripAsteriskNarration(input: string): string {
  // 굵은 강조(**...**)가 아니라 역할극 행동 묘사(*...*)를 우선 제거하되, 이중 별표 지문도 함께 정리합니다.
  return input
    .replace(/\*\*([^*\n]+?)\*\*/g, '$1')
    .replace(/\*([^*\r\n]+?)\*/g, ' ')
    .replace(/\*([^*]+?)\*/g, ' ');
}

/**
 * 말줄임표(..., ……, …, ⋯, ..)를 TTS가 과도한 무음을 생성하지 않도록 정규화합니다.
 * - 문장 중간 말줄임표 -> 짧은 자연 쉼표 `, `
 * - 물음표/느낌표 앞 말줄임표 -> 제거 (`정말...?` -> `정말?`)
 * - 문장 끝(문자열/줄바꿈 끝, 닫는 따옴표/괄호 앞 포함) 말줄임표 -> 마침표 `.`
 * - 줄 맨 앞 선행 말줄임표 -> 제거
 * - 소수점(3.5, 1.2 등)의 단일 마침표는 절대 변경하지 않습니다.
 */
export function normalizeEllipsisForTts(rawText: string): string {
  if (typeof rawText !== 'string' || !rawText) return '';
  let text = rawText;
  const MARKER = '__RONA_ELLIPSIS__';
  text = text.replace(/(?:[…⋯]+|\.{2,})(?:\s*(?:[…⋯]+|\.{2,}))*/g, MARKER);
  if (!text.includes(MARKER)) return rawText;

  text = text.replace(new RegExp(`(^|\\n)([ \\t]*["'“”‘’(\\[\\s]*)${MARKER}[ \\t]*`, 'g'), '$1$2');
  text = text.replace(new RegExp(`[ \\t]*${MARKER}[ \\t]*([!?]+)`, 'g'), '$1');
  text = text.replace(new RegExp(`[ \\t]*${MARKER}(?=[ \\t]*["'”’)\\]]*(?:\\r?\\n|$))`, 'g'), '.');
  text = text.replace(new RegExp(`[,;][ \\t]*${MARKER}[ \\t]*`, 'g'), ', ');
  text = text.replace(new RegExp(`[ \\t]*${MARKER}[ \\t]*[,;]`, 'g'), ', ');
  text = text.replace(new RegExp(`[ \\t]*${MARKER}[ \\t]*`, 'g'), ', ');
  text = text.replace(/([.!?])[ \t]*,[ \t]*/g, '$1 ');
  text = text.replace(/[ \t]+([.,!?])/g, '$1');
  text = text.replace(/,[ \t]*,+/g, ', ');
  text = text.replace(/^[ \t]*,[ \t]*/gm, '');
  text = text.replace(/[ \t]{2,}/g, ' ');
  return text.trim();
}

function cleanupPunctuationAndWhitespace(input: string): string {
  let s = input;
  // 말줄임표·연속 물결표 정리 (과도한 무음 및 발음 깨짐 방지)
  s = normalizeEllipsisForTts(s);
  s = s.replace(/[~～]{2,}/g, '~');
  s = s.replace(/([!?])\1{2,}/g, '$1$1');
  // 공백·쉼표 중복 정리
  s = s.replace(/[ \t]+/g, ' ');
  s = s.replace(/\s*,\s*,+/g, ', ');
  s = s.replace(/\r?\n{2,}/g, '\n');
  s = s.replace(/[ \t]*\n[ \t]*/g, '\n');
  return s.trim();
}

function hasSpeakableContent(text: string): boolean {
  const withoutTags = text.replace(/<(?:laugh|sigh|breath)>/gi, '').replace(/__RONA_EXPR_[A-Z]+__/g, '');
  return /[가-힣a-zA-Z0-9]/.test(withoutTags);
}

/**
 * 한국어 문장 경계(. ! ? ~ 요 다 죠 네 까 뒤 공백/줄바꿈)를 우선으로 maxChunkChars 이내 분할합니다.
 */
function splitKoreanIntoChunks(text: string, maxChunkChars: number): string[] {
  const limit = Math.max(20, Math.min(1000, Math.trunc(maxChunkChars)));
  const paragraphs = text
    .split(/\n+/)
    .map((p) => p.trim())
    .filter(Boolean);

  const sentences: string[] = [];
  for (const para of paragraphs) {
    // 1차: 문장부호(. ! ? ~ …) 또는 한국어 종결어미(요/다/죠/네/까) + 공백 경계 기준 분할
    const parts: string[] = [];
    let start = 0;
    const boundaryRe = /([.!?~…]+|[요다죠네까](?=[.!?"'”’\s]|$))(["'”’)\]]*)(?:\s+|$)/g;
    let m: RegExpExecArray | null;
    while ((m = boundaryRe.exec(para)) !== null) {
      const end = m.index + m[0].length;
      const candidate = para.slice(start, end).trim();
      // 종결어미 1글자 매칭은 최소 6자 이상 문장일 때만 분리해 오분할("요리" 등) 방지
      const isSyllableEnding = /^[요다죠네까]$/.test(m[1]);
      if (isSyllableEnding) {
        const nextChar = para[m.index + 1] ?? '';
        const followedBySpaceOrEnd = nextChar === '' || /[\s.!?"'”’]/.test(nextChar);
        if (!followedBySpaceOrEnd || candidate.length < 6) {
          continue;
        }
      }
      if (candidate) {
        parts.push(candidate);
        start = end;
      }
    }
    const tail = para.slice(start).trim();
    if (tail) parts.push(tail);
    if (parts.length === 0 && para) parts.push(para);
    sentences.push(...parts);
  }

  const chunks: string[] = [];
  let current = '';

  const pushOversized = (seg: string) => {
    let rest = seg.trim();
    while (rest.length > limit) {
      const slice = rest.slice(0, limit);
      let cut = -1;
      for (const re of [/[.!?~…]\s+/g, /,\s+/g, /[요다죠네까]\s+/g, /\s+/g]) {
        let lastEnd = -1;
        let match: RegExpExecArray | null;
        while ((match = re.exec(slice)) !== null) {
          lastEnd = match.index + match[0].length;
        }
        if (lastEnd >= Math.floor(limit * 0.45)) {
          cut = lastEnd;
          break;
        }
      }
      if (cut <= 0) cut = limit;
      const head = rest.slice(0, cut).trim();
      if (head) chunks.push(head);
      rest = rest.slice(cut).trim();
    }
    if (rest) {
      current = rest;
    }
  };

  for (const sentence of sentences) {
    if (!sentence) continue;
    if (!current) {
      if (sentence.length <= limit) {
        current = sentence;
      } else {
        pushOversized(sentence);
      }
      continue;
    }
    if (current.length + 1 + sentence.length <= limit) {
      current = `${current} ${sentence}`;
    } else {
      chunks.push(current);
      current = '';
      if (sentence.length <= limit) {
        current = sentence;
      } else {
        pushOversized(sentence);
      }
    }
  }
  if (current) chunks.push(current);

  return chunks
    .map((c) => c.trim())
    .filter((c) => c.length > 0 && hasSpeakableContent(c));
}

export function prepareKoreanTtsChunks(rawText: string, opts: KoreanTtsChunkOptions = {}): string[] {
  if (typeof rawText !== 'string' || !rawText.trim()) return [];
  const readNarration = opts.readNarration === true;
  const preserveExpressiveTags = opts.preserveExpressiveTags === true;
  const maxChunkChars =
    typeof opts.maxChunkChars === 'number' && Number.isFinite(opts.maxChunkChars) && opts.maxChunkChars > 0
      ? Math.trunc(opts.maxChunkChars)
      : 200;

  let text = rawText.normalize('NFC');

  // 숨은 감정 태그([[EMO:...]]) 완전 제거 (음성 발화 누출 방지)
  text = text.replace(/\[\[\s*EMO\s*:\s*[a-zA-Z0-9가-힣_-]{1,36}(?:\s*:\s*[0-9]*\.?[0-9]+)?\s*\]\]/gi, ' ');

  // 사고 과정·도구 호출·코드 블록 제거
  text = text.replace(/<think>[\s\S]*?<\/think>/gi, ' ');
  text = text.replace(/<think>[\s\S]*$/gi, ' ');
  text = text.replace(/<tool_call>[\s\S]*?<\/tool_call>/gi, ' ');
  text = text.replace(/<tool_call>[\s\S]*$/gi, ' ');
  text = text.replace(/```[\s\S]*?```/g, ' ');
  text = text.replace(/`([^`\n]+)`/g, '$1');

  // 마크다운 이미지 제거, 링크는 표시 텍스트만 보존, 노출 URL 제거
  text = text.replace(/!\[[^\]]*\]\([^)]*\)/g, ' ');
  text = text.replace(/\[([^\]]+)\]\((?:https?:\/\/|\/|#)[^)]*\)/g, '$1');
  text = text.replace(/https?:\/\/[^\s<>()]+/gi, ' ');

  // 감정 태그 처리 (<laugh>, <sigh>, <breath>)
  if (preserveExpressiveTags) {
    text = text.replace(/<(laugh|sigh|breath)>/gi, (_m, tag: string) => {
      const key = tag.toLowerCase();
      return ` ${EXPRESSIVE_TAG_TOKENS[key] || ''} `;
    });
  } else {
    text = text.replace(/<(?:laugh|sigh|breath)>/gi, ', ');
  }

  // 나머지 HTML 태그 제거
  text = text.replace(/<[^>]+>/g, ' ');

  // 마크다운 헤더·인용·불릿 기호 정리
  text = text.replace(/^[ \t]*(?:#{1,6}|>|[-•])+[ \t]+/gm, '');

  const beforeNarrationStrip = text;
  if (!readNarration) {
    const stripped = stripAsteriskNarration(stripNestedParens(text));
    if (hasSpeakableContent(stripped)) {
      text = stripped;
    } else {
      // 전체 문장이 지문뿐이어서 비게 되는 경우에만 괄호/별표 기호만 벗겨 원문 유지
      text = beforeNarrationStrip.replace(/[()*（）]/g, ' ');
    }
  } else {
    // 지문 읽기 허용 시 별표 기호만 깔끔히 제거
    text = text.replace(/\*+/g, ' ');
  }

  text = cleanupPunctuationAndWhitespace(text);

  if (preserveExpressiveTags) {
    for (const [placeholder, tag] of Object.entries(EXPRESSIVE_TAG_RESTORE)) {
      text = text.split(placeholder).join(tag);
    }
    text = text.replace(/[ \t]+/g, ' ').trim();
  }

  if (!text || !hasSpeakableContent(text)) return [];
  return splitKoreanIntoChunks(text, maxChunkChars);
}

const KOREAN_HALLUCINATION_EXACT_PATTERNS: RegExp[] = [
  /^mbc\s*뉴스(?:\s*[가-힣]{1,6}(?:입니다)?)?$/i,
  /^시청\s*해\s*주셔서\s*감사합니다$/,
  /^구독과\s*좋아요(?:\s*(?:부탁드립니다|눌러주세요|감사합니다|알림\s*설정까지))?$/,
  /^자막\s*제공(?:\s*(?:및\s*광고\s*문의|배달의민족|한국어))?$/,
  /^진행에\s*[가-힣\s]{0,12}$/,
  /^영상\s*편집\s*[가-힣\s]{0,12}$/,
];

export function filterKoreanSttHallucinations(transcript: string): string {
  if (typeof transcript !== 'string') return '';
  let text = transcript.normalize('NFC');
  // SenseVoice 특수 태그 제거 (<|ko|>, <|NEUTRAL|>, <|Speech|>, <|withitn|> 등)
  text = text.replace(/<\|[^|>]+\|>/g, ' ');
  text = text.replace(/\s+/g, ' ').trim();
  if (!text) return '';

  // 단독 문장(또는 환각 문구로만 구성된 출력) 여부 검사
  const segments = text
    .split(/(?<=[.!?…])\s+|\n+/)
    .map((seg) => seg.replace(/^["'“”‘’(\[\s]+|["'“”‘’)\]\s.!?,~…]+$/g, '').trim())
    .filter(Boolean);

  if (segments.length === 0) return '';

  const allHallucination = segments.every((seg) =>
    KOREAN_HALLUCINATION_EXACT_PATTERNS.some((re) => re.test(seg))
  );
  if (allHallucination) {
    return '';
  }
  return text;
}
