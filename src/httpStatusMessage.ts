/** HTTP 상태 코드를 사용자에게 노출할 한국어 원인 안내로 변환합니다. */
export function describeHttpStatusKo(status: number): string {
  switch (status) {
    case 400:
      return '요청 형식이 올바르지 않습니다';
    case 401:
      return '인증에 실패했습니다';
    case 403:
      return '접근 권한이 없습니다';
    case 404:
      return '요청한 경로 또는 리소스를 찾을 수 없습니다';
    case 408:
    case 504:
      return '응답 시간이 초과되었습니다';
    case 413:
      return '요청 크기가 허용 한도를 초과했습니다';
    case 429:
      return '요청 한도를 초과했습니다. 잠시 후 다시 시도해 주세요';
    case 502:
    case 503:
      return '원격 서버에 일시적으로 연결할 수 없습니다';
    default:
      if (status >= 500) return '서버 내부 오류가 발생했습니다';
      if (status >= 400) return '요청을 처리할 수 없습니다';
      return '응답 오류가 발생했습니다';
  }
}
