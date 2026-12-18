#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

if ! command -v node >/dev/null 2>&1; then
  echo "Node.js 20 이상이 필요합니다. https://nodejs.org 에서 설치한 뒤 다시 실행해 주세요."
  exit 1
fi

if [ ! -f dist/server.mjs ]; then
  echo "처음 실행이라 서버를 빌드합니다..."
  npm install --no-audit --no-fund
  npm run build
fi

# 런타임이 없으면 첫 실행 시 자동으로 내려받고 SHA256을 검증합니다.
exec node dist/server.mjs --auto-runtime "$@"
