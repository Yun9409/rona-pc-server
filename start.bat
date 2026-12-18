@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title RONA PC 서버

where node >nul 2>nul
if errorlevel 1 (
  echo Node.js 20 이상이 필요합니다. https://nodejs.org 에서 설치한 뒤 다시 실행해 주세요.
  pause
  exit /b 1
)

if not exist "dist\server.mjs" (
  echo 처음 실행이라 서버를 빌드합니다...
  call npm install --no-audit --no-fund
  if errorlevel 1 goto :fail
  call npm run build
  if errorlevel 1 goto :fail
)

rem 번들 CUDA 런타임이 없으면 첫 실행 시 자동으로 내려받고 SHA256을 검증합니다.
node dist\server.mjs --auto-runtime %*
if errorlevel 1 goto :fail
exit /b 0

:fail
echo.
echo 서버를 시작하지 못했습니다. 위 메시지를 확인해 주세요.
pause
exit /b 1
