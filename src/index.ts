import { createContext, SERVER_VERSION } from './app';
import { stopZonosServer } from './audioRuntime';
import { ensureRuntimeBinaries, installState } from './cudaRuntime';
import { stopEmbeddingServer } from './embeddingRuntime';
import { createHttpServer } from './httpServer';

function line(label: string, value: string) {
  console.log(`  ${label.padEnd(14)} ${value}`);
}

async function main() {
  const ctx = await createContext();
  const server = createHttpServer(ctx);
  const { host, port } = ctx.config;

  await new Promise<void>((resolve, reject) => {
    server.once('error', reject);
    server.listen(port, host, () => resolve());
  });

  const gpu = ctx.gpu;
  const rt = ctx.runtime;
  console.log('');
  console.log(`RONA PC 서버 v${SERVER_VERSION}`);
  console.log('─'.repeat(52));
  line('GPU', `${gpu.deviceName} (${gpu.backend.toUpperCase()}${gpu.smArch ? `, ${gpu.smArch}` : ''})`);
  if (gpu.vramTotalMb > 0) line('VRAM', `전체 ${gpu.vramTotalMb}MB / 사용 가능 ${gpu.vramFreeMb}MB`);
  line('CPU', `${ctx.cpu.model} · 권장 스레드 ${ctx.cpu.recommendedThreads}/${ctx.cpu.recommendedThreadsBatch}`);
  if (gpu.backend === 'cuda') {
    const src =
      rt.cuda.source === 'system'
        ? `시스템 CUDA ${rt.cuda.version || '12.x'}`
        : rt.cuda.source === 'bundled'
          ? `번들 CUDA ${rt.cuda.version || '12.x'} 런타임 사용 중 (시스템 CUDA와 독립 실행)`
          : '없음';
    line('CUDA 런타임', `${src}${rt.cuda.path ? ` · ${rt.cuda.path}` : ''}`);
  }
  line('llama-server', rt.llamaServerPath || ctx.config.llama_binary_path || '없음 (설정 화면에서 런타임 준비)');
  line('sd-server', rt.sdServerPath || ctx.config.sd_binary_path || '없음 (설정 화면에서 런타임 준비)');
  line('모델', `${ctx.catalog.models.length}개 인식`);
  line('주소', `http://127.0.0.1:${port}/  (설정: /settings)`);
  if (ctx.config.auth_enabled) line('API 토큰', ctx.config.auth_token);
  console.log('─'.repeat(52));
  for (const w of [...ctx.catalog.warnings, ...rt.notes]) console.log(`  ! ${w}`);

  // 첫 실행 시 런타임이 없으면 자동으로 내려받고 SHA256 검증 후 runtime/ 에 보관합니다.
  const autoRuntime = process.argv.includes('--auto-runtime') || process.env.RONA_AUTO_RUNTIME === '1';
  const missing = !(ctx.config.llama_binary_path || rt.llamaServerPath) || !(ctx.config.sd_binary_path || rt.sdServerPath);
  if (autoRuntime && missing) {
    console.log('  런타임(llama-server · sd-server · CUDA)을 내려받는 중입니다. 설정 화면에서 진행률을 볼 수 있습니다.');
    let lastPct = -10;
    const watcher = setInterval(() => {
      if (installState.running && installState.percent - lastPct >= 10) {
        lastPct = installState.percent;
        console.log(`  [${String(installState.percent).padStart(3)}%] ${installState.message}`);
      }
    }, 1500);
    ensureRuntimeBinaries(ctx.config.runtime_dir, ctx.gpu.backend === 'rocm' ? 'vulkan' : ctx.gpu.backend)
      .then(() => {
        const next = ctx.refreshRuntime();
        console.log(`  런타임 준비 완료 (CUDA: ${next.cuda.source === 'system' ? '시스템' : next.cuda.source === 'bundled' ? '번들' : '없음'})`);
      })
      .catch((e) => console.log(`  ! 런타임 준비 실패: ${e instanceof Error ? e.message : e}`))
      .finally(() => clearInterval(watcher));
  }

  let closing = false;
  const shutdown = async (signal: string) => {
    if (closing) return;
    closing = true;
    console.log(`\n${signal} 수신: 엔진을 종료하고 VRAM을 반환합니다.`);
    try {
      try {
        ctx.sdConverter.cancelConversion();
      } catch {
        /* ignore */
      }
      try {
        ctx.modelDownloader.cancelDownload();
      } catch {
        /* ignore */
      }
      await stopEmbeddingServer();
      await stopZonosServer();
      await ctx.manager.unloadAll();
      await ctx.syncStore.flush();
      ctx.syncStore.dispose();
    } catch {
      /* 종료 중 오류는 무시 */
    }
    server.close(() => process.exit(0));
    setTimeout(() => process.exit(0), 2000).unref();
  };
  ctx.requestShutdown = () => shutdown('UPDATE');
  process.on('SIGINT', () => void shutdown('SIGINT'));
  process.on('SIGTERM', () => void shutdown('SIGTERM'));
}

main().catch((err) => {
  console.error('서버를 시작하지 못했습니다:', err instanceof Error ? err.message : err);
  process.exit(1);
});
