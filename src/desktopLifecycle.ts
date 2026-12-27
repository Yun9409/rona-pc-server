import { execFile } from 'node:child_process';
import net from 'node:net';

export interface DesktopDiagLogBuffer {
  record(stage: string, message: string): string;
  getLines(limit?: number): string[];
  clear(): void;
}

export function createDesktopDiagLogBuffer(maxLines = 300): DesktopDiagLogBuffer {
  const lines: string[] = [];
  const cap = Math.max(20, Math.round(maxLines));
  return {
    record(stage: string, message: string): string {
      const ts = new Date().toISOString();
      const entry = `[${ts}] [${stage}] ${message}`;
      lines.push(entry);
      if (lines.length > cap) {
        lines.splice(0, lines.length - cap);
      }
      return entry;
    },
    getLines(limit = 120): string[] {
      const n = Math.min(cap, Math.max(1, Math.round(limit || 120)));
      return lines.slice(-n);
    },
    clear(): void {
      lines.length = 0;
    },
  };
}

export async function runWithTimeout<T>(
  task: () => Promise<T>,
  timeoutMs: number,
  label: string
): Promise<{ timedOut: boolean; value?: T; error?: Error }> {
  const safeTimeout = Math.max(100, Math.round(timeoutMs));
  let timer: NodeJS.Timeout | null = null;
  let settled = false;
  try {
    const taskPromise = Promise.resolve().then(task);
    // Avoid unhandled rejection if timeout wins first
    taskPromise.catch(() => undefined);
    const outcome = await Promise.race([
      taskPromise.then((value) => {
        settled = true;
        return { timedOut: false as const, value };
      }),
      new Promise<{ timedOut: true }>((resolve) => {
        timer = setTimeout(() => {
          if (!settled) resolve({ timedOut: true });
        }, safeTimeout);
        timer.unref?.();
      }),
    ]);
    return outcome;
  } catch (err) {
    return {
      timedOut: false,
      error: err instanceof Error ? err : new Error(`${label}: ${String(err)}`),
    };
  } finally {
    if (timer) clearTimeout(timer);
  }
}

export interface PortOwnerInfo {
  pid: number;
  processName: string;
}

/**
 * Windows에서 특정 TCP 포트를 LISTENING 중인 프로세스 PID/이름을 진단용으로 조회합니다.
 * 조회 실패나 비-Windows 환경에서는 null을 반환합니다.
 */
export async function inspectPortOwner(port: number, timeoutMs = 2000): Promise<PortOwnerInfo | null> {
  if (process.platform !== 'win32' || !Number.isFinite(port) || port <= 0) {
    return null;
  }
  const runCmd = (cmd: string, args: string[]) =>
    new Promise<string>((resolve) => {
      try {
        execFile(cmd, args, { timeout: timeoutMs, windowsHide: true }, (_err, stdout) => {
          resolve(String(stdout || ''));
        });
      } catch {
        resolve('');
      }
    });

  const netstatOut = await runCmd('netstat', ['-ano', '-p', 'TCP']);
  const portPattern = new RegExp(`:${Math.trunc(port)}\\s+\\S+\\s+LISTENING\\s+(\\d+)`, 'i');
  const match = netstatOut.match(portPattern);
  if (!match) return null;
  const pid = Number(match[1]);
  if (!Number.isFinite(pid) || pid <= 0) return null;

  const taskOut = await runCmd('tasklist', ['/FI', `PID eq ${pid}`, '/FO', 'CSV', '/NH']);
  const firstLine = taskOut.split(/\r?\n/).find((l) => l.trim().startsWith('"')) || '';
  const nameMatch = firstLine.match(/^"([^"]+)"/);
  const processName = nameMatch?.[1]?.trim() || '알 수 없는 프로세스';
  return { pid, processName };
}

/**
 * 지정 포트가 잠시 후 해제되는지 최대 maxWaitMs 동안 확인합니다.
 */
export async function waitUntilPortReleased(
  port: number,
  host = '127.0.0.1',
  maxWaitMs = 2000
): Promise<boolean> {
  if (!Number.isFinite(port) || port <= 0) return true;
  const deadline = Date.now() + Math.max(100, maxWaitMs);
  const probeHost = host === '0.0.0.0' || host === '::' || !host ? '127.0.0.1' : host;

  while (Date.now() < deadline) {
    const busy = await new Promise<boolean>((resolve) => {
      const sock = net.createConnection({ port, host: probeHost });
      const done = (isBusy: boolean) => {
        try {
          sock.destroy();
        } catch {
          /* 무시 */
        }
        resolve(isBusy);
      };
      sock.setTimeout(250, () => done(false));
      sock.once('connect', () => done(true));
      sock.once('error', () => done(false));
    });
    if (!busy) return true;
    await new Promise((r) => setTimeout(r, 150));
  }
  return false;
}

export interface BindPortWithRecoveryOptions {
  targetPort: number;
  host: string;
  listenOn: (port: number, host: string) => Promise<number>;
  primaryRetryDelaysMs?: number[];
  fallbackRange?: number;
  inspectOwner?: (port: number) => Promise<PortOwnerInfo | null>;
  onLog?: (stage: string, message: string) => void;
}

export interface BindPortWithRecoveryResult {
  boundPort: number;
  requestedPort: number;
  portConflict: boolean;
  portConflictMessage: string;
  owner: PortOwnerInfo | null;
}

/**
 * 기본 포트(예: 8787) 바인딩 시 EADDRINUSE가 발생하면:
 * 1) 짧은 백오프로 기본 포트를 수 회 재시도(직전 소켓 TIME_WAIT/종료 지연 대응)
 * 2) 여전히 점유 중이면 조용히 랜덤 포트(0)로 넘어가지 않고, 점유 프로세스를 진단 기록한 뒤
 *    예측 가능한 순차 대체 포트(8788..)로 바인딩하고 충돌 경고를 명시적으로 반환합니다.
 */
export async function bindPortWithRecovery(
  opts: BindPortWithRecoveryOptions
): Promise<BindPortWithRecoveryResult> {
  const { targetPort, host, listenOn, onLog } = opts;
  const retryDelays = opts.primaryRetryDelaysMs ?? [300, 500, 700, 900];
  const fallbackRange = opts.fallbackRange ?? 10;
  const inspectOwnerFn = opts.inspectOwner ?? ((p) => inspectPortOwner(p));

  const tryBind = async (port: number) => {
    try {
      const boundPort = await listenOn(port, host);
      return { ok: true as const, boundPort };
    } catch (err) {
      return { ok: false as const, err: err as NodeJS.ErrnoException };
    }
  };

  if (targetPort === 0) {
    const boundPort = await listenOn(0, host);
    return {
      boundPort,
      requestedPort: 0,
      portConflict: false,
      portConflictMessage: '',
      owner: null,
    };
  }

  // 1차 시도 + 백오프 재시도
  let lastErr: NodeJS.ErrnoException | null = null;
  for (let attempt = 0; attempt <= retryDelays.length; attempt += 1) {
    const res = await tryBind(targetPort);
    if (res.ok) {
      if (attempt > 0) {
        onLog?.('port-bind', `포트 ${targetPort} 재시도 ${attempt}회 후 바인딩 성공.`);
      }
      return {
        boundPort: res.boundPort,
        requestedPort: targetPort,
        portConflict: false,
        portConflictMessage: '',
        owner: null,
      };
    }
    lastErr = res.err;
    if (res.err?.code !== 'EADDRINUSE') {
      throw res.err;
    }
    if (attempt < retryDelays.length) {
      const delay = retryDelays[attempt];
      onLog?.(
        'port-retry',
        `포트 ${targetPort} 점유 감지(EADDRINUSE) — ${delay}ms 후 재시도 (${attempt + 1}/${retryDelays.length})`
      );
      await new Promise((r) => setTimeout(r, delay));
    }
  }

  // 여전히 점유 중 -> 점유 프로세스 진단 후 순차 대체 포트 시도 (조용한 랜덤 포트 0 금지)
  const owner = await inspectOwnerFn(targetPort).catch(() => null);
  const ownerText = owner ? `${owner.processName} (PID ${owner.pid})` : '다른 프로세스';
  onLog?.(
    'port-conflict',
    `기본 포트 ${targetPort}이 ${ownerText}에 의해 계속 점유되어 있습니다. 순차 대체 포트를 탐색합니다.`
  );

  for (let offset = 1; offset <= fallbackRange; offset += 1) {
    const candidatePort = targetPort + offset;
    const res = await tryBind(candidatePort);
    if (res.ok) {
      const portConflictMessage = `기본 포트 ${targetPort}이 ${ownerText}에 의해 사용 중이어서 포트 ${res.boundPort}로 임시 실행 중입니다. 모바일(${targetPort}) 연동을 복구하려면 점유 프로세스를 종료한 뒤 로컬 엔진 재시작을 눌러 주세요.`;
      onLog?.('port-conflict', portConflictMessage);
      return {
        boundPort: res.boundPort,
        requestedPort: targetPort,
        portConflict: true,
        portConflictMessage,
        owner,
      };
    }
    if (res.err?.code !== 'EADDRINUSE') {
      throw res.err;
    }
  }

  const failMsg = `기본 포트 ${targetPort} 및 대체 포트(${targetPort + 1}~${targetPort + fallbackRange})가 모두 점유 중입니다(점유: ${ownerText}).`;
  onLog?.('port-error', failMsg);
  throw lastErr ?? new Error(failMsg);
}
