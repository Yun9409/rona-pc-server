export const EMBEDDED_WATCHDOG_PING_TIMEOUT_MS = 12_000;
export const EMBEDDED_WATCHDOG_FAILURE_THRESHOLD = 4;

export interface WatchdogWorkStatus {
  busy?: boolean;
  sdBusy?: boolean;
  sdRunning?: number | boolean;
  sdQueued?: number;
  llmBusy?: boolean;
  activeLlmRequests?: number;
  videoBusy?: boolean;
  videoRunning?: number | boolean;
  videoQueued?: number;
  state?: string;
}

const BUSY_STATES = new Set([
  'SD_LOADING',
  'SD_GENERATING',
  'LLM_LOADING',
  'LLM_GENERATING',
  'VIDEO_LOADING',
  'VIDEO_GENERATING',
]);

export function isServerWorkBusy(status?: WatchdogWorkStatus | null): boolean {
  if (!status) return false;
  if (status.busy === true) return true;
  if (status.sdBusy === true) return true;
  if (status.llmBusy === true) return true;
  if (status.videoBusy === true) return true;
  if (status.sdRunning === true || (typeof status.sdRunning === 'number' && status.sdRunning > 0)) {
    return true;
  }
  if (typeof status.sdQueued === 'number' && status.sdQueued > 0) return true;
  if (typeof status.activeLlmRequests === 'number' && status.activeLlmRequests > 0) return true;
  if (status.videoRunning === true || (typeof status.videoRunning === 'number' && status.videoRunning > 0)) {
    return true;
  }
  if (typeof status.videoQueued === 'number' && status.videoQueued > 0) return true;
  if (typeof status.state === 'string' && BUSY_STATES.has(status.state)) return true;
  return false;
}

export interface EmbeddedWatchdogControllerOptions {
  pingTimeoutMs?: number;
  failureThreshold?: number;
  shouldSkip?: () => boolean;
  isBusy: () => boolean;
  isListening: () => boolean;
  ping: (timeoutMs: number) => Promise<{ ok: boolean; status?: number }>;
  restart: (reason: string) => Promise<unknown> | void;
}

export interface EmbeddedWatchdogController {
  tick: () => Promise<'skipped' | 'busy' | 'ok' | 'failure' | 'restarted'>;
  getConsecutiveFailures: () => number;
  reset: () => void;
}

export function createEmbeddedWatchdogController(
  opts: EmbeddedWatchdogControllerOptions
): EmbeddedWatchdogController {
  const pingTimeoutMs = opts.pingTimeoutMs ?? EMBEDDED_WATCHDOG_PING_TIMEOUT_MS;
  const failureThreshold = Math.max(1, opts.failureThreshold ?? EMBEDDED_WATCHDOG_FAILURE_THRESHOLD);
  let consecutiveFailures = 0;

  return {
    getConsecutiveFailures: () => consecutiveFailures,
    reset: () => {
      consecutiveFailures = 0;
    },
    tick: async () => {
      if (opts.shouldSkip?.()) return 'skipped';
      if (opts.isBusy()) {
        consecutiveFailures = 0;
        return 'busy';
      }
      if (!opts.isListening()) {
        consecutiveFailures = 0;
        await opts.restart('watchdog-not-listening');
        return 'restarted';
      }
      try {
        const res = await opts.ping(pingTimeoutMs);
        if (res?.ok) {
          consecutiveFailures = 0;
          return 'ok';
        }
        if (opts.isBusy()) {
          consecutiveFailures = 0;
          return 'busy';
        }
        consecutiveFailures += 1;
        if (consecutiveFailures >= failureThreshold) {
          consecutiveFailures = 0;
          await opts.restart(`watchdog-ping-http-${res?.status ?? 'error'}`);
          return 'restarted';
        }
        return 'failure';
      } catch {
        if (opts.isBusy()) {
          consecutiveFailures = 0;
          return 'busy';
        }
        consecutiveFailures += 1;
        if (consecutiveFailures >= failureThreshold) {
          consecutiveFailures = 0;
          await opts.restart('watchdog-ping-timeout');
          return 'restarted';
        }
        return 'failure';
      }
    },
  };
}
