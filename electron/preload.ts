import { contextBridge, ipcRenderer } from 'electron';
import {
  COMPANION_OVERLAY_CHANNEL_PREFIX,
  isAllowedCompanionOverlayAction,
  validateCompanionOverlayMessage,
  type CompanionOverlayAction,
  type CompanionOverlaySyncedState,
} from '../src/companionOverlayPolicy';
import type { CompanionOverlayBounds, DesktopSettings } from '../src/types';
import type { DesktopUpdateCheckResult, DesktopUpdateProgress } from '../src/desktopUpdater';
import type { ExternalHttpFetchRequest, ExternalHttpFetchResponse } from '../src/externalHttpProxy';

export interface DesktopPickFileFilter {
  name: string;
  extensions: string[];
}

export interface DesktopPickFileOptions {
  title?: string;
  defaultPath?: string;
  multiple?: boolean;
  filters?: DesktopPickFileFilter[];
  category?: 'checkpoints' | 'loras' | 'vae' | 'encoders' | 'upscalers' | 'llm' | 'media' | 'any';
}

export interface DesktopPickedFileEntry {
  path: string;
  name: string;
  sizeBytes: number;
}

export interface DesktopPickFileResult {
  cancelled: boolean;
  files: DesktopPickedFileEntry[];
}

export interface DesktopPickDirectoryOptions {
  title?: string;
  defaultPath?: string;
}

export interface DesktopPickDirectoryResult {
  cancelled: boolean;
  path: string;
}

export interface DesktopServerInfo {
  ok: boolean;
  version: string;
  baseUrl: string;
  lanUrl: string;
  port: number;
  requestedPort?: number;
  portConflict?: boolean;
  portConflictMessage?: string;
  lastStartupError?: string;
  httpReachable?: boolean;
  httpPingLatencyMs?: number;
  httpPingError?: string;
  diagnosticLogs?: string[];
  authEnabled: boolean;
  authToken: string;
  state: string;
  stateLabel: string;
  gpu: {
    backend: string;
    deviceName: string;
    vramTotalMb: number;
    vramFreeMb: number;
    vramUsedMb: number;
    driverVersion: string;
    computeCap: string;
    smArch: string;
  };
  cpu: {
    model: string;
    logicalCores: number;
    totalRamMb: number;
  };
  runtime: {
    llamaReady: boolean;
    sdReady: boolean;
    sdCliReady?: boolean;
    llamaServer: string;
    sdServer: string;
    sdCli?: string;
    cudaSource: string;
    cudaVersion: string;
  };
  engine: {
    llmRunning: boolean;
    llmModelName: string;
    sdRunning: boolean;
    sdModelName: string;
  };
  models: {
    counts: Record<string, number>;
    total: number;
    items: Array<{
      id: string;
      filename: string;
      displayName: string;
      category: string;
      relativePath: string;
      sizeBytes: number;
    }>;
  };
}

export interface RonaDesktopApi {
  readonly isDesktop: true;
  readonly platform: string;
  getDesktopSettings: () => Promise<DesktopSettings>;
  updateDesktopSettings: (patch: Partial<DesktopSettings>) => Promise<DesktopSettings>;
  onDesktopSettingsChanged: (listener: (settings: DesktopSettings) => void) => () => void;
  hideToTray: () => Promise<void>;
  showWindow: () => Promise<void>;
  quitApp: () => Promise<void>;
  pickFile: (options?: DesktopPickFileOptions) => Promise<DesktopPickFileResult>;
  pickDirectory: (options?: DesktopPickDirectoryOptions) => Promise<DesktopPickDirectoryResult>;
  getServerInfo: () => Promise<DesktopServerInfo>;
  getDiagnosticLogs: () => Promise<string[]>;
  restartServer: () => Promise<DesktopServerInfo>;
  onServerRestarted: (listener: (info: DesktopServerInfo) => void) => () => void;
  rescanModels: () => Promise<DesktopServerInfo['models']>;
  copyServerAddress: () => Promise<{ ok: boolean; url: string }>;
  openVoicesFolder: () => Promise<{ ok: boolean; folderPath?: string; error?: string }>;
  openExternal: (url: string) => Promise<{ ok: boolean }>;
  httpFetch: (req: ExternalHttpFetchRequest) => Promise<ExternalHttpFetchResponse>;
  checkDesktopUpdate: () => Promise<DesktopUpdateCheckResult>;
  downloadAndInstallUpdate: (opts?: {
    downloadUrl?: string;
    assetName?: string;
    expectedSha256?: string;
  }) => Promise<{ ok: boolean; installerPath?: string; error?: string }>;
  onDesktopUpdateProgress: (listener: (progress: DesktopUpdateProgress) => void) => () => void;
  onWindowRestored: (listener: () => void) => () => void;
  companionOverlay: {
    ping: () => Promise<{ ok: boolean; data?: unknown; error?: string }>;
    getState: () => Promise<{ ok: boolean; data?: unknown; error?: string }>;
    open: (opts?: {
      syncState?: CompanionOverlaySyncedState;
      bounds?: Partial<CompanionOverlayBounds>;
    }) => Promise<{ ok: boolean; data?: unknown; error?: string }>;
    close: () => Promise<{ ok: boolean; data?: unknown; error?: string }>;
    setBounds: (
      bounds: Partial<CompanionOverlayBounds>
    ) => Promise<{ ok: boolean; data?: unknown; error?: string }>;
    moveBy: (dx: number, dy: number) => Promise<{ ok: boolean; data?: unknown; error?: string }>;
    setAlwaysOnTop: (
      alwaysOnTop: boolean
    ) => Promise<{ ok: boolean; data?: unknown; error?: string }>;
    setClickThrough: (
      ignore: boolean,
      locked?: boolean
    ) => Promise<{ ok: boolean; data?: unknown; error?: string }>;
    setRoaming: (
      enabled: boolean,
      paused?: boolean
    ) => Promise<{ ok: boolean; data?: unknown; error?: string }>;
    syncState: (
      state: CompanionOverlaySyncedState
    ) => Promise<{ ok: boolean; data?: unknown; error?: string }>;
    focusMain: () => Promise<{ ok: boolean; data?: unknown; error?: string }>;
    onStateChanged: (listener: (state: unknown) => void) => () => void;
    onSyncedState: (listener: (state: unknown) => void) => () => void;
  };
}

function invokeCompanionOverlay(
  action: CompanionOverlayAction,
  payload?: Record<string, unknown>
): Promise<{ ok: boolean; data?: unknown; error?: string }> {
  if (!isAllowedCompanionOverlayAction(action)) {
    return Promise.resolve({ ok: false, error: '허용되지 않은 컴패니언 오버레이 액션입니다.' });
  }
  return ipcRenderer.invoke('desktop:companion-overlay:invoke', {
    action,
    ...(payload !== undefined ? { payload } : {}),
  });
}

const desktopApi: RonaDesktopApi = {
  isDesktop: true,
  platform: process.platform,
  getDesktopSettings: () => ipcRenderer.invoke('desktop:get-settings'),
  updateDesktopSettings: (patch) => ipcRenderer.invoke('desktop:update-settings', patch ?? {}),
  onDesktopSettingsChanged: (listener) => {
    if (typeof listener !== 'function') return () => {};
    const handler = (_event: Electron.IpcRendererEvent, next: DesktopSettings) => {
      try {
        listener(next);
      } catch {
        /* 렌더러 콜백 오류 무시 */
      }
    };
    ipcRenderer.on('desktop:settings-changed', handler);
    return () => {
      ipcRenderer.removeListener('desktop:settings-changed', handler);
    };
  },
  hideToTray: () => ipcRenderer.invoke('desktop:hide-to-tray'),
  showWindow: () => ipcRenderer.invoke('desktop:show-window'),
  quitApp: () => ipcRenderer.invoke('desktop:quit-app'),
  pickFile: (options) => ipcRenderer.invoke('desktop:pick-file', options ?? {}),
  pickDirectory: (options) => ipcRenderer.invoke('desktop:pick-directory', options ?? {}),
  getServerInfo: () => ipcRenderer.invoke('desktop:get-server-info'),
  getDiagnosticLogs: () => ipcRenderer.invoke('desktop:get-diagnostic-logs'),
  restartServer: () => ipcRenderer.invoke('desktop:restart-server'),
  onServerRestarted: (listener) => {
    if (typeof listener !== 'function') return () => {};
    const handler = (_event: Electron.IpcRendererEvent, info: DesktopServerInfo) => {
      try {
        listener(info);
      } catch {
        /* ignore renderer callback error */
      }
    };
    ipcRenderer.on('desktop:server-restarted', handler);
    return () => {
      ipcRenderer.removeListener('desktop:server-restarted', handler);
    };
  },
  rescanModels: () => ipcRenderer.invoke('desktop:rescan-models'),
  copyServerAddress: () => ipcRenderer.invoke('desktop:copy-server-address'),
  openVoicesFolder: () => ipcRenderer.invoke('desktop:open-voices-folder'),
  openExternal: (url) => ipcRenderer.invoke('desktop:open-external', url),
  httpFetch: (req) => ipcRenderer.invoke('desktop:http-fetch', req),
  checkDesktopUpdate: () => ipcRenderer.invoke('desktop:check-update'),
  downloadAndInstallUpdate: (opts) => ipcRenderer.invoke('desktop:download-and-install-update', opts ?? {}),
  onDesktopUpdateProgress: (listener) => {
    if (typeof listener !== 'function') return () => {};
    const handler = (_event: Electron.IpcRendererEvent, progress: DesktopUpdateProgress) => {
      try {
        listener(progress);
      } catch {
        /* 렌더러 콜백 오류 무시 */
      }
    };
    ipcRenderer.on('desktop:update-progress', handler);
    return () => {
      ipcRenderer.removeListener('desktop:update-progress', handler);
    };
  },
  onWindowRestored: (listener) => {
    if (typeof listener !== 'function') return () => {};
    const handler = () => {
      try {
        listener();
      } catch {
        /* ignore renderer callback error */
      }
    };
    ipcRenderer.on('desktop:window-restored', handler);
    return () => {
      ipcRenderer.removeListener('desktop:window-restored', handler);
    };
  },
  companionOverlay: {
    ping: () => invokeCompanionOverlay('ping'),
    getState: () => invokeCompanionOverlay('get-state'),
    open: (opts) => invokeCompanionOverlay('open', opts as Record<string, unknown> | undefined),
    close: () => invokeCompanionOverlay('close'),
    setBounds: (bounds) => invokeCompanionOverlay('set-bounds', bounds as Record<string, unknown>),
    moveBy: (dx, dy) => invokeCompanionOverlay('move-by', { dx, dy }),
    setAlwaysOnTop: (alwaysOnTop) => invokeCompanionOverlay('set-always-on-top', { alwaysOnTop }),
    setClickThrough: (ignore, locked) =>
      invokeCompanionOverlay('set-click-through', locked === undefined ? { ignore } : { ignore, locked }),
    setRoaming: (enabled, paused) =>
      invokeCompanionOverlay('set-roaming', paused === undefined ? { enabled } : { enabled, paused }),
    syncState: (state) => invokeCompanionOverlay('sync-state', state as Record<string, unknown>),
    focusMain: () => invokeCompanionOverlay('focus-main'),
    onStateChanged: (listener) => {
      if (typeof listener !== 'function') return () => {};
      const handler = (_event: Electron.IpcRendererEvent, next: unknown) => {
        try {
          listener(next);
        } catch {
          /* ignore renderer callback error */
        }
      };
      ipcRenderer.on('desktop:companion-overlay:state-changed', handler);
      return () => {
        ipcRenderer.removeListener('desktop:companion-overlay:state-changed', handler);
      };
    },
    onSyncedState: (listener) => {
      if (typeof listener !== 'function') return () => {};
      const handler = (_event: Electron.IpcRendererEvent, next: unknown) => {
        try {
          listener(next);
        } catch {
          /* ignore renderer callback error */
        }
      };
      ipcRenderer.on('desktop:companion-overlay:synced-state', handler);
      return () => {
        ipcRenderer.removeListener('desktop:companion-overlay:synced-state', handler);
      };
    },
  },
};

contextBridge.exposeInMainWorld('ronaDesktop', desktopApi);

// Strictly validated postMessage bridge for sandboxed `rona-mod-companion` iframes inside main window (zero RONA-AI edits)
interface PreloadMessageSourceLike {
  closed?: boolean;
  postMessage: (message: unknown, targetOrigin: string) => void;
}

interface PreloadMessageEventLike {
  data: unknown;
  source: unknown;
}

interface PreloadGlobalWindowLike {
  addEventListener?: (type: 'message', listener: (event: PreloadMessageEventLike) => void) => void;
}

const companionBridgeClients = new Set<PreloadMessageSourceLike>();

function broadcastCompanionOverlayEventToIframes(
  eventName: 'state-changed' | 'synced-state',
  data: unknown
): void {
  for (const clientWin of Array.from(companionBridgeClients)) {
    try {
      if (clientWin.closed) {
        companionBridgeClients.delete(clientWin);
        continue;
      }
      clientWin.postMessage(
        {
          type: `${COMPANION_OVERLAY_CHANNEL_PREFIX}event`,
          event: eventName,
          data,
        },
        '*'
      );
    } catch {
      companionBridgeClients.delete(clientWin);
    }
  }
}

ipcRenderer.on('desktop:companion-overlay:state-changed', (_event, data: unknown) => {
  broadcastCompanionOverlayEventToIframes('state-changed', data);
});

ipcRenderer.on('desktop:companion-overlay:synced-state', (_event, data: unknown) => {
  broadcastCompanionOverlayEventToIframes('synced-state', data);
});

const preloadGlobalWindow = globalThis as unknown as PreloadGlobalWindowLike;
if (typeof preloadGlobalWindow.addEventListener === 'function') {
  preloadGlobalWindow.addEventListener('message', (event: PreloadMessageEventLike) => {
    const raw = event.data as Record<string, unknown> | null;
    if (!raw || typeof raw !== 'object') return;
    if (typeof raw.type !== 'string' || !raw.type.startsWith(COMPANION_OVERLAY_CHANNEL_PREFIX)) {
      return;
    }
    // Ignore host response/event echoes
    if (
      raw.type === `${COMPANION_OVERLAY_CHANNEL_PREFIX}response` ||
      raw.type === `${COMPANION_OVERLAY_CHANNEL_PREFIX}event`
    ) {
      return;
    }

    const src = event.source as PreloadMessageSourceLike | null;
    if (!src || typeof src.postMessage !== 'function') return;

    const validated = validateCompanionOverlayMessage(raw);
    if (!validated.ok) {
      const reqId = typeof raw.requestId === 'string' ? raw.requestId : '';
      try {
        src.postMessage(
          {
            type: `${COMPANION_OVERLAY_CHANNEL_PREFIX}response`,
            action: raw.type.slice(COMPANION_OVERLAY_CHANNEL_PREFIX.length),
            requestId: reqId,
            ok: false,
            error: validated.error,
          },
          '*'
        );
      } catch {
        /* ignore */
      }
      return;
    }

    if (src !== (globalThis as unknown)) {
      companionBridgeClients.add(src);
    }

    void invokeCompanionOverlay(validated.message.action, validated.message.payload)
      .then((res) => {
        try {
          src.postMessage(
            {
              type: `${COMPANION_OVERLAY_CHANNEL_PREFIX}response`,
              action: validated.message.action,
              requestId: validated.message.requestId,
              ok: Boolean(res?.ok),
              data: res?.data,
              ...(res?.error ? { error: res.error } : {}),
            },
            '*'
          );
        } catch {
          /* ignore detached iframe */
        }
      })
      .catch((err) => {
        try {
          src.postMessage(
            {
              type: `${COMPANION_OVERLAY_CHANNEL_PREFIX}response`,
              action: validated.message.action,
              requestId: validated.message.requestId,
              ok: false,
              error: err instanceof Error ? err.message : String(err),
            },
            '*'
          );
        } catch {
          /* ignore */
        }
      });
  });
}
