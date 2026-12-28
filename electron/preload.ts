import { contextBridge, ipcRenderer } from 'electron';
import type { DesktopSettings } from '../src/types';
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
};

contextBridge.exposeInMainWorld('ronaDesktop', desktopApi);
