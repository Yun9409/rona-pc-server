import { contextBridge, ipcRenderer } from 'electron';
import {
  isAllowedCompanionOverlayAction,
  type CompanionOverlayAction,
} from '../src/companionOverlayPolicy';

export interface CompanionOverlayPreloadEvent {
  event: 'state-changed' | 'synced-state';
  data: unknown;
}

export interface RonaCompanionOverlayApi {
  readonly isOverlay: true;
  invoke: (
    action: CompanionOverlayAction,
    payload?: Record<string, unknown>
  ) => Promise<{ ok: boolean; data?: unknown; error?: string }>;
  onEvent: (listener: (evt: CompanionOverlayPreloadEvent) => void) => () => void;
}

const overlayApi: RonaCompanionOverlayApi = {
  isOverlay: true,
  invoke: (action, payload) => {
    if (!isAllowedCompanionOverlayAction(action)) {
      return Promise.resolve({ ok: false, error: '허용되지 않은 오버레이 액션입니다.' });
    }
    return ipcRenderer.invoke('desktop:companion-overlay:invoke', {
      action,
      ...(payload !== undefined ? { payload } : {}),
    });
  },
  onEvent: (listener) => {
    if (typeof listener !== 'function') return () => {};
    const onStateChanged = (_event: Electron.IpcRendererEvent, data: unknown) => {
      try {
        listener({ event: 'state-changed', data });
      } catch {
        /* ignore renderer callback error */
      }
    };
    const onSyncedState = (_event: Electron.IpcRendererEvent, data: unknown) => {
      try {
        listener({ event: 'synced-state', data });
      } catch {
        /* ignore renderer callback error */
      }
    };
    ipcRenderer.on('desktop:companion-overlay:state-changed', onStateChanged);
    ipcRenderer.on('desktop:companion-overlay:synced-state', onSyncedState);
    return () => {
      ipcRenderer.removeListener('desktop:companion-overlay:state-changed', onStateChanged);
      ipcRenderer.removeListener('desktop:companion-overlay:synced-state', onSyncedState);
    };
  },
};

contextBridge.exposeInMainWorld('ronaCompanionOverlay', overlayApi);
