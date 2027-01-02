/* RONA PC 서버 브리지
 * 라나(rona-mod-lana)가 PC 브라우저에서도 그대로 동작하도록 window.rona 를 HTTP API 위에 구현합니다.
 * window.__RONA_HOST__ 는 이 어댑터 자체를 가리킵니다.
 */
(function () {
  'use strict';
  if (window.__RONA_HOST__ || window.rona) return;

  var SDK_VERSION = '1.2.1';
  var BRIDGE_VERSION = '1.2.0';
  var TOKEN_KEY = 'rona_pc_server_token';
  var STUDIO_KEY = 'rona_pc_studio_v1';
  var LORA_META_KEY = 'rona_pc_lora_meta_v1';
  var THEME_KEY = 'rona_pc_theme';
  var STORAGE_PREFIX = 'rona_pc_storage_';
  var ls = window.localStorage;

  // ───────────── 인증 ─────────────
  var params = new URLSearchParams(location.search);
  if (params.get('token')) {
    try { ls.setItem(TOKEN_KEY, params.get('token')); } catch (e) {}
    params.delete('token');
    var cleaned = location.pathname + (params.toString() ? '?' + params.toString() : '') + location.hash;
    try { history.replaceState(null, '', cleaned); } catch (e) {}
  }
  function getToken() { try { return ls.getItem(TOKEN_KEY) || ''; } catch (e) { return ''; } }
  function setToken(t) { try { ls.setItem(TOKEN_KEY, t || ''); } catch (e) {} }

  function request(path, init, retried) {
    init = init || {};
    var headers = Object.assign({}, init.headers || {});
    var tok = getToken();
    if (tok) headers['Authorization'] = 'Bearer ' + tok;
    return fetch(path, Object.assign({}, init, { headers: headers })).then(function (res) {
      if (res.status === 401 && !retried) {
        var entered = window.prompt('서버 토큰을 입력해 주세요. (PC 서버 콘솔 또는 설정 화면에서 확인할 수 있습니다)');
        if (entered) {
          setToken(entered.trim());
          return request(path, init, true);
        }
      }
      return res;
    });
  }

  function json(path, init) {
    init = init || {};
    if (init.body && typeof init.body !== 'string') {
      init.body = JSON.stringify(init.body);
      init.headers = Object.assign({ 'Content-Type': 'application/json' }, init.headers || {});
    }
    return request(path, init).then(function (res) {
      return res.text().then(function (text) {
        var data = null;
        try { data = text ? JSON.parse(text) : null; } catch (e) {}
        if (!res.ok) {
          var msg = (data && data.error && data.error.message) || ('서버 오류 (' + res.status + ')');
          throw new Error(msg);
        }
        return data;
      });
    });
  }

  function absUrl(rel) {
    var tok = getToken();
    return rel + (tok ? (rel.indexOf('?') >= 0 ? '&' : '?') + 'token=' + encodeURIComponent(tok) : '');
  }

  // ───────────── 상태 저장 ─────────────
  function loadJson(key, fallback) {
    try { var raw = ls.getItem(key); return raw ? JSON.parse(raw) : fallback; } catch (e) { return fallback; }
  }
  function saveJson(key, value) { try { ls.setItem(key, JSON.stringify(value)); } catch (e) {} }

  var studio = Object.assign({
    prompt: '', negativePrompt: 'lowres, worst quality, low quality, bad anatomy, blurry, watermark',
    promptPrefixId: '', promptPrefixText: '', width: 1024, height: 1024, steps: 28, cfgScale: 6.5,
    sampler: 'euler_a', scheduler: 'karras', seed: -1, clipSkip: -1, vaeTileSize: 0, denoisingStrength: 0.65,
    autoUpscale: false, autoUpscaleScale: 2,
    hiresFixEnabled: false, hiresFixScale: 1.5, hiresFixDenoise: 0.35, hiresFixSteps: 0,
    hiresUpscalerModel: '', hiresTileSize: 128,
    stepCache: { mode: 'default' },
    activeLoras: [], selectedModelId: '',
    serverSelectedModelId: '', serverSelectedVaeId: '', serverSelectedClipLId: '', serverSelectedClipGId: '',
    serverSelectedT5xxlId: '', serverSelectedLlmEncoderId: ''
  }, loadJson(STUDIO_KEY, {}));
  var lastGeneratedRandomSeed = 0;
  var catalog = { scannedAt: 0, counts: {}, warnings: [], models: [] };
  var serverStatus = null;
  var sdPreset = null;
  var ontologyAdviceEnabled = true;
  var activeJobId = null;
  var activeBatchCancelled = false;
  var activeImageGenState = null;
  var activeVideoJobId = null;
  var lastGeneration = null;
  var backHandlers = [];

  function persistStudio() { saveJson(STUDIO_KEY, studio); }

  function refreshCatalog(rescan) {
    var p = rescan ? json('/api/models/rescan', { method: 'POST', body: {} }) : json('/api/models');
    return p.then(function (data) {
      if (data && Array.isArray(data.models)) catalog = data;
      return catalog;
    }).catch(function () { return catalog; });
  }

  function loadCatalogOnce() {
    if (catalog.models.length > 0 || catalog.scannedAt > 0) return Promise.resolve(catalog);
    return json('/api/models').then(function (d) { if (d && d.models) catalog = d; return catalog; }).catch(function () { return catalog; });
  }

  function triFromBool(v) { return v === true ? 'on' : v === false ? 'off' : 'default'; }

  function loadSdPreset() {
    return json('/api/engine/settings').then(function (p) {
      sdPreset = (p && p.sd_default) || {};
      if (p && typeof p.ontologyAdviceEnabled === 'boolean') ontologyAdviceEnabled = p.ontologyAdviceEnabled;
      else if (p && p.server && typeof p.server.ontologyAdviceEnabled === 'boolean') ontologyAdviceEnabled = p.server.ontologyAdviceEnabled;
      return sdPreset;
    }).catch(function () {
      return json('/api/presets').then(function (p) { sdPreset = p.sd_default || {}; return sdPreset; }).catch(function () { return sdPreset || {}; });
    });
  }

  function byCategory(cats) {
    return catalog.models.filter(function (m) { return cats.indexOf(m.category) >= 0; });
  }

  function buildSnapshot() {
    var imageModels = byCategory(['checkpoints', 'diffusion_models']);
    if (!studio.serverSelectedModelId && imageModels.length > 0) studio.serverSelectedModelId = imageModels[0].id;
    if (!studio.selectedModelId) studio.selectedModelId = studio.serverSelectedModelId;
    var selected = imageModels.filter(function (m) { return m.id === studio.serverSelectedModelId; })[0];
    var vault = [];
    byCategory(['loras']).forEach(function (m) { vault.push({ path: m.id, name: m.relativePath || m.filename, sizeBytes: m.sizeBytes, category: 'loras', displayName: m.displayName }); });
    byCategory(['vae']).forEach(function (m) { vault.push({ path: m.id, name: m.filename, sizeBytes: m.sizeBytes, category: 'vae', displayName: m.displayName }); });
    byCategory(['text_encoders']).forEach(function (m) { vault.push({ path: m.id, name: m.filename, sizeBytes: m.sizeBytes, category: 'encoders', displayName: m.displayName }); });
    byCategory(['upscalers']).forEach(function (m) { vault.push({ path: m.id, name: m.filename, sizeBytes: m.sizeBytes, category: 'upscalers', displayName: m.displayName }); });
    imageModels.forEach(function (m) { vault.push({ path: m.id, name: m.filename, sizeBytes: m.sizeBytes, category: 'checkpoints', displayName: m.displayName }); });
    var remoteUpscalers = byCategory(['upscalers']).map(function (m) { return m.displayName || m.filename || m.id; }).filter(Boolean);
    var sp = sdPreset || {};
    return {
      imageBackend: 'server',
      selectedModelId: studio.serverSelectedModelId,
      sdModelName: selected ? selected.displayName : '',
      prompt: studio.prompt,
      promptPrefixId: studio.promptPrefixId,
      promptPrefixText: studio.promptPrefixText,
      width: studio.width, height: studio.height, steps: studio.steps, cfgScale: studio.cfgScale,
      sampler: studio.sampler, scheduler: studio.scheduler, seed: studio.seed,
      clipSkip: studio.clipSkip, vaeTileSize: studio.vaeTileSize,
      autoUpscale: Boolean(studio.autoUpscale),
      autoUpscaleScale: studio.autoUpscaleScale === 4 ? 4 : 2,
      hiresFixEnabled: Boolean(studio.hiresFixEnabled),
      hiresFixScale: studio.hiresFixScale === 2 ? 2 : 1.5,
      hiresFixDenoise: typeof studio.hiresFixDenoise === 'number' && isFinite(studio.hiresFixDenoise) ? studio.hiresFixDenoise : 0.35,
      hiresFixSteps: typeof studio.hiresFixSteps === 'number' && isFinite(studio.hiresFixSteps) ? Math.max(0, Math.round(studio.hiresFixSteps)) : 0,
      hiresUpscalerModel: typeof studio.hiresUpscalerModel === 'string' ? studio.hiresUpscalerModel : '',
      hiresTileSize: typeof studio.hiresTileSize === 'number' && isFinite(studio.hiresTileSize) && studio.hiresTileSize >= 32 ? Math.round(studio.hiresTileSize) : 128,
      remoteUpscalers: remoteUpscalers.length > 0 ? remoteUpscalers : undefined,
      stepCache: studio.stepCache && typeof studio.stepCache === 'object' ? Object.assign({}, studio.stepCache) : { mode: 'default' },
      negativePrompt: studio.negativePrompt, denoisingStrength: studio.denoisingStrength,
      activeLoras: studio.activeLoras,
      models: imageModels.map(function (m) {
        return {
          id: m.id, name: m.displayName, kind: m.category === 'checkpoints' ? 'checkpoint' : 'dit', downloaded: true,
          checkpointPath: m.category === 'checkpoints' ? m.id : undefined,
          ditModelPath: m.category === 'diffusion_models' ? m.id : undefined,
          originalFileName: m.filename, tags: [m.category]
        };
      }),
      vaultFiles: vault,
      loraMetadata: loadJson(LORA_META_KEY, {}),
      backendAccelerator: serverStatus && serverStatus.gpu ? serverStatus.gpu.backend : 'auto',
      hasHexagon: false,
      vaeTiling: triFromBool(sp.vae_tiling),
      flashAttn: triFromBool(sp.flash_attn),
      offloadParamsToCpu: triFromBool(sp.offload_to_cpu),
      keepClipOnCpu: triFromBool(sp.clip_on_cpu),
      keepVaeOnCpu: triFromBool(sp.vae_on_cpu),
      serverBaseUrl: location.origin,
      serverSelectedModelId: studio.serverSelectedModelId,
      serverSelectedVaeId: studio.serverSelectedVaeId,
      serverSelectedClipLId: studio.serverSelectedClipLId,
      serverSelectedClipGId: studio.serverSelectedClipGId,
      serverSelectedT5xxlId: studio.serverSelectedT5xxlId,
      serverSelectedLlmEncoderId: studio.serverSelectedLlmEncoderId,
      serverModels: catalog,
      serverStatus: toStatusSnapshot(serverStatus),
      ontologyAdviceEnabled: ontologyAdviceEnabled,
      activeGeneration: activeImageGenState ? Object.assign({}, activeImageGenState) : null
    };
  }

  function toStatusSnapshot(st) {
    if (!st) return { ok: false, reachable: false, baseUrl: location.origin, state: 'IDLE', stateLabel: '연결 대기' };
    return {
      ok: true, reachable: true, baseUrl: location.origin, version: st.version, state: st.state, stateLabel: st.stateLabel,
      gpu: st.gpu ? { backend: st.gpu.backend, deviceName: st.gpu.deviceName, vramTotalMb: st.gpu.vramTotalMb, vramFreeMb: st.gpu.vramFreeMb } : undefined,
      cuda: st.cuda ? { source: st.cuda.source, path: st.cuda.path, version: st.cuda.version } : undefined,
      models: st.models ? { counts: st.models.counts } : undefined,
      engine: st.engine ? { llmRunning: !!st.engine.llm.running, sdRunning: !!st.engine.sd.running, llmModelName: st.engine.llm.modelName } : undefined
    };
  }

  function refreshStatus() {
    return json('/api/status').then(function (s) {
      serverStatus = s;
      if (s && s.settings && typeof s.settings.ontologyAdviceEnabled === 'boolean') {
        ontologyAdviceEnabled = s.settings.ontologyAdviceEnabled;
      }
      return s;
    }).catch(function (e) {
      serverStatus = null;
      return null;
    });
  }

  function applyWork(patch) {
    if (!patch || typeof patch !== 'object') return;
    ['prompt', 'negativePrompt', 'promptPrefixId', 'promptPrefixText', 'width', 'height', 'steps', 'cfgScale', 'sampler',
      'scheduler', 'seed', 'clipSkip', 'vaeTileSize', 'denoisingStrength', 'activeLoras',
      'autoUpscale', 'autoUpscaleScale', 'hiresFixEnabled', 'hiresFixScale', 'hiresFixDenoise',
      'hiresFixSteps', 'hiresUpscalerModel', 'hiresTileSize', 'stepCache',
      'serverSelectedModelId', 'serverSelectedVaeId', 'serverSelectedClipLId', 'serverSelectedClipGId',
      'serverSelectedT5xxlId', 'serverSelectedLlmEncoderId'].forEach(function (k) {
      if (patch[k] !== undefined) studio[k] = patch[k];
    });
    if (patch.selectedModelId !== undefined) { studio.selectedModelId = patch.selectedModelId; studio.serverSelectedModelId = patch.selectedModelId; }
    persistStudio();
  }

  function applySdPresetPatch(patch) {
    var map = { vaeTiling: 'vae_tiling', flashAttn: 'flash_attn', offloadParamsToCpu: 'offload_to_cpu', keepClipOnCpu: 'clip_on_cpu', keepVaeOnCpu: 'vae_on_cpu' };
    var body = {}; var any = false;
    Object.keys(map).forEach(function (k) {
      if (patch[k] === 'on') { body[map[k]] = true; any = true; }
      else if (patch[k] === 'off') { body[map[k]] = false; any = true; }
    });
    if (typeof patch.vaeTileSize === 'number' && patch.vaeTileSize >= 64) { body.vae_tile_size = patch.vaeTileSize; any = true; }
    if (typeof patch.vaeTileOverlap === 'number' && patch.vaeTileOverlap >= 0 && patch.vaeTileOverlap <= 0.5) { body.vae_tile_overlap = patch.vaeTileOverlap; any = true; }
    var tasks = [];
    if (typeof patch.ontologyAdviceEnabled === 'boolean') {
      ontologyAdviceEnabled = patch.ontologyAdviceEnabled;
      tasks.push(
        json('/api/engine/settings', { method: 'PATCH', body: { server: { ontologyAdviceEnabled: patch.ontologyAdviceEnabled } } })
          .then(function (res) {
            if (res && typeof res.ontologyAdviceEnabled === 'boolean') ontologyAdviceEnabled = res.ontologyAdviceEnabled;
          })
          .catch(function () {})
      );
    }
    if (any) {
      tasks.push(json('/api/presets', { method: 'PUT', body: { sd_default: body } }).then(function (p) { sdPreset = p.sd_default; }).catch(function () {}));
    }
    return tasks.length ? Promise.all(tasks).then(function () {}) : Promise.resolve();
  }

  // ───────────── 테마 ─────────────
  var themeListeners = [];
  function currentTheme() {
    var saved = ls.getItem(THEME_KEY);
    if (saved === 'light' || saved === 'dark') return saved;
    return window.matchMedia && window.matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark';
  }
  function applyTheme(t) {
    document.documentElement.classList.toggle('dark', t === 'dark');
    themeListeners.forEach(function (fn) { try { fn(t); } catch (e) {} });
  }
  applyTheme(currentTheme());
  if (window.matchMedia) {
    var mq = window.matchMedia('(prefers-color-scheme: light)');
    var onChange = function () { if (!ls.getItem(THEME_KEY)) applyTheme(currentTheme()); };
    if (mq.addEventListener) mq.addEventListener('change', onChange); else if (mq.addListener) mq.addListener(onChange);
  }

  // ───────────── 토스트 ─────────────
  function toast(message, opts) {
    opts = opts || {};
    var el = document.createElement('div');
    var tone = opts.tone || 'info';
    var bg = tone === 'error'
      ? 'var(--kora-danger, #be123c)'
      : tone === 'warning'
        ? 'var(--kora-warn, #b45309)'
        : tone === 'success'
          ? 'var(--kora-ok, #047857)'
          : 'var(--kora-surface-modal, #0f172a)';
    var fg = tone === 'error'
      ? 'var(--kora-danger-ink, #ffffff)'
      : tone === 'warning' || tone === 'success'
        ? '#ffffff'
        : 'var(--kora-text, #f1f5f9)';
    el.setAttribute('role', 'status');
    el.textContent = message;
    el.style.cssText = 'position:fixed;left:50%;bottom:28px;transform:translateX(-50%);z-index:99999;max-width:86vw;padding:12px 16px;border-radius:14px;border:1px solid var(--kora-border-strong, rgba(255,255,255,.18));color:' + fg + ';font:600 13px/1.4 system-ui,sans-serif;background:' + bg + ';box-shadow:0 8px 24px rgba(0,0,0,.35)';
    document.body.appendChild(el);
    setTimeout(function () { el.remove(); }, opts.durationMs || 2600);
    return Promise.resolve();
  }

  // ───────────── 갤러리 ─────────────
  function mapOutput(it) {
    var url = absUrl(it.url);
    return {
      id: it.file, dataUrl: url, thumbnailDataUrl: url, mediaType: 'image', prompt: it.prompt || '', negativePrompt: it.negative_prompt || '',
      width: it.width || 0, height: it.height || 0, model: it.model || '', backend: 'server', seed: typeof it.seed === 'number' ? it.seed : undefined,
      createdAt: it.createdAt, fileName: it.file, mimeType: 'image/png'
    };
  }
  function listOutputs(opts) {
    opts = opts || {};
    return json('/api/outputs?limit=' + (opts.limit || 60) + '&offset=' + (opts.offset || 0)).then(function (d) { return (d.items || []).map(mapOutput); });
  }
  function openGallery(pickMode, opts) {
    return new Promise(function (resolve) {
      var old = document.getElementById('rona-pc-gallery');
      if (old) old.remove();
      var overlay = document.createElement('div');
      overlay.id = 'rona-pc-gallery';
      var dark = document.documentElement.classList.contains('dark');
      var bgFallback = dark ? '#0b0e17' : '#eff7fd';
      var fgFallback = dark ? '#f1f5f9' : '#0f172a';
      var borderFallback = dark ? 'rgba(255,255,255,.14)' : 'rgba(15,23,42,.14)';
      var borderStrongFallback = dark ? 'rgba(255,255,255,.22)' : 'rgba(15,23,42,.22)';
      var cardFallback = dark ? '#141926' : '#ffffff';
      var surface2Fallback = dark ? '#1c2334' : '#e6f2fa';
      var headerFallback = dark ? 'rgba(11,14,23,.86)' : 'rgba(239,247,253,.88)';
      var accentFallback = dark ? '#38bdf8' : '#0369a1';
      overlay.style.cssText = 'position:fixed;inset:0;z-index:99998;display:flex;flex-direction:column;background:var(--kora-bg, ' + bgFallback + ');color:var(--kora-text, ' + fgFallback + ');font:14px system-ui,sans-serif';
      var focusStyle = document.createElement('style');
      focusStyle.textContent = '#rona-pc-gallery :focus-visible{outline:2px solid var(--kora-accent, ' + accentFallback + ');outline-offset:2px;}';
      overlay.appendChild(focusStyle);
      var head = document.createElement('div');
      head.style.cssText = 'display:flex;align-items:center;justify-content:space-between;gap:12px;padding:12px 16px;background:var(--kora-header, ' + headerFallback + ');backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px);border-bottom:1px solid var(--kora-border, ' + borderFallback + ')';
      var title = document.createElement('strong');
      title.textContent = (opts && opts.title) || (pickMode ? '이미지 선택' : '출력 갤러리');
      var close = document.createElement('button');
      close.type = 'button';
      close.textContent = '닫기';
      close.style.cssText = 'min-height:44px;min-width:44px;height:44px;padding:0 16px;border-radius:12px;border:1px solid var(--kora-border-strong, ' + borderStrongFallback + ');background:var(--kora-surface-2, ' + surface2Fallback + ');color:var(--kora-text, ' + fgFallback + ');font-weight:600;cursor:pointer';
      head.appendChild(title); head.appendChild(close);
      var grid = document.createElement('div');
      grid.style.cssText = 'flex:1;overflow:auto;padding:16px;display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:12px;align-content:start';
      overlay.appendChild(head); overlay.appendChild(grid);
      document.body.appendChild(overlay);
      var done = false;
      function finish(v) { if (done) return; done = true; overlay.remove(); resolve(v); }
      close.onclick = function () { finish(null); };
      grid.textContent = '불러오는 중...';
      listOutputs({ limit: 120 }).then(function (items) {
        grid.textContent = '';
        if (items.length === 0) { grid.textContent = '저장된 이미지가 없습니다.'; return; }
        items.forEach(function (it) {
          var card = document.createElement('button');
          card.type = 'button';
          card.style.cssText = 'padding:0;border:1px solid var(--kora-border, ' + borderFallback + ');border-radius:12px;overflow:hidden;background:var(--kora-surface-1, ' + cardFallback + ');cursor:pointer;aspect-ratio:3/4';
          var img = document.createElement('img');
          img.src = it.thumbnailDataUrl; img.loading = 'lazy'; img.alt = it.prompt || '출력 이미지';
          img.style.cssText = 'width:100%;height:100%;object-fit:cover;display:block';
          card.appendChild(img);
          card.onclick = function () {
            if (pickMode) {
              var srcUrl = it.dataUrl || it.thumbnailDataUrl || '';
              if (srcUrl && srcUrl.indexOf('data:image/') === 0) {
                finish(it);
                return;
              }
              if (srcUrl) {
                request(srcUrl)
                  .then(function (r) { if (!r.ok) throw new Error('HTTP ' + r.status); return r.blob(); })
                  .then(blobToDataUrl)
                  .then(function (dataUrl) { finish(Object.assign({}, it, { dataUrl: dataUrl })); })
                  .catch(function () { finish(it); });
                return;
              }
              finish(it);
              return;
            }
            window.open(it.dataUrl, '_blank', 'noopener');
          };
          grid.appendChild(card);
        });
      }).catch(function (e) { grid.textContent = '목록을 불러오지 못했습니다: ' + (e && e.message ? e.message : e); });
    });
  }

  // ───────────── LLM ─────────────
  function buildChatBody(req, stream) {
    var msgs = [];
    if (req.system) msgs.push({ role: 'system', content: req.system });
    (req.messages || []).forEach(function (m) { msgs.push({ role: m.role, content: m.content }); });
    var body = { messages: msgs, stream: !!stream };
    if (req.jsonSchema) body.response_format = { type: 'json_object' };
    return body;
  }
  function llmChat(req) {
    var ctrl = null;
    var signal = req.signal;
    return request('/v1/chat/completions', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(buildChatBody(req, false)), signal: signal
    }).then(function (res) {
      return res.json().then(function (data) {
        if (!res.ok) throw new Error((data && data.error && data.error.message) || '채팅 요청에 실패했습니다.');
        var msg = (data.choices && data.choices[0] && data.choices[0].message) || {};
        return { text: msg.content || '', thinking: msg.reasoning_content || undefined, model: data.model || 'server', runtime: 'server' };
      });
    });
  }
  function llmStream(req) {
    var ctrl = new AbortController();
    if (req.signal) req.signal.addEventListener('abort', function () { ctrl.abort(); });
    var queue = []; var waiters = []; var finished = false; var accText = ''; var accThink = '';
    var resolveResult, rejectResult;
    var resultPromise = new Promise(function (res, rej) { resolveResult = res; rejectResult = rej; });
    function push(item) { if (waiters.length) waiters.shift()(item); else queue.push(item); }
    request('/v1/chat/completions', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(buildChatBody(req, true)), signal: ctrl.signal })
      .then(function (res) {
        if (!res.ok || !res.body) return res.text().then(function (t) { throw new Error(t || '스트림을 열지 못했습니다.'); });
        var reader = res.body.getReader(); var dec = new TextDecoder(); var buf = '';
        function pump() {
          return reader.read().then(function (r) {
            if (r.done) return;
            buf += dec.decode(r.value, { stream: true });
            var lines = buf.split('\n'); buf = lines.pop();
            lines.forEach(function (line) {
              if (line.indexOf('data:') !== 0) return;
              var payload = line.slice(5).trim();
              if (!payload || payload === '[DONE]') return;
              try {
                var j = JSON.parse(payload);
                if (j.error) throw new Error(j.error.message || '스트림 오류');
                var d = (j.choices && j.choices[0] && j.choices[0].delta) || {};
                var piece = d.content || ''; var think = d.reasoning_content || '';
                if (piece || think) {
                  accText += piece; accThink += think;
                  push({ value: { delta: piece, text: accText, thinking: accThink || undefined, isThinking: !!think && !piece }, done: false });
                }
              } catch (e) { if (e && e.message && e.message.indexOf('JSON') < 0) throw e; }
            });
            return pump();
          });
        }
        return pump();
      })
      .then(function () {
        finished = true; push({ done: true });
        resolveResult({ text: accText, thinking: accThink || undefined, model: 'server', runtime: 'server' });
      })
      .catch(function (err) { finished = true; push({ error: err, done: true }); rejectResult(err); });
    var handle = { requestId: 'srv-' + Date.now(), abort: function () { ctrl.abort(); }, result: resultPromise };
    handle[Symbol.asyncIterator] = function () {
      return {
        next: function () {
          if (queue.length) { var it = queue.shift(); if (it.error) return Promise.reject(it.error); if (it.done) return Promise.resolve({ value: undefined, done: true }); return Promise.resolve({ value: it.value, done: false }); }
          if (finished) return Promise.resolve({ value: undefined, done: true });
          return new Promise(function (resolve, reject) { waiters.push(function (it) { if (it.error) reject(it.error); else if (it.done) resolve({ value: undefined, done: true }); else resolve({ value: it.value, done: false }); }); });
        },
        return: function () { ctrl.abort(); return Promise.resolve({ value: undefined, done: true }); }
      };
    };
    return handle;
  }

  // ───────────── 이미지 생성 ─────────────
  function sleep(ms) { return new Promise(function (r) { setTimeout(r, ms); }); }
  function blobToDataUrl(blob) {
    return new Promise(function (resolve, reject) { var fr = new FileReader(); fr.onload = function () { resolve(fr.result); }; fr.onerror = reject; fr.readAsDataURL(blob); });
  }
  function joinPrompt(prefix, text) {
    var parts = [String(prefix || '').trim().replace(/,\s*$/, ''), String(text || '').trim()].filter(Boolean);
    return parts.join(', ');
  }

  function imagesGenerate(req) {
    req = req || {};
    var batchTotal = Math.max(1, Math.min(20, Math.floor(Number(req.batchCount) || 1)));
    var batchStartedAt = Date.now();
    var signal = req.signal;
    var onProgress = typeof req.onProgress === 'function' ? req.onProgress : null;
    if (signal && signal.aborted) return Promise.reject(new DOMException('Aborted', 'AbortError'));
    var sourceLoras = Array.isArray(req.loras) ? req.loras : (studio.activeLoras || []);
    var payloadLoras = sourceLoras
      .filter(function (l) {
        if (!l || typeof l !== 'object' || l.enabled === false) return false;
        var w = Number(l.weight !== undefined ? l.weight : (l.strength !== undefined ? l.strength : 1));
        return Number.isFinite(w) && w !== 0;
      })
      .map(function (l) {
        var rawPath = typeof l.path === 'string' ? l.path.trim() : (typeof l.filePath === 'string' ? l.filePath.trim() : '');
        var rawId = typeof l.id === 'string' ? l.id.trim() : '';
        var ref = rawPath || (rawId.indexOf('loras:') === 0 ? rawId : '');
        var w = Number(l.weight !== undefined ? l.weight : (l.strength !== undefined ? l.strength : 1));
        var out = { name: l.name || '', weight: w, enabled: true };
        if (ref) {
          out.id = ref;
          out.path = ref;
        }
        return out;
      });

    var resolvedPrompt = joinPrompt(req.promptPrefixText, req.prompt);
    var resolvedModel = req.serverModelId || studio.serverSelectedModelId || req.modelId || '';
    var reqId = 'pc-img-' + batchStartedAt;
    activeBatchCancelled = false;
    activeImageGenState = {
      jobId: reqId,
      packId: 'rona-mod-lana',
      requestId: reqId,
      active: true,
      cancelling: false,
      label: batchTotal > 1 ? '이미지 생성 (1/' + batchTotal + ')' : '이미지 생성',
      prompt: resolvedPrompt,
      backend: 'server',
      modelName: resolvedModel,
      startedAt: batchStartedAt,
      finishedAt: null,
      batchIndex: 1,
      batchTotal: batchTotal,
      batchCompleted: 0,
      progress: null,
      result: null,
      error: null
    };

    var aborted = false;
    var onSignalAbort = function () {
      aborted = true;
      activeBatchCancelled = true;
      if (activeImageGenState) activeImageGenState.cancelling = true;
      if (activeJobId) {
        json('/api/sd/jobs/' + activeJobId + '/cancel', { method: 'POST', body: {} }).catch(function () {});
      }
    };
    if (signal) signal.addEventListener('abort', onSignalAbort, { once: true });

    var completedCount = 0;
    var lastResult = null;
    var baseSeed = typeof req.seed === 'number' && isFinite(req.seed) ? Math.floor(req.seed) : -1;
    var explicitBatchSeeds = Array.isArray(req.batchSeeds) ? req.batchSeeds : null;
    var usedBatchSeeds = {};

    function pickUniqueRandomSeed(prevSeed) {
      for (var tries = 0; tries < 32; tries++) {
        var cand = Math.floor(Math.random() * 2147483647) + 1;
        if (cand > 0 && cand !== prevSeed && !usedBatchSeeds[cand]) return cand;
      }
      var fallback = ((prevSeed || 0) % 2147483646) + 1;
      while (usedBatchSeeds[fallback]) fallback = (fallback % 2147483646) + 1;
      return fallback;
    }

    var effVaeTileSize =
      typeof req.vaeTileSize === 'number' && isFinite(req.vaeTileSize) && req.vaeTileSize >= 64
        ? Math.round(req.vaeTileSize)
        : (typeof studio.vaeTileSize === 'number' && isFinite(studio.vaeTileSize) && studio.vaeTileSize >= 64
            ? Math.round(studio.vaeTileSize)
            : 0);
    var effHiresFixEnabled =
      typeof req.hiresFixEnabled === 'boolean' ? req.hiresFixEnabled : Boolean(studio.hiresFixEnabled);
    var effHiresFixScale =
      req.hiresFixScale === 2 ? 2 : (req.hiresFixScale === 1.5 ? 1.5 : (studio.hiresFixScale === 2 ? 2 : 1.5));
    var effHiresFixDenoise =
      typeof req.hiresFixDenoise === 'number' && isFinite(req.hiresFixDenoise)
        ? req.hiresFixDenoise
        : (typeof studio.hiresFixDenoise === 'number' && isFinite(studio.hiresFixDenoise) ? studio.hiresFixDenoise : 0.35);
    var effHiresFixSteps =
      typeof req.hiresFixSteps === 'number' && isFinite(req.hiresFixSteps) && req.hiresFixSteps > 0
        ? Math.round(req.hiresFixSteps)
        : (typeof studio.hiresFixSteps === 'number' && isFinite(studio.hiresFixSteps) && studio.hiresFixSteps > 0
            ? Math.round(studio.hiresFixSteps)
            : 0);
    var effHiresUpscaler =
      typeof req.hiresUpscalerModel === 'string'
        ? req.hiresUpscalerModel.trim()
        : (typeof studio.hiresUpscalerModel === 'string' ? studio.hiresUpscalerModel.trim() : '');
    var effHiresTileSize =
      typeof req.hiresTileSize === 'number' && isFinite(req.hiresTileSize) && req.hiresTileSize >= 32
        ? Math.round(req.hiresTileSize)
        : (typeof studio.hiresTileSize === 'number' && isFinite(studio.hiresTileSize) && studio.hiresTileSize >= 32
            ? Math.round(studio.hiresTileSize)
            : 128);
    var effStepCache =
      req.stepCache && typeof req.stepCache === 'object'
        ? req.stepCache
        : (studio.stepCache && typeof studio.stepCache === 'object' ? studio.stepCache : null);
    var effAutoUpscale =
      typeof req.autoUpscale === 'boolean' ? req.autoUpscale : Boolean(studio.autoUpscale);
    var effAutoUpscaleScale =
      req.autoUpscaleScale === 4 ? 4 : (req.autoUpscaleScale === 2 ? 2 : (studio.autoUpscaleScale === 4 ? 4 : 2));

    function runSingle(index) {
      if (aborted || activeBatchCancelled) {
        return Promise.resolve({ stopped: true });
      }
      var itemStartedAt = Date.now();
      var explicitSeed =
        explicitBatchSeeds &&
        typeof explicitBatchSeeds[index] === 'number' &&
        isFinite(explicitBatchSeeds[index]) &&
        explicitBatchSeeds[index] >= 1
          ? Math.floor(explicitBatchSeeds[index])
          : null;
      var itemSeed;
      if (explicitSeed !== null) {
        itemSeed = explicitSeed;
      } else if (baseSeed >= 0) {
        itemSeed = baseSeed + index;
      } else {
        itemSeed = pickUniqueRandomSeed(lastGeneratedRandomSeed);
      }
      if (itemSeed > 0) {
        usedBatchSeeds[itemSeed] = true;
        lastGeneratedRandomSeed = itemSeed;
      }
      if (activeImageGenState) {
        activeImageGenState.batchIndex = index + 1;
        activeImageGenState.label = batchTotal > 1 ? '이미지 생성 (' + (index + 1) + '/' + batchTotal + ')' : '이미지 생성';
      }
      var body = {
        prompt: resolvedPrompt,
        negative_prompt: req.negativePrompt || '',
        width: req.width, height: req.height, steps: req.steps, cfg_scale: req.cfgScale, seed: itemSeed,
        sampler: req.sampler && req.sampler !== 'default' ? req.sampler : undefined,
        scheduler: req.scheduler && req.scheduler !== 'default' ? req.scheduler : undefined,
        clip_skip: req.clipSkip > 0 ? req.clipSkip : undefined,
        flow_shift: typeof req.flowShift === 'number' && isFinite(req.flowShift) ? req.flowShift : undefined,
        guidance: typeof req.guidance === 'number' && isFinite(req.guidance) ? req.guidance : undefined,
        distilled_guidance: typeof req.distilledGuidance === 'number' && isFinite(req.distilledGuidance) ? req.distilledGuidance : undefined,
        model: resolvedModel || undefined,
        vae: req.serverVaeId || studio.serverSelectedVaeId || undefined,
        clip_l: req.serverClipLId || studio.serverSelectedClipLId || undefined,
        clip_g: req.serverClipGId || studio.serverSelectedClipGId || undefined,
        t5xxl: req.serverT5xxlId || studio.serverSelectedT5xxlId || undefined,
        llm_encoder: req.serverLlmEncoderId || studio.serverSelectedLlmEncoderId || undefined,
        loras: payloadLoras,
        init_image: req.initImageDataUrl || undefined,
        denoising_strength: req.initImageDataUrl ? req.denoisingStrength : undefined
      };
      if (effVaeTileSize >= 64) {
        body.vaeTiling = { tileSizeX: effVaeTileSize, tileSizeY: effVaeTileSize };
      }
      if (effHiresFixEnabled) {
        body.hiresFix = {
          enabled: true,
          scale: effHiresFixScale,
          denoisingStrength: effHiresFixDenoise,
          steps: effHiresFixSteps > 0 ? effHiresFixSteps : undefined,
          upscalerModel: effHiresUpscaler && effHiresUpscaler.toLowerCase() !== 'default' ? effHiresUpscaler : undefined,
          tileSize: effHiresTileSize
        };
      }
      if (effStepCache && effStepCache.mode && effStepCache.mode !== 'default') {
        body.stepCache = Object.assign({}, effStepCache);
      }
      return json('/api/sd/generate', { method: 'POST', body: body }).then(function (started) {
        var id = started.id;
        activeJobId = id;
        var lastPreviewStep = -1;
        if (activeImageGenState) activeImageGenState.jobId = id;
        function poll() {
          var qs = lastPreviewStep >= 0 ? ('?lastPreviewStep=' + lastPreviewStep) : '';
          return json('/api/sd/jobs/' + id + qs).then(function (job) {
            if (job.previewDataUrl && typeof job.previewStep === 'number' && job.previewStep >= 0) {
              lastPreviewStep = job.previewStep;
            }
            var progPayload = {
              phase: job.phase || job.stageLabel, step: job.step, totalSteps: job.totalSteps, percent: job.percent,
              previewDataUrl: job.previewDataUrl || undefined,
              elapsedMs: job.elapsedMs || (Date.now() - itemStartedAt), alive: job.status === 'running', stage: job.stage,
              stageElapsedMs: typeof job.stageElapsedMs === 'number' ? job.stageElapsedMs : undefined,
              stageTeMs: typeof job.stageTeMs === 'number' ? job.stageTeMs : undefined,
              stageDitMs: typeof job.stageDitMs === 'number' ? job.stageDitMs : undefined,
              stageVaeMs: typeof job.stageVaeMs === 'number' ? job.stageVaeMs : undefined,
              batchIndex: index + 1, batchTotal: batchTotal
            };
            if (activeImageGenState) activeImageGenState.progress = progPayload;
            if (onProgress) {
              try { onProgress(progPayload); } catch (e) {}
            }
            if (job.status === 'done') {
              if (Array.isArray(job.warnings) && job.warnings.length > 0) {
                try { console.warn('[RONA PC Server] SD warnings:', job.warnings); } catch (e) {}
                toast(job.warnings[0], { tone: 'warning', durationMs: 4500 });
              }
              return job;
            }
            if (job.status === 'cancelled') throw new DOMException('Aborted', 'AbortError');
            if (job.status === 'error') throw new Error(job.error || '이미지 생성에 실패했습니다.');
            if (aborted || activeBatchCancelled) throw new DOMException('Aborted', 'AbortError');
            return sleep(400).then(poll);
          });
        }
        return poll().then(function (job) {
          return request('/api/sd/jobs/' + id + '/image').then(function (res) {
            if (!res.ok) throw new Error('생성된 이미지를 가져오지 못했습니다.');
            return res.blob();
          }).then(blobToDataUrl).then(function (rawDataUrl) {
            var postProcessPromise = Promise.resolve({
              dataUrl: rawDataUrl,
              width: job.width,
              height: job.height,
              upscaleNote: ''
            });
            if (effAutoUpscale && !effHiresFixEnabled && !aborted && !activeBatchCancelled) {
              if (onProgress) {
                try {
                  onProgress({
                    phase: '자동 업스케일 (×' + effAutoUpscaleScale + ') 처리 중...',
                    percent: 94,
                    elapsedMs: Date.now() - itemStartedAt,
                    alive: true,
                    stage: 'upscale',
                    batchIndex: index + 1,
                    batchTotal: batchTotal
                  });
                } catch (e) {}
              }
              var upPayload = {
                image: rawDataUrl,
                upscaler_model: effHiresUpscaler && effHiresUpscaler.toLowerCase() !== 'default' ? effHiresUpscaler : undefined,
                upscale_factor: effAutoUpscaleScale,
                tile_size: effHiresTileSize
              };
              postProcessPromise = json('/api/sd/upscale', { method: 'POST', body: upPayload }).then(function (upRes) {
                var upUrl = upRes && (upRes.dataUrl || (upRes.b64_json ? ('data:image/png;base64,' + upRes.b64_json) : ''));
                if (upUrl) {
                  return {
                    dataUrl: upUrl,
                    width: upRes.width || (job.width ? job.width * effAutoUpscaleScale : undefined),
                    height: upRes.height || (job.height ? job.height * effAutoUpscaleScale : undefined),
                    upscaleNote: '업스케일 ×' + effAutoUpscaleScale
                  };
                }
                return { dataUrl: rawDataUrl, width: job.width, height: job.height, upscaleNote: '' };
              }).catch(function (upErr) {
                if (aborted || activeBatchCancelled || (upErr && upErr.name === 'AbortError')) throw upErr;
                return { dataUrl: rawDataUrl, width: job.width, height: job.height, upscaleNote: '' };
              });
            }
            return postProcessPromise.then(function (out) {
              activeJobId = null;
              lastGeneration = { id: id };
              completedCount += 1;
              if (typeof job.seed === 'number' && isFinite(job.seed) && job.seed > 0) {
                usedBatchSeeds[Math.floor(job.seed)] = true;
                lastGeneratedRandomSeed = Math.floor(job.seed);
              }
              var elapsedMs = Math.max(job.elapsedMs || 0, Date.now() - itemStartedAt);
              var timingSummary = '총 ' + (elapsedMs / 1000).toFixed(1) + '초' + (out.upscaleNote ? (' · ' + out.upscaleNote) : '');
              var itemResult = {
                dataUrl: out.dataUrl,
                seed: job.seed,
                model: job.model,
                backend: 'server',
                width: out.width,
                height: out.height,
                galleryItemId: job.outputFile || undefined,
                elapsedMs: elapsedMs,
                timingSummary: timingSummary
              };
              lastResult = itemResult;
              if (activeImageGenState) {
                activeImageGenState.batchCompleted = completedCount;
                activeImageGenState.result = itemResult;
              }
              if (onProgress) {
                try {
                  onProgress({
                    phase: batchTotal > 1 ? '생성 완료 (' + completedCount + '/' + batchTotal + ')' : '생성 완료',
                    percent: 100,
                    elapsedMs: elapsedMs,
                    alive: index + 1 < batchTotal,
                    batchIndex: index + 1,
                    batchTotal: batchTotal,
                    timingSummary: timingSummary,
                    completedImage: Object.assign({}, itemResult, { batchIndex: index + 1, batchTotal: batchTotal })
                  });
                } catch (e) {}
              }
              return { stopped: false };
            });
          });
        });
      });
    }

    var chain = Promise.resolve({ stopped: false });
    for (var bi = 0; bi < batchTotal; bi++) {
      (function (idx) {
        chain = chain.then(function (state) {
          if (state && state.stopped) return state;
          return runSingle(idx);
        });
      })(bi);
    }

    return chain.then(function (state) {
      if (signal) signal.removeEventListener('abort', onSignalAbort);
      activeJobId = null;
      var wasCancelled = Boolean((state && state.stopped) || aborted || activeBatchCancelled);
      if (activeImageGenState) {
        activeImageGenState.active = false;
        activeImageGenState.cancelling = false;
        activeImageGenState.finishedAt = Date.now();
        activeImageGenState.batchCompleted = completedCount;
      }
      if (!lastResult) {
        throw new DOMException('Aborted', 'AbortError');
      }
      return Object.assign({}, lastResult, {
        batchCompleted: completedCount,
        batchTotal: batchTotal,
        cancelled: wasCancelled
      });
    }).catch(function (err) {
      if (signal) signal.removeEventListener('abort', onSignalAbort);
      activeJobId = null;
      if (activeImageGenState) {
        activeImageGenState.active = false;
        activeImageGenState.cancelling = false;
        activeImageGenState.finishedAt = Date.now();
        activeImageGenState.batchCompleted = completedCount;
        activeImageGenState.error = err && err.name === 'AbortError' ? null : (err && err.message ? err.message : String(err));
      }
      if (err && err.name === 'AbortError' && lastResult && completedCount > 0) {
        return Object.assign({}, lastResult, {
          batchCompleted: completedCount,
          batchTotal: batchTotal,
          cancelled: true
        });
      }
      throw err;
    });
  }

  function imagesCancel() {
    activeBatchCancelled = true;
    if (activeImageGenState && activeImageGenState.active) activeImageGenState.cancelling = true;
    if (!activeJobId) return Promise.resolve();
    return json('/api/sd/jobs/' + activeJobId + '/cancel', { method: 'POST', body: {} }).then(function () {}).catch(function () {});
  }

  function imagesGetGenerationState() {
    return Promise.resolve(activeImageGenState ? Object.assign({}, activeImageGenState) : null);
  }

  function unsupported(name) {
    return function () { return Promise.reject(new Error('PC 서버에서는 지원하지 않는 기능입니다: ' + name + ' (모델 폴더는 서버 설정 화면에서 관리합니다)')); };
  }

  function testBackend() {
    return refreshStatus().then(function (st) {
      if (!st) return { ok: false, message: '서버에 연결하지 못했습니다.' };
      var g = st.gpu || {};
      var parts = [g.deviceName || 'GPU', (g.backend || '').toUpperCase()];
      if (g.vramTotalMb) parts.push('VRAM ' + g.vramFreeMb + '/' + g.vramTotalMb + 'MB');
      var cs = st.cuda && st.cuda.source !== 'none' ? ('CUDA ' + (st.cuda.source === 'system' ? '시스템' : '번들')) : '';
      if (cs) parts.push(cs);
      var imgCount = ((st.models.counts.checkpoints || 0) + (st.models.counts.diffusion_models || 0));
      parts.push('이미지 모델 ' + imgCount + '개 · LLM ' + (st.models.counts.llm || 0) + '개');
      return { ok: true, message: parts.filter(Boolean).join(' · '), models: byCategory(['checkpoints', 'diffusion_models']).map(function (m) { return m.displayName; }) };
    });
  }

  function engineStatusSnapshot() {
    return refreshStatus().then(function (st) {
      var eng = (st && st.engine) || { llm: {}, sd: {} };
      return {
        platform: 'web', activeLlmRuntime: 'server', activeImageBackend: 'server',
        llmRunning: !!eng.llm.running, sdRunning: !!eng.sd.running,
        sdActiveBackend: st && st.gpu ? (st.gpu.deviceName + ' · ' + st.gpu.backend.toUpperCase()) : '',
        sdLoadedModel: eng.sd.modelName || '', sdStage: st ? st.stateLabel : '',
        hasLlamaBinary: !!(st && st.runtime && st.runtime.llamaReady), hasSdBinary: !!(st && st.runtime && st.runtime.sdReady),
        hasLiteRt: false, totalRamGB: st && st.cpu ? Math.round(st.cpu.totalRamMb / 102.4) / 10 : undefined
      };
    });
  }

  // ───────────── window.rona ─────────────
  var bus = {};
  var rona = {
    version: SDK_VERSION, bridgeVersion: BRIDGE_VERSION, extensionId: 'rona-mod-lana',
    info: {
      get: function () {
        return Promise.resolve({
          appName: 'RONA', sdkVersion: SDK_VERSION, bridgeVersion: BRIDGE_VERSION, platform: 'web', isDesktop: true, theme: currentTheme(),
          themeMode: ls.getItem(THEME_KEY) || 'system', language: 'ko', extensionId: 'rona-mod-lana',
          capabilities: ['llm', 'images', 'gallery', 'models', 'storage.shared', 'ui']
        });
      }
    },
    llm: {
      chat: llmChat, stream: llmStream,
      vision: unsupported('llm.vision'),
      abort: function () { return Promise.resolve(); }
    },
    images: {
      generate: imagesGenerate, cancel: imagesCancel, getGenerationState: imagesGetGenerationState,
      listBackends: function () {
        return loadCatalogOnce().then(function () {
          return [{ id: 'server', name: 'Server', active: true, kind: 'remote', models: byCategory(['checkpoints', 'diffusion_models']).map(function (m) { return { id: m.id, name: m.displayName, kind: m.category }; }) }];
        });
      },
      getStudioState: function () {
        return Promise.all([loadCatalogOnce(), loadSdPreset(), refreshStatus()]).then(buildSnapshot);
      },
      updateStudioState: function (patch) {
        patch = patch || {};
        applyWork(patch);
        return applySdPresetPatch(patch).then(function () { return Promise.all([loadCatalogOnce(), refreshStatus()]); }).then(buildSnapshot);
      },
      searchTags: function () { return Promise.resolve([]); },
      testBackend: testBackend
    },
    videos: {
      getCapabilities: function () {
        return Promise.all([
          refreshStatus(),
          json('/api/video/models').catch(function () { return null; })
        ]).then(function (pair) {
          var st = pair[0];
          var vm = pair[1];
          var reachable = Boolean(st && st.ok);
          var serverReady = Boolean(reachable && vm && vm.ready);
          return {
            backends: [
              {
                mode: 'local',
                label: '로컬 엔진',
                ready: false,
                status: 'not_connected',
                message: 'PC 브라우저 환경에서는 기기 내 로컬 영상 엔진을 실행할 수 없습니다.',
                detectedModels: []
              },
              {
                mode: 'server',
                label: 'PC 서버',
                ready: serverReady,
                status: !reachable ? 'not_connected' : (serverReady ? 'ready' : 'model_missing'),
                message: !reachable
                  ? 'PC 서버에 연결되어 있지 않습니다.'
                  : (vm && vm.message) || (serverReady ? 'PC 서버에서 영상을 생성할 수 있습니다.' : '설치된 영상 모델이 없습니다.'),
                detectedModels: (vm && Array.isArray(vm.detectedModels)) ? vm.detectedModels : [],
                missingComponents: (vm && Array.isArray(vm.missingComponents)) ? vm.missingComponents : [],
                availableModels: (vm && Array.isArray(vm.models)) ? vm.models : []
              },
              {
                mode: 'external_api',
                label: '외부 API',
                ready: false,
                status: 'not_connected',
                message: '외부 영상 API 연동이 아직 설정되지 않았습니다.',
                detectedModels: []
              }
            ]
          };
        });
      },
      generate: function (req) {
        req = req || {};
        var mode = req.mode || 'server';
        if (mode !== 'server') {
          var msg = mode === 'local'
            ? 'PC 브라우저에서는 기기 내 로컬 영상 엔진을 실행할 수 없습니다. PC 서버 탭을 선택해 주세요.'
            : '외부 영상 API가 아직 연결되지 않아 실행할 수 없습니다.';
          return Promise.resolve({ ok: false, ready: false, status: 'not_connected', mode: mode, message: msg });
        }
        var startedAt = Date.now();
        var signal = req.signal;
        var onProgress = typeof req.onProgress === 'function' ? req.onProgress : null;
        if (signal && signal.aborted) {
          return Promise.resolve({ ok: false, ready: true, status: 'cancelled', mode: 'server', message: '영상 생성을 중단했습니다.' });
        }
        var body = {
          inputMode: req.inputMode === 'i2v' ? 'i2v' : 't2v',
          prompt: req.prompt || '',
          negativePrompt: req.negativePrompt || '',
          modelPreset: req.modelPreset || undefined,
          width: req.width,
          height: req.height,
          durationSec: req.durationSec,
          fps: req.fps,
          steps: req.steps,
          cfgScale: req.cfgScale,
          seed: req.seed,
          initImageDataUrl: req.inputMode === 'i2v' ? (req.initImageDataUrl || undefined) : undefined
        };
        return json('/api/video/generate', { method: 'POST', body: body }).then(function (started) {
          var id = started.id;
          activeVideoJobId = id;
          var aborted = false;
          if (signal) {
            signal.addEventListener('abort', function () {
              aborted = true;
              json('/api/video/jobs/' + id + '/cancel', { method: 'POST', body: {} }).catch(function () {});
            }, { once: true });
          }
          function poll() {
            return json('/api/video/jobs/' + id).then(function (job) {
              if (onProgress) {
                try {
                  onProgress({
                    phase: job.phase || job.stageLabel || '영상 생성 중…',
                    step: job.step,
                    totalSteps: job.totalSteps,
                    percent: job.percent,
                    stage: job.stage,
                    elapsedMs: Date.now() - startedAt
                  });
                } catch (e) {}
              }
              if (job.status === 'done') {
                activeVideoJobId = null;
                var fileUrl = absUrl(job.outputUrl || ('/api/video/jobs/' + id + '/file'));
                var elapsedMs = job.elapsedMs || (Date.now() - startedAt);
                return {
                  ok: true,
                  ready: true,
                  status: 'done',
                  mode: 'server',
                  message: 'PC 서버 영상 생성이 완료되었습니다 (' + job.width + '×' + job.height + ', ' + (elapsedMs / 1000).toFixed(1) + '초).',
                  videoUrl: fileUrl,
                  mimeType: job.mimeType || 'video/webm',
                  width: job.width,
                  height: job.height,
                  fps: job.fps,
                  frameCount: job.frameCount,
                  durationSec: job.durationSec,
                  fileName: job.outputFile || undefined,
                  seed: job.seed,
                  model: job.model,
                  elapsedMs: elapsedMs
                };
              }
              if (job.status === 'cancelled' || aborted) {
                activeVideoJobId = null;
                return { ok: false, ready: true, status: 'cancelled', mode: 'server', message: 'PC 서버 영상 생성을 중단했습니다.' };
              }
              if (job.status === 'error') {
                activeVideoJobId = null;
                return { ok: false, ready: true, status: 'error', mode: 'server', message: job.error || 'PC 서버 영상 생성에 실패했습니다.' };
              }
              return sleep(500).then(poll);
            });
          }
          return poll();
        }).catch(function (err) {
          activeVideoJobId = null;
          return {
            ok: false,
            ready: false,
            status: 'error',
            mode: 'server',
            message: (err && err.message) ? err.message : 'PC 서버 영상 생성 중 오류가 발생했습니다.'
          };
        });
      },
      cancel: function () {
        if (!activeVideoJobId) return Promise.resolve();
        var id = activeVideoJobId;
        return json('/api/video/jobs/' + id + '/cancel', { method: 'POST', body: {} }).then(function () {}).catch(function () {});
      }
    },
    gallery: {
      list: listOutputs,
      save: function (input) {
        var isVid = input && (input.mediaType === 'video' || (typeof input.mimeType === 'string' && input.mimeType.indexOf('video/') === 0));
        var ext = isVid ? ((input.mimeType && input.mimeType.indexOf('webm') >= 0) ? 'webm' : 'mp4') : 'png';
        var a = document.createElement('a'); a.href = input.dataUrl; a.download = (input && input.fileName) || ('rona-' + Date.now() + '.' + ext);
        document.body.appendChild(a); a.click(); a.remove();
        return Promise.resolve({ id: a.download, width: 0, height: 0 });
      },
      pick: function (opts) { return openGallery(true, opts); },
      open: function () { return openGallery(false).then(function () {}); }
    },
    memories: { list: function () { return Promise.resolve([]); }, search: function () { return Promise.resolve([]); }, add: unsupported('memories.add'), remove: unsupported('memories.remove') },
    characters: { list: function () { return Promise.resolve([]); }, get: function () { return Promise.resolve(null); }, getActiveChat: function () { return Promise.resolve({ characterId: null, characterName: null, sessionId: null, messages: [] }); } },
    models: {
      list: function () {
        return loadCatalogOnce().then(function () {
          return catalog.models.filter(function (m) { return ['llm', 'checkpoints', 'diffusion_models'].indexOf(m.category) >= 0; }).map(function (m) {
            return { id: m.id, name: m.displayName, category: m.category === 'llm' ? 'llm' : 'sd', runtime: 'server', active: m.id === studio.serverSelectedModelId, downloaded: true, tags: [m.category] };
          });
        });
      },
      getStatus: engineStatusSnapshot,
      listSdVault: function () { return rona.images.getStudioState().then(function (s) { return { models: s.models, selectedModelId: s.selectedModelId, vaultFiles: s.vaultFiles, loraMetadata: s.loraMetadata }; }); },
      pickSdFile: unsupported('models.pickSdFile'),
      selectSdModel: function (modelId, work) { applyWork(work); studio.serverSelectedModelId = modelId; studio.selectedModelId = modelId; persistStudio(); return rona.images.getStudioState(); },
      saveSdModel: unsupported('models.saveSdModel'),
      deleteSdModel: unsupported('models.deleteSdModel'),
      saveLoraMeta: function (key, meta) { var all = loadJson(LORA_META_KEY, {}); all[key] = Object.assign({}, all[key] || {}, meta || {}); saveJson(LORA_META_KEY, all); return Promise.resolve(); },
      convertSdModel: unsupported('models.convertSdModel'),
      stopSdEngine: function () { return json('/api/engine/unload', { method: 'POST', body: {} }).then(function () {}); },
      openModelHub: function () { window.open('/settings', '_blank', 'noopener'); return Promise.resolve(); },
      listServerModels: function (opts) {
        return (opts && opts.rescan ? json('/api/models/rescan', { method: 'POST', body: {} }) : json('/api/models')).then(function (d) { catalog = d; return d; });
      },
      getServerStatus: function () { return refreshStatus().then(toStatusSnapshot); },
      unloadServerEngine: function () { return json('/api/engine/unload', { method: 'POST', body: {} }).then(function () { return { ok: true }; }); }
    },
    fs: { requestStoragePermission: function () { return Promise.resolve({ granted: true }); }, hasStoragePermission: function () { return Promise.resolve(true); } },
    audio: { speak: function () { return Promise.resolve(); }, stopSpeaking: function () { return Promise.resolve(); }, listVoices: function () { return Promise.resolve([]); }, listen: unsupported('audio.listen') },
    storage: {
      get: function (key) { var v = ls.getItem(STORAGE_PREFIX + key); try { return Promise.resolve(v === null ? null : JSON.parse(v)); } catch (e) { return Promise.resolve(null); } },
      set: function (key, value) { try { ls.setItem(STORAGE_PREFIX + key, JSON.stringify(value)); } catch (e) {} return Promise.resolve(); },
      remove: function (key) { ls.removeItem(STORAGE_PREFIX + key); return Promise.resolve(); },
      keys: function () { var out = []; for (var i = 0; i < ls.length; i++) { var k = ls.key(i); if (k && k.indexOf(STORAGE_PREFIX) === 0) out.push(k.slice(STORAGE_PREFIX.length)); } return Promise.resolve(out); },
      getBlob: function (key) { var v = ls.getItem(STORAGE_PREFIX + 'blob_' + key); try { return Promise.resolve(v ? JSON.parse(v) : null); } catch (e) { return Promise.resolve(null); } },
      setBlob: function (key, dataBase64, mimeType) { try { ls.setItem(STORAGE_PREFIX + 'blob_' + key, JSON.stringify({ dataBase64: dataBase64, mimeType: mimeType || 'application/octet-stream' })); } catch (e) {} return Promise.resolve(); }
    },
    ui: {
      toast: toast,
      onThemeChange: function (handler) { if (typeof handler !== 'function') return function () {}; themeListeners.push(handler); return function () { themeListeners = themeListeners.filter(function (h) { return h !== handler; }); }; },
      navigate: function () { return Promise.resolve(); },
      openMiniApp: function () { return Promise.resolve(false); },
      useBuiltinFallback: function () { return Promise.resolve(); }
    },
    navigation: {
      registerBackHandler: function (handler) {
        if (typeof handler !== 'function') return function () {};
        var entry = { fn: handler };
        backHandlers.push(entry);
        return function () {
          var idx = backHandlers.indexOf(entry);
          if (idx !== -1) backHandlers.splice(idx, 1);
        };
      }
    },
    bus: {
      emit: function (topic, payload) { (bus[topic] || []).forEach(function (fn) { try { fn({ topic: topic, senderId: 'rona-mod-lana', payload: payload }); } catch (e) {} }); return Promise.resolve(); },
      on: function (topic, handler) { (bus[topic] = bus[topic] || []).push(handler); return function () { bus[topic] = (bus[topic] || []).filter(function (h) { return h !== handler; }); }; }
    },
    ipc: { handle: function () { return function () {}; }, call: unsupported('ipc.call') },
    registry: { registerProvider: function () { return Promise.resolve(function () {}); }, listProviders: function () { return Promise.resolve([]); }, invokeProvider: unsupported('registry.invokeProvider') }
  };

  window.__RONA_HOST__ = {
    kind: 'pc-http', version: SDK_VERSION, baseUrl: location.origin,
    request: request, json: json, getToken: getToken, setToken: setToken,
    setTheme: function (t) { if (t === 'light' || t === 'dark') ls.setItem(THEME_KEY, t); else ls.removeItem(THEME_KEY); applyTheme(currentTheme()); },
    openSettings: function () { window.open('/settings', '_blank', 'noopener'); },
    refreshModels: refreshCatalog
  };
  window.rona = rona;
  window.RonaSDK = { version: SDK_VERSION, bridgeVersion: BRIDGE_VERSION };
})();
