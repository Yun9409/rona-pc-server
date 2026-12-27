import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  VramManager,
  defaultConfig,
  defaultLlmPreset,
  defaultSdPreset,
  migrateLegacySdAttentionDefault,
  sanitizeConfig,
  sanitizeSdPreset,
} from '../dist/lib.mjs';

describe('Legacy config.json SageAttention migration & native Hires.fix progress', () => {
  it('migrates legacy config.json (attn_type: "", flash_attn: false) to sage on non-CPU GPU once', () => {
    const cfg = defaultConfig();
    assert.equal(cfg.sd_attn_default_migrated, false);

    const legacyRawSd = { attn_type: '', flash_attn: false, flash_attn_mode: '' };
    const legacyPresets = {
      llm_default: defaultLlmPreset(),
      sd_default: { ...defaultSdPreset(), attn_type: '', flash_attn: false, flash_attn_mode: '' },
      llm: {},
      sd: {},
    };

    const res = migrateLegacySdAttentionDefault(cfg, legacyPresets, legacyRawSd, 'cuda');
    assert.equal(res.migrated, true);
    assert.equal(res.flagUpdated, true);
    assert.equal(res.config.sd_attn_default_migrated, true);
    assert.equal(res.presets.sd_default.attn_type, 'sage');
    assert.equal(res.presets.sd_default.flash_attn, true);
    assert.equal(res.presets.sd_default.flash_attn_mode, '');
  });

  it('does NOT overwrite explicit user attn_type="off" once migrated', () => {
    const migratedCfg = { ...defaultConfig(), sd_attn_default_migrated: true };
    const userPresets = {
      llm_default: defaultLlmPreset(),
      sd_default: { ...defaultSdPreset(), attn_type: 'off', flash_attn: false },
      llm: {},
      sd: {},
    };
    const res = migrateLegacySdAttentionDefault(
      migratedCfg,
      userPresets,
      { attn_type: 'off', flash_attn: false },
      'cuda'
    );
    assert.equal(res.migrated, false);
    assert.equal(res.flagUpdated, false);
    assert.equal(res.presets.sd_default.attn_type, 'off');
    assert.equal(res.presets.sd_default.flash_attn, false);
  });

  it('preserves explicit non-empty attn_type on first check while setting migration flag', () => {
    const cfg = defaultConfig();
    const userPresets = {
      llm_default: defaultLlmPreset(),
      sd_default: { ...defaultSdPreset(), attn_type: 'int8', flash_attn: true },
      llm: {},
      sd: {},
    };
    const res = migrateLegacySdAttentionDefault(
      cfg,
      userPresets,
      { attn_type: 'int8', flash_attn: true },
      'cuda'
    );
    assert.equal(res.migrated, false);
    assert.equal(res.flagUpdated, true);
    assert.equal(res.config.sd_attn_default_migrated, true);
    assert.equal(res.presets.sd_default.attn_type, 'int8');
  });

  it('does NOT migrate on CPU-only backend', () => {
    const cfg = defaultConfig();
    const legacyPresets = {
      llm_default: defaultLlmPreset(),
      sd_default: { ...defaultSdPreset(), attn_type: '', flash_attn: false },
      llm: {},
      sd: {},
    };
    const res = migrateLegacySdAttentionDefault(
      cfg,
      legacyPresets,
      { attn_type: '', flash_attn: false },
      'cpu'
    );
    assert.equal(res.migrated, false);
    assert.equal(res.flagUpdated, false);
    assert.equal(res.config.sd_attn_default_migrated, false);
    assert.equal(res.presets.sd_default.attn_type, '');
  });

  it('treats empty string attn_type="" in sanitizeSdPreset as fallback to default sage unless flash_attn is false', () => {
    const fallbackSage = sanitizeSdPreset({ attn_type: '' });
    assert.equal(fallbackSage.attn_type, 'sage');

    const explicitOff = sanitizeSdPreset({ attn_type: '', flash_attn: false });
    assert.equal(explicitOff.attn_type, 'off');

    const explicitFlashMode = sanitizeSdPreset({
      attn_type: '',
      flash_attn: true,
      flash_attn_mode: 'off,diffusion=on',
    });
    assert.equal(explicitFlashMode.attn_type, '');

    const savedCfg = sanitizeConfig({ sd_attn_default_migrated: true }, defaultConfig());
    assert.equal(savedCfg.sd_attn_default_migrated, true);
  });

  it('detects native single-pass Hires.fix pass-2 step reset and advances percent past 45% to 90%', () => {
    const mgr = new VramManager({
      getConfig: () => defaultConfig(),
      getCatalog: () => ({ scannedAt: Date.now(), models: [], warnings: [] }),
      getPresets: () => ({
        llm_default: defaultLlmPreset(),
        sd_default: defaultSdPreset(),
        llm: {},
        sd: {},
      }),
      getRuntime: () => ({
        backend: 'cuda',
        cuda: { source: 'none', version: '', path: '' },
        llamaServerPath: '',
        bmoeServerPath: '',
        bmoeCudaPackReady: false,
        bmoeVersion: '',
        sdServerPath: '',
        sdCliPath: '',
      }),
    });

    const rec = {
      job: {
        id: 'test-hires',
        status: 'running',
        stage: 'sampling',
        stageLabel: '샘플링 중',
        percent: 0,
        step: 0,
        totalSteps: 20,
        phase: '샘플링 중',
        createdAt: Date.now(),
        startedAt: Date.now(),
        finishedAt: null,
        elapsedMs: 0,
        stageTeMs: 0,
        stageDitMs: 0,
        stageHiresMs: 0,
        stageVaeMs: 0,
        error: null,
        seed: 1,
        width: 832,
        height: 1216,
        model: 'test',
        outputFile: null,
        warnings: [],
      },
      hiresEnabled: true,
      pass1TotalSteps: 20,
      pass1PeakStep: 0,
      inHiresPass: false,
      hiresPassPeakStep: 0,
      stageStartedAt: null,
      teStartedAt: null,
      ditStartedAt: null,
      hiresStartedAt: null,
      vaeStartedAt: null,
      stageTeMs: 0,
      stageDitMs: 0,
      stageHiresMs: 0,
      stageVaeMs: 0,
      previewDataUrl: null,
      previewStep: -1,
    };

    // Pass 1 reaches 20/20 -> 45%
    mgr.parseSdProgress(rec, '20/20 - 1.2s/it');
    assert.equal(rec.inHiresPass, false);
    assert.equal(rec.job.percent, 45);
    assert.equal(rec.job.phase, '샘플링 중 (20/20)');

    // Pass 2 step resets (e.g. 1/12 or 6/12) -> switches to hires_fix stage past 45%
    mgr.parseSdProgress(rec, '1/12 - 1.5s/it');
    assert.equal(rec.inHiresPass, true);
    assert.equal(rec.job.stage, 'hires_fix');
    assert.equal(rec.job.stageLabel, 'Hires.fix');
    assert.equal(rec.job.phase, 'Hires.fix (1/12)');
    assert.ok(rec.job.percent > 45 && rec.job.percent < 90);

    mgr.parseSdProgress(rec, '12/12 - 1.4s/it');
    assert.equal(rec.job.stage, 'hires_fix');
    assert.equal(rec.job.phase, 'Hires.fix (12/12)');
    assert.equal(rec.job.percent, 90);

    mgr.parseSdProgress(rec, 'decoding latent via vae');
    assert.equal(rec.job.percent, 92);
  });
});
