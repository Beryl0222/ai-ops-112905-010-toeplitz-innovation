/**
 * High-level operator entry points.
 *
 * `createOperator(scene)` normalises a whole exchange batch once and exposes
 * the order-selection and per-frame entry points.  The same operator object can
 * be handed to several acquisition processes; every call is read-only with
 * respect to the normalised calibration data, and successive requests reuse
 * the same cached lag blocks and Levinson runs.
 */

import { normalizeCalibration } from './calibration.mjs';
import { CalibrationSeries, selectOrder } from './toeplitz.mjs';
import { buildTimeline, frameInnovation, replayWindow } from './frames.mjs';

export class ToeplitzOperator {
  constructor(scene, { calibrations } = {}) {
    if (scene === null || typeof scene !== 'object') {
      throw new TypeError('交换资料应为对象');
    }
    this.scene = scene;
    const calibrationList = Array.isArray(scene.calibration)
      ? scene.calibration
      : Object.values(scene.calibration ?? {});
    this.calibrations = new Map();
    this.series = new Map();
    for (const [index, raw] of calibrationList.entries()) {
      const source =
        calibrations && typeof calibrations === 'object' && raw.version !== undefined
          ? calibrations[raw.version]
          : calibrations;
      const record = source && raw.r === undefined ? { ...raw, ...source } : raw;
      const normalized = normalizeCalibration(record, index);
      this.calibrations.set(normalized.version, normalized);
      this.series.set(normalized.version, new CalibrationSeries(normalized));
    }
    this.stream = Array.isArray(scene.stream) ? scene.stream : [];
    this.frames = buildTimeline(this.stream);
    this.replays = Array.isArray(scene.replays) ? scene.replays : [];
    this.limits = scene.limits ?? {};
    this.fitRequests = Array.isArray(scene.fitRequests) ? scene.fitRequests : [];
    this.fits = new Map();
    this.requestCache = new Map();
    this.readCount = 0;
  }

  calibration(version) {
    const normalized = this.calibrations.get(String(version));
    if (!normalized) throw new RangeError(`未知标定版本：${version}`);
    return normalized;
  }

  seriesFor(version) {
    const key = String(version);
    const series = this.series.get(key);
    if (!series) throw new RangeError(`未知标定版本：${version}`);
    return series;
  }

  label(version, requestIndex) {
    return `${version}#${requestIndex}`;
  }

  /**
   * Select an order for a single request.
   * `version` may be a calibration version string; `request` is
   * {maxOrder, noiseFloor, stableFloor}.
   */
  fit(version, request) {
    const series = this.seriesFor(version);
    const key = `${version}|${request.maxOrder}|${request.noiseFloor}|${request.stableFloor}`;
    if (!this.requestCache) this.requestCache = new Map();
    if (this.requestCache.has(key)) return this.requestCache.get(key);
    this.readCount += 1;
    const fit = selectOrder(series, request, this.limits);
    this.requestCache.set(key, fit);
    return fit;
  }

  /** Fit every calibration against every request in the batch. */
  fitAll() {
    const results = [];
    for (const [version] of this.series) {
      this.fitRequests.forEach((request, requestIndex) => {
        const fit = this.fit(version, request);
        this.fits.set(this.label(version, requestIndex), fit);
        results.push({ version, requestIndex, request, fit });
      });
    }
    return results;
  }

  fitFor(version, requestIndex = 0) {
    const key = this.label(version, requestIndex);
    if (!this.fits.has(key)) {
      const request = this.fitRequests[requestIndex];
      if (!request) throw new RangeError(`没有第 ${requestIndex} 个拟合请求`);
      this.fits.set(key, this.fit(version, request));
    }
    return this.fits.get(key);
  }

  /**
   * Innovations for one absolute frame, using the fit of its own calibration
   * version and the given request index.
   */
  frame(index, { version, requestIndex = 0, channels, noiseFloor } = {}) {
    const frame = this.frames.get(index);
    const resolvedVersion = version ?? frame?.version;
    if (resolvedVersion === undefined) return null;
    const calibration = this.calibration(resolvedVersion);
    const fit = this.fitFor(resolvedVersion, requestIndex);
    return frameInnovation({
      fit,
      frames: this.frames,
      index,
      calibration,
      requestedChannels: channels,
      noiseFloor: noiseFloor ?? fit.noiseFloor,
      calibrations: this.calibrations,
    });
  }

  /** Innovations for every frame of one stream block (or all frames). */
  streamFrames({ version, requestIndex = 0, channels } = {}) {
    const output = [];
    for (const [index, frame] of [...this.frames].sort((a, b) => a[0] - b[0])) {
      if (version !== undefined && frame.version !== String(version)) continue;
      output.push(this.frame(index, { version: frame.version, requestIndex, channels }));
    }
    return output;
  }

  /** Replay one {window, channels, version} descriptor with its pinned version. */
  replay(descriptor, requestIndex = 0) {
    if (descriptor === null || typeof descriptor !== 'object') {
      throw new TypeError('replay 记录应为对象');
    }
    const version = String(descriptor.version);
    const calibration = this.calibration(version);
    const fit = this.fitFor(version, requestIndex);
    return replayWindow({
      fit,
      frames: this.frames,
      calibration,
      window: descriptor.window,
      requestedChannels: descriptor.channels,
      calibrations: this.calibrations,
    });
  }

  replayAll(requestIndex = 0) {
    return this.replays.map((descriptor) => this.replay(descriptor, requestIndex));
  }

  /**
   * Diagnostics for the batch: which orders were rejected and why, which
   * frames remain computable under each fit, and the calibration versions and
   * history coordinates behind each frame-level feature.
   */
  diagnostics() {
    const entries = this.fitAll().map(({ version, requestIndex, request, fit }) => {
      const timeline = this.streamFrames({ version, requestIndex });
      return {
        version,
        requestIndex,
        request,
        selectedOrder: fit.order,
        storedOrder: fit.order,
        rejection: fit.diagnostics,
        frames: {
          computable: timeline
            .filter((entry) => entry && entry.status === 'ok')
            .map((e) => e.index),
          validFeature: timeline
            .filter((entry) => entry && entry.status === 'ok' && entry.validFeature)
            .map((e) => e.index),
          unavailable: timeline
            .filter((entry) => !entry || entry.status !== 'ok')
            .map((entry) => ({
              index: entry?.index,
              status: entry?.status ?? 'frame-unavailable',
            })),
        },
        memory: fit.memory,
      };
    });
    return {
      version: this.scene.version ?? null,
      requests: this.fitRequests,
      entries,
    };
  }
}

export function createOperator(scene, options) {
  return new ToeplitzOperator(scene, options);
}

// Convenience re-exports for acquisition processes that only import this file.
export { normalizeCalibration, normalizeCalibrations } from './calibration.mjs';
export { CalibrationSeries, selectOrder } from './toeplitz.mjs';
export { frameInnovation, replayWindow, buildTimeline } from './frames.mjs';

function compareLagBlocks(before, after) {
  const channels = before?.channels ?? after?.channels ?? 0;
  const changes = [];
  const last = Math.max(before?.lags.length ?? 0, after?.lags.length ?? 0);
  for (let k = 0; k < last; k += 1) {
    const a = before?.lags[k];
    const b = after?.lags[k];
    if (!a && !b) continue;
    if (!a) {
      changes.push({ lag: k, change: 'delivered', after: true });
      continue;
    }
    if (!b) {
      changes.push({ lag: k, change: 'withdrawn' });
      continue;
    }
    let delta = 0;
    for (let i = 0; i < channels; i += 1) {
      for (let j = 0; j < channels; j += 1) delta = Math.max(delta, Math.abs(a[i][j] - b[i][j]));
    }
    if (delta > 0) changes.push({ lag: k, change: 'value', maxAbsDelta: delta });
  }
  return changes;
}

/**
 * Compare two batches: which lag blocks changed, which orders moved, and which
 * frames stay computable.  The effect of one changed lag can ripple through
 * several orders; each request is reported separately.
 */
export function diffOperators(previous, next) {
  const versions = new Set([...previous.calibrations.keys(), ...next.calibrations.keys()]);
  const changes = [];
  for (const version of versions) {
    const beforeCal = previous.calibrations.get(version);
    const afterCal = next.calibrations.get(version);
    if (!beforeCal || !afterCal) {
      changes.push({ version, change: beforeCal ? 'removed' : 'added' });
      continue;
    }
    const lagChanges = compareLagBlocks(beforeCal, afterCal);
    const requests = previous.fitRequests.map((request, requestIndex) => {
      const before = previous.fitFor(version, requestIndex);
      const after = next.fit(version, request);
      const beforeFrames = previous
        .streamFrames({ version, requestIndex })
        .filter((entry) => entry && entry.status === 'ok')
        .map((entry) => entry.index);
      const afterFrames = next
        .streamFrames({ version, requestIndex })
        .filter((entry) => entry && entry.status === 'ok')
        .map((entry) => entry.index);
      const beforeSet = new Set(beforeFrames);
      const afterSet = new Set(afterFrames);
      const lost = beforeFrames.filter((index) => !afterSet.has(index));
      const gained = afterFrames.filter((index) => !beforeSet.has(index));
      return {
        requestIndex,
        request,
        beforeOrder: before.order,
        afterOrder: after.order,
        changed: before.order !== after.order,
        frames: { before: beforeFrames, after: afterFrames, lost, gained },
        rejectionBefore: before.diagnostics.orders.map((entry) => ({
          order: entry.order,
          reasons: entry.reasons.map((reason) => reason.code),
        })),
        rejectionAfter: after.diagnostics.orders.map((entry) => ({
          order: entry.order,
          reasons: entry.reasons.map((reason) => reason.code),
        })),
      };
    });
    changes.push({ version, lagChanges, requests });
  }
  return changes;
}

/**
 * Recompute the same pinned frames under an older calibration version.
 * Useful for auditing an anomaly that was raised before a new lag arrived.
 */
export function auditFrame(operator, index, { version, requestIndex = 0 } = {}) {
  const frame = operator.frames.get(index);
  const resolvedVersion = version ?? frame?.version;
  if (resolvedVersion === undefined) return null;
  const calibration = operator.calibration(resolvedVersion);
  const fit = operator.fitFor(resolvedVersion, requestIndex);
  const result = operator.frame(index, { version: resolvedVersion, requestIndex });
  return {
    index,
    version: calibration.version,
    covarianceVersion: fit.version,
    order: fit.order,
    frameVersion: frame?.version ?? null,
    provenance: result?.provenance ?? null,
    whitened: result?.whitened ?? null,
    validFeature: result?.validFeature ?? false,
    status: result?.status,
  };
}
