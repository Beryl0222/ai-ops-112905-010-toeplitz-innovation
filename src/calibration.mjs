/**
 * Normalisation of the batched exchange records.
 *
 * A calibration record follows exchange.md:
 *   r[k][i][j] = cov(x_i(t), x_j(t - k)),      k >= 0
 * and negative lags are represented by transposition when a block is needed.
 * A null r[k] means the lag was not delivered; it is never replaced by zeros.
 */

import { symmetrize } from './linalg.mjs';

function isFiniteNumber(value) {
  return typeof value === 'number' && Number.isFinite(value);
}

function lagsFromRecord(r) {
  if (Array.isArray(r)) return r;
  if (r !== null && typeof r === 'object') {
    let last = -1;
    for (const key of Object.keys(r)) {
      if (!/^(0|[1-9]\d*)$/.test(key)) {
        throw new TypeError(`标定 lag 键名不是非负整数：${key}`);
      }
      last = Math.max(last, Number(key));
    }
    return Array.from({ length: last + 1 }, (_, k) => (k in r ? r[k] : null));
  }
  throw new TypeError('标定记录缺少滞后矩阵 r');
}

export function normalizeCalibration(record, index = 0) {
  if (record === null || typeof record !== 'object' || Array.isArray(record)) {
    throw new TypeError('标定记录应为对象');
  }
  const version = record.version === undefined ? String(index) : String(record.version);
  const rawLags = lagsFromRecord(record.r);
  if (rawLags.length === 0) throw new TypeError(`标定 ${version} 没有任何滞后矩阵`);
  const first = rawLags[0];
  if (!Array.isArray(first) || first.length === 0) {
    throw new TypeError(`标定 ${version} 的 r[0] 缺失或为空`);
  }
  const channels = first.length;
  for (const row of first) {
    if (!Array.isArray(row) || row.length !== channels) {
      throw new TypeError(`标定 ${version} 的 r[0] 不是方阵`);
    }
    for (const value of row) {
      if (!isFiniteNumber(value)) throw new TypeError(`标定 ${version} 的 r[0] 含非数值`);
    }
  }
  // r[0] is required to be symmetric.  Round-off-level asymmetry is folded
  // into the symmetric part and recorded so callers can audit it; a gross
  // mismatch is still reported as an error.
  let r0SymmetryError = 0;
  for (let i = 0; i < channels; i += 1) {
    for (let j = i + 1; j < channels; j += 1) {
      r0SymmetryError = Math.max(r0SymmetryError, Math.abs(first[i][j] - first[j][i]));
    }
  }
  const r0Scale = Math.max(1, ...first.flat().map((value) => Math.abs(value)));
  if (r0SymmetryError > 1e-9 * r0Scale) {
    throw new TypeError(`标定 ${version} 的 r[0] 不对称（最大偏差 ${r0SymmetryError}）`);
  }
  const lagCount = rawLags.length;
  const lags = [];
  for (let k = 0; k < lagCount; k += 1) {
    const value = rawLags[k];
    if (value === null || value === undefined) {
      lags.push(null);
      continue;
    }
    if (!Array.isArray(value) || value.length !== channels) {
      throw new TypeError(`标定 ${version} 的 r[${k}] 不是 ${channels} 阶方阵`);
    }
    const matrix = value.map((row) => {
      if (!Array.isArray(row) || row.length !== channels) {
        throw new TypeError(`标定 ${version} 的 r[${k}] 不是方阵`);
      }
      return row.map((entry) => {
        if (!isFiniteNumber(entry)) {
          throw new TypeError(`标定 ${version} 的 r[${k}] 含非数值`);
        }
        return entry;
      });
    });
    lags.push(k === 0 ? symmetrize(matrix) : matrix);
  }
  const gainRaw = record.gain;
  let gain;
  if (gainRaw === undefined) {
    gain = new Array(channels).fill(1);
  } else {
    if (!Array.isArray(gainRaw) || gainRaw.length !== channels) {
      throw new TypeError(`标定 ${version} 的 gain 长度与通道数不符`);
    }
    gain = gainRaw.map((value) => {
      if (!isFiniteNumber(value) || value === 0) {
        throw new TypeError(`标定 ${version} 的 gain 必须是有限非零数`);
      }
      return value;
    });
  }
  // Highest lag index that was actually delivered; nulls above it stay undelivered.
  let lastDelivered = -1;
  for (let k = 0; k < lags.length; k += 1) if (lags[k] !== null) lastDelivered = k;
  // A leading null or an internal hole before lastDelivered makes the record
  // unusable for orders at or above the hole; report the first hole.
  let firstHole = -1;
  for (let k = 0; k <= lastDelivered; k += 1) {
    if (lags[k] === null) {
      firstHole = k;
      break;
    }
  }
  return {
    version,
    channels,
    gain,
    lags,
    lastDelivered,
    firstHole,
    r0SymmetryError,
    recordCount: Object.keys(record).length,
  };
}

export function normalizeCalibrations(list) {
  if (!Array.isArray(list)) throw new TypeError('calibration 应为数组');
  const byVersion = new Map();
  return list.map((record, index) => {
    const normalized = normalizeCalibration(record, index);
    byVersion.set(normalized.version, normalized);
    return normalized;
  });
}
