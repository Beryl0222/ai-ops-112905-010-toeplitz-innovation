/**
 * Online stream handling: per-frame innovations under partial observation.
 *
 * A frame is scaled with the gain of its calibration version before entering
 * the predictor, because the exchange covariance matrices are expressed in the
 * physical units produced by that gain.  A frame belonging to one calibration
 * version is only ever predicted with that same version; older windows remain
 * replayable with their pinned version rather than being spliced together with
 * a newer calibration's standardisation.
 */

import {
  choleskyLower,
  solveSymmetricMultiple,
  symmetricEigen,
  symmetrize,
  transpose,
} from './linalg.mjs';
import { toeplitzBlock } from './toeplitz.mjs';

function isFiniteNumber(value) {
  return typeof value === 'number' && Number.isFinite(value);
}

/** Flatten stream blocks into an index -> frame map. */
export function buildTimeline(stream) {
  if (!Array.isArray(stream)) throw new TypeError('stream 应为数组');
  const frames = new Map();
  for (const block of stream) {
    if (block === null || typeof block !== 'object') {
      throw new TypeError('stream 块应为对象');
    }
    const first = Math.trunc(block.first);
    if (!Number.isFinite(first)) throw new TypeError('stream 块的 first 必须是整数');
    if (!Array.isArray(block.samples)) throw new TypeError('stream 块缺少 samples');
    if (block.version === undefined) throw new TypeError('stream 块缺少 version');
    const version = String(block.version);
    block.samples.forEach((sample, offset) => {
      if (!Array.isArray(sample)) throw new TypeError('stream 样本应为通道数组');
      frames.set(first + offset, {
        index: first + offset,
        version,
        sample,
      });
    });
  }
  return frames;
}

function scaledSample(frame, calibration) {
  const gain = calibration.gain;
  return frame.sample.map((value, channel) => {
    if (value === null || value === undefined) return null;
    if (!isFiniteNumber(value)) return null;
    return value * gain[channel];
  });
}

function observedChannels(frame, channels, requested) {
  const order = requested ?? channels.map((_, index) => index);
  return order.filter((channel) => {
    if (!Number.isInteger(channel) || channel < 0 || channel >= frame.sample.length) {
      return false;
    }
    const value = frame.sample[channel];
    return value !== null && value !== undefined && isFiniteNumber(value);
  });
}

/**
 * Apply the masked block Toeplitz matrix K_HH to a coordinate vector.
 * coords entries are {lag, channel}.  No dense matrix is formed.
 */
export function maskedToeplitzProduct(lags, coords, vector) {
  const channels = lags[0].length;
  const out = new Array(coords.length).fill(0);
  for (let i = 0; i < coords.length; i += 1) {
    let sum = 0;
    for (let j = 0; j < coords.length; j += 1) {
      const block = toeplitzBlock(lags, coords[i].lag, coords[j].lag);
      sum += block[coords[i].channel][coords[j].channel] * vector[j];
    }
    out[i] = sum;
  }
  return out;
}

/**
 * Solve K_HH a = c for each right-hand side by preconditioned-free conjugate
 * gradients.  K_HH is symmetric positive definite whenever the selected full
 * order is; the number of unknowns is at most order * channels, and CG reaches
 * the exact solution in that many iterations.  Memory stays O(order * C^2).
 */
export function solveMaskedToeplitz(lags, coords, rightHandSides, options = {}) {
  const n = coords.length;
  const rhsCount = rightHandSides.length;
  if (n === 0) return rightHandSides.map(() => []);
  const tolerance = options.tolerance ?? 1e-13;
  const maxIterations = options.maxIterations ?? Math.max(4 * n, 16);
  const solutions = [];
  for (let r = 0; r < rhsCount; r += 1) {
    const b = rightHandSides[r];
    let normB = 0;
    for (const value of b) normB += value * value;
    normB = Math.sqrt(normB);
    if (normB === 0) {
      solutions.push(new Array(n).fill(0));
      continue;
    }
    let x = new Array(n).fill(0);
    let residual = b.slice();
    let direction = residual.slice();
    let residualNorm = normB;
    for (let iteration = 0; iteration < maxIterations; iteration += 1) {
      if (residualNorm <= tolerance * normB) break;
      const applied = maskedToeplitzProduct(lags, coords, direction);
      let denominator = 0;
      for (let i = 0; i < n; i += 1) denominator += direction[i] * applied[i];
      if (!(denominator > 0)) break;
      const alpha = (residualNorm * residualNorm) / denominator;
      for (let i = 0; i < n; i += 1) x[i] += alpha * direction[i];
      const nextResidual = new Array(n);
      for (let i = 0; i < n; i += 1) nextResidual[i] = residual[i] - alpha * applied[i];
      let nextNorm = 0;
      for (const value of nextResidual) nextNorm += value * value;
      nextNorm = Math.sqrt(nextNorm);
      const beta = (nextNorm * nextNorm) / (residualNorm * residualNorm);
      for (let i = 0; i < n; i += 1) {
        direction[i] = nextResidual[i] + beta * direction[i];
      }
      residual = nextResidual;
      residualNorm = nextNorm;
    }
    if (!(residualNorm <= Math.max(tolerance * normB, 1e-12))) {
      return null;
    }
    solutions.push(x);
  }
  return solutions;
}

/**
 * History coordinates for one target frame.
 *
 * Physical continuity is kept across calibration changes: a sample recorded
 * under another version is converted with the gain of its own version, so the
 * pinned covariance keeps operating in one physical unit.  Nothing that was
 * already standardised under the older version is reused; only raw samples are
 * scaled again.
 */
function historyCoordinates(lags, order, frames, index, channels, calibrationLookup) {
  const coordinates = [];
  const excluded = [];
  for (let lag = 1; lag <= order; lag += 1) {
    for (let channel = 0; channel < channels; channel += 1) {
      const past = frames.get(index - lag);
      if (!past) {
        excluded.push({ index: index - lag, lag, channel, reason: 'frame-unavailable' });
        continue;
      }
      const value = past.sample[channel];
      if (value === null || value === undefined || !isFiniteNumber(value)) {
        excluded.push({ index: index - lag, lag, channel, reason: 'missing-sample' });
        continue;
      }
      const sourceCalibration = calibrationLookup
        ? calibrationLookup(past.version)
        : null;
      if (!sourceCalibration) {
        excluded.push({ index: index - lag, lag, channel, reason: 'unknown-version' });
        continue;
      }
      coordinates.push({
        index: index - lag,
        lag,
        channel,
        version: past.version,
        rawValue: value,
        gain: sourceCalibration.gain[channel],
        value: value * sourceCalibration.gain[channel],
      });
    }
  }
  return { coordinates, excluded };
}

function covarianceBetweenSamples(lags, a, b) {
  const d = b.lag - a.lag;
  const block = d === 0 ? lags[0] : d > 0 ? lags[d] : transpose(lags[-d]);
  return block[a.channel][b.channel];
}

function denseMaskedSystem(lags, coords, targetChannels) {
  const k = coords.map((a) => coords.map((b) => covarianceBetweenSamples(lags, a, b)));
  const cRows = targetChannels.map((target) =>
    coords.map((b) => lags[b.lag][target][b.channel]),
  );
  // solveSymmetricMultiple returns coordinates x targets; transpose so that
  // a[targetPosition][k] multiplies history coordinate k.
  const raw = solveSymmetricMultiple(k, cRows);
  if (!raw) return { a: null, k, cRows };
  const a = targetChannels.map((_, targetPosition) =>
    coords.map((__, kIndex) => raw[kIndex][targetPosition]),
  );
  return { a, k, cRows };
}

/**
 * Directional whitening with explicit holes.
 *
 * LDL^T pivots are the conditional variances of each requested channel in the
 * requested order.  A pivot below the noise floor yields a null direction
 * instead of an extreme score; non-positive pivots mark the remainder as
 * unavailable and the frame as not a valid anomaly feature.
 */
export function whitenWithFloor(covariance, residual, noiseFloor) {
  const n = covariance.length;
  if (n === 0) {
    return { values: [], directions: [], available: [], validFeature: false, minVariance: Infinity };
  }
  const sym = symmetrize(covariance);
  const lower = Array.from({ length: n }, () => new Array(n).fill(0));
  const pivots = new Array(n).fill(null);
  const internal = new Array(n).fill(0);
  const values = new Array(n).fill(null);
  const available = new Array(n).fill(false);
  let broken = false;
  let processed = 0;
  for (let i = 0; i < n; i += 1) {
    let diagonal = sym[i][i];
    for (let k = 0; k < i; k += 1) diagonal -= lower[i][k] * lower[i][k] * pivots[k];
    if (!(diagonal > 0) || !Number.isFinite(diagonal)) {
      broken = true;
      break;
    }
    pivots[i] = diagonal;
    processed = i + 1;
    for (let j = i + 1; j < n; j += 1) {
      let value = sym[j][i];
      for (let k = 0; k < i; k += 1) {
        value -= lower[j][k] * lower[i][k] * pivots[k];
      }
      lower[j][i] = value / diagonal;
    }
    let score = residual[i];
    for (let k = 0; k < i; k += 1) score -= lower[i][k] * internal[k];
    internal[i] = score;
    if (diagonal >= noiseFloor) {
      values[i] = score / Math.sqrt(diagonal);
      available[i] = true;
    }
  }
  const eigenvalues = symmetricEigen(sym).values;
  const minVariance = eigenvalues.length ? eigenvalues[0] : Infinity;
  const validFeature =
    !broken && Number.isFinite(minVariance) && minVariance >= noiseFloor;
  const directionVariances = Array.from({ length: n }, (_, i) =>
    i < processed ? pivots[i] : null,
  );
  return {
    values,
    directions: values.map((value, i) => ({
      index: i,
      variance: directionVariances[i],
      value,
      available: available[i],
      belowFloor:
        directionVariances[i] !== null && directionVariances[i] < noiseFloor,
    })),
    available,
    validFeature,
    minVariance,
    pivots,
    directionVariances,
    broken,
  };
}

/**
 * Compute innovations for one absolute frame index.
 *
 * fit is the result of selectOrder.  Requested channels define both the output
 * order and the Cholesky order.  Missing history coordinates (absent frames,
 * null samples) are conditioned out with the pinned covariance version, never
 * zero-filled.  Raw samples from a neighbouring calibration version are
 * rescaled with that version's own gain; no standardised intermediate of the
 * older version is reused.
 */
export function frameInnovation({
  fit,
  frames,
  index,
  calibration,
  requestedChannels,
  noiseFloor = fit.noiseFloor,
  calibrations = null,
}) {
  const frame = frames.get(index);
  if (!frame) {
    return { index, status: 'frame-unavailable', observedChannels: [], provenance: null };
  }
  if (frame.version !== calibration.version) {
    return {
      index,
      status: 'version-mismatch',
      sampleVersion: frame.version,
      calibrationVersion: calibration.version,
      observedChannels: [],
      provenance: {
        calibrationVersion: calibration.version,
        frameVersion: frame.version,
        reason: 'frame belongs to another calibration version',
      },
    };
  }
  const channels = calibration.channels;
  const allChannels = channels > 1 ? Array.from({ length: channels }, (_, i) => i) : [0];
  const order = fit.order ?? 0;
  const requested = requestedChannels ?? allChannels;
  const observed = observedChannels(frame, channels, requested);
  if (observed.length === 0) {
    return {
      index,
      status: 'no-observed-channels',
      sampleVersion: frame.version,
      calibrationVersion: calibration.version,
      observedChannels: [],
      order,
      provenance: {
        calibrationVersion: calibration.version,
        frameVersion: frame.version,
        order,
        covarianceVersion: calibration.version,
        historyCoordinates: [],
      },
    };
  }
  const scaled = scaledSample(frame, calibration);
  const lookup = (version) => {
    if (version === calibration.version) return calibration;
    if (!calibrations) return null;
    if (typeof calibrations === 'function') return calibrations(version);
    if (calibrations instanceof Map) return calibrations.get(version) ?? null;
    return calibrations[version] ?? null;
  };
  const { coordinates, excluded } = historyCoordinates(
    calibration.lags,
    order,
    frames,
    index,
    channels,
    lookup,
  );
  const allCoordinates = [];
  for (let lag = 1; lag <= order; lag += 1) {
    for (let channel = 0; channel < channels; channel += 1) {
      allCoordinates.push({ lag, channel });
    }
  }
  const fullHistory =
    order > 0 &&
    coordinates.length === allCoordinates.length &&
    coordinates.every(
      (coordinate, position) =>
        coordinate.lag === allCoordinates[position].lag &&
        coordinate.channel === allCoordinates[position].channel,
    );
  let prediction;
  let conditionalCovariance;
  let method;
  if (order === 0 || coordinates.length === 0) {
    prediction = observed.map(() => 0);
    conditionalCovariance = observed.map((i) =>
      observed.map((j) => calibration.lags[0][i][j]),
    );
    method = order === 0 ? 'order-zero' : 'no-usable-history';
  } else if (fullHistory) {
    // All history coordinates present: use the fitted coefficients directly,
    // without touching a dense history matrix.
    prediction = observed.map((target) =>
      fit.coefficients[target].reduce(
        (sum, coefficient, k) => sum + coefficient * coordinates[k].value,
        0,
      ),
    );
    conditionalCovariance = observed.map((i) =>
      observed.map((j) => fit.innovationCovariance[i][j]),
    );
    method = 'fitted-coefficients';
  } else {
    // The solve is written as K_HH a = c with one right-hand side per observed
    // target channel; a[targetPosition][k] multiplies history coordinate k.
    const targetRows = observed.map((target) =>
      coordinates.map((coordinate) => calibration.lags[coordinate.lag][target][coordinate.channel]),
    );
    let a = null;
    if (coordinates.length <= 12) {
      a = denseMaskedSystem(calibration.lags, coordinates, observed).a;
    } else {
      // solveMaskedToeplitz returns one coefficient vector per observed
      // channel, matching the (target, coordinate) layout expected below.
      a = solveMaskedToeplitz(calibration.lags, coordinates, targetRows);
    }
    if (!a) {
      return {
        index,
        status: 'conditional-solve-failed',
        sampleVersion: frame.version,
        calibrationVersion: calibration.version,
        observedChannels: observed,
        order,
        historyCoordinates: coordinates.map((coordinate) => ({
          index: coordinate.index,
          lag: coordinate.lag,
          channel: coordinate.channel,
        })),
        provenance: {
          calibrationVersion: calibration.version,
          frameVersion: frame.version,
          order,
          covarianceVersion: calibration.version,
        },
      };
    }
    // Normal equations for the conditional predictor are K_HH^T a_row =
    // C_row, i.e. row k of a multiplies history coordinate k.  Solve gives us
    // vectors indexed by channel, so transpose into (coordinate, target).
    const coefficientsByCoordinate = coordinates.map((_, k) =>
      observed.map((__, targetPosition) => a[targetPosition][k]),
    );
    prediction = observed.map((target, targetPosition) =>
      coordinates.reduce(
        (sum, coordinate, k) =>
          sum + coefficientsByCoordinate[k][targetPosition] * coordinate.value,
        0,
      ),
    );
    conditionalCovariance = observed.map((i) =>
      observed.map((j) => {
        let value = calibration.lags[0][i][j];
        for (let k = 0; k < coordinates.length; k += 1) {
          value -=
            coefficientsByCoordinate[k][observed.indexOf(i)] *
            calibration.lags[coordinates[k].lag][j][coordinates[k].channel];
        }
        return value;
      }),
    );
    method = 'conditional-masked';
  }
  const residual = observed.map((channel, position) => scaled[channel] - prediction[position]);
  const whitening = whitenWithFloor(conditionalCovariance, residual, noiseFloor);
  const orderedValues = observed.map((channel, position) => ({
    channel,
    prediction: prediction[position],
    residual: residual[position],
    variance: whitening.pivots[position],
    whitened: whitening.values[position],
    available: whitening.available[position],
  }));
  return {
    index,
    status: 'ok',
    sampleVersion: frame.version,
    calibrationVersion: calibration.version,
    covarianceVersion: calibration.version,
    order,
    channels,
    observedChannels: observed,
    requestedChannels: requested.slice(),
    scaledSample: scaled,
    historyCoordinates: coordinates.map((coordinate) => ({
      index: coordinate.index,
      lag: coordinate.lag,
      channel: coordinate.channel,
      version: coordinate.version,
      gain: coordinate.gain,
    })),
    historyValues: coordinates.map((coordinate) => coordinate.value),
    excludedHistory: excluded,
    prediction,
    residual,
    conditionalCovariance,
    whiteningFactor: choleskyLower(conditionalCovariance),
    directionVariances: whitening.directionVariances,
    whitened: whitening.values,
    directions: orderedValues,
    minConditionalVariance: whitening.minVariance,
    // A frame is a valid anomaly feature only if the conditional covariance
    // that was actually used clears the noise floor and no direction had to be
    // left blank.
    validFeature: whitening.validFeature,
    directionVariancesBelowFloor: whitening.directionVariances
      .map((variance, index) => ({ variance, index }))
      .filter(({ variance }) => variance !== null && variance < noiseFloor)
      .map(({ index }) => index),
    method,
    provenance: {
      calibrationVersion: calibration.version,
      frameVersion: frame.version,
      covarianceVersion: calibration.version,
      order,
      historyCoordinates: coordinates.map((coordinate) => ({
        index: coordinate.index,
        lag: coordinate.lag,
        channel: coordinate.channel,
        version: coordinate.version,
        gain: coordinate.gain,
      })),
      observedChannels: observed.slice(),
      excludedHistory: excluded,
    },
  };
}

/**
 * Replay a claimed window with its pinned calibration version.
 *
 * window is [start, end) in absolute frame indices.  Each frame is predicted
 * with the covariance and coefficients of the pinned version.  Raw history
 * samples from neighbouring versions are rescaled with their own gain rather
 * than reusing any already-standardised intermediate of another version.
 */
export function replayWindow({
  fit,
  frames,
  calibration,
  window,
  requestedChannels,
  calibrations = null,
}) {
  if (!Array.isArray(window) || window.length !== 2) {
    throw new TypeError('replay window 应为 [start, end]');
  }
  const [start, end] = window.map((value) => Math.trunc(value));
  if (!(end >= start)) throw new RangeError('replay window 结束不得早于开始');
  const results = [];
  for (let index = start; index < end; index += 1) {
    results.push(
      frameInnovation({
        fit,
        frames,
        index,
        calibration,
        requestedChannels,
        noiseFloor: fit.noiseFloor,
        calibrations,
      }),
    );
  }
  return {
    version: calibration.version,
    window: [start, end],
    requestedChannels: requestedChannels ?? null,
    order: fit.order,
    covarianceVersion: calibration.version,
    frames: results,
    computedFrames: results.filter((entry) => entry.status === 'ok').map((entry) => entry.index),
    skippedFrames: results
      .filter((entry) => entry.status !== 'ok')
      .map((entry) => ({ index: entry.index, status: entry.status })),
  };
}
