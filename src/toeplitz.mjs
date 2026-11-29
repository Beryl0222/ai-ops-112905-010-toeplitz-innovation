/**
 * Block Toeplitz linear prediction.
 *
 * r[k][i][j] = cov(x_i(t), x_j(t-k)) for k >= 0; negative lags are obtained by
 * transposition.  For order P the history matrix is block Toeplitz with
 *   K[(a-1)C+i][(b-1)C+j] = r[b-a][i][j]   (r[-d] = r[d]^T)
 * and C is the C x (P C) matrix of lag blocks.  The predictor satisfies
 * B K = C.  The joint innovation covariance is r[0] - B C^T.
 *
 * The implementation keeps only C x C blocks.  A full (P C) x (P C) matrix is
 * formed solely by the explicitly labelled dense helpers used in tests and in
 * residual validation; fitting uses the block Levinson recursion and costs
 * O(P C^3) time and O(P C^2) memory.  The recursion also exposes the inertia
 * of K - shift I, so the stability floor is tested without factorising K.
 */

import {
  choleskyLower,
  invert,
  matmul,
  minEigenvalue,
  symmetrize,
  symmetricEigen,
  transpose,
} from './linalg.mjs';

function cloneMatrix(matrix) {
  return matrix.map((row) => row.slice());
}

function zeroMatrix(rows, columns) {
  return Array.from({ length: rows }, () => new Array(columns).fill(0));
}

/** Block at history positions (a,b), a,b >= 1, from lag blocks. */
export function toeplitzBlock(lags, a, b) {
  const d = b - a;
  if (d === 0) return lags[0];
  if (d > 0) return lags[d];
  return transpose(lags[-d]);
}

/** Dense K for validation/tests only. */
export function denseHistoryMatrix(lags, order) {
  const channels = lags[0].length;
  const size = order * channels;
  const k = Array.from({ length: size }, () => new Array(size).fill(0));
  for (let a = 1; a <= order; a += 1) {
    for (let b = 1; b <= order; b += 1) {
      const block = toeplitzBlock(lags, a, b);
      for (let i = 0; i < channels; i += 1) {
        for (let j = 0; j < channels; j += 1) {
          k[(a - 1) * channels + i][(b - 1) * channels + j] = block[i][j];
        }
      }
    }
  }
  return k;
}

/** Dense C x (P C) matrix for validation/tests only. */
export function denseLaggedCovariance(lags, order) {
  const channels = lags[0].length;
  return Array.from({ length: channels }, (_, i) => {
    const row = [];
    for (let lag = 1; lag <= order; lag += 1) {
      for (let j = 0; j < channels; j += 1) row.push(lags[lag][i][j]);
    }
    return row;
  });
}

/**
 * One block Levinson step at a time, so that several requests can extend the
 * same cached run instead of re-reading lag blocks.
 *
 * `forward[a-1][i][j]` is the coefficient of history channel j at lag a for
 * target channel i (the rows of B).  `sigma` is the current prediction-error
 * covariance.
 */
export class LevinsonRun {
  constructor(blocks, { shift = 0 } = {}) {
    this.blocks = blocks;
    this.channels = blocks[0].length;
    this.shift = shift;
    this.order = 0;
    this.failed = null;
    this.forward = [];
    this.backward = [];
    this.sigma = blocks[0].map((row, i) =>
      row.map((value, j) => (i === j ? value - shift : value)),
    );
    this.xi = cloneMatrix(this.sigma);
    this.sigmas = [cloneMatrix(this.sigma)];
    this.xis = [cloneMatrix(this.xi)];
  }

  lag(k) {
    if (k === 0) {
      const r0 = this.blocks[0];
      return r0.map((row, i) =>
        row.map((value, j) => (i === j ? value - this.shift : value)),
      );
    }
    return this.blocks[k];
  }

  step() {
    if (this.failed) return false;
    const p = this.order;
    const next = this.lag(p + 1);
    if (!next) {
      this.failed = { order: p + 1, reason: 'missing-lag' };
      return false;
    }
    const sigmaInverse = invert(this.sigma);
    const xiInverse = invert(this.xi);
    if (!sigmaInverse || !xiInverse) {
      this.failed = { order: p + 1, reason: 'singular' };
      return false;
    }
    const df = cloneMatrix(next);
    for (let a = 1; a <= p; a += 1) {
      const product = matmul(this.forward[a - 1], this.lag(p + 1 - a));
      for (let i = 0; i < this.channels; i += 1) {
        for (let j = 0; j < this.channels; j += 1) df[i][j] -= product[i][j];
      }
    }
    const db = transpose(next);
    for (let a = 1; a <= p; a += 1) {
      const product = matmul(this.backward[a - 1], transpose(this.lag(a)));
      for (let i = 0; i < this.channels; i += 1) {
        for (let j = 0; j < this.channels; j += 1) db[i][j] -= product[i][j];
      }
    }
    const kf = matmul(df, xiInverse);
    const kb = matmul(db, sigmaInverse);
    const nextForward = [];
    for (let a = 1; a <= p; a += 1) {
      const correction = matmul(kf, this.backward[a - 1]);
      nextForward.push(
        this.forward[a - 1].map((row, i) =>
          row.map((value, j) => value - correction[i][j]),
        ),
      );
    }
    nextForward.push(kf);
    const nextBackward = [cloneMatrix(kb)];
    for (let a = 1; a <= p; a += 1) {
      const correction = matmul(kb, this.forward[a - 1]);
      nextBackward.push(
        this.backward[a - 1].map((row, i) =>
          row.map((value, j) => value - correction[i][j]),
        ),
      );
    }
    const sigmaProduct = matmul(kf, db);
    const xiProduct = matmul(kb, df);
    this.sigma = symmetrize(
      this.sigma.map((row, i) => row.map((value, j) => value - sigmaProduct[i][j])),
    );
    this.xi = symmetrize(
      this.xi.map((row, i) => row.map((value, j) => value - xiProduct[i][j])),
    );
    this.forward = nextForward;
    this.backward = nextBackward;
    this.order = p + 1;
    this.sigmas.push(cloneMatrix(this.sigma));
    this.xis.push(cloneMatrix(this.xi));
    return true;
  }

  advanceTo(order) {
    while (this.order < order && !this.failed) this.step();
    return !this.failed || this.failed.order > order;
  }
}

export function blockLevinson(blocks, order, options = {}) {
  const run = new LevinsonRun(blocks, options);
  run.advanceTo(order);
  return {
    ok: !run.failed && run.order >= order,
    failureOrder: run.failed ? run.failed.order : null,
    reason: run.failed ? run.failed.reason : null,
    order: run.order,
    forward: run.forward.map(cloneMatrix),
    backward: run.backward.map(cloneMatrix),
    sigma: cloneMatrix(run.sigma),
    xi: cloneMatrix(run.xi),
    sigmas: run.sigmas.map(cloneMatrix),
    xis: run.xis.map(cloneMatrix),
  };
}

/**
 * Inertia of each leading block Toeplitz matrix K_p - shift I, obtained from
 * the block LDL pivots (the successive error covariances).  negativePrefix[p]
 * is the number of negative eigenvalues of the p*C by p*C leading matrix.
 */
export function shiftedInertia(blocks, maxOrder, shift) {
  const run = new LevinsonRun(blocks, { shift });
  run.advanceTo(maxOrder);
  const prefix = [0];
  let count = 0;
  const limits = Math.min(run.sigmas.length - 1, maxOrder);
  for (let p = 0; p < limits; p += 1) {
    const { values } = symmetricEigen(run.sigmas[p]);
    for (const value of values) if (value < 0) count += 1;
    prefix[p + 1] = count;
  }
  for (let p = prefix.length; p <= maxOrder; p += 1) prefix[p] = count;
  return {
    ok: !run.failed || run.failed.order > maxOrder,
    failureOrder: run.failed ? run.failed.order : null,
    reason: run.failed ? run.failed.reason : null,
    negativePrefix: prefix,
    negativeTotal: count,
  };
}

/** Gershgorin row-sum bound for the eigenvalues of the block Toeplitz matrix. */
export function historySpectralBound(lags, order) {
  const channels = lags[0].length;
  const size = order * channels;
  const rowSums = new Array(size).fill(0);
  for (let a = 1; a <= order; a += 1) {
    for (let b = 1; b <= order; b += 1) {
      const block = toeplitzBlock(lags, a, b);
      for (let i = 0; i < channels; i += 1) {
        let sum = 0;
        for (let j = 0; j < channels; j += 1) sum += Math.abs(block[i][j]);
        rowSums[(a - 1) * channels + i] += sum;
      }
    }
  }
  return Math.max(0, ...rowSums);
}

/**
 * Smallest eigenvalue of the leading order matrix, found by bisection on the
 * inertia.  No dense order-by-channel matrix is formed.
 */
export function smallestToeplitzEigenvalue(lags, order, { iterations = 48 } = {}) {
  if (order === 0) return minEigenvalue(lags[0]);
  const bound = historySpectralBound(lags, order) + 1;
  let low = -bound;
  let high = bound;
  for (let step = 0; step < iterations; step += 1) {
    const mid = 0.5 * (low + high);
    const inertia = shiftedInertia(lags.slice(0, order + 1), order, mid);
    if (inertia.reason === 'singular') return mid;
    if (!inertia.ok) break;
    if (inertia.negativeTotal > 0) high = mid;
    else low = mid;
  }
  return 0.5 * (low + high);
}

function rejection(code, details = {}) {
  return { code, ...details };
}

/** Lag indices in 1..order that were not delivered or follow a hole. */
export function missingLagsForOrder(calibration, order) {
  const { lags, lastDelivered, firstHole } = calibration;
  const missing = new Set();
  for (let k = 1; k <= order; k += 1) {
    if (k >= lags.length || lags[k] === null) missing.add(k);
  }
  if (order > lastDelivered) {
    for (let k = Math.max(lastDelivered + 1, 1); k <= order; k += 1) missing.add(k);
  }
  if (firstHole >= 0) {
    for (let k = Math.max(firstHole, 1); k <= order; k += 1) missing.add(k);
  }
  return [...missing].sort((a, b) => a - b);
}

function evaluateOrder({
  channels,
  lags,
  order,
  request,
  sigma,
  inertia,
  inertiaZero,
  calibration,
}) {
  const reasons = [];
  const missingLags = missingLagsForOrder(calibration, order);
  if (missingLags.length > 0) {
    reasons.push(
      rejection('missing-lag', { lags: missingLags, firstMissing: missingLags[0] }),
    );
    return {
      order,
      eligible: false,
      assessed: false,
      reasons,
      missingLags,
      minimumStableEigenvalue: null,
      minimumInnovationEigenvalue: null,
      eigenvaluesBelowStableFloor: null,
    };
  }
  if (order === 0) {
    const { values } = symmetricEigen(lags[0]);
    const minimum = values.length ? values[0] : Infinity;
    if (!(minimum > 0)) reasons.push(rejection('not-positive-definite', { minimum }));
    if (!(minimum >= request.stableFloor)) {
      const below = values.filter((value) => value < request.stableFloor).length;
      reasons.push(
        rejection('stable-floor', { floor: request.stableFloor, below, minimum }),
      );
    }
    if (!(minimum >= request.noiseFloor)) {
      reasons.push(
        rejection('noise-floor', { floor: request.noiseFloor, minimum }),
      );
    }
    return {
      order,
      eligible: reasons.length === 0,
      assessed: true,
      reasons,
      missingLags: [],
      minimumStableEigenvalue: minimum,
      minimumInnovationEigenvalue: minimum,
      eigenvaluesBelowStableFloor: values.filter((value) => value < request.stableFloor)
        .length,
    };
  }
  if (!sigma) {
    reasons.push(rejection('not-positive-definite', { detail: 'recursion-stopped' }));
    return {
      order,
      eligible: false,
      assessed: false,
      reasons,
      missingLags: [],
      minimumStableEigenvalue: null,
      minimumInnovationEigenvalue: null,
      eigenvaluesBelowStableFloor: null,
    };
  }
  const sigmaValues = symmetricEigen(sigma).values;
  const innovationMinimum = sigmaValues[0];
  if (!(innovationMinimum > 0)) {
    reasons.push(rejection('not-positive-definite', { minimum: innovationMinimum }));
  }
  const negativeZero =
    inertiaZero && inertiaZero.negativePrefix
      ? inertiaZero.negativePrefix[order]
      : null;
  if (negativeZero > 0) {
    reasons.push(
      rejection('not-positive-definite', { negativeEigenvalues: negativeZero }),
    );
  }
  const shiftedReached = inertia.failureOrder === null || inertia.failureOrder > order;
  let below = null;
  if (!shiftedReached) {
    reasons.push(
      rejection('stable-floor', { floor: request.stableFloor, detail: inertia.reason }),
    );
  } else if (negativeZero !== null) {
    // Inertia at stableFloor counts every eigenvalue below the floor; the
    // zero-shift count separates truly indefinite K from merely tight ones.
    below = inertia.negativePrefix[order] - negativeZero;
    if (below > 0) {
      reasons.push(rejection('stable-floor', { floor: request.stableFloor, below }));
    }
  } else {
    below = inertia.negativePrefix[order];
    if (below > 0) {
      reasons.push(rejection('stable-floor', { floor: request.stableFloor, below }));
    }
  }
  if (!(innovationMinimum >= request.noiseFloor)) {
    reasons.push(
      rejection('noise-floor', { floor: request.noiseFloor, minimum: innovationMinimum }),
    );
  }
  return {
    order,
    eligible: reasons.length === 0,
    assessed: true,
    reasons,
    missingLags: [],
    minimumStableEigenvalue: null,
    minimumInnovationEigenvalue: innovationMinimum,
    eigenvaluesBelowStableFloor: below,
  };
}

/**
 * Cached block Levinson runs for one normalised calibration.
 *
 * Multiple fit requests (different max orders and floors) share the same
 * normalised lag blocks and incremental runs.  Lag blocks are read once per
 * calibration version, not once per request or per window.
 */
export class CalibrationSeries {
  constructor(calibration) {
    if (!calibration || !Array.isArray(calibration.lags)) {
      throw new TypeError('CalibrationSeries 需要规范化的标定记录');
    }
    this.calibration = calibration;
    this.usableOrder = (() => {
      let limit = calibration.lastDelivered;
      if (calibration.firstHole >= 0) limit = Math.min(limit, calibration.firstHole - 1);
      return Math.max(0, limit);
    })();
    this.blocks = calibration.lags.slice(0, this.usableOrder + 1);
    this.runs = new Map();
    this.minimumEigenvalues = new Map();
    // Lag blocks are copied out of the exchange record exactly once, when the
    // series is built.  Any number of requests, windows and shifted recursions
    // afterwards reuse those blocks in place.
    this.lagReads = this.blocks.length;
    this.runCreations = 0;
    this.eigenSweeps = 0;
  }

  /**
   * Smallest eigenvalue of the leading order matrix, cached per order.  Uses a
   * private recursion so it does not disturb the shared shift runs.
   */
  minEigenvalue(order, { tolerance = 1e-10 } = {}) {
    if (this.minimumEigenvalues.has(order)) return this.minimumEigenvalues.get(order);
    let value;
    if (order === 0) {
      value = minEigenvalue(this.calibration.lags[0]);
    } else {
      const bound = historySpectralBound(this.blocks, order) + 1;
      let low = -bound;
      let high = bound;
      for (let step = 0; step < 48; step += 1) {
        const mid = 0.5 * (low + high);
        const run = new LevinsonRun(this.blocks, { shift: mid });
        run.advanceTo(order);
        if (run.failed) break;
        let negative = 0;
        for (let p = 0; p < order; p += 1) {
          this.eigenSweeps += 1;
          for (const entry of symmetricEigen(run.sigmas[p]).values) {
            if (entry < 0) negative += 1;
          }
        }
        if (negative > 0) high = mid;
        else low = mid;
        if (high - low <= tolerance * Math.max(1, Math.abs(high))) break;
      }
      value = Math.min(low, high);
    }
    this.minimumEigenvalues.set(order, value);
    return value;
  }

  runFor(shift) {
    const key = String(shift);
    if (!this.runs.has(key)) {
      this.runCreations += 1;
      const run = new LevinsonRun(this.blocks, { shift });
      this.runs.set(key, run);
    }
    return this.runs.get(key);
  }

  /** State at exactly `order`; cached run may overshoot and be replayed. */
  stateAt(order, shift) {
    const limit = Math.min(order, this.usableOrder);
    const run = this.runFor(shift);
    run.advanceTo(limit);
    if (run.order === order && !run.failed) {
      return {
        ok: true,
        order,
        forward: run.forward.map(cloneMatrix),
        sigma: cloneMatrix(run.sigma),
        sigmas: run.sigmas.map(cloneMatrix),
      };
    }
    // Replay from the shared blocks to the requested lower order without
    // touching the source record again.
    const fresh = new LevinsonRun(this.blocks, { shift });
    fresh.advanceTo(limit);
    if (fresh.order < order || fresh.failed) {
      return {
        ok: false,
        order: fresh.order,
        reason: fresh.failed ? fresh.failed.reason : 'order-not-available',
        failureOrder: fresh.failed ? fresh.failed.order : null,
      };
    }
    return {
      ok: true,
      order,
      forward: fresh.forward.map(cloneMatrix),
      sigma: cloneMatrix(fresh.sigma),
      sigmas: fresh.sigmas.map(cloneMatrix),
    };
  }

  /** Inertia prefix at the requested shift, using a cached run when possible. */
  inertia(shift, maxOrder) {
    const limit = Math.min(maxOrder, this.usableOrder);
    const run = this.runFor(shift);
    run.advanceTo(limit);
    const prefix = [0];
    let count = 0;
    const limits = Math.min(run.sigmas.length - 1, maxOrder);
    for (let p = 0; p < limits; p += 1) {
      for (const value of symmetricEigen(run.sigmas[p]).values) if (value < 0) count += 1;
      prefix[p + 1] = count;
    }
    for (let p = prefix.length; p <= maxOrder; p += 1) prefix[p] = count;
    return {
      reachable: !run.failed || run.failed.order > maxOrder,
      failureOrder: run.failed ? run.failed.order : null,
      reason: run.failed ? run.failed.reason : null,
      negativePrefix: prefix,
    };
  }
}

/**
 * Fit one order-selection request against one calibration series.
 *
 * Candidates are considered from maxOrder downwards.  A candidate is accepted
 * only if every required lag was delivered (no zeros are substituted), the
 * block Toeplitz K is positive definite with all eigenvalues at least
 * stableFloor, and the joint innovation covariance has all eigenvalues at
 * least noiseFloor.  Diagnostics attach a rejection code to every order that
 * was not selected, including orders above the selected one.
 */
export function selectOrder(series, request, limits = {}) {
  const calibration =
    series instanceof CalibrationSeries ? series.calibration : series;
  const runner = series instanceof CalibrationSeries ? series : new CalibrationSeries(series);
  const lags = calibration.lags;
  const channels = calibration.channels;
  const maxOrder = Math.max(0, Math.floor(request.maxOrder));
  const noiseFloor = request.noiseFloor;
  const stableFloor = request.stableFloor;
  if (!Number.isFinite(noiseFloor)) throw new TypeError('noiseFloor 必须是有限数');
  if (!Number.isFinite(stableFloor)) throw new TypeError('stableFloor 必须是有限数');
  if (maxOrder < 0) throw new RangeError('maxOrder 不能为负');
  const limit = Math.min(maxOrder, runner.usableOrder);
  runner.runFor(0).advanceTo(limit);
  runner.runFor(stableFloor).advanceTo(limit);
  const sigmaByOrder = (order) => {
    const run = runner.runs.get('0');
    if (order === 0) return run.sigmas[0];
    if (order < run.sigmas.length) return run.sigmas[order];
    return null;
  };
  // One inertia pass per shift yields the negative-eigenvalue prefix for every
  // leading order; per-order evaluation just indexes it.
  const shiftedView = runner.inertia(stableFloor, maxOrder);
  const zeroView = runner.inertia(0, maxOrder);
  const diagnostics = [];
  for (let order = 0; order <= maxOrder; order += 1) {
    diagnostics.push(
      evaluateOrder({
        channels,
        lags,
        order,
        request: { noiseFloor, stableFloor },
        sigma: sigmaByOrder(order),
        inertia: shiftedView,
        inertiaZero: zeroView,
        calibration,
      }),
    );
  }
  let selected = null;
  for (let order = maxOrder; order >= 0; order -= 1) {
    if (diagnostics[order].eligible) {
      selected = order;
      break;
    }
  }
  const base = {
    ok: selected !== null,
    version: calibration.version,
    channels,
    gain: calibration.gain.slice(),
    maxOrder,
    noiseFloor,
    stableFloor,
    selectedOrder: selected,
    order: selected,
    lastDeliveredLag: calibration.lastDelivered,
    firstHoleLag: calibration.firstHole === -1 ? null : calibration.firstHole,
    usableOrder: runner.usableOrder,
    deliveredLagCount: calibration.lastDelivered + 1,
    lagBlocksRead: runner.blocks.length,
    diagnostics: {
      orders: diagnostics,
      selectedOrder: selected,
      rejectedOrders: diagnostics
        .filter((entry) => entry.order > (selected ?? -1))
        .map((entry) => entry.order),
      missingLagOrders: diagnostics
        .filter((entry) => entry.missingLags.length > 0)
        .map((entry) => ({ order: entry.order, lags: entry.missingLags })),
      stabilityRejectedOrders: diagnostics
        .filter((entry) =>
          entry.reasons.some((reason) => reason.code === 'stable-floor'),
        )
        .map((entry) => entry.order),
      noiseRejectedOrders: diagnostics
        .filter((entry) => entry.reasons.some((reason) => reason.code === 'noise-floor'))
        .map((entry) => entry.order),
      notPositiveDefiniteOrders: diagnostics
        .filter((entry) =>
          entry.reasons.some((reason) => reason.code === 'not-positive-definite'),
        )
        .map((entry) => entry.order),
    },
  };
  if (selected === null) {
    const lagBlockScalars = (maxOrder + 1) * channels * channels;
    const residentScalars = calibration.gain.length + lagBlockScalars;
    return {
      ...base,
      coefficients: null,
      coefficientBlocks: null,
      innovationCovariance: null,
      whiteningFactor: null,
      minStableEigenvalue: null,
      minInnovationEigenvalue: null,
      lags: null,
      memory: {
        residentScalars,
        denseOrderChannelSquare: (maxOrder * channels) ** 2,
        lagBlockScalars,
        coefficientScalars: 0,
        factorScalars: 0,
        innovationScalars: 0,
      },
      limits: {
        residentScalars: limits.residentScalars ?? null,
        withinResidentLimit:
          limits.residentScalars === undefined || residentScalars <= limits.residentScalars,
      },
      reason: 'no-order-satisfied-constraints',
    };
  }
  const selectedLags = lags.slice(0, selected + 1);
  if (selected === 0) {
    const covariance = symmetrize(lags[0]);
    const factor = choleskyLower(covariance);
    const values = symmetricEigen(covariance).values;
    const lagBlockScalars = channels * channels;
    const residentScalars =
      calibration.gain.length + lagBlockScalars + 2 * channels * channels;
    return {
      ...base,
      coefficients: zeroMatrix(channels, 0),
      coefficientBlocks: [],
      innovationCovariance: covariance,
      whiteningFactor: factor,
      minStableEigenvalue: values[0],
      minInnovationEigenvalue: values[0],
      lags: selectedLags,
      memory: {
        residentScalars,
        denseOrderChannelSquare: 0,
        lagBlockScalars,
        coefficientScalars: 0,
        factorScalars: channels * channels,
        innovationScalars: channels * channels,
      },
      limits: {
        residentScalars: limits.residentScalars ?? null,
        withinResidentLimit:
          limits.residentScalars === undefined || residentScalars <= limits.residentScalars,
      },
    };
  }
  const state = runner.stateAt(selected, 0);
  if (!state.ok) {
    return {
      ...base,
      ok: false,
      selectedOrder: null,
      order: null,
      coefficients: null,
      coefficientBlocks: null,
      innovationCovariance: null,
      whiteningFactor: null,
      minStableEigenvalue: null,
      minInnovationEigenvalue: null,
      lags: null,
      memory: { residentScalars: 0, denseOrderChannelSquare: (selected * channels) ** 2 },
      reason: 'selected-order-recursion-failed',
    };
  }
  const covariance = symmetrize(state.sigma);
  const factor = choleskyLower(covariance);
  const coefficients = Array.from({ length: channels }, (_, target) =>
    state.forward.flatMap((block) => block[target].slice()),
  );
  const innovationMinimum = symmetricEigen(covariance).values[0];
  const minStable = runner.minEigenvalue(selected);
  const lagBlockScalars = (selected + 1) * channels * channels;
  const coefficientScalars = selected * channels * channels;
  const residentScalars =
    calibration.gain.length +
    lagBlockScalars +
    coefficientScalars +
    2 * channels * channels;
  return {
    ...base,
    ok: true,
    coefficients,
    coefficientBlocks: state.forward.map(cloneMatrix),
    innovationCovariance: covariance,
    whiteningFactor: factor,
    minStableEigenvalue: minStable,
    minInnovationEigenvalue: innovationMinimum,
    lags: selectedLags,
    memory: {
      residentScalars,
      denseOrderChannelSquare: (selected * channels) ** 2,
      lagBlockScalars,
      coefficientScalars,
      innovationScalars: channels * channels,
      factorScalars: channels * channels,
    },
    limits: {
      residentScalars: limits.residentScalars ?? null,
      withinResidentLimit:
        limits.residentScalars === undefined || residentScalars <= limits.residentScalars,
    },
  };
}

/**
 * Check B K = C and L L^T = Sigma for a fitted result using the exchange
 * tolerances.
 */
export function validateFit(fit, { relativeTolerance = 1e-6, absoluteTolerance = 2e-8 } = {}) {
  const order = fit.order;
  if (order === null || order === undefined) {
    return { ok: false, reason: 'no-selected-order', predictionError: null, factorError: null };
  }
  const channels = fit.channels;
  const factor = fit.whiteningFactor;
  if (!factor) {
    return { ok: false, reason: 'missing-factor', predictionError: null, factorError: null };
  }
  let factorError = 0;
  for (let i = 0; i < channels; i += 1) {
    for (let j = 0; j < channels; j += 1) {
      let value = 0;
      for (let kIndex = 0; kIndex < channels; kIndex += 1) {
        value += factor[i][kIndex] * factor[j][kIndex];
      }
      factorError = Math.max(
        factorError,
        Math.abs(value - fit.innovationCovariance[i][j]),
      );
    }
  }
  let predictionError = 0;
  let scale = 1;
  if (order > 0) {
    if (!fit.lags) {
      return { ok: false, reason: 'lag-blocks-unavailable', predictionError: null, factorError };
    }
    // (B K)[i][(b-1)C+q] = sum over history coordinate (a-1)C+p of
    // B[i][(a-1)C+p] * K[(a-1)C+p][(b-1)C+q], assembled block by block so a
    // dense order-by-channel matrix is never materialised.
    for (let i = 0; i < channels; i += 1) {
      for (let b = 1; b <= order; b += 1) {
        for (let q = 0; q < channels; q += 1) {
          let value = 0;
          for (let a = 1; a <= order; a += 1) {
            const block = toeplitzBlock(fit.lags, a, b);
            for (let p = 0; p < channels; p += 1) {
              value += fit.coefficients[i][(a - 1) * channels + p] * block[p][q];
            }
          }
          const target = fit.lags[b][i][q];
          predictionError = Math.max(predictionError, Math.abs(value - target));
          scale = Math.max(scale, Math.abs(target));
        }
      }
    }
  }
  const allowed = absoluteTolerance + relativeTolerance * scale;
  return {
    ok: predictionError <= allowed && factorError <= allowed,
    predictionError,
    factorError,
    allowed,
    order,
    scale,
  };
}
