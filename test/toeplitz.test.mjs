import assert from 'node:assert/strict';
import { test } from 'node:test';

import {
  CalibrationSeries,
  blockLevinson,
  denseHistoryMatrix,
  denseLaggedCovariance,
  selectOrder,
  smallestToeplitzEigenvalue,
  shiftedInertia,
  validateFit,
} from '../src/toeplitz.mjs';
import { normalizeCalibration } from '../src/calibration.mjs';
import {
  choleskyLower,
  matmul,
  solveSymmetricMultiple,
  symmetricEigen,
  transpose,
} from '../src/linalg.mjs';
import { whitenWithFloor } from '../src/frames.mjs';
import { createOperator, diffOperators } from '../src/index.mjs';
import { readScene } from '../src/read-scene.mjs';

const scenePath = new URL('../data/scene.json', import.meta.url);
const variantPath = new URL('../data/variant.json', import.meta.url);

function denseReference(lags, order) {
  const channels = lags[0].length;
  const k = denseHistoryMatrix(lags, order);
  const cRows = denseLaggedCovariance(lags, order);
  const x = solveSymmetricMultiple(k, cRows); // (P C) x C
  const coefficients = Array.from({ length: channels }, (_, target) =>
    x.map((row) => row[target]),
  );
  const covariance = lags[0].map((row, i) =>
    row.map((value, j) => {
      let correction = 0;
      for (let index = 0; index < order * channels; index += 1) {
        correction += coefficients[i][index] * cRows[j][index];
      }
      return value - correction;
    }),
  );
  return { coefficients, covariance };
}

test('块 Levinson 与稠密解在阶 1 到 8 上一致', async () => {
  const scene = await readScene(variantPath);
  for (const raw of scene.calibration) {
    const calibration = normalizeCalibration(raw);
    for (let order = 1; order <= 8; order += 1) {
      const run = blockLevinson(calibration.lags.slice(0, order + 1), order);
      const reference = denseReference(calibration.lags, order);
      for (let target = 0; target < calibration.channels; target += 1) {
        for (let coordinate = 0; coordinate < order * calibration.channels; coordinate += 1) {
          const flat = run.forward.flatMap((block) => block[target]);
          assert.ok(
            Math.abs(flat[coordinate] - reference.coefficients[target][coordinate]) < 1e-9,
            `${calibration.version} 阶 ${order}`,
          );
        }
      }
      for (let i = 0; i < calibration.channels; i += 1) {
        for (let j = 0; j < calibration.channels; j += 1) {
          assert.ok(
            Math.abs(run.sigma[i][j] - reference.covariance[i][j]) < 1e-9,
            `${calibration.version} 阶 ${order} 创新协方差`,
          );
        }
      }
    }
  }
});

test('Levinson 惯量与 K-shift I 的特征计数一致', async () => {
  const scene = await readScene(variantPath);
  for (const raw of scene.calibration) {
    const calibration = normalizeCalibration(raw);
    for (let order = 1; order <= 10; order += 1) {
      const values = symmetricEigen(denseHistoryMatrix(calibration.lags, order)).values;
      for (const fraction of [0.2, 0.55, 0.9, 1.1]) {
        const shift = values[0] * fraction;
        const inertia = shiftedInertia(
          calibration.lags.slice(0, order + 1),
          order,
          shift,
        );
        assert.equal(
          inertia.negativePrefix[order],
          values.filter((value) => value < shift).length,
          `${calibration.version} 阶 ${order} shift ${shift}`,
        );
      }
      const found = smallestToeplitzEigenvalue(calibration.lags, order);
      assert.ok(Math.abs(found - values[0]) <= 1e-7 * Math.max(1, Math.abs(values[0])));
    }
  }
});

test('常规批的阶选择与预期一致并记录否决理由', async () => {
  const scene = await readScene(scenePath);
  const expected = {
    p1: [1, 1],
    p2: [2, 1],
    p3: [1, 0],
  };
  for (const raw of scene.calibration) {
    const calibration = normalizeCalibration(raw);
    scene.fitRequests.forEach((request, requestIndex) => {
      const fit = selectOrder(calibration, request, scene.limits);
      assert.equal(fit.order, expected[calibration.version][requestIndex]);
      assert.equal(fit.ok, true);
      const validation = validateFit(fit, scene.limits);
      assert.equal(validation.ok, true);
      assert.ok(validation.predictionError <= scene.limits.relativeTolerance);
      for (const order of fit.diagnostics.rejectedOrders) {
        assert.ok(fit.diagnostics.orders[order].reasons.length > 0);
      }
    });
  }
  const p1 = normalizeCalibration(scene.calibration[0]);
  const p1Fit = selectOrder(p1, scene.fitRequests[0], scene.limits);
  assert.deepEqual(p1Fit.diagnostics.missingLagOrders[0], { order: 2, lags: [2] });
  const p3 = normalizeCalibration(scene.calibration[2]);
  const p3Fit = selectOrder(p3, scene.fitRequests[1], scene.limits);
  assert.equal(p3Fit.order, 0);
  assert.ok(
    p3Fit.diagnostics.orders[1].reasons.some((reason) => reason.code === 'noise-floor'),
  );
});

test('变体批的高阶最大阶受已交付滞后限制', async () => {
  const scene = await readScene(variantPath);
  const expected = {
    p1: [17, 15],
    p2: [24, 15],
    p3: [0, 0],
  };
  for (const raw of scene.calibration) {
    const calibration = normalizeCalibration(raw);
    scene.fitRequests.forEach((request, requestIndex) => {
      const fit = selectOrder(calibration, request, scene.limits);
      assert.equal(fit.order, expected[calibration.version][requestIndex]);
      assert.ok(fit.memory.residentScalars <= scene.limits.residentScalars);
      assert.equal(fit.whiteningFactor.length, calibration.channels);
      for (let i = 0; i < calibration.channels; i += 1) {
        for (let j = 0; j < calibration.channels; j += 1) {
          const reference = matmul(fit.whiteningFactor, transpose(fit.whiteningFactor));
          assert.ok(
            Math.abs(reference[i][j] - fit.innovationCovariance[i][j]) <=
              scene.limits.absoluteTolerance + scene.limits.relativeTolerance,
          );
        }
      }
    });
  }
  const p1 = normalizeCalibration(scene.calibration[0]);
  const fit = selectOrder(p1, scene.fitRequests[0], scene.limits);
  assert.deepEqual(
    fit.diagnostics.missingLagOrders.map((entry) => entry.order),
    [18, 19, 20, 21, 22, 23, 24],
  );
  const p3 = normalizeCalibration(scene.calibration[2]);
  const p3Fit = selectOrder(p3, scene.fitRequests[0], scene.limits);
  assert.equal(p3Fit.order, 0);
  assert.ok(
    p3Fit.diagnostics.orders.slice(1).every((entry) =>
      entry.reasons.some((reason) => reason.code === 'noise-floor'),
    ),
  );
  assert.ok(
    p3Fit.diagnostics.orders[2].reasons.some((reason) => reason.code === 'stable-floor'),
  );
});

test('非对称交叉滞后不能被忽略', () => {
  // Two channels whose lag-1 block is strongly asymmetric.  Using r[1]^T
  // instead of r[1] would silently produce a different fit.
  const lags = [
    [
      [1, 0.2],
      [0.2, 1],
    ],
    [
      [0.6, 0.4],
      [0.05, 0.3],
    ],
  ];
  const calibration = normalizeCalibration({ version: 'asym', gain: [1, 1], r: lags });
  const request = { maxOrder: 1, noiseFloor: 0.001, stableFloor: 0.001 };
  const fit = selectOrder(calibration, request);
  assert.equal(fit.order, 1);
  const reference = denseReference(lags, 1);
  for (let target = 0; target < 2; target += 1) {
    for (let coordinate = 0; coordinate < 2; coordinate += 1) {
      assert.ok(
        Math.abs(fit.coefficients[target][coordinate] - reference.coefficients[target][coordinate]) <
          1e-12,
      );
    }
  }
  // The fit must use r[1][i][j] for cross terms, not r[1][j][i].
  assert.notEqual(lags[1][0][1], lags[1][1][0]);
  // For order 2 the upper-right block is r[1] and the lower-left block is its
  // transpose; both must carry the asymmetric cross terms in their own slots.
  const k = denseHistoryMatrix(lags, 2);
  // Row block a=1, column block b=2: K[0][1] holds r[1][0][1].
  assert.equal(k[0][3], lags[1][0][1]);
  // Row block a=2, column block b=1 is the transpose: K[3][0] = r[1][0][1].
  assert.equal(k[3][0], lags[1][0][1]);
  assert.equal(k[0][3], k[3][0]);
  // The opposite cross term stays in its own slot and is not overwritten.
  assert.equal(k[1][2], lags[1][1][0]);
  assert.equal(k[2][1], lags[1][1][0]);
  assert.notEqual(lags[1][0][1], lags[1][1][0]);
});

test('未交付滞后不会被填零', () => {
  const withHole = normalizeCalibration({
    version: 'hole',
    gain: [1, 1],
    r: [
      [
        [1, 0.1],
        [0.1, 1],
      ],
      [
        [0.5, 0.2],
        [0.1, 0.4],
      ],
      null,
      [
        [0.1, 0.05],
        [0.02, 0.08],
      ],
    ],
  });
  const fit = selectOrder(withHole, { maxOrder: 3, noiseFloor: 0.001, stableFloor: 0.001 });
  assert.equal(fit.order, 1);
  for (const order of [2, 3]) {
    const entry = fit.diagnostics.orders[order];
    assert.ok(entry.reasons.some((reason) => reason.code === 'missing-lag'));
    assert.ok(entry.missingLags.includes(2));
  }
  // Order 3 must not silently treat lag 2 as zero and use lag 3.
  assert.deepEqual(
    fit.diagnostics.orders[3].missingLags,
    [2, 3],
  );
});

test('多个请求共享同一批滞后而不重复读取', async () => {
  const scene = await readScene(variantPath);
  const calibration = normalizeCalibration(scene.calibration[1]);
  const series = new CalibrationSeries(calibration);
  const first = selectOrder(series, scene.fitRequests[0], scene.limits);
  const readsAfterFirst = series.lagReads;
  const second = selectOrder(series, scene.fitRequests[1], scene.limits);
  assert.equal(first.order, 24);
  assert.equal(second.order, 15);
  // Lag blocks were materialised once when the series was built; a second
  // request with a different floor adds a shifted recursion, not lag reads.
  assert.equal(series.lagReads, readsAfterFirst);
  assert.equal(series.lagReads, calibration.lags.length);
  assert.ok(series.runCreations <= 2 * 2);
});

test('部分观测的创新按同一版协方差条件计算', async () => {
  const scene = await readScene(scenePath);
  const operator = createOperator(scene);
  const frame = operator.frame(6, { version: 'p2', requestIndex: 0 });
  assert.equal(frame.status, 'ok');
  assert.deepEqual(frame.observedChannels, [0, 1]);
  assert.equal(frame.method, 'conditional-masked');
  assert.equal(frame.covarianceVersion, 'p2');
  // History frame 5 channel 0 was missing: only three coordinates remain.
  assert.deepEqual(
    frame.historyCoordinates.map((entry) => `${entry.lag}:${entry.channel}@${entry.version}`),
    ['1:1@p2', '2:0@p2', '2:1@p2'],
  );
  assert.equal(frame.excludedHistory.length, 1);
  assert.equal(frame.excludedHistory[0].reason, 'missing-sample');
  // Conditional variance must be recomputed from the same covariance version;
  // compare against a direct masked solve.
  const calibration = operator.calibration('p2');
  const fit = operator.fitFor('p2', 0);
  const coordinates = frame.historyCoordinates;
  const k = coordinates.map((a) =>
    coordinates.map((b) => {
      const d = b.lag - a.lag;
      const block = d === 0 ? calibration.lags[0] : d > 0 ? calibration.lags[d] : transpose(calibration.lags[-d]);
      return block[a.channel][b.channel];
    }),
  );
  const cRows = [0, 1].map((target) =>
    coordinates.map((entry) => calibration.lags[entry.lag][target][entry.channel]),
  );
  const solved = solveSymmetricMultiple(k, cRows);
  const values = frame.historyValues;
  const prediction = [0, 1].map((target, targetIndex) =>
    coordinates.reduce(
      (sum, _, index) => sum + solved[index][targetIndex] * values[index],
      0,
    ),
  );
  for (let i = 0; i < 2; i += 1) {
    assert.ok(Math.abs(prediction[i] - frame.prediction[i]) < 1e-10);
  }
  const factor = choleskyLower(frame.conditionalCovariance);
  assert.ok(factor);
  assert.equal(frame.order, fit.order);
});

test('跨版本的原始历史按各自 gain 重新缩放', async () => {
  const scene = await readScene(scenePath);
  const operator = createOperator(scene);
  // Frame 4 opens the p2 block; its two history frames were recorded under p1.
  const frame = operator.frame(4, { version: 'p2', requestIndex: 0 });
  assert.equal(frame.status, 'ok');
  assert.equal(frame.covarianceVersion, 'p2');
  assert.equal(frame.order, 2);
  assert.equal(frame.historyCoordinates.length, 3);
  for (const coordinate of frame.historyCoordinates) {
    assert.equal(coordinate.version, 'p1');
    assert.equal(coordinate.gain, 1);
  }
  // Frame 3 has channel 1 missing, so 3 of the 4 order-2 coordinates remain.
  assert.deepEqual(
    frame.historyCoordinates.map((entry) => `${entry.lag}:${entry.channel}`),
    ['1:0', '2:0', '2:1'],
  );
  assert.ok(Math.abs(frame.historyValues[0] - 0.14) < 1e-12);
  // The target itself is scaled with p2's gain.
  assert.equal(frame.scaledSample[0], 0.28 * 0.5);
  assert.equal(frame.scaledSample[1], 0.2 * 2);
  // p1's standardised intermediates are never reused: the p2 frame gets p2's
  // covariance for its conditional innovation.
  assert.equal(frame.covarianceVersion, 'p2');
});

test('回放固定标定版本并跳过别版帧', async () => {
  const scene = await readScene(scenePath);
  const operator = createOperator(scene);
  const [first, second] = operator.replayAll();
  assert.equal(first.version, 'p1');
  assert.deepEqual(first.computedFrames, [2, 3]);
  assert.deepEqual(
    first.skippedFrames.map((entry) => entry.status),
    ['version-mismatch', 'version-mismatch'],
  );
  assert.equal(second.version, 'p3');
  assert.deepEqual(second.computedFrames, [8, 9]);
  assert.deepEqual(second.frames[0].observedChannels, []);
});

test('请求通道顺序决定白化因子与输出顺序', async () => {
  const scene = await readScene(scenePath);
  const operator = createOperator(scene);
  const natural = operator.frame(1, { version: 'p1', channels: [0, 1] });
  const reversed = operator.frame(1, { version: 'p1', channels: [1, 0] });
  assert.deepEqual(natural.observedChannels, [0, 1]);
  assert.deepEqual(reversed.observedChannels, [1, 0]);
  // Cholesky whitening is sequential, so the individual scores change with the
  // requested order; the Mahalanobis norm is invariant.
  const norm = (values) => values.reduce((sum, value) => sum + value * value, 0);
  assert.ok(Math.abs(norm(natural.whitened) - norm(reversed.whitened)) < 1e-10);
  assert.ok(
    Math.abs(Math.abs(natural.whitened[0]) - Math.abs(reversed.whitened[1])) > 1e-9,
  );
  // The first requested direction always divides by sqrt(diagonal variance).
  assert.ok(
    Math.abs(natural.whitened[0] - natural.residual[0] / Math.sqrt(natural.conditionalCovariance[0][0])) <
      1e-12,
  );
});

test('低于噪声底线的方向留空而不是极端分数', () => {
  // A covariance whose second conditional variance is tiny.
  const covariance = [
    [1, 0.999],
    [0.999, 1],
  ];
  const residual = [0.1, 0.1001];
  const whitening = whitenWithFloor(covariance, residual, 0.01);
  assert.ok(whitening.directionVariances[1] < 0.01);
  assert.equal(whitening.values[1], null);
  assert.notEqual(whitening.values[0], null);
  assert.equal(whitening.validFeature, false);
  assert.equal(whitening.directions[1].available, false);
  assert.equal(whitening.directions[1].variance !== null, true);
});

test('两个交换批的差异报告指出改变的滞后与阶数', async () => {
  const before = createOperator(await readScene(scenePath));
  const after = createOperator(await readScene(variantPath));
  const changes = diffOperators(before, after);
  const p1 = changes.find((entry) => entry.version === 'p1');
  assert.ok(p1.lagChanges.some((change) => change.lag === 1 && change.change === 'value'));
  assert.ok(
    p1.requests.every((request) => request.beforeOrder !== request.afterOrder),
  );
  const p3 = changes.find((entry) => entry.version === 'p3');
  assert.ok(p3.requests[1].afterOrder === 0);
});
