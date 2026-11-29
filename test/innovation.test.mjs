import assert from 'node:assert/strict';
import { test } from 'node:test';

import { normalizeCalibration } from '../src/calibration.mjs';
import {
  CalibrationSeries,
  blockLevinson,
  denseHistoryMatrix,
  denseLaggedCovariance,
  selectOrder,
} from '../src/toeplitz.mjs';
import { solveSymmetricMultiple, transpose } from '../src/linalg.mjs';
import { whitenWithFloor } from '../src/frames.mjs';
import { createOperator } from '../src/index.mjs';
import { readScene } from '../src/read-scene.mjs';

const scenePath = new URL('../data/scene.json', import.meta.url);
const variantPath = new URL('../data/variant.json', import.meta.url);

function denseConditional(lags, coordinates, observed) {
  const channels = lags[0].length;
  const k = coordinates.map((a) =>
    coordinates.map((b) => {
      const d = b.lag - a.lag;
      const block =
        d === 0
          ? lags[0]
          : d > 0
            ? lags[d]
            : transpose(lags[-d]);
      return block[a.channel][b.channel];
    }),
  );
  const cRows = observed.map((target) =>
    coordinates.map((coordinate) => lags[coordinate.lag][target][coordinate.channel]),
  );
  const coefficient = solveSymmetricMultiple(k, cRows);
  if (!coefficient) return null;
  const covariance = observed.map((i) =>
    observed.map((j) => {
      let value = lags[0][i][j];
      for (let index = 0; index < coordinates.length; index += 1) {
        value -=
          coefficient[index][observed.indexOf(i)] *
          lags[coordinates[index].lag][j][coordinates[index].channel];
      }
      return value;
    }),
  );
  return { coefficient, covariance };
}

test('无历史时条件创新退化为 r[0] 下的观测', async () => {
  const scene = await readScene(variantPath);
  const operator = createOperator(scene);
  const frame = operator.frame(0, { version: 'p1', requestIndex: 0 });
  assert.equal(frame.status, 'ok');
  assert.deepEqual(frame.observedChannels, [0]);
  assert.equal(frame.method, 'no-usable-history');
  assert.deepEqual(frame.historyCoordinates, []);
  assert.deepEqual(frame.prediction, [0]);
  assert.deepEqual(frame.conditionalCovariance, [[1]]);
  assert.deepEqual(frame.whitened, [0]);
  assert.equal(frame.validFeature, true);
});

test('条件预测与稠密主子矩阵解逐步一致', async () => {
  const scene = await readScene(variantPath);
  const operator = createOperator(scene);
  for (const [version, index] of [
    ['p1', 1],
    ['p1', 12],
    ['p2', 40],
  ]) {
    const frame = operator.frame(index, { version, requestIndex: 0 });
    assert.equal(frame.status, 'ok');
    const calibration = operator.calibration(version);
    const reference = denseConditional(
      calibration.lags,
      frame.historyCoordinates,
      frame.observedChannels,
    );
    assert.ok(reference);
    for (let i = 0; i < frame.observedChannels.length; i += 1) {
      for (let j = 0; j < frame.observedChannels.length; j += 1) {
        assert.ok(
          Math.abs(reference.covariance[i][j] - frame.conditionalCovariance[i][j]) < 1e-9,
          `${version} 帧 ${index}`,
        );
      }
    }
    const predicted = frame.observedChannels.map((_, target) =>
      frame.historyCoordinates.reduce(
        (sum, __, coordinate) =>
          sum + reference.coefficient[coordinate][target] * frame.historyValues[coordinate],
        0,
      ),
    );
    for (let i = 0; i < predicted.length; i += 1) {
      assert.ok(Math.abs(predicted[i] - frame.prediction[i]) < 1e-9);
    }
  }
});

test('缺测使条件方差降到噪声底线以下时标记为不可用特征', () => {
  // Strongly correlated observations; conditioning on one nearly determines
  // the other, so a second direction can fall under a stricter floor.
  const covariance = [
    [1, 0.9999],
    [0.9999, 1],
  ];
  const strict = whitenWithFloor(covariance, [1, 0.9999], 0.01);
  assert.equal(strict.validFeature, false);
  assert.equal(strict.values[1], null);
  assert.equal(strict.directions[1].belowFloor, true);
  const lenient = whitenWithFloor(covariance, [1, 0.9999], 1e-8);
  assert.equal(lenient.validFeature, true);
  assert.notEqual(lenient.values[1], null);
});

test('块 Levinson 在不含交付缺口的阶上失败', () => {
  const hole = normalizeCalibration({
    version: 'gap',
    gain: [1, 1],
    r: [
      [
        [1, 0.1],
        [0.1, 1],
      ],
      [
        [0.4, 0.1],
        [0.1, 0.3],
      ],
      null,
    ],
  });
  const series = new CalibrationSeries(hole);
  assert.equal(series.usableOrder, 1);
  const fit = selectOrder(series, { maxOrder: 2, noiseFloor: 0.001, stableFloor: 0.001 });
  assert.equal(fit.order, 1);
  assert.deepEqual(fit.diagnostics.orders[2].missingLags, [2]);
  assert.equal(fit.diagnostics.orders[2].eligible, false);
});

test('回放固定版本的协方差版本与历史坐标可追溯', async () => {
  const scene = await readScene(scenePath);
  const operator = createOperator(scene);
  const replay = operator.replay({ window: [6, 10], channels: [1], version: 'p3' }, 0);
  assert.equal(replay.covarianceVersion, 'p3');
  for (const frame of replay.frames) {
    if (frame.status !== 'ok') continue;
    assert.equal(frame.provenance.covarianceVersion, 'p3');
    assert.equal(frame.provenance.frameVersion, frame.sampleVersion);
    // History may come from a neighbouring version; it is rescaled with that
    // version's own gain but the covariance stays pinned to p3.
    for (const coordinate of frame.provenance.historyCoordinates) {
      assert.ok(['p2', 'p3'].includes(coordinate.version));
      assert.equal(
        coordinate.gain,
        operator.calibration(coordinate.version).gain[coordinate.channel],
      );
    }
  }
  assert.deepEqual(replay.skippedFrames, [
    { index: 6, status: 'version-mismatch' },
    { index: 7, status: 'version-mismatch' },
  ]);
});

test('每个选中阶都满足内存限额，稠密方阵从未在拟合路径中构造', async () => {
  const scene = await readScene(variantPath);
  const operator = createOperator(scene);
  const limit = scene.limits.residentScalars;
  for (const { version, requestIndex, fit } of operator.fitAll()) {
    assert.ok(fit.memory.residentScalars <= limit, `${version}#${requestIndex}`);
    assert.equal(fit.limits.withinResidentLimit, true);
    assert.ok(fit.memory.denseOrderChannelSquare > 0 || fit.order === 0);
    // Lag reads happen once per calibration, not per request.
    assert.equal(operator.seriesFor(version).lagReads, fit.lagBlocksRead);
  }
});

test('白化因子为下三角且复原联合创新协方差', async () => {
  const scene = await readScene(variantPath);
  const operator = createOperator(scene);
  const fit = operator.fitFor('p2', 0);
  const factor = fit.whiteningFactor;
  assert.equal(factor.length, fit.channels);
  for (let i = 0; i < factor.length; i += 1) {
    for (let j = i + 1; j < factor.length; j += 1) {
      assert.equal(factor[i][j], 0);
    }
  }
  const restored = factor.map((row) =>
    factor.map((_, j) => row.reduce((sum, value, k) => sum + value * factor[j][k], 0)),
  );
  for (let i = 0; i < fit.channels; i += 1) {
    for (let j = 0; j < fit.channels; j += 1) {
      assert.ok(Math.abs(restored[i][j] - fit.innovationCovariance[i][j]) < 1e-12);
    }
  }
});

test('非正定的高阶被明确否决', () => {
  // r[0] is fine but a lag block makes K indefinite at order 2.
  const lags = [
    [
      [1, 0],
      [0, 1],
    ],
    [
      [0.9, 0],
      [0, 0.9],
    ],
    [
      [1, 0],
      [0, 1],
    ],
  ];
  const calibration = normalizeCalibration({ version: 'indef', gain: [1, 1], r: lags });
  const fit = selectOrder(calibration, { maxOrder: 2, noiseFloor: 0, stableFloor: 0 });
  assert.ok(fit.order !== null);
  const order2 = fit.diagnostics.orders[2];
  assert.ok(
    order2.reasons.some((reason) => reason.code === 'not-positive-definite'),
    JSON.stringify(order2.reasons),
  );
});

test('稠密参考矩阵只用于验证且带转置块', () => {
  const lags = [
    [
      [1, 0.1],
      [0.1, 1],
    ],
    [
      [0.5, 0.2],
      [0.05, 0.4],
    ],
  ];
  const k = denseHistoryMatrix(lags, 2);
  assert.equal(k.length, 4);
  // K[0][3] = r[1][0][1], K[3][0] = r[1][0][1] (symmetric).
  assert.equal(k[0][3], 0.2);
  assert.equal(k[3][0], 0.2);
  assert.equal(k[1][2], 0.05);
  const c = denseLaggedCovariance(lags, 1);
  assert.deepEqual(c, [
    [0.5, 0.2],
    [0.05, 0.4],
  ]);
});
