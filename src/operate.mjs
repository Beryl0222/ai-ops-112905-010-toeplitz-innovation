/**
 * Diagnostics-friendly CLI.
 *
 * Usage:
 *   node src/operate.mjs <scene.json> [--request N] [--version V] [--json]
 *
 * Prints the selected order and the per-order rejection reasons for every
 * calibration / request pair, then a compact list of computable frames and
 * replay outcomes.
 */

import { readScene } from './read-scene.mjs';
import { createOperator } from './index.mjs';

function parseArgs(argv) {
  const options = { file: null, requestIndex: null, version: null, json: false };
  for (let i = 0; i < argv.length; i += 1) {
    const value = argv[i];
    if (value === '--json') options.json = true;
    else if (value === '--request') options.requestIndex = Number(argv[++i]);
    else if (value === '--version') options.version = argv[++i];
    else if (!options.file) options.file = value;
    else throw new Error(`无法识别的参数：${value}`);
  }
  return options;
}

function summarize(fit) {
  return {
    order: fit.order,
    selectedOrder: fit.selectedOrder,
    minStableEigenvalue: fit.minStableEigenvalue,
    minInnovationEigenvalue: fit.minInnovationEigenvalue,
    rejected: fit.diagnostics.rejectedOrders,
    reasons: Object.fromEntries(
      fit.diagnostics.orders.map((entry) => [
        entry.order,
        entry.reasons.map((reason) => reason.code),
      ]),
    ),
    missingLagOrders: fit.diagnostics.missingLagOrders,
    stabilityRejectedOrders: fit.diagnostics.stabilityRejectedOrders,
    noiseRejectedOrders: fit.diagnostics.noiseRejectedOrders,
    memory: fit.memory,
    whiteningFactor: fit.whiteningFactor,
    innovationCovariance: fit.innovationCovariance,
    coefficients: fit.coefficients,
  };
}

process.stdout.on('error', (error) => {
  if (error.code === 'EPIPE') process.exit(0);
  throw error;
});

const options = parseArgs(process.argv.slice(2));
if (!options.file) {
  process.stderr.write('请给出交换资料路径，例如 node src/operate.mjs data/scene.json\n');
  process.exitCode = 2;
} else {
  const scene = await readScene(options.file);
  const operator = createOperator(scene);
  const versions =
    options.version === null
      ? [...operator.calibrations.keys()]
      : [options.version];
  const report = { file: options.file, versions: {} };
  for (const version of versions) {
    const calibration = operator.calibration(version);
    const requests = operator.fitRequests
      .map((request, requestIndex) => ({ request, requestIndex }))
      .filter(
        ({ requestIndex }) =>
          options.requestIndex === null || requestIndex === options.requestIndex,
      );
    const fits = requests.map(({ request, requestIndex }) => ({
      requestIndex,
      ...summarize(operator.fit(version, request)),
    }));
    const replays = operator.replays
      .filter((descriptor) => String(descriptor.version) === version)
      .map((descriptor) => {
        const result = operator.replay(
          descriptor,
          options.requestIndex ?? 0,
        );
        return {
          window: result.window,
          channels: result.requestedChannels,
          computed: result.computedFrames,
          skipped: result.skippedFrames,
        };
      });
    report.versions[version] = {
      channels: calibration.channels,
      gain: calibration.gain,
      deliveredLags: calibration.lags.filter((lag) => lag !== null).length - 1,
      firstHole: calibration.firstHole,
      fits,
      replays,
    };
  }
  if (options.json) {
    process.stdout.write(JSON.stringify(report, null, 2) + '\n');
  } else {
    for (const [version, entry] of Object.entries(report.versions)) {
      process.stdout.write(
        `${version}: 通道 ${entry.channels}，已交付到 lag ${entry.deliveredLags}\n`,
      );
      for (const fit of entry.fits) {
        process.stdout.write(
          `  请求 ${fit.requestIndex}: 选中阶 ${fit.order}；否决 ${JSON.stringify(fit.rejected)}\n`,
        );
        for (const [order, reasons] of Object.entries(fit.reasons)) {
          if (reasons.length) process.stdout.write(`    阶 ${order}: ${reasons.join(',')}\n`);
        }
      }
      for (const replay of entry.replays) {
        process.stdout.write(
          `  回放 ${JSON.stringify(replay.window)} 通道 ${JSON.stringify(replay.channels)}：可算 ${JSON.stringify(replay.computed)}\n`,
        );
      }
    }
  }
}
