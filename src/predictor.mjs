/**
 * Public barrel for acquisition processes.
 *
 * Kept as a separate path so callers can import one file regardless of which
 * internal module owns a given piece of the operator.
 */

export {
  ToeplitzOperator,
  createOperator,
  diffOperators,
  auditFrame,
} from './index.mjs';

export {
  normalizeCalibration,
  normalizeCalibrations,
} from './calibration.mjs';

export {
  CalibrationSeries,
  blockLevinson,
  denseHistoryMatrix,
  denseLaggedCovariance,
  missingLagsForOrder,
  selectOrder,
  shiftedInertia,
  smallestToeplitzEigenvalue,
  toeplitzBlock,
  validateFit,
} from './toeplitz.mjs';

export {
  buildTimeline,
  frameInnovation,
  maskedToeplitzProduct,
  replayWindow,
  solveMaskedToeplitz,
  whitenWithFloor,
} from './frames.mjs';

export { readScene } from './read-scene.mjs';
