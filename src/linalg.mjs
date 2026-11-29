/**
 * Small dense linear-algebra helpers.
 *
 * The block predictor only ever holds C x C blocks (C = channel count) and
 * P*C*C coefficients.  These helpers are the only place where a dense matrix
 * is formed, and they are used for the small blocks plus the per-frame
 * principal submatrix needed when history channels are missing.
 */

export function transpose(a) {
  if (a.length === 0) return [];
  return a[0].map((_, j) => a.map((row) => row[j]));
}

export function matmul(a, b) {
  if (a.length === 0 || b.length === 0) return [];
  const columns = b[0].length;
  return a.map((row) =>
    Array.from({ length: columns }, (_, j) => {
      let sum = 0;
      for (let k = 0; k < row.length; k += 1) sum += row[k] * b[k][j];
      return sum;
    }),
  );
}

export function subtract(a, b) {
  return a.map((row, i) => row.map((value, j) => value - b[i][j]));
}

export function add(a, b) {
  return a.map((row, i) => row.map((value, j) => value + b[i][j]));
}

export function scale(a, factor) {
  return a.map((row) => row.map((value) => value * factor));
}

export function identity(n) {
  return Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)),
  );
}

export function maxAbs(a) {
  let out = 0;
  for (const row of a) for (const value of row) out = Math.max(out, Math.abs(value));
  return out;
}

export function symmetrize(a) {
  const n = a.length;
  const out = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i += 1) {
    for (let j = i; j < n; j += 1) {
      const value = 0.5 * (a[i][j] + a[j][i]);
      out[i][j] = value;
      out[j][i] = value;
    }
  }
  return out;
}

/** Invert a small square matrix with partial pivoting.  Returns null if singular. */
export function invert(a) {
  const n = a.length;
  if (n === 0) return [];
  const m = a.map((row, i) => [
    ...row,
    ...Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)),
  ]);
  const tolerance = 1e-14 * Math.max(1, maxAbs(a));
  for (let column = 0; column < n; column += 1) {
    let pivot = column;
    for (let row = column + 1; row < n; row += 1) {
      if (Math.abs(m[row][column]) > Math.abs(m[pivot][column])) pivot = row;
    }
    if (Math.abs(m[pivot][column]) <= tolerance) return null;
    if (pivot !== column) [m[column], m[pivot]] = [m[pivot], m[column]];
    const divisor = m[column][column];
    for (let k = column; k < 2 * n; k += 1) m[column][k] /= divisor;
    for (let row = 0; row < n; row += 1) {
      if (row === column) continue;
      const factor = m[row][column];
      if (factor === 0) continue;
      for (let k = column; k < 2 * n; k += 1) m[row][k] -= factor * m[column][k];
    }
  }
  return m.map((row) => row.slice(n));
}

/**
 * Solve K X = C^T for a symmetric positive (semi)definite K.
 * Crows is the C x n matrix C from the exchange convention.  The returned
 * matrix has shape n x C and row i holds the coefficients multiplying history
 * coordinate i for each target channel.
 */
export function solveSymmetricMultiple(k, crows) {
  const n = k.length;
  const targets = crows.length;
  if (n === 0) return [];
  if (targets === 0) return [];
  const augmented = k.map((row, i) => [
    ...row,
    ...Array.from({ length: targets }, (_, j) => crows[j][i]),
  ]);
  const tolerance = 1e-13 * Math.max(1, maxAbs(k));
  for (let column = 0; column < n; column += 1) {
    let pivot = column;
    for (let row = column + 1; row < n; row += 1) {
      if (Math.abs(augmented[row][column]) > Math.abs(augmented[pivot][column])) {
        pivot = row;
      }
    }
    if (Math.abs(augmented[pivot][column]) <= tolerance) return null;
    if (pivot !== column) {
      [augmented[column], augmented[pivot]] = [augmented[pivot], augmented[column]];
    }
    const divisor = augmented[column][column];
    for (let j = column; j < n + targets; j += 1) augmented[column][j] /= divisor;
    for (let row = 0; row < n; row += 1) {
      if (row === column) continue;
      const factor = augmented[row][column];
      if (factor === 0) continue;
      for (let j = column; j < n + targets; j += 1) {
        augmented[row][j] -= factor * augmented[column][j];
      }
    }
  }
  return Array.from({ length: n }, (_, i) => augmented[i].slice(n));
}

/** Lower Cholesky factor of a symmetric matrix, or null if it is not PD. */
export function choleskyLower(a) {
  const n = a.length;
  if (n === 0) return [];
  const sym = symmetrize(a);
  const l = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i += 1) {
    for (let j = 0; j <= i; j += 1) {
      let sum = sym[i][j];
      for (let k = 0; k < j; k += 1) sum -= l[i][k] * l[j][k];
      if (i === j) {
        if (!(sum > 0)) return null;
        l[i][j] = Math.sqrt(sum);
      } else {
        l[i][j] = sum / l[j][j];
      }
    }
  }
  return l;
}

/** Solve L x = b for a lower triangular L. */
export function solveLower(l, b) {
  const n = l.length;
  const x = new Array(n).fill(0);
  for (let i = 0; i < n; i += 1) {
    let value = b[i];
    for (let k = 0; k < i; k += 1) value -= l[i][k] * x[k];
    if (l[i][i] === 0) return null;
    x[i] = value / l[i][i];
  }
  return x;
}

/**
 * Symmetric eigendecomposition by cyclic Jacobi rotations.
 * Returns eigenvalues in ascending order and eigenvectors as columns.
 */
export function symmetricEigen(a) {
  const n = a.length;
  if (n === 0) return { values: [], vectors: [] };
  const matrix = symmetrize(a);
  const vectors = identity(n);
  const scaleValue = Math.max(1, maxAbs(matrix));
  for (let sweep = 0; sweep < 100; sweep += 1) {
    let off = 0;
    for (let p = 0; p < n; p += 1) {
      for (let q = p + 1; q < n; q += 1) off += matrix[p][q] * matrix[p][q];
    }
    if (Math.sqrt(off) <= 1e-14 * scaleValue) break;
    for (let p = 0; p < n; p += 1) {
      for (let q = p + 1; q < n; q += 1) {
        const apq = matrix[p][q];
        if (Math.abs(apq) <= 1e-18 * scaleValue) continue;
        const theta = (matrix[q][q] - matrix[p][p]) / (2 * apq);
        const sign = theta >= 0 ? 1 : -1;
        const t = sign / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < n; k += 1) {
          const x = matrix[k][p];
          const y = matrix[k][q];
          matrix[k][p] = c * x - s * y;
          matrix[k][q] = s * x + c * y;
        }
        for (let k = 0; k < n; k += 1) {
          const x = matrix[p][k];
          const y = matrix[q][k];
          matrix[p][k] = c * x - s * y;
          matrix[q][k] = s * x + c * y;
        }
        for (let k = 0; k < n; k += 1) {
          const x = vectors[k][p];
          const y = vectors[k][q];
          vectors[k][p] = c * x - s * y;
          vectors[k][q] = s * x + c * y;
        }
      }
    }
  }
  const order = Array.from({ length: n }, (_, i) => i).sort(
    (i, j) => matrix[i][i] - matrix[j][j],
  );
  return {
    values: order.map((i) => matrix[i][i]),
    vectors: order.map((i) => vectors.map((row) => row[i])),
  };
}

export function minEigenvalue(a) {
  const { values } = symmetricEigen(a);
  return values.length === 0 ? Infinity : values[0];
}

export function frobeniusNorm(a) {
  let sum = 0;
  for (const row of a) for (const value of row) sum += value * value;
  return Math.sqrt(sum);
}
