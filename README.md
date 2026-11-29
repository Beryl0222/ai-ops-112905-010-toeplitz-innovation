# 多传感器块 Toeplitz 预测的稳定阶数和创新续流

交换资料和读取程序可在 Node.js 22.23.4 下离线使用。数据均为合成输入，常规交换批位于 `data/scene.json`，变体批位于 `data/variant.json`。这两个文件采用同一份[交换约定](exchange.md)。

使用 `npm ci --offline --ignore-scripts` 恢复锁定的依赖清单。`npm run inspect` 打印常规批各资料段的类型与规模，也可把文件路径传给 `node src/inspect.mjs data/variant.json`。`npm test` 检查资料的读取、阶选择、条件创新和白化结果。`readScene(file)` 是供其他 Node.js 程序使用的 JSON 读取入口。

## 供采集进程使用的算子

```js
import { readScene } from './src/read-scene.mjs';
import { createOperator } from './src/index.mjs';

const scene = await readScene('data/scene.json');
const operator = createOperator(scene);

// 每个拟合请求独立选择阶数；结果按标定版本缓存。
for (const { version, requestIndex, fit } of operator.fitAll()) {
  console.log(version, requestIndex, fit.order, fit.minStableEigenvalue, fit.minInnovationEigenvalue);
}

// 某一帧在请求通道顺序下的条件创新。
const frame = operator.frame(6, { version: 'p2', requestIndex: 0, channels: [1, 0] });
frame.observedChannels;      // [1, 0]
frame.residual;              // 实测减预测，按请求顺序
frame.conditionalCovariance; // 同一版标的下的条件协方差
frame.whitened;              // Cholesky 解出的分向分数；不可用的方向为 null
frame.validFeature;          // 条件方差未因缺测降到阈值以下
frame.provenance;            // 协方差版本、历史帧坐标与通道

// 已领取窗口的明确回放：始终用窗口登记的标定版本。
const [first, second] = operator.replayAll();

// 新滞后来到时，比较两批资料改变了哪些阶与哪些帧。
import { diffOperators } from './src/index.mjs';
const changes = diffOperators(oldOperator, newOperator);
```

`selectOrder(series, request)` 从 `maxOrder` 向下寻找第一个同时满足以下条件的阶：

* 1..P 的滞后全部交付，`null` 不会被当作 0（`missing-lag`）；
* 完整块 Toeplitz `K` 正定且最小特征值不低于 `stableFloor`（`not-positive-definite` / `stable-floor`）；
* 联合创新协方差 `r[0] - B C^T` 的最小特征值不低于 `noiseFloor`（`noise-floor`）。

诊断里 `diagnostics.orders[i].reasons` 给出每个未选阶的否决码；`missing-lag` 还列出具体缺口。

## 内存与重复读取

拟合只保留通道×通道的滞后块和 `P·C²` 个系数，不构造 `P·C × P·C` 的稠密矩阵。块 Levinson 递推一次产生各阶的误差协方差，并用其惯性给出 `K - stableFloor·I` 的负特征计数，因此稳定性判定与最终求解共享同一遍递推。`CalibrationSeries` 在建立时只读取一次滞后块；不同最大阶数、不同 `stableFloor` 的请求与窗口都复用同一批块，不会重读。

## 缺测、跨版本与白化

在线流的样本按所在标定版本的 `gain` 换算到物理量纲。历史缺测时，使用当前拟合版本的 `K` 与 `C` 的对应行列求条件预测；条件协方差也由同一版本算出，缺测可能使某帧的创新方差低于 `noiseFloor`，此时 `validFeature` 为 `false`。回放固定使用窗口登记的版本，不会把另一版已标准化的中间量拼进来；邻版帧只用其原始样本按各自 `gain` 重新缩放。白化按请求通道顺序做 Cholesky；分向方差低于 `noiseFloor` 的方向写 `null`，不会产生极端分数。

## 入口一览

| 入口 | 作用 |
| --- | --- |
| `src/predictor.mjs` | 采集进程按需选用的公开汇总入口 |
| `src/index.mjs` `createOperator(scene)` | 一批资料只规范化一次；按版本、按请求缓存阶选择结果 |
| `src/toeplitz.mjs` `selectOrder(series, request)` | 块 Toeplitz 阶选择、系数、联合创新协方差与 Cholesky 因子 |
| `src/toeplitz.mjs` `CalibrationSeries` | 共享滞后块与增量 Levinson 递推，供多个请求和窗口复用 |
| `src/frames.mjs` `frameInnovation` | 部分观测的条件创新、条件协方差与按方向白化 |
| `src/frames.mjs` `replayWindow` | 固定登记版本的窗口回放 |
| `src/index.mjs` `diffOperators` / `auditFrame` | 新滞后带来的阶数与帧可算性变化，以及旧异常的版本追踪 |
| `src/operate.mjs` | 命令行诊断：各阶否决理由、可算帧和回放结果 |

`node src/operate.mjs data/variant.json --version p3 --request 0 --json` 可直接得到机器可读诊断。
