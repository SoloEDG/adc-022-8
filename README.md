# 可审计差分隐私训练执行台 · adc-022

Python 3.9.6 + NumPy 2.0.2，CPU，多进程真实 spawn。工程把 DP-SGD 的
抽样、逐样本梯度、跨参数裁剪、噪声、优化器提交和隐私账本拆成显式阶段，
并提供可独立对照的参考实现。

```sh
make check     # 编译检查 + unittest（含真实 2 进程）
make demo      # 8 步训练、保存检查点并审计
make bench     # 同语义负载基准（JSON）
```

```sh
python3 -m dptrain train --steps 8 --batch 64 --workers 1 --chunks 0 \
    --sigma 0.1 --clip 1.0 --lr 0.5 --seed 7 --save /tmp/dp.npz
python3 -m dptrain audit --checkpoint /tmp/dp.npz --delta 1e-5
python3 -m dptrain epsilon --q 0.125 --sigma 0.1 --steps 8 --delta 1e-5
python3 -m dptrain calibrate --epsilon 2.0 --delta 1e-5 \
    --rates "0.1,0.2:1,0.15,0.3" --sigma-max 20
```

## 噪声乘子校准（calibrate）

`calibrate` 从目标 `(epsilon, delta)` 和**逐步包含率计划**反推满足目标的
**最小**噪声乘子，而不是手工试填。每个计划项是 `q` 或 `(q, failed)`：
失败步同样发生了发布，按引擎的 `charge` 语义与提交步等额入账，只在报告里
单独计数；`q=0` 的步不发布任何信息。计划也可经 `--rates-file` 传 JSON
（列表或 `{"rates": [...]}`）。

校准在整数阶 RDP（默认阶 2–64）上对异质计划逐阶组合，再做标准
RDP→(ε,δ) 转换；对 σ 单调二分求根，并在返回前对目标重新验证。不可达时
**显式失败**（`CalibrationError`，CLI 退出码 2，stderr 输出 `{"ok": false,
...}`，绝不返回截断到上限的近似值），包括：

- 计划为空或全部 `q=0`（最小乘子无定义）；
- 目标不超过无限噪声下的转换下限 `min_alpha log(1/δ)/(α-1)`；
- 在业务上限（默认 `--sigma-max 20`）处的 ε 仍超过目标。

成功时返回乘子、校准后实际 ε、与目标的差距、成功/失败步数等；实际 ε 保证
不超过目标。库接口为 `dptrain.calibrate.calibrate_sigma`，反复校准时可用
`build_plan_engine` 预构建计划相关的 RDP 表，只付一次建表成本。

```sh
python3 benchmarks/accept_calibration.py   # 5 组计划的完整验收探针
```

探针覆盖固定、上升、下降、稀疏、含失败步 5 组计划，与独立标量参照和
Decimal 高精度参照对照（乘子相对误差 ≤ 1e-4、ε 差距 ≤ 1e-6），并核验
不可达目标全部抛出失败、中位耗时与峰值内存预算。

## 训练语义

每个逻辑步是一单位隐私消耗。步内每条记录有一个显式身份
`(step, epoch, local_step, record, slot)`；物理微批只改变执行切分，不改变
样本集合与身份。当前采样器是“打乱后切批”的固定批采样，最后一批可能偏短。

逐样本梯度是固定布局的 float64 向量（权重矩阵按行展开，再接偏置）。跨参数
范数取整个向量的 L2 范数，裁剪系数为 `min(1, C/||g||)`，逻辑步贡献为被裁剪
样本梯度的均值。噪声按 `(seed, key)` 地址生成，同一 key 的同一参数位置在任意
分片布局下取值相同。

账户按 Poisson 采样高斯机制的整数阶 RDP 计算，`epsilon` 取各阶
`rho*steps + log(1/delta)/(alpha-1)` 的最小值；`epsilon` 是已记账步数的函数。

## 模块与所有权

| 模块 | 职责 | 状态 |
|---|---|---|
| `plan` | 逻辑步样本集合与身份 | 采样游标/epoch |
| `grads` | 线性模型前向、逐样本反向 | 参数只读 |
| `norms` | 跨参数范数与裁剪系数 | 无 |
| `clip` | 裁剪、物理微批累积 | 逻辑步暂存 |
| `noise` | 按地址生成噪声 | 无（由 key 决定） |
| `merge` | 跨进程贡献汇合 | 步骤版本 |
| `commit` | 动量与参数更新 | 模型版本 |
| `account` | RDP 入账与报告 | 账本 |
| `calibrate` | 从 (ε,δ) 目标反推最小噪声乘子 | 校准器 |
| `state` | 检查点持久化 | 快照版本 |

各模块只通过公开函数/不可变消息交接，CLI 与测试是调用方。真实 2 进程路径
由 `--workers 2`（数据并行）或 `--mode shard --workers 2`（参数分片）触发。

## 数据与数值

合成数据由固定教师模型生成，不含现实个人数据。所有数值为 float64；参考实现
用中心差分和 Decimal 高精度 RDP 独立复算。多进程汇合的浮点求和允许末位差异，
测试以显式误差上界对照。

源码原创，MIT 许可。

## 真实多进程引擎（v2 重建中）

`dptrain/process_engine.py` 提供第二套执行路径：每个 worker 是独立进程，
通过管道持有自己的参数分片与优化器状态；一个逻辑步分两阶段（局部平方范数
收集、prepare/publish 两阶段提交），消息带步骤版本，协调者可淘汰陈旧回复、
在 worker 被杀后从最后已提交状态重启整组。检查点 v2 保存完整参数/动量/分片
与采样状态。

```sh
python3 -m dptrain train-ipc --steps 8 --batch 64 --workers 3 --beta 0.9 \
    --sigma 0.1 --clip 1.0 --seed 7
python3 -m dptrain train-ipc --steps 4 --workers 2 --kill-at 2 0   # 注入 worker 崩溃
```

该路径正处于重建期：它是后续 12 题的冻结基线候选，尚未冻结；旧的单进程
`train` 路径保留用于对照与回归。
