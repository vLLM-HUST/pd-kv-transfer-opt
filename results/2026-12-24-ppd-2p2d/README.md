# 1 Gbps 下，D 能用多少计算换回跨域 KV 传输？

| 同一批 200 条 SWE 续轮 | 输出 token | 含排空时长 | token/s | 比 PD | 平均首字 | 平均 TPOT | 出字间隔 P99 |
|---|---:|---:|---:|---:|---:|---:|---:|
| PD | 11,680 | 257.79 s | 45.31 | 基准 | 32.47 s | 20.56 ms | 41.96 ms |
| Static PPD | 11,680 | 112.62 s | 103.72 | +128.9% | 5.69 s | 123.04 ms | 542.42 ms |
| Dynamic PPD | 11,680 | 113.08 s | 103.29 | +128.0% | 5.56 s | 120.07 ms | 508.89 ms |

**PPD 解除了续轮的网络瓶颈，同时把大量等待移到了生成期间。** 动态和静态的 200 次续轮决策完全相同。计入首轮和统一等待，Dynamic 的全程吞吐为 76.31 token/s，PD 为 41.67 token/s。两者都是应用层共享 1 Gbps，同机两个容器，TP2/EP2，双侧独立 Mooncake 池，Teacher Forcing，15+15 路。这里使用相同的保守显存准入，每组一次。详见[实验条件与证据](baseline.md)。

[取消统一预热并从第一轮计时](cold.md)，两组都生成 13,400 个 token，PD 用 316.38 秒，Dynamic 用 136.57 秒，吞吐从 42.35 升至 98.12 token/s。出字间隔 P99 仍从 34 ms 升到 554 ms。

## 三个可以区分的机制

- [PPD 为什么没有分流](ppd.md)。官方引擎用本机实测表。77 条续轮触发默认的短请求规则，另 123 条全部命中查表或官方的长上下文外推，全部选择 D，零缺表回退。
- [谁承担干扰](baseline.md#为什么实际体验与离线分数有落差)。在两轮标定中，34 条第二轮请求的出字停顿均不超过 200 ms。但 28 条尚未生成完的第一轮请求受影响。PPD 的表只对比第二轮均值。当 SWE 的续轮互相干扰时，Dynamic 下 195/200 条请求遇到超过 200 ms 的停顿。
- [从 P 转到 D 的代价](baseline.md#为什么逻辑追加量低估计算量)。D 实算的 801,229 个输入位置中，436,018 是逻辑新增，211,611 是整页要求，剩余 153,600 全发生在第一次切换。前缀的注意力页仍在，缺少能在正确位置续算的循环状态。后面 170 条留在 D 的请求都达到整页布局的复用极限。

## 改交接位置

[在 P 算到最后一整页，由 D 补尾巴](handoff.md)，相同续轮路由下减少 151,552 个 D 输入位置的重复计算。包含首轮的两组实测由 98.12、100.50 提高至 107.22、116.91 token/s。首轮也直接交给 D 的简单对照已经达到 107.54 token/s。仅凭对 PPD 的提升，无法判断跨域交接是否值得。

## 可信性与复算

[缓存恢复错误、修复及验收](cache-correctness.md)说明为什么只检查强制输出会漏掉错误。修正后在相同压力下，两个分片的 38 页注意力历史与三个循环状态组均通过，三轮 247 个覆盖前选择与独立重算一致。修复前的 sta 只保留为诊断，不进入上表。

[运行与分析代码](../../tailguard-ppd/) · [脱敏原始事件](raw/) · [汇总](study/summary.json) · [全部表项](study/cells.csv) · [逐轮受影响者](study/turns.csv) · [逐步耗时](study/steps.csv) · [工作量](study/work.json) · [失败回执](excluded/)

在仓库根目录用 Python 3.11 执行以下命令。CPU 归档为 `/root/pd-kv-transfer/runs/tg-ppd-20261223-2341/`。输入文本、权重和凭据不进 Git。

```sh
python -B tailguard-ppd/analyze.py
python -B tailguard-ppd/verify_restore.py
python -B tailguard-ppd/mechanism.py
python -B tailguard-ppd/externality.py
python -B tailguard-ppd/streams.py
python -B tailguard-ppd/packing.py
python -B tailguard-ppd/verify_boundary.py
```
