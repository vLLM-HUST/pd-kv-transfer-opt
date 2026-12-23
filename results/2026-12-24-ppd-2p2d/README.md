# 1 Gbps 下，D 端能用多少计算换回 KV 传输？

阶段记录，正式策略对照待完成。[论文、官方源码与平台适配](ppd.md) · [原始数据](raw/) · [逐项复算](../../tailguard-ppd/analyze.py) · [强制覆盖之前的检查](study/before-force.csv)

| 同一 200 条续轮 | 输出 token | 含排空时长 | token/s | 对 PD 变化 | 使用范围 |
|---|---:|---:|---:|---:|---|
| PD | 11,680 | 257.665 s | 45.33 | 基准 | 1 Gbps 复现 |
| Static 初测 | 11,680 | 108.844 s | 107.31 | +136.7% | 仅诊断，缓存恢复存在错误，两臂准入不同 |
| Dynamic 初测 | 未完成 | — | — | — | 抢占后输出截断，剔除 |

本批实验考察把续轮 Prefill 从 P 送到 D、用 D 的计算换回网络传输，能否在 1 Gbps 跨域链路上恢复吞吐。系统为 Qwen3.5-35B-A3B、2P2D、TP2/EP2、双侧独立 Mooncake 池，30 条固定 SWE 多轮会话，首轮全部在 P，续轮使用同一条 Teacher Forcing 轨迹。正式计时包含排空，预热单列。

## 结论

1. 合成标定的 0.5、1、2、4 QPS 格点中，D 本地 Prefill 的 TTFT 都明显更低，按论文等权公式四格都选择 PPD。这个判断只适用于这四个标定点。
2. 不能把 Dynamic PPD 直接宣称为完成。30 会话 Dynamic 两次均在 D1 显存抢占后出现提前结束流，保留为失败证据，没有混进吞吐比较。
3. Static 初测平均 TTFT 5.31 s，平均 TPOT 114.41 ms。它暴露了 Prefill 对 Decode 的长尾干扰。由于正确性风险，此处不对性能收益下结论。
4. PPD 的逻辑追加量不是设备实际工作量。77 条短追加请求合计追加 17,109 token，Static D 实际调度 154,256 个位置。混合 Qwen3.5 的 Mamba 状态与 Attention 页没有形成同样的可复用前缀。
5. 最重要的正确性反例是缓存被挤出后恢复。连续本地执行时，247 个采样位置全部与独立完整重算一致。插入参照请求、迫使历史走主机池恢复后，最后一轮 66/66 个位置与完整重算不同，复用路径连续选出 token 0。该轮仅作诊断。

## PPD 复现

上游决策引擎原样保留在 `tailguard-ppd/upstream/ppd_decision_engine.py`，来源为 `freelulul/vllm-ppd` commit `28aaa63c6d7a0a0e00d97f8c958291bb6b6a4367`，blob hash `20ba0b7c55e0e9142cf8942063ce62216e1519b9`。其公式为

`score = (PD_TTFT - PPD_TTFT)/PD_TTFT - (PPD_TPOT - PD_TPOT)/PD_TPOT`

严格大于零才选 D，首轮固定走 P，追加少于 512 token 按上游默认行为走 D。适配层只转换真实会话的 LCP、追加长度、上下文长度和输出预算，Ascend、Mooncake、Host TCP 保持原实现。

四个 `large_huge_paste` 格点如下。

| QPS | PD TTFT | PPD TTFT | PD TPOT | PPD TPOT | score |
|---:|---:|---:|---:|---:|---:|
| 0.5 | 2,154 ms | 481 ms | 16.63 ms | 17.41 ms | 0.729 |
| 1 | 2,560 ms | 541 ms | 21.86 ms | 22.73 ms | 0.749 |
| 2 | 4,815 ms | 510 ms | 19.53 ms | 21.04 ms | 0.817 |
| 4 | 7,574 ms | 527 ms | 20.82 ms | 22.05 ms | 0.872 |

这些数值是配对校准，不是 30 会话最终吞吐。

## 可靠对照

PD 重跑完成 200/200，11,680 token，续轮窗口 257.665 s，吞吐 **45.33 token/s**。首轮也限速，1,720 token 用时 56.982 s，全部 230 条含排空耗时 319.653 s。传输有效速率 0.953 Gbps，固定传输量的线速下限 241.267 s，链路仍是主瓶颈。

Static 完成 200/200，11,680 token，续轮吞吐 **107.31 token/s**。这个数字是 D 本地计算压力样本，尚不能当作正确的 PPD 系统结果。

## 机制发现

### 追加 token 不是 D 的实际工作量

正式 30 会话中，77 条短追加请求追加 17,109 token，但 D 工作量为 154,256 token。事件显示 Attention 组有 2,048 页命中时，Mamba 组可能为零或命中另一条边界。研究必须同时报告逻辑追加量和设备实际调度量。

### D Prefill 会制造 Decode 长尾

Static 的 11,480 个相邻输出间隔中，超过 200 ms 的间隔全部出现在含本地 Prefill 的调度步骤。纯 Decode 间隔均值 26.16 ms，混合步骤均值 392.18 ms。PPD 原论文只用平均 TTFT 和 TPOT，无法表达已经在服务中的请求被新 Prefill 拖住的尾部风险。

### 主机池恢复存在正确性风险

显存淘汰并从 D 本地 AscendStore 主机池恢复后，复用路径与完整重算出现连续 66 个不同 token。一次恢复同时有 Attention/Mamba 部分命中，另有 `dram` 事件要求恢复 40,960 token。读回边界上两个 TP 分片的四组哈希与重算一致，独立加入同步或串行 GET 均未修复。把 D 本地 Prefill 的起点限制在显存共同前缀后，247 个位置全部一致。需要继续检查模型实际读取的所有历史页。该问题不能归于 PPD 路由算法。

## 数据与下一步

代码在 `tailguard-ppd/`，包括 `driver.py`、`profile_pair.py`、`policy.py`、`evidence.py`、`analyze.py`、`consumer_overlay.py` 和 `state_probe.py`。CPU 原始归档为 `/root/pd-kv-transfer/runs/tg-ppd-20261223-2341/`，发布数据在 `results/2026-12-24-ppd-2p2d/raw/`，失败 Dynamic 轮在 `excluded/`。

下一步先单独验收 Mamba 状态的主机池恢复，要求每个缓存组的页哈希和独立完整重算都一致。修复后再跑 30 会话 Dynamic。策略研究应从“是否把请求送到 D”转为“D 有 headroom 且不打断在途 Decode 时才送到 D”，目标函数加入在途请求 P95/P99 出字间隔和实际 D 计算量。
