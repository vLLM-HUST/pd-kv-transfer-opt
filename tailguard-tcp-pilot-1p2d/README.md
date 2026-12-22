# 双侧本地复用下的 1P2D 跨域 TCP 预检

2026-12-22 · **正式实验未启动**。两档均无正式窗口或含排空的输出吞吐、输出 token 数、完工时长和相对变化。空值表示未测。未生成模型请求、逐 step、队列、NPU 时间序列或模型启动脚本。

|组别|目标聚合 Gbps|探针载荷 Gbps|应用往返中位数 ms|正式 token/s|TTFT|D batch|
|---|---:|---:|---:|---:|---:|---:|
|A|5|4.985741|10.081|—|—|—|
|B|1|0.999727|10.099|—|—|—|

[配置意图](plan.json) · [现场快照](environment.json) · [会话计划](sessions.json) · [逐轮长度及哈希](tokens.jsonl.gz) · [探针原始记录](tcp-probe.json) · [汇总](summary.csv)

## 阻断正式运行的证据

1. **无法核对全部 Teacher Forcing 目标。** [32 个固定来源](../configs/swe-pro-rdma-32.json) 的 SHA-256 全部相符。3,243 条输入均能由前缀和增量重建，最长 139,914 token。3,220 条可从下一轮 query 或末轮 history 对齐 assistant 内容和工具调用，最长目标 4,265 token。其余 23 条涉及 10 个会话，均收到 Bash 语法错误反馈。原始 response 为空，下一轮缺失 tool_calls，history 没有对应 action 的结构化记录。在可核对的 1,644 次 Bash 调用里，1,564 次参数与 action 相同，80 次只有去掉首尾空白才相同。[上游格式化代码](https://github.com/SWE-agent/SWE-agent/blob/0f3acafacabc0def8cc76b4e48acb4b6cf302cb9/sweagent/tools/parsing.py) 对结果执行 strip。Qwen 模板保留参数空白，直接拿 action 回填无法证明目标 token 一致。
2. **预热已受影响。** 先以 seed 216 打乱会话，交替分配到 D0/D1，各 16 个。按槽位轮换，将预热轮设为可用起点范围的 0%、40%、80% 向下取整，后继沿用真实 execution_time。7 个会话从预热起共含 16 条缺失记录，其中 swe-08 零基第 71 轮即预热。未改起点、跳轮、补虚拟 token 或更换负载。逐轮文件中缺失的 target_tokens 和 target_sha256 为 null。其余目标采用 Qwen3.5 模板的 assistant 生成后缀，含工具调用与 im_end。模板边界检查所用的占位用户消息不进入实际输入。
3. **现场框架缺少可直接启用的组合路径。** 两端检查的 exp2-c 包中，AscendMultiConnector 对常规请求调用基类 MultiConnector.get_num_new_matched_tokens，后者在 393–412 行只选首个命中源。[已有双路径实现](../dual-path-scheduling/dual_connector.py) 限定单 Attention 组。现场 mooncake_hybrid_connector.py 第 734、834 行调用 batch_transfer_sync_read，utils/mooncake_transfer_engine.py 第 26 行初始化 ascend 协议。Ascend Store 的 MooncakeBackend 拒绝非 ascend 协议，save_decode_cache 默认关闭。没有可通过改配置直接启用的 D 端多组缺页合并及跨机 Host TCP 通道。现有混合连接器还要交接 h(N−1)，由 D 重算最后一个输入 token。需要逐组确定 Attention 页和同一边界的 GDN、卷积状态，核对两个 TP rank 全部就绪和写回生命周期。只替换协议字段或按连续前缀截取都无法验证这些条件。
4. **设备正确性尚未验证。** [Round 4 补丁](../rdma-overhead-study/round4/TEACHER_FORCING_ENGINE.md) 在现场源码的私有副本应用成功并通过编译，两个 CPU 测试通过。拟由 P 内部采样一次、D 从目标位置 0 返回可见首 token。没有设备 forward、强制替换前 logits 对照、D0 写 D1 读、双池隔离、去重补传或实际 KV 经 TCP 的实测证明。

## 现场和探针

两端共六张 910B2，检查时无卡上进程。两端模型索引、配置与 tokenizer 摘要一致，索引列出的 14 个分片合计各 71,903,878,016 字节，未逐分片比较内容。未加载模型，262144 上下文保留为目标，实际可用页数未知。[C09](../results/2026-12-03-swe-c09/experiments/deployment.json) 的每 rank 8 GiB 布局及短输出负载均未启用。

P、D 容器分别限 384、768 GiB，扣除计划的整端 256 GiB 后名义余量为 128、512 GiB，仍需扣除进程、加载峰值和缓冲。两端每进程锁页硬限 64 MiB，/dev/shm 分别为 16、32 GiB。不能据此认定整池可锁页或共享内存可容纳整池。未申请池，未调整主机限制。

两端无 CAP_NET_ADMIN，路径中未找到 tc。独立探针绑定两节点地址，仅接受指定对端且匹配本次随机标识的连接。最初建连阶段遇到非预期来源，关闭后改为过滤无关连接。成功校准仅一遍，先 A 后 B。每档 4 条普通 TCP 连接共用一个 P 端时钟，轮流发送 256 KiB，共 128 MiB，接收端按墙钟测有效载荷。每档先测 11 次原始应用往返，再按 10 ms 减原始中位数延迟响应，测 11 次。**应用响应延迟不改变 TCP ACK、拥塞窗口或数据包的网络 RTT**。探针用普通内存，不能验证设备搬运或 KV 关键路径。进程已退出，无系统限速、端口配置或模型服务残留。

## 对研究问题的回答

目前只能确认共享发送节拍能在两机间实现两个目标载荷速率。缺少真实双侧命中后的剩余字节量，所以无法判断网络是否饱和。TTFT、吞吐变化、KV 等待贡献、D 积压与组批变化、P 算力瓶颈均不可估计。建议先补齐原始工具调用记录并验证混合状态交接，再决定是否扩大规模。

若条件满足，两档各从空池完成每会话一轮预热，正式窗口 300 秒，随后停止投放并至多排空 120 秒。主指标只计窗口内 D 真实生成 token，包含未完成请求的已生成部分。按 D 实例以窗口内 step 数除以 300，再乘按 step 加权的平均实际请求数，求和核对总吞吐。分别比较频率、组批、等待 KV 和已就绪未调度队列，同时检查 P 排队与实际计算量。归因时只统计关键路径上未被本地恢复或计算覆盖的等待。不得把并行区间相加。

## 复核

从仓库根目录运行。Python 需安装项目依赖、tokenizers、Jinja2、PyYAML。私有目录保存在 Git 外。重新生成时遇到未对齐目标，脚本会先保存审计文件再返回非零退出码。

```sh
python tailguard-tcp-pilot-1p2d/analyze.py
python tailguard-tcp-pilot-1p2d/workload.py runs/private-pilot /models/Qwen3.5-35B-A3B
python tailguard-tcp-pilot-1p2d/verify_private.py runs/private-pilot
python -m pytest -q rdma-overhead-study/round4/test_apply_teacher_forcing_patch.py
```

仅在重新获分配对应节点且需要独立校准时，使用 `python tailguard-tcp-pilot-1p2d/tcp_probe.py <本地Coder-SSH配置路径>`。脚本仅启动短时探针。上述命令均不会启动正式实验。
