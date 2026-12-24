# 运行方法与统计边界

## 限速器更新与校验

历史结果沿用当时的发送程序。复现旧限速时钟时可查提交 `e2cea07`。当前 `host_tcp.py` 接受 1、5、10 Gbps，显式设置 0 时保留相同分块并跳过限速。每批使用单独的运行目录，同机所有发送进程共用一个时钟文件。切换档位前要排空旧请求。历史 `arm.sh` 仍指定 A 为 5、B 为 1。

每块按有效字节预约发送时刻，首块从当前时刻或已有预约末尾起算。后续块可补回短暂的线程唤醒和发送延迟，每次最多补回一块或 2 毫秒，取较小值。发送线程共享的文件固定更新同一位置。操作系统调度和 TCP 背压仍会影响实际速率。

在 Linux 上执行 `python3 -B check_pacing.py`，用同一发送函数在本机 TCP 回环上检查单进程和四进程聚合速率。每档重复三次，每次合计 192 MiB，报告各次速率和中位数。先检查相同进程数下的不限速结果是否高于目标。此项只验证限速算法。两端实际传输另按完成的有效字节除以接收时间并集核算。历史 `tcp_probe.py` 的独立发送循环不能替代这个检查。

本批 run_id 为 `tailguard-tcp-pilot-1p2d-20261222-ab`。按[实验配置](plan.json)和[环境快照](environment.json)复核。两台 Coder 工作区均为专用容器，模型目录和预装环境不进入 Git。复现应使用新的运行目录，并重新核实设备归属和可用资源。

## 原生路径和改动

复查了 [C09 部署](../results/2026-12-03-swe-c09/experiments/deployment.json)、[双端 APC](../docs/decode-apc-baseline.md) 和[实验审计](../docs/experiment-audit.md)。C09 的 MultiConnector 先调用 MooncakeConnectorV1，再调 AscendStoreConnector。原生混合交接从 h(N−1) 扣 HBM 已算长度，MultiConnector 选第一个命中源。D 允许写 Store 并不同时启用读，单独打开 consumer_is_to_load 也不能合并两条交接路径。dual_connector.py 的单组限制与此次原生路径无关。本批在现场 vLLM-Ascend 版本的 kv_p2p/mooncake_connector.py 上打补丁，版本和 C09 有差异。

- 两端独立的 Mooncake Master、本地 Ascend Store 和分配段。P 两个 rank 各贡献 128 GiB，D 四个各 64 GiB，Master 分别读回 256.00 GB。沿用原生淘汰和后台写回。D 开启 consumer_is_to_put、consumer_is_to_load、save_decode_cache。P 本地 APC 后由 Store 恢复增量，剩余部分实算。D 收到交接任务后在原生接收线程用本地 Store 的 key 与原始地址映射逐页 GET，成功的页从远程清单剔除。原生接收线程内先 GET 再补传。D 重算最后一个输入 token。
- Attention 完整块可复用。GDN recurrent 与 convolution 仅接受精确边界的检查点，较早的 recurrent 状态不能代替 h(N−1)。保留原生块分配、混合状态归一化、TP 对应、完成通知和释放。两张卡按各自缺失清单搬运，逐类检查头部字节数，D 端复制后同步设备流。保持原生状态布局，仅把 backing 基址对齐到 2 MiB。
- 两端无 CAP_NET_ADMIN。跨机数据由 P 设备拷到 Host，再经普通 TCP 传到 D Host，最后拷到 D 设备。仅允许指定对端和单次票据。P 两个 rank 的所有连接按 256 KiB 共用文件锁和单个单调时钟。应用层响应增加 10 ms 减原始往返中位数。未修改网卡、系统 qdisc 或丢包率。应用延迟不改变 TCP ACK RTT 和拥塞窗口。[探针](tcp_probe.py)用四连接单发送循环校准同一分块节奏，正式实现跨进程协调，吞吐另按实际接收字节计算。
- 每台 NPU 均为 64 GiB 的 910B2，P、D 容器内存上限分别为 384、768 GiB，锁页硬限均为每进程 64 MiB。未提高锁页限制，Store 的成功分配不代表全部主机内存已锁页。三个实例均报告 338,439 KV token，支持单请求 262,144 上下文，满长并发约 1.29，16 是调度槽数。

## 轨迹和正确性

[32 个来源](../configs/swe-pro-rdma-32.json)共 3,243 条输入。其中 23 条缺失可核对的 assistant 工具调用。采用 [intervals.py](intervals.py) 在原定早、中、晚起点附近选完整连续区间，5 个起点调整，含 32 轮预热和最多 1,661 个正式后继，每个会话至少有 20 个后继。区间结束就退出。保留前驱 execution_time，预热已完成的会话等待其他会话时，工具间隔也自然流逝。按 seed 216 固定 D0、D1 各 16 个会话。工具间隔可能超过整个观察窗口。两档均从空服务和空池预热，实际 HBM 驻留受调度次序影响。

[Round 4 补丁](../rdma-overhead-study/round4/TEACHER_FORCING_ENGINE.md)在真实 forward 和采样后替换目标 token，验证下一次输入。P 仅内部采样一次，客户端收到 D 从第 0 个位置开始的全部输出。SSE 输出逐 token 与冻结目标比较。预热第一次尝试遇到超长 SSE 行限制，未产生窗口标记。扩大客户端读缓冲后清空两侧服务和缓存重启。每组正式窗口各一次。

[小样本记录](smoke/)来自 swe-31 连续两轮，D0 输入 4,192、输出 47，D1 输入 4,633、输出 46。D1 冷 HBM 从同端池每 rank 恢复两个 Attention 页，跨机 Attention 从 125,829,120 降至 41,943,040 字节，recurrent 和 conv 每轮分别 62,914,560 和 1,474,560 字节。两个 rank 均验证 46+45 次输入，强制输出完全一致。D1 这一轮强制前 46 个位置全部匹配完整计算。D0 首位置不同，独立带盐 top-5 对照显示 TCP 的 9764 和 248069 同为 −0.98752，完整计算 248069 领先 0.25。合计 92/93 个强制前贪心位置一致。仅以该并列作为可接受差异，不能声称 logits 逐位一致。单独的 top-k 诊断在同时请求强制替换和 logprobs 时失败，改为对 D 直接观察未替换输出。正式回放始终开启 Teacher Forcing。跨实例检查证明了历史完整页复用，无法单独区分来自 D 新生成 token 的页和接收的历史页。

## 复现步骤

1. 在仓库目录运行 `python tailguard-tcp-pilot-1p2d/workload.py PRIVATE_CACHE TOKENIZER_DIR`、`python tailguard-tcp-pilot-1p2d/verify_private.py PRIVATE_CACHE`。进入本目录运行 `python intervals.py` 和 `python analyze.py`。私有轨迹留在 Coder 9443 CPU 归档的同名前缀 `20261222-preflight/private`，Git 仅保存长度、哈希与间隔。用 `python tcp_probe.py CODER_SSH_CONFIG` 核对校准。
2. 两端准备 env.sh 中的 ABI 环境、权重路径和同一份运行脚本，使用权限受限的同一随机 api.key。112 放入私有 swe-*.jsonl.gz，另将 swe-31 链接为 check-31.jsonl.gz。导出 PILOT_P_HOST 和 PILOT_D_HOST，分别执行 `bash prepare.sh 180 ROUND4_PATCH`、`bash prepare.sh 112 ROUND4_PATCH`。ROUND4_PATCH 为仓库 rdma-overhead-study/round4/apply_teacher_forcing_patch.py 的绝对路径。脚本仅改私有包副本，要求源码摘要相同。
3. 两端 source env.sh 后分别执行 `python launch.py 180 P0`、`python launch.py 112 D0 D1`。服务就绪后在 112 运行 `PILOT_LOG=check-3.jsonl python replay.py smoke` 与 `python compare.py > compare.jsonl`，汇集 D 端 events 文件、compare.jsonl 及 D 日志中的 ROUND4_TF_INPUT_CHECK JSON 到独立 smoke 目录，执行 `python verify_smoke.py smoke`。核对两侧 Store 和传输后两端写入 `date -u > smoke.pass`。
4. 两端各执行 `bash arm.sh NODE A`，NODE 分别取 180、112。等 112 写出 A/finished 后在 180 写入相同完成标记。两端再执行 `bash arm.sh NODE B`，脚本回收 A 服务、移走事件并建立新池。B 完成后同样同步完成标记，两端用 `python stop.py` 回收实验进程组。
5. B 启动移走 A 日志后可执行 `python export.py A`，B 停机后执行 `python export.py B`。把两侧 ARM/export 保存到本地 BASE/ARMNODE/ARM/export，执行 `python merge.py BASE A` 和 `python merge.py BASE B`。仅重算已发布结果时运行 `python report.py` 即可。原始 events 按进程分文件，字段 instance 标明角色，时间为各自主机 Unix ns。client 只含哈希、长度、各阶段时间与输出时间戳。每侧校验值见 P.sha256 和 D.sha256。

## 指标定义

- metrics.json 和 seconds.csv 来自 window.py。用 112 本机客户端 window_start 作原点，取 [0,300) 内 rank 0 采样替换前的 step_ns，逐步数有效请求。完成数按客户端 end 落点，TTFT 按 start 到 D 首个可见 SSE token，TPOT 为首末 token 间隔除以输出长度减一。输出长度、TPOT、E2E 按最终完成请求，TTFT 按有首 token 的请求。首、次 token 的客户端间隔包含输出缓冲。含排空吞吐分母到最后请求完成，不计随后空等工具。step_host_ms 为 runner 进入到 sampler 返回的主机时间，含框架与同步开销。
- attribution.py 按 API id 对齐 P/D 调度和两个 TP rank。requests.csv 逐请求，queues.csv 每秒积分，attribution.json 给分位数。P 首次准入前最后一笔 lookup 和随后的 dram 才计入命中，避免把请求自身重调度的 HBM 命中当成历史。P 实算用所有分块实际调度之和。P 等待用首次出现在 waiting 到首次调度的下界，非空调度间保持上次队列值。p_to_schedule_ms 跨主机仅作近似，主要阶段耗时用同一主机时钟。P 计算计时按请求覆盖的 runner step 相加，共享批次不可跨请求求和。P0_post_response_inflight_tokens_s 是 P 已响应、D 尚未就绪的输入长度积分，不能直接等同物理显存占用。停机后在 180 执行 python gauges.py，分别复制 A、B 的 p_gauges.csv，补充原生服务十秒采样。
- D 从首个 rank 入队至最后一个 rank H2D 同步完成定义为 KV 等待。分项采用最后完成的 rank，分别计接收线程排队、同端 Store 查找及恢复、连接至响应头、收包、写设备。响应头之前含 P staging 和应用 RTT，收包含共享限速。P 端 queued_ns 仅统计各数据块等待其他连接占用时钟的累计时间，已在收包路径内。pending 是接收线程尚未启动 GET 的 rank 任务数与事后核实的待传字节数。字节在每条流收包区间均摊到秒，窗口边缘为估计。仅计状态有效载荷，排除包头和控制面。tcp_active_s 为各收包区间的并集。
- D 活跃请求从首次调度到最后一次采样，就绪排队从 KV 就绪到首次调度。无可执行请求时间按 KV 就绪到最后采样区间并集的补集估算；与 KV 等待交集另列。该值不能替代设备级 profiler。AICore 利用率来自每秒 npu-smi 采样。D0、D1 分别取 112 读数前两张及后两张卡。终端输出吞吐分解对频率和 batch 各使用另一因子的两组均值，平分交叉项。配对仅取两组均提交且输入和目标摘要一致的请求。
