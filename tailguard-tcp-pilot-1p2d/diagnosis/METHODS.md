# 诊断方法和复现入口

本轮使用上层目录 [1P2D 配置](../plan.json)、[环境](../environment.json)、[轨迹](../intervals.json)、[部署和回放](../METHODS.md)。以 1dd5f83 为基准，保留两个独立的 256 GiB Mooncake Store、TP2/EP2、DP1、262144 上下文、16 槽、4096 分块预算、0.8 显存配额、两端 APC 和 32 条闭环 Teacher Forcing 会话。校准沿用同日四流[探针](../calibration.csv)的补偿值，不额外跑带宽档位。两组从空服务预热。实际载荷按 D 端接收区间估计，共享时钟限速和 10 ms 应用层往返不改变内核 ACK 时延。服务器所在容器的原生连接器源码 SHA-256 与上轮相同，180 本轮物理卡为 1、2，112 为 0、5、6、7。容器内存上限 384 / 768 GiB，memlock 各 64 MiB，未修改主机限制。

## 源码检查

- 现场 vLLM 的 v1/core/sched/scheduler.py 中 schedule 原始第 835 行按等待队首调度，第 921 行进入 get_num_new_matched_tokens，第 1144 行 allocate_slots，第 1166 行失败则 break。满序列预留检查在 kv_cache_manager.py 第 475–487 行，分块检查在第 509–526 行。可用块数来自 free queue，已包含可驱逐的零引用缓存块。把缓存块再加一遍会高估容量。
- MooncakeConnectorV1.request_finished 对有块的请求延迟释放。D 的接收线程在完成拷贝后通知 P。P 核心消费 finished_sending 后调用 _free_blocks，普通完成路径在 kv_cache_manager.free 返回时采集实际引用计数。ack 是调度器消费完成通知的时刻，包含可能的其他连接器等待，不能当作网卡收包时间。若缺失回执或走 deferred free 路径则单列，不能按 prefill_end 推测释放。
- block_pool.py 中 ref_cnt 大于零的块不可驱逐，零引用带哈希块可驱逐。共享 backing 的容量取一次 tensor.size 除以 num_blocks。物理块按每个 TP rank 分别计，TP2 两卡容量求和时乘二。173 个物理 ID 中有一个 null 占位。记录每次交接的非 null 块 ID 去重集合。tick.pinned 为所有待交接 ID 的并集，exclusive 仅计引用数为 1 的部分。release.returned 为释放后引用已经归零的块数。
- 观察上轮 5 / 1 Gbps 窗口，P lookup 各 27,253 / 34,661 次，有计算的 schedule 仅 289 / 239 次。原始日志遗漏空步的准入原因，无法据此前推出阻塞时长。本轮 instrument.py 在每条等待分支记录原因，保留引擎原有 break/continue。extra.py 仅在进程内追踪写入与驱逐过的哈希集合。每个请求首次 APC 检查独立查询各组和首个完整 Attention 页，不保存哈希内容，不更改缓存顺序。
- P 和 D 的首次 APC 事件中，evicted 表示相同首块 key 曾被驱逐且查询时不在当前索引中，unseen 表示本进程未观察到该 key 插入，short 表示没有足够的完整哈希单元，present 表示首块存在。独立组长度与调度器实际选择分别记为 hits 和 selected。即使首块存在，混合缓存也需要可用的 GDN 边界。

## 执行和重算

1. 在两台授权节点各自的 /root/pd-kv-transfer/runs/tailguard-diag 放置上层目录的运行脚本、intervals.json、Round 4 的 apply_teacher_forcing_patch.py、这里的诊断文件和单独的同一份临时 api.key。按上轮私有 ABI 恢复路径准备运行环境。112 使用与上轮完全相同的 32 个私有压缩文件，按 streams.sha256 校验。重新压缩时 gzip 容器头可能变化，需另用上层 verify_private.py 核对逐轮 token 摘要。
2. 在仓库上层实验目录执行 python verify_smoke.py smoke 复核原始交接证据。诊断未更改计算或传输载荷，使用上轮的实机正确性检查。两端分别执行 bash setup.sh 180 和 bash setup.sh 112，设置 PILOT_P_HOST 和 PILOT_D_HOST，按上层 arm.sh 的 A、B 顺序执行和导出。setup.sh 汇总现场的分步操作，只对新建的私有副本应用补丁。instrument.py 依赖该版本的行号与代码锚点。不得用于其他版本。
3. 从两端取回 ARM/export 后在 diagnosis 目录执行 python -c "import rebuild,merge; merge.merge(rebuild.Path('BASE'),'A',rebuild.HERE)"，B 同理。复制 180 导出的 p_gauges.csv 到对应目录。已有 Git 数据可直接依次执行 python rebuild.py、python phase.py、python exposure.py。前者校验原始文件、冻结轨迹、反馈和传输两端，再生成所有原有指标与新增表格。
4. A、B 下的 events-*.jsonl.gz 是按进程归档的原始事件。tick.begin 到 ts_ns 是一次调度调用内直接计时，query 为其中连接器查询累计时间。denial 依次为引擎请求 ID、检查类型、所需块数（含水位线）、可用块数、水位线和额外预留。tick.work 为本步调度 token 数。下一次入调度器前的间隔包含其他工作，故同时给出函数内时间和相邻入口跨度，后者只是状态保持估计。未触达的队尾请求没有独立容量判断。store_load 为每 rank 同端 Store 启动加载方法的主机包围时间，包含空调用，不等同纯 H2D。runner、查询、Store 和跨请求排队可能重叠，不相加。
5. lifecycle.csv 以 P 端最后一次采样、交接元数据完成、两 rank 最早 staging、首发送、最后发送、D 最后写入完成、P 核心收到回执和实际释放串联时间。d_ready_ns 使用 112 时钟，其他生命周期时刻来自 180。pressure.csv 每秒积分，块数是时间加权的块秒，单秒内等于平均占用。phase.json 对实际失败的瞬间做静态容量检验，以排除共享块的保守口径报告。阶段单独足够覆盖缺口的时段可重叠。exposure.json 只在共同完成请求上积分从客户端发送到 P 首次调度之间经历的调度状态，含队首对后继请求的阻塞，跨机入口存在时钟误差。该分解没有模拟提前释放后的新调度次序，无法识别因果吞吐收益。
