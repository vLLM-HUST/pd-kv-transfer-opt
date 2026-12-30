# 通过 RIDE Local 运行 PPD

这个目录是单节点、两对 P/D、每个实例 TP1 的复现实验。模型为 Qwen2.5-14B-Instruct BF16。读者可从[实验口径](PROTOCOL.md)、[实机版本](SNAPSHOTS.md)、[交接与干扰验证](../results/2026-12-28-ride-ppd/validation.md)和[完整结果](../results/2026-12-28-ride-ppd/)开始。

## 在 CPU 上复核已有数据

在仓库根目录运行。Python 3.11 或 3.12 的标准库足以重算已归档的测量。带有上游引擎的单元测试需要下文的 PPD 源码目录在 `PYTHONPATH` 中。

```bash
python -B ride-ppd/test_protocol.py -v
python -B ride-ppd/reproduce.py --dest /tmp/ride-ppd-tables
```

公开数据的文件摘要保存在 [SHA256SUMS](../results/2026-12-28-ride-ppd/SHA256SUMS)。在 Linux 或 WSL 上可用 `(cd results/2026-12-28-ride-ppd && sha256sum --quiet -c SHA256SUMS)` 一次校验。公开表中，[primary_runs.csv](../results/2026-12-28-ride-ppd/tables/primary_runs.csv) 包括一组 ShareGPT 和四组合成的三策略正式对照，早期重复测量另保存在 [heldout_runs.csv](../results/2026-12-28-ride-ppd/tables/heldout_runs.csv)。[传输范围对照](../results/2026-12-28-ride-ppd/tables/transport_effect.csv) 和 [RIDE 配对测试](../results/2026-12-28-ride-ppd/tables/gateway_summary.csv) 独立于策略标定。

`--raw` 可换成同结构的归档根目录。使用专用 CPU 归档时加 `--timestamps`，逐条验证每个生成 token 的到达时刻。完整重算按 `raw/plans/selection.json` 核对实际完成的端点配对、每次动态决策所用的表、RIDE 身份回执与三策略匹配。采集期间可使用 `--partial` 检查已经配对的标定点，不能把该选项用于正式验收。禁止以 `-O` 运行检查。

如需从数据源独立核对请求，在当前仓库根目录执行下列命令。先按下文准备作者代码、tokenizers、固定版模型 tokenizer 和 ShareGPT 的 `share.gz` 及同目录抽样清单。此项只重建用户输入、生成预算和分配到的实例，保留模型实际生成的各自历史。检查脚本需要与实机相同的 Python Hash Seed。

```bash
PYTHONHASHSEED=216 PYTHONPATH=/path/to/vllm-ppd python -B ride-ppd/verify_inputs.py \
  --model /models/Qwen2.5-14B-Instruct --trace /path/to/share.gz --dest /tmp/ride-ppd-tables
```

## 运行路径

1. [RIDE 的 PythonControllerAdapter](https://github.com/vLLM-HUST/ride/blob/babba3b4a2cc9c30eda9a55367a52940cd1dc023/docs/guides/FIRST_CONTROLLER.md) 通过 `ride.controllers` 插件入口发现 [ppd](ride_ppd/plugin.py)。本地 manager 启停独立进程，SDK 校验配置摘要、角色和身份。服务通过 `/health`、`/identity` 和 `/status` 提供可观测信息。每个管理阶段有独立名称与配置回执。
2. 客户端直接访问 [Controller](ride_ppd/controller.py)。它根据[策略](ride_ppd/policy.py)选择一对 P/D 和本轮路径，转发流式响应。RIDE manager 不在逐请求路径中。每次实验通过 `/begin` 切换策略、清空会话及 QPS 计数。上轮有在途请求或错误时禁止切换。固定的四个 vLLM 服务由 [services.py](services.py) 在管理阶段之外启动，整轮标定和验证之间保持服务。每组开始前检查四路健康状态。
3. [HostTCP connector](ride_ppd/connector.py) 使用 vLLM v1 接口记录 scheduler 实际命中的块和 worker 执行的输入区间。P 在页面释放前按层打包，D 仅写缺失位置。两侧 HBM 缓存彼此独立。[传输层](ride_ppd/wire.py)建立 IPv4 TCP 连接。两个生产者通过文件锁共同预约 256 KiB 分片的最早发送时刻，连续发送最多补偿 1 ms 的调度抖动。文件内只有一个时刻。KV 字节仅经 TCP 交付，数据摘要与设备回读在数值测试中开启。
4. 每条真实会话按前驱完成事件衔接。固定的是输出 token 数，生成内容来自模型。客户端记录到达计划、实际提交、首 token、流结束、逐 token 时钟和输入输出摘要。不同策略下实际生成的文本可以不同。对照要求输入增量、到达、历史长度、种子、预算和会话归属相同。

## 复用已测表项

使用下文固定提交的作者源码，将其仓库根目录加入 `PYTHONPATH`，在本仓库根目录运行。只有需要重建表时才加 `--restore`，目标目录需要尚未创建。

```bash
PYTHONPATH=/path/to/vllm-ppd python -B ride-ppd/replay_upstream.py --restore /tmp/restored-ppd
```

这个检查给作者引擎传入当时的请求特征，在未测位置分别默认选 P 和选 D。两次都要与真实路由逐条相符。各条目映射见 `tables/used_cells.csv`。输出目录含两个端点的完整 JSON 和 `subset.json`，可以直接交给 `manage.py start TAG /tmp/restored-ppd --checked-subset`。回放原来的组要用相应阶段的快照，不能用后来补齐的表反推当时是否缺项。

增量补测时沿用同一个归档下的 `out/grid*`、`plans/grid.json` 与环境。持久化的 CPU 副本包含原始时间戳。重新部署须先核对模型、实例、调度参数、引擎版本、传输实现、带宽和硬件均相同。新环境单独标定，避免把其他平台的表项拼入当前结果。

## 在新实验目录部署

使用空的私有运行目录，避免覆盖已有实验。把本目录源码复制到运行目录，外部依赖放在运行目录之外。先核对四张可用设备、显存、模型路径、CPU 内存和工作盘空间。传输队列可能同时保留多个待发请求的完整 KV。四个实例需要各自可用的推理卡。请在离线环境提前准备好下列固定版本。

```bash
git clone https://github.com/vLLM-HUST/ride.git /path/to/ride
git -C /path/to/ride checkout babba3b4a2cc9c30eda9a55367a52940cd1dc023
git clone https://github.com/freelulul/vllm-ppd.git /path/to/vllm-ppd
git -C /path/to/vllm-ppd checkout 28aaa63c6d7a0a0e00d97f8c958291bb6b6a4367
cd /path/to/private-run
ln -s /path/to/vllm-ppd upstream
export RUNTIME=/path/to/ascend-runtime
export RIDE_DIR=/path/to/ride
bash install.sh
source ./env.sh
python -B services.py start manager P0 P1 D0 D1
```

[env.sh](env.sh) 描述本次已有的 Ascend 环境布局，要求工作 venv、CANN、ATB 和编译工具链。换环境时先按实际安装位置调整路径。[版本与实例回执](../results/2026-12-28-ride-ppd/raw/platform.json)给出软件包版本、模型索引摘要、缓存容量和实际参数。RIDE 与插件在本实验的 `deps` 内安装，官方 PPD 引擎直接从源码导入。应用端口仅监听本机回环。RPC key 由服务脚本在运行目录生成，不能提交到仓库。

等四个模型服务的 `/health` 就绪后执行以下命令。示例使用 [experiment.json](experiment.json) 的默认端口。

```bash
for p in 28100 28101 28200 28201; do curl -fsS "http://127.0.0.1:$p/health"; done
python -B receipt.py
python -B manage.py start verify
python -B manage.py status verify
python -Bu probe.py packed full
python -Bu probe.py longkv long
python -B validate.py out packed longkv
python -Bu run.py pair pmini --seed 2401 --qps 1
```

实测先用探针排查数值、分块交接和原生缓存边界。查看输出时，`equal_prefix` 表示贪心输出连续相同的长度。确认数据后再做如下隔离实验和标定。不要在同一对服务上同时跑两组。

```bash
python -Bu interference.py inter --batch 20 100 200 --repeats 5 --cases base full append equal_total
python -Bu interference.py joint --batch 200 --repeats 5 --arrival joint
python -Bu run.py grid grid --upper 2
python -Bu run.py grid grid --lower 216 --upper 218
```

`plans/grid.json` 固定顺序，第二次运行跳过前面标记为完成且条件相同的组。`pause` 文件使客户端在下一组前退出。若某一组中断，保留失败诊断并处理原因，恢复时使用空的对应输出目录以及干净的缓存命名空间。改变任何会影响性能的条件都应使用全新的运行目录并重新标定。

## 冻结表与留出验证

从[固定的 ShareGPT 分片](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/blob/192ab2185289094fc556ec8ce5ce1e8e587154ca/ShareGPT_V3_unfiltered_cleaned_split.json)和模型 tokenizer 准备本地输入，核对文本与 tokenizer 的 SHA-256。公开仓库只保存[抽样清单](../results/2026-12-28-ride-ppd/raw/share.manifest.json)。数据准备可在 CPU 上独立执行，使用 tokenizers 0.22.2。

```bash
python -B prepare_share.py /path/to/ShareGPT_V3_unfiltered_cleaned_split.json /models/Qwen2.5-14B-Instruct/tokenizer.json share.gz
python -B compare.py --plan-only
python -Bu subset.py earlytable --pairs 0 216
python -B manage.py stop verify
python -B manage.py start early earlytable --checked-subset
python -Bu run.py pair test2r --workload large_huge_paste --qps 1 --seed 29003 --modes dynamic pd static
python -Bu subset.py earlytable --check test2r

# ShareGPT 固定 100 个会话。用 Static 的到达记录确定可能需要的表项。
python -Bu run.py share sg1r --offset 0 --count 100 --rates 1 --seed 42 --modes pd static dynamic --upper 2
python -Bu demand.py sg1r --plan need1 --execute --freeze real1table
python -B manage.py stop early
python -B manage.py start real1 real1table --checked-subset
python -Bu run.py share sg1r --offset 0 --count 100 --rates 1 --seed 42 --modes pd static dynamic --lower 2
python -Bu subset.py real1table --check sg1r
```

以上 `sg1r` 是第一组回放。我们随后核查了两处 HTTP 连接的收尾问题，详见[版本说明](SNAPSHOTS.md)。下面的 `stable1r` 是三策略正式对照，复用同一张已冻结的表，轮换执行顺序为 Static、Dynamic、PD。每条推理的计时截止于 SSE 结束帧，之后读取 HTTP 尾部再复用客户端连接，Controller 到 vLLM 的连接池只保留空闲不超过 2 秒的连接。

```bash
python -B manage.py stop real1
cp -R real1table keeptable
python -B manage.py start keep keeptable --checked-subset
python -Bu run.py share stable1r --offset 0 --count 100 --rates 1 --seed 42 --modes pd static dynamic --lower 1 --upper 3
python -Bu run.py share stable1r --offset 0 --count 100 --rates 1 --seed 42 --modes pd static dynamic --lower 0 --upper 1
python -Bu subset.py keeptable --check stable1r
```

本批还在完成前 12 组、仍处于 verify 管理阶段时单独执行了 `python -Bu sampling_check.py sample000` 和 `python -Bu margins.py gap000`。前者区分同批次重复、改变批次与改变种子，后者只在共同前缀上比较首次分歧时的候选概率。它们需要 `grid004` 对照，也可以在完整标定后单独执行。

实测研究使用 `dynamic` 复现论文。按需表只允许三种正式策略。`replay_upstream.py` 会在同一决策记录上恢复源码默认的 512 规则，核对每次实际选择是否改变。它只回放固定的决策输入。若选择改变，后续到达也可能变化，需要另做实测才能比较性能。完整 180 表项部署还可显式使用 `source` 模式。启动前核对 `phases/<阶段名>/ready.json` 中的表摘要、实测条目和 RIDE 身份。上述命令使用按需标定，不用等待未访问的格子。独立诊断 RIDE 的额外开销时，在下文的 `resident` 阶段运行 `python -Bu gateway_check.py`，交替走直连 D0 和经 Controller 转发的请求。

每个表项都采用同一个 10 秒泊松窗口的 PD 和 Static 两组测量。改为按需测量前已有 17 个表项，它们和补测结果均可增量复用。表格只在两轮实验之间更新。Static 的实测 QPS 只能估计所需表项，Dynamic 按自己的实际到达重新计算。任一缺项会在转发前触发错误，整组作废。以首个 ShareGPT 动态组为例，若 `rejected/sg1r002.json` 存在，先停掉 real1，启动无表的临时控制器，运行 `python -Bu demand.py --failed sg1r002 --plan repair1 --execute --freeze fix1table`，再切至 fix1 加载 fix1table。给动态组原命令加 `--attempt 1`，用新缓存前缀重跑完整到达计划。每次重试都要保留缺项回执。CPU 复核还会检查每次正式决策所属的那一版表。

## 其他合成留出实验

下列命令按本次实际的种子、执行顺序和速率补足短输入、长输出及均衡输入情形。先得到各自的 Static 记录，再按需测量、冻结并切换表。只给当前缺少的表项增加配对。所有命令按顺序执行。

```bash
python -Bu run.py pair test0r --workload small_tiny --qps 4 --seed 29001 --modes pd static dynamic --lower 0 --upper 2
python -Bu run.py pair test1r --workload small_long_gen --qps 8 --seed 29002 --modes static dynamic pd --lower 0 --upper 1
python -Bu run.py pair test3r --workload large_mid_bal --qps 2 --seed 29004 --modes pd static dynamic --lower 0 --upper 2
python -Bu demand.py test0r test1r test3r --plan needSynth --execute --freeze syntable
python -B manage.py stop keep
python -B manage.py start syn syntable --checked-subset
python -Bu run.py pair test0r --workload small_tiny --qps 4 --seed 29001 --modes pd static dynamic --lower 2 --upper 3
python -Bu run.py pair test1r --workload small_long_gen --qps 8 --seed 29002 --modes static dynamic pd --lower 1 --upper 3
python -Bu run.py pair test3r --workload large_mid_bal --qps 2 --seed 29004 --modes pd static dynamic --lower 2 --upper 3
for g in test0r test1r test3r; do python -Bu subset.py syntable --check "$g"; done
python -Bu run.py grid confirm --lower 52 --upper 54
python -B manage.py stop syn
```

`confirm` 在连接池修正后重复第一张 45 项表中分数最接近零的配对，仅用于稳定性检查，不参与冻结表。若未测条目导致中止，按上节的方式只补缺项并重跑失败组。重复验证时应以相应组启动时的表为准。

## 如何执行只传缺失部分的独立对照

该诊断只允许 PD 或数值验证。它要求每次访问同一 D 时，前一轮能复用的 128 token 完整块都还在 HBM。P 根据本会话已经生成过的历史长度预测边界。D 收到数据后必须核对真实命中边界，若有偏差便报错。适用范围限于已验证能驻留的工作集。检查程序还要求两次 PD 的每条请求在 P 和 D 上具有相同计算量与命中数。它不参与标定，不能复用主表替这种传输协议做动态评测。

先使用当前目录代码启动同配置的四个实例，确认 `/health` 全部就绪，保留原始的 `platform.json`。停止上一个 Controller，保留 RIDE 本地管理器，执行下列命令。每个新实验目录仅运行一次这些命名的组。

```bash
python -B receipt.py --verify-restart
python -B manage.py start resident --resident-suffix
python -Bu probe.py cutkv full
python -Bu probe.py cutlong long
python -B resident_check.py
python -Bu run.py pair cutpaste --workload large_huge_paste --qps 1 --seed 29003 --modes pd
python -B resident_check.py --arm cutpaste000
python -Bu run.py share cutshare --offset 0 --count 100 --rates 1 --seed 42 --modes pd
python -B resident_check.py --arm cutshare000
python -Bu gateway_check.py
python -B manage.py stop resident
```

最后的 `gateway_check.py` 只走单 D 本地路径，不触发 KV 传输。每一对使用相同输入和解码负载，在直连 D 和经 RIDE Controller 转发之间交替，检查控制面接入的额外代价。热身、管理和检查调用都在计时区间以外。

## 加一轮实验和归档

先从[查表覆盖](../results/2026-12-28-ride-ppd/tables/coverage.csv)核对预期表项。例如，部署好所需表项后，运行 `python -Bu run.py pair evalA --workload small_long_gen --qps 4 --seed 7103 --modes pd static dynamic`。新前缀 `evalA` 产生三个独立目录。用 `curl -fsS http://127.0.0.1:28501/status` 查看本组进度。配置、日志、计划、标定表、结果依次在 `phases/`、`logs/`、`plans/`、由 `--freeze` 指定的目录、`out/`。保留模型版本、源码版本、输入清单、启动回执和每组文件，再关闭本轮服务。下例假设当前活跃的控制器标签为 `real1`，若已单独停止控制器，只需执行最后一条关闭服务的命令。

```bash
python -B manage.py stop real1
python -B services.py stop manager P0 P1 D0 D1
```

`experiment.json` 集中放置模型、端口、逻辑卡、缓存块、调度上限和共享带宽。修改聚合限速时要重启四个后端和 Controller，使各进程加载相同配置，再为新带宽重新标定。仅改变负载到达率时可沿用同平台测量并补齐缺项。适配其他架构还须核对 KV 物理布局、字节数和注意力后端，拓扑变化也需改动实例映射及官方表名。当前验收范围仅限本配置。

使用 `python -B ride-ppd/charts.py` 可从默认结果表重新作图，依赖 matplotlib 和中文字体。

[CPU 审计](ride_ppd/review.py)与[分析入口](reproduce.py)负责重算核验。[逐请求表](../results/2026-12-28-ride-ppd/tables/by_request.csv)列出实际输入、计算、复用和传输位置数。[后续轮耗时](../results/2026-12-28-ride-ppd/tables/followup_latency.csv)中的 `front_ms`、`P_ms`、`handoff_ms` 与 `D_ms` 相加为 TTFT，`inside_` 开头的字段是上述阶段的子区间。`D_copied` 按 token 计数，`written_bytes` 为对应的有效 KV 字节，`unused_bytes` 为已传输、未写入 KV 页的部分。公开的主实验原始数据含 `case.json`、`requests.jsonl.gz`、`events.jsonl.gz`、`summary.json`、`done`。CPU 另存按请求记录顺序排列的 `times.u64.gz`，为小端 64 位单调时钟纳秒数，每条请求取该行的 `out` 个时间戳。当 D 上的页面丢失无法只用已完成请求解释时，公开数据也保留该组的逐 token 时间文件，以便复核仍在运行的请求占用了多少块。干扰测试的时间戳直接在请求行中。公开数据不含原始对话、生成文本、模型权重与凭据。
