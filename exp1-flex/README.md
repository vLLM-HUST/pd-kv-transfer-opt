# EXP1 · 两端执行完整会话的对照实验

问题是固定绕开网络的请求集合后，改变执行位置会怎样影响延迟和总完工时间。代码依赖同仓库的 [ride-ppd](../ride-ppd/README.md)，运行时复制到独立目录。[数据及中文报告](../results/2026-12-30-exp1-flex/)。

## 复算已有实验

在仓库根目录运行，保留上一批的 `raw/out/stable1r000`。建议 Python 3.11+，小端，启用断言。表格分析只用标准库，图表另需 matplotlib。

```bash
python -B exp1-flex/analyze.py
python -B exp1-flex/plot.py
```

- `compare_plan.py` 逐轮核对旧样本的输入摘要、输出预算、种子、P/D 路径编号和到达时间。W2 选中的 25 个首轮对照长度差与扩展内容摘要。可在有原文的机器上重建输入并比对 `case.json`。
- `verify.py` 将客户端时戳、RIDE 决策、实际调度、完成回执、打包和收发记录串起来。检查会话历史摘要相接、每条请求输出、缓存与计算区间、所有发送字节的去向和真实批次。检查失败即停。
- `analyze.py` 调用 `metrics.py` 和 `network.py`，按组、首轮与后续、长与短、单实例输出结果。支持 `--partial` 检查已归档子集。`paired.csv.gz` 中的差均为 D 组减 C 组。
- `raw/out/<arm>/times.u64.gz` 以 `requests.jsonl.gz` 行序存所有 SSE token 到达时间，每请求占 `out` 个小端 uint64，单位纳秒。计算的时间均来自单机单调时钟。为保护语料，只发布长度、时戳和内容摘要。

## 重新部署

目标为四卡 910B2、Qwen2.5-14B-Instruct BF16、已有 vLLM-Ascend 环境。版本、启动参数、KV 实测形状见 [platform.json](../results/2026-12-30-exp1-flex/raw/platform.json)。用新的私有运行目录。下例中 `$RUN` 是该目录的绝对路径，`$MODEL` 为固定版本模型目录，`$SHARE` 为原版 ShareGPT_V3_unfiltered_cleaned_split.json。预先在 `$RUN/ride-source` 放置 [RIDE](https://github.com/vLLM-HUST/ride/tree/babba3b4a2cc9c30eda9a55367a52940cd1dc023) 指定提交。已归档的三份输入可直接放到 `private/`，跳过语料重建。

```bash
python -B exp1-flex/assemble.py "$RUN"
mkdir -p "$RUN/private"
python -B ride-ppd/prepare_share.py "$SHARE" "$MODEL/tokenizer.json" "$RUN/private/share.gz"
python -B exp1-flex/contexts.py "$SHARE" "$MODEL/tokenizer.json" "$RUN/private/share.manifest.json" "$RUN/private/contexts.gz"
cd "$RUN"
# 若挂载点不同，先将 experiment.json 的 model 改成实际路径。
bash install.sh
source env.sh
python -B services.py start manager P0 P1 D0 D1
python -B manage.py start exp1
python -B -c 'from capture import ready;ready()'  # 等四个服务就绪
python -B receipt.py
python -Bu probe.py check01
python -B - <<'PY'
from verify import Path, read, verify, stamps
d=Path("out/check01")
rows,ev,m=read(d)
print(verify(rows,ev,m,stamps(d,rows)))
assert len(m["checks"])==14 and all(c["first"] and c["equal"]==16 for c in m["checks"])
PY
```

安装仅写入该目录的 `deps/`。环境脚本设置 PYTHONHASHSEED=216、加载 ATB，使用 RIDE Local 执行 Controller。RIDE 的身份、配置摘要和就绪状态见 `phases/exp1`。脚本沿用控制器角色名 ppd，五个实验组是固定路径诊断，均不查 PPD 动态标定表。

## 正式运行

先检查校验输出，再按以下顺序逐组运行。每个标识对应独立的会话缓存命名空间，禁止复用已有标识。每组结束后等待所有请求退出，再用四条独立短请求收回最后几个设备事件，正式观测窗口排除这些请求。使用 `pause` 文件可在组间暂停。

```bash
python -Bu campaign.py W2B1 W2C1 W2D1 W2E1
python -Bu campaign.py W2A1 W1A1 W1B1 W1C1 W1D1 W1E1
python -Bu campaign.py W2D2 W2C2 W1D2 W1C2
python -Bu campaign.py W1E2
python -Bu campaign.py W2F1
python -B manage.py stop exp1
python -B services.py stop manager P0 P1 D0 D1
```

`work.py` 固定抽样、到达与预算。`policy.py` 只看会话、当前轮和首轮长度。`controller.py` 通过 RIDE SDK 接收配置，直接调用四个服务。每个服务只有一个 TP1 worker。每次传输由 P 计算整个输入，P 的一次采样只用于完成生产者调用，D 导入缺失 KV 后再算最后一个输入位置产生用户首 token。本地路径直接生成全部输出，不调用传输。E 按是否长输入分开轮转，两类相差两个实例。每个会话始终在同一实例生成。

`connector.py` 以原生 HBM 命中为准。按完整历史块预先发送增量，D 分配页后若发现历史丢失，由 `recovery.py` 在已分配的位置仅补发缺口。诊断用独立 D 命名空间模拟该情况。若实际命中超出计划范围或出现抢占，该轮中止。跨轮可命中的完整块止于上一轮已经前向计算的最后位置。末个采样结果还未进入 KV。两个 P 使用相同的共享文件时钟和每次 256 KiB 的发送配额。正常运行仅保存本次传输所需的临时内存，跨轮缓存只在 HBM。

原始目录按 `exp1-flex-1230` 归档到原 CPU 工作区。保留 `private/`、`out/`、部署回执、复算代码和报告。以二进制复制并用 SHA-256 逐文件核验。公共归档只收录 `out/` 和核验后的配置及回执。勿复制 RPC 密钥、完整服务日志、语料或模型。


为区分会话分配和跨端执行，W2F1 只做一次位置匹配诊断。控制器保持原样，客户端通过已部署的 probe 模式显式指定 D 组的生成实例，所有请求走本地路径，audit 关闭。正常采样、预算、计时和校验与正式组相同。原始事件中的模式仍为 probe，case.json 另记 diagnostic=fixed-local。分析时检验每条请求的生成位置与 D 组一致，并确认全程没有网络载荷。这一对照只改变短会话的首轮执行路径。


## 版本及复测

主实验和 C、D、E 的复测使用 `d1980b4` 的驱动，组内仅等待所有校验通过才启动下一组。为匹配生成位置，W2F1 另放了当前版 `campaign.py` 和 `verify.py`。两版对 A–E 执行相同的操作。工作进程、控制器与传输实现全程保持不变，分析时对照平台回执复核这些源文件摘要。图表以固定首测为主，同时标出独立重放的结果。

`interruptions.csv` 按会话类型统计每条请求内相邻输出的最大间隔。第一个输出由 Prefill 产生，之后每个调度步骤只生成一个 token，故可把第 j 个 Decode 步骤与第 j 到 j+1 个输出之间的间隔对齐。same_step 指同一实例的同一步还处理了 W2 人工扩展会话的首轮。客户端时间还包含主机、排队与流式返回的影响。按输出序号关联不等于把整个间隔都归给设备计算。
