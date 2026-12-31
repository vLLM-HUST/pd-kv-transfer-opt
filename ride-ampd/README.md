# 在 RIDE Local 上运行 AMPD

[实测报告与逐条记录](../results/2026-12-31-ride-ampd/) · [论文 §3、§4、§6](https://arxiv.org/pdf/2602.14516) · [原平台](../ride-ppd/)

## 在 CPU 复查发布数据

在仓库根目录用 Python 3.10 及以上版本运行，使用标准库，保留断言。

```bash
python -B ride-ampd/tests.py
python -B ride-ampd/analyze.py
```

第一条命令检查边界、费用与后移次数。第二条命令校验归档、工作负载和模型，重建逐次路由与出队决策，检查工作量和链路收发，重写报告目录中的 CSV。原始输入和生成文本均不随仓库发布。可用以下命令单独复查某轮。

```bash
python -B ride-ampd/evidence.py results/2026-12-31-ride-ampd/raw/out/probe04
```

## 复跑固定配置

在单个四卡容器内使用 [platform.json](../results/2026-12-31-ride-ampd/raw/platform.json) 所列的 vLLM-Ascend 环境。预先准备只属于本轮的空目录，放入指定版本的 RIDE 源码，复用原平台的 ShareGPT 随机抽样。修改模型路径时在安装和启动前一并更新生成目录中的 experiment.json。固定端口仅监听回环地址，使用前应确认四张卡与端口空闲。

```bash
export RUN=/workspace/ampd-repro
mkdir -m 700 "$RUN" && mkdir "$RUN/private"
python -B ride-ampd/assemble.py "$RUN"
git clone https://github.com/vLLM-HUST/ride.git "$RUN/ride-source"
git -C "$RUN/ride-source" checkout babba3b4a2cc9c30eda9a55367a52940cd1dc023
python -B ride-ppd/prepare_share.py "$SHAREGPT_JSON" /data/shared_upload/Qwen2.5-14B-Instruct/tokenizer.json "$RUN/private/share.gz"
cd "$RUN"
bash install.sh
source env.sh
python -B services.py start manager P0 P1 D0 D1
until python -B -c 'import capture; capture.ready()'; do sleep 5; done
python -B receipt.py
python -B manage.py start guarded
python -B numerical.py exact04
python -B exercise.py probe probe04
python -B exercise.py overlap overlap02
python -B exercise.py concurrent concurrent01
python -B evidence.py out/probe04 out/exact04 out/overlap02 out/concurrent01
python -B exercise.py profile prof06
python -B fit.py out/prof06 model.json
```

检查四个日志和留出误差。只在同一硬件、分图、模型和链路配置下复用 model.json。RIDE 在控制器启动时校验模型摘要，重新拟合后重启控制器。以下命令在同一个 shell 继续执行。

```bash
python -B manage.py stop guarded
python -B manage.py start calibrated6
python -B exercise.py short order04
python -B exercise.py pressure pressure03
python -B evidence.py out/order04 out/pressure03
python -B exercise.py ampd share03
python -B evidence.py out/share03
python -B manage.py stop calibrated6
python -B services.py stop P0 P1 D0 D1 manager
```

每轮使用全新字母数字名称，开头重置统计与会话，缓存按轮次与会话隔离。完成后复制 out、experiment.json、platform.json、model.json、phases 下的 config.json 和 ready.json 到 CPU 归档。若中途异常，丢弃整轮，停止本轮服务，保留简短故障记录，在空目录重新启动。中断时不可复用旧页号。

## 切换策略和边界

- `exercise.py ampd <arm>` 使用固定的 100 个会话。新一轮只在上一轮返回后发出，历史由本轮生成结果构成。
- `exercise.py pd <arm>` 与 `exercise.py static <arm>` 可在这条传输路径上分别强制全部远端或仅首轮远端，使用 FIFO。它们用于路径诊断。原有 PPD 各组应从原目录运行，历史缓存位置和回传方向有区别。
- `exercise.py short` 控制路由、使用真实队列和时钟。`exercise.py pressure` 只改变到达和长度，保留算法在线决策。两者均单列为机制验证。
- [policy.py](policy.py) 实现两条算法，入口为 Coordinator.admit、choose 和 reorder。[controller.py](controller.py) 通过 RIDE 的 ppd 插件加载，负责会话、反馈、出队和交接。[scheduler.py](scheduler.py) 控制 D 本地 Prefill 优先级与 HBM 引用。[connector.py](connector.py) 和 [wire.py](wire.py) 实现按需读回及增量传输。所有源码组装在独立运行目录中，不改动已安装的 vLLM。
- 单机 TP1、单个请求单次完成 Prefill。输入总长度上限 4,096，输入加输出上限 8,192。模型只为历史 0–2,112、实际 Prefill 步长 5–1,920 的目标范围准备，其中最小实测图档位为 8。测试覆盖范围见报告。超出范围、发生抢占或丢页时本轮失效。修改模型、图档、并行度或传输条件应重新标定，并更新硬性检查。
