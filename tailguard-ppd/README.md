# 在 Ascend 上复现实验中的 PPD 路由

[实验记录与技术报告](../results/2026-12-24-ppd-2p2d/) · [原系统与数据要求](../results/2026-12-23-tailguard-30-2p2d/README.md)

服务沿用两套 TP2/EP2 的 P 和 D、双侧独立 Mooncake 和 Host TCP。与已有 30 会话实验共用服务脚本、replay.py 和私有输入。部署时将本目录的运行脚本和 upstream/ppd_decision_engine.py 放在 D 侧 replay.py 旁，保留服务目录下的配置。运行须先确定两端无其他实验占用，发送端四进程共享限速设为 1 Gbps。不要把凭据、服务日志、模型和原始输入放进结果目录。

## 复现修正后的三组实验

[双侧混合缓存与验证方法](../results/2026-12-24-ppd-2p2d/session-method.md) · [修正后的正式结果](../results/2026-12-24-ppd-2p2d/session-report.md)

在原环境的私有目录使用冻结的 packages，P 和 D 都需放置 session_cache.py、packed_state.py、state_probe.py、consumer_overlay.py 及其依赖。两端原始 Store 布局、模型、限速和运行脚本不变。以下文件开关在实例启动前设置。两侧均开启 pack_state，均关闭 audit_pages 和 local_phase。D 的 d_store_policy 为 native，align_local 打开。以下每条命令按注释在相应节点执行。

```sh
# P 节点。180 是冻结启动器中的 producer 角色名。
python3 -B consumer_overlay.py packages sess3 --audit --sync --boundary --holes --graphs --session
cp sess3/manifest.json deployment.json
touch pack_state
PYTHONPATH="$ROOT/sess3:$PYTHONPATH" python -B launch.py 180 P0 P1

# D 节点。cohort、small 和 repair 仅安装可选代码，正式实验没有开启它们。
python3 -B consumer_overlay.py packages sess3 --audit --sync --boundary --holes --graphs --session --cohort --small --repair
cp sess3/manifest.json deployment.json
touch pack_state align_local
PYTHONPATH="$ROOT/sess3:$PYTHONPATH" python -B graph_variant.py

# 服务就绪后在 D 端运行。改名重跑时保持表目录与 --profile 一致。
python -Bu profile_pair.py scgF huge_paste@1,huge_paste@2,huge_paste@0.5 2100 --original --dest scPackTable --reverse --cache-v2
python -Bu profile_pair.py scgFq huge_paste@4 2106 --seed 217 --original --dest scPackTable --cache-v2
python -Bu driver.py scStatic static 651 --reserve 169 --original --design cold --cache-v2 --profile scPackTable
# 本次在这里重启两端释放旧池对象，仍加载相同的 sess3。每轮用独立隔离键。
python -Bu driver.py scPD pd 652 --reserve 169 --original --design cold --cache-v2 --profile scPackTable
python -Bu driver.py scDynamic dynamic 653 --reserve 169 --original --design cold --cache-v2 --profile scPackTable
```

无需 NPU 的复核可在仓库根目录运行 `python -B tailguard-ppd/test_session_cache.py` 和 `python -B tailguard-ppd/reproduce.py`。后者重算全部已发表的 CPU 表。只核对本次结果时，按顺序执行 session_audit.py、session_metrics.py 和 session_compare.py。保留 Python 断言。完整原始事件、配置、输入摘要和双 rank 回执位于结果目录的 raw 下。私有输入和模型另存。

## 旧版实验的复现配置

下列命令用于复核历史数据。D 使用 consumer_overlay.py 从冻结的 packages 生成私有副本，在载入服务前将 layer4 放到 PYTHONPATH 首位。启动时开启 align_local，d_store_policy 内容为 native。audit_pages 只在数值诊断时创建，正式阶段移除。启动与收尾沿用私有服务脚本。

```sh
python3 -B consumer_overlay.py packages layer4 --audit --sync
touch align_local
printf 'native\n' > d_store_policy
# 启动 P 和 D，确认健康后用新名称重跑。旧结果目录不可复用。
python -Bu profile_pair.py agrid huge_paste@1,huge_paste@2,huge_paste@0.5 1200 --dest aprofiles --reverse
python -Bu driver.py dynfix dynamic 367 --profile aprofiles --reserve 169
python -Bu driver.py stfix static 368 --reserve 169
python -Bu driver.py pdfix pd 369 --reserve 169
python -Bu profile_pair.py papergrid mid_paste@1,big_paste@1,mid_bal@1,mid_paste@0.5,big_paste@0.5,huge_paste@4 1300 --dest aprofiles --seed 212
python -Bu profile_pair.py lasttab mid_bal@0.5 1312 --dest aprofiles --seed 218
```

- 每轮在服务目录新建 out/轮名，第二个输入 token 在每轮替换成一个新值，轮内保持不变。使用相同原始输入和目标哈希核对计划。跨轮复用既有服务进程。
- 每个会话首条都走 P。warm 单计 30 条首请求，等齐后停 5 秒，再测原来 200 条续轮。cold 取消统一等待，从首条开始计时。每个客户端仍要等上条完成并等待实际工具间隔。
- static 在续轮直送 D，pd 全部经 P。dynamic 将本轮输入与上一轮已完成的输入和输出求公共前缀，取余下的长度，输出预算沿用请求的 max_tokens，然后用[上游决策引擎](upstream/)和实测表。literal 模拟上游数字 prompt 入口的估长。两者均由既有客户端维护真实会话。paper 搭配 --threshold 0 可隔离实现中的短请求规则。
- profile_pair.py 只为将要访问的格子校准一对端点。先后顺序交替，以相同种子生成到达和固定长度序列。每个端点的 result.json 按 config、workload、qps 拼成上游文件名。原始记录保留首轮、续轮、实际到达、各 token 时刻及决策。
- snapshot.py 以已完成轮次为单位导出脱敏原始时序。D 上执行 `python3 snapshot.py D 批号 轮名 ...`，将 dump/批号/index.json 传至 P 上 `python3 snapshot.py P 批号` 的标准输入，再将两端的压缩包分别校验后解包到 CPU 上 raw/批号。哈希清单记录导出时的源文件版本。
