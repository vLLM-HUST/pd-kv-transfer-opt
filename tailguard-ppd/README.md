# 在 Ascend 上复现实验中的 PPD 路由

[实验记录与技术报告](../results/2026-12-24-ppd-2p2d/) · [原系统与数据要求](../results/2026-12-23-tailguard-30-2p2d/README.md)

服务沿用两套 TP2/EP2 的 P 和 D、双侧独立 Mooncake 和 Host TCP。与已有 30 会话实验共用服务脚本、replay.py 和私有输入。部署时将本目录的运行脚本和 upstream/ppd_decision_engine.py 放在 D 侧 replay.py 旁，保留服务目录下的配置。运行须先确定两端无其他实验占用，发送端四进程共享限速设为 1 Gbps。不要把凭据、服务日志、模型和原始输入放进结果目录。

以下是正式测量用的配置。D 使用 consumer_overlay.py 从冻结的 packages 生成私有副本，在载入服务前将 layer4 放到 PYTHONPATH 首位。启动时开启 align_local，d_store_policy 内容为 native。audit_pages 只在数值诊断时创建，正式阶段移除。启动与收尾沿用私有服务脚本。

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
