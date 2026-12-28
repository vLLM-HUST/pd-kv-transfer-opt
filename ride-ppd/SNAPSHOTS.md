# 实机运行版本与恢复方式

主实验和只传缺失 KV 的诊断使用独立的控制器、配置和结果目录。按结果中的 [环境回执](../results/2026-12-28-ride-ppd/raw/platform.json)核对软件包、模型索引、每实例 129,792 token 的 KV 容量以及外部依赖。RIDE 的控制器版本可由每组 `begin.config` 关联到 [phases 下的 ready.json](../results/2026-12-28-ride-ppd/raw/phases/)。管理器进程常驻，切换策略时不重启模型。

## 哪些文件在什么时候变过

| 实机文件清单 | 仓库中的对应版本 | 用途 |
|---|---|---|
| [初始版本](../results/2026-12-28-ride-ppd/raw/deployment.sha256) | [a2d0b91](https://github.com/vLLM-HUST/pd-kv-transfer-opt/tree/a2d0b91ef7d9a3f2fa5a9624954c43f803224b45/ride-ppd) | 交接、干扰测试和早期标定 |
| [按需标定版本](../results/2026-12-28-ride-ppd/raw/main-deployment.sha256) | [a560cef](https://github.com/vLLM-HUST/pd-kv-transfer-opt/tree/a560cef9f1df80bb8d56a13f31d3d4ba2161b505/ride-ppd)，下述两文件取 7ddd7eb | 发布独立表项和缺项回执 |
| [流结束处理修正版](../results/2026-12-28-ride-ppd/raw/stream-deployment.sha256) | [450384d](https://github.com/vLLM-HUST/pd-kv-transfer-opt/tree/450384dad0589565a65324afe40d2597b286e4ab/ride-ppd)，下述两文件取 7ddd7eb | 重新测量 grid218、完成后续标定与 ShareGPT 正式对照 |

后两份清单内的 `subset.py` 与 `ride_ppd/summarize.py` 来自 [7ddd7eb](https://github.com/vLLM-HUST/pd-kv-transfer-opt/tree/7ddd7eb740cd5503bae9adedfbc6f83d7acf6af5/ride-ppd)。清单记录部署目录在各时点的文件摘要。已有进程继续使用启动时的代码，四个模型服务在主实验期间未重启。三个版本中的 vLLM 连接器和 TCP 数据通路逐字节相同。以下命令在单独新目录中恢复修正后的部署文件，适用于 Linux 或 WSL。两份上游文件在实机部署清单中保留了 Windows 检出时的 CRLF。Linux 检出时通常为 LF。上游代码按环境回执统一为 LF 后核对，本项目文件按原始字节核对。

```bash
target=$(mktemp -d)
git archive 450384dad0589565a65324afe40d2597b286e4ab ride-ppd | tar -x -C "$target"
git archive 7ddd7eb740cd5503bae9adedfbc6f83d7acf6af5 ride-ppd/subset.py ride-ppd/ride_ppd/summarize.py | tar -x -C "$target"
manifest=$PWD/results/2026-12-28-ride-ppd/raw/stream-deployment.sha256
ln -s /path/to/vllm-ppd "$target/ride-ppd/upstream"
(cd "$target/ride-ppd" && grep -v '  upstream/' "$manifest" | sha256sum -c -)
python - "$target/ride-ppd/upstream" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
receipt = pathlib.Path("results/2026-12-28-ride-ppd/raw/platform.json")
for name, digest in json.loads(receipt.read_bytes())["upstream"].items():
    src = (root/name).read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(src).hexdigest() == digest, name
    print("OK", name)
PY
```

## 只传缺失位置的版本

运行完所有标定与三策略对照，再停掉四个模型实例。在 [71a21ab](https://github.com/vLLM-HUST/pd-kv-transfer-opt/tree/71a21ab56d216a074b09ecc8a1096092b5f4add8/ride-ppd) 版本下重启四个服务，保留同一个 RIDE manager。新的[部署摘要](../results/2026-12-28-ride-ppd/raw/resident-deployment.sha256)按上节方式复核。两次启动的[软件、模型与显存容量回执](../results/2026-12-28-ride-ppd/raw/resident-platform.json)逐项一致。

`manage.py start resident --resident-suffix` 创建独立 [Controller](../results/2026-12-28-ride-ppd/raw/phases/resident/ready.json)。该配置只允许 probe 和 PD，禁止用它采集 PPD 的对照端点或加载查找表。运行标记、打包起止位置、传输字节和 D 上实际命中须逐条吻合。P 从首个预计缺失位置起打包，跳过 D 会重算的末位置，保留所有层和完整精度。具体适用条件见[工作负载与传输检查](../results/2026-12-28-ride-ppd/traffic.md)。

## 客户端如何处理流结束

[被拒绝的那一轮](../results/2026-12-28-ride-ppd/raw/rejected/grid218.stream.json)记录了客户端和控制器的结束时刻。客户端已读到该请求的 1,024 个生成 token 和 SSE 结束帧，控制器在 HTTP 流收尾时发现连接已关闭。整组作废。修正后的客户端等待剩余空白和 HTTP EOF，再复用连接。计时仍截止于 SSE 结束帧。测试用本地 HTTP 服务特意推迟 50 ms 发送 EOF，核对两个时间边界和连续请求复用同一连接。

[重新测量的 grid218](../results/2026-12-28-ride-ppd/raw/out/grid218/case.json)在相同的输入、种子、窗口下使用了新缓存前缀。`cache_restart` 是失败回执的摘要。CPU 端复核会拒绝把前一轮事件当作最终结果。其余已正常完成的配对保留。ShareGPT 的 PD 使用更新的客户端独立重复了一组，见[客户端对照](../results/2026-12-28-ride-ppd/tables/client_checks.csv)。

## Controller 到模型服务的连接何时回收

另一次 [Static 复测](../results/2026-12-28-ride-ppd/raw/rejected/rerun1r001.idle.json)中，请求 `rerun1r001-83-7` 在发往 D1 后 1.421 ms 遇到 `ServerDisconnectedError`。这条请求没有 worker 计算事件。同一实例此前有一条连接约 5.001 秒前完成传输。vLLM 的 HTTP 服务默认在 5 秒后关闭空闲连接，而 aiohttp 的连接池默认保留 15 秒。原请求缺少套接字标识，单看时间无法定位是哪一条连接。

为单独验证这个风险，[http_idle.py](http_idle.py) 对同一监听端口发出不触发模型执行的 POST /health。正常返回 405，统计的是是否收到预期 HTTP 响应。[原始探针](../results/2026-12-28-ride-ppd/raw/http-idle.json)覆盖 0.2 秒、3 秒和 5 秒附近的空闲时间，交叉比较两种连接池配置，各 36 次。默认配置有 4 次相同异常，均复用了已空闲 4.999 至 5.001 秒的连接。将 Controller 到后端的空闲池上限改为 2 秒后，36 次全部收到预期响应，3 次短间隔请求正常复用了连接。该测试集中在超时边界，4/36 不代表推理请求的故障率。

出错整组未进入表格。随后用同一 [45 项表](../results/2026-12-28-ride-ppd/raw/keeptable/subset.json)及同一批会话，从头做三组对照。没有增加单条推理重试，也未缩短请求超时或更改到达时刻。[修正后的部署清单](../results/2026-12-28-ride-ppd/raw/keep-deployment.sha256)与上一版仅 `ride_ppd/controller.py` 不同。要恢复这个文件，在上述恢复的工作目录将 `TCPConnector(limit=0)` 替换成 `TCPConnector(limit=0, keepalive_timeout=2.0)`，按新清单校验。修正前已正常完成的测量用作复核。两端点标定中没有任何包含连接错误的样本。
