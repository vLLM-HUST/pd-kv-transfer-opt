# 实机运行版本与恢复方式

主实验和只传缺失 KV 的诊断使用独立的控制器、配置和结果目录。按结果中的 [环境回执](../results/2026-12-28-ride-ppd/raw/platform.json)核对软件包、模型索引、每实例 129,792 token 的 KV 容量以及外部依赖。RIDE 的控制器版本可由每组 `begin.config` 关联到 [phases 下的 ready.json](../results/2026-12-28-ride-ppd/raw/phases/)。管理器进程常驻，切换策略时不重启模型。

## 哪些文件在什么时候变过

| 实机文件清单 | 仓库中的对应版本 | 用途 |
|---|---|---|
| [初始版本](../results/2026-12-28-ride-ppd/raw/deployment.sha256) | [a2d0b91](https://github.com/vLLM-HUST/pd-kv-transfer-opt/tree/a2d0b91ef7d9a3f2fa5a9624954c43f803224b45/ride-ppd) | 交接、干扰测试和早期标定 |
| [按需标定版本](../results/2026-12-28-ride-ppd/raw/main-deployment.sha256) | [a560cef](https://github.com/vLLM-HUST/pd-kv-transfer-opt/tree/a560cef9f1df80bb8d56a13f31d3d4ba2161b505/ride-ppd)，下述两文件取 7ddd7eb | 发布独立表项和缺项回执 |
| [流结束处理修正版](../results/2026-12-28-ride-ppd/raw/stream-deployment.sha256) | [450384d](https://github.com/vLLM-HUST/pd-kv-transfer-opt/tree/450384dad0589565a65324afe40d2597b286e4ab/ride-ppd)，下述两文件取 7ddd7eb | 重新测量 grid218、完成后续标定与 ShareGPT 正式对照 |

后两份清单内的 `subset.py` 与 `ride_ppd/summarize.py` 来自 [7ddd7eb](https://github.com/vLLM-HUST/pd-kv-transfer-opt/tree/7ddd7eb740cd5503bae9adedfbc6f83d7acf6af5/ride-ppd)。清单记录部署目录在各时点的文件摘要。已有进程继续使用启动时的代码，四个模型服务在主实验期间未重启。三个版本中的 vLLM 连接器和 TCP 数据通路逐字节相同。以下命令在单独新目录中恢复修正后的部署文件，适用于 Linux 或 WSL。

```bash
target=$(mktemp -d)
git archive 450384dad0589565a65324afe40d2597b286e4ab ride-ppd | tar -x -C "$target"
git archive 7ddd7eb740cd5503bae9adedfbc6f83d7acf6af5 ride-ppd/subset.py ride-ppd/ride_ppd/summarize.py | tar -x -C "$target"
manifest=$PWD/results/2026-12-28-ride-ppd/raw/stream-deployment.sha256
ln -s /path/to/vllm-ppd "$target/ride-ppd/upstream"
(cd "$target/ride-ppd" && sha256sum -c "$manifest")
```

## 一次传输结束报错的处理

[被拒绝的那一轮](../results/2026-12-28-ride-ppd/raw/rejected/grid218.stream.json)记录了客户端和控制器的结束时刻。客户端已读到该请求的 1,024 个生成 token 和 SSE 结束帧，控制器在 HTTP 流收尾时发现连接已关闭。整组作废。修正后的客户端等待剩余空白和 HTTP EOF，再复用连接。计时仍截止于 SSE 结束帧。测试用本地 HTTP 服务特意推迟 50 ms 发送 EOF，核对两个时间边界和连续请求复用同一连接。

[重新测量的 grid218](../results/2026-12-28-ride-ppd/raw/out/grid218/case.json)在相同的输入、种子、窗口下使用了新缓存前缀。`cache_restart` 是失败回执的摘要。CPU 端复核会拒绝把前一轮事件当作最终结果。其余已正常完成的配对保留。ShareGPT 的 PD 与 Static 另有整组重复测量，用于核对流处理变化与一般测量波动合起来有多大。
