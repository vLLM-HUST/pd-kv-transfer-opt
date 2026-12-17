param([string]$arm,[string]$node,[Parameter(Mandatory)][string]$ip)
$cli = if ($env:CODER_CLI) { $env:CODER_CLI } else { "coder" }
$url = $env:CODER_URL
$worker = [Environment]::GetEnvironmentVariable("PD_CODER_$node")
$cpu = $env:PD_CODER_CPU
if (!$url -or !$worker -or !$cpu) { throw "Set CODER_URL, PD_CODER_$node and PD_CODER_CPU" }
$challenge=[guid]::NewGuid().ToString("N")
$b=[Convert]::ToBase64String([IO.File]::ReadAllBytes("$PSScriptRoot/../round2/measure_clock.py"))
$r="rdma-overhead-r6-20261217-r1"
$port=& $cli --url $url ssh --disable-autostart "$worker" -- "cd /var/tmp/$r && echo $b|base64 -d >code/clock.py; nohup setsid python3 code/clock.py $ip $challenge </dev/null >$arm/clock.log 2>&1 & sleep 1; head -1 $arm/clock.log"
if ($port -notmatch '^\d+$') {throw 'clock unavailable'}
& $cli --url $url ssh --disable-autostart "$cpu" -- "cd /root/pd-kv-transfer/runs/$r && echo $b|base64 -d >code/clock$node.py; python3 code/clock$node.py $ip $challenge --port $port >$arm/clock-$node-after.jsonl && wc -l $arm/clock-$node-after.jsonl"
