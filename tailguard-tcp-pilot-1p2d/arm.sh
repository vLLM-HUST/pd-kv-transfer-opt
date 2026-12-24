#!/usr/bin/env bash
set -eu
# Run on each allocated node. Requires a separate successful smoke test.
source ./env.sh
node=$1
arm=$2
: "${PILOT_P_HOST:?}" "${PILOT_D_HOST:?}"
case "$arm" in
    A) export PILOT_GBPS=5 PILOT_DELAY_MS=9.92726 ;;
    B) export PILOT_GBPS=1 PILOT_DELAY_MS=9.95240 ;;
    *) exit 2 ;;
esac
case "$node" in
    180) test "$VLLM_HOST_IP" = "$PILOT_P_HOST" ;;
    112) test "$VLLM_HOST_IP" = "$PILOT_D_HOST" ;;
    *) exit 2 ;;
esac
test -s smoke.pass
test ! -e "$arm"
if [ "$arm" = B ]; then test -s A/finished; fi
/usr/bin/python3 stop.py
mkdir "$arm"
mkdir "$arm/prior"
shopt -s nullglob
for f in events-*.jsonl master.log [PD]?.log aggregate.clock grant-*; do
    test -f "$f" || continue
    if [ "$arm" = B ]; then mv -- "$f" A/; else mv -- "$f" "$arm/prior/"; fi
done
sleep 8
if [ "$arm" = A ] && ! grep -q self.pilot_begin packages/vllm_ascend/worker/model_runner_v1.py; then /usr/bin/python3 telemetry.py packages; fi
if [ "$node" = 180 ]; then
    /usr/bin/python3 launch.py 180 P0
else
    /usr/bin/python3 launch.py 112 D0 D1
fi
for i in {1..180}; do
    if grep -q "Engine core initialization failed" [PD]?.log; then exit 1; fi
    if grep -q "256.00 GB" master.log && grep -q "Application startup complete" [PD]0.log; then
        if [ "$node" = 180 ] || grep -q "Application startup complete" D1.log; then
            date -u > "$arm/ready"
            break
        fi
    fi
    sleep 5
done
test -s "$arm/ready"
nohup /usr/bin/python3 sample.py "$arm" "$node" > "sample-$arm.log" 2>&1 </dev/null &
if [ "$node" = 112 ]; then
    curl --noproxy "*" --fail --retry-connrefused --retry 60 --retry-delay 5 -m 5 "http://$PILOT_P_HOST:44871/health"
    export PILOT_LOG="$ROOT/$arm/client.jsonl"
    python replay.py "$arm"
    date -u > "$arm/finished"
fi
