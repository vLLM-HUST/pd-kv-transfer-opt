#!/usr/bin/env bash
# Run under the pilot root. Supply the Round 4 patch script as argument 2.
set -eu
source ./env.sh
case "$1" in 180|112) ;; *) exit 2;; esac
test ! -e packages
test -s "$2"
test -s api.key
stage=$(mktemp -d "$ROOT/stage.XXXXXXXX")
cp -r "$S/vllm" "$S/vllm_ascend" "$stage/"
python patch.py "$stage"
python "$2" "$stage"
python align.py "$stage"
if [ "$1" = 112 ]; then python scheduler_compat.py "$stage"; fi
mv "$stage" packages
# arm.sh adds telemetry after smoke validation.
