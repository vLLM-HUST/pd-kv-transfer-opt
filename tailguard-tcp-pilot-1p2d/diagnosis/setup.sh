#!/usr/bin/env bash
# Run after copying the parent pilot scripts and the Round 4 patch into a fresh private directory.
set -eu
sed -i 's/tailguard-1222/tailguard-diag/g' env.sh
sed -i 's/\[1,5\]/[1,2]/g' launch.py sample.py
bash prepare.sh "$1" "$PWD/apply_teacher_forcing_patch.py"
python3 telemetry.py packages
python3 instrument.py packages "$1"
python3 extra.py
bash gate.sh
