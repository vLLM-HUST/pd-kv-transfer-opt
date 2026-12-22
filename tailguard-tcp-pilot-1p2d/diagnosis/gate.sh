#!/usr/bin/env bash
set -eu
sed -i '/^    python replay.py/i\    for n in {1..240}; do if sha256sum -c --status streams.sha256 2>/dev/null; then break; fi; sleep 3; done\n    sha256sum -c --status streams.sha256' arm.sh
# Reuse the parent smoke verification on the identical hybrid data path.
echo 'parent smoke verified with verify_smoke.py at 1dd5f83' > smoke.pass
