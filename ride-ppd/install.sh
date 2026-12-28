#!/bin/bash
# Run in the experiment directory. Use a private target so the NPU venv is unchanged.
set -eu
source ./env.sh
: "${RIDE_DIR:?point to a checkout of ride-control-plane}"
python -m pip install --disable-pip-version-check --no-index --no-deps --no-build-isolation --target "$ROOT/deps" "$RIDE_DIR" .
python - <<'PY'
from importlib.metadata import entry_points, version
import ride.sdk
print("RIDE", version("ride-control-plane"), "protocol", ride.sdk.PROTOCOL_VERSION)
(plug,) = entry_points(group="ride.controllers", name="ppd")
print(plug.load())
PY
