#!/bin/sh
set -eu
root=/Users/jiqiyu/Desktop/Daily_HRV
release="$root/analysis/v46_release_20261124"
image=sha256:5e1b4e0ebbbc9dc9b2b2f5c2e3b1a2bc2b595eb08e22086ef859012eaefefd17
mkdir -p "$release/independent_logs"
for pid in P16 P1 P2 P3 P4 P5 P6 P7 P8 P9 P10 P11 P12 P13 P14 P15 P17 P18 P19 P20; do
  if [ -f "$release/independent_receipts/$pid.json" ]; then
    printf '%s already verified\n' "$pid"
    continue
  fi
  printf '%s started\n' "$pid"
  docker run --rm --network none --read-only --tmpfs /tmp:rw,size=1073741824 \
    --mount "type=bind,source=$root,target=$root,readonly" \
    --mount "type=bind,source=$release,target=/release" \
    -e PYTHONDONTWRITEBYTECODE=1 -e MPLCONFIGDIR=/tmp/mpl \
    -e HRV_RELEASE_DIR=/release -e HRV_ZIP_LEVEL=1 \
    -e "PYTHONPATH=$root/analysis/ecg_gt_comprehensive_20261113/rawslot_highpass_20261123/src" \
    -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 "$image" \
    python -u -B /release/build_independent.py "$pid" > "$release/independent_logs/$pid.log" 2>&1
  printf '%s verified\n' "$pid"
done
