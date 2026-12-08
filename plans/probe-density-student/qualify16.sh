#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"
pkg="$repo/plans/probe-density-student/replay"
dest="${1:?Supply the path to the completed 16-bit build}"
data="${2:-$repo/.tmp_o/ws_hub/water_data}"
for option in timing compare test memcheck; do
    split=valid
    mode="$option"
    if [[ "$option" == test ]]; then mode=compare; split=teacher-test; fi
    python3 "$pkg/verify.py" "$mode" --bin "$dest" --xyz "$data/$split.xyz" --out "$dest/verify-$option"
done
