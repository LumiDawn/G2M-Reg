#!/usr/bin/env bash
set -euo pipefail
root=${1:?Usage: bash tools/prepare_low_overlap.sh INDOOR_ROOT [PointDSC_3DLoMatch.pkl]}
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
if [ "$#" -ge 2 ]; then
  cp -- "$2" "$tmp"
else
  curl -fL --retry 2 https://raw.githubusercontent.com/XuyangBai/PointDSC/master/misc/3DLoMatch.pkl -o "$tmp"
fi
echo "7a48383360357944fe6b6ad1f69f00152bdf528ff1148407d0d533e3593ed87c  $tmp" | sha256sum -c -
python tools/prepare_data.py --dataset 3dlomatch --descriptor fpfh --data_root "$root" --trusted_metadata_pickle "$tmp"
