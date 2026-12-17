#!/usr/bin/env bash
# Downloads the NYUv2 *labeled* subset (1449 RGB-D frames, ~2.8 GB) and the
# official train/test split (795 / 654). The 654 test frames ARE the Eigen test split.
# `wget -c` resumes if the download is interrupted.
set -euo pipefail
OUT="${1:-data/raw}"
mkdir -p "$OUT"
wget -c -O "$OUT/nyu_depth_v2_labeled.mat" \
  http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat
wget -c -O "$OUT/splits.mat" \
  http://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat
ls -lh "$OUT"
