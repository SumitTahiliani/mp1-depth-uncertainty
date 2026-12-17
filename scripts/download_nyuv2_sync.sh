#!/usr/bin/env bash
# Downloads the BTS/AdaBins NYUv2 training split (~24k raw Kinect frames) + file list.
#   sync.zip : Google Drive id from the BTS README (cleinc/bts, pytorch/README.md)
#   filelist : train_test_inputs/nyudepthv2_train_files_with_gt.txt from the BTS repo
# Size is not stated by BTS: check free disk space first (expect tens of GB).
#
# Usage: bash scripts/download_nyuv2_sync.sh [OUT_DIR]   (default: data)
# Result: OUT_DIR/sync/<scene>/{rgb_XXXXX.jpg, sync_depth_XXXXX.png}
#         OUT_DIR/nyudepthv2_train_files_with_gt.txt
#
# If gdown fails with "too many users have viewed or downloaded": open the Drive
# link in a browser, "Add shortcut to Drive" / make a copy in your own Drive, and
# copy it from there (on Colab: mount Drive and `cp`).
set -euo pipefail
OUT="${1:-data}"
mkdir -p "$OUT"

wget -c -O "$OUT/nyudepthv2_train_files_with_gt.txt" \
  https://raw.githubusercontent.com/cleinc/bts/master/train_test_inputs/nyudepthv2_train_files_with_gt.txt
echo "file list lines: $(wc -l < "$OUT/nyudepthv2_train_files_with_gt.txt")"

if [ ! -f "$OUT/sync.zip" ]; then
  uvx gdown 1AysroWpfISmm-yRFGBgFTrLy6FjQwvwP -O "$OUT/sync.zip"
fi
unzip -q -n "$OUT/sync.zip" -d "$OUT"
ls "$OUT/sync" | head -3
echo "rgb files: $(find "$OUT/sync" -name 'rgb_*.jpg' | wc -l)"
