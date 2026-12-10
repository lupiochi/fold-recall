#!/bin/bash
# Usage (on a compute node): run_all.sh <viz dir> [workers]   -- renders every video and gallery image
VIZ=$1; NW=${2:-16}
HERE=$(cd "$(dirname "$0")" && pwd)
date "+%F %T $(hostname)"
for j in gallery_q25 gallery_q50 gallery_q75 shuffle learn; do
  echo "=== $(date '+%F %T') $j"; bash "$HERE/make_media.sh" "$VIZ" "$j" "$NW"
done
echo "=== $(date '+%F %T') ALL_DONE"
