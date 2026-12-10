#!/bin/bash
# Usage (on a compute node): make_media.sh <viz dir> <job> <workers> [frame limit]
# prep -> ray-trace the frames with <workers> PyMOL processes -> hstack the panels -> H.264 (video jobs) or PNG (gallery jobs).
# Needs the conda env `pymol` (PyMOL 2.5 + numpy) and ffmpeg on the node.
set -uo pipefail
VIZ=$1; JOB=$2; NW=${3:-8}
HERE=$(cd "$(dirname "$0")" && pwd)
PY=$HOME/miniconda3/envs/pymol/bin/python
$PY "$HERE/render_pymol.py" prep --job "$JOB" --viz "$VIZ" || exit 2
render() {
  pids=()
  for ((i=0;i<NW;i++)); do
    $PY "$HERE/render_pymol.py" frames --job "$JOB" --viz "$VIZ" --part $i --of $NW > "$VIZ/work/$JOB.part$i.log" 2>&1 </dev/null &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
}
# render, measure the real extent of the picture, correct the camera distance, repeat (at most 3 renders)
for round in 1 2 3; do
  render
  $PY "$HERE/render_pymol.py" measure --job "$JOB" --viz "$VIZ" && break
done
F=$VIZ/frames/$JOB
NP=$($PY -c "import json;print(len(json.load(open('$VIZ/work/$JOB.plan.json'))['panels']))")
NF=$($PY -c "import json;print(len(json.load(open('$VIZ/work/$JOB.plan.json'))['timeline']))")
echo "rendered $(ls $F/${JOB}_p0_*.png | wc -l) of $NF frames"
inputs=(); for ((k=0;k<NP;k++)); do inputs+=(-framerate 30 -i "$F/${JOB}_p${k}_%04d.png"); done
if [ "$NF" -gt 1 ]; then
  /usr/bin/ffmpeg -y -loglevel error "${inputs[@]}" -filter_complex "hstack=inputs=$NP,format=yuv420p" -c:v libx264 -crf 22 -preset slow -r 30 -an -movflags +faststart "$VIZ/$JOB.mp4"
  inputs0=(); for ((k=0;k<NP;k++)); do inputs0+=(-i "$F/${JOB}_p${k}_0000.png"); done
  /usr/bin/ffmpeg -y -loglevel error "${inputs0[@]}" -filter_complex "hstack=inputs=$NP" -frames:v 1 "$VIZ/$JOB.png"
else
  inputs0=(); for ((k=0;k<NP;k++)); do inputs0+=(-i "$F/${JOB}_p${k}_0000.png"); done
  /usr/bin/ffmpeg -y -loglevel error "${inputs0[@]}" -filter_complex "hstack=inputs=$NP" -frames:v 1 "$VIZ/$JOB.png"
fi
ls -la "$VIZ/$JOB".*
