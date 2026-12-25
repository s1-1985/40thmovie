#!/bin/bash
# usage: run.sh WORK SAMPLES SCALE   (preview: 4 0.5, final: 16 1.0).  Four independent single-thread workers.
set -e; W=$1; C=$W/code; export LP_NUM_THREADS=1 OMP_NUM_THREADS=1; NF=$(python -c "import sys; sys.path.insert(0,'$C'); import scenes; print(int(scenes.KEYS[-1][0]*24)+1)")
O=$W/frames; rm -rf "$O" "${O}_png"; mkdir -p "$O"
for w in 0 1 2 3; do python "$C/render.py" "$W" $w:$NF:4 $2 "$O" $3 & done; wait
for w in 0 1 2 3; do python "$C/post.py" "$O" "${O}_png" $w/4 & done; wait      # grade only after every worker has finished
ffmpeg -v error -y -framerate 24 -i "${O}_png/%04d.png" -c:v libx264 -preset slow -crf 16 -pix_fmt yuv420p -movflags +faststart "$W/dive.mp4"
