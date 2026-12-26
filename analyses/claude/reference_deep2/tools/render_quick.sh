#!/bin/bash
# runsi.sh WORK SAMPLES SCALE OUTNAME : render with 4 workers, grade, mp4
W=$1; C=$W/code; export LP_NUM_THREADS=1 OMP_NUM_THREADS=1; NF=$(python3 -c "import sys; sys.path.insert(0,'$C'); import scenes; print(int(scenes.KEYS[-1][0]*24)+1)")
O=$W/fr_$4; mkdir -p "$O" "${O}_png"; for w in 0 1 2 3; do python3 "$C/render.py" "$W" $w:$NF:4 $2 "$O" $3 & done; wait
for w in 0 1 2 3; do python3 "$C/post.py" "$O" "${O}_png" $w/4 & done; wait
ffmpeg -v error -y -framerate 24 -i "${O}_png/%04d.png" -c:v libx264 -preset veryfast -crf 16 -pix_fmt yuv420p "$W/$4.mp4"; echo "$4 $NF frames"
