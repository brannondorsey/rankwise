#!/usr/bin/env bash
# Times `magick FRAMES -evaluate-sequence median` with stock ImageMagick 7 and with the
# rankwise patch, and checks the outputs are identical. MAGICK_THREAD_LIMIT sets threads.
#   bench.sh MAGICK_BASE MAGICK_RW DIR_WITH_FRAMES
set -euo pipefail
BASE=$1; RW=$2; DIR=$3; OUT=$(mktemp -d)
t() { local best=999; for i in 1 2; do local t0=$(date +%s.%N); "$@"; local d=$(echo "$(date +%s.%N) - $t0" | bc); best=$(echo "if ($d < $best) $d else $best" | bc); done; echo $best; }
for ext in ppm png; do
  ls $DIR/*.$ext >/dev/null 2>&1 || continue
  n=$(ls $DIR/*.$ext | wc -l)
  for th in ${THREADS:-1 4}; do
    export MAGICK_THREAD_LIMIT=$th
    io=$(t "$BASE" $DIR/*.$ext -evaluate-sequence mean $OUT/mean.$ext)
    a=$(t "$BASE" $DIR/*.$ext -evaluate-sequence median $OUT/base.$ext)
    b=$(t "$RW"   $DIR/*.$ext -evaluate-sequence median $OUT/rw.$ext)
    same=$("$BASE" compare -metric AE $OUT/base.$ext $OUT/rw.$ext null: 2>&1 || true)
    printf "%s x%d threads=%d  mean(ref, ~I/O) %6.2f s  median stock %6.2f s  rankwise %6.2f s  (%.1fx)  differing pixels: %s\n" \
      $ext $n $th $io $a $b $(echo "$a / $b" | bc -l) "$same"
  done
done
rm -rf $OUT
