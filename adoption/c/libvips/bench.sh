#!/usr/bin/env bash
# Times `vips bandrank` (per-pixel rank across N images; default index = median) with stock
# libvips and with the rankwise patch, on N 12-MP images in libvips' native .v format (so
# reading is a memory map), and checks the outputs are identical.
#   bench.sh VIPS_BASE_PREFIX VIPS_RW_PREFIX DIR_WITH_PPM_FRAMES [FORMAT: uchar|ushort|float]
set -euo pipefail
BASEP=$1; RWP=$2; DIR=$3; FMT=${4:-uchar}; OUT=$(mktemp -d)
run() {  # prefix, out
  LD_LIBRARY_PATH=$(dirname $(find $1 -name "libvips.so.42" | head -1)) VIPS_CONCURRENCY=${VIPS_CONCURRENCY:-1} \
    $1/bin/vips bandrank "$IN" "$2"
}
IN=""
for f in $DIR/*.ppm; do
  b=$OUT/$(basename $f .ppm)
  LD_LIBRARY_PATH=$(dirname $(find $BASEP -name "libvips.so.42" | head -1)) $BASEP/bin/vips cast $f $b.v $FMT
  IN="$IN $b.v"
done
IN="${IN# }"
t() { local best=999; for i in 1 2 3; do local t0=$(date +%s.%N); run "$@"; local d=$(echo "$(date +%s.%N) - $t0" | bc); best=$(echo "if ($d < $best) $d else $best" | bc); done; echo $best; }
a=$(t $BASEP $OUT/base.v); b=$(t $RWP $OUT/rw.v)
cmp -s $OUT/base.v $OUT/rw.v && same=yes || same=NO
printf "bandrank of %d %s images (12 MP RGB), VIPS_CONCURRENCY=%s: stock %.2f s, rankwise %.2f s (%.1fx), identical: %s\n" \
  $(echo $IN | wc -w) $FMT ${VIPS_CONCURRENCY:-1} $a $b $(echo "$a / $b" | bc -l) $same
rm -rf $OUT
