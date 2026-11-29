#!/usr/bin/env bash
# All-cores tmedian: FFmpeg's own slice threads (-filter_threads N); the rankwise patch calls
# rankwise once per row from each FFmpeg thread (rw_set_threads(1)).
#   bench_threads.sh FFMPEG_BASE FFMPEG_RW clip.mp4 clip.yuv
set -euo pipefail
BASE=$1; RW=$2; MP4=$3; YUV=$4; N=$(nproc)
run() { local bin=$1 r=$2; shift 2; local best=999
  for i in 1 2 3; do local t0=$(date +%s.%N)
    "$bin" -nostdin -hide_banner -loglevel error -threads $N -filter_threads $N "$@" -vf "tmedian=radius=$r" -f null - || exit 1
    local t=$(echo "$(date +%s.%N) - $t0" | bc); best=$(echo "if ($t < $best) $t else $best" | bc); done; echo $best; }
RAW=(-f rawvideo -pix_fmt yuv420p -s 1920x1080 -i "$YUV")
printf "%-6s %-7s %-7s %9s %10s %8s\n" input threads radius stock_s rankwise_s speedup
for r in 1 2 3 7; do a=$(run "$BASE" $r "${RAW[@]}"); b=$(run "$RW" $r "${RAW[@]}")
  printf "%-6s %-7s %-7s %9.2f %10.2f %7.1fx\n" raw $N $r $a $b $(echo "$a / $b" | bc -l); done
for r in 2 7; do a=$(run "$BASE" $r -i "$MP4"); b=$(run "$RW" $r -i "$MP4")
  printf "%-6s %-7s %-7s %9.2f %10.2f %7.1fx\n" h264 $N $r $a $b $(echo "$a / $b" | bc -l); done
t0=$(date +%s.%N); "$BASE" -nostdin -hide_banner -loglevel error -threads $N -i "$MP4" -f null -; echo "h264 decode only, $N threads: $(echo "$(date +%s.%N) - $t0" | bc) s"
