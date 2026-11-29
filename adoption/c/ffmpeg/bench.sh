#!/usr/bin/env bash
# Times FFmpeg's tmedian with the stock qsort kernel and with the rankwise patch, and
# checks the filtered frames are byte-identical (md5 of the raw output).
#   bench.sh FFMPEG_BASE FFMPEG_RW clip.mp4 clip.yuv
set -euo pipefail
BASE=$1; RW=$2; MP4=$3; YUV=$4
run() {  # bin, threads, radius, input args...
  local bin=$1 th=$2 r=$3; shift 3
  local best=999
  for i in 1 2 3; do
    local t0=$(date +%s.%N)
    "$bin" -nostdin -hide_banner -loglevel error -threads "$th" -filter_threads "$th" "$@" \
      -vf "tmedian=radius=$r" -f null - || { echo "ffmpeg failed" >&2; exit 1; }
    local t=$(echo "$(date +%s.%N) - $t0" | bc)
    best=$(echo "if ($t < $best) $t else $best" | bc)
  done
  echo "$best"
}
md5() { "$1" -hide_banner -loglevel error -threads 1 "${@:3}" -vf "tmedian=radius=$2" -f rawvideo - | md5sum | cut -c1-12; }
RAW=(-f rawvideo -pix_fmt yuv420p -s 1920x1080 -i "$YUV")
echo "input: 1080p yuv420p; raw = 120 frames from memory-cached raw file; h264 = 300 frames decoded"
printf "%-6s %-7s %-7s %9s %9s %8s %s\n" input threads radius stock_s rankwise_s speedup identical
for r in 1 2 3 7; do
  for th in ${THREADS:-1 4}; do
    a=$(run "$BASE" $th $r "${RAW[@]}"); b=$(run "$RW" $th $r "${RAW[@]}")
    same=$([ "$(md5 "$BASE" $r "${RAW[@]}")" == "$(md5 "$RW" $r "${RAW[@]}")" ] && echo yes || echo NO)
    printf "%-6s %-7s %-7s %9.2f %9.2f %7.1fx %s\n" raw $th $r $a $b $(echo "$a / $b" | bc -l) $same
  done
done
for r in 2 7; do
  for th in ${THREADS:-1 4}; do
    a=$(run "$BASE" $th $r -i "$MP4"); b=$(run "$RW" $th $r -i "$MP4")
    printf "%-6s %-7s %-7s %9.2f %9.2f %7.1fx\n" h264 $th $r $a $b $(echo "$a / $b" | bc -l)
  done
done
# no-filter baseline: decode cost alone
for th in 1 4; do
  t0=$(date +%s.%N); "$BASE" -hide_banner -loglevel error -threads $th -i "$MP4" -f null -; echo "h264 decode only, threads=$th: $(echo "$(date +%s.%N) - $t0" | bc) s"
done
