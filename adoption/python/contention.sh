#!/usr/bin/env bash
# One copy alone on core 0, then one copy per core at once. Every run loops for the same
# SECONDS_MIN and keeps its best, so alone and loaded get the same number of samples.
cd "$(dirname "$0")"
N=$(nproc)
printf "%-14s %10s %14s %8s\n" kernel alone_s "loaded_s(max)" slowdown
for k in rw_median rw_sigma rw_u16_nodata bn_median np_median; do
  dur=$([[ $k == rw_* ]] && echo 25 || echo 40)
  alone=$(SECONDS_MIN=$dur taskset -c 0 python3 contention.py $k | awk '{print $2}')
  loaded=$(for c in $(seq 0 $((N-1))); do SECONDS_MIN=$dur taskset -c $c python3 contention.py $k & done; wait)
  worst=$(echo "$loaded" | awk '{print $2}' | sort -g | tail -1)
  printf "%-14s %10.4f %14.4f %7.2fx\n" $k $alone $worst $(echo "$worst / $alone" | bc -l)
done
