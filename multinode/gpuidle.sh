#!/bin/bash
# gpuidle.sh: is this machine free for a timed run? (D-020: a timed training run waits for idle GPUs; same rule as the n-body runs)
# Prints "none" (no GPU process), "low:<host>/<user>/<pid>/<sm%>;..." (only other users' processes, each averaging
# under 5% SM over 10 one-second samples: allowed, and logged), or "BUSY:..." (any rvt2018 process, another user's
# process at 5% or more, or one that nvidia-smi pmon did not sample). Never touches the other processes.
h=$(hostname -s); me=$(id -un)
pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d ' ')
[ -z "$pids" ] && { echo none; exit; }
for p in $pids; do u=$(ps -o user= -p $p | tr -d ' '); [ "$u" = "$me" ] && { echo "BUSY:$h/$u/$p/own"; exit; }; done
declare -A sum cnt
while read -r g p t s rest; do                      # pmon columns: gpu pid type sm ...; "-" = no sample
  [[ $p =~ ^[0-9]+$ ]] || continue
  [[ $s =~ ^[0-9]+$ ]] || s=0
  sum[$p]=$(( ${sum[$p]:-0} + s )); cnt[$p]=$(( ${cnt[$p]:-0} + 1 ))
done < <(nvidia-smi pmon -c 10 -s u 2>/dev/null)
out=""; busy=0
for p in $pids; do
  u=$(ps -o user= -p $p | tr -d ' '); u=${u:-gone}
  if [ "${cnt[$p]:-0}" -gt 0 ]; then
    sm=$(awk -v s=${sum[$p]} -v c=${cnt[$p]} 'BEGIN { printf "%.1f", s / c }')
    awk -v s=$sm 'BEGIN { exit !(s >= 5) }' && busy=1
  elif [ "$u" != gone ]; then sm=unmeasured; busy=1
  else sm=0.0; fi
  out+="${out:+;}$h/$u/$p/$sm"
done
if [ $busy = 1 ]; then echo "BUSY:$out"; else echo "low:$out"; fi
