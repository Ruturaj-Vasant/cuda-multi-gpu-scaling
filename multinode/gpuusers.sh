#!/bin/bash
# gpuusers.sh: who else is on this machine's GPUs, for the n-body runs (D-021: a timed run waits while another user
# keeps a GPU busy). Run on the machine itself.
# Prints one word (no commas, so it fits in a RUN, line):
#   none                        no GPU process at all
#   busy:<pid>/<user>/<sm%>;... another GPU process owned by rvt2018, or another user's process
#                               whose SM utilisation averages 5% or more over 10 s
#   idle:<pid>/<user>/<sm%>;... only other users' processes, each averaging under 5% over 10 s (for example a
#                               process that only holds GPU memory); the run goes ahead and this is logged
# It only reads nvidia-smi and ps; it never touches another process.
pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d ' ')
[ -z "$pids" ] && { echo none; exit 0; }
declare -A sum cnt
while read -r g p t s rest; do
  [[ $p =~ ^[0-9]+$ ]] || continue
  [[ $s =~ ^[0-9]+$ ]] || s=0
  sum[$p]=$(( ${sum[$p]:-0} + s )); cnt[$p]=$(( ${cnt[$p]:-0} + 1 ))
done < <(nvidia-smi pmon -c 10 -s u 2>/dev/null)
state=idle; list=""
for p in $pids; do
  u=$(ps -o user= -p "$p" 2>/dev/null | tr -d ' '); u=${u:-gone}
  a=0; [ "${cnt[$p]:-0}" -gt 0 ] && a=$(( sum[$p] / cnt[$p] ))
  [ "$u" = rvt2018 ] || [ "$a" -ge 5 ] && state=busy
  [ "${cnt[$p]:-0}" -eq 0 ] && [ "$u" != gone ] && { state=busy; a=unmeasured; }   # pmon gave no sample for it
  list+="$p/$u/$a;"
done
echo "$state:$list"
