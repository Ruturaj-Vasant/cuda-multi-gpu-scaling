#!/bin/bash
# mnrun.sh: start one mn process per machine, linked in a ring through SSH tunnels.
#   bash mnrun.sh "<host:gpus> <host:gpus> ..." <weights|even> <mn program and args...>
# example: bash mnrun.sh "cuda4:0,1 cuda3:0,1 cuda5:0" even heat 16384 --iters 200
# Needs passwordless ssh between the machines (agent forwarding: log in with ssh -A).
# Each machine runs ~/p4/node/<host>/mn (built there; MN_DIR=<dir> uses <dir>/<host>/mn instead). Rank 0's MN line goes to stdout.
# Fail fast (D-020): a tunnel that cannot bind its port exits at once (ExitOnForwardFailure) and its rank exits with 8
# after 2 s; when any rank fails, the other ranks' remote processes are killed by PID instead of waiting in accept()
# until their timeout. A port collision (tunnel or listen port in use, or a tunnel that failed after the check, seen as
# "cannot reach next machine") is retried once with a fresh random base port.
NODES=($1); W=$2; shift 2; ARGS="$*"
N=${#NODES[@]}
layout=""; ng=0
for nd in "${NODES[@]}"; do c=$(echo "${nd#*:}" | tr , '\n' | wc -l); layout+="${layout:+,}$c"; ng=$((ng + c)); done
[ "$W" = even ] && W=$(yes 1 | head -$ng | paste -sd,)
TMP=$(mktemp -d)
# kill the remote shell of rank i (its PID is the first line of its output) and its children: the tunnel and timeout,
# which passes the signal on to mn
# (returns 1 when the rank has not printed its PID yet: still logging in; the caller tries again on the next poll)
kill_rank() { local h=${NODES[$1]%%:*} p=$(sed -n 's/^MNPID //p' $TMP/out$1 | head -1)
  [[ $p =~ ^[0-9]+$ ]] || return 1                 # only a PID goes into the remote kill command
  ssh -o BatchMode=yes $h.cims.nyu.edu "pkill -TERM -P $p; kill $p" 2>/dev/null; return 0; }
attempt() {
  local BASE=$((21000 + RANDOM % 20000)) i; pids=()
  for i in "${!NODES[@]}"; do
    h=${NODES[$i]%%:*}; g=${NODES[$i]#*:}; nx=${NODES[$(((i + 1) % N))]%%:*}
    PL=$((BASE + i)); PN=$((BASE + (i + 1) % N)); PT=$((BASE + 100 + i))
    tun="TP=;"
    [ $N -gt 1 ] && tun="ssh -o BatchMode=yes -o ExitOnForwardFailure=yes -o StrictHostKeyChecking=accept-new -N -L $PT:127.0.0.1:$PN $nx.cims.nyu.edu & TP=\$!; sleep 2; kill -0 \$TP 2>/dev/null || { echo 'tunnel failed' >&2; exit 8; };"
    ssh -A -o BatchMode=yes -o StrictHostKeyChecking=accept-new $h.cims.nyu.edu \
      "echo MNPID \$\$; cd ${MN_DIR:-~/p4/node}/$h || exit 9; $tun CUDA_VISIBLE_DEVICES=$g timeout 1800 ./mn $ARGS --rank $i --nodes $N --listen $PL --next $PT --layout $layout --w $W; rc=\$?; [ -n \"\$TP\" ] && kill \$TP; exit \$rc" \
      > $TMP/out$i 2>&1 < /dev/null &
    pids+=($!)
  done
  # wait for every rank (poll every 0.2 s); after the first failure, stop every rank still running, retrying on
  # each poll a rank that has not printed its PID yet
  local rc=0 j k s; killed=()
  while [ ${#pids[@]} -gt 0 ]; do
    for j in "${!pids[@]}"; do
      kill -0 ${pids[$j]} 2>/dev/null && continue
      wait ${pids[$j]}; s=$?; unset 'pids[j]'
      [ $s -ne 0 ] && rc=1
    done
    if [ $rc -ne 0 ]; then
      for k in "${!pids[@]}"; do [ -z "${killed[$k]}" ] && kill_rank $k && killed[$k]=1; done
    fi
    [ ${#pids[@]} -gt 0 ] && sleep 0.2
  done
  return $rc
}
attempt; rc=$?
if [ $rc -ne 0 ] && grep -q -e 'tunnel failed' -e 'Address already in use' -e 'bind/listen' -e 'cannot reach next machine' $TMP/out*; then
  echo "mnrun: port collision, retrying once with new ports" >&2
  for i in "${!NODES[@]}"; do echo "--- rank $i (${NODES[$i]}), first attempt" >&2; grep -v '^MNPID' $TMP/out$i | tail -3 >&2; done
  attempt; rc=$?
fi
grep -h '^MN,' $TMP/out0
if [ $rc -ne 0 ]; then for i in "${!NODES[@]}"; do echo "--- rank $i (${NODES[$i]})" >&2; grep -v '^MNPID' $TMP/out$i | tail -5 >&2; done; fi
grep -h '^rank' $TMP/out* >&2
rm -rf $TMP; exit $rc
