#!/bin/bash
# push_chunks.sh PORT HOST [LAST=100] [EVERY=600]: run AT HOME. Sends the relabelled chunks data.c1..LAST.dhz to the
# rented machine as the relabelling finishes them (rsync writes under a temporary name and renames: the training's
# --chunk-wait only sees complete files), every EVERY seconds until all are there.
# Chunks go one at a time in NUMERIC order (the training reads them in that order; one rsync over all files would send
# them sorted by name: c1, c10..c19, c2, ...). A failed transfer ends the round, the next round starts again at the
# first chunk the machine does not have. SRC / DST / RSH can be set in the environment (tests).
set -u
[ $# -ge 2 ] || { echo "usage: push_chunks.sh PORT HOST [LAST=100] [EVERY=600]"; exit 2; }
P=$1; HOST=$2; LAST=${3:-100}; EVERY=${4:-600}
SRC=${SRC:-/home/leaguerobin/DarkHorse/TrainingData/relabel4b/out}; DST=${DST:-/workspace/dh/DarkHorse/TrainingData/chunks}
RSH=${RSH:-ssh -i $HOME/.ssh/vast_ed25519 -o BatchMode=yes -o LogLevel=ERROR -o ConnectTimeout=20 -o ServerAliveInterval=30 -p $P}
while true; do
  have=" $($RSH root@$HOST "cd $DST && ls" 2>/dev/null | tr '\n' ' ') "
  for i in $(seq 1 $LAST); do
    f=data.c$i.dhz
    [ -f $SRC/$f ] || break                       # chunks are finished in order
    case "$have" in *" $f "*) continue;; esac
    t0=$(date +%s)
    out=$(rsync -a --timeout=600 -e "$RSH" $SRC/$f root@$HOST:$DST/ 2>&1) || { echo "$(date '+%F %T') $f FAILED: $(echo "$out" | tail -2)"; break; }
    echo "$(date '+%F %T') sent $f ($(( $(stat -c %s $SRC/$f) / 1000000 )) MB, $(( $(date +%s) - t0 )) s)"
  done
  n=$($RSH root@$HOST "ls $DST/data.c*.dhz 2>/dev/null | wc -l")
  echo "$(date '+%F %T') chunks on the machine: ${n:-?} of $LAST"
  [ "${n:-0}" -ge "$LAST" ] && { echo "all chunks sent"; exit 0; }
  sleep $EVERY
done
