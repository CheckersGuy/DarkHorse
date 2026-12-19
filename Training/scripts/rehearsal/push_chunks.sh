#!/bin/bash
# push_chunks.sh PORT HOST [LAST=100] [EVERY=600]: run AT HOME. Sends the relabelled chunks data.c1..LAST.dhz to the
# rented machine as the relabelling finishes them (rsync writes under a temporary name and renames: the training's
# --chunk-wait only sees complete files), every EVERY seconds until all are there.
set -u
[ $# -ge 2 ] || { echo "usage: push_chunks.sh PORT HOST [LAST=100] [EVERY=600]"; exit 2; }
P=$1; HOST=$2; LAST=${3:-100}; EVERY=${4:-600}
SRC=/home/leaguerobin/DarkHorse/TrainingData/relabel4b/out; DST=/workspace/dh/DarkHorse/TrainingData/chunks
RSH="ssh -i $HOME/.ssh/vast_ed25519 -o BatchMode=yes -o LogLevel=ERROR -o ConnectTimeout=20 -o ServerAliveInterval=30 -p $P"
while true; do
  files=(); for i in $(seq 1 $LAST); do [ -f $SRC/data.c$i.dhz ] && files+=($SRC/data.c$i.dhz); done
  [ ${#files[@]} -gt 0 ] && rsync -a --timeout=600 -e "$RSH" "${files[@]}" root@$HOST:$DST/ 2>&1 | tail -2
  n=$($RSH root@$HOST "ls $DST/data.c*.dhz 2>/dev/null | wc -l")
  echo "$(date '+%F %T') chunks on the machine: ${n:-?} of $LAST"
  [ "${n:-0}" -ge "$LAST" ] && { echo "all chunks sent"; exit 0; }
  sleep $EVERY
done
