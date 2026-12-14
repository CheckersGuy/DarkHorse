#!/bin/bash
# spot_pull.sh SOURCE RUN [SECONDS=600] [SSH_PORT]
# Run at HOME: copies a remote training run's checkpoint and logs here every SECONDS, so an interruptible machine
# that disappears costs at most that much training. Nothing is stored on the rented machine (no credentials there).
#   SOURCE  the remote Training folder, e.g. root@1.2.3.4:/workspace/DarkHorse/Training (or a local path)
#   RUN     run name: Networks/RUN_tf_ckpt/last.pt, exp_logs/RUN.log, exp_logs/RUN.spot.log
# The copy lands in Training/spot_pull/RUN/ (last.pt is replaced only by a complete file; the one before it is
# kept as last.prev.pt; every SNAP_HOURS, default 6, a dated copy snap_DATE_TIME.pt is kept as well). To continue elsewhere: put last.pt into Networks/RUN_tf_ckpt/ there and start
# spot_train.sh with the same options. Ends when the remote log says "done" (after a final copy), or on Ctrl-C.
set -u
[ $# -ge 2 ] || { echo "usage: spot_pull.sh SOURCE RUN [SECONDS=600] [SSH_PORT]"; exit 2; }
SRC=$1; RUN=$2; EVERY=${3:-600}; PORT=${4:-}
T=$(cd "$(dirname "$0")/.." && pwd); D=$T/spot_pull/$RUN; mkdir -p "$D"
RSH=(); [ -n "$PORT" ] && RSH=(-e "ssh -p $PORT -o ConnectTimeout=20 -o ServerAliveInterval=30")
while true; do
  rsync -a --timeout=120 "${RSH[@]}" "$SRC/exp_logs/$RUN.log" "$SRC/exp_logs/$RUN.spot.log" "$D/" 2> /dev/null
  if rsync -a --timeout=600 "${RSH[@]}" "$SRC/Networks/${RUN}_tf_ckpt/last.pt" "$D/last.new.pt" 2> /dev/null; then
    if [ ! -f "$D/last.pt" ] || ! cmp -s "$D/last.new.pt" "$D/last.pt"; then
      [ -f "$D/last.pt" ] && mv -f "$D/last.pt" "$D/last.prev.pt"
      mv -f "$D/last.new.pt" "$D/last.pt"
      echo "$(date '+%F %T') checkpoint copied ($(stat -c %s "$D/last.pt") bytes)"
      # a dated copy every SNAP_HOURS (default 6; 0 = none), all kept: a fall-back older than the last two
      now=$(date +%s)
      if [ "${SNAP_HOURS:-6}" != 0 ] && [ $(( now - ${last_snap:-0} )) -ge $(( ${SNAP_HOURS:-6} * 3600 )) ]; then
        cp "$D/last.pt" "$D/snap_$(date +%Y%m%d_%H%M).pt" && last_snap=$now
      fi
    else rm -f "$D/last.new.pt"; fi
  else echo "$(date '+%F %T') no copy (machine away or no checkpoint yet)"; fi
  [ -f "$D/$RUN.log" ] && tail -5 "$D/$RUN.log" | grep -q '^done$' && { echo "$(date '+%F %T') the run is done"; exit 0; }
  sleep "$EVERY"
done
