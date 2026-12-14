#!/bin/bash
# spot_train.sh RUN [train_transformer.py options...]
# Keeps a transformer training run alive on an interruptible (spot) machine: starts
#   train_transformer.py --run RUN --resume <options>
# and starts it again whenever it ends without having finished (crash, kill, reboot of the instance). Use the same
# command as the machine's start script (Vast: "onstart"), so an instance that comes back continues by itself:
# --resume takes Networks/RUN_tf_ckpt/last.pt (step, weights, optimiser) and, with --train-chunks, the chunk the
# run had reached. Give --ckpt-minutes M (e.g. 10): an interruption then loses at most M minutes.
# Ends when the run's log says "done", or after 5 starts in a row that each failed by themselves within 2 minutes (a
# broken command must not loop for ever; kills from outside do not count). One copy per run (lock). SIGTERM / SIGINT are passed on: the training writes a
# checkpoint at its next step and ends, and so does this script.
# Files: output appended to exp_logs/RUN.log, restarts noted in exp_logs/RUN.spot.log.
# Environment: PYTHON (default ~/training/bin/python, else python3), SPOT_RETRY_S (pause before a restart, 20),
# SPOT_GPUS=N (default 1): N GPUs of the machine, one process each (torch.distributed.run; train_transformer.py
# splits every batch over them, same steps and checkpoints as with one GPU, so a run can move between machines
# with different GPU counts).
set -u
[ $# -ge 1 ] || { echo "usage: spot_train.sh RUN [train_transformer.py options...]"; exit 2; }
RUN=$1; shift
T=$(cd "$(dirname "$0")/.." && pwd)
PY=${PYTHON:-$HOME/training/bin/python}; [ -x "$PY" ] || PY=python3
LOG=$T/exp_logs/$RUN.log; NOTE=$T/exp_logs/$RUN.spot.log
mkdir -p "$T/exp_logs"
exec 9> "$T/exp_logs/$RUN.spot.lock"
flock -n 9 || { echo "spot_train.sh: run $RUN is already being kept alive here"; exit 0; }
note() { echo "$(date '+%F %T') $*" | tee -a "$NOTE"; }
child=0; stop=0
trap 'stop=1; [ $child -gt 0 ] && kill -TERM $child 2> /dev/null' TERM INT
quick=0; starts=0
while true; do
  starts=$((starts + 1)); t0=$(date +%s)
  note "start $starts"
  if [ "${SPOT_GPUS:-1}" -gt 1 ]; then
    "$PY" -m torch.distributed.run --standalone --nproc_per_node "$SPOT_GPUS" "$T/train_transformer.py" \
      --run-name "$RUN" --resume "$@" >> "$LOG" 2>&1 9>&- &
  else
    "$PY" "$T/train_transformer.py" --run "$RUN" --resume "$@" >> "$LOG" 2>&1 9>&- &
  fi
  child=$!
  while kill -0 $child 2> /dev/null; do wait $child; rc=$?; done
  child=0; lived=$(( $(date +%s) - t0 ))
  if [ $stop = 1 ]; then note "stopped by a signal after $lived s"; exit 0; fi
  if [ "$rc" = 0 ] && tail -5 "$LOG" | grep -q '^done$'; then note "finished"; exit 0; fi
  # a kill from outside (137 = SIGKILL, 143 = SIGTERM) is an interruption, not a broken command
  if [ $lived -lt 120 ] && [ "$rc" != 137 ] && [ "$rc" != 143 ]; then quick=$((quick + 1)); else quick=0; fi
  note "ended with code $rc after $lived s without finishing"
  [ $quick -ge 5 ] && { note "5 short starts in a row: giving up"; exit 1; }
  sleep "${SPOT_RETRY_S:-20}"
done
