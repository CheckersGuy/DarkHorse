#!/bin/bash
# decay_test.sh: a test decay branch while the main rehearsal run waits for chunks (owner, 2026-12-20). Runs ON the
# instance (tmux). Waits until the main run's log first says it waits for a chunk (data.cW, a line that appears
# after this script started), copies the main
# run's latest checkpoint (step S0) to the run RUN_dtest and decays it exactly like the real branch: 1-sqrt shape
# to 1 % over DECAY_FRAC x S0 steps. Data: only the chunks already there (1..W-1, symlinked into their own
# folder), so the branch never waits: from S0 on they are read again in a new random order (= pass 2 of that set).
# Own scratch folder (the main run unpacks into /workspace/dh/scratch). Log: exp_logs/RUN_dtest.log ("done" at
# the end); the main run is not touched (it shares the GPU while it trains a new chunk).
set -u
T=${T:-/workspace/dh/DarkHorse/Training}; D=${D:-/workspace/dh/DarkHorse/TrainingData}
export PYTHON=${PYTHON:-/venv/main/bin/python} DH_MOVEGEN=${DH_MOVEGEN:-/workspace/dh/movegen}
RUN=${RUN:-reh8x512}; B=${RUN}_dtest
DECAY_FRAC=${DECAY_FRAC:-0.2}
POS=999000000; BATCH=2048; MAXP=10
cd $T
LOG=$T/exp_logs/$RUN.log
CK=$T/Networks/${B}_tf_ckpt
if [ ! -f $CK/start_step ]; then
  base=$(wc -l < $LOG)
  echo "$(date '+%F %T') waiting until the main run waits for a chunk"
  until W=$(tail -n +$((base + 1)) $LOG | grep -oE "chunks: waiting for data.c[0-9]+ " | head -1 | grep -oE "[0-9]+"); [ -n "$W" ]; do sleep 60; done
  N=$((W - 1)); CD=$D/chunks_dtest; mkdir -p $CD $CK
  for i in $(seq 1 $N); do ln -sf $D/chunks/data.c$i.dhz $CD/data.c$i.dhz; done
  cp $T/Networks/${RUN}_tf_ckpt/last.pt $CK/last.pt.tmp && mv $CK/last.pt.tmp $CK/last.pt
  echo "$N" > $CK/chunk_count
  $PYTHON -c "import torch; print(torch.load('$CK/last.pt', map_location='cpu', weights_only=False)['step'])" > $CK/start_step.tmp \
    && mv $CK/start_step.tmp $CK/start_step || exit 1
fi
N=$(cat $CK/chunk_count); CD=$D/chunks_dtest
S0=$(cat $CK/start_step); DK=$($PYTHON -c "print(int($DECAY_FRAC * $S0))")
WARM=$($PYTHON -c "print(f'{0.06 / $MAXP:.6g}')")
echo "$(date '+%F %T') decay test $B: from step $S0 over $DK steps (1-sqrt to 1 %), chunks 1..$N"
# GPU memory: the main run holds ~16 GB of the 32; this branch is capped at CAP of the card (gpu_cap.py), so a
# shortage ends the test with an out-of-memory error instead of hitting the main run
printf '#!/bin/bash\nexec %s %s/scripts/gpu_cap.py %s "$@"\n' "$PYTHON" "$T" "${CAP:-0.45}" > $CK/py_cap; chmod +x $CK/py_cap
# expandable segments: less fragmentation (the first try ran out of memory at a validation next to the main run)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHON=$CK/py_cap $T/scripts/spot_train.sh $B --layers 8 --dim 512 --heads 8 --init scaled --smolgen --value-head flat --value-loss ce \
  --value-bins 101 --value-weight 0.25 --canon c --optimizer soap --compile-mode ${COMPILE:-default} \
  --batch-size $BATCH --positions $POS --epochs $MAXP --lr 1e-3 --schedule wsd --warmup $WARM --decay-shape sqrt \
  --train-chunks $CD --chunk-count $N --chunk-reshuffle --chunk-scratch /workspace/dh/scratch_dtest \
  --mix $D/full19_10m.samples --mix-frac 0.01 \
  --captures $D/captures/cap.train.cap1 --captures-val $D/captures/cap.val.cap1 --capture-frac 0.059 \
  --val $D/new.val.children.samples \
  --extra-val "2.5k labels=$D/labelcheck/B_x1.val" "50k labels=$D/labelcheck/R_x20.val" \
  --eval-every 2400 --eval-batches 50 --eval-batch-size ${EVAL_BS:-512} --avg --swa-start 1.0 --no-refs --no-tb --ckpt-minutes 10 \
  --policy-clamp 500 --decay-start $S0 --decay-steps $DK --stop-after $((S0 + DK))
echo "$(date '+%F %T') decay test finished"
