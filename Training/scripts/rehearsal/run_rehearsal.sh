#!/bin/bash
# run_rehearsal.sh: the rehearsal run on a rented GPU (owner, 2026-12-18/19). Runs ON the instance after
# upload_rehearsal.sh; start it inside tmux (or as the instance's start command: every part resumes by itself).
#   net:   8 x 512, smolgen, flat categorical value head (101 buckets, weight 0.25), board mixing before the FFN
#   train: SOAP (bases every 20 steps), batch 2,048, policy targets clamped to +-500, EMA weights, max-autotune
#          compile. Schedule WSD, open-ended (owner, 2026-12-19): warmup over 6 % of a pass, then the learning rate
#          stays at 1e-3 (the main run, RUN). At the end of pass k (k in BRANCH_AT) a decay branch RUN_bk splits off:
#          a copy of the main run's checkpoint whose learning rate falls to 1 % (1-sqrt shape, owner 2026-12-20) over DECAY_FRAC x the steps
#          so far = the finished net after k passes. The main run itself never decays, so it can be continued later:
#          run the script again with a larger BRANCH_AT (e.g. BRANCH_AT="5": main run on to pass 5, then its branch).
#   data:  relabelled chunks 1..100 (~1B positions; waits for chunks still being pushed), each pass in a new random
#          chunk order; the 19+ full-board positions mixed in at 1 %; the capture set at 5.9 %. A branch reads the
#          next pass's first positions during its decay (the same ones the main run reads next).
#   parts: per k: main run to the end of pass k, snapshot passk.pt (kept), branch RUN_bk. Each part ends with "done"
#          in its log; a restart skips finished parts. On one GPU the parts run one after the other.
# Environment: BRANCH_AT (default "3": one finished net after 3 passes, owner 2026-12-19; to train on later: "5"), DECAY_FRAC (default 0.2; 0.15 linear until 2026-12-20), MAXP (passes the chunk reader may run, default
# 10; only the data order, not the schedule), COMPILE (default max-autotune; "default" if max-autotune fails);
# for tests: T, D, L (folders), POS, BATCH, COUNT, RUN, EXTRA (more options, e.g. a tiny net on the CPU).
set -u
T=${T:-/workspace/dh/DarkHorse/Training}; D=${D:-/workspace/dh/DarkHorse/TrainingData}; L=${L:-/workspace/dh/logs}
mkdir -p $L; cd $T
export PYTHON=${PYTHON:-/venv/main/bin/python} DH_MOVEGEN=${DH_MOVEGEN:-/workspace/dh/movegen}
RUN=${RUN:-reh8x512}
POS=${POS:-999000000}         # positions per pass (the chunks hold ~999.5M)
BATCH=${BATCH:-2048}
MAXP=${MAXP:-10}
BRANCH_AT=${BRANCH_AT:-3}
DECAY_FRAC=${DECAY_FRAC:-0.2}
S1=$((POS / BATCH))           # steps of one pass
WARM=$($PYTHON -c "print(f'{0.06 / $MAXP:.6g}')")   # warmup = 6 % of one pass (fraction of MAXP passes)
C=(--layers 8 --dim 512 --heads 8 --init scaled --smolgen --value-head flat --value-loss ce
   --value-bins 101 --value-weight 0.25 --canon c --optimizer soap --compile-mode ${COMPILE:-max-autotune}
   --batch-size $BATCH --positions $POS --epochs $MAXP --lr 1e-3 --schedule wsd --warmup $WARM --decay-shape sqrt
   --train-chunks $D/chunks --chunk-count ${COUNT:-100} --chunk-wait --chunk-reshuffle --chunk-scratch ${SCRATCH:-/workspace/dh/scratch}
   --mix $D/full19_10m.samples --mix-frac 0.01
   --captures $D/captures/cap.train.cap1 --captures-val $D/captures/cap.val.cap1 --capture-frac 0.059
   --val $D/new.val.children.samples
   --extra-val "2.5k labels=$D/labelcheck/B_x1.val" "50k labels=$D/labelcheck/R_x20.val"
   --eval-every ${EVAL_EVERY:-2400} --eval-batches 50 --avg --swa-start 1.0 --no-refs --no-tb --ckpt-minutes 10
   --policy-clamp 500 ${EXTRA:-})
done_in() { [ -f "$T/exp_logs/$1.log" ] && tail -5 "$T/exp_logs/$1.log" | grep -q '^done$'; }
echo "$(date '+%F %T') rehearsal (wsd): passes of $S1 steps, branches after pass(es) $BRANCH_AT, decay $DECAY_FRAC of the steps so far"
for k in $BRANCH_AT; do
  SK=$((k * POS / BATCH)); DK=$($PYTHON -c "print(int($DECAY_FRAC * $SK))"); B=${RUN}_b$k
  # main run to the end of pass k (constant learning rate; its decay lies beyond any step it reaches)
  if [ ! -f $L/reh_main$k.done ]; then
    $T/scripts/spot_train.sh $RUN "${C[@]}" --decay-start 1000000000 --decay-steps 1 --stop-after $SK || exit 1
    done_in $RUN || { echo "main run did not reach pass $k"; exit 1; }
    sed -i '$ s/^done$/main to pass '$k' done/' $T/exp_logs/$RUN.log   # the next part must not take this "done" as its end
    touch $L/reh_main$k.done
  fi
  SNAP=$T/Networks/${RUN}_tf_ckpt/pass$k.pt
  if [ ! -f $SNAP ]; then cp $T/Networks/${RUN}_tf_ckpt/last.pt $SNAP.tmp && mv -f $SNAP.tmp $SNAP || exit 1; fi
  # decay branch: from the snapshot, linear to 1 % over DK steps
  if [ ! -f $L/reh_b$k.done ]; then
    mkdir -p $T/Networks/${B}_tf_ckpt
    [ -f $T/Networks/${B}_tf_ckpt/last.pt ] || cp $SNAP $T/Networks/${B}_tf_ckpt/last.pt
    $T/scripts/spot_train.sh $B "${C[@]}" --decay-start $SK --decay-steps $DK --stop-after $((SK + DK)) || exit 1
    done_in $B || { echo "branch after pass $k did not finish"; exit 1; }
    touch $L/reh_b$k.done
  fi
  echo "$(date '+%F %T') pass $k: branch $B finished (steps $SK..$((SK + DK)))"
done
echo "$(date '+%F %T') rehearsal finished (main run at pass ${k}; continue with a larger BRANCH_AT)"
