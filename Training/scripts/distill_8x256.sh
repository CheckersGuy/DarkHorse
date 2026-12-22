#!/bin/bash
# distill_8x256.sh: 8 x 256 student distilled from two 8 x 512 nets (owner, 2026-12-22): the policy from the old final
# (tf8x512_final, step 487,535; ~54 Elo stronger as a policy player), the value from the decayed rehearsal net (step
# 549,600); Muon + cosine as the old final. The first run (tf8x256_distill: both from the rehearsal net, SOAP) was
# stopped at step 44,322. Otherwise the rehearsal recipe (smolgen, categorical value head, board mixing, capture set, 19+ mix) on the relabelled chunks 1-20 (~200M positions, one pass), cosine schedule;
# targets half labels, half teacher (--teacher). Local GPU: 4.9 GB limit (gpu_cap.py 0.6), batch in 2 micro-batches.
# Resumes by itself (spot_train.sh); start it again after a reboot. Stop: SIGTERM to spot_train.sh.
T=$(cd "$(dirname "$0")/.." && pwd); D=$T/../TrainingData; RUN=tf8x256_distill2
export PYTHON=$T/scripts/py_cap.sh
export DH_TF_MEM_RESTART_GB=1.3   # restart from the checkpoint before the slow memory growth hits the 4.9 GB limit
cd "$T" && exec nice "$T/scripts/spot_train.sh" $RUN \
  --teacher "$T/Networks/reh8x512_pull/dtest_final_trained.pt" --teacher-policy "$T/Networks/tf8x512_vs_1b_snap/step487535.pt" \
  --kd-policy 0.5 --kd-value 0.5 \
  --layers 8 --dim 256 --heads 8 --init scaled --smolgen --value-head flat --value-loss ce --value-bins 101 \
  --value-weight 0.25 --canon c --optimizer muon --batch-size 2048 --accum 2 --lr 1e-3 --schedule cosine \
  --policy-clamp 500 --train-chunks "$D/relabel4b/out" --chunk-count 20 --positions 199800000 \
  --chunk-scratch "$T/../TrainingData/distill_scratch" --mix "$D/fullboard/mix/full19_10m.samples" --mix-frac 0.01 \
  --captures "$D/captures/cap.train.cap1" --captures-val "$D/captures/cap.val.cap1" --capture-frac 0.059 \
  --val "$D/new.val.children.samples" --extra-val "2.5k labels=$D/labelcheck/B_x1.val" "50k labels=$D/labelcheck/R_x20.val" \
  --eval-every 1000 --eval-batches 50 --eval-batch-size 256 --avg --no-refs --ckpt-minutes 10
