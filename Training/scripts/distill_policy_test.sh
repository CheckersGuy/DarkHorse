#!/bin/bash
# distill_policy_test.sh new|old: short distillation test (owner, 2026-12-22): which net should teach the policy? Two
# 8 x 256 students, same data, order and seed, 10,000 steps with a full cosine; policy target 100 % teacher, value as in
# distill_8x256.sh (half labels, half the new net). new = policy from the decayed rehearsal net, old = from the old
# final 8 x 512 (~50 Elo stronger as a pure policy player). Resumes by itself; stop: SIGTERM to spot_train.sh.
T=$(cd "$(dirname "$0")/.." && pwd); D=$T/../TrainingData
case $1 in new) X=();; old) X=(--teacher-policy "$T/Networks/tf8x512_vs_1b_snap/step487535.pt");; *) echo "new|old"; exit 2;; esac
export PYTHON=$T/scripts/py_cap.sh DH_TF_MEM_RESTART_GB=1.3
cd "$T" && exec nice "$T/scripts/spot_train.sh" tf8x256_kdpol_$1 \
  --teacher "$T/Networks/reh8x512_pull/dtest_final_trained.pt" "${X[@]}" --kd-policy 1.0 --kd-value 0.5 \
  --layers 8 --dim 256 --heads 8 --init scaled --smolgen --value-head flat --value-loss ce --value-bins 101 \
  --value-weight 0.25 --canon c --optimizer soap --batch-size 2048 --accum 2 --lr 1e-3 --schedule cosine \
  --policy-clamp 500 --train-chunks "$D/relabel4b/out" --chunk-count 3 --positions 20480000 \
  --chunk-scratch "$D/distill_test_scratch" --mix "$D/fullboard/mix/full19_10m.samples" --mix-frac 0.01 \
  --captures "$D/captures/cap.train.cap1" --captures-val "$D/captures/cap.val.cap1" --capture-frac 0.059 \
  --val "$D/new.val.children.samples" --eval-every 2000 --eval-batches 50 --eval-batch-size 256 --no-refs --ckpt-minutes 10
