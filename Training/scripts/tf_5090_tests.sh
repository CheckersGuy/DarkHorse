#!/bin/bash
# tf_5090_tests.sh PHASE [ARGS]   (on a rented GPU machine, before the 16 x 768 run on the relabelled 4B data)
#
# Layout on the machine: $W/DarkHorse/Training (code), $W/data (movegen, chunks/data.cN.dhz, val files), python
# $PY. All runs: 8 x 512 (LAYERS / DIM) with the planned settings (smolgen, flat value head, CE x 1, Muon, batch 2048), default
# compile mode (max-autotune would cost a few minutes of compiling per run), relabelled chunks from chunk 1.
#   speed            memory and positions/s: bf16 at 2048 (with --avg) and 4096 (ACCUM micro-batches, default 1), FP8 rowwise and tensorwise at 2048
#   redo [STEPS]     FP8 rowwise (WSD 1e-3), WSD with 40 % decay, WSD at 2e-3 and 5e-4 (default 18000 steps)
#   lr STEPS         complete short WSD schedules of STEPS steps (decay 20 %): bf16 at lr 0.5e-3 / 1e-3 / 2e-3,
#                    FP8 at 1e-3 (if the speed phase showed it works), cosine at 1e-3; validated at the end
# Logs: $W/logs/<run>.log; summary lines: grep -h "pos/s\|^  transformer" $W/logs/*.log
set -uo pipefail
W=${W:-/workspace/dh}; PY=${PY:-/venv/main/bin/python}
T=$W/DarkHorse/Training; D=$W/data
mkdir -p $W/logs $W/scratch
cd $T
COMMON=(--layers ${LAYERS:-8} --dim ${DIM:-512} --heads 8 --value-head flat --value-loss ce --value-weight 1 --value-clamp 0 --smolgen
        --init scaled --optimizer muon --batch-size 2048 --accum ${ACCUM:-1}
        --train-chunks $D/chunks --chunk-count 5 --positions 50000000 --epochs 1
        --movegen $D/movegen --chunk-scratch $W/scratch --chunk-wait
        --val $D/val.children.samples --extra-val "2.5k labels=$D/B_x1.val" "50k labels=$D/R_x20.val"
        --eval-batches 50 --no-refs --no-tb)
run() {  # run NAME ARGS...
  local name=$1; shift
  echo "$(date '+%T') start $name: $*"
  $PY train_transformer.py --run $name "${COMMON[@]}" "$@" > $W/logs/$name.log 2>&1
  echo "$(date '+%T') end $name (exit $?): $(grep -o '[0-9,]* pos/s' $W/logs/$name.log | tail -1), \
peak memory $(grep -o 'peak [^;]*' $W/logs/$name.log | tail -1)"
  rm -rf Networks/${name}_tf_ckpt
}
case ${1:-} in
  speed)
    # 1,200 steps: compiling + the first steps are slow; the last progress lines give the steady speed
    run sp_bf16_2048 --max-steps 100000 --stop-after 1200 --eval-every 1000000 --avg
    run sp_bf16_4096 --max-steps 100000 --stop-after 600 --eval-every 1000000 --batch-size 4096 --accum $((2 * ${ACCUM:-1}))
    run sp_fp8row_2048 --max-steps 100000 --stop-after 1200 --eval-every 1000000 --fp8 rowwise
    run sp_fp8ten_2048 --max-steps 100000 --stop-after 1200 --eval-every 1000000 --fp8 tensorwise
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader ;;
  lr)
    S=$2; FP8=${3:-rowwise}
    # most important first (the credits may end): WSD vs cosine, FP8, then the learning rates
    run lr_1e-3_wsd --max-steps $S --eval-every $S --lr 1e-3 --schedule wsd --decay-frac 0.2
    run lr_1e-3_cos --max-steps $S --eval-every $S --lr 1e-3
    [ "$FP8" != none ] && run lr_1e-3_wsd_fp8$FP8 --max-steps $S --eval-every $S --lr 1e-3 --schedule wsd --decay-frac 0.2 --fp8 $FP8
    for lr in 2e-3 5e-4; do
      run lr_${lr}_wsd --max-steps $S --eval-every $S --lr $lr --schedule wsd --decay-frac 0.2
    done ;;
  redo)
    # the runs lost with the first machine (2026-12-15), most important first; lengths as in the lr phase
    S=${2:-18000}
    run lr_1e-3_wsd_fp8rowwise --max-steps $S --eval-every $S --lr 1e-3 --schedule wsd --decay-frac 0.2 --fp8 rowwise
    run lr_1e-3_wsd40 --max-steps $S --eval-every $S --lr 1e-3 --schedule wsd --decay-frac 0.4
    for lr in 2e-3 5e-4; do
      run lr_${lr}_wsd --max-steps $S --eval-every $S --lr $lr --schedule wsd --decay-frac 0.2
    done ;;
  *) sed -n 2,12p "$0"; exit 1 ;;
esac
