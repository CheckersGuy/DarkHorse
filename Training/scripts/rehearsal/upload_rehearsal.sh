#!/bin/bash
# upload_rehearsal.sh PORT HOST: run AT HOME. Sets up a fresh rented GPU machine (Vast, PyTorch image with
# /venv/main) for run_rehearsal.sh: code, the Python packages the image lacks (copied from the home venv: a pip
# install hung on the last instance), the movegen wheel and binary, and the data except the chunks
# (push_chunks.sh sends those). Every file is checked by md5. No credentials are stored on the machine.
set -u
[ $# -eq 2 ] || { echo "usage: upload_rehearsal.sh PORT HOST"; exit 2; }
S="ssh -i $HOME/.ssh/vast_ed25519 -o BatchMode=yes -o LogLevel=ERROR -o ConnectTimeout=20 -o ServerAliveInterval=30 -p $1 root@$2"
H=/home/leaguerobin/DarkHorse; L=$H/TrainingData; R=/workspace/dh/DarkHorse
SP=$HOME/training/lib/python3.12/site-packages
$S "mkdir -p $R/Training/scripts $R/TrainingData/captures $R/TrainingData/labelcheck $R/TrainingData/chunks /workspace/dh/logs /workspace/dh/scratch" || exit 1
# code
( cd $H/Training && tar czf - --exclude='__pycache__' *.py scripts ) | $S "tar xzf - -C $R/Training" || exit 1
# packages the image lacks + the loader wheel + movegen
tar czf - -C $SP pytorch_lightning pytorch_lightning-*.dist-info lightning_utilities lightning_utilities-*.dist-info \
  lightning_fabric torchmetrics torchmetrics-*.dist-info muon.py rangerlite 2>/dev/null \
  | $S "tar xzf - -C /venv/main/lib/python3.12/site-packages" || exit 1
W=$(ls -t $H/Training/Rust/wheels/movegen-*-cp312-*.whl | grep -v bak | head -1)
cat $W | $S "cat > /workspace/dh/$(basename $W) && /venv/main/bin/pip install -q --no-deps --force-reinstall /workspace/dh/$(basename $W)" || exit 1
cat $L/relabel4b/bin/movegen | $S "cat > /workspace/dh/movegen && chmod +x /workspace/dh/movegen" || exit 1
$S "cd $R/Training && /venv/main/bin/python -c 'import Experimental, torch, string_sum; print(\"imports ok, torch\", torch.__version__)'" || exit 1
# data (zstd streams), checked by md5
for f in new.val.children.samples labelcheck/B_x1.val labelcheck/R_x20.val captures/cap.val.cap1 captures/cap.train.cap1; do
  t0=$(date +%s)
  zstd -3 -T4 -q -c $L/$f | $S "zstd -d -q -c > $R/TrainingData/$f.part && mv $R/TrainingData/$f.part $R/TrainingData/$f" || { echo "FAILED $f"; exit 1; }
  a=$(md5sum < $L/$f | cut -c1-32); b=$($S "md5sum < $R/TrainingData/$f" | cut -c1-32)
  echo "$(date +%T) $f $(( $(date +%s) - t0 )) s md5 $([ "$a" = "$b" ] && echo ok || { echo MISMATCH; exit 1; })"
done
# the 19+ mix file: packed upload, unpacked there, checked against the original
cat $L/fullboard/mix/full19_10m.dhz | $S "cat > /workspace/dh/full19_10m.dhz && /workspace/dh/movegen unpack /workspace/dh/full19_10m.dhz $R/TrainingData/full19_10m.samples 16 > /dev/null" || exit 1
a=$(md5sum < $L/fullboard/mix/full19_10m.samples | cut -c1-32); b=$($S "md5sum < $R/TrainingData/full19_10m.samples" | cut -c1-32)
echo "$(date +%T) full19_10m.samples md5 $([ "$a" = "$b" ] && echo ok || { echo MISMATCH; exit 1; })"
rsync -a -e "${S% root@*}" $H/Training/scripts/rehearsal/run_rehearsal.sh root@$2:/workspace/dh/ || exit 1
echo "$(date +%T) upload done: start push_chunks.sh at home, then run_rehearsal.sh on the machine (in tmux)"
