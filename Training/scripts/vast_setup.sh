#!/bin/bash
# vast_setup.sh HOST PORT [DATA_FILE ...]
#
# Sets up a rented GPU machine (Vast.ai, Ubuntu with Python 3.12 and an NVIDIA GPU; any image) for
# training and starts the control page there:
#   - the training code, the control-page server and the built web page (Training/webui/dist)
#   - a venv /root/venv with PyTorch 2.9.0 (CUDA 12.8, needed for RTX 50xx), numpy, Lightning,
#     TensorBoard, our Rust data loader (wheel, cp312) and the optimizer modules muon / rangerlite
#   - optional DATA_FILEs (training / validation files) copied to /root/DarkHorse/TrainingData
#     (.zst files are unpacked there)
#   - the control page on the machine's 127.0.0.1:8765 (DH_ROOT=/root/DarkHorse), not exposed
# Then, on this PC, open an SSH tunnel and the page:
#   ssh -i ~/.ssh/vast_ed25519 -p PORT root@HOST -N -L 8766:localhost:8765   ->  http://localhost:8766
# (local port 8766, because this PC's own control page uses 8765). Rerunning the script updates the
# code and restarts the page; the venv and the data stay.
set -euo pipefail
HOST=$1; PORT=$2; shift 2
KEY=${VAST_KEY:-$HOME/.ssh/vast_ed25519}
T=/home/leaguerobin/DarkHorse/Training
SP=/home/leaguerobin/training/lib/python3.12/site-packages
WHEEL=$T/Rust/wheels/movegen-0.1.0-cp312-cp312-manylinux_2_34_x86_64.whl
O=(-i "$KEY" -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20)
PKG=$(mktemp -d)
trap 'rm -rf "$PKG"' EXIT

echo "packing code"
mkdir -p "$PKG/DarkHorse/Training/webui" "$PKG/py"
cp "$T"/Experimental.py "$T"/lean_loop.py "$T"/train_value.py "$T"/train_policy.py "$T"/BucketLinear.py \
   "$T"/ranger.py "$T"/mlh_net.py "$T"/train_mlh.py "$PKG/DarkHorse/Training/"
cp -r "$T/scripts" "$PKG/DarkHorse/Training/"
cp -r "$T/webui/dist" "$PKG/DarkHorse/Training/webui/"
cp "$SP/muon.py" "$PKG/py/"; cp -r "$SP/rangerlite" "$PKG/py/"; rm -rf "$PKG/py/rangerlite/__pycache__"
cp "$WHEEL" "$PKG/"
tar -czf "$PKG/dh.tgz" -C "$PKG" DarkHorse py "$(basename "$WHEEL")"

echo "uploading code ($(du -h "$PKG/dh.tgz" | cut -f1))"
scp "${O[@]}" -P "$PORT" "$PKG/dh.tgz" "root@$HOST:/root/dh.tgz"
for f in "$@"; do
  echo "uploading $f ($(du -h "$f" | cut -f1))"
  ssh "${O[@]}" -p "$PORT" "root@$HOST" "mkdir -p /root/DarkHorse/TrainingData"
  scp "${O[@]}" -P "$PORT" "$f" "root@$HOST:/root/DarkHorse/TrainingData/"
done

echo "installing on the machine"
ssh "${O[@]}" -p "$PORT" "root@$HOST" 'bash -s' <<'REMOTE'
set -euo pipefail
cd /root && tar -xzf dh.tgz && rm dh.tgz
mkdir -p /root/DarkHorse/TrainingData /root/DarkHorse/Training/Networks /root/DarkHorse/Training/exp_logs
if [ ! -x /root/venv/bin/python ]; then
  python3 -m venv /root/venv || { apt-get install -y -q python3-venv >/dev/null && python3 -m venv /root/venv; }
  /root/venv/bin/pip install -q torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128
  /root/venv/bin/pip install -q numpy==2.3.3 pytorch-lightning==2.5.5 tensorboard==2.20.0
fi
/root/venv/bin/pip install -q --force-reinstall --no-deps /root/movegen-*.whl
SPR=$(/root/venv/bin/python -c "import site; print(site.getsitepackages()[0])")
cp /root/py/muon.py "$SPR/"; rm -rf "$SPR/rangerlite"; cp -r /root/py/rangerlite "$SPR/"
for z in /root/DarkHorse/TrainingData/*.zst; do
  [ -e "$z" ] || continue
  command -v zstd >/dev/null || apt-get install -y -q zstd >/dev/null
  zstd -d -q -f --rm "$z"
done
cd /root/DarkHorse/Training
/root/venv/bin/python -c "import torch, string_sum, Experimental, lean_loop; print('python ok:', torch.__version__, torch.cuda.get_device_name(0))" 2>&1 | grep -v -i warn
# (re)start the control page, bound to 127.0.0.1 only
for p in $(ps -eo pid,args | awk '$2 ~ /python/ && $3 ~ /control_server.py/ {print $1}'); do kill "$p"; done
sleep 1
DH_ROOT=/root/DarkHorse DH_PYTHON=/root/venv/bin/python setsid nohup /root/venv/bin/python \
  /root/DarkHorse/Training/scripts/control_server.py --port 8765 --run-dir /root/DarkHorse/run \
  > /root/control_server.log 2>&1 < /dev/null &
sleep 3
curl -s -o /dev/null -w "control page on the machine: HTTP %{http_code}\n" localhost:8765/
ls -la /root/DarkHorse/TrainingData | tail -n +2
REMOTE
echo
echo "Done. Open the tunnel on this PC:"
echo "  ssh -i $KEY -p $PORT root@$HOST -N -L 8766:localhost:8765"
echo "and then http://localhost:8766"
