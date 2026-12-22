#!/bin/bash
# python with the local GPU memory limit (gpu_cap.py 0.6), as PYTHON for spot_train.sh
exec "$HOME/training/bin/python" "$(dirname "$(readlink -f "$0")")/gpu_cap.py" 0.6 "$@"
