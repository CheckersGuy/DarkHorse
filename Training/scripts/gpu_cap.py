"""Run a Python script with a hard limit on its share of the GPU's memory.

usage: gpu_cap.py FRACTION SCRIPT [ARGS...]        e.g. gpu_cap.py 0.6 train_transformer.py --run test ...

Why: the local card (RTX 3060 Ti, 8 GB) also draws the Windows desktop (1.2 GB and more). A job that fills the
card makes the driver move memory into system RAM, and the whole desktop stalls for 15 s at a time (2026-12-13:
the int8 study held 6.1 GB, the fp8 recipes more; the PC froze). With the limit PyTorch raises an out-of-memory
error instead. 0.6 = 4.9 GB of the 8 GB."""
import os
import runpy
import sys

import torch

frac, script = float(sys.argv[1]), os.path.abspath(sys.argv[2])
if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(frac)
sys.argv = [script] + sys.argv[3:]
sys.path.insert(0, os.path.dirname(script))
runpy.run_path(script, run_name="__main__")
