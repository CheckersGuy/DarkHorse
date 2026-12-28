"""Train a value network on the rescored POL1 files ("root + children"), target = the
stored root value of each sample (current engine), with the policy-net pipeline:
compact loader (Rust fill_value, GIL released, background refill), GPU input
expansion, blocked bucket layers, torch.compile, FastRangerLite and the lean loop.

Architecture <l1>,32,32,1 = C++ Network<l1, 32, 32, 1, 128>; the engine's value net is
Network<2048, 32, 32, 1, 128> (default --l1 2048). Loss as the old trainer.py:
MSE between sigmoid(output) and sigmoid(eval / 127), eval clamped to +-500.
Quantisation-aware: the forward pass is the engine's int8 arithmetic (bit-exact).

Run from the Training directory, e.g.
    ~/training/bin/python train_value.py --train T.children.samples --val V.children.samples
    ~/training/bin/python train_value.py --fast-dev
    ~/training/bin/python train_value.py --resume

Run name value<l1>_<positions>M: TensorBoard lightning_logs/<name>, checkpoints
Networks/<name>_ckpt, .quant files Networks/<name>_<epoch>.quant.
New embedded nets need their neuron permutation (scripts/compute_permutation.py).
"""
import argparse
import os

import torch

import Experimental
import lean_loop
from train_policy import sample_count

TRAIN_DATA = "/mnt/c/TrainingData/reservoir-test.10M.train.children.samples"
VAL_DATA = "/mnt/c/TrainingData/reservoir-full.val.children.samples"
BATCH_SIZE = 8192


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=TRAIN_DATA, help="training file (POL1)")
    ap.add_argument("--train-limit", type=int, default=0,
                    help="train only on the first N positions of the training file (0 = all)")
    ap.add_argument("--val", default=VAL_DATA, help="validation file (POL1)")
    ap.add_argument("--residual", action="store_true",
                    help="residual hidden stack: four 32-wide layers with [squared, clipped] activations, "
                         "residual averaging, output over all layers (engine DH_VALUE_RES); pass it again with --resume")
    ap.add_argument("--res-depth", type=int, default=4,
                    help="--residual: activation steps (D - 1 residual layers; engine DH_VALUE_RES_DEPTH)")
    ap.add_argument("--res-buckets", type=int, default=None,
                    help="--residual: buckets of the residual layers, output and activation biases "
                         "(default: the net's 128; 8 = piece-count bands, engine DH_VALUE_RES=8)")
    ap.add_argument("--lut-act", type=int, default=0,
                    help="--residual: learned activation curves (piecewise-linear correction with knots every N "
                         "input units, exported as 256-entry tables NET.quant.lut; engine support not built yet)")
    ap.add_argument("--dual-act", action="store_true",
                    help="dual activation: the second hidden layer gets [c, c*c >> 7] of the first's outputs "
                         "(engine build DH_VALUE_DUAL); pass it again with --resume")
    ap.add_argument("--ft8", action="store_true",
                    help="8-bit input layer: accumulator weights limited to int8 (engine: int8 updates); "
                         "pass it again with --resume")
    ap.add_argument("--block-penalty", type=float, default=0.0,
                    help="blocked activation sparsity: adds this times the sum of the norms of the blocks of four "
                         "neighbouring accumulator outputs to the loss, so that the engine can skip more blocks "
                         "(0 = off; try 1e-4, then 3e-4). The logged losses stay without it. The net needs its own "
                         "neuron permutation afterwards; pass it again with --resume")
    ap.add_argument("--block-sat", type=float, default=0.0,
                    help="with --block-penalty: the penalty of one block levels off at this norm (norm n counts "
                         "S * n / (n + S)), so blocks that are clearly in use are hardly pushed down (0 = off)")
    ap.add_argument("--hl-bins", type=int, default=0,
                    help="residual net: a second, categorical output with N win-probability buckets (e.g. 101), trained "
                         "next to the normal one and dropped at the export (0 = off; pass it again with --resume)")
    ap.add_argument("--hl-weight", type=float, default=0.02, help="--hl-bins: weight of its cross-entropy")
    ap.add_argument("--hl-sigma", type=float, default=0.75, help="--hl-bins: width of the target in buckets")
    ap.add_argument("--buckets", type=int, default=128, choices=(1, 12, 32, 36, 128, 2561, 2562, 512, 1282, 1283, 1284, 1285, 1286),
                    help="bucket scheme (Position::bucket_index): 128 central squares (the engine's), "
                         "1 none, 12 piece count, 32 piece bands x kings, 36 piece count x material")
    ap.add_argument("--l1", type=int, default=2048, help="accumulator half size")
    ap.add_argument("--max-epochs", type=int, default=15)
    ap.add_argument("--run", default=None, help="run name prefix (default value<l1>)")
    ap.add_argument("--fast-dev", action="store_true", help="smoke test: a few batches, one epoch")
    ap.add_argument("--resume", action="store_true", help="continue from the last checkpoint")
    ap.add_argument("--precision", choices=("fp32", "tf32", "bf16"), default="tf32")
    ap.add_argument("--no-rotate-epochs", dest="rotate_epochs", action="store_false",
                    help="read every pass from the file start (default: every pass over "
                         "the training file starts at a random record, so the shuffle-buffer "
                         "blocks differ between epochs)")
    ap.add_argument("--lr", type=float, default=5.0e-3, help="peak learning rate")
    ap.add_argument("--optimizer", choices=("rangerlite", "radam", "adamw"), default="rangerlite")
    ap.add_argument("--weight-decay", type=float, default=0.0,
                    help="decoupled weight decay (AdamW style: each step w -= lr * wd * w), all optimizers")
    ap.add_argument("--schedule", choices=("step", "cosine"), default="cosine",
                    help="cosine (default, best in the 2026-11-25 stage-1 runs): per step, ends at 0.93**29 of the peak; step: x gamma per epoch (same total decay)")
    ap.add_argument("--warmup", type=float, default=0.0,
                    help="cosine: linear warm-up as a fraction of all steps")
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--min-pieces", type=int, default=0,
                    help="train only on positions with at least N pieces (e.g. 9: none the 8-piece tablebase "
                         "answers in play); an epoch keeps its number of batches; validation is not filtered")
    ap.add_argument("--low-keep", type=float, default=0.0,
                    help="with --min-pieces: keep this random share of the positions below it (e.g. 0.2, like "
                         "loss weight 0.2 for them without computing the rest; 0 = skip all)")
    ap.add_argument("--threat-keep", type=float, default=1.0,
                    help="keep only this random share of the positions in which the opponent could capture "
                         "(1 = all; pass it again with --resume); an epoch keeps its number of batches")
    ap.add_argument("--extra-val", nargs="*", default=[], metavar="NAME=FILE",
                    help="further validation files, logged as val_NAME/*")
    ap.add_argument("--buffer-size", type=int, default=5_000_000,
                    help="shuffle buffer of the training loader (samples)")
    ap.add_argument("--no-cudagraphs", dest="cudagraphs", action="store_false",
                    help="compile without CUDA graphs (default: mode reduce-overhead, "
                         "~30%% faster, same training up to GPU rounding noise)")
    ap.add_argument("--no-compile", action="store_true",
                    help="do not torch.compile the training loss (eager mode)")
    ap.add_argument("--limit-batches", type=int, default=None,
                    help="benchmark: train only this many batches per epoch, no validation")
    ap.add_argument("--limit-val-batches", type=int, default=None)
    ap.add_argument("--avg", action="store_true",
                    help="also keep EMA and SWA weights; validated and exported as "
                         "<run>-ema_<epoch>.quant / <run>-swa_<epoch>.quant next to the normal ones")
    ap.add_argument("--ema-half", type=int, default=5000, help="--avg: EMA half-life in steps")
    ap.add_argument("--swa-start", type=float, default=0.67,
                    help="--avg: SWA averages from this fraction of all steps on (0.8 = last 20 %%)")
    args = ap.parse_args()
    torch.set_float32_matmul_precision("highest" if args.precision == "fp32" else "high")

    positions = sample_count(args.train)
    if args.train_limit:
        positions = min(positions, args.train_limit)
    prefix = args.run or (f"value{args.l1}" + (f"_b{args.buckets}" if args.buckets != 128 else ""))
    run = f"{prefix}_{positions / 1e6:.1f}M" + ("_fastdev" if args.fast_dev else "")
    # the bucket scheme next to the nets: the tools tell F and G (both 256 buckets) apart by it
    open(os.path.join("Networks", run + ".scheme"), "w").write(f"{args.buckets}\n")
    ckpt_dir = os.path.join("Networks", run + "_ckpt")
    print(f"run {run}: {positions:,} training positions from {args.train}"
          + (f", {args.buckets} buckets" if args.buckets != 128 else ""))

    model = Experimental.ValueNetwork(run_name=os.path.join("Networks", run), l1=args.l1, num_buckets=args.buckets,
                                      dual_act=args.dual_act, residual=args.residual,
                                      res_buckets=args.res_buckets, res_depth=args.res_depth, lut_act=args.lut_act)
    assert not args.lut_act or args.residual, "--lut-act needs --residual"
    model.ft8 = args.ft8
    model.block_penalty = args.block_penalty
    model.block_sat = args.block_sat
    if args.hl_bins:
        model.add_hl_head(args.hl_bins, args.hl_weight, args.hl_sigma)
    model.opt_name = args.optimizer
    model.weight_decay = args.weight_decay
    model.base_lr = args.lr
    model.schedule = args.schedule
    model.warmup_frac = args.warmup
    lim = args.limit_batches or (20 if args.fast_dev else None)
    steps_per_epoch = min(positions // args.batch_size, lim) if lim else positions // args.batch_size
    model.total_steps = steps_per_epoch * (1 if args.fast_dev else args.max_epochs)
    model.use_compile = not args.no_compile
    model.use_cudagraphs = args.cudagraphs and not args.no_compile
    # same compressed step schedule as the policy net: total decay 0.93**29
    model.gamma = 0.93 ** (29 / max(1, args.max_epochs - 1))
    print(f"lr schedule: {args.schedule}, {args.max_epochs} epochs, peak lr {args.lr:.1e}, "
          f"final lr {args.lr * 0.93 ** 29:.2e}" + (f", gamma {model.gamma:.4f}" if args.schedule == "step" else ""))
    if args.block_penalty:
        print(f"block penalty {args.block_penalty:g} (blocks of {model.BLOCK} accumulator outputs)")
    data = Experimental.PolicyLitDataModule(num_buckets=args.buckets, train_data=args.train, train_limit=args.train_limit, train_min_pieces=args.min_pieces, train_low_keep=args.low_keep, train_threat_keep=args.threat_keep, val_data=args.val,
                                            batch_size=args.batch_size,
                                            buffer_size=args.buffer_size, kind="value",
                                            rotate=args.rotate_epochs)
    limits = {}
    if args.fast_dev:
        limits = dict(limit_train_batches=20, limit_val_batches=5, log_every=10)
    if args.limit_batches:
        limits = dict(limit_train_batches=args.limit_batches, limit_val_batches=0)
    if args.limit_val_batches is not None:
        limits["limit_val_batches"] = args.limit_val_batches
    extra_val = []
    for spec in args.extra_val:
        name, path = spec.split("=", 1)
        extra_val.append((f"_{name}", Experimental.ThreadedBatchLoader(
            Experimental.PolicyBatchDataSet(args.batch_size, 10**9, path, False, one_pass=True), kind="value", num_buckets=args.buckets)))
    lean_loop.fit(model, data.train_dataloader(), data.val_dataloader(), run,
                  max_epochs=1 if args.fast_dev else args.max_epochs,
                  ckpt_dir=ckpt_dir, resume=args.resume, precision=args.precision, avg=args.avg,
                  avg_opts=dict(ema_half=args.ema_half, swa_start=args.swa_start), extra_val=extra_val, **limits)
