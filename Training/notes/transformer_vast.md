# Transformer research net: notes for a later run (e.g. on a rented RTX 5090)

Status 2026-12-09: prepared and smoke-tested, **not run** (cancelled by the owner before the first local run).
The net is a research tool: the owner does not want it in the engine. Possible later uses: a transformer-only
CheckerBoard DLL, finding NNUE blind spots, guiding BookGen, human-like play levels (see "Uses" below).

## Script

`Training/train_transformer.py` (run from `Training/`, Python venv with the `string_sum` loader wheel; the cp312 wheel
works on the Vast 5090 image, PyTorch 2.9 + cu128):

    ~/training/bin/python train_transformer.py --run NAME --policy-only --layers 8 --dim 256 --heads 8 \
        --train TRAIN.children.samples --val VAL.children.samples \
        --positions 300000000 --epochs 1 --batch-size 2048 --lr 1e-3 [--resume]

- Input: one token per dark square (empty / own man / own king / opponent man / opponent king; side to move = white,
  as in the data), learned square embeddings, pre-norm transformer blocks (SDPA attention, GELU MLP x4).
- Policy head: 4 logits per square token = the engine's 128-move encoding (4 * from + direction); quiet positions only.
  Loss: soft label softmax(child score / 20), rows with >= 2 moves (as train_policy.py).
- Value head (omit with `--policy-only`, the owner's choice for the first run): mean token -> MLP; loss MSE of
  sigmoid(logit) vs sigmoid(value / 127), weight `--value-weight 50`.
- bf16 autocast, AdamW (betas 0.9/0.95, wd 0.01 on matrices), cosine LR with 2 % warmup, grad clip 1, torch.compile.
- Every `--eval-every` steps (default 10,000): checkpoint `Networks/<run>_tf_ckpt/last.pt` (`--resume` continues the
  step count; the loader restarts at a random record) and validation. Log lines `step ...  pos/s ... eta`.
- Validation prints the transformer next to the embedded nets evaluated by the same code (QAT models from
  `vast_sync/Networks/policy_ft8_1B40_998.5M_ckpt/last.ckpt` EMA and `value4b_res8_lk01_3997.5M_ckpt/last.ckpt` SWA;
  copy them to the machine or pass `--no-refs`): policy CE, regret, top-1 within 10 cp, blunder rate (> 50 cp);
  value loss (all / 9+ / 10+). With a value head also on the label-check sets (`--extra-val NAME=FILE`, defaults
  `TrainingData/labelcheck/B_x1.val` = 2.5k labels and `R_x20.val` = 50k labels).
- Smoke test (CPU): `CUDA_VISIBLE_DEVICES= train_transformer.py --run tf_smoke --device cpu --layers 2 --dim 64 --heads 4
  --batch-size 256 --positions 200000 --max-steps 300 --eval-every 300 --eval-batches 10` (delete
  `Networks/tf_smoke_tf_ckpt` afterwards). Reference numbers of the embedded policy net on new.val in this code:
  regret ~21-22, tie10 ~0.88-0.89 (engine --policy_eval: 21.88 / 0.880).

## Data

- Training: the 1B policy set, `/mnt/c/TrainingData/train.children.samples` (48.9 GB, POL1 with children, shuffled;
  `--positions N` = first N records). Packed copy for uploads: `TrainingData/train1b.policy.dhz` (19.9 GB,
  `movegen unpack IN.dhz OUT.pol1 [threads]`, byte-identical; the movegen binary needs glibc 2.39).
- Validation: `TrainingData/new.val.children.samples` (122 MB, 2.5M positions, old labels).
- Only quiet positions (the generator never samples positions with a capture for the side to move).

## Throughput and sizes (estimates unless marked measured)

- 5090 at ~50 TFLOPS achieved (bf16; to be checked with the first run): training costs ~6 x params x 32 tokens per
  position. One pass over 1B positions: 8 x 256 (6.4M) ~7 h, 12 x 384 (21M) ~22 h, 16 x 512 (50M) ~2.2 days,
  24 x 768 (170M) ~8 days. One month ~1.3e20 FLOPs: ~200-300M parameters for 3-4 passes over 1B (recommended over
  ~650M for one pass or ~70M for 10 passes).
- Inference on a 5090 with batching (bf16, ~60-70 TFLOPS): 8 x 256 ~100-150k positions/s, 16 x 512 ~20k/s, 250M ~4k/s
  (FP8/int8 ~2x). Batch 1: ~0.5-1 ms (CUDA graphs ~0.1-0.3 ms), i.e. 10-100x one CPU core.
- CPU, one thread, PyTorch fp32, 9800X3D under load (**measured**): 8 x 256 10.9 ms per position, 12 x 384 32 ms,
  16 x 512 80 ms (batch 16: 6.3 / 19 / 45 ms per position); ResNet 10 x 128 9.8 ms, 20 x 256 54 ms. Within 100 ms on
  one core: ~60-80M parameters fp32; 250M with a hand-written int8 AVX-512 VNNI kernel ~40-60 ms (ONNX Runtime int8
  ~80-150 ms); 8 cores ~4-6x faster for large nets.

## Plan (owner's order)

1. First run: 8 x 256 policy-only, 300M positions, 1 epoch (local GPU ~1 day, 5090 ~2-3 h).
2. Scaling series on the same 100M positions (e.g. 4 x 128, 8 x 256, 12 x 384): loss / regret per doubling of size,
   then choose the size of a long run.
3. **Captures** (needed for a pure policy player): keep the existing data; measure with an instrumented generator run
   (same sampling rule as the 1B set: nodes=1500 prob=0.05) the share r of positions with >= 2 capture options and how
   often "most material" is wrong; generate ~r x 1B such positions (or fewer with a higher weight), label every capture
   option with the usual node budget (new child-move format: from, landing square, captured pieces for ambiguous
   paths), mix them in. Policy head from-square x to-square (32 x 32 bilinear query-key head, Lc0 style; masked to the
   legal moves; the quiet targets map from the 128 codes to from -> to). A dense 1024-way output layer would leave
   rare moves with untrained weight rows: avoid it.
4. **Teacher distance** (owner): if the net gets close to its teacher, relabelling at a higher budget is reasonable for
   it (exception to "no relabelling"). Value yardstick (label check, 10+ pieces, loss vs 50k labels): 2.5k labels
   0.0035, 5k 0.0024, 10k 0.0015, 20k 0.0007, embedded NNUE static 0.0125. Policy: a deep comparison set is still
   missing (~100k new.val positions, children rescored at 8x the budget, ~15-30 min with all cores).

## Endgame for a transformer-only DLL

- Database positions: WLD + Kingsrow MTC (moves to conversion): among winning moves take the smallest MTC, when losing
  the largest; MTC stores only larger distances, so a few-ply WLD search finds close conversions. Code exists
  (`TableBase::load_dtw_base` / `probe_dtw`, Endgame.cpp); the CheckerBoard DLL loads only WLD today.
- History planes as input would teach nothing with our labels (labels of isolated positions never depend on the game
  history) and do not create progress anyway. Before the database: the DLL's game history (game_board,
  is_repetition) + a rule "never repeat when ahead if an alternative is not much worse".
- GPU in a DLL: ONNX Runtime with the DirectML provider (any DX12 GPU) + its CPU provider as fallback, C API, shipped
  as onnxruntime.dll + DirectML.dll (~20-30 MB), ~1-2 days; CUDA with own kernels: NVIDIA only, MSVC-built helper
  DLL, ~1-2 weeks.

## Uses besides playing

NNUE blind spots (large transformer/NNUE disagreement -> more weight or deeper labels for those positions);
distillation targets for the NNUE; BookGen guidance (policy picks moves to expand, value screens lines); balanced
test books; human-like play levels by sampling the policy with a temperature; analysis (difficulty, mistakes in human
games); long term an AlphaZero-style self-improvement loop with MCTS on the GPU. "Thinking longer": MCTS with the net
is the proven route; recurrent / looped transformers ("deep thinking" networks) are the research option. Reference
for a pure no-search net: Ruoss et al. 2024, "Grandmaster-level chess without search" (270M transformer trained on
Stockfish values).

## Vast reminders

Never put Google credentials on a rented machine; the owner creates and pays for machines. Data upload: the packed
`.dhz` file (unpack on the machine). The loader is not the limit on a 5090 (several million positions per second).
