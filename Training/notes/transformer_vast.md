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
- Training data as chunks instead of one file: `--train-chunks DIR` (the relabelling run's `out/` folder or a copy
  of it); see "Chunk reader" in the section "Label depth, value labels, second pass".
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

## First 5090 run (owner, 2026-12-12): 16 x 512 (was planned as 16 x 256), Muon, one pass over 1B

Local tests (3060 Ti, 6,000 steps of 2,048 + 121 capture rows, new.val regret / top-1 tie10; embedded NNUE 21.9 / 88.0 %):
8 x 256 old init AdamW 52.4 / 80.6 % (end); 16 x 256 old init stalls at lr 1e-3, 5e-4 ok; **`--init scaled`** (GPT-2 style,
block outputs / sqrt(2 * layers)) removes the early plateau: 16 x 256 AdamW 33.2 / 85.2 % at step 5,000; **`--optimizer muon`**
(block matrices; torch.optim.Muon, adjust_lr_fn match_rms_adamw, same lr 1e-3): 8 x 256 **19.5 / 88.7 %, blunder 7.3 %**
at step 6,000 (captures regret 11.0, top-1 94.3 %; "most material" 56.9 / 72.0 %), = NNUE level from step 4,000;
8 x 256 AdamW with the same init 54.2 vs Muon 40.1 at step 1,000 (stopped). Depth 2/3/5 searches on 20,000 new.val
positions (same engine as the labels): regret 7.6 / 6.6 / 5.2 (NNUE 23.2 on that subset).

Measured on the 5090 (16 layers, Muon, steady pos/s, default compile mode): 16 x 256 25,100 (~61 TFLOPS), 16 x 384 15,170
(~82), 16 x 512 10,310 (~100); `--compile-mode max-autotune` +3.8 % (16 x 256; one-off compile ~2.3 min, same losses).
One 1B pass incl. validation: ~11 h / ~18.5 h / ~27 h. The owner chose 16 x 512 (run `tf16x512_muon_1b`, `/workspace/dh/run_1b.sh`
in tmux session `train`: --dim 512 --compile-mode max-autotune --eval-every 600 --eval-batches 50, else the command below).

Command (no --accum on the 5090; CUDA graphs and capture prefetch are on by default):
`train_transformer.py --run tf16x256_muon_1b --policy-only --layers 16 --dim 256 --heads 8 --init scaled --optimizer muon
--lr 1e-3 --batch-size 2048 --positions 998472020 --epochs 1 --eval-every 5000 --eval-batches 100 --train DATA/train.children.samples
--val DATA/new.val.children.samples --captures DATA/cap.train.cap1 --captures-val DATA/cap.val.cap1 --capture-frac 0.059`
(487,535 steps; resume with --resume). Estimate before the run: regret ~10-13 after the full pass (range 8-17), ~15 after 100M.

**Paused by the owner at step 48,600 (2026-12-12, 16:25; 99.5M positions, 10 % of the pass)**, to decide about a value
head first; the owner stopped the instance afterwards. Last validation (new.val, 50 batches): CE 1.330, regret 13.6,
top-1 90.6 %, blunder 5.6 %; captures regret 7.1, top-1 95.5 %. Speed 9,420 pos/s incl. validations every 600 steps
(the full pass would have taken ~29.5 h). Curve at lr ~1e-3 (regret at step 12k / 18k / 24k / 30k / 36k / 42k / 48k):
21.1 / 17.9 / 16.6 / 15.3 / 14.8 / 14.0 / 13.5; extrapolated end ~10 (9-11.5). Local copies: checkpoint
`Networks/tf16x512_muon_1b_tf_ckpt/step48600.pt` (model + optimiser state, resumable: copy it back as last.pt and
start run_1b.sh, which has --resume), log `exp_logs/tf16x512_muon_1b_5090.log`. A net with a value head can start
from it with `--init-from` (the value head starts fresh).

**Next 5090 run: 8 x 512 (owner, 2026-12-12).** Why: about twice the speed of 16 x 512 (one 1B pass ~15 h instead of
~29 h on the 5090; about twice the MCTS evaluations per second), and on the current 2.5k labels probably not much
weaker (not measured: there is no 8 x 512 run yet). It gets a value head (settings from the local value-head tests,
below). The 16 x 512 checkpoint at step 48,600 stays as a reference.

**Local value-head and smolgen tests (2026-12-12; 8 x 256, Muon, 6,000 steps, new.val with 100 batches; columns value
loss all / 9+ / vs the 50k labels 10+ / regret / captures regret):**
- Value head with the default weight 50 (mean head, MSE): the value gradient on the trunk was ~13x the policy's; the
  policy suffered (regret 37.7 vs 25.3 for policy-only at step 3,000). Stopped. Lc0 / AlphaZero balance (policy CE x 1 +
  value x 1 on a -1..1 scale) = MSE x 4 here (trunk gradient 1.04x the policy's) or CE x 1 (0.81x).
- Flat head (Lc0: per token 32 + GELU -> 1,024 -> 128 + GELU -> 1), step 6,000: MSE x 4 0.00878 / 0.01101 / 0.01588 /
  19.8 / 10.9; **CE x 1 0.00872 / 0.01093 / 0.01580 / 19.1 / 10.6**; policy-only baseline - / - / - / 19.5 / 11.0;
  embedded NNUE 0.00667 / 0.00822 / 0.01249 / 21.9 / -. A value head at the Lc0 balance costs the policy nothing
  (CE x 1 slightly better than policy-only).
- **Smolgen** (Lc0: per layer and head a position-dependent 32 x 32 attention bias; compress to 16 channels per square ->
  128 + SiLU + LN -> heads x 128 + SiLU + LN -> shared Linear(128 -> 32 x 32); `--smolgen`, +1.76M parameters at
  8 x 256, +1.80M at 8 x 512), with flat CE x 1, step 6,000: **0.00752 / 0.00948 / 0.01417 / 16.2 / 8.6** (top-1 89.8 %,
  blunder 6.4 %): value -10..-14 %, regret -15 %, captures regret -19 %. Ahead by about 1.6x the steps throughout
  (step 3,000 = the run without it at ~5,000); no slower (8,200 pos/s locally; 8 x 512 on the 5090 ~21,000 pos/s with
  either attention kernel).
- Settings of the 8 x 512 run (`run_8x512.sh`, run `tf8x512_vs_1b`): `--value-head flat --value-loss ce --value-weight 1
  --smolgen`, else as the 16 x 512 run (Muon, lr 1e-3 cosine, batch 2,048 + 121 captures, max-autotune, one 1B pass,
  validation every 1,200 steps with 50 batches). Not yet done: ONNX / TensorRT export of smolgen, and the MCTS engine
  using the transformer's value.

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
   **Measured and built (2026-12-10):**
   - Measurement (engine `--generate --sample_captures 1`, 20,000 games, the 1B settings incl. draw adjudication and
     2-PV deviations, tiny_plus4 without ballots, no tablebase): 4.28M unique quiet positions, 1.97M capture
     positions (r = 0.46), of these 309k with >= 2 legal captures (**r = 0.072**; 84 % of capture positions are
     forced single captures and need no policy label). Options: 2: 91 %, 3: 8.6 %, 4: 0.8 %, max 7. Two paths with
     the same from and to: 0.16 % of the multi-capture positions (merged, better score). Piece counts spread over the
     whole game (4-22, peak 10-16).
   - "Take the most material" (kings 1.5, random among ties) on 20,000 labelled positions (2.5k-node budget): in
     70 % of the positions all captures take the same material; the rule is worse than the best capture by > 20 in
     36 %, mean regret ~80. Captures have to be learned.
   - Tools: `scripts/capture_data.py generate OUT.raw GAMES WORKERS` (resumable blocks of 10,000 games; ~15.5
     positions per game; ~0.12 s per game and worker), `label OUT.raw OUT WORKERS` (dedup + shuffle, every capture
     searched with 2500,2500,1500,750 nodes via `--eval-loop --children --children_ft --no_mlh`; ~150 positions/s
     per worker; resumable chunks; writes OUT.train.cap1 / OUT.val.cap1, 64-byte records), `stats FILE.cap1`.
     Records checked against the engine (stored moves = legal captures of the stored mover's-view board, 300/300).
   - Training: `train_transformer.py --head ft` (default; `--head-dim 64`) = 32 x 32 bilinear head; quiet codes
     mapped to 32 * from + to (table from the board masks, agrees with the engine; the embedded NNUE's regret in this
     layout is unchanged), `--captures X.train.cap1 --captures-val X.val.cap1 --capture-frac 0.072` (capture rows
     appended to every batch, metrics on the capture set next to the "most material" baseline). Smoke-tested
     (policy-only and with value head).
   - Volume for 1B quiet: ~4.7M games -> ~70M positions before dedup (~4.5 GB CAP1). Time: generation ~11 h +
     labelling ~10 h with 14 local workers, or ~2.5 h + ~2 h on a ~60-core rented machine. The engine binary needs
   - **Done (2026-12-11/12, local, 14 workers):** `TrainingData/captures/` (run.sh, run.log): 4.7M games in 4 h 43 min
     -> 74,731,887 positions, 59,538,082 unique; labelling 3 h 08 min (faster than estimated). `cap.train.cap1`
     59,245,623 positions (3.8 GB; positions with > 8 captures skipped), `cap.val.cap1` 250,000. Val: 2 options 90 %,
     3 9 %, 4+ 0.8 %; same material 69.4 %; "most material" worse than the best by > 20 in 36.5 %, mean regret 76.7.
     Relative to the 1B quiet set: 5.9 % (7.2 % before dedup).
   - **Local test with captures (2026-12-12, 3060 Ti):** 8 x 256, policy only, from-to head, lr 1e-3 cosine, 6,000 steps of
     2,048 quiet + 121 capture positions (`--capture-frac 0.059`, 12.3M quiet positions, ~8,500 pos/s, 24 min). Step 6,000:
     new.val CE 1.672, regret 52.4, top-1/2/3/5 (tie10) 80.6/89.5/93.9/98.1 %, blunder 15.0 % (embedded NNUE: 1.455, 21.9,
     88.0/95.0/97.7/99.5 %, 8.0 %); captures regret 37.7, top-1 87.8 %, blunder 9.1 % ("most material" 56.9, 72.0 %,
     21.7 %). A learning-rate comparison (1e-3 / 2e-3 / 4e-3, 3,000 steps each) was stopped by the owner after 1,500
     steps of the 1e-3 run: **the 1B run keeps lr 1e-3** (owner).
     Fixes from the test: CAP1 files are memory-mapped (`open_cap1`, batches decoded on demand; the old reader inflated
     the 3.8 GB file beyond the 16 GB WSL limit and crashed the VM twice); TensorBoard log `lightning_logs/<run>_tf/
     version_N` (one run; Custom Scalars tab: net and reference per metric); top-2/3/5 accuracy in both validations.
     the current build (`--sample_captures`, `--children_ft`) and glibc 2.39, else build it on the machine.
4. **Teacher distance** (owner): if the net gets close to its teacher, relabelling at a higher budget is reasonable for
   it (exception to "no relabelling"). Value yardstick (label check, 10+ pieces, loss vs 50k labels): 2.5k labels
   0.0035, 5k 0.0024, 10k 0.0015, 20k 0.0007, embedded NNUE static 0.0125. Policy: a deep comparison set is still
   missing (~100k new.val positions, children rescored at 8x the budget, ~15-30 min with all cores).
   **The relabelling includes capture positions (owner, 2026-12-13)** = the capture set (positions with a
   choice between captures: root value + a score per capture) is relabelled at the higher budget too. Single
   forced captures need no label (owner): the search follows them. The value head is trained on the capture
   set's root values already (the capture rows are in the value loss; value loss at step 430,800: 0.00387 on
   the capture validation set, 0.00330 on new.val), see `--capture_direct` below.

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

**Net alone vs search (2026-12-12, owner):** `MainEngine --policy_only 1` (match protocol: the policy net's top move,
no search; captures: minimax over the forced capture sequence, value net at the first quiet position) vs the same
engine with 8-piece TB search, mixed_40_100, TB adjudication, 1,014 games each, embedded NNUE policy: vs 1 ms (used
~2.5 ms) **9-873-132, -438 +- 28**; vs 100 ms **1-857-156, -429 +- 25** (captures by most material instead: -461 +- 28
vs 1 ms). The scale saturates (the book's advantage gives the draws): compare future pure-net players against a
fixed shallow depth (2-3) instead. Search depth vs regret on 20,000 new.val positions (`MainEngine --eval-loop
--children --depth D-1`, same engine as the labels): depth 2 / 3 / 5 regret 7.6 / 6.6 / 5.2 (NNUE policy 23.2 on that
subset); a depth-5 search needs ~650 nodes (median 530), a quarter of the 2,500-node teacher.

**MCTS engine `DarkHorse-MCTS` (owner, 2026-12-12; `Checkers/CheckerEngineMCTS/`, first version, for tests).**
MCTS (PUCT, as AlphaZero / Lc0) with the transformer policy on the GPU (LibTorch) and, until the transformer has a
value head, the NNUE value net of the alpha-beta engine (history: since 2026-12-13 the engine uses the transformer
only, see "Transformer only, no NNUE" below). It reuses CheckerEngineX (move generator, embedded nets,
tablebases) and speaks MainEngine's match protocol, so `Train --match` plays it against DarkHorse.
- Build (off by default, needs LibTorch): `cmake -DDH_MCTS=ON . && cmake --build . --target DarkHorse-MCTS` ->
  `cmake-build-debug/DarkHorse-MCTS`. LibTorch = the torch package of the training venv (`-DDH_TORCH_DIR=...` for
  another one; headers + shared libraries incl. CUDA, found through an rpath). The target does not link libstdc++
  statically (LibTorch uses the shared one). Only PolicyNet.cpp includes LibTorch. TensorRT is optional (found at
  configure time, see below); without it the engine is built with LibTorch only.
- Net: `scripts/export_transformer.py Networks/RUN_tf_ckpt/last.pt OUT.pt` writes OUT.pt (TorchScript, fp32 weights,
  checked against the training model) and OUT.onnx (for TensorRT, fp16); any batch size; needs the from-to head.
  LibTorch runs it in bf16 on a GPU (`--precision`, `--device`).
  **Default net (owner, 2026-12-12): `Networks/mcts/default.pt`**, a link to the net of choice, used without
  `--net`; now `tf16x512_muon_1b_step29400.pt` = the 5090 run's checkpoint at step 29,400 of 487,535 (quiet regret
  14.5, top-1 89.9 %; captures 8.3 / 94.6 % on 2,048 positions each; checkpoint copy in
  `Networks/tf16x512_muon_1b_tf_ckpt/step29400.pt`). To switch: download the run's last.pt, export, re-link.
  Test net of the first matches: `Networks/mcts/tf_s8x256_muon.pt` (the local 8 x 256 Muon run, regret 19.5).
- Search (Mcts.h): a node gets its value when it is created = NNUE static eval after the forced capture sequences are
  resolved (plus a one-ply search if the opponent threatens a capture, as the quiescence search), Q = tanh(eval / 254)
  = 2 sigmoid(eval / 127) - 1; exact values for "no move", database positions (`--tb_path`) and repetitions. The
  policy of a node is requested only at its second visit, in batches (default 16) with virtual loss; a single legal
  move needs none. FPU reduction 0.3 (Lc0 style), cpuct 1.5, no noise; the subtree of the played move is kept.
  Options: `--cpuct --fpu --policy_temp --value_scale --batch --collisions --threat --evals N` (fixed number of
  policy evaluations per move: deterministic, machine-independent), `--search [--position FEN --time MS]` prints
  the root moves (visits, prior, Q), `--policy_dump FILE` the legal moves' logits.
- Checks: the engine's logits = the Python model's on 4,096 new.val and 4,096 capture positions, mover White and
  Black (CPU fp32: identical to 4 decimals; GPU bf16: max difference 0.17, same top move in 99.3 % / 99.7 %), and its
  legal moves = the data's move sets in every position. Regret through the engine 20.5 / top-1 88.5 % (quiet),
  10.9 / 94.4 % (captures) = the Python validation. MainEngine bench unchanged (1842465).
- Speed (3060 Ti, 8 x 256, batch 16): 12,700 policy evaluations/s, 27,700 simulations/s; start position, 1 s: mean
  depth 16.8, deepest line 30 plies. CPU (one thread): ~300 evaluations/s. Start-up ~1.8 s (CUDA).
- First matches (MCTS 100 ms with the 8 x 256 test net; mixed_40_100, 8-piece database search for both, database
  adjudication, one game at a time; alpha-beta = MainEngine AVX2): vs 1 ms **+107 +- 59** (9-3-9, 21 games only), vs
  10 ms **-74 +- 20** (16-58-127, 201 games); vs 100 ms cancelled by the owner. The same test with the NNUE policy
  alone (no search): -438 vs 1 ms. MCTS used 80 ms per move on average (forced moves are played at once).
  **Repeated with everything since then** (policy cache, graph search, the 16 x 512 default net, TensorRT; MCTS 100 ms
  vs alpha-beta 10 ms, same conditions): **-63.2 +- 17.6** (16-52-133, 201 games, penta [0 37 62 1 0], 78.6 ms used
  per move). No real change (+11 +- 26): the gains measured in MCTS self-play (cache +49, graph +15, TensorRT +157 at
  10 ms) do not carry over to games against alpha-beta. Reading (not tested): what loses these games is not the
  number of policy evaluations but the leaf value (the NNUE's static eval, averaged) against a tactical search.
- **Policy cache (2026-12-12, default on, `--policy_cache MB` = 64, 0 = off):** different move orders reach the same
  position and each copy is its own tree node; of the policy requests of one search, repeats of an earlier request
  are 17 / 37 / 61 % at 1,000 evaluations (start position / 15-piece middlegame / 9-piece endgame), 54 / 51 / 85 % at
  10,000, 70 / 64 / 93 % at 50,000. A direct-mapped table position -> priors (80-byte entries, up to 15 moves =
  99.9 % of positions) answers them at once: the simulation goes on, a GPU batch holds new positions only. Cached
  priors = a fresh GPU evaluation (19,000 hits evaluated again with `--cache_check 1`: largest difference 0).
  Simulations per search at equal time (50 new.val positions, running engine): 10 ms 213 -> 261 (+23 %), 100 ms
  3,026 -> 5,123 (+69 %); 1 s on single positions x2..5. **SPRT vs no cache (10 ms, [0, 2], mixed_40_100, TB search
  + adjudication, one game at a time): H1 +49.1 +- 8.8** (1,026 games, penta [0 28 318 162 5], 6 min). With the
  cache the CPU is the limit in endgames (9-piece position, 1 s: ~70 % of the time in tree work + NNUE).
  Matches with MCTS engines: one game at a time (`--threads 1`; the engines share the GPU, owner); at 10 ms that
  is still ~190 games per minute. `--stats 1` prints one line per search on stderr in the match protocol. The net
  is warmed up with every batch size at start-up (the first call of a new batch size is slow).
- **Transpositions merged = graph search (2026-12-12, default on, `--dag 0` = the tree):** one node per position
  instead of one per move order (Lc0's DAG, KataGo's Monte-Carlo graph search). Statistics after D. Wu, "Monte-Carlo
  Graph Search from First Principles": visit counts live on the moves (edges); a node keeps its own evaluation v0,
  n = 1 + its moves' visits and q = (v0 - sum of visits x q(child)) / n, recomputed for the nodes of a simulation's
  path on the way back (in a tree this is exactly the classic running mean). A simulation that reaches a node which
  has more visits than the move leading to it (searched more through another parent) counts the visit, takes the
  node's value and stops ("catch-up"). **A node is (position, the positions that can still be repeated)**: the key
  holds a signature = XOR of the hashes of the positions since the last irreversible move (man move or capture; 0
  right after one, the root's from the game history). So a repetition draw is exact as in the tree (no
  graph-history interaction), the graph has no cycles, and positions after an irreversible move, the bulk, merge
  whatever the path. Why not the position alone: duplicate nodes by position / by this key: start position 72 /
  72 % (1 s), 15-piece middlegame 62 / 61 %, 9-piece endgame with a king 95 / 75 %, four kings 64 / 26 %; 50
  validation positions 54 / 39 % at 100 ms, 20 / 12 % at 10 ms. Virtual loss sits on the edges; tree reuse copies
  the subgraph reachable from the new root and rebuilds the node table.
  Checks: `--dag 0` gives the previous engine's search (identical at 200 evaluations; from ~2,000 on it differs by
  rounding only, q recomputed from the children instead of a running sum: 6,655 vs 6,670 visits on the top move) and
  every node's q equals the classic MCTS mean kept alongside (largest difference 1e-7 on up to 2.5M nodes).
  `--verify 1` walks the whole graph after every search and aborts on an error: n = 1 + the moves' visits, no
  virtual loss left, each child = the parent's position after the move with the signature and reversible-ply
  count the parent passes on, a move never has more visits than its child, priors sum to 1, the table finds every
  node, no cycle, every node reachable, and the set of repeatable positions (compared exactly, as sets) is the
  same along every path to a node, a repetition node's position is in it and no other node's is. Passed on five
  positions up to 385,000 nodes with and without the database, and after every search of 60 games with and 31
  games without the database (10 ms). It found one bug: repetitions were looked up only 250 plies back (a uint8
  count), which king endgames without a database exceed; the count is 16 bits now.
  At equal time (50 validation positions, means per search, 8 x 256 net): 10 ms 225 simulations / 225 nodes ->
  265 / 230 (36 catch-ups), 100 ms 5,394 / 5,365 -> 5,861 / 3,358 (2,475 catch-ups); the number of new positions
  evaluated is the same (the GPU sets it), the graph stops searching the same position twice.
  **SPRT graph vs tree (10 ms, [0, 2], mixed_40_100, TB search + adjudication, one game at a time, 8 x 256 net):
  H1 +14.7 +- 5.8** (2,316 games, penta [5 134 780 236 3], 13 min).
- **TensorRT back end (2026-12-12, used by default on a GPU when the engine is built with it and NAME.onnx is next
  to NAME.pt; `--backend auto|torch|trt`):** PolicyNetTrt.cpp, TensorRT 11.5 (pip `tensorrt-cu12` 11.5.0.63 in the
  training venv, installed with --no-deps; C++ headers = `include/` of github.com/NVIDIA/TensorRT at tag v11.5,
  copied to `site-packages/tensorrt_libs/include`; CUDA headers from the venv's nvidia-cuda-runtime-cu12 plus
  nvidia-cuda-nvcc-cu12 12.6.77 for crt/host_defines.h; `onnx` 1.23.2 + `ml_dtypes` for the export; CMake finds
  all of it by itself, `DH_TRT_DIR` / `DH_CUDA_RT_DIR` / `DH_CUDA_CRT_DIR`). The first start with a net compiles
  the ONNX file for this GPU (~30 s), checks it and stores the plan next to the net
  (`NAME.<gpu>.trt<version>.plan`, 114 MB for 16 x 512; built again when the ONNX file is newer); later starts
  load it (0.1 s). Build the plan with one engine start before a match (two engines starting together would both
  build it). One profile per batch-size range (1-8, 9-16, 17-32, 33-64, each with its own execution context;
  kernels are tuned for the range's top size), own CUDA stream, page-locked host buffers.
  TensorRT 11 has no fp16 switch any more (strongly typed only): the ONNX file itself is fp16. Three findings
  (16 x 512 net, 3060 Ti; all in export_transformer.py's header):
  - fp32 plans are exact but slow (batch 16: 6.1 ms, slower than LibTorch bf16);
  - **TensorRT miscompiles the policy head** (bmm of the from and to projections) as soon as it fuses the
    attention layers (fp16 and bf16 plans, every way of writing the attention, also with the head's product in
    fp32): logits off by up to 15, same top move as fp32 in 29 % of positions, no error or warning; every block's
    output was still right and PyTorch runs the same fp16 module correctly. The head written as multiply + sum
    compiles correctly;
  - layer norms in fp16 are unreliable (the residual stream reaches |x| ~ 3,900, a token's sum of squares 3e7;
    two of five builds gave wrong logits): they run in fp32.
  Because of the second point **every newly built plan is compared with LibTorch (fp32) on 256 positions from
  random games, in batches of every size class, before it is stored or used** (`--trt_check 1` repeats it for a
  stored plan): good plans differ by at most 0.03-0.05 in any logit (mean 0.002), the miscompiled one by 10.5
  (mean 0.74) and is rejected (back end auto: LibTorch is used, with a warning).
  Accuracy through the engine (2,048 new.val + 2,048 capture positions, mover White and Black, against the Python
  fp32 model): TensorRT fp16 max |logit difference| 0.075 / 0.029, same top move 2,037 / 2,044, regret 14.65 /
  8.44; LibTorch bf16 0.20 / 0.09, 2,023 / 2,041, 14.61 / 8.54 (fp32 14.54 / 8.34).
  Time per GPU call incl. the copies (16 x 512, 3060 Ti; LibTorch bf16 -> TensorRT fp16): batch 1 1.62 -> 1.24 ms,
  8 2.11 -> 1.29, 16 3.41 -> 1.82, 32 5.95 -> 3.70, 64 10.31 -> 5.91 (10,800 positions/s). In searches: 2,000
  evaluations in 264 ms vs 464 ms; at equal time (50 validation positions) 10 ms 28 -> 50 evaluations per move
  (46 -> 98 simulations), 100 ms 418 -> 756 (1,361 -> 2,903 simulations, depth 6.6 -> 7.4). 8 x 256: 12,300 ->
  19,900 evaluations/s. Batch 8 is worse with TensorRT (583 evaluations at 100 ms), 32 the same as 16 (762).
  **SPRT TensorRT vs LibTorch (10 ms, [0, 2], mixed_40_100, TB search + adjudication, one game at a time, the
  16 x 512 default net on both sides): H1 +157.2 +- 12.7** (1,026 games, W-L-D 475-40-511, penta
  [0 7 146 278 82], 5 min). At 10 ms the bigger net gets only ~28 evaluations per move with LibTorch, so nearly
  doubling them is worth far more than a doubling at longer times would be.
- **Speed profile (2026-12-12, evening):** the GPU call is 90-98 % of the search time, a leaf evaluation (NNUE +
  capture resolution) ~0.9 us. Tried and removed again: GPU/CPU pipelining (two batches in flight: -5 % evaluations
  with 16 x 512, -4..-25 % with the smolgen net), an alpha-beta capture resolution (0 mismatches on 200k positions,
  no faster), a time factor (searches already use 99 % of their time).
- **CUDA graphs (default on, `--cuda_graphs 0` = off):** TensorRT calls replayed as one CUDA graph per batch size
  (captured at first use; logits checked identical to normal calls at load time, else switched off). Evaluations per
  move, smolgen 8 x 256: 10 ms 71 -> 205, 100 ms 1,090 -> 2,224; 16 x 512: 51 -> 68, 768 -> 839. CPU share of a
  100 ms search now ~20 %. Batch 32 instead of 16 (257 vs 222 evaluations at 10 ms): SPRT stopped by the owner at
  -7.7 +- 9.0 (862 games); 16 stays.
- **Default net since 2026-12-12 (owner):** `default.pt` -> `tf8x256_smolgen_vh.pt` (local 8 x 256 smolgen test,
  step 6,000).
- **Solver (MCTS-Solver, Lc0 bounds; default on since 2026-12-12, owner; `--solver 0` = off):** int8 bounds lo/hi
  per node (mover's view); exact nodes (no move, database, repetition, and new positions whose forced capture
  sequences end in a database win / loss or no move) start with lo = hi; recompute takes the best of the moves'
  bounds (an unlinked move = unknown); a proven node keeps its exact value, simulations stop there, the root plays
  proven wins first, proven losses last. Distances (plies to the end of the proof; database = end): the quickest
  proven win, the longest proven loss. Checks: `--verify` graph checks with and without dag; 400 nine-piece
  positions, 8-piece database, proven roots against the 9-piece database: 150 (2,000 evaluations) / 161 (20,000),
  all right. SPRT on vs off (10 ms, [0, 2]): stopped by the owner at **+3.9 +- 6.2** (1,858 games); the effect
  should grow with time (more proofs), adjudication at 8 pieces hides most of it.
- **Leaf value from the transformer's value head (`--net_value 1`, default 0):** a new position without a capture
  is queued for the net (policy and value in one call, Lc0 style), its simulation backed up after the batch;
  positions with a capture keep the NNUE capture resolution (the value head saw quiet positions only). The export
  puts the value logit into output 12 (from square 0 to 12: no move can do that) and writes NAME.value;
  q = tanh(127 logit / value_scale). Checked: graph checks in both modes, TensorRT self-check on all 1,024 outputs,
  value slot against new.val (corr 0.969, loss 0.00928 on 9+). 100 ms: 2,521 evaluations / 6,243 simulations vs
  2,150 / 8,469 with the NNUE leaf. Net: `Networks/mcts/tf8x256_smolgen_v.pt`.
- **Matches MCTS 100 ms vs alpha-beta (MainEngine) 10 ms** (mixed_40_100, TB search + adjudication): with solver,
  CUDA graphs and the smolgen net, NNUE leaf **-23.5 +- 29.8** (74 games, stopped; before -63 +- 18); value-head
  leaf **-27.0 +- 21.8** (116 games, stopped): the 6,000-step value head (loss ~13 % worse than the NNUE) is
  already about as good as the NNUE leaf. With snapshots of the 8 x 512 run (value head, default net from
  2026-12-12 20:20: `Networks/mcts/tf8x512_s33600.pt`; ~1,360 evaluations per 100 ms move): step 30,000 -42.5 +- 22.7
  (148 games), step 33,600 -31.1 +- 24.7 (112 games), step 50,400 -49.1 +- 27.0 (114 games), at 300 ms (~ a 5090 at 100 ms, est. 2.5-3.5x the 3060 Ti at batch 16) +-0 +- 49 (28 games), all stopped; step 81,600 +-0.0 +- 26.3 (82 games, stopped); step 90,000 -22.9 +- 15.2 (182 games, W-L-D 24-36-122, penta [0 15 73 3 0], stopped); step 102,000 (full match) -24.4 +- 18.1 (201 games, W-L-D 30-44-127, penta [0 22 70 8 0]); **final net (step 487,535), latest engine (own back end, transformer only, capture_direct, headroom 8; ~1,390 evaluations / ~3,090 simulations per 100 ms move): -3.4 +- 15.8** (202 games, W-L-D 34-36-132, penta [0 12 79 10 0], stopped by the owner at 201; log `exp_logs/mcts_final_100ms_vs_ab_10ms.log`; opponent as before: the AVX2 alpha-beta build `Engines/polonly`, bench 3.6M nodes/s, the AVX-512 build does 4.8M); equal time 10 ms vs 10 ms (step 81,600): **-138.0 +- 13.6** (401 games, W-L-D 15-167-219, penta [5 141 54 0 0]); 30 ms vs 10 ms (~ a 5090 at 10 ms) -73.7 +- 25.4 (110 games, W-L-D 11-34-65, stopped); step 66,000 (full match) -27.9 +- 18.6 (201 games, W-L-D 19-35-147, penta [0 24 68 8 0]) (full learning rate, to be repeated with the final net).
- **Pure policy player vs alpha-beta depth 1** (2026-12-12; MCTS engine `--evals 1 --policy_cache 0` = the move with the
  highest prior, no search; 8 x 512 step 33,600; MainEngine `--depth 1` incl. quiescence; mixed_40_100, TB search +
  adjudication): **-99.0 +- 25.7** (401 games, W-L-D 72-183-146, penta [41 55 83 16 5]). MainEngine's match protocol
  now honours `--depth` (before: always MAX_PLY; default unchanged, bench 1842465).
  Reference, same conditions: the embedded NNUE policy net alone (MainEngine `--policy_only 1`) vs depth 1
  **-225.0 +- 27.0** (401 games, W-L-D 18-247-136, penta [70 91 36 3 0]): the transformer policy is ~125 Elo
  stronger as a pure policy player.
  Step 45,600 (default net from 20:42): **-97.1 +- 25.6** (401 games, W-L-D 77-187-137, penta [35 70 70 19 6]).
  Step 79,200 (default net from 21:44), 4,001 games: **-60.7 +- 7.8** (W-L-D 906-1599-1496, penta [259 611 756 311 63]).
  Directly, transformer step 45,600 pure policy vs the NNUE policy net pure policy: **+135.0 +- 30.2** (401 games,
  W-L-D 223-74-104, penta [7 17 56 61 59]).
  Repeated with 4,001 games: **+141.3 +- 9.0** (W-L-D 2189-645-1167, penta [39 157 579 672 553]).
  Step 50,400 (default net from 20:51), 4,001 games: **+140.0 +- 8.8** (W-L-D 2147-616-1238, penta [42 146 576 712 524]).
  Step 72,000 (default net from 21:31), 4,001 games: **+153.2 +- 8.9** (W-L-D 2240-581-1180, penta [32 129 565 697 577]).
  **Final net** (step 487,535, 2026-12-13; `Networks/mcts/tf8x512_final`, back end own, 4,001 games each): vs the NNUE
  policy net pure policy **+268.6 +- 10.3** (W-L-D 2820-224-957, penta [4 38 270 735 953]); vs alpha-beta depth 1
  **+51.4 +- 7.6** (W-L-D 1442-855-1704, penta [68 337 737 656 202]); consistent with each other (NNUE policy vs
  depth 1 -225). Logs `exp_logs/mcts_policy1eval_final_vs_*_4000.log`. With the NNUE-free engine a capture root
  is decided the same way (highest prior of the from-to head; no visits with one evaluation).
  Final net vs deeper searches (owner, 4,001 games each): depth 2 **-11.4 +- 7.1** (W-L-D 1034-1166-1801, penta
  [122 514 805 491 68]); depth 3 **-80.2 +- 7.1** (W-L-D 640-1548-1813, penta [217 763 754 242 24]). The policy alone
  plays just below a depth-2 search, as its regret says (7.3; depth 2: 7.6, depth 3: 6.6).
  Depth 4 (2026-12-14, owner; same set-up, net in fp16 `q8=0`, relabelling paused for the 2 minutes): **-124.1 +- 6.9**
  (4,001 games, W-L-D 443-1814-1744, penta [297 903 681 112 7], log `exp_logs/mcts_policy1eval_final_vs_ab_depth4_4000.log`).
  Depth 5 (2026-12-17, owner; same set-up): **-162.1 +- 7.2** (4,001 games, W-L-D 280-2023-1698, penta [393 1032 502
  70 3], log `exp_logs/mcts_policy1eval_final_vs_ab_depth5_4000.log`).
  Ladder steps: depth 1 -> 2 -63, 2 -> 3 -69, 3 -> 4 -44, 4 -> 5 -38 (my guess before the match: -60..-70). Yardstick for the net of the 4B
  relabelled data (owner's expectation: about depth 4 or slightly below): the same match.
- **Tactics test set (2026-12-14, owner)**: `scripts/tactics_eval.py` (build / engine / nets / report), files
  `TrainingData/tactics/t100.*`. 20,000 of new.val's 351,548 "only move" positions (best label >= 100 above every other
  move, scores clamped +-500, 9+ pieces, quiet; 1,792,449 eligible). Players: alpha-beta with every move searched to
  depth k ("children at depth k" ~ root depth k + 1, today's engine, 8-piece database), the final 8 x 512 policy alone
  (step 487,535, PyTorch) and the embedded NNUE policy alone. top1 = within 10 of the best label:
  root depth 2 0.892, 3 0.909, 4 0.921, 5 0.924, 6 0.929, 7 0.932; transformer 0.902; NNUE policy 0.761.
  By gap (neutral split): 100-200 tf 0.808 = depth 3 (0.808), 200-400 tf 0.894 (depth 2 0.885, 3 0.907), 400+ tf 0.978
  (depth 2 0.979, 7 0.989: ~2 % crude misses a depth-2 search avoids). By pieces: 9-12 tf 0.932 = depth 7, 13-16 0.885
  (depth 2 0.882), 17-24 0.852 (below depth 2, 0.868): the net is weakest on full boards. On the 2,157 positions depth 2
  misses: tf 0.491 = depth 4; on the 1,587 depth 4 misses: tf 0.501, depth 7 0.441 (these subsets are biased against
  alpha-beta: its errors are correlated across depths). Half of the net's 1,954 misses are also missed by depth 2,
  depth 7 finds 68 % of them. Caveat: the labels are the same kind as the net's training labels (November engine,
  2.5k nodes), alpha-beta searches with today's eval. Note: the validation loader does not keep the file order; the
  script matches rows to records by pieces + (move, clamped label).
  Per piece band (owner: the full boards are short of data), share of the 1B data / net / depth 2 / depth 7:
  9-10 25.5 % 0.945 / 0.911 / 0.930; 11-12 20.1 % 0.922; 13-14 12.2 % 0.895; 15-16 7.9 % 0.872; 17-18 4.5 % 0.859 /
  0.863 / 0.924; 19-20 1.6 % 0.841 / 0.880 / 0.939; 21-22 0.2 % 0.790 / 0.850 / 0.930 (100 positions). The net follows
  the data share, depth 7 is flat. The 4B data has the same shares (<= 8 24.8 %, 9-12 49.0 %, 13-16 20.1 %, 17-18
  4.3 %, 19-20 1.6 %, 21-24 0.3 %), i.e. 4x the full-board positions in absolute numbers, no more as a share.
  Learning curves per band (checkpoints of the 1B pass, batch 2048, cosine lr; `--tag sSTEP` files): top1 at step
  30k / 102k / 410k / 487.5k: 9-10 0.897 / 0.918 / 0.944 / 0.945; 13-14 0.832 / 0.861 / 0.892 / 0.895; 15-16 0.792 /
  0.823 / 0.871 / 0.872; 17-18 0.776 / 0.809 / 0.846 / 0.859; 19-20 0.762 / 0.795 / 0.834 / 0.841; 21-24 (100 positions)
  0.71 / 0.76 / 0.81 / 0.79. From 102k to the end (4.8x the data, lr tail included) the misses fell by 22-33 % in every
  band (9-10 -33 %, 13-14 -24 %, 17-18 -26 %, 19-20 -22 %), ~-13 % per doubling: no band levels off, the full
  boards are behind by a roughly constant factor (partly harder positions: depth 2 also drops 0.911 -> 0.850).
  Extrapolated to 4x the data: 19-20 misses 0.159 -> ~0.12 (= depth 2 there), 17-18 0.141 -> ~0.11.
- **Full boards: label calibration and policy label depth (2026-12-14, owner).** Calibration (labelcheck, same engine,
  1M positions, |label| < 500): mean |label| 50k / 2.5k = 1.08 (9-16 pieces), 1.11 (17-18), 1.14 (19-20), 1.16
  (21-24); 50k labels also ~+10 higher for the side to move at 17+ pieces. Deep VALUE labels for the band only would put
  a ~14 % scale step + ~10 at the band edge (exchanges cross it) -> owner's option: deep labels for the move scores
  (policy) only, value from a normal 2.5k search. Policy label depth (`scripts/label_depth_check.py`, 3,000 quiet
  19+-piece positions of new.val, every move searched with the relabelling's settings; files TrainingData/labeldepth/):
  against 1M nodes per move (300 positions): the 1B set's November labels regret 15.8 (top1 0.907, blunder 6.0 %),
  today's engine 2.5k 8.4 (0.947, 3.0 %), 10k 7.3, 50k 4.8 (0.967, 2.0 %), 200k 2.3; against 200k (1,000
  positions): Nov. 14.1, 2.5k 8.6, 10k 5.3, 50k 3.0. The relabelling alone halves the full-board label regret; 10k adds
  little, 50k is the real step. 50k per move: ~0.36 s per position per process (~3.8M positions a day with 16).
  Band expansion (`MainEngine --expand`, moves within W of the best by a 1,000-node search, kings not expanded, >= 19
  pieces): from the start position alone, stopped unfinished after 93 min (one process each): W 50 1.80M quiet + 3.15M
  refutation positions, W 100 2.56M quiet + 2.53M refutation; the plausible 19+ set is millions from the start
  position alone (with the ~2,400 ballots as roots: tens of millions). For the real run: a cheaper scoring search
  than 1,000 nodes per move, all roots in parallel.
  Labels and nets per band against 200k nodes per move (1,000 quiet positions of new.val per band, relabelling budgets
  scaled, 9-piece database; regret / top1): 9-12 pieces: November labels 2.82 / 0.981, today's 2.5k 0.68 / 0.987,
  transformer (final 8 x 512, policy alone) 4.3 / 0.977 (vs its November labels 4.7 / 0.948), NNUE policy 19.6;
  13-16: Nov. 6.69, today 5.72, transformer 10.8 / 0.945 (vs Nov. 11.2), NNUE 35.5; 19+: Nov. 14.1, today 8.6,
  transformer 39.9 / 0.817 (vs Nov. 33.8 / 0.768), NNUE 81.2. Net error / label error: 1.5x (9-12), 1.6x (13-16),
  2.8x (19+). The net agrees more often with the deep search than with its own labels in every band (it averages out
  label noise). So: with few pieces the net is near its teacher and the relabelling's labels (database: -76 % label
  regret at 9-12) raise its ceiling; on full boards its own error dominates (data / size). Owner: add full-board
  positions with normal labels, no deep labels for now.
  Alpha-beta on the same 1,000 positions per band against the 200k reference (regret; every move searched to depth
  k - 1 = root depth k; no database): 9-12 d2 5.5, d3 2.5, d4 3.4, d5 3.1, d6 3.4, d7 2.3 (transformer 4.3); 13-16 d2
  12.7, d3 14.0, d4 8.4, d5 10.8, d6 8.5, d7 7.7 (transformer 10.8 = depth 5); 19+ d2 31.7, d3 30.8, d4 24.3, d5 22.6,
  d6 19.5, d7 13.7 (transformer 39.9 = below depth 2). Estimate for 19+ (-10..15 % per doubling of that band's data,
  from the tactics curves): 4B ~29-32, with 16 x 768 ~24-29 (depth 3-4); depth 5 (22.6) needs ~1-1.5 more doublings
  of full-board data, i.e. ~75-150M extra 19+ positions on top of the 4B run's ~76M.
- **Pure policy player vs a material-only engine (2026-12-14, owner):** MainEngine `--material_eval K` (test opponent,
  default off, bench 1842465 unchanged): evaluation = men 100 + kings K (1 = 130), clamped +-500, no policy net (quiet
  moves unordered, no LMP), 10.4M nodes/s (bench); no database search. Final 8 x 512 (step 487,535, fp16, one
  evaluation) vs it, 2,001 games each, mixed_40_100, TB adjudication (logs `exp_logs/mcts_policy1eval_final_vs_material_*`):
  depth 2 +673.9 +- 43.9 (W-L-D 1930-10-61), depth 4 +564.9 +- 30.9 (1867-15-119), depth 6 +513.3 +- 27.3 (1827-24-150),
  depth 8 +433.9 +- 21.1 (1727-30-244), depth 10 +387.6 +- 19.0 (1657-44-300), 1 ms +328.3 +- 16.6 (1551-75-375; the
  material engine reaches depth ~9-10 and ~2,500-3,800 nodes in 1 ms). About -45 Elo per 2 plies of the opponent.
- **Pure policy player as a CheckerBoard DLL (2026-12-14, owner; for a comparison with Cake 1.81):** CMake
  `-DDH_MCTS=ON -DDH_MCTS_POLICY_PLAYER=ON -DDH_MCTS_INT8=OFF -DDH_MCTS_NET=.../tf8x512_final.dht` builds
  `DarkHorse-Policy-0.1.dll` (56.9 MB): the MCTS DLL with one net evaluation per move (the move with the highest
  prior), no policy cache, fp16 as in the Linux matches, registry key HKCU\Software\DarkHorsePolicy (database
  settings fall back to the alpha-beta DLL's key, as the MCTS DLL). The time level does not matter. Checked with the
  harness: on the start position + 20 mixed_40_100 openings move and score identical to `DarkHorse-MCTS --evals 1
  --policy_cache 0 --q8 0` (21 of 21); first move 2.7 s in the harness (set-up; CheckerBoard does it at "name"),
  then 0.6 ms per move. Copied to C:\Users\leagu\DarkHorse.
  **Against a 1 ms search (owner, 2026-12-13):** alpha-beta with a node budget of 2,300 per move (= what 1 ms does on
  the idle machine: 2.3M nodes/s in short searches, 2,075 nodes in completed iterations, depth 7.8; used 0.99 ms per
  move in the match; node budget because the owner's CheckerBoard match was running), policy evaluated on the CPU
  (`backend=torch device=cpu`, OMP_NUM_THREADS=1, 14 ms per move, GPU untouched), 2 games in parallel:
  **-232.8 +- 7.3** (4,002 games, W-L-D 65-2406-1531, penta [590 1170 232 9 0]; log
  `exp_logs/mcts_policy1eval_final_vs_ab_2300nodes_4000.log`). 56 of the 65 wins were win + loss pairs (the policy
  lost the reverse game), 9 win + draw. Control, the NNUE policy alone vs the same opponent on the same openings:
  **-429.1 +- 12.6** (4,002 games, W-L-D 2-3379-621, penta [1388 600 12 0 0]): it wins 2 games, so the
  transformer's wins are not free opening wins, they need an advantageous opening AND good enough play.
  Node counts of fixed-depth searches (100 positions, with the 8-piece database): depth 1 35, depth 2 90, depth 3
  222, depth 5 671 (means). So the policy alone plays like a search of ~100 nodes; its value teacher is a
  2.5k-node search, its policy teacher in effect ~20k nodes (every move searched with 2.5k). Owner: in theory the
  net could get much closer to its labels; the gap is imitation, not label quality.
  CPU speed of the final 8 x 512 (PyTorch fp32, one thread, 9800X3D during the CheckerBoard match): 20.0 ms per
  position, 13.4 ms per position in a batch of 16.
- **Value targets not clamped (owner, 2026-12-12):** `train_transformer.py --value-clamp` default 0 (was +-500, the
  NNUE's range): database and no-move results (+-(10000 / 13000 - plies)) become targets ~1.0 instead of 0.981;
  loader `PolicyBatchProvider.set_value_clamp` (wheel of 2026-12-12; old one kept as
  `Rust/wheels/movegen-0.1.0-before-vclamp.whl.bak`). Validation still reports the loss with +-500 (comparable).
  Used by the 8 x 512 run.
- **`--search` display:** one status line updated in place (q first), a new line only when the best move changes,
  every line cut to the terminal width; move table with p = softmax(eval / 20) of the moves' q values (the soft
  labels' temperature). `--search_file` and the match protocol unchanged.
- **cpuct scan (2026-12-12):** `--cpuct_base X --cpuct_factor F` = AlphaZero's cpuct growth with the parent's
  visits (cpuct + F ln((N + X) / X); off by default, bit-identical). 10 ms, 1,000 games each vs 1.5: 1.0 +4.5 +- 8.6,
  **1.25 +8.3 +- 8.9**, 2.0 -8.3 +- 8.8, 2.5 -24.0 +- 8.5, 3.0 -48 +- 33 (80 games, stopped), AlphaZero form (1.25,
  base 19,652) +2.1 +- 8.6 (at 10 ms the root's cpuct only reaches ~1.35). 100 ms: 1.25 vs 1.5 -5.5 +- 12.1
  (252 games, stopped by the owner: to be repeated with the final 8 x 512 net; the AlphaZero form at 100 ms not run).
- Ideas, ranked (2026-12-12): (1) tune cpuct / FPU / batch size (first guesses; at the start position 96 % of
  the visits of a 1 s search go to one move); (2) leaf values from a small alpha-beta search on the idle CPU cores
  (with 16 x 512 the search thread waits for the GPU most of the time); (3) propagate exact values (solver);
  (4) cheaper evaluations beyond TensorRT: larger batches help only the small net (LibTorch, 8 x 256: 8,650 /
  23,100 / 29,200 positions/s at batch 8 / 32 / 64; 16 x 512 saturates from 16 on), CUDA graphs gave little (0.91
  vs ~1.07 ms per batch of 16); a smaller or distilled net is the remaining lever.
- Open: PUCT parameters (cpuct scan above; FPU, policy temperature untested); in a database-won position all winning
  moves count the same (WLD only; the solver's distances end at the database); one search thread, no pondering; a Windows DLL would use the own CUDA back end
  (below; TensorRT would have to be shipped and is large). Also the route to labels beyond the 2,500-node teacher
  (AlphaZero improvement loop).
- **Own CUDA back end (2026-12-13; owner: "our own backend using our own cuda kernel", correctness first, then
  speed in several passes, the CheckerBoard DLL should not be large):** `--backend own`, files in
  `Checkers/CheckerEngineMCTS/`: `tf_kernels.cu` (the kernels, CUDA C++), `tools/PtxGen.cpp` (compiles them to PTX
  with NVRTC from the training venv; `tf_kernels.ptx`, 0.5 MB of text, is in the repository and embedded with
  INCBIN, the build makes it again when it finds NVRTC), `CudaDriver.h/.cpp` (the driver API, libcuda.so.1 loaded
  at run time: no CUDA toolkit at build or run time), `TfWeights` (NAME.dht = the bare weights in fp16, written by
  export_transformer.py; 54 MB for 8 x 512), `TfRef` (exact CPU reference in fp32), `TfCuda` (the back end),
  `TfTest` (ref / gpu / stress / time / profile / gemm). Targets: `DarkHorse-MCTS` (all three back ends; auto =
  TensorRT, then own, then LibTorch), **`DarkHorse-MCTS-own`** (no LibTorch, no TensorRT: links libc and libm
  only, 2.7 MB since the NNUE nets were dropped; 13.6 MB before), `TfTest`, `PtxGen`.
  - Design: ONE kernel launch per evaluation. One block of 8 warps per SM; the blocks walk a table of phases
    together (101 phases for 8 x 512 with smolgen: layer norms, matrix products, smolgen, attention, heads) with a
    barrier between phases (an atomic counter per phase), so nothing is paid per kernel launch (~6 us each).
    Matrix products on the tensor cores (mma m16n8k16, fp16 operands; 4 steps of 16 columns are summed in fp16
    and those sums added to fp32 totals, see the second pass below), operands staged in shared memory with
    cp.async; how a product is cut over the SMs is chosen at load time per batch size by a cycle model
    (two-part cuts: the last column tiles may go to blocks of their own). Residual stream fp32, every other
    activation and the weights fp16. The start of the residual stream is kept in the L2 cache (access policy
    window, a third of the cache; Lc0's cache_opt idea: -1 % at a batch of 16).
  - **Memory synchronisation (found 2026-12-13):** the blocks read what blocks on other SMs wrote in the phase
    before with ordinary loads, and an SM's L1 cache is not told about other SMs' stores (test: one block rewrites
    a word 20,000 times, another reads it in a loop: plain loads and ld.global.ca kept the first value,
    ld.global.cg followed, a fence before each read too). PtxGen's --global-loads-cg does not reach these loads
    (the pointers come from the phase table, the compiler emits loads without an address space). The barrier
    therefore follows the PTX memory model's patterns: release = weak stores, fence, atomic add; acquire =
    volatile read of the counter, fence, weak loads (every thread runs both fences; +15 us per evaluation).
    Loading with ld.global.cg instead was +45 us (L1 fetches whole 128-byte lines for the many small loads of the
    layer norms and add-to-stream products).
  - Checks (net tf8x512_s102000; current kernel, in brackets the first version with fp32 sums): TfTest gpu, 94
    tensors against the reference: largest relative difference 2.2e-3 (1.1e-3), policy logits max 0.0202 / mean
    0.00064 (0.0149 / 0.00037), value logit 0.0030 (0.0017), top move differs in 0 (1) of 256 positions, the same
    for batches of 16 / 1 / 5 / 64 / 37; TfTest stress: 14,500 evaluations in batches of 1-64, all bit-identical
    to the batch-16 outputs. Through the engine (--policy_dump, 1,999 book positions, 17,303 move logits, against
    LibTorch fp32): own max 0.0259 / mean 0.0015, top move differs in 1 position (0.0134 / 0.0011, 2), TensorRT
    0.0512 / 0.0042 (5). Every engine start checks 8 positions against the CPU reference (0.3 s; `--trt_check 1`:
    all 256) and batches of every size up to --batch against batches of 16 (bit-identical), else the back end is
    not used.
  - Speed (8 x 512 smolgen net, 3060 Ti; after the third pass, in brackets the first version): batch of 16
    **1.07 ms** (fastest of 1,500; median 1.09) (1.51; second pass 1.24; TensorRT 1.15 in TfTest-like timing,
    1.10 per batch in the engine; LibTorch fp32 ~4.7; LibTorch bf16 / fp16 FAILS on smolgen nets: "invalid
    dtype for bias", the smolgen bias stays fp32 in the TorchScript module, not fixed); batches of 1 / 2 / 4 /
    8 / 32 / 64: 0.48 / 0.50 / 0.57 / 0.74 / 1.99 / 4.10 ms (0.62 / - / - / 1.05 / 2.7 / 5.0). In the engine:
    evaluations per second in a 2 s search own 12.2k (9.1k; second pass 10.8k), TensorRT 11.9k, LibTorch fp32
    3.3k; per move at 100 ms 1,300 vs 1,277 (935), at 10 ms 115 vs 113 (80) (own vs TensorRT); per batch in
    the engine 1.08 vs 1.10 ms. Per layer
    at a batch of 16 (us, each product alone, with its barrier): f 36 (46), h 31 (45), qkv 29 (36), hmid 11
    (15), smolgen ~19 as phases (now a side track beside q / k / v: the phase takes ~31), attention 7-9, layer
    norms 8. Outside the kernel: one launch + wait ~15 us (tokens and results in mapped host memory; with
    copies around the launch ~39 us fastest, typically 60-70).
  - **Second pass (2026-12-13, 1.52 -> 1.24 ms at a batch of 16), what was found:**
    - *fp16 sums:* the tensor units are twice as fast when the instruction sums in fp16 (38 against 19 TMAC/s;
      four warps saturate an SM either way; TensorRT's fp16 plans sum in fp16 throughout, its layer profile shows
      the 512 x 512 x 2048 product at ~20-25 us). The products now sum F16_STEPS = 4 steps (64 columns) in fp16
      and add those to fp32 totals. Measured (largest / mean logit difference to the reference, ms per batch of
      16): fp32 sums 0.015 / 0.00037, 1.52; 2 steps 0.017 / 0.00051, 1.36; 4 steps 0.028 / 0.00064, 1.30; 8 steps
      0.039 / 0.00082, 1.29; 16 steps 0.083 / 0.00083, 1.29. A warp now has at most 8 column tiles (NTMAX; with 16
      the fp16 sums did not fit the 255 registers and the kernel got slower, 1.62 ms).
    - *Operands one step ahead:* a warp that waits for its ldmatrix leaves its tensor unit idle (isolated loop, 4
      warps, of 38 TMAC/s: tensor only 31.6, with loads and conversions 26.8, loads one step ahead 31.2). Two
      operand register sets take turns. -30 us.
    - *Write-out:* an SM's store path counts 32-byte sectors (~700 M per second and SM into a target that stays
      in the cache): 4-byte stores of 16 bytes per row and instruction (what the tensor layout gives for fp16
      results) 6.5 GB/s, whole sectors ~22 GB/s. fp16 results are now staged in shared memory and written in
      16-byte pieces by all threads (products from 256 rows on; smaller ones store directly, the two barriers cost
      more there). q/k/v write-out 8.6 -> 5.9 us (what is left is the memory: ~11 GB/s per SM = the rate into
      memory that does not stay in the cache).
    - *GELU:* erff (exp, division, branches) limited the feed-forward product's write-out; now a branch-free
      polynomial (Phi(y) = 0.5 + y P(u), y clamped to +-4.5, degree 9 in u = y^2 scaled; error <= 1.3e-4;
      Chebyshev fit, `tools/gelu_fit.py`). Staging + GELU: -50 us.
    - *Limits measured:* an SM loads at most ~33 GB/s from the L2 cache (cp.async, 8 or 16 warps; 4 warps 20-22;
      plain loads are latency bound, ~1.4 GB/s per warp). The 512 x 512 x 2048 product is bound by that: every
      block needs (its rows + its columns) x 2048 x 2 bytes = 720 KB = 22 us, whatever the cut (six different
      cuts within 34-36 us in a scan of all cuts). The cut model picks the fastest or near-fastest cut of every
      big product (scan of ~100-175 valid cuts each, 0 hangs), so no re-tuning. The L2 window on the residual
      stream is worth more now: off +30 us, half +10 us, twice the size +25 us.
    - *Compiler noise:* two kernels whose PTX differs in five instructions (a development switch as a run-time
      value) differ by 15-25 us (1-2 %): the driver's code generation for a kernel at the register limit (255 +
      16 bytes of stack) is that sensitive. Differences below ~2 % between kernel variants prove nothing.
    - The TfTest gemm scan inside one process hung once (not reproduced with one process per cut); the scan
      script runs every cut in its own process with a timeout. Cause found in the third pass (the memset race).
  - **Third pass (2026-12-13, 1.24 -> 1.07 ms at a batch of 16; 1: 0.55 -> 0.48, 8: 0.88 -> 0.74, 32: 2.20 ->
    1.99, 64: 4.24 -> 4.10; steps at 16: side track 1.145, barrier order ~1.10, prefetch 1.09, mapped host
    memory 1.07):**
    - *Tokens and results in mapped host memory* (`Impl::mapped`; cuMemHostAlloc with DEVICEMAP +
      cuMemHostGetDevicePointer): the kernel reads its tokens from and writes its logits into pinned host
      memory, so an evaluation is ONE stream operation (the launch) instead of three (upload, launch,
      download). Each stream operation has its own latency here (WSL2: 14-15 us at best, far more typically):
      the three together 39 us at best. Gain: fastest -15..-25 us, MEDIAN -35..-45 us at every batch size up
      to 32 (16: 1,122 -> 1,086 us; 1: 528 -> 483 us), 64 -20 us (the kernel writes 256 KB over the bus).
      Falls back to the copies if the driver refuses the mapping; `DH_TF_NO_MAP=1` (development) forces
      them. Both paths pass the reference and stress tests. Polling a "done" word in the mapped memory
      instead of the driver's wait gave nothing (18.2 vs 18.7 us for an empty kernel: the latency is the
      launch, not the wait). Not tried: a kernel that stays alive and polls for work (would save the launch,
      ~12 us, but keeps the GPU busy and Windows stops kernels after 2 s).
    - *Where the rest goes (measured after the third pass, batch of 16, per layer: f 34, h 32, qkv 32, hmid
      11.5, attention 7, layer norms 10, bias 4 us):* the big products are balanced between their two limits.
      h alone: skeleton 4 us, tensor work without any copies 23 us (64-73 % of an SM's peak rate), copies
      without tensor work 22 us. The copy path (global -> shared, cp.async of 16 bytes) is limited PER SM:
      20 GB/s with 4 warps copying, 33 GB/s with 8, the same on 1 or on 38 SMs; a block of h has to pull
      (rows + columns) x K x 2 bytes = 786 KB, and with 38 blocks sharing 512 x 512 outputs that sum is within
      6 % of its minimum (square rectangles). f's write-out (2 MB of fp16 per layer, 9 us) is the GPU's memory
      bandwidth (2.2 MB in ~4 us = ~500 GB/s). The layer norm takes 2.1 us for 512 rows when its rows are in
      the SM's own cache, ~4 us in the net (round trips to L2 for rows other SMs wrote). So with fp16 there
      are only 1-2 % items left (an even cut of q / k / v over its 34 blocks, the next rectangle's first copy
      during the write-out, 8 fp16 steps for the chunk-128 products, attention); the next real step would be
      int8 operands (half the bytes and twice the products per tensor instruction), which changes the
      outputs and needs calibration or QAT: a decision for the owner. Attention by stage (us, cumulative,
      with its barrier): queries + keys copied 2.7, scores 2.7, bias + values copied 4.6, softmax 5.0,
      weights x values 5.4, stored 6.3-7.8: its two copies (2 MB per layer, read back from memory, the
      q / k / v output no longer sits in the cache) are ~4 us. The L2 window for the residual stream
      re-scanned after this pass (0 / 0.5 / 1.05 / 1.5 / 2.16 MB at 16: 1,091 / 1,075 / 1,062-1,071 / 1,076 /
      1,089 us): the default (a third of the cache) stays.
    - *Barrier order:* a block now says "done" (the atomic add) BEFORE it reads its next op, and waits for the
      others after it. Before, the warp that adds also read the op first, and the add went out only when that
      read had come back, on every block, the last one included: 0.6 us per phase, ~45 us per evaluation (an
      empty phase 0.9 us before).
    - *Weights fetched at the barrier* (`Op::pre`, `gemm_prefetch`): the first chunk's weights of a product do
      not depend on the phase before, so the block asks for them (cp.async) between its "done" and its wait;
      the product then copies only its activations. -7..-15 us at 16, -20 us at 1. `DH_TF_NO_PREFETCH=1`
      (development) switches it off.
    - *Phases as functions of their own* (`PHASE` = noinline): the matrix product uses all 255 registers a
      thread can have. With every phase inlined into the kernel's loop, any further value alive in that loop
      made the product's inner loops spill: a chain of ops cost 65 us (one flat loop) to 130 us (a nested
      loop) per evaluation without even being used. Called as functions (once per phase and thread, free) the
      phases keep their registers. The loop must still keep as little as it can alive across the calls: two
      more values (a gate and its target read before the block's barrier instead of after it) made the h
      product 2 us slower although its PTX was byte for byte the same (the driver compiles across the call).
      ptxas from the venv (`nvidia/cuda_nvcc/bin/ptxas -v --gpu-name sm_86`) lists registers and spills per
      function.
    - *Smolgen as a side track beside q / k / v* (`Op::chain`, `Op::gate`, `Plan::extra`): smolgen's small
      layers depend only on x, so they need not wait for the q / k / v product. A few blocks (`smol_side`: 8
      up to 8 positions, 4 at 16, 3 from 24 on) leave that product and run compress, hidden, layer norm,
      generate, layer norm as a sequence of ops of their own within the phase; every step is cut over the
      track's blocks like any product, and where a step reads what the step before wrote the blocks wait at a
      gate, a barrier among themselves alone (counters from the end of the barrier array). Four phases less
      per layer. Against the layers as phases (us per evaluation): 1 position -14, 4 -30, 8 -75, 12 -68,
      16 -105, 24 -66, 32 -109, 64 -90 (measured before the barrier order below; four barriers cost less
      now). Steps alone at 16 on 4 blocks: compress 3.8, hidden 7.8, layer norm
      1.4, generate 4.3, layer norm 5.0 (1024 wide, one warp per row) = 23 us, beside 30.7 for q / k / v on
      the other 34: the phase takes 31.6 (q / k / v alone on 38: 28.6). At 8 and fewer positions the track
      (~20 us, each step waits for memory a few times however little it computes) is longer than the product
      and sets the phase's length. The shared last layer (heads x 1024 outputs per position) stays a phase.
      `DH_TF_SMOL_SIDE=N` (development) forces N blocks, 0 = the layers as phases. Plans now differ in their
      number of phases, so every plan has its own barrier counters.
    - First form, replaced: a chain per block (each block all five layers for a few positions, no gates, the
      products with swapped operands so that a few vectors x a matrix waste no tensor work): -77 us at 16, but
      every block read both matrices whole (generate alone 12.7 us of a chain's 31), so it lost below 13
      positions (8: 0, 4: +50, 1: +85 us).
    - *Bug found (memset race):* `cuMemsetD8` returns before the memory is set and runs outside the back end's
      stream (non-blocking), so a kernel launched right after it could start before its barrier counters were
      zero and wait for ever. Until now only the passes up to a phase (traces, timings: the scan hang above)
      reset counters; with counters per plan the first launch of every plan did, and batches of 4 after batches
      of 16 hung every time. Every memset is in the stream now (`cuMemsetD8Async`).
  - Tried and removed (no gain): smolgen as one chained phase (first attempt: -37 us at 16, +30..120 us at
    1-8; the third pass's side track replaced it); layer norms that load a warp's next 2 or 4 rows before
    working on the first (+10 / +24 us at 16: they are not waiting for loads); paired fp16
    stores (faster at 32 / 64, slower up to 16; the staged write-out replaced the idea); Lc0's second idea, the
    residual add inside the layer norm instead of the product's write-out (+20 us); L2 windows on any other
    buffer (slower); GELU by an erfc formula or a polynomial while the store path still hid it (no gain then);
    layer-norm rows dealt block-first (0 at 16, -3..-6 us at 8); the polynomial GELU inlined instead of called
    (0); loads one step ahead with register moves instead of two sets (0).
  - **Triton comparison (owner's request):** Triton's tutorial tensor-core matmul with the same epilogues, tuned
    over 90 configurations, GPU time inside a CUDA graph (us; ours in brackets): f 40.1 (45.6), qkv 32.0 (36.3),
    h 43.7 (44.8), hmid 14.1 (15.3); cuBLAS through torch with bias / epilogue 51.7 / 33.9 / 47.0 / 17.7. Triton
    was 8.5 % ahead on the four products (12 us per layer) against the first version. After the second pass ours
    are f 36.2, qkv 28.6, h 31.1, hmid 10.9: 107 us against Triton's 130 (18 % ahead; Triton's kernel sums in
    fp32). TensorRT's own layer profile (IProfiler, a batch of 16, ~5 us of overhead per layer included): f 34,
    h 25, proj 14.5, q/k/v ~32; its smolgen and attention parts are slower than ours.
  - Development switches (environment): DH_TF_PTX (kernels from a PTX file), DH_TF_L2 (window bytes, 0 = off),
    DH_TF_ONE_CUT=1, DH_TF_DUMP_OPS, DH_TF_BENCH_EP / DH_TF_BENCH_TYPE (TfTest gemm), DH_TF_LAB.

- **Transformer only, no NNUE (owner, 2026-12-13: "When I build the MCTS-Engine in general, I only want the
  transformer networks. The NNUE nets should no longer be used"):** every MCTS build uses the transformer's two
  heads and nothing else. The NNUE value path, its options (`--net_value`, `--threat`, `--no_mlh`) and the embedded
  NNUE nets are gone (DarkHorse-MCTS-own 13.6 -> 2.7 MB); the MCTS targets compile only Position / Move / MoveListe /
  Line / Endgame from CheckerEngineX; a net without a value head is refused.
  - Quiet position: value and policy from one evaluation (the simulation waits for its batch).
  - Capture position: the node's value = minimax over its forced capture
    sequences (all options, both sides) of the quiet positions behind them. (Built on my wrong assumption that
    the value head saw quiet positions only; it is trained on positions with a choice between captures too.)
    **`--capture_direct 1` (2026-12-13; default since its SPRT, see below; 0 = the full resolution):** only single forced captures are
    followed; a position with a choice between captures is evaluated by the net itself, value and policy in one
    evaluation, as a node or as the end of a followed chain. Graph check ok on 100 positions in both modes;
    simulations per search at equal evaluations 149 -> 166 (10 ms), 2,835 -> 3,084 (100 ms). SPRT 1 vs 0 (10 ms, [0, 2], net step 410,400, mixed_40_100, TB search + adjudication): **H1 +6.9 +- 3.9** (4,396 games, W-D-L 814-2,855-727, penta [0 271 1573 350 4], LLR 2.97; no decision at my 4,000-game cap, LLR 2.82, then continued on new openings to a bound over all games, `scratchpad sprt_continue.py` = Sprt.h's LLR ported; the 396 added games alone +4.4 +- 13.3). **Default 1 since 2026-12-13** (owner's point: only positions with a choice between captures need an evaluation); `--capture_direct 0` = the full resolution. Each of those is exact (no move,
    database), known from the cache, or evaluated in the current batch (stored in the cache with its priors, so the
    node made for it later needs no second evaluation). An exact result makes the node terminal for the solver.
    The priors of a capture node with several options still come from the policy head at its second visit.
  - Cost: capture nodes were free (NNUE on the CPU) and now cost evaluations. Per search at 10 ms: 121.8
    evaluations / 193.7 simulations before, 124 / 145.5 now; at 100 ms ~1,400 evaluations per move.
  - Batch headroom (`--headroom N`, default 8 = `BATCH_HEADROOM`): the net is loaded for batch + 8 positions, so
    capture leaves that overflow a batch of 16 go in the same GPU call instead of a second one (a batch of 1
    costs 0.48 ms). The positions evaluated per round are the same; at 100 ms 1,397 vs 1,355 evaluations per move
    (+3.1 %; 88.1 vs 92.6 GPU calls). SPRT 8 vs 0 (10 ms, [0, 2], net step 410,400, mixed_40_100, TB search + adjudication): **H1 +9.2 +- 4.6** (3,216 games, W-D-L 622-2,057-537, penta [0 195 1133 280 0]); default 8.
  - New: `--max_nodes N` (the search stops when the graph has N nodes; a kept graph above half of it is dropped
    at the start of a search), `MctsParams::stop` (CheckerBoard's play now, read once per batch).
  - Checks: `--verify 1` on 100 positions at 100 ms (graph + solver + tablebase; tree without solver): all ok;
    `--cache_check 1`: largest prior difference 0.
  - Matches against the build before (NNUE values for capture positions and the root, `Engines/mcts_nnue
    backend=own net_value=1`; 10 ms each, mixed_40_100, TB search + adjudication, 601 games each, W-D-L): net step
    102,000 (a fifth of the run) 105-367-129, **-13.3 +- 11.3**; net step 410,400 117-380-104, **+8.1 +- 10.5**.
    The value head on capture lines is as good as the net: versions are compared with the latest net (owner).
- **CheckerBoard DLL of the MCTS engine (2026-12-13; target `DarkMCTS`, Windows only, `CheckerBoardMcts.cpp`, file
  `DarkHorse-MCTS-0.1.dll`, version in CheckerEngineMCTS/CMakeLists.txt `DH_MCTS_VERSION`):**
  - Contents: the search, the own CUDA back end, the kernels' PTX and the weights (NAME.dht embedded with INCBIN:
    `-DDH_MCTS_NET=FILE`, default `Networks/mcts/default.dht`). No NNUE nets, no LibTorch / TensorRT, no CUDA
    toolkit: it imports KERNEL32, ADVAPI32, msvcrt and egdb64.dll (the database driver, next to the DLL as for the
    alpha-beta DLL); nvcuda.dll (part of the NVIDIA driver) is loaded at run time. 56.6 MB, of which 54.5 MB are
    the fp16 weights of the 8 x 512 net.
  - Size: lossless coding of the weights gives at most -15 % (entropy of the high byte 5.64 bits, of the low byte
    8.00: 46.4 MB; xz 48.7 MB), not built. int8 weights would halve the file (quantisation-aware export + kernels;
    not decided).
  - Build (Windows CMake + MSYS2 mingw64 GCC): `cmake -G "MinGW Makefiles" -DDH_MCTS=ON -DDH_PGO=OFF
    -DDH_MCTS_NET=C:/.../NAME.dht`, then `cmake --build . --target DarkMCTS`. The repository's tf_kernels.ptx is
    used as it is (no NVRTC on Windows). `-DDH_TEST_REGISTRY=ON` builds `DarkHorse-MCTS-0.1-test.dll` (settings in
    memory only, exports dh_test_registry; its own file name, because two build folders write to the same output
    folder and a test build once stayed in place of the real DLL). Pass the option in the build script itself: a
    quoted option handed through `cmd.exe /c` from WSL arrives broken and is ignored. Do not keep the build copy
    of the sources under Windows' %TEMP% with their old file dates: on 2026-12-13 the temp clean-up removed every
    copied file older than 7 days (25 of 52 files of CheckerEngineX) and CMake failed with "Cannot find source
    file"; copy without the dates (`rsync -rl --checksum`) or build outside %TEMP%.
    The DLL in the owner's folder (`C:\Users\leagu\DarkHorse`) embeds the FINAL net (`tf8x512_final`, step 487,535)
    since 2026-12-13 10:24 (before: step 410,400); harness game after the rebuild: 0 illegal moves, self-check
    0.0076, win claims at proven wins. Rebuilt 10:34 with capture_direct on (default): 2 harness games, 0 illegal moves.
  - Behaviour: the set-up (weights to the GPU, self-check against the CPU reference, database) runs on a
    background thread from the first enginecommand (~3.4 s; a getmove that has to wait takes the wait off its
    search time). Own registry key `HKCU\Software\DarkHorseMCTS` (hash_mb, db_path, enable_wld, max_db_pieces,
    db_mb); database settings not set there are read from the alpha-beta DLL's key (read only). `set hashsize N` =
    search memory in MB (default 512, 64 .. 2^20): an eighth for the policy cache, the rest for the graph at 400
    bytes per node; the search ends when the graph is full (64 MB: 147k nodes after 9.9 s). The opponent's move
    is found from the engine's last position and the graph is kept; anything else is a new game. Play now stops
    after the current batch. No driver / no usable GPU / failed self-check / GPU error during a search: "NO GPU
    SEARCH: reason" in the status line and in "about", the first legal move is played (no CPU search). Missing
    database: "NO DATABASE at PATH |" before every status line. Claims: a loss only if the position after the move
    is a database win for the opponent; a win if it is a database loss or the solver has proven the root; never a
    draw. A forced move is marked in the status line. No book ("get book" = 0), no searchthreads. The engine
    object is never destroyed (no driver calls while the DLL is unloaded).
  - Tests (harness.exe, Windows, 3060 Ti, net step 410,400; scripts were in the session scratchpad): TfTest gpu
    natively on Windows (94 tensors, logits max 0.0202, top move differs in 0 of 256, a batch of 16 in 1.03 ms),
    stress 14,500 evaluations bit-identical; 2 games against a random mover and 3 games DLL against DLL at 0.1 s:
    every move legal by an independent move generator (its perft: 7 / 49 / 302 / 1,469 / 7,361 / 36,768), 95-98 ms
    used of 100, 13-14.6k evaluations/s; settings with the test build (clamps, missing database folder and back,
    node limit); play now 1.6 ms; maxtime 1 ms .. 1 s on time; no legal move -> CB_LOSS with the board unchanged;
    commands during a search answer at once; unloading leaves the process alive; without a driver
    (`DH_TF_NO_DRIVER=1`, a test switch) the first legal move + the message; claims on 400 random positions with
    2-7 pieces against the Linux engine with the same database: 0 wrong (loss claimed in all 76 lost database
    positions, 165 win claims; 6-against-1 positions are not in the database: no claim).

  - **Analysis mode fixed (2026-12-14, owner's report: status line frozen, no sign of a search):** CheckerBoard's
    infinite level passes maxtime 8,600,000 s (its time_table, LEVELINFINITE; analysis = state OBSERVEGAME, one
    getmove per position, stopped with *playnow, the status bar shows the str buffer on a 10 Hz timer). 8.5e9 ms
    overflowed the int search time to a negative value: the search ended after one GPU call (8 evaluations) and
    nothing called again. Now capped at INT_MAX ms (24.8 days). Also new: while the first getmove waits for the
    set-up the status line says "setting up (GPU, net check, database) ..."; a search that ends because the search
    memory is full says "search memory full (raise the hash size)" (512 MB default = ~1.2M nodes, ~2 min of
    analysis at ~11k evaluations/s). Tested with a harness that runs getmove on a thread like CheckerBoard and
    samples the buffer every 500 ms: infinite level searched until play now (stopped 30 ms after it, 20 status
    changes in 15 s); 1 s and 5 s searches on time; two games against a random mover, 0 illegal moves.
    The alpha-beta DLL has the same overflow (`uint32_t time_to_use = static_cast<int>(...)`) but works by
    accident there (the wrapped value becomes 2^31 ms in the unsigned variable).

  - **int8 in the DLL (2026-12-14, owner):** NAME.q8 next to DH_MCTS_NET is embedded (CMake option DH_MCTS_INT8,
    default ON; OFF = fp16 only) and used for the big products (`TfWeights::load_q8` from memory). DLL 57 -> 83 MB.
    About text: "int8 products", self-check 0.1173 / 0.01026 as on Linux. Windows, 10 s analyses with the
    relabelling on all cores: 10.9k -> 11.3k evaluations/s (start position), 11.8k -> 12.5k (middlegame), i.e.
    +4..6 % (kernel alone +19 % at batch 16; on an idle machine not measured). 2 games vs a random mover, 0
    illegal moves. Installed in the owner's folder (fp16 DLL kept as DarkHorse-MCTS-0.1.dll.bak_fp16).
    Batch 32 test (owner: later): equal-time proxy = agreement with a long search's move for batch 16 at E, 16 at
    1.19 E and 32 at 1.19 E evaluations, plus the evaluations/s of both sizes in the real search.

  - **Desktop freeze with the fp16 path (2026-12-14):** CheckerBoard analysis (and the harness, without CheckerBoard)
    froze the whole Windows desktop incl. the mouse for 35-75 s after a few seconds of continuous fp16 search (GPU at
    198 W of 200, 91-95 % load); once the driver logged "nvlddmkm 13: Graphics FECS Exception". Not memory (6-7 GB
    free), not CheckerBoard. NOTE: CheckerBoard loads engines from `C:\Program Files (x86)\CheckerBoard\engines`,
    not from the owner's DarkHorse folder; all freezes were with fp16 DLLs. Tests (30 s fp16 analyses, harness, a
    GPU logger whose stalls matched the owner's screen exactly): cooperative launch (cuLaunchCooperativeKernel)
    froze; host breaks before launches: 0.3 ms before every 4th froze, 1 ms before every 8th / 0.1 ms / 0.2 ms
    before every launch stuttered (stalls 2-18 s), 0.3 ms before every launch smooth (-22 % evaluations). The
    int8 DLL without breaks: smooth in 30 s and 60 s runs, 150-170 W, 10.1k evaluations/s (fp16 9.8k). Decision
    (owner): int8 is the default (DLL: DH_MCTS_INT8 ON; Linux engine: --q8 defaults to 1 when NAME.q8 is next to
    the net, --q8 0 = fp16; 2 s search 12.9k vs 11.3k evaluations/s). The test switches were removed again.
    Matches at 100 ms never froze (the GPU idles between moves).

## Label depth, value labels, second pass (2026-12-13)

Files: `Training/experiments/2026-12-13/` (label_depth_probe.py, best_child_check.py + .log, run_*.sh, oracle/),
data `TrainingData/relabel_pilot/` (20M random 4B positions, value only, 9-piece TB, label-check engine bench
3400119: `x4.cNN.val` = 10k nodes, `x1.cNN.val` = 2.5k, the 1M label-check positions removed), `TrainingData/
bestchild_check/`. All losses: squared error of sigmoid(v / 127), values clamped to +-500, 10+ pieces.

- **Do nets take up deeper value labels?** Possible gain between 2.5k and 10k labels against the 50k labels:
  0.003547 -> 0.001466 (0.00208). Trained from scratch on the 20M positions (value only, 3 epochs), once with the
  2.5k and once with the 10k labels, judged on the 1M label-check positions against the 50k labels:
  4 x 128 seed 1 0.017736 / 0.017571 (-0.93 %), seed 2 0.017697 / 0.017581 (-0.66 %; seed noise <= 0.00004) =
  ~7-8 % of the possible gain; **8 x 256 0.016818 / 0.016207 (-3.63 % +- 0.2) = ~29 %** (by epoch -1.1 / -3.3 /
  -3.6 %; the 10k net is also closer to the 2.5k labels, 0.012500 vs 0.012851); 8 x 512: running on the 5090
  (`scratch_8x512_seed1.log`). Continuing the final 8 x 512 on the 20M positions (whole net, value loss only, 1
  epoch, AdamW 5e-5): 2.5k 0.008260, 10k 0.008021 = **-2.9 %, ~11 %** (head only: -1.8 % = recalibration).
  Reading: the share taken up grows with the net; a short continuation shows little.
- **Best move's score as a value label** (owner's question; `best_child_check.py`): a policy record = one search
  of the position (value label, no MLH) + one search per legal move (policy labels, MLH), each with the full node
  budget, hash kept between them: ~9 searches, ~20k nodes per position. 115k label-check positions rescored with
  children at 2.5k, loss vs the 50k labels: root value 0.003985, **best move's score 0.003207 (-19.5 %)**, mean of
  both 0.003251, 5k label 0.002693 (-32 %), 10k 0.001627 (-59 %), 20k 0.000801 (-80 %): the best child is worth a
  ~3.8k-node search, not a 20k one (eight shallow searches side by side add no depth). On the 1B set's own
  records (122k of new.val, 50k values made now): stored root 0.005941, stored best move's score 0.004976
  (-16 %), mean 0.004901.
- **The 1B set's value labels are weak** (same 122k positions vs the 50k values): stored root (November engine,
  no database) 0.005941; fresh 2.5k value, label-check engine + 9-piece database **0.003912 (-34 %)**; the same
  engine without a database 0.007444 (its minp9 net misjudges endgames without one, so this does not separate
  engine and database). By pieces (stored / no DB / DB): 10-12 0.004943 / 0.007940 / 0.002919 (-41 %), 13-16
  0.006640 / 0.006639 / 0.004757 (-28 %), 17+ 0.009214 / 0.007278 / 0.006693 (-27 %). The reference shares the
  engine with the fresh labels (flattery; the 4B set's own labels, other engine version + database, are 14 %
  farther from the 10k labels than same-engine 2.5k ones). So the transformer's value teacher has an error of
  ~0.0059, not the 0.0035 of the yardstick (that is for current-engine labels with the database). Relabelling
  the 1B set's root values: ~14 h locally at 2.5k (51 s per 1M), ~47 h at 10k; the policy labels stay.
- **Label costs** (measured, value only, 14 local workers, per 1M 4B positions incl. the 36 % with <= 9 pieces
  answered from the database): 2.5k 51 s, 5k 87 s, 10k 168 s, 20k 329 s, 50k 793 s. 4B: 10k ~8 days locally /
  ~2 days on the 224-core cloud machine (5.5x), 20k ~15 / ~3.7 days. Policy labels ~8x (estimate).
- **Owner's decisions (2026-12-13):** the next "final" net is ~16 x 1024 (24 x 1536 = 27x the cost of 8 x 512
  was dropped; cost ~ layers x width^2: 16 x 512 2x, 16 x 768 4.5x, 16 x 1024 8x, ~5 days per 1B pass on a
  5090); "maybe 10k labels is enough" (two months for policy labels at 20k is out); first more passes.
- **Second pass of the 8 x 512** (owner: "Yes do that"; run `tf8x512_vs_1b_p2`, launcher `/workspace/dh/
  run_8x512_p2.sh`, log `run_8x512_p2.log`, started 2026-12-13 12:45 CET on the rented 5090): weights from the
  final net, fresh optimizer, warm-up 0.4 % (1,950 steps), **peak 5e-4**, cosine to 1 % over the 487,535 steps,
  validation every 5,000 steps. Why 5e-4: learning-rate test (`train_transformer.py --stop-after 3000` = the
  first steps of the full schedule; value loss / regret on new.val after 3,000 steps; final net 0.003224 /
  7.32): 1e-4 0.003327 / 7.53, 2e-4 0.003440 / 7.79, 5e-4 0.003878 / 8.58, against the first pass at the same
  rate 0.003421 / 7.68 (1e-4, step 392,400), 0.003635 / 8.01 (2.2e-4, step 342,000), 0.003912 / 8.64 (step
  292,800) .. 0.004115 / 9.04 (step 243,600; 5e-4 lies between). Nothing is ruined at any rate, the restarted
  net is ahead of the first pass at equal rate, and the lead grows with the rate; the set-back is the noise of
  the rate and comes back as it falls. Judge the pass against the first pass at the same rate, not against the
  final net (it will look worse than the final net until late).
- **Ceiling matches (owner: "how much would we gain from a better value head, keeping the policy head fixed",
  then "10k labels for both value and policy"; 2026-12-13):** test switch `DarkHorse-MCTS --oracle CMD
  [--oracle_workers N]` (ValueOracle.h; Linux engines only, not in the DLL): the value of every evaluated
  position comes from an alpha-beta helper process speaking the rescoring protocol (`MainEngine --eval-loop
  --no_mlh --fresh_tt --nodes_phase ... --hash_size 1`, 9-piece database; `--fresh_tt` = new eval-loop option,
  hash cleared per position so related positions get label-like values); if the helper also prints the moves
  (`--children --children_ft`), the priors are softmax(score / 20) = the training target. Scripts and the frozen
  helper engine: `experiments/2026-12-13/oracle/`. All matches: final net, own back end, 400 evaluations per move
  for both sides (time-independent), mixed_40_100, TB search + adjudication, stopped by the owner:
  2.5k-search values vs the value head **+54.2 +- 18.1** (228 games, W-D-L 66-133-29, penta [0 5 68 40 0]);
  10k-search values vs 2.5k-search values **+11.1 +- 14.3** (188 games, 37-120-31, [0 5 78 11 0]); 5k-search
  value + policy vs the net **+70.4 +- 39.8** (62 games, 21-32-9, [0 2 14 14 0]). Reading: the gap is in how well
  the value head imitates a search, not in the search's depth; perfect policy adds little on top. Upper bounds
  (no net imitates perfectly), at 400 evaluations only. Owner: "our teacher is still good enough": **the
  relabelling stays at 2.5k** (5k / 10k dropped). An orphaned engine of a stopped match kept spinning once
  (stop Train, then check for left-over mcts_oracle processes).
- **Relabelling of the 4B set = a managed data run, set up, NOT started (owner, 2026-12-13: full 4B, start only
  on the owner's go):** run folder `TrainingData/relabel4b/` (`.kind` = relabel, `.args` = "4000000000 16",
  `relabel.env` = the settings, `bin/` = today's engine bench 1842465 as AVX-512 and AVX2 build + movegen; `dry/` =
  the measurements and the old bare script). Root + every child move at 2500,2500,1500,750 nodes, 9-piece database.
  Input: the 4B run's 400 rescored chunks (3,997,500,797 positions, each chunk a random sample) + its validation
  set (2,499,203) = exactly 4,000,000,000.
  **How it runs:** `Training/scripts/local_run.sh` (the launcher of the old generation run) now knows run kinds: a
  folder with `.kind` = relabel runs `Training/scripts/relabel_chunks.sh` instead of generation + rescoring; start
  (lock), lowest priority, `adaptive_throttle.py` (auto / fixed count from the page / gaming / frozen while Train
  runs / pause), status writer, daemon and autostart are the same code. `Training/data_run_dir` (one line, not in
  git) names the run the control page shows; control.sh, local_run.sh and dh_status.py default to it.
  relabel_chunks.sh: validation set first, then chunks 1..N (N from the target in `.args`; `local_run.sh extend
  ADD` raises it, nothing is redone); each 10M chunk in 4 parts of 2.5M (a stop or reboot loses at most the part in
  progress, ~17 min), parts joined, the chunk packed (`movegen pack`, verified; `out/data.cN.dhz`, ~41-44 % of the
  raw ~49 bytes per position: 4B ~80-87 GB instead of ~197 GB; 217 GB were free), one line per finished file in
  `chunks.tsv`; label settings are checked against `settings.used` at every start; stops when < 20 GB are free;
  `relabel.ready` at the end (no merge + shuffle: built where the training runs).
  Page: the Data run tab has a relabel view (progress, chunk and part, settings, finished chunks, engines / mode,
  Pause / Resume, and **Start** for a run that is off: Start = `local_run.sh start` + `autostart-install`, i.e.
  the owner's go; from then on crontab @reboot + the Windows Startup script bring it back after a reboot).
  New in the tools: (1) movegen `DH_RESCORE_THRESHOLD=15000` (ALL_MOVES=1, owner: on): positions with a
  proven stored result (32 % of the 4B set: 62 % of <= 8 pieces, 88 % of 9, 16 % of 10-12) were passed through
  without child moves; now they get child moves and keep their proven value (a 5k search failed to re-prove 136
  of 22,243; 500k-node searches confirmed 133 and contradicted none). (2) Engine eval-loop with --children: a
  database position's root value and its database children come from the database (owner's idea; the searches
  do not probe their root and burned the whole budget: 5-8 ms per database position): child score = the search's
  score of a database node, 0 or result + (300 - moves-left estimate), so the order among equally won / lost
  moves stays (correlation with the searched scores 0.86; 0.34 % of the child results change, nearly all from
  "not proven" to the exact result). Speed (14 local workers): **399 s per 1M positions = 18.5 days for 4B, 4.6
  days for 1B** (350 s without the proven positions; 459 s without the lookups); 5k: 889 s per 1M; cloud machine
  ~5.5x.
  Tests (tiny runs in a scratch folder, second server with `control_server.py --no-jobs` on another port):
  run to the end = every position once, all with moves, 99.6-99.8 % of records identical to a direct rescoring
  (the rest = the known run-to-run differences, no root result differs); killed three times and restarted =
  nothing missing, double or redone; fixed count 2, auto, pause / resume and Start through the server;
  simulated 75 % other load -> 3 of 8 engines; a real match -> all frozen, resumed 5 min after it; cron line
  (minimal environment) + logon line at once -> one run; pack -> unpack byte-identical; the old run's status
  unchanged; target raised on a finished run (`extend`) -> only the new chunk is done; less free disk than
  asked -> stops, the page and STATUS.txt name the reason ("stopped by: ..."); Start through the server with
  stand-ins for crontab and the Startup folder -> both entries written for the new folder, the page's entry
  without a run folder (pointer), the real entries untouched. Found and fixed on the way: the launcher's start lock was inherited by the detached run, so a
  second start (cron + logon fire together after a reboot) stayed blocked for the whole run and would have
  started it again right after a manual stop.
  Not prepared: the capture set (labelled without a database on 2026-12-12) needs a database option in
  capture_data.py. Rescoring is not exactly reproducible (the workers keep their hash between positions: ~1 % of
  records differ between two runs).
- **Own kernels on a rented RTX 5090 (2026-12-13, owner; raw numbers `experiments/2026-12-13/bench5090.txt`):**
  correct there (TfTest gpu: top move identical in 256 of 256, engine self-check passes; 170 SMs, compute 12.0).
  Whole evaluation of the 8 x 512 net: batch 16 0.48 ms (33.2k evaluations/s; 3060 Ti 1.04 ms, 15.4k), batch 32
  0.68 ms (47.3k), batch 64 1.01 ms (63.2k), 128 67.7k, 256 70.1k, 384 72.9k; batch 512 has no plan ("no way to cut
  the matrix product of phase L0.qkv"; on the 3060 Ti already 256). PyTorch 2.14 on the same GPU (fp16,
  torch.compile): 9.4k at batch 16, 36k at 64, 64k at 256, 72-73k from 1,024 = the same ceiling; our kernels are
  3.5x faster at 16, 1.75x at 64. The 3060 Ti is saturated at batch 16 (15-16k), the 5090 needs ~64.
  In the search (60 openings, headroom = batch / 2), evaluations per move at 20 ms / 100 ms / 1 s: batch 16 601 /
  2,992 / 26,590; 32 814 / 4,028 / 33,959; 64 1,019 / 5,072 / 41,504; 128 1,038 / 5,205 / 43,628 (256 at 100 ms:
  5,283). Batch 64 gives +70 % over 16, more gives ~nothing (batches no longer fill). 3060 Ti at 100 ms: ~1,300.
  The search's CPU part (time - net time) per evaluation on the rented EPYC 8224P: 2.8-3.5 us at 3-5k evaluations
  per move, 6.7-7.9 us at 26-44k (33 % of the time at batch 64, 1 s). **Locally (9800X3D, idle GPU, batch 16):**
  100 ms / 1 s / 3 s / 6 s / 10 s per move = 1.4k / 13.7k / 40k / 66k / 99k evaluations: 1.7 / 3.2 / 4.8 / 11.6 /
  15.0 us per evaluation, i.e. one core carries 597k / 310k / 208k / 86k / 67k evaluations/s (2.4 % -> 15 % of the
  time). The cost per simulation is flat (0.42 us up to 6 s); what grows is simulations per evaluation (2.1 at
  100 ms, 4.1 at 3 s, 9.2 at 6 s, 13.4 at 10 s: transpositions, cache hits, collisions) and from ~40k evaluations
  the GPU calls are no longer full (15.4 -> 11.6 -> 10.0 positions per call; GPU rate 13.4k -> 9.9k/s). A 5090
  reaches that tree size after 1-2 s: for long searches on a fast card the batch gathering, not the core, is the
  first thing to improve (three opening positions only at 6 s and 10 s). Open: the best batch size in play (larger
  batches = less selective search); can be measured locally with the 5090's evaluation counts as budgets
  (--evals 2,990 / 4,030 / 5,070 for batch 16 / 32 / 64). New: `TfTest sweep NET.dht POSITIONS.ref [reps] [batch ...]`.
- **Next goal (owner, 2026-12-13): a 16 x 1024 on the relabelled 4B data. Postponed the same day: no money for a
  5090 instance right now, and training locally is not worth it.** Numbers for when it comes up again (estimates
  scaled from the measured 5090 runs, 16 x 512 10,310 and 8 x 512 21,000 positions/s; not measured at this size):
  16 x 1024 (16 heads) = 207.6M weights (fp16 file 415 MB), 8x the arithmetic of the 8 x 512; ~2,300-2,800
  positions/s on a 5090, one pass over 4B in ~16-20 days = ~$230-290; 16 x 768 118M weights, ~10-11 days; 12 x 768
  89M, ~8 days; 8 x 512 2.5 days. In the search 8x fewer evaluations (100 ms: ~160 on the 3060 Ti, ~630 on a 5090).
  One 5090 consumes about what the relabelling produces (216M positions a day), so the run could follow it chunk
  by chunk. The training reads the packed chunks since 2026-12-13 (next point; rented disk ~150 GB instead of
  300). Still missing: batch 2,048 may not fit into 32 GB at this size (`--accum` splits a step);
  no multi-GPU training in train_transformer.py (general expectation 1.7-1.85x for two cards, same total cost;
  near-linear only with a per-card batch of 2,048 = a larger combined batch, untested, learning rate to be found
  again); the own kernels have never run at width 1,024. Proposed before any big run: a size pilot (8 x 512,
  16 x 768, 16 x 1024 on the same 200M relabelled positions, ~38 h of a 5090, ~$23) with a batch test (8 x 512 at
  2,048 vs 4,096 with the rate x1.4 and x2).
  **Capture set for that run (my recommendation, owner has not decided):** keep the 59M positions and the 5.9 %
  share, no relabelling, no new generation. Measured: 24,000 capture positions labelled with and without the
  9-piece database (today's engine): root moves by > 100 in 1.4 %, the old best capture is worse by > 100 in
  0.09 % (mean 0.35; the net's capture regret is 3.15); 18.6 % of capture positions have <= 9 pieces, in 32.5 %
  a capture leads to <= 9. The set took 4 h 43 min to generate and 3 h 08 min to label (14 workers), so 3x more
  is ~1 day if the capture validation numbers ever stall.
  **Vast offer scan** (public search, 2026-12-13 15:25; `experiments/2026-12-13/vast_scan/`: scan.py, rank.py,
  scan.json; verified hosts, reliability >= 98 %, 300 GB disk, >= 20 days): cheapest fitting single 5090 $0.67/h
  incl. disk (card $0.53), interruptible floors $0.35-0.52; 4090 $0.48, 5080 $0.30, 5070 Ti $0.24, 3090 $0.25,
  3080 Ti $0.17, A100 $0.68, H100 $2.47; two 5090 $1.04, eight 5080 $1.68. Vast's own DLPerf score (5090 199.5)
  rates older cards far lower than my estimates (4090 97, 5080 84, A100 88, 3090 41, 3080 Ti 30): by either
  yardstick nothing is more than ~20 % cheaper per unit of work than the 5090, and only at 2-6x the duration.
- **Chunk reader (2026-12-13, owner: "we will need that anyways"):** `train_transformer.py --train-chunks DIR`
  reads `DIR/data.cN.dhz` (packed) or `data.cN.children.samples` (raw) in order, N from `--chunk-first` (1),
  instead of the one file of `--train` (`Experimental.ChunkedPolicyDataSet`, the same interface as
  PolicyBatchDataSet, so ThreadedBatchLoader and the CPU path use it unchanged; `fill_value_into` / `fill_into`
  exist for the NNUE loops, not wired in). Each chunk once per pass: its whole batches from a loader of its own
  (shuffle buffers that tile the chunk; the < 1 batch left over is dropped, 0.02 % at batch 2,048), then the
  next chunk, after the last the first again. Chunks are not mixed with each other: right for the relabelling
  run's chunks, which are random samples of the 4B set. A packed chunk is unpacked with `movegen unpack` (4
  threads, `--movegen PATH` or `$DH_MOVEGEN`, default `Rust/target/release/movegen`; the binary needs glibc 2.39)
  while the chunk before it is read, into `--chunk-scratch` (default `DIR/.unpacked/<run>`), and deleted after
  use: at most two unpacked chunks on disk (~1 GB); copies of a killed run are removed at the next start.
  A pass = all chunks present at the start (`--chunk-count N` for fewer) or `--positions`. `--chunk-wait` (with
  `--chunk-count`): a chunk that is not there yet is waited for (30 s polls, "chunks: waiting for data.cN" in the
  log) = training next to the running relabelling, on the run's own `out/` folder or a copy filled by rsync
  (files must appear under their final name complete; relabel_chunks.sh and rsync both rename); the pass length
  is then estimated from the chunks present unless `--positions` is given (give it: the learning-rate schedule
  depends on it). `--resume` continues in the chunk the run had reached, after as many batches as it had taken
  from it (the chunk is shuffled anew). Example for the full run on a rented machine:
  `train_transformer.py --run NAME --layers 16 --dim 1024 --heads 16 ... --train-chunks /data/relabel4b/out
  --chunk-count 400 --chunk-wait --positions 3997500000 --val /data/relabel4b/out/val.children.samples`.
  Checks (scratch copies, nothing in the real run folder): two test chunks of 30,000 positions, packed and raw:
  every batch from the right chunk with the stored value and child scores, no position twice in a pass, wrap to
  chunk 1, waiting and continuing when the chunk appears, resume at seven places, a raw chunk replaced by its
  packed form while it is read, missing chunk / missing movegen = clear error (36 of 36); tiny net end to end on
  the GPU (3 passes, stop at step 70 + resume in chunk 2 after 12 batches, wait mode) and on the CPU. Real size
  (two chunks of 10M positions cut from the 1B file, 199.6 MB packed each = 40.8 %): pack 32 s (14 threads),
  unpack 17 s (4 threads); at 80 batches of 2,048 per second a chunk switch costs 20 ms (longest batch fill of
  the run), peak memory 2.4 GB; ceiling reading packed chunks 0.62M positions/s (the unpacking), raw chunks
  22.6M/s = the single file (22.4M/s); 4 x 128 trained 5,600 steps across the switch at 39-44k positions/s (GPU
  99 %). The 8 x 512 needs ~21k positions/s on a 5090, the 16 x 1024 ~2.5k.
- **Later the same evening (owner): "Right now I am leaning towards a 16x768"** for the relabelled 4B data, with a
  training budget of 10 days of a 5090; the size experiment "later on". A leaning, not yet a decision; it would
  replace the 8 x 512 decision below. What led to it: my estimate that the 8 x 512 will not reach regret 2 on
  new.val (finished run: 20.6 at 12M positions, 14.0 at 49M, 10.6 at 209M, 9.4 at 410M, 7.3 at the end = about
  -15 % per doubling of data, no flattening; extrapolated 4B one pass ~5.3, five epochs 4-5, regret 2 only at
  ~250x the 1B set; blunder = regret > 50: 3.6 % of positions). What fits into 10 days (240 h; scaled by
  layers x width^2 from the measured 8 x 512 and 16 x 512 rates, nothing larger timed), in passes over 4B:
  8 x 512 4, 16 x 512 2, 8 x 768 1.8, 12 x 768 1.2 (89M weights, ~8 days a pass), 16 x 768 0.9-1 (118M, 10-11
  days a pass), 16 x 1024 0.5-0.6. For a 16 x 768: ~$160-180 a pass, so several epochs are out; 4.5x fewer
  evaluations in the search (100 ms on the 3060 Ti ~290 instead of 1,300); fp16 weight file ~236 MB (the DLL
  embeds 54.5 MB today); it consumes ~400M positions a day, the relabelling produces 216M, so it can start ~8
  days into the relabelling and end with it; head count open (16 heads = 48 per head, 12 = 64, 24 = 32; the
  local head test informs it). Still unchecked at that size: batch 2,048 in 32 GB, the own kernels (only
  width 512 has run).
- **Decision (owner, 2026-12-13, evening): the next net on the relabelled 4B data stays 8 x 512.** Why (owner):
  the training cost of a larger net; "no sign that the network was clearly limited by its size", it kept improving
  with more data; 4x the data of the last run; slightly stronger labels (latest engine). Supporting fact: the
  second pass over the 1B set was still ahead of the first at the same point of the schedule (step 15,000: value
  loss 0.004001 vs 0.004115, regret 8.92 vs 9.04). Not known: there is no size comparison on equal data. One
  pass over 4B: ~60 h of a 5090 (the 1B pass took ~15 h), ~$40; `--train-chunks` reads the relabelled chunks.
  **Epochs (owner, same evening): "a lot more to gain by using more epochs. Up to 5 on the 4B data is my
  guess."** Known: nothing direct for the transformer (the second pass over the 1B set was stopped at step
  ~26,000 of 487,535, before its rate came down); the NNUE nets gained little from more epochs, but they are
  small against their data, a 27M-weight net on 4B positions is not. Cost: ~$40 per pass, five passes ~$200
  (12.5 days of a 5090), about one pass of a 16 x 1024. My proposal: decide pass by pass (each pass its own
  cosine, a later pass restarts from the weights at a lower peak rate, as tf8x512_vs_1b_p2 did at 5e-4), and a
  cheap local test in the experiment queue: 8 x 256 on a fixed 12.3M positions for 5 epochs against 61.4M
  positions once (same 30,000 steps): how close repeated data comes to fresh data.
- **Architecture experiments (owner, 2026-12-13: "while we are relabeling the data, I would like some
  architecture experiments as well, like using swiglu").** Switch `train_transformer.py --ffn gelu|swiglu|glu
  [--ff-hidden N]` (default gelu, the same net as before for the same seed): gated feed-forward layer, the first
  layer gives two halves [a | b], swiglu = silu(a) * b (Shazeer 2020; LLaMA), glu = a * sigmoid(b) (what Lc0's
  BT6 format calls its sigmoid-gated FFN: (x W1 + b1) * sigmoid(x Wg)); hidden width 2/3 of 4 x dim rounded
  down to a multiple of 32 (672 at dim 256, 1,344 at 512), so the weights are 0.8-0.9 % FEWER than the GELU net
  (8.202M vs 8.265M at 8 x 256, 26.99M vs 27.25M at 8 x 512). Module names unchanged (ff.0 / ff.2), so export,
  reference and the int8 study script load such nets; the own back end's .dht is not written for them (its
  kernels have the GELU layer only). In the engine a gated layer costs the same products (dim -> 2 hidden,
  hidden -> dim; the same multiply-adds). For int8 its middle activation is a product of two terms (signed,
  heavier-tailed than GELU's output, which is already the hardest input): to be checked with tf_int8_study.py
  on the trained test nets. Protocol = the local smolgen / value-head tests (8 x 256, Muon, init scaled, lr 1e-3
  cosine, 6,000 steps of 2,048 + 121 capture rows, flat value head CE x 1, smolgen, new.val 100 batches; ~25 min
  per run on the 3060 Ti; reference of that protocol: value loss 0.00752, 9+ 0.00948, regret 16.2, captures
  regret 8.6); the data order is not seeded, so the baseline is repeated to get the run-to-run noise.
  **What Lc0's BT nets offer (owner's question, 2026-12-13).** Sources: Lc0's blog post "Transformer Progress"
  (2024-02-28, lczero.org; its own banner says it is superseded by the ICLR 2026 paper "Chessformer") and the
  proposed BT6 weight format (PR #2513; no numbers). Their statements: smolgen "plays as if 50 % larger" for 10 %
  throughput (we have it); a board-wide input embedding (the flattened board projected to C channels per square,
  then an FFN, before the first block) "as if 15 % larger with a 5 % latency increase"; the FFN expansion
  from 1x to 4x gave "very little performance gain" (BT2 / BT3: width 768, FFN 1,024, 15 layers; BT4: 1,024 /
  1,536, 15 layers, 32 heads, 191M weights); with smolgen, smaller heads help down to a head depth of 8 (they
  use 32 because many heads slow the training); GLU FFN variants and mixtures of experts "did not noticeably
  help" ("chess transformers do not rely much on the FFN sublayer"), although BT6 now has a sigmoid-gated FFN;
  Mish in the FFN, post-norm with DeepNet init up to BT4; planned then: no q/k/v biases and no centring / bias
  in the norms (training +10 %, inference +5 %, no loss), int8 ("50 % faster without quality degradation").
  BT6 (format only): pre-norm; an input-dependent sigmoid gate on the attention output; attention biases from
  "attack-graph" channels (which square attacks which) and a relative-position table through a static pair
  stream that REPLACES smolgen; an evolving edge stream with triplet updates; value head with categorical
  atoms (HL-Gauss) and probes at several depths as training-only outputs; several policy / value heads
  (vanilla / optimistic / soft / opponent; winner / q / short-term) as before.
  For us, ranked by evidence and cost: (1) a smaller feed-forward layer with the saving spent on layers: in the
  own kernels f + h are 66 of ~131 us per layer, at 1.5x a layer costs ~90 us, so 12 layers x 1.5 = the time
  of 8 x 4 (`--layers 12 --ff-hidden N`; no new kernels); (2) more, smaller heads (`--heads 16`; smolgen's
  generator grows with the heads); (3) the board-wide input embedding (new switch, small kernel addition);
  (4) a move-graph attention bias (checkers analogue of the attack graph: steps, jumps, jumped-over squares
  as bias channels; most work, engine has to compute or receive the channels); (5) norms without centring,
  no q/k/v bias (small speed gain); (6) training-only outputs (game result and moves left are in the records;
  categorical value; depth probes); (7) SwiGLU: low expectation by their 2024 finding, cheap to test.
  **Owner's choice (2026-12-13): "from that list I only want to test board-wide input embedding and more
  smaller heads (we should try 16)."** So no SwiGLU test, no smaller feed-forward layer, no move-graph bias; the
  `--ffn` switch stays in the script untested (default unchanged).
  - `--heads 16`: nothing new in the script. Smolgen's generator grows with the heads (one 128-vector per head
    from the position summary): weights +13.0 % at 8 x 256 (9.34M), +3.9 % at 8 x 512 (28.32M). Head depth:
    256 / 16 = 16, 512 / 16 = 32; the 8 x 256 test net with 8 heads already has depth 32, so a run with 4 heads
    (depth 64 = the final net's) is added: 4 -> 8 at width 256 is the same step in head depth as 8 -> 16 at 512.
  - `--board-embed C [--board-embed-ff H]` (default 0 = token + square embedding, the same net bit for bit:
    checked against the script of the morning, same seed -> same weights and outputs). Lc0's "dense" embedding
    (BT3 / BT4; read from lc0's ONNX converter): one dense layer over the whole board (128 bits: 32 squares x 4
    piece kinds) gives every square C numbers; [square's own state (5) | C] -> dim, GELU, norm, a factor and an
    offset per square and channel (the offset is `sq`, the factor `be_mult`, no weight decay), then a
    feed-forward layer dim -> H -> dim added with alpha = (2 layers)^-0.25 and a second norm. Weights with
    C = 64: +5.1 % at 8 x 256 (8.69M), +3.1 % at 8 x 512 (28.09M). The embedding ends in a norm (unit scale),
    the plain embedding starts at ~0.03 under --init scaled; a start gain of 0.03 on that norm made no
    difference in a tiny test (8 x 64, 800 steps, CPU: value loss 0.02548 vs 0.02642 at gain 1 vs 0.02580
    plain, regret 60.7 / 60.2 / 60.0) and was removed again. Export: nets with it are refused for now
    (training-side experiment; in the engine it would be one 128 -> 32 C product and one small FFN per
    evaluation, a few per cent of a block).
  - Protocol: 8 x 256 with the FINAL 8 x 512 run's recipe (Muon, init scaled, lr 1e-3 cosine, warmup 0.02,
    flat value head CE x 1, smolgen 16/128/128, capture rows 0.059, values unclamped), 6,000 steps of 2,048,
    validation 100 batches; runs `arch8_base_s1`, `arch8_be64`, `arch8_h16`, `arch8_base_s2` (other init seed:
    the run-to-run noise), `arch8_h4`; logs `exp_logs/arch/`. A winner is confirmed at 8 x 512 before the 4B run.
  - **Move-score head (owner, 2026-12-13 evening: "Yes add it to the queue").** Background: my estimate that size
    and data alone end near regret 4 (16 x 768, one pass over 4B) and that trunk tweaks are worth a few percent
    each; the owner: "we would probably need some other architecture improvements to get to a regret of 2 to 3".
    Idea (DeepMind's searchless chess, arXiv 2402.04494: action-value target 63.0 % action accuracy vs 56.7 % for
    imitating the best move, 99M net; their imitation used only the best move, ours already trains on soft labels
    from all scores, so expect less): predict every move's score and pick the best.
    `train_transformer.py --move-value ce|score [--move-value-dim 64] [--move-value-weight 1] [--policy-weight W]`
    (default off, the default net and its training step bit-identical): a second from-to head NEXT TO the policy
    head, score(from, to) = base(mean token) + q(from) . k(to) / sqrt(width), read as the logit of the win
    probability after the move (= label score / 127); loss over every legal move of the rows with >= 2 moves:
    `ce` = cross-entropy of the win probabilities (the value loss per move), `score` = Huber loss on score / 127
    clamped to +-500 (linear in the score, like regret). Created last in the model, so the trunk and the other
    heads start exactly as without it (same seed). Validation gets two rows: "move scores" (moves ranked by the
    scores; its "policy CE" is that of the prior the scores imply, softmax(score / 20)) and "both heads" (policy
    logits + score / 20). The head does not replace the policy head in the test; `--policy-weight 0` trains
    without the policy target (the "replace" case). Not exported to the engine (the loader says so).
    Checks (CPU): same weights for the same seed, same loss and gradients on a batch and same validation
    numbers as the script before; tiny runs with ce, score and policy weight 0 through training and both
    validations; old checkpoints and the final 8 x 512 still load. (Two runs of the same script do not
    reproduce each other: the training data order is not fixed by the seed.) Queued after the other screens:
    `arch8_mv_ce`, `arch8_mv_score`, `arch8_mvonly_score` (8 x 256, same recipe).
    **Owner's idea for the search (same evening):** "If we had the actual child-scores from the network, we could
    expand the entire node in the mcts with each child getting the child-score from the net." Today a move never
    visited counts as the parent's value - fpu_reduction (0.3) x sqrt(visited policy mass) (Mcts.h), the same
    guess for every such move; the head would give each its own value from the parent's one evaluation. Second
    possible use: the best predicted child score as part of the leaf value (on the labels the best move's score
    is a 16-20 % better value label than the root value). Open: a predicted child score is less exact than
    evaluating the child itself, so it should start a child, not replace its evaluation. Not built. Proposed
    order: first the screens' "move scores" rows; then the head added to the final 8 x 512 with the trunk
    frozen (same policy and value outputs, so an exact A/B in the engine at equal evaluations); needs the head
    in the export and the back ends and a switch in the search (default off).
  - **The evening queue yields to games (2026-12-13):** at 18:49 the owner started a game, the card passed 7.4 GB
    and the watchdog stopped `arch8_h16`. The queue (`scratchpad arch/queue6.sh`) now starts a job only when no
    game runs (GPU 3D load of Windows programs other than the WSL VM and desktop programs < 10 %, the data-run
    throttle's test, and the card <= 1.9 GB, for 3 minutes), stops a running job when a game appears or the card
    passes the job's limit, and starts that job again afterwards. Finished before the stop: `arch8_base_s1`
    regret 16.22 (value loss 0.007542), `arch8_be64` 16.43 (0.007674): no gain from the board embedding so far.
  - **Local GPU jobs run with a memory limit since 2026-12-13** (`scripts/gpu_cap.py 0.6 SCRIPT ARGS` = at most
    4.9 GB of the 3060 Ti's 8 GB; PyTorch then fails with out-of-memory instead of spilling into system RAM).
    Why: the owner's PC froze at ~16:56-17:01 while the int8 / fp8 study (batch 2,048) held 6.1 GB next to
    1.2 GB of Windows programs at 100 % load; the fp8 recipes (408 s / 183 s against ~88 s for the others) took
    more, and the WSL kernel log shows 15-second stalls of the GPU bridge in exactly those minutes
    (`dxgvmb_send_sync_msg: wait_for_completion failed`); no driver reset or memory shortage in the Windows
    log, no memory pressure in Linux. The study at batch 512 needs 2.7 GB in total and gives the same numbers.
    **Second finding, same evening:** the stalls came back at 17:23-17:26 with only 5.0 GB on the card, exactly
    while CPU-side check scripts of mine ran next to a GPU training (two windows, each from the script's start to
    its end; a watchdog then stopped the training, and the answers came back 3 s after it died). Those "CPU"
    scripts open the GPU too: the loaders pin their buffers (Experimental.ThreadedBatchLoader), which creates a
    CUDA context in the process. The first freeze fits the same pattern (three CPU test runs next to the study).
    My interpretation, from the timing alone: a second PyTorch process next to a busy GPU job is what stalls
    the bridge, and a full card makes it worse. **Rule: one PyTorch process at a time while a local GPU job
    runs; no side tests through the loaders until it is done.** The queue script stops a job when nvidia-smi
    gets no answer twice in a row (8 s each) or the card passes 7.4 GB. Under the 4.9 GB limit the 8 x 256
    runs need `--accum 2` (batch 2,048 at once needs > 4.9 GB) and the 8 x 512 `--accum 8` (same update).
- **int8 step 1, measured (2026-12-13, owner: "Yes start"): post-training int8 on the final 8 x 512 costs about
  nothing in the offline metrics.** `scripts/tf_int8_study.py` (simulation in PyTorch, exact integer products
  for the four big products of every block = 92 % of the weights; smolgen, attention, norms, heads float);
  100k new.val, 51k capture and 100k label-check positions; tables in `experiments/2026-12-13/int8/`
  (round1_table.txt, round2_table.txt, round2.csv). Against the fp32 net (regret 7.292, value loss 0.003223):
  | recipe | same top move | regret | value loss | captures value loss |
  |---|---|---|---|---|
  | naive (per-tensor max range, signed) | 92.1 % | +0.32 +- 0.12 | +3.8 % +- 0.6 | +2.7 % |
  | int8 weights only, float activations | 99.2 % | -0.01 +- 0.04 | -0.0 % | +0.1 % |
  | int8 activations only | 92.2 % | +0.27 +- 0.12 | +4.1 % | +3.0 % |
  | range by output error (omse) | 95.4 % | +0.21 +- 0.08 | +0.3 % +- 0.2 | +5.7 % |
  | + unsigned codes after the GELU (u8, offset = minimum) | 96.4 % | +0.05 +- 0.06 | +0.2 % | +1.7 % |
  | + per-channel prescale alpha 0.65 (SmoothQuant) | 97.6 % | +0.03 +- 0.06 | +0.2 % +- 0.1 | +1.0 % |
  | + mean offsets on the other three inputs | 97.8 % | +0.07 +- 0.06 | +0.15 % | +1.2 % |
  | + bias correction, alpha 0.8 (`a0.8_mean_bc`) | 98.0 % | +0.05 +- 0.05 | +0.3 % +- 0.1 | +0.7 % +- 0.5 |
  | same, alpha 0.65 | 98.0 % | +0.07 +- 0.06 | +0.1 % +- 0.1 | +2.0 % +- 0.8 |
  | same, the product after the GELU kept float | 98.6 % | +0.05 +- 0.05 | +0.1 % | +0.1 % |
  | fp8 E4M3 both operands (range by output error) | 94.6 % | +0.08 +- 0.09 | +1.4 % +- 0.4 | +2.2 % |
  The weights are no problem; the loss is in the activations, most at the input after the GELU (largest value
  ~60x its rms, kurtosis ~89; alone: 98.3 % same top move), then the feed-forward input (98.6 %), the
  attention output (99.1 %) and the attention input (99.4 %; a few channels 140x the median, worst layer
  1,100x: handled by the prescale). Alpha 0.5-1.0, weight clipping and percentile ranges make no difference
  beyond the noise; fp8 is worse than tuned int8 and cannot run on the 3060 Ti. Lc0's int8 pull requests
  report 93-96 % same best move and KL 0.003-0.006 on chess; ours: 98 %, KL 0.00015. Not measured: Elo (the
  equal-evaluation match is the next step, not yet approved), real kernels. Two float runs of the "same" int8
  arithmetic do not agree bit for bit either: rounding amplifies last-bit differences of the float parts
  (the same net with and without gradients: fp32 outputs differ by 1e-5, the int8 simulation by 0.1 in single
  logits), so 98 % is close to what two int8 implementations would agree with each other.
- **Quantisation-aware fine-tune (owner, 2026-12-13: "Yes run the test. At most having qat should not hurt if we
  really stick to int8 inference").** Switch `train_transformer.py --int8-qat RECIPE` with `--init-from NET`
  (default off): the four products of every block become `QatLinear` layers: input codes
  round((x - m) * r) clamped to the code range, weight codes round(W * s / step) with one step per output row,
  gradients straight through the rounding (1 inside the code range, 0 where it clips). The recipe's scales
  and offsets are fitted ONCE to the starting net on the study's calibration positions (first 32,768 quiet +
  2,048 capture training positions, the study's own fitting code) and stay fixed; the weight step follows the
  weights. Parameter names unchanged (a QAT checkpoint loads as a plain net); the fixed numbers are stored in
  the checkpoint (`int8_q`), a resumed run reuses them. Study script: recipe key `frozen=1` = evaluate with
  exactly those numbers, `--ref-checkpoint CK` = another net's float outputs as the reference of all paired
  differences. Checks (final 8 x 512, CPU): each of the 32 layers against the study's integer simulation on the
  same input: largest difference 2e-5 of the mean output, 0 of 25.2M weight codes different; with vs without
  gradients bit-identical per layer; every parameter gets a finite non-zero gradient (cosine 0.997 with the
  float net's gradient for a feed-forward matrix); tiny net end to end incl. resume. Real size on the 3060 Ti:
  1.85 steps/s of 2,048 (--accum 8, 3.6 GB on the card, 6.2 GB during validation).
  **Test (running 2026-12-13 evening):** from the final 8 x 512, 4,000 steps of 2,048 at 5e-5 (cosine), Muon
  as the main run, once plain (`qat8x512_ctrl`: what more training alone does) and once with
  `--int8-qat rng=omse,ff2.a=u8,ff2.off=min,alpha=0.8,qkv.off=mean,ff1.off=mean,proj.off=mean`
  (`qat8x512_int8`). Compared on the study's positions: int8 of the QAT net (its own scales) against the
  control's fp32 net and against the control's best post-training int8.
- **int8 products in the engine's own kernels (2026-12-13, late evening; owner: "continue with the int 8
  implementation in the engine", then a fixed-node match against fp16, then a QAT run).** Engine option
  `--q8 1` (default 0 = fp16, bit-identical to before; forces the own back end): the four big products of every
  block (qkv, proj, ff1, ff2) run with int8 operands from `NAME.q8` next to `NAME.dht`; everything else
  (embeddings, norms, smolgen incl. its compress projection, attention, heads) is unchanged.
  - **Files:** `scripts/export_q8.py CKPT OUT.q8 [--recipe ...]` fits a recipe of tf_int8_study.py (default: the
    study's best, with bias correction; `--recipe frozen=1` = the fixed scales of a net trained with --int8-qat) on
    the fp16-rounded weights the engine uses and writes per product m[k], r[k] (code = clamp(round((x - m) r), lo,
    hi)), scale[n], bias[n], int8 W[n, k] (25.7 MB for the 8 x 512); `OUT.q8.check` = 256 positions with the
    script's own int8 results computed in fp64. `TfWeights::load_q8`, CPU reference `TfRef` (`qlinear`).
  - **int8 arithmetic is chaotic:** a code that rounds the other way is a whole step, and flips spread through
    the 32 products. The same PyTorch simulation in fp32 and in fp64 differs by 0.25 (largest) / 0.0094 (mean) in
    the policy logits; the difference to the float net is 0.031 (mean). So two correct implementations agree only
    to ~0.01, and checks need exact pieces: the C++ reference against PyTorch's fp64 values: 0.00000 on 64
    positions; the GPU product against integer sums on random data: 0 of 12.4M sums wrong over 15 shapes
    (`TfTest qgemm`); the first layer's input codes on the GPU: 0 of 262,144 differ from the reference; batches of
    1 / 5 / 16 / 37 / 64 bit-identical; whole net GPU against the exact reference 0.37 / 0.0115 (the chaos
    level). The engine's start-up check does the same (reference with wider limits + four exact products +
    batch sizes).
  - **Kernels** (tf_kernels.cu, OP_QGEMM): `mma.sync m16n8k32 .s32.u8.s8.s32`, 32 columns per tensor step, exact
    s32 sums, no fp16 partial sums. The registers of the int8 instruction hold the same bytes as those of the
    fp16 one, so staging, permutation and ldmatrix are shared with the fp16 product (an int8 product of K columns
    is staged as an fp16 product of K / 2). Codes are always stored unsigned (code - lo); the sums start at
    lo x (row sum of the weights), which undoes the shift exactly. Codes are written by the producers: layer norm
    (fp16 too where smolgen reads it), attention (codes instead of fp16), the GELU write-out of ff1.
  - **Speed (RTX 3060 Ti, whole evaluation, same hour):** batch 1 576 -> 563 us, 4 685 -> 646, 8 911 -> 813,
    16 1,223 -> 1,023 (1.20x), 32 2,215 -> 1,779 (1.24x), 64 4,383 -> 3,337 (1.31x); in the search at 800
    evaluations per move 14.4k against ~11.8k evaluations/s. Products alone with cold weights (fp16 -> int8,
    us at batch 16): qkv 32.1 -> 17.8, proj 12.4 -> 8.4, ff1 38.9 -> 24.4, ff2 32.9 -> 19.3 (1.5 - 1.8x). Inside
    the net less of it arrives: the q / k / v phase is as long as smolgen's side track beside it (36 -> 29.5 us
    with 10 - 14 blocks for the track instead of 4; rule in `smol_side`), the layer norm that writes fp16 and
    codes takes 10 us instead of 5.3. Not yet tuned: the cut model for int8, smolgen from the codes, the
    hand-over between ff1 and ff2.
  - 40 searches at 800 evaluations, int8 against fp16: same best move in 39 of 40 positions, mean |q
    difference| 0.0034.
  - **Two speed fixes (owner, 2026-12-13, 23:30).** (2) Smolgen's compress projection as a fifth int8 product
    on the q / k / v product's codes (`TfWeights::q8c`, built at load time from the float weights and that
    product's m, r: no re-export; the first layer norm then writes codes only; `DH_TF_Q8_FLOAT_SMOLGEN=1` =
    the old way, which is what PyTorch's simulation computes): batch 16 1,040 -> 1,020 us, layer norm 10 ->
    ~8.4 us; accuracy on 256 positions (CPU reference against PyTorch's float net) 0.0355 against 0.0350 mean
    logit error, top logit differs in 24 against 21 (below the chaos level). (1) The q / k / v phase stays at
    ~29.5 us for 6 - 14 track blocks: the track is a serial chain of five small latency-bound steps (as phases:
    hidden 2.9, norm 2.5, generate 4.4, norm 5.7 us + compress), not short of blocks. Tried and removed (no
    gain in the whole evaluation): the track's products fetching their first weights at the gates (1,022
    against 1,020 us), SiLU without the division (x rsqrt(1 + exp(-x))^2: the second norm 6.8 -> 5.7 us as a
    phase, the q / k / v phase unchanged), the norms' rows spread over the track's blocks instead of eight per
    block (1,023 us, phase 29.5 -> 29.7). Track cut short after k steps (timing switch, removed; 8 blocks): phase
    23.7 / 23.8 / 22.2 / 23.7 / 29.5 us for k = 1..5: the first four steps hide behind the product on the
    other 30 blocks, only the last norm (16 rows of 1,024 values, already one warp per row in registers:
    latency of loading what other blocks wrote, not arithmetic) adds ~6 us. Left as it is (owner asked to try
    the restructure, 2026-12-14): the per-position tail would save at most those ~6 us per layer (< 5 %) and
    every block would have to read all of the generate weights (262 KB per layer).
    **int4 (owner's question, dropped the same evening):** the m16n8k64 u4 / s4 instruction is accepted by the
    3060 Ti; no clean timing and no accuracy table were made.
    Final timings (fp16 -> int8, us): batch 1 577 -> 553, 8 906 -> 793, 16 1,219 -> 1,023 (1.19x), 32 2,222 ->
    1,722 (1.29x), 64 4,374 -> 3,257 (1.34x).
  - **QAT (2026-12-14):** 4,000 steps from the final 8 x 512 (lr 5e-5, batch 2,048 x 8), control (float) against
    `--int8-qat` with the default recipe. Validation: regret 7.38 / 7.44 (the QAT net validated with its
    rounding on), top-1 93.15 / 93.12 %, value loss 0.003229 / 0.003231, captures 3.16 / 3.16. Match at 800
    evaluations (mixed_40_100, TB search + adjudication): QAT net in int8 against the control in fp16
    **+1.7 +- 10.7** (403 games, W-D-L 73-258-72, penta [0 19 161 21 0]); against the control in post-training
    int8 **+5.2 +- 11.0** (403 games, 75-259-69, penta [0 18 159 24 0]). No measurable gain from QAT at this
    size of match; post-training int8 was already level with fp16 (+6.1 +- 12.0). Nets `Networks/mcts/qat8x512_{ctrl,int8}.*`.
  - **Match int8 against fp16 at 800 evaluations per move for both** (final 8 x 512, mixed_40_100, TB search +
    adjudication, 3 games in parallel; stopped by the owner): **+6.1 +- 12.0** (396 games, W-L-D 78-71-247,
    penta [0 21 149 28 0]). No measurable loss from the post-training int8 at equal evaluations. Log
    `exp_logs/mcts_q8_vs_fp16_800evals.log`.
- **int8 / fp8 inference: survey and proposal (2026-12-13; owner asked after reading Lc0's Discord, "speedups
  1.4x to 2x"; nothing built, owner has not decided).** Lc0 (github.com/LeelaChessZero/lc0, master of 2026-12-10
  and open pull requests): (1) released code has no int8 kernels; only the onnx-trt back end (ONNX Runtime's
  TensorRT provider, strongly typed graphs) switches `trt_int8_enable` on with backend option optimize >= 8,
  which needs an ONNX file with Q/DQ nodes; fp8 is "preliminary, not functional" (E5M2 weight conversion for
  ONNX / XLA experiments). (2) The proposed BT6 weight format (PR #2513) carries an int8 recipe fitted per
  checkpoint AFTER training (no retraining; "a FLOAT32 file + this message serves FP16 or int8"): four sites
  per block (attention in = q|k|v, attention out, FFN in, FFN mid), per-input-channel smoothing prescale
  (SmoothQuant, alpha 0.65), weights int8 with one step per output (max / 127), activations signed int8, output
  scale = step x D, plus a refit of the value head's last layer to the int8 trunk. No numbers in the PR.
  (3) PRs #2524-2526 (CPU back end, VNNI / AVX2): post-training W8A8 (weights per output row with MSE-searched
  clipping, uint8 activations per tensor, SmoothQuant alpha 0.5 on the FFN, bias correction, 1,024 calibration
  positions; smolgen, attention scores, layer norms and heads stay float: quantising smolgen hurt): same best
  move as fp32 in 93 % (transformer T1) / 95-96 % (ResNets) of 256-300 positions, policy KL 0.003-0.006, mean
  |dQ| 0.009-0.014; CPU 4-5x over fp32. (4) 2024 CUDA int8 with CUTLASS (#1975 / #2035): never merged. No Elo
  result for int8 anywhere in the repository.
  Hardware (PTX ISA 9.5, mma.sync): int8 operands (.s8 / .u8, s32 sums, exact) m16n8k32 from sm_80 (RTX 30;
  m8n8k16 from sm_75 = RTX 20), i.e. 2x the products per instruction of our fp16 m16n8k16 and half the operand
  bytes; fp8 (.e4m3 / .e5m2, m16n8k16 / m16n8k32, sums fp32) needs sm_89 (RTX 40 / 50): NOT on the 3060 Ti.
  TensorRT 11.5: explicit Q/DQ only, symmetric, per-tensor activations, per-channel weights; also FP8E4M3.
  Our net: the four products per block (qkv, hmid, f, h) are 110 of ~131 us per layer at a batch of 16 and
  92 % of the weights (the .dht would go 54.5 -> ~29 MB); both of their limits (tensor work, operand copies)
  would halve, so ~1.5x for the 8 x 512 at 16 is the expectation, more for larger batches and wider nets.
  Proposed order, all on the finished 8 x 512 (no training run): (A) offline accuracy table in PyTorch
  (fake-quantised four sites; recipes: plain absmax, clipped ranges, per-channel prescale, bias correction,
  short distillation of norms / biases / scales on ~1M unlabeled positions, fp8 E4M3 as a column; against the
  float net: top-move agreement, logit differences; against the labels: regret, value loss; new.val, captures,
  label check); (B) speed: raw int8 instruction rate, then one product in `TfTest gemm` (h, f, qkv) against
  32-34 us; stop if < 1.5x; (C) equal-evaluation match of the fake-quantised net (TorchScript through the
  LibTorch back end, `evals=N`, no kernel needed) against the float net; (D) the int8 path in the own kernels
  (codes written by the layer norm / GELU / attention epilogues, int8 weights + scales in the .dht, CPU
  reference, self-check); (E) time-based SPRT against the fp16 engine. Fallback if (A) loses too much: QAT
  fine-tune from the final checkpoint on 20-50M positions. fp8: only a rented RTX 40 / 50 can measure its speed.
- **Vast machine at the end of 2026-12-13:** the 8 x 512 label-depth test was stopped in its 2.5k arm (owner: no
  longer needed; no result for that size), the second pass was at step ~26,000 of 487,535 (step 15,000: value
  loss 0.004001, regret 8.92; first pass at the same rate 0.004115 / 9.04) when the owner said they
  would kill the instance. Copied home: `Networks/tf8x512_vs_1b_tf_ckpt/last.pt` (first pass, step 487,535, with optimizer
  state), `Networks/tf8x512_vs_1b_p2_tf_ckpt/last.pt` (second pass, step 25,000), the logs and scripts in
  `experiments/2026-12-13/vast/` (run_8x512.log = the first pass with every validation table).
- **CPU speed of the final net** (PyTorch fp32, one thread): 20.0 ms per position, 13.4 ms in a batch of 16.
- **Following a CheckerBoard match:** `Training/scripts/cb_follow.py` (read only; one line per finished game).

## Labelling scheme: per-move searches against multi-PV (2026-12-13 evening, owner's question)

Owner: "Why do we launch independent searches for each child node when we could run multi-pv from the start?";
they like multi-PV because every move is scored at the same depth ("our net struggles with deep combinations and
if one child was searched a little too deep, it may be harder to learn") and lean towards it (20:40; a leaning,
no decision). The per-move scheme had no measured reason (it came with the rescoring tool in November).

- **Engine switches** (label loop `--eval-loop --children`, all default off, bench 1842465 unchanged; patch
  `experiments/2026-12-13/labelscheme/label_switches.patch`, files `main.cpp`, `GameLogic.cpp/.h` (MpvSnapshot)):
  `--children_mpv K [--mpv_factor F]` = ONE multi-PV search of the root with K lines (64 = all moves) and the node
  limit F x (1 + moves) x the root's budget (= what the per-move scheme may use at F = 1); move scores = the last
  COMPLETED depth (all moves at one depth), root value = the first line of the deepest depth it was finished for;
  usual output line "root n enc capture score" (movegen rescore works unchanged through DH_ENGINE_ARGS), with
  `--children_ft` a diagnostic line (depth, nodes, lines of the next depth, per move score / exact / latest, rl).
  `--children_same_depth` = one search per move, all moves deepened together (prototype, each round restarts the
  move's search from depth 1). `--children_depths` appends the depth of every move's score (per-move scheme).
  Rule as for search switches: removed again if the training comparison shows no gain.
- **Accuracy test:** the first 50,000 label-check positions (37,666 quiet positions with >= 2 moves not in the
  9-piece database, 7.7 moves on average), every scheme judged against deep labels of BOTH kinds (per move at 20x =
  50k nodes per search; multi-PV at 20x, depth 16.8). Scripts and reports in `experiments/2026-12-13/labelscheme/`
  (`mpv_compare.py`, `report2.txt`, `root_table.txt`). Regret of the label's best move (vs deep per-move / vs deep
  multi-PV), CPU seconds per 1,000 positions in brackets:

  | budget per move | per move | multi-PV, one depth | multi-PV + lines of the unfinished depth | same depth, per-move prototype |
  |---|---|---|---|---|
  | 1.25k | 4.28 / 4.24 (2.5) | 5.55 / 5.53 (2.6) | 5.04 / 5.00 | 5.88 / 5.81 |
  | 2.5k  | 3.37 / 3.24 (5.3) | 4.39 / 4.31 (4.9) | 3.92 / 3.72 | 5.05 / 5.00 |
  | 5k    | 2.39 / 2.29 (9.6) | 3.33 / 3.16 (9.6) | 2.96 / 2.81 | 4.03 / 3.99 |
  | 10k   | 1.75 / 1.78       | 2.47 / 2.11       | 2.07 / 1.81 | 2.94 / 2.79 |

  Multi-PV with all moves needs about twice the nodes for the accuracy of the per-move scheme, at every budget
  (relative gap ~30-40 %, the absolute gap shrinks: 1.05 / 0.90 / 0.53); the reference kind does not matter (the
  two deep references differ from each other by regret 1.4-1.6, so the 10k row is the least reliable). Move-score
  error (mse of sigmoid(score / 127), e-3, vs deep per-move) at 2.5k: per move 2.17, multi-PV 2.91, + unfinished
  lines 2.60, same-depth prototype 3.61; soft-label KL 0.387 / 0.504 / 0.466 / 0.549.
  **Top 4 lines only** (`--children_mpv 4`, same budget): depth 10.3 instead of 7.6, best move better than the
  per-move scheme's (regret 3.02 / 2.87, soft KL 0.404 / 0.369, root error 2.52), but 3.7 of 7.7 moves get only an
  upper bound: no use for a move-score head.
- **Why:** depth of a move's score counted from the root (2,192 positions, medians): per move 7 for the
  shallowest move of a position, 8 for the typical, 11 for the deepest (all moves within one ply in only 6 % of
  the positions; 15 % of the moves are 2+ plies deeper than the median of their siblings): the owner's premise
  holds. Multi-PV at the same budget: 7.6 for all moves = the per-move scheme's shallowest move; the budget is set
  by the hardest moves and the extra plies on the others are given up. When the budget ends the search has
  finished ~3.4 of 7.7 lines of the next depth, at every budget (3.31 / 3.39 / 3.46 / 3.50 / 3.49 at 0.5x .. 20x):
  discarded if the scores must come from one depth (using them closes about half the gap; estimated ~18 % of the
  nodes, not measured; a stop at the depth boundary would save them). The re-checking of the remaining moves by
  every multi-PV line is NOT the main cost (my first guess): the prototype without it reached half a ply less.
- **Root value** (error e-3 vs the deep per-move root / the deep multi-PV best line, 2.5k): per-move scheme's own
  root search 3.23 / 3.26, its best move's score 2.58 / 2.54, multi-PV best line of the completed depth 3.99 /
  3.94, multi-PV first line of the deepest depth it finished 3.35 / 3.33, top-4 multi-PV 2.52 / 2.48. The owner's
  point "we do get the full number of nodes for the root value" does not show: the first line only gets as deep as
  a single 2,500-node search, the other nodes go into exact scores of the other moves.
- **Open, the owner's actual argument: are same-depth labels easier to learn?** Training comparison (started
  20:21): 12.45M positions of the 4B set (chunk 400 + part of 399) labelled per move and with multi-PV (one depth,
  same budget, engine copy `mpv/bin/MainEngine-mpv2` in the session scratchpad), files
  `TrainingData/mpvtest/train_ind.pol1` / `train_mpv.pol1` (same positions, same order; labelling script
  `mpv_label.py`, rules of movegen rescore with DH_RESCORE_THRESHOLD=15000, 13 engines, 6 while a game runs);
  then per labelling two 8 x 256 nets with the screen recipe (runs lab_ind_s1/2, lab_mpv_s1/2, logs
  `exp_logs/arch/`), validated on new.val and on the two deep-label sets `val_deep_ind.pol1` / `val_deep_mpv.pol1`
  (49,918 positions, rows "deep per-move" / "deep multi-PV" in the logs).
- **GPU bridge stalls beside CPU labelling (20:02-20:07):** the evening queue's second baseline run was killed by
  its watchdog (nvidia-smi without an answer twice) while my deep reference run (12 engines, 50k nodes per search,
  9-piece database) ran beside it; `dmesg` shows `dxg ... wait_for_completion failed` exactly in that window, none
  during the 27-minute GPU run before it. Mechanism unknown (the Windows host had 5 GB free afterwards). Since then:
  my CPU labelling and my GPU jobs run one after the other (GPU queue `queue8.sh` held by the hold file until the
  labels exist). Open for the relabelling run: GPU experiments beside its 16 engines may stall the same way (the
  December rescoring ran beside GPU training without known stalls, with the throttle in automatic mode).

### Cheaper or better per-move labels, bound labels, "finish the depth" (2026-12-13, late evening)

Owner's questions: can the windows of the per-move searches save time ("if we have already searched a move"), are
move scores ever only bounds, and would finishing the depth avoid that. All on the same 50,000 test positions
(37,666 compared), cost = nodes relative to the current scheme (12,774 nodes per searched position, 7.6 moves),
accuracy against the deep per-move labels (the deep multi-PV reference gives the same order). Tables and scripts:
`experiments/2026-12-13/labelscheme/` (`cut_table.txt`, `res_table.txt`, `fin_table.txt`, `d_table.txt`,
`cut_cmp.py`, `fin_cmp.py`, `fin_cal.py`, `run_*.sh`). Engine test switches (label loop only, default off, bench
1842465): `--children_cut M --children_cut_share P` (the root's best move first; a later move's search stops
after a completed depth once it used P % of its budget and scores >= M below the best so far),
`--children_window` (with it: the later searches' windows capped at best - M), `--children_no_root` (root value
= best move's score), `--label_resolve PCT` (at the node limit a depth that has failed high / low is finished,
at most PCT % past the limit), `--label_finish PCT` (owner's idea: at the node limit the depth in progress is
finished, cut off only PCT % past the limit), diagnostics `--children_nodes`, `--children_depths` (now also
"kinds": 0 search ended by itself, 1 completed depth, 2 cut-off depth's best move so far, 3 fail high, 4 fail
low; and the root's kind).

- **Bound labels.** Every label search is cut off by its node budget inside a depth. Searched move scores of the
  current scheme: completed depth 67.6 %, the cut-off depth's best move so far (exact score, the position is worth
  at least that) 21.5 %, **fail high 5.6 % + fail low 5.1 % = 10.7 % bounds** (8.8 % of all move scores; 18 % of
  the moves are answered without a search). Error against the deep labels (mse e-3 / off by > 100): completed
  depth 1.34 / 3.5 %, partial 1.03 / 2.0 %, fail high 10.7 / 36 %, fail low 8.3 / 27 %: the bounds hold about half
  of the move-score error. Root values (the NNUE value labels): 6.5 % fail high + 5.4 % fail low = 11.9 %, 44 % /
  36 % of them off by > 100, 47 % of the root error.
- **The bound is the symptom, not the cause.** The same 33,077 moves with their failing depth finished
  (`--label_resolve 300`, 99.5 % of them exact then, one ply deeper): error 9.57 -> 9.31, off by > 100 31.7 % ->
  27.2 %. A search fails at the end because the score swings from depth to depth; the exact score one ply deeper
  is about as far from the deep label. Over all moves `--label_resolve 300` (+5.7 % nodes): move mse 2.17 ->
  2.14, soft KL 0.387 -> 0.369, regret 3.37 -> 3.39 (25 / 50 %: regret 3.53 / 3.54, within noise of +-0.12).
- **"Finish the depth" (`--label_finish 300`):** removes the bounds (0.3 % left = the cap) but costs **+41 %
  nodes** per move (multi-PV +33 %), not the ~23 % I estimated.

  | labels | nodes | bounds | regret | move mse e-3 | soft KL | root mse e-3 |
  |---|---|---|---|---|---|---|
  | per move, current | 100 % | 11.7 % | 3.37 | 2.17 | 0.387 | 3.23 |
  | per move + finish, same budget | 141 % | 0.3 % | 3.06 | 1.96 | 0.338 | 2.92 |
  | (current rule at 141 %, interpolated x1 -> x2) | 141 % | | 2.84 | 1.78 | 0.32 | 2.65 |
  | per move + finish, budget x 0.709 | 101 % | 0.3 % | 3.65 | 2.38 | 0.400 | 3.57 |
  | per move + finish, no root, budget x 0.803 | 101 % | 0.3 % | 3.46 | 2.22 | 0.377 | 2.55 |
  | multi-PV, current | 103 % | - | 4.39 | 2.91 | 0.504 | 3.99 |
  | multi-PV + finish, same budget | 133 % | - | 3.64 | 2.34 | 0.426 | 3.17 |
  | multi-PV + finish, factor 0.754 | 101.5 % | - | 3.99 | 2.66 | 0.473 | 3.66 |

  Paired against the current scheme: per move + finish at matched cost regret +0.28 +- 0.12, move mse +0.203 +-
  0.012 (worse: the budget drops 29 % to pay for it, and the cut-off depth is not wasted today, its partial result
  is the most accurate kind of label); multi-PV + finish +0.62 +- 0.15 (multi-PV current +1.02 +- 0.15): it closes
  ~40 % of multi-PV's gap, about what "+latest" (using the lines finished in the cut-off depth) gave.
  What accuracy cannot answer (owner): whether bounds and uneven depths hurt a net beyond their inaccuracy. **The
  night's training comparison tests that: its second label set was changed (before it started) to multi-PV +
  finish at matched cost** (`--children_mpv 64 --mpv_factor 0.7539 --label_finish 300`, engine copy
  `mpv/bin/MainEngine-fin`; no bounds, every move at the same depth) against the current per-move labels.
- **Early stop and no root search, the saved nodes given back** (matched cost 99-100 % of the nodes, budget scale
  in brackets):

  | labels | regret | top-1 | move mse e-3 | soft KL | root mse e-3 |
  |---|---|---|---|---|---|
  | current | 3.37 | 95.86 % | 2.17 | 0.387 | 3.23 |
  | no root search (x1.13) | 3.29 | 95.93 % | 2.04 | 0.367 | 2.44 |
  | + stop 500 behind at 25 % (x1.32) | 3.03 | 96.12 % | 2.06 | 0.352 | 2.25 |
  | + stop 300 behind at 25 % (x1.40) | 3.02 | 96.12 % | 2.13 | 0.354 | 2.15 |
  | + stop 150 behind at 25 % (x1.49) | 2.80 | 96.28 % | 2.28 | 0.359 | 2.10 |
  | + stop 300 behind at 10 % (x1.53) | 2.73 | 96.31 % | 2.32 | 0.365 | 2.07 |
  | + stop 200 behind at 15 % (x1.55) | 2.75 | 96.30 % | 2.35 | 0.368 | 2.06 |
  | + stop 100 behind at 10 % (x1.74) | 2.65 | 96.31 % | 2.75 | 0.402 | 1.92 |

  Paired regret gains -0.34 .. -0.72 (+- 0.11). The more is cut, the better the best move and the root value and
  the worse the scores of the losing moves. At equal budget the plain early stop saves 23 % (300 / 25 %) to 41 %
  (100 / 10 %) of the nodes, no root search 12 %; the cut moves' scores get worse (move mse 2.64 .. 3.60), the best
  move does not. In current-scheme terms the 300 / 25 % row is worth ~1.25x the nodes on regret and ~2x on the root
  value (mostly "best move's score as the root value"). Caveat of no root search: move scores carry the
  moves-left term at <= 10 pieces, the root search does not.
- **Capped windows (`--children_window`)**: no more saving than the plain early stop (72 % of the nodes at margin
  300 against 77 %) and the label of a stopped move is only a bound (move mse 12.0 against 2.64). No gain.
- To remove when the scheme is decided (no gain): `--children_window`, `--label_resolve`,
  `--children_same_depth`; `--label_finish` stays until the training comparison is read.

**Decided the same evening (owner):** per-move labels with `--label_finish 300 --children_no_root`, no further
tests; the other switches are removed again, the training comparison and the MCTS measurement were cancelled
(details: project_context.md, "Decision (owner, 2026-12-13, 21:45)").

### MCTS as the labeller (owner's question, 2026-12-13)

Estimate from match results: the current labelling spends ~12,800 alpha-beta nodes per position at ~1,900
positions/s (13 engines). GPU: ~12k evaluations/s (3060 Ti), ~50k in the search on a 5090 = 6 / ~30 evaluations
per position at that throughput. One evaluation (pure policy) plays like a ~100-node search, 1,300 evaluations
like ~23,000 nodes (MCTS 100 ms vs alpha-beta 10 ms: -3.4 +- 15.8); interpolated, 30 evaluations ~1,300 nodes, 6
~400. Matching today's label search needs ~600 evaluations per position: 4B on a 5090 ~1.5 years (~$9,000)
against 18.5 days on the local CPU. Also circular (the teacher is the net being trained); the oracle test showed
alpha-beta values are the stronger teacher inside MCTS (+54 +- 18). Real upside: targets averaged over many
leaves, no bounds or cut-off depths, in the currency of the search that uses the net. Direct measurement
(`mcts_lab.py` in the session scratchpad: MCTS at 1 / 30 / 200 / 800 evaluations on the first 5,000 test
positions against the same deep labels) was cancelled with the other label tests (owner, 2026-12-13, 21:45).

## Vast reminders

Never put Google credentials on a rented machine; the owner creates and pays for machines. Data upload: the packed
`.dhz` file (unpack on the machine). The loader is not the limit on a 5090 (several million positions per second).

- **Interruptible (spot) machines for the training (owner, 2026-12-14: spot pricing is about half; the 4B run in
  chunks suits it).** `train_transformer.py --ckpt-minutes M` writes the checkpoint every M minutes without a
  validation; SIGTERM writes one at the next step and ends with exit code 143 and without the final "done".
  `scripts/spot_train.sh RUN options...` (the machine's start script): runs the training with --resume and starts
  it again until the log ends with "done"; gives up only after 5 starts in a row that fail by themselves within
  2 minutes (kills from outside do not count). `scripts/spot_pull.sh SOURCE RUN [SECONDS] [SSH_PORT]` runs at home
  and copies checkpoint + logs at intervals (no credentials on the rented machine). Test (CPU, 2 x 64 net, 6
  packed chunks of 300,000 positions, checkpoint every 15 s): four hard kills and one SIGTERM mid-chunk, every
  restart resumed at the last checkpoint in the right chunk (steps 492, 1,121, 1,716, 2,095, 2,853 of 3,515);
  end result against the uninterrupted run: policy CE 1.5896 / 1.5892, value loss 0.01962 / 0.01989, regret
  42.1 / 44.0 (20 validation batches); the weights are not bit-identical (largest difference 0.26; not
  examined whether from the batch order after a resume or from thread timing); the pulled copy = the original.
  A first version printed "done" after a SIGTERM stop and was taken for finished: fixed.
- **Relabelling started 2026-12-14 01:25** (owner's go: after the int8 tests; budget unchanged 2,500 / 2,500 /
  1,500 / 750 with --label_finish 300 --children_no_root, ~23.5 days; autostart installed). Check before the
  start: 20,000 positions of chunk 1 through the run's binaries and settings: all out once, all with child moves;
  16,644 value = best move's score, 3,250 proven with the same result, 106 stored proven results kept. While
  it runs: no local GPU training runs of mine (queue10b = architecture / move-score runs not started).
- **Weight averaging for the transformer (owner's idea, 2026-12-14):** `train_transformer.py --avg [--ema-half
  5000] [--swa-start 0.8]` = an EMA of the weights and their plain average over the last part of the run, as
  train_value.py's --avg; validated beside the trained weights (rows transformer-ema / -swa), kept in last.pt
  (resume, spot machines) and written as ema.pt / swa.pt in the checkpoint folder (same format as last.pt:
  export_transformer.py and export_q8.py take them). Off by default (nothing changes). Checked on the CPU only
  (2 x 64 net, 1,171 steps: runs, resumes with its averages, files load); on that short run the averages
  are level with the trained weights (value loss 0.02270 / 0.02270 against 0.02290; regret 50.8 / 51.6 against
  50.7): no evidence either way. A real comparison needs a GPU run (none while the relabelling runs); the NNUE
  value runs gained ~1.7 % loss from it.
- **Feed-forward width against depth (owner, 2026-12-14; relabelling paused 10:55 - 12:12 for it).** Protocol of
  the architecture experiments (8 x 256 recipe, 12.3M positions, 6,000 steps), value loss / regret on new.val at
  step 6,000: 8 layers ff 4x seed 1 0.007542 / 16.22, seed 2 (`arch8_base_s2`, the noise run) 0.007626 / 16.25;
  **12 layers ff 1.5x (`arch12_ff15`, --layers 12 --ff-hidden 384; 7.91M weights like the baseline's 7.90M)
  0.007331 / 15.85** (ahead at steps 4,000 and 5,000 too: 17.37 / 16.11 against 17.79-17.89 / 16.49-16.66);
  8 layers ff 1.5x (`arch8_ff15`, 5.28M weights) 0.007702 / 16.44. So the narrow layer alone costs ~1.3 %
  regret / ~1.5 % value loss for a third fewer weights, and depth at equal weights gains ~2.4 % regret / 3-4 %
  value loss; noise between seeds 0.03 regret, ~1 % value loss. Training speed 9,326 / 7,906 / 11,698 positions/s
  (8 x 4, 12 x 1.5, 8 x 1.5). Inference by calculation for our kernels at width 512 (not measured): 12 x 1.5 ~3 %
  slower than 8 x 4 in fp16, ~10 % in int8 (equal cost: ~11 layers); 8 x 1.5 ~1.3-1.4x faster.
  Lc0's Chessformer paper (arXiv 2605.19091, read 2026-12-14) has no feed-forward experiment (Leela net: 15
  layers, 1,024 wide, ff 1.5x, 191M); its "Geometric Attention Bias" is computed as our smolgen (name not
  used); on 8 x 256 nets: absolute embedding 0 Elo, relative bias table +40 +- 18, geometric bias +83 +- 18;
  SWA "incrementally boosted performance" (no number); no experiments on heads, depth against width, value
  head variants or quantisation.
  **Measured in the own kernels (2026-12-14, 3060 Ti, untrained nets of width 512, relabelling paused 13:08 -
  13:27):** whole evaluation, fastest us, fp16 | int8: batch 16: 8 x 4 (today) 1,206-1,220 | 1,010; 8 x 1.5
  895 | 831; 11 x 1.5 1,212 | 1,117; 12 x 1.5 1,316 | 1,214. Batch 64: 4,342 | 3,197; 3,077 | 2,469; 4,191 |
  3,353; 4,574 | 3,665. So 12 x 1.5 is +8 % (fp16) / +20 % (int8) slower than today, 11 x 1.5 equal in fp16 and
  +11 % in int8 (equal int8 cost ~10 layers); 8 x 1.5 is 1.35x (fp16) / 1.22x (int8) faster. The calculation
  above was too optimistic. Per layer in int8 (12 x 1.5): q / k / v phase 30.6 us (smolgen's track sets it), f
  19.0, attention 12.4, h 8.1, hmid 8.3, x 6.8, bias 6.1, y 5.5: with the narrow layer the q / k / v phase is
  the largest item, so shortening smolgen's track now pays more. For this the weight files carry a feed-forward
  width that is no multiple of the width (.dht / .q8 header field: a factor <= 16 or the hidden width itself, a
  multiple of 64; `TfConfig::ffw()`); GPU against the CPU reference on 8 x 1.5 and 12 x 1.5: mean logit
  difference 0.0005 (fp16) / 0.0008 (int8), all batch sizes identical.
  **Decision (owner, 2026-12-14): none of these changes; the net structure stays as it is** (8 layers,
  feed-forward 4x, smolgen) for the 4B run. The switches (--ff-hidden, --layers) and the engine's support for
  other feed-forward widths remain.

## The 4B run of the 8 x 512 in bursts on spot machines (plan, owner 2026-12-14)

Owner: start training when 1B positions are relabelled, on interruptible (spot) 5090s (about half the price),
many checkpoints along the way; net structure unchanged (8 x 512, ff 4x, smolgen, flat value head, CE x 1).
Why bursts: the labelling makes ~125k positions/min (1B every ~5.6 days, all 4B ~6 January), a 5090 trains
~1.26M/min (1B in ~13 h); a machine started at 1B would catch up after ~15 h and then wait for chunks. So: one
burst of ~13-15 h per billion (around 20 Dec, 26 Dec, 31 Dec, 6 Jan), machine destroyed in between, the
checkpoint kept at home; further passes (if any) in one stretch after the labelling.

- Schedule over the whole run from the start; each burst ends with --stop-after (the schedule is not shortened).
  Steps per pass: 3,997,500,797 / 2,048 = 1,951,904 (one billion = 488,281 steps). EPOCHS = 1 (decide 1 / 3 /
  5 before the first burst: the cosine schedule needs the total).
- Data on the machine: `relabel4b/out/data.cN.dhz` (packed, ~200 MB each, 100 per billion) + `movegen` (needs
  glibc 2.39, Ubuntu 24.04) for the unpacking; captures `TrainingData/captures/cap.train.cap1` / `cap.val.cap1`;
  validation sets new.val, the label-check sets (`labelcheck/B_x1.val`, `R_x20.val`: judge the net on the 50k
  labels, not on its own labels) and the run's own `relabel4b/out/val.children.samples` (2,499,203, new labels).
- Burst limit = the steps the chunks on the machine cover: `awk -F'\t' '$1 ~ /^data.c/ && NR>1 {n+=$2} END
  {print int(n / 2048)}' relabel4b/chunks.tsv` (only chunks that are uploaded).
- Start script on the machine (Vast "onstart"; restarts after interruptions, --resume continues in the right
  chunk; SPOT_GPUS=2 for a two-GPU machine, same steps and checkpoints):

```
cd /workspace/dh/DarkHorse/Training
D=/workspace/dh/DarkHorse/TrainingData
SPOT_GPUS=1 PYTHON=/venv/main/bin/python scripts/spot_train.sh tf8x512_4b \
  --layers 8 --dim 512 --heads 8 --value-head flat --value-loss ce --value-weight 1 --value-clamp 0 --smolgen \
  --init scaled --optimizer muon --compile-mode max-autotune --lr 1e-3 --batch-size 2048 \
  --train-chunks $D/relabel4b/out --chunk-count 400 --positions 3997500797 --epochs 1 \
  --movegen /workspace/dh/data/movegen --chunk-scratch /workspace/dh/scratch \
  --stop-after STEPS --ckpt-minutes 10 --avg \
  --eval-every 20000 --eval-batches 50 --val $D/new.val.children.samples \
  --extra-val "2.5k labels=$D/labelcheck/B_x1.val" "50k labels=$D/labelcheck/R_x20.val" \
    "relabel val=$D/relabel4b/out/val.children.samples" \
  --captures $D/captures/cap.train.cap1 --captures-val $D/captures/cap.val.cap1 --capture-frac 0.059
```

- At home, while a burst runs: `scripts/spot_pull.sh root@IP:/workspace/dh/DarkHorse/Training tf8x512_4b 600 PORT`
  (checkpoint + logs every 10 min into `Training/spot_pull/tf8x512_4b/`, a dated copy every 6 h). Next burst:
  `last.pt` into `Networks/tf8x512_4b_tf_ckpt/` on the new machine, the new chunks uploaded, STEPS raised.
- Before the first burst: a ~15 min dry run of the chain on the rented machine (start, kill, resume, pull).
- **Several GPUs (2026-12-14):** `train_transformer.py` under `python -m torch.distributed.run --standalone
  --nproc_per_node N ... --run-name RUN` (torchrun's parser takes `--run` for its own `--run-path`), done by
  spot_train.sh with SPOT_GPUS=N. Process 0 reads the data, validates, logs, writes checkpoints and broadcasts
  each batch; every process computes every N-th row with the loss scaled for the whole batch; gradients summed
  (one all-reduce in fp32 after the backward pass, not overlapped with it), the same optimiser step everywhere;
  weights compared at every checkpoint. Tested on the CPU (gloo, 2 processes, 2 x 64 net): summed gradients =
  one-process gradient to 2e-6 (`DH_TF_DIST_CHECK=1`); losses as with one process; worker killed twice + SIGTERM
  to the launcher under spot_train.sh: resumed at steps 268 / 595 / 800, weights of the processes never
  differed. NOT tested: NCCL on real GPUs (one GPU here), the speed. Expected efficiency on two 5090s without
  NVLink: ~80-90 % (27M fp32 gradients = 109 MB per step, ~5-9 ms over PCIe against ~49 ms of compute per GPU,
  plus ~1-2 ms for the batch broadcast); measure on the first rental (10 min each, 1 GPU and 2 GPUs).
- **Decision (owner, 2026-12-14): the 4B run uses a single 5090** (no multi-GPU machines). Why: the labelling
  limits the pace until ~6 January (one 5090 trains a billion in ~13 h, a new billion comes every ~5.6 days);
  without P2P on GeForce cards the gradient exchange goes through the host; 8 x 5090 at batch 2,048 would give
  each GPU 256 rows (estimated 40-60 % efficiency, ~2x the cost per position). The multi-GPU code stays
  (SPOT_GPUS), untested on real GPUs.

## Tests on a rented 5090 for the 4B run (2026-12-15)

Owner, ~00:00: the net stays 8 x 512 (16 x 768 ran out of memory at batch 2048 at its first step). Script
`scripts/tf_5090_tests.sh` (8 x 512, smolgen, flat value head, CE x 1, Muon, batch 2048, default compile, relabelled
chunks 1-5, validation on the relabelling's val set with 50 batches); logs `exp_logs/tf5090_tests/` (the first
machine's logs, incl. WSD 20 % and cosine, were lost when its credits ran out; numbers below from the session).
- Speed bf16: 22,100-22,400 positions/s steady, 10.1 GB with --avg: one pass over 4B ~50 h.
- FP8 (torchao 0.18, rowwise, the 32 block products; `train_transformer.py --fp8`): same loss as bf16 after 2.5M
  positions (regret 32.54 vs 32.61), but 17,100 positions/s = 24 % SLOWER; tensorwise worse (35.33). Not used.
- Batch 4096 (half the steps, same lr): regret 40.5 vs 32.6 after the same 2.5M positions. Not used.
- Complete short schedules, 18,000 steps (37M positions), val value loss / regret / value loss vs 50k labels:
  cosine 1e-3 0.007346 / 13.80 / 0.008987; WSD 20 % 1e-3 0.007520 / 13.91 / 0.009063; WSD 40 % 1e-3
  0.007437 / 13.96 / 0.009010; WSD 20 % 2e-3 0.008009 / 14.90 / 0.009564; WSD 20 % 5e-4 0.007417 / 13.97 / 0.009034.
  Cosine best; WSD (`--schedule wsd --decay-frac --decay-shape --decay-start/--decay-steps`) ~1-2 % behind on the
  value; 2e-3 clearly worse; 5e-4 = 1e-3 (long runs usually prefer the lower of two such rates).
- Per band, final 8 x 512 (step 487,535) on the relabelling's val set (today's 2.5k labels; `scripts/band_eval.py`):
  regret 2-8 1.80, 9-12 6.39, 13-16 14.00, 17-18 20.11, 19-20 25.82, 21-24 31.04 (shares 24.8 / 49.0 / 20.1 / 4.3 /
  1.6 / 0.3 %); value loss vs the 2.5k labels 0.0032 / 0.0037 / 0.0061 / 0.0082 / 0.0105 / 0.0145, vs the 50k labels
  0.0032 / 0.0058 / 0.0102 / 0.0135 / 0.0165 / 0.0216.
- Full-board set (`TrainingData/fullboard/`, band expansion from the start + 2,427 ballots, window 100, 200-node
  scoring, 19+ pieces): 38.6M quiet + 44.6M one-bad-move positions; with colour mirrors merged and the 4B set's 76.7M
  19+ positions removed (`check_overlap.py`): 16.1M + 23.45M new (`extract_new.py` -> new_quiet / new_refut.samples).
  Labelled like the relabelling (`label.sh`, owner's go 2026-12-15 08:54; relabelling stopped meanwhile).
- **To do once the relabelling is finished (owner, 2026-12-15): large-batch test for 4-GPU training.** Question: can
  the 8 x 512 train at a global batch of 8192 (4 GPUs x 2048, ~3.8x the speed: one 4B pass ~13-14 h instead of ~50 h,
  about the same cost) without losing quality per position? Batch 4096 at the SAME learning rate was clearly worse
  (regret 40.5 vs 32.6 after 2.5M positions). Test on ONE 5090: `--accum 4` at batch 2048 (= the exact update of 4 GPUs
  x 2048), runs as the 18,000-step tests scaled to the same number of positions, learning rates ~1e-3 / 2e-3 / 3e-3
  (sqrt scaling: ~2e-3), optionally a batch ramp (2048 -> 8192 after the first few %); reference = batch 2048, 1e-3.
  Same test for 8 GPUs (owner, 2026-12-15): `--accum 8` (global 16,384), learning rate scaled with the batch (owner:
  "we will be just fine if we scale the learning rate to the batch-size"; sqrt ~2.8e-3, linear 8e-3, Muon's best rule at
  large batch not known: scan both, with a longer warmup), batch ramp 4096/8192 -> 16,384 as the fallback. Estimate:
  4 x 5090 ~3.5-3.8x (3 passes ~2 days), 8 x 5090 ~5-7x (~1-1.5 days; ~7-7.5x in raw throughput, less if 16,384 is
  above the net's critical batch size); communication is no limit at 8 either (~100 MB bf16 per step, a few ms).
  Only if 8192 holds up: DDP version of train_transformer.py (torchrun, a chunk share per rank, rank 0 for validation /
  EMA / SWA / checkpoints; measure Muon's share of the step time first: distributed Muon only if it matters) and a
  host with >= x8 PCIe per GPU (`nvidia-smi topo -m`).
- **Relabelling slowed by swapping, fixed 2026-12-16 ~10:10:** chunks 1-11 took ~4,780 s (125k positions/min), from
  chunk 12 on 6,100-6,450 s (~95k/min). Cause: `movegen rescore` allocated its duplicate filter for 4e9 entries
  (4.8 GB, all pages touched by a part's 2.5M inserts); beside 16 engines and the database's page cache it no longer
  fitted into WSL's 12 GB (movegen 3.1 GB resident + 1.6 GB swapped, 10 % I/O wait, engines at ~67 % CPU). Fix in
  Data.rs (rescoring_pol1): filter sized for 4x the positions to search at false-positive rate 1e-7 (~42 MB per part).
  Labels unchanged (2,000 positions: 1,996 records identical, 4 = run-to-run noise). New binary in relabel4b/bin from
  the part after chunk 26 part 1; the old one kept as bin/movegen.prev_bloom4e9.
- **Plan after the main run (owner, 2026-12-16): moves-left head for converting won endgames.** Lc0-style single MLH
  head, trained AFTER the main run on the frozen trunk (the 4B data has no moves-left labels: the field is -1 in every
  record, game results 0). Labels: Ed Gilbert's distance databases (moves to conversion) where they exist (owner: "the
  ideal solution"; the Linux driver reads only WLD so far), above them played-out games from clearly won positions
  (the old MLH labels, plies to the end of 1 ms adjudicated games, were mostly noise). Use in the pure policy player
  (owner's rule): only in the endgame and only when winning, evaluate the children of the moves that matter (prior
  above ~1-2 % / top ~95 % of the mass; no need for a 0.1 % move) in ONE batched GPU call, keep the moves that stay
  winning (database win, else value above a threshold), pick the fewest moves left; skip moves into positions already
  seen in the game while another winning move exists. Elsewhere unchanged (one evaluation, highest prior). The MCTS
  engine can use the head directly (Lc0 style).
  **Test plan for the head (owner, 2026-12-17): 2 x 2 runs, both ideas in isolation and together against a baseline**,
  same frozen trunk, same labels, same steps and seed: (A) baseline = distance in plies, Huber loss; (B) + ranking loss
  over the positions after each winning move (pairwise logistic loss on the head outputs where the true DTW differs);
  (C) target log(1 + DTW) instead of plies; (D) B + C. Labels: won / lost positions with <= 8 pieces (DTW database),
  each with all its moves' resulting positions looked up too (needed for B / D and for the evaluation), held-out split
  by position. Metrics: MAE in plies (overall and by distance band), order accuracy among the winning moves (pairwise,
  and how often the head's pick is a DTW-optimal move or within 2 plies of it), and the conversion test (won database
  positions played out by the policy player with the selection rule: share converted, game length / optimal DTW).

## Moves-left head on the frozen 8 x 512, DTW labels (2026-12-17)

- DTW database: Ed Gilbert's 2-8 piece DTW (`Training/TableBases/kr_dtw8`, 39.9 GB, 236 files); the Linux driver
  builds it now (egdb_linux README). Checks: CRC of every file ok; 204,596 / 204,596 stored distances of the 705k
  <= 8-piece new.val positions = 1 + the best distance one move later; `Checks/DtwProbe.h` fills in what the files
  do not store (other side to move, captures) by search: 99.6 % of won / lost positions get a distance.
- Labels (`dtw_label`, `TrainingData/dtw/`): train 1.5M positions of the 1B set (<= 8 pieces, side to move without a
  capture, won or lost) + the 10.2M positions after their moves (9.3M with a distance); val 60k from new.val + 409k.
  75 min single-threaded.
- `train_mlh_head.py`: flat-value-head copy on the frozen trunk of `tf8x512_vs_1b_snap/step487535.pt`, 20,000 steps x
  128 positions with all their moves (~40 min each on the 3060 Ti). Validation on all 60k: mae (plies), order of
  sibling pairs, and among the winning moves of 24,027 won positions (>= 2 winning moves): share of fastest-win
  choices / plies lost per move, against the policy's choice (highest prior) and the value head's.

  | run | mae | order | fastest win | plies lost / move | 3 kings v 2 (185): fastest / lost |
  |---|---|---|---|---|---|
  | A plies (Huber) | 4.09 | 0.887 | 79.4 % | 1.13 | 78.4 % / 0.78 |
  | B plies + rank 1 | 9.26 | 0.900 | 81.4 % | 1.06 | 83.8 % / 0.71 |
  | C log(1 + plies) | 4.28 | 0.883 | 78.6 % | 1.24 | 78.9 % / 0.79 |
  | D log + rank 1 | 6.56 | 0.899 | 81.0 % | 1.08 | 81.1 % / 0.78 |
  | policy (highest prior) | | | 80.7 % | 1.16 | 77.3 % / 1.22 |
  | value head (best value) | | | 49.2 % | 6.12 | |

  The ranking loss improves the order (+1.3 points) and the choice, but at weight 1 it spoils the distances
  (mae 4.1 -> 9.3); log target no better than plies. Against the policy alone the gain is small (81.4 vs 80.7 %,
  1.06 vs 1.16 plies per move); in 3 kings v 2 larger (83.8 vs 77.3 %, 0.71 vs 1.22) on few positions.
  Heads in `Networks/mlh_head/`, logs `exp_logs/mlh/`.

## SwiGLU screen (owner, 2026-12-17: "We should try swiglu in training too")

`arch8_swiglu` = the architecture protocol (8 x 256, Muon, 6,000 steps of 2,048, smolgen, flat value head CE x 1)
with `--ffn swiglu` (hidden 672, 8.20M weights vs 8.26M); `--accum 2` (the first try ran out of the 4.8 GB cap at
step 1; same update). Step 6,000 against the two GELU runs (seed 1 / seed 2):

| | new.val value loss | 9+ | regret | top-1 | blunder | 2.5k labels | captures value / regret |
|---|---|---|---|---|---|---|---|
| GELU s1 | 0.007542 | 0.009476 | 16.22 | 0.8974 | 0.0641 | 0.008409 | 0.011432 / 8.45 |
| GELU s2 | 0.007626 | 0.009590 | 16.25 | 0.8971 | 0.0642 | 0.008472 | 0.011664 / 8.63 |
| SwiGLU | **0.007225** | **0.009098** | **15.48** | **0.8993** | **0.0623** | **0.008077** | **0.010698 / 8.25** |

Value loss -4.2..-5.3 %, regret -4.6 % (seed noise 0.2 % / 1.1 %): better on every row. Training speed not
comparable (accum 2: 4,151 vs 9,314 pos/s). Open: confirm at 8 x 512; own CUDA kernels have only the GELU layer;
int8 accuracy of the gated middle activation.

## Gated attention and categorical value head (switches, 2026-12-17)

`train_transformer.py --attn-gate off|head|elem` (Lc0 BT6, Qwen's gated attention 2025): the attention output times
sigmoid(linear(normed block input)) before the projection, one gate per channel (elem: dim x dim + dim weights per
layer, +8 % at 8 x 512) or per head (head: dim x heads). `--value-bins N [--value-sigma 0.75]`: categorical value
head, N logits over equal win-probability buckets on [0, 1], HL-Gauss loss (target = Gaussian of sigma bucket widths
around the label's win probability, integrated over the buckets, renormalised; Imani & White 2018, Farebrother et
al. 2024 "Stop Regressing"); value() returns the logit of the distribution's mean, so metrics and callers are
unchanged. Both default off: same weights and outputs as before for the same seed (checked against the previous
script). Not exported (export_transformer.py refuses; the own back end has neither). CPU checks: target mean =
label probability (0 / 1 labels: 0.0068 / 0.9932, the outer bucket centres); 300-step tiny runs value loss 0.0275
(plain CE) vs 0.0284 (101 buckets), policy CE 1.816 vs 1.785. Screens on the rented 5090 (8 x 256, SwiGLU base,
train12m + cap4m cut): `s256_swiglu`, `s256_gate_head`, `s256_gate_elem`, `s256_bins101`, `s256_l12_ff256`
(12 layers, SwiGLU hidden 256 = the weights of 12 x GELU 1.5x).

## Rented 5090 screens (2026-12-17, logs exp_logs/arch5090/, nets Networks/arch5090/)

Same protocol (6,000 steps of 2,048, Muon, smolgen, flat value head CE, train12m = the first 12.3M positions of the
1B set, captures cut cap4m). Run-to-run caution: the same 8 x 256 SwiGLU run gave regret 15.48 locally and 15.73 here.

| run | params | pos/s | value loss | 9+ | regret | top-1 | 2.5k labels | captures value / regret |
|---|---|---|---|---|---|---|---|---|
| 8x512 GELU | 27.25M | 18,696 | 0.007035 | 0.008898 | 15.08 | 0.9007 | 0.007856 | 0.01065 / 8.07 |
| 8x512 SwiGLU | 26.99M | 18,529 | 0.007044 | 0.008899 | 15.08 | 0.9010 | 0.007895 | 0.01026 / 7.92 |
| 8x512 categorical 101, value weight 0.25 | 27.26M | 18,716 | **0.006638** | **0.008418** | **15.01** | **0.9019** | **0.007548** | 0.01064 / 8.11 |
| 8x512 gate per channel | 29.35M | 17,142 | 0.007036 | 0.008890 | 15.38 | 0.9007 | 0.007940 | 0.01066 / 8.19 |
| 8x256 SwiGLU base | 8.20M | 41,423 | 0.007341 | 0.009250 | 15.73 | 0.8993 | 0.008216 | 0.01098 / 8.40 |
| gate per head | | 39,136 | 0.007237 | 0.009111 | 15.76 | 0.8987 | 0.008125 | 0.01060 / 8.32 |
| gate per channel | | 38,018 | 0.007135 | 0.008984 | 15.24 | 0.9004 | 0.008026 | 0.01044 / 7.99 |
| categorical 101, weight 1 | | 41,123 | 0.006792 | 0.008618 | 16.93 | 0.8961 | 0.007644 | 0.00985 / 9.19 |
| categorical 101, weight 0.5 | | | 0.006640 | 0.008424 | 16.00 | 0.8992 | 0.007540 | 0.00993 / 8.58 |
| categorical 101, weight 0.25 | | 41,100 | 0.006834 | 0.008653 | 15.42 | 0.9005 | 0.007694 | 0.01039 / 8.33 |
| plain head, weight 0.25 (control) | | 41,652 | 0.007865 | 0.009876 | 15.68 | 0.8988 | 0.008705 | 0.01299 / 8.38 |
| 12 layers, SwiGLU hidden 256 | | 33,693 | 0.007250 | 0.009123 | 15.49 | 0.8994 | 0.008073 | 0.01049 / 8.15 |

Conclusions: SwiGLU's local gain (8 x 256: -4.6 % regret) is gone at 8 x 512 -> stay with GELU. Gated attention: a
gain at 256 per channel (with +6 % weights), none at 512 (regret worse, 8 % slower) -> dropped. 12 layers: small
gain, 19 % slower -> no. **Categorical value head (101 buckets, value weight 0.25): value loss -5.6 % at 8 x 512
(-3.9 % against the 2.5k labels), policy even or slightly better, same speed; the control shows the gain is the
buckets', not the lower weight's** -> candidate for the 4B run (owner, 2026-12-17: engine support next). Value weight
not tuned at 512 (0.25 was the best of 1 / 0.5 / 0.25 at 256).

**Engine support for the categorical value head (2026-12-17):** `export_transformer.py` exports such nets
(TorchScript / ONNX: softmax, mean win probability and its logit inside the module, in fp32; `.dht`: header field
"value head" = 2 + 256 x N buckets, last value layer N x 128 + N biases). Own back end: TfWeights reads N (2..128),
the C++ reference and the CUDA output phase compute softmax + mean + logit (one warp per position, up to 4 buckets
per lane in registers). The value output (slot 12) keeps its meaning (a logit), so the search needs no change.
Checks on the 5090 net `Networks/arch5090/arch512_bins101_vw025.pt` (exported as bins512.*): C++ reference vs
PyTorch value max 0.00001; GPU vs reference 0.0023 at batches 1/5/16/37/64 (top move as before); engine
`--policy_dump` (now ends with "v VALUE") on 140 positions vs PyTorch: own fp16 0.0022, own-only build 0.0022,
TensorRT 0.0069, LibTorch (bf16) 0.028, int8 (export_q8.py works unchanged) 0.046. Speed of a batch of 16 equal to
the plain net (1.47 vs 1.46 ms, machine loaded). Plain nets: same GPU outputs with the old and the new kernels,
`.dht` byte-identical. Fixed on the way: the LibTorch back end failed for every smolgen net ("invalid dtype for
bias"): the trace recorded `.to(q.dtype)` as fp32 while the engine runs the module in bf16; now `type_as`. Not
done: the Windows DLL build (same sources; rebuild when a categorical net is embedded).

**Full-board positions in the training (2026-12-17, owner: 10M for the 1B dress rehearsal = the 4B run's share):**
`train_transformer.py --mix FILE [--mix-frac 0.01]` appends --mix-frac x batch rows of a second quiet POL1 file to
every batch (own shuffling loader, the file repeated when used up; lead process only, like the captures; default
off). 0.01 at batch 2,048 = 20 rows = 9.75M over a 1B pass, one use each. File:
`TrainingData/fullboard/mix/full19_10m.samples` (+ `.dhz` for uploads; `make_mix.py` there): a seeded (20261217)
random 25 % of the 39,565,372 labelled full-board positions (quiet + one bad move), 9,893,742, shuffled
(`movegen pshuffle`); 19-24 pieces. Checked: the loader's rows are all 19+; a tiny CPU run with categorical head,
captures and --mix ran through training and validation. For the 4B run: all 40M at the same --mix-frac.

## Second round of 5090 screens: move graph, edge stream, SOAP, targets (2026-12-17/18)

Same protocol as the first round (8 x 512, 6,000 steps of 2,048 on train12m, Muon lr 1e-3 cosine, smolgen, flat
categorical value head 101 / weight 0.25, cap4m captures); new.val value loss / regret at step 6,000; logs
`exp_logs/mg/5090/` (machine clock = UTC). Baselines on this instance: `arch512_bins101_vw025` (seed 1, earlier
instance) 0.006638 / 15.01, `arch512_base_s2` (seed 2) 0.006653 / 14.92 (seed noise ~0.2 % value, ~0.6 % regret).

| run | value | regret | top-1 | captures value / regret | pos/s |
|---|---|---|---|---|---|
| move graph, seed 1 / seed 2 | 0.006576 / 0.006597 | 15.05 / 15.22 | 90.16 / 90.11 % | 0.01025 / 0.01048 | 16.3k / 16.9k |
| SwiGLU 256 + move graph (base 0.006834 / 15.42) | 0.006770 | 15.51 | | 0.01010 | |
| **SOAP** | **0.006460** | **14.55** | 90.30 % | 0.01003 / 7.67 | 14.2k |
| SOAP-Muon | 0.006441 | 14.76 | 90.25 % | 0.00981 / 7.76 | 14.0k |
| label temperature 10 / 40 (training target only) | 0.006708 / 0.006595 | 15.23 / 14.95 | 90.17 / 90.07 % | | |
| value weight 0.5 | 0.006529 | 15.42 | 90.05 % | | |
| move-score head (`--move-value ce`) | 0.006532 | 14.89 | 90.23 % | | 17.2k |

- **Move-graph attention bias** (`--move-graph`, 14 relation channels per square pair, mover's view, zero-init
  Linear(14 -> heads) per layer added to smolgen's bias; channels checked against tf_probe.moves, 0 mismatches):
  value -0.85 % on both seeds, regret +0.3 / +2.0 % -> not for the 4B run (switch kept).
- **Edge stream** (Lc0 PR 2519 / TGT: a 16-wide state per square pair, attention bias per layer, node product,
  triplet step, pair FFN, pair policy term): speed probe at 8 x 512, 1,000 steps each: 20,913 vs 9,740 pos/s (x0.47)
  -> not run, code removed (owner: "not worth it for 2x the cost").
- Label temperature, value weight 0.5, move-score head: no gain for the policy -> dropped (owner). Value residual
  (`--value-residual`) and ReLU^2 (`--ffn relu2`) were built (training side only, export refuses them) and run after
  the long comparison.
- **SOAP / SOAP-Muon** (`train_transformer.py --optimizer soap|soap_muon`, class `SoapMuon`, block matrices only,
  AdamW for the rest as with Muon). SOAP: both eigenbases (G G^T, G^T G, EMA 0.95), Adam (0.95, 0.95, eps 1e-8, bias
  correction) in the rotated basis, bases refreshed every `--soap-freq` (10) steps by one QR power step with the
  second moments permuted; checked: with the bases frozen at the identity it equals torch Adam (2e-7). SOAP-Muon
  (nanogpt_optimizer.py of github.com/nikhilvyas/SOAP_Muon): basis on the smaller side, Adam there, Newton-Schulz,
  elementwise sqrt, update scaled to RMS 0.2 (our Muon's matching) without the bias-correction factor.
- **Long comparison** (18,000 steps on train37m = the first 36.9M positions of the 1B set, one pass, same recipe):

  | step | Muon value / regret | SOAP value / regret |
  |---|---|---|
  | 6,000 | 0.007636 / 16.64 | 0.007222 / 16.69 |
  | 12,000 | 0.005794 / 13.32 | 0.005619 / 12.94 |
  | 18,000 | 0.005214 / 12.22 | **0.005068 / 11.92** (-2.8 % / -2.4 %) |

  At 18,000: 2.5k labels 0.006248 -> 0.006072, 50k labels 0.008622 -> 0.008400 (-2.6 %), top-1 91.21 -> 91.29 %,
  captures 0.00772 / 6.33 -> 0.00711 / 6.08; speed 16,972 -> 13,877 pos/s (-18 %, peak memory 10.7 -> 11.6 GB).
  The gain did not shrink from 12M to 37M positions. **Owner (2026-12-18): SOAP is the default optimizer**
  (`--optimizer soap`). Further long runs: value residual (6k screen) 0.006570 / 15.18 and ReLU^2 (stopped at step
  ~4,500, level or behind the baseline) dropped; lr 2e-3 with bases every 20 steps stopped by the owner at step
  ~2,500 (0.010987 / 24.05 at step 2,000 vs 0.010176 / 22.10: behind, as 2e-3 was with Muon); lr stays 1e-3.
  **Bases every 20 steps** (`long_soap_f20`, lr 1e-3, otherwise = long_soap), at 18,000: value 0.005065 (0.005068),
  regret 11.76 (11.92), 2.5k labels 0.006057 (0.006072), 50k labels 0.008427 (0.008400), captures 0.00716 / 6.04
  (0.00711 / 6.08), 15,243 pos/s (13,877; Muon 16,972) -> **`--soap-freq` default 20** (2026-12-18). The owner's
  rehearsal plan (2026-12-18): 2 passes over the first 1B relabelled positions (~$22-25).

## Slim weights for the MCTS / policy DLLs (2026-12-18)

`Training/scripts/slim_dht.py NAME.dht OUT.dht` leaves out the fp16 values of the four big products per block (header
field 12 + 256); such a file works only with its NAME.q8 and int8 products (loader, GPU set-up and PolicyNet refuse
it otherwise; the GPU buffers of those products are zero-filled, the int8 path never reads them; the CPU reference
uses the int8 operands; CMake refuses a slim net with DH_MCTS_INT8=OFF). tf8x512_final: 54.5 MB -> 4.2 MB + 25.7 MB
q8. Checked: policy dump of 500 positions bit-identical slim vs full (both int8); refused with --q8 0; both DLLs
pass the self-check in the harness ("int8 products exact"). `DarkHorse-MCTS-0.1.dll` 82.6 -> 32.4 MB,
`DarkHorse-Policy-0.1.dll` (now int8) 56.9 -> 32.4 MB, copied to C:\Users\leagu\DarkHorse (the CheckerBoard engines
folder under Program Files needs administrator rights: the owner copies them). Pure-policy match int8 (slim) vs
fp16, 4,004 games, mixed_40_100, TB adjudication: **+2.3 +- 3.1** (W-L-D 1145-1118-1741). Further compression of the
weights: zstd / xz -13 % (the int8 bytes have 7.06 bits of entropy) -> not done (owner agreed).

## Policy labels: 1B set vs the relabelling (2026-12-18)

Owner's question: how much better are the relabelling's child-move labels than the 1B set's? The first 40,000 records
of new.val with >= 2 moves (1B set: November engine, no database), relabelled with the run's settings (2.5k per move,
`--label_finish 300 --children_no_root`, 9-piece database, relabel4b/bin engine) and with deep labels (20x = 50k
nodes per move, `--label_finish 300`, same database); relabelling paused 8 min. Files:
`experiments/2026-12-18/polcheck/` (polcheck.py, run.sh, report.txt). Against the deep labels (root mse = position
value; regret / top-1 / blunder of the label's best move, soft KL at T=20):

| band (positions) | move mse e-3 old -> new | regret old -> new | top-1 | soft KL | root mse e-3 |
|---|---|---|---|---|---|
| 10+ pieces (24,551) | 4.76 -> 2.69 (-43 %) | 6.23 -> 3.72 (-40 %) | 94.7 -> 96.1 % | 0.745 -> 0.468 | 7.57 -> 3.69 |
| 10-12 (13,879) | 4.12 -> 2.03 | 4.36 -> 2.48 | 96.4 -> 97.5 % | 0.645 -> 0.381 | 6.26 -> 2.74 |
| 13-16 (8,072) | 5.17 -> 3.22 | 7.72 -> 4.79 | 93.4 -> 95.1 % | 0.858 -> 0.568 | 8.70 -> 4.54 |
| 17-18 (1,900) | 6.55 -> 4.43 | 11.65 -> 5.99 | 90.2 -> 92.6 % | 0.835 -> 0.578 | 10.09 -> 6.12 |
| 19+ (700) | 7.81 -> 4.94 | 11.35 -> 9.91 (+-1.9) | 87.8 -> 90.3 % | 1.165 -> 0.739 | 13.60 -> 6.18 |
| <= 9 (15,449, database) | 1.85 -> 0.005 | 0.90 -> 0.02 | 99.8 -> 100 % | 0.296 -> 0.002 | 2.80 -> 0.002 |

The reference is today's engine (as the new labels): flatters them somewhat (the database band is exact). The 4B
relabelling's policy labels are ~40 % closer to deep labels than the 1B set's on 10+ pieces, about as much as the
value labels gained (-34 % in the November-vs-today value comparison, root mse here -51 %).

## Local screens: QK-Norm, board mixing, Softpick (2026-12-18)

After a web search for new ideas (Chessformer's "Geometric Attention Bias" = our smolgen; "Most Transformer
Modifications Still Do Not Transfer at 1-3B": QK-Norm / Softpick / HybridNorm / sandwich norm / ReLU^2 positive,
hyper-connections / sigmoid attention / LayerScale / differential attention negative; Canon layers): three switches
in `train_transformer.py` (training side only, export refuses them; default net bit-identical, checked on the CPU):
`--qk-norm` (RMSNorm of queries and keys per head, one gain per head channel shared by the heads),
`--canon a|c|ac` (BoardMix: x + w0 x + sum_d w_d x[diagonal neighbour d], zero start = identity, before the attention
(a) / the feed-forward layer (c); weights one flat vector -> AdamW), `--softpick` (relu(e^s - 1) / sum |e^s - 1|,
fp32, unfused attention). Local screens 8 x 256, SOAP, 6,000 steps of 2,048 on 12.3M positions of train37m, full
capture file, accum 4 (`exp_logs/mg/local_screens_qk.sh`, logs `s256_*.log`): baseline 0.007030 / 15.96 (2.5k labels
0.007908, 50k 0.010426), **QK-Norm 0.007034 / 15.97** (2.5k 0.007901, 50k 0.010367), training 6 % slower (5,771 vs
6,158 pos/s). **Owner (2026-12-18): QK-Norm goes into the recipe (rehearsal and 4B run) although level: "having the 4B
run blow up is just too costly"** (stability insurance). Engine support (MCTS kernels, CPU reference, int8, export,
DLL) needed before a QK-Norm net can play.
- **5090 screens (8 x 512, same day evening; base = SOAP bases every 20 steps + categorical 101 / 0.25 + QK-Norm,
  6,000 steps on the first 12.3M of train37m, PyTorch 2.14; logs `exp_logs/mg/5090/r512_*`):** base 0.006528 / 15.03
  (2.5k 0.007422, 50k 0.009916, captures 0.01051 / 8.00, 13,254 pos/s). Board mixing a + c: -0.7 % / -1.6 % (50k -0.9 %,
  captures -2.4 % / -1.9 %), -15 % speed; a only: -0.6 % / -0.2 %, -9 %; **c only (before the FFN): -1.1 % / -1.6 %
  (2.5k -0.9 %, 50k -1.1 %, captures -2.6 % / -0.2 %), -5 % speed, ahead from step 3,000 on**; Softpick +1.4 % / +0.8 %
  (behind from step 2,000; at 8 x 256 it had gained) -> dropped. The faster board-mixing formulations (shifts on the
  8 x 4 grid without lookups; per-channel 32 x 32 matrices) are exact but not faster: the cost is the extra memory
  pass, a fused LayerNorm + mixing kernel would remove most of it. **Owner (2026-12-18): board mixing before the FFN
  (`--canon c`) goes into the recipe** (combined test, rehearsal, 4B run). The MCTS engine needs it (and QK-Norm)
  before the rehearsal net can play. The slower start of the base comes from refreshing the bases every 20 steps
  (control with every 10: value 0.0143 instead of 0.0183 at step 1,000).
- **QK-Norm dropped again (owner, 2026-12-18 evening).** Controls on the same 5090 (8 x 512, SOAP bases every 10
  steps, otherwise the screen base): with QK-Norm 0.006561 / 15.04 (2.5k 0.007475, 50k 0.009932, captures 0.01067 /
  7.98), **without 0.006376 / 14.69** (2.5k 0.007310, 50k 0.009797, captures 0.01017 / 7.97): QK-Norm costs -2.8 %
  value / -2.3 % regret at 8 x 512 (level at 8 x 256), ahead at every checkpoint without it; no speed difference
  (12,910 vs 12,944 pos/s; the machine with PyTorch 2.14 is slower than the earlier one for all runs). Bases every
  20 steps: level at the end (0.006528 / 15.03 with QK-Norm vs 0.006561 / 15.04 every 10), only the start is slower:
  stays the default. The new recipe = SOAP (bases every 20) + categorical head 101 / 0.25 + board mixing before the
  FFN (`--canon c`), no QK-Norm.

## Idea for the MCTS engine: the categorical value head's spread as uncertainty (owner, 2026-12-18)

To try after the rehearsal net plays (not before). The categorical value head (`--value-bins 101`) outputs a
distribution over the win probability, not one number; its spread (standard deviation, or entropy) is a measure
of how sure the net is about a position, available at no cost (no extra head, no training change).
Use in the search, after KataGo's "uncertainty-weighted MCTS playouts" (KataGoMethods.md): a leaf's value enters
its ancestors' averages with a weight that falls with its uncertainty (KataGo: roughly 1 / predicted squared
error, capped), so confident evaluations count more and the search spends visits where the net is unsure. Possible
second use: scale cPUCT by the node's value spread (KataGo's dynamic variance-scaled cPUCT). KataGo's figures are for
both together: v1.9.0 "about 75 Elo stronger" than the previous release, "about 50" against a tuned previous cPUCT,
"about 25" from tuning a constant cPUCT on the latest nets.
Difference to KataGo: KataGo trains a separate head on its own short-term squared error (against later MCTS values,
stop-gradient); our spread comes from the HL-Gauss target (fixed sigma 0.75 buckets) plus the net's doubt about the
label, so whether it tracks the real error must be checked first. Offline check (cheap): on the label-check
positions, correlation of the spread with |net value - 50k label| and with |net - 2.5k label|, by piece band; the
NNUE error study (2026-12-09) found the error predictable overall (R^2 0.42-0.49), mostly from simple features, and
weakly within |eval| < 100: compare the spread against those proxies. Then the engine switch (default off) and
matches at equal evaluations. If the spread is weak, a small error head on the frozen trunk (as the moves-left head)
is the KataGo route.
- **Combined test (owner, 2026-12-18 evening; 5090, 8 x 512, 18,000 steps on train37m, same seed and schedule;
  logs `exp_logs/mg/5090/comb_*`).** Old recipe (tf8x512_final: Muon, flat scalar value head CE x 1) against the new
  (SOAP bases every 20, categorical 101 / 0.25, board mixing before the FFN); long_soap_f20 (earlier instance, same
  recipe without board mixing) beside it:

  | after 18,000 steps | old recipe | new recipe | new vs old | long_soap_f20 | new vs f20 |
  |---|---|---|---|---|---|
  | value (new.val) | 0.005601 | **0.005007** | -10.6 % | 0.005065 | -1.1 % |
  | regret | 12.22 | **11.68** | -4.4 % | 11.76 | -0.7 % |
  | top-1 | 91.11 % | 91.37 % | | 91.31 % | |
  | 2.5k labels | 0.006549 | 0.006049 | -7.6 % | 0.006057 | -0.1 % |
  | 50k labels | 0.008951 | 0.008444 | -5.7 % | 0.008427 | +0.2 % |
  | captures value / regret | 0.007882 / 6.28 | 0.007134 / 5.87 | -9.5 % / -6.5 % | 0.007155 / 6.04 | -0.3 % / -2.8 % |
  | pos/s | 15,725 | 13,113 | -17 % | 15,243 (other machine) | |

  The gains of SOAP and the categorical head stack (Muon + categorical alone: value -6.9 %, regret level; SOAP on top:
  -9.6 % / -3.8 %). Board mixing over the full run: value -1.1 % on new.val, regret -0.7 % (seed noise ~0.5 %),
  label-check sets level, capture regret -2.8 %; in the 6,000-step screen -1.1 % / -1.6 % for -5 % speed.
  The value-label difference (50k minus 2.5k loss, ~0.0024) is the same for all three: the gain is all in imitating
  the labels better.
- **Auxiliary soft policy head (KataGo, owner, 2026-12-18 evening): dropped, code removed.** Switch `--soft-policy
  T,W` = a second from-to head trained on the policy target to the power 1/T (softmax(score / (T x 20))) with weight W;
  6,000-step screens on the 5090 against the new recipe (`s512_recipe`: 0.006486 / 14.76; logs `exp_logs/mg/5090b/`):
  KataGo's T 4, W 8 at steps 1,000 / 2,000 / 3,000: value +7.0 / +18.5 / +14.8 %, regret -2.4 / +3.3 / +2.4 %; T 2, W 1:
  value +7.8 / +3.5 %, regret -1.1 / +3.1 % (both stopped by the owner). Likely why: our targets are already soft
  (scores at T 20 from a search of every move), KataGo's are sharp visit counts; flattening ours further adds
  little information and takes capacity from the value head. Patch kept in the session scratchpad only.
- **Grill (Lc0 Discord, 2026-12-17):** never identified (the linked PR does not mention it) and not tested. Best
  guess: Grill et al. 2020, "Monte-Carlo Tree Search as Regularized Policy Optimization" (policy target
  lambda prior(a) / (alpha - Q(a)) from the search values instead of visit counts).
- **Batch size (owner, 2026-12-18 late; question: several GPUs = larger batch):** new recipe at equal positions
  (12.3M) against `s512_recipe` (batch 2,048, lr 1e-3: 0.006486 / 14.76): batch 4,096, lr 1.414e-3 (3,000 steps):
  **0.006737 / 15.31 (+3.9 % / +3.7 %)**, gap closing over the run (regret +11.3, +8.7, +6.3, +4.7, +3.3, +3.7 % at
  2 / 4 / 6 / 8 / 10 / 12M positions), throughput only +4 % (15,027 vs 14,417 pos/s; 24 GB peak). Batch 8,192 (2 x 4,096
  accumulated) stopped at the start. Short runs overstate the cost of a large batch (fewer steps, critical batch size
  grows as the loss falls); not measured on a long run. **Owner: training stays on single GPUs, batch 2,048.**
- **Rehearsal smoke test (5090, 2026-12-18 late; log `exp_logs/mg/5090b/smoke_reh.log`):** the rehearsal's options on
  a 2-layer net over two relabelled chunks (data.c1/c2.dhz, 20M positions): packed chunks unpacked one ahead with
  movegen (31 s / 98 s, ready long before needed; a chunk lasts ~12 min at 8 x 512), chunk boundary crossed, `--mix`
  (new.val as a stand-in, 20 rows per batch), `--avg` (EMA and SWA validated on every set; ema.pt / swa.pt / last.pt
  written). End of a cosine run: trained weights best (0.008976 / 20.92; EMA 0.009021 / 21.00, SWA from step 4,880
  0.009214 / 21.29); EMA led by ~5 % mid-run. **To fix before the rehearsal:** at the end of the last pass the reader
  unpacks chunk 1 again for a pass that never comes (213 s of an idle GPU). **Speed of the small net:** the 2-layer net ran at
  17.4-18.3k pos/s with the GPU at 27 % and ~18.6 cores busy (train37m directly: 18.9-19.9k). Not the data path:
  measured alone (2026-12-19, local, relabelling paused) the quiet loader gives 1,383 batches of 2,048 per s
  (2.8M pos/s; 3.1 ms CPU per batch), the capture batches 1,035 per s (10.2 ms CPU each, own thread), the mix loader
  1,651 per s, i.e. < 3 ms per step against ~107 ms per step of the small net. The ~75 ms per step that the GPU
  waits for is the main thread's own work per step (Python + kernel launches of the step, the expansion of the
  compact batches, SOAP's per-matrix updates; ~18 busy cores are mostly PyTorch's CPU threads), which overlaps
  with the GPU's work in the 8 x 512 (~120-150 ms per step, GPU at 97 % in every screen). Margin for the 8 x 512:
  ~1.5x; a machine with a much slower CPU could make it the limit: check GPU use in the first minutes.

## Rehearsal: scripts (2026-12-19)

`scripts/rehearsal/`: `upload_rehearsal.sh PORT HOST` (at home: code, the Python packages the image lacks copied
from the home venv, the loader wheel, movegen, the data except the chunks, all md5-checked), `push_chunks.sh PORT HOST
[LAST=100]` (at home: rsyncs relabel4b/out/data.c1..100.dhz every 10 min until all are there, one file at a time in
numeric order (2026-12-20: one rsync over all files sends them sorted by name, c1, c10..c19, c2, ..., which at ~3 MB/s
would have starved the training at the start); rsync renames complete files, so --chunk-wait only sees whole chunks), `run_rehearsal.sh` (on the machine, in tmux): the recipe (8 x 512,
smolgen, categorical 101 / 0.25, board mixing before the FFN, SOAP every 20 steps, lr 1e-3 cosine over both passes,
warmup 2 %, batch 2,048, --avg, max-autotune; env COMPILE=default if that fails), chunks 1-100 with --chunk-wait and
--chunk-reshuffle (new random order in pass 2), full19_10m at 1 %, cap.train at 5.9 %, validation every 2,400 steps;
four parts through spot_train.sh (each resumes by itself): pass 1 (--stop-after one pass) -> pass1.pt snapshot -> decay
branch `reh8x512_p1decay` from it (wsd, linear from the cosine's rate at that step to 1 % over 24,400 steps = 5 % of a
pass, on pass-2 data) -> pass 2 of the main run. Tested end to end on four tiny chunks (two packed) with a tiny net on
the CPU: pass 1 in file order, pass 2 in another order, the branch and pass 2 resume in the right chunk, learning rate
continuous at the branch point (5.32e-4 at the last step of pass 1, 5.14e-4 at the branch's first) and at 1 % at the
ends; finished parts are skipped on a restart.
Chunk reader fixes (Experimental.ChunkedPolicyDataSet): `limit(batches)` (set by the trainer to its last step) = no
chunk unpacked past the end; the few batches the trainer asks for past its last step come from the chunk already
open (a first version that blocked there hung the run at the end of pass 1, caught by the test); `--chunk-reshuffle`.

## Fused LayerNorm + board mixing (2026-12-19)

`Training/fused_mix.py`: LayerNorm + BoardMix (`--canon`) as one Triton op (torch.library triton_op with its autograd
formula, so torch.compile keeps it in the compiled step, also under max-autotune / CUDA graphs: no graph break). One
forward kernel (statistics, then the normalised neighbours computed in place: the normalised tensor never goes through
memory on its own) and one backward kernel (4 positions per program, two passes per position: LayerNorm row sums,
then dh and the weight-gradient partial sums). Used automatically on the GPU when `--canon` is on; `--no-fused-mix` =
the plain PyTorch steps; the run's header line says "board mixing c (fused)". Neighbour tables are non-persistent
module buffers (checkpoints unchanged). Checks: output and all gradients vs the PyTorch formulation within fp32
rounding (~2e-7 relative); whole 4-layer model (canon ac) output 7e-7, gradients <= 4e-5 relative; a compiled
max-autotune training run on chunks works. Speed (3060 Ti, partly busy): the op alone at batch 2,048 forward +
backward ~4.3-5.5 ms against ~9-10 ms for the compiled PyTorch steps (per layer); in a training step at batch 512
(8 x 512) the mixing cost fell from +8.7 % to +5.2 % against no mixing. Expected on the 5090: the measured +5 % of
board mixing to roughly +2-3 %.

## To check in the rehearsal: proven database scores in the policy targets (owner, 2026-12-19)

The relabelled data scores proven database results as +-10,2xx (the 9-piece database in every 2.5k search proves
wins / losses even from 10-16 pieces): 33 % of the positions have such a best move (1B set: 1.5 %), 38 % of all
move scores are such values (relabel4b val vs new.val; by band, positions with any such score: <= 9 pieces 95 %,
10-12 80 %, 13-16 38 %, 17+ 7 %). The NNUE policy net trained on this data (pft_r740f19, and a 128-output control
without captures alike) was clearly worse in its first choice than the old run at the same epoch (deep-label regret
32.0-32.5 vs 27.2 after epoch 1) while its CE was better: the soft target softmax(score / 20) separates moves by
database details the net cannot see. Test running: `train_policy.py --score-clamp 500` (NNUE trainer only).
**Owner: check the rehearsal transformer for the same pattern** (its first evaluations against the deep sets
`TrainingData/polcheck/deep40k.pol1` / `deep40k_rv.pol1`: CE better but regret / top-1 worse than expected); a clamp
of its targets would be a separate decision (owner).

**Result (2026-12-19 afternoon): the clamp helps the transformer too; default now.** Two screens with the rehearsal
recipe at 8 x 256 (SOAP, categorical value head, board mixing c), 20M relabelled positions (chunks 1-2), batch 1,024,
judged on deep40k (50k-node labels), only difference the policy target: unclamped vs `--policy-clamp 500`. Regret
28.40 / 22.97 / 20.21 / 18.35 / **17.85** vs 26.67 / 21.03 / 19.05 / 16.87 / **16.31** at steps 4k / 8k / 12k / 16k /
end (-8.6 % at the end); top-1 (+-10) 93.47 % vs 93.75 %, blunder 4.67 % vs 4.40 %, value loss 0.011035 vs 0.010970
(equal). Policy CE on deep40k is higher with the clamp (1.405 vs 1.532): the validation targets keep the +-10,000 gaps.
The database results are scored 10000 - ply + (300 - MLH estimate) (GameLogic.cpp, also with --no_mlh in the search's
database cutoff): the order among proven wins is the MLH net's guess, and the size of the gap is arbitrary (owner: chosen
only to exceed any eval). **Owner: the clamp is the default** (`train_transformer.py --policy-clamp 500`, NNUE
`train_policy.py --score-clamp 500`; 0 = off); the rehearsal script passes it explicitly. Not tested: proven results at
one fixed value without the MLH part.
Reference for the rehearsal (2026-12-19): the old final 8 x 512 (`Networks/tf8x512_vs_1b_snap/step487535.pt`, one pass
over the 1B set, November labels) on the deep sets (scratchpad tf_deep_eval.py = make_loader + evaluate): deep40k
regret 8.35, top-1 (+-10) 95.8 %, blunder 2.5 %, policy CE 1.440, value loss 0.00762 (9+ 0.00930); deep40k_rv regret
7.69, top-1 95.6 %, blunder 2.6 %, value loss 0.00694. Embedded NNUE policy net: deep40k 25.09 / rv 23.52.

**Rehearsal schedule: WSD, open-ended, 3 passes (owner, 2026-12-19 evening).** Replaces "cosine over 2 passes": the
main run warms up over 6 % of a pass and stays at lr 1e-3; after pass 3 one decay branch (`reh8x512_b3`, linear to
1 % over 15 % of the steps so far = 0.45 passes, ~9 h) gives the finished net. **Changed during the run (owner, 2026-12-20
~09:40): 20 % of the steps so far (292,675 steps, 0.6 passes) with the 1-sqrt shape** (Hägele et al.: 1-sqrt beats
linear; 10-20 % already matches cosine); applied by a clean restart (SIGTERM = checkpoint at step 223,200, resumed). Owner: no branches after every pass
(too costly); the point is the option to train on later: `BRANCH_AT=5 run_rehearsal.sh` continues the main run from
pass 3 to 5 and decays a new branch. SWA off (`--swa-start 1.0`, no fixed end), EMA kept. Tested on tiny data (CPU):
main to pass 3 -> branch b3 from step 132; extension BRANCH_AT=5 resumed the main run at step 132 in the right chunk,
branch b5 from step 220. Start planned for Sunday 2026-12-20 morning (chunk 100 ~Sunday night at full relabelling
speed). Why WSD: cosine was 1-2 % better in the 18k-step 5090 test, but WSD lets the owner decide on more passes
later instead of paying for them upfront; long-run literature (Haegele et al. 2024) finds the gap closes.
Local passes test (8 x 256, rehearsal recipe, policy clamp, same 20M positions = chunks 1-2, deep40k): 3 passes
(cosine) regret 14.95 / top-1 94.14 % / blunder 4.06 % / value loss 0.00991 against 1 pass 16.31 / 93.75 % / 4.40 % /
0.01097 (-8.3 % regret, -9.6 % value loss), no sign of overfitting at 2.4 positions per weight per pass. The planned
1/2/4/8-pass WSD branch experiment and the 60M fresh-data comparison were cancelled (owner: CPU for the relabelling).

## Board mixing in the MCTS engine (2026-12-19)

The rehearsal net trains with `--canon c` (board mixing after each block's second layer norm, before the
feed-forward layer: y + w0 y + sum_d w_d y[diagonal neighbour d], weights [5, dim]); the engine now runs such nets:
- Format: `.dht` header word 1 = 1 + 256 (old engines refuse the file), the mixing weights [5, dim] (fp16) follow
  each block's n2.bias. `export_transformer.py` writes them (TorchScript / ONNX: neighbours as a 0 / 1 matrix
  product, because LibTorch's `module.to(bf16)` also converts an index buffer); `--canon a`, `--qk-norm`,
  `--softpick` are still refused. `slim_dht.py` keeps the mixing weights. `export_q8.py` needed no change (its FF1
  site sees the mixed input).
- Engine: TfWeights reads the weights (`mix_ffn`), TfRef mixes after the norm, CUDA: op type OP_LN_MIX (one
  position per block, the 32 norms in shared memory in fp32 up to dim 768, wider rows recompute the neighbours'
  norms in the warp); float and int8 paths.
- Checks (test net `tfc_c500`, 8 x 256): C++ reference vs PyTorch max logit difference 0.00001 (512 positions,
  0 top moves differ); GPU vs reference 0.013 (fp16 level, batches 1 / 5 / 16 / 37 / 64 identical); int8: C++ vs
  PyTorch's int8 simulation differs in 14 of 256 top moves, as for the old 8 x 512; LibTorch, TensorRT and own back
  end agree (30 / 30 top moves). 8 x 512 with random mixing weights: GPU vs reference 0.024, 0 of 256.
- Cost (8 x 512, int8, 3060 Ti): +60 us per batch of 16 (+5.5 %), +20 us at 64 (+0.5 %); nets without mixing
  unchanged. Pitfall: the first shared-memory version kept the norm weights in registers (~100 per thread); with it
  in the kernel's call graph ptxas spilled in phase_gemm / phase_gemm_q and EVERY evaluation got ~15-17 % slower,
  also for nets without mixing (`ptxas -v` on the PTX shows the spills: phase_gemm 0 -> 748 bytes spill loads).
  Check new phases that way (ptxas is in the venv: nvidia/cuda_nvcc/bin/ptxas).
- CheckerBoard DLL: same code; needs only a rebuild with the new net's .dht.

Rehearsal check (2026-12-20, owner): EMA at step 249,600 (0.51 of pass 1, lr 1e-3 constant) as a pure policy player
(`--evals 1 --policy_cache 0`, back end own, same engine build for both) vs the old final 8 x 512: **-78.6 +- 7.0**
(4,002 games, W-L-D 637-1529-1836, penta [203 774 760 236 27], mixed_40_100, 8-piece TB adjudication; log
`exp_logs/mcts_policy1eval_reh249600_vs_final_4000.log`, net `Networks/mcts/reh/reh_ema.*`). Deep sets at step 240,000
(EMA / old): 19+ (200k labels) regret 40.1 / 40.0, deep40k 17+ 29.1 / 23.3, 13-16 (200k) 16.3 / 11.6.
Value only (same nets and set-up; MCTS engine `--value_greedy 1` = every root move evaluated once by the value head,
captures resolved, database, the best by value played; new test switch, default off): **-30.7 +- 6.5** (4,002 games,
W-L-D 877-1229-1896, penta [113 543 966 339 39]; log `exp_logs/mcts_valueonly_reh249600_vs_final_4000.log`). The
value head is much closer to the old final net than the policy (-78.6), as the deep labels say (deep40k value loss
3 % behind at step 216,000).
Value only again at step 384,000 (0.79 of pass 1): **-28.1 +- 6.6** (4,002 games, W-L-D 902-1225-1875, penta
[103 565 936 346 51]; log `exp_logs/mcts_valueonly_reh384000_vs_final_4000.log`): no measurable change from step
249,600 (-30.7 +- 6.5) at constant learning rate.
Decay test (2026-12-20, owner; `scripts/rehearsal/decay_test.sh`, branch `reh8x512_dtest`: from the main run's step
458,400, 1-sqrt to 1 % over 91,680 steps = 20 % of the steps so far, on chunks 1-95 again, next to the main run while
it waited for chunks; validation in batches of 512 (`--eval-batch-size`, new, same positions) after two out-of-memory
crashes beside the main run). Main EMA at 458,400 -> decayed trained weights at 549,600: new.val value 0.004410 ->
0.003913 (-11.3 %), regret 8.785 -> 8.243 (-6.2 %), 50k labels 0.008457 -> 0.007776 (-8.1 %), captures regret 3.38 ->
3.02. Deep sets (`scripts/rehearsal/deep_check.py`, results on the page), decayed vs old final: regret deep40k 8.63 /
8.35, deep40k_rv 7.62 / 7.69, 19+ 38.0 / 40.0, 13-16 13.5 / 11.6; value loss 7-11 % lower on all four. new.val's
regret favours the old net (its own November labels). Value only vs the old final (match tool renamed `Train-light`
so the throttle does not freeze the relabelling): **+0.1 +- 6.5** (4,002 games, W-L-D 1054-1053-1895, penta
[59 470 957 441 74]; log `exp_logs/mcts_valueonly_dtestfinal_vs_final_4000.log`): level, although its value loss is
7-11 % lower on the deep sets.
Value-only regret (`scripts/rehearsal/value_regret.py`: every move's resulting position judged by the value head,
scored against the set's labels), decayed test net vs old final: deep40k 8.46 vs 9.94 (policy 8.60 vs 8.38), 13-16
11.8 vs 14.7, 19+ 42.8 vs 43.3: the better value head does pick better moves, except on full boards. MCTS match at 800
evaluations per move (mixed_40_100, TB adjudication, `Train-light`): stopped by the owner at **+3.3 +- 13.0** (210 games,
W-L-D 34-32-144, penta [0 7 89 9 0]; log `exp_logs/mcts_e800_dtestfinal_vs_final.log`).
**End of the rehearsal and the relabelling (owner, 2026-12-20 ~22:15):** the main run was stopped at step 478,000 (pass 1
done up to chunk 98, constant lr) and the relabelling after chunk 99 (autostart removed; resumable at chunk 100 with
`local_run.sh start`); the 8 x 512 is judged to be near its limit. Final net = the decay test's trained weights (step
549,600; exports `Networks/mcts/reh/reh_dtest_final.*`). All checkpoints (main + decay test, last.pt with optimiser
state and ema.pt) in `Networks/reh8x512_final_ckpt/{main,dtest}`.
Default MCTS net (owner, 2026-12-20): `Networks/mcts/default.pt` -> `reh/reh_dtest_final.pt` (the decayed rehearsal net; was tf8x512_s102000). The CheckerBoard DLL still embeds tf8x512_final.
CheckerBoard DLLs of both nets (owner, 2026-12-20): `DarkHorse-MCTS-0.2.dll` (reh_dtest_final, engine name
"DarkHorse-MCTS v0.2") and `DarkHorse-MCTS-0.2-old.dll` (tf8x512_final, "v0.2-old"), same code, int8 + slim
weights, 32.6 MB each; CMake option `-DDH_MCTS_VERSION=X` (new) names file and engine. Built in
`C:\Users\leagu\dh_build\mcts` (build_old.bat / build_new.bat; outside %TEMP%, whose clean-up had again removed
most CheckerEngineX sources of the old copy). Harness (5 s analysis, start position): both pass the self-check
(int8 products exact), 11-15 22-18 ...; new 12.5-13.4k evaluations/s, old 13.6-14.4k (board mixing ~7 %).
Copied to C:\Users\leagu\DarkHorse (the owner copies them to CheckerBoard's engines folder).
cpuct 1.25 vs 1.5 with reh_dtest_final (100 ms, one game at a time, mixed_40_100, TB search + adjudication): stopped by the owner at +8.9 +- 15.1 (196 games, W-L-D 35-30-131); the 2.0 vs 1.5 match was not run. Default stays 1.5.

Policy player with databases (2026-12-22, owner; both sides the same databases, NO adjudication, games played out,
mixed_40_100, `--evals 1 --policy_cache 0`, logs + scripts `exp_logs/policy_db/`):
- NNUE policy player, 1,000 won positions (3-8 pieces) against the longest defence: won 14.1 % without a database (71 %
  repetition draws), 14.2 % WLD, 100 % WLD + MTC (43 plies longer than the shortest win), 100 % WLD + DTW.
- reh_dtest_final vs depth 1, 2,004 games each: no database -72.3 +- 8.0, WLD -81.0 +- 7.3, WLD + DTW -5.5 +- 9.9,
  WLD + MTC (10 pieces) +6.9 +- 10.0; vs depth 2: none -122.4 +- 8.1, WLD -115.1 +- 7.5 (rest stopped by the owner).
- **As a policy player reh_dtest_final is ~50 Elo weaker than tf8x512_final**: directly -53.9 +- 12.4 (1,074 games, stopped).
- Ladder of tf8x512_final with WLD + DTW, 4,000 games each:
  depth 1: games 4004   W-L-D 1472-846-1686  penta [57 315 777 647 204]  Elo +54.8 +- 7.4
  depth 2: games 4004   W-L-D 1049-1172-1783  penta [124 497 830 478 72]  Elo -10.7 +- 7.1
  depth 3: games 4004   W-L-D 637-1561-1806  penta [212 779 753 233 24]  Elo -81.5 +- 7.0
  depth 4: games 4004   W-L-D 437-1783-1784  penta [286 937 622 144 11]  Elo -121.4 +- 7.1
