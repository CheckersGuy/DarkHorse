# DarkHorse: project context (as of 2026-11-25)

DarkHorse is an English checkers (8x8) engine: alpha-beta search with Lazy SMP,
NNUE-style nets (value net, policy net for move ordering/LMR/LMP, moves-left net
"MLH"), tablebases on Windows. The current work is a stronger engine through better
training data and nets. Detailed history, SPRT results and all decisions:
`Training/notes/session_notes.md`.

## Working rules (from the repo owner)

- Commit messages / PR texts: only the change description. No co-author, session or
  tool attribution lines, no mention of AI tools. Commit only when asked; the owner
  pushes.
- Report long jobs (rescoring, training, SPRT, SPSA, generation) only at their start
  and end, no intermediate progress unless asked.
- Every new net that gets embedded needs its neuron permutation computed and embedded
  too (`Training/scripts/compute_permutation.py`; check bench is bit-exact).
- The engine embeds the nets COMPRESSED (`<net>.dhn` next to `<net>.quant`, INCBIN in
  main.cpp + CheckerBoard.cpp): pack a new net with `cmake-build-debug/NetPack pack
  NET.quant L1 L2 L3 OUT NB [RES RD] NET.dhn` (e.g. residual value net `2048 32 32 1 128 8 4`,
  policy `1024 32 32 128 128`, MLH `128 32 32 1 128`; plain value nets before 2026-12-06
  `2048 32 32 1 128`); it verifies the round trip, and the
  engine checks size + checksum at startup. Codec: `NetPack.h` (static rANS per
  tensor, ~105 ms single-threaded decode for all three nets, 15.75 MB -> 9.50 MB).
- Do not kill the owner's own processes. Use they/them for the owner.
- New search features: behind a switch/parameter (default off, bench bit-exact), SPRT
  20 ms `mixed_40_100.book` `--sprt 0 2` (since 2026-12-07, owner; before `0 3`); H0 -> remove completely,
  H1 -> default. Why [0, 2]: gains are now +1..3 Elo; P(H1) at a true +2 is 95 % (73 % with [0, 3]), at
  +1 50 % (27 %), false H1 at 0 still 5 %; ~2.25x the games, cheap with tablebase adjudication
  (6,785 games in 8 min). Control page, sprt.sh and the after-training SPRT use it by default.
  Book (since 2026-11-30, owner; default for SPRT and SPSA): `mixed_40_100.book` = all of
  `unbalanced_40_100.book` (normal openings, |depth-12 score| 40-100) + 25 % 11-man ballot
  positions (`ballot_40_100.book`: 144 11-man starts + 2 plies (the ballots) + 4 plies,
  depth-1 |score| 30-300, then depth 12 |score| 40-100; `movegen bookargs`), mixed with
  seed 20261128. 53,643 openings. Before: `mixed_70_150.book` (same recipe, 70-150; used
  for all SPRTs/SPSA 2026-11-28/29, Elo values of the two books are not comparable).
  **Time odds at 100 ms (2026-12-08):** the same engine (bench 1842407) at 100 ms vs 70 ms (-30 % time), both with
  8-piece TB search, TB adjudication, mixed_40_100, 12 games in parallel: **+6.9 +- 2.0** for the 100 ms side (6,012
  games, penta [0 95 2693 214 0]) = ~14 Elo per doubling of time at 100 ms. Use: a change costing x % speed must gain
  ~6.9 * ln(1/(1-x)) / ln(1/0.7) Elo at equal nodes (G -12 %: ~2.5 Elo; full region inputs -30 %: ~7).
  Why: time-odds test 100 ms vs 20 ms (current engine): 70_150 +52 +- 13 Elo (364 games,
  31 % draws, penta [0 3 119 56 0]), 40_100 +60 +- 13 (399 games, 62 % draws, penta
  [0 5 120 70 1]); same sensitivity per game pair ((mean-1)/sd: 0.61 vs 0.64), 40_100 is closer to the
  drawish balanced 11-man ballots of the CheckerBoard matches against Cake. In both books
  ~65 % of the pairs end 1-1 (70_150 mostly win+loss, 40_100 mostly two draws).

## Layout and builds

- Engine: `Checkers/CheckerEngineX/` (main.cpp = CLI, `MainEngine --help` lists every
  option). CMake from the repo root: `cmake . && cmake --build . --target MainEngine
  MainEngine-vnni Train` -> binaries in `cmake-build-debug/`. Bench signature:
  `MainEngine --bench` -> `bench nodes 3238808` (must stay identical for refactors; since the net rel40 and its
  tune of 2026-12-28; 1526704 since the five search ideas of 2026-12-27; 1848272 with razoring despite a capture threat, 2026-12-27; 1842465 since the engine review of
  2026-12-10, whose fix of duplicate king captures changed it; 1842407 since the policy net
  policy_ft8_1B40 + its policy-parameter tune were embedded on 2026-12-08; 1744095 since the 4B net + its tune
  `full_4b` were embedded on 2026-12-07; 3400119 with the rehearsal net + `full_rehearsal` (2026-12-07); 2058299 since the residual value net was embedded on 2026-12-06; 1444082 before, reproducible with `MainEngine-avx512-plain
  --value_file value2048_1B40.quant --value_perm value2048_1B40.perm`; 1267152 before
  MLH_MAX_PIECES=10 on 2026-12-02).
- Windows/CheckerBoard: target `Dark` builds `DarkHorse-<ver>-avx2.dll`, `DarkHorse-<ver>-vnni.dll`
  (AVX-VNNI) and `DarkHorse-<ver>-avx512.dll` (AVX-512 VNNI) (version in CMakeLists.txt, DARKHORSE_VERSION).
  The DLLs export `dh_bench(depth, reply)` (the engine bench, 16 MB hash, one thread, no database); target
  `dll_bench` (Checks/dll_bench.cpp): `dll_bench DLL [depth]` prints `bench nodes N time_ms T nps P` (must match
  MainEngine). `-DDH_TEST_REGISTRY` builds keep "set ..." enginecommands in memory (never in the registry) for tests.
- **PGO (2026-12-10, owner): every engine build and the DLLs are two-stage PGO builds** (`cmake/DhPgo.cmake`,
  `DhPgoProfile.cmake`, GCC 11+; `-DDH_PGO=OFF` = plain builds). Per target X: X-pgo-gen (same sources and
  flags + `-fprofile-generate`) is built and run (`--bench`; DLLs: `dll_bench`; experiment builds that need a net
  run `--bench --value_file/--policy_file NET` from Training/Networks, builds without a net stay plain and say so
  at configure time), then X is compiled with the profile (`-fprofile-use -fprofile-partial-training`, so code the
  bench never runs, e.g. tablebase probes, is optimised as without a profile). A source change re-runs the profile
  automatically. Both stages compile with `-dumpdir pgo/` (GCC names profile files and the profile ids of static
  functions / lambdas after the object path, which differs between X and X-pgo-gen; without it ~50 functions,
  incl. evaluate_impl and iterative_deepening, got no profile) and `-fprofile-prefix-path=<build dir>` (backslashes
  on Windows); `--param=profile-func-internal-id=1` is no alternative: GCC 13 crashes on virtual thunks with it.
  Bench identical (1842465) on all builds. Speed vs plain (interleaved bench pairs, idle machine): Linux one engine
  +0.5 % (AVX2) / +0.8 % (VNNI) / +0.9 % (AVX-512), 12 engines in parallel -0.6 % / +0.3 % (AVX2 / AVX-512);
  MinGW DLLs (GCC 15) +3.7 % / +2.8 % / +7.5 % (plain MinGW code is slower, PGO brings it to the Linux speed).
  Build time about doubles. SPRTs: compare PGO builds with PGO builds.
- Match/SPRT tool: `cmake-build-debug/Train --match ...` (`Train --help`); engines are
  taken from `Training/Engines/<name>`, run from `cmake-build-debug/`.
  `Training/scripts/sprt.sh <name> <opt=val>...` copies MainEngine and starts an SPRT.
- Rust data tool + Python loader: `Training/Rust` (nightly Rust, `#![feature]`):
  `cargo build --release --bin movegen`; Python extension `string_sum` (wheel via
  maturin, see `Training/scripts/install_rotate_loader.sh`).
  `movegen` spawns `./MainEngine` from its working directory: copy the CURRENT engine
  build there. NOTE: the committed `Training/Rust/MainEngine` is an older engine
  (23 Nov, used for the 200M rescoring); it lacks `--no_mlh`, node-budget rescoring
  and the reworked generator.
- Training (Python venv ~/training): `Training/train_policy.py`,
  `Training/train_value.py`, model code `Training/Experimental.py`, loop
  `Training/lean_loop.py`. Defaults: QAT (bit-exact engine int8), cosine LR, epoch
  rotation of the loader, CUDA graphs, soft labels T=20 for policy runs.

## Engine review and CheckerBoard DLL (2026-12-10)

- **Engine review** (owner: "dig deep one last time"; patch `Training/experiments/2026-12-10/engine_review.patch`,
  applied): speed +8.7 % nodes/s Linux AVX-512, +10.5 % AVX-512 DLL (move lists / PV lines no longer zeroed per
  node: +4.7 %; policy net computes only the legal moves' outputs). Bugs fixed: duplicate king captures (same
  pieces along two routes; 4,850 of 3M random positions, a single forced capture counted as two moves; the only
  bench change, 1842407 -> 1842465); no move after an early stop (play now / tiny time); stale aspiration result
  after a re-search; exception escaping on a forced move (killed CheckerBoard with play now); position stack
  overflow after ~700 reversible plies; failed hash allocation (now halves the size); corrupt book header (size
  checked). DLL: missing database no longer exit()s (status and match log say "NO DATABASE at ..."); database
  reload leaked handle + cache, disabling it did not close it; "set dbpath" without a path; "set hashsize/threads"
  apply at the next move; loss claims only from the exact database result after the move (CheckerBoard ends the
  game on any claim); no legal move handled. Non-regression SPRT (20 ms, mixed_40_100, [-3, 1], TB search +
  adjudication): **H1 +5.7 +- 5.9** (1,277 games). Owner's 1,018-game match vs Cake (90-3-924): all 1,403
  positions that reached the database were draws; the 3 losses: 2 on Cake's win claims (DarkHorse eval -720), 1
  own loss claim in a lost position.
  Follow-up fix (Train): the review leaves a move list's unused slots uninitialised; `Interface::is_legal_move`
  looped over all 64 slots, and an empty move ("no answer yet" while polling an engine) only passed because the
  unused slots used to be zero. A Train built from the reviewed sources aborted every match at once ("Got an
  illegal move / The move was empty"). Now it checks the legal moves only, treats an empty move as "no answer
  yet" and rejects malformed answers.
  SPRT at 100 ms of the new build (review + PGO, MainEngine-avx512) vs the pre-review engine (plain,
  MainEngine-avx512-revbase), [0, 2], mixed_40_100, TB search + adjudication: **H1 +1.7 +- 1.4** (6,760 games,
  penta [0 78 3187 112 0], 38 min) = what the Linux speed gain (~+9-10 %) predicts by the 100 ms time-odds rule.
- **DLL set-up outside the time bank:** the first enginecommand (CheckerBoard sends "name" right after loading)
  starts a background thread that decodes the nets, sizes the hash and threads and opens the database (2.8-3.9 s
  with the 8-piece database), so the first getmove no longer pays it; if getmove still has to wait (or apply
  changed settings), the wait is taken off its search time. "set ..." only writes the registry and marks the
  settings dirty; they are applied before the next search, only the changed parts (registry = the single source).
- **G value net on the 4B data** (`value4b_G_res8_lk01`, 256 buckets = B x "any king", else the 4B recipe, 15
  epochs; SWA 14 val4b_9plus 0.007981 vs 0.008304 for the embedded B net, -3.9 %): SPRT vs the default (50 ms,
  [0, 2], mixed_40_100, TB search + adjudication, build `-vb2562-res8` ~12 % slower) **H0 +0.3 +- 1.4** (16,476
  games). Not embedded.

## Kingsrow match, loss analysis, time odds on the ballots (2026-12-10)

- **Releases:** 1.1 public on 2026-12-10 (tag ReleaseV1.1, three DLLs + the tiny book). **1.1.1** (2026-12-11,
  DARKHORSE_VERSION "1.1.1"): bug-fix release, only the book file handling (CheckerBoard's file selector,
  default DarkHorse.odb; the 1.1 DLLs only found DarkHorse.book and users missed it); play and bench unchanged
  (dll_bench 1842465 on all three PGO DLLs). The DLL's default book level stays 0.
- **Owner's CheckerBoard match vs Kingsrow 1.21** (DLL = review + PGO AVX-512 build, 100 ms per move with
  CheckerBoard's bank clock, 11-man ballots, both colours), complete set (match 1, 4,506 games = every ballot
  twice): **+173 -13 =4,320, +12.3 Elo** (95 % +10.5..+14.2, penta by ballot pair [0 2 2089 162 0]; DarkHorse
  won 123 games as Black, 50 as White). Ballots with a loss: #114, #188, #914, #1313, #1390, #1391, #1498, #1505,
  #1809, #2104, #2132, #2140, #2238 (all 13 in the focus list at bonus 8; 12 of them in Gilbert's top 100,
  #2132 rank 111). Interim at 2,872 games: +120 -8 =2,744, +13.6. CheckerBoard's 11-man
  set = Ed Gilbert's 2,253 DRAWN ballots (edgilbert.org 11-man_difficulty_ratings_by_value.htm, numbers up to
  2,500; the 247 not on the list are excluded; all 848 ballots checked matched by number and moves). 7 of the 8
  losses were win+loss pairs (the same colour won both games, e.g. #1313/#1390/#1391 = Gilbert's hardest);
  only #1505 was a lost pair. Thinking time per searched move: DarkHorse 0.120 s, Kingsrow 0.110 s (Kingsrow
  spends unevenly: 1,176 moves > 0.2 s vs 292).
- **Owner's CheckerBoard match vs Cake 1.89f** (same DLL and settings as the Kingsrow match: AVX-512, 100 ms, 11-man
  ballots, both colours), complete set (match 1, 4,504 games, ballot 520's second game unknown): **+310 -9 =4,185,
  +23.3 Elo** (95 % +20.7..+25.8, penta [0 4 1945 301 2]). Losses: #107, #188, #782, #866, #1143 (win+loss pairs),
  #1398, #1463, #1859, #1923 (lost pairs, loss+draw). A second round (2,446 games) gave the same, +23.8.
  #188 was also lost against Kingsrow.
- **Loss analysis** (#114, #188, #914, DarkHorse White; reference = the current engine 60 s x 4 threads,
  multi-PV, 9-piece database, plus 30 s single-line searches to depth 49-55): each game was lost by ONE early
  move (White's 1st / 2nd / 4th, 20-21 pieces) in a position with a single holding move: #114 26x19 (ref -345)
  instead of 27x18 (-12), #188 32-27 (-349) instead of 26-23 (-73), #914 17-13 (-488) instead of 26-23 (-88,
  everything else <= -435). After the holding moves the deep searches give 0 / +1 / +17 (draw), after the played
  ones +293..+500 for Black; Kingsrow played the refutation each time. Cause: depth (100 ms = depth 21-25, the
  refutations need ~26-30): at 1 s (5 runs each) and at 2-6M nodes all three are found; at the match budget
  #114 is always wrong (up to 550k nodes, right from ~1M), #188 flips (26-23 up to 400k, 32-27 425k-1M), #914
  is right in a fresh search (in the game the TT from the earlier moves led to 17-13; 26-23 has a 2 % policy
  prior). The training labels cannot teach it: at 2,500 / 10,000 nodes the holding and the played move differ by
  only 4-57 points (#188 at 10k even prefers 32-27). Kingsrow lost the same White sides in the twin games (in
  #914 by 24-20, ref -500). The book held the right move for #114 (27x18 -74 vs 26x19 -159). Time management
  was declined by the owner.
- **Time odds on the 11-man ballots:** the same engine at 100 ms vs 50 ms (ballots11_cb, 12 games in parallel,
  TB search + adjudication): **+3.7 +- 1.5** for 100 ms (3,672 games, penta [0 14 1766 53 0], stopped) = ~3-4
  Elo per halving, against ~14 on mixed_40_100 (the ballots are far more drawish: 96 % of pairs 1-1). By that,
  DarkHorse at 50 ms would still be ~+10 against Kingsrow at 100 ms (self-play extrapolation).
- **Parallel search (Lazy SMP) experiments, removed again** (patch `Training/experiments/2026-12-10/smp_switches.patch`):
  four multi-thread-only switches (one thread bit-exact): voting between threads by (score - lowest + 14) x completed
  depth (Stockfish style), helpers with a fixed pseudo-random offset +-40 on the policy ordering values, helpers
  without depth skipping, helper aspiration windows wider by (id % 4) x 10. SPRTs 20 ms, mixed_40_100, [0, 2], 4 search
  threads per engine, 4 games in parallel, TB search + adjudication: voting alone +1.4 +- 2.2 (5,429 games), all four
  together +0.9 +- 2.4 (4,702 games); both stopped by the owner without a decision. Huge pages for the hash were
  already on (Linux, madvise; the whole hash in 2 MB pages): ~+5 % nodes/s at 16 threads (noisy); in the Windows DLL
  they would need SeLockMemoryPrivilege. A test-suite measurement of thread scaling was dropped: doubling the time at
  one thread moved the suites' mean loss only 11.1 -> 10.8.

## Local value-data run (vrun): 4B unique (owner, 2026-12-01)

`/mnt/c/TrainingData/vrun` (local_run.sh, value-only labels) was started for 8B; lowered to
**4B unique positions** (`.args` 4000000000, pieces.target 177). Why: cross-piece duplicates
measured over the first 86 pieces (1/64 hash sample): 4.30B generated -> 2.36B unique, and each
new piece was already 56 % duplicates (rising); 8B unique would have needed ~21-24B generated
(~5-6 more days). Expected (regret fit on new.val, 125M..1B): 4B ~10.1-10.5, 8B ~9.4-10.1
(1B40: 11.58); 8B is maybe 2-4 Elo more. A 1B epoch takes ~21 min (value2048, 1B40 run).

**4B run, 2026-12-03:** generation finished (177 pieces, 8.85e9 positions). The single dedup
needed a 15.9 GB Bloom filter in the 16 GB WSL VM and swapped (44M positions in 3 h); replaced by a
split dedup (16 parts by position hash, `Training/tools/partition_samples`): **4,077,281,485 unique**,
first 4e9 kept as `gen.samples` (copy on the Linux disk `TrainingData/vrun_moved/`, symlink on C:).
The rescoring then filled C: (three 72 GB copies + the pieces); fixed by deleting the pieces and a
helper (`TrainingData/vrun_moved/space.sh`) that moves no-longer-read copies off C: and deletes
rescored raw chunks. Script fixes for later runs: `cloud_generate.sh` splits the dedup by itself
when one filter does not fit into a third of the free RAM (`movegen partition`, `dedup ... skip=N`
for excluded positions; DEDUP_PARTS=N forces it); `cloud_rescore.sh` deletes inputs it no longer
reads by default (DELETE_INPUTS=1) and checks the free disk space before the chunk split and merges.

## Tablebases on Linux and tablebase adjudication (2026-12-01)

- `Training/egdb_linux/`: Ed Gilbert's Kingsrow driver (github.com/eygilbert/egdb_8x8, Boost
  licence) built for Linux with a small Windows-API shim (see its README.md); CMake library
  `egdb_linux`, same API as the Windows `egdb64.dll` (`egdb_api.h`). Only the Kingsrow WLD
  formats v1/v2 (`.cpr1/.idx1`, `C:\kr_english_wld`) are built. Files for <= 8 pieces: copy in
  `Training/TableBases/kr_wld8` (3.6 GB, not in git; 10 pieces = 103 GB on C:). Opening takes
  4-9 s; a few million lookups per second per thread with a warm cache. A value is only valid
  when NEITHER side has a capture.
- `Train --match --tb_path DIR [--tb_pieces 8] [--tb_cache MB] [--tb_shadow]`: a game ends at
  its first database position with the exact result. Default ON for SPRTs and SPSA runs from
  the control page and in `spsa.py` (8 pieces = the CheckerBoard match condition, owner).
  Games average ~55 plies instead of ~413 (99.5 % of games reach the database).
- Verification: 200k random positions and 3.3M database positions from ~9,900 real SPRT games,
  each stored value = minimax of the values one move later: 0 mismatches; constructed
  win/loss/draw start positions give the expected results in both colour assignments; 592
  adjudicated games of a real match: recorded result = database value of the final position.
- Note: in games played out without tablebases, 1.9 % ended differently from the database
  value of their first database position (engines failing to win won endgames or losing drawn
  ones). Adjudicated SPRTs measure play down to 8 pieces only.
- Draw adjudication by score (`--adj_draw_*`, shadow by default in SPRTs): NOT safe as a
  hard rule: in SPRT lmrmass it fired in 2,055 games and 1 of them ended decisively.
- Speed with adjudication (2026-12-02): SPRT `lmrmass_tb` 3,537 games in 4 min 21 s
  (~49,000 games/hour, was ~4,800); SPSA 600 iterations x 28 games in 19 min.
- **Engine search with tablebases on Linux** (2026-12-02, optional, default off, bench
  unchanged): `MainEngine --tb_path DIR [--tb_pieces N=8] [--tb_cache MB=64]` in every mode
  (search, match protocol, eval-loop, generate). Endgame.cpp is built on Linux now and the
  former `#ifdef _WIN32` tablebase code in GameLogic.cpp is active whenever a database is
  loaded. Only WLD (no DTW/MTC on Linux). Database positions return exactly 0 (draw) or
  +-(10000 - ply) (win/loss). `--adj_tb 1` (generate): games end at the first database position.
- **Rescoring / generation**: movegen appends the environment variable `DH_ENGINE_ARGS` to
  every engine it starts (rescore, vrescore, generate). `cloud_rescore.sh`: `TB_PATH=DIR
  [TB_PIECES=9] [TB_CACHE=100]` in the environment or in `WORKDIR/tb.env`; the setting is
  recorded in `WORKDIR/tb.used` and must not change during a run (labels would be mixed).
  Generation: set `DH_ENGINE_ARGS` by hand, e.g. `--tb_path DIR --tb_pieces 8 --adj_tb 1`.
- Database copies on the Linux disk: `Training/TableBases/kr_wld8` (3.6 GB) and `kr_wld9`
  (10 GB, hard links to the 8-piece files + db9). The 10-piece files (100 GB more) are only
  on `C:`; reading them through /mnt/c is too slow for rescoring (measured: 105 positions/s
  against 1,168 without a database, single engine; 9 pieces from the Linux disk: 1,165).
- Measurements on 20,000 data positions (value rescoring, node budget as usual): labels of
  database positions = database verdict in 19,835 of 19,835 (8 pieces) and 10,839 of 10,841
  (10 pieces). Labels that move by more than 100 (clamped +-500) against rescoring without
  a database: <= 8 pieces 5.3 %; with 9 pieces: 9-piece positions 6.0 %, 10-piece 5.9 %,
  11-12 2.8 %, 13-16 1.3 %; with 10 pieces: 10-piece positions 15.4 %, 11-12 6.7 %, 13-16 3.8 %.
- Value-only rescoring answers a position that is itself in the database directly (no search:
  0 / +-10000). 20,000 positions with <= 8 pieces: 7.2 s -> 1.5 s. But searches of larger
  positions get slower with a database loaded (probes: 9-10 pieces +3..8 %, 11-12 +12..22 %,
  13+ +3..10 %), so on the real mix rescoring speed is about unchanged (8 pieces ~-3 %,
  9 pieces ~+1 %): the database buys label quality, not time.
- Generation mix (60k positions each, tiny.book): share of positions with <= 8 pieces 41.9 %
  plain, 28.7 % with database search, 9.0 % with `--adj_tb 1`.
- **4B run (vrun) rescoring uses the 9-piece database (owner, 2026-12-02):**
  `vrun/rescore/tb.env` (TB_PATH=Training/TableBases/kr_wld9, TB_PIECES=9, TB_CACHE=100) and
  new binaries in `vrun/bin` (engine bench 1267152, old ones kept as `*.old_*notb`), swapped
  during piece 149; the rescoring call was dry-run with exactly these files. Its labels:
  database positions exactly 0 or +-10000, so the run's new validation set is not comparable
  with new.val. The 10-piece database was not used (100 GB more on the Linux disk, no time
  gain, C: too tight); possible later for a separate rescoring of 10-12-piece positions.
- **Experiment campaign 2026-12-02** (unattended, files in `Training/experiments/2026-12-02/`:
  `summary.txt`, `results.csv`, logs; runner `Training/scripts/exp_queue.py`; two-stage SPRTs
  20 ms, mixed_40_100, tablebase adjudication): 81 SPRTs + 4 SPSA runs.
  - H1: engine search with the 8-piece tablebase (`tb_path`) **+11.2 +- 6.1**; from then on
    both engines searched with it (CheckerBoard setup, owner).
  - H1 alone, but NOT confirmed together: `TWO_REPLY_EXT_FP=400` +3.9 +- 3.0 and a full SPSA
    re-tune of the 61 parameters +2.3 +- 1.7 (values: `spsa_f1_state.json`). Both together
    against the tablebase baseline: +0.4 +- 2.1 (11,292 games, H0) and -1.3 +- 3.3 (4,653
    games, H0). Not made defaults (selection effect: 2 lucky passes out of ~75 tests).
  - H0, code removed again (engine sources restored from `snapshot_before/`, bench 1267152;
    the code with all switches is kept as `after_campaign_*`): forcing-move LMP/LMR, deeper
    quiescence threat check, promotion extension / no LMR for promotions, endgame LMR
    (8/10/12 pieces), SE in verification subtrees, capture ordering by exchange / into won
    tablebase positions, runaway man, blocked quiescence leaves, all-node LMR, razoring blend,
    PV double extension, tablebase pruning margin, tablebase capture resolve, escape LMR,
    eval-distance LMR (closest: +1.0 +- 1.3, stage 2 +0.3 +- 1.3), king-move LMR, near-promotion
    LMR, futility pruning, hindsight extension, cutoff-count LMR, tempo guard for RFP,
    mobility-restriction LMR, surprise extension, policy-entropy LMR, follow-PV guard, singular
    refinements (exact margin, discard hash move, LMR after singular), LMR cap for first moves,
    depth-independent ln(1/p) LMR, staged re-search, razoring at all-nodes only, cut-node LMR
    without hash move, PV hash move depth >= 1, path probability, critical chain; small SPSA of
    PV policy scale + endgame RFP/razor margins (-1.3 +- 3.3); two-reply strength tune (519 vs
    400: -0.1 +- 2.5).
  - Research report with further ideas (incl. an error-estimate output on the value net):
    `reports/Novel checkers search heuristics.md`.
- **SPRT series at 50 ms (2026-12-09, all H0, code removed; patch of the new switches in
  `Training/experiments/2026-12-09/switches_50ms.patch`):** 50 ms, mixed_40_100, [0, 2], 8-piece TB search for both
  + TB adjudication, logs `Training/exp_logs/<name>_sprt_50ms.log`. TWO_REPLY_EXT_FP=400 +0.5 +- 1.1 (25,246 games),
  triple singular extension +0.4 +- 1.2 (23,358), SE_SUBTREE +0.1 +- 1.5 (13,266), endgame LMR (eglmr12) -1.6 +- 2.6,
  deeper/shallower LMR re-search -0.6 +- 2.0, decisive TT scores stored as bounds (Stockfish) -0.1 +- 1.7 (10,327; was
  +7.6 after 1,000 games), cut-node LMR blend +0.5 +- 1.1 (23,487), TT cutoff blend (3 tt + beta) / 4 -0.8 +- 2.2,
  TT cutoff only at matching node type up to depth 8 -2.6 +- 3.0, PV TT move into qsearch at depth 1 -2.0 +- 2.8,
  qsearch stores no exact entries -0.6 +- 2.0, captures as TT moves (bench -1.3 % nodes, -2.3..-3.3 % from depth 21)
  -0.3 +- 1.9, IIR re-test (owner): Stockfish style (no TT move, PV + cut, depth >= 6) -0.1 +- 1.7 (12,517), no TT
  entry at all nodes (depth >= 4) -1.6 +- 2.6, cut nodes only -3.0 +- 3.2; IID (owner, after IIR): PV nodes depth - 2
  (bench -5..-8 % nodes) -0.7 +- 2.1, PV + cut nodes depth / 2 -1.2 +- 2.4. 17 of 17 H0: the single-thread search is
  near a local optimum at this book and TC. The older switches TWO_REPLY_EXT_FP, SE_SUBTREE and ENDGAME_LMR_FP /
  ENDGAME_PIECES were removed from the code too; bench 1842407 unchanged (AVX2 / VNNI / AVX-512).
  Offline the same day: the first database win/loss at 100 ms (single thread, 240 replayed games) appears at a median
  10 pieces (9-11), ~12 plies before the game reaches the 8-piece database.
- **FAIL_LOW_MOVE (2026-12-05, removed):** a fail-low node stored the first move of its ordering (hash
  move or the policy's top move) instead of no move, so a revisit tries it first and skips the policy net
  if it cuts. Bench depth 16 -6 % nodes, but depth 18 +5.7 %, depth 20 +3.2 %; nps +1.9 %. SPRT 20 ms
  [0,3]: **H0 -3.0 +- 4.2** (2,872 games). Code removed, bench 1444082.
- Search tests 2026-12-01/02, all removed: history on the policy (stopped at -1.5 +- 5.1),
  correction history keyed by the value net's hidden layer (stopped at -3.9 +- 6.2; offline
  the key mostly measures eval size), LMR by searched policy mass (H0 -2.5 +- 3.9 with
  adjudication; SPSA drove it to ~0),
  less LMR when the last move left the static eval unchanged (H0 -4.7 +- 4.9 with adjudication).

## SPSA parameter units and driver (2026-12-07)

- `LMP_TAIL_1..6` in units of 1e-5 (mass = 1 - tail/100000; values x10, range 0..3000, c 50/40/30/30/25/15;
  0 = no LMP at that depth); `FH_BLEND_K` (1..8) -> `FH_BLEND_K_X4` (0..32, c 1.5, 0 = off); MLH_BONUS lower limit
  100 (was 200). Bench unchanged (1744095). `scripts/param_units.py` converts state files of older engines
  (spsa.py --start-from, the control page's SPRT after a tune); `merge_sprt.py` writes the new mass literals.
- LMP tails as one array (types.h `LMP_TAIL_DEFAULT` = {0, tail depth 1..8}, `LMP_TAIL`, `LMP_MASS` derived at
  compile time and by apply_params), one tunable per depth `LMP_TAIL_1..8` (depths 6-8 shared LMP_TAIL_6 before;
  7 and 8 start at its value 10, bench unchanged). Why: in full_4b_v2 LMP_TAIL_5 rose to ~260 while the shared
  depth-6..8 tail stayed ~10; one value had to serve three depths. merge_sprt.py writes the array literal and
  copies LMP_TAIL_6 to 7/8 for results of six-tail engines (all of LMP_TAIL_1..6 listed, no 7).
- Tune `full_4b_v2` (8000 it, 10 ms, from the full_4b values, new units, six tails): verification SPRT vs full_4b
  (20 ms, [0, 2]) **H0 -0.6 +- 2.1** (11,332 games, penta [1 600 4481 581 0]); full_4b stays (2026-12-07).
  The 10k relabelling of 1B positions was dropped (owner, 2026-12-07; never started).
  Relabelling in general is off the table (owner, 2026-12-08): no gain expected; capacity (G) is the lever.
  Exception (owner, 2026-12-09): if the transformer research net gets close to its teacher (the 2.5k labels),
  relabelling at a higher budget is reasonable for it (see the transformer section).
- spsa.py: near a limit the pair theta+-c is centred c inside it (before: one side clamped = asymmetric pair,
  wrong gradient, e.g. LMP_TAIL_6 = 1 with c 5); stochastic rounding of the test points (same offset for both
  sides, own generator: delta sequence unchanged), so small integer parameters (depths, c 0.5-0.8) see a smooth
  objective; final values round half up (Python's round() rounded half to even).

## Moves-left (MLH) net, 2026-12-02

- **Default `MLH_MAX_PIECES = 10`** (types.h/Params.h): the moves-left blend only for positions
  with <= 10 pieces. SPRT [0,3] vs the old behaviour (24), both with 8-piece tablebase search,
  tablebase adjudication: **H1 +5.6 +- 4.0** (2,976 games); non-regression tests before: <= 10
  pieces +6.0 +- 6.0, no MLH at all +2.2 +- 4.1 (both H1 [-3,1]). MLH kept for endgames because
  the adjudicated SPRTs cannot see tablebase-win conversion (WLD only, no DTW in the DLL).
  Bench 1444082 (old value with `--MLH_MAX_PIECES 24`: 1267152).
- Retraining on the old MLH data (`TrainingData/mlh-train.pol1.samples` / `mlh-val.pol1.samples`,
  converted by `scripts/mlh_to_pol1.py`; `train_mlh.py` + `mlh_net.py`, QAT, lean loop) gives the
  same accuracy as the embedded net (val loss 15.33e-3, MAE ~26 plies): the label (plies until the
  game ended) is mostly noise. 64 wide 15.54, 32 wide 15.75 (MAE +0.25 / +0.5 plies); nets in
  `Networks/mlh{128,64,32}_qat_b32k_384.0M_9.quant`. A table by pieces/kings/material is far worse
  (MAE 33-37). The MLH net costs ~6 % of the search time. Engine option `--mlh_file FILE`.

## Plan for the 4B value net (owner, 2026-12-03)

`train_value.py --l1 2048 --ft8 --dual-act --max-epochs 15 --lr 5e-3 --schedule cosine --warmup 0.01
--avg --swa-start 0.8` (residual stack instead of --dual-act if its SPRT passes; --avg: EMA and SWA
weights validated and exported per epoch, the best version is used)
on the 4B rescored set (vrun/rescore/train.children.samples, copied to the Linux disk), validation
on the run's new validation set (tablebase labels: not comparable with new.val). ~80 min per epoch,
15 epochs ~20 h. The dual activation is kept although its 3-epoch SPRT was H0 (+0.9 +- 1.5): free at
run time, -2.3 % val loss. Engine: build `MainEngine-avx512-dual` (DH_VALUE_DUAL=1); when the net is
embedded, DH_VALUE_DUAL becomes the default (also for the CheckerBoard DLL). Then: permutation,
NetPack (`.dhn`), SPRT vs the embedded net, VALUE_SCALE tune. Expected: +3..8 Elo from the data,
+5 from 8 bits.

**Epochs (owner, 2026-12-04):** the 4B value net stays at 15 epochs; more epochs on the same labels gain
little (1B40: last 10 of 40 epochs < 1 %; policy 100M x 150 epochs only -1.2 % regret vs 8 epochs), better
labels are the better use of GPU time. The rescoring engine for the second round uses the 4B value net
(residual build, --value_file via DH_ENGINE_ARGS) and the EMBEDDED policy net (the residual policy net
failed its SPRT, see below).

**Residual policy net (2026-12-04/05, policy topic closed for now, owner):** `train_policy.py --ft8
--residual --res-buckets 8 --avg --swa-start 0.8`, 40 epochs on the 1B set (~20 min/epoch). Epoch 39
on new.val vs the embedded net: regret normal 22.01 / EMA 21.65 / SWA 21.67 vs 22.35 (-3.1 %), top-1
tie10 0.8813 vs 0.8789, blunder 0.0789 vs 0.0809; same calibration (scale 2.24: pmax 0.573 vs 0.580,
entropy 1.058 vs 1.047). POLICY_SCALE SPSA (600 it, 10 ms, r_end 0.02): no trend (223..251, end 223),
kept 224. SPRT EMA_39 (`MainEngine-avx512-pres8`) vs embedded, 20 ms [0,3], mixed_40_100, 8-piece TB:
**H0 -0.3 +- 2.6** (8,361 games). Not embedded. Repeated with tablebase search for both engines (the first run had none, by
mistake): **H0 -2.0 +- 3.7** (4,166 games). Third policy net in a row with better offline metrics
and no Elo (200M +1.6, 1B40 -9.2): offline policy metrics predict little at 20 ms. Not tried: SPSA of
the policy-dependent search parameters (LMR_BASE/FACTOR/PROB_FLOOR, LMP_TAIL_*) with the new net.
Net: `Networks/policy_res8_1B_998.5M-ema_39.quant`; build -pres8 kept. `--list_params` now works
without nets (experiment builds), bench unchanged.
**Afterwards (owner, 2026-12-03): rescore the same 4B positions with the final 4B net** (same node
budget 2500,2500,1500,750, 9-piece tablebase; ~80 h), then train again. Before that, a cheap check on
2M positions: old net / new net x normal / double budget against a 50k-node reference label, to
confirm the new net improves the labels.

**Residual value net (2026-12-03/04):** `train_value.py --residual` = first hidden layer 32, then 4 steps
[min((clamp(s+bsq,-127,127))^2>>7,127), clamp(s+blin,0,127)] with three residual layers 64->32
(s = (s + layer(a)) >> 1) and an output over all four activation pairs (after Stockfish's residual NNUE);
engine `DH_VALUE_RES` (AVX-512 VNNI kernel, state in registers; portable fallback), bit-exact
(`scripts/check_value_engine.py`, bucket-sensitive `scripts/check_buckets.py`). 3 epochs on 1B, 8 bit:
val loss 0.007290 (-6.6 % vs 0.007806), SPRT vs the 8-bit reference **H1 +2.8 +- 2.2** (first, scalar
version: -0.0 +- 2.4; speed -6.2 % idle). **Owner (2026-12-04): the residual part uses 8 buckets by piece
count from now on** (`--res-buckets 8`, build -res8): val loss 0.007348 (EMA 0.007244, SWA 0.007280),
about 900 KB less memory; its SPRT was stopped at +1.3 +- 2.3 (10,076 games). Bucket scheme M (1281,
`scripts/bucket_search.py`, greedy on a per-bucket linear proxy: fewer pieces, material ahead, <= 10
pieces, opponent on 14/6/9/17; proxy error 0.016902 vs 0.018187 for scheme B) was tested with it and
stopped after ~95k steps: training loss 3-4 % WORSE than scheme B throughout. The proxy only modelled the
small layers; the bucketed first hidden layer (2048 -> 32 per bucket) profits from B's square-occupancy
split, while material/phase are already easy for the accumulator. Scheme B stays.
Residual update without halving (`s + (sum >> 7)` instead of `(s + (sum >> 6)) >> 1`, 2026-12-05):
implemented bit-exact, stopped by the owner after epoch 1 (val loss 0.0086 = reference, EMA 0.007993 vs
0.008005), code removed. Also tested on the 8-bucket residual net (3 epochs, removed again): loss exponent 2.6 (worse on every
metric, loss +4.8 %, regret +1.5 %), sigmoid scale 160 (a wash: loss +0.9 %, EMA regret 11.55 vs
11.58), depth 6 (loss -0.3 %, SPRT vs depth 4 H0 -3.8 +- 4.5, 2,660 games; depth 8 therefore not
run). `--res-depth` stays as an option (engine template parameter RES_DEPTH, default 4). The residual
kernel was optimised (4 independent accumulators per 16 outputs, 16-bit activations, output summed
alongside): with 8 buckets the residual part costs ~100 cycles more than the plain hidden layers.

**To do (owner, 2026-12-03): optimise the builds for the CheckerBoard DLL.** The DLL runs the AVX2
build; new net code (8-bit input layer, residual stack) is optimised for AVX-512 VNNI first, the AVX2
paths are portable/plain code. Once the net structure for the 4B net is fixed: specialised AVX2
kernels (vpdpbusd emulated with vpmaddubsw + vpmaddwd, state in registers), measured and checked
bit-exact against the AVX-512 build, then the Dark DLL built and tested on Windows.

**AVX2 kernels for the CheckerBoard DLL (2026-12-05):** residual value stack in AVX2 / AVX-VNNI
(Network.h, `#elif defined(__AVX2__)`): state in four ymm registers, activations in 16-bit lanes,
dot products via `Simd::m256_add_dpbusd_epi32` (vpdpbusd with AVX-VNNI). Plain AVX2 additionally
uses a **pair path**: two input groups share one madd (maddubs int16 sums added first); exact only if
no int16 lane can overflow, so at load time a pairing of the 16 groups is searched per layer/bucket
(bound amax * sum|w| <= 32767, amax 126 squared / 127 linear) and the weights are stored in pair
order (`res_wp`, `res_gperm`); without a valid pairing the one-group path is used (all trained res8
nets: valid pairing found; adjacent pairs alone would overflow: worst 34,163). Env `DH_RES_NO_PAIR=1`
forces the one-group path, `DH_RES_PAIR_STATS=1` prints the choice. Builds `MainEngine-res8` (AVX2),
`MainEngine-vnni-res8`, `MainEngine-res8-portable` (DH_RES_PORTABLE, plain C++ reference).
Checks: bench nodes identical across AVX-512 / VNNI / AVX2 / portable (1,581,360 with
value2048_res8_ft8_998.5M_2; 1,433,542 with the SWA net); raw evals of 2M validation positions
identical AVX2 vs AVX-512. Speed (interleaved A/B medians, machine loaded by rescoring): AVX2 kernel
vs portable +43 %, pair path vs one group +3.6 %, AVX-VNNI vs AVX2 +4..5 %; residual net vs the plain
8-bit net: AVX2 -2.1 %, AVX-512 -1.9 % (the residual part now costs the same on both). AVX2 int8 vs
int16 input layer: +3.4 % (8 instead of 16 accumulator registers: no difference, not kept).
DH_VALUE_RES=8 is the default since 2026-12-06 (see below; the 8-bit input path is chosen at load time);
still to do for the DLL: build `Dark` on Windows and test there.

**Hardest 11-man ballots (2026-12-05):** `scripts/ballot_check.py` = Ed Gilbert's top 10 by difficulty
(edgilbert.org, 11-man_difficulty_ratings_by_value.htm): static eval + 100 ms search from Black's view,
forced moves played first; reference values of the embedded nets in the script header. DarkHorse agrees
with Gilbert on the better side in all 10; the static eval is usually much too cautious (search ~2x), except
1391 (static +148, search +59). More singular extensions (only as options: SE_MIN_DEPTH 4, SE_MARGIN_X16
16, SE_DOUBLE_MARGIN 12) made 6 of 9 scores more extreme, 1-4 plies less depth, 2 best moves changed
(374, 2093); 100 ms noise ~+-15. **To do (owner): repeat with the 4B value net** (`-- --value_file ...`
with the residual build) and compare.

## Policy net ft8, learned activations, bucket screen (2026-12-07/08)

- **Policy net `policy_ft8_1B40`** (train_policy.py --ft8 --avg --swa-start 0.8, 40 epochs on the 1B set, plain 1024 net,
  rented 5090, ~3 h): engine --policy_eval on new.val, EMA 39: regret 21.88 vs embedded 22.35, tie10 0.8802 vs 0.8789,
  blunder 0.0796 vs 0.0809, CE 1.3652 vs 1.3788; same calibration at scale 2.24 (pmax 0.576, entropy 1.057). Speed
  only ~+2 % (noisy). Permutation `vast_sync/Networks/policy_ft8_1B40_998.5M-ema_39.perm` (blocks 48.1 -> 37.0).
  SPRT vs embedded (20 ms, [0, 2]): stopped by the owner at **-0.1 +- 2.1** (12,022 games). Then a tune of the
  policy-dependent parameters with this net (`policy_ft8_tune`: POLICY_SCALE, LMR_BASE/FACTOR/PROB_FLOOR,
  LMP_MIN_INDEX, LMP_TAIL_1..8; 2000 it, 10 ms; every value moved < 1 c: scale 224 -> 235, LMP_TAIL_5 230 -> 246).
  SPRT net + tune vs embedded (20 ms, [0, 2]): **H1 +2.9 +- 2.2** (9,675 games). **Embedded 2026-12-08** (merge
  4de0243, `policy_ft8_1B40_998.5M-ema_39.dhn` + `.perm`, bench 1842407 on AVX2 / VNNI / AVX-512). Caution: untuned
  -0.1 +- 2.1 and tuned +2.9 +- 2.2 with a near-unchanged tune: the true gain is likely ~+1..2 Elo.
- **Learned activation curves** (`train_value.py --lut-act N`, residual net only; training side only, tables written
  to NET.quant.lut, engine support not built): each of the 2 x 4 residual curves = fixed curve + piecewise-linear
  correction (knots every N inputs), exactly a 256-entry table (checked). 3-epoch test vs a fresh baseline on the
  same data: epoch 0 train loss -0.2 %, EMA val +1.6 % (worse), equal mid epoch 1; half the training speed.
  Stopped by the owner, idea dropped.
- **Bucket screen** (128-bucket alternatives to B, 1 epoch each on 1B, x15b recipe, local GPU,
  `exp_logs/bucket_screen/`, schemes 1282-1286 in Experimental.bucket_ids, training only): EMA val vs B 0.008041:
  1282 own centre +1.7 %, 1283 B one row deeper +2.7 %, **1284 mix (opponent on 9,10,13,14 + own on 17,18,21)
  -0.8 %**, 1285 opponent centre + own back rank +6.0 %, 1286 tempo bands x opponent on 5 squares +4.8 %.
- **Region (pattern) inputs, 2026-12-08/09 (dropped, owner; all code removed):** 4-square regions (3 states: empty /
  own / opponent piece, 81 rows each) added to the value accumulator, 3 epochs on 1B (scheme B, residual, ft8, low-keep
  0.1), EMA val vs the same net without them (0.009306): 18 overlapping diamonds one table each (s3p) -11.9 %, factorised
  (s3pf) -8.3 %, 8 non-overlapping 2x2 blocks (t3p) -6.9 %, t3p with the men's square inputs folded into the block
  tables (vfold: men only via the blocks, kings keep their rows; trained with the fold applied) -6.6 %; band/shared
  tables (s3b3, s3b1) and width 256 ~0. Costs (bench, 12 engines in parallel): diamonds ~-43 %, t3p -22 %, vfold -14 %
  (rows per update 24.4 / 13.2 / 8.5 vs 5.9). At 100 ms vs the reference (TB search + adjudication, mixed_40_100):
  s3p -7.0 +- 3.7 (2,301 games; equal nodes 20k: +9.2 +- 3.5), t3p -0.6 +- 2.2 (5,969), **vfold +0.2 +- 1.6 (10,012)**:
  the eval gain pays the speed cost and no more. A per-thread cache of a region group's summed rows (hit rate 57-70 %)
  was slower, not faster; an accumulator stack per ply gave nothing. With the 12 piece-count buckets (t3p_b12)
  the loss after epoch 1 was 0.009629 (stopped).
- **Error predictor study (2026-12-09, offline, idea dropped):** can the embedded 4B net's static error be predicted
  (for search margins / LMR)? Static output computed in Python from the SWA checkpoint (bit-exact vs `--value_dump`),
  small MLP heads on (a) free proxies (pieces, kings, material, mobility, capture flags, |eval|), (b) the 256 residual
  activations, (c) both; trained on val4b_9plus (2.5k labels), checked on the 751,863 9+-piece label-check positions
  against the 50k-node labels. The error is the net's own (corr 0.86-0.89 between errors vs 2.5k and 50k labels) and
  predictable overall (R^2 0.42-0.49, top decile 3.2-3.7x the mean error), but the proxies give almost all of it (hidden
  activations add +0.01..0.05 R^2). Within eval bands, where margins act: |eval| < 100 R^2 ~0.2, top decile 2.7-2.8x;
  100-250 practically unpredictable (top decile 1.3x); only lopsided positions (>= 250) are well predicted. No error head.
- **Net analysis of the 4B value net** (probes and weight edits, 2026-12-08; scripts were in the session scratchpad):
  ~133 of 2048 first-layer features active per position; a core of ~30 features carries material/mobility/tempo/eval
  (removing it: loss x10), the rest are local pattern detectors (8 concepts explain a median 2 % of a feature).
  Linear probes (R^2, net features vs raw board): capture threats 0.85 vs 0.05, mobility 0.81 vs 0.66, runaway men
  0.73 vs 0.54 (computed by the net), material/tempo/back rank ~0.9 (linear anyway), opposition parity ("the move")
  -0.02 vs 0.00 (not represented). Edits (fit on half of new.val, checked on the other half): no feature can be
  removed without loss (64 least important: +5 %), single-removal gains do not hold out of sample; only output x0.95
  lowers the loss (-0.45 %, calibration, VALUE_SCALE covers it in search). Candidate: explicit parity input.

## Transformer research net (2026-12-09, not for the engine)

- `Training/train_transformer.py`: transformer over the 32 dark squares (token per square: empty / own man / own king /
  opponent man / opponent king), policy head 4 logits per square = the 128-move encoding, value head on the mean token;
  losses as the NNUE nets (soft policy label T=20, value MSE of sigmoid(v/127), value weight 50). Validation on new.val
  next to the embedded value net (4B SWA, QAT) and policy net (ft8 1B40 EMA), plus the label-check positions against the
  2.5k labels (B_x1.val) and the 50k labels (R_x20.val): shows whether the net nears the label ceiling (2.5k labels vs
  50k labels, 10+ pieces: loss 0.0035; embedded NNUE static 0.0125). Owner: the net is never used in the engine; a
  transformer-only CheckerBoard DLL is an idea for later (CPU: ONNX Runtime with DirectML for GPUs is the cheapest route).
- First run `tf8x256p` (owner: policy only, `--policy-only`; 8 x 256, 300M positions, 1 epoch) was prepared, then
  **cancelled by the owner before it started** (2026-12-09); maybe later on a rented 5090. Everything needed for that
  (commands, data, sizes, plan, captures, endgame, uses) is in `Training/notes/transformer_vast.md`.
- Single-core CPU latency (PyTorch fp32, one thread, loaded 9800X3D): 8 x 256 10.9 ms per position, 12 x 384 32 ms,
  16 x 512 80 ms (batch 16: 6.3 / 19 / 45 ms per position). 5090 estimate (~50 TFLOPS achieved, to be checked): one pass
  over 1B positions 8 x 256 ~7 h, 12 x 384 ~22 h, 16 x 512 ~2.2 days. Plan: after tf8x256 a small scaling series locally,
  then choose the size for a 5090 run.
- **Teacher distance (owner, 2026-12-09):** measure how close the transformer gets to its teacher; if too close,
  relabel at a higher budget. Yardstick (label check, 10+ pieces, loss vs the 50k labels): 2.5k labels 0.0035,
  5k 0.0024, 10k 0.0015, 20k 0.0007; NNUE static 0.0125. "Too close": the net's loss against the 2.5k labels
  falls to about the teacher's own error (~0.0035), i.e. the label error is as large as the net's imitation error.
  **What the yardstick means (owner, 2026-12-13):** it says when training on the CURRENT labels no longer makes
  sense, not that deeper labels are no better. Open question for future runs: how much the net can take up from
  deeper labels (e.g. 50k). Known so far (8 x 512 at step 440,400, 10+ pieces): the net's loss vs the 50k labels
  (0.0085) is the sum of two practically independent parts, net vs 2.5k labels 0.0052 + 2.5k vs 50k labels
  0.0035 (the embedded NNUE the same way: 0.0088 + 0.0035 = 0.0124); so ~40 % of its error against the deep
  reference comes from the labels. Upper bound if deeper labels were imitated as well: 5k -11 %, 10k -21 %, 20k
  -31 %, 50k -39 % on that loss (label cost per 1M positions, value only, 14 workers: 87 / 168 / 329 / 793 s);
  the real gain is smaller (deeper values are harder to see without search), by an unknown amount. Proposed
  measurement (not yet run): continue the trained net on the 1M label-check positions (100k held out) once with
  the 2.5k and once with the 50k labels (value head only, and the whole net at a low learning rate), compare on
  the held-out part against the 50k labels; then, if it shows something, a pilot with ~20M relabelled training
  positions. A small net on little data cannot show it (its own error hides the label error). Policy: a deep
  comparison set is still missing (see transformer_vast.md).
  **Measured (2026-12-13, details in transformer_vast.md "Label depth, value labels, second pass"):** from scratch
  on 20M relabelled positions (value only), 10k instead of 2.5k labels, judged against the 50k labels: 4 x 128
  -0.8 % (7 % of the possible gain), 8 x 256 -3.6 % (29 %); the final 8 x 512 continued for one epoch -2.9 % (11 %).
  The share taken up grows with the net. **The 1B set's own value labels are weak:** November engine, no
  database; against 50k values 0.00594, a fresh 2.5k label of the label-check engine with the 9-piece database
  0.00391 (-34 %; 10-12 pieces -41 %), a 10k label ~0.0016. The best move's score of a policy record is a better
  value label than its root value (-16..-20 %, worth a ~3.8k search), not a deep one. The 4B set's labels were
  made with the database already. Rescoring the 1B set's root values (policy labels kept): ~14 h locally at 2.5k,
  ~47 h at 10k. Owner: "maybe 10k labels is enough"; the next final net ~16 x 1024; a second pass of the 8 x 512
  over the 1B set runs since 2026-12-13 12:45 (peak rate 5e-4 from the final weights, run tf8x512_vs_1b_p2).
  **Ceiling matches** (MCTS test switch `--oracle`: values / policy from alpha-beta helper searches, 400
  evaluations per move): 2.5k-search values vs the value head +54.2 +- 18.1 (228 games), 10k vs 2.5k values
  +11.1 +- 14.3 (188), 5k value + policy vs the net +70.4 +- 39.8 (62). Owner: the 2.5k teacher is good enough;
  **the planned relabelling of the 4B set is root + every child move at 2.5k with today's engine and the 9-piece
  database**, the full 4B (owner): 18.5 days locally; proven positions get child moves too; database positions
  are looked up, not searched. It is set up as a managed data run like the old generation run (page, throttle
  modes, pause, autostart): run folder `TrainingData/relabel4b` (`.kind` = relabel), work script
  `Training/scripts/relabel_chunks.sh`, started by `local_run.sh` or the page's Start button. **Not started:
  the owner gives the go** (Start on the Data run tab = start + autostart). `Training/data_run_dir` names the
  run the control page shows (control.sh / local_run.sh / dh_status.py default to it). Output: packed chunks
  `out/data.cN.dhz` (~80-87 GB for 4B), index `chunks.tsv`. Details and tests: transformer_vast.md.
  **Decision (owner, 2026-12-13, evening): the next net on the relabelled 4B data stays 8 x 512** (not 16 x 1024).
  Why (owner): the cost; no sign that the net was clearly limited by its size, it kept improving with more data;
  4x the data; stronger labels (today's engine, database). One pass over 4B = ~60 h of a 5090 (the 1B pass took
  ~15 h), ~$40. Owner's guess: several epochs will gain a lot, "up to 5 on the 4B data" (~$200 for five; no
  direct measurement yet; proposal: decide pass by pass + a local epochs-vs-fresh-data test).
  **Move-score head (owner, 2026-12-13 evening, test queued):** `train_transformer.py --move-value ce|score` = a
  second from-to head that predicts every legal move's label score (default off, bit-identical), next to the
  policy head; validation rows "move scores" / "both heads". Why: size and data alone are estimated to end near
  regret 4, the owner wants 2 to 3. Details and the queued runs: transformer_vast.md.
  **Later the same evening (owner): "Right now I am leaning towards a 16x768"** for that run, within 10 days of a
  5090 (one pass over 4B = 10-11 days, ~$160-180, 118M weights, 4.5x fewer evaluations in the search); a size
  experiment "later on". A leaning, not yet a decision. Background: the 8 x 512's regret fell ~15 % per
  doubling of data (7.3 after 1B), which extrapolates to 4-5 on the 4B plan, not 2. Details: transformer_vast.md.
  **During the relabelling: architecture experiments on the local GPU (owner).** After a look at what Lc0's
  BT nets do, the owner chose two to test: the board-wide input embedding (`train_transformer.py
  --board-embed 64`) and more, smaller heads (`--heads 16`). SwiGLU (`--ffn swiglu|glu`, switch exists) and the
  rest are not tested. Protocol and results: transformer_vast.md "Architecture experiments".
  Before that, the same day: **a 16 x 1024 on the relabelled data; postponed for cost** (one pass over 4B
  ~16-20 days of a 5090, ~$230-290; training locally not worth it). Estimates, what is missing (multi-GPU,
  memory check), the capture-set measurement and a Vast price scan: transformer_vast.md.
  **Chunk reader (2026-12-13):** `train_transformer.py --train-chunks DIR` reads the relabelling run's chunks
  (`data.cN.dhz` packed or raw) in order instead of one file (`Experimental.ChunkedPolicyDataSet`): packed chunks
  are unpacked one ahead with `movegen unpack` and deleted after use (~1 GB of scratch), `--chunk-wait` waits for
  chunks still to come (training next to the relabelling), `--resume` continues in the right chunk. Measured with
  10M-position chunks: switch 20 ms, packed ceiling 0.62M positions/s (5090: 8 x 512 needs 21k). Details and
  checks: transformer_vast.md.
  **int8, measured (2026-12-13, details and table in transformer_vast.md):** post-training int8 of the four big
  products on the final 8 x 512 (PyTorch simulation, `scripts/tf_int8_study.py`): best recipe (per-channel
  prescale, unsigned codes after the GELU, mean offsets, bias correction) picks the fp32 net's top move in
  98.0 % of 100k positions, regret +0.05 +- 0.05, value loss +0.1..0.3 % +- 0.13; naive int8 92.1 %, regret
  +0.32; int8 weights alone cost nothing, the loss is in the activations; fp8 is worse (94.6 %) and cannot run
  on the 3060 Ti. No Elo measurement and no int8 kernels yet. Owner (same evening): a quantisation-aware
  fine-tune is worth testing ("at most having QAT should not hurt if we really stick to int8 inference"):
  switch `train_transformer.py --int8-qat RECIPE --init-from NET`, test on the final 8 x 512 running.
  **Labelling scheme (owner's question, 2026-12-13 evening):** per-move searches against one multi-PV search of
  the root (engine test switches `--children_mpv K`, `--children_same_depth`, `--children_depths`, default off,
  bench unchanged). The owner leans towards multi-PV (every move scored at the same depth; a leaning, no decision).
  Measured on 37,666 positions against deep labels of both kinds: multi-PV with all moves needs about twice the
  nodes for the per-move scheme's accuracy at 1.25k .. 10k per move (regret of the label's best move at 2.5k: 4.39
  against 3.37), its root value is no better (3.35e-3 against 3.23e-3 for the per-move root search, 2.58e-3 for
  the per-move best child); the per-move scheme's sibling scores do come from uneven depths (7 / 8 / 11 plies).
  Whether same-depth labels are easier to learn is tested by a training comparison (12.45M positions labelled
  both ways, files in `TrainingData/mpvtest`). Details: transformer_vast.md "Labelling scheme".
  **Later the same evening (details: transformer_vast.md "Cheaper or better per-move labels"):** 10.7 % of the
  searched move scores (11.9 % of the root values) are only bounds (a search cut off by its node budget inside a
  depth that had failed high / low); they hold about half of the label error, but they are the symptom of unstable
  positions: with the failing depth finished the same moves are as wrong (9.57 -> 9.31e-3). The owner's "finish
  the depth" (`--label_finish`) removes the bounds but costs +41 % nodes; at matched cost the per-move labels get
  worse (regret 3.65 against 3.37), multi-PV gains (4.39 -> 3.99, still behind per move). Most accurate at equal
  cost: no root search (root value = best move's score) + early stop of clearly worse moves, the saved nodes given
  back (regret 3.02 / root value error 2.15e-3 at "300 behind after 25 %", 2.73 / 2.07 at "300 behind after 10 %",
  against 3.37 / 3.23). The training comparison's second label set is multi-PV + finish at matched cost (no
  bounds, one depth). MCTS as the labeller (owner's question): at equal throughput ~10x (5090) to ~30x (3060 Ti)
  smaller than today's label search by match-result estimates; direct measurement queued.
  **Decision (owner, 2026-12-13, 21:45): "I dont think the labels make much of a difference. We should stick with
  finishing the depth though. Lets skip all tests. We add finishing the depth and we remove the search at root."**
  The 4B relabelling keeps the per-move scheme with two engine options: `--label_finish 300` (a search at its node
  limit finishes the depth in progress; no bound labels; cut off only 300 % past the limit, 0.3 % of the searches)
  and `--children_no_root` (the position's value = its best move's score). Budget unchanged (2500,2500,1500,750):
  measured +27 % CPU against the old settings (3,000 positions), so ~23.5 days locally instead of 18.5 (my choice of
  the unchanged budget, not stated by the owner; NODES in relabel.env scales it). Set up: `relabel_chunks.sh` reads
  LABEL_ARGS (relabel.env; part of settings.used), `relabel4b/bin` holds the new engine builds (bench 1842465; the
  old ones in `bin_prev/`). All other label test switches are removed from the engine (multi-PV labels, same-depth
  prototype, early stop, capped windows, finishing only failing depths, diagnostics); the full set is kept as
  `experiments/2026-12-13/labelscheme/label_switches.patch` (applies to the sources before the two options) and in
  the session scratchpad `mpv/backup/all_switches/`. Checked: default labels and labels with both options
  identical to the evening's test build (3,000 positions each); 20,000 positions through `movegen rescore` with
  the options. Cancelled: the training comparison of label sets (labelling stopped at 10M of 12.45M) and the MCTS
  label measurement. **Started 2026-12-14 01:25 on the owner's go** (budget unchanged,
  ~23.5 days; autostart installed; my local GPU training runs wait while it runs). **Net for it (owner,
  2026-12-14, evening, replaces the morning's "8 x 512, possibly 3 epochs"): 16 x 768, ONE pass over the 4B
  (several passes too expensive), on interruptible (spot) machines at about half the price** (estimate ~10-11
  days of a 5090 per pass; memory and speed on a 5090 still to be checked). Training reads the chunks in order
  (`--train-chunks`); a 16 x 768 pass (~380M positions/day) is faster than the labelling (~180M/day), so it should
  start when ~2.1B are labelled, else the GPU waits for chunks. **Changed (owner, 2026-12-15, ~00:00): the net
  stays the current architecture, 8 x 512** (feed-forward 4x, smolgen, flat value head; "going bigger was a stupid
  idea"), after the 16 x 768 ran out of memory on a rented 5090 (32 GB) at batch 2048 at the first step (would have
  needed gradient accumulation). Tests on that 5090 for the 8 x 512 (speed, FP8, learning rate, WSD vs cosine):
  `scripts/tf_5090_tests.sh`. Tools:
  (`scripts/spot_train.sh`, `spot_pull.sh`, `train_transformer.py --ckpt-minutes`; tested with kills).
  **int8 in the MCTS engine's own kernels** (`--q8 1`, NAME.q8 from `scripts/export_q8.py`; the four big products
  per block + smolgen's compress projection): 1,219 -> 1,023 us per batch of 16 (1.19x; 1.34x at batch 64); at
  800 evaluations int8 vs fp16 +6.1 +- 12.0 (396 games); a QAT fine-tune gave nothing measurable (QAT int8 vs
  float control +1.7 +- 10.7, vs post-training int8 +5.2 +- 11.0); int4 and a smolgen restructure were dropped.
  **Structure test (2026-12-14):** at width 256, 12 layers with a 1.5x feed-forward layer beat 8 layers at 4x at
  equal weights (regret 15.85 against 16.22 / 16.25, value loss -3..4 %), 8 layers at 1.5x lost ~1.3 %; in the
  own kernels at width 512 the 12-layer net is 8 % (fp16) / 20 % (int8) slower, the 8-layer narrow one 1.35x /
  1.22x faster. **Owner: no change, the net structure stays (8 x 512, feed-forward 4x, smolgen).** Weight
  averaging exists as `train_transformer.py --avg` (EMA + SWA; untested on a real run).
  **CPU labelling and local GPU jobs one after the other** (2026-12-13): the GPU bridge stalled and a training run
  was killed while a 12-engine deep labelling run ran beside it.
  **Local GPU jobs:** through `scripts/gpu_cap.py 0.6` (4.9 GB limit) and one PyTorch process at a time: the
  owner's PC froze on 2026-12-13 while a study filled the card and other PyTorch test processes ran beside it.
  **int8 / fp8 inference (2026-12-13, survey + proposal; details transformer_vast.md):**
  Lc0 has no released int8 kernels (only TensorRT through ONNX Runtime; its proposed BT6 format carries a
  post-training int8 recipe: four sites per block, per-channel prescale, value-head refit; no Elo numbers). Our
  own kernels can use int8 tensor-core operands on every RTX card (2x the products per instruction, half the
  bytes; expected ~1.5x for the 8 x 512); fp8 needs RTX 40 / 50, not the 3060 Ti. Everything can be tested on
  the finished 8 x 512 without a training run (offline accuracy table, one-product speed test, equal-evaluation
  match through LibTorch), then the kernel path and an SPRT.
  **Own kernels on a rented 5090** (same day): correct; 33k evaluations/s at batch 16 (3060 Ti 15k), 63k at 64,
  73k at 384 = PyTorch's ceiling on that card; in the search at 100 ms 2,990 evaluations per move with batch 16,
  5,070 with 64 (3060 Ti ~1,300), nothing more beyond 64. The owner then planned to kill the Vast instance
  (label-depth test stopped, second pass at step ~26,000; checkpoints and logs copied home).
- **Relabelling includes capture positions (owner, 2026-12-13):** "Once we do some relabeling at a higher node-count
  we will include capture positions as well." = the capture set (CAP1: positions with >= 2 capture options, root
  value + a score per capture; 59.2M training positions) is relabelled at the higher budget together with the
  quiet positions. Single forced captures get no label and need none (owner): the search follows them and takes
  the value of what comes after. Correction of an earlier claim of mine: the value head IS trained on the capture
  set's root values (the capture rows are part of the value loss, 121 per 2,048 quiet rows); 8 x 512 run at step
  430,800: value loss 0.00387 on the capture validation set vs 0.00330 on new.val. So the net can evaluate a
  position with a choice between captures directly: switch `--capture_direct` (see the MCTS paragraph below).
  State at the time: value loss vs the 2.5k labels (10+ pieces) 0.0052, the teacher's own error ~0.0035:
  relabelling is not due yet by the teacher-distance yardstick.
- **Captures for a pure policy player (owner, 2026-12-09, after the first transformer net):** the data has only quiet
  positions and the 128-move encoding cannot describe captures. Plan: keep the existing data; measure with an
  instrumented generator run (same sampling rule as the 1B set: nodes=1500 prob=0.05) the share r of positions with
  >= 2 capture options (and how often "most material" is wrong); generate ~r x 1B such positions (or fewer with a
  higher weight), label every capture option with the usual node budget (new child-move format: from, landing square,
  captured pieces for ambiguous paths), mix them in; policy head from-square x to-square (32 x 32, Lc0 style), the
  quiet targets map from the 128 codes to from -> to.

- **MCTS research engine `DarkHorse-MCTS` (owner, 2026-12-12; `Checkers/CheckerEngineMCTS/`, next to CheckerEngineX):**
  PUCT search with the transformer policy on the GPU (LibTorch from the training venv) and the NNUE value net until
  the transformer has a value head; same match protocol as MainEngine. Build only with `cmake -DDH_MCTS=ON .`
  (target DarkHorse-MCTS, off by default); net export `Training/scripts/export_transformer.py`. First matches with
  the local 8 x 256 test net (MCTS 100 ms, mixed_40_100, TB search + adjudication): vs alpha-beta 1 ms +107 +- 59
  (21 games), vs 10 ms -74 +- 20 (201 games). Policy cache by position (transpositions; default on): SPRT vs no
  cache at 10 ms **H1 +49.1 +- 8.8** (1,026 games). Transpositions merged in the search (graph search, `--dag`,
  default on; node = position + the positions that can still be repeated, so repetitions stay exact): SPRT vs the
  tree at 10 ms **H1 +14.7 +- 5.8** (2,316 games). Default net (owner, 2026-12-12): `Networks/mcts/default.pt` ->
  the 5090 run's 16 x 512 checkpoint (step 29,400). **TensorRT back end** (11.5 from the training venv; used
  automatically on a GPU when NAME.onnx is next to NAME.pt, export_transformer.py writes both; plan compiled per GPU
  at the first start and checked against LibTorch before use, because TensorRT silently miscompiled the policy
  head in its first form): a batch of 16 in 1.82 ms instead of 3.41 ms (16 x 512, 3060 Ti), 1.8x the evaluations
  at equal time; SPRT vs LibTorch at 10 ms **H1 +157.2 +- 12.7** (1,026 games). With all of that, MCTS 100 ms vs
  alpha-beta 10 ms again: -63 +- 18 (201 games): the self-play gains do not carry over. The 5090 run (16 x 512, policy
  only) was paused at step 48,600 (regret 13.6; checkpoint copied locally); **the next 5090 run is 8 x 512 with a value
  head (owner, 2026-12-12)**: flat value head (Lc0), value CE x 1 (Lc0's loss balance; weight 50 hurt the policy) and
  smolgen (local 8 x 256 tests: value loss -10..-14 %, regret 19.1 -> 16.2, no slower). MCTS matches run one game at a time
  (the engines share the GPU). Design, options, checks, ranked ideas: `Training/notes/transformer_vast.md`.
  Evening of 2026-12-12: CUDA graphs (evaluations per move ~2x for the smolgen net), solver with proof distances
  (default, owner; SPRT 10 ms stopped at +3.9 +- 6.2), `--net_value 1` (leaf value from the transformer's value head;
  as good as the NNUE leaf with the 6,000-step test net), default net = the 8 x 256 smolgen test net; vs alpha-beta
  10 ms at 100 ms now -23.5 +- 29.8 (NNUE leaf) / -27.0 +- 21.8 (value head). Transformer value targets are no longer
  clamped to +-500 (`--value-clamp 0` default, owner). cpuct scan at 10 ms: optimum 1.0-1.25 (+5..8 vs 1.5). The
  8 x 512 run (smolgen, flat value head, CE x 1, unclamped values) runs on a second rented 5090 (~15 h, from
  2026-12-12 19:10).
  **Finished 2026-12-13 10:15** (487,535 steps, one pass over the 1B set; net `Networks/mcts/tf8x512_final.*`, snapshot
  `Networks/tf8x512_vs_1b_snap/step487535.pt`). Final validation (embedded NNUE in brackets): value loss 0.00322
  (0.00665), 9+ pieces 0.00420 (0.00824), regret 7.32 (22.02), top-1 93.1 % (87.9 %), CE 1.2465 (1.4546); label
  check 10+ pieces vs the 50k labels 0.00845 (0.01243), vs the 2.5k labels 0.00510 (0.00876); captures regret 3.15
  (most material 56.88). As a pure policy player (one evaluation, no search; 4,001 games each, mixed_40_100): vs
  the NNUE policy net alone **+268.6 +- 10.3**, vs alpha-beta depth 1 **+51.4 +- 7.6** (step 79,200: -60.7), depth 2
  **-11.4 +- 7.1**, depth 3 **-80.2 +- 7.1**: just below a depth-2 search.
  MCTS with the final net and the latest engine at 100 ms vs alpha-beta 10 ms (mixed_40_100, TB search +
  adjudication, 3060 Ti): **-3.4 +- 15.8** (202 games, W-L-D 34-36-132, penta [0 12 79 10 0]; step 102,000 with
  the engine of that time: -24.4 +- 18.1).
  Policy only vs alpha-beta with the node budget of a 1 ms search (2,300 nodes, 8-piece TB search; policy on the
  CPU): **-232.8 +- 7.3** (4,002 games, W-L-D 65-2406-1531); the NNUE policy alone against the same opponent:
  -429.1 +- 12.6 (2 wins). Ladder of the final net as a pure policy player: depth 1 (~35 nodes) +51, depth 2
  (~90) -11, depth 3 (~220) -80, 1 ms (2,300) -233: it plays like a ~100-node search, far below its teachers (value
  labels 2.5k nodes, policy labels in effect ~20k). Details and the label-depth tests: transformer_vast.md.
  **Own CUDA back end (2026-12-13, owner):** `--backend own` = the engine's own kernels (tf_kernels.cu, embedded
  as PTX, driver API only; weights NAME.dht from export_transformer.py); target `DarkHorse-MCTS-own` is built
  without LibTorch / TensorRT (needs only the NVIDIA driver; the route to a small CheckerBoard DLL). The whole
  net is one kernel launch (blocks walk a phase table with barriers). Batch of 16 (8 x 512, 3060 Ti): 1.07 ms vs
  TensorRT 1.15 ms (first version 1.51; second pass 1.24: fp16 partial sums on the tensor units, operands loaded a step
  ahead, results written in whole 32-byte sectors, polynomial GELU; third pass: smolgen's small layers as a side
  track on a few blocks beside the q / k / v product, phases as separate functions because the product needs
  every register, blocks report "done" at a barrier before they read their next op, the next product's first
  weights fetched while waiting there, tokens and results in mapped host memory = one stream operation per
  evaluation); in the engine 12.2k vs 11.9k evaluations/s (1.08 vs 1.10 ms per batch; per move at 100 ms 1,300 vs 1,277);
  more accurate than TensorRT's fp16 plan (largest logit difference to fp32 0.026 vs 0.051, mean 0.0015 vs 0.0042). Self-check at every start. auto = TensorRT, then own, then LibTorch.
  Details, checks, what was tried, the Triton comparison: `Training/notes/transformer_vast.md`.
  **Transformer only (owner, 2026-12-13):** the MCTS engine no longer uses or embeds the NNUE nets (all builds;
  `--net_value`, `--threat`, `--no_mlh` removed; a net without a value head is refused). Quiet positions take value
  and policy from one evaluation; a capture position's value is the minimax over its forced capture sequences of
  the quiet positions behind them (value head, cache, exact results). `--capture_direct 1` (default since 2026-12-13): only
  single forced captures are followed, a position with a choice between captures is evaluated by the net itself
  (10 ms: 166 instead of 149 simulations per search at equal evaluations). SPRT 1 vs 0 (10 ms, [0, 2], net step 410,400, mixed_40_100, TB search + adjudication): **H1 +6.9 +- 3.9** (4,396 games, W-D-L 814-2,855-727, penta [0 271 1573 350 4], LLR 2.97; no decision at my 4,000-game cap, LLR 2.82, then continued on new openings to a bound over all games, `scratchpad sprt_continue.py` = Sprt.h's LLR ported; the 396 added games alone +4.4 +- 13.3). **Default 1 since 2026-12-13** (owner's point: only positions with a choice between captures need an evaluation); `--capture_direct 0` = the full resolution. Capture nodes now cost evaluations (10 ms:
  145 simulations per search instead of 194); `--headroom 8` (default) lets the capture leaves that overflow a
  batch go in the same GPU call (+3.1 % evaluations at 100 ms). Against the build with NNUE capture values (10 ms,
  601 games each, W-D-L): net step 102,000 105-367-129, -13.3 +- 11.3; net step 410,400 117-380-104,
  **+8.1 +- 10.5**. Rule (owner): compare MCTS versions with the latest net; an early net makes the value head
  look worse than it is. SPRT 8 vs 0 (10 ms, [0, 2], net step 410,400, mixed_40_100, TB search + adjudication): **H1 +9.2 +- 4.6** (3,216 games, W-D-L 622-2,057-537, penta [0 195 1133 280 0]); default 8.
  **CheckerBoard DLL of the MCTS engine (2026-12-13):** target `DarkMCTS` (Windows, `-DDH_MCTS=ON
  -DDH_MCTS_NET=NAME.dht`), file `DarkHorse-MCTS-0.1.dll`, 56.6 MB (54.5 MB fp16 weights; lossless coding would
  save at most 15 %, int8 weights half: not decided). Embeds only the weights and the kernels; needs egdb64.dll
  next to it and an NVIDIA driver; without a usable GPU it says "NO GPU SEARCH: reason" and plays the first legal
  move. Own registry key `HKCU\Software\DarkHorseMCTS`; `set hashsize` = search memory (graph + policy cache).
  `-DDH_TEST_REGISTRY=ON` builds `...-test.dll` for "set" tests. Behaviour, build steps and tests:
  `Training/notes/transformer_vast.md`. The DLL in the owner's Windows folder embeds the final net (step 487,535)
  since 2026-12-13 10:24, with capture_direct on since 10:34.

## 8-bit input layer and engine speed (2026-12-02)

- **Decision (owner): the 4B value net is trained with `--ft8`.** `train_value.py` / `train_policy.py
  --ft8` limit the accumulator (input-layer) weights to int8 (-127..127 after x127; QAT forward
  clamps them, export clips them); biases stay int16, file format, NetPack and permutations unchanged.
  The engine (Network.h, `g_ft8_allowed`) checks at load time whether every input weight fits into
  int8 and then updates the accumulator from an int8 copy (AVX-512 and AVX2 paths, bit-identical to
  the int16 path; `MainEngine --ft16` forces int16 for checks). Nets that do not fit (all current
  embedded nets) keep the int16 path, bench unchanged.
- Speed (identical trees): +13.5 % nodes/s on one core, +19.6 % with 14 engines in parallel.
- 1B set, 3 epochs, same settings as Test_B: val loss 0.009174 / 0.008194 / 0.007806 vs
  0.009063 / 0.008115 / 0.007732 (+1.0..1.2 %), value accuracy / regret equal. Net
  `Networks/value2048_ft8_998.5M_2.quant` (1.05 % of the input weights at the limit).
  **SPRT vs Test_B (20 ms, [0,3], 8-piece tablebase): H1 +5.2 +- 3.8** (4,112 games).
- The policy net could follow (8.7 % of its input weights out of range, max 2,461; estimated
  +3..5 % speed); needs a policy retraining, not planned yet.
- Policy cache (removed again, 2026-12-02): exact cache of the policy outputs per thread (full
  position compare, all listed moves stored), bench identical, but slower: -0.9..-1.9 % one core,
  -2.2 % with 14 engines (24 % fewer policy evaluations, but the skipped accumulator updates come
  back as +9 % changed features per update, and the table lookups miss the caches). The hash size
  therefore stays the transposition table alone ("hash is hash", owner: any future per-thread
  cache counts against the hash size; tablebases excluded).
- No gain expected / measured: structured sparsity by game phase (each phase uses nearly all 2,048
  neurons, ~100 active per position), int4 for the hidden layers, Tcheran's sparsity loss
  (our value net: 4.35 % active neurons, 11 % non-zero blocks after permutation; Tcheran 33-48 %).
- Net size (8-bit, speed measured with exactly equivalent nets = identical trees, one core / 14
  engines in parallel): accumulator 4096 wide -31 % / -46 %; hidden layers 64/64 -17 % / -33 %
  (the first hidden layer, 8 MB per process, is expensive). Narrower: 1536 wide +5.5 % / +16 %
  (different trees), but val loss +2.3 % after epoch 1 (run stopped, `Networks/value1536_ft8_998.5M_0`);
  L2 = 16: +4.1 % after epoch 1 (stopped, removed). Decision: keep 2048/32/32. Engine experiment
  builds `MainEngine-avx512-vl{1024,1536,4096}` (DH_VALUE_L1, need --value_file) remain.
- Dual activation (Stockfish/Tcheran style: the next layer gets [c, (c*c) >> 7] of a hidden layer's
  clipped outputs; removed again): free at run time (+0.1 % nodes/s, measured with an equivalent net).
  After the first hidden layer: val loss -2.3 % after 3 epochs (0.007628 vs 0.007806), but SPRT
  vs the 8-bit reference **H0 +0.9 +- 1.5** (24,560 games; below +1.0, no second stage). After both
  hidden layers: -2.9 % (0.007577), SPRT **H0 -0.8 +- 3.0** (6,445 games). Loss differences of a
  few % are worth ~1 Elo or less at 20 ms. Kept: `scripts/check_value_engine.py` (engine vs QAT
  forward pass on the loader's own positions; 0 mismatches = bit-exact).
- Accumulator starting point (not built): the side-to-move accumulator continues from the last
  position evaluated with the same side to move: 5.88 changed features per update (bench depth 20).
  Best of that / last at the same ply / two plies up: 4.90 (-17 %), + four plies up 4.82. That is
  only ~10 % less memory traffic per update (the whole accumulator is read and written anyway),
  ~1 % speed, plus extra cache footprint for per-ply accumulators: not worth the complexity.

## Training on a rented RTX 5090 and the data loader (2026-12-06)

- Vast.ai RTX 5090 (EPYC 9754, ~61 usable cores, PyTorch 2.9.0+cu128, our wheel cp312 works there), value net
  2048/ft8/res8 on a 100M subset: **~405 steps/s at batch 8192 (3.3M pos/s, GPU 87 %)**, **~277 steps/s at 16384
  (4.5M pos/s, GPU 93 %)**; the PC (3060 Ti, rescoring running) does 64-86 steps/s = ~4.7x / ~6.5x. 4B value net,
  15 epochs: ~5 h at 8k on a 5090 instead of ~20 h. Batch 16k needs a quality test first (LR 7e-3 = sqrt scaling).
- Loader (PolicyBatchProvider, PC busy with rescoring): fill_compact 0.48 ms per batch within a shuffle buffer,
  0.82 ms (~1,200 batches/s) over several 5M buffers incl. waits for the next buffer; fill_value 0.10 ms. The 2.6 ms
  in the November notes is outdated. A parallel fill (copy the batch's records, rayon over chunks, bit-identical) was
  SLOWER (0.7-0.9 ms compact, 0.3-0.6 ms value: the copy and thread coordination cost more than the cheap decode)
  and was reverted. The loader is not the limit on a 5090, also not for policy data.
- Precision: the training uses TF32 by default (`--precision tf32` = set_float32_matmul_precision("high")); exact
  for QAT, because TF32 represents integers up to 2048 and all operands are < 128 (sums in fp32). bf16 matrix
  products (tested 2026-12-06, removed): exact only with fp32 OUTPUT (bmm out_dtype; a plain bf16 bmm rounds the
  result), needs a custom op for torch.compile; bitwise identical forward, but on the 5090 SLOWER than TF32
  (8k: ~330 vs ~390 steps/s, 16k: ~197 vs ~274; the custom op blocks fusion, extra casts/copies).
- Prefetch: the background thread now prepares 2 shuffle buffers ahead (`DH_PREFETCH_BUFFERS`, default 2;
  was 1), bit-identical batches. Full speed 1,121 -> 1,281 policy batches/s, longest wait 449 -> 322 ms; at a
  5090-like pace (2.5 ms per step) no difference (307 vs 309 batches/s). Costs one more buffer of RAM
  (~300 MB for policy files). Installed in ~/training; backup of the old wheel: Rust/wheels/*before-prefetch2.whl.bak.

## Training without tablebase positions (2026-12-06, running)

The value net never evaluates quiet positions with <= 8 pieces in play (evaluate() probes the database first,
the quiescence search only evaluates quiet positions); they are 28.2 % of the training data. New options
(train_value.py, Rust loader, bit-identical without them): `--min-pieces 9` skips them while the shuffle
buffers are built (an epoch keeps its number of batches); `--low-keep P` keeps a random share P of them
(0.2 -> 7.3 % of the batches; like loss weight 0.2 without computing the rest). Validation stays unfiltered.
`scripts/tb_eval.py`: static eval (engine, no database) against the exact 8-piece database result.
Reference (nets trained on these positions, 52,017 database positions of new.val, margin 50): embedded 96.1 %,
res8 96.0 % right; ahead/behind by >= 2 pieces 100 %; hardest: level 4 vs 4 won/lost ~89-91 %, drawn 3 vs 4
59-63 %. Run `value2048_res8_minp9_ft8` (3 epochs 1B, as value2048_res8_ft8 + --min-pieces 9) with
tb_eval + compare_nets afterwards (exp_logs/minp_chain.sh, minp_tb_eval.txt, minp_compare.txt).
Next (owner): experiments on a rented 5090 (low-keep 0.2, ...); 1B value-only file prepared as
TrainingData/train1b.value.samples.zst.

## Packed sample files (`movegen pack`, 2026-12-06)

`movegen pack IN.pol1 OUT.dhz [threads] [block=8000000] [verify=0|1]` / `movegen unpack IN.dhz OUT.pol1
[threads]` (`Training/Rust/src/Pack.rs`): lossless, byte-identical compression of POL1 files (value and
policy data) for uploads and buckets. Binary range coder with adaptive bit models (hashed context table,
16-slot cache lines); the board square by square (occupied / colour / king; context: diagonal neighbours,
square two rows back, previous square, pieces / white pieces / kings placed so far), the value as a 16-bit
tree with a material context, the constant fields as "same as before", children bytewise. Blocks are
independent (parallel), each with record count, length and FNV-1a checksum; pack decodes every block again
and compares (verify=1 default). Value data (9M records of the 1B file): **5.54 bytes per record**
(19 raw, zstd -9 9.27, zstd -19 8.36, xz 8.29), i.e. 4B ~22 GB instead of ~37 GB with zstd -9; policy
file new.val: 49.9 MB vs 62.7 MB (zstd -19). Speed per thread ~430k records/s pack, ~375k/s unpack
(memory bound; 4B with 16 threads ~11 min unpack, ~25 min pack with verification). Board model studies
(9M records): all context variants (piece counts first, real diagonals, ...) end at 37.8-38.0 bits per
board, endgames are not much cheaper (7-8 pieces 4.5 bytes, 13-16 pieces 4.9: kings anywhere carry
information); context mixing might give 5-10 % more at much lower speed, not done. The binary needs
glibc 2.39 (Ubuntu 24.04).

## Opening book (drop-out expansion, 2026-11-30)

- Generator `cmake-build-debug/BookGen` (`Training/BookGen.cpp`), run from `cmake-build-debug/`:
  `BookGen run WORK ../Training/Positions/book_roots.txt WORKERS [nodes=2000000 ply_cost=1
  units_per_ply=10 max_ply=60 min_pieces=12 max_abs=400]`. Workers are `MainEngine
  --book_worker` processes (every child of a position searched with the node budget).
  Expansion cost = plies + (best value - move value) / units_per_ply; cheapest first.
  Resumable at any time (`WORK/expansions.log`, append only; lock file); `WORK/status.txt`
  is updated every 30 s. `BookGen status WORK ROOTS`, `BookGen export WORK ROOTS
  OUT.dhbook [margin=50]`, `BookGen dump` + `Training/scripts/bookgen_check.py`
  (independent check of values and costs).
- Roots (owner): start position, 174 ACF 3-move ballots, 144 11-man starts (`free=2`:
  the two ballot plies cost nothing). Leaf budget 2M nodes (owner).
- Book file `.dhbook` (`Book.h`): separate download, never embedded; books go to
  `Training/Books/` (ignored by git). MainEngine: `--book_file F --book_level 1..3`
  (all kinds / good / best moves = within 25 / 10 / 0 units of the best), off by default;
  `--book_probe FEN`. CheckerBoard DLL: `DarkHorse.book` next to the DLL, level via
  CheckerBoard's Engine -> Book menu (`set book N`, saved in the registry, default 0).
- **Book use = move filter (default since 2026-12-10, owner; MainEngine and the DLL):** the book only narrows
  the root moves to those within the level's margin of the best book move, the engine searches them and picks
  (one such move: played at once; `set_root_filter` in GameLogic). `--book_filter 0` = the old random book move.
  Why: 45 % of all book scores and the best score of 82 % of the positions are EXACTLY 0 (the workers search with
  the 8-piece database, and in 11-man ballots the 2M-node searches find exchange lines into drawn database
  endings), so level 3 ties 3-8 moves, often sharp lines that are drawn only with precise play. No bias between
  expanded and once-searched moves (mean +0.7). Tests (book `DarkHorse_85k.dhbook`, 85,877 positions, 4.2 MB,
  level 3, vs the same engine without a book, TB search + adjudication): random book move, 20 ms, ballots_cb
  **H0 -3.9 +- 3.5** (1,623 games); filter, 20 ms, ballots_cb +0.8 +- 1.6 (4,953 games, stopped); filter, 50 ms,
  ballots11_cb +0.8 +- 0.8 (12,152 games, penta [0 95 5854 123 0], stopped): no clear gain at this size.
  **Book file selector (2026-12-11, after the 1.1 release; not in 1.1):** the DLL answers CheckerBoard's
  "set bookfile PATH" / "get bookfile" (Engine -> Options -> More Options, file selector as for Kingsrow; path in
  the registry as DarkHorse_book_file, may contain spaces or quotes; empty = the default again). Default file
  (owner): **DarkHorse.odb** next to the DLL (the extension CheckerBoard's selector shows), DarkHorse.book (the 1.1
  name) if only that exists; book downloads from now on are named DarkHorse.odb;
  the book is reloaded at its next use, and getmove reads it under cb_book_mutex. Why: users did not get the 1.1
  book loaded (attached as DarkHorse_tiny.dhbook, the DLL only looked for DarkHorse.book). CheckerBoard's dialog
  filters *.odb. Tested with a DH_TEST_REGISTRY DLL (harness): default path, path with spaces, quoted path,
  missing file ("no book (... cannot open)"), reset to the default.
  Start files: `Positions/ballots_cb.book` (174 3-move ballots + the 2,253 drawn 11-man ballots = CheckerBoard's
  sets), `ballots11_cb.book` (the 2,253 only). Book size ~49 bytes per position; the run makes ~6,100 positions
  per hour (15 workers); each further ply after the ballot costs ~2.1x the positions of the last.
  For comparison (CheckerBoard engines folder): Kingsrow `Kingsrow.odb` 47.7 MB (3-move) + `11-man.odb` 15.9 MB,
  Cake 1.89f `book.bin` 9.6 MB (216 3-move openings); formats differ, position counts unknown.
- **Focus on hard ballots (owner, 2026-12-10):** roots may carry `bonus=B` (the root starts at cost -B, its lines are
  expanded ~B plies deeper; checked with bookgen_check.py: 0 cost mismatches on 435,455 positions).
  `Positions/book_roots_focus.txt` = book_roots.txt + the 13 ballots lost to Kingsrow (bonus 8) + the rest of
  Gilbert's top 100 by |difficulty| (88 ballots, bonus 4); 12 of the 13 losses are in the top 100. Before: five of the eight had only 3 book positions (the main line), a typical
  top-100 ballot ~35 positions / 6 plies. Estimate (~2.1x positions per ply): ~100k positions for the losses + ~60k
  for the others, ~1 day. To start after the Kingsrow match (book run paused at 92,867 positions), with any further
  lost ballots added at bonus 8.

## Data pipeline

1. **Generate** (self-play, positions sampled from the search trees):
   `movegen generate <book> <out.samples> <workers> <max_samples> [nodes=N] [time=MS]
   [prob=P] [cap=N] [bands=a,b,c,d] [dedup=1] [depth=D] [bloom_fp=P]`
   Defaults reproduce the old generator (1 ms per move, up to 2500 positions per game,
   no filter). Candidate for new data (tested, not yet decided):
   `nodes=1500 prob=0.05 cap=300 dedup=1` (~170 positions per game, ~2x slower per
   position, far less correlated). `bands` = keep factor by |static eval| <=50 /
   51-200 / 201-400 / >400 (opt-in experiment, see data_distribution_findings.md).
   Book: `Training/Positions/tiny.book` (first line is skipped).
   **Cloud / large runs:** `Training/scripts/cloud_generate.sh OUTPUT WORKERS
   MAX_SAMPLES [options]` builds the opening book `tiny_plus4.book` first if it is
   missing (`movegen book`: tiny.book + 2 + 2 plies, +-55 cp at depth 1, 5.5M openings,
   ~4 min, deterministic; not in git, ignored) and then generates with the default
   options `nodes=1500 prob=0.05 cap=300 dedup=1`. Why the bigger book (pilot
   2026-11-25, 7M positions each): 1,000 openings reused ~47x (= 3B with tiny.book)
   lose 24 % of opening positions (>=17 pieces) as duplicates vs 1.6 % with fresh
   openings; tiny_plus4.book gives ~3 uses per opening for 3B. Endgame (<=8 pieces)
   duplicates are ~23.5 % regardless of the book. Book piece distribution:
   tiny_plus4 18: 39 %, 20: 44 %, 22: 8 %, 16: 3 % (tiny.book: 20: 47 %, 22: 42 %,
   18: 7 %). Open experiment: a small share of shallower openings (the plies between
   drawbook.book and tiny.book are never sampled).
   **11-man ballots in the book (2026-11-28, owner):** DarkHorse lost CheckerBoard games
   against Cake only from 11-man ballots (one man per side removed); such positions are
   missing in the data. `Training/Positions/ballot11_all.book` = all 144 11-man starts
   expanded by 6 and 8 plies (`movegen book ... 2 -80 80` four times), 424,389 openings.
   The local run's `tiny_plus4.book` now contains them evenly after line 2.3M (11.7 % of
   that part, ~8 % of the run's games); original kept as `tiny_plus4_noballot.book`.
   Cloud runs build tiny_plus4.book without ballots unless BOOK= points to a mixed book.
2. **Dedup / split / chunks**: `movegen dedup <in> <out>`,
   `movegen split <in> <train> <val> <frac>`, `movegen chunks <in> <prefix> <n>`.
3. **Rescore** (labels, POL1 format = root + children):
   `movegen rescore <in> <out> <workers> [A,B,C,D]` - root value without MLH, child
   scores (policy labels) with MLH; node budget per searched position by pieces
   >=17 / 13-16 / 9-12 / <=8, default 2500,2500,1500,750 (deterministic, no nps
   calibration needed). `movegen vrescore ...` = root value only (value-net data, much
   faster). The engine must print the `no_mlh` banner (new engine only).
   **Cloud / large runs (owner's plan, 2026-11-25):**
   `Training/scripts/cloud_rescore.sh INPUT WORKDIR WORKERS [CHUNK_M=50] [BLOCK_CHUNKS=10]`
   first splits off a NEW validation set (VAL_POS, default 2.5M, hash split by
   position = never in both sets) and rescores it (`val.children.samples` +
   `val.ready`), then splits the rest into 50M RANDOM chunks (`movegen chunks ... random`:
   each chunk is a random sample, no dedup drift along the file), rescores them one by
   one and keeps them (a crash loses at most one chunk; rerun the same command to
   resume). Once, after 10 chunks, it builds a merged + shuffled 500M early training
   file `WORKDIR/block.children.samples` (+ `block.ready`) for first checks; at the
   end it builds the full shuffled training file `WORKDIR/train.children.samples`
   (+ `train.ready`). Merging/shuffling happens in the cloud, locally only the finished
   files are needed (3B ~147 GB). `COMPRESS=9` also writes `.zst` files (zstd level 9
   saves ~45 %, level 3 ~40 %, level 19 ~50 % but very slow). Options in the script
   header. Cloud disk for 3B: plan ~600 GB.
4. **Merge + shuffle**: `python3 Training/scripts/merge_policy_files.py OUT IN...`,
   then `movegen pshuffle OUT OUT.shuf`.
5. **Train**: e.g. `train_policy.py --train X --val
   reservoir-full.val.children.samples --l1 1024 --label-mode soft --temperature 20
   --max-epochs 8 --lr 5e-3 --schedule cosine --warmup 0.01 --run NAME`.
   Value net: `train_value.py --train X` (target = stored root value).
6. **Evaluate / SPRT**: `MainEngine --policy_file NET --policy_scale S --policy_eval
   VAL` (offline metrics incl. pmax/entropy), then SPRT vs the embedded net
   (`--opts1 policy_file=/abs/NET POLICY_SCALE_X100=225`).

Data files (local machine): `/mnt/c/TrainingData/`; current training set
`reservoir-full.train.cum8.children.samples` (199.9M positions, shuffled),
validation `reservoir-full.val.children.samples` (all runs up to the 200M nets).
**Validation decision (owner, 2026-11-25):** with the new generated data (500M block,
3B) a NEW validation set from that data is used (made by cloud_rescore.sh), and ALL
nets, old and new, are re-evaluated on it (`cmp_policy.py`-style int8 eval or engine
`--policy_eval`). Not a perfectly fair comparison (old nets never saw the new
distribution; new positions overlap the old val set by ~0.4 %), but Elo (SPRT) is the
final judge anyway.

## Cloud run (spot instances): one command

`Training/scripts/cloud_pipeline.sh WORKDIR WORKERS TOTAL` (e.g. TOTAL=1500000000)
runs everything and can be restarted at any point (lock file against two copies):
generation in resumable 50M pieces (`cloud_generate.sh`, opening book built if missing,
final dedup across pieces) -> `cloud_rescore.sh` with 10M chunks (spot default; an
interruption loses at most one piece or chunk) -> new validation set, early 500M block,
full training file. Requirements: WORKDIR on a PERSISTENT volume (spot instance
disks are usually wiped), current engine in Training/Rust/MainEngine, movegen built,
`@reboot` crontab entry with the same command (see the script header). Tested
2026-11-25 with forced kills during generation, rescoring and an interrupted merge:
resumes correctly, no duplicates, no train/val overlap, block is a subset of train.

## Cloud machine notes (many cores)

- Memory per process: rescoring worker ~100 MB (64 MB hash), generation worker ~50 MB,
  match engine ~55 MB (2 per parallel game). Plan RAM accordingly.
- `movegen` and `Train` raise the open-file limit themselves (fixed 2026-11-25; before,
  `Train` hung with >~120 parallel games under a 1024 limit).
- Time-based matches on SMT machines search fewer nodes per move: run
  `Training/bench_parallel.sh` on both machines and scale `--time`. Rescoring and
  generation with node budgets are machine-independent.
- Hard-coded paths in scripts (`/mnt/c/TrainingData`, `/home/leaguerobin/...`) must be
  adapted.
- Bloom filters are sized per job (since 2026-11-25): `generate` uses
  max_samples x 1.1 entries at `bloom_fp` (default 1e-3, ~1.8 bytes per entry:
  3e9 positions ~6 GB); `movegen dedup <in> <out> [expected] [fp]` sizes for the input
  file (18 bytes per sample) at fp 1e-4 (~2.4 bytes per entry: 3e9 ~7.2 GB). Both
  print their filter size at the start.

## Current state (2026-11-25)

- **New embedded value net (2026-12-06): residual 8-bucket net `value2048_res8_r1b40`** (the "rehearsal":
  40 epochs on the same 1B data and labels as the old embedded net, 4B recipe: `--ft8 --residual
  --res-buckets 8 --min-pieces 9 --batch-size 16384 --lr 1e-2 --schedule cosine --warmup 0.01 --avg
  --swa-start 0.8`, run on a rented RTX 5090; SWA weights of epoch 39). Validation (4B run's set, 9+
  pieces, `val4b_9plus.samples`): SWA 0.008839 / EMA 0.008844 / normal 0.008988 vs the old embedded net
  0.009307 (-5.0 %). SPRT vs the old embedded net (20 ms, [0,3], mixed_40_100, 8-piece TB search for both,
  TB adjudication): **H1 +3.7 +- 2.9** (7,181 games). Embedded as `value2048_res8_r1b40.dhn` (NetPack
  format DHN5 = residual layout, 9.46 MB -> 6.23 MB) + `.perm` (non-zero blocks 86.4 -> 61.8 of 512,
  bench bit-exact with and without it on AVX2 / VNNI / AVX-512 / portable). `DH_VALUE_RES` defaults to
  8 now (MainEngine, -vnni, -avx512, the Dark DLL); plain-net builds: `MainEngine-avx512-plain` (new),
  -vl*, -dual, -vb* set DH_VALUE_RES=0; the control page maps plain value nets to -plain. Bench 2058299.
  The 4B net (same recipe, 15 epochs) is compared against this net: its SPRT measures the gain from the
  new data and labels alone.
- **New embedded value net (2026-12-07): the 4B net `value2048_res8_4b`** (= value4b_res8_lk01 SWA epoch 14) with its
  own tune `full_4b` (VALUE_SCALE tune 600 it -> stays 100; full SPSA 4000 it from the full_rehearsal values, 10 ms;
  61 values in types.h, 47 changed). Why (owner): with tablebases about equal to the rehearsal net (SPRTs [0, 2]: -0.3,
  -3.8, own tune vs own tune -1.7 +- 2.6; combined ~-1.6 +- 1.7), but WITHOUT tablebases ~100 Elo stronger: vs the
  November engine github-6f18d6d (1 ms, drawbook, no TB for either, played out, ~11,300 games each) rehearsal +
  full_rehearsal **-54.9 +- 3.5** (21 % of games ended differently from the database value of their first <= 8-piece
  position), 4B + full_4b **+44.9 +- 3.0** (5 %). The minp9 rehearsal net cannot judge <= 8-piece endgames without a
  database; low-keep 0.1 fixes it. Rule: value nets keep `--low-keep 0.1` (never plain --min-pieces 9).
  Embedded as value2048_res8_4b.dhn (DHN5, 9.46 MB -> 6.24 MB) + .perm (non-zero blocks 88.1 -> 61.7); bench 1744095
  on AVX2 (pair and one-group path), VNNI, AVX-512 and portable = the previous build with --value_file + the 61 values.
- **Label check (2026-12-07, `TrainingData/labelcheck/`):** 1M random 4B positions relabelled (value only, 9-piece TB)
  with node budgets x1..x20 of 2500,2500,1500,750. Against the EXACT 10-piece database result (139,736 positions,
  margin 50): old labels 96.2 % right (loss 0.00476), current engine x1 96.2 % (0.00481; engine strength does not
  matter), 4B net x1 95.6 % (0.00461), x2 97.0 % (0.00377, -22 %), **x4 = 10k 97.6 % (0.00292, -39 %)**, x8 98.1 %
  (-53 %), x20 98.6 % (-67 %). The 4B net's STATIC eval on the same positions: loss 0.01325, 89.6 % right, i.e. the
  2.5k teacher is ~2.9x better than the net (an earlier note compared it with tb_eval's 95-96 % on <= 8-piece positions,
  a different test: wrong). So 4x data did not help because the net had learned what it can from these labels. Middlegame vs the x20 search (inflated, same-engine correlation): x4 -58..-62 %. Cost per 1M
  positions (14 workers): x1 51 s, x2 87 s, x4 168 s, x8 329 s, x20 793 s; 1B at x4 ~47 h. Proposed next: 1B random
  4B positions at x4, then the 40-epoch recipe with --low-keep 0.1, its own tune, SPRT [0, 2].
- **SPSA `full_rehearsal` embedded (2026-12-07):** 8000 iterations, all 61 tunable parameters, 10 ms, mixed_40_100,
  r_end 0.002, 8-piece TB search + adjudication, with the embedded rehearsal net (224,004 games, 4 h 22 min).
  Verification SPRT tuned vs old values (20 ms, [0, 2]): **H1 +7.2 +- 4.0** (2,768 games). Largest moves: LMR_FACTOR_X100
  68->55 (less LMR), SE_MIN_DEPTH 6->4, SE_EXT_FP 1357->1230, LMR_NOT_IMPROVING_FP 1083->1212, LMR_TTPV_FP 843->707,
  RAZOR_QUAD_X4 39->31, LMP_TAIL_2/5 57/14->63/20, LMP_TAIL_6 8->1 (at its lower limit), QS_BLEND_W 434->491,
  TT_DEPTH_WEIGHT_X8 38->46. All values in types.h incl. the precomputed LMR table and LMP masses (the DLL does not
  call apply_params); bench 3400119 = old build with the tuned values as options.
  4B net vs the default with the tuned values on BOTH sides (20 ms, [0, 2]): **H0 -3.8 +- 3.5** (4,031 games).
- **4B value net (2026-12-06/07): SPRT H0.** `value4b_res8_lk01` (15 epochs on the 4B set, `--min-pieces 9
  --low-keep 0.1`, else the rehearsal recipe; rented RTX 5090, ~15 min/epoch): SWA epoch 14 val (4B set, 9+)
  0.008304 vs the default 0.008839 (-6.1 %), but on new.val (old labels, 9+) only -1.4 % (0.008230 vs 0.008348;
  regret 13.57 vs 13.82): most of the -6.1 % is label home advantage. 11-man set (83,440 ballot positions,
  `TrainingData/ballotval/ballot_9plus.children.samples`): loss -1.1 %, regret 15.82 vs 15.97. tb_eval
  (static vs 8-piece database) 95.6 % right vs 93.0 % for the default (low-keep works). SPRT vs the default
  (20 ms, [0, 3], TB search + adjudication): **H0 -0.3 +- 2.7** (6,785 games). Not embedded. Lesson: judge
  new data on a validation set with labels of a different pipeline. Second rescoring with this net: on hold.
  Long SPSA `full_rehearsal` (8000 it, default net) + verification SPRT [0, 2] queued after it.
- **minp9 nets are weak without a tablebase (2026-12-06):** match vs the November engine github-6f18d6d
  (1 ms, 14 games): both without tablebase, played out **-45.3 +- 3.5** (11,285 games; 20 % of the games
  ended differently from the database value of their first database position); new engine with 8-piece
  tablebase search, played out +50.8 +- 3.6; with tablebase adjudication +63.4 +- 2.8. `tb_eval.py`
  (static eval vs the 8-piece database, 26,054 positions, margin 50): old embedded 96.1 % right (won / lost
  mean eval +455 / -474), all positions (x01) 96.0 %, `--low-keep 0.1` (x15b) 95.4 % (+453 / -471), 0.2
  95.4 %, minp9 (x02) 92.8 % (+278 / -259), new embedded rehearsal net 93.0 % (+252 / -223; 4 vs 4 lost
  only 43 % right): without the positions the net is miscalibrated in endgames. **Decision (owner): the
  4B run uses `--min-pieces 9 --low-keep 0.1`** (run `value4b_res8_lk01`, started 19:55; the minp9 run was
  stopped after ~1 epoch). Cost on 9+ positions ~0.6 % loss (x15b -1.3 % vs x02 -1.9 % against x01).


- **Bucket schemes and MoE (2026-11-29/30, decided: keep 128 buckets = B):** value nets, 3 epochs on 1B,
  compared with B (central-square pattern, 128). Node SPRTs (6000 nodes, [0,3]): C 12 -18.9, D 32 -15.9,
  E 36 -10.2, F 256 (B x phase) -0.6 (all H0); G 256 (B x kings on the board) +5.9 +- 4.1 and I 512
  (B x 4 piece bands) +4.4 +- 3.3 (H1). But larger bucket layers are slower (G ~12 % fewer nodes/s, alone
  and with 14 parallel engines alike; C/D/E 6-10 % faster): time SPRT G vs B (20 ms) -0.5 +- 3.4 after
  6595 games, so no gain at equal time. A 40-epoch G run led the embedded net's run by ~1.4 % loss
  (stable from epoch 3); paused after 10 epochs (Networks/value2048_G_1B40_998.5M_ckpt). Engine builds
  -vbN / -pbN for scheme IDs 1, 12, 32, 36, 2561 (F), 2562 (G), 512 (I) remain (Position::bucket_index).
  MoE (learned router instead of buckets) tried in four variants (from scratch; upcycled from B top-1;
  top-2 with router lr x0.01): never better than B (top-2 upcycled: 1.9 % worse than B trained on with
  the same schedule); removed from the code. Untested idea: "G light" (first expert layer by B, only the
  small layers split by kings) to keep B's speed.


- **SPSA run 6 embedded (2026-11-29):** 3000 iterations on `mixed_70_150.book` (10 ms, 61 parameters incl. the
  finer _X4/_X8/_FP versions), verification SPRT of the tuned values vs the old defaults **H1 +3.6 +- 2.8**
  (7632 games, 20 ms, [0,3], mixed book). Direction: more cautious pruning (RFP_SLOPE 36->41, RFP_IMPROVING_X4
  24->19, PROBCUT_IMP_RED_FP 1021->1126, RAZOR_QUAD_X4 44->39), stronger extensions (SE_EXT_FP 1268->1357),
  MLH_BONUS 256->240. Bench signature now 1267152. MLH net permutation embedded (sharing_mlh_25.perm, bit-exact).
- **Policy net 1B40 (2026-11-29):** 40 epochs on the 1B cloud data; epoch 39 beats the embedded 500M net on
  every offline metric (new val: regret 22.07 vs 22.35, tie10 0.8795 vs 0.8789, CE 1.3727 vs 1.3788). One-parameter
  scale tune (600 it, r_end 0.02, new defaults): POLICY_SCALE_X100 224 -> 248. SPRT vs embedded (20 ms, mixed book,
  [0,3], scale 248): **H0 -9.2 +- 6.4** (1258 games). Same calibration as the embedded net at scale 2.24
  (pmax 0.577 vs 0.580, entropy 1.051 vs 1.047). Not embedded.


- **New embedded value net (2026-11-28):** `value2048_1B40` (40 epochs on the 1B cloud data,
  `value2048_1B40.dhn` + `.perm`, permutation 83.1 -> 55.6 non-zero blocks): SPRT vs the old
  embedded net (`buckets1024_107`) **H1 +2.5 +- 2.0** (15968 games, 20 ms, [0,3]). First new
  value net that beats the old one. Bench signature now 1291231.
- **New embedded policy net (2026-11-27):** `policy_500M_40ep.quant` (+ `.perm`), trained 40 epochs on
  the 500M cloud block, with 38 SPSA-tuned search defaults and POLICY_SCALE_X100 224:
  verification SPRT vs the previous engine **H1 +6.8 +- 4.5** (3059 games). Bench signature now
  1265231. The value net is still the old embedded one (new value nets so far ~ -4 Elo).
- Policy net trained on 200M positions (`Training/Networks/exp_D200_cos_8ep_199.9M_7.quant`,
  8 epochs): int8 val regret 25.60 / tie-aware top1 0.8596, better than 100M with 8
  epochs (26.58) and 100M with 150 epochs (26.25). More data beats more epochs.
  SPRT vs the embedded net (20 ms [0,3], scale 225) stopped by the owner after 9786
  games: Elo +1.6 +- 2.5, LLR 0.11, no decision (100M net: +0.9 +- 2.9). Not embedded.
- Rescoring of chunks 9-10 was dropped (owner); the next data comes from the reworked
  generator.
- Value net: training pipeline ported and verified, MLH-free value labels decided; plan
  and experiment list in `Training/value_net_plan.md`, data analysis in
  `Training/data_distribution_findings.md`.

## Next steps (owner's plan)

1. Post-training plan for the policy net: 1-parameter POLICY_SCALE SPSA,
   full SPSA run 4 with POLICY_SCALE_X100 fixed, verification SPRT.
2. Experiments on the 200M set before generating a lot more data (value net: data
   scaling, positions per game, label budget, eval-band resampling).
3. Target size now **1.5B positions** (owner, 2026-11-25; no large cloud machine
   available): 7.5x the 200M set, ~1.6 uses per opening with tiny_plus4.book, final
   file ~73 GB (~40 GB zstd), cloud disk ~300 GB. Generate new data on a cloud machine with the reworked generator (settings from
   step 2), rescore with the new engine and node budget.

## From-to NNUE policy net (2026-12-19, owner)

Run `pft_r740f19` (local 3060 Ti, started 10:20, 40 epochs ~25 min each, end ~04:00 on 2026-12-20): the embedded
net's recipe (1024 wide, --ft8, soft T=20, cosine 5e-3, --avg --swa-start 0.8) + `--ft-head` (1024 from-to outputs)
+ the capture set at 5.9 % (`cap.train.cap1`), on the relabelled chunks 1-74 (749.4M positions incl. the 19+ set
spread through at 1.3 %: `TrainingData/pft/train_c1-74_f19.children.samples`, `make_train.sh`); validation = the
relabelled 4B validation set + cap.val.cap1. Capture rows are read as one random window per batch of the shuffled
capture file (scattered memory-mapped reads cut the speed to 1/6). **Decision (owner): the net is adopted even if it
only passes a non-regression test** (completeness: the embedded net cannot judge captures; no Elo gain expected).
Comparison sets: `TrainingData/polcheck/deep40k.pol1` (40,000 new.val positions with 50k-node labels, neither net
trained on such labels; embedded: regret 25.09, top1 tie10 91.6 %, blunder 6.3 %, CE 1.662), new.val (favours the
embedded net), the tactics set, captures vs the engine's rule (most material, king 14 / man 10: regret 56.9, top1
72.0 %, blunder 21.7 % on cap.val; epoch 1 EMA 15.9 / 92.9 % / 4.7 %).
**Score clamp (2026-12-19):** the first run was clearly worse in its first choice than the old run at the same epoch
(deep40k regret 32.0 vs 27.2 after epoch 1, CE better); not the from-to head or the captures (128-output control
without captures alike, 32.5) and not the position distribution (deep labels on the relabelling's own validation
positions, `deep40k_rv.pol1`: same gap). Cause: proven database results (+-10,2xx; 33 % of the relabelled positions
have one as their best move, 1B set 1.5 %), which the soft target separates from search scores the net cannot tell
apart. `train_policy.py --score-clamp C` (scores clamped before the target; NNUE trainer only) and `--skip-decided S`.
Control epochs (128 outputs, no captures), deep40k / deep40k_rv regret after epoch 1: none 32.50 / 29.50, clamp 250
29.82 / 27.39, **clamp 500 29.71 / 27.24**, clamp 1000 32.11 / 29.50, clamp 500 + decided positions skipped 32.26 /
28.70; old run 27.24 / 25.96. Main run restarted with `--score-clamp 500` as `pft_r740f19c` (13:10, ~40 x 26 min);
the first run (`pft_r740f19`, 4 epochs) is kept.

**Policy targets on the relabelled data (2026-12-22, owner; one epoch each = 749.4M positions, 128 outputs, `pctl128c` = the +-500
clamp as baseline; scripts + logs `TrainingData/pft/target_tests*.{sh,txt}`):** columns regret deep40k / deep40k_rv, policy-only
match against the baseline (6,010 games, WLD + DTW, no adjudication), won endgames of 1,000 without a database.
baseline 29.71 / 27.24, -, 31; the same again 29.08 / 26.83, +7.3 +- 7.1, 30 (= run-to-run noise ~0.5 regret, several Elo);
`--score-squash 250` (C tanh(s/C)) 28.95 / 27.08, +1.3 +- 7.0, 32; `--decided-temp 4` (temperature up to x5 in decided positions)
28.77 / 26.49, -2.7 +- 7.2, 29; proven moves with <= 6 pieces ordered by DTW (`Checks/pol1_dtw.cpp`; <= 7 pieces: 90k positions/s, too
slow) 28.87 / 26.89, +5.3 +- 7.0, 43. No fix beats the unchanged repeat: the clamp stays, the switches are off by default.
**The old 1B set with the same number of positions (`--train-limit 749412017`, clamp 500): 28.67 / 26.69, +3.6 +- 7.1: with the clamp the
two data sets are level for the small net**; the earlier "old run 27.2" had 998M positions in its first epoch. So the data does not
explain why reh_dtest_final is ~54 Elo weaker than tf8x512_final as a policy player; open: learning rate schedule (constant + short
decay against cosine), SOAP against Muon, board mixing, value weight (not re-tuned on the new data), all untested for the policy.

## DTW / MTC databases at the root, 12 pieces (2026-12-22, for release 1.2)

- `EndgameRoot.h` (`db_root_move`): a won or lost ROOT position in a DTW or MTC database is played from it at once:
  shortest win, longest loss. The search itself still uses the WLD database only. Used by the alpha-beta engine, the MCTS
  engine and both policy players (MainEngine `--policy_only 1`, MCTS `--evals 1` / the DarkHorse-Policy DLL). Draws, and
  for MTC losses close to a conversion, go to the normal search / policy.
- Policy players in a drawn WLD position (owner): the net picks among the moves that keep the draw, like the book filter
  (`db_keep_moves`; the same for wins without a distance). 3,000 drawn positions with a losing move, NNUE policy: 159
  draws thrown away without the database, 0 with it. MCTS version checked too.
- Linux: `--tb_path WLD_DIR --aux_path DIR` (type found automatically). DLLs: CheckerBoard's auxiliary database (`mtcpath`,
  `enable_mtc`, `check_mtc_dir`, `check_wld_dir`; registry DarkHorse_mtc_path / DarkHorse_enable_mtc); needs the WLD
  database switched on; a missing one is named in the status line.
- Checks: `db_root_check` (target; the binary lands in the repo root): DTW 5,000 random positions played out, distance -1 every ply,
  0 errors; MTC 30,000 lines in six king endings against distances solved by the tool itself (no MTC files here),
  0 errors. Test DLL (DH_TEST_REGISTRY) with the 2021 and the 2026-11 egdb64.dll: all cases right, bench 1842465.
  The MCTS and policy DLLs passed the same cases (DTW and MTC, 9 pieces).
- Real MTC files (2026-12-22, `C:\kr_english_mtc`, 47 GB, 2-10 pieces; `db_root_check mtcfiles WLD MTC compare | lines N LO HI
  STORED`): 1.96M stored distances in six small endings within the accuracy the driver documents (mtc.md: +-1 ply, equal kings
  up to 3 short); 5,300 lines with 5-10 pieces played out, 0 errors. Bug found and fixed with them: the 9- and 10-piece
  WLD files hold many slices for one side to move only; the root moves (and the policy players' draw rule) gave up there,
  now `DtwProbe::wld` gets such a result from the moves (up to 4 such steps).
- 12 pieces: `TableBase::probe` allows 6 pieces a side for the version-3 WLD; never run on real files.

## Speed and thread work from the 2026-12-25/27 handoff (tested 2026-12-27)

- **Taken over, same search tree:** faster accumulator update (two int8 features per step, activation in the same pass), four
  sums in the first hidden layer, child hash prefetch before the policy net, two kept accumulators per colour for the value
  net, new neuron orders (.perm) of all three nets, clear() of the hash table only counts a generation up. 9800X3D, PGO: one
  engine AVX-512 +3.4 %, AVX2 +8.7 %, VNNI +9.1 % nodes/s; 14 engines in parallel AVX-512 +18 %, AVX2 +16 %. 4,000 positions at
  20k nodes with and without the 8-piece database: identical scores. SPRT 20 ms [0, 2]: **H1 +5.3 +- 3.3** (2,756 games).
- **Razoring also when only the opponent can capture** (default, no switch): SPRT 20 ms [0, 2] **H1 +3.1 +- 2.3** (5,775 games).
- **Removed / not taken over:** NET_SKIP_VALUE=2 + EVAL_SKIP_THREAT=1 (ignore tiny activations, no static eval at depth 1 under a
  capture threat): non-regression [-3, 1] **H0 -4.8 +- 4.4** (2,270 games). TB_TT (database results in the hash table): ~+2 %
  time with one thread, nothing clear with 4 to 16. SMP_FRONTIER / SPREAD / PVCUT: more depth, not better results.
- **Lazy SMP, default since 2026-12-27 (owner), only with two or more threads (one thread: bench unchanged):** SMP_DEFER=3 (a move
  another thread is searching comes last), SMP_CUTCHECK=4 (hash table looked up again before later moves), singular verification
  results in the hash table (now also with one thread, see below), SMP_SE_TT_DEPTH_MARGIN=4 (instead of SE_TT_DEPTH_MARGIN 2). Match with 8
  threads each, 20 ms, one game at a time: +0.5 +- 3.8 (1,408 games, stopped by the owner without a decision), so no gain
  proven. Cost in nodes/s (measured with a training beside it): -9 / 0 / -3 / -10 % at 2 / 4 / 8 / 16 threads, idle -14 % at 8.
  Simulated gain grows with the threads (1.35x at 8, 1.62x at 24): to be tested at 24 threads on a rented machine (a user
  reports much worse scaling than Kingsrow there). With 8 threads the endgame database also costs a good part of the nodes/s.
- **CheckerBoard DLL:** the hash table is kept in "Analyze Game", steps back / forward and take back (CheckerBoard sets its reset
  flag there too), cleared only at a new game. Real test DLLs, 100 ms, a 40-move game walked backwards: mean depth 29.4 -> 39.1;
  first move at "Instant" (10 ms) with a 1,024 MB table 99.8 -> 10.2 ms.
- **`train_value.py --threat-keep P`** (training loader): keeps only the share P of the positions in which the opponent could
  capture: 20.6 % of the training positions (9+ pieces), 11.4 % of the net evaluations in the search. `--extra-val NAME=FILE`:
  further validation files.
- **Helper threads stay alive between the searches** (Thread.cpp `HelperJobs`): they end after 5 s without work; on Windows each
  holds a reference to the DLL, so CheckerBoard can unload it safely (tested). 10 ms moves, 8 threads: 10.50 -> 10.34 ms.

## Search ideas screened with deep reference searches (2026-12-27)

- Method: `score_error.py` (|score - score of a 10x deeper search| on 8,000 critical positions, in time doublings, +- 0.04..0.07 per
  variant), 55 new ideas + 86 past ones (failed SPRTs) one by one, then 48 random mixes of the 26 best on 8,000 fresh positions
  (effect of each idea with others on, +- 0.03), then `move_quality.py` (chosen moves, 40,000 nodes, 2 x 40,000 positions), then ONE
  SPRT for the set. Files: `Training/experiments/2026-12-27/screening/`.
- **SPRT of the set (20 ms, [0, 2]): H1 +3.1 +- 2.3** (7,888 games). Default, no switches; bench -17 % nodes. The five: singular
  verification results in the hash table; the hash move of a PV node is searched at least one ply deep; late move pruning at PV nodes
  too (not at the root); not improving: twice the LMP tail; no reverse futility inside a singular verification. The hash move
  rule alone had failed two SPRTs and gains nothing alone in the move test either.
- Clearly worse: reverse futility at capture nodes (-0.11..-0.23 doublings), no extensions in long lines, less strict null-window
  LMR at cut nodes without a hash move (cutnott), captures first (capfirst3), npc_d8, npa10, fail-low blend (flb4). Above their error
  bars alone but not in the mixes: ProbCut at 45 % depth, IIR, gradual singular extension, less LMR for forcing moves, correction history.

## Database reads only at depth (2026-12-27, owner's idea)

- The driver (egdb_tunstall.h) is lock-free only for files it holds in memory completely; every other lookup takes one global lock, and
  a missing block is read from the disk while holding it. `TB_READ_DEPTH` 4 (main thread) and `TB_READ_DEPTH_HELPERS` 8: below these depths
  (and in the static / quiescence evaluation) only what is in the driver's cache is used (conditional lookup). Off (0) in
  the label and book modes (eval-loop, generate, book, book_worker, expand): their results must not depend on the cache.
- 8 threads, 20 ms, 8 pieces, 64 MB cache, endgame positions: files not in memory 15M -> 61M nodes (depth 4 for all threads: 42M), time
  overrun 95 % 27 -> 22 ms; files in memory +3..4 %, with a 1,000 MB cache +1..2 %. Non-regression SPRT of depth 4 with one thread
  (20 ms, [-3, 1]): **H1 -0.2 +- 2.0** (7,967 games). Helper depth 8 has no strength test of its own.

## Converting database wins (TB_CONVERT, 2026-12-28)

- Finding: with the WLD database (no distances) the engine converted won endgames WORSE than without a database: 400 won
  positions with <= 8 pieces, 20k nodes per move, longest defence from the DTW database: 92.2 % won, 46 plies longer than the
  shortest win; without a database 98.0 %, 22 plies. Database wins were scored by the moves-left estimate only, and two pruning
  rules are off there.
- `TB_CONVERT` (default 1; 0 in the label and book modes): at a root that is a database win only the moves that keep the win are
  searched, and positions still won for the root side count as unknown (searched and evaluated as without a database); draws and
  losses are used as always; database scores of earlier searches in the hash table are ignored. Returned score 10000 (or the mate
  score); CheckerBoard's status line starts with "database win". A DTW / MTC database still goes first (`db_root_move`).
- 98.0 % won, 20 plies longer (400 positions, 20k nodes); 99.3 % against 94.3 % (300 other positions, 60k nodes). Bench 1526704.
  SPRT with games played to the end (20 ms, [0, 2], 8-piece WLD search for both, no adjudication): **H1 +13.5 +- 5.6** (1,301
  games, W-L-D 223-170-908, penta [0 34 528 84 0]). SPRTs with tablebase adjudication end at 8 pieces and cannot see it.
- Test DLLs: DH_TEST_REGISTRY must be a compiler define (`-DCMAKE_CXX_FLAGS=-DDH_TEST_REGISTRY`); as a CMake variable it does nothing
  for the alpha-beta DLL and "set" commands would write to the real registry (check: no "RegSetValue" in the DLL).
- New moves-left nets (exact DTW labels, plus a loss on the order of the moves; `train_mlh_rank.py`): better on paper (fastest win
  found 63.9 % against 57.0 %; 256 wide 64.4 %), no better in played endgames, with or without TB_CONVERT. Dropped (owner).
- Kingsrow match of the 1.2 beta (577 games, +26 -0 =551): no drawn game contained a 10-piece database win for either side
  (`experiments/2026-12-28/missed_wins.py`).

## Value net rel40 and its search tune (2026-12-27/28, embedded, version 1.2)

- **`value2048_res8_rel40`**: 40 epochs on the relabelled data (989.4M positions), the 4B recipe plus `--block-penalty 0.00015` and
  `--hl-bins 101` (rented 5090, ~7 min per epoch); SWA of epoch 39: loss 0.008765 on val4b_9plus against 0.008839 for the rehearsal net of
  6 December (same recipe without the two options, but the old 1B data and labels). `VALUE_SCALE_X100` 100 -> 87 (tune, 600 rounds).
- **`--block-penalty`** (training): pushes whole blocks of four accumulator outputs to zero, which the engine then skips. Non-zero blocks
  after sorting 47.6 of 512 against 93.8 for the old net; speed AVX-512 +5.2 %, AVX2 +4.8 % nodes/s. `--block-sat` levels it off.
- **`--hl-bins N`** (training only): second, categorical output, dropped at the export. Muon as the optimiser failed; `--threat-keep`
  gained nothing.
- **Neuron order**: `Training/tools/sort_neurons.cpp` (replaces compute_permutation.py: about 12 % fewer non-zero blocks). Fit it on positions
  the search evaluates (`--log_evals`); usage in its header. It needs the .quant file and gives the .perm.
- **SPRTs (20 ms, [0, 2])**: net + scale 87 against the old net, unchanged search values: **H1 +2.5 +- 2.0** (10,514 games). Full tune
  with the new net (63 values, 10 ms, stopped by the owner after 6,869 of 8,000 rounds), tuned against untuned values, both with the new
  net: **H1 +6.0 +- 3.6** (2,657 games). Largest moves: LMR_FACTOR_X100 54 -> 44, LMR_BASE_X100 58 -> 49, SE_MIN_DEPTH 4 -> 3.
- **The deep test did not predict this:** against 50k-node labels the new net is 3.5 +- 0.5 % worse than the old one, and it won.
- Refit of the last layer alone on deep labels: -0.2 % (new), -0.7 % (old net), no more than a change of scale. Not used.
- **1.2 against 1.1** (10 ms, mixed_40_100, 8-piece database for both, games played to the end): **+8.1 +- 3.0** (6,100 games, W-L-D
  1,124-981-3,995, penta [0 289 2330 430 1], stopped by the owner).
- **Threads:** 24 simulated threads are worth 6.4 times the nodes of one before 27 December, 8.7 now. Better division of work between
  the threads (SMP_FREE_FIRST, SMP_SE_BUSY): 9.0 in the simulation, but -1.4 +- 2.3 with 8 threads each (3,204 games): dropped (owner).
  `experiments/2026-12-28/smp24/`.
- Kingsrow match of the beta at CheckerBoard's "Instant" setting: +83 -4 =684 (+35.8 Elo).
- **Control page:** engine 1 with a residual net gets the build `cmake-build-debug/MainEngine-avx512-res8`. Copy MainEngine-avx512 there after
  every engine build, or the SPRT compares two different programs (happened on 2026-12-28; check the md5 of both engine copies).
