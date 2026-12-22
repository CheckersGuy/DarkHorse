# egdb_linux: Kingsrow endgame database driver, built for Linux

Source: https://github.com/eygilbert/egdb_8x8 (commit 612beed3cd88, 2026-11-18),
Copyright (C) 2007-2026 Ed Gilbert, Boost Software License 1.0 (LICENSE_1_0.txt).

Built: the Kingsrow English WLD databases version 1 (.cpr/.idx), version 2 (.cpr1/.idx1, e.g. C:\kr_english_wld) and
version 3 (12 pieces, .cpr2/.bidx2/.base2), DTW and MTC. Cake and Chinook are stubbed out in `linux_glue.cpp`. MTC and
WLD version 3 (added 2026-12-22, only path separators and one include path changed) compile, but were never run on real
files: none are on this machine.

Changes against the original (everything else is unmodified):
- `shim/windows.h`, `shim/intrin.h`, `shim/compat.h`: the Windows calls the driver uses
  (CreateFile/ReadFile/..., VirtualAlloc, intrinsics, locks, timers) on POSIX;
  `compat.h` is force-included (`-include`) in every file.
- `linux_glue.cpp`: runs the DLL's load-time initialisation (`DllMain`) at program start.
- `engine/board.h`: the BOARD union had two anonymous structs with a member `king`
  (an MSVC extension); the second one lost its duplicate.
- `egdb/egdb.h`: `EGDB_API extern unsigned int egdb_version` -> plain extern "C".
- `egdb/egdb_common.h`: `get_file_size` used `unsigned long` as 32 bits (64 on Linux).
- path separator `\` -> `/` in `egdb_identify.cpp`, `egdb_tunstall.h`,
  `egdb_slice32_4ki.cpp`; backslashes in `#include` paths.
- DTW (2026-12-16/17): `egdb/egdb_dtw.cpp`, `egdb/dtw_crcs.h` and the helpers `huffman/` (upstream `Huffman/`),
  `repair/` (upstream `Re-pair/`), `packed_array/` copied unchanged from upstream except the path separator `\` -> `/`
  in `egdb_dtw.cpp`; `shim/Huffman.h` and `shim/Repair.h` map the upstream include names to the lower-case files;
  `<cstdarg>` added to `shim/compat.h`.   Check (2026-12-17, `dtw_check`, files in `Training/TableBases/kr_dtw8`, 39.9 GB): the driver's CRC test of all
  236 files passes; on the 705,073 positions with <= 8 pieces of new.val, 204,596 of 204,596 stored distances equal
  1 + the best distance one move later. The DTW files hold one side to move per material subset and no capture
  positions (Gilbert's README); `DtwProbe.h` gets the rest by a small search (as upstream dtw_search):
  418,419 of the 420,033 won / lost positions get a distance, the rest are 6-vs-2 positions (not in the database).
  The WLD files are invalid when EITHER side could capture: DtwProbe resolves those positions by search too.
- `builddb/bicoef.c` renamed to `bicoef.cpp` (it is compiled as C++).

API: include `egdb_api.h` (same API as the Windows `egdb64.dll`): `egdb_open(EGDB_NORMAL,
pieces, cache_mb, dir, msg_fn)`, `handle->lookup(handle, &bitboard, color, 0)`.
A WLD value is only valid when NEITHER side has a capture in the position.

Check (2026-12-01): 200,000 random positions with 2..8 pieces, each stored value compared
with the minimax of the values one move later (DarkHorse move generator): 0 mismatches.
The 8-piece subset (db2..db7, db8-*) is 3.6 GB; opening takes 4-9 s.
