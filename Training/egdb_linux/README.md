# egdb_linux: Kingsrow endgame database driver, built for Linux

Source: https://github.com/eygilbert/egdb_8x8 (commit 612beed3cd88, 2026-11-18),
Copyright (C) 2007-2026 Ed Gilbert, Boost Software License 1.0 (LICENSE_1_0.txt).

Only the files needed for the Kingsrow English WLD databases version 1 (.cpr/.idx) and
version 2 (.cpr1/.idx1, e.g. C:\kr_english_wld) are here. Cake, Chinook, MTC, DTW and the
12-piece WLD version 3 are stubbed out in `linux_glue.cpp`.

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
- `builddb/bicoef.c` renamed to `bicoef.cpp` (it is compiled as C++).

API: include `egdb_api.h` (same API as the Windows `egdb64.dll`): `egdb_open(EGDB_NORMAL,
pieces, cache_mb, dir, msg_fn)`, `handle->lookup(handle, &bitboard, color, 0)`.
A WLD value is only valid when NEITHER side has a capture in the position.

Check (2026-12-01): 200,000 random positions with 2..8 pieces, each stored value compared
with the minimax of the values one move later (DarkHorse move generator): 0 mismatches.
The 8-piece subset (db2..db7, db8-*) is 3.6 GB; opening takes 4-9 s.
