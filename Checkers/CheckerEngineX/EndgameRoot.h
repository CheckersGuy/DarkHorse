// The move for a won or lost root position from the DTW or MTC database (TableBase::load_aux_base) together with the
// WLD database: the winning side plays the shortest win, the losing side the longest loss. The WLD database alone
// only says that a move wins; the search then has to make progress by itself.
//   DTW: plies to the end of the game (Kingsrow: 2..8 pieces). Each move shortens the distance, so it cannot cycle.
//   MTC: plies to the next conversion (capture or man move; 2..10 pieces, 12 in the new format). Distances below 10
//        plies are not stored; those come from a small search (as mtc_probe.cpp of the driver, egdb_8x8).
#pragma once
#include "DtwProbe.h"
#include <optional>
#include <string>
#include <vector>

struct DbRootMove {
  Move move;
  TB_RESULT result; // WIN or LOSS, for the side to move
  int plies;        // DTW: to the end of the game; MTC: to the next conversion (within 1 to 3 plies)
  Value score;
  std::string text; // for the status line
};

// nullopt: draw, not in the databases, or not resolved within max_ms (the normal search then takes over)
std::optional<DbRootMove> db_root_move(TableBase &tb, const Position &pos, int max_ms, const int *stop = nullptr);

// For the pure policy players, which have no search to see it: the moves that keep the database result of a drawn
// position (or of a won one that db_root_move did not answer, e.g. without a DTW / MTC database); the policy then
// chooses among them. Empty: no restriction (lost, not in the WLD database, not resolved within max_ms).
struct DbKeep {
  TB_RESULT result = TB_RESULT::UNKNOWN;
  std::vector<Move> moves;
};
DbKeep db_keep_moves(TableBase &tb, const Position &pos, int max_ms, const int *stop = nullptr);
