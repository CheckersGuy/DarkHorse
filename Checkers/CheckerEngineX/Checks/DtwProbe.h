// DTW (depth to win) with a small search, as Ed Gilbert's dtw_search (egdb_8x8/egdb/dtw_search.cpp): the Kingsrow
// DTW database does not store every position (some slices only for one side to move, no positions where the side to
// move can capture); such a position gets its distance from its moves, recursively, until every line reaches stored
// positions. Distances in plies to the end of the game with best play (wins odd, losses even, as TableBase::probe_dtw):
//   won:  1 + min over the moves into lost positions,   lost: 1 + max over all moves (all lead to won positions),
//   no move: lost in 0.
// The win / draw / loss status comes from the WLD database, which has no valid values for positions where either side
// could capture (Gilbert's README): those are resolved by search the same way.
#pragma once
#include "../Endgame.h"
#include "../MGenerator.h"
#include <optional>

struct DtwProbe {
  TableBase &tb;
  int max_depth = 24;  // search plies before giving up (unknown)
  uint64_t nodes = 0;

  explicit DtwProbe(TableBase &t) : tb(t) {}

  static int raw_dtw(TableBase &tb, const Position &pos) {
    EGDB_BITBOARD bb;
    bb.normal.white = pos.WP;
    bb.normal.black = pos.BP;
    bb.normal.king = pos.K;
    return tb.dtw_handle->lookup(tb.dtw_handle, &bb, pos.color == BLACK ? EGDB_BLACK : EGDB_WHITE, 0);
  }

  // win / draw / loss of the side to move; captures resolved by search; UNKNOWN if not decidable
  TB_RESULT wld(const Position &pos, int depth = 0) {
    MoveListe liste;
    Position tmp = pos;
    get_moves(tmp, liste);
    if (liste.length() == 0)
      return TB_RESULT::LOSS;
    if (!liste[0].is_capture()) {
      // the WLD files are only valid when NEITHER side could capture; with a capture for the side not to move the
      // result comes from the moves (each of them leads to a capture position, resolved below)
      if (!pos.has_jumps(~pos.color) || pos.piece_count() > tb.num_pieces)
        return tb.probe(pos);
    }
    if (depth >= 2 * max_depth)
      return TB_RESULT::UNKNOWN;
    bool draw = false;
    for (int i = 0; i < liste.length(); ++i) {
      Position c = pos;
      c.make_move(liste[i]);
      const TB_RESULT r = wld(c, depth + 1);
      if (r == TB_RESULT::UNKNOWN)
        return TB_RESULT::UNKNOWN;
      if (r == TB_RESULT::LOSS)
        return TB_RESULT::WIN;
      if (r == TB_RESULT::DRAW)
        draw = true;
    }
    return draw ? TB_RESULT::DRAW : TB_RESULT::LOSS;
  }

  // distance in plies for a position with the given (known) result WIN / LOSS; nullopt if not found within max_depth
  std::optional<int> dtw(const Position &pos, TB_RESULT expected, int depth = 0) {
    ++nodes;
    MoveListe liste;
    Position tmp = pos;
    get_moves(tmp, liste);
    if (liste.length() == 0)
      return 0;
    if (!liste[0].is_capture()) {
      const int v = raw_dtw(tb, pos);
      if (v >= 0)
        return expected == TB_RESULT::WIN ? 2 * v + 1 : 2 * v;
    }
    if (depth >= max_depth)
      return std::nullopt;
    int best = expected == TB_RESULT::WIN ? 1 << 30 : -1;
    for (int i = 0; i < liste.length(); ++i) {
      Position c = pos;
      c.make_move(liste[i]);
      const TB_RESULT r = wld(c);
      if (r == TB_RESULT::UNKNOWN)
        return std::nullopt;
      if (expected == TB_RESULT::WIN && r != TB_RESULT::LOSS)
        continue;
      const auto d = dtw(c, expected == TB_RESULT::WIN ? TB_RESULT::LOSS : TB_RESULT::WIN, depth + 1);
      if (!d)
        return std::nullopt;
      best = expected == TB_RESULT::WIN ? std::min(best, *d + 1) : std::max(best, *d + 1);
    }
    if (best < 0 || best == (1 << 30))
      return std::nullopt;
    return best;
  }
};
