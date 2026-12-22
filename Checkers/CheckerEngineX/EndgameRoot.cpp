#include "EndgameRoot.h"
#include <algorithm>
#include <climits>
#include <unordered_map>
#include <vector>

namespace {

constexpr int MTC_MIN_STORED = MTC_THRESHOLD; // smaller distances are not stored
// Farthest conversion of a position whose distance is not stored: 8 plies, 11 in the slices with the same number of
// kings on both sides and no men (the driver's mtc.md)
constexpr int MTC_SHORT_PLIES = 11;

bool is_conversion(const Position &pos, const Move &m) { return m.is_capture() || m.is_pawn_move(pos.K); }

struct MtcRoot {
  TableBase &tb;
  DtwProbe probe; // win / draw / loss including positions with captures, time limit
  Color winner = WHITE;
  struct Bounds {
    int proved = INT_MAX; // a conversion is forced within this many plies
    int refuted = -1;     // ... is not forced within this many
  };
  struct Key {
    uint32_t w, b, k;
    int color;
    bool operator==(const Key &o) const { return w == o.w && b == o.b && k == o.k && color == o.color; }
  };
  struct Hash {
    size_t operator()(const Key &k) const {
      uint64_t h = 0;
      for (uint64_t x : {uint64_t(k.w), uint64_t(k.b), uint64_t(k.k), uint64_t(k.color + 1)})
        h = (h ^ x) * 0x9E3779B97F4A7C15ull, h ^= h >> 29;
      return h;
    }
  };
  std::unordered_map<Key, Bounds, Hash> table;

  explicit MtcRoot(TableBase &t) : tb(t), probe(t) {}

  int lookup(const Position &pos) {
    EGDB_BITBOARD bb;
    bb.normal.white = pos.WP;
    bb.normal.black = pos.BP;
    bb.normal.king = pos.K;
    return tb.aux_handle->lookup(tb.aux_handle, &bb, pos.color == BLACK ? EGDB_BLACK : EGDB_WHITE, 0);
  }

  // can the winner force a conversion that keeps the win within `plies`? The loser only converts if it has to.
  bool forced(const Position &pos, int plies) {
    if (probe.out_of_time())
      return false;
    const Key key{pos.WP, pos.BP, pos.K, static_cast<int>(pos.color)};
    if (const auto it = table.find(key); it != table.end()) {
      if (plies >= it->second.proved)
        return true;
      if (plies <= it->second.refuted)
        return false;
    }
    const bool r = pos.color == winner ? winner_forces(pos, plies) : loser_forced(pos, plies);
    if (probe.aborted)
      return false;
    Bounds &b = table[key];
    if (r)
      b.proved = std::min(b.proved, plies);
    else
      b.refuted = std::max(b.refuted, plies);
    return r;
  }

  // a move whose result cannot be found is not used by the winner: the win stays safe, the line may be longer
  bool lost_for_loser(const Position &pos) { return probe.wld(pos) == TB_RESULT::LOSS; }

  bool too_far(const Position &pos, int plies) { return plies < 7 && lookup(pos) >= MTC_MIN_STORED; }

  bool winner_forces(const Position &pos, int plies) {
    if (plies < 1)
      return false;
    MoveListe liste;
    Position tmp = pos;
    get_moves(tmp, liste);
    if (liste.length() > 0 && !liste[0].is_capture() && too_far(pos, plies))
      return false;
    for (int i = 0; i < liste.length() && !probe.aborted; ++i)
      if (is_conversion(pos, liste[i])) {
        Position c = pos;
        c.make_move(liste[i]);
        if (lost_for_loser(c))
          return true;
      }
    if (plies < 2)
      return false;
    for (int i = 0; i < liste.length() && !probe.aborted; ++i)
      if (!is_conversion(pos, liste[i])) {
        Position c = pos;
        c.make_move(liste[i]);
        if (lost_for_loser(c) && forced(c, plies - 1))
          return true;
      }
    return false;
  }

  bool loser_forced(const Position &pos, int plies) {
    MoveListe liste;
    Position tmp = pos;
    get_moves(tmp, liste);
    if (liste.length() == 0)
      return true; // the game is over
    if (plies < 1)
      return false;
    if (liste[0].is_capture())
      return true;
    bool other = false;
    for (int i = 0; i < liste.length(); ++i)
      other |= !is_conversion(pos, liste[i]);
    if (!other)
      return true;
    if (plies < 2 || too_far(pos, plies))
      return false;
    for (int i = 0; i < liste.length(); ++i)
      if (!is_conversion(pos, liste[i])) {
        Position c = pos;
        c.make_move(liste[i]);
        if (!forced(c, plies - 1))
          return false;
      }
    return true;
  }
};

struct Candidate {
  Move move;
  int plies;
  int next; // conversions: distance to the one after it (order among them)
  Position child;
};

} // namespace

std::optional<DbRootMove> db_root_move(TableBase &tb, const Position &pos, int max_ms, const int *stop) {
  if (!tb.aux_handle || !tb.loaded() || pos.piece_count() > std::min(tb.aux_pieces, tb.num_pieces))
    return std::nullopt;
  MtcRoot mtc(tb);
  mtc.probe.deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(max_ms);
  mtc.probe.stop = stop;
  mtc.winner = pos.color;
  const TB_RESULT result = mtc.probe.wld(pos);
  if (result != TB_RESULT::WIN && result != TB_RESULT::LOSS)
    return std::nullopt;
  const bool win = result == TB_RESULT::WIN;
  const bool dtw = tb.aux_kind == AuxKind::DTW;

  MoveListe liste;
  Position tmp = pos;
  get_moves(tmp, liste);
  std::vector<Candidate> found, close;
  for (int i = 0; i < liste.length(); ++i) {
    Candidate cand{liste[i], 0, 0, pos};
    cand.child.make_move(liste[i]);
    if (win) {
      const TB_RESULT r = mtc.probe.wld(cand.child);
      if (r == TB_RESULT::UNKNOWN && (dtw || mtc.probe.aborted))
        return std::nullopt;
      if (r != TB_RESULT::LOSS)
        continue;
    }
    if (dtw) {
      const auto d = mtc.probe.dtw(cand.child, win ? TB_RESULT::LOSS : TB_RESULT::WIN);
      if (!d)
        return std::nullopt;
      cand.plies = *d + 1;
      found.push_back(cand);
      continue;
    }
    const int stored = mtc.lookup(cand.child);
    if (is_conversion(pos, liste[i])) {
      if (win) { // the losing side avoids conversions
        cand.plies = 1;
        cand.next = stored;
        found.push_back(cand);
      }
    } else if (stored >= MTC_MIN_STORED) {
      cand.plies = stored; // even; the parity is corrected below
      found.push_back(cand);
    } else if (stored == MTC_LESS_THAN_THRESHOLD) {
      if (win)
        close.push_back(cand);
    } else
      return std::nullopt; // not in the database
  }
  // no conversion at once, but moves with a distance too small to be stored: the shortest by search
  if (!close.empty() && (found.empty() || found.front().plies != 1) &&
      std::none_of(found.begin(), found.end(), [](const Candidate &c) { return c.plies == 1; })) {
    found.clear();
    for (int plies = 0; plies <= MTC_SHORT_PLIES && found.empty(); ++plies)
      for (auto &c : close) {
        if (mtc.forced(c.child, plies)) {
          c.plies = plies + 1;
          found.push_back(c);
          break;
        }
        if (mtc.probe.aborted)
          return std::nullopt;
      }
  }
  if (found.empty())
    return std::nullopt;
  const auto best = std::min_element(found.begin(), found.end(), [&](const Candidate &a, const Candidate &b) {
    if (a.plies != b.plies)
      return win ? a.plies < b.plies : a.plies > b.plies;
    return a.next < b.next;
  });
  DbRootMove out{best->move, result, best->plies, 0, ""};
  if (!dtw && best->plies >= MTC_MIN_STORED && mtc.lookup(pos) == best->plies)
    --out.plies; // only even distances are stored
  if (dtw)
    out.score = win ? -loss(out.plies) : loss(out.plies);
  else
    out.score = win ? -tbloss(0) : tbloss(0);
  out.text = std::string(dtw ? "DTW" : "MTC") + " database: " + (win ? "win" : "loss") +
             (dtw ? " in " : ", conversion in ") + std::to_string(out.plies) + (out.plies == 1 ? " ply" : " plies");
  return out;
}

DbKeep db_keep_moves(TableBase &tb, const Position &pos, int max_ms, const int *stop) {
  DbKeep out;
  if (!tb.loaded() || pos.piece_count() > tb.num_pieces)
    return out;
  DtwProbe probe(tb);
  probe.deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(max_ms);
  probe.stop = stop;
  out.result = probe.wld(pos);
  if (out.result != TB_RESULT::WIN && out.result != TB_RESULT::DRAW)
    return out;
  const TB_RESULT want = out.result == TB_RESULT::WIN ? TB_RESULT::LOSS : TB_RESULT::DRAW; // the opponent's view
  MoveListe liste;
  Position tmp = pos;
  get_moves(tmp, liste);
  for (int i = 0; i < liste.length(); ++i) {
    Position c = pos;
    c.make_move(liste[i]);
    if (probe.wld(c) == want)
      out.moves.push_back(liste[i]);
  }
  if (probe.aborted)
    out.moves.clear();
  return out;
}
