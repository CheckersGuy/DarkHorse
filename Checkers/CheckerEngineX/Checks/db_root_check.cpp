// Plays won positions out with db_root_move (EndgameRoot.h) on both sides and checks every step.
//   db_root_check dtw WLD_DIR DTW_DIR [positions=2000]   random positions, Kingsrow DTW database: the distance must
//       fall by exactly 1 per ply down to a position without a move for the losing side
//   db_root_check mtc WLD_DIR [positions=2000]           no MTC files needed: the distances of a few king endings are
//       solved here by retrograde analysis and served through a stand-in for the driver, rounded and cut off below
//       10 plies as the real files. Every line must convert within the distance announced, with the win kept
#include "../EndgameRoot.h"
#include <array>
#include <cstdlib>
#include <iostream>
#include <map>
#include <random>

static uint32_t pick(std::mt19937 &rng, uint32_t &freeSquares, uint32_t allowed, int n) {
  uint32_t out = 0;
  while (n > 0) {
    const uint32_t b = 1u << (rng() % 32);
    if ((freeSquares & allowed & b) == 0)
      continue;
    out |= b, freeSquares &= ~b, --n;
  }
  return out;
}

struct Stats {
  int games = 0, errors = 0, no_answer = 0, longest = 0;
  uint64_t calls = 0;
  double ms = 0, worst = 0;
};

static std::optional<DbRootMove> timed(TableBase &tb, const Position &p, Stats &s) {
  const auto t = std::chrono::steady_clock::now();
  auto r = db_root_move(tb, p, 20000);
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
  s.ms += ms, s.worst = std::max(s.worst, ms), ++s.calls;
  return r;
}

static void error(Stats &s, const char *what, const Position &p) {
  if (++s.errors <= 10)
    std::cout << "ERROR " << what << ": " << p.get_fen_string() << "\n";
}

static int print(const char *name, const Stats &s) {
  std::cout << name << ": " << s.games << " lines, " << s.errors << " errors, " << s.no_answer
            << " without an answer, longest " << s.longest << " plies; " << s.calls << " calls, mean "
            << s.ms / std::max<uint64_t>(1, s.calls) << " ms, worst " << s.worst << " ms" << std::endl;
  return s.errors;
}

static int run_dtw(TableBase &tb, int n) {
  std::mt19937 rng(7);
  Stats s;
  while (s.games < n) {
    const int w = 1 + rng() % 5, b = 1 + rng() % 5;
    if (w + b > tb.aux_pieces)
      continue;
    const int wk = rng() % (w + 1), bk = rng() % (b + 1);
    uint32_t f = ~0u;
    Position p;
    const uint32_t wm = pick(rng, f, ~PROMO_SQUARES_WHITE, w - wk), bm = pick(rng, f, ~PROMO_SQUARES_BLACK, b - bk);
    const uint32_t wks = pick(rng, f, ~0u, wk), bks = pick(rng, f, ~0u, bk);
    p.WP = wm | wks, p.BP = bm | bks, p.K = wks | bks;
    p.color = rng() % 2 ? BLACK : WHITE;
    DtwProbe probe(tb);
    const TB_RESULT r = probe.wld(p);
    if (r != TB_RESULT::WIN && r != TB_RESULT::LOSS)
      continue;
    MoveListe l;
    Position t = p;
    get_moves(t, l);
    if (l.length() == 0)
      continue;
    ++s.games;
    auto cur = timed(tb, p, s);
    if (!cur) {
      ++s.no_answer;
      continue;
    }
    s.longest = std::max(s.longest, cur->plies);
    for (int left = cur->plies;; --left) {
      if (cur->plies != left || (cur->result == TB_RESULT::WIN) != (left % 2 == 1)) {
        error(s, "distance", p);
        break;
      }
      p.make_move(cur->move);
      MoveListe next;
      t = p;
      get_moves(t, next);
      if (next.length() == 0) {
        if (left != 1)
          error(s, "ended early", p);
        break;
      }
      if (left <= 1 || !(cur = timed(tb, p, s))) {
        error(s, left <= 1 ? "not over in time" : "no answer in the line", p);
        break;
      }
    }
  }
  return print("dtw", s);
}

// all positions of wk white and bk black kings with fixed men; distance to the next conversion in plies
struct Slice {
  uint32_t wm, bm;
  int wk, bk;
  std::vector<uint32_t> ws, bs;
  std::vector<int16_t> dist; // -1: draw / unknown / overlap, -2: won or lost, not solved yet
  std::vector<uint8_t> res;
  static uint64_t choose(int n, int k) {
    uint64_t r = 1;
    for (int i = 0; i < k; ++i)
      r = r * (n - i) / (i + 1);
    return k > n ? 0 : r;
  }
  static size_t rank(uint32_t m) { // colexicographic = ascending order of the masks
    size_t r = 0;
    for (int i = 1; m; ++i, m &= m - 1)
      r += choose(__builtin_ctz(m), i);
    return r;
  }
  static std::vector<uint32_t> masks(int k) {
    std::vector<uint32_t> v;
    for (uint64_t m = (1ull << k) - 1; m < (1ull << 32);) {
      v.push_back(static_cast<uint32_t>(m));
      const uint64_t c = m & -m, r = m + c;
      m = (((r ^ m) >> 2) / c) | r;
    }
    return v;
  }
  size_t index(const Position &p) const {
    return (rank(p.WP & p.K) * bs.size() + rank(p.BP & p.K)) * 2 + (p.color == WHITE);
  }
  bool contains(const Position &p) const {
    return (p.WP & ~p.K) == wm && (p.BP & ~p.K) == bm && __builtin_popcount(p.WP & p.K) == wk &&
           __builtin_popcount(p.BP & p.K) == bk;
  }
  bool position(size_t i, Position &p) const {
    const uint32_t w = ws[i / 2 / bs.size()], b = bs[i / 2 % bs.size()];
    if ((w & b) || ((w | b) & (wm | bm)))
      return false;
    p.WP = w | wm, p.BP = b | bm, p.K = w | b;
    p.color = i % 2 ? WHITE : BLACK;
    return true;
  }
  void solve(TableBase &tb) {
    ws = masks(wk), bs = masks(bk);
    const size_t n = ws.size() * bs.size() * 2;
    dist.assign(n, -1), res.assign(n, 3);
    std::vector<uint32_t> open;
    DtwProbe probe(tb);
    Position p;
    for (size_t i = 0; i < n; ++i)
      if (position(i, p)) {
        const TB_RESULT r = probe.wld(p);
        res[i] = static_cast<uint8_t>(r);
        if (r == TB_RESULT::WIN || r == TB_RESULT::LOSS)
          dist[i] = -2, open.push_back(static_cast<uint32_t>(i));
      }
    for (int d = 0, idle = 0; !open.empty() && idle < 3; ++d) {
      std::vector<uint32_t> rest, now;
      for (const uint32_t i : open) {
        position(i, p);
        MoveListe l;
        Position t = p;
        get_moves(t, l);
        const bool win = res[i] == 0;
        bool done = win ? false : true;
        int other = 0;
        for (int k = 0; k < l.length(); ++k) {
          Position c = p;
          c.make_move(l[k]);
          const bool conv = l[k].is_capture() || l[k].is_pawn_move(p.K);
          if (win) {
            if (conv ? (d == 1 && probe.wld(c) == TB_RESULT::LOSS)
                     : (res[index(c)] == 1 && dist[index(c)] == d - 1 && d > 0))
              done = true;
          } else if (!conv) {
            ++other;
            done &= dist[index(c)] >= 0;
          }
        }
        if (!win)
          done = l.length() == 0 ? d == 0 : other == 0 ? d == 1 : done;
        (done ? now : rest).push_back(i);
      }
      for (const uint32_t i : now)
        dist[i] = static_cast<int16_t>(d);
      idle = now.empty() ? idle + 1 : 0;
      open.swap(rest);
    }
    std::cout << "slice: " << n << " positions, " << open.size() << " unsolved, longest "
              << *std::max_element(dist.begin(), dist.end()) << " plies" << std::endl;
    for (size_t k = 0; k < open.size() && k < 4; ++k) {
      position(open[k], p);
      std::cout << "  unsolved " << (res[open[k]] == 0 ? "won " : "lost ") << p.get_fen_string() << std::endl;
    }
  }
};
static Slice *slice;

static int fake_lookup(EGDB_DRIVER *, EGDB_BITBOARD *bb, int color, int) {
  Position p;
  p.WP = bb->normal.white, p.BP = bb->normal.black, p.K = bb->normal.king;
  p.color = color == EGDB_BLACK ? BLACK : WHITE;
  if (!slice->contains(p))
    return MTC_LESS_THAN_THRESHOLD;
  const int d = slice->dist[slice->index(p)];
  // the files' rounding (mtc.md): odd distances + 1, even ones + 2; below 8 not stored
  return d < 8 ? static_cast<int>(MTC_LESS_THAN_THRESHOLD) : (d / 2 + 1) * 2;
}

static int run_mtc(TableBase &tb, int n) {
  static EGDB_DRIVER fake{};
  fake.lookup = fake_lookup;
  tb.aux_handle = &fake, tb.aux_kind = AuxKind::MTC, tb.aux_pieces = 8;
  int errors = 0;
  std::mt19937 rng(11);
  // men: white on square 12 / 21, black on 20 / 5 (bit numbers), wherever they stand they stay in the slice
  std::vector<Slice> slices = {{0, 0, 2, 1}, {0, 0, 2, 2}, {0, 0, 3, 2}, {1u << 21, 0, 2, 1}, {1u << 12, 1u << 20, 2, 1}, {0, 1u << 5, 3, 1}};
  for (auto &sl : slices) {
    slice = &sl;
    sl.solve(tb);
    std::vector<uint32_t> decided;
    for (size_t i = 0; i < sl.dist.size(); ++i)
      if (sl.dist[i] >= 1)
        decided.push_back(static_cast<uint32_t>(i));
    Stats s;
    DtwProbe probe(tb);
    for (int g = 0; g < n && !decided.empty(); ++g) {
      Position p;
      sl.position(decided[rng() % decided.size()], p);
      ++s.games;
      s.longest = std::max<int>(s.longest, sl.dist[sl.index(p)]);
      const Color winner = probe.wld(p) == TB_RESULT::WIN ? p.color : ~p.color;
      for (int guard = 0;; ++guard) {
        const int d = sl.dist[sl.index(p)];
        MoveListe l;
        Position t = p;
        get_moves(t, l);
        if (l.length() == 0)
          break;
        if (guard > 200) {
          error(s, "no conversion", p);
          break;
        }
        const auto m = timed(tb, p, s);
        Move move;
        if (p.color == winner) {
          if (!m) {
            error(s, "winner without an answer", p);
            break;
          }
          if (m->result != TB_RESULT::WIN || m->plies != d) {
            error(s, "wrong distance", p);
            break;
          }
          move = m->move;
        } else if (m) {
          if (m->result != TB_RESULT::LOSS || m->plies != d)
            error(s, "wrong distance (loser)", p);
          move = m->move;
        } else {
          if (d >= 9)
            error(s, "loser without an answer", p);
          int k = rng() % l.length(); // avoid conversions where possible
          for (int j = 0; j < l.length() && (l[k].is_capture() || l[k].is_pawn_move(p.K)); ++j)
            k = (k + 1) % l.length();
          move = l[k];
        }
        const bool conv = move.is_capture() || move.is_pawn_move(p.K);
        p.make_move(move);
        if (probe.wld(p) != (p.color == winner ? TB_RESULT::WIN : TB_RESULT::LOSS)) {
          error(s, "win lost", p);
          break;
        }
        if (conv)
          break;
      }
    }
    errors += print("mtc", s);
  }
  tb.aux_handle = nullptr;
  return errors;
}

// The real MTC files. compare: every stored distance of the small slices above against the own solution.
static int run_mtc_compare(TableBase &tb) {
  int errors = 0;
  std::vector<Slice> slices = {{0, 0, 2, 1}, {0, 0, 2, 2}, {0, 0, 3, 2}, {1u << 21, 0, 2, 1}, {1u << 12, 1u << 20, 2, 1}, {0, 1u << 5, 3, 1}};
  for (auto &sl : slices) {
    sl.solve(tb);
    uint64_t stored = 0, below = 0, wrong = 0;
    std::map<std::array<int, 3>, uint64_t> table; // (0 won / 1 lost, own distance, file value) -> positions
    Position p;
    for (size_t i = 0; i < sl.dist.size(); ++i) {
      if (sl.dist[i] < 0 || !sl.position(i, p) || p.has_jumps() || tb.probe(p) == TB_RESULT::UNKNOWN)
        continue; // draws, and positions the files have no value for (a capture for either side)
      EGDB_BITBOARD bb;
      bb.normal.white = p.WP, bb.normal.black = p.BP, bb.normal.king = p.K;
      const int v = tb.aux_handle->lookup(tb.aux_handle, &bb, p.color == BLACK ? EGDB_BLACK : EGDB_WHITE, 0);
      // what mtc.md of the driver promises: value - distance 0..2, not stored = at most 8 plies; in the slices with
      // the same number of kings on both sides and no men up to 3 less, not stored = at most 11 plies
      const int d = sl.dist[i];
      const bool equal = sl.wk == sl.bk && !sl.wm && !sl.bm;
      if (std::getenv("MTC_TABLE"))
        ++table[{sl.res[i], d, v}];
      const bool ok = v >= MTC_THRESHOLD ? v - d <= 2 && v - d >= (equal ? -3 : 0) : v == MTC_LESS_THAN_THRESHOLD && d <= (equal ? 11 : 8);
      (v >= MTC_THRESHOLD ? stored : below) += 1;
      if (!ok && ++wrong <= 5)
        std::cout << "  file " << v << ", own distance " << d << ": " << p.get_fen_string() << "\n";
    }
    for (const auto &[k, c] : table)
      std::cout << "  " << (k[0] ? "lost" : "won ") << " own " << k[1] << " file " << k[2] << ": " << c << "\n";
    std::cout << "  " << stored << " stored distances, " << below << " below the threshold, " << wrong << " differences" << std::endl;
    errors += wrong != 0;
  }
  return errors;
}

// lines: random won / lost positions of `lo`..`hi` pieces, both sides play db_root_move; the win must be kept and
// the conversion must come within the distance announced at first + 3 plies (the files' accuracy, mtc.md)
static int run_mtc_lines(TableBase &tb, int n, int lo, int hi, bool stored_only) {
  std::mt19937 rng(23);
  Stats s;
  int late = 0; // plies after the announced distance
  while (s.games < n) {
    const int w = 1 + rng() % 5, b = 1 + rng() % 5;
    if (w + b < lo || w + b > hi)
      continue;
    const int wk = w - std::min<int>(w, rng() % 3), bk = b - std::min<int>(b, rng() % 3); // mostly kings: long distances
    uint32_t f = ~0u;
    Position p;
    const uint32_t wm = pick(rng, f, ~PROMO_SQUARES_WHITE, w - wk), bm = pick(rng, f, ~PROMO_SQUARES_BLACK, b - bk);
    const uint32_t wks = pick(rng, f, ~0u, wk), bks = pick(rng, f, ~0u, bk);
    p.WP = wm | wks, p.BP = bm | bks, p.K = wks | bks;
    p.color = rng() % 2 ? BLACK : WHITE;
    const TB_RESULT r = tb.probe(p); // quiet positions only
    if (r != TB_RESULT::WIN && r != TB_RESULT::LOSS)
      continue;
    if (stored_only) {
      EGDB_BITBOARD bb;
      bb.normal.white = p.WP, bb.normal.black = p.BP, bb.normal.king = p.K;
      if (tb.aux_handle->lookup(tb.aux_handle, &bb, p.color == BLACK ? EGDB_BLACK : EGDB_WHITE, 0) < MTC_THRESHOLD)
        continue;
    }
    ++s.games;
    const Color winner = r == TB_RESULT::WIN ? p.color : ~p.color;
    DtwProbe probe(tb);
    for (int due = 1 << 20, guard = 0;; ++guard) {
      MoveListe l;
      Position t = p;
      get_moves(t, l);
      if (l.length() == 0)
        break;
      if (guard > 400) {
        error(s, "no conversion", p);
        break;
      }
      const auto m = timed(tb, p, s);
      Move move = l[0];
      if (p.color == winner) {
        if (!m || m->result != TB_RESULT::WIN || m->plies < 1) {
          ++s.no_answer;
          error(s, "winner without an answer", p);
          break;
        }
        if (due == 1 << 20)
          due = guard + m->plies, s.longest = std::max(s.longest, m->plies);
        late = std::max(late, guard + 1 - due);
        if (guard + 1 > due + 3) {
          error(s, "conversion later than announced", p);
          break;
        }
        move = m->move;
      } else if (m) {
        if (m->result != TB_RESULT::LOSS)
          error(s, "loser: wrong result", p);
        move = m->move;
      } else {
        int k = rng() % l.length();
        for (int j = 0; j < l.length() && (l[k].is_capture() || l[k].is_pawn_move(p.K)); ++j)
          k = (k + 1) % l.length();
        move = l[k];
      }
      const bool conv = move.is_capture() || move.is_pawn_move(p.K);
      p.make_move(move);
      if (probe.wld(p) != (p.color == winner ? TB_RESULT::WIN : TB_RESULT::LOSS)) {
        error(s, "win lost", p);
        break;
      }
      if (conv)
        break;
    }
  }
  std::cout << "at most " << late << " plies later than announced; ";
  return print((std::to_string(lo) + "-" + std::to_string(hi) + (stored_only ? " pieces, stored distances" : " pieces, all")).c_str(), s);
}

int main(int argc, char **argv) {
  const std::string mode = argc > 2 ? argv[1] : "";
  if ((mode != "dtw" || argc < 4) && mode != "mtc" && (mode != "mtcfiles" || argc < 5)) {
    std::cerr << "usage: db_root_check dtw WLD_DIR DTW_DIR [positions] | mtc WLD_DIR [positions] |\n"
                 "       mtcfiles WLD_DIR MTC_DIR compare | mtcfiles WLD_DIR MTC_DIR lines N LO HI STORED(0/1)\n";
    return 2;
  }
  TableBase tb;
  tb.cache_size = 300;
  if (mode == "mtcfiles") { // WLD_DIR MTC_DIR compare | WLD_DIR MTC_DIR lines N LO HI STORED(0/1)
    const bool lines = argc > 8 && std::string(argv[4]) == "lines";
    const int hi = lines ? std::stoi(argv[7]) : 8;
    if (!tb.load_table_base(argv[2], hi) || !tb.load_aux_base(argv[3], hi, 100) || tb.aux_kind != AuxKind::MTC)
      return 1;
    return (lines ? run_mtc_lines(tb, std::stoi(argv[5]), std::stoi(argv[6]), hi, std::stoi(argv[8]) != 0) : run_mtc_compare(tb)) != 0;
  }
  if (!tb.load_table_base(argv[2], 8))
    return 1;
  if (mode == "mtc")
    return run_mtc(tb, argc > 3 ? std::stoi(argv[3]) : 2000) != 0;
  if (!tb.load_aux_base(argv[3], 8, 100) || tb.aux_kind != AuxKind::DTW)
    return 1;
  return run_dtw(tb, argc > 4 ? std::stoi(argv[4]) : 2000) != 0;
}
