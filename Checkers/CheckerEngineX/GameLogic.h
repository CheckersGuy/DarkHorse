

#ifndef CHECKERSTEST_GAMELOGIC_H
#define CHECKERSTEST_GAMELOGIC_H
#include "Bits.h"
#include "Board.h"
#include "Line.h"
#include "MGenerator.h"
#include "Move.h"
#include "Network.h"
#include "Transposition.h"
#include "types.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <unordered_set>
// endgame database (optional: nothing is probed until one is loaded, on Linux with
// MainEngine --tb_path)
#include "Endgame.h"
inline TableBase tablebase;

struct ThreadData; // Thread.h
extern uint64_t counter;
extern uint64_t both_counter;
extern int last_eval;
extern std::atomic<bool>
    stop_search; // set by the main thread, polled by helpers

enum NodeType {
  ROOT,
  PV,
  NONPV,
};

struct RootMove {
  Move move{};
  Value score{-SCORE_INFINITE};
  Value previous_score{-SCORE_INFINITE};
  Line pv;
};

struct Sample {
  Position pos;
  Value evaluation;
};

// Position sampling for data generation (--generate): every main-search node
// without a capture for the side to move is offered once per game (in-game
// dedup). A new position is kept with probability
// sample_prob * band_accept[band(|static eval|)] (Bernoulli), and the kept
// stream is reservoir-sampled down to max_samples per game. Defaults (p = 1,
// cap 2500, all bands 1) = the original reservoir sampling.
struct Reservoir {
  bool enabled = false;        // only --generate samples (no cost elsewhere)
  int max_samples = 2500;      // cap per game
  double sample_prob = 1.0;    // keep probability of a new position
  // |static eval| bands: <= 50, 51-200, 201-400, > 400
  std::array<double, 4> band_accept{1.0, 1.0, 1.0, 1.0};
  uint64_t seen = 0;           // positions that passed the Bernoulli filter
  uint64_t offered = 0;        // distinct positions offered this game
  std::vector<Sample> samples;
  std::mt19937_64 generator;
  std::uniform_real_distribution<double> unit{0.0, 1.0};
  std::unordered_set<Position> seen_positions;

  static int band(Value value) {
    const int a = std::abs(static_cast<int>(value));
    return a <= 50 ? 0 : (a <= 200 ? 1 : (a <= 400 ? 2 : 3));
  }

  void add_sample(Position pos, Value value) {
    if (!seen_positions.insert(pos).second) {
      return;
    }
    ++offered;
    const double p = sample_prob * band_accept[band(value)];
    if (p < 1.0 && unit(generator) >= p) {
      return;
    }
    if (samples.size() < static_cast<size_t>(max_samples)) {
      samples.emplace_back(Sample{pos, value});
    } else {
      std::uniform_int_distribution<uint64_t> distrib(0, seen);
      const auto new_index = distrib(generator);
      if (new_index < static_cast<uint64_t>(max_samples)) {
        samples[new_index] = Sample{pos, value};
      }
    }
    seen++;
  }

  void clear() {
    samples.clear();
    seen_positions.clear();
    seen = 0;
    offered = 0;
  }
};

extern Reservoir reservoir;
// --generate --sample_captures 1: positions with a capture for the side to move (not
// sampled into `reservoir`), kept with the same probability and cap in their own reservoir
// and printed with the result field "CAPTURE:<legal captures>:<distinct from-to pairs>"
extern Reservoir capture_reservoir;
struct SearchGlobal {
  uint32_t sel_depth;
#ifdef CHECKERBOARD
  char *reply;
  int *playnow;
#endif

  // will be called whenever we find a new move
  void new_move();

  // will be called when the evaluation changes
  void score_update();
};

extern SearchGlobal glob;

// Root bookkeeping of the last searchValueMultiPV call (main thread), for the
// label diagnostics of the rescoring eval loop (--label_diag)
struct RootDiag {
  int completed_depth = 0;   // last fully completed iteration
  Value completed_score = 0; // its (exact) score
  bool interrupted = false;  // stopped inside an iteration
  bool partial_used = false; // returned the interrupted iteration's best move/score
  bool partial_lower = false; // ... and that score came from a fail high (lower bound)
  int fail_lows = 0, fail_highs = 0; // aspiration fails in the interrupted iteration
  Value fail_low_score = 0; // score of the last fail low there (an upper bound)
  Value returned_score = 0;
  uint64_t nodes = 0;
};
extern RootDiag root_diag;

// Labelling (--label_finish PCT, owner 2026-12-13): a search that reaches its node limit finishes the depth in
// progress and stops then, so its score is the exact score of a completed depth and never a bound from a depth
// that had failed high or low. PCT % past the limit it is cut off as before. 0 = off (the search is unchanged).
extern int label_finish_pct;

// --log_evals FILE --log_rate N: sample every N-th evaluated position
void set_eval_log(const std::string &path, int rate);

namespace Search {

Value search_asp(ThreadData &td, Board &board, Value last_score, Depth depth);

template <NodeType type>
Value search(ThreadData &td, bool cutnode, Board &board, Ply ply, Line &line,
             Value alpha, Value beta, Depth depth, Move excluded,
             bool is_sing_search);

template <NodeType type>
Value qs(ThreadData &td, Board &board, Ply ply, Line &pv, Value alpha,
         Value beta, Depth depth, Move excluded, bool is_sing_search);

Depth reduce(bool improving, int move_index, Depth depth, Ply ply, Board &board,
             Move move, bool in_pv, bool cutnode, float move_prob,
             bool have_prob);

} // namespace Search

// Root move filter (opening book as a move filter, main.cpp --book_filter): when not empty,
// the next searches consider only these root moves (those that are legal). Off by default.
void set_root_filter(const std::vector<Move> &moves);

std::vector<RootMove> searchValueMultiPV(Board board, int numPV, int depth,
                                         uint32_t time, size_t max_nodes,
                                         bool print, std::ostream &stream);

// The ThreadData overloads use that thread's network state (search); the
// others use a per-OS-thread default state (tools, book code, main.cpp).
int get_mlh_estimate(ThreadData &td, Position pos);
int get_mlh_estimate(Position pos);
Value evaluate(ThreadData &td, Position pos, Ply ply);
Value evaluate(Position pos, Ply ply);
// test opponent (--material_eval K): evaluation = material only (man 100, king K) and no policy net
// (quiet moves unordered, no LMP); 0 = off (default)
extern int MATERIAL_EVAL_KING;

std::array<float, MAX_MOVES> get_probability_distribution(MoveListe &liste,
                                                   Position pos);

// bucket schemes of the value / policy net (compile time, see Position::bucket_index):
// 128 = the embedded nets; other schemes need --value_file / --policy_file
#ifndef DH_VALUE_BUCKETS
#define DH_VALUE_BUCKETS 128
#endif
#ifndef DH_POLICY_BUCKETS
#define DH_POLICY_BUCKETS 128
#endif
// width of the value net's accumulator half (L1, compile time): 2048 = the embedded net;
// other widths (experiment builds MainEngine-avx512-vlN) need --value_file
#ifndef DH_VALUE_L1
#define DH_VALUE_L1 2048
#endif
// dual activation of the value net's first hidden layer (Network DUAL; experiment build -dual;
// becomes the default once a dual 4B net is embedded)
#ifndef DH_VALUE_DUAL
#define DH_VALUE_DUAL 0
#endif
// residual hidden stack of the value net (Network RES = buckets of the residual part, 0 = plain
// hidden layers). Default since 2026-12-06: 8 piece-count bands (the embedded net); experiment
// builds -res: 128, plain-net builds (-plain, -vl*, -dual, -vb*): 0
#ifndef DH_VALUE_RES
#define DH_VALUE_RES 8
#endif
#ifndef DH_VALUE_RES_DEPTH
#define DH_VALUE_RES_DEPTH 4
#endif
// residual hidden stack of the policy net (buckets of its residual part, 0 = off; build -pres8)
#ifndef DH_POLICY_RES
#define DH_POLICY_RES 0
#endif
constexpr int VALUE_BUCKETS = DH_VALUE_BUCKETS;
constexpr int POLICY_BUCKETS = DH_POLICY_BUCKETS;
constexpr int EMBEDDED_BUCKETS = 128;
constexpr int VALUE_L1 = DH_VALUE_L1;
constexpr bool VALUE_DUAL = DH_VALUE_DUAL != 0;
constexpr int VALUE_RES = DH_VALUE_RES;
// the embedded value net can be used (128 buckets, 2048 wide, residual stack with 8 buckets, depth 4)
constexpr bool VALUE_EMBEDDED = VALUE_BUCKETS == EMBEDDED_BUCKETS && VALUE_L1 == 2048 && !VALUE_DUAL &&
                                VALUE_RES == 8 && DH_VALUE_RES_DEPTH == 4;
extern Network<VALUE_L1, 32, 32, 1, VALUE_BUCKETS, VALUE_DUAL, VALUE_RES, DH_VALUE_RES_DEPTH> network;

extern Network<128, 32, 32, 1, 128> mlh_net;

// outputs of the policy net: 128 = quiet-move codes (Move::policy_index), 1024 = from-to pairs
// (Move::policy_index_ft; captures too; build -pft, train_policy.py --ft-head)
#ifndef DH_POLICY_OUT
#define DH_POLICY_OUT 128
#endif
constexpr int POLICY_OUT = DH_POLICY_OUT;
static_assert(POLICY_OUT == 128 || POLICY_OUT == 1024, "DH_POLICY_OUT: 128 or 1024");
// the policy output of a move (side to move black: mirrored to white's view)
inline int policy_slot(const Move &m, bool black_to_move) {
  if constexpr (POLICY_OUT == 1024)
    return m.policy_index_ft(black_to_move);
  else
    return m.policy_index(black_to_move);
}
// the policy net judges captures too (from-to net)
constexpr bool POLICY_HAS_CAPTURES = POLICY_OUT == 1024;

// the embedded policy net can be used (128 buckets, plain hidden layers, 128 outputs)
constexpr bool POLICY_EMBEDDED = POLICY_BUCKETS == EMBEDDED_BUCKETS && DH_POLICY_RES == 0 && POLICY_OUT == 128;
extern Network<1024, 32, 32, POLICY_OUT, POLICY_BUCKETS, false, DH_POLICY_RES> policy;

#endif // CHECKERSTEST_GAMELOGIC_H
