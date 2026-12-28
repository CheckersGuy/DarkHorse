#ifdef _WIN32
#include <process.h>
#define getpid _getpid
#else
#include <unistd.h>
#endif
#include <cstring>
#include "EndgameRoot.h"
#include "GameLogic.h"
#include <optional>
#include "Bits.h"
#include "MGenerator.h"
#include "Network.h"
#include "Position.h"
#include "Thread.h"
#include "types.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>
#include <unordered_map>
#include <utility>

uint64_t endTime = 1000000000;
size_t max_nodes_search = 18446744073709551615ull;
int label_finish_pct = 0;
static size_t finish_nodes_limit = 0; // node limit + the allowance of --label_finish
RootDiag root_diag;
Value last_eval = -SCORE_INFINITE;
uint64_t total_counter = 0;
uint64_t diff_counter = 0;
uint64_t counter = 0;
uint64_t both_counter = 0;
uint64_t search_start_time = 0ull;
uint64_t search_time_ms = 0ull; // time budget of the current search
Value glob_current_score = -SCORE_INFINITE;
uint64_t last_nodes_per_second = 0ull;
SearchGlobal glob;

Network<VALUE_L1, 32, 32, 1, VALUE_BUCKETS, VALUE_DUAL, VALUE_RES, DH_VALUE_RES_DEPTH> network;

Network<128, 32, 32, 1, 128> mlh_net;

Network<1024, 32, 32, POLICY_OUT, POLICY_BUCKETS, false, DH_POLICY_RES> policy;

Reservoir reservoir;
Reservoir capture_reservoir;

void egdb_message_callback(EGDB_MSG_ARG msg) {
  if (msg == nullptr)
    return;
#ifdef CHECKERBOARD
  if (glob.reply != nullptr) {
    snprintf(glob.reply, 1024, "%s", msg);
  }
#endif
  // std::cout << msg << std::endl;
}

uint64_t current_nps() {
  const double elapsed_sec =
      std::max(1e-9, (double)(getSystemTime() - search_start_time) / 1e9);
  return static_cast<uint64_t>(total_nodes() / elapsed_sec);
}

static bool convert_on = false; // the root is a database win (TB_CONVERT, below)

// CheckerBoard's status line
[[maybe_unused]] static void write_status(char *reply) {
  if (reply == nullptr)
    return;
  last_nodes_per_second = current_nps();
  snprintf(reply, 1024, "%sdepth %d/%d score %d nodes %llu KN's %llu PV: %s", convert_on ? "database win, " : "",
           main_td().root_depth, main_td().sel_depth, glob_current_score,
           (unsigned long long)total_nodes(),
           (unsigned long long)(last_nodes_per_second / 1000),
           main_td().main_pv.toString(20).c_str());
}

void SearchGlobal::new_move() {
#ifdef CHECKERBOARD
  write_status(reply);
#endif
}

void SearchGlobal::score_update() {
#ifdef CHECKERBOARD
  write_status(reply);
#endif
}

static int mlh_from_raw(int out) {
  auto scaled = static_cast<float>(out) / 127.0;
  scaled = std::clamp((int)std::round(scaled * 300), 0, 300);
  return scaled;
}

int get_mlh_estimate(ThreadData &td, Position pos) {
  return mlh_from_raw(mlh_net.evaluate(td.mlh_state, pos, 0, 0));
}

int get_mlh_estimate(Position pos) {
  return mlh_from_raw(mlh_net.evaluate(pos, 0, 0));
}

template <typename MlhFn>
Value blend_mlh(Value eval, Position pos, MlhFn mlh_fn) {
  if (!USE_MLH || pos.piece_count() > MLH_MAX_PIECES)
    return eval;
  const Value abs_eval = std::abs(eval);
  const Value ramp_lo = MLH_RAMP_LO, ramp_hi = MAX_EVAL;

  if (abs_eval <= ramp_lo) {
    return eval;
  }

  const float t = std::clamp(
      static_cast<float>(abs_eval - ramp_lo) / (ramp_hi - ramp_lo), 0.0f, 1.0f);

  const int mlh = mlh_fn(pos);

  const Value bonus = static_cast<Value>(t * std::max(0, MLH_BONUS - mlh));

  return eval + ((eval >= 0) ? bonus : -bonus);
}

inline Value value_to_tt(Value v, int ply, Position pos) {

  if (!isEval(v)) {
    return v;
  }

  return v >= TB_WIN_MAX_PLY ? v + ply : v <= TB_LOSS_MAX_PLY ? v - ply : v;
}

inline Value value_from_tt(Value v, int ply, Position pos) {
  if (!isEval(v)) {
    return v;
  }

  return v >= TB_WIN_MAX_PLY ? v - ply : v <= TB_LOSS_MAX_PLY ? v + ply : v;
}

// Optional sampling of evaluated positions (--log_evals FILE --log_rate N):
// every N-th net evaluation is appended to FILE in the 18-byte training-sample
// format (wp, bp, k, color, mlh, result, value), flipped to white to move like
// the training data. Off by default (rate 0).
static FILE *eval_log_file = nullptr;
static int eval_log_rate = 0;

void set_eval_log(const std::string &path, int rate) {
  // one file per process (<path>.<pid>): parallel match engines must not
  // interleave their records
  const std::string file = path + "." + std::to_string(getpid());
  eval_log_file = std::fopen(file.c_str(), "ab");
  if (!eval_log_file) {
    std::cerr << "Could not open eval log " << file << std::endl;
    std::exit(-1);
  }
  eval_log_rate = std::max(1, rate);
}

static void log_eval(Position pos, Value eval) {
  thread_local uint64_t counter = 0;
  if (++counter % eval_log_rate != 0)
    return;
  if (pos.color == BLACK)
    pos = pos.get_color_flip();
  unsigned char buf[18];
  auto put32 = [&](int off, uint32_t v) { std::memcpy(buf + off, &v, 4); };
  put32(0, pos.WP);
  put32(4, pos.BP);
  put32(8, pos.K);
  buf[12] = static_cast<unsigned char>(static_cast<int8_t>(pos.color));
  const int16_t mlh = -1, value = static_cast<int16_t>(eval);
  std::memcpy(buf + 13, &mlh, 2);
  buf[15] = 0; // result unknown
  std::memcpy(buf + 16, &value, 2);
  std::fwrite(buf, 1, sizeof(buf), eval_log_file);
}

int MATERIAL_EVAL_KING = 0;

// TB_CONVERT: the root is a win in the WLD database, which knows no distance: searching with it makes no progress.
// Only the moves that keep the win are searched, and positions still won for the root side count as unknown, i.e. they
// are searched and evaluated as without a database. Draws and losses are used as always.
// Set before the threads start, cleared after they have stopped.
static Color convert_side = WHITE;       // the winning side
static std::vector<Move> convert_moves; // the moves that keep the win

static TB_RESULT search_probe(const Position &pos, bool cached_only) {
  const TB_RESULT result = tablebase.probe(pos, cached_only);
  if (convert_on && result == (pos.color == convert_side ? TB_RESULT::WIN : TB_RESULT::LOSS))
    return TB_RESULT::UNKNOWN;
  return result;
}

// TT lookup of the search: database scores of earlier searches are not used while converting
static bool find_tt(uint64_t key, NodeInfo &info) {
  return TT.find_hash(key, info) && !(convert_on && isEval(info.score) && std::abs(info.score) >= TB_WIN_MAX_PLY &&
                                      !isMateVal(info.score));
}

template <typename NetFn, typename MlhFn>
static Value evaluate_impl(Position pos, Ply ply, NetFn net_fn, MlhFn mlh_fn, bool cached_only = false) {
  const auto piece_count = pos.piece_count();
  if (pos.BP == 0 && pos.color == BLACK) {
    return loss(ply);
  }

  if (pos.WP == 0 && pos.color == WHITE) {
    return loss(ply);
  }

  Value eval;
  const auto result = tablebase.loaded() ? search_probe(pos, cached_only) : TB_RESULT::UNKNOWN;

  // should probably add the mlh estimate here as well

  if (result != TB_RESULT::UNKNOWN) {

    if (result == TB_RESULT::DRAW)
      return 0; // the moves-left term only applies to wins and losses
    const auto mlh = USE_MLH ? mlh_fn(pos) : 300; // 300: no moves-left term
    auto tb_value = (result == TB_RESULT::WIN)    ? -tbloss(ply) + (300 - mlh)
                    : (result == TB_RESULT::LOSS) ? tbloss(ply) - (300 - mlh)
                                                  : 0;
    return tb_value;
  }

  if (MATERIAL_EVAL_KING) {
    const uint32_t own = pos.color == BLACK ? pos.BP : pos.WP, opp = pos.color == BLACK ? pos.WP : pos.BP;
    const auto side = [&](uint32_t b) {
      return 100 * Bits::pop_count(b & ~pos.K) + MATERIAL_EVAL_KING * Bits::pop_count(b & pos.K);
    };
    return static_cast<Value>(std::clamp<int>(side(own) - side(opp), -MAX_EVAL, MAX_EVAL));
  }
  eval = net_fn(pos, ply);
  if (eval_log_rate)
    log_eval(pos, eval);
  if (VALUE_SCALE_X100 != 100)
    eval = eval * VALUE_SCALE_X100 / 100;
  eval = std::clamp(eval, -MAX_EVAL, MAX_EVAL);
  eval = blend_mlh(eval, pos, mlh_fn);

  return eval;
}

Value evaluate(ThreadData &td, Position pos, Ply ply) {
  return evaluate_impl(
      pos, ply,
      [&](Position p, Ply pl) {
        return network.evaluate(td.net_state, p, pl, 0);
      },
      [&](Position p) { return get_mlh_estimate(td, p); },
      (td.id == 0 ? TB_READ_DEPTH : TB_READ_DEPTH_HELPERS) > 0);
}

Value evaluate(Position pos, Ply ply) {
  return evaluate_impl(
      pos, ply, [](Position p, Ply pl) { return network.evaluate(p, pl, 0); },
      [](Position p) { return get_mlh_estimate(p); });
}

std::atomic<bool> stop_search{false};

// root move filter (set_root_filter): empty = all legal moves
static std::vector<Move> root_filter;

void set_root_filter(const std::vector<Move> &moves) { root_filter = moves; }

// keeps only the filtered root moves; unchanged if none of them is legal
static void apply_root_filter(MoveListe &liste) {
  const std::vector<Move> &filter = convert_on ? convert_moves : root_filter;
  if (filter.empty())
    return;
  MoveListe kept;
  for (int idx = 0; idx < liste.length(); ++idx)
    if (std::find(filter.begin(), filter.end(), liste[idx]) != filter.end())
      kept.add_move(liste[idx]);
  if (kept.length() > 0)
    liste = kept;
}

[[noreturn]] static void stop_and_throw(const char *why) {
  stop_search.store(true, std::memory_order_relaxed);
  throw std::string{why};
}

static inline void check_stop(ThreadData &td, uint64_t node_count) {
  if (td.id == 0) {
    if ((node_count & 511u) == 0u && getSystemTime() >= endTime) {
      stop_and_throw("Time_out");
    }
#ifdef CHECKERBOARD
    if ((*glob.playnow) != 0) {
      stop_and_throw("Checkerboard requested stop_search");
    }
#endif
    if (node_count >= max_nodes_search && !(label_finish_pct > 0 && node_count < finish_nodes_limit)) {
      stop_and_throw("Time_out");
    }
  } else if (stop_search.load(std::memory_order_relaxed)) {
    throw std::string{"Stopped"};
  }
}

static constexpr int SkipSize[20] = {1, 1, 2, 2, 2, 2, 3, 3, 3, 3,
                                     3, 3, 4, 4, 4, 4, 4, 4, 4, 4};
static constexpr int SkipPhase[20] = {0, 1, 0, 1, 2, 3, 0, 1, 2, 3,
                                      4, 5, 0, 1, 2, 3, 4, 5, 6, 7};

static void reset_thread(ThreadData &td, const Board &root_board,
                         int actualPV) {
  td.board = root_board;
  td.sel_depth = 0u;
  td.nodes.store(0, std::memory_order_relaxed);
  td.main_pv.clear();
  td.num_pv_excluded = 0;
  td.completed_depth = 0;
  td.results.assign(actualPV, RootMove{});
  td.ext_acc.fill(0);
#ifdef SEARCH_STATS
  td.cut_stats.reset();
#endif
}

static void iterative_deepening(ThreadData &td, int actualPV, int depth,
                                bool print, std::ostream &stream) {
  Board &board = td.board;
  std::vector<RootMove> &results = td.results;
  const bool is_main = (td.id == 0);
  size_t total_time = 0;
  Move tm_prev_best{};
  int tm_stable = 0; // consecutive iterations with the same best move
  double tm_iter_ms = 0.0, tm_prev_iter_ms = 0.0; // last two iteration times
  double tm_iter_start_ms = 0.0;

  for (int d = 1; d <= depth; ++d) {
    if (!is_main) {
      if (stop_search.load(std::memory_order_relaxed))
        break;
      const int i = (td.id - 1) % 20;
      if (((d + SkipPhase[i]) / SkipSize[i]) % 2 != 0)
        continue;
    }
    bool stopped = false;
    td.num_pv_excluded = 0;
    if (is_main)
      tm_iter_start_ms = (double)(getSystemTime() - search_start_time) / 1e6;

    for (int pv_idx = 0; pv_idx < actualPV; ++pv_idx) {
      td.root_partial = Move{};
      td.root_partial_score = -SCORE_INFINITE;
      td.root_partial_lower = false;
      td.root_partial_stale = false;
      td.asp_fail_lows = td.asp_fail_highs = 0;
      network.refresh(td.net_state);
      mlh_net.refresh(td.mlh_state);
      policy.refresh(td.policy_state);

      for (auto k = 0; k < td.static_evals.size(); ++k) {
        td.static_evals[k] = -SCORE_INFINITE;
      }

      auto start_time = std::chrono::high_resolution_clock::now();
      try {
        td.root_prev_best = results[pv_idx].move;
        td.root_depth = d;
        Value score =
            Search::search_asp(td, board, results[pv_idx].previous_score, d);
        results[pv_idx].score = score;
        results[pv_idx].pv = td.main_pv;
        results[pv_idx].move =
            (td.main_pv.length() > 0) ? td.main_pv[0] : Move{};
      } catch (std::string &msg) {

        if (is_main) {
          root_diag.interrupted = true;
          root_diag.fail_lows = td.asp_fail_lows;
          root_diag.fail_highs = td.asp_fail_highs;
          root_diag.fail_low_score = td.asp_fail_low_score;
          root_diag.partial_used = pv_idx == 0 && actualPV == 1 && !td.root_partial.is_empty();
          root_diag.partial_lower = root_diag.partial_used && td.root_partial_lower;
        }
        if (ROOT_FAIL_LOW_BOUND && pv_idx == 0 && actualPV == 1 &&
            td.root_partial.is_empty() && td.asp_fail_lows > 0)
          results[0].score = td.asp_fail_low_score; // move unchanged
        if (pv_idx == 0 && actualPV == 1 && !td.root_partial.is_empty()) {
          results[0].move = td.root_partial;
          results[0].score =
              td.root_partial_score; // fail-high scores are lower bounds
          results[0].pv.clear();
          results[0].pv.addMove(td.root_partial);
        }

        stopped = true;
        break;
      }
      auto end_time = std::chrono::high_resolution_clock::now();
      total_time += std::chrono::duration_cast<std::chrono::milliseconds>(
                        end_time - start_time)
                        .count();

      if (!results[pv_idx].move.is_empty()) {
        td.pv_excluded_moves[td.num_pv_excluded++] = results[pv_idx].move;
      }
    }

    if (stopped)
      break;

    for (auto &rm : results)
      rm.previous_score = rm.score;

    // sort-by-score happens here, strictly before printing
    std::sort(
        results.begin(), results.end(),
        [](const RootMove &a, const RootMove &b) { return a.score > b.score; });
    td.completed_depth = d;

    if (!is_main)
      continue;
    root_diag.completed_depth = d;
    root_diag.completed_score = results[0].score;
    if (label_finish_pct > 0 && total_nodes() >= max_nodes_search)
      break; // the node limit was reached inside this depth: it is finished now

    glob_current_score = results[0].score;
    glob.score_update();

    if (print) {
      double time_seconds = (double)total_time / 1000.0;
      const uint64_t nps = current_nps();
      for (int k = 0; k < actualPV; ++k) {
        stream << "info depth " << d << " multipv " << (k + 1) << " score "
               << results[k].score << " time " << time_seconds << " nodes "
               << total_nodes() << " nps " << (nps / 1000) << "KN's pv "
               << results[k].pv.toString(15) << "\n";
      }
      std::cout << std::endl;
    }

    // Time management: don't start an iteration that probably cannot finish,
    // and stop earlier when the best move has been stable for a while.
    if (TM_ENABLED) {
      const Move best = results[0].move;
      tm_stable = (d > 1 && best == tm_prev_best) ? tm_stable + 1 : 0;
      tm_prev_best = best;

      const double elapsed_ms =
          (double)(getSystemTime() - search_start_time) / 1e6;
      tm_prev_iter_ms = tm_iter_ms;
      tm_iter_ms = elapsed_ms - tm_iter_start_ms;

      if (d >= TM_MIN_DEPTH) {
        const double growth =
            std::clamp(tm_prev_iter_ms > 0.0 ? tm_iter_ms / tm_prev_iter_ms
                                             : TM_GROWTH_MAX,
                       TM_GROWTH_MIN, TM_GROWTH_MAX);
        const double budget =
            (double)search_time_ms * TM_STABILITY[std::min(tm_stable, 4)];
        if (elapsed_ms + tm_iter_ms * growth > budget)
          break;
      }
    }
  }
}

std::vector<RootMove> searchValueMultiPV(Board root_board, int numPV, int depth,
                                         uint32_t time, size_t max_nodes,
                                         bool print, std::ostream &stream) {
  ThreadData &td = main_td();
  td.board = root_board;
  Board &board = td.board;

#ifdef CHECKERBOARD
  tablebase.reply = glob.reply;
#endif
  max_nodes_search = max_nodes;
  finish_nodes_limit = max_nodes;
  if (label_finish_pct > 0 && max_nodes < (size_t(1) << 40))
    finish_nodes_limit = max_nodes + max_nodes * static_cast<size_t>(label_finish_pct) / 100;
  td.sel_depth = 0u;
  TT.age_counter = (TT.age_counter + 1) & 63ull;
  stop_search.store(false, std::memory_order_relaxed);
  for (auto &t : threads)
    t->nodes.store(0, std::memory_order_relaxed);
  td.main_pv.clear();

  MoveListe rootList;
  get_moves(board.get_position(), rootList);
  apply_root_filter(rootList);

  endTime = getSystemTime() + static_cast<uint64_t>(time) * 1000000;
  search_start_time = getSystemTime();
  search_time_ms = time;

  if (rootList.length() == 1) {
    // one legal move: played at once; the quiescence score is only informational. A stop
    // (time, CheckerBoard's "play now", node limit) inside it must not escape as an exception.
    RootMove root;
    root.move = rootList[0];
    root.pv.addMove(rootList[0]);
    try {
      Line line;
      root.score = Search::qs<ROOT>(td, board, 0, line, -EVAL_INFINITE,
                                    EVAL_INFINITE, depth, Move{}, false);
    } catch (std::string &) {
      root.score = 0;
    }
    stop_search.store(false, std::memory_order_relaxed);
    td.board = root_board; // the interrupted qsearch left moves on the board
    return {root};
  }

  // a won or lost root position in the DTW / MTC database: the shortest win (longest loss) is played at once
  if (tablebase.aux_handle && numPV == 1 && root_filter.empty() && label_finish_pct == 0) {
#ifdef CHECKERBOARD
    const int *stop = glob.playnow;
#else
    const int *stop = nullptr;
#endif
    if (const auto db = db_root_move(tablebase, board.get_position(), std::clamp<uint32_t>(time / 2, 1, 2000), stop)) {
      RootMove root;
      root.move = db->move;
      root.pv.addMove(db->move);
      root.score = db->score;
#ifdef CHECKERBOARD
      if (glob.reply != nullptr)
        snprintf(glob.reply, 1024, "%s", db->text.c_str());
#endif
      if (print)
        stream << db->text << std::endl;
      return {root};
    }
  }

  struct ConvertOff { // also when the search ends with an exception
    ~ConvertOff() { convert_on = false; }
  } convert_off;
  if (TB_CONVERT && tablebase.loaded() && numPV == 1 && root_filter.empty() && label_finish_pct == 0) {
#ifdef CHECKERBOARD
    const int *stop = glob.playnow;
#else
    const int *stop = nullptr;
#endif
    const DbKeep keep = db_keep_moves(tablebase, board.get_position(), std::clamp<uint32_t>(time / 2, 1, 200), stop);
    if (keep.result == TB_RESULT::WIN && !keep.moves.empty()) {
      convert_side = board.get_position().color;
      convert_moves = keep.moves;
      convert_on = true;
      apply_root_filter(rootList);
      if (rootList.length() == 1) { // a single move keeps the win
        RootMove root;
        root.move = rootList[0];
        root.pv.addMove(rootList[0]);
        root.score = -tbloss(0);
#ifdef CHECKERBOARD
        if (glob.reply != nullptr)
          snprintf(glob.reply, 1024, "database win, only move that keeps it");
#endif
        return {root};
      }
    }
  }

  const int actualPV = std::min(numPV, rootList.length());
  if (actualPV <= 0) {
    return {};
  }

  for (auto &t : threads)
    reset_thread(*t, root_board, actualPV);

  // Lazy SMP: helpers run the same search on their own board copies and only
  // share the TT; the main thread's result is the one that gets played.
  HelperJobs helpers(static_cast<int>(threads.size()) - 1, [&](int i) {
    iterative_deepening(*threads[i], actualPV, depth, false, stream);
  });

  root_diag = RootDiag{};
  iterative_deepening(td, actualPV, depth, print, stream);

  stop_search.store(true, std::memory_order_relaxed);
  helpers.wait();

  std::vector<RootMove> &results = td.results;
  for (int k = 0; k < (int)results.size(); ++k) {
    if (!results[k].move.is_empty())
      continue;
    // stopped before this line had a move: any legal move not listed yet, no score
    for (int m = 0; m < rootList.length(); ++m) {
      bool used = false;
      for (int j = 0; j < (int)results.size(); ++j)
        used = used || results[j].move == rootList[m];
      if (!used) {
        results[k].move = rootList[m];
        results[k].pv.clear();
        results[k].pv.addMove(rootList[m]);
        if (!isEval(results[k].score))
          results[k].score = 0;
        break;
      }
    }
  }
  if (convert_on && !isMateVal(results[0].score))
    results[0].score = -tbloss(0); // the proven result, not the search's estimate
  last_eval = results[0].score;
  root_diag.returned_score = results[0].score;
  root_diag.nodes = td.nodes.load(std::memory_order_relaxed);

#ifdef SEARCH_STATS
  if (print) {
    ThreadData::CutStats sum{};
    for (const auto &t : threads) {
      const auto &c = t->cut_stats;
      sum.cutoffs += c.cutoffs;
      sum.cut_first += c.cut_first;
      sum.cut_tt += c.cut_tt;
      for (int k = 0; k < 2; ++k) {
        sum.pol_cutoffs[k] += c.pol_cutoffs[k];
        sum.pol_rank_sum[k] += c.pol_rank_sum[k];
        for (int r = 0; r < 4; ++r)
          sum.pol_rank[k][r] += c.pol_rank[k][r];
      }
    }
    stream << "info stats cutoffs " << sum.cutoffs << " first " << sum.cut_first
           << " tt " << sum.cut_tt;
    const char *name[2] = {"nott", "ttfail"};
    for (int k = 0; k < 2; ++k) {
      stream << " " << name[k] << " " << sum.pol_cutoffs[k] << " ranksum "
             << sum.pol_rank_sum[k] << " r";
      for (int r = 0; r < 4; ++r)
        stream << " " << sum.pol_rank[k][r];
    }
    stream << std::endl;
  }
#endif

  td.num_pv_excluded = 0;
  return results;
}

namespace Search {
Depth reduce(bool improving, int move_index, Depth depth, Ply ply, Board &board,
             Move move, bool in_pv, bool cutnode, float move_prob,
             bool have_prob) {

  if (move_index >= 1 && depth >= 2 && !move.is_capture()) {
    const int d_idx = std::min(depth - 1, LMR_MAX_DEPTH - 1);
    int m_idx = std::min(move_index, LMR_MAX_MOVE_INDEX - 1);

    m_idx =
        have_prob
            ? (std::clamp((int)std::lround(1.0f / std::max(move_prob, LMR_PROB_FLOOR_X1000 / 1000.0f)),
                          1, LMR_MAX_MOVE_INDEX - 1) -
               1)
            : m_idx;
    // fixed point (1/1024 ply); converted to plies by the caller
    int red = LMR_TABLE_2D[d_idx][m_idx];

    if (in_pv) {
      red = std::max(0, red - LMR_PV_FP);
    }
    red += !improving ? LMR_NOT_IMPROVING_FP : 0;
    return red;
  }
  return 0;
}

// whole plies of a fractional depth (1/1024 ply), rounded to the nearest ply;
// the remainder (|rem| <= 1/2 ply) is carried on, so small fractions neither
// cost nor cancel a whole ply but accumulate along the line
static inline int fp_whole(int fp) {
  return fp >= 0 ? (fp + LMR_ONE / 2) / LMR_ONE
                 : -((-fp + LMR_ONE / 2) / LMR_ONE);
}

// SMP_DEFER: the moves being searched right now by any thread (key of position and move), 8 per
// bucket; a full bucket or a race only costs a deferral
struct alignas(64) BusyBucket { std::atomic<uint64_t> k[8]; };
static BusyBucket busy[4096];
static inline BusyBucket &busy_bucket(uint64_t key) { return busy[(key >> 20) & 4095]; }
static inline bool is_busy(uint64_t key) {
  for (auto &e : busy_bucket(key).k)
    if (e.load(std::memory_order_relaxed) == key)
      return true;
  return false;
}
struct BusyMark { // marks a move for the time of its search, also when the search is stopped by an exception
  std::atomic<uint64_t> *slot = nullptr;
  void set(uint64_t k) {
    for (auto &e : busy_bucket(k).k) {
      uint64_t none = 0;
      if (e.load(std::memory_order_relaxed) == 0 && e.compare_exchange_strong(none, k, std::memory_order_relaxed)) {
        slot = &e;
        return;
      }
    }
  }
  ~BusyMark() {
    if (slot)
      slot->store(0, std::memory_order_relaxed);
  }
};

template <NodeType type>
Value search(ThreadData &td, bool cutnode, Board &board, Ply ply, Line &pv,
             Value alpha, Value beta, Depth depth, Move excluded,
             bool is_sing_search) {

  constexpr bool is_root = (type == ROOT);
  constexpr bool in_pv = (type == ROOT) || (type == PV);
  constexpr NodeType next_type = (type == ROOT) ? PV : type;
  pv.clear();
  const uint64_t node_count = td.inc_nodes();
  check_stop(td, node_count);
  // fractional depth carried in from the parent (1/1024 ply); reductions of
  // this node (alpha raise) adjust it, children receive the remainder
  int node_acc = td.ext_acc[ply];

  if (depth <= 0) {
    return Search::qs<next_type>(td, board, ply, pv, alpha, beta, depth, Move{},
                                 is_sing_search);
  }
  if (!is_root && board.is_repetition()) {
    const int sw = node_count & 1;
    return 2 * sw - 1;
  }
  Value best_score = -EVAL_INFINITE;
  NodeInfo info;
  Move tt_move;
  const bool smp = threads.size() > 1; // several search threads (Lazy SMP)
  Move sing_move;
  Move best_move;
  Value tt_value = -EVAL_INFINITE;
  Value sing_value = -EVAL_INFINITE;

  if (ply >= MAX_PLY) {
    return evaluate(td, board.get_position(), ply);
  }

  MoveListe liste;

  get_moves(board.get_position(), liste);
  if (liste.length() == 0) {
    return loss(ply);
  }

  if constexpr (is_root) {
    apply_root_filter(liste);
    if (td.num_pv_excluded > 0) {
      MoveListe filtered;
      for (int idx = 0; idx < liste.length(); ++idx) {
        bool excl = false;
        for (int e = 0; e < td.num_pv_excluded; ++e) {
          if (td.pv_excluded_moves[e] == liste[idx]) {
            excl = true;
            break;
          }
        }
        if (!excl) {
          filtered.add_move(liste[idx]);
        }
      }
      liste = filtered;
    }
  }

  if (!is_root) {
    alpha = std::max(loss(ply), alpha);
    beta = std::min(-loss(ply + 1), beta);
    if (alpha >= beta) {
      return alpha;
    }
  }

  if (!excluded.is_empty()) {
    MoveListe filtered;
    for (int idx = 0; idx < liste.length(); ++idx)
      if (liste[idx] != excluded)
        filtered.add_move(liste[idx]);
    liste = filtered;
    if (liste.length() == 0)
      return alpha; // can't happen (we gate on length > 1), but safe
  }

  auto key = board.get_current_key();
  const int tab_pieces = convert_on ? 0 : tablebase.num_pieces; // 0 without a database

  bool found_hash = find_tt(key, info);
  bool is_tt_pv = false;

  Value static_eval = -EVAL_INFINITE;

  if (excluded.is_empty()) {
    is_tt_pv = in_pv || (found_hash && info.ttPv);
    td.ttpv_stack[ply] = is_tt_pv;
  }
  // At root we can still use the tt_move for move_ordering
  if (in_pv && found_hash && info.flag != Flag::None && isEval(info.score)) {
    tt_move = info.tt_move;
    tt_value = value_from_tt(info.score, ply, board.get_position());
  }
  if (excluded.is_empty() && !in_pv && found_hash && info.flag != Flag::None &&
      isEval(info.score)) {
    tt_move = info.tt_move;
    tt_value = value_from_tt(info.score, ply, board.get_position());

    if (info.depth >= depth && info.flag != Flag::None) {
      if ((info.flag == TT_LOWER && tt_value >= beta) ||
          (info.flag == TT_UPPER && tt_value <= alpha) ||
          info.flag == TT_EXACT) {
        return tt_value;
      }
    } else if (TT_SHALLOW_MARGIN && info.depth >= depth - TT_SHALLOW_DEPTH &&
               info.flag == TT_LOWER && !isDecesive(tt_value) &&
               tt_value >= beta + TT_SHALLOW_MARGIN) {
      return tt_value; // one ply too shallow, but far above beta
    }
  }
  // No TT cutoffs at PV nodes (as in Stockfish): an exact-entry cutoff there
  // returns without a PV and truncates the reported line, which happens much
  // more often with helper threads filling the TT.

  if (found_hash && liste.length() > 1 && !tt_move.is_empty() &&
      depth >= SE_MIN_DEPTH && info.flag != Flag::None && !is_sing_search &&
      info.depth >= depth - (smp ? SMP_SE_TT_DEPTH_MARGIN : SE_TT_DEPTH_MARGIN) && info.flag != TT_UPPER &&
      isEval(info.score) && !isWinningEval(info.score)) {
    sing_move = tt_move;
    sing_value = tt_value;
  }

  // tablebase: a database draw, or a win/loss outside the window, ends the node. Probed before the
  // static eval (which would probe again and run the moves-left net); data generation keeps the old
  // order, it samples these positions with their static eval below.
  auto tb_cutoff = [&]() -> std::optional<Value> {
    if (!tablebase.loaded() || is_root || !excluded.is_empty())
      return std::nullopt;
    const TB_RESULT result =
        search_probe(board.get_position(), depth < (td.id == 0 ? TB_READ_DEPTH : TB_READ_DEPTH_HELPERS));
    if (result == TB_RESULT::UNKNOWN)
      return std::nullopt;
    const Value tb_value = (result == TB_RESULT::WIN)    ? -tbloss(ply)
                           : (result == TB_RESULT::LOSS) ? tbloss(ply)
                                                         : 0;
    if (tb_value == 0)
      return Value{0};
    if (((tb_value > 0 && tb_value >= beta) || (tb_value < 0 && tb_value <= alpha)) &&
        board.get_position().piece_count() <= tab_pieces && std::abs(tb_value) >= MAX_EVAL) {
      const auto mlh = get_mlh_estimate(td, board.get_position());
      return (result == TB_RESULT::WIN) ? Value(-tbloss(ply) + (300 - mlh)) : Value(tbloss(ply) - (300 - mlh));
    }
    return std::nullopt;
  };
  if (!reservoir.enabled) {
    if (const auto tb = tb_cutoff())
      return *tb;
  }

  // the moves of a node are all captures or all quiet
  const bool own_jumps = liste[0].is_capture();
  const auto opponent_jumps = [&] { return board.get_position().has_jumps(~board.get_mover()); };

  if (!own_jumps) {
    if (found_hash && std::abs(info.static_eval) < EVAL_INFINITE) {
      static_eval = value_from_tt(info.static_eval, ply, board.get_position());
    } else {
      static_eval = evaluate(td, board.get_position(), ply);
    }
  }
  // data generation (--generate): sample quiet search-tree positions
  if (reservoir.enabled && isEval(static_eval) && !own_jumps) {
    reservoir.add_sample(board.get_position(), static_eval);
  } else if (capture_reservoir.enabled && own_jumps) {
    capture_reservoir.add_sample(board.get_position(), 0);
  }

  const auto static_eval_index = ply + 4;
  td.static_evals[static_eval_index] = static_eval;

  bool improving = false;

  if (isEval(static_eval)) {
    if (isEval(td.static_evals[static_eval_index - 2])) {
      improving = static_eval > td.static_evals[static_eval_index - 2];
    } else if (isEval(td.static_evals[static_eval_index - 4])) {
      improving = static_eval > td.static_evals[static_eval_index - 4];
    }
  }

  if (reservoir.enabled) { // data generation: the database after the static eval (see above)
    if (const auto tb = tb_cutoff())
      return *tb;
  }

  // not in a singular verification: it asks about the other moves, not whether the position is good
  if (!is_tt_pv && excluded.is_empty() && depth <= RFP_MAX_DEPTH && static_eval >= beta &&
      tt_move.is_empty() &&
      board.get_position().piece_count() > tab_pieces &&
      !own_jumps && !isWinningEval(static_eval) &&
      (static_eval - RFP_BASE -
           (4 * RFP_SLOPE - RFP_IMPROVING_X4 * improving) * depth / 4 >=
       beta) && !opponent_jumps()) {
    return RFP_BLEND ? (RFP_BLEND_W * static_eval + (1024 - RFP_BLEND_W) * beta) /
                           1024
                     : static_eval;
  }

  // also when the opponent threatens a capture: that only makes a hopeless position worse
  if (!in_pv && depth <= RAZOR_MAX_DEPTH && isEval(static_eval) &&
      static_eval + RAZOR_BASE + RAZOR_QUAD_X4 * depth * depth / 4 <= alpha && !own_jumps) {
    return static_eval;
  }

  // a position already above beta counts as improving
  if (IMPROVING_BETA && isEval(static_eval) && static_eval >= beta)
    improving = true;

  int32_t *out = td.policy_state.out_buffer;
  bool computed = false;

  if constexpr (is_root) {
    if (!td.root_prev_best.is_empty())
      tt_move = td.root_prev_best;
  }

  int start_index = 0;
  if (!tt_move.is_empty()) {
    liste.move_to_front(0, tt_move);
    start_index += (liste[0] == tt_move);
  }

  const Color current_color = board.get_mover();
  auto oracle = [&](Move move) {
    // captures: by the captured material, or (from-to policy net, POLICY_CAPTURES) by the policy
    if (move.is_capture() && !(POLICY_HAS_CAPTURES && POLICY_CAPTURES)) {
      const uint32_t kings_captured = move.captures & board.get_position().K;
      const uint32_t pawns_captured = move.captures & (~board.get_position().K);
      return (int)(Bits::pop_count(kings_captured) * 14 +
                   Bits::pop_count(pawns_captured) * 10);
    }

    if (MATERIAL_EVAL_KING)
      return 0; // material-only test opponent: no policy net
    if (!computed) {
      // logits of the listed (legal) moves only
      if constexpr (DH_POLICY_RES == 0)
        out = policy.eval_moves(td.policy_state, board.get_position(), liste);
      else
        out = policy.get_raw_eval(td.policy_state, board.get_position());
      computed = true;
    }

    return out[policy_slot(move, board.get_position().color == BLACK)];
  };

  std::array<float, MAX_MOVES> move_prob; // valid (and read) only when have_prob
  bool have_prob = false;
  const Value old_alpha = alpha;
  const Value prob_beta = beta + prob_cut + PROBCUT_IMPROVING * improving;

  const bool tt_blocks =
      found_hash && info.depth >= depth - PROBCUT_TT_DEPTH && info.flag != TT_LOWER &&
      isEval(info.score) &&
      value_from_tt(info.score, ply, board.get_position()) < prob_beta;

  float searched_mass = 0.0f;
  // late move pruning: the policy mass to search first; not improving: twice the tail is skipped
  float lmp_limit = depth >= 0 && depth < (int)LMP_MASS.size() ? LMP_MASS[depth] : 2.0f;
  if (!improving)
    lmp_limit = 1.0f - 2.0f * (1.0f - lmp_limit);
  bool prefetched = false; // the hash entries of the moves from start_index on

  const bool may_defer = smp && SMP_DEFER && depth >= SMP_DEFER && liste.length() > 1;
  std::array<uint8_t, MAX_MOVES> deferred; // indices of the moves left for a second pass
  int num_deferred = 0;

  for (int n = 0; n < liste.length() + num_deferred; ++n) {
    const bool second_pass = n >= liste.length();
    const int i = second_pass ? deferred[n - liste.length()] : n;
    if (i == start_index && !second_pass) {
      // the policy net runs now: time to fetch the hash entries of the children
      if (liste.length() - start_index > 1) {
        for (int k = start_index; k < liste.length(); ++k)
          TT.prefetch(board.get_key_after(liste[k]));
        prefetched = true;
      }
      std::array<int, MAX_MOVES> logit; // policy outputs in list order
      if constexpr (DH_POLICY_RES == 0 && !POLICY_HAS_CAPTURES) {
        if (liste.length() - start_index > 1 && !liste[0].is_capture() && !MATERIAL_EVAL_KING) {
          policy.eval_list(td.policy_state, board.get_position(), liste, logit.data());
          liste.sort_by(logit.data(), start_index);
          computed = true;
        }
      }
      if (!computed) {
        liste.sort(board.get_position(), depth, ply, tt_move, start_index, oracle);
        if (computed && !liste[0].is_capture())
          for (int k = 0; k < liste.length(); ++k)
            logit[k] = out[policy_slot(liste[k], board.get_position().color == BLACK)];
      }

      if (computed && !liste[0].is_capture()) {
        float max_l = -1e9f;
        for (int k = 0; k < liste.length(); ++k) {
          move_prob[k] = logit[k] / 127.0f * POLICY_SCALE;
          max_l = std::max(max_l, move_prob[k]);
        }
        float sum = 0.0f;
        for (int k = 0; k < liste.length(); ++k) {
          move_prob[k] = std::exp(move_prob[k] - max_l);
          sum += move_prob[k];
        }
        for (int k = 0; k < liste.length(); ++k)
          move_prob[k] /= sum;
        have_prob = true;

      }
    }
    const Move move = liste[i];
    // quiet move after which the opponent can capture (the reply is forced):
    // only needed by FORCING_LMP / PROMO_EXT_FP
    bool gives_capture = false;
    if ((FORCING_LMP || PROMO_EXT_FP) && !move.is_capture()) {
      const Position &p = board.get_position();
      gives_capture = p.color == BLACK ? p.creates_shot<BLACK>(move.from, move.to)
                                       : p.creates_shot<WHITE>(move.from, move.to);
    }

    // another thread may have finished this node meanwhile
    if (smp && SMP_CUTCHECK && n > 0 && !in_pv && depth >= SMP_CUTCHECK && excluded.is_empty()) {
      NodeInfo now;
      if (find_tt(key, now) && now.depth >= depth && now.flag != Flag::None && isEval(now.score)) {
        const Value v = value_from_tt(now.score, ply, board.get_position());
        if ((now.flag == TT_LOWER && v >= beta) || (now.flag == TT_UPPER && v <= alpha) || now.flag == TT_EXACT)
          return v;
      }
    }

    const auto kings = board.get_position().K;
    // extension in 1/1024 ply; `extension` keeps only its sign for the
    // pruning/LMR decisions below
    int ext_fp = 0;
    if (liste.length() == 1) {
      ext_fp = SINGLE_EXT_FP;
    } else if (in_pv && move.is_capture()) {
      ext_fp = PV_CAPTURE_EXT_FP;
    } else if (move.is_capture() &&
               board.previous().has_jumps(~board.get_mover())) {
      ext_fp = RECAPTURE_EXT_FP;
    } else if (PROMO_EXT_FP && !move.is_capture() && move.is_promotion(kings) &&
               !gives_capture) {
      ext_fp = PROMO_EXT_FP; // quiet promotion, the new king cannot be taken at once
    }

    if (!is_root && excluded.is_empty() && !sing_move.is_empty() &&
        move == sing_move) {
      const Value s_beta = sing_value - SE_MARGIN_X16 * depth / 16;
      Line s_line;
      const Depth s_depth = (depth - 1) * SE_DEPTH_FP / 1024;
      Value s = SCORE_INFINITE;
      // the result of an earlier verification of this move, with several threads often another one's
      const uint64_t s_key = key ^ ((uint64_t(move.from) << 32 | move.to) * 0x9E3779B97F4A7C15ull);
      NodeInfo x;
      if (find_tt(s_key, x) && x.depth >= s_depth && isEval(x.score) &&
          (x.score >= s_beta ? x.flag == TT_LOWER : x.flag == TT_UPPER))
        s = x.score;
      if (s == SCORE_INFINITE) {
        s = search<NONPV>(td, cutnode, board, ply, s_line, s_beta - 1, s_beta, s_depth, move, true);
        if (isEval(s) && !isDecesive(s))
          TT.store_hash(false, s, static_eval, s_key, s >= s_beta ? TT_LOWER : TT_UPPER, s_depth, Move{}, false);
      }
      // se_tried++;
      if (s < s_beta) { // stage 1: plain extension
        ext_fp = SE_EXT_FP;
        if (!in_pv && s < s_beta - SE_DOUBLE_MARGIN &&
            10 * ply < SE_DOUBLE_PLY_X10 * td.root_depth) {
          ext_fp = SE_DOUBLE_EXT_FP;            // stage 3: double extension
        }
      } else if (s_beta >= beta && isEval(s)) { // stage 2: multi-cut
        return s_beta;
      } else if (tt_value >= beta) { // stage 4: negative extension
        ext_fp = -SE_NEG_EXT_FP;
      } else if (SE_NEG_CUTNODE && cutnode) { // stage 4b: at cut nodes
        ext_fp = -SE_NEG_CUT_EXT_FP;
      }
    }
    const int extension = (ext_fp > 0) - (ext_fp < 0);

    if (!second_pass && !is_root && have_prob && i >= LMP_MIN_INDEX && extension == 0 && !move.is_capture() &&
        depth < LMP_MASS.size() && searched_mass >= lmp_limit &&
        !(FORCING_LMP && gives_capture)) {
      continue; // note: searched_mass is not updated for skipped moves
    }

    BusyMark mark;
    if (may_defer) {
      const uint64_t child = key ^ ((uint64_t(move.from) << 32 | move.to) * 0x9E3779B97F4A7C15ull) ^
                             (move.captures * 0xD6E8FEB86659FD93ull);
      if (n > 0 && !second_pass && is_busy(child)) {
        deferred[num_deferred++] = i;
        if (have_prob)
          searched_mass += move_prob[i]; // it will be searched: later moves are pruned as without deferring
        continue;
      }
      mark.set(child);
    }

    Line local_pv;
    Value val = -SCORE_INFINITE;

    Depth reduction = Search::reduce(improving, i, depth, ply, board, move,
                                     in_pv, cutnode, have_prob ? move_prob[i] : 0.0f,
                                     have_prob);

    // reduction is in 1/1024 ply until here
    if (is_tt_pv && !in_pv) {
      reduction -= LMR_TTPV_FP + (tt_value > alpha ? LMR_TTPV_ALPHA_FP : 0) +
                   (info.depth >= depth ? LMR_TTPV_DEPTH_FP : 0);
    } else if (cutnode && move != tt_move && !tt_move.is_empty() &&
               !move.is_capture()) { // captures are not reduced
      reduction += LMR_CUTNODE_FP;
    }
    // LMR_CARRY_PCT: this percentage of the fractional part of the reduction is not thrown away but
    // carried into the reduced child's depth
    const int lmr_rem = (LMR_CARRY_PCT && reduction > 0 && extension <= 0)
                            ? (reduction % LMR_ONE) * LMR_CARRY_PCT / 100
                            : 0;
    reduction = reduction > 0 ? reduction / LMR_ONE : 0;

    reduction = (extension > 0 || reduction < 0) ? 0 : reduction;
    board.make_move(move);
    if (!prefetched)
      TT.prefetch(board.get_current_key());

    if (!in_pv && !isWinningEval(beta) && depth >= PROBCUT_MIN_DEPTH &&
        board.get_position().piece_count() > tab_pieces && !tt_blocks) {
      Line line;
      const int pc_acc =
          node_acc - PROBCUT_RED_FP - PROBCUT_IMP_RED_FP * improving;
      Depth newDepth = std::max(0, depth + fp_whole(pc_acc));
      td.ext_acc[ply + 1] = pc_acc - fp_whole(pc_acc) * LMR_ONE;
      Value board_val = -qs<NONPV>(td, board, ply + 1, line, -prob_beta,
                                   -prob_beta + 1, 0, Move{}, is_sing_search);

      if (board_val >= prob_beta) {
        Value value = -Search::search<NONPV>(td, !cutnode, board, ply + 1, line,
                                             -prob_beta, -prob_beta + 1,
                                             newDepth, Move{}, is_sing_search);

        if (value >= prob_beta) {
          board.undo_move();
          if (!PC_EXCL_FIX || excluded.is_empty())
            TT.store_hash(false, value_to_tt(value, ply, board.get_position()),
                          value_to_tt(static_eval, ply, board.get_position()),
                          key, TT_LOWER, newDepth,
                          (!move.is_capture()) ? move : Move{}, is_tt_pv);
          return !isDecesive(value) ? (value - prob_cut) : value;
        }
      }
    }

    const int child_acc = node_acc + ext_fp;
    Depth new_depth = std::max(0, depth - 1 + fp_whole(child_acc));
    if (in_pv && !tt_move.is_empty() && move == tt_move)
      new_depth = std::max(new_depth, 1); // the hash move of a PV node never drops straight into the quiescence search
    td.ext_acc[ply + 1] = child_acc - fp_whole(child_acc) * LMR_ONE;

    if (reduction != 0) {

      td.ext_acc[ply + 1] -= lmr_rem;
      val = -Search::search<NONPV>(
          td, true, board, ply + 1, local_pv, -alpha - 1, -alpha,
          std::max(0, new_depth - reduction), Move{}, is_sing_search);
      td.ext_acc[ply + 1] += lmr_rem;

      if (val > alpha) {
        val = -Search::search<NONPV>(td, !cutnode, board, ply + 1, local_pv,
                                     -alpha - 1, -alpha, new_depth, Move{},
                                     is_sing_search);
      }
    } else if (!in_pv || i != 0) {

      val = -Search::search<NONPV>(td, !cutnode, board, ply + 1, local_pv,
                                   -alpha - 1, -alpha, new_depth, Move{},
                                   is_sing_search);
    }

    if (in_pv && (i == 0 || val > alpha)) {
      val = -Search::search<PV>(td, false, board, ply + 1, local_pv, -beta,
                                -alpha, new_depth, Move{}, is_sing_search);
    }

    board.undo_move();

    if (have_prob && !second_pass) {
      searched_mass += move_prob[i];
    };

    if (val > best_score) {
      best_score = val;

      if (val > alpha) {
        best_move = move;

        if constexpr (is_root) {
          if (val > td.root_partial_score || td.root_partial_stale) {
            td.root_partial = move;
            td.root_partial_score = val;
            td.root_partial_lower = val >= beta;
            td.root_partial_stale = false;
          }
        }

        if (val >= beta) {
          best_move = move;
          best_score = val;
#ifdef SEARCH_STATS
          {
            auto &cs = td.cut_stats;
            cs.cutoffs++;
            cs.cut_first += (i == 0);
            cs.cut_tt += (start_index == 1 && i == 0);
            if (computed && i >= start_index && !move.is_capture()) {
              const int k = start_index; // 0: no TT move, 1: TT move failed
              const int rank = i - start_index;
              cs.pol_cutoffs[k]++;
              cs.pol_rank[k][std::min(rank, 3)]++;
              cs.pol_rank_sum[k] += rank;
            }
          }
#endif
          break;
        }

        pv.concat(move, local_pv);
        alpha = val;
        // remaining moves only need to beat a better alpha: search shallower
        if (!is_root && ALPHA_RAISE_RED_FP && depth > ALPHA_RAISE_MIN_D &&
            depth < ALPHA_RAISE_MAX_D && !isDecesive(val)) {
          node_acc -= ALPHA_RAISE_RED_FP;
          depth += fp_whole(node_acc);
          node_acc -= fp_whole(node_acc) * LMR_ONE;
          // SPSA can combine a large reduction with a small ALPHA_RAISE_MIN_D;
          // depth < 0 would divide by zero in the fail-high blend below
          depth = std::max(depth, 0);
        }
        if constexpr (is_root) {
          if (td.id == 0) {
            glob_current_score = val;
            glob.new_move();
          }
        }
      }
    }
  }
  if (FH_BLEND_K_X4 > 0 && excluded.is_empty() && !is_root && best_score >= beta &&
      isEval(best_score) && !isDecesive(best_score) && !isDecesive(beta)) {
    best_score = (best_score * depth * 4 + FH_BLEND_K_X4 * beta) / (depth * 4 + FH_BLEND_K_X4);
  }
  if (excluded.is_empty() && !is_root) {
    // a node failing low below a tt-pv parent keeps the pv flag
    if (TTPV_PROPAGATE && best_score <= old_alpha && ply > 0)
      is_tt_pv = is_tt_pv || td.ttpv_stack[ply - 1];
    Value tt_value = value_to_tt(best_score, ply, board.get_position());
    Flag flag;
    if (best_score <= old_alpha) {
      flag = TT_UPPER;
    } else if (best_score >= beta) {
      flag = TT_LOWER;
    } else {
      flag = TT_EXACT;
    }
    Move store_move = (best_move.is_capture()) ? Move{} : best_move;

    TT.store_hash(in_pv, tt_value,
                  value_to_tt(static_eval, ply, board.get_position()), key,
                  flag, depth, store_move, is_tt_pv);
  }

  return best_score;
}

template <NodeType type>
Value qs(ThreadData &td, Board &board, Ply ply, Line &pv, Value alpha,
         Value beta, Depth depth, Move excluded, bool is_sing_search) {
  constexpr bool in_pv = (type != NONPV);
  constexpr NodeType next_type = (type == ROOT) ? PV : type;
  pv.clear();
  const uint64_t node_count = td.inc_nodes();
  check_stop(td, node_count);
  if (board.is_repetition()) {
    const int sw = node_count & 1;
    return 2 * sw - 1;
  }

  if (ply >= MAX_PLY) {
    return evaluate(td, board.get_position(), ply);
  }
  if (ply > td.sel_depth)
    td.sel_depth = ply;

  const auto key = board.get_current_key();

  NodeInfo info;
  bool found_hash = find_tt(key, info);

  bool is_tt_pv = in_pv || (found_hash && info.ttPv);
  if (!in_pv && info.depth >= 0 && found_hash && info.flag != Flag::None &&
      isEval(info.score)) {

    const auto tt_value = value_from_tt(info.score, ply, board.get_position());
    if ((info.flag == TT_LOWER && tt_value >= beta) ||
        (info.flag == TT_UPPER && tt_value <= alpha) || info.flag == TT_EXACT) {
      return tt_value;
    }
  }
  Value static_eval = -SCORE_INFINITE;
  if (found_hash && std::abs(info.static_eval) < EVAL_INFINITE) {
    static_eval = value_from_tt(info.static_eval, ply, board.get_position());
  }

  Value bestValue = -SCORE_INFINITE;
  MoveListe moves;
  get_captures(board.get_position(), moves);

  if (moves.length() == 0) {
    if (board.get_position().is_end()) {
      return loss(ply);
    }

    // opponent threatens a capture, we have none: 1-ply search (QS_THREAT_PLIES:
    // also after up to this many capture plies inside qsearch)
    if (depth <= 0 && depth >= -QS_THREAT_PLIES &&
        board.get_position().has_jumps(~board.get_mover())) {
      return Search::search<next_type>(td, false, board, ply, pv, alpha, beta,
                                       1, Move{}, is_sing_search);
    }

    Value net_val;
    if (std::abs(static_eval) < EVAL_INFINITE) {
      net_val = static_eval;
    } else {
      net_val = evaluate(td, board.get_position(), ply);
      TT.store_hash(in_pv, -SCORE_INFINITE,
                    value_to_tt(net_val, ply, board.get_position()), key,
                    TT_LOWER, 0, Move{}, is_tt_pv);
    }

    return net_val;
  }

  moves.sort(board.get_position(), depth, ply, Move{}, 0, [&](Move move) {
    const uint32_t kings_captured = move.captures & board.get_position().K;
    const uint32_t pawns_captured = move.captures & (~board.get_position().K);
    return (int)(Bits::pop_count(kings_captured) * 14 +
                 Bits::pop_count(pawns_captured) * 10);
  });
  Value old_alpha = alpha;
  for (int i = 0; i < moves.length(); ++i) {

    Move move = moves[i];
    Line localPV;
    board.make_move(move);
    TT.prefetch(board.get_current_key());
    Value value;
    value = -Search::qs<next_type>(td, board, ply + 1, localPV, -beta, -alpha,
                                   depth - 1, Move{}, is_sing_search);
    board.undo_move();

    if (value > bestValue) {
      bestValue = value;
      if (value > alpha) {
        pv.concat(move, localPV);
        if (value >= beta)
          break;
        alpha = value;
      }
    }
  }
  // fail-high blend in qsearch
  if (QS_BLEND && bestValue >= beta && !isDecesive(bestValue) &&
      !isDecesive(beta))
    bestValue = (QS_BLEND_W * bestValue + (1024 - QS_BLEND_W) * beta) / 1024;
  if (excluded.is_empty()) {
    Value tt_value = value_to_tt(bestValue, ply, board.get_position());
    Flag flag;
    if (bestValue <= old_alpha) {
      flag = TT_UPPER;
    } else if (bestValue >= beta) {
      flag = TT_LOWER;
    } else {
      flag = TT_EXACT;
    }
    TT.store_hash(in_pv, tt_value,
                  value_to_tt(static_eval, ply, board.get_position()), key,
                  flag, 0, Move{}, is_tt_pv);
  }

  return bestValue;
}
inline Value asp_delta(Value s) {
  const Value a = std::abs(s);
  return asp_wind + (a > ASP_THRESHOLD ? (a - ASP_THRESHOLD) * ASP_SLOPE_FP / 1024 : 0);
}
Value search_asp(ThreadData &td, Board &board, Value last_score, Depth depth) {
  const int MAX_RESEARCH = ASP_MAX_RESEARCH;
  if (depth >= 3 && isEval(last_score)) {
    Value delta = asp_delta(last_score);
    Value alpha = std::max(last_score - delta, -EVAL_INFINITE);
    Value beta = std::min(last_score + delta, (Value)EVAL_INFINITE);
    int failed_high = 0;
    for (int tries = 0; tries < MAX_RESEARCH; ++tries) {
      td.root_partial_stale = !td.root_partial.is_empty();
      Line line;
      // after a fail high the re-search may be shallower (Stockfish-style)
      const int asp_acc = -ASP_FH_RED_FP * failed_high;
      const Depth asp_depth = std::max(1, depth + fp_whole(asp_acc));
      td.ext_acc[0] = asp_acc - fp_whole(asp_acc) * LMR_ONE;
      const Value score = search<ROOT>(td, false, board, 0, line, alpha, beta,
                                       asp_depth, Move{}, false);
      if (score <= alpha) {
        ++td.asp_fail_lows;
        td.asp_fail_low_score = score;
        failed_high = 0;
        beta = (alpha + beta) / 2;
        alpha = std::max(score - delta, -EVAL_INFINITE);
        if (tries == MAX_RESEARCH - 2)
          alpha = -EVAL_INFINITE;
      } else if (score >= beta) {
        ++td.asp_fail_highs;
        if (!td.root_partial.is_empty())
          td.root_prev_best = td.root_partial;
        beta = std::min(score + delta, (Value)EVAL_INFINITE);
        if (tries == MAX_RESEARCH - 2)
          beta = EVAL_INFINITE;
        ++failed_high;
      } else {
        td.main_pv = line;
        return score;
      }
      delta = delta * ASP_GROWTH_X100 / 100;
    }
  }
  Line line;
  td.ext_acc[0] = 0;
  td.root_partial_stale = !td.root_partial.is_empty();
  const Value value = search<ROOT>(td, false, board, 0, line, -EVAL_INFINITE,
                                   EVAL_INFINITE, depth, Move{}, false);
  td.main_pv = line;
  return value;
}

} // namespace Search
