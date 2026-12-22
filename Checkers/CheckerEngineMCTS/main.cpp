// DarkHorse-MCTS: MCTS (PUCT) with the transformer net on a GPU: policy head for the priors, value head for
// the evaluations. No NNUE nets (owner, 2026-12-13). Research engine; see Mcts.h and
// Training/notes/transformer_vast.md. Positions, move generator, tablebases: Checkers/CheckerEngineX.
#include "CmdParser.h"
#include "MGenerator.h"
#include "Mcts.h"
#include "MoveListe.h"
#include "PolicyNet.h"
#include "ValueOracle.h"
#include "types.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sys/ioctl.h>
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <iostream>
#include <random>
#include <string>
#include <vector>

static void print_help() {
  std::cout << R"(DarkHorse-MCTS: MCTS with the transformer net, policy and value head (research engine)

  --net FILE                the net NAME.pt (TorchScript; Training/scripts/export_transformer.py writes it,
                            NAME.onnx for TensorRT and NAME.dht for the own back end); it must have a value
                            head (the export then writes NAME.value); default:
                            Training/Networks/mcts/default.pt (a link to the net of choice)
  --q8 0|1                  1: the own back end computes the four big matrix products of every block with int8
                            operands from NAME.q8 (Training/scripts/export_q8.py); default 1 when NAME.q8 is
                            next to the net (and --backend is auto or own), else 0 (fp16)
  --backend auto|torch|trt|own
                            auto (default): TensorRT on a GPU when NAME.onnx is there and the engine was built
                            with TensorRT, else the engine's own CUDA kernels when NAME.dht is there, else
                            LibTorch. TensorRT: the first run with a net compiles it for this GPU (~30 s),
                            checks the result against LibTorch and stores the plan next to the net. own: needs
                            only the NVIDIA driver; every start checks the results against a CPU reference
                            and batches of all sizes against each other. A build without LibTorch
                            (DarkHorse-MCTS-own) has only this back end.
  --trt_check 1             check a stored TensorRT plan against LibTorch again; own back end: check all 256
                            self-check positions against the CPU reference (default: 8)
  --device auto|cuda|cpu    default auto (GPU if there is one)
  --precision auto|bf16|fp16|fp32   LibTorch only; default auto (bf16 on a GPU, fp32 on the CPU)

Without a mode option the engine speaks the match protocol of MainEngine on stdin / stdout
(Train --match; "search MS" = time per move):

  --search                  search one position and print the result
      --position FEN        default: the start position
      --time MS             default 1000
  --policy_dump FILE        for every FEN in FILE: the legal moves with their policy logits (checks)

Search options:
  --evals N                 stop after N net evaluations per move (default: time only)
  --oracle CMD              test: the value of every evaluated position comes from an external search instead
                            of the value head: CMD (run by sh) must speak MainEngine's rescoring protocol
                            (--eval-loop --no_mlh ...). If CMD also prints the moves' scores (--children
                            --children_ft), the priors come from them too: softmax(score / 20), the training
                            target. --oracle_workers N (default 1) such processes share a batch. Compare at
                            equal --evals, not at equal time
  --batch N                 positions per GPU call the search aims at (default 16)
  --headroom N              room in a GPU call beyond --batch for the positions behind new capture nodes
                            (default 8; 0: a batch that overflows goes in a second call)
  --cpuct X                 exploration constant (default 1.5)
  --cpuct_base X            cpuct grows with the parent's visits N: cpuct + factor * ln((N + X) / X) (AlphaZero:
                            --cpuct 1.25 --cpuct_base 19652 --cpuct_factor 1); default 0 = constant cpuct
  --cpuct_factor X          see --cpuct_base (default 1)
  --fpu X                   first-play-urgency reduction (default 0.3): a move never visited counts as
                            the parent's value - X * sqrt(policy mass of the visited moves)
  --policy_temp X           priors = softmax(logits / X) (default 1.0)
  --value_greedy 1          test: value only: every move evaluated once by the value head (captures resolved,
                            database), the best by that value is played; no deeper search (default 0)
  --value_scale X           value = tanh(127 * value logit / X) (default 254 = the value head's training target)
  --collisions N            simulations per batch that may end at a node already waiting (default 16)
  --dag 0|1                 merge transpositions: one node per position (and set of positions that can still
                            be repeated) instead of one per move order (default 1)
  --verify 1                test: check the whole search graph after every search (aborts on an error)
  --policy_cache MB         cache of policy results by position (default 64, 0 = none): a position reached
                            again by another move order needs no second evaluation
  --cache_check 1           test: cache hits are evaluated anyway and compared with the cached priors
  --stats 1                 match protocol: one line per search on stderr (evaluations, cache hits,
                            simulations, depth, time)
  --solver 0|1              proof propagation (MCTS-Solver): proven wins / draws / losses are passed up the
                            graph, proven nodes keep their exact value and are not searched further; the quickest
                            proven win and the longest proven loss are chosen (default 1)
  --capture_direct 0|1      1 (default): a position with a choice between captures is evaluated by the net
                            itself, only single forced captures are followed; 0: every capture position takes
                            its value from the positions without a capture behind its forced sequences
  --max_nodes N             stop a search when its graph has N nodes (default 0 = no limit; ~250 bytes each)
  --cuda_graphs 0|1          TensorRT: replay each batch size's call as a CUDA graph (default 1; checked at
                            start against normal calls, identical logits)
  --search_file FILE        one search per FEN line of FILE (--time, --evals), result lines and the means
  --tb_path DIR             endgame database (Kingsrow WLD); --tb_pieces N (default 8), --tb_cache MB (64)
  --aux_path DIR            with --tb_path: MTC or DTW database; a won or lost root position in it is played from it
                            without a search, by the shortest win or the longest loss (also with --evals 1)
)";
}

static std::string move_text(const Move &m) {
  return std::to_string(m.get_from_index() + 1) + (m.is_capture() ? "x" : "-") +
         std::to_string(m.get_to_index() + 1);
}

static float opt_float(CmdParser &parser, const char *name, float fallback) {
  return parser.has_option(name) ? std::stof(parser.as<std::string>(name)) : fallback;
}

// move probabilities from the search values: q back to an eval (q = tanh(eval / value_scale)), then
// softmax(eval / 20), the temperature of the policy net's training targets (soft labels T = 20 over the child
// scores). Moves never visited (no value) get none; evals are clamped to +-1000 (proven results).
static float g_value_scale = 254.0f;
constexpr double PROB_TEMPERATURE = 20.0;

static std::vector<double> move_probabilities(const MctsResult &r) {
  std::vector<double> ev(r.moves.size()), p(r.moves.size(), 0.0);
  double mx = -1e30;
  for (size_t i = 0; i < r.moves.size(); ++i) {
    const MctsRootMove &m = r.moves[i];
    if (!m.visits && !m.exact)
      continue;
    const double q = std::clamp(static_cast<double>(m.q), -0.999999, 0.999999);
    ev[i] = std::clamp(g_value_scale * std::atanh(q), -1000.0, 1000.0) / PROB_TEMPERATURE;
    mx = std::max(mx, ev[i]);
  }
  double sum = 0.0;
  for (size_t i = 0; i < r.moves.size(); ++i)
    if (r.moves[i].visits || r.moves[i].exact)
      sum += (p[i] = std::exp(ev[i] - mx));
  for (double &x : p)
    x = sum > 0.0 ? x / sum : 0.0;
  return p;
}

// --search: one status line, rewritten in place (terminal) about every 0.1 s, pv changes included; it is kept (new
// line) only when the best move changes. Every line fits the terminal: the pv is cut. Piped output: only the kept
// lines.
class SearchDisplay {
public:
  SearchDisplay() : tty(isatty(STDOUT_FILENO) != 0), width(terminal_width()) {}

  void update(const MctsResult &r) {
    const bool changed = shown && !(r.best == best);
    if (changed && tty)
      std::cout << "\n"; // keep the line of the old pv
    if (tty)
      std::cout << "\r\x1b[K" << fit(status(r)) << std::flush;
    else if (changed || !shown)
      std::cout << fit(status(r)) << std::endl;
    best = r.best;
    shown = true;
  }

  void finish(const MctsResult &r) {
    if (tty && shown)
      std::cout << "\r\x1b[K" << fit(status(r)) << "\n";
    std::cout << "\n" << fit("bestmove " + (r.best.is_empty() ? std::string("none") : move_text(r.best)) + "  q " +
                             signed_fixed(r.q, 3) + "  score " + std::to_string(r.score) + proof_text(r))
              << "\n";
    if (!r.db_text.empty())
      std::cout << r.db_text << "\n";
    std::cout << fit("pv" + pv_text(r.pv)) << "\n\n";
    const std::vector<double> prob = move_probabilities(r);
    std::cout << "  move        visits   prior        q       p\n";
    for (size_t i = 0; i < r.moves.size(); ++i) {
      const MctsRootMove &m = r.moves[i];
      char line[160];
      std::snprintf(line, sizeof line, "  %-8s %9u   %5.3f   %6s   %5s%s", move_text(m.move).c_str(), m.visits,
                    m.prior, (m.visits || m.exact) ? signed_fixed(m.q, 3).c_str() : "-",
                    (m.visits || m.exact) ? fixed(prob[i], 3).c_str() : "-",
                    m.exact ? (m.dist ? ("  proven, " + std::to_string(m.dist) + " plies").c_str() : "  exact") : "");
      std::cout << line << "\n";
    }
    std::cout << "\n"
              << fit("evals " + compact(r.evals) + " (" + compact(static_cast<uint64_t>(r.seconds > 0 ? r.evals / r.seconds : 0)) +
                     "/s, net " + fixed(r.net_seconds, 2) + " s of " + fixed(r.seconds, 2) + " s)  sims " +
                     compact(r.simulations) + "  nodes " + compact(r.nodes) + "  cache hits " + compact(r.cache_hits) +
                     "  proven " + compact(r.proven) + "  depth " + fixed(r.depth, 1) + "/" + std::to_string(r.seldepth))
              << std::endl;
    if (!r.verify.empty())
      std::cout << r.verify << std::endl;
  }

private:
  bool tty;
  size_t width;
  bool shown = false;
  Move best{};

  static size_t terminal_width() {
    winsize w{};
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &w) == 0 && w.ws_col >= 40)
      return w.ws_col;
    if (const char *c = std::getenv("COLUMNS"); c && std::atoi(c) >= 40)
      return static_cast<size_t>(std::atoi(c));
    return 120;
  }
  static std::string fixed(double x, int digits) {
    char b[32];
    std::snprintf(b, sizeof b, "%.*f", digits, x);
    return b;
  }
  static std::string signed_fixed(double x, int digits) {
    char b[32];
    std::snprintf(b, sizeof b, "%+.*f", digits, x);
    return b;
  }
  static std::string compact(uint64_t n) {
    if (n < 10000)
      return std::to_string(n);
    if (n < 10000000)
      return fixed(n / 1e3, n < 100000 ? 1 : 0) + "k";
    return fixed(n / 1e6, n < 100000000 ? 2 : 1) + "M";
  }
  static std::string pv_text(const std::vector<Move> &pv) {
    std::string t;
    for (const Move &m : pv)
      t += " " + move_text(m);
    return t;
  }
  static std::string proof_text(const MctsResult &r) {
    if (r.root_lo != r.root_hi)
      return "";
    return r.root_lo > 0 ? "  (proven win)" : r.root_lo < 0 ? "  (proven loss)" : "  (proven draw)";
  }
  std::string status(const MctsResult &r) const {
    char head[200];
    std::snprintf(head, sizeof head, "q %s  score %4d  %5.1f s  evals %5s  depth %4.1f/%-2d  pv",
                  signed_fixed(r.q, 3).c_str(), r.score, r.seconds, compact(r.evals).c_str(), r.depth, r.seldepth);
    return head + pv_text(r.pv);
  }
  // cut at the last whole move that fits (one column kept free: no wrap in any terminal)
  std::string fit(const std::string &line) const {
    if (line.size() < width)
      return line;
    size_t cut = line.rfind(' ', width - 5);
    if (cut == std::string::npos)
      cut = width - 5;
    return line.substr(0, cut) + " ...";
  }
};

static void print_result(const MctsResult &r) {
  const double ms = r.seconds * 1000.0;
  std::cout << "bestmove " << (r.best.is_empty() ? std::string("none") : move_text(r.best)) << " score " << r.score
            << " q " << std::fixed << std::setprecision(3) << r.q << " evals " << r.evals << " cache " << r.cache_hits
            << " batches " << r.batches << " transpositions " << r.transpositions << " catchups " << r.catchups << " proven " << r.proven << " bounds " << r.root_lo << " " << r.root_hi
            << " sims " << r.simulations << " nodes " << r.nodes << " (reused " << r.reused << ") depth "
            << std::setprecision(1) << r.depth << " seldepth " << r.seldepth << " time_ms " << std::setprecision(0)
            << ms << " net_ms " << r.net_seconds * 1000.0 << " evals/s " << (r.seconds > 0 ? r.evals / r.seconds : 0.0)
            << std::endl;
  if (!r.db_text.empty())
    std::cout << r.db_text << std::endl;
  if (!r.verify.empty())
    std::cout << r.verify << std::endl;
  if (r.cache_checked)
    std::cout << "cache check: " << r.cache_checked << " hits evaluated again, largest prior difference "
              << std::setprecision(5) << r.cache_max_diff << std::endl;
  std::cout << "pv";
  for (const Move &m : r.pv)
    std::cout << " " << move_text(m);
  std::cout << std::endl;
  const std::vector<double> prob = move_probabilities(r);
  for (size_t i = 0; i < r.moves.size(); ++i) {
    const MctsRootMove &m = r.moves[i];
    std::cout << "  " << std::left << std::setw(7) << move_text(m.move) << std::right << " visits " << std::setw(7)
              << m.visits << "  prior " << std::setprecision(3) << m.prior << "  q " << std::showpos << m.q
              << std::noshowpos << "  p ";
    if (m.visits || m.exact)
      std::cout << std::setprecision(3) << prob[i];
    else
      std::cout << "  -  ";
    std::cout << (m.exact ? "  exact" : "") << (m.dist ? "  plies " + std::to_string(m.dist) : "") << std::endl;
  }
}

int main(int argl, const char **argc) {
  CmdParser parser;
  parser.parse(argl, argc);
  if (parser.has_option("help")) {
    print_help();
    return 0;
  }

  if (parser.has_option("tb_path")) {
    tablebase.cache_size = parser.has_option("tb_cache") ? parser.as<int>("tb_cache") : 64;
    if (!tablebase.load_table_base(parser.as<std::string>("tb_path"),
                                   parser.has_option("tb_pieces") ? parser.as<int>("tb_pieces") : 8))
      return 1;
    if (parser.has_option("aux_path") && !tablebase.load_aux_base(parser.as<std::string>("aux_path"), 12))
      return 1;
  }

  MctsParams params;
  params.cpuct = opt_float(parser, "cpuct", params.cpuct);
  params.cpuct_base = opt_float(parser, "cpuct_base", params.cpuct_base);
  params.cpuct_factor = opt_float(parser, "cpuct_factor", params.cpuct_factor);
  params.fpu_reduction = opt_float(parser, "fpu", params.fpu_reduction);
  params.value_greedy = parser.has_option("value_greedy") && parser.as<int>("value_greedy") != 0;
  params.policy_temp = opt_float(parser, "policy_temp", params.policy_temp);
  params.value_scale = opt_float(parser, "value_scale", params.value_scale);
  if (parser.has_option("batch"))
    params.batch = std::max(1, parser.as<int>("batch"));
  if (parser.has_option("collisions"))
    params.max_collisions = std::max(0, parser.as<int>("collisions"));
  params.cache_check = parser.has_option("cache_check") && parser.as<int>("cache_check") != 0;
  params.dag = !parser.has_option("dag") || parser.as<int>("dag") != 0;
  params.verify = parser.has_option("verify") && parser.as<int>("verify") != 0;
  params.solver = !parser.has_option("solver") || parser.as<int>("solver") != 0;
  if (parser.has_option("capture_direct"))
    params.capture_direct = parser.as<int>("capture_direct") != 0;
  if (parser.has_option("max_nodes"))
    params.max_nodes = static_cast<uint64_t>(std::max(0, parser.as<int>("max_nodes")));
  g_value_scale = params.value_scale;
  const bool stats = parser.has_option("stats") && parser.as<int>("stats") != 0;
  const int cache_mb = parser.has_option("policy_cache") ? std::max(0, parser.as<int>("policy_cache")) : 64;
  const uint64_t max_evals = parser.has_option("evals") ? static_cast<uint64_t>(parser.as<int>("evals")) : 0;

  PolicyNetOptions net_options;
  net_options.file = parser.has_option("net") ? parser.as<std::string>("net") : DH_MCTS_DEFAULT_NET;
  if (parser.has_option("device"))
    net_options.device = parser.as<std::string>("device");
  if (parser.has_option("precision"))
    net_options.precision = parser.as<std::string>("precision");
  if (parser.has_option("backend"))
    net_options.backend = parser.as<std::string>("backend");
  // int8 by default (owner, 2026-12-14): ~1.19x the evaluations at batch 16, play equal to fp16 at equal
  // evaluations; in the Windows DLL the fp16 path also froze the desktop in long analyses, int8 did not
  if (parser.has_option("q8"))
    net_options.q8 = parser.as<int>("q8") != 0;
  else
    net_options.q8 = (net_options.backend == "auto" || net_options.backend == "own") &&
                     std::filesystem::exists(std::filesystem::path(net_options.file).replace_extension(".q8"));
  if (net_options.q8 && net_options.backend == "auto")
    net_options.backend = "own";
  net_options.max_batch = params.batch + (parser.has_option("headroom") ? std::max(0, parser.as<int>("headroom"))
                                                                      : BATCH_HEADROOM);
  net_options.check = parser.has_option("trt_check") && parser.as<int>("trt_check") != 0;
  net_options.cuda_graphs = !parser.has_option("cuda_graphs") || parser.as<int>("cuda_graphs") != 0;
  net_options.check_tokens = mcts_check_positions(256);
  PolicyNet net;
  std::string error;
  if (!net.load(net_options, &error)) {
    std::cerr << "cannot load the net: " << error << std::endl;
    return 1;
  }

  if (!net.has_value_head()) {
    std::cerr << "the net " << net_options.file << " has no value head: the search needs one (export a checkpoint "
              << "with a value head)" << std::endl;
    return 1;
  }

  Mcts mcts(net);
  mcts.params = params;
  mcts.set_policy_cache(cache_mb);
  // test switch: values from external searches (ValueOracle.h); DH_ORACLE_DEBUG=1 prints every position and score
  std::unique_ptr<ValueOracle> oracle;
  if (parser.has_option("oracle")) {
    oracle = std::make_unique<ValueOracle>(parser.as<std::string>("oracle"),
                                           parser.has_option("oracle_workers") ? parser.as<int>("oracle_workers") : 1);
    const bool debug = std::getenv("DH_ORACLE_DEBUG") != nullptr;
    mcts.oracle = [&oracle, debug](const std::vector<Position> &pos, std::vector<std::vector<int>> &out) {
      oracle->evaluate(pos, out);
      if (debug)
        for (size_t i = 0; i < pos.size(); ++i) {
          std::cerr << "oracle " << pos[i].get_fen_string();
          for (int v : out[i])
            std::cerr << " " << v;
          std::cerr << std::endl;
        }
    };
  }

  if (parser.has_option("policy_dump")) {
    // FEN -> "n" then per legal move "from to captures logit" (bit squares, captures as a mask), then
    // "v LOGIT" = the value head's output (mover's view; a categorical head: the logit of its mean)
    std::ifstream in(parser.as<std::string>("policy_dump"));
    if (!in) {
      std::cerr << "cannot open " << parser.as<std::string>("policy_dump") << std::endl;
      return 1;
    }
    std::string fen;
    while (std::getline(in, fen)) {
      if (fen.empty())
        continue;
      Position pos = Position::pos_from_fen(fen);
      MoveListe liste;
      get_moves(pos, liste);
      const float *logits = mcts.policy_logits(pos);
      std::printf("%d", liste.length());
      for (int k = 0; k < liste.length(); ++k)
        std::printf(" %u %u %u %.5f", liste[k].get_from_index(), liste[k].get_to_index(), liste[k].captures,
                    logits[liste[k].policy_index_ft(pos.color == BLACK)]);
      std::printf(" v %.5f\n", logits[Mcts::VALUE_SLOT]);
    }
    return 0;
  }

  if (parser.has_option("search_file")) {
    // one search per FEN line (a new game each); one result line per search and the means at the end
    std::ifstream in(parser.as<std::string>("search_file"));
    if (!in) {
      std::cerr << "cannot open " << parser.as<std::string>("search_file") << std::endl;
      return 1;
    }
    const int time_ms = parser.has_option("time") ? parser.as<int>("time") : 1000;
    std::cout << "net " << net.description() << "; batch " << params.batch
              << std::endl;
    double evals = 0, sims = 0, seconds = 0, net_seconds = 0, batches = 0;
    int searches = 0;
    std::string line;
    while (std::getline(in, line)) {
      if (line.empty() || line[0] == '#')
        continue;
      mcts.new_game(Position::pos_from_fen(line));
      const MctsResult r = mcts.search(time_ms, max_evals, nullptr);
      if (r.moves.size() <= 1)
        continue; // forced moves are not searched
      std::cout << "position " << line << std::endl;
      print_result(r);
      ++searches;
      evals += static_cast<double>(r.evals);
      sims += static_cast<double>(r.simulations);
      batches += static_cast<double>(r.batches);
      seconds += r.seconds;
      net_seconds += r.net_seconds;
    }
    if (searches)
      std::cout << std::fixed << std::setprecision(2) << "MEAN searches " << searches << " evals " << evals / searches
                << " sims " << sims / searches << " batches " << batches / searches << " time_ms "
                << 1000.0 * seconds / searches << " net_ms " << 1000.0 * net_seconds / searches << " evals/s "
                << evals / seconds << std::endl;
    return 0;
  }

  if (parser.has_option("search")) {
    const Position pos = parser.has_option("position")
                             ? Position::pos_from_fen(parser.as<std::string>("position"))
                             : Position::get_start_position();
    const int time_ms = parser.has_option("time") ? parser.as<int>("time") : 1000;
    std::cout << "net " << net.description() << "; batch " << params.batch << ", cpuct " << params.cpuct
              << ", fpu " << params.fpu_reduction << ", policy cache " << cache_mb << " MB"
              << (params.dag ? ", dag" : ", tree")
              << (tablebase.loaded() ? ", tablebase" : "") << std::endl;
    pos.print_position();
    mcts.new_game(pos);
    SearchDisplay display;
    const MctsResult r = mcts.search(time_ms, max_evals, [&](const MctsResult &p) { display.update(p); });
    display.finish(r);
    return 0;
  }

  // match protocol (MainEngine: main.cpp, Training/Match.cpp)
  std::string current;
  bool report_score = false;
  mcts.new_game(Position::get_start_position());
  while (std::cin >> current) {
    if (current == "init") {
      std::string hash_string; // hash size: no transposition table here
      std::cin >> hash_string;
      std::cout << "init_ready"
                << "\n";
    } else if (current == "new_game") {
      std::string position;
      std::cin >> position;
      mcts.new_game(Position::pos_from_fen(position));
      std::cout << "game_ready"
                << "\n";
    } else if (current == "new_move") {
      Move move;
      std::vector<uint32_t> squares;
      std::string line;
      std::cin >> line;
      while (!line.empty()) {
        if (line == "end_move")
          break;
        squares.emplace_back(std::stoi(line));
        std::cin >> line;
      }
      move.from = 1u << squares[0];
      move.to = 1u << squares[1];
      for (size_t i = 2; i < squares.size(); ++i)
        move.captures |= 1u << squares[i];
      mcts.play(move);
      std::cout << "update_ready"
                << "\n";
    } else if (current == "report_score") {
      report_score = true;
    } else if (current == "search") {
      std::string time_string;
      std::cin >> time_string;
      const MctsResult r = mcts.search(std::stoi(time_string), max_evals, nullptr);
      if (stats)
        std::cerr << "stats evals " << r.evals << " cache " << r.cache_hits << " sims " << r.simulations
                  << " depth " << r.depth << " time_ms " << r.seconds * 1000.0 << " net_ms " << r.net_seconds * 1000.0 << " moves " << r.moves.size()
                  << " nodes " << r.nodes << " transpositions " << r.transpositions << " catchups " << r.catchups << " proven " << r.proven << " bounds " << r.root_lo << " " << r.root_hi
                  << std::endl;
      std::cout << "new_move"
                << "\n";
      std::cout << std::to_string(r.best.get_from_index()) << "\n";
      std::cout << std::to_string(r.best.get_to_index()) << "\n";
      uint32_t captures = r.best.captures;
      while (captures) {
        std::cout << std::to_string(Bits::bitscan_foward(captures)) << "\n";
        captures &= captures - 1u;
      }
      if (report_score)
        std::cout << "score " << r.score << "\n";
      std::cout << "end_move"
                << "\n";
      if (!r.best.is_empty())
        mcts.play(r.best);
    } else if (current == "terminate") {
      break;
    }
    std::cout.flush();
  }
  return 0;
}
