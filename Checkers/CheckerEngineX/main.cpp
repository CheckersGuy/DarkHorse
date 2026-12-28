#include "EndgameRoot.h"
#include "Bench.h"
#include "Bits.h"
#include "Book.h"
#include "CmdParser.h"
#include "GameLogic.h"
#include "MGenerator.h"
#include "Network.h"
#include "Params.h"
#include "Perft.h"
#include "Thread.h"
#include "Transposition.h"
#include <cstring>
#include <fstream>
#include <deque>
#include <functional>
#ifdef _WIN32
#include "egdb.h"
#endif
#include "NetPack.h"
#include "incbin.h"
#include "types.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>
// embedded nets, compressed: .dhn = NetPack (netpack_tool.cpp) of the .quant
// files of the same name, decoded and verified at startup (NetPack.h)
INCBIN(mlh_net, "sharing_mlh_25.dhn");
INCBIN(mlh_perm, "sharing_mlh_25.perm"); // neuron permutation (sparsity)
INCBIN(network, "value2048_res8_rel40.dhn");
INCBIN(network_perm,
       "value2048_res8_rel40.perm"); // neuron permutation (sparsity)
INCBIN(policy, "policy_ft8_1B40_998.5M-ema_39.dhn");
INCBIN(policy_perm, "policy_ft8_1B40_998.5M-ema_39.perm"); // neuron permutation (sparsity)

// depth limit of the tool searches (--eval-loop with --depth D; default: none)
static int g_tool_depth = MAX_PLY;

static Value search_value(const Position &pos, int time_ms, size_t max_nodes,
                          int forced_left = 8) {
  Position tmp = pos;
  MoveListe liste;
  get_moves(tmp, liste);

  if (liste.length() == 0)
    return loss(0);

  if (liste.length() == 1) {
    // follow forced moves instead of searching a one-move root
    if (forced_left == 0)
      return evaluate(pos, 0);
    Position next = pos;
    next.make_move(liste[0]);
    return -search_value(next, time_ms, max_nodes, forced_left - 1);
  }

  Board b(pos);
  auto r =
      searchValueMultiPV(b, 1, g_tool_depth, time_ms, max_nodes, false, std::cout);
  return r.front().score;
}

// Opening book (--book_file FILE --book_level 1..3, see Book.h); off by default
static book::Book opening_book;
static int book_level = 0;
static std::mt19937_64 book_rng{std::random_device{}()};

// The book narrows the root moves to those within LEVEL_MARGIN[level] of the best book move;
// the engine searches them and picks (one such move: played at once). --book_filter 0 = the
// old behaviour, a random book move (weaker: SPRT 2026-12-10, level 3, 20 ms, ballots: -3.9 +- 3.5,
// because the book's many exact draw scores tie sharp and quiet moves)
static bool book_filter = true;

// the book move to play, or none (then search; with the filter the root filter for that search
// is set here and cleared by the next call)
// --policy_only 1 (match protocol): play the policy net's top move without any search. Captures (the 128-output
// policy cannot score them): every capture sequence is followed to the first quiet position (side to move without
// a capture), which the value net evaluates; minimax over this capture-only tree (captures are compulsory, so
// it is exactly the choice the value net makes once the exchanges are resolved).
static bool g_policy_only = false;
static Value capture_resolve(const Position &pos, int left) {
  MoveListe liste;
  Position tmp = pos;
  get_moves(tmp, liste);
  if (liste.length() == 0)
    return loss(0);
  if (!liste[0].is_capture() || left == 0)
    return evaluate(pos, 0);
  Value best = -SCORE_INFINITE;
  for (int k = 0; k < liste.length(); ++k) {
    Position child = pos;
    child.make_move(liste[k]);
    best = std::max(best, (Value)-capture_resolve(child, left - 1));
  }
  return best;
}
static Move policy_only_move(const Position &pos) {
  MoveListe liste;
  Position tmp = pos;
  get_moves(tmp, liste);
  // drawn (or won) in the WLD database: only the moves that keep the result
  if (liste.length() > 1) {
    const DbKeep keep = db_keep_moves(tablebase, pos, 2000);
    if (!keep.moves.empty()) {
      liste.reset();
      for (const Move &m : keep.moves)
        liste.add_move(m);
    }
  }
  if (liste.length() == 1)
    return liste[0];
  const bool capture = liste[0].is_capture();
  int best = 0;
  if (capture && !POLICY_HAS_CAPTURES) {
    Value bv = -SCORE_INFINITE;
    for (int k = 0; k < liste.length(); ++k) {
      Position child = pos;
      child.make_move(liste[k]);
      const Value v = -capture_resolve(child, 32);
      if (v > bv) {
        bv = v;
        best = k;
      }
    }
    return liste[best];
  }
  const Position white = pos.color == BLACK ? pos.get_color_flip() : pos;
  const int32_t *out = policy.get_raw_eval(white);
  for (int k = 1; k < liste.length(); ++k)
    if (out[policy_slot(liste[k], pos.color == BLACK)] > out[policy_slot(liste[best], pos.color == BLACK)])
      best = k;
  return liste[best];
}

static std::optional<Move> book_move(const Position &pos) {
  set_root_filter({});
  if (book_level <= 0 || !opening_book.loaded())
    return std::nullopt;
  if (!book_filter)
    return opening_book.probe(pos, book_level, book_rng);
  const auto keep = opening_book.candidates(pos, book_level);
  if (keep.size() == 1)
    return keep.front();
  if (keep.size() > 1)
    set_root_filter(keep);
  return std::nullopt;
}

// Book generation: expands 'depth' plies from the board and prints every
// leaf (FEN, no pending jump) whose score lies in [min, max]; with use_abs
// the window applies to |score|, so positions where either side is better
// qualify (unbalanced books). Leaves are scored with a search of
// 'search_depth' plies and each position is scored at most once.
void recurse(Board &board, std::unordered_set<Position> &hashset, int depth,
             Value min, Value max, int search_depth = 1, bool use_abs = false) {

  if (depth == 0) {
    auto it = hashset.find(board.get_position());
    // if we havent evaluated the position before, evaluate it now
    if (it != hashset.end())
      return;
    hashset.insert(board.get_position());
    if (board.get_position().has_jumps())
      return;

    auto root_moves = searchValueMultiPV(board, 1, search_depth, 1000, 10000000,
                                         false, std::cout);
    if (root_moves.empty())
      return;
    Value value = root_moves.front().score;
    if (use_abs)
      value = std::abs(value);

    if (value >= min && value <= max) {
      std::cout << board.get_position().get_fen_string() << std::endl;
    }
    return;
  }

  MoveListe liste;
  get_moves(board.get_position(), liste);

  for (auto i = 0; i < liste.length(); ++i) {
    const Move move = liste[i];
    board.make_move(move);
    recurse(board, hashset, depth - 1, min, max, search_depth, use_abs);
    board.undo_move();
  }

  return;
}

void generate_book(int depth, Position pos, Value min_value, Value max_value,
                   int search_depth = 1, bool use_abs = false) {
  std::unordered_set<Position> hashset;
  Board board(pos);
  recurse(board, hashset, depth, min_value, max_value, search_depth, use_abs);
}

struct SearchThread {

  std::thread local_thread;
  bool is_thinking = false; // if true, there is a search in progress
  Board search_board;
  bool stop_thread = false;

  void init() {

    while (!stop_thread) {
      // should accept some sort of search object
    }
  }
};


static void print_help() {
  std::cout << R"HELP(DarkHorse engine (MainEngine / MainEngine-vnni)

Usage: MainEngine [MODE] [OPTIONS]
Options start with "--"; a value follows after a space (--time 100).
Without a mode the engine reads the match protocol from stdin (see below).

MODES
  --help                    this text
  --search                  search one position and print the iterations
                            (--position FEN, default start position)
  --bench                   benchmark: the bench positions at depth 16, each
                            with an empty TT; prints total nodes (version
                            signature), time and nps. With --position FEN:
                            search that position (default depth 27)
  --material_eval K         test opponent: evaluation = material only (man 100,
                            king K; 1 = 130) and no policy net (quiet moves
                            unordered, no LMP); default off
  --expand                  band expansion: reads FENs, follows every move within
                            --expand_window W (100) of the best (--expand_nodes N
                            = 1000 per move) while >= --expand_min_pieces P (17)
                            pieces; prints "q FEN" (quiet positions reached) and
                            "r FEN" (quiet children outside the window), then
                            "done N"; --expand_max_abs 400 (decided: not
                            expanded), --expand_max_positions 20000000,
                            --expand_max_ply 80 (from the input position),
                            --expand_kings 0 (positions with a king are printed,
                            not expanded), --expand_root_max N (new positions per
                            input, breadth first), --expand_seen_max M (clear the
                            set of expanded positions before an input above M)
  --eval-loop               rescoring: reads one FEN per line from stdin,
                            prints the root value (see RESCORING)
  --perft D                 move-generator check: leaf count at depth D (start
                            position or --position FEN), multithreaded
                            (--threads N, default all cores) with bulk counting
                            and a shared hash table (--perft_hash MB, default
                            512, 0 = none); --perft_divide prints the count per
                            root move, --perft_serial uses the plain recursion,
                            --perft_iterative counts depth 1..D in turn with
                            one table (a result line per depth)
  --generate                self-play data generation: reads one opening FEN
                            per line, plays a game, prints the sampled
                            positions between BEGIN and END (see GENERATION)
  --book                    opening-book generation: reads FENs from stdin,
                            prints the positions --book_plies deeper whose
                            score lies in the window, then "done"
  --book_worker             opening-book generator worker (Training/BookGen):
                            reads one FEN per line, searches every child with
                            --nodes N (default 2000000) and prints
                            "n from to captures score ..." (mover's view)
  --book_file FILE          opening book (.dhbook, made by BookGen) for the
                            match protocol and --search; --book_level 1..3 =
                            all kinds / good / best moves (default 2)
  --policy_only 1           match protocol: play the policy net's top move
                            without search (captures: value net after the
                            capture sequence is resolved); with --tb_path,
                            only moves that keep a draw or win; with --aux_path,
                            won and lost positions are played by distance
  --book_filter 0|1         1: the book only narrows the root moves to those
                            within the level's margin of the best book move;
                            the engine searches them and picks (default 1);
                            0: plays a random one of these moves
  --book_probe FEN          print the book moves of a position and exit
  --list_params             print the tunable search parameters
                            (name,value,min,max,step) and exit
  --policy_eval FILE        hard-label metrics of the policy net on a POL1
                            file (--policy_eval_n N: first N rows)
  --analyze                 one JSON line for --position FEN: legal moves with
                            the policy net's probabilities (quiet positions) and
                            the value net's static eval (web page, Engine tab);
                            without --position: one FEN per stdin line
  --policy_dump FILE        print the policy net's 128 raw outputs per sample
                            of a POL1 file (training-code check)
  --value_dump FILE         print the value net's eval per sample of a POL1
                            file (--value_dump_n N: first N samples)
  "terminate" on stdin ends every stdin-driven mode.

SEARCH
  --time MS                 time per search in ms (default 100)
  --nodes N                 node limit per search (default unlimited)
  --depth D                 depth limit (default 256; bench 16)
  --hash_size MB            transposition table size (default 128)
  --threads N               Lazy SMP search threads (default 1; --generate
                            and --eval-loop always use 1)
  --multipv N               number of principal variations (default 1)
  --tm 0|1                  time management: skip an iteration that is not
                            predicted to finish in time (default 0)
  --<PARAM> V               set a tunable search parameter, names from
                            --list_params (e.g. --RFP_BASE 20)
  --no_mlh                  no moves-left blend in the evaluation
                            (with --eval-loop: root value only)
  --maxdb N                 tablebases up to N pieces (Windows build only)
  --tb_path DIR             endgame database (Kingsrow WLD) for the search in
                            every mode (search, match protocol, eval-loop,
                            generate); default none. --tb_pieces N (default 8,
                            at most what DIR holds), --tb_cache MB per process
                            (default 64). Positions with at most N pieces and
                            no capture get the database's exact result
  --aux_path DIR            with --tb_path: MTC or DTW database (Kingsrow); a won
                            or lost root position in it is played from it at
                            once, by the shortest win or the longest loss
  --adj_tb 1                generate: end a game at its first database position

NETWORKS (the embedded nets are the default)
  --value_file FILE         load a value net (.quant; default builds: residual stack, 8 buckets;
                            plain nets before 2026-12-06: build MainEngine-avx512-plain)
  --value_perm FILE         test: reload the embedded value net with a neuron
                            permutation (result must be bit-exact)
  --ft16                    always use int16 input-layer weights (check of the int8 path)
  --mlh_file FILE           load a moves-left net (.quant, Network<128,32,32,1,128>)
  --policy_file FILE        load a policy net (.quant, Network<1024,32,32,128,128>)
  --policy_perm FILE        neuron permutation for --policy_file
  --policy_scale S          policy logit scale (POLICY_SCALE)
  --log_evals FILE          log every N-th evaluated position to FILE
  --log_rate N              rate for --log_evals (default 1000)

RESCORING (--eval-loop)
  --children                also search every quiet child move; prints
                            "root n enc capture score ..." (policy labels)
  --children_no_root        with --children: no search of the position itself, its value
                            is the best move's score
  --label_finish PCT        a search at its node limit finishes the depth in progress
                            (cut off only PCT % past the limit): no bound labels
  --children_ft             with --children: every legal move incl. captures,
                            "root n from to captures score ..." (white's view)
  --nodes N                 node budget per search (time is only a safety net)
  --nodes_phase A,B,C,D     node budget by pieces: >=17, 13-16, 9-12, <=8
  --time MS / --child-time MS   time budget per root / child search
                            (used without a node budget)
  --no_mlh                  root value without MLH; prints "no_mlh" first
  --fresh_tt                clear the hash table before every position (each value is
                            that of a search from scratch, also for related
                            positions; use a small --hash_size)
  --label_diag MS           diagnostics: one "diag" line per position with
                            the root bookkeeping and an MS-ms reference search

GENERATION (--generate; driven by "movegen generate")
  --time MS / --nodes N     budget per move (nodes doubled for 2-PV moves;
                            --nodes without --time: node budget only)
  --depth D                 depth limit
  --seed S                  random seed (mixed with the system time)
  --sample_prob P           keep each new search-tree position with prob. P
                            (default 1)
  --sample_cap N            at most N positions per game (default 2500)
  --sample_bands a,b,c,d    extra keep prob. by |static eval|: <=50, 51-200,
                            201-400, >400 (default 1,1,1,1)
  --multi-pv-prob P         probability to search 2 PVs and maybe play the
                            2nd move (default 0)
  --multi-pv-eval-diff CP   max loss of the 2nd move vs the best (default 0)
  --multi-pv-min-pieces N   never deviate at or below N pieces (default 0)
  --adj_draw_count N        adjudicate a draw after N moves with
                            |eval| <= --adj_draw_score (default 0 = off)
  --adj_draw_score CP       draw window (default 0)
  --adj_draw_min_ply N      earliest ply for adjudication (default 0)
  --adj_draw_max_pieces N   only at or below N pieces (default 24)
  --adj_draw_prob P         share of games with adjudication (default 1)

BOOK (--book)
  --book_plies N            expansion depth (default 6, 0 = score the input)
  --book_search_depth D     search depth for the score (default 1)
  --book_min A --book_max B score window (default -55..55)
  --book_abs 1              window on |score| (unbalanced books)
  --book_hash MB            hash size (default 2)

MATCH PROTOCOL (no mode; used by the Train --match tool)
  stdin commands: init HASH_MB | new_game FEN | new_move SQ SQ [CAPTURES] end_move
                  | search MS | report_score | terminate
  report_score: every later answer to search gets a line "score S" (mover's
                view) before end_move (Train --adj_draw_* draw adjudication)

EXAMPLES
  MainEngine --bench
  MainEngine --search --position B:W13,17,20,23,25,26,27,29,30,31,32:B3,4,5,6,7,8,9,10,11,12,16 --time 1000
  MainEngine --policy_eval val.children.samples --policy_file net.quant
)HELP";
}

int main(int argl, const char **argc) {
#if defined(__AVX512BW__)
  // MainEngine-avx512 on a CPU without AVX-512: report instead of crashing
  if (!__builtin_cpu_supports("avx512bw") ||
      !__builtin_cpu_supports("avx512vl") ||
      !__builtin_cpu_supports("avx512vnni")) {
    std::cerr << "MainEngine-avx512 needs a CPU with AVX-512 incl. VNNI (AMD "
                 "Zen 4+ / Intel "
                 "Ice Lake+); use MainEngine-vnni or MainEngine"
              << std::endl;
    return 1;
  }
#endif
#if defined(__AVXVNNI__)
  // MainEngine-vnni on a CPU without AVX-VNNI: report instead of crashing
  if (!__builtin_cpu_supports("avxvnni")) {
    std::cerr << "MainEngine-vnni needs a CPU with AVX-VNNI (Intel 12th gen+ / "
                 "AMD Zen 5); use MainEngine (AVX2)"
              << std::endl;
    return 1;
  }
#endif

  // the large bucket layers of the nets (value ~8 MB, policy ~4 MB) in 2 MB
  // pages: marked before the weights are written (Linux only, see types.h)
  advise_huge_pages(&network, sizeof(network));
  advise_huge_pages(&policy, sizeof(policy));
  mlh_net.load_permutation_from_array(gmlh_permData, gmlh_permSize);
  //  policy.load_permutation_from_array(gpolicy_permData, gpolicy_permSize);
  netpack::load_packed(mlh_net, gmlh_netData, gmlh_netSize);
  // the embedded nets have 128 buckets: a build with another bucket scheme
  // needs
  // --value_file / --policy_file (checked after the options are parsed)
  if constexpr (VALUE_EMBEDDED) {
    network.load_permutation_from_array(gnetwork_permData, gnetwork_permSize);
    netpack::load_packed(network, gnetworkData, gnetworkSize);
  }
  if constexpr (POLICY_EMBEDDED) {
    policy.load_permutation_from_array(gpolicy_permData, gpolicy_permSize);
    netpack::load_packed(policy, gpolicyData, gpolicySize);
  }

  CmdParser parser;
  parser.parse(argl, argc);
  if (parser.has_option("help")) {
    print_help();
    return 0;
  }
  if (parser.has_option("perft")) {
    const int pdepth = parser.as<int>("perft");
    const Position ppos =
        parser.has_option("position")
            ? Position::pos_from_fen(parser.as<std::string>("position"))
            : Position::get_start_position();
    if (parser.has_option("perft_serial")) {
      const auto t0 = std::chrono::steady_clock::now();
      const uint64_t nodes = Perft::perft_bulk(ppos, pdepth);
      const double sec =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
              .count();
      std::cout << "perft depth " << pdepth << " nodes " << nodes << " time_ms "
                << static_cast<uint64_t>(sec * 1000)
                << " (serial, bulk counting)" << std::endl;
      return 0;
    }
    const int pthreads =
        parser.has_option("threads") ? parser.as<int>("threads") : 0;
    const size_t phash =
        parser.has_option("perft_hash") ? parser.as<int>("perft_hash") : 512;
    if (parser.has_option("perft_iterative")) {
      // depth 1..D with one table; a result line after every depth (web page
      // progress)
      Perft::perft_iterative(
          ppos, pdepth, pthreads, phash, parser.has_option("perft_divide"),
          [](int d, const Perft::ParallelResult &r) {
            for (const auto &x : r.divide)
              std::cout << x.first << ": " << x.second << "\n";
            std::cout << "perft depth " << d << " nodes " << r.nodes
                      << " time_ms " << static_cast<uint64_t>(r.seconds * 1000)
                      << " nps "
                      << static_cast<uint64_t>(r.nodes /
                                               std::max(1e-9, r.seconds))
                      << " tasks " << r.tasks << " hash_hits " << r.hash_hits
                      << "/" << r.hash_probes << std::endl;
          });
      return 0;
    }
    const auto r = Perft::perft_parallel(ppos, pdepth, pthreads, phash,
                                         parser.has_option("perft_divide"));
    for (const auto &d : r.divide)
      std::cout << d.first << ": " << d.second << "\n";
    std::cout << "perft depth " << pdepth << " nodes " << r.nodes << " time_ms "
              << static_cast<uint64_t>(r.seconds * 1000) << " nps "
              << static_cast<uint64_t>(r.nodes / std::max(1e-9, r.seconds))
              << " tasks " << r.tasks << " hash_hits " << r.hash_hits << "/"
              << r.hash_probes << std::endl;
    return 0;
  }
  // --no_mlh: no moves-left blend (with --eval-loop only for the root value,
  // see there)
  const bool no_mlh = parser.has_option("no_mlh");
  if (no_mlh)
    set_mlh(false);
  // test option: reload the embedded value net with a neuron permutation
  // (raw size_t[2*L1], see load_permutation); the result must be bit-exact
  if (parser.has_option("value_perm")) {
    if constexpr (VALUE_EMBEDDED) {
      network.load_permutation(parser.as<std::string>("value_perm"));
      netpack::load_packed(network, gnetworkData, gnetworkSize);
    }
  }
  // test option: reload the embedded MLH net with a neuron permutation
  // (bit-exact)
  if (parser.has_option("mlh_perm")) {
    mlh_net.load_permutation(parser.as<std::string>("mlh_perm"));
    netpack::load_packed(mlh_net, gmlh_netData, gmlh_netSize);
  }
  // --list_params: the tunable search parameters; needs no nets (experiment
  // builds without an embedded net can list them without --value_file /
  // --policy_file)
  if (parser.has_option("list_params")) {
    print_params(std::cout);
    return 0;
  }
  // check option: always use the int16 input-layer weights (see g_ft8_allowed)
  if (parser.has_option("ft16"))
    g_ft8_allowed = false;
  // replaces the embedded MLH net (same architecture: Network<128, 32, 32, 1,
  // 128>), e.g. for SPRTs of a newly trained net (Training/train_mlh.py)
  if (parser.has_option("mlh_file"))
    mlh_net.load_bucket(parser.as<std::string>("mlh_file"));
  // replaces the embedded value net (same architecture: Network<2048, 32, 32,
  // 1, 128>), e.g. for SPRTs of a newly trained net (Training/train_value.py)
  if (parser.has_option("value_file"))
    network.load_bucket(parser.as<std::string>("value_file"));
  else if constexpr (!VALUE_EMBEDDED) {
    std::cerr << "this build's value net (" << VALUE_L1 << " wide, "
              << VALUE_BUCKETS << " buckets"
              << (VALUE_DUAL ? ", dual activation" : "")
              << (VALUE_RES ? ", residual" : "")
              << ") differs from the embedded one (2048, " << EMBEDDED_BUCKETS
              << "): give --value_file NET.quant" << std::endl;
    return 1;
  }
  // --value_dump FILE [--value_dump_n N]: prints the value net's eval (side to
  // move) of the first N samples of a POL1 file, one per line, to compare with
  // the training code (Experimental.ValueNetwork: 127 * output)
  if (parser.has_option("value_dump")) {
    std::ifstream in(parser.as<std::string>("value_dump"), std::ios::binary);
    uint32_t magic = 0;
    uint64_t count = 0;
    in.read(reinterpret_cast<char *>(&magic), 4);
    in.read(reinterpret_cast<char *>(&count), 8);
    if (!in || magic != 0x504F4C31u) {
      std::cerr << "not a policy-sample file" << std::endl;
      return 1;
    }
    const uint64_t limit =
        parser.has_option("value_dump_n")
            ? std::stoull(parser.as<std::string>("value_dump_n"))
            : count;
    for (uint64_t i = 0; i < std::min(count, limit); ++i) {
      unsigned char rec[18];
      uint8_t n = 0;
      in.read(reinterpret_cast<char *>(rec), 18);
      in.read(reinterpret_cast<char *>(&n), 1);
      in.ignore(4 * n);
      if (!in)
        break;
      Position pos;
      std::memcpy(&pos.WP, rec, 4);
      std::memcpy(&pos.BP, rec + 4, 4);
      std::memcpy(&pos.K, rec + 8, 4);
      pos.color = static_cast<int8_t>(rec[12]) == -1 ? BLACK : WHITE;
      std::cout << network.get_raw_eval(pos)[0] << "\n";
    }
    return 0;
  }
  // --value_regret FILE [--value_regret_n N]: move choice of the value net
  // (embedded or --value_file) on a POL1 file. Only QUIET children count (after
  // the move the opponent has no capture: the static net is only used on quiet
  // positions, the search resolves captures first). Per position with >= 2
  // quiet children the net evaluates them and "plays" the best-valued one;
  // regret = best quiet-child score - chosen child score (scores clamped to
  // +-500), value_acc = share with regret <= 10 (same as
  // Experimental.ValueNetwork value_acc / value_regret)
  if (parser.has_option("value_regret")) {
    std::ifstream in(parser.as<std::string>("value_regret"), std::ios::binary);
    uint32_t magic = 0;
    uint64_t count = 0;
    in.read(reinterpret_cast<char *>(&magic), 4);
    in.read(reinterpret_cast<char *>(&count), 8);
    if (!in || magic != 0x504F4C31u) {
      std::cerr << "not a policy-sample file" << std::endl;
      return 1;
    }
    const uint64_t limit =
        parser.has_option("value_regret_n")
            ? std::stoull(parser.as<std::string>("value_regret_n"))
            : count;
    uint64_t rows = 0, hits = 0, unmatched = 0;
    double regret_sum = 0.0;
    // root metrics, defined as in the training (Experimental.py ValueNetwork):
    // values clamped to +-500, loss = (sigmoid(pred/127) -
    // sigmoid(target/127))^2, sign over |target| >= 25
    uint64_t vrows = 0, decided = 0, sign_hits = 0;
    double loss_sum = 0.0, mae_sum = 0.0, bias_sum = 0.0;
    auto sigm = [](double x) { return 1.0 / (1.0 + std::exp(-x / 127.0)); };
    // breakdown by the root label |value|: <=50, 51-200, 201-500, >500
    std::array<uint64_t, 4> brows{}, bhits{};
    std::array<double, 4> bregret{};
    for (uint64_t i = 0; i < count && rows < limit; ++i) {
      unsigned char rec[18];
      uint8_t n = 0;
      in.read(reinterpret_cast<char *>(rec), 18);
      in.read(reinterpret_cast<char *>(&n), 1);
      std::vector<unsigned char> ch(4 * n);
      in.read(reinterpret_cast<char *>(ch.data()), 4 * n);
      if (!in)
        break;
      Position pos;
      std::memcpy(&pos.WP, rec, 4);
      std::memcpy(&pos.BP, rec + 4, 4);
      std::memcpy(&pos.K, rec + 8, 4);
      pos.color = static_cast<int8_t>(rec[12]) == -1 ? BLACK : WHITE;
      if (pos.color == BLACK)
        pos = pos.get_color_flip(); // encodings are from white's view
      {
        int16_t rv;
        std::memcpy(&rv, rec + 16, 2);
        const double target = std::clamp<double>(rv, -500, 500);
        const double pred = network.get_raw_eval(pos)[0];
        const double cp = std::clamp<double>(pred, -500, 500);
        const double err = sigm(pred) - sigm(target);
        loss_sum += err * err;
        bias_sum += err;
        mae_sum += std::abs(cp - target);
        if (std::abs(target) >= 25) {
          ++decided;
          sign_hits += (cp > 0) == (target > 0);
        }
        ++vrows;
      }
      MoveListe liste;
      get_moves(pos, liste);
      double best = -1e9, vmax = -1e9, chosen = -1e9;
      int quiet = 0;
      std::vector<std::pair<double, double>> vs; // (value, score)
      for (int c = 0; c < n; ++c) {
        const int enc = ch[4 * c];
        const bool capture = ch[4 * c + 1] != 0;
        int16_t score;
        std::memcpy(&score, &ch[4 * c + 2], 2);
        if (capture)
          continue;
        int idx = -1;
        for (int k = 0; k < liste.length(); ++k)
          if (!liste[k].is_capture() && liste[k].get_move_encoding() == enc)
            idx = k;
        if (idx < 0) {
          ++unmatched;
          continue;
        }
        Position child = pos;
        child.make_move(liste[idx]);
        if (child.has_jumps(child.get_color()))
          continue; // not quiet: the opponent can capture
        const double v = -network.get_raw_eval(child)[0];
        const double sc = std::clamp<double>(score, -500, 500);
        vs.emplace_back(v, sc);
        best = std::max(best, sc);
        vmax = std::max(vmax, v);
        ++quiet;
      }
      if (quiet < 2)
        continue;
      // ties (equal values) count as a random choice among them: mean score
      double tsum = 0.0;
      int tcnt = 0;
      for (auto &[v, sc] : vs)
        if (v >= vmax) {
          tsum += sc;
          ++tcnt;
        }
      chosen = tsum / tcnt;
      const double r = best - chosen;
      regret_sum += r;
      hits += r <= 10.0;
      ++rows;
      int16_t root_value;
      std::memcpy(&root_value, rec + 16, 2);
      const int av = std::abs((int)root_value);
      const int band = av <= 50 ? 0 : av <= 200 ? 1 : av <= 500 ? 2 : 3;
      ++brows[band];
      bhits[band] += r <= 10.0;
      bregret[band] += r;
    }
    std::cout << "value_regret rows " << rows << " value_acc "
              << double(hits) / rows << " value_regret " << regret_sum / rows
              << " unmatched " << unmatched << std::endl;
    std::cout << "value_eval rows " << vrows << " loss " << loss_sum / vrows
              << " mae_cp " << mae_sum / vrows << " sign_acc "
              << double(sign_hits) / std::max<uint64_t>(1, decided) << " bias "
              << bias_sum / vrows << " value_acc " << double(hits) / rows
              << " value_regret " << regret_sum / rows << std::endl;
    const char *names[4] = {"|root|<=50", "51-200", "201-500", ">500"};
    for (int b = 0; b < 4; ++b)
      if (brows[b])
        std::cout << "  " << names[b] << ": rows " << brows[b] << " value_acc "
                  << double(bhits[b]) / brows[b] << " value_regret "
                  << bregret[b] / brows[b] << std::endl;
    return 0;
  }
  // replaces the embedded policy net, e.g. for SPRTs of a newly trained net
  // (same architecture: Network<1024, 32, 32, POLICY_OUT, 128>)
  if (parser.has_option("policy_file")) {
    // optional neuron permutation (raw size_t[2*L1], see load_permutation);
    // must be set before the weights are loaded
    if (parser.has_option("policy_perm"))
      policy.load_permutation(parser.as<std::string>("policy_perm"));
    policy.load_bucket(parser.as<std::string>("policy_file"));
  }
  if constexpr (!POLICY_EMBEDDED) {
    if (!parser.has_option("policy_file")) {
      std::cerr << "this build uses " << POLICY_BUCKETS
                << " policy-net buckets: the embedded "
                << "policy net has " << EMBEDDED_BUCKETS
                << ", give --policy_file NET.quant" << std::endl;
      return 1;
    }
  }

  // --policy_dump FILE: prints the policy net's 128 raw outputs (white's move
  // encodings) for every sample of a POL1 file, one line per sample
  // (training-code check)
  if (parser.has_option("policy_dump")) {
    std::ifstream in(parser.as<std::string>("policy_dump"), std::ios::binary);
    uint32_t magic = 0;
    uint64_t count = 0;
    in.read(reinterpret_cast<char *>(&magic), 4);
    in.read(reinterpret_cast<char *>(&count), 8);
    if (!in || magic != 0x504F4C31u) {
      std::cerr << "not a policy-sample file" << std::endl;
      return 1;
    }
    for (uint64_t i = 0; i < count; ++i) {
      unsigned char rec[18];
      uint8_t n = 0;
      in.read(reinterpret_cast<char *>(rec), 18);
      in.read(reinterpret_cast<char *>(&n), 1);
      in.ignore(4 * n);
      if (!in)
        break;
      Position pos;
      std::memcpy(&pos.WP, rec, 4);
      std::memcpy(&pos.BP, rec + 4, 4);
      std::memcpy(&pos.K, rec + 8, 4);
      pos.color = static_cast<int8_t>(rec[12]) == -1 ? BLACK : WHITE;
      const int32_t *out = policy.get_raw_eval(pos);
      for (int j = 0; j < POLICY_OUT; ++j)
        std::cout << out[j] << (j < POLICY_OUT - 1 ? ' ' : '\n');
    }
    return 0;
  }
  // --policy_eval FILE [--policy_eval_n N]: hard-label metrics of the policy
  // net (embedded or --policy_file) on a POL1 policy-sample file, computed
  // like Experimental.PolicyNetwork: rows with >= 2 moves, label = best child
  // score, logits = raw output / 127 (POLICY_SCALE applied), regret clamped
  // to +-500. Positions in the file are white to move, encodings white's view.
  if (parser.has_option("policy_eval")) {
    if (parser.has_option("policy_scale")) // parsed further below otherwise
      POLICY_SCALE = std::stof(parser.as<std::string>("policy_scale"));
    std::ifstream in(parser.as<std::string>("policy_eval"), std::ios::binary);
    uint32_t magic = 0;
    uint64_t count = 0;
    in.read(reinterpret_cast<char *>(&magic), 4);
    in.read(reinterpret_cast<char *>(&count), 8);
    if (!in || magic != 0x504F4C31u) {
      std::cerr << "not a policy-sample file" << std::endl;
      return 1;
    }
    uint64_t limit = parser.has_option("policy_eval_n")
                         ? std::stoull(parser.as<std::string>("policy_eval_n"))
                         : count;
    uint64_t rows = 0, top1 = 0, top3 = 0, tie10 = 0, tie5 = 0, blunder = 0;
    double pmax_sum = 0.0, ent_sum = 0.0;
    double ce = 0.0, regret = 0.0;
    for (uint64_t i = 0; i < count && rows < limit; ++i) {
      unsigned char rec[18];
      uint8_t n = 0;
      in.read(reinterpret_cast<char *>(rec), 18);
      in.read(reinterpret_cast<char *>(&n), 1);
      struct Ch {
        uint8_t enc, cap;
        int16_t score;
      } ch[64];
      for (int c = 0; c < n; ++c)
        in.read(reinterpret_cast<char *>(&ch[c]), 4);
      if (!in)
        break;
      if (n < 2)
        continue;
      Position pos;
      std::memcpy(&pos.WP, rec, 4);
      std::memcpy(&pos.BP, rec + 4, 4);
      std::memcpy(&pos.K, rec + 8, 4);
      pos.color = static_cast<int8_t>(rec[12]) == -1 ? BLACK : WHITE;
      const int32_t *out = policy.get_raw_eval(pos);
      // the data's quiet-move code -> the net's output (from-to index for a 1024-output net)
      int slot[64];
      for (int c = 0; c < n; ++c)
        slot[c] = POLICY_OUT == 1024 ? Move::from_encoding(ch[c].enc).policy_index_ft(false) : ch[c].enc;
      int best = 0, pred = 0;
      double maxl = -1e30;
      for (int c = 0; c < n; ++c) {
        if (ch[c].score > ch[best].score)
          best = c;
        const double l = out[slot[c]] / 127.0 * POLICY_SCALE;
        if (l > maxl) {
          maxl = l;
          pred = c;
        }
      }
      double z = 0.0;
      for (int c = 0; c < n; ++c)
        z += std::exp(out[slot[c]] / 127.0 * POLICY_SCALE - maxl);
      ce += -(out[slot[best]] / 127.0 * POLICY_SCALE - maxl - std::log(z));
      pmax_sum += 1.0 / z; // probability of the top-ranked move
      for (int c = 0; c < n; ++c) {
        const double pc =
            std::exp(out[slot[c]] / 127.0 * POLICY_SCALE - maxl) / z;
        ent_sum -= pc * std::log(pc + 1e-12);
      }
      auto clampv = [](int v) { return std::clamp(v, -500, 500); };
      regret += clampv(ch[best].score) - clampv(ch[pred].score);
      const int reg = clampv(ch[best].score) - clampv(ch[pred].score);
      tie10 += reg <= 10;  // as Experimental.py tie_tol
      tie5 += reg <= 5;    // as Experimental.py top1_tie5
      blunder += reg > 50; // as Experimental.py blunder_cp
      top1 += (pred == best) || (ch[pred].score == ch[best].score);
      int better = 0;
      const double lb = out[slot[best]];
      for (int c = 0; c < n; ++c)
        better += out[slot[c]] > lb;
      top3 += better < 3;
      ++rows;
    }
    std::cout << "policy_eval rows " << rows << " top1(tie-aware) "
              << double(top1) / rows << " top3 " << double(top3) / rows
              << " ce_hard " << ce / rows << " regret " << regret / rows
              << " top1_tie10 " << double(tie10) / rows << " top1_tie5 "
              << double(tie5) / rows << " blunder50 " << double(blunder) / rows
              << " pmax " << pmax_sum / rows << " entropy " << ent_sum / rows
              << std::endl;
    return 0;
  }
  // --analyze: one JSON line for --position FEN (default start position): the
  // legal moves (squares 1-32, captured squares), the policy net's logit and
  // probability per move (quiet positions only: with a capture on the board the
  // search does not use the policy) and the value net's static eval from the
  // side to move. Used by the web page's Engine tab.
  if (parser.has_option("analyze")) {
    if (parser.has_option("policy_scale"))
      POLICY_SCALE = std::stof(parser.as<std::string>("policy_scale"));
    // value of a position for the side to move from the value net after
    // resolving the mandatory captures: with a capture on the board the side
    // must take one (the best of them, recursively); a quiet position is
    // evaluated by the net; no moves = loss
    constexpr int NO_MOVES = 2000;
    std::function<int(const Position &, int)> resolved = [&](const Position &p,
                                                             int d) -> int {
      MoveListe ml;
      Position t = p;
      get_moves(t, ml);
      if (ml.length() == 0)
        return -NO_MOVES;
      if (!ml[0].is_capture() || d >= 24) {
        const Position w = p.color == BLACK ? p.get_color_flip() : p;
        return network.get_raw_eval(w)[0];
      }
      int best = -100000;
      for (int k = 0; k < ml.length(); ++k) {
        Position c = p;
        c.make_move(ml[k]);
        best = std::max(best, -resolved(c, d + 1));
      }
      return best;
    };
    auto analyze_one = [&](const Position &pos) {
      const Position white = pos.color == BLACK ? pos.get_color_flip() : pos;
      MoveListe liste;
      Position tmp = pos;
      get_moves(tmp, liste);
      const bool capture = liste.length() > 0 && liste[0].is_capture();
      std::vector<double> logit(liste.length(), 0.0), prob(liste.length(), 0.0);
      if ((!capture || POLICY_HAS_CAPTURES) && liste.length() > 0) {
        const int32_t *out = policy.get_raw_eval(white);
        double mx = -1e30, z = 0.0;
        for (int k = 0; k < liste.length(); ++k) {
          logit[k] = out[policy_slot(liste[k], pos.color == BLACK)] / 127.0 * POLICY_SCALE;
          mx = std::max(mx, logit[k]);
        }
        for (int k = 0; k < liste.length(); ++k)
          z += std::exp(logit[k] - mx);
        for (int k = 0; k < liste.length(); ++k)
          prob[k] = std::exp(logit[k] - mx) / z;
      }
      const int value = network.get_raw_eval(white)[0];
      std::ostringstream js;
      js << "{\"fen\":\"" << pos.get_fen_string() << "\",\"side\":\""
         << (pos.color == BLACK ? 'B' : 'W') << "\",\"value\":" << value
         << ",\"quiet\":"
         << (!pos.has_jumps(pos.get_color()) ? "true" : "false")
         << ",\"policy\":"
         << (!capture && liste.length() > 0 ? "true" : "false")
         << ",\"policy_scale\":" << POLICY_SCALE << ",\"moves\":[";
      for (int k = 0; k < liste.length(); ++k) {
        const Move &m = liste[k];
        Position child = pos;
        child.make_move(m);
        const bool child_quiet = !child.has_jumps(child.get_color());
        // value after the move for the mover: raw net eval of the child, and
        // the value with the opponent's forced captures resolved
        const Position cw =
            child.color == BLACK ? child.get_color_flip() : child;
        const int v_raw = -network.get_raw_eval(cw)[0];
        const int v = -resolved(child, 0);
        js << (k ? "," : "") << "{\"from\":" << m.get_from_index() + 1
           << ",\"to\":" << m.get_to_index() + 1 << ",\"captures\":[";
        uint32_t c = m.captures;
        for (bool first = true; c; c &= c - 1, first = false)
          js << (first ? "" : ",") << Bits::bitscan_foward(c) + 1;
        js << "]";
        if (!capture)
          js << ",\"logit\":" << logit[k] << ",\"prob\":" << prob[k];
        js << ",\"value\":" << v << ",\"value_raw\":" << v_raw
           << ",\"child_quiet\":" << (child_quiet ? "true" : "false")
           << ",\"child_fen\":\"" << child.get_fen_string() << "\"";
        js << "}";
      }
      js << "]}";
      return js.str();
    };
    if (parser.has_option("position")) {
      std::cout << analyze_one(Position::pos_from_fen(
                       parser.as<std::string>("position")))
                << std::endl;
      return 0;
    }
    // no --position: serve FENs from stdin, one JSON line each ("terminate"
    // ends); the web page keeps this process running (no net decoding per
    // request)
    std::string line;
    while (std::getline(std::cin, line)) {
      if (!line.empty() && line.back() == '\r')
        line.pop_back();
      if (line == "terminate")
        break;
      if (line.empty())
        continue;
      std::cout << analyze_one(line == "start" ? Position::get_start_position()
                                               : Position::pos_from_fen(line))
                << std::endl;
    }
    return 0;
  }
  if (parser.has_option("log_evals")) {
    set_eval_log(parser.as<std::string>("log_evals"),
                 parser.has_option("log_rate") ? parser.as<int>("log_rate")
                                               : 1000);
  }
  Board board;

  std::vector<int> value_history;
  int time, depth, hash_size, multipv, maxdb;
  size_t max_nodes = 18446744073709551615ull;
  uint64_t adj_seed = getSystemTime();
  if (parser.has_option("seed")) {
    adj_seed ^= std::stoull(parser.as<std::string>("seed"));
  }
  std::string net_file;

  if (parser.has_option("time")) {
    time = parser.as<int>("time");
  } else {
    time = 100;
  }
  if (parser.has_option("nodes")) {
    max_nodes = std::stoull(parser.as<std::string>("nodes"));
  } else {
    max_nodes = 18446744073709551615ull;
  }

  if (parser.has_option("hash_size")) {
    hash_size = parser.as<int>("hash_size");
  } else {
    hash_size = 128;
  }

  if (parser.has_option("material_eval")) // test opponent: material only, no policy net
    MATERIAL_EVAL_KING = parser.as<int>("material_eval") ? (parser.as<int>("material_eval") == 1 ? 130 : parser.as<int>("material_eval")) : 0;
  if (parser.has_option("policy_only"))
    g_policy_only = parser.as<int>("policy_only") != 0;

  if (parser.has_option("depth")) {
    depth = parser.as<int>("depth");
    if (parser.has_option("eval-loop")) // only the rescoring loop (other modes keep their searches)
      g_tool_depth = depth;
  } else {
    depth = parser.has_option("bench")
                ? (parser.has_option("position") ? 27 : 16)
                : MAX_PLY;
  }

  // Lazy SMP search threads. Data generation and rescoring always search
  // single-threaded: they already run as many parallel engine processes.
  int num_threads =
      parser.has_option("threads") ? parser.as<int>("threads") : 1;
  if (parser.has_option("generate") || parser.has_option("eval-loop") ||
      parser.has_option("book_worker")) {
    num_threads = 1;
  }
  set_num_threads(num_threads);

  // labels and book scores: exact database results at every depth, independent of the driver's cache
  for (const char *mode : {"generate", "eval-loop", "book_worker", "expand", "book"})
    if (parser.has_option(mode))
      TB_READ_DEPTH = TB_READ_DEPTH_HELPERS = TB_CONVERT = 0;

  // tunable search parameters: --<NAME> <value> (--list_params is handled
  // before the net checks)
  for (auto &p : tune_params()) {
    if (parser.has_option(p.name))
      set_param(p.name, parser.as<int>(p.name));
  }
  apply_params();

  if (parser.has_option("tm")) {
    TM_ENABLED = parser.as<int>("tm");
  }

  if (parser.has_option("policy_scale")) {
    POLICY_SCALE = std::stof(parser.as<std::string>("policy_scale"));
  }

  if (parser.has_option("multipv")) {
    multipv = parser.as<int>("multipv");
  } else {
    multipv = 1;
  }

  if (parser.has_option("maxdb")) {
    maxdb = parser.as<int>("maxdb");
  } else {
    maxdb = 0;
  }

#ifdef _WIN32
  if (maxdb > 0) {
    tablebase.cache_size = 250;
    if (!tablebase.load_table_base("C:\\kr_english_wld", maxdb))
      std::exit(-1);
  }

#endif
  // Endgame database for the search, every mode: --tb_path DIR [--tb_pieces N]
  // [--tb_cache MB]. Off by default (bench unchanged).
  if (parser.has_option("tb_path")) {
    tablebase.cache_size =
        parser.has_option("tb_cache") ? parser.as<int>("tb_cache") : 64;
    if (!tablebase.load_table_base(
            parser.as<std::string>("tb_path"),
            parser.has_option("tb_pieces") ? parser.as<int>("tb_pieces") : 8))
      std::exit(-1);
    if (parser.has_option("aux_path") &&
        !tablebase.load_aux_base(parser.as<std::string>("aux_path"), 12))
      std::exit(-1);
  }

  // Opening book for play (Book.h): --book_file FILE [--book_level N]
  if (parser.has_option("book_file")) {
    std::string err;
    if (!opening_book.load(parser.as<std::string>("book_file"), &err)) {
      std::cerr << "book: " << err << std::endl;
      if (parser.has_option("book_probe"))
        return 1;
    } else {
      book_level =
          parser.has_option("book_level") ? parser.as<int>("book_level") : 2;
      if (parser.has_option("book_filter"))
        book_filter = parser.as<int>("book_filter") != 0;
      std::cerr << "book: " << opening_book.size() << " positions, level "
                << book_level << (book_filter ? ", as a move filter" : ", random book moves") << std::endl;
    }
  }
  if (parser.has_option("book_probe")) {
    const auto pos =
        Position::pos_from_fen(parser.as<std::string>("book_probe"));
    for (const auto &[m, v] : opening_book.lookup(pos)) {
      std::cout << m.get_from_index() + 1 << (m.is_capture() ? "x" : "-")
                << m.get_to_index() + 1 << " " << m.captures << " " << v
                << "\n";
    }
    std::cout << "end" << std::endl;
    return 0;
  }

  // Worker of the drop-out-expansion book generator (Training/BookGen.cpp):
  // per input FEN one line "n from to captures score ..." with every legal move
  // (square indices 0..31, captures as a bitmask) and the score of a search of
  // the child with --nodes N (default 2M), from the mover's view.
  if (parser.has_option("book_worker")) {
    const size_t nodes = parser.has_option("nodes") ? max_nodes : 2000000;
    TT.resize_in_mb(parser.has_option("hash_size") ? hash_size : 64);
    std::string line;
    while (std::getline(std::cin, line)) {
      if (!line.empty() && line.back() == '\r')
        line.pop_back();
      if (line == "terminate")
        return 0;
      if (line.empty())
        continue;
      TT.age_counter++;
      const Position pos = Position::pos_from_fen(line);
      Position tmp = pos;
      MoveListe liste;
      get_moves(tmp, liste);
      std::ostringstream out;
      out << liste.length();
      for (int i = 0; i < liste.length(); ++i) {
        const Move m = liste[i];
        Position child = pos;
        child.make_move(m);
        const Value q = -search_value(child, 600000, nodes);
        out << " " << m.get_from_index() << " " << m.get_to_index() << " "
            << m.captures << " " << q;
      }
      std::cout << out.str() << std::endl;
    }
    return 0;
  }

  // Band expansion (--expand, training data for full boards): reads one FEN per line from stdin and
  // follows every move within --expand_window W of the best move (each move scored by a search of
  // --expand_nodes N nodes; a single legal move is followed without a search) while the position has
  // at least --expand_min_pieces P pieces. Prints "q FEN" for every quiet position reached (side to
  // move has no capture) and "r FEN" for every quiet child of a quiet position that lies outside the
  // window (one bad move away; not expanded). A position whose best move scores beyond
  // +-expand_max_abs is printed but not expanded (a decided game). Positions are expanded once per
  // process (--expand_max_positions caps that set; "capped" is printed when it is full). "done" ends
  // the answer to a line; "terminate" ends the process.
  if (parser.has_option("expand")) {
    const auto opt = [&](const char *k, long long d) {
      return parser.has_option(k) ? std::stoll(parser.as<std::string>(k)) : d;
    };
    const Value window = static_cast<Value>(opt("expand_window", 100));
    const size_t nodes = static_cast<size_t>(opt("expand_nodes", 1000));
    const int min_pieces = static_cast<int>(opt("expand_min_pieces", 17));
    const Value max_abs = static_cast<Value>(opt("expand_max_abs", 400));
    const size_t max_positions = static_cast<size_t>(opt("expand_max_positions", 20000000));
    // per input position: at most this many new positions (0 = no limit); breadth first, so a capped root
    // keeps its shallow positions
    const size_t root_max = static_cast<size_t>(opt("expand_root_max", 0));
    // the set of expanded positions is cleared before a root when it holds more than this (memory; the
    // driver removes duplicates across roots anyway)
    const size_t seen_max = static_cast<size_t>(opt("expand_seen_max", 0));
    TT.resize_in_mb(static_cast<int>(opt("expand_hash", 16)));
    const int max_ply = static_cast<int>(opt("expand_max_ply", 80));
    // positions with a king are printed but not expanded (default): king moves are reversible, so
    // king shuffles would make the set endless; with men only every line ends
    const bool expand_kings = opt("expand_kings", 0) != 0;
    std::unordered_set<Position> seen, refut;
    bool capped = false;
    // a work list instead of recursion: lines can run hundreds of plies (quiet king moves), and every
    // level runs a search on top
    std::deque<std::pair<Position, int>> work;
    const auto expand = [&](const Position &root) {
      if (seen_max && seen.size() > seen_max) {
        seen.clear();
        refut.clear();
        capped = false; // the set has room again
      }
      work.assign(1, {root, 0});
      size_t root_new = 0;
      while (!work.empty() && !capped && (!root_max || root_new < root_max)) {
        const auto [pos, ply] = work.front();
        work.pop_front();
        if (pos.piece_count() < min_pieces || !seen.insert(pos).second)
          continue;
        ++root_new;
        if (seen.size() >= max_positions)
          capped = true;
        const bool quiet = !pos.has_jumps(pos.get_color());
        if (quiet)
          std::cout << "q " << pos.get_fen_string() << "\n";
        if (ply >= max_ply || (pos.K && !expand_kings))
          continue;
        MoveListe liste;
        Position tmp = pos;
        get_moves(tmp, liste);
        if (liste.length() == 0)
          continue;
        std::vector<Position> kids;
        std::vector<Value> score;
        for (int i = 0; i < liste.length(); ++i) {
          Position c = pos;
          c.make_move(liste[i]);
          kids.push_back(c);
          score.push_back(liste.length() == 1 || c.piece_count() < min_pieces
                              ? static_cast<Value>(0)
                              : static_cast<Value>(-search_value(c, 10000, nodes)));
        }
        const Value best = *std::max_element(score.begin(), score.end());
        if (std::abs(best) > max_abs)
          continue;
        for (size_t i = 0; i < kids.size(); ++i) {
          if (score[i] >= best - window) {
            if (!seen.count(kids[i])) // (checked again when taken: transpositions within the queue)
              work.push_back({kids[i], ply + 1});
          }
          else if (quiet && kids[i].piece_count() >= min_pieces && !kids[i].has_jumps(kids[i].get_color()) &&
                   !seen.count(kids[i]) && refut.insert(kids[i]).second)
            std::cout << "r " << kids[i].get_fen_string() << "\n";
        }
      }
    };
    std::string line;
    while (std::getline(std::cin, line)) {
      if (!line.empty() && line.back() == '\r')
        line.pop_back();
      if (line == "terminate")
        return 0;
      if (line.empty())
        continue;
      expand(Position::pos_from_fen(line));
      if (capped)
        std::cout << "capped\n";
      std::cout << "done " << seen.size() << std::endl;
    }
    return 0;
  }

  // Opening-book generation, driven by Training/Rust Data::create_book:
  // reads one FEN per line from stdin, prints the qualifying positions
  // --book_plies deeper and then "done"; "terminate" ends the process.
  //   --book_plies N         expansion depth (default 6, 0 = score the input)
  //   --book_search_depth D  search depth used to score a position (default 1)
  //   --book_min A --book_max B  score window (default -55..55)
  //   --book_abs 1           window on |score| (unbalanced books)
  //   --book_hash MB         hash size (default 2)
  if (parser.has_option("book")) {
    const int plies =
        parser.has_option("book_plies") ? parser.as<int>("book_plies") : 6;
    const int sdepth = parser.has_option("book_search_depth")
                           ? parser.as<int>("book_search_depth")
                           : 1;
    const int bmin =
        parser.has_option("book_min") ? parser.as<int>("book_min") : -55;
    const int bmax =
        parser.has_option("book_max") ? parser.as<int>("book_max") : 55;
    const bool babs =
        parser.has_option("book_abs") && parser.as<int>("book_abs") != 0;
    const int bhash =
        parser.has_option("book_hash") ? parser.as<int>("book_hash") : 2;
    TT.resize_in_mb(bhash);
    std::string next_line;
    while (std::getline(std::cin, next_line)) {
      if (!next_line.empty() && next_line.back() == '\r')
        next_line.pop_back();
      if (next_line == "terminate")
        return 0;
      if (next_line.empty())
        continue;
      const auto pos = Position::pos_from_fen(next_line);
      generate_book(plies, pos, bmin, bmax, sdepth, babs);
      // tell the driver to send the next position
      std::cout << "done" << std::endl;
    }
    return 0;
  }

  // Benchmark: all bench positions at a fixed depth (default 16), each from an
  // empty TT. Prints total nodes (version signature) and NPS. Before running
  // SPRT/SPSA on another machine, run Training/bench_parallel.sh there and
  // here and scale the time per move by the NPS ratio.
  if (parser.has_option("bench") && !parser.has_option("position")) {
    // small default hash: clearing a large TT 40 times would dominate the
    // timing under parallel load (memory bandwidth); only searches are timed
    TT.resize_in_mb(parser.has_option("hash_size") ? hash_size : 16);
    const BenchResult bench = run_bench(depth, max_nodes, std::cout);
    const uint64_t bench_nodes = bench.nodes;
    const double ms = bench.ms;
    std::cout << "bench nodes " << bench_nodes << " time_ms " << (uint64_t)ms
              << " nps " << (uint64_t)(bench_nodes / std::max(ms, 1.0) * 1000.0)
              << std::endl;
    return 0;
  }

  if (parser.has_option("search") || parser.has_option("bench"))

  {
    if (parser.has_option("position")) {
      auto pos_string = parser.as<std::string>("position");
      board.get_position() = Position::pos_from_fen(pos_string);
    } else {
      board.get_position() = Position::get_start_position();
    }
    board.get_position().print_position();

    TT.resize_in_mb(hash_size);
    Move best;
    if (parser.has_option("bench")) {
      searchValueMultiPV(board, multipv, depth, time, max_nodes, false,
                         std::cout);

    } else if (auto bm = book_move(board.get_position())) {
      std::cout << "bestmove " << bm->get_from_index() + 1 << "-"
                << bm->get_to_index() + 1 << " book" << std::endl;
    } else {
      // the move that would actually be played (may come from an unfinished
      // iteration, unlike the last printed one)
      auto rm = searchValueMultiPV(board, multipv, depth, time, max_nodes, true,
                                   std::cout);
      if (!rm.empty())
        std::cout << "bestmove " << rm[0].move.get_from_index() + 1 << "-"
                  << rm[0].move.get_to_index() + 1 << " score " << rm[0].score
                  << std::endl;
    }

    return 0;
  }

  if (parser.has_option("eval-loop")) {

#ifdef _WIN32

    tablebase.cache_size = 250;
    if (!tablebase.load_table_base("C:\\kr_english_wld", 8))
      std::exit(-1);

#endif
    const bool children = parser.has_option("children");
    // --children_ft (with --children): every legal move, captures included, printed as
    // "from to captures score" (squares 0..31 and the captured-pieces bitmask, white's
    // perspective as the policy encoding): labels for a from-to policy (research nets)
    const bool children_ft = children && parser.has_option("children_ft");
    // --children_no_root (with --children, owner 2026-12-13): no search of the position itself; its value is the
    // best move's score (measured: 20 % less error against deep labels than the root search, 12 % fewer nodes).
    // Positions without a listed move (a capture without --children_ft) are searched as before.
    const bool children_no_root = children && parser.has_option("children_no_root");
    // --label_finish PCT: see GameLogic.h
    label_finish_pct = parser.has_option("label_finish") ? parser.as<int>("label_finish") : 0;
    // --label_diag MS: per position one "diag" line (search bookkeeping of the
    // normal root search, then a reference search of MS ms with a cleared TT)
    const int label_diag_ms =
        parser.has_option("label_diag") ? parser.as<int>("label_diag") : 0;
    // --fresh_tt: no hash entries of earlier positions (related positions, e.g. the leaves of
    // one search tree, would otherwise get deeper values than a label search of the same budget)
    const bool fresh_tt = parser.has_option("fresh_tt");
    const int child_time =
        parser.has_option("child-time") ? parser.as<int>("child-time") : time;
    // Node budget instead of a time limit (reproducible labels, independent of
    // the CPU load): --nodes N for every search, or --nodes_phase A,B,C,D for
    // positions with >= 17, 13-16, 9-12 and <= 8 pieces (root and child
    // searches alike, by the searched position's piece count). The time limit
    // then only serves as a safety net.
    std::array<size_t, 4> phase_nodes;
    phase_nodes.fill(max_nodes);
    if (parser.has_option("nodes_phase")) {
      std::stringstream ss(parser.as<std::string>("nodes_phase"));
      std::string tok;
      for (int i = 0; i < 4 && std::getline(ss, tok, ','); ++i)
        phase_nodes[i] = std::stoull(tok);
    }
    const bool node_budget =
        parser.has_option("nodes") || parser.has_option("nodes_phase");
    auto budget = [&](const Position &p) {
      const int pc = p.piece_count();
      return phase_nodes[pc >= 17 ? 0 : pc >= 13 ? 1 : pc >= 9 ? 2 : 3];
    };
    const int root_time = node_budget ? 10000 : time;
    const int child_time_eff = node_budget ? 10000 : child_time;
    ROOT_FAIL_LOW_BOUND = true; // labelling only, see types.h

    TT.resize_in_mb(hash_size);
    // --no_mlh: the root value is searched without MLH (value label), child
    // searches with MLH (policy labels). Confirmed to the rescorer
    // (Training/Rust Data.rs), which refuses engines that do not print it.
    if (no_mlh)
      std::cout << "no_mlh" << std::endl;
    std::string current;
    while (std::getline(std::cin, current)) {
      if (current == "terminate") {
        std::exit(-1);
      }

      TT.age_counter++;
      const auto pos = Position::pos_from_fen(current);

      // value-only rescoring with an endgame database (--tb_path): a position
      // that is in the database (no capture for either side) gets its exact
      // value at once, without a search: draw 0, win / loss +-10000 as the
      // search would return it
      if (!children && label_diag_ms == 0 && tablebase.loaded()) {
        const TB_RESULT tb = tablebase.probe(pos);
        if (tb != TB_RESULT::UNKNOWN) {
          std::cout << (tb == TB_RESULT::WIN    ? -TB_LOSS
                        : tb == TB_RESULT::LOSS ? TB_LOSS
                                                : 0)
                    << std::endl;
          continue;
        }
      }

      // A position that is in the database needs no search (owner, 2026-12-13; the searches do not probe their
      // root and spent the whole budget there: 5-8 ms per database position with --children). The root gets its
      // exact value; a child that is in the database gets the score the search gives a database node: 0, or
      // the result with the moves-left term (300 - estimate: quicker wins and slower losses rank higher, so
      // the policy labels keep the order among equally won or lost moves). Children with a capture pending are
      // not in the database and are searched as before.
      const auto tb_result = [&](const Position &p) {
        return tablebase.loaded() && label_diag_ms == 0 ? tablebase.probe(p) : TB_RESULT::UNKNOWN;
      };
      const TB_RESULT root_tb = tb_result(pos);

      set_mlh(!no_mlh);
      root_diag = RootDiag{};
      if (label_diag_ms > 0 || fresh_tt)
        TT.clear(); // no entries of the previous (deep) reference search / of earlier positions
      bool skip_root = false;
      if (children_no_root && label_diag_ms == 0 && root_tb == TB_RESULT::UNKNOWN &&
          (children_ft || !pos.has_jumps(pos.get_color()))) {
        MoveListe rl;
        Position rp = pos;
        get_moves(rp, rl);
        skip_root = rl.length() >= 1;
      }
      Value root_value = skip_root                       ? static_cast<Value>(0)
                         : root_tb == TB_RESULT::UNKNOWN ? search_value(pos, root_time, budget(pos))
                         : root_tb == TB_RESULT::WIN     ? static_cast<Value>(-TB_LOSS)
                         : root_tb == TB_RESULT::LOSS    ? static_cast<Value>(TB_LOSS)
                                                         : static_cast<Value>(0);
      if (label_diag_ms > 0) {
        // label diagnostics: root bookkeeping of this search + a deeper
        // reference
        const RootDiag d = root_diag;
        TT.clear();
        const Value ref = search_value(pos, label_diag_ms, SIZE_MAX);
        const RootDiag r = root_diag;
        std::cout << "diag " << pos.piece_count() << " " << d.nodes << " "
                  << d.completed_depth << " " << d.completed_score << " "
                  << d.interrupted << " " << d.partial_used << " "
                  << d.partial_lower << " " << d.fail_lows << " "
                  << d.fail_highs << " " << root_value << " " << ref << " "
                  << r.completed_depth << " " << d.fail_low_score << std::endl;
        set_mlh(true);
        continue;
      }
      set_mlh(true);

      if (!children) {
        std::cout << root_value << std::endl; // old protocol
        continue;
      }

      // Positions where the mover must capture have no quiet-move labels worth
      // training on, so skip the child searches there.
      MoveListe liste;
      Position tmp = pos;
      const bool must_capture = pos.has_jumps(pos.get_color());
      if (!must_capture || children_ft)
        get_moves(tmp, liste);

      std::ostringstream moves_out;
      Value best_q = -EVAL_INFINITE;
      for (int i = 0; i < liste.length(); ++i) {
        Move m = liste[i];
        Position child = pos;
        child.make_move(m);
        Value q;
        const TB_RESULT child_tb = tb_result(child);
        if (child_tb == TB_RESULT::UNKNOWN) {
          q = -search_value(child, child_time_eff, budget(child));
        } else if (child_tb == TB_RESULT::DRAW) {
          q = 0;
        } else {
          const Value term = static_cast<Value>(300 - get_mlh_estimate(child));
          q = child_tb == TB_RESULT::WIN ? static_cast<Value>(tbloss(1) - term) : static_cast<Value>(-tbloss(1) + term);
        }
        best_q = std::max(best_q, q);

        // same encoding the policy net uses: white's perspective
        const Move scored = (pos.color == BLACK) ? m.flipped() : m;
        if (children_ft)
          moves_out << " " << scored.get_from_index() << " " << scored.get_to_index() << " "
                    << scored.captures << " " << q;
        else
          moves_out << " " << scored.get_move_encoding() << " " << m.is_capture() << " "
                    << q;
      }
      if (skip_root)
        root_value = best_q;
      std::cout << root_value << " " << liste.length() << moves_out.str() << std::endl;
    }
    return 0;
  }
  if (parser.has_option("generate")) {

#ifdef _WIN32

    tablebase.cache_size = 1500;
    if (!tablebase.load_table_base("C:\\kr_english_wld", 10))
      std::exit(-1);

#endif

    std::string next_line;
    TT.resize_in_mb(16);

    // --- position sampling (see Reservoir in GameLogic.h) ---
    //   --sample_prob P     keep each new search-tree position with prob. P
    //   --sample_cap N      at most N positions per game (reservoir)
    //   --sample_bands a,b,c,d  extra keep prob. by |static eval| band
    //                       (<=50, 51-200, 201-400, >400); default 1,1,1,1
    // Budget per move: --nodes N (x2 for a 2-PV move) and/or --time MS; with
    // --nodes and no --time the search is limited by nodes only.
    reservoir.enabled = true;
    reservoir.generator.seed(adj_seed ^ 0xD1B54A32D192ED03ull);
    if (parser.has_option("sample_prob"))
      reservoir.sample_prob = std::stod(parser.as<std::string>("sample_prob"));
    if (parser.has_option("sample_cap"))
      reservoir.max_samples = parser.as<int>("sample_cap");
    if (parser.has_option("sample_bands")) {
      std::stringstream ss(parser.as<std::string>("sample_bands"));
      std::string item;
      for (size_t b = 0; b < reservoir.band_accept.size(); ++b) {
        if (!std::getline(ss, item, ','))
          throw std::runtime_error("--sample_bands needs 4 values");
        reservoir.band_accept[b] = std::stod(item);
      }
    }
    if (parser.has_option("sample_captures") && parser.as<int>("sample_captures") != 0) {
      capture_reservoir.enabled = true;
      capture_reservoir.generator.seed(adj_seed ^ 0x2545F4914F6CDD1Dull);
      capture_reservoir.sample_prob = reservoir.sample_prob;
      capture_reservoir.max_samples = reservoir.max_samples;
    }
    const bool node_budget = parser.has_option("nodes");
    if (node_budget && !parser.has_option("time"))
      time = 1000000;
    std::vector<Position> rep_history;
    std::vector<int> rep_values;

    // --- draw adjudication settings (all opt-in) ---
    const int adj_draw_count = parser.has_option("adj_draw_count")
                                   ? parser.as<int>("adj_draw_count")
                                   : 0; // 0 => disabled
    const int adj_draw_score = parser.has_option("adj_draw_score")
                                   ? parser.as<int>("adj_draw_score")
                                   : 0;
    const int adj_draw_min_ply = parser.has_option("adj_draw_min_ply")
                                     ? parser.as<int>("adj_draw_min_ply")
                                     : 0;
    const int adj_draw_max_pieces = parser.has_option("adj_draw_max_pieces")
                                        ? parser.as<int>("adj_draw_max_pieces")
                                        : 24;

    const float adj_draw_prob =
        parser.has_option("adj_draw_prob")
            ? std::stof(parser.as<std::string>("adj_draw_prob"))
            : 1.0f; // default: always active, preserves old behavior

    std::mt19937_64 adj_rng(adj_seed);
    std::uniform_real_distribution<float> adj_prob_dist(0.0f, 1.0f);

    const float multi_pv_prob =
        parser.has_option("multi-pv-prob")
            ? std::stof(parser.as<std::string>("multi-pv-prob"))
            : 0.0f; // 0 => disabled, always plays the best move
    const int multi_pv_eval_diff =
        parser.has_option("multi-pv-eval-diff")
            ? parser.as<int>("multi-pv-eval-diff")
            : 0; // max cp the 2nd-best move is allowed to lose vs. best

    const int multi_pv_min_pieces =
        parser.has_option("multi-pv-min-pieces")
            ? parser.as<int>("multi-pv-min-pieces")
            : 0; // below this piece count, never deviate from best move
                 // (keeps us out of tablebase territory)

    std::mt19937_64 multipv_rng(adj_seed ^ 0x9E3779B97F4A7C15ull);

    // --adj_tb 1 (with --tb_path): the game ends at its first database position
    const bool adj_tb =
        parser.has_option("adj_tb") && parser.as<int>("adj_tb") != 0;

    auto color_to_result = [](Color color) {
      return ((color == BLACK) ? BLACK_WON : WHITE_WON);
    };
    while (std::getline(std::cin, next_line)) {
      if (next_line == "terminate") {
        std::exit(-1);
      }
      reservoir.clear();
      capture_reservoir.clear();
      const auto start_pos = Position::pos_from_fen(next_line);
      rep_history.clear();
      rep_values.clear();
      last_eval = -SCORE_INFINITE;
      board = start_pos;
      Result result = UNKNOWN;
      int draw_streak = 0;
      const bool adj_enabled_this_game = adj_prob_dist(adj_rng) < adj_draw_prob;

      for (auto i = 0; i < 500; ++i) {
        Move best;
        MoveListe liste;
        get_moves(board.get_position(), liste);
        if (liste.length() == 0) {
          result = ((board.get_mover() == BLACK) ? WHITE_WON : BLACK_WON);
          break;
        }
        if (adj_tb && tablebase.loaded()) {
          const TB_RESULT tb = tablebase.probe(board.get_position());
          if (tb != TB_RESULT::UNKNOWN) {
            const Color mover = board.get_mover();
            result =
                tb == TB_RESULT::DRAW
                    ? DRAW
                    : color_to_result(tb == TB_RESULT::WIN ? mover : ~mover);
            break;
          }
        }

        const bool try_multipv_this_move =
            multi_pv_prob > 0.0f &&
            adj_prob_dist(multipv_rng) < multi_pv_prob &&
            board.get_position().piece_count() > multi_pv_min_pieces;
        const int this_move_pv = try_multipv_this_move ? 2 : 1;

        auto root_moves = searchValueMultiPV(
            board, this_move_pv, depth, this_move_pv * time,
            node_budget ? this_move_pv * max_nodes : max_nodes, false,
            std::cout);

        auto value = root_moves.front().score;
        best = root_moves.front().move;

        if (try_multipv_this_move && root_moves.size() > 1) {
          const Value best_score = root_moves.front().score;
          std::array<Move, MAX_MOVES> candidates;
          std::array<Value, MAX_MOVES> candidates_scores;
          int num_candidates = 0;
          for (auto &rm : root_moves) {
            if (rm.move.is_empty())
              continue;
            const Value diff = best_score - rm.score;
            if (diff < multi_pv_eval_diff) {
              candidates[num_candidates] = rm.move;
              candidates_scores[num_candidates++] = rm.score;
            }
          }

          if (num_candidates > 1) {
            constexpr double temperature =
                127.0; // tune this; same units as eval (cp)
            std::array<double, MAX_MOVES> weights;
            for (int k = 0; k < num_candidates; ++k) {
              const Value diff = best_score - candidates_scores[k]; // >= 0
              weights[k] = std::exp(-static_cast<double>(diff) / temperature);
            }
            std::discrete_distribution<int> pick_dist(
                weights.begin(), weights.begin() + num_candidates);
            const auto best_index = pick_dist(multipv_rng);
            best = candidates[best_index];
          }
        }

        if (best.is_empty()) {
          result = UNKNOWN;
          break;
        }

        // --- draw adjudication: track consecutive near-zero evals ---
        if (adj_draw_count > 0 && adj_enabled_this_game &&
            i >= adj_draw_min_ply &&
            board.get_position().piece_count() <= adj_draw_max_pieces &&
            std::abs(value) <= adj_draw_score) {
          draw_streak++;
        } else {
          draw_streak = 0;
        }

        if (adj_draw_count > 0 && adj_enabled_this_game &&
            draw_streak >= adj_draw_count) {
          result = DRAW;
          break;
        }

        const Position previous = board.get_position();
        board.play_move(best);
        auto count = std::count(rep_history.begin(), rep_history.end(),
                                (rep_history.empty()) ? Position{} : previous);
        if (count >= 2) {
          result = DRAW;
          break;
        }

        rep_history.emplace_back(previous);
        rep_values.emplace_back(value);
      }

      auto res_to_string = [](Result result, Color color) {
        if ((result == BLACK_WON && color == BLACK) ||
            (result == WHITE_WON && color == WHITE)) {
          return "WON";
        } else if ((result == BLACK_WON && color != BLACK) ||
                   (result == WHITE_WON && color != WHITE)) {
          return "LOSS";
        } else if (result == DRAW) {
          return "DRAW";
        } else {
          return "UNKNOWN";
        }
      };

      // sending all the the results back in reverse order
      std::cout << "BEGIN" << std::endl;
      for (int i = 0; i < reservoir.samples.size(); ++i) {
        std::cout << reservoir.samples[i].pos.WP << "!"
                  << reservoir.samples[i].pos.BP << "!"
                  << reservoir.samples[i].pos.K << "!"
                  << (int)reservoir.samples[i].pos.color << "!"
                  << "UNKNOWN" << "!" << reservoir.samples[i].evaluation
                  << std::endl;
      }
      for (const auto &s : capture_reservoir.samples) { // --sample_captures 1 only
        MoveListe caps;
        Position p = s.pos;
        get_moves(p, caps);
        std::vector<std::pair<uint32_t, uint32_t>> ft;
        for (int k = 0; k < caps.length(); ++k)
          ft.emplace_back(caps[k].from, caps[k].to);
        std::sort(ft.begin(), ft.end());
        const auto distinct = std::unique(ft.begin(), ft.end()) - ft.begin();
        std::cout << s.pos.WP << "!" << s.pos.BP << "!" << s.pos.K << "!" << (int)s.pos.color
                  << "!CAPTURE:" << caps.length() << ":" << distinct << "!0" << std::endl;
      }
      std::cout << "END" << std::endl;
    }
  }

  std::string current;
  bool report_score = false;
  while (std::cin >> current) {
    if (current == "init") {
      TT.age_counter = 0u;
      std::string hash_string;
      std::cin >> hash_string;
      const int hash_size = std::stoi(hash_string);
      TT.resize_in_mb(hash_size);
      std::cout << "init_ready"
                << "\n";
    } else if (current == "new_game") {
      last_eval = -SCORE_INFINITE;
      TT.clear();
      TT.age_counter = 0u;
      std::string position;
      std::cin >> position;
      Position pos = Position::pos_from_fen(position);
      board = Board(pos);
      std::cout << "game_ready"
                << "\n";
    } else if (current == "new_move") {
      // opponent made a move and we need to update the board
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
      for (auto i = 2; i < squares.size(); ++i) {
        move.captures |= 1u << squares[i];
      }

      board.play_move(move);
      std::cout << "update_ready"
                << "\n";
    } else if (current == "report_score") {
      report_score = true; // no reply (older match tools never send it)
    } else if (current == "search") {
      std::string time_string;
      std::cin >> time_string;
      Move bestMove;
      /*searchValue(board, bestMove, MAX_PLY, std::stoi(time_string), false,
                  std::cout);*/

      bool have_score = false;
      Value score = 0;
      if (auto bm = book_move(board.get_position())) {
        bestMove = *bm; // opening book (--book_file)
      } else if (std::optional<DbRootMove> db;
                 g_policy_only && tablebase.aux_handle && (db = db_root_move(tablebase, board.get_position(), 2000))) {
        bestMove = db->move; // won or lost in the DTW / MTC database: the shortest win, the longest loss
        score = db->score;
        have_score = true;
      } else if (g_policy_only) {
        bestMove = policy_only_move(board.get_position());
      } else {
        auto root_moves =
            searchValueMultiPV(board, 1, depth, std::stoi(time_string),
                               max_nodes, false, std::cout); // --depth limits match searches too (default MAX_PLY)
        bestMove = root_moves[0].move;
        score = root_moves[0].score;
        have_score = true;
      }

      std::cout << "new_move"
                << "\n";
      std::cout << std::to_string(bestMove.get_from_index()) << "\n";
      std::cout << std::to_string(bestMove.get_to_index()) << "\n";
      uint32_t captures = bestMove.captures;
      while (captures) {
        std::cout << std::to_string(Bits::bitscan_foward(captures)) << "\n";
        captures &= captures - 1u;
      }
      // the search score (mover's view) for draw adjudication, only when the
      // match tool asked for it ("report_score"; Train --adj_draw_*)
      if (report_score && have_score)
        std::cout << "score " << score << "\n";
      std::cout << "end_move"
                << "\n";

      board.play_move(bestMove);
      // adding the move to the repetition history for our side

    } else if (current == "terminate") {
      // terminating the program
      break;
    }
    std::cout.flush();
  }
}
