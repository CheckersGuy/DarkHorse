#include "CheckerBoard.h"
#include "Book.h"
#include "GameLogic.h"
#include "NetPack.h"
#include "Thread.h"
#include "registry.h"
#include "types.h"
#include <algorithm>
bool engine_initialized = false;

// Opening book: DarkHorse.book next to the DLL (a separate download, made by
// Training/BookGen), used at CheckerBoard's book level (Engine -> Book:
// "set book N", 0 = off, 1 = all kinds of moves, 2 = good moves, 3 = best
// moves)
static book::Book cb_book;
static int cb_book_level = 0;
static bool cb_book_tried = false;
static std::string cb_book_msg = "no book loaded";
static std::mt19937_64 cb_book_rng{std::random_device{}()};

static std::string dll_directory() {
  HMODULE h = nullptr;
  if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                              GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                          reinterpret_cast<LPCSTR>(&dll_directory), &h))
    return "";
  char buf[MAX_PATH];
  const DWORD n = GetModuleFileNameA(h, buf, MAX_PATH);
  const std::string path(buf, n);
  const auto slash = path.find_last_of("\\/");
  return slash == std::string::npos ? "" : path.substr(0, slash + 1);
}

static void ensure_book() {
  if (cb_book_tried)
    return;
  cb_book_tried = true;
  const std::string path = dll_directory() + "DarkHorse.book";
  std::string err;
  if (cb_book.load(path, &err))
    cb_book_msg =
        "book: " + std::to_string(cb_book.size()) + " positions (" + path + ")";
  else
    cb_book_msg = "no book (" + err + ")";
}
Board game_board;

int num_draw_scores = 0;
int hash_size_in_mb = 8;
int num_threads = 1;
int db_size_in_mb = 256;
int max_db_pieces = 6;
bool enable_wld = false;
Position previous;
std::string db_path;
// embedded nets, compressed: .dhn = NetPack (netpack_tool.cpp) of the .quant
// files of the same name, decoded and verified at startup (NetPack.h)
INCBIN(mlh_net, "sharing_mlh_25.dhn");
INCBIN(mlh_perm, "sharing_mlh_25.perm"); // neuron permutation (sparsity)
INCBIN(network, "value2048_res8_4b.dhn");
INCBIN(network_perm,
       "value2048_res8_4b.perm"); // neuron permutation (sparsity)
INCBIN(policy, "policy_ft8_1B40_998.5M-ema_39.dhn");
INCBIN(policy_perm, "policy_ft8_1B40_998.5M-ema_39.perm"); // neuron permutation (sparsity)
extern "C" DH_EXPORT int getmove(int board[8][8], int color, double maxtime,
                                 char str[1024], int *playnow, int info,
                                 int moreinfo, struct CBmove *move) {
#if defined(__AVX512BW__)
  // AVX-512 build on a CPU without AVX-512: report instead of crashing
  if (!__builtin_cpu_supports("avx512bw") ||
      !__builtin_cpu_supports("avx512vl") ||
      !__builtin_cpu_supports("avx512vnni")) {
    snprintf(
        str, 1024,
        "DarkHorse-avx512 needs a CPU with AVX-512 incl. VNNI (AMD Zen 4+, "
        "Intel Ice Lake+); use the vnni or avx2 engine");
    return 0;
  }
#endif
#if defined(__AVXVNNI__)
  // VNNI build on a CPU without AVX-VNNI: report instead of crashing
  if (!__builtin_cpu_supports("avxvnni")) {
    snprintf(str, 1024,
             "DarkHorse-vnni needs a CPU with AVX-VNNI "
             "(Intel 12th gen+ / AMD Zen 5); use the avx2 engine");
    return 0;
  }
#endif

  // new game: clear the TT (entries carried over from the previous game misled
  // the first move of a game in a CheckerBoard match). The reset flag and the
  // new-position check below usually both fire; clear once and take the time it
  // took out of this move's search time (128 MB ~ 11 ms)
  bool cleared = false;
  double clear_ms = 0.0;
  auto clear_tt = [&]() {
    if (cleared)
      return;
    const auto c0 = std::chrono::steady_clock::now();
    TT.clear();
    TT.age_counter = 0;
    clear_ms = std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - c0)
                   .count();
    cleared = true;
  };
  if ((info & CB_RESET_MOVES)) {
    game_board = Board(Position::get_start_position());
    clear_tt();
    num_draw_scores = 0;
  }

  glob.playnow = playnow;
  glob.reply = str;
  // dunno if this is going to work
  Position temp;
  for (auto i = 0; i < 32; ++i) {
    const auto cb_index = To64[i];
    int row = cb_index / 8;
    int col = 7 - cb_index % 8;
    const auto p_square = board[col][row];
    if ((p_square == (CB_BLACK | CB_KING))) {
      temp.BP |= 1u << i;
      temp.K |= 1u << i;
    }
    if ((p_square == (CB_WHITE | CB_KING))) {
      temp.WP |= 1u << i;
      temp.K |= 1u << i;
    }
    if ((p_square == (CB_BLACK | CB_MAN))) {
      temp.BP |= 1u << i;
    }
    if ((p_square == (CB_WHITE | CB_MAN))) {
      temp.WP |= 1u << i;
    }
    if ((p_square == (CB_FREE))) {
      temp.WP &= ~(1u << i);
      temp.BP &= ~(1u << i);
      temp.K &= ~(1u << i);
    }
  }
  temp.color = (color == CB_BLACK) ? BLACK : WHITE;
  if (!engine_initialized) {
    hash_size_in_mb = Registry::get_hash_size().value_or(hash_size_in_mb);
    num_threads = Registry::get_threads().value_or(num_threads);
    set_num_threads(num_threads);
    TM_ENABLED = Registry::get_tm().value_or(TM_ENABLED);
    cb_book_level = Registry::get_book_level().value_or(cb_book_level);
    db_path = Registry::get_db_path().value_or(db_path);
    max_db_pieces = Registry::get_max_db_pieces().value_or(max_db_pieces);
    db_size_in_mb = Registry::get_db_size().value_or(db_size_in_mb);
    enable_wld = Registry::use_wld_db();

    if (enable_wld) {
      tablebase.cache_size = static_cast<size_t>(db_size_in_mb);
      tablebase.load_table_base(db_path, max_db_pieces);
    }
    mlh_net.load_permutation_from_array(gmlh_permData, gmlh_permSize);
    netpack::load_packed(mlh_net, gmlh_netData, gmlh_netSize);
    static_assert(VALUE_EMBEDDED && POLICY_EMBEDDED,
                  "the CheckerBoard DLL uses the embedded nets (128 buckets)");
    network.load_permutation_from_array(gnetwork_permData, gnetwork_permSize);
    netpack::load_packed(network, gnetworkData, gnetworkSize);
    policy.load_permutation_from_array(gpolicy_permData, gpolicy_permSize);
    netpack::load_packed(policy, gpolicyData, gpolicySize);
    TT.resize_in_mb(hash_size_in_mb);
    engine_initialized = true;
    num_draw_scores = 0;
  }
  // CheckerBoard Bug
  auto m = Position::get_move(game_board.get_position(), temp);

  if (temp.piece_count() > game_board.get_position().piece_count()) {
    clear_tt(); // new game
    game_board = Board(temp);
    num_draw_scores = 0;
    last_eval = -INFINITE; // external variable here
  } else if (m.has_value()) {
    TT.age_counter = (TT.age_counter + 1) & 63;
    game_board.play_move(m.value());
  } else {
    game_board = Board(temp);
    TT.age_counter = 0;
    num_draw_scores = 0;
    last_eval = -INFINITE;
  }

  uint32_t time_to_use = static_cast<int>(
      std::max(1.0, std::round(maxtime * 1000.0 * 0.985 - clear_ms)));

  Move best;
  // measuring the time it took to find the move
  auto t1 = std::chrono::high_resolution_clock::now();
  size_t max_nodes = 18446744073709551615ull;
  // auto root_moves = searchValueMultiPV(board, 1, MAX_PLY, time_to_use,
  //                                    max_nodes, false, std::cout);

  Value value = 0;
  std::optional<Move> bm;
  if (cb_book_level > 0) {
    ensure_book();
    bm = cb_book.probe(game_board.get_position(), cb_book_level, cb_book_rng);
  }
  if (bm) {
    best = *bm;
    snprintf(str, 1024, "book move");
  } else {
    auto root_moves = searchValueMultiPV(game_board, 1, MAX_PLY, time_to_use,
                                         max_nodes, false, std::cout);
    value = root_moves.front().score;
    best = root_moves.front().move;
  }
  auto t2 = std::chrono::high_resolution_clock::now();
  auto duration = (t2 - t1);
  auto time_searched =
      std::chrono::duration_cast<std::chrono::milliseconds>(duration).count();

  game_board.play_move(best);
  Position c = game_board.get_position();
  for (auto i = 0; i < 32; ++i) {
    const uint32_t mask = 1u << i;
    size_t cb_index = To64[i];
    int row = cb_index / 8;
    int col = 7 - cb_index % 8;

    if ((c.BP & c.K & mask)) {
      board[col][row] = CB_BLACK | CB_KING;

    } else if ((c.WP & c.K & mask)) {
      board[col][row] = CB_WHITE | CB_KING;

    } else if ((c.BP & mask)) {
      board[col][row] = CB_BLACK | CB_MAN;

    } else if ((c.WP & mask)) {
      board[col][row] = CB_WHITE | CB_MAN;

    } else {
      board[col][row] = CB_FREE;
    }
  }
  // only proven results (tablebase / mate scores): heuristic evals reach ~756
  // (MAX_EVAL + moves-left bonus) and must not end games in CheckerBoard
  if (std::abs(value) >= TB_WIN_MAX_PLY && isEval(value)) {
    return (value < 0) ? CB_LOSS : CB_WIN;
  }
  return CB_UNKNOWN;
}

extern "C" DH_EXPORT int enginecommand(char str[256], char reply[1024]) {
  const int REPLY_MAX = 1024;
  char command[256], param1[256], param2[256];
  char *stopstring;

  command[0] = 0;
  param1[0] = 0;
  param2[0] = 0;
  sscanf(str, "%s %s %s", command, param1, param2);
// version from CMakeLists.txt (DARKHORSE_VERSION)
#ifndef DARKHORSE_VERSION
#define DARKHORSE_VERSION "1.1"
#endif
#if defined(__AVX512BW__)
  if (strcmp(command, "name") == 0) {
    snprintf(reply, REPLY_MAX, "DarkHorse-avx512 v" DARKHORSE_VERSION);
    return 1;
  }
#elif defined(__AVXVNNI__)
  if (strcmp(command, "name") == 0) {
    snprintf(reply, REPLY_MAX, "DarkHorse-vnni v" DARKHORSE_VERSION);
    return 1;
  }
#elif defined(AVX256)
  if (strcmp(command, "name") == 0) {
    snprintf(reply, REPLY_MAX, "DarkHorse-avx2 v" DARKHORSE_VERSION);
    return 1;
  }
#else
  if (strcmp(command, "name") == 0) {
    snprintf(reply, REPLY_MAX, "DarkHorse v" DARKHORSE_VERSION);
    return 1;
  }
#endif

  if (strcmp(command, "about") == 0) {
    ensure_book();
    snprintf(reply, REPLY_MAX, "Created by Robin Messemer\n%s",
             cb_book_msg.c_str());
    return 1;
  }

  if (strcmp(command, "set") == 0) {
    if (strcmp(param1, "hashsize") == 0) {
      const int numMBs = strtol(param2, &stopstring, 10);
      TT.resize_in_mb(numMBs);
      hash_size_in_mb = numMBs;
      // saving the hash_size in the registry
      Registry::set_hash_size(hash_size_in_mb);
      engine_initialized = false;
      return 1;
    }

    // Engine -> Book in CheckerBoard: "set book N" (0..3)
    if (strcmp(param1, "book") == 0) {
      cb_book_level = std::clamp((int)strtol(param2, &stopstring, 10), 0, 3);
      Registry::set_book_level(cb_book_level);
      if (cb_book_level > 0)
        ensure_book();
      snprintf(reply, REPLY_MAX, "book level %d, %s", cb_book_level,
               cb_book_msg.c_str());
      return 1;
    }

    // CheckerBoard's "More Options" dialog sends "set searchthreads N";
    // "threads" is kept as an alias
    if (strcmp(param1, "searchthreads") == 0 ||
        strcmp(param1, "threads") == 0) {
      const int n = std::max(1, (int)strtol(param2, &stopstring, 10));
      num_threads = n;
      set_num_threads(num_threads); // never called during a search
      Registry::set_threads(num_threads);
      snprintf(reply, REPLY_MAX, "threads set to %d", num_threads);
      return 1;
    }

    // time management: 1 = save time on easy moves (CheckerBoard engine
    // matches return saved time on later moves), 0 = always use maxtime
    if (strcmp(param1, "tm") == 0) {
      TM_ENABLED = (strtol(param2, &stopstring, 10) != 0) ? 1 : 0;
      Registry::set_tm(TM_ENABLED);
      snprintf(reply, REPLY_MAX, "time management %s",
               TM_ENABLED ? "on" : "off");
      return 1;
    }

    if (strcmp(param1, "dbpath") == 0) {
      char *p = strstr(str, "dbpath");
      while (!isspace(*p))
        ++p;
      while (isspace(*p))
        ++p;
      if (strcmp(p, db_path.c_str())) {
        engine_initialized = false;
        db_path = p;
        // saving the db_path
      }

      Registry::set_db_path(db_path);
      sprintf(reply, "dbpath set to %s", db_path.c_str());
      return 1;
    }
    if (strcmp(param1, "enable_wld") == 0) {
      auto val = strtol(param2, &stopstring, 10);
      if ((val != 0) != enable_wld) {
        engine_initialized = false;
        enable_wld = (val != 0);
      }

      Registry::set_enable_wld(enable_wld);

      snprintf(reply, REPLY_MAX, "enable_wld set to %d", val);
      return 1;
    }
    if (strcmp(param1, "max_dbpieces") == 0) {
      auto val = strtol(param2, &stopstring, 10);
      if (val != max_db_pieces) {
        engine_initialized = false;
        max_db_pieces = val;
      }
      // saving the number of db-pieces in the registry

      Registry::set_max_db_pieces(max_db_pieces);
      sprintf(reply, "max_dbpieces set to %d", max_db_pieces);

      return 1;
    }

    if (strcmp(param1, "dbmbytes") == 0) {
      auto val = strtol(param2, &stopstring, 10);
      if (val != db_size_in_mb) {
        engine_initialized = false;
        db_size_in_mb = val;
      }
      // setting the db_size

      Registry::set_db_size(db_size_in_mb);

      sprintf(reply, "dbmbytes set to %d", db_size_in_mb);
      return 1;
    }
  }
  // GETTING ENGINE INFORMATION
  if (strcmp(command, "get") == 0) {

    if (strcmp(param1, "hashsize") == 0) {
      hash_size_in_mb = Registry::get_hash_size().value_or(hash_size_in_mb);
      snprintf(reply, REPLY_MAX, "%d", hash_size_in_mb);
      return 1;
    }

    // CheckerBoard enables its search-threads box only if the engine answers
    // "get searchthreads" (and shows "get cpus" next to it)
    if (strcmp(param1, "searchthreads") == 0 ||
        strcmp(param1, "threads") == 0) {
      num_threads = Registry::get_threads().value_or(num_threads);
      snprintf(reply, REPLY_MAX, "%d", num_threads);
      return 1;
    }

    if (strcmp(param1, "book") == 0) {
      cb_book_level = Registry::get_book_level().value_or(cb_book_level);
      snprintf(reply, REPLY_MAX, "%d", cb_book_level);
      return 1;
    }

    if (strcmp(param1, "cpus") == 0) {
      snprintf(reply, REPLY_MAX, "%u",
               std::max(1u, std::thread::hardware_concurrency()));
      return 1;
    }

    if (strcmp(param1, "tm") == 0) {
      TM_ENABLED = Registry::get_tm().value_or(TM_ENABLED);
      snprintf(reply, REPLY_MAX, "%d", TM_ENABLED);
      return 1;
    }

    if (strcmp(param1, "protocolversion") == 0) {
      snprintf(reply, REPLY_MAX, "2");
      return 1;
    }

    if (strcmp(param1, "gametype") == 0) {
      snprintf(reply, REPLY_MAX, "%d", GT_ENGLISH);
      return 1;
    }

    if (strcmp(param1, "dbpath") == 0) {
      db_path = Registry::get_db_path().value_or(db_path);
      snprintf(reply, REPLY_MAX, "%s", db_path.c_str());
      return 1;
    }

    if (strcmp(param1, "enable_wld") == 0) {
      enable_wld = Registry::use_wld_db();
      snprintf(reply, REPLY_MAX, "%d", enable_wld);
      return 1;
    }

    if (strcmp(param1, "max_dbpieces") == 0) {
      max_db_pieces = Registry::get_max_db_pieces().value_or(max_db_pieces);
      sprintf(reply, "%d", max_db_pieces);
      return 1;
    }

    if (strcmp(param1, "dbmbytes") == 0) {
      db_size_in_mb = Registry::get_db_size().value_or(db_size_in_mb);
      sprintf(reply, "%d", db_size_in_mb);
      return 1;
    }
  }
  strcpy(reply, "?");
  return 0;
}
