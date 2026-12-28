#include "CheckerBoard.h"
#include "Bench.h"
#include "Book.h"
#include "GameLogic.h"
#include "NetPack.h"
#include "Thread.h"
#include "registry.h"
#include "types.h"
#include <algorithm>
#include <atomic>
#include <mutex>
#include <sstream>

// Opening book: the file chosen in CheckerBoard's Engine -> Options -> More Options
// ("set bookfile PATH", kept in the registry), else DarkHorse.odb next to the DLL (.odb: the
// extension CheckerBoard's file selector shows; DarkHorse.book, the name of 1.1, is still
// found) - a separate download, made by Training/BookGen; used at CheckerBoard's book level
// (Engine -> Book: "set book N", 0 = off, 1 = all kinds of moves, 2 = good moves,
// 3 = best moves). cb_book is read and (re)loaded only under cb_book_mutex.
static book::Book cb_book;
static std::mutex cb_book_mutex; // ensure_book: from getmove and from enginecommand
static bool cb_book_tried = false;
static std::string cb_book_msg = "no book loaded";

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

// the book file in use: the one set with "set bookfile", else DarkHorse.odb next to the DLL
// (DarkHorse.book if only that exists)
static std::string book_path() {
  const auto file = Registry::get_book_file();
  if (file && !file->empty())
    return *file;
  const std::string dir = dll_directory();
  const std::string odb = dir + "DarkHorse.odb", old_name = dir + "DarkHorse.book";
  if (GetFileAttributesA(odb.c_str()) == INVALID_FILE_ATTRIBUTES &&
      GetFileAttributesA(old_name.c_str()) != INVALID_FILE_ATTRIBUTES)
    return old_name;
  return odb;
}

// loads the book once (again after "set bookfile"); the caller holds cb_book_mutex
static void ensure_book_locked() {
  if (cb_book_tried)
    return;
  cb_book_tried = true;
  const std::string path = book_path();
  std::string err;
  if (cb_book.load(path, &err))
    cb_book_msg =
        "book: " + std::to_string(cb_book.size()) + " positions (" + path + ")";
  else
    cb_book_msg = "no book (" + err + ")";
}

static void ensure_book() {
  std::lock_guard<std::mutex> lock(cb_book_mutex);
  ensure_book_locked();
}
Board game_board;

// the position of the last search with its history (game_board: the same after the engine's move)
static Board search_board;
// the last positions of this game, newest last: per search the position and the one after the
// engine's move (the last five moves of a game)
static std::vector<Position> recent;

int num_draw_scores = 0;
Position previous;
// embedded nets, compressed: .dhn = NetPack (netpack_tool.cpp) of the .quant
// files of the same name, decoded and verified at startup (NetPack.h)
INCBIN(mlh_net, "sharing_mlh_25.dhn");
INCBIN(mlh_perm, "sharing_mlh_25.perm"); // neuron permutation (sparsity)
INCBIN(network, "value2048_res8_rel40.dhn");
INCBIN(network_perm,
       "value2048_res8_rel40.perm"); // neuron permutation (sparsity)
INCBIN(policy, "policy_ft8_1B40_998.5M-ema_39.dhn");
INCBIN(policy_perm, "policy_ft8_1B40_998.5M-ema_39.perm"); // neuron permutation (sparsity)

// Engine set-up. CheckerBoard calls enginecommand("name") right after it loads the DLL, getmove
// on a search thread (it times only the getmove call), and enginecommand from its GUI and match
// threads, also while getmove runs. The engine (nets, hash table, threads, endgame database) is
// set up by apply_config() under engine_mutex, which getmove holds while it runs:
// - the first enginecommand starts the set-up in a background thread, so opening the database
//   and decoding the nets (~3 s with the 8-piece database) is not charged to the first move;
// - "set" commands write the registry and start a background thread that applies the change as
//   soon as no search runs (a search never sees a half-changed engine); only what changed is
//   redone (a new hash size does not reopen the database);
// - getmove applies whatever is still pending itself (a host that never calls enginecommand).
struct EngineConfig {
  int hash_mb = 8, threads = 1, tm = 0, book_level = 0, max_db_pieces = 6, db_mb = 256;
  bool wld = false, mtc = false; // mtc: CheckerBoard's auxiliary database, MTC or DTW
  std::string db_path, mtc_path;
};
static std::mutex engine_mutex;                // held by getmove and by apply_config
static std::atomic<bool> config_dirty{true};   // the registry has settings not applied yet
static std::atomic<bool> setup_done{false};    // apply_config ran at least once
static std::atomic<bool> setup_running{false}; // a background set-up thread exists
static bool nets_loaded = false;               // under engine_mutex
static EngineConfig active;                    // the applied settings, under engine_mutex

static EngineConfig read_config() {
  EngineConfig c;
  c.hash_mb = std::max(1, Registry::get_hash_size().value_or(c.hash_mb));
  c.threads = std::max(1, Registry::get_threads().value_or(c.threads));
  c.tm = Registry::get_tm().value_or(c.tm) != 0 ? 1 : 0;
  c.book_level = std::clamp(Registry::get_book_level().value_or(c.book_level), 0, 3);
  c.max_db_pieces = Registry::get_max_db_pieces().value_or(c.max_db_pieces);
  c.db_mb = Registry::get_db_size().value_or(c.db_mb);
  c.wld = Registry::use_wld_db();
  c.db_path = Registry::get_db_path().value_or(c.db_path);
  c.mtc = Registry::use_mtc_db();
  c.mtc_path = Registry::get_mtc_path().value_or(c.mtc_path);
  return c;
}

// engine_mutex held
static void load_nets() {
  if (nets_loaded)
    return;
  mlh_net.load_permutation_from_array(gmlh_permData, gmlh_permSize);
  netpack::load_packed(mlh_net, gmlh_netData, gmlh_netSize);
  static_assert(VALUE_EMBEDDED && POLICY_EMBEDDED,
                "the CheckerBoard DLL uses the embedded nets (128 buckets)");
  network.load_permutation_from_array(gnetwork_permData, gnetwork_permSize);
  netpack::load_packed(network, gnetworkData, gnetworkSize);
  policy.load_permutation_from_array(gpolicy_permData, gpolicy_permSize);
  netpack::load_packed(policy, gpolicyData, gpolicySize);
  nets_loaded = true;
}

// engine_mutex held
static void apply_config() {
  config_dirty = false; // cleared before reading: a "set" after the read marks it again
  const EngineConfig c = read_config();
  const bool first = !setup_done;
  load_nets();
  if (first || c.threads != active.threads)
    set_num_threads(c.threads);
  if (first || c.hash_mb != active.hash_mb)
    TT.resize_in_mb(c.hash_mb);
  if (first || c.wld != active.wld || c.db_path != active.db_path ||
      c.max_db_pieces != active.max_db_pieces || c.db_mb != active.db_mb) {
    if (c.wld) {
      // a missing database: play on without one (getmove says so on every move); the driver
      // used to end the process, which closed CheckerBoard
      tablebase.cache_size = static_cast<size_t>(c.db_mb);
      tablebase.load_table_base(c.db_path, c.max_db_pieces);
    } else {
      tablebase.close(); // database turned off in CheckerBoard
    }
  }
  // (turning the WLD database off above closes this one too)
  if (first || c.mtc != active.mtc || c.mtc_path != active.mtc_path || (c.mtc && !tablebase.aux_handle)) {
    if (c.mtc)
      tablebase.load_aux_base(c.mtc_path, 12); // as many pieces as it has
    else
      tablebase.close_aux();
  }
  TM_ENABLED = c.tm;
  if (c.book_level > 0)
    ensure_book(); // in the background, not on the clock of the first book move
  if (first)
    num_draw_scores = 0;
  active = c;
  setup_done = true;
}

static DWORD WINAPI setup_thread(LPVOID module) {
  for (;;) {
    {
      std::lock_guard<std::mutex> lock(engine_mutex); // waits while a search runs
      if (!setup_done || config_dirty)
        apply_config();
    }
    setup_running = false;
    // a "set" that came after the check above while this thread still ran: apply it too, unless
    // the "set" started a thread of its own
    if (!config_dirty || setup_running.exchange(true))
      break;
  }
  // the thread holds a reference to the DLL (CheckerBoard may unload it meanwhile, e.g. when
  // the engine is changed); it is released as the thread ends
  FreeLibraryAndExitThread(static_cast<HMODULE>(module), 0);
  return 0;
}

// the CPU has the build's instruction set (getmove reports it otherwise; the set-up runs the
// build's vector code, so it must not start either)
static bool cpu_supported() {
#if defined(__AVX512BW__)
  return __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") &&
         __builtin_cpu_supports("avx512vnni");
#elif defined(__AVXVNNI__)
  return __builtin_cpu_supports("avxvnni");
#else
  return true;
#endif
}

static void start_setup() {
  if (!cpu_supported() || setup_running.exchange(true))
    return; // a running thread applies pending settings before it ends
  HMODULE self = nullptr;
  if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
                         reinterpret_cast<LPCSTR>(&start_setup), &self)) {
    if (HANDLE h = CreateThread(nullptr, 0, setup_thread, self, 0, nullptr)) {
      CloseHandle(h);
      return;
    }
    FreeLibrary(self);
  }
  setup_running = false; // no thread: the next getmove sets the engine up itself
}

// The bench of MainEngine --bench (same positions, depth, 16 MB hash, one thread, no
// database; the same node count): checks the DLL's search against the engine's and is the
// workload of the DLLs' PGO profile run (CMakeLists.txt, Checks/dll_bench.cpp). Reads and writes
// no settings; the next move sets the engine up again from the registry.
extern "C" DH_EXPORT int dh_bench(int depth, char reply[1024]) {
  if (!cpu_supported()) {
    snprintf(reply, 1024, "the CPU lacks this build's instruction set");
    return 0;
  }
  std::lock_guard<std::mutex> lock(engine_mutex);
  load_nets();
  set_num_threads(1);
  TT.resize_in_mb(16);
  tablebase.close();
  TM_ENABLED = 0;
  static int no_stop = 0;
  glob.playnow = &no_stop;
  glob.reply = nullptr;
  std::ostringstream search_output;
  const BenchResult r = run_bench(depth > 0 ? depth : 16, ~size_t{0}, search_output);
  snprintf(reply, 1024, "bench nodes %llu time_ms %llu nps %llu", (unsigned long long)r.nodes,
           (unsigned long long)r.ms,
           (unsigned long long)(r.nodes / std::max(r.ms, 1.0) * 1000.0));
  // everything above differs from the settings: the next set-up redoes all of it
  if (setup_done) {
    active.hash_mb = 0;
    active.threads = 0;
    active.db_path = "\n";
    active.mtc_path = "\n";
  }
  config_dirty = true;
  return 1;
}

// the moves (at most `plies`) that lead from one position to another; false if there are none
static bool find_line(const Position &from, const Position &to, int plies, std::vector<Move> &line) {
  if (from == to)
    return true;
  if (plies == 0 || to.piece_count() > from.piece_count())
    return false;
  Position p = from;
  MoveListe liste;
  get_moves(p, liste);
  for (auto m : liste) {
    Position next = from;
    next.make_move(m);
    line.push_back(m);
    if (find_line(next, to, plies - 1, line))
      return true;
    line.pop_back();
  }
  return false;
}

extern "C" DH_EXPORT int getmove(int board[8][8], int color, double maxtime,
                                 char str[1024], int *playnow, int info,
                                 int moreinfo, struct CBmove *move) {
  if (!cpu_supported()) { // report instead of crashing
#if defined(__AVX512BW__)
    snprintf(str, 1024,
             "DarkHorse-avx512 needs a CPU with AVX-512 incl. VNNI (AMD Zen 4+, "
             "Intel Ice Lake+); use the vnni or avx2 engine");
#else
    snprintf(str, 1024,
             "DarkHorse-vnni needs a CPU with AVX-VNNI "
             "(Intel 12th gen+ / AMD Zen 5); use the avx2 engine");
#endif
    return 0;
  }
  // CheckerBoard's clock runs from here: the time spent before the search (waiting for a set-up
  // still in progress, applying new settings, clearing the hash table) is taken out of this
  // move's search time
  const auto entry_time = std::chrono::steady_clock::now();
  std::unique_lock<std::mutex> engine_lock(engine_mutex);
  if (!setup_done || config_dirty)
    apply_config();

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

  // Which game is this? CheckerBoard passes only a position, and sets CB_RESET_MOVES not only for a
  // new game but also after every step back or forward ("Analyze Game" goes back one move before each
  // search), so the flag alone says nothing about the hash table. The position belongs to the game of
  // the last searches if it is
  // - the engine's last move or a reply to it (a game; the engine playing both sides),
  // - the last position itself or at most two plies after it (analysis: CheckerBoard does not play
  //   the engine's move there),
  // - one of the last positions or one ply after it (moves taken back, another one played), or
  // - at most two plies before the last position (steps back, "Analyze Game").
  // Then the table is kept; it is cleared at a new game (entries of the previous game misled the
  // first move of a game in a match: 21-17 instead of 27-24 against Kingsrow).
  const bool reset = (info & CB_RESET_MOVES) != 0;
  bool same_game = false, known_line = false; // known_line: with the moves before the position
  if (!recent.empty() && !(reset && temp == Position::get_start_position())) {
    std::vector<Move> line;
    if (find_line(game_board.get_position(), temp, 1, line)) {
      known_line = true;
    } else if (find_line(search_board.get_position(), temp, 2, line)) {
      game_board = search_board;
      known_line = true;
    }
    for (auto m : line)
      game_board.play_move(m);
    line.clear();
    same_game = known_line || find_line(temp, search_board.get_position(), 2, line);
    for (size_t i = recent.size(); !same_game && i-- > 0;)
      same_game = find_line(recent[i], temp, 1, line);
  }
  // (a position further away without the flag and without more pieces is a later one of the same
  // game: moves made by the user while the engine was idle)
  if (!same_game && (reset || recent.empty() ||
                     temp.piece_count() > game_board.get_position().piece_count())) {
    TT.clear();
    recent.clear();
  } else {
    // one more than the search's own step per move, as before (at least as good as one step)
    TT.age_counter = (TT.age_counter + 1) & 63;
  }
  if (!known_line || reset) {
    game_board = Board(temp); // no moves before it (repetitions)
    num_draw_scores = 0;
    last_eval = -INFINITE; // external variable here
  }
  search_board = game_board;
  if (recent.size() >= 10)
    recent.erase(recent.begin(), recent.begin() + 2);
  recent.push_back(temp);

  // a book not loaded yet (a file chosen since the set-up): its loading time counts as used, too
  if (active.book_level > 0)
    ensure_book();

  const double used_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - entry_time)
                             .count();
  uint32_t time_to_use = static_cast<int>(
      std::max(1.0, std::round(maxtime * 1000.0 * 0.985 - used_ms)));

  Move best;
  // measuring the time it took to find the move
  auto t1 = std::chrono::high_resolution_clock::now();
  size_t max_nodes = 18446744073709551615ull;
  // auto root_moves = searchValueMultiPV(board, 1, MAX_PLY, time_to_use,
  //                                    max_nodes, false, std::cout);

  Value value = 0;
  std::optional<Move> bm;
  // the book narrows the root moves to the book moves within the level's margin of the best;
  // the engine searches them and picks (one such move: played at once). A random book move was
  // weaker (SPRT 2026-12-10: level 3, 20 ms, 11-man and 3-move ballots, -3.9 +- 3.5)
  std::vector<Move> book_moves;
  if (active.book_level > 0) {
    std::lock_guard<std::mutex> lock(cb_book_mutex); // "set bookfile" may reload it
    ensure_book_locked();
    book_moves = cb_book.candidates(game_board.get_position(), active.book_level);
    if (book_moves.size() == 1)
      bm = book_moves.front();
  }
  if (bm) {
    best = *bm;
    snprintf(str, 1024, "book move");
  } else {
    set_root_filter(book_moves.size() > 1 ? book_moves : std::vector<Move>{});
    auto root_moves = searchValueMultiPV(game_board, 1, MAX_PLY, time_to_use,
                                         max_nodes, false, std::cout);
    set_root_filter({});
    if (root_moves.empty()) { // no legal move (CheckerBoard does not ask then)
      snprintf(str, 1024, "DarkHorse: no legal move");
      return CB_LOSS;
    }
    value = root_moves.front().score;
    best = root_moves.front().move;
  }
  auto t2 = std::chrono::high_resolution_clock::now();
  auto duration = (t2 - t1);
  auto time_searched =
      std::chrono::duration_cast<std::chrono::milliseconds>(duration).count();

  game_board.play_move(best);
  Position c = game_board.get_position();
  recent.push_back(c);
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
  // CheckerBoard ends a match game on an engine's win or loss claim without checking it
  // (early adjudication). A loss is only claimed when it is exact: the database result of the
  // position after the move. A search score is no proof (a tablebase or mate score can come
  // from a line in which pruning skipped the defence), and a wrong loss claim gives a drawn
  // game away; otherwise the game is played on and CheckerBoard ends it when a side has no move.
  // Wins are claimed as before from a proven search score (tablebase / mate; heuristic evals
  // reach ~756 = MAX_EVAL + moves-left bonus and must not end games) or from the database.
  if (active.wld && !tablebase.loaded()) {
    // the database could not be opened: say it on every move (status bar and CheckerBoard's
    // match log)
    char note[1024];
    snprintf(note, sizeof note, "NO DATABASE at %s | %s", active.db_path.c_str(), str);
    snprintf(str, 1024, "%s", note);
  }
  if (active.mtc && (!tablebase.aux_handle || !tablebase.loaded())) {
    char note[1024];
    if (!tablebase.aux_handle)
      snprintf(note, sizeof note, "NO MTC/DTW DATABASE at %s | %s", active.mtc_path.c_str(), str);
    else
      snprintf(note, sizeof note, "MTC/DTW NOT USED (needs the WLD database) | %s", str);
    snprintf(str, 1024, "%s", note);
  }
  const TB_RESULT after = tablebase.probe(game_board.get_position()); // the opponent is to move
  if (after == TB_RESULT::WIN)
    return CB_LOSS;
  if (after == TB_RESULT::LOSS || (value >= TB_WIN_MAX_PLY && isEval(value)))
    return CB_WIN;
  return CB_UNKNOWN;
}

// the text after `name` in a command (paths may contain spaces), without spaces around it
static std::string rest_of_command(const char *str, const char *name) {
  const char *p = strstr(str, name);
  std::string rest = p ? p + strlen(name) : "";
  const auto first = rest.find_first_not_of(" \t\r\n");
  const auto last = rest.find_last_not_of(" \t\r\n");
  return first == std::string::npos ? "" : rest.substr(first, last - first + 1);
}

extern "C" DH_EXPORT int enginecommand(char str[256], char reply[1024]) {
  const int REPLY_MAX = 1024;
  char command[256], param1[256], param2[256];
  char *stopstring;

  command[0] = 0;
  param1[0] = 0;
  param2[0] = 0;
  sscanf(str, "%s %s %s", command, param1, param2);
  // the first command (CheckerBoard sends "name" right after it loads the DLL) starts the
  // set-up in the background
  if (!setup_done)
    start_setup();
// version from CMakeLists.txt (DARKHORSE_VERSION)
#ifndef DARKHORSE_VERSION
#define DARKHORSE_VERSION "1.2"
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
    std::lock_guard<std::mutex> lock(cb_book_mutex); // cb_book_msg
    snprintf(reply, REPLY_MAX, "Created by Robin Messemer\n%s",
             cb_book_msg.c_str());
    return 1;
  }

  // Settings go to the registry (CheckerBoard keeps no engine settings itself); the engine
  // applies them in the background as soon as no search runs, at the latest at the next move
  // (apply_config). "get" answers with the registry's value, i.e. what the next move uses.
  if (strcmp(command, "set") == 0) {
    auto changed = []() {
      config_dirty = true;
      start_setup();
    };
    if (strcmp(param1, "hashsize") == 0) {
      Registry::set_hash_size(std::max(1, (int)strtol(param2, &stopstring, 10)));
      changed();
      return 1;
    }

    // Engine -> Book in CheckerBoard: "set book N" (0..3)
    if (strcmp(param1, "book") == 0) {
      const int level = std::clamp((int)strtol(param2, &stopstring, 10), 0, 3);
      Registry::set_book_level(level);
      changed();
      if (level > 0)
        ensure_book();
      std::lock_guard<std::mutex> lock(cb_book_mutex); // cb_book_msg
      snprintf(reply, REPLY_MAX, "book level %d, %s", level, cb_book_msg.c_str());
      return 1;
    }

    // CheckerBoard's "More Options" dialog sends "set searchthreads N";
    // "threads" is kept as an alias
    if (strcmp(param1, "searchthreads") == 0 ||
        strcmp(param1, "threads") == 0) {
      const int n = std::max(1, (int)strtol(param2, &stopstring, 10));
      Registry::set_threads(n);
      changed();
      snprintf(reply, REPLY_MAX, "threads set to %d", n);
      return 1;
    }

    // time management: 1 = save time on easy moves (CheckerBoard engine
    // matches return saved time on later moves), 0 = always use maxtime
    if (strcmp(param1, "tm") == 0) {
      const int tm = (strtol(param2, &stopstring, 10) != 0) ? 1 : 0;
      Registry::set_tm(tm);
      changed();
      snprintf(reply, REPLY_MAX, "time management %s", tm ? "on" : "off");
      return 1;
    }

    if (strcmp(param1, "dbpath") == 0) {
      // the rest of the command (the path may contain spaces); "set dbpath" without a path
      // must not read past the end of the string
      const char *p = strstr(str, "dbpath") + strlen("dbpath");
      while (*p && isspace((unsigned char)*p))
        ++p;
      std::string path = p;
      while (!path.empty() && isspace((unsigned char)path.back()))
        path.pop_back();
      Registry::set_db_path(path);
      changed();
      snprintf(reply, REPLY_MAX, "dbpath set to %s", path.c_str());
      return 1;
    }
    if (strcmp(param1, "mtcpath") == 0) { // CheckerBoard's auxiliary database (MTC or DTW)
      const std::string path = rest_of_command(str, "mtcpath");
      Registry::set_mtc_path(path);
      changed();
      snprintf(reply, REPLY_MAX, "mtcpath set to %s", path.c_str());
      return 1;
    }
    if (strcmp(param1, "enable_mtc") == 0) {
      const long val = strtol(param2, &stopstring, 10);
      Registry::set_enable_mtc(val != 0);
      changed();
      snprintf(reply, REPLY_MAX, "enable_mtc set to %ld", val);
      return 1;
    }
    // CheckerBoard asks whether a folder just chosen has a database; nothing is stored
    if (strcmp(param1, "check_wld_dir") == 0 || strcmp(param1, "check_mtc_dir") == 0) {
      const bool aux = strcmp(param1, "check_mtc_dir") == 0;
      snprintf(reply, REPLY_MAX, "%s", describe_database(rest_of_command(str, param1), aux).c_str());
      return 1;
    }
    if (strcmp(param1, "bookfile") == 0) {
      // the rest of the command (the path may contain spaces, CheckerBoard may quote it);
      // an empty path means the default (DarkHorse.odb next to the DLL). Loaded at the next use.
      const char *p = strstr(str, "bookfile") + strlen("bookfile");
      while (*p && isspace((unsigned char)*p))
        ++p;
      std::string path = p;
      while (!path.empty() && isspace((unsigned char)path.back()))
        path.pop_back();
      if (path.size() >= 2 && path.front() == '"' && path.back() == '"')
        path = path.substr(1, path.size() - 2);
      Registry::set_book_file(path);
      std::lock_guard<std::mutex> lock(cb_book_mutex);
      cb_book_tried = false;
      cb_book_msg = "book not loaded yet";
      snprintf(reply, REPLY_MAX, "bookfile set to %s", book_path().c_str());
      return 1;
    }
    if (strcmp(param1, "enable_wld") == 0) {
      const long val = strtol(param2, &stopstring, 10);
      Registry::set_enable_wld(val != 0);
      changed();
      snprintf(reply, REPLY_MAX, "enable_wld set to %ld", val);
      return 1;
    }
    if (strcmp(param1, "max_dbpieces") == 0) {
      const int val = (int)strtol(param2, &stopstring, 10);
      Registry::set_max_db_pieces(val);
      changed();
      snprintf(reply, REPLY_MAX, "max_dbpieces set to %d", val);
      return 1;
    }

    if (strcmp(param1, "dbmbytes") == 0) {
      const int val = (int)strtol(param2, &stopstring, 10);
      Registry::set_db_size(val);
      changed();
      snprintf(reply, REPLY_MAX, "dbmbytes set to %d", val);
      return 1;
    }
  }
  // GETTING ENGINE INFORMATION
  if (strcmp(command, "get") == 0) {
    const EngineConfig c = read_config();

    if (strcmp(param1, "hashsize") == 0) {
      snprintf(reply, REPLY_MAX, "%d", c.hash_mb);
      return 1;
    }

    // CheckerBoard enables its search-threads box only if the engine answers
    // "get searchthreads" (and shows "get cpus" next to it)
    if (strcmp(param1, "searchthreads") == 0 ||
        strcmp(param1, "threads") == 0) {
      snprintf(reply, REPLY_MAX, "%d", c.threads);
      return 1;
    }

    if (strcmp(param1, "book") == 0) {
      snprintf(reply, REPLY_MAX, "%d", c.book_level);
      return 1;
    }

    if (strcmp(param1, "bookfile") == 0) { // the file in use (shown in More Options)
      snprintf(reply, REPLY_MAX, "%s", book_path().c_str());
      return 1;
    }

    if (strcmp(param1, "cpus") == 0) {
      snprintf(reply, REPLY_MAX, "%u",
               std::max(1u, std::thread::hardware_concurrency()));
      return 1;
    }

    if (strcmp(param1, "tm") == 0) {
      snprintf(reply, REPLY_MAX, "%d", c.tm);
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
      snprintf(reply, REPLY_MAX, "%s", c.db_path.c_str());
      return 1;
    }

    if (strcmp(param1, "enable_wld") == 0) {
      snprintf(reply, REPLY_MAX, "%d", c.wld ? 1 : 0);
      return 1;
    }

    if (strcmp(param1, "mtcpath") == 0) {
      snprintf(reply, REPLY_MAX, "%s", c.mtc_path.c_str());
      return 1;
    }

    if (strcmp(param1, "enable_mtc") == 0) {
      snprintf(reply, REPLY_MAX, "%d", c.mtc ? 1 : 0);
      return 1;
    }

    if (strcmp(param1, "max_dbpieces") == 0) {
      snprintf(reply, REPLY_MAX, "%d", c.max_db_pieces);
      return 1;
    }

    if (strcmp(param1, "dbmbytes") == 0) {
      snprintf(reply, REPLY_MAX, "%d", c.db_mb);
      return 1;
    }
  }
  strcpy(reply, "?");
  return 0;
}
