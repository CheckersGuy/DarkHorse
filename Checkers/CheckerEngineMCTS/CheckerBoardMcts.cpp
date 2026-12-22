// CheckerBoard interface of DarkHorse-MCTS (DarkHorse-MCTS-<version>.dll): getmove / enginecommand as the
// alpha-beta engine's DLL (Checkers/CheckerEngineX/CheckerBoard.cpp), with the MCTS search (Mcts.h) and the
// transformer net on an NVIDIA GPU through the engine's own CUDA kernels (TfCuda.h): at run time the DLL needs
// only the NVIDIA driver (nvcuda.dll) and, for the endgame database, egdb64.dll.
//
// Embedded: the net's weights (a NAME.dht file of export_transformer.py, DH_MCTS_EMBED_NET) and the kernels
// (PTX text, TfCuda.cpp). No NNUE nets, no alpha-beta search, no opening book.
//
// Settings: registry key HKCU\Software\DarkHorseMCTS, its own. The database settings fall back to the
// alpha-beta DLL's key (HKCU\Software\DarkHorse, read only) while they were never set for this engine, so a
// database set up for DarkHorse is used at once.
//   hashsize       memory of the search in MB (default 512): an eighth for the cache of net results, the
//                  rest for the search graph; a search stops when the graph is full
//   dbpath, enable_wld, max_dbpieces, dbmbytes    Kingsrow WLD database, as the alpha-beta DLL
//   mtcpath, enable_mtc    MTC or DTW database: won and lost positions in it are played from it without a
//                  search (Mcts::search), also by the pure policy player
//
// Without a usable GPU (no NVIDIA driver, a GPU older than the RTX 30 series, a failed self-check) the engine
// cannot search: it says why on every move and plays the first legal move.
#include "MGenerator.h"
#include "Mcts.h"
#include "MoveListe.h"
#include "PolicyNet.h"
#include "incbin.h"
#include "types.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

#ifndef DH_MCTS_VERSION
#define DH_MCTS_VERSION "0.1"
#endif
// DH_MCTS_POLICY_PLAYER (CMake -DDH_MCTS_POLICY_PLAYER=ON, DLL DarkHorse-Policy-<version>.dll): the pure policy
// player = one net evaluation per move and the move with the highest prior, no search (as the CLI engine with
// --evals 1 --policy_cache 0); its own registry key
#ifdef DH_MCTS_POLICY_PLAYER
#define DH_ENGINE_NAME "DarkHorse-Policy"
#define DH_ENGINE_KIND "pure policy player: one transformer evaluation per move, no search (NVIDIA GPU)"
constexpr uint64_t SEARCH_EVALS = 1;
#else
#define DH_ENGINE_NAME "DarkHorse-MCTS"
#define DH_ENGINE_KIND "MCTS with a transformer net on an NVIDIA GPU"
constexpr uint64_t SEARCH_EVALS = 0; // time only
#endif
#ifndef DH_MCTS_EMBED_NAME
#define DH_MCTS_EMBED_NAME "net"
#endif

// the net's weights, embedded (the file is chosen in CMakeLists.txt: DH_MCTS_NET)
INCBIN(dh_mcts_weights, DH_MCTS_EMBED_NET);
#ifdef DH_MCTS_EMBED_Q8
// the int8 operands of the four big products per block (NAME.q8 of export_q8.py; CMake: DH_MCTS_Q8)
INCBIN(dh_mcts_q8, DH_MCTS_EMBED_Q8);
#endif

#define CB_WHITE 1
#define CB_BLACK 2
#define CB_MAN 4
#define CB_KING 8
#define CB_FREE 0

#define CB_DRAW 0
#define CB_WIN 1
#define CB_LOSS 2
#define CB_UNKNOWN 3

#define GT_ENGLISH 21

/* getmove() 'info' argument bit definitions. */
#define CB_RESET_MOVES 1
#define CB_EXACT_TIME 2

struct coor {
  int x;
  int y;
};

struct CBmove {
  int jumps;
  int newpiece;
  int oldpiece;
  struct coor from, to;
  struct coor path[12]; // intermediate squares to jump to
  struct coor del[12];  // squares where men are removed
  int delpiece[12];     // piece type which is removed
};

// only the functions CheckerBoard calls are exported
#define DH_EXPORT __declspec(dllexport)

extern "C" DH_EXPORT int getmove(int board[8][8], int color, double maxtime, char str[1024], int *playnow,
                                 int info, int moreinfo, struct CBmove *move);
extern "C" DH_EXPORT int enginecommand(char command[256], char reply[1024]);

namespace {

// --- registry ---------------------------------------------------------------------------------------------
#ifdef DH_MCTS_POLICY_PLAYER
constexpr const char *OWN_KEY = "Software\\DarkHorsePolicy";
#else
constexpr const char *OWN_KEY = "Software\\DarkHorseMCTS";
#endif
constexpr const char *AB_KEY = "Software\\DarkHorse"; // the alpha-beta DLL's settings: read only

#ifdef DH_TEST_REGISTRY
// Test builds only: settings written by "set" commands stay in memory and never reach the registry; reads
// fall back to the registry. The export lets a test driver check that it talks to such a build before it
// sends "set" commands.
std::mutex test_mutex;
std::map<std::string, int> test_ints;
std::map<std::string, std::string> test_strings;
#endif

bool reg_read_int(const char *key, const char *name, int *value) {
  HKEY h;
  if (RegOpenKeyExA(HKEY_CURRENT_USER, key, 0, KEY_READ, &h))
    return false;
  DWORD type = REG_DWORD, size = sizeof(DWORD), data = 0;
  const LONG stat = RegQueryValueExA(h, name, nullptr, &type, reinterpret_cast<LPBYTE>(&data), &size);
  RegCloseKey(h);
  if (stat || type != REG_DWORD)
    return false;
  *value = static_cast<int>(data);
  return true;
}

bool reg_read_string(const char *key, const char *name, std::string *value) {
  HKEY h;
  if (RegOpenKeyExA(HKEY_CURRENT_USER, key, 0, KEY_READ, &h))
    return false;
  char data[1024] = {0};
  DWORD type = REG_SZ, size = sizeof(data) - 1;
  const LONG stat = RegQueryValueExA(h, name, nullptr, &type, reinterpret_cast<LPBYTE>(data), &size);
  RegCloseKey(h);
  if (stat || type != REG_SZ)
    return false;
  *value = data;
  return true;
}

bool own_int(const char *name, int *value) {
#ifdef DH_TEST_REGISTRY
  {
    std::lock_guard<std::mutex> lock(test_mutex);
    if (const auto it = test_ints.find(name); it != test_ints.end()) {
      *value = it->second;
      return true;
    }
  }
#endif
  return reg_read_int(OWN_KEY, name, value);
}

bool own_string(const char *name, std::string *value) {
#ifdef DH_TEST_REGISTRY
  {
    std::lock_guard<std::mutex> lock(test_mutex);
    if (const auto it = test_strings.find(name); it != test_strings.end()) {
      *value = it->second;
      return true;
    }
  }
#endif
  return reg_read_string(OWN_KEY, name, value);
}

void set_int(const char *name, int value) {
#ifdef DH_TEST_REGISTRY
  std::lock_guard<std::mutex> lock(test_mutex);
  test_ints[name] = value;
#else
  HKEY h;
  DWORD result;
  if (RegCreateKeyExA(HKEY_CURRENT_USER, OWN_KEY, 0, nullptr, 0, KEY_WRITE, nullptr, &h, &result))
    return;
  const DWORD data = static_cast<DWORD>(value);
  RegSetValueExA(h, name, 0, REG_DWORD, reinterpret_cast<const BYTE *>(&data), sizeof(DWORD));
  RegCloseKey(h);
#endif
}

void set_string(const char *name, const std::string &value) {
#ifdef DH_TEST_REGISTRY
  std::lock_guard<std::mutex> lock(test_mutex);
  test_strings[name] = value;
#else
  HKEY h;
  DWORD result;
  if (RegCreateKeyExA(HKEY_CURRENT_USER, OWN_KEY, 0, nullptr, 0, KEY_WRITE, nullptr, &h, &result))
    return;
  RegSetValueExA(h, name, 0, REG_SZ, reinterpret_cast<const BYTE *>(value.c_str()),
                 static_cast<DWORD>(value.size() + 1));
  RegCloseKey(h);
#endif
}

// --- settings ---------------------------------------------------------------------------------------------
struct Config {
  int hash_mb = 512, max_db_pieces = 6, db_mb = 256;
  bool wld = false, mtc = false; // mtc: CheckerBoard's auxiliary database, MTC or DTW
  std::string db_path, mtc_path;
};

Config read_config() {
  Config c;
  int v;
  if (own_int("hash_mb", &v))
    c.hash_mb = v;
  c.hash_mb = std::clamp(c.hash_mb, 64, 1 << 20);
  if (own_int("enable_wld", &v) || reg_read_int(AB_KEY, "DarkHorse_enable_wld", &v))
    c.wld = v != 0;
  if (own_int("max_db_pieces", &v) || reg_read_int(AB_KEY, "DarkHorse_max_db_pieces", &v))
    c.max_db_pieces = v;
  if (own_int("db_mb", &v) || reg_read_int(AB_KEY, "DarkHorse_db_size", &v))
    c.db_mb = v;
  if (!own_string("db_path", &c.db_path))
    reg_read_string(AB_KEY, "DarkHorse_db_path", &c.db_path);
  if (own_int("enable_mtc", &v) || reg_read_int(AB_KEY, "DarkHorse_enable_mtc", &v))
    c.mtc = v != 0;
  if (!own_string("mtc_path", &c.mtc_path))
    reg_read_string(AB_KEY, "DarkHorse_mtc_path", &c.mtc_path);
  return c;
}

// --- the engine -------------------------------------------------------------------------------------------
// CheckerBoard calls enginecommand("name") right after it loads the DLL, getmove on a search thread (it times
// only the getmove call), and enginecommand from its GUI and match threads, also while getmove runs. The
// engine is set up by apply_config() under engine_mutex, which getmove holds while it runs:
//  - the first enginecommand starts the set-up in a background thread (weights to the GPU, kernels compiled
//    by the driver, self-check, database: a few seconds), so the first move does not pay for it;
//  - "set" commands write the registry and start a background thread that applies the change as soon as no
//    search runs; getmove applies whatever is still pending itself.
// The engine object is never destroyed: unloading the DLL makes no GPU driver calls (CheckerBoard unloads an
// engine from a window message; the driver frees the GPU memory when the process ends).
struct Engine {
  PolicyNet net;
  std::unique_ptr<Mcts> mcts; // null: no usable GPU
  std::string net_text;       // the net and the GPU, or why there is none
};

std::mutex engine_mutex;                // held by getmove and by apply_config
std::atomic<bool> config_dirty{true};   // the registry has settings not applied yet
std::atomic<bool> setup_done{false};    // apply_config ran at least once
std::atomic<bool> setup_running{false}; // a background set-up thread exists
Engine *engine = nullptr;               // under engine_mutex
Config active;                          // the applied settings, under engine_mutex
std::mutex text_mutex;                  // about_text: read by enginecommand while a search runs
std::string about_text = "set-up not finished";

// engine_mutex held
void load_engine() {
  engine = new Engine;
  PolicyNetOptions o;
  o.file = "embedded net " DH_MCTS_EMBED_NAME;
  o.backend = "own";
  o.weights = gdh_mcts_weightsData;
  o.weights_size = gdh_mcts_weightsSize;
#ifdef DH_MCTS_EMBED_Q8
  o.q8 = true; // ~1.19x the evaluations at batch 16 (3060 Ti); play equal to fp16 at equal evaluations
  o.q8_data = gdh_mcts_q8Data;
  o.q8_size = gdh_mcts_q8Size;
#endif
  o.max_batch = MctsParams().batch + BATCH_HEADROOM;
  o.check_tokens = mcts_check_positions(256);
  std::string error;
  bool ok = false;
  try {
    ok = engine->net.load(o, &error);
    if (ok && !engine->net.has_value_head()) {
      ok = false;
      error = "the embedded net has no value head";
    }
  } catch (const std::exception &e) {
    error = e.what();
  }
  if (ok) {
    engine->mcts = std::make_unique<Mcts>(engine->net);
    engine->mcts->new_game(Position::get_start_position());
    engine->net_text = engine->net.description();
  } else {
    engine->net_text = "NO GPU SEARCH: " + error;
  }
  std::lock_guard<std::mutex> lock(text_mutex);
  about_text = engine->net_text;
}

// engine_mutex held
void apply_config() {
  config_dirty = false; // cleared before reading: a "set" after the read marks it again
  const Config c = read_config();
  const bool first = !setup_done;
  if (first)
    load_engine();
  if (first || c.wld != active.wld || c.db_path != active.db_path || c.max_db_pieces != active.max_db_pieces ||
      c.db_mb != active.db_mb) {
    if (c.wld) {
      // a missing database: play on without one (getmove says so on every move)
      tablebase.cache_size = static_cast<uint64_t>(std::max(1, c.db_mb));
      tablebase.load_table_base(c.db_path, c.max_db_pieces);
    } else {
      tablebase.close();
    }
    // the graph may hold values that were (not) database results: a new game drops it
    if (!first && engine->mcts)
      engine->mcts->new_game(engine->mcts->position());
  }
  // (turning the WLD database off above closes this one too)
  if (first || c.mtc != active.mtc || c.mtc_path != active.mtc_path || (c.mtc && !tablebase.aux_handle)) {
    if (c.mtc)
      tablebase.load_aux_base(c.mtc_path, 12); // as many pieces as it has
    else
      tablebase.close_aux();
  }
  if (engine->mcts && (first || c.hash_mb != active.hash_mb)) {
    const int cache_mb = std::max(8, c.hash_mb / 8);
    // the policy player keeps no cache: a cached root would let its one evaluation go to a child
    engine->mcts->set_policy_cache(SEARCH_EVALS == 1 ? 0 : cache_mb);
    // ~400 bytes per node: the node, its moves, its slot in the position table, and room for the storage
    // to grow
    engine->mcts->params.max_nodes = static_cast<uint64_t>(c.hash_mb - cache_mb) * 1024 * 1024 / 400;
  }
  active = c;
  setup_done = true;
}

DWORD WINAPI setup_thread(LPVOID module) {
  for (;;) {
    {
      std::lock_guard<std::mutex> lock(engine_mutex); // waits while a search runs
      if (!setup_done || config_dirty)
        apply_config();
    }
    setup_running = false;
    // a "set" that came after the check above while this thread still ran: apply it too, unless the "set"
    // started a thread of its own
    if (!config_dirty || setup_running.exchange(true))
      break;
  }
  // the thread holds a reference to the DLL (CheckerBoard may unload it meanwhile); released as it ends
  FreeLibraryAndExitThread(static_cast<HMODULE>(module), 0);
  return 0;
}

void start_setup() {
  if (setup_running.exchange(true))
    return; // a running thread applies pending settings before it ends
  HMODULE self = nullptr;
  if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, reinterpret_cast<LPCSTR>(&start_setup), &self)) {
    if (HANDLE h = CreateThread(nullptr, 0, setup_thread, self, 0, nullptr)) {
      CloseHandle(h);
      return;
    }
    FreeLibrary(self);
  }
  setup_running = false; // no thread: the next getmove sets the engine up itself
}

// --- board ------------------------------------------------------------------------------------------------
// bit square i (0..31, = checkers square i + 1) -> CheckerBoard's board[col][row]
void square_coords(int i, int *col, int *row) {
  const int r = i / 4;
  const int cb_index = (r & 1) == 0 ? 2 * i + 1 : 2 * i;
  *row = cb_index / 8;
  *col = 7 - cb_index % 8;
}

Position position_from_board(int board[8][8], int color) {
  Position p;
  for (int i = 0; i < 32; ++i) {
    int col, row;
    square_coords(i, &col, &row);
    const int square = board[col][row];
    const uint32_t mask = 1u << i;
    if (square == (CB_BLACK | CB_KING)) {
      p.BP |= mask;
      p.K |= mask;
    } else if (square == (CB_WHITE | CB_KING)) {
      p.WP |= mask;
      p.K |= mask;
    } else if (square == (CB_BLACK | CB_MAN)) {
      p.BP |= mask;
    } else if (square == (CB_WHITE | CB_MAN)) {
      p.WP |= mask;
    }
  }
  p.color = color == CB_BLACK ? BLACK : WHITE;
  return p;
}

void board_from_position(const Position &p, int board[8][8]) {
  for (int i = 0; i < 32; ++i) {
    int col, row;
    square_coords(i, &col, &row);
    const uint32_t mask = 1u << i;
    if (p.BP & p.K & mask)
      board[col][row] = CB_BLACK | CB_KING;
    else if (p.WP & p.K & mask)
      board[col][row] = CB_WHITE | CB_KING;
    else if (p.BP & mask)
      board[col][row] = CB_BLACK | CB_MAN;
    else if (p.WP & mask)
      board[col][row] = CB_WHITE | CB_MAN;
    else
      board[col][row] = CB_FREE;
  }
}

std::string move_text(const Move &m) {
  return std::to_string(m.get_from_index() + 1) + (m.is_capture() ? "x" : "-") + std::to_string(m.get_to_index() + 1);
}

std::string compact(uint64_t n) {
  char b[32];
  if (n < 10000)
    std::snprintf(b, sizeof b, "%llu", static_cast<unsigned long long>(n));
  else if (n < 10000000)
    std::snprintf(b, sizeof b, "%.*fk", n < 100000 ? 1 : 0, n / 1e3);
  else
    std::snprintf(b, sizeof b, "%.*fM", n < 100000000 ? 2 : 1, n / 1e6);
  return b;
}

// the status line CheckerBoard shows while and after the search
void status_line(char str[1024], const MctsResult &r, const std::string &note) {
  std::string pv;
  for (const Move &m : r.pv) {
    if (pv.size() > 600)
      break;
    pv += " " + move_text(m);
  }
  if (!r.db_text.empty()) {
    std::snprintf(str, 1024, "%s%s  pv%s", note.c_str(), r.db_text.c_str(), pv.c_str());
    return;
  }
  const char *proof = r.root_lo != r.root_hi ? "" : r.root_lo > 0 ? " (proven win)" : r.root_lo < 0 ? " (proven loss)" : " (proven draw)";
  std::snprintf(str, 1024, "%s%sscore %d%s  q %+.3f  depth %.1f/%d  %.1f s  evals %s (%s/s)  nodes %s  pv%s", note.c_str(),
                r.forced ? "forced move | " : "", r.score, proof, r.q, r.depth, r.seldepth, r.seconds,
                compact(r.evals).c_str(),
                compact(static_cast<uint64_t>(r.seconds > 0 ? r.evals / r.seconds : 0)).c_str(),
                compact(r.nodes).c_str(), pv.c_str());
}

// the text after `name` in a command (paths may contain spaces), without spaces around it
std::string rest_of_command(const char *str, const char *name) {
  const char *p = std::strstr(str, name);
  const std::string rest = p ? p + std::strlen(name) : "";
  const auto first = rest.find_first_not_of(" \t\r\n");
  const auto last = rest.find_last_not_of(" \t\r\n");
  return first == std::string::npos ? "" : rest.substr(first, last - first + 1);
}

int getmove_locked(int board[8][8], int color, double maxtime, char str[1024], int *playnow, int info,
                   std::chrono::steady_clock::time_point entry_time) {
  if (!setup_done || config_dirty)
    apply_config();

  const Position now = position_from_board(board, color);
  // a database that should be there and is not: said on every move (status bar and CheckerBoard's match log)
  std::string note;
  if (active.wld && !tablebase.loaded())
    note = "NO DATABASE at " + active.db_path + " | ";
  if (active.mtc && !tablebase.aux_handle)
    note += "NO MTC/DTW DATABASE at " + active.mtc_path + " | ";
  else if (active.mtc && !tablebase.loaded())
    note += "MTC/DTW NOT USED (needs the WLD database) | ";

  if (!engine->mcts) { // no usable GPU: no search
    MoveListe liste;
    Position tmp = now;
    get_moves(tmp, liste);
    if (liste.length() == 0) {
      std::snprintf(str, 1024, DH_ENGINE_NAME ": no legal move");
      return CB_LOSS;
    }
    Position after = now;
    after.make_move(liste[0]);
    board_from_position(after, board);
    std::snprintf(str, 1024, DH_ENGINE_NAME " %s (first legal move played)", engine->net_text.c_str());
    return CB_UNKNOWN;
  }

  // the game: the opponent's move leads from the engine's last position to this one (the search graph and
  // the positions that can repeat are kept); anything else is a new game
  Mcts &mcts = *engine->mcts;
  if (info & CB_RESET_MOVES)
    mcts.new_game(Position::get_start_position());
  {
    const Position before = mcts.position();
    const std::optional<Move> played = Position::get_move(before, now);
    if (now.piece_count() > before.piece_count() || !played)
      mcts.new_game(now);
    else
      mcts.play(*played);
  }

  // CheckerBoard's clock runs from the call: what the set-up took comes off this move's search time
  const double used_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - entry_time).count();
  // (capped: CheckerBoard's "infinite" level is maxtime 8,600,000 s, 8.5e9 ms, which does not fit an int; the
  // overflow gave a negative time and analysis stopped after the first GPU call. INT_MAX ms = 24.8 days)
  const double want_ms = std::max(1.0, std::round(maxtime * 1000.0 * 0.985 - used_ms));
  const int time_ms = want_ms >= static_cast<double>(INT_MAX) ? INT_MAX : static_cast<int>(want_ms);
  mcts.params.stop = playnow;
  MctsResult r;
  try {
    r = mcts.search(time_ms, SEARCH_EVALS, [&](const MctsResult &p) { status_line(str, p, note); });
  } catch (const std::exception &e) {
    // the GPU failed during the search (driver reset, device lost): no search from now on
    engine->net_text = std::string("NO GPU SEARCH: ") + e.what();
    {
      std::lock_guard<std::mutex> lock(text_mutex);
      about_text = engine->net_text;
    }
    engine->mcts.reset();
    MoveListe liste;
    Position tmp = now;
    get_moves(tmp, liste);
    if (liste.length() == 0) {
      std::snprintf(str, 1024, DH_ENGINE_NAME ": no legal move");
      return CB_LOSS;
    }
    Position after = now;
    after.make_move(liste[0]);
    board_from_position(after, board);
    std::snprintf(str, 1024, DH_ENGINE_NAME " %s (first legal move played)", engine->net_text.c_str());
    return CB_UNKNOWN;
  }
  mcts.params.stop = nullptr;
  if (r.best.is_empty()) { // no legal move (CheckerBoard does not ask then)
    std::snprintf(str, 1024, DH_ENGINE_NAME ": no legal move");
    return CB_LOSS;
  }
  // a search that ended because the search memory (hashsize) was full, e.g. a long analysis: said in the
  // status line that stays after the search (otherwise it looks like the engine just stopped)
  const uint64_t max_nodes = mcts.params.max_nodes;
  const bool stopped = playnow && *static_cast<const volatile int *>(playnow);
  if (max_nodes && r.nodes + 1 >= max_nodes && !stopped && r.seconds * 1000.0 < 0.9 * time_ms)
    note += "search memory full (raise the hash size) | ";
  mcts.play(r.best);
  board_from_position(mcts.position(), board);
  status_line(str, r, note);

  // CheckerBoard ends a match game on an engine's win or loss claim without checking it. A loss is claimed
  // only from the database result of the position after the move; a win from that or from a proven root
  // (the solver's proofs end in "no move" and database positions: exact).
  const TB_RESULT after = tablebase.probe(mcts.position()); // the opponent is to move
  if (after == TB_RESULT::WIN || (!r.db_text.empty() && r.root_hi == -1))
    return CB_LOSS;
  if (after == TB_RESULT::LOSS || (r.root_lo == 1 && r.root_hi == 1))
    return CB_WIN;
  return CB_UNKNOWN;
}

} // namespace

#ifdef DH_TEST_REGISTRY
extern "C" DH_EXPORT int dh_test_registry() { return 1; }
#endif

extern "C" DH_EXPORT int getmove(int board[8][8], int color, double maxtime, char str[1024], int *playnow, int info,
                                 int moreinfo, struct CBmove *move) {
  (void)moreinfo;
  (void)move;
  const auto entry_time = std::chrono::steady_clock::now();
  // the set-up (first call: GPU, the net's self-check, database) holds engine_mutex for a few seconds: say so,
  // CheckerBoard shows this buffer while getmove runs
  if (!setup_done)
    std::snprintf(str, 1024, DH_ENGINE_NAME ": setting up (GPU, net check, database) ...");
  std::lock_guard<std::mutex> lock(engine_mutex);
  try {
    return getmove_locked(board, color, maxtime, str, playnow, info, entry_time);
  } catch (const std::exception &e) {
    std::snprintf(str, 1024, DH_ENGINE_NAME ": %s", e.what());
  } catch (...) {
    std::snprintf(str, 1024, DH_ENGINE_NAME ": unknown error");
  }
  return CB_UNKNOWN;
}

extern "C" DH_EXPORT int enginecommand(char str[256], char reply[1024]) {
  const int REPLY_MAX = 1024;
  char command[256], param1[256], param2[256];
  command[0] = param1[0] = param2[0] = 0;
  std::sscanf(str, "%255s %255s %255s", command, param1, param2);
  // the first command (CheckerBoard sends "name" right after it loads the DLL) starts the set-up
  if (!setup_done)
    start_setup();

  if (std::strcmp(command, "name") == 0) {
    std::snprintf(reply, REPLY_MAX, DH_ENGINE_NAME " v" DH_MCTS_VERSION);
    return 1;
  }
  if (std::strcmp(command, "about") == 0) {
    std::lock_guard<std::mutex> lock(text_mutex);
    std::snprintf(reply, REPLY_MAX,
                  DH_ENGINE_NAME " v" DH_MCTS_VERSION " (research engine)\n" DH_ENGINE_KIND "\n"
                  "Created by Robin Messemer\n%s",
                  about_text.c_str());
    return 1;
  }

  // Settings go to the registry; the engine applies them in the background as soon as no search runs, at
  // the latest at the next move. "get" answers with the registry's value, i.e. what the next move uses.
  if (std::strcmp(command, "set") == 0) {
    auto changed = []() {
      config_dirty = true;
      start_setup();
    };
    if (std::strcmp(param1, "hashsize") == 0) {
      const int mb = std::clamp(static_cast<int>(std::strtol(param2, nullptr, 10)), 64, 1 << 20);
      set_int("hash_mb", mb);
      changed();
      std::snprintf(reply, REPLY_MAX, "search memory set to %d MB", mb);
      return 1;
    }
    if (std::strcmp(param1, "dbpath") == 0) {
      const std::string path = rest_of_command(str, "dbpath");
      set_string("db_path", path);
      changed();
      std::snprintf(reply, REPLY_MAX, "dbpath set to %s", path.c_str());
      return 1;
    }
    if (std::strcmp(param1, "mtcpath") == 0) {
      const std::string path = rest_of_command(str, "mtcpath");
      set_string("mtc_path", path);
      changed();
      std::snprintf(reply, REPLY_MAX, "mtcpath set to %s", path.c_str());
      return 1;
    }
    if (std::strcmp(param1, "enable_mtc") == 0) {
      const long val = std::strtol(param2, nullptr, 10);
      set_int("enable_mtc", val != 0);
      changed();
      std::snprintf(reply, REPLY_MAX, "enable_mtc set to %ld", val);
      return 1;
    }
    // CheckerBoard asks whether a folder just chosen has a database; nothing is stored
    if (std::strcmp(param1, "check_wld_dir") == 0 || std::strcmp(param1, "check_mtc_dir") == 0) {
      const bool aux = std::strcmp(param1, "check_mtc_dir") == 0;
      std::snprintf(reply, REPLY_MAX, "%s", describe_database(rest_of_command(str, param1), aux).c_str());
      return 1;
    }
    if (std::strcmp(param1, "enable_wld") == 0) {
      const long val = std::strtol(param2, nullptr, 10);
      set_int("enable_wld", val != 0);
      changed();
      std::snprintf(reply, REPLY_MAX, "enable_wld set to %ld", val);
      return 1;
    }
    if (std::strcmp(param1, "max_dbpieces") == 0) {
      const int val = static_cast<int>(std::strtol(param2, nullptr, 10));
      set_int("max_db_pieces", val);
      changed();
      std::snprintf(reply, REPLY_MAX, "max_dbpieces set to %d", val);
      return 1;
    }
    if (std::strcmp(param1, "dbmbytes") == 0) {
      const int val = static_cast<int>(std::strtol(param2, nullptr, 10));
      set_int("db_mb", val);
      changed();
      std::snprintf(reply, REPLY_MAX, "dbmbytes set to %d", val);
      return 1;
    }
    if (std::strcmp(param1, "book") == 0) { // Engine -> Book in CheckerBoard: this engine has no book
      std::snprintf(reply, REPLY_MAX, "no opening book");
      return 1;
    }
  }
  if (std::strcmp(command, "get") == 0) {
    const Config c = read_config();
    if (std::strcmp(param1, "hashsize") == 0) {
      std::snprintf(reply, REPLY_MAX, "%d", c.hash_mb);
      return 1;
    }
    if (std::strcmp(param1, "book") == 0) {
      std::snprintf(reply, REPLY_MAX, "0");
      return 1;
    }
    if (std::strcmp(param1, "protocolversion") == 0) {
      std::snprintf(reply, REPLY_MAX, "2");
      return 1;
    }
    if (std::strcmp(param1, "gametype") == 0) {
      std::snprintf(reply, REPLY_MAX, "%d", GT_ENGLISH);
      return 1;
    }
    if (std::strcmp(param1, "dbpath") == 0) {
      std::snprintf(reply, REPLY_MAX, "%s", c.db_path.c_str());
      return 1;
    }
    if (std::strcmp(param1, "mtcpath") == 0) {
      std::snprintf(reply, REPLY_MAX, "%s", c.mtc_path.c_str());
      return 1;
    }
    if (std::strcmp(param1, "enable_mtc") == 0) {
      std::snprintf(reply, REPLY_MAX, "%d", c.mtc ? 1 : 0);
      return 1;
    }
    if (std::strcmp(param1, "enable_wld") == 0) {
      std::snprintf(reply, REPLY_MAX, "%d", c.wld ? 1 : 0);
      return 1;
    }
    if (std::strcmp(param1, "max_dbpieces") == 0) {
      std::snprintf(reply, REPLY_MAX, "%d", c.max_db_pieces);
      return 1;
    }
    if (std::strcmp(param1, "dbmbytes") == 0) {
      std::snprintf(reply, REPLY_MAX, "%d", c.db_mb);
      return 1;
    }
  }
  std::strcpy(reply, "?");
  return 0;
}
