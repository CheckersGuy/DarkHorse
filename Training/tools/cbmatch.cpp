// cbmatch: engine matches between CheckerBoard engine DLLs, many games in parallel (Windows, 64 bit).
//
//   g++ -O2 -std=c++20 -static -o cbmatch.exe cbmatch.cpp
//   cbmatch ENGINE1.dll ENGINE2.dll --ballots FILE.pdn --out DIR [options]        (cbmatch without arguments: help)
//
// The rules, the clock and the calls to the engines are those of CheckerBoard's engine match (CheckerBoard.c, utility.c):
// - engine 1 plays Black in the first game of a ballot, White in the second
// - each move adds the time per move to the clock of the side to move, the engine gets max(0.4 t, clock) or, with time
//   saved, t + (clock - t) / 2.5; the clocks start at 0 in every game
// - a game ends when the side to move has no move, by threefold repetition, after 80 plies without a capture or a man's
//   move, when an engine claims a draw, with early adjudication (default) when an engine claims a win or a loss (that is
//   how engines report a database result), or as unknown ("?") after 200 moves (300 without early adjudication)
// - before each search the engine gets "set gamehist ..." and, for its first move of a game, the reset flag
//
// One main program, one worker process per parallel game (an engine DLL holds one game). The main program hands out the
// ballots in order from one atomic counter; a worker plays both games of a ballot. A finished game is written at once;
// the same command continues an interrupted match. A worker that crashes or hangs is replaced and its game repeated.
//
// The engines keep their settings in HKEY_CURRENT_USER. A worker works on a private copy of them (a registry hive in a
// temporary file), so --dbcache, --hash, --set1 ... never change the settings used in CheckerBoard.
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#define PSAPI_VERSION 2
#include <windows.h>
#include <psapi.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
using namespace std;
namespace fs = std::filesystem;

enum { WHITE = 1, BLACK = 2, MAN = 4, KING = 8 };
enum { R_DRAW = 0, R_WIN = 1, R_LOSS = 2, R_UNKNOWN = 3 };
typedef int(WINAPI *GETMOVE)(int[8][8], int, double, char *, int *, int, int, void *);
typedef int(WINAPI *COMMAND)(const char *, char *);

// ---------------------------------------------------------------- board (squares 1..32, [x][y] as in CheckerBoard)
struct Board {
  int b[8][8] = {};
  bool operator==(const Board &o) const { return !memcmp(b, o.b, sizeof b); }
};
static int square(int x, int y) { return 4 * (y + 1) - x / 2; }
static int ycoord(int n) { return (n - 1) / 4; }
static int xcoord(int n) { return 2 * (4 * (ycoord(n) + 1) - n) + (ycoord(n) & 1); }
struct Move {
  vector<int> path; // squares, start to end
  bool capture = false, conversion = false;
  Board after;
};
static void captures(const Board &b, int x, int y, int piece, vector<int> &path, vector<Move> &out) {
  bool more = false;
  const int color = piece & 3, last = color == BLACK ? 7 : 0;
  for (int dy : {-1, 1}) {
    if (!(piece & KING) && dy != (color == BLACK ? 1 : -1)) continue;
    for (int dx : {-1, 1}) {
      const int tx = x + 2 * dx, ty = y + 2 * dy;
      if (tx < 0 || tx > 7 || ty < 0 || ty > 7 || b.b[tx][ty] || (b.b[x + dx][y + dy] & 3) != 3 - color) continue;
      more = true;
      Board n = b;
      n.b[x][y] = n.b[x + dx][y + dy] = 0;
      const bool crown = (piece & MAN) && ty == last;
      n.b[tx][ty] = crown ? color | KING : piece;
      path.push_back(square(tx, ty));
      if (crown) out.push_back({path, true, true, n});
      else captures(n, tx, ty, piece, path, out);
      path.pop_back();
    }
  }
  if (!more && path.size() > 1) out.push_back({path, true, true, b});
}
static vector<Move> legal_moves(const Board &b, int color) {
  vector<Move> out;
  for (int n = 1; n <= 32; ++n) {
    const int x = xcoord(n), y = ycoord(n);
    if ((b.b[x][y] & 3) != color) continue;
    vector<int> path{n};
    captures(b, x, y, b.b[x][y], path, out);
  }
  if (!out.empty()) return out;
  for (int n = 1; n <= 32; ++n) {
    const int x = xcoord(n), y = ycoord(n), piece = b.b[x][y];
    if ((piece & 3) != color) continue;
    for (int dy : {-1, 1}) {
      if (!(piece & KING) && dy != (color == BLACK ? 1 : -1)) continue;
      for (int dx : {-1, 1}) {
        const int tx = x + dx, ty = y + dy;
        if (tx < 0 || tx > 7 || ty < 0 || ty > 7 || b.b[tx][ty]) continue;
        Move m{{n, square(tx, ty)}, false, bool(piece & MAN), b};
        m.after.b[x][y] = 0;
        m.after.b[tx][ty] = (piece & MAN) && ty == (color == BLACK ? 7 : 0) ? color | KING : piece;
        out.push_back(m);
      }
    }
  }
  return out;
}
static string notation(const Move &m, const vector<Move> &all) {
  if (!m.capture) return to_string(m.path[0]) + "-" + to_string(m.path.back());
  int same = 0;
  for (const auto &o : all) same += o.path[0] == m.path[0] && o.path.back() == m.path.back() && !(o.after == m.after);
  if (!same) return to_string(m.path[0]) + "x" + to_string(m.path.back());
  string s;
  for (int n : m.path) s += (s.empty() ? "" : "x") + to_string(n);
  return s;
}
static string to_fen(const Board &b, int color) {
  string s = color == BLACK ? "B" : "W";
  for (int c : {WHITE, BLACK}) {
    s += c == WHITE ? ":W" : ":B";
    bool first = true;
    for (int n = 1; n <= 32; ++n)
      if (const int p = b.b[xcoord(n)][ycoord(n)]; (p & 3) == c) {
        s += string(first ? "" : ",") + (p & KING ? "K" : "") + to_string(n);
        first = false;
      }
  }
  return s;
}
static bool from_fen(const string &f, Board &b, int &color) {
  b = {};
  if (f.empty() || (f[0] != 'B' && f[0] != 'W')) return false;
  color = f[0] == 'B' ? BLACK : WHITE;
  int side = 0, pieces = 0;
  for (size_t i = 1; i < f.size();) {
    if (f[i] == ':') { side = i + 1 < f.size() ? (f[i + 1] == 'W' ? WHITE : f[i + 1] == 'B' ? BLACK : 0) : 0; i += 2; if (!side) return false; continue; }
    if (f[i] == ',' || f[i] == ' ' || f[i] == '.') { ++i; continue; }
    const bool king = f[i] == 'K';
    i += king;
    int n = 0;
    while (i < f.size() && isdigit((unsigned char)f[i])) n = 10 * n + f[i++] - '0';
    if (n < 1 || n > 32 || !side || b.b[xcoord(n)][ycoord(n)]) return false;
    b.b[xcoord(n)][ycoord(n)] = side | (king ? KING : MAN);
    ++pieces;
  }
  return pieces > 0;
}
static Board start_board() {
  Board b;
  for (int n = 1; n <= 32; ++n) b.b[xcoord(n)][ycoord(n)] = n <= 12 ? BLACK | MAN : n >= 21 ? WHITE | MAN : 0;
  return b;
}

// ---------------------------------------------------------------- ballots: PDN games, the last position of each
struct Ballot { string fen, event; };
static string tag(const string &g, const string &name) {
  const size_t p = g.find("[" + name + " \"");
  if (p == string::npos) return "";
  const size_t a = p + name.size() + 3, e = g.find('"', a);
  return e == string::npos ? "" : g.substr(a, e - a);
}
static vector<Ballot> read_ballots(const string &file) {
  ifstream in(file, ios::binary);
  if (!in) throw runtime_error("cannot open the ballot file " + file);
  stringstream ss; ss << in.rdbuf();
  string s = ss.str();
  s.erase(remove(s.begin(), s.end(), '\r'), s.end());
  vector<Ballot> out;
  string game, line; bool body = false;
  auto finish = [&]() {
    if (game.find_first_not_of(" \n\t") == string::npos) { game.clear(); return; }
    Board b = start_board(); int color = BLACK;
    const string fen = tag(game, "FEN"), where = "ballot " + to_string(out.size() + 1);
    if (!fen.empty() && !from_fen(fen, b, color)) throw runtime_error(where + ": bad FEN " + fen);
    string moves; int depth = 0; // text outside of [tags] and {comments}
    for (char c : game) { if (c == '[' || c == '{' || c == '(') ++depth; else if (c == ']' || c == '}' || c == ')') { --depth; moves += ' '; } else if (!depth) moves += c; }
    stringstream ms(moves); string t;
    while (ms >> t) {
      if (const size_t d = t.find('.'); d != string::npos) t = t.substr(d + 1);
      if (t.empty() || t == "*" || t == "1-0" || t == "0-1" || t == "1/2-1/2") continue;
      vector<int> sq; int n = 0; bool ok = true;
      for (char c : t + "-") { if (isdigit((unsigned char)c)) n = 10 * n + c - '0'; else if (c == '-' || c == 'x' || c == 'X') { sq.push_back(n); n = 0; } else ok = false; }
      if (!ok || sq.size() < 2) throw runtime_error(where + ": cannot read '" + t + "'");
      const auto lm = legal_moves(b, color);
      const auto it = find_if(lm.begin(), lm.end(), [&](const Move &m) { return sq.size() > 2 ? m.path == sq : m.path[0] == sq[0] && m.path.back() == sq[1]; });
      if (it == lm.end()) throw runtime_error(where + ": illegal move " + t);
      b = it->after; color = 3 - color;
    }
    const string ev = tag(game, "Event");
    out.push_back({to_fen(b, color), ev.empty() ? where : ev});
    game.clear();
  };
  stringstream ls(s);
  while (getline(ls, line)) {
    const size_t a = line.find_first_not_of(" \t");
    if (a != string::npos && line[a] == '[' && body) { finish(); body = false; }
    game += line + "\n";
    if (a == string::npos) continue;
    const size_t close = line[a] == '[' ? line.rfind(']') : a - 1; // moves or a result after the tags of this line
    if (line.find_first_not_of(" \t", close + 1) != string::npos) body = true;
  }
  finish();
  if (out.empty()) throw runtime_error("no ballots in " + file);
  return out;
}

// ---------------------------------------------------------------- options
struct Options {
  string engine[2], ballots, out, cbdir = "C:\\Program Files (x86)\\CheckerBoard", only;
  vector<string> set[2], keys{"DarkHorse", "DarkHorseMCTS", "Ed Gilbert", "Martin Fierz", "GuiCheckers"};
  double time[2] = {0.01, 0.01}, initial = -1, increment = 0;
  int games = 4, repeat = 1, early = 1, force = 0, pin = 0;
};
static vector<string> split(const string &s, char c) { vector<string> v; string t; stringstream ss(s); while (getline(ss, t, c)) v.push_back(t); return v; }
static const char *HELP =
    "cbmatch ENGINE1.dll ENGINE2.dll --ballots FILE.pdn --out DIR [options]\n"
    "Engine match with the rules of CheckerBoard, several games in parallel. The same command continues a match.\n\n"
    "  --ballots FILE     PDN file with the start positions (as CheckerBoard's \"start positions from file\")\n"
    "  --out DIR          folder for the results (match.pdn, stats.txt, match_progress.txt, matchlog.txt)\n"
    "  --games N          games in parallel (default 4); at most one per real core\n"
    "  --time S           seconds per move (default 0.01 = \"Instant\")\n"
    "  --time1 S --time2 S   different times for the engines\n"
    "  --inc INITIAL+INC  incremental time in seconds instead, e.g. 60+0.5\n"
    "  --early 0|1        early adjudication: a win or loss claimed by an engine ends the game (default 1)\n"
    "  --pin 0|1          each game on its own processor core (default 0)\n"
    "  --repeat N         play all ballots N times (default 1)\n"
    "  --only A-B         only the ballots A to B\n"
    "  --dbcache MB       database cache of each engine (each game needs it twice)\n"
    "  --hash MB          hash table of each engine\n"
    "  --set1 \"NAME VALUE\", --set2 ...   any engine setting (sent as \"set NAME VALUE\")\n"
    "  --cbdir DIR        CheckerBoard's folder (default C:\\Program Files (x86)\\CheckerBoard); engines without a\n"
    "                     path are taken from its engines folder\n"
    "  --regkey NAME      also copy HKEY_CURRENT_USER\\Software\\NAME into the engines' private settings\n"
    "  --force            start although the memory looks too small\n"
    "The settings of the engines in CheckerBoard are used, but never changed.\n";
static Options parse(int argc, char **v) {
  Options o; int e = 0;
  for (int i = 1; i < argc; ++i) {
    const string a = v[i];
    if (a == "--force") { o.force = 1; continue; }
    if (a.rfind("--", 0)) { if (e == 2) throw runtime_error("unexpected: " + a); o.engine[e++] = a; continue; }
    if (++i >= argc) throw runtime_error(a + " needs a value");
    const string x = v[i];
    auto num = [&](double lo, double hi) { char *end; const double d = strtod(x.c_str(), &end); if (*end || x.empty() || d < lo || d > hi) throw runtime_error(a + ": bad value " + x); return d; };
    if (a == "--ballots") o.ballots = x;
    else if (a == "--out") o.out = x;
    else if (a == "--cbdir") o.cbdir = x;
    else if (a == "--only") o.only = x;
    else if (a == "--games") o.games = int(num(1, 256));
    else if (a == "--time") o.time[0] = o.time[1] = num(0.001, 1e6);
    else if (a == "--time1") o.time[0] = num(0.001, 1e6);
    else if (a == "--time2") o.time[1] = num(0.001, 1e6);
    else if (a == "--early") o.early = int(num(0, 1));
    else if (a == "--pin") o.pin = int(num(0, 1));
    else if (a == "--repeat") o.repeat = int(num(1, 1000));
    else if (a == "--dbcache") for (auto &s : o.set) s.push_back("dbmbytes " + to_string(int(num(1, 1e6))));
    else if (a == "--hash") for (auto &s : o.set) s.push_back("hashsize " + to_string(int(num(1, 1e6))));
    else if (a == "--set1") o.set[0].push_back(x);
    else if (a == "--set2") o.set[1].push_back(x);
    else if (a == "--regkey") o.keys.push_back(x);
    else if (a == "--inc") { if (sscanf(x.c_str(), "%lf+%lf", &o.initial, &o.increment) != 2 || o.initial < 0 || o.increment < 0) throw runtime_error("--inc needs INITIAL+INCREMENT"); }
    else throw runtime_error("unknown option " + a);
  }
  if (e < 2 || o.ballots.empty() || o.out.empty()) throw runtime_error("two engines, --ballots and --out are needed");
  for (auto &d : o.engine) {
    fs::path p = d;
    if (!p.has_parent_path()) p = fs::path(o.cbdir) / "engines" / d;
    p = fs::absolute(p);
    if (!fs::exists(p)) throw runtime_error("engine not found: " + p.string());
    d = p.string();
  }
  if (fs::equivalent(o.engine[0], o.engine[1])) throw runtime_error("both engines are the same file; copy the DLL under another name");
  o.ballots = fs::absolute(o.ballots).string();
  o.out = fs::absolute(o.out).string();
  return o;
}

// ---------------------------------------------------------------- pipes: one message per line
static bool send_line(HANDLE h, string s) {
  for (char &c : s) if (c == '\n') c = '\1';
  s += '\n';
  DWORD n;
  for (size_t o = 0; o < s.size(); o += n) if (!WriteFile(h, s.data() + o, DWORD(s.size() - o), &n, nullptr)) return false;
  return true;
}
struct Reader {
  HANDLE h; string buf;
  // 1 = line, 0 = nothing within timeout_ms, -1 = the other side is gone
  int line(string &out, DWORD timeout_ms) {
    const auto t0 = chrono::steady_clock::now();
    for (;;) {
      if (const size_t p = buf.find('\n'); p != string::npos) { out = buf.substr(0, p); buf.erase(0, p + 1); for (char &c : out) if (c == '\1') c = '\n'; return 1; }
      DWORD avail = 0, n = 0; char tmp[8192];
      if (!PeekNamedPipe(h, nullptr, 0, nullptr, &avail, nullptr)) return -1;
      if (avail) { if (!ReadFile(h, tmp, min<DWORD>(avail, sizeof tmp), &n, nullptr)) return -1; buf.append(tmp, n); continue; }
      if (chrono::steady_clock::now() - t0 > chrono::milliseconds(timeout_ms)) return 0;
      Sleep(2);
    }
  }
};

// ---------------------------------------------------------------- worker
static HKEY real_software;
static bool copy_key(HKEY src, HKEY dst) { // (RegCopyTree does not work into a private hive)
  static char name[16384]; static BYTE data[1 << 20];
  for (DWORD i = 0;; ++i) {
    DWORD n = sizeof name, size = sizeof data, type;
    const LONG r = RegEnumValueA(src, i, name, &n, nullptr, &type, data, &size);
    if (r == ERROR_NO_MORE_ITEMS) break;
    if (r || RegSetValueExA(dst, name, 0, type, data, size)) return false;
  }
  for (DWORD i = 0;; ++i) {
    char sub[256]; DWORD n = sizeof sub; HKEY a, b;
    const LONG r = RegEnumKeyExA(src, i, sub, &n, nullptr, nullptr, nullptr, nullptr);
    if (r == ERROR_NO_MORE_ITEMS) return true;
    if (r || RegOpenKeyExA(src, sub, 0, KEY_READ, &a) || RegCreateKeyExA(dst, sub, 0, nullptr, 0, KEY_ALL_ACCESS, nullptr, &b, nullptr)) return false;
    const bool ok = copy_key(a, b);
    RegCloseKey(a); RegCloseKey(b);
    if (!ok) return false;
  }
}
static bool private_settings(const Options &o, const string &hive, string &err) {
  RegOpenKeyExA(HKEY_CURRENT_USER, "Software", 0, KEY_READ, &real_software);
  HKEY root, sw, src, dst;
  if (LONG r = RegLoadAppKeyA(hive.c_str(), &root, KEY_ALL_ACCESS, 0, 0)) { err = "RegLoadAppKey error " + to_string(r); return false; }
  if (RegCreateKeyExA(root, "Software", 0, nullptr, 0, KEY_ALL_ACCESS, nullptr, &sw, nullptr)) { err = "private key"; return false; }
  for (const auto &k : o.keys)
    if (!RegOpenKeyExA(real_software, k.c_str(), 0, KEY_READ, &src)) {
      if (RegCreateKeyExA(sw, k.c_str(), 0, nullptr, 0, KEY_ALL_ACCESS, nullptr, &dst, nullptr) || !copy_key(src, dst)) { err = "copying " + k; return false; }
      RegCloseKey(src); RegCloseKey(dst);
    }
  if (LONG r = RegOverridePredefKey(HKEY_CURRENT_USER, root)) { err = "RegOverridePredefKey error " + to_string(r); return false; }
  // proof: a key written to HKEY_CURRENT_USER must not appear in the real one
  const string probe = "cbmatch_probe_" + to_string(GetCurrentProcessId());
  HKEY p;
  if (RegCreateKeyExA(HKEY_CURRENT_USER, ("Software\\" + probe).c_str(), 0, nullptr, 0, KEY_ALL_ACCESS, nullptr, &p, nullptr)) { err = "probe"; return false; }
  RegCloseKey(p);
  const bool leaked = !RegOpenKeyExA(real_software, probe.c_str(), 0, KEY_READ, &p);
  if (leaked) RegCloseKey(p);
  RegDeleteKeyA(HKEY_CURRENT_USER, ("Software\\" + probe).c_str());
  if (leaked) { err = "the settings are not separated from the real registry"; return false; }
  return true;
}
struct Engine { GETMOVE getmove; COMMAND command; string name; };

static int worker(int argc, char **argv) { // --worker IN OUT HIVE, then the normal command line
  HANDLE in = HANDLE(uintptr_t(strtoull(argv[2], nullptr, 10))), out = HANDLE(uintptr_t(strtoull(argv[3], nullptr, 10)));
  SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
  auto fail = [&](const string &s) { send_line(out, "ERROR " + s); return 1; };
  Options o; string err;
  try { vector<char *> a{argv[0]}; for (int i = 5; i < argc; ++i) a.push_back(argv[i]); o = parse(int(a.size()), a.data()); } catch (exception &e) { return fail(e.what()); }
  if (!private_settings(o, argv[4], err)) return fail("private engine settings: " + err);
  SetCurrentDirectoryA(o.cbdir.c_str());
  SetDllDirectoryA(o.cbdir.c_str()); // egdb64.dll: as if started from CheckerBoard's folder
  Engine e[2]; static char reply[4096], status[8192];
  for (int i = 0; i < 2; ++i) {
    HMODULE h = LoadLibraryA(o.engine[i].c_str());
    if (!h) return fail("cannot load " + o.engine[i] + " (error " + to_string(GetLastError()) + ")");
    e[i].getmove = GETMOVE(GetProcAddress(h, "getmove")); e[i].command = COMMAND(GetProcAddress(h, "enginecommand"));
    if (!e[i].getmove || !e[i].command) return fail(o.engine[i] + " is not a CheckerBoard engine");
  }
  auto cmd = [&](int i, const string &s) { char c[1024]; snprintf(c, sizeof c, "%s", s.c_str()); reply[0] = 0; const int r = e[i].command(c, reply); return r ? string(reply) : string("?"); };
  string info;
  for (int i = 0; i < 2; ++i) {
    for (const auto &s : o.set[i]) cmd(i, "set " + s);
    e[i].name = cmd(i, "name");
    if (e[i].name.empty() || e[i].name == "?") e[i].name = fs::path(o.engine[i]).stem().string();
    if (const string g = cmd(i, "get gametype"); g != "?" && atoi(g.c_str()) != 21 && atoi(g.c_str())) return fail(e[i].name + " does not play English checkers");
    info += "\nengine " + to_string(i + 1) + ": " + e[i].name + "  (" + fs::path(o.engine[i]).filename().string() + ")";
    for (const char *k : {"hashsize", "searchthreads", "book", "enable_wld", "dbpath", "max_dbpieces", "dbmbytes"})
      if (const string x = cmd(i, string("get ") + k); x != "?" && !x.empty()) info += string("\n   ") + k + " = " + x;
  }
  int playnow = 0; int dummy[256];
  for (int i = 0; i < 2; ++i) { // as CheckerBoard: a short search opens the databases
    Board b = start_board();
    cmd(i, "set gamehist " + to_fen(b, BLACK));
    status[0] = 0;
    e[i].getmove(b.b, BLACK, 0.1, status, &playnow, 0, 0, dummy);
    info += "\n   first search: " + string(status).substr(0, 110);
  }
  PROCESS_MEMORY_COUNTERS_EX mc{}; mc.cb = sizeof mc;
  GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS *)&mc, sizeof mc);
  send_line(out, "READY " + to_string(mc.PrivateUsage >> 20) + "|" + e[0].name + "|" + e[1].name + "|" + info);

  Reader rd{in, {}}; string line;
  const int max_moves = o.early ? 200 : 300;
  while (rd.line(line, INFINITE - 1) == 1) { // GAME number(0|1) FEN
    int which; char fen[256];
    if (sscanf(line.c_str(), "GAME %d %255s", &which, fen) != 2) break;
    Board b; int color; from_fen(fen, b, color);
    vector<Board> pos{b}; vector<bool> conv; vector<string> pdn;
    vector<pair<int, int>> rev; // reversible moves since the last capture or man's move
    Board hist = b; int hist_color = color;
    double clock[3] = {}, used[2] = {}, most[2] = {}; int moves[2] = {};
    if (o.initial >= 0) clock[WHITE] = clock[BLACK] = o.initial + o.increment;
    string log, comment, reason; int searches = 0, illegal = 0, result = R_UNKNOWN, cur = 0;
    for (;;) {
      if (searches > max_moves) { reason = "move limit"; break; }
      ++searches;
      cur = (color == BLACK) == (which == 0) ? 0 : 1;
      const auto lm = legal_moves(b, color);
      if (lm.empty()) { result = R_LOSS; reason = "no move"; if (searches > max_moves) reason = "move limit"; break; }
      unsigned fl = searches <= 2 ? 1 : 0, more = 0; double maxtime;
      if (o.initial >= 0) {
        double r = clock[color], rem = max(r, 0.005), inc = o.increment, lim = 6553.5; rem = min(rem, lim); inc = min(inc, lim);
        const double mult[3] = {0.001, 0.01, 0.1};
        for (int i = 0; i < 3; ++i) if (max(inc, rem) <= 65535 * mult[i]) { more = unsigned(uint16_t(rem / mult[i])) << 16 | uint16_t(inc / mult[i]); fl |= unsigned(i + 1) << 2; break; }
        inc = o.increment;
        const double q = inc > 0 ? o.initial / inc : 0, div = inc == 0 ? 11 : q >= 50 ? 10 : q >= 20 ? 9 : q >= 10 ? 7 : q >= 5 ? 5 : 4;
        maxtime = r < 0.4 * inc ? 0.4 * inc : r <= inc ? r : min(r, inc + r / div);
      } else {
        const double t = o.time[cur], r = clock[color] += t;
        maxtime = r < 0.4 * t ? 0.4 * t : r > t ? t + (r - t) / 2.5 : r;
      }
      string gh = "set gamehist " + to_fen(hist, hist_color);
      for (auto [f, t] : rev) gh += " " + to_string(f) + "-" + to_string(t);
      cmd(cur, gh);
      Board nb = b; status[0] = 0; playnow = 0; memset(dummy, 0, sizeof dummy);
      const auto t0 = chrono::steady_clock::now();
      const int claim = e[cur].getmove(nb.b, color, maxtime, status, &playnow, int(fl), int(more), dummy);
      const double el = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
      status[1023] = 0;
      const double before = o.initial >= 0 ? clock[color] + o.increment : clock[color];
      clock[color] += (o.initial >= 0 ? o.increment : 0) - el;
      used[cur] += el; most[cur] = max(most[cur], el); ++moves[cur];
      const auto it = find_if(lm.begin(), lm.end(), [&](const Move &m) { return m.after == nb; });
      char head[300];
      snprintf(head, sizeof head, "%s played %s; Times (clock, given to engine, used): %.3f, %.3f, %.3f\n", e[cur].name.c_str(), it == lm.end() ? "NO LEGAL MOVE" : notation(*it, lm).c_str(), before, maxtime, el);
      log += string(head) + "analysis: " + status + "\n";
      send_line(out, "M"); // still alive
      if (it == lm.end()) { ++illegal; continue; } // CheckerBoard asks the same engine again
      if (it->conversion) { rev.clear(); hist = it->after; hist_color = 3 - color; } else rev.push_back({it->path[0], it->path.back()});
      pdn.push_back(notation(*it, lm));
      b = it->after; pos.push_back(b); conv.push_back(it->conversion); color = 3 - color;
      int count = 0;
      while (count < int(conv.size()) && !conv[conv.size() - 1 - count]) ++count;
      bool over = false;
      if (count >= 80) { over = true; result = R_DRAW; reason = "40-move rule"; }
      else if (count >= 5) {
        int rep = 1;
        for (int i = 4; i <= count; i += 2) rep += pos[pos.size() - 1 - i] == b;
        if (rep >= 3) { over = true; result = R_DRAW; reason = "repetition"; }
      }
      if (!over && (claim == R_DRAW || (o.early && (claim == R_WIN || claim == R_LOSS)))) {
        over = true; result = claim; reason = string(claim == R_DRAW ? "draw" : claim == R_WIN ? "win" : "loss") + " claimed by engine " + to_string(cur + 1);
      }
      if (over) { comment = string(status) + " : " + reason; if (searches > max_moves) reason = "move limit"; break; }
    }
    char r = '?';
    if (reason != "move limit") r = result == R_DRAW ? '=' : (result == R_WIN) == (cur == 0) ? '+' : '-';
    for (char &c : comment) if (c == '{' || c == '}') c = ' ';
    string text; size_t col = 0; Board b0; int c0; from_fen(fen, b0, c0); int no = 1;
    for (size_t i = 0; i < pdn.size(); ++i) {
      const bool first = (int(i) % 2 == 0);
      const string t = (first ? to_string(no++) + ". " : "") + pdn[i] + " ";
      if (col + t.size() > 90) { text += "\n"; col = 0; }
      text += t; col += t.size();
    }
    if (!comment.empty()) text += "\n{" + comment + "}";
    char st[300];
    snprintf(st, sizeof st, "%c|%d|%d|%d %.6f %.6f %d %.6f %.6f|", r, int(pdn.size()), illegal, moves[0], used[0], most[0], moves[1], used[1], most[1]);
    send_line(out, "LOG " + log);
    if (!send_line(out, "RESULT " + string(st) + reason + "|" + text)) break;
  }
  ExitProcess(0); // without the DLLs' clean-up: nothing is left to save
}

// ---------------------------------------------------------------- main program
static atomic<bool> stopping{false};
static BOOL WINAPI on_ctrl(DWORD) { stopping = true; return TRUE; }
static string quote(const string &s) {
  string r = "\""; int bs = 0;
  for (char c : s) { if (c == '\\') { ++bs; continue; } r += string(c == '"' ? 2 * bs + 1 : bs, '\\'); bs = 0; r += c; }
  return r + string(2 * bs, '\\') + "\"";
}
struct Process {
  HANDLE proc = nullptr, to = nullptr; Reader from{nullptr, {}}; string hive;
  bool start(int argc, char **argv, HANDLE job, int id, DWORD_PTR core) {
    static atomic<int> serial{0}; static mutex create; // one at a time: handles are inherited
    lock_guard<mutex> l(create);
    char tmp[MAX_PATH], self[MAX_PATH]; GetTempPathA(MAX_PATH, tmp); GetModuleFileNameA(nullptr, self, MAX_PATH);
    hive = string(tmp) + "cbmatch_" + to_string(GetCurrentProcessId()) + "_" + to_string(id) + "_" + to_string(++serial) + ".hiv";
    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE}; HANDLE cin_, cout_;
    if (!CreatePipe(&cin_, &to, &sa, 1 << 16) || !CreatePipe(&from.h, &cout_, &sa, 1 << 20)) return false;
    SetHandleInformation(to, HANDLE_FLAG_INHERIT, 0); SetHandleInformation(from.h, HANDLE_FLAG_INHERIT, 0);
    HANDLE nul = CreateFileA("NUL", GENERIC_READ | GENERIC_WRITE, 3, &sa, OPEN_EXISTING, 0, nullptr);
    string c = quote(self) + " --worker " + to_string(uintptr_t(cin_)) + " " + to_string(uintptr_t(cout_)) + " " + quote(hive);
    for (int i = 1; i < argc; ++i) c += " " + quote(argv[i]);
    STARTUPINFOA si{}; si.cb = sizeof si; si.dwFlags = STARTF_USESTDHANDLES; si.hStdInput = si.hStdOutput = si.hStdError = nul;
    PROCESS_INFORMATION pi{};
    const BOOL ok = CreateProcessA(self, c.data(), nullptr, nullptr, TRUE, CREATE_SUSPENDED | CREATE_NEW_PROCESS_GROUP, nullptr, nullptr, &si, &pi);
    CloseHandle(cin_); CloseHandle(cout_); CloseHandle(nul);
    if (!ok) return false;
    AssignProcessToJobObject(job, pi.hProcess);
    if (core) SetProcessAffinityMask(pi.hProcess, core);
    ResumeThread(pi.hThread); CloseHandle(pi.hThread);
    proc = pi.hProcess; from.buf.clear();
    return true;
  }
  void end() { // our own worker only
    if (to) CloseHandle(to);
    if (proc) { if (WaitForSingleObject(proc, 3000)) TerminateProcess(proc, 1); WaitForSingleObject(proc, 5000); CloseHandle(proc); }
    if (from.h) CloseHandle(from.h);
    proc = to = from.h = nullptr;
    for (const char *x : {"", ".LOG1", ".LOG2"}) DeleteFileA((hive + x).c_str());
  }
};
static string elo(const vector<double> &s) {
  if (s.size() < 2) return "n/a";
  double m = 0, v = 0; for (double x : s) m += x; m /= s.size(); for (double x : s) v += (x - m) * (x - m);
  const double se = sqrt(v / s.size() / s.size());
  if (m <= 0 || m >= 1) return "n/a (no games won or no games lost)";
  auto f = [](double p) { p = clamp(p, 1e-6, 1 - 1e-6); return -400 * log10(1 / p - 1); };
  char b[100]; snprintf(b, sizeof b, "%+.1f (95 %%: %+.1f to %+.1f)", f(m), f(m - 1.96 * se), f(m + 1.96 * se)); return b;
}

int main(int argc, char **argv) {
  if (argc > 5 && !strcmp(argv[1], "--worker")) return worker(argc, argv);
  setvbuf(stdout, nullptr, _IONBF, 0);
  Options o; vector<Ballot> ballots;
  if (argc < 2) { fputs(HELP, stdout); return 1; }
  try { o = parse(argc, argv); ballots = read_ballots(o.ballots); } catch (exception &e) { printf("ERROR: %s\n", e.what()); return 1; }
  const int nb = int(ballots.size()), total = nb * o.repeat;
  int from = 1, to = nb;
  if (!o.only.empty() && (sscanf(o.only.c_str(), "%d-%d", &from, &to) != 2 || from < 1 || to > nb || from > to)) { printf("ERROR: --only A-B, 1 to %d\n", nb); return 1; }
  fs::create_directories(o.out);
  auto path = [&](const char *f) { return (fs::path(o.out) / f).string(); };
  HANDLE lock = CreateFileA(path("cbmatch.lock").c_str(), GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS, FILE_FLAG_DELETE_ON_CLOSE, nullptr);
  if (lock == INVALID_HANDLE_VALUE) { printf("ERROR: a match is already running in %s\n", o.out.c_str()); return 1; }

  // the match may only be continued with the same settings (the number of parallel games may change)
  string settings; { ostringstream s; s << "engine1 " << o.engine[0] << "\nengine2 " << o.engine[1] << "\nballots " << o.ballots << " (" << nb << ")\ntime " << o.time[0] << " " << o.time[1] << "\nincremental " << o.initial << "+" << o.increment << "\nearly " << o.early << "\nrepeat " << o.repeat;
    for (int i = 0; i < 2; ++i) for (auto &x : o.set[i]) s << "\nset" << i + 1 << " " << x; s << "\n"; settings = s.str(); }
  { ifstream f(path("settings.txt"), ios::binary); if (f) { stringstream s; s << f.rdbuf(); if (s.str() != settings) { printf("ERROR: %s holds a match with other settings:\n%s\nUse another --out folder.\n", o.out.c_str(), s.str().c_str()); return 1; } } else ofstream(path("settings.txt"), ios::binary) << settings; }
  vector<array<char, 2>> res(total, {0, 0});
  long long mv[2] = {}; double tm[2] = {}, mx[2] = {}; map<string, int> reasons; int illegal = 0;
  { ifstream f(path("results.txt")); string l; // ballot game result plies illegal | times | reason
    while (getline(f, l)) { const auto p = split(l, '|'); int b, g, pl, il; char r; if (p.size() != 3 || sscanf(p[0].c_str(), "%d %d %c %d %d", &b, &g, &r, &pl, &il) != 5 || b < 1 || b > total || g < 1 || g > 2) continue;
      res[b - 1][g - 1] = r; ++reasons[p[2]]; illegal += il; int m0, m1; double t0, x0, t1, x1; if (sscanf(p[1].c_str(), "%d %lf %lf %d %lf %lf", &m0, &t0, &x0, &m1, &t1, &x1) == 6) { mv[0] += m0; mv[1] += m1; tm[0] += t0; tm[1] += t1; mx[0] = max(mx[0], x0); mx[1] = max(mx[1], x1); } } }
  vector<int> todo; int wanted = 0;
  for (int i = 0; i < total; ++i) if (i % nb + 1 >= from && i % nb + 1 <= to) { wanted += 2; if (!res[i][0] || !res[i][1]) todo.push_back(i); }
  atomic<size_t> next{0}; // the opening counter
  mutex files; string name[2]; int crashes = 0, played = 0;
  const auto t_start = chrono::steady_clock::now();

  auto score = [&](FILE *f, bool full) {
    int c[256] = {}, bw = 0, bl = 0; vector<double> s, p; int penta[5] = {};
    for (auto &r : res) { for (int g = 0; g < 2; ++g) if (const char x = r[g]) { ++c[(unsigned char)x]; s.push_back(x == '+' ? 1 : x == '-' ? 0 : 0.5); if (x == '+' || x == '-') ++((x == '+') == (g == 0) ? bw : bl); }
      if (r[0] && r[1]) { p.push_back((s[s.size() - 2] + s.back()) / 2); ++penta[int(4 * p.back() + 0.5)]; } }
    const double el = chrono::duration<double>(chrono::steady_clock::now() - t_start).count();
    if (!full) { const double rate = played / max(el, 1e-9); fprintf(f, "%5zu of %d games  +%d =%d -%d%s  Elo %s  pairs [%d %d %d %d %d]  %.1f games/min, %.0f min left\n", s.size(), wanted, c['+'], c['='], c['-'], c['?'] ? (" ?" + to_string(c['?'])).c_str() : "", elo(p).c_str(), penta[0], penta[1], penta[2], penta[3], penta[4], rate * 60, rate > 0 ? (wanted - double(s.size())) / rate / 60 : 0); return; }
    fprintf(f, "%s - %s : W-L-D:%d-%d-%d\n+:%d =:%d -:%d unknown:%d +B:%d -B:%d\ngames played: %zu of %d\n", name[0].c_str(), name[1].c_str(), c['+'], c['-'], c['='] + c['?'], c['+'], c['='], c['-'], c['?'], bw, bl, s.size(), wanted);
    fprintf(f, "Elo of engine 1, per game:     %s\nElo of engine 1, ballot pairs: %s (%zu pairs, [%d %d %d %d %d])\n", elo(s).c_str(), elo(p).c_str(), p.size(), penta[0], penta[1], penta[2], penta[3], penta[4]);
    for (int i = 0; i < 2; ++i) if (mv[i]) fprintf(f, "Time per move, engine %d: mean %.4f sec, max %.3f sec (%lld moves)\n", i + 1, tm[i] / mv[i], mx[i], mv[i]);
    fprintf(f, "Games ended by:");
    for (auto &[k, n] : reasons) fprintf(f, " %s %d,", k.c_str(), n);
    fprintf(f, "\nIllegal answers: %d   replaced workers: %d\n", illegal, crashes);
  };
  auto write_state = [&]() { // through a second file: never half written
    const string a = path("stats.txt"), b = path("match_progress.txt");
    if (FILE *f = fopen((a + ".new").c_str(), "w")) { score(f, true); fclose(f); MoveFileExA((a + ".new").c_str(), a.c_str(), MOVEFILE_REPLACE_EXISTING); }
    if (FILE *f = fopen((b + ".new").c_str(), "w")) {
      int last = 0; for (int i = 0; i < total; ++i) if (res[i][0] || res[i][1]) last = i + 1;
      for (int i = 0; i < last; ++i) { if (i % nb == 0) fprintf(f, "%sMatch %d", i ? "\n" : "", i / nb + 1); if (i % nb % 10 == 0) fprintf(f, "\n"); fprintf(f, "%4d:%c%c  ", i % nb + 1, res[i][0] ? res[i][0] : ' ', res[i][1] ? res[i][1] : ' '); }
      fprintf(f, "\n"); fclose(f); MoveFileExA((b + ".new").c_str(), b.c_str(), MOVEFILE_REPLACE_EXISTING); } };

  { char tmp[MAX_PATH]; GetTempPathA(MAX_PATH, tmp); error_code ec; // private settings left by a killed run (files in use stay)
    for (const auto &f : fs::directory_iterator(tmp, ec)) if (f.path().filename().string().rfind("cbmatch_", 0) == 0 && f.path().string().find(".hiv") != string::npos) DeleteFileA(f.path().string().c_str()); }
  if (todo.empty()) { printf("All games are played already.\n"); return 0; }
  SetConsoleCtrlHandler(on_ctrl, TRUE);
  HANDLE job = CreateJobObjectA(nullptr, nullptr); // the workers end with this program, however it ends
  JOBOBJECT_EXTENDED_LIMIT_INFORMATION ji{}; ji.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
  SetInformationJobObject(job, JobObjectExtendedLimitInformation, &ji, sizeof ji);
  const int n = min<int>(o.games, int(todo.size()));
  vector<Process> ws(n);
  vector<DWORD_PTR> cores; // --pin: the processors of each real core
  if (o.pin) {
    vector<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> li(1024); DWORD len = DWORD(li.size() * sizeof li[0]);
    if (GetLogicalProcessorInformation(li.data(), &len)) for (DWORD i = 0; i < len / sizeof li[0]; ++i) if (li[i].Relationship == RelationProcessorCore) cores.push_back(li[i].ProcessorMask);
  }
  // a move may take 100 times its time, at least a minute
  const DWORD hang = DWORD(min(1e9, max(60.0, o.initial >= 0 ? 2 * (o.initial + 10 * o.increment) : 100 * max(o.time[0], o.time[1])) * 1000));
  auto launch = [&](int id, string &ready) {
    string l;
    if (!ws[id].start(argc, argv, job, id, cores.empty() ? 0 : cores[id % cores.size()])) { ready = "cannot start a worker"; return false; }
    for (int i = 0; i < 300 && !stopping; ++i) {
      const int r = ws[id].from.line(l, 1000);
      if (r < 0) { ready = "the worker ended while loading the engines"; return false; }
      if (r == 0) continue;
      if (l.rfind("READY ", 0) == 0) { ready = l.substr(6); return true; }
      if (l.rfind("ERROR ", 0) == 0) { ready = l.substr(6); return false; }
    }
    ready = "no answer from the engines";
    return false;
  };
  string rdy; printf("loading the engines ...\n");
  if (!launch(0, rdy)) { printf("ERROR: %s\n", rdy.c_str()); ws[0].end(); return 1; }
  const auto part = split(rdy, '|'); const long long mb = atoll(part[0].c_str()); name[0] = part[1]; name[1] = part[2];
  printf("%s\n\n", rdy.substr(part[0].size() + part[1].size() + part[2].size() + 4).c_str());
  MEMORYSTATUSEX ms{}; ms.dwLength = sizeof ms; GlobalMemoryStatusEx(&ms);
  printf("%d games in parallel, %lld MB each; %llu MB of memory free\n", n, mb, ms.ullAvailPhys >> 20);
  if (!o.force && (n - 1) * mb + 1024 > (long long)(ms.ullAvailPhys >> 20)) { printf("ERROR: not enough memory. Use a smaller --dbcache or fewer --games (or --force).\n"); ws[0].end(); return 1; }
  printf("%zu ballots to play\n", todo.size());

  auto run = [&](int id) {
    string l, msg;
    if (id && !launch(id, msg)) { lock_guard<mutex> g(files); if (!stopping) { printf("ERROR, worker %d: %s\n", id + 1, msg.c_str()); ++crashes; } ws[id].end(); return; }
    while (!stopping) {
      const size_t k = next.fetch_add(1);
      if (k >= todo.size()) break;
      const int idx = todo[k];
      for (int g = 0; g < 2 && !stopping; ++g) {
        { lock_guard<mutex> gl(files); if (res[idx][g]) continue; }
        for (int attempt = 1; attempt <= 3 && !stopping; ++attempt) {
          const Ballot &bt = ballots[idx % nb];
          send_line(ws[id].to, "GAME " + to_string(g) + " " + bt.fen);
          string log; int state = 0; DWORD quiet = 0;
          while (!stopping) { const int r = ws[id].from.line(l, 250); if (r < 0) { state = -1; break; } if (r == 0) { if ((quiet += 250) >= hang) { state = -2; break; } continue; } quiet = 0; if (l.rfind("LOG ", 0) == 0) log = l.substr(4); else if (l.rfind("RESULT ", 0) == 0) { state = 1; break; } }
          if (stopping) break;
          if (state == 1) {
            const auto p = split(l.substr(7), '|'); const char r = p[0][0]; size_t skip = 0; for (int i = 0; i < 5; ++i) skip = l.find('|', skip) + 1;
            const string ev = (o.repeat > 1 ? "match " + to_string(idx / nb + 1) + ", " : "") + "game " + to_string(2 * (idx % nb) + g + 1) + ": " + bt.event;
            lock_guard<mutex> gl(files);
            res[idx][g] = r; ++played; ++reasons[p[4]]; illegal += atoi(p[2].c_str());
            int m0, m1; double t0, x0, t1, x1; if (sscanf(p[3].c_str(), "%d %lf %lf %d %lf %lf", &m0, &t0, &x0, &m1, &t1, &x1) == 6) { mv[0] += m0; mv[1] += m1; tm[0] += t0; tm[1] += t1; mx[0] = max(mx[0], x0); mx[1] = max(mx[1], x1); }
            const char *rs = r == '=' ? "1/2-1/2" : r == '?' ? "*" : (r == '+') == (g == 0) ? "1-0" : "0-1"; // 1-0 = Black won, as CheckerBoard
            ofstream(path("match.pdn"), ios::app) << "[Event \"" << ev << "\"]\n[Date \"\"]\n[Black \"" << name[g] << "\"]\n[White \"" << name[1 - g] << "\"]\n[Result \"" << rs << "\"]\n[FEN \"" << bt.fen << "\"]\n" << l.substr(skip) << "\n" << rs << "\n\n";
            ofstream(path("matchlog.txt"), ios::app) << log << "---------- end of " << ev << "\n\n";
            ofstream(path("results.txt"), ios::app) << idx + 1 << " " << g + 1 << " " << r << " " << p[1] << " " << p[2] << "|" << p[3] << "|" << p[4] << "\n"; // last: the game counts now
            break;
          }
          { lock_guard<mutex> gl(files); ++crashes; printf("worker %d %s in ballot %d, game %d: %s\n", id + 1, state == -1 ? "crashed" : "hung", idx % nb + 1, g + 1, attempt < 3 ? "new worker, the game is repeated" : "left out after 3 attempts"); }
          TerminateProcess(ws[id].proc, 1); ws[id].end();
          if (!launch(id, msg)) { lock_guard<mutex> gl(files); if (!stopping) printf("ERROR, worker %d: %s\n", id + 1, msg.c_str()); ws[id].end(); return; }
        }
      }
    }
    if (stopping && ws[id].proc) TerminateProcess(ws[id].proc, 1);
    ws[id].end();
  };
  vector<thread> th; atomic<int> running{n};
  for (int i = 0; i < n; ++i) th.emplace_back([&, i] { run(i); --running; });
  for (int t = 1; running; ++t) { Sleep(500); if (t % 20) continue; lock_guard<mutex> g(files); score(stdout, false); write_state(); }
  for (auto &t : th) t.join();
  write_state();
  printf("\n%s\n", stopping ? "Stopped. The same command continues the match." : "Finished.");
  score(stdout, true);
  int missing = 0;
  for (int i : todo) missing += !res[i][0] + !res[i][1];
  if (missing && !stopping) printf("%d games are missing: run the same command again.\n", missing);
  return missing ? 2 : 0;
}
