// Opening-book generator: drop-out expansion (Lincke) over the engine's searches.
//
//   BookGen run    WORK ROOTS WORKERS [nodes=2000000] [ply_cost=1] [units_per_ply=10]
//                  [max_ply=60] [min_pieces=12] [max_abs=400] [engine=./MainEngine]
//                  [hash=64] [refresh=30] [limit=0]
//   BookGen status WORK ROOTS
//   BookGen export WORK ROOTS OUT.dhbook [margin=50]
//
// The tree: every expanded position has all its legal moves as edges, each with
// the score of a search of the child (--nodes, from the mover's view). A node's
// value is the negamax over its edges (an expanded child counts with its own
// value). Every unexpanded position gets an expansion cost from the roots:
//   cost(child) = cost(parent) + ply_cost + (value(parent) - edge value) / units_per_ply
// (0 while the root's free plies last, e.g. the two ballot plies of an 11-man
// start). The cheapest positions are expanded next, by WORKERS engine processes
// (MainEngine --book_worker). Main lines grow deep, bad moves are not followed.
//
// ROOTS: one per line, "FEN [move ...] [free=K] [bonus=B]" (moves like 11-15 or 15x24 are
// played first; '#' starts a comment). bonus=B: the root starts at cost -B, so its lines are
// expanded about B plies deeper than those of the other roots (e.g. hard ballots). A position
// that is the root of several lines gets the lowest cost. WORK/expansions.log holds every finished
// expansion (append only); a restart replays it, so the run can be stopped and
// resumed at any time (a lock file prevents two runs on the same WORK).
#include "Book.h"
#include "MGenerator.h"
#include "MoveListe.h"
#include "Position.h"
#include <cstdlib>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cmath>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <queue>
#include <sstream>
#include <string>
#include <sys/file.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <poll.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

struct Edge {
  uint8_t from, to;
  uint32_t caps;
  int score;   // search score of the child, mover's view
  int child;   // node id
};

struct Node {
  Position pos;
  std::vector<Edge> edges;
  bool expanded = false;
  bool in_flight = false;
  int value = 0;          // negamax value (expanded nodes)
  int ply = 0;            // plies from the root on the cheapest path
  int free = 0;           // free plies left on the cheapest path
  double cost = INFINITY; // expansion cost (Dijkstra from the roots)
};

struct Settings {
  size_t nodes = 2000000;
  double ply_cost = 1.0;
  double units_per_ply = 10.0;
  int max_ply = 60;
  int min_pieces = 12;
  int max_abs = 400;
  std::string engine = "./MainEngine";
  int hash = 64;
  int refresh = 30;
  size_t limit = 0;       // stop after this many expansions in this run (0 = none)
  int margin = 50;        // export: moves within this many units of the best
};

struct Root {
  int node;
  int free;
  double bonus = 0.0; // the root's start cost is -bonus
  std::string label;
};

struct Tree {
  std::vector<Node> nodes;
  std::unordered_map<Position, int> index;
  std::vector<Root> roots;

  int get(const Position &p) {
    auto it = index.find(p);
    if (it != index.end())
      return it->second;
    nodes.emplace_back();
    nodes.back().pos = p;
    index.emplace(p, (int)nodes.size() - 1);
    return (int)nodes.size() - 1;
  }

  // edge value from the mover's view of the parent
  int edge_value(const Edge &e, const std::vector<char> &state) const {
    const Node &c = nodes[e.child];
    if (c.expanded && (size_t)e.child < state.size() && state[e.child] == 2)
      return -c.value;
    return e.score;
  }

  // negamax values of all expanded nodes reachable from the roots; an edge that
  // closes a cycle counts with its search score
  void compute_values() {
    std::vector<char> state(nodes.size(), 0); // 0 new, 1 on the stack, 2 done
    // iterative post-order DFS (no recursion depth limit)
    std::vector<std::pair<int, size_t>> stack;
    for (const auto &r : roots) {
      if (state[r.node])
        continue;
      stack.emplace_back(r.node, 0);
      state[r.node] = 1;
      while (!stack.empty()) {
        auto &[u, i] = stack.back();
        Node &n = nodes[u];
        if (n.expanded && i < n.edges.size()) {
          const int c = n.edges[i++].child;
          if (state[c] == 0 && nodes[c].expanded) {
            state[c] = 1;
            stack.emplace_back(c, 0);
          }
          continue;
        }
        if (n.expanded) {
          int best = n.edges.empty() ? -13000 : -1000000; // no moves: lost
          for (const auto &e : n.edges)
            best = std::max(best, edge_value(e, state));
          n.value = best;
        }
        state[u] = 2;
        stack.pop_back();
      }
    }
    last_state = std::move(state);
  }

  std::vector<char> last_state;

  bool eligible(const Node &n, const Settings &s, int edge_score) const {
    return !n.expanded && n.ply <= s.max_ply && n.pos.piece_count() >= s.min_pieces &&
           std::abs(edge_score) <= s.max_abs;
  }

  // Dijkstra from the roots; returns the eligible unexpanded nodes, cheapest first
  std::vector<int> compute_costs(const Settings &s) {
    for (auto &n : nodes) {
      n.cost = INFINITY;
      n.ply = 0;
      n.free = 0;
    }
    using QE = std::pair<double, int>;
    std::priority_queue<QE, std::vector<QE>, std::greater<>> pq;
    std::vector<int> leaf_score(nodes.size(), 0); // edge score a leaf was reached with
    for (const auto &r : roots) {
      Node &n = nodes[r.node];
      const double c0 = -r.bonus;
      if (c0 < n.cost || (c0 == n.cost && r.free > n.free)) {
        n.free = c0 < n.cost ? r.free : std::max(n.free, r.free);
        n.cost = c0;
        pq.emplace(c0, r.node);
      }
    }
    std::vector<char> done(nodes.size(), 0);
    std::vector<int> frontier;
    while (!pq.empty()) {
      auto [cost, u] = pq.top();
      pq.pop();
      if (done[u])
        continue;
      done[u] = 1;
      Node &n = nodes[u];
      if (!n.expanded) {
        if (eligible(n, s, leaf_score[u]))
          frontier.push_back(u);
        continue;
      }
      for (const auto &e : n.edges) {
        const int ev = edge_value(e, last_state);
        double step = 0.0;
        if (n.free <= 0)
          step = s.ply_cost + std::max(0, n.value - ev) / s.units_per_ply;
        Node &c = nodes[e.child];
        const double nc = cost + step;
        const int nfree = std::max(0, n.free - 1);
        if (nc < c.cost || (nc == c.cost && nfree > c.free)) {
          c.cost = nc;
          c.ply = n.ply + 1;
          c.free = nfree;
          leaf_score[e.child] = e.score;
          pq.emplace(nc, e.child);
        }
      }
    }
    return frontier;
  }

  // applies a worker answer "n from to caps score ..." to node u
  bool apply(int u, const std::string &answer) {
    std::istringstream in(answer);
    int n;
    if (!(in >> n) || n < 0 || n > 64)
      return false;
    std::vector<Edge> edges;
    for (int i = 0; i < n; ++i) {
      int from, to, score;
      uint32_t caps;
      if (!(in >> from >> to >> caps >> score) || from < 0 || from > 31 || to < 0 || to > 31)
        return false;
      edges.push_back(Edge{(uint8_t)from, (uint8_t)to, caps, score, -1});
    }
    // children by the engine's move generator (the answer only names the moves)
    Position pos = nodes[u].pos;
    MoveListe liste;
    get_moves(pos, liste);
    if (liste.length() != n)
      return false;
    for (auto &e : edges) {
      bool found = false;
      for (int k = 0; k < liste.length(); ++k) {
        const Move m = liste[k];
        if (m.get_from_index() == e.from && m.get_to_index() == e.to && m.captures == e.caps) {
          Position child = nodes[u].pos;
          child.make_move(m);
          e.child = get(child); // may reallocate nodes
          found = true;
          break;
        }
      }
      if (!found)
        return false;
    }
    Node &node = nodes[u];
    node.edges = std::move(edges);
    node.expanded = true;
    node.in_flight = false;
    return true;
  }
};

// ---------------------------------------------------------------- roots
bool play_text_move(Position &pos, const std::string &text) {
  std::vector<int> sq;
  std::string cur;
  for (char ch : text) {
    if (std::isdigit((unsigned char)ch))
      cur += ch;
    else if (!cur.empty()) {
      sq.push_back(std::stoi(cur));
      cur.clear();
    }
  }
  if (!cur.empty())
    sq.push_back(std::stoi(cur));
  if (sq.size() < 2)
    return false;
  MoveListe liste;
  Position tmp = pos;
  get_moves(tmp, liste);
  for (int k = 0; k < liste.length(); ++k) {
    const Move m = liste[k];
    if ((int)m.get_from_index() + 1 == sq.front() && (int)m.get_to_index() + 1 == sq.back()) {
      pos.make_move(m);
      return true;
    }
  }
  return false;
}

void load_roots(Tree &t, const std::string &path) {
  std::ifstream in(path);
  if (!in) {
    std::cerr << "cannot open roots file " << path << std::endl;
    std::exit(1);
  }
  std::string line;
  int lineno = 0;
  while (std::getline(in, line)) {
    ++lineno;
    if (auto h = line.find('#'); h != std::string::npos)
      line.erase(h);
    std::istringstream ss(line);
    std::string fen;
    if (!(ss >> fen))
      continue;
    Position pos = Position::pos_from_fen(fen);
    int free = 0;
    double bonus = 0.0;
    std::string tok, label;
    while (ss >> tok) {
      if (tok.rfind("free=", 0) == 0) {
        free = std::stoi(tok.substr(5));
        continue;
      }
      if (tok.rfind("bonus=", 0) == 0) {
        bonus = std::stod(tok.substr(6));
        continue;
      }
      if (!play_text_move(pos, tok)) {
        std::cerr << path << ":" << lineno << ": illegal move " << tok << std::endl;
        std::exit(1);
      }
      label += (label.empty() ? "" : " ") + tok;
    }
    t.roots.push_back(Root{t.get(pos), free, bonus, label.empty() ? fen : label});
  }
  if (t.roots.empty()) {
    std::cerr << "no roots in " << path << std::endl;
    std::exit(1);
  }
}

// ---------------------------------------------------------------- log
// line: FEN|unix_seconds|answer
size_t replay_log(Tree &t, const std::string &path, std::vector<long> *times = nullptr) {
  // drop a truncated last line (a crash while writing)
  {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (in) {
      const auto size = (long)in.tellg();
      if (size > 0) {
        long keep = size;
        in.seekg(size - 1);
        char c;
        in.get(c);
        if (c != '\n') {
          std::string all(size, '\0');
          in.seekg(0);
          in.read(all.data(), size);
          keep = (long)all.rfind('\n') + 1;
          in.close();
          if (truncate(path.c_str(), keep) != 0)
            perror("truncate");
          std::cerr << "dropped a truncated last line of " << path << std::endl;
        }
      }
    }
  }
  std::ifstream in(path);
  std::string line;
  size_t n = 0, bad = 0;
  while (std::getline(in, line)) {
    const auto a = line.find('|');
    const auto b = line.find('|', a + 1);
    if (a == std::string::npos || b == std::string::npos) {
      ++bad;
      continue;
    }
    const int u = t.get(Position::pos_from_fen(line.substr(0, a)));
    if (t.nodes[u].expanded)
      continue; // expanded twice (resumed while a copy was in flight): keep the first
    if (!t.apply(u, line.substr(b + 1))) {
      ++bad;
      continue;
    }
    if (times)
      times->push_back(std::stol(line.substr(a + 1, b - a - 1)));
    ++n;
  }
  if (bad)
    std::cerr << bad << " unreadable lines in " << path << std::endl;
  return n;
}

// ---------------------------------------------------------------- settings
Settings parse_settings(int argc, char **argv, int first) {
  Settings s;
  for (int i = first; i < argc; ++i) {
    std::string a = argv[i];
    auto eq = a.find('=');
    if (eq == std::string::npos) {
      std::cerr << "expected key=value, got " << a << std::endl;
      std::exit(1);
    }
    const std::string k = a.substr(0, eq), v = a.substr(eq + 1);
    if (k == "nodes") s.nodes = std::stoull(v);
    else if (k == "ply_cost") s.ply_cost = std::stod(v);
    else if (k == "units_per_ply") s.units_per_ply = std::stod(v);
    else if (k == "max_ply") s.max_ply = std::stoi(v);
    else if (k == "min_pieces") s.min_pieces = std::stoi(v);
    else if (k == "max_abs") s.max_abs = std::stoi(v);
    else if (k == "engine") s.engine = v;
    else if (k == "hash") s.hash = std::stoi(v);
    else if (k == "refresh") s.refresh = std::stoi(v);
    else if (k == "limit") s.limit = std::stoull(v);
    else if (k == "margin") s.margin = std::stoi(v);
    else {
      std::cerr << "unknown option " << k << std::endl;
      std::exit(1);
    }
  }
  return s;
}

// the node budget is fixed per WORK directory (scores of different budgets
// would be mixed otherwise)
void check_work_settings(const std::string &work, const Settings &s) {
  const std::string path = work + "/settings.txt";
  // the worker options must not change during a run (the values would be mixed)
  const char *env = std::getenv("DH_ENGINE_ARGS");
  std::string engine_args;
  {
    std::istringstream words(env ? env : "");
    for (std::string w; words >> w;)
      engine_args += (engine_args.empty() ? "" : " ") + w;
  }
  std::ifstream in(path);
  if (in) {
    size_t nodes = 0;
    std::string key, stored_args;
    while (in >> key) {
      if (key == "nodes")
        in >> nodes;
      else if (key == "engine_args") {
        std::getline(in, stored_args);
        stored_args.erase(0, stored_args.find_first_not_of(' '));
      } else
        in.ignore(1 << 20, '\n');
    }
    if (nodes != s.nodes) {
      std::cerr << work << " was generated with nodes=" << nodes << ", not " << s.nodes
                << std::endl;
      std::exit(1);
    }
    if (stored_args != engine_args) {
      std::cerr << work << " was generated with DH_ENGINE_ARGS=\"" << stored_args << "\", not \""
                << engine_args << "\"" << std::endl;
      std::exit(1);
    }
    return;
  }
  std::ofstream out(path);
  out << "nodes " << s.nodes << "\nply_cost " << s.ply_cost << "\nunits_per_ply "
      << s.units_per_ply << "\nengine_args " << engine_args << "\n";
}

// ---------------------------------------------------------------- workers
struct Worker {
  pid_t pid = -1;
  int in = -1, out = -1; // write to in, read from out
  std::string buf;
  std::vector<int> queue; // node ids sent, in order
};

std::atomic<bool> stop_requested{false};

Worker spawn(const Settings &s) {
  int to_child[2], from_child[2];
  if (pipe2(to_child, O_CLOEXEC) != 0 || pipe2(from_child, O_CLOEXEC) != 0) {
    perror("pipe");
    std::exit(1);
  }
  const pid_t pid = fork();
  if (pid < 0) {
    perror("fork");
    std::exit(1);
  }
  if (pid == 0) {
    prctl(PR_SET_PDEATHSIG, SIGTERM); // the workers end with the generator
    dup2(to_child[0], STDIN_FILENO);
    dup2(from_child[1], STDOUT_FILENO);
    const std::string nodes = std::to_string(s.nodes), hash = std::to_string(s.hash);
    // extra engine options from the environment (as movegen), e.g. DH_ENGINE_ARGS="--tb_path DIR --tb_pieces 8"
    std::vector<std::string> args = {s.engine, "--book_worker", "--nodes", nodes, "--hash_size", hash};
    if (const char *extra = std::getenv("DH_ENGINE_ARGS")) {
      std::istringstream in(extra);
      for (std::string a; in >> a;)
        args.push_back(a);
    }
    std::vector<char *> argv;
    for (auto &a : args)
      argv.push_back(a.data());
    argv.push_back(nullptr);
    execv(s.engine.c_str(), argv.data());
    perror(("exec " + s.engine).c_str());
    _exit(1);
  }
  close(to_child[0]);
  close(from_child[1]);
  Worker w;
  w.pid = pid;
  w.in = to_child[1];
  w.out = from_child[0];
  return w;
}

void send_line(Worker &w, const std::string &line) {
  const std::string l = line + "\n";
  size_t off = 0;
  while (off < l.size()) {
    const ssize_t r = write(w.in, l.data() + off, l.size() - off);
    if (r <= 0) {
      perror("write to worker");
      std::exit(1);
    }
    off += r;
  }
}

double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void write_status(const std::string &work, Tree &t, size_t expanded_total, size_t run_expansions,
                  double run_seconds, const std::vector<int> &frontier) {
  std::ofstream out(work + "/status.txt.tmp");
  size_t expanded = 0;
  std::map<int, size_t> by_ply;
  for (const auto &n : t.nodes)
    if (n.expanded) {
      ++expanded;
      if (n.cost < INFINITY)
        by_ply[n.ply]++;
    }
  out << "expanded " << expanded_total << "\nnodes " << t.nodes.size() << "\nthis_run "
      << run_expansions << " in " << std::fixed << std::setprecision(0) << run_seconds
      << " s (" << std::setprecision(1) << run_expansions / std::max(run_seconds, 1.0) * 3600
      << " per hour)\nfrontier " << frontier.size();
  if (!frontier.empty())
    out << " cheapest cost " << std::setprecision(2) << t.nodes[frontier.front()].cost;
  out << "\nexpanded by ply:";
  for (auto [p, c] : by_ply)
    out << " " << p << ":" << c;
  out << "\nroot values:";
  int shown = 0;
  for (const auto &r : t.roots) {
    if (shown++ >= 5)
      break;
    const Node &n = t.nodes[r.node];
    out << "\n  " << r.label << ": " << (n.expanded ? std::to_string(n.value) : "-");
  }
  out << "\n";
  out.close();
  std::rename((work + "/status.txt.tmp").c_str(), (work + "/status.txt").c_str());
}

int run(const std::string &work, const std::string &roots, int workers, Settings s) {
  if (system(("mkdir -p '" + work + "'").c_str()) != 0) {
    std::cerr << "cannot create " << work << std::endl;
    return 1;
  }
  const int lock = open((work + "/lock").c_str(), O_CREAT | O_RDWR, 0644);
  if (lock < 0 || flock(lock, LOCK_EX | LOCK_NB) != 0) {
    std::cerr << "another BookGen runs on " << work << std::endl;
    return 1;
  }
  check_work_settings(work, s);
  if (access(s.engine.c_str(), X_OK) != 0) {
    std::cerr << "engine " << s.engine << " not found (engine=PATH)" << std::endl;
    return 1;
  }
  Tree t;
  load_roots(t, roots);
  const std::string log_path = work + "/expansions.log";
  size_t total = replay_log(t, log_path);
  std::ofstream log(log_path, std::ios::app);
  std::cout << "BookGen: " << t.roots.size() << " roots, " << total
            << " expansions replayed, " << workers << " workers, nodes=" << s.nodes
            << std::endl;

  std::signal(SIGINT, [](int) { stop_requested = true; });
  std::signal(SIGTERM, [](int) { stop_requested = true; });
  std::signal(SIGPIPE, SIG_IGN);

  std::vector<Worker> ws;
  for (int i = 0; i < workers; ++i)
    ws.push_back(spawn(s));

  const double t0 = now_s();
  double last_refresh = -1e9;
  std::vector<int> frontier;
  size_t next = 0, run_done = 0;
  bool sending = true;

  auto refresh = [&]() {
    t.compute_values();
    frontier = t.compute_costs(s);
    next = 0;
    last_refresh = now_s();
    write_status(work, t, total, run_done, now_s() - t0, frontier);
  };
  refresh();

  while (true) {
    if (stop_requested || (s.limit && run_done >= s.limit))
      sending = false;
    // fill the workers (2 positions in flight each)
    if (sending) {
      if (next >= frontier.size() || now_s() - last_refresh > s.refresh)
        refresh();
      for (auto &w : ws) {
        while (w.queue.size() < 2 && next < frontier.size()) {
          const int u = frontier[next++];
          if (t.nodes[u].in_flight || t.nodes[u].expanded)
            continue;
          t.nodes[u].in_flight = true;
          w.queue.push_back(u);
          send_line(w, t.nodes[u].pos.get_fen_string());
        }
      }
    }
    size_t busy = 0;
    for (auto &w : ws)
      busy += w.queue.size();
    if (busy == 0) {
      if (!sending || frontier.empty())
        break;
      continue;
    }
    std::vector<pollfd> fds;
    for (auto &w : ws)
      fds.push_back(pollfd{w.out, POLLIN, 0});
    if (poll(fds.data(), fds.size(), 1000) < 0) {
      if (errno == EINTR)
        continue;
      perror("poll");
      break;
    }
    for (size_t i = 0; i < ws.size(); ++i) {
      if (!(fds[i].revents & (POLLIN | POLLHUP)))
        continue;
      Worker &w = ws[i];
      char buf[65536];
      const ssize_t r = read(w.out, buf, sizeof(buf));
      if (r <= 0) {
        std::cerr << "worker " << w.pid << " ended unexpectedly" << std::endl;
        for (int u : w.queue)
          t.nodes[u].in_flight = false;
        w.queue.clear();
        close(w.in);
        close(w.out);
        waitpid(w.pid, nullptr, 0);
        w = spawn(s);
        continue;
      }
      w.buf.append(buf, r);
      size_t nl;
      while ((nl = w.buf.find('\n')) != std::string::npos) {
        std::string line = w.buf.substr(0, nl);
        w.buf.erase(0, nl + 1);
        if (line.empty() || !std::isdigit((unsigned char)line[0]))
          continue; // banner lines of the engine
        if (w.queue.empty())
          continue;
        const int u = w.queue.front();
        w.queue.erase(w.queue.begin());
        const std::string fen = t.nodes[u].pos.get_fen_string();
        if (!t.apply(u, line)) {
          std::cerr << "bad worker answer for " << fen << ": " << line << std::endl;
          t.nodes[u].in_flight = false;
          continue;
        }
        log << fen << "|" << (long)std::time(nullptr) << "|" << line << "\n";
        log.flush();
        ++total;
        ++run_done;
      }
    }
  }
  log.close();
  for (auto &w : ws) {
    send_line(w, "terminate");
    close(w.in);
    close(w.out);
  }
  for (auto &w : ws)
    waitpid(w.pid, nullptr, 0);
  t.compute_values();
  frontier = t.compute_costs(s);
  write_status(work, t, total, run_done, now_s() - t0, frontier);
  std::cout << "BookGen: stopped after " << run_done << " expansions (" << total
            << " in total)" << std::endl;
  return 0;
}

int status(const std::string &work, const std::string &roots, Settings s) {
  Tree t;
  load_roots(t, roots);
  std::vector<long> times;
  const size_t total = replay_log(t, work + "/expansions.log", &times);
  t.compute_values();
  auto frontier = t.compute_costs(s);
  double rate = 0;
  if (times.size() > 100) {
    std::sort(times.begin(), times.end());
    const size_t k = std::min<size_t>(times.size() - 1, 2000);
    const long span = times.back() - times[times.size() - 1 - k];
    rate = span > 0 ? k * 3600.0 / span : 0;
  }
  std::map<int, size_t> by_ply;
  for (const auto &n : t.nodes)
    if (n.expanded && n.cost < INFINITY)
      by_ply[n.ply]++;
  std::cout << "expansions " << total << ", positions " << t.nodes.size() << ", recent rate "
            << std::fixed << std::setprecision(0) << rate << " per hour\n";
  std::cout << "frontier " << frontier.size();
  if (!frontier.empty())
    std::cout << ", cheapest cost " << std::setprecision(2) << t.nodes[frontier.front()].cost;
  std::cout << "\nexpanded by ply:";
  for (auto [p, c] : by_ply)
    std::cout << " " << p << ":" << c;
  std::cout << "\nroots (value, mover's view):\n";
  for (const auto &r : t.roots) {
    const Node &n = t.nodes[r.node];
    std::cout << "  " << std::setw(6) << (n.expanded ? std::to_string(n.value) : "-") << "  "
              << r.label << "\n";
  }
  return 0;
}

int export_book(const std::string &work, const std::string &roots, const std::string &out,
                Settings s) {
  Tree t;
  load_roots(t, roots);
  const size_t total = replay_log(t, work + "/expansions.log");
  t.compute_values();
  std::vector<book::Entry> entries;
  std::vector<book::BookMove> moves;
  for (size_t u = 0; u < t.nodes.size(); ++u) {
    const Node &n = t.nodes[u];
    if (!n.expanded || n.edges.empty() || t.last_state.size() <= u || t.last_state[u] != 2)
      continue; // not reachable from the roots
    std::vector<book::BookMove> ms;
    for (const auto &e : n.edges) {
      const int v = std::clamp(t.edge_value(e, t.last_state), -32000, 32000);
      ms.push_back(book::BookMove{e.from, e.to, (int16_t)v, e.caps});
    }
    std::stable_sort(ms.begin(), ms.end(), [](auto &a, auto &b) { return a.value > b.value; });
    const int best = ms.front().value;
    book::Entry en = book::key_of(n.pos);
    en.first = (uint32_t)moves.size();
    for (const auto &m : ms) {
      if (m.value < best - s.margin || en.n >= 16)
        break;
      moves.push_back(m);
      en.n++;
    }
    entries.push_back(en);
  }
  book::Header h{};
  h.nodes = s.nodes;
  h.ply_cost = s.ply_cost;
  h.units_per_ply = s.units_per_ply;
  {
    std::ifstream in(work + "/settings.txt");
    std::string key;
    while (in >> key) {
      if (key == "nodes") in >> h.nodes;
      else if (key == "ply_cost") in >> h.ply_cost;
      else if (key == "units_per_ply") in >> h.units_per_ply;
    }
  }
  if (!book::write(out, entries, moves, h)) {
    std::cerr << "cannot write " << out << std::endl;
    return 1;
  }
  std::cout << "exported " << entries.size() << " positions, " << moves.size()
            << " moves (" << total << " expansions) to " << out << std::endl;
  return 0;
}

// one line per reachable node: "fen expanded value cost ply free | child_fen score ..."
// (for checks of the values and costs, Training/scripts/bookgen_check.py)
int dump(const std::string &work, const std::string &roots, Settings s) {
  Tree t;
  load_roots(t, roots);
  replay_log(t, work + "/expansions.log");
  t.compute_values();
  t.compute_costs(s);
  for (const auto &r : t.roots)
    std::cout << "root " << t.nodes[r.node].pos.get_fen_string() << " " << r.free << " " << r.bonus
              << "\n";
  for (size_t u = 0; u < t.nodes.size(); ++u) {
    const Node &n = t.nodes[u];
    if (n.cost == INFINITY)
      continue;
    std::cout << "node " << n.pos.get_fen_string() << " " << n.expanded << " " << n.value << " "
              << std::setprecision(10) << n.cost << " " << n.ply << " " << n.free << " "
              << n.pos.piece_count();
    for (const auto &e : n.edges)
      std::cout << " " << t.nodes[e.child].pos.get_fen_string() << " " << e.score;
    std::cout << "\n";
  }
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  auto usage = []() {
    std::cerr << "usage:\n"
                 "  BookGen run    WORK ROOTS WORKERS [nodes=2000000] [ply_cost=1] "
                 "[units_per_ply=10]\n"
                 "                 [max_ply=60] [min_pieces=12] [max_abs=400] "
                 "[engine=./MainEngine] [hash=64]\n"
                 "                 [refresh=30] [limit=0]\n"
                 "  BookGen status WORK ROOTS\n"
                 "  BookGen export WORK ROOTS OUT.dhbook [margin=50]\n";
    return 1;
  };
  if (argc < 4)
    return usage();
  const std::string cmd = argv[1];
  if (cmd == "run" && argc >= 5)
    return run(argv[2], argv[3], std::stoi(argv[4]), parse_settings(argc, argv, 5));
  if (cmd == "status")
    return status(argv[2], argv[3], parse_settings(argc, argv, 4));
  if (cmd == "dump")
    return dump(argv[2], argv[3], parse_settings(argc, argv, 4));
  if (cmd == "export" && argc >= 5)
    return export_book(argv[2], argv[3], argv[4], parse_settings(argc, argv, 5));
  return usage();
}
