#include "Mcts.h"

#include "EndgameRoot.h"
#include "MGenerator.h"
#include "MoveListe.h"
#include "types.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <ostream>
#include <random>
#include <sstream>

// messages of the database driver while it opens the files: not shown
void egdb_message_callback(EGDB_MSG_ARG) {}

namespace {

constexpr uint8_t F_POLICY = 1;   // the priors are set (always for a single legal move)
constexpr uint8_t F_PENDING = 2;  // waiting for the policy in the current batch
constexpr uint8_t F_TERMINAL = 4; // exact value, never expanded
constexpr uint8_t F_REP = 8;      // terminal because the position repeats an earlier one (draw)
constexpr uint8_t F_NOVAL = 16;   // the node's own value is not there yet (it comes with the current batch)
constexpr uint8_t F_CAPVAL = 32;  // ... and it comes from the positions behind the node's captures
constexpr int MAX_SIM_PLY = 200;  // a simulation that gets this deep stops with the node's value
constexpr int MAX_REV = 60000;   // reversible plies counted (uint16); repetitions are searched that far back

uint64_t position_hash(const Position &p) {
  uint64_t h = (static_cast<uint64_t>(p.WP) << 32) | p.BP;
  h ^= ((static_cast<uint64_t>(p.K) << 1) | (p.color == BLACK ? 1u : 0u)) * 0x9E3779B97F4A7C15ull;
  h ^= h >> 32;
  h *= 0xD6E8FEB86659FD93ull;
  h ^= h >> 32;
  h *= 0xD6E8FEB86659FD93ull;
  h ^= h >> 32;
  return h;
}

// hash of a node's identity: the position and the signature of its repeatable positions
uint64_t key_hash(const Position &pos, uint64_t sig) {
  uint64_t h = position_hash(pos) + sig * 0x9E3779B97F4A7C15ull;
  h ^= h >> 29;
  h *= 0xBF58476D1CE4E5B9ull;
  h ^= h >> 32;
  return h;
}

// a king move without capture: the only moves after which earlier positions can come back
bool is_reversible(const Position &before, const Move &move) {
  return !move.is_capture() && (move.from & before.K) != 0;
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

} // namespace

// square tokens from the mover's view (PolicyNet.h)
void position_tokens(const Position &pos, int64_t *t) {
  const Position w = pos.color == BLACK ? pos.get_color_flip() : pos;
  for (int s = 0; s < PolicyNet::TOKENS; ++s) {
    const uint32_t m = 1u << s;
    const int king = (w.K & m) ? 1 : 0;
    t[s] = (w.WP & m) ? 1 + king : (w.BP & m) ? 3 + king : 0;
  }
}

std::vector<int64_t> mcts_check_positions(int count) {
  std::vector<int64_t> tokens(static_cast<size_t>(count) * PolicyNet::TOKENS);
  std::mt19937_64 rng(20261212);
  int have = 0;
  while (have < count) {
    Position pos = Position::get_start_position();
    for (int ply = 0; ply < 150 && have < count; ++ply) {
      MoveListe liste;
      get_moves(pos, liste);
      if (liste.length() == 0)
        break;
      if (rng() % 4 == 0)
        position_tokens(pos, &tokens[static_cast<size_t>(have++) * PolicyNet::TOKENS]);
      pos.make_move(liste[static_cast<int>(rng() % static_cast<uint64_t>(liste.length()))]);
    }
  }
  return tokens;
}

float Mcts::value_q(float logit) const {
  return std::tanh(127.0f * logit / params.value_scale);
}

// path = root .. parent of the new position; rev = reversible plies right before it
bool Mcts::repeats(const Position &pos, int rev) const {
  const int plen = static_cast<int>(path.size());
  for (int k = 2; k <= rev; k += 2) { // the position k plies back
    const Position *p;
    if (k <= plen) {
      p = &nodes[path[plen - k]].pos;
    } else {
      const int j = k - plen; // plies before the root
      if (j > static_cast<int>(history.size()))
        break;
      p = &history[history.size() - j];
    }
    if (*p == pos)
      return true;
  }
  return false;
}

// signature of the root's repeatable positions (the game positions since the last irreversible move)
uint64_t Mcts::history_sig() const {
  uint64_t sig = 0;
  for (const Position &p : history)
    sig ^= position_hash(p);
  return sig;
}

uint32_t Mcts::table_find(const Position &pos, uint64_t sig) const {
  if (table.empty())
    return 0;
  const size_t mask = table.size() - 1;
  for (size_t i = key_hash(pos, sig) & mask;; i = (i + 1) & mask) {
    const uint32_t t = table[i];
    if (t == 0)
      return 0;
    if (nodes[t].sig == sig && nodes[t].pos == pos)
      return t;
  }
}

void Mcts::table_rebuild() {
  size_t size = 1024;
  while (size < 4 * nodes.size())
    size *= 2;
  table.assign(size, 0);
  const size_t mask = size - 1;
  for (uint32_t n = 1; n < nodes.size(); ++n) {
    size_t i = key_hash(nodes[n].pos, nodes[n].sig) & mask;
    while (table[i])
      i = (i + 1) & mask;
    table[i] = n;
  }
}

void Mcts::table_insert(uint32_t node) {
  if (!params.dag)
    return;
  if (table.size() < 2 * nodes.size()) { // at most half full
    table_rebuild();                     // includes the new node
    return;
  }
  const size_t mask = table.size() - 1;
  size_t i = key_hash(nodes[node].pos, nodes[node].sig) & mask;
  while (table[i])
    i = (i + 1) & mask;
  table[i] = node;
}

// path = root .. parent (for the repetition test); sig / rev as the parent passes them on
uint32_t Mcts::create_node(const Position &pos, uint64_t sig, int rev, bool is_root) {
  Node nd;
  nd.pos = pos;
  nd.sig = sig;
  nd.rev = static_cast<uint16_t>(std::min(rev, MAX_REV));
  MoveListe liste;
  Position tmp = pos;
  get_moves(tmp, liste);
  if (liste.length() == 0) {
    nd.flags = F_TERMINAL;
    nd.v0 = -1.0f; // the side to move has lost
  } else {
    TB_RESULT tb = TB_RESULT::UNKNOWN;
    if (!is_root && tablebase.loaded())
      tb = tablebase.probe(pos);
    if (tb != TB_RESULT::UNKNOWN) {
      nd.flags = F_TERMINAL;
      nd.v0 = tb == TB_RESULT::WIN ? 1.0f : tb == TB_RESULT::LOSS ? -1.0f : 0.0f;
    } else if (!is_root && repeats(pos, rev)) {
      nd.flags = F_TERMINAL | F_REP;
      nd.v0 = 0.0f;
    } else {
      // the value comes from the net: with the policy for a position without a capture (simulate() queues
      // the node; the root: search()), from the positions behind its captures otherwise (start_resolution())
      // (capture_direct: also with the policy for a position with a choice between captures)
      const bool resolve = liste[0].is_capture() && !(params.capture_direct && liste.length() >= 2);
      nd.flags = resolve ? static_cast<uint8_t>(F_NOVAL | F_CAPVAL) : F_NOVAL;
      nd.v0 = 0.0f;
    }
  }
  if (nd.flags & F_TERMINAL)
    nd.lo = nd.hi = static_cast<int8_t>(nd.v0);
  if (!(nd.flags & F_TERMINAL) || is_root) {
    nd.flags &= static_cast<uint8_t>(~(F_TERMINAL | F_REP));
    nd.lo = -1;
    nd.hi = 1;
    nd.edge0 = static_cast<uint32_t>(edges.size());
    nd.num_edges = static_cast<uint16_t>(liste.length());
    const float uniform = liste.length() ? 1.0f / liste.length() : 0.0f;
    for (int k = 0; k < liste.length(); ++k) {
      Edge e;
      e.move = liste[k];
      e.prior = uniform;
      edges.push_back(e);
    }
    if (liste.length() <= 1)
      nd.flags |= F_POLICY; // a forced move needs no policy
  }
  nd.q = nd.v0;
  nd.n = 1;
  nodes.push_back(nd);
  if (params.verify && !params.dag)
    wref.push_back(nd.v0);
  const uint32_t index = static_cast<uint32_t>(nodes.size() - 1);
  table_insert(index);
  if (!is_root && (nd.flags & F_CAPVAL))
    start_resolution(index); // the root: at the start of its search
  return index;
}

// A node whose mover must capture: its own evaluation is the minimax value of its forced capture sequences
// (see Mcts.h). The positions the value head has to evaluate join the current batch; if there is none
// (exact results, values in the cache) the node has its value at once. Returns whether it has.
bool Mcts::start_resolution(uint32_t node) {
  const Position pos = nodes[node].pos;
  if (request_leaves(pos)) {
    apply_resolution(node, resolve_captures(pos));
    return true;
  }
  cap_pending.push_back(node);
  return false;
}

// Puts every position without a capture behind pos's captures that needs the value head into `aux` (once per
// batch; with its value if the cache has it). True if none of them waits for the net. capture_direct: a
// position with a choice between captures is such a position too (the net evaluates it).
bool Mcts::request_leaves(const Position &pos) {
  MoveListe liste;
  Position tmp = pos;
  get_moves(tmp, liste);
  if (liste.length() == 0)
    return true;
  const bool capture = liste[0].is_capture();
  if (!capture || (params.capture_direct && liste.length() >= 2)) {
    if (!capture && tablebase.loaded() && tablebase.probe(pos) != TB_RESULT::UNKNOWN)
      return true;
    for (const Aux &a : aux)
      if (a.pos == pos)
        return a.known;
    Aux a;
    a.pos = pos;
    const CacheEntry *e = params.cache_check ? nullptr : cache_slot(pos);
    if (e && e->n == static_cast<uint32_t>(liste.length()) && e->pos == pos && e->has_value) {
      a.q = e->value;
      a.known = true;
      ++cache_hits;
    } else {
      ++aux_requests;
    }
    aux.push_back(a);
    return a.known;
  }
  bool known = true;
  for (int k = 0; k < liste.length(); ++k) {
    Position child = pos;
    child.make_move(liste[k]);
    if (!request_leaves(child))
      known = false;
  }
  return known;
}

// Minimax over the forced capture sequences of pos with the values in `aux` (all known by now). Exact if a
// move wins exactly or every move has an exact result.
Mcts::Resolved Mcts::resolve_captures(const Position &pos) const {
  MoveListe liste;
  Position tmp = pos;
  get_moves(tmp, liste);
  if (liste.length() == 0)
    return {-1.0f, true, 0};
  const bool capture = liste[0].is_capture();
  if (!capture || (params.capture_direct && liste.length() >= 2)) {
    if (!capture && tablebase.loaded()) {
      const TB_RESULT tb = tablebase.probe(pos);
      if (tb != TB_RESULT::UNKNOWN)
        return {tb == TB_RESULT::WIN ? 1.0f : tb == TB_RESULT::LOSS ? -1.0f : 0.0f, true, 0};
    }
    for (const Aux &a : aux)
      if (a.known && a.pos == pos)
        return {a.q, false, 0};
    if (params.verify) {
      std::fprintf(stderr, "MCTS VERIFY FAILED: capture resolution without the value of %s\n",
                   pos.get_fen_string().c_str());
      std::abort();
    }
    return {0.0f, false, 0};
  }
  float best = -2.0f;
  bool all_exact = true;
  int win_dist = 1 << 20, loss_dist = 0;
  for (int k = 0; k < liste.length(); ++k) {
    Position child = pos;
    child.make_move(liste[k]);
    const Resolved c = resolve_captures(child);
    const float q = -c.q;
    all_exact = all_exact && c.exact;
    if (c.exact && q >= 1.0f)
      win_dist = std::min(win_dist, 1 + c.dist); // the quickest exact win
    if (c.exact && q <= -1.0f)
      loss_dist = std::max(loss_dist, 1 + c.dist);
    best = std::max(best, q);
  }
  if (win_dist != 1 << 20)
    return {1.0f, true, win_dist};
  if (all_exact)
    return {best, true, best < 0.0f ? loss_dist : 0};
  return {best, false, 0};
}

void Mcts::apply_resolution(uint32_t node, const Resolved &r) {
  Node &nd = nodes[node];
  nd.v0 = nd.q = r.q;
  nd.flags &= static_cast<uint8_t>(~(F_NOVAL | F_CAPVAL));
  if (!wref.empty())
    wref[node] = r.q;
  // solver: an exact result (every capture option of both sides played out to "no move" or a database
  // position) makes the node final: it is never expanded
  if (params.solver && r.exact && node != root) {
    nd.flags |= F_TERMINAL;
    nd.num_edges = 0;
    nd.lo = nd.hi = static_cast<int8_t>(r.q);
    nd.dist = static_cast<uint16_t>(r.dist);
  }
}

void Mcts::reset_root(const Position &pos) {
  nodes.clear();
  edges.clear();
  table.clear();
  wref.clear();
  nodes.emplace_back(); // index 0 = "no node"
  if (params.verify && !params.dag)
    wref.push_back(0.0);
  path.clear();
  path_edges.clear();
  root = create_node(pos, history_sig(), game_rev, true);
}

// keeps what can be reached from new_root (copied into fresh storage, new_root becomes node 1)
void Mcts::rebase(uint32_t new_root) {
  std::vector<uint32_t> map(nodes.size(), 0); // old index -> new index
  std::vector<uint32_t> order{new_root};      // old indices in their new order
  map[new_root] = 1;
  for (size_t i = 0; i < order.size(); ++i) {
    const Node &nd = nodes[order[i]];
    for (uint32_t k = 0; k < nd.num_edges; ++k) {
      const uint32_t c = edges[nd.edge0 + k].child;
      if (c && !map[c]) {
        order.push_back(c);
        map[c] = static_cast<uint32_t>(order.size());
      }
    }
  }
  std::vector<Node> nn;
  std::vector<Edge> ne;
  std::vector<double> nw;
  nn.reserve(order.size() + 1);
  nn.emplace_back();
  if (!wref.empty())
    nw.push_back(0.0);
  for (const uint32_t o : order) {
    Node nd = nodes[o];
    const uint32_t old_e0 = nd.edge0;
    nd.edge0 = static_cast<uint32_t>(ne.size());
    for (uint32_t k = 0; k < nd.num_edges; ++k) {
      Edge e = edges[old_e0 + k];
      e.child = e.child ? map[e.child] : 0;
      ne.push_back(e);
    }
    nn.push_back(nd);
    if (!wref.empty())
      nw.push_back(wref[o]);
  }
  nodes.swap(nn);
  edges.swap(ne);
  wref.swap(nw);
  root = 1;
  table.clear();
  if (params.dag)
    table_rebuild();
}

void Mcts::new_game(Position pos) {
  history.clear();
  game_rev = 0;
  reset_root(pos);
}

void Mcts::play(const Move &move) {
  const Position before = nodes[root].pos;
  const uint64_t before_sig = nodes[root].sig;
  const bool reversible = is_reversible(before, move);
  uint32_t child = 0;
  const Node &r = nodes[root];
  for (uint32_t k = 0; k < r.num_edges; ++k)
    if (edges[r.edge0 + k].move == move)
      child = edges[r.edge0 + k].child;
  Position after = before;
  after.make_move(move);
  if (reversible) {
    history.push_back(before);
    game_rev = std::min(game_rev + 1, MAX_REV);
  } else {
    history.clear(); // nothing before an irreversible move can be repeated
    game_rev = 0;
  }
  // a move the search never tried may still lead to a node of the graph
  if (child == 0 && params.dag)
    child = table_find(after, reversible ? before_sig ^ position_hash(before) : 0);
  if (child && !(nodes[child].flags & F_TERMINAL))
    rebase(child);
  else
    reset_root(after);
}

void Mcts::set_policy_cache(int megabytes) {
  cache.clear();
  cache.shrink_to_fit();
  if (megabytes > 0)
    cache.resize(static_cast<size_t>(megabytes) * 1024 * 1024 / sizeof(CacheEntry));
}

// direct-mapped: a new position replaces the one in its slot
Mcts::CacheEntry *Mcts::cache_slot(const Position &pos) {
  if (cache.empty())
    return nullptr;
  const unsigned __int128 wide = static_cast<unsigned __int128>(position_hash(pos)) * cache.size();
  return &cache[static_cast<size_t>(wide >> 64)];
}

// the priors of a node from the cache (edges are in move-generator order, as when they were stored)
bool Mcts::cache_lookup(uint32_t node, bool need_value) {
  Node &nd = nodes[node];
  const CacheEntry *e = cache_slot(nd.pos);
  if (!e || e->n != nd.num_edges || !(e->pos == nd.pos) || (need_value && !e->has_value))
    return false;
  if (params.cache_check)
    return false; // test: evaluated again and compared in flush()
  for (uint32_t k = 0; k < nd.num_edges; ++k)
    edges[nd.edge0 + k].prior = e->prior[k];
  nd.flags = static_cast<uint8_t>((nd.flags | F_POLICY) & ~F_PENDING);
  if (need_value) {
    nd.v0 = nd.q = e->value;
    nd.flags &= static_cast<uint8_t>(~F_NOVAL);
    if (!wref.empty())
      wref[node] = nd.v0;
  }
  ++cache_hits;
  return true;
}

// a position evaluated for a capture resolution: value and priors for the node the search creates for it
// next (the priors exactly as set_priors() computes them)
void Mcts::cache_store_leaf(const Position &pos, const float *logits, float value) {
  CacheEntry *e = cache_slot(pos);
  if (!e)
    return;
  MoveListe liste;
  Position tmp = pos;
  get_moves(tmp, liste);
  const int n = liste.length();
  if (n == 0 || n > CACHE_MOVES)
    return;
  const bool black = pos.color == BLACK;
  float prior[CACHE_MOVES], mx = -1e30f, sum = 0.0f;
  for (int k = 0; k < n; ++k) {
    prior[k] = logits[liste[k].policy_index_ft(black)] / params.policy_temp;
    mx = std::max(mx, prior[k]);
  }
  for (int k = 0; k < n; ++k) {
    prior[k] = std::exp(prior[k] - mx);
    sum += prior[k];
  }
  e->pos = pos;
  e->n = static_cast<uint32_t>(n);
  e->value = value;
  e->has_value = true;
  for (int k = 0; k < n; ++k)
    e->prior[k] = prior[k] / sum;
}

void Mcts::cache_store(uint32_t node, float value, bool has_value) {
  const Node &nd = nodes[node];
  CacheEntry *e = cache_slot(nd.pos);
  if (!e || nd.num_edges > CACHE_MOVES)
    return;
  if (params.cache_check && e->n == nd.num_edges && e->pos == nd.pos) {
    ++cache_checked;
    for (uint32_t k = 0; k < nd.num_edges; ++k)
      cache_max_diff = std::max(cache_max_diff, std::fabs(e->prior[k] - edges[nd.edge0 + k].prior));
    if (has_value && e->has_value)
      cache_max_diff = std::max(cache_max_diff, std::fabs(e->value - value));
  }
  e->pos = nd.pos;
  e->n = nd.num_edges;
  e->value = value;
  e->has_value = has_value;
  for (uint32_t k = 0; k < nd.num_edges; ++k)
    e->prior[k] = edges[nd.edge0 + k].prior;
}

int Mcts::select_edge(uint32_t node) const {
  const Node &nd = nodes[node];
  if (params.value_greedy && node == root) { // value only: each root move once, in order
    for (uint32_t k = 0; k < nd.num_edges; ++k)
      if (edges[nd.edge0 + k].n + edges[nd.edge0 + k].virt == 0)
        return static_cast<int>(k);
    return 0;
  }
  float visited = 0.0f;
  uint32_t waiting_below = 0;
  for (uint32_t k = 0; k < nd.num_edges; ++k) {
    const Edge &e = edges[nd.edge0 + k];
    if (e.n + e.virt > 0)
      visited += e.prior;
    waiting_below += e.virt;
  }
  const float fpu = nd.q - params.fpu_reduction * std::sqrt(visited);
  const float parent_n = static_cast<float>(nd.n + waiting_below);
  float cpuct = params.cpuct;
  if (params.cpuct_base > 0.0f)
    cpuct += params.cpuct_factor * std::log((parent_n + params.cpuct_base) / params.cpuct_base);
  const float explore = cpuct * std::sqrt(parent_n);
  int best = 0;
  float best_u = -1e30f;
  for (uint32_t k = 0; k < nd.num_edges; ++k) {
    const Edge &e = edges[nd.edge0 + k];
    const uint32_t visits = e.n + e.virt;
    float q = fpu;
    if (visits > 0) { // the child's value is from the opponent's view; a waiting simulation counts as a loss
      const float sum = e.n ? -static_cast<float>(e.n) * nodes[e.child].q : 0.0f;
      q = (sum - static_cast<float>(e.virt)) / static_cast<float>(visits);
    }
    const float u = q + explore * e.prior / (1.0f + static_cast<float>(visits));
    if (u > best_u) {
      best_u = u;
      best = static_cast<int>(k);
    }
  }
  return best;
}

// n and q of a node from its own evaluation and its children's current values
void Mcts::recompute(uint32_t node) {
  Node &nd = nodes[node];
  uint32_t n = 1;
  double sum = nd.v0;
  int lo = -1, hi = -1; // solver: best of the moves' bounds (a move not linked yet: unknown, -1..1)
  for (uint32_t k = 0; k < nd.num_edges; ++k) {
    const Edge &e = edges[nd.edge0 + k];
    if (e.n) {
      n += e.n;
      sum -= static_cast<double>(e.n) * nodes[e.child].q;
    }
    if (e.child) {
      lo = std::max(lo, -static_cast<int>(nodes[e.child].hi));
      hi = std::max(hi, -static_cast<int>(nodes[e.child].lo));
    } else {
      hi = 1;
    }
  }
  nd.n = n;
  nd.q = static_cast<float>(sum / n);
  if (params.solver && nd.num_edges) {
    nd.lo = static_cast<int8_t>(lo);
    nd.hi = static_cast<int8_t>(hi);
    if (lo == hi) {
      nd.q = static_cast<float>(lo); // proven: the exact result instead of the mean
      nd.dist = proof_distance(node);
    }
  }
}

// plies to the end of a proven node's proof (best known): a win by its quickest proven-lost move, a loss by
// its longest move (all are proven wins for the opponent); a draw 0. Database positions count as the end
// (the Linux database has no distances).
uint16_t Mcts::proof_distance(uint32_t node) const {
  const Node &nd = nodes[node];
  if (nd.lo != nd.hi || nd.lo == 0)
    return 0;
  int best = nd.lo > 0 ? 1 << 20 : 0;
  for (uint32_t k = 0; k < nd.num_edges; ++k) {
    const uint32_t c = edges[nd.edge0 + k].child;
    if (!c)
      continue;
    const Node &cn = nodes[c];
    if (nd.lo > 0 && cn.lo == -1 && cn.hi == -1)
      best = std::min(best, 1 + static_cast<int>(cn.dist));
    else if (nd.lo < 0)
      best = std::max(best, 1 + static_cast<int>(cn.dist));
  }
  return static_cast<uint16_t>(std::min(best, 65535));
}

// A simulation is complete: every edge of its path counts one more visit and the nodes above them
// are recomputed, deepest first. leaf = the value the simulation ended with, from the view of the
// node at the end of the last edge (only used for the reference sums of the tree-mode check).
void Mcts::finish(float leaf) {
  finish_path(path, path_edges, leaf);
}

// leaf: value of the position after the last edge, from its mover's view
void Mcts::finish_path(const std::vector<uint32_t> &pn, const std::vector<uint32_t> &pe, float leaf) {
  const size_t depth = pe.size();
  for (size_t i = depth; i-- > 0;) {
    edges[pe[i]].n += 1;
    recompute(pn[i]);
    if (!wref.empty())
      wref[pn[i]] += ((depth - i) & 1) ? -leaf : leaf;
  }
  depth_sum += depth;
  seldepth = std::max(seldepth, static_cast<int>(depth));
}

// the running simulation cannot finish in this batch: its moves count as visited (and lost) until the flush;
// leaf: the new node whose value it backs up then
void Mcts::hold_path(uint32_t leaf) {
  for (uint32_t e : path_edges)
    edges[e].virt += 1;
  waiting.push_back(Held{path, path_edges, leaf});
}

Mcts::Sim Mcts::simulate() {
  path.clear();
  path_edges.clear();
  uint32_t cur = root;
  path.push_back(cur);
  for (;;) {
    const uint8_t flags = nodes[cur].flags;
    if (flags & F_TERMINAL) {
      finish(nodes[cur].v0);
      return Sim::Done;
    }
    if (params.solver && cur != root && nodes[cur].lo == nodes[cur].hi) {
      finish(static_cast<float>(nodes[cur].lo)); // proven: nothing below it can change its value
      return Sim::Done;
    }
    if (static_cast<int>(path.size()) > MAX_SIM_PLY) {
      finish(nodes[cur].q);
      return Sim::Done;
    }
    if (!(flags & F_POLICY)) {
      const bool first = !(flags & F_PENDING);
      // a position evaluated before (the same position with other repeatable positions, or a node
      // dropped earlier): priors from the cache, the simulation goes on
      if (!first || !cache_lookup(cur)) {
        if (first) {
          nodes[cur].flags |= F_PENDING;
          queue.push_back(cur);
        }
        hold_path();
        return first ? Sim::Queued : Sim::Collision;
      }
    }
    const uint32_t ei = nodes[cur].edge0 + static_cast<uint32_t>(select_edge(cur));
    path_edges.push_back(ei);
    uint32_t child = edges[ei].child;
    if (child == 0) {
      const Move move = edges[ei].move;
      const Position parent = nodes[cur].pos;
      Position next = parent;
      next.make_move(move);
      const bool reversible = is_reversible(parent, move);
      const int rev = reversible ? nodes[cur].rev + 1 : 0;
      const uint64_t sig = reversible ? nodes[cur].sig ^ position_hash(parent) : 0;
      child = table_find(next, sig); // 0 in tree mode
      if (child == 0) {
        child = create_node(next, sig, rev, false); // may move the node and edge storage
        edges[ei].child = child;
        ++progress;
        if (nodes[child].flags & F_CAPVAL) { // waits for the positions behind its captures
          hold_path(child);
          return Sim::Queued;
        }
        if (nodes[child].flags & F_NOVAL) {
          if (!cache_lookup(child, true)) { // value and policy from the net: backed up after the batch
            nodes[child].flags |= F_PENDING;
            queue.push_back(child);
            hold_path(child);
            return Sim::Queued;
          }
        }
        finish(nodes[child].v0);
        return Sim::Done;
      }
      edges[ei].child = child; // a transposition: the position is in the graph already
      ++transpositions;
    }
    if (nodes[child].flags & F_NOVAL) { // reached again before its value is there
      hold_path();
      return Sim::Collision;
    }
    if (nodes[child].n > edges[ei].n) {
      // the child was searched more through other parents than through this move: its value already
      // holds more than this parent has used. Count the visit, take the value, go no deeper.
      ++catchups;
      ++progress;
      finish(nodes[child].q);
      return Sim::Done;
    }
    cur = child;
    path.push_back(cur);
  }
}

void Mcts::set_priors(uint32_t node, const float *logits) {
  Node &nd = nodes[node];
  const bool black = nd.pos.color == BLACK;
  float mx = -1e30f;
  for (uint32_t k = 0; k < nd.num_edges; ++k) {
    Edge &e = edges[nd.edge0 + k];
    if (params.verify && e.move.policy_index_ft(black) == VALUE_SLOT) {
      std::cerr << "a move uses the value slot: " << e.move.get_move_as_string() << std::endl;
      std::abort();
    }
    e.prior = logits[e.move.policy_index_ft(black)] / params.policy_temp;
    mx = std::max(mx, e.prior);
  }
  float sum = 0.0f;
  for (uint32_t k = 0; k < nd.num_edges; ++k) {
    Edge &e = edges[nd.edge0 + k];
    e.prior = std::exp(e.prior - mx);
    sum += e.prior;
  }
  for (uint32_t k = 0; k < nd.num_edges; ++k)
    edges[nd.edge0 + k].prior /= sum;
  nd.flags = static_cast<uint8_t>((nd.flags | F_POLICY) & ~F_PENDING);
}

// test switch --oracle: writes a search's answer into a position's net outputs: the value slot gets the logit
// that value_q() turns into tanh(score / value_scale); with move scores every legal move's logit becomes
// score / 20 (mate scores spread by distance as in the training data, Sample.rs policy_score), so the priors
// are the training target softmax(score / 20). Two capture routes with the same from and to share a logit:
// the better score, as in the capture data.
void Mcts::apply_oracle(const Position &pos, const std::vector<int> &r, float *outputs) const {
  outputs[VALUE_SLOT] = static_cast<float>(r[0]) / 127.0f;
  if (r.size() < 2)
    return;
  MoveListe liste;
  Position tmp = pos;
  get_moves(tmp, liste);
  const bool black = pos.color == BLACK;
  const int n = liste.length(), listed = r[1];
  const auto target = [](int s) {
    const int inf = 13000, mate = inf - 256;
    if (std::abs(s) < mate)
      return static_cast<float>(s);
    const float mag = static_cast<float>(inf) - 25.0f * static_cast<float>(inf - std::abs(s));
    return s > 0 ? mag : -mag;
  };
  int seen[64];
  for (int k = 0; k < n && k < 64; ++k) {
    Move m = liste[k];
    const Move sc = black ? m.flipped() : m;
    const int from = static_cast<int>(sc.get_from_index()), to = static_cast<int>(sc.get_to_index());
    int found = -1;
    for (int c = 0; c < listed && found < 0; ++c)
      if (r[2 + 4 * c] == from && r[3 + 4 * c] == to && static_cast<uint32_t>(r[4 + 4 * c]) == sc.captures)
        found = c;
    if (found < 0 || listed != n) {
      std::cerr << "value oracle: the worker's moves do not match the position " << pos.get_fen_string() << std::endl;
      std::abort();
    }
    const float logit = target(r[5 + 4 * found]) / 20.0f;
    const int idx = liste[k].policy_index_ft(black);
    bool again = false;
    for (int j = 0; j < k; ++j)
      again = again || seen[j] == idx;
    outputs[idx] = again ? std::max(outputs[idx], logit) : logit;
    seen[k] = idx;
  }
}

// evaluates the waiting nodes and the positions behind new capture nodes in one batch, gives the capture nodes
// their values and releases the held simulations
void Mcts::flush(MctsResult &res) {
  const int nq = static_cast<int>(queue.size());
  const int n = nq + aux_requests;
  if (n > 0) {
    const size_t T = PolicyNet::TOKENS, O = PolicyNet::OUTPUTS;
    tokens.resize(static_cast<size_t>(n) * T);
    for (int i = 0; i < nq; ++i)
      position_tokens(nodes[queue[i]].pos, &tokens[static_cast<size_t>(i) * T]);
    int at = nq;
    for (const Aux &a : aux)
      if (!a.known)
        position_tokens(a.pos, &tokens[static_cast<size_t>(at++) * T]);
    const auto t_net = std::chrono::steady_clock::now();
    // the positions behind a capture node come on top of the batch: more than the net takes per call goes in
    // several calls
    const int part = std::max(1, net.max_batch());
    const float *out;
    if (n <= part) {
      out = net.evaluate(tokens.data(), n);
      res.batches += 1;
    } else {
      out_buffer.resize(static_cast<size_t>(n) * O);
      for (int start = 0; start < n; start += part) {
        const int m = std::min(part, n - start);
        const float *o = net.evaluate(&tokens[static_cast<size_t>(start) * T], m);
        std::copy(o, o + static_cast<size_t>(m) * O, &out_buffer[static_cast<size_t>(start) * O]);
        res.batches += 1;
      }
      out = out_buffer.data();
    }
    res.net_seconds += seconds_since(t_net);
    // the value head is used for positions without a capture (capture_direct: and for those with a choice
    // between captures); any other capture node gets its value below
    const auto is_quiet = [&](uint32_t node) {
      return nodes[node].num_edges && (!edges[nodes[node].edge0].move.is_capture() ||
                                       (params.capture_direct && nodes[node].num_edges >= 2));
    };
    if (oracle) { // test switch: these positions' values (and policy) from external searches, written into a
                  // copy of the net's outputs; everything below is unchanged
      if (out != out_buffer.data()) {
        out_buffer.assign(out, out + static_cast<size_t>(n) * O);
        out = out_buffer.data();
      }
      oracle_pos.clear();
      oracle_slot.clear();
      for (int i = 0; i < nq; ++i)
        if (is_quiet(queue[i])) {
          oracle_pos.push_back(nodes[queue[i]].pos);
          oracle_slot.push_back(static_cast<size_t>(i));
        }
      size_t slot = static_cast<size_t>(nq);
      for (const Aux &a : aux)
        if (!a.known) {
          oracle_pos.push_back(a.pos);
          oracle_slot.push_back(slot++);
        }
      oracle(oracle_pos, oracle_out);
      for (size_t j = 0; j < oracle_pos.size(); ++j)
        apply_oracle(oracle_pos[j], oracle_out[j], &out_buffer[oracle_slot[j] * O]);
    }
    for (int i = 0; i < nq; ++i) {
      const float *o = out + static_cast<size_t>(i) * O;
      const uint32_t node = queue[i];
      set_priors(node, o);
      const bool quiet = is_quiet(node);
      const float v = quiet ? value_q(o[VALUE_SLOT]) : 0.0f;
      if (quiet && (nodes[node].flags & F_NOVAL)) {
        nodes[node].v0 = nodes[node].q = v;
        nodes[node].flags &= static_cast<uint8_t>(~F_NOVAL);
        if (!wref.empty())
          wref[node] = v;
      }
      cache_store(node, v, quiet);
    }
    at = nq;
    for (Aux &a : aux)
      if (!a.known) {
        const float *o = out + static_cast<size_t>(at++) * O;
        a.q = value_q(o[VALUE_SLOT]);
        a.known = true;
        cache_store_leaf(a.pos, o, a.q);
      }
    res.evals += static_cast<uint64_t>(n);
  }
  for (const uint32_t node : cap_pending)
    apply_resolution(node, resolve_captures(nodes[node].pos));
  queue.clear();
  aux.clear();
  cap_pending.clear();
  aux_requests = 0;
  for (const auto &held : waiting)
    for (uint32_t e : held.edges)
      edges[e].virt -= 1;
  for (const auto &held : waiting)
    if (held.leaf) { // the simulation that created the node ends now
      finish_path(held.nodes, held.edges, nodes[held.leaf].v0);
      ++res.simulations;
    }
  waiting.clear();
}

const float *Mcts::policy_logits(const Position &pos) {
  tokens.resize(PolicyNet::TOKENS);
  position_tokens(pos, tokens.data());
  return net.evaluate(tokens.data(), 1);
}

// best move, principal variation and the root's move table
void Mcts::collect(MctsResult &res) const {
  const Node &r = nodes[root];
  res.moves.clear();
  for (uint32_t k = 0; k < r.num_edges; ++k) {
    const Edge &e = edges[r.edge0 + k];
    MctsRootMove m;
    m.move = e.move;
    m.prior = e.prior;
    m.visits = e.n;
    if (e.child) {
      const Node &c = nodes[e.child];
      m.q = e.n ? -c.q : 0.0f;
      m.exact = (c.flags & F_TERMINAL) != 0 || (params.solver && c.lo == c.hi);
      if (params.solver && c.lo == c.hi) {
        m.q = static_cast<float>(-c.lo); // proven: the exact result, also when not visited through this move
        m.dist = 1 + c.dist;
      }
    }
    res.moves.push_back(m);
  }
  // most visits; an exact win at once; never-visited moves by their prior (solver: a proven loss only if
  // every move loses)
  const bool solver = params.solver;
  std::stable_sort(res.moves.begin(), res.moves.end(), [solver](const MctsRootMove &a, const MctsRootMove &b) {
    const bool wa = a.exact && (a.visits || solver) && a.q >= 1.0f, wb = b.exact && (b.visits || solver) && b.q >= 1.0f;
    if (wa != wb)
      return wa;
    if (solver && wa && a.dist != b.dist)
      return a.dist < b.dist; // the quickest proven win
    if (solver) {
      const bool la = a.exact && a.q <= -1.0f, lb = b.exact && b.q <= -1.0f;
      if (la != lb)
        return lb;
      if (la && a.dist != b.dist)
        return a.dist > b.dist; // every move loses: the longest resistance
    }
    if (a.visits != b.visits)
      return a.visits > b.visits;
    if (a.visits && a.q != b.q)
      return a.q > b.q;
    return a.prior > b.prior;
  });
  res.pv.clear();
  res.nodes = nodes.size() - 1;
  res.proven = 0;
  res.root_lo = r.lo;
  res.root_hi = r.hi;
  if (solver)
    for (uint32_t i = 1; i < nodes.size(); ++i)
      res.proven += nodes[i].lo == nodes[i].hi;
  if (res.moves.empty())
    return;
  res.best = res.moves[0].move;
  if (res.moves[0].visits || (solver && res.moves[0].exact)) {
    res.q = res.moves[0].q;
  } else {
    // never searched from here (a forced move played at once): the value of the position after the move if
    // the graph knows it through another line, else the root's own
    res.q = r.q;
    for (uint32_t k = 0; k < r.num_edges; ++k) {
      const Edge &e = edges[r.edge0 + k];
      if (e.move == res.best && e.child && nodes[e.child].n > 1)
        res.q = -nodes[e.child].q;
    }
  }
  res.score = static_cast<int>(
      std::lround(params.value_scale * std::atanh(std::clamp(res.q, -0.9999f, 0.9999f))));
  // principal variation: the most visited moves
  res.pv.push_back(res.best);
  uint32_t cur = 0;
  for (uint32_t k = 0; k < r.num_edges; ++k)
    if (edges[r.edge0 + k].move == res.best)
      cur = edges[r.edge0 + k].child;
  while (cur && res.pv.size() < 40) {
    const Node &nd = nodes[cur];
    uint32_t best_child = 0, best_n = 0;
    Move best_move{};
    for (uint32_t k = 0; k < nd.num_edges; ++k) {
      const Edge &e = edges[nd.edge0 + k];
      if (e.child && e.n > best_n) {
        best_n = e.n;
        best_child = e.child;
        best_move = e.move;
      }
    }
    if (!best_child)
      break;
    res.pv.push_back(best_move);
    cur = best_child;
  }
}

// Test (--verify 1): walks the whole graph and checks what must hold after a search. Aborts with a
// message on the first error; returns a summary line.
//  - every node: n = 1 + its edges' visits; no simulation left waiting; priors sum to 1; a terminal
//    node has no visited move;
//  - every linked move: the child's position is the parent's position after the move, its signature
//    and its count of reversible plies are what the parent passes on, and the edge has at most the
//    child's visits (a child is never searched less than one of its parents asked for);
//  - the set of repeatable positions of a node is the same along EVERY path to it (computed exactly, as
//    sets of positions, not by the signature), a repetition node's position is in its set, no other
//    node's is; no cycle; every node is reachable from the root;
//  - dag: the table finds every node under its own key (so no two nodes share a key);
//  - tree mode: every node's q equals the classic MCTS mean (sum of the backed-up values / visits),
//    kept separately during the search.
std::string Mcts::verify_graph() const {
  const auto fail = [&](uint32_t node, const std::string &what) {
    std::fprintf(stderr, "MCTS VERIFY FAILED at node %u (%s, %d reversible plies; game: %zu positions since the "
                 "last irreversible move): %s\n", node,
                 node < nodes.size() ? nodes[node].pos.get_fen_string().c_str() : "?",
                 node < nodes.size() ? static_cast<int>(nodes[node].rev) : -1, history.size(), what.c_str());
    std::abort();
  };
  using Key = std::array<uint32_t, 4>;
  const auto key = [](const Position &p) { return Key{p.WP, p.BP, p.K, p.color == BLACK ? 1u : 0u}; };

  if (!waiting.empty() || !queue.empty() || !aux.empty() || !cap_pending.empty() || aux_requests)
    fail(root, "simulations still waiting");
  for (uint32_t i = 1; i < nodes.size(); ++i)
    if (nodes[i].flags & (F_NOVAL | F_CAPVAL | F_PENDING))
      fail(i, "node still waiting for the net");
  if (nodes[root].sig != history_sig())
    fail(root, "root signature differs from the game history");
  if (nodes[root].flags & F_TERMINAL)
    fail(root, "terminal root");

  for (uint32_t i = 1; i < nodes.size(); ++i) {
    const Node &nd = nodes[i];
    uint32_t n = 1;
    float prior_sum = 0.0f;
    for (uint32_t k = 0; k < nd.num_edges; ++k) {
      const Edge &e = edges[nd.edge0 + k];
      n += e.n;
      prior_sum += e.prior;
      if (e.virt)
        fail(i, "virtual loss left on a move");
      if (e.n && !e.child)
        fail(i, "visited move without a child");
    }
    if (nd.n != n)
      fail(i, "n differs from 1 + the moves' visits");
    if (nd.flags & F_PENDING)
      fail(i, "still waiting for its policy");
    if ((nd.flags & F_TERMINAL) && (nd.num_edges || nd.q != nd.v0))
      fail(i, "terminal node with moves or a changed value");
    if (!(nd.flags & F_TERMINAL) && nd.num_edges == 0)
      fail(i, "node without moves that is not terminal");
    if (nd.num_edges && std::fabs(prior_sum - 1.0f) > 1e-3f)
      fail(i, "priors do not sum to 1");
    if (!(std::fabs(nd.q) <= 1.0001f))
      fail(i, "value outside -1..1");
    if (params.dag && table_find(nd.pos, nd.sig) != i)
      fail(i, "the table does not find the node under its key");
    if (params.solver) {
      if (nd.lo > nd.hi)
        fail(i, "lower bound above the upper bound");
      if (nd.flags & F_TERMINAL) {
        if (nd.lo != nd.v0 || nd.hi != nd.v0)
          fail(i, "exact node whose bounds are not its value");
      } else {
        // a node is updated when a simulation passes it, so through another parent its moves may have
        // been proven since: its bounds may be looser than its moves give, never tighter (that is the
        // proof: by induction down to exact nodes)
        int lo = -1, hi = -1;
        for (uint32_t k = 0; k < nd.num_edges; ++k) {
          const Edge &e = edges[nd.edge0 + k];
          lo = std::max(lo, e.child ? -static_cast<int>(nodes[e.child].hi) : -1);
          hi = std::max(hi, e.child ? -static_cast<int>(nodes[e.child].lo) : 1);
        }
        if (nd.lo > lo || nd.hi < hi)
          fail(i, "bounds tighter than its moves give: proven without proof");
        if (nd.lo == nd.hi && nd.q != nd.lo)
          fail(i, "proven node whose value is not the exact result");
        // distances only shrink as better proofs are found: never shorter than the moves give now
        if (nd.lo == nd.hi && nd.lo != 0 && nd.dist < proof_distance(i))
          fail(i, "proof distance shorter than its moves give");
        if (nd.lo == nd.hi && nd.lo != 0 && nd.dist == 0)
          fail(i, "proven win or loss without a distance");
      }
    } else if (nd.lo != (nd.flags & F_TERMINAL ? static_cast<int>(nd.v0) : -1) ||
               nd.hi != (nd.flags & F_TERMINAL ? static_cast<int>(nd.v0) : 1)) {
      fail(i, "bounds changed without the solver");
    }
  }

  // exact sets of repeatable positions, compared along every edge; cycles; reachability
  std::vector<std::vector<Key>> sets(nodes.size());
  std::vector<uint8_t> state(nodes.size(), 0); // 0 not seen, 1 on the stack, 2 done
  std::vector<uint32_t> parents(nodes.size(), 0);
  for (const Position &p : history)
    sets[root].push_back(key(p));
  std::sort(sets[root].begin(), sets[root].end());
  std::vector<std::pair<uint32_t, uint32_t>> stack{{root, 0u}}; // node, next move
  state[root] = 1;
  size_t reached = 1, linked = 0;
  while (!stack.empty()) {
    const uint32_t p = stack.back().first;
    const uint32_t k = stack.back().second;
    const Node &pn = nodes[p];
    if (k == pn.num_edges) {
      state[p] = 2;
      stack.pop_back();
      continue;
    }
    stack.back().second += 1;
    const Edge &e = edges[pn.edge0 + k];
    if (!e.child)
      continue;
    ++linked;
    const uint32_t c = e.child;
    const Node &cn = nodes[c];
    Position next = pn.pos;
    next.make_move(e.move);
    if (!(next == cn.pos))
      fail(c, "position differs from the parent's position after the move");
    const bool reversible = is_reversible(pn.pos, e.move);
    if (cn.sig != (reversible ? pn.sig ^ position_hash(pn.pos) : 0))
      fail(c, "signature differs from what the parent passes on");
    if (cn.rev != (reversible ? std::min<int>(pn.rev + 1, MAX_REV) : 0))
      fail(c, "count of reversible plies differs from what the parent passes on");
    // (simulations end at exact and proven nodes without counting a visit there)
    if (!(cn.flags & F_TERMINAL) && !(params.solver && cn.lo == cn.hi) && e.n > cn.n)
      fail(c, "a move has more visits than its child");
    std::vector<Key> expected;
    if (reversible) {
      expected = sets[p];
      const Key pk = key(pn.pos);
      expected.insert(std::upper_bound(expected.begin(), expected.end(), pk), pk);
    }
    ++parents[c];
    if (state[c] == 1)
      fail(c, "cycle");
    if (state[c] == 2) {
      if (sets[c] != expected)
        fail(c, "reached with different sets of repeatable positions");
      continue;
    }
    sets[c] = std::move(expected);
    state[c] = 1;
    ++reached;
    const bool in_set = std::binary_search(sets[c].begin(), sets[c].end(), key(cn.pos));
    if ((cn.flags & F_REP) && !in_set)
      fail(c, "repetition node whose position is not among its repeatable positions");
    if (!(cn.flags & F_TERMINAL) && in_set)
      fail(c, "a repeated position that is not a repetition node");
    stack.emplace_back(c, 0u);
  }
  if (reached != nodes.size() - 1)
    fail(root, "nodes that cannot be reached from the root");

  size_t shared = 0;
  for (uint32_t i = 1; i < nodes.size(); ++i)
    shared += parents[i] > 1;
  if (!params.dag && shared)
    fail(root, "tree mode with a shared node");

  std::ostringstream out;
  out << "verify ok: " << nodes.size() - 1 << " nodes, " << linked << " linked moves, " << shared
      << " nodes with several parents";
  if (!wref.empty() && !params.solver) { // the solver replaces means by exact results: no classic mean
    double worst = 0.0;
    for (uint32_t i = 1; i < nodes.size(); ++i) {
      if (nodes[i].flags & F_TERMINAL)
        continue;
      const double diff = std::fabs(nodes[i].q - wref[i] / nodes[i].n);
      if (diff > 1e-4)
        fail(i, "q differs from the classic MCTS mean by " + std::to_string(diff));
      worst = std::max(worst, diff);
    }
    out << ", largest |q - classic MCTS mean| " << worst;
  }
  return out.str();
}

MctsResult Mcts::search(int time_ms, uint64_t max_evals, const std::function<void(const MctsResult &)> &on_progress) {
  const auto t0 = std::chrono::steady_clock::now();
  MctsResult res;
  res.reused = nodes.size() - 1;
  depth_sum = 0;
  seldepth = 0;
  transpositions = catchups = progress = 0;
  queue.clear();
  waiting.clear();
  aux.clear();
  cap_pending.clear();
  aux_requests = 0;
  const uint16_t root_moves = nodes[root].num_edges;
  if (root_moves == 0)
    return res; // no legal move
  if (root_moves == 1) { // forced: played at once (the graph below is kept)
    collect(res);
    res.forced = true;
    res.seconds = seconds_since(t0);
    return res;
  }
  // a won or lost root in the DTW / MTC database (also for the pure policy player): the move to the position with
  // the shortest win or the longest loss, no net evaluation
  if (tablebase.aux_handle) {
    const int db_ms = max_evals ? 2000 : std::clamp(time_ms / 2, 1, 2000);
    if (const auto db = db_root_move(tablebase, nodes[root].pos, db_ms, params.stop)) {
      const bool win = db->result == TB_RESULT::WIN;
      res.best = db->move;
      res.pv = {db->move};
      res.q = win ? 1.0f : -1.0f;
      res.score = db->score;
      res.root_lo = res.root_hi = win ? 1 : -1;
      res.db_text = db->text;
      res.nodes = nodes.size() - 1;
      res.seconds = seconds_since(t0);
      return res;
    }
  }
  cache_hits = cache_checked = 0;
  cache_max_diff = 0.0f;
  if (params.max_nodes && nodes.size() > params.max_nodes / 2) {
    // the graph kept from the last search leaves too little room: start again (the cache has the net's results)
    const Position pos = nodes[root].pos;
    reset_root(pos);
    res.reused = 0;
  }
  // a new root: its priors and its own value (a root kept from the last search has both)
  if (nodes[root].flags & F_CAPVAL)
    start_resolution(root);
  const bool root_value = (nodes[root].flags & (F_NOVAL | F_CAPVAL)) == F_NOVAL; // comes with the policy
  if ((!(nodes[root].flags & F_POLICY) || root_value) && !cache_lookup(root, root_value)) {
    nodes[root].flags |= F_PENDING;
    queue.push_back(root);
  }
  if (!queue.empty() || !cap_pending.empty())
    flush(res);
  const double budget = time_ms / 1000.0;
  const int batch = std::max(1, params.batch);
  const uint64_t sim_cap = 8ull * batch + 32; // simulations per round that need no policy
  double round_time = 0.0, last_info = 0.0;
  int rounds = 0, idle_rounds = 0;
  for (;;) {
    const double elapsed = seconds_since(t0);
    if (rounds > 0 && elapsed + 1.1 * round_time >= budget) // the next GPU call would end after the time
      break;
    if (max_evals && res.evals >= max_evals)
      break;
    if (params.value_greedy && rounds > 0 && queue.empty() && aux_requests == 0) {
      const Node &r = nodes[root];
      bool all = true;
      for (uint32_t k = 0; k < r.num_edges; ++k)
        all = all && edges[r.edge0 + k].n > 0;
      if (all)
        break;
    }
    if (rounds > 0 && params.stop && *static_cast<const volatile int *>(params.stop))
      break;
    if (rounds > 0 && params.max_nodes && nodes.size() >= params.max_nodes)
      break;
    const uint64_t want = max_evals ? std::min<uint64_t>(batch, max_evals - res.evals) : batch;
    const uint64_t progress_before = progress;
    uint64_t done = 0;
    int collisions = 0;
    auto all_root_moves_started = [&]() {
      const Node &r = nodes[root];
      for (uint32_t k = 0; k < r.num_edges; ++k)
        if (edges[r.edge0 + k].n + edges[r.edge0 + k].virt == 0)
          return false;
      return true;
    };
    while (queue.size() + static_cast<size_t>(aux_requests) < want && collisions <= params.max_collisions &&
           done < sim_cap) {
      if (params.value_greedy && all_root_moves_started())
        break;
      const Sim s = simulate();
      if (s == Sim::Done)
        ++done;
      else if (s == Sim::Collision)
        ++collisions;
    }
    ++rounds;
    res.simulations += done;
    const bool evaluated = !queue.empty();
    flush(res);
    const double now = seconds_since(t0);
    if (evaluated) {
      round_time = round_time == 0.0 ? now - elapsed : 0.7 * round_time + 0.3 * (now - elapsed);
      idle_rounds = 0;
    } else {
      // no policy needed. A graph that no longer grows (no new node, nothing to catch up: only exact
      // values are revisited) is finished
      idle_rounds = progress == progress_before ? idle_rounds + 1 : 0;
      if (idle_rounds >= 4 || now >= budget)
        break;
    }
    if (on_progress && now - last_info >= 0.1) {
      last_info = now;
      collect(res);
      res.cache_hits = cache_hits;
      res.depth = res.simulations ? static_cast<double>(depth_sum) / static_cast<double>(res.simulations) : 0.0;
      res.seldepth = seldepth;
      res.seconds = now;
      on_progress(res);
    }
  }
  collect(res);
  if (max_evals == 1 && !res.moves.empty()) {
    // the pure policy player in a drawn (or won) database position: its favourite among the moves that keep the
    // result (a search sees the database results of the moves by itself)
    const DbKeep keep = db_keep_moves(tablebase, nodes[root].pos, 2000, params.stop);
    const auto kept = [&](const MctsRootMove &m) {
      return std::find(keep.moves.begin(), keep.moves.end(), m.move) != keep.moves.end();
    };
    if (const auto it = std::find_if(res.moves.begin(), res.moves.end(), kept); it != res.moves.end()) {
      const bool win = keep.result == TB_RESULT::WIN;
      res.db_text = std::string("WLD database: ") + (win ? "win" : "draw") + ", policy move among the " +
                    std::to_string(keep.moves.size()) + " of " + std::to_string(res.moves.size()) + " that keep it";
      std::rotate(res.moves.begin(), it, it + 1);
      res.best = res.moves[0].move;
      res.pv = {res.best};
      res.q = win ? 1.0f : 0.0f;
      res.score = win ? -tbloss(0) : 0;
      res.root_lo = res.root_hi = win ? 1 : 0;
    }
  }
  res.cache_hits = cache_hits;
  res.cache_checked = cache_checked;
  res.cache_max_diff = cache_max_diff;
  res.transpositions = transpositions;
  res.catchups = catchups;
  res.depth = res.simulations ? static_cast<double>(depth_sum) / static_cast<double>(res.simulations) : 0.0;
  res.seldepth = seldepth;
  if (params.verify)
    res.verify = verify_graph();
  res.seconds = seconds_since(t0);
  return res;
}
