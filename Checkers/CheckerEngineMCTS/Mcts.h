// MCTS (PUCT, as AlphaZero / Lc0) with the transformer net alone: its policy head gives the priors of a
// node's moves, its value head the node's own evaluation (no NNUE; owner, 2026-12-13).
//
//  - A new position without a capture for the side to move waits for the net: value and policy come from
//    one call (Lc0 style) and the simulation that created it is backed up after the batch. The value is
//    tanh(127 * logit / value_scale). Exact values need no net: no legal move (loss), a database position
//    (win / draw / loss, if a tablebase is loaded), a repetition (draw).
//  - Captures are compulsory and the value head is trained on positions without one. A new position whose
//    mover must capture gets the value of its forced capture sequences instead: every option of both sides
//    is played out, the first positions without a capture are evaluated by the value head in the same
//    batch (or are exact), and their minimax value is the node's own evaluation. Those positions are the
//    ones the search reaches next: their results go into the cache, so the nodes created for them later
//    need no second evaluation. The priors of a capture position with several options come from the policy
//    head (it is trained on captures) when the node is visited a second time.
//  - The net requests are collected and evaluated in batches on the GPU (virtual loss keeps the
//    simulations of a batch apart). Nodes with a single legal move need no policy.
//  - Moves that were never visited count as the parent's value minus fpu_reduction * sqrt(policy mass
//    of the moves already visited) (Lc0's "FPU reduction").
//  - The search graph is kept between moves (everything reachable from the position played).
//  - Policy cache: different move orders reach the same position (17-60 % of the policy requests of a
//    1,000-evaluation tree search repeat an earlier one, 50-90 % at 10,000). A fixed-size table
//    position -> priors answers those at once: the simulation goes on instead of waiting for the next
//    GPU call, and a batch holds new positions only.
//
// Statistics (Monte-Carlo graph search, D. Wu, "Monte-Carlo Graph Search from First Principles"; the
// scheme of KataGo, Lc0 calls it DAG search): visit counts live on the edges (how often THIS parent
// chose the move), a node holds its own evaluation v0 and
//       n = 1 + sum of its edges' visits,   q = (v0 - sum of edge visits * q(child)) / n,
// recomputed for the nodes of a simulation's path on the way back. In a tree this is exactly the
// usual running mean of MCTS.
//
// dag = true merges transpositions: one node per (position, set of the positions that can still be
// repeated), found through a hash table. The set = the positions since the last irreversible move (man
// move or capture) on the way to the node, game history included; it is empty after an irreversible
// move, so all transpositions of man moves and captures merge, and king-move transpositions merge when
// the same positions were passed. With the set in the key a repetition draw is a property of the node,
// not of the path (no graph-history interaction), and the graph has no cycles: the search means exactly
// what the tree search means, identical subtrees are just stored once. A simulation that reaches, through
// an edge with fewer visits, a node that was already searched more through other parents stops there:
// it counts the visit and uses the node's value ("catching up", costs no evaluation).
//
// One search thread; the GPU call is synchronous.
#ifndef DH_MCTS_H
#define DH_MCTS_H

#include "Endgame.h"
#include "Move.h"
#include "PolicyNet.h"
#include "Position.h"
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <string>
#include <vector>

// The endgame database of the MCTS engine (Kingsrow WLD, Endgame.h); the alpha-beta engine has its own in
// GameLogic.h, which no MCTS build includes.
inline TableBase tablebase;

struct MctsParams {
  float cpuct = 1.5f;         // exploration: Q + cpuct * prior * sqrt(N parent) / (1 + n)
  // cpuct growing with the parent's visits (AlphaZero / MuZero pseudocode, Lc0's CPuctBase / CPuctFactor):
  // cpuct + cpuct_factor * ln((N + cpuct_base) / cpuct_base); AlphaZero: cpuct 1.25, base 19652, factor 1.
  // cpuct_base 0 = off (constant cpuct)
  float cpuct_base = 0.0f;
  float cpuct_factor = 1.0f;
  float fpu_reduction = 0.3f; // see above
  // test: value only = every root move evaluated once (value head, capture resolution, database), the best by
  // that value is played; no policy in the choice, no deeper search. Default off
  bool value_greedy = false;
  float policy_temp = 1.0f;   // priors = softmax(logits / policy_temp)
  float value_scale = 254.0f; // Q = tanh(eval / value_scale) = 2 * sigmoid(eval / 127) - 1 (the value head's target)
  int batch = 16;             // net evaluations per GPU call the search aims at; the positions behind a new
                              // capture node come on top (the net takes up to PolicyNet::max_batch() per call:
                              // load it with batch + BATCH_HEADROOM)
  int max_collisions = 16;    // simulations per batch that may end at a node already waiting for its policy
  bool cache_check = false;   // test: a cache hit is evaluated anyway and compared with the cached priors
  bool dag = true;            // merge transpositions (see above)
  bool verify = false;        // test: check the whole graph after every search (aborts on an error)
  // proof propagation (MCTS-Solver, Lc0's bounds): every node keeps a lower and an upper bound of its exact
  // result (loss / draw / win, mover's view). Exact nodes (no move, database, repetition, and capture
  // sequences that end in a database win or loss) start with both bounds equal; on the way back a node
  // takes the best of its moves' bounds (a move never linked counts as unknown). A node whose bounds meet is
  // proven: its value is the exact result, simulations stop there, a proven win is played at once, a
  // proven loss only when every move loses.
  bool solver = true; // default since 2026-12-12 (owner; SPRT at 10 ms stopped at +3.9 +- 6.2, 1,858 games)
  // memory: a search stops when its graph has this many nodes (0 = no limit; a node with its moves takes
  // ~250 bytes), and a graph kept from the last search that is more than half of it is dropped first (the
  // cache keeps the net's results)
  uint64_t max_nodes = 0;
  // a search stops after its current batch when *stop is not 0 (CheckerBoard's "play now"; may be null)
  const int *stop = nullptr;
  // capture positions: true (default) = a position with a choice between captures is evaluated by the net
  // itself (value and policy in one evaluation; the value head is trained on such positions), only single
  // forced captures are followed; false = every capture position gets its value from the positions without a
  // capture behind its forced sequences (all options of both sides). SPRT true vs false (10 ms, [0, 2], net
  // step 410,400): H1 +6.9 +- 3.9 (4,396 games)
  bool capture_direct = true;
};

// room in a GPU call beyond MctsParams::batch for the positions behind capture nodes (a batch that overflows
// by one position would otherwise need a second call, which costs almost half of a full one)
constexpr int BATCH_HEADROOM = 8;

struct MctsRootMove {
  Move move{};
  uint32_t visits = 0;
  float prior = 0.0f;
  float q = 0.0f;        // mover's view, -1..1 (0 if never visited)
  bool exact = false;    // the move leads to a position with an exact value (solver: or a proven one)
  int dist = 0;          // solver, proven win / loss: plies to its end, this move included
};

struct MctsResult {
  Move best{};             // empty: no legal move
  bool forced = false;     // the only legal move: played without a search
  float q = 0.0f;          // value of the best move, mover's view
  int score = 0;           // the same in the engine's eval units
  uint64_t evals = 0;      // policy net evaluations (positions)
  uint64_t batches = 0;    // GPU calls
  uint64_t cache_hits = 0; // policy requests answered by the cache
  uint64_t cache_checked = 0; // cache_check: hits compared with a fresh evaluation ...
  float cache_max_diff = 0.0f; // ... and the largest difference of a prior
  uint64_t simulations = 0; // completed simulations of this search
  uint64_t transpositions = 0; // dag: moves that led to a node already in the graph
  uint64_t catchups = 0;   // dag: simulations that ended at a node searched more through other parents
  uint64_t proven = 0;     // solver: proven nodes in the graph at the end (incl. exact ones)
  int root_lo = -1, root_hi = 1; // solver: bounds of the root's exact result (mover's view)
  uint64_t nodes = 0;      // nodes at the end (incl. the reused part)
  uint64_t reused = 0;     // nodes taken over from the previous search
  double depth = 0.0;      // mean depth of this search's simulations
  int seldepth = 0;        // deepest simulation
  double seconds = 0.0;
  double net_seconds = 0.0; // of that: in the net calls
  std::string db_text;     // the move came from the DTW / MTC database (no search): what it says
  std::string verify;      // verify: summary of the graph check
  std::vector<Move> pv;
  std::vector<MctsRootMove> moves; // by visits
};

// square tokens of a position from the mover's view (PolicyNet.h); tokens: 32 values
void position_tokens(const Position &pos, int64_t *tokens);

// Real positions for the back ends' self-checks (PolicyNetOptions::check_tokens): count x 32 tokens from
// random games, always the same ones
std::vector<int64_t> mcts_check_positions(int count);

class Mcts {
public:
  explicit Mcts(PolicyNet &policy_net) : net(policy_net) {}

  MctsParams params;

  // policy cache of this size (0 = none); every entry holds a position and up to CACHE_MOVES priors
  void set_policy_cache(int megabytes);

  void new_game(Position pos); // by value: pos may be position() of the graph that is dropped
  // a move was played on the board (by either side): game history and reuse of the search graph
  void play(const Move &move);
  const Position &position() const { return nodes[root].pos; }

  // time_ms: stop when the next batch would end after it (at least one batch is searched);
  // max_evals: limit of policy evaluations (0 = none); on_progress (may be empty): called about every 0.1 s
  // with the state so far (best move, q, pv, counters; seconds = time so far)
  MctsResult search(int time_ms, uint64_t max_evals, const std::function<void(const MctsResult &)> &on_progress = {});

  // output slot of the value head's logit among the 1024 outputs. From square 0 (row 0) to square 12
  // (row 3): no move can do that (a simple move goes one row, a jump keeps the row parity), in both colours
  // (black to move uses 32 * (31 - f) + (31 - t): 31 -> 19, rows 7 -> 4).
  static constexpr int VALUE_SLOT = 12;
  float value_q(float logit) const; // q = tanh(127 * logit / value_scale), the NNUE's scale
  // test switch --oracle (main.cpp, ValueOracle.h): when set, the values of evaluated positions come from this
  // function instead of the value head: per position the search score (engine units, mover's view), optionally
  // followed by the move count and "from to captures score" per legal move (white's perspective as the policy
  // encoding); with moves the priors come from them too: softmax(score / 20), the training target
  std::function<void(const std::vector<Position> &, std::vector<std::vector<int>> &)> oracle;
  void apply_oracle(const Position &pos, const std::vector<int> &r, float *outputs) const;

  // the 1024 policy logits of a position (checks: --policy_dump)
  const float *policy_logits(const Position &pos);

private:
  struct Edge {
    Move move{};
    float prior = 0.0f;
    uint32_t child = 0; // 0: not linked yet
    uint32_t n = 0;     // completed simulations of this parent through this move
    uint32_t virt = 0;  // simulations of the current batch waiting below this move
  };
  struct Node {
    Position pos{};
    uint64_t sig = 0;     // signature of the positions that can still be repeated (0: none)
    uint32_t edge0 = 0;
    uint16_t num_edges = 0;
    uint16_t rev = 0;     // reversible plies (king moves without capture) right before this position
    uint8_t flags = 0;
    int8_t lo = -1, hi = 1; // solver: bounds of the exact result, mover's view (-1 loss, 0 draw, 1 win)
    uint16_t dist = 0;      // solver, proven win / loss: plies to the end of the proof (database = end)
    float v0 = 0.0f;      // own evaluation (mover's view); the exact value of a terminal node
    float q = 0.0f;       // value: (v0 - sum of edge visits * q(child)) / n
    uint32_t n = 1;       // 1 + sum of the edges' visits
  };

  static constexpr int CACHE_MOVES = 15; // 99.9 % of the positions have at most 15 legal moves
  struct CacheEntry {
    Position pos{};
    uint32_t n = 0; // 0: empty
    float prior[CACHE_MOVES];
    float value = 0.0f;     // the value head's q (mover's view) ...
    bool has_value = false; // ... if the position has no capture (the head is not valid otherwise)
  };
  std::vector<CacheEntry> cache;
  uint64_t cache_hits = 0, cache_checked = 0;
  float cache_max_diff = 0.0f;

  PolicyNet &net;
  std::vector<Node> nodes; // [0] is unused ("no node")
  std::vector<Edge> edges;
  std::vector<uint32_t> table;   // dag: open addressing over (position, sig) -> node; 0 = empty
  uint32_t root = 0;
  std::vector<Position> history; // game positions before the root since the last irreversible move
  int game_rev = 0;              // reversible plies right before the root

  // per search
  std::vector<uint32_t> path;                  // nodes root .. current node of the running simulation
  std::vector<uint32_t> path_edges;            // the edges taken between them
  std::vector<uint32_t> queue;                 // nodes waiting for their policy
  struct Held {                                // a simulation that carries a virtual loss until the flush
    std::vector<uint32_t> nodes, edges;        // its path (root .. parent of the leaf) and the edges taken
    uint32_t leaf = 0;                         // the new node whose value it waits for (0: none)
  };
  std::vector<Held> waiting;
  std::vector<int64_t> tokens;
  std::vector<float> out_buffer;               // net results of a batch that needed several calls
  std::vector<Position> oracle_pos;            // --oracle: the batch's positions that need a value ...
  std::vector<size_t> oracle_slot;             // ... their places in the batch ...
  std::vector<std::vector<int>> oracle_out;    // ... and the searches' answers
  // capture resolution: the positions without a capture behind the captures of this batch's new nodes
  struct Aux {
    Position pos{};
    float q = 0.0f;     // the value head's q, mover's view
    bool known = false; // false: evaluated with this batch
  };
  struct Resolved {
    float q;    // mover's view
    bool exact; // every line ends in "no move" or a database position
    int dist;   // exact win / loss: plies to that end
  };
  std::vector<Aux> aux;
  std::vector<uint32_t> cap_pending;           // nodes waiting for values in aux
  int aux_requests = 0;                        // entries of aux the net has to evaluate
  std::vector<double> wref;                    // verify, tree mode: classic MCTS value sums per node
  uint64_t depth_sum = 0, transpositions = 0, catchups = 0, progress = 0;
  int seldepth = 0;

  enum class Sim { Done, Queued, Collision };

  uint32_t create_node(const Position &pos, uint64_t sig, int rev, bool is_root);
  void reset_root(const Position &pos);
  void rebase(uint32_t new_root);
  bool repeats(const Position &pos, int rev) const;
  uint64_t history_sig() const;
  uint32_t table_find(const Position &pos, uint64_t sig) const;
  void table_insert(uint32_t node);
  void table_rebuild();
  int select_edge(uint32_t node) const;
  void recompute(uint32_t node);
  uint16_t proof_distance(uint32_t node) const;
  Sim simulate();
  void finish(float leaf);
  void finish_path(const std::vector<uint32_t> &pn, const std::vector<uint32_t> &pe, float leaf);
  void hold_path(uint32_t leaf = 0);
  void flush(MctsResult &res);
  void set_priors(uint32_t node, const float *logits);
  bool start_resolution(uint32_t node);
  bool request_leaves(const Position &pos);
  Resolved resolve_captures(const Position &pos) const;
  void apply_resolution(uint32_t node, const Resolved &r);
  void cache_store_leaf(const Position &pos, const float *logits, float value);
  CacheEntry *cache_slot(const Position &pos);
  bool cache_lookup(uint32_t node, bool need_value = false);
  void cache_store(uint32_t node, float value, bool has_value);
  void collect(MctsResult &res) const;
  std::string verify_graph() const;
};

#endif
