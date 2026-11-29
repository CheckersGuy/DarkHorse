//
// Created by Robin on 14.01.2018.
//

#ifndef CHECKERENGINEX_PERFT_H
#define CHECKERENGINEX_PERFT_H

#include "MGenerator.h"
#include "Position.h"
#include <atomic>
#include <cstring>
#include <deque>
#include <functional>
#include <optional>
#include <vector>
namespace Perft {
inline int select_moves = 0;
uint64_t perft_check(Position pos, int depth);

// serial perft with bulk counting (the last ply counts the generated moves)
uint64_t perft_bulk(Position pos, int depth);

struct ParallelResult {
  uint64_t nodes{0};
  double seconds{0.0};
  uint64_t hash_hits{0}, hash_probes{0};
  size_t tasks{0};
  // per root move (divide): move string and its node count
  std::vector<std::pair<std::string, uint64_t>> divide;
};

// multithreaded perft with bulk counting and a shared hash table of subtree
// counts (exact position + depth stored, so no false hits; striped spin locks).
// threads <= 0: hardware concurrency; hash_mb: table size in MB (0 = no table)
ParallelResult perft_parallel(Position pos, int depth, int threads,
                              size_t hash_mb, bool divide = false);

// perft for depth 1, 2, ..., max_depth with one shared table (iterative deepening:
// the table makes the shallower depths cheap); report(depth, result) after each depth
void perft_iterative(Position pos, int max_depth, int threads, size_t hash_mb,
                     bool divide,
                     const std::function<void(int, const ParallelResult &)> &report);

} // namespace Perft
#endif // CHECKERENGINEX_PERFT_H
