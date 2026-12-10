#ifndef BENCH_H
#define BENCH_H
#include <cstddef>
#include <cstdint>
#include <ostream>

// Fixed bench positions: the node count of a search of all of them at depth 16, each from an
// empty TT, is a signature of the engine version (MainEngine --bench, the CheckerBoard DLL's
// dh_bench); the NPS is used to calibrate time controls across machines (see
// Training/bench_parallel.sh). The bench is also the workload of the PGO profile runs
// (CMakeLists.txt).
extern const char *const BENCH_FENS[];
extern const size_t BENCH_FEN_COUNT;

struct BenchResult {
  uint64_t nodes = 0;
  double ms = 0.0; // search time only
};

// searches every bench position to `depth` (single PV, no time limit) with the current nets,
// TT, threads and parameters; the caller sets those up (MainEngine: --hash_size, default 16 MB)
BenchResult run_bench(int depth, size_t max_nodes, std::ostream &out);
#endif
