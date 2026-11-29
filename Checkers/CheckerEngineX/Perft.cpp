//
// Created by Robin on 14.01.2018.
//

#include <functional>
#include "Perft.h"
#include "Bits.h"
#include <chrono>
#include <memory>
#include <string>
#include <thread>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace Perft {

uint64_t perft_check(Position pos, int depth) {
  MoveListe liste;
  get_moves(pos, liste);
  if (depth == 0) {
    return 1;
  }
  uint64_t counter = 0;

  for (int i = 0; i < liste.length(); ++i) {
    Position copy = pos;
    copy.make_move(liste[i]);
    counter += perft_check(copy, depth - 1);
  }

  return counter;
}

uint64_t perft_bulk(Position pos, int depth) {
  if (depth == 0)
    return 1;
  MoveListe liste;
  get_moves(pos, liste);
  if (depth == 1)
    return static_cast<uint64_t>(liste.length());
  uint64_t counter = 0;
  for (int i = 0; i < liste.length(); ++i) {
    Position copy = pos;
    copy.make_move(liste[i]);
    counter += perft_bulk(copy, depth - 1);
  }
  return counter;
}

namespace {

inline uint64_t mix64(uint64_t x) { // splitmix64 finalizer
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ull;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebull;
  x ^= x >> 31;
  return x;
}

inline uint64_t position_key(const Position &p) {
  const uint64_t a = (uint64_t(p.WP) << 32) | p.BP;
  const uint64_t b = (uint64_t(p.K) << 1) | (p.color == BLACK ? 1u : 0u);
  return mix64(a ^ mix64(b + 0x9e3779b97f4a7c15ull));
}

struct SpinLock {
  std::atomic_flag flag = ATOMIC_FLAG_INIT;
  void lock() {
    while (flag.test_and_set(std::memory_order_acquire)) {
#if defined(__x86_64__) || defined(_M_X64)
      _mm_pause();
#endif
    }
  }
  void unlock() { flag.clear(std::memory_order_release); }
};

// one entry = the full position (exact match, no false hits), the remaining depth
// and the subtree count; 24 bytes
struct Entry {
  uint32_t WP{0}, BP{0}, K{0};
  uint8_t color{0}, depth{0}; // depth 0 = empty (only depth >= 2 is stored)
  uint16_t pad{0};
  uint64_t count{0};
};

// bucket of two: slot 0 keeps the deeper subtree, slot 1 is always replaced
struct Bucket {
  Entry e[2];
};

class Table {
public:
  explicit Table(size_t mb) {
    size_t n = 1;
    const size_t want = std::max<size_t>(1, mb * 1024 * 1024 / sizeof(Bucket));
    while (n * 2 <= want)
      n *= 2;
    buckets = std::make_unique<Bucket[]>(n);
    mask = n - 1;
  }

  bool probe(const Position &p, int depth, uint64_t &count) {
    const uint64_t key = position_key(p);
    Bucket &b = buckets[key & mask];
    SpinLock &l = locks[(key & mask) & (NLOCKS - 1)]; // same bucket -> same lock
    l.lock();
    for (const Entry &e : b.e) {
      if (e.depth == depth && e.WP == p.WP && e.BP == p.BP && e.K == p.K &&
          e.color == color_bit(p)) {
        count = e.count;
        l.unlock();
        return true;
      }
    }
    l.unlock();
    return false;
  }

  void store(const Position &p, int depth, uint64_t count) {
    const uint64_t key = position_key(p);
    Bucket &b = buckets[key & mask];
    SpinLock &l = locks[(key & mask) & (NLOCKS - 1)]; // same bucket -> same lock
    const Entry ne{p.WP, p.BP, p.K, color_bit(p), static_cast<uint8_t>(depth), 0, count};
    l.lock();
    if (depth >= b.e[0].depth) {
      b.e[1] = b.e[0]; // the old deep entry gets a second chance in the replace slot
      b.e[0] = ne;
    } else {
      b.e[1] = ne;
    }
    l.unlock();
  }

private:
  static uint8_t color_bit(const Position &p) { return p.color == BLACK ? 1 : 2; }
  static constexpr size_t NLOCKS = 1 << 14; // striped locks: threads rarely wait
  std::unique_ptr<Bucket[]> buckets;
  size_t mask{0};
  SpinLock locks[NLOCKS];
};

struct Stats {
  uint64_t hits{0}, probes{0};
};

uint64_t perft_hash(Position pos, int depth, Table *table, Stats &st) {
  if (depth == 0)
    return 1;
  MoveListe liste;
  get_moves(pos, liste);
  if (depth == 1)
    return static_cast<uint64_t>(liste.length()); // bulk counting
  uint64_t cached;
  if (table) {
    ++st.probes;
    if (table->probe(pos, depth, cached)) {
      ++st.hits;
      return cached;
    }
  }
  uint64_t counter = 0;
  for (int i = 0; i < liste.length(); ++i) {
    Position copy = pos;
    copy.make_move(liste[i]);
    counter += perft_hash(copy, depth - 1, table, st);
  }
  if (table)
    table->store(pos, depth, counter);
  return counter;
}

struct Task {
  Position pos;
  int depth;
  int root; // index of the root move (divide)
};

} // namespace

namespace {
ParallelResult perft_run(Position pos, int depth, int threads, Table *shared,
                         size_t hash_mb, bool divide);
}

ParallelResult perft_parallel(Position pos, int depth, int threads,
                              size_t hash_mb, bool divide) {
  return perft_run(pos, depth, threads, nullptr, hash_mb, divide);
}

void perft_iterative(Position pos, int max_depth, int threads, size_t hash_mb,
                     bool divide,
                     const std::function<void(int, const ParallelResult &)> &report) {
  // one table for all depths: its entries (exact position + depth) stay valid,
  // so the shallower iterations cost little and fill the table for the next one
  std::unique_ptr<Table> table;
  if (hash_mb > 0)
    table = std::make_unique<Table>(hash_mb);
  for (int d = 1; d <= max_depth; ++d)
    report(d, perft_run(pos, d, threads, table.get(), hash_mb, divide));
}

namespace {
ParallelResult perft_run(Position pos, int depth, int threads, Table *shared,
                         size_t hash_mb, bool divide) {
  const auto t0 = std::chrono::steady_clock::now();
  ParallelResult res;
  if (threads <= 0)
    threads = std::max(1u, std::thread::hardware_concurrency());
  if (depth <= 0) {
    res.nodes = 1;
    return res;
  }
  MoveListe root;
  get_moves(pos, root);
  for (int i = 0; i < root.length(); ++i)
    res.divide.emplace_back(root[i].get_move_as_string(), 0);
  if (depth == 1) {
    res.nodes = root.length();
    for (auto &d : res.divide)
      d.second = 1;
    res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
  }

  // split the tree until there are enough tasks for all threads (more tasks than
  // threads balance the load; the shared table removes the duplicate work)
  std::vector<Task> tasks;
  for (int i = 0; i < root.length(); ++i) {
    Position c = pos;
    c.make_move(root[i]);
    tasks.push_back({c, depth - 1, i});
  }
  const size_t want = static_cast<size_t>(threads) * 32;
  while (tasks.size() < want && tasks.front().depth > 3) {
    std::vector<Task> next;
    for (const Task &t : tasks) {
      MoveListe l;
      Position p = t.pos;
      get_moves(p, l);
      for (int i = 0; i < l.length(); ++i) {
        Position c = t.pos;
        c.make_move(l[i]);
        next.push_back({c, t.depth - 1, t.root});
      }
    }
    if (next.empty())
      break;
    tasks.swap(next);
  }
  res.tasks = tasks.size();

  std::unique_ptr<Table> own;
  if (!shared && hash_mb > 0)
    own = std::make_unique<Table>(hash_mb);
  Table *table_ptr = shared ? shared : own.get();
  std::vector<std::atomic<uint64_t>> per_root(root.length());
  for (auto &x : per_root)
    x = 0;
  std::atomic<size_t> next_task{0};
  std::atomic<uint64_t> hits{0}, probes{0};
  auto worker = [&]() {
    Stats st;
    for (;;) {
      const size_t k = next_task.fetch_add(1, std::memory_order_relaxed);
      if (k >= tasks.size())
        break;
      const Task &t = tasks[k];
      per_root[t.root].fetch_add(perft_hash(t.pos, t.depth, table_ptr, st),
                                 std::memory_order_relaxed);
    }
    hits += st.hits;
    probes += st.probes;
  };
  std::vector<std::thread> pool;
  for (int i = 0; i < threads; ++i)
    pool.emplace_back(worker);
  for (auto &th : pool)
    th.join();

  for (int i = 0; i < root.length(); ++i) {
    res.divide[i].second = per_root[i];
    res.nodes += per_root[i];
  }
  res.hash_hits = hits;
  res.hash_probes = probes;
  res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (!divide)
    res.divide.clear();
  return res;
}
} // namespace

} // namespace Perft
