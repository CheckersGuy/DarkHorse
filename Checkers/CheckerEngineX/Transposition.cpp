//
// Created by Robin on 13.06.2017.
//

#include "Transposition.h"
#include "types.h"
#include <atomic>
#include <cstdint>
#if defined(__linux__)
#include <sys/mman.h>
#endif

void advise_huge_pages(void *p, size_t n) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
  const uintptr_t a = reinterpret_cast<uintptr_t>(p);
  const uintptr_t lo = (a + HUGE_PAGE - 1) / HUGE_PAGE * HUGE_PAGE, hi = (a + n) / HUGE_PAGE * HUGE_PAGE;
  if (hi > lo)
    madvise(reinterpret_cast<void *>(lo), hi - lo, MADV_HUGEPAGE);
#else
  (void)p;
  (void)n;
#endif
}

Transposition TT;

Transposition::Transposition(size_t capacity) { resize(capacity); }

void Transposition::resize(size_t capa) {
  capa = std::max<size_t>(capa, 1);
  entries.reset(nullptr);   // free the old table first (peak memory)
  // Cluster is trivially copyable: raw memory, clear() writes every cluster.
  // A size the system cannot provide (CheckerBoard's hash setting): halve it until the
  // allocation succeeds instead of keeping a null table
  Cluster *p = nullptr;
  while (!(p = static_cast<Cluster *>(alloc_huge(capa * sizeof(Cluster)))) && capa > 1)
    capa /= 2;
  if (!p)
    throw std::bad_alloc{};
  capacity = capa;
  entries.reset(p);
  std::fill(p, p + capacity, Cluster{});
  generation = 0;
  clear();
}

size_t Transposition::get_capacity() const { return capacity; }

uint32_t Transposition::get_hash_hits() const { return hashHit; }

void Transposition::clear() {
  hashHit = 0;
  age_counter = 0;
#ifdef TT_CLUSTER48
  std::fill(entries.get(), entries.get() + capacity, Cluster{});
#else
  // No memory is written: a cluster is emptied when the first entry is stored in it, until then
  // its entries are not found. Filling 128 MB took 11 ms and more, longer than a whole move at
  // CheckerBoard's level "Instant" (10 ms). Same search as with a filled table.
  ++generation;
#endif
}

// does the entry hold this key (40-bit check, torn entries fail)?
static inline bool holds(const Entry &e, uint32_t lock, uint8_t lock8) {
  return e.flag != Flag::None && e.key8 == lock8 && (e.key ^ entry_check(e)) == lock;
}

void Transposition::store_hash(bool in_pv, Value value, Value static_eval,
                               uint64_t key, Flag flag, uint8_t depth,
                               Move tt_move, bool ttPV) {
  key ^= TT_KEY_SALT; // separate entries for MLH-off searches (types.h)

  assert(!tt_move.is_capture());

  const auto index =
      reduce(static_cast<uint32_t>(key), static_cast<uint32_t>(get_capacity()));
  Cluster &cluster = this->entries[index];
#ifndef TT_CLUSTER48
  if (cluster.generation != generation) { // not written since the last clear()
    cluster.ent.fill(Entry{});
    cluster.generation = generation;
  }
#endif
  const uint32_t lock = (key >> 32u);
  const uint8_t lock8 = static_cast<uint8_t>(key);
  auto *replace = &cluster.ent[0];
  bool same_key = false;
  int best_score = 100000;

  for (auto i = 0; i < bucket_size; ++i) {
    auto &entry = cluster.ent[i];
    if (entry.flag == Flag::None) {
      replace = &entry;
      break;
    }
    if (holds(entry, lock, lock8)) {
      replace = &entry;
      same_key = true;
      break;
    }
    const int age_entry = (age_counter - entry.age) & 63;
    int score = TT_DEPTH_WEIGHT_X8 * entry.depth - TT_AGE_WEIGHT_X8 * age_entry;
    if (score < best_score) {
      best_score = score;
      replace = &entry;
    }
  }
  // the move we are storing
  MoveEncoding store_move = replace->best_move;
  if (!same_key || !tt_move.is_empty()) {
    store_move = MoveEncoding(tt_move);
  }
  if (flag == TT_EXACT || !same_key ||
      depth + TT_OVERWRITE_MARGIN + 2 * in_pv > replace->depth) {
    replace->best_move = store_move;
    replace->flag = flag;
    replace->depth = static_cast<uint8_t>(std::min(depth, uint8_t{127}));
    replace->age = age_counter;
    replace->value = value;
    replace->static_eval = static_eval;
    replace->ttPv = ttPV;
    replace->key8 = lock8;
    replace->key = lock ^ entry_check(*replace);
    return;
  }
  if (replace->best_move.is_none()) {
    replace->best_move = store_move;
    replace->static_eval = static_eval;
    replace->ttPv = ttPV;
    replace->key = lock ^ entry_check(*replace);
  }
}

bool Transposition::find_hash(uint64_t key, NodeInfo &info) const {
  key ^= TT_KEY_SALT;
  const auto index =
      reduce(static_cast<uint32_t>(key), static_cast<uint32_t>(get_capacity()));
#ifndef TT_CLUSTER48
  if (entries[index].generation != generation) // not written since the last clear()
    return false;
#endif
  const uint32_t lock = key >> 32u;
  const uint8_t lock8 = static_cast<uint8_t>(key);
  Cluster &cluster = this->entries[index];
  for (int i = 0; i < bucket_size; ++i) {
    // check and read one copy: another thread may overwrite the entry in between
    const Entry e = cluster.ent[i];
    std::atomic_signal_fence(std::memory_order_seq_cst); // no second read by the compiler
    if (holds(e, lock, lock8)) {
      // no store (cache line traffic) when unchanged; age is a 6-bit field, the counter is not
      // masked everywhere (MainEngine increments it freely)
      if (e.age != (age_counter & 63))
        cluster.ent[i].age = age_counter;
      info.tt_move = e.best_move.get_move();
      info.depth = e.depth;
      info.flag = e.flag;
      info.score = e.value;
      info.static_eval = e.static_eval;
      info.ttPv = e.ttPv;
      return true;
    }
  }
  return false;
}

void Transposition::prefetch(uint64_t key) {
  key ^= TT_KEY_SALT;
  const auto index =
      reduce(static_cast<uint32_t>(key), static_cast<uint32_t>(get_capacity()));
  __builtin_prefetch(&entries[index]);
}

int Transposition::get_size_in_mb() {

  const auto bytes = sizeof(Cluster) * capacity;

  return bytes / (1024 * 1024);
}

void Transposition::resize_in_mb(size_t mb) {

  const auto num_entries = mb * (1024 * 1024) / sizeof(Cluster);
  resize(num_entries);
}
