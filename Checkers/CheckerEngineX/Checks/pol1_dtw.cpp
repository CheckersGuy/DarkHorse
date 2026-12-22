// pol1_dtw WLD_DIR DTW_DIR IN.pol1 OUT.pol1 MAX_PIECES THREADS [cache_mb=1500] [max_records=0]
// Orders proven moves by distance (owner, 2026-12-22): in every position with <= MAX_PIECES pieces and at least one
// proven move, the move scores of proven wins / losses become +-(500 - 2 * min(plies, 100)), plies = distance to the end of
// the game after the move with best play (DTW database): the shortest win and the longest defence score best. For
// train_policy.py --score-clamp 500. Draws (0) stay; a position with a missing distance or a contradiction to the
// stored result stays as it is. Everything else is copied byte by byte (same size and order).
#include "../DtwProbe.h"
#include <atomic>
#include <cstring>
#include <iostream>
#include <thread>
#include <vector>
#pragma pack(push, 1)
struct Rec { uint32_t wp, bp, k; int8_t color; int16_t mlh; uint8_t result; int16_t value; uint8_t n; };
struct Child { uint16_t code; int16_t score; };
#pragma pack(pop)
static_assert(sizeof(Rec) == 19 && sizeof(Child) == 4);
static std::atomic<uint64_t> small{0}, changed{0}, missing{0}, contra{0}, nomove{0}, timeout{0};

static void work(TableBase &tb, char *b, const std::vector<size_t> &off, std::atomic<size_t> &next, int maxp) {
  DtwProbe probe(tb);
  for (size_t j; (j = next.fetch_add(256)) < off.size();)
    for (size_t i = j; i < std::min(j + 256, off.size()); ++i) {
      Rec r;
      memcpy(&r, b + off[i], sizeof r);
      if (__builtin_popcount(r.wp | r.bp) > maxp || r.n < 2)
        continue;
      Child ch[64];
      if (r.n > 64)
        continue;
      memcpy(ch, b + off[i] + sizeof r, 4 * r.n);
      bool proven = false;
      for (int c = 0; c < r.n; ++c)
        proven |= std::abs(ch[c].score) > 9000;
      if (!proven)
        continue;
      ++small;
      Position pos;
      pos.WP = r.wp, pos.BP = r.bp, pos.K = r.k, pos.color = r.color < 0 ? BLACK : WHITE;
      MoveListe l;
      Position t = pos;
      get_moves(t, l);
      bool ok = true;
      // a few positions need huge searches: at most 5 ms each, then left as they are
      probe.aborted = false;
      probe.deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(5);
      for (int c = 0; c < r.n && ok; ++c) {
        if (std::abs(ch[c].score) <= 9000)
          continue;
        int m = 0;
        while (m < l.length() && (pos.color == BLACK ? l[m].flipped() : l[m]).get_move_encoding() != ch[c].code)
          ++m;
        if (m == l.length()) { ++nomove; ok = false; break; }
        Position q = pos;
        q.make_move(l[m]);
        const TB_RESULT w = probe.wld(q), want = ch[c].score > 0 ? TB_RESULT::LOSS : TB_RESULT::WIN;
        if (w != want) { ++(probe.aborted ? timeout : contra); ok = false; break; }
        const auto d = probe.dtw(q, w);
        if (!d) { ++(probe.aborted ? timeout : missing); ok = false; break; }
        const int v = 500 - 2 * std::min(*d + 1, 100);
        ch[c].score = int16_t(ch[c].score > 0 ? v : -v);
      }
      if (ok) {
        ++changed;
        memcpy(b + off[i] + sizeof r, ch, 4 * r.n);
      }
    }
}

int main(int argc, char **a) {
  if (argc < 7) { std::cerr << "usage: pol1_dtw WLD_DIR DTW_DIR IN OUT MAX_PIECES THREADS [cache_mb] [max_records]\n"; return 2; }
  const int maxp = atoi(a[5]), nt = atoi(a[6]), cache = argc > 7 ? atoi(a[7]) : 1500;
  const uint64_t cap = argc > 8 ? strtoull(a[8], nullptr, 10) : 0;
  TableBase tb;
  tb.cache_size = std::min(cache / 2, 800);
  if (!tb.load_table_base(a[1], maxp) || !tb.load_aux_base(a[2], maxp, cache) || tb.aux_kind != AuxKind::DTW)
    return 1;
  FILE *in = fopen(a[3], "rb"), *out = fopen(a[4], "wb");
  uint64_t total, done = 0;
  char magic[4];
  if (!in || !out || fread(magic, 1, 4, in) != 4 || memcmp(magic, "1LOP", 4) || fread(&total, 8, 1, in) != 1) { std::cerr << "bad files\n"; return 1; }
  if (cap && cap < total)
    total = cap;
  fwrite(magic, 1, 4, out), fwrite(&total, 8, 1, out);
  std::vector<char> b(64 << 20);
  size_t have = 0;
  const auto t0 = std::chrono::steady_clock::now();
  uint64_t blocks = 0;
  while (done < total) {
    const size_t got = fread(b.data() + have, 1, b.size() - have, in);
    have += got;
    std::vector<size_t> off;
    size_t o = 0;
    while (done + off.size() < total && o + 19 <= have) {
      const size_t len = 19 + 4 * size_t(uint8_t(b[o + 18]));
      if (o + len > have)
        break;
      off.push_back(o), o += len;
    }
    if (off.empty()) { std::cerr << "file ends early\n"; return 1; }
    std::atomic<size_t> next{0};
    std::vector<std::thread> th;
    for (int i = 0; i < nt; ++i)
      th.emplace_back(work, std::ref(tb), b.data(), std::cref(off), std::ref(next), maxp);
    for (auto &x : th)
      x.join();
    if (fwrite(b.data(), 1, o, out) != o) { std::cerr << "write failed\n"; return 1; }
    memmove(b.data(), b.data() + o, have - o);
    have -= o, done += off.size();
    if (++blocks % 1 == 0 || done == total)
      std::cout << done << " of " << total << " records, " << small << " positions with proven moves, " << changed << " ordered, "
                << missing << " without a distance, " << contra << " contradictions, " << nomove << " unknown moves, " << timeout << " over the time limit, "
                << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << " s" << std::endl;
  }
  if (fclose(out)) { std::cerr << "write failed\n"; return 1; }
  std::cout << "DONE" << std::endl;
}
