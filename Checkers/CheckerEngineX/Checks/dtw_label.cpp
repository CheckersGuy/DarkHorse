// dtw_label WLD_DIR DTW_DIR IN.pol1 OUT.dtw MAX_PARENTS [cache_mb=600] [every=1]
// Moves-left labels from Ed Gilbert's DTW database (exact distance to the end of the game with best play):
// takes the positions of a POL1 file (every `every`-th record) with <= 8 pieces whose side to move has no capture and
// that are won or lost (duplicates skipped), and writes each one with its distance and the positions after all of
// its moves with theirs (siblings for an ordering loss; every position with a distance is also a training position).
//
// OUT.dtw: "DTW1" + u64 parent count (patched at the end), then per parent
//   parent  <IIIbBhB>  wp bp k color(-1 black / 1 white) wld dtw children
//   child   <IIIbBh>   wp bp k color wld dtw        (the position after the move, its side to move)
// wld 0 win, 1 loss, 2 draw, 3 unknown (for the side to move); dtw = plies to the end with best play (wins odd,
// losses even; DtwProbe), -1 if there is none (draws, unknown, not in the database).
#include "../DtwProbe.h"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <unordered_set>

static uint64_t mix(uint64_t x) {
  x ^= x >> 31;
  x *= 0x7fb5d329728ea185ULL;
  x ^= x >> 27;
  x *= 0x81dadef4bc2dd44dULL;
  return x ^ (x >> 33);
}

#pragma pack(push, 1)
struct Pol1Rec {
  uint32_t wp, bp, k;
  int8_t color;
  int16_t mlh;
  uint8_t result;
  int16_t value;
  uint8_t n;
};
struct ParentRec {
  uint32_t wp, bp, k;
  int8_t color;
  uint8_t wld;
  int16_t dtw;
  uint8_t n;
};
struct ChildRec {
  uint32_t wp, bp, k;
  int8_t color;
  uint8_t wld;
  int16_t dtw;
};
#pragma pack(pop)
static_assert(sizeof(Pol1Rec) == 19 && sizeof(ParentRec) == 17 && sizeof(ChildRec) == 16);

static Position to_pos(uint32_t wp, uint32_t bp, uint32_t k, int8_t color) {
  Position p;
  p.WP = wp;
  p.BP = bp;
  p.K = k;
  p.color = color < 0 ? BLACK : WHITE;
  return p;
}

int main(int argc, char **argv) {
  if (argc < 6) {
    std::cerr << "usage: dtw_label WLD_DIR DTW_DIR IN.pol1 OUT.dtw MAX_PARENTS [cache_mb=600] [every=1]\n";
    return 2;
  }
  const uint64_t max_parents = std::stoull(argv[5]);
  const int cache_mb = argc > 6 ? std::stoi(argv[6]) : 600;
  const uint64_t every = argc > 7 ? std::stoull(argv[7]) : 1;
  TableBase tb;
  tb.cache_size = cache_mb / 2;
  if (!tb.load_table_base(argv[1], 8))
    return 1;
  if (!tb.load_aux_base(argv[2], 8, 400) || tb.aux_kind != AuxKind::DTW)
    return 1;
  DtwProbe probe(tb);

  FILE *in = fopen(argv[3], "rb");
  FILE *out = fopen(argv[4], "wb");
  if (!in || !out) {
    std::cerr << "cannot open " << (in ? argv[4] : argv[3]) << "\n";
    return 1;
  }
  setvbuf(in, nullptr, _IOFBF, 1 << 22);
  setvbuf(out, nullptr, _IOFBF, 1 << 22);
  char magic[4];
  uint64_t total = 0;
  if (fread(magic, 1, 4, in) != 4 || memcmp(magic, "1LOP", 4) != 0 || fread(&total, 8, 1, in) != 1) {
    std::cerr << "not a POL1 file\n";
    return 1;
  }
  uint64_t parents = 0, children = 0, child_dtw = 0, read = 0, small = 0, decided = 0, dups = 0, no_dtw = 0;
  fwrite("DTW1", 1, 4, out);
  fwrite(&parents, 8, 1, out);
  std::unordered_set<uint64_t> seen;
  uint64_t hist[8] = {};
  const auto t0 = std::chrono::steady_clock::now();
  Pol1Rec r;
  uint8_t skip[4 * 256];
  while (parents < max_parents && read < total && fread(&r, sizeof r, 1, in) == 1) {
    if (r.n && fread(skip, 4, r.n, in) != r.n)
      break;
    if (read++ % every)
      continue;
    const Position pos = to_pos(r.wp, r.bp, r.k, r.color);
    if (pos.piece_count() > 8 || pos.has_jumps(pos.color))
      continue;
    ++small;
    const uint64_t h = mix(mix(r.wp ^ (uint64_t(r.bp) << 32)) ^ r.k ^ (uint64_t(r.color < 0) << 40));
    if (!seen.insert(h).second) {
      ++dups;
      continue;
    }
    const TB_RESULT w = probe.wld(pos);
    if (w != TB_RESULT::WIN && w != TB_RESULT::LOSS)
      continue;
    ++decided;
    const auto d = probe.dtw(pos, w);
    if (!d) {
      ++no_dtw;
      continue;
    }
    MoveListe liste;
    Position tmp = pos;
    get_moves(tmp, liste);
    ParentRec pr{r.wp, r.bp, r.k, r.color, uint8_t(w), int16_t(*d), uint8_t(liste.length())};
    fwrite(&pr, sizeof pr, 1, out);
    for (int i = 0; i < liste.length(); ++i) {
      Position c = pos;
      c.make_move(liste[i]);
      const TB_RESULT wc = probe.wld(c);
      std::optional<int> dc;
      if (wc == TB_RESULT::WIN || wc == TB_RESULT::LOSS)
        dc = probe.dtw(c, wc);
      ChildRec cr{c.WP, c.BP, c.K, int8_t(c.color == BLACK ? -1 : 1), uint8_t(wc), int16_t(dc ? *dc : -1)};
      fwrite(&cr, sizeof cr, 1, out);
      ++children;
      child_dtw += dc.has_value();
    }
    hist[std::min(7, *d / 20)]++;
    if (++parents % 200000 == 0) {
      const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::cout << parents << " parents, " << read << " records read, " << s << " s" << std::endl;
    }
  }
  fflush(out);
  fseek(out, 4, SEEK_SET);
  fwrite(&parents, 8, 1, out);
  fclose(out);
  const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::cout << "records read " << read << ", <= 8 pieces without a capture " << small << ", duplicates " << dups
            << ", won/lost " << decided << ", no distance " << no_dtw << "\nparents " << parents << ", children "
            << children << " (" << child_dtw << " with a distance), search nodes " << probe.nodes << ", " << s
            << " s\nparent distance in plies, bands of 20:";
  for (int i = 0; i < 8; ++i)
    std::cout << " " << hist[i];
  std::cout << " (last: >= 140)\n";
  return 0;
}
