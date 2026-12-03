// Splits 18-byte sample files (movegen format: u32 wp, u32 bp, u32 k, i8 color, i16 mlh,
// i8 result, i16 value) into P parts by a hash of the position (wp, bp, k, color), so that
// identical positions always land in the same part. Each part can then be deduplicated on its
// own (movegen dedup) with a small Bloom filter; the union of the parts gives the same unique
// positions as one dedup over everything (first occurrence kept: the parts keep the input order).
//
//   partition_samples OUT_PREFIX P IN1 [IN2 ...]   -> OUT_PREFIX<i>.samples, i = 0..P-1
//
// Prints the records per part and the total; the total must equal the sum of the input sizes / 18.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static inline uint64_t mix(uint64_t x) {
  x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27; x *= 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

int main(int argc, char **argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s OUT_PREFIX PARTS IN1 [IN2 ...]\n", argv[0]);
    return 2;
  }
  const std::string prefix = argv[1];
  const int parts = std::atoi(argv[2]);
  if (parts < 1 || parts > 256) { std::fprintf(stderr, "PARTS 1..256\n"); return 2; }
  constexpr size_t REC = 18, BUF_RECS = 1 << 16;   // 1.2 MB output buffer per part
  std::vector<FILE *> out(parts);
  std::vector<std::vector<unsigned char>> buf(parts);
  std::vector<size_t> fill(parts, 0);
  std::vector<uint64_t> count(parts, 0);
  for (int i = 0; i < parts; ++i) {
    std::string name = prefix + std::to_string(i) + ".samples";
    out[i] = std::fopen(name.c_str(), "wb");
    if (!out[i]) { std::perror(name.c_str()); return 1; }
    buf[i].resize(BUF_RECS * REC);
  }
  auto flush = [&](int p) {
    if (fill[p] && std::fwrite(buf[p].data(), REC, fill[p], out[p]) != fill[p]) {
      std::perror("write"); std::exit(1);
    }
    fill[p] = 0;
  };
  std::vector<unsigned char> in(REC * (1 << 20));   // 18 MB read buffer
  uint64_t total = 0, expected = 0;
  for (int a = 3; a < argc; ++a) {
    FILE *f = std::fopen(argv[a], "rb");
    if (!f) { std::perror(argv[a]); return 1; }
    std::fseek(f, 0, SEEK_END);
    const long size = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (size % REC) { std::fprintf(stderr, "%s: size %ld is not a multiple of 18\n", argv[a], size); return 1; }
    expected += size / REC;
    size_t n;
    while ((n = std::fread(in.data(), REC, in.size() / REC, f)) > 0) {
      for (size_t r = 0; r < n; ++r) {
        const unsigned char *s = in.data() + r * REC;
        uint32_t wp, bp, k;
        std::memcpy(&wp, s, 4); std::memcpy(&bp, s + 4, 4); std::memcpy(&k, s + 8, 4);
        const uint64_t h = mix((uint64_t(wp) << 32 | bp) ^ mix(uint64_t(k) << 8 | s[12]));
        const int p = int(h % uint64_t(parts));
        std::memcpy(buf[p].data() + fill[p] * REC, s, REC);
        if (++fill[p] == BUF_RECS) flush(p);
        ++count[p];
      }
      total += n;
    }
    if (std::ferror(f)) { std::perror(argv[a]); return 1; }
    std::fclose(f);
    std::fprintf(stderr, "%s done (%llu records so far)\n", argv[a], (unsigned long long)total);
  }
  for (int i = 0; i < parts; ++i) {
    flush(i);
    if (std::fclose(out[i]) != 0) { std::perror("close"); return 1; }
    std::printf("part %d: %llu\n", i, (unsigned long long)count[i]);
  }
  std::printf("total %llu of %llu expected\n", (unsigned long long)total, (unsigned long long)expected);
  return total == expected ? 0 : 1;
}
