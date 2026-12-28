// Neuron sorting (.perm) for a quantised net: puts neurons that are active together into the 4-byte blocks the
// engine skips when they are zero. Replaces compute_permutation.py: swaps + annealing instead of greedy pairs
// (12 % fewer non-zero blocks), most active blocks first. AVX-512 (VPOPCNTDQ) needed.
//
//   g++ -O3 -march=native -std=c++20 -o sort_neurons sort_neurons.cpp
//   MainEngine-avx512 --eval-loop --nodes 30000 --log_evals samples --log_rate 100 < positions.txt > /dev/null
//   ./sort_neurons NET.quant L1 samples.PID NEW.perm [OLD.perm]     (L1: value 2048, policy 1024, mlh 128)
//
// Fit on positions the SEARCH evaluates (--log_evals, 18-byte samples), not on game or training positions.
// Half of the samples is used for the fit, the other half for the reported numbers.
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>
using namespace std;
using Row = vector<uint64_t>;
static int L1;
static vector<int16_t> W, B;
static void need(bool ok, const char *what) { if (!ok) { fprintf(stderr, "%s\n", what); exit(1); } }
struct Set { size_t n, words; vector<Row> act; };

static Set activity(const vector<array<uint32_t, 3>> &pos, size_t from, size_t to) {
  Set s; s.n = to - from; s.words = (s.n + 511) / 512 * 8; s.act.assign(L1, Row(s.words, 0));
  vector<int16_t> acc;
  for (size_t i = 0; i < s.n; ++i) {
    const auto [wp, bp, k] = pos[from + i];
    acc = B;
    const auto add = [&](uint32_t b, int off) {
      for (; b; b &= b - 1) { const int16_t *w = &W[size_t(__builtin_ctz(b) + off) * 2 * L1]; for (int j = 0; j < 2 * L1; ++j) acc[j] += w[j]; }
    };
    add(wp & ~k, -4); add(bp & ~k, 28); add(wp & k, 56); add(bp & k, 88);
    for (int j = 0; j < L1; ++j)
      if (clamp<int>(acc[j], 0, 127) * clamp<int>(acc[j + L1], 0, 127) >= 128) s.act[j][i >> 6] |= 1ull << (i & 63);
  }
  return s;
}
// positions in which at least one of four neurons is active
static uint64_t cost4(const Set &s, int a, int b, int c, int d) {
  const uint64_t *x[4] = {s.act[a].data(), s.act[b].data(), s.act[c].data(), s.act[d].data()};
  __m512i sum = _mm512_setzero_si512();
  for (size_t i = 0; i < s.words; i += 8)
    sum = _mm512_add_epi64(sum, _mm512_popcnt_epi64(_mm512_or_si512(_mm512_or_si512(_mm512_loadu_si512(x[0] + i), _mm512_loadu_si512(x[1] + i)),
                                                                   _mm512_or_si512(_mm512_loadu_si512(x[2] + i), _mm512_loadu_si512(x[3] + i)))));
  return _mm512_reduce_add_epi64(sum);
}
static uint64_t cost(const Set &s, const vector<int> &p, int g) { return cost4(s, p[4 * g], p[4 * g + 1], p[4 * g + 2], p[4 * g + 3]); }
static double blocks(const Set &s, const vector<int> &p) { uint64_t c = 0; for (int g = 0; g < L1 / 4; ++g) c += cost(s, p, g); return double(c) / s.n; }

int main(int argc, char **argv) {
  need(argc >= 5, "sort_neurons NET.quant L1 SAMPLES NEW.perm [OLD.perm]");
  L1 = atoi(argv[2]); need(L1 >= 8 && L1 % 4 == 0, "bad L1");
  FILE *f = fopen(argv[1], "rb"); need(f, "cannot read the net");
  W.resize(size_t(120) * 2 * L1); B.resize(2 * L1);
  need(fread(W.data(), 2, W.size(), f) == W.size() && fread(B.data(), 2, B.size(), f) == B.size(), "net too short"); fclose(f);
  vector<array<uint32_t, 3>> pos; unsigned char rec[18];
  f = fopen(argv[3], "rb"); need(f, "cannot read the samples");
  while (fread(rec, 1, 18, f) == 18) { array<uint32_t, 3> q; memcpy(q.data(), rec, 12); pos.push_back(q); } fclose(f);
  mt19937_64 rng(1); shuffle(pos.begin(), pos.end(), rng);
  need(pos.size() >= 20000, "too few samples (20,000 or more, better 100,000)");
  const size_t half = min<size_t>(pos.size() / 2, 65536);
  const Set fit = activity(pos, 0, half), test = activity(pos, half, min(pos.size(), 2 * half));
  const int G = L1 / 4;
  vector<int> p(L1); iota(p.begin(), p.end(), 0);
  printf("%zu + %zu positions, non-zero blocks of %d (second half): unsorted %.1f", fit.n, test.n, G, blocks(test, p));
  if (argc > 5) {
    vector<uint64_t> d(2 * L1); f = fopen(argv[5], "rb"); need(f && fread(d.data(), 8, d.size(), f) == d.size(), "bad OLD.perm"); fclose(f);
    for (int i = 0; i < L1; ++i) p[i] = int(d[i]);
    printf(", old %.1f", blocks(test, p));
  }
  fflush(stdout);
  vector<uint64_t> c(G); for (int g = 0; g < G; ++g) c[g] = cost(fit, p, g);
  // annealing on swaps of two neurons
  const double N = 40000.0 * L1, T0 = 0.004 * fit.n, T1 = 0.00005 * fit.n; uniform_real_distribution<double> U(0, 1);
  double T = T0; const double cool = pow(T1 / T0, 1000 / N);
  for (double i = 0; i < N; ++i) {
    if (fmod(i, 1000) == 0) T *= cool;
    const int a = int(rng() % L1), b = int(rng() % L1), ga = a / 4, gb = b / 4; if (ga == gb) continue;
    swap(p[a], p[b]);
    const uint64_t ca = cost(fit, p, ga), cb = cost(fit, p, gb); const double d = double(ca + cb) - double(c[ga] + c[gb]);
    if (d <= 0 || U(rng) < exp(-d / T)) c[ga] = ca, c[gb] = cb; else swap(p[a], p[b]);
  }
  // most active blocks first
  vector<int> g(G), q; iota(g.begin(), g.end(), 0); stable_sort(g.begin(), g.end(), [&](int a, int b) { return c[a] > c[b]; });
  for (int x : g) for (int k = 0; k < 4; ++k) q.push_back(p[4 * x + k]);
  printf(", new %.1f\n", blocks(test, q));
  vector<uint64_t> d; for (int x : q) d.push_back(x); for (int x : q) d.push_back(x + L1);
  f = fopen(argv[4], "wb"); need(f && fwrite(d.data(), 8, d.size(), f) == d.size(), "cannot write"); fclose(f);
}
