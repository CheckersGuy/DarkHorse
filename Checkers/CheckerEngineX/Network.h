//
// Created by root on 18.04.21.
//

#ifndef READING_NETWORK_H
#define READING_NETWORK_H
#include "Bits.h"
#include "Layer.h"
#include "LinearSparse.h"
#include "Position.h"
#include "types.h"
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <immintrin.h>
#include <iostream>
#include <stdlib.h>
#include <sys/types.h>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

template <typename Check, typename... Types> constexpr auto get_unique() {

  if constexpr ((std::is_same_v<Check, Types> || ...)) {
    return get_unique<Types...>();
  } else {

    if constexpr (sizeof...(Types) > 0) {
      return std::tuple_cat(std::tuple<Check>{}, get_unique<Types...>());
    } else {
      return std::tuple<Check>{};
    }
  }
}

class membuf : public std::basic_streambuf<char> {
public:
  membuf(const uint8_t *p, size_t l) {
    setg((char *)p, (char *)p, (char *)p + l);
  }
};

class memstream : public std::istream {
public:
  memstream(const uint8_t *p, size_t l)
      : std::istream(&_buffer), _buffer(p, l) {
    rdbuf(&_buffer);
  }

private:
  membuf _buffer;
};

Value win_eval(TB_RESULT result, Value score, Position pos);
Value tempo_white(Position pos);
Value tempo_black(Position pos);

constexpr static size_t ALIGNMENT = 64;

// Feature-transformer weights: loaded once, shared read-only by all threads.
// 8-bit input layer: when every input-layer weight of a loaded net fits into int8
// (nets trained with train_value.py / train_policy.py --ft8), the accumulator updates read
// an int8 copy of the weights (half the memory traffic, ~13-20 % more nodes/s) and widen
// it to int16; the result is bit-identical to the int16 path. false (MainEngine --ft16)
// forces the int16 path (check).
inline bool g_ft8_allowed = true;

template <int OutDim> struct Accumulator {
  constexpr static int out_dimension = OutDim;
  static inline uint32_t num_trials = 0; // used to compute the average
  static inline uint32_t num_nnz =
      0; // used to keep track of the number of nonzero activatios
  static inline uint32_t num_nnz_blocks =
      0; // counts the number of nonzero blocks

  int16_t *ft_biases{nullptr};
  int16_t *ft_weights{nullptr};
  int8_t *ft_weights8{nullptr}; // int8 copy, only if every weight fits (else nullptr)

  bool use_int8() const { return ft_weights8 != nullptr && g_ft8_allowed; }

  Accumulator() = default;
  Accumulator(const Accumulator &) = delete; // single owner of ft_* buffers
  Accumulator &operator=(const Accumulator &) = delete;
  ~Accumulator();

  void load_weights(std::istream &stream, std::vector<size_t> permutation);

  std::pair<float, float> get_activation_stats();
};

// Incrementally updated accumulator values: one per search thread.
template <int OutDim> struct alignas(64) AccumulatorState {
  alignas(64) int16_t black_acc[OutDim];
  alignas(64) int16_t white_acc[OutDim];
  Position previous_black_flipped, previous_white;
  std::array<int, 32> removed_features;
  std::array<int, 32> active_features;

  void update(const Accumulator<OutDim> &w, Color per, Position after);

  void update(const Accumulator<OutDim> &w, Position after);

  void apply(const Accumulator<OutDim> &w, Color color, Position before,
             Position after);

  void refresh(const Accumulator<OutDim> &w);

  uint8_t *forward(const Accumulator<OutDim> &w, uint8_t *in,
                   const Position &next);
};

// DUAL: dual activation of the first hidden layer (training --dual-act): the second hidden layer
// gets [c, (c*c) >> 7] of the clipped outputs c, i.e. 2*L2 inputs
// RES: residual hidden stack (training --residual): s0 = first hidden layer output (sum >> 6,
// unclipped); for i = 0..3: a_i = [min((clamp(s+bsq,-127,127))^2 >> 7, 127), clamp(s+blin,0,127)]
// (own biases per branch), s = (s + res_i(a_i)) >> 1 for i < 3; output over [a_0..a_3].
// RES = number of buckets of the residual part (0 = off): the net's own bucket count, or 8 =
// piece-count bands (res_bucket; training --res-buckets 8)
// RES_DEPTH: activation steps of the residual stack (RES_DEPTH - 1 residual layers; training --res-depth)
template <int L1, int L2, int L3, int Out, int NUM_BUCKETS, bool DUAL = false, int RES = 0, int RES_DEPTH = 4> struct Network {

  int max_units{0};
  Network() {
    for (auto i = 0; i < 2 * L1; ++i) {
      permutation.emplace_back(i);
    }
  }

  // NUM_BUCKETS is the bucket scheme ID (Position::bucket_index); the layers get its count
  static constexpr int BUCKET_COUNT = Position::bucket_count(NUM_BUCKETS);
  using FirstLayer = SparseLayer<L1, L2, BUCKET_COUNT>;
  using SecondLayer = QLayer<DUAL ? 2 * L2 : L2, L3, Activation::SqRelu, BUCKET_COUNT>;
  using OutLayer = QLayer<RES ? RES_DEPTH * 2 * L2 : L3, Out, Activation::Id, RES ? RES : BUCKET_COUNT>;
  static constexpr int RES_NB = RES ? RES : 1;   // buckets of the residual part
  // residual bucket of a position: the net's bucket, or the piece-count band (training
  // Experimental.RES_BAND_EDGES = 4, 6, 8, 10, 12, 15, 19)
  static int res_bucket(const Position &p, int bucket_index) {
    if constexpr (RES == BUCKET_COUNT) {
      return bucket_index;
    } else {
      const int n = Bits::pop_count(p.WP | p.BP);
      return n <= 4 ? 0 : n <= 6 ? 1 : n <= 8 ? 2 : n <= 10 ? 3 : n <= 12 ? 4 : n <= 15 ? 5 : n <= 19 ? 6 : 7;
    }
  }
  using ResLayer = QLayer<2 * L2, L2, Activation::Id, BUCKET_COUNT>;   // (buffer sizes only)

  // ---- weights: shared read-only by all threads ----
  Accumulator<2 * L1> accumulator;
  FirstLayer first_layer;
  SecondLayer second_layer;
  OutLayer out_layer;
  // residual stack (RES only): three layers 2*L2 -> L2 and the activation biases
  // [bucket][layer 0..3][sq, lin][L2] in integer units. The layer weights are stored for the
  // VNNI kernel: [layer][bucket][input group g = 0..2*L2/4-1][output o][4 inputs 4g..4g+3]
  // (one 64-byte row of 16 outputs x 4 bytes per vpdpbusd), biases [layer][bucket][L2].
  static constexpr int RES_W = RES ? (RES_DEPTH - 1) * RES * 2 * L2 * L2 : 1;
  alignas(64) int8_t res_w[RES_W] = {0};
  alignas(64) int32_t res_b[RES ? (RES_DEPTH - 1) * RES * L2 : 1] = {0};
  alignas(64) int32_t act_bias[RES ? RES * RES_DEPTH * 2 * L2 : 1] = {0};

  // reads the three residual layers in the .quant layout (per bucket: int8 weights [L2][2*L2],
  // then int32 biases [L2]) into res_w / res_b
  template <typename Stream> void load_res_layers(Stream &stream) {
    for (int l = 0; l < RES_DEPTH - 1; ++l)
      for (int k = 0; k < RES_NB; ++k) {
        int8_t w[L2][2 * L2];
        stream.read(reinterpret_cast<char *>(&w[0][0]), sizeof(w));
        int8_t *dst = res_w + (size_t(l) * RES_NB + k) * 2 * L2 * L2;
        for (int g = 0; g < 2 * L2 / 4; ++g)
          for (int o = 0; o < L2; ++o)
            for (int b = 0; b < 4; ++b)
              dst[(g * L2 + o) * 4 + b] = w[o][4 * g + b];
        stream.read(reinterpret_cast<char *>(res_b + (size_t(l) * RES_NB + k) * L2), sizeof(int32_t) * L2);
      }
    // AVX2 without VNNI: two input groups share one madd (their maddubs int16 pair sums added
    // first) if that sum can never overflow: per int16 lane, amax(g1) * (|w| + |w|) + amax(g2) *
    // (|w| + |w|) <= 32767 (amax: 126 for the squared groups 0..7, 127 for the linear ones).
    // Per layer and bucket, a pairing of the 16 groups that satisfies this for every output is
    // searched (backtracking); the weights are stored in pair order in res_wp with the group
    // order in res_gperm. If any layer/bucket has none, the exact one-group path is used.
    res_pair_ok = true;
    for (size_t lb = 0; lb < size_t(RES_DEPTH - 1) * RES_NB && res_pair_ok; ++lb) {
      const int8_t *w = res_w + lb * 2 * L2 * L2;
      constexpr int NG = 2 * L2 / 4;
      int cost[NG][NG];
      for (int g1 = 0; g1 < NG; ++g1)
        for (int g2 = 0; g2 < NG; ++g2) {
          int worst = 0;
          for (int o = 0; o < L2; ++o)
            for (int p = 0; p < 2; ++p) {
              int sum = 0;
              for (int gg : {g1, g2}) {
                const int amax = gg < NG / 2 ? 126 : 127;
                sum += amax * (std::abs(int(w[(gg * L2 + o) * 4 + 2 * p])) +
                               std::abs(int(w[(gg * L2 + o) * 4 + 2 * p + 1])));
              }
              worst = std::max(worst, sum);
            }
          cost[g1][g2] = worst;
        }
      uint8_t order[NG];
      bool used[NG] = {false};
      // backtracking: the lowest unused group gets the first partner that fits
      std::function<bool(int)> match = [&](int n) {
        if (n == NG)
          return true;
        int g = 0;
        while (used[g])
          ++g;
        used[g] = true;
        for (int h = g + 1; h < NG; ++h)
          if (!used[h] && cost[g][h] <= 32767) {
            used[h] = true;
            order[n] = uint8_t(g);
            order[n + 1] = uint8_t(h);
            if (match(n + 2))
              return true;
            used[h] = false;
          }
        used[g] = false;
        return false;
      };
      if (!match(0)) {
        res_pair_ok = false;
        break;
      }
      int8_t *dst = res_wp + lb * 2 * L2 * L2;
      for (int n = 0; n < NG; ++n) {
        res_gperm[lb * NG + n] = order[n];
        std::memcpy(dst + n * L2 * 4, w + order[n] * L2 * 4, L2 * 4);
      }
    }
    if (std::getenv("DH_RES_NO_PAIR"))   // timing check: force the one-group path
      res_pair_ok = false;
    if (std::getenv("DH_RES_PAIR_STATS"))
      std::fprintf(stderr, "residual pair path: %s\n", res_pair_ok ? "on" : "off");
  }
  // AVX2 pair path (see load_res_layers): weights in pair order, the group order per layer/bucket
  bool res_pair_ok = false;
  alignas(64) int8_t res_wp[RES_W] = {0};
  uint8_t res_gperm[RES ? (RES_DEPTH - 1) * RES * (2 * L2 / 4) : 1] = {0};

  // permutations are needed to improve sparsity
  // permutation size should be 2*L1
  std::vector<size_t> permutation;

  // ---- per-thread evaluation state (accumulators + layer scratch buffers) ----
  struct State {
    AccumulatorState<2 * L1> acc;
    alignas(64) uint8_t input[(L1 + 2 * L2 + L3 + Out) + 128] = {0};
    alignas(64) int32_t first_buffer[FirstLayer::PadOutDim] = {0};
    alignas(64) int32_t second_buffer[SecondLayer::PadOutDim] = {0};
    alignas(64) int32_t out_buffer[OutLayer::PadOutDim] = {0};
    alignas(64) int32_t res_buffer[ResLayer::PadOutDim] = {0};
    alignas(64) uint8_t res_vals[RES_DEPTH * 2 * L2] = {0};   // [a_0 .. a_{D-1}], 2*L2 each
    alignas(64) uint16_t nnz[FirstLayer::NNZ_SIZE] = {0};
    bool ready{false}; // accumulators initialised from the biases
  };

  void load_permutation(std::string file);
  void load_permutation_from_array(const unsigned char *, size_t size);

  void load_bucket(std::string file);

  void load_from_array(const unsigned char *, size_t size);

  void refresh(State &st) const;

  int32_t *compute_incre_forward_pass(State &st, Position next) const;

  int evaluate(State &st, Position pos, int ply, int shuffle) const;

  int32_t *get_raw_eval(State &st, Position pos) const;

  // policy net (plain hidden layers, 128 outputs): the forward pass up to the last hidden layer,
  // then only the outputs of the quiet moves in `liste` (encoding of the move from white's view,
  // as the search reads them). The other entries of the returned buffer are not written. The
  // values are identical to get_raw_eval's; the search needs ~8 of the 128 outputs.
  template <typename List> int32_t *eval_moves(State &st, Position pos, const List &liste) const {
    static_assert((Out == 128 || Out == 1024) && !RES && !DUAL, "policy net only");
    const int bucket_index = pos.bucket_index<NUM_BUCKETS>();
    uint8_t *out = st.acc.forward(accumulator, st.input, pos);
    out = first_layer.forward(out, bucket_index, st.first_buffer, st.nnz);
    out = second_layer.forward(out, bucket_index, st.second_buffer);
    const bool flip = pos.color == BLACK;
    for (int k = 0; k < liste.length(); ++k) {
      // 128 outputs: quiet moves only; 1024 (from-to): every move, captures too
      if (Out == 128 && liste[k].is_capture())
        continue;
      const int enc = Out == 1024 ? liste[k].policy_index_ft(flip) : liste[k].policy_index(flip);
      st.out_buffer[enc] = out_layer.forward_one(out, bucket_index, enc);
    }
    return st.out_buffer;
  }

  // Convenience for single-threaded callers (tools, book code): a lazily
  // initialised state per OS thread. The search uses its own per-thread State.
  State &default_state() const {
    thread_local State st;
    if (!st.ready)
      refresh(st);
    return st;
  }
  void refresh() const { refresh(default_state()); }
  int evaluate(Position pos, int ply, int shuffle) const {
    return evaluate(default_state(), pos, ply, shuffle);
  }
  int32_t *get_raw_eval(Position pos) const {
    return get_raw_eval(default_state(), pos);
  }
};

template <int OutDim>
void AccumulatorState<OutDim>::refresh(const Accumulator<OutDim> &w) {
  for (auto i = 0; i < OutDim; ++i) {
    white_acc[i] = w.ft_biases[i];
    black_acc[i] = w.ft_biases[i];
  }
  previous_black_flipped = Position{};
  previous_white = Position{};
}

template <int OutDim>
void Accumulator<OutDim>::load_weights(std::istream &stream,
                                       std::vector<size_t> permutation) {
  // TODO need proper error handling here and in other places as well

  if (permutation.size() != OutDim) {
    std::cout << "Permutation Size is not matching OutDim" << std::endl;
    return;
  }

  std_aligned_free(ft_weights); // a reload (e.g. --value_file) replaces the old net
  std_aligned_free(ft_biases);
  std_aligned_free(ft_weights8);
  ft_weights8 = nullptr;
  ft_weights =
      (int16_t *)std_aligned_alloc(ALIGNMENT, (120 * OutDim) * sizeof(int16_t));
  ft_biases = (int16_t *)std_aligned_alloc(ALIGNMENT, OutDim * sizeof(int16_t));

  int16_t *col_buffer = (int16_t *)malloc((OutDim) * sizeof(int16_t));
  int16_t *buffer_biases = (int16_t *)malloc((OutDim) * sizeof(int16_t));

  // permutating the rows first
  size_t index = 0;
  for (auto col = 0; col < 120; col++) {
    stream.read((char *)col_buffer, sizeof(int16_t) * (OutDim));
    for (auto row = 0; row < OutDim; row++) {
      ft_weights[index] = col_buffer[permutation[row]];
      index++;
    }
  }
  stream.read((char *)buffer_biases, sizeof(int16_t) * (OutDim));

  // shuffling the biases

  for (auto i = 0; i < OutDim; i++) {
    // std::cout<<permutation[i]<<std::endl;
    ft_biases[i] = buffer_biases[permutation[i]];
  }

  free(col_buffer);
  free(buffer_biases);

  bool fits8 = true;
  for (size_t i = 0; i < size_t(120) * OutDim && fits8; ++i)
    fits8 = ft_weights[i] >= -128 && ft_weights[i] <= 127;
  if (fits8) {
    ft_weights8 = (int8_t *)std_aligned_alloc(ALIGNMENT, size_t(120) * OutDim);
    for (size_t i = 0; i < size_t(120) * OutDim; ++i)
      ft_weights8[i] = static_cast<int8_t>(ft_weights[i]);
  }
}

template <int OutDim> Accumulator<OutDim>::~Accumulator() {
  std_aligned_free(ft_biases);
  std_aligned_free(ft_weights);
  std_aligned_free(ft_weights8);
}


template <int OutDim>
void AccumulatorState<OutDim>::apply(const Accumulator<OutDim> &w, Color perp,
                                     Position before, Position after) {
  // assert(before.is_legal());
  // assert(after.is_legal());
  int16_t *input = ((perp == BLACK) ? black_acc : white_acc);

  auto WP_O =
      after.get_pieces<WHITE, PAWN>() & (~before.get_pieces<WHITE, PAWN>());
  auto BP_O =
      after.get_pieces<BLACK, PAWN>() & (~before.get_pieces<BLACK, PAWN>());
  auto WK_O =
      after.get_pieces<WHITE, KING>() & (~before.get_pieces<WHITE, KING>());
  auto BK_O =
      after.get_pieces<BLACK, KING>() & (~before.get_pieces<BLACK, KING>());

  auto WP_Z =
      (~after.get_pieces<WHITE, PAWN>()) & (before.get_pieces<WHITE, PAWN>());
  auto BP_Z =
      (~after.get_pieces<BLACK, PAWN>()) & (before.get_pieces<BLACK, PAWN>());
  auto WK_Z =
      (~after.get_pieces<WHITE, KING>()) & (before.get_pieces<WHITE, KING>());
  auto BK_Z =
      (~after.get_pieces<BLACK, KING>()) & (before.get_pieces<BLACK, KING>());

  int offset = 0;
  int num_active = 0;
  int num_removed = 0;
  while (WP_O) {
    auto index = Bits::bitscan_foward(WP_O) - 4 + offset;
    active_features[num_active++] = index;
    WP_O &= WP_O - 1;
  }
  offset += 28;

  while (BP_O) {
    auto index = Bits::bitscan_foward(BP_O) + offset;
    active_features[num_active++] = index;
    BP_O &= BP_O - 1;
  }
  offset += 28;

  while (WK_O) {
    auto index = Bits::bitscan_foward(WK_O) + offset;
    active_features[num_active++] = index;
    WK_O &= WK_O - 1;
  }
  offset += 32;

  while (BK_O) {
    auto index = Bits::bitscan_foward(BK_O) + offset;
    active_features[num_active++] = index;
    BK_O &= BK_O - 1;
  }

  offset = 0;

  while (WP_Z) {
    auto index = Bits::bitscan_foward(WP_Z) - 4 + offset;
    removed_features[num_removed++] = index;
    WP_Z &= WP_Z - 1;
  }
  offset += 28;

  while (BP_Z) {
    auto index = Bits::bitscan_foward(BP_Z) + offset;
    removed_features[num_removed++] = index;
    BP_Z &= BP_Z - 1;
  }
  offset += 28;

  while (WK_Z) {
    auto index = Bits::bitscan_foward(WK_Z) + offset;
    removed_features[num_removed++] = index;
    WK_Z &= WK_Z - 1;
  }
  offset += 32;

  while (BK_Z) {
    auto index = Bits::bitscan_foward(BK_Z) + offset;
    removed_features[num_removed++] = index;
    BK_Z &= BK_Z - 1;
  }

#ifdef ACC_STATS
  // profiling statistics (never compiled into the normal build):
  // changed piece-square features per update
  {
    static uint64_t calls = 0, sum_ps = 0, hist[65] = {0};
    static bool registered = false;
    const int n = num_active + num_removed;
    calls++;
    sum_ps += n;
    hist[std::min(n, 64)]++;
    if (!registered) {
      registered = true;
      std::atexit([] {
        std::fprintf(stderr, "ACC_STATS<%d> updates %llu: avg changed features %.2f\n", OutDim,
                     (unsigned long long)calls, double(sum_ps) / calls);
        double cum = 0;
        for (int i = 0; i <= 64; ++i)
          if (hist[i]) {
            cum += 100.0 * hist[i] / calls;
            std::fprintf(stderr, "  changed %2d: %5.2f%%  (cum %5.1f%%)\n", i,
                         100.0 * hist[i] / calls, cum);
          }
      });
    }
  }
#endif
#if defined(__AVX512BW__)
  // 512-bit path (MainEngine-avx512): 32 int16 per register
  {
    constexpr int regs512 = OutDim / 32 >= 16 ? 16 : OutDim / 32;
    if (w.use_int8()) {
      for (int k = 0; k < OutDim / 32; k += regs512) {
        __m512i r[regs512];
        for (int i = 0; i < regs512; ++i)
          r[i] = _mm512_load_si512(input + (k + i) * 32);
        for (int f = 0; f < num_active; ++f) {
          const int8_t *col = w.ft_weights8 + OutDim * active_features[f] + k * 32;
          for (int i = 0; i < regs512; ++i)
            r[i] = _mm512_add_epi16(
                r[i], _mm512_cvtepi8_epi16(_mm256_load_si256((const __m256i *)(col + i * 32))));
        }
        for (int f = 0; f < num_removed; ++f) {
          const int8_t *col = w.ft_weights8 + OutDim * removed_features[f] + k * 32;
          for (int i = 0; i < regs512; ++i)
            r[i] = _mm512_sub_epi16(
                r[i], _mm512_cvtepi8_epi16(_mm256_load_si256((const __m256i *)(col + i * 32))));
        }
        for (int i = 0; i < regs512; ++i)
          _mm512_store_si512(input + (k + i) * 32, r[i]);
      }
      return;
    }
    for (int k = 0; k < OutDim / 32; k += regs512) {
      __m512i r[regs512];
      for (int i = 0; i < regs512; ++i)
        r[i] = _mm512_load_si512(input + (k + i) * 32);
      for (int f = 0; f < num_active; ++f) {
        const int16_t *col = w.ft_weights + OutDim * active_features[f] + k * 32;
        for (int i = 0; i < regs512; ++i)
          r[i] = _mm512_add_epi16(r[i], _mm512_load_si512(col + i * 32));
      }
      for (int f = 0; f < num_removed; ++f) {
        const int16_t *col = w.ft_weights + OutDim * removed_features[f] + k * 32;
        for (int i = 0; i < regs512; ++i)
          r[i] = _mm512_sub_epi16(r[i], _mm512_load_si512(col + i * 32));
      }
      for (int i = 0; i < regs512; ++i)
        _mm512_store_si512(input + (k + i) * 32, r[i]);
    }
    return;
  }
#endif
  auto *accu = reinterpret_cast<__m256i *>(input);
  constexpr int num_regs = 16; // number of available avx2 registers
  constexpr int OutRegisters = OutDim / 16; // each register can hold 16 int16_t
  constexpr int num_chunks =
      OutRegisters / num_regs; // we have 16 avx2 registers

  if (w.use_int8()) {
    // int8 weights: 16 int8 per 128-bit load, widened to 16 int16
    for (auto k = 0; k < num_chunks; ++k) {
      __m256i regs[num_regs];
      for (auto i = 0; i < num_regs; ++i)
        regs[i] = _mm256_load_si256(accu + i + k * num_regs);
      const int8_t *chunk_weights = w.ft_weights8 + k * num_regs * 16;
      for (auto i = 0; i < num_active; ++i) {
        const __m128i *weights = reinterpret_cast<const __m128i *>(
            chunk_weights + OutDim * active_features[i]);
        for (auto j = 0; j < num_regs; ++j)
          regs[j] = _mm256_add_epi16(_mm256_cvtepi8_epi16(_mm_load_si128(weights + j)), regs[j]);
      }
      for (auto i = 0; i < num_removed; ++i) {
        const __m128i *weights = reinterpret_cast<const __m128i *>(
            chunk_weights + OutDim * removed_features[i]);
        for (auto j = 0; j < num_regs; ++j)
          regs[j] = _mm256_sub_epi16(regs[j], _mm256_cvtepi8_epi16(_mm_load_si128(weights + j)));
      }
      for (auto i = 0; i < num_regs; ++i)
        _mm256_store_si256(accu + i + k * num_regs, regs[i]);
    }
    return;
  }

  for (auto k = 0; k < num_chunks; ++k) {
    __m256i regs[num_regs];

    for (auto i = 0; i < num_regs; ++i) {
      regs[i] = _mm256_load_si256(accu + i + k * num_regs);
    }
    // one base pointer per feature and chunk: the 16 loads use constant
    // displacements instead of 16 separately kept (partly spilled) offsets
    const int16_t *chunk_weights = w.ft_weights + k * num_regs * 16;
    for (auto i = 0; i < num_active; ++i) {
      const __m256i *weights = reinterpret_cast<const __m256i *>(
          chunk_weights + OutDim * active_features[i]);
      for (auto j = 0; j < num_regs; ++j) {
        regs[j] = _mm256_add_epi16(_mm256_load_si256(weights + j), regs[j]);
      }
    }

    for (auto i = 0; i < num_removed; ++i) {
      const __m256i *weights = reinterpret_cast<const __m256i *>(
          chunk_weights + OutDim * removed_features[i]);
      for (auto j = 0; j < num_regs; ++j) {
        regs[j] = _mm256_sub_epi16(regs[j], _mm256_load_si256(weights + j));
      }
    }
    for (auto i = 0; i < num_regs; ++i) {
      _mm256_store_si256(accu + i + k * num_regs, regs[i]);
    }
  }
}

template <int OutDim>
void AccumulatorState<OutDim>::update(const Accumulator<OutDim> &w, Color perp,
                                      Position after) {
  if (perp == BLACK) {
    const Position after_flipped = after.get_color_flip();
    apply(w, perp, previous_black_flipped, after_flipped);
    previous_black_flipped = after_flipped;
  } else {
    apply(w, perp, previous_white, after);
    previous_white = after;
  }
}

template <int OutDim>
void AccumulatorState<OutDim>::update(const Accumulator<OutDim> &w,
                                      Position after) {
  update(w, BLACK, after);
  update(w, WHITE, after);
}

template <int OutDim>
uint8_t *AccumulatorState<OutDim>::forward(const Accumulator<OutDim> &w,
                                           uint8_t *in, const Position &next) {
  int16_t *z_previous;
  if (next.color == BLACK) {
    z_previous = black_acc;
  } else {
    z_previous = white_acc;
  }
  update(w, next.color, next);
  Simd::accum_activation8<OutDim>(z_previous, in);
#ifdef SPARSEOPT
  for (auto i = 0; i < OutDim / 2; ++i) {
    Accumulator<OutDim>::num_nnz += (in[i] != 0);
  }
  auto *blocks = reinterpret_cast<uint32_t *>(in);
  for (auto i = 0; i < OutDim / 8; ++i) {
    Accumulator<OutDim>::num_nnz_blocks += (blocks[i] != 0);
  }
  Accumulator<OutDim>::num_trials += 1;
#endif
  return in;
}
// used to gather statistics about the activation
template <int OutDim>
std::pair<float, float> Accumulator<OutDim>::get_activation_stats() {
  // Now we can compute the averag
  // Need to check if OutDim is 2*L1
  const auto L1 = OutDim / 2; // OutDim should always be divisible by 2
  const auto NUM_BLOCKS = L1 / 4;
  const auto f_nnz =
      static_cast<float>(num_nnz) / static_cast<float>(num_trials * L1);
  const auto f_nnz_blocks = static_cast<float>(num_nnz_blocks) /
                            static_cast<float>(num_trials * NUM_BLOCKS);

  return std::make_pair(f_nnz, f_nnz_blocks);
}

template <int L1, int L2, int L3, int Out, int NUM_BUCKETS, bool DUAL, int RES, int RES_DEPTH>
void Network<L1, L2, L3, Out, NUM_BUCKETS, DUAL, RES, RES_DEPTH>::load_permutation(std::string file) {
  std::filesystem::path p(file);
  const auto file_size = std::filesystem::file_size(p);
  const auto num_items = file_size / sizeof(size_t);
  std::ifstream stream(file, std::ios::binary);

  if (!stream.good()) {
    std::cout << "Could not set up the stream" << std::endl;
    return;
  }

  std::vector<size_t> result(num_items);
  stream.read((char *)&result[0], file_size);
  permutation = result;
}

template <int L1, int L2, int L3, int Out, int NUM_BUCKETS, bool DUAL, int RES, int RES_DEPTH>
void Network<L1, L2, L3, Out, NUM_BUCKETS, DUAL, RES, RES_DEPTH>::load_permutation_from_array(
    const unsigned char *data, size_t size) {
  memstream stream(data, size);
  const auto file_size = size;
  const auto num_items = file_size / sizeof(size_t);
  std::vector<size_t> result(num_items);
  stream.read((char *)&result[0], file_size);

  permutation = result;
}

template <int L1, int L2, int L3, int Out, int NUM_BUCKETS, bool DUAL, int RES, int RES_DEPTH>
void Network<L1, L2, L3, Out, NUM_BUCKETS, DUAL, RES, RES_DEPTH>::load_bucket(std::string file) {

  std::ifstream stream(file, std::ios::binary);
  if (!stream.good()) {
    std::cerr << "Could not load network file, path " << file << std::endl;
    std::exit(-1);
  }
  accumulator.load_weights(stream, permutation);
  first_layer.load_params(stream, permutation);
  if constexpr (RES) {
    load_res_layers(stream);
    out_layer.load_params(stream);
    stream.read(reinterpret_cast<char *>(act_bias), sizeof(act_bias));
  } else {
    second_layer.load_params(stream);
    out_layer.load_params(stream);
  }
  // the file must contain exactly this architecture: not truncated, no bytes left
  if (!stream.good() || stream.peek() != std::ifstream::traits_type::eof()) {
    std::cerr << "Network file " << file << " does not match Network<" << L1
              << ", " << L2 << ", " << L3 << ", " << Out << ", " << NUM_BUCKETS
              << ">" << std::endl;
    std::exit(-1);
  }
}
template <int L1, int L2, int L3, int Out, int NUM_BUCKETS, bool DUAL, int RES, int RES_DEPTH>
void Network<L1, L2, L3, Out, NUM_BUCKETS, DUAL, RES, RES_DEPTH>::load_from_array(
    const unsigned char *data, size_t size) {
  memstream stream(data, size);
  accumulator.load_weights(stream, permutation);
  first_layer.load_params(stream, permutation);
  if constexpr (RES) {
    load_res_layers(stream);
    out_layer.load_params(stream);
    stream.read(reinterpret_cast<char *>(act_bias), sizeof(act_bias));
  } else {
    second_layer.load_params(stream);
    out_layer.load_params(stream);
  }
  // A network file that does not match the template parameters would leave
  // weights uninitialised (failed reads) or silently ignore trailing data.
  if (stream.fail() || stream.peek() != std::char_traits<char>::eof()) {
    std::cerr << "Network<" << L1 << ", " << L2 << ", " << L3 << ", " << Out
              << ", " << NUM_BUCKETS << ">: embedded network data of " << size
              << " bytes does not match the architecture" << std::endl;
    std::exit(EXIT_FAILURE);
  }
}

template <int L1, int L2, int L3, int Out, int NUM_BUCKETS, bool DUAL, int RES, int RES_DEPTH>
void Network<L1, L2, L3, Out, NUM_BUCKETS, DUAL, RES, RES_DEPTH>::refresh(State &st) const {
  st.acc.refresh(accumulator);
  st.ready = true;
}

template <int L1, int L2, int L3, int Out, int NUM_BUCKETS, bool DUAL, int RES, int RES_DEPTH>
int32_t *Network<L1, L2, L3, Out, NUM_BUCKETS, DUAL, RES, RES_DEPTH>::compute_incre_forward_pass(
    State &st, Position next) const {

  auto bucket_index = next.bucket_index<NUM_BUCKETS>();
  uint8_t *out = st.acc.forward(accumulator, st.input, next);

  int32_t *output = nullptr;

  out = first_layer.forward(out, bucket_index, st.first_buffer, st.nnz);
  if constexpr (RES) {
    // st.first_buffer = first hidden layer sum >> 6 (unclipped): the residual state
    const int rb = res_bucket(next, bucket_index);
    const int32_t *ab = act_bias + size_t(rb) * RES_DEPTH * 2 * L2;
#if defined(__AVX512BW__) && defined(__AVX512VNNI__)
    if constexpr (L2 == 32) {
      // The 32-value state lives in registers through all steps. Per step: the activations in
      // 16-bit lanes (all values are clamped to +-127, squares fit), packed into one 64-byte
      // register a = [sq(32), lin(32)]; the output's partial sum over a (one vpdpbusd, independent
      // of the residual chain); the residual layer with 4 independent accumulators per 16
      // outputs (no long vpdpbusd dependency chains).
      __m512i s0 = _mm512_load_si512(st.first_buffer), s1 = _mm512_load_si512(st.first_buffer + 16);
      const __m512i lo16 = _mm512_set1_epi16(-127), hi16 = _mm512_set1_epi16(127), zero = _mm512_setzero_si512();
      const int8_t *ow = out_layer.weights + size_t(rb) * OutLayer::PadInDim;   // [RES_DEPTH * 64]
      __m512i oacc0 = zero, oacc1 = zero;
      alignas(64) int32_t abuf[16];
      // int32 [16] + [16] -> int16 [32] in order, saturating (exact after the +-127 clamps below)
      const auto pack16 = [](__m512i x0, __m512i x1) {
        return _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtsepi32_epi16(x0)), _mm512_cvtsepi32_epi16(x1), 1);
      };
      for (int i = 0; i < RES_DEPTH; ++i) {
        const int32_t *bsq = ab + i * 2 * L2, *blin = bsq + L2;
        const __m512i tq = pack16(_mm512_add_epi32(s0, _mm512_load_si512(bsq)), _mm512_add_epi32(s1, _mm512_load_si512(bsq + 16)));
        const __m512i tl = pack16(_mm512_add_epi32(s0, _mm512_load_si512(blin)), _mm512_add_epi32(s1, _mm512_load_si512(blin + 16)));
        const __m512i q = _mm512_min_epi16(_mm512_max_epi16(tq, lo16), hi16);
        const __m512i sq = _mm512_min_epi16(_mm512_srai_epi16(_mm512_mullo_epi16(q, q), 7), hi16);
        const __m512i lin = _mm512_min_epi16(_mm512_max_epi16(tl, zero), hi16);
        const __m512i a = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi16_epi8(sq)), _mm512_cvtepi16_epi8(lin), 1);
        if constexpr (Out == 1) {
          // output partial sum over this step's 64 activations
          if (i & 1)
            oacc1 = _mm512_dpbusd_epi32(oacc1, a, _mm512_load_si512(ow + i * 2 * L2));
          else
            oacc0 = _mm512_dpbusd_epi32(oacc0, a, _mm512_load_si512(ow + i * 2 * L2));
        } else {
          // several outputs (policy net): keep the activations for the output layer
          _mm512_store_si512(st.res_vals + i * 2 * L2, a);
        }
        if (i < RES_DEPTH - 1) {
          _mm512_store_si512(abuf, a);   // the 16 input groups, broadcast below
          const size_t lb = size_t(i) * RES_NB + rb;
          const int8_t *w = res_w + lb * 2 * L2 * L2;
          __m512i a0 = _mm512_load_si512(res_b + lb * L2), a1 = _mm512_load_si512(res_b + lb * L2 + 16);
          __m512i b0 = zero, b1 = zero, c0 = zero, c1 = zero, d0 = zero, d1 = zero;
          for (int g = 0; g < 2 * L2 / 4; g += 4) {
            const __m512i x0 = _mm512_set1_epi32(abuf[g]), x1 = _mm512_set1_epi32(abuf[g + 1]);
            const __m512i x2 = _mm512_set1_epi32(abuf[g + 2]), x3 = _mm512_set1_epi32(abuf[g + 3]);
            a0 = _mm512_dpbusd_epi32(a0, x0, _mm512_load_si512(w + (g * L2) * 4));
            a1 = _mm512_dpbusd_epi32(a1, x0, _mm512_load_si512(w + (g * L2 + 16) * 4));
            b0 = _mm512_dpbusd_epi32(b0, x1, _mm512_load_si512(w + ((g + 1) * L2) * 4));
            b1 = _mm512_dpbusd_epi32(b1, x1, _mm512_load_si512(w + ((g + 1) * L2 + 16) * 4));
            c0 = _mm512_dpbusd_epi32(c0, x2, _mm512_load_si512(w + ((g + 2) * L2) * 4));
            c1 = _mm512_dpbusd_epi32(c1, x2, _mm512_load_si512(w + ((g + 2) * L2 + 16) * 4));
            d0 = _mm512_dpbusd_epi32(d0, x3, _mm512_load_si512(w + ((g + 3) * L2) * 4));
            d1 = _mm512_dpbusd_epi32(d1, x3, _mm512_load_si512(w + ((g + 3) * L2 + 16) * 4));
          }
          const __m512i sum0 = _mm512_add_epi32(_mm512_add_epi32(a0, b0), _mm512_add_epi32(c0, d0));
          const __m512i sum1 = _mm512_add_epi32(_mm512_add_epi32(a1, b1), _mm512_add_epi32(c1, d1));
          // state = (state + (sum >> 6)) >> 1
          s0 = _mm512_srai_epi32(_mm512_add_epi32(s0, _mm512_srai_epi32(sum0, 6)), 1);
          s1 = _mm512_srai_epi32(_mm512_add_epi32(s1, _mm512_srai_epi32(sum1, 6)), 1);
        }
      }
      if constexpr (Out == 1) {
        // output: (bias + sum) / 64, truncated (as QLayer)
        const int32_t sum = out_layer.biases[rb] + _mm512_reduce_add_epi32(_mm512_add_epi32(oacc0, oacc1));
        st.out_buffer[0] = sum / 64;
        return st.out_buffer;
      } else {
        return out_layer.forward(st.res_vals, rb, st.out_buffer);
      }
    }
#elif defined(__AVX2__) && !defined(DH_RES_PORTABLE)
    if constexpr (L2 == 32) {
      // AVX2 / AVX-VNNI (CheckerBoard DLL): the same steps as the AVX-512 kernel. The 32-value
      // state lives in four registers of 8 int32; activations in 16-bit lanes (packs + a lane
      // fix-up), bytes a = [sq(32) | lin(32)] in two registers; the dot products use
      // Simd::m256_add_dpbusd_epi32 (vpdpbusd with AVX-VNNI, maddubs + madd otherwise: exact,
      // the activations are in [0, 127]); the residual layer with 2 independent accumulator sets.
      __m256i s[4];
      for (int k = 0; k < 4; ++k)
        s[k] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(st.first_buffer + 8 * k));
      const __m256i lo16 = _mm256_set1_epi16(-127), hi16 = _mm256_set1_epi16(127), zero = _mm256_setzero_si256();
      const int8_t *ow = out_layer.weights + size_t(rb) * OutLayer::PadInDim;   // [RES_DEPTH * 64]
      __m256i oacc0 = zero, oacc1 = zero;
      alignas(32) int32_t abuf[2 * L2 / 4];
      // int32 [8] + [8] -> int16 [16] in order (saturating; exact after the +-127 clamps below)
      const auto pack16 = [](__m256i x0, __m256i x1) {
        return _mm256_permute4x64_epi64(_mm256_packs_epi32(x0, x1), 0xD8);
      };
      // int16 [16] + [16] -> uint8 [32] in order (values in [0, 127])
      const auto pack8 = [](__m256i x0, __m256i x1) {
        return _mm256_permute4x64_epi64(_mm256_packus_epi16(x0, x1), 0xD8);
      };
      const auto ld = [](const void *p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p)); };
      for (int i = 0; i < RES_DEPTH; ++i) {
        const int32_t *bsq = ab + i * 2 * L2, *blin = bsq + L2;
        __m256i sqv[2], linv[2];
        for (int h = 0; h < 2; ++h) {
          const __m256i tq = pack16(_mm256_add_epi32(s[2 * h], ld(bsq + 16 * h)),
                                    _mm256_add_epi32(s[2 * h + 1], ld(bsq + 16 * h + 8)));
          const __m256i tl = pack16(_mm256_add_epi32(s[2 * h], ld(blin + 16 * h)),
                                    _mm256_add_epi32(s[2 * h + 1], ld(blin + 16 * h + 8)));
          const __m256i q = _mm256_min_epi16(_mm256_max_epi16(tq, lo16), hi16);
          sqv[h] = _mm256_min_epi16(_mm256_srai_epi16(_mm256_mullo_epi16(q, q), 7), hi16);
          linv[h] = _mm256_min_epi16(_mm256_max_epi16(tl, zero), hi16);
        }
        const __m256i asq = pack8(sqv[0], sqv[1]), alin = pack8(linv[0], linv[1]);
        if constexpr (Out == 1) {
          // output partial sums over this step's 64 activations
          Simd::m256_add_dpbusd_epi32(oacc0, asq, ld(ow + i * 2 * L2));
          Simd::m256_add_dpbusd_epi32(oacc1, alin, ld(ow + i * 2 * L2 + L2));
        } else {
          // several outputs (policy net): keep the activations for the output layer
          _mm256_store_si256(reinterpret_cast<__m256i *>(st.res_vals + i * 2 * L2), asq);
          _mm256_store_si256(reinterpret_cast<__m256i *>(st.res_vals + i * 2 * L2 + L2), alin);
        }
        if (i < RES_DEPTH - 1) {
          // the 16 input groups of 4 bytes, broadcast below
          _mm256_store_si256(reinterpret_cast<__m256i *>(abuf), asq);
          _mm256_store_si256(reinterpret_cast<__m256i *>(abuf + 8), alin);
          const size_t lb = size_t(i) * RES_NB + rb;
#if !defined(__AVXVNNI__) && !defined(__AVX512VNNI__)
          if (res_pair_ok) {
            // two groups per madd (overflow-free for this net, checked at load time)
            const int8_t *w = res_wp + lb * 2 * L2 * L2;
            const uint8_t *gp = res_gperm + lb * (2 * L2 / 4);
            const __m256i ones = _mm256_set1_epi16(1);
            __m256i e[4];
            for (int k = 0; k < 4; ++k)
              e[k] = ld(res_b + lb * L2 + 8 * k);
            for (int g = 0; g < 2 * L2 / 4; g += 2) {
              const __m256i x0 = _mm256_set1_epi32(abuf[gp[g]]), x1 = _mm256_set1_epi32(abuf[gp[g + 1]]);
              for (int k = 0; k < 4; ++k) {
                const __m256i t = _mm256_add_epi16(_mm256_maddubs_epi16(x0, ld(w + (g * L2 + 8 * k) * 4)),
                                                   _mm256_maddubs_epi16(x1, ld(w + ((g + 1) * L2 + 8 * k) * 4)));
                e[k] = _mm256_add_epi32(e[k], _mm256_madd_epi16(t, ones));
              }
            }
            for (int k = 0; k < 4; ++k)
              s[k] = _mm256_srai_epi32(_mm256_add_epi32(s[k], _mm256_srai_epi32(e[k], 6)), 1);
            continue;
          }
#endif
          const int8_t *w = res_w + lb * 2 * L2 * L2;
          __m256i e[4], o[4];
          for (int k = 0; k < 4; ++k) {
            e[k] = ld(res_b + lb * L2 + 8 * k);
            o[k] = zero;
          }
          for (int g = 0; g < 2 * L2 / 4; g += 2) {
            const __m256i x0 = _mm256_set1_epi32(abuf[g]), x1 = _mm256_set1_epi32(abuf[g + 1]);
            for (int k = 0; k < 4; ++k)
              Simd::m256_add_dpbusd_epi32(e[k], x0, ld(w + (g * L2 + 8 * k) * 4));
            for (int k = 0; k < 4; ++k)
              Simd::m256_add_dpbusd_epi32(o[k], x1, ld(w + ((g + 1) * L2 + 8 * k) * 4));
          }
          // state = (state + (sum >> 6)) >> 1
          for (int k = 0; k < 4; ++k)
            s[k] = _mm256_srai_epi32(_mm256_add_epi32(s[k], _mm256_srai_epi32(_mm256_add_epi32(e[k], o[k]), 6)), 1);
        }
      }
      if constexpr (Out == 1) {
        // output: (bias + sum) / 64, truncated (as QLayer)
        const int32_t sum = out_layer.biases[rb] + Simd::hsum_8x32(_mm256_add_epi32(oacc0, oacc1));
        st.out_buffer[0] = sum / 64;
        return st.out_buffer;
      } else {
        return out_layer.forward(st.res_vals, rb, st.out_buffer);
      }
    }
#endif
    // portable version (other widths; reference for the SIMD kernels)
    int32_t state[L2];
    for (int j = 0; j < L2; ++j)
      state[j] = st.first_buffer[j];
    for (int i = 0; i < RES_DEPTH; ++i) {
      const int32_t *bsq = ab + i * 2 * L2;
      const int32_t *blin = bsq + L2;
      uint8_t *a = st.res_vals + i * 2 * L2;
      for (int j = 0; j < L2; ++j) {
        const int t = std::clamp(state[j] + bsq[j], -127, 127);
        a[j] = static_cast<uint8_t>(std::min((t * t) >> 7, 127));
        a[L2 + j] = static_cast<uint8_t>(std::clamp(state[j] + blin[j], 0, 127));
      }
      if (i < RES_DEPTH - 1) {
        const size_t lb = size_t(i) * RES_NB + rb;
        const int8_t *w = res_w + lb * 2 * L2 * L2;
        const int32_t *b = res_b + lb * L2;
        for (int o = 0; o < L2; ++o) {
          int32_t sum = b[o];
          for (int g = 0; g < 2 * L2 / 4; ++g)
            for (int k = 0; k < 4; ++k)
              sum += int32_t(a[4 * g + k]) * w[(g * L2 + o) * 4 + k];
          state[o] = (state[o] + (sum >> 6)) >> 1;
        }
      }
    }
    return out_layer.forward(st.res_vals, rb, st.out_buffer);
  }
  if constexpr (DUAL) {
    // [c, (c*c) >> 7]: the squared copy right behind the L2 clipped outputs (the second layer
    // reads 2*L2 bytes and writes its own output behind them)
    for (int i = 0; i < L2; ++i)
      out[L2 + i] = static_cast<uint8_t>((int(out[i]) * int(out[i])) >> 7);
  }
  out = second_layer.forward(out, bucket_index, st.second_buffer);
  output = out_layer.forward(out, bucket_index, st.out_buffer);
  return output;
}

template <int L1, int L2, int L3, int Out, int NUM_BUCKETS, bool DUAL, int RES, int RES_DEPTH>
int Network<L1, L2, L3, Out, NUM_BUCKETS, DUAL, RES, RES_DEPTH>::evaluate(State &st, Position pos,
                                                    int ply,
                                                    int shuffle) const {

  auto nnue = *compute_incre_forward_pass(st, pos);

  return nnue;
}

template <int L1, int L2, int L3, int Out, int NUM_BUCKETS, bool DUAL, int RES, int RES_DEPTH>
int32_t *
Network<L1, L2, L3, Out, NUM_BUCKETS, DUAL, RES, RES_DEPTH>::get_raw_eval(State &st,
                                                    Position pos) const {

  return compute_incre_forward_pass(st, pos);
}

#endif // READING_NETWORK_H
